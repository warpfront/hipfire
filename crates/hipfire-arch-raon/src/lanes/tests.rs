// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel

use crate::bundle::RaonBundle;
use crate::load_raon_bundle;
use crate::rollback::RollbackMode;
use crate::state::RaonState;
use hipfire_runtime::kv_backend::KvBackend;
use hipfire_runtime::lane_store::{packed, stage_lanes, LaneStateFamily};
use hipfire_runtime::loader_api::{LoadCtx, ModelSource, SpecLoadCfg};
use hipfire_runtime::mesh_family::{
    EpochHead, EpochRecipe, LaneCapture, LanePick, LaneRows, MeshLanes,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::{SpecScratch, SpecTarget};
use rdna_compute::{DType, Gpu};

const MAX_SEQ: usize = 64;

#[derive(Debug)]
struct MirrorImage {
    q8: bool,
    valid_rows: usize,
    planes: Vec<Vec<u8>>,
}

#[derive(Debug)]
struct StateImage {
    position: usize,
    slab: Vec<u8>,
    latent: Vec<Vec<u8>>,
    mirror: MirrorImage,
}

struct OracleWindow {
    all_logits: Vec<f32>,
    features: Vec<f32>,
    state: StateImage,
}

fn load_fixture(gpu: &mut Gpu, path: &str) -> RaonBundle {
    let source = ModelSource::from_path(path).expect("Raon fixture source");
    let mut ctx = LoadCtx {
        path,
        max_seq: MAX_SEQ,
        sequence: None,
        deepseek4_compute_placement: Default::default(),
        deepseek4_experts_per_token: None,
        draft_path: None,
        vision_path: None,
        mtp_path: None,
        vision_mode: "off".into(),
        kv_mode_override: None,
        kv_k_override: None,
        kv_v_override: None,
        qwen_default_q8: false,
        kv_backend: KvBackend::default(),
        kv_adaptive_override: None,
        state_quant_override: None,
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
    };
    load_raon_bundle(source, &mut ctx).expect("load real Raon fixture")
}

fn token_span(vocab: usize, seed: usize, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((seed + i * 7_919) % vocab) as u32)
        .collect()
}

fn state_image(gpu: &Gpu, state: &RaonState) -> StateImage {
    state_with_mirror(gpu, state, None)
}

fn state_with_mirror(gpu: &Gpu, state: &RaonState, mirror: Option<MirrorImage>) -> StateImage {
    let slab = state
        .download_persist(gpu)
        .expect("synchronize and download slab");
    let latent = state
        .mla_cache
        .iter()
        .map(|cache| {
            let live = cache
                .try_sub_offset(0, state.n_tokens() * state.dims().latent_row_elems())
                .unwrap();
            gpu.download_raw_bytes(&live).expect("download latent KV")
        })
        .collect();
    StateImage {
        position: state.n_tokens(),
        slab,
        latent,
        mirror: mirror.unwrap_or_else(|| mirror_prefix(gpu, state, state.mirror_valid_rows())),
    }
}

fn mirror_prefix(gpu: &Gpu, state: &RaonState, valid_rows: usize) -> MirrorImage {
    let mirror = state
        .expanded_mirror()
        .expect("real Raon fixture must build the expanded mirror");
    assert!(
        valid_rows <= mirror.rows,
        "mirror watermark exceeds backing"
    );
    let planes = mirror
        .knope
        .iter()
        .chain(&mirror.vmir)
        .map(|plane| {
            let row_elems = plane.numel() / mirror.rows;
            let live = plane
                .try_sub_offset(0, valid_rows * row_elems)
                .expect("live mirror view");
            gpu.download_raw_bytes(&live).expect("download live mirror")
        })
        .collect();
    MirrorImage {
        q8: mirror.q8,
        valid_rows,
        planes,
    }
}

fn assert_state_eq(got: StateImage, want: &StateImage, label: &str) {
    assert_eq!(got.position, want.position, "{label}: position");
    // Never print a full recurrent slab on failure.
    assert!(got.slab == want.slab, "{label}: persistent slab");
    assert!(got.latent == want.latent, "{label}: latent KV");
    assert_eq!(got.mirror.q8, want.mirror.q8, "{label}: mirror format");
    assert_eq!(
        got.mirror.valid_rows, want.mirror.valid_rows,
        "{label}: mirror watermark"
    );
    assert!(
        got.mirror.planes == want.mirror.planes,
        "{label}: live mirror"
    );
}

fn assert_logits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: logit width");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            a.is_finite() && a.to_bits() == b.to_bits(),
            "{label}: logit {i}: {a} != {b}"
        );
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn singleton_window(
    bundle: &mut RaonBundle,
    gpu: &mut Gpu,
    scratch: &mut dyn SpecScratch,
    prompt: &[u32],
    block: &[u32],
    keep: usize,
) -> OracleWindow {
    assert!(keep > 0 && keep <= block.len());
    bundle.state.reset(gpu).expect("reset singleton oracle");
    bundle
        .prefill(gpu, prompt)
        .expect("prefill singleton oracle");
    let position = bundle.state.n_tokens();
    let mut features = Vec::new();
    let all_logits = bundle
        .verify_block_logits(gpu, block, position, scratch, Some(&mut features))
        .expect("singleton verify");
    // Singleton restore invalidates the whole suffix. Packed Recurrence
    // rollback retains the verified prefix, so save its expected bytes before
    // the restore. Replay restores the pre-window snapshot and replays the
    // kept rows, so its expected mirror is the post-Replay planes, not the
    // verify bytes (HIPF-2071 S1).
    let mode = bundle
        .dflash_rollback_mode(gpu)
        .expect("singleton rollback mode");
    let valid = bundle.state.mirror_valid_rows().min(position + keep);
    let saved = mirror_prefix(gpu, &bundle.state, valid);
    bundle
        .commit_prefix(gpu, block, keep - 1, position, scratch)
        .expect("singleton verify rollback");
    let restored = if mode == RollbackMode::Recurrence && keep < block.len() {
        valid.min(position)
    } else {
        valid
    };
    assert_eq!(
        bundle.state.mirror_valid_rows(),
        restored,
        "singleton watermark"
    );
    let mirror = if mode == RollbackMode::Recurrence {
        Some(saved)
    } else {
        None
    };
    OracleWindow {
        all_logits,
        features,
        state: state_with_mirror(gpu, &bundle.state, mirror),
    }
}

fn stage_prompt(bundle: &mut RaonBundle, gpus: &mut Gpus, tag: u64, prompt: &[u32]) {
    let gpu = &mut gpus.devices[0];
    bundle.state.reset(gpu).expect("reset lane staging state");
    bundle
        .prefill(gpu, prompt)
        .expect("prefill lane staging state");
    bundle
        .park(gpus, tag, prompt, &[], 0, 4)
        .expect("park prompt");
    assert_eq!(bundle.state.n_tokens(), 0, "dirty resident after park");
    assert_eq!(bundle.state.mirror_valid_rows(), 0);
    assert!(bundle
        .state
        .download_persist(&gpus.devices[0])
        .unwrap()
        .iter()
        .all(|&b| b == 0));
}

fn singleton_next(bundle: &mut RaonBundle, gpu: &mut Gpu, token: u32) -> (Vec<f32>, StateImage) {
    bundle.decode_step(gpu, token).expect("singleton AR decode");
    let logits = bundle.download_logits(gpu).expect("singleton AR logits");
    (logits, state_image(gpu, &bundle.state))
}

fn exact_decode_matches_singleton(
    bundle: &mut RaonBundle,
    gpu: &mut Gpu,
    slots: &hipfire_runtime::mesh_family::LaneSlots,
    positions: [usize; 2],
    tokens: [u32; 2],
    expected: [(Vec<f32>, StateImage); 2],
) {
    let vocab = bundle.config.vocab;
    bundle.lanes.singleton_calls.clear();
    bundle.lanes.packed_forward_calls = 0;
    let output = gpu
        .zeros(&[2 * vocab], DType::F32)
        .expect("allocate exact decode head");
    let picks = [LanePick::Top1; 2];
    let decode_row_slots = [0, 1];
    let rows = LaneRows {
        recipe: EpochRecipe::ExactLaneRows,
        slots,
        capture: LaneCapture::Head {
            output: EpochHead {
                logits: &output,
                top1: None,
            },
            picks: &picks,
        },
        positions: &positions,
        row_slot: Some(&decode_row_slots),
        active_mask: 0b11,
    };
    packed::decode(bundle, gpu, &tokens, &rows).expect("exact packed AR decode");
    assert_eq!(
        bundle.lanes.singleton_calls.as_slice(),
        decode_row_slots.as_slice(),
        "exact decode must call singleton once for each expected lane",
    );
    assert_eq!(
        bundle.lanes.packed_forward_calls, 0,
        "exact decode must not use the packed forward path",
    );
    let logits = gpu
        .download_f32(&output)
        .expect("download exact decode logits");
    for lane in 0..2 {
        let got = &logits[lane * vocab..(lane + 1) * vocab];
        let want = &expected[lane].0;
        assert_logits_eq(got, want, &format!("exact AR lane {lane}"));
        assert_state_eq(
            state_image(gpu, &bundle.lanes.states[lane]),
            &expected[lane].1,
            &format!("exact AR lane {lane}"),
        );
    }
    gpu.free_tensor(output).expect("free exact decode head");
}

fn verify_fixture() -> (Gpu, RaonBundle, Box<dyn SpecScratch>) {
    let model = format!(
        "{}/.hipfire/models/raon-1-mini-preview.mq4-xts",
        std::env::var("HOME").expect("HOME")
    );
    let mut gpu = Gpu::init().expect("init HIP GPU");
    assert!(gpu.arch_caps.is_gfx1151(), "this oracle requires gfx1151");
    let mut bundle = load_fixture(&mut gpu, &model);
    bundle.set_dflash_extract_layers(vec![0]);
    bundle.set_dflash_rollback_mode(RollbackMode::Recurrence);
    let scratch = bundle
        .new_spec_scratch(&mut gpu, 4)
        .expect("allocate singleton verify scratch");
    (gpu, bundle, scratch)
}

#[test]
#[ignore = "requires gfx1151, default Raon projections and the Raon Mini fixture"]
fn exact_stop_trim_matches_singleton_commit_prefix() {
    let (mut gpu, mut bundle, mut scratch) = verify_fixture();
    let prompt = token_span(bundle.config.vocab, 61, 19);
    let block = token_span(bundle.config.vocab, 211, 4);
    assert!(
        !crate::projection::rows_exact(&gpu.arch, block.len()),
        "unset HIPFIRE_RAON_VERIFY_ROWEXACT for the four-row prefill path"
    );
    bundle.set_dflash_rollback_mode(RollbackMode::Replay);
    let oracle = singleton_window(&mut bundle, &mut gpu, scratch.as_mut(), &prompt, &block, 1);
    bundle.set_dflash_rollback_mode(RollbackMode::Recurrence);
    let next = 401;
    let (logits, state) = singleton_next(&mut bundle, &mut gpu, next);

    stage_lanes(&mut bundle, &mut gpu, 2, false, None).unwrap();
    let mut gpus = Gpus::single(gpu, bundle.config.n_layers);
    stage_prompt(&mut bundle, &mut gpus, 1, &prompt);
    let gpu = &mut gpus.devices[0];
    let start = prompt.len();
    bundle.prepare_window_lane(gpu, 0).unwrap();
    let target = bundle.swap_window_lane(0, start);
    let mut features = Vec::new();
    let verified = target
        .verify_block_logits(gpu, &block, start, scratch.as_mut(), Some(&mut features))
        .unwrap();
    target
        .commit_prefix(gpu, &block, block.len() - 1, start, scratch.as_mut())
        .unwrap();
    bundle.swap_window_lane(0, 0);
    bundle.finish_window_lane(gpu, 0).unwrap();
    assert_logits_eq(&verified, &oracle.all_logits, "exact window");
    assert_logits_eq(&features, &oracle.features, "exact features");

    bundle
        .trim_singleton_window_lane(gpu, 0, start, &block[..1])
        .unwrap();
    assert_state_eq(
        state_image(gpu, &bundle.lanes.states[0]),
        &oracle.state,
        "exact stop trim",
    );
    bundle.swap_window_lane(0, start + 1);
    let (actual_logits, actual_state) = singleton_next(&mut bundle, gpu, next);
    assert_logits_eq(&actual_logits, &logits, "decode after exact trim");
    assert_state_eq(actual_state, &state, "decode after exact trim");
    scratch.free(gpu);
    bundle.free_all(gpu);
}

/// Shared verify, unequal keeps and a second stop trim against real singleton
/// verifies. Use the same Raon Mini fixture as the engine comparison routes.
#[test]
#[ignore = "requires gfx1151, HIPFIRE_RAON_VERIFY_ROWEXACT=1 and the Raon Mini fixture"]
fn packed_verify_rollback_and_stop_trim_match_singleton() {
    let (mut gpu, mut bundle, mut scratch) = verify_fixture();
    let vocab = bundle.config.vocab;
    let prefix0 = token_span(vocab, 17, 11);
    let prefix1 = token_span(vocab, 61, 19);
    // The shortened lane must have a nonzero offset in the packed tape.
    let block0 = token_span(vocab, 101, 3);
    let block1 = token_span(vocab, 211, 4);
    assert!(
        crate::projection::rows_exact(&gpu.arch, block0.len() + block1.len()),
        "set HIPFIRE_RAON_VERIFY_ROWEXACT=1 to compare the same projection kernels"
    );
    let decode_tokens = [token_span(vocab, 307, 1)[0], token_span(vocab, 401, 1)[0]];
    let oracle0 = singleton_window(
        &mut bundle,
        &mut gpu,
        scratch.as_mut(),
        &prefix0,
        &block0,
        3,
    );
    let next0 = singleton_next(&mut bundle, &mut gpu, decode_tokens[0]);
    let oracle1 = singleton_window(
        &mut bundle,
        &mut gpu,
        scratch.as_mut(),
        &prefix1,
        &block1,
        2,
    );
    let stop1 = singleton_window(
        &mut bundle,
        &mut gpu,
        scratch.as_mut(),
        &prefix1,
        &block1,
        1,
    );
    let next1 = singleton_next(&mut bundle, &mut gpu, decode_tokens[1]);

    let slots = bundle.lane_slots(&mut gpu, 2).expect("allocate lane slots");
    stage_lanes(&mut bundle, &mut gpu, 2, false, None).expect("stage lanes");
    let mut gpus = Gpus::single(gpu, bundle.config.n_layers);
    stage_prompt(&mut bundle, &mut gpus, 1, &prefix1);
    bundle.free_lane(1);
    stage_prompt(&mut bundle, &mut gpus, 2, &prefix0);
    stage_prompt(&mut bundle, &mut gpus, 3, &prefix1);
    let mut gpu = gpus.devices.remove(0);

    let tokens: Vec<u32> = block0.iter().chain(&block1).copied().collect();
    let positions: Vec<usize> = (0..block0.len())
        .map(|i| prefix0.len() + i)
        .chain((0..block1.len()).map(|i| prefix1.len() + i))
        .collect();
    let row_slots: Vec<usize> = std::iter::repeat_n(0, block0.len())
        .chain(std::iter::repeat_n(1, block1.len()))
        .collect();
    let extract_width = bundle.config.mhc_streams * bundle.config.hidden;
    let hidden = gpu
        .zeros(&[tokens.len() * extract_width], DType::F32)
        .expect("allocate packed feature capture");
    let rows = LaneRows {
        recipe: EpochRecipe::LaneRows,
        slots: &slots,
        capture: LaneCapture::Hidden(&hidden),
        positions: &positions,
        row_slot: Some(&row_slots),
        active_mask: (1 << tokens.len()) - 1,
    };
    let mut picks = Vec::new();
    bundle
        .verify_lanes(&mut gpu, &tokens, &rows, &mut picks)
        .expect("production packed verify_lanes");
    let captured = gpu
        .download_f32_stream_ordered(&hidden)
        .expect("download packed features");
    let (first, second) = captured.split_at(block0.len() * extract_width);
    assert_logits_eq(first, &oracle0.features, "lane 0 features");
    assert_logits_eq(second, &oracle1.features, "lane 1 features");

    let (verify_logits, _) = bundle.spec.verify_head().expect("packed verify head");
    let verify_logits = gpu
        .download_f32_stream_ordered(verify_logits)
        .expect("download packed verify logits");
    let vocab = bundle.config.vocab;
    for row in 0..tokens.len() {
        let want = if row < block0.len() {
            &oracle0.all_logits[row * vocab..(row + 1) * vocab]
        } else {
            let r = row - block0.len();
            &oracle1.all_logits[r * vocab..(r + 1) * vocab]
        };
        let got = &verify_logits[row * vocab..(row + 1) * vocab];
        assert_logits_eq(got, want, &format!("packed verify row {row}"));
        assert_eq!(picks[row], argmax(want), "packed verify pick row {row}");
    }

    let first_kept = [(0, 0, block0.len(), 3), (1, block0.len(), block1.len(), 2)];
    bundle
        .commit_verify_lanes(&mut gpu, &first_kept)
        .expect("production unequal commit_verify_lanes");
    assert_state_eq(
        state_image(&gpu, &bundle.lanes.states[0]),
        &oracle0.state,
        "lane 0 full keep",
    );
    assert_state_eq(
        state_image(&gpu, &bundle.lanes.states[1]),
        &oracle1.state,
        "lane 1 first keep",
    );
    // As in LaneStore::trim_window, only the lane that stopped is present.
    let stop_kept = [(1, block0.len(), block1.len(), 1)];
    bundle
        .commit_verify_lanes(&mut gpu, &stop_kept)
        .expect("production second stop trim");
    assert_state_eq(
        state_image(&gpu, &bundle.lanes.states[0]),
        &oracle0.state,
        "lane 0 after lane 1 stop trim",
    );
    assert_state_eq(
        state_image(&gpu, &bundle.lanes.states[1]),
        &stop1.state,
        "lane 1 stop trim",
    );

    let decode_positions = [
        bundle.lanes.states[0].n_tokens(),
        bundle.lanes.states[1].n_tokens(),
    ];
    exact_decode_matches_singleton(
        &mut bundle,
        &mut gpu,
        &slots,
        decode_positions,
        decode_tokens,
        [next0, next1],
    );
    gpu.free_tensor(hidden)
        .expect("free packed feature capture");
    scratch.free(&mut gpu);
    bundle.free_all(&mut gpu);
}
