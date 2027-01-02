// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Every exit of a Qwen3.5 engine image prompt frees its device embeddings
//! once (HIPF-1657): a forward error keeps them for the rerun, and the prompt
//! end, a text prompt, a rank reset, a session reset and the engine free each
//! return them to the buffer pool.
//!
//! A freed buffer goes back to its pool bucket (LIFO), so the next allocation
//! of the same size returns the same pointer; a buffer the engine still holds
//! (or leaked) cannot come back.
//!
//! An image conversation in an engine lane decodes as on the resident state
//! (HIPF-2139): its rows rotate at `slot + rope_delta` in the shared lane
//! forward beside a text conversation and in the one-row exact step, and its
//! images come back at the unpark.
//!
//! `#[ignore]`d: needs a HIP GPU and `~/.hipfire/models/qwen3.5-0.8b.mq4`
//! (or `HIPFIRE_QWEN35_MODEL`):
//!
//! ```text
//! cargo test --release -p hipfire-generate --test qwen35_vl_engine_release_hw -- --ignored --test-threads=1
//! ```

use hipfire_arch_qwen35::engine::Qwen35EngineState;
use hipfire_arch_qwen35::Qwen35Bundle;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::loader_api::SpecLoadCfg;
use hipfire_runtime::mesh_family::{DecodeOut, EpochInput, LanePick, MeshFamily, MeshLanes};
use hipfire_runtime::multi_gpu::executor::{ForwardEpoch, MeshRoute};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::vision::{
    build_mrope_positions, EmbedSplicePlan, ImageFingerprint, ImageSpan, MediaIdentity, MediaSlot,
    MropeSchedule, PrefillMedia, SpliceSpan,
};
use rdna_compute::DType;
use std::path::PathBuf;

/// Image rows (a 24x16 patch grid, merge 2) at slots `0..ROWS`, then text.
const ROWS: usize = 96;
const PROMPT_LEN: usize = ROWS + 8;

fn model() -> Option<String> {
    let path = std::env::var("HIPFIRE_QWEN35_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".hipfire/models/qwen3.5-0.8b.mq4")
        });
    if !path.is_file() {
        eprintln!("skip: {} missing", path.display());
        return None;
    }
    Some(path.to_string_lossy().into_owned())
}

fn epoch(gpus: &Gpus, route: MeshRoute, start: usize, rows: usize) -> ForwardEpoch {
    ForwardEpoch {
        mesh_epoch: gpus.mesh.epoch(),
        load_id: 1,
        request_id: 1,
        op_id: 1,
        route,
        start_position: start,
        actual_rows: rows,
        route_rows: rows,
        policy_id: 1,
    }
}

/// Run one `route` epoch of `tokens` at `start` on the resident state.
fn run_epoch(
    b: &mut Qwen35Bundle,
    gpus: &mut Gpus,
    route: MeshRoute,
    tokens: &[u32],
    start: usize,
) -> Result<(), String> {
    let rows = tokens.len();
    let ep = epoch(gpus, route, start, rows);
    let gpu = &mut gpus.devices[0];
    let input = EpochInput {
        tokens,
        route,
        route_rows: rows,
        head: None,
        device_token: None,
        edge_epochs: Vec::new(),
        lanes: None,
    };
    b.with_bindings(input, &mut |bind| {
        bind.prepare_epoch(&ep)?;
        bind.run_ops(0, gpu, &ep, &[])
    })
}

/// The image at slots `0..ROWS`.
fn image_identity() -> MediaIdentity {
    MediaIdentity::new(vec![MediaSlot {
        fingerprint: ImageFingerprint([7; 32]),
        slot_start: 0,
        len: ROWS,
    }])
}

/// Begin the image prompt with fresh embeddings (the same values each time);
/// returns their pointer.
fn begin_image(b: &mut Qwen35Bundle, gpus: &mut Gpus, prompt: &[u32]) -> usize {
    let dim = b.config.dim;
    let values: Vec<f32> = (0..ROWS * dim)
        .map(|i| ((i * 7919 % 2003) as f32 / 2003.0 - 0.5) * 0.04)
        .collect();
    let embeds = gpus.devices[0]
        .upload_f32(&values, &[ROWS, dim])
        .expect("embeds");
    let ptr = embeds.buf.as_ptr() as usize;
    let image = ImageSpan {
        start: 0,
        len: ROWS,
        grid_h: 24,
        grid_w: 16,
    };
    let mrope = MropeSchedule::from_positions(
        0,
        build_mrope_positions(prompt.len(), &[image], 2),
        b.config.mrope_section,
    );
    let span = SpliceSpan {
        slot_start: 0,
        len: ROWS,
        emb_row_start: 0,
    };
    let media = PrefillMedia {
        plan: EmbedSplicePlan::new(vec![span], 0, prompt.len(), Some(mrope)).expect("plan"),
        visual_embeds: Some(embeds),
        identity: image_identity(),
    };
    b.begin_multimodal_prompt(gpus, prompt, 0, Some(media))
        .expect("begin image prompt");
    assert!(b.engine.has_vl_prefill());
    // The batched route keeps the device copy until the prompt ends.
    assert!(
        !pooled(gpus, b.config.dim, ptr),
        "embeddings freed at begin"
    );
    ptr
}

/// Whether the buffer at `ptr` is back in the pool (allocates and frees one
/// same-size tensor).
fn pooled(gpus: &mut Gpus, dim: usize, ptr: usize) -> bool {
    let gpu = &mut gpus.devices[0];
    let probe = gpu.alloc_tensor(&[ROWS, dim], DType::F32).expect("probe");
    let same = probe.buf.as_ptr() as usize == ptr;
    gpu.free_tensor(probe).expect("free probe");
    same
}

#[test]
#[ignore = "needs a HIP GPU and a Qwen3.5 model"]
fn image_prompt_exits_free_the_embeddings_once() {
    let Some(path) = model() else { return };
    let mut gpu = rdna_compute::Gpu::init().expect("Gpu::init");
    let mut m = hipfire_loader::load_model(
        &path,
        PROMPT_LEN + 64,
        None,
        None,
        None,
        None,
        1,
        SpecLoadCfg::default(),
        &mut gpu,
    )
    .expect("load");
    let state = m.state.as_mut().expect("model state");
    let b = (state.as_mut() as &mut dyn std::any::Any)
        .downcast_mut::<Qwen35Bundle>()
        .expect("a Qwen3.5 bundle");
    let n_layers = b.config.n_layers;
    let dim = b.config.dim;
    let mut gpus = Gpus::single(gpu, n_layers);
    let prompt: Vec<u32> = (0..PROMPT_LEN as u32).map(|i| 1000 + i).collect();
    // A forward error keeps the embeddings; the next text prompt frees them.
    // A capturing device makes the image chunk refuse before any write.
    let ptr = begin_image(b, &mut gpus, &prompt);
    gpus.devices[0].graphs.capture_mode = true;
    let err = run_epoch(b, &mut gpus, MeshRoute::Prefill, &prompt, 0);
    gpus.devices[0].graphs.capture_mode = false;
    assert!(
        err.as_ref()
            .is_err_and(|e| e.contains("cannot take this chunk route")),
        "a capturing image chunk must refuse: {err:?}"
    );
    assert!(b.engine.has_vl_prefill() && !pooled(&mut gpus, dim, ptr));
    b.begin_prompt(&mut gpus, &prompt[ROWS..], 0)
        .expect("text prompt");
    assert!(
        !b.engine.has_vl_prefill() && pooled(&mut gpus, dim, ptr),
        "begin_prompt"
    );

    // A rank reset (abort, failed request).
    let ptr = begin_image(b, &mut gpus, &prompt);
    let ep = epoch(&gpus, MeshRoute::Prefill, 0, 1);
    let gpu = &mut gpus.devices[0];
    let input = EpochInput {
        tokens: &prompt[..1],
        route: MeshRoute::Prefill,
        route_rows: 1,
        head: None,
        device_token: None,
        edge_epochs: Vec::new(),
        lanes: None,
    };
    b.with_bindings(input, &mut |bind| bind.reset_rank(0, gpu, &ep))
        .expect("reset_rank");
    assert!(
        !b.engine.has_vl_prefill() && pooled(&mut gpus, dim, ptr),
        "reset_rank"
    );

    // A session reset.
    let ptr = begin_image(b, &mut gpus, &prompt);
    b.reset_session_state(&mut gpus.devices[0])
        .expect("reset_session_state");
    assert!(
        !b.engine.has_vl_prefill() && pooled(&mut gpus, dim, ptr),
        "reset_session_state"
    );

    // The prompt end.
    let ptr = begin_image(b, &mut gpus, &prompt);
    run_epoch(b, &mut gpus, MeshRoute::Prefill, &prompt, 0).expect("image prefill");
    assert!(b.engine.has_vl_prefill() && !pooled(&mut gpus, dim, ptr));
    b.prompt_rows_done(&mut gpus, &prompt, PROMPT_LEN)
        .expect("prompt_rows_done");
    assert!(
        !b.engine.has_vl_prefill() && pooled(&mut gpus, dim, ptr),
        "prompt_rows_done"
    );
    assert!(b.engine.live_has_media());

    // The engine free (unload).
    let ptr = begin_image(b, &mut gpus, &prompt);
    let engine = std::mem::replace(&mut b.engine, Qwen35EngineState::new(&b.config));
    engine.free_gpu(&mut gpus.devices[0]);
    assert!(pooled(&mut gpus, dim, ptr), "Qwen35EngineState::free_gpu");

    let mut gpu = gpus.devices.pop().expect("device");
    hipfire_loader::unload_model(m, &mut gpu).expect("unload");
}

/// Decode rows of each conversation in the lane test.
const STEPS: usize = 7;
/// Lane tags of the two conversations; `tag - 1` indexes their arrays.
const IMAGE: u64 = 1;
const TEXT: u64 = 2;
/// Most a lane logit may differ from the resident decode of the same row
/// (the shared lane forward is not row-exact; a wrong phase is far off).
/// Calibrated on gfx1151 with qwen3.5-0.8b.mq4 (HIPF-2139): the largest
/// correct row differs by 0.137; the killed phase and pos3 mutants by 0.94+.
const LOGIT_TOLERANCE: f32 = 0.5;

/// Teacher-forced decode tokens of a conversation.
fn decode_tokens(seed: u32) -> Vec<u32> {
    (0..STEPS as u32)
        .map(|i| 2000 + (seed * 131 + i * 37) % 5000)
        .collect()
}

/// Prefill `prompt` (the image prompt when `image`) on the reset resident
/// state.
fn prefill(b: &mut Qwen35Bundle, gpus: &mut Gpus, prompt: &[u32], image: bool) {
    b.reset_session_state(&mut gpus.devices[0])
        .expect("reset_session_state");
    if image {
        begin_image(b, gpus, prompt);
    } else {
        b.begin_prompt(gpus, prompt, 0).expect("text prompt");
    }
    run_epoch(b, gpus, MeshRoute::Prefill, prompt, 0).expect("prefill");
    b.prompt_rows_done(gpus, prompt, prompt.len())
        .expect("prompt_rows_done");
}

/// The logits of each row of `tokens` decoded after `prompt` on the resident
/// state (`forward_scratch_mrope`).
fn resident_decode(
    b: &mut Qwen35Bundle,
    gpus: &mut Gpus,
    prompt: &[u32],
    image: bool,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    prefill(b, gpus, prompt, image);
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            run_epoch(b, gpus, MeshRoute::Decode, &[token], prompt.len() + i).expect("decode");
            gpus.devices[0]
                .download_f32(&b.scratch.logits)
                .expect("logits")
        })
        .collect()
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

#[test]
#[ignore = "needs a HIP GPU and a Qwen3.5 model"]
fn image_lane_decodes_as_the_resident_state() {
    let Some(path) = model() else { return };
    let mut gpu = rdna_compute::Gpu::init().expect("Gpu::init");
    // Engine lanes swap VMM KV owners with the resident state.
    let mut m = hipfire_loader::load_model_with_kv_backend(
        &path,
        512,
        None,
        hipfire_config::Deepseek4ComputePlacement::Single,
        None,
        None,
        Some("vmm"),
        None,
        None,
        1,
        SpecLoadCfg::default(),
        &mut gpu,
    )
    .expect("load");
    let state = m.state.as_mut().expect("model state");
    let b = (state.as_mut() as &mut dyn std::any::Any)
        .downcast_mut::<Qwen35Bundle>()
        .expect("a Qwen3.5 bundle");
    let mut gpus = Gpus::single(gpu, b.config.n_layers);
    let image: Vec<u32> = (0..PROMPT_LEN as u32).map(|i| 1000 + i).collect();
    let text: Vec<u32> = (0..40).map(|i| 3000 + 7 * i).collect();
    let tokens = [decode_tokens(1), decode_tokens(2)];
    let reference = [
        resident_decode(b, &mut gpus, &image, true, &tokens[0]),
        resident_decode(b, &mut gpus, &text, false, &tokens[1]),
    ];

    b.stage_engine_lanes(&mut gpus.devices[0], 2, false, None)
        .expect("stage lanes");
    // Two greedy rows share one lane forward (`run_lane_epoch` `LaneRows`);
    // a lone row runs the one-row exact step.
    assert_eq!(
        b.engine_lanes_exact(2).map(|ack| ack.exact_greedy),
        Some(false)
    );
    for (tag, prompt, image) in [(IMAGE, &image, true), (TEXT, &text, false)] {
        prefill(b, &mut gpus, prompt, image);
        let seed = tokens[tag as usize - 1][0];
        MeshLanes::park(b, &mut gpus, tag, prompt, &[], seed, STEPS).expect("park");
    }
    let both: &[u64] = &[IMAGE, TEXT];
    let schedule = [
        both,
        both,
        &[IMAGE],
        both,
        &[TEXT],
        both,
        &[IMAGE],
        both,
        &[TEXT],
    ];
    let mut next = [0; 2];
    let mut failed = Vec::new();
    for (step, tags) in schedule.iter().enumerate() {
        let rows: Vec<_> = tags
            .iter()
            .map(|&tag| {
                let conv = tag as usize - 1;
                (tag, tokens[conv][next[conv]], LanePick::GreedyLogits)
            })
            .collect();
        let outs = MeshLanes::step_lanes(b, &mut gpus, &rows).expect("lane step");
        for (&tag, out) in tags.iter().zip(outs) {
            let conv = tag as usize - 1;
            let DecodeOut::Logits(got) = out else {
                panic!("step {step}: lane {tag} returned no logits");
            };
            let want = &reference[conv][next[conv]];
            let diff = got
                .iter()
                .zip(want)
                .fold(0f32, |m, (g, w)| m.max((g - w).abs()));
            let line = format!(
                "step {step} lane {tag} row {} of {} rows: max |dlogit| {diff:.4}, top1 {} vs resident {}",
                next[conv],
                tags.len(),
                argmax(&got),
                argmax(want)
            );
            eprintln!("{line}");
            if diff.is_nan() || diff > LOGIT_TOLERANCE || argmax(&got) != argmax(want) {
                failed.push(line);
            }
            next[conv] += 1;
        }
    }
    assert_eq!(next, [STEPS; 2]);
    assert!(
        failed.is_empty(),
        "lane rows off the resident decode:\n{}",
        failed.join("\n")
    );

    // The unpark brings the conversation's images back: the next image turn
    // continues it.
    let kept: Vec<u32> = image.iter().chain(&tokens[0]).copied().collect();
    MeshLanes::unpark(b, &mut gpus, IMAGE, &kept, None).expect("unpark");
    let mut turn = kept.clone();
    turn.push(42);
    assert_eq!(
        b.engine
            .plan_media_reuse(&turn, &image_identity(), b.kv_cache.compact_offset),
        kept.len()
    );

    let mut gpu = gpus.devices.pop().expect("device");
    hipfire_loader::unload_model(m, &mut gpu).expect("unload");
}
