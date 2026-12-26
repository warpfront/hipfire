// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Every exit of a Qwen3.5 engine image prompt frees its device embeddings
//! once (HIPF-1657): a forward error keeps them for the rerun, and the prompt
//! end, a text prompt, a rank reset, a session reset and the engine free each
//! return them to the buffer pool. An image conversation never moves to a lane.
//!
//! A freed buffer goes back to its pool bucket (LIFO), so the next allocation
//! of the same size returns the same pointer; a buffer the engine still holds
//! (or leaked) cannot come back.
//!
//! `#[ignore]`d: needs a HIP GPU and `~/.hipfire/models/qwen3.5-0.8b.mq4`
//! (or `HIPFIRE_QWEN35_MODEL`):
//!
//! ```text
//! cargo test --release -p hipfire-generate --test qwen35_vl_engine_release_hw -- --ignored
//! ```

use hipfire_arch_qwen35::engine::Qwen35EngineState;
use hipfire_arch_qwen35::Qwen35Bundle;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::lane_store::LaneStateFamily;
use hipfire_runtime::loader_api::SpecLoadCfg;
use hipfire_runtime::mesh_family::{EpochInput, LaneTransferError, MeshFamily};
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

/// Run one epoch of `prompt[start..start + rows]` on the resident state.
fn run_epoch(
    b: &mut Qwen35Bundle,
    gpus: &mut Gpus,
    prompt: &[u32],
    start: usize,
    rows: usize,
) -> Result<(), String> {
    let ep = epoch(gpus, MeshRoute::Prefill, start, rows);
    let gpu = &mut gpus.devices[0];
    let input = EpochInput {
        tokens: &prompt[start..start + rows],
        route: MeshRoute::Prefill,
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

/// Begin the image prompt with fresh embeddings; returns their pointer.
fn begin_image(b: &mut Qwen35Bundle, gpus: &mut Gpus, prompt: &[u32]) -> usize {
    let dim = b.config.dim;
    let embeds = gpus.devices[0]
        .alloc_tensor(&[ROWS, dim], DType::F32)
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
        identity: MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint([7; 32]),
            slot_start: 0,
            len: ROWS,
        }]),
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
    let err = run_epoch(b, &mut gpus, &prompt, 0, PROMPT_LEN);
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

    // The prompt end; the image conversation then refuses a lane.
    let ptr = begin_image(b, &mut gpus, &prompt);
    run_epoch(b, &mut gpus, &prompt, 0, PROMPT_LEN).expect("image prefill");
    assert!(b.engine.has_vl_prefill() && !pooled(&mut gpus, dim, ptr));
    b.prompt_rows_done(&mut gpus, &prompt, PROMPT_LEN)
        .expect("prompt_rows_done");
    assert!(
        !b.engine.has_vl_prefill() && pooled(&mut gpus, dim, ptr),
        "prompt_rows_done"
    );
    assert!(b.engine.live_has_media());
    match b.transfer_to_lane(&mut gpus, 0, PROMPT_LEN, &prompt, &[]) {
        Err(LaneTransferError::Refused(why)) if why.contains("image conversation") => {}
        other => panic!("an image conversation moved to a lane: {other:?}"),
    }

    // The engine free (unload).
    let ptr = begin_image(b, &mut gpus, &prompt);
    let engine = std::mem::replace(&mut b.engine, Qwen35EngineState::new(&b.config));
    engine.free_gpu(&mut gpus.devices[0]);
    assert!(pooled(&mut gpus, dim, ptr), "Qwen35EngineState::free_gpu");

    let mut gpu = gpus.devices.pop().expect("device");
    hipfire_loader::unload_model(m, &mut gpu).expect("unload");
}
