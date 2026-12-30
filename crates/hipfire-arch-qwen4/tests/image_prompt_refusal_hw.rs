// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! A refused Qwen4 engine image prompt frees its visual rows and names the
//! check that refused it (HIPF-2024).
//!
//! `begin_multimodal_prompt` gets a valid one-image plan three times on a
//! Flash-Next load without a vision tower:
//!
//! 1. A prompt one token longer than `max_seq_len` fails the context bound.
//! 2. Visual rows with one partial row fail the row-width bound.
//! 3. A prompt of exactly `max_seq_len` tokens passes both bounds and fails
//!    the tower check after the reset.
//!
//! Each refusal must give its own error text and return the visual rows to the
//! buffer pool. A freed buffer goes back to its pool bucket, and the pool
//! gives the best fit, newest first (`rdna_compute::pool`). Thus the next
//! allocation of the same size returns the same pointer. A leaked buffer
//! cannot come back.
//!
//! `#[ignore]`d: it needs one HIP GPU and the Flash-Next artifact named by
//! `HIPFIRE_IMAGE_PROMPT_MODEL` (with its PLE sidecar). Run it under
//! `halo-gpu-run`, one test thread.

use hipfire_arch_qwen4::bundle::Qwen4Bundle;
use hipfire_arch_qwen4::vision::{IMAGE_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID};
use hipfire_arch_qwen4::Qwen4KvBackend;
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared, Qwen4SessionSeed};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::mesh_family::MeshFamily;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::tokenizer::Tokenizer;
use hipfire_runtime::vision::{
    build_mrope_positions, EmbedSplicePlan, ImageFingerprint, ImageSpan, MediaIdentity, MediaSlot,
    MropeSchedule, PrefillMedia, SpliceSpan, DEFAULT_MROPE_SECTION,
};
use rdna_compute::{DType, Gpu};

const MODEL_ENV: &str = "HIPFIRE_IMAGE_PROMPT_MODEL";
const MAX_SEQ: usize = 256;
/// A 4x4 patch grid at merge 2: four visual rows after two text tokens.
const IMAGE: ImageSpan = ImageSpan {
    start: 3,
    len: 4,
    grid_h: 4,
    grid_w: 4,
};
const BOUNDS: &str = "visual embedding width or context length is invalid";
const NO_TOWER: &str = "vision sidecar is not loaded";

/// Load the model as `hipfire serve` loads it, with its session cache.
fn load(model: &str) -> (Qwen4Bundle, Gpu) {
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
        state_quant: None,
        spec: SpecLoadCfg::default(),
        native_mtp: false,
        max_k: 0,
    };
    let session = Qwen4SessionSeed {
        tokenizer: &tokenizer,
        chat_template: None,
    };
    let loaded =
        load_qwen4_rank(&mut gpu, None, &shared, None, Some(session), source).expect("load");
    (loaded.bundle, gpu)
}

/// `len` tokens with the framed image of [`IMAGE`]; text elsewhere.
fn prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| match i {
            i if i == IMAGE.start - 1 => VISION_START_TOKEN_ID,
            i if (IMAGE.start..IMAGE.start + IMAGE.len).contains(&i) => IMAGE_TOKEN_ID,
            i if i == IMAGE.start + IMAGE.len => VISION_END_TOKEN_ID,
            i => 1000 + i as u32,
        })
        .collect()
}

/// Begin `prompt` with a valid plan and `numel` visual floats. Returns the
/// error text, after it checks that the visual rows went back to the pool.
fn refusal(bundle: &mut Qwen4Bundle, gpus: &mut Gpus, prompt: &[u32], numel: usize) -> String {
    let gpu = &mut gpus.devices[0];
    let visual = gpu.alloc_tensor(&[numel], DType::F32).expect("visual rows");
    let ptr = visual.buf.as_ptr() as usize;
    let mrope = MropeSchedule::from_positions(
        0,
        build_mrope_positions(prompt.len(), &[IMAGE], 2),
        DEFAULT_MROPE_SECTION,
    );
    let span = SpliceSpan {
        slot_start: IMAGE.start,
        len: IMAGE.len,
        emb_row_start: 0,
    };
    let media = PrefillMedia {
        plan: EmbedSplicePlan::new(vec![span], 0, prompt.len(), Some(mrope)).expect("plan"),
        visual_embeds: Some(visual),
        identity: MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint([7; 32]),
            slot_start: IMAGE.start,
            len: IMAGE.len,
        }]),
    };
    let error = bundle
        .begin_multimodal_prompt(gpus, prompt, 0, Some(media))
        .expect_err("the image prompt must refuse");
    assert!(!bundle.image_context_active(), "{error}: image attached");
    let gpu = &mut gpus.devices[0];
    let probe = gpu.alloc_tensor(&[numel], DType::F32).expect("probe");
    let pooled = probe.buf.as_ptr() as usize == ptr;
    gpu.free_tensor(probe).expect("free probe");
    assert!(
        pooled,
        "{error}: the visual rows did not go back to the pool"
    );
    error
}

#[test]
#[ignore = "needs a HIP GPU and a Flash-Next artifact"]
fn image_prompt_refusals_free_the_visual_rows() {
    let model = std::env::var(MODEL_ENV).unwrap_or_else(|_| panic!("set {MODEL_ENV}"));
    let (mut bundle, gpu) = load(&model);
    assert!(bundle.vision.is_none(), "the rank load attached a tower");
    let max_seq = bundle.state.max_seq_len;
    let hidden = bundle.config.hidden_size;
    let whole = IMAGE.len * hidden;
    let mut gpus = Gpus::single(gpu, bundle.config.num_hidden_layers);

    let long = refusal(&mut bundle, &mut gpus, &prompt(max_seq + 1), whole);
    assert!(long.contains(BOUNDS), "context bound: {long}");
    let partial = refusal(&mut bundle, &mut gpus, &prompt(32), whole + 1);
    assert!(partial.contains(BOUNDS), "row-width bound: {partial}");
    let tower = refusal(&mut bundle, &mut gpus, &prompt(max_seq), whole);
    assert!(tower.contains(NO_TOWER), "tower check: {tower}");
}
