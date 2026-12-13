// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! An abort polled during an MTP-family speculative prefill is a cancel, not
//! an error (warpfront/hipfire#822).
//!
//! `Speculator::prefill` must return `Ok(PrefillOutcome::Aborted)` for a client
//! abort: the daemon's spec route rolls back and emits the `aborted` +
//! `done(aborted)` pair on that arm, while every `Err` becomes a
//! `class=validation` error terminal. A real failure (an empty prompt) must
//! stay an `Err`.
//!
//! These ignored tests need a real HIP GPU and a model under `~/.hipfire/models`.
//! Run the singleton cases with:
//!
//! ```text
//! cargo test --release -p hipfire-generate --test spec_prefill_abort_hw -- --ignored --skip qwen4_resident_prefill_abort_restores_pending_hidden --test-threads=1
//! ```
//!
//! - DSpark: `qwen3-8b.mq4` with its `-dspark` sidecar;
//! - Qwen4 native MTP: `qwen3.8-flash-next-gptq3.mq4`;
//! - Qwen3.5 MTP: `qwen3.8-27b.mq4-xt` with its `.mtp` sidecar.
//!
//! The resident lane case requires `qwen3.8-flash-next-base.mq4-xts` and its
//! PLE sidecar. Pin the chunk width to make the abort reach an intermediate tile:
//!
//! ```text
//! HIPFIRE_PREFILL_CHUNK_ROWS=512 HIPFIRE_PLE_FORMAT=q4 cargo test --release -p hipfire-generate --test spec_prefill_abort_hw -- qwen4_resident_prefill_abort_restores_pending_hidden --ignored --exact
//! ```

use hipfire_runtime::loader_api::SpecLoadCfg;
use hipfire_runtime::spec::PrefillOutcome;
use std::cell::Cell;
use std::path::PathBuf;

/// Long enough that every route polls the abort more than once.
const PROMPT_LEN: usize = 2048;

fn model(name: &str) -> Option<String> {
    let path = PathBuf::from(std::env::var("HOME").unwrap_or_default())
        .join(".hipfire/models")
        .join(name);
    if !path.is_file() {
        eprintln!("skip: {} missing", path.display());
        return None;
    }
    Some(path.to_string_lossy().into_owned())
}

fn prompt() -> Vec<u32> {
    let mut state = 0x822u64;
    (0..PROMPT_LEN)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (1000 + (state >> 33) % 99_000) as u32
        })
        .collect()
}

/// Load `path` with `spec`, then: an abort raised at the second poll (after
/// the prefill started) is `Ok(Aborted)`; with `empty_prompt_errs`, an empty
/// prompt (a real failure) is `Err`.
fn check(path: &str, spec: SpecLoadCfg, expected: &str, empty_prompt_errs: bool) {
    let mut gpu = rdna_compute::Gpu::init().expect("Gpu::init");
    let mut m = hipfire_loader::load_model(
        path,
        PROMPT_LEN + 512,
        None,
        None,
        None,
        None,
        1,
        spec,
        &mut gpu,
    )
    .expect("load");
    let speculator = m.speculator.as_mut().expect("speculator loaded");
    assert_eq!(speculator.name(), expected, "speculator route");
    let carrier = hipfire_loader::carrier_for(m.arch_id).expect("carrier");
    let mut guard = carrier
        .spec_target_guard(&mut m.state)
        .expect("spec target guard");
    let target = guard.slot().expect("spec target");

    let tokens = prompt();
    let polls = Cell::new(0usize);
    let abort = || {
        polls.set(polls.get() + 1);
        polls.get() > 1
    };
    let outcome = speculator.prefill(&mut gpu, target, &tokens, &tokens, 0, false, None, &abort);
    assert_eq!(
        outcome,
        Ok(PrefillOutcome::Aborted),
        "{expected}: an abort mid-prefill must be a cancel, not an error"
    );
    assert!(polls.get() > 1, "{expected}: the abort was never raised");

    if empty_prompt_errs {
        let failure = speculator.prefill(&mut gpu, target, &[], &[], 0, false, None, &|| false);
        assert!(
            failure.is_err(),
            "{expected}: an empty prompt must stay an error, got {failure:?}"
        );
    }
}

#[test]
#[ignore = "needs a HIP GPU and qwen3-8b.mq4 with its DSpark sidecar"]
fn dspark_prefill_abort_is_a_cancel() {
    let Some(path) = model("qwen3-8b.mq4") else {
        return;
    };
    let spec = SpecLoadCfg {
        dspark: Some(true),
        mtp: Some(false),
        dflash: Some(false),
        ..SpecLoadCfg::default()
    };
    check(&path, spec, "dspark", true);
}

#[test]
#[ignore = "needs a HIP GPU and qwen3.8-flash-next-gptq3.mq4"]
fn qwen4_native_mtp_prefill_abort_is_a_cancel() {
    let Some(path) = model("qwen3.8-flash-next-gptq3.mq4") else {
        return;
    };
    let spec = SpecLoadCfg {
        mtp: Some(true),
        dspark: Some(false),
        dflash: Some(false),
        ..SpecLoadCfg::default()
    };
    check(&path, spec, "mtp", true);
}

#[test]
#[ignore = "needs a HIP GPU, qwen3.8-flash-next-base.mq4-xts, and HIPFIRE_PREFILL_CHUNK_ROWS=512"]
fn qwen4_resident_prefill_abort_restores_pending_hidden() {
    use hipfire_arch_qwen4::{lane::LaneSpecConfig, mtp_spec::Qwen4MtpDrafter};
    use hipfire_runtime::{
        arch_model::ArchModel,
        prefill_progress::{prompt_phase, scope_with_sink},
        session_cache::SessionRoute,
        spec::Speculator,
    };
    use std::rc::Rc;

    let path = model("qwen3.8-flash-next-base.mq4-xts").expect("Flash-Next MTP fixture");
    let mut gpu = rdna_compute::Gpu::init().expect("Gpu::init");
    let mut m = hipfire_loader::load_model(
        &path,
        PROMPT_LEN + 512,
        None,
        None,
        None,
        None,
        1,
        SpecLoadCfg {
            mtp: Some(true),
            dspark: Some(false),
            dflash: Some(false),
            ..SpecLoadCfg::default()
        },
        &mut gpu,
    )
    .expect("load");
    let mut spec = m.speculator.take().expect("native MTP speculator");
    let target = m.qwen4_mut().expect("Qwen4 target");
    target
        .stage_lanes(
            &mut gpu,
            2,
            2,
            Some(LaneSpecConfig {
                k: 3,
                end_of_turn: None,
                spec_lanes: None,
            }),
        )
        .expect("stage native MTP lanes");
    let tokens = prompt();
    let start = 24;
    let entry = &tokens[..start];
    let seed = spec
        .prefill(&mut gpu, target, entry, entry, 0, false, None, &|| false)
        .expect("prefill previous turn")
        .into_first_token()
        .expect("previous turn seed");
    assert!(spec
        .on_forced_advance(&mut gpu, target, &[seed], start, &|| false)
        .expect("commit previous turn seed"));
    let mut tokens = tokens;
    tokens.insert(start, seed);
    let start = start + 1;
    target.session_commit_live(&tokens[..start]);
    assert_eq!(target.session_plan(&tokens, SessionRoute::Mtp), start);

    fn native(s: &mut dyn Speculator) -> &mut Qwen4MtpDrafter {
        s.drafter_any_mut()
            .and_then(|any| any.downcast_mut())
            .expect("Qwen4 MTP drafter")
    }
    let read_pending = |gpu: &rdna_compute::Gpu, s: &mut dyn Speculator| {
        gpu.hip.device_synchronize().expect("drain pending row");
        gpu.download_raw_bytes(native(s).promotion_parts().unwrap().pending_hidden)
            .expect("read pending row")
    };
    let before = read_pending(&gpu, &mut *spec);
    native(&mut *spec).set_prefill_rewind(Some(start));

    let progress = Rc::new(Cell::new(0));
    let done = progress.clone();
    let _scope = scope_with_sink(
        "warm",
        Some(1),
        Box::new(move |line| {
            let event: serde_json::Value = serde_json::from_slice(line).unwrap();
            done.set(event["done"].as_u64().unwrap());
        }),
    );
    let _phase = prompt_phase();
    assert_eq!(
        spec.prefill(
            &mut gpu,
            target,
            &tokens,
            &tokens[start..],
            start,
            true,
            None,
            &|| progress.get() > 0,
        ),
        Ok(PrefillOutcome::Aborted)
    );
    assert_eq!(progress.get(), 512, "abort after the first full tile");
    assert_eq!(target.state.position, start);
    let after = read_pending(&gpu, &mut *spec);
    assert!(
        after == before,
        "cancel must restore every byte of the pending row before park"
    );
}

#[test]
#[ignore = "needs a HIP GPU and qwen3.8-27b.mq4-xt with its .mtp sidecar"]
fn qwen35_mtp_prefill_abort_is_a_cancel() {
    let Some(path) = model("qwen3.8-27b.mq4-xt") else {
        return;
    };
    let spec = SpecLoadCfg {
        mtp: Some(true),
        dspark: Some(false),
        dflash: Some(false),
        ..SpecLoadCfg::default()
    };
    // The Qwen3.5 drafter does not reject an empty prompt (it returns a seed
    // from stale logits), so this arm checks the abort only.
    check(&path, spec, "mtp", false);
}
