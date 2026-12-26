// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Muse Glimmer's inline DFlash on the engine loop: the load's drafter as the
//! engine's speculator (the shared window policy over [`GlimmerDflashOps`])
//! and the route's `done` fields.

use hipfire_arch_muse_glimmer::dflash::GlimmerDflashOps;
use hipfire_loader::LoadedModel;
use rdna_compute::Gpu;

/// Attach the load's DFlash drafter as the engine's speculator: a Glimmer
/// load with a drafter on the bundle gets [`GlimmerDflashOps::speculator`].
pub fn attach(m: &mut LoadedModel, gpu: &Gpu) {
    if m.speculator.is_some() {
        return;
    }
    let Some((block, ctx_capacity)) = m
        .muse_glimmer()
        .and_then(|b| Some((b.drafter.as_ref()?.config.block_size, b.state.max_seq)))
    else {
        return;
    };
    // Timing-distorting diagnostics turn the guard off, as on the legacy loop.
    let diag = [
        "HIPFIRE_GLIMMER_SPEC_DIAG",
        "HIPFIRE_GLIMMER_DEVICE_CAPTURE_AUDIT",
    ]
    .iter()
    .any(|v| hipfire_config::developer_var(v).ok().as_deref() == Some("1"));
    let guard_on = gpu.flags.glimmer_spec_profit_guard && !diag;
    m.speculator = Some(Box::new(GlimmerDflashOps::speculator(
        block,
        ctx_capacity,
        guard_on,
    )));
}

/// The legacy DFlash fields of a greedy speculative Glimmer `done`.
pub fn stamp_greedy(done: &mut serde_json::Value, s: &super::spec::SpecDone) {
    stamp(done, s, "greedy");
}

/// The legacy DFlash fields of a `ChainSampled` speculative Glimmer `done`.
pub fn stamp_chain_sampled(done: &mut serde_json::Value, s: &super::spec::SpecDone) {
    stamp(done, s, "chain_sampled");
}

/// The DFlash-2 (`arch_id` 20) fields of a greedy speculative Glimmer `done`.
pub fn stamp_dflash2_greedy(done: &mut serde_json::Value, s: &super::spec::SpecDone) {
    stamp_dflash2(done, s, "dflash2_greedy");
}

/// The DFlash-2 (`arch_id` 20) fields of a sampled speculative Glimmer `done`.
pub fn stamp_dflash2_sampled(done: &mut serde_json::Value, s: &super::spec::SpecDone) {
    stamp_dflash2(done, s, "dflash2_sampled");
}

fn stamp_dflash2(done: &mut serde_json::Value, s: &super::spec::SpecDone, mode: &str) {
    done["dflash_mode"] = mode.into();
    let windows = s.tally.windows;
    let accepted = s.tally.accepted;
    let tau = if windows > 0 {
        (accepted + windows) as f64 / windows as f64
    } else {
        1.0
    };
    done["cycles"] = windows.into();
    done["tau"] = ((tau * 1000.0).round() / 1000.0).into();
    done["dflash_windows"] = windows.into();
    done["dflash_accepted"] = accepted.into();
    done["dflash_block"] = s.block.into();
    if let Some(serde_json::Value::Object(fields)) = &s.fields {
        for (key, value) in fields {
            done[key] = value.clone();
        }
    }
}

fn stamp(done: &mut serde_json::Value, s: &super::spec::SpecDone, mode: &str) {
    done["dflash_mode"] = mode.into();
    // `cycles`, `tau` and the profit guard's fields (`DflashWindow::done_fields`):
    // the engine tally also counts the guard's AR steps as windows.
    if let Some(serde_json::Value::Object(fields)) = &s.fields {
        for (key, value) in fields {
            done[key] = value.clone();
        }
    }
}
