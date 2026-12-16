// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Muse Glimmer's inline DFlash on the engine loop: the load's drafter as the
//! engine's speculator ([`GlimmerDflash`]) and the route's `done` fields.

use hipfire_arch_muse_glimmer::dflash::GlimmerDflash;
use hipfire_loader::LoadedModel;
use rdna_compute::Gpu;

/// Attach the load's DFlash drafter as the engine's speculator: a Glimmer
/// load with a drafter on the bundle gets a [`GlimmerDflash`].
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
    m.speculator = Some(Box::new(GlimmerDflash::new(block, ctx_capacity, guard_on)));
}

/// The legacy DFlash fields of a greedy speculative Glimmer `done`.
pub fn stamp_greedy(done: &mut serde_json::Value, s: &super::spec::SpecDone) {
    stamp(done, s, "greedy");
}

/// The legacy DFlash fields of a `ChainSampled` speculative Glimmer `done`.
pub fn stamp_chain_sampled(done: &mut serde_json::Value, s: &super::spec::SpecDone) {
    stamp(done, s, "chain_sampled");
}

fn stamp(done: &mut serde_json::Value, s: &super::spec::SpecDone, mode: &str) {
    done["dflash_mode"] = mode.into();
    // `cycles`, `tau` and the profit guard's fields (`GlimmerDflash::done_fields`):
    // the engine tally also counts the guard's AR steps as windows.
    if let Some(serde_json::Value::Object(fields)) = &s.fields {
        for (key, value) in fields {
            done[key] = value.clone();
        }
    }
}
