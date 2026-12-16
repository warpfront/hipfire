// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

fn main() {
    // Declared on every path, feature on or off, any target, so a later
    // `cfg(pm_cpu_qt53)` never trips `unexpected_cfgs`. This script is hermetic:
    // no tool processes, no regeneration, no network.
    println!("cargo::rustc-check-cfg=cfg(pm_cpu_qt53)");
    println!("cargo::rerun-if-changed=build.rs");
}
