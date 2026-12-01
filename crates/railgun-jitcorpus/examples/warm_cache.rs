// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! CPU-only: compile every hipcc module of one embedded program into a private hot cache with the
//! runtime's own recipe, so `railgun-jit-corpus from-cache --cache <dir>` can certify it with no
//! device. Needs only the device compiler (hipcc); loads no GPU.
//!
//! ```text
//! cargo run -p railgun-jitcorpus --example warm_cache -- \
//!     --arch gfx1151 --program inkling2-owned-decode-f16-gfx1151 --cache DIR
//! ```
//!
//! The compile is `KernelCompiler::compile_for_symbol` under `HIPFIRE_KERNEL_CACHE=DIR`, the call
//! the runtime makes at first use (`railgun-jit-corpus verify-install` makes it too), so the hot
//! cache entries carry the runtime's current key and the loaded object is the corpus object.
use std::path::PathBuf;

use railgun_jitcorpus::{inventory, plan, EMBEDDED_PROGRAMS};
use rdna_compute::KernelCompiler;

fn main() -> Result<(), String> {
    let mut arch = None;
    let mut program = None;
    let mut cache = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--arch" => arch = Some(value),
            "--program" => program = Some(value),
            "--cache" => cache = Some(PathBuf::from(value)),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let arch = arch.ok_or("--arch")?;
    let program = program.ok_or("--program")?;
    let cache = cache.ok_or("--cache")?;
    let embedded = EMBEDDED_PROGRAMS
        .iter()
        .find(|p| p.id == program && p.arch == arch)
        .ok_or(format!("no embedded program `{program}` for {arch}"))?;
    railgun_jitcorpus::install_product_defaults()?;
    std::fs::create_dir_all(&cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let cache = std::fs::canonicalize(&cache).map_err(|e| e.to_string())?;
    std::env::set_var("HIPFIRE_KERNEL_CACHE", &cache);
    let mut inv = inventory()?;
    inv.programs.clear();
    inv.railgun_kernels.archs.retain(|a| a == &arch);
    inv.add_program_nodes(embedded.id, &arch, embedded.jsonl)?;
    let plan = plan(&inv, &arch)?;
    let mut compiler =
        KernelCompiler::new(&arch, plan.extra_flags.clone()).map_err(|e| format!("{arch}: {e}"))?;
    for entry in &plan.entries {
        let symbol = entry.symbols.first().copied().unwrap_or(entry.module);
        let path = compiler
            .compile_for_symbol(entry.module, entry.source(), symbol)
            .map_err(|e| format!("{}: {e}", entry.module))?;
        println!("{} {}", entry.module, path.display());
    }
    Ok(())
}
