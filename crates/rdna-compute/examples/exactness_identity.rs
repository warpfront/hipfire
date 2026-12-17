// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Print the exactness identity of this machine's hipcc for `<arch>` (no GPU needed): the
//! `hipcc --version` line, the digest of the compile inputs, the recipe overrides in force,
//! and the `.text` digest of each named registry module's object (built through the compiler
//! path a load uses, into the process's kernel cache).
//!
//! `exactness_identity <arch> [module...]`
//! `exactness_identity <arch> --all [--jobs N]`: every registry module of the arch, one line
//! `module <name> <sha256 of the object> <sha256 of its .text>` each (sorted), for comparing
//! two machines' builds of the whole registry.
//!
//! These are the values a `QualifiedToolchain` row of `rdna_compute::exactness_toolchain` is
//! qualified with: run it on the machine the claim's receipts ran on, under the claim's
//! toolchain, and copy the digest lines into the row with the receipts.

use rdna_compute::{kernel_registry, FeatureFlags, KernelCompiler};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn all_modules(arch: &str, flags: &str, jobs: usize) {
    let entries = kernel_registry::corpus_entries(arch, flags).expect("registry");
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::<String>::new());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                let mut compiler =
                    KernelCompiler::new(arch, flags.to_owned()).expect("kernel compiler");
                loop {
                    let Some(entry) = entries.get(next.fetch_add(1, Ordering::SeqCst)) else {
                        break;
                    };
                    let line = match compiler.compile_for_symbol(
                        entry.module,
                        entry.source(),
                        entry.symbols[0],
                    ) {
                        Ok(path) => {
                            let image = std::fs::read(path).expect("object");
                            let text = rdna_compute::exactness_toolchain::text_section_sha256(
                                &image, arch,
                            )
                            .unwrap_or_else(|reason| format!("ERR({reason})"));
                            format!(
                                "module {} {:x} {text}",
                                entry.module,
                                Sha256::digest(&image)
                            )
                        }
                        Err(error) => format!("module {} ERR {error}", entry.module),
                    };
                    lines.lock().unwrap().push(line);
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    println!("{}", lines.join("\n"));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(arch) = args.get(1) else {
        eprintln!("usage: exactness_identity <arch> [module...|--all [--jobs N]]");
        std::process::exit(2);
    };
    let flags = FeatureFlags::default_hipcc_extra_flags(arch);
    if args.get(2).map(String::as_str) == Some("--all") {
        let jobs = args
            .iter()
            .position(|a| a == "--jobs")
            .and_then(|i| args.get(i + 1))
            .and_then(|n| n.parse().ok())
            .unwrap_or(4);
        all_modules(arch, &flags, jobs);
        return;
    }
    let mut compiler = KernelCompiler::new(arch, flags).expect("kernel compiler");
    let identity = compiler.exactness_toolchain(true);
    println!("arch {arch}");
    println!("version {}", compiler.toolchain_id());
    match compiler.exactness_compile_inputs() {
        Ok(digest) => println!("inputs {digest}"),
        Err(reason) => println!("inputs ERR {reason}"),
    }
    println!("identity {identity:?}");
    for module in &args[2..] {
        match compiler.exactness_module_text_digest(module) {
            Ok(digest) => println!("object {module} {digest}"),
            Err(reason) => println!("object {module} ERR {reason}"),
        }
    }
}
