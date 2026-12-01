// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline (no GPU) certification gate of the EXPERT-M1 one-row expert object on exact gfx1151 (Halo), the
//! object the owned decode program binds in place of the incumbent `nt4r1`
//! (`moe_grouped_qt44_a8_sym_gfx11_nt4r1`, Unknown on gfx1151).
//!
//! The runtime `KernelCompiler` builds the exact module source the owned bind loads
//! ([`rdna_compute::moe_grouped_qt44_iu4::expert_m1`]) for gfx1151, the radiowave sidecar is attached, and
//! `railgun-cert certify` must report both entries Conditional with exactly the sealed expert pointer table
//! witness (table at kernarg +0, bound `n_experts` kernarg u32 at +68, 8-byte entries), nothing unresolved,
//! no guard, no indexed effect, sidecar differential pass; the incumbent of the same ABI stays refused
//! (`sealed-guard-cyclic-prefix` + `base-memory-derived`): the positive control that the gate can fail. The
//! 72-byte kernarg ABI must be the incumbent's. The build must be deterministic.
//!
//! Skipped with a printed reason when no hipcc resolves. Run:
//!
//!   cargo test -p rdna-compute --release --test inkling2_expert_m1_halo_cert -- --nocapture

use std::path::PathBuf;

use railgun_cert::{
    certify, KernelRecord, Receipt, SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, STATUS_UNKNOWN,
    WITNESS_SEALED_TABLE,
};
use rdna_compute::moe_grouped_qt44_iu4::{
    expert_m1, symbol_a8_gfx11, A8_GFX11_MODULE, A8_GFX11_SRC,
};
use rdna_compute::KernelCompiler;

/// The grouped-sym 12-argument ABI: six pointers, six `i32`s.
const KERNARG_SEGMENT: u32 = 72;

fn work_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("halo_m1_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compile `source` for gfx1151 exactly as the JIT does, attach the radiowave sidecar and certify the object.
fn certified(kc: &KernelCompiler, dir: &std::path::Path, module: &str, source: &str) -> Receipt {
    std::fs::create_dir_all(dir).unwrap();
    let src = dir.join(format!("{module}.hip"));
    let obj = dir.join(format!("{module}.hsaco"));
    kc.compile_to_paths(module, source, &src, &obj)
        .unwrap_or_else(|e| panic!("{module}: hipcc: {e}"));
    let side = dir.join(format!("{module}.radiowave.json"));
    kc.certify_radiowave(module, &src, &obj, &side)
        .unwrap_or_else(|e| panic!("{module}: radiowave: {e}"));
    let bytes = std::fs::read(&obj).unwrap();
    let sidecar = std::fs::read_to_string(&side).unwrap();
    let r = certify(&bytes, Some(&sidecar)).unwrap_or_else(|e| panic!("{module}: certify: {e}"));
    assert_eq!(r.arch, "gfx1151", "{module}");
    r
}

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing from {:?}", r.railgun.kernels.len()))
}

fn rules(k: &KernelRecord) -> Vec<&str> {
    let mut by: Vec<&str> = k.unresolved.iter().map(|u| u.rule.as_str()).collect();
    by.sort_unstable();
    by.dedup();
    by
}

fn gate() -> Option<KernelCompiler> {
    if KernelCompiler::local_toolchain_id().is_none() {
        eprintln!("SKIP: no hipcc resolves");
        return None;
    }
    // Keep the compiler's cache side effects out of $HOME (the only test of this file that builds a
    // KernelCompiler).
    let home = work_dir("home");
    std::fs::create_dir_all(home.join("cache")).unwrap();
    std::env::set_var("HIPFIRE_KERNEL_CACHE", home.join("cache"));
    std::env::set_var("HIPFIRE_HOME", home.join("home"));
    Some(KernelCompiler::new("gfx1151", String::new()).expect("gfx1151 compiler"))
}

#[test]
fn the_halo_expert_m1_entries_certify_sealed_table_conditional_and_the_incumbent_stays_refused() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("cert");
    let m1 = certified(&kc, &dir.join("m1"), expert_m1::MODULE, expert_m1::SRC);
    println!("expert_m1 gfx1151 object {}", m1.object_sha256);
    let inc = certified(&kc, &dir.join("inc"), A8_GFX11_MODULE, A8_GFX11_SRC);
    let nt4r1 = symbol_a8_gfx11(4, 1).expect("nt4r1");
    let ik = kernel(&inc, nt4r1);
    println!(
        "incumbent {nt4r1} object {} status {} {:?}",
        inc.object_sha256,
        ik.status,
        rules(ik)
    );
    // Positive control: nt4r1 on gfx1151 is refused (the table-base load sits behind a loop-carried prefix
    // before the `e < E` guard, and its weight loads go through table-loaded pointers).
    assert_eq!(ik.status, STATUS_UNKNOWN, "{nt4r1}");
    assert_eq!(
        rules(ik),
        ["base-memory-derived", "sealed-guard-cyclic-prefix"],
        "{nt4r1}"
    );
    for (symbol, reads) in [
        (expert_m1::SYMBOL_GU, 27usize),
        (expert_m1::SYMBOL_DOWN, 15),
    ] {
        let k = kernel(&m1, symbol);
        println!(
            "{symbol}: status {} reads {} unresolved {:?}",
            k.status,
            k.sealed_tables.first().map_or(0, |t| t.accesses.len()),
            k.unresolved
        );
        assert_eq!(k.status, STATUS_CONDITIONAL, "{symbol}: {:?}", k.unresolved);
        assert!(k.unresolved.is_empty(), "{symbol}");
        assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE], "{symbol}");
        assert!(
            k.guards.is_empty() && k.indexed_effects.is_empty(),
            "{symbol}"
        );
        assert_eq!(k.differential.status, "pass", "{symbol}");
        assert!(
            k.validate_case(&m1.object_sha256, &m1.device_elf_sha256, &m1.arch)
                .is_ok(),
            "{symbol}"
        );
        // The ABI is the incumbent's: the same 72-byte kernarg segment.
        assert_eq!(k.kernarg_size, KERNARG_SEGMENT, "{symbol}: ABI");
        assert_eq!(ik.kernarg_size, KERNARG_SEGMENT, "{nt4r1}: ABI");
        let [t] = &k.sealed_tables[..] else {
            panic!("{symbol}: one table, got {:?}", k.sealed_tables)
        };
        assert_eq!(t.table_arg_offset, 0, "{symbol}");
        assert_eq!(
            (t.bound_kind.as_str(), t.bound_value, t.entry_bytes),
            (SEALED_BOUND_KERNARG, 68, 8),
            "{symbol}"
        );
        assert_eq!(t.accesses.len(), reads, "{symbol}");
    }
    // The build is deterministic: the object the JIT loads is the object the receipt was cut for.
    let again = certified(&kc, &dir.join("again"), expert_m1::MODULE, expert_m1::SRC);
    assert_eq!(again.object_sha256, m1.object_sha256);
    assert_eq!(again.device_elf_sha256, m1.device_elf_sha256);
}
