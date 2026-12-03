// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline (no GPU) certification gate of the native qt49 (MQ3G256V2) EXPERT-M1 gate/up one-row expert object
//! `moe_grouped_qt49_a8_sym_m1_gu` on the three exact arches the eager / owned / Redline decode routes bind it on:
//! gfx1100 (7900 XTX), gfx1201 (R9700) and gfx1151 (Halo, eager product decode and owned scope). It is the qt49 twin of
//! `inkling2_expert_m1_halo_cert.rs`: the runtime `KernelCompiler` builds the exact module source the bind loads
//! ([`rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49`]), the radiowave sidecar is attached, and
//! `railgun-cert certify` must report the entry Conditional with exactly the qt44 M1 entries' sealed expert
//! pointer table witness (table at kernarg +0, bound `n_experts` kernarg u32 at +68, 8-byte entries), nothing
//! unresolved, no guard, no indexed effect, sidecar differential pass, and the incumbent's 72-byte kernarg ABI.
//! The build must be deterministic.
//!
//! This is also the generator of the committed fixtures
//! `crates/railgun-cert/tests/fixtures/inkling_moe_grouped_qt49_a8_sym_m1.<arch>.{hsaco,radiowave.json}`: with
//! `G3O_FIXTURE_OUT=<dir>` the test writes each arch's object and sidecar there under the fixture names
//! (copy them over the committed files; `crates/railgun-cert/tests/inkling_expert_m1.rs` then pins the new
//! SHA-256). Under the toolchain that cut the committed fixtures (the sidecar's `hipcc_version` line equal) the
//! object this test builds must be byte-identical to the committed one; under another toolchain the comparison
//! is printed and not asserted.
//!
//! Skipped with a printed reason when no hipcc resolves. Run:
//!
//!   cargo test -p rdna-compute --release --test inkling2_expert_m1_qt49_cert -- --nocapture
//!   G3O_FIXTURE_OUT=/some/dir cargo test -p rdna-compute --release --test inkling2_expert_m1_qt49_cert -- --nocapture

use std::path::{Path, PathBuf};

use railgun_cert::{
    certify, KernelRecord, Receipt, SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, STATUS_UNKNOWN,
    WITNESS_SEALED_TABLE,
};
use rdna_compute::moe_grouped_qt44_iu4::expert_m1 as m1_qt44;
use rdna_compute::moe_grouped_qt49_a8::{
    expert_m1_qt49, symbol_a8_gfx11, A8_GFX11_MODULE, A8_GFX11_SRC,
};
use rdna_compute::KernelCompiler;

/// The grouped-sym 12-argument ABI: six pointers, six `i32`s.
const KERNARG_SEGMENT: u32 = 72;

/// The exact arches the qt49 twin is certified for.
const ARCHES: [&str; 3] = ["gfx1100", "gfx1201", "gfx1151"];

fn work_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("qt49_m1_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compile `source` for `arch` exactly as the JIT does, attach the radiowave sidecar and certify the object.
/// Returns the receipt with the object and sidecar bytes the receipt was cut for.
fn certified(
    kc: &KernelCompiler,
    arch: &str,
    dir: &Path,
    module: &str,
    source: &str,
) -> (Receipt, Vec<u8>, String) {
    std::fs::create_dir_all(dir).unwrap();
    let src = dir.join(format!("{module}.hip"));
    let obj = dir.join(format!("{module}.hsaco"));
    kc.compile_to_paths(module, source, &src, &obj)
        .unwrap_or_else(|e| panic!("{arch} {module}: hipcc: {e}"));
    let side = dir.join(format!("{module}.radiowave.json"));
    kc.certify_radiowave(module, &src, &obj, &side)
        .unwrap_or_else(|e| panic!("{arch} {module}: radiowave: {e}"));
    let bytes = std::fs::read(&obj).unwrap();
    let sidecar = std::fs::read_to_string(&side).unwrap();
    let r =
        certify(&bytes, Some(&sidecar)).unwrap_or_else(|e| panic!("{arch} {module}: certify: {e}"));
    assert_eq!(r.arch, arch, "{module}");
    (r, bytes, sidecar)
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

fn gate(arch: &str) -> Option<KernelCompiler> {
    if KernelCompiler::local_toolchain_id().is_none() {
        eprintln!("SKIP: no hipcc resolves");
        return None;
    }
    // Keep the compiler's cache side effects out of $HOME: one private home for every test of this file
    // (the tests run concurrently, so the environment is set exactly once).
    static HOME: std::sync::Once = std::sync::Once::new();
    HOME.call_once(|| {
        let home = work_dir("home");
        std::fs::create_dir_all(home.join("cache")).unwrap();
        std::env::set_var("HIPFIRE_KERNEL_CACHE", home.join("cache"));
        std::env::set_var("HIPFIRE_HOME", home.join("home"));
    });
    Some(
        KernelCompiler::new(arch, String::new()).unwrap_or_else(|e| panic!("{arch} compiler: {e}")),
    )
}

fn fixture_path(arch: &str, ext: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../railgun-cert/tests/fixtures")
        .join(format!("inkling_moe_grouped_qt49_a8_sym_m1.{arch}.{ext}"))
}

/// The sidecar as committed: its `source` / `output` header fields reduced to the file basenames (the compiler
/// records the build directory's absolute paths), every other byte unchanged, so the pinned sidecar SHA-256 is a
/// function of the build's content and not of where it ran.
fn fixture_sidecar(sidecar: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(sidecar).expect("sidecar json");
    let mut out = sidecar.to_string();
    for key in ["source", "output"] {
        let path = v[key].as_str().unwrap_or_else(|| panic!("sidecar {key}"));
        let base = Path::new(path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_else(|| panic!("sidecar {key} {path:?} has no file name"));
        let (from, to) = (
            format!("\"{key}\": {}", serde_json::to_string(path).unwrap()),
            format!("\"{key}\": {}", serde_json::to_string(base).unwrap()),
        );
        assert_eq!(out.matches(&from).count(), 1, "sidecar {key} field");
        out = out.replacen(&from, &to, 1);
    }
    out
}

#[test]
fn the_qt49_expert_m1_gate_up_entry_certifies_sealed_table_conditional_on_every_exact_arch() {
    if KernelCompiler::local_toolchain_id().is_none() {
        eprintln!("SKIP: no hipcc resolves");
        return;
    }
    for arch in ARCHES {
        let kc = gate(arch).expect("hipcc");
        let dir = work_dir(&format!("cert_{arch}"));
        let (m1, obj, sidecar) = certified(
            &kc,
            arch,
            &dir.join("m1"),
            expert_m1_qt49::MODULE,
            expert_m1_qt49::SRC,
        );
        println!("{arch}: qt49 expert_m1 object {}", m1.object_sha256);
        let committed = std::fs::read(fixture_path(arch, "hsaco")).ok();
        let committed_toolchain = std::fs::read_to_string(fixture_path(arch, "radiowave.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .map(|v| v["hipcc_version"].clone());
        let built_toolchain = serde_json::from_str::<serde_json::Value>(&sidecar)
            .map(|v| v["hipcc_version"].clone())
            .ok();
        match (&committed, committed_toolchain == built_toolchain) {
            (Some(c), true) => {
                assert!(
                    *c == obj,
                    "{arch}: the committed fixture is not what this toolchain builds"
                );
                println!("{arch}: committed fixture is this object (byte-identical)");
            }
            (Some(_), false) => {
                println!(
                    "{arch}: toolchain differs from the fixture's; byte comparison not asserted"
                )
            }
            (None, _) => println!("{arch}: committed fixture is absent"),
        }
        if let Some(out) = std::env::var_os("G3O_FIXTURE_OUT") {
            let out = PathBuf::from(out);
            std::fs::create_dir_all(&out).unwrap();
            std::fs::write(
                out.join(format!("inkling_moe_grouped_qt49_a8_sym_m1.{arch}.hsaco")),
                &obj,
            )
            .unwrap();
            std::fs::write(
                out.join(format!(
                    "inkling_moe_grouped_qt49_a8_sym_m1.{arch}.radiowave.json"
                )),
                fixture_sidecar(&sidecar),
            )
            .unwrap();
        }
        let symbol = expert_m1_qt49::SYMBOL_GU;
        let k = kernel(&m1, symbol);
        println!(
            "{arch} {symbol}: status {} reads {} unresolved {:?}",
            k.status,
            k.sealed_tables.first().map_or(0, |t| t.accesses.len()),
            k.unresolved
        );
        assert_eq!(
            k.status, STATUS_CONDITIONAL,
            "{arch} {symbol}: {:?}",
            k.unresolved
        );
        assert!(k.unresolved.is_empty(), "{arch} {symbol}");
        assert_eq!(
            k.required_witnesses,
            [WITNESS_SEALED_TABLE],
            "{arch} {symbol}"
        );
        assert!(
            k.guards.is_empty() && k.indexed_effects.is_empty(),
            "{arch} {symbol}"
        );
        assert_eq!(k.differential.status, "pass", "{arch} {symbol}");
        assert!(
            k.validate_case(&m1.object_sha256, &m1.device_elf_sha256, &m1.arch)
                .is_ok(),
            "{arch} {symbol}"
        );
        assert_eq!(k.kernarg_size, KERNARG_SEGMENT, "{arch} {symbol}: ABI");
        let [t] = &k.sealed_tables[..] else {
            panic!("{arch} {symbol}: one table, got {:?}", k.sealed_tables)
        };
        assert_eq!(t.table_arg_offset, 0, "{arch} {symbol}");
        assert_eq!(
            (t.bound_kind.as_str(), t.bound_value, t.entry_bytes),
            (SEALED_BOUND_KERNARG, 68, 8),
            "{arch} {symbol}"
        );
        // The verdict is the qt44 gate/up entry's, not weaker: the same module-level shape, witness and table.
        let (q44, ..) = certified(
            &kc,
            arch,
            &dir.join("m1_qt44"),
            m1_qt44::MODULE,
            m1_qt44::SRC,
        );
        let base = kernel(&q44, m1_qt44::SYMBOL_GU);
        assert_eq!(
            (k.status.as_str(), &k.required_witnesses, k.kernarg_size),
            (
                base.status.as_str(),
                &base.required_witnesses,
                base.kernarg_size
            ),
            "{arch}: qt49 and qt44 gate/up verdicts"
        );
        let [bt] = &base.sealed_tables[..] else {
            panic!("{arch}: qt44 gate/up table")
        };
        assert_eq!(
            (
                t.table_arg_offset,
                t.bound_kind.as_str(),
                t.bound_value,
                t.entry_bytes
            ),
            (
                bt.table_arg_offset,
                bt.bound_kind.as_str(),
                bt.bound_value,
                bt.entry_bytes
            ),
            "{arch}: same table witness"
        );
        println!(
            "{arch}: qt44 gate/up reads {} vs qt49 {}",
            bt.accesses.len(),
            t.accesses.len()
        );
        // The build is deterministic: the object the JIT loads is the object the receipt was cut for.
        let (again, ..) = certified(
            &kc,
            arch,
            &dir.join("again"),
            expert_m1_qt49::MODULE,
            expert_m1_qt49::SRC,
        );
        assert_eq!(again.object_sha256, m1.object_sha256, "{arch}");
        assert_eq!(again.device_elf_sha256, m1.device_elf_sha256, "{arch}");
    }
}

/// Positive control that the gate can fail: the qt49 grouped `nt4r1` of the gfx11 module (the stock Halo
/// launch the owned scope replaces) is refused on gfx1151 for the same reasons as the qt44 incumbent.
#[test]
fn the_qt49_grouped_incumbent_stays_refused_on_gfx1151() {
    let Some(kc) = gate("gfx1151") else { return };
    let dir = work_dir("incumbent_gfx1151");
    let (inc, ..) = certified(&kc, "gfx1151", &dir, A8_GFX11_MODULE, A8_GFX11_SRC);
    let nt4r1 = symbol_a8_gfx11(4, 1).expect("nt4r1");
    let ik = kernel(&inc, nt4r1);
    println!("incumbent {nt4r1}: status {} {:?}", ik.status, rules(ik));
    assert_eq!(ik.status, STATUS_UNKNOWN, "{nt4r1}");
    assert_eq!(
        rules(ik),
        ["base-memory-derived", "sealed-guard-cyclic-prefix"],
        "{nt4r1}"
    );
    assert_eq!(ik.kernarg_size, KERNARG_SEGMENT, "{nt4r1}: ABI");
}
