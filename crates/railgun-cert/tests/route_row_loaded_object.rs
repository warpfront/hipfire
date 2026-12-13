// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The guarded fused route-row object the gfx1201 runtime LOADS, pinned as its own row.
//!
//! The fixture is the object the product JIT (`--genco --offload-arch=gfx1201 -O3 --no-offload-compress
//! -fuse-cuid=none -mcode-object-version=6`, module `inkling2_fuse_row_route_fused_own`) wrote to the
//! kernel cache and the module loader loaded on an R9700 (module-load audit joined symbol to object),
//! with the radiowave sidecar the same compile wrote (file names made bare). On gfx1100 the loaded object
//! differs from the offline probe; on gfx1201 it is bit for bit the offline probe `1eea98c5…`
//! (`sealed_table_readfirstlane.rs`), asserted here so a later toolchain or flag change that moves the
//! loaded object fails this row instead of silently leaving the pin on the probe.
//!
//! Conditional with exactly the `sealed_table` witness (table kernarg +80, bound `n_experts` kernarg u32 at
//! +112, 8-byte entries), nothing unresolved, no guards, no indexed effects, sidecar differential pass.
use railgun_cert::{
    certify, KernelRecord, Receipt, SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, STATUS_PROVEN,
    WITNESS_SEALED_TABLE,
};

const OBJECT: &[u8] = include_bytes!("fixtures/inkling2_route_row_fused_loaded.gfx1201.hsaco");
const SIDECAR: &str =
    include_str!("fixtures/inkling2_route_row_fused_loaded.gfx1201.radiowave.json");
const OFFLINE_PROBE: &[u8] =
    include_bytes!("fixtures/inkling2_route_row_readfirstlane.gfx1201.hsaco");
const SYMBOL: &str = "inkling2_fz_route_row_f32_own_gfx11";
const OBJECT_SHA: &str = "1eea98c5d920f8b99baea5200c6ddb0edea8c794994e2fd1455f450775fafa14";
const ELF_SHA: &str = "302138f9b30793cdf16225f6e2ae280fe12ed152663c293bea0e0714ecac4472";
const SOURCE_SHA: &str = "ffd8b1a7ace896e97f3aa537f85ef6462c0a09b9e73b4e3fdbc7ecf7f1c89c3d";

fn kernel(r: &Receipt) -> &KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == SYMBOL)
        .expect("kernel present")
}

#[test]
fn the_loaded_object_is_the_pinned_one_and_the_offline_probe() {
    let r = certify(OBJECT, Some(SIDECAR)).expect("certifies");
    assert_eq!(r.object_sha256, OBJECT_SHA);
    assert_eq!(r.device_elf_sha256, ELF_SHA);
    assert_eq!(r.arch, "gfx1201");
    assert_eq!(
        OBJECT, OFFLINE_PROBE,
        "loaded object == offline probe bytes"
    );
    let side: serde_json::Value = serde_json::from_str(SIDECAR).expect("sidecar json");
    assert_eq!(side["output_sha256"], OBJECT_SHA);
    assert_eq!(side["source_sha256"], SOURCE_SHA);
    assert_eq!(side["arch"], "gfx1201");
}

#[test]
fn the_sidecar_fixture_names_files_not_paths() {
    let side: serde_json::Value = serde_json::from_str(SIDECAR).expect("sidecar json");
    for key in ["source", "output", "hipcc"] {
        let v = side[key].as_str().unwrap_or_else(|| panic!("{key}"));
        assert!(!v.contains('/'), "{key} is a path: {v}");
    }
    assert!(!side["command"][0].as_str().unwrap().contains('/'));
}

#[test]
fn the_loaded_row_is_conditional_sealed_table_with_and_without_the_sidecar() {
    for sidecar in [Some(SIDECAR), None] {
        let r = certify(OBJECT, sidecar).expect("certifies");
        let k = kernel(&r);
        assert_eq!(k.status, STATUS_CONDITIONAL, "{:?}", k.unresolved);
        assert_ne!(k.status, STATUS_PROVEN);
        assert!(k.unresolved.is_empty());
        assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE]);
        assert!(k.guards.is_empty() && k.indexed_effects.is_empty());
        assert_eq!(k.differential.status, "pass");
        assert!(k
            .validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
            .is_ok());
        let [t] = &k.sealed_tables[..] else {
            panic!("one table, got {:?}", k.sealed_tables)
        };
        assert_eq!(t.table_arg_offset, 80);
        assert_eq!(
            (t.bound_kind.as_str(), t.bound_value, t.entry_bytes),
            (SEALED_BOUND_KERNARG, 112, 8)
        );
        let [e] = &t.entries[..] else { panic!() };
        assert_eq!(e.index_expr, "readfirstlane@2466");
        assert_eq!((e.pc, e.guard_pcs.as_slice()), (2477, &[2467][..]));
        let reads: Vec<u32> = t.accesses.iter().map(|a| a.pc).collect();
        assert_eq!(reads, [2491, 2495]);
        assert!(r.obligations.iter().any(|o| o == "SealedTableWitness"));
    }
}

#[test]
fn any_changed_loaded_byte_leaves_the_pin() {
    let mut o = OBJECT.to_vec();
    let last = o.len() - 1;
    o[last] ^= 1;
    if let Ok(r) = certify(&o, Some(SIDECAR)) {
        assert_ne!(r.object_sha256, OBJECT_SHA);
    }
}
