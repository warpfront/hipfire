// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The exact-gfx1201 flat hi/lo object (`inkling2_hilo_gemm_flat_gfx12`: the one-row projection for the sink and
//! dynamic tap (F32 weights) and for the controller down (compact F16 weights), and the controller up+blend) is
//! the hipcc object the runtime JIT compiles
//! (`--genco --offload-arch=gfx1201 -O3 --no-offload-compress -fuse-cuid=none -mcode-object-version=6`,
//! byte for byte, sha256 pinned below) with the radiowave sidecar the same compile wrote (file names made
//! bare). Every flat kernel the owned program launches certifies Proven: no witness, no sealed table, no
//! guard, nothing unresolved, sidecar differential pass.
use railgun_cert::{certify, KernelRecord, Receipt, STATUS_PROVEN};

const OBJECT: &[u8] = include_bytes!("fixtures/inkling2_hilo_flat.gfx1201.hsaco");
const SIDECAR: &str = include_str!("fixtures/inkling2_hilo_flat.gfx1201.radiowave.json");
const OBJECT_SHA: &str = "26ba53a91a6c837bdc7696b052298718b53343be49a7bef28d249bc9822be04e";
const ELF_SHA: &str = "2a85601a572b151225a671c397c63eade0091d2484831601b9cc41a6ed2a0b78";
const SYMBOLS: [&str; 3] = [
    "inkling2_gemm_hilo_f32_r1_flat_gfx12",
    "inkling2_gemm_hilo_h16_r1_flat_gfx12",
    "inkling2_control_up_blend_hilo_flat_gfx12",
];

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing"))
}

#[test]
fn the_loaded_object_is_the_pinned_fixture() {
    let r = certify(OBJECT, Some(SIDECAR)).expect("certifies");
    assert_eq!(r.object_sha256, OBJECT_SHA);
    assert_eq!(r.device_elf_sha256, ELF_SHA);
    assert_eq!(r.arch, "gfx1201");
    let side: serde_json::Value = serde_json::from_str(SIDECAR).expect("sidecar json");
    assert_eq!(side["output_sha256"], OBJECT_SHA);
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
fn the_flat_kernels_certify_proven_with_and_without_the_sidecar() {
    for sidecar in [Some(SIDECAR), None] {
        let r = certify(OBJECT, sidecar).expect("certifies");
        for symbol in SYMBOLS {
            let k = kernel(&r, symbol);
            assert!(k.unresolved.is_empty(), "{symbol}: {:?}", k.unresolved);
            assert_eq!(k.status, STATUS_PROVEN, "{symbol}");
            assert!(
                k.required_witnesses.is_empty() && k.sealed_tables.is_empty(),
                "{symbol}"
            );
            assert!(k.guards.is_empty(), "{symbol}");
            assert!(
                k.validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
                    .is_ok(),
                "{symbol}"
            );
        }
    }
    let r = certify(OBJECT, Some(SIDECAR)).expect("certifies");
    for symbol in SYMBOLS {
        assert_eq!(kernel(&r, symbol).differential.status, "pass", "{symbol}");
    }
}
