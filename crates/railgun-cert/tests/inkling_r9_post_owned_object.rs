// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R9 W4: the owned singleton decode attention epilogue on the exact gfx1201 (R9700) is the certified
//! fixture. The fixture is the hipcc object the runtime JIT compiles for gfx1201 (the gfx1100 closure's
//! source, unchanged; sha256 pinned below, equal to the census closure's `post_own`) with its radiowave
//! sidecar (file names made bare). The kernel certifies Proven with the incumbent's 332 B kernarg, sixteen
//! constant-offset 8 B written plane roots at +152..+272, the sidecar differential passing, and no guards,
//! witnesses, indexed effects or sealed tables.
use railgun_cert::{certify, STATUS_PROVEN};

const OBJECT: &[u8] = include_bytes!("fixtures/r9_post_own.gfx1201.hsaco");
const SIDECAR: &str = include_str!("fixtures/r9_post_own.gfx1201.radiowave.json");
const SYMBOL: &str = "inkling2_fz_attn_post_decode_f32_own_gfx11";
const OBJECT_SHA: &str = "50cd41f4d564441e79616373ee94d6175f4ce83e33f39f5b6e471bf7cd851ca9";

#[test]
fn the_loaded_object_is_the_pinned_one_and_certifies_proven() {
    for sidecar in [Some(SIDECAR), None] {
        let r = certify(OBJECT, sidecar).expect("certifies");
        assert_eq!(r.object_sha256, OBJECT_SHA);
        assert_eq!(r.arch, "gfx1201");
        assert_eq!(r.railgun.kernels.len(), 1);
        let k = &r.railgun.kernels[0];
        assert_eq!(k.symbol, SYMBOL);
        assert_eq!(k.status, STATUS_PROVEN, "{:?}", k.unresolved);
        assert!(k.unresolved.is_empty());
        assert!(!k.dynamic_kernarg_reads && !k.taint_overflow);
        assert_eq!(k.kernarg_size, 332, "the incumbent's kernarg ABI");
        assert_eq!(k.differential.status, "pass");
        assert!(k.guards.is_empty() && k.indexed_effects.is_empty());
        assert!(k.required_witnesses.is_empty() && k.sealed_tables.is_empty());
        assert!(k
            .validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
            .is_ok());
        for off in (0..16).map(|i| 152 + 8 * i) {
            let a = k.args.iter().find(|a| a.offset == off).expect("plane root");
            assert_eq!((a.role.as_str(), a.size), ("pointer", 8), "root +{off}");
            assert_eq!(a.mode.as_deref(), Some("write"), "root +{off}");
        }
    }
}

#[test]
fn the_sidecar_fixture_names_files_not_paths() {
    let side: serde_json::Value = serde_json::from_str(SIDECAR).expect("sidecar json");
    for key in ["source", "output"] {
        let v = side[key].as_str().unwrap_or_else(|| panic!("{key}"));
        assert!(!v.contains('/'), "{key} is a path: {v}");
    }
    assert_eq!(side["output_sha256"], OBJECT_SHA);
    assert_eq!(side["arch"], "gfx1201");
}
