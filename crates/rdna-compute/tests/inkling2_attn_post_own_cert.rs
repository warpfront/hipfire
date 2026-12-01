// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Certification gate (CPU, no device) of the owned singleton decode attention epilogue
//! `inkling2_fz_attn_post_decode_f32_own_gfx11` on the exact gfx1100 object the runtime compiles.
//!
//! * the incumbent module's source text is byte-identical to the pinned one (so its object, its kernels'
//!   certificates and the PM4 tapes recorded against it are untouched);
//! * the owned module is compiled offline exactly as the JIT does (`KernelCompiler::compile_to_paths` +
//!   `certify_radiowave`, the argv, flags and scheduler profile of a runtime load) and certified by
//!   `railgun_cert::certify`: **Proven**, nothing unresolved, no data-dependent kernarg read, no taint
//!   overflow, the 332 B kernarg of the incumbent, the sidecar differential passing, no guards or
//!   witnesses required; the plane roots are read as constant-offset kernarg words and are the only
//!   by-value arguments the kernel stores through (together with the two F32 row pointers).
//!
//! The certification only runs where hipcc resolves; elsewhere the test says so and passes vacuously (the
//! hardware oracle and the receipt carry the exact object sha).

use railgun::kernel::{author, LaunchRecord, Lowering, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, STATUS_PROVEN};
use railgun_corpus::PinnedReceipt;
use rdna_compute::inkling2_fuse_post::{
    INKLING2_FUSE_POST_HIP_SRC, INKLING2_FUSE_POST_OWN_HIP_SRC, INKLING2_FUSE_POST_OWN_MODULE,
    INKLING2_FZ_ATTN_POST_DECODE, INKLING2_FZ_ATTN_POST_DECODE_OWN,
};
use rdna_compute::KernelCompiler;
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// SHA-256 of [`INKLING2_FUSE_POST_HIP_SRC`] at the base the owned variant was cut from
/// (`origin/beta-candidate` 34fd2560df); the M4b slice-1 census recorded the same source sha.
const INCUMBENT_SOURCE_SHA256: &str =
    "05abc0fb9d4d21ff3b759ab3225236d92cc9f169a9dba781b633c9bb6930a946";

#[test]
fn the_incumbent_module_source_is_unchanged() {
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(INKLING2_FUSE_POST_HIP_SRC.as_bytes())
        ),
        INCUMBENT_SOURCE_SHA256
    );
}

#[test]
fn the_owned_source_shares_the_incumbent_math_and_changes_only_the_plane_selection() {
    // One owned symbol, the decode form only, the shared epilogue body.
    assert!(INKLING2_FUSE_POST_OWN_HIP_SRC.contains(INKLING2_FZ_ATTN_POST_DECODE_OWN));
    assert_eq!(
        INKLING2_FUSE_POST_OWN_HIP_SRC
            .matches("extern \"C\"")
            .count(),
        1,
        "exactly one kernel in the owned module"
    );
    // The incumbent's plane selection (the data-dependent kernarg read) is absent; the owned one is not.
    assert!(INKLING2_FUSE_POST_HIP_SRC.contains("is_v ? v16.p[h] : k16.p[h]"));
    assert!(!INKLING2_FUSE_POST_OWN_HIP_SRC.contains("v16.p[h]"));
    assert!(!INKLING2_FUSE_POST_OWN_HIP_SRC.contains("FzPlanes8"));
    assert!(INKLING2_FUSE_POST_OWN_HIP_SRC
        .contains("fz_plane16(k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, is_v ? 8 + h : h)"));
    // The sixteen roots are separate 8 B parameters in the incumbent's order, at the incumbent's place.
    assert!(INKLING2_FUSE_POST_OWN_HIP_SRC.contains(
        "float* __restrict__ k_f32, float* __restrict__ v_f32,\n    _Float16* k0, _Float16* k1,"
    ));
    assert!(INKLING2_FUSE_POST_OWN_HIP_SRC.contains("_Float16* v7, int kv_ld,"));
    // Every other line of the epilogue body (the math) is the incumbent's text: each non-blank line of
    // the owned kernel body that is not the plane selection or the decode defines occurs in the
    // incumbent's decode instantiation.
    let start = INKLING2_FUSE_POST_OWN_HIP_SRC
        .find("// Attention producers' epilogue of one visit")
        .expect("owned body");
    let incumbent = INKLING2_FUSE_POST_HIP_SRC;
    let inc_start = incumbent
        .rfind("// Attention producers' epilogue of one visit")
        .expect("incumbent decode body");
    let own_body = &INKLING2_FUSE_POST_OWN_HIP_SRC[start..];
    let inc_body = &incumbent[inc_start..];
    let end_of = |s: &str| s.find("#undef FZ_KNAME").expect("end of kernel");
    assert_eq!(
        own_body[..end_of(own_body)]
            .lines()
            .filter(|l| !l.contains("fz_plane16(k0") && !l.contains("int kv_ld,"))
            .collect::<Vec<_>>(),
        inc_body[..end_of(inc_body)]
            .lines()
            .filter(|l| {
                !l.contains("_Float16* d = is_v ? v16.p[h] : k16.p[h];") && !l.contains("int kv_ld,")
            })
            .collect::<Vec<_>>(),
        "the owned epilogue body differs from the incumbent's decode body beyond the plane selection"
    );
}

#[test]
fn the_owned_object_certifies_proven_on_gfx1100() {
    if KernelCompiler::local_toolchain_id().is_none() {
        eprintln!("skip: no device compiler resolves");
        return;
    }
    let dir =
        std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("inkling2_attn_post_own_cert");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kc")).unwrap();
    std::env::set_var("HIPFIRE_KERNEL_CACHE", dir.join("kc"));
    std::env::set_var("HIPFIRE_HOME", dir.join("home"));
    let kc = KernelCompiler::new("gfx1100", String::new()).expect("compiler");
    let src = dir.join("own.hip");
    let obj = dir.join("own.hsaco");
    let man = dir.join("own.radiowave.json");
    kc.compile_to_paths(
        INKLING2_FUSE_POST_OWN_MODULE,
        INKLING2_FUSE_POST_OWN_HIP_SRC,
        &src,
        &obj,
    )
    .expect("compile");
    kc.certify_radiowave(INKLING2_FUSE_POST_OWN_MODULE, &src, &obj, &man)
        .expect("sidecar");
    let bytes = std::fs::read(&obj).unwrap();
    let r = certify(&bytes, Some(&std::fs::read_to_string(&man).unwrap())).expect("certifies");
    assert_eq!(r.arch, "gfx1100");
    eprintln!("owned object sha256 {}", r.object_sha256);
    let k = r
        .railgun
        .kernels
        .iter()
        .find(|k| k.symbol == INKLING2_FZ_ATTN_POST_DECODE_OWN)
        .expect("owned symbol");
    assert_eq!(r.railgun.kernels.len(), 1, "one kernel in the module");
    assert_eq!(k.status, STATUS_PROVEN, "{:?}", k.unresolved);
    assert!(k.unresolved.is_empty());
    assert!(!k.dynamic_kernarg_reads, "no data-dependent kernarg read");
    assert!(!k.taint_overflow);
    assert_eq!(k.kernarg_size, 332, "the incumbent's kernarg ABI");
    assert_eq!(k.differential.status, "pass");
    assert!(k.guards.is_empty() && k.indexed_effects.is_empty() && k.required_witnesses.is_empty());
    assert!(k.sealed_tables.is_empty());
    // The two by-value plane tables (K at 152, V at 216) are the kernel's flat write roots; the F32 rows
    // (136, 144) are its other stores besides the in-place Q / Rel / state.
    let stores = |off: u32| {
        k.args
            .iter()
            .find(|a| a.offset == off)
            .map(|a| a.mode.clone().unwrap_or_default())
    };
    for off in [152, 216] {
        assert_eq!(
            stores(off).as_deref(),
            Some("write"),
            "plane roots at {off}"
        );
    }
    for off in [136, 144] {
        assert_eq!(stores(off).as_deref(), Some("write"), "F32 rows at {off}");
    }
    // The incumbent symbol is not in this module.
    assert!(r
        .railgun
        .kernels
        .iter()
        .all(|k| k.symbol != INKLING2_FZ_ATTN_POST_DECODE));
    // Every pointer argument of the certified kernel is exactly 8 bytes (what `railgun::kernel::author`
    // accepts), including the sixteen K/V plane roots at +152 + 8h (K) and +216 + 8h (V).
    for a in k.args.iter().filter(|a| a.role == "pointer") {
        assert_eq!(a.size, 8, "pointer argument +{} is {} B", a.offset, a.size);
    }
    for off in (0..16).map(|i| 152 + 8 * i) {
        let a = k.args.iter().find(|a| a.offset == off).expect("plane root");
        assert_eq!(
            (a.role.as_str(), a.size),
            ("pointer", 8),
            "plane root +{off}"
        );
        assert_eq!(a.mode.as_deref(), Some("write"), "plane root +{off}");
    }
    // `railgun::kernel::author` accepts the node: PM4 lowering, no refusal, every non-null pointer a
    // resource with its effect. The launch is the incumbent's kernarg image (336 B) with a distinct live
    // allocation behind each of the 16 + 17 pointer arguments.
    let json = serde_json::to_vec_pretty(&r).unwrap();
    let pinned = PinnedReceipt::admit(
        INKLING2_FUSE_POST_OWN_MODULE,
        "gfx1100",
        &bytes,
        &r.object_sha256,
        &json,
    )
    .expect("pinned receipt");
    let facts = NodeFacts::from_pinned(&pinned, INKLING2_FZ_ATTN_POST_DECODE_OWN).expect("facts");
    let mut kernarg = vec![0u8; 336];
    let mut allocations = Vec::new();
    for (n, a) in k.args.iter().filter(|a| a.role == "pointer").enumerate() {
        let base = 0x7000_0000_0000u64 + (n as u64) * 0x20_0000;
        kernarg[a.offset as usize..a.offset as usize + 8]
            .copy_from_slice(&(base + 0x100).to_le_bytes());
        allocations.push((
            a.offset,
            Ok(Binding {
                base,
                bytes: 0x10_0000,
            }),
        ));
    }
    let record = LaunchRecord {
        symbol: INKLING2_FZ_ATTN_POST_DECODE_OWN.to_owned(),
        grid: [43, 1, 1],
        block: [128, 1, 1],
        dynamic_lds: 0,
        kernarg,
        declared: Vec::new(),
        facts: Ok(Arc::new(facts)),
        allocations,
    };
    let program = author("gfx1100", std::slice::from_ref(&record));
    let node = &program.nodes[0];
    assert!(
        matches!(node.lowering, Lowering::Pm4),
        "author declined the owned post node: {:?}",
        node.lowering
    );
    let planes = node
        .effects
        .iter()
        .filter(|e| (152..280).contains(&e.arg_offset))
        .count();
    assert_eq!(planes, 16, "each plane root is its own written resource");
    assert!(
        node.effects
            .iter()
            .any(|e| e.arg_offset == 0 && e.classes.iter().any(|c| c.writes())),
        "the in-place Q is a written resource"
    );
}
