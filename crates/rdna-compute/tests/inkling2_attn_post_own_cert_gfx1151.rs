// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Certification gate (CPU, no device) of the owned singleton decode attention epilogue
//! `inkling2_fz_attn_post_decode_f32_own_gfx11` on the exact gfx1151 (Halo) object the runtime compiles.
//!
//! The kernel source is the gfx1100 closure's, unchanged; this gate builds it exactly as the JIT does for
//! gfx1151 and requires: **Proven** with the 332 B kernarg of the incumbent, sixteen constant-offset 8 B
//! plane roots at +152 / +216, the sidecar differential passing, no guards or witnesses; `author` lowers the
//! node through PM4; the Halo scope registers the object and substitutes the seam. The object sha is pinned.
//! Runs only where hipcc resolves (else it says so and passes vacuously).

use railgun::kernel::{author, LaunchRecord, Lowering, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, STATUS_PROVEN};
use railgun_corpus::PinnedReceipt;
use rdna_compute::inkling2_fuse_post::{
    INKLING2_FUSE_POST_OWN_HIP_SRC, INKLING2_FUSE_POST_OWN_MODULE, INKLING2_FZ_ATTN_POST_DECODE,
    INKLING2_FZ_ATTN_POST_DECODE_OWN,
};
use rdna_compute::owned_subst::{
    is_halo_owned_object, OwnedArch, OwnedSubstSet, Subst, HALO_HIPCC_OBJECTS,
};
use rdna_compute::KernelCompiler;
use std::sync::Arc;

/// SHA-256 of the gfx1151 object (Halo toolchain codegen), reproduced bit for bit by the census seat.
const OBJECT_SHA256: &str = "c25c83f519e7bc0747ca9167a7f7a905bd124cdf9315f39cb8d2a92c1701b94d";

#[test]
fn the_halo_scope_registers_and_substitutes_the_post_seam() {
    assert!(OwnedSubstSet::HALO.contains(Subst::AttnPost));
    assert_eq!(OwnedArch::Gfx1151.substs(), OwnedSubstSet::HALO);
    assert!(HALO_HIPCC_OBJECTS
        .iter()
        .any(|h| h.symbol == INKLING2_FZ_ATTN_POST_DECODE_OWN
            && h.module == INKLING2_FUSE_POST_OWN_MODULE
            && h.src == INKLING2_FUSE_POST_OWN_HIP_SRC));
    assert!(is_halo_owned_object(INKLING2_FZ_ATTN_POST_DECODE_OWN, None));
    assert!(!is_halo_owned_object(INKLING2_FZ_ATTN_POST_DECODE, None));
}

#[test]
fn the_owned_object_certifies_proven_on_gfx1151() {
    if KernelCompiler::local_toolchain_id().is_none() {
        eprintln!("skip: no device compiler resolves");
        return;
    }
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("inkling2_attn_post_own_cert_gfx1151");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kc")).unwrap();
    std::env::set_var("HIPFIRE_KERNEL_CACHE", dir.join("kc"));
    std::env::set_var("HIPFIRE_HOME", dir.join("home"));
    let kc = KernelCompiler::new("gfx1151", String::new()).expect("compiler");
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
    assert_eq!(r.arch, "gfx1151");
    eprintln!("owned object sha256 {}", r.object_sha256);
    assert_eq!(r.object_sha256, OBJECT_SHA256);
    assert_eq!(r.railgun.kernels.len(), 1, "one kernel in the module");
    let k = &r.railgun.kernels[0];
    assert_eq!(k.symbol, INKLING2_FZ_ATTN_POST_DECODE_OWN);
    assert_eq!(k.status, STATUS_PROVEN, "{:?}", k.unresolved);
    assert!(k.unresolved.is_empty());
    assert!(!k.dynamic_kernarg_reads && !k.taint_overflow);
    assert_eq!(k.kernarg_size, 332, "the incumbent's kernarg ABI");
    assert_eq!(k.differential.status, "pass");
    assert!(k.guards.is_empty() && k.indexed_effects.is_empty() && k.required_witnesses.is_empty());
    assert!(k.sealed_tables.is_empty());
    for a in k.args.iter().filter(|a| a.role == "pointer") {
        assert_eq!(a.size, 8, "pointer argument +{}", a.offset);
    }
    for off in (0..16).map(|i| 152 + 8 * i) {
        let a = k.args.iter().find(|a| a.offset == off).expect("plane root");
        assert_eq!((a.role.as_str(), a.size), ("pointer", 8), "root +{off}");
        assert_eq!(a.mode.as_deref(), Some("write"), "root +{off}");
    }
    for off in [136, 144] {
        let a = k.args.iter().find(|a| a.offset == off).expect("F32 row");
        assert_eq!(a.mode.as_deref(), Some("write"), "F32 rows at {off}");
    }

    let json = serde_json::to_vec_pretty(&r).unwrap();
    let pinned = PinnedReceipt::admit(
        INKLING2_FUSE_POST_OWN_MODULE,
        "gfx1151",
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
    let program = author("gfx1151", std::slice::from_ref(&record));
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
}
