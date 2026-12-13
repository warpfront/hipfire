// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R9 W3 of the exact-gfx1201 owned decode: the flat FA2 partial objects (F16 and Q8) are the certified
//! fixtures. Each fixture is the object the product JIT compiles for `Gpu::inkling2_attn_decode_fa2_pos[_q8]_owned`
//! on exact gfx1201 (`--genco --offload-arch=gfx1201 -O3 --no-offload-compress -fuse-cuid=none
//! -mcode-object-version=6`, modules `inkling2_attention_fa2_pos_flat_gfx1201[_q8]`) with the radiowave
//! sidecar the same compile wrote (file names made bare). The by-value `KvPlanes` indexings of the stock
//! gfx1201 partial are replaced by 16 separate 8-byte root parameters and a scalar select, so every K/V
//! vector load is based on a certifiable kernarg root: `Proven`, nothing unresolved, no dynamic kernarg
//! read, kernarg 200 B (the stock layout), no scratch.
use railgun_cert::{certify, KernelRecord, Receipt, STATUS_PROVEN};

const F16: (&[u8], &str) = (
    include_bytes!("fixtures/r9_attn_partial_flat.gfx1201.hsaco"),
    include_str!("fixtures/r9_attn_partial_flat.gfx1201.radiowave.json"),
);
const Q8: (&[u8], &str) = (
    include_bytes!("fixtures/r9_attn_partial_flat_q8.gfx1201.hsaco"),
    include_str!("fixtures/r9_attn_partial_flat_q8.gfx1201.radiowave.json"),
);

/// (object, sidecar, loaded-object SHA-256, device ELF SHA-256 prefix, symbol)
fn objects() -> [(
    (&'static [u8], &'static str),
    &'static str,
    &'static str,
    &'static str,
); 2] {
    [
        (
            F16,
            "1e58772a2a54f2a6091bfceb78ecaa5cd56566ca86f667dbfb5a8b9985dfa6f7",
            "5b6548c6",
            "inkling2_attn_fa2_partial_pos_flat_gfx1201",
        ),
        (
            Q8,
            "df3affd93408a1c357bb25826574dca5c683245c693a1eff36740e4c5100331a",
            "80aa4f92",
            "inkling2_attn_fa2_partial_pos_flat_gfx1201_q8",
        ),
    ]
}

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing"))
}

#[test]
fn the_flat_partials_are_the_pinned_objects_and_certify_proven() {
    for ((object, sidecar), sha, elf, symbol) in objects() {
        for sc in [Some(sidecar), None] {
            let r = certify(object, sc).unwrap_or_else(|e| panic!("{sha}: {e}"));
            assert_eq!(r.arch, "gfx1201");
            assert_eq!(r.object_sha256, sha, "the fixture is the loaded object");
            assert!(r.device_elf_sha256.starts_with(elf), "{symbol}");
            let k = kernel(&r, symbol);
            assert_eq!(k.status, STATUS_PROVEN, "{symbol}: {:?}", k.unresolved);
            assert!(k.unresolved.is_empty(), "{symbol}");
            assert!(
                !k.dynamic_kernarg_reads && !k.taint_overflow,
                "{symbol}: a computed-offset kernarg read survived codegen"
            );
            assert!(
                k.required_witnesses.is_empty() && k.sealed_tables.is_empty(),
                "{symbol}"
            );
            assert_eq!(k.kernarg_size, 200, "{symbol}: the stock kernarg layout");
            assert_eq!(k.side.scratch, 0, "{symbol}");
            assert_eq!(k.differential.status, "pass", "{symbol}");
            assert!(
                k.validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
                    .is_ok(),
                "{symbol}"
            );
            // 16 plane roots at +8..+128 (vector loads), at the incumbent's offsets.
            for off in (8u32..=120).step_by(8) {
                let a = k
                    .args
                    .iter()
                    .find(|a| a.offset == off)
                    .unwrap_or_else(|| panic!("{symbol}: no arg at {off}"));
                assert_eq!((a.role.as_str(), a.size), ("pointer", 8), "{symbol} {off}");
                assert!(a.classes.iter().any(|c| c == "vmem_load"), "{symbol} {off}");
            }
        }
    }
}

#[test]
fn the_sidecar_fixtures_name_files_not_paths_and_bind_the_object() {
    for ((object, sidecar), sha, _, _) in objects() {
        let side: serde_json::Value = serde_json::from_str(sidecar).expect("sidecar json");
        for key in ["source", "output", "hipcc"] {
            let v = side[key].as_str().unwrap_or_else(|| panic!("{key}"));
            assert!(!v.contains('/'), "{key} is a path: {v}");
        }
        assert!(!side["command"][0].as_str().unwrap().contains('/'));
        assert_eq!(side["output_sha256"], sha);
        assert_eq!(side["arch"], "gfx1201");
        let r = certify(object, Some(sidecar)).expect("certifies");
        assert_eq!(r.object_sha256, sha);
    }
}

#[test]
fn any_changed_byte_leaves_the_pin() {
    for ((object, sidecar), sha, _, _) in objects() {
        let mut o = object.to_vec();
        let last = o.len() - 1;
        o[last] ^= 1;
        if let Ok(r) = certify(&o, Some(sidecar)) {
            assert_ne!(r.object_sha256, sha);
        }
    }
}
