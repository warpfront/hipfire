// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Gate 1 of the Halo (exact gfx1151) owned decode: the loaded object is the certified fixture. Each
//! closure object of the closed body (own partial F16 / Q8, post, sink, flat hi/lo, flat segs, route
//! topk + prod, Q8 KV writers) is the hipcc object the runtime JIT compiles
//! (`railgun-jitcorpus --example warm_cache`, byte for byte; sha256 pinned below, equal to the digest
//! listed in `programs/inkling2-owned-decode-{f16,q8}-gfx1151.jsonl`) with its radiowave sidecar. Every
//! kernel the owned program launches from it certifies Proven, except the sealed-table route
//! producer, which is Conditional with exactly the `sealed_table` witness. The EXPERT-M1 object has
//! its own fixture test (`inkling_expert_m1.rs`).
use railgun_cert::{
    certify, KernelRecord, Receipt, STATUS_CONDITIONAL, STATUS_PROVEN, WITNESS_SEALED_TABLE,
};

macro_rules! fixture {
    ($name:literal) => {
        (
            &include_bytes!(concat!("fixtures/halo_", $name, ".gfx1151.hsaco"))[..],
            include_str!(concat!("fixtures/halo_", $name, ".gfx1151.radiowave.json")),
        )
    };
}

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing"))
}

/// (object, sidecar, loaded-object SHA-256, `(symbol, conditional)` the owned program launches)
#[allow(clippy::type_complexity)]
fn objects() -> Vec<(
    (&'static [u8], &'static str),
    &'static str,
    &'static [(&'static str, bool)],
)> {
    vec![
        (
            fixture!("attn_partial_own"),
            "aab718aac4ab719f27760447c0d92f62ee541669d9b94023a2901e374f456a4a",
            &[("inkling2_attn_fa2_partial_pos_own_gfx11", false)],
        ),
        (
            fixture!("attn_partial_own_q8"),
            "c4ac6afbdf8117afcbd354c1e54080c0addc450948dde69338ab1bac7aeca789",
            &[("inkling2_attn_fa2_partial_pos_own_gfx11_q8", false)],
        ),
        (
            fixture!("post_own"),
            "c25c83f519e7bc0747ca9167a7f7a905bd124cdf9315f39cb8d2a92c1701b94d",
            &[("inkling2_fz_attn_post_decode_f32_own_gfx11", false)],
        ),
        (
            fixture!("hilo_sink"),
            "cefce19ed0efeb5313789fe9cef8bce40c0f83f6d5671a01b8b34e49ed9bc81c",
            &[("inkling2_gemm_hilo_f32_r1_own_gfx11", false)],
        ),
        (
            fixture!("hilo_flat"),
            "e0ebcfb251b5ed99cc58d0f6400da09a025d2818c6998cdcf16a708923183acd",
            &[
                ("inkling2_gemm_hilo_f32_r1_flat_gfx11", false),
                ("inkling2_gemm_hilo_h16_r1_flat_gfx11", false),
                ("inkling2_control_up_blend_hilo_flat_gfx11", false),
            ],
        ),
        (
            fixture!("segs_flat"),
            "661aa82268787f4775ca1ab2495028f1e8d1c36cffd2e37047a7f2a377556950",
            &[("inkling2_fz_gemv_mq4v2_segs_flat", false)],
        ),
        (
            fixture!("route_own"),
            "ccdd0fcb1ab52c7d94dfed2cc1c54971390910d318ed2f492cb0d38e3258f943",
            &[
                ("inkling2_fz_route_topk_own_gfx11", false),
                ("inkling2_fz_route_prod_own_gfx11", true),
            ],
        ),
        (
            fixture!("kv_writer_q8"),
            "b3ab3c63e1281bc0a8fa39ba2076f0287d9f1142fc872ef90a678b0e6caf4aff",
            &[
                ("kv_cache_write_q8_0", false),
                ("kv_cache_write_q8_0_ring", false),
            ],
        ),
    ]
}

#[test]
fn the_loaded_halo_closure_objects_are_the_cert_fixtures_and_certify() {
    for ((object, sidecar), sha, symbols) in objects() {
        let header: serde_json::Value = serde_json::from_str(sidecar).expect("sidecar json");
        for key in ["source", "output"] {
            let v = header[key].as_str().expect("sidecar path field");
            assert!(
                !v.contains('/'),
                "{sha}: sidecar {key} must be a file basename, not a build path: {v}"
            );
        }
        let r = certify(object, Some(sidecar)).unwrap_or_else(|e| panic!("{sha}: {e}"));
        assert_eq!(r.arch, "gfx1151");
        assert_eq!(r.object_sha256, sha, "the fixture is the loaded object");
        for &(symbol, conditional) in symbols {
            let k = kernel(&r, symbol);
            assert!(k.unresolved.is_empty(), "{symbol}: {:?}", k.unresolved);
            assert_eq!(k.differential.status, "pass", "{symbol}");
            assert!(
                k.validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
                    .is_ok(),
                "{symbol}"
            );
            if conditional {
                assert_eq!(k.status, STATUS_CONDITIONAL, "{symbol}");
                assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE], "{symbol}");
                assert_eq!(k.sealed_tables.len(), 1, "{symbol}");
            } else {
                assert_eq!(k.status, STATUS_PROVEN, "{symbol}");
                assert!(
                    k.required_witnesses.is_empty() && k.sealed_tables.is_empty(),
                    "{symbol}"
                );
            }
        }
    }
}
