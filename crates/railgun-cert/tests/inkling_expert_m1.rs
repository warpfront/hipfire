// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Certification of the exact gfx1100 (7900 XTX), gfx1201 (R9700) and gfx1151 (Halo, owned-scope bind only) EXPERT-M1 one-row expert object
//! `moe_grouped_qt44_a8_sym_m1` that the Inkling-2-Mini decode launches (gate/up `_gu`, down `_down`) in place
//! of the incumbent `moe_grouped_qt44_a8_sym_gfx11_nt2r1`. The fixture is the hipcc object plus its radiowave
//! sidecar (`KernelCompiler::compile_to_paths` + `certify_radiowave`, offline; sha256 pinned below).
//!
//! Both entries are Conditional with exactly the incumbent's `sealed_table` witness (expert pointer table at
//! kernarg +0, bound `n_experts` kernarg u32 at +68, 8-byte entries), nothing unresolved, no guards, no
//! indexed effects, sidecar differential pass: the verdict is the incumbent's, not weaker. The pad stores before
//! the table read are loop-free on purpose: a loop in that prefix is `sealed-guard-cyclic-prefix` (Unknown).
use railgun_cert::{
    certify, KernelRecord, Receipt, SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, WITNESS_SEALED_TABLE,
};

/// (arch, object, sidecar, object SHA-256) of the hipcc `moe_grouped_qt44_a8_sym_m1` per exact arch.
const OBJECTS: [(&str, &[u8], &str, &str); 3] = [
    (
        "gfx1100",
        include_bytes!("fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1100.hsaco"),
        include_str!("fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1100.radiowave.json"),
        "98dc3afde325c71a067edeafa8d78abcdae4ce0c9e25cd9c402165239f6f6e48",
    ),
    (
        "gfx1201",
        include_bytes!("fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1201.hsaco"),
        include_str!("fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1201.radiowave.json"),
        "3a8be91aba880e187121d20dba6621aa4dfb82591d4f66ddbc97ad8fd9b47898",
    ),
    (
        "gfx1151",
        include_bytes!("fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1151.hsaco"),
        include_str!("fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1151.radiowave.json"),
        "32f5b3cbaed3fe4537aad7627bc751a9cf0756f66cac51b508ed6d2fbe62c532",
    ),
];

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing"))
}

#[test]
fn the_expert_m1_entries_are_sealed_table_conditional_like_the_incumbent() {
    for (arch, object, sidecar, sha) in OBJECTS {
        let r = certify(object, Some(sidecar)).expect("certifies");
        assert_eq!((r.arch.as_str(), r.object_sha256.as_str()), (arch, sha));
        // (symbol, derived table reads)
        for (symbol, reads) in [
            ("moe_grouped_qt44_a8_sym_m1_gu", 27usize),
            ("moe_grouped_qt44_a8_sym_m1_down", 15),
        ] {
            let k = kernel(&r, symbol);
            assert_eq!(k.status, STATUS_CONDITIONAL, "{symbol}: {:?}", k.unresolved);
            assert!(k.unresolved.is_empty(), "{symbol}");
            assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE], "{symbol}");
            assert!(
                k.guards.is_empty() && k.indexed_effects.is_empty(),
                "{symbol}"
            );
            assert_eq!(k.differential.status, "pass", "{symbol}");
            assert!(
                k.validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
                    .is_ok(),
                "{symbol}"
            );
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
    }
}
