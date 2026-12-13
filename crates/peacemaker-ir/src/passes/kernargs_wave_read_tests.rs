// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Microfixtures of the wave-read sealed index: a wave32 `v_readfirstlane_b32`
//! result `U` guarded by one strict unsigned scalar compare `U <u B` whose
//! passing edge is the only way into an `s_load_b64` sealed-table entry load
//! (`SealedIndex::ReadFirstLane`). Kernels are assembled with llvm-mc
//! (gfx1201, wave32, `-mattr=+wavefrontsize32`); every fixture lists its source
//! above its words. Table pointer +0, index pointer +8, output +16, bound `n`
//! +24, flag +28 (`ARGS`), except `PROBE_SHAPE` (`PROBE_ARGS`).
//!
//! Every negative keeps a real 8-byte entry load and a pointee read, so an
//! empty certificate cannot pass; each must stay `Unknown`, carry no sealed
//! facts, equal the analysis without the new leaf byte for byte, and be refused
//! by the wave-read stage itself (not only by the adoption filter).
use super::tests::kernel;
use super::*;

const ARGS: &[(&str, u32, u32, &str)] = &[
    ("table", 0, 8, "global_buffer"),
    ("idx", 8, 8, "global_buffer"),
    ("out", 16, 8, "global_buffer"),
    ("n", 24, 4, "by_value"),
    ("flag", 28, 4, "by_value"),
];
/// The Inkling route row's argument layout around the table (+0x50) and the
/// bound `n_experts` (+0x70).
const PROBE_ARGS: &[(&str, u32, u32, &str)] = &[
    ("o", 0, 8, "global_buffer"),
    ("p", 8, 8, "global_buffer"),
    ("q", 0x40, 8, "global_buffer"),
    ("r", 0x48, 8, "global_buffer"),
    ("table", 0x50, 8, "global_buffer"),
    ("s", 0x58, 8, "global_buffer"),
    ("n_experts", 0x70, 4, "by_value"),
    ("pad", 0x74, 4, "by_value"),
    ("w", 0x78, 8, "global_buffer"),
];

const ARCH: Arch = Arch::Gfx1201;

/// The sealed analysis without the wave-read leaf (what every kernel got
/// before the leaf existed).
fn stage1(k: &Kernel) -> KernargFacts {
    analyze_core(k, ARCH, None, true, &[], false, false, &A1Budget::default()).0
}
/// The wave-read stage on its own, before the adoption filter.
fn stage2(k: &Kernel) -> KernargFacts {
    analyze_core(k, ARCH, None, true, &[], false, true, &A1Budget::default()).0
}
fn positions(k: &Kernel, prefix: &str) -> Vec<u32> {
    k.body
        .layout
        .iter()
        .enumerate()
        .filter(|(_, id)| {
            k.body
                .insts
                .get(**id)
                .and_then(|i| i.name(ARCH))
                .is_some_and(|n| n.starts_with(prefix))
        })
        .map(|(pos, _)| pos as u32)
        .collect()
}
fn rule_set(f: &KernargFacts) -> Vec<&'static str> {
    let mut v: Vec<_> = f.unresolved.iter().map(|u| u.rule).collect();
    v.sort_unstable();
    v.dedup();
    v
}

struct Pos {
    rfl: u32,
    cmp: u32,
    entry: u32,
    reads: Vec<u32>,
}

/// A fixture the wave-read leaf must admit: `Conditional`, nothing unresolved,
/// one table with one `s_load_b64` entry indexed by the capture, the compare as
/// its only guard, every read linked to the entry; admitted by the new stage
/// only, and invisible to the plain and workgroup-footprint analyses.
fn admitted(
    name: &str,
    k: &Kernel,
    table: u32,
    bound: SealedBound,
    reads: &str,
) -> (KernargFacts, Pos) {
    let f = analyze_sealed(k, ARCH);
    assert_eq!(
        f.status,
        KernelStatus::Conditional,
        "{name}: {:?}",
        f.unresolved
    );
    assert!(f.unresolved.is_empty() && f.guards.is_empty() && f.indexed.is_empty());
    let rfl = positions(k, "v_readfirstlane_b32")[0];
    let cmp = positions(k, "s_cmp_")[0];
    let entry = *positions(k, "s_load_b64").last().unwrap();
    let reads = positions(k, reads);
    let [t] = &f.sealed[..] else {
        panic!("{name}: one table: {:?}", f.sealed)
    };
    assert_eq!(
        (t.table_arg_offset, t.bound, t.entry_bytes),
        (table, bound, 8),
        "{name}"
    );
    assert!(!t.null_guarded, "{name}");
    let [e] = &t.entries[..] else {
        panic!("{name}: one entry")
    };
    assert_eq!(
        (e.pc, e.class, e.path, e.width_bytes),
        (entry, AccessClass::SmemLoad, MemPath::Smem, 8),
        "{name}"
    );
    assert_eq!(e.index, SealedIndex::ReadFirstLane { pc: rfl }, "{name}");
    assert_eq!(
        e.index.to_string(),
        format!("readfirstlane@{rfl}"),
        "{name}"
    );
    assert_eq!(e.guard_pcs, [cmp], "{name}");
    let got: Vec<(u32, Vec<u32>)> = t
        .accesses
        .iter()
        .map(|a| (a.pc, a.entry_pcs.clone()))
        .collect();
    let want: Vec<(u32, Vec<u32>)> = reads.iter().map(|&p| (p, vec![entry])).collect();
    assert_eq!(got, want, "{name}");
    assert!(
        t.accesses.iter().all(|a| a.class == AccessClass::VmemLoad),
        "{name}"
    );
    // Only the new stage admits it; the unchanged analysis stays Unknown.
    let first = stage1(k);
    assert_eq!(first.status, KernelStatus::Unknown, "{name}");
    assert!(first.sealed.is_empty(), "{name}");
    assert_eq!(
        stage2(k),
        f,
        "{name}: the adopted result is the wave-read stage's"
    );
    // The plain analysis and the workgroup replay never see the leaf.
    let plain = analyze(k, ARCH);
    assert_eq!(plain.status, KernelStatus::Unknown, "{name}");
    assert!(plain.sealed.is_empty(), "{name}");
    let (wg, _) = analyze_for_wg(k, ARCH, true, &A1Budget::default());
    assert_eq!(wg.status, KernelStatus::Unknown, "{name}");
    assert!(wg.sealed.is_empty(), "{name}");
    assert_eq!(analyze_sealed(k, ARCH), f, "{name}: deterministic");
    (
        f,
        Pos {
            rfl,
            cmp,
            entry,
            reads,
        },
    )
}

fn admitted_n(name: &str, words: &[u32], bound: SealedBound) -> (KernargFacts, Pos) {
    admitted(name, &kernel(words, ARGS), 0, bound, "global_load_b32")
}

/// A fixture the leaf must refuse: `Unknown`, no sealed facts, the result of
/// the unchanged analysis byte for byte, and refused by the wave-read stage.
fn refused(name: &str, k: &Kernel) -> KernargFacts {
    let f = analyze_sealed(k, ARCH);
    assert_eq!(
        f.status,
        KernelStatus::Unknown,
        "{name}: {:?}",
        f.unresolved
    );
    assert!(f.sealed.is_empty(), "{name}");
    assert_eq!(
        f,
        stage1(k),
        "{name}: the first result is returned unchanged"
    );
    let second = stage2(k);
    assert_eq!(
        second.status,
        KernelStatus::Unknown,
        "{name}: wave-read stage {:?}",
        second.sealed
    );
    assert!(second.sealed.is_empty(), "{name}");
    f
}
fn refused_all(cases: &[(&str, &[u32])]) {
    for &(name, words) in cases {
        refused(name, &kernel(words, ARGS));
    }
}

const KB: SealedBound = SealedBound::Kernarg { offset: 24 };

#[test]
fn compare_orientations_with_a_kernarg_bound_are_conditional_sealed_tables() {
    // The index is the 8th instruction; each guard is `U <u n` on its passing
    // edge: fall-through or taken, true or false SCC, all four spellings.
    for (name, words) in [
        ("POS_LT_SCC0", POS_LT_SCC0),
        ("POS_GE_SCC1", POS_GE_SCC1),
        ("POS_GT_SCC0", POS_GT_SCC0),
        ("POS_LE_SCC1", POS_LE_SCC1),
        ("POS_LT_SCC1_TAKEN", POS_LT_SCC1_TAKEN),
        ("POS_GE_SCC0_TAKEN", POS_GE_SCC0_TAKEN),
        ("POS_GT_SCC1_TAKEN", POS_GT_SCC1_TAKEN),
        ("POS_LE_SCC0_TAKEN", POS_LE_SCC0_TAKEN),
        ("POS_ZEXT", POS_ZEXT),
        ("POS_JUMP_CORRIDOR", POS_JUMP_CORRIDOR),
        ("POS_NARROWED_EXEC", POS_NARROWED_EXEC),
        ("POS_SECOND_READ_UNRELATED", POS_SECOND_READ_UNRELATED),
    ] {
        let (_, p) = admitted_n(name, words, KB);
        let narrowed = name == "POS_NARROWED_EXEC";
        assert_eq!(p.rfl, if narrowed { 10 } else { 8 }, "{name}");
        assert_eq!(
            p.cmp,
            p.rfl + 1 + u32::from(name == "POS_SECOND_READ_UNRELATED"),
            "{name}"
        );
    }
}

#[test]
fn constant_bounds_are_recorded_as_constants() {
    let (f, _) = admitted_n("POS_CONST_BOUND", POS_CONST_BOUND, SealedBound::Const(64));
    assert_eq!(f.sealed[0].bound, SealedBound::Const(64));
    admitted_n(
        "POS_CONST_LITERAL_BOUND",
        POS_CONST_LITERAL_BOUND,
        SealedBound::Const(0x1000),
    );
}

#[test]
fn the_route_row_probe_shape_is_a_conditional_sealed_table() {
    // `v_readfirstlane_b32 s0, v1; s_cmp_ge_u32 s0, s28; s_cbranch_scc1 FAIL`
    // (passing = fall-through, the failing arm only ends the program), the
    // bound read by `s_load_b128` over kernarg 0x70.., the capture extended
    // and shifted in place in s0/s1, one `s_load_b64` entry of the table at
    // kernarg 0x50 and two `flat_load_b128` reads of it.
    let k = kernel(PROBE_SHAPE, PROBE_ARGS);
    let (f, p) = admitted(
        "PROBE_SHAPE",
        &k,
        0x50,
        SealedBound::Kernarg { offset: 0x70 },
        "flat_load_b128",
    );
    assert_eq!(p.reads.len(), 2);
    let t = &f.sealed[0];
    assert_eq!(
        t.entries[0].index.to_string(),
        format!("readfirstlane@{}", p.rfl)
    );
    assert_eq!(
        t.accesses.iter().map(|a| a.width_bytes).collect::<Vec<_>>(),
        [16, 16]
    );
    assert!(t.accesses.iter().all(|a| a.path == MemPath::Flat));
}

#[test]
fn a_loaded_index_on_a_global_load_b64_entry_is_still_admitted() {
    // The twin of the vector-entry negative below: the same entry load indexed
    // by a loaded dword keeps its legacy admission, unchanged and with no
    // second stage.
    let k = kernel(CTRL_LOAD_GLOBAL_LOAD_B64, ARGS);
    let f = analyze_sealed(&k, ARCH);
    assert_eq!(f.status, KernelStatus::Conditional, "{:?}", f.unresolved);
    let e = &f.sealed[0].entries[0];
    assert!(matches!(e.index, SealedIndex::Load { .. }));
    assert_eq!((e.class, e.path), (AccessClass::VmemLoad, MemPath::Global));
    assert_eq!(f, stage1(&k));
}

// (1) no compare/branch; entry hoisted above the branch.
#[test]
fn family_1_no_guard_or_a_hoisted_entry_stays_unknown() {
    refused_all(&[
        ("N1_UNGUARDED", N1_UNGUARDED),
        ("N1_HOISTED_ENTRY", N1_HOISTED_ENTRY),
    ]);
}

// (2) signed, unsigned <=, swapped operands, wrong polarity.
#[test]
fn family_2_wrong_relation_operands_or_polarity_stay_unknown() {
    refused_all(&[
        ("N2_SIGNED_LT", N2_SIGNED_LT),
        ("N2_UNSIGNED_LE", N2_UNSIGNED_LE),
        ("N2_UNSIGNED_GT_FALL", N2_UNSIGNED_GT_FALL),
        ("N2_SWAPPED_OPERANDS", N2_SWAPPED_OPERANDS),
        ("N2_WRONG_POLARITY", N2_WRONG_POLARITY),
        ("N2_WRONG_POLARITY_GE", N2_WRONG_POLARITY_GE),
        ("N2_EQ_ONLY", N2_EQ_ONLY),
        ("N2_WRONG_POLARITY_TAKEN", N2_WRONG_POLARITY_TAKEN),
    ]);
}

// (3) another value compared; a second scalarization; the index or an address
// half redefined after the guard.
#[test]
fn family_3_wrong_value_second_capture_or_redefinition_stay_unknown() {
    refused_all(&[
        ("N3_OTHER_SGPR", N3_OTHER_SGPR),
        ("N3_SECOND_READFIRSTLANE", N3_SECOND_READFIRSTLANE),
        ("N3_SECOND_LDS_READ", N3_SECOND_LDS_READ),
        ("N3_SECOND_READ_CHANGED_EXEC", N3_SECOND_READ_CHANGED_EXEC),
        ("N3_REDEFINE_U", N3_REDEFINE_U),
        ("N3_REDEFINE_U_FROM_OTHER", N3_REDEFINE_U_FROM_OTHER),
        ("N3_PARTIAL_HI_WRITE", N3_PARTIAL_HI_WRITE),
        ("N3_PARTIAL_LO_WRITE", N3_PARTIAL_LO_WRITE),
    ]);
}

// (4) a way past the guard: bypass on one predecessor, branch target equal to
// the fall-through, SCC clobbered, the failure edge rejoining before the load.
#[test]
fn family_4_a_second_way_into_the_load_stays_unknown() {
    refused_all(&[
        ("N4_BYPASS_ONE_PRED", N4_BYPASS_ONE_PRED),
        ("N4_TARGET_IS_FALLTHROUGH", N4_TARGET_IS_FALLTHROUGH),
        ("N4_SCC_CLOBBER", N4_SCC_CLOBBER),
        ("N4_FAIL_EDGE_REJOINS", N4_FAIL_EDGE_REJOINS),
        ("N4_COMPARE_IN_PRED_BLOCK", N4_COMPARE_IN_PRED_BLOCK),
    ]);
}

// (5) a per-lane index: vector compare and EXECZ (all lanes, one lane), or a
// scalar capture used only in the compare while the VGPR forms the address.
#[test]
fn family_5_a_per_lane_index_stays_unknown() {
    refused_all(&[
        ("N5_VECTOR_COMPARE_EXECZ", N5_VECTOR_COMPARE_EXECZ),
        ("N5_ONE_LANE_PASSES", N5_ONE_LANE_PASSES),
        ("N5_CAPTURE_ONLY_IN_COMPARE", N5_CAPTURE_ONLY_IN_COMPARE),
    ]);
}

// (6) planted extras on an otherwise admitted shape.
#[test]
fn family_6_planted_extras_stay_unknown() {
    refused_all(&[
        ("N6_EXTRA_OFFSET", N6_EXTRA_OFFSET),
        ("N6_EXTRA_STRIDE", N6_EXTRA_STRIDE),
        ("N6_PRE_EXTEND_SHIFT", N6_PRE_EXTEND_SHIFT),
        ("N6_EXTRA_TERM", N6_EXTRA_TERM),
        ("N6_FALSE_ARM_ENTRY", N6_FALSE_ARM_ENTRY),
        ("N6_FALSE_ARM_DEREF", N6_FALSE_ARM_DEREF),
        ("N6_READ_IN_LOOP", N6_READ_IN_LOOP),
        ("N6_ENTRY_IN_LOOP", N6_ENTRY_IN_LOOP),
        ("N6_BOUND_FROM_MEMORY", N6_BOUND_FROM_MEMORY),
        ("N6_STORE_THROUGH_ENTRY", N6_STORE_THROUGH_ENTRY),
        ("N6_ATOMIC_THROUGH_ENTRY", N6_ATOMIC_THROUGH_ENTRY),
        ("N6_POINTER_STORED", N6_POINTER_STORED),
        ("N6_STALE_POINTER_AT_JOIN", N6_STALE_POINTER_AT_JOIN),
        ("N6_ENTRY_POINTER_AS_INDEX", N6_ENTRY_POINTER_AS_INDEX),
    ]);
}

#[test]
fn family_6_budget_and_undecodable_instruction_stay_unknown() {
    // An exhausted fixpoint budget: the first result, with the budget as the
    // only reason; the wave-read stage is not run.
    let k = kernel(POS_LT_SCC0, ARGS);
    let tight = A1Budget {
        fixpoint_work_per_inst: 1,
    };
    let f = analyze_sealed_budgeted(&k, ARCH, &tight);
    assert_eq!(f.status, KernelStatus::Unknown);
    assert!(f.sealed.is_empty());
    assert_eq!(rule_set(&f), [RULE_FIXPOINT_BUDGET]);
    assert_eq!(
        f,
        analyze_core(&k, ARCH, None, true, &[], false, false, &tight).0
    );
    // An undecodable capture or compare: nothing is claimed.
    for mnemonic in ["v_readfirstlane_b32", "s_cmp_", "s_load_b64"] {
        let mut k = kernel(POS_LT_SCC0, ARGS);
        let pos = *positions(&k, mnemonic).last().unwrap() as usize;
        let id = k.body.layout[pos];
        k.body.insts.get_mut(id).unwrap().operands.clear();
        let f = analyze_sealed(&k, ARCH);
        assert_eq!(f.status, KernelStatus::Unknown, "{mnemonic}");
        assert!(f.sealed.is_empty(), "{mnemonic}");
    }
}

// (7) the positive shape on a wave64 object.
#[test]
fn family_7_the_positive_shape_on_wave64_stays_unknown() {
    for (name, words, args) in [
        ("POS_LT_SCC0", POS_LT_SCC0, ARGS),
        ("POS_GE_SCC0_TAKEN", POS_GE_SCC0_TAKEN, ARGS),
        ("PROBE_SHAPE", PROBE_SHAPE, PROBE_ARGS),
    ] {
        let mut k = kernel(words, args);
        k.wave = Wave::Wave64;
        if let Abi::Hsa { metadata, .. } = &mut k.abi {
            metadata.parsed.wavefront_size = 64;
        }
        refused(name, &k);
    }
}

// (8) the token as the bound.
#[test]
fn family_8_the_token_as_the_bound_stays_unknown() {
    refused_all(&[
        ("N8_TOKEN_AS_BOUND", N8_TOKEN_AS_BOUND),
        ("N8_TOKEN_AS_BOUND_REVERSED", N8_TOKEN_AS_BOUND_REVERSED),
        ("N8_TOKEN_AS_BOUND_GE", N8_TOKEN_AS_BOUND_GE),
    ]);
}

// (9) the token indexing a `global_load_b64` or `flat_load_b64` entry.
#[test]
fn family_9_the_token_on_a_vector_entry_load_stays_unknown() {
    refused_all(&[
        ("N9_TOKEN_GLOBAL_LOAD_B64", N9_TOKEN_GLOBAL_LOAD_B64),
        ("N9_TOKEN_FLAT_LOAD_B64", N9_TOKEN_FLAT_LOAD_B64),
    ]);
}

#[test]
fn refusals_name_the_failed_rule() {
    // The reasons a refused kernel reports are those of the unchanged
    // analysis, never a new `sealed-*` rule.
    for (name, words, rule) in [
        ("N1_UNGUARDED", N1_UNGUARDED, "base-memory-derived"),
        (
            "N9_TOKEN_GLOBAL_LOAD_B64",
            N9_TOKEN_GLOBAL_LOAD_B64,
            "base-memory-derived",
        ),
        ("N6_EXTRA_OFFSET", N6_EXTRA_OFFSET, "base-memory-derived"),
    ] {
        let f = refused(name, &kernel(words, ARGS));
        assert!(rule_set(&f).contains(&rule), "{name}: {:?}", f.unresolved);
        assert!(
            f.unresolved.iter().all(|u| !u.rule.starts_with("sealed-")),
            "{name}"
        );
    }
    // The wave-read stage's own refusals, by rule.
    for (name, words, rule) in [
        ("N1_UNGUARDED", N1_UNGUARDED, "sealed-index-unguarded"),
        (
            "N1_HOISTED_ENTRY",
            N1_HOISTED_ENTRY,
            "sealed-index-unguarded",
        ),
        ("N2_SIGNED_LT", N2_SIGNED_LT, "sealed-index-unguarded"),
        ("N2_UNSIGNED_LE", N2_UNSIGNED_LE, "sealed-index-unguarded"),
        (
            "N2_SWAPPED_OPERANDS",
            N2_SWAPPED_OPERANDS,
            "sealed-index-unguarded",
        ),
        (
            "N2_WRONG_POLARITY",
            N2_WRONG_POLARITY,
            "sealed-index-unguarded",
        ),
        (
            "N2_WRONG_POLARITY_TAKEN",
            N2_WRONG_POLARITY_TAKEN,
            "sealed-index-unguarded",
        ),
        ("N3_OTHER_SGPR", N3_OTHER_SGPR, "sealed-index-unguarded"),
        (
            "N3_SECOND_READFIRSTLANE",
            N3_SECOND_READFIRSTLANE,
            "sealed-index-unguarded",
        ),
        (
            "N3_SECOND_READ_CHANGED_EXEC",
            N3_SECOND_READ_CHANGED_EXEC,
            "sealed-index-unguarded",
        ),
        (
            "N4_BYPASS_ONE_PRED",
            N4_BYPASS_ONE_PRED,
            "sealed-index-unguarded",
        ),
        (
            "N4_TARGET_IS_FALLTHROUGH",
            N4_TARGET_IS_FALLTHROUGH,
            "sealed-guard-corridor",
        ),
        ("N4_SCC_CLOBBER", N4_SCC_CLOBBER, "sealed-index-unguarded"),
        (
            "N4_FAIL_EDGE_REJOINS",
            N4_FAIL_EDGE_REJOINS,
            "sealed-index-unguarded",
        ),
        (
            "N4_COMPARE_IN_PRED_BLOCK",
            N4_COMPARE_IN_PRED_BLOCK,
            "sealed-index-unguarded",
        ),
        (
            "N6_FALSE_ARM_ENTRY",
            N6_FALSE_ARM_ENTRY,
            "sealed-table-other-access",
        ),
        (
            "N6_ENTRY_IN_LOOP",
            N6_ENTRY_IN_LOOP,
            "sealed-entry-in-cycle",
        ),
        (
            "N6_BOUND_FROM_MEMORY",
            N6_BOUND_FROM_MEMORY,
            "sealed-index-unguarded",
        ),
        (
            "N6_STORE_THROUGH_ENTRY",
            N6_STORE_THROUGH_ENTRY,
            "sealed-table-write",
        ),
        (
            "N6_ATOMIC_THROUGH_ENTRY",
            N6_ATOMIC_THROUGH_ENTRY,
            "sealed-table-write",
        ),
        (
            "N6_POINTER_STORED",
            N6_POINTER_STORED,
            "sealed-table-value-stored",
        ),
        (
            "N6_STALE_POINTER_AT_JOIN",
            N6_STALE_POINTER_AT_JOIN,
            "sealed-table-use-not-dominated",
        ),
        (
            "N6_ENTRY_POINTER_AS_INDEX",
            N6_ENTRY_POINTER_AS_INDEX,
            "sealed-table-value-in-address",
        ),
        (
            "N8_TOKEN_AS_BOUND",
            N8_TOKEN_AS_BOUND,
            "sealed-index-unguarded",
        ),
        (
            "N8_TOKEN_AS_BOUND_REVERSED",
            N8_TOKEN_AS_BOUND_REVERSED,
            "sealed-index-unguarded",
        ),
        (
            "N8_TOKEN_AS_BOUND_GE",
            N8_TOKEN_AS_BOUND_GE,
            "sealed-index-unguarded",
        ),
    ] {
        let f = stage2(&kernel(words, ARGS));
        assert!(rule_set(&f).contains(&rule), "{name}: {:?}", f.unresolved);
    }
    // Shapes that are not wave-read entries at all (no candidate, no new rule):
    // the extended address, a per-lane index, a vector or flat entry load, a
    // redefined index or address half, a capture inside a loop.
    for (name, words) in [
        ("N3_REDEFINE_U", N3_REDEFINE_U),
        ("N3_PARTIAL_HI_WRITE", N3_PARTIAL_HI_WRITE),
        ("N3_PARTIAL_LO_WRITE", N3_PARTIAL_LO_WRITE),
        ("N5_VECTOR_COMPARE_EXECZ", N5_VECTOR_COMPARE_EXECZ),
        ("N5_ONE_LANE_PASSES", N5_ONE_LANE_PASSES),
        ("N5_CAPTURE_ONLY_IN_COMPARE", N5_CAPTURE_ONLY_IN_COMPARE),
        ("N6_EXTRA_OFFSET", N6_EXTRA_OFFSET),
        ("N6_EXTRA_STRIDE", N6_EXTRA_STRIDE),
        ("N6_PRE_EXTEND_SHIFT", N6_PRE_EXTEND_SHIFT),
        ("N6_EXTRA_TERM", N6_EXTRA_TERM),
        ("N6_READ_IN_LOOP", N6_READ_IN_LOOP),
        ("N9_TOKEN_GLOBAL_LOAD_B64", N9_TOKEN_GLOBAL_LOAD_B64),
        ("N9_TOKEN_FLAT_LOAD_B64", N9_TOKEN_FLAT_LOAD_B64),
    ] {
        let f = stage2(&kernel(words, ARGS));
        assert_eq!(rule_set(&f), ["base-memory-derived"], "{name}");
    }
}

#[test]
fn existing_sealed_cases_do_not_run_the_second_stage() {
    // No readfirstlane: the two-stage entry point is the unchanged analysis.
    for words in [super::tests::POSITIVE] {
        let k = kernel(words, ARGS);
        let f = analyze_sealed(&k, ARCH);
        assert_eq!(f.status, KernelStatus::Conditional);
        assert_eq!(f, stage1(&k));
        assert!(matches!(
            f.sealed[0].entries[0].index,
            SealedIndex::Load { .. }
        ));
    }
}

// ---------------------------------------------------------------------------
// Fixtures (gfx1201 llvm-mc, wave32). Regenerate from the listed sources.
// ---------------------------------------------------------------------------

// POS_LT_SCC0
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_LT_SCC0: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// POS_GE_SCC1
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_ge_u32 s11, s10
//   s_cbranch_scc1 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_GE_SCC1: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf090a0b, 0xbfa2000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// POS_GT_SCC0
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_gt_u32 s10, s11
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_GT_SCC0: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf080b0a, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// POS_LE_SCC1
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_le_u32 s10, s11
//   s_cbranch_scc1 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_LE_SCC1: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0b0b0a, 0xbfa2000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// POS_LT_SCC1_TAKEN
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc1 .Lbody
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const POS_LT_SCC1_TAKEN: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa20001,
    0xbfb00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// POS_GE_SCC0_TAKEN
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_ge_u32 s11, s10
//   s_cbranch_scc0 .Lbody
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const POS_GE_SCC0_TAKEN: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf090a0b, 0xbfa10001,
    0xbfb00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// POS_GT_SCC1_TAKEN
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_gt_u32 s10, s11
//   s_cbranch_scc1 .Lbody
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const POS_GT_SCC1_TAKEN: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf080b0a, 0xbfa20001,
    0xbfb00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// POS_LE_SCC0_TAKEN
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_le_u32 s10, s11
//   s_cbranch_scc0 .Lbody
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const POS_LE_SCC0_TAKEN: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0b0b0a, 0xbfa10001,
    0xbfb00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// POS_CONST_BOUND
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, 64
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_CONST_BOUND: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0ac00b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// POS_CONST_LITERAL_BOUND
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, 0x1000
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_CONST_LITERAL_BOUND: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0aff0b, 0x00001000,
    0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// POS_ZEXT
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_mov_b32 s13, 0
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_ZEXT: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000f,
    0xbe8c000b, 0xbe8d0080, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// POS_JUMP_CORRIDOR
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_branch .Lmid
//   .Lmid:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_JUMP_CORRIDOR: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0xbfa00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// POS_NARROWED_EXEC
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_cmp_gt_u32_e32 vcc_lo, 16, v0
//   s_and_saveexec_b32 s20, vcc_lo
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_NARROWED_EXEC: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7c980090, 0xbe94206a, 0x7e160501,
    0xbf0a0a0b, 0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000,
    0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000,
    0x00000003, 0xbfb00000,
];

// POS_SECOND_READ_UNRELATED
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   v_readfirstlane_b32 s21, v2
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const POS_SECOND_READ_UNRELATED: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0x7e2a0502, 0xbf0a0a0b,
    0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// PROBE_SHAPE
//   s_load_b128 s[28:31], s[0:1], 0x70
//   s_load_b256 s[20:27], s[0:1], 0x40
//   v_mov_b32_e32 v1, 0
//   v_lshlrev_b32_e32 v5, 5, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v1 offset:41216
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s0, v1
//   s_cmp_ge_u32 s0, s28
//   s_cbranch_scc1 .Lfail
//   s_ashr_i32 s1, s0, 31
//   s_mul_i32 s5, s30, s5
//   s_lshl_b64 s[0:1], s[0:1], 3
//   v_lshlrev_b32_e32 v1, 5, v5
//   s_add_nc_u64 s[0:1], s[24:25], s[0:1]
//   s_sub_co_i32 s24, s6, s5
//   s_load_b64 s[0:1], s[0:1], 0x0
//   s_lshl_b32 s6, s24, 8
//   s_ashr_i32 s7, s6, 31
//   s_lshl_b64 s[6:7], s[6:7], 2
//   s_wait_kmcnt 0x0
//   s_add_nc_u64 s[0:1], s[0:1], s[6:7]
//   v_add_co_u32 v2, s0, s0, v1
//   v_add_co_ci_u32_e64 v3, null, s1, 0, s0
//   flat_load_b128 v[6:9], v[2:3]
//   flat_load_b128 v[18:21], v[2:3] offset:16
//   s_wait_loadcnt_dscnt 0x0
//   global_store_b128 v1, v[6:9], s[22:23]
//   .Lfail:
//   s_endpgm
const PROBE_SHAPE: &[u32] = &[
    0xf4004700, 0xf8000070, 0xf4006500, 0xf8000040, 0x7e020280, 0x300a0085, 0xbfc70000, 0xd8d8a100,
    0x01000001, 0xbfc60000, 0x7e000501, 0xbf091c00, 0xbfa2001b, 0x86019f00, 0x9605051e, 0x84808300,
    0x30020a85, 0xa9800018, 0x81980506, 0xf4002000, 0xf8000000, 0x84068818, 0x86079f06, 0x84868206,
    0xbfc70000, 0xa9800600, 0xd7000002, 0x02020200, 0xd5207c03, 0x00010001, 0xec05c07c, 0x00000006,
    0x00000002, 0xec05c07c, 0x00000012, 0x00001002, 0xbfc80000, 0xee074016, 0x03000000, 0x00000001,
    0xbfb00000,
];

// CTRL_LOAD_GLOBAL_LOAD_B64
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   s_load_b32 s11, s[6:7], 0x0
//   s_wait_kmcnt 0x0
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   v_mov_b32_e32 v6, 0
//   global_load_b64 v[8:9], v6, s[18:19]
//   s_wait_loadcnt 0x0
//   global_load_b32 v4, v[8:9], off
//   s_wait_loadcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const CTRL_LOAD_GLOBAL_LOAD_B64: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0xf40002c3, 0xf8000000, 0xbfc70000,
    0xbf0a0a0b, 0xbfa10011, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0x7e0c0280, 0xee054012,
    0x00000008, 0x00000006, 0xbfc00000, 0xee05007c, 0x00000004, 0x00000008, 0xbfc00000, 0x7e060280,
    0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N1_UNGUARDED
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const N1_UNGUARDED: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbe8c000b, 0x860d9f0b,
    0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004,
    0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N1_HOISTED_ENTRY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N1_HOISTED_ENTRY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbe8c000b, 0x860d9f0b,
    0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0xbf0a0a0b, 0xbfa10008, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_SIGNED_LT
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_i32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_SIGNED_LT: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf040a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_UNSIGNED_LE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_le_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_UNSIGNED_LE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0b0a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_UNSIGNED_GT_FALL
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_gt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_UNSIGNED_GT_FALL: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf080a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_SWAPPED_OPERANDS
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s10, s11
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_SWAPPED_OPERANDS: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0b0a, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_WRONG_POLARITY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc1 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_WRONG_POLARITY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa2000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_WRONG_POLARITY_GE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_ge_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_WRONG_POLARITY_GE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf090a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_EQ_ONLY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_eq_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N2_EQ_ONLY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf060a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N2_WRONG_POLARITY_TAKEN
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lbody
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const N2_WRONG_POLARITY_TAKEN: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10001,
    0xbfb00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N3_OTHER_SGPR
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s16, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_OTHER_SGPR: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a10, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N3_SECOND_READFIRSTLANE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   v_readfirstlane_b32 s11, v1
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_SECOND_READFIRSTLANE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0x7e160501, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N3_SECOND_LDS_READ
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   ds_load_b32 v5, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v5
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_SECOND_LDS_READ: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10013,
    0xd8d80000, 0x05000002, 0xbfc60000, 0x7e160505, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04,
    0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000,
    0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N3_SECOND_READ_CHANGED_EXEC
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   v_cmp_gt_u32_e32 vcc_lo, 16, v0
//   s_and_saveexec_b32 s20, vcc_lo
//   v_readfirstlane_b32 s11, v1
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_SECOND_READ_CHANGED_EXEC: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10012,
    0x7c980090, 0xbe94206a, 0x7e160501, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389,
    0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008,
    0x02000000, 0x00000003, 0xbfb00000,
];

// N3_REDEFINE_U
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_add_u32 s11, s11, 1
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_REDEFINE_U: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0x800b810b, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N3_REDEFINE_U_FROM_OTHER
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s11, s16
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_REDEFINE_U_FROM_OTHER: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0xbe8b0010, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N3_PARTIAL_HI_WRITE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_mov_b32 s13, 0
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_PARTIAL_HI_WRITE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xbe8d0080, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N3_PARTIAL_LO_WRITE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_mov_b32 s12, s16
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N3_PARTIAL_LO_WRITE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xbe8c0010, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N4_BYPASS_ONE_PRED
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_eq_u32 s16, 0
//   s_cbranch_scc1 .Lbody
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N4_BYPASS_ONE_PRED: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf068010, 0xbfa20002,
    0xbf0a0a0b, 0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000,
    0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000,
    0x00000003, 0xbfb00000,
];

// N4_TARGET_IS_FALLTHROUGH
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lnext
//   .Lnext:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N4_TARGET_IS_FALLTHROUGH: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10000,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N4_SCC_CLOBBER
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_and_b32 s20, s20, s20
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N4_SCC_CLOBBER: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0x8b141414,
    0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N4_FAIL_EDGE_REJOINS
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lskip
//   s_mov_b32 s20, 1
//   .Lskip:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N4_FAIL_EDGE_REJOINS: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10001,
    0xbe940081, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N4_COMPARE_IN_PRED_BLOCK
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc1 .Lpre
//   .Lpre:
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N4_COMPARE_IN_PRED_BLOCK: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa20000,
    0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N5_VECTOR_COMPARE_EXECZ
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_mov_b32_e32 v3, 0
//   v_cmp_gt_u32_e32 vcc_lo, s10, v1
//   s_and_saveexec_b32 s20, vcc_lo
//   s_cbranch_execz .Lend
//   v_lshlrev_b32_e32 v6, 3, v1
//   v_mov_b32_e32 v7, 0
//   global_load_b64 v[8:9], v6, s[4:5]
//   s_wait_loadcnt 0x0
//   global_load_b32 v4, v[8:9], off
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N5_VECTOR_COMPARE_EXECZ: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e060280, 0x7c98020a, 0xbe94206a,
    0xbfa5000d, 0x300c0283, 0x7e0e0280, 0xee054004, 0x00000008, 0x00000006, 0xbfc00000, 0xee05007c,
    0x00000004, 0x00000008, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N5_ONE_LANE_PASSES
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_mov_b32_e32 v3, 0
//   v_cmp_eq_u32_e32 vcc_lo, 0, v0
//   s_and_saveexec_b32 s20, vcc_lo
//   s_cbranch_execz .Lend
//   v_lshlrev_b32_e32 v6, 3, v1
//   v_mov_b32_e32 v7, 0
//   global_load_b64 v[8:9], v6, s[4:5]
//   s_wait_loadcnt 0x0
//   global_load_b32 v4, v[8:9], off
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N5_ONE_LANE_PASSES: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e060280, 0x7c940080, 0xbe94206a,
    0xbfa5000d, 0x300c0283, 0x7e0e0280, 0xee054004, 0x00000008, 0x00000006, 0xbfc00000, 0xee05007c,
    0x00000004, 0x00000008, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N5_CAPTURE_ONLY_IN_COMPARE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   v_mov_b32_e32 v3, 0
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   v_lshlrev_b32_e32 v6, 3, v1
//   v_mov_b32_e32 v7, 0
//   global_load_b64 v[8:9], v6, s[4:5]
//   s_wait_loadcnt 0x0
//   global_load_b32 v4, v[8:9], off
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N5_CAPTURE_ONLY_IN_COMPARE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0x7e060280, 0xbf0a0a0b,
    0xbfa1000d, 0x300c0283, 0x7e0e0280, 0xee054004, 0x00000008, 0x00000006, 0xbfc00000, 0xee05007c,
    0x00000004, 0x00000008, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_EXTRA_OFFSET
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x8
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_EXTRA_OFFSET: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000008, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_EXTRA_STRIDE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 4
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_EXTRA_STRIDE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000f,
    0xbe8c000b, 0x860d9f0b, 0x848c840c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_PRE_EXTEND_SHIFT
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_lshl_b32 s12, s11, 3
//   s_ashr_i32 s13, s12, 31
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_PRE_EXTEND_SHIFT: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000e,
    0x840c830b, 0x860d9f0c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e,
    0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_EXTRA_TERM
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_add_nc_u64 s[18:19], s[18:19], s[8:9]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_EXTRA_TERM: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10010,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xa9920812, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N6_FALSE_ARM_ENTRY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc1 .Lbody
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const N6_FALSE_ARM_ENTRY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa20010,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_FALSE_ARM_DEREF
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc1 .Lbody
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
//   .Lbody:
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_endpgm
const N6_FALSE_ARM_DEREF: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa20009,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0xbfb00000,
];

// N6_READ_IN_LOOP
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   s_mov_b32 s20, 4
//   .Lloop:
//   v_readfirstlane_b32 s11, v1
//   s_sub_u32 s20, s20, 1
//   s_cmp_lg_u32 s20, 0
//   s_cbranch_scc1 .Lloop
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_READ_IN_LOOP: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0xbe940084, 0x7e160501, 0x80948114,
    0xbf078014, 0xbfa2fffc, 0xbf0a0a0b, 0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04,
    0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000,
    0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_ENTRY_IN_LOOP
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_mov_b32 s20, 4
//   .Lloop:
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   s_sub_u32 s20, s20, 1
//   s_cmp_lg_u32 s20, 0
//   s_cbranch_scc1 .Lloop
//   .Lend:
//   s_endpgm
const N6_ENTRY_IN_LOOP: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbe940084, 0xbf0a0a0b,
    0xbfa10012, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000,
    0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003,
    0x80948114, 0xbf078014, 0xbfa2ffec, 0xbfb00000,
];

// N6_BOUND_FROM_MEMORY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_load_b32 s10, s[6:7], 0x0
//   s_wait_kmcnt 0x0
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_BOUND_FROM_MEMORY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xf4000283, 0xf8000000,
    0xbfc70000, 0xbf0a0a0b, 0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389,
    0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008,
    0x02000000, 0x00000003, 0xbfb00000,
];

// N6_STORE_THROUGH_ENTRY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   v_mov_b32_e32 v4, 1
//   global_store_b32 v3, v4, s[14:15]
//   .Lend:
//   s_endpgm
const N6_STORE_THROUGH_ENTRY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000c,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0x7e080281, 0xee06800e, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_ATOMIC_THROUGH_ENTRY
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   v_mov_b32_e32 v4, 1
//   global_atomic_add_u32 v3, v4, s[14:15]
//   .Lend:
//   s_endpgm
const N6_ATOMIC_THROUGH_ENTRY: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa1000c,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0x7e080281, 0xee0d400e, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_POINTER_STORED
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   v_mov_b32_e32 v6, s14
//   v_mov_b32_e32 v7, s15
//   global_store_b64 v3, v[6:7], s[8:9]
//   .Lend:
//   s_endpgm
const N6_POINTER_STORED: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10014,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0x7e0c020e,
    0x7e0e020f, 0xee06c008, 0x03000000, 0x00000003, 0xbfb00000,
];

// N6_STALE_POINTER_AT_JOIN
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Ljoin
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   .Ljoin:
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_STALE_POINTER_AT_JOIN: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10007,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N6_ENTRY_POINTER_AS_INDEX
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   s_lshl_b64 s[22:23], s[14:15], 3
//   s_add_nc_u64 s[22:23], s[4:5], s[22:23]
//   s_load_b64 s[24:25], s[22:23], 0x0
//   s_wait_kmcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N6_ENTRY_POINTER_AS_INDEX: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10014,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280,
    0xee05000e, 0x00000004, 0x00000003, 0xbfc00000, 0x8496830e, 0xa9961604, 0xf400260b, 0xf8000000,
    0xbfc70000, 0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N8_TOKEN_AS_BOUND
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   ds_load_b32 v5, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s21, v5
//   s_cmp_lt_u32 s11, s21
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N8_TOKEN_AS_BOUND: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xd8d80000, 0x05000002,
    0xbfc60000, 0x7e2a0505, 0xbf0a150b, 0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04,
    0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000,
    0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N8_TOKEN_AS_BOUND_REVERSED
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   ds_load_b32 v5, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s21, v5
//   s_cmp_lt_u32 s21, s11
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N8_TOKEN_AS_BOUND_REVERSED: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xd8d80000, 0x05000002,
    0xbfc60000, 0x7e2a0505, 0xbf0a0b15, 0xbfa1000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04,
    0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000,
    0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N8_TOKEN_AS_BOUND_GE
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   ds_load_b32 v5, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s21, v5
//   s_cmp_ge_u32 s11, s21
//   s_cbranch_scc1 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   s_load_b64 s[14:15], s[18:19], 0x0
//   s_wait_kmcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_load_b32 v4, v3, s[14:15]
//   s_wait_loadcnt 0x0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N8_TOKEN_AS_BOUND_GE: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xd8d80000, 0x05000002,
    0xbfc60000, 0x7e2a0505, 0xbf09150b, 0xbfa2000f, 0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04,
    0xf4002389, 0xf8000000, 0xbfc70000, 0x7e060280, 0xee05000e, 0x00000004, 0x00000003, 0xbfc00000,
    0xee068008, 0x02000000, 0x00000003, 0xbfb00000,
];

// N9_TOKEN_GLOBAL_LOAD_B64
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   v_mov_b32_e32 v6, 0
//   global_load_b64 v[8:9], v6, s[18:19]
//   s_wait_loadcnt 0x0
//   global_load_b32 v4, v[8:9], off
//   s_wait_loadcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N9_TOKEN_GLOBAL_LOAD_B64: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10011,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0x7e0c0280, 0xee054012, 0x00000008, 0x00000006,
    0xbfc00000, 0xee05007c, 0x00000004, 0x00000008, 0xbfc00000, 0x7e060280, 0xee068008, 0x02000000,
    0x00000003, 0xbfb00000,
];

// N9_TOKEN_FLAT_LOAD_B64
//   s_load_b128 s[4:7], s[0:1], 0x0
//   s_load_b64 s[8:9], s[0:1], 0x10
//   s_load_b32 s10, s[0:1], 0x18
//   s_load_b32 s16, s[0:1], 0x1c
//   v_lshlrev_b32_e32 v2, 2, v0
//   s_wait_kmcnt 0x0
//   ds_load_b32 v1, v2
//   s_wait_dscnt 0x0
//   v_readfirstlane_b32 s11, v1
//   s_cmp_lt_u32 s11, s10
//   s_cbranch_scc0 .Lend
//   s_mov_b32 s12, s11
//   s_ashr_i32 s13, s11, 31
//   s_lshl_b64 s[12:13], s[12:13], 3
//   s_add_nc_u64 s[18:19], s[4:5], s[12:13]
//   v_mov_b32_e32 v6, s18
//   v_mov_b32_e32 v7, s19
//   flat_load_b64 v[8:9], v[6:7]
//   s_wait_loadcnt_dscnt 0x0
//   global_load_b32 v4, v[8:9], off
//   s_wait_loadcnt 0x0
//   v_mov_b32_e32 v3, 0
//   global_store_b32 v3, v4, s[8:9]
//   .Lend:
//   s_endpgm
const N9_TOKEN_FLAT_LOAD_B64: &[u32] = &[
    0xf4004100, 0xf8000000, 0xf4002200, 0xf8000010, 0xf4000280, 0xf8000018, 0xf4000400, 0xf800001c,
    0x30040082, 0xbfc70000, 0xd8d80000, 0x01000002, 0xbfc60000, 0x7e160501, 0xbf0a0a0b, 0xbfa10012,
    0xbe8c000b, 0x860d9f0b, 0x848c830c, 0xa9920c04, 0x7e0c0212, 0x7e0e0213, 0xec05407c, 0x00000008,
    0x00000006, 0xbfc80000, 0xee05007c, 0x00000004, 0x00000008, 0xbfc00000, 0x7e060280, 0xee068008,
    0x02000000, 0x00000003, 0xbfb00000,
];
