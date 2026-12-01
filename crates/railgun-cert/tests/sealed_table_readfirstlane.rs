// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The sealed-table certificate on the wave-read route-row probe (gfx1100 and
//! gfx1201 builds of the one-launch Inkling route row): the table entry
//! `scale_ptrs[e]` is indexed by `e = readfirstlane(chosen_idx[s])`, guarded by
//! the scalar compare `e <u n_experts` whose passing edge is the load's only
//! way in, and read through by two `flat_load_b128`. Each receipt is
//! Conditional with a `sealed_table` witness requirement and a case digest
//! that binds object, device ELF, arch, symbol, the index site, the compare,
//! the table, the bound, the entry and both linked reads; it round-trips,
//! fails admission when any of them changes, is never proven, and its Whole16
//! node is `conditional, witness required`.
use railgun_cert::whole16::{build_with, ClassSpec, SequenceEntry};
use railgun_cert::{
    case_digest, certify, sha256_hex, KernelRecord, Receipt, SEALED_BOUND_CONST,
    SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, STATUS_PROVEN, WITNESS_INDEXED_BIND,
    WITNESS_SEALED_TABLE,
};
use railgun_corpus::window::{ConditionalWitness, NodeRoute, RuntimeNode, NODE_CONDITIONAL};

const GFX1100: &[u8] = include_bytes!("fixtures/inkling2_route_row_readfirstlane.gfx1100.hsaco");
const GFX1201: &[u8] = include_bytes!("fixtures/inkling2_route_row_readfirstlane.gfx1201.hsaco");
const SYMBOL: &str = "inkling2_fz_route_row_f32_own_gfx11";
const PIN: &str = "0000000000000000000000000000000000000000000000000000000000000001";

struct Case {
    object: &'static [u8],
    arch: &'static str,
    object_sha: &'static str,
    elf_sha: &'static str,
    /// Layout positions: capture, compare (the guard), entry load, the two reads.
    capture: u32,
    entry: u32,
    reads: [u32; 2],
}

const CASES: &[Case] = &[
    Case {
        object: GFX1100,
        arch: "gfx1100",
        object_sha: "c2f1d64962045c545306ed1022610774e9600a1d8ce850301c264cee4e0d498b",
        elf_sha: "713c6b9c0328af2a82c73a203403a22f78601de6f9982bf0831d1580c82d731d",
        capture: 2412,
        entry: 2422,
        reads: [2435, 2439],
    },
    Case {
        object: GFX1201,
        arch: "gfx1201",
        object_sha: "1eea98c5d920f8b99baea5200c6ddb0edea8c794994e2fd1455f450775fafa14",
        elf_sha: "302138f9b30793cdf16225f6e2ae280fe12ed152663c293bea0e0714ecac4472",
        capture: 2466,
        entry: 2477,
        reads: [2491, 2495],
    },
];

fn kernel(r: &Receipt) -> &KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == SYMBOL)
        .expect("kernel present")
}
fn admits(r: &Receipt, k: &KernelRecord) -> bool {
    k.validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
        .is_ok()
}

#[test]
fn the_probe_objects_are_the_pinned_ones() {
    for c in CASES {
        let r = certify(c.object, None).expect("certifies");
        assert_eq!(r.object_sha256, c.object_sha, "{}", c.arch);
        assert_eq!(r.device_elf_sha256, c.elf_sha, "{}", c.arch);
        assert_eq!(r.arch, c.arch);
    }
}

#[test]
fn route_row_probes_are_conditional_sealed_tables_with_a_valid_case_digest() {
    for c in CASES {
        let r = certify(c.object, None).expect("certifies");
        let k = kernel(&r);
        assert_eq!(
            k.status, STATUS_CONDITIONAL,
            "{}: {:?}",
            c.arch, k.unresolved
        );
        assert_ne!(k.status, STATUS_PROVEN);
        assert!(k.unresolved.is_empty(), "{}", c.arch);
        assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE], "{}", c.arch);
        assert!(k.guards.is_empty() && k.indexed_effects.is_empty());
        assert_eq!(k.differential.status, "pass", "{}", c.arch);
        assert!(admits(&r, k), "{}", c.arch);
        // One table: kernarg +0x50, bound the by-value `n_experts` at +0x70.
        let [t] = &k.sealed_tables[..] else {
            panic!("{}: one table, got {:?}", c.arch, k.sealed_tables)
        };
        assert_eq!(t.table_arg_offset, 80);
        assert_eq!(
            (t.bound_kind.as_str(), t.bound_value, t.entry_bytes),
            (SEALED_BOUND_KERNARG, 112, 8)
        );
        assert!(!t.null_guarded);
        // One scalar entry fetch indexed by the capture, guarded by the compare
        // right after it, and two reads linked to that entry.
        let [e] = &t.entries[..] else { panic!() };
        assert_eq!(
            (e.class.as_str(), e.path.as_str(), e.width),
            ("smem_load", "smem", 8)
        );
        assert_eq!(e.pc, c.entry);
        assert_eq!(e.index_expr, format!("readfirstlane@{}", c.capture));
        assert_eq!(e.guard_pcs, [c.capture + 1]);
        let reads: Vec<u32> = t.accesses.iter().map(|a| a.pc).collect();
        assert_eq!(reads, c.reads);
        assert!(t.accesses.iter().all(|a| a.class == "vmem_load"
            && a.path == "flat"
            && a.width == 16
            && a.entry_pcs == [e.pc]));
        // The two reads are exactly the unguarded analysis' refusals.
        assert_eq!(k.unguarded_unresolved.len(), 2, "{}", c.arch);
        assert!(k
            .unguarded_unresolved
            .iter()
            .all(|u| u.rule == "base-memory-derived"));
        let mut refused: Vec<u32> = k.unguarded_unresolved.iter().filter_map(|u| u.pc).collect();
        refused.sort_unstable();
        assert_eq!(refused.len(), 2);
        // The table argument is read, never written.
        let table_arg = k.args.iter().find(|a| a.offset == 80).expect("arg 80");
        assert_eq!(table_arg.mode.as_deref(), Some("read"));
        assert!(r.obligations.iter().any(|o| o == "SealedTableWitness"));
        assert!(!r.obligations.iter().any(|o| o == "IndexedBindWitness"));
        assert!(r
            .railgun
            .assumptions
            .iter()
            .any(|a| a.starts_with("SealedTable:")));
        // Serialisation round trip keeps everything and still admits.
        let back: Receipt =
            serde_json::from_str(&serde_json::to_string(&r).unwrap()).expect("round trip");
        let b = kernel(&back);
        assert_eq!(b.sealed_tables, k.sealed_tables);
        assert_eq!(b.case_digest, k.case_digest);
        assert!(admits(&back, b));
        // Certifying twice gives the same case.
        assert_eq!(
            kernel(&certify(c.object, None).unwrap()).case_digest,
            k.case_digest
        );
    }
}

#[test]
fn any_change_to_the_wave_read_case_fails_admission() {
    for c in CASES {
        let r = certify(c.object, None).expect("certifies");
        let k = kernel(&r);
        let edits: Vec<(&str, Box<dyn Fn(&mut KernelRecord)>)> = vec![
            (
                "index site moved",
                Box::new(|k| {
                    let e = &mut k.sealed_tables[0].entries[0];
                    e.index_expr = format!("readfirstlane@{}", c.capture + 1)
                }),
            ),
            (
                "index kind changed to a loaded dword",
                Box::new(|k| {
                    k.sealed_tables[0].entries[0].index_expr = format!("load@{}", c.capture)
                }),
            ),
            (
                "index kind changed to a kernarg",
                Box::new(|k| k.sealed_tables[0].entries[0].index_expr = "karg32:112".into()),
            ),
            (
                "index dropped",
                Box::new(|k| k.sealed_tables[0].entries[0].index_expr.clear()),
            ),
            (
                "compare pc",
                Box::new(|k| k.sealed_tables[0].entries[0].guard_pcs[0] += 1),
            ),
            (
                "compare dropped",
                Box::new(|k| k.sealed_tables[0].entries[0].guard_pcs.clear()),
            ),
            (
                "table arg",
                Box::new(|k| k.sealed_tables[0].table_arg_offset = 88),
            ),
            (
                "bound value",
                Box::new(|k| k.sealed_tables[0].bound_value += 4),
            ),
            (
                "bound kind",
                Box::new(|k| {
                    k.sealed_tables[0].bound_kind = SEALED_BOUND_CONST.into();
                    k.sealed_tables[0].bound_value = 128;
                }),
            ),
            (
                "entry width",
                Box::new(|k| k.sealed_tables[0].entry_bytes = 4),
            ),
            (
                "entry pc",
                Box::new(|k| k.sealed_tables[0].entries[0].pc += 1),
            ),
            (
                "entry class",
                Box::new(|k| k.sealed_tables[0].entries[0].class = "vmem_load".into()),
            ),
            (
                "entry path",
                Box::new(|k| k.sealed_tables[0].entries[0].path = "global".into()),
            ),
            (
                "pointee edge",
                Box::new(|k| k.sealed_tables[0].accesses[0].entry_pcs = vec![0]),
            ),
            (
                "pointee edge dropped",
                Box::new(|k| k.sealed_tables[0].accesses[1].entry_pcs.clear()),
            ),
            (
                "pointee read pc",
                Box::new(|k| k.sealed_tables[0].accesses[0].pc += 1),
            ),
            (
                "pointee read width",
                Box::new(|k| k.sealed_tables[0].accesses[0].width = 4),
            ),
            (
                "pointee read made a store",
                Box::new(|k| k.sealed_tables[0].accesses[0].class = "vmem_store".into()),
            ),
            (
                "pointee read dropped",
                Box::new(|k| {
                    k.sealed_tables[0].accesses.pop();
                }),
            ),
            ("table dropped", Box::new(|k| k.sealed_tables.clear())),
            (
                "witness cleared",
                Box::new(|k| k.required_witnesses.clear()),
            ),
            (
                "witness swapped",
                Box::new(|k| k.required_witnesses = vec![WITNESS_INDEXED_BIND.into()]),
            ),
            (
                "witness unknown",
                Box::new(|k| k.required_witnesses = vec!["trust_me".into()]),
            ),
            ("status", Box::new(|k| k.status = STATUS_PROVEN.into())),
            ("digest", Box::new(|k| k.case_digest = "0".repeat(64))),
            ("symbol", Box::new(|k| k.symbol.push('x'))),
            ("kernarg size", Box::new(|k| k.kernarg_size += 8)),
        ];
        for (name, edit) in &edits {
            let mut m = k.clone();
            edit(&mut m);
            assert!(!admits(&r, &m), "{}: {name} must fail admission", c.arch);
        }
        // The digest binds the exact object, device ELF, arch and symbol.
        let mut other = r.clone();
        other.object_sha256 = sha256_hex(b"other object");
        assert!(!admits(&other, k), "{}: object", c.arch);
        let mut other = r.clone();
        other.device_elf_sha256 = sha256_hex(b"other elf");
        assert!(!admits(&other, k), "{}: elf", c.arch);
        let mut other = r.clone();
        other.arch = "gfx1151".into();
        assert!(!admits(&other, k), "{}: arch", c.arch);
        let other_arch = if c.arch == "gfx1100" {
            "gfx1201"
        } else {
            "gfx1100"
        };
        assert_ne!(
            k.case_digest,
            case_digest(&r.object_sha256, &r.device_elf_sha256, other_arch, k)
        );
        // One build's case is not the other build's.
        let o = certify(
            if c.arch == "gfx1100" {
                GFX1201
            } else {
                GFX1100
            },
            None,
        )
        .expect("certifies");
        assert_ne!(kernel(&o).case_digest, k.case_digest);
        assert!(!admits(&o, k));
    }
}

#[test]
fn a_recomputed_digest_of_a_fabricated_case_is_identity_not_proof() {
    // The digest is an identity check: a case whose index site is edited and
    // whose digest is recomputed passes `validate_case` structurally, but it
    // is not the case the certifier derives from the object.
    for c in CASES {
        let r = certify(c.object, None).unwrap();
        let k = kernel(&r);
        let mut m = k.clone();
        m.sealed_tables[0].entries[0].index_expr = format!("readfirstlane@{}", c.capture + 1);
        assert!(!admits(&r, &m));
        m.case_digest = case_digest(&r.object_sha256, &r.device_elf_sha256, &r.arch, &m);
        assert_ne!(m.case_digest, k.case_digest);
        let again = certify(c.object, None).unwrap();
        assert_eq!(kernel(&again).case_digest, k.case_digest);
        assert_eq!(
            kernel(&again).sealed_tables[0].entries[0].index_expr,
            format!("readfirstlane@{}", c.capture)
        );
    }
}

#[test]
fn a_wave_read_case_cannot_be_dressed_as_proven_or_unknown() {
    let r = certify(GFX1100, None).unwrap();
    let k = kernel(&r);
    for status in [STATUS_PROVEN, "unknown"] {
        let mut m = k.clone();
        m.status = status.into();
        assert!(!admits(&r, &m), "{status} carries a sealed case");
        m.sealed_tables.clear();
        m.required_witnesses.clear();
        m.case_digest.clear();
        assert!(admits(&r, &m), "{status} without case fields is ordinary");
    }
}

#[test]
fn whole16_node_is_conditional_with_a_sealed_table_witness_requirement() {
    for c in CASES {
        let classes = [ClassSpec {
            id: "route_row",
            any_of: &[SYMBOL],
            exact: true,
        }];
        let entries = [SequenceEntry {
            phase: "verify_body".into(),
            symbol: SYMBOL.into(),
            route: NodeRoute::Railgun,
            object: Some(c.object.to_vec()),
        }];
        let m = build_with(&entries, c.arch, PIN, &classes)
            .expect("manifest accepts the conditional node");
        let n = &m.nodes[0];
        assert_eq!(n.a1_status, NODE_CONDITIONAL);
        let r = certify(c.object, None).unwrap();
        assert_eq!(n.case_sha256, kernel(&r).case_digest);
        assert_eq!(n.required_witnesses, [WITNESS_SEALED_TABLE]);
        let plan = [RuntimeNode {
            symbol: SYMBOL,
            artifact_sha256: &sha256_hex(c.object),
            route: NodeRoute::Railgun,
        }];
        let e = m
            .admit(c.arch, PIN, &plan)
            .expect_err("legacy admit refuses");
        assert!(e
            .iter()
            .any(|r| r.reason.contains("conditional, witness required")));
        let w = ConditionalWitness {
            index: 0,
            case_sha256: &n.case_sha256,
            kind: WITNESS_SEALED_TABLE,
        };
        m.admit_with(c.arch, PIN, &plan, &[w])
            .expect("matching witness admits");
        // A missing, substituted or stale witness does not discharge it.
        assert!(m.admit_with(c.arch, PIN, &plan, &[]).is_err());
        let wrong_kind = ConditionalWitness {
            kind: WITNESS_INDEXED_BIND,
            ..w
        };
        assert!(m.admit_with(c.arch, PIN, &plan, &[wrong_kind]).is_err());
        let wrong_case = ConditionalWitness {
            case_sha256: "00",
            ..w
        };
        assert!(m.admit_with(c.arch, PIN, &plan, &[wrong_case]).is_err());
        // Another build's object is not this node.
        let other = if c.arch == "gfx1100" {
            GFX1201
        } else {
            GFX1100
        };
        let other_plan = [RuntimeNode {
            symbol: SYMBOL,
            artifact_sha256: &sha256_hex(other),
            route: NodeRoute::Railgun,
        }];
        assert!(m.admit_with(c.arch, PIN, &other_plan, &[w]).is_err());
    }
}
