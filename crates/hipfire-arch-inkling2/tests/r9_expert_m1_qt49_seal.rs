// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! CPU gate of the exact-gfx1201 (R9700) experts closure for a native qt49 (MQ3G256V2) gate/up artifact: the
//! owned program binds the qt49 one-row gate/up object (`moe_grouped_qt49_a8_sym_m1_gu`) and, unchanged, the
//! qt44 down object (`moe_grouped_qt44_a8_sym_m1_down`), and the two per-layer expert pointer tables are sealed
//! from the loader's owners (qt49 gate/up owners are 104 B per 256 K, qt44 down owners 136 B).
//!
//! The objects are the committed gfx1201 hipcc objects and their radiowave sidecars (certified here, offline),
//! the launches are the two real decode launches (Inkling-2-Mini geometry: 128 experts, gate/up `[2304, 2304]`,
//! down `[2304, 1280]`, grid `144 x 8`, 72-byte kernarg, bound `nev` at +68), and the authoring is the real
//! [`author_program`] under the exact-gfx1201 strict table ([`strict_table`]) over a fake device that holds the
//! loader's table bytes.
//! No device is opened.
//!
//! Controls: a table entry swapped between two legal experts, a table entry one tensor over, owners the size of
//! the wrong wire (qt44-sized owners under the qt49 wire and the reverse), a table the loader does not own and a
//! node that writes a sealed weight allocation are each refused, so each gate is shown able to fail. A load
//! that stores some layers' gate/up as qt44 and others as qt49 authors both layers' nodes.
//!
//! Lab only (`owned_program` is lab-gated): `cargo test -p hipfire-arch-inkling2 --features lab --test r9_expert_m1_qt49_seal`.
#![cfg(feature = "lab")]

use std::collections::BTreeMap;
use std::sync::Arc;

use hipfire_arch_inkling2::owned_program::{
    author_program, expert_table, expert_table_of, qt44_bytes, qt49_bytes, strict_table,
    DeviceView, ExpectedTable, TableTarget, WEIGHT_TABLES,
};
use railgun::kernel::{KernelFacts, KernelRef, LaunchRecord, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, Receipt};
use rdna_compute::moe_grouped_qt44_iu4::expert_m1 as m1_qt44;
use rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49 as m1_qt49;
use rdna_compute::owned_subst::{OwnedArch, OwnedSubstSet, Subst, R9_HIPCC_OBJECTS};
use rdna_compute::DType;

const OBJECT_QT49: &[u8] = include_bytes!(
    "../../railgun-cert/tests/fixtures/inkling_moe_grouped_qt49_a8_sym_m1.gfx1201.hsaco"
);
const SIDECAR_QT49: &str = include_str!(
    "../../railgun-cert/tests/fixtures/inkling_moe_grouped_qt49_a8_sym_m1.gfx1201.radiowave.json"
);
const OBJECT_QT44: &[u8] = include_bytes!(
    "../../railgun-cert/tests/fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1201.hsaco"
);
const SIDECAR_QT44: &str = include_str!(
    "../../railgun-cert/tests/fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1201.radiowave.json"
);

// Inkling-2-Mini geometry.
const N_EXPERTS: u64 = 128;
const E: u64 = 2304;
const INTER2: u64 = 2304;
const PHYS: u64 = 1280;
/// A qt49 gate/up expert `[2304, 2304]`: 2304 rows x 9 groups x 104 B.
const GU49_BYTES: u64 = 2_156_544;
/// A qt44 gate/up expert (the incumbent wire of the same shape) and a qt44 down expert `[2304, 1280]`.
const GU44_BYTES: u64 = 2_820_096;
const DN_BYTES: u64 = 1_566_720;

const GU_TABLE: u64 = 0x7000_0000;
const DN_TABLE: u64 = 0x7000_1000;
const GU_SLAB: u64 = 0x1_0000_0000;
const DN_SLAB: u64 = 0x2_0000_0000;

/// `(base, bytes)` of the per-launch buffers: `[xq, y]` of the gate/up then the down node.
const XQ_Y: [(u64, u64); 4] = [
    (0x3000_0000, 1 << 20),
    (0x3100_0000, 128 * 2304 * 4),
    (0x3200_0000, 1 << 20),
    (0x3300_0000, 128 * 2304 * 4),
];
/// `(tile_ids, offsets, sorted_slot_index)`, shared by both launches (read only).
const TILES: [(u64, u64); 3] = [
    (0x7000_2000, 8 * 4),
    (0x7000_3000, 129 * 4),
    (0x7000_4000, 128 * 4),
];

fn binding(base: u64, bytes: u64) -> Binding {
    Binding { base, bytes }
}

struct Dev {
    allocs: Vec<Binding>,
    /// Content of the loader-written tables, by base.
    tables: BTreeMap<u64, Vec<u8>>,
}

impl DeviceView for Dev {
    fn probe(&self, addr: u64) -> Result<Binding, String> {
        self.allocs
            .iter()
            .copied()
            .find(|b| addr >= b.base && addr < b.base + b.bytes)
            .ok_or_else(|| format!("no allocation at {addr:#x}"))
    }
    fn read(&self, allocation: Binding, len: usize) -> Result<Vec<u8>, String> {
        let t = self
            .tables
            .get(&allocation.base)
            .ok_or_else(|| format!("{:#x} is not a table", allocation.base))?;
        t.get(..len)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| "short read".into())
    }
}

fn owners(slab: u64, each: u64) -> Vec<TableTarget> {
    (0..N_EXPERTS)
        .map(|e| TableTarget {
            start: slab + e * each,
            len: each,
        })
        .collect()
}

/// The loader's tables of a qt49 gate/up layer: qt49 gate/up owners, qt44 down owners.
fn expected(
    gu: &[TableTarget],
    dn: &[TableTarget],
) -> Result<BTreeMap<u64, ExpectedTable>, String> {
    let mut m = BTreeMap::new();
    for t in [
        expert_table_of(
            "layer 0 gate_up pointers",
            binding(GU_TABLE, 8 * N_EXPERTS),
            gu,
            INTER2,
            E,
            DType::MQ3G256V2,
        )?,
        expert_table(
            "layer 0 down pointers",
            binding(DN_TABLE, 8 * N_EXPERTS),
            dn,
            E,
            PHYS,
        )?,
    ] {
        m.insert(t.table.base, t);
    }
    Ok(m)
}

fn device(expected: &BTreeMap<u64, ExpectedTable>, gu_bytes: u64) -> Dev {
    let mut allocs = vec![
        binding(GU_TABLE, 8 * N_EXPERTS),
        binding(DN_TABLE, 8 * N_EXPERTS),
        binding(GU_SLAB, N_EXPERTS * gu_bytes),
        binding(DN_SLAB, N_EXPERTS * DN_BYTES),
    ];
    for b in XQ_Y.iter().chain(&TILES) {
        allocs.push(binding(b.0, b.1));
    }
    Dev {
        allocs,
        tables: expected
            .iter()
            .map(|(b, t)| (*b, t.bytes.clone()))
            .collect(),
    }
}

fn facts(receipt: &Receipt, module: &str, symbol: &str) -> Arc<NodeFacts> {
    let k = receipt
        .railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing"));
    let ident = receipt
        .kernels
        .iter()
        .find(|i| i.symbol == symbol)
        .expect("identity");
    Arc::new(NodeFacts {
        kref: KernelRef {
            module: module.into(),
            symbol: symbol.into(),
            artifact_sha256: receipt.object_sha256.clone(),
            kd_sha256: ident.kd_sha256.clone(),
            receipt_sha256: "ab".repeat(32),
            tier: receipt.tier.clone(),
            obligations: receipt.obligations.clone(),
        },
        facts: KernelFacts::from_record(k).expect("facts"),
    })
}

/// One expert launch exactly as the selector binds the twin: the 72-byte grouped-sym kernarg, grid
/// `(M / 16, m_total / 16, 1)`, 128 threads.
fn launch(
    receipt: &Receipt,
    module: &str,
    symbol: &str,
    table: u64,
    k: i32,
    xq_y: usize,
    nev: i32,
) -> LaunchRecord {
    let (xq, y) = (XQ_Y[xq_y], XQ_Y[xq_y + 1]);
    let ptrs = [table, TILES[0].0, TILES[1].0, TILES[2].0, xq.0, y.0];
    let allocs = [
        binding(table, 8 * N_EXPERTS),
        binding(TILES[0].0, TILES[0].1),
        binding(TILES[1].0, TILES[1].1),
        binding(TILES[2].0, TILES[2].1),
        binding(xq.0, xq.1),
        binding(y.0, y.1),
    ];
    let mut kernarg = Vec::new();
    let mut allocations = Vec::new();
    for (p, a) in ptrs.iter().zip(allocs) {
        allocations.push((kernarg.len() as u32, Ok(a)));
        kernarg.extend(p.to_le_bytes());
    }
    for v in [2304i32, k, 1, 128, 8, nev] {
        kernarg.extend(v.to_le_bytes());
    }
    assert_eq!(kernarg.len(), 72);
    LaunchRecord {
        symbol: symbol.into(),
        grid: [144, 8, 1],
        block: [128, 1, 1],
        dynamic_lds: 0,
        kernarg,
        declared: Vec::new(),
        facts: Ok(facts(receipt, module, symbol)),
        allocations,
    }
}

/// The qt49 gate/up node (qt49 receipt) and the qt44 down node (qt44 receipt) of one layer visit.
fn records(r49: &Receipt, r44: &Receipt) -> Vec<LaunchRecord> {
    let nev = N_EXPERTS as i32;
    vec![
        launch(
            r49,
            m1_qt49::MODULE,
            m1_qt49::SYMBOL_GU,
            GU_TABLE,
            2304,
            0,
            nev,
        ),
        launch(
            r44,
            m1_qt44::MODULE,
            m1_qt44::SYMBOL_DOWN,
            DN_TABLE,
            1280,
            2,
            nev,
        ),
    ]
}

fn receipts() -> (Receipt, Receipt) {
    (
        certify(OBJECT_QT49, Some(SIDECAR_QT49)).expect("qt49 certifies"),
        certify(OBJECT_QT44, Some(SIDECAR_QT44)).expect("qt44 certifies"),
    )
}

/// The loader's owner sizes are the M1 kernels' extents: `M * (K / 256) * 104` for the qt49 gate/up,
/// `M * (K / 256) * 136` for the qt44 down.
#[test]
fn the_qt49_expert_owner_extents_are_the_m1_launch_extents() {
    assert_eq!(qt49_bytes(INTER2, E), Some(GU49_BYTES));
    assert_eq!(qt44_bytes(INTER2, E), Some(GU44_BYTES));
    assert_eq!(qt44_bytes(E, PHYS), Some(DN_BYTES));
    // The registered tuple: gate/up only for the qt49 twin (down stays qt44).
    assert!(m1_qt49::bound_shape((2304, 2304, 128, 8, 1)));
    assert!(!m1_qt49::bound_shape((2304, 1280, 128, 8, 1)));
    assert!(m1_qt44::bound_shape((2304, 1280, 128, 8, 1)));
}

/// The gfx1201 R9 set registers the qt49 gate/up entry beside the qt44 pair: it is the one qt49 hipcc object,
/// its symbol is in the certified qt49 object, and the strict table of the arch is the exact-gfx1201 table.
#[test]
fn the_r9_experts_seam_registers_the_certified_qt49_gate_up_entry() {
    assert!(OwnedSubstSet::R9.contains(Subst::Experts));
    let (r49, _) = receipts();
    assert_eq!(r49.arch, "gfx1201");
    let h: Vec<_> = R9_HIPCC_OBJECTS
        .iter()
        .filter(|h| h.module == m1_qt49::MODULE)
        .collect();
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].symbol, m1_qt49::SYMBOL_GU);
    assert!(
        r49.railgun.kernels.iter().any(|k| k.symbol == h[0].symbol),
        "{} is in the certified qt49 object",
        h[0].symbol
    );
    assert_eq!(
        strict_table(OwnedArch::Gfx1201).expect("table").arch,
        "gfx1201"
    );
}

#[test]
fn the_qt49_gate_up_and_qt44_down_pair_authors_and_seals_both_tables_under_the_strict_table() {
    let (r49, r44) = receipts();
    assert_eq!(
        (r49.arch.as_str(), r44.arch.as_str()),
        ("gfx1201", "gfx1201")
    );
    let exp = expected(&owners(GU_SLAB, GU49_BYTES), &owners(DN_SLAB, DN_BYTES)).expect("tables");
    let dev = device(&exp, GU49_BYTES);
    let table = strict_table(OwnedArch::Gfx1201).expect("gfx1201 table");
    let a = author_program(&records(&r49, &r44), &table, &dev, &exp).expect("authors and seals");
    assert_eq!(a.program.nodes.len(), 2);
    assert!(a.program.nodes.iter().all(|n| n.lowering.is_pm4()));
    assert_eq!(a.program.nodes[0].symbol, "moe_grouped_qt49_a8_sym_m1_gu");
    assert_eq!(a.program.nodes[1].symbol, "moe_grouped_qt44_a8_sym_m1_down");
    // Both Conditional nodes were discharged by their own table's seal.
    let mut nodes: Vec<usize> = a.discharged.iter().map(|(n, _)| *n).collect();
    nodes.sort_unstable();
    assert_eq!(nodes, [0, 1]);
    let mut bases = a.table_bases.clone();
    bases.sort_unstable();
    assert_eq!(bases, [GU_TABLE, DN_TABLE]);
    assert_eq!(a.registry.len(), 2);
}

#[test]
fn a_table_entry_swapped_between_two_legal_experts_is_refused() {
    let (r49, r44) = receipts();
    let exp = expected(&owners(GU_SLAB, GU49_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let table = strict_table(OwnedArch::Gfx1201).expect("gfx1201 table");
    for base in [GU_TABLE, DN_TABLE] {
        let mut dev = device(&exp, GU49_BYTES);
        let live = dev.tables.get_mut(&base).unwrap();
        let (a, b) = (live[40..48].to_vec(), live[72..80].to_vec());
        live[40..48].copy_from_slice(&b);
        live[72..80].copy_from_slice(&a);
        let e = author_program(&records(&r49, &r44), &table, &dev, &exp)
            .err()
            .expect("swapped entries");
        assert!(e.contains(WEIGHT_TABLES) && e.contains("entry 5"), "{e}");
    }
}

#[test]
fn an_entry_one_tensor_over_and_owners_of_the_wrong_wire_are_refused() {
    let (r49, r44) = receipts();
    let exp = expected(&owners(GU_SLAB, GU49_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let table = strict_table(OwnedArch::Gfx1201).expect("gfx1201 table");
    // Entry 7 of the gate/up table names expert 8's tensor.
    let mut dev = device(&exp, GU49_BYTES);
    let live = dev.tables.get_mut(&GU_TABLE).unwrap();
    live[56..64].copy_from_slice(&(GU_SLAB + 8 * GU49_BYTES).to_le_bytes());
    let e = author_program(&records(&r49, &r44), &table, &dev, &exp)
        .err()
        .expect("one over");
    assert!(e.contains(WEIGHT_TABLES) && e.contains("entry 7"), "{e}");
    // A loader owner one byte short of the kernels' extent never becomes an expected table.
    let mut gu = owners(GU_SLAB, GU49_BYTES);
    gu[3].len -= 1;
    let e = expected(&gu, &owners(DN_SLAB, DN_BYTES))
        .err()
        .expect("short owner");
    assert!(e.contains(WEIGHT_TABLES) && e.contains("owner 3"), "{e}");
    // qt44-sized (136 B per group) gate/up owners are not a qt49 table, and qt49-sized owners are not a qt44 one.
    let e = expected(&owners(GU_SLAB, GU44_BYTES), &owners(DN_SLAB, DN_BYTES))
        .err()
        .expect("qt44 owners under the qt49 wire");
    assert!(
        e.contains(WEIGHT_TABLES) && e.contains("a qt49 [2304, 2304] tensor is 2156544"),
        "{e}"
    );
    let e = expert_table(
        "layer 0 gate_up pointers",
        binding(GU_TABLE, 8 * N_EXPERTS),
        &owners(GU_SLAB, GU49_BYTES),
        INTER2,
        E,
    )
    .err()
    .expect("qt49 owners under the qt44 wire");
    assert!(
        e.contains(WEIGHT_TABLES) && e.contains("a qt44 [2304, 2304] tensor is 2820096"),
        "{e}"
    );
    // No other wire has an expert table.
    assert!(expert_table_of(
        "gu",
        binding(GU_TABLE, 8 * N_EXPERTS),
        &owners(GU_SLAB, GU49_BYTES),
        INTER2,
        E,
        DType::MQ6G256V2
    )
    .is_err());
}

#[test]
fn a_table_the_loader_does_not_own_and_a_node_that_writes_a_weight_slab_are_refused() {
    let (r49, r44) = receipts();
    let exp = expected(&owners(GU_SLAB, GU49_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let dev = device(&exp, GU49_BYTES);
    let table = strict_table(OwnedArch::Gfx1201).expect("gfx1201 table");
    // A table allocation outside the loader's set.
    let mut foreign = exp.clone();
    foreign.remove(&GU_TABLE);
    let e = author_program(&records(&r49, &r44), &table, &dev, &foreign)
        .err()
        .expect("foreign table");
    assert!(e.contains("not a pointer table the loader owns"), "{e}");
    // The gate/up node's Y aliases the qt49 weight slab: a node would write a sealed pointee.
    let mut rec = records(&r49, &r44);
    let y = GU_SLAB + 4096;
    rec[0].kernarg[40..48].copy_from_slice(&y.to_le_bytes());
    rec[0].allocations[5] = (40, Ok(binding(GU_SLAB, N_EXPERTS * GU49_BYTES)));
    let e = author_program(&rec, &table, &dev, &exp)
        .err()
        .expect("a node writes a sealed pointee");
    println!("aliased Y refused: {e}");
}

/// A load whose artifact stores layer 0's gate/up as qt49 and layer 1's as qt44 (a unit subset): both layers'
/// gate/up nodes and downs author and seal under the same strict table, each table against its own wire.
#[test]
fn a_mixed_wire_load_authors_the_qt49_and_the_qt44_gate_up_layers_together() {
    let (r49, r44) = receipts();
    const GU1_TABLE: u64 = 0x7001_0000;
    const DN1_TABLE: u64 = 0x7001_1000;
    const GU1_SLAB: u64 = 0x3_0000_0000;
    const DN1_SLAB: u64 = 0x4_0000_0000;
    // Layer 0: qt49 gate/up + qt44 down. Layer 1: qt44 gate/up + qt44 down.
    let mut exp = expected(&owners(GU_SLAB, GU49_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    for t in [
        expert_table(
            "layer 1 gate_up pointers",
            binding(GU1_TABLE, 8 * N_EXPERTS),
            &owners(GU1_SLAB, GU44_BYTES),
            INTER2,
            E,
        )
        .unwrap(),
        expert_table(
            "layer 1 down pointers",
            binding(DN1_TABLE, 8 * N_EXPERTS),
            &owners(DN1_SLAB, DN_BYTES),
            E,
            PHYS,
        )
        .unwrap(),
    ] {
        exp.insert(t.table.base, t);
    }
    let mut dev = device(&exp, GU49_BYTES);
    for b in [
        binding(GU1_TABLE, 8 * N_EXPERTS),
        binding(DN1_TABLE, 8 * N_EXPERTS),
        binding(GU1_SLAB, N_EXPERTS * GU44_BYTES),
        binding(DN1_SLAB, N_EXPERTS * DN_BYTES),
    ] {
        dev.allocs.push(b);
    }
    let nev = N_EXPERTS as i32;
    let mut rec = records(&r49, &r44);
    rec.push(launch(
        &r44,
        m1_qt44::MODULE,
        m1_qt44::SYMBOL_GU,
        GU1_TABLE,
        2304,
        0,
        nev,
    ));
    rec.push(launch(
        &r44,
        m1_qt44::MODULE,
        m1_qt44::SYMBOL_DOWN,
        DN1_TABLE,
        1280,
        2,
        nev,
    ));
    let table = strict_table(OwnedArch::Gfx1201).expect("gfx1201 table");
    let a = author_program(&rec, &table, &dev, &exp).expect("authors and seals");
    let syms: Vec<&str> = a.program.nodes.iter().map(|n| n.symbol.as_str()).collect();
    assert_eq!(
        syms,
        [
            "moe_grouped_qt49_a8_sym_m1_gu",
            "moe_grouped_qt44_a8_sym_m1_down",
            "moe_grouped_qt44_a8_sym_m1_gu",
            "moe_grouped_qt44_a8_sym_m1_down",
        ]
    );
    assert!(a.program.nodes.iter().all(|n| n.lowering.is_pm4()));
    assert_eq!(a.registry.len(), 4);
    let mut nodes: Vec<usize> = a.discharged.iter().map(|(n, _)| *n).collect();
    nodes.sort_unstable();
    assert_eq!(nodes, [0, 1, 2, 3]);
}
