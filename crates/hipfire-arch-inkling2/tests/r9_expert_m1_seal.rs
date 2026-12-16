// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! CPU gate of the exact-gfx1201 (R9700) experts closure (W7): the owned program binds the EXPERT-M1 one-row
//! object (`moe_grouped_qt44_a8_sym_m1_{gu,down}`, the product default object on this card, no new object) and
//! the two per-layer expert pointer tables are sealed from the loader's owners.
//!
//! The objects are the committed gfx1201 hipcc object and its radiowave sidecar (certified here, offline; the
//! object sha is the one the product JIT loads on the card, pinned by the `railgun-cert` gate), the launches are
//! the two real decode launches (Inkling-2-Mini geometry: 128 experts, gate/up `[2304, 2304]`, down
//! `[2304, 1280]`, grid `144 x 8`, 72-byte kernarg, bound `nev` at +68), and the authoring is the real
//! [`author_program`] under the exact-gfx1201 strict table ([`strict_table`]) over a fake device that holds the
//! loader's table bytes. No device is opened.
//!
//! Controls: a table entry swapped between two legal experts, a whole table swapped for the other family's
//! table, a table entry one tensor over, an owner one byte short, a table the loader does not own, and a node
//! that writes a sealed weight allocation are each refused, so each gate is shown able to fail.
//!
//! Lab only (`owned_program` is lab-gated): `cargo test -p hipfire-arch-inkling2 --features lab --test r9_expert_m1_seal`.
#![cfg(feature = "lab")]

use std::collections::BTreeMap;
use std::sync::Arc;

use hipfire_arch_inkling2::owned_program::{
    author_program, expert_table, qt44_bytes, strict_table, DeviceView, ExpectedTable, TableTarget,
    WEIGHT_TABLES,
};
use railgun::kernel::{KernelFacts, KernelRef, LaunchRecord, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, Receipt};
use rdna_compute::moe_grouped_qt44_iu4::expert_m1;
use rdna_compute::owned_subst::{OwnedArch, OwnedSubstSet, Subst, R9_HIPCC_OBJECTS};

const OBJECT: &[u8] = include_bytes!(
    "../../railgun-cert/tests/fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1201.hsaco"
);
const SIDECAR: &str = include_str!(
    "../../railgun-cert/tests/fixtures/inkling_moe_grouped_qt44_a8_sym_m1.gfx1201.radiowave.json"
);
/// The product-default object of exact gfx1201 (loaded sha = this fixture, EXPPROD).
const OBJECT_SHA256: &str = "3a8be91aba880e187121d20dba6621aa4dfb82591d4f66ddbc97ad8fd9b47898";

// Inkling-2-Mini geometry.
const N_EXPERTS: u64 = 128;
const E: u64 = 2304;
const INTER2: u64 = 2304;
const PHYS: u64 = 1280;
const GU_BYTES: u64 = 2_820_096;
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

fn expected(
    gu: &[TableTarget],
    dn: &[TableTarget],
) -> Result<BTreeMap<u64, ExpectedTable>, String> {
    let mut m = BTreeMap::new();
    for t in [
        expert_table(
            "layer 0 gate_up pointers",
            binding(GU_TABLE, 8 * N_EXPERTS),
            gu,
            INTER2,
            E,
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

fn device(expected: &BTreeMap<u64, ExpectedTable>) -> Dev {
    let mut allocs = vec![
        binding(GU_TABLE, 8 * N_EXPERTS),
        binding(DN_TABLE, 8 * N_EXPERTS),
        binding(GU_SLAB, N_EXPERTS * GU_BYTES),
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

fn facts(receipt: &Receipt, symbol: &str) -> Arc<NodeFacts> {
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
            module: expert_m1::MODULE.into(),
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

/// One expert launch exactly as `Gpu::grouped_sym_launch` binds the twin: the 72-byte grouped-sym kernarg,
/// grid `(M / 16, m_total / 16, 1)`, 128 threads.
fn launch(
    receipt: &Receipt,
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
        facts: Ok(facts(receipt, symbol)),
        allocations,
    }
}

fn records(receipt: &Receipt) -> Vec<LaunchRecord> {
    let nev = N_EXPERTS as i32;
    vec![
        launch(receipt, expert_m1::SYMBOL_GU, GU_TABLE, 2304, 0, nev),
        launch(receipt, expert_m1::SYMBOL_DOWN, DN_TABLE, 1280, 2, nev),
    ]
}

fn receipt() -> Receipt {
    certify(OBJECT, Some(SIDECAR)).expect("certifies")
}

/// The loader's owner sizes are the M1 kernels' extents: `M * (K / 256) * 136`.
#[test]
fn the_expert_owner_extents_are_the_m1_launch_extents() {
    assert_eq!(qt44_bytes(INTER2, E), Some(GU_BYTES));
    assert_eq!(qt44_bytes(E, PHYS), Some(DN_BYTES));
    // The registered tuple: M = 2304 for both entries, K = n_embd (gate/up) or the padded inter (down).
    assert!(expert_m1::bound_shape((2304, 2304, 128, 8, 1)));
    assert!(expert_m1::bound_shape((2304, 1280, 128, 8, 1)));
}

/// W7 scope: the gfx1201 R9 set names the experts seam over the product-default M1 object. The two registered
/// hipcc entries are the two certified kernels of the committed object, and the strict table of the arch is the
/// exact-gfx1201 product table.
#[test]
fn the_r9_experts_seam_registers_the_certified_m1_entries_on_the_product_table() {
    assert!(OwnedSubstSet::R9.contains(Subst::Experts));
    let r = receipt();
    assert_eq!(r.arch, "gfx1201");
    assert_eq!(r.object_sha256, OBJECT_SHA256, "the product-default object");
    for h in R9_HIPCC_OBJECTS
        .iter()
        .filter(|h| h.module == expert_m1::MODULE)
    {
        assert!(
            r.railgun.kernels.iter().any(|k| k.symbol == h.symbol),
            "{} is in the certified object",
            h.symbol
        );
    }
    let t = strict_table(OwnedArch::Gfx1201).expect("gfx1201 table");
    assert_eq!(t.arch, "gfx1201");
}

#[test]
fn the_r9_expert_pair_authors_and_seals_both_tables_under_the_gfx1201_table() {
    let r = receipt();
    assert_eq!(r.arch, "gfx1201");
    let exp = expected(&owners(GU_SLAB, GU_BYTES), &owners(DN_SLAB, DN_BYTES)).expect("tables");
    let dev = device(&exp);
    let table = strict_table(OwnedArch::Gfx1201).unwrap();
    let a = author_program(&records(&r), &table, &dev, &exp).expect("authors and seals");
    assert_eq!(a.program.nodes.len(), 2);
    assert!(a.program.nodes.iter().all(|n| n.lowering.is_pm4()));
    // Both Conditional nodes were discharged by their own table's seal.
    let mut nodes: Vec<usize> = a.discharged.iter().map(|(n, _)| *n).collect();
    nodes.sort_unstable();
    assert_eq!(nodes, [0, 1]);
    let mut bases = a.table_bases.clone();
    bases.sort_unstable();
    assert_eq!(bases, [GU_TABLE, DN_TABLE]);
    assert_eq!(a.registry.len(), 2);
}

/// A table entry swapped between two legal experts is refused (each table, entry 5 and entry 9).
#[test]
fn a_table_entry_swapped_between_two_legal_experts_is_refused() {
    let r = receipt();
    let exp = expected(&owners(GU_SLAB, GU_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let table = strict_table(OwnedArch::Gfx1201).unwrap();
    for base in [GU_TABLE, DN_TABLE] {
        let mut dev = device(&exp);
        let live = dev.tables.get_mut(&base).unwrap();
        let (a, b) = (live[40..48].to_vec(), live[72..80].to_vec());
        live[40..48].copy_from_slice(&b);
        live[72..80].copy_from_slice(&a);
        let e = author_program(&records(&r), &table, &dev, &exp)
            .err()
            .expect("swapped entries");
        assert!(e.contains(WEIGHT_TABLES) && e.contains("entry 5"), "{e}");
    }
}

/// A whole table swapped for the other family's table (the gate/up pointers live under the down table's
/// allocation and the reverse) is refused at the first entry.
#[test]
fn a_whole_table_swapped_for_the_other_family_is_refused() {
    let r = receipt();
    let exp = expected(&owners(GU_SLAB, GU_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let table = strict_table(OwnedArch::Gfx1201).unwrap();
    // A clean control first, so the refusal below is the swap and not the harness.
    author_program(&records(&r), &table, &device(&exp), &exp).expect("clean control");
    let mut dev = device(&exp);
    let (gu, dn) = (
        dev.tables.get(&GU_TABLE).unwrap().clone(),
        dev.tables.get(&DN_TABLE).unwrap().clone(),
    );
    dev.tables.insert(GU_TABLE, dn);
    dev.tables.insert(DN_TABLE, gu);
    let e = author_program(&records(&r), &table, &dev, &exp)
        .err()
        .expect("swapped tables");
    assert!(e.contains(WEIGHT_TABLES) && e.contains("entry 0"), "{e}");
}

#[test]
fn an_entry_one_tensor_over_and_a_short_owner_are_refused() {
    let r = receipt();
    let exp = expected(&owners(GU_SLAB, GU_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let table = strict_table(OwnedArch::Gfx1201).unwrap();
    // Entry 7 of the down table names expert 8's tensor.
    let mut dev = device(&exp);
    let live = dev.tables.get_mut(&DN_TABLE).unwrap();
    live[56..64].copy_from_slice(&(DN_SLAB + 8 * DN_BYTES).to_le_bytes());
    let e = author_program(&records(&r), &table, &dev, &exp)
        .err()
        .expect("one over");
    assert!(e.contains(WEIGHT_TABLES) && e.contains("entry 7"), "{e}");
    // A loader owner one byte short of the kernels' extent never becomes an expected table.
    let mut gu = owners(GU_SLAB, GU_BYTES);
    gu[3].len -= 1;
    let e = expected(&gu, &owners(DN_SLAB, DN_BYTES))
        .err()
        .expect("short owner");
    assert!(e.contains(WEIGHT_TABLES) && e.contains("owner 3"), "{e}");
    // The down owners built with the gate/up shape are refused (they are not `[2304, 2304]` tensors).
    let e = expert_table(
        "layer 0 down pointers",
        binding(DN_TABLE, 8 * N_EXPERTS),
        &owners(DN_SLAB, DN_BYTES),
        INTER2,
        E,
    )
    .err()
    .expect("wrong shape");
    assert!(e.contains(WEIGHT_TABLES), "{e}");
}

#[test]
fn a_table_the_loader_does_not_own_and_a_node_that_writes_a_weight_slab_are_refused() {
    let r = receipt();
    let exp = expected(&owners(GU_SLAB, GU_BYTES), &owners(DN_SLAB, DN_BYTES)).unwrap();
    let dev = device(&exp);
    let table = strict_table(OwnedArch::Gfx1201).unwrap();
    // A table allocation outside the loader's set.
    let mut foreign = exp.clone();
    foreign.remove(&DN_TABLE);
    let e = author_program(&records(&r), &table, &dev, &foreign)
        .err()
        .expect("foreign table");
    assert!(e.contains("not a pointer table the loader owns"), "{e}");
    // The down node's Y aliases the gate/up weight slab: a node would write a sealed pointee.
    let mut rec = records(&r);
    let y = GU_SLAB + 4096;
    rec[1].kernarg[40..48].copy_from_slice(&y.to_le_bytes());
    rec[1].allocations[5] = (40, Ok(binding(GU_SLAB, N_EXPERTS * GU_BYTES)));
    let e = author_program(&rec, &table, &dev, &exp)
        .err()
        .expect("a node writes a sealed pointee");
    println!("aliased Y refused: {e}");
}
