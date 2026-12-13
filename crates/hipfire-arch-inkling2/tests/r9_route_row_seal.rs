// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! CPU gate of the exact-gfx1201 (R9700) route row (R9 W8): the owned program launches the route row 48 times
//! per token (one per MoE layer) as either the split pair (`inkling2_fz_route_topk_own_gfx11` Proven +
//! `inkling2_fz_route_prod_own_gfx11` Conditional) or, behind the lab switch, the guarded one-launch row
//! (`inkling2_fz_route_row_f32_own_gfx11`, Conditional), and every Conditional reads the layer's AWQ scale
//! pointer table (`awq_ptrs`, entry `e` = `matrix.start + e * row_bytes`). The tables are sealed from the
//! loader's matrix rows (`owned_program::awq_table`), never from a device read.
//!
//! The objects are the committed gfx1201 route-row fixtures (the split pair as built by the r9cov seat, the
//! fused row as the runtime loads it), certified here offline. The launches are the real decode launches
//! (Inkling-2-Mini geometry: 128 experts, `K = 2304`, `top_k = 8`, `block_m = 16`, the kernarg images the
//! launchers `inkling2_fz_route_row_owned` and `inkling2_fz_route_row_owned_fused` write) for 48 layers over
//! 48 distinct standalone tables and matrices, and the authoring is the real [`author_program`] under the
//! strict exact-gfx1201 product table over a fake device that holds the loader's table bytes. No device is
//! opened.
//!
//! Controls: a table entry swapped between two legal rows, an entry one row over, a table the loader does not
//! own, a launch that reads more entries than its table holds, and a node that writes a sealed AWQ matrix are
//! each refused (for both closures), so each gate is shown able to fail.
//!
//! Lab only (`owned_program` is lab-gated):
//! `cargo test -p hipfire-arch-inkling2 --features lab --test r9_route_row_seal`.
#![cfg(feature = "lab")]

use std::collections::BTreeMap;
use std::sync::Arc;

use hipfire_arch_inkling2::owned_program::{
    author_program, awq_table, DeviceView, ExpectedTable, TableTarget, WEIGHT_TABLES,
};
use railgun::kernel::{KernelFacts, KernelRef, LaunchRecord, NodeFacts};
use railgun::plan::CacheTable;
use railgun::Binding;
use railgun_cert::{certify, Receipt};

const SPLIT: &[u8] =
    include_bytes!("../../railgun-cert/tests/fixtures/inkling2_route_row_split.gfx1201.hsaco");
const FUSED: &[u8] = include_bytes!(
    "../../railgun-cert/tests/fixtures/inkling2_route_row_fused_loaded.gfx1201.hsaco"
);
const FUSED_SIDECAR: &str = include_str!(
    "../../railgun-cert/tests/fixtures/inkling2_route_row_fused_loaded.gfx1201.radiowave.json"
);

const TOPK: &str = "inkling2_fz_route_topk_own_gfx11";
const PROD: &str = "inkling2_fz_route_prod_own_gfx11";
const FUSED_SYMBOL: &str = "inkling2_fz_route_row_f32_own_gfx11";

// Inkling-2-Mini geometry.
const LAYERS: u64 = 48;
const N_EXPERTS: u64 = 128;
const K: u64 = 2304;
const TOP_K: u64 = 8;
const BLOCK_M: u64 = 16;
const M_TOTAL_MAX: u64 = TOP_K * BLOCK_M;
/// One AWQ row: `K` F32 scales.
const ROW_BYTES: u64 = 4 * K;
const MATRIX_BYTES: u64 = N_EXPERTS * ROW_BYTES;

/// Standalone pointer table of layer `l` (`n_experts` 8-byte entries).
fn table_base(l: u64) -> u64 {
    0x7000_0000 + l * 0x1000
}
/// AWQ matrix `[n_experts, K]` F32 of layer `l`.
fn matrix_base(l: u64) -> u64 {
    0x1_0000_0000 + l * 0x20_0000
}

/// The arena scratch every layer's route launch shares (`(base, bytes)`): logits, bias, topk idx, topk w, counts,
/// offsets, sorted, tiles, inverse, x, mq signs 1, 2, the A8 sidecar.
const SCRATCH: [(u64, u64); 13] = [
    (0x3000_0000, N_EXPERTS * 4),
    (0x3001_0000, N_EXPERTS * 4),
    (0x3002_0000, TOP_K * 4),
    (0x3003_0000, TOP_K * 4),
    (0x3004_0000, N_EXPERTS * 4),
    (0x3005_0000, (N_EXPERTS + 1) * 4),
    (0x3006_0000, M_TOTAL_MAX * 4),
    (0x3007_0000, (M_TOTAL_MAX / BLOCK_M) * 4),
    (0x3008_0000, TOP_K * 4),
    (0x3009_0000, K * 4),
    (0x300a_0000, 256 * 4),
    (0x300b_0000, 256 * 4),
    (0x300c_0000, 1 << 20),
];
const LOGITS: u64 = SCRATCH[0].0;
const BIAS: u64 = SCRATCH[1].0;
const TOPK_IDX: u64 = SCRATCH[2].0;
const TOPK_W: u64 = SCRATCH[3].0;
const COUNTS: u64 = SCRATCH[4].0;
const OFFSETS: u64 = SCRATCH[5].0;
const SORTED: u64 = SCRATCH[6].0;
const TILES: u64 = SCRATCH[7].0;
const INVERSE: u64 = SCRATCH[8].0;
const X: u64 = SCRATCH[9].0;
const SIGNS1: u64 = SCRATCH[10].0;
const SIGNS2: u64 = SCRATCH[11].0;
const SIDECAR: u64 = SCRATCH[12].0;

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

fn matrix(l: u64) -> TableTarget {
    TableTarget {
        start: matrix_base(l),
        len: MATRIX_BYTES,
    }
}

/// The loader's 48 expected AWQ pointer tables, by table base.
fn expected() -> BTreeMap<u64, ExpectedTable> {
    (0..LAYERS)
        .map(|l| {
            let t = awq_table(
                &format!("layer {l} gate_up AWQ pointers"),
                binding(table_base(l), 8 * N_EXPERTS),
                matrix(l),
                N_EXPERTS,
                ROW_BYTES,
            )
            .expect("tiles");
            (t.table.base, t)
        })
        .collect()
}

fn device(expected: &BTreeMap<u64, ExpectedTable>) -> Dev {
    let mut allocs = Vec::new();
    for l in 0..LAYERS {
        allocs.push(binding(table_base(l), 8 * N_EXPERTS));
        allocs.push(binding(matrix_base(l), MATRIX_BYTES));
    }
    for (b, n) in SCRATCH {
        allocs.push(binding(b, n));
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

/// A launch record whose pointer arguments are probed against the device the way `launch_records` probes them.
fn record(
    dev: &Dev,
    f: Arc<NodeFacts>,
    grid: [u32; 3],
    block: [u32; 3],
    kernarg: Vec<u8>,
) -> LaunchRecord {
    let mut allocations = Vec::new();
    for off in f.facts.pointer_offsets() {
        let at = off as usize;
        let v = u64::from_le_bytes(kernarg[at..at + 8].try_into().unwrap());
        if v != 0 {
            allocations.push((off, dev.probe(v)));
        }
    }
    LaunchRecord {
        symbol: f.kref.symbol.clone(),
        grid,
        block,
        dynamic_lds: 0,
        kernarg,
        declared: Vec::new(),
        facts: Ok(f),
        allocations,
    }
}

fn ptrs(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|p| p.to_le_bytes()).collect()
}

fn pad16(mut b: Vec<u8>) -> Vec<u8> {
    b.resize(b.len().next_multiple_of(16), 0);
    b
}

/// The topk launch of `Gpu::inkling2_fz_route_row_owned` (9 pointers, `ne, tk, eps, scale, m_total_max,
/// block_m`, padded to 96 bytes), grid one block of 1024.
fn topk_kernarg() -> Vec<u8> {
    let mut b = ptrs(&[
        LOGITS, BIAS, TOPK_IDX, TOPK_W, COUNTS, OFFSETS, SORTED, TILES, INVERSE,
    ]);
    b.extend((N_EXPERTS as i32).to_le_bytes());
    b.extend((TOP_K as i32).to_le_bytes());
    b.extend(1e-6f32.to_le_bytes());
    b.extend(2.5f32.to_le_bytes());
    b.extend((M_TOTAL_MAX as i32).to_le_bytes());
    b.extend((BLOCK_M as i32).to_le_bytes());
    let b = pad16(b);
    assert_eq!(b.len(), 96);
    b
}

/// The prod launch (6 pointers, `ne, tk, k`, padded to 64 bytes): table `awq` at +16, bound `ne` at +48.
fn prod_kernarg(awq: u64, ne: i32) -> Vec<u8> {
    let mut b = ptrs(&[TOPK_IDX, X, awq, SIGNS1, SIGNS2, SIDECAR]);
    b.extend(ne.to_le_bytes());
    b.extend((TOP_K as i32).to_le_bytes());
    b.extend((K as i32).to_le_bytes());
    let b = pad16(b);
    assert_eq!(b.len(), 64);
    b
}

/// The fused launch (14 pointers, `ne, tk, eps, scale, k, m_total_max, block_m`, padded to 144 bytes): table
/// `awq` at +80, bound `ne` at +112.
fn fused_kernarg(awq: u64, ne: i32) -> Vec<u8> {
    let mut b = ptrs(&[
        LOGITS, BIAS, TOPK_IDX, TOPK_W, COUNTS, OFFSETS, SORTED, TILES, INVERSE, X, awq, SIGNS1,
        SIGNS2, SIDECAR,
    ]);
    b.extend(ne.to_le_bytes());
    b.extend((TOP_K as i32).to_le_bytes());
    b.extend(1e-6f32.to_le_bytes());
    b.extend(2.5f32.to_le_bytes());
    b.extend((K as i32).to_le_bytes());
    b.extend((M_TOTAL_MAX as i32).to_le_bytes());
    b.extend((BLOCK_M as i32).to_le_bytes());
    let b = pad16(b);
    assert_eq!(b.len(), 144);
    b
}

fn split_receipt() -> Receipt {
    certify(SPLIT, None).expect("certifies")
}

fn fused_receipt() -> Receipt {
    certify(FUSED, Some(FUSED_SIDECAR)).expect("certifies")
}

/// The 96 launches of the split closure: per layer, topk then prod.
fn split_records(dev: &Dev, r: &Receipt) -> Vec<LaunchRecord> {
    let module = "inkling2_fuse_row_route_own_gfx11";
    let tasks = (TOP_K * (K / 256)) as u32;
    let mut out = Vec::new();
    for l in 0..LAYERS {
        out.push(record(
            dev,
            facts(r, module, TOPK),
            [1, 1, 1],
            [1024, 1, 1],
            topk_kernarg(),
        ));
        out.push(record(
            dev,
            facts(r, module, PROD),
            [tasks, 1, 1],
            [32, 1, 1],
            prod_kernarg(table_base(l), N_EXPERTS as i32),
        ));
    }
    out
}

/// The 48 launches of the fused closure: `ceil(top_k * (k / 256) / 32)` blocks of 1024.
fn fused_records(dev: &Dev, r: &Receipt) -> Vec<LaunchRecord> {
    let blocks = (TOP_K * (K / 256)).div_ceil(32) as u32;
    (0..LAYERS)
        .map(|l| {
            record(
                dev,
                facts(r, "inkling2_fuse_row_route_fused_own", FUSED_SYMBOL),
                [blocks, 1, 1],
                [1024, 1, 1],
                fused_kernarg(table_base(l), N_EXPERTS as i32),
            )
        })
        .collect()
}

/// Both closures: `(name, records of a device, nodes per layer, index of the sealed node within a layer)`.
type Closure = (&'static str, fn(&Dev) -> Vec<LaunchRecord>, usize, usize);

fn closures() -> [Closure; 2] {
    [
        ("split", |d| split_records(d, &split_receipt()), 2, 1),
        ("fused", |d| fused_records(d, &fused_receipt()), 1, 0),
    ]
}

fn table() -> CacheTable {
    CacheTable::for_arch("gfx1201").expect("the exact gfx1201 product table")
}

#[test]
fn the_route_geometry_is_the_launchers() {
    // The 8-byte AWQ rows tile the matrix exactly; the launchers' grids cover every (slot, group) task.
    assert_eq!(N_EXPERTS * ROW_BYTES, MATRIX_BYTES);
    let blocks = (TOP_K * (K / 256)).div_ceil(32);
    assert_eq!(
        blocks as u32,
        rdna_compute::inkling2_fuse_row::fz_route_row_fused_blocks(TOP_K as usize, K as usize)
    );
    let exp = expected();
    assert_eq!(exp.len() as u64, LAYERS);
    for t in exp.values() {
        assert_eq!(t.targets.len() as u64, N_EXPERTS);
        assert_eq!(t.bytes.len() as u64, 8 * N_EXPERTS);
    }
}

#[test]
fn both_route_closures_author_and_seal_the_48_awq_tables_under_the_gfx1201_table() {
    let exp = expected();
    let dev = device(&exp);
    for (name, records, per_layer, sealed_at) in closures() {
        let recs = records(&dev);
        assert_eq!(recs.len() as u64, LAYERS * per_layer as u64, "{name}");
        let a =
            author_program(&recs, &table(), &dev, &exp).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(a.program.arch, "gfx1201", "{name}");
        assert!(
            a.program.nodes.iter().all(|n| n.lowering.is_pm4()),
            "{name}"
        );
        // Exactly the 48 producer nodes were discharged, each by its own layer's table seal.
        let mut nodes: Vec<usize> = a.discharged.iter().map(|(n, _)| *n).collect();
        nodes.sort_unstable();
        let want: Vec<usize> = (0..LAYERS as usize)
            .map(|l| l * per_layer + sealed_at)
            .collect();
        assert_eq!(nodes, want, "{name}");
        let mut bases = a.table_bases.clone();
        bases.sort_unstable();
        let want_bases: Vec<u64> = (0..LAYERS).map(table_base).collect();
        assert_eq!(bases, want_bases, "{name}");
        assert_eq!(a.registry.len() as u64, LAYERS, "{name}");
    }
}

#[test]
fn a_table_entry_swapped_between_two_legal_rows_is_refused_in_any_layer() {
    let exp = expected();
    for (name, records, _, _) in closures() {
        for layer in [0u64, 17, 47] {
            let mut dev = device(&exp);
            let live = dev.tables.get_mut(&table_base(layer)).unwrap();
            let (a, b) = (live[40..48].to_vec(), live[72..80].to_vec());
            live[40..48].copy_from_slice(&b);
            live[72..80].copy_from_slice(&a);
            let recs = records(&dev);
            let e = author_program(&recs, &table(), &dev, &exp)
                .err()
                .unwrap_or_else(|| panic!("{name} layer {layer}: swapped rows were sealed"));
            assert!(
                e.contains(WEIGHT_TABLES)
                    && e.contains("entry 5")
                    && e.contains(&format!("layer {layer} gate_up AWQ pointers")),
                "{name} layer {layer}: {e}"
            );
        }
    }
}

#[test]
fn an_entry_one_row_over_and_a_foreign_matrix_are_refused() {
    let exp = expected();
    for (name, records, _, _) in closures() {
        // Entry 7 names row 8's scales.
        let mut dev = device(&exp);
        let live = dev.tables.get_mut(&table_base(9)).unwrap();
        live[56..64].copy_from_slice(&(matrix_base(9) + 8 * ROW_BYTES).to_le_bytes());
        let recs = records(&dev);
        let e = author_program(&recs, &table(), &dev, &exp)
            .err()
            .unwrap_or_else(|| panic!("{name}: one row over was sealed"));
        assert!(
            e.contains(WEIGHT_TABLES) && e.contains("entry 7"),
            "{name}: {e}"
        );
        // Entry 3 names another layer's matrix.
        let mut dev = device(&exp);
        let live = dev.tables.get_mut(&table_base(9)).unwrap();
        live[24..32].copy_from_slice(&(matrix_base(10) + 3 * ROW_BYTES).to_le_bytes());
        let recs = records(&dev);
        let e = author_program(&recs, &table(), &dev, &exp)
            .err()
            .unwrap_or_else(|| panic!("{name}: a foreign matrix row was sealed"));
        assert!(
            e.contains(WEIGHT_TABLES) && e.contains("entry 3"),
            "{name}: {e}"
        );
    }
}

#[test]
fn a_loader_matrix_that_does_not_tile_never_becomes_an_expected_table() {
    // One row short: 127 rows of the launcher's row size do not tile a 128-row matrix.
    let e = awq_table(
        "layer 0 gate_up AWQ pointers",
        binding(table_base(0), 8 * N_EXPERTS),
        matrix(0),
        N_EXPERTS - 1,
        ROW_BYTES,
    )
    .err()
    .expect("does not tile");
    assert!(e.contains(WEIGHT_TABLES), "{e}");
    // A row size of the down matrix (4 * phys) cannot stand in for the gate/up rows.
    let e = awq_table(
        "layer 0 gate_up AWQ pointers",
        binding(table_base(0), 8 * N_EXPERTS),
        matrix(0),
        N_EXPERTS,
        4 * 1280,
    )
    .err()
    .expect("wrong row size");
    assert!(e.contains(WEIGHT_TABLES), "{e}");
    // A table that does not hold one entry per row.
    let e = awq_table(
        "layer 0 gate_up AWQ pointers",
        binding(table_base(0), 8 * (N_EXPERTS - 1)),
        matrix(0),
        N_EXPERTS,
        ROW_BYTES,
    )
    .err()
    .expect("short table");
    assert!(e.contains("entries"), "{e}");
}

#[test]
fn a_table_the_loader_does_not_own_is_refused() {
    let exp = expected();
    let dev = device(&exp);
    for (name, records, _, _) in closures() {
        let mut foreign = exp.clone();
        foreign.remove(&table_base(31));
        let recs = records(&dev);
        let e = author_program(&recs, &table(), &dev, &foreign)
            .err()
            .unwrap_or_else(|| panic!("{name}: a foreign table was sealed"));
        assert!(
            e.contains("not a pointer table the loader owns"),
            "{name}: {e}"
        );
    }
}

#[test]
fn a_launch_that_reads_past_its_table_is_refused() {
    let exp = expected();
    let dev = device(&exp);
    // The bound is the kernarg `n_experts`: 129 entries of a 128-entry table.
    let mut split = split_records(&dev, &split_receipt());
    split[1].kernarg[48..52].copy_from_slice(&(N_EXPERTS as i32 + 1).to_le_bytes());
    let mut fused = fused_records(&dev, &fused_receipt());
    fused[0].kernarg[112..116].copy_from_slice(&(N_EXPERTS as i32 + 1).to_le_bytes());
    for (name, recs) in [("split", split), ("fused", fused)] {
        let e = author_program(&recs, &table(), &dev, &exp)
            .err()
            .unwrap_or_else(|| panic!("{name}: a 129-entry read was sealed"));
        assert!(
            e.contains(WEIGHT_TABLES) && e.contains("129 entries"),
            "{name}: {e}"
        );
    }
}

#[test]
fn a_node_that_writes_a_sealed_awq_matrix_is_refused() {
    let exp = expected();
    let dev = device(&exp);
    let alias = matrix_base(0) + 4096;
    let sealed = binding(matrix_base(0), MATRIX_BYTES);
    // The producer's A8 sidecar (a written pointer: split prod +40, fused +104) aliases layer 0's AWQ matrix.
    let mut split = split_records(&dev, &split_receipt());
    split[1].kernarg[40..48].copy_from_slice(&alias.to_le_bytes());
    for a in split[1].allocations.iter_mut().filter(|a| a.0 == 40) {
        a.1 = Ok(sealed);
    }
    let mut fused = fused_records(&dev, &fused_receipt());
    fused[0].kernarg[104..112].copy_from_slice(&alias.to_le_bytes());
    for a in fused[0].allocations.iter_mut().filter(|a| a.0 == 104) {
        a.1 = Ok(sealed);
    }
    for (name, recs) in [("split", split), ("fused", fused)] {
        let e = author_program(&recs, &table(), &dev, &exp)
            .err()
            .unwrap_or_else(|| panic!("{name}: a node wrote a sealed matrix"));
        println!("{name}: aliased sidecar refused: {e}");
    }
}
