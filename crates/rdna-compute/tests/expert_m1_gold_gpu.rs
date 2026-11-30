// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! EXPERT-M1 S2: the S1 adversarial goldens (`tests/fixtures/expert_m1_goldens_v1.bin`) run through the
//! one-row twin `moe_grouped_qt44_a8_sym_m1.hip` on silicon, compared bit for bit (every F32 bit of the
//! 128-row grouped Y: the live row, the 15 pad rows of the tile, untouched poison everywhere else), plus
//! the design gate-3 planted-defect controls (each planted entry must disagree with the oracle somewhere).
//! Lab-only, eager, correctness class:
//!
//!   cargo test -p rdna-compute --features lab --release --test expert_m1_gold_gpu -- --ignored --nocapture
#![cfg(feature = "lab")]

#[path = "expert_m1_oracle/mod.rs"]
mod expert_m1_oracle;
use expert_m1_oracle::*;
use rdna_compute::moe_grouped_qt44_iu4::lab_m1;
use rdna_compute::Gpu;

const TILE: usize = 5; // the golden's expert tile; the other seven tiles are sentinels
const SLOT: i32 = 3; // the live slot (X record index of the golden's X)
const X_SRC_ROWS: usize = 8;
const M_TOTAL: usize = 128;

struct Run {
    y: Vec<u32>,
    m: usize,
}

fn run_one(gpu: &mut Gpu, g: &Golden, plant: u8) -> Run {
    let k = g.k;
    let ne = k / 128;
    let m = g.rows.div_ceil(16) * 16;
    // W: the golden's rows, padded to a multiple of 16 rows by repeating row 0
    let mut w = g.w.clone();
    for _ in g.rows..m {
        w.extend_from_slice(g.w_row(0));
    }
    let dw = gpu.hip.malloc(w.len()).unwrap();
    gpu.hip.memcpy_htod(&dw, &w).unwrap();
    // pointer table: 128 experts, all pointing at the golden W except the used one (same buffer)
    let e_used = 7i32;
    let mut table = vec![0u8; 128 * 8];
    for e in 0..128 {
        table[e * 8..e * 8 + 8].copy_from_slice(&(dw.as_ptr() as u64).to_le_bytes());
    }
    let dt = gpu.hip.malloc(table.len()).unwrap();
    gpu.hip.memcpy_htod(&dt, &table).unwrap();
    // tile ids: tile TILE -> expert (or a sentinel for the sentinel golden), the rest sentinels
    let mut tiles = vec![-1i32; M_TOTAL / 16];
    tiles[TILE] = if g.kind == Kind::Sentinel {
        200
    } else {
        e_used
    };
    let dtiles = gpu.hip.malloc(tiles.len() * 4).unwrap();
    gpu.hip
        .memcpy_htod(
            &dtiles,
            &tiles
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    // offsets [E + 1]
    let mut offs = vec![0i32; 129];
    offs[e_used as usize] = (16 * TILE) as i32;
    let doffs = gpu.hip.malloc(offs.len() * 4).unwrap();
    gpu.hip
        .memcpy_htod(
            &doffs,
            &offs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    // sorted slots: live slot at 16 * TILE (all-pad: -1), pads -1
    let mut sorted = vec![-1i32; M_TOTAL];
    if g.kind != Kind::AllPad {
        sorted[16 * TILE] = SLOT;
    }
    let dsorted = gpu.hip.malloc(sorted.len() * 4).unwrap();
    gpu.hip
        .memcpy_htod(
            &dsorted,
            &sorted
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    // Xq [K/128][8 slots] x 136 B: the golden's X in slot SLOT, deterministic garbage in every other slot
    let mut rng = Rng(0xA5A5_1234 ^ k as u64);
    let mut xq = vec![0u8; ne * X_SRC_ROWS * BLOCK];
    for b in xq.iter_mut() {
        *b = rng.u32() as u8;
    }
    for h in 0..ne {
        let dst = (h * X_SRC_ROWS + SLOT as usize) * BLOCK;
        xq[dst..dst + BLOCK].copy_from_slice(&g.x[h * BLOCK..(h + 1) * BLOCK]);
    }
    let dxq = gpu.hip.malloc(xq.len()).unwrap();
    gpu.hip.memcpy_htod(&dxq, &xq).unwrap();
    // Y poisoned
    let ybytes = M_TOTAL * m * 4;
    let dy = gpu.hip.malloc(ybytes).unwrap();
    gpu.hip.memcpy_htod(&dy, &vec![0xFFu8; ybytes]).unwrap();

    let sym = lab_m1::symbol(k, plant).unwrap();
    gpu.ensure_kernel_public(lab_m1::MODULE, lab_m1::SRC, sym)
        .unwrap();
    let mut b = hip_bridge::KernargBlob::new();
    b.push_ptr(dt.as_ptr());
    b.push_ptr(dtiles.as_ptr());
    b.push_ptr(doffs.as_ptr());
    b.push_ptr(dsorted.as_ptr());
    b.push_ptr(dxq.as_ptr());
    b.push_ptr(dy.as_ptr());
    for v in [
        m as i32,
        k as i32,
        1,
        M_TOTAL as i32,
        X_SRC_ROWS as i32,
        128,
    ] {
        b.push_i32(v);
    }
    assert_eq!(b.len(), 72);
    gpu.launch_kernel_blob(
        sym,
        [(m / 16) as u32, (M_TOTAL / 16) as u32, 1],
        [128, 1, 1],
        0,
        b.as_mut_slice(),
    )
    .unwrap();
    gpu.hip.device_synchronize().unwrap();
    let mut raw = vec![0u8; ybytes];
    gpu.hip.memcpy_dtoh(&mut raw, &dy).unwrap();
    for buf in [dw, dt, dtiles, doffs, dsorted, dxq, dy] {
        gpu.hip.free(buf).unwrap();
    }
    Run {
        y: raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        m,
    }
}

/// Mismatching words against the oracle (gfx11 convention, or gfx12 on gfx1201) over the whole grouped Y.
fn diff(g: &Golden, r: &Run, gfx12: bool) -> (usize, Option<String>) {
    let yw = if gfx12 { &g.y12 } else { &g.y11 };
    let mut bad = 0usize;
    let mut first = None;
    for pos in 0..M_TOTAL {
        for c in 0..r.m {
            let want = if pos / 16 != TILE || g.kind == Kind::Sentinel {
                0xFFFF_FFFFu32
            } else if pos % 16 != 0 {
                0
            } else if c < g.rows {
                yw[c]
            } else {
                // padded rows replicate row 0
                yw[0]
            };
            let got = r.y[pos * r.m + c];
            if got != want {
                bad += 1;
                if first.is_none() {
                    first = Some(format!(
                        "{} row {pos} col {c}: got {got:#010x} want {want:#010x}",
                        g.name
                    ));
                }
            }
        }
    }
    (bad, first)
}

#[test]
#[ignore = "needs a gfx1100 / gfx1151 / gfx1201 GPU and hipcc"]
fn s1_goldens_bitwise_and_planted_defects() {
    let mut gpu = Gpu::init().expect("gpu init");
    let arch = gpu.arch.clone();
    assert!(
        matches!(arch.as_str(), "gfx1100" | "gfx1151" | "gfx1201"),
        "needs gfx1100 / gfx1151 / gfx1201, got {arch}"
    );
    let gfx12 = arch == "gfx1201";
    let goldens = load_goldens(&golden_path()).expect("goldens");
    assert!(!goldens.is_empty());
    let mut total_bad = 0usize;
    for g in &goldens {
        let r = run_one(&mut gpu, g, 0);
        let (bad, first) = diff(g, &r, gfx12);
        eprintln!(
            "GOLDEN {arch} {:<22} kind={:?} rows={:<3} words={} mismatches={bad}",
            g.name,
            g.kind,
            g.rows,
            M_TOTAL * r.m
        );
        if let Some(f) = first {
            eprintln!("  first: {f}");
        }
        total_bad += bad;
    }
    // altered s_h separates gfx11 (the twin follows the header) from gfx12 (ignores it)
    let altered: Vec<&Golden> = goldens
        .iter()
        .filter(|g| g.kind == Kind::AlteredS)
        .collect();
    assert!(!altered.is_empty());
    for g in &altered {
        assert_ne!(
            g.y11, g.y12,
            "{}: the altered header sum must separate the conventions",
            g.name
        );
    }
    // planted defects: each entry must disagree with the oracle on at least one golden of each K
    let mut missed = Vec::new();
    for plant in 1u8..=7 {
        for &k in &[2304usize, 1280] {
            let mut caught = 0usize;
            for g in goldens.iter().filter(|g| g.k == k) {
                let (bad, _) = diff(g, &run_one(&mut gpu, g, plant), gfx12);
                caught += usize::from(bad > 0);
            }
            eprintln!("PLANT {arch} defect {plant} K={k}: caught on {caught} goldens");
            if caught == 0 {
                missed.push((plant, k));
            }
        }
    }
    eprintln!("GOLD_RESULT {arch}: twin mismatches {total_bad}, planted defects missed {missed:?}");
    assert_eq!(total_bad, 0, "twin differs from the S1 goldens");
    assert!(missed.is_empty(), "planted defects not caught: {missed:?}");
}
