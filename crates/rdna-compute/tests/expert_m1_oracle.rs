// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! EXPERT-M1 slice S1: CPU oracle self-checks (no GPU). Regenerate the shared goldens with
//! `EXPERT_M1_REGEN=1 cargo test -p rdna-compute --test expert_m1_oracle`.

#[path = "expert_m1_oracle/mod.rs"]
mod expert_m1_oracle;
use expert_m1_oracle::*;

fn xs_i8(x: &[u8], h: usize) -> Vec<i8> {
    x[h * BLOCK + 8..(h + 1) * BLOCK]
        .iter()
        .map(|&b| b as i8)
        .collect()
}

#[test]
fn goldens_file_matches_generator() {
    let bytes = serialize(&generate_goldens());
    let path = golden_path();
    if std::env::var("EXPERT_M1_REGEN").is_ok() {
        std::fs::write(&path, &bytes).unwrap();
    }
    let on_disk = std::fs::read(&path).expect("golden file (run with EXPERT_M1_REGEN=1)");
    assert!(on_disk == bytes, "{} is stale; regenerate", path.display());
    let parsed = parse(&on_disk).unwrap();
    assert_eq!(serialize(&parsed), bytes);
}

/// Design split equals the exact integer chain for every epoch of every golden, both conventions,
/// and the lane partials sum to the reduce8 result.
#[test]
fn split_matches_exact_integer_all_goldens() {
    for g in generate_goldens() {
        if g.kind == Kind::Sentinel {
            continue;
        }
        let ne = g.k / 128;
        for r in 0..g.rows {
            let w = g.w_row(r);
            for h in 0..ne {
                let payload = &w[(h / 2) * BLOCK + 8 + 64 * (h % 2)..][..64];
                let x = xs_i8(&g.x, h);
                let s_true: i64 = x.iter().map(|&v| i64::from(v)).sum();
                let ex = epoch_exact_signed(payload, &x);
                assert!(ex.abs() <= 131_072);
                assert_eq!(
                    i64::from(g.c12[r * ne + h]),
                    ex,
                    "{} r{r} h{h} gfx12",
                    g.name
                );
                // gfx11 with the stored header s_h: unsigned dot minus 8 s_h
                let s_hdr =
                    i32::from_le_bytes(g.x[h * BLOCK + 4..h * BLOCK + 8].try_into().unwrap());
                let un = epoch_exact_unsigned(payload, &x);
                assert_eq!(
                    i64::from(g.c11[r * ne + h]),
                    un - 8 * i64::from(s_hdr),
                    "{} r{r} h{h} gfx11",
                    g.name
                );
                if g.kind != Kind::AlteredS {
                    assert_eq!(i64::from(s_hdr), s_true);
                    assert_eq!(g.c11[r * ne + h], g.c12[r * ne + h]);
                }
                // 8 lane partials sum to C (no seed) for gfx12
                let lanes: i32 = epoch_lane_partials(Conv::Gfx12, payload, &x, Defect::None)
                    .iter()
                    .sum();
                assert_eq!(i64::from(lanes), ex);
            }
        }
    }
}

#[test]
fn live_pad_sentinel_expectations() {
    let gs = generate_goldens();
    for g in &gs {
        match g.kind {
            Kind::Live => {
                assert_eq!(g.y12, g.y11, "{}: live gfx11 == gfx12 bits", g.name);
            }
            Kind::AllPad => {
                assert!(
                    g.y12.iter().chain(&g.y11).all(|&b| b == PAD_BITS),
                    "{}: all-pad Y must be +0",
                    g.name
                );
            }
            Kind::Sentinel => assert!(g.y12.iter().chain(&g.y11).all(|&b| b == POISON)),
            Kind::AlteredS => {
                assert_ne!(
                    g.y12, g.y11,
                    "{}: altered s_h must separate gfx11 from gfx12",
                    g.name
                );
            }
        }
        // pad slot of a live tile: X=0, d=+0, s=0 gives +0 for every finite scale
        if g.kind == Kind::Live {
            let zero = make_x(g.k, |_, _| 0, |_| 0.0);
            for r in 0..g.rows {
                for conv in [Conv::Gfx12, Conv::Gfx11] {
                    assert_eq!(fold_row(conv, g.w_row(r), &zero, g.k).y.to_bits(), PAD_BITS);
                }
            }
        }
    }
    // pad omission (poison left in the pad rows) is distinguishable from +0
    assert_ne!(POISON, PAD_BITS);
}

/// Hand-checked closed forms: uniform nibble n, constant x = v: C_h = 128 (n - 8) v (gfx12),
/// and the split reproduces it. Also the extreme x decompositions.
#[test]
fn hand_checked_extreme_vectors() {
    // x = u4(L) + 16 i4(Hn): -128 = 0 + 16*(-8); -1 = 15 + 16*(-1); 127 = 15 + 16*7; 0 = 0.
    for (v, l, hn) in [(-128i8, 0u32, -8i32), (-1, 15, -1), (127, 15, 7), (0, 0, 0)] {
        let b = v as u8 as u32;
        let (pl, ph) = split_xplane(b * 0x0101_0101, b * 0x0101_0101);
        assert_eq!(pl, l * 0x1111_1111, "L plane of {v}");
        assert_eq!(ph, ((hn & 15) as u32) * 0x1111_1111, "Hn plane of {v}");
        assert_eq!(l as i32 + 16 * hn, i32::from(v));
    }
    for n in [0u8, 7, 8, 15] {
        for v in [-128i8, -1, 0, 127] {
            let payload = vec![n | n << 4; 64];
            let x = vec![v; 128];
            let expect = 128 * (i32::from(n) - 8) * i32::from(v);
            let s: i32 = 128 * i32::from(v);
            assert_eq!(
                epoch_c(Conv::Gfx12, &payload, &x, s, Defect::None),
                expect,
                "gfx12 n={n} v={v}"
            );
            assert_eq!(
                epoch_c(Conv::Gfx11, &payload, &x, s, Defect::None),
                expect,
                "gfx11 n={n} v={v}"
            );
            assert_eq!(epoch_exact_signed(&payload, &x), i64::from(expect));
            eprintln!("HAND n={n:2} x={v:4} C_h={expect:8} (128*({n}-8)*{v})");
        }
    }
    // extremum |C_h| = 131072 reached at n=0,x=-128 and n=0... (128*8*128)
    let p0 = vec![0u8; 64];
    assert_eq!(
        epoch_c(Conv::Gfx12, &p0, &vec![-128i8; 128], -16384, Defect::None),
        131_072
    );
    // mixed nibble positions: bytes 0x70 => low nibble 0 (w=-8), high nibble 7 (w=-1).
    // low nibbles pair with X[8n+j], high with X[8n+4+j]: x low-half = 2, high-half = 3.
    let payload = vec![0x70u8; 64];
    let x: Vec<i8> = (0..128).map(|i| if i % 8 < 4 { 2 } else { 3 }).collect();
    let expect = 64 * (-8 * 2) + 64 * (-1 * 3);
    assert_eq!(epoch_exact_signed(&payload, &x), i64::from(expect));
    assert_eq!(
        epoch_c(Conv::Gfx12, &payload, &x, 320, Defect::None),
        expect
    );
    assert_eq!(
        epoch_c(Conv::Gfx11, &payload, &x, 320, Defect::None),
        expect
    );
    // same payload against the swapped half assignment would differ
    let xs: Vec<i8> = (0..128).map(|i| if i % 8 < 4 { 3 } else { 2 }).collect();
    assert_ne!(
        epoch_c(Conv::Gfx12, &payload, &xs, 320, Defect::None),
        expect
    );
    // eight lanes, one lane carries signal: all 8 partials individually exact
    let mut x1 = vec![0i8; 128];
    for i in 0..8 {
        x1[8 * 5 + i] = -128; // dword 5 -> lane 2
    }
    let pay = vec![0xffu8; 64];
    let lanes = epoch_lane_partials(Conv::Gfx12, &pay, &x1, Defect::None);
    assert_eq!(lanes, [0, 0, 8 * 7 * -128, 0, 0, 0, 0, 0]);
}

/// Gate-3 planted defects: each must change at least one golden's Y bits.
#[test]
fn planted_defects_are_caught() {
    let gs = generate_goldens();
    let caught = |name: &str, f: &dyn Fn(&Golden, usize, Conv) -> u32, convs: &[Conv]| {
        let mut hit = 0;
        for g in gs.iter().filter(|g| matches!(g.kind, Kind::Live)) {
            for r in 0..g.rows {
                for &c in convs {
                    let want = if c == Conv::Gfx12 { g.y12[r] } else { g.y11[r] };
                    if f(g, r, c) != want {
                        hit += 1;
                    }
                }
            }
        }
        eprintln!("DEFECT {name}: {hit} row mismatches");
        assert!(hit > 0, "{name} escaped every golden");
    };
    let both = [Conv::Gfx12, Conv::Gfx11];
    caught(
        "swapped_nibble_sign",
        &|g, r, c| {
            fold_row_ex(
                c,
                g.w_row(r),
                &g.x,
                g.k,
                Defect::SwappedNibbleSign,
                FoldDefect::None,
            )
            .y
            .to_bits()
        },
        &both,
    );
    caught(
        "lost_seed_gfx11",
        &|g, r, c| {
            fold_row_ex(c, g.w_row(r), &g.x, g.k, Defect::LostSeed, FoldDefect::None)
                .y
                .to_bits()
        },
        &[Conv::Gfx11],
    );
    caught(
        "half_order_swap",
        &|g, r, c| {
            fold_row_ex(
                c,
                g.w_row(r),
                &g.x,
                g.k,
                Defect::None,
                FoldDefect::HalfOrderSwap,
            )
            .y
            .to_bits()
        },
        &both,
    );
    caught(
        "non_fused_fma",
        &|g, r, c| {
            fold_row_ex(c, g.w_row(r), &g.x, g.k, Defect::None, FoldDefect::NonFused)
                .y
                .to_bits()
        },
        &both,
    );
    caught(
        "epoch_order_reversed",
        &|g, r, c| {
            fold_row_ex(
                c,
                g.w_row(r),
                &g.x,
                g.k,
                Defect::None,
                FoldDefect::EpochOrderReversed,
            )
            .y
            .to_bits()
        },
        &both,
    );
    caught(
        "drop_last_epoch",
        &|g, r, c| {
            fold_row_ex(
                c,
                g.w_row(r),
                &g.x,
                g.k,
                Defect::None,
                FoldDefect::DropLastEpoch,
            )
            .y
            .to_bits()
        },
        &both,
    );
}

#[test]
fn dot8_ref_known_values() {
    // all nibbles 15 x 15: unsigned 8*225 = 1800; signed (-1)(-1): 8; mixed w signed(-1) x unsigned 15: -120.
    assert_eq!(dot8_ref(false, 0xffff_ffff, false, 0xffff_ffff, 0), 1800);
    assert_eq!(dot8_ref(true, 0xffff_ffff, true, 0xffff_ffff, 0), 8);
    assert_eq!(dot8_ref(true, 0xffff_ffff, false, 0xffff_ffff, 0), -120);
    assert_eq!(dot8_ref(false, 0xffff_ffff, true, 0xffff_ffff, 0), -120);
    // nibble 8: signed -8, unsigned 8
    assert_eq!(dot8_ref(true, 0x8888_8888, true, 0x8888_8888, 0), 512);
    assert_eq!(dot8_ref(false, 0x8888_8888, false, 0x8888_8888, 5), 517);
}
