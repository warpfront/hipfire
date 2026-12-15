// SPDX-License-Identifier: Apache-2.0
//! gfx1151: compare MiniMax lane kernels with the beta singleton launches.
//! cargo run --release -p rdna-compute --features lab --example minimax_rows

#[path = "minimax_rows/down.rs"]
mod down;
use rdna_compute::{DType, Gpu};
use std::time::Instant;

fn attention(g: &mut Gpu, positions: &[u32], lanes: &[u32], cap: usize) {
    let rows = positions.len();
    let stride = cap * 8 * 4 * 34 / 4;
    let qdim = 48 * 128;
    let mut seed = 19u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let q: Vec<_> = (0..rows * qdim)
        .map(|_| next() as i32 as f32 * 4e-10)
        .collect();
    let q = g.upload_f32(&q, &[q.len()]).unwrap();
    let mut cache = || {
        let t = g.alloc_tensor(&[4 * stride], DType::F32).unwrap();
        let mut bytes = vec![0u8; 16 * stride];
        for block in bytes.chunks_exact_mut(34) {
            block[..2].copy_from_slice(&0x2000u16.to_le_bytes());
            for b in &mut block[2..] {
                *b = (next() >> 24) as u8;
            }
        }
        g.hip.memcpy_htod(&t.buf, &bytes).unwrap();
        t
    };
    let k = cache();
    let v = cache();
    let pos = g
        .upload_f32(
            &positions
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect::<Vec<_>>(),
            &[rows],
        )
        .unwrap();
    let map = g
        .upload_f32(
            &lanes
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect::<Vec<_>>(),
            &[rows],
        )
        .unwrap();
    let gold = g.alloc_tensor(&[rows * qdim], DType::F32).unwrap();
    let out = g.alloc_tensor(&[rows * qdim], DType::F32).unwrap();
    let views: Vec<_> = lanes
        .iter()
        .enumerate()
        .map(|(r, &lane)| {
            let offset = lane as usize * stride;
            (
                q.sub_offset(r * qdim, qdim),
                k.sub_offset(offset, stride),
                v.sub_offset(offset, stride),
                gold.sub_offset(r * qdim, qdim),
                pos.sub_offset(r, 1),
            )
        })
        .collect();
    let run = |g: &mut Gpu, shared: bool| {
        if shared {
            g.attention_q8_0_kv_rows_exact(&q, &k, &v, &out, &pos, &map, 48, 8, 128, cap, rows)
                .unwrap();
        } else {
            for ((q, k, v, o, p), &t) in views.iter().zip(positions) {
                g.attention_q8_0_kv(q, k, v, o, &p.buf, t as usize + 1, 48, 8, 128, cap)
                    .unwrap();
            }
        }
    };
    run(g, false);
    let expected = g.download_f32(&gold).unwrap();
    assert!(expected.iter().all(|x| x.is_finite()));
    let diff = |g: &Gpu| {
        g.download_f32(&out)
            .unwrap()
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };
    if cap <= 12288 {
        g.attention_q8_0_kv_independent_masked_windowed(
            &q,
            &k,
            &v,
            &out,
            &pos,
            48,
            8,
            128,
            cap,
            *positions.iter().max().unwrap() as usize + 1,
            rows,
            (1 << rows) - 1,
            0,
            Some(&map),
        )
        .unwrap();
        println!("old attention pos={positions:?} diffs={}", diff(g));
    }
    // At position zero both kernels return V, so stale output can hide a skipped row.
    g.hip
        .memcpy_htod(
            &out.buf,
            &vec![0xff; std::mem::size_of_val(expected.as_slice())],
        )
        .unwrap();
    if rows == 1 {
        assert_eq!(
            diff(g),
            qdim,
            "skipped row must fail every finite comparison"
        );
    }
    run(g, true);
    assert_eq!(diff(g), 0, "attention pos={positions:?}");
    let [serial, shared] = times(g, run);
    println!("PASS attention cap={cap} pos={positions:?} lanes={lanes:?} exact={} serial/shared us {serial:.2}/{shared:.2}",expected.len());
    for t in [q, k, v, pos, map, gold, out] {
        g.free_tensor(t).unwrap();
    }
}

fn times(g: &mut Gpu, run: impl Fn(&mut Gpu, bool)) -> [f64; 2] {
    let mut us = [[0.; 3]; 2];
    for i in 0..3 {
        for shared in [i == 1, i != 1] {
            let start = Instant::now();
            for _ in 0..10 {
                run(g, shared);
            }
            g.hip.device_synchronize().unwrap();
            us[shared as usize][i] = start.elapsed().as_secs_f64() * 1e5;
        }
    }
    for t in &mut us {
        t.sort_by(f64::total_cmp);
    }
    [us[0][1], us[1][1]]
}

fn main() {
    let mut g = Gpu::init().unwrap();
    assert!(g.arch_caps.is_gfx1151());
    attention(&mut g, &[0], &[3], 512);
    for n in 2..=4 {
        attention(&mut g, &[1, 2, 3, 4][..n], &[3, 0, 2, 1][..n], 512);
        attention(
            &mut g,
            &[2047, 2048, 12287, 0][..n],
            &[2, 2, 1, 3][..n],
            12288,
        );
    }
    attention(&mut g, &[16000, 1], &[0, 1], 16001);
    down::check(&mut g);
}
