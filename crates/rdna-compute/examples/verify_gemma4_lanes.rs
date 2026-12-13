// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.
//
// Gate for the lane kernels of `KvRoute::Lanes` at the Gemma 4 attention
// shapes (HIPF-545): 26B-A4B and 31B sliding (head_dim 256, GQA group 2,
// window 1024) and full (head_dim 512, GQA group 8, K=V), 4 lanes of 8192
// rows in one lane-major arena, at positions 0, 1023, 1500 and 8191 (window
// edge and cache end).
//   - The masked lane K/V write is byte-equal to the one-row decode write
//     (`kv_cache_write_q8_0`) into a separate per-request cache.
//   - The lane attention matches a CPU reference over the dequantized cache.
//   - An inactive lane neither writes its region nor its output row.
//   - Verify blocks through a row-to-lane map (HIPF-700): several rows of
//     one lane write their own positions and attend causally per row.
//   - The split-K lane pair (`attention_flash_q8_0_lanes_gemma`, gfx1151,
//     HIPF-697) is bit-equal per lane to the one-row Gemma decode
//     (`attention_flash_q8_0_windowed_gemma`) over that lane's slice, for
//     1..=9 lanes, masks with holes, tile and window edges, and a capacity
//     that is not a whole number of tiles. Its partials start as a finite
//     poison record (max 80, sum 1), which outweighs every real tile, so a
//     read of a partial it did not write changes the output.
//
// Exit 0 = all pass, 1 = mismatch. Skips without a GPU.

use rdna_compute::{Gpu, GpuTensor};

const CAP: usize = 8192;
const POS: [usize; 4] = [0, 1023, 1500, CAP - 1];

struct Shape {
    name: &'static str,
    nh: usize,
    n_kv: usize,
    hd: usize,
    window: usize,
}

const SHAPES: [Shape; 4] = [
    Shape {
        name: "26B sliding hd256 w1024",
        nh: 16,
        n_kv: 8,
        hd: 256,
        window: 1024,
    },
    Shape {
        name: "26B full hd512 K=V",
        nh: 16,
        n_kv: 2,
        hd: 512,
        window: 0,
    },
    Shape {
        name: "31B sliding hd256 w1024",
        nh: 32,
        n_kv: 16,
        hd: 256,
        window: 1024,
    },
    Shape {
        name: "31B full hd512 K=V",
        nh: 32,
        n_kv: 4,
        hd: 512,
        window: 0,
    },
];

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    fn f(&mut self) -> f32 {
        ((self.next() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

fn f16_val(lo: u8, hi: u8) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([lo, hi])).to_f32()
}

/// `rows` random Q8_0 cache rows of `row_bytes`.
fn q8_rows(rng: &mut Rng, rows: usize, row_bytes: usize) -> Vec<u8> {
    let mut kv = vec![0u8; rows * row_bytes];
    for blk in kv.chunks_exact_mut(34) {
        let [lo, hi] = f16_bits(0.005 + 0.02 * rng.f().abs()).to_le_bytes();
        blk[0] = lo;
        blk[1] = hi;
        for b in &mut blk[2..] {
            *b = ((rng.next() % 255) as i32 - 127) as i8 as u8;
        }
    }
    kv
}

fn dequant(row: &[u8], kv_h: usize, hd: usize) -> Vec<f32> {
    (0..hd)
        .map(|d| {
            let blk = &row[(kv_h * hd / 32 + d / 32) * 34..];
            f16_val(blk[0], blk[1]) * blk[2 + d % 32] as i8 as f32
        })
        .collect()
}

/// CPU attention of one lane row over its `[lo, pos]` cache rows.
fn reference(s: &Shape, q: &[f32], k: &[u8], v: &[u8], pos: usize) -> Vec<f32> {
    let row_bytes = s.n_kv * s.hd / 32 * 34;
    let lo = if s.window > 0 && pos + 1 > s.window {
        pos + 1 - s.window
    } else {
        0
    };
    let scale = 1.0 / (s.hd as f32).sqrt();
    let mut out = vec![0f32; s.nh * s.hd];
    for h in 0..s.nh {
        let kv_h = h / (s.nh / s.n_kv);
        let qh = &q[h * s.hd..(h + 1) * s.hd];
        let scores: Vec<f64> = (lo..=pos)
            .map(|t| {
                let kt = dequant(&k[t * row_bytes..], kv_h, s.hd);
                qh.iter().zip(&kt).map(|(a, b)| (a * b) as f64).sum::<f64>() * scale as f64
            })
            .collect();
        let max = scores.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
        let sum: f64 = e.iter().sum();
        for (i, t) in (lo..=pos).enumerate() {
            let vt = dequant(&v[t * row_bytes..], kv_h, s.hd);
            for d in 0..s.hd {
                out[h * s.hd + d] += (e[i] / sum * vt[d] as f64) as f32;
            }
        }
    }
    out
}

fn attention_check(got: &[f32], want: &[f32]) -> (bool, f32, bool) {
    let (mad, finite) = got
        .iter()
        .zip(want)
        .fold((0.0f32, true), |(max, finite), (&a, &b)| {
            let diff = (a - b).abs();
            (max.max(diff), finite && diff.is_finite())
        });
    (finite && mad < 1e-4, mad, finite)
}

#[cfg(test)]
mod tests {
    use super::attention_check;

    #[test]
    fn non_finite_difference_fails_and_keeps_max_diagnostic() {
        let (ok, max, finite) = attention_check(&[1e-5, f32::NAN], &[0.0, 0.0]);
        assert_eq!(max, 1e-5);
        assert!(!finite);
        assert!(!ok);
        assert!(attention_check(&[1e-5, 0.0], &[0.0, 0.0]).0);
    }
}

fn upload_i32(gpu: &mut Gpu, data: &[i32]) -> GpuTensor {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    gpu.upload_raw(&bytes, &[data.len()]).expect("upload i32")
}

fn check(gpu: &mut Gpu, s: &Shape, mask: u64) -> bool {
    let lanes = POS.len();
    let row_bytes = s.n_kv * s.hd / 32 * 34;
    let lane_bytes = CAP * row_bytes;
    let kv_dim = s.n_kv * s.hd;
    let mut rng = Rng(0x5eed ^ s.hd as u32 ^ mask as u32);
    let mut ok = true;

    // History rows (as a park copies them) and this step's F32 K/V rows.
    let k_hist = q8_rows(&mut rng, lanes * CAP, row_bytes);
    let v_hist = if s.window == 0 {
        k_hist.clone()
    } else {
        q8_rows(&mut rng, lanes * CAP, row_bytes)
    };
    let k_new: Vec<f32> = (0..lanes * kv_dim).map(|_| rng.f()).collect();
    let v_new: Vec<f32> = if s.window == 0 {
        k_new.clone()
    } else {
        (0..lanes * kv_dim).map(|_| rng.f()).collect()
    };
    let q: Vec<f32> = (0..lanes * s.nh * s.hd).map(|_| rng.f() * 4.0).collect();
    let canary = -7.25f32;

    // Lane path: one arena, one masked write per K/V, one attention launch.
    let k_arena = gpu.upload_raw(&k_hist, &[k_hist.len()]).expect("k arena");
    let v_arena = gpu.upload_raw(&v_hist, &[v_hist.len()]).expect("v arena");
    let k_src = gpu.upload_f32(&k_new, &[k_new.len()]).expect("k src");
    let v_src = gpu.upload_f32(&v_new, &[v_new.len()]).expect("v src");
    let q_t = gpu.upload_f32(&q, &[q.len()]).expect("q");
    let out_t = gpu
        .upload_f32(&vec![canary; q.len()], &[q.len()])
        .expect("out");
    let pos: Vec<i32> = POS.iter().map(|&p| p as i32).collect();
    let pos_t = upload_i32(gpu, &pos);
    for (cache, src) in [(&k_arena, &k_src), (&v_arena, &v_src)] {
        gpu.kv_cache_write_q8_0_independent_masked(
            cache, src, &pos_t, s.n_kv, s.hd, lanes, CAP, mask, None,
        )
        .expect("lane write");
    }
    gpu.attention_q8_0_kv_independent_masked_windowed(
        &q_t, &k_arena, &v_arena, &out_t, &pos_t, s.nh, s.n_kv, s.hd, CAP, CAP, lanes, mask,
        s.window, None,
    )
    .expect("lane attention");
    let k_lanes = gpu.download_raw_bytes(&k_arena).expect("dl k");
    let v_lanes = gpu.download_raw_bytes(&v_arena).expect("dl v");
    let out = gpu.download_f32(&out_t).expect("dl out");

    for (lane, &p) in POS.iter().enumerate() {
        let active = mask >> lane & 1 == 1;
        let region = lane * lane_bytes..(lane + 1) * lane_bytes;
        let row = lane * s.nh * s.hd..(lane + 1) * s.nh * s.hd;
        if !active {
            let same = k_lanes[region.clone()] == k_hist[region.clone()]
                && v_lanes[region.clone()] == v_hist[region.clone()]
                && out[row].iter().all(|&x| x == canary);
            println!(
                "  {} {} lane {lane} inactive: untouched",
                if same { "PASS" } else { "FAIL" },
                s.name
            );
            ok &= same;
            continue;
        }
        // One-row decode write into this request's own cache.
        let mut write_one = |hist: &[u8], new: &[f32]| {
            let cache = gpu
                .upload_raw(&hist[region.clone()], &[lane_bytes])
                .unwrap();
            let src = gpu
                .upload_f32(&new[lane * kv_dim..(lane + 1) * kv_dim], &[kv_dim])
                .unwrap();
            let p_t = upload_i32(gpu, &[p as i32]);
            gpu.kv_cache_write_q8_0(&cache, &src, &p_t.buf, s.n_kv, s.hd)
                .expect("one-row write");
            let bytes = gpu.download_raw_bytes(&cache).unwrap();
            for t in [cache, src, p_t] {
                let _ = gpu.free_tensor(t);
            }
            bytes
        };
        let k_one = write_one(&k_hist, &k_new);
        let v_one = write_one(&v_hist, &v_new);
        let write_eq = k_lanes[region.clone()] == k_one[..] && v_lanes[region.clone()] == v_one[..];
        let want = reference(s, &q[row.clone()], &k_one, &v_one, p);
        let got = &out[row];
        let (attn_ok, mad, finite) = attention_check(got, &want);
        println!(
            "  {} {} lane {lane} pos {p}: write byte-equal={write_eq} attention max_abs={mad:.3e} finite={finite}",
            if write_eq && attn_ok { "PASS" } else { "FAIL" },
            s.name
        );
        ok &= write_eq && attn_ok;
    }
    for t in [k_arena, v_arena, k_src, v_src, q_t, out_t, pos_t] {
        let _ = gpu.free_tensor(t);
    }
    ok
}

/// Verify blocks through the row-to-lane map (HIPF-700): lane 0 takes rows
/// 0..4 across the sliding window edge, lane 2 rows 4..8 at the cache end,
/// lane 1 takes none, and row 7 is masked off. Each lane's cache must equal
/// its history plus one-row decode writes of its active rows, and each
/// active row must attend its lane through its own position.
fn check_mapped(gpu: &mut Gpu, s: &Shape) -> bool {
    const LANES: usize = 3;
    const MAP: [usize; 8] = [0, 0, 0, 0, 2, 2, 2, 2];
    const MASK: u64 = 0b0111_1111;
    let pos = [1021, 1022, 1023, 1024, CAP - 4, CAP - 3, CAP - 2, CAP - 1];
    let rows = MAP.len();
    let row_bytes = s.n_kv * s.hd / 32 * 34;
    let lane_bytes = CAP * row_bytes;
    let kv_dim = s.n_kv * s.hd;
    let mut rng = Rng(0x700 ^ s.hd as u32);
    let k_hist = q8_rows(&mut rng, LANES * CAP, row_bytes);
    let v_hist = if s.window == 0 {
        k_hist.clone()
    } else {
        q8_rows(&mut rng, LANES * CAP, row_bytes)
    };
    let k_new: Vec<f32> = (0..rows * kv_dim).map(|_| rng.f()).collect();
    let v_new: Vec<f32> = if s.window == 0 {
        k_new.clone()
    } else {
        (0..rows * kv_dim).map(|_| rng.f()).collect()
    };
    let q: Vec<f32> = (0..rows * s.nh * s.hd).map(|_| rng.f() * 4.0).collect();
    let canary = -7.25f32;

    let k_arena = gpu.upload_raw(&k_hist, &[k_hist.len()]).expect("k arena");
    let v_arena = gpu.upload_raw(&v_hist, &[v_hist.len()]).expect("v arena");
    let k_src = gpu.upload_f32(&k_new, &[k_new.len()]).expect("k src");
    let v_src = gpu.upload_f32(&v_new, &[v_new.len()]).expect("v src");
    let q_t = gpu.upload_f32(&q, &[q.len()]).expect("q");
    let out_t = gpu
        .upload_f32(&vec![canary; q.len()], &[q.len()])
        .expect("out");
    let pos_t = upload_i32(gpu, &pos.map(|p| p as i32));
    let map_t = upload_i32(gpu, &MAP.map(|l| l as i32));
    for (cache, src) in [(&k_arena, &k_src), (&v_arena, &v_src)] {
        gpu.kv_cache_write_q8_0_independent_masked(
            cache,
            src,
            &pos_t,
            s.n_kv,
            s.hd,
            rows,
            CAP,
            MASK,
            Some(&map_t),
        )
        .expect("mapped lane write");
    }
    gpu.attention_q8_0_kv_independent_masked_windowed(
        &q_t,
        &k_arena,
        &v_arena,
        &out_t,
        &pos_t,
        s.nh,
        s.n_kv,
        s.hd,
        CAP,
        CAP,
        rows,
        MASK,
        s.window,
        Some(&map_t),
    )
    .expect("mapped lane attention");
    let k_lanes = gpu.download_raw_bytes(&k_arena).expect("dl k");
    let v_lanes = gpu.download_raw_bytes(&v_arena).expect("dl v");
    let out = gpu.download_f32(&out_t).expect("dl out");

    let mut ok = true;
    for lane in 0..LANES {
        let region = lane * lane_bytes..(lane + 1) * lane_bytes;
        // One-row decode writes of this lane's active rows, in row order.
        let mut expect = |hist: &[u8], new: &[f32]| {
            let cache = gpu
                .upload_raw(&hist[region.clone()], &[lane_bytes])
                .unwrap();
            for r in (0..rows).filter(|&r| MAP[r] == lane && MASK >> r & 1 == 1) {
                let src = gpu
                    .upload_f32(&new[r * kv_dim..(r + 1) * kv_dim], &[kv_dim])
                    .unwrap();
                let p_t = upload_i32(gpu, &[pos[r] as i32]);
                gpu.kv_cache_write_q8_0(&cache, &src, &p_t.buf, s.n_kv, s.hd)
                    .expect("one-row write");
                let _ = gpu.free_tensor(src);
                let _ = gpu.free_tensor(p_t);
            }
            let bytes = gpu.download_raw_bytes(&cache).unwrap();
            let _ = gpu.free_tensor(cache);
            bytes
        };
        let k_one = expect(&k_hist, &k_new);
        let v_one = expect(&v_hist, &v_new);
        let write_eq = k_lanes[region.clone()] == k_one[..] && v_lanes[region.clone()] == v_one[..];
        println!(
            "  {} {} mapped lane {lane}: cache byte-equal={write_eq}",
            if write_eq { "PASS" } else { "FAIL" },
            s.name
        );
        ok &= write_eq;
        for r in (0..rows).filter(|&r| MAP[r] == lane) {
            let got = &out[r * s.nh * s.hd..(r + 1) * s.nh * s.hd];
            if MASK >> r & 1 == 0 {
                let same = got.iter().all(|&x| x == canary);
                println!(
                    "  {} {} mapped row {r} inactive: untouched",
                    if same { "PASS" } else { "FAIL" },
                    s.name
                );
                ok &= same;
                continue;
            }
            let q_row = &q[r * s.nh * s.hd..(r + 1) * s.nh * s.hd];
            let want = reference(s, q_row, &k_one, &v_one, pos[r]);
            let (attn_ok, mad, finite) = attention_check(got, &want);
            println!(
                "  {} {} mapped row {r} lane {lane} pos {}: attention max_abs={mad:.3e} finite={finite}",
                if attn_ok { "PASS" } else { "FAIL" },
                s.name,
                pos[r]
            );
            ok &= attn_ok;
        }
    }
    for t in [k_arena, v_arena, k_src, v_src, q_t, out_t, pos_t, map_t] {
        let _ = gpu.free_tensor(t);
    }
    ok
}

/// Lane positions of the split-K check: tile edges (127/128), the window
/// edge (1023..1025) and the cache end, clamped to the capacity.
const POS_SPLIT: [usize; 9] = [0, 1, 127, 128, 1023, 1024, 1025, 1500, CAP - 1];
/// (rows, active mask) of the split-K check.
const SPLIT_CASES: [(usize, u64); 6] = [
    (1, 0b1),
    (2, 0b11),
    (3, 0b101),
    (4, 0b1111),
    (8, 0b1011_0111),
    (9, 0x1ff),
];

/// The split-K lane pair over `rows` lanes of `cap` rows (lane `i` at
/// `POS_SPLIT[(i + rows) % 9]`): per active lane bit-equal to the one-row
/// Gemma decode over the lane's slice and close to the CPU reference;
/// inactive rows keep the canary.
fn check_split_k(gpu: &mut Gpu, s: &Shape, cap: usize, rows: usize, mask: u64) -> bool {
    let row_bytes = s.n_kv * s.hd / 32 * 34;
    let lane_bytes = cap * row_bytes;
    let kv_dim = s.n_kv * s.hd;
    let q_dim = s.nh * s.hd;
    let mut rng = Rng(0x697 ^ s.hd as u32 ^ (cap as u32) << 8 ^ mask as u32);
    let positions: Vec<usize> = (0..rows)
        .map(|i| POS_SPLIT[(i + rows) % POS_SPLIT.len()].min(cap - 1))
        .collect();
    let k_hist = q8_rows(&mut rng, rows * cap, row_bytes);
    let v_hist = if s.window == 0 {
        k_hist.clone()
    } else {
        q8_rows(&mut rng, rows * cap, row_bytes)
    };
    let k_new: Vec<f32> = (0..rows * kv_dim).map(|_| rng.f()).collect();
    let v_new: Vec<f32> = if s.window == 0 {
        k_new.clone()
    } else {
        (0..rows * kv_dim).map(|_| rng.f()).collect()
    };
    let q: Vec<f32> = (0..rows * q_dim).map(|_| rng.f() * 4.0).collect();
    let canary = -7.25f32;

    let k_arena = gpu.upload_raw(&k_hist, &[k_hist.len()]).expect("k arena");
    let v_arena = gpu.upload_raw(&v_hist, &[v_hist.len()]).expect("v arena");
    let k_src = gpu.upload_f32(&k_new, &[k_new.len()]).expect("k src");
    let v_src = gpu.upload_f32(&v_new, &[v_new.len()]).expect("v src");
    let q_t = gpu.upload_f32(&q, &[q.len()]).expect("q");
    let out_t = gpu
        .upload_f32(&vec![canary; q.len()], &[q.len()])
        .expect("out");
    let per_head_t = gpu
        .upload_f32(&vec![canary; q.len()], &[q.len()])
        .expect("per-head out");
    let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
    let pos_t = upload_i32(gpu, &pos);
    let n_part = rdna_compute::attention::attention_flash_q8_0_lanes_gemma_partials_len(
        s.nh, s.hd, cap, rows,
    );
    // Finite poison: each `[max, sum, V...]` record reads as a tile with
    // max 80 and sum 1, far above every real score here, so a reduce that
    // reads an unwritten record changes the output (a NaN record has no
    // positive sum and the reduce would skip it).
    let poison: Vec<f32> = (0..n_part)
        .map(|i| match i % (2 + s.hd) {
            0 => 80.0,
            1 => 1.0,
            _ => 1000.0,
        })
        .collect();
    let part_t = gpu.upload_f32(&poison, &[n_part]).expect("partials");
    for (cache, src) in [(&k_arena, &k_src), (&v_arena, &v_src)] {
        gpu.kv_cache_write_q8_0_independent_masked(
            cache, src, &pos_t, s.n_kv, s.hd, rows, cap, mask, None,
        )
        .expect("lane write");
    }
    gpu.attention_flash_q8_0_lanes_gemma(
        &q_t, &k_arena, &v_arena, &out_t, &pos_t, s.nh, s.n_kv, s.hd, cap, rows, mask, s.window,
        &part_t,
    )
    .expect("split-K lane attention");
    gpu.attention_q8_0_kv_independent_masked_windowed(
        &q_t,
        &k_arena,
        &v_arena,
        &per_head_t,
        &pos_t,
        s.nh,
        s.n_kv,
        s.hd,
        cap,
        cap,
        rows,
        mask,
        s.window,
        None,
    )
    .expect("per-head lane attention");
    let k_lanes = gpu.download_raw_bytes(&k_arena).expect("dl k");
    let v_lanes = gpu.download_raw_bytes(&v_arena).expect("dl v");
    let out = gpu.download_f32(&out_t).expect("dl out");
    let per_head = gpu.download_f32(&per_head_t).expect("dl per-head");

    let max_tiles = cap.div_ceil(128);
    let mut ok = true;
    let mut drift = 0f32;
    for (lane, &p) in positions.iter().enumerate() {
        let row = lane * q_dim..(lane + 1) * q_dim;
        if mask >> lane & 1 == 0 {
            let same = out[row].iter().all(|&x| x == canary);
            println!(
                "  {} {} cap {cap} rows {rows} lane {lane} inactive: output untouched",
                if same { "PASS" } else { "FAIL" },
                s.name
            );
            ok &= same;
            continue;
        }
        // The one-row Gemma decode over this lane's slice as its own cache.
        let region = lane * lane_bytes..(lane + 1) * lane_bytes;
        let k1 = gpu
            .upload_raw(&k_lanes[region.clone()], &[lane_bytes])
            .unwrap();
        let v1 = gpu
            .upload_raw(&v_lanes[region.clone()], &[lane_bytes])
            .unwrap();
        let q1 = gpu.upload_f32(&q[row.clone()], &[q_dim]).unwrap();
        let o1 = gpu.zeros(&[q_dim], rdna_compute::DType::F32).unwrap();
        let p1 = upload_i32(gpu, &[p as i32]);
        let n1 = s.nh * max_tiles * (2 + s.hd);
        let part1 = gpu.zeros(&[n1], rdna_compute::DType::F32).unwrap();
        gpu.attention_flash_q8_0_windowed_gemma(
            &q1,
            &k1,
            &v1,
            &o1,
            &p1.buf,
            p + 1,
            s.nh,
            s.n_kv,
            s.hd,
            cap,
            &part1,
            s.window as i32,
        )
        .expect("one-row decode attention");
        let one = gpu.download_f32(&o1).unwrap();
        for t in [k1, v1, q1, o1, p1, part1] {
            let _ = gpu.free_tensor(t);
        }
        let got = &out[row.clone()];
        let bit_equal = got
            .iter()
            .zip(&one)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let want = reference(
            s,
            &q[row.clone()],
            &k_lanes[region.clone()],
            &v_lanes[region],
            p,
        );
        let (ref_ok, mad, finite) = attention_check(got, &want);
        for (a, b) in got.iter().zip(&per_head[row]) {
            drift = drift.max((a - b).abs());
        }
        println!(
            "  {} {} cap {cap} rows {rows} lane {lane} pos {p}: bit-equal one-row={bit_equal} \
             reference max_abs={mad:.3e} finite={finite}",
            if bit_equal && ref_ok { "PASS" } else { "FAIL" },
            s.name
        );
        ok &= bit_equal && ref_ok;
    }
    println!("  info: max |split-K - per-head| = {drift:.3e}");
    for t in [
        k_arena, v_arena, k_src, v_src, q_t, out_t, per_head_t, pos_t, part_t,
    ] {
        let _ = gpu.free_tensor(t);
    }
    ok
}

fn main() {
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no GPU ({e})");
            return;
        }
    };
    let mut ok = true;
    for s in &SHAPES {
        let max_cap = gpu.attention_q8_0_kv_independent_max_lane_capacity(s.hd);
        println!("=== {} (max lane capacity {max_cap}) ===", s.name);
        if max_cap < CAP {
            eprintln!("  FAIL: lane capacity {CAP} > device limit {max_cap}");
            ok = false;
            continue;
        }
        ok &= check(&mut gpu, s, 0b1111);
        ok &= check(&mut gpu, s, 0b1011);
        ok &= check_mapped(&mut gpu, s);
        if !gpu.attention_flash_q8_0_lanes_gemma_admitted(s.nh, s.n_kv, s.hd, CAP) {
            println!("  SKIP split-K lane pair: not admitted on {}", gpu.arch);
            continue;
        }
        for cap in [CAP, 3000] {
            for (rows, mask) in SPLIT_CASES {
                ok &= check_split_k(&mut gpu, s, cap, rows, mask);
            }
        }
    }
    if !ok {
        eprintln!("FAIL");
        std::process::exit(1);
    }
    println!("PASS: Gemma 4 lane write + attention");
}
