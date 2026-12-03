// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! gfx1100 oracle + node bench for the qt48 grouped W4A8 expert GEMM
//! (`Gpu::gemm_mq5g256v2_moe_grouped_a8_sym`,
//! `kernels/src/moe_grouped_qt48_a8_sym.gfx11.hip`) at the real routed-expert
//! shapes: 128 experts, top-6, gate/up `[2176, 2560]`, down `[2560, 1280]`
//! (168 B qt48 groups, symmetric headers `zp == -16 sc`).
//!
//! Usage: `moe_grouped_qt48_gfx11_oracle [--tokens 128,512,2048] [--reps 15] [--warm 100] [--out F.json]`
//!
//! Per token count and projection it reports median/min device time
//! (device_synchronize bracketed, two weight sets > the 96 MB LLC so every
//! call streams) of every built gfx11 W4A8 entry; the bitwise identity of
//! every entry against the first (order-independent FNV-64 of every live
//! output row); and an exact CPU recomputation of sampled outputs (must be
//! bit-equal: same fold order and rounding). Any mismatch exits nonzero.
//! Weights are synthetic, symmetric by construction; activations are N(0, 1)
//! F32. This is an oracle + node bench, not a model quality gate.

use rdna_compute::{DType, Gpu};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.unit(), self.unit());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn f32_to_f16(v: f32) -> u16 {
    // round-to-nearest-even, finite inputs only (the oracle never produces others)
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7fffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = man | 0x800000;
        let shift = (14 - exp) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut h = sign | ((exp as u16) << 10) | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    h
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = -1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127 - 14 + 1 - 1 + 1) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f800000 | (man << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// One qt48 weight matrix `[rows, k]`: 168 B per 256 K, symmetric headers
/// (`zp == -16 sc`), LSB-first 5-bit packs (8 values / 5 bytes).
fn build_qt48(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let groups = k / 256;
    let mut out = vec![0u8; rows * groups * 168];
    for g in 0..rows * groups {
        let o = g * 168;
        for half in 0..2 {
            let sc = 0.004 + 0.012 * rng.unit() as f32;
            let sch = f32_to_f16(sc);
            let zph = f32_to_f16(-16.0 * f16_to_f32(sch));
            out[o + 4 * half..o + 4 * half + 2].copy_from_slice(&sch.to_le_bytes());
            out[o + 4 * half + 2..o + 4 * half + 4].copy_from_slice(&zph.to_le_bytes());
        }
        for t in 0..32 {
            // 8 codes per five-byte group, uniform 0..32.
            let mut acc: u64 = 0;
            for i in 0..8 {
                acc |= (rng.next() & 31) << (5 * i);
            }
            out[o + 8 + 5 * t..o + 8 + 5 * t + 5].copy_from_slice(&[
                (acc & 0xff) as u8,
                ((acc >> 8) & 0xff) as u8,
                ((acc >> 16) & 0xff) as u8,
                ((acc >> 24) & 0xff) as u8,
                ((acc >> 32) & 0xff) as u8,
            ]);
        }
    }
    out
}

fn route(tokens: usize, experts: usize, top_k: usize, sigma: f32, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed);
    let logp: Vec<f32> = (0..experts).map(|_| sigma * rng.normal()).collect();
    let mut topk = Vec::with_capacity(tokens * top_k);
    for _ in 0..tokens {
        let mut sc: Vec<(f32, usize)> = (0..experts)
            .map(|e| (logp[e] - (-(rng.unit().ln())).ln() as f32, e))
            .collect();
        sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for s in sc.iter().take(top_k) {
            topk.push(s.1 as i32);
        }
    }
    topk
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn dl_i32(gpu: &Gpu, t: &rdna_compute::GpuTensor) -> Vec<i32> {
    gpu.download_raw_bytes(t)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

/// Byte position of K element `i` (0..128) inside a 128-code block ("nibble-pair order").
fn pair_order(i: usize) -> usize {
    let (g, j) = (i / 8, i % 8);
    8 * g + if j % 2 == 0 { j / 2 } else { 4 + j / 2 }
}

/// One five-byte group -> the 8 UNSIGNED codes (0..31); the CPU mirror of the
/// kernel's `a8g11_b16` before the nibble-pair packing (packing is order-only).
fn expand_5(b: &[u8]) -> [u32; 8] {
    let (b0, b1, b2, b3, b4) = (
        b[0] as u32,
        b[1] as u32,
        b[2] as u32,
        b[3] as u32,
        b[4] as u32,
    );
    [
        b0 & 0x1f,
        ((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3),
        (b1 >> 2) & 0x1f,
        ((b1 >> 7) & 0x01) | ((b2 & 0x0f) << 1),
        ((b2 >> 4) & 0x0f) | ((b3 & 0x01) << 4),
        (b3 >> 1) & 0x1f,
        ((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2),
        (b4 >> 3) & 0x1f,
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .position(|a| a == k)
            .map(|i| args[i + 1].clone())
            .unwrap_or_else(|| d.into())
    };
    let tokens: Vec<usize> = arg("--tokens", "128,512,2048")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let reps: usize = arg("--reps", "15").parse().unwrap();
    let warm: usize = arg("--warm", "100").parse().unwrap();
    let out_path = arg("--out", "");

    let mut gpu = Gpu::init_with_device(0).unwrap();
    assert_eq!(
        gpu.arch.as_str(),
        "gfx1100",
        "qt48 gfx11 oracle runs on gfx1100 only (this box)"
    );
    // Synthetic weights are symmetric by construction.
    gpu.note_experts_symmetric(true);

    let projs: [(&str, usize, usize); 2] = [("gate_up", 2176, 2560), ("down", 2560, 1280)];
    let (e_n, top_k) = (128usize, 6usize);
    let mut results = Vec::new();
    for &rows in &tokens {
        let slots = rows * top_k;
        let bound = {
            let live = slots.min(e_n);
            (slots + live * 15).div_ceil(16) * 16
        };
        let rt = route(rows, e_n, top_k, 1.0, 0x6D6F_655F_726F_7574);
        let topk = gpu.upload_raw(&i32s(&rt), &[slots * 4]).unwrap();
        let counts = gpu.zeros(&[e_n], DType::F32).unwrap();
        let offsets = gpu.zeros(&[e_n + 1], DType::F32).unwrap();
        let sorted_t = gpu.zeros(&[bound], DType::F32).unwrap();
        let tiles_t = gpu.zeros(&[bound / 16], DType::F32).unwrap();
        let inv = gpu.zeros(&[slots], DType::F32).unwrap();
        gpu.moe_scatter_fused_k8(
            &topk, &counts, &offsets, &sorted_t, &tiles_t, &inv, slots, e_n, bound, 16,
        )
        .unwrap();
        let sorted = dl_i32(&gpu, &sorted_t);
        let tiles = dl_i32(&gpu, &tiles_t);
        let offs = dl_i32(&gpu, &offsets);
        let m_total = offs[e_n] as usize;
        println!("== tokens {rows} slots {slots} bound {bound} m_total {m_total}");

        // Two weight sets (> LLC) so every timed call streams.
        let mut wrng = Rng(0x1234_5678_9abc_def1);
        const NSET: usize = 2;
        let mut wt: Vec<rdna_compute::GpuTensor> = Vec::new();
        let mut wp: Vec<Vec<Vec<u8>>> = vec![vec![Vec::new(); NSET]; 2];
        let mut whost: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        for _ in 0..e_n {
            for p in 0..2 {
                let (_, m, k) = projs[p];
                let g = build_qt48(m, k, &mut wrng);
                for slot in wp[p].iter_mut() {
                    let t = gpu.upload_raw(&g, &[g.len()]).unwrap();
                    slot.extend_from_slice(&(t.buf.as_ptr() as u64).to_le_bytes());
                    wt.push(t);
                }
                whost[p].push(g);
            }
        }
        let mut ptr_t: Vec<Vec<rdna_compute::GpuTensor>> = vec![Vec::new(), Vec::new()];
        for p in 0..2 {
            for slot in wp[p].iter() {
                ptr_t[p].push(gpu.upload_raw(slot, &[slot.len()]).unwrap());
            }
        }

        for p in 0..2 {
            let (proj, m, k) = projs[p];
            let (x_row_div, x_rows) = if p == 0 {
                (top_k, rows)
            } else {
                (1usize, slots)
            };
            let mut xr = Rng(0xABCD_EF01 ^ rows as u64 ^ m as u64);
            let xf: Vec<f32> = (0..x_rows * k).map(|_| xr.normal()).collect();
            let x32 = gpu.upload_f32(&xf, &[x_rows, k]).unwrap();
            let xq8 = gpu.ensure_int8_mmq_x(&x32, x_rows, k).unwrap();
            gpu.hip.device_synchronize().unwrap();
            let mut xq8_host = vec![0u8; (k / 128) * x_rows * 136];
            gpu.hip
                .memcpy_dtoh(
                    &mut xq8_host,
                    gpu.scratch.int8_mmq_x_scratch.as_ref().unwrap(),
                )
                .unwrap();
            let default = rdna_compute::moe_grouped_qt48_a8::select_entry_a8_gfx11(
                "gfx1100",
                bound.max(m_total),
                m,
            );
            let live_ops = 2.0 * (m_total as f64) * m as f64 * k as f64;
            let mut first_hash: Option<u64> = None;
            let mut times: Vec<((usize, usize), f64)> = Vec::new();
            let mut rows_json = Vec::new();
            for &(nt, rf) in &rdna_compute::moe_grouped_qt48_a8::A8_GFX11_ENTRIES {
                if m % (64 * rf) != 0 {
                    continue;
                }
                let y = gpu.zeros(&[bound, m], DType::F32).unwrap();
                let launch = |gpu: &mut Gpu, set: usize| {
                    gpu.gemm_mq5g256v2_moe_grouped_a8_sym(
                        &ptr_t[p][set % NSET],
                        &tiles_t,
                        &offsets,
                        &sorted_t,
                        xq8,
                        &y,
                        m,
                        k,
                        x_row_div,
                        bound,
                        x_rows,
                        nt,
                        rf,
                    )
                    .unwrap();
                };
                for i in 0..warm {
                    launch(&mut gpu, i % NSET);
                }
                gpu.hip.device_synchronize().unwrap();
                let mut batch = Vec::new();
                for rep in 0..reps.max(3) {
                    let t0 = Instant::now();
                    for i in 0..8 {
                        launch(&mut gpu, (rep * 8 + i) % NSET);
                    }
                    gpu.hip.device_synchronize().unwrap();
                    batch.push(t0.elapsed().as_secs_f64() * 1e6 / 8.0);
                }
                let mn = batch.iter().cloned().fold(f64::MAX, f64::min);
                let med = median(&mut batch);
                let yv = gpu.download_f32(&y).unwrap();
                let mut h = 0u64;
                for pos in 0..m_total {
                    let mut f = 0xcbf29ce484222325u64;
                    for v in &yv[pos * m..(pos + 1) * m] {
                        for b in v.to_bits().to_le_bytes() {
                            f = (f ^ b as u64).wrapping_mul(0x100000001b3);
                        }
                    }
                    h = h.wrapping_add(f ^ (pos as u64).wrapping_mul(0x9E3779B97F4A7C15));
                }
                let identical = match first_hash {
                    None => {
                        first_hash = Some(h);
                        true
                    }
                    Some(f0) => f0 == h,
                };
                // Exact CPU recompute of sampled outputs, same fold order and rounding.
                let (mut checked, mut exact) = (0usize, 0usize);
                let mut srng = Rng(77);
                while checked < 128 {
                    let pos = (srng.next() as usize) % m_total;
                    if sorted[pos] < 0 {
                        continue;
                    }
                    let row = (srng.next() as usize) % m;
                    let e = tiles[pos / 16] as usize;
                    let xrow = sorted[pos] as usize / x_row_div;
                    let mut sum = 0f32;
                    let rb = (k / 256) * 168;
                    for hh in 0..k / 128 {
                        let gb = &whost[p][e]
                            [row * rb + (hh / 2) * 168..row * rb + (hh / 2) * 168 + 168];
                        let sc = f16_to_f32(u16::from_le_bytes([
                            gb[4 * (hh & 1)],
                            gb[4 * (hh & 1) + 1],
                        ]));
                        let o = (hh * x_rows + xrow) * 136;
                        let blk = &xq8_host[o..o + 136];
                        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                        let mut c = 0i32;
                        let pay = &gb[8 + 80 * (hh & 1)..8 + 80 * (hh & 1) + 80];
                        for j in 0..128 {
                            let u = expand_5(&pay[5 * (j / 8)..5 * (j / 8) + 5])[j % 8] as i32;
                            c += (u - 16) * (blk[8 + pair_order(j)] as i8 as i32);
                        }
                        sum = (sc * d).mul_add(c as f32, sum);
                    }
                    checked += 1;
                    if sum.to_bits() == yv[pos * m + row].to_bits() {
                        exact += 1;
                    }
                }
                println!(
                    "  {proj} A8 nt{nt}r{rf}: med {med:.0} us min {mn:.0} us  ({:.1} TOPS on m_total)  fnv {h:016x} identical-to-first {identical}  exact CPU {exact}/{checked}",
                    live_ops / med / 1e6
                );
                times.push(((nt, rf), med));
                rows_json.push(serde_json::json!({"nt": nt, "rf": rf, "med_us": med, "min_us": mn, "fnv": format!("{h:016x}"), "identical_to_first": identical, "exact_cpu": [exact, checked]}));
                if !identical || exact != checked {
                    println!("  FAIL: {proj} nt{nt}r{rf} identity or CPU contract");
                    std::process::exit(1);
                }
            }
            let at = |e: (usize, usize)| {
                times
                    .iter()
                    .find(|x| x.0 == e)
                    .map(|x| x.1)
                    .unwrap_or(f64::NAN)
            };
            let (be, bt) =
                times
                    .iter()
                    .cloned()
                    .fold(((0, 0), f64::MAX), |b, x| if x.1 < b.1 { x } else { b });
            println!(
                "  {proj}: default nt{}r{} {:.0} us; best nt{}r{} {:.0} us",
                default.0,
                default.1,
                at(default),
                be.0,
                be.1,
                bt
            );
            results.push(serde_json::json!({"tokens": rows, "proj": proj, "m": m, "k": k, "m_total": m_total, "default": [default.0, default.1], "default_us": at(default), "entries": rows_json}));
        }
    }
    if !out_path.is_empty() {
        std::fs::write(
            out_path,
            serde_json::to_string_pretty(
                &serde_json::json!({"arch": "gfx1100", "results": results}),
            )
            .unwrap(),
        )
        .unwrap();
    }
}
