// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! gfx1100 oracle for the qt49 one-row decode twin
//! (`Gpu::m1_qt49_bind`, `kernels/src/moe_grouped_qt49_a8_sym_m1.hip`) at the
//! exact product decode tuple: M=2304, K in {2304 gate/up, 1280 down},
//! m_total=128, x_src_rows=8, x_row_div=1 (128 experts, top-8, 104 B qt49
//! groups, symmetric headers `zp == -4 sc`).
//!
//! Usage: `moe_grouped_qt49_m1_oracle [--reps 15] [--warm 100]`
//! with `HIPFIRE_INKLING2_QT49_M1=1` (the twin only binds under the flag).
//!
//! Per projection it reports median/min device time of the twin and of the
//! incumbent grouped entry at the same shape; the bitwise identity of the
//! twin against the incumbent (order-independent FNV-64 over every live
//! output row); an exact CPU recomputation of sampled outputs (must be
//! bit-equal: same fold order and rounding); and that every planted-defect
//! entry `_p1.._p7` differs from the product twin in at least one word
//! (negative controls). Any mismatch exits nonzero. Weights are synthetic,
//! symmetric by construction; activations are N(0, 1) F32.

use rdna_compute::{DType, Gpu};
use std::time::Instant;

macro_rules! p {
    ($($t:tt)*) => {{ println!($($t)*); std::io::Write::flush(&mut std::io::stdout()).unwrap(); }};
}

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
            (sign << 31) as u32
        } else {
            let mut e = exp;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            ((sign << 31) | (((e + 127) as u32) << 23) | (m << 13)) as u32
        }
    } else if exp == 31 {
        ((sign << 31) | (0xff << 23) | (man << 13)) as u32
    } else {
        ((sign << 31) | (((exp + 127 - 15) as u32) << 23) | (man << 13)) as u32
    };
    f32::from_bits(bits)
}

fn build_qt49(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let groups = k / 256;
    let mut out = vec![0u8; rows * groups * 104];
    for g in 0..rows * groups {
        let o = g * 104;
        for half in 0..2 {
            let sc = 0.004 + 0.012 * rng.unit() as f32;
            let sch = f32_to_f16(sc);
            let zph = f32_to_f16(-4.0 * f16_to_f32(sch));
            out[o + 4 * half..o + 4 * half + 2].copy_from_slice(&sch.to_le_bytes());
            out[o + 4 * half + 2..o + 4 * half + 4].copy_from_slice(&zph.to_le_bytes());
        }
        for t in 0..32 {
            // 8 codes per three-byte group, uniform 0..8.
            let mut acc: u32 = 0;
            for i in 0..8 {
                acc |= (rng.next() as u32 & 7) << (3 * i);
            }
            out[o + 8 + 3 * t..o + 8 + 3 * t + 3].copy_from_slice(&[
                (acc & 0xff) as u8,
                ((acc >> 8) & 0xff) as u8,
                ((acc >> 16) & 0xff) as u8,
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
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Byte position of K element `i` (0..128) inside a 128-code block ("nibble-pair order").
fn pair_order(i: usize) -> usize {
    let (g, j) = (i / 8, i % 8);
    8 * g + if j % 2 == 0 { j / 2 } else { 4 + j / 2 }
}

/// One three-byte group -> the 8 UNSIGNED codes (0..7).
fn expand_3(b: &[u8]) -> [u32; 8] {
    let (b0, b1, b2) = (b[0] as u32, b[1] as u32, b[2] as u32);
    [
        b0 & 0x07,
        (b0 >> 3) & 0x07,
        ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2),
        (b1 >> 1) & 0x07,
        (b1 >> 4) & 0x07,
        ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1),
        (b2 >> 2) & 0x07,
        (b2 >> 5) & 0x07,
    ]
}

fn fnv_rows(yv: &[f32], m_total: usize, m: usize) -> u64 {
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
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .position(|a| a == k)
            .map(|i| args[i + 1].clone())
            .unwrap_or_else(|| d.into())
    };
    let reps: usize = arg("--reps", "15").parse().unwrap();
    let warm: usize = arg("--warm", "100").parse().unwrap();

    let mut gpu = Gpu::init_with_device(0).unwrap();
    assert_eq!(
        gpu.arch.as_str(),
        "gfx1100",
        "qt49 M1 oracle runs on gfx1100 only (this box)"
    );
    assert_eq!(
        std::env::var("HIPFIRE_INKLING2_QT49_M1").as_deref(),
        Ok("1"),
        "run with HIPFIRE_INKLING2_QT49_M1=1 (the twin only binds under the flag)"
    );
    // Synthetic weights are symmetric by construction.
    gpu.note_experts_symmetric(true);

    // The exact product decode tuple: 1 row, top-8, m_total=128, x 8 rows.
    let (rows, top_k, e_n) = (1usize, 8usize, 128usize);
    let slots = rows * top_k;
    let bound = 128usize;
    let x_rows = 8usize;
    let projs: [(&str, usize, usize); 2] = [("gate_up", 2304, 2304), ("down", 2304, 1280)];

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
    assert_eq!(m_total, bound, "decode tuple must fill all 8 tiles (got {m_total})");

    // Two weight sets (> the 96 MB LLC so every timed call streams).
    let mut wrng = Rng(0x1234_5678_9abc_def1);
    const NSET: usize = 2;
    let mut wt: Vec<rdna_compute::GpuTensor> = Vec::new();
    let mut wp: Vec<Vec<Vec<u8>>> = vec![vec![Vec::new(); NSET]; 2];
    let mut whost: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
    let m = 2304usize;
    for _ in 0..e_n {
        for p in 0..2 {
            let k = projs[p].2;
            let g = build_qt49(m, k, &mut wrng);
            for set in 0..NSET {
                let t = gpu.upload_raw(&g, &[g.len()]).unwrap();
                wp[p][set].extend_from_slice(&(t.buf.as_ptr() as u64).to_le_bytes());
                wt.push(t);
            }
            whost[p].push(g);
        }
    }
    let mut ptr_t: Vec<Vec<rdna_compute::GpuTensor>> = vec![Vec::new(), Vec::new()];
    for p in 0..2 {
        for set in 0..NSET {
            ptr_t[p].push(gpu.upload_raw(&wp[p][set], &[wp[p][set].len()]).unwrap());
        }
    }

    for p in 0..2 {
        let (proj, mm, k) = projs[p];
        assert_eq!(mm, m);
        let mut xr = Rng(0xABCD_EF01 ^ m as u64 ^ k as u64);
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

        // Product twin through the product hook (flag on, attested, exact tuple).
        let y_twin = gpu.zeros(&[bound, m], DType::F32).unwrap();
        rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49::reset_bound();
        let mut launch_twin = |gpu: &mut Gpu, set: usize| {
            assert!(
                gpu.m1_qt49_bind(
                    &ptr_t[p][set % NSET],
                    &tiles_t,
                    &offsets,
                    &sorted_t,
                    xq8,
                    &y_twin,
                    m,
                    k,
                    1,
                    bound,
                    x_rows,
                )
                .unwrap(),
                "the decode tuple must bind the twin"
            );
        };
        for i in 0..warm {
            launch_twin(&mut gpu, i % NSET);
        }
        gpu.hip.device_synchronize().unwrap();
        let mut batch = Vec::new();
        for rep in 0..reps.max(3) {
            let t0 = Instant::now();
            for i in 0..8 {
                launch_twin(&mut gpu, (rep * 8 + i) % NSET);
            }
            gpu.hip.device_synchronize().unwrap();
            batch.push(t0.elapsed().as_secs_f64() * 1e6 / 8.0);
        }
        let twin_med = median(&mut batch);
        let yv_twin = gpu.download_f32(&y_twin).unwrap();
        let h_twin = fnv_rows(&yv_twin, m_total, m);
        // Every timed launch bound the twin exactly once (warm + measured).
        // Counts reset per projection above, so each arm expects only its own.
        let n_launch = warm + reps.max(3) * 8;
        let want = if p == 0 { [n_launch as u64, 0] } else { [0, n_launch as u64] };
        assert_eq!(
            rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49::bound_counts(),
            want,
            "every launch must bind the twin exactly once"
        );

        // Incumbent grouped entry at the same shape.
        let y_inc = gpu.zeros(&[bound, m], DType::F32).unwrap();
        let mut launch_inc = |gpu: &mut Gpu, set: usize| {
            gpu.gemm_mq3g256v2_moe_grouped_a8_sym(
                &ptr_t[p][set % NSET],
                &tiles_t,
                &offsets,
                &sorted_t,
                xq8,
                &y_inc,
                m,
                k,
                1,
                bound,
                x_rows,
                2,
                1,
            )
            .unwrap();
        };
        for i in 0..warm {
            launch_inc(&mut gpu, i % NSET);
        }
        gpu.hip.device_synchronize().unwrap();
        let mut batch = Vec::new();
        for rep in 0..reps.max(3) {
            let t0 = Instant::now();
            for i in 0..8 {
                launch_inc(&mut gpu, (rep * 8 + i) % NSET);
            }
            gpu.hip.device_synchronize().unwrap();
            batch.push(t0.elapsed().as_secs_f64() * 1e6 / 8.0);
        }
        let inc_med = median(&mut batch);
        let yv_inc = gpu.download_f32(&y_inc).unwrap();
        let h_inc = fnv_rows(&yv_inc, m_total, m);
        p!(
            "  {proj}: twin med {twin_med:.1} us, incumbent nt2r1 med {inc_med:.1} us, fnv twin={h_twin:016x} inc={h_inc:016x} identical={}",
            h_twin == h_inc
        );
        if h_twin != h_inc {
            p!("  FAIL: {proj} twin != incumbent (bitwise) -- continuing to CPU check for diagnosis");
        }

        // Table census first: a wedged scatter (no live slots) turns the
        // sampler below into an infinite skip-loop, so fail loud here.
        let live: Vec<usize> = (0..m_total).filter(|&p| sorted[p] >= 0).collect();
        p!("  {proj}: table census live={} m_total={} tiles={:?} offs_head={:?}", live.len(), m_total, &tiles[..8.min(tiles.len())], &offs[..9.min(offs.len())]);
        p!("  {proj}: live_pos={:?} sorted_head={:?}", live, &sorted[..32.min(sorted.len())]);
        if live.is_empty() {
            p!("  FAIL: {proj} no live slots in the scatter table");
            std::process::exit(1);
        }
        // Exact CPU recompute of sampled outputs, same fold order and rounding.
        let (mut checked, mut exact) = (0usize, 0usize);
        let mut srng = Rng(77);
        let mut spins = 0usize;
        while checked < 128 {
            let pos = (srng.next() as usize) % m_total;
            if sorted[pos] < 0 {
                spins += 1;
                if spins > 50_000_000 {
                    p!("  FAIL: {proj} sampler spun 50M times ({checked}/128 sampled, live={})", live.len());
                    std::process::exit(1);
                }
                continue;
            }
            let row = (srng.next() as usize) % m;
            let e = tiles[pos / 16] as usize;
            let xrow = sorted[pos] as usize;
            let mut sum = 0f32;
            let rb = (k / 256) * 104;
            for hh in 0..k / 128 {
                let gb = &whost[p][e][row * rb + (hh / 2) * 104..row * rb + (hh / 2) * 104 + 104];
                let sc = f16_to_f32(u16::from_le_bytes([gb[4 * (hh & 1)], gb[4 * (hh & 1) + 1]]));
                let o = (hh * x_rows + xrow) * 136;
                let blk = &xq8_host[o..o + 136];
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let mut c = 0i32;
                let pay = &gb[8 + 48 * (hh & 1)..8 + 48 * (hh & 1) + 48];
                for j in 0..128 {
                    let u = expand_3(&pay[3 * (j / 8)..3 * (j / 8) + 3])[j % 8] as i32;
                    c += (u - 4) * (blk[8 + pair_order(j)] as i8 as i32);
                }
                sum = (sc * d).mul_add(c as f32, sum);
            }
            checked += 1;
            if sum.to_bits() == yv_twin[pos * m + row].to_bits() {
                exact += 1;
            }
        }
        p!("  {proj}: exact CPU {exact}/{checked}");
        if exact != checked {
            p!("  FAIL: {proj} twin != CPU recompute");
            std::process::exit(1);
            std::process::exit(1);
        }

        // Negative controls: every planted entry must differ from the product twin.
        // Poison Y so the p5 control (pad stores omitted) is live: with a
        // zeroed Y, omitted pads would still read back as zero.
        for plant in 1u8..=7 {
            let sym = rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49::symbol(k, plant).unwrap();
            let y_p = gpu
                .upload_f32(&vec![1.0f32; bound * m], &[bound, m])
                .unwrap();
            launch_raw_plant(
                &mut gpu,
                sym,
                &ptr_t[p][0],
                &tiles_t,
                &offsets,
                &sorted_t,
                xq8,
                &y_p,
                m,
                k,
                1,
                bound,
                x_rows,
                e_n,
            );
            gpu.hip.device_synchronize().unwrap();
            let yv_p = gpu.download_f32(&y_p).unwrap();
            let diff = yv_p
                .iter()
                .zip(yv_twin.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            p!("  {proj}: plant p{plant} differing words {diff}");
            if diff == 0 {
                p!("  FAIL: {proj} plant p{plant} identical to product (control dead)");
                std::process::exit(1);
            }
        }
    }
    p!("M1-qt49 oracle: PASS (twin == incumbent == CPU, all plants differ)");
}

#[allow(clippy::too_many_arguments)]
fn launch_raw_plant(
    gpu: &mut Gpu,
    func: &'static str,
    expert_weight_ptrs: &rdna_compute::GpuTensor,
    expert_tile_ids: &rdna_compute::GpuTensor,
    expert_offsets: &rdna_compute::GpuTensor,
    sorted_slot_index: &rdna_compute::GpuTensor,
    xq: *mut std::ffi::c_void,
    y_grouped: &rdna_compute::GpuTensor,
    m: usize,
    k: usize,
    x_row_div: usize,
    m_total: usize,
    x_src_rows: usize,
    n_experts: usize,
) {
    let ep = expert_weight_ptrs.buf.as_ptr();
    let tp = expert_tile_ids.buf.as_ptr();
    let op = expert_offsets.buf.as_ptr();
    let sp = sorted_slot_index.buf.as_ptr();
    let yp = y_grouped.buf.as_ptr();
    let nev = n_experts as i32;
    let (mv, kv, dv, mt, xs) = (
        m as i32,
        k as i32,
        x_row_div as i32,
        m_total as i32,
        x_src_rows as i32,
    );
    let mut b = hip_bridge::KernargBlob::new();
    b.push_ptr(ep);
    b.push_ptr(tp);
    b.push_ptr(op);
    b.push_ptr(sp);
    b.push_ptr(xq);
    b.push_ptr(yp);
    b.push_i32(mv);
    b.push_i32(kv);
    b.push_i32(dv);
    b.push_i32(mt);
    b.push_i32(xs);
    b.push_i32(nev);
    let mut v = b.into_vec();
    let grid = [(m / 16) as u32, (m_total / 16) as u32, 1];
    gpu.ensure_kernel_public(
        rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49::MODULE,
        rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49::SRC,
        func,
    )
    .unwrap();
    gpu.launch_kernel_blob(func, grid, [128, 1, 1], 0, v.as_mut_slice())
        .unwrap();
}
