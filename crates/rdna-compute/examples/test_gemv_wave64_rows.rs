// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Row-coverage check for the 2-rows-per-block GEMV routes (HIPF-1577).
//!
//! The wave64 kernels map `warp_id = tid >> 5` to the two rows of a block.
//! A 32-thread launch leaves every odd row unwritten. This example runs each
//! affected public entry point at odd M against a CPU reference and exits 1
//! on any mismatch:
//!   gemv_hfq{4,5,6}g256_residual,
//!   gemv_hfq4g256_moe_gate_up_k8_indexed_batched,
//!   gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched.
//! It is arch-neutral; the wave64 routes are taken on gfx906/gfx908/gfx94x.
//!
//! Usage: cargo run --release -p rdna-compute --features lab --example test_gemv_wave64_rows

use rdna_compute::{DType, Gpu, GpuTensor};

/// HFQ{bits}-G256 rows: per group [f32 scale][f32 zp][32 * bits data bytes].
fn synth(m: usize, k: usize, bits: usize, seed: u64) -> Vec<u8> {
    let gb = 8 + 32 * bits;
    let mut s = seed;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut out = vec![0u8; m * (k / 256) * gb];
    for g in out.chunks_mut(gb) {
        let sc = 0.01 + (next() % 1000) as f32 * 1e-5;
        let zp = -((next() % 1000) as f32) * 1e-4;
        g[..4].copy_from_slice(&sc.to_le_bytes());
        g[4..8].copy_from_slice(&zp.to_le_bytes());
        for b in &mut g[8..] {
            *b = next() as u8;
        }
    }
    out
}

/// Row `row` dequantized: weight j of a group is bits [j*bits, (j+1)*bits)
/// of the group's data bytes, LSB first (the unpack of all three kernels).
fn dequant_row(a: &[u8], row: usize, k: usize, bits: usize) -> Vec<f32> {
    let gb = 8 + 32 * bits;
    let groups = k / 256;
    let mut w = Vec::with_capacity(k);
    for g in 0..groups {
        let gp = &a[(row * groups + g) * gb..][..gb];
        let sc = f32::from_le_bytes(gp[..4].try_into().unwrap());
        let zp = f32::from_le_bytes(gp[4..8].try_into().unwrap());
        let data = &gp[8..];
        for j in 0..256 {
            let mut q = 0u32;
            for bit in 0..bits {
                let p = j * bits + bit;
                q |= (((data[p / 8] >> (p % 8)) & 1) as u32) << bit;
            }
            w.push(sc * q as f32 + zp);
        }
    }
    w
}

fn dot(w: &[f32], x: &[f32]) -> (f64, f64) {
    w.iter().zip(x).fold((0.0, 0.0), |(s, a), (&w, &x)| {
        let p = w as f64 * x as f64;
        (s + p, a + p.abs())
    })
}

fn vec_f32(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            (((i as u64 ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / 16_777_216.0)
                - 0.5
        })
        .collect()
}

fn raw(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let t = gpu.alloc_tensor(&[bytes.len()], DType::Raw).unwrap();
    gpu.hip.memcpy_htod(&t.buf, bytes).unwrap();
    t
}

/// Compare GPU output with (expected, sum |w*x|); returns the mismatch count.
fn check(name: &str, got: &[f32], want: &[(f64, f64)]) -> usize {
    let mut bad = 0;
    for (i, (&g, &(e, mag))) in got.iter().zip(want).enumerate() {
        if (g as f64 - e).abs() > 1e-4 * mag + 1e-5 {
            if bad < 4 {
                eprintln!("  {name}: row {i} got {g} want {e}");
            }
            bad += 1;
        }
    }
    eprintln!("{name}: {} rows, {bad} mismatches", want.len());
    bad
}

fn main() {
    let mut gpu = Gpu::init().expect("gpu init");
    eprintln!("arch: {}", gpu.arch);
    let mut bad = 0;

    // Odd M: the last block owns one row. K = 5 groups: one quad + a tail.
    let (m, k) = (257usize, 1280usize);
    let x = vec_f32(k, 1);
    let y0 = vec_f32(m, 2);
    for bits in [4usize, 5, 6] {
        let a = synth(m, k, bits, 0xC0DE + bits as u64);
        let a_t = gpu.upload_raw(&a, &[a.len()]).unwrap();
        let x_t = gpu.upload_f32(&x, &[k]).unwrap();
        let y_t = gpu.upload_f32(&y0, &[m]).unwrap();
        match bits {
            4 => gpu.gemv_hfq4g256_residual(&a_t, &x_t, &y_t, m, k),
            5 => gpu.gemv_hfq5g256_residual(&a_t, &x_t, &y_t, m, k),
            _ => gpu.gemv_hfq6g256_residual(&a_t, &x_t, &y_t, m, k),
        }
        .unwrap();
        let want: Vec<_> = (0..m)
            .map(|r| {
                let (s, mag) = dot(&dequant_row(&a, r, k, bits), &x);
                (s + y0[r] as f64, mag + (y0[r] as f64).abs())
            })
            .collect();
        bad += check(
            &format!("gemv_hfq{bits}g256_residual"),
            &gpu.download_f32(&y_t).unwrap(),
            &want,
        );
    }

    // Batched indexed MoE: N tokens x K_TOP experts. gate_up M is even
    // (gate rows then up rows) with odd MI; down M is odd.
    let (n, k_top, n_exp, k) = (3usize, 2usize, 4usize, 512usize);
    let topk: Vec<i32> = vec![0, 3, 2, 1, 3, 0];
    let topk_w = vec_f32(n * k_top, 3);
    let topk_bytes: Vec<u8> = topk.iter().flat_map(|v| v.to_le_bytes()).collect();
    let topk_t = raw(&mut gpu, &topk_bytes);
    let topk_w_t = gpu.upload_f32(&topk_w, &[n * k_top]).unwrap();

    let experts = |m: usize, seed: u64| -> Vec<Vec<u8>> {
        (0..n_exp)
            .map(|e| synth(m, k, 4, seed + e as u64))
            .collect()
    };
    let ptr_table = |gpu: &mut Gpu, ex: &[Vec<u8>]| -> (Vec<GpuTensor>, GpuTensor) {
        let bufs: Vec<GpuTensor> = ex.iter().map(|e| raw(gpu, e)).collect();
        let ptrs: Vec<u8> = bufs
            .iter()
            .flat_map(|t| (t.buf.as_ptr() as u64).to_le_bytes())
            .collect();
        let table = raw(gpu, &ptrs);
        (bufs, table)
    };

    let m_gu = 258usize;
    let mi = m_gu / 2;
    let ex_gu = experts(m_gu, 0x6A7E);
    let (_keep_gu, ptrs_gu) = ptr_table(&mut gpu, &ex_gu);
    let x_b = vec_f32(n * k, 4);
    let x_b_t = gpu.upload_f32(&x_b, &[n * k]).unwrap();
    let gate_t = gpu.alloc_tensor(&[n * k_top * mi], DType::F32).unwrap();
    let up_t = gpu.alloc_tensor(&[n * k_top * mi], DType::F32).unwrap();
    gpu.gemv_hfq4g256_moe_gate_up_k8_indexed_batched(
        &ptrs_gu, &topk_t, &x_b_t, &gate_t, &up_t, m_gu, k, k_top, n,
    )
    .unwrap();
    let mut want_gate = Vec::new();
    let mut want_up = Vec::new();
    for b in 0..n {
        for r in 0..k_top {
            let e = &ex_gu[topk[b * k_top + r] as usize];
            for row in 0..m_gu {
                let v = dot(&dequant_row(e, row, k, 4), &x_b[b * k..][..k]);
                if row < mi {
                    want_gate.push(v)
                } else {
                    want_up.push(v)
                }
            }
        }
    }
    bad += check(
        "moe_gate_up_batched gate",
        &gpu.download_f32(&gate_t).unwrap(),
        &want_gate,
    );
    bad += check(
        "moe_gate_up_batched up",
        &gpu.download_f32(&up_t).unwrap(),
        &want_up,
    );

    let m_dn = 257usize;
    let ex_dn = experts(m_dn, 0xD0E5);
    let (_keep_dn, ptrs_dn) = ptr_table(&mut gpu, &ex_dn);
    let rot = vec_f32(n * k_top * k, 5);
    let rot_t = gpu.upload_f32(&rot, &[n * k_top * k]).unwrap();
    let res0 = vec_f32(n * m_dn, 6);
    let res_t = gpu.upload_f32(&res0, &[n * m_dn]).unwrap();
    gpu.gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched(
        &ptrs_dn, &topk_t, &topk_w_t, &rot_t, &res_t, m_dn, k, k_top, n,
    )
    .unwrap();
    let mut want_dn = Vec::new();
    for b in 0..n {
        for row in 0..m_dn {
            let (mut s, mut mag) = (res0[b * m_dn + row] as f64, 0.0);
            mag += s.abs();
            for r in 0..k_top {
                let e = &ex_dn[topk[b * k_top + r] as usize];
                let (d, a) = dot(&dequant_row(e, row, k, 4), &rot[(b * k_top + r) * k..][..k]);
                let w = topk_w[b * k_top + r] as f64;
                s += w * d;
                mag += w.abs() * a;
            }
            want_dn.push((s, mag));
        }
    }
    bad += check(
        "moe_down_residual_batched",
        &gpu.download_f32(&res_t).unwrap(),
        &want_dn,
    );

    if bad > 0 {
        eprintln!("FAIL: {bad} mismatched rows");
        std::process::exit(1);
    }
    eprintln!("PASS");
}
