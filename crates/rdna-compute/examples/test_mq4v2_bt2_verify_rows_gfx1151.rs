// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// HIPF-1670 BT2 verify-row parity on exact gfx1151 — the multi-lane DFlash
// verify trunk gate (block-16 target).
//
// A speculative-verify chunk of 17..=32 rows on gfx1151 falls to the base
// one-tile MQ4V2 projection kernels (X-LDS admits only <=16 rows, the
// production weight-reuse BT rows start at 96), so every 16-row batch tile
// re-reads the weights. The HIPF-1670 BT2 policy (default on since its
// admission; opt-out HIPFIRE_MQ4V2_GFX1151_BT2=0) takes the byte-identical
// BT2 kernels — one weight pass, two 16-row tiles, no wasted compute — at
// those rows; 33..=95 rows keep the base route and >=96 keeps the production
// policy. This harness sets HIPFIRE_MQ4V2_GFX1151_BT2=1 before Gpu::init so
// the once-read policy is on even under an opt-out environment.
//
// For every projection family (qkvza, qkv, gate_up, residual) and every
// N in {17, 32, 48, 63} this harness proves, on the real production
// launchers:
//   a) base   — the launcher with capture_mode forced (capture/replay keep
//      the historical base launch contract) vs
//   b) bt2    — the launcher with the BT2 policy on (BT2 at 17..=32; the
//      unchanged production/base route at 48/63, which also proves the policy
//      does not leak past its row window)
//      are raw-f32 BIT-EQUAL on every output element (to_bits), with NaN
//      sentinels proving no unwritten tail; and
//   c) bt2 rows 0..16 equal the singleton verify route (the production
//      launcher at N=16, which takes X-LDS) row for row — the issue's
//      "each lane byte-equal to its singleton verify" requirement.
// The small-shape panels report host launch-call latency only; the
// realistic-27B section repeats the parity checks at the production
// projection shapes and reports true wall-clock timings (launch +
// device_synchronize, min-of-3 after 2 warmups) of the singleton-16 route
// vs base vs bt2 per N — the kernel-level bound; the served win is the
// engine_loop_ab --conc gate.
//
// On any other arch the harness SKIPs cleanly (exit 0, no GPU work).
//
// Run under the halo gfx1151 lock (lab-gated example):
//   cargo run -p rdna-compute --release --features lab --example test_mq4v2_bt2_verify_rows_gfx1151

use rdna_compute::kv_slots::half_from_f32;
use rdna_compute::{DType, Gpu};

const GROUP: usize = 256;
const HALF: usize = 128;
const GROUP_BYTES: usize = 136;

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let mut exp = ((bits >> 10) & 0x1f) as u32;
    let mut mant = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 127 - 15 + 1;
            while mant & 0x0400 == 0 {
                mant <<= 1;
                exp -= 1;
            }
            sign | (exp << 23) | ((mant & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

fn prng(i: usize, salt: u32) -> f32 {
    let x = (i as u32)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(salt.wrapping_mul(0x85EB_CA6B));
    let x = x ^ (x >> 15);
    let x = x.wrapping_mul(0x2545_F491);
    let x = x ^ (x >> 13);
    (x >> 8) as f32 / (1u32 << 24) as f32
}

fn build_disjoint_halves_seeded(m: usize, k: usize, seed: u32) -> Vec<f32> {
    let mut w = vec![0.0f32; m * k];
    for r in 0..m {
        for g in 0..(k / GROUP) {
            let base = r * k + g * GROUP;
            let salt = (r * 7919 + g * 104_729) as u32 ^ seed;
            for i in 0..HALF {
                w[base + i] = prng(i, salt) * 2.0 - 1.0;
            }
            for i in HALF..GROUP {
                w[base + i] = 96.0 + prng(i, salt ^ 0xA5A5_A5A5) * 64.0;
            }
        }
    }
    w
}

fn pack_mq4g256v2(w: &[f32], m: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % GROUP, 0, "k must be multiple of 256");
    assert_eq!(w.len(), m * k);
    let gpr = k / GROUP;
    let mut blob = vec![0u8; m * gpr * GROUP_BYTES];
    for r in 0..m {
        for g in 0..gpr {
            let src = r * k + g * GROUP;
            let dst = (r * gpr + g) * GROUP_BYTES;
            let mut codes = [0u8; GROUP];
            for h in 0..2 {
                let off = h * HALF;
                let slice = &w[src + off..src + off + HALF];
                let lo = slice.iter().cloned().fold(f32::INFINITY, f32::min);
                let hi = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let step = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
                let s_bits = if hi == lo { 0u16 } else { half_from_f32(step) };
                let z_bits = half_from_f32(lo);
                blob[dst + h * 4..dst + h * 4 + 2].copy_from_slice(&s_bits.to_le_bytes());
                blob[dst + h * 4 + 2..dst + h * 4 + 4].copy_from_slice(&z_bits.to_le_bytes());
                let s_rt = f16_to_f32(s_bits);
                let z_rt = f16_to_f32(z_bits);
                if s_rt == 0.0 {
                    continue;
                }
                let inv = 1.0 / s_rt;
                for i in 0..HALF {
                    let q = ((slice[i] - z_rt) * inv + 0.5).floor().clamp(0.0, 15.0);
                    codes[off + i] = q as u8;
                }
            }
            for i in 0..HALF {
                let lo_q = codes[2 * i] & 0xF;
                let hi_q = codes[2 * i + 1] & 0xF;
                blob[dst + 8 + i] = lo_q | (hi_q << 4);
            }
        }
    }
    blob
}

fn is_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn variance(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mean = v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
    v.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / v.len() as f64
}

/// Deterministic F32 activation panel, distinct rows (signed zeros and
/// alternating signs included via the prng).
fn build_x(n: usize, k: usize, seed: u32) -> Vec<f32> {
    (0..n * k).map(|i| prng(i, seed) * 2.0 - 1.0).collect()
}

fn htod_f32(gpu: &mut Gpu, buf: &rdna_compute::GpuTensor, host: &[f32]) {
    gpu.hip
        .memcpy_htod(&buf.buf, unsafe {
            std::slice::from_raw_parts(host.as_ptr() as *const u8, host.len() * 4)
        })
        .expect("htod");
}

fn upload_f32(gpu: &mut Gpu, host: &[f32]) -> rdna_compute::GpuTensor {
    let t = gpu
        .alloc_tensor(&[host.len()], DType::F32)
        .expect("alloc x");
    htod_f32(gpu, &t, host);
    gpu.hip.device_synchronize().expect("sync x");
    t
}

fn sentinel_fill(gpu: &mut Gpu, buf: &rdna_compute::GpuTensor, len: usize, sen: f32) {
    let host = vec![sen; len];
    htod_f32(gpu, buf, &host);
    gpu.hip.device_synchronize().expect("sync sentinel");
}

fn bit_equal(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let bad = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(bad, 0, "{what}: {bad} elements differ bitwise");
}

fn no_sentinel(v: &[f32], sen: f32, what: &str) {
    let cnt = v.iter().filter(|x| x.to_bits() == sen.to_bits()).count();
    assert_eq!(
        cnt, 0,
        "{what}: {cnt} sentinel NaNs remain (unwritten tail)"
    );
    assert!(is_finite(v), "{what}: not finite");
    assert!(variance(v) > 1e-12, "{what}: degenerate");
}

fn main() {
    // HIPF-1670 BT2 policy, set before Gpu::init so the once-read policy
    // flag is on for every launch below even under an opt-out environment
    // (default on in production since the HIPF-1670 admission).
    std::env::set_var("HIPFIRE_MQ4V2_GFX1151_BT2", "1");
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no GPU ({e})");
            return;
        }
    };
    let arch = gpu.arch.clone();
    if !(gpu.arch_caps.is_gfx1151() && arch == "gfx1151") {
        eprintln!("SKIP: arch {arch} is not exact gfx1151 — harness requires gfx1151 only");
        return;
    }
    if gpu.active_capture.is_some() {
        eprintln!("SKIP: active_capture is Some — harness requires no capture");
        return;
    }
    eprintln!("arch {arch} confirmed exact gfx1151 — running HIPF-1670 verify-row BT parity");

    let k: usize = 512;
    let ns = [17usize, 32, 48, 63];
    let sen = f32::from_bits(0x7FC0_00D5);

    // ---- qkvza (DeltaNet input projection) ----
    {
        let (qkv_m, z_m, beta_m, alpha_m) = (40usize, 28, 36, 16);
        let total_m = qkv_m + z_m + beta_m + alpha_m;
        let w = [
            build_disjoint_halves_seeded(qkv_m, k, 0x1111_2222),
            build_disjoint_halves_seeded(z_m, k, 0x3333_4444),
            build_disjoint_halves_seeded(beta_m, k, 0x5555_6666),
            build_disjoint_halves_seeded(alpha_m, k, 0x7777_8888),
        ];
        let ms = [qkv_m, z_m, beta_m, alpha_m];
        let blobs: Vec<Vec<u8>> = w
            .iter()
            .zip(ms.iter())
            .map(|(w, &m)| pack_mq4g256v2(w, m, k))
            .collect();
        let d_w: Vec<_> = blobs
            .iter()
            .map(|b| gpu.upload_raw(b, &[b.len()]).expect("upload w"))
            .collect();
        eprintln!("qkvza total_m={total_m} K={k}");

        // Singleton reference: production launcher at N=16 (X-LDS route).
        let n16 = 16usize;
        let x16 = build_x(n16, k, 0xABCD_0002);
        let d_x16 = upload_f32(&mut gpu, &x16);
        let y16: Vec<_> = ms
            .iter()
            .map(|&m| gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16"))
            .collect();
        for (buf, &m) in y16.iter().zip(ms.iter()) {
            sentinel_fill(&mut gpu, buf, n16 * m, sen);
        }
        gpu.gemm_qkvza_mq4g256v2_wmma(
            &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x16, &y16[0], &y16[1], &y16[2], &y16[3], qkv_m,
            z_m, beta_m, alpha_m, k, n16,
        )
        .expect("singleton N=16 launch");
        gpu.hip.device_synchronize().expect("sync y16");
        let y16h: Vec<Vec<f32>> = y16
            .iter()
            .map(|b| gpu.download_f32(b).expect("dl y16"))
            .collect();
        for (h, &m) in y16h.iter().zip(ms.iter()) {
            no_sentinel(h, sen, "qkvza singleton N=16");
            assert_eq!(h.len(), n16 * m);
        }

        for &n in &ns {
            let x = build_x(n, k, 0xABCD_0002);
            let d_x = upload_f32(&mut gpu, &x);
            // (a) base-forced reference at N.
            let y_ref: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref"))
                .collect();
            for (buf, &m) in y_ref.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n * m, sen);
            }
            let saved = gpu.graphs.capture_mode;
            gpu.graphs.capture_mode = true;
            let t0 = std::time::Instant::now();
            gpu.gemm_qkvza_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x, &y_ref[0], &y_ref[1], &y_ref[2],
                &y_ref[3], qkv_m, z_m, beta_m, alpha_m, k, n,
            )
            .expect("base launch");
            let base_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.graphs.capture_mode = saved;
            gpu.hip.device_synchronize().expect("sync ref");
            // (b) bt2 candidate at N.
            let y_cand: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand"))
                .collect();
            for (buf, &m) in y_cand.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n * m, sen);
            }
            let t0 = std::time::Instant::now();
            gpu.gemm_qkvza_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x, &y_cand[0], &y_cand[1], &y_cand[2],
                &y_cand[3], qkv_m, z_m, beta_m, alpha_m, k, n,
            )
            .expect("bt2 launch");
            let bt2_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.hip.device_synchronize().expect("sync cand");

            for i in 0..4 {
                let href = gpu.download_f32(&y_ref[i]).expect("dl ref");
                let hcand = gpu.download_f32(&y_cand[i]).expect("dl cand");
                no_sentinel(&href, sen, &format!("qkvza base N={n} proj{i}"));
                no_sentinel(&hcand, sen, &format!("qkvza bt2 N={n} proj{i}"));
                bit_equal(&href, &hcand, &format!("qkvza base-vs-bt2 N={n} proj{i}"));
                // (c) bt2 rows 0..16 == singleton verify rows 0..16.
                let m = ms[i];
                let row_bytes = m;
                bit_equal(
                    &hcand[..16 * row_bytes],
                    &y16h[i][..16 * row_bytes],
                    &format!("qkvza bt2-vs-singleton N={n} proj{i}"),
                );
            }
            eprintln!(
                "qkvza N={n}: base {base_us:.1} us vs bt2 {bt2_us:.1} us — bit-equal, singleton-equal"
            );
        }
    }

    // ---- qkv (FullAttention input projection) ----
    {
        let (q_m, k_m, v_m) = (40usize, 28, 36);
        let ms = [q_m, k_m, v_m];
        let w = [
            build_disjoint_halves_seeded(q_m, k, 0x2222_1111),
            build_disjoint_halves_seeded(k_m, k, 0x4444_3333),
            build_disjoint_halves_seeded(v_m, k, 0x6666_5555),
        ];
        let blobs: Vec<Vec<u8>> = w
            .iter()
            .zip(ms.iter())
            .map(|(w, &m)| pack_mq4g256v2(w, m, k))
            .collect();
        let d_w: Vec<_> = blobs
            .iter()
            .map(|b| gpu.upload_raw(b, &[b.len()]).expect("upload w"))
            .collect();
        eprintln!("qkv q_m={q_m} k_m={k_m} v_m={v_m} K={k}");

        let n16 = 16usize;
        let x16 = build_x(n16, k, 0xABCD_0004);
        let d_x16 = upload_f32(&mut gpu, &x16);
        let y16: Vec<_> = ms
            .iter()
            .map(|&m| gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16"))
            .collect();
        for (buf, &m) in y16.iter().zip(ms.iter()) {
            sentinel_fill(&mut gpu, buf, n16 * m, sen);
        }
        gpu.gemm_qkv_mq4g256v2_wmma(
            &d_w[0], &d_w[1], &d_w[2], &d_x16, &y16[0], &y16[1], &y16[2], q_m, k_m, v_m, k, n16,
        )
        .expect("singleton N=16 launch");
        gpu.hip.device_synchronize().expect("sync y16");
        let y16h: Vec<Vec<f32>> = y16
            .iter()
            .map(|b| gpu.download_f32(b).expect("dl y16"))
            .collect();
        for (h, &m) in y16h.iter().zip(ms.iter()) {
            no_sentinel(h, sen, "qkv singleton N=16");
            assert_eq!(h.len(), n16 * m);
        }

        for &n in &ns {
            let x = build_x(n, k, 0xABCD_0004);
            let d_x = upload_f32(&mut gpu, &x);
            let y_ref: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref"))
                .collect();
            for (buf, &m) in y_ref.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n * m, sen);
            }
            let saved = gpu.graphs.capture_mode;
            gpu.graphs.capture_mode = true;
            let t0 = std::time::Instant::now();
            gpu.gemm_qkv_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_w[2], &d_x, &y_ref[0], &y_ref[1], &y_ref[2], q_m, k_m, v_m, k,
                n,
            )
            .expect("base launch");
            let base_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.graphs.capture_mode = saved;
            gpu.hip.device_synchronize().expect("sync ref");

            let y_cand: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand"))
                .collect();
            for (buf, &m) in y_cand.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n * m, sen);
            }
            let t0 = std::time::Instant::now();
            gpu.gemm_qkv_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_w[2], &d_x, &y_cand[0], &y_cand[1], &y_cand[2], q_m, k_m, v_m,
                k, n,
            )
            .expect("bt2 launch");
            let bt2_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.hip.device_synchronize().expect("sync cand");

            for i in 0..3 {
                let href = gpu.download_f32(&y_ref[i]).expect("dl ref");
                let hcand = gpu.download_f32(&y_cand[i]).expect("dl cand");
                no_sentinel(&href, sen, &format!("qkv base N={n} proj{i}"));
                no_sentinel(&hcand, sen, &format!("qkv bt2 N={n} proj{i}"));
                bit_equal(&href, &hcand, &format!("qkv base-vs-bt2 N={n} proj{i}"));
                let m = ms[i];
                bit_equal(
                    &hcand[..16 * m],
                    &y16h[i][..16 * m],
                    &format!("qkv bt2-vs-singleton N={n} proj{i}"),
                );
            }
            eprintln!(
                "qkv N={n}: base {base_us:.1} us vs bt2 {bt2_us:.1} us — bit-equal, singleton-equal"
            );
        }
    }

    // ---- gate_up (FFN gate/up) ----
    {
        let (gate_m, up_m) = (44usize, 36);
        let ms = [gate_m, up_m];
        let w = [
            build_disjoint_halves_seeded(gate_m, k, 0x7777_2222),
            build_disjoint_halves_seeded(up_m, k, 0x8888_3333),
        ];
        let blobs: Vec<Vec<u8>> = w
            .iter()
            .zip(ms.iter())
            .map(|(w, &m)| pack_mq4g256v2(w, m, k))
            .collect();
        let d_w: Vec<_> = blobs
            .iter()
            .map(|b| gpu.upload_raw(b, &[b.len()]).expect("upload w"))
            .collect();
        eprintln!("gate_up gate_m={gate_m} up_m={up_m} K={k}");

        let n16 = 16usize;
        let x16 = build_x(n16, k, 0xABCD_0006);
        let d_x16 = upload_f32(&mut gpu, &x16);
        let y16: Vec<_> = ms
            .iter()
            .map(|&m| gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16"))
            .collect();
        for (buf, &m) in y16.iter().zip(ms.iter()) {
            sentinel_fill(&mut gpu, buf, n16 * m, sen);
        }
        gpu.gemm_gate_up_mq4g256v2_wmma(
            &d_w[0], &d_w[1], &d_x16, &y16[0], &y16[1], gate_m, up_m, k, n16,
        )
        .expect("singleton N=16 launch");
        gpu.hip.device_synchronize().expect("sync y16");
        let y16h: Vec<Vec<f32>> = y16
            .iter()
            .map(|b| gpu.download_f32(b).expect("dl y16"))
            .collect();
        for (h, &m) in y16h.iter().zip(ms.iter()) {
            no_sentinel(h, sen, "gate_up singleton N=16");
            assert_eq!(h.len(), n16 * m);
        }

        for &n in &ns {
            let x = build_x(n, k, 0xABCD_0006);
            let d_x = upload_f32(&mut gpu, &x);
            let y_ref: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref"))
                .collect();
            for (buf, &m) in y_ref.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n * m, sen);
            }
            let saved = gpu.graphs.capture_mode;
            gpu.graphs.capture_mode = true;
            let t0 = std::time::Instant::now();
            gpu.gemm_gate_up_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_x, &y_ref[0], &y_ref[1], gate_m, up_m, k, n,
            )
            .expect("base launch");
            let base_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.graphs.capture_mode = saved;
            gpu.hip.device_synchronize().expect("sync ref");

            let y_cand: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand"))
                .collect();
            for (buf, &m) in y_cand.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n * m, sen);
            }
            let t0 = std::time::Instant::now();
            gpu.gemm_gate_up_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_x, &y_cand[0], &y_cand[1], gate_m, up_m, k, n,
            )
            .expect("bt2 launch");
            let bt2_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.hip.device_synchronize().expect("sync cand");

            for i in 0..2 {
                let href = gpu.download_f32(&y_ref[i]).expect("dl ref");
                let hcand = gpu.download_f32(&y_cand[i]).expect("dl cand");
                no_sentinel(&href, sen, &format!("gate_up base N={n} proj{i}"));
                no_sentinel(&hcand, sen, &format!("gate_up bt2 N={n} proj{i}"));
                bit_equal(&href, &hcand, &format!("gate_up base-vs-bt2 N={n} proj{i}"));
                let m = ms[i];
                bit_equal(
                    &hcand[..16 * m],
                    &y16h[i][..16 * m],
                    &format!("gate_up bt2-vs-singleton N={n} proj{i}"),
                );
            }
            eprintln!(
                "gate_up N={n}: base {base_us:.1} us vs bt2 {bt2_us:.1} us — bit-equal, singleton-equal"
            );
        }
    }

    // ---- residual (out projection / FFN down; Y += W@X accumulate) ----
    {
        let m = 40usize;
        let w = build_disjoint_halves_seeded(m, k, 0x9999_4444);
        let blob = pack_mq4g256v2(&w, m, k);
        let d_w = gpu.upload_raw(&blob, &[blob.len()]).expect("upload w");
        eprintln!("residual m={m} K={k} (accumulate epilogue)");

        let n16 = 16usize;
        let x16 = build_x(n16, k, 0xABCD_0008);
        let d_x16 = upload_f32(&mut gpu, &x16);
        let y16_init: Vec<f32> = (0..n16 * m).map(|i| prng(i, 0x5151) * 0.5).collect();
        let d_y16 = gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16");
        htod_f32(&mut gpu, &d_y16, &y16_init);
        gpu.hip.device_synchronize().expect("sync y16 init");
        gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x16, &d_y16, m, k, n16)
            .expect("singleton N=16 launch");
        gpu.hip.device_synchronize().expect("sync y16");
        let y16h = gpu.download_f32(&d_y16).expect("dl y16");
        assert!(is_finite(&y16h), "residual singleton N=16 not finite");

        for &n in &ns {
            let x = build_x(n, k, 0xABCD_0008);
            let d_x = upload_f32(&mut gpu, &x);
            let y_init: Vec<f32> = (0..n * m).map(|i| prng(i, 0x5151) * 0.5).collect();
            // (a) base-forced.
            let d_y_ref = gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref");
            htod_f32(&mut gpu, &d_y_ref, &y_init);
            gpu.hip.device_synchronize().expect("sync ref init");
            let saved = gpu.graphs.capture_mode;
            gpu.graphs.capture_mode = true;
            let t0 = std::time::Instant::now();
            gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x, &d_y_ref, m, k, n)
                .expect("base launch");
            let base_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.graphs.capture_mode = saved;
            gpu.hip.device_synchronize().expect("sync ref");
            // (b) bt2.
            let d_y_cand = gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand");
            htod_f32(&mut gpu, &d_y_cand, &y_init);
            gpu.hip.device_synchronize().expect("sync cand init");
            let t0 = std::time::Instant::now();
            gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x, &d_y_cand, m, k, n)
                .expect("bt2 launch");
            let bt2_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.hip.device_synchronize().expect("sync cand");

            let href = gpu.download_f32(&d_y_ref).expect("dl ref");
            let hcand = gpu.download_f32(&d_y_cand).expect("dl cand");
            assert!(
                is_finite(&href) && is_finite(&hcand),
                "residual N={n} not finite"
            );
            bit_equal(&href, &hcand, &format!("residual base-vs-bt2 N={n}"));
            // (c) rows 0..16 vs the singleton verify (same y_init prefix).
            let y16_init_prefix = &y16_init[..16 * m];
            let y_init_prefix = &y_init[..16 * m];
            assert_eq!(
                y16_init_prefix, y_init_prefix,
                "residual y_init prefix mismatch"
            );
            bit_equal(
                &hcand[..16 * m],
                &y16h[..16 * m],
                &format!("residual bt2-vs-singleton N={n}"),
            );
            eprintln!(
                "residual N={n}: base {base_us:.1} us vs bt2 {bt2_us:.1} us — bit-equal, singleton-equal"
            );
        }
    }

    // ---- realistic 27B shapes: real-shape parity + wall-clock route timings ----
    // Shapes from the production 27B draft config (config_27b in
    // crates/hipfire-arch-qwen35/src/mtp_spec.rs): dim 5120, 48 LA + 16 FA
    // layers; LA qkvza = qkv 10240 + z 6144 + beta/alpha 48 (the mtp_spec
    // tape arithmetic: "qkv 10240 + 2 x 48 heads", v_dim 6144); FA qkv =
    // 24x256 q + 2x 4x256 k/v = 6144/1024/1024; dense FFN hidden 17408.
    // Residual runs at the FFN-down shape (m 5120, k 17408). Timings are
    // min-of-3 wall clock around launch + device_synchronize after 2 warmup
    // launches; base is forced with capture_mode exactly as above.
    macro_rules! time_ms {
        ($gpu:ident, $launch:expr, $reps:expr) => {{
            for _ in 0..2 {
                $launch;
            }
            $gpu.hip.device_synchronize().expect("sync warmup");
            let mut best = f64::MAX;
            for _ in 0..$reps {
                let t0 = std::time::Instant::now();
                $launch;
                $gpu.hip.device_synchronize().expect("sync rep");
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                if dt < best {
                    best = dt;
                }
            }
            best
        }};
    }
    {
        let k = 5120usize;
        let ns27 = [17usize, 32, 48, 63];

        // -- qkvza (LA input projection): qkv 10240 + z 6144 + beta/alpha 48 --
        {
            let (qkv_m, z_m, beta_m, alpha_m) = (10240usize, 6144, 48, 48);
            let ms = [qkv_m, z_m, beta_m, alpha_m];
            let w = [
                build_disjoint_halves_seeded(qkv_m, k, 0x1111_2222),
                build_disjoint_halves_seeded(z_m, k, 0x3333_4444),
                build_disjoint_halves_seeded(beta_m, k, 0x5555_6666),
                build_disjoint_halves_seeded(alpha_m, k, 0x7777_8888),
            ];
            let blobs: Vec<Vec<u8>> = w
                .iter()
                .zip(ms.iter())
                .map(|(w, &m)| pack_mq4g256v2(w, m, k))
                .collect();
            let d_w: Vec<_> = blobs
                .iter()
                .map(|b| gpu.upload_raw(b, &[b.len()]).expect("upload w"))
                .collect();
            drop(w);
            drop(blobs);
            eprintln!(
                "[27B] qkvza qkv_m={qkv_m} z_m={z_m} beta_m={beta_m} alpha_m={alpha_m} K={k}"
            );

            let n16 = 16usize;
            let d_x16 = upload_f32(&mut gpu, &build_x(n16, k, 0xABCD_0002));
            let y16: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16"))
                .collect();
            for (buf, &m) in y16.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n16 * m, sen);
            }
            gpu.gemm_qkvza_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x16, &y16[0], &y16[1], &y16[2], &y16[3],
                qkv_m, z_m, beta_m, alpha_m, k, n16,
            )
            .expect("27B singleton N=16 launch");
            gpu.hip.device_synchronize().expect("sync y16");
            let y16h: Vec<Vec<f32>> = y16
                .iter()
                .map(|b| gpu.download_f32(b).expect("dl y16"))
                .collect();
            let single_ms = time_ms!(
                gpu,
                gpu.gemm_qkvza_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x16, &y16[0], &y16[1], &y16[2], &y16[3],
                    qkv_m, z_m, beta_m, alpha_m, k, n16,
                )
                .expect("27B singleton timing"),
                3
            );

            for &n in &ns27 {
                let d_x = upload_f32(&mut gpu, &build_x(n, k, 0xABCD_0002));
                let y_ref: Vec<_> = ms
                    .iter()
                    .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref"))
                    .collect();
                for (buf, &m) in y_ref.iter().zip(ms.iter()) {
                    sentinel_fill(&mut gpu, buf, n * m, sen);
                }
                let saved = gpu.graphs.capture_mode;
                gpu.graphs.capture_mode = true;
                gpu.gemm_qkvza_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x, &y_ref[0], &y_ref[1], &y_ref[2],
                    &y_ref[3], qkv_m, z_m, beta_m, alpha_m, k, n,
                )
                .expect("27B base launch");
                gpu.graphs.capture_mode = saved;
                gpu.hip.device_synchronize().expect("sync ref");

                let y_cand: Vec<_> = ms
                    .iter()
                    .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand"))
                    .collect();
                for (buf, &m) in y_cand.iter().zip(ms.iter()) {
                    sentinel_fill(&mut gpu, buf, n * m, sen);
                }
                gpu.gemm_qkvza_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x, &y_cand[0], &y_cand[1], &y_cand[2],
                    &y_cand[3], qkv_m, z_m, beta_m, alpha_m, k, n,
                )
                .expect("27B bt2 launch");
                gpu.hip.device_synchronize().expect("sync cand");

                for i in 0..4 {
                    let href = gpu.download_f32(&y_ref[i]).expect("dl ref");
                    let hcand = gpu.download_f32(&y_cand[i]).expect("dl cand");
                    no_sentinel(&href, sen, &format!("[27B] qkvza base N={n} proj{i}"));
                    no_sentinel(&hcand, sen, &format!("[27B] qkvza bt2 N={n} proj{i}"));
                    bit_equal(
                        &href,
                        &hcand,
                        &format!("[27B] qkvza base-vs-bt2 N={n} proj{i}"),
                    );
                    let m = ms[i];
                    bit_equal(
                        &hcand[..16 * m],
                        &y16h[i][..16 * m],
                        &format!("[27B] qkvza bt2-vs-singleton N={n} proj{i}"),
                    );
                }

                let base_ms = {
                    gpu.graphs.capture_mode = true;
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_qkvza_mq4g256v2_wmma(
                            &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x, &y_ref[0], &y_ref[1],
                            &y_ref[2], &y_ref[3], qkv_m, z_m, beta_m, alpha_m, k, n,
                        )
                        .expect("27B base timing"),
                        3
                    );
                    gpu.graphs.capture_mode = saved;
                    t
                };
                let bt2_ms = {
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_qkvza_mq4g256v2_wmma(
                            &d_w[0], &d_w[1], &d_w[2], &d_w[3], &d_x, &y_cand[0], &y_cand[1],
                            &y_cand[2], &y_cand[3], qkv_m, z_m, beta_m, alpha_m, k, n,
                        )
                        .expect("27B bt2 timing"),
                        3
                    );
                    t
                };
                let lanes = n.div_ceil(16);
                eprintln!(
                    "[27B] qkvza N={n}: singleton16 {single_ms:.2} ms | base {base_ms:.2} ms | bt2 {bt2_ms:.2} ms | {lanes}x-singleton {:.2} ms",
                    single_ms * lanes as f64
                );
            }
        }

        // -- qkv (FA input projection): 6144/1024/1024 --
        {
            let (q_m, k_m, v_m) = (6144usize, 1024, 1024);
            let ms = [q_m, k_m, v_m];
            let w = [
                build_disjoint_halves_seeded(q_m, k, 0x2222_1111),
                build_disjoint_halves_seeded(k_m, k, 0x4444_3333),
                build_disjoint_halves_seeded(v_m, k, 0x6666_5555),
            ];
            let blobs: Vec<Vec<u8>> = w
                .iter()
                .zip(ms.iter())
                .map(|(w, &m)| pack_mq4g256v2(w, m, k))
                .collect();
            let d_w: Vec<_> = blobs
                .iter()
                .map(|b| gpu.upload_raw(b, &[b.len()]).expect("upload w"))
                .collect();
            drop(w);
            drop(blobs);
            eprintln!("[27B] qkv q_m={q_m} k_m={k_m} v_m={v_m} K={k}");

            let n16 = 16usize;
            let d_x16 = upload_f32(&mut gpu, &build_x(n16, k, 0xABCD_0004));
            let y16: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16"))
                .collect();
            for (buf, &m) in y16.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n16 * m, sen);
            }
            gpu.gemm_qkv_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_w[2], &d_x16, &y16[0], &y16[1], &y16[2], q_m, k_m, v_m, k, n16,
            )
            .expect("27B singleton N=16 launch");
            gpu.hip.device_synchronize().expect("sync y16");
            let y16h: Vec<Vec<f32>> = y16
                .iter()
                .map(|b| gpu.download_f32(b).expect("dl y16"))
                .collect();
            let single_ms = time_ms!(
                gpu,
                gpu.gemm_qkv_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_w[2], &d_x16, &y16[0], &y16[1], &y16[2], q_m, k_m, v_m, k,
                    n16,
                )
                .expect("27B singleton timing"),
                3
            );

            for &n in &ns27 {
                let d_x = upload_f32(&mut gpu, &build_x(n, k, 0xABCD_0004));
                let y_ref: Vec<_> = ms
                    .iter()
                    .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref"))
                    .collect();
                for (buf, &m) in y_ref.iter().zip(ms.iter()) {
                    sentinel_fill(&mut gpu, buf, n * m, sen);
                }
                let saved = gpu.graphs.capture_mode;
                gpu.graphs.capture_mode = true;
                gpu.gemm_qkv_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_w[2], &d_x, &y_ref[0], &y_ref[1], &y_ref[2], q_m, k_m,
                    v_m, k, n,
                )
                .expect("27B base launch");
                gpu.graphs.capture_mode = saved;
                gpu.hip.device_synchronize().expect("sync ref");

                let y_cand: Vec<_> = ms
                    .iter()
                    .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand"))
                    .collect();
                for (buf, &m) in y_cand.iter().zip(ms.iter()) {
                    sentinel_fill(&mut gpu, buf, n * m, sen);
                }
                gpu.gemm_qkv_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_w[2], &d_x, &y_cand[0], &y_cand[1], &y_cand[2], q_m, k_m,
                    v_m, k, n,
                )
                .expect("27B bt2 launch");
                gpu.hip.device_synchronize().expect("sync cand");

                for i in 0..3 {
                    let href = gpu.download_f32(&y_ref[i]).expect("dl ref");
                    let hcand = gpu.download_f32(&y_cand[i]).expect("dl cand");
                    no_sentinel(&href, sen, &format!("[27B] qkv base N={n} proj{i}"));
                    no_sentinel(&hcand, sen, &format!("[27B] qkv bt2 N={n} proj{i}"));
                    bit_equal(
                        &href,
                        &hcand,
                        &format!("[27B] qkv base-vs-bt2 N={n} proj{i}"),
                    );
                    let m = ms[i];
                    bit_equal(
                        &hcand[..16 * m],
                        &y16h[i][..16 * m],
                        &format!("[27B] qkv bt2-vs-singleton N={n} proj{i}"),
                    );
                }

                let base_ms = {
                    gpu.graphs.capture_mode = true;
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_qkv_mq4g256v2_wmma(
                            &d_w[0], &d_w[1], &d_w[2], &d_x, &y_ref[0], &y_ref[1], &y_ref[2], q_m,
                            k_m, v_m, k, n,
                        )
                        .expect("27B base timing"),
                        3
                    );
                    gpu.graphs.capture_mode = saved;
                    t
                };
                let bt2_ms = {
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_qkv_mq4g256v2_wmma(
                            &d_w[0], &d_w[1], &d_w[2], &d_x, &y_cand[0], &y_cand[1], &y_cand[2],
                            q_m, k_m, v_m, k, n,
                        )
                        .expect("27B bt2 timing"),
                        3
                    );
                    t
                };
                let lanes = n.div_ceil(16);
                eprintln!(
                    "[27B] qkv N={n}: singleton16 {single_ms:.2} ms | base {base_ms:.2} ms | bt2 {bt2_ms:.2} ms | {lanes}x-singleton {:.2} ms",
                    single_ms * lanes as f64
                );
            }
        }

        // -- gate_up (dense FFN): gate 17408 + up 17408 --
        {
            let (gate_m, up_m) = (17408usize, 17408);
            let ms = [gate_m, up_m];
            let w = [
                build_disjoint_halves_seeded(gate_m, k, 0x7777_2222),
                build_disjoint_halves_seeded(up_m, k, 0x8888_3333),
            ];
            let blobs: Vec<Vec<u8>> = w
                .iter()
                .zip(ms.iter())
                .map(|(w, &m)| pack_mq4g256v2(w, m, k))
                .collect();
            let d_w: Vec<_> = blobs
                .iter()
                .map(|b| gpu.upload_raw(b, &[b.len()]).expect("upload w"))
                .collect();
            drop(w);
            drop(blobs);
            eprintln!("[27B] gate_up gate_m={gate_m} up_m={up_m} K={k}");

            let n16 = 16usize;
            let d_x16 = upload_f32(&mut gpu, &build_x(n16, k, 0xABCD_0006));
            let y16: Vec<_> = ms
                .iter()
                .map(|&m| gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16"))
                .collect();
            for (buf, &m) in y16.iter().zip(ms.iter()) {
                sentinel_fill(&mut gpu, buf, n16 * m, sen);
            }
            gpu.gemm_gate_up_mq4g256v2_wmma(
                &d_w[0], &d_w[1], &d_x16, &y16[0], &y16[1], gate_m, up_m, k, n16,
            )
            .expect("27B singleton N=16 launch");
            gpu.hip.device_synchronize().expect("sync y16");
            let y16h: Vec<Vec<f32>> = y16
                .iter()
                .map(|b| gpu.download_f32(b).expect("dl y16"))
                .collect();
            let single_ms = time_ms!(
                gpu,
                gpu.gemm_gate_up_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_x16, &y16[0], &y16[1], gate_m, up_m, k, n16,
                )
                .expect("27B singleton timing"),
                3
            );

            for &n in &ns27 {
                let d_x = upload_f32(&mut gpu, &build_x(n, k, 0xABCD_0006));
                let y_ref: Vec<_> = ms
                    .iter()
                    .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref"))
                    .collect();
                for (buf, &m) in y_ref.iter().zip(ms.iter()) {
                    sentinel_fill(&mut gpu, buf, n * m, sen);
                }
                let saved = gpu.graphs.capture_mode;
                gpu.graphs.capture_mode = true;
                gpu.gemm_gate_up_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_x, &y_ref[0], &y_ref[1], gate_m, up_m, k, n,
                )
                .expect("27B base launch");
                gpu.graphs.capture_mode = saved;
                gpu.hip.device_synchronize().expect("sync ref");

                let y_cand: Vec<_> = ms
                    .iter()
                    .map(|&m| gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand"))
                    .collect();
                for (buf, &m) in y_cand.iter().zip(ms.iter()) {
                    sentinel_fill(&mut gpu, buf, n * m, sen);
                }
                gpu.gemm_gate_up_mq4g256v2_wmma(
                    &d_w[0], &d_w[1], &d_x, &y_cand[0], &y_cand[1], gate_m, up_m, k, n,
                )
                .expect("27B bt2 launch");
                gpu.hip.device_synchronize().expect("sync cand");

                for i in 0..2 {
                    let href = gpu.download_f32(&y_ref[i]).expect("dl ref");
                    let hcand = gpu.download_f32(&y_cand[i]).expect("dl cand");
                    no_sentinel(&href, sen, &format!("[27B] gate_up base N={n} proj{i}"));
                    no_sentinel(&hcand, sen, &format!("[27B] gate_up bt2 N={n} proj{i}"));
                    bit_equal(
                        &href,
                        &hcand,
                        &format!("[27B] gate_up base-vs-bt2 N={n} proj{i}"),
                    );
                    let m = ms[i];
                    bit_equal(
                        &hcand[..16 * m],
                        &y16h[i][..16 * m],
                        &format!("[27B] gate_up bt2-vs-singleton N={n} proj{i}"),
                    );
                }

                let base_ms = {
                    gpu.graphs.capture_mode = true;
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_gate_up_mq4g256v2_wmma(
                            &d_w[0], &d_w[1], &d_x, &y_ref[0], &y_ref[1], gate_m, up_m, k, n,
                        )
                        .expect("27B base timing"),
                        3
                    );
                    gpu.graphs.capture_mode = saved;
                    t
                };
                let bt2_ms = {
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_gate_up_mq4g256v2_wmma(
                            &d_w[0], &d_w[1], &d_x, &y_cand[0], &y_cand[1], gate_m, up_m, k, n,
                        )
                        .expect("27B bt2 timing"),
                        3
                    );
                    t
                };
                let lanes = n.div_ceil(16);
                eprintln!(
                    "[27B] gate_up N={n}: singleton16 {single_ms:.2} ms | base {base_ms:.2} ms | bt2 {bt2_ms:.2} ms | {lanes}x-singleton {:.2} ms",
                    single_ms * lanes as f64
                );
            }
        }

        // -- residual (FFN down shape): m 5120, k 17408, y += W@X --
        {
            let (m, kk) = (5120usize, 17408usize);
            let w = build_disjoint_halves_seeded(m, kk, 0x9999_4444);
            let blob = pack_mq4g256v2(&w, m, kk);
            let d_w = gpu.upload_raw(&blob, &[blob.len()]).expect("upload w");
            drop(w);
            drop(blob);
            eprintln!("[27B] residual m={m} K={kk} (FFN-down shape, accumulate epilogue)");

            let n16 = 16usize;
            let d_x16 = upload_f32(&mut gpu, &build_x(n16, kk, 0xABCD_0008));
            let y16_init: Vec<f32> = (0..n16 * m).map(|i| prng(i, 0x5151) * 0.5).collect();
            let d_y16 = gpu.alloc_tensor(&[n16 * m], DType::F32).expect("alloc y16");
            htod_f32(&mut gpu, &d_y16, &y16_init);
            gpu.hip.device_synchronize().expect("sync y16 init");
            gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x16, &d_y16, m, kk, n16)
                .expect("27B singleton N=16 launch");
            gpu.hip.device_synchronize().expect("sync y16");
            let y16h = gpu.download_f32(&d_y16).expect("dl y16");
            let single_ms = time_ms!(
                gpu,
                gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x16, &d_y16, m, kk, n16)
                    .expect("27B singleton timing"),
                3
            );

            for &n in &ns27 {
                let d_x = upload_f32(&mut gpu, &build_x(n, kk, 0xABCD_0008));
                let y_init: Vec<f32> = (0..n * m).map(|i| prng(i, 0x5151) * 0.5).collect();
                let d_y_ref = gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc ref");
                htod_f32(&mut gpu, &d_y_ref, &y_init);
                gpu.hip.device_synchronize().expect("sync ref init");
                let saved = gpu.graphs.capture_mode;
                gpu.graphs.capture_mode = true;
                gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x, &d_y_ref, m, kk, n)
                    .expect("27B base launch");
                gpu.graphs.capture_mode = saved;
                gpu.hip.device_synchronize().expect("sync ref");

                let d_y_cand = gpu.alloc_tensor(&[n * m], DType::F32).expect("alloc cand");
                htod_f32(&mut gpu, &d_y_cand, &y_init);
                gpu.hip.device_synchronize().expect("sync cand init");
                gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x, &d_y_cand, m, kk, n)
                    .expect("27B bt2 launch");
                gpu.hip.device_synchronize().expect("sync cand");

                let href = gpu.download_f32(&d_y_ref).expect("dl ref");
                let hcand = gpu.download_f32(&d_y_cand).expect("dl cand");
                assert!(
                    is_finite(&href) && is_finite(&hcand),
                    "[27B] residual N={n} not finite"
                );
                bit_equal(&href, &hcand, &format!("[27B] residual base-vs-bt2 N={n}"));
                assert_eq!(
                    &y16_init[..16 * m],
                    &y_init[..16 * m],
                    "[27B] residual y_init prefix mismatch"
                );
                bit_equal(
                    &hcand[..16 * m],
                    &y16h[..16 * m],
                    &format!("[27B] residual bt2-vs-singleton N={n}"),
                );

                let base_ms = {
                    gpu.graphs.capture_mode = true;
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x, &d_y_ref, m, kk, n)
                            .expect("27B base timing"),
                        3
                    );
                    gpu.graphs.capture_mode = saved;
                    t
                };
                let bt2_ms = {
                    let t = time_ms!(
                        gpu,
                        gpu.gemm_mq4g256v2_residual_wmma(&d_w, &d_x, &d_y_cand, m, kk, n)
                            .expect("27B bt2 timing"),
                        3
                    );
                    t
                };
                let lanes = n.div_ceil(16);
                eprintln!(
                    "[27B] residual N={n}: singleton16 {single_ms:.2} ms | base {base_ms:.2} ms | bt2 {bt2_ms:.2} ms | {lanes}x-singleton {:.2} ms",
                    single_ms * lanes as f64
                );
            }
        }
    }

    eprintln!("\nPASS: HIPF-1670 verify-row BT parity — all four projection families bit-equal base-vs-bt2 at N={{17,32,48,63}} (small and realistic-27B shapes) and singleton-equal on rows 0..16");
}
