// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1663: on gfx906 the few-row (2..=8) Q8_0 batched GEMM routes to the
//! per-row singleton GEMV instead of the scalar `gemm_q8_0_batched`, whose 64
//! predicated batch slots cost up to ~30x the singleton GEMV per weight byte
//! at 2..4 rows (rocprofv3 trace on the MI50). This test pins the routing
//! contract on gfx906:
//!
//! - `gemm_q8_0_batched_chunked` at n in 2..=8 holds, per row, the exact
//!   bytes of a one-row `gemv_q8_0` call on that row (the singleton decode
//!   bits, so greedy lane rows stay byte-equal to the singleton route).
//! - n = 1 and n = 9 keep the scalar `gemm_q8_0_batched` bytes (the greedy
//!   singleton output and the amortized large-batch route do not change).
//!
//! Both singleton arms are covered: K = 256 takes `gemv_q8_0_wide`,
//! K = 2560 takes the narrow `gemv_q8_0`. M is odd (97) to catch odd-row
//! defects. Other archs skip: their few-row routes are unchanged.
//!
//! At K = 256 the per-row singleton bytes differ from the scalar bytes, so
//! the few-row arm also asserts that the two routes differ (HIPF-1685 S3:
//! at K > 1536 the bytes are equal and the equality check alone cannot
//! detect a wrong route). At K = 2560 the bytes are equal by construction.
//!
//! `#[ignore]`d: needs a HIP GPU. Run explicitly on the MI50:
//!
//!   cargo test -p rdna-compute --release --test q8_0_few_row_gfx906 -- --ignored

use rdna_compute::{DType, Gpu, GpuTensor};

const M: usize = 97;

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 24
}

fn bits(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.download_f32(t)
        .expect("download")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn make_weight(gpu: &mut Gpu, k: usize, seed: &mut u64) -> GpuTensor {
    let mut w = Vec::with_capacity(M * (k / 32) * 34);
    for _ in 0..M * (k / 32) {
        w.extend_from_slice(&(0x2800u16 + (next(seed) % 0x0800) as u16).to_le_bytes());
        w.extend((0..32).map(|_| next(seed) as u8));
    }
    gpu.upload_raw(&w, &[w.len()]).expect("upload w")
}

fn make_x(gpu: &mut Gpu, n: usize, k: usize, seed: &mut u64) -> GpuTensor {
    let x: Vec<f32> = (0..n * k)
        .map(|_| f32::from_bits(0x3f00_0000 + (next(seed) % 0x0100_0000) as u32))
        .collect();
    gpu.upload_f32(&x, &[n, k]).expect("upload x")
}

/// One `gemv_q8_0` launch per row: the singleton decode bits for each row.
fn per_row_singleton(gpu: &mut Gpu, w: &GpuTensor, x: &GpuTensor, n: usize, k: usize) -> Vec<u32> {
    let y = gpu.zeros(&[n * M], DType::F32).expect("alloc y ref");
    for row in 0..n {
        let x_row = x.sub_offset(row * k, k);
        let y_row = y.sub_offset(row * M, M);
        gpu.gemv_q8_0(w, &x_row, &y_row, M, k)
            .expect("gemv_q8_0 row");
    }
    bits(gpu, &y)
}

/// The scalar `gemm_q8_0_batched` bytes for the same call (the pre-HIPF-1663
/// few-row route and the still-current n = 1 / n > 8 route).
fn scalar_batched(gpu: &mut Gpu, w: &GpuTensor, x: &GpuTensor, n: usize, k: usize) -> Vec<u32> {
    let y = gpu.zeros(&[n * M], DType::F32).expect("alloc y scalar");
    gpu.gemm_q8_0_batched(w, x, &y, M, k, n)
        .expect("scalar batched");
    bits(gpu, &y)
}

fn check_shape(gpu: &mut Gpu, k: usize, seed: &mut u64, routes_differ: bool) {
    let w = make_weight(gpu, k, seed);
    for n in [1usize, 2, 3, 4, 8, 9] {
        let x = make_x(gpu, n, k, seed);
        let y = gpu.zeros(&[n * M], DType::F32).expect("alloc y");
        gpu.gemm_q8_0_batched_chunked(&w, &x, &y, M, k, n)
            .expect("chunked call");
        let got = bits(gpu, &y);
        if (2..=8).contains(&n) {
            let want = per_row_singleton(gpu, &w, &x, n, k);
            assert_eq!(
                got, want,
                "K={k} n={n}: few-row chunked call must hold the per-row singleton bytes"
            );
            if routes_differ {
                let scalar = scalar_batched(gpu, &w, &x, n, k);
                assert_ne!(
                    want, scalar,
                    "K={k} n={n}: the per-row and scalar bytes must differ, else this test cannot detect a wrong route"
                );
            }
        } else {
            let want = scalar_batched(gpu, &w, &x, n, k);
            assert_eq!(
                got, want,
                "K={k} n={n}: n outside 2..=8 must keep the scalar batched bytes"
            );
        }
    }
}

#[test]
#[ignore = "needs a HIP GPU"]
fn q8_0_few_row_gfx906_routes_to_per_row_singleton() {
    let mut gpu = Gpu::init().expect("gpu init");
    if !gpu.arch_caps.is_gfx906() {
        eprintln!("skip: {} is not gfx906", gpu.arch_caps.arch());
        return;
    }
    let mut seed = 0x1663_0906u64;
    // K = 256: the singleton takes gemv_q8_0_wide (K <= 1536). Its bytes
    // differ from the scalar bytes, so the route check discriminates.
    check_shape(&mut gpu, 256, &mut seed, true);
    // K = 2560: the singleton takes the narrow gemv_q8_0 (K > 1536). Its
    // bytes equal the scalar bytes, so only the equality check runs.
    check_shape(&mut gpu, 2560, &mut seed, false);
}
