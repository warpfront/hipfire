// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `gemm_q8_0_batched` above the kernel's MAX_BATCH = 64 (#732): any row count
//! must run, and row r of a B-row call must hold the exact bytes of a one-row
//! call on row r (the kernel's per-row reduction does not depend on B). Rows
//! cross the 64-row boundary (0/1/63/64/65/70) and several chunks
//! (128/129/256). A zero-row call launches nothing and leaves its sentinel
//! output untouched; short input/output buffers surface an error instead of
//! silently truncating, while rows from already-launched chunks stay written.
//! The output starts as a NaN sentinel with one canary row past the end, so
//! a row the call skips, misplaces or writes past the end fails.
//!
//! `#[ignore]`d: needs a HIP GPU. Run explicitly:
//!
//!   cargo test -p rdna-compute --release --test gemm_q8_0_batched_rows -- --ignored

use std::sync::Arc;

use rdna_compute::{Gpu, GpuTensor};

const M: usize = 97;
const K: usize = 256;
const Q8_ROW_BYTES: usize = K / 32 * 34;
const SENTINEL: u32 = 0x7fc0_dead;

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 24
}

fn sentinel(gpu: &mut Gpu, n: usize) -> GpuTensor {
    gpu.upload_f32(&vec![f32::from_bits(SENTINEL); n], &[n])
        .expect("upload sentinel")
}

fn bits(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.download_f32(t)
        .expect("download")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
#[ignore = "requires a gfx1030 GPU"]
fn gfx1030_q8_lds_prefill_matches_legacy_bytes() {
    let mut gpu = Gpu::init().expect("gpu init");
    assert_eq!(gpu.arch_caps.arch(), "gfx1030");
    gpu.qwen4_scope = true;
    let prior = gpu.ordinary_prefill_enter();
    Arc::make_mut(&mut gpu.flags).q8_batched_legacy = false;

    // Partial output tile, partial batch tile, and both batch admission edges.
    let m = 33;
    let mut seed = 0x1030_0008u64;
    for k in [512, 2048, 4096, 8192] {
        let mut weights = Vec::with_capacity(m * (k / 32) * 34);
        for _ in 0..m * (k / 32) {
            weights
                .extend_from_slice(&(0x2800u16 + (next(&mut seed) % 0x0800) as u16).to_le_bytes());
            weights.extend((0..32).map(|_| next(&mut seed) as u8));
        }
        let w = gpu.upload_raw(&weights, &[weights.len()]).unwrap();
        let input = (0..1537 * k)
            .map(|_| (next(&mut seed) as u32 & 0xff_ffff) as f32 / (1u32 << 22) as f32 - 2.0)
            .collect::<Vec<_>>();
        for batch in [31, 32, 33, 1536, 1537] {
            let x = gpu.upload_f32(&input[..batch * k], &[batch * k]).unwrap();
            let reference = sentinel(&mut gpu, (batch + 1) * m);
            let candidate = sentinel(&mut gpu, (batch + 1) * m);
            Arc::make_mut(&mut gpu.flags).gfx1030_q8_prefill_lds = false;
            gpu.gemm_q8_0_batched(&w, &x, &reference, m, k, batch)
                .unwrap();
            assert_eq!(gpu.last_launched_kernel(), Some("gemm_q8_0_batched"));

            Arc::make_mut(&mut gpu.flags).gfx1030_q8_prefill_lds = true;
            gpu.gemm_q8_0_batched(&w, &x, &candidate, m, k, batch)
                .unwrap();
            let expected_kernel = if (32..=1536).contains(&batch) {
                "gemm_q8_0_batched_lds_gfx1030"
            } else {
                "gemm_q8_0_batched"
            };
            assert_eq!(
                gpu.last_launched_kernel(),
                Some(expected_kernel),
                "K={k}, batch={batch}"
            );
            let want = bits(&gpu, &reference);
            let got = bits(&gpu, &candidate);
            let valid = batch * m;
            assert!(want[..valid].iter().all(|&v| f32::from_bits(v).is_finite()));
            assert!(want[valid..].iter().all(|&v| v == SENTINEL));
            let mismatch = want.iter().zip(&got).position(|(a, b)| a != b);
            assert_eq!(mismatch, None, "K={k}, batch={batch}");
        }
    }
    gpu.ordinary_prefill_exit(prior);
}

#[test]
#[ignore = "needs a HIP GPU"]
fn gemm_q8_0_batched_rows_past_max_batch_match_one_row_calls() {
    let mut gpu = Gpu::init().expect("gpu init");
    let mut seed = 0x0732_0064u64;
    // f16 scale in [2^-5, 2^-3) and 32 int8 quants per 34-byte block.
    let mut w = Vec::with_capacity(M * Q8_ROW_BYTES);
    for _ in 0..M * (K / 32) {
        w.extend_from_slice(&(0x2800u16 + (next(&mut seed) % 0x0800) as u16).to_le_bytes());
        w.extend((0..32).map(|_| next(&mut seed) as u8));
    }
    let w = gpu.upload_raw(&w, &[M * Q8_ROW_BYTES]).expect("upload w");

    for b in [1usize, 63, 64, 65, 70, 128, 129, 256] {
        let x_data: Vec<f32> = (0..b * K)
            .map(|_| (next(&mut seed) as u32 & 0xff_ffff) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0)
            .collect();
        let x = gpu.upload_f32(&x_data, &[b * K]).expect("upload x");

        let y = sentinel(&mut gpu, (b + 1) * M);
        gpu.gemm_q8_0_batched(&w, &x, &y, M, K, b)
            .unwrap_or_else(|e| panic!("B={b}: {e:?}"));
        let got = bits(&gpu, &y);
        assert!(
            got[b * M..].iter().all(|&v| v == SENTINEL),
            "B={b}: wrote past the last row"
        );

        let y1 = sentinel(&mut gpu, M);
        for r in 0..b {
            gpu.gemm_q8_0_batched(&w, &x.sub_offset(r * K, K), &y1, M, K, 1)
                .expect("one-row call");
            let want = bits(&gpu, &y1);
            assert!(
                want.iter().all(|&v| v != SENTINEL),
                "B={b} row {r}: one-row call left a hole"
            );
            assert_eq!(&got[r * M..(r + 1) * M], &want[..], "B={b} row {r}");
        }
    }
}

#[test]
#[ignore = "needs a HIP GPU"]
fn gemm_q8_0_batched_zero_rows_launches_nothing() {
    let mut gpu = Gpu::init().expect("gpu init");
    let mut seed = 0x0732_007a_007au64;
    let mut w = Vec::with_capacity(M * Q8_ROW_BYTES);
    for _ in 0..M * (K / 32) {
        w.extend_from_slice(&(0x2800u16 + (next(&mut seed) % 0x0800) as u16).to_le_bytes());
        w.extend((0..32).map(|_| next(&mut seed) as u8));
    }
    let w = gpu.upload_raw(&w, &[M * Q8_ROW_BYTES]).expect("upload w");
    let x = gpu.upload_f32(&[], &[0]).expect("upload empty x");
    let y = sentinel(&mut gpu, M);
    gpu.gemm_q8_0_batched(&w, &x, &y, M, K, 0)
        .expect("zero-row call");
    assert!(
        bits(&gpu, &y).iter().all(|&v| v == SENTINEL),
        "B=0: zero-row call wrote output"
    );
}

#[test]
#[ignore = "needs a HIP GPU"]
fn gemm_q8_0_batched_short_buffers_error() {
    let mut gpu = Gpu::init().expect("gpu init");
    let mut seed = 0x0732_0053_0048u64;
    let mut w = Vec::with_capacity(M * Q8_ROW_BYTES);
    for _ in 0..M * (K / 32) {
        w.extend_from_slice(&(0x2800u16 + (next(&mut seed) % 0x0800) as u16).to_le_bytes());
        w.extend((0..32).map(|_| next(&mut seed) as u8));
    }
    let w = gpu.upload_raw(&w, &[M * Q8_ROW_BYTES]).expect("upload w");
    // 65 rows need two chunks: rows 0..64 then row 64. Each truncation drops
    // the last row of the second chunk's window, so the first 64-row chunk
    // launches and writes its rows before the short buffer errors.
    let x_full: Vec<f32> = (0..65 * K).map(|i| i as f32).collect();
    let short_x = gpu
        .upload_f32(&x_full[..64 * K], &[64 * K])
        .expect("upload x");
    let full_y = sentinel(&mut gpu, 65 * M);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.gemm_q8_0_batched(&w, &short_x, &full_y, M, K, 65)
    }));
    assert!(
        caught.is_err(),
        "short x must surface an error, not silently truncate"
    );
    gpu.hip.device_synchronize().expect("sync after short x");
    let got = bits(&gpu, &full_y);
    assert!(
        got[..64 * M].iter().all(|&v| v != SENTINEL),
        "short x: the launched first 64 rows must be written"
    );
    assert!(
        got[64 * M..].iter().all(|&v| v == SENTINEL),
        "short x: the missing row and canary must stay sentinel"
    );
    let full_x = gpu.upload_f32(&x_full, &[65 * K]).expect("upload x");
    let backing_y = sentinel(&mut gpu, 65 * M);
    let short_y = backing_y.sub_offset(0, 64 * M);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.gemm_q8_0_batched(&w, &full_x, &short_y, M, K, 65)
    }));
    assert!(
        caught.is_err(),
        "short y must surface an error, not silently truncate"
    );
    gpu.hip.device_synchronize().expect("sync after short y");
    let got = bits(&gpu, &backing_y);
    assert!(
        got[..64 * M].iter().all(|&v| v != SENTINEL),
        "short y: the launched first 64 rows must be written"
    );
    assert!(
        got[64 * M..].iter().all(|&v| v == SENTINEL),
        "short y: the missing row and canary must stay sentinel"
    );
}
