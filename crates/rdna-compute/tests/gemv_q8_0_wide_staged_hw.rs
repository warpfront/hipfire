// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! gfx1151 `Gpu::gemv_q8_0` at K = 256 / 512 / 640 takes an LDS-staged kernel
//! (`gemv_q8_0_wide_k{256,512,640}_staged`). Each output must be BIT-IDENTICAL
//! to the generic `gemv_q8_0_wide` kernel it replaces, launched directly on the
//! same weights and activations. Ragged M (a partial last block of four rows)
//! and a guard word past the end are checked.
//!
//! `#[ignore]`d: needs a gfx1151 GPU (skips elsewhere). Run explicitly:
//!
//!   cargo test -p rdna-compute --release --test gemv_q8_0_wide_staged_hw -- --ignored --nocapture

use rdna_compute::kernels::GEMV_Q8_0_WIDE_SRC;
use rdna_compute::Gpu;

const SENTINEL: u32 = 0x7fc0_dead;

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 24
}

/// Raw Q8_0 weight, `m` rows of `k / 32` 34-byte blocks (f16 scale + 32 int8).
fn q8_weight(seed: &mut u64, m: usize, k: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(m * (k / 32) * 34);
    for _ in 0..m * (k / 32) {
        let sign = (next(seed) & 1) as u16;
        let exp = 9 + (next(seed) % 9) as u16; // 2^-6 ..= 2^2
        let mant = (next(seed) & 0x3ff) as u16;
        w.extend_from_slice(&((sign << 15) | (exp << 10) | mant).to_le_bytes());
        w.extend((0..32).map(|_| next(seed) as u8));
    }
    w
}

#[test]
#[ignore = "needs a gfx1151 GPU"]
fn gfx1151_staged_q8_wide_is_bit_identical_to_gemv_q8_0_wide() {
    let mut gpu = Gpu::init().expect("gpu init");
    if gpu.arch != "gfx1151" {
        eprintln!("skip: arch {} is not gfx1151", gpu.arch);
        return;
    }
    gpu.ensure_kernel_public("gemv_q8_0_wide", GEMV_Q8_0_WIDE_SRC, "gemv_q8_0_wide")
        .expect("compile gemv_q8_0_wide");
    let mut seed = 0x1097_0001u64;
    let mut failed = 0;
    // HC read up 8192 x 256, shared down 2048 x 512, Flash-Next shared down, ragged M.
    for (m, k) in [
        (8192, 256),
        (2048, 512),
        (2560, 640),
        (8191, 256),
        (2045, 512),
        (3, 256),
        (5, 288), // Non-staged width must stay on the generic kernel.
    ] {
        let w = gpu
            .upload_raw(&q8_weight(&mut seed, m, k), &[m * (k / 32) * 34])
            .expect("upload weight");
        let xs: Vec<f32> = (0..k)
            .map(|_| {
                let u =
                    (next(&mut seed) as u32 & 0xff_ffff) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                u * (1u32 << (next(&mut seed) % 5)) as f32
            })
            .collect();
        let x = gpu.upload_f32(&xs, &[k]).expect("upload x");
        let y = gpu
            .upload_f32(&vec![f32::from_bits(SENTINEL); m + 1], &[m + 1])
            .expect("upload y");
        let yref = gpu
            .upload_f32(&vec![f32::from_bits(SENTINEL); m + 1], &[m + 1])
            .expect("upload yref");
        gpu.gemv_q8_0(&w, &x, &y, m, k).expect("gemv_q8_0");
        let expected = match k {
            256 => "gemv_q8_0_wide_k256_staged",
            512 => "gemv_q8_0_wide_k512_staged",
            640 => "gemv_q8_0_wide_k640_staged",
            _ => "gemv_q8_0_wide",
        };
        assert_eq!(gpu.last_launched_kernel(), Some(expected), "m={m} k={k}");
        let mut b = hip_bridge::KernargBlob::new();
        b.push_ptr(w.buf.as_ptr());
        b.push_ptr(x.buf.as_ptr());
        b.push_ptr(yref.buf.as_ptr());
        b.push_i32(m as i32);
        b.push_i32(k as i32);
        gpu.launch_kernel_blob(
            "gemv_q8_0_wide",
            [m.div_ceil(2) as u32, 1, 1],
            [64, 1, 1],
            0,
            b.as_mut_slice(),
        )
        .expect("launch gemv_q8_0_wide");
        let got: Vec<u32> = gpu
            .download_f32(&y)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let want: Vec<u32> = gpu
            .download_f32(&yref)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let bad = (0..m)
            .filter(|&i| got[i] != want[i] || want[i] == SENTINEL)
            .count();
        let guard = got[m] == SENTINEL;
        println!(
            "{} m={m} k={k}: mismatching words {bad}/{m}{}",
            if bad == 0 && guard { "PASS" } else { "FAIL" },
            if guard { "" } else { ", WROTE PAST THE END" }
        );
        failed += usize::from(bad != 0 || !guard);
    }
    assert_eq!(failed, 0, "staged Q8 wide differs from gemv_q8_0_wide");
}
