// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte-exact gfx1030 Q8_0 LDS prefill projection and dispatch oracle.
//! Run explicitly on gfx1030:
//!
//!   cargo test -p rdna-compute --release --test gemm_q8_0_batched_lds_gfx1030 -- --ignored

use std::sync::Arc;

use rdna_compute::{Gpu, GpuTensor};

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
