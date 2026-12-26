// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1708 probe: name the bound of the gfx1151 Glimmer prefill HFQ4-G256
//! residual WMMA GEMMs before choosing a tuning lever.
//!
//! Measures, at the traced prefill shapes (HIPF-1679 EVIDENCE.md), the
//! per-dispatch time of:
//!   - the dispatch route `gemm_hfq4g256_residual_wmma` (variant selected by
//!     HIPFIRE_WO_WMMA_VARIANT: k2 / k2x32 / k4 / auto),
//!   - the Muse RM2/BV6 launcher `gemm_hfq4g256_residual_muse_gfx1100_rm`
//!     (direct call; valid only when batch % 96 == 0 and M % 32 == 0),
//!   - a "chunked" arm that mimics the planned HIPF-1708 admission: RM2/BV6
//!     on the full 96-row chunks plus the dispatch route on the tail rows,
//!     both after one Y memset (the production `gemm_hfq4g256_batched_lmhead`
//!     sequence),
//! and prints an FNV-1a hash of the output of each arm so runs of this
//! binary under different HIPFIRE_WO_WMMA_VARIANT values compare bitwise.
//!
//! Weights are synthesized directly in the HFQ4-G256 container (136 B per
//! 256-element group: f32 scale, f32 zero, 128 nibble bytes) with a
//! row/group-varying pattern, so output cells depend on both the weight row
//! and the batch row. X is a deterministic f32 panel. Every arm zero-fills Y
//! before each launch (production `gemm_hfq4g256_batched_lmhead` memsets Y
//! once per call; the residual kernels do Y += acc). The fp16 X cache is
//! invalidated before each timed iteration so every arm pays the same
//! convert cost production pays (batched_lmhead stomps the cache pointer
//! once per call).
//!
//! Timing: hip events around the kernel launch(es) only. The Y memset runs
//! before the start event, so the window is the GEMM kernel(s) plus the
//! in-window fp16 converts.
//!
//! Run on gfx1151 under halo-gpu-run --device both. One process per
//! HIPFIRE_WO_WMMA_VARIANT value; compare the printed hashes across runs.

use rdna_compute::{DType, Gpu, GpuTensor};

const SHAPES: &[(usize, usize, usize)] = &[
    // (M, K, batch) — the HIPF-1679 traced prefill shapes on Glimmer 1.5
    // (dim 6656; fused projections M=19968, single projections M=6656),
    // plus small-M shapes to place the RM2 grid-fill threshold.
    (19968, 6656, 96),
    (19968, 6656, 176),
    (19968, 6656, 192),
    (19968, 6656, 251),
    (6656, 6656, 96),
    (6656, 6656, 176),
    (6656, 6656, 192),
    (6656, 6656, 251),
    (4096, 6656, 96),
    (4096, 6656, 192),
    (2048, 6656, 96),
    (2048, 6656, 192),
    // XLDS-tail shapes (HIPF-1831 nit 4): tails of 8 rows take the XLDS
    // route (1..=16 tail rows), which no earlier probe or model row
    // measured. B=104 -> full 96 + tail 8; B=200 -> full 192 + tail 8.
    (6656, 6656, 104),
    (6656, 6656, 200),
    (19968, 6656, 104),
];

/// Synthesize HFQ4-G256 weight bytes: per (row, group) a varying
/// (scale, zero) header and varying nibbles.
fn synth_weights(m: usize, k: usize) -> Vec<u8> {
    let groups = k / 256;
    let row_bytes = groups * 136;
    let mut w = vec![0u8; m * row_bytes];
    for r in 0..m {
        for g in 0..groups {
            let off = r * row_bytes + g * 136;
            let scale = 0.001f32 * (1.0 + (r % 7) as f32);
            let zero = -0.002f32 * (1.0 + (g % 5) as f32);
            w[off..off + 4].copy_from_slice(&scale.to_le_bytes());
            w[off + 4..off + 8].copy_from_slice(&zero.to_le_bytes());
            for i in 0..128usize {
                let lo = ((r * 3 + g * 5 + i) % 16) as u8;
                let hi = ((r * 7 + g * 11 + i * 3) % 16) as u8;
                w[off + 8 + i] = lo | (hi << 4);
            }
        }
    }
    w
}

fn synth_x(b: usize, k: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; b * k];
    for r in 0..b {
        for c in 0..k {
            x[r * k + c] = 0.001 * ((r * 31 + c * 17) % 97) as f32 - 0.05;
        }
    }
    x
}

fn fnv1a_f32(data: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for v in data {
        for byte in v.to_bits().to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn unique_bytes(m: usize, k: usize, b: usize) -> usize {
    m * (k / 256) * 136 + b * k * 2 + b * m * 4 * 2
}

/// Time `launch` over `iters` iterations. Y is zero-filled and the fp16 X
/// cache invalidated before each launch (outside the event window).
/// Returns (us per iter, hash of Y after one final clean launch).
fn time_arm(
    gpu: &mut Gpu,
    y: &GpuTensor,
    m: usize,
    b: usize,
    iters: usize,
    mut launch: impl FnMut(&mut Gpu) -> bool,
) -> (f64, u64) {
    let nbytes = b * m * 4;
    let start = gpu.hip.event_create().unwrap();
    let stop = gpu.hip.event_create().unwrap();
    // Warmup (also JIT-compiles the kernel on first call).
    for _ in 0..2 {
        gpu.hip.memset(&y.buf, 0, nbytes).unwrap();
        gpu.invalidate_fp16_cache();
        assert!(launch(gpu), "warmup launch failed");
    }
    gpu.hip.device_synchronize().unwrap();
    let mut total_ms = 0.0f32;
    for _ in 0..iters {
        gpu.hip.memset(&y.buf, 0, nbytes).unwrap();
        gpu.invalidate_fp16_cache();
        gpu.hip.event_record(&start, None).unwrap();
        assert!(launch(gpu), "timed launch failed");
        gpu.hip.event_record(&stop, None).unwrap();
        gpu.hip.event_synchronize(&stop).unwrap();
        total_ms += gpu.hip.event_elapsed_ms(&start, &stop).unwrap();
    }
    // One clean launch for the output hash.
    gpu.hip.memset(&y.buf, 0, nbytes).unwrap();
    gpu.invalidate_fp16_cache();
    assert!(launch(gpu), "hash launch failed");
    gpu.hip.device_synchronize().unwrap();
    let out = gpu.download_f32(y).unwrap();
    gpu.hip.event_destroy(start).unwrap();
    gpu.hip.event_destroy(stop).unwrap();
    (total_ms as f64 * 1000.0 / iters as f64, fnv1a_f32(&out))
}

fn main() {
    let variant = std::env::var("HIPFIRE_WO_WMMA_VARIANT").unwrap_or_else(|_| "auto".into());
    let mut gpu = Gpu::init().unwrap();
    eprintln!("GPU: {} variant-arm: {}", gpu.arch, variant);
    if gpu.arch != "gfx1151" {
        eprintln!("PROBE SKIP: this probe targets gfx1151, got {}", gpu.arch);
        return;
    }

    for &(m, k, b) in SHAPES {
        let w = synth_weights(m, k);
        let x = synth_x(b, k);
        let d_a = gpu.upload_raw(&w, &[w.len()]).unwrap();
        let d_x = gpu.upload_f32(&x, &[b * k]).unwrap();
        let d_y = gpu.zeros(&[b * m], DType::F32).unwrap();
        let ub = unique_bytes(m, k, b);
        let iters = if b * m > 1_000_000 { 5 } else { 9 };

        // Arm 1: the dispatch route (variant from the process env).
        // COMPARATOR LABEL (HIPF-1831 S4): this calls
        // gemm_hfq4g256_residual_wmma directly, BELOW the batched_lmhead
        // gate, so HIPF-1789 (the variant pin not disabling the gate) does
        // not affect this arm — the pin is read inside residual_wmma and
        // each pinned arm runs the kernel on its label. This arm is the
        // auto-route comparator; only its pairing with Arm 3 measures what
        // HIPF-1708 changes.
        let (us, hash) = time_arm(&mut gpu, &d_y, m, b, iters, |g| {
            g.gemm_hfq4g256_residual_wmma(&d_a, &d_x, &d_y, m, k, b)
                .unwrap();
            true
        });
        eprintln!(
            "PROBE m={} k={} b={} arm=dispatch({}) us={:.1} gbs={:.1} hash={:016x}",
            m,
            k,
            b,
            variant,
            us,
            ub as f64 / (us * 1000.0),
            hash
        );

        // Arm 2: the Muse RM2/BV6 launcher (direct call).
        let rm2_ok_shape = b % 96 == 0 && m % 32 == 0 && k % 256 == 0;
        if rm2_ok_shape {
            let (us, hash) = time_arm(&mut gpu, &d_y, m, b, iters, |g| {
                matches!(
                    g.gemm_hfq4g256_residual_muse_gfx1100_rm(&d_a, &d_x, &d_y, m, k, b, 2),
                    Ok(true)
                )
            });
            eprintln!(
                "PROBE m={} k={} b={} arm=rm2_bv6 us={:.1} gbs={:.1} hash={:016x}",
                m,
                k,
                b,
                us,
                ub as f64 / (us * 1000.0),
                hash
            );
        } else {
            eprintln!(
                "PROBE m={} k={} b={} arm=rm2_bv6 precondition-fail",
                m, k, b
            );
        }

        // Arm 3: the planned chunked admission — RM2/BV6 on the full 96-row
        // chunks plus the dispatch route on the tail rows, one Y memset.
        // COMPARATOR LABEL (HIPF-1831 S4): this is a MANUAL split that mimics
        // the gate, not the gate itself, and the tail call goes through
        // residual_wmma, so the variant pin ALSO selects the tail kernel.
        // Only the chunked arm run with the auto variant (the r2-auto row) is
        // the production composition; a pinned-variant chunked row mixes an
        // RM2 chunk with a pinned tail and is not a production A/B.
        let full = b / 96 * 96;
        if full > 0 && m % 32 == 0 && k % 256 == 0 {
            let tail = b - full;
            let blocks = (m / 32) * (full / 96);
            let x_chunk = d_x.sub_offset(0, full * k);
            let y_chunk = d_y.sub_offset(0, full * m);
            let (us, hash) = time_arm(&mut gpu, &d_y, m, b, iters, |g| {
                let ok = matches!(
                    g.gemm_hfq4g256_residual_muse_gfx1100_rm(
                        &d_a, &x_chunk, &y_chunk, m, k, full, 2
                    ),
                    Ok(true)
                );
                if !ok {
                    return false;
                }
                if tail > 0 {
                    let x_tail = d_x.sub_offset(full * k, tail * k);
                    let y_tail = d_y.sub_offset(full * m, tail * m);
                    g.gemm_hfq4g256_residual_wmma(&d_a, &x_tail, &y_tail, m, k, tail)
                        .unwrap();
                }
                true
            });
            eprintln!(
                "PROBE m={} k={} b={} arm=chunked(full={} tail={} blocks={}) us={:.1} gbs={:.1} hash={:016x}",
                m,
                k,
                b,
                full,
                tail,
                blocks,
                us,
                ub as f64 / (us * 1000.0),
                hash
            );
        }

        gpu.free_tensor(d_a).unwrap();
        gpu.free_tensor(d_x).unwrap();
        gpu.free_tensor(d_y).unwrap();
    }
    eprintln!("PROBE DONE");
}
