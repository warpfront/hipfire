// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU parity oracle for the batched per-row zero-tail partial RoPE
//! (`rope_zero_tail_batched_f32`, HIPF-1626). Each row `b` must agree with
//! the singleton `rope_zero_tail_f32` at `positions[b] + pos_offset`
//! bit-equal (hard gate; measured 0 ULP / 0 bit mismatches on gfx1151,
//! gfx906, gfx90c, and gfx1036). The zero-tail dims must pass through bit-exact
//! against the input (the kernel never writes them). Against the CPU
//! HF-construction reference (`rope_zero_tail_hf_ref` in
//! crates/hipfire-arch-lfm3/src/forward.rs) the gates are: the batched kernel
//! adds no deviation beyond the singleton's own, and the absolute error stays
//! under an absolute bound. The GPU libm and the CPU libm differ per cos/pow
//! call, cancellation in q0*cos - q1*sin amplifies that at the output scale,
//! and the GPU f32 argument reduction loses precision at large positions, so
//! the singleton itself deviates from the CPU reference by far more than 1
//! output ULP; a strict 1-output-ULP gate against the CPU reference fails for
//! the singleton too.
//!
//! Geometries: the LFM3 full-attention shape (16Q/4K, head_dim 128,
//! rope_angles 32, theta 1e6) at batch 1..=64 with distinct per-row positions
//! `b*37` (row 0 sits at effective position 0 when pos_offset = 0), plus two
//! extra shapes that exercise the grid-stride loops (rope_angles above the
//! block size, a K loop above one block, head_dim/2 above 2*rope_angles).
//!
//! `#[ignore]`d: needs a GPU with a working HIP toolchain. Run explicitly:
//!
//!   cargo test -p rdna-compute --release --features deltanet \
//!       --test rope_zero_tail_batched_parity -- --ignored --nocapture
//!
//! With `HIPFIRE_BLOB_FORCE=1` every launch goes through the kernarg blob
//! path, which executes the production blob builder
//! (`Gpu::rope_zero_tail_batched_blob`, crates/rdna-compute/src/norm.rs) on
//! the GPU. HIP reads the explicit args from the blob at the code-object
//! offsets; a wrong layout gives wrong output or a fault, which this
//! oracle catches (HIPF-1629, review HIPF-1628 S1, HIPF-1650 S1):
//!
//!   HIPFIRE_BLOB_FORCE=1 cargo test -p rdna-compute --release --features deltanet \
//!       --test rope_zero_tail_batched_parity -- --ignored --nocapture

#![cfg(feature = "deltanet")]

use rdna_compute::{DType, Gpu, GpuTensor};

const THETA: f32 = 1e6;

/// Absolute bound for the error against the CPU HF reference, per batch.
/// Measured: 3.4e-4 on gfx90c/gfx1036 (hip-verify) and 6.03e-4 on gfx1151
/// (halo), at positions up to 2336. Wrong math gives O(1) errors, so this
/// bound keeps a wide margin.
const MAX_ABS_VS_CPU: f64 = 2e-3;

#[derive(Clone, Copy)]
struct Geometry {
    nhq: usize,
    nhk: usize,
    hd: usize,
    ra: usize,
}

/// The LFM3 full-attention shape (partial_rotary_factor = 0.5).
const LFM3: Geometry = Geometry {
    nhq: 16,
    nhk: 4,
    hd: 128,
    ra: 32,
};

/// Deterministic values in [-2, 2).
fn fill(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 2.0
        })
        .collect()
}

fn write(gpu: &Gpu, t: &GpuTensor, data: &[f32]) {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
}

fn download(gpu: &Gpu, t: &GpuTensor) -> Vec<f32> {
    gpu.download_f32(t).expect("download")
}

/// Monotonic bit mapping of an f32 for ULP distance.
fn mono(f: f32) -> i64 {
    let b = f.to_bits();
    if b & 0x8000_0000 != 0 {
        !(b) as i64
    } else {
        (b | 0x8000_0000) as i64
    }
}

/// ULP distance between two f32 values. Equal values (including +0/-0) are 0.
fn ulp_diff(a: f32, b: f32) -> u64 {
    if a == b {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    (mono(a) - mono(b)).unsigned_abs()
}

/// CPU reference: HF construction (inv_freq zero-pad, freqs, cat(freqs,
/// freqs), x * cos + rotate_half(x) * sin). Mirrors `rope_zero_tail_hf_ref`
/// in crates/hipfire-arch-lfm3/src/forward.rs, parameterized by geometry.
/// Operates on one row of `n_heads` heads in place.
fn hf_ref_row(x: &mut [f32], n_heads: usize, g: Geometry, pos: i32) {
    let dim = g.hd;
    let half = dim / 2;
    // inv_freq: arange(0, 2*rope_angles, 2) / dim, then zero-pad to dim/2.
    let mut inv_freq = vec![0.0f32; half];
    for (i, f) in inv_freq.iter_mut().enumerate().take(g.ra) {
        *f = 1.0 / THETA.powf((2.0 * i as f32) / dim as f32);
    }
    // freqs = pos * inv_freq; emb = cat(freqs, freqs) -> cos/sin [dim].
    let mut cos = vec![0.0f32; dim];
    let mut sin = vec![0.0f32; dim];
    for d in 0..half {
        let angle = pos as f32 * inv_freq[d];
        cos[d] = angle.cos();
        sin[d] = angle.sin();
        cos[d + half] = angle.cos();
        sin[d + half] = angle.sin();
    }
    // rotate_half(x) = cat(-x[half:], x[:half]).
    for h in 0..n_heads {
        let base = h * dim;
        let mut out = vec![0.0f32; dim];
        for d in 0..dim {
            let rot = if d < half {
                -x[base + d + half]
            } else {
                x[base + d - half]
            };
            out[d] = x[base + d] * cos[d] + rot * sin[d];
        }
        x[base..base + dim].copy_from_slice(&out);
    }
}

struct MaxDiff {
    max_ulp: u64,
    max_rel: f32,
    max_abs: f64,
    bit_mismatches: usize,
    worst: (usize, usize, f32, f32), // (row, flat index, got, want)
}

impl MaxDiff {
    fn new() -> Self {
        MaxDiff {
            max_ulp: 0,
            max_rel: 0.0,
            max_abs: 0.0,
            bit_mismatches: 0,
            worst: (0, 0, 0.0, 0.0),
        }
    }

    fn observe(&mut self, row: usize, idx: usize, got: f32, want: f32) {
        if got.to_bits() != want.to_bits() {
            self.bit_mismatches += 1;
        }
        let d = ulp_diff(got, want);
        if d > self.max_ulp {
            self.max_ulp = d;
            self.worst = (row, idx, got, want);
        }
        let abs = (got as f64 - want as f64).abs();
        if abs > self.max_abs {
            self.max_abs = abs;
        }
        if want != 0.0 {
            let rel = ((got - want) / want).abs();
            if rel > self.max_rel {
                self.max_rel = rel;
            }
        }
    }
}

fn check_batch(gpu: &mut Gpu, g: Geometry, batch: usize, pos_offset: i32, tag: &str) {
    let half = g.hd / 2;
    let q_row = g.nhq * g.hd;
    let k_row = g.nhk * g.hd;
    let q_len = batch * q_row;
    let k_len = batch * k_row;
    let mut seed = 0x5eed_0000u64
        .wrapping_add((batch as u64).wrapping_mul(977))
        .wrapping_add(((pos_offset as i64) as u64).wrapping_mul(31));
    let q0 = fill(&mut seed, q_len);
    let k0 = fill(&mut seed, k_len);
    // Distinct per-row positions. Row 0 sits at position 0, so the
    // zero-offset config runs effective position 0.
    let positions: Vec<i32> = (0..batch).map(|b| b as i32 * 37).collect();

    let alloc = |gpu: &mut Gpu, n: usize| gpu.upload_f32(&vec![0.0f32; n], &[n]).unwrap();
    let q_b = alloc(gpu, q_len);
    let k_b = alloc(gpu, k_len);
    write(gpu, &q_b, &q0);
    write(gpu, &k_b, &k0);
    // positions holds raw i32 values; the launcher passes only the buffer
    // pointer and the kernel reads it as `const int*`, so an F32-typed
    // allocation (4 bytes per element) carrying the i32 bit patterns is
    // the same device bytes production uploads.
    let pos_t = gpu
        .alloc_tensor(&[batch], DType::F32)
        .expect("positions alloc");
    let pos_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_ne_bytes()).collect();
    gpu.hip
        .memcpy_htod(&pos_t.buf, &pos_bytes)
        .expect("positions htod");

    gpu.rope_zero_tail_f32_batched(
        &q_b, &k_b, &pos_t, g.nhq, g.nhk, g.hd, g.ra, THETA, batch, pos_offset,
    )
    .expect("batched launch");
    gpu.hip.device_synchronize().expect("sync");
    let q_got = download(gpu, &q_b);
    let k_got = download(gpu, &k_b);

    if batch == 4 && pos_offset != 0 {
        // The tape fixes the offset, not the positions behind its device pointer.
        let previous = std::mem::replace(
            &mut gpu.replay,
            rdna_compute::replay::ReplayController::new_manual_pm4(),
        );
        gpu.replay.set_forward_eligible(true);
        write(gpu, &pos_t, &[0.0; 4]);
        gpu.replay.begin_capture().unwrap();
        gpu.rope_zero_tail_f32_batched(
            &q_b, &k_b, &pos_t, g.nhq, g.nhk, g.hd, g.ra, THETA, batch, pos_offset,
        )
        .unwrap();
        gpu.replay.finish_capture().unwrap();
        gpu.hip.device_synchronize().unwrap();
        assert_eq!(gpu.replay.recorded_launches().len(), 1);
        write(gpu, &q_b, &q0);
        write(gpu, &k_b, &k0);
        gpu.hip.memcpy_htod(&pos_t.buf, &pos_bytes).unwrap();
        gpu.replay_recorded_hip_prefix(1).unwrap();
        gpu.hip.device_synchronize().unwrap();
        gpu.replay = previous;
        for (tensor, expected) in [(&q_b, &q_got), (&k_b, &k_got)] {
            assert!(download(gpu, tensor)
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    // Zero-tail pass-through is exact: the kernel never writes the dims
    // [ra, half) and [half + ra, hd) of each head, so the output bits there
    // must equal the input bits.
    for b in 0..batch {
        for h in 0..g.nhq {
            let base = b * q_row + h * g.hd;
            for d in g.ra..half {
                assert_eq!(
                    q_got[base + d].to_bits(),
                    q0[base + d].to_bits(),
                    "{tag} batch={batch}: Q zero-tail dim changed at row {b} head {h} dim {d}"
                );
                assert_eq!(
                    q_got[base + half + d].to_bits(),
                    q0[base + half + d].to_bits(),
                    "{tag} batch={batch}: Q zero-tail dim changed at row {b} head {h} dim {}",
                    half + d
                );
            }
        }
        for h in 0..g.nhk {
            let base = b * k_row + h * g.hd;
            for d in g.ra..half {
                assert_eq!(
                    k_got[base + d].to_bits(),
                    k0[base + d].to_bits(),
                    "{tag} batch={batch}: K zero-tail dim changed at row {b} head {h} dim {d}"
                );
                assert_eq!(
                    k_got[base + half + d].to_bits(),
                    k0[base + half + d].to_bits(),
                    "{tag} batch={batch}: K zero-tail dim changed at row {b} head {h} dim {}",
                    half + d
                );
            }
        }
    }

    let mut vs_singleton = MaxDiff::new();
    let mut vs_cpu_batched = MaxDiff::new();
    let mut vs_cpu_singleton = MaxDiff::new();
    for b in 0..batch {
        let pos = positions[b] + pos_offset;
        // Singleton reference at this row's own position.
        let q_s = alloc(gpu, q_row);
        let k_s = alloc(gpu, k_row);
        write(gpu, &q_s, &q0[b * q_row..(b + 1) * q_row]);
        write(gpu, &k_s, &k0[b * k_row..(b + 1) * k_row]);
        let pos_buf = gpu.hip.malloc(4).expect("pos_buf malloc");
        gpu.hip
            .memcpy_htod(&pos_buf, &pos.to_ne_bytes())
            .expect("pos htod");
        gpu.rope_zero_tail_f32(&q_s, &k_s, &pos_buf, g.nhq, g.nhk, g.hd, g.ra, THETA)
            .expect("singleton launch");
        gpu.hip.device_synchronize().expect("sync");
        let _ = gpu.hip.free(pos_buf);
        let q_ref = download(gpu, &q_s);
        let k_ref = download(gpu, &k_s);
        for i in 0..q_row {
            vs_singleton.observe(b, i, q_got[b * q_row + i], q_ref[i]);
        }
        for i in 0..k_row {
            vs_singleton.observe(b, q_row + i, k_got[b * k_row + i], k_ref[i]);
        }
        // CPU HF-construction reference at the same position. The GPU libm
        // and the CPU libm differ per cos/pow call, cancellation amplifies
        // that at the output scale, and the GPU f32 argument reduction loses
        // precision at large positions, so the singleton itself deviates from
        // this reference by far more than 1 output ULP. The gates are: the
        // batched kernel adds no deviation beyond the singleton's own, and
        // the absolute error stays under MAX_ABS_VS_CPU (wrong math gives
        // O(1) errors).
        let mut q_cpu = q0[b * q_row..(b + 1) * q_row].to_vec();
        let mut k_cpu = k0[b * k_row..(b + 1) * k_row].to_vec();
        hf_ref_row(&mut q_cpu, g.nhq, g, pos);
        hf_ref_row(&mut k_cpu, g.nhk, g, pos);
        for i in 0..q_row {
            vs_cpu_batched.observe(b, i, q_got[b * q_row + i], q_cpu[i]);
            vs_cpu_singleton.observe(b, i, q_ref[i], q_cpu[i]);
        }
        for i in 0..k_row {
            vs_cpu_batched.observe(b, q_row + i, k_got[b * k_row + i], k_cpu[i]);
            vs_cpu_singleton.observe(b, q_row + i, k_ref[i], k_cpu[i]);
        }
    }

    println!(
        "{tag} batch={batch:2} pos_offset={pos_offset:2}: vs singleton max_ulp={} bit_mismatch={} | vs cpu: batched max_ulp={} max_abs={:.2e} | singleton max_ulp={} max_abs={:.2e}",
        vs_singleton.max_ulp,
        vs_singleton.bit_mismatches,
        vs_cpu_batched.max_ulp,
        vs_cpu_batched.max_abs,
        vs_cpu_singleton.max_ulp,
        vs_cpu_singleton.max_abs
    );
    assert!(
        vs_singleton.bit_mismatches == 0,
        "{tag} batch={batch}: batched kernel is not bit-equal to the singleton ({} bit mismatches, worst {} ULP at row {} idx {}, got {:e}, want {:e})",
        vs_singleton.bit_mismatches,
        vs_singleton.max_ulp,
        vs_singleton.worst.0,
        vs_singleton.worst.1,
        vs_singleton.worst.2,
        vs_singleton.worst.3
    );
    assert!(
        vs_cpu_batched.max_ulp <= vs_cpu_singleton.max_ulp + 1,
        "{tag} batch={batch}: batched kernel deviates from the CPU HF reference more than the singleton does ({} vs {} ULP)",
        vs_cpu_batched.max_ulp,
        vs_cpu_singleton.max_ulp
    );
    assert!(
        vs_cpu_batched.max_rel <= vs_cpu_singleton.max_rel + 1e-6,
        "{tag} batch={batch}: batched kernel relative error vs the CPU HF reference ({:.2e}) exceeds the singleton's own ({:.2e})",
        vs_cpu_batched.max_rel,
        vs_cpu_singleton.max_rel
    );
    assert!(
        vs_cpu_batched.max_abs <= MAX_ABS_VS_CPU,
        "{tag} batch={batch}: batched kernel absolute error vs the CPU HF reference is {:.2e}, above the bound {:.2e}",
        vs_cpu_batched.max_abs,
        MAX_ABS_VS_CPU
    );
}

/// Batch range override for splitting the oracle across short GPU holds:
/// HIPFIRE_ROPE_BATCH_MIN / HIPFIRE_ROPE_BATCH_MAX (default 1..=64).
fn batch_range() -> (usize, usize) {
    let lo = std::env::var("HIPFIRE_ROPE_BATCH_MIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    let hi = std::env::var("HIPFIRE_ROPE_BATCH_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    (lo, hi.max(lo))
}

#[test]
#[ignore = "needs a GPU"]
fn rope_zero_tail_batched_offset_config() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch: {}", gpu.arch);
    let (lo, hi) = batch_range();
    for batch in lo..=hi {
        check_batch(&mut gpu, LFM3, batch, 5, "offset");
    }
    println!(
        "PASS: batch {lo}..={hi}, pos_offset=5, LFM3 geometry: bit-equal to the singleton; same deviation as the singleton vs the CPU HF reference"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn rope_zero_tail_batched_zero_offset_config() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch: {}", gpu.arch);
    let (lo, hi) = batch_range();
    for batch in lo..=hi {
        check_batch(&mut gpu, LFM3, batch, 0, "zero-offset");
    }
    println!(
        "PASS: batch {lo}..={hi}, pos_offset=0 (row 0 at effective position 0), LFM3 geometry: bit-equal to the singleton; same deviation as the singleton vs the CPU HF reference"
    );
}

/// Extra shapes that exercise the grid-stride loops the LFM3 shape never
/// takes: a K loop above one 256-thread block and head_dim/2 above
/// 2*rope_angles (16Q/10K, head_dim 160, rope_angles 32), and an LDS fill
/// loop above one block (2Q/1K, head_dim 1024, rope_angles 300).
#[test]
#[ignore = "needs a GPU"]
fn rope_zero_tail_batched_extra_geometries() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch: {}", gpu.arch);
    let geometries = [
        (
            "g1-16q10k-hd160-ra32",
            Geometry {
                nhq: 16,
                nhk: 10,
                hd: 160,
                ra: 32,
            },
        ),
        (
            "g2-2q1k-hd1024-ra300",
            Geometry {
                nhq: 2,
                nhk: 1,
                hd: 1024,
                ra: 300,
            },
        ),
    ];
    for (tag, g) in geometries {
        for batch in 1..=8usize {
            check_batch(&mut gpu, g, batch, 5, tag);
        }
        println!("PASS: {tag}, batch 1..=8, pos_offset=5: bit-equal to the singleton; same deviation as the singleton vs the CPU HF reference");
    }
}
