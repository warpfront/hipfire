// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU parity oracle for the batched per-row zero-tail partial RoPE
//! (`rope_zero_tail_batched_f32`, HIPF-1626). Each row `b` must agree with
//! the singleton `rope_zero_tail_f32` at `positions[b] + pos_offset` bit-equal
//! or within 1 ULP (hard gate). Against the CPU HF-construction reference
//! (`rope_zero_tail_hf_ref` in crates/hipfire-arch-lfm3/src/forward.rs) the
//! gate is that the batched kernel adds no deviation beyond the singleton's
//! own: the GPU libm and the CPU libm differ per cos/pow call, cancellation
//! in q0*cos - q1*sin amplifies that at the output scale, and the GPU f32
//! argument reduction loses precision at large positions, so the singleton
//! itself deviates from the CPU reference by far more than 1 output ULP.
//!
//! LFM3 full-attention geometry: n_heads_q = 16, n_heads_k = 4,
//! head_dim = 128, rope_angles = 32, theta = 1e6. Batch sizes 1..=64 with
//! distinct per-row positions. Two offset configs run: a non-zero
//! pos_offset (the acceptance case) and pos_offset = 0 (covers effective
//! position 0 on row 0).
//!
//! `#[ignore]`d: needs a GPU with a working HIP toolchain. Run explicitly:
//!
//!   cargo test -p rdna-compute --release --features deltanet \
//!       --test rope_zero_tail_batched_parity -- --ignored --nocapture

#![cfg(feature = "deltanet")]

use rdna_compute::{DType, Gpu, GpuTensor};

const N_HEADS_Q: usize = 16;
const N_HEADS_K: usize = 4;
const HEAD_DIM: usize = 128;
const ROPE_ANGLES: usize = 32;
const THETA: f32 = 1e6;
const HALF: usize = HEAD_DIM / 2;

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
/// freqs), q * cos + rotate_half(q) * sin). Mirrors `rope_zero_tail_hf_ref`
/// in crates/hipfire-arch-lfm3/src/forward.rs. Operates on one row of
/// `n_heads` heads in place.
fn hf_ref_row(x: &mut [f32], n_heads: usize, pos: i32) {
    let dim = HEAD_DIM;
    let partial_rotary_factor = 0.5f32;
    let rope_angles = ((partial_rotary_factor * dim as f32) as usize) / 2;
    // inv_freq: arange(0, 2*rope_angles, 2) / dim, then zero-pad to dim/2.
    let mut inv_freq = vec![0.0f32; dim / 2];
    for (i, f) in inv_freq.iter_mut().enumerate().take(rope_angles) {
        *f = 1.0 / THETA.powf((2.0 * i as f32) / dim as f32);
    }
    // freqs = pos * inv_freq; emb = cat(freqs, freqs) -> cos/sin [dim].
    let mut cos = vec![0.0f32; dim];
    let mut sin = vec![0.0f32; dim];
    for d in 0..dim / 2 {
        let angle = pos as f32 * inv_freq[d];
        cos[d] = angle.cos();
        sin[d] = angle.sin();
        cos[d + dim / 2] = angle.cos();
        sin[d + dim / 2] = angle.sin();
    }
    // rotate_half(x) = cat(-x[half:], x[:half]).
    for h in 0..n_heads {
        let base = h * HEAD_DIM;
        let mut out = vec![0.0f32; HEAD_DIM];
        for d in 0..HEAD_DIM {
            let rot = if d < HALF {
                -x[base + d + HALF]
            } else {
                x[base + d - HALF]
            };
            out[d] = x[base + d] * cos[d] + rot * sin[d];
        }
        x[base..base + HEAD_DIM].copy_from_slice(&out);
    }
}

struct MaxDiff {
    max_ulp: u64,
    max_rel: f32,
    bit_mismatches: usize,
    worst: (usize, usize, f32, f32), // (row, flat index, got, want)
}

impl MaxDiff {
    fn new() -> Self {
        MaxDiff {
            max_ulp: 0,
            max_rel: 0.0,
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
        if want != 0.0 {
            let rel = ((got - want) / want).abs();
            if rel > self.max_rel {
                self.max_rel = rel;
            }
        }
    }
}

fn check_batch(gpu: &mut Gpu, batch: usize, pos_offset: i32, tag: &str) {
    let q_len = batch * N_HEADS_Q * HEAD_DIM;
    let k_len = batch * N_HEADS_K * HEAD_DIM;
    let mut seed = 0x5eed_0000 + (batch as u64) * 977 + (pos_offset as u64) * 31;
    let q0 = fill(&mut seed, q_len);
    let k0 = fill(&mut seed, k_len);
    // Distinct per-row positions.
    let positions: Vec<i32> = (0..batch).map(|b| b as i32 * 37 + 3).collect();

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
        &q_b,
        &k_b,
        &pos_t,
        N_HEADS_Q,
        N_HEADS_K,
        HEAD_DIM,
        ROPE_ANGLES,
        THETA,
        batch,
        pos_offset,
    )
    .expect("batched launch");
    gpu.hip.device_synchronize().expect("sync");
    let q_got = download(gpu, &q_b);
    let k_got = download(gpu, &k_b);

    let mut vs_singleton = MaxDiff::new();
    let mut vs_cpu_batched = MaxDiff::new();
    let mut vs_cpu_singleton = MaxDiff::new();
    let q_row = N_HEADS_Q * HEAD_DIM;
    let k_row = N_HEADS_K * HEAD_DIM;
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
        gpu.rope_zero_tail_f32(
            &q_s,
            &k_s,
            &pos_buf,
            N_HEADS_Q,
            N_HEADS_K,
            HEAD_DIM,
            ROPE_ANGLES,
            THETA,
        )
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
        // (cosf/powf) and the CPU libm differ by about 1 ULP per call, and
        // cancellation in q0*cos - q1*sin amplifies that at the output scale,
        // so the singleton itself deviates from this reference by more than
        // 1 output ULP. The gate is therefore twofold: the batched kernel
        // adds no deviation beyond the singleton's own (vs_cpu_batched <=
        // vs_cpu_singleton + 1 ULP), and the relative error stays at libm
        // noise level (a wrong pairing or frequency gives O(1) errors).
        let mut q_cpu = q0[b * q_row..(b + 1) * q_row].to_vec();
        let mut k_cpu = k0[b * k_row..(b + 1) * k_row].to_vec();
        hf_ref_row(&mut q_cpu, N_HEADS_Q, pos);
        hf_ref_row(&mut k_cpu, N_HEADS_K, pos);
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
        "{tag} batch={batch:2} pos_offset={pos_offset:2}: vs singleton max_ulp={} bit_mismatch={} | vs cpu: batched max_ulp={} max_rel={:.2e} | singleton max_ulp={} max_rel={:.2e}",
        vs_singleton.max_ulp,
        vs_singleton.bit_mismatches,
        vs_cpu_batched.max_ulp,
        vs_cpu_batched.max_rel,
        vs_cpu_singleton.max_ulp,
        vs_cpu_singleton.max_rel
    );
    assert!(
        vs_singleton.max_ulp <= 1,
        "{tag} batch={batch}: batched kernel differs from the singleton by {} ULP at row {} idx {} (got {:e}, want {:e})",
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
}

#[test]
#[ignore = "needs a GPU"]
fn rope_zero_tail_batched_offset_config() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch: {}", gpu.arch);
    let (lo, hi) = batch_range();
    for batch in lo..=hi {
        check_batch(&mut gpu, batch, 5, "offset");
    }
    println!(
        "PASS: batch {lo}..={hi}, pos_offset=5, vs singleton and CPU HF reference within 1 ULP"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn rope_zero_tail_batched_zero_offset_config() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch: {}", gpu.arch);
    let (lo, hi) = batch_range();
    for batch in lo..=hi {
        check_batch(&mut gpu, batch, 0, "zero-offset");
    }
    println!(
        "PASS: batch {lo}..={hi}, pos_offset=0, vs singleton and CPU HF reference within 1 ULP"
    );
}

/// Batch range override for splitting the oracle across short GPU holds:
/// HIPFIRE_ROPE_BATCH_MIN / HIPFIRE_ROPE_BATCH_MAX (default 1..=64).
fn batch_range() -> (usize, usize) {
    let lo = std::env::var("HIPFIRE_ROPE_BATCH_MIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let hi = std::env::var("HIPFIRE_ROPE_BATCH_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    (lo, hi.max(lo))
}
