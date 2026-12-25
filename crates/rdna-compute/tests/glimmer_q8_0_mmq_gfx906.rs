// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1727: on gfx906 the Muse Glimmer 1.5 lm_head class (wide Q8_0
//! weight, K % 128 == 0, decode/verify batch n <= 16) routes to the new
//! wave64 dp4a Q8_0 MMQ kernel (`gemm_q8_0_mmq_gfx906_batched`) instead
//! of the HIPF-1678 `gemm_q8_0_batched_wide_exact` arm it sits before.
//! This test pins the routing contract and the kernel's numerics on the
//! MI50:
//!
//! - HEAD CLASS: `gemm_q8_0_batched_f32_chunked` holds the exact bytes
//!   of a direct `gemm_q8_0_mmq_gfx906_batched` call (the arm fires; a
//!   vacuous pass is a failure), and those bytes DIFFER from the
//!   wide_exact route (the numerics really changed: Q8_1 activations +
//!   per-32-K dp4a fold order).
//! - NUMERICS: the direct call is BIT-EXACT against a CPU reference
//!   that replicates the kernel header's invariant 6 contract:
//!   per 32-K block b, ascending, acc = fma(RN(w_scale[b] * d_x[b]),
//!   (float)dot32_b, acc) from +0, where the activation side replicates
//!   `quantize_q8_1_mmq_ds4` exactly (per-32-K amax, d = amax/127,
//!   q = lrintf(clamp(x * (1/d), -127, 127)), d stored as f16) and w_scale is
//!   the weight's f16 scale read exactly. Tolerance: 0 (bit-exact); the
//!   assert reports the max abs diff and mismatched word count.
//! - OUT OF CLASS: K % 128 != 0 at head M keeps the wide_exact bytes;
//!   n = 17 and small M keep the scalar `gemm_q8_0_batched` bytes; a
//!   misaligned weight base keeps the wide_exact bytes (the kernel's
//!   dword loads need 4-byte alignment).
//! - VARIANTS: M % 128 == 0 with n % mmq_x == 0 takes the `_full_set_`
//!   variant; odd tails (M = 32832 = 256*128 + 64, n = 3) take the
//!   checked `_x{N}` variant with row/col clamps.
//! - INDEPENDENT COVERAGE: direct launcher calls at (M, K, N) =
//!   (128, 384, 16), (129, 384, 9), (129, 384, 65) — shapes the gate
//!   never routes — bit-exact against the CPU reference with Y
//!   pre-filled with a nonzero sentinel (full-set store, row clamp,
//!   second column tile).
//!
//! `#[ignore]`d: needs a HIP GPU. Run explicitly on the MI50:
//!
//!   cargo test -p rdna-compute --release --test glimmer_q8_0_mmq_gfx906 -- --ignored

use rdna_compute::{DType, Gpu, GpuTensor};

const M_HEAD: usize = 32832; // 256*128 + 64: >= 32768, odd 128-row tail (row clamp)
const M_FULL: usize = 32768; // % 128 == 0: _full_set_ variant at n % mmq_x == 0
const K_HEAD: usize = 2688; // 21*128: > 1536, % 128 == 0, != 2560 (the shared-k arm)
const K_WIDE_ONLY: usize = 2592; // > 1536, % 32 == 0, % 128 != 0: wide_exact keeps it
const K_WIDE_64: usize = 1600; // > 1536, % 64 == 0, % 128 == 64: kills the k%128->k%64 mutant
const M_SMALL: usize = 97; // odd, below the class's m >= 32768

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

/// Synthetic Q8_0 weight: per 32 K-elements a f16 scale + 32 int8 quants
/// (34 B), the layout `gemm_q8_0_batched*` and the MMQ kernel read.
fn make_q8_0_weight(gpu: &mut Gpu, m: usize, k: usize, seed: &mut u64) -> GpuTensor {
    let mut w = Vec::with_capacity(m * (k / 32) * 34);
    for _ in 0..m * (k / 32) {
        w.extend_from_slice(&(0x2800u16 + (next(seed) % 0x0800) as u16).to_le_bytes());
        w.extend((0..32).map(|_| next(seed) as u8));
    }
    gpu.upload_raw(&w, &[w.len()]).expect("upload w")
}

/// F32 activations in [-1, 1) with both signs; the first 32-K sub-block
/// of token 0 is all zeros to exercise the d == 0 quantizer path (the
/// rest of the row stays nonzero so no route degenerates to all-zero
/// output).
fn make_x(gpu: &mut Gpu, n: usize, k: usize, seed: &mut u64) -> (GpuTensor, Vec<f32>) {
    let mut x: Vec<f32> = (0..n * k)
        .map(|_| {
            let mag = (next(seed) % 0x0100_0000) as f32 / 0x0100_0000 as f32;
            if next(seed) & 1 == 0 {
                mag
            } else {
                -mag
            }
        })
        .collect();
    for v in x.iter_mut().take(32) {
        *v = 0.0;
    }
    let t = gpu.upload_f32(&x, &[n, k]).expect("upload x");
    (t, x)
}

/// CPU reference for the kernel header's invariant 6, replicating
/// `quantize_q8_1_mmq_ds4` (per-32-K amax over the token row, d =
/// amax/127, id = 1/d, q = lrintf(clamp(x*id, -127, 127)), d stored as
/// f16) and the Q8_0 weight layout (f16 scale + 32 int8 per 34-B block).
/// Returns Y[n, m] row-major.
fn cpu_reference(w: &[u8], x: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let row_stride = (k / 32) * 34;
    let mut y = vec![0.0f32; n * m];
    for token in 0..n {
        let xr = &x[token * k..(token + 1) * k];
        // Per-32-K activation sub-block: d (f16-rounded) and quants.
        let mut d_x = vec![0.0f32; k / 32];
        let mut xq = vec![0i8; k];
        for b in 0..k / 32 {
            let blk = &xr[b * 32..(b + 1) * 32];
            let amax = blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let d = if amax > 1.0e-20 { amax / 127.0 } else { 0.0 };
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            for (i, &v) in blk.iter().enumerate() {
                let q = (v * id).clamp(-127.0, 127.0).round_ties_even() as i8;
                xq[b * 32 + i] = q;
            }
            // ds4 stores (_Float16)d; the kernel reads it back exactly.
            d_x[b] = half::f16::from_f32(d).to_f32();
        }
        for row in 0..m {
            let wr = &w[row * row_stride..(row + 1) * row_stride];
            let mut acc = 0.0f32;
            for b in 0..k / 32 {
                let ws =
                    half::f16::from_bits(u16::from_le_bytes([wr[b * 34], wr[b * 34 + 1]])).to_f32();
                let mut dot = 0i32;
                for i in 0..32 {
                    dot += (wr[b * 34 + 2 + i] as i8 as i32) * (xq[b * 32 + i] as i32);
                }
                // fma(RN(ws * d_x), (float)dot, acc); |dot| < 2^22 so the
                // int->float conversion is exact.
                acc = (ws * d_x[b]).mul_add(dot as f32, acc);
            }
            y[token * m + row] = acc;
        }
    }
    y
}

fn download_raw(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    let mut v = vec![0u8; t.buf.size()];
    gpu.hip.memcpy_dtoh(&mut v, &t.buf).expect("download raw");
    v
}

fn check_head_class(gpu: &mut Gpu, seed: &mut u64) {
    let w = make_q8_0_weight(gpu, M_HEAD, K_HEAD, seed);
    let w_bytes = download_raw(gpu, &w);
    for n in [1usize, 2, 3, 8, 9, 16] {
        let (x, x_host) = make_x(gpu, n, K_HEAD, seed);
        let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
        gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, K_HEAD, n)
            .expect("chunked call");
        let got = bits(gpu, &y);

        // The arm fires: byte-equal to a direct MMQ launcher call.
        let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
        gpu.gemm_q8_0_mmq_gfx906_batched(&w, &x, &y_ref, M_HEAD, K_HEAD, n)
            .expect("direct mmq call");
        assert_eq!(
            got,
            bits(gpu, &y_ref),
            "head class n={n}: chunked call must hold the direct Q8_0 MMQ gfx906 bytes"
        );

        // Non-vacuous: the MMQ bytes differ from the wide_exact route
        // (Q8_1 activations + dp4a fold order change the numerics).
        let y_wide = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y wide");
        gpu.gemm_q8_0_batched_wide_exact(&w, &x, &y_wide, M_HEAD, K_HEAD, n)
            .expect("wide_exact call");
        assert_ne!(
            got,
            bits(gpu, &y_wide),
            "head class n={n}: MMQ bytes must differ from the wide_exact route"
        );

        // Bit-exact against the CPU reference (tolerance 0).
        if n <= 8 {
            let want = cpu_reference(&w_bytes, &x_host, M_HEAD, K_HEAD, n);
            let got_f: Vec<f32> = got.iter().map(|&b| f32::from_bits(b)).collect();
            let mut max_diff = 0.0f32;
            let mut mismatched = 0usize;
            for (a, b) in got_f.iter().zip(want.iter()) {
                if a.to_bits() != b.to_bits() {
                    mismatched += 1;
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            assert_eq!(
                mismatched, 0,
                "head class n={n}: CPU reference must be bit-exact \
                 (tolerance 0); mismatched={mismatched} max_abs_diff={max_diff:e}",
            );
        }
    }
}

fn check_full_variant(gpu: &mut Gpu, seed: &mut u64) {
    // M % 128 == 0 and n % mmq_x == 0: the `_full_set_` variant.
    let w = make_q8_0_weight(gpu, M_FULL, K_HEAD, seed);
    for n in [8usize, 16] {
        let (x, _) = make_x(gpu, n, K_HEAD, seed);
        let y = gpu.zeros(&[n * M_FULL], DType::F32).expect("alloc y");
        gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_FULL, K_HEAD, n)
            .expect("chunked call");
        let y_ref = gpu.zeros(&[n * M_FULL], DType::F32).expect("alloc y ref");
        gpu.gemm_q8_0_mmq_gfx906_batched(&w, &x, &y_ref, M_FULL, K_HEAD, n)
            .expect("direct mmq call");
        assert_eq!(
            bits(gpu, &y),
            bits(gpu, &y_ref),
            "full variant n={n}: chunked call must hold the direct MMQ bytes"
        );
    }
}

fn check_out_of_class(gpu: &mut Gpu, seed: &mut u64) {
    // K % 32 == 0 but % 128 != 0 at head M: the MMQ gate does not fire;
    // the HIPF-1678 wide_exact arm keeps the class.
    let w = make_q8_0_weight(gpu, M_HEAD, K_WIDE_ONLY, seed);
    let n = 8usize;
    let (x, _) = make_x(gpu, n, K_WIDE_ONLY, seed);
    let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, K_WIDE_ONLY, n)
        .expect("chunked call");
    let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched_wide_exact(&w, &x, &y_ref, M_HEAD, K_WIDE_ONLY, n)
        .expect("wide_exact call");
    assert_eq!(
        bits(gpu, &y),
        bits(gpu, &y_ref),
        "K % 128 != 0 at head M: must keep the wide_exact bytes"
    );

    // K = 1600: % 64 == 0 but % 128 == 64 at head M. The MMQ gate must
    // still refuse (its window is 128 K) and wide_exact keeps the class —
    // on hardware this kills the k % 128 -> k % 64 gate mutant, which the
    // pure boundary list also covers (HIPF-1783 review).
    let w = make_q8_0_weight(gpu, M_HEAD, K_WIDE_64, seed);
    let (x, _) = make_x(gpu, n, K_WIDE_64, seed);
    let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, K_WIDE_64, n)
        .expect("chunked call");
    let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched_wide_exact(&w, &x, &y_ref, M_HEAD, K_WIDE_64, n)
        .expect("wide_exact call");
    assert_eq!(
        bits(gpu, &y),
        bits(gpu, &y_ref),
        "K=1600 (% 64 == 0, % 128 == 64) at head M: must keep the wide_exact bytes"
    );

    // n = 17: above the arm's n <= 16 bound, scalar in every arm order.
    let w = make_q8_0_weight(gpu, M_HEAD, K_HEAD, seed);
    let n = 17usize;
    let (x, _) = make_x(gpu, n, K_HEAD, seed);
    let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, K_HEAD, n)
        .expect("chunked call");
    let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched(&w, &x, &y_ref, M_HEAD, K_HEAD, n)
        .expect("scalar call");
    assert_eq!(
        bits(gpu, &y),
        bits(gpu, &y_ref),
        "head class n=17: above n <= 16 must keep the scalar batched bytes"
    );

    // Small M at n = 4: below the class's m >= 32768, scalar.
    let w = make_q8_0_weight(gpu, M_SMALL, K_HEAD, seed);
    let n = 4usize;
    let (x, _) = make_x(gpu, n, K_HEAD, seed);
    let y = gpu.zeros(&[n * M_SMALL], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_SMALL, K_HEAD, n)
        .expect("chunked call");
    let y_ref = gpu.zeros(&[n * M_SMALL], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched(&w, &x, &y_ref, M_SMALL, K_HEAD, n)
        .expect("scalar call");
    assert_eq!(
        bits(gpu, &y),
        bits(gpu, &y_ref),
        "small M n=4: out of the head class must keep the scalar bytes"
    );
}

/// Independent coverage (HIPF-1783 review should-fix): direct
/// `gemm_q8_0_mmq_gfx906_batched` calls at shapes the decode/verify gate
/// never routes, each compared BIT-EXACT (tolerance 0) against the CPU
/// reference, with Y pre-filled with a nonzero per-element sentinel — a
/// kernel that skips an output element leaves the sentinel behind.
/// (128, 384, 16): M % 128 == 0 and n == mmq_x -> the full-set store.
/// (129, 384, 9): odd M tail -> the row clamp. (129, 384, 65): n = 65 ->
/// mmq_x = 64, the second column tile with a 1-column tail.
fn check_independent_coverage(gpu: &mut Gpu, seed: &mut u64) {
    for (m, k, n) in [
        (128usize, 384usize, 16usize),
        (129usize, 384usize, 9usize),
        (129usize, 384usize, 65usize),
    ] {
        let w = make_q8_0_weight(gpu, m, k, seed);
        let w_bytes = download_raw(gpu, &w);
        let (x, x_host) = make_x(gpu, n, k, seed);
        // Large finite, per-element distinct sentinels, far outside any
        // plausible output magnitude.
        let sentinel: Vec<f32> = (0..n * m)
            .map(|i| f32::from_bits(0x7E00_0000u32 + i as u32))
            .collect();
        let y = gpu
            .upload_f32(&sentinel, &[n * m])
            .expect("upload y sentinel");
        gpu.gemm_q8_0_mmq_gfx906_batched(&w, &x, &y, m, k, n)
            .expect("direct mmq call");
        let got = bits(gpu, &y);
        let want = cpu_reference(&w_bytes, &x_host, m, k, n);
        let mut max_diff = 0.0f32;
        let mut mismatched = 0usize;
        let mut sentinel_left = 0usize;
        for (i, (&b, &wref)) in got.iter().zip(want.iter()).enumerate() {
            let a = f32::from_bits(b);
            if a.to_bits() == sentinel[i].to_bits() {
                sentinel_left += 1;
            }
            if a.to_bits() != wref.to_bits() {
                mismatched += 1;
                max_diff = max_diff.max((a - wref).abs());
            }
        }
        assert_eq!(
            sentinel_left, 0,
            "independent ({m},{k},{n}): every output element must be written \
             (sentinel survivors: {sentinel_left})",
        );
        assert_eq!(
            mismatched, 0,
            "independent ({m},{k},{n}): CPU reference must be bit-exact \
             (tolerance 0); mismatched={mismatched} max_abs_diff={max_diff:e}",
        );
    }
}

fn check_misaligned_weight_base(gpu: &mut Gpu, seed: &mut u64) {
    // A weight view at a non-4-byte-aligned base: the MMQ gate refuses
    // (its dword loads need alignment) and the wide_exact arm keeps the
    // class. One leading pad byte shifts the base by 1.
    let m = M_HEAD;
    let k = K_HEAD;
    let n = 4usize;
    let inner = make_q8_0_weight(gpu, m, k, seed);
    let inner_bytes = download_raw(gpu, &inner);
    let mut padded = vec![0u8; 1 + inner_bytes.len()];
    padded[1..].copy_from_slice(&inner_bytes);
    let w_full = gpu
        .upload_raw(&padded, &[padded.len()])
        .expect("upload padded");
    let w_view = w_full.sub_offset(1, inner_bytes.len());
    assert_ne!(
        (w_view.buf.as_ptr() as usize) % 4,
        0,
        "test setup: the padded view must be 4-byte misaligned"
    );
    let (x, _) = make_x(gpu, n, k, seed);
    let y = gpu.zeros(&[n * m], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w_view, &x, &y, m, k, n)
        .expect("chunked call");
    let y_ref = gpu.zeros(&[n * m], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched_wide_exact(&w_view, &x, &y_ref, m, k, n)
        .expect("wide_exact call");
    assert_eq!(
        bits(gpu, &y),
        bits(gpu, &y_ref),
        "misaligned weight base: the MMQ gate must refuse and keep the wide_exact bytes"
    );
}

#[test]
#[ignore = "needs a HIP GPU"]
fn glimmer_q8_0_mmq_gfx906() {
    let mut gpu = Gpu::init().expect("gpu init");
    if !gpu.arch_caps.is_gfx906() {
        eprintln!("skip: {} is not gfx906", gpu.arch_caps.arch());
        return;
    }
    if gpu.mmq_screen.enabled {
        eprintln!("skip: HIPFIRE_MMQ_SCREEN=1 can reject the synthetic weights");
        return;
    }
    let mut seed = 0x1727_0906u64;
    check_head_class(&mut gpu, &mut seed);
    check_full_variant(&mut gpu, &mut seed);
    check_out_of_class(&mut gpu, &mut seed);
    check_independent_coverage(&mut gpu, &mut seed);
    check_misaligned_weight_base(&mut gpu, &mut seed);
}
