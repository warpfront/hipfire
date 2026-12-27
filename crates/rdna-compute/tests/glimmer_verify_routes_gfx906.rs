// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1678: on gfx906 the Muse Glimmer 1.5 DFlash-2 verify routes two
//! shape classes to faster kernels than the scalar fallthroughs (MI50
//! rocprofv3 trace + microbench at the real .mq4r shapes). This test pins
//! both routing contracts on gfx906:
//!
//! - HEAD: `gemm_q8_0_batched_f32_chunked` at the lm_head class
//!   (n <= 16, m >= 32768, k > Q8_0_DECODE_WIDE_MAX_K, k % 32 == 0) holds
//!   the exact bytes of a direct `gemm_q8_0_batched_wide_exact` call, and
//!   those bytes differ from the old scalar `gemm_q8_0_batched` route (the
//!   arm must actually fire; a vacuous pass is a failure).
//!   Since HIPF-1721 the arm dispatches to
//!   `gemm_q8_0_batched_wide_exact_w64r4c4` (wave64 row tile, bitwise equal
//!   outputs), and the test also pins a direct w64r4c4 call against
//!   wide_exact, at K_HEAD with a nonzero Q8_0 tail block.
//!   Out-of-class calls keep the scalar `gemm_q8_0_batched` bytes.
//! - MQ4: `gemm_hfq4g256_batched_lmhead` at the wide-projection class
//!   (batch in 4..=16, m >= 6656, k >= 6656, k % 256 == 0) holds the bytes
//!   of zero-init Y plus a direct `gemm_hfq4g256_residual_mmq_gfx906` call,
//!   and those bytes differ from the old `gemm_hfq4g256` route.
//!   Below the cutoff, above the measured batch range, and on the narrower
//!   q/o/attn_gate/k/v shapes it keeps the current `gemm_hfq4g256` bytes.
//!
//! Composition with HIPF-1663 (lands first): their few-row per-row arm
//! sits at the same scalar fallthrough with no M/K gate, so the head-class
//! assertions at n in 2..=8 pin that the wide_exact arm fires BEFORE
//! theirs — head-class calls must stay wide_exact, not per-row singleton.
//! The out-of-class assertions only use shapes both trees route to the
//! scalar kernel (n = 1, n >= 9 at small M; n >= 17 at head M; k at or
//! below the wide-GEMV bound at n >= 9), so they hold before and after
//! the HIPF-1663 merge in either arm order.
//!
//! `#[ignore]`d: needs a HIP GPU. Run explicitly on the MI50:
//!
//!   cargo test -p rdna-compute --release --test glimmer_verify_routes_gfx906 -- --ignored

use rdna_compute::{DType, Gpu, GpuTensor};

const M_HEAD: usize = 32768;
const K_HEAD: usize = 2592; // > 1536, % 32 == 0, != 2560 (the shared-k arm)
const M_SMALL: usize = 97; // odd, catches odd-row defects
const M_MQ4: usize = 6656;
const K_MQ4: usize = 6656;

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
/// (34 B), the layout `gemm_q8_0_batched*` reads.
fn make_q8_0_weight(gpu: &mut Gpu, m: usize, k: usize, seed: &mut u64) -> GpuTensor {
    let mut w = Vec::with_capacity(m * (k / 32) * 34);
    for _ in 0..m * (k / 32) {
        w.extend_from_slice(&(0x2800u16 + (next(seed) % 0x0800) as u16).to_le_bytes());
        w.extend((0..32).map(|_| next(seed) as u8));
    }
    gpu.upload_raw(&w, &[w.len()]).expect("upload w")
}

/// Synthetic HFQ4-G256 weight: per 256 K-elements an 8 B scale/zero header
/// + 128 B of signed nibbles (136 B), the layout the HFQ4-G256 kernels
/// read. Both compared routes run the same kernel on the same bytes, so
/// the content only has to be deterministic and in-bounds.
fn make_hfq4g256_weight(gpu: &mut Gpu, m: usize, k: usize, seed: &mut u64) -> GpuTensor {
    assert_eq!(k % 256, 0, "HFQ4-G256 needs K as a multiple of 256");
    let mut w = Vec::with_capacity(m * (k / 256) * 136);
    for _ in 0..m * (k / 256) {
        w.extend_from_slice(&0.01f32.to_le_bytes());
        w.extend_from_slice(&0.0f32.to_le_bytes());
        w.extend((0..128).map(|_| next(seed) as u8));
    }
    gpu.upload_raw(&w, &[w.len()]).expect("upload w")
}

fn make_x(gpu: &mut Gpu, n: usize, k: usize, seed: &mut u64) -> GpuTensor {
    let x: Vec<f32> = (0..n * k)
        .map(|_| f32::from_bits(0x3f00_0000 + (next(seed) % 0x0100_0000) as u32))
        .collect();
    gpu.upload_f32(&x, &[n, k]).expect("upload x")
}

fn check_head_class(gpu: &mut Gpu, seed: &mut u64) {
    let w = make_q8_0_weight(gpu, M_HEAD, K_HEAD, seed);
    for n in [1usize, 2, 3, 4, 8, 9, 16] {
        let x = make_x(gpu, n, K_HEAD, seed);
        let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
        gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, K_HEAD, n)
            .expect("chunked call");
        let got = bits(gpu, &y);
        let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
        gpu.gemm_q8_0_batched_wide_exact(&w, &x, &y_ref, M_HEAD, K_HEAD, n)
            .expect("wide_exact call");
        let want = bits(gpu, &y_ref);
        assert_eq!(
            got, want,
            "head class n={n}: chunked call must hold the wide_exact bytes \
             (pins the arm order against the HIPF-1663 few-row arm at n in 2..=8; \
             since HIPF-1721 the arm dispatches to the w64r4c4 row-tile twin, so \
             this also pins that twin's bytes against wide_exact at K_HEAD with \
             a nonzero tail)"
        );
        // Direct call of the HIPF-1721 row-tile launcher: same bytes.
        let y_w64 = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y w64");
        gpu.gemm_q8_0_batched_wide_exact_w64r4c4(&w, &x, &y_w64, M_HEAD, K_HEAD, n)
            .expect("w64r4c4 call");
        assert_eq!(
            bits(gpu, &y_w64),
            want,
            "head class n={n}: direct w64r4c4 call must hold the wide_exact bytes"
        );
        // The arm must actually fire: the wide_exact bytes differ from the
        // old scalar route on this input (HIPF-1726 probe: 82-89 % of words
        // differ at these shapes), so a route regression cannot pass
        // vacuously through the assert_eq above.
        let y_old = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y old");
        gpu.gemm_q8_0_batched(&w, &x, &y_old, M_HEAD, K_HEAD, n)
            .expect("scalar call");
        assert_ne!(
            got,
            bits(gpu, &y_old),
            "head class n={n}: wide_exact bytes must differ from the old scalar route"
        );
    }
    // n = 17: above the arm's n <= 16 bound, scalar in every arm order.
    let n = 17usize;
    let x = make_x(gpu, n, K_HEAD, seed);
    let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, K_HEAD, n)
        .expect("chunked call");
    let got = bits(gpu, &y);
    let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched(&w, &x, &y_ref, M_HEAD, K_HEAD, n)
        .expect("scalar call");
    assert_eq!(
        got,
        bits(gpu, &y_ref),
        "head class n=17: above n <= 16 must keep the scalar batched bytes"
    );
    // Partial row tile with quad-group tail 3 (HIPF-1721 review S1, comment
    // corrected per the HIPF-1834 review): M = M_HEAD + 5 = 32773 leaves five
    // rows in the last 8-row tile (32768..32772). Half 0 computes four rows
    // (32768..32771), half 1 computes one row (32772); rows >= M are
    // skipped. K = 83 * 32 gives blocks_per_row = 83, so tail = 83 & 3 = 3
    // and the tail loop runs t = 0, 1, 2 (three leftover Q8_0 blocks;
    // t == 3 never runs because t < tail). The gate admits both shapes
    // (m >= 32768, k % 32 == 0), and K_HEAD above only exercises tail 1
    // with M % 8 == 0.
    let m_partial = M_HEAD + 5;
    let k_tail3 = 2656usize; // 83 * 32, quad-group tail 3
    let w_partial = make_q8_0_weight(gpu, m_partial, k_tail3, seed);
    for n in [1usize, 4, 9] {
        let x = make_x(gpu, n, k_tail3, seed);
        let y = gpu.zeros(&[n * m_partial], DType::F32).expect("alloc y");
        gpu.gemm_q8_0_batched_f32_chunked(&w_partial, &x, &y, m_partial, k_tail3, n)
            .expect("chunked call");
        let got = bits(gpu, &y);
        let y_ref = gpu
            .zeros(&[n * m_partial], DType::F32)
            .expect("alloc y ref");
        gpu.gemm_q8_0_batched_wide_exact(&w_partial, &x, &y_ref, m_partial, k_tail3, n)
            .expect("wide_exact call");
        let want = bits(gpu, &y_ref);
        assert_eq!(
            got, want,
            "partial tile n={n}: M % 8 = 5 with quad tail 3 must hold the wide_exact bytes"
        );
        let y_w64 = gpu
            .zeros(&[n * m_partial], DType::F32)
            .expect("alloc y w64");
        gpu.gemm_q8_0_batched_wide_exact_w64r4c4(&w_partial, &x, &y_w64, m_partial, k_tail3, n)
            .expect("w64r4c4 call");
        assert_eq!(
            bits(gpu, &y_w64),
            want,
            "partial tile n={n}: direct w64r4c4 call must hold the wide_exact bytes"
        );
    }
}

fn check_head_out_of_class(gpu: &mut Gpu, seed: &mut u64) {
    // Small M at n = 1 and n = 9: scalar in every arm order (the HIPF-1663
    // arm starts at n = 2 and stops at n = 8; this arm needs m >= 32768).
    let w = make_q8_0_weight(gpu, M_SMALL, 2560, seed);
    for n in [1usize, 9] {
        let x = make_x(gpu, n, 2560, seed);
        let y = gpu.zeros(&[n * M_SMALL], DType::F32).expect("alloc y");
        gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_SMALL, 2560, n)
            .expect("chunked call");
        let got = bits(gpu, &y);
        let y_ref = gpu.zeros(&[n * M_SMALL], DType::F32).expect("alloc y ref");
        gpu.gemm_q8_0_batched(&w, &x, &y_ref, M_SMALL, 2560, n)
            .expect("scalar call");
        assert_eq!(
            got,
            bits(gpu, &y_ref),
            "small M n={n}: out of the head class must keep the scalar bytes"
        );
    }
    // Head M but K at the wide-GEMV bound (k > 1536 fails) at n = 16:
    // scalar in every arm order (the HIPF-1663 arm stops at n = 8).
    let k = 1536usize;
    let n = 16usize;
    let w = make_q8_0_weight(gpu, M_HEAD, k, seed);
    let x = make_x(gpu, n, k, seed);
    let y = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y");
    gpu.gemm_q8_0_batched_f32_chunked(&w, &x, &y, M_HEAD, k, n)
        .expect("chunked call");
    let got = bits(gpu, &y);
    let y_ref = gpu.zeros(&[n * M_HEAD], DType::F32).expect("alloc y ref");
    gpu.gemm_q8_0_batched(&w, &x, &y_ref, M_HEAD, k, n)
        .expect("scalar call");
    assert_eq!(
        got,
        bits(gpu, &y_ref),
        "head M at K=1536: at or below the wide-GEMV bound must keep the scalar bytes"
    );
}

/// Zero-init Y plus a direct residual MMQ gfx906 call: the bytes the MQ4
/// arm must produce at the wide-projection class.
fn direct_mmq(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    m: usize,
    k: usize,
    b: usize,
) -> Vec<u32> {
    let y = gpu.zeros(&[b * m], DType::F32).expect("alloc y mmq");
    gpu.gemm_hfq4g256_residual_mmq_gfx906(w, x, &y, m, k, b)
        .expect("direct mmq call");
    bits(gpu, &y)
}

/// The current fallthrough bytes: a direct scalar `gemm_hfq4g256` call.
fn direct_scalar_hfq4(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    m: usize,
    k: usize,
    b: usize,
) -> Vec<u32> {
    let y = gpu.zeros(&[b * m], DType::F32).expect("alloc y scalar");
    gpu.gemm_hfq4g256(w, x, &y, m, k, b)
        .expect("scalar hfq4 call");
    bits(gpu, &y)
}

fn check_mq4_class(gpu: &mut Gpu, seed: &mut u64) {
    let w = make_hfq4g256_weight(gpu, M_MQ4, K_MQ4, seed);
    for b in [4usize, 5, 8, 9] {
        let x = make_x(gpu, b, K_MQ4, seed);
        let y = gpu.zeros(&[b * M_MQ4], DType::F32).expect("alloc y");
        gpu.gemm_hfq4g256_batched_lmhead(&w, &x, &y, M_MQ4, K_MQ4, b)
            .expect("lmhead call");
        let got = bits(gpu, &y);
        let want = direct_mmq(gpu, &w, &x, M_MQ4, K_MQ4, b);
        assert_eq!(
            got, want,
            "MQ4 wide-projection class B={b}: lmhead call must hold the \
             zero-init + direct MMQ gfx906 bytes"
        );
        // The arm must actually fire: the MMQ bytes differ from the old
        // scalar route on this input (HIPF-1726 probe: 80-92 % of words
        // differ at these shapes).
        assert_ne!(
            got,
            direct_scalar_hfq4(gpu, &w, &x, M_MQ4, K_MQ4, b),
            "MQ4 wide-projection class B={b}: MMQ bytes must differ from the old route"
        );
    }
}

fn check_mq4_out_of_class(gpu: &mut Gpu, seed: &mut u64) {
    // Below the batch cutoff and above the measured range (prefill chunks
    // stay on the current route), both at the wide shape.
    let w = make_hfq4g256_weight(gpu, M_MQ4, K_MQ4, seed);
    for b in [2usize, 17] {
        let x = make_x(gpu, b, K_MQ4, seed);
        let y = gpu.zeros(&[b * M_MQ4], DType::F32).expect("alloc y");
        gpu.gemm_hfq4g256_batched_lmhead(&w, &x, &y, M_MQ4, K_MQ4, b)
            .expect("lmhead call");
        assert_eq!(
            bits(gpu, &y),
            direct_scalar_hfq4(gpu, &w, &x, M_MQ4, K_MQ4, b),
            "MQ4 B={b}: outside 4..=16 must keep the current gemm_hfq4g256 bytes"
        );
    }
    // The narrower q shape (m < 6656) and o shape (k < 6656) at B = 4.
    for (m, k) in [(4096usize, K_MQ4), (M_MQ4, 4096usize)] {
        let w = make_hfq4g256_weight(gpu, m, k, seed);
        let b = 4usize;
        let x = make_x(gpu, b, k, seed);
        let y = gpu.zeros(&[b * m], DType::F32).expect("alloc y");
        gpu.gemm_hfq4g256_batched_lmhead(&w, &x, &y, m, k, b)
            .expect("lmhead call");
        assert_eq!(
            bits(gpu, &y),
            direct_scalar_hfq4(gpu, &w, &x, m, k, b),
            "MQ4 m={m} k={k} B=4: outside the wide-projection class must keep \
             the current gemm_hfq4g256 bytes"
        );
    }
}

#[test]
#[ignore = "needs a HIP GPU"]
fn glimmer_verify_routes_gfx906() {
    let mut gpu = Gpu::init().expect("gpu init");
    if !gpu.arch_caps.is_gfx906() {
        eprintln!("skip: {} is not gfx906", gpu.arch_caps.arch());
        return;
    }
    if gpu.mmq_screen.enabled {
        eprintln!("skip: HIPFIRE_MMQ_SCREEN=1 can reject the synthetic weights");
        return;
    }
    let mut seed = 0x1678_0906u64;
    check_head_class(&mut gpu, &mut seed);
    check_head_out_of_class(&mut gpu, &mut seed);
    check_mq4_class(&mut gpu, &mut seed);
    check_mq4_out_of_class(&mut gpu, &mut seed);
}
