// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1611/HIPF-1690/HIPF-1837 hardware regression test: the batched lane
//! LM head of the mixed prefill + lanes forward (one `rmsnorm_batched` over
//! the lane rows, `gemm_q8_0_batched_f32_chunked` chunked at the few-row
//! route like `q8_head_rows`, one softcap over the block) must produce the
//! same logits and argmax as the per-row head (`rmsnorm_f32` + `gemv_q8_0` +
//! softcap per row) bit for bit, at the Gemma 4 tied-head shapes
//! (m = 262144, K = 2816 / 1536 / 2560 / 5376).
//!
//! The comparison runs on synthetic Q8 weights and activations, so it needs
//! only a HIP GPU, no model fixture. On gfx1151 the chunked dispatch routes
//! to the exact rows kernels at every K tested here; the positive control
//! calls the scalar `gemm_q8_0_batched` directly (the fallback other archs
//! can take) at K = 1536 and ASSERTS it drifts, proving the comparison can
//! detect drift (HIPF-1837 S1: at K = 2816 the scalar path coincidentally
//! matches the per-row head, so it cannot serve as a control). The main loop
//! and the control share one `count_bad` helper (HIPF-1860 S1) so a mutant
//! that vacuums the comparison trips the control assert instead of passing
//! silently.
//!
//! Run under the halo GPU lock:
//!   halo-gpu-run --issue HIPF-1611 --device gfx1151 -- <binary> --ignored \
//!     --nocapture --test-threads=1 batched_lane_head_matches_per_row_head

use rdna_compute::{DType, Gpu, GpuTensor};

fn next(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 24
}

fn q8_weight(s: &mut u64, m: usize, k: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(m * (k / 32) * 34);
    for _ in 0..m * (k / 32) {
        let sign = (next(s) & 1) as u16;
        let exp = 9 + (next(s) % 6) as u16;
        let mant = (next(s) & 0x3ff) as u16;
        w.extend_from_slice(&((sign << 15) | (exp << 10) | mant).to_le_bytes());
        w.extend((0..32).map(|_| next(s) as u8));
    }
    w
}

fn act(s: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let u = (next(s) as u32 & 0xff_ffff) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            u * scale * (1u32 << (next(s) % 5)) as f32
        })
        .collect()
}

fn bits(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.download_f32(t)
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn ibits(gpu: &mut Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.download_raw_bytes(t).unwrap()
}

/// Count mismatching f32 words between two row-major logits buffers over the
/// rows selected by `mask`. HIPF-1860 S1: the main comparison and the positive
/// control MUST share this one expression. With two copies (as before) a
/// mutant that makes the main loop vacuous — compare `a` with `a` — leaves the
/// control's own copy intact, so the test passes while proving nothing. With
/// one helper, any mutant that breaks the comparison also zeroes the control
/// count and the `assert!(badc > 0)` below fires (or inflates `bad` and the
/// `fails` counter fires), so the mutant is killed either way.
fn count_bad(a: &[u32], b: &[u32], rows: usize, m: usize, mask: u64) -> usize {
    let mut bad = 0usize;
    for r in 0..rows {
        if mask & (1u64 << r) == 0 {
            continue;
        }
        bad += a[r * m..(r + 1) * m]
            .iter()
            .zip(&b[r * m..(r + 1) * m])
            .filter(|(p, q)| p != q)
            .count();
    }
    bad
}

#[test]
#[ignore = "needs a HIP GPU; run under the halo GPU lock with --ignored --nocapture"]
fn batched_lane_head_matches_per_row_head() {
    let mut gpu = Gpu::init().unwrap();
    println!("arch {}", gpu.arch);
    let (m, eps, cap) = (262_144usize, 1e-6f32, 30.0f32);
    let chunk = rdna_compute::prefill_invariant::FEW_ROW_ROUTE_ROWS;
    let mut seed = 0x1611u64;
    let mut fails = 0;
    // HIPF-1837 N1: cover every K the tied head can take, not just the 26B
    // K = 2816. K = 1536 is the E2B shape where the scalar fallback drifts.
    for k in [2816usize, 1536, 2560, 5376] {
        let w = gpu
            .upload_raw(&q8_weight(&mut seed, m, k), &[m * (k / 32) * 34])
            .unwrap();
        let norm = gpu.upload_f32(&act(&mut seed, k, 0.5), &[k]).unwrap();
        for rows in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 64] {
            // Sparse lane mask for the multi-row cases: rows 1 and 4 (0-based)
            // are inactive gaps, like a mixed tick whose active_mask has holes.
            // The per-row arm skips gap rows (production behavior), the
            // batched arm computes every row; only the active rows are
            // compared, which is what consumers read.
            let full_mask: u64 = u64::MAX >> (64 - rows);
            let active_mask: u64 = if rows > 4 {
                full_mask & !(1u64 << 1) & !(1u64 << 4)
            } else {
                full_mask
            };
            let mut x_host = act(&mut seed, rows * k, 2.0);
            for r in 0..rows {
                if active_mask & (1u64 << r) == 0 {
                    for v in &mut x_host[r * k..(r + 1) * k] {
                        *v = 0.0;
                    }
                }
            }
            let x = gpu.upload_f32(&x_host, &[rows * k]).unwrap();
            // Arm A: per-row head (program::head routes), skipping gap rows.
            let tmp = gpu.alloc_tensor(&[k], DType::F32).unwrap();
            let ya = gpu.alloc_tensor(&[rows * m], DType::F32).unwrap();
            for r in 0..rows {
                if active_mask & (1u64 << r) == 0 {
                    continue;
                }
                let xr = x.sub_offset(r * k, k);
                let yr = ya.sub_offset(r * m, m);
                gpu.rmsnorm_f32(&xr, &norm, &tmp, eps).unwrap();
                gpu.gemv_q8_0(&w, &tmp, &yr, m, k).unwrap();
                gpu.logit_softcap_f32(&yr, m, cap).unwrap();
            }
            // Arm B: the HIPF-1611 batched lane head, every row.
            let normed = gpu.alloc_tensor(&[rows * k], DType::F32).unwrap();
            let yb = gpu.alloc_tensor(&[rows * m], DType::F32).unwrap();
            gpu.rmsnorm_batched(&x, &norm, &normed, rows, k, eps)
                .unwrap();
            for start in (0..rows).step_by(chunk) {
                let n = chunk.min(rows - start);
                gpu.gemm_q8_0_batched_f32_chunked(
                    &w,
                    &normed.sub_offset(start * k, n * k),
                    &yb.sub_offset(start * m, n * m),
                    m,
                    k,
                    n,
                )
                .unwrap();
            }
            gpu.logit_softcap_f32(&yb, rows * m, cap).unwrap();
            let (a, b) = (bits(&gpu, &ya), bits(&gpu, &yb));
            let bad = count_bad(&a, &b, rows, m, active_mask);
            let ia = gpu.alloc_tensor(&[rows], DType::F32).unwrap();
            let ib = gpu.alloc_tensor(&[rows], DType::F32).unwrap();
            gpu.argmax_f32_batched(&ya, &ia, m, rows).unwrap();
            gpu.argmax_f32_batched(&yb, &ib, m, rows).unwrap();
            let (ia_b, ib_b) = (ibits(&mut gpu, &ia), ibits(&mut gpu, &ib));
            let mut top1_bad = 0usize;
            for r in 0..rows {
                if active_mask & (1u64 << r) == 0 {
                    continue;
                }
                if ia_b[r * 4..(r + 1) * 4] != ib_b[r * 4..(r + 1) * 4] {
                    top1_bad += 1;
                }
            }
            let pass = bad == 0 && top1_bad == 0;
            if !pass {
                fails += 1;
            }
            println!(
                "{} k={k} rows={rows} active_mask={active_mask:#x}: mismatching active logits {bad} top1_mismatch {top1_bad}",
                if pass { "PASS" } else { "FAIL" },
            );
            // Positive control (HIPF-1837 S1, shared helper per HIPF-1860 S1): the
            // scalar gemm_q8_0_batched every non-gfx1151 arch can fall back
            // to, run at K = 1536 where HIPF-1690 measured 31544/1M
            // mismatching words against the per-row head. Asserted, not
            // print-only: at K = 2816 the scalar path coincidentally matches
            // (0 mismatches in every run), so a control there could never
            // fail and would prove nothing. It compares every row (full_mask)
            // through the same count_bad helper as the main loop.
            if k == 1536 && rows == 4 {
                let yc = gpu.alloc_tensor(&[rows * m], DType::F32).unwrap();
                gpu.gemm_q8_0_batched(&w, &normed, &yc, m, k, rows).unwrap();
                gpu.logit_softcap_f32(&yc, rows * m, cap).unwrap();
                let c = bits(&gpu, &yc);
                let badc = count_bad(&a, &c, rows, m, full_mask);
                println!(
                    "CONTROL scalar gemm_q8_0_batched k={k} rows=4: mismatching logits {badc}/{}",
                    rows * m
                );
                assert!(
                    badc > 0,
                    "positive control cannot fail: scalar gemm_q8_0_batched matched the per-row head at K=1536 ({badc} mismatches)"
                );
                gpu.free_tensor(yc).unwrap();
            }
            for t in [tmp, ya, normed, yb, ia, ib, x] {
                gpu.free_tensor(t).unwrap();
            }
        }
        gpu.free_tensor(norm).unwrap();
        gpu.free_tensor(w).unwrap();
    }
    assert_eq!(fails, 0, "batched lane head drifted from the per-row head");
}
