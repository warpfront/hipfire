// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

//! gfx906 Q8_0 MMQ head kernel (HIPF-1727): wave64 dp4a port of the Q8_0
//! MMQ design onto the gfx906 MMQ topology of
//! `kernels/src/gemm_hfq4g256_residual_mmq_gfx906_body.cuh`.
//!
//! `Y[n, m] = X[n, k] @ W_q8[m, k]^T` on `kernels/src/gemm_q8_0_mmq_gfx906_body.cuh`:
//! the Q8_0 weights are read in place (34 B per 32-K block: f16 scale +
//! 32 int8 quants) and the activations are the Q8_1 `block_q8_1_mmq`
//! plane that [`Gpu::ensure_q8_1_mmq_x`] produces. Per 32-K block, folded
//! in ascending order into an F32 accumulator from +0:
//! `acc = fma(RN(w_scale * d_x), (float)dot32, acc)` — bit-identical per
//! output element to `gemm_q8_0_mmq_i8_gfx11` /
//! `gemm_q8_0_mmq_4w_gfx1151` on the same quantized activations (the
//! kernel header pins the contract). Against the F32-activation routes
//! (`gemm_q8_0_batched_wide_exact`, `gemv_q8_0`) it differs by design:
//! the activation is quantized to Q8_1 and the summation order changes.
//!
//! Target: the Muse Glimmer 1.5 lm_head on the MI50 (M=202048, K=6656,
//! 1.43 GB Q8_0) re-streamed by every decode / DFlash-2 verify head call.
//! The routing gate [`q8_0_gfx906_mmq_head_selected`] sits in
//! `gemm_q8_0_batched_f32_chunked` immediately BEFORE the HIPF-1678
//! wide_exact arm and refines its shape class (adds `k % 128 == 0`, the
//! weight-base alignment and the capture exclusion), so its reach is a
//! subset of the arm it precedes: any model family with a gfx906 Q8_0
//! weight of the lm_head class (m >= 32768, k above the wide-GEMV bound)
//! at decode/verify batch sizes takes it — that reach is intended (the
//! class is bandwidth-bound at any owner), not accidental.
//!
//! Admission: gfx906, `k % 128 == 0` (window = 128 K; also makes the
//! weight row stride a multiple of 4), 4-byte aligned weight base, F32
//! `x`/`y`, not under graph capture (the Q8_1 pre-quantize allocates
//! through the MMQ scratch, mirroring the HFQ4 gfx906 MMQ gate).

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;

fn q8_bytes(m: usize, k: usize) -> usize {
    m * (k / 32) * 34
}

/// The lm_head shape class the gfx906 Q8_0 MMQ kernel serves (pure): a
/// wide Q8_0 weight (m >= 32768) with K above the wide-GEMV bound and
/// K % 128 == 0 (the kernel's 128-K window; K % 128 == 0 also makes the
/// 34 B-block row stride a multiple of 4, which the kernel's dword loads
/// require). Private: the only user is the decode/verify gate below (the
/// prefill-width arm that briefly shared it was dead code — no product
/// caller reaches `q8_0_prefill_gemm` with an A8 tier on gfx906 — and was
/// removed in the HIPF-1783 review should-fixes).
fn q8_0_gfx906_mmq_head_class(m: usize, k: usize) -> bool {
    m >= 32768 && k > crate::gemv::Q8_0_DECODE_WIDE_MAX_K && k % 128 == 0
}

/// gfx906 HIPF-1727 head arm (pure; the single place the decode/verify
/// gate is decided): wide-weight small-batch Q8_0 calls route to
/// [`Gpu::gemm_q8_0_mmq_gfx906_batched`] instead of the HIPF-1678
/// [`Gpu::gemm_q8_0_batched_wide_exact`] arm it sits before. Takes the
/// capability bool, not the arch string (the direction ratchet rejects
/// new `arch == "gfx906"` literals in src). `aligned` is the weight
/// base's 4-byte alignment (the kernel's dword loads need it; a
/// misaligned view keeps the wide_exact route) and `capture` follows the
/// HFQ4 gfx906 MMQ gate convention (the Q8_1 pre-quantize allocates
/// through the MMQ scratch, so graph capture keeps the wide_exact route).
/// `mmq_on` is the `HIPFIRE_MMQ` kill switch (`flags.mmq_override !=
/// Some(false)`): this is a default-on route that changes numerics, so
/// `=0` must restore the wide_exact route. Unlike capture, Redline
/// recording is NOT excluded: `ensure_q8_1_mmq_x` records through
/// `&mut replay` (the same convention as the HFQ4 gfx906 MMQ gates), so
/// a recorded decode body replays the MMQ launch as captured.
pub fn q8_0_gfx906_mmq_head_selected(
    is_gfx906: bool,
    n: usize,
    m: usize,
    k: usize,
    aligned: bool,
    capture: bool,
    mmq_on: bool,
) -> bool {
    is_gfx906
        && mmq_on
        && aligned
        && !capture
        && (1..=16).contains(&n)
        && q8_0_gfx906_mmq_head_class(m, k)
}

impl Gpu {
    /// Producer + GEMM: `Y[n, m] = X[n, k] @ W_q8[m, k]^T` with the
    /// activation quantized to Q8_1 (`ensure_q8_1_mmq_x`), on the gfx906
    /// wave64 dp4a MMQ kernel. Same shape contract as
    /// [`Gpu::gemm_q8_0_mmq_gfx11_batched`]; Y is written (set), not
    /// accumulated into.
    pub fn gemm_q8_0_mmq_gfx906_batched(
        &mut self,
        w_q8: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if !self.arch_caps.is_gfx906()
            || m == 0
            || n == 0
            || k == 0
            || k % 128 != 0
            || (w_q8.buf.as_ptr() as usize) % 4 != 0
        {
            return Err(HipError::new(
                1,
                &format!(
                    "gemm_q8_0_mmq_gfx906_batched: needs gfx906, k % 128 == 0, m,n > 0, 4-byte aligned weights (arch {}, m {m}, k {k}, n {n})",
                    self.arch
                ),
            ));
        }
        if w_q8.buf.size() < q8_bytes(m, k)
            || x.dtype != DType::F32
            || x.buf.size() < n * k * 4
            || y.dtype != DType::F32
            || y.buf.size() < n * m * 4
        {
            return Err(HipError::new(
                1,
                "gemm_q8_0_mmq_gfx906_batched: weight bytes < m*k/32*34 or x/y not F32 [n, k] / [n, m]",
            ));
        }

        // Quantize activations to Q8_1 (block_q8_1_mmq plane).
        let x_q8_ptr = self.ensure_q8_1_mmq_x(x, n, k)?;

        // Greedy mmq_x selection matching the HFQ4 gfx906 MMQ launcher.
        let mmq_x = if n <= 8 {
            8
        } else if n <= 16 {
            16
        } else if n <= 24 {
            24
        } else if n <= 32 {
            32
        } else if n <= 40 {
            40
        } else if n <= 48 {
            48
        } else if n <= 56 {
            56
        } else {
            64
        };

        // Q8_0 GEMM writes Y (set semantics): the full variant is
        // `_full_set_`, never `_full_add_`.
        let is_full = m % 128 == 0 && n % mmq_x == 0;
        let base_name = "gemm_q8_0_mmq_gfx906";
        let kernel_name = if is_full {
            format!("{base_name}_full_set_x{mmq_x}")
        } else {
            format!("{base_name}_x{mmq_x}")
        };

        let wrapper_src = match mmq_x {
            8 => kernels::GEMM_Q8_0_MMQ_GFX906_X8_SRC,
            16 => kernels::GEMM_Q8_0_MMQ_GFX906_X16_SRC,
            24 => kernels::GEMM_Q8_0_MMQ_GFX906_X24_SRC,
            32 => kernels::GEMM_Q8_0_MMQ_GFX906_X32_SRC,
            40 => kernels::GEMM_Q8_0_MMQ_GFX906_X40_SRC,
            48 => kernels::GEMM_Q8_0_MMQ_GFX906_X48_SRC,
            56 => kernels::GEMM_Q8_0_MMQ_GFX906_X56_SRC,
            64 => kernels::GEMM_Q8_0_MMQ_GFX906_X64_SRC,
            _ => unreachable!(),
        };
        // Inline the body .cuh: the runtime hipcc compiles from cache_dir,
        // which doesn't have kernels/src on its -I path. Strip the
        // `#include "..._body.cuh"` line and prepend the body content.
        let inlined = wrapper_src.replace(
            "#include \"gemm_q8_0_mmq_gfx906_body.cuh\"",
            kernels::GEMM_Q8_0_MMQ_GFX906_BODY_CUH,
        );

        self.ensure_kernel(&format!("{base_name}_x{mmq_x}"), &inlined, &kernel_name)?;

        let mut w_ptr = w_q8.buf.as_ptr();
        let mut xq_ptr = x_q8_ptr;
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut n_val = n as i32;
        let mut add_val = 0i32; // set semantics
        let mut params: Vec<*mut c_void> = vec![
            &mut w_ptr as *mut _ as *mut c_void,
            &mut xq_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut add_val as *mut _ as *mut c_void,
        ];

        // Window-streaming topology — KEEP IN SYNC WITH body.cuh:
        //   x_qs   : MMQ_Y * x_stride ints  (per-mmq_x: 40 if mmq_x>=32 else 33)
        //   x_dm   : 4 * MMQ_Y floats (per-sub-block weight scales)
        //   tile_y : mmq_x * Y_STRIDE ints
        const MMQ_Y: usize = 128;
        let x_stride: usize = if mmq_x >= 32 { 40 } else { 33 };
        const Y_STRIDE: usize = 36;
        let row_tiles = m.div_ceil(MMQ_Y);
        let batch_tiles = n.div_ceil(mmq_x);

        let shared_mem = ((MMQ_Y * x_stride * 4) + (4 * MMQ_Y * 4) + (mmq_x * Y_STRIDE * 4)) as u32;
        // 2 WGs/CU on gfx906 needs ≤32 KiB/WG (64 KiB cap).
        debug_assert!(
            shared_mem as usize <= 32 * 1024,
            "gfx906 Q8_0 MMQ LDS budget exceeded: {} B > 32 KiB",
            shared_mem
        );

        let bytes = q8_bytes(m, k) + n * (k / 128) * 144 + n * m * 4;
        let timer = crate::profile::begin_timer(&self.hip, "gemm", base_name, bytes);
        let result = self.launch_maybe_blob(
            &kernel_name,
            [row_tiles as u32, batch_tiles as u32, 1],
            [64, 4, 1], // nwarps=4
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w_ptr);
                b.push_ptr(xq_ptr);
                b.push_ptr(y_ptr);
                b.push_i32(m_val);
                b.push_i32(k_val);
                b.push_i32(n_val);
                b.push_i32(add_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_gfx906_mmq_head_gate_boundaries() {
        // Exhaustive over the boundary space against an independently
        // written expression: every single-condition mutant (arch, n
        // bounds, m bound, k bound, k alignment, weight alignment,
        // capture, kill switch) flips at least one cell. k = 1600
        // (k % 64 == 0 && k % 128 != 0) kills the k % 128 -> k % 64
        // mutant (HIPF-1783 review N2).
        for is_gfx906 in [false, true] {
            for n in [0, 1, 2, 8, 16, 17, 64, usize::MAX] {
                for m in [0, 32767, 32768, 32769, 202048, usize::MAX] {
                    for k in [0, 32, 1536, 1537, 1600, 1664, 2592, 6656, usize::MAX] {
                        for aligned in [false, true] {
                            for capture in [false, true] {
                                for mmq_on in [false, true] {
                                    let want = is_gfx906
                                        && mmq_on
                                        && aligned
                                        && !capture
                                        && (1..=16).contains(&n)
                                        && m >= 32768
                                        && k > crate::gemv::Q8_0_DECODE_WIDE_MAX_K
                                        && k % 128 == 0;
                                    assert_eq!(
                                        q8_0_gfx906_mmq_head_selected(
                                            is_gfx906, n, m, k, aligned, capture, mmq_on
                                        ),
                                        want,
                                        "is_gfx906={is_gfx906} n={n} m={m} k={k} \
                                         aligned={aligned} capture={capture} mmq_on={mmq_on}",
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q8_0_gfx906_mmq_head_gate_call_site() {
        // Call-site pin: the arm fires inside
        // `gemm_q8_0_batched_f32_chunked` BEFORE the HIPF-1678 wide_exact
        // arm (its reach is a strict subset: same class plus k % 128 == 0,
        // alignment, capture and the kill switch), which itself sits before
        // the scalar fallthrough. The argument list is pinned in full:
        // the loose `contains("self.graphs.capture_mode")` pin proved
        // nothing (the same text appears in the exact_verify call, and the
        // capture -> false mutant survived it — HIPF-1783 review N1).
        let source = include_str!("gemm.rs");
        let method = source
            .split("pub fn gemm_q8_0_batched_f32_chunked(")
            .nth(1)
            .unwrap()
            .split("\n    pub fn ")
            .next()
            .unwrap();
        let arm = method.find("q8_0_gfx906_mmq_head_selected(").unwrap();
        let wide = method.find("q8_0_gfx906_wide_head_selected(").unwrap();
        let fallthrough = method
            .find("self.gemm_q8_0_batched(a_raw, x, y, m, k, n)")
            .unwrap();
        assert!(
            arm < wide && wide < fallthrough,
            "Q8_0 MMQ arm must sit before the wide_exact arm, which sits before the scalar fallthrough"
        );
        assert!(method.contains("return self.gemm_q8_0_mmq_gfx906_batched(a_raw, x, y, m, k, n);"));
        // The full argument list of the gate call as ONE exact string,
        // whitespace-stripped on both sides: order AND polarity are
        // pinned, so the swap/polarity mutants O1 (aligned <-> capture),
        // O2 (`!capture_mode`, which would run MMQ during hipGraph
        // capture) and O3 (m <-> k) all die (HIPF-1836 should-fix 2; the
        // previous contains-per-arg pin only checked the argument SET and
        // all three survived it).
        let call = &method[arm..];
        let call = &call[..call.find(") {").unwrap()];
        let squashed: String = call.chars().filter(|c| !c.is_whitespace()).collect();
        let expected = "q8_0_gfx906_mmq_head_selected(\
            self.arch_caps.is_gfx906(),n,m,k,(a_raw.buf.as_ptr()asusize)%4==0,\
            self.graphs.capture_mode,self.flags.mmq_override!=Some(false),";
        let expected: String = expected.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(
            squashed, expected,
            "gate call must match the exact argument list (order and polarity pinned)"
        );
    }

    #[test]
    fn lds_budget_fits_two_wgs_per_cu() {
        // The dispatcher's shared_mem formula against the 32 KiB/WG budget
        // (2 WGs/CU in the 64 KiB gfx906 cap) at every mmq_x.
        for mmq_x in [8usize, 16, 24, 32, 40, 48, 56, 64] {
            let x_stride = if mmq_x >= 32 { 40 } else { 33 };
            let shared = 128 * x_stride * 4 + 4 * 128 * 4 + mmq_x * 36 * 4;
            assert!(shared <= 32 * 1024, "mmq_x={mmq_x}: {shared} B > 32 KiB");
        }
    }
}
