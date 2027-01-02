// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! hipcc few-row MQ4G256V2 GEMV of the Inkling-2 verify window (design slice
//! 1C), exact gfx1201 and gfx1151.
//!
//! [`Gpu::gemv_mq4g256v2_rows_x4_window`] is the hipcc twin of
//! [`Gpu::gemv_mq4g256v2_rows_x4`]'s embedded PeaceMaker tile for the
//! one-launch window case: matrices that read the same rotated `[rows, k]`
//! F32 `x`, `rows` = 1..=8 columns per launch (gfx1151 chunks wider windows
//! into blocks of at most 8 columns, HIPF-2273 round 2), each output element
//! bitwise the singleton one-row C1 GEMV of that activation row
//! (`gemv_mq4g256v2_multirow_r2`, the shipped C1 one-row GEMV on both cards). On gfx1201 one launch covers up to
//! four matrices (the `WinParts` struct); on gfx1151 one launch covers all
//! four parts too (HIPF-2273 round 3; rounds 1-2 launched once per part).
//! No PeaceMaker object, and nothing in the default dispatch selects
//! it. The arithmetic argument of each card's kernel is documented in its
//! source (`kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1201.hip`,
//! `kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1151.hip`); the hardware
//! proofs are `hipfire-arch-inkling2/tests/dense_window_hw.rs` (gfx1201) and
//! `window_gfx1151_is_bit_identical_to_r2_launches` in this crate (gfx1151).

use crate::dispatch::{DType, Gpu, GpuTensor};
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;

/// Most columns of one launch: the verify window's fixed width, one compiled entry per row count.
// selector-receipt: receipts/selectors/inkling2_window_rows_max.json
pub const WINDOW_ROWS_MAX: usize = 8;
/// Module key (an unregistered ordinary hipcc module), gfx1201.
pub const WINDOW_ROWS_MODULE: &str = "gemv_mq4g256v2_rows_x4_window_gfx1201";
/// Module key, gfx1151 (HIPF-2273).
pub const WINDOW_ROWS_MODULE_GFX1151: &str = "gemv_mq4g256v2_rows_x4_window_gfx1151";
/// Waves per workgroup (the kernel is compiled for 16: 32 rows per workgroup, or 16
/// rows when the columns are split into two halves for N > 4).
const WAVES: usize = 16;
/// Device symbols, indexed by `rows - 1`, gfx1201.
pub const WINDOW_ROWS_SYMBOLS: [&str; WINDOW_ROWS_MAX] = [
    "gemv_mq4g256v2_rows_x4_window_n1",
    "gemv_mq4g256v2_rows_x4_window_n2",
    "gemv_mq4g256v2_rows_x4_window_n3",
    "gemv_mq4g256v2_rows_x4_window_n4",
    "gemv_mq4g256v2_rows_x4_window_n5",
    "gemv_mq4g256v2_rows_x4_window_n6",
    "gemv_mq4g256v2_rows_x4_window_n7",
    "gemv_mq4g256v2_rows_x4_window_n8",
];
/// Device symbols, indexed by `rows - 1`, gfx1151 (HIPF-2273).
pub const WINDOW_ROWS_SYMBOLS_GFX1151: [&str; WINDOW_ROWS_MAX] = [
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n1",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n2",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n3",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n4",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n5",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n6",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n7",
    "gemv_mq4g256v2_rows_x4_window_gfx1151_n8",
];

/// Kernel source, gfx1201.
pub const WINDOW_ROWS_SRC: &str =
    include_str!("../../../kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1201.hip");
/// Kernel source, gfx1151 (HIPF-2273): the same runtime prefix as
/// `GEMV_MQ4G256V2_MULTIROW_SRC` (the weight-cache policy resolves to plain
/// pointer loads on gfx1151, as in the singleton), then the kernel file.
pub const WINDOW_ROWS_SRC_GFX1151: &str = concat!(
    "#define HIPFIRE_GFX12_WEIGHT_CACHE_ELIGIBLE 1\n",
    include_str!("../../../kernels/src/gfx12_weight_cache_policy.inc"),
    include_str!("../../../kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1151.hip")
);

fn err(msg: impl AsRef<str>) -> HipError {
    HipError::new(0, msg.as_ref())
}

impl Gpu {
    /// Whether [`Self::gemv_mq4g256v2_rows_x4_window`] is admitted at `rows`.
    /// gfx1151 admits any positive width: the launcher chunks the rows into
    /// blocks of at most [`WINDOW_ROWS_MAX`] columns (HIPF-2273 round 2; the
    /// lane C1 oracle saw a 22-row window dense site). gfx1201 admits
    /// 1..=[`WINDOW_ROWS_MAX`].
    pub fn rows_x4_window_admitted(&self, rows: usize) -> bool {
        if self.arch_caps.is_gfx1151() {
            rows >= 1
        } else {
            self.arch_caps.is_gfx1201() && (1..=WINDOW_ROWS_MAX).contains(&rows)
        }
    }

    /// `y_p[c * m_p + i] = (W_p . x[c])[i]` for the parts `(W_p, y_p, m_p)`
    /// (unused slots `m == 0`), `c < rows`. Operands as
    /// [`Gpu::gemv_mq4g256v2_rows_x4`] (MQ4G256V2 weights `[m_p, k]`, 136 B per
    /// 256-group, F32 `x [rows, k]` already rotated, F32 `y_p [rows, m_p]`).
    /// Exact gfx1201 (1..=8 rows) and gfx1151 (any positive width; the
    /// launcher chunks wider windows into blocks of at most 8 columns, each
    /// chunk bitwise the r2 singleton rows). On gfx1201 one launch covers
    /// all parts; on gfx1151 one launch covers all parts too (HIPF-2273
    /// round 3; rounds 1-2 launched once per part).
    pub fn gemv_mq4g256v2_rows_x4_window(
        &mut self,
        parts: [(&GpuTensor, &GpuTensor, usize); 4],
        x: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "gemv_mq4g256v2_rows_x4_window";
        if rows == 0 {
            return Err(err(format!(
                "{WHAT}: needs at least 1 row, got 0 on {}",
                self.arch
            )));
        }
        if self.arch_caps.is_gfx1151() {
            return self.gemv_mq4g256v2_rows_x4_window_gfx1151(parts, x, k, rows);
        }
        if !self.rows_x4_window_admitted(rows) {
            return Err(err(format!(
                "{WHAT}: needs exact gfx1201 and 1..=8 rows, got {rows} on {}",
                self.arch
            )));
        }
        if k == 0 || !k.is_multiple_of(256) || k > i32::MAX as usize {
            return Err(err(format!(
                "{WHAT}: K {k} must be a positive multiple of 256"
            )));
        }
        let x_bytes = rows * k * 4;
        if x.buf.size() < x_bytes {
            return Err(err(format!(
                "{WHAT}: x holds {} B, needs {x_bytes} B",
                x.buf.size()
            )));
        }
        let fits = |n: usize| n <= u32::MAX as usize;
        if !fits(x_bytes) {
            return Err(err(format!("{WHAT}: x exceeds 32-bit byte offsets")));
        }
        // N > 4 splits the waves into two column halves over the same rows.
        let rows_per_wg = if rows > 4 { WAVES } else { 2 * WAVES };
        let mut blocks = 0usize;
        let mut bytes = x_bytes;
        for &(w, y, m) in &parts {
            if m == 0 {
                continue;
            }
            let w_bytes = m * (k / 256) * 136;
            let y_bytes = rows * m * 4;
            if m > i32::MAX as usize
                || !fits(w_bytes)
                || !fits(y_bytes)
                || w.buf.size() < w_bytes
                || y.buf.size() < y_bytes
            {
                return Err(err(format!(
                    "{WHAT}: part m {m} needs weights {w_bytes} B and y {y_bytes} B within 32-bit offsets"
                )));
            }
            blocks += m.div_ceil(rows_per_wg);
            bytes += w_bytes + y_bytes;
        }
        if blocks == 0 {
            return Err(err(format!("{WHAT}: needs at least one part with m > 0")));
        }
        self.bind_thread()?;
        let symbol = WINDOW_ROWS_SYMBOLS[rows - 1];
        self.ensure_kernel(WINDOW_ROWS_MODULE, WINDOW_ROWS_SRC, symbol)?;
        let a = parts.map(|(w, _, m)| {
            if m == 0 {
                std::ptr::null_mut()
            } else {
                w.buf.as_ptr()
            }
        });
        let y = parts.map(|(_, y, m)| {
            if m == 0 {
                std::ptr::null_mut()
            } else {
                y.buf.as_ptr()
            }
        });
        let m = parts.map(|(_, _, m)| m as i32);
        let x_ptr = x.buf.as_ptr();
        let k_val = k as i32;
        // The kernel takes `WinParts { a[4], y[4], m[4] }` by value (80 B), then
        // x and K: one param slot for the struct.
        #[repr(C)]
        struct WinParts {
            a: [*mut c_void; 4],
            y: [*mut c_void; 4],
            m: [i32; 4],
        }
        let wp = WinParts { a, y, m };
        let mut params: Vec<*mut c_void> = vec![
            &wp as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
        ];
        let timer = crate::profile::begin_timer(&self.hip, "gemv", symbol, bytes);
        let result = self.launch_maybe_blob(
            symbol,
            [blocks as u32, 1, 1],
            [(32 * WAVES) as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                for p in a {
                    b.push_ptr(p);
                }
                for p in y {
                    b.push_ptr(p);
                }
                for v in m {
                    b.push_i32(v);
                }
                b.push_ptr(x_ptr);
                b.push_i32(k_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// The gfx1151 arm of [`Self::gemv_mq4g256v2_rows_x4_window`] (HIPF-2273):
    /// ONE launch covers all four parts, grid `sum_p ceil(m_p/2)` waves of
    /// 32 lanes (one wave per output row pair of one part, the singleton
    /// r2's grid summed over the parts), each wave applying its row pair's
    /// weights to all `rows` columns. Every output element is bitwise the
    /// singleton `gemv_mq4g256v2_multirow_r2` row on that column. Widths
    /// above [`WINDOW_ROWS_MAX`] chunk into blocks of at most that many
    /// columns (HIPF-2273 round 2); each chunk recurses into this
    /// function. Round 3 (HIPF-2273): the launch covers all parts at once
    /// and the kernel double-buffers the x tiles of the columns in a
    /// register ring — the tile-efficiency levers of the PeaceMaker
    /// `rows_x4` tile taken without its arithmetic (the round 1
    /// attribution showed the sites are bound by per-column work, not by
    /// weight loads).
    fn gemv_mq4g256v2_rows_x4_window_gfx1151(
        &mut self,
        parts: [(&GpuTensor, &GpuTensor, usize); 4],
        x: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "gemv_mq4g256v2_rows_x4_window (gfx1151)";
        if k == 0 || !k.is_multiple_of(256) || k > i32::MAX as usize {
            return Err(err(format!(
                "{WHAT}: K {k} must be a positive multiple of 256"
            )));
        }
        let x_bytes = rows * k * 4;
        if x.dtype != DType::F32 || x.buf.size() < x_bytes {
            return Err(err(format!(
                "{WHAT}: x must be F32 holding {x_bytes} B (has {} B)",
                x.buf.size()
            )));
        }
        let fits = |n: usize| n <= u32::MAX as usize;
        if !fits(x_bytes) {
            return Err(err(format!("{WHAT}: x exceeds 32-bit byte offsets")));
        }
        let mut any = false;
        let mut bytes = x_bytes;
        for &(w, y, m) in &parts {
            if m == 0 {
                continue;
            }
            any = true;
            let w_bytes = m * (k / 256) * 136;
            let y_bytes = rows * m * 4;
            if m > i32::MAX as usize
                || y.dtype != DType::F32
                || !fits(w_bytes)
                || !fits(y_bytes)
                || w.buf.size() < w_bytes
                || y.buf.size() < y_bytes
            {
                return Err(err(format!(
                    "{WHAT}: part m {m} needs F32 weights {w_bytes} B and y {y_bytes} B within 32-bit offsets"
                )));
            }
            bytes += w_bytes + y_bytes;
        }
        if !any {
            return Err(err(format!("{WHAT}: needs at least one part with m > 0")));
        }
        if rows > WINDOW_ROWS_MAX {
            // HIPF-2273 round 2: chunk a wide window into blocks of at most
            // WINDOW_ROWS_MAX columns. The validation above covers the full
            // width, so every chunk view is in bounds. Each chunk launch is
            // bitwise the r2 singleton rows of its columns (the hardware gate
            // proves per-column independence at every width), so a wide
            // window stays exact. This fixes the lane C1 oracle failure at
            // 22 rows.
            for r0 in (0..rows).step_by(WINDOW_ROWS_MAX) {
                let n = (rows - r0).min(WINDOW_ROWS_MAX);
                let xc = x
                    .try_sub_offset(r0 * k, n * k)
                    .map_err(|e| err(format!("{WHAT}: x chunk at row {r0}: {e}")))?;
                let mut yv: [Option<GpuTensor>; 4] = [None, None, None, None];
                for (i, &(_, y, m)) in parts.iter().enumerate() {
                    if m > 0 {
                        yv[i] = Some(
                            y.try_sub_offset(r0 * m, n * m)
                                .map_err(|e| err(format!("{WHAT}: y chunk at row {r0}: {e}")))?,
                        );
                    }
                }
                let chunk: [(&GpuTensor, &GpuTensor, usize); 4] = [
                    (parts[0].0, yv[0].as_ref().unwrap_or(parts[0].1), parts[0].2),
                    (parts[1].0, yv[1].as_ref().unwrap_or(parts[1].1), parts[1].2),
                    (parts[2].0, yv[2].as_ref().unwrap_or(parts[2].1), parts[2].2),
                    (parts[3].0, yv[3].as_ref().unwrap_or(parts[3].1), parts[3].2),
                ];
                self.gemv_mq4g256v2_rows_x4_window_gfx1151(chunk, &xc, k, n)?;
            }
            return Ok(());
        }
        self.bind_thread()?;
        let symbol = WINDOW_ROWS_SYMBOLS_GFX1151[rows - 1];
        self.ensure_kernel(WINDOW_ROWS_MODULE_GFX1151, WINDOW_ROWS_SRC_GFX1151, symbol)?;
        // One launch for all four parts (HIPF-2273 round 3): the kernel
        // takes `WinParts { a[4], y[4], m[4] }` by value (80 B), then x and
        // K, and routes each workgroup to its part from the cumulative
        // row-pair counts. Grid.x sums the row pairs of all parts.
        let a = parts.map(|(w, _, m)| {
            if m == 0 {
                std::ptr::null_mut()
            } else {
                w.buf.as_ptr()
            }
        });
        let y = parts.map(|(_, y, m)| {
            if m == 0 {
                std::ptr::null_mut()
            } else {
                y.buf.as_ptr()
            }
        });
        let m = parts.map(|(_, _, m)| m as i32);
        #[repr(C)]
        struct WinParts {
            a: [*mut c_void; 4],
            y: [*mut c_void; 4],
            m: [i32; 4],
        }
        let wp = WinParts { a, y, m };
        let x_ptr = x.buf.as_ptr();
        let k_val = k as i32;
        let blocks: usize = parts.iter().map(|&(_, _, m)| m.div_ceil(2)).sum();
        let mut params: Vec<*mut c_void> = vec![
            &wp as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
        ];
        let timer = crate::profile::begin_timer(&self.hip, "gemv", symbol, bytes);
        let result = self.launch_maybe_blob(
            symbol,
            [blocks as u32, 1, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                for p in a {
                    b.push_ptr(p);
                }
                for p in y {
                    b.push_ptr(p);
                }
                for v in m {
                    b.push_i32(v);
                }
                b.push_ptr(x_ptr);
                b.push_i32(k_val);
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
    use crate::dispatch::DType;

    /// Direct launch of the incumbent `gemv_mq4g256v2_multirow_r2` symbol in
    /// the default MQ4V2 multirow module, bypassing the arch-selected launcher
    /// (the shipped C1 one-row GEMV on gfx1151). Same helper shape as the
    /// `mq4v2_multirow_r2_x3_tests` module in gemv.rs.
    fn launch_r2(gpu: &mut Gpu, a: &GpuTensor, x: &GpuTensor, y: &GpuTensor, m: usize, k: usize) {
        const SYMBOL: &str = "gemv_mq4g256v2_multirow_r2";
        gpu.ensure_kernel(
            "gemv_hfq4g256_multirow_default_mq4v2",
            crate::kernels::GEMV_MQ4G256V2_MULTIROW_SRC,
            SYMBOL,
        )
        .expect("compile incumbent r2");
        let (a_ptr, x_ptr, y_ptr) = (a.buf.as_ptr(), x.buf.as_ptr(), y.buf.as_ptr());
        let (m_val, k_val) = (m as i32, k as i32);
        let mut params: [*mut c_void; 5] = [
            &a_ptr as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &y_ptr as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
        ];
        gpu.launch_maybe_blob(
            SYMBOL,
            [m.div_ceil(2) as u32, 1, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(a_ptr);
                b.push_ptr(x_ptr);
                b.push_ptr(y_ptr);
                b.push_i32(m_val);
                b.push_i32(k_val);
                b
            },
        )
        .expect("launch incumbent r2");
    }

    /// Deterministic MQ4G256V2 weights: 136 B/group = four fp16 headers
    /// (scale/offset pairs) + 128 B of random nibbles; every header finite.
    /// Same recipe as the x3 hardware test in gemv.rs.
    fn synth_mq4v2(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let groups = k / 256;
        let mut st = seed;
        let mut next = move || -> u32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 32) as u32
        };
        let mut bytes = vec![0u8; rows * groups * 136];
        for group in bytes.chunks_exact_mut(136) {
            for (i, base) in [0x2c00u16, 0xb000, 0x2a00, 0x3000].into_iter().enumerate() {
                let bits = base + (next() & 0x3f) as u16;
                group[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            }
            for word in group[8..].chunks_exact_mut(4) {
                word.copy_from_slice(&next().to_le_bytes());
            }
        }
        bytes
    }

    /// Realistic rotated activations: bell-shaped (sum of three uniforms),
    /// rounded to BF16-representable F32 values, never exactly zero.
    fn synth_x(k: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        let mut uniform = move || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        (0..k)
            .map(|_| {
                let v = half::bf16::from_f32((uniform() + uniform() + uniform()) * 0.6).to_f32();
                if v == 0.0 {
                    1.0 / 4096.0
                } else {
                    v
                }
            })
            .collect()
    }

    /// HIPF-2273 hardware gate: the gfx1151 window kernel
    /// (`gemv_mq4g256v2_rows_x4_window`, one part) over (M, K, N) must equal
    /// N direct launches of the incumbent r2 singleton (one per activation
    /// column, the per-row C1 fallback of HIPF-2014) bit for bit, at every
    /// width N = 1..=8, at the wide widths N = 9, 13, 22 (the launcher chunks
    /// those into blocks of at most 8 columns; regression for the lane C1
    /// oracle failure at 22 rows), and over K shapes with and without tail
    /// groups.
    ///
    /// Run on halo gfx1151:
    /// `cargo test -p rdna-compute --release --lib window_rows::tests -- --ignored --nocapture`
    #[test]
    #[ignore = "requires a gfx1151 GPU and working HIP toolchain"]
    fn window_gfx1151_is_bit_identical_to_r2_launches() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skip: no usable GPU ({e:?})");
                return;
            }
        };
        if !gpu.arch_caps.is_gfx1151() {
            eprintln!("skip: not gfx1151 (arch {})", gpu.arch);
            return;
        }
        // (M, K): K = 2048 no tail, 2304 tail 1, 2560 tail 2, 2816 tail 3;
        // M odd and even; the head shape M = 201024, K = 2304.
        let shapes: [(usize, usize); 6] = [
            (48, 2048),
            (47, 2304),
            (2304, 2304),
            (3072, 2560),
            (6144, 2816),
            (201024, 2304),
        ];
        for &(m, k) in &shapes {
            let w_bytes = synth_mq4v2(m, k, 0x5eed_0000 + m as u64 * 7 + k as u64);
            let w = gpu
                .upload_raw(&w_bytes, &[w_bytes.len()])
                .expect("weight upload");
            // Widths above WINDOW_ROWS_MAX chunk into blocks of at most
            // WINDOW_ROWS_MAX columns; each chunk must stay bitwise the r2
            // rows (regression for the lane C1 oracle failure at 22 rows).
            // The head shape keeps only n = 9 to bound the reference launches.
            let mut widths: Vec<usize> = (1..=WINDOW_ROWS_MAX).collect();
            if m <= 6144 {
                widths.extend([9, 13, 22]);
            } else {
                widths.push(9);
            }
            for n in widths {
                let mut x_host = Vec::with_capacity(n * k);
                for c in 0..n {
                    x_host.extend_from_slice(&synth_x(k, 0xa11c_e5ed + c as u64 * 131 + k as u64));
                }
                let x = gpu.upload_f32(&x_host, &[n * k]).expect("x upload");
                let sentinel = |gpu: &mut Gpu| {
                    let host = vec![f32::from_bits(0x7fc0_1234); n * m];
                    gpu.upload_f32(&host, &[n * m]).expect("y upload")
                };
                let y_ref = sentinel(&mut gpu);
                let y_win = sentinel(&mut gpu);
                // Reference: N singleton launches, one per column (row views).
                for c in 0..n {
                    let xc = x.sub_offset(c * k, k);
                    let yc = y_ref.sub_offset(c * m, m);
                    launch_r2(&mut gpu, &w, &xc, &yc, m, k);
                }
                // Candidate: one window launch over all N columns.
                let null = gpu.alloc_tensor(&[1], DType::Raw).expect("null part");
                let parts: [(&GpuTensor, &GpuTensor, usize); 4] = [
                    (&w, &y_win, m),
                    (&null, &null, 0),
                    (&null, &null, 0),
                    (&null, &null, 0),
                ];
                gpu.gemv_mq4g256v2_rows_x4_window(parts, &x, k, n)
                    .expect("window launch");
                gpu.hip.device_synchronize().expect("sync");
                let reference = gpu.download_f32(&y_ref).expect("ref download");
                let got = gpu.download_f32(&y_win).expect("win download");
                assert!(
                    reference.iter().all(|v| v.is_finite()) && reference.iter().any(|v| *v != 0.0),
                    "M {m} K {k} N {n}: incumbent r2 output not finite/nonzero"
                );
                let differing = reference
                    .iter()
                    .zip(&got)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differing, 0,
                    "M {m} K {k} N {n}: window differs from the r2 rows in {differing} outputs"
                );
                for t in [x, y_ref, y_win, null] {
                    gpu.free_tensor(t).expect("free");
                }
            }
            gpu.free_tensor(w).expect("free weights");
        }
    }

    /// HIPF-2273 round 3 hardware gate: ONE multi-part window launch (all
    /// four parts at once, HIPF-2273 round 3) must equal, bit for bit, the
    /// per-part per-column r2 singleton launches, at the widths N = 1, 5, 8
    /// and the chunked width 13 (the launcher splits it into blocks of at
    /// most 8 columns), over parts with different M (an unused m = 0 slot,
    /// odd and even M, K with and without tail groups).
    ///
    /// Run on halo gfx1151:
    /// `cargo test -p rdna-compute --release --lib window_rows::tests -- --ignored --nocapture`
    #[test]
    #[ignore = "requires a gfx1151 GPU and working HIP toolchain"]
    fn window_gfx1151_multipart_is_bit_identical_to_r2_launches() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skip: no usable GPU ({e:?})");
                return;
            }
        };
        if !gpu.arch_caps.is_gfx1151() {
            eprintln!("skip: not gfx1151 (arch {})", gpu.arch);
            return;
        }
        // (K, [m0, m1, m2, m3]): K = 2048 no tail, 2560 tail 2; odd and
        // even M; an unused m = 0 slot in the middle and at the end.
        let cases: [(usize, [usize; 4]); 2] =
            [(2048, [48, 47, 0, 2304]), (2560, [3072, 0, 0, 6144])];
        for &(k, ms) in &cases {
            let mut ws: Vec<Option<GpuTensor>> = Vec::new();
            for (i, &m) in ms.iter().enumerate() {
                if m == 0 {
                    ws.push(None);
                    continue;
                }
                let w_bytes = synth_mq4v2(m, k, 0x5eed_1000 + i as u64 * 7 + k as u64);
                let w = gpu
                    .upload_raw(&w_bytes, &[w_bytes.len()])
                    .expect("weight upload");
                ws.push(Some(w));
            }
            for n in [1usize, 5, 8, 13] {
                let mut x_host = Vec::with_capacity(n * k);
                for c in 0..n {
                    x_host.extend_from_slice(&synth_x(k, 0xa11c_e5ed + c as u64 * 131 + k as u64));
                }
                let x = gpu.upload_f32(&x_host, &[n * k]).expect("x upload");
                let mut y_refs: Vec<Option<GpuTensor>> = Vec::new();
                let mut y_wins: Vec<Option<GpuTensor>> = Vec::new();
                for &m in ms.iter() {
                    if m == 0 {
                        y_refs.push(None);
                        y_wins.push(None);
                        continue;
                    }
                    let sentinel = |gpu: &mut Gpu| {
                        let host = vec![f32::from_bits(0x7fc0_1234); n * m];
                        gpu.upload_f32(&host, &[n * m]).expect("y upload")
                    };
                    y_refs.push(Some(sentinel(&mut gpu)));
                    y_wins.push(Some(sentinel(&mut gpu)));
                }
                // Reference: per part, per column, one r2 singleton launch.
                for (i, &m) in ms.iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    let w = ws[i].as_ref().unwrap();
                    for c in 0..n {
                        let xc = x.sub_offset(c * k, k);
                        let yc = y_refs[i].as_ref().unwrap().sub_offset(c * m, m);
                        launch_r2(&mut gpu, w, &xc, &yc, m, k);
                    }
                }
                // Candidate: ONE window launch over all four parts.
                let null = gpu.alloc_tensor(&[1], DType::Raw).expect("null part");
                let mut parts: [(&GpuTensor, &GpuTensor, usize); 4] = [(&null, &null, 0); 4];
                for (i, &m) in ms.iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    parts[i] = (ws[i].as_ref().unwrap(), y_wins[i].as_ref().unwrap(), m);
                }
                gpu.gemv_mq4g256v2_rows_x4_window(parts, &x, k, n)
                    .expect("window launch");
                gpu.hip.device_synchronize().expect("sync");
                for (i, &m) in ms.iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    let reference = gpu
                        .download_f32(y_refs[i].as_ref().unwrap())
                        .expect("ref download");
                    let got = gpu
                        .download_f32(y_wins[i].as_ref().unwrap())
                        .expect("win download");
                    assert!(
                        reference.iter().all(|v| v.is_finite())
                            && reference.iter().any(|v| *v != 0.0),
                        "K {k} part {i} m {m} N {n}: incumbent r2 output not finite/nonzero"
                    );
                    let differing = reference
                        .iter()
                        .zip(&got)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(
                        differing, 0,
                        "K {k} part {i} m {m} N {n}: window differs from the r2 rows in {differing} outputs"
                    );
                }
                gpu.free_tensor(x).expect("free");
                gpu.free_tensor(null).expect("free");
                for i in 0..4 {
                    if ms[i] == 0 {
                        continue;
                    }
                    gpu.free_tensor(y_refs[i].take().unwrap()).expect("free");
                    gpu.free_tensor(y_wins[i].take().unwrap()).expect("free");
                }
            }
            for w in ws.into_iter().flatten() {
                gpu.free_tensor(w).expect("free weights");
            }
        }
    }
}
