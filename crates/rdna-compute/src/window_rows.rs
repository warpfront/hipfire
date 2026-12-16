// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! hipcc few-row MQ4G256V2 GEMV of the Inkling-2 verify window (design slice
//! 1C), exact gfx1201.
//!
//! [`Gpu::gemv_mq4g256v2_rows_x4_window`] is the hipcc twin of
//! [`Gpu::gemv_mq4g256v2_rows_x4`]'s embedded PeaceMaker tile for the
//! one-launch window case: up to four matrices that read the same rotated
//! `[rows, k]` F32 `x`, `rows` = 1..=8 columns, each output element bitwise the
//! singleton `gemv_mq4g256v2_multirow_r2` (the shipped C1 one-row GEMV on
//! gfx1201) on that activation row. The arithmetic argument is documented in
//! `kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1201.hip`; the hardware proof
//! is `hipfire-arch-inkling2/tests/dense_window_hw.rs`. No PeaceMaker object,
//! and nothing in the default dispatch selects it.

use crate::dispatch::{Gpu, GpuTensor};
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;

/// Most columns of one launch: the verify window's fixed width, one compiled entry per row count.
// selector-receipt: receipts/selectors/inkling2_window_rows_max.json
pub const WINDOW_ROWS_MAX: usize = 8;
/// Module key (an unregistered ordinary hipcc module).
pub const WINDOW_ROWS_MODULE: &str = "gemv_mq4g256v2_rows_x4_window_gfx1201";
/// Waves per workgroup (the kernel is compiled for 16: 32 rows per workgroup, or 16
/// rows when the columns are split into two halves for N > 4).
const WAVES: usize = 16;
/// Device symbols, indexed by `rows - 1`.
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

/// Kernel source.
pub const WINDOW_ROWS_SRC: &str =
    include_str!("../../../kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1201.hip");

fn err(msg: impl AsRef<str>) -> HipError {
    HipError::new(0, msg.as_ref())
}

impl Gpu {
    /// Whether [`Self::gemv_mq4g256v2_rows_x4_window`] is admitted at `rows`.
    pub fn rows_x4_window_admitted(&self, rows: usize) -> bool {
        self.arch_caps.is_gfx1201() && (1..=WINDOW_ROWS_MAX).contains(&rows)
    }

    /// `y_p[c * m_p + i] = (W_p . x[c])[i]` for the parts `(W_p, y_p, m_p)`
    /// (unused slots `m == 0`), `c < rows`. Operands as
    /// [`Gpu::gemv_mq4g256v2_rows_x4`] (MQ4G256V2 weights `[m_p, k]`, 136 B per
    /// 256-group, F32 `x [rows, k]` already rotated, F32 `y_p [rows, m_p]`),
    /// 1..=8 rows, exact gfx1201.
    pub fn gemv_mq4g256v2_rows_x4_window(
        &mut self,
        parts: [(&GpuTensor, &GpuTensor, usize); 4],
        x: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "gemv_mq4g256v2_rows_x4_window";
        if !self.rows_x4_window_admitted(rows) {
            return Err(err(format!(
                "{WHAT}: needs exact gfx1201 and 1..=8 rows, got {rows}"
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
}
