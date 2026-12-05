// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Q8G256 decode-copy GEMVs (exact gfx1201): the Qwen4-35B-A3B hyper-connection mixers at decode
//! and in the few-row verify.
//!
//! [`DType::Q8G256`] holds the values the Q8_0 decode copy holds (per 32 elements an f16 scale
//! `amax / 127` and int8 codes) regrouped for wide loads: a row is `K / 256` records of 272 bytes,
//! 256 offset-binary codes then the record's eight f16 scales (kernel source
//! `kernels/src/qwen4_gemv_q8g.hip`). A wave reads a record with one 8-byte load per lane where the
//! 34-byte Q8_0 block cost one byte load and one scale load per lane per 32 elements.
//!
//! Row `r` of every launch (`y[r * m + row]`, activation row `r` at `x + r * k`) is BITWISE the
//! `rows == 1` launch of the same shape on that activation row, whatever `rows` (1..=8) and
//! whichever output tile `NO` the launcher picks: the per-output arithmetic never reads the row
//! count (see the kernel header). The decode (one row) and few-row verify launches are therefore
//! interchangeable bit for bit, as the speculative verifier requires.

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;

/// Module of every Q8G256 symbol.
pub const Q8G_MODULE: &str = "qwen4_gemv_q8g";

/// Bytes of one 256-element record: 256 codes and eight f16 scales.
pub const Q8G_RECORD_BYTES: usize = 272;

/// Most activation rows one kernel launch serves; the public launchers split more rows
/// (up to [`crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS`]) into groups of this many, every group
/// exact (rows never interact).
// selector-receipt: receipts/selectors/q8g_max_rows.json
pub const Q8G_MAX_ROWS: usize = 8;

/// K of the K-split HC down (four waves of eight records).
const Q8G_K4_K: usize = 8192;

/// Weight bytes of an `[m, k]` Q8G256 tensor, or `None` for `k % 256 != 0` or an overflow.
pub fn q8g256_bytes(m: usize, k: usize) -> Option<usize> {
    if m == 0 || k == 0 || !k.is_multiple_of(256) {
        return None;
    }
    m.checked_mul(k / 256)?.checked_mul(Q8G_RECORD_BYTES)
}

/// Records per row of the plain rows GEMV kernels (`K = 256 G`): the HC up (`K = 256`).
fn plain_records(k: usize) -> Option<usize> {
    match k {
        256 => Some(1),
        _ => None,
    }
}

/// Output rows per wave of the plain rows GEMV for `rows` activation rows (what the microbench
/// measured fastest: two weight rows per wave up to three activation rows, one past them).
fn plain_tile(rows: usize) -> usize {
    if rows <= 3 {
        2
    } else {
        1
    }
}

/// Output rows per workgroup of the K-split HC down.
const Q8G_K4_TILE: usize = 1;

fn invalid(msg: &str) -> HipError {
    HipError::new(1, msg)
}

impl Gpu {
    /// Whether [`Gpu::gemv_q8g_rows`] serves an `[m, k]` weight over `rows` activation rows.
    pub fn gemv_q8g_rows_admits(m: usize, k: usize, rows: usize) -> bool {
        m > 0
            && plain_records(k).is_some()
            && (1..=crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS).contains(&rows)
    }

    /// Whether [`Gpu::gemv_q8g_hc_down_rows`] serves an `[m, k]` weight over `rows` activation rows.
    pub fn gemv_q8g_hc_down_admits(m: usize, k: usize, rows: usize) -> bool {
        m > 0
            && k == Q8G_K4_K
            && (1..=crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS).contains(&rows)
    }

    /// Requantize a row-major BF16 `[m, k]` weight to a new Q8G256 tensor: the values
    /// [`Gpu::quantize_bf16_q8_0`] stores (f16 scale `amax / 127` per 32, int8 round-to-nearest),
    /// regrouped per 256. `k % 256 == 0`.
    pub fn quantize_bf16_q8g256(
        &mut self,
        weight: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<GpuTensor> {
        let bytes =
            q8g256_bytes(m, k).ok_or_else(|| invalid("quantize_bf16_q8g256 needs K % 256 == 0"))?;
        if weight.dtype != DType::BF16 || weight.numel() < m * k {
            return Err(invalid("quantize_bf16_q8g256 needs a BF16 [m, k]"));
        }
        self.bind_thread()?;
        self.ensure_kernel(
            Q8G_MODULE,
            kernels::QWEN4_GEMV_Q8G_SRC,
            "quantize_bf16_q8g256",
        )?;
        let blocks = (m * k / 32) as i32;
        let blocks_per_row = (k / 32) as i32;
        let out = self.alloc_tensor(&[bytes], DType::Q8G256)?;
        let w_ptr = weight.buf.as_ptr();
        let o_ptr = out.buf.as_ptr();
        let mut params: Vec<*mut c_void> = vec![
            &w_ptr as *const _ as *mut c_void,
            &o_ptr as *const _ as *mut c_void,
            &blocks as *const _ as *mut c_void,
            &blocks_per_row as *const _ as *mut c_void,
        ];
        let launched = self.launch_maybe_blob(
            "quantize_bf16_q8g256",
            [(blocks as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w_ptr);
                b.push_ptr(o_ptr);
                b.push_i32(blocks);
                b.push_i32(blocks_per_row);
                b
            },
        );
        match launched {
            Ok(()) => Ok(out),
            Err(error) => {
                let _ = self.free_tensor(out);
                Err(error)
            }
        }
    }

    fn q8g_check(
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        let bytes = q8g256_bytes(m, k).ok_or_else(|| invalid("Q8G256 GEMV needs K % 256 == 0"))?;
        if !(1..=Q8G_MAX_ROWS).contains(&rows) {
            return Err(invalid("Q8G256 GEMV serves 1..=8 activation rows"));
        }
        if weight.dtype != DType::Q8G256
            || x.dtype != DType::F32
            || y.dtype != DType::F32
            || weight.buf.size() < bytes
            || x.buf.size() < rows * k * 4
            || y.buf.size() < rows * m * 4
        {
            return Err(invalid(
                "Q8G256 GEMV needs a full Q8G256 weight and F32 [rows, k] x / [rows, m] y",
            ));
        }
        Ok(())
    }

    /// `y[r, row] = dot(W[row], x[r])` of a Q8G256 `[m, k]` weight over `rows` (1..=64) activation
    /// rows, `k` in {256, 512, 2048}: one launch up to eight rows, groups of eight past them.
    /// Row `r` is bitwise the `rows == 1` launch's on `x[r]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8g_rows(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        if rows > Q8G_MAX_ROWS {
            if rows > crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS {
                return Err(invalid("Q8G256 GEMV serves at most 64 activation rows"));
            }
            for (first, n) in crate::prefill_invariant::few_row_groups(rows) {
                let xg = x.sub_offset(first * k, n * k);
                let yg = y.sub_offset(first * m, n * m);
                self.gemv_q8g_rows_tile(weight, &xg, &yg, m, k, n, plain_tile(n))?;
            }
            return Ok(());
        }
        self.gemv_q8g_rows_tile(weight, x, y, m, k, rows, plain_tile(rows))
    }

    /// [`Gpu::gemv_q8g_rows`] with an explicit output tile `no` (weight rows per wave, 1 or 2):
    /// the microbench's sweep. Every tile gives the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8g_rows_tile(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
        no: usize,
    ) -> HipResult<()> {
        Self::q8g_check(weight, x, y, m, k, rows)?;
        let g = plain_records(k).ok_or_else(|| invalid("Q8G256 rows GEMV needs K == 256"))?;
        if !matches!((g, no), (1, 1 | 2)) {
            return Err(invalid("Q8G256 rows GEMV: no such output tile"));
        }
        self.bind_thread()?;
        let func = format!("gemv_q8g_rows_g{g}_o{no}_r{rows}");
        self.ensure_kernel(Q8G_MODULE, kernels::QWEN4_GEMV_Q8G_SRC, &func)?;
        let w_ptr = weight.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let mut params: Vec<*mut c_void> = vec![
            &w_ptr as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &y_ptr as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            &func,
            [m.div_ceil(2 * no) as u32, 1, 1],
            [64, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w_ptr);
                b.push_ptr(x_ptr);
                b.push_ptr(y_ptr);
                b.push_i32(m_val);
                b
            },
        )
    }

    /// The HC read down: `y[r, row] = hc_act(dot(W[row], x[r]))` of a Q8G256 `[m, 8192]` weight over
    /// `rows` (1..=64) activation rows, K split over four waves (one launch up to eight rows,
    /// groups of eight past them), `hc_act_scale` the HC activation's scale (`None`: no
    /// activation). Row `r` is bitwise the `rows == 1` launch's on `x[r]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8g_hc_down_rows(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        hc_act_scale: Option<f32>,
        rows: usize,
    ) -> HipResult<()> {
        if rows > Q8G_MAX_ROWS {
            if rows > crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS {
                return Err(invalid("Q8G256 GEMV serves at most 64 activation rows"));
            }
            for (first, n) in crate::prefill_invariant::few_row_groups(rows) {
                let xg = x.sub_offset(first * k, n * k);
                let yg = y.sub_offset(first * m, n * m);
                self.gemv_q8g_hc_down_rows_tile(
                    weight,
                    &xg,
                    &yg,
                    m,
                    k,
                    hc_act_scale,
                    n,
                    Q8G_K4_TILE,
                )?;
            }
            return Ok(());
        }
        self.gemv_q8g_hc_down_rows_tile(weight, x, y, m, k, hc_act_scale, rows, Q8G_K4_TILE)
    }

    /// [`Gpu::gemv_q8g_hc_down_rows`] with an explicit output tile `no` (weight rows per workgroup,
    /// 1): kept explicit for the byte oracle. Every tile gives the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8g_hc_down_rows_tile(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        hc_act_scale: Option<f32>,
        rows: usize,
        no: usize,
    ) -> HipResult<()> {
        Self::q8g_check(weight, x, y, m, k, rows)?;
        if k != Q8G_K4_K || no != 1 {
            return Err(invalid(
                "Q8G256 HC down needs K == 8192 and an output tile of 1",
            ));
        }
        self.bind_thread()?;
        let func = format!("gemv_q8g_k4_rows_o{no}_r{rows}");
        self.ensure_kernel(Q8G_MODULE, kernels::QWEN4_GEMV_Q8G_SRC, &func)?;
        let w_ptr = weight.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let scale = hc_act_scale.unwrap_or(1.0);
        let hc_act = i32::from(hc_act_scale.is_some());
        let mut params: Vec<*mut c_void> = vec![
            &w_ptr as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &y_ptr as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &hc_act as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            &func,
            [m.div_ceil(no) as u32, 1, 1],
            [128, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w_ptr);
                b.push_ptr(x_ptr);
                b.push_ptr(y_ptr);
                b.push_i32(m_val);
                b.push_f32(scale);
                b.push_i32(hc_act);
                b
            },
        )
    }
}
