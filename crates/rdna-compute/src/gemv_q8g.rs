// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Q8G256 decode-copy GEMVs: the Qwen4-35B-A3B hyper-connection mixers, shared
//! expert and router at decode and in the few-row verify.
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

/// Most activation rows one kernel launch serves (every kernel, K = 2048 included: its row loop
/// runs the rows in chunks of three); the public launchers split more rows
/// (up to [`crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS`]) into groups of this many, every group
/// exact (rows never interact).
// selector-receipt: receipts/selectors/q8g_max_rows.json
pub const Q8G_MAX_ROWS: usize = 8;

/// K of the K-split HC down (four waves of eight records).
const Q8G_K4_K: usize = 8192;

/// K of the multi-segment launch (router, selector, shared gate / up).
const Q8G_MULTI_K: usize = 2048;

/// K of the one-row shared down with the scaled-add epilogue, and its output tile (rows per wave).
const Q8G_SADD_K: usize = 512;
const Q8G_SADD_TILE: usize = 2;

/// Weight bytes of an `[m, k]` Q8G256 tensor, or `None` for `k % 256 != 0` or an overflow.
pub fn q8g256_bytes(m: usize, k: usize) -> Option<usize> {
    if m == 0 || k == 0 || !k.is_multiple_of(256) {
        return None;
    }
    m.checked_mul(k / 256)?.checked_mul(Q8G_RECORD_BYTES)
}

// Until the whole group succeeds, the caller owns no views. Roll back all of
// them on any launch failure, including the failed and not-yet-used views.
fn init_packed<C, T>(
    ctx: &mut C,
    views: Vec<T>,
    mut launch: impl FnMut(&mut C, usize, &T) -> HipResult<()>,
    drain: impl FnOnce(&mut C) -> HipResult<()>,
    mut free: impl FnMut(&mut C, T),
) -> HipResult<Vec<T>> {
    let result = views
        .iter()
        .enumerate()
        .try_for_each(|(i, v)| launch(ctx, i, v));
    // Even a later allocation failure may retire this owner. Never publish
    // or release it until every previously queued conversion has finished.
    drain(ctx)?;
    if let Err(error) = result {
        for view in views {
            free(ctx, view);
        }
        return Err(error);
    }
    Ok(views)
}

/// Checked weight-slab charge, including page spacing and device granules.
pub fn q8g_packed_charge(sizes: &[usize]) -> Option<usize> {
    let total = sizes.iter().try_fold(0usize, |acc, &size| {
        let pages = size.div_ceil(hip_bridge::SLAB_ALIGN);
        acc.checked_add(pages.checked_mul(hip_bridge::SLAB_ALIGN)?)
    })?;
    total.checked_add(hip_bridge::ALLOC_GRANULE - 1)?;
    Some(hip_bridge::device_alloc_charge(total))
}

#[cfg(test)]
mod packed_tests {
    use super::*;

    #[test]
    fn q8g_rollback_frees_every_view_once_on_each_failure() {
        let mut released = Vec::new();
        for fail in 0..=72 {
            let result = init_packed(
                &mut released,
                (0..72).collect::<Vec<_>>(),
                |_, i, _| {
                    if i == fail {
                        Err(invalid("injected launch failure"))
                    } else {
                        Ok(())
                    }
                },
                |_| Ok(()),
                |freed, v| freed.push(v),
            );
            if fail < 72 {
                assert!(result.is_err());
                assert_eq!(released, (0..72).collect::<Vec<_>>());
            } else {
                assert_eq!(result.unwrap().len(), 72);
                assert!(released.is_empty());
            }
            released.clear();
        }
    }

    #[test]
    fn q8g_drain_failure_never_releases_in_flight_views() {
        let mut freed = Vec::new();
        let result = init_packed(
            &mut freed,
            vec![0, 1, 2],
            |_, i, _| {
                if i == 1 {
                    Err(invalid("launch"))
                } else {
                    Ok(())
                }
            },
            |_| Err(invalid("stream drain")),
            |freed, view| freed.push(view),
        );
        assert!(result.is_err());
        assert!(freed.is_empty());
    }

    #[test]
    fn q8g_packed_charge_matches_bridge_and_checks_alignment_overflow() {
        let layer = [
            2228224, 2228224, 2228224, 2228224, 1114112, 1114112, 1114112, 557056, 2176,
        ];
        for count in 1..=8 {
            let sizes = layer.repeat(count);
            assert_eq!(
                q8g_packed_charge(&sizes),
                Some(hip_bridge::device_alloc_charge(
                    hip_bridge::packed_layout(&sizes).total
                ))
            );
        }
        assert_eq!(q8g_packed_charge(&[usize::MAX]), None);
        assert_eq!(q8g_packed_charge(&[usize::MAX / 2, usize::MAX / 2]), None);
    }
}

/// Records per row of the plain rows GEMV kernels (`K = 256 G`): the HC up (`K = 256`), the shared
/// expert's down (`K = 512`) and its gate / up, the router and the selector (`K = 2048`).
fn plain_records(k: usize) -> Option<usize> {
    match k {
        256 => Some(1),
        512 => Some(2),
        2048 => Some(8),
        _ => None,
    }
}

/// Output rows per wave of the plain rows GEMV for `rows` activation rows at `k` (what the
/// microbench measured fastest: the K = 512 shared down always two weight rows per wave, the HC up
/// (K = 256) two up to three activation rows and one past them, K = 2048 one, whose two-row tile
/// spills registers at the narrow row counts). Every tile gives the same bits.
fn plain_tile(k: usize, rows: usize) -> usize {
    match k {
        512 => 2,
        Q8G_MULTI_K => 1,
        _ => {
            if rows <= 3 {
                2
            } else {
                1
            }
        }
    }
}

/// Output rows per workgroup of the K-split HC down.
const Q8G_K4_TILE: usize = 1;

/// Weight rows per wave and waves per workgroup of the plain rows GEMV for `rows` activation rows at
/// `k`. On exact gfx1201 the HC up (K = 256) at 2..=8 rows runs one single-wave workgroup per weight
/// row (what `q8g_tile_oracle` measured fastest: 0.1-0.6 us under the 64-thread two-row and
/// one-row workgroups at 3..=8 rows); every other launch the (`plain_tile`, two waves) grid. Every
/// geometry gives the same bits.
fn rows_geometry(k: usize, rows: usize, gfx1201: bool) -> (usize, usize) {
    if gfx1201 && k == 256 && (2..=Q8G_MAX_ROWS).contains(&rows) {
        (1, 1)
    } else {
        (plain_tile(k, rows), 2)
    }
}

/// Weight rows per wave of the four-part K = 2048 launch: two at 5, 6 and 8 rows on exact gfx1201
/// (the two-row tile's register use stops costing there; 0.4-1.2 us under the one-row tile), the
/// microbench's [`plain_tile`] elsewhere.
fn multi_tile(k: usize, rows: usize, gfx1201: bool) -> usize {
    if gfx1201 && matches!(rows, 5 | 6 | 8) {
        2
    } else {
        plain_tile(k, rows)
    }
}

/// Weight rows per workgroup and x-row pinning of the K-split HC down: two rows with pinned x chunks
/// at 5 and 8 rows on exact gfx1201 (0.4 and 0.6 us under the one-row tile), the one-row tile
/// elsewhere.
fn hc_down_geometry(rows: usize, gfx1201: bool) -> (usize, bool) {
    if gfx1201 && matches!(rows, 5 | 8) {
        (2, true)
    } else {
        (Q8G_K4_TILE, false)
    }
}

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

    /// Whether [`Gpu::gemv_q8g_multi`] serves an `[m, 2048]` weight over `rows` activation rows.
    pub fn gemv_q8g_multi_admits(m: usize, k: usize, rows: usize) -> bool {
        k == Q8G_MULTI_K && Self::gemv_q8g_rows_admits(m, k, rows)
    }

    /// Whether [`Gpu::gemv_q8g_sadd`] serves an `[m, k]` shared down (one activation row).
    pub fn gemv_q8g_sadd_admits(m: usize, k: usize) -> bool {
        k == Q8G_SADD_K && m > 0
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
        let out = self.alloc_tensor(&[bytes], DType::Q8G256)?;
        if let Err(error) = self.launch_q8g_into(weight, m, k, &out) {
            let _ = self.free_tensor(out);
            return Err(error);
        }
        Ok(out)
    }

    /// Quantize immutable decode copies directly into individually owned views.
    /// The packed owner remains live until the last view is freed.
    pub fn quantize_bf16_q8g256_packed(
        &mut self,
        weights: &[(&GpuTensor, usize, usize)],
    ) -> HipResult<Vec<GpuTensor>> {
        if weights.is_empty() {
            return Ok(Vec::new());
        }
        let sizes: Vec<_> = weights
            .iter()
            .map(|&(w, m, k)| {
                let size = q8g256_bytes(m, k).ok_or_else(|| invalid("bad Q8G256 dimensions"))?;
                let elems = m
                    .checked_mul(k)
                    .ok_or_else(|| invalid("overflowing Q8G256 input"))?;
                if w.dtype != DType::BF16 || w.numel() < elems || i32::try_from(elems / 32).is_err()
                {
                    return Err(invalid("Q8G256 source must be BF16 [m, k]"));
                }
                Ok(size)
            })
            .collect::<HipResult<_>>()?;
        q8g_packed_charge(&sizes).ok_or_else(|| invalid("overflowing Q8G256 slab"))?;
        self.bind_thread()?;
        self.ensure_kernel(
            Q8G_MODULE,
            kernels::QWEN4_GEMV_Q8G_SRC,
            "quantize_bf16_q8g256",
        )?;
        let outputs = self
            .hip
            .alloc_packed_required(&sizes)?
            .into_iter()
            .zip(sizes)
            .map(|(buf, n)| GpuTensor {
                buf,
                shape: vec![n],
                dtype: DType::Q8G256,
            })
            .collect();
        init_packed(
            self,
            outputs,
            |gpu, i, out| {
                let (w, m, k) = weights[i];
                gpu.launch_q8g_into(w, m, k, out)
            },
            |gpu| {
                let result = match gpu.active_stream.as_ref() {
                    Some(s) => gpu.hip.stream_synchronize(s),
                    None => gpu.hip.stream_synchronize_default(),
                };
                if let Err(e) = &result {
                    gpu.quarantine_retained_replay_owners(format!("Q8G slab drain failed: {e}"));
                }
                result
            },
            |gpu, tensor| {
                let _ = gpu.hip.free(tensor.buf);
            },
        )
    }

    fn launch_q8g_into(
        &mut self,
        weight: &GpuTensor,
        m: usize,
        k: usize,
        out: &GpuTensor,
    ) -> HipResult<()> {
        let blocks = (m * k / 32) as i32;
        let blocks_per_row = (k / 32) as i32;
        let w_ptr = weight.buf.as_ptr();
        let o_ptr = out.buf.as_ptr();
        let mut params: Vec<*mut c_void> = vec![
            &w_ptr as *const _ as *mut c_void,
            &o_ptr as *const _ as *mut c_void,
            &blocks as *const _ as *mut c_void,
            &blocks_per_row as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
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
        )
    }

    fn q8g_check(
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        if !(1..=Q8G_MAX_ROWS).contains(&rows) {
            return Err(invalid("Q8G256 GEMV serves 1..=8 activation rows"));
        }
        Self::q8g_check_layout(weight, x, y, m, k, rows)
    }

    fn q8g_check_layout(
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        let bytes = q8g256_bytes(m, k).ok_or_else(|| invalid("Q8G256 GEMV needs K % 256 == 0"))?;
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
        let gfx1201 = self.arch_caps.is_gfx1201();
        if rows > Q8G_MAX_ROWS {
            if rows > crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS {
                return Err(invalid("Q8G256 GEMV serves at most 64 activation rows"));
            }
            for (first, n) in crate::prefill_invariant::few_row_groups(rows) {
                let xg = x.sub_offset(first * k, n * k);
                let yg = y.sub_offset(first * m, n * m);
                let (no, wpb) = rows_geometry(k, n, gfx1201);
                self.gemv_q8g_rows_launch(weight, &xg, &yg, m, k, n, no, wpb)?;
            }
            return Ok(());
        }
        let (no, wpb) = rows_geometry(k, rows, gfx1201);
        self.gemv_q8g_rows_launch(weight, x, y, m, k, rows, no, wpb)
    }

    /// [`Gpu::gemv_q8g_rows`] with an explicit output tile `no` (weight rows per wave, 1 or 2) at two
    /// waves per workgroup: the microbench's sweep. Every tile gives the same bits.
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
        self.gemv_q8g_rows_launch(weight, x, y, m, k, rows, no, 2)
    }

    /// One plain rows launch: `no` weight rows per wave, `wpb` waves per workgroup (2, or 1 for the
    /// K = 256 one-row tile).
    #[allow(clippy::too_many_arguments)]
    fn gemv_q8g_rows_launch(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
        no: usize,
        wpb: usize,
    ) -> HipResult<()> {
        Self::q8g_check(weight, x, y, m, k, rows)?;
        let g = plain_records(k)
            .ok_or_else(|| invalid("Q8G256 rows GEMV needs K in {256, 512, 2048}"))?;
        if !matches!((g, no, wpb), (1 | 2 | 8, 1 | 2, 2) | (1, 1, 1)) {
            return Err(invalid("Q8G256 rows GEMV: no such output tile"));
        }
        let func = if wpb == 1 {
            if !(2..=Q8G_MAX_ROWS).contains(&rows) {
                return Err(invalid("Q8G256 one-wave rows GEMV serves 2..=8 rows"));
            }
            format!("gemv_q8g_rows_g{g}_o{no}_w1_r{rows}")
        } else {
            format!("gemv_q8g_rows_g{g}_o{no}_r{rows}")
        };
        self.q8g_plain_grid(
            weight,
            x,
            y,
            m,
            &func,
            [m.div_ceil(wpb * no) as u32, 1, 1],
            wpb,
        )
    }

    /// MTP prompt fill only. Return false for tails, other projections and
    /// other devices so the caller keeps the existing few-row path.
    pub fn try_q8g_mtp_prompt_fc(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
    ) -> HipResult<bool> {
        if !self.arch_caps.is_gfx1151() || !matches!((m, k, rows), (2048, 2048, 64 | 256)) {
            return Ok(false);
        }
        Self::q8g_check_layout(weight, x, y, m, k, rows)?;
        self.q8g_plain_grid(
            weight,
            x,
            y,
            m,
            "gemv_q8g_rows_g8_o2_r4_mtp",
            [128 * (rows as u32 / 4), 4, 1],
            2,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn q8g_plain_grid(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        func: &str,
        grid: [u32; 3],
        wpb: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(Q8G_MODULE, kernels::QWEN4_GEMV_Q8G_SRC, func)?;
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
        self.launch_maybe_blob(func, grid, [32 * wpb as u32, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(w_ptr);
            b.push_ptr(x_ptr);
            b.push_ptr(y_ptr);
            b.push_i32(m_val);
            b
        })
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
        let gfx1201 = self.arch_caps.is_gfx1201();
        if rows > Q8G_MAX_ROWS {
            if rows > crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS {
                return Err(invalid("Q8G256 GEMV serves at most 64 activation rows"));
            }
            for (first, n) in crate::prefill_invariant::few_row_groups(rows) {
                let xg = x.sub_offset(first * k, n * k);
                let yg = y.sub_offset(first * m, n * m);
                let (no, pin) = hc_down_geometry(n, gfx1201);
                self.gemv_q8g_hc_down_rows_launch(
                    weight,
                    &xg,
                    &yg,
                    m,
                    k,
                    hc_act_scale,
                    n,
                    no,
                    pin,
                )?;
            }
            return Ok(());
        }
        let (no, pin) = hc_down_geometry(rows, gfx1201);
        self.gemv_q8g_hc_down_rows_launch(weight, x, y, m, k, hc_act_scale, rows, no, pin)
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
        if no != Q8G_K4_TILE {
            return Err(invalid(
                "Q8G256 HC down needs K == 8192 and an output tile of 1",
            ));
        }
        self.gemv_q8g_hc_down_rows_launch(weight, x, y, m, k, hc_act_scale, rows, no, false)
    }

    /// One HC down launch: `no` weight rows per workgroup, `pin` the x-row chunked variant (the
    /// two-row tile at 5 and 8 rows only).
    #[allow(clippy::too_many_arguments)]
    fn gemv_q8g_hc_down_rows_launch(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        hc_act_scale: Option<f32>,
        rows: usize,
        no: usize,
        pin: bool,
    ) -> HipResult<()> {
        Self::q8g_check(weight, x, y, m, k, rows)?;
        if k != Q8G_K4_K || !(!pin && no == Q8G_K4_TILE || pin && no == 2 && matches!(rows, 5 | 8))
        {
            return Err(invalid("Q8G256 HC down: no such output tile"));
        }
        self.bind_thread()?;
        let func = format!(
            "gemv_q8g_k4_rows_o{no}{}_r{rows}",
            if pin { "_pin" } else { "" }
        );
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
    /// Up to four Q8G256 `[m_s, 2048]` weights (`parts`: `(weight, y, m_s)`, the router, selector,
    /// shared gate and shared up) over the same `rows` (1..=64) F32 activation rows in one launch:
    /// every output row bitwise [`Gpu::gemv_q8g_rows`] on that weight and row. `y_s` is
    /// `[rows, m_s]`. One launch up to eight rows, groups of eight past them.
    pub fn gemv_q8g_multi(
        &mut self,
        parts: &[(&GpuTensor, &GpuTensor, usize)],
        x: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        let gfx1201 = self.arch_caps.is_gfx1201();
        if rows > Q8G_MAX_ROWS {
            if rows > crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS {
                return Err(invalid("Q8G256 GEMV serves at most 64 activation rows"));
            }
            for (first, n) in crate::prefill_invariant::few_row_groups(rows) {
                let xg = x.sub_offset(first * k, n * k);
                let ys: Vec<GpuTensor> = parts
                    .iter()
                    .map(|(_, y, m)| y.sub_offset(first * m, n * m))
                    .collect();
                let group: Vec<(&GpuTensor, &GpuTensor, usize)> = parts
                    .iter()
                    .zip(&ys)
                    .map(|((w, _, m), y)| (*w, y, *m))
                    .collect();
                self.gemv_q8g_multi_tile(&group, &xg, k, n, multi_tile(k, n, gfx1201))?;
            }
            return Ok(());
        }
        self.gemv_q8g_multi_tile(parts, x, k, rows, multi_tile(k, rows, gfx1201))
    }

    /// [`Gpu::gemv_q8g_multi`] with an explicit output tile `no` (weight rows per wave, 1 or 2):
    /// the microbench's sweep. Every tile gives the same bits.
    pub fn gemv_q8g_multi_tile(
        &mut self,
        parts: &[(&GpuTensor, &GpuTensor, usize)],
        x: &GpuTensor,
        k: usize,
        rows: usize,
        no: usize,
    ) -> HipResult<()> {
        if parts.is_empty() || parts.len() > 4 || k != Q8G_MULTI_K || !matches!(no, 1 | 2) {
            return Err(invalid(
                "Q8G256 multi GEMV needs one to four K == 2048 weights and an output tile of 1 or 2",
            ));
        }
        for (weight, y, m) in parts {
            Self::q8g_check(weight, x, y, *m, k, rows)?;
        }
        self.bind_thread()?;
        let func = format!("gemv_q8g_multi_g8_o{no}_r{rows}");
        self.ensure_kernel(Q8G_MODULE, kernels::QWEN4_GEMV_Q8G_SRC, &func)?;
        let part = |i: usize| {
            parts.get(i).map_or(
                (std::ptr::null_mut(), std::ptr::null_mut(), 0i32),
                |(w, y, m)| (w.buf.as_ptr(), y.buf.as_ptr(), *m as i32),
            )
        };
        let [(w0, y0, m0), (w1, y1, m1), (w2, y2, m2), (w3, y3, m3)] =
            [part(0), part(1), part(2), part(3)];
        let x_ptr = x.buf.as_ptr();
        let tiles: usize = parts.iter().map(|(_, _, m)| m.div_ceil(no)).sum();
        let mut params: Vec<*mut c_void> = vec![
            &w0 as *const _ as *mut c_void,
            &w1 as *const _ as *mut c_void,
            &w2 as *const _ as *mut c_void,
            &w3 as *const _ as *mut c_void,
            &y0 as *const _ as *mut c_void,
            &y1 as *const _ as *mut c_void,
            &y2 as *const _ as *mut c_void,
            &y3 as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &m0 as *const _ as *mut c_void,
            &m1 as *const _ as *mut c_void,
            &m2 as *const _ as *mut c_void,
            &m3 as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            &func,
            [tiles.div_ceil(2) as u32, 1, 1],
            [64, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w0);
                b.push_ptr(w1);
                b.push_ptr(w2);
                b.push_ptr(w3);
                b.push_ptr(y0);
                b.push_ptr(y1);
                b.push_ptr(y2);
                b.push_ptr(y3);
                b.push_ptr(x_ptr);
                b.push_i32(m0);
                b.push_i32(m1);
                b.push_i32(m2);
                b.push_i32(m3);
                b
            },
        )
    }

    /// The one-row shared down: [`Gpu::gemv_q8g_rows`] of a Q8G256 `[m, 512]` weight on `x` folded
    /// into `residual` as `bf16_scaled_add_f32` (with `scalar[0]`) does, one launch, bitwise the
    /// two launches (the GEMV output is not stored).
    pub fn gemv_q8g_sadd(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        residual: &GpuTensor,
        scalar: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        if k != Q8G_SADD_K {
            return Err(invalid("Q8G256 shared down needs K == 512"));
        }
        Self::q8g_check(weight, x, residual, m, k, 1)?;
        if scalar.dtype != DType::F32 || scalar.buf.size() < 4 {
            return Err(invalid("Q8G256 shared down needs an F32 scalar"));
        }
        self.bind_thread()?;
        let no = Q8G_SADD_TILE;
        let func = format!("gemv_q8g_sadd_g2_o{no}");
        self.ensure_kernel(Q8G_MODULE, kernels::QWEN4_GEMV_Q8G_SRC, &func)?;
        let w_ptr = weight.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let r_ptr = residual.buf.as_ptr();
        let s_ptr = scalar.buf.as_ptr();
        let m_val = m as i32;
        let mut params: Vec<*mut c_void> = vec![
            &w_ptr as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &r_ptr as *const _ as *mut c_void,
            &s_ptr as *const _ as *mut c_void,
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
                b.push_ptr(r_ptr);
                b.push_ptr(s_ptr);
                b.push_i32(m_val);
                b
            },
        )
    }
}
