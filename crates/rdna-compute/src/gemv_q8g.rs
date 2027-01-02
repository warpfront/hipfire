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
/// expert's down (`K = 512`) and its gate / up, the router, the selector and the trunk input
/// projections (`K = 2048`), the trunk output projections (`K = 4096`).
fn plain_records(k: usize) -> Option<usize> {
    match k {
        256 => Some(1),
        512 => Some(2),
        2048 => Some(8),
        4096 => Some(16),
        _ => None,
    }
}

/// Output rows per wave of the plain rows GEMV for `rows` activation rows of an `[m, k]` weight
/// (what the microbench measured fastest: the K = 512 shared down always two weight rows per wave,
/// the HC up (K = 256) two up to three activation rows and one past them, the K = 2048 router /
/// selector / shared gate and up one, whose two-row tile spills registers at the narrow row
/// counts). The trunk projections ([`trunk_tile`]) follow their own cold-cache sweep. Every tile
/// gives the same bits.
fn plain_tile(m: usize, k: usize, rows: usize) -> usize {
    match k {
        512 => 2,
        Q8G_TRUNK_K_OUT => trunk_tile(m, k, rows),
        Q8G_MULTI_K if m >= Q8G_TRUNK_MIN_M => trunk_tile(m, k, rows),
        Q8G_MULTI_K => Q8G_MULTI_TILE,
        _ => {
            if rows <= 3 {
                2
            } else {
                1
            }
        }
    }
}

/// Output tile of the short K = 2048 weights (router, selector, shared gate / up) and of their
/// four-part launch outside [`multi_tile`]'s gfx1201 rows: one weight row per wave.
const Q8G_MULTI_TILE: usize = 1;

/// K of the trunk output projections (GDN and QSA output, `[2048, 4096]`).
const Q8G_TRUNK_K_OUT: usize = 4096;

/// Smallest weight height of the K = 2048 trunk input projections (QSA q and GDN qkv
/// `[8192, 2048]`, GDN z `[4096, 2048]`); the router, selector and shared gate / up are shorter.
// selector-receipt: receipts/selectors/q8g_trunk_tile.json
const Q8G_TRUNK_MIN_M: usize = 2048;

/// Output tile of a trunk projection: the cold-cache gfx1201 sweep (rotating >= 320 MiB of copies,
/// receipts/selectors/q8g_trunk_tile.json). Four or more rows always two weight rows per wave; at
/// K = 4096 one row per wave for a single activation row, two past it (the chunked x path); at
/// K = 2048 one row per wave for two and three rows, and for a single row one per wave on the
/// tall `[8192, 2048]` and two on `[4096, 2048]` (its one-row tile runs at a third of the rate).
fn trunk_tile(m: usize, k: usize, rows: usize) -> usize {
    match (k, rows) {
        (Q8G_TRUNK_K_OUT, 1) => 1,
        (Q8G_TRUNK_K_OUT, _) => 2,
        (_, 4..) => 2,
        (_, 1) if m <= 4096 => 2,
        _ => 1,
    }
}

/// Smallest weight height whose Q8G256 prefill GEMM unrolls a record's four block pairs
/// (`gemm_q8g256_wmma_u4_gfx12`); shorter weights run the one-pair body at full occupancy. Both
/// give the same bits.
// selector-receipt: receipts/selectors/q8g_wmma_unroll.json
const Q8G_WMMA_U4_MIN_M: usize = 8192;

/// Output rows per workgroup of the K-split HC down.
const Q8G_K4_TILE: usize = 1;

/// Weight rows per wave and waves per workgroup of the plain rows GEMV for `rows` activation rows of
/// an `[m, k]` weight. On exact gfx1201 the HC up (K = 256) at 2..=8 rows runs one single-wave workgroup per weight
/// row (what `q8g_tile_oracle` measured fastest: 0.1-0.6 us under the 64-thread two-row and
/// one-row workgroups at 3..=8 rows); every other launch the (`plain_tile`, two waves) grid. Every
/// geometry gives the same bits.
fn rows_geometry(m: usize, k: usize, rows: usize, gfx1201: bool) -> (usize, usize) {
    if gfx1201 && k == 256 && (2..=Q8G_MAX_ROWS).contains(&rows) {
        (1, 1)
    } else {
        (plain_tile(m, k, rows), 2)
    }
}

/// Weight rows per wave of the four-part K = 2048 launch: two at 5, 6 and 8 rows on exact gfx1201
/// (the two-row tile's register use stops costing there; 0.4-1.2 us under the one-row tile),
/// [`Q8G_MULTI_TILE`] elsewhere.
fn multi_tile(rows: usize, gfx1201: bool) -> usize {
    if gfx1201 && matches!(rows, 5 | 6 | 8) {
        2
    } else {
        Q8G_MULTI_TILE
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

    /// Regroup a row-major Q8_0 `[m, k]` weight into a new Q8G256 tensor: the same f16 scales and
    /// int8 codes, so a GEMV over the copy reads exactly the source's values. `k % 256 == 0`.
    pub fn repack_q8_0_q8g256(
        &mut self,
        weight: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<GpuTensor> {
        let bytes =
            q8g256_bytes(m, k).ok_or_else(|| invalid("repack_q8_0_q8g256 needs K % 256 == 0"))?;
        if weight.dtype != DType::Q8_0 || weight.buf.size() < m * (k / 32) * 34 {
            return Err(invalid("repack_q8_0_q8g256 needs a Q8_0 [m, k]"));
        }
        self.bind_thread()?;
        self.ensure_kernel(
            Q8G_MODULE,
            kernels::QWEN4_GEMV_Q8G_SRC,
            "repack_q8_0_q8g256",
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
            "repack_q8_0_q8g256",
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

    /// `Y[n, m] = X[n, k] @ W[m, k]^T` of a Q8G256 weight over `n` activation rows on the gfx12
    /// WMMA route: `gemm_q8g256_wmma_gfx12`, bitwise [`Gpu::gemm_q8_0_wmma`] on the Q8_0 weight
    /// `W` regroups (F16 activations, F16 dequant, the same WMMA order). The prefill GEMM of a
    /// trunk weight regrouped in place. Exact gfx12, `k % 256 == 0`; an F16 `x` is consumed as is.
    pub fn gemm_q8g256_wmma(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        let func = if m >= Q8G_WMMA_U4_MIN_M {
            "gemm_q8g256_wmma_u4_gfx12"
        } else {
            "gemm_q8g256_wmma_gfx12"
        };
        if !self.arch_caps.is_rdna4() {
            return Err(invalid("gemm_q8g256_wmma: gfx12 (RDNA4) only"));
        }
        let bytes =
            q8g256_bytes(m, k).ok_or_else(|| invalid("gemm_q8g256_wmma needs K % 256 == 0"))?;
        if n == 0
            || weight.dtype != DType::Q8G256
            || weight.buf.size() < bytes
            || !matches!(x.dtype, DType::F32 | DType::F16)
            || y.dtype != DType::F32
            || y.buf.size() < n * m * 4
        {
            return Err(invalid(
                "gemm_q8g256_wmma needs a full Q8G256 weight, F32 / F16 [n, k] x and F32 [n, m] y",
            ));
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_q8g256_wmma_gfx12",
            kernels::GEMM_Q8G256_WMMA_GFX12_SRC,
            func,
        )?;
        let x_ptr = if x.dtype == DType::F16 {
            x.buf.as_ptr()
        } else {
            self.convert_fp16_x_uncached(x, n * k)?
        };
        let w_ptr = weight.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let (m_val, k_val, n_val) = (m as i32, k as i32, n as i32);
        let mut params: Vec<*mut c_void> = vec![
            &w_ptr as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &y_ptr as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            func,
            [m.div_ceil(16) as u32, n.div_ceil(16) as u32, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w_ptr);
                b.push_ptr(x_ptr);
                b.push_ptr(y_ptr);
                b.push_i32(m_val);
                b.push_i32(k_val);
                b.push_i32(n_val);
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
    /// rows, `k` in {256, 512, 2048, 4096}: one launch up to eight rows, groups of eight past them.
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
                let (no, wpb) = rows_geometry(m, k, n, gfx1201);
                self.gemv_q8g_rows_launch(weight, &xg, &yg, m, k, n, no, wpb)?;
            }
            return Ok(());
        }
        let (no, wpb) = rows_geometry(m, k, rows, gfx1201);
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
            .ok_or_else(|| invalid("Q8G256 rows GEMV needs K in {256, 512, 2048, 4096}"))?;
        if !matches!((g, no, wpb), (1 | 2 | 8 | 16, 1 | 2, 2) | (1, 1, 1)) {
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
                self.gemv_q8g_multi_tile(&group, &xg, k, n, multi_tile(n, gfx1201))?;
            }
            return Ok(());
        }
        self.gemv_q8g_multi_tile(parts, x, k, rows, multi_tile(rows, gfx1201))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialized GPU handle (see `dispatch.rs`); `None` without a GPU.
    fn try_gpu() -> Option<(Gpu, std::sync::MutexGuard<'static, ()>)> {
        let guard = crate::gpu_test::lock();
        Gpu::init().ok().map(|gpu| (gpu, guard))
    }

    /// Deterministic Q8_0 bytes of an `[m, k]` weight: per 32 elements an f16 scale and 32 int8
    /// codes in [-127, 127] (what `quantize_bf16_q8_0` writes).
    fn q8_0_bytes(m: usize, k: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut out = Vec::with_capacity(m * k / 32 * 34);
        for _ in 0..m * k / 32 {
            let scale = half::f16::from_f32(0.001 + (next() % 1000) as f32 * 2e-5);
            out.extend_from_slice(&scale.to_le_bytes());
            for _ in 0..32 {
                out.push(((next() % 255) as i32 - 127) as i8 as u8);
            }
        }
        out
    }

    /// Host reference of the Q8_0 -> Q8G256 regroup: per 256 elements the offset-binary codes
    /// (q + 128) then the eight f16 scales.
    fn repack_reference(q8_0: &[u8], m: usize, k: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(q8g256_bytes(m, k).unwrap());
        for row in 0..m {
            for g in 0..k / 256 {
                let block = |b: usize| &q8_0[((row * k / 32) + g * 8 + b) * 34..][..34];
                for b in 0..8 {
                    out.extend(block(b)[2..].iter().map(|&q| (q as i8 as i32 + 128) as u8));
                }
                for b in 0..8 {
                    out.extend_from_slice(&block(b)[..2]);
                }
            }
        }
        out
    }

    /// The trunk projections' output tile per (shape, activation rows), what the cold-cache sweep
    /// on gfx1201 measured fastest (receipts/selectors/q8g_trunk_tile.json).
    #[test]
    fn trunk_tiles_follow_the_cold_cache_sweep() {
        for rows in 1..=8 {
            let k2048_8192 = if rows >= 4 { 2 } else { 1 };
            let k2048_4096 = if rows == 1 || rows >= 4 { 2 } else { 1 };
            let k4096_2048 = if rows == 1 { 1 } else { 2 };
            assert_eq!(
                plain_tile(8192, 2048, rows),
                k2048_8192,
                "[8192, 2048] rows={rows}"
            );
            assert_eq!(
                plain_tile(4096, 2048, rows),
                k2048_4096,
                "[4096, 2048] rows={rows}"
            );
            assert_eq!(
                plain_tile(2048, 4096, rows),
                k4096_2048,
                "[2048, 4096] rows={rows}"
            );
        }
        // The non-trunk shapes keep their tiles.
        assert_eq!(plain_tile(512, 2048, 1), 1);
        assert_eq!(plain_tile(2048, 512, 1), 2);
        assert_eq!(plain_tile(8192, 256, 1), 2);
        assert_eq!(plain_tile(8192, 256, 4), 1);
    }

    /// The prefill GEMM of a Q8G256 trunk weight (rows past the few-row window) is bitwise the
    /// `gemm_q8_0_wmma` it replaces on the Q8_0 source: the same codes, scales, F16 dequant and
    /// WMMA order, so prefill numerics do not move when the weight is regrouped in place.
    #[test]
    fn prefill_gemm_on_a_repacked_weight_is_bitwise_the_q8_0_wmma_gemm() {
        let Some((mut gpu, _guard)) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        if !gpu.arch_caps.is_rdna4() {
            eprintln!("skip: the Q8G256 prefill GEMM is gfx12 only");
            return;
        }
        for (m, k) in [
            (8192usize, 2048usize),
            (4096, 2048),
            (2048, 4096),
            (32, 2048),
        ] {
            let host = q8_0_bytes(m, k, 11 + m as u32);
            let mut q8 = gpu.upload_raw(&host, &[host.len()]).expect("upload");
            q8.dtype = DType::Q8_0;
            let w = gpu.repack_q8_0_q8g256(&q8, m, k).expect("repack");
            for n in [9usize, 17, 64, 100, 513] {
                let xs: Vec<f32> = (0..n * k)
                    .map(|i| ((i * 29 % 97) as f32 - 48.0) / 31.0)
                    .collect();
                let x = gpu.upload_f32(&xs, &[n, k]).expect("x");
                let (ya, yb) = (
                    gpu.zeros(&[n, m], DType::F32).expect("ya"),
                    gpu.zeros(&[n, m], DType::F32).expect("yb"),
                );
                gpu.gemm_q8_0_wmma(&q8, &x, &ya, m, k, n)
                    .expect("q8_0 wmma");
                gpu.gemm_q8g256_wmma(&w, &x, &yb, m, k, n)
                    .expect("q8g256 wmma");
                let (a, b) = (
                    gpu.download_f32(&ya).unwrap(),
                    gpu.download_f32(&yb).unwrap(),
                );
                let differs = a
                    .iter()
                    .zip(&b)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                assert_eq!(differs, 0, "[{m}, {k}] n={n}: {differs} outputs differ");
                for t in [x, ya, yb] {
                    gpu.free_tensor(t).ok();
                }
            }
            for t in [w, q8] {
                gpu.free_tensor(t).ok();
            }
        }
    }

    #[test]
    fn rows_gemv_admits_the_k4096_trunk_output_projection() {
        assert!(Gpu::gemv_q8g_rows_admits(2048, 4096, 1));
        assert!(Gpu::gemv_q8g_rows_admits(2048, 4096, 8));
    }

    #[test]
    fn repack_q8_0_q8g256_is_a_lossless_regroup() {
        let Some((mut gpu, _guard)) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        for (m, k) in [(3usize, 256usize), (5, 2048), (2, 4096)] {
            let host = q8_0_bytes(m, k, (m * k) as u32);
            let mut src = gpu.upload_raw(&host, &[host.len()]).expect("upload");
            src.dtype = DType::Q8_0;
            let out = gpu.repack_q8_0_q8g256(&src, m, k).expect("repack");
            assert_eq!(out.dtype, DType::Q8G256);
            let mut back = vec![0u8; q8g256_bytes(m, k).unwrap()];
            gpu.memcpy_dtoh_auto(&mut back, &out.buf).expect("dtoh");
            assert_eq!(back, repack_reference(&host, m, k), "[{m}, {k}]");
            gpu.free_tensor(out).ok();
            gpu.free_tensor(src).ok();
        }
    }

    /// The trunk projections a Q8G256 decode copy replaces: the GEMV agrees with the `gemv_q8_0`
    /// it replaces (same values, different summation order), and row `r` of a multi-row launch is
    /// bitwise the one-row launch (a verify row equals the decode row).
    #[test]
    fn rows_gemv_on_repacked_trunk_shapes_matches_q8_0_and_is_row_exact() {
        let Some((mut gpu, _guard)) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        for (m, k) in [(8192usize, 2048usize), (4096, 2048), (2048, 4096)] {
            let host = q8_0_bytes(m, k, 7 + m as u32);
            let mut q8 = gpu.upload_raw(&host, &[host.len()]).expect("upload");
            q8.dtype = DType::Q8_0;
            let w = gpu.repack_q8_0_q8g256(&q8, m, k).expect("repack");
            let max_rows = Q8G_MAX_ROWS;
            let xs: Vec<f32> = (0..max_rows * k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
                .collect();
            let x = gpu.upload_f32(&xs, &[max_rows, k]).expect("x");
            // The decode rows: one-row launches, checked against the Q8_0 GEMV they replace.
            let mut one = Vec::with_capacity(max_rows);
            for r in 0..max_rows {
                let xr = x.sub_offset(r * k, k);
                let y1 = gpu.zeros(&[m], DType::F32).expect("y1");
                gpu.gemv_q8g_rows(&w, &xr, &y1, m, k, 1)
                    .expect("one-row launch");
                let yq = gpu.zeros(&[m], DType::F32).expect("yq");
                gpu.gemv_q8_0(&q8, &xr, &yq, m, k).expect("q8_0");
                let (row1, reference) = (
                    gpu.download_f32(&y1).unwrap(),
                    gpu.download_f32(&yq).unwrap(),
                );
                let scale = reference.iter().fold(0f32, |a, v| a.max(v.abs()));
                for row in 0..m {
                    assert!(
                        (row1[row] - reference[row]).abs() <= 1e-5 * scale,
                        "[{m}, {k}] row {row}: q8g {} vs q8_0 {}",
                        row1[row],
                        reference[row]
                    );
                }
                one.push(row1);
                for t in [y1, yq] {
                    gpu.free_tensor(t).ok();
                }
            }
            // The verify rows: every row count and every output tile is bitwise the decode row.
            for rows in 2..=max_rows {
                for no in [1usize, 2] {
                    let y = gpu.zeros(&[rows, m], DType::F32).expect("y");
                    gpu.gemv_q8g_rows_tile(&w, &x, &y, m, k, rows, no)
                        .expect("rows launch");
                    let multi = gpu.download_f32(&y).expect("y");
                    for r in 0..rows {
                        let differs = (0..m)
                            .filter(|&row| multi[r * m + row].to_bits() != one[r][row].to_bits())
                            .count();
                        assert_eq!(
                            differs, 0,
                            "[{m}, {k}] rows={rows} tile o{no}: x row {r} differs from the one-row \
                             launch in {differs} outputs"
                        );
                    }
                    gpu.free_tensor(y).ok();
                }
            }
            for t in [w, q8, x] {
                gpu.free_tensor(t).ok();
            }
        }
    }
}
