// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
// Few-row MQ4-G256 V2 GEMV entry points for exact N-row verify windows.
//
// Dispatch-layer owners of the launches the Inkling-2 verify window runs on
// every row of a draft window, so arch crates do not reach `Gpu::gemv_*`
// directly. Each forwards unchanged.

use hip_bridge::HipResult;
use rdna_compute::{Gpu, GpuTensor};

/// `y[r] = W · x[r]` for `rows` columns (`Gpu::gemv_mq4g256v2_xbatch`).
pub fn xbatch(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
) -> HipResult<()> {
    gpu.gemv_mq4g256v2_xbatch(w, x, y, m, k, rows)
}

/// Up to four projections `(W, y, m)` sharing one activation `x` over `rows`
/// rows in one launch (`Gpu::gemv_mq4g256v2_rows_x4`).
pub fn rows_x4(
    gpu: &mut Gpu,
    parts: [(&GpuTensor, &GpuTensor, usize); 4],
    x: &GpuTensor,
    k: usize,
    rows: usize,
) -> HipResult<()> {
    gpu.gemv_mq4g256v2_rows_x4(parts, x, k, rows)
}

/// The hipcc twin of [`rows_x4`] for the window (`Gpu::gemv_mq4g256v2_rows_x4_window`):
/// same operands, 1..=8 rows per launch on exact gfx1201, any positive width
/// on gfx1151 (the launcher chunks wider windows into blocks of at most 8
/// columns, HIPF-2273 round 2), no PeaceMaker object. Each
/// output element is bitwise the per-row singleton C1 GEMV. Not selected by
/// any default route.
pub fn rows_x4_window_hip(
    gpu: &mut Gpu,
    parts: [(&GpuTensor, &GpuTensor, usize); 4],
    x: &GpuTensor,
    k: usize,
    rows: usize,
) -> HipResult<()> {
    gpu.gemv_mq4g256v2_rows_x4_window(parts, x, k, rows)
}
