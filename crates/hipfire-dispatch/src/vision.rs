// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared GPU vision building blocks for every multimodal model family.
//!
//! Family crates declare their tower layout and call into these helpers for
//! on-device visual row splicing, RAII scratch ownership, F16 ViT linear and
//! attention dispatch, 2D bilinear position-embedding interpolation, and
//! double-buffered weight streaming (`TowerResidency` / `TowerStream`).

use crate::context::DispatchCtx;
use crate::families::attention::{AttentionFamily, FullAttnParams};
use crate::types::{KernelKey, ShapeInfo};
use hip_bridge::{
    DeviceBuffer, Event, HipError, HipResult, HipRuntime, PinnedHostBuffer, Stream,
    HIP_EVENT_DISABLE_TIMING,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

// ─── On-device visual embedding splicing ────────────────────────────────────

/// One contiguous run of chunk-local rows to overwrite with visual embeddings.
///
/// `dst_row..dst_row + rows` inside the chunk's `[batch, dim]` activation
/// buffer are overwritten with `emb_row..emb_row + rows` from the device-resident
/// `[n_visual, dim]` visual embedding buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCopy {
    pub dst_row: usize,
    pub emb_row: usize,
    pub rows: usize,
}

/// Splice visual embeddings into `x_batch` (`[batch, dim]` F32) on-device via
/// stream-ordered DtoD copies.
///
/// Validates all byte offsets and buffer bounds before issuing any copy.
pub fn splice_visual_rows(
    gpu: &mut Gpu,
    x_batch: &GpuTensor,
    visual_embeds: &GpuTensor,
    ranges: &[RowCopy],
    dim: usize,
) -> HipResult<()> {
    if ranges.is_empty() {
        return Ok(());
    }
    if dim == 0 {
        return Err(HipError::new(
            1,
            "vision splice: hidden dim must be positive",
        ));
    }
    let row_bytes = dim
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| HipError::new(1, "vision splice: row_bytes overflow"))?;
    let dst_cap = x_batch.buf.size();
    let src_cap = visual_embeds.buf.size();

    for c in ranges {
        if c.rows == 0 {
            continue;
        }
        let dst_off = c
            .dst_row
            .checked_mul(row_bytes)
            .ok_or_else(|| HipError::new(1, "vision splice: dst offset overflow"))?;
        let src_off = c
            .emb_row
            .checked_mul(row_bytes)
            .ok_or_else(|| HipError::new(1, "vision splice: src offset overflow"))?;
        let copy_bytes = c
            .rows
            .checked_mul(row_bytes)
            .ok_or_else(|| HipError::new(1, "vision splice: copy size overflow"))?;
        let dst_end = dst_off
            .checked_add(copy_bytes)
            .ok_or_else(|| HipError::new(1, "vision splice: dst end overflow"))?;
        let src_end = src_off
            .checked_add(copy_bytes)
            .ok_or_else(|| HipError::new(1, "vision splice: src end overflow"))?;
        if dst_end > dst_cap {
            return Err(HipError::new(
                1,
                &format!(
                    "vision splice: dst range [{dst_off}, {dst_end}) exceeds x_batch ({dst_cap} bytes)"
                ),
            ));
        }
        if src_end > src_cap {
            return Err(HipError::new(
                1,
                &format!(
                    "vision splice: src range [{src_off}, {src_end}) exceeds visual_embeds ({src_cap} bytes)"
                ),
            ));
        }
        gpu.memcpy_dtod_at_auto(
            &x_batch.buf,
            dst_off,
            &visual_embeds.buf,
            src_off,
            copy_bytes,
        )?;
    }
    Ok(())
}

// ─── RAII vision scratch tensor pool ────────────────────────────────────────

/// Backend abstraction for [`VisionScratch`], enabling pure-CPU unit testing of
/// fence/quarantine/rollback invariants without a live GPU.
pub trait ScratchBackend {
    type Tensor;
    type View;
    fn alloc(&mut self, shape: &[usize], dtype: DType) -> HipResult<Self::Tensor>;
    fn view(owner: &Self::Tensor) -> Self::View;
    fn matches(owner: &Self::Tensor, view: &Self::View) -> bool;
    fn upload(&mut self, view: &Self::View, data: &[f32]) -> HipResult<()>;
    fn release(&mut self, owner: Self::Tensor) -> HipResult<()>;
    fn synchronize(&mut self) -> HipResult<()>;
}

impl ScratchBackend for Gpu {
    type Tensor = GpuTensor;
    type View = GpuTensor;

    fn alloc(&mut self, shape: &[usize], dtype: DType) -> HipResult<GpuTensor> {
        self.alloc_tensor(shape, dtype)
    }

    fn view(owner: &GpuTensor) -> GpuTensor {
        GpuTensor {
            buf: owner.buf.byte_view(0, owner.buf.size()),
            shape: owner.shape.clone(),
            dtype: owner.dtype,
        }
    }

    fn matches(owner: &GpuTensor, view: &GpuTensor) -> bool {
        owner.buf.as_ptr() == view.buf.as_ptr()
    }

    fn upload(&mut self, view: &GpuTensor, data: &[f32]) -> HipResult<()> {
        // SAFETY: `data` is an initialized contiguous f32 slice whose byte length
        // equals `size_of_val(data)` and remains live for the synchronous H2D copy.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        self.hip.memcpy_htod(&view.buf, bytes)
    }

    fn release(&mut self, owner: GpuTensor) -> HipResult<()> {
        self.free_tensor(owner)
    }

    fn synchronize(&mut self) -> HipResult<()> {
        self.hip.device_synchronize()
    }
}

/// RAII GPU scratch pool for vision tower passes.
///
/// Tracks every temporary tensor allocated during an image encode. On normal
/// completion, callers release buffers via [`Self::free_tensor`] or transfer
/// ownership out via [`Self::take`] without extra synchronization. On any early
/// exit or drop with live tensors, [`Self::rollback`] fences the device first
/// and quarantines allocations if the fence fails.
pub struct VisionScratch<'a, B: ScratchBackend = Gpu> {
    backend: &'a mut B,
    owners: Vec<B::Tensor>,
}

impl<'a, B: ScratchBackend> VisionScratch<'a, B> {
    pub fn new(backend: &'a mut B) -> Self {
        Self {
            backend,
            owners: Vec::new(),
        }
    }

    pub fn backend(&self) -> &B {
        self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        self.backend
    }

    pub fn live_count(&self) -> usize {
        self.owners.len()
    }

    pub fn adopt(&mut self, owner: B::Tensor) -> B::View {
        let view = B::view(&owner);
        debug_assert!(!self.owners.iter().any(|t| B::matches(t, &view)));
        self.owners.push(owner);
        view
    }

    pub fn alloc_tensor(&mut self, shape: &[usize], dtype: DType) -> HipResult<B::View> {
        shape
            .iter()
            .try_fold(dtype.size(), |bytes, &n| bytes.checked_mul(n))
            .ok_or_else(|| HipError::new(1, "vision scratch allocation size overflow"))?;
        let owner = self.backend.alloc(shape, dtype)?;
        Ok(self.adopt(owner))
    }

    pub fn upload_f32(&mut self, data: &[f32], shape: &[usize]) -> HipResult<B::View> {
        let len = shape.iter().try_fold(1usize, |n, &dim| n.checked_mul(dim));
        if len != Some(data.len()) {
            return Err(HipError::new(1, "vision upload shape differs from payload"));
        }
        let view = self.alloc_tensor(shape, DType::F32)?;
        self.backend.upload(&view, data)?;
        Ok(view)
    }

    /// Transfer a tracked tensor's real ownership out of the scratch scope.
    pub fn take(&mut self, view: B::View) -> B::Tensor {
        let index = self
            .owners
            .iter()
            .position(|t| B::matches(t, &view))
            .expect("vision scratch view must name a live owned tensor");
        self.owners.swap_remove(index)
    }

    /// Release a tracked tensor after its last submitted use on the same stream.
    pub fn free_tensor(&mut self, view: B::View) -> HipResult<()> {
        let owner = self.take(view);
        self.backend.release(owner)
    }

    /// Fence the backend and release every remaining tracked tensor.
    /// If the fence fails, remaining owners are leaked (quarantined) so neither
    /// pool reuse nor `hipFree` races with in-flight work.
    pub fn rollback(&mut self) -> HipResult<()> {
        if self.owners.is_empty() {
            return Ok(());
        }
        if let Err(error) = self.backend.synchronize() {
            let count = self.owners.len();
            for owner in self.owners.drain(..) {
                std::mem::forget(owner);
            }
            return Err(HipError::new(
                error.code,
                &format!(
                    "vision scratch fence failed: {error}; quarantined {count} GPU allocations"
                ),
            ));
        }
        let mut first = None;
        for owner in self.owners.drain(..).rev() {
            if let Err(error) = self.backend.release(owner) {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl<B: ScratchBackend> Drop for VisionScratch<'_, B> {
    fn drop(&mut self) {
        if let Err(error) = self.rollback() {
            eprintln!("vision scratch rollback failed: {error}");
        }
    }
}

impl Deref for VisionScratch<'_> {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        self.backend
    }
}

impl DerefMut for VisionScratch<'_> {
    fn deref_mut(&mut self) -> &mut Gpu {
        self.backend
    }
}

// ─── F16 ViT linear dispatch ────────────────────────────────────────────────

/// Alignment (in elements) required on `K` for the LDS-staged WMMA F16 GEMM path.
pub const VIT_LDS_K_ALIGN: usize = 64;

fn vit_gemm_mb8_forced() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| {
        hipfire_config::developer_var("HIPFIRE_VIT_GEMM")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("mb8"))
    })
}

/// Whether the LDS-staged F16×F16 WMMA GEMM route is active for `out_dim` on `gpu`.
pub fn vit_lds_route(gpu: &Gpu, out_dim: usize) -> bool {
    !vit_gemm_mb8_forced()
        && out_dim >= 256
        && (gpu.arch_caps.has_wmma_w32() || gpu.arch_caps.has_wmma_w32_gfx12())
}

/// Pitched row stride (elements) for a ViT down-projection weight on `gpu`.
pub fn vit_fc2_pitch(gpu: &Gpu, out_dim: usize, in_dim: usize) -> usize {
    if vit_lds_route(gpu, out_dim) {
        in_dim.next_multiple_of(VIT_LDS_K_ALIGN)
    } else {
        in_dim
    }
}

fn vit_gfx12_tile(out_dim: usize) -> rdna_compute::gemm::LdsTileSplitK {
    use rdna_compute::gemm::LdsTileSplitK;
    match out_dim {
        0..512 => LdsTileSplitK::new(64, 128, 32, 64, true, 1),
        512..1024 => LdsTileSplitK::new(128, 128, 32, 64, false, 1),
        _ => LdsTileSplitK::new(128, 256, 32, 64, false, 1),
    }
}

/// F16 ViT linear: `Y[n, out_dim] = W_f16[out_dim, in_dim] @ X_f32[n, in_dim]^T (+ bias)`.
///
/// Returns a 2-D `[n, out_dim]` F32 tensor owned by the caller. Uses
/// `gemm_f16_wmma_mb8` on WMMA-capable GPUs and `gemm_f16` + `transpose_f32`
/// elsewhere.
pub fn vit_linear_f16(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    bias: Option<&GpuTensor>,
    out_dim: usize,
    in_dim: usize,
    n: usize,
) -> HipResult<GpuTensor> {
    let y = gpu.alloc_tensor(&[n, out_dim], DType::F32)?;
    let res = if gpu.arch_caps.has_wmma_w32() || gpu.arch_caps.has_wmma_w32_gfx12() {
        gpu.gemm_f16_wmma_mb8(w, x, &y, out_dim, in_dim, n)
    } else {
        let yt = gpu.alloc_tensor(&[out_dim * n], DType::F32)?;
        let r = gpu
            .gemm_f16(w, x, &yt, out_dim, in_dim, n)
            .and_then(|()| gpu.transpose_f32(&yt, &y, out_dim, n));
        let _ = gpu.free_tensor(yt);
        r
    };
    if let Err(e) = res {
        let _ = gpu.free_tensor(y);
        return Err(e);
    }
    if let Some(b) = bias {
        if let Err(e) = gpu.bias_add_f32(&y, b, n, out_dim) {
            let _ = gpu.free_tensor(y);
            return Err(e);
        }
    }
    Ok(y)
}

/// F16 ViT linear writing transposed `[out_dim, n]` output into caller-provided `y_t`.
///
/// Used by fused SwiGLU projections (`fc13_proj`) that immediately consume `[2*H, n]`.
pub fn vit_linear_f16_transposed(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    y_t: &GpuTensor,
    out_dim: usize,
    in_dim: usize,
    n: usize,
) -> HipResult<()> {
    if gpu.arch_caps.has_wmma_w32() || gpu.arch_caps.has_wmma_w32_gfx12() {
        gpu.gemm_f16_wmma(w, x, y_t, out_dim, in_dim, n)
    } else {
        gpu.gemm_f16(w, x, y_t, out_dim, in_dim, n)
    }
}

/// F16 ViT linear with explicit weight row pitch `w_ld` (elements) and LDS-staged
/// WMMA selection, allocating temporaries inside `scratch`.
#[allow(clippy::too_many_arguments)]
pub fn vit_linear_f16_ld(
    scratch: &mut VisionScratch<'_>,
    w: &GpuTensor,
    w_ld: usize,
    x: &GpuTensor,
    bias: Option<&GpuTensor>,
    out_dim: usize,
    in_dim: usize,
    n: usize,
) -> HipResult<GpuTensor> {
    let k_pad = in_dim.next_multiple_of(VIT_LDS_K_ALIGN);
    let lds = vit_lds_route(scratch, out_dim) && w_ld == k_pad;
    if !lds && w_ld != in_dim {
        return Err(HipError::new(
            1,
            &format!(
                "vit_linear_f16_ld: weight pitch {w_ld} requires LDS route (in_dim {in_dim}, k_pad {k_pad}, out_dim {out_dim})"
            ),
        ));
    }
    let y = scratch.alloc_tensor(&[n, out_dim], DType::F32)?;
    if lds {
        let x16 = scratch.alloc_tensor(&[n * k_pad], DType::F16)?;
        if k_pad == in_dim {
            scratch.cast_f32_to_f16(x, &x16)?;
        } else {
            scratch.cast_f32_to_f16_pitched(x, &x16, n, in_dim, k_pad)?;
        }
        if scratch.arch_caps.has_wmma_w32_gfx12() {
            let tile = vit_gfx12_tile(out_dim);
            if k_pad == in_dim {
                scratch.gemm_f16_x_f16_wmma_lds_splitk(w, &x16, &y, out_dim, k_pad, n, tile)?;
            } else {
                scratch.gemm_f16_x_f16_wmma_lds_splitk_ld(
                    w, &x16, &y, out_dim, k_pad, n, tile, k_pad, k_pad,
                )?;
            }
            if let Some(b) = bias {
                scratch.bias_add_f32(&y, b, n, out_dim)?;
            }
        } else {
            scratch.gemm_f16_x_f16_wmma_lds_auto_ld(
                w, &x16, &y, bias, out_dim, k_pad, n, k_pad, k_pad,
            )?;
        }
        scratch.free_tensor(x16)?;
        return Ok(y);
    }
    if scratch.arch_caps.has_wmma_w32() || scratch.arch_caps.has_wmma_w32_gfx12() {
        scratch.gemm_f16_wmma_mb8(w, x, &y, out_dim, in_dim, n)?;
    } else {
        let yt = scratch.alloc_tensor(&[out_dim * n], DType::F32)?;
        scratch.gemm_f16(w, x, &yt, out_dim, in_dim, n)?;
        scratch.transpose_f32(&yt, &y, out_dim, n)?;
        scratch.free_tensor(yt)?;
    }
    if let Some(b) = bias {
        scratch.bias_add_f32(&y, b, n, out_dim)?;
    }
    Ok(y)
}

// ─── ViT non-causal full attention dispatch ─────────────────────────────────

fn vit_attention_family() -> &'static AttentionFamily {
    static FAMILY: OnceLock<AttentionFamily> = OnceLock::new();
    FAMILY.get_or_init(AttentionFamily::new)
}

/// Dispatch non-causal vision self-attention (`B = L = n_patches`, MHA) through
/// `hipfire-dispatch`'s [`AttentionFamily`].
///
/// Prefers the F16-K/V WMMA flash-attention path (`KernelKey::AttnFullF16`)
/// when the hardware and shape resolve, casting K and V to F16 in scratch
/// tensors; otherwise falls back to `KernelKey::AttnFullF32`.
#[allow(clippy::too_many_arguments)]
pub fn vit_attention(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    out: &GpuTensor,
    n_patches: usize,
    n_heads: usize,
    head_dim: usize,
) -> HipResult<()> {
    let ctx = DispatchCtx::new(gpu);
    let family = vit_attention_family();
    let h = n_heads * head_dim;
    let shape = ShapeInfo {
        batch_size: n_patches,
        head_dim,
        m: n_patches,
        is_tree: false,
    };
    if family
        .resolve(KernelKey::AttnFullF16, &ctx, Some(&shape))
        .is_ok()
    {
        let k_f16 = gpu.alloc_tensor(&[n_patches, h], DType::F16)?;
        let v_f16 = match gpu.alloc_tensor(&[n_patches, h], DType::F16) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.free_tensor(k_f16);
                return Err(e);
            }
        };
        let res = gpu
            .cast_f32_to_f16(k, &k_f16)
            .and_then(|()| gpu.cast_f32_to_f16(v, &v_f16))
            .and_then(|()| {
                family
                    .run_full_attention(
                        &ctx,
                        gpu,
                        &FullAttnParams {
                            key: KernelKey::AttnFullF16,
                            q,
                            k: &k_f16,
                            v: &v_f16,
                            out,
                            n: n_patches,
                            seq_len: n_patches,
                            n_heads,
                            n_kv_heads: n_heads,
                            head_dim,
                        },
                    )
                    .map_err(|e| HipError::new(0, &e.to_string()))
            });
        let _ = gpu.free_tensor(k_f16);
        let _ = gpu.free_tensor(v_f16);
        res
    } else {
        family
            .run_full_attention(
                &ctx,
                gpu,
                &FullAttnParams {
                    key: KernelKey::AttnFullF32,
                    q,
                    k,
                    v,
                    out,
                    n: n_patches,
                    seq_len: n_patches,
                    n_heads,
                    n_kv_heads: n_heads,
                    head_dim,
                },
            )
            .map_err(|e| HipError::new(0, &e.to_string()))
    }
}

// ─── 2D bilinear position-embedding interpolation ───────────────────────────

/// Bilinearly interpolate a learned square 2D position-embedding table
/// `[num_grid_per_side * num_grid_per_side, hidden]` onto `(grid_h, grid_w)`,
/// then permute into `merge_size × merge_size` spatial-merge-grouped patch order.
///
/// When `merge_size == 1`, returns plain row-major `[grid_h * grid_w, hidden]`.
pub fn bilinear_pos_embed_2d(
    pos_embed: &[f32],
    hidden: usize,
    grid_h: usize,
    grid_w: usize,
    num_grid_per_side: usize,
    merge_size: usize,
) -> Vec<f32> {
    assert!(merge_size > 0, "merge_size must be positive");
    assert!(num_grid_per_side > 0, "num_grid_per_side must be positive");
    assert!(
        grid_h % merge_size == 0 && grid_w % merge_size == 0,
        "grid ({grid_h}x{grid_w}) must be divisible by merge_size ({merge_size})"
    );
    assert_eq!(
        pos_embed.len(),
        num_grid_per_side * num_grid_per_side * hidden,
        "pos_embed length must equal num_grid_per_side^2 * hidden"
    );

    fn linspace(start: f32, end: f32, n: usize) -> Vec<f32> {
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![start];
        }
        let step = (end - start) / (n as f32 - 1.0);
        (0..n).map(|i| start + step * i as f32).collect()
    }

    let kmax = (num_grid_per_side - 1) as f32;
    let h_idxs = linspace(0.0, kmax, grid_h);
    let w_idxs = linspace(0.0, kmax, grid_w);

    let mut h_floor = vec![0usize; grid_h];
    let mut h_ceil = vec![0usize; grid_h];
    let mut dh = vec![0.0f32; grid_h];
    for (i, &v) in h_idxs.iter().enumerate() {
        let f = v as i32 as usize;
        h_floor[i] = f;
        h_ceil[i] = (f + 1).min(num_grid_per_side - 1);
        dh[i] = v - f as f32;
    }
    let mut w_floor = vec![0usize; grid_w];
    let mut w_ceil = vec![0usize; grid_w];
    let mut dw = vec![0.0f32; grid_w];
    for (j, &v) in w_idxs.iter().enumerate() {
        let f = v as i32 as usize;
        w_floor[j] = f;
        w_ceil[j] = (f + 1).min(num_grid_per_side - 1);
        dw[j] = v - f as f32;
    }

    let n = grid_h * grid_w;
    let mut interp = vec![0.0f32; n * hidden];
    for py in 0..grid_h {
        let hf = h_floor[py];
        let hc = h_ceil[py];
        let dhi = dh[py];
        for px in 0..grid_w {
            let wf = w_floor[px];
            let wc = w_ceil[px];
            let dwi = dw[px];

            let w_ff = (1.0 - dhi) * (1.0 - dwi);
            let w_fc = (1.0 - dhi) * dwi;
            let w_cf = dhi * (1.0 - dwi);
            let w_cc = dhi * dwi;

            let out_off = (py * grid_w + px) * hidden;
            let r_ff = (hf * num_grid_per_side + wf) * hidden;
            let r_fc = (hf * num_grid_per_side + wc) * hidden;
            let r_cf = (hc * num_grid_per_side + wf) * hidden;
            let r_cc = (hc * num_grid_per_side + wc) * hidden;
            for d in 0..hidden {
                interp[out_off + d] = w_ff * pos_embed[r_ff + d]
                    + w_fc * pos_embed[r_fc + d]
                    + w_cf * pos_embed[r_cf + d]
                    + w_cc * pos_embed[r_cc + d];
            }
        }
    }

    if merge_size == 1 {
        return interp;
    }

    let mh = grid_h / merge_size;
    let mw = grid_w / merge_size;
    let mut out = vec![0.0f32; n * hidden];
    let mut out_idx = 0usize;
    for gy in 0..mh {
        for gx in 0..mw {
            for sy in 0..merge_size {
                for sx in 0..merge_size {
                    let py = gy * merge_size + sy;
                    let px = gx * merge_size + sx;
                    let src = (py * grid_w + px) * hidden;
                    let dst = out_idx * hidden;
                    out[dst..dst + hidden].copy_from_slice(&interp[src..src + hidden]);
                    out_idx += 1;
                }
            }
        }
    }
    out
}

// ─── Tower residency & streaming helpers ────────────────────────────────────

/// Where a vision tower's large matrices live between image encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TowerResidency {
    /// Every matrix is uploaded to VRAM at load.
    Resident,
    /// Large matrices stay in GPU-addressable host RAM and are read directly.
    HostMapped,
    /// Matrices stay on host/disk and stream through two fixed VRAM staging
    /// slots while an image encodes ([`TowerStream`]).
    Streamed,
}

impl TowerResidency {
    /// Resolve `vision_mode` (`"resident"`, `"auto"`, `"on"`, …) honoring the
    /// `HIPFIRE_VISION_HOST_MAPPED` developer opt-in.
    pub fn from_vision_mode(mode: &str) -> Self {
        Self::with_host_mapped(
            mode,
            hipfire_config::developer_bool("HIPFIRE_VISION_HOST_MAPPED", false),
        )
    }

    pub fn with_host_mapped(mode: &str, host_mapped: bool) -> Self {
        match mode {
            "resident" => Self::Resident,
            "auto" | "on" if host_mapped => Self::HostMapped,
            _ => Self::Streamed,
        }
    }

    /// Stable label for load acknowledgements and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::HostMapped => "host-mapped",
            Self::Streamed => "streamed",
        }
    }

    /// VRAM admission reserve (in bytes) required for a tower under this residency.
    ///
    /// - `Resident`: full resident weight footprint + peak activation scratch.
    /// - `HostMapped`: small always-resident tensors + peak activation scratch.
    /// - `Streamed`: small always-resident tensors + two staging slots + peak activation scratch.
    pub fn vision_reserve_bytes(
        self,
        resident_weight_bytes: u64,
        small_tensor_bytes: u64,
        staging_slot_bytes: u64,
        activation_scratch_bytes: u64,
    ) -> u64 {
        let weight_bytes = match self {
            Self::Resident => resident_weight_bytes,
            Self::HostMapped => small_tensor_bytes,
            Self::Streamed => {
                small_tensor_bytes.saturating_add(staging_slot_bytes.saturating_mul(2))
            }
        };
        weight_bytes.saturating_add(activation_scratch_bytes)
    }
}

/// Metadata for one staging slot in a two-slot [`TowerStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    pub unit: Option<usize>,
    pub consumed: bool,
    pub last_acquire: u64,
    pub loaded_at: u64,
}

impl SlotMeta {
    pub const EMPTY: Self = Self {
        unit: None,
        consumed: false,
        last_acquire: 0,
        loaded_at: 0,
    };
}

/// Pure two-slot replacement bookkeeping behind [`TowerStream`].
#[derive(Clone, Copy, Debug)]
pub struct SlotTable {
    pub slots: [SlotMeta; 2],
    pub tick: u64,
}

impl SlotTable {
    pub const EMPTY: Self = Self {
        slots: [SlotMeta::EMPTY; 2],
        tick: 0,
    };

    pub fn holding(&self, unit: usize) -> Option<usize> {
        self.slots.iter().position(|s| s.unit == Some(unit))
    }

    /// `(slot, needs_load)` for acquiring `unit`.
    pub fn plan_acquire(&self, unit: usize) -> Option<(usize, bool)> {
        match self.holding(unit) {
            Some(slot) => Some((slot, false)),
            None => Self::pick_victim(&self.slots, true).map(|slot| (slot, true)),
        }
    }

    /// Target slot for prefetching `unit`, or `None` when already staged or
    /// both slots hold unconsumed prefetches.
    pub fn plan_prefetch(&self, unit: usize) -> Option<usize> {
        if self.holding(unit).is_some() {
            return None;
        }
        Self::pick_victim(&self.slots, false)
    }

    pub fn mark_empty(&mut self, slot: usize) {
        self.slots[slot].unit = None;
    }

    pub fn mark_loaded(&mut self, slot: usize, unit: usize) {
        self.tick += 1;
        self.slots[slot] = SlotMeta {
            unit: Some(unit),
            consumed: false,
            last_acquire: 0,
            loaded_at: self.tick,
        };
    }

    pub fn mark_acquired(&mut self, slot: usize) {
        self.tick += 1;
        let meta = &mut self.slots[slot];
        meta.consumed = true;
        meta.last_acquire = self.tick;
    }

    fn pick_victim(slots: &[SlotMeta; 2], allow_unconsumed: bool) -> Option<usize> {
        if let Some(empty) = slots.iter().position(|s| s.unit.is_none()) {
            return Some(empty);
        }
        let pick = |consumed_only: bool, key: fn(&SlotMeta) -> u64| {
            slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.consumed || !consumed_only)
                .min_by_key(|(_, s)| key(s))
                .map(|(i, _)| i)
        };
        pick(true, |s| s.last_acquire).or_else(|| {
            allow_unconsumed
                .then(|| pick(false, |s| s.loaded_at))
                .flatten()
        })
    }
}

struct StreamSlot {
    buf: DeviceBuffer,
    ready_recorded: bool,
    free_recorded: bool,
}

/// Generic double-buffered H2D weight streamer for vision towers.
///
/// Owns two VRAM staging buffers (`slot_bytes` each), two pinned host bounce
/// buffers, one private non-blocking copy stream, and four HIP events (`ready`
/// and `free` per slot) to overlap layer N+1 copies with layer N compute.
pub struct TowerStream {
    slots: [StreamSlot; 2],
    table: SlotTable,
    bounce: ManuallyDrop<[PinnedHostBuffer; 2]>,
    copy: Stream,
    ready: [Event; 2],
    free: [Event; 2],
    slot_bytes: usize,
}

// SAFETY: `PinnedHostBuffer` is exclusively owned by `TowerStream`; callers
// serialize GPU access (e.g. behind a `Mutex`) and call `free_gpu` to drain
// the copy stream before releasing the pinned host buffers.
unsafe impl Send for TowerStream {}

impl TowerStream {
    /// Allocate two `slot_bytes` VRAM staging slots, two pinned bounce buffers,
    /// one non-blocking copy stream, and four HIP events.
    pub fn create(hip: &HipRuntime, slot_bytes: usize) -> HipResult<Self> {
        if slot_bytes == 0 {
            return Err(HipError::new(1, "TowerStream: slot_bytes must be positive"));
        }
        let mut bufs: Vec<DeviceBuffer> = Vec::with_capacity(2);
        let mut bounces: Vec<PinnedHostBuffer> = Vec::with_capacity(2);
        let mut events: Vec<Event> = Vec::with_capacity(4);
        let mut copy: Option<Stream> = None;
        let built = (|| -> HipResult<()> {
            for _ in 0..2 {
                bufs.push(hip.malloc(slot_bytes)?);
            }
            for _ in 0..2 {
                bounces.push(hip.host_buffer(slot_bytes)?);
            }
            copy = Some(hip.stream_create_non_blocking()?);
            for _ in 0..4 {
                events.push(hip.event_create_with_flags(HIP_EVENT_DISABLE_TIMING)?);
            }
            Ok(())
        })();
        if let Err(e) = built {
            for ev in events {
                let _ = hip.event_destroy(ev);
            }
            if let Some(s) = copy {
                let _ = hip.stream_destroy(s);
            }
            for buf in bufs {
                let _ = hip.free(buf);
            }
            // `bounces` drop automatically; no H2D copy was queued out of them.
            return Err(e);
        }
        let [b0, b1]: [DeviceBuffer; 2] = bufs.try_into().ok().expect("2 staging buffers");
        let [h0, h1]: [PinnedHostBuffer; 2] = bounces.try_into().ok().expect("2 bounce buffers");
        let [r0, r1, f0, f1]: [Event; 4] = events.try_into().ok().expect("4 events");
        Ok(Self {
            slots: [
                StreamSlot {
                    buf: b0,
                    ready_recorded: false,
                    free_recorded: false,
                },
                StreamSlot {
                    buf: b1,
                    ready_recorded: false,
                    free_recorded: false,
                },
            ],
            table: SlotTable::EMPTY,
            bounce: ManuallyDrop::new([h0, h1]),
            copy: copy.expect("copy stream"),
            ready: [r0, r1],
            free: [f0, f1],
            slot_bytes,
        })
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn table(&self) -> &SlotTable {
        &self.table
    }

    /// Stage `unit` into `slot` by filling the slot's pinned bounce buffer via
    /// `fill` and launching an async H2D copy on the copy stream.
    pub fn stage_slot<F>(
        &mut self,
        hip: &HipRuntime,
        slot: usize,
        unit: usize,
        bytes: usize,
        fill: F,
    ) -> HipResult<()>
    where
        F: FnOnce(&mut [u8]) -> Result<(), String>,
    {
        if bytes > self.slot_bytes {
            return Err(HipError::new(
                1,
                &format!(
                    "TowerStream: unit {unit} requires {bytes} bytes > slot capacity {}",
                    self.slot_bytes
                ),
            ));
        }
        self.table.mark_empty(slot);
        // Wait for any prior copy out of this pinned bounce buffer before refilling.
        if self.slots[slot].ready_recorded {
            hip.event_synchronize(&self.ready[slot])?;
        }
        fill(&mut self.bounce[slot].as_bytes_mut()[..bytes]).map_err(|e| HipError::new(1, &e))?;
        let waited = if self.slots[slot].free_recorded {
            hip.stream_wait_event(&self.copy, &self.free[slot])
        } else {
            Ok(())
        };
        let src: &[u8] = &self.bounce[slot].as_bytes_mut()[..bytes];
        let queued = waited
            .and_then(|()| {
                hip.memcpy_htod_async(&self.slots[slot].buf.byte_view(0, bytes), src, &self.copy)
            })
            .and_then(|()| hip.event_record(&self.ready[slot], Some(&self.copy)));
        if let Err(e) = queued {
            let _ = hip.stream_synchronize(&self.copy);
            return Err(e);
        }
        self.slots[slot].ready_recorded = true;
        self.table.mark_loaded(slot, unit);
        Ok(())
    }

    /// Ensure `unit` is resident in a staging slot, make `compute_stream` wait
    /// on its `ready` event, and return `(slot, &DeviceBuffer)`.
    pub fn acquire<F>(
        &mut self,
        hip: &HipRuntime,
        compute_stream: &Stream,
        unit: usize,
        bytes: usize,
        fill: F,
    ) -> HipResult<(usize, &DeviceBuffer)>
    where
        F: FnOnce(&mut [u8]) -> Result<(), String>,
    {
        let (slot, needs_load) = self
            .table
            .plan_acquire(unit)
            .ok_or_else(|| HipError::new(1, "TowerStream: no staging slot available"))?;
        if needs_load {
            self.stage_slot(hip, slot, unit, bytes, fill)?;
        }
        if self.slots[slot].ready_recorded {
            hip.stream_wait_event(compute_stream, &self.ready[slot])?;
        }
        self.table.mark_acquired(slot);
        Ok((slot, &self.slots[slot].buf))
    }

    /// Record that `compute_stream` has finished reading `slot`.
    pub fn release(
        &mut self,
        hip: &HipRuntime,
        compute_stream: Option<&Stream>,
        slot: usize,
    ) -> HipResult<()> {
        hip.event_record(&self.free[slot], compute_stream)?;
        self.slots[slot].free_recorded = true;
        Ok(())
    }

    /// Drain the copy stream and release every GPU and pinned-host resource.
    pub fn free_gpu(mut self, hip: &HipRuntime) {
        let _ = hip.stream_synchronize(&self.copy);
        for ev in self.ready.into_iter().chain(self.free) {
            let _ = hip.event_destroy(ev);
        }
        let _ = hip.stream_destroy(self.copy);
        // SAFETY: `self.copy` was synchronized above; `self` is consumed by value.
        let bounces = unsafe { ManuallyDrop::take(&mut self.bounce) };
        drop(bounces);
        for slot in self.slots {
            let _ = hip.free(slot.buf);
        }
    }
}

// ─── Unit tests ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[derive(Default)]
    struct FakeBackend {
        operations: usize,
        fail_at: usize,
        live: BTreeSet<usize>,
        released: Vec<usize>,
        syncs: usize,
        fail_sync: bool,
        fail_release: Option<usize>,
    }

    impl FakeBackend {
        fn operation(&mut self) -> HipResult<()> {
            self.operations += 1;
            if self.operations == self.fail_at {
                Err(HipError::new(1, "injected failure"))
            } else {
                Ok(())
            }
        }
    }

    impl ScratchBackend for FakeBackend {
        type Tensor = usize;
        type View = usize;

        fn alloc(&mut self, _: &[usize], _: DType) -> HipResult<usize> {
            self.operation()?;
            self.live.insert(self.operations);
            Ok(self.operations)
        }

        fn view(owner: &usize) -> usize {
            *owner
        }

        fn matches(owner: &usize, view: &usize) -> bool {
            owner == view
        }

        fn upload(&mut self, _: &usize, _: &[f32]) -> HipResult<()> {
            self.operation()
        }

        fn release(&mut self, owner: usize) -> HipResult<()> {
            assert!(self.live.remove(&owner), "double release {owner}");
            self.released.push(owner);
            if self.fail_release == Some(owner) {
                Err(HipError::new(1, "free failed"))
            } else {
                Ok(())
            }
        }

        fn synchronize(&mut self) -> HipResult<()> {
            self.syncs += 1;
            if self.fail_sync {
                Err(HipError::new(1, "fence failed"))
            } else {
                Ok(())
            }
        }
    }

    fn run_pipeline(fake: &mut FakeBackend) -> HipResult<()> {
        let mut scratch = VisionScratch::new(fake);
        let input = scratch.upload_f32(&[1.0; 4], &[4])?;
        let tmp = scratch.alloc_tensor(&[4], DType::F32)?;
        scratch.backend_mut().operation()?;
        scratch.free_tensor(input)?;
        let output = scratch.alloc_tensor(&[4], DType::F32)?;
        scratch.backend_mut().operation()?;
        scratch.free_tensor(tmp)?;
        scratch.free_tensor(output)
    }

    #[test]
    fn vision_scratch_rolls_back_on_every_failure_point() {
        for fail_at in 1..=6 {
            let mut fake = FakeBackend {
                fail_at,
                ..FakeBackend::default()
            };
            assert!(run_pipeline(&mut fake).is_err(), "failure point {fail_at}");
            assert!(
                fake.live.is_empty(),
                "live leak at {fail_at}: {:?}",
                fake.live
            );
            assert_eq!(fake.syncs, usize::from(fail_at > 1));
        }
    }

    #[test]
    fn vision_scratch_normal_path_adds_no_fences() {
        let mut fake = FakeBackend::default();
        run_pipeline(&mut fake).unwrap();
        assert_eq!(fake.syncs, 0);
        assert!(fake.live.is_empty());
    }

    #[test]
    fn vision_scratch_quarantines_when_fence_fails() {
        let mut fake = FakeBackend {
            fail_at: 4,
            fail_sync: true,
            ..FakeBackend::default()
        };
        assert!(run_pipeline(&mut fake).is_err());
        assert_eq!(fake.syncs, 1);
        assert!(fake.released.is_empty());
        assert_eq!(fake.live.len(), 2);
    }

    #[test]
    fn bilinear_pos_embed_identity_and_midpoint() {
        // 2x2 table, hidden=2: values [y, x]
        let table = vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let exact = bilinear_pos_embed_2d(&table, 2, 2, 2, 2, 2);
        assert_eq!(exact, table);

        // Upsample 2x2 -> 3x3 (merge_size=1): center pixel at (1,1) should be (0.5, 0.5)
        let mid = bilinear_pos_embed_2d(&table, 2, 3, 3, 2, 1);
        let center = &mid[(1 * 3 + 1) * 2..(1 * 3 + 1) * 2 + 2];
        assert!((center[0] - 0.5).abs() < 1e-6);
        assert!((center[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn tower_residency_resolution_and_reserve_accounting() {
        assert_eq!(
            TowerResidency::with_host_mapped("resident", true),
            TowerResidency::Resident
        );
        assert_eq!(
            TowerResidency::with_host_mapped("auto", true),
            TowerResidency::HostMapped
        );
        assert_eq!(
            TowerResidency::with_host_mapped("auto", false),
            TowerResidency::Streamed
        );
        assert_eq!(
            TowerResidency::Resident.vision_reserve_bytes(1000, 100, 50, 200),
            1200
        );
        assert_eq!(
            TowerResidency::HostMapped.vision_reserve_bytes(1000, 100, 50, 200),
            300
        );
        assert_eq!(
            TowerResidency::Streamed.vision_reserve_bytes(1000, 100, 50, 200),
            400
        );
    }

    #[test]
    fn slot_table_evicts_consumed_lru_and_protects_unconsumed_prefetch() {
        let mut t = SlotTable::EMPTY;
        assert_eq!(t.plan_acquire(0), Some((0, true)));
        t.mark_loaded(0, 0);
        t.mark_acquired(0);
        assert_eq!(t.plan_prefetch(1), Some(1));
        t.mark_loaded(1, 1);
        // Slot 0 was consumed, slot 1 is an unconsumed prefetch -> prefetch of 2 takes slot 0.
        assert_eq!(t.plan_prefetch(2), Some(0));
        // If both slots hold unconsumed prefetches, prefetch returns None while acquire evicts oldest.
        t.mark_loaded(0, 2);
        assert_eq!(t.plan_prefetch(3), None);
        assert_eq!(t.plan_acquire(3), Some((1, true)));
    }
}
