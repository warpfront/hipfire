// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared GPU vision building blocks for multimodal model families.
//!
//! Family crates declare their tower layout and call into these helpers for
//! on-device visual row splicing, F16 ViT linear dispatch, and ViT attention.
//! Tower residency and streaming helpers stay in their owning arch crate until
//! `HIPF-1288` moves them cleanly with zero duplication.

use crate::context::DispatchCtx;
use crate::families::attention::{AttentionFamily, FullAttnParams};
use crate::types::{KernelKey, ShapeInfo};
use hip_bridge::{HipError, HipResult};
use rdna_compute::vision_scratch::Scratch;
use rdna_compute::{DType, Gpu, GpuTensor};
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

/// Validated byte-level DtoD copy descriptor produced by [`plan_splice_copies`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceByteCopy {
    pub dst_off: usize,
    pub src_off: usize,
    pub bytes: usize,
}

/// Validate every span in `ranges` against `dst_cap` and `src_cap` before any
/// GPU copy is issued, returning the byte-offset copy plan.
pub fn plan_splice_copies(
    dst_cap: usize,
    src_cap: usize,
    ranges: &[RowCopy],
    dim: usize,
) -> HipResult<Vec<SpliceByteCopy>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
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

    let mut copies = Vec::with_capacity(ranges.len());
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
        copies.push(SpliceByteCopy {
            dst_off,
            src_off,
            bytes: copy_bytes,
        });
    }
    Ok(copies)
}

/// Logical F32 payload size in bytes for a tensor, capped at the backing
/// device buffer size so `GpuPool` bucket slack never widens copy bounds.
fn logical_f32_bytes(tensor: &GpuTensor) -> usize {
    tensor
        .numel()
        .saturating_mul(std::mem::size_of::<f32>())
        .min(tensor.buf.size())
}

/// Splice visual embeddings into `x_batch` (`[batch, dim]` F32) on-device via
/// stream-ordered DtoD copies.
///
/// Validates every byte offset and buffer bound via [`plan_splice_copies`]
/// before issuing any copy, so an out-of-bounds span leaves `x_batch` untouched.
pub fn splice_visual_rows(
    gpu: &mut Gpu,
    x_batch: &GpuTensor,
    visual_embeds: &GpuTensor,
    ranges: &[RowCopy],
    dim: usize,
) -> HipResult<()> {
    let copies = plan_splice_copies(
        logical_f32_bytes(x_batch),
        logical_f32_bytes(visual_embeds),
        ranges,
        dim,
    )?;
    for copy in copies {
        gpu.memcpy_dtod_at_auto(
            &x_batch.buf,
            copy.dst_off,
            &visual_embeds.buf,
            copy.src_off,
            copy.bytes,
        )?;
    }
    Ok(())
}

// ─── F16 ViT linear dispatch ────────────────────────────────────────────────

/// F16 ViT linear: `Y[n, out_dim] = W_f16[out_dim, in_dim] @ X_f32[n, in_dim]^T (+ bias)`.
///
/// Returns a 2-D `[n, out_dim]` F32 tensor owned by the caller. Uses
/// `gemm_f16_wmma_mb8` on WMMA-capable GPUs (gfx11 and gfx12) and `gemm_f16` +
/// `transpose_f32` elsewhere.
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

/// F16 ViT linear with the scalar GEMM and transpose path on every GPU.
///
/// LFM3 owns its caller scratch and can unwind a failed transpose release.
/// The dots.ocr caller of `vit_linear_f16` cannot yet do that.
pub fn vit_linear_f16_scalar(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    bias: Option<&GpuTensor>,
    out_dim: usize,
    in_dim: usize,
    n: usize,
) -> HipResult<GpuTensor> {
    let mut scratch = Scratch::new(gpu);
    let y = scratch.alloc_tensor(&[n, out_dim], DType::F32)?;
    let yt = scratch.alloc_tensor(&[out_dim * n], DType::F32)?;
    scratch.gemm_f16(w, x, &yt, out_dim, in_dim, n)?;
    scratch.transpose_f32(&yt, &y, out_dim, n)?;
    scratch.free_tensor(yt)?;
    if let Some(b) = bias {
        scratch.bias_add_f32(&y, b, n, out_dim)?;
    }
    Ok(scratch.take(y))
}

/// F16 ViT linear writing transposed `[out_dim, n]` output into caller-provided `y_t`.
///
/// Used by fused SwiGLU projections (`fc13_proj`) that immediately consume `[2*H, n]`.
/// `gemm_f16_wmma` targets RDNA3 (`has_wmma_w32()`) only; RDNA4 (`gfx12`) and
/// wave64 GPUs use `gemm_f16`.
pub fn vit_linear_f16_transposed(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    y_t: &GpuTensor,
    out_dim: usize,
    in_dim: usize,
    n: usize,
) -> HipResult<()> {
    if gpu.arch_caps.has_wmma_w32() {
        gpu.gemm_f16_wmma(w, x, y_t, out_dim, in_dim, n)
    } else {
        gpu.gemm_f16(w, x, y_t, out_dim, in_dim, n)
    }
}

// ─── ViT non-causal attention dispatch ──────────────────────────────────────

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_splice_copies_computes_exact_byte_offsets_and_skips_empty() {
        let dim = 16usize;
        let row_bytes = dim * std::mem::size_of::<f32>(); // 64
        let dst_cap = 10 * row_bytes;
        let src_cap = 8 * row_bytes;

        assert_eq!(
            plan_splice_copies(dst_cap, src_cap, &[], dim).unwrap(),
            vec![]
        );

        let ranges = [
            RowCopy {
                dst_row: 2,
                emb_row: 0,
                rows: 3,
            },
            RowCopy {
                dst_row: 5,
                emb_row: 3,
                rows: 0,
            },
            RowCopy {
                dst_row: 7,
                emb_row: 5,
                rows: 3,
            },
        ];
        let copies = plan_splice_copies(dst_cap, src_cap, &ranges, dim).unwrap();
        assert_eq!(
            copies,
            vec![
                SpliceByteCopy {
                    dst_off: 2 * row_bytes,
                    src_off: 0,
                    bytes: 3 * row_bytes,
                },
                SpliceByteCopy {
                    dst_off: 7 * row_bytes,
                    src_off: 5 * row_bytes,
                    bytes: 3 * row_bytes,
                },
            ]
        );
    }

    #[test]
    fn plan_splice_copies_validates_all_spans_before_copy_and_rejects_bad_inputs() {
        let dim = 8usize;
        let row_bytes = dim * std::mem::size_of::<f32>(); // 32
        let valid_span = RowCopy {
            dst_row: 0,
            emb_row: 0,
            rows: 2,
        };

        // Zero dim rejected.
        assert!(plan_splice_copies(128, 128, &[valid_span], 0).is_err());

        // Row-bytes overflow rejected.
        assert!(plan_splice_copies(128, 128, &[valid_span], usize::MAX).is_err());

        // dst_off overflow rejected (wraps to 0 under wrapping_mul).
        let wrap_to_zero = (usize::MAX / row_bytes) + 1;
        let err_dst_off = plan_splice_copies(
            128,
            128,
            &[RowCopy {
                dst_row: wrap_to_zero,
                emb_row: 0,
                rows: 1,
            }],
            dim,
        )
        .unwrap_err();
        assert!(err_dst_off.message.contains("dst offset overflow"));

        // src_off overflow rejected (kills L1: wraps to 0 under wrapping_mul).
        let err_src_off = plan_splice_copies(
            128,
            128,
            &[RowCopy {
                dst_row: 0,
                emb_row: wrap_to_zero,
                rows: 1,
            }],
            dim,
        )
        .unwrap_err();
        assert!(err_src_off.message.contains("src offset overflow"));

        // copy_bytes overflow rejected (kills L2: wraps to 0 under wrapping_mul).
        let err_copy_bytes = plan_splice_copies(
            128,
            128,
            &[RowCopy {
                dst_row: 0,
                emb_row: 0,
                rows: wrap_to_zero,
            }],
            dim,
        )
        .unwrap_err();
        assert!(err_copy_bytes.message.contains("copy size overflow"));

        // dst_end overflow rejected (kills L3: dst_off valid, dst_off + copy_bytes wraps).
        let max_valid_row = usize::MAX / row_bytes;
        let err_dst_end = plan_splice_copies(
            usize::MAX,
            usize::MAX,
            &[RowCopy {
                dst_row: max_valid_row,
                emb_row: 0,
                rows: 2,
            }],
            dim,
        )
        .unwrap_err();
        assert!(err_dst_end.message.contains("dst end overflow"));

        // src_end overflow rejected (kills L4: src_off valid, src_off + copy_bytes wraps).
        let err_src_end = plan_splice_copies(
            usize::MAX,
            usize::MAX,
            &[RowCopy {
                dst_row: 0,
                emb_row: max_valid_row,
                rows: 2,
            }],
            dim,
        )
        .unwrap_err();
        assert!(err_src_end.message.contains("src end overflow"));

        // Multi-span failure: valid first span + OOB second dst span rejects the whole plan.
        let err_dst = plan_splice_copies(
            4 * row_bytes,
            8 * row_bytes,
            &[
                valid_span,
                RowCopy {
                    dst_row: 3,
                    emb_row: 2,
                    rows: 2,
                },
            ],
            dim,
        )
        .unwrap_err();
        assert!(err_dst.message.contains("exceeds x_batch"));

        // Multi-span failure: valid first span + OOB second src span rejects the whole plan.
        let err_src = plan_splice_copies(
            8 * row_bytes,
            4 * row_bytes,
            &[
                valid_span,
                RowCopy {
                    dst_row: 2,
                    emb_row: 3,
                    rows: 2,
                },
            ],
            dim,
        )
        .unwrap_err();
        assert!(err_src.message.contains("exceeds visual_embeds"));
    }

    #[test]
    fn logical_f32_bytes_caps_pooled_slack_to_tensor_numel() {
        let mk = |shape: Vec<usize>, buf_bytes: usize| GpuTensor {
            // SAFETY: null pointer is never dereferenced in this CPU test.
            buf: unsafe { hip_bridge::DeviceBuffer::from_raw(std::ptr::null_mut(), buf_bytes) },
            shape,
            dtype: DType::F32,
        };
        // Pooled bucket is larger than numel * 4: cap at logical payload size.
        let pooled = mk(vec![4, 8], 4096);
        assert_eq!(
            logical_f32_bytes(&pooled),
            4 * 8 * std::mem::size_of::<f32>()
        );
        // Exact buffer returns exact size.
        let exact = mk(vec![4, 8], 128);
        assert_eq!(logical_f32_bytes(&exact), 128);
        // Undersized buffer never exceeds backing allocation.
        let undersized = mk(vec![4, 8], 64);
        assert_eq!(logical_f32_bytes(&undersized), 64);
    }
}
