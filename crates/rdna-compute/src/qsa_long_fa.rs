// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Selected-set FlashAttention launcher for long-prompt QSA prefill (gfx1201, E4M3 K/V, 16 query / 2 KV
//! heads of 256, compress 4, budget 512 blocks). Standalone lab launch of `qsa_long_fa_gfx1201`
//! (`kernels/src/qsa_long_fa.gfx1201.hip`): one workgroup per (row, KV head), the row's selection treated as a
//! set and visited in ascending physical block order, so the output bytes do not depend on the order of ids
//! inside a row. It reads the selected-id rows the selector wrote and writes the gated F32 attention output;
//! it touches no other state and is not routed from anywhere.
//!
//! Kernel ABI (56 bytes): `qgate*, kbytes*, vbytes*, selected_i32*, out_f32*, i32 R, i32 P,
//! i32 full_capacity, i32 C` at offsets 0/8/16/24/32/40/44/48/52. Grid `[R, 2, 1]`, block `[128, 1, 1]`,
//! dynamic LDS [`qsa_long_fa_lds_bytes`].

use hip_bridge::{HipError, HipResult, KernargBlob};

use crate::tensor_ops::{IndexedAttentionAttentionBatch, QsaKvFormat};
use crate::{DType, GpuTensor, Gpu};

const MODULE: &str = "qsa_long_fa_gfx1201";
/// Source of the `qsa_long_fa_gfx1201` module (lab launch: JIT-loaded by name, no registry entry).
pub const QSA_LONG_FA_GFX1201_SRC: &str = include_str!("../../../kernels/src/qsa_long_fa.gfx1201.hip");
pub const QSA_LONG_FA_SYMBOL: &str = "qsa_long_fa_gfx1201";
pub const QSA_LONG_FA_VISITS_LAB_SYMBOL: &str = "qsa_long_fa_visits_lab";

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const KV_ROW: usize = KV_HEADS * (HEAD_DIM + 2);
const COMPRESS: usize = 4;
const BUDGET_BLOCKS: usize = 512;
/// Workgroup LDS ceiling this engine is held to.
pub const QSA_LONG_FA_LDS_LIMIT: usize = 32 * 1024;
/// Merge stripe `[4 waves][8 heads][68]` F32 (64 dims plus a bank pad).
const MERGE_BYTES: usize = 4 * 8 * 68 * 4;
const VIS_OFFSET: usize = 768;

/// Entries of the visit list the kernel reserves for selected capacity `capacity` (one per selected id at most).
pub const fn qsa_long_fa_vis_words(capacity: usize) -> usize {
    (capacity + 3) & !3
}

/// Dynamic LDS bytes for a launch whose last visible token count is `end` (`position_start + rows`) and selected
/// capacity `capacity`; `None` if it exceeds [`QSA_LONG_FA_LDS_LIMIT`] (the bitmap grows with the context).
pub fn qsa_long_fa_lds_bytes(end: usize, capacity: usize) -> Option<usize> {
    let vis = (qsa_long_fa_vis_words(capacity).checked_mul(4)?.checked_add(255))? & !255;
    let bitmap = end.div_ceil(32).checked_mul(4)?;
    let total = VIS_OFFSET.checked_add(vis)?.checked_add(bitmap.max(MERGE_BYTES))?;
    (total <= QSA_LONG_FA_LDS_LIMIT).then_some(total)
}

fn wrong(what: &str) -> HipError {
    HipError::new(0, &format!("QSA long FA: {what}"))
}

/// Shape/extent admission of `p` for this kernel (everything the kernel assumes, nothing about routing).
fn admit(gpu: &Gpu, p: &IndexedAttentionAttentionBatch<'_>) -> HipResult<(i32, i32, i32, i32, u32)> {
    if !gpu.arch_caps.is_gfx1201() {
        return Err(wrong("gfx1201 only"));
    }
    if p.format != QsaKvFormat::Fp8
        || (p.n_heads, p.n_kv_heads, p.head_dim) != (HEADS, KV_HEADS, HEAD_DIM)
        || p.compress != COMPRESS
        || p.budget_blocks != BUDGET_BLOCKS
    {
        return Err(wrong("geometry is not fp8 16/2x256, compress 4, budget 512"));
    }
    if p.rows == 0 || p.capacity < 4 || p.capacity > BUDGET_BLOCKS * COMPRESS + COMPRESS - 1 {
        return Err(wrong("rows or selected capacity"));
    }
    let end = p
        .position_start
        .checked_add(p.rows)
        .filter(|&e| e <= p.full_capacity && e < (1 << 27))
        .ok_or_else(|| wrong("position_start + rows beyond the cache"))?;
    let lds = qsa_long_fa_lds_bytes(end, p.capacity).ok_or_else(|| wrong("context needs more than 32 KiB of LDS"))?;
    if p.selected.dtype != DType::Raw
        || p.output.dtype != DType::F32
        || p.q_with_gate.dtype != DType::F32
        || p.full_keys.dtype != DType::Raw
        || p.full_values.dtype != DType::Raw
    {
        return Err(wrong("operand dtype"));
    }
    let kv_bytes = p.full_capacity.checked_mul(KV_ROW).ok_or_else(|| wrong("cache extent"))?;
    if p.selected.buf.size() < p.rows * p.capacity * 4
        || p.output.numel() < p.rows * HEADS * HEAD_DIM
        || p.q_with_gate.numel() < p.rows * HEADS * HEAD_DIM * 2
        || p.full_keys.buf.size() < kv_bytes
        || p.full_values.buf.size() < kv_bytes
    {
        return Err(wrong("operand extent"));
    }
    let i = |x: usize, w: &str| i32::try_from(x).map_err(|_| wrong(w));
    Ok((
        i(p.rows, "rows")?,
        i(p.position_start, "position")?,
        i(p.full_capacity, "full capacity")?,
        i(p.capacity, "capacity")?,
        lds as u32,
    ))
}

/// Standalone forced launch of the selected-set FP8 FlashAttention for `p` (module docs): `p.selected` holds the
/// `[rows, capacity]` i32 id rows, `p.output` receives the gated F32 attention.
pub fn attend_long(gpu: &mut Gpu, p: &IndexedAttentionAttentionBatch<'_>) -> HipResult<()> {
    let (rows, position, full_capacity, capacity, lds) = admit(gpu, p)?;
    gpu.ensure_kernel_public(MODULE, QSA_LONG_FA_GFX1201_SRC, QSA_LONG_FA_SYMBOL)?;
    let mut args = KernargBlob::new();
    args.push_ptr(p.q_with_gate.buf.as_ptr());
    args.push_ptr(p.full_keys.buf.as_ptr());
    args.push_ptr(p.full_values.buf.as_ptr());
    args.push_ptr(p.selected.buf.as_ptr());
    args.push_ptr(p.output.buf.as_ptr());
    args.push_i32(rows);
    args.push_i32(position);
    args.push_i32(full_capacity);
    args.push_i32(capacity);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        QSA_LONG_FA_SYMBOL,
        [rows as u32, KV_HEADS as u32, 1],
        [128, 1, 1],
        lds,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings::NONE,
    )
}

/// Lab: the kernel's own visit lists. `entries` is `rows x qsa_long_fa_vis_words(capacity)` u32 (`block << 4 |
/// token mask`, ascending block, zero past the count), `counts` is `rows` i32.
pub fn attend_long_visits_lab(
    gpu: &mut Gpu,
    p: &IndexedAttentionAttentionBatch<'_>,
    entries: &GpuTensor,
    counts: &GpuTensor,
) -> HipResult<()> {
    let (rows, position, full_capacity, capacity, lds) = admit(gpu, p)?;
    let vis_words = qsa_long_fa_vis_words(p.capacity);
    if entries.buf.size() < rows as usize * vis_words * 4 || counts.buf.size() < rows as usize * 4 {
        return Err(wrong("visit dump extent"));
    }
    gpu.ensure_kernel_public(MODULE, QSA_LONG_FA_GFX1201_SRC, QSA_LONG_FA_VISITS_LAB_SYMBOL)?;
    let mut args = KernargBlob::new();
    args.push_ptr(p.selected.buf.as_ptr());
    args.push_ptr(entries.buf.as_ptr());
    args.push_ptr(counts.buf.as_ptr());
    args.push_i32(rows);
    args.push_i32(position);
    args.push_i32(full_capacity);
    args.push_i32(capacity);
    args.push_i32(vis_words as i32);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        QSA_LONG_FA_VISITS_LAB_SYMBOL,
        [rows as u32, 1, 1],
        [128, 1, 1],
        lds,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings::NONE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lds_budget_fits_the_production_contexts() {
        // 18K and 128K contexts at the production capacity stay below 32 KiB.
        let a = qsa_long_fa_lds_bytes(18432, 2051).unwrap();
        let b = qsa_long_fa_lds_bytes(131072, 2051).unwrap();
        assert!(a <= QSA_LONG_FA_LDS_LIMIT && b <= QSA_LONG_FA_LDS_LIMIT);
        assert!(a < b);
        assert!(qsa_long_fa_lds_bytes(1 << 20, 2051).is_none());
    }
}
