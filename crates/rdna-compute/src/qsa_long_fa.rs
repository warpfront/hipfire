// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Selected-set FlashAttention launcher for long-prompt QSA prefill (gfx1201, E4M3 K/V, 16 query / 2 KV
//! heads of 256, compress 4, budget 512 blocks). Launches of `kernels/src/qsa_long_fa.gfx1201.hip` (JIT-loaded by
//! name; the module is in the kernel registry). The production forward reaches [`attend_long_pair`] only through
//! the lab arm `select-set-pair` of the long-prompt route (`qsa_long_route`); [`attend_long`] is a lab launch. Both read the selected-id rows the selector wrote, treat each
//! row's selection as a set (ascending physical block order, so the output bytes do not depend on the order of the
//! ids inside a row) and write the gated F32 attention; neither touches any other state.
//!
//! * [`attend_long`]: `qsa_long_fa_gfx1201`, the single-row engine (one workgroup per row and KV head). It is the
//!   fallback and the byte reference of the even row of a pair.
//! * [`attend_long_pair`]: `qsa_long_fa_pair_gfx1201`, the paired union engine: rows `(2p, 2p + 1)` of the launch
//!   share one workgroup per KV head and one walk over the union of their blocks (the odd row sits in WMMA
//!   columns 8-15, per-row masks, one softmax state per row). The even row's bytes equal the single-row engine's
//!   and do not depend on its partner; an odd final row runs as the single row. Rows must be canonical selector
//!   rows (aligned four-id groups plus the ids of the incomplete tail block).
//!
//! Kernel ABI (56 bytes, both): `qgate*, kbytes*, vbytes*, selected_i32*, out_f32*, i32 R, i32 P,
//! i32 full_capacity, i32 C` at offsets 0/8/16/24/32/40/44/48/52. Block `[128, 1, 1]`; grid `[R, 2, 1]` for the
//! single-row engine and `[ceil(R / 2), 2, 1]` for the pair engine; dynamic LDS [`qsa_long_fa_lds_bytes`] /
//! [`qsa_long_fa_pair_lds_bytes`].

use hip_bridge::{HipError, HipResult, KernargBlob};

use crate::tensor_ops::{IndexedAttentionAttentionBatch, QsaKvFormat};
use crate::{DType, Gpu, GpuTensor};

const MODULE: &str = "qsa_long_fa_gfx1201";
/// Source of the `qsa_long_fa_gfx1201` module (registered for gfx1201 in the kernel registry).
pub const QSA_LONG_FA_GFX1201_SRC: &str =
    include_str!("../../../kernels/src/qsa_long_fa.gfx1201.hip");
pub const QSA_LONG_FA_SYMBOL: &str = "qsa_long_fa_gfx1201";
pub const QSA_LONG_FA_VISITS_LAB_SYMBOL: &str = "qsa_long_fa_visits_lab";
pub const QSA_LONG_FA_PAIR_SYMBOL: &str = "qsa_long_fa_pair_gfx1201";
pub const QSA_LONG_FA_PAIR_VISITS_LAB_SYMBOL: &str = "qsa_long_fa_pair_visits_lab";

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
    let vis = (qsa_long_fa_vis_words(capacity)
        .checked_mul(4)?
        .checked_add(255))?
        & !255;
    let bitmap = end.div_ceil(32).checked_mul(4)?;
    let total = VIS_OFFSET
        .checked_add(vis)?
        .checked_add(bitmap.max(MERGE_BYTES))?;
    (total <= QSA_LONG_FA_LDS_LIMIT).then_some(total)
}

/// Merge stripe of the pair engine `[4 waves][16 columns][68]` F32 (64 dims plus a bank pad).
const PAIR_MERGE_BYTES: usize = 4 * 16 * 68 * 4;
/// Scale exchange, merge stats, scan totals and merge weights precede the pair engine's entry list.
const PAIR_VIS_OFFSET: usize = 1536;

/// Entries of the pair engine's union list: per phase one entry per block of a row (`ceil(capacity / 4)` complete
/// blocks, one tail block), each phase padded to a multiple of four.
pub const fn qsa_long_fa_pair_vis_words(capacity: usize) -> usize {
    2 * ((capacity.div_ceil(4) + 1 + 3) & !3)
}

/// Dynamic LDS bytes of the pair engine for a launch ending at `end` (`position_start + rows`); `None` if it exceeds
/// [`QSA_LONG_FA_LDS_LIMIT`]. One region serves the entry list plus the two one-bit-per-block planes while the tiles
/// run and the merge stripe afterwards, so the figure only grows with the context beyond roughly 256K tokens.
pub fn qsa_long_fa_pair_lds_bytes(end: usize, capacity: usize) -> Option<usize> {
    let vis = (qsa_long_fa_pair_vis_words(capacity)
        .checked_mul(4)?
        .checked_add(255))?
        & !255;
    let planes = end
        .checked_add(1)?
        .div_ceil(4)
        .div_ceil(32)
        .checked_mul(2 * 4)?;
    let total = PAIR_VIS_OFFSET.checked_add(vis.checked_add(planes)?.max(PAIR_MERGE_BYTES))?;
    (total <= QSA_LONG_FA_LDS_LIMIT).then_some(total)
}

fn wrong(what: &str) -> HipError {
    HipError::new(0, &format!("QSA long FA: {what}"))
}

/// Shape/extent admission of `p` for this kernel (everything the kernel assumes, nothing about routing):
/// the launch operands, or why the kernel cannot take the call.
#[allow(clippy::type_complexity)]
fn admit_why(
    gpu: &Gpu,
    p: &IndexedAttentionAttentionBatch<'_>,
    lds_of: fn(usize, usize) -> Option<usize>,
) -> Result<(i32, i32, i32, i32, u32), &'static str> {
    if !gpu.arch_caps.is_gfx1201() {
        return Err("gfx1201 only");
    }
    if p.format != QsaKvFormat::Fp8
        || (p.n_heads, p.n_kv_heads, p.head_dim) != (HEADS, KV_HEADS, HEAD_DIM)
        || p.compress != COMPRESS
        || p.budget_blocks != BUDGET_BLOCKS
    {
        return Err("geometry is not fp8 16/2x256, compress 4, budget 512");
    }
    if p.rows == 0 || p.capacity < 4 || p.capacity > BUDGET_BLOCKS * COMPRESS + COMPRESS - 1 {
        return Err("rows or selected capacity");
    }
    let end = p
        .position_start
        .checked_add(p.rows)
        .filter(|&e| e <= p.full_capacity && e < (1 << 27))
        .ok_or("position_start + rows beyond the cache")?;
    let lds = lds_of(end, p.capacity).ok_or("context needs more than 32 KiB of LDS")?;
    if p.selected.dtype != DType::Raw
        || p.output.dtype != DType::F32
        || p.q_with_gate.dtype != DType::F32
        || p.full_keys.dtype != DType::Raw
        || p.full_values.dtype != DType::Raw
    {
        return Err("operand dtype");
    }
    // The kernel reads token rows below `end` only (ids are clamped to the visible prefix, `end <= full_capacity`).
    // The serve state maps its K/V arenas on demand, so a buffer covers the context so far, not `full_capacity`:
    // the extent that must exist is `end` rows, not the capacity.
    let kv_bytes = end.checked_mul(KV_ROW).ok_or("cache extent")?;
    if p.selected.buf.size() < p.rows * p.capacity * 4
        || p.output.numel() < p.rows * HEADS * HEAD_DIM
        || p.q_with_gate.numel() < p.rows * HEADS * HEAD_DIM * 2
        || p.full_keys.buf.size() < kv_bytes
        || p.full_values.buf.size() < kv_bytes
    {
        return Err("operand extent");
    }
    let i = |x: usize, w: &'static str| i32::try_from(x).map_err(|_| w);
    Ok((
        i(p.rows, "rows")?,
        i(p.position_start, "position")?,
        i(p.full_capacity, "full capacity")?,
        i(p.capacity, "capacity")?,
        lds as u32,
    ))
}

/// [`admit_why`] as the launchers' error.
#[allow(clippy::type_complexity)]
fn admit(
    gpu: &Gpu,
    p: &IndexedAttentionAttentionBatch<'_>,
    lds_of: fn(usize, usize) -> Option<usize>,
) -> HipResult<(i32, i32, i32, i32, u32)> {
    admit_why(gpu, p, lds_of).map_err(wrong)
}

/// Why [`attend_long_pair`] cannot take `p` (`None`: it can). Pure over the call's shape, extents and operand
/// dtypes, so a router asks before it commits the layer to the pair arm. Recording and capture are not read
/// here: the routed arm is taken only where the selector route (which declines them) took the call.
pub fn qsa_long_pair_decline(
    gpu: &Gpu,
    p: &IndexedAttentionAttentionBatch<'_>,
) -> Option<&'static str> {
    admit_why(gpu, p, qsa_long_fa_pair_lds_bytes).err()
}

/// Standalone forced launch of the selected-set FP8 FlashAttention for `p` (module docs): `p.selected` holds the
/// `[rows, capacity]` i32 id rows, `p.output` receives the gated F32 attention.
pub fn attend_long(gpu: &mut Gpu, p: &IndexedAttentionAttentionBatch<'_>) -> HipResult<()> {
    let (rows, position, full_capacity, capacity, lds) = admit(gpu, p, qsa_long_fa_lds_bytes)?;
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
    let (rows, position, full_capacity, capacity, lds) = admit(gpu, p, qsa_long_fa_lds_bytes)?;
    let vis_words = qsa_long_fa_vis_words(p.capacity);
    if entries.buf.size() < rows as usize * vis_words * 4 || counts.buf.size() < rows as usize * 4 {
        return Err(wrong("visit dump extent"));
    }
    gpu.ensure_kernel_public(
        MODULE,
        QSA_LONG_FA_GFX1201_SRC,
        QSA_LONG_FA_VISITS_LAB_SYMBOL,
    )?;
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

/// Standalone forced launch of the paired union engine (module docs) for `p`: `p.selected` holds the
/// `[rows, capacity]` i32 canonical selector rows, `p.output` receives the gated F32 attention of every row.
pub fn attend_long_pair(gpu: &mut Gpu, p: &IndexedAttentionAttentionBatch<'_>) -> HipResult<()> {
    let (rows, position, full_capacity, capacity, lds) = admit(gpu, p, qsa_long_fa_pair_lds_bytes)?;
    gpu.ensure_kernel_public(MODULE, QSA_LONG_FA_GFX1201_SRC, QSA_LONG_FA_PAIR_SYMBOL)?;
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
        QSA_LONG_FA_PAIR_SYMBOL,
        [(rows as u32).div_ceil(2), KV_HEADS as u32, 1],
        [128, 1, 1],
        lds,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings::NONE,
    )
}

/// Lab: the pair engine's own union lists. `entries` is `ceil(rows / 2) x qsa_long_fa_pair_vis_words(capacity)`
/// u32 (`block << 8 | maskB << 4 | maskA`; phase I = the blocks of the even row ascending, phase II = the blocks of
/// the odd row that the even row lacks, ascending, each phase zero-padded to a multiple of four), `counts` is
/// `ceil(rows / 2) x 2` i32 (`na`, `nb`).
pub fn attend_long_pair_visits_lab(
    gpu: &mut Gpu,
    p: &IndexedAttentionAttentionBatch<'_>,
    entries: &GpuTensor,
    counts: &GpuTensor,
) -> HipResult<()> {
    let (rows, position, full_capacity, capacity, lds) = admit(gpu, p, qsa_long_fa_pair_lds_bytes)?;
    let pairs = (rows as usize).div_ceil(2);
    let vis_words = qsa_long_fa_pair_vis_words(p.capacity);
    if entries.buf.size() < pairs * vis_words * 4 || counts.buf.size() < pairs * 8 {
        return Err(wrong("pair visit dump extent"));
    }
    gpu.ensure_kernel_public(
        MODULE,
        QSA_LONG_FA_GFX1201_SRC,
        QSA_LONG_FA_PAIR_VISITS_LAB_SYMBOL,
    )?;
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
        QSA_LONG_FA_PAIR_VISITS_LAB_SYMBOL,
        [pairs as u32, 1, 1],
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

    #[test]
    fn pair_lds_budget_fits_the_production_contexts() {
        let a = qsa_long_fa_pair_lds_bytes(18432, 2051).unwrap();
        let b = qsa_long_fa_pair_lds_bytes(131072, 2051).unwrap();
        assert!(a <= QSA_LONG_FA_LDS_LIMIT && b <= QSA_LONG_FA_LDS_LIMIT);
        assert_eq!(qsa_long_fa_pair_vis_words(2051), 1032);
        assert!(qsa_long_fa_pair_lds_bytes(1 << 20, 2051).is_none());
    }
}
