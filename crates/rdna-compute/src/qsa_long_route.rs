// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Route of the Qwen4 35B long-prompt QSA selector on gfx1201.
//!
//! A QSA layer whose context is past the selection budget ranks every pooled block for
//! every prompt row. [`indexed_attention_select_routed`] sends that call to
//! [`select_long`](crate::qsa_long_select::select_long) (the tiled exact scorer in front of the
//! exact filter trio) where [`qsa_long_select_admission`] admits the shape, and to the
//! incumbent selector otherwise. The two write the same ordered ids, tail, `-1` fill and
//! final-row mirror byte for byte, so the route never changes a logit; it is a speed route.
//!
//! The lab arm (`developer.qwen4_qsa_long_arm`, [`QsaLongArm`]) picks which long-prompt
//! operators a call may take. Unset, the default policy takes the selector on the qualified
//! shape and the incumbent everywhere else. The attention operators are not part of this
//! build, so the `attend` and `both` arms decline to the incumbent route.
//!
//! Every decline falls back to the incumbent and is logged once per process and reason. A
//! decline that only says "this call is not a long-prompt call on the 35B geometry" stays
//! silent under the default policy (it is the ordinary case of every other model and every
//! short prompt) and is logged when the arm was requested explicitly.

use std::sync::atomic::{AtomicU32, Ordering};

use hip_bridge::HipResult;

use crate::feature_flags::QsaLongArm;
use crate::qsa_dense_fa::{qsa_selection_is_dense, QSA_DENSE_FA_MIN_ROWS};
use crate::qsa_long_select::{qsa_long_select_decline, select_long};
use crate::tensor_ops::{
    indexed_attention_select_batch_mirrored, qsa_long_trio_plan, IndexedAttentionAttentionBatch,
    IndexedAttentionSelectBatch, QsaKvFormat,
};
use crate::{Gpu, GpuTensor};

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
/// The 35B selection budget: 512 blocks of 4 tokens, 3 tail tokens and one spare word.
const BUDGET_BLOCKS: usize = 512;
const COMPRESS: usize = 4;
const CAPACITY: usize = 2051;

/// Why a call keeps the incumbent route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaLongDecline {
    /// Not exact gfx1201.
    Arch,
    /// The arm does not take the selector (`incumbent`, or `attend` alone).
    Arm,
    /// The arm needs the long-prompt attention operator, which this build does not have.
    AttentionUnavailable,
    /// Not the 35B QSA geometry (fp8 KV, 16 / 2 heads of 256, budget 512 blocks of 4, 2051 ids).
    Geometry,
    /// Every row selects the whole prefix (dense route), so there is nothing to rank.
    Dense,
    /// Fewer rows than a prefill chunk.
    Rows,
    /// The selector itself refuses the call (recording, capture, alignment, dtype, geometry).
    Select(&'static str),
    /// One score row does not fit the selector scratch.
    Scratch,
}

impl QsaLongDecline {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Arch => "not exact gfx1201",
            Self::Arm => "the lab arm does not take the selector",
            Self::AttentionUnavailable => "the arm needs the long-prompt attention, not built",
            Self::Geometry => "not the 35B QSA geometry",
            Self::Dense => "the selection is the whole prefix (dense route)",
            Self::Rows => "fewer rows than a prefill chunk",
            Self::Select(why) => why,
            Self::Scratch => "a score row does not fit the selector scratch",
        }
    }

    /// Declines that only mean "an ordinary call": silent unless the arm was requested.
    fn ordinary(self) -> bool {
        matches!(
            self,
            Self::Arch | Self::Geometry | Self::Dense | Self::Rows
        )
    }

    fn bit(self) -> u32 {
        1 << match self {
            Self::Arch => 0,
            Self::Arm => 1,
            Self::AttentionUnavailable => 2,
            Self::Geometry => 3,
            Self::Dense => 4,
            Self::Rows => 5,
            Self::Select(_) => 6,
            Self::Scratch => 7,
        }
    }
}

/// Everything admission reads, so the decision is a pure function.
#[derive(Clone, Copy, Debug)]
pub struct QsaLongShape {
    pub gfx1201: bool,
    /// `None` is the default policy.
    pub arm: Option<QsaLongArm>,
    pub format: QsaKvFormat,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rows: usize,
    pub position_start: usize,
    pub budget_blocks: usize,
    pub compress: usize,
    pub capacity: usize,
    /// [`qsa_long_select_decline`] of the select call.
    pub select_decline: Option<&'static str>,
    /// The score row plan of the call fits the selector scratch.
    pub scratch_fits: bool,
}

/// Whether the long-prompt selector takes the call (`Ok`) or why the incumbent does.
pub fn qsa_long_select_admission(s: &QsaLongShape) -> Result<(), QsaLongDecline> {
    if !s.gfx1201 {
        return Err(QsaLongDecline::Arch);
    }
    match s.arm {
        None | Some(QsaLongArm::Select) => {}
        Some(QsaLongArm::Incumbent) => return Err(QsaLongDecline::Arm),
        Some(QsaLongArm::Attend | QsaLongArm::Both) => {
            return Err(QsaLongDecline::AttentionUnavailable)
        }
    }
    if s.format != QsaKvFormat::Fp8
        || (s.n_heads, s.n_kv_heads, s.head_dim) != (HEADS, KV_HEADS, HEAD_DIM)
        || (s.budget_blocks, s.compress, s.capacity) != (BUDGET_BLOCKS, COMPRESS, CAPACITY)
    {
        return Err(QsaLongDecline::Geometry);
    }
    if qsa_selection_is_dense(
        s.position_start,
        s.rows,
        s.budget_blocks,
        s.compress,
        s.capacity,
    ) {
        return Err(QsaLongDecline::Dense);
    }
    if s.rows < QSA_DENSE_FA_MIN_ROWS {
        return Err(QsaLongDecline::Rows);
    }
    if let Some(why) = s.select_decline {
        return Err(QsaLongDecline::Select(why));
    }
    if !s.scratch_fits {
        return Err(QsaLongDecline::Scratch);
    }
    Ok(())
}

fn shape_of(
    gpu: &Gpu,
    select: &IndexedAttentionSelectBatch<'_>,
    attention: &IndexedAttentionAttentionBatch<'_>,
) -> QsaLongShape {
    QsaLongShape {
        gfx1201: gpu.arch_caps.is_gfx1201(),
        arm: gpu.flags.qwen4_qsa_long_arm,
        format: attention.format,
        n_heads: attention.n_heads,
        n_kv_heads: attention.n_kv_heads,
        head_dim: attention.head_dim,
        rows: select.rows,
        position_start: select.position_start,
        budget_blocks: select.budget_blocks,
        compress: select.compress,
        capacity: select.capacity,
        select_decline: qsa_long_select_decline(gpu, select),
        scratch_fits: qsa_long_trio_plan(select.block_count.max(1), select.rows).is_ok(),
    }
}

/// [`qsa_long_select_admission`] of a live call (the lab arm read from `gpu.flags`).
pub fn qsa_long_select_admits(
    gpu: &Gpu,
    select: &IndexedAttentionSelectBatch<'_>,
    attention: &IndexedAttentionAttentionBatch<'_>,
) -> Result<(), QsaLongDecline> {
    qsa_long_select_admission(&shape_of(gpu, select, attention))
}

/// Bit per decline reason already logged, plus one bit for "selector route active".
static LOGGED: AtomicU32 = AtomicU32::new(0);
const ACTIVE_BIT: u32 = 1 << 31;

fn first_time(bit: u32) -> bool {
    LOGGED.fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// Select the ordered block ids of `select` (final row also into `mirror`) with the
/// long-prompt selector where [`qsa_long_select_admission`] admits the call, else with the
/// incumbent selector. `attention` is the same layer call's attention batch (its geometry
/// qualifies the shape). Returns whether `mirror` was written, as
/// [`indexed_attention_select_batch_mirrored`] does.
pub fn indexed_attention_select_routed(
    gpu: &mut Gpu,
    select: &IndexedAttentionSelectBatch<'_>,
    attention: &IndexedAttentionAttentionBatch<'_>,
    mirror: &GpuTensor,
) -> HipResult<bool> {
    let shape = shape_of(gpu, select, attention);
    match qsa_long_select_admission(&shape) {
        Ok(()) => {
            if first_time(ACTIVE_BIT) {
                eprintln!(
                    "[qsa-long] selector arm {}: tiled exact scorer + exact filter trio",
                    shape.arm.map_or("default", QsaLongArm::name)
                );
            }
            select_long(gpu, select, Some(mirror))
        }
        Err(decline) => {
            if (shape.arm.is_some() || !decline.ordinary()) && first_time(decline.bit()) {
                eprintln!(
                    "[qsa-long] incumbent route (arm {}): {}",
                    shape.arm.map_or("default", QsaLongArm::name),
                    decline.reason()
                );
            }
            indexed_attention_select_batch_mirrored(gpu, select, mirror)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qualified() -> QsaLongShape {
        QsaLongShape {
            gfx1201: true,
            arm: None,
            format: QsaKvFormat::Fp8,
            n_heads: HEADS,
            n_kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rows: 4096,
            position_start: 4096,
            budget_blocks: BUDGET_BLOCKS,
            compress: COMPRESS,
            capacity: CAPACITY,
            select_decline: None,
            scratch_fits: true,
        }
    }

    fn declines(edit: impl FnOnce(&mut QsaLongShape)) -> Option<QsaLongDecline> {
        let mut s = qualified();
        edit(&mut s);
        qsa_long_select_admission(&s).err()
    }

    #[test]
    fn qualified_shape_takes_the_selector_by_default_and_on_the_select_arm() {
        assert_eq!(declines(|_| {}), None);
        assert_eq!(declines(|s| s.arm = Some(QsaLongArm::Select)), None);
    }

    #[test]
    fn arms_that_do_not_take_the_selector_decline() {
        assert_eq!(
            declines(|s| s.arm = Some(QsaLongArm::Incumbent)),
            Some(QsaLongDecline::Arm)
        );
        for arm in [QsaLongArm::Attend, QsaLongArm::Both] {
            assert_eq!(
                declines(|s| s.arm = Some(arm)),
                Some(QsaLongDecline::AttentionUnavailable)
            );
        }
    }

    #[test]
    fn each_condition_of_the_qualified_shape_declines_alone() {
        assert_eq!(declines(|s| s.gfx1201 = false), Some(QsaLongDecline::Arch));
        assert_eq!(
            declines(|s| s.format = QsaKvFormat::Q8),
            Some(QsaLongDecline::Geometry)
        );
        assert_eq!(
            declines(|s| s.n_heads = 8),
            Some(QsaLongDecline::Geometry)
        );
        assert_eq!(
            declines(|s| s.budget_blocks = 256),
            Some(QsaLongDecline::Geometry)
        );
        assert_eq!(
            declines(|s| s.capacity = 2052),
            Some(QsaLongDecline::Geometry)
        );
        assert_eq!(
            declines(|s| s.compress = 8),
            Some(QsaLongDecline::Geometry)
        );
        assert_eq!(
            declines(|s| {
                s.position_start = 0;
                s.rows = 2048;
            }),
            Some(QsaLongDecline::Dense)
        );
        assert_eq!(
            declines(|s| s.rows = QSA_DENSE_FA_MIN_ROWS - 1),
            Some(QsaLongDecline::Rows)
        );
        assert_eq!(
            declines(|s| s.select_decline = Some("query rows are not 16-byte aligned")),
            Some(QsaLongDecline::Select("query rows are not 16-byte aligned"))
        );
        assert_eq!(
            declines(|s| s.scratch_fits = false),
            Some(QsaLongDecline::Scratch)
        );
    }

    #[test]
    fn the_dense_boundary_is_the_selection_capacity() {
        // 2051 tokens select everything; 2052 drops a block and ranks.
        assert_eq!(
            declines(|s| {
                s.position_start = 0;
                s.rows = 2051;
            }),
            Some(QsaLongDecline::Dense)
        );
        assert_eq!(
            declines(|s| {
                s.position_start = 0;
                s.rows = 2052;
            }),
            None
        );
    }

    #[test]
    fn ordinary_declines_are_the_quiet_ones() {
        for d in [
            QsaLongDecline::Arch,
            QsaLongDecline::Geometry,
            QsaLongDecline::Dense,
            QsaLongDecline::Rows,
        ] {
            assert!(d.ordinary(), "{d:?}");
        }
        for d in [
            QsaLongDecline::Arm,
            QsaLongDecline::AttentionUnavailable,
            QsaLongDecline::Select("x"),
            QsaLongDecline::Scratch,
        ] {
            assert!(!d.ordinary(), "{d:?}");
        }
    }

    #[test]
    fn every_reason_has_its_own_log_bit() {
        let all = [
            QsaLongDecline::Arch,
            QsaLongDecline::Arm,
            QsaLongDecline::AttentionUnavailable,
            QsaLongDecline::Geometry,
            QsaLongDecline::Dense,
            QsaLongDecline::Rows,
            QsaLongDecline::Select("x"),
            QsaLongDecline::Scratch,
        ];
        let mut seen = 0u32;
        for d in all {
            assert_eq!(seen & d.bit(), 0, "{d:?}");
            seen |= d.bit();
        }
        assert_eq!(seen & ACTIVE_BIT, 0);
    }
}
