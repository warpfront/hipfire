// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Route of the Qwen4 35B long-prompt QSA selector and attention on gfx1201.
//!
//! A QSA layer whose context is past the selection budget ranks every pooled block for
//! every prompt row. [`indexed_attention_select_routed`] sends that call to one of three
//! selector arms where [`qsa_long_select_admission`] admits the shape, and to the incumbent
//! selector otherwise:
//!
//! * `select` ([`select_long`]): the tiled exact scorer in front of the exact filter trio. The
//!   ordered ids, tail, `-1` fill and final-row mirror are the incumbent's bytes, so the arm never
//!   changes a logit.
//! * `select-set` ([`select_long_set`]): the tiled exact scorer, then the set-emit rank stage. Each
//!   row is the incumbent's exact selected set in ascending token id (the order inside a row
//!   differs, which can change the gathered attention's summation order); the final row and the
//!   mirror are the incumbent's bytes again.
//! * `select-set-pair`: the `select-set` selector, and [`indexed_attention_attend_routed`] then runs
//!   the paired-union selected-set FP8 FlashAttention ([`attend_long_pair`]) over those rows in
//!   place of the incumbent's gathered attention. That attention reads every row as a set (its
//!   output does not depend on the order of the ids in a row) but is not the incumbent's
//!   arithmetic (E4M3 queries, F16 values), so the arm is not exact. The arm is taken only where
//!   the selector route took the call (which declines recording and graph capture, so a recorded or
//!   captured program never reaches the attention) and [`qsa_long_pair_decline`] admits the
//!   attention batch; any decline keeps the whole incumbent route.
//!
//! The lab arm (`developer.qwen4_qsa_long_arm`, [`QsaLongArm`]) picks which long-prompt
//! operators a call may take. Unset, the default policy takes [`QSA_LONG_DEFAULT_ARM`] on the
//! qualified shape and the incumbent everywhere else. The `attend` and `both` arms are reserved
//! spellings with no operator behind them and decline to the incumbent route.
//!
//! Every decline falls back to the incumbent and is logged once per process and reason. A
//! decline that only says "this call is not a long-prompt call on the 35B geometry" stays
//! silent under the default policy (it is the ordinary case of every other model and every
//! short prompt) and is logged when the arm was requested explicitly.

use std::sync::atomic::{AtomicU32, Ordering};

use hip_bridge::HipResult;

use crate::feature_flags::QsaLongArm;
use crate::qsa_dense_fa::{qsa_selection_is_dense, QSA_DENSE_FA_MIN_ROWS};
use crate::qsa_long_fa::{attend_long_pair, qsa_long_pair_decline};
use crate::qsa_long_select::{
    qsa_long_select_decline, qsa_long_set_select_decline, qsa_long_set_select_group_launches,
    select_long, select_long_set,
};
use crate::tensor_ops::{
    indexed_attention_attention_batch_with_arena, indexed_attention_select_batch_mirrored,
    qsa_long_trio_plan, IndexedAttentionAttentionBatch, IndexedAttentionSelectBatch,
    QsaF16ArenaRef, QsaKvFormat,
};
use crate::{Gpu, GpuTensor};

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
/// The 35B selection budget: 512 blocks of 4 tokens, 3 tail tokens and one spare word.
const BUDGET_BLOCKS: usize = 512;
const COMPRESS: usize = 4;
const CAPACITY: usize = 2051;

/// The arm an unset `developer.qwen4_qsa_long_arm` takes on the qualified shape: `select-set-pair`.
/// It is not the incumbent's arithmetic (the selected sets are the incumbent's, the attention is the
/// paired-union FP8 FlashAttention), and its added BF16 KL against `select` is negative on the 18K
/// code and WikiText-2 references. `select` (the exact arm) and `select-set` stay selectable.
pub const QSA_LONG_DEFAULT_ARM: QsaLongArm = QsaLongArm::SelectSetPair;

/// Why a call keeps the incumbent route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaLongDecline {
    /// Not exact gfx1201.
    Arch,
    /// The arm does not take the selector (`incumbent`).
    Arm,
    /// The arm names a long-prompt attention operator that does not exist (`attend`, `both`).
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
    /// The pair attention refuses the attention batch (operand extents, dtype, LDS, geometry).
    Attend(&'static str),
}

impl QsaLongDecline {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Arch => "not exact gfx1201",
            Self::Arm => "the lab arm does not take the selector",
            Self::AttentionUnavailable => "the arm names no long-prompt operator that exists",
            Self::Geometry => "not the 35B QSA geometry",
            Self::Dense => "the selection is the whole prefix (dense route)",
            Self::Rows => "fewer rows than a prefill chunk",
            Self::Select(why) => why,
            Self::Scratch => "a score row does not fit the selector scratch",
            Self::Attend(why) => why,
        }
    }

    /// Declines that only mean "an ordinary call": silent unless the arm was requested.
    fn ordinary(self) -> bool {
        matches!(self, Self::Arch | Self::Geometry | Self::Dense | Self::Rows)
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
            Self::Attend(_) => 8,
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
    /// The selector decline of the arm's entry ([`qsa_long_select_decline`] for `select`,
    /// [`qsa_long_set_select_decline`] for `select-set` and `select-set-pair`).
    pub select_decline: Option<&'static str>,
    /// The score row plan of the arm's entry fits the selector scratch.
    pub scratch_fits: bool,
    /// The pair attention decline of the call's attention batch ([`qsa_long_pair_decline`]); read
    /// only by `select-set-pair`.
    pub attend_decline: Option<&'static str>,
}

/// The arm an `arm` flag value resolves to (`None` is [`QSA_LONG_DEFAULT_ARM`]).
pub fn qsa_long_effective_arm(arm: Option<QsaLongArm>) -> QsaLongArm {
    arm.unwrap_or(QSA_LONG_DEFAULT_ARM)
}

/// The arm that takes the call (`Ok`: `Select`, `SelectSet` or `SelectSetPair`) or why the incumbent does.
pub fn qsa_long_select_admission(s: &QsaLongShape) -> Result<QsaLongArm, QsaLongDecline> {
    if !s.gfx1201 {
        return Err(QsaLongDecline::Arch);
    }
    let arm = qsa_long_effective_arm(s.arm);
    match arm {
        QsaLongArm::Select | QsaLongArm::SelectSet | QsaLongArm::SelectSetPair => {}
        QsaLongArm::Incumbent => return Err(QsaLongDecline::Arm),
        QsaLongArm::Attend | QsaLongArm::Both => return Err(QsaLongDecline::AttentionUnavailable),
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
    if arm == QsaLongArm::SelectSetPair {
        if let Some(why) = s.attend_decline {
            return Err(QsaLongDecline::Attend(why));
        }
    }
    Ok(arm)
}

fn shape_of(
    gpu: &Gpu,
    select: &IndexedAttentionSelectBatch<'_>,
    attention: &IndexedAttentionAttentionBatch<'_>,
) -> QsaLongShape {
    let arm = gpu.flags.qwen4_qsa_long_arm;
    let pair = qsa_long_effective_arm(arm) == QsaLongArm::SelectSetPair;
    let set = pair || qsa_long_effective_arm(arm) == QsaLongArm::SelectSet;
    QsaLongShape {
        gfx1201: gpu.arch_caps.is_gfx1201(),
        arm,
        format: attention.format,
        n_heads: attention.n_heads,
        n_kv_heads: attention.n_kv_heads,
        head_dim: attention.head_dim,
        rows: select.rows,
        position_start: select.position_start,
        budget_blocks: select.budget_blocks,
        compress: select.compress,
        capacity: select.capacity,
        select_decline: if set {
            qsa_long_set_select_decline(gpu, select)
        } else {
            qsa_long_select_decline(gpu, select)
        },
        scratch_fits: if set {
            qsa_long_set_select_group_launches(select.rows, select.block_count).is_ok()
        } else {
            qsa_long_trio_plan(select.block_count.max(1), select.rows).is_ok()
        },
        attend_decline: if pair {
            qsa_long_pair_decline(gpu, attention)
        } else {
            None
        },
    }
}

/// [`qsa_long_select_admission`] of a live call (the lab arm read from `gpu.flags`).
pub fn qsa_long_select_admits(
    gpu: &Gpu,
    select: &IndexedAttentionSelectBatch<'_>,
    attention: &IndexedAttentionAttentionBatch<'_>,
) -> Result<QsaLongArm, QsaLongDecline> {
    qsa_long_select_admission(&shape_of(gpu, select, attention))
}

/// Bit per decline reason already logged, plus one bit for "selector route active".
static LOGGED: AtomicU32 = AtomicU32::new(0);
const ACTIVE_BIT: u32 = 1 << 31;

fn first_time(bit: u32) -> bool {
    LOGGED.fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// What [`indexed_attention_select_routed`] did, for the attention stage of the same layer call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaLongSelected {
    /// `mirror` was written, as [`indexed_attention_select_batch_mirrored`] reports.
    pub mirror_written: bool,
    /// The rows are set-emit rows and the call is admitted to the pair attention
    /// ([`indexed_attention_attend_routed`] runs it).
    pub pair_attention: bool,
}

/// Select the block ids of `select` (final row also into `mirror`) with the long-prompt
/// selector arm [`qsa_long_select_admission`] admits, else with the incumbent selector.
/// `attention` is the same layer call's attention batch (its geometry qualifies the shape). The
/// persistent final row and `mirror` are the incumbent's bytes on every arm.
pub fn indexed_attention_select_routed(
    gpu: &mut Gpu,
    select: &IndexedAttentionSelectBatch<'_>,
    attention: &IndexedAttentionAttentionBatch<'_>,
    mirror: &GpuTensor,
) -> HipResult<QsaLongSelected> {
    let shape = shape_of(gpu, select, attention);
    match qsa_long_select_admission(&shape) {
        Ok(arm) => {
            if first_time(ACTIVE_BIT) {
                eprintln!(
                    "[qsa-long] selector arm {}: tiled exact scorer + {}",
                    arm.name(),
                    match arm {
                        QsaLongArm::Select => "exact filter trio",
                        QsaLongArm::SelectSet => "set-emit rank stage (final row ordered)",
                        _ => "set-emit rank stage (final row ordered), paired-union FP8 attention",
                    }
                );
            }
            let mirror_written = if arm == QsaLongArm::Select {
                select_long(gpu, select, Some(mirror))?
            } else {
                select_long_set(gpu, select, Some(mirror))?
            };
            Ok(QsaLongSelected {
                mirror_written,
                pair_attention: arm == QsaLongArm::SelectSetPair,
            })
        }
        Err(decline) => {
            if (shape.arm.is_some() || !decline.ordinary()) && first_time(decline.bit()) {
                eprintln!(
                    "[qsa-long] incumbent route (arm {}): {}",
                    shape.arm.map_or("default", QsaLongArm::name),
                    decline.reason()
                );
            }
            Ok(QsaLongSelected {
                mirror_written: indexed_attention_select_batch_mirrored(gpu, select, mirror)?,
                pair_attention: false,
            })
        }
    }
}

/// The attention of a QSA prefill chunk: the paired-union selected-set FP8 FlashAttention where
/// [`indexed_attention_select_routed`] admitted it for this call's selection
/// ([`QsaLongSelected::pair_attention`]), else the incumbent gathered attention.
pub fn indexed_attention_attend_routed(
    gpu: &mut Gpu,
    attention: &IndexedAttentionAttentionBatch<'_>,
    arena: Option<&QsaF16ArenaRef<'_>>,
    pair_attention: bool,
) -> HipResult<()> {
    if pair_attention {
        attend_long_pair(gpu, attention)
    } else {
        indexed_attention_attention_batch_with_arena(gpu, attention, arena)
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
            attend_decline: None,
        }
    }

    fn admission(edit: impl FnOnce(&mut QsaLongShape)) -> Result<QsaLongArm, QsaLongDecline> {
        let mut s = qualified();
        edit(&mut s);
        qsa_long_select_admission(&s)
    }

    fn declines(edit: impl FnOnce(&mut QsaLongShape)) -> Option<QsaLongDecline> {
        admission(edit).err()
    }

    #[test]
    fn qualified_shape_takes_the_default_arm_and_each_selector_arm() {
        assert_eq!(admission(|_| {}), Ok(QSA_LONG_DEFAULT_ARM));
        assert_eq!(
            admission(|s| s.arm = Some(QsaLongArm::Select)),
            Ok(QsaLongArm::Select)
        );
        assert_eq!(
            admission(|s| s.arm = Some(QsaLongArm::SelectSet)),
            Ok(QsaLongArm::SelectSet)
        );
        assert_eq!(
            admission(|s| s.arm = Some(QsaLongArm::SelectSetPair)),
            Ok(QsaLongArm::SelectSetPair)
        );
    }

    #[test]
    fn only_the_pair_arm_reads_the_attention_decline() {
        for arm in [Some(QsaLongArm::Select), Some(QsaLongArm::SelectSet)] {
            assert!(
                admission(|s| {
                    s.arm = arm;
                    s.attend_decline = Some("operand extent");
                })
                .is_ok(),
                "{arm:?}"
            );
        }
        for arm in [None, Some(QsaLongArm::SelectSetPair)] {
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.attend_decline = Some("operand extent");
                }),
                Some(QsaLongDecline::Attend("operand extent"))
            );
        }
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
        for arm in [
            None,
            Some(QsaLongArm::Select),
            Some(QsaLongArm::SelectSet),
            Some(QsaLongArm::SelectSetPair),
        ] {
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.gfx1201 = false;
                }),
                Some(QsaLongDecline::Arch)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.format = QsaKvFormat::Q8;
                }),
                Some(QsaLongDecline::Geometry)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.n_heads = 8;
                }),
                Some(QsaLongDecline::Geometry)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.budget_blocks = 256;
                }),
                Some(QsaLongDecline::Geometry)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.capacity = 2052;
                }),
                Some(QsaLongDecline::Geometry)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.compress = 8;
                }),
                Some(QsaLongDecline::Geometry)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.position_start = 0;
                    s.rows = 2048;
                }),
                Some(QsaLongDecline::Dense)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.rows = QSA_DENSE_FA_MIN_ROWS - 1;
                }),
                Some(QsaLongDecline::Rows)
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.select_decline = Some("query rows are not 16-byte aligned");
                }),
                Some(QsaLongDecline::Select("query rows are not 16-byte aligned"))
            );
            assert_eq!(
                declines(|s| {
                    s.arm = arm;
                    s.scratch_fits = false;
                }),
                Some(QsaLongDecline::Scratch)
            );
        }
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
            QsaLongDecline::Attend("x"),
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
            QsaLongDecline::Attend("x"),
        ];
        let mut seen = 0u32;
        for d in all {
            assert_eq!(seen & d.bit(), 0, "{d:?}");
            seen |= d.bit();
        }
        assert_eq!(seen & ACTIVE_BIT, 0);
    }

    #[test]
    fn arm_spellings_round_trip() {
        for arm in [
            QsaLongArm::Incumbent,
            QsaLongArm::Select,
            QsaLongArm::SelectSet,
            QsaLongArm::SelectSetPair,
            QsaLongArm::Attend,
            QsaLongArm::Both,
        ] {
            assert_eq!(QsaLongArm::parse(arm.name()), Some(arm));
        }
        assert_eq!(QsaLongArm::parse("set"), None);
    }
}
