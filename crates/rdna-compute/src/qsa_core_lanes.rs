// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Multi-lane QSA decode core (fn-lanes, exact gfx1201, fp8 K/V): the four
//! launches of one lane's QSA Core phase (decode prologue, incremental pool,
//! fused select with the persistent-selection mirror, per-head attention) for
//! 2..=[`QSA_CORE_LANES_MAX`] lanes as ONE launch per kernel
//! (`kernels/src/qsa_lanes.gfx1201.hip`, concatenated onto the incumbent
//! `tensor_ops.hip` translation unit like `gdn_lanes.hip`). Each lane's blocks
//! run the incumbent device templates on the lane's own state pointers, its
//! own position and its own 1..=8 rows, so every output and state byte equals
//! the per-lane launches'.
//!
//! This is a child module of `tensor_ops`: it reuses the singleton launchers'
//! private validators and route predicates, so the admission below shares ONE
//! definition of "which kernel would the per-lane call take" with the
//! per-lane path. Every shape, route and flag refusal happens in
//! [`qsa_core_lanes`] before anything launches: `Ok(None)` means the set does
//! not take this route (nothing launched; run the lanes one by one), so a
//! caller that must act exactly once before the launch (the interpreter's
//! per-step hooks) does so only when a plan comes back.

use super::{
    blocks, check_qsa_format, checked_i32, checked_u32, indexed_attention_select_batch_mirrored,
    qsa_attention_selected_at, qsa_bf16_split_route, qsa_decode_attention_policy_for_row,
    qsa_decode_per_head_parallel, qsa_decode_rows_admitted, qsa_decode_splitk_eager,
    qsa_decode_splitk_fp8_lds_bytes, qsa_select_batch_validate, qsa_select_pm_fits,
    select_forced_serial, IndexedAttentionAttentionBatch, IndexedAttentionDecodePrologue,
    IndexedAttentionPoolRope, IndexedAttentionSelectBatch, QsaDecodeAttentionPolicy, QsaKvFormat,
    QsaPositionBinding, QSA_SELECT_BATCHED_STATIC_LDS_BYTES, QSA_SELECT_DYNAMIC_LDS_LIMIT_BYTES,
    QSA_SELECT_PARALLEL_THREADS, QWEN4_QSA_SELECT_EXACT,
};
use crate::exactness_toolchain::{
    ExactnessToolchain, QualifiedInputs, QualifiedToolchain, HIP_7_16_26385, HIP_7_17_26434,
    HIP_7_2_26015, HIP_7_2_53211,
};
use crate::{DType, Gpu, GpuTensor};
use hip_bridge::{HipError, HipResult, KernargBlob};

/// `hipcc --version` first line of ROCm 7.2.1 build `671d39a71e` (HIP 7.2.53211, AMD clang 22).
const HIP_7_2_53211_671D: &str = "HIP version: 7.2.53211-671d39a71e";

/// Qualified gfx1201 toolchains whose compiled `qsa_lanes_splitk_fp8` kernels passed the
/// byte-exact `qsa_lanes_oracle --heads 16 --fuse` (and `--long-split`) gate against the
/// per-lane `qsa_decode_splitk_partial_fp8` + `qsa_decode_splitk_combine_lds_f32` singletons.
///
/// Unlike the per-head lane kernels (`qsa_lanes.gfx1201.hip`), the group-8 split-K lane kernels
/// repeat the attention arithmetic rather than calling a shared device template, so bit identity
/// depends on the compiler and its compile inputs. Unlisted toolchains or non-default flags fall
/// back to the per-lane singleton path.
const QSA_SPLITK_FP8_GFX1201_TOOLCHAINS: &[QualifiedToolchain] = &[
    QualifiedToolchain {
        version: HIP_7_16_26385,
        inputs: QualifiedInputs::Digests(&[
            "6375d8240fbb8b375749ffc72e4a19b03427088505773b6bfca58257f816f986",
        ]),
        objects: &[],
    },
    QualifiedToolchain {
        version: HIP_7_17_26434,
        inputs: QualifiedInputs::Digests(&[
            "454f5820038d5b9aba1443f32d631f950a58465140a5d968aec388eac084a668",
        ]),
        objects: &[],
    },
    QualifiedToolchain {
        version: HIP_7_2_26015,
        inputs: QualifiedInputs::Digests(&[
            "b4009c6baf31c051d699902a3b31ddd06ac6236bf8c9609b13a83e8972cdddc6",
        ]),
        objects: &[],
    },
    QualifiedToolchain {
        version: HIP_7_2_53211,
        inputs: QualifiedInputs::Digests(&[
            "99951832d9cb6caf3ec52210fb7d34b90a23dc7f4b32752442cae7e74d0085f1",
        ]),
        objects: &[],
    },
    QualifiedToolchain {
        version: HIP_7_2_53211_671D,
        inputs: QualifiedInputs::Digests(&[
            "8a377d11bae117a25ff42db4ae20ad460018bf6e98fa6041a5d841adb1ac6b17",
        ]),
        objects: &[],
    },
];

fn qsa_splitk_fp8_toolchain_admitted_identity(toolchain: &ExactnessToolchain) -> bool {
    toolchain
        .admitted_by(QSA_SPLITK_FP8_GFX1201_TOOLCHAINS)
        .is_ok()
}

fn qsa_splitk_fp8_toolchain_admitted(gpu: &Gpu) -> bool {
    *gpu.qsa_splitk_lanes_toolchain_admitted
        .get_or_init(|| qsa_splitk_fp8_toolchain_admitted_identity(&gpu.exactness_toolchain()))
}

/// `tensor_ops.hip` plus the multi-lane QSA core kernels: the lane kernels
/// inline the same device templates under the same flags, and the
/// `tensor_ops` module's source stays untouched.
pub(crate) const QSA_LANES_SRC: &str = concat!(
    include_str!("../../../kernels/src/mq_fwht256.h"),
    include_str!("../../../kernels/src/rope_yarn.h"),
    include_str!("../../../kernels/src/tensor_ops.hip"),
    include_str!("../../../kernels/src/qsa_lanes.gfx1201.hip")
);

/// Module key of [`QSA_LANES_SRC`].
pub const QSA_LANES_MODULE: &str = "qsa_lanes";
/// The four lane kernel symbols, in launch order.
pub const QSA_LANES_PROLOGUE_SYMBOL: &str = "indexed_attention_decode_prologue_fp8_lanes";
pub const QSA_LANES_POOL_SYMBOL: &str = "indexed_attention_pool_rope_bf16_lanes";
pub const QSA_LANES_SELECT_SYMBOL: &str = "indexed_attention_select_bf16_lanes";
pub const QSA_LANES_ATTENTION_SYMBOL: &str = "indexed_attention_attention_fp8_lanes";

/// [`QSA_LANES_SRC`] plus the fused lane kernels (`qsa_lanes_fuse.gfx1201.hip`): its own
/// module so the unfused module's code object does not change.
pub(crate) const QSA_LANES_FUSE_SRC: &str = concat!(
    include_str!("../../../kernels/src/mq_fwht256.h"),
    include_str!("../../../kernels/src/rope_yarn.h"),
    include_str!("../../../kernels/src/tensor_ops.hip"),
    include_str!("../../../kernels/src/qsa_lanes.gfx1201.hip"),
    include_str!("../../../kernels/src/qsa_lanes_fuse.gfx1201.hip")
);
/// Module key of [`QSA_LANES_FUSE_SRC`].
pub const QSA_LANES_FUSE_MODULE: &str = "qsa_lanes_fuse";
/// Prologue + pool + select as one launch (one row per lane).
pub const QSA_LANES_FUSED_CORE_SYMBOL: &str = "indexed_attention_core_fused_fp8_lanes";
/// Attention + the out-projection's `mq_rotate_x` as one launch.
pub const QSA_LANES_FUSED_ATTENTION_SYMBOL: &str = "indexed_attention_attention_rot_fp8_lanes";

/// `mq_fwht256.h` + `qsa_decode_splitk.hip` + the multi-lane FP8 split-K kernels
/// (`qsa_lanes_splitk_fp8.gfx1201.hip`): its own module so `qsa_decode_splitk`,
/// `qsa_lanes`, and `qsa_lanes_fuse` stay untouched.
pub(crate) const QSA_LANES_SPLITK_FP8_SRC: &str = concat!(
    include_str!("../../../kernels/src/mq_fwht256.h"),
    include_str!("../../../kernels/src/qsa_decode_splitk.hip"),
    include_str!("../../../kernels/src/qsa_lanes_splitk_fp8.gfx1201.hip")
);
/// Module key of [`QSA_LANES_SPLITK_FP8_SRC`].
pub const QSA_LANES_SPLITK_FP8_MODULE: &str = "qsa_lanes_splitk_fp8";
/// Multi-lane FP8 split-K partial (8 query heads per KV head, e.g. Qwen4-35B-A3B).
pub const QSA_LANES_SPLITK_PARTIAL_FP8_SYMBOL: &str = "qsa_decode_splitk_partial_fp8_lanes";
/// Multi-lane FP8 split-K combine + optional `mq_rotate_x`.
pub const QSA_LANES_SPLITK_COMBINE_ROT_F32_SYMBOL: &str = "qsa_decode_splitk_combine_rot_f32_lanes";

/// Most dynamic + static LDS of a fused launch the admission allows (the fused core
/// kernel carries the prologue's and the pool's static LDS next to the select's).
const QSA_FUSE_LDS_MARGIN_BYTES: usize = 16 * 1024;

/// The out-projection the fused attention rotates for: the op that follows the Core
/// group and would run `rotate_x_mq_batched(x, x_rot, k, rows)` on the lanes' outputs.
pub struct QsaOutRotate<'a> {
    /// The out-projection's input (`rows` bank rows of `heads * head_dim` F32).
    pub x: &'a GpuTensor,
    /// Its rotation scratch (F32, at least `rows * heads * head_dim` elements).
    pub x_rot: &'a GpuTensor,
    /// Rows of the out-projection (the bank).
    pub rows: usize,
}

/// Most lanes one [`qsa_core_lanes`] call covers (`QSA_LANES_MAX`).
pub const QSA_CORE_LANES_MAX: usize = 8;
/// Most rows one lane covers (the verify window of the lane steps,
/// `LANE_MAX_ROWS`; the singleton few-row limit).
pub const QSA_CORE_LANE_ROWS: usize = 8;

/// One AR lane's (or verify window's) QSA Core step: the arguments of its
/// per-lane [`super::indexed_attention_decode_prologue`],
/// [`super::indexed_attention_pool_rope_incremental`],
/// [`super::indexed_attention_select_batch_mirrored`] and
/// [`super::indexed_attention_attention_batch_with_arena`] calls, exactly as
/// the interpreter builds them.
pub struct QsaCoreLane<'a> {
    pub prologue: IndexedAttentionDecodePrologue<'a>,
    /// `Some` exactly when the lane's `(position + rows) / compress` is
    /// non-zero (the per-lane path launches the pool then and only then).
    pub pool: Option<IndexedAttentionPoolRope<'a>>,
    pub select: IndexedAttentionSelectBatch<'a>,
    /// The lane's persistent selection (`selected_indices`), the mirror
    /// destination of the select kernel's last row.
    pub persistent_selection: &'a GpuTensor,
    pub attention: IndexedAttentionAttentionBatch<'a>,
}

/// A validated, admitted set of lanes ready for [`QsaCoreLanesPlan::launch`];
/// produced only by [`qsa_core_lanes`]. Plain data: the device pointers are
/// the ones the admitted lanes borrowed, so launch the plan before releasing
/// them.
pub struct QsaCoreLanesPlan {
    shape: Shape,
    table: LaneTable,
}

/// Launch arguments every admitted lane agrees on.
#[derive(Clone, Debug, PartialEq)]
struct Common {
    index_heads: usize,
    index_dim: usize,
    index_kv_width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    budget_blocks: usize,
    compress: usize,
    capacity: usize,
    full_capacity: usize,
    query_row_stride: usize,
    index_q_norm: u64,
    q_norm: u64,
    k_norm: u64,
    yarn: crate::rope::RopeYarn,
}

/// How the admitted lane group executes selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectMode {
    /// Every lane uses the LDS-resident fused selector (`qsa_select_batched<bf16>`).
    LdsFused { select_lds: usize },
    /// At least one lane enters the long-context BF16 split/filter route (`>= 2048` blocks
    /// or LDS above the fused ceiling): prologue/pool and attention stay batched across
    /// lanes while each lane's select takes the incumbent `indexed_attention_select_batch_mirrored`.
    PerLaneSplit,
}

/// How the admitted lane group executes attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttentionMode {
    /// Incumbent per-head parallel FP8 attention (`indexed_attention_attention_fp8_lanes`).
    PerHead { attention_lds: usize },
    /// Group-8 FP8 split-K attention (`qsa_decode_splitk_partial_fp8_lanes` +
    /// `qsa_decode_splitk_combine_rot_f32_lanes`, e.g. Qwen4-35B-A3B 16q / 2kv).
    SplitKFp8 { splits: usize, partial_lds: u32 },
}

/// Shape of an admitted set: the shared arguments plus the per-lane extents
/// that only widen the launch grids.
#[derive(Clone, Debug)]
struct Shape {
    lanes: usize,
    common: Common,
    max_rows: usize,
    /// Pool norm pointer and yarn (shared by every lane that pools).
    pool: Option<(u64, crate::rope::RopeYarn)>,
    /// `grid.x` of the pool launch; 0 when no lane pools.
    pool_grid: usize,
    select: SelectMode,
    attention: AttentionMode,
}

const NPTR: usize = 11;
const NINT: usize = 4;
#[cfg(test)]
const LANE_PTR_FIELDS: [&str; NPTR] = [
    "full_keys",
    "full_values",
    "raw_idx",
    "pooled",
    "sel_persist",
    "index_row",
    "qgate",
    "keys",
    "values",
    "selected",
    "output",
];

/// `#[repr(C)]`-order mirror of `struct QsaLanes` (`qsa_lanes.gfx1201.hip`):
/// eleven pointer arrays, then `pos`, `rows`, `blocks`, `first_block`; unused
/// slots are zero (832 bytes, 8-aligned).
#[derive(Clone, Debug, Default, PartialEq)]
struct LaneTable {
    ptrs: [[u64; QSA_CORE_LANES_MAX]; NPTR],
    ints: [[i32; QSA_CORE_LANES_MAX]; NINT],
}

impl LaneTable {
    /// Append the table as the kernels' by-value `QsaLanes` argument.
    fn push(&self, args: &mut KernargBlob) {
        for field in &self.ptrs {
            for &p in field {
                args.push_u64(p);
            }
        }
        for field in &self.ints {
            for &v in field {
                args.push_i32(v);
            }
        }
    }

    /// Append the compact `struct QsaSplitKLanes` (`qsa_lanes_splitk_fp8.gfx1201.hip`):
    /// `full_keys`, `full_values`, `qgate`, `selected`, `output`, then `pos`, `rows`
    /// (384 bytes, 8-aligned).
    fn push_splitk(&self, args: &mut KernargBlob) {
        for f in [0usize, 1, 6, 9, 10] {
            for &p in &self.ptrs[f] {
                args.push_u64(p);
            }
        }
        for f in [0usize, 1] {
            for &v in &self.ints[f] {
                args.push_i32(v);
            }
        }
    }
}

/// Everything about the device and launch mode the admission weighs before it
/// looks at a single lane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QsaLanesGpuFacts {
    /// `HIPFIRE_QWEN4_QSA_LANES` on an exact gfx1201.
    pub enabled: bool,
    pub recording: bool,
    pub capture: bool,
    /// Developer extent check (`qwen4_qsa_extent_check`): wraps every
    /// singleton launch with its own checks, which the lane launches skip.
    pub extent_check: bool,
    /// The opt-in exact selector (`HIPFIRE_QWEN4_QSA_SELECT_EXACT`) replaces
    /// the fused select kernel the lanes twin.
    pub select_exact: bool,
}

/// Why `lanes` lanes (at least `min_lanes`) cannot take the lane route on this
/// device / launch mode, or `None`.
pub(crate) fn qsa_lanes_gpu_refusal(
    f: &QsaLanesGpuFacts,
    lanes: usize,
    min_lanes: usize,
) -> Option<&'static str> {
    if lanes < min_lanes.max(1) {
        Some("fewer lanes than the route needs")
    } else if lanes > QSA_CORE_LANES_MAX {
        Some("more lanes than the lane table holds")
    } else if !f.enabled {
        Some("HIPFIRE_QWEN4_QSA_LANES is off or the arch is not exact gfx1201")
    } else if f.recording {
        Some("a replay tape is recording")
    } else if f.capture {
        Some("hipGraph capture is active")
    } else if f.extent_check {
        Some("the QSA extent check is on")
    } else if f.select_exact {
        Some("the opt-in exact selector replaces the fused select kernel")
    } else {
        None
    }
}

/// What a lane's pool launch must agree with: the lane's prologue / select
/// scalars and key arenas.
pub(super) struct PoolExpect {
    pub(super) position: usize,
    pub(super) rows: usize,
    pub(super) compress: usize,
    pub(super) blocks: usize,
    pub(super) index_kv_width: usize,
    pub(super) raw_keys: *mut std::ffi::c_void,
    pub(super) pooled: *mut std::ffi::c_void,
    /// Dtype of the raw and pooled index-key arenas (`QsaKvFormat::index_dtype`).
    pub(super) index_dtype: DType,
}

/// Why a lane's pool launch (as the interpreter issues it) is not the one the
/// lane kernels twin, or `None`.
pub(super) fn pool_refusal(
    pool: Option<&IndexedAttentionPoolRope<'_>>,
    expect: &PoolExpect,
) -> Option<&'static str> {
    let PoolExpect {
        position,
        rows,
        compress,
        blocks,
        index_kv_width,
        raw_keys,
        pooled,
        index_dtype,
    } = *expect;
    let Some(p) = pool else {
        return (blocks != 0).then_some("no pool launch for a lane that completes blocks");
    };
    let binding = p.position;
    let Some(QsaPositionBinding {
        position_start,
        rows: binding_rows,
    }) = binding
    else {
        return Some("pool launch without a declared position");
    };
    if p.block_count != blocks
        || position_start != position
        || binding_rows != rows
        || p.compress != compress
        || p.index_dim != index_kv_width
        || p.raw_keys.buf.as_ptr() != raw_keys
        || p.pooled.buf.as_ptr() != pooled
        || p.raw_keys.dtype != index_dtype
        || p.pooled.dtype != index_dtype
        || p.grid_bound < p.block_count
        || p.block_count == 0
        || p.index_dim == 0
        || p.index_dim % 2 != 0
        || p.norm
            .is_none_or(|n| n.dtype != DType::BF16 || n.numel() != p.index_dim)
    {
        return Some("pool launch differs from the lane's prologue/select scalars");
    }
    let raw_elements = p
        .block_count
        .checked_mul(p.compress)
        .and_then(|n| n.checked_mul(p.index_dim));
    let pooled_elements = p.block_count.checked_mul(p.index_dim);
    match (raw_elements, pooled_elements) {
        (Some(raw), Some(pooled)) if p.raw_keys.numel() >= raw && p.pooled.numel() >= pooled => {
            None
        }
        _ => Some("pool extents exceed the key arenas"),
    }
}

/// Half-open byte ranges must be pairwise disjoint.
pub(super) fn disjoint(mut ranges: Vec<(usize, usize)>) -> bool {
    ranges.sort_unstable();
    ranges.windows(2).all(|w| w[0].1 <= w[1].0)
}

pub(super) fn ptr(t: &GpuTensor) -> u64 {
    t.buf.as_ptr() as usize as u64
}

/// Admission of the per-lane QSA Core launches of 2..=[`QSA_CORE_LANES_MAX`]
/// lanes as four launches (see [`QsaCoreLanesPlan::launch`]).
///
/// Refuses (`Ok(None)`: nothing launched, run the lanes one by one) unless the
/// flag is on (`HIPFIRE_QWEN4_QSA_LANES`, exact gfx1201), no replay tape is
/// recording and no hipGraph capture is open, and every lane is an fp8 Full
/// decode / verify window of 1..=8 rows whose per-lane launches would be:
/// the one-launch prologue, the incremental pool, the FUSED parallel select
/// with LDS-resident scores and the persistent mirror (not the PM / split /
/// global-score routes), and the one-row per-head parallel attention for every
/// row. Lanes share the weights and shape, own their state and their scratch
/// rows, and every launch argument agrees with its siblings'.
pub fn qsa_core_lanes(gpu: &Gpu, lanes: &[QsaCoreLane<'_>]) -> HipResult<Option<QsaCoreLanesPlan>> {
    qsa_core_lanes_min(gpu, lanes, 2)
}

/// [`qsa_core_lanes`] admitting `min_lanes..=`[`QSA_CORE_LANES_MAX`] lanes. The
/// interpreter never groups fewer than two (`min_lanes = 2`); the byte oracle
/// runs the kernels with one lane too.
#[doc(hidden)]
pub fn qsa_core_lanes_min(
    gpu: &Gpu,
    lanes: &[QsaCoreLane<'_>],
    min_lanes: usize,
) -> HipResult<Option<QsaCoreLanesPlan>> {
    let facts = QsaLanesGpuFacts {
        enabled: gpu.flags.qwen4_qsa_lanes_enabled() && gpu.arch_caps.is_gfx1201(),
        recording: gpu.replay.is_recording(),
        capture: gpu.graphs.capture_mode,
        extent_check: gpu.flags.qwen4_qsa_extent_check,
        select_exact: *QWEN4_QSA_SELECT_EXACT,
    };
    if qsa_lanes_gpu_refusal(&facts, lanes.len(), min_lanes).is_some() {
        return Ok(None);
    }
    // Admission reads metadata only: a failing validator is the per-lane
    // path's error to raise, so it declines instead.
    Ok(admit(gpu, lanes).unwrap_or(None))
}

fn admit(gpu: &Gpu, lanes: &[QsaCoreLane<'_>]) -> HipResult<Option<QsaCoreLanesPlan>> {
    let mut table = LaneTable::default();
    let mut common: Option<Common> = None;
    let mut pool_cfg: Option<(u64, crate::rope::RopeYarn)> = None;
    let (mut max_rows, mut pool_grid) = (0, 0);
    let mut select_lds = 0usize;
    let mut any_split_select = false;
    let mut attention_mode: Option<AttentionMode> = None;
    // Per scratch / state family: the lane's [start, end) byte range.
    let mut families: Vec<Vec<(usize, usize)>> = vec![Vec::new(); NPTR];
    for (i, lane) in lanes.iter().enumerate() {
        let (p, s, a) = (&lane.prologue, &lane.select, &lane.attention);
        let rows = p.rows;
        let position = p.position;
        let compress = a.compress;
        let kv_width = p.kv_heads * p.head_dim;
        let index_q_width = p.index_heads * p.index_dim;
        let index_width = index_q_width + p.index_kv_width;
        let q_width = p.heads * p.head_dim;
        let blocks_l = position
            .saturating_add(rows)
            .checked_div(compress)
            .unwrap_or(0);
        // -- The per-lane launches' own admission (same predicates). ------------
        if p.format != QsaKvFormat::Fp8
            || a.format != QsaKvFormat::Fp8
            || !gpu.arch_caps.is_gfx1201()
            || !(1..=QSA_CORE_LANE_ROWS).contains(&rows)
            || s.rows != rows
            || a.rows != rows
            || s.position_start != position
            || a.position_start != position
            || compress == 0
            || s.compress != compress
            || s.block_count != blocks_l
            || position
                .checked_add(rows)
                .is_none_or(|e| e > i32::MAX as usize)
            || gpu.route_rows(rows) > gpu.few_row_limit()
            || !qsa_decode_rows_admitted(gpu, rows)
            || !qsa_decode_splitk_eager(gpu)
            || p.head_dim != 256
            || p.index_dim > 256
            || p.index_kv_width != p.index_dim
            || s.pooled_bf16.is_some()
            || p.raw_index_keys.dtype != DType::BF16
            || s.pooled.dtype != DType::BF16
        {
            return Ok(None);
        }
        // Prologue validity (`indexed_attention_decode_prologue`).
        check_qsa_format(
            gpu,
            p.format,
            p.kv_heads,
            p.head_dim,
            [p.full_keys, p.full_values],
        )?;
        let row_units = p.format.kv_row_units(p.kv_heads, p.head_dim);
        let end = position + rows;
        let bad = [p.index_q_norm, p.q_norm, p.k_norm]
            .iter()
            .any(|n| n.dtype != DType::BF16)
            || p.index_heads == 0
            || p.heads == 0
            || p.kv_heads == 0
            || p.index_dim == 0
            || p.index_q_norm.numel() != p.index_dim
            || p.q_norm.numel() != p.head_dim
            || p.k_norm.numel() != p.head_dim
            || p.index_row.numel() < rows * index_width
            || p.qgate.numel() < rows * 2 * q_width
            || p.keys.numel() < rows * kv_width
            || p.values.numel() < rows * kv_width
            || p.full_keys.numel() < end * row_units
            || p.full_values.numel() < end * row_units
            || p.raw_index_keys.numel() < end * p.index_kv_width;
        if bad {
            return Ok(None);
        }
        for t in [p.index_row, p.qgate, p.keys, p.values] {
            if t.dtype != DType::F32 {
                return Ok(None);
            }
        }
        // Select: fused LDS-resident parallel route below the BF16 split threshold
        // (sizing LDS from the lane's live `blocks_l` so large `--max-seq` capacities
        // do not lock out short/medium contexts), or per-lane split select above it.
        qsa_select_batch_validate(s)?;
        let parallel = gpu.arch_caps.has_qwen4_parallel_qsa_gdn()
            && s.shape_blocks > 0
            && s.shape_blocks >= blocks_l
            && !select_forced_serial();
        let lds = blocks_l.checked_mul(4);
        let lds_fits = lds.is_some_and(|b| {
            b + QSA_SELECT_BATCHED_STATIC_LDS_BYTES <= QSA_SELECT_DYNAMIC_LDS_LIMIT_BYTES
        });
        let split_select = qsa_bf16_split_route(gpu, s).is_some();
        if !parallel
            || qsa_select_pm_fits(gpu, s)
            || (!lds_fits && !split_select)
            || s.index_heads != p.index_heads
            || s.index_dim != p.index_dim
            || s.query_row_stride != index_width
            || s.capacity != a.capacity
            || s.budget_blocks != a.budget_blocks
            || s.query.buf.as_ptr() != p.index_row.buf.as_ptr()
            || s.pooled.buf.as_ptr() == p.raw_index_keys.buf.as_ptr()
            || lane.persistent_selection.dtype != DType::Raw
            || lane.persistent_selection.numel() < s.capacity * std::mem::size_of::<i32>()
        {
            return Ok(None);
        }
        // Prefer batched LDS-resident select across lanes whenever every lane's live
        // `blocks_l` fits in LDS (up to ~60K tokens; byte-identical to `qsa_bf16_split_route`,
        // and ~4x faster at N=8 than running per-lane split select serially). Fall back to
        // `PerLaneSplit` only once a lane exceeds the LDS ceiling (> ~60K tokens).
        if !lds_fits {
            any_split_select = true;
        } else {
            select_lds = select_lds.max(lds.unwrap_or(0));
        }
        // Attention: per-head parallel OR gfx1201 group-8 FP8 split-K for every row.
        for t in [a.q_with_gate, a.output] {
            if t.dtype != DType::F32 {
                return Ok(None);
            }
        }
        check_qsa_format(
            gpu,
            a.format,
            a.n_kv_heads,
            a.head_dim,
            [a.full_keys, a.full_values],
        )?;
        let selected_bound = a.budget_blocks * compress + (compress - 1);
        let max_selected = end.min(a.capacity).min(selected_bound);
        if a.selected.dtype != DType::Raw
            || a.n_heads != p.heads
            || a.n_kv_heads != p.kv_heads
            || a.head_dim != p.head_dim
            || a.n_heads == 0
            || a.n_heads % a.n_kv_heads != 0
            || a.capacity == 0
            || end > a.full_capacity
            || a.q_with_gate.numel() < rows * 2 * q_width
            || a.output.numel() < rows * q_width
            || a.full_keys.numel() < a.full_capacity * row_units
            || a.full_values.numel() < a.full_keys.numel()
            || a.selected.numel() < rows * a.capacity * std::mem::size_of::<i32>()
            || a.shape_selected < max_selected
            || a.q_with_gate.buf.as_ptr() != p.qgate.buf.as_ptr()
            || a.full_keys.buf.as_ptr() != p.full_keys.buf.as_ptr()
            || a.full_values.buf.as_ptr() != p.full_values.buf.as_ptr()
            || a.selected.buf.as_ptr() != s.selected.buf.as_ptr()
        {
            return Ok(None);
        }
        let lane_attn = match qsa_decode_attention_policy_for_row(gpu, a, 0) {
            QsaDecodeAttentionPolicy::PerHead => {
                for row in 0..rows {
                    if qsa_decode_attention_policy_for_row(gpu, a, row)
                        != QsaDecodeAttentionPolicy::PerHead
                        || !qsa_decode_per_head_parallel(gpu, a, row)
                    {
                        return Ok(None);
                    }
                }
                AttentionMode::PerHead {
                    attention_lds: qsa_attention_selected_at(a, rows - 1) * 8,
                }
            }
            QsaDecodeAttentionPolicy::SplitKFp8 { splits } => {
                if !qsa_splitk_fp8_toolchain_admitted(gpu) {
                    return Ok(None);
                }
                let Some(partial_lds) = qsa_decode_splitk_fp8_lds_bytes(a.shape_selected, splits)
                else {
                    return Ok(None);
                };
                for row in 1..rows {
                    if qsa_decode_attention_policy_for_row(gpu, a, row)
                        != (QsaDecodeAttentionPolicy::SplitKFp8 { splits })
                    {
                        return Ok(None);
                    }
                }
                AttentionMode::SplitKFp8 {
                    splits,
                    partial_lds,
                }
            }
            _ => return Ok(None),
        };
        attention_mode = Some(match (attention_mode, lane_attn) {
            (None, m) => m,
            (
                Some(AttentionMode::PerHead { attention_lds: a0 }),
                AttentionMode::PerHead { attention_lds: a1 },
            ) => AttentionMode::PerHead {
                attention_lds: a0.max(a1),
            },
            (
                Some(AttentionMode::SplitKFp8 {
                    splits: s0,
                    partial_lds: l0,
                }),
                AttentionMode::SplitKFp8 {
                    splits: s1,
                    partial_lds: l1,
                },
            ) if s0 == s1 => AttentionMode::SplitKFp8 {
                splits: s0,
                partial_lds: l0.max(l1),
            },
            _ => return Ok(None),
        });
        // Pool.
        let expect = PoolExpect {
            position,
            rows,
            compress,
            blocks: blocks_l,
            index_kv_width: p.index_kv_width,
            raw_keys: p.raw_index_keys.buf.as_ptr(),
            pooled: s.pooled.buf.as_ptr(),
            index_dtype: DType::BF16,
        };
        if pool_refusal(lane.pool.as_ref(), &expect).is_some() {
            return Ok(None);
        }
        // -- Lane-to-lane agreement. ---------------------------------------------
        let lane_common = Common {
            index_heads: p.index_heads,
            index_dim: p.index_dim,
            index_kv_width: p.index_kv_width,
            heads: p.heads,
            kv_heads: p.kv_heads,
            head_dim: p.head_dim,
            budget_blocks: a.budget_blocks,
            compress,
            capacity: a.capacity,
            full_capacity: a.full_capacity,
            query_row_stride: s.query_row_stride,
            index_q_norm: ptr(p.index_q_norm),
            q_norm: ptr(p.q_norm),
            k_norm: ptr(p.k_norm),
            yarn: p.yarn,
        };
        match &common {
            None => common = Some(lane_common),
            Some(c) if *c == lane_common => {}
            Some(_) => return Ok(None),
        }
        if let Some(pool) = &lane.pool {
            let cfg = (pool.norm.map_or(0, ptr), pool.yarn);
            match pool_cfg {
                None => pool_cfg = Some(cfg),
                Some(c) if c == cfg => {}
                Some(_) => return Ok(None),
            }
            pool_grid = pool_grid.max(rows.div_ceil(compress).max(1).min(pool.grid_bound));
        }
        max_rows = max_rows.max(rows);
        // Table slot `i`: state, scratch (each lane's first row), scalars.
        let (pos, rows_i, blocks_i, first_block) = (
            checked_i32(position, "QSA lane position")?,
            checked_i32(rows, "QSA lane rows")?,
            checked_i32(blocks_l, "QSA lane blocks")?,
            checked_i32(position / compress, "QSA lane first block")?,
        );
        let slot = [
            ptr(p.full_keys),
            ptr(p.full_values),
            ptr(p.raw_index_keys),
            ptr(s.pooled),
            ptr(lane.persistent_selection),
            ptr(p.index_row),
            ptr(p.qgate),
            ptr(p.keys),
            ptr(p.values),
            ptr(s.selected),
            ptr(a.output),
        ];
        // Extents the lane touches in each family (bytes, half-open).
        let extent = [
            end * row_units,
            end * row_units,
            end * p.index_kv_width * 2,
            blocks_l.max(1) * p.index_kv_width * 2,
            s.capacity * std::mem::size_of::<i32>(),
            rows * index_width * 4,
            rows * 2 * q_width * 4,
            rows * kv_width * 4,
            rows * kv_width * 4,
            rows * s.capacity * std::mem::size_of::<i32>(),
            rows * q_width * 4,
        ];
        for (f, (&base, &len)) in slot.iter().zip(&extent).enumerate() {
            table.ptrs[f][i] = base;
            families[f].push((base as usize, base as usize + len));
        }
        table.ints[0][i] = pos;
        table.ints[1][i] = rows_i;
        table.ints[2][i] = blocks_i;
        table.ints[3][i] = first_block;
    }
    // Lanes never share a state tensor or a scratch row range (ptrs of the same
    // family are distinct and their touched extents disjoint).
    if !families.into_iter().all(disjoint) {
        return Ok(None);
    }
    let Some(common) = common else {
        return Ok(None);
    };
    let Some(attention) = attention_mode else {
        return Ok(None);
    };
    let select = if any_split_select {
        SelectMode::PerLaneSplit
    } else {
        SelectMode::LdsFused { select_lds }
    };
    let shape = Shape {
        lanes: lanes.len(),
        common,
        max_rows,
        pool: pool_cfg,
        pool_grid,
        select,
        attention,
    };
    Ok(Some(QsaCoreLanesPlan { shape, table }))
}

impl QsaCoreLanesPlan {
    /// Kernel launches [`Self::launch`] issues for an LDS-fused select plan:
    /// prologue, select, attention (1 for PerHead, 2 for SplitKFp8), plus pool when any lane pools.
    pub fn launch_count(&self) -> usize {
        let attn = match self.shape.attention {
            AttentionMode::PerHead { .. } => 1,
            AttentionMode::SplitKFp8 { .. } => 2,
        };
        2 + attn + usize::from(self.shape.pool.is_some())
    }

    /// Whether this plan defers selection to per-lane `indexed_attention_select_batch_mirrored`
    /// (long-context `>= 2048` blocks BF16 split/filter route).
    pub fn uses_per_lane_select(&self) -> bool {
        matches!(self.shape.select, SelectMode::PerLaneSplit)
    }

    fn launch_prologue_pool(&self, gpu: &mut Gpu) -> HipResult<()> {
        let c = &self.shape.common;
        let n = checked_u32(self.shape.lanes, "QSA lane count")?;
        let max_rows = checked_u32(self.shape.max_rows, "QSA lane rows")?;
        let ints = |args: &mut KernargBlob, values: &[usize]| -> HipResult<()> {
            for &v in values {
                args.push_i32(checked_i32(v, "QSA lane argument")?);
            }
            Ok(())
        };

        gpu.ensure_kernel_public(QSA_LANES_MODULE, QSA_LANES_SRC, QSA_LANES_PROLOGUE_SYMBOL)?;
        let mut args = KernargBlob::new();
        for norm in [c.index_q_norm, c.q_norm, c.k_norm] {
            args.push_u64(norm);
        }
        ints(
            &mut args,
            &[
                c.index_heads,
                c.index_dim,
                c.index_kv_width,
                c.heads,
                c.kv_heads,
                c.head_dim,
            ],
        )?;
        c.yarn.push(&mut args);
        self.table.push(&mut args);
        args.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_PROLOGUE_SYMBOL,
            [
                checked_u32(
                    c.index_heads + c.heads + c.kv_heads + 1,
                    "QSA lane prologue blocks",
                )?,
                max_rows,
                n,
            ],
            [256, 1, 1],
            0,
            args.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;

        if let Some((pool_norm, pool_yarn)) = self.shape.pool {
            gpu.ensure_kernel_public(QSA_LANES_MODULE, QSA_LANES_SRC, QSA_LANES_POOL_SYMBOL)?;
            let mut args = KernargBlob::new();
            args.push_u64(pool_norm);
            ints(&mut args, &[c.compress, c.index_kv_width])?;
            pool_yarn.push(&mut args);
            self.table.push(&mut args);
            args.pad_to(16);
            gpu.launch_blob_recorded(
                QSA_LANES_POOL_SYMBOL,
                [
                    checked_u32(self.shape.pool_grid, "QSA lane pool grid")?,
                    blocks(c.index_kv_width)?,
                    n,
                ],
                [256, 1, 1],
                0,
                args.as_mut_slice(),
                crate::dispatch::ReplayLaunchBindings::NONE,
            )?;
        }
        Ok(())
    }

    fn launch_select_lds(&self, gpu: &mut Gpu, select_lds: usize) -> HipResult<()> {
        let c = &self.shape.common;
        let n = checked_u32(self.shape.lanes, "QSA lane count")?;
        let max_rows = checked_u32(self.shape.max_rows, "QSA lane rows")?;
        let ints = |args: &mut KernargBlob, values: &[usize]| -> HipResult<()> {
            for &v in values {
                args.push_i32(checked_i32(v, "QSA lane argument")?);
            }
            Ok(())
        };

        gpu.ensure_kernel_public(QSA_LANES_MODULE, QSA_LANES_SRC, QSA_LANES_SELECT_SYMBOL)?;
        let mut args = KernargBlob::new();
        ints(
            &mut args,
            &[
                c.query_row_stride,
                c.index_heads,
                c.index_dim,
                c.budget_blocks,
                c.compress,
                c.capacity,
            ],
        )?;
        self.table.push(&mut args);
        args.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_SELECT_SYMBOL,
            [max_rows, 1, n],
            [QSA_SELECT_PARALLEL_THREADS, 1, 1],
            u32::try_from(select_lds)
                .map_err(|_| HipError::new(0, "QSA lane select LDS exceeds u32"))?,
            args.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;
        Ok(())
    }

    fn launch_splitk_fp8(
        &self,
        gpu: &mut Gpu,
        splits: usize,
        partial_lds: u32,
        rotate: Option<&QsaOutRotate<'_>>,
    ) -> HipResult<bool> {
        let targets = rotate.and_then(|r| self.rotate_targets(r));
        let c = &self.shape.common;
        let total_rows = self
            .shape
            .lanes
            .checked_mul(self.shape.max_rows)
            .ok_or_else(|| HipError::new(0, "QSA split-K lane rows overflow"))?;
        let workspace_bytes = total_rows
            .checked_mul(c.heads)
            .and_then(|v| v.checked_mul(splits))
            .and_then(|v| v.checked_mul(c.head_dim + 2))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| HipError::new(0, "QSA split-K lane workspace overflows"))?;
        gpu.ensure_kernel_public(
            QSA_LANES_SPLITK_FP8_MODULE,
            QSA_LANES_SPLITK_FP8_SRC,
            QSA_LANES_SPLITK_PARTIAL_FP8_SYMBOL,
        )?;
        gpu.ensure_kernel_public(
            QSA_LANES_SPLITK_FP8_MODULE,
            QSA_LANES_SPLITK_FP8_SRC,
            QSA_LANES_SPLITK_COMBINE_ROT_F32_SYMBOL,
        )?;
        let workspace = gpu.qsa_select_scores(workspace_bytes)?;
        let ints = |args: &mut KernargBlob, values: &[usize]| -> HipResult<()> {
            for &v in values {
                args.push_i32(checked_i32(v, "QSA split-K lane argument")?);
            }
            Ok(())
        };

        let mut partial = KernargBlob::new();
        partial.push_ptr(workspace);
        self.table.push_splitk(&mut partial);
        ints(
            &mut partial,
            &[
                self.shape.max_rows,
                c.heads,
                c.kv_heads,
                c.head_dim,
                c.budget_blocks,
                c.compress,
                c.capacity,
                c.full_capacity,
                splits,
            ],
        )?;
        partial.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_SPLITK_PARTIAL_FP8_SYMBOL,
            [
                checked_u32(c.kv_heads, "QSA split-K lane KV heads")?,
                checked_u32(splits, "QSA split-K lane splits")?,
                checked_u32(total_rows, "QSA split-K lane rows")?,
            ],
            [256, 1, 1],
            partial_lds,
            partial.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;

        gpu.ensure_mq_signs()?;
        let signs1 = gpu.scratch.mq_signs1.as_ref().unwrap().buf.as_ptr() as usize as u64;
        let signs2 = gpu.scratch.mq_signs2.as_ref().unwrap().buf.as_ptr() as usize as u64;
        let mut combine = KernargBlob::new();
        combine.push_ptr(workspace);
        combine.push_u64(signs1);
        combine.push_u64(signs2);
        self.table.push_splitk(&mut combine);
        for lane in 0..QSA_CORE_LANES_MAX {
            combine.push_u64(targets.map_or(0, |t| t[lane]));
        }
        ints(
            &mut combine,
            &[self.shape.max_rows, c.heads, c.head_dim, splits],
        )?;
        combine.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_SPLITK_COMBINE_ROT_F32_SYMBOL,
            [
                checked_u32(c.heads, "QSA split-K lane combine heads")?,
                1,
                checked_u32(total_rows, "QSA split-K lane combine rows")?,
            ],
            [256, 1, 1],
            0,
            combine.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;
        if let (Some(rotate), Some(_)) = (rotate, targets) {
            let k = c.heads * c.head_dim;
            let (x, x_rot) = (rotate.x.buf.as_ptr(), rotate.x_rot.buf.as_ptr());
            gpu.invalidate_x_caches_for(x_rot);
            gpu.scratch.prerotated = Some((x as usize, x_rot as usize, k * rotate.rows));
            return Ok(true);
        }
        Ok(false)
    }

    fn launch_attention_per_head(&self, gpu: &mut Gpu, attention_lds: usize) -> HipResult<()> {
        let c = &self.shape.common;
        let n = checked_u32(self.shape.lanes, "QSA lane count")?;
        let max_rows = checked_u32(self.shape.max_rows, "QSA lane rows")?;
        let ints = |args: &mut KernargBlob, values: &[usize]| -> HipResult<()> {
            for &v in values {
                args.push_i32(checked_i32(v, "QSA lane argument")?);
            }
            Ok(())
        };

        gpu.ensure_kernel_public(QSA_LANES_MODULE, QSA_LANES_SRC, QSA_LANES_ATTENTION_SYMBOL)?;
        let mut args = KernargBlob::new();
        ints(
            &mut args,
            &[
                self.shape.max_rows,
                c.heads,
                c.kv_heads,
                c.head_dim,
                c.budget_blocks,
                c.compress,
                c.capacity,
                c.full_capacity,
            ],
        )?;
        self.table.push(&mut args);
        args.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_ATTENTION_SYMBOL,
            [
                checked_u32(c.heads, "QSA lane attention heads")?,
                1,
                n * max_rows,
            ],
            [256, 1, 1],
            u32::try_from(attention_lds)
                .map_err(|_| HipError::new(0, "QSA lane attention LDS exceeds u32"))?,
            args.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;
        Ok(())
    }

    /// The admitted lanes as unfused grouped launches (for an LDS-fused select set):
    /// each lane's blocks run the incumbent prologue / pool / select / attention bodies on
    /// its own pointers, position and rows, so every output and state byte equals the
    /// per-lane calls'.
    pub fn launch(self, gpu: &mut Gpu) -> HipResult<()> {
        let SelectMode::LdsFused { select_lds } = self.shape.select else {
            return Err(HipError::new(
                0,
                "QSA lane set uses per-lane split select; call launch_auto",
            ));
        };
        self.launch_prologue_pool(gpu)?;
        self.launch_select_lds(gpu, select_lds)?;
        match self.shape.attention {
            AttentionMode::PerHead { attention_lds } => {
                self.launch_attention_per_head(gpu, attention_lds)?;
            }
            AttentionMode::SplitKFp8 {
                splits,
                partial_lds,
            } => {
                self.launch_splitk_fp8(gpu, splits, partial_lds, None)?;
            }
        }
        Ok(())
    }

    /// Whether [`Self::launch_fused`] can run this set: exactly one row per lane (the
    /// fused core folds each lane's index path into one workgroup), LDS-fused select, and an
    /// LDS budget that leaves room for the fused kernel's static LDS.
    pub fn fusable(&self) -> bool {
        matches!(
            self.shape.select,
            SelectMode::LdsFused { select_lds }
                if self.shape.max_rows == 1
                    && select_lds + QSA_FUSE_LDS_MARGIN_BYTES <= QSA_SELECT_DYNAMIC_LDS_LIMIT_BYTES
        )
    }

    /// Kernel launches [`Self::launch_fused`] issues (the rotation is inside the last).
    pub fn fused_launch_count(&self) -> usize {
        match self.shape.attention {
            AttentionMode::PerHead { .. } => 2,
            AttentionMode::SplitKFp8 { .. } => 3,
        }
    }

    /// Where each lane's rotated rows land for `rotate`, or `None` when the lanes do not
    /// tile the out-projection's rows exactly (then no rotation is fused). Per lane:
    /// `x_rot + row_start * k`, covering contiguous rows `row_start..row_start + rows_l`.
    fn rotate_targets(&self, rotate: &QsaOutRotate<'_>) -> Option<[u64; QSA_CORE_LANES_MAX]> {
        let c = &self.shape.common;
        let k = c.heads.checked_mul(c.head_dim)?;
        let k_bytes = k.checked_mul(std::mem::size_of::<f32>())?;
        let lanes = self.shape.lanes;
        if k == 0
            || rotate.rows == 0
            || rotate.x.dtype != DType::F32
            || rotate.x_rot.dtype != DType::F32
            || rotate.x.numel() < rotate.rows.checked_mul(k)?
            || rotate.x_rot.numel() < rotate.rows.checked_mul(k)?
        {
            return None;
        }
        let (x, x_rot) = (ptr(rotate.x), ptr(rotate.x_rot));
        if x == x_rot {
            return None;
        }
        let mut targets = [0u64; QSA_CORE_LANES_MAX];
        let mut seen = vec![false; rotate.rows];
        let mut total = 0usize;
        for (lane, target) in targets.iter_mut().enumerate().take(lanes) {
            let rows_l = usize::try_from(self.table.ints[1][lane]).ok()?;
            let out = self.table.ptrs[NPTR - 1][lane];
            let offset = out.checked_sub(x)? as usize;
            if !offset.is_multiple_of(k_bytes) {
                return None;
            }
            let row0 = offset / k_bytes;
            let end = row0.checked_add(rows_l)?;
            if end > rotate.rows {
                return None;
            }
            for slot in &mut seen[row0..end] {
                if *slot {
                    return None;
                }
                *slot = true;
            }
            total += rows_l;
            *target = x_rot + (row0 * k_bytes) as u64;
        }
        (total == rotate.rows).then_some(targets)
    }

    /// Execute the admitted lanes using the best admitted path:
    /// - [`Self::launch_fused`] when [`Self::fusable`] (2 launches for PerHead, 3 for SplitKFp8);
    /// - otherwise grouped prologue/pool, grouped LDS select or per-lane split select, and
    ///   grouped attention (fusing `rotate` on SplitKFp8 even for multi-row verify windows).
    ///
    /// Returns whether `rotate` was fused into the attention launch.
    pub fn launch_auto(
        self,
        gpu: &mut Gpu,
        lanes: &[QsaCoreLane<'_>],
        rotate: Option<&QsaOutRotate<'_>>,
    ) -> HipResult<bool> {
        if self.fusable() {
            return self.launch_fused(gpu, rotate);
        }
        if lanes.len() != self.shape.lanes {
            return Err(HipError::new(0, "QSA lane count mismatch in launch_auto"));
        }
        self.launch_prologue_pool(gpu)?;
        match self.shape.select {
            SelectMode::LdsFused { select_lds } => {
                self.launch_select_lds(gpu, select_lds)?;
            }
            SelectMode::PerLaneSplit => {
                for lane in lanes {
                    indexed_attention_select_batch_mirrored(
                        gpu,
                        &lane.select,
                        lane.persistent_selection,
                    )?;
                }
            }
        }
        match self.shape.attention {
            AttentionMode::PerHead { attention_lds } => {
                self.launch_attention_per_head(gpu, attention_lds)?;
                Ok(false)
            }
            AttentionMode::SplitKFp8 {
                splits,
                partial_lds,
            } => self.launch_splitk_fp8(gpu, splits, partial_lds, rotate),
        }
    }

    /// The admitted lanes as fused launches (see `qsa_lanes_fuse.gfx1201.hip` and
    /// `qsa_lanes_splitk_fp8.gfx1201.hip`): prologue + pool + select, then attention +
    /// `mq_rotate_x`. Only for a [`Self::fusable`] set. Returns whether the rotation was fused.
    pub fn launch_fused(self, gpu: &mut Gpu, rotate: Option<&QsaOutRotate<'_>>) -> HipResult<bool> {
        let SelectMode::LdsFused { select_lds } = self.shape.select else {
            return Err(HipError::new(0, "QSA lane set is not fusable"));
        };
        if !self.fusable() {
            return Err(HipError::new(0, "QSA lane set is not fusable"));
        }
        let c = &self.shape.common;
        let n = checked_u32(self.shape.lanes, "QSA lane count")?;
        let ints = |args: &mut KernargBlob, values: &[usize]| -> HipResult<()> {
            for &v in values {
                args.push_i32(checked_i32(v, "QSA lane argument")?);
            }
            Ok(())
        };

        gpu.ensure_kernel_public(
            QSA_LANES_FUSE_MODULE,
            QSA_LANES_FUSE_SRC,
            QSA_LANES_FUSED_CORE_SYMBOL,
        )?;
        let (pool_norm, pool_yarn) = self.shape.pool.unwrap_or((0, c.yarn));
        let mut args = KernargBlob::new();
        for norm in [c.index_q_norm, c.q_norm, c.k_norm, pool_norm] {
            args.push_u64(norm);
        }
        ints(
            &mut args,
            &[
                c.index_heads,
                c.index_dim,
                c.index_kv_width,
                c.heads,
                c.kv_heads,
                c.head_dim,
                c.query_row_stride,
                c.budget_blocks,
                c.compress,
                c.capacity,
            ],
        )?;
        c.yarn.push(&mut args);
        pool_yarn.push(&mut args);
        self.table.push(&mut args);
        args.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_FUSED_CORE_SYMBOL,
            [
                checked_u32(c.heads + c.kv_heads + 2, "QSA fused core blocks")?,
                1,
                n,
            ],
            [256, 1, 1],
            u32::try_from(select_lds)
                .map_err(|_| HipError::new(0, "QSA lane select LDS exceeds u32"))?,
            args.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;

        match self.shape.attention {
            AttentionMode::SplitKFp8 {
                splits,
                partial_lds,
            } => self.launch_splitk_fp8(gpu, splits, partial_lds, rotate),
            AttentionMode::PerHead { attention_lds } => {
                let targets = rotate.and_then(|r| self.rotate_targets(r));
                gpu.ensure_kernel_public(
                    QSA_LANES_FUSE_MODULE,
                    QSA_LANES_FUSE_SRC,
                    QSA_LANES_FUSED_ATTENTION_SYMBOL,
                )?;
                gpu.ensure_mq_signs()?;
                let signs1 = gpu.scratch.mq_signs1.as_ref().unwrap().buf.as_ptr() as usize as u64;
                let signs2 = gpu.scratch.mq_signs2.as_ref().unwrap().buf.as_ptr() as usize as u64;
                let mut args = KernargBlob::new();
                ints(
                    &mut args,
                    &[
                        self.shape.max_rows,
                        c.heads,
                        c.kv_heads,
                        c.head_dim,
                        c.budget_blocks,
                        c.compress,
                        c.capacity,
                        c.full_capacity,
                    ],
                )?;
                args.push_u64(signs1);
                args.push_u64(signs2);
                self.table.push(&mut args);
                for lane in 0..QSA_CORE_LANES_MAX {
                    args.push_u64(targets.map_or(0, |t| t[lane]));
                }
                args.pad_to(16);
                gpu.launch_blob_recorded(
                    QSA_LANES_FUSED_ATTENTION_SYMBOL,
                    [checked_u32(c.heads, "QSA lane attention heads")?, 1, n],
                    [256, 1, 1],
                    u32::try_from(attention_lds)
                        .map_err(|_| HipError::new(0, "QSA lane attention LDS exceeds u32"))?,
                    args.as_mut_slice(),
                    crate::dispatch::ReplayLaunchBindings::NONE,
                )?;
                if let (Some(rotate), Some(_)) = (rotate, targets) {
                    let k = c.heads * c.head_dim;
                    let (x, x_rot) = (rotate.x.buf.as_ptr(), rotate.x_rot.buf.as_ptr());
                    gpu.invalidate_x_caches_for(x_rot);
                    gpu.scratch.prerotated = Some((x as usize, x_rot as usize, k * rotate.rows));
                    return Ok(true);
                }
                Ok(false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> QsaLanesGpuFacts {
        QsaLanesGpuFacts {
            enabled: true,
            recording: false,
            capture: false,
            extent_check: false,
            select_exact: false,
        }
    }

    #[test]
    fn flag_is_off_by_default_and_exact_gfx1151_gfx1201_and_gfx942_only() {
        for arch in ["gfx1100", "gfx1151", "gfx1201", "gfx942"] {
            let flags = crate::feature_flags::FeatureFlags::for_test(arch);
            assert!(!flags.qwen4_qsa_lanes_enabled(), "{arch}: default off");
        }
        for arch in ["gfx1151", "gfx1201", "gfx942"] {
            let mut flags = crate::feature_flags::FeatureFlags::for_test(arch);
            flags.qwen4_qsa_lanes = true;
            assert!(flags.qwen4_qsa_lanes_enabled(), "{arch}");
        }
        let mut flags = crate::feature_flags::FeatureFlags::for_test("gfx1100");
        flags.qwen4_qsa_lanes = true;
        assert!(
            !flags.qwen4_qsa_lanes_enabled(),
            "gfx1100: gfx1151, gfx1201 and gfx942 only"
        );
    }

    #[test]
    fn gpu_refusals() {
        assert_eq!(qsa_lanes_gpu_refusal(&facts(), 2, 2), None);
        assert_eq!(qsa_lanes_gpu_refusal(&facts(), QSA_CORE_LANES_MAX, 2), None);
        assert!(qsa_lanes_gpu_refusal(&facts(), 1, 2).is_some());
        assert!(qsa_lanes_gpu_refusal(&facts(), 0, 2).is_some());
        assert!(qsa_lanes_gpu_refusal(&facts(), QSA_CORE_LANES_MAX + 1, 2).is_some());
        let mut f = facts();
        f.enabled = false;
        assert!(qsa_lanes_gpu_refusal(&f, 4, 2).is_some());
        for field in ["recording", "capture", "extent_check", "select_exact"] {
            let mut f = facts();
            match field {
                "recording" => f.recording = true,
                "capture" => f.capture = true,
                "extent_check" => f.extent_check = true,
                _ => f.select_exact = true,
            }
            assert!(qsa_lanes_gpu_refusal(&f, 4, 2).is_some(), "{field}");
        }
    }

    /// The lane route is only admitted where the per-lane attention is the
    /// per-head kernel: gfx1201 fp8 is for every row count and policy input
    /// except eight query heads per KV head, which take the FP8 split-K route
    /// (`admit` then declines, the lanes run as per-lane launches).
    #[test]
    fn gfx1201_fp8_attention_policy_is_per_head_except_group_eight() {
        let flags = std::sync::Arc::new(crate::feature_flags::FeatureFlags::for_test("gfx1201"));
        let caps = crate::arch_caps::ArchCaps::new("gfx1201", flags);
        for eager in [true, false] {
            assert_eq!(
                super::super::qsa_decode_attention_policy_with(
                    &caps,
                    QsaKvFormat::Fp8,
                    256,
                    24,
                    2,
                    2051,
                    2051,
                    eager,
                ),
                QsaDecodeAttentionPolicy::PerHead
            );
            assert_eq!(
                super::super::qsa_decode_attention_policy_with(
                    &caps,
                    QsaKvFormat::Fp8,
                    256,
                    16,
                    2,
                    2051,
                    2051,
                    eager,
                ),
                QsaDecodeAttentionPolicy::SplitKFp8 {
                    splits: super::super::QSA_DECODE_SPLITK_FP8_SPLITS
                }
            );
        }
    }

    #[test]
    fn table_layout_matches_the_kernel_struct() {
        let mut table = LaneTable::default();
        for f in 0..NPTR {
            for l in 0..QSA_CORE_LANES_MAX {
                table.ptrs[f][l] = ((f as u64) << 8) | l as u64;
            }
        }
        for f in 0..NINT {
            for l in 0..QSA_CORE_LANES_MAX {
                table.ints[f][l] = (f * 16 + l) as i32;
            }
        }
        let mut args = KernargBlob::new();
        // Anything before the table leaves it 8-aligned (the struct's alignment).
        args.push_i32(7);
        table.push(&mut args);
        let bytes = args.as_bytes();
        assert_eq!(bytes.len(), 8 + 832);
        let u64_at = |o: usize| u64::from_ne_bytes(bytes[o..o + 8].try_into().unwrap());
        let i32_at = |o: usize| i32::from_ne_bytes(bytes[o..o + 4].try_into().unwrap());
        for (f, name) in LANE_PTR_FIELDS.iter().enumerate() {
            for l in 0..QSA_CORE_LANES_MAX {
                assert_eq!(u64_at(8 + (f * 8 + l) * 8), table.ptrs[f][l], "{name}[{l}]");
            }
        }
        for f in 0..NINT {
            for l in 0..QSA_CORE_LANES_MAX {
                assert_eq!(i32_at(8 + 704 + (f * 8 + l) * 4), table.ints[f][l]);
            }
        }
    }

    #[test]
    fn splitk_table_layout_matches_the_kernel_struct() {
        let mut table = LaneTable::default();
        for f in 0..NPTR {
            for l in 0..QSA_CORE_LANES_MAX {
                table.ptrs[f][l] = ((f as u64) << 8) | l as u64;
            }
        }
        for f in 0..NINT {
            for l in 0..QSA_CORE_LANES_MAX {
                table.ints[f][l] = (f * 16 + l) as i32;
            }
        }
        let mut args = KernargBlob::new();
        args.push_u64(0xdead_beef);
        table.push_splitk(&mut args);
        let bytes = args.as_bytes();
        // 8-byte workspace ptr + 5*8*8 ptr bytes + 2*8*4 int bytes = 8 + 384 = 392.
        assert_eq!(bytes.len(), 8 + 384);
        let u64_at = |o: usize| u64::from_ne_bytes(bytes[o..o + 8].try_into().unwrap());
        let i32_at = |o: usize| i32::from_ne_bytes(bytes[o..o + 4].try_into().unwrap());
        for (slot_idx, &src_field) in [0usize, 1, 6, 9, 10].iter().enumerate() {
            for l in 0..QSA_CORE_LANES_MAX {
                assert_eq!(
                    u64_at(8 + (slot_idx * 8 + l) * 8),
                    table.ptrs[src_field][l],
                    "splitk ptr[{slot_idx}][{l}]"
                );
            }
        }
        for f in 0..2 {
            for l in 0..QSA_CORE_LANES_MAX {
                assert_eq!(i32_at(8 + 320 + (f * 8 + l) * 4), table.ints[f][l]);
            }
        }
    }

    #[test]
    fn disjoint_ranges() {
        assert!(disjoint(vec![(0, 8), (8, 16), (32, 40)]));
        assert!(disjoint(vec![(16, 24), (0, 16)]));
        assert!(!disjoint(vec![(0, 9), (8, 16)]));
        assert!(!disjoint(vec![(4, 8), (4, 8)]));
    }

    #[test]
    fn pool_must_match_the_lane_scalars() {
        let expect = |position, rows, blocks| PoolExpect {
            position,
            rows,
            compress: 4,
            blocks,
            index_kv_width: 128,
            raw_keys: std::ptr::null_mut(),
            pooled: std::ptr::null_mut(),
            index_dtype: DType::BF16,
        };
        // A lane that completes a block must launch the pool; one that
        // completes none launches none.
        assert!(pool_refusal(None, &expect(10, 1, 2)).is_some());
        assert_eq!(pool_refusal(None, &expect(0, 1, 0)), None);
    }

    #[test]
    fn splitk_fp8_lanes_require_qualified_gfx1201_toolchain() {
        for entry in QSA_SPLITK_FP8_GFX1201_TOOLCHAINS {
            let matching = ExactnessToolchain::matching(entry);
            assert!(
                qsa_splitk_fp8_toolchain_admitted_identity(&matching),
                "qualified toolchain {} should be admitted",
                entry.version
            );
            // Non-default compile flags must be refused and fall back to per-lane.
            let custom_flags = ExactnessToolchain::local_compiler(entry.version, false);
            assert!(
                !qsa_splitk_fp8_toolchain_admitted_identity(&custom_flags),
                "non-default flags on {} must fall back to per-lane",
                entry.version
            );
            // Mismatched compile-input digest must be refused.
            let wrong_env = matching.with_compile_inputs(Ok("0".repeat(64)));
            assert!(
                !qsa_splitk_fp8_toolchain_admitted_identity(&wrong_env),
                "mismatched compile-inputs on {} must fall back to per-lane",
                entry.version
            );
        }
        // Unlisted compiler versions and unresolved toolchains fall back to per-lane.
        assert!(!qsa_splitk_fp8_toolchain_admitted_identity(
            &ExactnessToolchain::unresolved()
        ));
        assert!(!qsa_splitk_fp8_toolchain_admitted_identity(
            &ExactnessToolchain::local_compiler("HIP version: 9.9.99999-unlisted", true)
                .with_compile_inputs(Ok(
                    "6375d8240fbb8b375749ffc72e4a19b03427088505773b6bfca58257f816f986".to_owned()
                ))
        ));
    }
}
