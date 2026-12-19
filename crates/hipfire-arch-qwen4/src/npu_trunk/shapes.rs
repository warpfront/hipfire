// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Fused trunk shapes: which projections share an input, how their output columns are
//! concatenated, and the panel arithmetic of the resulting `B` matrix.
//!
//! A *shape* is a set of projections that read the same activation, so one NPU GEMM
//! computes all of them: `GdnIn = qkv|z|a|b` and `QsaIn = q|k|v|idx`. A [`FamilyMask`]
//! selects the projections that run on the NPU; the selected families' columns are
//! concatenated contiguously in fused order (no per-family padding), and only the whole
//! fused width is padded up to a multiple of [`PANEL_COLS`].

use crate::config::{Qwen4Config, Qwen4Profile};
use hipfire_runtime::coproc::{
    EpilogueContract, FamilyDecl, FamilySet, GroupDecl, LayerKindDecl, StageMap,
};
use rdna_compute::DType;
use std::fmt;
use std::ops::BitOr;

/// Reduction dimension of every Flash-Next trunk in-projection ([`FLASH_NEXT_GEOM`]); the Qwen4-35B-A3B's is
/// [`TRUNK_K_35B`]. Geometry-generic code asks [`TrunkGeometry::k`].
pub const TRUNK_K: usize = 2560;
/// Output columns of one NPU panel (the G80 wave width).
pub const PANEL_COLS: usize = 1280;

const FAMILY_DECLS: [FamilyDecl; 8] = [
    FamilyDecl {
        name: "gdn_qkv",
        kind: 0,
        cols: 10240,
    },
    FamilyDecl {
        name: "gdn_z",
        kind: 0,
        cols: 6144,
    },
    FamilyDecl {
        name: "gdn_a",
        kind: 0,
        cols: 48,
    },
    FamilyDecl {
        name: "gdn_b",
        kind: 0,
        cols: 48,
    },
    FamilyDecl {
        name: "qsa_q",
        kind: 1,
        cols: 12288,
    },
    FamilyDecl {
        name: "qsa_k",
        kind: 1,
        cols: 512,
    },
    FamilyDecl {
        name: "qsa_v",
        kind: 1,
        cols: 512,
    },
    FamilyDecl {
        name: "qsa_idx",
        kind: 1,
        cols: 640,
    },
];

/// Flash-Next's op-level stage map: 36 GDN and 12 QSA layers (K = 2560); the NPU may own the GDN input
/// projections `qkv` and `z|a|b` and the QSA input projections `q` and `k|v|idx`, each group a contiguous
/// fused-column range of its shape.
pub static FLASH_NEXT: StageMap = StageMap {
    tag: "npu-trunk",
    kinds: [
        LayerKindDecl {
            name: "gdn",
            layers: 36,
            in_k: TRUNK_K,
            out_family: "gdn.out",
        },
        LayerKindDecl {
            name: "qsa",
            layers: 12,
            in_k: TRUNK_K,
            out_family: "qsa.o",
        },
    ],
    families: &FAMILY_DECLS,
    groups: [
        GroupDecl {
            name: "qkv",
            kind: 0,
            families: 0x01,
        },
        GroupDecl {
            name: "zab",
            kind: 0,
            families: 0x0e,
        },
        GroupDecl {
            name: "q",
            kind: 1,
            families: 0x10,
        },
        GroupDecl {
            name: "kvidx",
            kind: 1,
            families: 0xe0,
        },
    ],
    contract: EpilogueContract::Bf16Direct,
};

/// Reduction dimension of every Qwen4-35B-A3B trunk in-projection (the model width).
pub const TRUNK_K_35B: usize = 2048;

const FAMILY_DECLS_35B: [FamilyDecl; 8] = [
    FamilyDecl {
        name: "gdn_qkv",
        kind: 0,
        cols: 8192,
    },
    FamilyDecl {
        name: "gdn_z",
        kind: 0,
        cols: 4096,
    },
    FamilyDecl {
        name: "gdn_a",
        kind: 0,
        cols: 32,
    },
    FamilyDecl {
        name: "gdn_b",
        kind: 0,
        cols: 32,
    },
    FamilyDecl {
        name: "qsa_q",
        kind: 1,
        cols: 8192,
    },
    FamilyDecl {
        name: "qsa_k",
        kind: 1,
        cols: 512,
    },
    FamilyDecl {
        name: "qsa_v",
        kind: 1,
        cols: 512,
    },
    FamilyDecl {
        name: "qsa_idx",
        kind: 1,
        cols: 640,
    },
];

/// Qwen4-35B-A3B's op-level stage map: 30 GDN and 10 QSA layers (K = 2048); the families, groups and contract of
/// [`FLASH_NEXT`] with narrower columns (GDN 12352 = 10 panels, QSA 9856 = 8 panels).
pub static QWEN4_35B: StageMap = StageMap {
    tag: "npu-trunk",
    kinds: [
        LayerKindDecl {
            name: "gdn",
            layers: 30,
            in_k: TRUNK_K_35B,
            out_family: "gdn.out",
        },
        LayerKindDecl {
            name: "qsa",
            layers: 10,
            in_k: TRUNK_K_35B,
            out_family: "qsa.o",
        },
    ],
    families: &FAMILY_DECLS_35B,
    groups: [
        GroupDecl {
            name: "qkv",
            kind: 0,
            families: 0x01,
        },
        GroupDecl {
            name: "zab",
            kind: 0,
            families: 0x0e,
        },
        GroupDecl {
            name: "q",
            kind: 1,
            families: 0x10,
        },
        GroupDecl {
            name: "kvidx",
            kind: 1,
            families: 0xe0,
        },
    ],
    contract: EpilogueContract::Bf16Direct,
};

/// Which static trunk geometry a [`TrunkGeometry`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GeometryId {
    /// The pinned Qwen3.8-Flash-Next trunk (K = 2560; GDN 16480 / QSA 13952 fused columns; out projections on the NPU).
    FlashNext,
    /// Qwen4-35B-A3B (K = 2048; GDN 12352 / QSA 9856 fused columns; out projections stay on the GPU).
    Qwen4_35bA3b,
}

/// One static trunk geometry: everything about the fused trunk shapes that differs between models. The stage map is the
/// single source of truth (layer counts, K, every family's output columns, groups, contract); the panel arithmetic, the
/// per-shape column maps and the railgun transport shapes derive from it, so nothing here can drift from the planner's
/// pricing. Panel width ([`PANEL_COLS`]) and the family/shape identities ([`Family`], [`Shape`]) are geometry-independent.
#[derive(Debug)]
pub struct TrunkGeometry {
    pub id: GeometryId,
    /// Spelling used in logs and refusals.
    pub name: &'static str,
    /// Op-level stage map of the geometry ([`FLASH_NEXT`] / [`QWEN4_35B`]).
    pub stage: &'static StageMap,
}

impl PartialEq for TrunkGeometry {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for TrunkGeometry {}

/// The Flash-Next trunk geometry (K = 2560, 36 GDN + 12 QSA layers, GDN 13 / QSA 11 panels, out projections on the NPU).
pub static FLASH_NEXT_GEOM: TrunkGeometry = TrunkGeometry {
    id: GeometryId::FlashNext,
    name: "Flash-Next",
    stage: &FLASH_NEXT,
};

/// The Qwen4-35B-A3B trunk geometry (K = 2048, 30 GDN + 10 QSA layers, GDN 10 / QSA 8 panels, in-projections only).
pub static QWEN4_35B_GEOM: TrunkGeometry = TrunkGeometry {
    id: GeometryId::Qwen4_35bA3b,
    name: "Qwen4-35B-A3B",
    stage: &QWEN4_35B,
};

impl TrunkGeometry {
    /// Every geometry the trunk knows.
    pub fn all() -> [&'static TrunkGeometry; 2] {
        [&FLASH_NEXT_GEOM, &QWEN4_35B_GEOM]
    }

    /// The geometry of a typed model profile; `None` for a profile with no trunk geometry (synthetic developer profiles).
    /// Selection is by profile only, never inferred from shapes; [`Self::select`] additionally checks the model's
    /// dimensions against the geometry.
    pub fn for_profile(profile: &Qwen4Profile) -> Option<&'static TrunkGeometry> {
        match profile {
            Qwen4Profile::Moe35bA3b => Some(&QWEN4_35B_GEOM),
            p if p.is_flash_next() => Some(&FLASH_NEXT_GEOM),
            _ => None,
        }
    }

    /// The geometry of `profile`, iff the model's hidden size and layer counts are exactly the geometry's: the planner
    /// prices `stage.kinds[..].layers` and `in_k`, so a model that differs must leave the route off.
    pub fn select(
        profile: &Qwen4Profile,
        hidden: usize,
        linear_layers: usize,
        full_layers: usize,
    ) -> Result<&'static TrunkGeometry, String> {
        let geom = Self::for_profile(profile)
            .ok_or_else(|| format!("profile {} has no NPU trunk geometry", profile.id()))?;
        if hidden != geom.k() {
            return Err(format!(
                "{} trunk requires K={}, the model's hidden size is {hidden}",
                geom.name,
                geom.k()
            ));
        }
        let want = (geom.layers(Shape::GdnIn), geom.layers(Shape::QsaIn));
        if (linear_layers, full_layers) != want {
            return Err(format!(
                "{} trunk requires {} GDN + {} QSA layers, the model has {linear_layers} + {full_layers}",
                geom.name, want.0, want.1
            ));
        }
        Ok(geom)
    }

    /// [`Self::select`] for a parsed model config.
    pub fn for_config(config: &Qwen4Config) -> Result<&'static TrunkGeometry, String> {
        Self::select(
            &config.profile,
            config.hidden_size,
            config.n_linear_layers(),
            config.n_full_layers(),
        )
    }

    /// Reduction dimension of every in-projection (the model width).
    pub fn k(&self) -> usize {
        self.stage.kinds[0].in_k
    }

    /// Layers of the kind `shape` fuses the in-projections of (36 / 12 for Flash-Next, 30 / 10 for the 35B).
    pub fn layers(&self, shape: Shape) -> usize {
        self.stage.kinds[shape.index()].layers
    }

    /// Whether a stock projection source format belongs to this static geometry.
    pub const fn admits_source(&self, dtype: DType) -> bool {
        matches!(
            (self.id, dtype),
            (GeometryId::FlashNext, DType::MQ6G256V2)
                | (GeometryId::Qwen4_35bA3b, DType::MQ6G256V2)
                | (GeometryId::Qwen4_35bA3b, DType::Q8_0)
        )
    }

    /// Output features (matrix rows `M`) of `family` in this geometry.
    pub fn family_cols(&self, family: Family) -> usize {
        self.stage.families[family.index()].cols
    }

    /// Fused column map of the families of `mask` that belong to `shape`, concatenated in fused order without per-family
    /// padding. Empty for the out shapes.
    pub fn column_map(&self, shape: Shape, mask: FamilyMask) -> ColumnMap {
        let mut parts = Vec::new();
        let mut col0 = 0u32;
        for &family in shape.families() {
            if mask.contains(family) {
                let cols = self.family_cols(family) as u32;
                parts.push((family, col0, cols));
                col0 += cols;
            }
        }
        ColumnMap { parts }
    }

    /// [`PANEL_COLS`]-wide panels of the full-width input `shape` (every family selected): 13 / 11 for Flash-Next,
    /// 10 / 8 for the 35B. `0` for the out shapes (see [`OUT_PANELS`]).
    pub fn panels(&self, shape: Shape) -> usize {
        self.column_map(shape, FamilyMask::ALL).panel_count()
    }

    /// Fused C row pitch of the full-width input `shape`: `panels * PANEL_COLS`.
    pub fn pitch(&self, shape: Shape) -> usize {
        self.panels(shape) * PANEL_COLS
    }

    /// Whether the out projections (`GdnOut`, `QsaO`) run on the NPU in this geometry. The 35B keeps them on the GPU.
    pub const fn has_out_projections(&self) -> bool {
        matches!(self.id, GeometryId::FlashNext)
    }

    /// The railgun transport shape of `shape`.
    ///
    /// # Panics
    /// For an out shape of a geometry without out projections.
    #[cfg(target_os = "linux")]
    pub fn transport(&self, shape: Shape) -> railgun::npu::trunk::Shape {
        use railgun::npu::trunk::Shape as T;
        assert!(
            self.has_out_projections() || !shape.is_out(),
            "{} has no NPU {shape} transport shape",
            self.name
        );
        match (self.id, shape) {
            (GeometryId::FlashNext, Shape::GdnIn) => T::GdnIn,
            (GeometryId::FlashNext, Shape::QsaIn) => T::QsaIn,
            (GeometryId::Qwen4_35bA3b, Shape::GdnIn) => T::Q35GdnIn,
            (GeometryId::Qwen4_35bA3b, Shape::QsaIn) => T::Q35QsaIn,
            (_, Shape::GdnOut) => T::GdnOut,
            (_, Shape::QsaO) => T::QsaO,
        }
    }

    /// The shape of this geometry a railgun transport shape belongs to; `None` for another geometry's transport shape.
    #[cfg(target_os = "linux")]
    pub fn shape_of_transport(&self, transport: railgun::npu::trunk::Shape) -> Option<Shape> {
        let outs: &[Shape] = if self.has_out_projections() {
            &Shape::OUT
        } else {
            &[]
        };
        Shape::ALL
            .iter()
            .chain(outs)
            .copied()
            .find(|&shape| self.transport(shape) == transport)
    }
}

impl From<FamilyMask> for FamilySet {
    fn from(mask: FamilyMask) -> Self {
        FamilySet(u32::from(mask.bits()))
    }
}

impl From<FamilySet> for FamilyMask {
    fn from(set: FamilySet) -> Self {
        FamilyMask::from_bits(u8::try_from(set.0).expect("the trunk has 8 families"))
    }
}

/// One trunk projection that can be offloaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Family {
    GdnQkv,
    GdnZ,
    GdnA,
    GdnB,
    QsaQ,
    QsaK,
    QsaV,
    QsaIdx,
}

impl Family {
    /// All families in fused order (GDN `qkv|z|a|b`, then QSA `q|k|v|idx`).
    pub const ALL: [Family; 8] = [
        Family::GdnQkv,
        Family::GdnZ,
        Family::GdnA,
        Family::GdnB,
        Family::QsaQ,
        Family::QsaK,
        Family::QsaV,
        Family::QsaIdx,
    ];

    /// Position in [`Family::ALL`]; also the bit of the family in a [`FamilyMask`].
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The shape the family belongs to.
    pub const fn shape(self) -> Shape {
        match self {
            Family::GdnQkv | Family::GdnZ | Family::GdnA | Family::GdnB => Shape::GdnIn,
            _ => Shape::QsaIn,
        }
    }

    /// Short name used in errors and logs.
    pub const fn name(self) -> &'static str {
        match self {
            Family::GdnQkv => "gdn_qkv",
            Family::GdnZ => "gdn_z",
            Family::GdnA => "gdn_a",
            Family::GdnB => "gdn_b",
            Family::QsaQ => "qsa_q",
            Family::QsaK => "qsa_k",
            Family::QsaV => "qsa_v",
            Family::QsaIdx => "qsa_idx",
        }
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Set of families that run on the NPU (bit `Family::index()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FamilyMask(u8);

impl FamilyMask {
    pub const NONE: FamilyMask = FamilyMask(0);
    pub const ALL: FamilyMask = FamilyMask(0xFF);
    /// The four GDN families.
    pub const GDN: FamilyMask = FamilyMask(0x0F);
    /// The four QSA families.
    pub const QSA: FamilyMask = FamilyMask(0xF0);

    pub const fn from_bits(bits: u8) -> Self {
        FamilyMask(bits)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, family: Family) -> bool {
        self.0 & (1 << family.index()) != 0
    }

    /// This mask plus `family`.
    pub const fn with(self, family: Family) -> Self {
        FamilyMask(self.0 | (1 << family.index()))
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for FamilyMask {
    type Output = FamilyMask;
    fn bitor(self, rhs: FamilyMask) -> FamilyMask {
        FamilyMask(self.0 | rhs.0)
    }
}

impl From<Family> for FamilyMask {
    fn from(family: Family) -> Self {
        FamilyMask(1 << family.index())
    }
}

impl BitOr<Family> for FamilyMask {
    type Output = FamilyMask;
    fn bitor(self, rhs: Family) -> FamilyMask {
        self.with(rhs)
    }
}

impl BitOr for Family {
    type Output = FamilyMask;
    fn bitor(self, rhs: Family) -> FamilyMask {
        FamilyMask::from(self).with(rhs)
    }
}

/// Fused column map: for each selected family, `(family, first fused column, columns)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColumnMap {
    pub parts: Vec<(Family, u32, u32)>,
}

impl ColumnMap {
    /// Live columns (sum of the selected families' columns).
    pub fn useful_cols(&self) -> usize {
        self.parts.iter().map(|&(_, _, cols)| cols as usize).sum()
    }

    /// Live columns rounded up to whole panels; `0` when nothing is selected.
    pub fn padded_cols(&self) -> usize {
        self.panel_count() * PANEL_COLS
    }

    /// Number of [`PANEL_COLS`]-wide panels.
    pub fn panel_count(&self) -> usize {
        self.useful_cols().div_ceil(PANEL_COLS)
    }

    /// Family and family-local column of a fused column; `None` in the padding or out of range.
    pub fn locate(&self, fused_col: usize) -> Option<(Family, usize)> {
        self.parts.iter().find_map(|&(family, col0, cols)| {
            let (col0, cols) = (col0 as usize, cols as usize);
            (fused_col >= col0 && fused_col < col0 + cols).then(|| (family, fused_col - col0))
        })
    }

    /// Panels `floor(first selected col0 / PANEL_COLS)..ceil(last selected end / PANEL_COLS)` covering the parts
    /// whose family is in `families`. `None` when none of this map's parts is selected, or when the selected parts are
    /// not adjacent in the map's fused order (a skipped retained family sits between them).
    pub fn panel_range(&self, families: FamilyMask) -> Option<std::ops::Range<usize>> {
        let mut selected = self
            .parts
            .iter()
            .enumerate()
            .filter(|(_, &(family, _, _))| families.contains(family));
        let (first, &(_, col0, cols)) = selected.next()?;
        let (mut last, mut end) = (first, (col0 + cols) as usize);
        for (i, &(_, c, n)) in selected {
            if i != last + 1 {
                return None;
            }
            (last, end) = (i, (c + n) as usize);
        }
        Some(col0 as usize / PANEL_COLS..end.div_ceil(PANEL_COLS))
    }
}

/// A fused trunk shape: the two input shapes (`GdnIn`, `QsaIn`; 1280-column panels, K and column widths per
/// [`TrunkGeometry`]) and the two Flash-Next out-projection shapes (`GdnOut`, `QsaO`; K = 6144, N = 2560 as five
/// 512-column panels of one pass, their own program / PDI).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// GDN input projections `qkv|z|a|b` (16480 columns in Flash-Next, 12352 in the 35B).
    GdnIn,
    /// QSA input projections `q|k|v|idx` (13952 columns in Flash-Next, 9856 in the 35B).
    QsaIn,
    /// GDN out projection (`out_proj`, `[2560][6144]`).
    GdnOut,
    /// QSA attention output projection (`o_proj`, `[2560][6144]`).
    QsaO,
}

/// Reduction dimension of the out-projections.
pub const OUT_K: usize = 6144;
/// Output features of the out-projections (the model width).
pub const OUT_COLS: usize = 2560;
/// Output columns of one out-projection panel (the G80 N512 wave width).
pub const OUT_PANEL_COLS: usize = 512;
/// Panels of one out-projection (`OUT_COLS / OUT_PANEL_COLS`, one pass each).
pub const OUT_PANELS: usize = OUT_COLS / OUT_PANEL_COLS;

impl Shape {
    /// The input shapes in index order: the shapes the family masks, [`ColumnMap`]s and the in-projection programs cover.
    /// Out shapes are never part of a fused family map; see [`Shape::OUT`].
    pub const ALL: [Shape; 2] = [Shape::GdnIn, Shape::QsaIn];
    /// The out-projection shapes.
    pub const OUT: [Shape; 2] = [Shape::GdnOut, Shape::QsaO];

    /// Position in the declaration order (`0..4`); for the input shapes also the index into [`Shape::ALL`] / `PackedTrunk::map`.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// `GdnOut` / `QsaO`.
    pub const fn is_out(self) -> bool {
        matches!(self, Shape::GdnOut | Shape::QsaO)
    }

    /// Columns of one panel: [`PANEL_COLS`] (1280) or [`OUT_PANEL_COLS`] (512).
    pub const fn panel_cols(self) -> usize {
        if self.is_out() {
            OUT_PANEL_COLS
        } else {
            PANEL_COLS
        }
    }

    /// Submits per row block of one panel: always one (the whole K is accumulated on the array).
    pub const fn passes(self) -> usize {
        1
    }

    /// The shape's families in fused order (none for the out shapes: one matrix, no family fusion).
    pub const fn families(self) -> &'static [Family] {
        match self {
            Shape::GdnIn => &[Family::GdnQkv, Family::GdnZ, Family::GdnA, Family::GdnB],
            Shape::QsaIn => &[Family::QsaQ, Family::QsaK, Family::QsaV, Family::QsaIdx],
            Shape::GdnOut | Shape::QsaO => &[],
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Shape::GdnIn => "gdn_in",
            Shape::QsaIn => "qsa_in",
            Shape::GdnOut => "gdn_out",
            Shape::QsaO => "qsa_o",
        }
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fn_map(shape: Shape, mask: FamilyMask) -> ColumnMap {
        FLASH_NEXT_GEOM.column_map(shape, mask)
    }

    fn q35_map(shape: Shape, mask: FamilyMask) -> ColumnMap {
        QWEN4_35B_GEOM.column_map(shape, mask)
    }

    #[test]
    fn panel_range_selects_contiguous_groups_only() {
        let gdn = fn_map(Shape::GdnIn, FamilyMask::ALL);
        let qsa = fn_map(Shape::QsaIn, FamilyMask::ALL);
        let qkv = FamilyMask::from(Family::GdnQkv);
        assert_eq!(gdn.panel_range(qkv), Some(0..8));
        assert_eq!(gdn.panel_range(FamilyMask::from_bits(0x0e)), Some(8..13));
        assert_eq!(gdn.panel_range(FamilyMask::from_bits(0x0f)), Some(0..13));
        let q = FamilyMask::from(Family::QsaQ);
        assert_eq!(qsa.panel_range(q), Some(0..10));
        assert_eq!(qsa.panel_range(FamilyMask::from_bits(0xe0)), Some(9..11));
        assert_eq!(qsa.panel_range(FamilyMask::from_bits(0xf0)), Some(0..11));
        // A skipped retained family between two selected ones, and nothing selected.
        assert_eq!(gdn.panel_range(qkv | Family::GdnA), None);
        assert_eq!(
            gdn.panel_range(FamilyMask::from(Family::GdnZ) | Family::GdnB),
            None
        );
        assert_eq!(qsa.panel_range(q | Family::QsaIdx), None);
        assert_eq!(gdn.panel_range(FamilyMask::NONE), None);
        assert_eq!(gdn.panel_range(FamilyMask::QSA), None);
    }

    #[test]
    fn q35_panel_ranges_cover_the_group_column_ranges() {
        let gdn = q35_map(Shape::GdnIn, FamilyMask::ALL);
        let qsa = q35_map(Shape::QsaIn, FamilyMask::ALL);
        // qkv = cols 0..8192 -> panels 0..7 (6.4 rounds up); zab = cols 8192..12352 -> panels 6..10 (shares panel 6).
        assert_eq!(gdn.panel_range(Family::GdnQkv.into()), Some(0..7));
        assert_eq!(gdn.panel_range(FamilyMask::from_bits(0x0e)), Some(6..10));
        assert_eq!(gdn.panel_range(FamilyMask::from_bits(0x0f)), Some(0..10));
        // q = cols 0..8192 -> panels 0..7; kvidx = cols 8192..9856 -> panels 6..8 (the last starts at col 8960).
        assert_eq!(qsa.panel_range(Family::QsaQ.into()), Some(0..7));
        assert_eq!(qsa.panel_range(FamilyMask::from_bits(0xe0)), Some(6..8));
        assert_eq!(qsa.panel_range(FamilyMask::from_bits(0xf0)), Some(0..8));
        assert_eq!(7 * PANEL_COLS, 8960);
        assert_eq!(gdn.panel_range(Family::GdnQkv | Family::GdnA), None);
        assert_eq!(qsa.panel_range(Family::QsaQ | Family::QsaIdx), None);
        assert_eq!(gdn.panel_range(FamilyMask::QSA), None);
    }

    #[test]
    fn family_table_and_order() {
        let names: Vec<_> = Family::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(
            names,
            ["gdn_qkv", "gdn_z", "gdn_a", "gdn_b", "qsa_q", "qsa_k", "qsa_v", "qsa_idx"]
        );
        for (i, f) in Family::ALL.iter().enumerate() {
            assert_eq!(f.index(), i);
        }
        let widths = |geom: &TrunkGeometry| {
            let sum = |shape: Shape| -> usize {
                shape.families().iter().map(|&f| geom.family_cols(f)).sum()
            };
            (sum(Shape::GdnIn), sum(Shape::QsaIn))
        };
        assert_eq!(widths(&FLASH_NEXT_GEOM), (16480, 13952));
        assert_eq!(widths(&QWEN4_35B_GEOM), (12352, 9856));
        for shape in Shape::ALL {
            assert_eq!(Shape::ALL[shape.index()], shape);
            for f in shape.families() {
                assert_eq!(f.shape(), shape);
            }
        }
    }

    #[test]
    fn mask_bits_and_ops() {
        assert_eq!(FamilyMask::default(), FamilyMask::NONE);
        assert!(FamilyMask::NONE.is_empty());
        assert_eq!(FamilyMask::GDN | FamilyMask::QSA, FamilyMask::ALL);
        assert_eq!(FamilyMask::ALL.bits(), 0xFF);
        for f in Family::ALL {
            assert!(FamilyMask::ALL.contains(f));
            assert!(!FamilyMask::NONE.contains(f));
            assert_eq!(FamilyMask::GDN.contains(f), f.shape() == Shape::GdnIn);
            assert_eq!(FamilyMask::QSA.contains(f), f.shape() == Shape::QsaIn);
            let m = FamilyMask::from(f);
            assert_eq!(m.bits().count_ones(), 1);
            assert!(m.contains(f));
        }
        let m = FamilyMask::from(Family::GdnZ).with(Family::QsaIdx);
        assert_eq!(m, FamilyMask::from_bits(0b1000_0010));
        assert_eq!(m, Family::GdnZ | Family::QsaIdx);
        assert!(m.contains(Family::GdnZ) && m.contains(Family::QsaIdx));
        assert!(!m.contains(Family::GdnA));
    }

    #[test]
    fn full_shapes_match_design_arithmetic() {
        let g = fn_map(Shape::GdnIn, FamilyMask::ALL);
        assert_eq!(g.useful_cols(), 16480);
        assert_eq!(g.panel_count(), 13);
        assert_eq!(g.padded_cols(), 16640);
        assert_eq!(
            g.parts,
            [
                (Family::GdnQkv, 0, 10240),
                (Family::GdnZ, 10240, 6144),
                (Family::GdnA, 16384, 48),
                (Family::GdnB, 16432, 48),
            ]
        );
        let q = fn_map(Shape::QsaIn, FamilyMask::ALL);
        assert_eq!(q.useful_cols(), 13952);
        assert_eq!(q.panel_count(), 11);
        assert_eq!(q.padded_cols(), 14080);
        assert_eq!(
            q.parts,
            [
                (Family::QsaQ, 0, 12288),
                (Family::QsaK, 12288, 512),
                (Family::QsaV, 12800, 512),
                (Family::QsaIdx, 13312, 640),
            ]
        );
    }

    #[test]
    fn q35_full_shapes_match_design_arithmetic() {
        let g = q35_map(Shape::GdnIn, FamilyMask::ALL);
        assert_eq!(g.useful_cols(), 12352);
        assert_eq!(g.panel_count(), 10);
        assert_eq!(g.padded_cols(), 12800);
        assert_eq!(
            g.parts,
            [
                (Family::GdnQkv, 0, 8192),
                (Family::GdnZ, 8192, 4096),
                (Family::GdnA, 12288, 32),
                (Family::GdnB, 12320, 32),
            ]
        );
        let q = q35_map(Shape::QsaIn, FamilyMask::ALL);
        assert_eq!(q.useful_cols(), 9856);
        assert_eq!(q.panel_count(), 8);
        assert_eq!(q.padded_cols(), 10240);
        assert_eq!(
            q.parts,
            [
                (Family::QsaQ, 0, 8192),
                (Family::QsaK, 8192, 512),
                (Family::QsaV, 8704, 512),
                (Family::QsaIdx, 9216, 640),
            ]
        );
        // Masked: qkv alone is 6.4 panels; a|b alone is one mostly-padded panel.
        let m = q35_map(Shape::GdnIn, Family::GdnQkv.into());
        assert_eq!(
            (m.useful_cols(), m.panel_count(), m.padded_cols()),
            (8192, 7, 8960)
        );
        let m = q35_map(Shape::GdnIn, Family::GdnA | Family::GdnB);
        assert_eq!(
            (m.useful_cols(), m.panel_count(), m.padded_cols()),
            (64, 1, 1280)
        );
        assert_eq!(q35_map(Shape::GdnIn, FamilyMask::QSA), ColumnMap::default());
    }

    #[test]
    fn masked_maps_are_contiguous_and_shape_local() {
        // The other shape's bits never leak in.
        assert_eq!(fn_map(Shape::GdnIn, FamilyMask::QSA), ColumnMap::default());
        let m = Family::GdnZ | Family::GdnB | Family::QsaQ;
        let g = fn_map(Shape::GdnIn, m);
        assert_eq!(g.parts, [(Family::GdnZ, 0, 6144), (Family::GdnB, 6144, 48)]);
        assert_eq!(g.useful_cols(), 6192);
        assert_eq!(g.panel_count(), 5);
        assert_eq!(g.padded_cols(), 6400);
        let q = fn_map(Shape::QsaIn, m);
        assert_eq!(q.parts, [(Family::QsaQ, 0, 12288)]);
        assert_eq!(q.panel_count(), 10);
        assert_eq!(q.padded_cols(), 12800);
    }

    #[test]
    fn empty_selection_has_zero_panels() {
        for geom in TrunkGeometry::all() {
            for shape in Shape::ALL {
                let m = geom.column_map(shape, FamilyMask::NONE);
                assert!(m.parts.is_empty());
                assert_eq!(m.useful_cols(), 0);
                assert_eq!(m.panel_count(), 0);
                assert_eq!(m.padded_cols(), 0);
                assert_eq!(m.locate(0), None);
            }
        }
    }

    #[test]
    fn exact_panel_boundary_has_no_padding() {
        // qkv alone is eight panels exactly (no padding); a/b alone is one mostly-padded panel.
        let m = fn_map(Shape::GdnIn, Family::GdnQkv.into());
        assert_eq!(m.useful_cols(), 10240);
        assert_eq!(m.panel_count(), 8);
        assert_eq!(m.padded_cols(), 10240);
        let m = fn_map(Shape::GdnIn, Family::GdnA | Family::GdnB);
        assert_eq!(
            (m.useful_cols(), m.panel_count(), m.padded_cols()),
            (96, 1, 1280)
        );
    }

    #[test]
    fn locate_maps_fused_columns() {
        let q = fn_map(Shape::QsaIn, FamilyMask::QSA);
        assert_eq!(q.locate(0), Some((Family::QsaQ, 0)));
        assert_eq!(q.locate(12287), Some((Family::QsaQ, 12287)));
        assert_eq!(q.locate(12288), Some((Family::QsaK, 0)));
        assert_eq!(q.locate(12800), Some((Family::QsaV, 0)));
        assert_eq!(q.locate(13311), Some((Family::QsaV, 511)));
        assert_eq!(q.locate(13312), Some((Family::QsaIdx, 0)));
        assert_eq!(q.locate(13951), Some((Family::QsaIdx, 639)));
        // Padding and beyond.
        assert_eq!(q.locate(13952), None);
        assert_eq!(q.locate(14079), None);
        assert_eq!(q.locate(usize::MAX), None);
        // Masked: columns shift down.
        let m = fn_map(Shape::QsaIn, Family::QsaK | Family::QsaIdx);
        assert_eq!(m.locate(511), Some((Family::QsaK, 511)));
        assert_eq!(m.locate(512), Some((Family::QsaIdx, 0)));
        assert_eq!(m.locate(1151), Some((Family::QsaIdx, 639)));
        assert_eq!(m.locate(1152), None);
        // 35B: k|v|idx start at col 8192, idx at 9216.
        let q = q35_map(Shape::QsaIn, FamilyMask::QSA);
        assert_eq!(q.locate(8191), Some((Family::QsaQ, 8191)));
        assert_eq!(q.locate(8192), Some((Family::QsaK, 0)));
        assert_eq!(q.locate(9216), Some((Family::QsaIdx, 0)));
        assert_eq!(q.locate(9855), Some((Family::QsaIdx, 639)));
        assert_eq!(q.locate(9856), None);
    }

    #[test]
    fn stage_map_groups_are_contiguous_ranges_of_the_fused_shapes() {
        for geom in TrunkGeometry::all() {
            let stage = geom.stage;
            stage.validate().unwrap();
            let all = FamilyMask::from(stage.all());
            assert_eq!(all, FamilyMask::ALL);
            for (bit, group) in stage.groups.iter().enumerate() {
                let mask = FamilyMask::from(stage.subset(1 << bit));
                let shape = Shape::ALL[group.kind];
                assert!(geom.column_map(shape, all).panel_range(mask).is_some());
                assert!(Family::ALL
                    .iter()
                    .all(|f| !mask.contains(*f) || f.shape() == shape));
            }
        }
    }

    #[test]
    fn out_shapes_are_five_512_column_panels_of_one_pass() {
        assert_eq!(Shape::OUT, [Shape::GdnOut, Shape::QsaO]);
        assert_eq!(Shape::ALL.map(Shape::index), [0, 1]);
        assert_eq!(Shape::OUT.map(Shape::index), [2, 3]);
        for shape in Shape::OUT {
            assert!(shape.is_out());
            assert_eq!(
                (OUT_K, shape.panel_cols(), OUT_PANELS, shape.passes()),
                (6144, 512, 5, 1)
            );
            assert_eq!(OUT_PANELS * shape.panel_cols(), OUT_COLS);
            assert!(shape.families().is_empty());
            for geom in TrunkGeometry::all() {
                assert!(geom.column_map(shape, FamilyMask::ALL).parts.is_empty());
                assert_eq!((geom.panels(shape), geom.pitch(shape)), (0, 0));
            }
        }
        for shape in Shape::ALL {
            assert!(!shape.is_out());
            assert_eq!(shape.panel_cols(), PANEL_COLS);
        }
        assert_eq!(
            (Shape::GdnOut.name(), Shape::QsaO.name()),
            ("gdn_out", "qsa_o")
        );
    }

    #[test]
    fn geometry_values_match_the_documented_dimensions() {
        let f = &FLASH_NEXT_GEOM;
        assert_eq!((f.k(), TRUNK_K), (2560, 2560));
        assert_eq!((f.layers(Shape::GdnIn), f.layers(Shape::QsaIn)), (36, 12));
        assert_eq!((f.panels(Shape::GdnIn), f.panels(Shape::QsaIn)), (13, 11));
        assert_eq!(
            (f.pitch(Shape::GdnIn), f.pitch(Shape::QsaIn)),
            (16640, 14080)
        );
        assert!(f.has_out_projections());
        let q = &QWEN4_35B_GEOM;
        assert_eq!((q.k(), TRUNK_K_35B), (2048, 2048));
        assert_eq!((q.layers(Shape::GdnIn), q.layers(Shape::QsaIn)), (30, 10));
        assert_eq!((q.panels(Shape::GdnIn), q.panels(Shape::QsaIn)), (10, 8));
        assert_eq!(
            (q.pitch(Shape::GdnIn), q.pitch(Shape::QsaIn)),
            (12800, 10240)
        );
        assert!(!q.has_out_projections());
        assert_ne!(f, q);
        assert_eq!(f, &FLASH_NEXT_GEOM);
        for geom in TrunkGeometry::all() {
            // One K for both kinds; the family table lines up with `Family::ALL` and the shapes' kinds.
            assert_eq!(geom.stage.kinds[0].in_k, geom.stage.kinds[1].in_k);
            for family in Family::ALL {
                let decl = &geom.stage.families[family.index()];
                assert_eq!(decl.name, family.name());
                assert_eq!(decl.kind, family.shape().index());
                assert_eq!(decl.cols, geom.family_cols(family));
            }
        }
    }

    #[test]
    fn profile_selects_geometry_and_the_exact_model_dimensions() {
        let pick = |profile: &Qwen4Profile, hidden, gdn, qsa| {
            TrunkGeometry::select(profile, hidden, gdn, qsa).map(|g| g.id)
        };
        for profile in [
            Qwen4Profile::FlashNext,
            Qwen4Profile::FlashNextArOnly,
            Qwen4Profile::FlashNextStockMtp,
        ] {
            assert_eq!(pick(&profile, 2560, 36, 12), Ok(GeometryId::FlashNext));
            assert!(pick(&profile, 2048, 36, 12).is_err());
            assert!(pick(&profile, 2560, 30, 10).is_err());
        }
        assert_eq!(
            pick(&Qwen4Profile::Moe35bA3b, 2048, 30, 10),
            Ok(GeometryId::Qwen4_35bA3b)
        );
        // Wrong K, wrong layer counts, and the other geometry's dimensions under this profile all refuse.
        let err = pick(&Qwen4Profile::Moe35bA3b, 2560, 30, 10).unwrap_err();
        assert!(err.contains("K=2048") && err.contains("2560"), "{err}");
        let err = pick(&Qwen4Profile::Moe35bA3b, 2048, 36, 12).unwrap_err();
        assert!(err.contains("30 GDN + 10 QSA"), "{err}");
        assert!(pick(&Qwen4Profile::Moe35bA3b, 2048, 30, 9).is_err());
        assert!(pick(&Qwen4Profile::Moe35bA3b, 2048, 0, 0).is_err());
        assert_eq!(
            TrunkGeometry::for_profile(&Qwen4Profile::Moe35bA3b).map(|g| g.id),
            Some(GeometryId::Qwen4_35bA3b)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn transport_shapes_agree_with_the_geometry() {
        use railgun::npu::trunk::Shape as T;
        for geom in TrunkGeometry::all() {
            for shape in Shape::ALL {
                let t = geom.transport(shape);
                assert_eq!(t.k(), geom.k(), "{} {shape}", geom.name);
                assert_eq!(t.panels(), geom.panels(shape), "{} {shape}", geom.name);
                assert_eq!(t.pitch(), geom.pitch(shape), "{} {shape}", geom.name);
                assert!(!t.is_n512());
                assert_eq!(geom.shape_of_transport(t), Some(shape));
            }
        }
        assert_eq!(FLASH_NEXT_GEOM.transport(Shape::GdnOut), T::GdnOut);
        assert_eq!(FLASH_NEXT_GEOM.transport(Shape::QsaO), T::QsaO);
        assert_eq!(QWEN4_35B_GEOM.transport(Shape::GdnIn), T::Q35GdnIn);
        assert_eq!(QWEN4_35B_GEOM.transport(Shape::QsaIn), T::Q35QsaIn);
        // Another geometry's transport shape is not this geometry's.
        assert_eq!(FLASH_NEXT_GEOM.shape_of_transport(T::Q35GdnIn), None);
        assert_eq!(QWEN4_35B_GEOM.shape_of_transport(T::GdnIn), None);
        assert_eq!(QWEN4_35B_GEOM.shape_of_transport(T::GdnOut), None);
    }
}
