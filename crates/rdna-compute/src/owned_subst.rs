// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Call-scoped substitution set of the owned Inkling-2 decode program (exact gfx1100 M4b, and exact gfx1151
//! Halo, lab; see [`OwnedArch`]).
//!
//! The owned program is collected from the real frozen decode body through the plan sink, with these
//! launch seams answering with their owned variant instead of the incumbent kernel:
//!
//! | seam | owned variant |
//! |---|---|
//! | `inkling2_fz_mix_norm_rot[_q8]` | the M1 mix PeaceMaker twin family (11 pinned objects) |
//! | `inkling2_gemm_hilo_f32` / `inkling2_control_up_blend_hilo` | the hi/lo PM twins through the fail-closed host classification ([`hilo_engine`]), the sink through `inkling2_gemm_hilo_f32_r1_own_gfx11` |
//! | `inkling2_attn_decode_fa2_pos[_q8]` | the owned FA2 partial |
//! | `inkling2_fz_attn_post_decode` | the owned attention epilogue |
//! | `inkling2_fz_route_row` | the owned top-k + producer pair (exact gfx1201: or, behind the lab switch [`RouteRowMode::Fused`], the guarded one-launch owned row) |
//! | `inkling2_fz_gemv_segs` | (Halo only) the by-value-flattened `inkling2_fz_gemv_mq4v2_segs_flat` |
//! | `inkling2_router_f16_set` (one row) | (Halo and gfx1100) the PeaceMaker router twin, one launch for the incumbent `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair: `inkling2_router_f16_set_pm_gfx1151` on Halo, `inkling2_router_f16_set_pm_gfx1100` on gfx1100 |
//!
//! The set lives in a thread-local scope guarded by an RAII value ([`OwnedSubstGuard`]): it is cleared on
//! drop and on unwind, a nested scope is refused, and nothing is written to the `Gpu` or to a load. With
//! no scope every seam runs its incumbent path byte for byte. Entering the scope while a Redline recorder
//! window or a graph capture is open is an error, and the recorder refuses to open (or to record an owned
//! symbol) while a scope is active, so no owned object can enter a Redline tape.
//!
//! The PM twin objects are embedded with their certification pins ([`crate::owned_pm_objects`]) and are
//! registered through [`Gpu::railgun_register_pinned_object`], which admits each receipt against the exact
//! bytes and the pin and proves the loaded symbol owner.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;

use hip_bridge::{HipError, HipResult};
use railgun::kernel::NodeFacts;

use crate::arch_caps::ArchCaps;
use crate::dispatch::{Gpu, GpuTensor, ReplayLaunchBindings};
use crate::inkling2_attention::{
    INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201, INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
    INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11, INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
    INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC, INKLING2_ATTN_FA2_POS_FLAT_GFX1201_MODULE,
    INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC, INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_MODULE,
    INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC, INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
    INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC, INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
};
use crate::inkling2_fuse_post::{
    INKLING2_FUSE_POST_OWN_HIP_SRC, INKLING2_FUSE_POST_OWN_MODULE, INKLING2_FZ_ATTN_POST_DECODE_OWN,
};
use crate::inkling2_fuse_row::{
    INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC, INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE,
    INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC, INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
    INKLING2_FUSE_ROW_SEGS_FLAT_GFX11_HIP_SRC, INKLING2_FUSE_ROW_SEGS_FLAT_MODULE,
    INKLING2_FZ_GEMV_SEGS_FLAT, INKLING2_FZ_ROUTE_PROD_OWN, INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
    INKLING2_FZ_ROUTE_TOPK_OWN,
};
use crate::inkling2_fuse_row::{
    INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC, INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
};
use crate::inkling2_hilo::{
    HiloWeights, Inkling2HiloBlend, Inkling2HiloGemm, INKLING2_HILO_MAX_PROBLEMS,
    INKLING2_HILO_SINK_GFX11_HIP_SRC, INKLING2_HILO_SINK_GFX11_MODULE,
    INKLING2_HILO_SINK_GFX11_SYMBOL, INKLING2_HILO_SINK_K, INKLING2_HILO_SINK_M,
};
use crate::inkling2_mix_pm::Entry as MixEntry;
use crate::moe_grouped_qt44_iu4::expert_m1;
use crate::owned_pm_objects as obj;

/// One substitutable seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subst {
    Mix,
    Hilo,
    AttnPartial,
    AttnPost,
    RouteRow,
    Sink,
    /// The one-row projections' multi-segment GEMV (`inkling2_fz_gemv_segs`): the flat twin. Halo only.
    Segs,
    /// The routed-expert launches `moe_grouped_qt44_a8_sym_*`: the one-row EXPERT-M1 twin replaces the
    /// incumbent inside the scope (exact gfx1151 only: gfx1100 and gfx1201 bind it as a product default, and
    /// the M4b set does not name this seam).
    Experts,
    /// The one-row router projection (`Gpu::inkling2_router_f16_set` at `n == 1`): the PeaceMaker router twin
    /// replaces the `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair inside the scope (exact gfx1151 and exact
    /// gfx1100, each with its own pinned object; gfx1201 does not name this seam).
    Router,
}

/// The bit of an [`OwnedSubstSet`] that marks it as a Halo (exact gfx1151) set.
const HALO_TAG: u16 = 1 << 15;

/// The bit of an [`OwnedSubstSet`] that marks it as an R9700 (exact gfx1201) set.
const R9_TAG: u16 = 1 << 14;

/// The exact cards the owned decode program is built for. Everything else is refused.
///
/// * `Gfx1100`: the M4b program (lab, G4 attach with the pinned gfx1100 table).
/// * `Gfx1151`: the Halo program (lab only, strict `UnreceiptedSystem` plan with the I2 Halo lowerer; no G4
///   table exists and none is attached).
/// * `Gfx1201`: the R9700 program (lab only; strict `UnreceiptedSystem` on the exact-gfx1201 product table, or
///   the G4 attach with the pinned gfx1201 table, which keeps every System the plan derives).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnedArch {
    Gfx1100,
    Gfx1151,
    Gfx1201,
}

impl OwnedArch {
    /// Every admitted card.
    pub const ALL: [Self; 3] = [Self::Gfx1100, Self::Gfx1151, Self::Gfx1201];

    /// Exact arch name only (`gfx1151x`, `gfx1150`, `gfx1200`, ... are `None`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "gfx1100" => Some(Self::Gfx1100),
            "gfx1151" => Some(Self::Gfx1151),
            "gfx1201" => Some(Self::Gfx1201),
            _ => None,
        }
    }

    pub fn of(caps: &ArchCaps) -> Option<Self> {
        if caps.is_gfx1100() {
            Some(Self::Gfx1100)
        } else if caps.is_gfx1151() {
            Some(Self::Gfx1151)
        } else if caps.is_gfx1201() {
            Some(Self::Gfx1201)
        } else {
            None
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Gfx1100 => "gfx1100",
            Self::Gfx1151 => "gfx1151",
            Self::Gfx1201 => "gfx1201",
        }
    }

    /// The seams this arch's owned program substitutes.
    pub const fn substs(self) -> OwnedSubstSet {
        match self {
            Self::Gfx1100 => OwnedSubstSet::M4B,
            Self::Gfx1151 => OwnedSubstSet::HALO,
            Self::Gfx1201 => OwnedSubstSet::R9,
        }
    }

    /// The substitution set the owned program of this arch is collected and censused under: [`Self::substs`],
    /// except that on gfx1151 the router seam is off when [`halo_router_pm_selected`] says so (the lab A/B
    /// lever: the closure program with the incumbent `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair).
    pub fn scope_substs(self) -> OwnedSubstSet {
        match self {
            Self::Gfx1151 if !halo_router_pm_selected() => {
                OwnedSubstSet::HALO.without(Subst::Router)
            }
            _ => self.substs(),
        }
    }

    /// Whether the owned program of this arch attaches a G4 table. gfx1100 and gfx1201 have one pinned
    /// (`railgun::g4`); gfx1151 is strict `UnreceiptedSystem` and never attaches.
    pub const fn attaches_g4(self) -> bool {
        matches!(self, Self::Gfx1100 | Self::Gfx1201)
    }

    /// Whether `set` may be entered on this arch: a Halo-tagged subset of [`OwnedSubstSet::HALO`] on gfx1151
    /// only; an R9-tagged subset of [`OwnedSubstSet::R9`] on gfx1201 only; an untagged subset of
    /// [`OwnedSubstSet::M4B`] on gfx1100 only.
    pub fn admits(self, set: OwnedSubstSet) -> bool {
        let own = self.substs().raw();
        let tag = match self {
            Self::Gfx1100 => 0,
            Self::Gfx1151 => HALO_TAG,
            Self::Gfx1201 => R9_TAG,
        };
        set.raw() & (HALO_TAG | R9_TAG) == tag && set.raw() & !own == 0
    }

    /// The scope check of [`Gpu::owned_subst_enter`] without a device: `arch` is the device's
    /// [`OwnedArch::of`], `device` its name for the message.
    pub fn admit_scope(
        arch: Option<Self>,
        device: &str,
        set: OwnedSubstSet,
    ) -> Result<Self, String> {
        let Some(arch) = arch else {
            return Err(format!(
                "owned substitution: exact gfx1100, gfx1151 or gfx1201 only, this device is {device}"
            ));
        };
        if !arch.admits(set) {
            return Err(format!(
                "owned substitution: this substitution set is not the {} owned set",
                arch.name()
            ));
        }
        Ok(arch)
    }

    /// Whether `symbol` (or the loaded object digest) is an owned object of this arch.
    pub fn is_owned_object(self, symbol: &str, digest_hex: Option<&str>) -> bool {
        match self {
            Self::Gfx1100 => is_m4b_owned_object(symbol, digest_hex),
            Self::Gfx1151 => is_halo_owned_object(symbol, digest_hex),
            Self::Gfx1201 => is_r9_owned_object(symbol, digest_hex),
        }
    }
}

/// A set of [`Subst`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnedSubstSet(u16);

impl OwnedSubstSet {
    pub const NONE: Self = Self(0);
    /// The seams of the M4b owned program (exact gfx1100): the first six, plus the router twin
    /// ([`Subst::Router`]). It does not name the Halo-only seams (`Segs`, `Experts`).
    pub const M4B: Self = Self(0b11_1111 | (1 << Subst::Router as u8));
    /// The seams the exact-gfx1151 (Halo) owned program substitutes: the mix family, the owned FA2 partial,
    /// the owned attention epilogue, the owned sink, the hi/lo flat down and up+blend objects, the experts
    /// (the one-row M1 twin) and the router projection (the one-launch PM twin). The Halo tag bit marks the
    /// set as Halo's, so [`OwnedArch::admit_scope`] refuses it on any other card and refuses [`Self::M4B`] on
    /// this one. Each closed family adds its seam here (see
    /// [`HALO_HIPCC_OBJECTS`]). On Halo `Subst::Hilo` is the by-value-flattened hipcc down and up+blend objects
    /// ([`halo_hilo_down_engine`]), not the gfx1100 PM twins.
    pub const HALO: Self = Self(
        HALO_TAG
            | (1 << Subst::Mix as u8)
            | (1 << Subst::Hilo as u8)
            | (1 << Subst::AttnPartial as u8)
            | (1 << Subst::AttnPost as u8)
            | (1 << Subst::RouteRow as u8)
            | (1 << Subst::Sink as u8)
            | (1 << Subst::Segs as u8)
            | (1 << Subst::Experts as u8)
            | (1 << Subst::Router as u8),
    );

    /// The seams the exact-gfx1201 (R9700) owned program substitutes. The R9 tag bit marks the set as the
    /// R9700's, so [`OwnedArch::admit_scope`] refuses it on any other card and refuses [`Self::M4B`] and
    /// [`Self::HALO`] on this one. The route-row pair (admitted on gfx1201 by `railgun-cert`), the mix family,
    /// the flat FA2 partial, the owned attention epilogue, the hi/lo flat objects ([`r9_hilo_down_engine`]),
    /// the flat segs GEMV and the experts are the seams today; each closed family adds its seam here and its
    /// object to [`R9_PINNED_OBJECTS`] / [`R9_HIPCC_OBJECTS`]. The experts seam changes no object on this card:
    /// gfx1201 binds the EXPERT-M1 twin as its product default, the scope only names the seam and registers the
    /// two M1 entries.
    pub const R9: Self = Self(
        R9_TAG
            | (1 << Subst::RouteRow as u8)
            | (1 << Subst::Mix as u8)
            | (1 << Subst::AttnPartial as u8)
            | (1 << Subst::AttnPost as u8)
            | (1 << Subst::Hilo as u8)
            | (1 << Subst::Segs as u8)
            | (1 << Subst::Experts as u8),
    );

    fn bit(s: Subst) -> u16 {
        1 << (s as u8)
    }

    /// This set without `s` (lab A/B of one seam: the Halo program without the router twin is the closure's).
    pub fn without(self, s: Subst) -> Self {
        Self(self.0 & !Self::bit(s))
    }

    pub fn with(self, s: Subst) -> Self {
        Self(self.0 | Self::bit(s))
    }

    pub(crate) fn raw(self) -> u16 {
        self.0
    }

    pub fn contains(self, s: Subst) -> bool {
        self.0 & Self::bit(s) != 0
    }
}

/// Which route-row closure the owned program of exact gfx1201 launches. [`Self::Split`] (the default) is the
/// owned top-k + producer pair, whose producer is the sealed-table `Conditional` (+48 launches per token);
/// [`Self::Fused`] is the guarded one-launch row (`inkling2_fz_route_row_f32_own_gfx11`, the same table seal
/// at kernarg +80), selected by the lab switch of the route-row seam
/// ([`crate::inkling2_fuse_row::route_row_fused_selected`], `HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED=1`: the one
/// switch of every owned scope). The mode is fixed when the gfx1201 tables are registered
/// ([`OwnedTables::route_row_mode`]) and the census of the collected body follows it; the other arches'
/// registrations are always [`Self::Split`] (the gfx1100 scope reads the switch itself).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteRowMode {
    #[default]
    Split,
    Fused,
}

impl RouteRowMode {
    /// The mode `arch` runs when the lab switch is `requested`: fused on exact gfx1201 only.
    pub const fn of(arch: OwnedArch, requested: bool) -> Self {
        if requested && matches!(arch, OwnedArch::Gfx1201) {
            Self::Fused
        } else {
            Self::Split
        }
    }
}

/// The registered PM objects of the scope: the mix family entries and the facts of every pinned object.
pub struct OwnedTables {
    mix: Arc<[MixEntry]>,
    /// `(artifact sha256, symbol, facts)` of every pinned PM object, in registration order.
    pinned: Vec<(String, String, Arc<NodeFacts>)>,
    /// The route-row closure the scope launches (gfx1201 only is ever [`RouteRowMode::Fused`]).
    route: RouteRowMode,
}

impl OwnedTables {
    /// The facts of a pinned PM object by its exact artifact digest and symbol.
    pub fn pinned_facts(&self, sha256_hex: &str, symbol: &str) -> Option<Arc<NodeFacts>> {
        self.pinned
            .iter()
            .find(|(s, y, _)| s == sha256_hex && y == symbol)
            .map(|(_, _, f)| Arc::clone(f))
    }

    /// `(sha256, symbol)` of every pinned PM object.
    pub fn pinned_objects(&self) -> Vec<(String, String)> {
        self.pinned
            .iter()
            .map(|(s, y, _)| (s.clone(), y.clone()))
            .collect()
    }

    /// The route-row closure of this registration; the census of a body collected under these tables is the
    /// one of this mode.
    pub fn route_row_mode(&self) -> RouteRowMode {
        self.route
    }

    pub(crate) fn mix(&self) -> &Arc<[MixEntry]> {
        &self.mix
    }
}

struct Scope {
    set: OwnedSubstSet,
    tables: Arc<OwnedTables>,
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

/// Clears the scope on drop (also while unwinding). `!Send`: the scope is the entering thread's.
#[must_use = "the scope ends when the guard is dropped"]
pub struct OwnedSubstGuard {
    _not_send: PhantomData<*const ()>,
}

impl Drop for OwnedSubstGuard {
    fn drop(&mut self) {
        // `try_with` + `try_borrow_mut`: never panic inside a drop during unwind or thread teardown.
        let _ = SCOPE.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut() {
                *s = None;
            }
        });
    }
}

/// Lab A/B kill switch of the Halo router seam: `HIPFIRE_LAB_INKLING2_HALO_ROUTER_PM=0` (read once per
/// process, default on) collects the exact-gfx1151 owned program without the router twin, i.e. the closure
/// program with the incumbent `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair per visit. Lab builds only: a
/// product build never reads it and always binds the twin.
#[cfg(feature = "lab")]
pub const HALO_ROUTER_PM_ENV: &str = "HIPFIRE_LAB_INKLING2_HALO_ROUTER_PM";

/// Whether the Halo owned program binds the router twin: always, in a product build. A lab build reads
/// [`HALO_ROUTER_PM_ENV`] (default yes).
pub fn halo_router_pm_selected() -> bool {
    #[cfg(feature = "lab")]
    {
        static SELECTED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            halo_router_pm_flag(
                hipfire_config::developer_var(HALO_ROUTER_PM_ENV)
                    .ok()
                    .as_deref(),
            )
        });
        *SELECTED
    }
    #[cfg(not(feature = "lab"))]
    {
        true
    }
}

#[cfg(feature = "lab")]
fn halo_router_pm_flag(v: Option<&str>) -> bool {
    v != Some("0")
}

/// Whether an owned substitution scope is active on this thread.
pub fn scope_active() -> bool {
    SCOPE.with(|s| s.borrow().is_some())
}

/// Whether the active scope substitutes `s` (`false` with no scope).
pub(crate) fn active(s: Subst) -> bool {
    SCOPE.with(|sc| sc.borrow().as_ref().is_some_and(|sc| sc.set.contains(s)))
}

/// The mix family entries of the active scope when it substitutes the mix seam.
pub(crate) fn mix_entries() -> Option<Arc<[MixEntry]>> {
    SCOPE.with(|sc| {
        sc.borrow()
            .as_ref()
            .filter(|sc| sc.set.contains(Subst::Mix))
            .map(|sc| Arc::clone(sc.tables.mix()))
    })
}

/// Symbols of the owned objects. A Redline recorder must never record one.
const OWNED_SYMBOLS: &[&str] = &[
    INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
    INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
    INKLING2_FZ_ATTN_POST_DECODE_OWN,
    INKLING2_FZ_ROUTE_TOPK_OWN,
    INKLING2_FZ_ROUTE_PROD_OWN,
    INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
    INKLING2_HILO_SINK_GFX11_SYMBOL,
    obj::HILO_DOWN_GFX1100.symbol,
    obj::HILO_DOWN_H_GFX1100.symbol,
    obj::HILO_BLEND_GFX1100.symbol,
    obj::ROUTER_GFX1100.symbol,
];

/// Whether `symbol` (or, when known, the loaded object digest) is an M4b owned object: one of the owned
/// hipcc symbols, a pinned PM twin symbol, or a pinned PM twin digest.
pub fn is_m4b_owned_object(symbol: &str, digest_hex: Option<&str>) -> bool {
    OWNED_SYMBOLS.contains(&symbol)
        || obj::MIX_GFX1100.iter().any(|m| m.object.symbol == symbol)
        || digest_hex.is_some_and(|d| {
            d == obj::HILO_DOWN_GFX1100.sha256
                || d == obj::HILO_DOWN_H_GFX1100.sha256
                || d == obj::HILO_BLEND_GFX1100.sha256
                || d == obj::ROUTER_GFX1100.sha256
                || obj::MIX_GFX1100.iter().any(|m| m.object.sha256 == d)
        })
}

/// Whether `symbol` (or, when known, the loaded object digest) is an owned object of exact gfx1151: one of
/// the Halo mix twin symbols or digests, or an entry of [`HALO_PINNED_OBJECTS`] / [`HALO_HIPCC_OBJECTS`].
pub fn is_halo_owned_object(symbol: &str, digest_hex: Option<&str>) -> bool {
    crate::inkling2_mix_pm::OBJECTS
        .iter()
        .any(|m| m.symbol == symbol)
        || HALO_PINNED_OBJECTS.iter().any(|o| o.symbol == symbol)
        || HALO_HIPCC_OBJECTS.iter().any(|o| o.symbol == symbol)
        || digest_hex.is_some_and(|d| {
            crate::inkling2_mix_pm::OBJECTS
                .iter()
                .any(|m| m.sha256 == d)
                || HALO_PINNED_OBJECTS.iter().any(|o| o.sha256 == d)
        })
}

/// Whether `symbol` (or, when known, the loaded object digest) is a pinned PM object of the exact-gfx1151
/// owned scope that exists nowhere else ([`HALO_PINNED_OBJECTS`], the mix family excluded: that one is the
/// product eager default on Halo).
pub fn is_halo_pinned_owned_object(symbol: &str, digest_hex: Option<&str>) -> bool {
    HALO_PINNED_OBJECTS.iter().any(|o| o.symbol == symbol)
        || digest_hex.is_some_and(|d| HALO_PINNED_OBJECTS.iter().any(|o| o.sha256 == d))
}

/// The Redline recorder's ingress predicate: every M4b owned object ([`is_m4b_owned_object`]) and every
/// pinned Halo-only PM object ([`is_halo_pinned_owned_object`]) is refused, by symbol or by loaded digest, so no
/// owned object can enter a Redline tape.
pub fn is_redline_refused_object(symbol: &str, digest_hex: Option<&str>) -> bool {
    is_m4b_owned_object(symbol, digest_hex) || is_halo_pinned_owned_object(symbol, digest_hex)
}

/// A hipcc-built owned object of [`OwnedArch::Gfx1151`], loaded by [`Gpu::owned_subst_register`].
pub struct HipccObject {
    pub module: &'static str,
    pub src: &'static str,
    pub symbol: &'static str,
}

/// Pinned, receipt-carrying PM objects the exact-gfx1151 scope registers besides the mix twin family
/// (`inkling2_mix_pm::OBJECTS`). Hook: a work item that closes a family with a pinned object adds its
/// [`obj::PinnedObject`] here. Today: the one-row router twin ([`obj::ROUTER_GFX1151`], bound by
/// [`Subst::Router`]).
pub const HALO_PINNED_OBJECTS: &[&obj::PinnedObject] = &[&obj::ROUTER_GFX1151];

/// hipcc objects the exact-gfx1151 scope loads before collection. Hook: a work item that closes a family
/// with a hipcc object (own partial, post, route pair, sink, flat hi/lo, flat segs) adds its
/// [`HipccObject`] here and its seam to [`OwnedSubstSet::HALO`]. Today: the owned FA2 partials, the owned
/// attention post, the hi/lo sink, the flat segs, the two EXPERT-M1 entries (gate/up and down of one
/// module), bound by the experts seam instead of the incumbent `nt4r1`, and the qt49 (MQ3G256V2) gate/up
/// EXPERT-M1 entry that seam binds for the layers of a 3-bit-GU artifact.
pub const HALO_HIPCC_OBJECTS: &[HipccObject] = &[
    HipccObject {
        module: INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
        src: INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
        symbol: INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
    },
    HipccObject {
        module: INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
        src: INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC,
        symbol: INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
    },
    HipccObject {
        module: INKLING2_FUSE_POST_OWN_MODULE,
        src: INKLING2_FUSE_POST_OWN_HIP_SRC,
        symbol: INKLING2_FZ_ATTN_POST_DECODE_OWN,
    },
    HipccObject {
        module: INKLING2_HILO_SINK_GFX11_MODULE,
        src: INKLING2_HILO_SINK_GFX11_HIP_SRC,
        symbol: INKLING2_HILO_SINK_GFX11_SYMBOL,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_SEGS_FLAT_MODULE,
        src: INKLING2_FUSE_ROW_SEGS_FLAT_GFX11_HIP_SRC,
        symbol: INKLING2_FZ_GEMV_SEGS_FLAT,
    },
    HipccObject {
        module: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX11_MODULE,
        src: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX11_HIP_SRC,
        symbol: crate::inkling2_hilo::INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11,
    },
    HipccObject {
        module: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX11_MODULE,
        src: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX11_HIP_SRC,
        symbol: crate::inkling2_hilo::INKLING2_GEMM_HILO_H16_R1_FLAT_GFX11,
    },
    HipccObject {
        module: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX11_MODULE,
        src: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX11_HIP_SRC,
        symbol: crate::inkling2_hilo::INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX11,
    },
    HipccObject {
        module: crate::moe_grouped_qt44_iu4::EXPERT_M1_MODULE,
        src: expert_m1::SRC,
        symbol: expert_m1::SYMBOL_GU,
    },
    HipccObject {
        module: crate::moe_grouped_qt44_iu4::EXPERT_M1_MODULE,
        src: expert_m1::SRC,
        symbol: expert_m1::SYMBOL_DOWN,
    },
    HipccObject {
        module: crate::moe_grouped_qt49_a8::EXPERT_M1_QT49_MODULE,
        src: crate::moe_grouped_qt49_a8::expert_m1_qt49::SRC,
        symbol: crate::moe_grouped_qt49_a8::expert_m1_qt49::SYMBOL_GU,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
        src: INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
        symbol: INKLING2_FZ_ROUTE_TOPK_OWN,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
        src: INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
        symbol: INKLING2_FZ_ROUTE_PROD_OWN,
    },
];

/// Whether `symbol` (or, when known, the loaded object digest) is an owned object of exact gfx1201: an entry
/// of [`R9_PINNED_OBJECTS`] / [`R9_HIPCC_OBJECTS`].
pub fn is_r9_owned_object(symbol: &str, digest_hex: Option<&str>) -> bool {
    obj::MIX_GFX1201
        .iter()
        .any(|m| m.object.symbol == symbol || digest_hex == Some(m.object.sha256))
        || R9_PINNED_OBJECTS.iter().any(|o| o.symbol == symbol)
        || R9_HIPCC_OBJECTS.iter().any(|o| o.symbol == symbol)
        || digest_hex.is_some_and(|d| R9_PINNED_OBJECTS.iter().any(|o| o.sha256 == d))
}

/// Pinned, receipt-carrying PM objects the exact-gfx1201 scope registers besides the mix family
/// ([`obj::MIX_GFX1201`], registered by `inkling2_mix_pm_register_gfx1201`). Hook: any later family closed with
/// a pinned object adds its [`obj::PinnedObject`] here. Empty today.
pub const R9_PINNED_OBJECTS: &[&obj::PinnedObject] = &[];

/// hipcc objects the exact-gfx1201 scope loads before collection. Hook: a work item that closes a family with
/// a hipcc object (flat FA2 partial, own post, flat hi/lo, flat segs, the fused route row) adds its
/// [`HipccObject`] here and its seam to [`OwnedSubstSet::R9`]. Today: the flat hi/lo r1 and up+blend objects
/// (one module), the flat FA2 partials (F16 and Q8), the owned route-row pair, the owned attention epilogue
/// and the flat segs, and the guarded fused route row (launched only under [`RouteRowMode::Fused`], see
/// [`r9_object_registered`]). The experts' two EXPERT-M1 entries (gate/up and down of one module) are the
/// product default object, and the qt49 (MQ3G256V2) gate/up EXPERT-M1 entry is the twin the experts seam binds
/// for the layers of a 3-bit-GU artifact.
pub const R9_HIPCC_OBJECTS: &[HipccObject] = &[
    HipccObject {
        module: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX12_MODULE,
        src: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX12_HIP_SRC,
        symbol: crate::inkling2_hilo::INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12,
    },
    HipccObject {
        module: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX12_MODULE,
        src: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX12_HIP_SRC,
        symbol: crate::inkling2_hilo::INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12,
    },
    HipccObject {
        module: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX12_MODULE,
        src: crate::inkling2_hilo::INKLING2_HILO_FLAT_GFX12_HIP_SRC,
        symbol: crate::inkling2_hilo::INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12,
    },
    HipccObject {
        module: INKLING2_ATTN_FA2_POS_FLAT_GFX1201_MODULE,
        src: INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC,
        symbol: INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201,
    },
    HipccObject {
        module: INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_MODULE,
        src: INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC,
        symbol: INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
        src: INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
        symbol: INKLING2_FZ_ROUTE_TOPK_OWN,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
        src: INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
        symbol: INKLING2_FZ_ROUTE_PROD_OWN,
    },
    HipccObject {
        module: INKLING2_FUSE_POST_OWN_MODULE,
        src: INKLING2_FUSE_POST_OWN_HIP_SRC,
        symbol: INKLING2_FZ_ATTN_POST_DECODE_OWN,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
        src: INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
        symbol: INKLING2_FZ_GEMV_SEGS_FLAT,
    },
    HipccObject {
        module: crate::moe_grouped_qt44_iu4::EXPERT_M1_MODULE,
        src: expert_m1::SRC,
        symbol: expert_m1::SYMBOL_GU,
    },
    HipccObject {
        module: crate::moe_grouped_qt44_iu4::EXPERT_M1_MODULE,
        src: expert_m1::SRC,
        symbol: expert_m1::SYMBOL_DOWN,
    },
    // The qt49 (MQ3G256V2) gate/up EXPERT-M1 entry of a 3-bit-GU artifact: the one-row twin the experts seam
    // binds on the layers whose gate/up is native qt49 (down stays the qt44 entry above).
    HipccObject {
        module: crate::moe_grouped_qt49_a8::EXPERT_M1_QT49_MODULE,
        src: crate::moe_grouped_qt49_a8::expert_m1_qt49::SRC,
        symbol: crate::moe_grouped_qt49_a8::expert_m1_qt49::SYMBOL_GU,
    },
    HipccObject {
        module: INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE,
        src: INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC,
        symbol: INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
    },
];

/// Whether `h` is loaded for the route-row closure `route`: the pair under [`RouteRowMode::Split`], the fused
/// row under [`RouteRowMode::Fused`]; every other object is closure-independent. Recognition as an owned
/// object ([`is_r9_owned_object`]) covers every entry regardless of the mode.
pub fn r9_object_registered(h: &HipccObject, route: RouteRowMode) -> bool {
    match h.symbol {
        INKLING2_FZ_ROUTE_TOPK_OWN | INKLING2_FZ_ROUTE_PROD_OWN => route == RouteRowMode::Split,
        INKLING2_FZ_ROUTE_ROW_FUSED_OWN => route == RouteRowMode::Fused,
        _ => true,
    }
}

impl Gpu {
    /// [`Gpu::owned_subst_register`] on exact gfx1201: the 11 mix twins ([`obj::MIX_GFX1201`]), then
    /// [`R9_PINNED_OBJECTS`] (pin + receipt admitted, owner proven), then [`R9_HIPCC_OBJECTS`].
    fn owned_subst_register_r9(&mut self) -> Result<Arc<OwnedTables>, String> {
        let mut pinned = Vec::new();
        for o in R9_PINNED_OBJECTS {
            let facts = self
                .railgun_register_pinned_object(
                    o.module,
                    Arc::from(o.image),
                    o.sha256,
                    o.receipt,
                    &[o.symbol],
                )?
                .remove(0);
            pinned.push((o.sha256.to_owned(), o.symbol.to_owned(), facts));
        }
        let route = RouteRowMode::of(
            OwnedArch::Gfx1201,
            crate::inkling2_fuse_row::route_row_fused_selected(),
        );
        for h in R9_HIPCC_OBJECTS
            .iter()
            .filter(|h| r9_object_registered(h, route))
        {
            self.ensure_kernel(h.module, h.src, h.symbol)
                .map_err(|e| format!("owned substitution: load {}: {e:?}", h.symbol))?;
        }
        let (mix, mix_pinned) = self.inkling2_mix_pm_register_gfx1201()?;
        pinned.extend(mix_pinned);
        Ok(Arc::new(OwnedTables { mix, pinned, route }))
    }

    /// [`Gpu::owned_subst_register`] on exact gfx1151: the 11 Halo mix twins, then [`HALO_PINNED_OBJECTS`]
    /// (pin + receipt admitted, owner proven), then [`HALO_HIPCC_OBJECTS`].
    fn owned_subst_register_halo(&mut self) -> Result<Arc<OwnedTables>, String> {
        let (mix, mut pinned) = self.inkling2_mix_pm_register_gfx1151()?;
        for o in HALO_PINNED_OBJECTS {
            let facts = self
                .railgun_register_pinned_object(
                    o.module,
                    Arc::from(o.image),
                    o.sha256,
                    o.receipt,
                    &[o.symbol],
                )?
                .remove(0);
            pinned.push((o.sha256.to_owned(), o.symbol.to_owned(), facts));
        }
        for h in HALO_HIPCC_OBJECTS {
            self.ensure_kernel(h.module, h.src, h.symbol)
                .map_err(|e| format!("owned substitution: load {}: {e:?}", h.symbol))?;
        }
        Ok(Arc::new(OwnedTables {
            mix,
            pinned,
            route: RouteRowMode::Split,
        }))
    }
}

impl Gpu {
    /// Register the PM twin objects (mix family, hi/lo down and blend) of the exact gfx1100 and load the
    /// owned hipcc modules, outside any plan. Each pinned object is admitted against its receipt and pin and
    /// its loaded owner is proven. Nothing is bound on the `Gpu` or the load: the result is the table a scope
    /// carries.
    pub fn owned_subst_register(&mut self) -> Result<Arc<OwnedTables>, String> {
        let arch = OwnedArch::of(&self.arch_caps).ok_or_else(|| {
            format!(
                "owned substitution: exact gfx1100, gfx1151 or gfx1201 only, this device is {}",
                self.arch
            )
        })?;
        if self.plan_mode_active() {
            return Err("owned substitution: cannot register inside plan mode".into());
        }
        if arch == OwnedArch::Gfx1151 {
            return self.owned_subst_register_halo();
        }
        if arch == OwnedArch::Gfx1201 {
            return self.owned_subst_register_r9();
        }
        let (mix, mut pinned) = self.inkling2_mix_pm_register_gfx1100()?;
        for o in [
            &obj::HILO_DOWN_GFX1100,
            &obj::HILO_DOWN_H_GFX1100,
            &obj::HILO_BLEND_GFX1100,
            &obj::ROUTER_GFX1100,
        ] {
            let facts = self
                .railgun_register_pinned_object(
                    o.module,
                    Arc::from(o.image),
                    o.sha256,
                    o.receipt,
                    &[o.symbol],
                )?
                .remove(0);
            pinned.push((o.sha256.to_owned(), o.symbol.to_owned(), facts));
        }
        let load_err =
            |symbol: &str, e: HipError| format!("owned substitution: load {symbol}: {e:?}");
        self.ensure_kernel(
            INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
        )
        .map_err(|e| load_err(INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11, e))?;
        self.ensure_kernel(
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
        )
        .map_err(|e| load_err(INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8, e))?;
        self.ensure_kernel(
            INKLING2_FUSE_POST_OWN_MODULE,
            INKLING2_FUSE_POST_OWN_HIP_SRC,
            INKLING2_FZ_ATTN_POST_DECODE_OWN,
        )
        .map_err(|e| load_err(INKLING2_FZ_ATTN_POST_DECODE_OWN, e))?;
        self.ensure_kernel(
            INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
            INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
            INKLING2_FZ_ROUTE_TOPK_OWN,
        )
        .map_err(|e| load_err(INKLING2_FZ_ROUTE_TOPK_OWN, e))?;
        self.ensure_kernel(
            INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
            INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
            INKLING2_FZ_ROUTE_PROD_OWN,
        )
        .map_err(|e| load_err(INKLING2_FZ_ROUTE_PROD_OWN, e))?;
        if crate::inkling2_fuse_row::route_row_fused_selected() {
            self.ensure_kernel(
                INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE,
                INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC,
                INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
            )
            .map_err(|e| load_err(INKLING2_FZ_ROUTE_ROW_FUSED_OWN, e))?;
        }
        self.ensure_kernel(
            INKLING2_HILO_SINK_GFX11_MODULE,
            INKLING2_HILO_SINK_GFX11_HIP_SRC,
            INKLING2_HILO_SINK_GFX11_SYMBOL,
        )
        .map_err(|e| load_err(INKLING2_HILO_SINK_GFX11_SYMBOL, e))?;
        Ok(Arc::new(OwnedTables {
            mix,
            pinned,
            route: RouteRowMode::Split,
        }))
    }

    /// Enter the substitution scope. Errors: not an [`OwnedArch`] (exact gfx1100, gfx1151 or gfx1201), a set the
    /// device's arch does not admit ([`OwnedArch::admit_scope`]), a scope already active (nested), a Redline
    /// recorder window or a HIP-graph capture open. The scope ends when the guard drops.
    pub fn owned_subst_enter(
        &self,
        set: OwnedSubstSet,
        tables: Arc<OwnedTables>,
    ) -> Result<OwnedSubstGuard, String> {
        OwnedArch::admit_scope(OwnedArch::of(&self.arch_caps), &self.arch, set)?;
        if self.graphs.capture_mode {
            return Err("owned substitution: refused inside a graph capture".into());
        }
        if self.replay.is_recording() {
            return Err(
                "owned substitution: refused while a Redline recorder window is open".into(),
            );
        }
        if let Some(s) = self.active_stream.as_ref() {
            if self.hip.stream_is_capturing(s).unwrap_or(true) {
                return Err("owned substitution: refused on a capturing stream".into());
            }
        }
        enter_scope(set, tables)
    }
}

/// Enter the thread-local scope: a nested scope is refused; the guard clears it on drop and on unwind.
pub(crate) fn enter_scope(
    set: OwnedSubstSet,
    tables: Arc<OwnedTables>,
) -> Result<OwnedSubstGuard, String> {
    SCOPE.with(|sc| {
        let mut sc = sc.borrow_mut();
        if sc.is_some() {
            return Err(
                "owned substitution: a scope is already active (nested scopes are refused)"
                    .to_string(),
            );
        }
        *sc = Some(Scope { set, tables });
        Ok(())
    })?;
    Ok(OwnedSubstGuard {
        _not_send: PhantomData,
    })
}

// ---------------------------------------------------------------------------------------------------
// hi/lo classification and PM launchers
// ---------------------------------------------------------------------------------------------------

/// Which engine runs a controller-side hi/lo launch of a decode step, by shape: mirrors
/// `peacemaker_isa::kernels::inkling2_hilo::classify` over the decode step's occurrences (unit-tested
/// equal). One row (`n == 1`) only; every shape outside the three decode occurrences stays `Hipcc`.
/// `Pm` is the gfx1100 PM twin; on exact gfx1151 the same shapes are `HipccFlat` ([`halo_hilo_down_engine`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiloEngine {
    Pm,
    Hipcc,
    HipccSinkOwned,
    /// The exact-gfx1151 by-value-flattened hipcc object of the incumbent r1 / up+blend kernel.
    HipccFlat,
}

/// `down` shapes `(M, K)` the hardware oracle covers (`peacemaker_isa::kernels::inkling2_hilo::ORACLE_DOWN_SHAPES`).
const ORACLE_DOWN_SHAPES: [(usize, usize); 8] = [
    (64, 4608),
    (64, 2304),
    (16, 2304),
    (16, 4608),
    (48, 3456),
    (128, 4608),
    (32, 2304),
    (80, 3456),
];

const DOWN_MIN_K: usize = 2304;
const DOWN_MAX_K: usize = 4608;
const BLEND_K: usize = 64;
const BLEND_M: usize = 2304;
const DOWN_KERNARG: usize = 104;
const BLEND_KERNARG: usize = 200;
const DOWN_BLOCK: u32 = 256;
const BLEND_BLOCK: u32 = 32;

/// Explicit kernarg bytes of the router twin (`W`@0, `X`@8, `Y`@16, `M`@24, `K`@28).
const ROUTER_KERNARG: usize = 32;
/// Threads per workgroup of the router twin (one wave per 16 weight rows).
const ROUTER_BLOCK: u32 = 32;
/// The one reduction width of the router twin (Inkling-2 `n_embd`).
const ROUTER_K: usize = 2304;

/// Grid of a router twin launch, or an error outside the kernel domain (one row, `K == 2304`, `M > 0`,
/// `M % 16 == 0`).
pub(crate) fn router_twin_grid(m: usize, k: usize, n: usize) -> Result<[u32; 3], String> {
    if n != 1 {
        return Err(format!("router twin: N={n} outside domain (one row)"));
    }
    if k != ROUTER_K {
        return Err(format!("router twin: K={k} outside domain"));
    }
    if m == 0 || m % 16 != 0 {
        return Err(format!("router twin: M={m} outside domain"));
    }
    u32::try_from(m / 16)
        .map(|g| [g, 1, 1])
        .map_err(|_| format!("router twin: M={m} outside domain"))
}

/// The pinned router twin object of `arch` (only called for an arch whose set names [`Subst::Router`]).
fn router_object(arch: OwnedArch) -> &'static obj::PinnedObject {
    match arch {
        OwnedArch::Gfx1100 => &obj::ROUTER_GFX1100,
        _ => &obj::ROUTER_GFX1151,
    }
}

/// Grid of a `down` twin launch, or an error outside the kernel domain (`M % 16 == 0`, `M > 0`,
/// `K % 1152 == 0`, `2304 <= K <= 4608`, `1 <= P <= 4`).
pub(crate) fn hilo_down_grid(m: usize, k: usize, p: usize) -> Result<[u32; 3], String> {
    if m == 0 || m % 16 != 0 {
        return Err(format!("hilo down twin: M={m} outside domain"));
    }
    if k % 1152 != 0 || !(DOWN_MIN_K..=DOWN_MAX_K).contains(&k) {
        return Err(format!("hilo down twin: K={k} outside domain"));
    }
    if p == 0 || p > INKLING2_HILO_MAX_PROBLEMS {
        return Err(format!("hilo down twin: P={p} outside domain"));
    }
    Ok([(m / 16) as u32, 1, p as u32])
}

/// Grid of a `blend` twin launch (`K == 64`, `M % 16 == 0`, `M > 0`, `1 <= P <= 4`).
pub(crate) fn hilo_blend_grid(m: usize, k: usize, p: usize) -> Result<[u32; 3], String> {
    if m == 0 || m % 16 != 0 {
        return Err(format!("hilo blend twin: M={m} outside domain"));
    }
    if k != BLEND_K {
        return Err(format!("hilo blend twin: K={k} outside domain"));
    }
    if p == 0 || p > INKLING2_HILO_MAX_PROBLEMS {
        return Err(format!("hilo blend twin: P={p} outside domain"));
    }
    Ok([(m / 16) as u32, 1, p as u32])
}

/// The pinned PM `down` twin of a weight format: the F32 twin (dynamic conv taps) or the compact-F16 twin
/// (loop controllers).
fn down_object(wfmt: HiloWeights) -> &'static obj::PinnedObject {
    match wfmt {
        HiloWeights::F32 => &obj::HILO_DOWN_GFX1100,
        HiloWeights::F16 => &obj::HILO_DOWN_H_GFX1100,
    }
}

/// Engine of a one-row `down` projection `[m, k]` of `p` problems with `wfmt` weights: the F32 sink
/// (owned hipcc object) and dynamic conv taps `[32, 2304]` (F32 PM twin), or the compact-F16 controller
/// down `[64, 4608]` (F16 PM twin). Any other combination stays `Hipcc`, which an owned program refuses.
pub fn hilo_down_engine(m: usize, k: usize, p: usize, wfmt: HiloWeights) -> HiloEngine {
    if wfmt == HiloWeights::F32 && (m, k, p) == (INKLING2_HILO_SINK_M, INKLING2_HILO_SINK_K, 1) {
        return HiloEngine::HipccSinkOwned;
    }
    let decode_shape = match wfmt {
        HiloWeights::F32 => (m, k) == (32, 2304),
        HiloWeights::F16 => (m, k) == (64, 4608),
    };
    if decode_shape && hilo_down_grid(m, k, p).is_ok() && ORACLE_DOWN_SHAPES.contains(&(m, k)) {
        HiloEngine::Pm
    } else {
        HiloEngine::Hipcc
    }
}

/// Engine of a one-row controller `up+blend` `[m, k]` of `p` problems.
pub fn hilo_blend_engine(m: usize, k: usize, p: usize) -> HiloEngine {
    if (m, k) == (BLEND_M, BLEND_K) && hilo_blend_grid(m, k, p).is_ok() {
        HiloEngine::Pm
    } else {
        HiloEngine::Hipcc
    }
}

/// [`hilo_down_engine`] on exact gfx1151: the decode shapes the gfx1100 program runs on the PM twin run on the
/// flat hipcc r1 object instead (same domain: `(64, 4608)` and `(32, 2304)`, `P` in 1..=4); the sink and every
/// other shape classify as on gfx1100.
pub fn halo_hilo_down_engine(m: usize, k: usize, p: usize, wfmt: HiloWeights) -> HiloEngine {
    match hilo_down_engine(m, k, p, wfmt) {
        HiloEngine::Pm => HiloEngine::HipccFlat,
        e => e,
    }
}

/// [`hilo_blend_engine`] on exact gfx1151: the `(2304, 64)` blend runs on the flat hipcc object.
pub fn halo_hilo_blend_engine(m: usize, k: usize, p: usize) -> HiloEngine {
    match hilo_blend_engine(m, k, p) {
        HiloEngine::Pm => HiloEngine::HipccFlat,
        e => e,
    }
}

/// [`hilo_down_engine`] on exact gfx1201: the three decode shapes (and the sink, which the gfx12 flat r1 object
/// also runs, there being no gfx12 sink twin) run on the flat hipcc r1 object of their weight format (F32:
/// sink and dynamic taps; compact F16: controller down); every other shape stays the incumbent `Hipcc`.
pub fn r9_hilo_down_engine(m: usize, k: usize, p: usize, wfmt: HiloWeights) -> HiloEngine {
    match hilo_down_engine(m, k, p, wfmt) {
        HiloEngine::Pm | HiloEngine::HipccSinkOwned => HiloEngine::HipccFlat,
        e => e,
    }
}

/// [`hilo_blend_engine`] on exact gfx1201: the `(2304, 64)` blend runs on the flat hipcc object.
pub fn r9_hilo_blend_engine(m: usize, k: usize, p: usize) -> HiloEngine {
    match hilo_blend_engine(m, k, p) {
        HiloEngine::Pm => HiloEngine::HipccFlat,
        e => e,
    }
}

fn put_ptrs(img: &mut [u8], set: usize, ptrs: &[u64]) {
    for (z, p) in ptrs.iter().enumerate() {
        let at = 32 * set + 8 * z;
        img[at..at + 8].copy_from_slice(&p.to_le_bytes());
    }
}

impl Gpu {
    /// The substituted form of [`Gpu::inkling2_gemm_hilo_f32`] inside an owned scope: `Some(result)` when
    /// the shape is one of the decode step's PM or sink occurrences, `None` for the incumbent path.
    pub(crate) fn owned_hilo_gemm(
        &mut self,
        problems: &[Inkling2HiloGemm<'_>],
        m: usize,
        k: usize,
        n: usize,
        wfmt: HiloWeights,
    ) -> Option<HipResult<()>> {
        if n != 1 || !(active(Subst::Hilo) || active(Subst::Sink)) {
            return None;
        }
        let engine = match OwnedArch::of(&self.arch_caps) {
            Some(OwnedArch::Gfx1151) => halo_hilo_down_engine(m, k, problems.len(), wfmt),
            Some(OwnedArch::Gfx1201) => r9_hilo_down_engine(m, k, problems.len(), wfmt),
            _ => hilo_down_engine(m, k, problems.len(), wfmt),
        };
        match engine {
            HiloEngine::HipccSinkOwned if active(Subst::Sink) => {
                Some(self.inkling2_gemm_hilo_f32_r1_owned(&problems[0], m, k, n))
            }
            HiloEngine::Pm if active(Subst::Hilo) => {
                Some(self.owned_hilo_down(problems, m, k, wfmt))
            }
            HiloEngine::HipccFlat if active(Subst::Hilo) => {
                Some(self.inkling2_gemm_hilo_r1_flat(problems, m, k, n, wfmt))
            }
            _ => None,
        }
    }

    /// The substituted form of [`Gpu::inkling2_router_f16_set`] inside an owned scope of an arch that names
    /// [`Subst::Router`] (gfx1151, gfx1100): `Some(result)` when the one-row projection is inside the twin's
    /// domain, `None` for the incumbent pair (which the approved census then refuses, so a shape outside the
    /// domain never becomes an owned program).
    pub(crate) fn owned_router_set(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Option<HipResult<()>> {
        if !active(Subst::Router) {
            return None;
        }
        let grid = router_twin_grid(m, k, n).ok()?;
        Some(self.owned_router_twin(w, x, y, m, k, grid))
    }

    fn owned_router_twin(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        grid: [u32; 3],
    ) -> HipResult<()> {
        let bad = |msg: String| Err(HipError::new(0, &format!("owned router twin: {msg}")));
        let Some(arch) =
            OwnedArch::of(&self.arch_caps).filter(|a| a.substs().contains(Subst::Router))
        else {
            return bad(format!("no owned router object for {}", self.arch));
        };
        if w.buf.size() < m * k * 2 || x.buf.size() < k * 4 || y.buf.size() < m * 4 {
            return bad(format!(
                "operand bytes w {} x {} y {} < {} / {} / {}",
                w.buf.size(),
                x.buf.size(),
                y.buf.size(),
                m * k * 2,
                k * 4,
                m * 4
            ));
        }
        if !(w.buf.as_ptr() as usize).is_multiple_of(32) {
            return bad("weight not 32-byte aligned".into());
        }
        if !(x.buf.as_ptr() as usize).is_multiple_of(16) {
            return bad("activation row not 16-byte aligned".into());
        }
        self.bind_thread()?;
        let ptr = |t: &GpuTensor| t.buf.as_ptr() as u64;
        let mut img = [0u8; ROUTER_KERNARG];
        img[0..8].copy_from_slice(&ptr(w).to_le_bytes());
        img[8..16].copy_from_slice(&ptr(x).to_le_bytes());
        img[16..24].copy_from_slice(&ptr(y).to_le_bytes());
        img[24..28].copy_from_slice(&(m as u32).to_le_bytes());
        img[28..32].copy_from_slice(&(k as u32).to_le_bytes());
        self.launch_blob_recorded(
            router_object(arch).symbol,
            grid,
            [ROUTER_BLOCK, 1, 1],
            0,
            &mut img,
            ReplayLaunchBindings::NONE,
        )
    }

    /// The substituted form of [`Gpu::inkling2_control_up_blend_hilo`] inside an owned scope.
    pub(crate) fn owned_hilo_blend(
        &mut self,
        problems: &[Inkling2HiloBlend<'_>],
        m: usize,
        k: usize,
        n: usize,
    ) -> Option<HipResult<()>> {
        if n != 1 || !active(Subst::Hilo) {
            return None;
        }
        let engine = match OwnedArch::of(&self.arch_caps) {
            Some(OwnedArch::Gfx1151) => halo_hilo_blend_engine(m, k, problems.len()),
            Some(OwnedArch::Gfx1201) => r9_hilo_blend_engine(m, k, problems.len()),
            _ => hilo_blend_engine(m, k, problems.len()),
        };
        match engine {
            HiloEngine::Pm => Some(self.owned_hilo_blend_pm(problems, m, k)),
            HiloEngine::HipccFlat => {
                Some(self.inkling2_control_up_blend_hilo_flat(problems, m, k, n))
            }
            _ => None,
        }
    }

    fn owned_hilo_check(
        &self,
        what: &str,
        problems: usize,
        m: usize,
        k: usize,
        ext: &[(&GpuTensor, usize, bool)],
    ) -> HipResult<()> {
        // The PM twins are gfx1100 objects; gfx1151 and gfx1201 run the flat hipcc objects, never a twin.
        if OwnedArch::of(&self.arch_caps) != Some(OwnedArch::Gfx1100) {
            return Err(HipError::new(
                0,
                &format!("{what}: no owned hi/lo PM twin for {}", self.arch),
            ));
        }
        self.inkling2_hilo_check(what, problems, m, k, 1, ext)
    }

    fn owned_hilo_down(
        &mut self,
        problems: &[Inkling2HiloGemm<'_>],
        m: usize,
        k: usize,
        wfmt: HiloWeights,
    ) -> HipResult<()> {
        let mut ext = Vec::with_capacity(problems.len() * 3);
        for p in problems {
            ext.extend([(p.w, m * k, true), (p.x, k, true), (p.y, m, false)]);
        }
        self.owned_hilo_check("owned hilo down", problems.len(), m, k, &ext)?;
        let grid = hilo_down_grid(m, k, problems.len()).map_err(|e| HipError::new(0, &e))?;
        self.bind_thread()?;
        let ptr = |t: &GpuTensor| t.buf.as_ptr() as u64;
        let mut img = [0u8; DOWN_KERNARG];
        put_ptrs(
            &mut img,
            0,
            &problems.iter().map(|p| ptr(p.w)).collect::<Vec<_>>(),
        );
        put_ptrs(
            &mut img,
            1,
            &problems.iter().map(|p| ptr(p.x)).collect::<Vec<_>>(),
        );
        put_ptrs(
            &mut img,
            2,
            &problems.iter().map(|p| ptr(p.y)).collect::<Vec<_>>(),
        );
        img[96..100].copy_from_slice(&(m as u32).to_le_bytes());
        img[100..104].copy_from_slice(&(k as u32).to_le_bytes());
        self.launch_blob_recorded(
            down_object(wfmt).symbol,
            grid,
            [DOWN_BLOCK, 1, 1],
            0,
            &mut img,
            ReplayLaunchBindings::NONE,
        )
    }

    fn owned_hilo_blend_pm(
        &mut self,
        problems: &[Inkling2HiloBlend<'_>],
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        let mut ext = Vec::with_capacity(problems.len() * 6);
        for p in problems {
            ext.extend([
                (p.gain_w, m * k, true),
                (p.forget_w, m * k, true),
                (p.g, k, true),
                (p.cur, m, false),
                (p.msg, m, false),
                (p.out, m, false),
            ]);
        }
        self.owned_hilo_check("owned hilo blend", problems.len(), m, k, &ext)?;
        let grid = hilo_blend_grid(m, k, problems.len()).map_err(|e| HipError::new(0, &e))?;
        self.bind_thread()?;
        let ptr = |t: &GpuTensor| t.buf.as_ptr() as u64;
        let mut img = [0u8; BLEND_KERNARG];
        let sets: [Vec<u64>; 6] = [
            problems.iter().map(|p| ptr(p.gain_w)).collect(),
            problems.iter().map(|p| ptr(p.forget_w)).collect(),
            problems.iter().map(|p| ptr(p.g)).collect(),
            problems.iter().map(|p| ptr(p.cur)).collect(),
            problems.iter().map(|p| ptr(p.msg)).collect(),
            problems.iter().map(|p| ptr(p.out)).collect(),
        ];
        for (i, s) in sets.iter().enumerate() {
            put_ptrs(&mut img, i, s);
        }
        img[192..196].copy_from_slice(&(m as u32).to_le_bytes());
        img[196..200].copy_from_slice(&(k as u32).to_le_bytes());
        self.launch_blob_recorded(
            obj::HILO_BLEND_GFX1100.symbol,
            grid,
            [BLEND_BLOCK, 1, 1],
            0,
            &mut img,
            ReplayLaunchBindings::NONE,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peacemaker_isa::kernels::inkling2_hilo as isa;

    fn isa_engine(e: isa::Engine) -> HiloEngine {
        match e {
            isa::Engine::Pm => HiloEngine::Pm,
            isa::Engine::Hipcc => HiloEngine::Hipcc,
            isa::Engine::HipccSinkOwned => HiloEngine::HipccSinkOwned,
        }
    }

    /// The host classification equals the emitter crate's `classify` on every decode-step occurrence.
    #[test]
    fn hilo_classification_equals_the_emitter_classify_over_the_decode_step() {
        for o in isa::DECODE_STEP {
            let want = isa_engine(isa::classify(&o));
            let wfmt = if o.kind == isa::LaunchKind::Controller {
                HiloWeights::F16
            } else {
                HiloWeights::F32
            };
            let down = hilo_down_engine(o.m, o.k, o.p, wfmt);
            assert_eq!(down, want, "{o:?}");
            if o.kind == isa::LaunchKind::Controller {
                assert_eq!(hilo_blend_engine(2304, 64, o.p), HiloEngine::Pm, "{o:?}");
            }
        }
    }

    /// Never more permissive than `classify` on any other shape: a PM answer must be a PM answer of the
    /// emitter for the kind that owns that shape.
    #[test]
    fn hilo_classification_is_never_more_permissive_than_the_emitter() {
        for m in [8, 16, 24, 32, 48, 64, 80, 128, 2304] {
            for k in [1152, 2304, 3456, 4608, 64, 5760] {
                for p in 0..=5 {
                    for wfmt in [HiloWeights::F32, HiloWeights::F16] {
                        if hilo_down_engine(m, k, p, wfmt) == HiloEngine::Pm {
                            let down_ok = isa::down_grid(m, k, p).is_ok();
                            assert!(
                                down_ok && isa::ORACLE_DOWN_SHAPES.contains(&(m, k)),
                                "{m} {k} {p} {wfmt:?}"
                            );
                        }
                    }
                    if hilo_blend_engine(m, k, p) == HiloEngine::Pm {
                        assert!(isa::blend_grid(m, k, p).is_ok(), "{m} {k} {p}");
                    }
                }
            }
        }
        // The M=24 sink is never a PM launch.
        assert_eq!(
            hilo_down_engine(24, 2304, 1, HiloWeights::F32),
            HiloEngine::HipccSinkOwned
        );
        assert_eq!(
            hilo_down_engine(24, 2304, 2, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(
            hilo_down_engine(16, 2304, 1, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        // The sink is F32 only; the controller down is F16 only, the dynamic taps F32 only.
        assert_eq!(
            hilo_down_engine(24, 2304, 1, HiloWeights::F16),
            HiloEngine::Hipcc
        );
        assert_eq!(
            hilo_down_engine(64, 4608, 1, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(
            hilo_down_engine(32, 2304, 2, HiloWeights::F16),
            HiloEngine::Hipcc
        );
        assert_eq!(
            hilo_down_engine(64, 4608, 3, HiloWeights::F16),
            HiloEngine::Pm
        );
        assert_eq!(
            hilo_down_engine(32, 2304, 2, HiloWeights::F32),
            HiloEngine::Pm
        );
    }

    #[test]
    fn host_grids_equal_the_emitter_grids() {
        for m in [0, 16, 24, 32, 64, 2304] {
            for k in [0, 64, 1152, 2304, 4608, 5760] {
                for p in 0..=5 {
                    assert_eq!(hilo_down_grid(m, k, p).ok(), isa::down_grid(m, k, p).ok());
                    assert_eq!(hilo_blend_grid(m, k, p).ok(), isa::blend_grid(m, k, p).ok());
                }
            }
        }
        assert_eq!(DOWN_KERNARG as u32, isa::DOWN_KERNARG_BYTES);
        assert_eq!(BLEND_KERNARG as u32, isa::BLEND_KERNARG_BYTES);
        assert_eq!(DOWN_BLOCK, isa::DOWN_BLOCK);
        assert_eq!(BLEND_BLOCK, isa::BLEND_BLOCK);
    }

    #[test]
    fn the_set_tracks_its_members() {
        let s = OwnedSubstSet::NONE.with(Subst::Mix).with(Subst::Sink);
        assert!(s.contains(Subst::Mix) && s.contains(Subst::Sink));
        assert!(!s.contains(Subst::Hilo));
        for sub in [
            Subst::Mix,
            Subst::Hilo,
            Subst::AttnPartial,
            Subst::AttnPost,
            Subst::RouteRow,
            Subst::Sink,
            Subst::Router,
        ] {
            assert!(OwnedSubstSet::M4B.contains(sub));
        }
    }

    #[test]
    fn only_exact_gfx1100_gfx1151_and_gfx1201_are_owned_arches() {
        assert_eq!(OwnedArch::from_name("gfx1100"), Some(OwnedArch::Gfx1100));
        assert_eq!(OwnedArch::from_name("gfx1151"), Some(OwnedArch::Gfx1151));
        assert_eq!(OwnedArch::from_name("gfx1201"), Some(OwnedArch::Gfx1201));
        for other in [
            "gfx1200", "gfx1101", "gfx1150", "gfx1152", "gfx942", "gfx900", "gfx1151x", "gfx1100x",
            "gfx1201x", "",
        ] {
            assert_eq!(OwnedArch::from_name(other), None, "{other}");
            let e = OwnedArch::admit_scope(OwnedArch::from_name(other), other, OwnedSubstSet::M4B)
                .unwrap_err();
            assert!(e.contains("exact gfx1100, gfx1151 or gfx1201 only"), "{e}");
            assert!(OwnedArch::admit_scope(
                OwnedArch::from_name(other),
                other,
                OwnedSubstSet::HALO
            )
            .is_err());
            assert!(
                OwnedArch::admit_scope(OwnedArch::from_name(other), other, OwnedSubstSet::R9)
                    .is_err()
            );
        }
        assert!(OwnedArch::Gfx1100.attaches_g4() && !OwnedArch::Gfx1151.attaches_g4());
        assert!(OwnedArch::Gfx1201.attaches_g4());
        assert_eq!(
            OwnedArch::ALL.map(OwnedArch::name),
            ["gfx1100", "gfx1151", "gfx1201"]
        );
    }

    #[test]
    fn the_r9_set_enters_only_on_gfx1201() {
        let a1201 = Some(OwnedArch::Gfx1201);
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", OwnedSubstSet::R9).is_ok());
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", OwnedSubstSet::M4B).is_err());
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", OwnedSubstSet::HALO).is_err());
        // An untagged partial set never enters gfx1201; the R9 set never enters the other cards.
        let part = OwnedSubstSet::NONE.with(Subst::RouteRow);
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", part).is_err());
        for (arch, name) in [
            (OwnedArch::Gfx1100, "gfx1100"),
            (OwnedArch::Gfx1151, "gfx1151"),
        ] {
            assert!(OwnedArch::admit_scope(Some(arch), name, OwnedSubstSet::R9).is_err());
        }
        // Today's R9 members: the route-row pair, the mix family, the flat FA2 partial, the owned attention
        // epilogue, the hi/lo flat objects, the flat segs and the experts; only the sink stays out.
        assert!(OwnedSubstSet::R9.contains(Subst::RouteRow));
        assert!(OwnedSubstSet::R9.contains(Subst::Mix));
        assert!(OwnedSubstSet::R9.contains(Subst::AttnPartial));
        assert!(OwnedSubstSet::R9.contains(Subst::Hilo));
        assert!(OwnedSubstSet::R9.contains(Subst::Segs));
        assert!(OwnedSubstSet::R9.contains(Subst::Experts));
        // The sink is the one seam still outside the R9 set.
        assert!(!OwnedSubstSet::R9.contains(Subst::Sink));
        assert_eq!(OwnedArch::Gfx1201.substs(), OwnedSubstSet::R9);
        assert!(OwnedSubstSet::R9.contains(Subst::AttnPost));
        assert!(OwnedArch::Gfx1201.is_owned_object(INKLING2_FZ_ATTN_POST_DECODE_OWN, None));
        assert!(OwnedArch::Gfx1201.is_owned_object(INKLING2_FZ_ROUTE_TOPK_OWN, None));
        assert!(OwnedArch::Gfx1201.is_owned_object(INKLING2_FZ_ROUTE_PROD_OWN, None));
        assert!(!OwnedArch::Gfx1201.is_owned_object("inkling2_fz_route_row_f32", None));
        assert!(
            OwnedArch::Gfx1201.is_owned_object(INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201, None)
        );
        assert!(
            OwnedArch::Gfx1201.is_owned_object(INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8, None)
        );
        assert!(!OwnedArch::Gfx1201.is_owned_object(INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11, None));
        assert!(
            !OwnedArch::Gfx1100.is_owned_object(INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201, None)
        );
        assert!(!OwnedArch::Gfx1100.is_owned_object("moe_grouped_qt44_a8_sym_m1_gu", None));
        // The 11 gfx1201 mix twins are owned objects of gfx1201 by symbol and by digest, and of no other arch.
        for m in &obj::MIX_GFX1201 {
            assert!(
                OwnedArch::Gfx1201.is_owned_object(m.object.symbol, None),
                "{}",
                m.code
            );
            assert!(
                OwnedArch::Gfx1201.is_owned_object("x", Some(m.object.sha256)),
                "{}",
                m.code
            );
            assert!(!OwnedArch::Gfx1100.is_owned_object(m.object.symbol, None));
            assert!(!OwnedArch::Gfx1151.is_owned_object(m.object.symbol, None));
        }
        assert!(!OwnedArch::Gfx1201.is_owned_object("inkling2_fz_mix_norm_rot_f32", None));
    }

    /// The experts seam in the R9 set (W7): no new object, the two registered entries are the EXPERT-M1 twin
    /// that gfx1201 binds as its product default. Naming the seam changes no arch decision: the selector binds
    /// on exact gfx1201 inside the scope exactly as outside it, and the seam stays Halo-tagged / M4b-free.
    #[test]
    fn the_experts_seam_is_in_the_r9_set_over_the_product_m1_object() {
        use crate::arch_caps::ArchCaps;
        use crate::feature_flags::FeatureFlags;
        let a1201 = Some(OwnedArch::Gfx1201);
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", OwnedSubstSet::R9).is_ok());
        // A set carrying only the experts seam, untagged, enters no card.
        let solo = OwnedSubstSet::NONE.with(Subst::Experts);
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", solo).is_err());
        assert!(OwnedArch::admit_scope(Some(OwnedArch::Gfx1151), "gfx1151", solo).is_err());
        assert!(OwnedArch::admit_scope(Some(OwnedArch::Gfx1100), "gfx1100", solo).is_err());
        // M4b stays free of the seam (gfx1100 binds M1 as its product default too).
        assert!(!OwnedSubstSet::M4B.contains(Subst::Experts));
        // The seam is on only inside the R9 scope.
        assert!(!active(Subst::Experts));
        let g = enter_scope(OwnedSubstSet::R9, empty_tables()).unwrap();
        assert!(active(Subst::Experts) && active(Subst::RouteRow));
        // The arch decision is the product's with the seam on and off.
        let caps = ArchCaps::new("gfx1201", Arc::new(FeatureFlags::for_test("gfx1201")));
        assert!(expert_m1::arch_binds(&caps, active(Subst::Experts)));
        drop(g);
        assert!(!active(Subst::Experts));
        assert!(expert_m1::arch_binds(&caps, active(Subst::Experts)));
        // The two registered objects are the M1 gate/up and down entries of one module, recognised as
        // gfx1201-owned and not as M4b-owned.
        let m1: Vec<&HipccObject> = R9_HIPCC_OBJECTS
            .iter()
            .filter(|h| h.module == expert_m1::MODULE)
            .collect();
        let syms: Vec<&str> = m1.iter().map(|h| h.symbol).collect();
        assert_eq!(syms, [expert_m1::SYMBOL_GU, expert_m1::SYMBOL_DOWN]);
        for h in m1 {
            assert_eq!(h.src, expert_m1::SRC);
            assert!(is_r9_owned_object(h.symbol, None));
            assert!(OwnedArch::Gfx1201.is_owned_object(h.symbol, None));
            assert!(!is_m4b_owned_object(h.symbol, None));
        }
        // The object is not pinned: it is the product default hipcc object, no PinnedObject row.
        assert!(R9_PINNED_OBJECTS
            .iter()
            .all(|o| !o.symbol.starts_with("moe_grouped_qt44_a8_sym_m1_")));
    }

    /// The qt49 (MQ3G256V2) gate/up M1 entry is an R9 hipcc object of its own module beside the qt44 pair: one
    /// entry, registered in both route-row modes, owned on gfx1201 only, never an M4b object or a pinned one, and
    /// the qt44 pair (module, source, symbols) is exactly what qt44 artifacts always loaded.
    #[test]
    fn the_qt49_gate_up_m1_entry_is_a_registered_r9_hipcc_object() {
        use crate::moe_grouped_qt49_a8::{expert_m1_qt49 as q49, EXPERT_M1_QT49_MODULE};
        let of: Vec<&HipccObject> = R9_HIPCC_OBJECTS
            .iter()
            .filter(|h| h.symbol.starts_with("moe_grouped_qt49_"))
            .collect();
        let [h] = of[..] else {
            panic!("one qt49 object, got {}", of.len())
        };
        assert_eq!(
            (h.module, h.src, h.symbol),
            (EXPERT_M1_QT49_MODULE, q49::SRC, q49::SYMBOL_GU)
        );
        assert_eq!(h.symbol, "moe_grouped_qt49_a8_sym_m1_gu");
        for route in [RouteRowMode::Split, RouteRowMode::Fused] {
            assert!(r9_object_registered(h, route), "{route:?}");
        }
        assert!(is_r9_owned_object(h.symbol, None));
        assert!(OwnedArch::Gfx1201.is_owned_object(h.symbol, None));
        assert!(!OwnedArch::Gfx1100.is_owned_object(h.symbol, None));
        assert!(!is_m4b_owned_object(h.symbol, None));
        assert!(R9_PINNED_OBJECTS.iter().all(|o| o.symbol != h.symbol));
        // The qt44 pair is untouched, and the qt49 twin has no down entry (down stays qt44).
        let qt44: Vec<(&str, &str)> = R9_HIPCC_OBJECTS
            .iter()
            .filter(|h| h.module == expert_m1::MODULE)
            .map(|h| (h.module, h.symbol))
            .collect();
        assert_eq!(
            qt44,
            [
                (expert_m1::MODULE, expert_m1::SYMBOL_GU),
                (expert_m1::MODULE, expert_m1::SYMBOL_DOWN)
            ]
        );
        assert!(!R9_HIPCC_OBJECTS
            .iter()
            .any(|h| h.symbol == "moe_grouped_qt49_a8_sym_m1_down"));
        let mut seen = std::collections::BTreeSet::new();
        for h in R9_HIPCC_OBJECTS {
            assert!(
                seen.insert((h.module, h.symbol)),
                "{} {}",
                h.module,
                h.symbol
            );
        }
    }

    #[test]
    fn the_route_row_mode_is_fused_on_gfx1201_only_and_only_on_request() {
        for arch in OwnedArch::ALL {
            assert_eq!(
                RouteRowMode::of(arch, false),
                RouteRowMode::Split,
                "{arch:?}"
            );
            let want = if arch == OwnedArch::Gfx1201 {
                RouteRowMode::Fused
            } else {
                RouteRowMode::Split
            };
            assert_eq!(RouteRowMode::of(arch, true), want, "{arch:?}");
        }
        assert_eq!(RouteRowMode::default(), RouteRowMode::Split);
    }

    #[test]
    fn the_gfx1201_route_objects_follow_the_mode_and_are_all_owned() {
        let route_symbols = [
            INKLING2_FZ_ROUTE_TOPK_OWN,
            INKLING2_FZ_ROUTE_PROD_OWN,
            INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
        ];
        let registered = |route: RouteRowMode| -> Vec<&'static str> {
            R9_HIPCC_OBJECTS
                .iter()
                .filter(|h| r9_object_registered(h, route))
                .map(|h| h.symbol)
                .collect()
        };
        // The route-row closure picks exactly its own objects; every other object is registered in both modes.
        let by = |route: RouteRowMode| -> Vec<&'static str> {
            registered(route)
                .into_iter()
                .filter(|s| route_symbols.contains(s))
                .collect()
        };
        let closure_independent = R9_HIPCC_OBJECTS.len() - route_symbols.len();
        assert_eq!(
            registered(RouteRowMode::Split).len(),
            closure_independent + 2
        );
        assert_eq!(
            registered(RouteRowMode::Fused).len(),
            closure_independent + 1
        );
        assert_eq!(
            by(RouteRowMode::Split),
            [INKLING2_FZ_ROUTE_TOPK_OWN, INKLING2_FZ_ROUTE_PROD_OWN]
        );
        assert_eq!(by(RouteRowMode::Fused), [INKLING2_FZ_ROUTE_ROW_FUSED_OWN]);
        // The fused entry is its own module and source, and the owned-object recognition covers it in both
        // modes (a Redline recorder never records it); the incumbent symbol is still not owned.
        let fused = R9_HIPCC_OBJECTS
            .iter()
            .find(|h| h.symbol == INKLING2_FZ_ROUTE_ROW_FUSED_OWN)
            .expect("fused route row registered");
        assert_eq!(fused.module, INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE);
        assert!(fused.src == INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC);
        assert!(OwnedArch::Gfx1201.is_owned_object(INKLING2_FZ_ROUTE_ROW_FUSED_OWN, None));
        // The shared route-row lab switch owns the fused row on gfx1100 too; Halo has no fused closure.
        assert!(OwnedArch::Gfx1100.is_owned_object(INKLING2_FZ_ROUTE_ROW_FUSED_OWN, None));
        assert!(!OwnedArch::Gfx1151.is_owned_object(INKLING2_FZ_ROUTE_ROW_FUSED_OWN, None));
        assert!(!OwnedArch::Gfx1201.is_owned_object("inkling2_fz_route_row_f32", None));
    }

    #[test]
    fn the_tables_record_their_route_row_mode() {
        for route in [RouteRowMode::Split, RouteRowMode::Fused] {
            let t = OwnedTables {
                mix: Arc::from(Vec::<MixEntry>::new()),
                pinned: Vec::new(),
                route,
            };
            assert_eq!(t.route_row_mode(), route);
        }
    }

    #[test]
    fn each_arch_enters_only_its_own_set() {
        let a1100 = Some(OwnedArch::Gfx1100);
        let a1151 = Some(OwnedArch::Gfx1151);
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", OwnedSubstSet::M4B).is_ok());
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", OwnedSubstSet::HALO).is_ok());
        // The XTX set is refused off gfx1100, the Halo set off gfx1151.
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", OwnedSubstSet::M4B).is_err());
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", OwnedSubstSet::HALO).is_err());
        // A partial gfx1100 set stays admitted there; an untagged set never enters Halo.
        let part = OwnedSubstSet::NONE.with(Subst::Sink);
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", part).is_ok());
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", part).is_err());
        // A Halo set naming a seam outside HALO is refused on Halo (every seam not yet closed on Halo).
        for s in [
            Subst::Mix,
            Subst::Hilo,
            Subst::AttnPartial,
            Subst::AttnPost,
            Subst::RouteRow,
            Subst::Sink,
            Subst::Segs,
        ] {
            if !OwnedSubstSet::HALO.contains(s) {
                assert!(
                    OwnedArch::admit_scope(a1151, "gfx1151", OwnedSubstSet::HALO.with(s)).is_err(),
                    "{s:?}"
                );
            }
        }
        assert_eq!(OwnedArch::Gfx1100.substs(), OwnedSubstSet::M4B);
        assert_eq!(OwnedArch::Gfx1151.substs(), OwnedSubstSet::HALO);
        assert!(OwnedSubstSet::HALO.contains(Subst::Mix));
        assert!(OwnedSubstSet::HALO.contains(Subst::AttnPartial));
        assert!(OwnedSubstSet::HALO.contains(Subst::Hilo));
        // W4: the sink seam is Halo's.
        assert!(OwnedSubstSet::HALO.contains(Subst::Sink));
        assert!(is_halo_owned_object(INKLING2_HILO_SINK_GFX11_SYMBOL, None));
        assert!(HALO_HIPCC_OBJECTS
            .iter()
            .any(|h| h.symbol == INKLING2_HILO_SINK_GFX11_SYMBOL));
        assert_eq!(
            hilo_down_engine(24, 2304, 1, HiloWeights::F32),
            HiloEngine::HipccSinkOwned
        );
    }

    /// The experts seam is Halo's alone: the Halo set carries it, the M4b set does not (gfx1100 binds M1 as a
    /// product default), and each arch refuses the other's set. Its two M1 objects are loaded by the Halo
    /// register step and recognised as Halo-owned.
    #[test]
    fn the_experts_seam_is_halos_and_its_m1_objects_are_registered() {
        assert!(OwnedSubstSet::HALO.contains(Subst::Experts));
        assert!(!OwnedSubstSet::M4B.contains(Subst::Experts));
        let a1100 = Some(OwnedArch::Gfx1100);
        let a1151 = Some(OwnedArch::Gfx1151);
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", OwnedSubstSet::HALO).is_ok());
        // Experts alone, untagged, enters neither arch; with the M4b set it is refused on gfx1100.
        let solo = OwnedSubstSet::NONE.with(Subst::Experts);
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", solo).is_err());
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", solo).is_err());
        assert!(
            OwnedArch::admit_scope(a1100, "gfx1100", OwnedSubstSet::M4B.with(Subst::Experts))
                .is_err()
        );
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", OwnedSubstSet::HALO).is_err());
        // The seam is on only inside the Halo scope.
        assert!(!active(Subst::Experts));
        let g = enter_scope(OwnedSubstSet::HALO, empty_tables()).unwrap();
        assert!(active(Subst::Experts) && active(Subst::Mix));
        drop(g);
        assert!(!active(Subst::Experts));
        let g = enter_scope(OwnedSubstSet::M4B, empty_tables()).unwrap();
        assert!(!active(Subst::Experts));
        drop(g);
        // The two registered hipcc objects are the M1 gate/up and down entries of one module.
        let syms: Vec<&str> = HALO_HIPCC_OBJECTS.iter().map(|h| h.symbol).collect();
        assert!(syms.contains(&expert_m1::SYMBOL_GU) && syms.contains(&expert_m1::SYMBOL_DOWN));
        for h in HALO_HIPCC_OBJECTS
            .iter()
            .filter(|h| h.module == expert_m1::MODULE)
        {
            assert_eq!(h.src, expert_m1::SRC);
            assert!(h.symbol.starts_with("moe_grouped_qt44_a8_sym_m1_"));
            assert!(is_halo_owned_object(h.symbol, None));
            assert!(OwnedArch::Gfx1151.is_owned_object(h.symbol, None));
            assert!(!is_m4b_owned_object(h.symbol, None));
        }
    }

    /// The qt49 (MQ3G256V2) gate/up M1 entry is a Halo hipcc object of its own module, bound by the same
    /// experts seam: registered once, owned on Halo, never an M4b object, and the qt44 entries (module,
    /// source, symbols) are exactly the ones the qt44 artifacts always loaded.
    #[test]
    fn the_qt49_gate_up_m1_entry_is_a_registered_halo_hipcc_object() {
        use crate::moe_grouped_qt49_a8::{expert_m1_qt49 as q49, EXPERT_M1_QT49_MODULE};
        let of: Vec<&HipccObject> = HALO_HIPCC_OBJECTS
            .iter()
            .filter(|h| h.symbol.starts_with("moe_grouped_qt49_"))
            .collect();
        let [h] = of[..] else {
            panic!("one qt49 object, got {}", of.len())
        };
        assert_eq!(
            (h.module, h.src, h.symbol),
            (EXPERT_M1_QT49_MODULE, q49::SRC, q49::SYMBOL_GU)
        );
        assert_eq!(h.symbol, "moe_grouped_qt49_a8_sym_m1_gu");
        assert!(h.src.contains("M1_ENTRY(gu, 2304, 0)"));
        assert!(is_halo_owned_object(h.symbol, None));
        assert!(OwnedArch::Gfx1151.is_owned_object(h.symbol, None));
        assert!(!is_m4b_owned_object(h.symbol, None));
        assert!(!OwnedArch::Gfx1100.is_owned_object(h.symbol, None));
        // The qt44 pair is untouched: same module, same source, gate/up then down.
        let qt44: Vec<(&str, &str)> = HALO_HIPCC_OBJECTS
            .iter()
            .filter(|h| h.module == expert_m1::MODULE)
            .map(|h| (h.module, h.symbol))
            .collect();
        assert_eq!(
            qt44,
            [
                (expert_m1::MODULE, expert_m1::SYMBOL_GU),
                (expert_m1::MODULE, expert_m1::SYMBOL_DOWN)
            ]
        );
        // The qt49 twin has no down entry: down stays qt44.
        assert!(!HALO_HIPCC_OBJECTS
            .iter()
            .any(|h| h.symbol == "moe_grouped_qt49_a8_sym_m1_down"));
        // Every registered symbol is a distinct (module, symbol) node.
        let mut seen = std::collections::BTreeSet::new();
        for h in HALO_HIPCC_OBJECTS {
            assert!(
                seen.insert((h.module, h.symbol)),
                "{} {}",
                h.module,
                h.symbol
            );
        }
    }

    #[test]
    fn halo_object_recognition_is_the_gfx1151_family_only() {
        for m in &crate::inkling2_mix_pm::OBJECTS {
            assert!(is_halo_owned_object(m.symbol, None), "{}", m.symbol);
            assert!(OwnedArch::Gfx1151.is_owned_object("renamed", Some(m.sha256)));
            assert!(!is_m4b_owned_object(m.symbol, None));
            assert!(!is_m4b_owned_object("renamed", Some(m.sha256)));
        }
        for m in &obj::MIX_GFX1100 {
            assert!(!is_halo_owned_object(m.object.symbol, None));
            assert!(OwnedArch::Gfx1100.is_owned_object(m.object.symbol, None));
        }
        assert!(!is_halo_owned_object("inkling2_fz_mix_norm_rot_f32", None));
    }

    /// The flat segs seam is Halo's alone: in the Halo set, absent from the XTX set, an untagged set naming
    /// it never enters either card, and its object is a Halo owned object (not an M4b one).
    #[test]
    fn the_flat_segs_seam_is_halo_only() {
        let a1100 = Some(OwnedArch::Gfx1100);
        let a1151 = Some(OwnedArch::Gfx1151);
        assert!(OwnedSubstSet::HALO.contains(Subst::Segs));
        assert!(!OwnedSubstSet::M4B.contains(Subst::Segs));
        let only = OwnedSubstSet::NONE.with(Subst::Segs);
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", only).is_err());
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", only).is_err());
        assert!(
            OwnedArch::admit_scope(a1100, "gfx1100", OwnedSubstSet::M4B.with(Subst::Segs)).is_err()
        );
        let halo_segs = OwnedSubstSet::HALO;
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", halo_segs).is_ok());
        assert!(HALO_HIPCC_OBJECTS
            .iter()
            .any(|o| o.symbol == INKLING2_FZ_GEMV_SEGS_FLAT
                && o.module == INKLING2_FUSE_ROW_SEGS_FLAT_MODULE
                && o.src == INKLING2_FUSE_ROW_SEGS_FLAT_GFX11_HIP_SRC));
        assert!(is_halo_owned_object(INKLING2_FZ_GEMV_SEGS_FLAT, None));
        assert!(OwnedArch::Gfx1151.is_owned_object(INKLING2_FZ_GEMV_SEGS_FLAT, None));
        assert!(!is_m4b_owned_object(INKLING2_FZ_GEMV_SEGS_FLAT, None));
        // The incumbent symbol is not an owned object on either card.
        assert!(!is_halo_owned_object("inkling2_fz_gemv_mq4v2_segs", None));
    }

    /// The flat segs seam on exact gfx1201 (R9700 W6): in the R9 set, its object is an R9 owned object, and
    /// the seam still never enters the other cards through the R9 set.
    #[test]
    fn the_flat_segs_seam_is_in_the_r9_set() {
        let a1201 = Some(OwnedArch::Gfx1201);
        assert!(OwnedSubstSet::R9.contains(Subst::Segs));
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", OwnedSubstSet::R9).is_ok());
        assert!(R9_HIPCC_OBJECTS
            .iter()
            .any(|o| o.symbol == INKLING2_FZ_GEMV_SEGS_FLAT
                && o.module == INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE
                && o.src == INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC));
        assert!(is_r9_owned_object(INKLING2_FZ_GEMV_SEGS_FLAT, None));
        assert!(OwnedArch::Gfx1201.is_owned_object(INKLING2_FZ_GEMV_SEGS_FLAT, None));
        assert!(!is_r9_owned_object("inkling2_fz_gemv_mq4v2_segs", None));
        assert!(!OwnedArch::Gfx1201.is_owned_object("inkling2_fz_gemv_mq4v2_segs", None));
        // The XTX and Halo sets are untouched by the R9 member.
        assert!(!OwnedSubstSet::M4B.contains(Subst::Segs));
        assert!(OwnedSubstSet::HALO.contains(Subst::Segs));
        assert!(
            OwnedArch::admit_scope(Some(OwnedArch::Gfx1151), "gfx1151", OwnedSubstSet::R9).is_err()
        );
    }

    /// The router seam belongs to Halo's set (exact gfx1151) and the XTX set (exact gfx1100), each with its own
    /// pinned PM object (a Halo owned object, an M4b owned object); only inside a scope, never on gfx1201, and a
    /// Halo-tagged set never enters gfx1100 nor an untagged one gfx1151. Both objects are refused by the
    /// Redline recorder by symbol and by loaded digest.
    #[test]
    fn the_router_seam_is_halo_and_xtx_and_its_objects_are_refused_by_redline() {
        let a1100 = Some(OwnedArch::Gfx1100);
        let a1151 = Some(OwnedArch::Gfx1151);
        let a1201 = Some(OwnedArch::Gfx1201);
        assert!(OwnedSubstSet::HALO.contains(Subst::Router));
        assert!(OwnedSubstSet::M4B.contains(Subst::Router));
        assert!(!OwnedSubstSet::R9.contains(Subst::Router));
        let only = OwnedSubstSet::NONE.with(Subst::Router);
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", only).is_ok());
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", only).is_err());
        assert!(OwnedArch::admit_scope(a1201, "gfx1201", only).is_err());
        assert!(OwnedArch::admit_scope(a1100, "gfx1100", OwnedSubstSet::HALO).is_err());
        assert!(OwnedArch::admit_scope(a1151, "gfx1151", OwnedSubstSet::M4B).is_err());
        assert!(!active(Subst::Router));
        let g = enter_scope(OwnedSubstSet::HALO, empty_tables()).unwrap();
        assert!(active(Subst::Router));
        drop(g);
        assert!(!active(Subst::Router));
        let g = enter_scope(OwnedSubstSet::M4B, empty_tables()).unwrap();
        assert!(active(Subst::Router));
        drop(g);
        assert!(!active(Subst::Router));
        assert_eq!(
            router_object(OwnedArch::Gfx1100).sha256,
            obj::ROUTER_GFX1100.sha256
        );
        assert_eq!(
            router_object(OwnedArch::Gfx1151).sha256,
            obj::ROUTER_GFX1151.sha256
        );
        // The gfx1151 object is registered by the Halo scope and recognised as Halo-owned, not M4b.
        let o = &obj::ROUTER_GFX1151;
        assert!(HALO_PINNED_OBJECTS.iter().any(|p| p.sha256 == o.sha256));
        assert!(is_halo_owned_object(o.symbol, None));
        assert!(is_halo_owned_object("renamed", Some(o.sha256)));
        assert!(OwnedArch::Gfx1151.is_owned_object(o.symbol, None));
        assert!(!is_m4b_owned_object(o.symbol, None));
        assert!(!is_m4b_owned_object("renamed", Some(o.sha256)));
        // The gfx1100 object is an M4b owned object, not a Halo one.
        let x = &obj::ROUTER_GFX1100;
        assert!(OwnedArch::Gfx1100.is_owned_object(x.symbol, None));
        assert!(is_m4b_owned_object("renamed", Some(x.sha256)));
        assert!(!is_halo_owned_object(x.symbol, None));
        assert!(!is_halo_owned_object("renamed", Some(x.sha256)));
        // The Redline recorder refuses both by symbol and by digest, and still refuses the M4b objects; the
        // incumbent pair they replace and the Halo product mix twins stay recordable.
        for o in [&obj::ROUTER_GFX1151, &obj::ROUTER_GFX1100] {
            assert!(is_redline_refused_object(o.symbol, None));
            assert!(is_redline_refused_object("renamed", Some(o.sha256)));
        }
        assert!(is_redline_refused_object(
            INKLING2_FZ_ATTN_POST_DECODE_OWN,
            None
        ));
        for incumbent in ["convert_f32_to_f16", "gemm_mw16_set_wmma"] {
            assert!(!is_redline_refused_object(incumbent, None), "{incumbent}");
        }
        for m in &crate::inkling2_mix_pm::OBJECTS {
            assert!(!is_redline_refused_object(m.symbol, None), "{}", m.symbol);
            assert!(!is_redline_refused_object("renamed", Some(m.sha256)));
        }
    }

    /// The host router twin domain and ABI equal the emitter's: one row, `K = 2304`, `M % 16 == 0`, grid
    /// `[M / 16, 1, 1]`, 32-byte kernarg, one wave per workgroup.
    #[test]
    fn the_router_twin_domain_and_abi_equal_the_emitter() {
        use peacemaker_isa::kernels::inkling2_router as isa;
        assert_eq!(ROUTER_KERNARG as u32, isa::KERNARG_BYTES);
        assert_eq!(ROUTER_BLOCK, isa::BLOCK);
        assert_eq!(ROUTER_K as u32, isa::K_EMBD);
        for m in [0usize, 8, 16, 24, 32, 64, 256, 2304] {
            for k in [0usize, 16, 2048, 2304, 4608] {
                for n in 0..=2usize {
                    let g = router_twin_grid(m, k, n);
                    let ok = n == 1 && k == 2304 && m > 0 && m % 16 == 0;
                    assert_eq!(g.is_ok(), ok, "{m} {k} {n}");
                    if ok {
                        assert_eq!(g.unwrap(), [(m / 16) as u32, 1, 1]);
                    }
                }
            }
        }
    }

    /// The router lever is a kill switch: only an explicit `0` turns the Halo router twin off; the scope set of
    /// every other arch is its own set whatever the lever says, and the lever-off Halo set is the Halo set
    /// without the router seam alone.
    #[test]
    fn the_router_lever_is_a_halo_kill_switch_and_only_zero_turns_it_off() {
        #[cfg(feature = "lab")]
        {
            assert!(halo_router_pm_flag(None));
            assert!(halo_router_pm_flag(Some("1")));
            assert!(halo_router_pm_flag(Some("")));
            assert!(!halo_router_pm_flag(Some("0")));
        }
        // A product build never reads the lever: the twin is always bound.
        #[cfg(not(feature = "lab"))]
        assert!(halo_router_pm_selected());
        assert_eq!(OwnedArch::Gfx1100.scope_substs(), OwnedSubstSet::M4B);
        let off = OwnedSubstSet::HALO.without(Subst::Router);
        assert!(!off.contains(Subst::Router));
        for s in [
            Subst::Mix,
            Subst::Hilo,
            Subst::AttnPartial,
            Subst::AttnPost,
            Subst::RouteRow,
            Subst::Sink,
            Subst::Segs,
            Subst::Experts,
        ] {
            assert!(off.contains(s), "{s:?}");
        }
        // The lever-off set is still the Halo set for admission (a tagged subset of it).
        assert!(OwnedArch::Gfx1151.admits(off));
        assert!(!OwnedArch::Gfx1100.admits(off));
    }

    /// On Halo the decode shapes the gfx1100 program runs on the PM twin run on the flat hipcc objects, over
    /// exactly the same domain; nothing is ever a PM launch there, and the sink and every other shape
    /// classify as on gfx1100.
    #[test]
    fn halo_hilo_decode_shapes_run_on_the_flat_objects_over_the_pm_domain() {
        for o in isa::DECODE_STEP {
            let want = match isa_engine(isa::classify(&o)) {
                HiloEngine::Pm => HiloEngine::HipccFlat,
                e => e,
            };
            let wfmt = if o.kind == isa::LaunchKind::Controller {
                HiloWeights::F16
            } else {
                HiloWeights::F32
            };
            assert_eq!(halo_hilo_down_engine(o.m, o.k, o.p, wfmt), want, "{o:?}");
            if o.kind == isa::LaunchKind::Controller {
                assert_eq!(
                    halo_hilo_blend_engine(2304, 64, o.p),
                    HiloEngine::HipccFlat,
                    "{o:?}"
                );
            }
        }
        for wfmt in [HiloWeights::F32, HiloWeights::F16] {
            for m in [0, 8, 16, 24, 32, 48, 64, 80, 128, 2304] {
                for k in [0, 64, 1152, 2304, 3456, 4608, 5760] {
                    for p in 0..=5 {
                        let (down, blend) =
                            (hilo_down_engine(m, k, p, wfmt), hilo_blend_engine(m, k, p));
                        let (hd, hb) = (
                            halo_hilo_down_engine(m, k, p, wfmt),
                            halo_hilo_blend_engine(m, k, p),
                        );
                        assert_ne!(hd, HiloEngine::Pm, "{m} {k} {p}");
                        assert_ne!(hb, HiloEngine::Pm, "{m} {k} {p}");
                        assert_eq!(
                            hd == HiloEngine::HipccFlat,
                            down == HiloEngine::Pm,
                            "{m} {k} {p}"
                        );
                        assert_eq!(
                            hb == HiloEngine::HipccFlat,
                            blend == HiloEngine::Pm,
                            "{m} {k} {p}"
                        );
                        if down != HiloEngine::Pm {
                            assert_eq!(hd, down, "{m} {k} {p}");
                        }
                        if blend != HiloEngine::Pm {
                            assert_eq!(hb, blend, "{m} {k} {p}");
                        }
                    }
                }
            }
        }
        // The three decode occurrences, spelled out: controller down P=1 / P=3 (compact F16), dyn-tap P=2
        // (F32), blend P=1 / P=3 (compact F16).
        for p in [1, 3] {
            assert_eq!(
                halo_hilo_down_engine(64, 4608, p, HiloWeights::F16),
                HiloEngine::HipccFlat
            );
        }
        assert_eq!(
            halo_hilo_down_engine(32, 2304, 2, HiloWeights::F32),
            HiloEngine::HipccFlat
        );
        // A controller down is never an F32 launch and the dynamic taps are never an F16 one.
        assert_eq!(
            halo_hilo_down_engine(64, 4608, 1, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(
            halo_hilo_down_engine(32, 2304, 2, HiloWeights::F16),
            HiloEngine::Hipcc
        );
        for p in [1, 3] {
            assert_eq!(halo_hilo_blend_engine(2304, 64, p), HiloEngine::HipccFlat);
        }
        assert_eq!(
            halo_hilo_down_engine(24, 2304, 1, HiloWeights::F32),
            HiloEngine::HipccSinkOwned
        );
        assert_eq!(
            halo_hilo_down_engine(16, 2304, 1, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(
            halo_hilo_down_engine(64, 2304, 1, HiloWeights::F16),
            HiloEngine::Hipcc
        );
        assert_eq!(halo_hilo_blend_engine(2304, 128, 1), HiloEngine::Hipcc);
    }

    /// The two flat symbols are Halo hipcc objects of one module, owned on Halo and not on gfx1100.
    #[test]
    fn halo_flat_hilo_objects_are_registered_and_halo_only() {
        use crate::inkling2_hilo as hl;
        for sym in [
            hl::INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11,
            hl::INKLING2_GEMM_HILO_H16_R1_FLAT_GFX11,
            hl::INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX11,
        ] {
            let h = HALO_HIPCC_OBJECTS
                .iter()
                .find(|h| h.symbol == sym)
                .unwrap_or_else(|| panic!("{sym} registered"));
            assert_eq!(h.module, hl::INKLING2_HILO_FLAT_GFX11_MODULE);
            assert!(h.src.contains(&format!("void {sym}(")), "{sym}");
            assert!(is_halo_owned_object(sym, None));
            assert!(OwnedArch::Gfx1151.is_owned_object(sym, None));
            assert!(!is_m4b_owned_object(sym, None));
            assert!(!OwnedArch::Gfx1100.is_owned_object(sym, None));
        }
        assert!(OwnedSubstSet::HALO.contains(Subst::Hilo));
        assert_eq!(OwnedSubstSet::M4B.raw() & HALO_TAG, 0);
    }

    #[test]
    fn halo_substitutes_the_route_row_pair_with_the_shared_object() {
        // The seam, and the two hipcc symbols of the split pair (one module, one source: the exact
        // object the XTX program loads, built for gfx1151 by the Halo toolchain).
        assert!(OwnedSubstSet::HALO.contains(Subst::RouteRow));
        assert!(
            OwnedArch::admit_scope(Some(OwnedArch::Gfx1151), "gfx1151", OwnedSubstSet::HALO)
                .is_ok()
        );
        let pair: Vec<&str> = HALO_HIPCC_OBJECTS
            .iter()
            .filter(|o| o.module == INKLING2_FUSE_ROW_ROUTE_OWN_MODULE)
            .map(|o| o.symbol)
            .collect();
        assert_eq!(
            pair,
            [INKLING2_FZ_ROUTE_TOPK_OWN, INKLING2_FZ_ROUTE_PROD_OWN]
        );
        for o in HALO_HIPCC_OBJECTS
            .iter()
            .filter(|o| o.module == INKLING2_FUSE_ROW_ROUTE_OWN_MODULE)
        {
            assert!(o.src == INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC);
            assert!(is_halo_owned_object(o.symbol, None), "{}", o.symbol);
            assert!(OwnedArch::Gfx1151.is_owned_object(o.symbol, None));
        }
        // The incumbent fused route row is not an owned object.
        assert!(!is_halo_owned_object("inkling2_fz_route_row_f32", None));
        assert!(!OwnedArch::Gfx1151.is_owned_object("inkling2_fz_route_row_f32", None));
        // The XTX set still carries the pair and is refused on Halo.
        assert!(OwnedSubstSet::M4B.contains(Subst::RouteRow));
        assert!(
            OwnedArch::admit_scope(Some(OwnedArch::Gfx1151), "gfx1151", OwnedSubstSet::M4B)
                .is_err()
        );
    }

    /// On gfx1201 the decode shapes and the sink run on the flat gfx12 objects over the gfx1100 PM domain plus the
    /// sink (the controller down on the compact-F16 object, the sink and dynamic taps on the F32 one); every other
    /// shape stays the incumbent, and nothing is ever a PM or gfx11 sink launch there.
    #[test]
    fn r9_hilo_decode_shapes_run_on_the_flat_objects() {
        for o in isa::DECODE_STEP {
            let want = match isa_engine(isa::classify(&o)) {
                HiloEngine::Pm | HiloEngine::HipccSinkOwned => HiloEngine::HipccFlat,
                e => e,
            };
            let wfmt = if o.kind == isa::LaunchKind::Controller {
                HiloWeights::F16
            } else {
                HiloWeights::F32
            };
            assert_eq!(r9_hilo_down_engine(o.m, o.k, o.p, wfmt), want, "{o:?}");
            if o.kind == isa::LaunchKind::Controller {
                assert_eq!(
                    r9_hilo_blend_engine(2304, 64, o.p),
                    HiloEngine::HipccFlat,
                    "{o:?}"
                );
            }
        }
        for wfmt in [HiloWeights::F32, HiloWeights::F16] {
            for m in [0, 8, 16, 24, 32, 48, 64, 80, 128, 2304] {
                for k in [0, 64, 1152, 2304, 3456, 4608, 5760] {
                    for p in 0..=5 {
                        let (down, blend) =
                            (hilo_down_engine(m, k, p, wfmt), hilo_blend_engine(m, k, p));
                        let (rd, rb) = (
                            r9_hilo_down_engine(m, k, p, wfmt),
                            r9_hilo_blend_engine(m, k, p),
                        );
                        assert!(rd != HiloEngine::Pm && rd != HiloEngine::HipccSinkOwned);
                        assert_ne!(rb, HiloEngine::Pm);
                        assert_eq!(
                            rd == HiloEngine::HipccFlat,
                            matches!(down, HiloEngine::Pm | HiloEngine::HipccSinkOwned),
                            "{m} {k} {p}"
                        );
                        assert_eq!(rb == HiloEngine::HipccFlat, blend == HiloEngine::Pm);
                        if rd != HiloEngine::HipccFlat {
                            assert_eq!(rd, down);
                        }
                        if rb != HiloEngine::HipccFlat {
                            assert_eq!(rb, blend);
                        }
                    }
                }
            }
        }
        // The decode occurrences, spelled out: controller down P=1 / P=3 (compact F16), dyn-tap P=2 and the
        // sink P=1 (F32), blend P=1 / P=3 (compact F16).
        for p in [1, 3] {
            assert_eq!(
                r9_hilo_down_engine(64, 4608, p, HiloWeights::F16),
                HiloEngine::HipccFlat,
                "{p}"
            );
        }
        for (m, k, p) in [(32, 2304, 2), (24, 2304, 1)] {
            assert_eq!(
                r9_hilo_down_engine(m, k, p, HiloWeights::F32),
                HiloEngine::HipccFlat,
                "{m} {k} {p}"
            );
        }
        // A controller down is never an F32 launch and the dynamic taps are never an F16 one.
        assert_eq!(
            r9_hilo_down_engine(64, 4608, 1, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(
            r9_hilo_down_engine(32, 2304, 2, HiloWeights::F16),
            HiloEngine::Hipcc
        );
        for p in [1, 3] {
            assert_eq!(r9_hilo_blend_engine(2304, 64, p), HiloEngine::HipccFlat);
        }
        assert_eq!(
            r9_hilo_down_engine(24, 2304, 2, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(
            r9_hilo_down_engine(16, 2304, 1, HiloWeights::F32),
            HiloEngine::Hipcc
        );
        assert_eq!(r9_hilo_blend_engine(2304, 128, 1), HiloEngine::Hipcc);
    }

    /// The three gfx12 flat symbols are R9 hipcc objects of one module, owned on gfx1201 and nowhere else.
    #[test]
    fn r9_flat_hilo_objects_are_registered_and_r9_only() {
        use crate::inkling2_hilo as hl;
        for sym in [
            hl::INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12,
            hl::INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12,
            hl::INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12,
        ] {
            let h = R9_HIPCC_OBJECTS
                .iter()
                .find(|h| h.symbol == sym)
                .unwrap_or_else(|| panic!("{sym} registered"));
            assert_eq!(h.module, hl::INKLING2_HILO_FLAT_GFX12_MODULE);
            assert!(h.src.contains(&format!("void {sym}(")), "{sym}");
            assert!(is_r9_owned_object(sym, None));
            assert!(OwnedArch::Gfx1201.is_owned_object(sym, None));
            assert!(!OwnedArch::Gfx1151.is_owned_object(sym, None));
            assert!(!OwnedArch::Gfx1100.is_owned_object(sym, None));
        }
        assert_eq!(OwnedSubstSet::M4B.raw() & R9_TAG, 0);
        assert_eq!(OwnedSubstSet::HALO.raw() & R9_TAG, 0);
    }

    #[test]
    fn no_scope_substitutes_nothing() {
        assert!(!scope_active());
        for s in [
            Subst::Mix,
            Subst::Hilo,
            Subst::AttnPartial,
            Subst::AttnPost,
            Subst::RouteRow,
            Subst::Sink,
            Subst::Segs,
            Subst::Experts,
            Subst::Router,
        ] {
            assert!(!active(s));
        }
        assert!(mix_entries().is_none());
    }

    #[test]
    fn owned_object_recognition_covers_symbols_and_digests() {
        assert!(is_m4b_owned_object(
            "inkling2_fz_route_prod_own_gfx11",
            None
        ));
        assert!(is_m4b_owned_object(
            "inkling2_fz_route_row_f32_own_gfx11",
            None
        ));
        assert!(is_m4b_owned_object("inkling2_hilo_down_pm_gfx1100", None));
        // The router twin is refused by symbol and by its exact `.co` digest; the incumbent pair stays recordable.
        assert!(is_m4b_owned_object(
            "inkling2_router_f16_set_pm_gfx1100",
            None
        ));
        assert!(is_m4b_owned_object(
            "renamed",
            Some("cf05b4d7add824df9f200c6d0f8043d9a04cd9ca0c6354aae7474fd1bb624505")
        ));
        assert!(!is_m4b_owned_object("convert_f32_to_f16", None));
        assert!(!is_m4b_owned_object("gemm_mw16_set_wmma", None));
        assert!(is_m4b_owned_object(
            "anything",
            Some(obj::HILO_BLEND_GFX1100.sha256)
        ));
        assert!(is_m4b_owned_object(
            "inkling2_fz_mix_norm_rot_f32_pm_go0_gfx1100",
            None
        ));
        assert!(!is_m4b_owned_object("inkling2_fz_mix_norm_rot_f32", None));
        assert!(!is_m4b_owned_object(
            "inkling2_attn_fa2_partial_pos_gfx11",
            Some("00")
        ));
    }

    fn empty_tables() -> Arc<OwnedTables> {
        Arc::new(OwnedTables {
            mix: Arc::from(Vec::<MixEntry>::new()),
            pinned: Vec::new(),
            route: RouteRowMode::Split,
        })
    }

    /// The scope is RAII: active inside, cleared on drop, a nested scope is refused, and an unwind clears it.
    #[test]
    fn the_scope_is_raii_refuses_nesting_and_clears_on_unwind() {
        assert!(!scope_active());
        {
            let g = enter_scope(OwnedSubstSet::M4B, empty_tables()).unwrap();
            assert!(scope_active() && active(Subst::Mix) && active(Subst::Sink));
            let nested = enter_scope(OwnedSubstSet::NONE, empty_tables());
            assert!(nested.is_err(), "nested scope");
            // The refused nested attempt left the outer scope intact.
            assert!(scope_active() && active(Subst::Hilo));
            drop(g);
        }
        assert!(!scope_active() && !active(Subst::Mix));
        let r = std::panic::catch_unwind(|| {
            let _g = enter_scope(OwnedSubstSet::M4B, empty_tables()).unwrap();
            assert!(scope_active());
            panic!("unwind through the guard");
        });
        assert!(r.is_err());
        assert!(!scope_active(), "cleared on panic");
        // A partial set substitutes only its members.
        let g = enter_scope(OwnedSubstSet::NONE.with(Subst::Sink), empty_tables()).unwrap();
        assert!(active(Subst::Sink) && !active(Subst::Mix) && !active(Subst::AttnPost));
        drop(g);
    }
}
