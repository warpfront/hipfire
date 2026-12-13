// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2 mix/norm/rotate PeaceMaker twin family on exact gfx1151 (Strix Halo), eager decode.
//!
//! The certified family (`peacemaker-isa` `kernels/inkling2_mix.rs`, receipts `M1A.md`): eight F32 launch
//! shapes and three Q8-sidecar shapes, one `.co` per (mode, shape), every pointer its own explicit
//! `global_buffer` kernarg, 120-224 byte flat images laid out by [`shape::Shape::layout`] (the emitter's layout,
//! mirrored here because `peacemaker-isa` is a dev-dependency of this crate; the unit tests compare every shape's
//! layout, symbol and module names against `peacemaker_isa::kernels::inkling2_mix`). The objects and their
//! `railgun-cert` receipts are embedded here with their SHA-256 pins ([`OBJECTS`], `kernels/inkling2_mix_pm_gfx1151/`).
//!
//! # Binding
//!
//! [`Gpu::inkling2_mix_pm_bind`] (default on exact gfx1151; `hipfire-arch-inkling2` calls it once at model load
//! unless the developer variable `HIPFIRE_INKLING2_MIX_PM=0` kills it; an explicit `=1` off gfx1151 is refused) registers every object through
//! [`Gpu::railgun_register_pinned_object`]: the receipt is admitted against the object's bytes and the pin, the
//! module is loaded, and the loaded symbol owner is proven to be exactly those bytes. The result is an immutable
//! [`Binding`] (exact `gfx1151`, 11 digests); nothing mutates it afterwards and there is no per-kernel flag.
//!
//! The existing seams [`Gpu::inkling2_fz_mix_norm_rot`] and [`Gpu::inkling2_fz_mix_norm_rot_q8`] ask the binding
//! about every call ([`route`]): exactly one-row (`rows == 1`), `n == 2304`, and a (mode, shape) of the table map to
//! the object and a flat kernarg built by the typed launcher; **everything else runs the unchanged hipcc path**,
//! counted per reason ([`MixPmStats`]). The twin writes nothing outside its domain, so the typed launcher
//! ([`Gpu::inkling2_mix_pm_launch_entry`]) re-checks the call against the entry and returns an error, never a no-op.
//! No allocation, JIT or synchronization happens in a bound launch (the kernarg image is a stack array; objects
//! are loaded at bind).

use std::ffi::c_void;
use std::sync::Arc;

use self::shape as pm;
pub(crate) use self::shape::Mode;
use hip_bridge::{HipError, HipResult};

use crate::dispatch::{Gpu, ReplayLaunchBindings};
use crate::inkling2_fuse::{Inkling2FzMixNormRot, FZ_ELEMS, FZ_THREADS};

/// Launch shapes and the flat kernarg layout of the family, mirrored from
/// `peacemaker_isa::kernels::inkling2_mix` (`Shape::parse` / `Shape::layout`, `KA_*`): unit-tested equal.
pub(crate) mod shape {
    pub const KERNARG_LIMIT: usize = 512;
    pub const N_EMBD: u32 = 2304;
    pub const MAX_QROWS: usize = 4;
    pub const MAX_TARGETS: usize = 3;
    pub const MAX_ROTS: usize = 5;
    pub const KA_NSTATES: u32 = 48;
    pub const KA_BLOCKS_Z: u32 = 52;
    pub const KA_QUERY: u32 = 56;
    pub const KA_SIGNS1: u32 = 64;
    pub const KA_SIGNS2: u32 = 72;
    pub const KA_ROWS: u32 = 80;
    const KA_FIRST_ROW: u32 = 96;
    pub const NO_OFF: u32 = u32::MAX;

    /// What each rot output is.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mode {
        F32,
        Q8,
    }
    impl Mode {
        pub fn name(self) -> &'static str {
            match self {
                Mode::F32 => "f32",
                Mode::Q8 => "q8",
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TgtShape {
        pub gamma: bool,
        pub out: bool,
        pub n_rot: u8,
    }
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct RowShape {
        pub raw: bool,
        pub targets: Vec<TgtShape>,
    }
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Shape {
        pub rows: Vec<RowShape>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct TgtLayout {
        pub gamma: u32,
        pub out: u32,
        pub out_ld: u32,
        pub eps: u32,
        pub awq: Vec<u32>,
        pub rot: Vec<u32>,
    }
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct RowLayout {
        pub raw: u32,
        pub raw_ld: u32,
        pub targets: Vec<TgtLayout>,
    }
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Layout {
        pub rows: Vec<RowLayout>,
        /// `kernarg_segment_size` (the explicit image, rounded up to 8).
        pub segment: u32,
    }

    struct Alloc(u32);
    impl Alloc {
        fn take(&mut self, size: u32, align: u32) -> u32 {
            self.0 = self.0.div_ceil(align) * align;
            let o = self.0;
            self.0 += size;
            o
        }
    }

    impl Shape {
        /// `rows` joined by `_`; a row is `e` (nothing) or `[R]` followed by its targets `<g|n><o|x><rots>`.
        pub fn parse(code: &str) -> Result<Shape, String> {
            let bad = || format!("inkling2_mix_pm: bad shape code {code:?}");
            let mut rows = Vec::new();
            for tok in code.split('_') {
                let mut row = RowShape {
                    raw: false,
                    targets: Vec::new(),
                };
                if tok != "e" {
                    let body = match tok.strip_prefix('R') {
                        Some(rest) => {
                            row.raw = true;
                            rest
                        }
                        None => tok,
                    };
                    if body.len() % 3 != 0 || !body.is_ascii() {
                        return Err(bad());
                    }
                    for c in body.as_bytes().chunks(3) {
                        let gamma = match c[0] {
                            b'g' => true,
                            b'n' => false,
                            _ => return Err(bad()),
                        };
                        let out = match c[1] {
                            b'o' => true,
                            b'x' => false,
                            _ => return Err(bad()),
                        };
                        if !c[2].is_ascii_digit() {
                            return Err(bad());
                        }
                        row.targets.push(TgtShape {
                            gamma,
                            out,
                            n_rot: c[2] - b'0',
                        });
                    }
                }
                rows.push(row);
            }
            if rows.is_empty()
                || rows.len() > MAX_QROWS
                || rows.iter().any(|r| {
                    r.targets.len() > MAX_TARGETS
                        || r.targets.iter().any(|t| t.n_rot as usize > MAX_ROTS)
                })
            {
                return Err(bad());
            }
            let s = Shape { rows };
            if s.layout().segment as usize > KERNARG_LIMIT {
                return Err(bad());
            }
            Ok(s)
        }

        /// The static kernarg layout: only present operands occupy bytes.
        pub fn layout(&self) -> Layout {
            let mut al = Alloc(KA_FIRST_ROW);
            let mut rows = Vec::new();
            for r in &self.rows {
                let raw = if r.raw { al.take(8, 8) } else { NO_OFF };
                let mut targets = Vec::new();
                for t in &r.targets {
                    let gamma = if t.gamma { al.take(8, 8) } else { NO_OFF };
                    let out = if t.out { al.take(8, 8) } else { NO_OFF };
                    let awq = (0..t.n_rot).map(|_| al.take(8, 8)).collect();
                    let rot = (0..t.n_rot).map(|_| al.take(8, 8)).collect();
                    let out_ld = if t.out { al.take(4, 4) } else { NO_OFF };
                    let eps = al.take(4, 4);
                    targets.push(TgtLayout {
                        gamma,
                        out,
                        out_ld,
                        eps,
                        awq,
                        rot,
                    });
                }
                let raw_ld = if r.raw { al.take(4, 4) } else { NO_OFF };
                rows.push(RowLayout {
                    raw,
                    raw_ld,
                    targets,
                });
            }
            Layout {
                rows,
                segment: al.0.div_ceil(8) * 8,
            }
        }
    }

    impl Shape {
        /// The canonical code of the shape (inverse of [`Shape::parse`]).
        pub fn code(&self) -> String {
            self.rows
                .iter()
                .map(|r| {
                    let mut s = String::new();
                    if r.raw {
                        s.push('R');
                    }
                    for t in &r.targets {
                        s.push(if t.gamma { 'g' } else { 'n' });
                        s.push(if t.out { 'o' } else { 'x' });
                        s.push((b'0' + t.n_rot) as char);
                    }
                    if s.is_empty() {
                        s.push('e');
                    }
                    s
                })
                .collect::<Vec<_>>()
                .join("_")
        }

        /// Whether any target feeds a rotation producer.
        pub fn any_rot(&self) -> bool {
            self.rows
                .iter()
                .any(|r| r.targets.iter().any(|t| t.n_rot > 0))
        }
    }

    /// `inkling2_fz_mix_norm_rot_<mode>_pm_<code>_gfx1151`.
    pub fn symbol(shape: &Shape, mode: Mode) -> String {
        format!(
            "inkling2_fz_mix_norm_rot_{}_pm_{}_gfx1151",
            mode.name(),
            shape.code()
        )
    }
    /// `inkling2_mix_pm_<mode>_<code>_gfx1151`.
    pub fn module(shape: &Shape, mode: Mode) -> String {
        format!("inkling2_mix_pm_{}_{}_gfx1151", mode.name(), shape.code())
    }
}

/// The only architecture the family is certified for here.
pub const ARCH: &str = "gfx1151";
/// The only row width the twin supports (`n_embd`).
pub const N_EMBD: usize = pm::N_EMBD as usize;
/// Developer variable the Inkling-2 loader reads once at load: the kill switch of the exact-gfx1151 default
/// (`=0` leaves the family unbound and hipcc runs; unset or `=1` binds on gfx1151).
pub const ENV: &str = "HIPFIRE_INKLING2_MIX_PM";

/// Whether a load binds the family: `arch` is the device arch, `var` the once-read variable (`Some(true)` for
/// `=1`, `Some(false)` for `=0`, `None` for unset; the loader refuses any other spelling). Unset binds only on exact
/// [`ARCH`]; an explicit `=1` always attempts the bind, which [`Gpu::inkling2_mix_pm_bind`] refuses off [`ARCH`].
pub fn load_binds(arch: &str, var: Option<bool>) -> bool {
    match var {
        Some(v) => v,
        None => arch == ARCH,
    }
}

/// One embedded, pinned object of the family.
pub struct PinnedMixObject {
    pub mode: pm::Mode,
    /// [`pm::Shape::code`].
    pub code: &'static str,
    pub module: &'static str,
    pub symbol: &'static str,
    /// Lowercase SHA-256 of `image` (the pin).
    pub sha256: &'static str,
    pub image: &'static [u8],
    /// `railgun-cert certify` receipt of exactly `image`.
    pub receipt: &'static [u8],
}

macro_rules! object {
    ($mode:ident, $m:literal, $code:literal, $sha:literal) => {
        PinnedMixObject {
            mode: pm::Mode::$mode,
            code: $code,
            module: concat!("inkling2_mix_pm_", $m, "_", $code, "_gfx1151"),
            symbol: concat!("inkling2_fz_mix_norm_rot_", $m, "_pm_", $code, "_gfx1151"),
            sha256: $sha,
            image: include_bytes!(concat!(
                "../../../kernels/inkling2_mix_pm_gfx1151/",
                $m,
                "_",
                $code,
                ".co"
            )),
            receipt: include_bytes!(concat!(
                "../../../kernels/inkling2_mix_pm_gfx1151/",
                $m,
                "_",
                $code,
                ".receipt.json"
            )),
        }
    };
}

/// The eight F32 shapes then the three Q8 shapes (the shapes with rotations).
pub const OBJECTS: [PinnedMixObject; 11] = [
    object!(
        F32,
        "f32",
        "go0",
        "f8ee2465820df52d3ad2580cb5a1bbd1fde71d4b149a65ec98cdf53d04b47b73"
    ),
    object!(
        F32,
        "f32",
        "go3",
        "2a7f87064c72d4ef8243e88fc00a1a3249fb0b6c13db698fb81dc172b38dbde9"
    ),
    object!(
        F32,
        "f32",
        "go1_go1_go1",
        "e33640d775670d85554cea25faf32aa4f43bd17fd9e1c3f6652596521cc9baf8"
    ),
    object!(
        F32,
        "f32",
        "go1_gx1_gx1",
        "8a675d8387b3935b369f5d40fdcf9ff71088863ad90a02224dbf6f98cc58213e"
    ),
    object!(
        F32,
        "f32",
        "Rno0",
        "6ba4aaf17cb7bb3ae3fded8d0cc30f56a45c9e2bfea7b424078035f1d32a950e"
    ),
    object!(
        F32,
        "f32",
        "Rno0no0no0",
        "c6fe244bc5d6c3137d317b24915966c97a3e64f9cdd680f0b01a0c23feeeebe9"
    ),
    object!(
        F32,
        "f32",
        "Rno0_Rno0_Rno0",
        "8f97ddd0cd30083db01c7e39586dfed601546b705daea8878e3fb3a6939d65a5"
    ),
    object!(
        F32,
        "f32",
        "Rno0_Rno0_Rno0_Rno0",
        "f76b039873971855f23632652a71edbc9804b687c7442ccca825301402b540fc"
    ),
    object!(
        Q8,
        "q8",
        "go3",
        "64ff86ce097608c8715d61ce095ca833ea51e94e071fd77436501a3d8a75b07b"
    ),
    object!(
        Q8,
        "q8",
        "go1_go1_go1",
        "a9558aebb2424af725faf7a738bf0bcddd5c04fc854c128fe19fa78f908d8514"
    ),
    object!(
        Q8,
        "q8",
        "go1_gx1_gx1",
        "fa1b56a7d700f4386330518cd8289c04e1f97572ffde5c3c3cd48ea1dc192b55"
    ),
];

/// Why a call at a bound seam stays on hipcc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipccWhy {
    /// More than one row (prefill chunks): not a decode occurrence.
    NotOneRow = 0,
    /// `n != 2304`: the twin writes nothing there.
    WidthNot2304 = 1,
    /// (mode, shape) is not one of the 11 certified objects.
    ShapeNotCertified = 2,
    /// Lab harness suspended the binding (paired oracle arm).
    #[cfg(feature = "lab")]
    LabSuspended = 3,
}

impl HipccWhy {
    pub const N: usize = 4;
    pub fn name(self) -> &'static str {
        match self {
            HipccWhy::NotOneRow => "rows_not_1",
            HipccWhy::WidthNot2304 => "n_not_2304",
            HipccWhy::ShapeNotCertified => "shape_not_certified",
            #[cfg(feature = "lab")]
            HipccWhy::LabSuspended => "lab_suspended",
        }
    }
}

/// Disposition of one seam call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixPmRoute {
    /// No binding on this load: the unchanged hipcc path, not counted.
    Unbound,
    /// Entry index of the bound PM object.
    Pm(usize),
    Hipcc(HipccWhy),
}

/// Per-load counters of a [`Binding`] (plain adds; the seam is `&mut self`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MixPmStats {
    /// PM launches per entry of [`OBJECTS`] order.
    pub pm_by_object: [u64; 11],
    /// hipcc launches at a bound seam, `[mode: F32, Q8][reason]`.
    pub hipcc: [[u64; HipccWhy::N]; 2],
}

impl MixPmStats {
    pub fn pm_total(&self) -> u64 {
        self.pm_by_object.iter().sum()
    }
    pub fn hipcc_total(&self) -> u64 {
        self.hipcc.iter().flatten().sum()
    }
}

pub(crate) struct Entry {
    pub(crate) mode: pm::Mode,
    pub(crate) key: u128,
    pub(crate) code: &'static str,
    pub(crate) symbol: &'static str,
    pub(crate) layout: pm::Layout,
    pub(crate) qr: usize,
}

/// The immutable load-time binding: exact gfx1151, 11 objects whose loaded owner was proven.
pub(crate) struct Binding {
    entries: Arc<[Entry]>,
    /// `(code, loaded artifact sha256, receipt sha256, tier)` per entry, for reports.
    digests: Vec<(String, String, String, String)>,
    pub(crate) stats: MixPmStats,
    #[cfg(feature = "lab")]
    lab: LabState,
}

#[cfg(feature = "lab")]
#[derive(Default)]
struct LabState {
    suspended: bool,
    /// `Some(digest_outputs)` while a ledger is recording.
    ledger: Option<bool>,
    rows: Vec<MixPmLedgerRow>,
    /// Corrupt one output word of the Nth PM occurrence recorded since the ledger started.
    plant: Option<usize>,
    pm_seen: usize,
}

/// One seam occurrence (lab ledger).
#[cfg(feature = "lab")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixPmLedgerRow {
    pub mode: &'static str,
    /// [`pm::Shape::code`] of the call (or `?` for a call outside the decode limits).
    pub code: String,
    pub rows: usize,
    pub n: usize,
    /// `pm:<symbol>` or `hipcc:<reason>`.
    pub disposition: String,
    /// SHA-256 over every raw / out / rotation buffer of the call after it ran (whole buffers).
    pub digest: Option<String>,
}

// ---- shape keys -------------------------------------------------------------------------------------------------

/// Injective key of a shape: per row `1_raw_nt(2)`, per target `gamma out n_rot(3)`; the leading `1` of the first
/// row header makes the integer unambiguous without the row count.
#[derive(Default)]
struct KeyBuilder(u128);

impl KeyBuilder {
    fn row(&mut self, raw: bool, targets: usize) {
        self.0 = (self.0 << 4) | 0b1000 | ((raw as u128) << 2) | (targets as u128 & 3);
    }
    fn target(&mut self, gamma: bool, out: bool, n_rot: usize) {
        self.0 =
            (self.0 << 5) | ((gamma as u128) << 4) | ((out as u128) << 3) | (n_rot as u128 & 7);
    }
}

pub(crate) fn shape_key(shape: &pm::Shape) -> u128 {
    let mut k = KeyBuilder::default();
    for r in &shape.rows {
        k.row(r.raw, r.targets.len());
        for t in &r.targets {
            k.target(t.gamma, t.out, t.n_rot as usize);
        }
    }
    k.0
}

/// The key of a call's shape; `None` when a row has more than 3 targets or a target more than 5 rotations (outside
/// every certified shape; the key could not represent it).
pub(crate) fn call_key(a: &Inkling2FzMixNormRot<'_>) -> Option<u128> {
    let mut k = KeyBuilder::default();
    for o in a.out {
        if o.targets.len() > pm::MAX_TARGETS {
            return None;
        }
        k.row(o.raw.is_some(), o.targets.len());
        for t in &o.targets {
            if t.rots.len() > pm::MAX_ROTS {
                return None;
            }
            k.target(t.gamma.is_some(), t.out.is_some(), t.rots.len());
        }
    }
    (a.out.len() <= pm::MAX_QROWS).then_some(k.0)
}

fn mode_ix(mode: pm::Mode) -> usize {
    match mode {
        pm::Mode::F32 => 0,
        pm::Mode::Q8 => 1,
    }
}

impl Binding {
    fn route(&mut self, mode: pm::Mode, a: &Inkling2FzMixNormRot<'_>) -> MixPmRoute {
        #[cfg(feature = "lab")]
        if self.lab.suspended {
            return self.hipcc(mode, HipccWhy::LabSuspended);
        }
        if a.rows != 1 {
            return self.hipcc(mode, HipccWhy::NotOneRow);
        }
        if a.n != N_EMBD {
            return self.hipcc(mode, HipccWhy::WidthNot2304);
        }
        let Some(key) = call_key(a) else {
            return self.hipcc(mode, HipccWhy::ShapeNotCertified);
        };
        match self
            .entries
            .iter()
            .position(|e| e.mode == mode && e.key == key)
        {
            Some(i) => MixPmRoute::Pm(i),
            None => self.hipcc(mode, HipccWhy::ShapeNotCertified),
        }
    }

    fn hipcc(&mut self, mode: pm::Mode, why: HipccWhy) -> MixPmRoute {
        self.stats.hipcc[mode_ix(mode)][why as usize] += 1;
        MixPmRoute::Hipcc(why)
    }
}

// ---- typed launcher ---------------------------------------------------------------------------------------------

fn put32(img: &mut [u8], off: u32, v: u32) {
    img[off as usize..off as usize + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(img: &mut [u8], off: u32, v: u64) {
    img[off as usize..off as usize + 8].copy_from_slice(&v.to_le_bytes());
}

fn refuse<T>(what: String) -> HipResult<T> {
    Err(HipError::new(0, &format!("inkling2_mix_pm: {what}")))
}

impl Gpu {
    /// Bind the certified gfx1151 mix family for this load (default on exact gfx1151, `=0` kill; see the module docs): every object is
    /// registered through [`Gpu::railgun_register_pinned_object`] (receipt admitted against the bytes and the pin,
    /// loaded symbol owner proven). Idempotent for the same objects; refused off exact `gfx1151`, inside plan
    /// mode, or on any digest/receipt/ABI mismatch, with nothing bound.
    pub fn inkling2_mix_pm_bind(&mut self) -> Result<(), String> {
        if self.arch != ARCH {
            return Err(format!(
                "inkling2_mix_pm: the family is certified for exact {ARCH}, this device is {}",
                self.arch
            ));
        }
        if self.scratch.inkling2_mix_pm.is_some() {
            return Ok(());
        }
        let mut entries = Vec::with_capacity(OBJECTS.len());
        let mut digests = Vec::with_capacity(OBJECTS.len());
        for o in &OBJECTS {
            let shape = pm::Shape::parse(o.code)?;
            if pm::symbol(&shape, o.mode) != o.symbol || pm::module(&shape, o.mode) != o.module {
                return Err(format!(
                    "inkling2_mix_pm: {} names do not match the emitter",
                    o.code
                ));
            }
            let layout = shape.layout();
            let facts = self
                .railgun_register_pinned_object(
                    o.module,
                    Arc::from(o.image),
                    o.sha256,
                    o.receipt,
                    &[o.symbol],
                )?
                .remove(0);
            if facts.facts.segment_bytes != layout.segment {
                return Err(format!(
                    "inkling2_mix_pm: {} receipt kernarg segment {} != layout {}",
                    o.symbol, facts.facts.segment_bytes, layout.segment
                ));
            }
            digests.push((
                o.code.to_owned(),
                facts.kref.artifact_sha256.clone(),
                facts.kref.receipt_sha256.clone(),
                facts.kref.tier.clone(),
            ));
            entries.push(Entry {
                mode: o.mode,
                key: shape_key(&shape),
                code: o.code,
                symbol: o.symbol,
                layout,
                qr: shape.rows.len(),
            });
        }
        self.scratch.inkling2_mix_pm = Some(Binding {
            entries: entries.into(),
            digests,
            stats: MixPmStats::default(),
            #[cfg(feature = "lab")]
            lab: LabState::default(),
        });
        Ok(())
    }

    /// Whether this load has the mix family bound.
    pub fn inkling2_mix_pm_bound(&self) -> bool {
        self.scratch.inkling2_mix_pm.is_some()
    }

    /// Counters of the bound family (`None` when unbound).
    pub fn inkling2_mix_pm_stats(&self) -> Option<MixPmStats> {
        self.scratch
            .inkling2_mix_pm
            .as_ref()
            .map(|b| b.stats.clone())
    }

    /// `(code, loaded artifact sha256, receipt sha256, tier)` of every bound object.
    pub fn inkling2_mix_pm_digests(&self) -> Vec<(String, String, String, String)> {
        self.scratch
            .inkling2_mix_pm
            .as_ref()
            .map(|b| b.digests.clone())
            .unwrap_or_default()
    }

    /// How a call at the mix seam of `mode` is routed (counted); [`MixPmRoute::Unbound`] without a binding.
    pub(crate) fn inkling2_mix_pm_route(
        &mut self,
        mode: pm::Mode,
        a: &Inkling2FzMixNormRot<'_>,
    ) -> MixPmRoute {
        if let Some(entries) = crate::owned_subst::mix_entries() {
            return route_in(&entries, mode, a);
        }
        match self.scratch.inkling2_mix_pm.as_mut() {
            Some(b) => b.route(mode, a),
            None => MixPmRoute::Unbound,
        }
    }

    /// The typed launcher: PM entry `idx` for exactly the call `a`. Any call outside the entry (mode, shape, one
    /// row, `n == 2304`, operand strides) is an error, never a launch that writes nothing. `z` is the hipcc
    /// `grid.z` of the call (the split depth; 1 for the Q8 sidecar launch).
    pub(crate) fn inkling2_mix_pm_launch_entry(
        &mut self,
        idx: usize,
        mode: pm::Mode,
        a: &Inkling2FzMixNormRot<'_>,
        signs1: *const c_void,
        signs2: *const c_void,
        z: u32,
    ) -> HipResult<()> {
        let scoped = crate::owned_subst::mix_entries();
        let entries = match &scoped {
            Some(e) => Arc::clone(e),
            None => {
                let Some(b) = self.scratch.inkling2_mix_pm.as_mut() else {
                    return refuse("no binding".into());
                };
                Arc::clone(&b.entries)
            }
        };
        let Some(e) = entries.get(idx) else {
            return refuse(format!("entry {idx} is not in the table"));
        };
        if e.mode != mode {
            return refuse(format!(
                "entry {} is {}, the call is {}",
                e.code,
                e.mode.name(),
                mode.name()
            ));
        }
        if a.rows != 1 || a.n != N_EMBD {
            return refuse(format!(
                "{}: rows {} n {} is outside the certified domain (rows 1, n {N_EMBD})",
                e.code, a.rows, a.n
            ));
        }
        if call_key(a) != Some(e.key) || a.out.len() != e.qr {
            return refuse(format!("the call is not shape {}", e.code));
        }
        if z == 0 || (mode == pm::Mode::Q8 && z != 1) {
            return refuse(format!("{}: grid.z {z}", e.code));
        }
        let ptr = |t: &crate::dispatch::GpuTensor| t.buf.as_ptr() as u64;
        let ld = |v: usize| -> HipResult<u32> {
            u32::try_from(v).or_else(|_| refuse(format!("{}: stride {v} exceeds u32", e.code)))
        };
        let lay = &e.layout;
        let seg = lay.segment as usize;
        debug_assert!(seg <= pm::KERNARG_LIMIT as usize);
        let mut img = [0u8; pm::KERNARG_LIMIT as usize];
        if a.query.is_none() {
            // Plain rows: state k is row k's input.
            for (k, s) in a.states.iter().enumerate() {
                put64(&mut img, 8 * k as u32, ptr(s));
            }
            put32(&mut img, pm::KA_NSTATES, 0);
        } else {
            for (i, s) in a.states.iter().enumerate() {
                put64(&mut img, 8 * i as u32, ptr(s));
            }
            put32(&mut img, pm::KA_NSTATES, a.states.len() as u32);
        }
        put32(&mut img, pm::KA_BLOCKS_Z, z);
        put64(&mut img, pm::KA_QUERY, a.query.map_or(0, ptr));
        put64(&mut img, pm::KA_SIGNS1, signs1 as u64);
        put64(&mut img, pm::KA_SIGNS2, signs2 as u64);
        put32(&mut img, pm::KA_ROWS, 1);
        put32(&mut img, pm::KA_ROWS + 4, N_EMBD as u32);
        put32(
            &mut img,
            pm::KA_ROWS + 8,
            (1.0f32 / (N_EMBD as f32).sqrt()).to_bits(),
        );
        put32(&mut img, pm::KA_ROWS + 12, a.mix_eps.to_bits());
        for (o, rl) in a.out.iter().zip(&lay.rows) {
            if let Some((t, l)) = o.raw {
                put64(&mut img, rl.raw, ptr(t));
                put32(&mut img, rl.raw_ld, ld(l)?);
            }
            for (t, tl) in o.targets.iter().zip(&rl.targets) {
                if let Some(g) = t.gamma {
                    put64(&mut img, tl.gamma, ptr(g));
                }
                if let Some((x, l)) = t.out {
                    put64(&mut img, tl.out, ptr(x));
                    put32(&mut img, tl.out_ld, ld(l)?);
                }
                put32(&mut img, tl.eps, t.eps.to_bits());
                for (r, (awq, rot)) in t.rots.iter().enumerate() {
                    put64(&mut img, tl.awq[r], ptr(awq));
                    put64(&mut img, tl.rot[r], ptr(rot));
                }
            }
        }
        self.launch_blob_recorded(
            e.symbol,
            [1, e.qr as u32, z],
            [FZ_THREADS as u32, 1, 1],
            0,
            &mut img[..seg],
            ReplayLaunchBindings::NONE,
        )?;
        // Entries are in `OBJECTS` order, so the entry index is the counter slot.
        if scoped.is_none() {
            if let Some(b) = self.scratch.inkling2_mix_pm.as_mut() {
                b.stats.pm_by_object[idx] += 1;
            }
        }
        Ok(())
    }

    /// Common tail of both mix seams: drop the x-rotation caches of the rewritten rotation outputs, then (lab) the
    /// per-occurrence ledger.
    pub(crate) fn inkling2_mix_finish(
        &mut self,
        mode: pm::Mode,
        a: &Inkling2FzMixNormRot<'_>,
        route: MixPmRoute,
    ) -> HipResult<()> {
        for o in a.out {
            for tg in &o.targets {
                for (_, x) in &tg.rots {
                    self.scratch.invalidate_x_caches_for(x.buf.as_ptr());
                }
            }
        }
        #[cfg(feature = "lab")]
        self.lab_mix_ledger(mode, a, route)?;
        #[cfg(not(feature = "lab"))]
        let _ = (mode, route);
        Ok(())
    }

    /// hipcc's `grid.z` of the one-row F32 launch (the split depth), shared by both launchers.
    pub(crate) fn inkling2_mix_one_row_z(a: &Inkling2FzMixNormRot<'_>) -> usize {
        let groups = a.n / 256;
        let max_tasks = a
            .out
            .iter()
            .flat_map(|o| o.targets.iter())
            .map(|tg| tg.rots.len() * groups)
            .max()
            .unwrap_or(0);
        max_tasks.div_ceil(FZ_THREADS / 32).max(1)
    }
}

const _: () = assert!(FZ_ELEMS * FZ_THREADS == N_EMBD);

/// Route of a call over an explicit entry table (the owned scope's gfx1100 family): the same domain rules as the
/// load binding, uncounted. A call outside the certified domain answers [`MixPmRoute::Unbound`] (the unchanged
/// hipcc path).
pub(crate) fn route_in(
    entries: &[Entry],
    mode: pm::Mode,
    a: &Inkling2FzMixNormRot<'_>,
) -> MixPmRoute {
    if a.rows != 1 || a.n != N_EMBD {
        return MixPmRoute::Unbound;
    }
    let Some(key) = call_key(a) else {
        return MixPmRoute::Unbound;
    };
    match entries.iter().position(|e| e.mode == mode && e.key == key) {
        Some(i) => MixPmRoute::Pm(i),
        None => MixPmRoute::Unbound,
    }
}

impl Gpu {
    /// Register the 11 pinned gfx1100 family objects ([`crate::owned_pm_objects::MIX_GFX1100`]) for the owned
    /// scope: each is admitted against its receipt and pin and its loaded owner proven. Returns the entry table
    /// and `(artifact sha256, symbol, facts)` per object. Binds nothing on the `Gpu`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn inkling2_mix_pm_register_gfx1100(
        &mut self,
    ) -> Result<
        (
            Arc<[Entry]>,
            Vec<(String, String, Arc<railgun::kernel::NodeFacts>)>,
        ),
        String,
    > {
        self.inkling2_mix_pm_register_exact(
            crate::owned_pm_objects::ARCH,
            &crate::owned_pm_objects::MIX_GFX1100,
        )
    }

    /// Register the 11 pinned gfx1201 family objects ([`crate::owned_pm_objects::MIX_GFX1201`]) for the exact-gfx1201
    /// (R9700) lab owned scope; same checks as the gfx1100 table. Binds nothing on the `Gpu`: the eager
    /// load binding ([`Gpu::inkling2_mix_pm_bind`]) stays exact gfx1151.
    #[allow(clippy::type_complexity)]
    pub(crate) fn inkling2_mix_pm_register_gfx1201(
        &mut self,
    ) -> Result<
        (
            Arc<[Entry]>,
            Vec<(String, String, Arc<railgun::kernel::NodeFacts>)>,
        ),
        String,
    > {
        self.inkling2_mix_pm_register_exact(
            crate::owned_pm_objects::ARCH_GFX1201,
            &crate::owned_pm_objects::MIX_GFX1201,
        )
    }

    #[allow(clippy::type_complexity)]
    fn inkling2_mix_pm_register_exact(
        &mut self,
        arch: &str,
        objects: &[crate::owned_pm_objects::PinnedMixObject],
    ) -> Result<
        (
            Arc<[Entry]>,
            Vec<(String, String, Arc<railgun::kernel::NodeFacts>)>,
        ),
        String,
    > {
        if self.arch != arch {
            return Err(format!(
                "inkling2_mix_pm: the owned family is certified for exact {arch}, this device is {}",
                self.arch
            ));
        }
        let mut entries = Vec::with_capacity(objects.len());
        let mut pinned = Vec::with_capacity(entries.capacity());
        for o in objects {
            let shape = pm::Shape::parse(o.code)?;
            let mode = match o.mode {
                "f32" => pm::Mode::F32,
                "q8" => pm::Mode::Q8,
                other => return Err(format!("inkling2_mix_pm: unknown mode {other}")),
            };
            let layout = shape.layout();
            let facts = self
                .railgun_register_pinned_object(
                    o.object.module,
                    Arc::from(o.object.image),
                    o.object.sha256,
                    o.object.receipt,
                    &[o.object.symbol],
                )?
                .remove(0);
            if facts.facts.segment_bytes != layout.segment {
                return Err(format!(
                    "inkling2_mix_pm: {} receipt kernarg segment {} != layout {}",
                    o.object.symbol, facts.facts.segment_bytes, layout.segment
                ));
            }
            pinned.push((
                o.object.sha256.to_owned(),
                o.object.symbol.to_owned(),
                facts,
            ));
            entries.push(Entry {
                mode,
                key: shape_key(&shape),
                code: o.code,
                symbol: o.object.symbol,
                layout,
                qr: shape.rows.len(),
            });
        }
        Ok((entries.into(), pinned))
    }
}

impl Gpu {
    /// Register the 11 pinned gfx1151 family objects ([`OBJECTS`]) for the exact-gfx1151 owned scope (the
    /// same objects [`Gpu::inkling2_mix_pm_bind`] binds for the eager load): each is admitted against its
    /// receipt and pin and its loaded owner proven. Returns the entry table and
    /// `(artifact sha256, symbol, facts)` per object. Binds nothing on the `Gpu`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn inkling2_mix_pm_register_gfx1151(
        &mut self,
    ) -> Result<
        (
            Arc<[Entry]>,
            Vec<(String, String, Arc<railgun::kernel::NodeFacts>)>,
        ),
        String,
    > {
        if self.arch != ARCH {
            return Err(format!(
                "inkling2_mix_pm: the owned Halo family is certified for exact {ARCH}, this device is {}",
                self.arch
            ));
        }
        let mut entries = Vec::with_capacity(OBJECTS.len());
        let mut pinned = Vec::with_capacity(entries.capacity());
        for o in &OBJECTS {
            let shape = pm::Shape::parse(o.code)?;
            if pm::symbol(&shape, o.mode) != o.symbol || pm::module(&shape, o.mode) != o.module {
                return Err(format!(
                    "inkling2_mix_pm: {} names do not match the emitter",
                    o.code
                ));
            }
            let layout = shape.layout();
            let facts = self
                .railgun_register_pinned_object(
                    o.module,
                    Arc::from(o.image),
                    o.sha256,
                    o.receipt,
                    &[o.symbol],
                )?
                .remove(0);
            if facts.facts.segment_bytes != layout.segment {
                return Err(format!(
                    "inkling2_mix_pm: {} receipt kernarg segment {} != layout {}",
                    o.symbol, facts.facts.segment_bytes, layout.segment
                ));
            }
            pinned.push((o.sha256.to_owned(), o.symbol.to_owned(), facts));
            entries.push(Entry {
                mode: o.mode,
                key: shape_key(&shape),
                code: o.code,
                symbol: o.symbol,
                layout,
                qr: shape.rows.len(),
            });
        }
        Ok((entries.into(), pinned))
    }
}

// ---- lab harness ------------------------------------------------------------------------------------------------

#[cfg(feature = "lab")]
impl Gpu {
    /// Route every call to hipcc (`true`) or back to the binding (`false`): the paired oracle runs both arms of one
    /// pre-step state on one load. Product code has no such switch.
    pub fn lab_inkling2_mix_pm_suspend(&mut self, on: bool) -> Result<(), String> {
        match self.scratch.inkling2_mix_pm.as_mut() {
            Some(b) => {
                b.lab.suspended = on;
                Ok(())
            }
            None => Err("inkling2_mix_pm: no binding".into()),
        }
    }

    /// Start recording one [`MixPmLedgerRow`] per mix seam occurrence. `digest_outputs`: also synchronize and hash
    /// every output buffer of each occurrence (whole buffers). `plant`: corrupt one word of the first output
    /// buffer of the `plant`-th PM occurrence after it ran (planted control: must be detected).
    pub fn lab_inkling2_mix_pm_ledger_start(
        &mut self,
        digest_outputs: bool,
        plant: Option<usize>,
    ) -> Result<(), String> {
        let b = self
            .scratch
            .inkling2_mix_pm
            .as_mut()
            .ok_or_else(|| "inkling2_mix_pm: no binding".to_string())?;
        b.lab.ledger = Some(digest_outputs);
        b.lab.rows.clear();
        b.lab.plant = plant;
        b.lab.pm_seen = 0;
        Ok(())
    }

    /// Stop recording and return the occurrences in call order.
    pub fn lab_inkling2_mix_pm_ledger_take(&mut self) -> Vec<MixPmLedgerRow> {
        match self.scratch.inkling2_mix_pm.as_mut() {
            Some(b) => {
                b.lab.ledger = None;
                b.lab.plant = None;
                std::mem::take(&mut b.lab.rows)
            }
            None => Vec::new(),
        }
    }

    /// The typed launcher with no hipcc fallback: PM for exactly this call or an error (out of domain, uncertified
    /// shape, wrong mode, unbound). The negative controls call this.
    pub fn lab_inkling2_mix_pm_launch_exact(
        &mut self,
        q8: bool,
        a: &Inkling2FzMixNormRot<'_>,
    ) -> HipResult<()> {
        let mode = if q8 { pm::Mode::Q8 } else { pm::Mode::F32 };
        let Some(b) = self.scratch.inkling2_mix_pm.as_mut() else {
            return refuse("no binding".into());
        };
        let idx = match b.route(mode, a) {
            MixPmRoute::Pm(i) => i,
            MixPmRoute::Hipcc(w) => {
                return refuse(format!(
                    "call is outside the certified domain ({})",
                    w.name()
                ))
            }
            MixPmRoute::Unbound => return refuse("no binding".into()),
        };
        // Same operand-contract checks as the seams (they run before the launcher there).
        if a.out.is_empty() || a.states.is_empty() {
            return refuse("empty call".into());
        }
        let any_rot = a
            .out
            .iter()
            .any(|o| o.targets.iter().any(|t| !t.rots.is_empty()));
        let (s1, s2) = if any_rot {
            self.ensure_mq_signs()?;
            match (
                self.scratch.mq_signs1.as_ref().map(|t| t.buf.as_ptr()),
                self.scratch.mq_signs2.as_ref().map(|t| t.buf.as_ptr()),
            ) {
                (Some(x), Some(y)) => (x as *const c_void, y as *const c_void),
                _ => return refuse("no mq signs".into()),
            }
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        let z = if q8 {
            1
        } else {
            Self::inkling2_mix_one_row_z(a) as u32
        };
        self.inkling2_mix_pm_launch_entry(idx, mode, a, s1, s2, z)?;
        self.inkling2_mix_finish(mode, a, MixPmRoute::Pm(idx))
    }

    fn lab_mix_ledger(
        &mut self,
        mode: pm::Mode,
        a: &Inkling2FzMixNormRot<'_>,
        route: MixPmRoute,
    ) -> HipResult<()> {
        let Some(b) = self.scratch.inkling2_mix_pm.as_ref() else {
            return Ok(());
        };
        let Some(digest_outputs) = b.lab.ledger else {
            return Ok(());
        };
        let code = (|| {
            let mut rows = Vec::new();
            for o in a.out {
                rows.push(pm::RowShape {
                    raw: o.raw.is_some(),
                    targets: o
                        .targets
                        .iter()
                        .map(|t| pm::TgtShape {
                            gamma: t.gamma.is_some(),
                            out: t.out.is_some(),
                            n_rot: t.rots.len().min(255) as u8,
                        })
                        .collect(),
                });
            }
            pm::Shape { rows }.code()
        })();
        let disposition = match route {
            MixPmRoute::Pm(i) => format!("pm:{}", OBJECTS[i].symbol),
            MixPmRoute::Hipcc(w) => format!("hipcc:{}", w.name()),
            MixPmRoute::Unbound => "unbound".to_owned(),
        };
        // Output buffers in a fixed order: per query row raw, then per target out, rotations.
        let mut outs: Vec<&crate::dispatch::GpuTensor> = Vec::new();
        for o in a.out {
            if let Some((t, _)) = o.raw {
                outs.push(t);
            }
            for t in &o.targets {
                if let Some((x, _)) = t.out {
                    outs.push(x);
                }
                for (_, x) in &t.rots {
                    outs.push(x);
                }
            }
        }
        let is_pm = matches!(route, MixPmRoute::Pm(_));
        let plant_now = {
            let b = self.scratch.inkling2_mix_pm.as_mut().unwrap();
            let hit = is_pm && b.lab.plant == Some(b.lab.pm_seen);
            if is_pm {
                b.lab.pm_seen += 1;
            }
            hit
        };
        if plant_now {
            if let Some(t) = outs.first() {
                // Flip the exponent bits of the first output word after the launch completed.
                self.hip.device_synchronize()?;
                let mut bytes = self.download_raw_bytes(t)?;
                bytes[3] ^= 0x40;
                self.hip.memcpy_htod(&t.buf, &bytes)?;
            }
        }
        let digest = if digest_outputs {
            use sha2::{Digest, Sha256};
            self.hip.device_synchronize()?;
            let mut h = Sha256::new();
            for t in &outs {
                h.update(self.download_raw_bytes(t)?);
            }
            Some(format!("{:x}", h.finalize()))
        } else {
            None
        };
        let row = MixPmLedgerRow {
            mode: mode.name(),
            code,
            rows: a.rows,
            n: a.n,
            disposition,
            digest,
        };
        if let Some(b) = self.scratch.inkling2_mix_pm.as_mut() {
            b.lab.rows.push(row);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peacemaker_isa::kernels::inkling2_mix as isa;
    use railgun_corpus::{sha256_hex, PinnedReceipt};

    fn isa_mode(m: Mode) -> isa::Mode {
        match m {
            Mode::F32 => isa::Mode::F32,
            Mode::Q8 => isa::Mode::Q8,
        }
    }

    #[test]
    fn mirrored_layout_matches_the_emitter_for_every_certified_shape_and_a_wide_grid() {
        assert_eq!(pm::KERNARG_LIMIT as u32, isa::KERNARG_LIMIT);
        assert_eq!(pm::N_EMBD, isa::N_EMBD);
        assert_eq!(
            (pm::MAX_QROWS, pm::MAX_TARGETS, pm::MAX_ROTS),
            (isa::MAX_QROWS, isa::MAX_TARGETS, isa::MAX_ROTS)
        );
        assert_eq!(
            [
                pm::KA_NSTATES,
                pm::KA_BLOCKS_Z,
                pm::KA_QUERY,
                pm::KA_SIGNS1,
                pm::KA_SIGNS2,
                pm::KA_ROWS
            ],
            [
                isa::KA_NSTATES,
                isa::KA_BLOCKS_Z,
                isa::KA_QUERY,
                isa::KA_SIGNS1,
                isa::KA_SIGNS2,
                isa::KA_ROWS
            ]
        );
        assert_eq!(pm::NO_OFF, isa::NO_OFF);
        let mut codes: Vec<String> = OBJECTS.iter().map(|o| o.code.to_owned()).collect();
        // A wide grid of shapes the emitter accepts (1-2 rows, <= 3 targets, <= 5 rotations).
        for raw in ["", "R"] {
            for t in [
                "go0",
                "gx5",
                "no3",
                "nx1",
                "go1go2",
                "nxngo1",
                "go5go5go5",
                "no0nx0no0",
            ] {
                codes.push(format!("{raw}{t}"));
                codes.push(format!("{raw}{t}_{raw}{t}"));
                codes.push(format!("e_{raw}{t}"));
            }
        }
        for code in codes {
            let want = isa::Shape::parse(&code);
            let got = pm::Shape::parse(&code);
            assert_eq!(want.is_ok(), got.is_ok(), "{code}: accept/refuse differs");
            let (Ok(w), Ok(g)) = (want, got) else {
                continue;
            };
            assert_eq!(w.code(), g.code(), "{code}");
            let (wl, gl) = (w.layout(), g.layout());
            assert_eq!(wl.segment, gl.segment, "{code}");
            assert_eq!(wl.rows.len(), gl.rows.len());
            for (a, b) in wl.rows.iter().zip(&gl.rows) {
                assert_eq!((a.raw, a.raw_ld), (b.raw, b.raw_ld), "{code}");
                assert_eq!(a.targets.len(), b.targets.len());
                for (x, y) in a.targets.iter().zip(&b.targets) {
                    assert_eq!(
                        (x.gamma, x.out, x.out_ld, x.eps, &x.awq, &x.rot),
                        (y.gamma, y.out, y.out_ld, y.eps, &y.awq, &y.rot),
                        "{code}"
                    );
                }
            }
            assert_eq!(w.any_rot(), g.any_rot(), "{code}");
        }
    }

    #[test]
    fn every_object_is_pinned_certified_and_matches_the_emitter() {
        for o in &OBJECTS {
            let shape = pm::Shape::parse(o.code).unwrap();
            let ishape = isa::Shape::parse(o.code).unwrap();
            assert_eq!(shape.code(), o.code);
            assert_eq!(
                isa::symbol(peacemaker_isa::Arch::Gfx1151, &ishape, isa_mode(o.mode)),
                o.symbol
            );
            assert_eq!(
                isa::module(peacemaker_isa::Arch::Gfx1151, &ishape, isa_mode(o.mode)),
                o.module
            );
            assert_eq!(pm::symbol(&shape, o.mode), o.symbol);
            assert_eq!(pm::module(&shape, o.mode), o.module);
            assert_eq!(sha256_hex(o.image), o.sha256, "{}", o.symbol);
            let p = PinnedReceipt::admit(o.module, ARCH, o.image, o.sha256, o.receipt)
                .unwrap_or_else(|e| panic!("{}: {e}", o.symbol));
            let f = railgun::kernel::NodeFacts::from_pinned(&p, o.symbol)
                .unwrap_or_else(|e| panic!("{}: {e}", o.symbol));
            assert_eq!(
                f.facts.segment_bytes,
                shape.layout().segment,
                "{}",
                o.symbol
            );
            assert_eq!(
                f.facts.segment_bytes,
                ishape.layout().segment,
                "{}",
                o.symbol
            );
            assert!(f
                .kref
                .obligations
                .iter()
                .all(|x| x == "AddressArithmetic" || x == "InBoundsNoAlias"));
        }
    }

    #[test]
    fn a_stale_pin_object_or_receipt_is_refused() {
        let o = &OBJECTS[1];
        let flip = |s: &str| {
            let mut b = s.as_bytes().to_vec();
            b[0] = if b[0] == b'0' { b'1' } else { b'0' };
            String::from_utf8(b).unwrap()
        };
        assert!(PinnedReceipt::admit(o.module, ARCH, o.image, &flip(o.sha256), o.receipt).is_err());
        let mut bad = o.image.to_vec();
        let mid = bad.len() / 2;
        bad[mid] ^= 1;
        assert!(PinnedReceipt::admit(o.module, ARCH, &bad, o.sha256, o.receipt).is_err());
        // The receipt of a different object does not admit this one.
        assert!(
            PinnedReceipt::admit(o.module, ARCH, o.image, o.sha256, OBJECTS[2].receipt).is_err()
        );
        // Wrong architecture.
        assert!(PinnedReceipt::admit(o.module, "gfx1100", o.image, o.sha256, o.receipt).is_err());
    }

    #[test]
    fn the_load_default_binds_on_exact_gfx1151_only_and_zero_is_the_kill() {
        assert!(load_binds("gfx1151", None));
        assert!(load_binds("gfx1151", Some(true)));
        assert!(!load_binds("gfx1151", Some(false)));
        for arch in ["gfx1100", "gfx1201", "gfx1150", "gfx1151x", "gfx900", ""] {
            assert!(!load_binds(arch, None), "{arch}: nothing binds by default");
            assert!(!load_binds(arch, Some(false)), "{arch}: =0");
            assert!(
                load_binds(arch, Some(true)),
                "{arch}: =1 still attempts, and bind refuses"
            );
        }
    }

    #[test]
    fn family_is_the_eight_shapes_and_three_q8_with_rotations() {
        let f32s: Vec<_> = OBJECTS
            .iter()
            .filter(|o| o.mode == Mode::F32)
            .map(|o| o.code)
            .collect();
        assert_eq!(f32s, isa::FAMILY_SHAPES);
        for o in OBJECTS.iter().filter(|o| o.mode == Mode::Q8) {
            assert!(pm::Shape::parse(o.code).unwrap().any_rot(), "{}", o.code);
        }
        // Every Q8 shape with rotations in the family has its object.
        let q8: Vec<_> = OBJECTS
            .iter()
            .filter(|o| o.mode == Mode::Q8)
            .map(|o| o.code)
            .collect();
        for c in isa::FAMILY_SHAPES {
            let rot = pm::Shape::parse(c).unwrap().any_rot();
            assert_eq!(rot, q8.contains(&c), "{c}");
        }
    }

    #[test]
    fn shape_keys_are_injective_over_every_valid_shape() {
        // Every shape of 1..=2 rows with up to 2 targets and 0..=5 rotations (+ raw): all keys distinct.
        let mut seen = std::collections::HashMap::new();
        let mut rows_all = vec![];
        for raw in [false, true] {
            rows_all.push(pm::RowShape {
                raw,
                targets: vec![],
            });
            let mut tg = vec![];
            for g in [false, true] {
                for out in [false, true] {
                    for r in 0..=5u8 {
                        tg.push(pm::TgtShape {
                            gamma: g,
                            out,
                            n_rot: r,
                        });
                    }
                }
            }
            for a in &tg {
                rows_all.push(pm::RowShape {
                    raw,
                    targets: vec![*a],
                });
                for b in &tg {
                    rows_all.push(pm::RowShape {
                        raw,
                        targets: vec![*a, *b],
                    });
                }
            }
        }
        let mut n = 0u32;
        for r0 in &rows_all {
            for extra in [None, Some(&rows_all[1]), Some(&rows_all[5])] {
                let mut rows = vec![r0.clone()];
                rows.extend(extra.cloned());
                let s = pm::Shape { rows };
                if let Some(prev) = seen.insert(shape_key(&s), s.clone()) {
                    assert_eq!(prev, s, "key collision");
                }
                n += 1;
            }
        }
        assert!(n > 2000 && seen.len() > 1000);
        // The table keys are distinct per mode.
        let mut keys = std::collections::HashSet::new();
        for o in &OBJECTS {
            assert!(keys.insert((
                mode_ix(o.mode),
                shape_key(&pm::Shape::parse(o.code).unwrap())
            )));
        }
    }
}
