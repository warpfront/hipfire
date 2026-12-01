// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Call-scoped substitution set of the M4b owned Inkling-2 decode program (exact gfx1100, lab).
//!
//! The owned program is collected from the real frozen decode body through the plan sink, with six
//! launch seams answering with their owned variant instead of the incumbent kernel:
//!
//! | seam | owned variant |
//! |---|---|
//! | `inkling2_fz_mix_norm_rot[_q8]` | the M1 mix PeaceMaker twin family (11 pinned objects) |
//! | `inkling2_gemm_hilo_f32` / `inkling2_control_up_blend_hilo` | the hi/lo PM twins through the fail-closed host classification ([`hilo_engine`]), the sink through `inkling2_gemm_hilo_f32_r1_own_gfx11` |
//! | `inkling2_attn_decode_fa2_pos[_q8]` | the owned FA2 partial |
//! | `inkling2_fz_attn_post_decode` | the owned attention epilogue |
//! | `inkling2_fz_route_row` | the owned top-k + producer pair |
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

use crate::dispatch::{Gpu, GpuTensor, ReplayLaunchBindings};
use crate::inkling2_attention::{
    INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11, INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
    INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC, INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
    INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC, INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
};
use crate::inkling2_fuse_post::{
    INKLING2_FUSE_POST_OWN_HIP_SRC, INKLING2_FUSE_POST_OWN_MODULE, INKLING2_FZ_ATTN_POST_DECODE_OWN,
};
use crate::inkling2_fuse_row::{
    INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC, INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE,
    INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC, INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
    INKLING2_FZ_ROUTE_PROD_OWN, INKLING2_FZ_ROUTE_ROW_FUSED_OWN, INKLING2_FZ_ROUTE_TOPK_OWN,
};
use crate::inkling2_hilo::{
    Inkling2HiloBlend, Inkling2HiloGemm, INKLING2_HILO_MAX_PROBLEMS,
    INKLING2_HILO_SINK_GFX11_HIP_SRC, INKLING2_HILO_SINK_GFX11_MODULE,
    INKLING2_HILO_SINK_GFX11_SYMBOL, INKLING2_HILO_SINK_K, INKLING2_HILO_SINK_M,
};
use crate::inkling2_mix_pm::Entry as MixEntry;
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
}

/// A set of [`Subst`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnedSubstSet(u8);

impl OwnedSubstSet {
    pub const NONE: Self = Self(0);
    /// Every seam of the M4b owned program.
    pub const M4B: Self = Self(0b11_1111);

    fn bit(s: Subst) -> u8 {
        1 << (s as u8)
    }

    pub fn with(self, s: Subst) -> Self {
        Self(self.0 | Self::bit(s))
    }

    pub fn contains(self, s: Subst) -> bool {
        self.0 & Self::bit(s) != 0
    }
}

/// The registered PM objects of the scope: the mix family entries and the facts of every pinned object.
pub struct OwnedTables {
    mix: Arc<[MixEntry]>,
    /// `(artifact sha256, symbol, facts)` of every pinned PM object, in registration order.
    pinned: Vec<(String, String, Arc<NodeFacts>)>,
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
    obj::HILO_BLEND_GFX1100.symbol,
];

/// Whether `symbol` (or, when known, the loaded object digest) is an M4b owned object: one of the owned
/// hipcc symbols, a pinned PM twin symbol, or a pinned PM twin digest.
pub fn is_m4b_owned_object(symbol: &str, digest_hex: Option<&str>) -> bool {
    OWNED_SYMBOLS.contains(&symbol)
        || obj::MIX_GFX1100.iter().any(|m| m.object.symbol == symbol)
        || digest_hex.is_some_and(|d| {
            d == obj::HILO_DOWN_GFX1100.sha256
                || d == obj::HILO_BLEND_GFX1100.sha256
                || obj::MIX_GFX1100.iter().any(|m| m.object.sha256 == d)
        })
}

impl Gpu {
    /// Register the PM twin objects (mix family, hi/lo down and blend) of the exact gfx1100 and load the
    /// owned hipcc modules, outside any plan. Each pinned object is admitted against its receipt and pin and
    /// its loaded owner is proven. Nothing is bound on the `Gpu` or the load: the result is the table a scope
    /// carries.
    pub fn owned_subst_register(&mut self) -> Result<Arc<OwnedTables>, String> {
        if !self.arch_caps.is_gfx1100() {
            return Err(format!(
                "owned substitution: exact gfx1100 only, this device is {}",
                self.arch
            ));
        }
        if self.plan_mode_active() {
            return Err("owned substitution: cannot register inside plan mode".into());
        }
        let (mix, mut pinned) = self.inkling2_mix_pm_register_gfx1100()?;
        for o in [&obj::HILO_DOWN_GFX1100, &obj::HILO_BLEND_GFX1100] {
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
        Ok(Arc::new(OwnedTables { mix, pinned }))
    }

    /// Enter the substitution scope. Errors: not exact gfx1100, a scope already active (nested), a Redline
    /// recorder window or a HIP-graph capture open. The scope ends when the guard drops.
    pub fn owned_subst_enter(
        &self,
        set: OwnedSubstSet,
        tables: Arc<OwnedTables>,
    ) -> Result<OwnedSubstGuard, String> {
        if !self.arch_caps.is_gfx1100() {
            return Err(format!(
                "owned substitution: exact gfx1100 only, this device is {}",
                self.arch
            ));
        }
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiloEngine {
    Pm,
    Hipcc,
    HipccSinkOwned,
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

/// Engine of a one-row `down` projection `[m, k]` of `p` problems.
pub fn hilo_down_engine(m: usize, k: usize, p: usize) -> HiloEngine {
    if (m, k, p) == (INKLING2_HILO_SINK_M, INKLING2_HILO_SINK_K, 1) {
        return HiloEngine::HipccSinkOwned;
    }
    let decode_shape = matches!((m, k), (64, 4608) | (32, 2304));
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
    ) -> Option<HipResult<()>> {
        if n != 1 || !(active(Subst::Hilo) || active(Subst::Sink)) {
            return None;
        }
        match hilo_down_engine(m, k, problems.len()) {
            HiloEngine::HipccSinkOwned if active(Subst::Sink) => {
                Some(self.inkling2_gemm_hilo_f32_r1_owned(&problems[0], m, k, n))
            }
            HiloEngine::Pm if active(Subst::Hilo) => Some(self.owned_hilo_down(problems, m, k)),
            _ => None,
        }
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
        match hilo_blend_engine(m, k, problems.len()) {
            HiloEngine::Pm => Some(self.owned_hilo_blend_pm(problems, m, k)),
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
        if !self.arch_caps.is_gfx1100() {
            return Err(HipError::new(
                0,
                &format!("{what}: exact gfx1100 only, not {}", self.arch),
            ));
        }
        self.inkling2_hilo_check(what, problems, m, k, 1, ext)
    }

    fn owned_hilo_down(
        &mut self,
        problems: &[Inkling2HiloGemm<'_>],
        m: usize,
        k: usize,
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
            obj::HILO_DOWN_GFX1100.symbol,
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
            let down = hilo_down_engine(o.m, o.k, o.p);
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
                    if hilo_down_engine(m, k, p) == HiloEngine::Pm {
                        let down_ok = isa::down_grid(m, k, p).is_ok();
                        assert!(
                            down_ok && isa::ORACLE_DOWN_SHAPES.contains(&(m, k)),
                            "{m} {k} {p}"
                        );
                    }
                    if hilo_blend_engine(m, k, p) == HiloEngine::Pm {
                        assert!(isa::blend_grid(m, k, p).is_ok(), "{m} {k} {p}");
                    }
                }
            }
        }
        // The M=24 sink is never a PM launch.
        assert_eq!(hilo_down_engine(24, 2304, 1), HiloEngine::HipccSinkOwned);
        assert_eq!(hilo_down_engine(24, 2304, 2), HiloEngine::Hipcc);
        assert_eq!(hilo_down_engine(16, 2304, 1), HiloEngine::Hipcc);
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
        ] {
            assert!(OwnedSubstSet::M4B.contains(sub));
        }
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
