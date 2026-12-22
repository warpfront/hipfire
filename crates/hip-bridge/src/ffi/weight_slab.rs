// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Weight slabs: small device-resident weight tensors packed into shared,
//! 2 MiB-multiple `hipMalloc` slabs.
//!
//! ROCr rounds every `hipMalloc` above 1 MiB up to a multiple of 2 MiB (and
//! anything at or below it to 4 KiB). A model whose weights are thousands of
//! separate 1-8 MiB tensors loses gigabytes to that rounding (Raon on the
//! 7900 XTX: 4,758 MiB of 21,624 MiB in fdinfo). A slab carries many tensors
//! back to back, each sub-allocated at its exact size on a 4 KiB boundary (the
//! alignment a plain `hipMalloc` of that tensor already gets), so the rounding
//! is paid once per slab instead of once per tensor.
//!
//! Lifecycle. A load *scope* ([`HipRuntime::slab_scope_begin`] /
//! [`HipRuntime::slab_scope_end`]) makes eligible uploads sub-allocate from the
//! open slabs; closing the outermost scope *seals* every open slab, so a slab
//! never mixes tensors of two model loads and its unused tail is not handed to
//! later, unrelated allocations. Each view is a [`DeviceBuffer`] tagged
//! `SlabView`: it looks like an owning `hipMalloc` buffer to ownership
//! predicates (`is_hip_allocation`), and `HipRuntime::free` of a view only
//! releases it. A sealed slab with no live view is retired; the real `hipFree`
//! happens in [`HipRuntime::slab_flush`] (the pool drain at unload) or at once
//! for a direct `free`.
//!
//! Zero fill. A slab is zeroed when it is created, so the bytes between two
//! tensors read as zeros exactly like the unwritten tail of a fresh
//! allocation, and a kernel's masked over-read of a tensor's tail is
//! deterministic.
//!
//! Reservation. A fixed slab capacity cannot keep the unused remainder small
//! for every upload order: replaying the qwen3.8-27B load order (best fit over
//! [`MAX_OPEN_SLABS`] slabs, 16-45 MiB projections) wasted from tens of MiB to
//! over 2 GiB depending on the capacity, because the remainder of a slab that
//! cannot take the next projection is lost. A loader that knows what a unit
//! (one layer) uploads calls [`HipRuntime::slab_reserve`] first: it opens a
//! slab of exactly that many bytes (2 MiB-rounded once), and while a
//! reservation is in force an upload that fits no open slab is allocated
//! directly instead of opening a mode-capacity slab.
//!
//! Packed allocations. [`HipRuntime::alloc_packed`] hands out several buffers
//! carved from ONE fresh `hipMalloc` (per-layer GDN state, a DeltaNet
//! snapshot), so the 2 MiB rounding is paid once. The slab is born sealed and
//! its views are ordinary `SlabView` buffers: handles may be exchanged between
//! owners, and the allocation is freed when the last view is freed.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use crate::{DeviceBuffer, DeviceBufferOwnership, HipError, HipResult, HipRuntime};

/// Alignment of every sub-allocation: the page granule a plain `hipMalloc` of
/// any size already returns.
pub const SLAB_ALIGN: usize = 4096;
/// ROCr's allocation granule for sizes above [`SMALL_ALLOC_LIMIT`].
pub const ALLOC_GRANULE: usize = 2 << 20;
/// Largest size ROCr does not round to [`ALLOC_GRANULE`].
pub const SMALL_ALLOC_LIMIT: usize = 1 << 20;
/// Granule of an allocation at or below [`SMALL_ALLOC_LIMIT`].
pub const SMALL_ALLOC_GRANULE: usize = 4096;
/// Open slabs a placement may first-fit into; the oldest is sealed beyond this.
const MAX_OPEN_SLABS: usize = 4;

/// Bytes a `hipMalloc(size)` occupies in device memory (the `drm-memory-vram`
/// fdinfo charge): 4 KiB-rounded up to 1 MiB, 2 MiB-rounded above it.
pub fn device_alloc_charge(size: usize) -> usize {
    let granule = if size > SMALL_ALLOC_LIMIT {
        ALLOC_GRANULE
    } else {
        SMALL_ALLOC_GRANULE
    };
    size.div_ceil(granule).saturating_mul(granule)
}

/// `HIPFIRE_WEIGHT_SLAB`: which weight tensors are packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabMode {
    /// Every weight is its own allocation.
    Off,
    /// Tensors of at most 2 MiB are packed.
    Up2M,
    /// Tensors of at most 16 MiB are packed.
    Up16M,
    /// Tensors of at most 64 MiB are packed.
    Up64M,
}

/// Mode when `HIPFIRE_WEIGHT_SLAB` is unset.
pub const DEFAULT_SLAB_MODE: SlabMode = SlabMode::Up2M;

impl SlabMode {
    /// Parse `off|2m|16m|64m` (case-insensitive; `0`/`none` mean off).
    pub fn parse(text: &str) -> Result<SlabMode, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" | "false" => Ok(SlabMode::Off),
            "2m" | "2mib" => Ok(SlabMode::Up2M),
            "16m" | "16mib" => Ok(SlabMode::Up16M),
            "64m" | "64mib" => Ok(SlabMode::Up64M),
            other => Err(format!(
                "HIPFIRE_WEIGHT_SLAB={other:?} is not one of off|2m|16m|64m"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SlabMode::Off => "off",
            SlabMode::Up2M => "2m",
            SlabMode::Up16M => "16m",
            SlabMode::Up64M => "64m",
        }
    }

    /// Largest tensor the mode packs (0 = none).
    pub fn max_tensor_bytes(self) -> usize {
        match self {
            SlabMode::Off => 0,
            SlabMode::Up2M => 2 << 20,
            SlabMode::Up16M => 16 << 20,
            SlabMode::Up64M => 64 << 20,
        }
    }

    /// Capacity of a fresh slab that no reservation sized (a multiple of
    /// [`ALLOC_GRANULE`], at least the largest tensor the mode packs). `64m`
    /// uses four times its largest tensor: an unreserved load (MoE layers, the
    /// non-qwen35 loaders) loses at most one open ring's remainder, and a
    /// 45 MiB projection never strands a quarter of a slab. The qwen35 dense
    /// loader reserves each layer's exact bytes instead of relying on this
    /// figure (see the module docs).
    pub fn slab_bytes(self) -> usize {
        match self {
            SlabMode::Off => 0,
            SlabMode::Up2M => 32 << 20,
            SlabMode::Up16M => 64 << 20,
            SlabMode::Up64M => 256 << 20,
        }
    }

    /// Mode from `HIPFIRE_WEIGHT_SLAB` (environment, or `[developer]
    /// weight_slab` in the config snapshot). An unparsable value is reported
    /// on stderr and treated as the default.
    pub fn from_env() -> SlabMode {
        SlabMode::from_env_explicit().unwrap_or(DEFAULT_SLAB_MODE)
    }

    /// [`Self::from_env`] when `HIPFIRE_WEIGHT_SLAB` is set (an unparsable
    /// value is reported and means [`DEFAULT_SLAB_MODE`]); `None` when unset or
    /// empty, so a load's own default ([`HipRuntime::slab_scope_begin_with`])
    /// applies.
    pub fn from_env_explicit() -> Option<SlabMode> {
        match hipfire_config::developer_var("HIPFIRE_WEIGHT_SLAB") {
            Ok(value) if !value.trim().is_empty() => {
                Some(SlabMode::parse(&value).unwrap_or_else(|e| {
                    eprintln!("[weight-slab] {e}; using {}", DEFAULT_SLAB_MODE.name());
                    DEFAULT_SLAB_MODE
                }))
            }
            _ => None,
        }
    }
}

/// Counters of the slabs a runtime holds (and has ever created).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabStats {
    /// Slabs currently allocated (live or retired, not yet flushed).
    pub slabs: usize,
    /// Capacity bytes of those slabs.
    pub slab_bytes: usize,
    /// Views currently live.
    pub live_views: usize,
    /// Slabs with no live view still held for [`HipRuntime::slab_flush`].
    pub retired_slabs: usize,
    /// Views ever created.
    pub views_created: usize,
    /// Payload bytes of every view ever created.
    pub payload_bytes: usize,
    /// Slabs ever created.
    pub slabs_created: usize,
    /// Capacity bytes of every slab ever created.
    pub slab_bytes_created: usize,
}

/// What one outermost scope packed (`SlabStats` deltas).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabScopeSummary {
    pub mode: Option<SlabMode>,
    pub tensors: usize,
    pub payload_bytes: usize,
    pub slabs: usize,
    pub slab_bytes: usize,
}

#[derive(Debug)]
struct SlabRec {
    size: usize,
    cursor: usize,
    /// Highest byte ever handed out; bytes above it are still zero from the
    /// slab's creation, bytes below it may be stale after a free.
    hwm: usize,
    live: usize,
    sealed: bool,
    retired: bool,
    /// Freed ranges below `cursor` of an open slab: offset -> aligned length,
    /// coalesced. A load-time temporary (staged, converted, freed) leaves one;
    /// a later view reuses it instead of the slab growing.
    holes: BTreeMap<usize, usize>,
}

impl SlabRec {
    /// Record `[off, off + len)` as free: coalesce with its neighbours, and
    /// give a range that ends at the bump cursor back to it.
    fn free_range(&mut self, mut off: usize, mut len: usize) {
        if let Some((&poff, &plen)) = self.holes.range(..off).next_back() {
            if poff + plen == off {
                self.holes.remove(&poff);
                off = poff;
                len += plen;
            }
        }
        if let Some(&nlen) = self.holes.get(&(off + len)) {
            self.holes.remove(&(off + len));
            len += nlen;
        }
        if off + len >= align_up(self.cursor) {
            self.cursor = off;
        } else {
            self.holes.insert(off, len);
        }
    }
}

/// Placement and lifetime bookkeeping, independent of the device.
#[derive(Debug, Default)]
pub(crate) struct SlabBook {
    slabs: BTreeMap<usize, SlabRec>,
    open: Vec<usize>,
    stats: SlabStats,
}

/// What releasing a view did to its slab.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Released {
    /// The slab still has live views (or is still open).
    Held,
    /// The slab is sealed with no live view; the caller owns its `hipFree`.
    Dead { base: usize },
}

fn align_up(value: usize) -> usize {
    (value + SLAB_ALIGN - 1) & !(SLAB_ALIGN - 1)
}

/// Where [`packed_layout`] puts each buffer of one packed allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedLayout {
    /// Byte offset of each requested buffer (a zero-size request shares its
    /// neighbour's offset and occupies nothing).
    pub offsets: Vec<usize>,
    /// Bytes of the allocation before ROCr's own 2 MiB rounding.
    pub total: usize,
}

/// Back-to-back layout of `sizes`, each buffer starting on a [`SLAB_ALIGN`]
/// boundary (the page granule a plain `hipMalloc` already returns, which
/// satisfies every vector load the state kernels issue). Host-only.
pub fn packed_layout(sizes: &[usize]) -> PackedLayout {
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut cursor = 0usize;
    for &size in sizes {
        offsets.push(cursor);
        cursor += align_up(size);
    }
    PackedLayout {
        offsets,
        total: cursor,
    }
}

impl SlabBook {
    /// Best fit of `size` into the open slabs: a freed hole first (smallest
    /// that holds it), else the slab left with the least free space (oldest on
    /// a tie). Returns the view address and whether it reuses a hole (its
    /// bytes are then stale, not zero).
    pub(crate) fn place(&mut self, size: usize) -> Option<(usize, bool)> {
        let need = align_up(size);
        // (len, base, off) of the tightest hole.
        let mut hole: Option<(usize, usize, usize)> = None;
        // (leftover, base, start) of the tightest bump position.
        let mut bump: Option<(usize, usize, usize)> = None;
        for &base in &self.open {
            let slab = self.slabs.get(&base)?;
            for (&off, &len) in &slab.holes {
                if len >= need && hole.is_none_or(|(l, _, _)| len < l) {
                    hole = Some((len, base, off));
                }
            }
            let start = align_up(slab.cursor);
            if let Some(end) = start.checked_add(size).filter(|&end| end <= slab.size) {
                let leftover = slab.size - end;
                if bump.is_none_or(|(l, _, _)| leftover < l) {
                    bump = Some((leftover, base, start));
                }
            }
        }
        if let Some((len, base, off)) = hole {
            let slab = self.slabs.get_mut(&base)?;
            slab.holes.remove(&off);
            if len > need {
                slab.holes.insert(off + need, len - need);
            }
            slab.live += 1;
            self.stats.views_created += 1;
            self.stats.payload_bytes += size;
            return Some((base + off, true));
        }
        let (_, base, start) = bump?;
        let slab = self.slabs.get_mut(&base)?;
        let stale = start < slab.hwm;
        slab.cursor = start + size;
        slab.hwm = slab.hwm.max(slab.cursor);
        slab.live += 1;
        self.stats.views_created += 1;
        self.stats.payload_bytes += size;
        Some((base + start, stale))
    }

    /// Register a freshly allocated, zeroed slab and open it. Returns the
    /// bases of older open slabs the bounded ring sealed that hold no view
    /// (to be freed).
    pub(crate) fn open_slab(&mut self, base: usize, size: usize) -> Vec<usize> {
        self.slabs.insert(
            base,
            SlabRec {
                size,
                cursor: 0,
                hwm: 0,
                live: 0,
                sealed: false,
                retired: false,
                holes: BTreeMap::new(),
            },
        );
        self.open.push(base);
        self.stats.slabs_created += 1;
        self.stats.slab_bytes_created += size;
        let mut dead = Vec::new();
        while self.open.len() > MAX_OPEN_SLABS {
            let oldest = self.open.remove(0);
            dead.extend(self.seal_one(oldest));
        }
        dead
    }

    /// Register a freshly allocated slab that holds `views` live views from
    /// the start and is sealed: it never takes another placement, never
    /// reuses a freed range, and is dead when the last view is released. Not
    /// part of the scope counters (it is not a weight upload).
    pub(crate) fn adopt_sealed(&mut self, base: usize, size: usize, views: usize) {
        self.slabs.insert(
            base,
            SlabRec {
                size,
                cursor: size,
                hwm: size,
                live: views,
                sealed: true,
                retired: views == 0,
                holes: BTreeMap::new(),
            },
        );
    }

    fn seal_one(&mut self, base: usize) -> Option<usize> {
        let slab = self.slabs.get_mut(&base)?;
        slab.sealed = true;
        if slab.live == 0 && !slab.retired {
            slab.retired = true;
            return Some(base);
        }
        None
    }

    /// Seal every open slab; the bases that are already dead (to be freed).
    pub(crate) fn seal_all(&mut self) -> Vec<usize> {
        let open = std::mem::take(&mut self.open);
        open.into_iter()
            .filter_map(|base| self.seal_one(base))
            .collect()
    }

    /// Base of the slab containing `ptr`.
    fn locate(&self, ptr: usize) -> Option<usize> {
        let (&base, slab) = self.slabs.range(..=ptr).next_back()?;
        (ptr < base + slab.size).then_some(base)
    }

    /// Drop one live view at `ptr`.
    pub(crate) fn release(&mut self, ptr: usize, size: usize) -> Result<Released, String> {
        let base = self
            .locate(ptr)
            .ok_or_else(|| format!("slab view 0x{ptr:x} belongs to no live slab"))?;
        let slab = self.slabs.get_mut(&base).expect("located slab");
        if slab.live == 0 {
            return Err(format!(
                "slab view 0x{ptr:x} released more often than created (slab 0x{base:x})"
            ));
        }
        slab.live -= 1;
        if !slab.sealed {
            slab.free_range(ptr - base, align_up(size));
        }
        if slab.live == 0 && slab.sealed && !slab.retired {
            slab.retired = true;
            return Ok(Released::Dead { base });
        }
        Ok(Released::Held)
    }

    /// The `(base, bytes)` of the live, sealed, non-retired slab that holds
    /// the view `[start, start + len)` entirely in placed bytes. Refuses an
    /// empty range, an unlocated address, an open slab (holes still reusable),
    /// a retired slab, a range past the placement cursor, and a range that
    /// overlaps a recorded free hole.
    pub(crate) fn sealed_parent(&self, start: usize, len: usize) -> Result<(usize, usize), String> {
        let end = start
            .checked_add(len)
            .filter(|_| len > 0)
            .ok_or_else(|| format!("slab view 0x{start:x}+{len} is empty or overflows"))?;
        let base = self
            .locate(start)
            .ok_or_else(|| format!("slab view 0x{start:x} belongs to no live slab"))?;
        let slab = &self.slabs[&base];
        if !slab.sealed {
            return Err(format!("slab 0x{base:x} is still open"));
        }
        if slab.retired || slab.live == 0 {
            return Err(format!("slab 0x{base:x} is retired"));
        }
        let (off, off_end) = (start - base, end - base);
        if off_end > slab.size || off_end > slab.cursor {
            return Err(format!(
                "slab view 0x{start:x}+{len} lies beyond slab 0x{base:x}'s placed bytes"
            ));
        }
        if slab
            .holes
            .iter()
            .any(|(&h, &hl)| off < h + hl && h < off_end)
        {
            return Err(format!(
                "slab view 0x{start:x}+{len} overlaps a freed hole of slab 0x{base:x}"
            ));
        }
        Ok((base, slab.size))
    }

    /// Forget a retired slab (its `hipFree` was issued).
    pub(crate) fn remove(&mut self, base: usize) {
        self.slabs.remove(&base);
    }

    /// Bases of retired slabs not yet removed.
    pub(crate) fn retired_bases(&self) -> Vec<usize> {
        self.slabs
            .iter()
            .filter(|(_, s)| s.retired)
            .map(|(&b, _)| b)
            .collect()
    }

    pub(crate) fn snapshot(&self) -> SlabStats {
        let mut stats = self.stats;
        stats.slabs = self.slabs.len();
        stats.slab_bytes = self.slabs.values().map(|s| s.size).sum();
        stats.live_views = self.slabs.values().map(|s| s.live).sum();
        stats.retired_slabs = self.slabs.values().filter(|s| s.retired).count();
        stats
    }
}

/// Per-runtime slab state.
pub(crate) struct WeightSlabs {
    inner: Mutex<SlabInner>,
}

struct SlabInner {
    /// Explicit override ([`HipRuntime::set_slab_mode`], or `Off` for the
    /// recording modes); `None` resolves per outermost scope.
    mode: Option<SlabMode>,
    /// Mode of the open outermost scope, resolved when it opened (the daemon
    /// installs its config snapshot after the runtime is created).
    scope_mode: Option<SlabMode>,
    depth: u32,
    /// A [`HipRuntime::slab_reserve`] is in force: an upload that fits no open
    /// slab is allocated directly. Cleared when the outermost scope closes.
    reserved: bool,
    /// Counters when the outermost scope opened.
    scope_start: SlabStats,
    book: SlabBook,
    owners: HashMap<usize, DeviceBuffer>,
}

impl Default for WeightSlabs {
    fn default() -> Self {
        WeightSlabs {
            inner: Mutex::new(SlabInner {
                mode: None,
                scope_mode: None,
                depth: 0,
                reserved: false,
                scope_start: SlabStats::default(),
                book: SlabBook::default(),
                owners: HashMap::new(),
            }),
        }
    }
}

impl WeightSlabs {
    fn lock(&self) -> std::sync::MutexGuard<'_, SlabInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl SlabInner {
    /// The mode a scope opened now resolves to: the override, else
    /// `HIPFIRE_WEIGHT_SLAB`, else the load's `default`, else
    /// [`DEFAULT_SLAB_MODE`].
    fn resolve(&self, default: Option<SlabMode>) -> SlabMode {
        self.mode
            .or_else(SlabMode::from_env_explicit)
            .or(default)
            .unwrap_or(DEFAULT_SLAB_MODE)
    }
}

/// A weight scope packs unless allocations are paired one to one: the
/// check/digest environment latch or an active plan tape. Pairing wins over
/// the programmatic latch.
fn scope_must_stay_unpacked(pairing_latch: bool, plan_active: bool) -> bool {
    pairing_latch || plan_active
}

fn view(ptr: usize, size: usize) -> DeviceBuffer {
    DeviceBuffer {
        ptr: ptr as *mut std::ffi::c_void,
        size,
        ownership: DeviceBufferOwnership::SlabView,
        token: None,
    }
}

impl HipRuntime {
    /// Packing mode of this runtime: the open scope's, else what a scope
    /// without a load default would resolve to.
    pub fn slab_mode(&self) -> SlabMode {
        let inner = self.slabs.lock();
        inner.scope_mode.unwrap_or_else(|| inner.resolve(None))
    }

    /// Override the packing mode (otherwise resolved from `HIPFIRE_WEIGHT_SLAB`
    /// and the load's default at every outermost scope). Only affects scopes
    /// opened afterwards.
    pub fn set_slab_mode(&self, mode: SlabMode) {
        self.slabs.lock().mode = Some(mode);
    }

    /// Whether uploads inside this scope are currently packed.
    pub fn slab_scope_active(&self) -> bool {
        let inner = self.slabs.lock();
        inner.depth > 0 && inner.scope_mode.unwrap_or(SlabMode::Off) != SlabMode::Off
    }

    /// Open (or nest) a weight-load scope. Packing needs the mode on, no
    /// railgun registry recording and no plan tape, otherwise the scope is
    /// inert. Same as [`Self::slab_scope_begin_with`] without a load default.
    pub fn slab_scope_begin(&self) {
        self.slab_scope_begin_with(None)
    }

    /// [`Self::slab_scope_begin`] with the load's own default mode: an
    /// outermost scope packs per the override, else `HIPFIRE_WEIGHT_SLAB`, else
    /// `default`, else [`DEFAULT_SLAB_MODE`]. A nested scope keeps the outer
    /// scope's mode (`default` is ignored).
    pub fn slab_scope_begin_with(&self, default: Option<SlabMode>) {
        let mut inner = self.slabs.lock();
        if inner.depth == 0
            && scope_must_stay_unpacked(
                crate::registry::requires_individual_allocations(),
                self.plan.active(),
            )
        {
            // Pairing modes (check/digest latch, plan tape) match allocations
            // one to one; stay out of them. The programmatic registry latch
            // records provenance only and does not unpack.
            inner.mode = Some(SlabMode::Off);
        }
        if inner.depth == 0 {
            inner.scope_mode = Some(inner.resolve(default));
            inner.scope_start = inner.book.snapshot();
        }
        inner.depth += 1;
    }

    /// Close one scope level; the outermost close seals every open slab and
    /// returns what the scope packed (`None` when it packed nothing or the
    /// scope is still nested).
    pub fn slab_scope_end(&self) -> Option<SlabScopeSummary> {
        let (dead, summary) = {
            let mut inner = self.slabs.lock();
            if inner.depth == 0 {
                return None;
            }
            inner.depth -= 1;
            if inner.depth == 0 {
                inner.reserved = false;
            }
            if inner.depth > 0 {
                return None;
            }
            let now = inner.book.snapshot();
            let start = inner.scope_start;
            let summary = SlabScopeSummary {
                mode: inner.scope_mode.take(),
                tensors: now.views_created - start.views_created,
                payload_bytes: now.payload_bytes - start.payload_bytes,
                slabs: now.slabs_created - start.slabs_created,
                slab_bytes: now.slab_bytes_created - start.slab_bytes_created,
            };
            (inner.book.seal_all(), summary)
        };
        // A slab sealed with no view never held a live tensor: free it now.
        for base in dead {
            let _ = self.slab_free_base(base);
        }
        // Slabs whose every view was released during the load (a rolled-back
        // load frees its weights with the deferred release) have nothing left
        // to wait for: return them now, not at the next pool drain.
        self.slab_flush();
        (summary.tensors > 0).then_some(summary)
    }

    /// Sub-allocate `size` bytes from the open slabs when the scope is active
    /// and `size` is eligible. `Ok(None)`: not packed, the caller allocates
    /// directly. The memory is zero-filled.
    pub fn slab_alloc(&self, size: usize) -> HipResult<Option<DeviceBuffer>> {
        let mut inner = self.slabs.lock();
        let mode = inner.scope_mode.unwrap_or(SlabMode::Off);
        if inner.depth == 0 || size == 0 || size > mode.max_tensor_bytes() {
            return Ok(None);
        }
        if let Some((ptr, stale)) = inner.book.place(size) {
            let v = view(ptr, size);
            if stale {
                // Reused space held a freed tensor: restore the zero fill.
                if let Err(error) = self.memset(&v, 0, size) {
                    let _ = inner.book.release(ptr, size);
                    return Err(error);
                }
            }
            return Ok(Some(v));
        }
        // Nothing open takes it. A reservation sized the open slabs to what the
        // loader announced, so an upload beyond it (a tensor the loader did not
        // count) is a plain allocation; and `64m` never opens a whole
        // mode-capacity slab for a tensor whose own allocation costs at most
        // its 4 KiB page (the first upload of a load is a 10 KiB norm).
        if inner.reserved || (mode == SlabMode::Up64M && size <= SMALL_ALLOC_LIMIT) {
            return Ok(None);
        }
        // New slab: the mode's capacity, falling back to the smallest slab
        // that holds this tensor when the device cannot spare the full size.
        let want = mode.slab_bytes();
        let minimal = size.div_ceil(ALLOC_GRANULE) * ALLOC_GRANULE;
        // A failure of both is left to the direct path, which reports the
        // same error a plain allocation would.
        let Some((buf, cap)) = [want, minimal]
            .into_iter()
            .find_map(|cap| self.malloc(cap).ok().map(|buf| (buf, cap)))
        else {
            return Ok(None);
        };
        if let Err(error) = self.memset(&buf, 0, cap) {
            let _ = self.free(buf);
            return Err(error);
        }
        let base = buf.as_ptr() as usize;
        inner.owners.insert(base, buf);
        let dead = inner.book.open_slab(base, cap);
        let (ptr, _) = inner
            .book
            .place(size)
            .ok_or_else(|| HipError::new(0, "weight slab: a fresh slab refused its first view"))?;
        drop(inner);
        for base in dead {
            let _ = self.slab_free_base(base);
        }
        Ok(Some(view(ptr, size)))
    }

    /// Open a fresh slab of exactly `bytes` (rounded up to [`ALLOC_GRANULE`])
    /// for the uploads that follow, and keep later uploads that fit no open
    /// slab out of mode-capacity slabs (see the module docs). A no-op outside
    /// an active scope; when the device cannot spare the slab the load simply
    /// continues unreserved.
    pub fn slab_reserve(&self, bytes: usize) -> HipResult<()> {
        let mut inner = self.slabs.lock();
        let mode = inner.scope_mode.unwrap_or(SlabMode::Off);
        if inner.depth == 0 || bytes == 0 || mode == SlabMode::Off {
            return Ok(());
        }
        let cap = bytes.div_ceil(ALLOC_GRANULE) * ALLOC_GRANULE;
        let Ok(buf) = self.malloc(cap) else {
            return Ok(());
        };
        if let Err(error) = self.memset(&buf, 0, cap) {
            let _ = self.free(buf);
            return Err(error);
        }
        let base = buf.as_ptr() as usize;
        inner.owners.insert(base, buf);
        let dead = inner.book.open_slab(base, cap);
        inner.reserved = true;
        drop(inner);
        for base in dead {
            let _ = self.slab_free_base(base);
        }
        Ok(())
    }

    /// Allocate one buffer per entry of `sizes`, all carved from a single
    /// fresh `hipMalloc` laid out by [`packed_layout`], so ROCr's 2 MiB
    /// rounding is paid once for the group. `zero` clears the whole
    /// allocation. Each buffer is a `SlabView`: free it with
    /// [`HipRuntime::free`] (immediately returns the allocation when it was
    /// the last) and never pool it. A zero-size entry is an empty borrowed
    /// descriptor with nothing to free. Under railgun recording or a plan tape
    /// allocations are paired one to one, so each entry is its own
    /// `hipMalloc` there.
    pub fn alloc_packed(&self, sizes: &[usize], zero: bool) -> HipResult<Vec<DeviceBuffer>> {
        self.alloc_packed_impl(sizes, zero, false)
    }

    /// A caller that budgeted one packed owner must not silently switch to
    /// independently rounded allocations if recording starts after admission.
    pub fn alloc_packed_required(&self, sizes: &[usize]) -> HipResult<Vec<DeviceBuffer>> {
        self.alloc_packed_impl(sizes, false, true)
    }

    fn alloc_packed_impl(
        &self,
        sizes: &[usize],
        zero: bool,
        required: bool,
    ) -> HipResult<Vec<DeviceBuffer>> {
        let layout = packed_layout(sizes);
        if layout.total == 0 || crate::registry::enabled() || self.plan.active() {
            if required {
                return Err(HipError::new(
                    0,
                    "packed allocation unavailable during recording or for an empty group",
                ));
            }
            return self.alloc_each(sizes, zero);
        }
        let owner = self.malloc(layout.total)?;
        if zero {
            if let Err(error) = self.memset(&owner, 0, layout.total) {
                let _ = self.free(owner);
                return Err(error);
            }
        }
        let base = owner.as_ptr() as usize;
        let views = sizes.iter().filter(|&&size| size > 0).count();
        {
            let mut inner = self.slabs.lock();
            inner.owners.insert(base, owner);
            inner.book.adopt_sealed(base, layout.total, views);
        }
        Ok(sizes
            .iter()
            .zip(&layout.offsets)
            .map(|(&size, &offset)| {
                if size == 0 {
                    // SAFETY: an empty (null, 0) borrowed descriptor never
                    // reaches HIP.
                    unsafe { DeviceBuffer::from_raw(std::ptr::null_mut(), 0) }
                } else {
                    view(base + offset, size)
                }
            })
            .collect())
    }

    /// [`Self::alloc_packed`] without packing: one `hipMalloc` per entry.
    fn alloc_each(&self, sizes: &[usize], zero: bool) -> HipResult<Vec<DeviceBuffer>> {
        let mut out: Vec<DeviceBuffer> = Vec::with_capacity(sizes.len());
        for &size in sizes {
            let step = self.malloc(size).and_then(|buf| {
                if zero && size > 0 {
                    if let Err(error) = self.memset(&buf, 0, size) {
                        let _ = self.free(buf);
                        return Err(error);
                    }
                }
                Ok(buf)
            });
            match step {
                Ok(buf) => out.push(buf),
                Err(error) => {
                    for buf in out {
                        let _ = self.free(buf);
                    }
                    return Err(error);
                }
            }
        }
        Ok(out)
    }

    /// Release one view. With `defer`, a slab that becomes dead stays
    /// allocated until [`Self::slab_flush`]; otherwise it is freed now.
    pub fn slab_release(&self, buf: DeviceBuffer, defer: bool) -> HipResult<()> {
        if buf.ownership != DeviceBufferOwnership::SlabView {
            return Err(HipError::new(0, "slab_release: not a slab view"));
        }
        let outcome = {
            let mut inner = self.slabs.lock();
            inner
                .book
                .release(buf.ptr as usize, buf.size)
                .map_err(|e| HipError::new(0, &e))?
        };
        match outcome {
            Released::Held => Ok(()),
            Released::Dead { .. } if defer => Ok(()),
            Released::Dead { base } => self.slab_free_base(base),
        }
    }

    fn slab_free_base(&self, base: usize) -> HipResult<()> {
        let owner = {
            let mut inner = self.slabs.lock();
            inner.book.remove(base);
            inner.owners.remove(&base)
        };
        match owner {
            Some(buf) => self.free(buf),
            None => Ok(()),
        }
    }

    /// Free every retired (sealed, no live view) slab; the bytes freed.
    pub fn slab_flush(&self) -> usize {
        let bases = self.slabs.lock().book.retired_bases();
        let mut freed = 0usize;
        for base in bases {
            let size = self
                .slabs
                .lock()
                .owners
                .get(&base)
                .map_or(0, DeviceBuffer::size);
            if self.slab_free_base(base).is_ok() {
                freed += size;
            }
        }
        freed
    }

    /// Parent `(base, bytes)` of a packed weight view: `Ok(None)` when `buf`
    /// is not a slab view at all, `Ok(Some(..))` when a live, sealed,
    /// non-retired slab whose owner matches contains the whole view, and an
    /// error for an open slab, a reused hole or a retired/rolled-back slab.
    pub fn sealed_weight_parent(&self, buf: &DeviceBuffer) -> HipResult<Option<(usize, usize)>> {
        if buf.ownership != DeviceBufferOwnership::SlabView {
            return Ok(None);
        }
        let inner = self.slabs.lock();
        let (base, bytes) = inner
            .book
            .sealed_parent(buf.ptr as usize, buf.size)
            .map_err(|e| HipError::new(0, &e))?;
        match inner.owners.get(&base) {
            Some(owner) if owner.size() == bytes => Ok(Some((base, bytes))),
            _ => Err(HipError::new(
                0,
                &format!("slab 0x{base:x} has no live owner of {bytes} bytes"),
            )),
        }
    }

    /// Counters of this runtime's slabs.
    pub fn slab_stats(&self) -> SlabStats {
        self.slabs.lock().book.snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn charge_rounds_like_rocr() {
        assert_eq!(device_alloc_charge(0), 0);
        assert_eq!(device_alloc_charge(1), 4096);
        assert_eq!(device_alloc_charge(MIB), MIB);
        assert_eq!(device_alloc_charge(MIB + 4096), 2 * MIB);
        assert_eq!(device_alloc_charge(3 * MIB), 4 * MIB);
        assert_eq!(device_alloc_charge(4 * MIB + 4096), 6 * MIB);
        assert_eq!(device_alloc_charge(6 * MIB + MIB / 4), 8 * MIB);
    }

    #[test]
    fn modes_parse() {
        assert_eq!(SlabMode::parse("off"), Ok(SlabMode::Off));
        assert_eq!(SlabMode::parse(" 2M "), Ok(SlabMode::Up2M));
        assert_eq!(SlabMode::parse("16m"), Ok(SlabMode::Up16M));
        assert_eq!(SlabMode::parse("64m"), Ok(SlabMode::Up64M));
        assert_eq!(SlabMode::parse(" 64MiB "), Ok(SlabMode::Up64M));
        assert!(SlabMode::parse("4m").is_err());
        assert!(SlabMode::parse("128m").is_err());
        for mode in [SlabMode::Up2M, SlabMode::Up16M, SlabMode::Up64M] {
            assert_eq!(SlabMode::parse(mode.name()), Ok(mode));
            assert_eq!(mode.slab_bytes() % ALLOC_GRANULE, 0);
            assert!(mode.slab_bytes() >= mode.max_tensor_bytes());
        }
        assert_eq!(SlabMode::Up64M.max_tensor_bytes(), 64 * MIB);
        assert_eq!(SlabMode::Up64M.slab_bytes(), 256 * MIB);
    }

    #[test]
    fn packed_layout_is_page_aligned_and_dense() {
        let layout = packed_layout(&[100, 4096, 5000, 0, 3 * MIB]);
        assert_eq!(layout.offsets, vec![0, 4096, 8192, 16384, 16384]);
        assert_eq!(layout.total, 16384 + 3 * MIB);
        assert!(layout.offsets.iter().all(|o| o % SLAB_ALIGN == 0));
        assert_eq!(packed_layout(&[]).total, 0);
        // Nothing is wasted beyond page alignment: one rounding for the group.
        let sizes = [3 * MIB, 5 * MIB / 2, 3 * MIB, 5 * MIB / 2];
        let layout = packed_layout(&sizes);
        assert_eq!(layout.total, 11 * MIB);
        let separate: usize = sizes.iter().map(|&s| device_alloc_charge(s)).sum();
        assert_eq!(separate, 16 * MIB);
        assert_eq!(device_alloc_charge(layout.total), 12 * MIB);
    }

    #[test]
    fn packed_slab_dies_with_its_last_view() {
        let mut book = SlabBook::default();
        let layout = packed_layout(&[MIB, 2 * MIB, 3 * MIB]);
        let base = 0x8000_0000usize;
        book.adopt_sealed(base, layout.total, 3);
        // Adopting does not count as a weight upload, and a sealed packed slab
        // never takes a placement or becomes an open slab.
        assert_eq!(book.snapshot().views_created, 0);
        assert_eq!(book.snapshot().slabs_created, 0);
        assert_eq!(book.snapshot().live_views, 3);
        assert_eq!(book.place(4096), None);
        let (a, b, c) = (
            base + layout.offsets[0],
            base + layout.offsets[1],
            base + layout.offsets[2],
        );
        // Release in an order different from allocation order: still one
        // death, on the last view.
        assert_eq!(book.release(b, 2 * MIB), Ok(Released::Held));
        assert_eq!(book.release(a, MIB), Ok(Released::Held));
        assert_eq!(book.release(c, 3 * MIB), Ok(Released::Dead { base }));
        assert!(book.release(c, 3 * MIB).is_err());
        book.remove(base);
        assert_eq!(book.snapshot().slabs, 0);
    }

    #[test]
    fn placement_is_page_aligned_first_fit() {
        let mut book = SlabBook::default();
        assert_eq!(book.place(100), None);
        let _ = book.open_slab(0x1000_0000, 4 * MIB);
        let a = book.place(100).unwrap().0;
        let b = book.place(5000).unwrap().0;
        let c = book.place(MIB).unwrap().0;
        assert_eq!(a, 0x1000_0000);
        assert_eq!(b, 0x1000_0000 + 4096);
        assert_eq!(c, 0x1000_0000 + 4096 + 8192);
        assert_eq!(a % SLAB_ALIGN, 0);
        // 3 MiB does not fit the remainder: no placement.
        assert_eq!(book.place(3 * MIB), None);
        // A smaller one still does (first fit).
        assert!(book.place(MIB).is_some());
        assert_eq!(book.snapshot().live_views, 4);
    }

    #[test]
    fn sealed_slab_dies_with_its_last_view() {
        let mut book = SlabBook::default();
        let _ = book.open_slab(0x2000_0000, 2 * MIB);
        let a = book.place(4096).unwrap().0;
        let b = book.place(4096).unwrap().0;
        assert!(book.seal_all().is_empty());
        assert_eq!(book.release(a, 4096), Ok(Released::Held));
        assert_eq!(
            book.release(b, 4096),
            Ok(Released::Dead { base: 0x2000_0000 })
        );
        assert_eq!(book.retired_bases(), vec![0x2000_0000]);
        book.remove(0x2000_0000);
        assert_eq!(book.snapshot().slabs, 0);
        assert!(book.release(b, 4096).is_err());
    }

    #[test]
    fn open_slab_survives_a_transient_free() {
        let mut book = SlabBook::default();
        let _ = book.open_slab(0x3000_0000, 2 * MIB);
        let a = book.place(4096).unwrap().0;
        // Still open: freeing the only view must not retire the slab.
        assert_eq!(book.release(a, 4096), Ok(Released::Held));
        assert!(book.place(4096).is_some());
    }

    #[test]
    fn freed_temporaries_are_reused_not_leaked() {
        let mut book = SlabBook::default();
        let _ = book.open_slab(0x7000_0000, 4 * MIB);
        let (a, _) = book.place(MIB).unwrap();
        let (b, _) = book.place(MIB).unwrap();
        let (c, _) = book.place(MIB).unwrap();
        // Free the middle one: a hole, reused by an equal request, stale.
        assert_eq!(book.release(b, MIB), Ok(Released::Held));
        let (b2, stale) = book.place(MIB).unwrap();
        assert_eq!(b2, b);
        assert!(stale);
        // Free the tail: the cursor rolls back and the space is stale too.
        assert_eq!(book.release(c, MIB), Ok(Released::Held));
        let (c2, stale) = book.place(MIB).unwrap();
        assert_eq!(c2, c);
        assert!(stale);
        // Fresh space above the high-water mark is not stale.
        let (d, stale) = book.place(MIB).unwrap();
        assert_eq!(d, c + MIB);
        assert!(!stale);
        let _ = a;
        // Coalescing: free two adjacent views, a double-size request fits.
        assert_eq!(book.release(b2, MIB), Ok(Released::Held));
        assert_eq!(book.release(a, MIB), Ok(Released::Held));
        assert_eq!(book.place(2 * MIB).map(|p| p.0), Some(a));
    }

    #[test]
    fn empty_sealed_slab_is_reported_dead() {
        let mut book = SlabBook::default();
        let _ = book.open_slab(0x4000_0000, 2 * MIB);
        assert_eq!(book.seal_all(), vec![0x4000_0000]);
    }

    #[test]
    fn open_ring_is_bounded() {
        let mut book = SlabBook::default();
        for i in 0..(MAX_OPEN_SLABS + 2) {
            let _ = book.open_slab(0x5000_0000 + i * 4 * MIB, 2 * MIB);
        }
        assert_eq!(book.open.len(), MAX_OPEN_SLABS);
        // The two evicted slabs had no views and are retired.
        assert_eq!(book.retired_bases().len(), 2);
    }

    #[test]
    fn views_of_one_slab_never_overlap() {
        let mut book = SlabBook::default();
        let _ = book.open_slab(0x6000_0000, 32 * MIB);
        let mut spans = Vec::new();
        let mut size = 1usize;
        while let Some((ptr, _)) = book.place(size) {
            spans.push((ptr, size));
            size = size * 3 % (MIB + 17) + 1;
            if spans.len() > 10_000 {
                break;
            }
        }
        spans.sort();
        for pair in spans.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0);
        }
    }

    #[test]
    fn programmatic_latch_alone_packs() {
        crate::registry::enable_programmatic();
        assert!(crate::registry::enabled());
        // Clean control: with no pairing latch and no plan the scope packs.
        assert!(!scope_must_stay_unpacked(false, false));
        if !crate::registry::requires_individual_allocations() {
            assert!(!scope_must_stay_unpacked(
                crate::registry::requires_individual_allocations(),
                false
            ));
        }
    }

    #[test]
    fn pairing_latch_plan_or_both_never_pack() {
        // check/digest latch, with and without the programmatic latch set.
        assert!(scope_must_stay_unpacked(true, false));
        // Both latches: pairing wins (the predicate ignores the programmatic one).
        crate::registry::enable_programmatic();
        assert!(scope_must_stay_unpacked(true, false));
        // Plan tape active.
        assert!(scope_must_stay_unpacked(false, true));
        assert!(scope_must_stay_unpacked(true, true));
    }

    fn sealed_book() -> (SlabBook, usize, usize, usize) {
        let mut book = SlabBook::default();
        book.open_slab(0x10_0000, 8 * MIB);
        let (a, _) = book.place(MIB).unwrap();
        let (b, _) = book.place(MIB).unwrap();
        let (c, _) = book.place(MIB).unwrap();
        (book, a, b, c)
    }

    #[test]
    fn sealed_parent_positive_control() {
        let (mut book, a, b, c) = sealed_book();
        book.seal_all();
        for p in [a, b, c] {
            assert_eq!(book.sealed_parent(p, MIB), Ok((0x10_0000, 8 * MIB)));
        }
        // Interior sub-range is contained; the whole view stays legal.
        assert_eq!(book.sealed_parent(b + 64, 128), Ok((0x10_0000, 8 * MIB)));
    }

    #[test]
    fn sealed_parent_refuses_open_slab() {
        let (book, a, _, _) = sealed_book();
        assert!(book.sealed_parent(a, MIB).unwrap_err().contains("open"));
    }

    #[test]
    fn sealed_parent_refuses_reused_hole() {
        let (mut book, a, b, c) = sealed_book();
        book.release(b, MIB).unwrap();
        // A new view reuses the hole while the slab is still open.
        let (d, stale) = book.place(MIB / 2).unwrap();
        assert!(stale && d == b);
        book.seal_all();
        // The tail of the old hole is free: the stale range no longer holds b.
        assert!(book.sealed_parent(b, MIB).is_err());
        assert!(book.sealed_parent(b + MIB / 2, MIB / 2).is_err());
        // Neighbours and the new view are intact.
        assert!(book.sealed_parent(a, MIB).is_ok());
        assert!(book.sealed_parent(c, MIB).is_ok());
        assert!(book.sealed_parent(d, MIB / 2).is_ok());
        // Past the placement cursor is refused too.
        assert!(book.sealed_parent(c + MIB, 4096).is_err());
    }

    #[test]
    fn sealed_parent_refuses_after_rolled_back_load() {
        let (mut book, a, b, c) = sealed_book();
        book.seal_all();
        assert!(book.sealed_parent(a, MIB).is_ok());
        for p in [a, b, c] {
            book.release(p, MIB).unwrap();
        }
        assert!(book.sealed_parent(a, MIB).unwrap_err().contains("retired"));
        book.remove(0x10_0000);
        assert!(book
            .sealed_parent(a, MIB)
            .unwrap_err()
            .contains("no live slab"));
    }
}
