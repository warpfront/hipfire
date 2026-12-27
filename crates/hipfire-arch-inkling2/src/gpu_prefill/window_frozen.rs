// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Slice 1A of the fixed-eight verify-window tape: the **frozen** window forward
//! (`WINDOW-TAPE-DESIGN.md` §2, §9).
//!
//! [`forward_window_rows`](super::forward_window_rows) allocates its visit temporaries,
//! uploads positions, bakes the host position into the full-attention τ scaling and uploads
//! the Q8 stage indices every visit: none of that survives a retained recording. This module
//! runs the **same** 48-visit body (`visit_body`, the same launches and arithmetic, per-site
//! tiles and the `Raw8` producer destinations of the eager window) over a dedicated per-load
//! [`WindowArena8`]: stable addresses, no allocation, no host position and no host cursor
//! mutation inside the body.
//!
//! ```text
//! plan_window8      host validation, end bucket, key values        (no GPU work)
//! stage_window8     ONE H2D: [pos[8]:u32, pad, packed qt44 rows]   (outside the body)
//! enqueue_window_body
//!                   embed unpack + norm, 48 visits, head + softcap, taps
//!                   (enqueue only: no alloc/free, H2D/D2H, memset, sync, host commit)
//! postlude          greedy argmax of the resident logits, 32 B of picks  (outside)
//! ```
//!
//! Every position-dependent value of the body is read from the device `pos[8]` the stage
//! uploaded: `window_attn8` (`pos[i]`), the τ-scaling attention epilogue
//! ([`Gpu::inkling2_fz_attn_post_window`]) and the K/V stage rows; the attention grids are
//! sized by the end bucket's cap (`WindowBucket::split_cap`), so two windows in the same
//! bucket record identical launches. The Q8 stage indices are an immutable device table.
//!
//! The body is bit-identical to the eager window ([`WindowDense::PmTile`]); the recorded gfx1201
//! recipe selects [`WindowDense::Hipcc`] for the dense and head tiles.

use super::window::{
    ensure_window_kernels, head_faults, mq4_tile, FrozenWin, WindowCtx, WindowDense, WindowHead,
    WindowHeadBuf, WindowJournal, WindowSites,
};
use super::window_plan::{
    tier_code, window_sites_bits, WindowBuckets, WindowInput8, WindowKeyParts, WindowLayout,
    WindowRecipe, WindowRefusal, IO_ROWS_OFFSET, WINDOW_ABI_REV, WINDOW_ALIGN, WINDOW_ROWS,
};
use super::*;
use crate::decode_step::{fused_producer_selected, DecodeSchedule, Slot};
use crate::gpu::Inkling2KvCodec;
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ARENA_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Why [`plan_window8`] did not produce a plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowPlanError {
    /// A clean pre-body decline: nothing ran, the ticket is valid and the existing eager
    /// window takes it.
    Decline(WindowRefusal),
    /// The load's host state is inconsistent with the window's entry (a bad position tag, a
    /// cursor that is not `P`): a state error, never a reason to compute with a bad map.
    State(String),
}

impl std::fmt::Display for WindowPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decline(r) => write!(f, "declined: {r}"),
            Self::State(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for WindowPlanError {}

/// The validated host plan of one window: the end bucket and the key values. `p` is
/// host-only (stage input); the body never sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowPlan8 {
    pub p: usize,
    /// Index into [`WindowArena8::buckets`].
    pub bucket: usize,
    /// The body writes the tap bank.
    pub taps: bool,
    pub key: WindowKeyParts,
}

/// The load's window arena (`WindowArena8`): one device allocation holding every stable
/// operand of the frozen body (the layout is [`WindowLayout`]), owned by the load's
/// `VerifyWindow` and lent exclusively to the ticket that runs on it.
pub struct WindowArena8 {
    slab: GpuTensor,
    layout: WindowLayout,
    input: WindowInput8,
    io: GpuTensor,
    pos: GpuTensor,
    packed: GpuTensor,
    q8_rows: GpuTensor,
    emb: GpuTensor,
    x: [GpuTensor; 2],
    prelude_x: GpuTensor,
    prev_out: GpuTensor,
    pre: Vec<GpuTensor>,
    prev: Vec<GpuTensor>,
    cur: Vec<GpuTensor>,
    hidden: GpuTensor,
    taps: GpuTensor,
    head_rot: GpuTensor,
    lse: GpuTensor,
    oacc: GpuTensor,
    scratch: PrefillScratch,
    fs: RefCell<FrozenScratch>,
    head: WindowHeadBuf,
    schedule: Arc<DecodeSchedule>,
    buckets: WindowBuckets,
    recipe: WindowRecipe,
    dense: WindowDense,
    capacity: u64,
    generation: u64,
    /// Digest of every base and extent outside the slab the body reads or writes, taken at
    /// bind time ([`Self::external_fingerprint`]).
    bound: u64,
    max_seq: usize,
}

/// Non-owning clone of a tensor header over the same bytes.
fn alias(t: &GpuTensor) -> GpuTensor {
    GpuTensor {
        buf: t.buf.byte_view(0, t.buf.size()),
        shape: t.shape.clone(),
        dtype: t.dtype,
    }
}

fn region_view(
    slab: &GpuTensor,
    layout: &WindowLayout,
    name: &str,
    shape: &[usize],
    dtype: DType,
) -> Result<GpuTensor, String> {
    let r = layout.region(name)?;
    let bytes = shape.iter().product::<usize>() * dtype.size();
    if bytes > r.bytes || r.offset + r.bytes > slab.buf.size() {
        return Err(format!(
            "inkling2 window arena: view {name} of {bytes} B outside its {} B region / {} B slab",
            r.bytes,
            slab.buf.size()
        ));
    }
    Ok(GpuTensor {
        buf: slab.buf.byte_view(r.offset, bytes),
        shape: shape.to_vec(),
        dtype,
    })
}

fn hash_t(h: &mut DefaultHasher, t: &GpuTensor) {
    (t.buf.as_ptr() as usize, t.buf.size()).hash(h);
}

fn hash_w(h: &mut DefaultHasher, w: &WeightTensor) {
    hash_t(h, &w.buf);
    (w.m, w.k, w.gpu_dtype as u32).hash(h);
    match &w.awq_scale {
        Some(a) => hash_t(h, a),
        None => 0usize.hash(h),
    }
}

impl WindowArena8 {
    /// Device bytes [`Self::new`] allocates for this load.
    pub fn bytes_for(
        cfg: &Inkling2Config,
        gs: &Inkling2GpuState,
        embed_row_bytes: usize,
        long: usize,
    ) -> Result<u64, String> {
        let (schedule, buckets) = Self::plan_static(cfg, gs, long).map_err(|r| r.to_string())?;
        let l = WindowLayout::for_config(
            cfg,
            WINDOW_ROWS,
            (
                schedule.n_pre as usize,
                schedule.n_prev as usize,
                schedule.n_cur as usize,
            ),
            buckets.max_cap(),
            embed_row_bytes,
        )?;
        Ok(l.total as u64)
    }

    fn plan_static(
        cfg: &Inkling2Config,
        gs: &Inkling2GpuState,
        long: usize,
    ) -> Result<(Arc<DecodeSchedule>, WindowBuckets), WindowRefusal> {
        let schedule =
            DecodeSchedule::build(cfg, &gs.visit_rows).map_err(WindowRefusal::Geometry)?;
        let buckets = WindowBuckets::build(WINDOW_ROWS, gs.max_seq, &gs.visit_rows, long)?;
        Ok((Arc::new(schedule), buckets))
    }

    /// Allocate the arena for this load, bind the dense recipe `dense` and prime the shared
    /// scratch at the N-row extents. Refusals are typed and leave the load untouched; an
    /// allocation failure is a [`WindowRefusal::Capacity`] (nothing leaks). `journal_bank` is
    /// the `Raw8` conv bank the producers write (its base is part of the layout
    /// fingerprint).
    pub fn new(
        gpu: &mut Gpu,
        cfg: &Inkling2Config,
        gw: &Inkling2GpuWeights,
        gs: &Inkling2GpuState,
        dense: WindowDense,
        journal_bank: &GpuTensor,
    ) -> Result<Self, WindowRefusal> {
        if !gpu.arch_caps.is_gfx1201() {
            return Err(WindowRefusal::Arch(gpu.arch.clone()));
        }
        if !gs.attn_fa2 {
            return Err(WindowRefusal::NoFa2);
        }
        let e = cfg.n_embd;
        let long = rdna_compute::inkling2_attention::inkling2_attn_fa2_long_splits(&gpu.arch_caps);
        let (schedule, buckets) = Self::plan_static(cfg, gs, long)?;
        if gs.conv.len() != schedule.visits.len() {
            return Err(WindowRefusal::Geometry(format!(
                "{} conv histories for {} visits",
                gs.conv.len(),
                schedule.visits.len()
            )));
        }
        let row_bytes = gw.embed_packed.row_bytes();
        let banks = (
            schedule.n_pre as usize,
            schedule.n_prev as usize,
            schedule.n_cur as usize,
        );
        let layout =
            WindowLayout::for_config(cfg, WINDOW_ROWS, banks, buckets.max_cap(), row_bytes)
                .map_err(WindowRefusal::Geometry)?;
        let input = WindowInput8::new(WINDOW_ROWS, row_bytes)?;
        let slab = gpu
            .alloc_tensor(&[layout.total], DType::Raw)
            .map_err(|er| {
                WindowRefusal::Capacity(format!("arena alloc ({} B): {er:?}", layout.total))
            })?;
        let v = match Views::build(cfg, &slab, &layout, row_bytes, banks) {
            Ok(v) => v,
            Err(err) => {
                let _ = gpu.free_tensor(slab);
                return Err(WindowRefusal::Geometry(err));
            }
        };
        // The immutable Q8 stage-row indices `[0, N)`: uploaded once, never rewritten.
        let idx: Vec<u8> = (0..WINDOW_ROWS as i32).flat_map(i32::to_le_bytes).collect();
        if let Err(er) = gpu.upload_stream_ordered(&v.q8_rows.buf, &idx) {
            let _ = gpu.free_tensor(slab);
            return Err(WindowRefusal::Capacity(format!("q8 stage indices: {er:?}")));
        }
        let routes = gs.prefill_routes;
        let recipe = WindowRecipe {
            arch_id: crate::config::ARCH_ID,
            abi_rev: WINDOW_ABI_REV,
            kv_f16: gs.kv_codec == Inkling2KvCodec::F16,
            dense_tier: tier_code(routes.dense),
            expert_tier: tier_code(routes.experts),
            attn_fa2: gs.attn_fa2,
            fused_producer: fused_producer_selected(gpu, routes),
            dense: dense.code(),
            attn_rows_pos: true,
            raw8: true,
        };
        let capacity = {
            let mut h = DefaultHasher::new();
            (
                layout.digest(),
                &buckets,
                gs.max_seq,
                &gs.visit_rows,
                cfg.vocab_size,
                cfg.unpadded_vocab_size,
                rdna_compute::inkling2_attention::INKLING2_ATTN_MAX_SPLITS,
                e,
            )
                .hash(&mut h);
            h.finish()
        };
        let mut arena = Self {
            slab,
            layout,
            input,
            io: v.io,
            pos: v.pos,
            packed: v.packed,
            q8_rows: v.q8_rows,
            emb: v.emb,
            x: v.x,
            prelude_x: v.prelude_x,
            prev_out: v.prev_out,
            pre: v.pre,
            prev: v.prev,
            cur: v.cur,
            hidden: v.hidden,
            taps: v.taps,
            head_rot: v.head_rot,
            lse: v.lse,
            oacc: v.oacc,
            scratch: v.scratch,
            fs: RefCell::new(FrozenScratch::over_slab(v.vis)),
            head: v.head,
            schedule,
            buckets,
            recipe,
            dense,
            capacity,
            generation: NEXT_ARENA_GENERATION.fetch_add(1, Ordering::Relaxed),
            bound: 0,
            max_seq: gs.max_seq,
        };
        arena.bound = arena.external_fingerprint(gw, gs, journal_bank);
        if let Err(er) = arena.prime(gpu, cfg) {
            arena.free(gpu);
            return Err(WindowRefusal::Capacity(er));
        }
        Ok(arena)
    }

    /// Reserve the shared scratch at the N-row extents and resolve the modules the body uses
    /// outside any recording, so a window never grows a shared pointee or JITs a module first
    /// seen mid-body: the MQ sign tables, the A8 reservations at the gate/up and down widths
    /// of `N * k_top` slots, the head tile's activation scratch, and the prefill, glue and
    /// window kernels.
    fn prime(&self, gpu: &mut Gpu, cfg: &Inkling2Config) -> Result<(), String> {
        let m = |what: &str, r: Result<_, hip_bridge::HipError>| -> Result<_, String> {
            r.map_err(|e| format!("inkling2 window arena: prime {what}: {e:?}"))
        };
        ensure_kernels(gpu)?;
        ensure_pf_kernels(gpu)?;
        ensure_window_kernels(gpu)?;
        m("mq signs", gpu.ensure_mq_signs())?;
        let slots = WINDOW_ROWS * cfg.n_expert_used;
        let phys = crate::weights::xts_down_dims(cfg).1;
        m(
            "gate/up a8",
            gpu.reserve_int8_mmq(cfg.n_embd, slots).map(|_| ()),
        )?;
        m("down a8", gpu.reserve_int8_mmq(phys, slots).map(|_| ()))?;
        Ok(())
    }

    /// Digest of every base and extent outside the slab that the body reads or writes: the
    /// `Raw8` conv bank, the per-visit conv histories and K/V planes, the τ table, the weight
    /// buffers and sidecars (including the expert tables).
    fn external_fingerprint(
        &self,
        gw: &Inkling2GpuWeights,
        gs: &Inkling2GpuState,
        journal_bank: &GpuTensor,
    ) -> u64 {
        let mut h = DefaultHasher::new();
        hash_t(&mut h, journal_bank);
        gs.visit_rows.hash(&mut h);
        for v in 0..gs.conv.len() {
            hash_t(&mut h, &gs.conv[v]);
            for t in gs.k_cache[v].iter().chain(&gs.v_cache[v]) {
                hash_t(&mut h, t);
            }
        }
        match &gs.tau_table {
            Some(t) => {
                hash_t(&mut h, t);
                (gs.tau_floor, t.shape.iter().product::<usize>()).hash(&mut h);
            }
            None => 0usize.hash(&mut h),
        }
        (gs.kv_codec == Inkling2KvCodec::F16).hash(&mut h);
        for l in &gw.layers {
            for w in [&l.wq, &l.wk, &l.wv, &l.wr, &l.wgate, &l.wo, &l.router] {
                hash_w(&mut h, w);
            }
            for t in [
                &l.sink,
                &l.rel_table,
                &l.q_clip,
                &l.rel_clip,
                &l.mlp_norm,
                &l.k_conv,
                &l.v_conv,
                &l.attn_post_conv,
                &l.mlp_post_conv,
                &l.mlp_query,
            ] {
                hash_t(&mut h, t);
            }
            for t in [
                &l.attn_norm,
                &l.q_input_norm,
                &l.k_input_norm,
                &l.v_input_norm,
                &l.k_proj,
                &l.v_proj,
                &l.attn_query,
                &l.router_bias,
            ] {
                match t {
                    Some(t) => hash_t(&mut h, t),
                    None => 0usize.hash(&mut h),
                }
            }
            if let Some(cs) = &l.controllers {
                for c in cs {
                    for t in [&c.down, &c.gain, &c.forget] {
                        hash_t(&mut h, t);
                    }
                }
            }
            if let Some(x) = &l.xts {
                for t in [
                    &x.gu_awq,
                    &x.down_awq,
                    &x.gu_ptrs,
                    &x.down_ptrs,
                    &x.gu_awq_ptrs,
                    &x.down_awq_ptrs,
                ] {
                    hash_t(&mut h, t);
                }
            }
        }
        hash_w(&mut h, &gw.unembed);
        for t in [&gw.norm, &gw.embed_norm, &gw.output_query] {
            hash_t(&mut h, t);
        }
        for t in &gw.cross_pass {
            hash_t(&mut h, t);
        }
        h.finish()
    }

    /// The fingerprint of every baked base and extent the frozen body reads or writes: the
    /// arena's own regions (io/pos, Q8 stage indices, ping-pong and banks, hidden, logits,
    /// picks, taps, the N-row prefill scratch views, the FA2 work area and the visit slab),
    /// plus, as bound at construction, the `Raw8` bank, the per-visit conv and K/V planes,
    /// the τ table and the weight and expert-table buffers, plus the shared-scratch growth
    /// epoch now. The integration folds it into the key's `layout_epoch`; it changes when any
    /// base moves or the shared scratch grows.
    pub fn layout_fingerprint(&self) -> u64 {
        let mut h = DefaultHasher::new();
        (
            self.slab.buf.as_ptr() as usize,
            self.layout.digest(),
            self.bound,
            self.generation,
            rdna_compute::scratch::scratch_growth_epoch(),
        )
            .hash(&mut h);
        h.finish()
    }

    /// Check that the load still has the bases the arena was bound to (called per ticket on
    /// the host, before the stage): a replaced weight, plane or journal is a clean decline.
    pub fn check_binding(
        &self,
        gw: &Inkling2GpuWeights,
        gs: &Inkling2GpuState,
        journal_bank: &GpuTensor,
    ) -> Result<(), WindowRefusal> {
        if self.external_fingerprint(gw, gs, journal_bank) != self.bound {
            return Err(WindowRefusal::Geometry(
                "the load's bases changed since the arena was bound".into(),
            ));
        }
        Ok(())
    }

    /// Rows per window (always [`WINDOW_ROWS`]).
    pub fn rows(&self) -> usize {
        WINDOW_ROWS
    }

    /// Exact device bytes of the arena.
    pub fn bytes(&self) -> u64 {
        self.layout.total as u64
    }

    /// The named regions, in layout order.
    pub fn layout(&self) -> &WindowLayout {
        &self.layout
    }

    /// The end buckets of this load.
    pub fn buckets(&self) -> &WindowBuckets {
        &self.buckets
    }

    pub fn schedule(&self) -> &Arc<DecodeSchedule> {
        &self.schedule
    }

    /// The tile object the dense and head sites run.
    pub fn dense(&self) -> WindowDense {
        self.dense
    }

    /// Fresh identity of this arena (new on every construction).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Device base of the slab (stable for the arena's life).
    pub fn base_ptr(&self) -> usize {
        self.slab.buf.as_ptr() as usize
    }

    /// The resident head destination: `[N, Vpad]` logits and `N` picks, views of the arena.
    pub fn head(&self) -> &WindowHeadBuf {
        &self.head
    }

    /// The tap bank `[N, 4, E]` F32 the tapped body writes.
    pub fn taps(&self) -> &GpuTensor {
        &self.taps
    }

    /// Largest visit-temporary extent any window has carved so far / its capacity (bytes).
    pub fn vis_high_water(&self) -> (usize, usize) {
        (self.fs.borrow().high_water(), self.layout.vis_capacity)
    }

    /// Overwrite every latent buffer with `byte` (verification: a word the next window reads
    /// before writing cannot reproduce the unpoisoned result): everything except the
    /// immutable Q8 stage indices and the live outputs of an enqueued window (the resident
    /// logits and picks and the tap bank).
    pub fn poison_latent(&self, gpu: &Gpu, byte: u8) -> Result<(), String> {
        for r in &self.layout.regions {
            if matches!(r.name, "q8idx" | "logits" | "picks" | "taps") {
                continue;
            }
            let view = self.slab.buf.byte_view(r.offset, r.bytes);
            gpu.memset_stream_ordered(&view, i32::from(byte), r.bytes)
                .map_err(|e| format!("inkling2 window arena: poison {}: {e:?}", r.name))?;
        }
        Ok(())
    }

    /// Poison the live outputs too (before the next window writes them).
    pub fn poison_outputs(&self, gpu: &Gpu, byte: u8) -> Result<(), String> {
        for name in ["logits", "picks", "taps"] {
            let r = self.layout.region(name)?;
            let view = self.slab.buf.byte_view(r.offset, r.bytes);
            gpu.memset_stream_ordered(&view, i32::from(byte), r.bytes)
                .map_err(|e| format!("inkling2 window arena: poison {name}: {e:?}"))?;
        }
        Ok(())
    }

    fn slot(&self, s: Slot) -> &GpuTensor {
        match s {
            Slot::X(i) => &self.x[i as usize],
            Slot::PreludeX => &self.prelude_x,
            Slot::PrevOut => &self.prev_out,
            Slot::Pre(i) => &self.pre[i as usize],
            Slot::Prev(i) => &self.prev[i as usize],
            Slot::Cur(i) => &self.cur[i as usize],
        }
    }

    /// Release the allocation (every view aliases it and dies with the arena).
    pub fn free(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.slab);
    }
}

/// Typed views of every region of one arena slab, before they are moved into the arena.
struct Views {
    io: GpuTensor,
    pos: GpuTensor,
    packed: GpuTensor,
    q8_rows: GpuTensor,
    emb: GpuTensor,
    x: [GpuTensor; 2],
    prelude_x: GpuTensor,
    prev_out: GpuTensor,
    pre: Vec<GpuTensor>,
    prev: Vec<GpuTensor>,
    cur: Vec<GpuTensor>,
    hidden: GpuTensor,
    taps: GpuTensor,
    head_rot: GpuTensor,
    lse: GpuTensor,
    oacc: GpuTensor,
    scratch: PrefillScratch,
    vis: GpuTensor,
    head: WindowHeadBuf,
}

impl Views {
    /// Aligned, range-checked views of every region of `slab`.
    fn build(
        cfg: &Inkling2Config,
        slab: &GpuTensor,
        layout: &WindowLayout,
        row_bytes: usize,
        banks: (usize, usize, usize),
    ) -> Result<Self, String> {
        if !(slab.buf.as_ptr() as usize).is_multiple_of(WINDOW_ALIGN) {
            return Err("inkling2 window arena: base is not 256 B aligned".into());
        }
        let n = WINDOW_ROWS;
        let e = cfg.n_embd;
        let rv =
            |name: &str, shape: &[usize], dt: DType| region_view(slab, layout, name, shape, dt);
        let bank = |name: &str, count: usize| -> Result<Vec<GpuTensor>, String> {
            let r = layout.region(name)?;
            if count * n * e * 4 > r.bytes {
                return Err(format!(
                    "inkling2 window arena: bank {name} of {count} rows"
                ));
            }
            Ok((0..count)
                .map(|i| GpuTensor {
                    buf: slab.buf.byte_view(r.offset + i * n * e * 4, n * e * 4),
                    shape: vec![n, e],
                    dtype: DType::F32,
                })
                .collect())
        };
        let io_bytes = layout.region("io")?.bytes;
        let io = rv("io", &[io_bytes], DType::Raw)?;
        let pos = GpuTensor {
            buf: io.buf.byte_view(0, n * 4),
            shape: vec![n * 4],
            dtype: DType::Raw,
        };
        let packed = GpuTensor {
            buf: io.buf.byte_view(IO_ROWS_OFFSET, n * row_bytes),
            shape: vec![n * row_bytes],
            dtype: DType::Raw,
        };
        let (f, _) = PrefillScratch::sizes(cfg, n);
        let scratch = PrefillScratch::window_views(
            n,
            rv("x_rot", &[f[0]], DType::F32)?,
            rv("y_gu", &[f[1]], DType::F32)?,
            rv("y_dn", &[f[2]], DType::F32)?,
            rv("msg", &[f[3]], DType::F32)?,
            alias(&packed),
        );
        let head = WindowHeadBuf::over_views(
            rv("logits", &[n * cfg.vocab_size], DType::F32)?,
            rv("picks", &[n * 4], DType::Raw)?,
            n,
            cfg.vocab_size,
            cfg.unpadded_vocab_size,
        )?;
        let fa2 = |name: &str| -> Result<GpuTensor, String> {
            let words = layout.region(name)?.bytes / 4;
            rv(name, &[words], DType::F32)
        };
        Ok(Self {
            io,
            pos,
            packed,
            q8_rows: rv("q8idx", &[n * 4], DType::Raw)?,
            emb: rv("emb", &[n, e], DType::F32)?,
            x: [
                rv("x0", &[n, e], DType::F32)?,
                rv("x1", &[n, e], DType::F32)?,
            ],
            prelude_x: rv("prelude_x", &[n, e], DType::F32)?,
            prev_out: rv("prev_out", &[n, e], DType::F32)?,
            pre: bank("pre", banks.0)?,
            prev: bank("prev", banks.1)?,
            cur: bank("cur", banks.2)?,
            hidden: rv("hidden", &[n, e], DType::F32)?,
            taps: rv("taps", &[n * TAP_ROW], DType::F32)?,
            head_rot: rv("head_rot", &[n, e], DType::F32)?,
            lse: fa2("fa2_lse")?,
            oacc: fa2("fa2_oacc")?,
            scratch,
            vis: rv("vis", &[layout.vis_capacity], DType::Raw)?,
            head,
        })
    }
}

// ---------------------------------------------------------------------------
// plan / stage / enqueue / postlude
// ---------------------------------------------------------------------------

/// Host validation of one window at committed row count `p` (the ticket's `P`), before
/// anything is staged: the cursors, every visit's true position tags for the keys the rows
/// read, the cache bound, the end bucket, the τ range of the last row, and the key values.
/// No GPU work. A decline leaves the existing eager window to take the ticket; a state error
/// is propagated (never computed through).
pub fn plan_window8(
    arena: &WindowArena8,
    gs: &Inkling2GpuState,
    p: usize,
    taps: bool,
) -> Result<WindowPlan8, WindowPlanError> {
    let n = WINDOW_ROWS;
    if arena.max_seq != gs.max_seq || gs.conv.len() != arena.schedule.visits.len() {
        return Err(WindowPlanError::Decline(WindowRefusal::Geometry(
            "the arena was built for another load".into(),
        )));
    }
    let end = match p.checked_add(n) {
        Some(e) if e <= gs.max_seq && i32::try_from(e).is_ok() => e,
        _ => {
            return Err(WindowPlanError::Decline(WindowRefusal::Position {
                p,
                rows: n,
                max_seq: gs.max_seq,
            }))
        }
    };
    if gs.seq_pos != p || gs.visit_cap.iter().any(|&c| c != p) {
        return Err(WindowPlanError::State(format!(
            "inkling2 window: entry at {p} but seq_pos {} caps {:?}",
            gs.seq_pos, gs.visit_cap
        )));
    }
    for d in &arena.schedule.visits {
        let v = d.visit as usize;
        if gs.visit_rows[v] < n {
            return Err(WindowPlanError::Decline(WindowRefusal::Ring {
                visit: v,
                ring: gs.visit_rows[v],
                rows: n,
            }));
        }
        check_pre_block_tags(gs, v, d.swa, p).map_err(WindowPlanError::State)?;
    }
    let bucket = arena
        .buckets
        .select(end)
        .ok_or(WindowPlanError::Decline(WindowRefusal::NoBucket { end }))?;
    if let Some(t) = &gs.tau_table {
        let len = t.shape.iter().product::<usize>();
        let (last, floor) = (end - 1, gs.tau_floor as usize);
        if last >= floor && last - floor >= len {
            return Err(WindowPlanError::Decline(WindowRefusal::TauRange {
                last,
                floor,
                len,
            }));
        }
    }
    let b = arena.buckets.list()[bucket];
    Ok(WindowPlan8 {
        p,
        bucket,
        taps,
        key: WindowKeyParts {
            n: n as u8,
            sites_bits: window_sites_bits(WindowSites {
                dense: true,
                experts: true,
                head: true,
            }),
            bucket_lo: b.lo,
            bucket_hi: b.hi,
            capacity: arena.capacity,
            recipe: arena.recipe.digest(),
            schedule: arena.schedule.digest(),
            taps,
        },
    })
}

/// Stage one window's input: the host checks first (ids against the load), then the host
/// record (positions `P + i` and the gathered packed rows) and ONE ordered H2D into the
/// arena's `io` region. Outside any recording. An error before the upload leaves the device
/// untouched.
pub fn stage_window8(
    gpu: &mut Gpu,
    weights: &Inkling2GpuWeights,
    arena: &mut WindowArena8,
    plan: &WindowPlan8,
    ids: &[u32],
) -> Result<(), String> {
    if ids.len() != WINDOW_ROWS {
        return Err(format!(
            "inkling2 window: stage of {} ids, the frozen body is {WINDOW_ROWS} rows",
            ids.len()
        ));
    }
    arena
        .input
        .set_positions(plan.p)
        .map_err(|e| format!("inkling2 window: {e}"))?;
    for (i, &id) in ids.iter().enumerate() {
        weights.embed_packed.copy_row(id, arena.input.row_mut(i))?;
    }
    gpu.upload_stream_ordered(&arena.io.buf, arena.input.bytes())
        .map_err(|e| format!("inkling2 window: stage input: {e:?}"))
}

/// Enqueue the body: embed unpack + norm, the 48 visits in the existing prelude / pass /
/// tail schedule, the final mix + norm, the LM head over the padded stride and the device
/// softcap, and (tapped plan) the four tap writes. Enqueue only: no allocation or release,
/// H2D/D2H, memset, synchronization, first-use module resolution, or host cursor / tag
/// mutation. `Ok` is not a publication. The producers write the `Raw8` conv bank of
/// `journal` (which must be the `Raw8` encoding).
pub fn enqueue_window_body(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
    arena: &WindowArena8,
    plan: &WindowPlan8,
    journal: &WindowJournal<'_>,
) -> Result<(), String> {
    if !journal.raw8 {
        return Err("inkling2 window: the frozen body needs the Raw8 journal".into());
    }
    if plan.key.capacity != arena.capacity
        || plan.key.schedule != arena.schedule.digest()
        || plan.key.recipe != arena.recipe.digest()
        || plan.bucket >= arena.buckets.list().len()
    {
        return Err("inkling2 window: stale window plan for this arena".into());
    }
    let routes = state.prefill_routes;
    let scope = frozen_scope_enter(gpu, routes);
    let r = body(gpu, cfg, weights, state, arena, plan, journal, routes);
    frozen_scope_exit(gpu, scope);
    r
}

#[allow(clippy::too_many_arguments)]
fn body(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &Inkling2GpuState,
    arena: &WindowArena8,
    plan: &WindowPlan8,
    journal: &WindowJournal<'_>,
    routes: PrefillRoutes,
) -> Result<(), String> {
    let n = WINDOW_ROWS;
    let e = cfg.n_embd;
    let ne = n * e;
    let hip = |what: &str, r: Result<(), hip_bridge::HipError>| {
        r.map_err(|er| format!("inkling2 window: {what}: {er:?}"))
    };
    if gw.layers.len() != cfg.n_phys {
        return Err(format!(
            "inkling2 window: {} layers != n_phys {}",
            gw.layers.len(),
            cfg.n_phys
        ));
    }
    if gw.cross_pass.len() != cfg.loop_cfg.core_end - cfg.loop_cfg.core_start {
        return Err("inkling2 window: cross_pass length != core_len".into());
    }
    let bucket = &arena.buckets.list()[plan.bucket];
    let taps = plan.taps.then_some(&arena.taps);
    // Embed unpack (device) and token RMSNorm into x[0].
    hip(
        "embed decode",
        gpu.inkling2_embed_qt44_rows(&arena.packed, &arena.emb, n, e),
    )?;
    hip(
        "embed norm",
        gpu.rmsnorm_batched(
            &arena.emb,
            &gw.embed_norm,
            &arena.x[0],
            n,
            e,
            cfg.rms_norm_eps,
        ),
    )?;
    let mut fs = arena
        .fs
        .try_borrow_mut()
        .map_err(|_| "inkling2 window: arena scratch already in use".to_string())?;
    let all = WindowSites {
        dense: true,
        experts: true,
        head: true,
    };
    for d in &arena.schedule.visits {
        let vi = d.visit as usize;
        for c in &d.before {
            dup_into(gpu, arena.slot(c.src), arena.slot(c.dst), ne)?;
        }
        // Tap seam: the stream entering a tap visit (after the visit's bank copies).
        if let Some(t) = taps {
            if let Some(slot) = TAP_VISITS[..3].iter().position(|&v| v == vi) {
                tap_copy(gpu, &arena.x[d.x_in as usize], t, 0, n, e, slot)?;
            }
        }
        let wctx = WindowCtx {
            sites: all,
            dense: arena.dense,
            pos: alias(&arena.pos),
            journal: Some(*journal),
            head: WindowHead::None,
            frozen: Some(FrozenWin {
                split_cap: usize::from(bucket.split_cap[vi]),
                visit_out: &arena.x[d.x_out as usize],
                push_dst: d.push.map(|i| &arena.cur[i as usize]),
                q8_rows: &arena.q8_rows,
                lse: &arena.lse,
                oacc: &arena.oacc,
            }),
        };
        let msgs: Option<Msgs<'_>> = match (d.core_i, d.prev) {
            (Some(i), Some((skip, len))) => {
                let ctrls = gw.layers[d.phys as usize]
                    .controllers
                    .as_ref()
                    .ok_or_else(|| {
                        format!("inkling2 window: core layer {} missing controllers", d.phys)
                    })?;
                Some((
                    &arena.prev[skip as usize..len as usize],
                    &arena.prev_out,
                    &gw.cross_pass[i as usize],
                    ctrls,
                ))
            }
            _ => None,
        };
        fs.ar.rewind();
        let ctx = BlockCtx {
            cfg,
            gw,
            scratch: &arena.scratch,
            mode: PrefillMode::BLOCKED,
            routes,
            rows: n,
            p: 0,
            row_maps: None,
            frozen: None,
            taps: None,
            win: Some(&wctx),
            lanes: None,
            lane_win: None,
            device_head: None,
        };
        let mut g = Gs::Frozen(gs);
        visit_body(
            gpu,
            &ctx,
            &gw.layers[d.phys as usize],
            &arena.x[d.x_in as usize],
            &arena.cur[..d.blocks_len as usize],
            vi,
            d.phys as usize,
            msgs,
            &mut g,
            &mut fs.ar,
        )?;
    }
    head_body(gpu, cfg, gw, arena, taps)
}

/// Final mix and norm, the LM head over the padded stride and the device softcap, into the
/// arena's resident logits; the fourth tap is the same normalized hidden the head consumes.
fn head_body(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    arena: &WindowArena8,
    taps: Option<&GpuTensor>,
) -> Result<(), String> {
    let n = WINDOW_ROWS;
    let e = cfg.n_embd;
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 window: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    let hip = |what: &str, r: Result<(), hip_bridge::HipError>| {
        r.map_err(|er| format!("inkling2 window: {what}: {er:?}"))
    };
    let n_cur = arena.schedule.n_cur as usize;
    let mut states = Vec::with_capacity(n_cur + 1);
    for b in arena.cur[..n_cur]
        .iter()
        .chain(std::iter::once(&arena.x[arena.schedule.x_final as usize]))
    {
        states.push(view(b, 0, &[n, e])?);
    }
    let refs: Vec<&GpuTensor> = states.iter().collect();
    head_hidden(gpu, cfg, gw, &refs, &arena.hidden, n)?;
    if let Some(t) = taps {
        tap_copy(gpu, &arena.hidden, t, 0, n, e, 3)?;
    }
    let vocab = cfg.vocab_size;
    let wt = &gw.unembed;
    let lg = view(arena.head.logits_tensor(), 0, &[n * vocab])?;
    hip(
        "window head rotate",
        hipfire_runtime::llama::rotate_x_mq_batched_for(
            gpu,
            wt,
            &arena.hidden,
            &arena.head_rot,
            wt.k,
            n,
        ),
    )?;
    gpu.scratch
        .invalidate_x_caches_for(arena.head_rot.buf.as_ptr());
    mq4_tile(gpu, arena.dense, &[(wt, &lg)], &arena.head_rot, wt.k, n)?;
    if !head_faults::is(head_faults::NO_SOFTCAP) {
        hip(
            "softcap",
            gpu.logit_softcap_f32(&lg, n * vocab, cfg.softcap),
        )?;
    }
    if head_faults::is(head_faults::DOUBLE_SOFTCAP) {
        hip(
            "softcap",
            gpu.logit_softcap_f32(&lg, n * vocab, cfg.softcap),
        )?;
    }
    Ok(())
}

/// The greedy postlude of a window: one strided argmax over `[0, Vreal)` of each row of the
/// arena's resident logits into its picks (the law of `llama::argmax`). Outside the body: a
/// sampled window never runs it.
pub fn window_picks_postlude(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    arena: &WindowArena8,
) -> Result<(), String> {
    if head_faults::is(head_faults::ARGMAX_SKIPPED) {
        return Ok(());
    }
    let vreal = if head_faults::is(head_faults::ARGMAX_READS_PAD) {
        cfg.vocab_size
    } else {
        cfg.unpadded_vocab_size
    };
    super::window_argmax_strided(
        gpu,
        arena.head.logits_tensor(),
        arena.head.picks_tensor(),
        WINDOW_ROWS,
        vreal,
        cfg.vocab_size,
    )
}

/// Test seam of the head's decoy faults (`head_faults::TAIL_DECOY`, `ARGMAX_READS_PAD`): the
/// eager head plants a huge finite value in the first padded-tail entry of every resident row
/// after its softcap, so a correct argmax and row read never see it and a faulty one does.
/// This is the same plant, after the frozen body. Nothing in a product path sets the fault;
/// without it this issues no transfer.
pub fn plant_head_decoys(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    arena: &WindowArena8,
) -> Result<(), String> {
    if !(head_faults::is(head_faults::TAIL_DECOY) || head_faults::is(head_faults::ARGMAX_READS_PAD))
        || cfg.vocab_size <= cfg.unpadded_vocab_size
    {
        return Ok(());
    }
    let decoy = 1.0e30f32.to_ne_bytes();
    for i in 0..WINDOW_ROWS {
        let at = arena
            .head
            .logits_tensor()
            .buf
            .byte_view((i * cfg.vocab_size + cfg.unpadded_vocab_size) * 4, 4);
        gpu.memcpy_htod_auto(&at, &decoy)
            .map_err(|e| format!("inkling2 window: plant tail decoy: {e:?}"))?;
    }
    Ok(())
}
