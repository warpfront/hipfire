// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.
//
// TODO(F28): `attention_dflash_*` GPU method names conflate the DFlash
// spec-decode project with the generic tiled online-softmax algorithm.
// The "DFlash" in `attention_dflash_f32` / `attention_dflash_wmma_f32`
// is the algorithm family (DFlash = Densely-packed Flash), not the
// spec-decode path. A future rename (e.g. `attention_tiled_f32`) would
// resolve the ambiguity. Low priority — no functional impact.
use crate::context::DispatchCtx;
use crate::tables::KernelRegistry;
use crate::traits::KernelFamily;
use crate::types::*;
use hip_bridge::DeviceBuffer;
use rdna_compute::attention::GFX12_QUERY16_MAX_CTX;
use rdna_compute::fa_prefill_pm::FaPrefillKvCodec;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Row addressing of a multi-sequence attention: lane epochs and verify
/// blocks (HIPF-941). Row `r` writes and attends slot `row_slot[r]` at its own
/// position `positions[r]`; several rows of one slot form a verify block.
#[derive(Clone, Copy)]
pub struct AttnSlots<'a> {
    /// `[n_slots]` `rdna_compute::kv_slots::KvSlotDesc`. A slot's K and V rows
    /// start `legacy_k_base` / `legacy_v_base` bytes into `k_cache` / `v_cache`.
    /// The bf16 and fp8 writers write V at `legacy_k_base`, so descriptors of
    /// those tiers keep the two bases equal. Descriptor contents and row-slot
    /// indices are producer invariants; host preflight checks their byte extents
    /// without reading device memory.
    pub slot_descs: &'a GpuTensor,
    /// `[batch_size]` i32 slot index of each row. Each value must name a
    /// descriptor supplied by the producer.
    pub row_slot: &'a GpuTensor,
}

pub struct AttnParams<'a> {
    pub q: &'a GpuTensor,
    pub k: &'a GpuTensor,
    pub v: &'a GpuTensor,
    pub k_cache: &'a GpuTensor,
    pub v_cache: &'a GpuTensor,
    /// TODO(ship 3.1b): llama HFQ8/INT8 attend scales
    pub k_scales: Option<&'a GpuTensor>,
    /// TODO(ship 3.1b): llama HFQ8/INT8 attend scales
    pub v_scales: Option<&'a GpuTensor>,
    // ── Position (dual-type coexistence per D4/F8) ──
    /// Single-token position buffer. Used when `batch_size == 1` and
    /// `positions` is `None` (decode). Ignored otherwise.
    pub pos_buf: &'a DeviceBuffer,
    /// 0-based physical position index. `dispatch_*` internally computes
    /// `seq_len = pos + 1`. Callers MUST pass `pos`, never `pos + 1`.
    /// Used only for single-token (`batch_size == 1`).
    pub pos: usize,
    /// Batched position tensor `[n]` i32. A batched caller passes it for every
    /// chunk; a one-row chunk reads its position from element 0 instead of
    /// `pos_buf`, which only decode uploads. `None` for decode.
    pub positions: Option<&'a GpuTensor>,
    // ── Dimensions ──
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Maximum KV cache capacity (= max_seq for batched kernels).
    pub physical_cap: usize,
    /// Batch size. REQUIRED: `1` for decode/per-token, `>1` for batched prefill.
    pub batch_size: usize,
    /// Batched attend loop bound (= start_pos + n). `0` when `batch_size == 1`.
    pub max_ctx_len: usize,
    // ── Flash attention scratch ──
    pub flash_partials: Option<&'a GpuTensor>,
    pub givens_cos: Option<&'a GpuTensor>,
    pub givens_sin: Option<&'a GpuTensor>,
    // ── Tree-verify (spec-decode) ──
    /// `[n×n]` additive bias matrix. `Some` → tree-verify, `None` → causal.
    pub tree_bias: Option<&'a GpuTensor>,
    /// Tree window start (0 for plain causal).
    pub block_start: usize,
    /// Tree window cols (0 for plain causal).
    pub block_cols: usize,
    /// Optional Qwen output gate. When present on the narrow Q8 single-token
    /// path, the family pairs the K/V writes and applies the gate plus MQ
    /// rotation in the flash-reduce epilogue. On the batched gfx1201
    /// native-fp8 Raw-Q (Q-resident v2 q8) path it is the Q/gate projection
    /// rows, and with `output_awq_scale` it selects the A4 epilogue twin,
    /// which writes the out-projection's A4 slab to a Raw `output`. All
    /// other callers leave this `None`.
    pub output_gate: Option<&'a GpuTensor>,
    /// AWQ scale for the WO projection following this attention output. Some
    /// with output_gate None is a dispatch error; (Some gate, Some scale)
    /// routes to the AWQ producer fusion, (Some, None) to the existing
    /// non-AWQ producer fusion, (None, None) to the normal reducer. All
    /// non-Qwen constructors supply None.
    pub output_awq_scale: Option<&'a GpuTensor>,
    pub output: &'a GpuTensor,
    /// `Some`: the rows address independent sequences through slot
    /// descriptors ([`AttnSlots`]) on the descriptor-aware batched kernels of
    /// the plan's tier, for any row count. It needs `positions`,
    /// `flash_partials` and `max_ctx_len` >= every `positions[r] + 1`.
    /// `None`: one sequence in `k_cache` / `v_cache`.
    pub slots: Option<AttnSlots<'a>>,
}

impl<'a> AttnParams<'a> {
    /// Returns the batched positions tensor. `batch_size > 1`, except for the
    /// one-row call of an ordinary prefill, which takes the batched kernels.
    pub fn positions(&self) -> &'a GpuTensor {
        self.positions
            .expect("positions required for a batched attend")
    }

    /// `self` with a one-row batched call's position read from `positions`:
    /// the single-token kernels read `pos_buf`, and a prefill chunk never
    /// uploads that decode scratch (stale slot, or a fault before any decode).
    fn with_row_position(&self) -> AttnParams<'a> {
        let pos_buf = match self.positions {
            Some(positions) if self.batch_size == 1 => &positions.buf,
            _ => self.pos_buf,
        };
        AttnParams { pos_buf, ..*self }
    }
}

fn validate_attention_geometry(io: &AttnParams<'_>) -> Result<(), DispatchError> {
    if io.batch_size == 0
        || io.n_heads == 0
        || io.n_kv_heads == 0
        || !io.n_heads.is_multiple_of(io.n_kv_heads)
    {
        return Err(DispatchError::Hip(format!(
            "attention geometry batch={} heads={} kv_heads={}",
            io.batch_size, io.n_heads, io.n_kv_heads
        )));
    }
    if io.head_dim == 0 || io.head_dim > 512 || !io.head_dim.is_multiple_of(32) {
        return Err(DispatchError::Hip(format!(
            "attention head_dim {} must be a positive multiple of 32 no greater than 512",
            io.head_dim
        )));
    }
    if io.physical_cap == 0 {
        return Err(DispatchError::Hip("attention physical_cap is zero".into()));
    }
    Ok(())
}

fn need_buffer_bytes(t: &GpuTensor, bytes: usize, what: &str) -> Result<(), DispatchError> {
    if t.buf.size() < bytes {
        return Err(DispatchError::Hip(format!(
            "{what} buffer holds {} bytes, needs {bytes}",
            t.buf.size()
        )));
    }
    Ok(())
}

impl AttnSlots<'_> {
    pub(crate) fn validate_indices(
        &self,
        positions: &GpuTensor,
        rows: usize,
    ) -> Result<(), DispatchError> {
        let bytes = rows
            .checked_mul(4)
            .ok_or_else(|| DispatchError::Hip("slot index byte extent overflows".into()))?;
        need_buffer_bytes(positions, bytes, "slot positions")?;
        need_buffer_bytes(self.row_slot, bytes, "row slots")?;
        need_buffer_bytes(
            self.slot_descs,
            std::mem::size_of::<rdna_compute::kv_slots::KvSlotDesc>(),
            "slot descriptors",
        )
    }
}

pub(crate) fn validate_slot_flash_partials(
    partials: &GpuTensor,
    n_heads: usize,
    head_dim: usize,
    max_ctx_len: usize,
    tile_size: usize,
    op: &str,
) -> Result<(), DispatchError> {
    // The launcher chunks by numel() floats but always launches at least one row.
    let row = n_heads
        .checked_mul(max_ctx_len.div_ceil(tile_size))
        .and_then(|n| n.checked_mul(head_dim.checked_add(2)?))
        .ok_or_else(|| DispatchError::Hip(format!("{op}: slot partial extent overflows")))?;
    let elems = partials
        .shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| DispatchError::Hip(format!("{op}: partial element count overflows")))?;
    if elems < row || elems > partials.buf.size() / 4 {
        return Err(DispatchError::Hip(format!(
            "{op}: slot partials need {row} floats, got {elems} in {} bytes",
            partials.buf.size()
        )));
    }
    Ok(())
}

#[inline]
fn is_contiguous_prefill_prefix(pos: usize, batch_size: usize, max_ctx_len: usize) -> bool {
    pos.checked_add(batch_size) == Some(max_ctx_len)
}

/// Pure admission inputs for the H16 native-FP8 Raw-Q (Q-resident v2) route.
///
/// Boring primitives/booleans only, so CPU tests exercise this exact core
/// without a device. The thin `native_fp8q_h16_io_admitted` wrapper below wires
/// `Gpu`/plan/`AttnParams` fields here exactly once; both the `run_attention`
/// Raw-Q pregate (before the KV write) and the H16 Raw branch of the attend
/// path call that wrapper, so entry and attend-only can never drift apart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NativeFp8QAdmission {
    /// `plan.attend_key == AttnFp8E4m3KvBatchedMasked`.
    attend_native: bool,
    /// `plan.write_key == KvWriteFp8E4m3Batched`.
    write_native: bool,
    /// `gpu.arch == "gfx1201"`.
    arch_gfx1201: bool,
    /// `gpu.flags.gfx12_fa2_prefill`.
    fa2_prefill: bool,
    /// `gpu.flags.gfx12_fa_prep_fp8q` (the actual private H16 producer flag).
    prep_fp8q: bool,
    /// `gpu.flags.attn_qresident`.
    qresident: bool,
    /// `gpu.flags.attn_qresident_v2`.
    qresident_v2: bool,
    /// `plan.v_mode_bits == 8`.
    v_mode_8: bool,
    /// `plan.window <= 0` (full causal).
    full_window: bool,
    /// `!plan.uses_givens`.
    no_givens: bool,
    /// `io.q.dtype == DType::Raw`.
    q_raw: bool,
    /// `io.output.dtype == DType::F32` (no Raw A4-epilogue output here).
    out_f32: bool,
    /// `io.output_gate.is_none()`.
    no_gate: bool,
    /// `io.output_awq_scale.is_none()`.
    no_awq: bool,
    /// `io.tree_bias.is_none()`.
    no_tree: bool,
    /// `io.block_cols == 0`.
    no_block: bool,
    /// `!ctx.verify_tile_attend` (VERIFY stays rejected).
    no_verify_tile: bool,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    batch_size: usize,
    pos: usize,
    max_ctx_len: usize,
    physical_cap: usize,
    /// Logical `io.q` elements (the producer builds Raw `[bytes]`).
    q_numel: usize,
    /// `io.q` buffer bytes.
    q_buf_bytes: usize,
    /// Logical `io.output` elements.
    out_numel: usize,
}

/// ONE authoritative H16 native-FP8 Raw-Q admission: true-prefill rows
/// `2..=32768` (AR1/single-row decode stays excluded) with general tails (no
/// whole-512 criterion — that stays H24-only), context `2..=262144`, checked
/// `pos + batch == max_ctx` within the physical cap, and the checked two-plane
/// QP extent `batch * heads * (D + 4)` (codes then F32 scales). The Raw view's
/// logical extent must equal that total exactly — so a PM Raw Q16 can never be
/// reinterpreted as QP — with buffer bytes covering it and F32 output covering
/// `batch * heads * D`.
#[inline]
fn native_fp8q_h16_admitted(admission: &NativeFp8QAdmission) -> bool {
    let a = *admission;
    a.attend_native
        && a.write_native
        && a.arch_gfx1201
        && a.fa2_prefill
        && a.prep_fp8q
        && a.qresident
        && a.qresident_v2
        && a.v_mode_8
        && a.full_window
        && a.no_givens
        && a.q_raw
        && a.out_f32
        && a.no_gate
        && a.no_awq
        && a.no_tree
        && a.no_block
        && a.no_verify_tile
        && (a.n_heads, a.n_kv_heads, a.head_dim) == (16, 2, 256)
        && (2..=32768).contains(&a.batch_size)
        && (2..=262_144).contains(&a.max_ctx_len)
        && a.pos.checked_add(a.batch_size) == Some(a.max_ctx_len)
        && a.max_ctx_len <= a.physical_cap
        && a.batch_size
            .checked_mul(a.n_heads)
            .and_then(|codes| {
                a.head_dim
                    .checked_add(4)
                    .and_then(|row| codes.checked_mul(row))
            })
            .is_some_and(|extent| a.q_numel == extent && a.q_buf_bytes >= extent)
        && a.batch_size
            .checked_mul(a.n_heads)
            .and_then(|rows| rows.checked_mul(a.head_dim))
            .is_some_and(|need| a.out_numel >= need)
}

/// Thin context wrapper wiring `Gpu`/plan/`AttnParams` into
/// `native_fp8q_h16_admitted` exactly once. No criteria live here — only field
/// mapping — so the pregate and the attend branch share one contract.
#[inline]
fn native_fp8q_h16_io_admitted(
    ctx: &DispatchCtx,
    gpu: &Gpu,
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams,
) -> bool {
    native_fp8q_h16_admitted(&NativeFp8QAdmission {
        attend_native: plan.attend_key == KernelKey::AttnFp8E4m3KvBatchedMasked,
        write_native: plan.write_key == KernelKey::KvWriteFp8E4m3Batched,
        arch_gfx1201: gpu.arch == "gfx1201",
        fa2_prefill: gpu.flags.gfx12_fa2_prefill,
        prep_fp8q: gpu.flags.gfx12_fa_prep_fp8q,
        qresident: gpu.flags.attn_qresident,
        qresident_v2: gpu.flags.attn_qresident_v2,
        v_mode_8: plan.v_mode_bits == 8,
        full_window: plan.window <= 0,
        no_givens: !plan.uses_givens,
        q_raw: io.q.dtype == DType::Raw,
        out_f32: io.output.dtype == DType::F32,
        no_gate: io.output_gate.is_none(),
        no_awq: io.output_awq_scale.is_none(),
        no_tree: io.tree_bias.is_none(),
        no_block: io.block_cols == 0,
        no_verify_tile: !ctx.verify_tile_attend,
        n_heads: io.n_heads,
        n_kv_heads: io.n_kv_heads,
        head_dim: io.head_dim,
        batch_size: io.batch_size,
        pos: io.pos,
        max_ctx_len: io.max_ctx_len,
        physical_cap: io.physical_cap,
        q_numel: io.q.numel(),
        q_buf_bytes: io.q.buf.size(),
        out_numel: io.output.numel(),
    })
}

#[inline]
fn native_asym4_wmma_eligible(
    batch_size: usize,
    partials_numel: usize,
    n_heads: usize,
    max_ctx_len: usize,
    head_dim: usize,
    tile_size: usize,
) -> bool {
    const BLOCK_M: usize = 16;
    if batch_size < BLOCK_M || batch_size % BLOCK_M != 0 || tile_size == 0 {
        return false;
    }
    let max_tiles = max_ctx_len.div_ceil(tile_size);
    n_heads
        .checked_mul(max_tiles)
        .and_then(|n| n.checked_mul(2 + head_dim))
        .and_then(|n| n.checked_mul(BLOCK_M))
        .is_some_and(|required| partials_numel >= required)
}

/// Model- and policy-owned inputs for the exact-gfx1100 split-KV verifier.
///
/// This predicate lives in the dispatch layer so declarative Qwen programs and
/// the current arch adapter share one fail-closed route contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gfx1100SplitVerifyModel<'a> {
    pub arch: &'a str,
    pub verify_attn: bool,
    pub split_verify: bool,
    pub num_experts: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Resolved `HIPFIRE_FA_PERTOKEN_MIN_CTX`; `None` disables the route.
    pub resolved_min_ctx: Option<usize>,
}

/// Full runtime inputs for the exact-gfx1100 split-KV verifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gfx1100SplitVerifyRoute<'a> {
    pub model: Gfx1100SplitVerifyModel<'a>,
    /// Both K and V use exact plain Q8, not merely a Q8 K cache.
    pub quant_q8: bool,
    /// The KV cache is a VMM owner. The route is admitted on VMM KV only;
    /// a legacy cache is refused, never served by this route.
    pub kv_vmm: bool,
    pub batch_size: usize,
    pub logical_ctx_len: usize,
    pub flash_partials_numel: usize,
}

/// Return the effective split-verifier crossover when the model/policy
/// envelope is admitted. Developer overrides below the measured crossover are
/// clamped so capture cannot arm a pre-crossover split-only tape.
pub fn gfx1100_split_verify_min_ctx(model: &Gfx1100SplitVerifyModel<'_>) -> Option<usize> {
    (model.arch == "gfx1100"
        && model.verify_attn
        && model.split_verify
        && model.num_experts == 0
        && model.n_heads == 24
        && model.n_kv_heads == 4
        && model.head_dim == 256)
        .then(|| model.resolved_min_ctx.map(|threshold| threshold.max(4_096)))
        .flatten()
}

/// Exact product admission for the gfx1100 Q8 FA2 split-KV verifier.
pub fn gfx1100_split_verify_admitted(route: &Gfx1100SplitVerifyRoute<'_>) -> bool {
    route.quant_q8
        && route.kv_vmm
        && (4..=32).contains(&route.batch_size)
        && rdna_compute::attention::gfx1100_q8_fa2_split_partials_len(
            route.batch_size,
            route.model.n_heads,
            route.model.head_dim,
        )
        .is_some_and(|need| route.flash_partials_numel >= need)
        && gfx1100_split_verify_min_ctx(&route.model)
            .is_some_and(|threshold| route.logical_ctx_len > threshold)
}

pub struct AttentionFamily {
    registry: KernelRegistry,
}

impl AttentionFamily {
    pub fn new() -> Self {
        let mut registry = KernelRegistry::new();
        super::super::tables::attention_table::populate(&mut registry);
        registry
            .validate()
            .expect("attention kernel table has empty entries");
        Self { registry }
    }

    pub fn registry(&self) -> &KernelRegistry {
        &self.registry
    }

    pub fn resolve(
        &self,
        key: KernelKey,
        ctx: &DispatchCtx,
        shape: Option<&ShapeInfo>,
    ) -> Result<&KernelVariant, DispatchError> {
        self.registry.resolve(key, ctx, shape)
    }

    /// Paired write-then-attend entry point (Phase 0.3). Takes a `KvTierPlan`
    /// carrying both the write key and attend key derived from the same
    /// `KvTierInputs`. Enforces the tier-match debug_assert before dispatch.
    /// Threads `ShapeInfo` derived from `plan.batch_size` into `resolve()`
    /// so that `BatchGt(1)`/`BatchEq(1)` shape gates actually fire.
    pub fn run_attention(
        &self,
        ctx: &DispatchCtx,
        gpu: &mut Gpu,
        plan: &crate::families::kv_tier::KvTierPlan,
        io: &AttnParams,
    ) -> Result<(), DispatchError> {
        let io = &io.with_row_position();
        let shape = ShapeInfo {
            batch_size: plan.batch_size,
            head_dim: io.head_dim,
            // seq_len: pos+1 for single-token, max_ctx_len for batched.
            // No predicate currently gates on m, but populate correctly
            // so future MLt/Ge predicates don't silently evaluate vs 0.
            m: if plan.batch_size > 1 {
                io.max_ctx_len
            } else {
                io.pos + 1
            },
            is_tree: io.tree_bias.is_some(),
        };
        self.resolve(plan.write_key, ctx, Some(&shape))?; // arch-gate check
        if let Some(slots) = io.slots {
            self.resolve(plan.attend_key, ctx, Some(&shape))?;
            return slot_attend(gpu, plan, io, slots, true);
        }
        if io.q.dtype == DType::Raw
            && !((plan.attend_key == KernelKey::AttnFp8E4m3KvBatchedMasked
                && gpu.arch == "gfx1201"
                && gpu.flags.attn_qresident
                && gpu.flags.attn_qresident_v2
                && io.n_heads == 24
                && io.n_kv_heads == 4
                && io.head_dim == 256
                && (64..=32768).contains(&io.batch_size)
                && (io.batch_size <= 512 || io.batch_size % 512 == 0)
                && (64..=262_144).contains(&io.max_ctx_len)
                && io.tree_bias.is_none())
                || native_fp8q_h16_io_admitted(ctx, gpu, plan, io))
        {
            return Err(DispatchError::Hip(
                "Raw Q requires gfx1201 native-fp8 Q-resident v2 attention".into(),
            ));
        }
        dispatch_kv_write(gpu, plan.write_key, plan, io).map_err(|error| {
            DispatchError::Hip(format!(
                "KV write {:?} for {:?} at pos={} cap={}: {error}",
                plan.write_key, plan.attend_key, io.pos, io.physical_cap
            ))
        })?;
        self.run_attend_only(ctx, gpu, plan, io)
    }

    /// Attend-only twin of [`Self::run_attention`]: identical `ShapeInfo`
    /// derivation and attend dispatch, but the KV-cache write is SKIPPED.
    /// Used by the gfx1100 FA-prep KV-fold path, where the write already
    /// happened as an epilogue of the prep kernel, and by Gemma 4 KV-shared
    /// layers and draft heads, which read another layer's cache. The caller
    /// is responsible for guaranteeing the write actually ran (right cache
    /// layout, right position) before calling this.
    pub fn run_attend_only(
        &self,
        ctx: &DispatchCtx,
        gpu: &mut Gpu,
        plan: &crate::families::kv_tier::KvTierPlan,
        io: &AttnParams,
    ) -> Result<(), DispatchError> {
        let io = &io.with_row_position();
        let shape = ShapeInfo {
            batch_size: plan.batch_size,
            head_dim: io.head_dim,
            m: if plan.batch_size > 1 {
                io.max_ctx_len
            } else {
                io.pos + 1
            },
            is_tree: io.tree_bias.is_some(),
        };
        let attend_var = self.resolve(plan.attend_key, ctx, Some(&shape))?;
        if let Some(slots) = io.slots {
            return slot_attend(gpu, plan, io, slots, false).map_err(|error| {
                DispatchError::Hip(format!("slot attention {:?}: {error}", plan.attend_key))
            });
        }
        dispatch_attend(ctx, gpu, plan.attend_key, attend_var.tile, plan, io).map_err(|error| {
            DispatchError::Hip(format!("attention {:?}: {error}", plan.attend_key))
        })
    }

    /// Full-attention entry point (no KV cache — vision / DFlash cross-attention).
    /// Resolves under the given key (AttnFullF16 / AttnFullF32 / causal variants)
    /// and dispatches on the resolved variant's `tile`. The caller is responsible
    /// for ensuring K/V dtype matches the key (F16 for AttnFullF16*, F32 for
    /// AttnFullF32*).
    pub fn run_full_attention(
        &self,
        ctx: &DispatchCtx,
        gpu: &mut Gpu,
        io: &FullAttnParams,
    ) -> Result<(), DispatchError> {
        let shape = ShapeInfo {
            // For vision: batch = n_patches, m = seq_len. For DFlash: batch = n, m = seq_len.
            batch_size: io.n,
            head_dim: io.head_dim,
            m: io.seq_len,
            is_tree: false,
        };
        let variant = self.resolve(io.key, ctx, Some(&shape))?;
        dispatch_full_attention(gpu, io.key, variant.tile, io)
    }

    /// [`Self::run_full_attention`] on one registered `tile` of `io.key`
    /// instead of the best admitted one: a caller whose numerics contract is
    /// a specific kernel (the DFlash drafters' scalar tile) pins it here.
    pub fn run_full_attention_on(
        &self,
        ctx: &DispatchCtx,
        gpu: &mut Gpu,
        io: &FullAttnParams,
        tile: TileImpl,
    ) -> Result<(), DispatchError> {
        let registered = self
            .registry
            .variants_for(io.key)
            .iter()
            .any(|v| v.tile == tile && v.arch_required.eval_arch(ctx));
        if !registered {
            return Err(DispatchError::Hip(format!(
                "attention {:?}: tile {tile:?} is not admitted on this arch",
                io.key
            )));
        }
        dispatch_full_attention(gpu, io.key, tile, io)
    }
}

/// Parameters for full-attention (no KV cache). Used by dots-ocr vision
/// attention and DFlash draft-decoder cross-attention.
pub struct FullAttnParams<'a> {
    /// Determines K/V dtype and causal/non-causal mode:
    /// - AttnFullF16: F16 K/V, non-causal
    /// - AttnFullF32: F32 K/V, non-causal
    /// - AttnFullF16Causal: F16 K/V, causal
    /// - AttnFullF32Causal: F32 K/V, causal
    pub key: KernelKey,
    pub q: &'a GpuTensor,
    /// K tensor. dtype must match key: F16 for AttnFullF16*, F32 for AttnFullF32*.
    pub k: &'a GpuTensor,
    /// V tensor. Same dtype constraint as k.
    pub v: &'a GpuTensor,
    pub out: &'a GpuTensor,
    /// Number of query rows (n_patches for vision, n for DFlash).
    pub n: usize,
    /// Sequence length (= n for self-attention).
    pub seq_len: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl KernelFamily for AttentionFamily {
    fn name(&self) -> &'static str {
        "attention"
    }
}

// ── Full attention dispatch (no KV cache — vision / DFlash) ──

fn dispatch_full_attention(
    gpu: &mut Gpu,
    key: KernelKey,
    tile: TileImpl,
    io: &FullAttnParams,
) -> Result<(), DispatchError> {
    use KernelKey::*;
    match tile {
        // ── Non-causal, F16 K/V ──
        TileImpl::DflashV5 | TileImpl::DflashV5Gfx12 => {
            debug_assert_eq!(key, AttnFullF16);
            hip!(gpu.attention_dflash_wmma_m64_n32_f16kv_v5_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        TileImpl::DflashN128 => {
            debug_assert_eq!(key, AttnFullF16);
            hip!(gpu.attention_dflash_wmma_n128_f16kv_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        // ── Non-causal, F32 K/V ──
        TileImpl::DflashN64 => {
            debug_assert_eq!(key, AttnFullF32);
            // gfx1151: key-split twin (the N64 grid is one 2-wave workgroup
            // per head there, ~5x slower at a 2K context).
            if hip!(gpu.try_attention_dflash_wmma_kvsplit(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))? {
                return Ok(());
            }
            hip!(gpu.attention_dflash_wmma_n64_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        TileImpl::DflashM32 => {
            debug_assert_eq!(key, AttnFullF32);
            hip!(gpu.attention_dflash_wmma_m32_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        TileImpl::DflashWmmaF32 => {
            debug_assert_eq!(key, AttnFullF32);
            hip!(gpu.attention_dflash_wmma_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        TileImpl::DflashScalar => {
            debug_assert!(
                key == AttnFullF32,
                "DflashScalar only valid for AttnFullF32"
            );
            hip!(gpu.attention_dflash_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        // ── Causal, F16 K/V ──
        TileImpl::DflashV3Causal | TileImpl::DflashV3CausalGfx12 => {
            debug_assert_eq!(key, AttnFullF16Causal);
            hip!(gpu.attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32(
                io.q,
                io.k,
                io.v,
                io.out,
                io.n,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        // ── Causal, F32 K/V ──
        TileImpl::CausalScalar => {
            debug_assert_eq!(key, AttnFullF32Causal);
            hip!(gpu.attention_causal_batched(
                io.q,
                io.k,
                io.v,
                io.out,
                io.seq_len,
                io.n_heads,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            Ok(())
        }
        _ => Err(DispatchError::UnsupportedVariant {
            family: "attention/full",
            variant: "unhandled tile variant",
            arch: "",
            quant: "",
        }),
    }
}

// ── Slot addressing (HIPF-941) ─────────────────────────

/// KV tier of a slot launch: the tiers with descriptor-aware batched write
/// and attend kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotTier {
    Q8,
    Fp8,
    Bf16,
    Fwht2,
    Fwht3,
    Fwht4,
}

impl SlotTier {
    fn of(attend_key: KernelKey) -> Option<Self> {
        use KernelKey::*;
        Some(match attend_key {
            AttnFlashQ8_0
            | AttnQ8_0Kv
            | AttnFlashQ8_0Windowed
            | AttnQ8_0KvBatchedMasked
            | AttnQ8_0KvBatchedMaskedWindowed => Self::Q8,
            AttnFlashFp8E4m3 | AttnFp8E4m3Kv | AttnFp8E4m3KvBatchedMasked => Self::Fp8,
            AttnFlashBf16
            | AttnBf16Kv
            | AttnFlashBf16Windowed
            | AttnBf16KvBatchedMasked
            | AttnBf16KvBatchedMaskedWindowed => Self::Bf16,
            AttnFlashAsym2Fwht | AttnFlashAsym2FwhtBatched => Self::Fwht2,
            AttnFlashAsym3Fwht | AttnFlashAsym3FwhtBatchedMasked => Self::Fwht3,
            AttnFlashAsym4Fwht | AttnFlashAsym4FwhtBatchedMasked => Self::Fwht4,
            _ => return None,
        })
    }
}

/// The tier and the row positions of a slot launch. Refuses what the slot
/// kernels cannot express instead of a silent wrong attention.
fn slot_route<'a>(
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams<'a>,
) -> Result<(SlotTier, &'a GpuTensor), DispatchError> {
    let refuse = |why: &str| DispatchError::Hip(why.into());
    validate_attention_geometry(io)?;
    if plan.batch_size != io.batch_size {
        return Err(refuse("slot plan and parameters have different row counts"));
    }
    let tier = SlotTier::of(plan.attend_key)
        .ok_or_else(|| refuse("this KV tier has no descriptor-aware kernels"))?;
    if io.tree_bias.is_some() {
        return Err(refuse("tree verify has no slot addressing"));
    }
    if io.q.dtype == DType::Raw {
        return Err(refuse("Raw Q has no slot kernels"));
    }
    if io.output_gate.is_some() || io.output_awq_scale.is_some() {
        return Err(refuse(
            "slot attention does not support output_gate or output_awq_scale",
        ));
    }
    if matches!(tier, SlotTier::Fwht2 | SlotTier::Fwht3 | SlotTier::Fwht4) && plan.v_mode_bits != 8
    {
        return Err(refuse("the fwht slot writer stores V at Q8_0 only"));
    }
    // The fwht tiles hold 128-dim halves (fwht3: one 256-point rotation);
    // the fp8 writer and reader kernels pin a fixed 32 lanes x 8 dims per
    // head whatever head_dim says, so fp8 admits head_dim 256 only — the
    // same envelope the KV pool refuses anything else at allocation. The
    // launchers assert these envelopes, so refuse them here as errors.
    let hd_ok = match tier {
        SlotTier::Fwht3 => io.head_dim == 256,
        SlotTier::Fwht2 | SlotTier::Fwht4 => matches!(io.head_dim, 128 | 256),
        SlotTier::Fp8 => io.head_dim == 256,
        _ => true,
    };
    if !hd_ok {
        return Err(refuse("this KV tier has no slot kernel for this head_dim"));
    }
    if io.max_ctx_len == 0 || io.max_ctx_len > io.physical_cap {
        return Err(refuse(
            "slot max_ctx_len must be positive and no greater than physical_cap",
        ));
    }
    let positions = io
        .positions
        .ok_or_else(|| refuse("slot rows need per-row positions"))?;
    Ok((tier, positions))
}

pub(crate) fn validate_slot_f32(t: &GpuTensor, n: usize, name: &str) -> Result<(), DispatchError> {
    let bytes = n
        .checked_mul(4)
        .ok_or_else(|| DispatchError::Hip("slot byte extent overflows".into()))?;
    if t.dtype != DType::F32
        || !t
            .shape
            .iter()
            .try_fold(1usize, |v, &d| v.checked_mul(d))
            .is_some_and(|len| len >= n)
    {
        return Err(DispatchError::Hip(format!(
            "{name} needs {n} FP32 elements"
        )));
    }
    need_buffer_bytes(t, bytes, name)
}

/// Both slot entry points use float pointers, even when the cache is quantized.
/// Sandwich must check these buffers before the projections write them.
pub(crate) fn validate_slot_rows(
    io: &AttnParams<'_>,
    key: KernelKey,
    write_kv: bool,
) -> Result<(), DispatchError> {
    let extent = |heads: usize| {
        io.batch_size
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(io.head_dim))
            .ok_or_else(|| DispatchError::Hip("slot row extent overflows".into()))
    };
    let q = extent(io.n_heads)?;
    validate_slot_f32(io.q, q, "slot Q")?;
    validate_slot_f32(io.output, q, "slot output")?;
    if write_kv {
        let kv = extent(io.n_kv_heads)?;
        validate_slot_f32(io.k, kv, "slot K")?;
        validate_slot_f32(io.v, kv, "slot V")?;
    }
    let signs = match SlotTier::of(key) {
        Some(SlotTier::Fwht3) => 256,
        Some(SlotTier::Fwht2 | SlotTier::Fwht4) => 128,
        Some(SlotTier::Fp8) => {
            // Match the native launcher's one-row minimum before either write.
            let row = io
                .n_kv_heads
                .checked_mul(io.head_dim + 2)
                .ok_or_else(|| DispatchError::Hip("fp8 row extent overflows".into()))?;
            for (cache, name) in [(io.k_cache, "fp8 K"), (io.v_cache, "fp8 V")] {
                if !cache.buf.is_vmm_owner() {
                    need_buffer_bytes(cache, row, name)?;
                }
            }
            return Ok(());
        }
        _ => return Ok(()),
    };
    let (a, b) = fwht_signs(io)?;
    validate_slot_f32(a, signs, "slot FWHT signs1")?;
    validate_slot_f32(b, signs, "slot FWHT signs2")
}

fn validate_slot_buffers<'a>(
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams<'a>,
    slots: AttnSlots<'_>,
    tile_size: usize,
    write_kv: bool,
) -> Result<(SlotTier, &'a GpuTensor, &'a GpuTensor), DispatchError> {
    let (tier, positions) = slot_route(plan, io)?;
    validate_slot_rows(io, plan.attend_key, write_kv)?;
    slots.validate_indices(positions, io.batch_size)?;
    let partials = io
        .flash_partials
        .ok_or_else(|| DispatchError::Hip("slot rows need flash partials".into()))?;
    validate_slot_flash_partials(
        partials,
        io.n_heads,
        io.head_dim,
        io.max_ctx_len,
        tile_size,
        "slot attention",
    )?;
    Ok((tier, positions, partials))
}

/// The fwht sign tables (passed in the Givens slots of [`AttnParams`]).
fn fwht_signs<'a>(io: &AttnParams<'a>) -> Result<(&'a GpuTensor, &'a GpuTensor), DispatchError> {
    io.givens_cos
        .zip(io.givens_sin)
        .ok_or_else(|| DispatchError::Hip("fwht slot rows need the sign tables".into()))
}

/// K/V write of every row into its own slot at its own position.
fn slot_kv_write(
    gpu: &mut Gpu,
    tier: SlotTier,
    pos: &GpuTensor,
    io: &AttnParams,
    slots: AttnSlots,
) -> Result<(), DispatchError> {
    let (d, r) = (Some(slots.slot_descs), Some(slots.row_slot));
    let (kc, vc, k, v) = (io.k_cache, io.v_cache, io.k, io.v);
    let (nkv, hd, n) = (io.n_kv_heads, io.head_dim, io.batch_size);
    match tier {
        SlotTier::Q8 => {
            hip!(gpu.kv_cache_write_q8_0_batched_slots(kc, k, pos, nkv, hd, n, d, r, false))?;
            hip!(gpu.kv_cache_write_q8_0_batched_slots(vc, v, pos, nkv, hd, n, d, r, true))
        }
        SlotTier::Fp8 => {
            hip!(gpu.kv_cache_write_fp8_e4m3_batched_slots(kc, k, pos, nkv, hd, n, d, r))?;
            hip!(gpu.kv_cache_write_fp8_e4m3_batched_slots(vc, v, pos, nkv, hd, n, d, r))
        }
        SlotTier::Bf16 => {
            hip!(gpu.kv_cache_write_bf16_batched(kc, k, pos, nkv, hd, n, d, r))?;
            hip!(gpu.kv_cache_write_bf16_batched(vc, v, pos, nkv, hd, n, d, r))
        }
        SlotTier::Fwht2 => {
            let (s1, s2) = fwht_signs(io)?;
            hip!(gpu.kv_cache_write_fwht2_batched_slots(kc, vc, k, v, pos, s1, s2, nkv, hd, n, d, r))
        }
        SlotTier::Fwht3 => {
            let (s1, s2) = fwht_signs(io)?;
            hip!(gpu.kv_cache_write_fwht3_batched_slots(kc, vc, k, v, pos, s1, s2, nkv, hd, n, d, r))
        }
        SlotTier::Fwht4 => {
            let (s1, s2) = fwht_signs(io)?;
            hip!(gpu.kv_cache_write_fwht4_batched_slots(kc, vc, k, v, pos, s1, s2, nkv, hd, n, d, r))
        }
    }
}

/// Whether the HIPF-1793 row-exact Q8 slot route takes this attend. Opt-in
/// behind `HIPFIRE_Q8_SLOT_ROWS_EXACT=1` (default off: the batched slotted
/// pair keeps running). Requires the Q8 tier, no tree bias, no output gate,
/// F32 Q, per-row positions, flash partials, and a geometry the row-exact
/// pair admits (gfx1151, head_dim 128/256/512, not the gfx1151 GQA pair
/// shape). `io.physical_cap` is one slot's capacity, uniform across slots.
fn rows_exact_slot_route_enabled(
    gpu: &Gpu,
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams,
) -> bool {
    if hipfire_config::developer_var("HIPFIRE_Q8_SLOT_ROWS_EXACT").as_deref() != Ok("1") {
        return false;
    }
    if SlotTier::of(plan.attend_key) != Some(SlotTier::Q8) {
        return false;
    }
    if io.tree_bias.is_some() || io.output_gate.is_some() || io.output_awq_scale.is_some() {
        return false;
    }
    if io.q.dtype != DType::F32 || io.positions.is_none() || io.flash_partials.is_none() {
        return false;
    }
    gpu.attention_flash_q8_0_rows_exact_slots_admitted(
        io.n_heads,
        io.n_kv_heads,
        io.head_dim,
        io.batch_size,
        io.physical_cap,
        plan.window,
    )
}

/// The HIPF-1793 row-exact Q8 slot attend: each row writes its K/V row into
/// its own slot slab at the ring row (`pos % physical_cap` when
/// `plan.window > 0`, else `pos`) with the singleton writer's arithmetic,
/// then attends that slab with the singleton decode tile+reduce arithmetic
/// at its own position. Per-row outputs and committed KV are bitwise
/// identical to the singleton decode route on the same slab viewed as a
/// standalone cache of capacity `io.physical_cap`.
///
/// Unlike the batched slotted route, positions may exceed one slot's
/// capacity when `plan.window > 0` (the ring wrap); with `plan.window <= 0`
/// every `positions[r] + 1` must stay within `io.physical_cap`, as on the
/// singleton full-attention route. `io.max_ctx_len` bounds every
/// `positions[r] + 1` in both cases. The partials buffer must hold at least
/// one row of `n_heads * ceil(physical_cap / tile) * (2 + head_dim)` floats
/// with the tile `q8_flash_tile_size` resolves for this shape; the launcher
/// chunks the rows to fit it.
fn slot_attend_rows_exact(
    gpu: &mut Gpu,
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams,
    slots: AttnSlots,
    write_kv: bool,
) -> Result<(), DispatchError> {
    let refuse = |why: &str| DispatchError::Hip(why.into());
    validate_attention_geometry(io)?;
    if plan.batch_size != io.batch_size {
        return Err(refuse("slot plan and parameters have different row counts"));
    }
    if SlotTier::of(plan.attend_key) != Some(SlotTier::Q8) {
        return Err(refuse("the row-exact slot route takes the Q8 tier only"));
    }
    if io.tree_bias.is_some() {
        return Err(refuse("tree verify has no slot addressing"));
    }
    if io.q.dtype == DType::Raw {
        return Err(refuse("Raw Q has no slot kernels"));
    }
    if io.output_gate.is_some() || io.output_awq_scale.is_some() {
        return Err(refuse(
            "slot attention does not support output_gate or output_awq_scale",
        ));
    }
    if io.max_ctx_len == 0 {
        return Err(refuse("slot max_ctx_len must be positive"));
    }
    if plan.window <= 0 && io.max_ctx_len > io.physical_cap {
        return Err(refuse(
            "full-causal slot rows cannot wrap: max_ctx_len exceeds physical_cap",
        ));
    }
    let positions = io
        .positions
        .ok_or_else(|| refuse("slot rows need per-row positions"))?;
    let partials = io
        .flash_partials
        .ok_or_else(|| refuse("slot rows need flash partials"))?;
    validate_slot_rows(io, plan.attend_key, write_kv)?;
    slots.validate_indices(positions, io.batch_size)?;
    if write_kv {
        gpu.kv_cache_write_q8_0_ring_slots(
            io.k_cache,
            io.k,
            positions,
            io.n_kv_heads,
            io.head_dim,
            io.batch_size,
            slots.slot_descs,
            slots.row_slot,
            false,
            plan.window,
            io.physical_cap,
        )
        .map_err(|error| DispatchError::Hip(format!("row-exact slot K write: {error}")))?;
        gpu.kv_cache_write_q8_0_ring_slots(
            io.v_cache,
            io.v,
            positions,
            io.n_kv_heads,
            io.head_dim,
            io.batch_size,
            slots.slot_descs,
            slots.row_slot,
            true,
            plan.window,
            io.physical_cap,
        )
        .map_err(|error| DispatchError::Hip(format!("row-exact slot V write: {error}")))?;
    }
    gpu.attention_flash_q8_0_rows_exact_slots(
        io.q,
        io.k_cache,
        io.v_cache,
        io.output,
        positions,
        io.n_heads,
        io.n_kv_heads,
        io.head_dim,
        io.physical_cap,
        io.batch_size,
        partials,
        plan.window,
        slots.slot_descs,
        slots.row_slot,
    )
    .map_err(|error| DispatchError::Hip(format!("row-exact slot attend: {error}")))
}

/// Attention of every row over its own slot, causal through its own
/// position and windowed by `plan.window` on every tier: the flash tile of
/// the tier, for one row or many.
fn slot_attend(
    gpu: &mut Gpu,
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams,
    slots: AttnSlots,
    write_kv: bool,
) -> Result<(), DispatchError> {
    // HIPF-1793 row-exact Q8 slot route (opt-in, default off): reproduces the
    // singleton decode tile+reduce arithmetic per row over the row's own slot
    // slab, including the ring wrap past one slot's capacity on windowed
    // layers. The batched slotted pair below stays the default.
    if rows_exact_slot_route_enabled(gpu, plan, io) {
        return slot_attend_rows_exact(gpu, plan, io, slots, write_kv);
    }
    let (tier, pos, partials) =
        validate_slot_buffers(plan, io, slots, gpu.attn_tile_size(), write_kv)?;
    if write_kv {
        slot_kv_write(gpu, tier, pos, io, slots).map_err(|error| {
            DispatchError::Hip(format!(
                "slot KV write {:?} for {:?}: {error}",
                plan.write_key, plan.attend_key
            ))
        })?;
    }
    let (d, r) = (Some(slots.slot_descs), Some(slots.row_slot));
    let (q, kc, vc, out) = (io.q, io.k_cache, io.v_cache, io.output);
    let (nh, nkv, hd) = (io.n_heads, io.n_kv_heads, io.head_dim);
    let (cap, ctx, n, w) = (io.physical_cap, io.max_ctx_len, io.batch_size, plan.window);
    hip!(match tier {
        SlotTier::Q8 => gpu.attention_flash_q8_0_batched_masked_slots(
            q, kc, vc, out, pos, nh, nkv, hd, cap, ctx, n, partials, None, 0, 0, w, d, r,
        ),
        SlotTier::Fp8 => gpu.attention_flash_fp8_e4m3_batched_masked_slots(
            q, kc, vc, out, pos, nh, nkv, hd, cap, ctx, n, partials, None, 0, 0, w, d, r,
        ),
        SlotTier::Bf16 => gpu.attention_flash_bf16_batched_masked_windowed_slots(
            q, kc, vc, out, pos, nh, nkv, hd, cap, ctx, n, partials, None, 0, 0, w, d, r,
        ),
        SlotTier::Fwht2 => {
            let (s1, s2) = fwht_signs(io)?;
            gpu.attention_flash_fwht2_batched_slots(
                q, kc, vc, out, pos, s1, s2, nh, nkv, hd, cap, ctx, n, partials, w, d, r,
            )
        }
        SlotTier::Fwht3 => {
            let (s1, s2) = fwht_signs(io)?;
            gpu.attention_flash_fwht3_batched_masked_slots(
                q, kc, vc, out, pos, s1, s2, nh, nkv, hd, cap, ctx, n, partials, None, 0, 0, 8, w,
                d, r,
            )
        }
        SlotTier::Fwht4 => {
            let (s1, s2) = fwht_signs(io)?;
            gpu.attention_flash_fwht4_batched_masked_slots(
                q, kc, vc, out, pos, s1, s2, nh, nkv, hd, cap, ctx, n, partials, None, 0, 0, w, d,
                r,
            )
        }
    })
}

// ── KV Cache Write dispatch ────────────────────────────

fn dispatch_kv_write(
    gpu: &mut Gpu,
    key: KernelKey,
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams,
) -> Result<(), DispatchError> {
    match key {
        // ── Single-token (decode / per-token fallback) ──
        KernelKey::KvWriteF32 => {
            debug_assert_eq!(plan.batch_size, 1);
            let kv_dim = io.n_kv_heads * io.head_dim;
            hip!(gpu.kv_cache_write(io.k_cache, io.k, io.pos_buf, kv_dim))?;
            hip!(gpu.kv_cache_write(io.v_cache, io.v, io.pos_buf, kv_dim))
        }
        KernelKey::KvWriteQ8_0 => {
            debug_assert_eq!(plan.batch_size, 1);
            if plan.attend_key == KernelKey::AttnFlashQ8_0Windowed {
                hip!(gpu.kv_cache_write_q8_0_ring(
                    io.k_cache,
                    io.k,
                    io.pos_buf,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
                .map_err(|error| {
                    DispatchError::Hip(format!(
                        "Q8 ring K write at pos={} cap={}: {error}",
                        io.pos, io.physical_cap
                    ))
                })?;
                return hip!(gpu.kv_cache_write_q8_0_ring(
                    io.v_cache,
                    io.v,
                    io.pos_buf,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
                .map_err(|error| {
                    DispatchError::Hip(format!(
                        "Q8 ring V write at pos={} cap={}: {error}",
                        io.pos, io.physical_cap
                    ))
                });
            }
            if io.output_gate.is_some() {
                hip!(gpu.kv_cache_write_q8_0_pair(
                    io.k_cache,
                    io.v_cache,
                    io.k,
                    io.v,
                    io.pos_buf,
                    io.n_kv_heads,
                    io.head_dim,
                ))
            } else {
                hip!(gpu.kv_cache_write_q8_0(
                    io.k_cache,
                    io.k,
                    io.pos_buf,
                    io.n_kv_heads,
                    io.head_dim
                ))?;
                hip!(gpu.kv_cache_write_q8_0(
                    io.v_cache,
                    io.v,
                    io.pos_buf,
                    io.n_kv_heads,
                    io.head_dim,
                ))
            }
        }
        KernelKey::KvWriteFp8E4m3 => {
            debug_assert_eq!(plan.batch_size, 1);
            // Native fp8: two launches, K then V (same shape as the Q8
            // non-pair branch). No pair kernel, no ring variant: fp8 has no
            // sliding-window or fused-gate route.
            hip!(gpu.kv_cache_write_fp8_e4m3(
                io.k_cache,
                io.k,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim
            ))?;
            hip!(gpu.kv_cache_write_fp8_e4m3(
                io.v_cache,
                io.v,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim,
            ))
        }
        KernelKey::KvWriteBf16 => {
            debug_assert_eq!(plan.batch_size, 1);
            // Two launches, K then V — same shape as the Q8 non-pair branch.
            // There is no fused pair kernel for bf16: the write is pure
            // convert-and-store with no amax reduction, so fusing would save a
            // launch, not arithmetic.
            hip!(gpu.kv_cache_write_bf16(
                io.k_cache,
                io.k,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim
            ))?;
            hip!(gpu.kv_cache_write_bf16(io.v_cache, io.v, io.pos_buf, io.n_kv_heads, io.head_dim,))
        }
        KernelKey::KvWriteAsym4Fwht => {
            debug_assert_eq!(plan.batch_size, 1);
            let ct = io.givens_cos.unwrap();
            let st = io.givens_sin.unwrap();
            hip!(gpu.kv_cache_write_fwht4_fused(
                io.k_cache,
                io.v_cache,
                io.k,
                io.v,
                io.pos_buf,
                ct,
                st,
                io.n_kv_heads,
                io.head_dim,
                plan.v_mode_bits,
            ))
        }
        KernelKey::KvWriteAsym3Fwht => {
            debug_assert_eq!(plan.batch_size, 1);
            let ct = io.givens_cos.unwrap();
            let st = io.givens_sin.unwrap();
            hip!(gpu.kv_cache_write_fwht3_fused(
                io.k_cache,
                io.v_cache,
                io.k,
                io.v,
                io.pos_buf,
                ct,
                st,
                io.n_kv_heads,
                io.head_dim,
                plan.v_mode_bits,
            ))
        }
        KernelKey::KvWriteAsym2Fwht => {
            debug_assert_eq!(plan.batch_size, 1);
            let ct = io.givens_cos.unwrap();
            let st = io.givens_sin.unwrap();
            hip!(gpu.kv_cache_write_fwht2_fused(
                io.k_cache,
                io.v_cache,
                io.k,
                io.v,
                io.pos_buf,
                ct,
                st,
                io.n_kv_heads,
                io.head_dim,
                plan.v_mode_bits,
            ))
        }

        // ── Batched (prefill / tree-verify) ──
        KernelKey::KvWriteAsym4FwhtBatched => {
            let ct = io.givens_cos.unwrap();
            let st = io.givens_sin.unwrap();
            hip!(gpu.kv_cache_write_fwht4_batched(
                io.k_cache,
                io.v_cache,
                io.k,
                io.v,
                io.positions(),
                ct,
                st,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
                plan.v_mode_bits,
            ))
        }
        KernelKey::KvWriteAsym3FwhtBatched => {
            let ct = io.givens_cos.unwrap();
            let st = io.givens_sin.unwrap();
            hip!(gpu.kv_cache_write_fwht3_batched(
                io.k_cache,
                io.v_cache,
                io.k,
                io.v,
                io.positions(),
                ct,
                st,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
                plan.v_mode_bits,
            ))
        }
        KernelKey::KvWriteAsym2FwhtBatched => {
            let ct = io.givens_cos.unwrap();
            let st = io.givens_sin.unwrap();
            hip!(gpu.kv_cache_write_fwht2_batched(
                io.k_cache,
                io.v_cache,
                io.k,
                io.v,
                io.positions(),
                ct,
                st,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
                plan.v_mode_bits,
            ))
        }
        KernelKey::KvWriteQ8_0Batched => {
            // S6-fa-prep-q8-pair is built with the DeltaNet feature that owns
            // its rdna-compute launcher. Default dispatch builds retain the
            // established two-launch path.
            let pos = io.positions();
            #[cfg(feature = "deltanet")]
            if gpu.arch_caps.is_gfx1100() {
                return hip!(gpu.kv_cache_write_q8_0_pair_batched(
                    io.k_cache,
                    io.v_cache,
                    io.k,
                    io.v,
                    pos,
                    io.n_kv_heads,
                    io.head_dim,
                    io.batch_size,
                ));
            }
            hip!(gpu.kv_cache_write_q8_0_batched(
                io.k_cache,
                io.k,
                pos,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
            ))?;
            hip!(gpu.kv_cache_write_q8_0_batched(
                io.v_cache,
                io.v,
                pos,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
            ))
        }
        KernelKey::KvWriteFp8E4m3Batched => {
            // No gfx1100 pair fold, no slot descriptors: fp8 is contiguous,
            // single-GPU, noslots. The writer overwrites every code and scale
            // of each requested physical row before the paired attend reads.
            let pos = io.positions();
            hip!(gpu.kv_cache_write_fp8_e4m3_batched(
                io.k_cache,
                io.k,
                pos,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
            ))?;
            hip!(gpu.kv_cache_write_fp8_e4m3_batched(
                io.v_cache,
                io.v,
                pos,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
            ))
        }
        KernelKey::KvWriteBf16Batched => {
            // Called twice (K, then V), like the Q8 batched write. Legacy
            // single-slot addressing (no slot_descs/row_slot) — maple does not
            // use the multi-slot continuous-batching arena.
            let pos = io.positions();
            hip!(gpu.kv_cache_write_bf16_batched(
                io.k_cache,
                io.k,
                pos,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
                None,
                None,
            ))?;
            hip!(gpu.kv_cache_write_bf16_batched(
                io.v_cache,
                io.v,
                pos,
                io.n_kv_heads,
                io.head_dim,
                io.batch_size,
                None,
                None,
            ))
        }

        // ── Llama legacy (decode only, no batched variants) ──
        KernelKey::KvWriteHfq4 => {
            debug_assert_eq!(plan.batch_size, 1);
            hip!(gpu.kv_cache_write_hfq4(
                io.k_cache,
                io.k,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim,
            ))?;
            hip!(gpu.kv_cache_write_hfq4(io.v_cache, io.v, io.pos_buf, io.n_kv_heads, io.head_dim,))
        }
        KernelKey::KvWriteQ4 => {
            debug_assert_eq!(plan.batch_size, 1);
            hip!(gpu.kv_cache_write_q4(io.k_cache, io.k, io.pos_buf, io.n_kv_heads, io.head_dim,))?;
            hip!(gpu.kv_cache_write_q4(io.v_cache, io.v, io.pos_buf, io.n_kv_heads, io.head_dim,))
        }
        KernelKey::KvWriteInt8c => {
            debug_assert_eq!(plan.batch_size, 1);
            hip!(gpu.kv_cache_write_int8c_f16(
                io.k_cache,
                io.k,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim
            ))?;
            hip!(gpu.kv_cache_write_int8c_f16(
                io.v_cache,
                io.v,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim
            ))
        }
        KernelKey::KvWriteHfq8 => {
            debug_assert_eq!(plan.batch_size, 1);
            let ks = io.k_scales.expect("hfq8 KV write requires k_scales");
            let vs = io.v_scales.expect("hfq8 KV write requires v_scales");
            hip!(gpu.kv_cache_write_hfq8(
                io.k_cache,
                ks,
                io.k,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim
            ))?;
            hip!(gpu.kv_cache_write_hfq8(
                io.v_cache,
                vs,
                io.v,
                io.pos_buf,
                io.n_kv_heads,
                io.head_dim
            ))
        }

        _ => Err(DispatchError::UnsupportedVariant {
            family: "attention/kv_write",
            variant: "unhandled key — missing dispatch arm",
            arch: "",
            quant: "",
        }),
    }
}

// ── Attention dispatch ─────────────────────────────────

/// Default envelope for the gfx12 16-query Q8 WMMA prefill kernel.
///
/// R9700/ROCm 7.14, `nh=8,nkv=2,hd=256`, fresh-process medians after three
/// discarded warmups (five processes, eleven timed kernel iterations each):
///
/// - ctx 8K:  #554 M4 5.670 ms, query16 2.836 ms (1.999x)
/// - ctx 32K: #554 M4 21.524 ms, query16 10.704 ms (2.011x)
///
/// At least 128 `(query tile, head)` workgroups are needed to cover the GPU.
/// Above ~60K the combined K+V working set crosses the R9700 last-level-cache
/// boundary and the lower-workgroup query16 path can lose, so 32K is the
/// certified upper bound. Explicit `HIPFIRE_FLASH_PREFILL=1` remains available
/// for research outside this envelope. Above it, the default stays on only
/// where the gfx1201 Q8 FA2 body takes the call (see `AttnQ8_0KvBatchedMasked`).
fn gfx12_query16_default_eligible(
    n_heads: usize,
    head_dim: usize,
    batch_size: usize,
    max_ctx_len: usize,
) -> bool {
    const QUERY_TILE: usize = 16;
    const MIN_WORKGROUPS: usize = 128;
    const MIN_CTX: usize = 256;

    matches!(head_dim, 64 | 128 | 256)
        && (MIN_CTX..=GFX12_QUERY16_MAX_CTX).contains(&max_ctx_len)
        && batch_size.div_ceil(QUERY_TILE) * n_heads >= MIN_WORKGROUPS
}

#[inline]
fn gfx12_query16_workload_eligible(ctx: &DispatchCtx) -> bool {
    ctx.workload != crate::context::DispatchWorkload::SpeculativeVerify
}

/// Default-on query16 is measured only on gfx1201 (R9700). Sibling gfx12 atoms
/// and other families stay opt-in via explicit `HIPFIRE_FLASH_PREFILL=1`.
#[inline]
fn gfx12_query16_arch_default_eligible(arch: &str) -> bool {
    arch == "gfx1201"
}

fn dispatch_attend(
    ctx: &DispatchCtx,
    gpu: &mut Gpu,
    key: KernelKey,
    tile: TileImpl,
    plan: &crate::families::kv_tier::KvTierPlan,
    io: &AttnParams,
) -> Result<(), DispatchError> {
    // Tile-first dispatch: tile variants get their own arms, key-only dispatch
    // lives under TileImpl::None.
    match tile {
        TileImpl::None => match key {
            // ── Single-token (decode / per-token fallback) ──
            KernelKey::AttnF32 => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_f32(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnFlashQ8_0 => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                match (io.output_gate, io.output_awq_scale) {
                    (Some(gate), Some(scale)) => hip!(gpu
                        .attention_flash_q8_0_gated_mq_rotate_awq_gfx1100(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            gate,
                            scale,
                            io.pos_buf,
                            seq_len,
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.physical_cap,
                            fp,
                        )),
                    (Some(gate), None) => hip!(gpu.attention_flash_q8_0_gated_mq_rotate_gfx1100(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        gate,
                        io.pos_buf,
                        seq_len,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        fp,
                    )),
                    // The flash tile walks head_dim in 128-wide halves (32
                    // lanes x 4); head_dim 64 (SmolLM2, Llama-3.2-1B) has its
                    // own tile, other non-multiples would read the next head's
                    // Q/K and write past their partials row.
                    // attention_q8_0_kv reads the position from pos_buf on a
                    // fixed grid, so it is graph/replay-safe as well.
                    (None, None) if io.head_dim % 128 != 0 && io.head_dim != 64 => hip!(gpu
                        .attention_q8_0_kv(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.pos_buf,
                            seq_len,
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.physical_cap,
                        )),
                    (None, None) => hip!(gpu.attention_flash_q8_0(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.pos_buf,
                        seq_len,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        fp,
                    )),
                    (None, Some(_)) => {
                        return Err(DispatchError::Hip(
                            "output_awq_scale without output_gate".into(),
                        ))
                    }
                }
            }
            KernelKey::AttnFlashQ8_0Windowed => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                // window comes from the plan (cohere2moe: sliding_window on
                // Sliding layers, 0 on full layers; 0 == plain flash). Gemma 4
                // decode opts into its own tile/reduce pair.
                let attend = if plan.gemma_tiles {
                    Gpu::attention_flash_q8_0_windowed_gemma
                } else {
                    Gpu::attention_flash_q8_0_windowed
                };
                hip!(attend(
                    gpu,
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    plan.window,
                ))
            }
            KernelKey::AttnFlashBf16Windowed => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                // window comes from the plan: maple's sliding layers pass
                // sliding_window, its global/NoPE layers pass 0 (== plain
                // causal flash).
                hip!(gpu.attention_flash_bf16_windowed(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    plan.window,
                ))
            }
            KernelKey::AttnQ8_0Kv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_q8_0_kv(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnFp8E4m3Kv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_fp8_e4m3_kv(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnBf16Kv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                // F's NEW native bf16 scalar kernel (HIPFIRE_KV_BF16=1), not
                // a flash-tile lowering: same arg shape as attention_q8_0_kv.
                hip!(gpu.attention_bf16_kv(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnFlashBf16 => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                // Qwen dense has no sliding window: window=0 == plain causal
                // through the existing maple tile launcher (whose ABI lacks
                // q8's trailing effective_seq_len).
                hip!(gpu.attention_flash_bf16_windowed(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    0,
                ))
            }
            KernelKey::AttnFlashFp8E4m3 => {
                debug_assert_eq!(plan.batch_size, 1);
                // StageB S6: the fp8 tile writes the same [2+head_dim] f32
                // partials as the q8 tile, so the shared q8 gated MQ-rotate
                // reducer consumes them unmodified (format-neutral). Gate/AWQ
                // route to the fused epilogue; scale-without-gate is a
                // dispatch error, same as the q8 arm.
                if io.output_gate.is_none() && io.output_awq_scale.is_some() {
                    return Err(DispatchError::Hip(
                        "output_awq_scale without output_gate".into(),
                    ));
                }
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_fp8_e4m3_tile(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    io.output_gate,
                    io.output_awq_scale,
                ))
            }
            KernelKey::AttnFlashAsym4Fwht => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let ct = io.givens_cos.unwrap();
                let st = io.givens_sin.unwrap();
                let fp = io.flash_partials.unwrap();
                // GQA-shared decode for Q8_0 V (P4b): one 256-thread workgroup
                // per (kv head, tile) serves all six query heads — one K/V
                // read instead of six. Measured positive on q8 at every ctx
                // (short +1.7%, medium +5.6%, long +10-12%, no overlap);
                // lloyd4 V keeps the scalar tile (GQA loses there at every
                // ctx). gfx1100/gfx1151, H24/KV4/D256 geometry, v_mode 8 only;
                // `HIPFIRE_FWHT4_GQA_GFX1100=0` restores the scalar tile.
                if gpu.flags.fwht4_gqa_decode_gfx1100_enabled()
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && plan.v_mode_bits == 8
                {
                    hip!(gpu.attention_flash_fwht4_tile_gqa_gfx11(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.pos_buf,
                        ct,
                        st,
                        seq_len,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        fp,
                        plan.v_mode_bits,
                    ))?;
                    return Ok(());
                }
                hip!(gpu.attention_flash_fwht4(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    ct,
                    st,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    plan.v_mode_bits,
                ))
            }
            KernelKey::AttnFlashAsym3Fwht => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let ct = io.givens_cos.unwrap();
                let st = io.givens_sin.unwrap();
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_fwht3(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    ct,
                    st,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    plan.v_mode_bits,
                ))
            }
            KernelKey::AttnFlashAsym2Fwht => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let ct = io.givens_cos.unwrap();
                let st = io.givens_sin.unwrap();
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_fwht2(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    ct,
                    st,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    fp,
                    plan.v_mode_bits,
                ))
            }
            KernelKey::AttnGqaFused => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_flash_gqa_fused(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            // F32 GQA-flash decode family (qwen2). All three take the flash
            // partials buffer; seq_len = io.pos+1, max_seq = io.physical_cap.
            KernelKey::AttnGqaWarp => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_gqa_warp(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    fp,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnFlashGqa => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_gqa(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    fp,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnFlash => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    fp,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }

            // ── Llama legacy quant KV (decode only) ──
            KernelKey::AttnHfq4Kv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_hfq4_kv(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnInt8cKv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_int8c_f16_kv(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnHfq8Kv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                let ks = io.k_scales.expect("hfq8 attend requires k_scales");
                let vs = io.v_scales.expect("hfq8 attend requires v_scales");
                hip!(gpu.attention_hfq8_kv(
                    io.q,
                    io.k_cache,
                    ks,
                    io.v_cache,
                    vs,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }
            KernelKey::AttnQ4Kv => {
                debug_assert_eq!(plan.batch_size, 1);
                let seq_len = io.pos + 1;
                hip!(gpu.attention_q4kv(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.pos_buf,
                    seq_len,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                ))
            }

            // ── Batched (prefill / tree-verify) ──
            KernelKey::AttnFlashAsym4FwhtBatchedMasked => {
                let ct = io.givens_cos.unwrap();
                let st = io.givens_sin.unwrap();
                let fp = io.flash_partials.unwrap();
                // gfx1201 fwht4 FA2 arm
                // fwht4 K (132 B/head, per-128-half rotation) dequantized into
                // the FA2 K plane; V stays Q8_0 (v_mode 8). Replay-idempotent and
                // capture-safe like the fwht3 arm. No tree-verify (FA2 has no
                // tree path). Falls through to the incumbent otherwise.
                if gpu.flags.gfx12_fa2_prefill
                    && gpu.arch == "gfx1201"
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && (64..=512).contains(&io.batch_size)
                    && (64..=rdna_compute::attention::GFX12_Q8_FA2_MAX_CTX)
                        .contains(&io.max_ctx_len)
                    && io.tree_bias.is_none()
                    && plan.v_mode_bits == 8
                {
                    hip!(gpu.attention_q8_0_fa2_gqa_fwht4k_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        ct,
                        st,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ))?;
                    return Ok(());
                }
                // gfx11 fwht4 FA2 arm
                // Same gates as the fwht3 gfx11 arm below; the launcher
                // pre-rotates/pre-converts Q into f16 scratch (replay-idempotent,
                // capture-safe). Falls through to the incumbent otherwise.
                // v_mode 4 (lloyd4 V) takes the (4,4) combo module: same K
                // fill, V dequantized from lloyd4 records, post-inverse
                // restores O in place. K and V share one sign-table pair
                // (`givens_cos`/`givens_sin` = `ct`/`st`): a lloyd-V load
                // reallocates it to 256 elements, an LCG-prefix extension of
                // the 128-element fwht4 K tables. The arm needs the 256-wide
                // tables; anything smaller falls through to the scalar path.
                // Mixed pairs (e.g. K=4 with V=3) are not registered — scalar
                // fallback.
                let v_route = gfx11_fwht_fa2_v_route(4, plan.v_mode_bits, ct.numel(), st.numel());
                if gpu.flags.gfx11_fa2_prefill
                    && matches!(
                        gpu.arch.as_str(),
                        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1150" | "gfx1151"
                    )
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && gpu.fa2_gfx11_batch_admitted(io.batch_size)
                    && gpu.fa2_gfx11_ctx_admitted(io.max_ctx_len)
                    && io.tree_bias.is_none()
                    && v_route.is_some()
                {
                    if v_route == Some(Gfx11FwhtFa2V::Q8) {
                        hip!(gpu.attention_q8_0_fa2_gqa_fwht4k_gfx11(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            ct,
                            st,
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ))?;
                    } else {
                        hip!(gpu.attention_q8_0_fa2_gqa_fwht4k_lloydv4_gfx11(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            ct,
                            st,
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ))?;
                    }
                    return Ok(());
                }
                #[cfg(feature = "flash-attn-ck")]
                let contiguous_prefix =
                    is_contiguous_prefill_prefix(io.pos, io.batch_size, io.max_ctx_len);
                #[cfg(feature = "flash-attn-ck")]
                let flash_force_off = gpu.flags.flash_prefill == Some(false);
                #[cfg(feature = "flash-attn-ck")]
                if !flash_force_off
                    && plan.v_mode_bits == 8
                    && hip!(gpu.try_flash_attn_ck_asym4_fwht_prefill(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        ct,
                        st,
                        io.batch_size,
                        io.max_ctx_len,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        contiguous_prefix,
                        io.tree_bias.is_some(),
                        usize::try_from(plan.window).unwrap_or(usize::MAX),
                        io.block_start,
                        io.block_cols,
                    ))?
                {
                    return Ok(());
                }
                hip!(gpu.attention_flash_fwht4_batched_masked(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.positions(),
                    ct,
                    st,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    io.max_ctx_len,
                    io.batch_size,
                    fp,
                    io.tree_bias,
                    io.block_start,
                    io.block_cols,
                    plan.v_mode_bits,
                ))
            }
            KernelKey::AttnFlashAsym3FwhtBatchedMasked => {
                let ct = io.givens_cos.unwrap();
                let st = io.givens_sin.unwrap();
                let fp = io.flash_partials.unwrap();
                let flash_force_off = gpu.flags.flash_prefill == Some(false);
                // gfx1201 FA2 prefill with fwht3 K (default on;
                // `HIPFIRE_GFX12_FA2_PREFILL=0` opts out). K stays in the fwht3 layout
                // (100 B/head); F4b: the launcher pre-converts Q into f16
                // scratch (rotation fused, Q never mutated) and dequantizes
                // fwht3 K into its K plane, V unchanged Q8 — replay-idempotent
                // and capture-safe, so no recorder/capture gates (like the
                // Q8 FA2 ingress). Context up to GFX12_Q8_FA2_MAX_CTX and any
                // batch (the body walks 64-bit K/V offsets to max(positions)+1
                // and guards partial 8-row query tiles), plus: no tree-verify (FA2 has no tree path) and V must be Q8_0
                // (v_mode 8 — lloyd V lives in rotated space FA2 never
                // inverts). Falls through to the incumbent below otherwise.
                //
                // No stage-b fwht3 twin exists (plan §14.3): fwht3-K always
                // runs the f16 fwht3 body below, never an fp8 entry.
                if gpu.flags.gfx12_fa2_prefill
                    && gpu.arch == "gfx1201"
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && (64..=512).contains(&io.batch_size)
                    && (64..=rdna_compute::attention::GFX12_Q8_FA2_MAX_CTX)
                        .contains(&io.max_ctx_len)
                    && io.tree_bias.is_none()
                    && plan.v_mode_bits == 8
                {
                    hip!(gpu.attention_q8_0_fa2_gqa_fwht3k_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        ct,
                        st,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ))?;
                    return Ok(());
                }
                // gfx11 FA2 prefill with fwht3 K (default on;
                // `HIPFIRE_GFX11_FA2_PREFILL=0` opts out). F4b: the launcher
                // pre-converts Q into f16 scratch (rotation fused, Q never
                // mutated), so like the gfx1201 arm above this one is
                // replay-idempotent and capture-safe — no recorder/capture
                // gates. The fixed 16-row query tile zero-fills and guards its
                // final partial tile. F2: exactly-1024 is admitted on exact
                // gfx1151 only (shared predicate with the Q8 ingress); every
                // other batch keeps the 64..=512 gate. Falls through to the
                // incumbent below otherwise.
                // v_mode 3 (lloyd3 V) takes the (3,3) combo module; K and V
                // share `ct`/`st`, with the same 256-element requirement as
                // the (4,4) combo (fwht3 tables are already 256, the check is
                // belt-and-braces).
                let v_route = gfx11_fwht_fa2_v_route(3, plan.v_mode_bits, ct.numel(), st.numel());
                if gpu.flags.gfx11_fa2_prefill
                    && matches!(
                        gpu.arch.as_str(),
                        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1150" | "gfx1151"
                    )
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && gpu.fa2_gfx11_batch_admitted(io.batch_size)
                    && gpu.fa2_gfx11_ctx_admitted(io.max_ctx_len)
                    && io.tree_bias.is_none()
                    && v_route.is_some()
                {
                    if v_route == Some(Gfx11FwhtFa2V::Q8) {
                        hip!(gpu.attention_q8_0_fa2_gqa_fwht3k_gfx11(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            ct,
                            st,
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ))?;
                    } else {
                        hip!(gpu.attention_q8_0_fa2_gqa_fwht3k_lloydv3_gfx11(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            ct,
                            st,
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ))?;
                    }
                    return Ok(());
                }
                #[cfg(feature = "flash-attn-ck")]
                if !flash_force_off && plan.v_mode_bits == 8 {
                    let contiguous_prefix =
                        is_contiguous_prefill_prefix(io.pos, io.batch_size, io.max_ctx_len);
                    if hip!(gpu.try_flash_attn_ck_asym3_fwht_prefill(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        ct,
                        st,
                        io.batch_size,
                        io.max_ctx_len,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        contiguous_prefix,
                        io.tree_bias.is_some(),
                        usize::try_from(plan.window).unwrap_or(usize::MAX),
                        io.block_start,
                        io.block_cols,
                    ))? {
                        return Ok(());
                    }
                }
                let _ = flash_force_off;
                hip!(gpu.attention_flash_fwht3_batched_masked(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.positions(),
                    ct,
                    st,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    io.max_ctx_len,
                    io.batch_size,
                    fp,
                    io.tree_bias,
                    io.block_start,
                    io.block_cols,
                    plan.v_mode_bits,
                ))
            }
            // 2-bit: _batched only (no _masked — tree-verify gap)
            KernelKey::AttnFlashAsym2FwhtBatched => {
                debug_assert!(
                    io.tree_bias.is_none(),
                    "asym2 fwht has no _batched_masked variant"
                );
                let ct = io.givens_cos.unwrap();
                let st = io.givens_sin.unwrap();
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_fwht2_batched(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.positions(),
                    ct,
                    st,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    io.max_ctx_len,
                    io.batch_size,
                    fp,
                    plan.v_mode_bits,
                ))
            }
            // Q8_0 batched: single-launch LDS-backed kernel for short ctx, tiled
            // flash kernel (partials + reduce pass) for long ctx.
            //
            // The crossover is NOT a capacity margin — it is the measured point
            // where the LDS kernel stops being faster. Its shared memory grows
            // LINEARLY with context: (max_ctx_len + nthreads + head_dim) * 4. At
            // ctx 14336 / head_dim 256 that is 59,392 B of the 65,536 B limit, so
            // only ONE such workgroup fits per CU and occupancy collapses. The
            // tiled kernel uses fixed O(tile) LDS and holds occupancy flat. So
            // "fits in 64 KB" (~16K tokens) is NOT the same question as "is still
            // faster", and the original 8192-for-margin comment conflated them.
            //
            // Measured on gfx1201 (R9700, ROCm 7.14), --kv-mode q8, prefill tok/s,
            // 3 fresh processes x 3 samples per context, per-rep VRAM verified
            // constant. Fixtures by digest: 27B `86a5f80f..`, 0.8b `aedfe31b..`.
            //
            //   RAISING to 15616 REGRESSES, and worsens as ctx grows:
            //     ctx      8704   10240   12288   14336
            //     27B     0.970x  0.902x  0.789x  0.720x
            //     0.8b    0.948x  0.849x  0.712x  0.637x
            //
            //   LOWERING to 4096 WINS, monotonically in ctx:
            //     ctx      4096*   5120    6144    6656    7168    8192
            //     27B     0.996x  1.025x  1.052x  1.070x  1.081x  1.123x
            //     0.8b    0.980x  0.998x  0.999x  1.000x  1.103x  1.163x
            //     (* ctx 4096 stays on LDS under both arms — same-path control)
            //
            // The monotonic rise is the occupancy mechanism above: the further past
            // the switch, the more LDS the single-pass kernel demands and the worse
            // its occupancy, while the tiled kernel is flat. The 0.8b is at parity
            // mid-band and wins only at 7168+, consistent with its much smaller
            // hidden (1024 vs 5120) making attention a smaller share of prefill;
            // it shows no regression anywhere, and the 27B is authoritative here.
            //
            // Decoded output was byte-identical across arms at ctx ~10K, temp 0
            // (139/139 and 131/131 characters).
            //
            // gfx12 is hoisted (see attention_flash_q8_0_tile_batched.hip: 16 VMEM
            // loads/lane/row -> 2), which is what flips the ranking; a pre-hoist
            // gfx1151 measurement showed the opposite. Other arches keep 8192
            // until measured — do not globalise this without per-arch evidence.
            KernelKey::AttnQ8_0KvBatchedMasked => {
                // A3B PM follows its independent typed qualification policy,
                // not the generic flash defaults. All non-Q8/full-causal
                // layouts and every refusal keep the incumbent below.
                if io.tree_bias.is_none()
                    && plan.window <= 0
                    && io.block_cols == 0
                    && io.max_ctx_len <= io.physical_cap
                    && gpu.fa_prefill_pm_admitted(
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.batch_size,
                        io.max_ctx_len,
                        (plan.v_mode_bits == 8).then_some(FaPrefillKvCodec::Q8_0),
                    )
                {
                    return hip!(gpu.attention_q8_0_fa_prefill_pm_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ));
                }
                // HIPFIRE_FLASH_PREFILL=0 forces off anywhere. Resolve the
                // single precedence rule before either backend is attempted,
                // so CK and the native WMMA/scalar routes share one gate.
                let gfx12_query16_route_ok = gpu.arch_caps.has_wmma_w32_gfx12()
                    && gfx12_query16_arch_default_eligible(&gpu.arch)
                    && gfx12_query16_workload_eligible(ctx)
                    && gfx12_query16_default_eligible(
                        io.n_heads,
                        io.head_dim,
                        io.batch_size,
                        io.max_ctx_len,
                    );
                // Above the query16 envelope the default stays on only where
                // the gfx1201 Q8 FA2 body takes the call (same admission the
                // launcher applies). Otherwise every >32K prefill segment fell
                // to the tiled partials+reduce kernel below (R9700 H2 prefill
                // at 49K: 134.9 s vs 34.6 s). At or below 32K nothing changes.
                let gfx12_fa2_long_ctx_ok = io.max_ctx_len > GFX12_QUERY16_MAX_CTX
                    && gfx12_query16_workload_eligible(ctx)
                    && gpu.gfx12_q8_fa2_prefill_admitted(
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.batch_size,
                        io.max_ctx_len,
                    );
                let flash_default_on = gpu.arch.starts_with("gfx11")
                    || gfx12_query16_route_ok
                    || gfx12_fa2_long_ctx_ok;
                let flash_optin = gpu.flags.flash_prefill.unwrap_or(flash_default_on);
                let flash_min_ctx: usize =
                    hipfire_config::developer_var("HIPFIRE_FLASH_PREFILL_MIN_CTX")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(10240);
                // Optional CK selection happens after the paired KV-tier plan
                // and write have resolved, but only when flash prefill is
                // opted in. The first cell accepts only the standard
                // contiguous-prefix Q8/Q8 D256 contract; every other shape
                // remains on the native WMMA/scalar routes below. Keeps the
                // opt-in, fail-closed posture — CK is not enabled by default
                // and HIPFIRE_FLASH_PREFILL=0 disables both backends.
                #[cfg(feature = "flash-attn-ck")]
                if flash_optin {
                    if hip!(gpu.try_flash_attn_ck_q8_d256_prefill(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.batch_size,
                        io.max_ctx_len,
                        io.n_heads,
                        io.n_kv_heads,
                        io.max_ctx_len == io.pos.saturating_add(io.batch_size),
                        io.tree_bias.is_some(),
                        plan.window.max(0) as usize,
                        io.block_start,
                        io.block_cols,
                    ))? {
                        return Ok(());
                    }
                }
                // Wide Q8/Q8 FA2 is independent of the default flash envelope,
                // but cannot override explicit flash-off, CK, tree/window, or
                // speculative verify. The lower ingress rechecks exact arch,
                // shape and batch before direct launch.
                if gpu.flags.gfx11_q8_fa2_wide
                    && gpu.flags.gfx11_fa2_prefill
                    && matches!(gpu.arch.as_str(), "gfx1100" | "gfx1151")
                    && flash_optin
                    && !gpu.flash_attn_ck_loaded()
                    && ctx.workload == crate::context::DispatchWorkload::Standard
                    && io.tree_bias.is_none()
                    && plan.window <= 0
                    && plan.v_mode_bits == 8
                    && io.block_cols == 0
                    && io.k_cache.buf.is_vmm_owner()
                    && io.v_cache.buf.is_vmm_owner()
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && (64..=8192).contains(&io.batch_size)
                    && (io.batch_size <= 512 || io.batch_size % 512 == 0)
                    && gpu.fa2_gfx11_ctx_admitted(io.max_ctx_len)
                    && io
                        .max_ctx_len
                        .checked_mul(4 * (256 / 32) * 34)
                        .is_some_and(|bytes| {
                            io.k_cache.buf.size() >= bytes && io.v_cache.buf.size() >= bytes
                        })
                    && io.pos.checked_add(io.batch_size) == Some(io.max_ctx_len)
                    && io.max_ctx_len <= io.physical_cap
                {
                    return hip!(gpu.attention_q8_0_flash_prefill_wmma(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ));
                }
                // Query-tiled flash prefill. Its LDS depends only on BR/BC and
                // never on context, so it has no capacity ceiling and no
                // occupancy decay. Measured on gfx1151 (nh=8 nkv=2 hd=256,
                // N=256): ~1.8x the tiled fallback at every context, but it
                // LOSES to the LDS-backed kernel below ~10.2K (0.67x at 2048,
                // 0.96x at 8192) because that kernel has 8x the workgroups.
                // Break-even measured between CTX 10240 (0.95x) and 11264
                // (1.17x), so it only takes over above MIN_CTX — where it
                // replaces the 2.3x-worse tiled path outright.
                // Opt-in until Stage A end-to-end validation completes.
                // Causal non-tree only; the windowed traffic uses a separate
                // KernelKey, and batch_size == 1 is decode.
                // DEFAULT-ON for gfx11xx (RDNA3/3.5), where the WMMA kernel is
                // validated: faster than the legacy LDS kernel at every context
                // (1.21x @2048 .. 2.47x @12288), no measurable perplexity
                // regression (paired n=2048: +0.0066 nats, 95% CI
                // [-0.0105,+0.0237], not significant; bounded < +2.4% ppl), and
                // top-1 preserved at 95.2% with divergence confined to
                // near-ties (f32 top-1 stays inside f16 top-8 in 99.76%).
                //
                // gfx12 has a dedicated source with its different half-wave
                // operand and accumulator mapping. It is default-on only
                // inside `gfx12_query16_default_eligible`'s measured envelope;
                // outside that envelope dispatch falls back directly to the
                // legacy LDS/tiled paths.
                // An ordinary-prefill row count of one still takes the batched
                // arithmetic (never the decode kernel): `execute_fa_attend_step`
                // derives its plan at batched arity.
                if flash_optin
                    && io.tree_bias.is_none()
                    && (io.batch_size > 1 || gpu.ordinary_prefill_active())
                {
                    // WMMA beats the legacy LDS kernel at EVERY context (1.21x
                    // @2048 .. 2.47x @12288) and is ~1.9x the scalar flash
                    // kernel, so it needs no MIN_CTX gate. The scalar kernel
                    // below is the fallback for archs/shapes without WMMA and
                    // keeps its measured break-even.
                    //
                    // Batched speculative verify is measured on exact gfx1100
                    // only: batched flash keeps all query rows in one tiled
                    // launch and avoids the slower query-tiled WMMA path there.
                    // Sibling gfx11 atoms keep WMMA until measured.
                    if gpu.arch.as_str() == "gfx1100"
                        && ctx.workload == crate::context::DispatchWorkload::SpeculativeVerify
                    {
                        let fp = io.flash_partials.unwrap();
                        return hip!(gpu.attention_flash_q8_0_batched_masked(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.physical_cap,
                            io.max_ctx_len,
                            io.batch_size,
                            fp,
                            io.tree_bias,
                            io.block_start,
                            io.block_cols,
                        ));
                    }
                    // Kernel bounds: Q8_0 blocks are 32 dims wide, and O_frags
                    // is a fixed float8_t[MAX_D_CHUNKS=16] => head_dim <= 256.
                    let wmma_ok = (gpu.arch_caps.has_wmma_w32()
                        || gpu.arch_caps.has_wmma_w32_gfx12())
                        && (!gpu.arch_caps.has_wmma_w32_gfx12()
                            || gfx12_query16_workload_eligible(ctx))
                        && io.head_dim % 32 == 0
                        && io.head_dim <= 256;
                    if wmma_ok {
                        // gfx1151 VerifyAttn: byte-identical context-parallel
                        // twin of the single-slot WMMA kernel below for
                        // 1..=32 rows (f16 S tiles in the flash partials).
                        // Declines (Ok(false)) on every other arch/shape.
                        if let Some(fp) =
                            io.flash_partials.filter(|_| !gpu.ordinary_prefill_active())
                        {
                            if hip!(gpu.try_attention_verify_wmma(
                                io.q,
                                io.k_cache,
                                io.v_cache,
                                io.output,
                                io.positions(),
                                io.n_heads,
                                io.n_kv_heads,
                                io.head_dim,
                                io.max_ctx_len,
                                io.batch_size,
                                fp,
                            ))? {
                                return Ok(());
                            }
                        }
                        return hip!(gpu.attention_q8_0_flash_prefill_wmma(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ));
                    }
                    if io.max_ctx_len > flash_min_ctx {
                        let br: usize = hipfire_config::developer_var("HIPFIRE_FLASH_PREFILL_BR")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(8);
                        let bc: usize = hipfire_config::developer_var("HIPFIRE_FLASH_PREFILL_BC")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(16);
                        return hip!(gpu.attention_q8_0_flash_prefill(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                            br,
                            bc,
                        ));
                    }
                }
                // Arch-aware crossover (ours): gfx1200/gfx1201 measured optimum is
                // 4096, not the historical 8192 — see the measured table above.
                // Only reached when the flash-prefill gate above declines (non-gfx11
                // by default, tree bias, decode, or head_dim out of its bounds).
                let crossover: usize = if gpu.arch_caps.is_gfx1200() || gpu.arch_caps.is_gfx1201() {
                    4096
                } else {
                    8192
                };
                // DFlash ChainVerify blocks always take the tile + reduce
                // (`DispatchCtx::verify_tile_attend`).
                if io.max_ctx_len <= crossover && !ctx.verify_tile_attend {
                    // Fast path: single-launch batched kernel, LDS-backed attention tile.
                    let positions = io.positions.unwrap();
                    hip!(gpu.attention_q8_0_kv_batched_masked(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        positions,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        io.max_ctx_len,
                        io.batch_size,
                        io.tree_bias,
                        io.block_start,
                        io.block_cols,
                    ))
                } else {
                    // Long-context path: tiled kernel, no LDS capacity limit.
                    let fp = io.flash_partials.unwrap();
                    hip!(gpu.attention_flash_q8_0_batched_masked(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        io.max_ctx_len,
                        io.batch_size,
                        fp,
                        io.tree_bias,
                        io.block_start,
                        io.block_cols,
                    ))
                }
            }
            KernelKey::AttnQ8_0KvBatchedMaskedWindowed => {
                // cohere2moe sliding-window prefill — always the tiled kernel
                // (no LDS crossover), window from the plan (0 == full causal).
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_q8_0_batched_masked_windowed(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.positions(),
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    io.max_ctx_len,
                    io.batch_size,
                    fp,
                    io.tree_bias,
                    io.block_start,
                    io.block_cols,
                    plan.window,
                ))
            }
            KernelKey::AttnBf16KvBatchedMaskedWindowed => {
                // maple sliding-window prefill — same tiled shape as the Q8
                // sibling, window from the plan (0 == full causal).
                let fp = io.flash_partials.unwrap();
                hip!(gpu.attention_flash_bf16_batched_masked_windowed(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    io.positions(),
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    io.max_ctx_len,
                    io.batch_size,
                    fp,
                    io.tree_bias,
                    io.block_start,
                    io.block_cols,
                    plan.window,
                ))
            }
            KernelKey::AttnFp8E4m3KvBatchedMasked => {
                // Prepared H16 Q is the native FP8 two-plane encoding, not
                // the PM route's F16 Raw view. Consume it before any F32
                // fallback and fail closed if caller/consumer admission drifts.
                if io.q.dtype == DType::Raw
                    && (io.n_heads, io.n_kv_heads, io.head_dim) == (16, 2, 256)
                {
                    if !native_fp8q_h16_io_admitted(ctx, gpu, plan, io) {
                        return Err(DispatchError::Hip(
                            "H16 native FP8-Q requires admitted full-causal qresident-v2 attention"
                                .into(),
                        ));
                    }
                    return hip!(gpu.attention_fp8_e4m3_fa2_gqa_qresident_v2_q8_a3b_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ));
                }
                // A3B H16/KV2/D256 native-fp8 prefill: the PM direct body (same arithmetic DAG
                // as the Q8_0 PM route downstream of the KV dequant) behind the same typed
                // HIPFIRE_FA_PREFILL_PM flag, resolved for fp8 KV (off unless explicitly set
                // until fp8 is qualified). Full-causal f32 Q and output only: Raw-Q / gate
                // epilogue calls, tree, block, windowed and DFlash verify-tile layouts keep the
                // arms below, and every admission refusal falls through unchanged.
                if io.q.dtype == DType::F32
                    && io.output.dtype == DType::F32
                    && io.output_gate.is_none()
                    && io.output_awq_scale.is_none()
                    && io.tree_bias.is_none()
                    && plan.window <= 0
                    && io.block_cols == 0
                    && !ctx.verify_tile_attend
                    && io.max_ctx_len <= io.physical_cap
                    && gpu.fa_prefill_pm_admitted(
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.batch_size,
                        io.max_ctx_len,
                        (plan.v_mode_bits == 8).then_some(FaPrefillKvCodec::Fp8E4M3),
                    )
                {
                    return hip!(gpu.attention_fp8_e4m3_fa_prefill_pm_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ));
                }
                // gfx1201 FA2 prefill on native fp8 KV, Q0 (slice-B; default
                // on; `HIPFIRE_GFX12_FA2_PREFILL=0` opts out). F4b: the
                // launcher pre-converts Q into f16 scratch (Q never mutated)
                // and the fill decodes native E4M3 rows into its f16 planes,
                // so like the q8/fwht3 FA2 ingresses this arm is
                // replay-idempotent and capture-safe — no recorder/capture
                // gates. Same shape predicates as those ingresses (exact
                // gfx1201/H24/KV4/D256, 64..=512 rows, 64..=262144 ctx),
                // plus no tree-verify (FA2 has no tree path). Falls through
                // to the scalar/tile crossover below otherwise.
                // Stage-b route N retains its separate Q pre-convert for the
                // oracle-only fallback. The packet route instead converts Q
                // in-kernel. Batches above 512 are equal-length 512-row runs:
                // one 3-D launch uses z for the run while x restarts the exact
                // former per-step ownership and causal-bound grouping.
                // Context is bounded by the model's 262144 positions, not by
                // the fixed per-run query tile; KV offsets use 64-bit arithmetic.
                const FP8_FA2_MAX_CTX: usize = 262_144;
                if gpu.flags.attn_qresident
                    && gpu.arch == "gfx1201"
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && (64..=32768).contains(&io.batch_size)
                    && (io.batch_size <= 512 || io.batch_size % 512 == 0)
                    && (64..=FP8_FA2_MAX_CTX).contains(&io.max_ctx_len)
                    && io.tree_bias.is_none()
                {
                    if io.q.dtype == DType::Raw {
                        // With the Qwen output gate and AWQ scale, the A4
                        // epilogue twin writes the out-projection's A4 slab
                        // (Raw `output`) instead of the f32 output.
                        match (io.output_gate, io.output_awq_scale) {
                            (Some(gate), Some(awq)) => hip!(gpu
                                .attention_fp8_e4m3_fa2_gqa_qresident_v2_q8_a4epi_gfx1201(
                                    io.q, io.k_cache, io.v_cache, gate, awq, io.output,
                                    io.positions(), io.n_heads, io.n_kv_heads, io.head_dim,
                                    io.max_ctx_len, io.batch_size,
                                ))?,
                            (None, None) => hip!(gpu.attention_fp8_e4m3_fa2_gqa_qresident_v2_q8_gfx1201(
                                io.q, io.k_cache, io.v_cache, io.output, io.positions(),
                                io.n_heads, io.n_kv_heads, io.head_dim, io.max_ctx_len, io.batch_size,
                            ))?,
                            _ => {
                                return Err(DispatchError::Hip(
                                    "batched Raw-Q attention: output gate and AWQ scale must be set together".into(),
                                ))
                            }
                        }
                        return Ok(());
                    }
                    // v2 is the bit-exact reschedule of the same body;
                    // on exact gfx1201 only.
                    if gpu.flags.attn_qresident_v2 {
                        hip!(gpu.attention_fp8_e4m3_fa2_gqa_qresident_v2_gfx1201(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ))?;
                    } else {
                        hip!(gpu.attention_fp8_e4m3_fa2_gqa_qresident_gfx1201(
                            io.q,
                            io.k_cache,
                            io.v_cache,
                            io.output,
                            io.positions(),
                            io.n_heads,
                            io.n_kv_heads,
                            io.head_dim,
                            io.max_ctx_len,
                            io.batch_size,
                        ))?;
                    }
                    return Ok(());
                }
                if gpu.flags.gfx12_fa_packet
                    && gpu.arch == "gfx1201"
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && (64..=32768).contains(&io.batch_size)
                    && (io.batch_size <= 512 || io.batch_size % 512 == 0)
                    && (64..=FP8_FA2_MAX_CTX).contains(&io.max_ctx_len)
                    && io.tree_bias.is_none()
                {
                    hip!(gpu.attention_fp8_e4m3_fa2_gqa_packet_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ))?;
                    return Ok(());
                }
                if gpu.flags.gfx12_fa2_prefill
                    && gpu.arch == "gfx1201"
                    && io.n_heads == 24
                    && io.n_kv_heads == 4
                    && io.head_dim == 256
                    && (64..=512).contains(&io.batch_size)
                    && (64..=FP8_FA2_MAX_CTX).contains(&io.max_ctx_len)
                    && io.tree_bias.is_none()
                {
                    hip!(gpu.attention_fp8_e4m3_fa2_gqa_fp8_gfx1201(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.max_ctx_len,
                        io.batch_size,
                    ))?;
                    return Ok(());
                }
                // Scalar-batched at short ctx (same gfx12 4096 crossover as
                // q8: LDS holds occupancy), flash-tile-batched above it.
                // tree_bias passes through to whichever backend runs; noslots
                // (null descriptors inside the launchers), like the writer.
                let crossover: usize = if gpu.arch_caps.is_gfx1200() || gpu.arch_caps.is_gfx1201() {
                    4096
                } else {
                    8192
                };
                // DFlash ChainVerify blocks: always the tile + reduce.
                if io.max_ctx_len <= crossover && !ctx.verify_tile_attend {
                    let positions = io.positions.unwrap();
                    hip!(gpu.attention_fp8_e4m3_kv_batched(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        positions,
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        io.max_ctx_len,
                        io.batch_size,
                        io.tree_bias,
                        io.block_start,
                        io.block_cols,
                    ))
                } else {
                    let fp = io.flash_partials.unwrap();
                    // Eagerly `max_ctx_len` is the live context. A DFlash
                    // verify-graph capture sizes it by `physical_cap`; there
                    // the window's live context is `pos + batch_size`, which
                    // the native-fp8 split-KV route's floor and the graph's
                    // route class are keyed on.
                    let live_ctx = (ctx.verify_tile_attend && gpu.graphs.capture_mode)
                        .then(|| io.pos + io.batch_size);
                    hip!(gpu.attention_flash_fp8_e4m3_tile_batched(
                        io.q,
                        io.k_cache,
                        io.v_cache,
                        io.output,
                        io.positions(),
                        io.n_heads,
                        io.n_kv_heads,
                        io.head_dim,
                        io.physical_cap,
                        io.max_ctx_len,
                        io.batch_size,
                        fp,
                        io.tree_bias,
                        io.block_start,
                        io.block_cols,
                        live_ctx,
                    ))
                }
            }
            KernelKey::AttnBf16KvBatchedMasked => {
                // Qwen dense has no sliding window: plain causal through F's
                // new native bf16 batched kernel (no window arg on its ABI).
                let positions = io.positions.unwrap();
                hip!(gpu.attention_bf16_kv_batched(
                    io.q,
                    io.k_cache,
                    io.v_cache,
                    io.output,
                    positions,
                    io.n_heads,
                    io.n_kv_heads,
                    io.head_dim,
                    io.physical_cap,
                    io.max_ctx_len,
                    io.batch_size,
                    io.tree_bias,
                    io.block_start,
                    io.block_cols,
                ))
            }

            _ => Err(DispatchError::UnsupportedVariant {
                family: "attention/attend",
                variant: "unhandled key — missing dispatch arm",
                arch: "",
                quant: "",
            }),
        }, // close match key

        // Unhandled tile variants (should not reach here without an arm)
        _ => Err(DispatchError::UnsupportedVariant {
            family: "attention/attend",
            variant: "unhandled tile variant",
            arch: "",
            quant: "",
        }),
    } // close match tile
}

// ── Dispatch key constants for completeness tests ──────

/// All `KernelKey` variants handled by `dispatch_kv_write`.
/// If you add a new KV write key and forget to add a dispatch arm, the
/// completeness test will fail.
pub(crate) const DISPATCHED_KV_WRITE_KEYS: &[KernelKey] = &[
    // Single-token
    KernelKey::KvWriteF32,
    KernelKey::KvWriteQ8_0,
    KernelKey::KvWriteBf16,
    KernelKey::KvWriteFp8E4m3,
    KernelKey::KvWriteAsym4Fwht,
    KernelKey::KvWriteAsym3Fwht,
    KernelKey::KvWriteAsym2Fwht,
    // Batched
    KernelKey::KvWriteAsym4FwhtBatched,
    KernelKey::KvWriteAsym3FwhtBatched,
    KernelKey::KvWriteAsym2FwhtBatched,
    KernelKey::KvWriteQ8_0Batched,
    KernelKey::KvWriteFp8E4m3Batched,
    KernelKey::KvWriteBf16Batched,
    // Llama legacy
    KernelKey::KvWriteHfq4,
    KernelKey::KvWriteQ4,
    KernelKey::KvWriteInt8c,
    KernelKey::KvWriteHfq8,
];

/// All `KernelKey` variants handled by `dispatch_attend`.
pub(crate) const DISPATCHED_ATTEND_KEYS: &[KernelKey] = &[
    // Single-token
    KernelKey::AttnF32,
    KernelKey::AttnFlashQ8_0,
    KernelKey::AttnFlashQ8_0Windowed,
    KernelKey::AttnFlashBf16Windowed,
    KernelKey::AttnFp8E4m3Kv,
    KernelKey::AttnBf16Kv,
    KernelKey::AttnFlashBf16,
    KernelKey::AttnFlashFp8E4m3,
    KernelKey::AttnQ8_0Kv,
    KernelKey::AttnFlashAsym4Fwht,
    KernelKey::AttnFlashAsym3Fwht,
    KernelKey::AttnFlashAsym2Fwht,
    KernelKey::AttnGqaFused,
    KernelKey::AttnGqaWarp,
    KernelKey::AttnFlashGqa,
    KernelKey::AttnFlash,
    // Batched
    KernelKey::AttnFlashAsym4FwhtBatchedMasked,
    KernelKey::AttnFlashAsym3FwhtBatchedMasked,
    KernelKey::AttnFlashAsym2FwhtBatched,
    KernelKey::AttnQ8_0KvBatchedMasked,
    KernelKey::AttnQ8_0KvBatchedMaskedWindowed,
    KernelKey::AttnFp8E4m3KvBatchedMasked,
    KernelKey::AttnBf16KvBatchedMasked,
    KernelKey::AttnBf16KvBatchedMaskedWindowed,
    // Llama legacy
    KernelKey::AttnHfq4Kv,
    KernelKey::AttnQ4Kv,
    KernelKey::AttnInt8cKv,
    KernelKey::AttnHfq8Kv,
];

/// All `KernelKey` variants handled by `dispatch_full_attention`.
const DISPATCHED_FULL_ATTENTION_KEYS: &[KernelKey] = &[
    KernelKey::AttnFullF16,
    KernelKey::AttnFullF32,
    KernelKey::AttnFullF16Causal,
    KernelKey::AttnFullF32Causal,
];

/// V-cache route of the gfx11 fwht-K FA2 prefill arms (`k_bits` 4 or 3).
/// Q8_0 V takes the incumbent `attention_q8_0_fa2_gqa_fwht{4,3}k_gfx11`
/// module. lloyd V takes the matching combo module only when its bit width
/// equals the K width (the (4,4) and (3,3) modules are the only registered
/// pairs) and the shared K/V sign tables are the 256-wide lloyd-V tables.
/// `None` falls through to the scalar path.
fn gfx11_fwht_fa2_v_route(
    k_bits: i32,
    v_mode_bits: i32,
    signs1_numel: usize,
    signs2_numel: usize,
) -> Option<Gfx11FwhtFa2V> {
    if v_mode_bits == 8 {
        return Some(Gfx11FwhtFa2V::Q8);
    }
    (matches!(k_bits, 3 | 4) && v_mode_bits == k_bits && signs1_numel >= 256 && signs2_numel >= 256)
        .then_some(Gfx11FwhtFa2V::Lloyd)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gfx11FwhtFa2V {
    Q8,
    Lloyd,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gfx11_fwht_fa2_v_route_admits_only_matched_lloyd_with_256_signs() {
        use Gfx11FwhtFa2V::{Lloyd, Q8};
        for k in [3, 4] {
            // Q8_0 V keeps the incumbent module whatever the table width.
            assert_eq!(gfx11_fwht_fa2_v_route(k, 8, 128, 128), Some(Q8));
            assert_eq!(gfx11_fwht_fa2_v_route(k, 8, 256, 256), Some(Q8));
            // Matched lloyd V needs both tables at 256 elements.
            assert_eq!(gfx11_fwht_fa2_v_route(k, k, 256, 256), Some(Lloyd));
            assert_eq!(gfx11_fwht_fa2_v_route(k, k, 255, 256), None);
            assert_eq!(gfx11_fwht_fa2_v_route(k, k, 256, 255), None);
            assert_eq!(gfx11_fwht_fa2_v_route(k, k, 128, 128), None);
            // lloyd2 V has no FA2 module.
            assert_eq!(gfx11_fwht_fa2_v_route(k, 2, 256, 256), None);
        }
        // Mixed K/V widths are not registered.
        assert_eq!(gfx11_fwht_fa2_v_route(4, 3, 256, 256), None);
        assert_eq!(gfx11_fwht_fa2_v_route(3, 4, 256, 256), None);
    }

    /// HIPF-151: a one-row prefill chunk must take its KV slot from the
    /// chunk's `positions`, not the decode scratch `pos_buf`.
    #[test]
    fn one_row_batched_call_reads_positions() {
        // Non-owning fake handles: only pointer identity is inspected.
        let t = |addr: usize| GpuTensor {
            buf: unsafe { DeviceBuffer::from_raw(addr as *mut std::ffi::c_void, 4) },
            shape: vec![1],
            dtype: DType::F32,
        };
        let (x, positions, pos_buf) = (t(0x1000), t(0x2000), t(0x3000));
        let io = |batch_size, positions| AttnParams {
            q: &x,
            k: &x,
            v: &x,
            k_cache: &x,
            v_cache: &x,
            k_scales: None,
            v_scales: None,
            pos_buf: &pos_buf.buf,
            pos: 7,
            positions,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 1,
            physical_cap: 8,
            batch_size,
            max_ctx_len: 8,
            flash_partials: None,
            givens_cos: None,
            givens_sin: None,
            tree_bias: None,
            block_start: 0,
            block_cols: 0,
            output_gate: None,
            output_awq_scale: None,
            output: &x,
            slots: None,
        };
        let row_pos = |batch_size, p| io(batch_size, p).with_row_position().pos_buf.as_ptr();
        assert_eq!(row_pos(1, Some(&positions)), positions.buf.as_ptr());
        assert_eq!(row_pos(1, None), pos_buf.buf.as_ptr());
        assert_eq!(row_pos(2, Some(&positions)), pos_buf.buf.as_ptr());
    }

    #[test]
    fn slot_route_refuses_what_the_slot_kernels_cannot_express() {
        use crate::families::kv_tier::KvTierPlan;
        use KernelKey::*;
        let t = |addr: usize| GpuTensor {
            buf: unsafe { DeviceBuffer::from_raw(addr as *mut std::ffi::c_void, 4) },
            shape: vec![1],
            dtype: DType::F32,
        };
        let (x, positions) = (t(0x1000), t(0x2000));
        let plan = |write_key, attend_key, v_mode_bits| KvTierPlan {
            write_key,
            attend_key,
            v_mode_bits,
            uses_givens: false,
            batch_size: 4,
            window: 0,
            gemma_tiles: false,
        };
        let io = AttnParams {
            q: &x,
            k: &x,
            v: &x,
            k_cache: &x,
            v_cache: &x,
            k_scales: None,
            v_scales: None,
            pos_buf: &x.buf,
            pos: 0,
            positions: Some(&positions),
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 32,
            physical_cap: 8,
            batch_size: 4,
            max_ctx_len: 8,
            flash_partials: None,
            givens_cos: None,
            givens_sin: None,
            tree_bias: None,
            block_start: 0,
            block_cols: 0,
            output_gate: None,
            output_awq_scale: None,
            output: &x,
            slots: None,
        };
        let q8 = plan(KvWriteQ8_0Batched, AttnQ8_0KvBatchedMasked, 8);
        assert_eq!(slot_route(&q8, &io).map(|r| r.0).ok(), Some(SlotTier::Q8));
        let refusal = |plan: &KvTierPlan, io: &AttnParams| match slot_route(plan, io) {
            Err(DispatchError::Hip(m)) => m,
            _ => panic!("expected a refusal"),
        };
        let hfq4 = plan(KvWriteHfq4, AttnHfq4Kv, 8);
        assert!(refusal(&hfq4, &io).contains("no descriptor-aware kernels"));
        // The slot writer stores fwht V at Q8_0 only: a lloyd V must not run.
        let lloyd3 = plan(KvWriteAsym3FwhtBatched, AttnFlashAsym3FwhtBatchedMasked, 3);
        assert!(refusal(&lloyd3, &io).contains("Q8_0 only"));
        // fwht has no hd512 tile (Gemma 4 full layers); refused, not asserted.
        let fwht4 = plan(KvWriteAsym4FwhtBatched, AttnFlashAsym4FwhtBatchedMasked, 8);
        let hd = |head_dim| AttnParams { head_dim, ..io };
        assert!(refusal(&fwht4, &hd(512)).contains("head_dim"));
        assert_eq!(
            slot_route(&fwht4, &hd(256)).map(|r| r.0).ok(),
            Some(SlotTier::Fwht4)
        );
        // fp8 pins 32 lanes x 8 dims per head: head_dim 256 only, matching
        // the KV pool's allocation gate.
        let fp8 = plan(KvWriteFp8E4m3Batched, AttnFp8E4m3KvBatchedMasked, 8);
        assert!(refusal(&fp8, &hd(128)).contains("head_dim"));
        assert!(refusal(&fp8, &hd(512)).contains("head_dim"));
        assert_eq!(
            slot_route(&fp8, &hd(256)).map(|r| r.0).ok(),
            Some(SlotTier::Fp8)
        );
        let tree = AttnParams {
            tree_bias: Some(&x),
            ..io
        };
        assert!(refusal(&q8, &tree).contains("tree verify"));
        let no_positions = AttnParams {
            positions: None,
            ..io
        };
        assert!(refusal(&q8, &no_positions).contains("positions"));
        let no_ctx = AttnParams {
            max_ctx_len: 0,
            ..io
        };
        assert!(refusal(&q8, &no_ctx).contains("max_ctx_len"));
        let too_much_ctx = AttnParams {
            max_ctx_len: 9,
            ..io
        };
        assert!(refusal(&q8, &too_much_ctx).contains("physical_cap"));
        assert_eq!(
            slot_route(
                &q8,
                &AttnParams {
                    head_dim: 512,
                    ..io
                }
            )
            .map(|r| r.0)
            .ok(),
            Some(SlotTier::Q8)
        );
        for head_dim in [0, 31, 544] {
            assert!(refusal(&q8, &AttnParams { head_dim, ..io }).contains("head_dim"));
        }
        for (n_heads, n_kv_heads) in [(0, 1), (4, 0), (3, 2)] {
            assert!(refusal(
                &q8,
                &AttnParams {
                    n_heads,
                    n_kv_heads,
                    ..io
                }
            )
            .contains("geometry"));
        }
        assert!(refusal(
            &q8,
            &AttnParams {
                output_gate: Some(&x),
                ..io
            }
        )
        .contains("output_gate"));
        assert!(refusal(
            &q8,
            &AttnParams {
                output_awq_scale: Some(&x),
                ..io
            }
        )
        .contains("output_awq_scale"));
        let raw = GpuTensor {
            buf: unsafe { DeviceBuffer::from_raw(0x4000usize as *mut std::ffi::c_void, 4) },
            shape: vec![4],
            dtype: DType::Raw,
        };
        assert!(refusal(&q8, &AttnParams { q: &raw, ..io }).contains("Raw Q"));

        // Four Raw row indices occupy 16 bytes, not four elements.
        let raw = |bytes| GpuTensor {
            buf: unsafe { DeviceBuffer::from_raw(0x5000usize as *mut std::ffi::c_void, bytes) },
            shape: vec![bytes],
            dtype: DType::Raw,
        };
        let f32_buf = |bytes: usize| GpuTensor {
            dtype: DType::F32,
            shape: vec![bytes.div_ceil(4)],
            ..raw(bytes)
        };
        let full = f32_buf(512);
        let short = f32_buf(511);
        let io = AttnParams {
            q: &full,
            k: &full,
            v: &full,
            output: &full,
            ..io
        };
        let check =
            |params: &AttnParams, write| validate_slot_rows(params, q8.attend_key, write).is_ok();
        let half = GpuTensor {
            dtype: DType::F16,
            shape: vec![128],
            ..raw(512)
        };
        for write in [false, true] {
            assert!(check(&io, write));
            assert!(!check(&AttnParams { q: &short, ..io }, write));
            assert!(!check(
                &AttnParams {
                    output: &short,
                    ..io
                },
                write
            ));
            assert!(!check(&AttnParams { q: &half, ..io }, write));
            assert_eq!(check(&AttnParams { k: &short, ..io }, write), !write);
            assert_eq!(check(&AttnParams { v: &short, ..io }, write), !write);
        }
        for (key, bytes) in [(fwht4.attend_key, 512), (lloyd3.attend_key, 1024)] {
            let signs = f32_buf(bytes);
            let small = f32_buf(bytes - 1);
            let signed = AttnParams {
                givens_cos: Some(&signs),
                givens_sin: Some(&signs),
                ..io
            };
            assert!(validate_slot_rows(&signed, key, true).is_ok());
            assert!(validate_slot_rows(
                &AttnParams {
                    givens_cos: Some(&small),
                    ..signed
                },
                key,
                false
            )
            .is_err());
            assert!(validate_slot_rows(
                &AttnParams {
                    givens_sin: Some(&small),
                    ..signed
                },
                key,
                true
            )
            .is_err());
        }
        let plane = raw(34);
        let small = raw(33);
        let fp8 = AttnParams {
            k_cache: &plane,
            v_cache: &plane,
            ..io
        };
        let key = AttnFp8E4m3KvBatchedMasked;
        assert!(validate_slot_rows(&fp8, key, true).is_ok());
        assert!(validate_slot_rows(
            &AttnParams {
                k_cache: &small,
                ..fp8
            },
            key,
            true
        )
        .is_err());
        assert!(validate_slot_rows(
            &AttnParams {
                v_cache: &small,
                ..fp8
            },
            key,
            true
        )
        .is_err());
        let wide = f32_buf(1024);
        let indices = raw(32);
        let slots = AttnSlots {
            row_slot: &indices,
            slot_descs: &indices,
        };
        let grouped = AttnParams {
            n_heads: 2,
            q: &wide,
            output: &wide,
            positions: Some(&indices),
            flash_partials: Some(&wide),
            ..io
        };
        let accepts = |params: &AttnParams, write| {
            validate_slot_buffers(&q8, params, slots, 128, write).is_ok()
        };
        for write in [false, true] {
            assert!(accepts(&grouped, write));
            assert!(!accepts(
                &AttnParams {
                    q: &full,
                    ..grouped
                },
                write
            ));
            assert!(!accepts(
                &AttnParams {
                    output: &full,
                    ..grouped
                },
                write
            ));
            assert_eq!(
                accepts(
                    &AttnParams {
                        k: &half,
                        ..grouped
                    },
                    write
                ),
                !write
            );
            assert_eq!(
                accepts(
                    &AttnParams {
                        v: &short,
                        ..grouped
                    },
                    write
                ),
                !write
            );
        }
        let valid = |pos, rows, desc, scratch, elements| {
            let positions = raw(pos);
            let row_slot = raw(rows);
            let slot_descs = raw(desc);
            let slots = AttnSlots {
                row_slot: &row_slot,
                slot_descs: &slot_descs,
            };
            let partials = GpuTensor {
                shape: vec![elements],
                dtype: DType::F32,
                ..raw(scratch)
            };
            let params = AttnParams {
                positions: Some(&positions),
                flash_partials: Some(&partials),
                ..io
            };
            validate_slot_buffers(&q8, &params, slots, 128, true).is_ok()
        };
        assert!(valid(16, 16, 32, 136, 34));
        assert!(!valid(15, 16, 32, 136, 34));
        assert!(!valid(16, 15, 32, 136, 34));
        assert!(!valid(16, 16, 31, 136, 34));
        assert!(!valid(16, 16, 32, 135, 34));
        assert!(!valid(16, 16, 32, 132, 33));
        assert!(!valid(16, 16, 32, 136, 35));
    }

    fn gfx1100_split_model() -> Gfx1100SplitVerifyModel<'static> {
        Gfx1100SplitVerifyModel {
            arch: "gfx1100",
            verify_attn: true,
            split_verify: true,
            num_experts: 0,
            n_heads: 24,
            n_kv_heads: 4,
            head_dim: 256,
            resolved_min_ctx: Some(4_096),
        }
    }

    #[test]
    fn gfx1100_split_verify_model_envelope_is_fail_closed() {
        assert_eq!(
            gfx1100_split_verify_min_ctx(&gfx1100_split_model()),
            Some(4_096)
        );
        for model in [
            Gfx1100SplitVerifyModel {
                arch: "gfx1151",
                ..gfx1100_split_model()
            },
            Gfx1100SplitVerifyModel {
                verify_attn: false,
                ..gfx1100_split_model()
            },
            Gfx1100SplitVerifyModel {
                split_verify: false,
                ..gfx1100_split_model()
            },
            Gfx1100SplitVerifyModel {
                num_experts: 128,
                ..gfx1100_split_model()
            },
            Gfx1100SplitVerifyModel {
                n_heads: 32,
                ..gfx1100_split_model()
            },
        ] {
            assert_eq!(gfx1100_split_verify_min_ctx(&model), None, "{model:?}");
        }
    }

    #[test]
    fn gfx1100_split_verify_threshold_clamps_to_measured_crossover() {
        assert_eq!(
            gfx1100_split_verify_min_ctx(&Gfx1100SplitVerifyModel {
                resolved_min_ctx: Some(1),
                ..gfx1100_split_model()
            }),
            Some(4_096)
        );
        assert_eq!(
            gfx1100_split_verify_min_ctx(&Gfx1100SplitVerifyModel {
                resolved_min_ctx: Some(8_192),
                ..gfx1100_split_model()
            }),
            Some(8_192)
        );
        assert_eq!(
            gfx1100_split_verify_min_ctx(&Gfx1100SplitVerifyModel {
                resolved_min_ctx: None,
                ..gfx1100_split_model()
            }),
            None
        );
    }

    #[test]
    fn gfx1100_split_verify_route_checks_q8_batch_context_and_workspace() {
        let need = rdna_compute::attention::gfx1100_q8_fa2_split_partials_len(16, 24, 256)
            .expect("fixed production shape");
        let admitted = Gfx1100SplitVerifyRoute {
            model: gfx1100_split_model(),
            quant_q8: true,
            kv_vmm: true,
            batch_size: 16,
            logical_ctx_len: 4_097,
            flash_partials_numel: need,
        };
        assert!(gfx1100_split_verify_admitted(&admitted));
        assert!(!gfx1100_split_verify_admitted(&Gfx1100SplitVerifyRoute {
            kv_vmm: false,
            ..admitted
        }));
        assert!(!gfx1100_split_verify_admitted(&Gfx1100SplitVerifyRoute {
            quant_q8: false,
            ..admitted
        }));
        assert!(!gfx1100_split_verify_admitted(&Gfx1100SplitVerifyRoute {
            batch_size: 3,
            ..admitted
        }));
        assert!(!gfx1100_split_verify_admitted(&Gfx1100SplitVerifyRoute {
            logical_ctx_len: 4_096,
            ..admitted
        }));
        assert!(!gfx1100_split_verify_admitted(&Gfx1100SplitVerifyRoute {
            flash_partials_numel: need - 1,
            ..admitted
        }));
    }

    #[test]
    fn ck_packed_prefill_requires_exact_contiguous_prefix_extent() {
        assert!(is_contiguous_prefill_prefix(0, 512, 512));
        assert!(is_contiguous_prefill_prefix(2048, 512, 2560));
        assert!(!is_contiguous_prefill_prefix(2048, 512, 4096));
        assert!(!is_contiguous_prefill_prefix(usize::MAX, 2, usize::MAX));
    }

    #[test]
    fn native_asym4_wmma_requires_complete_rows_and_one_tile_of_partials() {
        let per_row = 24 * 12 * (2 + 256);
        assert!(native_asym4_wmma_eligible(
            512,
            16 * per_row,
            24,
            1536,
            256,
            128,
        ));
        assert!(!native_asym4_wmma_eligible(
            510,
            16 * per_row,
            24,
            1536,
            256,
            128,
        ));
        assert!(!native_asym4_wmma_eligible(
            512,
            16 * per_row - 1,
            24,
            1536,
            256,
            128,
        ));
    }

    fn native_fp8q_base() -> NativeFp8QAdmission {
        NativeFp8QAdmission {
            attend_native: true,
            write_native: true,
            arch_gfx1201: true,
            fa2_prefill: true,
            prep_fp8q: true,
            qresident: true,
            qresident_v2: true,
            v_mode_8: true,
            full_window: true,
            no_givens: true,
            q_raw: true,
            out_f32: true,
            no_gate: true,
            no_awq: true,
            no_tree: true,
            no_block: true,
            no_verify_tile: true,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            batch_size: 8192,
            pos: 0,
            max_ctx_len: 8192,
            physical_cap: 16032,
            q_numel: 8192 * 16 * 260,
            q_buf_bytes: 8192 * 16 * 260,
            out_numel: 8192 * 16 * 256,
        }
    }

    fn native_fp8q_with_batch(
        batch_size: usize,
        max_ctx_len: usize,
        pos: usize,
    ) -> NativeFp8QAdmission {
        let mut admission = native_fp8q_base();
        admission.batch_size = batch_size;
        admission.max_ctx_len = max_ctx_len;
        admission.pos = pos;
        admission.q_numel = batch_size * 16 * 260;
        admission.q_buf_bytes = batch_size * 16 * 260;
        admission.out_numel = batch_size * 16 * 256;
        admission
    }

    #[test]
    fn native_fp8q_admits_valid_general_shapes() {
        // Production prefill plus the general tails the actual H16 producer
        // emits (522-row whole packet caller, tiny effective tails, ragged
        // 511/513 and sub-64 rows): none requires a whole-512 multiple.
        for (batch_size, max_ctx_len) in [
            (8192, 8192),
            (522, 522),
            (2, 2),
            (7, 7),
            (17, 64),
            (63, 128),
            (511, 511),
            (513, 1024),
        ] {
            let pos = max_ctx_len - batch_size;
            assert!(
                native_fp8q_h16_admitted(&native_fp8q_with_batch(batch_size, max_ctx_len, pos)),
                "batch {batch_size} ctx {max_ctx_len}"
            );
        }
    }

    #[test]
    fn native_fp8q_rejects_decode_and_bad_geometry() {
        let mut decode = native_fp8q_with_batch(1, 1, 0);
        assert!(!native_fp8q_h16_admitted(&decode));
        decode.batch_size = 1;
        decode.max_ctx_len = 64;
        decode.pos = 63;
        decode.q_numel = 16 * 260;
        decode.q_buf_bytes = 16 * 260;
        decode.out_numel = 16 * 256;
        assert!(!native_fp8q_h16_admitted(&decode));
        let mut zero_ctx = native_fp8q_with_batch(2, 2, 0);
        zero_ctx.max_ctx_len = 0;
        assert!(!native_fp8q_h16_admitted(&zero_ctx));
        for (n_heads, n_kv_heads, head_dim) in [(24, 4, 256), (16, 4, 256), (16, 2, 128)] {
            let mut wrong = native_fp8q_base();
            wrong.n_heads = n_heads;
            wrong.n_kv_heads = n_kv_heads;
            wrong.head_dim = head_dim;
            assert!(
                !native_fp8q_h16_admitted(&wrong),
                "{n_heads}/{n_kv_heads}/{head_dim}"
            );
        }
        let mut oversize = native_fp8q_with_batch(32768, 32768, 0);
        oversize.batch_size = 32769;
        oversize.max_ctx_len = 32769;
        oversize.q_numel = 32769 * 16 * 260;
        oversize.q_buf_bytes = oversize.q_numel;
        oversize.out_numel = 32769 * 16 * 256;
        assert!(!native_fp8q_h16_admitted(&oversize));
        let mut oversize_ctx = native_fp8q_base();
        oversize_ctx.max_ctx_len = 262_145;
        assert!(!native_fp8q_h16_admitted(&oversize_ctx));
    }

    #[test]
    fn native_fp8q_rejects_wrong_keys_flags_and_layout() {
        let mutates: [fn(&mut NativeFp8QAdmission); 17] = [
            |a: &mut NativeFp8QAdmission| a.attend_native = false,
            |a: &mut NativeFp8QAdmission| a.write_native = false,
            |a: &mut NativeFp8QAdmission| a.arch_gfx1201 = false,
            |a: &mut NativeFp8QAdmission| a.fa2_prefill = false,
            |a: &mut NativeFp8QAdmission| a.prep_fp8q = false,
            |a: &mut NativeFp8QAdmission| a.qresident = false,
            |a: &mut NativeFp8QAdmission| a.qresident_v2 = false,
            |a: &mut NativeFp8QAdmission| a.v_mode_8 = false,
            |a: &mut NativeFp8QAdmission| a.full_window = false,
            |a: &mut NativeFp8QAdmission| a.no_givens = false,
            |a: &mut NativeFp8QAdmission| a.q_raw = false,
            |a: &mut NativeFp8QAdmission| a.out_f32 = false,
            |a: &mut NativeFp8QAdmission| a.no_gate = false,
            |a: &mut NativeFp8QAdmission| a.no_awq = false,
            |a: &mut NativeFp8QAdmission| a.no_tree = false,
            |a: &mut NativeFp8QAdmission| a.no_block = false,
            |a: &mut NativeFp8QAdmission| a.no_verify_tile = false,
        ];
        for mutate in mutates {
            let mut admission = native_fp8q_base();
            mutate(&mut admission);
            assert!(!native_fp8q_h16_admitted(&admission));
        }
    }

    #[test]
    fn native_fp8q_rejects_encoding_and_context_extents() {
        // PM Raw Q16 view reinterpreted as QP: logical extent is the Q16 plane,
        // never the full batch*heads*(D+4) total.
        let mut q16 = native_fp8q_base();
        q16.q_numel = 8192 * 16 * 256;
        assert!(!native_fp8q_h16_admitted(&q16));
        // Truncated two-plane QP: one byte short of the checked total.
        let mut truncated = native_fp8q_base();
        truncated.q_numel -= 1;
        truncated.q_buf_bytes -= 1;
        assert!(!native_fp8q_h16_admitted(&truncated));
        // Short F32 output plane.
        let mut short_out = native_fp8q_base();
        short_out.out_numel -= 1;
        assert!(!native_fp8q_h16_admitted(&short_out));
        // Context overflow: pos + batch != max_ctx, and ctx beyond the cap.
        let mut end = native_fp8q_base();
        end.pos = 1;
        assert!(!native_fp8q_h16_admitted(&end));
        let mut cap = native_fp8q_base();
        cap.physical_cap = 8191;
        assert!(!native_fp8q_h16_admitted(&cap));
    }

    #[test]
    fn gfx12_query16_default_envelope_is_conservative() {
        // 128 query-tile/head workgroups: admitted at both head-count shapes.
        assert!(gfx12_query16_default_eligible(8, 256, 256, 8_192));
        assert!(gfx12_query16_default_eligible(4, 256, 512, 32_768));

        // 120 workgroups, short context, long context, and unvalidated HD.
        assert!(!gfx12_query16_default_eligible(8, 256, 240, 8_192));
        assert!(!gfx12_query16_default_eligible(8, 256, 256, 255));
        assert!(!gfx12_query16_default_eligible(8, 256, 256, 32_769));
        assert!(!gfx12_query16_default_eligible(8, 192, 256, 8_192));
    }

    #[test]
    fn gfx12_query16_never_routes_speculative_verify() {
        let standard = DispatchCtx::for_test("gfx1201");
        let speculative = DispatchCtx::for_test("gfx1201")
            .with_workload(crate::context::DispatchWorkload::SpeculativeVerify);

        assert!(gfx12_query16_workload_eligible(&standard));
        assert!(!gfx12_query16_workload_eligible(&speculative));
    }

    #[test]
    fn gfx12_query16_arch_default_admits_only_measured_r9700_target() {
        // Default admission is measured only on gfx1201 (R9700). Sibling gfx1200,
        // gfx11, and unknown gfx12-looking atoms stay opt-in-only.
        assert!(gfx12_query16_arch_default_eligible("gfx1201"));
        assert!(!gfx12_query16_arch_default_eligible("gfx1200"));
        assert!(!gfx12_query16_arch_default_eligible("gfx1100"));
        assert!(!gfx12_query16_arch_default_eligible("gfx1202"));
    }

    /// Bidirectional completeness check for `dispatch_kv_write`.
    /// Every registered KV write key must have an arm, and every arm key
    /// must be registered.
    #[test]
    fn dispatch_kv_write_has_arms_for_all_registered_keys() {
        let family = AttentionFamily::new();
        let ctx = DispatchCtx::for_test("gfx1100");
        // Native fp8 keys are IsGfx1201-gated: they only resolve on gfx1201.
        let ctx_fp8 = DispatchCtx::for_test("gfx1201");
        let ctx_for = |key: KernelKey| {
            if matches!(
                key,
                KernelKey::KvWriteFp8E4m3 | KernelKey::KvWriteFp8E4m3Batched
            ) {
                &ctx_fp8
            } else {
                &ctx
            }
        };

        let dispatched_set: std::collections::HashSet<KernelKey> =
            DISPATCHED_KV_WRITE_KEYS.iter().copied().collect();

        // Forward: every dispatched key must resolve (no stale entries).
        for &key in DISPATCHED_KV_WRITE_KEYS {
            let batch = if is_batched_kv_key(key) { 16 } else { 1 };
            let shape = ShapeInfo {
                batch_size: batch,
                head_dim: 128,
                m: 0,
                is_tree: false,
            };
            assert!(
                family.resolve(key, ctx_for(key), Some(&shape)).is_ok(),
                "DISPATCHED_KV_WRITE_KEYS contains {:?} but it is NOT registered — stale entry",
                key
            );
        }

        // Reverse: every registered KV write key must be in the dispatched set.
        for key in family.registry().all_keys() {
            if !is_kv_write_key(key) {
                continue;
            }
            let batch = if is_batched_kv_key(key) { 16 } else { 1 };
            let shape = ShapeInfo {
                batch_size: batch,
                head_dim: 128,
                m: 0,
                is_tree: false,
            };
            if family.resolve(key, ctx_for(key), Some(&shape)).is_ok() {
                assert!(
                    dispatched_set.contains(&key),
                    "registered KV write key {:?} is not in DISPATCHED_KV_WRITE_KEYS — missing dispatch arm",
                    key
                );
            }
        }
    }

    /// Helper: is this *any* KV write key (single-token or batched)?
    fn is_kv_write_key(key: KernelKey) -> bool {
        use KernelKey::*;
        matches!(
            key,
            KvWriteF32
                | KvWriteQ8_0
                | KvWriteBf16
                | KvWriteBf16Batched
                | KvWriteFp8E4m3
                | KvWriteFp8E4m3Batched
                | KvWriteAsym4Fwht
                | KvWriteAsym3Fwht
                | KvWriteAsym2Fwht
                | KvWriteAsym4FwhtBatched
                | KvWriteAsym3FwhtBatched
                | KvWriteAsym2FwhtBatched
                | KvWriteQ8_0Batched
                | KvWriteFp8E4m3Batched
                | KvWriteHfq4
                | KvWriteQ4
                | KvWriteInt8c
                | KvWriteHfq8
        )
    }

    /// Helper: is this key a batched KV write key?
    fn is_batched_kv_key(key: KernelKey) -> bool {
        use KernelKey::*;
        matches!(key, |KvWriteAsym4FwhtBatched| KvWriteAsym3FwhtBatched
            | KvWriteAsym2FwhtBatched
            | KvWriteQ8_0Batched
            | KvWriteBf16Batched
            | KvWriteFp8E4m3Batched)
    }

    /// Helper: is this key a full-attention key (vision / DFlash, no KV cache)?
    fn is_full_attn_key(key: KernelKey) -> bool {
        use KernelKey::*;
        matches!(
            key,
            AttnFullF16 | AttnFullF32 | AttnFullF16Causal | AttnFullF32Causal
        )
    }

    /// Bidirectional completeness check for `dispatch_attend`.
    #[test]
    fn dispatch_attend_has_arms_for_all_registered_keys() {
        let family = AttentionFamily::new();
        let ctx = DispatchCtx::for_test("gfx1100");
        // Native fp8 attend keys are IsGfx1201-gated: they only resolve on gfx1201.
        let ctx_fp8 = DispatchCtx::for_test("gfx1201");
        let ctx_for = |key: KernelKey| {
            if matches!(
                key,
                KernelKey::AttnFp8E4m3Kv
                    | KernelKey::AttnFlashFp8E4m3
                    | KernelKey::AttnFp8E4m3KvBatchedMasked
            ) {
                &ctx_fp8
            } else {
                &ctx
            }
        };

        let dispatched_set: std::collections::HashSet<KernelKey> =
            DISPATCHED_ATTEND_KEYS.iter().copied().collect();

        // Forward: every dispatched key must resolve (no stale entries).
        for &key in DISPATCHED_ATTEND_KEYS {
            // Single-token keys resolve at batch_size=1, batched at batch_size>1
            let batch = if is_batched_key(key) { 16 } else { 1 };
            let shape = ShapeInfo {
                batch_size: batch,
                head_dim: 128,
                m: 0,
                is_tree: false,
            };
            assert!(
                family.resolve(key, ctx_for(key), Some(&shape)).is_ok(),
                "DISPATCHED_ATTEND_KEYS contains {:?} but it is NOT registered — stale entry",
                key
            );
        }

        // Reverse: every registered attend key must be in the dispatched set.
        for key in family.registry().all_keys() {
            if is_kv_write_key(key) {
                continue;
            } // skip KV write keys
            if is_full_attn_key(key) {
                continue;
            } // skip full-attention keys (separate dispatch)
            let batch = if is_batched_key(key) { 16 } else { 1 };
            let shape = ShapeInfo {
                batch_size: batch,
                head_dim: 128,
                m: 0,
                is_tree: false,
            };
            if family.resolve(key, ctx_for(key), Some(&shape)).is_ok() {
                assert!(
                    dispatched_set.contains(&key),
                    "registered attend key {:?} is not in DISPATCHED_ATTEND_KEYS — missing dispatch arm",
                    key
                );
            }
        }
    }

    /// Helper: is this key a batched key (needs batch_size > 1 to resolve)?
    fn is_batched_key(key: KernelKey) -> bool {
        use KernelKey::*;
        matches!(
            key,
            |AttnFlashAsym4FwhtBatchedMasked| AttnFlashAsym3FwhtBatchedMasked
                | AttnFlashAsym2FwhtBatched
                | AttnQ8_0KvBatchedMasked
                | AttnQ8_0KvBatchedMaskedWindowed
                | AttnBf16KvBatchedMaskedWindowed
                | AttnFp8E4m3KvBatchedMasked
                | AttnBf16KvBatchedMasked
        )
    }

    /// Tile-variant completeness: every registered `(key, tile)` pair must
    /// have a dispatch arm in `dispatch_attend`. Catches the case where a
    /// tile variant is registered in the table but `dispatch_attend`'s
    /// nested `match tile { ... }` has no arm for it.
    #[test]
    fn all_registered_tile_variants_have_dispatch_arms() {
        use std::collections::HashSet;
        let family = AttentionFamily::new();

        // Collect all tile variants that actually fire (non-None, non-dead).
        let mut tile_keys: HashSet<TileImpl> = HashSet::new();
        for key in family.registry().all_keys() {
            if is_kv_write_key(key) {
                continue;
            }
            for variant in family.registry().variants_for(key) {
                if variant.tile != TileImpl::None {
                    tile_keys.insert(variant.tile);
                }
            }
        }

        // Tile variants with dispatch arms. This array must be updated when
        // new tile variants are registered.
        let dispatched_tiles: HashSet<TileImpl> = [
            TileImpl::DflashV5,
            TileImpl::DflashV5Gfx12,
            TileImpl::DflashN128,
            TileImpl::DflashN64,
            TileImpl::DflashM32,
            TileImpl::DflashWmmaF32,
            TileImpl::DflashScalar,
            TileImpl::DflashV3Causal,
            TileImpl::DflashV3CausalGfx12,
            TileImpl::CausalScalar,
        ]
        .into_iter()
        .collect();

        // Forward: every dispatched tile must be registered.
        for tile in &dispatched_tiles {
            assert!(
                tile_keys.contains(tile),
                "dispatched tile {:?} is not registered in any attention variant",
                tile
            );
        }

        // Reverse: every registered non-None tile must have an arm.
        for tile in &tile_keys {
            assert!(
                dispatched_tiles.contains(tile),
                "registered tile {:?} has no dispatch arm in dispatch_attend — add an arm or remove the registration",
                tile
            );
        }
    }

    /// C5 [F24]: DISPATCHED_FULL_ATTENTION_KEYS covers all 4 full-attention keys
    /// and each is registered in the attention table.
    #[test]
    fn dispatched_full_attention_keys_cover_all_variants() {
        use std::collections::HashSet;
        let family = AttentionFamily::new();
        let registered: HashSet<KernelKey> = family.registry().all_keys().into_iter().collect();
        for key in DISPATCHED_FULL_ATTENTION_KEYS {
            assert!(
                registered.contains(key),
                "DISPATCHED_FULL_ATTENTION_KEYS contains {:?} but it is not registered in the attention table",
                key
            );
        }
    }
}
