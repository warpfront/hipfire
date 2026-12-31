// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Chunked multi-row prefill for LFM3. One shared forward runs a prompt
//! chunk of up to [`PREFILL_CHUNK`] rows: projections, per-row RoPE
//! (HIPF-1626), windowed Q8 KV append + attention with per-row causal bounds,
//! and a sequential short-conv scan that advances each row's lane ring one
//! token per row. Rows of one lane must be contiguous with consecutive
//! ascending positions, so the conv scan and the causal attention reproduce
//! the singleton prefill.
//!
//! Two drivers use the same forward:
//! * [`prefill_resident_chunk`] runs a chunk on the resident state (engine
//!   loop prompt epochs of more than one row).
//! * [`prefill_joint`] prefills cold prompts straight into their own lanes,
//!   several lanes per shared forward (concurrent prefill admission).
//!
//! Exact modes (`serve.batch_exact` other than off) keep the singleton
//! cadence: the engine loop cuts prompt epochs at one row there, and the
//! runtime admits joint prefill only with the exact mode off.
//!
//! HIPF-2221: in mode `off` the forward must reproduce the singleton decode
//! arithmetic bitwise per row, because the conc lane gate keeps k=1 engine
//! tokens token-exact against legacy. [`PrefillOps`] routes each op either
//! through its batched kernel or through a per-row replay of the singleton
//! decode op; the oracle proves which batched ops hold the bitwise property
//! and the default route keeps only those batched.

use crate::config::{Lfm3Config, MixerKind};
use crate::lanes::{batched_project, full_mask, i32_bytes, LaneState};
use crate::lfm3::{AttnWeights, ConvWeights, Lfm3State, Lfm3Weights, Mixer};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::attention::AttnParams;
use hipfire_dispatch::families::kv_tier::{KvTierInputs, KvTierPlan};
use hipfire_dispatch::pipeline::{execute_steps, Step};
use hipfire_runtime::llama::{
    embedding_lookup_dispatch, weight_gemv, weight_gemv_rows_exact, EmbeddingFormat, KvCache,
    KvCacheExt, WeightTensor,
};
use hipfire_runtime::mesh_family::DecodeOut;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Maximum rows of one chunked prefill forward (64-bit active-mask bound).
pub const PREFILL_CHUNK: usize = 64;

/// Flash-partials rows the scratch holds per head-tile strand, mirroring
/// `Lfm3State`'s allocation (lfm3.rs `FLASH_PREFILL_SUBBATCH`).
const FLASH_PREFILL_SUBBATCH: usize = 64;

type Result<T> = std::result::Result<T, String>;

/// How one chunked-prefill projection runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PrefillProject {
    /// The dispatcher-entry batched GEMM ladder (the HIPF-2149 route).
    Batched,
    /// Row-exact multi-row GEMV: Q8_0 weights share one weight read across up
    /// to 16 rows (`gemv_q8_0_rows_exact`); every other dtype replays the
    /// singleton GEMV per row. Each output row is bitwise the singleton
    /// decode row for that input row.
    RowsExact,
    /// The singleton GEMV once per row.
    Singleton,
}

/// Op routing of one chunked prefill forward.
///
/// Every mode that keeps an op batched must reproduce the singleton decode
/// arithmetic bitwise per row. The modes exist so the oracle can prove which
/// batched ops hold that property (HIPF-2221); the default route keeps only
/// the proven ones batched.
#[derive(Clone, Copy, Debug)]
pub struct PrefillOps {
    pub project: PrefillProject,
    /// Batched masked windowed attention over the whole chunk, or a per-row
    /// replay of the singleton flash route.
    pub batched_attention: bool,
    /// Batched RoPE over the chunk, or the singleton RoPE per row.
    pub batched_rope: bool,
    /// Batched masked Q8 KV write, or the singleton KV write per row.
    pub batched_kv_write: bool,
    /// Batched trunk norms and residuals, or the singleton norm + add per row.
    pub batched_norms: bool,
    /// Batched embedding gather, or the singleton lookup per row.
    pub batched_embed: bool,
}

impl PrefillOps {
    /// Every op batched: the HIPF-2149 route.
    pub const ALL_BATCHED: Self = Self {
        project: PrefillProject::Batched,
        batched_attention: true,
        batched_rope: true,
        batched_kv_write: true,
        batched_norms: true,
        batched_embed: true,
    };

    /// Every op replays the singleton decode per row: bitwise by construction.
    pub const ALL_SINGLETON: Self = Self {
        project: PrefillProject::Singleton,
        batched_attention: false,
        batched_rope: false,
        batched_kv_write: false,
        batched_norms: false,
        batched_embed: false,
    };
}

impl Default for PrefillOps {
    fn default() -> Self {
        // HIPF-2221 fix route. Each batched op below is proven bitwise per row
        // against the singleton replay by `lfm3_chunked_prefill_oracle` in
        // mode off (max_abs == 0 for logits, conv rings and KV state).
        Self {
            project: PrefillProject::RowsExact,
            batched_attention: false,
            batched_rope: true,
            batched_kv_write: true,
            batched_norms: true,
            batched_embed: true,
        }
    }
}

/// Scratch for one chunked prefill forward, sized for [`PREFILL_CHUNK`] rows.
///
/// The buffers are owned here; the per-call views are non-owning. `logits`
/// holds one head output row for the joint driver's per-lane downloads.
pub struct PrefillScratch {
    owned: Vec<GpuTensor>,
    tokens: GpuTensor,
    positions: GpuTensor,
    row_lanes: GpuTensor,
    h: GpuTensor,
    tmp: GpuTensor,
    fa_q: GpuTensor,
    fa_k: GpuTensor,
    fa_v: GpuTensor,
    fa_attn_out: GpuTensor,
    fa_gate: GpuTensor,
    conv_bcx: GpuTensor,
    conv_y: GpuTensor,
    ffn_tmp: GpuTensor,
    dense_gate: GpuTensor,
    dense_up: GpuTensor,
    dense_act: GpuTensor,
    proj_out: GpuTensor,
    sandwich_buf: GpuTensor,
    final_norm_buf: GpuTensor,
    rotation: GpuTensor,
    logits: GpuTensor,
    /// Device i32 position scalar for the per-row singleton replays.
    pos_buf: hip_bridge::DeviceBuffer,
    /// Flash-attention partials for the per-row singleton attention replay,
    /// sized like `Lfm3State`'s for `kv_capacity` rows.
    flash_partials: GpuTensor,
    /// The KV row capacity the scratch was sized for.
    kv_capacity: usize,
}

/// Per-row width of the rotation scratch.
fn rotation_width(cfg: &Lfm3Config) -> usize {
    cfg.hidden_size.max(cfg.intermediate_size).max(cfg.q_dim())
}

impl PrefillScratch {
    /// Allocate the chunk scratch. Frees the whole prefix on failure.
    ///
    /// `kv_capacity` is the KV row capacity of the states the scratch serves
    /// (the resident state's `max_seq`, equal to the lane capacity); it sizes
    /// the flash-partials buffer of the per-row attention replay.
    pub fn new(gpu: &mut Gpu, cfg: &Lfm3Config, kv_capacity: usize) -> Result<Self> {
        if cfg.hidden_size == 0
            || cfg.vocab_size == 0
            || cfg.head_dim == 0
            || cfg.num_attention_heads == 0
            || cfg.num_key_value_heads == 0
            || cfg.intermediate_size == 0
            || !(2..=8).contains(&cfg.conv_kernel_size)
            || kv_capacity == 0
        {
            return Err("lfm3 prefill scratch has invalid model geometry".into());
        }
        let rows = PREFILL_CHUNK;
        let mut owned: Vec<GpuTensor> = Vec::new();
        // Allocate one owner and return a non-owning full view of it. The
        // macro (not a closure) keeps each borrow of `owned` short.
        macro_rules! alloc {
            ($width:expr) => {{
                let width: usize = $width;
                let size = rows
                    .checked_mul(width)
                    .ok_or("lfm3 prefill scratch extent overflow")?;
                let owner = gpu
                    .zeros(&[size], DType::F32)
                    .map_err(|e| format!("lfm3 prefill scratch: {e:?}"))?;
                let view = owner.try_sub_offset(0, size)?;
                owned.push(owner);
                Ok::<GpuTensor, String>(view)
            }};
        }
        let build = (|| -> Result<Self> {
            let pos_buf = gpu
                .hip
                .malloc(4)
                .map_err(|e| format!("lfm3 prefill scratch pos_buf: {e:?}"))?;
            let partials_elems = cfg
                .num_attention_heads
                .checked_mul(kv_capacity.div_ceil(128))
                .and_then(|n| n.checked_mul(2 + cfg.head_dim))
                .and_then(|n| n.checked_mul(FLASH_PREFILL_SUBBATCH))
                .ok_or("lfm3 prefill scratch partials extent overflow")?;
            let flash_partials = gpu
                .zeros(&[partials_elems], DType::F32)
                .map_err(|e| format!("lfm3 prefill scratch partials: {e:?}"))?;
            Ok(Self {
                tokens: alloc!(1)?,
                positions: alloc!(1)?,
                row_lanes: alloc!(1)?,
                h: alloc!(cfg.hidden_size)?,
                tmp: alloc!(cfg.hidden_size)?,
                fa_q: alloc!(cfg.q_dim())?,
                fa_k: alloc!(cfg.kv_dim())?,
                fa_v: alloc!(cfg.kv_dim())?,
                fa_attn_out: alloc!(cfg.q_dim())?,
                fa_gate: alloc!(cfg.num_attention_heads)?,
                conv_bcx: alloc!(3 * cfg.hidden_size)?,
                conv_y: alloc!(cfg.hidden_size)?,
                ffn_tmp: alloc!(cfg.hidden_size)?,
                dense_gate: alloc!(cfg.intermediate_size)?,
                dense_up: alloc!(cfg.intermediate_size)?,
                dense_act: alloc!(cfg.intermediate_size)?,
                proj_out: alloc!(cfg.hidden_size)?,
                sandwich_buf: alloc!(cfg.hidden_size)?,
                final_norm_buf: alloc!(cfg.hidden_size)?,
                rotation: alloc!(rotation_width(cfg))?,
                logits: {
                    let owner = gpu
                        .zeros(&[cfg.vocab_size], DType::F32)
                        .map_err(|e| format!("lfm3 prefill logits: {e:?}"))?;
                    let view = owner.try_sub_offset(0, cfg.vocab_size)?;
                    owned.push(owner);
                    view
                },
                pos_buf,
                flash_partials,
                kv_capacity,
                owned: Vec::new(),
            })
        })();
        match build {
            Ok(mut scratch) => {
                scratch.owned = owned;
                Ok(scratch)
            }
            Err(error) => {
                for tensor in owned {
                    let _ = gpu.free_tensor(tensor);
                }
                Err(error)
            }
        }
    }

    /// Free all scratch buffers.
    pub fn free_gpu(self, gpu: &mut Gpu) {
        for tensor in self.owned {
            let _ = gpu.free_tensor(tensor);
        }
        let _ = gpu.free_tensor(self.flash_partials);
        let _ = gpu.hip.free(self.pos_buf);
    }
}

/// The conv rings a chunk forward advances, one ring per conv layer.
///
/// The kernels take immutable tensor handles; the rings advance on the GPU.
/// `Resident` is the resident state's rings (row lane 0 only); `Lanes` is the
/// staged per-lane ring views.
enum PrefillConv<'a> {
    Resident(&'a [GpuTensor]),
    Lanes(&'a [Vec<GpuTensor>]),
}

impl PrefillConv<'_> {
    fn lane_count(&self) -> usize {
        match self {
            Self::Resident(_) => 1,
            Self::Lanes(lanes) => lanes.len(),
        }
    }

    fn ring(&self, lane: usize, conv_layer: usize) -> Result<&GpuTensor> {
        match self {
            Self::Resident(rings) => rings
                .get(conv_layer)
                .ok_or_else(|| format!("lfm3 prefill has no conv ring {conv_layer}")),
            Self::Lanes(lanes) => lanes
                .get(lane)
                .and_then(|rings| rings.get(conv_layer))
                .ok_or_else(|| format!("lfm3 prefill lane {lane} has no conv ring {conv_layer}")),
        }
    }
}

/// Validate one chunk's row packing: row count, vocabulary, positions inside
/// the lane capacity, and one contiguous block of consecutive ascending
/// positions per lane (the conv scan and the causal attention need it).
fn validate_prefill_rows(
    cfg: &Lfm3Config,
    tokens: &[u32],
    positions: &[usize],
    row_lanes: &[usize],
    lane_capacity: usize,
    lane_count: usize,
) -> Result<()> {
    let n = tokens.len();
    if n == 0 || n > PREFILL_CHUNK {
        return Err(format!(
            "lfm3 prefill row count {n} outside 1..={PREFILL_CHUNK}"
        ));
    }
    if positions.len() != n || row_lanes.len() != n {
        return Err("lfm3 prefill positions or row lanes differ from the row count".into());
    }
    if tokens.iter().any(|&token| token as usize >= cfg.vocab_size) {
        return Err("lfm3 prefill token is outside the vocabulary".into());
    }
    let mut seen = vec![false; lane_count];
    for row in 0..n {
        let lane = row_lanes[row];
        if lane >= lane_count {
            return Err(format!(
                "lfm3 prefill row {row} maps to invalid lane {lane}"
            ));
        }
        if positions[row] >= lane_capacity {
            return Err(format!(
                "lfm3 prefill position {} exceeds lane capacity {lane_capacity}",
                positions[row]
            ));
        }
        if row > 0 && row_lanes[row] == row_lanes[row - 1] {
            if positions[row] != positions[row - 1] + 1 {
                return Err(format!(
                    "lfm3 prefill lane {lane} rows are not consecutive at row {row}"
                ));
            }
        } else {
            if seen[lane] {
                return Err(format!(
                    "lfm3 prefill lane {lane} appears in two row blocks"
                ));
            }
            seen[lane] = true;
        }
    }
    Ok(())
}

/// One projection of the chunk forward, routed by [`PrefillOps::project`].
///
/// `input` and `output` are row-major `[rows, k]` / `[rows, m]` planes;
/// `rotation` is the FWHT rotation scratch the batched ladder needs.
#[allow(clippy::too_many_arguments)]
fn prefill_project(
    gpu: &mut Gpu,
    ops: PrefillOps,
    weight: &WeightTensor,
    input: &GpuTensor,
    output: &GpuTensor,
    rotation: &GpuTensor,
    rows: usize,
    layer: usize,
    label: &str,
) -> Result<()> {
    match ops.project {
        PrefillProject::Batched => {
            let ctx = DispatchCtx::new(gpu);
            batched_project(
                gpu, &ctx, weight, input, output, rotation, rows, layer, label,
            )
        }
        PrefillProject::RowsExact => weight_gemv_rows_exact(gpu, weight, input, output, rows)
            .map_err(|e| format!("lfm3 prefill L{layer} {label}: {e:?}")),
        PrefillProject::Singleton => {
            for row in 0..rows {
                let x_row = input.try_sub_offset(row * weight.k, weight.k)?;
                let y_row = output.try_sub_offset(row * weight.m, weight.m)?;
                weight_gemv(gpu, weight, &x_row, &y_row)
                    .map_err(|e| format!("lfm3 prefill L{layer} {label} row {row}: {e}"))?;
            }
            Ok(())
        }
    }
}

/// Run the trunk of one chunk forward: embed, all layers, no head.
///
/// `kv` is the cache the rows append into (resident cache or lane arena);
/// `lane_capacity` is its per-lane row count. `conv` holds the rings the rows
/// advance. All rows are active. The layer loop mirrors `decode_step_inner`
/// op for op so the per-row replay modes reproduce the singleton decode
/// arithmetic bitwise.
#[allow(clippy::too_many_arguments)]
fn prefill_forward(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    scratch: &PrefillScratch,
    gpu: &mut Gpu,
    tokens: &[u32],
    positions: &[usize],
    row_lanes: &[usize],
    kv: &KvCache,
    lane_capacity: usize,
    conv: &PrefillConv<'_>,
    ops: PrefillOps,
) -> Result<()> {
    let n = tokens.len();
    validate_prefill_rows(
        cfg,
        tokens,
        positions,
        row_lanes,
        lane_capacity,
        conv.lane_count(),
    )?;
    if lane_capacity > scratch.kv_capacity {
        return Err(format!(
            "lfm3 prefill lane capacity {lane_capacity} exceeds the scratch capacity {}",
            scratch.kv_capacity
        ));
    }
    let hidden = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let max_ctx_len = positions.iter().max().map(|p| p + 1).unwrap_or(1);

    let host_tokens: Vec<i32> = tokens
        .iter()
        .map(|&t| i32::try_from(t).map_err(|_| "lfm3 prefill token exceeds i32".to_string()))
        .collect::<Result<_>>()?;
    let host_positions: Vec<i32> = positions
        .iter()
        .map(|&p| i32::try_from(p).map_err(|_| "lfm3 prefill position exceeds i32".to_string()))
        .collect::<Result<_>>()?;
    let host_row_lanes: Vec<i32> = row_lanes
        .iter()
        .map(|&l| i32::try_from(l).map_err(|_| "lfm3 prefill lane exceeds i32".to_string()))
        .collect::<Result<_>>()?;
    let tokens_v = scratch.tokens.try_sub_offset(0, n)?;
    let positions_v = scratch.positions.try_sub_offset(0, n)?;
    let row_lanes_v = scratch.row_lanes.try_sub_offset(0, n)?;
    gpu.hip
        .memcpy_htod(&tokens_v.buf, i32_bytes(&host_tokens))
        .map_err(|e| format!("lfm3 prefill token upload: {e:?}"))?;
    gpu.hip
        .memcpy_htod(&positions_v.buf, i32_bytes(&host_positions))
        .map_err(|e| format!("lfm3 prefill position upload: {e:?}"))?;
    gpu.hip
        .memcpy_htod(&row_lanes_v.buf, i32_bytes(&host_row_lanes))
        .map_err(|e| format!("lfm3 prefill lane upload: {e:?}"))?;

    let h = scratch.h.try_sub_offset(0, n * hidden)?;
    if ops.batched_embed {
        match weights.embed_format {
            EmbeddingFormat::Q8_0 => gpu
                .embedding_lookup_q8_batched(&weights.embed, &h, &tokens_v, n, hidden)
                .map_err(|e| format!("lfm3 prefill embedding lookup: {e:?}"))?,
            EmbeddingFormat::HFQ4G256 => gpu
                .embedding_lookup_hfq4g256_batched(&weights.embed, &h, &tokens_v, n, hidden)
                .map_err(|e| format!("lfm3 prefill embedding lookup: {e:?}"))?,
            EmbeddingFormat::F32 => gpu
                .embedding_lookup_f32_batched(&weights.embed, &h, &tokens_v, n, hidden)
                .map_err(|e| format!("lfm3 prefill embedding lookup: {e:?}"))?,
            other => {
                return Err(format!(
                    "lfm3 prefill embedding format {other:?} is unsupported"
                ))
            }
        }
    } else {
        for row in 0..n {
            let h_row = h.try_sub_offset(row * hidden, hidden)?;
            embedding_lookup_dispatch(
                gpu,
                weights.embed_format,
                &weights.embed,
                &h_row,
                tokens[row],
                hidden,
            )
            .map_err(|e| format!("lfm3 prefill embedding row {row}: {e:?}"))?;
        }
    }

    let tmp = scratch.tmp.try_sub_offset(0, n * hidden)?;
    let ffn_tmp = scratch.ffn_tmp.try_sub_offset(0, n * hidden)?;
    let dense_gate = scratch
        .dense_gate
        .try_sub_offset(0, n * cfg.intermediate_size)?;
    let dense_up = scratch
        .dense_up
        .try_sub_offset(0, n * cfg.intermediate_size)?;
    let dense_act = scratch
        .dense_act
        .try_sub_offset(0, n * cfg.intermediate_size)?;
    let proj_out = scratch.proj_out.try_sub_offset(0, n * hidden)?;
    let sandwich = scratch.sandwich_buf.try_sub_offset(0, n * hidden)?;
    let rotation = scratch
        .rotation
        .try_sub_offset(0, n * rotation_width(cfg))?;

    for (l, layer) in weights.layers.iter().enumerate() {
        // Operator norm (pre-mixer). The singleton runs `rmsnorm_f32` on one
        // row; the batched route runs the same kernel symbol over the plane.
        if ops.batched_norms {
            gpu.rmsnorm_batched(&h, &layer.operator_norm, &tmp, n, hidden, eps)
                .map_err(|e| format!("lfm3 prefill L{l} operator norm: {e:?}"))?;
        } else {
            for row in 0..n {
                let h_row = h.try_sub_offset(row * hidden, hidden)?;
                let tmp_row = tmp.try_sub_offset(row * hidden, hidden)?;
                gpu.rmsnorm_f32(&h_row, &layer.operator_norm, &tmp_row, eps)
                    .map_err(|e| format!("lfm3 prefill L{l} operator norm row {row}: {e:?}"))?;
            }
        }

        match &layer.mixer {
            Mixer::Conv(conv_w) => prefill_conv(
                cfg, conv_w, gpu, scratch, n, l, row_lanes, conv, &tmp, &proj_out, &rotation, ops,
            )?,
            Mixer::Attention(attn) => prefill_attention(
                cfg,
                attn,
                gpu,
                scratch,
                n,
                l,
                positions,
                row_lanes,
                &positions_v,
                &row_lanes_v,
                kv,
                lane_capacity,
                max_ctx_len,
                &tmp,
                &proj_out,
                &rotation,
                ops,
            )?,
        }

        // Sandwich norm + residual (mixer), mirroring `apply_sandwich_residual`.
        apply_prefill_residual(
            gpu,
            cfg,
            ops,
            layer.post_operator_norm.as_ref(),
            &proj_out,
            &sandwich,
            &h,
            n,
            l,
            "operator",
        )?;

        // FFN block (pre-norm), mirroring `decode_step_inner`.
        if ops.batched_norms {
            gpu.rmsnorm_batched(&h, &layer.ffn_norm, &ffn_tmp, n, hidden, eps)
                .map_err(|e| format!("lfm3 prefill L{l} ffn norm: {e:?}"))?;
        } else {
            for row in 0..n {
                let h_row = h.try_sub_offset(row * hidden, hidden)?;
                let ffn_row = ffn_tmp.try_sub_offset(row * hidden, hidden)?;
                gpu.rmsnorm_f32(&h_row, &layer.ffn_norm, &ffn_row, eps)
                    .map_err(|e| format!("lfm3 prefill L{l} ffn norm row {row}: {e:?}"))?;
            }
        }
        let d = &layer.ffn;
        prefill_project(
            gpu,
            ops,
            &d.w1,
            &ffn_tmp,
            &dense_gate,
            &rotation,
            n,
            l,
            "ffn w1",
        )?;
        prefill_project(
            gpu, ops, &d.w3, &ffn_tmp, &dense_up, &rotation, n, l, "ffn w3",
        )?;
        gpu.silu_mul_f32(&dense_gate, &dense_up, &dense_act)
            .map_err(|e| format!("lfm3 prefill L{l} silu mul: {e:?}"))?;
        prefill_project(
            gpu, ops, &d.w2, &dense_act, &proj_out, &rotation, n, l, "ffn w2",
        )?;

        // Sandwich norm + residual (FFN).
        apply_prefill_residual(
            gpu,
            cfg,
            ops,
            layer.post_ffn_norm.as_ref(),
            &proj_out,
            &sandwich,
            &h,
            n,
            l,
            "ffn",
        )?;
    }
    Ok(())
}

/// Sandwich norm (when configured) plus the residual add, mirroring
/// `apply_sandwich_residual` in `forward.rs`.
#[allow(clippy::too_many_arguments)]
fn apply_prefill_residual(
    gpu: &mut Gpu,
    cfg: &Lfm3Config,
    ops: PrefillOps,
    post_norm: Option<&GpuTensor>,
    proj_out: &GpuTensor,
    sandwich: &GpuTensor,
    h: &GpuTensor,
    n: usize,
    layer: usize,
    label: &str,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    if cfg.use_sandwich_norm {
        let norm_w = post_norm.ok_or_else(|| {
            format!("lfm3 prefill L{layer} sandwich norm on but post_{label}_norm missing")
        })?;
        if ops.batched_norms {
            gpu.rmsnorm_batched(proj_out, norm_w, sandwich, n, hidden, eps)
                .map_err(|e| format!("lfm3 prefill L{layer} post_{label} norm: {e:?}"))?;
            gpu.add_inplace_f32(h, sandwich)
                .map_err(|e| format!("lfm3 prefill L{layer} post_{label} residual: {e:?}"))
        } else {
            for row in 0..n {
                let proj_row = proj_out.try_sub_offset(row * hidden, hidden)?;
                let sand_row = sandwich.try_sub_offset(row * hidden, hidden)?;
                let h_row = h.try_sub_offset(row * hidden, hidden)?;
                gpu.rmsnorm_f32(&proj_row, norm_w, &sand_row, eps)
                    .map_err(|e| {
                        format!("lfm3 prefill L{layer} post_{label} norm row {row}: {e:?}")
                    })?;
                gpu.add_f32(&sand_row, &h_row, &h_row).map_err(|e| {
                    format!("lfm3 prefill L{layer} post_{label} add row {row}: {e:?}")
                })?;
            }
            Ok(())
        }
    } else if ops.batched_norms {
        gpu.add_inplace_f32(h, proj_out)
            .map_err(|e| format!("lfm3 prefill L{layer} {label} residual: {e:?}"))
    } else {
        for row in 0..n {
            let proj_row = proj_out.try_sub_offset(row * hidden, hidden)?;
            let h_row = h.try_sub_offset(row * hidden, hidden)?;
            gpu.add_f32(&proj_row, &h_row, &h_row)
                .map_err(|e| format!("lfm3 prefill L{layer} {label} add row {row}: {e:?}"))?;
        }
        Ok(())
    }
}

/// One conv layer of the chunk: projections, then the sequential scan.
///
/// Each row advances its lane's ring by exactly one token through the same
/// fused kernel the singleton decode uses (`rows = 1` per call, row views
/// into the batched planes), so the scan is bitwise-equal to the singleton
/// conv given the same inputs. Rows must be packed per [`validate_prefill_rows`].
#[allow(clippy::too_many_arguments)]
fn prefill_conv(
    cfg: &Lfm3Config,
    conv: &ConvWeights,
    gpu: &mut Gpu,
    scratch: &PrefillScratch,
    n: usize,
    layer: usize,
    row_lanes: &[usize],
    rings: &PrefillConv<'_>,
    input: &GpuTensor,
    output: &GpuTensor,
    rotation: &GpuTensor,
    ops: PrefillOps,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let bcx = scratch.conv_bcx.try_sub_offset(0, n * 3 * hidden)?;
    let y = scratch.conv_y.try_sub_offset(0, n * hidden)?;
    prefill_project(
        gpu,
        ops,
        &conv.in_proj,
        input,
        &bcx,
        rotation,
        n,
        layer,
        "conv in_proj",
    )?;
    for row in 0..n {
        let bcx_row = bcx.try_sub_offset(row * 3 * hidden, 3 * hidden)?;
        let y_row = y.try_sub_offset(row * hidden, hidden)?;
        let ring = rings.ring(row_lanes[row], conv.conv_state_idx)?;
        gpu.conv1d_gated_decode_f32(
            &bcx_row,
            ring,
            &conv.conv_weight,
            &y_row,
            1,
            hidden,
            cfg.conv_kernel_size,
        )
        .map_err(|e| format!("lfm3 prefill conv L{layer} row {row}: {e:?}"))?;
    }
    prefill_project(
        gpu,
        ops,
        &conv.out_proj,
        &y,
        output,
        rotation,
        n,
        layer,
        "conv out_proj",
    )
}

/// A view of one lane's KV slab inside `cache` (the resident cache or the
/// lane arena), `lane_capacity` rows of `row_words` 4-byte words each.
fn lane_kv_view(
    cache: &GpuTensor,
    lane: usize,
    lane_capacity: usize,
    row_words: usize,
) -> Result<GpuTensor> {
    let words = lane_capacity
        .checked_mul(row_words)
        .ok_or("lfm3 prefill lane KV view size overflow")?;
    let offset = lane
        .checked_mul(words)
        .ok_or("lfm3 prefill lane KV view offset overflow")?;
    cache
        .try_sub_offset(offset, words)
        .map_err(|e| format!("lfm3 prefill lane KV view: {e}"))
}

/// One attention layer of the chunk.
///
/// The batched route keeps the HIPF-2149 kernels (batched projections,
/// per-row QK-norm and RoPE, masked Q8 KV append, masked windowed attention).
/// The per-row routes replay the singleton `attn_mixer` ops one row at a time
/// so every row is bitwise the singleton decode row (HIPF-2221).
#[allow(clippy::too_many_arguments)]
fn prefill_attention(
    cfg: &Lfm3Config,
    attn: &AttnWeights,
    gpu: &mut Gpu,
    scratch: &PrefillScratch,
    n: usize,
    layer: usize,
    positions_host: &[usize],
    row_lanes_host: &[usize],
    positions: &GpuTensor,
    row_lanes: &GpuTensor,
    kv: &KvCache,
    lane_capacity: usize,
    max_ctx_len: usize,
    input: &GpuTensor,
    output: &GpuTensor,
    rotation: &GpuTensor,
    ops: PrefillOps,
) -> Result<()> {
    let head_dim = cfg.head_dim;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let eps = cfg.rms_norm_eps;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let fa_q = scratch.fa_q.try_sub_offset(0, n * q_dim)?;
    let fa_k = scratch.fa_k.try_sub_offset(0, n * kv_dim)?;
    let fa_v = scratch.fa_v.try_sub_offset(0, n * kv_dim)?;
    let fa_attn_out = scratch.fa_attn_out.try_sub_offset(0, n * q_dim)?;
    let fa_gate = scratch.fa_gate.try_sub_offset(0, n * n_heads)?;

    prefill_project(
        gpu, ops, &attn.wq, input, &fa_q, rotation, n, layer, "q proj",
    )?;
    prefill_project(
        gpu, ops, &attn.wk, input, &fa_k, rotation, n, layer, "k proj",
    )?;
    prefill_project(
        gpu, ops, &attn.wv, input, &fa_v, rotation, n, layer, "v proj",
    )?;

    // Per-head QK-norm: both routes call `rmsnorm_batched` (the singleton
    // `attn_mixer` uses the same launcher), one workgroup per head row.
    gpu.rmsnorm_batched(&fa_q, &attn.q_norm, &fa_q, n * n_heads, head_dim, eps)
        .map_err(|e| format!("lfm3 prefill L{layer} q norm: {e:?}"))?;
    gpu.rmsnorm_batched(&fa_k, &attn.k_norm, &fa_k, n * n_kv, head_dim, eps)
        .map_err(|e| format!("lfm3 prefill L{layer} k norm: {e:?}"))?;

    let rope = cfg.rope_for(layer);
    let n_rot = rope.n_rot(head_dim);
    if ops.batched_rope {
        if rope.partial_rotary_factor < 1.0 {
            gpu.rope_zero_tail_f32_batched(
                &fa_q,
                &fa_k,
                positions,
                n_heads,
                n_kv,
                head_dim,
                n_rot / 2,
                rope.theta,
                n,
                0,
            )
            .map_err(|e| format!("lfm3 prefill L{layer} zero-tail RoPE: {e:?}"))?;
        } else {
            gpu.rope_partial_interleaved_f32_batched(
                &fa_q, &fa_k, positions, n_heads, n_kv, head_dim, n_rot, rope.theta, n, 0,
            )
            .map_err(|e| format!("lfm3 prefill L{layer} RoPE: {e:?}"))?;
        }
    } else {
        for row in 0..n {
            gpu.hip
                .memcpy_htod(
                    &scratch.pos_buf,
                    &(positions_host[row] as i32).to_ne_bytes(),
                )
                .map_err(|e| format!("lfm3 prefill L{layer} rope pos upload: {e:?}"))?;
            let q_row = fa_q.try_sub_offset(row * q_dim, q_dim)?;
            let k_row = fa_k.try_sub_offset(row * kv_dim, kv_dim)?;
            if rope.partial_rotary_factor < 1.0 {
                gpu.rope_zero_tail_f32(
                    &q_row,
                    &k_row,
                    &scratch.pos_buf,
                    n_heads,
                    n_kv,
                    head_dim,
                    n_rot / 2,
                    rope.theta,
                )
                .map_err(|e| format!("lfm3 prefill L{layer} rope row {row}: {e:?}"))?;
            } else {
                gpu.rope_partial_interleaved_f32(
                    &q_row,
                    &k_row,
                    &scratch.pos_buf,
                    n_heads,
                    n_kv,
                    head_dim,
                    n_rot,
                    rope.theta,
                )
                .map_err(|e| format!("lfm3 prefill L{layer} rope row {row}: {e:?}"))?;
            }
        }
    }

    let k_cache = kv
        .k_gpu
        .get(attn.kv_idx)
        .ok_or_else(|| format!("lfm3 prefill L{layer} has no K slot {}", attn.kv_idx))?;
    let v_cache = kv
        .v_gpu
        .get(attn.kv_idx)
        .ok_or_else(|| format!("lfm3 prefill L{layer} has no V slot {}", attn.kv_idx))?;
    // 4-byte words per KV row: n_kv * head_dim / 32 Q8_0 blocks of 34 bytes.
    let row_words = n_kv * (head_dim / 32) * 34 / 4;

    if ops.batched_kv_write {
        let mask = full_mask(n);
        // `row_lanes` is always Some: the full-mask reroute would map lane = row.
        gpu.kv_cache_write_q8_0_independent_masked(
            k_cache,
            &fa_k,
            positions,
            n_kv,
            head_dim,
            n,
            lane_capacity,
            mask,
            Some(row_lanes),
        )
        .map_err(|e| format!("lfm3 prefill L{layer} K write: {e:?}"))?;
        gpu.kv_cache_write_q8_0_independent_masked(
            v_cache,
            &fa_v,
            positions,
            n_kv,
            head_dim,
            n,
            lane_capacity,
            mask,
            Some(row_lanes),
        )
        .map_err(|e| format!("lfm3 prefill L{layer} V write: {e:?}"))?;
    } else {
        for row in 0..n {
            gpu.hip
                .memcpy_htod(
                    &scratch.pos_buf,
                    &(positions_host[row] as i32).to_ne_bytes(),
                )
                .map_err(|e| format!("lfm3 prefill L{layer} kv pos upload: {e:?}"))?;
            let lane = row_lanes_host[row];
            let k_view = lane_kv_view(k_cache, lane, lane_capacity, row_words)?;
            let v_view = lane_kv_view(v_cache, lane, lane_capacity, row_words)?;
            let k_row = fa_k.try_sub_offset(row * kv_dim, kv_dim)?;
            let v_row = fa_v.try_sub_offset(row * kv_dim, kv_dim)?;
            gpu.kv_cache_write_q8_0(&k_view, &k_row, &scratch.pos_buf, n_kv, head_dim)
                .map_err(|e| format!("lfm3 prefill L{layer} K write row {row}: {e:?}"))?;
            gpu.kv_cache_write_q8_0(&v_view, &v_row, &scratch.pos_buf, n_kv, head_dim)
                .map_err(|e| format!("lfm3 prefill L{layer} V write row {row}: {e:?}"))?;
        }
    }

    let window = if cfg.mixer(layer) == MixerKind::SlidingAttention {
        cfg.sliding_window
    } else {
        0
    };
    if ops.batched_attention {
        let mask = full_mask(n);
        gpu.attention_q8_0_kv_independent_masked_windowed(
            &fa_q,
            k_cache,
            v_cache,
            &fa_attn_out,
            positions,
            n_heads,
            n_kv,
            head_dim,
            lane_capacity,
            max_ctx_len,
            n,
            mask,
            window,
            Some(row_lanes),
        )
        .map_err(|e| format!("lfm3 prefill L{layer} Q8 attention: {e:?}"))?;
    } else {
        // Per-row replay of the singleton flash route (`attn_mixer`): the same
        // KvTierPlan derivation and the same Step::Attend launch on the row's
        // own lane slab, so each row's output is bitwise the singleton decode
        // row at that position.
        let row_elems = n_heads
            .checked_mul(lane_capacity.div_ceil(128))
            .and_then(|n| n.checked_mul(2 + head_dim))
            .ok_or("lfm3 prefill partials extent overflow")?;
        if scratch.flash_partials.shape.first().copied().unwrap_or(0) < row_elems {
            return Err(format!(
                "lfm3 prefill L{layer} flash partials hold less than one row for capacity {lane_capacity}"
            ));
        }
        let ctx = DispatchCtx::new(gpu);
        for row in 0..n {
            let pos = positions_host[row];
            let lane = row_lanes_host[row];
            gpu.hip
                .memcpy_htod(&scratch.pos_buf, &(pos as i32).to_ne_bytes())
                .map_err(|e| format!("lfm3 prefill L{layer} attn pos upload: {e:?}"))?;
            let k_view = lane_kv_view(k_cache, lane, lane_capacity, row_words)?;
            let v_view = lane_kv_view(v_cache, lane, lane_capacity, row_words)?;
            let q_row = fa_q.try_sub_offset(row * q_dim, q_dim)?;
            let k_row = fa_k.try_sub_offset(row * kv_dim, kv_dim)?;
            let v_row = fa_v.try_sub_offset(row * kv_dim, kv_dim)?;
            let out_row = fa_attn_out.try_sub_offset(row * q_dim, q_dim)?;
            let plan = KvTierPlan::derive(KvTierInputs {
                pos,
                q8_windowed: true,
                window: window as i32,
                ..kv.tier_inputs()
            })
            .map_err(|e| format!("lfm3 prefill L{layer} kv tier: {e}"))?;
            let io = AttnParams {
                q: &q_row,
                k: &k_row,
                v: &v_row,
                k_cache: &k_view,
                v_cache: &v_view,
                k_scales: None,
                v_scales: None,
                pos_buf: &scratch.pos_buf,
                pos,
                positions: None,
                n_heads,
                n_kv_heads: n_kv,
                head_dim,
                physical_cap: lane_capacity,
                batch_size: 1,
                max_ctx_len: 0,
                flash_partials: Some(&scratch.flash_partials),
                givens_cos: None,
                givens_sin: None,
                tree_bias: None,
                block_start: 0,
                block_cols: 0,
                output_gate: None,
                output_awq_scale: None,
                output: &out_row,
                slots: None,
            };
            execute_steps(gpu, &ctx, &[Step::Attend { plan, io }])
                .map_err(|e| format!("lfm3 prefill L{layer} attention row {row}: {e:?}"))?;
        }
    }

    prefill_project(
        gpu,
        ops,
        &attn.gate_proj,
        input,
        &fa_gate,
        rotation,
        n,
        layer,
        "gate proj",
    )?;
    gpu.sigmoid_head_gate_mul_f32(&fa_attn_out, &fa_gate, head_dim)
        .map_err(|e| format!("lfm3 prefill L{layer} sigmoid gate: {e:?}"))?;
    prefill_project(
        gpu,
        ops,
        &attn.wo,
        &fa_attn_out,
        output,
        rotation,
        n,
        layer,
        "o proj",
    )
}

/// Run the final norm and the LM head on one row of the chunk's hidden plane,
/// writing `[vocab]` logits into `out`.
fn prefill_head_row(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    scratch: &PrefillScratch,
    gpu: &mut Gpu,
    row: usize,
    out: &GpuTensor,
    ops: PrefillOps,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let h_row = scratch.h.try_sub_offset(row * hidden, hidden)?;
    let normed = scratch.final_norm_buf.try_sub_offset(0, hidden)?;
    let rotation = scratch.rotation.try_sub_offset(0, rotation_width(cfg))?;
    if ops.batched_norms {
        gpu.rmsnorm_batched(
            &h_row,
            &weights.embedding_norm,
            &normed,
            1,
            hidden,
            cfg.rms_norm_eps,
        )
        .map_err(|e| format!("lfm3 prefill head norm: {e:?}"))?;
    } else {
        gpu.rmsnorm_f32(&h_row, &weights.embedding_norm, &normed, cfg.rms_norm_eps)
            .map_err(|e| format!("lfm3 prefill head norm: {e:?}"))?;
    }
    prefill_project(
        gpu,
        ops,
        &weights.lm_head,
        &normed,
        out,
        &rotation,
        1,
        cfg.num_hidden_layers,
        "lm head",
    )
}

/// Run one prompt chunk on the resident state with the default op route.
///
/// `tokens` are the rows at `start_position` (the state's position); the
/// state advances by `tokens.len()`. When `head` is set, the last row's
/// logits land in it. The KV must not be compacted (`compact_offset == 0`):
/// the batched RoPE and KV write use absolute positions.
#[allow(clippy::too_many_arguments)]
pub fn prefill_resident_chunk(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    state: &mut Lfm3State,
    scratch: &PrefillScratch,
    gpu: &mut Gpu,
    tokens: &[u32],
    start_position: usize,
    head: Option<&GpuTensor>,
) -> Result<()> {
    prefill_resident_chunk_ops(
        cfg,
        weights,
        state,
        scratch,
        gpu,
        tokens,
        start_position,
        head,
        PrefillOps::default(),
    )
}

/// [`prefill_resident_chunk`] with an explicit op route (the oracle's probe).
#[allow(clippy::too_many_arguments)]
pub fn prefill_resident_chunk_ops(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    state: &mut Lfm3State,
    scratch: &PrefillScratch,
    gpu: &mut Gpu,
    tokens: &[u32],
    start_position: usize,
    head: Option<&GpuTensor>,
    ops: PrefillOps,
) -> Result<()> {
    let n = tokens.len();
    if start_position != state.n_tokens {
        return Err(format!(
            "lfm3 prefill chunk starts at {start_position}, state at {}",
            state.n_tokens
        ));
    }
    if state.kv.compact_offset != 0 {
        return Err("lfm3 chunked prefill requires an uncompacted KV cache".into());
    }
    let lane_capacity = state.kv.physical_cap;
    if lane_capacity == 0
        || start_position + n > lane_capacity
        || start_position + n > state.max_seq
    {
        return Err(format!(
            "lfm3 prefill chunk of {n} rows at {start_position} exceeds the KV capacity"
        ));
    }
    let positions: Vec<usize> = (start_position..start_position + n).collect();
    let row_lanes = vec![0usize; n];
    {
        let conv = PrefillConv::Resident(&state.conv_states);
        prefill_forward(
            cfg,
            weights,
            scratch,
            gpu,
            tokens,
            &positions,
            &row_lanes,
            &state.kv,
            lane_capacity,
            &conv,
            ops,
        )?;
    }
    if let Some(logits) = head {
        prefill_head_row(cfg, weights, scratch, gpu, n - 1, logits, ops)?;
    }
    state.n_tokens = start_position + n;
    Ok(())
}

/// Prefill cold prompts directly into their own lanes, several lanes per
/// shared forward, with the default op route. Each lane starts from a zeroed
/// conv ring; its KV rows are all written by this prefill, so no KV zeroing
/// is needed. Returns one output per prompt in order: the final row's logits
/// (downloaded) or its device argmax when `top1`.
///
/// The caller validates every input before the first GPU mutation and maps
/// errors after it to a transferred failure.
#[allow(clippy::too_many_arguments)]
pub fn prefill_joint(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    lanes: &LaneState,
    scratch: &PrefillScratch,
    gpu: &mut Gpu,
    lane_capacity: usize,
    prompts: &[(usize, &[u32])],
    top1: bool,
) -> Result<Vec<DecodeOut>> {
    prefill_joint_ops(
        cfg,
        weights,
        lanes,
        scratch,
        gpu,
        lane_capacity,
        prompts,
        top1,
        PrefillOps::default(),
    )
}

/// [`prefill_joint`] with an explicit op route (the oracle's probe).
#[allow(clippy::too_many_arguments)]
pub fn prefill_joint_ops(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    lanes: &LaneState,
    scratch: &PrefillScratch,
    gpu: &mut Gpu,
    lane_capacity: usize,
    prompts: &[(usize, &[u32])],
    top1: bool,
    ops: PrefillOps,
) -> Result<Vec<DecodeOut>> {
    let n_lanes = prompts.len();
    if n_lanes == 0 {
        return Err("lfm3 joint prefill has no prompts".into());
    }
    if lane_capacity != lanes.lane_capacity() {
        return Err("lfm3 joint prefill lane capacity differs from the staged lanes".into());
    }
    for &(slot, prompt) in prompts {
        if slot >= lanes.lane_count() {
            return Err(format!("lfm3 joint prefill slot {slot} is not staged"));
        }
        if prompt.is_empty() || prompt.len() > lane_capacity {
            return Err(format!(
                "lfm3 joint prefill prompt length {} outside 1..={lane_capacity}",
                prompt.len()
            ));
        }
        if prompt.iter().any(|&t| t as usize >= cfg.vocab_size) {
            return Err("lfm3 joint prefill token outside the vocabulary".into());
        }
    }

    // Cold start: zero each lane's conv rings. This is the first GPU mutation.
    for &(slot, _) in prompts {
        for ring in &lanes.conv_lanes()[slot] {
            gpu.hip
                .memset(&ring.buf, 0, ring.buf.size())
                .map_err(|e| format!("lfm3 joint prefill zero conv lane {slot}: {e:?}"))?;
        }
    }

    let mut cursors = vec![0usize; n_lanes];
    let mut outs: Vec<Option<DecodeOut>> = (0..n_lanes).map(|_| None).collect();
    let mut tokens: Vec<u32> = Vec::with_capacity(PREFILL_CHUNK);
    let mut positions: Vec<usize> = Vec::with_capacity(PREFILL_CHUNK);
    let mut row_lanes: Vec<usize> = Vec::with_capacity(PREFILL_CHUNK);

    loop {
        let active = (0..n_lanes)
            .filter(|&i| cursors[i] < prompts[i].1.len())
            .count();
        if active == 0 {
            break;
        }
        let per_lane = (PREFILL_CHUNK / active).max(1);
        tokens.clear();
        positions.clear();
        row_lanes.clear();
        let mut finished: Vec<(usize, usize)> = Vec::with_capacity(n_lanes);
        for (i, &(slot, prompt)) in prompts.iter().enumerate() {
            let rem = prompt.len().saturating_sub(cursors[i]);
            if rem == 0 {
                continue;
            }
            let budget_left = PREFILL_CHUNK.saturating_sub(tokens.len());
            if budget_left == 0 {
                break;
            }
            let take = rem.min(per_lane).min(budget_left);
            let start = cursors[i];
            for offset in 0..take {
                tokens.push(prompt[start + offset]);
                positions.push(start + offset);
                row_lanes.push(slot);
            }
            cursors[i] += take;
            if cursors[i] == prompt.len() {
                finished.push((i, tokens.len() - 1));
            }
        }

        let conv = PrefillConv::Lanes(lanes.conv_lanes());
        prefill_forward(
            cfg,
            weights,
            scratch,
            gpu,
            &tokens,
            &positions,
            &row_lanes,
            lanes.kv_arena(),
            lane_capacity,
            &conv,
            ops,
        )?;

        for &(lane_idx, row) in &finished {
            prefill_head_row(cfg, weights, scratch, gpu, row, &scratch.logits, ops)?;
            let out = if top1 {
                DecodeOut::Top1(
                    gpu.argmax_f32(&scratch.logits, cfg.vocab_size)
                        .map_err(|e| format!("lfm3 joint prefill argmax: {e:?}"))?,
                )
            } else {
                DecodeOut::Logits(
                    gpu.download_f32(&scratch.logits)
                        .map_err(|e| format!("lfm3 joint prefill logits download: {e:?}"))?,
                )
            };
            outs[lane_idx] = Some(out);
        }
    }

    outs.into_iter()
        .map(|out| out.ok_or_else(|| "lfm3 joint prefill missed a lane output".to_string()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Lfm3Config {
        Lfm3Config {
            vocab_size: 128,
            hidden_size: 64,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            conv_kernel_size: 3,
            intermediate_size: 128,
            rope_full: crate::config::RopeParams {
                theta: 1_000_000.0,
                partial_rotary_factor: 0.5,
            },
            rope_sliding: crate::config::RopeParams {
                theta: 10_000.0,
                partial_rotary_factor: 1.0,
            },
            sliding_window: 256,
            use_sandwich_norm: true,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 512,
            tie_word_embeddings: true,
            layer_types: vec![
                MixerKind::Conv,
                MixerKind::FullAttention,
                MixerKind::SlidingAttention,
            ],
        }
    }

    #[test]
    fn packing_accepts_contiguous_ascending_lane_blocks() {
        let cfg = cfg();
        let tokens = [1u32; 6];
        // Lane 0 takes rows 0..3, lane 2 takes rows 3..6.
        let positions = [0usize, 1, 2, 5, 6, 7];
        let row_lanes = [0usize, 0, 0, 2, 2, 2];
        assert!(validate_prefill_rows(&cfg, &tokens, &positions, &row_lanes, 64, 3).is_ok());
        // One lane, one block.
        let positions = [10usize, 11, 12];
        let row_lanes = [1usize, 1, 1];
        assert!(validate_prefill_rows(&cfg, &tokens[..3], &positions, &row_lanes, 64, 3).is_ok());
    }

    #[test]
    fn packing_rejects_gaps_repeats_and_overflow() {
        let cfg = cfg();
        let tokens = [1u32; 4];
        // Gap inside a lane block.
        assert!(validate_prefill_rows(&cfg, &tokens, &[0, 1, 3, 4], &[0, 0, 0, 0], 64, 2).is_err());
        // The same lane in two blocks.
        assert!(validate_prefill_rows(&cfg, &tokens, &[0, 1, 0, 1], &[0, 0, 1, 0], 64, 2).is_err());
        // Position outside the lane capacity.
        assert!(
            validate_prefill_rows(&cfg, &tokens, &[0, 1, 2, 64], &[0, 0, 0, 0], 64, 2).is_err()
        );
        // Lane outside the staged count.
        assert!(validate_prefill_rows(&cfg, &tokens, &[0, 1, 2, 3], &[0, 0, 0, 2], 64, 2).is_err());
        // Token outside the vocabulary.
        assert!(
            validate_prefill_rows(&cfg, &[200, 1, 2, 3], &[0, 1, 2, 3], &[0, 0, 0, 0], 64, 2)
                .is_err()
        );
        // Row count outside 1..=PREFILL_CHUNK.
        assert!(validate_prefill_rows(&cfg, &[], &[], &[], 64, 2).is_err());
        let wide = [1u32; PREFILL_CHUNK + 1];
        let positions = (0..PREFILL_CHUNK + 1).collect::<Vec<_>>();
        let row_lanes = vec![0usize; PREFILL_CHUNK + 1];
        assert!(validate_prefill_rows(&cfg, &wide, &positions, &row_lanes, 128, 1).is_err());
    }
}
