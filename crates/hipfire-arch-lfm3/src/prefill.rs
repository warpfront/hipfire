// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Chunked multi-row prefill for LFM3. One shared forward runs a prompt
//! chunk of up to [`PREFILL_CHUNK`] rows: batched projections, per-row RoPE
//! (HIPF-1626), windowed Q8 KV append + attention with per-row causal bounds,
//! and a sequential short-conv scan that advances each row's lane ring one
//! token per row. Rows of one lane must be contiguous with consecutive
//! ascending positions, so the conv scan and the causal attention reproduce
//! the singleton prefill up to the batched-GEMM numerics.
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

use crate::config::{Lfm3Config, MixerKind};
use crate::lanes::{batched_project, full_mask, i32_bytes, LaneState};
use crate::lfm3::{AttnWeights, ConvWeights, Lfm3State, Lfm3Weights, Mixer};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::pipeline::batched::{
    execute_dense_layer_sequence, DenseLayerBatch, DenseLayerBatchScratch,
};
use hipfire_dispatch::types::DispatchError;
use hipfire_runtime::llama::{EmbeddingFormat, KvCache};
use hipfire_runtime::mesh_family::DecodeOut;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Maximum rows of one chunked prefill forward (64-bit active-mask bound).
pub const PREFILL_CHUNK: usize = 64;

type Result<T> = std::result::Result<T, String>;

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
}

/// Per-row width of the rotation scratch.
fn rotation_width(cfg: &Lfm3Config) -> usize {
    cfg.hidden_size.max(cfg.intermediate_size).max(cfg.q_dim())
}

impl PrefillScratch {
    /// Allocate the chunk scratch. Frees the whole prefix on failure.
    pub fn new(gpu: &mut Gpu, cfg: &Lfm3Config) -> Result<Self> {
        if cfg.hidden_size == 0
            || cfg.vocab_size == 0
            || cfg.head_dim == 0
            || cfg.num_attention_heads == 0
            || cfg.num_key_value_heads == 0
            || cfg.intermediate_size == 0
            || !(2..=8).contains(&cfg.conv_kernel_size)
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

/// Run the trunk of one chunk forward: embed, all layers, no head.
///
/// `kv` is the cache the rows append into (resident cache or lane arena);
/// `lane_capacity` is its per-lane row count. `conv` holds the rings the rows
/// advance. All rows are active.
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
    let hidden = cfg.hidden_size;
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

    let ctx = DispatchCtx::new(gpu);
    let layers = weights.layers.iter().map(|layer| DenseLayerBatch {
        operator_norm: &layer.operator_norm,
        post_operator_norm: layer.post_operator_norm.as_ref(),
        mixer: &layer.mixer,
        ffn_norm: &layer.ffn_norm,
        post_ffn_norm: layer.post_ffn_norm.as_ref(),
        w1: layer.ffn.w1.dispatch_ref(),
        w3: layer.ffn.w3.dispatch_ref(),
        w2: layer.ffn.w2.dispatch_ref(),
    });
    execute_dense_layer_sequence(
        gpu,
        &ctx,
        layers,
        DenseLayerBatchScratch {
            rows: n,
            hidden,
            eps: cfg.rms_norm_eps,
            sandwich_norm: cfg.use_sandwich_norm,
            x: &h,
            mixer_input: &tmp,
            ffn_input: &ffn_tmp,
            gate: &dense_gate,
            up: &dense_up,
            act: &dense_act,
            output: &proj_out,
            sandwich: &sandwich,
            rotation: &rotation,
        },
        |gpu, ctx, layer_idx, mixer, input, output| {
            let result = match mixer {
                Mixer::Conv(conv_w) => prefill_conv(
                    cfg, conv_w, ctx, gpu, scratch, n, layer_idx, row_lanes, conv, input, output,
                ),
                Mixer::Attention(attn) => prefill_attention(
                    cfg,
                    attn,
                    ctx,
                    gpu,
                    scratch,
                    n,
                    layer_idx,
                    &positions_v,
                    &row_lanes_v,
                    kv,
                    lane_capacity,
                    max_ctx_len,
                    input,
                    output,
                ),
            };
            result.map_err(DispatchError::Hip)
        },
    )
    .map_err(|e| format!("lfm3 prefill layer sequence: {e}"))?;
    Ok(())
}

/// One conv layer of the chunk: batched in_proj, then the sequential scan.
///
/// Each row advances its lane's ring by exactly one token through the same
/// fused kernel the singleton decode uses (`rows = 1` per call, row views
/// into the batched planes), so the scan is bitwise-equal to the singleton
/// conv given the same inputs. Rows must be packed per [`validate_prefill_rows`].
#[allow(clippy::too_many_arguments)]
fn prefill_conv(
    cfg: &Lfm3Config,
    conv: &ConvWeights,
    ctx: &DispatchCtx,
    gpu: &mut Gpu,
    scratch: &PrefillScratch,
    n: usize,
    layer: usize,
    row_lanes: &[usize],
    rings: &PrefillConv<'_>,
    input: &GpuTensor,
    output: &GpuTensor,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let bcx = scratch.conv_bcx.try_sub_offset(0, n * 3 * hidden)?;
    let y = scratch.conv_y.try_sub_offset(0, n * hidden)?;
    let rotation = scratch
        .rotation
        .try_sub_offset(0, n * rotation_width(cfg))?;
    batched_project(
        gpu,
        ctx,
        &conv.in_proj,
        input,
        &bcx,
        &rotation,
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
    batched_project(
        gpu,
        ctx,
        &conv.out_proj,
        &y,
        output,
        &rotation,
        n,
        layer,
        "conv out_proj",
    )
}

/// One attention layer of the chunk: batched projections, per-row QK-norm and
/// RoPE, masked Q8 KV append, then the windowed attention. Every row carries
/// its own absolute position, so the per-row causal bound `positions[row] + 1`
/// makes same-lane rows a correct causal prefill: the KV writes of the whole
/// chunk complete on the stream before the attention launch, and rows at
/// higher positions sit beyond a lower row's bound.
#[allow(clippy::too_many_arguments)]
fn prefill_attention(
    cfg: &Lfm3Config,
    attn: &AttnWeights,
    ctx: &DispatchCtx,
    gpu: &mut Gpu,
    scratch: &PrefillScratch,
    n: usize,
    layer: usize,
    positions: &GpuTensor,
    row_lanes: &GpuTensor,
    kv: &KvCache,
    lane_capacity: usize,
    max_ctx_len: usize,
    input: &GpuTensor,
    output: &GpuTensor,
) -> Result<()> {
    let fa_q = scratch.fa_q.try_sub_offset(0, n * cfg.q_dim())?;
    let fa_k = scratch.fa_k.try_sub_offset(0, n * cfg.kv_dim())?;
    let fa_v = scratch.fa_v.try_sub_offset(0, n * cfg.kv_dim())?;
    let fa_attn_out = scratch.fa_attn_out.try_sub_offset(0, n * cfg.q_dim())?;
    let fa_gate = scratch
        .fa_gate
        .try_sub_offset(0, n * cfg.num_attention_heads)?;
    let rotation = scratch
        .rotation
        .try_sub_offset(0, n * rotation_width(cfg))?;
    batched_project(
        gpu, ctx, &attn.wq, input, &fa_q, &rotation, n, layer, "q proj",
    )?;
    batched_project(
        gpu, ctx, &attn.wk, input, &fa_k, &rotation, n, layer, "k proj",
    )?;
    batched_project(
        gpu, ctx, &attn.wv, input, &fa_v, &rotation, n, layer, "v proj",
    )?;
    gpu.rmsnorm_batched(
        &fa_q,
        &attn.q_norm,
        &fa_q,
        n * cfg.num_attention_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("lfm3 prefill L{layer} q norm: {e:?}"))?;
    gpu.rmsnorm_batched(
        &fa_k,
        &attn.k_norm,
        &fa_k,
        n * cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("lfm3 prefill L{layer} k norm: {e:?}"))?;

    let rope = cfg.rope_for(layer);
    let n_rot = rope.n_rot(cfg.head_dim);
    if rope.partial_rotary_factor < 1.0 {
        gpu.rope_zero_tail_f32_batched(
            &fa_q,
            &fa_k,
            positions,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            n_rot / 2,
            rope.theta,
            n,
            0,
        )
        .map_err(|e| format!("lfm3 prefill L{layer} zero-tail RoPE: {e:?}"))?;
    } else {
        gpu.rope_partial_interleaved_f32_batched(
            &fa_q,
            &fa_k,
            positions,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            n_rot,
            rope.theta,
            n,
            0,
        )
        .map_err(|e| format!("lfm3 prefill L{layer} RoPE: {e:?}"))?;
    }

    let k_cache = kv
        .k_gpu
        .get(attn.kv_idx)
        .ok_or_else(|| format!("lfm3 prefill L{layer} has no K slot {}", attn.kv_idx))?;
    let v_cache = kv
        .v_gpu
        .get(attn.kv_idx)
        .ok_or_else(|| format!("lfm3 prefill L{layer} has no V slot {}", attn.kv_idx))?;
    let mask = full_mask(n);
    // `row_lanes` is always Some: the full-mask reroute would map lane = row.
    gpu.kv_cache_write_q8_0_independent_masked(
        k_cache,
        &fa_k,
        positions,
        cfg.num_key_value_heads,
        cfg.head_dim,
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
        cfg.num_key_value_heads,
        cfg.head_dim,
        n,
        lane_capacity,
        mask,
        Some(row_lanes),
    )
    .map_err(|e| format!("lfm3 prefill L{layer} V write: {e:?}"))?;
    let window = if cfg.mixer(layer) == MixerKind::SlidingAttention {
        cfg.sliding_window
    } else {
        0
    };
    gpu.attention_q8_0_kv_independent_masked_windowed(
        &fa_q,
        k_cache,
        v_cache,
        &fa_attn_out,
        positions,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        lane_capacity,
        max_ctx_len,
        n,
        mask,
        window,
        Some(row_lanes),
    )
    .map_err(|e| format!("lfm3 prefill L{layer} Q8 attention: {e:?}"))?;
    batched_project(
        gpu,
        ctx,
        &attn.gate_proj,
        input,
        &fa_gate,
        &rotation,
        n,
        layer,
        "gate proj",
    )?;
    gpu.sigmoid_head_gate_mul_f32(&fa_attn_out, &fa_gate, cfg.head_dim)
        .map_err(|e| format!("lfm3 prefill L{layer} sigmoid gate: {e:?}"))?;
    batched_project(
        gpu,
        ctx,
        &attn.wo,
        &fa_attn_out,
        output,
        &rotation,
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
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let h_row = scratch.h.try_sub_offset(row * hidden, hidden)?;
    let normed = scratch.final_norm_buf.try_sub_offset(0, hidden)?;
    let rotation = scratch.rotation.try_sub_offset(0, rotation_width(cfg))?;
    gpu.rmsnorm_batched(
        &h_row,
        &weights.embedding_norm,
        &normed,
        1,
        hidden,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("lfm3 prefill head norm: {e:?}"))?;
    let ctx = DispatchCtx::new(gpu);
    batched_project(
        gpu,
        &ctx,
        &weights.lm_head,
        &normed,
        out,
        &rotation,
        1,
        cfg.num_hidden_layers,
        "lm head",
    )
}

/// Run one prompt chunk on the resident state.
///
/// `tokens` are the rows at `start_position` (the state's position); the
/// state advances by `tokens.len()`. When `head` is set, the last row's
/// logits land in it. The KV must not be compacted (`compact_offset == 0`):
/// the batched RoPE and KV write use absolute positions.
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
        )?;
    }
    if let Some(logits) = head {
        prefill_head_row(cfg, weights, scratch, gpu, n - 1, logits)?;
    }
    state.n_tokens = start_position + n;
    Ok(())
}

/// Prefill cold prompts directly into their own lanes, several lanes per
/// shared forward. Each lane starts from a zeroed conv ring; its KV rows are
/// all written by this prefill, so no KV zeroing is needed. Returns one
/// output per prompt in order: the final row's logits (downloaded) or its
/// device argmax when `top1`.
///
/// The caller validates every input before the first GPU mutation and maps
/// errors after it to a transferred failure.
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
        )?;

        for &(lane_idx, row) in &finished {
            prefill_head_row(cfg, weights, scratch, gpu, row, &scratch.logits)?;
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
