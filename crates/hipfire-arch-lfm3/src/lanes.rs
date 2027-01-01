// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM3 engine lanes. One shared forward uses batched projections and
//! per-row RoPE over lane-major Q8 KV; exact rows use the singleton decode.

use crate::config::{Lfm3Config, MixerKind};
use crate::forward::decode_step_device;
use crate::lfm3::{AttnWeights, ConvWeights, Lfm3State, Lfm3Weights, Mixer};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::pipeline::{execute_steps, ProjectLadder, ProjectOp, Step};
use hipfire_runtime::llama::{EmbeddingFormat, KvCache, WeightTensor};
use hipfire_runtime::mesh_family::{EpochHead, EpochRecipe, LaneCapture, LanePick, LaneRows};
use rdna_compute::{DType, Gpu, GpuTensor};

const MAX_LANES: usize = 64;

type Result<T> = std::result::Result<T, String>;

/// Additional GPU state for one staged LFM3 lane set.
///
/// The lane-major KV arena, per-lane convolution history, and reusable batch
/// scratch have one owner. The `kv_lanes` and `conv_lanes` entries are views.
pub struct LaneState {
    lane_capacity: usize,
    max_rows: usize,
    kv_arena: KvCache,
    kv_lanes: Vec<KvCache>,
    conv_arenas: Vec<GpuTensor>,
    conv_lanes: Vec<Vec<GpuTensor>>,
    owned: Vec<GpuTensor>,
    scratch: Vec<Scratch>,
    host_tokens: Vec<i32>,
    host_positions: Vec<i32>,
    host_row_lanes: Vec<i32>,
}

// One set of non-owning views per batch width. Elementwise kernels use the view length.
struct Scratch {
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
    conv_state_batch: GpuTensor,
    ffn_tmp: GpuTensor,
    dense_gate: GpuTensor,
    dense_up: GpuTensor,
    dense_act: GpuTensor,
    proj_out: GpuTensor,
    sandwich_buf: GpuTensor,
    final_norm_buf: GpuTensor,
    rotation: GpuTensor,
}

impl LaneState {
    /// Allocate lane-owned Q8 KV, K-1 convolution histories, and shared scratch.
    pub fn new(gpu: &mut Gpu, cfg: &Lfm3Config, n: usize, lane_capacity: usize) -> Result<Self> {
        if !(1..=MAX_LANES).contains(&n) {
            return Err(format!("lfm3 lane count {n} outside 1..={MAX_LANES}"));
        }
        if lane_capacity == 0 || lane_capacity > i32::MAX as usize {
            return Err(format!("lfm3 lane capacity {lane_capacity} is invalid"));
        }
        if cfg.hidden_size == 0
            || cfg.vocab_size == 0
            || cfg.head_dim == 0
            || cfg.num_attention_heads == 0
            || cfg.num_key_value_heads == 0
            || cfg.intermediate_size == 0
            || !(2..=8).contains(&cfg.conv_kernel_size)
        {
            return Err("lfm3 lane allocation has invalid model geometry".into());
        }
        if cfg.num_attention_layers() > 0 {
            gpu.ensure_attention_q8_0_kv_independent_lds(lane_capacity, cfg.head_dim)
                .map_err(|e| format!("lfm3 lane attention LDS: {e:?}"))?;
        }

        let max_rows = n;
        let history = cfg
            .hidden_size
            .checked_mul(cfg.conv_kernel_size - 1)
            .ok_or("lfm3 lane convolution history overflow")?;
        let all_kv_rows = n
            .checked_mul(lane_capacity)
            .ok_or("lfm3 lane KV capacity overflow")?;
        let n_kv_slots = cfg.num_attention_layers().max(1);
        let kv_arena = KvCache::new_gpu_q8(
            gpu,
            n_kv_slots,
            cfg.num_key_value_heads,
            cfg.head_dim,
            all_kv_rows,
        )
        .map_err(|e| format!("lfm3 lane KV arena: {e:?}"))?;

        let mut owned = Vec::new();
        let build = (|| -> Result<_> {
            // Keep the owners separate so a failed allocation can release the entire prefix.
            let mut alloc = |width: usize| -> Result<GpuTensor> {
                let size = n
                    .checked_mul(width)
                    .ok_or("lfm3 lane scratch extent overflow")?;
                owned.push(
                    gpu.zeros(&[size], DType::F32)
                        .map_err(|e| format!("lfm3 lane scratch: {e:?}"))?,
                );
                owned.last().unwrap().try_sub_offset(0, size)
            };
            let conv_arenas = (0..cfg.num_conv_layers())
                .map(|_| alloc(history))
                .collect::<Result<Vec<_>>>()?;
            let hidden = cfg.hidden_size;
            let ffn = cfg.intermediate_size;
            let tokens = alloc(1)?;
            let positions = alloc(1)?;
            let row_lanes = alloc(1)?;
            let h = alloc(hidden)?;
            let tmp = alloc(hidden)?;
            let fa_q = alloc(cfg.q_dim())?;
            let fa_k = alloc(cfg.kv_dim())?;
            let fa_v = alloc(cfg.kv_dim())?;
            let fa_attn_out = alloc(cfg.q_dim())?;
            let fa_gate = alloc(cfg.num_attention_heads)?;
            let conv_bcx = alloc(3 * hidden)?;
            let conv_y = alloc(hidden)?;
            let conv_state_batch = alloc(history)?;
            let ffn_tmp = alloc(hidden)?;
            let dense_gate = alloc(ffn)?;
            let dense_up = alloc(ffn)?;
            let dense_act = alloc(ffn)?;
            let proj_out = alloc(hidden)?;
            let sandwich_buf = alloc(hidden)?;
            let final_norm_buf = alloc(hidden)?;
            let rotation = alloc(hidden.max(ffn).max(cfg.q_dim()))?;
            let mut kv_lanes = Vec::with_capacity(n);
            for lane in 0..n {
                kv_lanes.push(lane_view(gpu, &kv_arena, lane_capacity, lane)?);
            }

            let mut conv_lanes = Vec::with_capacity(n);
            for lane in 0..n {
                let offset = lane
                    .checked_mul(history)
                    .ok_or("lfm3 lane convolution view offset overflow")?;
                let mut lane_states = Vec::with_capacity(conv_arenas.len());
                for arena in &conv_arenas {
                    lane_states.push(
                        arena
                            .try_sub_offset(offset, history)
                            .map_err(|e| format!("lfm3 lane convolution view: {e}"))?,
                    );
                }
                conv_lanes.push(lane_states);
            }
            let scratch = (1..=n)
                .map(|rows| {
                    Ok(Scratch {
                        tokens: tokens.try_sub_offset(0, tokens.numel() / n * rows)?,
                        positions: positions.try_sub_offset(0, positions.numel() / n * rows)?,
                        row_lanes: row_lanes.try_sub_offset(0, row_lanes.numel() / n * rows)?,
                        h: h.try_sub_offset(0, h.numel() / n * rows)?,
                        tmp: tmp.try_sub_offset(0, tmp.numel() / n * rows)?,
                        fa_q: fa_q.try_sub_offset(0, fa_q.numel() / n * rows)?,
                        fa_k: fa_k.try_sub_offset(0, fa_k.numel() / n * rows)?,
                        fa_v: fa_v.try_sub_offset(0, fa_v.numel() / n * rows)?,
                        fa_attn_out: fa_attn_out
                            .try_sub_offset(0, fa_attn_out.numel() / n * rows)?,
                        fa_gate: fa_gate.try_sub_offset(0, fa_gate.numel() / n * rows)?,
                        conv_bcx: conv_bcx.try_sub_offset(0, conv_bcx.numel() / n * rows)?,
                        conv_y: conv_y.try_sub_offset(0, conv_y.numel() / n * rows)?,
                        conv_state_batch: conv_state_batch
                            .try_sub_offset(0, conv_state_batch.numel() / n * rows)?,
                        ffn_tmp: ffn_tmp.try_sub_offset(0, ffn_tmp.numel() / n * rows)?,
                        dense_gate: dense_gate.try_sub_offset(0, dense_gate.numel() / n * rows)?,
                        dense_up: dense_up.try_sub_offset(0, dense_up.numel() / n * rows)?,
                        dense_act: dense_act.try_sub_offset(0, dense_act.numel() / n * rows)?,
                        proj_out: proj_out.try_sub_offset(0, proj_out.numel() / n * rows)?,
                        sandwich_buf: sandwich_buf
                            .try_sub_offset(0, sandwich_buf.numel() / n * rows)?,
                        final_norm_buf: final_norm_buf
                            .try_sub_offset(0, final_norm_buf.numel() / n * rows)?,
                        rotation: rotation.try_sub_offset(0, rotation.numel() / n * rows)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((conv_arenas, scratch, kv_lanes, conv_lanes))
        })();

        let (conv_arenas, scratch, kv_lanes, conv_lanes) = match build {
            Ok(value) => value,
            Err(error) => {
                for tensor in owned {
                    let _ = gpu.free_tensor(tensor);
                }
                let _ = kv_arena.free_gpu(gpu);
                return Err(error);
            }
        };
        Ok(Self {
            lane_capacity,
            max_rows,
            kv_arena,
            kv_lanes,
            conv_arenas,
            conv_lanes,
            owned,
            scratch,
            host_tokens: vec![0; n],
            host_positions: vec![0; n],
            host_row_lanes: vec![0; n],
        })
    }

    /// Free all lane-owned GPU buffers. Lane views are non-owning.
    pub fn free_gpu(self, gpu: &mut Gpu) {
        let _ = self.kv_arena.free_gpu(gpu);
        for tensor in self.owned {
            let _ = gpu.free_tensor(tensor);
        }
    }

    /// Staged lane count. The loader validates joint-prefill slots against it.
    pub fn lane_count(&self) -> usize {
        self.max_rows
    }

    /// Per-lane KV row capacity.
    pub fn lane_capacity(&self) -> usize {
        self.lane_capacity
    }

    /// The KV view of one lane; byte 0 of each view buffer is the lane's
    /// base. Used by the loader's session capture of lane-run turns
    /// (HIPF-2257).
    pub fn kv_lane(&self, slot: usize) -> Option<&KvCache> {
        self.kv_lanes.get(slot)
    }

    /// The convolution ring views of one lane; byte 0 of each view buffer is
    /// the lane's base.
    pub fn conv_lane(&self, slot: usize) -> Option<&[GpuTensor]> {
        self.conv_lanes.get(slot).map(Vec::as_slice)
    }

    /// The lane-major Q8 KV arena the chunked prefill appends into.
    pub(crate) fn kv_arena(&self) -> &KvCache {
        &self.kv_arena
    }

    /// Per-lane conv ring views the chunked prefill advances.
    pub(crate) fn conv_lanes(&self) -> &[Vec<GpuTensor>] {
        &self.conv_lanes
    }
}

/// Copy the resident request's committed KV and convolution history into a lane.
pub fn copy_resident_to_lane(
    gpu: &mut Gpu,
    state: &Lfm3State,
    lanes: &mut LaneState,
    lane: usize,
    rows: usize,
) -> Result<()> {
    validate_transfer(state, lanes, lane, rows)?;
    if rows > state.n_tokens {
        return Err("lfm3 cannot park uncommitted rows".into());
    }
    copy_kv_prefix(gpu, &lanes.kv_lanes[lane], &state.kv, rows)?;
    copy_conv_prefix(gpu, &lanes.conv_lanes[lane], &state.conv_states)?;
    Ok(())
}

/// Restore a lane's committed KV and convolution history into the resident state.
pub fn copy_lane_to_resident(
    gpu: &mut Gpu,
    state: &mut Lfm3State,
    lanes: &LaneState,
    lane: usize,
    rows: usize,
) -> Result<()> {
    validate_transfer(state, lanes, lane, rows)?;
    copy_kv_prefix(gpu, &state.kv, &lanes.kv_lanes[lane], rows)?;
    copy_conv_prefix(gpu, &state.conv_states, &lanes.conv_lanes[lane])?;
    state.n_tokens = rows;
    Ok(())
}

/// Run one shared batch, or let the runtime exact recipe replay singleton rows.
pub fn run_lane_epoch(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    state: &mut Lfm3State,
    lanes: &mut LaneState,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    validate_rows(cfg, lanes, tokens, rows)?;
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("lfm3 lane epoch requires an AR head".into());
    };
    if picks.len() != tokens.len() {
        return Err("lfm3 lane epoch needs one capture pick per row".into());
    }
    match rows.recipe {
        EpochRecipe::LaneRows => run_batched(cfg, weights, lanes, gpu, tokens, rows, output, picks),
        EpochRecipe::ExactLaneRows => {
            let full = full_mask(tokens.len());
            if rows.active_mask != full {
                return Err("lfm3 exact lane rows cannot contain masked rows".into());
            }
            hipfire_dispatch::pipeline::singleton::run(
                tokens,
                rows.positions,
                rows.row_slot,
                |row, lane, token, position| {
                    step_one(
                        cfg, weights, state, lanes, gpu, lane, token, position, output, row,
                        picks[row],
                    )
                },
            )
        }
    }
}

fn q8_row_bytes(kv: &KvCache) -> Result<usize> {
    kv.n_kv_heads
        .checked_mul(kv.head_dim / 32)
        .and_then(|n| n.checked_mul(34))
        .ok_or_else(|| "lfm3 lane Q8 row size overflow".into())
}

fn lane_view(gpu: &mut Gpu, arena: &KvCache, lane_capacity: usize, lane: usize) -> Result<KvCache> {
    let lane_bytes = lane_capacity
        .checked_mul(q8_row_bytes(arena)?)
        .ok_or("lfm3 lane KV view size overflow")?;
    if !lane_bytes.is_multiple_of(4) {
        return Err(format!("lfm3 lane KV view has non-word size {lane_bytes}"));
    }
    let words = lane_bytes / 4;
    let offset = lane
        .checked_mul(words)
        .ok_or("lfm3 lane KV view offset overflow")?;
    let views = |tensors: &[GpuTensor]| {
        tensors
            .iter()
            .map(|tensor| {
                tensor
                    .try_sub_offset(offset, words)
                    .map_err(|e| format!("lfm3 lane KV view: {e}"))
            })
            .collect::<Result<Vec<_>>>()
    };
    let mut view = KvCache::new_gpu_q8(gpu, 0, arena.n_kv_heads, arena.head_dim, lane_capacity)
        .map_err(|e| format!("lfm3 lane KV view: {e:?}"))?;
    view.k_gpu = views(&arena.k_gpu)?;
    view.v_gpu = views(&arena.v_gpu)?;
    Ok(view)
}

fn validate_transfer(state: &Lfm3State, lanes: &LaneState, lane: usize, rows: usize) -> Result<()> {
    if state.max_seq != lanes.lane_capacity {
        return Err("lfm3 resident and lane KV capacities differ".into());
    }
    if lane >= lanes.max_rows {
        return Err(format!("lfm3 lane {lane} is outside 0..{}", lanes.max_rows));
    }
    if rows > lanes.lane_capacity {
        return Err(format!(
            "lfm3 transfer row count {rows} exceeds lane capacity"
        ));
    }
    if state.kv.k_gpu.len() != lanes.kv_lanes[lane].k_gpu.len()
        || state.kv.v_gpu.len() != lanes.kv_lanes[lane].v_gpu.len()
        || state.conv_states.len() != lanes.conv_lanes[lane].len()
    {
        return Err("lfm3 resident and lane state shapes differ".into());
    }
    Ok(())
}

fn copy_kv_prefix(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    if dst.k_gpu.len() != src.k_gpu.len() || dst.v_gpu.len() != src.v_gpu.len() {
        return Err("lfm3 KV transfer slot counts differ".into());
    }
    let bytes = rows
        .checked_mul(q8_row_bytes(src)?)
        .ok_or("lfm3 KV transfer size overflow")?;
    for (dst, src) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        if bytes > dst.buf.size() || bytes > src.buf.size() {
            return Err("lfm3 KV transfer exceeds a slot".into());
        }
        if bytes > 0 {
            gpu.memcpy_dtod_at_auto(&dst.buf, 0, &src.buf, 0, bytes)
                .map_err(|e| format!("lfm3 KV transfer: {e:?}"))?;
        }
    }
    Ok(())
}

fn copy_conv_prefix(gpu: &mut Gpu, dst: &[GpuTensor], src: &[GpuTensor]) -> Result<()> {
    if dst.len() != src.len() {
        return Err("lfm3 convolution transfer layer counts differ".into());
    }
    for (dst, src) in dst.iter().zip(src) {
        if dst.byte_size() != src.byte_size() {
            return Err("lfm3 convolution transfer sizes differ".into());
        }
        gpu.memcpy_dtod_auto(&dst.buf, &src.buf, src.byte_size())
            .map_err(|e| format!("lfm3 convolution transfer: {e:?}"))?;
    }
    Ok(())
}

pub(crate) fn full_mask(rows: usize) -> u64 {
    if rows == 64 {
        u64::MAX
    } else {
        (1u64 << rows) - 1
    }
}

fn lane_for_row(
    row: usize,
    row_slot: Option<&[usize]>,
    active_mask: u64,
    lane_count: usize,
) -> Result<Option<usize>> {
    if active_mask & (1u64 << row) == 0 {
        return Ok(None);
    }
    let lane = row_slot.map_or(row, |slots| slots[row]);
    if lane >= lane_count {
        return Err(format!("lfm3 row {row} maps to invalid lane {lane}"));
    }
    Ok(Some(lane))
}

fn validate_rows(
    cfg: &Lfm3Config,
    lanes: &LaneState,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let n = tokens.len();
    if n == 0 || n > lanes.max_rows || rows.positions.len() != n {
        return Err("lfm3 lane epoch has invalid row count or positions".into());
    }
    if rows.row_slot.is_some_and(|slots| slots.len() != n) {
        return Err("lfm3 lane row-slot length differs from row count".into());
    }
    if rows.active_mask & !full_mask(n) != 0 {
        return Err("lfm3 lane active mask exceeds its row count".into());
    }
    if tokens.iter().any(|&token| token as usize >= cfg.vocab_size) {
        return Err("lfm3 lane token is outside the vocabulary".into());
    }
    let mut seen = 0u64;
    for row in 0..n {
        let Some(lane) = lane_for_row(row, rows.row_slot, rows.active_mask, lanes.max_rows)? else {
            continue;
        };
        if rows.positions[row] >= lanes.lane_capacity {
            return Err(format!(
                "lfm3 lane position {} exceeds capacity",
                rows.positions[row]
            ));
        }
        if seen & (1 << lane) != 0 {
            return Err(format!(
                "lfm3 lane {lane} appears more than once in an epoch"
            ));
        }
        seen |= 1 << lane;
    }
    if seen == 0 {
        return Err("lfm3 lane epoch has no active rows".into());
    }
    Ok(())
}

fn run_batched(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    lanes: &mut LaneState,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
    head: EpochHead<'_>,
    picks: &[LanePick],
) -> Result<()> {
    let n = tokens.len();
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let s = &lanes.scratch[n - 1];
    for (i, &token) in tokens.iter().enumerate() {
        lanes.host_tokens[i] = i32::try_from(token).map_err(|_| "lfm3 token exceeds i32")?;
        lanes.host_positions[i] =
            i32::try_from(rows.positions[i]).map_err(|_| "lfm3 position exceeds i32")?;
        lanes.host_row_lanes[i] = if rows.active_mask & (1u64 << i) == 0 {
            0
        } else {
            i32::try_from(
                lane_for_row(i, rows.row_slot, rows.active_mask, lanes.max_rows)?.unwrap(),
            )
            .map_err(|_| "lfm3 lane index exceeds i32")?
        };
    }
    gpu.hip
        .memcpy_htod(&s.tokens.buf, i32_bytes(&lanes.host_tokens[..n]))
        .map_err(|e| format!("lfm3 lane token upload: {e:?}"))?;
    gpu.hip
        .memcpy_htod(&s.positions.buf, i32_bytes(&lanes.host_positions[..n]))
        .map_err(|e| format!("lfm3 lane position upload: {e:?}"))?;
    if rows.row_slot.is_some() {
        gpu.hip
            .memcpy_htod(&s.row_lanes.buf, i32_bytes(&lanes.host_row_lanes[..n]))
            .map_err(|e| format!("lfm3 lane map upload: {e:?}"))?;
    }

    let h = &s.h;
    match weights.embed_format {
        EmbeddingFormat::Q8_0 => gpu
            .embedding_lookup_q8_batched(&weights.embed, h, &s.tokens, n, hidden)
            .map_err(|e| format!("lfm3 lane embedding lookup: {e:?}"))?,
        EmbeddingFormat::HFQ4G256 => gpu
            .embedding_lookup_hfq4g256_batched(&weights.embed, h, &s.tokens, n, hidden)
            .map_err(|e| format!("lfm3 lane embedding lookup: {e:?}"))?,
        EmbeddingFormat::F32 => gpu
            .embedding_lookup_f32_batched(&weights.embed, h, &s.tokens, n, hidden)
            .map_err(|e| format!("lfm3 lane embedding lookup: {e:?}"))?,
        other => {
            return Err(format!(
                "lfm3 lane embedding format {other:?} is unsupported"
            ))
        }
    }

    let row_lanes = rows.row_slot.map(|_| &s.row_lanes);
    let ctx = DispatchCtx::new(gpu);
    let layers =
        weights.layers.iter().map(
            |layer| hipfire_dispatch::pipeline::batched::DenseLayerBatch {
                operator_norm: &layer.operator_norm,
                post_operator_norm: layer.post_operator_norm.as_ref(),
                mixer: &layer.mixer,
                ffn_norm: &layer.ffn_norm,
                post_ffn_norm: layer.post_ffn_norm.as_ref(),
                w1: layer.ffn.w1.dispatch_ref(),
                w3: layer.ffn.w3.dispatch_ref(),
                w2: layer.ffn.w2.dispatch_ref(),
            },
        );
    hipfire_dispatch::pipeline::batched::execute_dense_layer_sequence(
        gpu,
        &ctx,
        layers,
        hipfire_dispatch::pipeline::batched::DenseLayerBatchScratch {
            rows: n,
            hidden,
            eps: cfg.rms_norm_eps,
            sandwich_norm: cfg.use_sandwich_norm,
            x: h,
            mixer_input: &s.tmp,
            ffn_input: &s.ffn_tmp,
            gate: &s.dense_gate,
            up: &s.dense_up,
            act: &s.dense_act,
            output: &s.proj_out,
            sandwich: &s.sandwich_buf,
            rotation: &s.rotation,
        },
        |gpu, ctx, layer_idx, mixer, input, output| {
            let result = match mixer {
                Mixer::Conv(conv) => batched_conv(
                    cfg, conv, ctx, gpu, lanes, rows, n, layer_idx, input, output,
                ),
                Mixer::Attention(attn) => batched_attention(
                    cfg,
                    attn,
                    ctx,
                    gpu,
                    lanes,
                    rows,
                    n,
                    layer_idx,
                    input,
                    output,
                    &s.positions,
                    row_lanes,
                ),
            };
            result.map_err(hipfire_dispatch::types::DispatchError::Hip)
        },
    )
    .map_err(|e| format!("lfm3 lane layer sequence: {e}"))?;

    gpu.rmsnorm_batched(
        h,
        &weights.embedding_norm,
        &s.final_norm_buf,
        n,
        hidden,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("lfm3 lane final norm: {e:?}"))?;
    let logits = head.logits.try_sub_offset(0, n * vocab)?;
    batched_project(
        gpu,
        &ctx,
        &weights.lm_head,
        &s.final_norm_buf,
        &logits,
        &s.rotation,
        n,
        cfg.num_hidden_layers,
        "lm head",
    )?;
    if picks.contains(&LanePick::Top1) {
        let top1 = head.top1.ok_or("lfm3 top1 rows have no argmax buffer")?;
        lane_top1(gpu, &logits, top1, 0, n, vocab)?;
    }
    Ok(())
}

fn batched_conv(
    cfg: &Lfm3Config,
    conv: &ConvWeights,
    ctx: &DispatchCtx,
    gpu: &mut Gpu,
    lanes: &LaneState,
    rows: &LaneRows<'_>,
    n: usize,
    layer: usize,
    input: &GpuTensor,
    output: &GpuTensor,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let hist = hidden * (cfg.conv_kernel_size - 1);
    let s = &lanes.scratch[n - 1];
    batched_project(
        gpu,
        ctx,
        &conv.in_proj,
        input,
        &s.conv_bcx,
        &s.rotation,
        n,
        layer,
        "conv in_proj",
    )?;

    let identity = rows.active_mask == full_mask(n)
        && rows
            .row_slot
            .is_none_or(|slots| slots.iter().enumerate().all(|(row, &lane)| row == lane));
    let state_batch = if identity {
        &lanes.conv_arenas[conv.conv_state_idx]
    } else {
        for row in 0..n {
            if let Some(lane) = lane_for_row(row, rows.row_slot, rows.active_mask, lanes.max_rows)?
            {
                let src = &lanes.conv_lanes[lane][conv.conv_state_idx];
                gpu.memcpy_dtod_at_auto(
                    &s.conv_state_batch.buf,
                    row * hist * 4,
                    &src.buf,
                    0,
                    hist * 4,
                )
                .map_err(|e| format!("lfm3 conv state gather: {e:?}"))?;
            }
        }
        &s.conv_state_batch
    };
    gpu.conv1d_gated_decode_f32(
        &s.conv_bcx,
        state_batch,
        &conv.conv_weight,
        &s.conv_y,
        n,
        hidden,
        cfg.conv_kernel_size,
    )
    .map_err(|e| format!("lfm3 lane conv: {e:?}"))?;
    if !identity {
        for row in 0..n {
            if let Some(lane) = lane_for_row(row, rows.row_slot, rows.active_mask, lanes.max_rows)?
            {
                let dst = &lanes.conv_lanes[lane][conv.conv_state_idx];
                gpu.memcpy_dtod_at_auto(
                    &dst.buf,
                    0,
                    &s.conv_state_batch.buf,
                    row * hist * 4,
                    hist * 4,
                )
                .map_err(|e| format!("lfm3 conv state scatter: {e:?}"))?;
            }
        }
    }
    batched_project(
        gpu,
        ctx,
        &conv.out_proj,
        &s.conv_y,
        output,
        &s.rotation,
        n,
        layer,
        "conv out_proj",
    )
}

fn batched_attention(
    cfg: &Lfm3Config,
    attn: &AttnWeights,
    ctx: &DispatchCtx,
    gpu: &mut Gpu,
    lanes: &LaneState,
    rows: &LaneRows<'_>,
    n: usize,
    layer: usize,
    input: &GpuTensor,
    output: &GpuTensor,
    positions: &GpuTensor,
    row_lanes: Option<&GpuTensor>,
) -> Result<()> {
    let s = &lanes.scratch[n - 1];
    batched_project(
        gpu,
        ctx,
        &attn.wq,
        input,
        &s.fa_q,
        &s.rotation,
        n,
        layer,
        "q proj",
    )?;
    batched_project(
        gpu,
        ctx,
        &attn.wk,
        input,
        &s.fa_k,
        &s.rotation,
        n,
        layer,
        "k proj",
    )?;
    batched_project(
        gpu,
        ctx,
        &attn.wv,
        input,
        &s.fa_v,
        &s.rotation,
        n,
        layer,
        "v proj",
    )?;
    gpu.rmsnorm_batched(
        &s.fa_q,
        &attn.q_norm,
        &s.fa_q,
        n * cfg.num_attention_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("lfm3 lane L{layer} q norm: {e:?}"))?;
    gpu.rmsnorm_batched(
        &s.fa_k,
        &attn.k_norm,
        &s.fa_k,
        n * cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("lfm3 lane L{layer} k norm: {e:?}"))?;

    let rope = cfg.rope_for(layer);
    let n_rot = rope.n_rot(cfg.head_dim);
    if rope.partial_rotary_factor < 1.0 {
        gpu.rope_zero_tail_f32_batched(
            &s.fa_q,
            &s.fa_k,
            positions,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            n_rot / 2,
            rope.theta,
            n,
            0,
        )
        .map_err(|e| format!("lfm3 lane L{layer} zero-tail RoPE: {e:?}"))?;
    } else {
        gpu.rope_partial_interleaved_f32_batched(
            &s.fa_q,
            &s.fa_k,
            positions,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            n_rot,
            rope.theta,
            n,
            0,
        )
        .map_err(|e| format!("lfm3 lane L{layer} RoPE: {e:?}"))?;
    }

    let kv_idx = attn.kv_idx;
    let k_cache = lanes
        .kv_arena
        .k_gpu
        .get(kv_idx)
        .ok_or_else(|| format!("lfm3 lane L{layer} has no K slot {kv_idx}"))?;
    let v_cache = lanes
        .kv_arena
        .v_gpu
        .get(kv_idx)
        .ok_or_else(|| format!("lfm3 lane L{layer} has no V slot {kv_idx}"))?;
    gpu.kv_cache_write_q8_0_independent_masked(
        k_cache,
        &s.fa_k,
        positions,
        cfg.num_key_value_heads,
        cfg.head_dim,
        n,
        lanes.lane_capacity,
        rows.active_mask,
        row_lanes,
    )
    .map_err(|e| format!("lfm3 lane L{layer} K write: {e:?}"))?;
    gpu.kv_cache_write_q8_0_independent_masked(
        v_cache,
        &s.fa_v,
        positions,
        cfg.num_key_value_heads,
        cfg.head_dim,
        n,
        lanes.lane_capacity,
        rows.active_mask,
        row_lanes,
    )
    .map_err(|e| format!("lfm3 lane L{layer} V write: {e:?}"))?;
    let window = if cfg.mixer(layer) == MixerKind::SlidingAttention {
        cfg.sliding_window
    } else {
        0
    };
    gpu.attention_q8_0_kv_independent_masked_windowed(
        &s.fa_q,
        k_cache,
        v_cache,
        &s.fa_attn_out,
        positions,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        lanes.lane_capacity,
        lanes.lane_capacity,
        n,
        rows.active_mask,
        window,
        row_lanes,
    )
    .map_err(|e| format!("lfm3 lane L{layer} Q8 attention: {e:?}"))?;
    batched_project(
        gpu,
        ctx,
        &attn.gate_proj,
        input,
        &s.fa_gate,
        &s.rotation,
        n,
        layer,
        "gate proj",
    )?;
    gpu.sigmoid_head_gate_mul_f32(&s.fa_attn_out, &s.fa_gate, cfg.head_dim)
        .map_err(|e| format!("lfm3 lane L{layer} sigmoid gate: {e:?}"))?;
    batched_project(
        gpu,
        ctx,
        &attn.wo,
        &s.fa_attn_out,
        output,
        &s.rotation,
        n,
        layer,
        "o proj",
    )
}

pub(crate) fn batched_project(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    weight: &WeightTensor,
    input: &GpuTensor,
    output: &GpuTensor,
    rotation: &GpuTensor,
    rows: usize,
    layer: usize,
    label: &str,
) -> Result<()> {
    let step = Step::Project(ProjectOp {
        weight: weight.dispatch_ref(),
        input,
        output,
        rows,
        rotation: Some(rotation),
        ladder: ProjectLadder::Gemm,
        residual: None,
        grouped: None,
    });
    execute_steps(gpu, ctx, &[step]).map_err(|e| format!("lfm3 lane L{layer} {label}: {e}"))
}

fn step_one(
    cfg: &Lfm3Config,
    weights: &Lfm3Weights,
    state: &mut Lfm3State,
    lanes: &mut LaneState,
    gpu: &mut Gpu,
    lane: usize,
    token: u32,
    position: usize,
    head: EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    let lane_kv = lanes
        .kv_lanes
        .get_mut(lane)
        .ok_or_else(|| format!("lfm3 lane {lane} is not staged"))?;
    let lane_conv = lanes
        .conv_lanes
        .get_mut(lane)
        .ok_or_else(|| format!("lfm3 lane {lane} has no convolution state"))?;
    let logits = head
        .logits
        .try_sub_offset(row * cfg.vocab_size, cfg.vocab_size)?;
    let resident = state.n_tokens;
    std::mem::swap(&mut state.kv, lane_kv);
    std::mem::swap(&mut state.conv_states, lane_conv);
    let out = decode_step_device(
        cfg,
        weights,
        state,
        gpu,
        Some(token),
        position as u32,
        Some(&logits),
    );
    std::mem::swap(&mut state.conv_states, lane_conv);
    std::mem::swap(&mut state.kv, lane_kv);
    state.n_tokens = resident;
    out?;
    if pick == LanePick::Top1 {
        let top1 = head.top1.ok_or("lfm3 exact row has no argmax buffer")?;
        lane_top1(gpu, &logits, top1, row, 1, cfg.vocab_size)?;
    }
    Ok(())
}

fn lane_top1(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    top1: &GpuTensor,
    start: usize,
    rows: usize,
    vocab: usize,
) -> Result<()> {
    use rdna_compute::tensor_ops::{argmax_f32, ArgmaxF32};
    // LaneStore allocates one F32 word per index. The singleton kernel takes a byte view.
    let mut indices = top1.try_sub_offset(start, rows)?;
    indices.dtype = DType::Raw;
    indices.shape[0] = rows * size_of::<u32>();
    argmax_f32(
        gpu,
        &ArgmaxF32 {
            logits,
            indices: &indices,
            rows,
            vocab,
        },
    )
    .map_err(|e| format!("lfm3 lane argmax: {e:?}"))
}

pub(crate) fn i32_bytes(values: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a HIP GPU"]
    fn lane_top1_prefers_the_lowest_finite_maximum() {
        let mut gpu = Gpu::init().unwrap();
        let mut values = [0.0; 1024];
        values[5] = 1.0;
        values[256] = 1.0;
        values[512 + 7] = 1.0;
        values[512 + 300] = f32::INFINITY;
        let logits = gpu.upload_f32(&values, &[1024]).unwrap();
        let indices = gpu.zeros(&[4], DType::F32).unwrap();
        lane_top1(&mut gpu, &logits, &indices, 0, 2, 512).unwrap();
        for row in 0..2 {
            let input = logits.try_sub_offset(row * 512, 512).unwrap();
            lane_top1(&mut gpu, &input, &indices, 2 + row, 1, 512).unwrap();
        }
        let actual = gpu.download_raw_bytes(&indices).unwrap();
        gpu.free_tensor(indices).unwrap();
        gpu.free_tensor(logits).unwrap();
        assert_eq!(actual, [5u32, 7, 5, 7].map(u32::to_ne_bytes).concat());
    }

    #[test]
    fn mapped_rows_keep_sparse_permuted_lane_ids() {
        let slots = [5, 1, 3];
        let mask = 0b111;
        assert_eq!(lane_for_row(0, Some(&slots), mask, 6).unwrap(), Some(5));
        assert_eq!(lane_for_row(1, Some(&slots), mask, 6).unwrap(), Some(1));
        assert_eq!(lane_for_row(2, Some(&slots), mask, 6).unwrap(), Some(3));
    }

    #[test]
    fn masked_row_does_not_read_its_slot() {
        let slots = [usize::MAX, 2];
        assert_eq!(lane_for_row(0, Some(&slots), 0b10, 4).unwrap(), None);
        assert_eq!(lane_for_row(1, Some(&slots), 0b10, 4).unwrap(), Some(2));
    }
}
