// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Layer-synchronous batched EP rows for MiniMax direct engine lanes.

use crate::minimax::{MiniMaxConfig, MiniMaxState, MiniMaxWeights};
use hipfire_runtime::llama::{
    fused_silu_mul_rotate_mq_batched_for, rotate_x_mq_batched_for, weight_gemm, KvCache,
};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::{DType, Gpu, GpuTensor};
const MAX_EP_RANKS: usize = 64;

/// Reusable per-rank scratch for a direct-lane EP forward. Rank zero also owns
/// the batched logits and argmax outputs. The slot KV arena is independent of
/// the singleton `MiniMaxState` and is passed to [`forward_rows`].
pub struct EpLaneWorkspace {
    rows: usize,
    x: GpuTensor,
    tmp: GpuTensor,
    fq: GpuTensor,
    fk: GpuTensor,
    fv: GpuTensor,
    attn_out: GpuTensor,
    o: GpuTensor,
    ffn_tmp: GpuTensor,
    ffn_x_rot: GpuTensor,
    router_logits: GpuTensor,
    topk_idx: GpuTensor,
    topk_w: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    rot: GpuTensor,
    down_exp: GpuTensor,
    pos_array: GpuTensor,
    row_lane: GpuTensor,
    partial: GpuTensor,
    logits: Option<GpuTensor>,
    top1: Option<GpuTensor>,
    pos_host: Box<[i32]>,
    lane_host: Box<[i32]>,
}

impl EpLaneWorkspace {
    /// Allocate once at lane-pool staging so a forward performs no GPU
    /// allocation. `head` is true only on EP rank zero.
    pub fn new(
        gpu: &mut Gpu,
        cfg: &MiniMaxConfig,
        rows: usize,
        head: bool,
    ) -> Result<Self, String> {
        if !(1..=64).contains(&rows) {
            return Err(format!(
                "MiniMax EP lane workspace rows {rows} outside 1..=64"
            ));
        }
        let len = |label: &str, dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .ok_or_else(|| format!("MiniMax EP lane workspace {label} size overflow"))
        };
        let hidden = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let experts = cfg.num_local_experts;
        let top_k = cfg.num_experts_per_tok;
        let inter = cfg.intermediate_size;
        let shapes = [
            (len("x", &[rows, hidden])?, "x"),
            (len("tmp", &[rows, hidden])?, "tmp"),
            (len("q", &[rows, q_dim])?, "q"),
            (len("k", &[rows, kv_dim])?, "k"),
            (len("v", &[rows, kv_dim])?, "v"),
            (len("attention output", &[rows, q_dim])?, "attention output"),
            (len("o", &[rows, hidden])?, "o"),
            (len("ffn", &[rows, hidden])?, "ffn"),
            (len("rotated ffn", &[rows, hidden])?, "rotated ffn"),
            (len("router", &[rows, experts])?, "router"),
            (len("top-k ids", &[rows, top_k])?, "top-k ids"),
            (len("top-k weights", &[rows, top_k])?, "top-k weights"),
            (len("gate", &[rows, top_k, inter])?, "gate"),
            (len("up", &[rows, top_k, inter])?, "up"),
            (len("rot", &[rows, top_k, inter])?, "rot"),
            (len("down", &[rows, top_k, hidden])?, "down"),
            (rows, "positions"),
            (rows, "row lanes"),
            (len("EP partial", &[rows, hidden])?, "EP partial"),
        ];
        let mut tensors = Vec::with_capacity(shapes.len() + usize::from(head) * 2);
        let allocated = (|| {
            for (elements, label) in shapes {
                tensors.push(
                    gpu.alloc_tensor(&[elements], DType::F32)
                        .map_err(|e| format!("MiniMax EP lane workspace {label}: {e:?}"))?,
                );
            }
            if head {
                tensors.push(
                    gpu.alloc_tensor(&[len("logits", &[rows, cfg.vocab_size])?], DType::F32)
                        .map_err(|e| format!("MiniMax EP lane workspace logits: {e:?}"))?,
                );
                tensors.push(
                    gpu.alloc_tensor(&[rows], DType::F32)
                        .map_err(|e| format!("MiniMax EP lane workspace top1: {e:?}"))?,
                );
            }
            Ok::<_, String>(())
        })();
        if let Err(error) = allocated {
            for tensor in tensors {
                let _ = gpu.free_tensor(tensor);
            }
            return Err(error);
        }
        let mut tensors = tensors.into_iter();
        let mut take = || {
            tensors
                .next()
                .expect("all MiniMax EP workspace tensors staged")
        };
        Ok(Self {
            rows,
            x: take(),
            tmp: take(),
            fq: take(),
            fk: take(),
            fv: take(),
            attn_out: take(),
            o: take(),
            ffn_tmp: take(),
            ffn_x_rot: take(),
            router_logits: take(),
            topk_idx: take(),
            topk_w: take(),
            gate: take(),
            up: take(),
            rot: take(),
            down_exp: take(),
            pos_array: take(),
            row_lane: take(),
            partial: take(),
            logits: head.then(&mut take),
            top1: head.then(&mut take),
            pos_host: vec![0; rows].into_boxed_slice(),
            lane_host: vec![0; rows].into_boxed_slice(),
        })
    }

    /// Return all owned GPU tensors to their rank's pool, continuing after a
    /// free error so one faulty buffer does not leak the rest of the workspace.
    pub fn free_gpu(self, gpu: &mut Gpu) -> Result<(), String> {
        let Self {
            rows: _,
            x,
            tmp,
            fq,
            fk,
            fv,
            attn_out,
            o,
            ffn_tmp,
            ffn_x_rot,
            router_logits,
            topk_idx,
            topk_w,
            gate,
            up,
            rot,
            down_exp,
            pos_array,
            row_lane,
            partial,
            logits,
            top1,
            pos_host: _,
            lane_host: _,
        } = self;
        let mut first_error = None;
        for (label, tensor) in [
            ("x", x),
            ("tmp", tmp),
            ("q", fq),
            ("k", fk),
            ("v", fv),
            ("attention output", attn_out),
            ("o", o),
            ("ffn", ffn_tmp),
            ("rotated ffn", ffn_x_rot),
            ("router", router_logits),
            ("top-k ids", topk_idx),
            ("top-k weights", topk_w),
            ("gate", gate),
            ("up", up),
            ("rot", rot),
            ("down", down_exp),
            ("positions", pos_array),
            ("row lanes", row_lane),
            ("EP partial", partial),
        ]
        .into_iter()
        .chain(logits.map(|tensor| ("logits", tensor)))
        .chain(top1.map(|tensor| ("top1", tensor)))
        {
            if let Err(error) = gpu.free_tensor(tensor) {
                first_error.get_or_insert_with(|| {
                    format!("free MiniMax EP lane workspace {label}: {error:?}")
                });
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

/// Per-row lane addresses for one shared, layer-synchronous EP forward.
pub struct EpLaneRows<'a> {
    pub kv_per_rank: &'a [KvCache],
    pub lane_capacity: usize,
    /// The actual decode slot count the KV arenas are sized for. The
    /// workspace row budget is independent of it.
    pub lane_count: usize,
    pub positions: &'a [usize],
    pub row_lanes: &'a [usize],
}

/// The 64-bit row mask of a tile of `rows` rows.
fn row_mask(rows: usize) -> Result<u64, String> {
    if rows == 0 || rows > 64 {
        return Err(format!(
            "MiniMax EP lane forward row count {rows} is unsupported"
        ));
    }
    Ok(if rows == 64 {
        u64::MAX
    } else {
        (1u64 << rows) - 1
    })
}

/// Pure geometry check of one shared forward, before any GPU call.
/// `workspace_rows` is the tile budget of the rank's workspace; `lane_count`
/// is the actual decode slot count. The KV arena must hold exactly
/// `lane_count` lanes of `lane_capacity` rows each, whatever the workspace
/// budget is. Every row stays inside its lane and position bounds, and no
/// two rows repeat a (lane, position) pair.
fn validate_row_geometry(
    rows: usize,
    workspace_rows: usize,
    lane_capacity: usize,
    lane_count: usize,
    physical_cap: usize,
    positions: &[usize],
    row_lanes: &[usize],
) -> Result<(), String> {
    row_mask(rows)?;
    if rows > workspace_rows {
        return Err(format!(
            "MiniMax EP lane forward row count {rows} exceeds the workspace budget {workspace_rows}"
        ));
    }
    if lane_capacity == 0 || lane_capacity > i32::MAX as usize {
        return Err(format!(
            "MiniMax EP lane capacity {lane_capacity} is invalid"
        ));
    }
    if lane_count == 0 || lane_count > MAX_EP_RANKS {
        return Err(format!(
            "MiniMax EP lane slot count {lane_count} is invalid"
        ));
    }
    if physical_cap == 0
        || physical_cap % lane_capacity != 0
        || physical_cap / lane_capacity != lane_count
    {
        return Err(format!(
            "MiniMax EP lane KV geometry {physical_cap} rows at capacity {lane_capacity} does not match {lane_count} slots"
        ));
    }
    if positions.len() != rows || row_lanes.len() != rows {
        return Err(format!(
            "MiniMax EP lane row map length mismatch: rows={rows}, positions={}, row_lanes={}",
            positions.len(),
            row_lanes.len()
        ));
    }
    for i in 0..rows {
        if positions[i] >= lane_capacity || row_lanes[i] >= lane_count {
            return Err(format!(
                "MiniMax EP lane row {i} position {} or lane {} is outside capacity {lane_capacity} / {lane_count} slots",
                positions[i], row_lanes[i]
            ));
        }
        if (0..i).any(|j| row_lanes[j] == row_lanes[i] && positions[j] == positions[i]) {
            return Err(format!(
                "MiniMax EP lane rows repeat position {} in lane {}",
                positions[i], row_lanes[i]
            ));
        }
    }
    Ok(())
}

/// Run one batched forward over every row on every expert rank. Replicated
/// attention and routing run independently; each layer reduces only its routed
/// expert partial before the next layer consumes the residual.
pub fn forward_rows(
    gpus: &mut Gpus,
    weights: &[MiniMaxWeights],
    cfg: &MiniMaxConfig,
    states: &[MiniMaxState],
    workspaces: &mut [EpLaneWorkspace],
    tokens: &[u32],
    lanes: &EpLaneRows<'_>,
) -> Result<Vec<u32>, String> {
    let ranks = gpus.devices.len();
    let rows = tokens.len();
    let full_mask = row_mask(rows)?;
    if ranks == 0
        || ranks > MAX_EP_RANKS
        || weights.len() != ranks
        || states.len() != ranks
        || workspaces.len() != ranks
        || lanes.kv_per_rank.len() != ranks
        || lanes.positions.len() != rows
        || lanes.row_lanes.len() != rows
    {
        return Err(format!(
            "MiniMax EP lane forward shape mismatch: ranks={ranks}, weights={}, states={}, workspaces={}, kv={}, tokens={rows}, positions={}, row_lanes={}",
            weights.len(), states.len(), workspaces.len(), lanes.kv_per_rank.len(),
            lanes.positions.len(), lanes.row_lanes.len()
        ));
    }
    if !weights.iter().all(super::forward::forward_batch_supported) {
        return Err("MiniMax EP lane rows need batched expert kernels on every rank".into());
    }
    for r in 0..ranks {
        let kv = &lanes.kv_per_rank[r];
        if lanes.lane_capacity > states[r].max_seq
            || !kv.quant_q8
            || kv.k_gpu.len() != cfg.num_hidden_layers
            || kv.v_gpu.len() != cfg.num_hidden_layers
            || kv.n_kv_heads != cfg.num_key_value_heads
            || kv.head_dim != cfg.head_dim
            || weights[r].layers.len() != cfg.num_hidden_layers
        {
            return Err(format!(
                "MiniMax EP lane rank {r} has incompatible workspace or Q8 KV"
            ));
        }
        validate_row_geometry(
            rows,
            workspaces[r].rows,
            lanes.lane_capacity,
            lanes.lane_count,
            kv.physical_cap,
            lanes.positions,
            lanes.row_lanes,
        )
        .map_err(|error| format!("MiniMax EP lane rank {r}: {error}"))?;
    }

    let hidden = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_exp = cfg.num_local_experts;
    let top_k = cfg.num_experts_per_tok;
    let inter = cfg.intermediate_size;
    let max_ctx = lanes.positions.iter().copied().max().unwrap_or(0) + 1;

    // Stage identical row maps on each rank and embed each row directly into
    // the reusable residual buffer.
    for r in 0..ranks {
        let gpu = &mut gpus.devices[r];
        gpu.bind_thread()
            .map_err(|e| format!("MiniMax EP lane bind rank {r}: {e:?}"))?;
        let ws = &mut workspaces[r];
        for i in 0..rows {
            ws.pos_host[i] = lanes.positions[i] as i32;
            ws.lane_host[i] = lanes.row_lanes[i] as i32;
            let x_row =
                ws.x.try_sub_offset(i * hidden, hidden)
                    .map_err(|e| format!("MiniMax EP lane embedding row {i}: {e}"))?;
            gpu.embedding_lookup_q8(&weights[r].embed, &x_row, tokens[i], hidden)
                .map_err(|e| format!("MiniMax EP lane embedding rank {r} row {i}: {e:?}"))?;
        }
        let position_bytes =
            unsafe { std::slice::from_raw_parts(ws.pos_host.as_ptr().cast::<u8>(), rows * 4) };
        let lane_bytes =
            unsafe { std::slice::from_raw_parts(ws.lane_host.as_ptr().cast::<u8>(), rows * 4) };
        gpu.memcpy_htod_auto(&ws.pos_array.buf, position_bytes)
            .map_err(|e| format!("MiniMax EP lane positions rank {r}: {e:?}"))?;
        gpu.memcpy_htod_auto(&ws.row_lane.buf, lane_bytes)
            .map_err(|e| format!("MiniMax EP lane map rank {r}: {e:?}"))?;
    }

    for layer_idx in 0..cfg.num_hidden_layers {
        for r in 0..ranks {
            let gpu = &mut gpus.devices[r];
            gpu.bind_thread()
                .map_err(|e| format!("MiniMax EP lane bind L{layer_idx} rank {r}: {e:?}"))?;
            let ws = &mut workspaces[r];
            let layer = &weights[r].layers[layer_idx];

            gpu.rmsnorm_batched(
                &ws.x,
                &layer.attn_norm,
                &ws.tmp,
                rows,
                hidden,
                cfg.rms_norm_eps,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} attn norm: {e:?}"))?;
            for (weight, output, label, m, k) in [
                (&layer.wq.buf, &ws.fq, "q", q_dim, hidden),
                (&layer.wk.buf, &ws.fk, "k", kv_dim, hidden),
                (&layer.wv.buf, &ws.fv, "v", kv_dim, hidden),
            ] {
                crate::forward::q8_batched_f32(gpu, weight, &ws.tmp, output, m, k, rows)
                    .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} {label}: {e:?}"))?;
            }
            if cfg.use_qk_norm {
                gpu.rmsnorm_batched(&ws.fq, &layer.q_norm, &ws.fq, rows, q_dim, cfg.rms_norm_eps)
                    .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} q norm: {e:?}"))?;
                gpu.rmsnorm_batched(
                    &ws.fk,
                    &layer.k_norm,
                    &ws.fk,
                    rows,
                    kv_dim,
                    cfg.rms_norm_eps,
                )
                .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} k norm: {e:?}"))?;
            }
            gpu.rope_partial_interleaved_f32_batched(
                &ws.fq,
                &ws.fk,
                &ws.pos_array,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                cfg.rope_theta,
                rows,
                0,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} rope: {e:?}"))?;
            let kv = &lanes.kv_per_rank[r];
            gpu.kv_cache_write_q8_0_independent_masked(
                &kv.k_gpu[layer_idx],
                &ws.fk,
                &ws.pos_array,
                cfg.num_key_value_heads,
                cfg.head_dim,
                rows,
                lanes.lane_capacity,
                full_mask,
                Some(&ws.row_lane),
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} KV K: {e:?}"))?;
            gpu.kv_cache_write_q8_0_independent_masked(
                &kv.v_gpu[layer_idx],
                &ws.fv,
                &ws.pos_array,
                cfg.num_key_value_heads,
                cfg.head_dim,
                rows,
                lanes.lane_capacity,
                full_mask,
                Some(&ws.row_lane),
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} KV V: {e:?}"))?;
            gpu.attention_q8_0_kv_independent_masked_windowed(
                &ws.fq,
                &kv.k_gpu[layer_idx],
                &kv.v_gpu[layer_idx],
                &ws.attn_out,
                &ws.pos_array,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                lanes.lane_capacity,
                max_ctx,
                rows,
                full_mask,
                0,
                Some(&ws.row_lane),
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} attention: {e:?}"))?;
            crate::forward::q8_batched_f32(
                gpu,
                &layer.wo.buf,
                &ws.attn_out,
                &ws.o,
                hidden,
                q_dim,
                rows,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} o projection: {e:?}"))?;
            gpu.add_inplace_f32(&ws.x, &ws.o).map_err(|e| {
                format!("MiniMax EP lane L{layer_idx} rank {r} attention residual: {e:?}")
            })?;

            gpu.rmsnorm_batched(
                &ws.x,
                &layer.ffn_norm,
                &ws.ffn_tmp,
                rows,
                hidden,
                cfg.rms_norm_eps,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} ffn norm: {e:?}"))?;
            rotate_x_mq_batched_for(
                gpu,
                &layer.experts[0].gate_up,
                &ws.ffn_tmp,
                &ws.ffn_x_rot,
                hidden,
                rows,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} ffn rotate: {e}"))?;
            crate::forward::q8_batched_f32(
                gpu,
                &layer.router.buf,
                &ws.ffn_tmp,
                &ws.router_logits,
                n_exp,
                hidden,
                rows,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} router: {e:?}"))?;
            gpu.sigmoid_f32(&ws.router_logits)
                .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} sigmoid: {e:?}"))?;
            gpu.deepseek4_moe_topk_bias_aware_batched_f32(
                &ws.router_logits,
                &layer.routing_bias,
                &ws.topk_idx,
                &ws.topk_w,
                n_exp as i32,
                top_k as i32,
                1.0,
                rows as i32,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} top-k: {e:?}"))?;

            // The EP reduction must not include the replicated residual. Every
            // rank writes only its owned routed experts into this zero partial.
            gpu.hip
                .memset(&ws.partial.buf, 0, rows * hidden * 4)
                .map_err(|e| {
                    format!("MiniMax EP lane L{layer_idx} rank {r} clear partial: {e:?}")
                })?;
            crate::forward::moe_gate_up_batched(
                gpu,
                layer,
                &ws.topk_idx,
                &ws.ffn_x_rot,
                &ws.gate,
                &ws.up,
                hidden,
                inter,
                top_k,
                rows,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} gate/up: {e}"))?;
            fused_silu_mul_rotate_mq_batched_for(
                gpu,
                &layer.experts[0].down,
                &ws.gate,
                &ws.up,
                &ws.rot,
                inter,
                rows * top_k,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} SwiGLU: {e}"))?;
            crate::forward::moe_down_batched(
                gpu,
                layer,
                &ws.topk_idx,
                &ws.topk_w,
                &ws.rot,
                &ws.down_exp,
                &ws.partial,
                hidden,
                inter,
                top_k,
                rows,
                false,
            )
            .map_err(|e| format!("MiniMax EP lane L{layer_idx} rank {r} down: {e}"))?;
        }
        {
            let mut partial_refs = [&workspaces[0].partial.buf; MAX_EP_RANKS];
            for (dst, ws) in partial_refs.iter_mut().zip(workspaces.iter()) {
                *dst = &ws.partial.buf;
            }
            gpus.all_reduce_sum_f32_peer_rooted(&partial_refs[..ranks], rows * hidden)
                .map_err(|e| format!("MiniMax EP lane L{layer_idx} routed all-reduce: {e:?}"))?;
        }
        for r in 0..ranks {
            let gpu = &mut gpus.devices[r];
            gpu.bind_thread().map_err(|e| {
                format!("MiniMax EP lane L{layer_idx} residual bind rank {r}: {e:?}")
            })?;
            gpu.add_inplace_f32(&workspaces[r].x, &workspaces[r].partial)
                .map_err(|e| {
                    format!("MiniMax EP lane L{layer_idx} rank {r} routed residual: {e:?}")
                })?;
        }
    }

    let root = &mut gpus.devices[0];
    root.bind_thread()
        .map_err(|e| format!("MiniMax EP lane head bind: {e:?}"))?;
    let ws = &workspaces[0];
    let logits = ws.logits.as_ref().expect("rank zero stages lane logits");
    let top1 = ws.top1.as_ref().expect("rank zero stages lane argmax");
    root.rmsnorm_batched(
        &ws.x,
        &weights[0].final_norm,
        &ws.tmp,
        rows,
        hidden,
        cfg.rms_norm_eps,
    )
    .map_err(|e| format!("MiniMax EP lane final norm: {e:?}"))?;
    let head = &weights[0].lm_head;
    if head.gpu_dtype == DType::Q8_0 {
        crate::forward::q8_batched_f32(root, &head.buf, &ws.tmp, logits, head.m, head.k, rows)
            .map_err(|e| format!("MiniMax EP lane lm_head: {e:?}"))?;
    } else {
        weight_gemm(root, head, &ws.tmp, logits, rows)
            .map_err(|e| format!("MiniMax EP lane lm_head: {e}"))?;
    }
    root.argmax_f32_batched(logits, top1, cfg.vocab_size, rows)
        .map_err(|e| format!("MiniMax EP lane argmax: {e:?}"))?;
    let raw = root
        .download_raw_bytes(&top1.try_sub_offset(0, rows).map_err(|e| e.to_string())?)
        .map_err(|e| format!("MiniMax EP lane argmax readback: {e:?}"))?;
    Ok(raw
        .chunks_exact(4)
        .take(rows)
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows spread over `lane_count` lanes, `per_lane` positions each.
    fn spread(rows: usize, lane_count: usize) -> (Vec<usize>, Vec<usize>) {
        let per_lane = rows / lane_count;
        let mut positions = Vec::with_capacity(rows);
        let mut row_lanes = Vec::with_capacity(rows);
        for lane in 0..lane_count {
            for position in 0..per_lane {
                positions.push(position);
                row_lanes.push(lane);
            }
        }
        (positions, row_lanes)
    }

    #[test]
    fn row_mask_covers_the_64_bit_edges() {
        assert_eq!(row_mask(1).unwrap(), 1);
        assert_eq!(row_mask(2).unwrap(), 3);
        assert_eq!(row_mask(63).unwrap(), (1u64 << 63) - 1);
        assert_eq!(row_mask(64).unwrap(), u64::MAX);
        assert!(row_mask(0).is_err());
        assert!(row_mask(65).is_err());
    }

    #[test]
    fn geometry_validates_the_kv_against_the_slot_count_not_the_workspace() {
        // A 64-row workspace with four decode slots: the KV arena holds
        // exactly four lanes. The workspace budget no longer equates with
        // the physical lane count.
        let (positions, row_lanes) = spread(64, 4);
        assert!(validate_row_geometry(64, 64, 2048, 4, 4 * 2048, &positions, &row_lanes).is_ok());
        // The old geometry (arena sized from the workspace rows) is refused.
        assert!(validate_row_geometry(64, 64, 2048, 4, 64 * 2048, &positions, &row_lanes).is_err());
        // A 32-row workspace over the same four slots is equally valid.
        let (positions, row_lanes) = spread(32, 4);
        assert!(validate_row_geometry(32, 32, 2048, 4, 4 * 2048, &positions, &row_lanes).is_ok());
    }

    #[test]
    fn geometry_bounds_rows_against_the_slots_and_the_workspace() {
        let (positions, row_lanes) = spread(8, 4);
        // Lane 4 is outside four slots even though a 64-row workspace is larger.
        let mut bad_lanes = row_lanes.clone();
        bad_lanes[0] = 4;
        assert!(validate_row_geometry(8, 64, 2048, 4, 4 * 2048, &positions, &bad_lanes).is_err());
        // The last slot at the last position is inside.
        let mut last = positions.clone();
        let mut last_lanes = row_lanes.clone();
        last[0] = 2047;
        last_lanes[0] = 3;
        assert!(validate_row_geometry(8, 64, 2048, 4, 4 * 2048, &last, &last_lanes).is_ok());
        // More rows than the workspace budget holds.
        assert!(validate_row_geometry(8, 4, 2048, 4, 4 * 2048, &positions, &row_lanes).is_err());
        // No rows, too many rows, no slots, too many slots.
        assert!(validate_row_geometry(0, 64, 2048, 4, 4 * 2048, &[], &[]).is_err());
        assert!(validate_row_geometry(65, 64, 2048, 4, 4 * 2048, &positions, &row_lanes).is_err());
        assert!(validate_row_geometry(8, 64, 2048, 0, 4 * 2048, &positions, &row_lanes).is_err());
        assert!(validate_row_geometry(8, 64, 2048, 65, 4 * 2048, &positions, &row_lanes).is_err());
        // A capacity that does not divide the arena, and an empty arena.
        assert!(
            validate_row_geometry(8, 64, 2048, 4, 4 * 2048 + 1, &positions, &row_lanes).is_err()
        );
        assert!(validate_row_geometry(8, 64, 2048, 4, 0, &positions, &row_lanes).is_err());
        // A row map that does not match the row count.
        assert!(
            validate_row_geometry(8, 64, 2048, 4, 4 * 2048, &positions[..7], &row_lanes).is_err()
        );
    }

    #[test]
    fn geometry_keeps_unique_positions_and_causal_bounds() {
        let (positions, row_lanes) = spread(8, 4);
        // The same lane at different positions is fine (repeated lanes).
        assert!(validate_row_geometry(8, 64, 2048, 4, 4 * 2048, &positions, &row_lanes).is_ok());
        // The same (lane, position) twice is refused.
        let mut repeated = positions.clone();
        repeated[1] = repeated[0];
        let mut repeated_lanes = row_lanes.clone();
        repeated_lanes[1] = repeated_lanes[0];
        assert!(
            validate_row_geometry(8, 64, 2048, 4, 4 * 2048, &repeated, &repeated_lanes).is_err()
        );
        // A position at the lane capacity is outside (causal bound).
        let mut out_of_range = positions.clone();
        out_of_range[0] = 2048;
        assert!(
            validate_row_geometry(8, 64, 2048, 4, 4 * 2048, &out_of_range, &row_lanes).is_err()
        );
    }
}
