// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

//! Maple-Preview forward pass (free functions, hot-path static dispatch).
//!
//! Standard pre-norm block — NOT cohere2moe's parallel block:
//! ```text
//!   h += o_proj(attn(rmsnorm(h, input_layernorm)))
//!   h += moe(rmsnorm(h, post_attention_layernorm))
//!   logits = lm_head(rmsnorm(h, model.norm))
//! ```
//!
//! The layers are the typed step program of [`crate::program`]; this module
//! owns the scratch, stages the positions and embeddings, and runs it.
//!
//! The four places this arch can go silently wrong, and what pins each:
//!
//! 1. **QK-norm runs BEFORE RoPE** (`modeling_maple.py:300-303`). Both are
//!    in-place on the q/k buffers, so the step order IS the semantics.
//! 2. **Partial rotary, half-split.** `rotary_dim` = 64 of 128; pairs are
//!    `(i, i+n_rot/2)` WITHIN the rotated block and the frequency denominator
//!    is `n_rot`, not `head_dim` (`RopeKind::PrefixHalfSplit`). Gemma-4's
//!    *proportional* convention (`RopeKind::PartialHalved`: pairs span the
//!    full head, denominator `head_dim`) is NOT interchangeable.
//! 3. **NoPE on the global layers.** RoPE is applied only where
//!    `layer_types[l] == sliding_attention`.
//! 4. **Clamped SwiGLU, asymmetric:** `silu(clamp(gate, max=7)) *
//!    clamp(up, -7, 7)`, the declared MQ2-Lloyd clamp of the sealed MoE with
//!    the limit as a parameter — DeepSeek passes 10.0, Maple passes 7.0.
//!
//! The experts are the unrotated MQ2-Lloyd (qt51) format, so the sealed MoE
//! feeds them the natural-basis activation: an FWHT-rotated one is silent
//! garbage, not an error.

use crate::batch::moe_grouped_m_total_bound;
use crate::config::MapleConfig;
use crate::maple::{MapleState, MapleWeights};
use crate::program::{
    head_steps, lane_attend_step, lm_head_ref, rows_head_steps, Bufs, LayerRefs, MoeRow, MoeRows,
    Route,
};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::pipeline::execute_steps;
use hipfire_runtime::llama::KvCache;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Decode one token; returns the full logits vector.
pub fn decode_step(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &mut MapleState,
    gpu: &mut Gpu,
    token_id: u32,
    position: u32,
) -> Result<Vec<f32>, String> {
    decode_step_device(cfg, weights, state, gpu, token_id, position)?;
    gpu.download_f32(&state.logits)
        .map_err(|e| format!("maple: download logits: {e:?}"))
}

/// [`decode_step`] with the logits left in `state.logits`.
pub fn decode_step_device(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &mut MapleState,
    gpu: &mut Gpu,
    token_id: u32,
    position: u32,
) -> Result<(), String> {
    gpu.hip
        .memcpy_htod(&state.pos_buf, &(position as i32).to_ne_bytes())
        .map_err(|e| format!("maple: htod pos: {e:?}"))?;
    decode_trunk(
        cfg,
        weights,
        state,
        gpu,
        &state.kv,
        &state.pos_buf,
        &state.h,
        token_id,
        position as usize,
    )?;
    let ctx = DispatchCtx::new(gpu);
    let lm_head = lm_head_ref(weights);
    let head = head_steps(
        cfg,
        weights,
        &lm_head,
        &state.h,
        &state.final_norm_buf,
        &state.logits,
    );
    execute_steps(gpu, &ctx, &head).map_err(|e| format!("maple: head: {e:?}"))?;
    // Keep `state.n_tokens` truthful on BOTH paths. `forward_batch` maintains
    // it, `reset` zeroes it, and it is the only record of how far the KV cache
    // is populated (`KvCache` itself carries no cursor). A field that only one
    // of two entry points updates is worse than no field at all: after any
    // decode it would silently under-report.
    state.n_tokens = state.n_tokens.max(position as usize + 1);
    Ok(())
}

/// One decode row for each `(kv, position)` lane in one forward, layer by
/// layer. Leaves the `[rows, vocab]` logits in `logits`. `state.kv` is not
/// touched.
///
/// Two trunks serve the layers:
///
/// - **Batched** ([`forward_lane_rows_batched`], HIPF-1297): every layer runs
///   the input norm, the q/k/v projections, the QK-norms, the o-projection
///   residual and the routed-only decode MoE over ALL rows in one launch per
///   stage, so each weight is read once per lane epoch instead of once per
///   row. Only RoPE and the attention stay per row (each row attends its own
///   lane KV at its own position). Every batched stage is bitwise the one-row
///   decode stage's per row — `maple_lane_parity` proves it end to end.
/// - **Per-row** (the HIPF-1284 trunk): each row runs [`decode_step`]'s
///   kernels on its own data, layer by layer, so the layer's weights serve
///   all rows while they are still in the GPU cache. Taken when the batched
///   admission gate refuses (rows above `MAPLE_LANE_MAX_ROWS`, a non-qt51
///   weight, a non-BF16 router) or `HIPFIRE_MAPLE_LANE_BATCHED=0`.
///
/// Either way one LM head projection reads the head weight (the largest
/// weight of a token) once for all rows.
///
/// Measured on halo (HIPF-1284, conc k=2 stateless): layer by layer 202.7
/// out tok/s, row by row (each row's whole trunk in turn) 166.1. The batched
/// (prefill) MoE for 3+ rows was slower than the per-row decode MoE with
/// distinct tokens and drifted rows.
pub fn forward_lane_rows(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &MapleState,
    gpu: &mut Gpu,
    tokens: &[u32],
    lanes: &[(&KvCache, usize)],
    logits: &GpuTensor,
) -> Result<(), String> {
    let b = tokens.len();
    if !(2..=state.max_b).contains(&b) || lanes.len() != b {
        return Err(format!(
            "maple lane rows: {b} tokens for {} lanes (2..={} rows)",
            lanes.len(),
            state.max_b
        ));
    }
    if let Some(&(kv, at)) = lanes.iter().find(|&&(kv, at)| at >= kv.max_seq) {
        return Err(format!(
            "maple lane rows: position {at} exceeds the lane's max_seq {}",
            kv.max_seq
        ));
    }
    let pos_bytes: Vec<u8> = lanes
        .iter()
        .flat_map(|&(_, at)| (at as i32).to_ne_bytes())
        .collect();
    gpu.hip
        .memcpy_htod(&state.b_positions.buf, &pos_bytes)
        .map_err(|e| format!("maple: htod lane positions: {e:?}"))?;
    let hidden = cfg.hidden_size;
    let h_rows: Vec<GpuTensor> = (0..b)
        .map(|r| view(&state.b_h, r * hidden, &[hidden]))
        .collect();
    let pos_bufs: Vec<hip_bridge::DeviceBuffer> = (0..b)
        .map(|r| state.b_positions.buf.byte_view(r * 4, 4))
        .collect();
    for (h, &token) in h_rows.iter().zip(tokens) {
        embed_lookup(gpu, weights, hidden, token, h)?;
    }
    if lane_batched_admitted(weights, b, gpu.arch_caps.is_gfx1151()) {
        forward_lane_rows_batched(cfg, weights, state, gpu, &pos_bufs, lanes, b)?;
    } else {
        let row_bufs: Vec<Bufs<'_>> = lanes
            .iter()
            .enumerate()
            .map(|(r, &(kv, at))| decode_bufs(state, kv, &pos_bufs[r], &h_rows[r], at))
            .collect();
        for (l, layer) in weights.layers.iter().enumerate() {
            let refs = LayerRefs::new(layer);
            for rb in &row_bufs {
                let ctx = DispatchCtx::new(gpu);
                let attn = refs
                    .attention_steps(cfg, rb, l)
                    .map_err(|e| format!("maple L{l}: lane attention: {e}"))?;
                execute_steps(gpu, &ctx, &attn)
                    .map_err(|e| format!("maple L{l}: lane attention: {e:?}"))?;
            }
            for rb in &row_bufs {
                let ctx = DispatchCtx::new(gpu);
                let moe = refs
                    .moe_steps(cfg, &ctx, rb, l)
                    .map_err(|e| format!("maple L{l}: lane moe: {e}"))?;
                execute_steps(gpu, &ctx, &moe)
                    .map_err(|e| format!("maple L{l}: lane moe: {e:?}"))?;
            }
        }
    }
    let normed_rows: Vec<GpuTensor> = (0..b)
        .map(|r| view(&state.b_normed, r * hidden, &[hidden]))
        .collect();
    let normed = view(&state.b_normed, 0, &[b * hidden]);
    let ctx = DispatchCtx::new(gpu);
    let head = rows_head_steps(cfg, weights, &h_rows, &normed_rows, &normed, logits);
    execute_steps(gpu, &ctx, &head).map_err(|e| format!("maple: lane head: {e:?}"))
}

/// Admission gate of the batched lane trunk: the few-row MQ2G256LloydU GEMV
/// and the routed-only batched decode MoE need uniform qt51 projections and
/// experts with K % 256 == 0, a BF16 router (the BF16 few-row exact GEMV) and
/// at most [`crate::batch::MAPLE_LANE_MAX_ROWS`] rows. `HIPFIRE_MAPLE_LANE_BATCHED=0`
/// forces the per-row trunk (the pre-HIPF-1297 behaviour) for A/B measurement.
///
/// The trunk is additionally gated on `gfx1151`: that is the only arch with a
/// bitwise parity receipt (`maple_lane_parity`, HIPF-1297), and a plain
/// `EpochRecipe::LaneRows` epoch reaches `forward_lane_rows` with 2+ rows on
/// any card, so without the arch gate every gfx11/gfx12 card would silently
/// take the unmeasured trunk. Other archs keep the per-row trunk until they
/// are measured (HIPF-2156 N6).
/// Public so `maple_lane_parity --expect-batched` can prove which trunk ran.
pub fn lane_batched_admitted(weights: &MapleWeights, rows: usize, gfx1151: bool) -> bool {
    if hipfire_config::developer_var("HIPFIRE_MAPLE_LANE_BATCHED").as_deref() == Ok("0") {
        return false;
    }
    if !gfx1151 {
        return false;
    }
    if !(2..=crate::batch::MAPLE_LANE_MAX_ROWS).contains(&rows) {
        return false;
    }
    weights.layers.iter().all(|l| {
        [&l.wq, &l.wk, &l.wv, &l.wo]
            .iter()
            .all(|w| w.gpu_dtype == DType::MQ2G256LloydU && w.k.is_multiple_of(256))
            && l.moe.router.gpu_dtype == DType::BF16
            && l.moe.router.k.is_multiple_of(8)
            && l.moe.experts.first().is_some_and(|e| {
                e.gate_up.gpu_dtype == DType::MQ2G256LloydU
                    && e.down.gpu_dtype == DType::MQ2G256LloydU
                    && e.gate_up.k.is_multiple_of(256)
                    && e.down.k.is_multiple_of(256)
            })
    })
}

/// The batched engine-lane trunk (HIPF-1297). Every stage is bitwise the
/// one-row decode stage's per row:
///
/// - the norms run `rmsnorm_batched`, the QK-norm step's own kernel (one
///   workgroup per row/group, independent);
/// - the q/k/v projections and the o-projection residual run the few-row
///   MQ2G256LloydU GEMV, which repeats the one-row kernel's per-group
///   expression and shuffle reduction verbatim per activation row;
/// - RoPE stays per row on the singleton launcher (the batched rope launcher
///   is a different kernel);
/// - the attention is the decode-shaped `Step::Attend` per row on the row's
///   own lane KV;
/// - the router runs the BF16 few-row exact GEMV (bitwise the one-row
///   `gemv_bf16_xf32` per row);
/// - the route keeps the singleton's own kernels: `softmax_f32` on the
///   `[rows, n_exp]` view (the same kernel binary, one workgroup per row) and
///   the one-row `moe_topk_renorm_k8` per row;
/// - the gate/up runs the singleton kernel's body verbatim under a
///   blockIdx.z row dimension; the clamped SwiGLU, the expanded down and the
///   combine are the singleton's own kernels launched with batch = rows.
#[allow(clippy::too_many_arguments)]
fn forward_lane_rows_batched(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &MapleState,
    gpu: &mut Gpu,
    pos_bufs: &[hip_bridge::DeviceBuffer],
    lanes: &[(&KvCache, usize)],
    b: usize,
) -> Result<(), String> {
    let hidden = cfg.hidden_size;
    let (q_dim, kv_dim, mi) = (cfg.q_dim(), cfg.kv_dim(), cfg.moe_intermediate_size);
    let (n_heads, n_kv, head_dim) = (
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    );
    let (n_exp, k_top) = (cfg.num_experts, cfg.num_experts_per_tok);
    let h_all = view(&state.b_h, 0, &[b * hidden]);
    let normed_all = view(&state.b_normed, 0, &[b * hidden]);
    let q_all = view(&state.b_q, 0, &[b * q_dim]);
    let k_all = view(&state.b_k, 0, &[b * kv_dim]);
    let v_all = view(&state.b_v, 0, &[b * kv_dim]);
    let attn_out_all = view(&state.b_attn_out, 0, &[b * q_dim]);
    let router_logits_all = view(&state.b_router_logits, 0, &[b, n_exp]);
    let topk_idx_all = view(&state.b_topk_indices, 0, &[b * k_top]);
    let topk_w_all = view(&state.b_topk_weights, 0, &[b * k_top]);
    let gate_all = view(&state.lane_gate, 0, &[b * k_top * mi]);
    let up_all = view(&state.lane_up, 0, &[b * k_top * mi]);
    let act_all = view(&state.lane_act, 0, &[b * k_top * mi]);
    let down_exp_all = view(&state.lane_down_expanded, 0, &[b * k_top * hidden]);
    for (l, layer) in weights.layers.iter().enumerate() {
        // Input norm over all rows.
        gpu.rmsnorm_batched(
            &h_all,
            &layer.input_norm,
            &normed_all,
            b,
            hidden,
            cfg.rms_norm_eps,
        )
        .map_err(|e| format!("maple L{l}: lane norm: {e:?}"))?;
        // q/k/v projections: one few-row launch each, the weight read once.
        gpu.gemv_mq2g256_lloyd_rows_exact(
            &layer.wq.buf,
            &normed_all,
            &q_all,
            layer.wq.m,
            layer.wq.k,
            b,
        )
        .map_err(|e| format!("maple L{l}: lane q proj: {e:?}"))?;
        gpu.gemv_mq2g256_lloyd_rows_exact(
            &layer.wk.buf,
            &normed_all,
            &k_all,
            layer.wk.m,
            layer.wk.k,
            b,
        )
        .map_err(|e| format!("maple L{l}: lane k proj: {e:?}"))?;
        gpu.gemv_mq2g256_lloyd_rows_exact(
            &layer.wv.buf,
            &normed_all,
            &v_all,
            layer.wv.m,
            layer.wv.k,
            b,
        )
        .map_err(|e| format!("maple L{l}: lane v proj: {e:?}"))?;
        // QK-norm BEFORE RoPE, batched over heads*rows groups, in place (the
        // QkNorm step's own kernel).
        gpu.rmsnorm_batched(
            &q_all,
            &layer.q_norm,
            &q_all,
            n_heads * b,
            head_dim,
            cfg.rms_norm_eps,
        )
        .map_err(|e| format!("maple L{l}: lane q norm: {e:?}"))?;
        gpu.rmsnorm_batched(
            &k_all,
            &layer.k_norm,
            &k_all,
            n_kv * b,
            head_dim,
            cfg.rms_norm_eps,
        )
        .map_err(|e| format!("maple L{l}: lane k norm: {e:?}"))?;
        // RoPE stays per row on the singleton launcher, on the row views.
        // Full (NoPE) layers skip it, as in attention_steps.
        if cfg.applies_rope(l) {
            for r in 0..b {
                let q_row = view(&state.b_q, r * q_dim, &[q_dim]);
                let k_row = view(&state.b_k, r * kv_dim, &[kv_dim]);
                gpu.rope_partial_interleaved_f32(
                    &q_row,
                    &k_row,
                    &pos_bufs[r],
                    n_heads,
                    n_kv,
                    head_dim,
                    cfg.rotary_dim(),
                    cfg.rope_theta,
                )
                .map_err(|e| format!("maple L{l}: lane rope: {e:?}"))?;
            }
        }
        // Attention per row on the row's own lane KV.
        for (r, &(kv, at)) in lanes.iter().enumerate() {
            let q_row = view(&state.b_q, r * q_dim, &[q_dim]);
            let k_row = view(&state.b_k, r * kv_dim, &[kv_dim]);
            let v_row = view(&state.b_v, r * kv_dim, &[kv_dim]);
            let attn_out_row = view(&state.b_attn_out, r * q_dim, &[q_dim]);
            let step = lane_attend_step(
                cfg,
                l,
                kv,
                &pos_bufs[r],
                &q_row,
                &k_row,
                &v_row,
                &attn_out_row,
                &state.flash_partials,
                at,
            )
            .map_err(|e| format!("maple L{l}: lane attend: {e}"))?;
            let ctx = DispatchCtx::new(gpu);
            execute_steps(gpu, &ctx, &[step])
                .map_err(|e| format!("maple L{l}: lane attend: {e:?}"))?;
        }
        // o-projection: one fused few-row residual launch, h += wo · attn_out.
        gpu.gemv_mq2g256_lloyd_rows_residual_exact(
            &layer.wo.buf,
            &attn_out_all,
            &h_all,
            layer.wo.m,
            layer.wo.k,
            b,
        )
        .map_err(|e| format!("maple L{l}: lane o proj: {e:?}"))?;
        // ── routed-only decode MoE over all rows ──
        gpu.rmsnorm_batched(
            &h_all,
            &layer.post_attn_norm,
            &normed_all,
            b,
            hidden,
            cfg.rms_norm_eps,
        )
        .map_err(|e| format!("maple L{l}: lane moe norm: {e:?}"))?;
        // Router: the BF16 few-row exact GEMV, one launch, weight read once.
        let router = &layer.moe.router;
        let part = (&router.buf, &router_logits_all, router.m);
        let none = (&router.buf, &router_logits_all, 0usize);
        gpu.gemv_bf16_xf32_x4_rows_exact([part, none, none, none], &normed_all, router.k, b)
            .map_err(|e| format!("maple L{l}: lane router: {e:?}"))?;
        // Route: the singleton's own kernels — softmax over the [b, n_exp]
        // view (same kernel binary, one workgroup per row), then the one-row
        // top-k per row.
        gpu.softmax_f32(&router_logits_all)
            .map_err(|e| format!("maple L{l}: lane softmax: {e:?}"))?;
        for r in 0..b {
            let logits_row = view(&state.b_router_logits, r * n_exp, &[n_exp]);
            let idx_row = view(&state.b_topk_indices, r * k_top, &[k_top]);
            let w_row = view(&state.b_topk_weights, r * k_top, &[k_top]);
            gpu.moe_topk_renorm_k8(&logits_row, &idx_row, &w_row, n_exp, cfg.norm_topk_prob)
                .map_err(|e| format!("maple L{l}: lane topk: {e:?}"))?;
        }
        // Gate/up: the singleton kernel's body verbatim under a row dimension.
        gpu.deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed_rows(
            &layer.moe.expert_gate_up_ptrs,
            &topk_idx_all,
            &normed_all,
            &gate_all,
            &up_all,
            2 * mi,
            hidden,
            k_top,
            b,
        )
        .map_err(|e| format!("maple L{l}: lane gate_up: {e:?}"))?;
        // Clamped SwiGLU over all slots; the unrotated (U) experts take NO
        // FWHT rotate, exactly as the singleton's activation stage.
        gpu.deepseek4_silu_mul_clamp_f32_batched(
            &gate_all,
            &up_all,
            &act_all,
            mi,
            b * k_top,
            cfg.swiglu_clamp,
        )
        .map_err(|e| format!("maple L{l}: lane swiglu: {e:?}"))?;
        // Down: the singleton's expanded kernel with batch = rows (its grid
        // already carries the row dimension).
        gpu.deepseek4_gemv_mq2g256_lloyd_moe_down_expanded_k4(
            &layer.moe.expert_down_ptrs,
            &topk_idx_all,
            &act_all,
            &down_exp_all,
            hidden,
            mi,
            k_top,
            b,
        )
        .map_err(|e| format!("maple L{l}: lane down: {e:?}"))?;
        // Combine into the residual, batched over rows.
        gpu.moe_down_combine_k8_batched(&down_exp_all, &topk_w_all, &h_all, hidden, k_top, b)
            .map_err(|e| format!("maple L{l}: lane combine: {e:?}"))?;
    }
    Ok(())
}

/// Every layer of one decode row: `token` at `position` (the device I32 in
/// `pos_buf`) writes and attends `kv`, the residual stream in `h`.
#[allow(clippy::too_many_arguments)]
fn decode_trunk(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &MapleState,
    gpu: &mut Gpu,
    kv: &KvCache,
    pos_buf: &hip_bridge::DeviceBuffer,
    h: &GpuTensor,
    token_id: u32,
    position: usize,
) -> Result<(), String> {
    // Fail closed on a position past the KV allocation. Without this the KV
    // write runs off the end of the cache and the first symptom is
    // `hipMemcpy D2H: an illegal memory access was encountered` from a
    // downstream kernel — a fault that names the wrong culprit and says
    // nothing about the cause.
    if position >= kv.max_seq {
        return Err(format!(
            "maple: position {position} exceeds max_seq {} — allocate the state \
             with a larger max_seq (prompt + generation must fit)",
            kv.max_seq
        ));
    }
    embed_lookup(gpu, weights, cfg.hidden_size, token_id, h)?;
    run_layers(
        cfg,
        weights,
        gpu,
        &decode_bufs(state, kv, pos_buf, h, position),
    )
}

/// The program buffers of one decode row (`state`'s one-row scratch).
fn decode_bufs<'a>(
    state: &'a MapleState,
    kv: &'a KvCache,
    pos_buf: &'a hip_bridge::DeviceBuffer,
    h: &'a GpuTensor,
    position: usize,
) -> Bufs<'a> {
    Bufs {
        h,
        normed: &state.normed,
        fa_q: &state.fa_q,
        fa_k: &state.fa_k,
        fa_v: &state.fa_v,
        attn_out: &state.fa_attn_out,
        proj_out: &state.fa_attn_out,
        pos_buf,
        kv,
        flash_partials: &state.flash_partials,
        route: Route::Decode {
            position,
            moe: MoeRow {
                router_logits: &state.router_logits,
                topk_indices: &state.topk_indices,
                topk_weights: &state.topk_weights,
                gate: &state.gate_batch,
                up: &state.up_batch,
                act: &state.act_batch,
                down_expanded: &state.down_expanded,
                // Attention scratch is dead once the MoE branch runs, and the
                // head norm buffer is written only after the last layer.
                unread: [
                    &state.fa_q,
                    &state.fa_attn_out,
                    &state.fa_k,
                    &state.final_norm_buf,
                ],
            },
        },
    }
}

/// Seed the residual stream with the embedding row for `token_id`.
///
/// The converter carries `model.word_embeddings` as BF16, but there is no BF16
/// embedding-lookup kernel; `MapleWeights::load` therefore widens it to F32 on
/// the host at load time (see the note there), so this is the F32 path. Q8 is
/// accepted for a future requantized export.
fn embed_lookup(
    gpu: &mut Gpu,
    weights: &MapleWeights,
    hidden: usize,
    token_id: u32,
    out: &GpuTensor,
) -> Result<(), String> {
    match weights.embed_dtype {
        DType::F32 => gpu
            .embedding_lookup(&weights.embed, out, token_id, hidden)
            .map_err(|e| format!("maple: embed lookup f32: {e:?}")),
        DType::Q8_0 => gpu
            .embedding_lookup_q8(&weights.embed, out, token_id, hidden)
            .map_err(|e| format!("maple: embed lookup q8: {e:?}")),
        other => Err(format!(
            "maple: embed dtype {other:?} has no lookup path (expected F32 or Q8)"
        )),
    }
}

/// Run every layer's program over `b`; on decode, append each layer's residual
/// to the `HIPFIRE_MAPLE_DUMP_HIDDEN` dump when armed.
fn run_layers(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    gpu: &mut Gpu,
    b: &Bufs<'_>,
) -> Result<(), String> {
    let dump = dump_hidden_path().filter(|_| matches!(b.route, Route::Decode { .. }));
    for (l, layer) in weights.layers.iter().enumerate() {
        let refs = LayerRefs::new(layer);
        let ctx = DispatchCtx::new(gpu);
        let attn = refs
            .attention_steps(cfg, b, l)
            .map_err(|e| format!("maple L{l}: attention: {e}"))?;
        execute_steps(gpu, &ctx, &attn).map_err(|e| format!("maple L{l}: attention: {e:?}"))?;
        let moe = refs
            .moe_steps(cfg, &ctx, b, l)
            .map_err(|e| format!("maple L{l}: moe: {e}"))?;
        execute_steps(gpu, &ctx, &moe).map_err(|e| format!("maple L{l}: moe: {e:?}"))?;

        // Per-layer residual capture for reference parity. Off unless
        // HIPFIRE_MAPLE_DUMP_HIDDEN is set, so the hot path is unchanged.
        //
        // A cosine cliff at layer n localises the bug to layer n's block —
        // the method that localised the Bonsai double-norm bug to layer 0.
        // The two silent-wrong-answer risks to check first are
        // RoPE-on-a-NoPE-layer and QK-norm ordering.
        if let Some(path) = dump.as_deref() {
            dump_layer_hidden(gpu, b.h, l, cfg.hidden_size, path)?;
        }
    }
    Ok(())
}

/// Destination for the per-layer residual dump, or `None` when disabled.
fn dump_hidden_path() -> Option<String> {
    static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| hipfire_config::developer_var("HIPFIRE_MAPLE_DUMP_HIDDEN").ok())
        .clone()
}

/// Append `[u32 layer][u32 hidden][hidden f32 LE]` for the current residual
/// (the first row of `h`).
///
/// Appends rather than truncates so a whole prefill produces one file in
/// (position, layer) order; the reader keys on the layer index.
fn dump_layer_hidden(
    gpu: &mut Gpu,
    h: &GpuTensor,
    layer: usize,
    hidden: usize,
    path: &str,
) -> Result<(), String> {
    use std::io::Write;
    let h = gpu
        .download_f32(h)
        .map_err(|e| format!("maple: dump hidden L{layer}: {e:?}"))?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("maple: open {path}: {e}"))?;
    let mut buf = Vec::with_capacity(8 + hidden * 4);
    buf.extend_from_slice(&(layer as u32).to_le_bytes());
    buf.extend_from_slice(&(hidden as u32).to_le_bytes());
    for v in h.iter().take(hidden) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf)
        .map_err(|e| format!("maple: write {path}: {e}"))
}

// ───────────────────────── Batched prefill ─────────────────────────

/// Batched prefill requires uniform qt51 experts (the dense and grouped GEMMs
/// both decode that layout) — anything else falls back to per-token.
///
/// The ROUTER is deliberately checked differently: it is the one Maple weight
/// that is NOT qt51 (BF16 in the published checkpoint), and the batched path
/// drives it from the F16 mirror the loader builds. `router_f16` is `None`
/// exactly when that mirror could not be built, so requiring it here is the
/// router's dtype gate.
pub fn forward_batch_supported(weights: &MapleWeights) -> bool {
    weights.layers.iter().all(|l| {
        l.wq.gpu_dtype == DType::MQ2G256LloydU
            && l.wk.gpu_dtype == DType::MQ2G256LloydU
            && l.wv.gpu_dtype == DType::MQ2G256LloydU
            && l.wo.gpu_dtype == DType::MQ2G256LloydU
            // `.first()` rather than `experts[0]`: an expert-less layer is a
            // malformed checkpoint, not a panic site. Report it as
            // "unsupported" and let the caller fall back to the per-token path.
            && l.moe
                .experts
                .first()
                .is_some_and(|e| {
                    e.gate_up.gpu_dtype == DType::MQ2G256LloydU
                        && e.down.gpu_dtype == DType::MQ2G256LloydU
                })
            && l.moe.router_f16.is_some()
    })
}

/// Prefill `tokens` at `[start_pos, start_pos+B)`; returns the LAST token's
/// logits. Errors above `state.max_b` (the row count the batched scratch was
/// allocated for) rather than splitting — chunking is the caller's job
/// (`batch::prefill_chunks`).
///
/// Both halves are batched: one GEMM per projection per layer over all B rows
/// for attention, and one scatter + two grouped expert GEMMs per layer for the
/// MoE. Nothing on this path loops over tokens except the embedding row copies.
pub fn forward_batch(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &mut MapleState,
    gpu: &mut Gpu,
    tokens: &[u32],
    start_pos: usize,
) -> Result<Vec<f32>, String> {
    forward_batch_device(cfg, weights, state, gpu, tokens, start_pos, true)?;
    gpu.download_f32(&state.logits)
        .map_err(|e| format!("maple: download logits: {e:?}"))
}

/// [`forward_batch`] with the last row's logits left in `state.logits`, or
/// without the head when `head` is false (a prompt chunk before the last).
pub fn forward_batch_device(
    cfg: &MapleConfig,
    weights: &MapleWeights,
    state: &mut MapleState,
    gpu: &mut Gpu,
    tokens: &[u32],
    start_pos: usize,
    head: bool,
) -> Result<(), String> {
    let b = tokens.len();
    if b == 0 {
        return Err("maple forward_batch: empty token slice".into());
    }
    // Bound against what the scratch was ACTUALLY allocated from, not against
    // the compile-time cap. `MapleState::new_with_max_seq` currently sizes
    // every `b_*` buffer from `MAPLE_PREFILL_MAX_B`, so today the two are
    // equal — but the recorded follow-up is to size them from
    // `MAPLE_PREFILL_CHUNK` (256) instead. Checking the constant would still
    // admit B=512 the moment that lands, and the dense GEMM would then write
    // `dense_m_total(512) x q_dim` into a 256-row `b_q`. Checking `state.max_b`
    // tracks the allocation by construction.
    if b > state.max_b {
        return Err(format!(
            "maple forward_batch: B={b} exceeds this state's batched-prefill \
             scratch capacity ({} rows) — split the prompt with \
             `batch::prefill_chunks`",
            state.max_b
        ));
    }
    if start_pos + b > state.max_seq {
        return Err(format!(
            "maple forward_batch: positions {start_pos}..{} exceed max_seq {}",
            start_pos + b,
            state.max_seq
        ));
    }
    if !forward_batch_supported(weights) {
        // Name BOTH gates. `forward_batch_supported` fails for two distinct
        // reasons — a non-qt51 attention/expert weight, or a missing router F16
        // mirror — and a checkpoint with a quantized router would otherwise be
        // told its experts were the problem.
        return Err(
            "maple forward_batch: unsupported tier (needs uniform qt51 attention and \
                    expert weights, plus the router's F16 mirror)"
                .into(),
        );
    }

    let hidden = cfg.hidden_size;
    let (n_exp, k_top) = (cfg.num_experts, cfg.num_experts_per_tok);

    // Positions [B] as i32-in-f32, for batched RoPE + the masked windowed attend.
    let pos_bytes: Vec<u8> = (0..b)
        .flat_map(|i| ((start_pos + i) as i32).to_ne_bytes())
        .collect();
    gpu.hip
        .memcpy_htod(&state.b_positions.buf, &pos_bytes)
        .map_err(|e| format!("maple: htod positions: {e:?}"))?;

    // ALSO stage the single-i32 `pos_buf` scalar, mirroring `decode_step`.
    // `AttnParams` carries both `positions` (batch_size > 1) and `pos_buf`
    // (batch_size == 1), and every KV-write/attend dispatch in
    // `hipfire-dispatch/src/families/attention.rs` picks between them purely
    // on `plan.batch_size` — which is `b`, the PER-CALL token count, not the
    // logical prefill size. Any chunk with b == 1 (an unbatched `--b 1` run,
    // or a ragged trailing remainder like `prefill_chunks(256, 17)`'s final
    // 1-token chunk) takes the `pos_buf` branch. Leaving it unwritten here
    // meant that branch silently read whatever a PRIOR call — or GPU-zeroed
    // scratch — left behind, corrupting the KV write and attend position for
    // that chunk. Do not delete this thinking it's dead because b_positions
    // "covers" the batched case; it doesn't cover b == 1.
    gpu.hip
        .memcpy_htod(&state.pos_buf, &((start_pos + b - 1) as i32).to_ne_bytes())
        .map_err(|e| format!("maple: htod pos_buf: {e:?}"))?;

    // Re-stamp the dense slot index for THIS B: identity over the live rows and
    // -1 across the BLOCK_M tail, so the grouped kernel skips the pad tile rows
    // instead of computing them from whatever is left in the scratch. The table
    // is allocated for MAPLE_PREFILL_MAX_B and rewritten per chunk (≤ 2 KB, once
    // per chunk — not per layer). `dense_tile_ids` is all-zero for every B, so
    // the load-time upload of that one still stands.
    let slots = crate::batch::dense_slot_index_host(b);
    let slot_bytes: Vec<u8> = slots.iter().flat_map(|x| x.to_ne_bytes()).collect();
    gpu.hip
        .memcpy_htod(&state.b_slot_index.buf, &slot_bytes)
        .map_err(|e| format!("maple: htod slot index: {e:?}"))?;

    // Seed the residual rows with embeddings (one row copy per token; the
    // lookup kernels are per-token and this is a memcpy-scale cost).
    for (i, &tok) in tokens.iter().enumerate() {
        let row = view(&state.b_h, i * hidden, &[hidden]);
        embed_lookup(gpu, weights, hidden, tok, &row)?;
    }

    // Steps read exactly the live rows (the scratch is sized for `max_b`, and
    // the residual add and the softmax take their row count from the shape),
    // except the grouped projection outputs: the GEMM also writes the rows of
    // the 16-row padding tail.
    let rows = |t: &GpuTensor, width: usize| view(t, 0, &[b * width]);
    let padded =
        |t: &GpuTensor, width: usize| view(t, 0, &[crate::batch::dense_m_total(b) * width]);
    let (q_dim, kv_dim, mi) = (cfg.q_dim(), cfg.kv_dim(), cfg.moe_intermediate_size);
    let h = rows(&state.b_h, hidden);
    let normed = rows(&state.b_normed, hidden);
    let (fa_q, fa_k, fa_v) = (
        padded(&state.b_q, q_dim),
        padded(&state.b_k, kv_dim),
        padded(&state.b_v, kv_dim),
    );
    let attn_out = rows(&state.b_attn_out, q_dim);
    let positions = rows(&state.b_positions, 1);
    let router_logits = rows(&state.b_router_logits, n_exp);
    let router_scores = view(&state.b_router_probs, 0, &[b, n_exp]);
    let (topk_indices, topk_weights) = (
        rows(&state.b_topk_indices, k_top),
        rows(&state.b_topk_weights, k_top),
    );
    let act = rows(&state.b_act, k_top * mi);
    let bufs = Bufs {
        h: &h,
        normed: &normed,
        fa_q: &fa_q,
        fa_k: &fa_k,
        fa_v: &fa_v,
        attn_out: &attn_out,
        proj_out: &state.b_proj_out,
        pos_buf: &state.pos_buf,
        kv: &state.kv,
        flash_partials: &state.flash_partials,
        route: Route::Prefill {
            rows: b,
            positions: &positions,
            last_pos: start_pos + b - 1,
            full_causal: force_full_causal(),
            dense_slot_index: &state.b_slot_index,
            dense_tile_ids: &state.b_tile_ids,
            hidden_f16: &state.b_normed_f16,
            attn_f16: &state.b_attn_out_f16,
            moe: MoeRows {
                router_logits: &router_logits,
                router_scores: &router_scores,
                topk_indices: &topk_indices,
                topk_weights: &topk_weights,
                x_f16: &state.b_normed_f16,
                act: &act,
                act_f16: &state.b_act_f16,
                expert_token_counts: &state.b_expert_counts,
                expert_offsets: &state.b_expert_offsets,
                sorted_slot_index: &state.b_sorted_slot,
                expert_tile_ids: &state.b_expert_tiles,
                inverse_perm: &state.b_inverse_perm,
                y_gate_up_grouped: &state.b_y_gate_up,
                y_down_grouped: &state.b_y_down,
                m_total: moe_grouped_m_total_bound(b * k_top, n_exp),
            },
        },
    };
    run_layers(cfg, weights, gpu, &bufs)?;

    // Head: last row only — the caller wants the next-token distribution, and
    // running lm_head over all B rows would cost B × vocab.
    if head {
        let last = view(&state.b_h, (b - 1) * hidden, &[hidden]);
        let ctx = DispatchCtx::new(gpu);
        let lm_head = lm_head_ref(weights);
        let head = head_steps(
            cfg,
            weights,
            &lm_head,
            &last,
            &state.final_norm_buf,
            &state.logits,
        );
        execute_steps(gpu, &ctx, &head).map_err(|e| format!("maple: head: {e:?}"))?;
    }
    state.n_tokens = state.n_tokens.max(start_pos + b);
    Ok(())
}

/// Non-owning view of `shape` (product) 4-byte elements at element `offset`
/// inside `t`, keeping its dtype (F32, or the i32-in-F32 index tables).
///
/// The returned tensor MUST NOT be freed — it aliases `t`'s allocation, and
/// `DeviceBuffer::from_raw` has no Drop-time free, so the alias and the owner
/// coexist until the OWNER is freed once.
pub(crate) fn view(t: &GpuTensor, offset: usize, shape: &[usize]) -> GpuTensor {
    let len: usize = shape.iter().product();
    assert!(
        offset + len <= t.numel() && t.dtype == DType::F32,
        "maple view out of range or not F32: {offset}+{len} > {}",
        t.numel()
    );
    unsafe {
        let base = t.buf.as_ptr() as *mut u8;
        GpuTensor {
            buf: hip_bridge::DeviceBuffer::from_raw(base.add(offset * 4) as *mut _, len * 4),
            shape: shape.to_vec(),
            dtype: DType::F32,
        }
    }
}

/// Test-only override: force full causal on the SLIDING layers too, so the
/// sliding window can be PROVEN live by differential rather than assumed.
///
/// Parity against the per-token path alone cannot show it — if both paths
/// dropped the window they would still agree with each other. Forcing it off on
/// only the batched side makes a live window observable as a divergence, and a
/// dead one as silence. At 1200 tokens this drives cosine from 0.996 to -0.725.
///
/// Cached in a `OnceLock` for the same reason `dump_hidden_path` is:
/// `developer_var` scans the config field table and allocates, and this sits on
/// a per-chunk path that is directly measured.
fn force_full_causal() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        hipfire_config::developer_var("HIPFIRE_MAPLE_FORCE_FULL_CAUSAL").as_deref() == Ok("1")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MapleConfig {
        let json = r#"{"config":{
            "vocab_size": 151936, "hidden_size": 2048, "num_hidden_layers": 8,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
            "moe_intermediate_size": 512, "num_experts": 256, "num_experts_per_tok": 8,
            "partial_rotary_factor": 0.5, "sliding_window": 512, "rope_theta": 10000,
            "layer_types": [
              "sliding_attention","sliding_attention","sliding_attention","full_attention",
              "sliding_attention","sliding_attention","sliding_attention","full_attention"]
        }}"#;
        MapleConfig::from_metadata_json(json).unwrap()
    }

    /// The reference clamp, transcribed from `modeling_maple.py:110`:
    /// `silu(clamp(gate, max=7)) * clamp(up, min=-7, max=7)`.
    fn reference_swiglu(gate: f32, up: f32, limit: f32) -> f32 {
        let g = gate.min(limit); // capped from ABOVE only
        let u = up.clamp(-limit, limit); // clamped BOTH ways
        (g / (1.0 + (-g).exp())) * u
    }

    #[test]
    fn the_clamp_is_asymmetric_gate_above_only_up_both_ways() {
        let l = 7.0f32;
        // A large positive gate is capped...
        assert_eq!(
            reference_swiglu(100.0, 1.0, l),
            reference_swiglu(7.0, 1.0, l)
        );
        // ...but a large NEGATIVE gate is not. If the gate were clamped from
        // below too, these would be equal.
        assert_ne!(
            reference_swiglu(-100.0, 1.0, l),
            reference_swiglu(-7.0, 1.0, l)
        );
        // `up` is clamped on both sides.
        assert_eq!(
            reference_swiglu(1.0, 100.0, l),
            reference_swiglu(1.0, 7.0, l)
        );
        assert_eq!(
            reference_swiglu(1.0, -100.0, l),
            reference_swiglu(1.0, -7.0, l)
        );
    }

    #[test]
    fn the_clamp_limit_is_seven_not_deepseeks_ten() {
        // The kernel is shared with DeepSeek V4, which passes 10.0. Maple's 7.0
        // comes from the config type, and the two differ on real inputs — so a
        // copied 10.0 would be a silent quality change, not a crash.
        let c = cfg();
        assert_eq!(c.swiglu_clamp, 7.0);
        assert_ne!(
            reference_swiglu(9.0, 1.0, 7.0),
            reference_swiglu(9.0, 1.0, 10.0)
        );
    }

    #[test]
    fn rope_is_applied_on_sliding_layers_only() {
        let c = cfg();
        let roped: Vec<usize> = (0..c.num_hidden_layers)
            .filter(|&l| c.applies_rope(l))
            .collect();
        assert_eq!(roped, vec![0, 1, 2, 4, 5, 6], "layers 3 and 7 are NoPE");
    }

    #[test]
    fn rotary_covers_half_the_head_and_pairs_within_that_block() {
        // n_rot = 64 of head_dim 128. The half-split kernel pairs
        // (i, i + n_rot/2) = (i, i+32) — INSIDE the rotated block. Gemma-4's
        // rope_partial_halved pairs (i, i + head_dim/2) = (i, i+64), which
        // would reach into the pass-through half.
        let c = cfg();
        assert_eq!(c.rotary_dim(), 64);
        assert_eq!(c.rotary_dim() / 2, 32);
        assert_ne!(c.rotary_dim() / 2, c.head_dim / 2);
    }

    #[test]
    fn sliding_window_is_512_and_full_layers_are_unwindowed() {
        let c = cfg();
        assert_eq!(c.attention_span(0, 10_000).len(), 512);
        assert_eq!(c.attention_span(3, 10_000).start, 0);
    }
}
