// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU forward chain for NemoChonk Nano: decode on the existing kernels.

use crate::config::{FfnKind, MixerKind, NemochonkConfig};
use crate::state::{
    context_limit, DsaKvState, GdpRingState, NemochonkState, INDEX_ROWS, PROMPT_CHUNK_ROWS,
};
use crate::weights::{
    DenseFfnWeights, DsaWeights, FfnWeights, GdpWeights, MixerWeights, MoeFfnWeights,
    NemochonkWeights,
};
use hipfire_runtime::llama::WeightTensor;
use rdna_compute::gemm::{Bf16SmallRowsProfile, BF16_SMALL_ROWS_K_MULTIPLE};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Refuse positions at or beyond the model's context limit when the model has
/// sparse-attention (`*`) blocks.
pub fn check_position(cfg: &NemochonkConfig, has_index: bool, pos: usize) -> Result<(), String> {
    if cfg.n_dsa() > 0 && pos >= context_limit(cfg, has_index) {
        let limit = context_limit(cfg, has_index);
        let message = if has_index {
            format!(
                "nemochonk: position {pos} >= max_position_embeddings {limit} (the sparse attention index supports positions below max_position_embeddings)"
            )
        } else {
            format!(
                "nemochonk: position {pos} >= dsa.topk {limit} (dense attention is valid only below dsa.topk)"
            )
        };
        return Err(message);
    }
    Ok(())
}

/// Largest prompt chunk starting at `pos`: at most `PROMPT_CHUNK_ROWS` rows,
/// never crossing `dsa.topk` so each chunk is entirely dense or entirely sparse.
pub fn prompt_chunk_limit(
    cfg: &NemochonkConfig,
    has_index: bool,
    pos: usize,
) -> Result<usize, String> {
    if cfg.n_dsa() == 0 {
        return Ok(PROMPT_CHUNK_ROWS);
    }
    let limit = context_limit(cfg, has_index);
    if pos >= limit {
        let message = if has_index {
            format!(
                "nemochonk: position {pos} >= max_position_embeddings {limit}; no prompt chunk fits"
            )
        } else {
            format!("nemochonk: position {pos} >= dsa.topk {limit}; no prompt chunk fits")
        };
        return Err(message);
    }
    let topk = cfg.dsa.topk;
    if pos < topk {
        Ok(PROMPT_CHUNK_ROWS.min(topk - pos))
    } else {
        Ok(PROMPT_CHUNK_ROWS.min(limit - pos))
    }
}

/// Pure guards for one prompt chunk before any launch.
fn check_chunk(
    cfg: &NemochonkConfig,
    has_index: bool,
    position: usize,
    max_ctx: usize,
    tokens: &[u32],
    base: usize,
) -> Result<(), String> {
    let rows = tokens.len();
    if rows == 0 {
        return Err(format!(
            "nemochonk: prompt chunk is empty; need 1 to {PROMPT_CHUNK_ROWS} tokens"
        ));
    }
    if rows > PROMPT_CHUNK_ROWS {
        return Err(format!(
            "nemochonk: prompt chunk has {rows} tokens; at most {PROMPT_CHUNK_ROWS} tokens are supported"
        ));
    }
    if base != position {
        return Err(format!(
            "nemochonk: position {base} != state position {position}"
        ));
    }
    for &token in tokens {
        if token as usize >= cfg.vocab_size {
            return Err(format!(
                "nemochonk: token {token} >= vocab_size {}",
                cfg.vocab_size
            ));
        }
    }
    check_position(cfg, has_index, base)?;
    let limit = prompt_chunk_limit(cfg, has_index, base)?;
    if rows > limit {
        let caps = if has_index {
            format!(
                "dsa.topk {}, max_position_embeddings {}",
                cfg.dsa.topk,
                context_limit(cfg, true)
            )
        } else {
            format!("dsa.topk {}", cfg.dsa.topk)
        };
        return Err(format!(
            "nemochonk: prompt chunk of {rows} tokens at position {base} exceeds prompt_chunk_limit {limit} ({caps})",
        ));
    }
    let end = base
        .checked_add(rows)
        .ok_or_else(|| "nemochonk: prompt chunk end overflows".to_string())?;
    if end > max_ctx {
        return Err(format!(
            "nemochonk: prompt chunk end {end} (base {base} + {rows} rows) exceeds max_ctx {max_ctx}"
        ));
    }
    Ok(())
}

fn refuse(key: &str, found: usize, supported: &str) -> String {
    format!("nemochonk: {key} = {found} is unsupported (found: {found}; supported: {supported})")
}

/// Refuse geometries the fixed-shape kernels in this crate do not implement.
fn validate_forward_shapes(cfg: &NemochonkConfig) -> Result<(), String> {
    if cfg.dim == 0 || !cfg.dim.is_multiple_of(32) {
        return Err(refuse("dim", cfg.dim, "a nonzero multiple of 32"));
    }
    if cfg.n_gdp() > 0 {
        let g = &cfg.gdp;
        if g.n_qk_heads != 24 {
            return Err(refuse("gdp.n_qk_heads", g.n_qk_heads, "24"));
        }
        if g.n_v_heads != 24 {
            return Err(refuse("gdp.n_v_heads", g.n_v_heads, "24"));
        }
        if g.num_householder != 3 {
            return Err(refuse("gdp.num_householder", g.num_householder, "3"));
        }
        if g.qk_head_dim != 128 {
            return Err(refuse("gdp.qk_head_dim", g.qk_head_dim, "128"));
        }
        if g.v_head_dim != 64 {
            return Err(refuse("gdp.v_head_dim", g.v_head_dim, "64"));
        }
        if g.conv_kernel_size != 4 {
            return Err(refuse("gdp.conv_kernel_size", g.conv_kernel_size, "4"));
        }
    }
    if cfg.n_dense() > 0 && (cfg.hidden_dim == 0 || !cfg.hidden_dim.is_multiple_of(32)) {
        return Err(refuse(
            "hidden_dim",
            cfg.hidden_dim,
            "a nonzero multiple of 32",
        ));
    }
    if cfg.n_dsa() > 0 {
        let d = &cfg.dsa;
        if d.n_heads != 4 {
            return Err(refuse("dsa.n_heads", d.n_heads, "4"));
        }
        if d.head_dim == 0 || d.head_dim > 256 || !d.head_dim.is_multiple_of(4) {
            return Err(refuse(
                "dsa.head_dim",
                d.head_dim,
                "a nonzero multiple of 4 up to 256",
            ));
        }
        let width = cfg.n_heads.saturating_mul(cfg.head_dim);
        if cfg.head_dim == 0 || !width.is_multiple_of(32) {
            return Err(format!(
                "nemochonk: head_dim = {} (with n_heads = {}) is unsupported; n_heads * head_dim must be a nonzero multiple of 32",
                cfg.head_dim, cfg.n_heads
            ));
        }
    }
    if cfg.n_moe() > 0 {
        let m = &cfg.moe;
        if m.num_experts_per_tok != 10 {
            return Err(refuse(
                "moe.num_experts_per_tok",
                m.num_experts_per_tok,
                "10",
            ));
        }
        if !(10..=512).contains(&m.num_experts) {
            return Err(refuse("moe.num_experts", m.num_experts, "10..=512"));
        }
        if m.expert_latent_dim == 0 || !m.expert_latent_dim.is_multiple_of(32) {
            return Err(refuse(
                "moe.expert_latent_dim",
                m.expert_latent_dim,
                "a nonzero multiple of 32",
            ));
        }
        if m.expert_hidden_dim == 0 || !m.expert_hidden_dim.is_multiple_of(32) {
            return Err(refuse(
                "moe.expert_hidden_dim",
                m.expert_hidden_dim,
                "a nonzero multiple of 32",
            ));
        }
    }
    Ok(())
}

/// Rows of one exact Q8_0 call. The loop uses at most this many rows and, on
/// gfx1151, kernels that give every row the bits of `gemv_q8_0`; longer exact
/// calls fall back to a much slower scalar kernel.
const Q8_ROWS_PER_CALL: usize = 8;

/// Longer calls round activations and dequantised weights to F16; the
/// `q8_batched_legacy` flag brings the exact loop back.
// selector-receipt: receipts/selectors/nemochonk_q8_matrix_min_rows.json
const Q8_MATRIX_MIN_ROWS: usize = 9;

fn q8_matrix_route(rows: usize, k: usize, has_wmma: bool, legacy: bool) -> bool {
    rows >= Q8_MATRIX_MIN_ROWS && k != 0 && k.is_multiple_of(32) && has_wmma && !legacy
}

fn q8_projection(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    if rows == 0 || rows > PROMPT_CHUNK_ROWS {
        return Err(format!(
            "Q8_0 projection supports 1 to {PROMPT_CHUNK_ROWS} rows, got {rows}"
        ));
    }
    if w.gpu_dtype != DType::Q8_0 {
        return Err(format!(
            "Q8_0 projection expects a Q8_0 weight, got {:?}",
            w.gpu_dtype
        ));
    }
    if x.dtype != DType::F32 || y.dtype != DType::F32 {
        return Err("Q8_0 projection expects F32 activations".to_string());
    }
    if x.numel() != rows * w.k {
        return Err(format!(
            "Q8_0 projection input length {} != rows * k ({})",
            x.numel(),
            rows * w.k
        ));
    }
    if y.numel() != rows * w.m {
        return Err(format!(
            "Q8_0 projection output length {} != rows * m ({})",
            y.numel(),
            rows * w.m
        ));
    }
    if q8_matrix_route(
        rows,
        w.k,
        gpu.arch_caps.has_wmma(),
        gpu.flags.q8_batched_legacy,
    ) {
        gpu.gemm_q8_0_batched_chunked(&w.buf, x, y, w.m, w.k, rows)
            .map_err(|e| format!("{e:?}"))?;
        return Ok(());
    }
    for first in (0..rows).step_by(Q8_ROWS_PER_CALL) {
        let n = (rows - first).min(Q8_ROWS_PER_CALL);
        let x_part = x.sub_offset(first * w.k, n * w.k);
        let y_part = y.sub_offset(first * w.m, n * w.m);
        if n == 1 {
            gpu.gemv_q8_0(&w.buf, &x_part, &y_part, w.m, w.k)
        } else {
            gpu.gemm_q8_0_batched_f32_chunked(&w.buf, &x_part, &y_part, w.m, w.k, n)
        }
        .map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

/// The small-rows BF16 kernel profile for `rows` activation rows, or `None`
/// when the batched kernel should run instead. The kernels require `k` to be a
/// multiple of `BF16_SMALL_ROWS_K_MULTIPLE`; the smallest tiled profile covers
/// the remaining multi-row shapes, while a single row stays on `gemv_bf16_xf32`.
fn bf16_small_rows_profile(rows: usize, k: usize) -> Option<Bf16SmallRowsProfile> {
    if k == 0 || !k.is_multiple_of(BF16_SMALL_ROWS_K_MULTIPLE) {
        return None;
    }
    [Bf16SmallRowsProfile::Rows8, Bf16SmallRowsProfile::Rows4]
        .into_iter()
        .find(|profile| rows >= profile.rows())
}

fn bf16_projection(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    if rows == 0 || rows > PROMPT_CHUNK_ROWS {
        return Err(format!(
            "BF16 projection supports 1 to {PROMPT_CHUNK_ROWS} rows, got {rows}"
        ));
    }
    if w.gpu_dtype != DType::BF16 {
        return Err(format!(
            "BF16 projection expects a BF16 weight, got {:?}",
            w.gpu_dtype
        ));
    }
    if x.dtype != DType::F32 || y.dtype != DType::F32 {
        return Err("BF16 projection expects F32 activations".to_string());
    }
    if x.numel() != rows * w.k {
        return Err(format!(
            "BF16 projection input length {} != rows * k ({})",
            x.numel(),
            rows * w.k
        ));
    }
    if y.numel() != rows * w.m {
        return Err(format!(
            "BF16 projection output length {} != rows * m ({})",
            y.numel(),
            rows * w.m
        ));
    }
    if rows == 1 {
        gpu.gemv_bf16_xf32(&w.buf, x, y, w.m, w.k)
            .map_err(|e| format!("{e:?}"))
    } else if let Some(profile) = bf16_small_rows_profile(rows, w.k) {
        gpu.gemm_bf16_small_rows(&w.buf, x, y, w.m, w.k, rows, profile)
            .map_err(|e| format!("{e:?}"))
    } else {
        gpu.gemm_bf16_xf32_batched(&w.buf, x, y, w.m, w.k, rows)
            .map_err(|e| format!("{e:?}"))
    }
}

/// Reinterpret a slice of F32 scratch slots as Raw I32 words. The index
/// kernels accept ids only as `DType::Raw`; offsets and lengths count words
/// (one F32 slot each), so cut the F32 sub-view first and then change tags.
fn raw_i32_view(
    ids: &GpuTensor,
    offset_words: usize,
    len_words: usize,
) -> Result<GpuTensor, String> {
    let mut view = ids
        .try_sub_offset(offset_words, len_words)
        .map_err(|e| format!("nemochonk: raw index id view: {e}"))?;
    view.shape = vec![len_words];
    view.dtype = DType::Raw;
    Ok(view)
}

fn embedding(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &NemochonkState,
    gpu: &mut Gpu,
    rows: usize,
) -> Result<(), String> {
    let dim = cfg.dim;
    let row_len = rows * dim;
    let stream0 = state.scratch.streams.sub_offset(0, row_len);
    let stream1 = state.scratch.streams.sub_offset(row_len, row_len);
    let stream2 = state.scratch.streams.sub_offset(2 * row_len, row_len);
    gpu.embedding_lookup_bf16_batched(
        &weights.tok_embeddings,
        &stream0,
        &state.scratch.token_ids,
        rows,
        dim,
    )
    .map_err(|e| format!("lookup: {e:?}"))?;
    gpu.copy_f32_buffer(&stream1, &stream0, row_len)
        .map_err(|e| format!("copy stream 1: {e:?}"))?;
    gpu.copy_f32_buffer(&stream2, &stream0, row_len)
        .map_err(|e| format!("copy stream 2: {e:?}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gdp_mixer(
    cfg: &NemochonkConfig,
    g: &GdpWeights,
    state: &NemochonkState,
    gdp_state: &GpuTensor,
    rings: &GdpRingState,
    gpu: &mut Gpu,
    x: &GpuTensor,
    u: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    let qk = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
    let kk = cfg.gdp.num_householder * qk;
    let vv = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
    let vk = cfg.gdp.num_householder * vv;
    let nv = cfg.gdp.n_v_heads;
    let nb = nv * cfg.gdp.num_householder;
    let qk_head_dim = cfg.gdp.qk_head_dim;
    let rank = cfg.gdp.num_householder;

    let q = state.scratch.q.sub_offset(0, rows * qk);
    let k = state.scratch.k.sub_offset(0, rows * kk);
    let v = state.scratch.v.sub_offset(0, rows * vk);
    let gate = state.scratch.gate.sub_offset(0, rows * vv);
    let decay = state.scratch.decay_raw.sub_offset(0, rows * nv);
    let beta = state.scratch.beta_raw.sub_offset(0, rows * nb);

    q8_projection(gpu, &g.wq, x, &q, rows).map_err(|e| format!("gdp wq: {e}"))?;
    q8_projection(gpu, &g.wk, x, &k, rows).map_err(|e| format!("gdp wk: {e}"))?;
    q8_projection(gpu, &g.wv, x, &v, rows).map_err(|e| format!("gdp wv: {e}"))?;
    q8_projection(gpu, &g.wo_gate, x, &gate, rows).map_err(|e| format!("gdp wo_gate: {e}"))?;
    bf16_projection(gpu, &g.w_decay, x, &decay, rows).map_err(|e| format!("gdp w_decay: {e}"))?;
    bf16_projection(gpu, &g.w_beta, x, &beta, rows).map_err(|e| format!("gdp w_beta: {e}"))?;

    gpu.nemochonk_conv_seq(&q, &g.q_conv, &rings.q, &q, qk, rows)
        .map_err(|e| format!("gdp q conv: {e:?}"))?;
    gpu.nemochonk_conv_seq(&k, &g.k_conv, &rings.k, &k, kk, rows)
        .map_err(|e| format!("gdp k conv: {e:?}"))?;
    gpu.nemochonk_conv_seq(&v, &g.v_conv, &rings.v, &v, vk, rows)
        .map_err(|e| format!("gdp v conv: {e:?}"))?;

    gpu.l2_norm_f32(&q, rows * cfg.gdp.n_qk_heads, qk_head_dim, cfg.gdp_l2_eps)
        .map_err(|e| format!("gdp q l2 norm: {e:?}"))?;
    gpu.scale_f32(&q, 1.0 / (qk_head_dim as f32).sqrt())
        .map_err(|e| format!("gdp q scale: {e:?}"))?;
    gpu.l2_norm_f32(
        &k,
        rows * cfg.gdp.n_qk_heads * rank,
        qk_head_dim,
        cfg.gdp_l2_eps,
    )
    .map_err(|e| format!("gdp k l2 norm: {e:?}"))?;

    if rows == 1 {
        gpu.alpha_gate_f32(&decay, &g.dt_bias, &g.a_log, nv)
            .map_err(|e| format!("gdp alpha gate: {e:?}"))?;
        gpu.sigmoid_f32(&beta)
            .map_err(|e| format!("gdp beta sigmoid: {e:?}"))?;
    } else {
        gpu.nemochonk_gdp_decay_beta(&decay, &g.dt_bias, &g.a_log, &beta, &decay, &beta, rows)
            .map_err(|e| format!("gdp decay beta: {e:?}"))?;
    }

    let ov = state.scratch.ov.sub_offset(0, rows * vv);
    gpu.nemochonk_gdp_scan(gdp_state, &q, &k, &v, &decay, &beta, &ov, rows)
        .map_err(|e| format!("gdp scan: {e:?}"))?;

    let silu_gate = state.scratch.silu_gate.sub_offset(0, rows * vv);
    gpu.silu_f32(&gate, &silu_gate)
        .map_err(|e| format!("gdp gate silu: {e:?}"))?;
    gpu.mul_f32(&ov, &silu_gate, &ov)
        .map_err(|e| format!("gdp gate mul: {e:?}"))?;
    let normed = state.scratch.normed.sub_offset(0, rows * vv);
    gpu.nemochonk_gdp_norm(&ov, &g.o_norm, &normed, rows, cfg.norm_eps)
        .map_err(|e| format!("gdp output norm: {e:?}"))?;
    q8_projection(gpu, &g.wo, &normed, u, rows).map_err(|e| format!("gdp wo: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dsa_mixer(
    cfg: &NemochonkConfig,
    d: &DsaWeights,
    state: &NemochonkState,
    kv: &DsaKvState,
    gpu: &mut Gpu,
    x: &GpuTensor,
    u: &GpuTensor,
    rows: usize,
    pos: usize,
) -> Result<(), String> {
    let hq = cfg.n_heads * cfg.head_dim;
    let hkv = cfg.n_kv_heads * cfg.head_dim;

    let q = state.scratch.q.sub_offset(0, rows * hq);
    let k = state.scratch.k.sub_offset(0, rows * hkv);
    let v = state.scratch.v.sub_offset(0, rows * hkv);

    q8_projection(gpu, &d.wq, x, &q, rows).map_err(|e| format!("dsa wq: {e}"))?;
    q8_projection(gpu, &d.wk, x, &k, rows).map_err(|e| format!("dsa wk: {e}"))?;
    q8_projection(gpu, &d.wv, x, &v, rows).map_err(|e| format!("dsa wv: {e}"))?;

    if rows == 1 {
        gpu.kv_cache_write(&kv.k, &k, &state.scratch.pos.buf, hkv)
            .map_err(|e| format!("dsa k cache: {e:?}"))?;
        gpu.kv_cache_write(&kv.v, &v, &state.scratch.pos.buf, hkv)
            .map_err(|e| format!("dsa v cache: {e:?}"))?;
    } else {
        let positions = state.scratch.pos.sub_offset(0, rows);
        gpu.kv_cache_write_f32_batched(&kv.k, &k, &positions, hkv, rows)
            .map_err(|e| format!("dsa k cache: {e:?}"))?;
        gpu.kv_cache_write_f32_batched(&kv.v, &v, &positions, hkv, rows)
            .map_err(|e| format!("dsa v cache: {e:?}"))?;
    }

    // Every row writes its indexer key row, including dense chunks, so the
    // sparse path sees keys for the whole prompt prefix.
    if let (Some(keys), Some(indexer)) = (kv.index_keys.as_ref(), d.indexer.as_ref()) {
        let index_scratch = state
            .index_scratch
            .as_ref()
            .ok_or_else(|| "nemochonk: sparse index scratch missing".to_string())?;
        let id = cfg.dsa.head_dim;
        let ik_raw = index_scratch.ik.sub_offset(0, rows * id);
        bf16_projection(gpu, &indexer.wk, x, &ik_raw, rows)
            .map_err(|e| format!("dsa index wk: {e}"))?;
        let keys_out = keys.sub_offset(pos * id, rows * id);
        gpu.nemochonk_layer_norm(
            &ik_raw,
            &indexer.k_norm_weight,
            &indexer.k_norm_bias,
            &keys_out,
            rows,
            id,
            cfg.dsa.norm_eps,
        )
        .map_err(|e| format!("dsa index k norm: {e:?}"))?;
    }

    let attn = state.scratch.attn.sub_offset(0, rows * hq);
    if pos < cfg.dsa.topk {
        if pos + rows > cfg.dsa.topk {
            return Err(format!(
                "nemochonk: prompt chunk at position {pos} with {rows} rows crosses dsa.topk {}",
                cfg.dsa.topk
            ));
        }
        if rows == 1 {
            gpu.attention_f32(
                &q,
                &kv.k,
                &kv.v,
                &attn,
                &state.scratch.pos.buf,
                pos + 1,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                state.max_ctx,
            )
            .map_err(|e| format!("dsa attention: {e:?}"))?;
        } else {
            gpu.attention_decode_batched_history(
                &q,
                &kv.k,
                &kv.v,
                &attn,
                rows,
                pos,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
            )
            .map_err(|e| format!("dsa attention: {e:?}"))?;
        }
    } else {
        let indexer = d
            .indexer
            .as_ref()
            .ok_or_else(|| "nemochonk: sparse attention requires indexer weights".to_string())?;
        let keys = kv
            .index_keys
            .as_ref()
            .ok_or_else(|| "nemochonk: sparse attention requires index keys".to_string())?;
        let index_scratch = state
            .index_scratch
            .as_ref()
            .ok_or_else(|| "nemochonk: sparse attention requires index scratch".to_string())?;

        let dim = cfg.dim;
        let ih = cfg.dsa.n_heads;
        let id = cfg.dsa.head_dim;
        let topk = cfg.dsa.topk;
        let x_norm = index_scratch.x_norm.sub_offset(0, rows * dim);
        gpu.nemochonk_layer_norm(
            x,
            &indexer.q_norm_weight,
            &indexer.q_norm_bias,
            &x_norm,
            rows,
            dim,
            cfg.dsa.norm_eps,
        )
        .map_err(|e| format!("dsa index q norm: {e:?}"))?;
        let iq = index_scratch.iq.sub_offset(0, rows * ih * id);
        bf16_projection(gpu, &indexer.wq_b, &x_norm, &iq, rows)
            .map_err(|e| format!("dsa index wq_b: {e}"))?;
        let iw = index_scratch.iw.sub_offset(0, rows * ih);
        bf16_projection(gpu, &indexer.weights_proj, x, &iw, rows)
            .map_err(|e| format!("dsa index weights_proj: {e}"))?;
        let iw_scale = 1.0f32 / ((ih * id) as f32).sqrt();
        let stride = state.max_ctx;
        for first in (0..rows).step_by(INDEX_ROWS) {
            let n = (rows - first).min(INDEX_ROWS);
            let base = pos + first;
            let iq_group = iq.sub_offset(first * ih * id, n * ih * id);
            let iw_group = iw.sub_offset(first * ih, n * ih);
            let score_group = index_scratch.score.sub_offset(0, n * stride);
            gpu.nemochonk_index_score(
                &iq_group,
                &iw_group,
                keys,
                &score_group,
                n,
                base,
                ih,
                id,
                iw_scale,
                stride,
            )
            .map_err(|e| format!("dsa index score: {e:?}"))?;
            let ids_group = raw_i32_view(&index_scratch.ids, 0, n * topk)?;
            gpu.nemochonk_index_select(&score_group, &ids_group, n, base, stride, topk)
                .map_err(|e| format!("dsa index select: {e:?}"))?;

            for t in 0..n {
                let ids = raw_i32_view(&index_scratch.ids, t * topk, topk)?;
                gpu.nemochonk_gather_rows(
                    &kv.k,
                    &ids,
                    &index_scratch.k_sel,
                    topk,
                    hkv,
                    state.max_ctx,
                )
                .map_err(|e| format!("dsa index gather k: {e:?}"))?;
                gpu.nemochonk_gather_rows(
                    &kv.v,
                    &ids,
                    &index_scratch.v_sel,
                    topk,
                    hkv,
                    state.max_ctx,
                )
                .map_err(|e| format!("dsa index gather v: {e:?}"))?;
                let row = first + t;
                let q_row = q.sub_offset(row * hq, hq);
                let attn_row = attn.sub_offset(row * hq, hq);
                gpu.attention_f32(
                    &q_row,
                    &index_scratch.k_sel,
                    &index_scratch.v_sel,
                    &attn_row,
                    &index_scratch.pos.buf,
                    topk,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    topk,
                )
                .map_err(|e| format!("dsa sparse attention: {e:?}"))?;
            }
        }
    }
    q8_projection(gpu, &d.wo, &attn, u, rows).map_err(|e| format!("dsa wo: {e}"))?;
    Ok(())
}

fn dense_ffn(
    cfg: &NemochonkConfig,
    d: &DenseFfnWeights,
    state: &NemochonkState,
    gpu: &mut Gpu,
    x_ffn: &GpuTensor,
    u: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    let ffn_mid = state.scratch.ffn_mid.sub_offset(0, rows * d.w1.m);
    q8_projection(gpu, &d.w1, x_ffn, &ffn_mid, rows).map_err(|e| format!("dense w1: {e}"))?;
    gpu.relu_clamp_sq(&ffn_mid, cfg.squared_relu_tanh_clamp_scale)
        .map_err(|e| format!("dense activation: {e:?}"))?;
    q8_projection(gpu, &d.w2, &ffn_mid, u, rows).map_err(|e| format!("dense w2: {e}"))?;
    Ok(())
}

/// The expert grouping kernel is built for some targets only; elsewhere every
/// route runs through the one-route kernels.
fn moe_grouping_available(gpu: &Gpu) -> bool {
    rdna_compute::moe::ep_tile_pm_arch(&gpu.arch) || gpu.qwen4_moe_sym_kernel().is_some()
}

#[allow(clippy::too_many_arguments)]
fn moe_ffn(
    cfg: &NemochonkConfig,
    m: &MoeFfnWeights,
    state: &NemochonkState,
    gpu: &mut Gpu,
    z: &GpuTensor,
    x_ffn: &GpuTensor,
    u: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    let dim = cfg.dim;
    let lat = cfg.moe.expert_latent_dim;
    let eh = cfg.moe.expert_hidden_dim;
    let ne = cfg.moe.num_experts;
    let clamp = cfg.squared_relu_tanh_clamp_scale;

    let moe_logits = state.scratch.moe_logits.sub_offset(0, rows * ne);
    let ids = state.scratch.ids.sub_offset(0, rows * 10);
    let wts = state.scratch.wts.sub_offset(0, rows * 10);
    let lat_tensor = state.scratch.lat.sub_offset(0, rows * lat);
    let act = state.scratch.act.sub_offset(0, rows * 10 * eh);
    let dn = state.scratch.dn.sub_offset(0, rows * 10 * lat);
    let comb_normed = state.scratch.comb_normed.sub_offset(0, rows * lat);
    let routed = state.scratch.routed.sub_offset(0, rows * dim);
    let ffn_mid = state.scratch.ffn_mid.sub_offset(0, rows * m.shared_w1.m);
    let shared_out = state.scratch.shared_out.sub_offset(0, rows * dim);

    bf16_projection(gpu, &m.router_gate, z, &moe_logits, rows)
        .map_err(|e| format!("moe router gate: {e}"))?;
    gpu.nemochonk_router_top10(&moe_logits, &m.router_bias, &ids, &wts, rows)
        .map_err(|e| format!("moe router: {e:?}"))?;
    q8_projection(gpu, &m.routed_down, z, &lat_tensor, rows)
        .map_err(|e| format!("moe routed down: {e}"))?;
    if rows == 1 || !moe_grouping_available(gpu) {
        gpu.nemochonk_moe_up(&lat_tensor, &m.experts.w1_ptrs, &ids, &act, clamp, rows)
            .map_err(|e| format!("moe up: {e:?}"))?;
        gpu.nemochonk_moe_down(&act, &m.experts.w2_ptrs, &ids, &dn, rows)
            .map_err(|e| format!("moe down: {e:?}"))?;
    } else {
        let routes = rows
            .checked_mul(10)
            .ok_or_else(|| "nemochonk: MoE route count overflows".to_string())?;
        let grouped_rows = rdna_compute::scratch::qwen4_grouped_rows_bound(routes, ne)
            .ok_or_else(|| "nemochonk: MoE grouped row bound overflows".to_string())?;
        let counts = state.scratch.moe_counts.sub_offset(0, ne);
        let offsets = state.scratch.moe_offsets.sub_offset(0, ne + 1);
        let sorted = state.scratch.moe_sorted.sub_offset(0, grouped_rows);
        let tiles = state.scratch.moe_tiles.sub_offset(0, grouped_rows / 16);
        let inverse = state.scratch.moe_inverse.sub_offset(0, routes);
        gpu.moe_scatter_stable_top10(
            &ids,
            &counts,
            &offsets,
            &sorted,
            &tiles,
            &inverse,
            routes,
            ne,
            grouped_rows,
        )
        .map_err(|e| format!("moe grouping: {e:?}"))?;
        gpu.nemochonk_moe_up_grouped(
            &lat_tensor,
            &m.experts.w1_ptrs,
            &sorted,
            &tiles,
            &act,
            clamp,
            rows,
            grouped_rows,
        )
        .map_err(|e| format!("moe grouped up: {e:?}"))?;
        gpu.nemochonk_moe_zero_unrouted(&inverse, &act, routes, eh)
            .map_err(|e| format!("moe zero unrouted act: {e:?}"))?;
        gpu.nemochonk_moe_down_grouped(
            &act,
            &m.experts.w2_ptrs,
            &sorted,
            &tiles,
            &dn,
            rows,
            grouped_rows,
        )
        .map_err(|e| format!("moe grouped down: {e:?}"))?;
        gpu.nemochonk_moe_zero_unrouted(&inverse, &dn, routes, lat)
            .map_err(|e| format!("moe zero unrouted dn: {e:?}"))?;
    }
    gpu.nemochonk_comb_norm(
        &dn,
        &wts,
        &m.routed_norm,
        &comb_normed,
        cfg.moe.routed_scale,
        cfg.moe_latent_norm_eps,
        rows,
    )
    .map_err(|e| format!("moe comb norm: {e:?}"))?;
    q8_projection(gpu, &m.routed_up, &comb_normed, &routed, rows)
        .map_err(|e| format!("moe routed up: {e}"))?;

    q8_projection(gpu, &m.shared_w1, x_ffn, &ffn_mid, rows)
        .map_err(|e| format!("moe shared w1: {e}"))?;
    gpu.relu_clamp_sq(&ffn_mid, clamp)
        .map_err(|e| format!("moe shared activation: {e:?}"))?;
    q8_projection(gpu, &m.shared_w2, &ffn_mid, &shared_out, rows)
        .map_err(|e| format!("moe shared w2: {e}"))?;
    gpu.add_f32(&routed, &shared_out, u)
        .map_err(|e| format!("moe add: {e:?}"))?;
    Ok(())
}

fn head(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &NemochonkState,
    gpu: &mut Gpu,
    rows: usize,
    all_rows: bool,
) -> Result<Option<Vec<f32>>, String> {
    let dim = cfg.dim;
    let vocab = cfg.vocab_size;
    if rows == 1 {
        let streams = state.scratch.streams.sub_offset(0, 3 * dim);
        let x = state.scratch.x.sub_offset(0, dim);
        gpu.nemochonk_wide_read(
            &streams,
            &weights.readout_logit,
            &weights.final_norm,
            &x,
            1,
            cfg.norm_eps,
        )
        .map_err(|e| format!("readout: {e:?}"))?;
        q8_projection(gpu, &weights.output, &x, &state.logits, 1)
            .map_err(|e| format!("output: {e}"))?;
        if all_rows {
            let logits = gpu
                .download_f32(&state.logits)
                .map_err(|e| format!("nemochonk: download logits: {e:?}"))?;
            return Ok(Some(logits));
        }
        return Ok(None);
    }
    if all_rows {
        let streams = state.scratch.streams.sub_offset(0, 3 * rows * dim);
        let x = state.scratch.x.sub_offset(0, rows * dim);
        gpu.nemochonk_wide_read(
            &streams,
            &weights.readout_logit,
            &weights.final_norm,
            &x,
            rows,
            cfg.norm_eps,
        )
        .map_err(|e| format!("readout: {e:?}"))?;
        let mut collected = Vec::with_capacity(rows * vocab);
        for row in 0..rows {
            let x_row = x.sub_offset(row * dim, dim);
            q8_projection(gpu, &weights.output, &x_row, &state.logits, 1)
                .map_err(|e| format!("output: {e}"))?;
            let logits = gpu
                .download_f32(&state.logits)
                .map_err(|e| format!("nemochonk: download logits: {e:?}"))?;
            collected.extend_from_slice(&logits);
        }
        return Ok(Some(collected));
    }
    let last = rows - 1;
    let compact = state.scratch.z.sub_offset(0, 3 * dim);
    for stream in 0..3 {
        let src = state
            .scratch
            .streams
            .sub_offset(stream * rows * dim + last * dim, dim);
        let dst = compact.sub_offset(stream * dim, dim);
        gpu.copy_f32_buffer(&dst, &src, dim)
            .map_err(|e| format!("head stream copy: {e:?}"))?;
    }
    let x = state.scratch.x.sub_offset(0, dim);
    gpu.nemochonk_wide_read(
        &compact,
        &weights.readout_logit,
        &weights.final_norm,
        &x,
        1,
        cfg.norm_eps,
    )
    .map_err(|e| format!("readout: {e:?}"))?;
    q8_projection(gpu, &weights.output, &x, &state.logits, 1)
        .map_err(|e| format!("output: {e}"))?;
    Ok(None)
}

fn check_blocks(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &NemochonkState,
) -> Result<(), String> {
    // A state without index buffers is capped at dsa.topk, where attention is
    // dense, so it also serves an indexed model (`Architecture::new_state`).
    if state.has_index && !weights.has_index() {
        return Err(
            "nemochonk: state has a sparse index but the weights have no index tensors".to_string(),
        );
    }
    if state.has_index && state.max_ctx > cfg.dsa.topk && state.index_scratch.is_none() {
        return Err(
            "nemochonk: indexed state beyond dsa.topk is missing index scratch".to_string(),
        );
    }
    let n = cfg.blocks.len();
    if weights.blocks.len() != n {
        return Err(format!(
            "nemochonk: config has {n} blocks but weights have {}",
            weights.blocks.len()
        ));
    }
    if state.kv.len() != n || state.gdp_state.len() != n || state.gdp_rings.len() != n {
        return Err(format!(
            "nemochonk: config has {n} blocks but state has {} KV, {} GDP state and {} GDP ring slots",
            state.kv.len(),
            state.gdp_state.len(),
            state.gdp_rings.len()
        ));
    }
    for (bi, (block, wblock)) in cfg.blocks.iter().zip(&weights.blocks).enumerate() {
        match block.mixer {
            MixerKind::Gdp => {
                if !matches!(wblock.mixer, MixerWeights::Gdp(_)) {
                    return Err(format!("nemochonk: block {bi} expected GDP mixer weights"));
                }
                if state.gdp_state[bi].is_none() {
                    return Err(format!("nemochonk: block {bi} missing GDP state"));
                }
                if state.gdp_rings[bi].is_none() {
                    return Err(format!("nemochonk: block {bi} missing GDP rings"));
                }
            }
            MixerKind::Dsa => {
                if !matches!(wblock.mixer, MixerWeights::Dsa(_)) {
                    return Err(format!("nemochonk: block {bi} expected DSA mixer weights"));
                }
                let Some(kv) = state.kv[bi].as_ref() else {
                    return Err(format!("nemochonk: block {bi} missing DSA KV state"));
                };
                if state.has_index && state.max_ctx > cfg.dsa.topk && kv.index_keys.is_none() {
                    return Err(format!(
                        "nemochonk: block {bi} missing DSA index keys beyond dsa.topk"
                    ));
                }
            }
        }
        match block.ffn {
            Some(FfnKind::Dense) => {
                if !matches!(wblock.ffn, Some(FfnWeights::Dense(_))) {
                    return Err(format!("nemochonk: block {bi} missing dense FFN weights"));
                }
                if wblock.ffn_norm.is_none() {
                    return Err(format!("nemochonk: block {bi} missing ffn_norm"));
                }
                if wblock.ffn_connection.is_none() {
                    return Err(format!("nemochonk: block {bi} missing ffn_connection"));
                }
            }
            Some(FfnKind::Moe) => {
                if !matches!(wblock.ffn, Some(FfnWeights::Moe(_))) {
                    return Err(format!("nemochonk: block {bi} missing MoE FFN weights"));
                }
                if wblock.shortcut_read_logit.is_none() {
                    return Err(format!("nemochonk: block {bi} missing shortcut_read_logit"));
                }
                if wblock.shortcut_pre_norm.is_none() {
                    return Err(format!("nemochonk: block {bi} missing shortcut_pre_norm"));
                }
                if wblock.ffn_norm.is_none() {
                    return Err(format!("nemochonk: block {bi} missing ffn_norm"));
                }
                if wblock.ffn_connection.is_none() {
                    return Err(format!("nemochonk: block {bi} missing ffn_connection"));
                }
            }
            None => {
                if wblock.ffn.is_some() {
                    return Err(format!(
                        "nemochonk: block {bi} has FFN weights but no FFN kind"
                    ));
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_chain(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &NemochonkState,
    gpu: &mut Gpu,
    tokens: &[u32],
    base: usize,
    run_head: bool,
    all_rows: bool,
) -> Result<Option<Vec<f32>>, String> {
    let rows = tokens.len();
    let dim = cfg.dim;
    let streams = state.scratch.streams.sub_offset(0, 3 * rows * dim);

    if rows == 1 {
        gpu.write_u32_stream_ordered(&state.scratch.token_ids.buf, tokens[0])
            .map_err(|e| format!("nemochonk: token id write: {e:?}"))?;
        gpu.write_u32_stream_ordered(&state.scratch.pos.buf, base as u32)
            .map_err(|e| format!("nemochonk: position write: {e:?}"))?;
    } else {
        let mut ids = Vec::with_capacity(rows * 4);
        for &token in tokens {
            ids.extend_from_slice(&token.to_ne_bytes());
        }
        gpu.upload_stream_ordered(&state.scratch.token_ids.buf, &ids)
            .map_err(|e| format!("nemochonk: token id upload: {e:?}"))?;
        let mut positions = Vec::with_capacity(rows * 4);
        for pos in base..base + rows {
            positions.extend_from_slice(&(pos as i32).to_ne_bytes());
        }
        gpu.upload_stream_ordered(&state.scratch.pos.buf, &positions)
            .map_err(|e| format!("nemochonk: position upload: {e:?}"))?;
    }
    embedding(cfg, weights, state, gpu, rows).map_err(|e| format!("nemochonk: embedding: {e}"))?;

    for (bi, (block, wblock)) in cfg.blocks.iter().zip(&weights.blocks).enumerate() {
        let x = state.scratch.x.sub_offset(0, rows * dim);
        gpu.nemochonk_wide_read(
            &streams,
            &wblock.mixer_connection.read,
            &wblock.mixer_norm,
            &x,
            rows,
            cfg.norm_eps,
        )
        .map_err(|e| format!("nemochonk: block {bi} mixer read: {e:?}"))?;

        let z = if block.ffn == Some(FfnKind::Moe) {
            let shortcut_read = wblock
                .shortcut_read_logit
                .as_ref()
                .ok_or_else(|| format!("nemochonk: block {bi} missing shortcut_read_logit"))?;
            let shortcut_norm = wblock
                .shortcut_pre_norm
                .as_ref()
                .ok_or_else(|| format!("nemochonk: block {bi} missing shortcut_pre_norm"))?;
            let z = state.scratch.z.sub_offset(0, rows * dim);
            gpu.nemochonk_wide_read(
                &streams,
                shortcut_read,
                shortcut_norm,
                &z,
                rows,
                cfg.norm_eps,
            )
            .map_err(|e| format!("nemochonk: block {bi} shortcut read: {e:?}"))?;
            Some(z)
        } else {
            None
        };

        let u = state.scratch.u.sub_offset(0, rows * dim);
        match (&block.mixer, &wblock.mixer) {
            (MixerKind::Gdp, MixerWeights::Gdp(g)) => {
                let Some(gdp_state) = state.gdp_state[bi].as_ref() else {
                    return Err(format!("nemochonk: block {bi} missing GDP state"));
                };
                let Some(rings) = state.gdp_rings[bi].as_ref() else {
                    return Err(format!("nemochonk: block {bi} missing GDP rings"));
                };
                gdp_mixer(cfg, g, state, gdp_state, rings, gpu, &x, &u, rows)
                    .map_err(|e| format!("nemochonk: block {bi} {e}"))?;
            }
            (MixerKind::Dsa, MixerWeights::Dsa(d)) => {
                let Some(kv) = state.kv[bi].as_ref() else {
                    return Err(format!("nemochonk: block {bi} missing DSA KV state"));
                };
                dsa_mixer(cfg, d, state, kv, gpu, &x, &u, rows, base)
                    .map_err(|e| format!("nemochonk: block {bi} {e}"))?;
            }
            _ => {
                return Err(format!("nemochonk: block {bi} mixer kind mismatch"));
            }
        }

        gpu.nemochonk_wide_write(
            &streams,
            &u,
            &wblock.mixer_connection.write,
            &wblock.mixer_connection.retention,
            cfg.wide_residual_max_forget,
            rows,
        )
        .map_err(|e| format!("nemochonk: block {bi} mixer write: {e:?}"))?;

        if let Some(kind) = block.ffn {
            let ffn_norm = wblock
                .ffn_norm
                .as_ref()
                .ok_or_else(|| format!("nemochonk: block {bi} missing ffn_norm"))?;
            let ffn_connection = wblock
                .ffn_connection
                .as_ref()
                .ok_or_else(|| format!("nemochonk: block {bi} missing ffn_connection"))?;
            let x_ffn = state.scratch.x_ffn.sub_offset(0, rows * dim);
            gpu.nemochonk_wide_read(
                &streams,
                &ffn_connection.read,
                ffn_norm,
                &x_ffn,
                rows,
                cfg.norm_eps,
            )
            .map_err(|e| format!("nemochonk: block {bi} ffn read: {e:?}"))?;

            match (kind, &wblock.ffn) {
                (FfnKind::Dense, Some(FfnWeights::Dense(d))) => {
                    dense_ffn(cfg, d, state, gpu, &x_ffn, &u, rows)
                        .map_err(|e| format!("nemochonk: block {bi} {e}"))?;
                }
                (FfnKind::Moe, Some(FfnWeights::Moe(m))) => {
                    let Some(z) = z.as_ref() else {
                        return Err(format!("nemochonk: block {bi} missing shortcut read"));
                    };
                    moe_ffn(cfg, m, state, gpu, z, &x_ffn, &u, rows)
                        .map_err(|e| format!("nemochonk: block {bi} {e}"))?;
                }
                _ => {
                    return Err(format!("nemochonk: block {bi} ffn kind mismatch"));
                }
            }

            gpu.nemochonk_wide_write(
                &streams,
                &u,
                &ffn_connection.write,
                &ffn_connection.retention,
                cfg.wide_residual_max_forget,
                rows,
            )
            .map_err(|e| format!("nemochonk: block {bi} ffn write: {e:?}"))?;
        }
    }

    if run_head {
        let collected = head(cfg, weights, state, gpu, rows, all_rows)
            .map_err(|e| format!("nemochonk: head: {e}"))?;
        Ok(collected)
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_tokens(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &mut NemochonkState,
    gpu: &mut Gpu,
    tokens: &[u32],
    base: usize,
    run_head: bool,
    all_rows: bool,
) -> Result<Option<Vec<f32>>, String> {
    validate_forward_shapes(cfg)?;
    check_chunk(
        cfg,
        state.has_index,
        state.position,
        state.max_ctx,
        tokens,
        base,
    )?;
    if state.poisoned {
        return Err("nemochonk: state poisoned until reset".to_string());
    }
    check_blocks(cfg, weights, state)?;

    let rows = tokens.len();
    state.poisoned = true;
    let outcome = run_chain(cfg, weights, state, gpu, tokens, base, run_head, all_rows);
    match outcome {
        Ok(collected) => {
            state.poisoned = false;
            state.position += rows;
            Ok(collected)
        }
        Err(err) => Err(err),
    }
}

/// Run one token at `pos`; the logits stay on the device in `state.logits`.
/// Without `run_head` the readout and the output head are skipped.
pub fn decode_device(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &mut NemochonkState,
    gpu: &mut Gpu,
    token: u32,
    pos: usize,
    run_head: bool,
) -> Result<(), String> {
    forward_tokens(cfg, weights, state, gpu, &[token], pos, run_head, false).map(|_| ())
}

/// Run one token at `pos` and download its logits.
pub fn decode_step(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &mut NemochonkState,
    gpu: &mut Gpu,
    token: u32,
    pos: usize,
) -> Result<Vec<f32>, String> {
    decode_device(cfg, weights, state, gpu, token, pos, true)?;
    gpu.download_f32(&state.logits)
        .map_err(|e| format!("nemochonk: download logits: {e:?}"))
}

/// Run a prompt chunk of up to `prompt_chunk_limit` tokens starting at `base`;
/// the last row's logits stay on the device in `state.logits`.
pub fn prefill_device(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &mut NemochonkState,
    gpu: &mut Gpu,
    tokens: &[u32],
    base: usize,
    run_head: bool,
) -> Result<(), String> {
    forward_tokens(cfg, weights, state, gpu, tokens, base, run_head, false).map(|_| ())
}

/// Run a prompt chunk and return the logits of the last row, or of all rows
/// one after the other when `want_all_rows` is set. The rows are close to, but
/// not bit for bit, those of the one-token path.
pub fn prefill_chunk(
    cfg: &NemochonkConfig,
    weights: &NemochonkWeights,
    state: &mut NemochonkState,
    gpu: &mut Gpu,
    tokens: &[u32],
    base: usize,
    want_all_rows: bool,
) -> Result<Vec<f32>, String> {
    match forward_tokens(cfg, weights, state, gpu, tokens, base, true, want_all_rows)? {
        Some(logits) => Ok(logits),
        None => gpu
            .download_f32(&state.logits)
            .map_err(|e| format!("nemochonk: download logits: {e:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::load_nemochonk_bundle;
    use crate::config::NANO_PARAMS_JSON;
    use crate::oracle::{forward_step, OracleState};
    use crate::small_model::SmallModelFile;
    use hipfire_runtime::hfq::HfqFile;
    use hipfire_runtime::kv_backend::KvBackend;
    use hipfire_runtime::loader_api::{LoadCtx, ModelSource, SpecLoadCfg};
    use serde_json::{json, Value};

    // Relative to the largest reference logit. The matrix route rounds each Q8
    // projection to F16 (measured up to 4.0e-4 per projection). On the small
    // model the worst row is 2.2e-2: there the rounding changes one top-10
    // router choice. This is about twice that.
    const PREFILL_MATRIX_TOLERANCE: f32 = 4.4e-2;

    fn nano_config() -> NemochonkConfig {
        NemochonkConfig::from_json(NANO_PARAMS_JSON).expect("Nano params parse")
    }

    fn edited_nano(edit: impl FnOnce(&mut Value)) -> NemochonkConfig {
        let mut value: Value = serde_json::from_str(NANO_PARAMS_JSON).expect("Nano JSON value");
        edit(&mut value);
        NemochonkConfig::from_json(&value.to_string()).expect("edited config parse")
    }

    fn load_small(
        gpu: &mut Gpu,
        tag: &str,
        max_ctx: usize,
    ) -> (SmallModelFile, NemochonkWeights, NemochonkState) {
        let fixture = SmallModelFile::new(tag);
        let mut hfq = HfqFile::open(&fixture.path).expect("open small HFQ for GPU");
        let weights =
            NemochonkWeights::load(&mut hfq, &fixture.config, gpu).expect("load small GPU weights");
        let state = NemochonkState::new(gpu, &fixture.config, max_ctx, weights.has_index())
            .expect("allocate small GPU state");
        (fixture, weights, state)
    }

    fn random_tokens(count: usize, vocab: usize, seed: u64) -> Vec<u32> {
        let mut x = seed | 1;
        (0..count)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % vocab as u64) as u32
            })
            .collect()
    }

    fn q8_test_weight(gpu: &Gpu, m: usize, k: usize) -> (Vec<u8>, WeightTensor) {
        // Q8_0 blocks: one F16 scale and 32 int8 codes.
        let mut raw = vec![0u8; m * k / 32 * 34];
        for (i, block) in raw.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&0x1c00u16.to_le_bytes());
            for (j, code) in block[2..].iter_mut().enumerate() {
                *code = (i * 31 + j * 7) as u8;
            }
        }
        let w = WeightTensor {
            buf: gpu.upload_raw(&raw, &[raw.len()]).expect("upload weight"),
            gpu_dtype: DType::Q8_0,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        };
        (raw, w)
    }

    fn bf16_test_weight(gpu: &Gpu, m: usize, k: usize) -> WeightTensor {
        let mut raw = vec![0u8; m * k * 2];
        for (i, pair) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let value = (((i * 73 + 17) % 2001) as f32 / 1000.0 - 1.0) * 0.5;
            let bits = value.to_bits();
            let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            pair.copy_from_slice(&((rounded >> 16) as u16).to_le_bytes());
        }
        WeightTensor {
            buf: gpu
                .upload_raw(&raw, &[raw.len()])
                .expect("upload BF16 weight"),
            gpu_dtype: DType::BF16,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }

    fn q8_test_activations(rows: usize, k: usize, pass: usize) -> Vec<f32> {
        (0..rows * k)
            .map(|i| {
                let n = (i * 1237 + pass * 7919 + 17) % 2001;
                n as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn q8_test_dequantized(raw: &[u8], m: usize, k: usize) -> Vec<f64> {
        let blocks_per_row = k / 32;
        let mut weights = vec![0.0; m * k];
        for (i, block) in raw.as_chunks::<34>().0.iter().enumerate() {
            let scale =
                hipfire_runtime::llama::f16_to_f32(u16::from_le_bytes([block[0], block[1]])) as f64;
            let row = i / blocks_per_row;
            let first = (i % blocks_per_row) * 32;
            for j in 0..32 {
                weights[row * k + first + j] = scale * f64::from(block[2 + j] as i8);
            }
        }
        weights
    }

    #[test]
    fn q8_matrix_route_cpu() {
        for rows in [1usize, 8, 9, PROMPT_CHUNK_ROWS] {
            for k in [0usize, 31, 32, 768] {
                let expected = rows >= Q8_MATRIX_MIN_ROWS && k != 0 && k.is_multiple_of(32);
                assert_eq!(
                    q8_matrix_route(rows, k, true, false),
                    expected,
                    "rows={rows}, k={k}"
                );
                assert!(
                    !q8_matrix_route(rows, k, false, false),
                    "matrix cores must be required: rows={rows}, k={k}"
                );
                assert!(
                    !q8_matrix_route(rows, k, true, true),
                    "legacy flag must select the exact loop: rows={rows}, k={k}"
                );
            }
        }
    }

    fn assert_logits_close(label: &str, got: &[f32], reference: &[f32], relative_tolerance: f32) {
        assert_eq!(
            got.len(),
            reference.len(),
            "{label}: logit count got {}, reference {}",
            got.len(),
            reference.len()
        );
        let mut largest_error = 0.0f32;
        let mut largest_reference = 0.0f32;
        let mut place = 0usize;
        for (i, (&g, &r)) in got.iter().zip(reference).enumerate() {
            assert!(
                g.is_finite() && r.is_finite(),
                "{label}: non-finite logit at {i}: got {g}, reference {r}"
            );
            largest_reference = largest_reference.max(r.abs());
            let error = (g - r).abs();
            if error > largest_error {
                largest_error = error;
                place = i;
            }
        }
        let tolerance = relative_tolerance * largest_reference;
        assert!(
            largest_error <= tolerance,
            "{label}: largest error {largest_error} at {place}, largest |reference| {largest_reference}, tolerance {tolerance}"
        );
    }

    #[test]
    fn position_cap() {
        let cfg = nano_config();
        assert!(check_position(&cfg, false, 2047).is_ok());
        for pos in [2048, 2049] {
            let err = check_position(&cfg, false, pos).expect_err("position over cap");
            assert!(
                err.contains("dsa.topk") && err.contains("2048"),
                "position error must name dsa.topk and the cap: {err}"
            );
        }
        assert!(check_position(&cfg, true, 1_048_575).is_ok());
        let err = check_position(&cfg, true, 1_048_576).expect_err("indexed position over cap");
        assert!(
            err.contains("max_position_embeddings") && err.contains("1048576"),
            "indexed position error must name max_position_embeddings: {err}"
        );
        let dense_only = edited_nano(|v| {
            v["hybrid_layer_pattern"] = json!("M-".repeat(36));
            v["dsa"]["sharing"] = json!(vec!["off"; 72].join(","));
        });
        assert!(check_position(&dense_only, false, 100_000).is_ok());
        assert_eq!(
            super::prompt_chunk_limit(&dense_only, false, 100_000).expect("uncapped chunk"),
            PROMPT_CHUNK_ROWS
        );
    }

    #[test]
    fn prompt_chunk_limit() {
        let cfg = nano_config();
        assert_eq!(
            super::prompt_chunk_limit(&cfg, false, 0).expect("chunk at 0"),
            PROMPT_CHUNK_ROWS
        );
        assert_eq!(
            super::prompt_chunk_limit(&cfg, false, 2000).expect("chunk at 2000"),
            PROMPT_CHUNK_ROWS.min(48)
        );
        let err = super::prompt_chunk_limit(&cfg, false, 2048).expect_err("chunk over cap");
        assert!(
            err.contains("dsa.topk") && err.contains("2048"),
            "chunk error must name dsa.topk and the cap: {err}"
        );

        assert_eq!(
            super::prompt_chunk_limit(&cfg, true, 0).expect("indexed chunk at 0"),
            PROMPT_CHUNK_ROWS
        );
        assert_eq!(
            super::prompt_chunk_limit(&cfg, true, 2000).expect("indexed chunk at 2000"),
            PROMPT_CHUNK_ROWS.min(48)
        );
        assert_eq!(
            super::prompt_chunk_limit(&cfg, true, 2048).expect("indexed sparse chunk"),
            PROMPT_CHUNK_ROWS
        );
        let err = super::prompt_chunk_limit(&cfg, true, 1_048_576)
            .expect_err("indexed chunk over max_position_embeddings");
        assert!(
            err.contains("max_position_embeddings") && err.contains("1048576"),
            "indexed chunk error must name max_position_embeddings: {err}"
        );
    }

    #[test]
    fn chunk_and_cap_guards() {
        let cfg = nano_config();
        let err = check_chunk(&cfg, false, 0, 2048, &[], 0).expect_err("empty chunk");
        assert!(err.contains("empty"), "empty-chunk error: {err}");

        let too_many = vec![1u32; PROMPT_CHUNK_ROWS + 1];
        let err =
            check_chunk(&cfg, false, 0, 2048, &too_many, 0).expect_err("tokens beyond row cap");
        assert!(
            err.contains(&PROMPT_CHUNK_ROWS.to_string()),
            "too-many-tokens error must name the {PROMPT_CHUNK_ROWS}-row cap: {err}"
        );

        let crossing_rows = (cfg.dsa.topk - 2000 + 1).min(PROMPT_CHUNK_ROWS);
        let tokens_crossing = vec![1u32; crossing_rows];
        let err = check_chunk(&cfg, false, 2000, 2048, &tokens_crossing, 2000)
            .expect_err("tokens at base 2000 exceed the remaining limit");
        assert!(
            err.contains("dsa.topk") && err.contains("limit"),
            "chunk-limit error must name the limit and dsa.topk: {err}"
        );
        let err = check_chunk(&cfg, true, 2000, 4096, &tokens_crossing, 2000)
            .expect_err("indexed chunk crossing dsa.topk");
        assert!(
            err.contains("dsa.topk") && err.contains("limit"),
            "indexed crossing-chunk error must name dsa.topk and the limit: {err}"
        );
        let tokens_full = vec![1u32; PROMPT_CHUNK_ROWS];
        let sparse_ctx = 2048 + PROMPT_CHUNK_ROWS;
        assert!(
            check_chunk(&cfg, true, 2048, sparse_ctx, &tokens_full, 2048).is_ok(),
            "a full sparse chunk beyond dsa.topk must be accepted"
        );

        let err = check_chunk(&cfg, false, 0, 2048, &[1u32], 1).expect_err("foreign base");
        assert!(
            err.contains("position") && err.contains("state position"),
            "base error must name the state position: {err}"
        );

        let bad = vec![cfg.vocab_size as u32];
        let err = check_chunk(&cfg, false, 0, 2048, &bad, 0).expect_err("token outside vocabulary");
        assert!(
            err.contains("vocab_size"),
            "vocab error must name vocab_size: {err}"
        );

        let err = check_chunk(&cfg, false, 100, 128, &tokens_crossing, 100)
            .expect_err("chunk end beyond max_ctx");
        assert!(err.contains("max_ctx"), "max_ctx end error: {err}");

        let err = check_chunk(&cfg, false, 2000, 4096, &tokens_crossing, 2000)
            .expect_err("tokens beyond the remaining prompt limit");
        assert!(
            err.contains("dsa.topk") && err.contains("limit"),
            "remaining-limit error must name the limit and dsa.topk: {err}"
        );
    }

    #[test]
    fn chunk_schedule_never_crosses_topk() {
        fn schedule(
            cfg: &NemochonkConfig,
            has_index: bool,
            prompt_len: usize,
        ) -> Vec<(usize, usize)> {
            let mut position = 0;
            let mut chunks = Vec::new();
            while position < prompt_len {
                let rows = super::prompt_chunk_limit(cfg, has_index, position)
                    .expect("chunk limit")
                    .min(prompt_len - position);
                assert!(rows > 0, "a chunk must make progress");
                chunks.push((position, rows));
                position += rows;
            }
            chunks
        }

        fn assert_no_crossing(cfg: &NemochonkConfig, chunks: &[(usize, usize)]) {
            for &(start, rows) in chunks {
                if start < cfg.dsa.topk {
                    assert!(
                        start + rows <= cfg.dsa.topk,
                        "chunk {start}+{rows} crosses dsa.topk {}",
                        cfg.dsa.topk
                    );
                } else {
                    assert!(
                        start >= cfg.dsa.topk,
                        "chunk {start}+{rows} must start at or beyond dsa.topk {}",
                        cfg.dsa.topk
                    );
                }
            }
        }

        let cfg = nano_config();
        let chunks = schedule(&cfg, true, 2200);
        let rows: Vec<usize> = chunks.iter().map(|&(_, rows)| rows).collect();
        let mut expected = vec![PROMPT_CHUNK_ROWS; cfg.dsa.topk / PROMPT_CHUNK_ROWS];
        let mut remaining = 2200 - cfg.dsa.topk;
        while remaining > 0 {
            let take = remaining.min(PROMPT_CHUNK_ROWS);
            expected.push(take);
            remaining -= take;
        }
        assert_eq!(rows, expected, "topk 2048 prompt 2200 schedule");
        assert_no_crossing(&cfg, &chunks);

        let short = edited_nano(|v| v["dsa"]["topk"] = json!(100));
        let chunks = schedule(&short, true, 300);
        let rows: Vec<usize> = chunks.iter().map(|&(_, rows)| rows).collect();
        let mut expected = Vec::new();
        for segment in [short.dsa.topk.min(300), 300 - short.dsa.topk.min(300)] {
            let mut remaining = segment;
            while remaining > 0 {
                let take = remaining.min(PROMPT_CHUNK_ROWS);
                expected.push(take);
                remaining -= take;
            }
        }
        assert_eq!(rows, expected, "topk 100 prompt 300 schedule");
        assert_no_crossing(&short, &chunks);
    }

    #[test]
    fn bf16_small_rows_profile_by_shape() {
        for k in [512usize, 768, 3072] {
            for (rows, expected) in [
                (0usize, None),
                (1, None),
                (3, None),
                (4, Some(Bf16SmallRowsProfile::Rows4)),
                (7, Some(Bf16SmallRowsProfile::Rows4)),
                (8, Some(Bf16SmallRowsProfile::Rows8)),
                (64, Some(Bf16SmallRowsProfile::Rows8)),
                (PROMPT_CHUNK_ROWS, Some(Bf16SmallRowsProfile::Rows8)),
            ] {
                let expected = if k == 512 || k == 3072 {
                    expected
                } else {
                    None
                };
                assert_eq!(
                    bf16_small_rows_profile(rows, k),
                    expected,
                    "rows={rows}, k={k}"
                );
            }
        }
        assert_eq!(bf16_small_rows_profile(256, 0), None);
    }

    #[test]
    fn raw_i32_view_offsets_and_metadata() {
        // A metadata-only tensor has a zero-byte buffer, so the in-bounds view
        // is the empty one while nonzero offsets/lengths check word arithmetic.
        let ids = GpuTensor::null_for_test();
        let view = raw_i32_view(&ids, 0, 0).expect("empty raw id view");
        assert_eq!(view.dtype, DType::Raw);
        assert_eq!(view.shape, vec![0]);
        assert_eq!(view.numel(), 0);
        assert_eq!(view.buf.size(), 0);
        let err = match raw_i32_view(&ids, 3, 4) {
            Ok(_) => panic!("offset and length must exceed the empty buffer"),
            Err(err) => err,
        };
        assert!(
            err.contains("28 > 0"),
            "offset and length must count 4-byte words: {err}"
        );
        let err = match raw_i32_view(&ids, 1, 0) {
            Ok(_) => panic!("an offset must exceed the empty buffer"),
            Err(err) => err,
        };
        assert!(
            err.contains("4 > 0"),
            "an offset alone must count 4-byte words: {err}"
        );
    }

    #[test]
    fn refuses_foreign_shapes() {
        let cfg = edited_nano(|v| {
            v["gdp"]["n_qk_heads"] = json!(23);
            v["gdp"]["n_v_heads"] = json!(23);
        });
        let err = validate_forward_shapes(&cfg).expect_err("23 GDP heads refused");
        assert!(err.contains("gdp.n_qk_heads"), "GDP head error: {err}");

        let cfg = edited_nano(|v| v["moe"]["num_experts_per_tok"] = json!(9));
        let err = validate_forward_shapes(&cfg).expect_err("top-9 refused");
        assert!(
            err.contains("moe.num_experts_per_tok"),
            "top-k error: {err}"
        );

        let cfg = edited_nano(|v| v["gdp"]["conv_kernel_size"] = json!(3));
        let err = validate_forward_shapes(&cfg).expect_err("conv-3 refused");
        assert!(err.contains("gdp.conv_kernel_size"), "conv error: {err}");

        let cfg = edited_nano(|v| v["dsa"]["n_heads"] = json!(3));
        let err = validate_forward_shapes(&cfg).expect_err("index head count refused");
        assert!(err.contains("dsa.n_heads"), "index head error: {err}");

        let cfg = edited_nano(|v| v["dsa"]["head_dim"] = json!(10));
        let err = validate_forward_shapes(&cfg).expect_err("index width refused");
        assert!(err.contains("dsa.head_dim"), "index width error: {err}");
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn prefill_matches_decode_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let (fixture, weights, mut state) =
            load_small(&mut gpu, "prefill-matches", PROMPT_CHUNK_ROWS + 16);
        let cfg = &fixture.config;
        let vocab = cfg.vocab_size;
        let tokens = random_tokens(PROMPT_CHUNK_ROWS + 6, vocab, 0x9e37_79b9_7f4a_7c15);
        let probe_token = random_tokens(1, vocab, 0x1234_5678_9abc_def1)[0];
        let probe_pos = tokens.len();
        let oracle_weights = fixture.oracle_weights();
        let mut oracle = OracleState::new(cfg);
        let mut reference = Vec::with_capacity(tokens.len());
        for &token in &tokens {
            let out =
                forward_step(cfg, &oracle_weights, &mut oracle, token).expect("oracle token step");
            reference.push(out.logits);
        }
        let probe_reference = forward_step(cfg, &oracle_weights, &mut oracle, probe_token)
            .expect("oracle probe step")
            .logits;

        std::sync::Arc::make_mut(&mut gpu.flags).q8_batched_legacy = true;
        state.reset(&mut gpu).expect("reset GPU state");
        for (pos, &token) in tokens.iter().enumerate() {
            let got = decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
                .expect("GPU decode step");
            assert_logits_close(&format!("decode row {pos}"), &got, &reference[pos], 5.0e-4);
        }
        let got = decode_step(cfg, &weights, &mut state, &mut gpu, probe_token, probe_pos)
            .expect("GPU decode probe step");
        assert_logits_close("decode probe", &got, &probe_reference, 5.0e-4);

        for (legacy, tolerance) in [(true, 5.0e-4), (false, PREFILL_MATRIX_TOLERANCE)] {
            std::sync::Arc::make_mut(&mut gpu.flags).q8_batched_legacy = legacy;
            // The matrix route differs from the oracle by its F16 rounding, and on this
            // random model that error grows with the position, whatever the chunk size.
            // It is held to the tolerance on a 70-token prompt; longer matrix chunks are
            // compared with 64-row chunks in largest_prompt_chunks_match_64_row_chunks_gpu.
            let (rows, first, probe_token, probe_reference) = if legacy {
                (
                    tokens.len(),
                    PROMPT_CHUNK_ROWS,
                    probe_token,
                    &probe_reference,
                )
            } else {
                (70, 64, tokens[70], &reference[70])
            };
            let prompt = &tokens[..rows];
            let probe_pos = rows;
            state.reset(&mut gpu).expect("reset GPU state");
            let mut base = 0usize;
            let mut sizes = vec![4usize, 1, 7, 33, 25];
            if prompt.len() > 70 {
                sizes.push(prompt.len() - 70);
            }
            for size in sizes {
                let chunk = &prompt[base..base + size];
                let logits = prefill_chunk(cfg, &weights, &mut state, &mut gpu, chunk, base, true)
                    .expect("GPU all-rows prefill chunk");
                assert_eq!(
                    logits.len(),
                    size * vocab,
                    "all-rows chunk at base {base}: logit count"
                );
                for row in 0..size {
                    assert_logits_close(
                        &format!("all-rows chunk base {base} row {row}"),
                        &logits[row * vocab..(row + 1) * vocab],
                        &reference[base + row],
                        tolerance,
                    );
                }
                base += size;
                assert_eq!(state.position, base, "position after all-rows chunk");
            }
            assert_eq!(base, prompt.len(), "all-rows chunks cover the prompt");
            // The only check of the state that a prefill leaves behind.
            let got = decode_step(cfg, &weights, &mut state, &mut gpu, probe_token, probe_pos)
                .expect("GPU decode probe after all-rows prefill");
            assert_logits_close("all-rows probe", &got, probe_reference, tolerance);

            state.reset(&mut gpu).expect("reset GPU state");
            let mut base = 0usize;
            for size in [first, prompt.len() - first] {
                let chunk = &prompt[base..base + size];
                let logits = prefill_chunk(cfg, &weights, &mut state, &mut gpu, chunk, base, false)
                    .expect("GPU last-row prefill chunk");
                assert_eq!(
                    logits.len(),
                    vocab,
                    "last-row chunk at base {base}: logit count"
                );
                assert_logits_close(
                    &format!("last-row chunk base {base}"),
                    &logits,
                    &reference[base + size - 1],
                    tolerance,
                );
                base += size;
                assert_eq!(state.position, base, "position after last-row chunk");
            }
            assert_eq!(base, prompt.len(), "last-row chunks cover the prompt");
            let got = decode_step(cfg, &weights, &mut state, &mut gpu, probe_token, probe_pos)
                .expect("GPU decode probe after last-row prefill");
            assert_logits_close("last-row probe", &got, probe_reference, tolerance);
        }

        weights.free_gpu(&mut gpu);
        state.free_gpu(&mut gpu);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn largest_prompt_chunks_match_64_row_chunks_gpu() {
        fn run_chunks(
            cfg: &NemochonkConfig,
            weights: &NemochonkWeights,
            state: &mut NemochonkState,
            gpu: &mut Gpu,
            tokens: &[u32],
            chunk_rows: usize,
            probe: u32,
        ) -> (Vec<f32>, Vec<f32>) {
            state.reset(gpu).expect("reset GPU state");
            let mut base = 0usize;
            let mut last = Vec::new();
            while base < tokens.len() {
                let size = (tokens.len() - base).min(chunk_rows);
                last = prefill_chunk(
                    cfg,
                    weights,
                    state,
                    gpu,
                    &tokens[base..base + size],
                    base,
                    false,
                )
                .expect("GPU prefill chunk");
                base += size;
            }
            assert_eq!(base, tokens.len(), "chunks cover the prompt");
            assert_eq!(state.position, tokens.len(), "position after prefill");
            let decoded = decode_step(cfg, weights, state, gpu, probe, tokens.len())
                .expect("GPU decode after prefill");
            (last, decoded)
        }

        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        // One position above the longest prompt is used by the decode step.
        let ctx = 2 * PROMPT_CHUNK_ROWS + 8;
        let (fixture, weights, mut state) = load_small(&mut gpu, "largest-chunk-parity", ctx);
        let cfg = &fixture.config;
        let probe = random_tokens(1, cfg.vocab_size, 0x0f1e_2d3c_4b5a_6978)[0];

        for len in [1usize, 63, 64, 65, 255, 256, 257, 300, 513] {
            let tokens = random_tokens(len, cfg.vocab_size, 0x6c68_9d1d_3a57_4b21);
            let (reference_prefill, reference_decode) =
                run_chunks(cfg, &weights, &mut state, &mut gpu, &tokens, 64, probe);
            let (prefill, decode) = run_chunks(
                cfg,
                &weights,
                &mut state,
                &mut gpu,
                &tokens,
                PROMPT_CHUNK_ROWS,
                probe,
            );
            assert_logits_close(
                &format!("{len}-token prefill, largest chunks vs 64-row chunks"),
                &prefill,
                &reference_prefill,
                PREFILL_MATRIX_TOLERANCE,
            );
            assert_logits_close(
                &format!("decode after a {len}-token prefill"),
                &decode,
                &reference_decode,
                PREFILL_MATRIX_TOLERANCE,
            );
        }

        weights.free_gpu(&mut gpu);
        state.free_gpu(&mut gpu);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn bf16_projection_small_rows_bitwise_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        for (m, k) in [
            (512usize, 3072usize),
            (72usize, 3072usize),
            (24usize, 3072usize),
        ] {
            let w = bf16_test_weight(&gpu, m, k);
            for rows in [4usize, 9, 64, PROMPT_CHUNK_ROWS] {
                let inputs = q8_test_activations(rows, k, 0);
                let x_host: Vec<u8> = inputs
                    .iter()
                    .flat_map(|value| value.to_ne_bytes())
                    .collect();
                let x = gpu.alloc_tensor(&[rows * k], DType::F32).expect("x");
                gpu.upload_stream_ordered(&x.buf, &x_host)
                    .expect("upload BF16 projection x");
                let y_small = gpu.alloc_tensor(&[rows * m], DType::F32).expect("y small");
                let y_batched = gpu
                    .alloc_tensor(&[rows * m], DType::F32)
                    .expect("y batched");

                bf16_projection(&mut gpu, &w, &x, &y_small, rows)
                    .expect("small-rows BF16 projection");
                gpu.gemm_bf16_xf32_batched(&w.buf, &x, &y_batched, m, k, rows)
                    .expect("batched BF16 projection");
                let small = gpu.download_f32(&y_small).expect("download small rows");
                let batched = gpu.download_f32(&y_batched).expect("download batched rows");
                assert_eq!(small.len(), rows * m);
                assert_eq!(batched.len(), rows * m);
                assert!(small.iter().all(|value| value.is_finite()));
                for (i, (&new, &old)) in small.iter().zip(&batched).enumerate() {
                    assert_eq!(
                        new.to_bits(),
                        old.to_bits(),
                        "m={m}, k={k}, rows={rows}, output {i}: small-rows {new} != batched {old}"
                    );
                }

                gpu.free_tensor(y_batched).expect("free y batched");
                gpu.free_tensor(y_small).expect("free y small");
                gpu.free_tensor(x).expect("free x");
            }
            gpu.free_tensor(w.buf).expect("free BF16 weight");
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn q8_projection_rows_match_gemv_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        std::sync::Arc::make_mut(&mut gpu.flags).q8_batched_legacy = true;
        // Two full calls and a single-row tail. At this shape a batched call of
        // more than eight rows does not give the bits of the one-row kernel.
        let (rows, m, k) = (17usize, 3072usize, 768usize);
        let (_, w) = q8_test_weight(&gpu, m, k);
        let x_host: Vec<u8> = (0..rows * k)
            .flat_map(|i| (((i * 1237) % 2001) as f32 / 1000.0 - 1.0).to_ne_bytes())
            .collect();
        let x = gpu.alloc_tensor(&[rows * k], DType::F32).expect("x");
        gpu.upload_stream_ordered(&x.buf, &x_host)
            .expect("upload x");
        let y = gpu.alloc_tensor(&[rows * m], DType::F32).expect("y");

        q8_projection(&mut gpu, &w, &x, &y, rows).expect("batched projection");
        let batched = gpu.download_f32(&y).expect("download batched");
        for row in 0..rows {
            let x_row = x.sub_offset(row * k, k);
            let y_row = y.sub_offset(row * m, m);
            // One row goes to gemv_q8_0.
            q8_projection(&mut gpu, &w, &x_row, &y_row, 1).expect("one row");
        }
        let single = gpu.download_f32(&y).expect("download single");
        let differing = batched
            .iter()
            .zip(&single)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "projection rows differ from gemv_q8_0");

        gpu.free_tensor(y).expect("free y");
        gpu.free_tensor(x).expect("free x");
        gpu.free_tensor(w.buf).expect("free weight");
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn q8_projection_matrix_route_is_close_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        std::sync::Arc::make_mut(&mut gpu.flags).q8_batched_legacy = false;
        for (m, k) in [
            (3072usize, 768usize),
            (256usize, 2560usize),
            (4096usize, 1024usize),
        ] {
            let (raw, w) = q8_test_weight(&gpu, m, k);
            let weights = q8_test_dequantized(&raw, m, k);
            let mut largest_ratio = 0.0f64;
            for rows in [9usize, 16, 17, 63, PROMPT_CHUNK_ROWS] {
                let initial = q8_test_activations(rows, k, 0);
                let stale = q8_test_activations(rows, k, 1);
                assert_ne!(initial, stale, "stale-input pass must change x");
                let x = gpu.alloc_tensor(&[rows * k], DType::F32).expect("x");
                let y = gpu
                    .alloc_tensor(&[(rows + 1) * m], DType::F32)
                    .expect("y with sentinel row");
                let y_active = y.sub_offset(0, rows * m);
                let reference_y = gpu
                    .alloc_tensor(&[rows * m], DType::F32)
                    .expect("reference y");

                for (pass, inputs) in [&initial, &stale].into_iter().enumerate() {
                    let x_host: Vec<u8> = inputs
                        .iter()
                        .flat_map(|value| value.to_ne_bytes())
                        .collect();
                    gpu.upload_stream_ordered(&x.buf, &x_host)
                        .expect("upload x");
                    let sentinel = f32::from_bits(0x7fc0_1234);
                    let y_host: Vec<u8> = (0..(rows + 1) * m)
                        .flat_map(|_| sentinel.to_ne_bytes())
                        .collect();
                    gpu.upload_stream_ordered(&y.buf, &y_host)
                        .expect("fill y and sentinel row");
                    q8_projection(&mut gpu, &w, &x, &y_active, rows)
                        .expect("matrix-route projection");

                    for row in 0..rows {
                        let x_row = x.sub_offset(row * k, k);
                        let y_row = reference_y.sub_offset(row * m, m);
                        q8_projection(&mut gpu, &w, &x_row, &y_row, 1)
                            .expect("one-row reference projection");
                    }
                    let matrix = gpu.download_f32(&y).expect("download matrix y");
                    let reference = gpu
                        .download_f32(&reference_y)
                        .expect("download reference y");
                    for (i, value) in matrix[rows * m..].iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            sentinel.to_bits(),
                            "sentinel row changed at output index {}",
                            rows * m + i
                        );
                    }

                    for row in 0..rows {
                        for col in 0..m {
                            let matrix_value = matrix[row * m + col];
                            let reference_value = reference[row * m + col];
                            let error = (matrix_value as f64 - reference_value as f64).abs();
                            let weight_row = &weights[col * k..(col + 1) * k];
                            let input_row = &inputs[row * k..(row + 1) * k];
                            let sum = weight_row
                                .iter()
                                .zip(input_row)
                                .map(|(&weight, &input)| (weight * f64::from(input)).abs())
                                .sum::<f64>();
                            let bound = 1.25 * 2f64.powi(-10) * sum;
                            assert!(
                                error <= bound,
                                "m={m}, k={k}, rows={rows}, row={row}, output index={col}, matrix={matrix_value}, reference={reference_value}, bound={bound}, error={error}, pass={pass}"
                            );
                            let ratio = if bound == 0.0 {
                                if error == 0.0 {
                                    0.0
                                } else {
                                    f64::INFINITY
                                }
                            } else {
                                error / bound
                            };
                            if ratio > largest_ratio {
                                largest_ratio = ratio;
                            }
                        }
                    }
                }

                gpu.free_tensor(reference_y).expect("free reference y");
                gpu.free_tensor(y).expect("free y");
                gpu.free_tensor(x).expect("free x");
            }
            eprintln!("q8 matrix route m={m}, k={k}: largest error/bound ratio {largest_ratio}");
            gpu.free_tensor(w.buf).expect("free weight");
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn prefill_attention_is_causal_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let (fixture, weights, mut state) = load_small(&mut gpu, "causal", 64);
        let cfg = &fixture.config;
        let vocab = cfg.vocab_size;
        let prompt_a = random_tokens(16, vocab, 0x0f1e_2d3c_4b5a_6978);
        let mut prompt_b = prompt_a.clone();
        prompt_b[9] = (prompt_b[9] + 1) % vocab as u32;
        assert_ne!(prompt_a[9], prompt_b[9], "prompts must differ at token 9");

        let logits_a = prefill_chunk(cfg, &weights, &mut state, &mut gpu, &prompt_a, 0, true)
            .expect("all-rows prompt A");
        assert_eq!(logits_a.len(), 16 * vocab, "prompt A logit count");
        state.reset(&mut gpu).expect("reset GPU state");
        let logits_b = prefill_chunk(cfg, &weights, &mut state, &mut gpu, &prompt_b, 0, true)
            .expect("all-rows prompt B");
        assert_eq!(logits_b.len(), 16 * vocab, "prompt B logit count");

        for row in 0..=8 {
            for (i, (&a, &b)) in logits_a[row * vocab..(row + 1) * vocab]
                .iter()
                .zip(&logits_b[row * vocab..(row + 1) * vocab])
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "causal row {row} differs at logit {i}: {a} vs {b}"
                );
            }
        }
        let changed_rows = (9..16)
            .filter(|&row| {
                logits_a[row * vocab..(row + 1) * vocab]
                    .iter()
                    .zip(&logits_b[row * vocab..(row + 1) * vocab])
                    .any(|(&a, &b)| a.to_bits() != b.to_bits())
            })
            .count();
        assert!(
            changed_rows > 0,
            "rows 9 and later must not all be the same after token 9 changed"
        );

        weights.free_gpu(&mut gpu);
        state.free_gpu(&mut gpu);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn nano_prefill_smoke_gpu() {
        let path = std::env::var("HIPFIRE_NEMOCHONK_HFQ").unwrap_or_else(|_| {
            panic!("HIPFIRE_NEMOCHONK_HFQ is not set; set it to the Nano HFQ path")
        });
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let mut ctx = LoadCtx {
            path: &path,
            max_seq: 2048,
            sequence: None,
            deepseek4_compute_placement: Default::default(),
            deepseek4_experts_per_token: None,
            draft_path: None,
            kv_mode_override: None,
            kv_k_override: None,
            kv_v_override: None,
            kv_backend: KvBackend::Legacy,
            kv_adaptive_override: None,
            state_quant_override: None,
            qwen_default_q8: false,
            vision_path: None,
            mtp_path: None,
            vision_mode: "auto".to_string(),
            pp: 1,
            pp_layer_counts: None,
            admitted_mesh: None,
            band_placement: None,
            spec: SpecLoadCfg::default(),
            gpu: &mut gpu,
            gemma4_drafter_path: None,
            gemma4_draft_len: 3,
            xdna: None,
            batch_request: Default::default(),
            ep_ar_wire: Default::default(),
        };
        let src = ModelSource::from_path(&path).expect("Nano HFQ source");
        let mut bundle = load_nemochonk_bundle(src, &mut ctx).expect("load Nano bundle");
        drop(ctx);
        assert_eq!(bundle.config.vocab_size, 262_144);

        let vocab = bundle.config.vocab_size;
        let tokens: Vec<u32> = (0..PROMPT_CHUNK_ROWS)
            .map(|i| ((i * 1237 + 1) % vocab) as u32)
            .collect();
        let prefill = prefill_chunk(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            &mut gpu,
            &tokens,
            0,
            false,
        )
        .expect("Nano GPU prefill chunk");
        assert_eq!(prefill.len(), vocab, "Nano prefill logit count");

        bundle.state.reset(&mut gpu).expect("reset Nano state");
        let mut decoded = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            decoded = decode_step(
                &bundle.config,
                &bundle.weights,
                &mut bundle.state,
                &mut gpu,
                token,
                pos,
            )
            .expect("Nano GPU decode step");
        }
        assert_eq!(decoded.len(), vocab, "Nano decode logit count");

        let greedy = |logits: &[f32]| -> usize {
            logits
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i)
                .expect("Nano vocabulary nonempty")
        };
        let prefill_greedy = greedy(&prefill);
        let decode_greedy = greedy(&decoded);
        assert_eq!(
            prefill_greedy, decode_greedy,
            "largest-chunk prefill and decode must pick the same greedy token"
        );
        let largest_difference = prefill
            .iter()
            .zip(&decoded)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "Nano prefill smoke: greedy token {prefill_greedy}, largest logit difference {largest_difference}"
        );

        bundle.weights.free_gpu(&mut gpu);
        bundle.state.free_gpu(&mut gpu);
    }
}
