// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk Nano persistent state: DSA K/V, GDP recurrent state and rings,
//! block scratch, and the sparse-attention index. State capacity follows the
//! model's context limit, including the index when its weights are loaded.

use crate::config::{FfnKind, MixerKind, NemochonkConfig};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Largest prompt chunk in rows; every scratch buffer is sized for this many.
pub(crate) const PROMPT_CHUNK_ROWS: usize = 256;
/// Query rows the sparse-attention index scores at once.
pub(crate) const INDEX_ROWS: usize = 8;

/// One DSA layer's separate F32 K and V caches.
pub struct DsaKvState {
    pub k: GpuTensor,
    pub v: GpuTensor,
    /// F32 indexer keys `[max_ctx, id]`, `Some` when the context exceeds `dsa.topk`.
    pub index_keys: Option<GpuTensor>,
}

/// One GDP layer's newest-at-slot-0 convolution rings.
pub struct GdpRingState {
    pub q: GpuTensor,
    pub k: GpuTensor,
    pub v: GpuTensor,
}

/// Named F32 scratch views over one exact-length arena plus the raw token-id
/// buffer. Each view is sized for `PROMPT_CHUNK_ROWS` rows and can be borrowed
/// as row-exact sub-views.
pub(crate) struct Scratch {
    arena: GpuTensor,
    pub(crate) token_ids: GpuTensor,
    pub(crate) streams: GpuTensor,
    pub(crate) x: GpuTensor,
    pub(crate) z: GpuTensor,
    pub(crate) x_ffn: GpuTensor,
    pub(crate) u: GpuTensor,
    pub(crate) attn: GpuTensor,
    pub(crate) q: GpuTensor,
    pub(crate) k: GpuTensor,
    pub(crate) v: GpuTensor,
    pub(crate) gate: GpuTensor,
    pub(crate) decay_raw: GpuTensor,
    pub(crate) beta_raw: GpuTensor,
    pub(crate) ov: GpuTensor,
    pub(crate) silu_gate: GpuTensor,
    pub(crate) normed: GpuTensor,
    pub(crate) moe_logits: GpuTensor,
    pub(crate) ids: GpuTensor,
    pub(crate) moe_counts: GpuTensor,
    pub(crate) moe_offsets: GpuTensor,
    pub(crate) moe_sorted: GpuTensor,
    pub(crate) moe_tiles: GpuTensor,
    pub(crate) moe_inverse: GpuTensor,
    pub(crate) wts: GpuTensor,
    pub(crate) lat: GpuTensor,
    pub(crate) act: GpuTensor,
    pub(crate) dn: GpuTensor,
    pub(crate) comb_normed: GpuTensor,
    pub(crate) routed: GpuTensor,
    pub(crate) ffn_mid: GpuTensor,
    pub(crate) shared_out: GpuTensor,
    pub(crate) logits: GpuTensor,
    pub(crate) pos: GpuTensor,
}

/// Named F32 scratch views over one arena for the sparse-attention index.
pub(crate) struct IndexScratch {
    arena: GpuTensor,
    pub(crate) x_norm: GpuTensor,
    pub(crate) iq: GpuTensor,
    pub(crate) ik: GpuTensor,
    pub(crate) iw: GpuTensor,
    pub(crate) score: GpuTensor,
    pub(crate) ids: GpuTensor,
    pub(crate) k_sel: GpuTensor,
    pub(crate) v_sel: GpuTensor,
    /// Own 4-byte buffer holding `topk - 1`; gathered attention reads the
    /// sequence length from here instead of a real-position buffer.
    pub(crate) pos: GpuTensor,
}

/// Persistent state for one sequence.
pub struct NemochonkState {
    /// Effective context capacity: `min(requested, context_limit)`.
    pub max_ctx: usize,
    /// Whether the model carries the sparse-attention index weights.
    pub has_index: bool,
    /// Indexed by config block; `Some` only on DSA blocks.
    pub kv: Vec<Option<DsaKvState>>,
    /// Indexed by config block; `Some` only on GDP blocks.
    pub gdp_state: Vec<Option<GpuTensor>>,
    /// Indexed by config block; `Some` only on GDP blocks.
    pub gdp_rings: Vec<Option<GdpRingState>>,
    /// Named F32 scratch views (no F16/Q8_1 activation staging exists).
    pub(crate) scratch: Scratch,
    /// Sparse-attention index scratch, `Some` only beyond `dsa.topk`.
    pub(crate) index_scratch: Option<IndexScratch>,
    /// Decode logits kept on device (a view into `scratch`).
    pub logits: GpuTensor,
    /// Current token position.
    pub position: usize,
    /// Set before the first launch of a step and cleared after the last;
    /// `reset` clears it so a poisoned sequence can recover.
    pub poisoned: bool,
}

/// Sizes computed by the pure state sizing function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateBytes {
    pub attention_bytes: u64,
    pub index_key_bytes: u64,
    pub gdp_state_bytes: u64,
    pub ring_bytes: u64,
    pub scratch_bytes: u64,
    pub index_scratch_bytes: u64,
    pub total_bytes: u64,
    pub max_ctx: usize,
}

/// Effective context limit; the single place the cap is defined. A model whose
/// DSA blocks carry indexer weights (or that has no DSA blocks) reaches
/// `max_position_embeddings`; a DSA model without index weights stays at
/// `dsa.topk`.
pub(crate) fn context_limit(cfg: &NemochonkConfig, has_index: bool) -> usize {
    if cfg.n_dsa() == 0 || has_index {
        cfg.max_pos
    } else {
        cfg.dsa.topk
    }
}

fn scratch_mul(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("nemochonk: scratch {what} size overflows"))
}

fn scratch_add(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("nemochonk: scratch {what} size overflows"))
}

/// Pure ordered scratch layout: `(name, F32 element count)`. The raw token-id
/// buffer (`PROMPT_CHUNK_ROWS * 4` bytes) is sized alongside the arena; `pos`
/// holds one i32 position per scratch row.
pub(crate) fn scratch_plan(cfg: &NemochonkConfig) -> Result<Vec<(&'static str, usize)>, String> {
    let rows = PROMPT_CHUNK_ROWS;
    let n_dsa = cfg.n_dsa();
    let n_gdp = cfg.n_gdp();
    let dsa_q = if n_dsa > 0 {
        scratch_mul(cfg.n_heads, cfg.head_dim, "DSA query")?
    } else {
        0
    };
    let dsa_kv = if n_dsa > 0 {
        scratch_mul(cfg.n_kv_heads, cfg.head_dim, "DSA KV")?
    } else {
        0
    };
    let gdp_q = if n_gdp > 0 {
        scratch_mul(cfg.gdp.n_qk_heads, cfg.gdp.qk_head_dim, "GDP query")?
    } else {
        0
    };
    let gdp_k = if n_gdp > 0 {
        scratch_mul(cfg.gdp.num_householder, gdp_q, "GDP key")?
    } else {
        0
    };
    let gdp_v = if n_gdp > 0 {
        scratch_mul(
            cfg.gdp.num_householder,
            scratch_mul(cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, "GDP value")?,
            "GDP value",
        )?
    } else {
        0
    };
    let gdp_gate = if n_gdp > 0 {
        scratch_mul(cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, "GDP gate")?
    } else {
        0
    };
    let gdp_decay = if n_gdp > 0 { cfg.gdp.n_v_heads } else { 0 };
    let gdp_beta = if n_gdp > 0 {
        scratch_mul(cfg.gdp.n_v_heads, cfg.gdp.num_householder, "GDP beta")?
    } else {
        0
    };
    let moe = cfg
        .blocks
        .iter()
        .any(|b| b.ffn == Some(crate::config::FfnKind::Moe));
    let ne = if moe { cfg.moe.num_experts } else { 0 };
    let ed = if moe { cfg.moe.expert_latent_dim } else { 0 };
    let eh = if moe { cfg.moe.expert_hidden_dim } else { 0 };
    let dense = cfg
        .blocks
        .iter()
        .any(|b| b.ffn == Some(crate::config::FfnKind::Dense));
    let shared_mi = if moe { cfg.moe_shared_mi } else { 0 };
    let ffn_mid = if dense || moe {
        cfg.hidden_dim.max(shared_mi)
    } else {
        0
    };
    let (moe_counts, moe_offsets, moe_sorted, moe_tiles, moe_inverse) = if moe {
        let routes = scratch_mul(rows, 10, "MoE routes")?;
        let grouped_rows = rdna_compute::scratch::qwen4_grouped_rows_bound(routes, ne)
            .ok_or_else(|| "nemochonk: MoE grouped row bound overflows".to_string())?;
        (
            ne,
            scratch_add(ne, 1, "MoE offsets")?,
            grouped_rows,
            grouped_rows / 16,
            routes,
        )
    } else {
        (0, 0, 0, 0, 0)
    };
    let rows_of = |per_row: usize, what: &str| -> Result<usize, String> {
        scratch_mul(rows, per_row.max(1), what)
    };
    Ok(vec![
        (
            "streams",
            scratch_mul(3, scratch_mul(rows, cfg.dim, "streams")?, "streams")?,
        ),
        ("x", rows_of(cfg.dim, "x")?),
        ("z", rows_of(cfg.dim, "z")?),
        ("x_ffn", rows_of(cfg.dim, "x_ffn")?),
        ("u", rows_of(cfg.dim, "u")?),
        ("attn", rows_of(dsa_q, "attention")?),
        ("q", rows_of(gdp_q.max(dsa_q), "query")?),
        ("k", rows_of(gdp_k.max(dsa_kv), "key")?),
        ("v", rows_of(gdp_v.max(dsa_kv), "value")?),
        ("gate", rows_of(gdp_gate, "gate")?),
        ("decay_raw", rows_of(gdp_decay, "decay")?),
        ("beta_raw", rows_of(gdp_beta, "beta")?),
        ("ov", rows_of(gdp_gate, "GDP scan output")?),
        ("silu_gate", rows_of(gdp_gate, "gate silu")?),
        ("normed", rows_of(gdp_gate, "GDP normed output")?),
        ("moe_logits", rows_of(ne, "router logits")?),
        ("ids", rows_of(10, "router ids")?),
        ("moe_counts", moe_counts),
        ("moe_offsets", moe_offsets),
        ("moe_sorted", moe_sorted),
        ("moe_tiles", moe_tiles),
        ("moe_inverse", moe_inverse),
        ("wts", rows_of(10, "router weights")?),
        ("lat", rows_of(ed, "MoE latent")?),
        (
            "act",
            scratch_mul(rows, scratch_mul(10, eh.max(1), "MoE act")?, "MoE act")?,
        ),
        (
            "dn",
            scratch_mul(rows, scratch_mul(10, ed.max(1), "MoE down")?, "MoE down")?,
        ),
        ("comb_normed", rows_of(ed, "MoE combine norm")?),
        ("routed", rows_of(cfg.dim, "MoE routed output")?),
        ("ffn_mid", rows_of(ffn_mid, "FFN middle")?),
        ("shared_out", rows_of(cfg.dim, "MoE shared output")?),
        ("logits", cfg.vocab_size.max(1)),
        ("pos", PROMPT_CHUNK_ROWS),
    ])
}

fn scratch_bytes(cfg: &NemochonkConfig) -> Result<u64, String> {
    let plan = scratch_plan(cfg)?;
    let elems = plan.iter().try_fold(0u64, |acc, &(_, len)| {
        acc.checked_add(len as u64)
            .ok_or_else(|| "nemochonk: scratch byte size overflows".to_string())
    })?;
    elems
        .checked_mul(4)
        .and_then(|v| v.checked_add((PROMPT_CHUNK_ROWS as u64).checked_mul(4)?))
        .ok_or_else(|| "nemochonk: scratch byte size overflows".to_string())
}

/// Pure ordered index scratch layout: `(name, 4-byte element count)`. `ids`
/// holds raw I32 bit patterns in F32 slots, like the router ids.
pub(crate) fn index_scratch_plan(
    cfg: &NemochonkConfig,
    max_ctx: usize,
) -> Result<Vec<(&'static str, usize)>, String> {
    let rows = PROMPT_CHUNK_ROWS;
    let ih = cfg.dsa.n_heads;
    let id = cfg.dsa.head_dim;
    let selected = scratch_mul(
        cfg.dsa.topk,
        scratch_mul(cfg.n_kv_heads, cfg.head_dim, "index selected KV")?,
        "index selected KV",
    )?;
    Ok(vec![
        ("x_norm", scratch_mul(rows, cfg.dim, "index x_norm")?),
        (
            "iq",
            scratch_mul(rows, scratch_mul(ih, id, "index query")?, "index query")?,
        ),
        ("ik", scratch_mul(rows, id, "index key")?),
        ("iw", scratch_mul(rows, ih, "index weights")?),
        ("score", scratch_mul(INDEX_ROWS, max_ctx, "index score")?),
        ("ids", scratch_mul(INDEX_ROWS, cfg.dsa.topk, "index ids")?),
        ("k_sel", selected),
        ("v_sel", selected),
    ])
}

fn index_scratch_bytes(cfg: &NemochonkConfig, max_ctx: usize) -> Result<u64, String> {
    if max_ctx <= cfg.dsa.topk || cfg.n_dsa() == 0 {
        return Ok(0);
    }
    let plan = index_scratch_plan(cfg, max_ctx)?;
    let elems = plan.iter().try_fold(0u64, |acc, &(_, len)| {
        acc.checked_add(len as u64)
            .ok_or_else(|| "nemochonk: index scratch byte size overflows".to_string())
    })?;
    elems
        .checked_mul(4)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| "nemochonk: index scratch byte size overflows".to_string())
}

/// Pure state sizing at `max_ctx` positions without a cap.
pub(crate) fn state_bytes_at(cfg: &NemochonkConfig, max_ctx: usize) -> Result<StateBytes, String> {
    if max_ctx == 0 {
        return Err("nemochonk: max_ctx must be greater than zero".into());
    }
    let n_dsa = cfg.n_dsa();
    let n_gdp = cfg.n_gdp();
    let kv_layer_bytes = (max_ctx as u64)
        .checked_mul(cfg.n_kv_heads as u64)
        .and_then(|v| v.checked_mul(cfg.head_dim as u64))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "nemochonk: attention cache size overflows".to_string())?;
    let attention_bytes = 2u64
        .checked_mul(n_dsa as u64)
        .and_then(|v| v.checked_mul(kv_layer_bytes))
        .ok_or_else(|| "nemochonk: attention cache size overflows".to_string())?;
    let index_key_bytes = if max_ctx > cfg.dsa.topk {
        (n_dsa as u64)
            .checked_mul(max_ctx as u64)
            .and_then(|v| v.checked_mul(cfg.dsa.head_dim as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "nemochonk: index key cache size overflows".to_string())?
    } else {
        0
    };

    let gdp_layer_bytes = (cfg.gdp.n_v_heads as u64)
        .checked_mul(cfg.gdp.v_head_dim as u64)
        .and_then(|v| v.checked_mul(cfg.gdp.qk_head_dim as u64))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "nemochonk: GDP state size overflows".to_string())?;
    let gdp_state_bytes = (n_gdp as u64)
        .checked_mul(gdp_layer_bytes)
        .ok_or_else(|| "nemochonk: GDP state size overflows".to_string())?;

    let hist = cfg.gdp.conv_kernel_size.saturating_sub(1) as u64;
    let q_ch = (cfg.gdp.n_qk_heads as u64)
        .checked_mul(cfg.gdp.qk_head_dim as u64)
        .ok_or_else(|| "nemochonk: GDP ring size overflows".to_string())?;
    let k_ch = (cfg.gdp.num_householder as u64)
        .checked_mul(q_ch)
        .ok_or_else(|| "nemochonk: GDP ring size overflows".to_string())?;
    let v_ch = (cfg.gdp.num_householder as u64)
        .checked_mul(cfg.gdp.n_v_heads as u64)
        .and_then(|v| v.checked_mul(cfg.gdp.v_head_dim as u64))
        .ok_or_else(|| "nemochonk: GDP ring size overflows".to_string())?;
    let ring_layer_bytes = q_ch
        .checked_add(k_ch)
        .and_then(|v| v.checked_add(v_ch))
        .and_then(|v| v.checked_mul(hist))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "nemochonk: GDP ring size overflows".to_string())?;
    let ring_bytes = (n_gdp as u64)
        .checked_mul(ring_layer_bytes)
        .ok_or_else(|| "nemochonk: GDP ring size overflows".to_string())?;

    let scratch_bytes = scratch_bytes(cfg)?;
    let index_scratch_bytes = index_scratch_bytes(cfg, max_ctx)?;
    let total_bytes = attention_bytes
        .checked_add(index_key_bytes)
        .and_then(|v| v.checked_add(gdp_state_bytes))
        .and_then(|v| v.checked_add(ring_bytes))
        .and_then(|v| v.checked_add(scratch_bytes))
        .and_then(|v| v.checked_add(index_scratch_bytes))
        .ok_or_else(|| "nemochonk: state size overflows".to_string())?;
    Ok(StateBytes {
        attention_bytes,
        index_key_bytes,
        gdp_state_bytes,
        ring_bytes,
        scratch_bytes,
        index_scratch_bytes,
        total_bytes,
        max_ctx,
    })
}

/// Pure state sizing at `max_seq`, capped by the context limit.
pub fn state_bytes(
    cfg: &NemochonkConfig,
    max_seq: usize,
    has_index: bool,
) -> Result<StateBytes, String> {
    if max_seq == 0 {
        return Err("nemochonk: max_seq must be greater than zero".into());
    }
    state_bytes_at(cfg, max_seq.min(context_limit(cfg, has_index)))
}

fn alloc_f32(gpu: &mut Gpu, shape: &[usize], what: &str) -> Result<GpuTensor, String> {
    gpu.zeros(shape, DType::F32)
        .map_err(|e| format!("nemochonk: allocate {what}: {e:?}"))
}

fn memset_zero(gpu: &mut Gpu, tensor: &GpuTensor, what: &str) -> Result<(), String> {
    // Same stream as the launches, so a reset cannot overtake queued work.
    gpu.memset_stream_ordered(&tensor.buf, 0, tensor.buf.size())
        .map_err(|e| format!("nemochonk: zero {what}: {e:?}"))
}

fn free_partial(
    gpu: &mut Gpu,
    kv: &mut [Option<DsaKvState>],
    gdp_state: &mut [Option<GpuTensor>],
    gdp_rings: &mut [Option<GdpRingState>],
    scratch: &mut Option<Scratch>,
    index_scratch: &mut Option<IndexScratch>,
) {
    for slot in kv {
        if let Some(kv) = slot.take() {
            let _ = gpu.free_tensor(kv.k);
            let _ = gpu.free_tensor(kv.v);
            if let Some(index_keys) = kv.index_keys {
                let _ = gpu.free_tensor(index_keys);
            }
        }
    }
    for slot in gdp_state {
        if let Some(t) = slot.take() {
            let _ = gpu.free_tensor(t);
        }
    }
    for slot in gdp_rings {
        if let Some(r) = slot.take() {
            let _ = gpu.free_tensor(r.q);
            let _ = gpu.free_tensor(r.k);
            let _ = gpu.free_tensor(r.v);
        }
    }
    if let Some(scratch) = scratch.take() {
        scratch.free_gpu(gpu);
    }
    if let Some(index_scratch) = index_scratch.take() {
        index_scratch.free_gpu(gpu);
    }
}

impl Scratch {
    fn alloc(gpu: &mut Gpu, cfg: &NemochonkConfig) -> Result<Self, String> {
        let plan = scratch_plan(cfg)?;
        let total = plan
            .iter()
            .try_fold(0usize, |acc, &(_, len)| scratch_add(acc, len, "arena"))?;
        let arena = alloc_f32(gpu, &[total], "scratch arena")?;
        let token_ids = match gpu.alloc_tensor(&[PROMPT_CHUNK_ROWS * 4], DType::Raw) {
            Ok(token_ids) => token_ids,
            Err(e) => {
                let _ = gpu.free_tensor(arena);
                return Err(format!("nemochonk: allocate token ids: {e:?}"));
            }
        };
        let mut views = Vec::with_capacity(plan.len());
        let mut offset = 0usize;
        for &(_, len) in &plan {
            views.push(arena.sub_offset(offset, len));
            offset += len;
        }
        let mut views = views.into_iter();
        let mut take = || views.next().expect("nemochonk: scratch plan mismatch");
        let streams = take();
        let x = take();
        let z = take();
        let x_ffn = take();
        let u = take();
        let attn = take();
        let q = take();
        let k = take();
        let v = take();
        let gate = take();
        let decay_raw = take();
        let beta_raw = take();
        let ov = take();
        let silu_gate = take();
        let normed = take();
        let moe_logits = take();
        let ids = take();
        let moe_counts = take();
        let moe_offsets = take();
        let moe_sorted = take();
        let moe_tiles = take();
        let moe_inverse = take();
        let wts = take();
        let lat = take();
        let act = take();
        let dn = take();
        let comb_normed = take();
        let routed = take();
        let ffn_mid = take();
        let shared_out = take();
        let logits = take();
        let pos = take();
        debug_assert_eq!(offset, total);
        Ok(Self {
            arena,
            token_ids,
            streams,
            x,
            z,
            x_ffn,
            u,
            attn,
            q,
            k,
            v,
            gate,
            decay_raw,
            beta_raw,
            ov,
            silu_gate,
            normed,
            moe_logits,
            ids,
            moe_counts,
            moe_offsets,
            moe_sorted,
            moe_tiles,
            moe_inverse,
            wts,
            lat,
            act,
            dn,
            comb_normed,
            routed,
            ffn_mid,
            shared_out,
            logits,
            pos,
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        let Self {
            arena, token_ids, ..
        } = self;
        let _ = gpu.free_tensor(arena);
        let _ = gpu.free_tensor(token_ids);
    }
}

impl IndexScratch {
    fn alloc(gpu: &mut Gpu, cfg: &NemochonkConfig, max_ctx: usize) -> Result<Self, String> {
        let plan = index_scratch_plan(cfg, max_ctx)?;
        let total = plan.iter().try_fold(0usize, |acc, &(_, len)| {
            scratch_add(acc, len, "index arena")
        })?;
        let arena = alloc_f32(gpu, &[total], "index scratch arena")?;
        let pos = match gpu.alloc_tensor(&[1], DType::F32) {
            Ok(pos) => pos,
            Err(e) => {
                let _ = gpu.free_tensor(arena);
                return Err(format!("nemochonk: allocate index position: {e:?}"));
            }
        };
        if let Err(e) = gpu.write_u32_stream_ordered(&pos.buf, (cfg.dsa.topk - 1) as u32) {
            let _ = gpu.free_tensor(arena);
            let _ = gpu.free_tensor(pos);
            return Err(format!("nemochonk: initialize index position: {e:?}"));
        }
        let mut views = Vec::with_capacity(plan.len());
        let mut offset = 0usize;
        for &(_, len) in &plan {
            views.push(arena.sub_offset(offset, len));
            offset += len;
        }
        let mut views = views.into_iter();
        let mut take = || {
            views
                .next()
                .expect("nemochonk: index scratch plan mismatch")
        };
        let x_norm = take();
        let iq = take();
        let ik = take();
        let iw = take();
        let score = take();
        let ids = take();
        let k_sel = take();
        let v_sel = take();
        debug_assert_eq!(offset, total);
        Ok(Self {
            arena,
            x_norm,
            iq,
            ik,
            iw,
            score,
            ids,
            k_sel,
            v_sel,
            pos,
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        let Self { arena, pos, .. } = self;
        let _ = gpu.free_tensor(arena);
        let _ = gpu.free_tensor(pos);
    }
}

impl NemochonkState {
    /// Allocate persistent state for `max_seq` positions, capped by the
    /// context limit.
    pub fn new(
        gpu: &mut Gpu,
        cfg: &NemochonkConfig,
        max_seq: usize,
        has_index: bool,
    ) -> Result<Self, String> {
        if max_seq == 0 {
            return Err("nemochonk: max_seq must be greater than zero".into());
        }
        Self::new_at(
            gpu,
            cfg,
            max_seq.min(context_limit(cfg, has_index)),
            has_index,
        )
    }

    /// Allocate persistent state for `max_ctx` positions without a cap.
    pub(crate) fn new_at(
        gpu: &mut Gpu,
        cfg: &NemochonkConfig,
        max_ctx: usize,
        has_index: bool,
    ) -> Result<Self, String> {
        if max_ctx == 0 {
            return Err("nemochonk: max_ctx must be greater than zero".into());
        }
        let n_blocks = cfg.blocks.len();
        let mut kv: Vec<Option<DsaKvState>> = (0..n_blocks).map(|_| None).collect();
        let mut gdp_state: Vec<Option<GpuTensor>> = (0..n_blocks).map(|_| None).collect();
        let mut gdp_rings: Vec<Option<GdpRingState>> = (0..n_blocks).map(|_| None).collect();
        let mut scratch: Option<Scratch> = None;
        let mut index_scratch: Option<IndexScratch> = None;
        let indexed = has_index && cfg.n_dsa() > 0 && max_ctx > cfg.dsa.topk;

        let result: Result<(), String> = (|| {
            scratch = Some(Scratch::alloc(gpu, cfg)?);
            if cfg.blocks.iter().any(|b| b.ffn == Some(FfnKind::Moe)) {
                gpu.reserve_qwen4_moe_group_scratch(PROMPT_CHUNK_ROWS, 10, cfg.moe.num_experts)
                    .map_err(|e| format!("nemochonk: reserve MoE grouping scratch: {e:?}"))?;
            }
            if indexed {
                index_scratch = Some(IndexScratch::alloc(gpu, cfg, max_ctx)?);
            }
            let hist = cfg.gdp.conv_kernel_size.saturating_sub(1);
            let q_ch = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
            let k_ch = cfg.gdp.num_householder * cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
            let v_ch = cfg.gdp.num_householder * cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
            let ring_elems = |channels: usize| channels.saturating_mul(hist).max(1);
            for (bi, block) in cfg.blocks.iter().enumerate() {
                match block.mixer {
                    MixerKind::Dsa => {
                        let k = alloc_f32(
                            gpu,
                            &[max_ctx, cfg.n_kv_heads, cfg.head_dim],
                            "DSA K cache",
                        )?;
                        let v = match alloc_f32(
                            gpu,
                            &[max_ctx, cfg.n_kv_heads, cfg.head_dim],
                            "DSA V cache",
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                let _ = gpu.free_tensor(k);
                                return Err(e);
                            }
                        };
                        let index_keys = if indexed {
                            match alloc_f32(gpu, &[max_ctx, cfg.dsa.head_dim], "DSA index keys") {
                                Ok(t) => Some(t),
                                Err(e) => {
                                    let _ = gpu.free_tensor(k);
                                    let _ = gpu.free_tensor(v);
                                    return Err(e);
                                }
                            }
                        } else {
                            None
                        };
                        kv[bi] = Some(DsaKvState { k, v, index_keys });
                    }
                    MixerKind::Gdp => {
                        let state_elems =
                            cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
                        gdp_state[bi] =
                            Some(alloc_f32(gpu, &[state_elems], "GDP recurrent state")?);
                        let q = alloc_f32(gpu, &[ring_elems(q_ch)], "GDP q ring")?;
                        let k = match alloc_f32(gpu, &[ring_elems(k_ch)], "GDP k ring") {
                            Ok(k) => k,
                            Err(e) => {
                                let _ = gpu.free_tensor(q);
                                return Err(e);
                            }
                        };
                        let v = match alloc_f32(gpu, &[ring_elems(v_ch)], "GDP v ring") {
                            Ok(v) => v,
                            Err(e) => {
                                let _ = gpu.free_tensor(q);
                                let _ = gpu.free_tensor(k);
                                return Err(e);
                            }
                        };
                        gdp_rings[bi] = Some(GdpRingState { q, k, v });
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = result {
            free_partial(
                gpu,
                &mut kv,
                &mut gdp_state,
                &mut gdp_rings,
                &mut scratch,
                &mut index_scratch,
            );
            return Err(err);
        }
        let scratch = scratch.expect("nemochonk: scratch allocated");
        let logits = scratch.logits.sub_offset(0, cfg.vocab_size);
        Ok(Self {
            max_ctx,
            has_index,
            kv,
            gdp_state,
            gdp_rings,
            scratch,
            index_scratch,
            logits,
            position: 0,
            poisoned: false,
        })
    }

    /// Reset for a new sequence: zero GDP state, rings and scratch; set the
    /// position to zero. K/V rows and index keys are overwritten as written.
    pub fn reset(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        for (bi, slot) in self.gdp_state.iter().enumerate() {
            if let Some(state) = slot {
                memset_zero(gpu, state, &format!("GDP state block {bi}"))?;
            }
        }
        for (bi, slot) in self.gdp_rings.iter().enumerate() {
            if let Some(rings) = slot {
                memset_zero(gpu, &rings.q, &format!("GDP q ring block {bi}"))?;
                memset_zero(gpu, &rings.k, &format!("GDP k ring block {bi}"))?;
                memset_zero(gpu, &rings.v, &format!("GDP v ring block {bi}"))?;
            }
        }
        memset_zero(gpu, &self.scratch.arena, "scratch")?;
        if let Some(index_scratch) = &self.index_scratch {
            memset_zero(gpu, &index_scratch.arena, "index scratch")?;
        }
        self.position = 0;
        self.poisoned = false;
        Ok(())
    }

    /// Free every owned state buffer.
    pub fn free_gpu(self, gpu: &mut Gpu) {
        let Self {
            kv,
            gdp_state,
            gdp_rings,
            scratch,
            index_scratch,
            ..
        } = self;
        for kv in kv.into_iter().flatten() {
            let _ = gpu.free_tensor(kv.k);
            let _ = gpu.free_tensor(kv.v);
            if let Some(index_keys) = kv.index_keys {
                let _ = gpu.free_tensor(index_keys);
            }
        }
        for t in gdp_state.into_iter().flatten() {
            let _ = gpu.free_tensor(t);
        }
        for r in gdp_rings.into_iter().flatten() {
            let _ = gpu.free_tensor(r.q);
            let _ = gpu.free_tensor(r.k);
            let _ = gpu.free_tensor(r.v);
        }
        scratch.free_gpu(gpu);
        if let Some(index_scratch) = index_scratch {
            index_scratch.free_gpu(gpu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NANO_PARAMS_JSON;
    use serde_json::{json, Value};

    fn edited_nano(edit: impl FnOnce(&mut Value)) -> NemochonkConfig {
        let mut value: Value = serde_json::from_str(NANO_PARAMS_JSON).expect("Nano JSON value");
        edit(&mut value);
        NemochonkConfig::from_json(&value.to_string()).expect("edited config parse")
    }

    #[test]
    fn context_limit_for_indexed_unindexed_and_dense_models() {
        let cfg = NemochonkConfig::from_json(NANO_PARAMS_JSON).expect("Nano params parse");
        assert_eq!(context_limit(&cfg, false), cfg.dsa.topk);
        assert_eq!(context_limit(&cfg, true), cfg.max_pos);
        assert_eq!(context_limit(&cfg, true), 1_048_576);

        let topk_100 = edited_nano(|v| v["dsa"]["topk"] = json!(100));
        assert_eq!(context_limit(&topk_100, false), 100);
        assert_eq!(context_limit(&topk_100, true), 1_048_576);

        let dense_only = edited_nano(|v| {
            v["hybrid_layer_pattern"] = json!("M-".repeat(36));
            v["dsa"]["sharing"] = json!(vec!["off"; 72].join(","));
        });
        assert_eq!(dense_only.n_dsa(), 0);
        assert_eq!(context_limit(&dense_only, false), dense_only.max_pos);
        assert_eq!(context_limit(&dense_only, true), dense_only.max_pos);
    }

    #[test]
    fn unindexed_limit_is_not_raised() {
        let cfg = NemochonkConfig::from_json(NANO_PARAMS_JSON).expect("Nano params parse");
        assert_eq!(context_limit(&cfg, false), 2048);
        let bytes = state_bytes(&cfg, 131_072, false).expect("unindexed state bytes");
        assert_eq!(bytes.max_ctx, 2048);
        assert_eq!(bytes.index_key_bytes, 0);
        assert_eq!(bytes.index_scratch_bytes, 0);
        let scratch = scratch_bytes(&cfg).expect("scratch bytes");
        assert_eq!(bytes.scratch_bytes, scratch);
        assert_eq!(
            bytes.total_bytes,
            33_554_432 + 25_165_824 + 6_488_064 + scratch
        );
    }
}
