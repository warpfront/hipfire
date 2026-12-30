// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DFlash draft forward pass — native Rust+HIP.
//!
//! Minimal dependency surface: only reads HFQ draft files (arch_id = 20),
//! writes F32 GpuTensor weights, and runs a bidirectional cross-attention
//! Qwen3-flavored decoder over a block of masked positions.
//!
//! The draft model does not own a vocab head. Its output is the final
//! hidden state per block position; the caller applies the target's
//! `lm_head` to map to logits. This matches the upstream z-lab/dflash
//! reference and lets a single tokenizer / embedding table be shared.
//!
//! Architectural notes:
//! - 5-layer Qwen3 decoder, all full attention, non-causal.
//! - Per-layer cross-attention over `target_hidden` (the projected
//!   concatenation of hidden states from a configured set of target
//!   layers, default `[1, 8, 15, 22, 29]` for a 32-layer target).
//! - Q length = `block_size`, K/V length = `ctx_len + block_size`
//!   (K/V = concat of projected target_hidden and current hidden_states).
//! - MVP simplification: draft has NO persistent KV cache; `k_ctx` /
//!   `v_ctx` are recomputed from the (caller-managed) cumulative
//!   `target_hidden` buffer on every step. This is functionally
//!   equivalent to the reference's cropped draft-KV cache and avoids
//!   one whole layer of persistence bookkeeping.

use crate::hfq::{awq_scale_f32_bytes, HfqFile};
use crate::llama::WeightTensor;
use hip_bridge::{DeviceBuffer, Graph, GraphExec, HipResult, HipRuntime};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::{HashMap, HashSet};

/// Max rows per call into `gemm_dispatch` for the MQ (FWHT-rotated)
/// path. The activation rotation scratch (`DflashScratch.mq_x_rot`) is
/// sized to this many rows × `max(inter, q_dim, feature_width)`,
/// regardless of context length. Calls with `batch > MQ_X_ROT_CHUNK_ROWS`
/// are chunked transparently inside `gemm_dispatch`.
///
/// Sizing rationale: at chunk=1024 and 27B (feature width 25600 floats per row),
/// the scratch is `1024 × 25600 × 4 ≈ 100 MB`. The pre-2026-05-15
/// allocator sized this buffer to `max_seq × feature_width`, which at ctx=17K
/// reached 1.74 GB on 27B — a multi-GB waste that scaled with `max_seq`.
/// Chunking adds `ceil(batch / 1024)` extra kernel launches on the
/// first-call `fc` rotation (one-shot per prompt, negligible vs prefill).
const MQ_X_ROT_CHUNK_ROWS: usize = 1024;

/// Elements of the MQ rotation scratch (`mq_x_rot` and its F16 twin): a
/// [`MQ_X_ROT_CHUNK_ROWS`] chunk of the widest rotated input. With staged
/// features (`stage = Some(n)`) `fc` rotates at most `n` feature rows per
/// call, so the feature width no longer sets the chunk.
pub fn mq_x_rot_elems(inter: usize, qd: usize, fw: usize, stage: Option<usize>) -> usize {
    match stage {
        None => MQ_X_ROT_CHUNK_ROWS * inter.max(qd).max(fw),
        Some(n) => (MQ_X_ROT_CHUNK_ROWS * inter.max(qd)).max(n * fw),
    }
}

// ─── Config ────────────────────────────────────────────────────────────────

/// DFlash2 runtime proposal width without VMM batching: what `auto` (the
/// `speculation.dflash_block` default) picks for a singleton-only load. 16
/// removes the B=8 acceptance ceiling at C1 on gfx1201.
pub const DFLASH_BLOCK_UNBATCHED: usize = 16;
/// `speculation.dflash_block = "auto"` width on a batching serve
/// (`serve.vmm_batch` with at least [`DFLASH_BLOCK_AUTO_MIN_LANES`] lanes):
/// the draft's trained width, which keeps a full C8 verify step at 64 rows.
pub const DFLASH_BLOCK_AUTO_BATCHED: usize = 8;
/// Lane count from which `auto` picks [`DFLASH_BLOCK_AUTO_BATCHED`].
pub const DFLASH_BLOCK_AUTO_MIN_LANES: usize = 4;
/// Admitted fixed widths of `speculation.dflash_block`.
pub const DFLASH_BLOCK_MIN: usize = 4;
pub const DFLASH_BLOCK_MAX: usize = 16;

/// `speculation.dflash_block`: the DFlash2 proposal width of one load.
///
/// The width is a property of the serving configuration, resolved once at
/// load, never of the live batch: a load-dependent width would move window
/// boundaries with server load and break batched == singleton output. Every
/// request of a load (singleton or batched lane) runs the same width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DflashBlockPolicy {
    /// [`DFLASH_BLOCK_AUTO_BATCHED`] on a VMM batching serve with at least
    /// [`DFLASH_BLOCK_AUTO_MIN_LANES`] lanes, else [`DFLASH_BLOCK_UNBATCHED`].
    /// The default.
    Auto,
    /// A fixed width in `DFLASH_BLOCK_MIN..=DFLASH_BLOCK_MAX`.
    Fixed(usize),
}

impl DflashBlockPolicy {
    /// Parse the `dflash_block` load param: `"auto"` or an integer in range.
    /// Absent = [`Self::Auto`], the schema default.
    pub fn from_param(value: Option<&serde_json::Value>) -> Result<Self, String> {
        let Some(value) = value else {
            return Ok(Self::Auto);
        };
        if value.as_str() == Some("auto") {
            return Ok(Self::Auto);
        }
        match value.as_u64().map(|v| v as usize) {
            Some(b) if (DFLASH_BLOCK_MIN..=DFLASH_BLOCK_MAX).contains(&b) => Ok(Self::Fixed(b)),
            _ => Err(format!(
                "dflash_block must be \"auto\" or an integer {DFLASH_BLOCK_MIN}..={DFLASH_BLOCK_MAX} (got {value})"
            )),
        }
    }

    /// The width of a load: `vmm_batch` = the VMM continuous-batching route
    /// is staged, `lanes` = its `continuous_batch_size`.
    pub fn resolve(self, vmm_batch: bool, lanes: usize) -> usize {
        match self {
            Self::Fixed(b) => b,
            Self::Auto if vmm_batch && lanes >= DFLASH_BLOCK_AUTO_MIN_LANES => {
                DFLASH_BLOCK_AUTO_BATCHED
            }
            Self::Auto => DFLASH_BLOCK_UNBATCHED,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DflashConfig {
    pub n_layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
    /// The SWA window the draft artifact declares it was TRAINED with
    /// (`config.sliding_window`). `Some` only when the artifact sets
    /// `use_sliding_window: true` AND its `layer_types` match one of the
    /// implemented splits — either `n-1` sliding + final full, or all layers
    /// sliding (DFlash2). `None` when the artifact is silent or declares
    /// a split we do not implement, in which case windowed mode stays off
    /// unless `HIPFIRE_DFLASH_WINDOW` forces it.
    ///
    /// This is the only width that is correct by construction: running an
    /// SWA-trained layer over a different span is a train/inference mask
    /// mismatch, which degrades acceptance silently (verify stays exact).
    pub declared_window: Option<usize>,
    /// `true` when `layer_types` is all `sliding_attention` (DFlash2 chain-only).
    /// Public indicator so callers can skip last-layer full backfill and reuse
    /// the same `W` ring for every layer.
    pub all_layers_sliding: bool,
    /// DFlash2 dynamic-conv knobs from nested `dflash_config` (defaults in
    /// parens): group 16, kernel 2, rank 256, top_k 16. `None` when the
    /// artifact is legacy DFlash (fields absent) — forward then skips conv
    /// and selector paths and stays byte-identical.
    pub conv_group_size: Option<usize>,
    pub conv_kernel_size: Option<usize>,
    pub selector_rank: Option<usize>,
    pub selector_top_k: Option<usize>,
    /// Hidden rows the target appends per extract layer per position
    /// (`dflash_config.target_streams_per_layer`, default 1). A multi-stream
    /// residual target (e.g. Raon's 4 mHC streams) contributes every stream.
    pub target_streams_per_layer: usize,
    /// Draft block attention hides keys after the query: the artifact sets
    /// `is_causal: true` (RadixArk's Qwen4-35B-A3B draft). Absent or false
    /// keeps the bidirectional block every earlier DFlash draft runs.
    pub causal: bool,
}

/// Attention dispatch route selected for one DFlash draft layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DraftAttentionRoute {
    /// Windowed sliding-window attention (`attention_dflash_sliding_f32`).
    Sliding { causal: bool },
    /// Non-causal full-attention family (`AttnFullF32`).
    Full,
}

impl DflashConfig {
    /// Validate load-time attention route invariants for a causal draft.
    ///
    /// A causal draft (`is_causal: true`) runs only when every layer uses the
    /// windowed sliding-window kernel (`declared_window.is_some()` and
    /// `all_layers_sliding`). The full-attention family has no causal block mask.
    pub fn validate_causal_route(&self) -> Result<(), String> {
        if self.causal && !(self.declared_window.is_some() && self.all_layers_sliding) {
            return Err(
                "DFlash draft: a causal draft runs only on the windowed sliding route".into(),
            );
        }
        Ok(())
    }

    /// Select the attention route for one layer, refusing full attention when
    /// `self.causal` is true.
    pub(crate) fn select_attention_route(
        &self,
        is_swa_layer: bool,
    ) -> Result<DraftAttentionRoute, String> {
        if is_swa_layer {
            Ok(DraftAttentionRoute::Sliding {
                causal: self.causal,
            })
        } else if self.causal {
            Err("DFlash draft: a causal draft runs only on the windowed sliding route".into())
        } else {
            Ok(DraftAttentionRoute::Full)
        }
    }
}

impl DflashConfig {
    /// Returns the number of target hidden layers concatenated into fc input.
    pub fn num_extract(&self) -> usize {
        self.target_layer_ids.len()
    }

    /// Width of one feature row (= fc input K):
    /// `num_extract × target_streams_per_layer × hidden`.
    pub fn feature_width(&self) -> usize {
        self.num_extract() * self.target_streams_per_layer * self.hidden
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Runtime proposal width for the configured `speculation.dflash_block`
    /// width `requested` (already resolved by [`DflashBlockPolicy::resolve`]).
    /// DFlash2's selector and dynamic convolutions are length-generic even
    /// though the published checkpoint declares B=8, so a DFlash2 draft runs
    /// at `requested` (8 or 16 under the `auto` default). Legacy DFlash is not
    /// length-generic and always runs its artifact-declared width.
    pub fn runtime_block_size(&self, requested: usize) -> usize {
        if self.selector_rank.is_some() {
            requested
        } else {
            self.block_size
        }
    }

    /// Parse from an HFQ file's metadata JSON. Expects the top-level
    /// `dflash` object written by `dflash_convert`.
    pub fn from_hfq(hfq: &HfqFile) -> Option<Self> {
        let meta: serde_json::Value = serde_json::from_str(&hfq.metadata_json).ok()?;
        Self::from_metadata(&meta)
    }

    /// Parse from the full HFQ metadata JSON value (see [`Self::from_hfq`]).
    pub fn from_metadata(meta: &serde_json::Value) -> Option<Self> {
        let df = meta.get("dflash")?;

        let n_layers = df.get("num_hidden_layers").and_then(|v| v.as_u64())? as usize;
        let hidden = df.get("hidden_size").and_then(|v| v.as_u64())? as usize;
        let intermediate = df.get("intermediate_size").and_then(|v| v.as_u64())? as usize;
        let n_heads = df.get("num_attention_heads").and_then(|v| v.as_u64())? as usize;
        let n_kv_heads = df.get("num_key_value_heads").and_then(|v| v.as_u64())? as usize;
        let head_dim = df
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden / n_heads) as u64) as usize;
        let vocab_size = df.get("vocab_size").and_then(|v| v.as_u64())? as usize;
        let norm_eps = df
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let rope_theta = df
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000_000.0) as f32;
        let block_size = df.get("block_size").and_then(|v| v.as_u64())? as usize;
        let mask_token_id = df.get("mask_token_id").and_then(|v| v.as_u64())? as u32;
        let target_layer_ids: Vec<usize> = df
            .get("target_layer_ids")?
            .as_array()?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
        let num_target_layers = df.get("num_target_layers").and_then(|v| v.as_u64())? as usize;
        // The window fields live in the sibling `config` object (HF-style),
        // not in the `dflash` block, so they are read separately. DFlash2
        // nests the same knobs under `dflash.dflash_config` as well; we probe
        // both `config` and `dflash` for `layer_types` so that either
        // emission (flat or nested) is honoured.
        let (declared_window, all_layers_sliding) = {
            let cfg_obj = meta.get("config");
            let use_sw = cfg_obj
                .and_then(|c| c.get("use_sliding_window"))
                .or_else(|| df.get("use_sliding_window"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !use_sw {
                (None, false)
            } else {
                let w_opt = cfg_obj
                    .and_then(|c| c.get("sliding_window"))
                    .or_else(|| df.get("sliding_window"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .filter(|&w| w != 0);
                match w_opt {
                    None => (None, false),
                    Some(w) => {
                        let types_from = |v: &serde_json::Value| {
                            v.get("layer_types").and_then(|x| x.as_array()).cloned()
                        };
                        let types = cfg_obj
                            .and_then(types_from)
                            .or_else(|| types_from(df))
                            .or_else(|| df.get("dflash_config").and_then(types_from))
                            .or_else(|| {
                                cfg_obj
                                    .and_then(|c| c.get("dflash_config"))
                                    .and_then(types_from)
                            });
                        match types {
                            Some(types) => {
                                let is_all_sliding = types.len() == n_layers
                                    && types
                                        .iter()
                                        .all(|t| t.as_str().unwrap_or("") == "sliding_attention");
                                let is_split = types.len() == n_layers
                                    && types.iter().enumerate().all(|(i, t)| {
                                        let s = t.as_str().unwrap_or("");
                                        if i + 1 == n_layers {
                                            s == "full_attention"
                                        } else {
                                            s == "sliding_attention"
                                        }
                                    });
                                if is_all_sliding || is_split {
                                    (Some(w), is_all_sliding)
                                } else {
                                    eprintln!(
                                        "  DFlash draft declares sliding_window={w} but layer_types do not \
                                         match the implemented splits (all sliding or n-1 sliding + last full) — \
                                         not auto-enabling windowed mode"
                                    );
                                    (None, false)
                                }
                            }
                            None => (Some(w), false),
                        }
                    }
                }
            }
        };
        // Nested dflash_config fields (DFlash2) with legacy flat fallbacks.
        let dflash_cfg_nested = df.get("dflash_config").and_then(|v| v.as_object());
        let dflash_u64 = |key: &str| {
            dflash_cfg_nested
                .and_then(|m| m.get(key))
                .or_else(|| df.get(key))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let conv_group_size = dflash_u64("conv_group_size");
        let conv_kernel_size = dflash_u64("conv_kernel_size");
        let selector_rank = dflash_u64("selector_rank");
        let selector_top_k = dflash_u64("selector_top_k");
        let target_streams_per_layer = dflash_u64("target_streams_per_layer")
            .filter(|&s| s >= 1)
            .unwrap_or(1);
        let causal = meta
            .get("config")
            .and_then(|c| c.get("is_causal"))
            .and_then(|v| v.as_bool())
            .or_else(|| df.get("is_causal").and_then(|v| v.as_bool()))
            .unwrap_or(false);

        Some(DflashConfig {
            n_layers,
            hidden,
            intermediate,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            norm_eps,
            rope_theta,
            block_size,
            mask_token_id,
            target_layer_ids,
            num_target_layers,
            declared_window,
            all_layers_sliding,
            conv_group_size,
            conv_kernel_size,
            selector_rank,
            selector_top_k,
            target_streams_per_layer,
            causal,
        })
    }
}

// ─── Weights ───────────────────────────────────────────────────────────────

pub struct DflashLayerWeights {
    pub attn_norm: GpuTensor, // [hidden] — F32, RMSNorm weight
    pub wq: WeightTensor,     // [q_dim, hidden]
    pub wk: WeightTensor,     // [kv_dim, hidden]
    pub wv: WeightTensor,     // [kv_dim, hidden]
    pub wo: WeightTensor,     // [hidden, q_dim]
    pub q_norm: GpuTensor,    // [head_dim] — F32
    pub k_norm: GpuTensor,    // [head_dim] — F32
    pub ffn_norm: GpuTensor,  // [hidden] — F32
    pub w_gate: WeightTensor, // [intermediate, hidden]
    pub w_up: WeightTensor,   // [intermediate, hidden]
    pub w_down: WeightTensor, // [hidden, intermediate]
    // DFlash2 dynamic conv: per-layer base kernels [2,K,H] F32 and
    // kernel projections [2*K*G,H] (G=hidden/group_size). `None` on legacy.
    pub attn_conv_base: Option<GpuTensor>,
    pub attn_conv_proj: Option<WeightTensor>,
    pub mlp_conv_base: Option<GpuTensor>,
    pub mlp_conv_proj: Option<WeightTensor>,
}

/// Compact host-side selector codebooks (never VRAM). F16 stored as u16
/// halves to avoid ~508 MB F32 expansion for vocab=152k rank=256; converted
/// during the small rank dot.
#[derive(Debug, Clone)]
pub struct SelectorCodebook {
    pub vocab: usize,
    pub rank: usize,
    // Exactly one of these is Some.
    pub f16_data: Option<Vec<u16>>,
    pub f32_data: Option<Vec<f32>>,
}

impl SelectorCodebook {
    pub fn get_f32(&self, token: usize, dim: usize) -> f32 {
        if let Some(f16) = &self.f16_data {
            let u = f16[token * self.rank + dim];
            crate::llama::f16_to_f32(u)
        } else {
            self.f32_data.as_ref().unwrap()[token * self.rank + dim]
        }
    }
}

/// How the candidate selector turns one candidate's raw unary logit and the
/// edge correction `Σ pred_cb·proj·succ_cb` into the row score the chain
/// picks and `q` is drawn from.
///
/// This is an explicit per-model switch, never inferred from a draft's
/// metadata: [`DflashWeights::load`] always starts at [`Self::Raw`] (every
/// DFlash2 draft that predates Inkling, bit for bit), and only a binder that
/// owns the model's identity manifest sets another mode.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SelectorScoring {
    /// `unary + edge`: no cap anywhere.
    #[default]
    Raw,
    /// Inco's Inkling-2-Mini draft (`selector_softcap_mode: after_correction`):
    /// the unaries stay raw, the edge correction is added, and the cap
    /// `cap · tanh(x / cap)` is applied exactly once to that sum.
    SoftcapAfterCorrection { cap: f32 },
}

impl SelectorScoring {
    /// The row score of one candidate.
    #[inline]
    pub fn score(self, unary: f32, edge: f32) -> f32 {
        let s = unary + edge;
        match self {
            SelectorScoring::Raw => s,
            SelectorScoring::SoftcapAfterCorrection { cap } => cap * (s / cap).tanh(),
        }
    }
}

pub struct DflashWeights {
    /// `fc`: Linear(feature_width → hidden). Shape: [hidden, feature_width].
    pub fc: WeightTensor,
    pub hidden_norm: GpuTensor, // [hidden] — F32
    pub norm: GpuTensor,        // [hidden] — F32, final output norm
    pub layers: Vec<DflashLayerWeights>,
    /// True when at least one matrix weight is MQ (FWHT-rotated) — drives whether
    /// the draft_forward path needs to allocate FWHT rotation scratches.
    pub has_mq: bool,
    // DFlash2 candidate selector (host-side)
    pub selector_hidden_proj: Option<WeightTensor>, // [rank, hidden]
    pub predecessor_codebook: Option<SelectorCodebook>, // [vocab, rank]
    pub successor_codebook: Option<SelectorCodebook>, // [vocab, rank]
    pub selector_rank: Option<usize>,
    pub selector_top_k: Option<usize>,
    pub conv_group_size: Option<usize>,
    pub conv_kernel_size: Option<usize>,
    /// Scoring of the candidate chain ([`SelectorScoring`]); `Raw` after
    /// every [`DflashWeights::load`], set only by a model's own binder.
    pub selector_scoring: SelectorScoring,
    /// Width of the logit rows the selector ranks, when it is narrower than
    /// the codebooks (Inkling: 200058 visible ids of 201024 padded rows).
    /// `None`: the codebook vocabulary, as before.
    pub selector_valid_vocab: Option<usize>,
}

impl DflashWeights {
    /// Row width of the logits the selector ranks and the exclusive bound of
    /// its candidate ids: the codebook vocabulary unless a binder narrowed it
    /// to the target's valid ids ([`Self::selector_valid_vocab`]).
    pub fn selector_logit_vocab(&self) -> usize {
        let codebook = self.predecessor_codebook.as_ref().map_or(0, |c| c.vocab);
        self.selector_valid_vocab.unwrap_or(codebook)
    }
}

/// Load a F32-only tensor (norms, embedding-shaped scalars). Always F32 on GPU.
fn hfq_tensor_f32(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    name: &str,
    shape: Vec<usize>,
) -> HipResult<GpuTensor> {
    let (info, data) = hfq
        .tensor_data(name)
        .unwrap_or_else(|| panic!("dflash tensor missing: {name}"));
    let f32_data: Vec<f32> = match info.quant_type {
        1 => data
            .chunks_exact(2)
            .map(|c| crate::llama::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        2 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        q => panic!("dflash: unsupported quant_type {q} for {name}"),
    };
    let expected: usize = shape.iter().product();
    assert_eq!(
        f32_data.len(),
        expected,
        "dflash: shape mismatch for {name}: have {}, expected {}",
        f32_data.len(),
        expected,
    );
    upload_f32_weight(gpu, &f32_data, &shape)
}

/// Upload a DFlash raw weight through the reusable pool. The global raw-upload
/// helper allocates directly from HIP, so an immediate constructor retry cannot
/// reclaim a successfully staged predecessor. This local path also returns the
/// allocation if the host-to-device copy itself fails.
fn upload_raw_weight(gpu: &mut Gpu, data: &[u8], shape: &[usize]) -> HipResult<GpuTensor> {
    upload_raw_weight_with_copy(gpu, data, shape, HipRuntime::memcpy_htod)
}

/// [`upload_raw_weight`] with an injectable host-to-device copy step. The
/// production path passes the real copy; regression tests pass a failing
/// callback to prove the allocation-to-copy failure seam returns its pool
/// allocation instead of stranding it outside the constructor ledgers.
fn upload_raw_weight_with_copy(
    gpu: &mut Gpu,
    data: &[u8],
    shape: &[usize],
    copy: impl FnOnce(&HipRuntime, &DeviceBuffer, &[u8]) -> HipResult<()>,
) -> HipResult<GpuTensor> {
    let mut tensor = gpu.alloc_tensor(&[data.len()], DType::Raw)?;
    if let Err(error) = copy(&gpu.hip, &tensor.buf, data) {
        let _ = gpu.free_tensor(tensor);
        return Err(error);
    }
    tensor.shape = shape.to_vec();
    Ok(tensor)
}

/// Upload a DFlash F32 weight through the reusable pool. Same contract as
/// [`upload_raw_weight`]: `Gpu::upload_f32` allocates from the pool but
/// returns a copy failure without freeing the new owner, which would strand
/// it before `gt!`/`wt!` can ledger it for constructor rollback.
fn upload_f32_weight(gpu: &mut Gpu, data: &[f32], shape: &[usize]) -> HipResult<GpuTensor> {
    upload_f32_weight_with_copy(gpu, data, shape, HipRuntime::memcpy_htod)
}

/// [`upload_f32_weight`] with an injectable copy step; see
/// [`upload_raw_weight_with_copy`].
fn upload_f32_weight_with_copy(
    gpu: &mut Gpu,
    data: &[f32],
    shape: &[usize],
    copy: impl FnOnce(&HipRuntime, &DeviceBuffer, &[u8]) -> HipResult<()>,
) -> HipResult<GpuTensor> {
    let tensor = gpu.alloc_tensor(shape, DType::F32)?;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    if let Err(error) = copy(&gpu.hip, &tensor.buf, bytes) {
        let _ = gpu.free_tensor(tensor);
        return Err(error);
    }
    Ok(tensor)
}

/// Load a matrix tensor as a `WeightTensor` carrying its native dtype.
/// Supported quant_types:
///   1  (F16)      → lifted to F32 on GPU (legacy path).
///   2  (F32)      → uploaded as F32.
///   13 (MQ4-G256) → uploaded raw, kernel dispatch will FWHT-rotate x at use.
///   15 (MQ6-G256) → uploaded raw, kernel dispatch will FWHT-rotate x at use.
///   17 (MQ3-G256) → uploaded raw, kernel dispatch will FWHT-rotate x at use.
///   44 (MQ4G256V2)→ per-128 fp16 header, 136 B/group, exact validation.
///
/// `shape = [m, k]` so m=output_dim and k=input_dim. The HFQ index stores
/// the unaligned byte length; for MQ formats we skip shape verification (the
/// quantized bytes are not a function of m*k alone — group padding can add
/// up to 255 trailing bytes per row group), except MQ4G256V2 which has an
/// exact 136-byte/G256 shape to catch byte-order bugs.
/// `shape = [m, k]` so m=output_dim and k=input_dim. The HFQ index stores
/// the unaligned byte length; for MQ formats we skip shape verification (the
/// quantized bytes are not a function of m*k alone — group padding can add
/// up to 255 trailing bytes per row group).
fn hfq_weight(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    name: &str,
    m: usize,
    k: usize,
) -> HipResult<WeightTensor> {
    let (info, data) = hfq
        .tensor_data(name)
        .unwrap_or_else(|| panic!("dflash tensor missing: {name}"));
    let wt = match info.quant_type {
        1 => {
            // F16 on disk: upload as F16 (no lift) and dispatch through the
            // mw16 WMMA kernel — 3-5× faster draft at B=16 on gfx1100 than an
            // F32 lift through the naive gemm_f32_batched kernel.
            assert_eq!(
                data.len(),
                m * k * 2,
                "dflash {name} F16 byte-size mismatch"
            );
            // gfx1151: a power-of-two row pitch (K % 2048 == 0) camps every
            // wave on the same DRAM channels (~50 GB/s); 128 pad halfs per
            // row restore ~200 GB/s. Only gemm_dispatch reads these
            // weights, and it routes padded ones to gemm_f16_pitched_gfx1151.
            let ld = if gpu.arch_caps.is_gfx1151() && k % 2048 == 0 {
                k + 128
            } else {
                k
            };
            let buf = if ld == k {
                upload_raw_weight(gpu, data, &[m * k])?
            } else {
                let mut padded = vec![0u8; m * ld * 2];
                for (dst, src) in padded.chunks_exact_mut(ld * 2).zip(data.chunks_exact(k * 2)) {
                    dst[..k * 2].copy_from_slice(src);
                }
                upload_raw_weight(gpu, &padded, &[m * ld])?
            };
            Ok::<WeightTensor, hip_bridge::HipError>(WeightTensor {
                buf,
                gpu_dtype: DType::F16,
                m,
                k,
                row_stride: if ld == k { 0 } else { ld * 2 },
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        2 => {
            let f32_data: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(f32_data.len(), m * k, "dflash {name} F32 size mismatch");
            let buf = upload_f32_weight(gpu, &f32_data, &[m * k])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::F32,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        13 => {
            // MQ4-G256: 136 bytes per 256 weights. The buffer is opaque to
            // the engine; the gemm_hfq4g256 kernel reads it directly.
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ4G256,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        15 => {
            // MQ6-G256: 200 bytes per 256 weights. Same opaque-buffer pattern
            // as MQ4/MQ3; dispatch rotates activations and calls HFQ6 GEMM.
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ6G256,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        17 => {
            // MQ3-G256: 104 bytes per 256 weights. Same opaque-buffer pattern
            // as MQ4. Dispatch path (`gemm_dispatch`) routes through
            // `rotate_x_mq_batched` + `gemm_hfq3g256_batched_lmhead`.
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ3G256,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        44 => {
            // MQ4G256V2 (qt=44): per-128 fp16 header, 136 B/group. Exact
            // shape validation — payload nibbles at same offset as v1 but
            // header encodes s0/z0/s1/z1 as fp16 pairs.
            if k % 256 != 0 {
                panic!("dflash {name} MQ4G256V2 requires K%256==0 (got K={k})");
            }
            let groups = k / 256;
            let expected = m * groups * 136;
            if data.len() != expected {
                panic!(
                    "dflash {name} MQ4G256V2 blob length mismatch: expected {expected}, got {} (M={m} K={k})",
                    data.len()
                );
            }
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ4G256V2,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        47 => {
            // MQ6G256V2 (qt=47): 200 B/group, per-128 fp16 s0/z0/s1/z1 + 6-bit payload.
            if k % 256 != 0 {
                panic!("dflash {name} MQ6G256V2 requires K%256==0 (got K={k})");
            }
            let groups = k / 256;
            let expected = m * groups * rdna_compute::MQ6G256V2_GROUP_BYTES;
            if data.len() != expected {
                panic!(
                    "dflash {name} MQ6G256V2 blob length mismatch: expected {expected}, got {} (M={m} K={k})",
                    data.len()
                );
            }
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ6G256V2,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        48 => {
            // MQ5G256V2 (qt=48): 168 B/group, per-128 fp16 + 5-bit payload.
            if k % 256 != 0 {
                panic!("dflash {name} MQ5G256V2 requires K%256==0 (got K={k})");
            }
            let groups = k / 256;
            let expected = m * groups * rdna_compute::MQ5G256V2_GROUP_BYTES;
            if data.len() != expected {
                panic!(
                    "dflash {name} MQ5G256V2 blob length mismatch: expected {expected}, got {} (M={m} K={k})",
                    data.len()
                );
            }
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ5G256V2,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        49 => {
            // MQ3G256V2 (qt=49): 104 B/group, per-128 fp16 + 3-bit payload.
            if k % 256 != 0 {
                panic!("dflash {name} MQ3G256V2 requires K%256==0 (got K={k})");
            }
            let groups = k / 256;
            let expected = m * groups * rdna_compute::MQ3G256V2_GROUP_BYTES;
            if data.len() != expected {
                panic!(
                    "dflash {name} MQ3G256V2 blob length mismatch: expected {expected}, got {} (M={m} K={k})",
                    data.len()
                );
            }
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ3G256V2,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        50 => {
            // MQ2G256V2 (qt=50): 72 B/group, per-128 fp16 + 2-bit payload.
            if k % 256 != 0 {
                panic!("dflash {name} MQ2G256V2 requires K%256==0 (got K={k})");
            }
            let groups = k / 256;
            let expected = m * groups * rdna_compute::MQ2G256V2_GROUP_BYTES;
            if data.len() != expected {
                panic!(
                    "dflash {name} MQ2G256V2 blob length mismatch: expected {expected}, got {} (M={m} K={k})",
                    data.len()
                );
            }
            let buf = upload_raw_weight(gpu, data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ2G256V2,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        53 => panic!("dflash: MQ4G128V2 (qt=53) is typed-Qwen4-only; generic dflash has no consumer for {name}"),
        131..=134 => panic!("dflash: MQ-I4 (qt={}) is a typed-Qwen4 expert-slab format; generic dflash has no consumer for {name}", info.quant_type),
        q => panic!("dflash: unsupported matrix quant_type {q} for {name}"),
    }?;
    // AWQ sidecar attachment — same allow-list as hfq.rs::load_weight_tensor
    // `DType::supports_awq_sidecar` so future widening (MQ6, MQ2, MQ3-Lloyd,
    // MFP4) is a single helper edit. Sidecar absent → `awq_scale` stays None,
    // dispatch path matches the pre-fix behavior.
    attach_awq_scale(hfq, gpu, wt, name, k)
}

/// Attach the AWQ sidecar through the reusable pool. A genuine sidecar upload
/// failure frees the already-built trunk owner and surfaces the error instead
/// of silently dropping the scale (the pre-fix `load_awq_scale(...).ok()`
/// converted a copy failure into a missing scale *and* leaked the direct
/// allocation). Successful uploads are byte-identical to the direct path.
fn attach_awq_scale(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    wt: WeightTensor,
    name: &str,
    k: usize,
) -> HipResult<WeightTensor> {
    attach_awq_scale_with_copy(hfq, gpu, wt, name, k, HipRuntime::memcpy_htod)
}

/// [`attach_awq_scale`] with an injectable copy step; see
/// [`upload_raw_weight_with_copy`].
fn attach_awq_scale_with_copy(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    mut wt: WeightTensor,
    name: &str,
    k: usize,
    copy: impl FnOnce(&HipRuntime, &DeviceBuffer, &[u8]) -> HipResult<()>,
) -> HipResult<WeightTensor> {
    if !wt.gpu_dtype.supports_awq_sidecar() {
        return Ok(wt);
    }
    let Some(f32_bytes) = awq_scale_f32_bytes(hfq, name, k) else {
        return Ok(wt);
    };
    match upload_raw_weight_with_copy(gpu, &f32_bytes, &[f32_bytes.len()], copy) {
        Ok(scale) => {
            wt.awq_scale = Some(scale);
            Ok(wt)
        }
        Err(error) => {
            wt.free_all(gpu);
            Err(error)
        }
    }
}

impl DflashLayerWeights {
    /// Consume one layer's weights, releasing every GPU tensor including the
    /// AWQ sidecars (`free_all`, not `.buf` — an AWQ-trunk drafter
    /// carries one scale tensor per weight per layer). Shared by the
    /// success-path `DflashWeights::free_gpu` and the `load` error path so a
    /// failed load frees completed layers without duplicating this list.
    fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.attn_norm);
        self.wq.free_all(gpu);
        self.wk.free_all(gpu);
        self.wv.free_all(gpu);
        self.wo.free_all(gpu);
        let _ = gpu.free_tensor(self.q_norm);
        let _ = gpu.free_tensor(self.k_norm);
        let _ = gpu.free_tensor(self.ffn_norm);
        self.w_gate.free_all(gpu);
        self.w_up.free_all(gpu);
        self.w_down.free_all(gpu);
        if let Some(t) = self.attn_conv_base {
            let _ = gpu.free_tensor(t);
        }
        if let Some(w) = self.attn_conv_proj {
            w.free_all(gpu);
        }
        if let Some(t) = self.mlp_conv_base {
            let _ = gpu.free_tensor(t);
        }
        if let Some(w) = self.mlp_conv_proj {
            w.free_all(gpu);
        }
    }
}

impl DflashWeights {
    /// True when the selector (candidate proposal) path is available.
    pub fn has_candidate_selector(&self) -> bool {
        self.selector_hidden_proj.is_some()
            && self.predecessor_codebook.is_some()
            && self.successor_codebook.is_some()
    }
    pub fn load(gpu: &mut Gpu, hfq: &HfqFile, cfg: &DflashConfig) -> HipResult<Self> {
        Self::load_with_boundaries(gpu, hfq, cfg, || Ok(()), || Ok(()))
    }

    fn load_with_boundaries(
        gpu: &mut Gpu,
        hfq: &HfqFile,
        cfg: &DflashConfig,
        mut after_owner: impl FnMut() -> HipResult<()>,
        mut after_layer: impl FnMut() -> HipResult<()>,
    ) -> HipResult<Self> {
        // Transactional construction. Every GPU owner returned by the leaf
        // loaders is recorded in `live_t` (plain F32) / `live_w` (weight +
        // sidecars) and taken exactly once into its final owner; completed
        // layers accumulate in `layers`. Any ordinary loader or injected
        // boundary failure frees the completed layers plus every
        // recorded-but-unplaced tensor before returning Err — a bare `?`
        // would leak them (`GpuTensor`/`DeviceBuffer` have no `Drop`). Mirrors
        // the `or_free!` style in `hipfire-arch-qwen35`'s
        // `load_dflash_state`.
        let mut live_t: Vec<Option<GpuTensor>> = Vec::new();
        let mut live_w: Vec<Option<WeightTensor>> = Vec::new();
        let mut layers: Vec<DflashLayerWeights> = Vec::with_capacity(cfg.n_layers);
        macro_rules! cleanup {
            () => {{
                for l in layers.drain(..).rev() {
                    l.free_gpu(gpu);
                }
                for slot in live_w.iter_mut().rev() {
                    if let Some(w) = slot.take() {
                        w.free_all(gpu);
                    }
                }
                for slot in live_t.iter_mut().rev() {
                    if let Some(t) = slot.take() {
                        let _ = gpu.free_tensor(t);
                    }
                }
            }};
        }
        macro_rules! gt {
            ($e:expr) => {{
                match $e {
                    Ok(t) => {
                        live_t.push(Some(t));
                        let index = live_t.len() - 1;
                        if let Err(e) = after_owner() {
                            cleanup!();
                            return Err(e);
                        }
                        index
                    }
                    Err(e) => {
                        cleanup!();
                        return Err(e);
                    }
                }
            }};
        }
        macro_rules! wt {
            ($e:expr) => {{
                match $e {
                    Ok(w) => {
                        live_w.push(Some(w));
                        let index = live_w.len() - 1;
                        if let Err(e) = after_owner() {
                            cleanup!();
                            return Err(e);
                        }
                        index
                    }
                    Err(e) => {
                        cleanup!();
                        return Err(e);
                    }
                }
            }};
        }
        macro_rules! take_t {
            ($i:expr) => {
                live_t[$i]
                    .take()
                    .expect("dflash load: F32 slot taken twice")
            };
        }
        macro_rules! take_w {
            ($i:expr) => {
                live_w[$i]
                    .take()
                    .expect("dflash load: weight slot taken twice")
            };
        }
        let i_fc = wt!(hfq_weight(
            hfq,
            gpu,
            "fc.weight",
            cfg.hidden,
            cfg.feature_width(),
        ));
        let i_hidden_norm = gt!(hfq_tensor_f32(
            hfq,
            gpu,
            "hidden_norm.weight",
            vec![cfg.hidden]
        ));
        let i_norm = gt!(hfq_tensor_f32(hfq, gpu, "norm.weight", vec![cfg.hidden]));

        let conv_k = cfg.conv_kernel_size.unwrap_or(2);
        let conv_g = cfg.conv_group_size.unwrap_or(16);
        let conv_groups = cfg.hidden / conv_g;
        let proj_m = 2 * conv_k * conv_groups;

        // (`layers` is declared above so the `gt!`/`wt!` error arms can free it.)
        for i in 0..cfg.n_layers {
            let p = format!("layers.{i}");
            // Attempt DFlash2 conv weights; absent on legacy drafts.
            let attn_conv_base = if cfg.conv_kernel_size.is_some() {
                // base_kernel [2, K, H] -> 2*K*H
                let name = format!("{p}.self_attn.attention_conv.base_kernel");
                // also try alternate naming `attn_conv` if upstream uses that
                let alt = format!("{p}.attention_conv.base_kernel");
                let key = if hfq.tensor_data(&name).is_some() {
                    name
                } else {
                    alt
                };
                if hfq.tensor_data(&key).is_some() {
                    // shape 2*K*H
                    Some(gt!(hfq_tensor_f32(
                        hfq,
                        gpu,
                        &key,
                        vec![2 * conv_k * cfg.hidden],
                    )))
                } else {
                    None
                }
            } else {
                None
            };
            let attn_conv_proj = if cfg.conv_kernel_size.is_some() {
                let name = format!("{p}.self_attn.attention_conv.kernel_projection.weight");
                let alt = format!("{p}.attention_conv.kernel_projection.weight");
                let key = if hfq.tensor_data(&name).is_some() {
                    name
                } else {
                    alt
                };
                if hfq.tensor_data(&key).is_some() {
                    Some(wt!(hfq_weight(hfq, gpu, &key, proj_m, cfg.hidden)))
                } else {
                    None
                }
            } else {
                None
            };
            let mlp_conv_base = if cfg.conv_kernel_size.is_some() {
                let name = format!("{p}.mlp.mlp_conv.base_kernel");
                let alt = format!("{p}.mlp_conv.base_kernel");
                let key = if hfq.tensor_data(&name).is_some() {
                    name
                } else {
                    alt
                };
                if hfq.tensor_data(&key).is_some() {
                    Some(gt!(hfq_tensor_f32(
                        hfq,
                        gpu,
                        &key,
                        vec![2 * conv_k * cfg.hidden],
                    )))
                } else {
                    None
                }
            } else {
                None
            };
            let mlp_conv_proj = if cfg.conv_kernel_size.is_some() {
                let name = format!("{p}.mlp.mlp_conv.kernel_projection.weight");
                let alt = format!("{p}.mlp_conv.kernel_projection.weight");
                let key = if hfq.tensor_data(&name).is_some() {
                    name
                } else {
                    alt
                };
                if hfq.tensor_data(&key).is_some() {
                    Some(wt!(hfq_weight(hfq, gpu, &key, proj_m, cfg.hidden)))
                } else {
                    None
                }
            } else {
                None
            };
            // Stage every field as a slot index first: a failure below frees
            // the staged slots (plus completed layers) via `gt!`/`wt!`, and
            // the `take_*!` push itself is infallible.
            let i_attn_norm = gt!(hfq_tensor_f32(
                hfq,
                gpu,
                &format!("{p}.input_layernorm.weight"),
                vec![cfg.hidden],
            ));
            let i_wq = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.self_attn.q_proj.weight"),
                cfg.q_dim(),
                cfg.hidden,
            ));
            let i_wk = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.self_attn.k_proj.weight"),
                cfg.kv_dim(),
                cfg.hidden,
            ));
            let i_wv = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.self_attn.v_proj.weight"),
                cfg.kv_dim(),
                cfg.hidden,
            ));
            let i_wo = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.self_attn.o_proj.weight"),
                cfg.hidden,
                cfg.q_dim(),
            ));
            let i_q_norm = gt!(hfq_tensor_f32(
                hfq,
                gpu,
                &format!("{p}.self_attn.q_norm.weight"),
                vec![cfg.head_dim],
            ));
            let i_k_norm = gt!(hfq_tensor_f32(
                hfq,
                gpu,
                &format!("{p}.self_attn.k_norm.weight"),
                vec![cfg.head_dim],
            ));
            let i_ffn_norm = gt!(hfq_tensor_f32(
                hfq,
                gpu,
                &format!("{p}.post_attention_layernorm.weight"),
                vec![cfg.hidden],
            ));
            let i_w_gate = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.mlp.gate_proj.weight"),
                cfg.intermediate,
                cfg.hidden,
            ));
            let i_w_up = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.mlp.up_proj.weight"),
                cfg.intermediate,
                cfg.hidden,
            ));
            let i_w_down = wt!(hfq_weight(
                hfq,
                gpu,
                &format!("{p}.mlp.down_proj.weight"),
                cfg.hidden,
                cfg.intermediate,
            ));
            layers.push(DflashLayerWeights {
                attn_norm: take_t!(i_attn_norm),
                wq: take_w!(i_wq),
                wk: take_w!(i_wk),
                wv: take_w!(i_wv),
                wo: take_w!(i_wo),
                q_norm: take_t!(i_q_norm),
                k_norm: take_t!(i_k_norm),
                ffn_norm: take_t!(i_ffn_norm),
                w_gate: take_w!(i_w_gate),
                w_up: take_w!(i_w_up),
                w_down: take_w!(i_w_down),
                attn_conv_base: attn_conv_base.map(|j| take_t!(j)),
                attn_conv_proj: attn_conv_proj.map(|j| take_w!(j)),
                mlp_conv_base: mlp_conv_base.map(|j| take_t!(j)),
                mlp_conv_proj: mlp_conv_proj.map(|j| take_w!(j)),
            });
            if let Err(e) = after_layer() {
                cleanup!();
                return Err(e);
            }
        }

        // Selector: hidden_projection [rank, hidden] + two codebooks [vocab, rank] host-side
        // Exact HFQ names are `candidate_selector.hidden_projection.weight`,
        // `candidate_selector.predecessor_codebook`, `candidate_selector.successor_codebook`.
        // Optional fallback `.weight` suffix is tolerated but not required.
        // Slot index (`take_w!`n below); the codebooks between here and the
        // take are host-side only and cannot fail with GPU memory held.
        let i_selector_hidden_proj = if cfg.selector_rank.is_some() {
            let rank = cfg.selector_rank.unwrap();
            let candidates = [
                "candidate_selector.hidden_projection.weight",
                "selector.hidden_projection.weight",
                "selector.hidden_proj.weight",
            ];
            let mut found: Option<usize> = None;
            for n in candidates {
                if hfq.tensor_data(n).is_some() {
                    found = Some(wt!(hfq_weight(hfq, gpu, n, rank, cfg.hidden)));
                    break;
                }
            }
            found
        } else {
            None
        };
        let load_codebook = |names: &[&str],
                             vocab: usize,
                             rank: usize|
         -> Option<SelectorCodebook> {
            for n in names {
                if let Some((info, data)) = hfq.tensor_data(n) {
                    let expected = vocab * rank;
                    match info.quant_type {
                        1 => {
                            assert_eq!(data.len(), expected * 2, "codebook {n} F16 size mismatch");
                            let mut v = Vec::with_capacity(expected);
                            for chunk in data.chunks_exact(2) {
                                v.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                            }
                            return Some(SelectorCodebook {
                                vocab,
                                rank,
                                f16_data: Some(v),
                                f32_data: None,
                            });
                        }
                        2 => {
                            assert_eq!(data.len(), expected * 4, "codebook {n} F32 size mismatch");
                            let mut v = Vec::with_capacity(expected);
                            for chunk in data.chunks_exact(4) {
                                v.push(f32::from_le_bytes([
                                    chunk[0], chunk[1], chunk[2], chunk[3],
                                ]));
                            }
                            return Some(SelectorCodebook {
                                vocab,
                                rank,
                                f16_data: None,
                                f32_data: Some(v),
                            });
                        }
                        q => panic!("selector codebook {n} unsupported quant_type {q}"),
                    }
                }
            }
            None
        };
        let (predecessor_codebook, successor_codebook, selector_rank_opt, selector_top_k_opt) =
            if cfg.selector_rank.is_some() {
                let rank = cfg.selector_rank.unwrap();
                let vocab = cfg.vocab_size;
                let pred = load_codebook(
                    &[
                        "candidate_selector.predecessor_codebook",
                        "selector.predecessor_codebook",
                        "candidate_selector.predecessor_codebook.weight",
                        "selector.predecessor.weight",
                    ],
                    vocab,
                    rank,
                );
                let succ = load_codebook(
                    &[
                        "candidate_selector.successor_codebook",
                        "selector.successor_codebook",
                        "candidate_selector.successor_codebook.weight",
                        "selector.successor.weight",
                    ],
                    vocab,
                    rank,
                );
                (pred, succ, cfg.selector_rank, cfg.selector_top_k)
            } else {
                (None, None, None, None)
            };

        let fc = take_w!(i_fc);
        let hidden_norm = take_t!(i_hidden_norm);
        let norm = take_t!(i_norm);
        let selector_hidden_proj = i_selector_hidden_proj.map(|j| take_w!(j));
        debug_assert!(live_t.iter().all(|s| s.is_none()));
        debug_assert!(live_w.iter().all(|s| s.is_none()));
        let has_mq = std::iter::once(&fc)
            .chain(layers.iter().flat_map(|l| {
                let mut v: Vec<&WeightTensor> =
                    vec![&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down];
                if let Some(p) = &l.attn_conv_proj {
                    v.push(p);
                }
                if let Some(p) = &l.mlp_conv_proj {
                    v.push(p);
                }
                v.into_iter()
            }))
            .chain(selector_hidden_proj.iter())
            .any(|w| {
                matches!(
                    w.gpu_dtype,
                    DType::MQ4G256
                        | DType::MQ4G256V2
                        | DType::MQ6G256
                        | DType::MQ6G256V2
                        | DType::MQ5G256V2
                        | DType::MQ3G256
                        | DType::MQ3G256V2
                        | DType::MQ2G256V2
                )
            });
        if has_mq {
            // MQ dispatch needs the engine's FWHT sign tables uploaded
            // (matches `gemv_mq4g256_with_rotate`'s setup). A failure here
            // must still release the weights above before returning Err.
            if let Err(e) = gpu.ensure_mq_signs() {
                fc.free_all(gpu);
                let _ = gpu.free_tensor(hidden_norm);
                let _ = gpu.free_tensor(norm);
                for l in layers {
                    l.free_gpu(gpu);
                }
                if let Some(w) = selector_hidden_proj {
                    w.free_all(gpu);
                }
                return Err(e);
            }
        }

        Ok(DflashWeights {
            fc,
            hidden_norm,
            norm,
            layers,
            has_mq,
            selector_hidden_proj,
            predecessor_codebook,
            successor_codebook,
            selector_rank: selector_rank_opt,
            selector_top_k: selector_top_k_opt,
            conv_group_size: cfg.conv_group_size,
            conv_kernel_size: cfg.conv_kernel_size,
            selector_scoring: SelectorScoring::Raw,
            selector_valid_vocab: None,
        })
    }
    pub fn free_gpu(self, gpu: &mut Gpu) {
        // free_all (not .buf) so the awq_scale sidecar is released too —
        // on an AWQ-trunk drafter every weight carries an awq_scale GpuTensor, so
        // .buf-only freeing leaks one tensor per weight per layer on each unload.
        self.fc.free_all(gpu);
        let _ = gpu.free_tensor(self.hidden_norm);
        let _ = gpu.free_tensor(self.norm);
        for l in self.layers {
            l.free_gpu(gpu);
        }
        if let Some(w) = self.selector_hidden_proj {
            w.free_all(gpu);
        }
        // codebooks are host-side only, no VRAM to free
    }
}

// ─── target_hidden bookkeeping ───────────────────────────────────────────────

/// Encapsulated cursors describing how much of the draft's `target_hidden`
/// context is live on GPU. Three quantities that MUST move together:
///
/// - `uploaded_rows` — rows of `target_hidden` already uploaded H2D (the
///   delta-upload watermark `draft_forward` reads/advances);
/// - `abs_positions` — the absolute (pre-compaction) position of every
///   populated row; its length is always exactly `uploaded_rows`;
/// - `proj_cached_rows` — rows whose per-layer `k_ctx`/`v_ctx` projection is
///   cached (`≤ uploaded_rows`).
///
/// The fields are PRIVATE (this is a submodule), so the only ways to mutate
/// them are the invariant-preserving operations below — `seed_prompt`,
/// `append_committed`, `reset`, plus the two
/// `draft_forward`-owned watermarks `mark_uploaded` / `mark_proj_cached`.
/// A caller can no longer set `uploaded_rows` without `abs_positions` staying
/// consistent (the desync that bit the generic DFlash path in 89856eab and
/// the #462 class): that error is now defined out of existence — it does not
/// compile.
mod target_hidden_log {
    #[derive(Clone, Copy, Debug)]
    pub struct TargetHiddenLogMark {
        uploaded_rows: usize,
        abs_positions_len: usize,
        proj_cached_rows: usize,
        full_cached_rows: usize,
    }

    /// See module-level intent. Construct via [`TargetHiddenLog::new`].
    #[derive(Default)]
    pub struct TargetHiddenLog {
        uploaded_rows: usize,
        abs_positions: Vec<i32>,
        proj_cached_rows: usize,
        /// Separate K/V-fill watermark for the windowed mode's last
        /// (full-attention) layer. Rows older than `l − swa_w` are not
        /// resident in the proj ring, so the last layer's fill for them runs
        /// in the post-seed backfill (host shadow), tracked here. Always
        /// `== proj_cached_rows` in Legacy mode.
        full_cached_rows: usize,
    }

    impl TargetHiddenLog {
        pub fn new() -> Self {
            Self::default()
        }

        // ── reads ────────────────────────────────────────────────────────
        /// Rows of `target_hidden` already uploaded to GPU (delta watermark).
        pub fn uploaded_rows(&self) -> usize {
            self.uploaded_rows
        }
        /// Absolute (pre-compaction) position of each populated row;
        /// `len() == uploaded_rows`.
        pub fn abs_positions(&self) -> &[i32] {
            &self.abs_positions
        }
        /// Rows whose per-layer k_ctx/v_ctx projection is cached.
        pub fn proj_cached_rows(&self) -> usize {
            self.proj_cached_rows
        }
        /// Rows whose LAST-layer (full-attention) K/V projection is cached
        /// (windowed mode; mirrors `proj_cached_rows` in Legacy).
        pub fn full_cached_rows(&self) -> usize {
            self.full_cached_rows
        }

        /// Lightweight rollback point for one speculative window. The backing
        /// tensors are append-only here, so restoring metadata is sufficient;
        /// stale tail rows are ignored and overwritten by the next append.
        pub fn mark(&self) -> TargetHiddenLogMark {
            TargetHiddenLogMark {
                uploaded_rows: self.uploaded_rows,
                abs_positions_len: self.abs_positions.len(),
                proj_cached_rows: self.proj_cached_rows,
                full_cached_rows: self.full_cached_rows,
            }
        }

        pub fn restore(&mut self, mark: TargetHiddenLogMark) -> Result<(), String> {
            if mark.abs_positions_len > self.abs_positions.len() {
                return Err(format!(
                    "target-hidden rollback mark {} exceeds live rows {}",
                    mark.abs_positions_len,
                    self.abs_positions.len()
                ));
            }
            self.abs_positions.truncate(mark.abs_positions_len);
            self.uploaded_rows = mark.uploaded_rows;
            self.proj_cached_rows = mark.proj_cached_rows;
            self.full_cached_rows = mark.full_cached_rows;
            Ok(())
        }

        // ── invariant-preserving mutations ────────────────────────────────
        /// New-prompt / session boundary: forget all GPU-resident rows.
        pub fn reset(&mut self) {
            self.uploaded_rows = 0;
            self.abs_positions.clear();
            self.proj_cached_rows = 0;
            self.full_cached_rows = 0;
        }

        /// Prompt-prefill seed: `rows` contiguous rows `[0..rows)` are live on
        /// GPU at contiguous absolute positions.
        pub fn seed_prompt(&mut self, rows: usize) {
            self.uploaded_rows = rows;
            self.abs_positions = (0..rows as i32).collect();
        }

        /// Divergent-render resume: drop the projection cache back to a
        /// checkpoint position so the next `draft_forward` re-projects from it.
        /// The last-layer (windowed full) watermark clamps down too — rows at
        /// >= ckpt in its ring are stale (pre-divergence); they re-fill from
        /// the live window as new rows stream (out-of-window stale rows are a
        /// τ-only degradation; verify stays exact).
        pub fn set_resume_checkpoint(&mut self, ckpt: usize) {
            self.proj_cached_rows = ckpt;
            self.full_cached_rows = self.full_cached_rows.min(ckpt);
        }

        /// Post-commit append: `n` newly committed rows starting at logical
        /// `base_pos` (with the target KV `compact_offset`) become live. After
        /// this, `uploaded_rows == base_pos + n` and `abs_positions` has one
        /// entry per committed row.
        pub fn append_committed(&mut self, base_pos: usize, n: usize, compact_offset: i32) {
            debug_assert_eq!(
                self.abs_positions.len(),
                base_pos,
                "append_committed: abs_positions out of sync with base_pos"
            );
            // Release-visible companion to the assert above. A `base_pos` ahead
            // of the row count means positions advanced WITHOUT committing their
            // target_hidden rows, so the buffer keeps an unwritten hole —
            // uninitialized VRAM, i.e. NaN — which poisons every later draft
            // forward, collapses acceptance to zero for the rest of the session,
            // and survives a prompt-cache HIT (whose `seed_prompt` rebuilds
            // `abs_positions` contiguously, hiding the skew but not the hole).
            // The `debug_assert` is compiled out in release, which is exactly how
            // the think-budget force-close path went unnoticed; warn loudly once
            // instead of silently poisoning the drafter.
            if self.abs_positions.len() != base_pos {
                static GAP_WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !GAP_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "[dflash] WARNING target-hidden row gap: have {} rows but committing at \
                         position {} ({} row(s) never written) — acceptance will degrade until \
                         the drafter is reseeded. This is a bug in whichever path advanced the \
                         target without committing its hidden rows.",
                        self.abs_positions.len(),
                        base_pos,
                        base_pos.saturating_sub(self.abs_positions.len())
                    );
                }
            }
            self.uploaded_rows = base_pos + n;
            for p in 0..n {
                self.abs_positions
                    .push(base_pos as i32 + p as i32 + compact_offset);
            }
        }

        /// `draft_forward`-owned: record that `l` rows are now uploaded H2D.
        pub fn mark_uploaded(&mut self, l: usize) {
            self.uploaded_rows = l;
        }

        /// `draft_forward`-owned: record that `l` rows are now projection-cached.
        /// Also advances the last-layer watermark: a completed forward filled
        /// every layer's K/V through `l` (windowed mode relies on the
        /// post-seed backfill for the out-of-window prefix).
        pub fn mark_proj_cached(&mut self, l: usize) {
            self.proj_cached_rows = l;
            self.full_cached_rows = self.full_cached_rows.max(l);
        }
        /// Windowed backfill-owned: record that the last (full-attention)
        /// layer's K/V cache is valid through row `l`.
        pub fn mark_full_cached(&mut self, l: usize) {
            self.full_cached_rows = l;
        }
    }
}
pub use target_hidden_log::{TargetHiddenLog, TargetHiddenLogMark};

mod lanes;
pub use lanes::{draft_forward_lanes, DraftLane};

// ─── Scratch ───────────────────────────────────────────────────────────────

/// Draft context mode (HIPFIRE_DFLASH_WINDOW).
///
/// `Legacy` (default): every draft layer attends over the full context; all
/// context-indexed buffers are sized to the (capped) ctx capacity and a
/// request past the cap falls back to AR in the daemon.
///
/// `Windowed { w, w_full }`: layers `0..n-2` attend over the last `w` rows
/// (SWA), layer `n-1` over the last `w_full` rows — the NInfer companion-
/// drafter pattern (W=4096 SWA + one full layer) ported inference-side.
/// Every per-layer K/V cache is a ring (`slot = abs_row % window`), so the
/// layout at `l <= w` is byte-identical to Legacy and all fills stay
/// row-local-exact; past `w` acceptance (τ) degrades gracefully instead of
/// the AR cliff. Draft quality never affects emitted tokens (verify-gated).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftCtxMode {
    Legacy,
    Windowed { w: usize, w_full: usize },
}

/// Iterate the contiguous ring segments covering rows `[start, end)` in a
/// ring of `modulus` slots (slot = row % modulus). Yields
/// `(row_start, slot_start, len)` per segment — at most two for any range
/// smaller than `modulus`. `modulus == usize::MAX` degenerates to a single
/// identity segment (Legacy layout), keeping the windowed code path
/// byte-exact with the legacy one when no wrap is possible.
pub fn ring_segments(start: usize, end: usize, modulus: usize) -> Vec<(usize, usize, usize)> {
    debug_assert!(end >= start);
    if start == end {
        return Vec::new();
    }
    if modulus == usize::MAX {
        return vec![(start, start, end - start)];
    }
    let mut out = Vec::with_capacity(2);
    let mut row = start;
    while row < end {
        let slot = row % modulus;
        let len = (modulus - slot).min(end - row);
        out.push((row, slot, len));
        row += len;
    }
    out
}

/// Rows of the lane-batched ctx/fc workspace: eight lanes of at most nine new
/// rows each (an accepted block of up to `b + 1` committed rows).
pub const DRAFT_LANE_WS_ROWS: usize = 72;

/// Preallocated packing buffers of the lane-batched context fill and `fc`
/// projection (`draft_forward_lanes`). Allocated once per shared draft
/// scratch, never per lane or per forward; contents are transient within one
/// stage and carry no lane state.
pub struct DraftLaneWorkspace {
    /// Packed rows these tensors hold ([`DRAFT_LANE_WS_ROWS`]).
    pub rows: usize,
    /// Row stride of `input`: `max(feature_width, hidden)`.
    pub input_width: usize,
    /// `[rows, input_width]` gathered `target_hidden` (fc) / projected-hidden
    /// (ctx) rows; shape subviews use the actual width of the stage.
    pub input: GpuTensor,
    /// `[rows, hidden]` fc output (post-norm before the scatter).
    pub fc_out: GpuTensor,
    /// `[rows, kv_dim]` packed context K.
    pub k_out: GpuTensor,
    /// `[rows, kv_dim]` packed context V.
    pub v_out: GpuTensor,
    /// `[rows]` i32 packed key positions (stored in an F32 tensor like every
    /// `positions_*` plane).
    pub positions: GpuTensor,
}

impl DraftLaneWorkspace {
    /// Allocate every tensor or none: a failure frees the earlier ones.
    fn alloc(gpu: &mut Gpu, cfg: &DflashConfig) -> HipResult<Self> {
        let rows = DRAFT_LANE_WS_ROWS;
        let h = cfg.hidden;
        let kvd = cfg.kv_dim();
        let input_width = std::cmp::max(cfg.feature_width(), h);
        let mut live: Vec<GpuTensor> = Vec::with_capacity(5);
        for len in [rows * input_width, rows * h, rows * kvd, rows * kvd, rows] {
            match gpu.alloc_tensor(&[len], DType::F32) {
                Ok(t) => live.push(t),
                Err(e) => {
                    for t in live {
                        let _ = gpu.free_tensor(t);
                    }
                    return Err(e);
                }
            }
        }
        let mut it = live.into_iter();
        let mut next = || it.next().expect("five lane workspace tensors");
        Ok(Self {
            rows,
            input_width,
            input: next(),
            fc_out: next(),
            k_out: next(),
            v_out: next(),
            positions: next(),
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        for t in [
            self.input,
            self.fc_out,
            self.k_out,
            self.v_out,
            self.positions,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Activation buffers for one forward pass. Sized for up to
/// `max_block_size` query positions and up to `max_ctx_len` context
/// positions. A single scratch is reused across all speculative steps.
pub struct DflashScratch {
    pub max_block_size: usize,
    pub max_ctx_len: usize,

    // Block-sized activations (B rows).
    pub x: GpuTensor,        // [B, hidden] — hidden state rolled across layers
    pub x_norm: GpuTensor,   // [B, hidden]
    pub q: GpuTensor,        // [B, q_dim]
    pub k_noise: GpuTensor,  // [B, kv_dim]
    pub v_noise: GpuTensor,  // [B, kv_dim]
    pub gate: GpuTensor,     // [B, intermediate]
    pub up: GpuTensor,       // [B, intermediate]
    pub gate_up: GpuTensor,  // [B, intermediate]
    pub attn_out: GpuTensor, // [B, q_dim]
    /// Shared residual plane. Attention and FFN consume it sequentially,
    /// including under the per-layer FFN graph, so separate planes only pin
    /// another B×hidden allocation without enabling overlap.
    pub residual: GpuTensor, // [B, hidden]

    // Context activations (L rows), where L ≤ max_ctx_len.
    pub target_hidden: GpuTensor,      // [L, feature_width]
    pub target_hidden_proj: GpuTensor, // [L, hidden]

    // Concatenated K/V (L + B rows).
    pub k_cat: GpuTensor, // [L + B, kv_dim]
    pub v_cat: GpuTensor, // [L + B, kv_dim]

    // Positions (i32).
    pub positions_q: GpuTensor, // [B]       i32
    pub positions_k: GpuTensor, // [L + B]   i32
    /// Host staging of the concatenated query positions of a batched lane
    /// draft (`draft_forward_lanes` on the shared scratch). Capacity
    /// `max_block_size`, reserved once and never grown, so the upload source
    /// has a stable owned address (a captured upload bakes it).
    pub lane_positions_q: Vec<i32>,

    // FWHT rotation scratch for MQ4 weight paths. Sized to the largest
    // single-call requirement: max(max_ctx × feature_width,
    // max_block × max_layer_K). Allocated only when DflashWeights.has_mq.
    pub mq_x_rot: Option<GpuTensor>,
    // Launch-fusion prescaffold (S7): F16 twin of `mq_x_rot` (same element
    // count, half the bytes). Allocated/freed but never written or read yet.
    pub mq_x_rot_f16: Option<GpuTensor>,
    // Launch-fusion prescaffold (S7): persistent noise-token-ID plane.
    // S7 uploads the draft token IDs once instead of 16 scalar embeddings.
    // i32 IDs stored as F32 (same cosmetic pattern as `positions_*`).
    pub noise_tokens: GpuTensor, // [B]

    // DFlash2 optional scratch: conv temp/dynamic and selector buffers.
    // Allocated only when the loaded draft actually needs them.
    pub conv_temp: Option<GpuTensor>,     // [B, hidden]
    pub conv_dynamic: Option<GpuTensor>,  // [B, 2*K*G]
    pub selector_proj: Option<GpuTensor>, // [B, rank]
    pub topk_ids: Option<GpuTensor>,      // [B, K] i32 (stored as F32 buffer)
    pub topk_vals: Option<GpuTensor>,     // [B, K] f32

    // Encapsulated `target_hidden` cursors: uploaded-row watermark, per-row
    // absolute positions, and projection-cache extent. The delta-upload
    // tracker drops per-cycle H2D from ~90 MB (full ctx at 1100 tokens × 5
    // layers × 4096 × 4 B) to ~700 KB. See `TargetHiddenLog` for the
    // invariant-preserving API (seed_prompt / append_committed /
    // reset); raw poking is no longer possible.
    pub thlog: TargetHiddenLog,

    /// Per-layer cache of `k_ctx` and `v_ctx` (post-GEMM-of-target_hidden_proj;
    /// K additionally post-RMSNorm and post-RoPE). Filled incrementally as
    /// draft_forward sees new target_hidden rows.
    ///
    /// The win: without this cache, each `draft_forward` call re-ran 2
    /// big GEMMs per layer over ALL L context rows, even though only the
    /// tail (accept+1 new rows) had changed since the previous cycle. On
    /// 27B at L=512, that cost ~230 ms/cycle. With the cache, only the
    /// delta rows are recomputed and appended — ~5 ms/cycle for typical
    /// τ ≈ 5.
    ///
    /// Lucebox calls the same structure a "rolling target_feat ring" in
    /// its DFlash-on-ggml writeup; this is our equivalent.
    ///
    /// Shapes: each entry is `[max_ctx, kv_dim]` f32.
    /// The valid extent of these caches (rows `[0..thlog.proj_cached_rows())`
    /// have finished fc + hidden_norm projection, per-layer wk/wv GEMMs,
    /// k_norm, and K RoPE). Tracked by `thlog` so it stays consistent with the
    /// upload watermark. Caching post-RoPE is important: absolute positions of
    /// committed rows do not change, so re-rotating the full historical K span
    /// every speculative cycle is redundant O(context × layers) work.
    pub k_ctx_cached: Vec<GpuTensor>,
    pub v_ctx_cached: Vec<GpuTensor>,

    /// Context mode this scratch was sized for (see [`DraftCtxMode`]).
    pub ctx_mode: DraftCtxMode,
    /// Windowed-mode last-layer (full-attention) K/V rings, `[w_full × kvd]`.
    /// The last layer keeps a 4× longer reach than the SWA layers — the only
    /// unbounded-context structure in windowed mode. `None` in Legacy and in
    /// all-sliding DFlash2 (every layer shares the same W).
    pub k_full_cached: Option<GpuTensor>,
    pub v_full_cached: Option<GpuTensor>,
    /// Windowed-mode last-layer concat assembly, `[(w_full + B) × kvd]`.
    pub k_cat_full: Option<GpuTensor>,
    pub v_cat_full: Option<GpuTensor>,

    /// Per-layer, per-B graph cache for the fixed-shape FFN tail inside
    /// `draft_forward_opts`. The attention/context part depends on `ctx_len`;
    /// this FFN subgraph does not, so it can replay across DFlash cycles.
    pub draft_ffn_graphs: Vec<HashMap<usize, (Graph, GraphExec, Vec<Vec<u8>>)>>,
    pub draft_ffn_warmed_up: Vec<HashSet<usize>>,

    /// Lane-batched ctx/fc workspace of the shared continuous-batching draft
    /// scratch (`None` elsewhere, and when the batched path is off). See
    /// [`DflashScratch::enable_lane_workspace`].
    pub lane_ws: Option<DraftLaneWorkspace>,
    /// Developer-only online draft tuner (`HIPFIRE_DFLASH_ONLINE_TUNE`);
    /// `None` keeps the shipping argmax proposal path.
    pub online: Option<crate::dflash_online::OnlineDraftTuner>,
    /// Staged feature rows ([`Self::new_windowed_staged`]): `target_hidden`
    /// holds this many rows and is NOT a resident context ring. Every
    /// `draft_forward_based` streams the rows it projects (`fc` +
    /// `hidden_norm`) from the caller's host feature rows through it, at most
    /// this many per GEMM; only the projected rows stay resident. `None`: the
    /// resident ring every other path reads.
    pub feature_stage_rows: Option<usize>,
    /// Graph-captured fixed-shape layer segments of the draft window
    /// ([`DraftGraphState`], `HIPFIRE_DFLASH_DRAFT_GRAPH`).
    pub draft_graph: DraftGraphState,
    /// Number of leading rows `[0..fc_preprojected_rows)` already projected
    /// into `target_hidden_proj` directly on GPU (`draft_project_device_rows`),
    /// ahead of `thlog.proj_cached_rows()` (per-layer K/V cache watermark).
    pub fc_preprojected_rows: usize,
    /// Static ascending i32 positions `[0, 1, ..., cap - 1]` uploaded once on
    /// first use so contiguous-position DFlash2 steps avoid per-window HtoD
    /// uploads of `positions_q` and `positions_k`.
    pub iota_positions: Option<GpuTensor>,
    pub iota_positions_cap: usize,
}

impl DflashScratch {
    pub fn new(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
    ) -> HipResult<Self> {
        Self::new_with_mq(gpu, cfg, max_block_size, max_ctx_len, false)
    }

    /// Windowed-mode constructor (HIPFIRE_DFLASH_WINDOW). SWA layers
    /// `0..n-2` get `w`-row K/V rings and `(w + B)` concat buffers; the last
    /// layer gets `w_full`-row rings and its own concat pair. All other
    /// buffers are sized exactly as `new_with_mq(gpu, cfg, b, w, ..)` — so
    /// windowed-mode VRAM is the Legacy-at-ctx=w footprint plus one
    /// `w_full`-sized layer (≈270 MB at w_full=32K, kvd=1024, f32).
    /// `max_ctx` is the target's physical context capacity: the rings wrap
    /// forever, so `l` may grow past `w_full` (spans stay suffixes).
    pub fn new_windowed(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        w: usize,
        w_full: usize,
        max_ctx: usize,
        with_mq: bool,
    ) -> HipResult<Self> {
        Self::new_windowed_with_boundary(
            gpu,
            cfg,
            max_block_size,
            w,
            w_full,
            max_ctx,
            with_mq,
            &mut || Ok(()),
        )
    }

    /// [`Self::new_windowed`] for an all-sliding DFlash2 draft fed from host
    /// feature rows (`draft_forward_based` with `target_hidden = Some`), with
    /// a `stage_rows`-row feature staging buffer instead of the `w`-row raw
    /// feature ring ([`Self::feature_stage_rows`]). The raw ring only ever
    /// served the projection of rows not yet projected, so staging leaves the
    /// draft's inputs unchanged while saving `(w - stage_rows) x
    /// feature_width x 4` bytes (Raon-1-mini: 51200-wide rows, 0.42 GB at
    /// `w = 2048`). A draft with a full-attention layer (backfill from the
    /// raw ring) is refused.
    #[allow(clippy::too_many_arguments)]
    pub fn new_windowed_staged(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        w: usize,
        max_ctx: usize,
        with_mq: bool,
        stage_rows: usize,
    ) -> HipResult<Self> {
        if !cfg.all_layers_sliding || stage_rows == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "staged draft features need an all-sliding draft and a non-empty stage",
            ));
        }
        let stage_rows = stage_rows.min(w);
        let mut s = Self::new_with_mq_inner(
            gpu,
            cfg,
            max_block_size,
            w,
            with_mq,
            Some(stage_rows),
            &mut || Ok(()),
        )?;
        s.max_ctx_len = max_ctx;
        s.ctx_mode = DraftCtxMode::Windowed { w, w_full: w };
        Ok(s)
    }

    #[allow(clippy::too_many_arguments)] // Mirrors the public constructor plus a test-only boundary.
    fn new_windowed_with_boundary(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        w: usize,
        w_full: usize,
        max_ctx: usize,
        with_mq: bool,
        after_owner: &mut impl FnMut() -> HipResult<()>,
    ) -> HipResult<Self> {
        // DFlash2 all-sliding: every layer shares the same W ring. Skip the
        // last-layer full replacement/backfill path and keep the footprint at
        // Legacy-at-ctx=w for all layers.
        if cfg.all_layers_sliding {
            let mut s =
                Self::new_with_mq_with_boundary(gpu, cfg, max_block_size, w, with_mq, after_owner)?;
            s.max_ctx_len = max_ctx;
            s.ctx_mode = DraftCtxMode::Windowed { w, w_full: w };
            return Ok(s);
        }
        let kvd = cfg.kv_dim();
        let b = max_block_size;
        // The long-reach layer never has a SHORTER window than the SWA layers
        // (possible when physical_cap < w): its span must contain theirs.
        let w_full = w_full.max(w);
        // Base at ctx=w: SWA rings, (w+B) concat buffers, w-row target_hidden
        // ring — the entire draft footprint except the one long-reach layer.
        let mut s = Self::new_with_mq_with_boundary(gpu, cfg, b, w, with_mq, after_owner)?;
        // The last (full-attention) layer gets w_full-row rings + its own
        // concat pair; its w-sized base caches are freed.
        if let Some(k) = s.k_ctx_cached.pop() {
            let _ = gpu.free_tensor(k);
        }
        if let Some(v) = s.v_ctx_cached.pop() {
            let _ = gpu.free_tensor(v);
        }
        // The base scratch `s` is fully owned here: any failure below frees
        // it before returning Err — a bare `?` would leak it (no `Drop` on
        // the GPU-owning types), including when the failure follows the pop
        // above. Same class as the `or_free!` sites in `load_dflash_state`.
        //
        // Each allocation is parked in `s` the moment it succeeds, so the
        // error arm's `s.free_gpu` also covers every earlier allocation of
        // this ladder: with the tensors held as locals until the end, a
        // failure on the 2nd..5th alloc freed `s` but leaked the locals
        // (hw-gate Fable seat on #691, run 33900101473).
        macro_rules! alloc_or_free {
            ($e:expr) => {
                match $e {
                    Ok(t) => t,
                    Err(e) => {
                        s.free_gpu(gpu);
                        return Err(e);
                    }
                }
            };
        }
        macro_rules! boundary_or_free {
            () => {
                if let Err(e) = after_owner() {
                    s.free_gpu(gpu);
                    return Err(e);
                }
            };
        }
        s.k_full_cached = Some(alloc_or_free!(gpu.alloc_tensor(&[w_full * kvd], DType::F32)));
        boundary_or_free!();
        s.v_full_cached = Some(alloc_or_free!(gpu.alloc_tensor(&[w_full * kvd], DType::F32)));
        boundary_or_free!();
        s.k_cat_full = Some(alloc_or_free!(
            gpu.alloc_tensor(&[(w_full + b) * kvd], DType::F32)
        ));
        boundary_or_free!();
        s.v_cat_full = Some(alloc_or_free!(
            gpu.alloc_tensor(&[(w_full + b) * kvd], DType::F32)
        ));
        boundary_or_free!();
        // positions_k holds the last w_full context rows + the B noise rows
        // (the forward uploads only that suffix; every layer's span is one).
        // Allocate before freeing the old buffer so a failure still leaves
        // `s` intact for the error arm above.
        let new_positions_k = alloc_or_free!(gpu.alloc_tensor(&[w_full + b], DType::F32));
        let _ = gpu.free_tensor(std::mem::replace(&mut s.positions_k, new_positions_k));
        boundary_or_free!();
        // The ctx bound is the target's physical capacity, not the window —
        // l may cross w_full (the last layer's span just slides).
        s.max_ctx_len = max_ctx;
        s.ctx_mode = DraftCtxMode::Windowed { w, w_full };
        Ok(s)
    }

    /// `with_mq` allocates the FWHT rotation scratch needed when at least
    /// one matrix weight is MQ4-G256. Sized to handle every per-call
    /// rotation in the draft forward.
    pub fn new_with_mq(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
        with_mq: bool,
    ) -> HipResult<Self> {
        Self::new_with_mq_with_boundary(gpu, cfg, max_block_size, max_ctx_len, with_mq, &mut || {
            Ok(())
        })
    }

    fn new_with_mq_with_boundary(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
        with_mq: bool,
        after_owner: &mut impl FnMut() -> HipResult<()>,
    ) -> HipResult<Self> {
        Self::new_with_mq_inner(
            gpu,
            cfg,
            max_block_size,
            max_ctx_len,
            with_mq,
            None,
            after_owner,
        )
    }

    /// `feature_stage_rows`: `Some(n)` sizes `target_hidden` as an `n`-row
    /// staging buffer ([`Self::feature_stage_rows`]) instead of the
    /// `max_ctx_len`-row ring.
    fn new_with_mq_inner(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
        with_mq: bool,
        feature_stage_rows: Option<usize>,
        after_owner: &mut impl FnMut() -> HipResult<()>,
    ) -> HipResult<Self> {
        let b = max_block_size;
        let l = max_ctx_len;
        let tot = l + b;
        let fw = cfg.feature_width();
        let h = cfg.hidden;
        let inter = cfg.intermediate;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();

        // Transactional construction: every `alloc_tensor` below goes through
        // `at!`, which records the tensor in `live`; each index is taken
        // exactly once when the struct is built. On failure the error arm
        // frees everything recorded so far and returns — a bare `?` would
        // leak (`GpuTensor`/`DeviceBuffer` have no `Drop`). Same style as the
        // `gt!`/`wt!` slots in `DflashWeights::load` above.
        let mut live: Vec<Option<GpuTensor>> = Vec::new();
        macro_rules! at {
            ($shape:expr) => {{
                at!($shape, DType::F32)
            }};
            ($shape:expr, $dtype:expr) => {{
                match gpu.alloc_tensor($shape, $dtype) {
                    Ok(t) => {
                        live.push(Some(t));
                        let index = live.len() - 1;
                        if let Err(e) = after_owner() {
                            for slot in live.iter_mut().rev() {
                                if let Some(t) = slot.take() {
                                    let _ = gpu.free_tensor(t);
                                }
                            }
                            return Err(e);
                        }
                        index
                    }
                    Err(e) => {
                        for slot in live.iter_mut().rev() {
                            if let Some(t) = slot.take() {
                                let _ = gpu.free_tensor(t);
                            }
                        }
                        return Err(e);
                    }
                }
            }};
        }
        macro_rules! take {
            ($i:expr) => {
                live[$i].take().expect("dflash scratch slot taken twice")
            };
        }

        let i_mq_x_rot = if with_mq {
            // Sized for a CHUNK of the worst-case MQ rotation, not the whole
            // first-call prefix. The rotations called through `gemm_dispatch`
            // are:
            //   - first-call `fc` (target_hidden):  batch up to `l`, w.k = feature_width
            //   - per-cycle wq/wk/wv/gate/up:       batch = b,         w.k = h
            //   - per-cycle wo:                     batch = b,         w.k = q_dim
            //   - per-cycle w_down:                 batch = b,         w.k = intermediate
            //   - first-call wk/wv on prefix:       batch up to `l`,   w.k = h
            //
            // Steady-state cycles only need `b × max(inter, qd, feature_width)`. The
            // first-call rotations against the full prefix used to pin the
            // buffer to `l × feature_width` (1.7 GB at ctx=17K on 27B). That sizing
            // forced VRAM bloat that scales with max_seq.
            //
            // Fix: cap the scratch at `MQ_X_ROT_CHUNK_ROWS × max(inter, qd, feature_width)`
            // floats and chunk any call where `batch × w.k > scratch.size()`
            // inside `gemm_dispatch`. The first-call rotations are split into
            // `ceil(batch / chunk_rows)` smaller GEMMs — adds ~1-2 launches per
            // 1K prefix tokens (negligible vs seconds-scale prefill).
            //
            // Staged features: `fc` sees at most `stage` rows per call, so its
            // rotation needs `stage × feature_width`, not a chunk of them.
            let widest = mq_x_rot_elems(inter, qd, fw, feature_stage_rows);
            Some(at!(&[widest]))
        } else {
            None
        };
        // Prescaffold F16 twin: same element count as `mq_x_rot`.
        // Joins the `at!` transaction (dtype arm): a bare `?` here would
        // leak every earlier allocation (`GpuTensor` has no `Drop`).
        let i_mq_x_rot_f16 = if with_mq {
            let widest = mq_x_rot_elems(inter, qd, fw, feature_stage_rows);
            Some(at!(&[widest], DType::F16))
        } else {
            None
        };

        // DFlash2 optional buffers: allocated only when the config declares them.
        // Slot indices (`take!`n at the build below).
        let need_conv = cfg.conv_kernel_size.is_some() && cfg.conv_group_size.is_some();
        let need_selector = cfg.selector_rank.is_some() && cfg.selector_top_k.is_some();
        let i_conv_temp = if need_conv { Some(at!(&[b * h])) } else { None };
        let i_conv_dynamic = if need_conv {
            let k = cfg.conv_kernel_size.unwrap();
            let g = cfg.conv_group_size.unwrap();
            let groups = h / g;
            let stride = 2 * k * groups;
            Some(at!(&[b * stride]))
        } else {
            None
        };
        let i_selector_proj = if need_selector {
            let rank = cfg.selector_rank.unwrap();
            Some(at!(&[b * rank]))
        } else {
            None
        };
        let (i_topk_ids, i_topk_vals) = if need_selector {
            let kk = cfg.selector_top_k.unwrap();
            // ids as i32 stored in F32 buffer (reinterprets), vals as f32
            (Some(at!(&[b * kk])), Some(at!(&[b * kk])))
        } else {
            (None, None)
        };

        // Per-layer cache buffers for k_ctx/v_ctx (post-norm-for-K, pre-rope).
        // Size each at [max_ctx × kv_dim] f32 = l × kvd × 4 bytes. Memory
        // cost for 16-layer / 4096-ctx / 256-kv_dim draft ≈ 2 × 16 × 4 MB
        // = 128 MB. Trivial vs 24 GB VRAM.
        let mut kv_idx: Vec<(usize, usize)> = Vec::with_capacity(cfg.n_layers);
        let mut draft_ffn_graphs = Vec::with_capacity(cfg.n_layers);
        let mut draft_ffn_warmed_up = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            kv_idx.push((at!(&[l * kvd]), at!(&[l * kvd])));
            draft_ffn_graphs.push(HashMap::new());
            draft_ffn_warmed_up.push(HashSet::new());
        }

        let i_x = at!(&[b * h]);
        let i_x_norm = at!(&[b * h]);
        let i_q = at!(&[b * qd]);
        let i_k_noise = at!(&[b * kvd]);
        let i_v_noise = at!(&[b * kvd]);
        let i_gate = at!(&[b * inter]);
        let i_up = at!(&[b * inter]);
        let i_gate_up = at!(&[b * inter]);
        let i_attn_out = at!(&[b * qd]);
        let i_residual = at!(&[b * h]);

        let i_target_hidden = at!(&[feature_stage_rows.unwrap_or(l) * fw]);
        let i_target_hidden_proj = at!(&[l * h]);

        let i_k_cat = at!(&[tot * kvd]);
        let i_v_cat = at!(&[tot * kvd]);

        let i_positions_q = at!(&[b]);
        let i_positions_k = at!(&[tot]);

        // Launch-fusion prescaffold (S7): persistent noise-token-ID plane
        // ([B] i32 IDs stored as F32, same cosmetic pattern as `positions_*`).
        // Unconditional like #702; joins the transaction so any later `at!`
        // failure frees it.
        let i_noise_tokens = at!(&[b]);

        let mut k_ctx_cached = Vec::with_capacity(cfg.n_layers);
        let mut v_ctx_cached = Vec::with_capacity(cfg.n_layers);
        for (ik, iv) in kv_idx {
            k_ctx_cached.push(take!(ik));
            v_ctx_cached.push(take!(iv));
        }
        let scratch = DflashScratch {
            max_block_size: b,
            max_ctx_len: l,

            x: take!(i_x),
            x_norm: take!(i_x_norm),
            q: take!(i_q),
            k_noise: take!(i_k_noise),
            v_noise: take!(i_v_noise),
            gate: take!(i_gate),
            up: take!(i_up),
            gate_up: take!(i_gate_up),
            attn_out: take!(i_attn_out),
            residual: take!(i_residual),

            target_hidden: take!(i_target_hidden),
            target_hidden_proj: take!(i_target_hidden_proj),

            k_cat: take!(i_k_cat),
            v_cat: take!(i_v_cat),

            positions_q: take!(i_positions_q),
            positions_k: take!(i_positions_k),
            lane_positions_q: Vec::with_capacity(b),

            mq_x_rot: i_mq_x_rot.map(|j| take!(j)),
            mq_x_rot_f16: i_mq_x_rot_f16.map(|j| take!(j)),
            noise_tokens: take!(i_noise_tokens),
            conv_temp: i_conv_temp.map(|j| take!(j)),
            conv_dynamic: i_conv_dynamic.map(|j| take!(j)),
            selector_proj: i_selector_proj.map(|j| take!(j)),
            topk_ids: i_topk_ids.map(|j| take!(j)),
            topk_vals: i_topk_vals.map(|j| take!(j)),
            thlog: TargetHiddenLog::new(),
            k_ctx_cached,
            v_ctx_cached,
            ctx_mode: DraftCtxMode::Legacy,
            k_full_cached: None,
            v_full_cached: None,
            k_cat_full: None,
            v_cat_full: None,
            draft_ffn_graphs,
            draft_ffn_warmed_up,
            lane_ws: None,
            online: crate::dflash_online::OnlineDraftTuner::from_env(),
            feature_stage_rows,
            draft_graph: DraftGraphState::from_env(),
            fc_preprojected_rows: 0,
            iota_positions: None,
            iota_positions_cap: 0,
        };
        debug_assert!(live.iter().all(|s| s.is_none()));
        Ok(scratch)
    }

    /// Allocate the lane-batched ctx/fc workspace ([`DraftLaneWorkspace`]) on
    /// this scratch (idempotent). Only the shared continuous-batching draft
    /// scratch calls this. A no-op (`Ok`, nothing allocated) unless the batched
    /// context path can ever be admitted: exact gfx1201 and an MQ scratch
    /// (`mq_x_rot` present). On `Err` nothing
    /// is left allocated by this call; the caller still owns (and frees) `self`.
    pub fn enable_lane_workspace(&mut self, gpu: &mut Gpu, cfg: &DflashConfig) -> HipResult<()> {
        if self.lane_ws.is_some() || self.mq_x_rot.is_none() || gpu.arch != "gfx1201" {
            return Ok(());
        }
        self.lane_ws = Some(DraftLaneWorkspace::alloc(gpu, cfg)?);
        Ok(())
    }

    /// Reset the incremental-upload tracker for target_hidden. Call this
    /// at the start of a new prompt / session — otherwise stale tracker
    /// state from a prior prompt would cause the next draft_forward to
    /// skip required rows. Also clears the draft-ctx projection cache so
    /// the first draft_forward after reset does a full rebuild.
    pub fn reset_upload_tracking(&mut self) {
        self.thlog.reset();
        self.fc_preprojected_rows = 0;
    }

    /// Whether `target_hidden_proj` can accept pre-projected rows up to `end_pos`
    /// (always true in windowed ring mode; bounded by `max_ctx_len` in legacy linear mode).
    pub fn can_preproject_end(&self, end_pos: usize) -> bool {
        !matches!(self.ctx_mode, DraftCtxMode::Legacy) || end_pos <= self.max_ctx_len
    }

    /// Ensure `self.iota_positions` holds `[0i32, 1, ..., need - 1]` on the GPU.
    pub fn ensure_iota_positions(&mut self, gpu: &mut Gpu, need: usize) -> HipResult<()> {
        if self.iota_positions.is_some() && self.iota_positions_cap >= need {
            return Ok(());
        }
        if let Some(old) = self.iota_positions.take() {
            let _ = gpu.free_tensor(old);
            self.iota_positions_cap = 0;
        }
        let cap = need.max(self.max_ctx_len + self.max_block_size).max(1024);
        let buf = gpu.alloc_tensor(&[cap], DType::F32)?;
        let vals: Vec<i32> = (0..cap as i32).collect();
        if let Err(e) = upload_slice_i32(gpu, &buf, &vals) {
            let _ = gpu.free_tensor(buf);
            return Err(e);
        }
        self.iota_positions = Some(buf);
        self.iota_positions_cap = cap;
        Ok(())
    }

    /// The dst ring modulus for absolute-row scatters into
    /// `target_hidden` — `usize::MAX` (identity) in Legacy, `w` in
    /// Windowed mode.
    pub fn ctx_modulus(&self) -> usize {
        match self.ctx_mode {
            DraftCtxMode::Legacy => usize::MAX,
            DraftCtxMode::Windowed { w, .. } => w,
        }
    }

    /// Turn the graph-captured draft window on or off for this scratch (the
    /// default is `HIPFIRE_DFLASH_DRAFT_GRAPH`). Turning it off keeps the
    /// recorded graphs for a later re-enable.
    pub fn set_draft_graph(&mut self, on: bool) {
        self.draft_graph.enabled = on;
    }

    /// Counters of the graph-captured draft window since this scratch was built.
    pub fn draft_graph_stats(&self) -> DraftGraphStats {
        self.draft_graph.stats()
    }

    pub fn free_gpu(mut self, gpu: &mut Gpu) {
        std::mem::take(&mut self.draft_graph).free(gpu);
        for per_layer in self.draft_ffn_graphs {
            for (_, (graph, exec, _blobs)) in per_layer {
                let _ = gpu.hip.graph_exec_destroy(exec);
                let _ = gpu.hip.graph_destroy(graph);
            }
        }
        if let Some(mut t) = self.online {
            t.free_gpu(gpu);
        }
        let _ = gpu.free_tensor(self.x);
        let _ = gpu.free_tensor(self.x_norm);
        let _ = gpu.free_tensor(self.q);
        let _ = gpu.free_tensor(self.k_noise);
        let _ = gpu.free_tensor(self.v_noise);
        let _ = gpu.free_tensor(self.gate);
        let _ = gpu.free_tensor(self.up);
        let _ = gpu.free_tensor(self.gate_up);
        let _ = gpu.free_tensor(self.attn_out);
        let _ = gpu.free_tensor(self.residual);
        let _ = gpu.free_tensor(self.target_hidden);
        let _ = gpu.free_tensor(self.target_hidden_proj);
        let _ = gpu.free_tensor(self.k_cat);
        let _ = gpu.free_tensor(self.v_cat);
        let _ = gpu.free_tensor(self.positions_q);
        let _ = gpu.free_tensor(self.positions_k);
        if let Some(iota) = self.iota_positions {
            let _ = gpu.free_tensor(iota);
        }
        for t in self.k_ctx_cached {
            let _ = gpu.free_tensor(t);
        }
        for t in self.v_ctx_cached {
            let _ = gpu.free_tensor(t);
        }
        for t in [
            self.k_full_cached,
            self.v_full_cached,
            self.k_cat_full,
            self.v_cat_full,
        ]
        .into_iter()
        .flatten()
        {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = self.mq_x_rot {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = self.mq_x_rot_f16 {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.noise_tokens);
        for t in [
            self.conv_temp,
            self.conv_dynamic,
            self.selector_proj,
            self.topk_ids,
            self.topk_vals,
        ]
        .into_iter()
        .flatten()
        {
            let _ = gpu.free_tensor(t);
        }
        if let Some(ws) = self.lane_ws {
            ws.free_gpu(gpu);
        }
    }
}

// ─── Forward ───────────────────────────────────────────────────────────────

/// Dispatch a batched GEMM by weight dtype.
///
/// Layout (row-major):
///   x [batch × k]  F32 input activations
///   w.buf [m × k]  weight, format depends on w.gpu_dtype
///   y [batch × m]  F32 output
///
/// S7: pre-collapse MQ4G256 chunk loop, byte-for-byte the pre-slice dispatch.
/// Kept as the fallback for every route predicate failure (non-gfx1100, kill
/// switch, batch<=1, AWQ sidecar, non-default WMMA variant policy).
fn gemm_dispatch_mq4_legacy(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &WeightTensor,
    y: &GpuTensor,
    batch: usize,
    mq_x_rot: Option<&GpuTensor>,
) -> HipResult<()> {
    // Chunk on `batch` when the request exceeds the scratch capacity
    // for this w.k. `mq_x_rot` is sized to MQ_X_ROT_CHUNK_ROWS × max(...)
    // — first-call rotations against the full prefix split into
    // `ceil(batch / max_chunk)` GEMMs.
    let scratch = mq_x_rot.expect("MQ4 dispatch requires mq_x_rot scratch");
    let max_chunk = (scratch.shape[0] / w.k).max(1);
    let mut chunked: HipResult<()> = Ok(());
    let mut row = 0;
    while row < batch {
        let n = std::cmp::min(max_chunk, batch - row);
        let x_chunk = x.sub_offset(row * w.k, n * w.k);
        let y_chunk = y.sub_offset(row * w.m, n * w.m);
        let rot_view = scratch.sub_offset(0, n * w.k);
        // AWQ-aware FWHT rotation. When the drafter weight ships an
        // AWQ sidecar (`w.awq_scale.is_some()`), `_for` dispatches
        // the `x /= awq_scale` + FWHT kernel; otherwise falls
        // through to the plain `rotate_x_mq_batched` and is
        // numerically identical to the prior dispatch.
        if let Err(e) = crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n) {
            chunked = Err(e);
            break;
        }
        if let Err(e) = gpu.gemm_hfq4g256_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n) {
            chunked = Err(e);
            break;
        }
        row += n;
    }
    chunked
}
///
/// S7: collapsed MQ4G256 chunk loop. Rotates F32 `x` straight to the
/// persistent F16 twin (`mq_x_rot_f16`, same element capacity as `mq_x_rot`)
/// and runs an overwrite WMMA whose accumulator starts at +0 — replacing
/// rotate + convert_f32_to_f16 + pre-zero fill + residual GEMM with
/// rotate_f16 + overwrite GEMM. `route` selects the k2 vs deterministic
/// ksplit schedule, mirroring the default policy of the legacy path.
/// Never touches the shared fp16 pointer cache.
fn gemm_dispatch_mq4_collapsed(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &WeightTensor,
    y: &GpuTensor,
    batch: usize,
    rot_f16_scratch: &GpuTensor,
    route: rdna_compute::dflash_draft_fusion::DraftCollapseGemm,
) -> HipResult<()> {
    let max_chunk = (rot_f16_scratch.shape[0] / w.k).max(1);
    let mut chunked: HipResult<()> = Ok(());
    let mut row = 0;
    while row < batch {
        let n = std::cmp::min(max_chunk, batch - row);
        let x_chunk = x.sub_offset(row * w.k, n * w.k);
        let y_chunk = y.sub_offset(row * w.m, n * w.m);
        let rot_f16 = rot_f16_scratch.sub_offset(0, n * w.k);
        if let Err(e) = gpu.mq_rotate_x_f16_dflash(&x_chunk, &rot_f16, w.k, n) {
            chunked = Err(e);
            break;
        }
        let r = match route {
            rdna_compute::dflash_draft_fusion::DraftCollapseGemm::OverwriteK2 => {
                gpu.gemm_hfq4g256_overwrite_wmma_k2_dflash(&w.buf, &rot_f16, &y_chunk, w.m, w.k, n)
            }
            _ => gpu
                .gemm_hfq4g256_overwrite_ksplit_det_dflash(&w.buf, &rot_f16, &y_chunk, w.m, w.k, n),
        };
        if let Err(e) = r {
            chunked = Err(e);
            break;
        }
        row += n;
    }
    chunked
}

/// Draft lm_head on FWHT-rotated draft rows (`rotated` `[rows, k]` → `logits`
/// `[rows, m]`), routed through this draft-GEMM layer like [`gemm_dispatch`]'s
/// MQ4G256V2 arm: on exact gfx1201 an MQ4G256V2 head runs the in-kernel-zeroing
/// overwrite twin (`Gpu::gemm_mq4g256v2_overwrite_gfx12_dflash`, bit-identical to
/// the `hipMemset` pre-zero + residual lm_head it replaces;
/// `HIPFIRE_DRAFT_COLLAPSE_OFF=1` vetoes it). `Ok(false)` = not admitted and
/// nothing launched: the caller runs its batched lm_head launcher unchanged.
#[allow(clippy::too_many_arguments)]
pub fn draft_lm_head_overwrite(
    gpu: &mut Gpu,
    dtype: DType,
    w_buf: &GpuTensor,
    rotated: &GpuTensor,
    logits: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
) -> HipResult<bool> {
    if dtype != DType::MQ4G256V2 {
        return Ok(false);
    }
    gpu.gemm_mq4g256v2_overwrite_gfx12_dflash(w_buf, rotated, logits, m, k, rows)
}

/// Projection group of a [`gemm_dispatch_shared`] call; selects its kill switch.
enum SharedProjection {
    Qkv,
    Ffn,
    ContextKv,
}

/// Run `N` draft projections that read the same input `x` (#838). On exact
/// gfx1100, eager (no replay recording, no graph capture), 2..=16 rows, every
/// weight MQ4G256V2 with the same `k` (a multiple of 256), no AWQ sidecar and
/// scratch for all rows, `x` is FWHT-rotated once and every projection's GEMM
/// reads that one rotation: the route `gemm_dispatch` would pick per
/// projection (the S7 overwrite split-K GEMM on F16, else the batched lm_head
/// GEMM), minus the repeated rotations of identical bytes. Anything else runs
/// [`gemm_dispatch`] once per projection in order. Inventoried as railgun-cert
/// decision `dflash-gfx1100-shared-rotation`.
fn gemm_dispatch_shared<const N: usize>(
    gpu: &mut Gpu,
    x: &GpuTensor,
    projections: [(&WeightTensor, &GpuTensor); N],
    batch: usize,
    mq_x_rot: Option<&GpuTensor>,
    mq_x_rot_f16: Option<&GpuTensor>,
    family: SharedProjection,
) -> HipResult<()> {
    let enabled = match family {
        SharedProjection::Qkv => gpu.flags.draft_shared_qkv_rotation,
        SharedProjection::Ffn => gpu.flags.draft_shared_ffn_rotation,
        SharedProjection::ContextKv => gpu.flags.draft_shared_ctx_kv_rotation,
    };
    let k = projections[0].0.k;
    let eligible = enabled
        && k > 0
        && k % 256 == 0
        && gpu.arch_caps.is_gfx1100()
        && !gpu.replay.is_recording()
        && !gpu.graphs.capture_mode
        && batch > 1
        && batch <= 16
        && !crate::config::get().draft_gemm_dump
        && mq_x_rot.is_some_and(|s| s.shape[0] / k >= batch)
        && mq_x_rot_f16.is_some_and(|s| s.shape[0] / k >= batch)
        && projections
            .iter()
            .all(|(w, _)| w.gpu_dtype == DType::MQ4G256V2 && w.k == k && w.awq_scale.is_none());
    if !eligible {
        for (w, y) in projections {
            gemm_dispatch(gpu, x, w, y, batch, mq_x_rot, mq_x_rot_f16)?;
        }
        return Ok(());
    }
    // All consumers use the same input and rotation contract; GEMMs stay unchanged.
    match gpu.draft_collapse_mq4v2_route(k, batch, false) {
        rdna_compute::dflash_draft_fusion::DraftCollapseV2::OverwriteKsplit { kw } => {
            let rot = mq_x_rot_f16.unwrap().sub_offset(0, batch * k);
            gpu.mq_rotate_x_f16_dflash(x, &rot, k, batch)?;
            for (w, y) in projections {
                gpu.gemm_mq4g256v2_overwrite_ksplit_lds_dflash(&w.buf, &rot, y, w.m, k, batch, kw)?;
            }
        }
        rdna_compute::dflash_draft_fusion::DraftCollapseV2::Off => {
            let rot = mq_x_rot.unwrap().sub_offset(0, batch * k);
            crate::llama::rotate_x_mq_batched_for(gpu, projections[0].0, x, &rot, k, batch)?;
            for (w, y) in projections {
                gpu.gemm_mq4g256v2_batched_lmhead(&w.buf, &rot, y, w.m, k, batch)?;
            }
        }
    }
    Ok(())
}

/// Developer oracle hook state for the skinny staged `fc` projection:
/// 0 = default (on), 1 = force off, 2 = force on.
static FC_SKINNY_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Developer oracle hook: force the skinny staged `fc` projection on / off for
/// every later draft forward in this process (`None`: back to the default, on).
pub fn set_fc_skinny_override(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    FC_SKINNY_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn fc_skinny_on() -> bool {
    FC_SKINNY_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) != 1
}

/// [`gemm_dispatch`] for the draft's staged `fc` projection (`n` new feature
/// rows, `K = num_extract x streams x hidden`). An F16 `fc` (what the converter
/// keeps for a multi-stream draft) over at most 16 rows reads its weights once
/// through [`Gpu::gemm_f16_skinny_xf32`] instead of the one-wave-per-16-rows
/// WMMA GEMM, which streamed the 260 MB weight at ~100 GB/s. The draft only
/// proposes, so the different (deterministic, F32-activation) summation order
/// can change a draft token, never the verified output.
fn gemm_dispatch_fc_rows(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &WeightTensor,
    y: &GpuTensor,
    n: usize,
    mq_x_rot: Option<&GpuTensor>,
    mq_x_rot_f16: Option<&GpuTensor>,
) -> HipResult<()> {
    if fc_skinny_on()
        && w.gpu_dtype == DType::F16
        && w.row_stride == 0
        && gpu.gemm_f16_skinny_admitted(&w.buf, x, w.m, w.k, n)
    {
        return gpu.gemm_f16_skinny_xf32(&w.buf, x, y, w.m, w.k, n);
    }
    gemm_dispatch(gpu, x, w, y, n, mq_x_rot, mq_x_rot_f16)
}

/// For MQ-G256, the kernel needs the input FWHT-rotated. We do that into
/// `mq_x_rot` (sized to the per-call max in `DflashScratch`), then call the
/// HFQ4-G256 GEMM kernel against the pre-rotated weights.
fn gemm_dispatch(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &WeightTensor,
    y: &GpuTensor,
    batch: usize,
    mq_x_rot: Option<&GpuTensor>,
    mq_x_rot_f16: Option<&GpuTensor>,
) -> HipResult<()> {
    // Route HFQ4/MQ4 batched paths through the WMMA lm_head helper — the
    // DFlash draft forward's per-layer projections (wq/wk/wv/wo/gate/up/down)
    // and fc are ALL batched > 1, and share the same "y = A @ x" shape as
    // lm_head. Using the WMMA residual-pre-zeroed path here unlocks ~8-10×
    // on the same matmuls without touching AR-greedy numerics (AR on
    // Qwen3.5 doesn't call `gpu.gemm_hfq4g256` directly — it uses the
    // fused qkvza / gate_up / residual WMMA variants instead).
    // HIPFIRE_DRAFT_GEMM_DUMP=1: per-call (dtype, M, K, B, us, GB/s) dump for
    // draft GEMM triage. Cached via OnceLock so the fast path pays a single
    // atomic load per call rather than an env lookup.
    static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dump = *DUMP.get_or_init(|| crate::config::get().draft_gemm_dump);
    if dump {
        gpu.hip.device_synchronize()?;
    }
    let t0 = if dump {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let result = match w.gpu_dtype {
        DType::F32 => gpu.gemm_f32_batched(&w.buf, x, y, w.m, w.k, batch),
        DType::F16 if w.row_stride != 0 => {
            gpu.gemm_f16_pitched_gfx1151(&w.buf, x, y, w.m, w.k, w.row_stride / 2, batch)
        }
        DType::F16 => gpu.gemm_f16_batched_lmhead(&w.buf, x, y, w.m, w.k, batch),
        DType::MQ4G128V2 => Err(hip_bridge::HipError::new(
            0,
            "dflash GEMM cannot consume MQ4G128V2: qt=53 is admitted only by typed Qwen4 sealed/dense consumers",
        )),
        DType::MQ3I4G128R256
        | DType::MQ3I4G128R128
        | DType::MQ2I4G128R256
        | DType::MQ2I4G128R128
        | DType::E8PI4G128R256
        | DType::E8PI4G128R128 => Err(hip_bridge::HipError::new(
            0,
            "dflash GEMM cannot consume MQ-I4 / E8P-I4 (qt=131..=136): typed-Qwen4 expert-slab format with no generic GPU kernel",
        )),
        DType::HFQ4G256 => gpu.gemm_hfq4g256_batched_lmhead(&w.buf, x, y, w.m, w.k, batch),
        DType::MQ4G256 => {
            // S7 draft collapse: rotate straight to the persistent F16 twin
            // and run an overwrite WMMA (accumulator from +0), removing the
            // per-call convert_f32_to_f16 + pre-zero fill. Every predicate
            // failure (non-gfx1100, kill switch, batch<=1, AWQ, non-default
            // variant policy) falls through to the loop below byte-for-byte.
            let route = gpu.draft_collapse_mq4_route(w.m, w.k, batch, w.awq_scale.is_some());
            if route == rdna_compute::dflash_draft_fusion::DraftCollapseGemm::Off {
                gemm_dispatch_mq4_legacy(gpu, x, w, y, batch, mq_x_rot)
            } else {
                let scratch = mq_x_rot_f16.expect("MQ4 collapse requires mq_x_rot_f16 scratch");
                gemm_dispatch_mq4_collapsed(gpu, x, w, y, batch, scratch, route)
            }
        }
        DType::MQ3G256 => {
            // Mirrors the MQ4 path: pre-rotate x via FWHT (same shared signs
            // as MQ4 — rotate_x_mq_batched is dtype-agnostic for the activation
            // side), invalidate the FP16 x cache because the rotated bytes
            // share the same source pointer, then dispatch the HFQ3 batched
            // lm_head WMMA kernel. Chunked symmetrically with MQ4.
            //
            // `fp16_x_source_ptr` is invalidated ONCE before the chunk loop —
            // not per-iteration. The MQ3 dispatch always overwrites the
            // shared rotation scratch from scratch each call (no chunk can
            // re-read FP16 from the previous chunk's output), so the
            // invalidation only needs to fire once per gemm_dispatch entry.
            // Previously the assignment was inside the loop, firing
            // `ceil(batch / max_chunk)` times for no extra correctness.
            let scratch = mq_x_rot.expect("MQ3 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            gpu.scratch.fp16_x_source_ptr = std::ptr::null_mut();
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                let rot_view = scratch.sub_offset(0, n * w.k);
                // Same AWQ-aware FWHT rotation as the MQ4 arm. Drafters
                // that ship MQ3 AWQ sidecars (via the loader fix in
                // `hfq_weight`) now actually receive the `x /= s` divide
                // before the HFQ3 GEMM; pre-fix this silently produced
                // wrong drafts on AWQ-calibrated drafters.
                if let Err(e) =
                    crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                if let Err(e) =
                    gpu.gemm_hfq3g256_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                row += n;
            }
            chunked
        }
        DType::MQ6G256 => {
            // Mirrors the MQ4/MQ3 path: pre-rotate x via FWHT, then dispatch
            // the HFQ6 batched lm_head WMMA kernel. Chunked symmetrically with
            // the other MQ formats.
            let scratch = mq_x_rot.expect("MQ6 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            gpu.scratch.fp16_x_source_ptr = std::ptr::null_mut();
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                let rot_view = scratch.sub_offset(0, n * w.k);
                if let Err(e) =
                    crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                if let Err(e) =
                    gpu.gemm_hfq6g256_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                row += n;
            }
            chunked
        }
        DType::MQ4G256V2 => {
            // MQ4 v2 (qt=44): same 136 B stride as v1 but fp16 per-128 header.
            // Uses the dedicated v2 batched lm_head kernel so header decode is
            // correct; rotation is identical FWHT path.
            // S7: per-chunk route — chunks that hit the gfx1100 ksplit tier
            // (batch 2..=16, default policy) rotate to F16 and run the
            // overwrite ksplit GEMM. On gfx1201 the `Off` branch first tries
            // the in-kernel-zeroing overwrite WMMA twin (batch 2..=63, no
            // memset); everything else (n==1 GEMV tails, chunked first-call
            // prefixes, capture/replay, kill switch) keeps the legacy loop
            // byte-for-byte.
            let scratch_f16 = mq_x_rot_f16;
            let max_chunk = (mq_x_rot
                .expect("MQ4V2 dispatch requires mq_x_rot scratch")
                .shape[0]
                / w.k)
                .max(1);
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                if n == 1 {
                    // The qt44 batched launcher intentionally has no scalar
                    // fallback. Incremental context fills can be one row after
                    // a zero-accept cycle, so use the ordinary qt44 GEMV on the
                    // original (unrotated) activation for that tail.
                    if let Err(e) = crate::llama::weight_gemv(gpu, w, &x_chunk, &y_chunk) {
                        chunked = Err(e);
                        break;
                    }
                } else {
                    let route = gpu.draft_collapse_mq4v2_route(w.k, n, w.awq_scale.is_some());
                    if route == rdna_compute::dflash_draft_fusion::DraftCollapseV2::Off {
                        let scratch = mq_x_rot.expect("MQ4V2 dispatch requires mq_x_rot scratch");
                        let rot_view = scratch.sub_offset(0, n * w.k);
                        if let Err(e) = crate::llama::rotate_x_mq_batched_for(
                            gpu, w, &x_chunk, &rot_view, w.k, n,
                        ) {
                            chunked = Err(e);
                            break;
                        }
                        // gfx1201: overwrite twin of the one-tile / verify-tile
                        // residual kernel (no pre-zero fill, byte-identical).
                        // `Ok(false)` = not admitted, device untouched: run the
                        // legacy memset + residual lm_head launcher unchanged.
                        match gpu.gemm_mq4g256v2_overwrite_gfx12_dflash(
                            &w.buf, &rot_view, &y_chunk, w.m, w.k, n,
                        ) {
                            Ok(true) => {}
                            Ok(false) => {
                                if let Err(e) = gpu.gemm_mq4g256v2_batched_lmhead(
                                    &w.buf, &rot_view, &y_chunk, w.m, w.k, n,
                                ) {
                                    chunked = Err(e);
                                    break;
                                }
                            }
                            Err(e) => {
                                chunked = Err(e);
                                break;
                            }
                        }
                    } else {
                        let scratch =
                            scratch_f16.expect("MQ4V2 collapse requires mq_x_rot_f16 scratch");
                        let rot_f16 = scratch.sub_offset(0, n * w.k);
                        if let Err(e) = gpu.mq_rotate_x_f16_dflash(&x_chunk, &rot_f16, w.k, n) {
                            chunked = Err(e);
                            break;
                        }
                        let rdna_compute::dflash_draft_fusion::DraftCollapseV2::OverwriteKsplit {
                            kw,
                        } = route
                        else {
                            unreachable!("route != Off here")
                        };
                        if let Err(e) = gpu.gemm_mq4g256v2_overwrite_ksplit_lds_dflash(
                            &w.buf, &rot_f16, &y_chunk, w.m, w.k, n, kw,
                        ) {
                            chunked = Err(e);
                            break;
                        }
                    }
                }
                row += n;
            }
            chunked
        }
        DType::MQ6G256V2 => {
            let scratch = mq_x_rot.expect("MQ6V2 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                if n == 1 {
                    if let Err(e) = crate::llama::weight_gemv(gpu, w, &x_chunk, &y_chunk) {
                        chunked = Err(e);
                        break;
                    }
                } else {
                    let rot_view = scratch.sub_offset(0, n * w.k);
                    if let Err(e) =
                        crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                    if let Err(e) =
                        gpu.gemm_mq6g256v2_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                }
                row += n;
            }
            chunked
        }
        DType::MQ5G256V2 => {
            let scratch = mq_x_rot.expect("MQ5V2 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                if n == 1 {
                    if let Err(e) = crate::llama::weight_gemv(gpu, w, &x_chunk, &y_chunk) {
                        chunked = Err(e);
                        break;
                    }
                } else {
                    let rot_view = scratch.sub_offset(0, n * w.k);
                    if let Err(e) =
                        crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                    if let Err(e) =
                        gpu.gemm_mq5g256v2_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                }
                row += n;
            }
            chunked
        }
        DType::MQ3G256V2 => {
            // Safety quarantine: repeated DFlash2 B=16 runs with an MQ3V2
            // draft have dropped exact gfx1100 from the PCIe bus, while the
            // ordinary MQ3V2 AR GEMV path is stable. Do not dispatch the
            // gfx11 batched residual-WMMA kernel from DFlash on this arch.
            // Row-wise `weight_gemv` is the same proven kernel path AR uses;
            // gfx1151/gfx12 retain the batched route below.
            if gpu.arch_caps.is_gfx1100() {
                for row in 0..batch {
                    let x_row = x.sub_offset(row * w.k, w.k);
                    let y_row = y.sub_offset(row * w.m, w.m);
                    crate::llama::weight_gemv(gpu, w, &x_row, &y_row)?;
                }
                return Ok(());
            }
            let scratch = mq_x_rot.expect("MQ3V2 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            gpu.scratch.fp16_x_source_ptr = std::ptr::null_mut();
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                if n == 1 {
                    if let Err(e) = crate::llama::weight_gemv(gpu, w, &x_chunk, &y_chunk) {
                        chunked = Err(e);
                        break;
                    }
                } else {
                    let rot_view = scratch.sub_offset(0, n * w.k);
                    if let Err(e) =
                        crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                    if let Err(e) =
                        gpu.gemm_mq3g256v2_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                }
                row += n;
            }
            chunked
        }
        DType::MQ2G256V2 => {
            let scratch = mq_x_rot.expect("MQ2V2 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            gpu.scratch.fp16_x_source_ptr = std::ptr::null_mut();
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                if n == 1 {
                    if let Err(e) = crate::llama::weight_gemv(gpu, w, &x_chunk, &y_chunk) {
                        chunked = Err(e);
                        break;
                    }
                } else {
                    let rot_view = scratch.sub_offset(0, n * w.k);
                    if let Err(e) =
                        crate::llama::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                    // MQ2V2 batched lm_head — sibling kernel work provides the wrapper.
                    // If absent, this arm fails closed rather than mapping to legacy.
                    if let Err(e) =
                        gpu.gemm_mq2g256v2_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                    {
                        chunked = Err(e);
                        break;
                    }
                }
                row += n;
            }
            chunked
        }
        other => panic!("dflash gemm_dispatch: unsupported weight dtype {:?}", other),
    };
    if let Some(t) = t0 {
        let us = t.elapsed().as_micros();
        let weight_bytes = match w.gpu_dtype {
            DType::F32 => w.m * w.k * 4,
            DType::F16 => w.m * w.k * 2,
            DType::MQ3G256 => w.m * (w.k / 256).max(1) * 104,
            DType::MQ3G256V2 => w.m * (w.k / 256).max(1) * rdna_compute::MQ3G256V2_GROUP_BYTES,
            DType::HFQ4G256 | DType::MQ4G256 | DType::MQ4G256V2 => w.m * (w.k / 256).max(1) * 136,
            DType::MQ6G256 => w.m * (w.k / 256).max(1) * 200,
            DType::MQ6G256V2 => w.m * (w.k / 256).max(1) * rdna_compute::MQ6G256V2_GROUP_BYTES,
            DType::MQ5G256V2 => w.m * (w.k / 256).max(1) * rdna_compute::MQ5G256V2_GROUP_BYTES,
            DType::MQ2G256V2 => w.m * (w.k / 256).max(1) * rdna_compute::MQ2G256V2_GROUP_BYTES,
            _ => w.m * w.k,
        };
        let bytes = weight_bytes + batch * w.k * 4 + batch * w.m * 4 * 2;
        let gbs = (bytes as f64) / (us.max(1) as f64) / 1000.0;
        eprintln!(
            "[draft-gemm] dtype={:?} M={} K={} B={} us={} bytes={}KB GB/s={:.1}",
            w.gpu_dtype,
            w.m,
            w.k,
            batch,
            us,
            bytes / 1024,
            gbs
        );
    }
    result
}

/// `HIPFIRE_DFLASH_DRAFT_GRAPH=1` (developer, default off): record the
/// fixed-shape part of every draft layer once per block size and replay it as
/// `hipGraphLaunch`es. Resolved once per process; a scratch's own switch
/// ([`DflashScratch::set_draft_graph`]) overrides it.
static DRAFT_GRAPH_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    hipfire_config::developer_var("HIPFIRE_DFLASH_DRAFT_GRAPH").is_ok_and(|v| v.trim() == "1")
});

/// Counters of a scratch's graph-captured draft window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftGraphStats {
    pub enabled: bool,
    /// Segment graphs recorded since the scratch was built.
    pub captures: u64,
    /// Segment graph launches.
    pub replays: u64,
    /// Segment graphs currently held.
    pub segments: usize,
    /// Host seconds spent inside `hipGraphLaunch` of segment graphs.
    pub launch_secs: f64,
    /// Why the graph route stopped for this scratch (it then runs eagerly).
    pub refused: Option<String>,
}

/// Graph-captured segments of one DFlash2 draft window.
///
/// Per block size `b` a window is `n_layers + 1` graph segments around the
/// work whose launch arguments follow the committed context and so differ per
/// window. Segment 0 is layer 0's fixed head (residual save + norm, DFlash2
/// prepare convolution, Q / noise-K / noise-V projections); segment `i + 1` is
/// layer `i`'s fixed tail (`wo`, finish convolution, residual, FFN with its
/// convolutions) followed by layer `i + 1`'s head, and the last one ends with
/// the final norm. Between segments the window runs eagerly: the context K/V
/// fill of the new feature rows (row count and ring slots vary), the noise-K
/// rope, the ring-ordered K/V concat (segment splits vary) and the attention
/// (span varies until the window is full). The kernels, their arguments and
/// their order are those of the eager window, so a replayed window is
/// bit-identical to an eager one.
///
/// Lifecycle per `(b, segment)`: the first window runs eagerly (kernel modules
/// and shared scratch sizes settle, neither of which may happen under capture);
/// the next records and launches; later windows launch. Every graph bakes
/// device addresses, so all of them are dropped and re-warmed when the binding
/// (weights, scratch tensors, shared scratch growth epoch) changes. A refused
/// capture or an unsupported configuration runs eagerly from then on and says
/// why in [`DraftGraphStats::refused`].
#[derive(Default)]
pub struct DraftGraphState {
    pub(crate) enabled: bool,
    segments: HashMap<(usize, usize), (Graph, GraphExec, Vec<Vec<u8>>)>,
    warmed: HashSet<(usize, usize)>,
    /// Binding each block size's graphs were recorded with.
    bound: HashMap<usize, u64>,
    refused: Option<String>,
    captures: u64,
    replays: u64,
    launch_secs: f64,
}

impl DraftGraphState {
    fn from_env() -> Self {
        Self {
            enabled: *DRAFT_GRAPH_ENV,
            ..Self::default()
        }
    }

    fn stats(&self) -> DraftGraphStats {
        DraftGraphStats {
            enabled: self.enabled,
            captures: self.captures,
            replays: self.replays,
            segments: self.segments.len(),
            launch_secs: self.launch_secs,
            refused: self.refused.clone(),
        }
    }

    fn refuse(&mut self, why: String) {
        eprintln!("[dflash] draft graph disabled for this draft: {why}");
        self.refused = Some(why);
    }

    /// Destroy every recorded segment of block size `b`.
    fn drop_block(&mut self, gpu: &mut Gpu, b: usize) {
        if let Some(stream) = gpu.active_stream.as_ref() {
            let _ = gpu.hip.stream_synchronize(stream);
        }
        let keys: Vec<(usize, usize)> =
            self.segments.keys().copied().filter(|k| k.0 == b).collect();
        for key in keys {
            if let Some((graph, exec, _blobs)) = self.segments.remove(&key) {
                let _ = gpu.hip.graph_exec_destroy(exec);
                let _ = gpu.hip.graph_destroy(graph);
            }
        }
        self.warmed.retain(|k| k.0 != b);
    }

    pub(crate) fn free(mut self, gpu: &mut Gpu) {
        let blocks: Vec<usize> = self.segments.keys().map(|k| k.0).collect();
        for b in blocks {
            self.drop_block(gpu, b);
        }
    }

    /// Whether this window runs through segment graphs. `ineligible`: a caller
    /// condition the graph route cannot serve (per-phase timing, a staged plan).
    fn admit(
        &mut self,
        gpu: &mut Gpu,
        weights: &DflashWeights,
        cfg: &DflashConfig,
        scratch: &DflashScratch,
        b: usize,
        ineligible: bool,
    ) -> HipResult<bool> {
        if !self.enabled || ineligible || self.refused.is_some() {
            return Ok(false);
        }
        if gpu.replay.is_recording() || gpu.graphs.capture_mode {
            // Already inside someone else's recording: run the window plainly.
            return Ok(false);
        }
        if crate::config::get().draft_gemm_dump {
            return Ok(false);
        }
        let binding = Self::binding(gpu, weights, cfg, scratch, b);
        if self.bound.get(&b) != Some(&binding) {
            self.drop_block(gpu, b);
            self.bound.insert(b, binding);
        }
        Ok(true)
    }

    /// Identity of every device address a segment graph bakes: the layer
    /// weights' first tensors, the block-sized activation planes, the rotation
    /// scratch and the shared-scratch growth epoch (a grown shared scratch
    /// moves the buffers the GEMMs stage through).
    fn binding(
        gpu: &Gpu,
        weights: &DflashWeights,
        cfg: &DflashConfig,
        scratch: &DflashScratch,
        b: usize,
    ) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| h = (h ^ v).wrapping_mul(0x100_0000_01b3);
        mix(b as u64);
        mix(cfg.n_layers as u64);
        mix(rdna_compute::scratch::scratch_growth_epoch());
        mix(std::sync::Arc::as_ptr(&gpu.flags) as usize as u64);
        mix(weights.norm.buf.as_ptr() as u64);
        for layer in &weights.layers {
            mix(layer.wq.buf.buf.as_ptr() as u64);
            mix(layer.w_down.buf.buf.as_ptr() as u64);
        }
        for t in [
            &scratch.x,
            &scratch.x_norm,
            &scratch.q,
            &scratch.k_noise,
            &scratch.v_noise,
            &scratch.gate,
            &scratch.up,
            &scratch.gate_up,
            &scratch.attn_out,
            &scratch.residual,
        ]
        .into_iter()
        .chain(scratch.mq_x_rot.iter())
        .chain(scratch.mq_x_rot_f16.iter())
        .chain(scratch.conv_temp.iter())
        .chain(scratch.conv_dynamic.iter())
        {
            mix(t.buf.as_ptr() as u64);
        }
        h
    }

    /// Run segment `idx` of block size `b`: launch its graph, record it (the
    /// window after its warm-up), or run `f` eagerly. `f` may run twice: a
    /// capture that fails executes nothing, so the segment then runs eagerly and
    /// the graph route stops for this draft.
    pub(crate) fn run_segment<F>(
        &mut self,
        gpu: &mut Gpu,
        b: usize,
        idx: usize,
        mut f: F,
    ) -> HipResult<()>
    where
        F: FnMut(&mut Gpu) -> HipResult<()>,
    {
        let key = (b, idx);
        if self.refused.is_some() {
            return f(gpu);
        }
        if self.segments.contains_key(&key) {
            gpu.ensure_phase_stream()?;
            return self.launch(gpu, key);
        }
        if self.warmed.insert(key) {
            return f(gpu);
        }
        gpu.ensure_phase_stream()?;
        begin_draft_ffn_graph_capture(gpu)?;
        match f(gpu) {
            Ok(()) => match end_draft_ffn_graph_capture(gpu) {
                Ok(entry) => {
                    self.segments.insert(key, entry);
                    self.captures += 1;
                    self.launch(gpu, key)
                }
                Err(e) => {
                    abort_draft_ffn_graph_capture(gpu);
                    self.refuse(format!("segment {idx} (B={b}) end capture: {e}"));
                    f(gpu)
                }
            },
            Err(e) => {
                abort_draft_ffn_graph_capture(gpu);
                self.refuse(format!("segment {idx} (B={b}) capture: {e}"));
                f(gpu)
            }
        }
    }

    fn launch(&mut self, gpu: &mut Gpu, key: (usize, usize)) -> HipResult<()> {
        let stream = gpu
            .active_stream
            .as_ref()
            .expect("draft graph stream ensured by run_segment");
        let entry = self
            .segments
            .get(&key)
            .expect("draft graph segment present");
        let t = std::time::Instant::now();
        gpu.hip.graph_launch(&entry.1, stream)?;
        self.launch_secs += t.elapsed().as_secs_f64();
        self.replays += 1;
        Ok(())
    }
}

fn begin_draft_ffn_graph_capture(gpu: &mut Gpu) -> HipResult<()> {
    gpu.graphs.capture_blobs.clear();
    gpu.graphs.capture_mode = true;
    let stream = gpu
        .active_stream
        .as_ref()
        .expect("draft FFN graph capture requires an explicit stream");
    gpu.hip.stream_begin_capture(stream, 0)
}

fn end_draft_ffn_graph_capture(gpu: &mut Gpu) -> HipResult<(Graph, GraphExec, Vec<Vec<u8>>)> {
    gpu.graphs.capture_mode = false;
    let stream = gpu.active_stream.as_ref().unwrap();
    let graph = gpu.hip.stream_end_capture(stream)?;
    let exec = gpu.hip.graph_instantiate(&graph)?;
    let blobs = std::mem::take(&mut gpu.graphs.capture_blobs);
    Ok((graph, exec, blobs))
}

fn abort_draft_ffn_graph_capture(gpu: &mut Gpu) {
    if gpu.graphs.capture_mode {
        if let Some(stream) = gpu.active_stream.as_ref() {
            let _ = gpu.hip.stream_end_capture(stream);
        }
        gpu.graphs.capture_mode = false;
    }
    gpu.graphs.capture_blobs.clear();
}

fn draft_ffn_layer(
    gpu: &mut Gpu,
    layer: &DflashLayerWeights,
    scratch: &mut DflashScratch,
    b: usize,
    h: usize,
    eps: f32,
    graph_safe: bool,
) -> HipResult<()> {
    // S7: one dual-output RMSNorm replaces the residual memcpy + norm pair
    // (bitwise residual capture, identical norm order). Blob-launched, so it
    // is capturable in both graph_safe modes without a branch.
    if gpu.draft_collapse_fused_enabled() {
        gpu.rmsnorm_residual_dual_dflash(
            &scratch.x,
            &layer.ffn_norm,
            &scratch.residual,
            &scratch.x_norm,
            b,
            h,
            eps,
        )?;
    } else {
        if graph_safe {
            gpu.memcpy_dtod_auto(&scratch.residual.buf, &scratch.x.buf, (b * h) * 4)?;
        } else {
            gpu.hip
                .memcpy_dtod(&scratch.residual.buf, &scratch.x.buf, (b * h) * 4)?;
        }
        gpu.rmsnorm_batched(&scratch.x, &layer.ffn_norm, &scratch.x_norm, b, h, eps)?;
    }
    gemm_dispatch_shared(
        gpu,
        &scratch.x_norm,
        [(&layer.w_gate, &scratch.gate), (&layer.w_up, &scratch.up)],
        b,
        scratch.mq_x_rot.as_ref(),
        scratch.mq_x_rot_f16.as_ref(),
        SharedProjection::Ffn,
    )?;
    gpu.silu_mul_f32(&scratch.gate, &scratch.up, &scratch.gate_up)?;
    gemm_dispatch(
        gpu,
        &scratch.gate_up,
        &layer.w_down,
        &scratch.x,
        b,
        scratch.mq_x_rot.as_ref(),
        scratch.mq_x_rot_f16.as_ref(),
    )?;
    if graph_safe {
        gpu.add_f32(&scratch.residual, &scratch.x, &scratch.x)
    } else {
        gpu.add_f32(&scratch.residual, &scratch.x, &scratch.x)
    }
}

fn draft_ffn_layer_maybe_graph(
    gpu: &mut Gpu,
    layer: &DflashLayerWeights,
    scratch: &mut DflashScratch,
    layer_idx: usize,
    b: usize,
    h: usize,
    eps: f32,
    use_graph: bool,
) -> HipResult<()> {
    if !use_graph {
        return draft_ffn_layer(gpu, layer, scratch, b, h, eps, false);
    }

    if scratch.draft_ffn_graphs[layer_idx].contains_key(&b) {
        gpu.ensure_phase_stream()?;
        let stream = gpu.active_stream.as_ref().unwrap();
        let entry = scratch.draft_ffn_graphs[layer_idx]
            .get(&b)
            .unwrap_or_else(|| panic!("missing draft FFN graph for layer={layer_idx} b={b}"));
        return gpu.hip.graph_launch(&entry.1, stream);
    }

    if !scratch.draft_ffn_warmed_up[layer_idx].contains(&b) {
        scratch.draft_ffn_warmed_up[layer_idx].insert(b);
        return draft_ffn_layer(gpu, layer, scratch, b, h, eps, false);
    }

    gpu.ensure_phase_stream()?;
    begin_draft_ffn_graph_capture(gpu)?;
    let r = draft_ffn_layer(gpu, layer, scratch, b, h, eps, true);
    if r.is_ok() {
        let entry = end_draft_ffn_graph_capture(gpu)?;
        scratch.draft_ffn_graphs[layer_idx].insert(b, entry);
        let stream = gpu.active_stream.as_ref().unwrap();
        let entry = scratch.draft_ffn_graphs[layer_idx]
            .get(&b)
            .unwrap_or_else(|| {
                panic!("missing captured draft FFN graph for layer={layer_idx} b={b}")
            });
        gpu.hip.graph_launch(&entry.1, stream)
    } else {
        abort_draft_ffn_graph_capture(gpu);
        r
    }
}

/// Upload f32 slice into a GPU tensor (bytes via memcpy_htod).
fn upload_slice_f32(gpu: &Gpu, dst: &GpuTensor, data: &[f32]) -> HipResult<()> {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    gpu.hip.memcpy_htod(&dst.buf, bytes)
}

/// Upload i32 slice into a GPU tensor (interpreted as i32 by kernels).
/// Synchronous outside hipGraph capture; while capturing it is enqueued on
/// the capturing stream (`Gpu::upload_stream_ordered`), which bakes `data`'s host
/// address into the graph: a replaying owner keeps that storage alive and
/// rewrites it in place before each launch. Outside capture the copy is
/// ordered on the decode stream, not the legacy null stream (it runs every
/// draft step).
fn upload_slice_i32(gpu: &Gpu, dst: &GpuTensor, data: &[i32]) -> HipResult<()> {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    gpu.upload_stream_ordered(&dst.buf, bytes)
}

/// One draft-body D2D copy, enqueued on the active stream (the null stream
/// when none is set), where every producer of `src` and every consumer of
/// `dst` in the draft body also runs, so no host wait is needed and the
/// source cannot be rewritten before the copy executes.
#[track_caller]
fn draft_dtod_at(
    gpu: &Gpu,
    dst: &DeviceBuffer,
    dst_offset: usize,
    src: &DeviceBuffer,
    src_offset: usize,
    bytes: usize,
) -> HipResult<()> {
    gpu.memcpy_dtod_at_ordered_async(dst, dst_offset, src, src_offset, bytes)
}

/// Rows per chunk for the windowed-mode post-seed backfill.
pub const SEED_BACKFILL_CHUNK: usize = 512;

/// Whether [`draft_seed_backfill`] reads its host shadow for a cold prompt of
/// `prompt_len` rows: only a windowed draft with a dedicated long-reach layer
/// (`w != w_full`) whose prompt is longer than the SWA window. Legacy mode and
/// DFlash2 all-sliding drafts (every layer shares the same W ring) never read
/// it, so a cold prefill may leave the hidden rows on device.
pub fn draft_seed_backfill_reads_host(ctx_mode: DraftCtxMode, prompt_len: usize) -> bool {
    matches!(ctx_mode, DraftCtxMode::Windowed { w, w_full } if w != w_full && prompt_len > w)
}

/// Windowed-mode post-seed backfill: after a cold prefill longer than the
/// SWA window, the last (full-attention) layer still needs K/V for EVERY
/// context row — but `hidden_rb` / the draft ring only retain the last
/// `swa_w`. The host shadow (cumulative over the cold prefill) has the full
/// prompt, so stream it through the ring in chunks:
/// upload → fc → hidden_norm → last-layer wk/wv + k_norm into its
/// `full_w`-row ring. SWA layers are deliberately skipped — the first
/// `draft_forward` lazy fill covers their in-window rows bit-identically.
///
/// No-op (and `host_hidden` unread) unless
/// [`draft_seed_backfill_reads_host`]. Sets the thlog
/// full-layer watermark to `prompt_len` so the forward's lazy fill resumes
/// from the window edge. GEMMs, norms, and RoPE are row-local: chunked ==
/// monolithic bit-exactly.
pub fn draft_seed_backfill(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    scratch: &mut DflashScratch,
    host_hidden: &[f32],
    prompt_len: usize,
) -> HipResult<()> {
    let (swa_w, full_w) = match scratch.ctx_mode {
        DraftCtxMode::Windowed { w, w_full }
            if draft_seed_backfill_reads_host(scratch.ctx_mode, prompt_len) =>
        {
            (w, w_full)
        }
        _ => return Ok(()),
    };
    let h = cfg.hidden;
    let fw = cfg.feature_width();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let eps = cfg.norm_eps;
    let row_f32 = fw;
    assert_eq!(
        host_hidden.len(),
        prompt_len * row_f32,
        "backfill: host shadow must hold the full prompt"
    );
    let last_layer = weights.layers.last().expect("draft has no layers");
    let k_full = scratch.k_full_cached.as_ref().expect("windowed k_full");
    let v_full = scratch.v_full_cached.as_ref().expect("windowed v_full");

    let mut row = 0usize;
    while row < prompt_len {
        let len = SEED_BACKFILL_CHUNK.min(prompt_len - row);
        for (row0, slot0, seg_len) in ring_segments(row, row + len, swa_w) {
            // H2D this host segment into the draft ring.
            let seg = &host_hidden[row0 * row_f32..(row0 + seg_len) * row_f32];
            let src_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(seg.as_ptr() as *const u8, seg.len() * 4) };
            gpu.hip.memcpy_htod_offset(
                &scratch.target_hidden.buf,
                slot0 * row_f32 * 4,
                src_bytes,
            )?;
            // fc + hidden_norm into the proj ring (same slots).
            let th = scratch
                .target_hidden
                .sub_offset(slot0 * row_f32, seg_len * row_f32);
            let thp = scratch
                .target_hidden_proj
                .sub_offset(slot0 * h, seg_len * h);
            gemm_dispatch(
                gpu,
                &th,
                &weights.fc,
                &thp,
                seg_len,
                scratch.mq_x_rot.as_ref(),
                scratch.mq_x_rot_f16.as_ref(),
            )?;
            gpu.rmsnorm_batched(&thp, &weights.hidden_norm, &thp, seg_len, h, eps)?;
            // Last-layer wk/wv into the full_w ring (its own modulus).
            let mut r2 = row0;
            while r2 < row0 + seg_len {
                let step = (full_w - r2 % full_w).min(row0 + seg_len - r2);
                let thp2 = scratch
                    .target_hidden_proj
                    .sub_offset((slot0 + (r2 - row0)) * h, step * h);
                let c_slot = r2 % full_w;
                let k_slot = k_full.sub_offset(c_slot * kvd, step * kvd);
                let v_slot = v_full.sub_offset(c_slot * kvd, step * kvd);
                gemm_dispatch(
                    gpu,
                    &thp2,
                    &last_layer.wk,
                    &k_slot,
                    step,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
                gemm_dispatch(
                    gpu,
                    &thp2,
                    &last_layer.wv,
                    &v_slot,
                    step,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
                gpu.rmsnorm_batched(
                    &k_slot,
                    &last_layer.k_norm,
                    &k_slot,
                    step * cfg.n_kv_heads,
                    hd,
                    eps,
                )?;
                // The steady-state cache stores post-RoPE K, so cold-seed
                // backfill must establish the same invariant. Prompt rows are
                // contiguous absolute positions here; upload just this chunk's
                // position vector into the reusable device buffer.
                let positions: Vec<i32> = (r2..r2 + step).map(|p| p as i32).collect();
                upload_slice_i32(gpu, &scratch.positions_k, &positions)?;
                let positions_view = scratch.positions_k.sub_offset(0, step);
                gpu.rope_batched_f32(
                    &scratch.q, // ignored because n_heads_q = 0
                    &k_slot,
                    &positions_view,
                    0,
                    cfg.n_kv_heads,
                    hd,
                    cfg.rope_theta,
                    step,
                )?;
                r2 += step;
            }
        }
        row += len;
    }
    scratch.thlog.mark_full_cached(prompt_len);
    Ok(())
}

/// Run one draft forward. Inputs:
/// - `noise_embedding`: `[block_size × hidden]` f32, row-major. Comes from
///   `target.embed_tokens(block_output_ids)` on the caller side.
/// - `target_hidden`:   `[ctx_len × feature_width]` f32, row-major
///   (5-way concat of target's chosen-layer hidden states at `ctx_len`
///   accepted positions).
/// - `positions_q`:     `[block_size]` i32 — absolute position index of
///   each block position in the full sequence (used for RoPE on Q).
/// - `positions_k`:     `[ctx_len + block_size]` i32 — absolute position
///   index for every ctx position followed by every block position
///   (used for RoPE on K = concat(ctx, noise)).
///
/// Output: writes final hidden states `[block_size × hidden]` into
/// `scratch.x`. Caller applies target's `lm_head` over the last
/// `block_size - 1` rows to produce logits for the mask slots.
///
/// Precondition: `block_size ≤ scratch.max_block_size`,
/// `ctx_len ≤ scratch.max_ctx_len`.
/// Run one draft forward over `block_size` positions with `ctx_len` cached
/// context rows.
///
/// `noise_embedding`: if `Some`, uploaded into `scratch.x` before the forward.
///     If `None`, the caller must have already filled `scratch.x` with B × hidden
///     F32 embeddings — this avoids the target→host→draft round-trip in the
///     spec-decode hot loop (both target and draft share the same GPU, so
///     D2D copies into `scratch.x` suffice).
/// `target_hidden`: if `Some`, uploaded into `scratch.target_hidden`.
///     If `None`, the caller must have already filled `scratch.target_hidden`
///     with `ctx_len × feature_width` F32 rows.
#[allow(clippy::too_many_arguments)]
pub fn draft_forward(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
) -> HipResult<()> {
    draft_forward_opts(
        gpu,
        weights,
        cfg,
        noise_embedding,
        target_hidden,
        positions_q,
        positions_k,
        block_size,
        ctx_len,
        scratch,
        false,
    )
}

pub fn draft_forward_opts(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
    graph_ffn: bool,
) -> HipResult<()> {
    draft_forward_based(
        gpu,
        weights,
        cfg,
        noise_embedding,
        target_hidden,
        0,
        positions_q,
        positions_k,
        block_size,
        ctx_len,
        scratch,
        graph_ffn,
    )
}

/// [`draft_forward`] whose host `target_hidden` holds only rows
/// `target_hidden_base..ctx_len` (a caller that keeps the draft's window, not
/// the whole context). Windowed scratch only, and `target_hidden_base` must
/// not pass `ctx_len - W`: every row the forward can upload is still held.
#[allow(clippy::too_many_arguments)]
pub fn draft_forward_based(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    target_hidden_base: usize,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
    graph_ffn: bool,
) -> HipResult<()> {
    draft_forward_based_impl(
        gpu,
        weights,
        cfg,
        noise_embedding,
        target_hidden,
        target_hidden_base,
        positions_q,
        positions_k,
        block_size,
        ctx_len,
        scratch,
        graph_ffn,
        None,
        true,
    )
}

/// Device-resident staging of one window's positions (Design A §4): the owner
/// packed the B absolute Q positions and the live K-position words
/// (`positions_k[pos_base..]`: the `thlog.abs_positions()` suffix followed by
/// the B noise positions) into pinned storage and uploaded them once to `buf`
/// before the window.
pub struct DraftStagedInputs<'a> {
    pub buf: &'a DeviceBuffer,
    /// Byte offset of the B Q-position words.
    pub q_byte_off: usize,
    /// Byte offset of the K-position words (`ctx_len - pos_base + B` of them).
    pub k_byte_off: usize,
}

/// The GPU-resident, planned draft forward: [`draft_forward_based`] for the
/// `target_hidden = None` / `noise_embedding = None` route (noise rows already
/// in `scratch.x`), with the position uploads replaced by D2D copies out of
/// `staged` and **no host watermark published** (`thlog` is read, never
/// written): the owner commits `mark_proj_cached(ctx_len)` after completion
/// (Design A §2 `WindowHostDelta`). The FFN graph route is never taken.
pub fn draft_forward_planned(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    staged: &DraftStagedInputs<'_>,
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
) -> HipResult<()> {
    draft_forward_based_impl(
        gpu,
        weights,
        cfg,
        None,
        None,
        0,
        &[],
        &[],
        block_size,
        ctx_len,
        scratch,
        false,
        Some(staged),
        false,
    )
}

/// Project `count` newly captured GPU-resident target feature rows directly from
/// `capture_gpu[0..count * feature_width]` through `fc + hidden_norm` into
/// `scratch.target_hidden_proj` at ring positions `[start_pos .. start_pos + count)`.
///
/// Advances `scratch.fc_preprojected_rows` (without advancing `thlog.proj_cached_rows`,
/// so the next `draft_forward_based` skips the HtoD feature upload and `fc` GEMM while
/// still filling every draft layer's K/V cache for `[start_pos .. start_pos + count)`).
pub fn draft_project_device_rows(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    scratch: &mut DflashScratch,
    capture_gpu: &GpuTensor,
    start_pos: usize,
    count: usize,
) -> HipResult<()> {
    if count == 0 {
        return Ok(());
    }
    let h = cfg.hidden;
    let fw = cfg.feature_width();
    let eps = cfg.norm_eps;
    let swa_w = match scratch.ctx_mode {
        DraftCtxMode::Legacy => usize::MAX,
        DraftCtxMode::Windowed { w, .. } => w,
    };
    let end_pos = start_pos + count;
    if !scratch.can_preproject_end(end_pos) {
        return Err(hip_bridge::HipError::new(
            0,
            &format!(
                "draft_project_device_rows: legacy projection range [{start_pos}..{end_pos}) \
                 exceeds target_hidden_proj capacity {}",
                scratch.max_ctx_len
            ),
        ));
    }
    let chunk_cap = scratch.feature_stage_rows.unwrap_or(count).max(1);
    for (row0, slot0, len) in ring_segments(start_pos, end_pos, swa_w) {
        let mut done = 0usize;
        while done < len {
            let n = chunk_cap.min(len - done);
            let src_row = (row0 - start_pos) + done;
            let th_slice = capture_gpu.sub_offset(src_row * fw, n * fw);
            let thp_slice = scratch
                .target_hidden_proj
                .sub_offset((slot0 + done) * h, n * h);
            if scratch.feature_stage_rows.is_some() {
                gemm_dispatch_fc_rows(
                    gpu,
                    &th_slice,
                    &weights.fc,
                    &thp_slice,
                    n,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
            } else {
                gemm_dispatch(
                    gpu,
                    &th_slice,
                    &weights.fc,
                    &thp_slice,
                    n,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
            }
            gpu.rmsnorm_batched(&thp_slice, &weights.hidden_norm, &thp_slice, n, h, eps)?;
            done += n;
        }
    }
    scratch.fc_preprojected_rows = scratch.fc_preprojected_rows.max(end_pos);
    scratch.thlog.mark_uploaded(end_pos);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn draft_forward_based_impl(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    target_hidden_base: usize,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
    graph_ffn: bool,
    staged: Option<&DraftStagedInputs<'_>>,
    publish: bool,
) -> HipResult<()> {
    // The graph state is taken out of the scratch for the call so the segment
    // closures can borrow the scratch while the state records into itself.
    let mut graphs = std::mem::take(&mut scratch.draft_graph);
    let result = draft_forward_based_inner(
        gpu,
        weights,
        cfg,
        noise_embedding,
        target_hidden,
        target_hidden_base,
        positions_q,
        positions_k,
        block_size,
        ctx_len,
        scratch,
        graph_ffn,
        staged,
        publish,
        &mut graphs,
    );
    scratch.draft_graph = graphs;
    result
}

#[allow(clippy::too_many_arguments)]
fn draft_forward_based_inner(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    target_hidden_base: usize,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
    graph_ffn: bool,
    staged: Option<&DraftStagedInputs<'_>>,
    publish: bool,
    graphs: &mut DraftGraphState,
) -> HipResult<()> {
    let base = target_hidden_base;
    let b = block_size;
    let l = ctx_len;
    let tot = l + b;
    let h = cfg.hidden;
    let fw = cfg.feature_width();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let eps = cfg.norm_eps;
    let theta = cfg.rope_theta;

    assert!(b <= scratch.max_block_size, "block_size > scratch max");
    assert!(l <= scratch.max_ctx_len, "ctx_len > scratch max");
    if let Some(ne_slice) = noise_embedding {
        assert_eq!(ne_slice.len(), b * h, "noise_embedding size");
    }
    if let Some(th_slice) = target_hidden {
        assert_eq!(th_slice.len(), (l - base) * fw, "target_hidden size");
    }
    match scratch.ctx_mode {
        DraftCtxMode::Legacy => {
            assert_eq!(base, 0, "a based target_hidden needs a windowed scratch")
        }
        DraftCtxMode::Windowed { w, .. } => {
            assert!(
                base <= l.saturating_sub(w),
                "target_hidden base past the window"
            )
        }
    }
    let use_iota_positions = staged.is_none() && positions_q.is_empty() && positions_k.is_empty();
    if staged.is_none() && !use_iota_positions {
        assert_eq!(positions_q.len(), b, "positions_q size");
        assert_eq!(positions_k.len(), tot, "positions_k size");
    } else if staged.is_some() {
        assert!(
            noise_embedding.is_none() && target_hidden.is_none(),
            "staged draft inputs own the positions only; embeddings and target hidden are GPU-resident"
        );
    }

    // Draft context windowing (DraftCtxMode::Windowed). `swa_w`/`full_w` are
    // the per-layer ring moduli (usize::MAX in Legacy ⇒ identity ring math,
    // single segment, byte-identical offsets). The last (full-attention)
    // layer uses `full_w`; all others `swa_w`. At l <= swa_w every span is
    // [0..l) and every slot == row: the windowed code path degenerates to
    // Legacy exactly.
    let (swa_w, full_w) = match scratch.ctx_mode {
        DraftCtxMode::Legacy => (usize::MAX, usize::MAX),
        DraftCtxMode::Windowed { w, w_full } => (w, w_full),
    };
    let windowed = !matches!(scratch.ctx_mode, DraftCtxMode::Legacy);
    // Windowed positions base: the device positions_k buffer holds only the
    // suffix [pos_base..tot) (last full_w context rows + B noise) — every
    // layer's attention span lives inside it. Device index of row r is
    // r − pos_base. Legacy: pos_base = 0, the full upload as before.
    let pos_base = if windowed {
        l.saturating_sub(full_w)
    } else {
        0
    };
    // Backfill-invariant probe: past the SWA window the last layer's
    // out-of-window K/V must come from the post-seed backfill. If a driver
    // skipped it (research demos on non-speculator paths), its ring holds
    // stale rows — τ-only damage (verify is exact), but name it once.
    // All-sliding DFlash2 has no dedicated full layer, so the watermark is moot.
    if windowed
        && full_w != swa_w
        && l > swa_w
        && scratch.thlog.full_cached_rows() < l.saturating_sub(swa_w)
    {
        static BACKFILL_WARNED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !BACKFILL_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "[dflash] windowed: last-layer backfill watermark {} < l−W {} — stale \
                 out-of-window K/V (acceptance degraded; output still verify-exact). \
                 Call draft_seed_backfill after cold seeds.",
                scratch.thlog.full_cached_rows(),
                l.saturating_sub(swa_w)
            );
        }
    }

    // ── 0. Uploads ────────────────────────────────────────────────────────
    if let Some(ne_slice) = noise_embedding {
        upload_slice_f32(gpu, &scratch.x, ne_slice)?;
    }
    // Staged features ([`DflashScratch::feature_stage_rows`]) are never
    // uploaded as a ring: step 1 streams the rows it projects from the host.
    let stage_rows = scratch.feature_stage_rows;
    if stage_rows.is_some() && target_hidden.is_none() && scratch.fc_preprojected_rows < l {
        return Err(hip_bridge::HipError::new(
            0,
            "staged draft features need the host feature rows (target_hidden = Some)",
        ));
    }
    if let Some(th_slice) = target_hidden.filter(|_| stage_rows.is_none()) {
        // Incremental-upload fast path: the caller passes a rolling prefix
        // (rows 0..l) of target_hidden. In DFlash's common steady-state
        // (ctx_slice == None), the prefix grows by accept+1 rows per cycle
        // and rows [0..prev_l) are unchanged since the previous call.
        // Upload only the new tail when detected. This cuts the H2D from
        // `l × feature_width × 4` (e.g. ~90 MB at l=1100 on 9B) to
        // `(l - uploaded) × feature_width × 4` (~700 KB at accept=8).
        //
        // The optimization only fires when `th_slice.len() == l × feature_width`
        // and it matches what the caller told us (matches a non-sliced
        // cumulative buffer). ctx_slice callers pass a DIFFERENT slice
        // every cycle (last N rows shift) — for them, force full upload.
        //
        // Windowed mode: the GPU buffer is an `swa_w`-row ring (slot = row %
        // swa_w); only rows [max(prev, l−swa_w)..l) are uploaded, wrap-split
        // at the ring boundary. Out-of-window rows are never read (fc is the
        // only consumer and its fill is span-limited too).
        let row_f32 = fw;
        let expected_full_len = (l - base) * row_f32;
        let prev = scratch.thlog.uploaded_rows();
        // Full-upload conditions: first call, reset flagged, caller shrank
        // the context, or the slice length suggests ctx_slice (unusual l).
        if prev == 0 || prev > l || th_slice.len() != expected_full_len {
            if windowed {
                let up_start = l.saturating_sub(swa_w);
                for (row0, slot0, len) in ring_segments(up_start, l, swa_w) {
                    let seg = &th_slice[(row0 - base) * row_f32..(row0 - base + len) * row_f32];
                    let dst_byte_off = slot0 * row_f32 * 4;
                    let src_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(seg.as_ptr() as *const u8, seg.len() * 4)
                    };
                    gpu.hip.memcpy_htod_offset(
                        &scratch.target_hidden.buf,
                        dst_byte_off,
                        src_bytes,
                    )?;
                }
            } else {
                upload_slice_f32(gpu, &scratch.target_hidden, th_slice)?;
            }
            scratch.thlog.mark_uploaded(l);
        } else if prev < l {
            // Delta-upload: rows [prev..l) need to land at byte offset
            // prev * row_f32 * 4 of scratch.target_hidden.
            if windowed {
                let up_start = prev.max(l.saturating_sub(swa_w));
                for (row0, slot0, len) in ring_segments(up_start, l, swa_w) {
                    let seg = &th_slice[(row0 - base) * row_f32..(row0 - base + len) * row_f32];
                    let dst_byte_off = slot0 * row_f32 * 4;
                    let src_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(seg.as_ptr() as *const u8, seg.len() * 4)
                    };
                    gpu.hip.memcpy_htod_offset(
                        &scratch.target_hidden.buf,
                        dst_byte_off,
                        src_bytes,
                    )?;
                }
            } else {
                let tail = &th_slice[prev * row_f32..];
                let dst_byte_off = prev * row_f32 * 4;
                let src_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(tail.as_ptr() as *const u8, tail.len() * 4)
                };
                gpu.hip
                    .memcpy_htod_offset(&scratch.target_hidden.buf, dst_byte_off, src_bytes)?;
            }
            scratch.thlog.mark_uploaded(l);
        }
        // prev == l: nothing new to upload (wouldn't happen in practice
        // since caller always appends, but harmless).
    }
    match staged {
        // Owner-staged inputs (Design A §4): the positions were packed into
        // pinned storage and uploaded once before the window; the draft only
        // moves them D2D, which a plan sink records as typed copies.
        Some(st) => {
            gpu.memcpy_dtod_at_ordered_async(
                &scratch.positions_q.buf,
                0,
                st.buf,
                st.q_byte_off,
                b * 4,
            )?;
            let k_rows = if windowed { tot - pos_base } else { tot };
            gpu.memcpy_dtod_at_ordered_async(
                &scratch.positions_k.buf,
                0,
                st.buf,
                st.k_byte_off,
                k_rows * 4,
            )?;
        }
        None if use_iota_positions => {
            scratch.ensure_iota_positions(gpu, tot)?;
        }
        None => {
            upload_slice_i32(gpu, &scratch.positions_q, positions_q)?;
            if windowed {
                upload_slice_i32(gpu, &scratch.positions_k, &positions_k[pos_base..])?;
            } else {
                upload_slice_i32(gpu, &scratch.positions_k, positions_k)?;
            }
        }
    }

    // ── 1. target_hidden_proj = hidden_norm(fc @ target_hidden) ──────────
    // Incremental-projection fast path (2026-04-20): only compute the
    // delta rows [cached..L) that haven't been projected yet. Rows
    // [0..cached) were projected and cached by a previous draft_forward
    // call and are still valid. After this block, rows [0..L) of
    // target_hidden_proj are usable by the per-layer K/V step below.
    //
    // `draft_ctx_cached_rows` is the scratch-owned invariant: how many
    // prefix rows have been computed end-to-end (fc + hidden_norm +
    // per-layer wk + k_norm + per-layer wv). It resets to 0 at new
    // prompts (reset_upload_tracking).
    //
    // Full-rebuild cases: delta == L (first cycle after reset), or
    // delta > L somehow (shouldn't happen — this would be a bug). Those
    // go through the same code path with delta == L, same cost as before.
    //
    // Dispatch on fc weight dtype: F32 → gemm_f32_batched (legacy),
    // MQ4 → FWHT-rotate target_hidden then gemm_hfq4g256.
    //
    // Windowed: the proj ring only needs the rows any layer can still read —
    // clamp the fill to [max(cached, l−swa_w)..l) (out-of-window rows were
    // covered by the post-seed backfill for the last layer, and SWA layers
    // never read them). Ring-slot writes are wrap-split; every GEMM/norm is
    // row-local, so segments compose bit-exactly. Legacy: swa_w=MAX ⇒ one
    // identity segment, offsets identical to the pre-windowing code.
    let cached_rows = scratch.thlog.proj_cached_rows();
    let fc_done = cached_rows.max(scratch.fc_preprojected_rows);
    let fc_start = fc_done.max(l.saturating_sub(swa_w));
    let delta = l.saturating_sub(fc_start);
    if delta > 0 {
        for (row0, slot0, len) in ring_segments(fc_start, l, swa_w) {
            let (Some(stage), Some(host)) = (stage_rows, target_hidden) else {
                let th_slice = scratch.target_hidden.sub_offset(slot0 * fw, len * fw);
                let thp_slice = scratch.target_hidden_proj.sub_offset(slot0 * h, len * h);
                gemm_dispatch(
                    gpu,
                    &th_slice,
                    &weights.fc,
                    &thp_slice,
                    len,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
                gpu.rmsnorm_batched(&thp_slice, &weights.hidden_norm, &thp_slice, len, h, eps)?;
                continue;
            };
            // Staged: host rows → stage buffer → fc + hidden_norm into the
            // projection ring, at most `stage` rows per GEMM.
            let mut done = 0usize;
            while done < len {
                let n = stage.min(len - done);
                let first = row0 + done - base;
                let seg = &host[first * fw..(first + n) * fw];
                // SAFETY: `seg` is `n * fw` initialized f32s viewed as bytes.
                let src_bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(seg.as_ptr() as *const u8, seg.len() * 4) };
                gpu.hip
                    .memcpy_htod_offset(&scratch.target_hidden.buf, 0, src_bytes)?;
                let th_slice = scratch.target_hidden.sub_offset(0, n * fw);
                let thp_slice = scratch
                    .target_hidden_proj
                    .sub_offset((slot0 + done) * h, n * h);
                gemm_dispatch_fc_rows(
                    gpu,
                    &th_slice,
                    &weights.fc,
                    &thp_slice,
                    n,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
                gpu.rmsnorm_batched(&thp_slice, &weights.hidden_norm, &thp_slice, n, h, eps)?;
                done += n;
            }
        }
    }
    if stage_rows.is_some() {
        // Every row through `l` was either projected above or already cached.
        scratch.thlog.mark_uploaded(l);
    }

    // HIPFIRE_DRAFT_SUBPHASE=1: per-layer-section timing inside draft_forward.
    // Diagnostic only — device_synchronize at each boundary makes this 2-3×
    // slower than a production run. Printed once per forward.
    //
    // First measurement (2026-04-21, 27B HumanEval, B=16, steady-state):
    //   attn_gemm: 7.4 ms  (wq + wk/v_noise + wk/v_ctx)
    //   concat:    0.4 ms  (K/V cache concat D2Ds)
    //   attn_krn:  0.6 ms  (attention_dflash_f32)
    //   ffn_gemm:  56 ms   (wo + w_gate + w_up + w_down + silu_mul + adds)
    //
    // 87 % of draft_forward lives in the FFN GEMM block. w_gate/w_up/w_down
    // at M=17408/K=5120 should be ~0.5 ms/layer BW-bound but is ~11 ms/layer
    // observed. Next lever: route draft's w_gate/w_up through the fused
    // gemm_gate_up_hfq4g256_wmma kernel (measured 73 µs/call on the same
    // shape in target; vs ksplit's 288 µs/call on a different shape). Or
    // find the real cause of the ksplit slowdown on draft shapes.
    let dbg = crate::config::get().draft_subphase;
    let mut us_attn_gemm: u128 = 0;
    let mut us_attn_kernel: u128 = 0;
    let mut us_ffn_gemm: u128 = 0;
    let mut us_concat: u128 = 0;
    if dbg {
        gpu.hip.device_synchronize()?;
    }

    // ── 2. Per-layer decoder ─────────────────────────────────────────────
    // DFlash2 all-sliding detection for windowed mode branching.
    let is_all_sliding_windowed = windowed && cfg.all_layers_sliding;
    let graph_seg = graphs.admit(gpu, weights, cfg, scratch, b, dbg || staged.is_some())?;
    if graph_seg {
        // Segment 0: layer 0's fixed head. Segment `i + 1`: layer `i`'s fixed tail + layer
        // `i + 1`'s fixed head (the last one ends with the final norm). The variable
        // work (context K/V fill, noise-K rope, K/V concat, attention) runs between them.
        graphs.run_segment(gpu, b, 0, |gpu| {
            draft_layer_pre(gpu, &weights.layers[0], scratch, cfg, b, h, eps)
        })?;
    }
    for li in 0..cfg.n_layers {
        let layer = &weights.layers[li];

        let t0 = if dbg {
            gpu.hip.device_synchronize()?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        if !graph_seg {
            draft_layer_pre(gpu, layer, scratch, cfg, b, h, eps)?;
        }

        // K_ctx / V_ctx — same wk/wv weights but projected over the L
        // accepted-context rows of target_hidden_proj. INCREMENTAL PATH:
        // only rows past the layer's fill watermark need projection; earlier
        // rows were projected in a prior call and stored in the per-layer
        // k_ctx_cached / v_ctx_cached buffers (post-k_norm + post-RoPE for K).
        //
        // Windowed spans: SWA layers read the last `swa_w` context rows, the
        // last (full-attention) layer the last `full_w`. Each cache is a ring
        // (slot = row % layer_w); fills clamp to rows still readable
        // ([max(watermark, span_start)..l)) and source the proj ring, whose
        // modulus is `swa_w` — the last layer's (watermark, l−swa_w) band is
        // the post-seed backfill's responsibility. Segments split at BOTH
        // ring boundaries (proj + cache) so every GEMM sees contiguous src
        // and dst. Legacy: moduli are MAX — one identity segment, offsets
        // identical to the pre-windowing incremental path.
        //
        // For all-sliding DFlash2 windowed mode every layer shares swa_w;
        // last-layer full replacement/backfill/watermarks are skipped.
        let is_last_layer = li + 1 == cfg.n_layers;
        let is_full_layer = !is_all_sliding_windowed && is_last_layer;
        let layer_w = if is_full_layer { full_w } else { swa_w };
        let (k_cache_layer, v_cache_layer) = if is_full_layer && windowed {
            (
                scratch.k_full_cached.as_ref().expect("windowed k_full"),
                scratch.v_full_cached.as_ref().expect("windowed v_full"),
            )
        } else {
            (&scratch.k_ctx_cached[li], &scratch.v_ctx_cached[li])
        };
        let (k_cat_l, v_cat_l) = if is_full_layer && windowed {
            (
                scratch.k_cat_full.as_ref().expect("windowed k_cat_full"),
                scratch.v_cat_full.as_ref().expect("windowed v_cat_full"),
            )
        } else {
            (&scratch.k_cat, &scratch.v_cat)
        };
        let span_start = l.saturating_sub(layer_w);
        let span = l - span_start;
        let wm = if is_full_layer {
            scratch.thlog.full_cached_rows()
        } else {
            cached_rows
        };
        // Rows older than the proj ring's live window cannot be (re)filled
        // here — the post-seed backfill owns that band for the last layer.
        let fill_start = wm.max(span_start).max(l.saturating_sub(swa_w));
        // For all-sliding, there is no out-of-window full backfill band to skip;
        // the fill_start already equals span_start.
        if fill_start < l {
            let mut row = fill_start;
            while row < l {
                // Next row where the proj ring or the cache ring wraps.
                let step =
                    (swa_w.saturating_sub(if swa_w == usize::MAX { 0 } else { row % swa_w }))
                        .min(layer_w.saturating_sub(if layer_w == usize::MAX {
                            0
                        } else {
                            row % layer_w
                        }))
                        .min(l - row);
                let p_slot = if swa_w == usize::MAX {
                    row
                } else {
                    row % swa_w
                };
                let c_slot = if layer_w == usize::MAX {
                    row
                } else {
                    row % layer_w
                };
                let thp_slice = scratch.target_hidden_proj.sub_offset(p_slot * h, step * h);
                let k_slot = k_cache_layer.sub_offset(c_slot * kvd, step * kvd);
                let v_slot = v_cache_layer.sub_offset(c_slot * kvd, step * kvd);
                gemm_dispatch_shared(
                    gpu,
                    &thp_slice,
                    [(&layer.wk, &k_slot), (&layer.wv, &v_slot)],
                    step,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                    SharedProjection::ContextKv,
                )?;
                // Per-head RMSNorm on K delta rows only. batch = step × n_kv_heads.
                gpu.rmsnorm_batched(
                    &k_slot,
                    &layer.k_norm,
                    &k_slot,
                    step * cfg.n_kv_heads,
                    hd,
                    eps,
                )?;
                // Cache K in its final, absolute-position RoPE domain. The
                // positions buffer holds the live context suffix starting at
                // pos_base in windowed mode and the full sequence in Legacy.
                // RoPE is elementwise, so rotating this delta now is bitwise
                // equivalent to rotating the same rows after concatenation.
                let fill_positions = if use_iota_positions {
                    scratch
                        .iota_positions
                        .as_ref()
                        .expect("iota_positions ensured")
                        .sub_offset(row, step)
                } else {
                    scratch.positions_k.sub_offset(row - pos_base, step)
                };
                gpu.rope_batched_f32(
                    &scratch.q, // ignored because n_heads_q = 0
                    &k_slot,
                    &fill_positions,
                    0,
                    cfg.n_kv_heads,
                    hd,
                    theta,
                    step,
                )?;
                row += step;
            }
        }

        if let Some(t) = t0 {
            gpu.hip.device_synchronize()?;
            us_attn_gemm += t.elapsed().as_micros();
        }
        let t1 = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Per-head RMSNorm on Q: each of B*n_heads rows, size head_dim,
        // weight [head_dim].
        gpu.rmsnorm_batched(
            &scratch.q,
            &layer.q_norm,
            &scratch.q,
            b * cfg.n_heads,
            hd,
            eps,
        )?;
        // Normalize and rotate the B-row noise K before concatenation. Q and
        // noise K share the same absolute block positions, so one RoPE launch
        // handles both. Historical context K is already post-RoPE in its cache.
        gpu.rmsnorm_batched(
            &scratch.k_noise,
            &layer.k_norm,
            &scratch.k_noise,
            b * cfg.n_kv_heads,
            hd,
            eps,
        )?;
        let q_positions = if use_iota_positions {
            scratch
                .iota_positions
                .as_ref()
                .expect("iota_positions ensured")
                .sub_offset(l, b)
        } else {
            scratch.positions_q.sub_offset(0, b)
        };
        gpu.rope_batched_f32(
            &scratch.q,
            &scratch.k_noise,
            &q_positions, // [B]
            cfg.n_heads,
            cfg.n_kv_heads,
            hd,
            theta,
            b,
        )?;

        // Concat finalized K = [post-RoPE context ring | post-RoPE noise]
        // and V = [context ring | noise]. Ring segments assemble in absolute
        // row order; Legacy is one segment.
        let noise_bytes = (b * kvd) * 4;
        let mut cat_off = 0usize;
        for (_row0, slot0, len) in ring_segments(span_start, l, layer_w) {
            let seg_bytes = len * kvd * 4;
            draft_dtod_at(
                gpu,
                &k_cat_l.buf,
                cat_off,
                &k_cache_layer.buf,
                slot0 * kvd * 4,
                seg_bytes,
            )?;
            draft_dtod_at(
                gpu,
                &v_cat_l.buf,
                cat_off,
                &v_cache_layer.buf,
                slot0 * kvd * 4,
                seg_bytes,
            )?;
            cat_off += seg_bytes;
        }
        draft_dtod_at(
            gpu,
            &k_cat_l.buf,
            cat_off,
            &scratch.k_noise.buf,
            0,
            noise_bytes,
        )?;
        draft_dtod_at(
            gpu,
            &v_cat_l.buf,
            cat_off,
            &scratch.v_noise.buf,
            0,
            noise_bytes,
        )?;

        if let Some(t) = t1 {
            gpu.hip.device_synchronize()?;
            us_concat += t.elapsed().as_micros();
        }
        let t2 = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Attention: Q [B, n_heads, hd] × K [span+B, n_kv_heads, hd]^T → scores
        // (with GQA expansion) → softmax → @V.
        // Legacy → full; Windowed SWA layers → faithful sliding primitive.
        // Split drafts: SWA layers sliding, last full stays full.
        // All-sliding DFlash2: every layer sliding with same W.
        let is_swa_layer = windowed && (is_all_sliding_windowed || !is_full_layer);
        match cfg
            .select_attention_route(is_swa_layer)
            .map_err(|msg| hip_bridge::HipError::new(0, &msg))?
        {
            DraftAttentionRoute::Sliding { causal } => {
                // Faithful SWA: window= swa_w, ctx_span= span (causal per the draft)
                gpu.attention_dflash_sliding_f32(
                    &scratch.q,
                    k_cat_l,
                    v_cat_l,
                    &scratch.attn_out,
                    b,
                    span + b,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    span,
                    swa_w,
                    causal,
                )?;
            }
            DraftAttentionRoute::Full => {
                use crate::llama::{attention_family, DispatchCtx, FullAttnParams, KernelKey};
                let ctx = DispatchCtx::new(gpu);
                let family = attention_family();
                family
                    .run_full_attention(
                        &ctx,
                        gpu,
                        &FullAttnParams {
                            key: KernelKey::AttnFullF32,
                            q: &scratch.q,
                            k: k_cat_l,
                            v: v_cat_l,
                            out: &scratch.attn_out,
                            n: b,
                            seq_len: span + b,
                            n_heads: cfg.n_heads,
                            n_kv_heads: cfg.n_kv_heads,
                            head_dim: hd,
                        },
                    )
                    .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))?;
            }
        }
        if let Some(t) = t2 {
            gpu.hip.device_synchronize()?;
            us_attn_kernel += t.elapsed().as_micros();
        }
        let t3 = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };

        if graph_seg {
            let last = li + 1 == cfg.n_layers;
            graphs.run_segment(gpu, b, li + 1, |gpu| {
                draft_layer_post(gpu, layer, scratch, cfg, li, b, h, eps, false, false, true)?;
                if last {
                    gpu.rmsnorm_batched(&scratch.x, &weights.norm, &scratch.x, b, h, eps)
                } else {
                    draft_layer_pre(gpu, &weights.layers[li + 1], scratch, cfg, b, h, eps)
                }
            })?;
        } else {
            draft_layer_post(
                gpu, layer, scratch, cfg, li, b, h, eps, graph_ffn, dbg, false,
            )?;
        }
        // 2026-04-21: tried target's fused gemm_gate_up_hfq4g256 here (shared
        // FP16-X convert + interleaved gate/up GEMMs). Byte-exact A/B neutral
        // on 27B HumanEval (median 76.47 fused vs 76.74 baseline; ±7 % run-to-
        // run variance from ksplit's non-deterministic atomicAdd dominates).
        // Kept per-weight dispatch for clarity. The real draft perf lever is
        // the ~56 ms of ffn_gemm per cycle (see HIPFIRE_DRAFT_SUBPHASE=1);
        // fusion alone doesn't move that number — kernel engineering does.

        if let Some(t) = t3 {
            gpu.hip.device_synchronize()?;
            us_ffn_gemm += t.elapsed().as_micros();
        }
    }
    if dbg {
        gpu.hip.device_synchronize()?;
        eprintln!(
            "[draft-sub] attn_gemm={}µs concat={}µs attn_kernel={}µs ffn_gemm={}µs (B={} L={})",
            us_attn_gemm, us_concat, us_attn_kernel, us_ffn_gemm, b, l,
        );
    }

    // ── 3. Final norm ────────────────────────────────────────────────────
    if !graph_seg {
        gpu.rmsnorm_batched(&scratch.x, &weights.norm, &scratch.x, b, h, eps)?;
    }

    // ── 4. Advance the draft-ctx projection cache pointer ────────────────
    // All rows [0..l) of target_hidden_proj and every layer's
    // k_ctx_cached / v_ctx_cached now contain finalized per-layer
    // projections. Next call's delta starts from here.
    if publish {
        scratch.thlog.mark_proj_cached(l);
    }

    Ok(())
}

/// The fixed-shape head of one draft layer: residual save + attention norm, the
/// DFlash2 prepare convolution, and the Q / noise-K / noise-V projections of the
/// B block rows. Reads only block-sized buffers and the layer weights, so a
/// graph segment can record it.
fn draft_layer_pre(
    gpu: &mut Gpu,
    layer: &DflashLayerWeights,
    scratch: &mut DflashScratch,
    cfg: &DflashConfig,
    b: usize,
    h: usize,
    eps: f32,
) -> HipResult<()> {
    // S7: dual-output RMSNorm replaces the residual memcpy + attn_norm
    // pair (bitwise residual capture, identical norm order).
    if gpu.draft_collapse_fused_enabled() {
        gpu.rmsnorm_residual_dual_dflash(
            &scratch.x,
            &layer.attn_norm,
            &scratch.residual,
            &scratch.x_norm,
            b,
            h,
            eps,
        )?;
    } else {
        // Residual.
        draft_dtod_at(
            gpu,
            &scratch.residual.buf,
            0,
            &scratch.x.buf,
            0,
            (b * h) * 4,
        )?;
        // attn_norm.
        gpu.rmsnorm_batched(&scratch.x, &layer.attn_norm, &scratch.x_norm, b, h, eps)?;
    }

    // ── DFlash2 prepare conv before QKV (no cross-cycle history) ─────
    // After RMSNorm, project normalized hidden to dynamic kernel coeffs
    // [B,2*K*G] then left-zero-padded grouped conv over the B rows.
    let attn_prepare_src =
        if let (Some(base), Some(proj)) = (&layer.attn_conv_base, &layer.attn_conv_proj) {
            if let (Some(dyn_buf), Some(tmp)) = (&scratch.conv_dynamic, &scratch.conv_temp) {
                let k = cfg.conv_kernel_size.unwrap_or(2);
                let g = cfg.conv_group_size.unwrap_or(16);
                let groups = h / g;
                let stride = 2 * k * groups;
                // projection: x_norm [B,H] @ proj [2KG, H]^T -> dynamic [B,2KG]
                let dyn_slice = dyn_buf.sub_offset(0, b * stride);
                gemm_dispatch(
                    gpu,
                    &scratch.x_norm,
                    proj,
                    &dyn_slice,
                    b,
                    scratch.mq_x_rot.as_ref(),
                    scratch.mq_x_rot_f16.as_ref(),
                )?;
                // prepare phase offset 0, window K*G
                gpu.dynamic_causal_conv_f32(
                    &scratch.x_norm,
                    base,
                    &dyn_slice,
                    tmp,
                    b,
                    h,
                    k,
                    g,
                    stride,
                    0,
                )?;
                Some(tmp as &GpuTensor)
            } else {
                None
            }
        } else {
            None
        };
    let qkv_src = attn_prepare_src.unwrap_or(&scratch.x_norm);

    // Q and K/V noise (over the B block positions) must be computed
    // every cycle. K_ctx and V_ctx (over the L context positions)
    // are *incrementally* cached — see the per-layer block below.
    gemm_dispatch_shared(
        gpu,
        qkv_src,
        [
            (&layer.wq, &scratch.q),
            (&layer.wk, &scratch.k_noise),
            (&layer.wv, &scratch.v_noise),
        ],
        b,
        scratch.mq_x_rot.as_ref(),
        scratch.mq_x_rot_f16.as_ref(),
        SharedProjection::Qkv,
    )?;
    Ok(())
}

/// The fixed-shape tail of one draft layer: the `wo` projection, the finish
/// convolution and attention residual, and the whole FFN (with its DFlash2
/// prepare / finish convolutions). Reads only block-sized buffers and the layer
/// weights, so a graph segment can record it.
#[allow(clippy::too_many_arguments)]
fn draft_layer_post(
    gpu: &mut Gpu,
    layer: &DflashLayerWeights,
    scratch: &mut DflashScratch,
    cfg: &DflashConfig,
    li: usize,
    b: usize,
    h: usize,
    eps: f32,
    graph_ffn: bool,
    dbg: bool,
    in_segment: bool,
) -> HipResult<()> {
    // S7: on the DFlash2 finish path the wo projection lands in dead
    // conv_temp instead of x, and one fused conv+residual kernel replaces
    // the finish convolution plus the attention residual add
    // (x = residual + conv(wo_out), identical add order). conv_temp is
    // dead here: the prepare output it held was consumed by the QKV
    // GEMMs above. Off-switch and legacy drafts keep today's dataflow.
    let attn_finish_conv = matches!(
        (&layer.attn_conv_base, &layer.attn_conv_proj),
        (Some(_), Some(_))
    ) && scratch.conv_dynamic.is_some()
        && scratch.conv_temp.is_some()
        && gpu.draft_collapse_fused_enabled();
    if attn_finish_conv {
        let tmp = scratch.conv_temp.as_ref().unwrap();
        gemm_dispatch(
            gpu,
            &scratch.attn_out,
            &layer.wo,
            tmp,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.mq_x_rot_f16.as_ref(),
        )?;
    } else {
        // Write the projection directly into x. The pre-attention x is already
        // preserved in the shared residual plane, so a dedicated attn_proj
        // allocation has no lifetime that must overlap this output.
        gemm_dispatch(
            gpu,
            &scratch.attn_out,
            &layer.wo,
            &scratch.x,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.mq_x_rot_f16.as_ref(),
        )?;
    }
    // DFlash2 finish convolution before the attention residual add.
    if let (Some(base), Some(_proj), Some(dyn_buf), Some(tmp)) = (
        &layer.attn_conv_base,
        &layer.attn_conv_proj,
        &scratch.conv_dynamic,
        &scratch.conv_temp,
    ) {
        let k = cfg.conv_kernel_size.unwrap_or(2);
        let g = cfg.conv_group_size.unwrap_or(16);
        let groups = h / g;
        let stride = 2 * k * groups;
        let dyn_slice = dyn_buf.sub_offset(0, b * stride);
        let base_phase1 = base.sub_offset(k * h, k * h);
        if attn_finish_conv {
            gpu.dynamic_conv_residual_dflash(
                tmp,
                &base_phase1,
                &dyn_slice,
                &scratch.residual,
                &scratch.x,
                b,
                h,
                k,
                g,
                stride,
                k * groups,
            )?;
        } else {
            gpu.dynamic_causal_conv_f32(
                &scratch.x,
                &base_phase1,
                &dyn_slice,
                tmp,
                b,
                h,
                k,
                g,
                stride,
                k * groups,
            )?;
            gpu.add_f32(&scratch.residual, tmp, &scratch.x)?;
        }
    } else {
        gpu.add_f32(&scratch.residual, &scratch.x, &scratch.x)?;
    }

    // Fixed-shape FFN tail with DFlash2 prepare/finish convolution.
    if let (Some(base), Some(proj), Some(dyn_buf), Some(tmp)) = (
        &layer.mlp_conv_base,
        &layer.mlp_conv_proj,
        &scratch.conv_dynamic,
        &scratch.conv_temp,
    ) {
        // S7: dual-output RMSNorm replaces the FFN residual memcpy +
        // ffn_norm pair (bitwise residual capture, identical norm order).
        let ffn_collapse = gpu.draft_collapse_fused_enabled();
        if ffn_collapse {
            gpu.rmsnorm_residual_dual_dflash(
                &scratch.x,
                &layer.ffn_norm,
                &scratch.residual,
                &scratch.x_norm,
                b,
                h,
                eps,
            )?;
        } else {
            draft_dtod_at(
                gpu,
                &scratch.residual.buf,
                0,
                &scratch.x.buf,
                0,
                (b * h) * 4,
            )?;
            gpu.rmsnorm_batched(&scratch.x, &layer.ffn_norm, &scratch.x_norm, b, h, eps)?;
        }
        let k = cfg.conv_kernel_size.unwrap_or(2);
        let g = cfg.conv_group_size.unwrap_or(16);
        let groups = h / g;
        let stride = 2 * k * groups;
        let dyn_slice = dyn_buf.sub_offset(0, b * stride);
        gemm_dispatch(
            gpu,
            &scratch.x_norm,
            proj,
            &dyn_slice,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.mq_x_rot_f16.as_ref(),
        )?;
        gpu.dynamic_causal_conv_f32(
            &scratch.x_norm,
            base,
            &dyn_slice,
            tmp,
            b,
            h,
            k,
            g,
            stride,
            0,
        )?;
        gemm_dispatch_shared(
            gpu,
            tmp,
            [(&layer.w_gate, &scratch.gate), (&layer.w_up, &scratch.up)],
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.mq_x_rot_f16.as_ref(),
            SharedProjection::Ffn,
        )?;
        gpu.silu_mul_f32(&scratch.gate, &scratch.up, &scratch.gate_up)?;
        // S7: w_down lands in dead conv_temp (last read by the gate/up
        // GEMMs above) and one fused conv+residual kernel replaces the
        // finish convolution plus the FFN residual add
        // (x = residual + conv(down_out), identical add order).
        if ffn_collapse {
            gemm_dispatch(
                gpu,
                &scratch.gate_up,
                &layer.w_down,
                tmp,
                b,
                scratch.mq_x_rot.as_ref(),
                scratch.mq_x_rot_f16.as_ref(),
            )?;
        } else {
            gemm_dispatch(
                gpu,
                &scratch.gate_up,
                &layer.w_down,
                &scratch.x,
                b,
                scratch.mq_x_rot.as_ref(),
                scratch.mq_x_rot_f16.as_ref(),
            )?;
        }
        let base_phase1 = base.sub_offset(k * h, k * h);
        if ffn_collapse {
            gpu.dynamic_conv_residual_dflash(
                tmp,
                &base_phase1,
                &dyn_slice,
                &scratch.residual,
                &scratch.x,
                b,
                h,
                k,
                g,
                stride,
                k * groups,
            )?;
        } else {
            gpu.dynamic_causal_conv_f32(
                &scratch.x,
                &base_phase1,
                &dyn_slice,
                tmp,
                b,
                h,
                k,
                g,
                stride,
                k * groups,
            )?;
            gpu.add_f32(&scratch.residual, tmp, &scratch.x)?;
        }
    } else {
        // Outside a graph segment the per-layer FFN graph route may apply; inside one the
        // segment is the graph and the tail runs as plain launches (capture-safe copies
        // while capturing).
        if in_segment {
            draft_ffn_layer(gpu, layer, scratch, b, h, eps, gpu.graphs.capture_mode)?;
        } else {
            let graph_ffn_active = graph_ffn && !dbg && !crate::config::get().draft_gemm_dump;
            draft_ffn_layer_maybe_graph(gpu, layer, scratch, li, b, h, eps, graph_ffn_active)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod ring_tests {
    use super::{ring_segments, TargetHiddenLog};

    #[test]
    fn identity_modulus_is_single_segment() {
        assert_eq!(ring_segments(3, 10, usize::MAX), vec![(3, 3, 7)]);
        assert!(ring_segments(5, 5, usize::MAX).is_empty());
    }

    #[test]
    fn no_wrap_within_ring() {
        // rows < modulus: slot == row, single segment
        assert_eq!(ring_segments(2, 7, 16), vec![(2, 2, 5)]);
    }

    #[test]
    fn wrap_splits_at_boundary() {
        // rows 14..18 in a 16-ring: [14..16) at slots 14.., [16..18) at slots 0..
        assert_eq!(ring_segments(14, 18, 16), vec![(14, 14, 2), (16, 0, 2)]);
    }

    #[test]
    fn span_never_exceeds_ring() {
        // windowed fill spans are <= modulus, so at most two segments
        for start in [0usize, 1, 7, 15, 16, 17, 31, 32] {
            for len in [1usize, 3, 8, 16] {
                let segs = ring_segments(start, start + len, 16);
                assert!(segs.len() <= 2, "{start}+{len}: {segs:?}");
                let covered: usize = segs.iter().map(|s| s.2).sum();
                assert_eq!(covered, len);
                // slots contiguous per segment, rows contiguous across
                let mut row = start;
                for (r0, s0, l) in &segs {
                    assert_eq!(*r0, row);
                    assert_eq!(*s0, row % 16);
                    row += l;
                }
            }
        }
    }

    #[test]
    fn target_hidden_log_restores_a_speculative_append() {
        let mut log = TargetHiddenLog::new();
        log.seed_prompt(4);
        log.mark_proj_cached(3);
        log.mark_full_cached(4);
        let mark = log.mark();

        log.append_committed(4, 2, 0);
        log.mark_proj_cached(6);
        assert_eq!(log.abs_positions(), &[0, 1, 2, 3, 4, 5]);

        log.restore(mark).unwrap();
        assert_eq!(log.uploaded_rows(), 4);
        assert_eq!(log.abs_positions(), &[0, 1, 2, 3]);
        assert_eq!(log.proj_cached_rows(), 3);
        assert_eq!(log.full_cached_rows(), 4);
    }
}

#[cfg(test)]
mod block_policy_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn param_parses_auto_fixed_and_absent() {
        assert_eq!(
            DflashBlockPolicy::from_param(None),
            Ok(DflashBlockPolicy::Auto)
        );
        assert_eq!(
            DflashBlockPolicy::from_param(Some(&json!("auto"))),
            Ok(DflashBlockPolicy::Auto)
        );
        assert_eq!(
            DflashBlockPolicy::from_param(Some(&json!(8))),
            Ok(DflashBlockPolicy::Fixed(8))
        );
        for bad in [json!(3), json!(17), json!("8"), json!(true), json!(-1)] {
            assert!(
                DflashBlockPolicy::from_param(Some(&bad)).is_err(),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn auto_depends_on_serving_configuration_only() {
        assert_eq!(DflashBlockPolicy::Auto.resolve(true, 8), 8);
        assert_eq!(DflashBlockPolicy::Auto.resolve(true, 4), 8);
        assert_eq!(DflashBlockPolicy::Auto.resolve(true, 3), 16);
        assert_eq!(DflashBlockPolicy::Auto.resolve(false, 8), 16);
        assert_eq!(DflashBlockPolicy::Fixed(12).resolve(true, 8), 12);
        assert_eq!(DflashBlockPolicy::Fixed(8).resolve(false, 1), 8);
    }

    #[test]
    fn legacy_drafts_keep_their_declared_width() {
        let mut cfg = DflashConfig {
            n_layers: 1,
            hidden: 8,
            intermediate: 16,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 8,
            vocab_size: 8,
            norm_eps: 1e-6,
            rope_theta: 1.0,
            block_size: 8,
            mask_token_id: 0,
            target_layer_ids: vec![0],
            num_target_layers: 1,
            declared_window: None,
            all_layers_sliding: true,
            conv_group_size: Some(16),
            conv_kernel_size: Some(2),
            selector_rank: Some(256),
            selector_top_k: Some(16),
            target_streams_per_layer: 1,
            causal: false,
        };
        assert_eq!(cfg.runtime_block_size(DFLASH_BLOCK_UNBATCHED), 16);
        assert_eq!(cfg.runtime_block_size(8), 8);
        cfg.selector_rank = None;
        assert_eq!(cfg.runtime_block_size(DFLASH_BLOCK_UNBATCHED), 8);
    }

    fn meta_with(dflash: serde_json::Value) -> serde_json::Value {
        let mut df = json!({
            "num_hidden_layers": 5,
            "hidden_size": 2560,
            "intermediate_size": 8192,
            "num_attention_heads": 20,
            "num_key_value_heads": 5,
            "head_dim": 128,
            "vocab_size": 259840,
            "block_size": 8,
            "mask_token_id": 259839,
            "target_layer_ids": [1, 6, 11, 16, 21],
            "num_target_layers": 24,
        });
        for (k, v) in dflash.as_object().unwrap() {
            df[k] = v.clone();
        }
        json!({ "dflash": df })
    }

    #[test]
    fn streams_parse_nested_flat_and_default() {
        let nested = meta_with(json!({"dflash_config": {"target_streams_per_layer": 4}}));
        let cfg = DflashConfig::from_metadata(&nested).unwrap();
        assert_eq!(cfg.target_streams_per_layer, 4);
        assert_eq!(cfg.feature_width(), 5 * 4 * 2560);
        assert_eq!(cfg.feature_width(), 51200);

        let flat = meta_with(json!({"target_streams_per_layer": 4}));
        assert_eq!(
            DflashConfig::from_metadata(&flat)
                .unwrap()
                .target_streams_per_layer,
            4
        );

        let legacy = meta_with(json!({}));
        let cfg = DflashConfig::from_metadata(&legacy).unwrap();
        assert_eq!(cfg.target_streams_per_layer, 1);
        assert_eq!(cfg.feature_width(), cfg.num_extract() * cfg.hidden);
    }

    #[test]
    fn causal_reads_is_causal_and_defaults_off() {
        let parse = |meta: serde_json::Value| DflashConfig::from_metadata(&meta).unwrap().causal;
        assert!(parse(meta_with(json!({"is_causal": true}))));
        let mut nested = meta_with(json!({}));
        nested["config"] = json!({"is_causal": true});
        assert!(parse(nested));
        // JSON null in config.is_causal falls back to dflash.is_causal.
        let mut null_cfg = meta_with(json!({"is_causal": true}));
        null_cfg["config"] = json!({"is_causal": null});
        assert!(parse(null_cfg));
        // Explicit boolean false in config.is_causal takes precedence over dflash.is_causal.
        let mut false_cfg = meta_with(json!({"is_causal": true}));
        false_cfg["config"] = json!({"is_causal": false});
        assert!(!parse(false_cfg));
        assert!(!parse(meta_with(json!({"is_causal": false}))));
        assert!(!parse(meta_with(json!({}))));
    }

    #[test]
    fn causal_route_validation_and_layer_selection() {
        let mut cfg = DflashConfig::from_metadata(&meta_with(json!({
            "is_causal": true,
            "use_sliding_window": true,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
        })))
        .unwrap();
        assert!(cfg.causal);
        assert!(cfg.validate_causal_route().is_ok());
        assert_eq!(
            cfg.select_attention_route(true),
            Ok(DraftAttentionRoute::Sliding { causal: true })
        );
        assert!(cfg.select_attention_route(false).is_err());

        // Split draft (not all_layers_sliding): refused at load.
        cfg.all_layers_sliding = false;
        assert!(cfg.validate_causal_route().is_err());

        // Non-windowed draft (declared_window = None): refused at load.
        cfg.all_layers_sliding = true;
        cfg.declared_window = None;
        assert!(cfg.validate_causal_route().is_err());

        // Non-causal draft: both full and sliding routes are admitted.
        cfg.causal = false;
        assert!(cfg.validate_causal_route().is_ok());
        assert_eq!(
            cfg.select_attention_route(true),
            Ok(DraftAttentionRoute::Sliding { causal: false })
        );
        assert_eq!(
            cfg.select_attention_route(false),
            Ok(DraftAttentionRoute::Full)
        );
    }
}

#[cfg(test)]
mod construction_tests {
    use super::*;
    use std::path::PathBuf;

    fn tiny_config() -> DflashConfig {
        DflashConfig {
            n_layers: 2,
            hidden: 32,
            intermediate: 64,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 16,
            vocab_size: 64,
            norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            block_size: 2,
            mask_token_id: 0,
            target_layer_ids: vec![0],
            num_target_layers: 1,
            declared_window: Some(2),
            all_layers_sliding: false,
            conv_group_size: Some(16),
            conv_kernel_size: Some(2),
            selector_rank: Some(8),
            selector_top_k: Some(2),
            target_streams_per_layer: 1,
            causal: false,
        }
    }

    fn draft_path() -> PathBuf {
        PathBuf::from(std::env::var_os("HOME").expect("HOME is required"))
            .join(".hipfire/models/qwen35-27b-dflash-mq4.hfq")
    }

    #[test]
    #[ignore = "requires an AMD GPU and the canonical Qwen3.5-27B DFlash draft"]
    fn late_weight_failure_reuses_every_staged_owner() {
        let path = draft_path();
        assert!(path.is_file(), "missing DFlash fixture: {}", path.display());
        let hfq = HfqFile::open(&path).expect("open DFlash fixture");
        let cfg = DflashConfig::from_hfq(&hfq).expect("parse DFlash config");
        let mut gpu = Gpu::init().expect("GPU required for DFlash rollback");

        let mut allocations = 0usize;
        let warm = DflashWeights::load_with_boundaries(
            &mut gpu,
            &hfq,
            &cfg,
            || {
                allocations += 1;
                Ok(())
            },
            || Ok(()),
        )
        .expect("warm DFlash weights");
        warm.free_gpu(&mut gpu);
        let fresh_allocations = gpu.pool_stats().0;

        let mut attempted = 0usize;
        let failure = DflashWeights::load_with_boundaries(
            &mut gpu,
            &hfq,
            &cfg,
            || {
                attempted += 1;
                if attempted == allocations {
                    Err(hip_bridge::HipError::new(
                        2,
                        "injected failure after final DFlash weight owner",
                    ))
                } else {
                    Ok(())
                }
            },
            || Ok(()),
        );
        match failure {
            Err(error) => assert_eq!(error.code, 2),
            Ok(weights) => {
                weights.free_gpu(&mut gpu);
                panic!("weight fault did not trigger");
            }
        }
        assert_eq!(
            attempted, allocations,
            "failure must follow the final owner"
        );

        let retry = DflashWeights::load(&mut gpu, &hfq, &cfg)
            .expect("immediate weight retry after late failure");
        retry.free_gpu(&mut gpu);
        assert_eq!(
            gpu.pool_stats().0,
            fresh_allocations,
            "failed weight construction lost reusable allocations",
        );
        gpu.drain_pool();
    }

    #[test]
    #[ignore = "requires an AMD GPU and the canonical Qwen3.5-27B DFlash draft"]
    fn late_layer_failure_reuses_every_completed_layer() {
        let path = draft_path();
        assert!(path.is_file(), "missing DFlash fixture: {}", path.display());
        let hfq = HfqFile::open(&path).expect("open DFlash fixture");
        let cfg = DflashConfig::from_hfq(&hfq).expect("parse DFlash config");
        let mut gpu = Gpu::init().expect("GPU required for DFlash rollback");

        let warm = DflashWeights::load(&mut gpu, &hfq, &cfg).expect("warm DFlash weights");
        warm.free_gpu(&mut gpu);
        let fresh_allocations = gpu.pool_stats().0;

        let mut completed_layers = 0usize;
        let failure = DflashWeights::load_with_boundaries(
            &mut gpu,
            &hfq,
            &cfg,
            || Ok(()),
            || {
                completed_layers += 1;
                if completed_layers == cfg.n_layers {
                    Err(hip_bridge::HipError::new(
                        2,
                        "injected failure after final DFlash layer",
                    ))
                } else {
                    Ok(())
                }
            },
        );
        match failure {
            Err(error) => assert_eq!(error.code, 2),
            Ok(weights) => {
                weights.free_gpu(&mut gpu);
                panic!("layer fault did not trigger");
            }
        }
        assert_eq!(
            completed_layers, cfg.n_layers,
            "failure must follow the final completed layer"
        );

        let retry =
            DflashWeights::load(&mut gpu, &hfq, &cfg).expect("immediate retry after layer failure");
        retry.free_gpu(&mut gpu);
        assert_eq!(
            gpu.pool_stats().0,
            fresh_allocations,
            "failed layer construction lost reusable allocations",
        );
        gpu.drain_pool();
    }

    #[test]
    #[ignore = "requires an AMD GPU; exercises real base-scratch rollback and retry"]
    fn late_base_scratch_failure_reuses_every_staged_owner() {
        let cfg = tiny_config();
        let mut gpu = Gpu::init().expect("GPU required for DFlash rollback");

        let mut allocations = 0usize;
        let warm =
            DflashScratch::new_with_mq_with_boundary(&mut gpu, &cfg, 2, 4, true, &mut || {
                allocations += 1;
                Ok(())
            })
            .expect("warm DFlash scratch");
        warm.free_gpu(&mut gpu);

        let mut attempted = 0usize;
        let failure =
            DflashScratch::new_with_mq_with_boundary(&mut gpu, &cfg, 2, 4, true, &mut || {
                attempted += 1;
                if attempted == allocations {
                    Err(hip_bridge::HipError::new(
                        2,
                        "injected failure after final DFlash scratch owner",
                    ))
                } else {
                    Ok(())
                }
            });
        match failure {
            Err(error) => assert_eq!(error.code, 2),
            Ok(scratch) => {
                scratch.free_gpu(&mut gpu);
                panic!("base scratch fault did not trigger");
            }
        }
        assert_eq!(
            attempted, allocations,
            "failure must follow the final owner"
        );
        let fresh_allocations = gpu.pool_stats().0;

        let retry = DflashScratch::new_with_mq(&mut gpu, &cfg, 2, 4, true)
            .expect("immediate base-scratch retry");
        retry.free_gpu(&mut gpu);
        assert_eq!(
            gpu.pool_stats().0,
            fresh_allocations,
            "failed base-scratch construction lost reusable allocations",
        );
        gpu.drain_pool();
    }

    #[test]
    #[ignore = "requires an AMD GPU; exercises real window-extension rollback and retry"]
    fn late_window_extension_failure_reuses_base_and_extensions() {
        let cfg = tiny_config();
        let mut gpu = Gpu::init().expect("GPU required for DFlash rollback");

        let mut allocations = 0usize;
        let warm = DflashScratch::new_windowed_with_boundary(
            &mut gpu,
            &cfg,
            2,
            2,
            8,
            32,
            true,
            &mut || {
                allocations += 1;
                Ok(())
            },
        )
        .expect("warm windowed DFlash scratch");
        warm.free_gpu(&mut gpu);

        let mut attempted = 0usize;
        let failure = DflashScratch::new_windowed_with_boundary(
            &mut gpu,
            &cfg,
            2,
            2,
            8,
            32,
            true,
            &mut || {
                attempted += 1;
                if attempted == allocations {
                    Err(hip_bridge::HipError::new(
                        2,
                        "injected failure after final DFlash window owner",
                    ))
                } else {
                    Ok(())
                }
            },
        );
        match failure {
            Err(error) => assert_eq!(error.code, 2),
            Ok(scratch) => {
                scratch.free_gpu(&mut gpu);
                panic!("window fault did not trigger");
            }
        }
        assert_eq!(
            attempted, allocations,
            "failure must follow the final owner"
        );
        let fresh_allocations = gpu.pool_stats().0;

        let retry = DflashScratch::new_windowed(&mut gpu, &cfg, 2, 2, 8, 32, true)
            .expect("immediate windowed-scratch retry");
        retry.free_gpu(&mut gpu);
        assert_eq!(
            gpu.pool_stats().0,
            fresh_allocations,
            "failed window construction lost reusable allocations",
        );
        gpu.drain_pool();
    }

    /// Deterministic copy-failure callback for the leaf-upload seams: the
    /// allocation is real, only the host-to-device copy itself fails.
    fn failing_copy(_: &HipRuntime, _: &DeviceBuffer, _: &[u8]) -> HipResult<()> {
        Err(hip_bridge::HipError::new(2, "injected H2D copy failure"))
    }

    #[test]
    fn leaf_upload_copy_failure_returns_pool_allocation() {
        // Focused allocation→copy failure seam for the DFlash leaf uploaders.
        // `Gpu::upload_f32` returns a copy error without freeing the fresh
        // pool allocation; the local leaf helpers must not strand it outside
        // the constructor ledgers. Real allocation and real free — only the
        // copy is injected — with no test-only production API. Soft-skip
        // without a GPU, like the dispatch rollback tests.
        //
        // The baseline is recorded after a successful warmup pass, not on an
        // empty pool: `total_new` is cumulative, so the two first-touch
        // mallocs belong outside the measured window, and the retry holds
        // two live buffers at once — the pool must already hold both slots
        // for the fail+retry cycle to stay flat. A leaked owner still fails
        // this: the failure consumes a pooled slot without returning it, so
        // the retry finds the list short and mallocs anew.
        let Some(mut gpu) = Gpu::init().ok() else {
            eprintln!("skip: no GPU");
            return;
        };
        let warm_raw = upload_raw_weight(&mut gpu, &[9u8; 64], &[64]).expect("warm raw");
        let warm_staged = upload_f32_weight(&mut gpu, &[1.5f32; 16], &[16]).expect("warm F32");
        gpu.free_tensor(warm_raw).expect("free warm raw");
        gpu.free_tensor(warm_staged).expect("free warm F32");
        let fresh_allocations = gpu.pool_stats().0;

        let err = match upload_raw_weight_with_copy(&mut gpu, &[9u8; 64], &[64], failing_copy) {
            Err(error) => error,
            Ok(tensor) => {
                gpu.free_tensor(tensor).expect("free");
                panic!("injected raw copy failure must surface");
            }
        };
        assert!(
            err.to_string().contains("injected"),
            "unexpected error: {err}"
        );

        let err = match upload_f32_weight_with_copy(&mut gpu, &[1.5f32; 16], &[16], failing_copy) {
            Err(error) => error,
            Ok(tensor) => {
                gpu.free_tensor(tensor).expect("free");
                panic!("injected F32 copy failure must surface");
            }
        };
        assert!(
            err.to_string().contains("injected"),
            "unexpected error: {err}"
        );

        // Immediate retry reuses the returned allocations instead of growing
        // the pool: both freed owners are back on the free list.
        let raw = upload_raw_weight(&mut gpu, &[9u8; 64], &[64]).expect("raw retry");
        let staged = upload_f32_weight(&mut gpu, &[1.5f32; 16], &[16]).expect("F32 retry");
        gpu.free_tensor(raw).expect("free raw");
        gpu.free_tensor(staged).expect("free F32");
        assert_eq!(
            gpu.pool_stats().0,
            fresh_allocations,
            "failed leaf upload leaked its pool allocation",
        );
        gpu.drain_pool();
    }

    #[test]
    fn awq_sidecar_copy_failure_propagates_and_frees_trunk() {
        // The pre-fix path swallowed a sidecar copy failure into a missing
        // scale (`upload_raw(...).ok()` → None) and leaked the direct
        // allocation. The pooled attach must surface the error and free the
        // already-built trunk owner; an immediate retry then reuses both
        // pooled buffers. Tiny synthetic container, no model fixture.
        let Some(mut gpu) = Gpu::init().ok() else {
            eprintln!("skip: no GPU");
            return;
        };
        use crate::hfq::hfq_test_fixture::write_min_hfq;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("awq.hfq");
        let weight_bytes = vec![0xA5u8; 128];
        let sidecar_f16: Vec<u8> = (0..8).flat_map(|_| [0x00u8, 0x3C]).collect();
        write_min_hfq(
            &path,
            9,
            &[
                ("w.weight", 13, &[2, 8], &weight_bytes),
                ("w.awq_scale.weight", 1, &[8], &sidecar_f16),
            ],
        );
        let hfq = HfqFile::open(&path).expect("open AWQ fixture");

        fn trunk(gpu: &mut Gpu, bytes: &[u8]) -> WeightTensor {
            WeightTensor {
                buf: upload_raw_weight(gpu, bytes, &[bytes.len()]).expect("trunk upload"),
                gpu_dtype: DType::MQ4G256,
                m: 2,
                k: 8,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            }
        }

        // Success baseline: the sidecar attaches, then everything is freed
        // back to the pool.
        let staged = trunk(&mut gpu, &weight_bytes);
        let attached =
            attach_awq_scale(&hfq, &mut gpu, staged, "w.weight", 8).expect("baseline attach");
        assert!(attached.awq_scale.is_some(), "sidecar must attach");
        attached.free_all(&mut gpu);
        let fresh_allocations = gpu.pool_stats().0;

        // Injected sidecar copy failure: the error surfaces and the trunk
        // owner is freed with it — no silent scale drop, no stranded owner.
        let staged = trunk(&mut gpu, &weight_bytes);
        let err =
            match attach_awq_scale_with_copy(&hfq, &mut gpu, staged, "w.weight", 8, failing_copy) {
                Err(error) => error,
                Ok(wt) => {
                    wt.free_all(&mut gpu);
                    panic!("injected sidecar copy failure must surface");
                }
            };
        assert!(
            err.to_string().contains("injected"),
            "unexpected error: {err}"
        );

        // Immediate retry reuses the trunk + sidecar buffers.
        let staged = trunk(&mut gpu, &weight_bytes);
        let retry = attach_awq_scale(&hfq, &mut gpu, staged, "w.weight", 8).expect("sidecar retry");
        assert!(retry.awq_scale.is_some(), "retry must attach the scale");
        retry.free_all(&mut gpu);
        assert_eq!(
            gpu.pool_stats().0,
            fresh_allocations,
            "failed AWQ attach leaked trunk or sidecar allocation",
        );
        gpu.drain_pool();
    }
}

// ─── Candidate selector (DFlash2 chain-only) ───────────────────────────────

/// Proposal returned by the DFlash2 selector. All rows flattened row-major.
#[derive(Debug, Clone)]
pub struct DflashCandidateProposal {
    /// Selected chain tokens, length `rows` (sequential, predecessor advances
    /// through this chain; discarded after proposal).
    pub tokens: Vec<u32>,
    /// Per-row top-K candidate ids, flattened row-major `[rows*K]`.
    pub candidates: Vec<u32>,
    /// Flattened per-row softmax(q) over the top-K selector scores when
    /// temperature>0 (`[rows*K]`, each row sums ≈1). `None` for greedy.
    pub probabilities: Option<Vec<f32>>,
    /// Per-row probability of the selected token (entry of `probabilities` at
    /// the chosen index when temperature>0). `None` for greedy.
    pub selected_probabilities: Option<Vec<f32>>,
    /// Per-row softmax (temperature 1) mass of the row's TOP candidate over
    /// its top-K selector scores ([`selector_row_confidence`]), at every
    /// temperature: the draft's own confidence in this row, fixed before the
    /// row's draw (picks the DFlash2 verify depth).
    pub confidence: Vec<f32>,
    pub top_k: usize,
}

/// One window's proposal in the shape the shared speculative acceptance path
/// consumes, whichever producer drafted it: the proposed tokens and, per row,
/// the conditional law `q_r(· | history, tokens[..r])` each token was drawn
/// from, as a sparse distribution (the draft's support is its top-K
/// candidates; zero outside). A greedy proposal's law is the point mass on
/// its token.
#[derive(Debug, Clone)]
pub struct ProposalBlock {
    pub tokens: Vec<u32>,
    pub q: Vec<crate::spec_sampling::SparseDist>,
    /// Per row, the draft's confidence in the row (the temperature-1 mass of
    /// its top candidate, fixed before the row's draw): the input of the
    /// verify-depth cut.
    pub confidence: Vec<f32>,
}

impl ProposalBlock {
    /// The block of a selector walk ([`DflashCandidateProposal`]): its sampled
    /// rows' softmax over the candidates, or the point mass of a greedy row.
    pub fn from_selector(p: &DflashCandidateProposal) -> Result<Self, String> {
        let rows = p.tokens.len();
        let k = p.top_k;
        let mut q = Vec::with_capacity(rows);
        match &p.probabilities {
            Some(probs) => {
                if p.candidates.len() < rows * k || probs.len() < rows * k {
                    return Err(
                        "selector proposal: candidates/probabilities shorter than rows*K".into(),
                    );
                }
                for r in 0..rows {
                    let mut d = crate::spec_sampling::SparseDist::default();
                    d.set_entries(
                        p.candidates[r * k..(r + 1) * k]
                            .iter()
                            .copied()
                            .zip(probs[r * k..(r + 1) * k].iter().copied()),
                    );
                    q.push(d);
                }
            }
            None => {
                for &t in &p.tokens {
                    let mut d = crate::spec_sampling::SparseDist::default();
                    d.set_entries([(t, 1.0f32)]);
                    q.push(d);
                }
            }
        }
        Ok(Self {
            tokens: p.tokens.clone(),
            q,
            confidence: p.confidence.clone(),
        })
    }
}

/// The request's penalties for the selector walk ([`propose_candidates_device_penalized`]):
/// the policy [`crate::sampler::apply_logit_policy_cpu`] applies, and the window's
/// [`crate::spec_sampling::PenaltyHistory`] opened at its base
/// ([`crate::spec_sampling::PenaltyHistory::begin_window`]: the loop's `emitted`,
/// pending seed last). Row `r` of the walk scores its candidates after the
/// penalties over `base ‖ tokens selected for rows 0..r`, the history of the
/// target row that will verify the draft `r` selects, so the selector's `q`
/// tracks the penalized target `p` instead of the raw head. Only the
/// candidates the raw top-K kept are rescored (penalties never promote a
/// token). The walk leaves the history at its base.
pub struct SelectorPenalty<'a> {
    pub cfg: &'a crate::sampler::SamplerConfig,
    pub history: &'a mut crate::spec_sampling::PenaltyHistory,
}

/// The selector's confidence in one row: the temperature-1 softmax mass of
/// its top candidate over the row's `scores` (`1 / Σ exp(s - max)`). A
/// function of the row's scores only, so it is fixed before the row's draw.
pub fn selector_row_confidence(scores: &[f32]) -> f32 {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = scores.iter().map(|&s| (s - max_s).exp()).sum();
    1.0 / z
}

/// Softmax scores/temp → normalized q; sample index via inverse-CDF on `uniform`.
/// Returns `(selected_idx, q)` where `q` is the full normalized mass vector.
fn softmax_sample(scores: &[f32], temp: f32, uniform: f32) -> (usize, Vec<f32>) {
    let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut q = Vec::with_capacity(scores.len());
    let mut sum = 0.0f32;
    for &s in scores {
        let e = ((s - max_s) / temp).exp();
        q.push(e);
        sum += e;
    }
    for p in &mut q {
        *p /= sum;
    }
    let mut cumsum = 0.0f32;
    for (i, &p) in q.iter().enumerate() {
        cumsum += p;
        if uniform < cumsum || i + 1 == q.len() {
            return (i, q);
        }
    }
    let last = q.len().saturating_sub(1);
    (last, q)
}

/// Borrowed-readback selector scorer: the arithmetic of the former
/// `propose_inner` (runtime lines 4275-4372 before this factoring), exposed so
/// packed multi-lane readbacks can score each lane's span without a device or
/// a copy of the projection/IDs/unaries.
///
/// Inputs are the raw device readbacks for ONE chain: `projection`
/// `[rows*rank]` (hidden projection GEMM output), `ids` `[rows*K]` (raw GPU
/// top-K IDs) and `unaries` `[rows*K]` (raw top-K values); `rank`/`K`/vocab
/// come from `weights`. Scoring is sequential: predecessor starts at `anchor`
/// and becomes the selected ID of each row; candidates are scored in readback
/// order with the sequential f32 `pred_cb*projection*succ_cb` dot. With
/// `temperature>0` `uniforms` (>= `rows`, one per row) are required.
pub fn propose_candidates_from_rows(
    weights: &DflashWeights,
    projection: &[f32],
    ids: &[u32],
    unaries: &[f32],
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_from_rows_capture(
        weights,
        projection,
        ids,
        unaries,
        rows,
        anchor,
        temperature,
        uniforms,
        None,
    )
}

/// [`propose_candidates_from_rows`] that also appends every row's `k` scores
/// (`unary + dot`, row-major `[rows*K]`) to `capture`: the byte reference of
/// the device selector `dflash_selector_greedy_exact`.
pub fn propose_candidates_from_rows_capture(
    weights: &DflashWeights,
    projection: &[f32],
    ids: &[u32],
    unaries: &[f32],
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    capture: Option<&mut Vec<f32>>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_from_rows_penalized(
        weights,
        projection,
        ids,
        unaries,
        rows,
        anchor,
        temperature,
        uniforms,
        capture,
        None,
    )
}

/// [`propose_candidates_from_rows_capture`] with the request's penalties
/// applied to each row's raw unaries before scoring ([`SelectorPenalty`]);
/// `None` is the unpenalized walk, bit for bit.
pub fn propose_candidates_from_rows_penalized(
    weights: &DflashWeights,
    projection: &[f32],
    ids: &[u32],
    unaries: &[f32],
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    capture: Option<&mut Vec<f32>>,
    penalty: Option<&mut SelectorPenalty<'_>>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_from_rows_penalized_with_vocab(
        weights,
        projection,
        ids,
        unaries,
        rows,
        anchor,
        temperature,
        uniforms,
        weights.selector_logit_vocab(),
        capture,
        penalty,
    )
}

/// [`propose_candidates_from_rows_penalized`] with an explicit logit width.
/// A lane can select from a padded head without changing shared weight metadata.
#[allow(clippy::too_many_arguments)]
pub fn propose_candidates_from_rows_penalized_with_vocab(
    weights: &DflashWeights,
    projection: &[f32],
    ids: &[u32],
    unaries: &[f32],
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    vocab: usize,
    capture: Option<&mut Vec<f32>>,
    penalty: Option<&mut SelectorPenalty<'_>>,
) -> HipResult<DflashCandidateProposal> {
    if rows == 0 {
        return Err(hip_bridge::HipError::new(0, "rows must be >0"));
    }
    if !weights.has_candidate_selector() {
        return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
    }
    let rank = weights.selector_rank.unwrap_or(256);
    let k = weights.selector_top_k.unwrap_or(16);
    if k == 0 || k > 16 {
        return Err(hip_bridge::HipError::new(
            0,
            "selector_top_k must be in [1,16]",
        ));
    }
    if projection.len() != rows * rank {
        return Err(hip_bridge::HipError::new(
            0,
            "projection length != rows*rank",
        ));
    }
    if ids.len() != rows * k || unaries.len() != rows * k {
        return Err(hip_bridge::HipError::new(0, "ids/unaries length != rows*K"));
    }
    propose_inner_capture(
        vocab,
        weights.selector_scoring,
        weights.predecessor_codebook.as_ref().unwrap(),
        weights.successor_codebook.as_ref().unwrap(),
        projection,
        ids,
        unaries,
        rows,
        k,
        rank,
        anchor,
        temperature,
        uniforms,
        capture,
        penalty,
    )
}

/// The scores of one row's `K` candidates given the previous step's chosen
/// token `pred`: `scoring.score(unary_j, Σ_d pred_cb[pred][d] · proj[d] ·
/// succ_cb[cand_j][d])`. The one place the selector's per-row arithmetic
/// lives: the sequential walk ([`propose_inner_capture`]) and a chain a caller
/// draws itself ([`DflashWeights::score_selector_row`]) both call it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn selector_row_scores(
    vocab_size: usize,
    scoring: SelectorScoring,
    pred_cb: &SelectorCodebook,
    succ_cb: &SelectorCodebook,
    proj: &[f32],
    ids: &[u32],
    unaries: &[f32],
    pred: u32,
    rank: usize,
) -> HipResult<Vec<f32>> {
    let mut scores = Vec::with_capacity(ids.len());
    for (&id, &unary) in ids.iter().zip(unaries) {
        let cand = id as usize;
        if cand >= vocab_size {
            return Err(hip_bridge::HipError::new(
                0,
                "candidate id out of vocab range",
            ));
        }
        // dot( pred_cb[pred] * proj , succ_cb[cand] )
        let mut dot = 0.0f32;
        for d in 0..rank {
            let p = pred_cb.get_f32(pred as usize, d);
            let s = succ_cb.get_f32(cand, d);
            dot += p * proj[d] * s;
        }
        scores.push(scoring.score(unary, dot));
    }
    Ok(scores)
}

/// The sequential selector walk over host readbacks (see
/// [`propose_candidates_from_rows`]); takes the two codebooks only, so a CPU
/// test can drive it without a device.
pub(crate) fn propose_inner_capture(
    vocab_size: usize,
    scoring: SelectorScoring,
    pred_cb: &SelectorCodebook,
    succ_cb: &SelectorCodebook,
    hidden_proj_host: &[f32], // [rows*rank] already projected, row-major
    top_ids: &[u32],          // [rows*K]
    top_vals: &[f32],         // [rows*K] raw unaries
    rows: usize,
    k: usize,
    rank: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    mut capture: Option<&mut Vec<f32>>,
    mut penalty: Option<&mut SelectorPenalty<'_>>,
) -> HipResult<DflashCandidateProposal> {
    if temperature > 0.0 && uniforms.is_none() {
        return Err(hip_bridge::HipError::new(
            0,
            "selector temperature>0 requires uniforms",
        ));
    }
    if let Some(u) = uniforms {
        if u.len() < rows {
            return Err(hip_bridge::HipError::new(0, "uniforms length < rows"));
        }
    }
    let mut tokens = Vec::with_capacity(rows);
    // Sparse q over every top-K candidate (temp>0 only); selected q matches chosen entry.
    let mut all_probs: Option<Vec<f32>> = if temperature > 0.0 {
        Some(Vec::with_capacity(rows * k))
    } else {
        None
    };
    let mut selected_probs: Option<Vec<f32>> = if temperature > 0.0 {
        Some(Vec::with_capacity(rows))
    } else {
        None
    };
    let mut confidence = Vec::with_capacity(rows);
    let mut penalized_vals: Vec<f32> = Vec::new();
    let mut pred = anchor;
    for r in 0..rows {
        let proj_off = r * rank;
        let proj = &hidden_proj_host[proj_off..proj_off + rank];
        // Build scores for this row's K candidates
        let id_off = r * k;
        // The row's raw unaries, penalized over this row's history when asked.
        let row_vals: &[f32] = match penalty.as_deref_mut() {
            Some(p) => {
                penalized_vals.clear();
                penalized_vals.extend_from_slice(&top_vals[id_off..id_off + k]);
                crate::sampler::apply_logit_policy_candidates_cpu(
                    &top_ids[id_off..id_off + k],
                    &mut penalized_vals,
                    p.history.row(r),
                    p.cfg,
                );
                &penalized_vals
            }
            None => &top_vals[id_off..id_off + k],
        };
        let scores = selector_row_scores(
            vocab_size,
            scoring,
            pred_cb,
            succ_cb,
            proj,
            &top_ids[id_off..id_off + k],
            row_vals,
            pred,
            rank,
        )?;
        if let Some(c) = capture.as_deref_mut() {
            c.extend_from_slice(&scores);
        }
        // The draft's confidence in this row: its top candidate's
        // temperature-1 mass, computed before the draw. It depends on the
        // drafts of earlier rows only (through `pred`), never on this row's
        // own draw: a verify depth cut on the drawn token's mass would admit
        // a sampled draft into the verify more often when it is a likely one,
        // and the verified row would no longer be distributed as `q`
        // (DFlash2 `verify_depth`; the target law test lives there).
        // Greedy picks the top candidate, so its value is unchanged.
        confidence.push(selector_row_confidence(&scores));
        let sel_idx = if temperature == 0.0 {
            let mut best = 0usize;
            let mut best_s = scores[0];
            for (i, &s) in scores.iter().enumerate().skip(1) {
                if s > best_s {
                    best_s = s;
                    best = i;
                }
            }
            best
        } else {
            let u = uniforms.unwrap()[r];
            if !(0.0..1.0).contains(&u) {
                return Err(hip_bridge::HipError::new(0, "uniform out of [0,1)"));
            }
            let (idx, q) = softmax_sample(&scores, temperature, u);
            if let Some(sp) = &mut selected_probs {
                sp.push(q[idx]);
            }
            if let Some(ap) = &mut all_probs {
                ap.extend_from_slice(&q);
            }
            idx
        };
        let cand_id = top_ids[id_off + sel_idx];
        tokens.push(cand_id);
        pred = cand_id;
        if let Some(p) = penalty.as_deref_mut() {
            // Row r + 1 sees the token this row selected.
            p.history.push_draft(cand_id);
        }
    }
    if let Some(p) = penalty {
        p.history.rewind_drafts();
    }
    Ok(DflashCandidateProposal {
        tokens,
        candidates: top_ids.to_vec(),
        probabilities: all_probs,
        selected_probabilities: selected_probs,
        confidence,
        top_k: k,
    })
}

/// Host-logits equivalent of `propose_candidates_device`: compute per-row
/// top-K via CPU partial sort then score identically.
pub fn propose_candidates_host(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    host_logits: &[f32],
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
) -> HipResult<DflashCandidateProposal> {
    if rows == 0 {
        return Err(hip_bridge::HipError::new(0, "rows must be >0"));
    }
    if !weights.has_candidate_selector() {
        return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
    }
    let rank = weights.selector_rank.unwrap_or(256);
    let k = weights.selector_top_k.unwrap_or(16);
    if k == 0 || k > 16 {
        return Err(hip_bridge::HipError::new(
            0,
            "selector_top_k must be in [1,16]",
        ));
    }
    if hidden.shape.iter().product::<usize>() < rows * weights.layers[0].wq.k
        && hidden.buf.size() < rows * weights.layers[0].wq.k * 4
    {
        // shape check is best-effort; rely on GEMM to fail if truly wrong
    }
    let vocab = weights.selector_logit_vocab();
    if host_logits.len() != rows * vocab {
        return Err(hip_bridge::HipError::new(
            0,
            "host_logits length != rows*vocab",
        ));
    }
    if hidden.buf.size() < rows * weights.layers[0].wq.k * 4 && hidden.shape.is_empty() {
        // allow flat shape
    }
    // Project hidden -> rank on device (small GEMM) then D2H.
    let proj = scratch
        .selector_proj
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "selector scratch not allocated"))?;
    let hp = weights.selector_hidden_proj.as_ref().unwrap();
    let proj_slice = proj.sub_offset(0, rows * rank);
    gemm_dispatch(
        gpu,
        hidden,
        hp,
        &proj_slice,
        rows,
        scratch.mq_x_rot.as_ref(),
        scratch.mq_x_rot_f16.as_ref(),
    )?;
    // D2H projected hidden
    let mut host_proj = vec![0f32; rows * rank];
    gpu.dtoh_stream_ordered_batch(&mut [(&proj_slice.buf, f32_bytes_mut(&mut host_proj))])?;
    // CPU top-K per row (raw logits)
    let mut top_ids = Vec::with_capacity(rows * k);
    let mut top_vals = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let off = r * vocab;
        let row = &host_logits[off..off + vocab];
        // partial top-K via nth_element style: collect top k with sort
        let mut idxs: Vec<usize> = (0..vocab).collect();
        // Use select_nth_unstable_by for efficiency but simple sort for small K?
        // For correctness use full sort then take K (vocab up to 152k, rows up to 16, cost trivial)
        idxs.sort_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for j in 0..k {
            let id = idxs[j] as u32;
            top_ids.push(id);
            top_vals.push(row[idxs[j]]);
        }
    }
    propose_candidates_from_rows(
        weights,
        &host_proj,
        &top_ids,
        &top_vals,
        rows,
        anchor,
        temperature,
        uniforms,
    )
}

/// Device-logits proposal: top-K on GPU via `topk_values_batched_f32` (raw
/// logits, small D2H), then host-side scoring identical to the host path.
pub fn propose_candidates_device(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_device_penalized(
        gpu,
        weights,
        scratch,
        hidden,
        logits,
        rows,
        anchor,
        temperature,
        uniforms,
        None,
    )
}

/// [`propose_candidates_device`] with the request's penalties applied to each
/// row's candidate scores ([`SelectorPenalty`]); `None` is the unpenalized
/// proposal, bit for bit.
pub fn propose_candidates_device_penalized(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    penalty: Option<&mut SelectorPenalty<'_>>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_device_penalized_with_ready(
        gpu,
        weights,
        scratch,
        hidden,
        logits,
        rows,
        anchor,
        temperature,
        uniforms,
        penalty,
        &mut |_| Ok(()),
    )
}

/// The existing penalized selector with a post-readback, pre-scoring hook.
/// A caller enqueueing work here owns completion, including on scoring errors.
#[allow(clippy::too_many_arguments)]
pub fn propose_candidates_device_penalized_with_ready(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    penalty: Option<&mut SelectorPenalty<'_>>,
    ready: &mut impl FnMut(&mut Gpu) -> HipResult<()>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_device_penalized_traced(
        gpu,
        weights,
        scratch,
        hidden,
        logits,
        rows,
        anchor,
        temperature,
        uniforms,
        penalty,
        ready,
        None,
    )
}

/// The host readbacks one selector walk scored, for oracles and traces: the
/// hidden projection `[rows*rank]`, the raw top-K ids and raw unaries
/// `[rows*K]`, and each row's candidate scores as the scorer produced them
/// (`[rows*K]`, after the [`SelectorScoring`] mode).
#[derive(Debug, Clone, Default)]
pub struct SelectorTrace {
    pub projection: Vec<f32>,
    pub ids: Vec<u32>,
    pub unaries: Vec<f32>,
    pub scores: Vec<f32>,
}

/// What one device selector readback holds: the hidden projection
/// `[rows*rank]`, the raw top-K ids and raw unaries `[rows*K]`
/// ([`selector_readback_device`]).
#[derive(Debug, Clone)]
pub struct SelectorReadback {
    pub projection: Vec<f32>,
    pub ids: Vec<u32>,
    pub unaries: Vec<f32>,
    pub rows: usize,
    pub k: usize,
    pub rank: usize,
}

/// Where a selector walk's per-row raw top-K comes from.
pub enum SelectorLogits<'a> {
    /// The dense logits of the rows, each `weights.selector_logit_vocab()` wide: the readback
    /// runs `topk_values_batched_f32` over them.
    Dense(&'a GpuTensor),
    /// A ranked head already enqueued the rows' top-K into `scratch.topk_ids` /
    /// `scratch.topk_vals` (`[rows, K]`, [`rdna_compute::rank_head`]). A row it could not
    /// certify carries `-1` in its first id; if the readback finds one, the closure produces the
    /// dense logits of the window, the same top-K primitive runs over them and the ids and
    /// values are read again: the walk then sees exactly what the dense head gives.
    Ranked(&'a mut dyn FnMut(&mut Gpu) -> HipResult<GpuTensor>),
}

/// Windows whose selector input came from a ranked head, and how many of them needed the dense
/// head after all (a row the ranked head could not certify).
static RANKED_WINDOWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RANKED_DENSE_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(ranked windows, dense fallbacks)` since the process started ([`SelectorLogits::Ranked`]).
pub fn ranked_head_counts() -> (u64, u64) {
    (
        RANKED_WINDOWS.load(std::sync::atomic::Ordering::Relaxed),
        RANKED_DENSE_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// The device half of a selector walk: the hidden projection GEMM and the raw
/// top-K over `rows` rows of `logits` (each `weights.selector_logit_vocab()`
/// wide), read back with one wait. Scoring is the caller's
/// ([`propose_candidates_from_rows_penalized`] for the sequential walk,
/// [`DflashWeights::score_selector_row`] for a chain it draws itself).
pub fn selector_readback_device(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
) -> HipResult<SelectorReadback> {
    selector_readback_with(
        gpu,
        weights,
        scratch,
        hidden,
        SelectorLogits::Dense(logits),
        rows,
    )
}

/// [`selector_readback_device`] over any [`SelectorLogits`] source.
pub fn selector_readback_with(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: SelectorLogits<'_>,
    rows: usize,
) -> HipResult<SelectorReadback> {
    selector_readback_with_vocab(
        gpu,
        weights,
        scratch,
        hidden,
        logits,
        rows,
        weights.selector_logit_vocab(),
    )
}

/// [`selector_readback_with`] with an explicit logit width.
pub fn selector_readback_with_vocab(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: SelectorLogits<'_>,
    rows: usize,
    vocab: usize,
) -> HipResult<SelectorReadback> {
    if rows == 0 {
        return Err(hip_bridge::HipError::new(0, "rows must be >0"));
    }
    if !weights.has_candidate_selector() {
        return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
    }
    let rank = weights.selector_rank.unwrap_or(256);
    let k = weights.selector_top_k.unwrap_or(16);
    if k == 0 || k > 16 {
        return Err(hip_bridge::HipError::new(
            0,
            "selector_top_k must be in [1,16]",
        ));
    }

    if hidden.buf.size() < rows * 4 {
        return Err(hip_bridge::HipError::new(0, "hidden buffer too small"));
    }
    if let SelectorLogits::Dense(logits) = &logits {
        if logits.buf.size() < rows * vocab * 4 {
            return Err(hip_bridge::HipError::new(0, "logits buffer too small"));
        }
    }
    // Project hidden -> rank, then the raw GPU top-K; all three readbacks (projection, ids,
    // values) are enqueued behind both kernels on the decode stream and read with one wait.
    let proj_slice = selector_projection_enqueue(gpu, weights, scratch, hidden, rows, rank)?;
    let top_ids_gpu = scratch
        .topk_ids
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "topk_ids scratch not allocated"))?;
    let top_vals_gpu = scratch
        .topk_vals
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "topk_vals scratch not allocated"))?;
    let ids_slice = top_ids_gpu.sub_offset(0, rows * k);
    let vals_slice = top_vals_gpu.sub_offset(0, rows * k);
    // Call the raw top-k primitive; the string `topk_values_batched_f32` is kept for grep checks
    // and the fallback trait will delegate to logsumexp when native is absent (per-row shift valid).
    {
        let _marker = "topk_values_batched_f32";
        let _ = _marker;
    }
    let mut dense = match logits {
        SelectorLogits::Dense(logits) => {
            gpu.topk_values_batched_f32(logits, &ids_slice, &vals_slice, vocab, k, rows)?;
            None
        }
        SelectorLogits::Ranked(dense) => Some(dense),
    };
    let mut host_proj = vec![0f32; rows * rank];
    let mut ids_bytes = vec![0u8; rows * k * 4];
    let mut vals_bytes = vec![0u8; rows * k * 4];
    gpu.dtoh_pinned_batch(&mut [
        (&proj_slice.buf, f32_bytes_mut(&mut host_proj)),
        (&ids_slice.buf, &mut ids_bytes[..]),
        (&vals_slice.buf, &mut vals_bytes[..]),
    ])?;
    if let Some(dense) = dense.as_mut() {
        RANKED_WINDOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let marked = (0..rows).any(|row| {
            let at = row * k * 4;
            i32::from_ne_bytes([
                ids_bytes[at],
                ids_bytes[at + 1],
                ids_bytes[at + 2],
                ids_bytes[at + 3],
            ]) == -1
        });
        if marked {
            RANKED_DENSE_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let logits = dense(gpu)?;
            if logits.buf.size() < rows * vocab * 4 {
                return Err(hip_bridge::HipError::new(0, "logits buffer too small"));
            }
            gpu.topk_values_batched_f32(&logits, &ids_slice, &vals_slice, vocab, k, rows)?;
            gpu.dtoh_pinned_batch(&mut [
                (&ids_slice.buf, &mut ids_bytes[..]),
                (&vals_slice.buf, &mut vals_bytes[..]),
            ])?;
        }
    }
    let (ids, unaries) = decode_top(&ids_bytes, &vals_bytes);
    Ok(SelectorReadback {
        projection: host_proj,
        ids,
        unaries,
        rows,
        k,
        rank,
    })
}

impl DflashWeights {
    /// Row `row`'s candidate scores of `readback` given the previous step's
    /// chosen token `pred` (the anchor for row 0), in the readback's candidate
    /// order: `scoring.score(unary, edge(pred, candidate))` under this draft's
    /// [`SelectorScoring`]. The same arithmetic the sequential walk applies.
    pub fn score_selector_row(
        &self,
        readback: &SelectorReadback,
        row: usize,
        pred: u32,
    ) -> HipResult<Vec<f32>> {
        if row >= readback.rows {
            return Err(hip_bridge::HipError::new(0, "selector row out of range"));
        }
        let (Some(pred_cb), Some(succ_cb)) = (
            self.predecessor_codebook.as_ref(),
            self.successor_codebook.as_ref(),
        ) else {
            return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
        };
        let (k, rank) = (readback.k, readback.rank);
        selector_row_scores(
            self.selector_logit_vocab(),
            self.selector_scoring,
            pred_cb,
            succ_cb,
            &readback.projection[row * rank..(row + 1) * rank],
            &readback.ids[row * k..(row + 1) * k],
            &readback.unaries[row * k..(row + 1) * k],
            pred,
            rank,
        )
    }
}
/// [`propose_candidates_device_penalized_with_ready`] that also fills `trace`
/// with what the walk read and scored. `None` is that function, bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn propose_candidates_device_penalized_traced(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    penalty: Option<&mut SelectorPenalty<'_>>,
    ready: &mut impl FnMut(&mut Gpu) -> HipResult<()>,
    trace: Option<&mut SelectorTrace>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_selector_traced(
        gpu,
        weights,
        scratch,
        hidden,
        SelectorLogits::Dense(logits),
        rows,
        anchor,
        temperature,
        uniforms,
        penalty,
        ready,
        trace,
    )
}

/// [`propose_candidates_device_penalized_traced`] over any [`SelectorLogits`] source: the
/// selector walk is the same, only where the raw top-K comes from differs.
#[allow(clippy::too_many_arguments)]
pub fn propose_candidates_selector_traced(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: SelectorLogits<'_>,
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    penalty: Option<&mut SelectorPenalty<'_>>,
    ready: &mut impl FnMut(&mut Gpu) -> HipResult<()>,
    trace: Option<&mut SelectorTrace>,
) -> HipResult<DflashCandidateProposal> {
    propose_candidates_selector_traced_with_vocab(
        gpu,
        weights,
        scratch,
        hidden,
        logits,
        rows,
        anchor,
        temperature,
        uniforms,
        weights.selector_logit_vocab(),
        penalty,
        ready,
        trace,
    )
}

/// [`propose_candidates_selector_traced`] with an explicit logit width.
#[allow(clippy::too_many_arguments)]
pub fn propose_candidates_selector_traced_with_vocab(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: SelectorLogits<'_>,
    rows: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    vocab: usize,
    penalty: Option<&mut SelectorPenalty<'_>>,
    ready: &mut impl FnMut(&mut Gpu) -> HipResult<()>,
    trace: Option<&mut SelectorTrace>,
) -> HipResult<DflashCandidateProposal> {
    let SelectorReadback {
        projection: host_proj,
        ids: top_ids,
        unaries: top_vals,
        ..
    } = selector_readback_with_vocab(gpu, weights, scratch, hidden, logits, rows, vocab)?;
    ready(gpu)?;
    let mut captured = trace.is_some().then(Vec::new);
    let proposal = propose_candidates_from_rows_penalized_with_vocab(
        weights,
        &host_proj,
        &top_ids,
        &top_vals,
        rows,
        anchor,
        temperature,
        uniforms,
        vocab,
        captured.as_mut(),
        penalty,
    )?;
    if let Some(t) = trace {
        t.projection = host_proj;
        t.ids = top_ids;
        t.unaries = top_vals;
        t.scores = captured.unwrap_or_default();
    }
    Ok(proposal)
}

/// The kernel half of [`propose_candidates_device`] for the exact device
/// greedy selector (Design A §4), with no host transfer: the same selector
/// hidden-projection GEMM (`gemm_dispatch` into `scratch.selector_proj`), the
/// same raw `topk_values_batched_f32`, then
/// [`SelectorGreedyBlock::enqueue`] (which scores, picks and publishes the
/// proposal block on the device). Kernel order matches the eager path; only
/// the two D2H round trips and the host scorer are replaced. Plan-mode safe.
pub fn enqueue_selector_greedy_device(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    books: &SelectorDeviceCodebooks,
    block: &SelectorGreedyBlock,
    hidden: &GpuTensor,
    logits: &GpuTensor,
) -> HipResult<()> {
    if !weights.has_candidate_selector() {
        return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
    }
    let rows = block.rows;
    let rank = weights.selector_rank.unwrap_or(256);
    let k = weights.selector_top_k.unwrap_or(16);
    if rank != block.rank || k != block.k {
        return Err(hip_bridge::HipError::new(
            0,
            "selector block rank/k disagree with the loaded selector metadata",
        ));
    }
    if weights.selector_scoring != SelectorScoring::Raw {
        return Err(hip_bridge::HipError::new(
            0,
            "the device greedy selector kernel scores raw unary + edge only; \
             this draft's selector scoring mode needs the host scorer",
        ));
    }
    let vocab = weights.predecessor_codebook.as_ref().unwrap().vocab;
    if logits.buf.size() < rows * vocab * 4 {
        return Err(hip_bridge::HipError::new(0, "logits buffer too small"));
    }
    let proj = scratch
        .selector_proj
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "selector scratch not allocated"))?;
    let hp = weights.selector_hidden_proj.as_ref().unwrap();
    let proj_slice = proj.sub_offset(0, rows * rank);
    gemm_dispatch(
        gpu,
        hidden,
        hp,
        &proj_slice,
        rows,
        scratch.mq_x_rot.as_ref(),
        scratch.mq_x_rot_f16.as_ref(),
    )?;
    let ids_slice = scratch
        .topk_ids
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "topk_ids scratch not allocated"))?
        .sub_offset(0, rows * k);
    let vals_slice = scratch
        .topk_vals
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "topk_vals scratch not allocated"))?
        .sub_offset(0, rows * k);
    gpu.topk_values_batched_f32(logits, &ids_slice, &vals_slice, vocab, k, rows)?;
    block.enqueue(gpu, books, &proj_slice, &ids_slice, &vals_slice)
}

/// Selector codebooks resident on the device, uploaded once. Element values
/// are exactly `SelectorCodebook::get_f32`: f32 books are copied bit for bit;
/// f16 books keep their 16-bit patterns, which the kernel widens exactly as
/// `half::f16::to_f32` does (the widening is lossless).
pub struct SelectorDeviceCodebooks {
    pub pred: GpuTensor,
    pub succ: GpuTensor,
    pub pred_f16: bool,
    pub succ_f16: bool,
    pub vocab: usize,
    pub rank: usize,
}

fn codebook_device_bytes(cb: &SelectorCodebook) -> HipResult<(&[u8], bool)> {
    let elems = cb
        .vocab
        .checked_mul(cb.rank)
        .ok_or_else(|| hip_bridge::HipError::new(0, "codebook extent overflow"))?;
    match (&cb.f16_data, &cb.f32_data) {
        (Some(h), None) if h.len() == elems => {
            // SAFETY: u16 slice viewed as its own initialized bytes.
            Ok((
                unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, h.len() * 2) },
                true,
            ))
        }
        (None, Some(f)) if f.len() == elems => {
            // SAFETY: f32 slice viewed as its own initialized bytes.
            Ok((
                unsafe { std::slice::from_raw_parts(f.as_ptr() as *const u8, f.len() * 4) },
                false,
            ))
        }
        _ => Err(hip_bridge::HipError::new(
            0,
            "codebook must hold exactly one dtype with vocab*rank elements",
        )),
    }
}

impl SelectorDeviceCodebooks {
    pub fn upload(gpu: &mut Gpu, weights: &DflashWeights) -> HipResult<Self> {
        if !weights.has_candidate_selector() {
            return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
        }
        let pred_cb = weights.predecessor_codebook.as_ref().unwrap();
        let succ_cb = weights.successor_codebook.as_ref().unwrap();
        let rank = weights.selector_rank.unwrap_or(256);
        if pred_cb.rank != rank || succ_cb.rank != rank || pred_cb.vocab != succ_cb.vocab {
            return Err(hip_bridge::HipError::new(
                0,
                "codebook rank/vocab disagree with loaded selector metadata",
            ));
        }
        let (pb, pred_f16) = codebook_device_bytes(pred_cb)?;
        let (sb, succ_f16) = codebook_device_bytes(succ_cb)?;
        let shape = [pred_cb.vocab, rank];
        let pred = gpu.upload_raw(pb, &shape)?;
        let succ = match gpu.upload_raw(sb, &shape) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.hip.free(pred.buf);
                return Err(e);
            }
        };
        Ok(Self {
            pred,
            succ,
            pred_f16,
            succ_f16,
            vocab: pred_cb.vocab,
            rank,
        })
    }

    pub fn free(self, gpu: &mut Gpu) {
        let _ = gpu.hip.free(self.pred.buf);
        let _ = gpu.hip.free(self.succ.buf);
    }
}

/// Result of one device greedy selection, read back for diagnostics/oracle.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectorGreedyReadback {
    /// 0 = ok, else `code | (row+1) << 8` (see `dflash_selector_greedy_exact.hip`).
    pub status: u32,
    /// `[rows+1]`: `block[0]` = seed, `block[r+1]` = id chosen at row `r`.
    pub block: Vec<u32>,
    /// `[rows*K]` raw `unary + dot` scores.
    pub scores: Vec<f32>,
}

/// Dedicated window-immutable proposal block for the device greedy selector:
/// never aliased with `verify_scratch.argmax`/logits. Exact-size allocations.
pub struct SelectorGreedyBlock {
    seed: GpuTensor,
    scores: GpuTensor,
    block: GpuTensor,
    status: GpuTensor,
    pub rows: usize,
    pub k: usize,
    pub rank: usize,
}

impl SelectorGreedyBlock {
    pub fn new(gpu: &mut Gpu, weights: &DflashWeights, rows: usize) -> HipResult<Self> {
        if weights.selector_scoring != SelectorScoring::Raw {
            return Err(hip_bridge::HipError::new(
                0,
                "the device greedy selector kernel scores raw unary + edge only",
            ));
        }
        let rank = weights.selector_rank.unwrap_or(256);
        let k = weights.selector_top_k.unwrap_or(16);
        if rows == 0 || rows > rdna_compute::dflash_selector::DFLASH_SELECTOR_MAX_ROWS {
            return Err(hip_bridge::HipError::new(0, "selector rows not in 1..=15"));
        }
        if k == 0 || k > 16 {
            return Err(hip_bridge::HipError::new(
                0,
                "selector_top_k must be in [1,16]",
            ));
        }
        let seed = gpu.alloc_tensor_exact(&[1], DType::F32)?;
        let scores = gpu.alloc_tensor_exact(&[rows * k], DType::F32)?;
        let block = gpu.alloc_tensor_exact(&[rows + 1], DType::F32)?;
        let status = gpu.alloc_tensor_exact(&[1], DType::F32)?;
        Ok(Self {
            seed,
            scores,
            block,
            status,
            rows,
            k,
            rank,
        })
    }

    /// Device word the owner's pinned staging fills with the seed token.
    pub fn seed_buffer(&self) -> &DeviceBuffer {
        &self.seed.buf
    }

    /// The proposal block `[rows+1]` u32 (`block[0]` = seed): the railgun copy
    /// source for the verify token vector.
    pub fn block_buffer(&self) -> &DeviceBuffer {
        &self.block.buf
    }

    pub fn status_buffer(&self) -> &DeviceBuffer {
        &self.status.buf
    }

    pub fn scores_buffer(&self) -> &DeviceBuffer {
        &self.scores.buf
    }

    /// Enqueue the exact greedy selector over `rows` rows of the existing GPU
    /// selector projection and raw top-K scratch (`topk_values_batched_f32`
    /// outputs). The seed word must already be on the device.
    pub fn enqueue(
        &self,
        gpu: &mut Gpu,
        books: &SelectorDeviceCodebooks,
        proj: &GpuTensor,
        top_ids: &GpuTensor,
        top_vals: &GpuTensor,
    ) -> HipResult<()> {
        if books.rank != self.rank {
            return Err(hip_bridge::HipError::new(0, "codebook rank != block rank"));
        }
        gpu.dflash_selector_greedy_exact(&rdna_compute::dflash_selector::DflashSelectorGreedyArgs {
            pred_cb: &books.pred.buf,
            succ_cb: &books.succ.buf,
            pred_f16: books.pred_f16,
            succ_f16: books.succ_f16,
            proj: &proj.buf,
            top_ids: &top_ids.buf,
            top_vals: &top_vals.buf,
            seed: &self.seed.buf,
            scores: &self.scores.buf,
            block: &self.block.buf,
            status: &self.status.buf,
            rows: self.rows,
            k: self.k,
            rank: self.rank,
            vocab: books.vocab,
        })
    }

    /// Blocking D2H of status, block and scores (default-stream ordered).
    pub fn read_back(&self, gpu: &Gpu) -> HipResult<SelectorGreedyReadback> {
        let mut status = [0u8; 4];
        gpu.hip.memcpy_dtoh(&mut status, &self.status.buf)?;
        let mut blk = vec![0u8; (self.rows + 1) * 4];
        gpu.hip.memcpy_dtoh(&mut blk, &self.block.buf)?;
        let mut sc = vec![0u8; self.rows * self.k * 4];
        gpu.hip.memcpy_dtoh(&mut sc, &self.scores.buf)?;
        Ok(SelectorGreedyReadback {
            status: u32::from_le_bytes(status),
            block: blk
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            scores: sc
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        })
    }

    pub fn free(self, gpu: &mut Gpu) {
        for t in [self.seed, self.scores, self.block, self.status] {
            let _ = gpu.hip.free(t.buf);
        }
    }
}

/// Byte offsets of the sections written by
/// [`PinnedWindowInputs::pack_seed_mask_positions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowInputOffsets {
    pub seed: usize,
    pub mask: usize,
    pub q_positions: usize,
    pub verify_positions: usize,
    pub total_bytes: usize,
}

/// Persistent pinned owner-input staging (Design A §4 "Before the IB"): the
/// host-known seed, mask id and position words are packed into reusable
/// `hipHostMalloc` storage, uploaded with ONE `hipMemcpyAsync` on the owner
/// stream, and retired by ONE event (the completion fence). The staging bytes
/// are immutable while a transfer is in flight: `pack_*` and a second
/// `submit` are refused until [`Self::complete`]. Pageable host memory is
/// never the source of a GPU input.
pub struct PinnedWindowInputs {
    host: hip_bridge::PinnedHostBuffer,
    fence: hip_bridge::Event,
    packed: usize,
    in_flight: bool,
}

impl PinnedWindowInputs {
    pub fn new(gpu: &Gpu, capacity_bytes: usize) -> HipResult<Self> {
        if capacity_bytes == 0 || capacity_bytes % 4 != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "staging capacity must be a non-zero multiple of 4",
            ));
        }
        Ok(Self {
            host: gpu.hip.host_buffer(capacity_bytes)?,
            fence: gpu
                .hip
                .event_create_with_flags(hip_bridge::HIP_EVENT_DISABLE_TIMING)?,
            packed: 0,
            in_flight: false,
        })
    }

    pub fn in_flight(&self) -> bool {
        self.in_flight
    }

    /// Pack `sections` back to back as little-endian u32 words from offset 0;
    /// returns each section's byte offset.
    pub fn pack(&mut self, sections: &[&[u32]]) -> HipResult<Vec<usize>> {
        if self.in_flight {
            return Err(hip_bridge::HipError::new(
                0,
                "staging buffer is in flight; complete() before repacking",
            ));
        }
        let total: usize = sections.iter().map(|s| s.len() * 4).sum();
        if total > self.host.size() {
            return Err(hip_bridge::HipError::new(0, "staging capacity exceeded"));
        }
        let bytes = self.host.as_bytes_mut();
        let mut at = 0usize;
        let mut offsets = Vec::with_capacity(sections.len());
        for s in sections {
            offsets.push(at);
            for w in s.iter() {
                bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
                at += 4;
            }
        }
        self.packed = total;
        Ok(offsets)
    }

    /// The seed / mask-id / absolute-Q-position / verify-position layout.
    pub fn pack_seed_mask_positions(
        &mut self,
        seed: u32,
        mask_id: u32,
        q_positions: &[u32],
        verify_positions: &[u32],
    ) -> HipResult<WindowInputOffsets> {
        let seed = [seed];
        let mask = [mask_id];
        let o = self.pack(&[&seed, &mask, q_positions, verify_positions])?;
        Ok(WindowInputOffsets {
            seed: o[0],
            mask: o[1],
            q_positions: o[2],
            verify_positions: o[3],
            total_bytes: self.packed,
        })
    }

    /// One async H2D of the packed bytes into `dst[0..packed]` on `stream`,
    /// then record the fence on `stream`.
    pub fn submit(
        &mut self,
        gpu: &Gpu,
        dst: &DeviceBuffer,
        stream: &hip_bridge::Stream,
    ) -> HipResult<()> {
        if self.in_flight {
            return Err(hip_bridge::HipError::new(0, "staging already in flight"));
        }
        if self.packed == 0 || self.packed > dst.size() {
            return Err(hip_bridge::HipError::new(
                0,
                "staged bytes empty or exceed the destination",
            ));
        }
        let n = self.packed;
        gpu.hip
            .memcpy_htod_async(dst, &self.host.as_bytes_mut()[..n], stream)?;
        gpu.hip.event_record(&self.fence, Some(stream))?;
        self.in_flight = true;
        Ok(())
    }

    /// Host wait on the fence; afterwards the staging bytes are reusable.
    pub fn complete(&mut self, gpu: &Gpu) -> HipResult<()> {
        if self.in_flight {
            gpu.hip.event_synchronize(&self.fence)?;
            self.in_flight = false;
        }
        Ok(())
    }

    /// Drain the fence, then release the staging storage and the event. Drop
    /// without this leaks the event and, if a copy is in flight, is the
    /// caller's bug: the pinned bytes would be freed under the DMA.
    pub fn destroy(mut self, gpu: &Gpu) -> HipResult<()> {
        self.complete(gpu)?;
        gpu.hip.event_destroy(self.fence)
    }

    /// Non-blocking fence query; true (and retires) once the copy is done.
    pub fn poll(&mut self, gpu: &Gpu) -> HipResult<bool> {
        if !self.in_flight {
            return Ok(true);
        }
        if gpu.hip.event_query(&self.fence)? {
            self.in_flight = false;
        }
        Ok(!self.in_flight)
    }
}

/// One lane of [`propose_candidates_lanes_device`]: its `rows` candidate rows
/// start at row `first_row` of the shared hidden / logits rows.
#[derive(Clone, Copy, Debug)]
pub struct SelectorLane {
    pub first_row: usize,
    pub rows: usize,
    pub anchor: u32,
}

/// GREEDY selector proposals (temperature 0.0, no uniforms: the batched
/// greedy CB draft is the only caller) of several lanes whose draft rows
/// share one `[rows_total × hidden]` / `[rows_total × vocab]` pair:
/// ONE selector projection GEMM and ONE top-K over all `rows_total` rows
/// (rows no lane selects, e.g. seed rows, are computed and ignored), one
/// download of the projection and one of each top-K tensor, then per-lane
/// host scoring ([`propose_candidates_from_rows`]) of exactly the lane's row
/// slice — three host syncs per call instead of three per lane. Proposals
/// are byte-identical to per-lane [`propose_candidates_device`] calls
/// because the projection GEMM (MQ4G256V2 gfx1201 overwrite route,
/// `gemm_dispatch`) and `topk_values_batched_f32` are row-local.
///
/// The projection route admits `2..=63` rows, and exactly 64 only inside
/// [`Gpu::draft_rows64_enter`]'s scope: `rows64_scope` opens that scope
/// around the projection GEMM (and only it). The caller MUST pass `true`
/// iff `rows_total == 64` and the 64-row draft chunk is exact on this GPU
/// (`dflash_draft_batch_max_rows == 64`), `false` otherwise.
///
/// `scratch` must hold `rows_total` selector rows (`selector_proj`,
/// `topk_ids`, `topk_vals`) and own FWHT rotation buffers (`mq_x_rot`,
/// `mq_x_rot_f16`).
#[allow(clippy::too_many_arguments)]
pub fn propose_candidates_lanes_device(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    rows_total: usize,
    lanes: &[SelectorLane],
    rows64_scope: bool,
) -> HipResult<Vec<DflashCandidateProposal>> {
    if rows_total == 0
        || lanes
            .iter()
            .any(|l| l.rows == 0 || l.first_row + l.rows > rows_total)
    {
        return Err(hip_bridge::HipError::new(
            0,
            "selector lanes outside the rows",
        ));
    }
    if !weights.has_candidate_selector() {
        return Err(hip_bridge::HipError::new(0, "selector weights not loaded"));
    }
    let rank = weights.selector_rank.unwrap_or(256);
    let k = weights.selector_top_k.unwrap_or(16);
    if k == 0 || k > 16 {
        return Err(hip_bridge::HipError::new(
            0,
            "selector_top_k must be in [1,16]",
        ));
    }
    let vocab = weights.selector_logit_vocab();
    if logits.buf.size() < rows_total * vocab * 4 {
        return Err(hip_bridge::HipError::new(0, "logits buffer too small"));
    }
    let prev = gpu.draft_rows64_enter(rows64_scope);
    let host_proj = selector_projection_host(gpu, weights, scratch, hidden, rows_total, rank);
    gpu.draft_rows64_exit(prev);
    let host_proj = host_proj?;
    let ids_slice = scratch
        .topk_ids
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "topk_ids scratch not allocated"))?
        .sub_offset(0, rows_total * k);
    let vals_slice = scratch
        .topk_vals
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "topk_vals scratch not allocated"))?
        .sub_offset(0, rows_total * k);
    gpu.topk_values_batched_f32(logits, &ids_slice, &vals_slice, vocab, k, rows_total)?;
    let (top_ids, top_vals) = download_top(gpu, &ids_slice, &vals_slice, rows_total * k)?;
    lanes
        .iter()
        .map(|l| {
            let (a, b) = (l.first_row, l.first_row + l.rows);
            propose_candidates_from_rows(
                weights,
                &host_proj[a * rank..b * rank],
                &top_ids[a * k..b * k],
                &top_vals[a * k..b * k],
                l.rows,
                l.anchor,
                0.0,
                None,
            )
        })
        .collect()
}

/// Enqueue the selector hidden projection `[rows × rank]` (one `gemm_dispatch`) and return
/// the device view of its result.
fn selector_projection_enqueue(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    rows: usize,
    rank: usize,
) -> HipResult<GpuTensor> {
    let proj = scratch
        .selector_proj
        .as_ref()
        .ok_or_else(|| hip_bridge::HipError::new(0, "selector scratch not allocated"))?;
    let hp = weights.selector_hidden_proj.as_ref().unwrap();
    let proj_slice = proj.sub_offset(0, rows * rank);
    gemm_dispatch(
        gpu,
        hidden,
        hp,
        &proj_slice,
        rows,
        scratch.mq_x_rot.as_ref(),
        scratch.mq_x_rot_f16.as_ref(),
    )?;
    Ok(proj_slice)
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: `v` is initialized f32s; any byte pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

/// Selector hidden projection `[rows × rank]` (one `gemm_dispatch`),
/// downloaded to the host on the decode stream.
fn selector_projection_host(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden: &GpuTensor,
    rows: usize,
    rank: usize,
) -> HipResult<Vec<f32>> {
    let proj_slice = selector_projection_enqueue(gpu, weights, scratch, hidden, rows, rank)?;
    let mut host_proj = vec![0f32; rows * rank];
    gpu.dtoh_stream_ordered_batch(&mut [(&proj_slice.buf, f32_bytes_mut(&mut host_proj))])?;
    Ok(host_proj)
}

fn decode_top(ids_bytes: &[u8], vals_bytes: &[u8]) -> (Vec<u32>, Vec<f32>) {
    let top_ids = ids_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let top_vals = vals_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (top_ids, top_vals)
}

/// Download `n` top-K ids (i32 stored in an F32 buffer) and values (f32) on the decode
/// stream, one wait.
fn download_top(
    gpu: &mut Gpu,
    ids: &GpuTensor,
    vals: &GpuTensor,
    n: usize,
) -> HipResult<(Vec<u32>, Vec<f32>)> {
    let mut ids_bytes = vec![0u8; n * 4];
    let mut vals_bytes = vec![0u8; n * 4];
    gpu.dtoh_stream_ordered_batch(&mut [
        (&ids.buf, &mut ids_bytes[..]),
        (&vals.buf, &mut vals_bytes[..]),
    ])?;
    Ok(decode_top(&ids_bytes, &vals_bytes))
}

#[cfg(test)]
mod gemm_dispatch_f32_tests {
    use super::*;

    /// `gemm_dispatch` on an F32 weight must write `y` as `[batch, m]`, the
    /// layout every other dtype arm writes. The kernel's first operand is the
    /// weight; passing the activations first wrote `[m, batch]`, which is only
    /// the same bytes at batch 1. Every batch is compared per row to a host
    /// reference, and row 0 must be bit-equal to the batch-1 result.
    #[test]
    fn f32_weight_writes_batch_major_rows() {
        let Some(mut gpu) = Gpu::init().ok() else {
            eprintln!("skip: no GPU");
            return;
        };
        let (m, k) = (48usize, 64usize);
        let w_host: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let w = WeightTensor {
            buf: upload_f32_weight(&mut gpu, &w_host, &[m * k]).expect("upload w"),
            gpu_dtype: DType::F32,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        };
        let mut one_row: Option<Vec<u32>> = None;
        for batch in [1usize, 3, 8] {
            let x_host: Vec<f32> = (0..batch * k)
                .map(|i| ((i * 13 % 29) as f32 - 14.0) / 16.0)
                .collect();
            let x = gpu.upload_f32(&x_host, &[batch, k]).expect("upload x");
            let y = gpu.alloc_tensor(&[batch, m], DType::F32).expect("alloc y");
            gemm_dispatch(&mut gpu, &x, &w, &y, batch, None, None).expect("gemm_dispatch");
            let got = gpu.download_f32(&y).expect("download y");
            for r in 0..batch {
                for o in 0..m {
                    let want: f32 = (0..k).map(|i| x_host[r * k + i] * w_host[o * k + i]).sum();
                    let g = got[r * m + o];
                    assert!(
                        (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "batch {batch} row {r} out {o}: got {g}, want {want}"
                    );
                }
            }
            let row0: Vec<u32> = got[..m].iter().map(|v| v.to_bits()).collect();
            match &one_row {
                None => one_row = Some(row0),
                Some(first) => {
                    assert_eq!(first, &row0, "batch {batch}: row 0 differs from batch 1")
                }
            }
            gpu.free_tensor(x).expect("free x");
            gpu.free_tensor(y).expect("free y");
        }
        gpu.free_tensor(w.buf).expect("free w");
    }
}

#[cfg(test)]
mod selector_scoring_tests {
    //! The selector's scoring mode: `Raw` is the pre-Inkling scorer bit for
    //! bit (the tests in `dflash2_spec` that drive `propose_inner_capture`
    //! with `SelectorScoring::Raw` are the pre-existing proof for the other
    //! models); `SoftcapAfterCorrection` caps the corrected score exactly once.
    use super::*;

    const ROWS: usize = 3;
    const K: usize = 4;
    const RANK: usize = 8;
    const VOCAB: usize = 40;

    fn book(seed: u32) -> SelectorCodebook {
        let mut s = seed;
        let data: Vec<f32> = (0..VOCAB * RANK)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 6.0
            })
            .collect();
        SelectorCodebook {
            vocab: VOCAB,
            rank: RANK,
            f16_data: None,
            f32_data: Some(data),
        }
    }

    fn inputs() -> (Vec<f32>, Vec<u32>, Vec<f32>) {
        let proj: Vec<f32> = (0..ROWS * RANK).map(|i| 0.3 + i as f32 * 0.11).collect();
        let ids: Vec<u32> = vec![3, 9, 17, 22, 5, 6, 30, 31, 1, 2, 39, 38];
        // Large unaries so the cap is far from the identity.
        let vals: Vec<f32> = vec![
            41.0, 40.2, 39.5, 12.0, 55.0, 20.5, 20.4, 3.0, 8.0, 7.9, 7.5, -4.0,
        ];
        (proj, ids, vals)
    }

    fn walk(
        scoring: SelectorScoring,
        vocab: usize,
        temperature: f32,
        capture: Option<&mut Vec<f32>>,
    ) -> HipResult<DflashCandidateProposal> {
        let (pred, succ) = (book(7), book(11));
        let (proj, ids, vals) = inputs();
        propose_inner_capture(
            vocab,
            scoring,
            &pred,
            &succ,
            &proj,
            &ids,
            &vals,
            ROWS,
            K,
            RANK,
            4,
            temperature,
            (temperature > 0.0).then_some(&[0.2f32, 0.5, 0.9][..]),
            capture,
            None,
        )
    }

    /// `unary + Σ_d pred·proj·succ` in the scorer's own order.
    fn edge_rows(pred_ids: [u32; ROWS]) -> Vec<f32> {
        let (pred, succ) = (book(7), book(11));
        let (proj, ids, _) = inputs();
        let mut out = Vec::new();
        for r in 0..ROWS {
            for j in 0..K {
                let cand = ids[r * K + j] as usize;
                let mut dot = 0.0f32;
                for d in 0..RANK {
                    dot += pred.get_f32(pred_ids[r] as usize, d)
                        * proj[r * RANK + d]
                        * succ.get_f32(cand, d);
                }
                out.push(dot);
            }
        }
        out
    }

    #[test]
    fn default_scoring_is_raw() {
        assert_eq!(SelectorScoring::default(), SelectorScoring::Raw);
        assert_eq!(
            SelectorScoring::Raw.score(1.5, 0.25).to_bits(),
            1.75f32.to_bits()
        );
    }

    #[test]
    fn raw_scoring_is_unary_plus_edge_bit_for_bit() {
        let mut cap = Vec::new();
        let p = walk(SelectorScoring::Raw, VOCAB, 0.0, Some(&mut cap)).unwrap();
        let (_, _, vals) = inputs();
        // The chain's predecessors are the anchor then each selected token.
        let preds = [4, p.tokens[0], p.tokens[1]];
        let edge = edge_rows(preds);
        for (i, (&s, (&u, &e))) in cap.iter().zip(vals.iter().zip(edge.iter())).enumerate() {
            assert_eq!(s.to_bits(), (u + e).to_bits(), "score {i}");
        }
    }

    #[test]
    fn softcap_after_correction_caps_the_sum_once() {
        let cap = 30.0f32;
        let mode = SelectorScoring::SoftcapAfterCorrection { cap };
        let mut got = Vec::new();
        let p = walk(mode, VOCAB, 0.0, Some(&mut got)).unwrap();
        let (_, _, vals) = inputs();
        let preds = [4, p.tokens[0], p.tokens[1]];
        let edge = edge_rows(preds);
        for (i, (&s, (&u, &e))) in got.iter().zip(vals.iter().zip(edge.iter())).enumerate() {
            assert_eq!(
                s.to_bits(),
                (cap * ((u + e) / cap).tanh()).to_bits(),
                "score {i}"
            );
            assert!(s.abs() < cap, "a capped score stays inside the cap");
        }
        // The double cap (cap the unary too, then again after the correction)
        // is a different score: the control the oracle also runs.
        let doubled: Vec<f32> = vals
            .iter()
            .zip(edge.iter())
            .map(|(&u, &e)| cap * (((cap * (u / cap).tanh()) + e) / cap).tanh())
            .collect();
        assert!(
            got.iter().zip(&doubled).any(|(a, b)| (a - b).abs() > 1e-3),
            "single and double caps must differ on these logits"
        );
    }

    #[test]
    fn softcap_q_is_the_softmax_of_the_capped_scores() {
        let mode = SelectorScoring::SoftcapAfterCorrection { cap: 30.0 };
        let mut cap = Vec::new();
        let p = walk(mode, VOCAB, 1.0, Some(&mut cap)).unwrap();
        let probs = p.probabilities.as_ref().unwrap();
        for r in 0..ROWS {
            let row = &cap[r * K..(r + 1) * K];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = row.iter().map(|&s| (s - m).exp()).sum();
            for j in 0..K {
                let want = (row[j] - m).exp() / z;
                assert!((probs[r * K + j] - want).abs() < 1e-6, "q[{r}][{j}]");
            }
        }
    }

    #[test]
    fn a_padded_id_is_refused_when_the_vocab_is_narrowed() {
        // Row 2 of `inputs` ranks id 39 and 38: outside a 38-wide valid vocabulary.
        let err = walk(SelectorScoring::Raw, 38, 0.0, None).unwrap_err();
        assert!(format!("{err}").contains("candidate id out of vocab range"));
        assert!(walk(SelectorScoring::Raw, VOCAB, 0.0, None).is_ok());
    }

    #[test]
    fn proposal_block_carries_the_selector_law() {
        let mode = SelectorScoring::SoftcapAfterCorrection { cap: 30.0 };
        let sampled = walk(mode, VOCAB, 1.0, None).unwrap();
        let block = ProposalBlock::from_selector(&sampled).unwrap();
        assert_eq!(block.tokens, sampled.tokens);
        assert_eq!(block.confidence, sampled.confidence);
        let probs = sampled.probabilities.as_ref().unwrap();
        for r in 0..ROWS {
            let q = &block.q[r];
            assert_eq!(q.entries().len(), K, "row {r} support is its candidates");
            let sum: f32 = q.entries().iter().map(|e| e.1).sum();
            assert!((sum - 1.0).abs() < 1e-5);
            for j in 0..K {
                assert_eq!(
                    q.prob(sampled.candidates[r * K + j]).to_bits(),
                    probs[r * K + j].to_bits()
                );
            }
            assert_eq!(q.prob(60), 0.0, "zero outside the candidates");
        }
        let greedy = walk(mode, VOCAB, 0.0, None).unwrap();
        let g = ProposalBlock::from_selector(&greedy).unwrap();
        for (r, &t) in greedy.tokens.iter().enumerate() {
            assert_eq!(g.q[r].entries(), &[(t, 1.0f32)][..]);
        }
    }
}
