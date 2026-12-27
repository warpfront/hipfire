// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU body of Inkling-2-Mini's bundled DSpark draft (`mtp.safetensors` at
//! `thinkingmachines/Inkling-2-Mini@c9d02830`), bound to the shared DSpark
//! driver as a [`DsparkCommittedBody`].
//!
//! It reproduces the CPU reference (`hipfire-loader/examples/inkling_mtp/
//! reference.rs`, written from vLLM `b7a65380` `nvidia/dspark.py`) with
//! existing typed HIP operators only. Every tensor the reference stores in
//! BF16 is rounded to BF16 here at the same boundary (F32 math in between);
//! dot-product accumulation order is the operators', so the body matches the
//! reference within pinned tolerances, not bit for bit.
//!
//! * Committed context: each committed row's four taps (the streams entering
//!   visits 5, 23 and 41 of the looped schedule, then the final normalized
//!   state) are rounded to BF16, mixed with `bf16(softmax(fuse_weight[l]))`
//!   (F32, tap order), normalized by draft layer `l`'s `dflare_norm` and
//!   projected by the separate `k_proj_ctx` / `v_proj_ctx`; K gets
//!   `k_norm_ctx` and NeoX RoPE at the row's absolute position. Draft layers
//!   0 and 2 keep at least the last 1024 + 8 rows, layer 1 the whole prefix.
//! * Block: row 0 is the anchor's target embedding through the target
//!   `embed_norm`, rows 1..8 are `mask_embed`, at positions `P..P+8`; three
//!   pre-norm layers attend bidirectionally to the block plus the committed
//!   context before `P` (layers 0 and 2: the last 1024 positions before `P`).
//! * Head: base logits are the target unembed of fill-in rows `1..=k`; the
//!   recurrent Markov head starts from a zero state with the anchor as the
//!   previous id and `f_rnn` from the taps of row `P - 1`; `hidden_out` is
//!   folded into the unembed ([`InklingFold`]); logits are
//!   `bf16(30·tanh(bf16(base + bias)/30))` over the 200058 visible ids and the
//!   greedy pick is the first maximum. The product scorer picks on the device
//!   (`argmax_f32`: first maximum, ties to the lowest id) and keeps each id
//!   there as the next step's previous id, reading the window's ids back once;
//!   the host [`argmax_first`] over downloaded logits is the oracle
//!   ([`InklingDsparkBody::set_host_pick`], implied by tracing).
//!
//! Two target bindings share the body: [`Bf16TargetHead`] (the source
//! teacher's BF16 tensors, the CPU reference's) and [`PackedTargetHead`] via
//! [`load_packed_body`], the artifact's own packed trunk (qt44 embedding and
//! unembed read in place, the sidecar's stored fold) with no second target
//! tensor.

use crate::dspark_weights::{InklingDsparkConfig, InklingDsparkWeights, FOLD_BIAS, FOLD_WEIGHT};
use crate::gpu::Inkling2GpuWeights;
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::gemm::{GemmFamily, GemmParams};
use hipfire_dispatch::families::gemv::WeightRef;
use hipfire_dispatch::types::{DispatchError, KernelKey};
use hipfire_runtime::dspark_core::{DraftPick, DraftResult, DsparkCommittedBody, DsparkTapSchema};
use hipfire_runtime::llama::{weight_gemm, weight_gemv, WeightTensor};
use rayon::prelude::*;
use rdna_compute::dspark_tower::{DsparkGemmCfg, DsparkGemmIo};
use rdna_compute::tensor_ops::{argmax_f32, ArgmaxF32};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::ops::Deref;
use std::sync::Arc;

pub const HIDDEN: usize = 2304;
pub const N_HEAD: usize = 24;
pub const N_KV: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const FFN: usize = 9216;
pub const N_LAYER: usize = 3;
/// Drafted block rows: the anchor plus seven fill-in rows.
pub const BLOCK: usize = 8;
/// Proposals per window.
pub const K_MAX: usize = BLOCK - 1;
pub const RANK: usize = 256;
pub const N_TAP: usize = 4;
pub const LOCAL_WINDOW: usize = 1024;
pub const ROPE_THETA: f32 = 1_000_000.0;
pub const EPS: f32 = 1e-6;
pub const SOFTCAP: f32 = 30.0;
/// Visible (unpadded) vocabulary.
pub const VOCAB: usize = 200_058;
/// Padded vocabulary (`markov_w1` rows, target embedding/unembed rows).
pub const PADDED_VOCAB: usize = 201_024;
/// Ordered tap ids: the streams entering visits 5, 23 and 41 (0-based, loop
/// passes counted), then 48 = the final normalized state.
pub const TAP_VISITS: [usize; N_TAP] = [5, 23, 41, 48];
/// F32 values per committed tap row.
pub const TAP_ROW: usize = N_TAP * HIDDEN;
const LOCAL_LAYERS: [bool; N_LAYER] = [true, false, true];
const QD: usize = N_HEAD * HEAD_DIM;
const KVD: usize = N_KV * HEAD_DIM;
/// Rows a local layer keeps on compaction: its window plus one truncatable window.
const LOCAL_KEEP: usize = LOCAL_WINDOW + BLOCK;
/// Committed rows processed per ingest pass.
const INGEST_ROWS: usize = 256;
/// Last committed tap rows kept (f_rnn of the anchor, terminal truncation).
const TAP_RING: usize = 2 * BLOCK;
/// Global-layer context rows allocated up front (grown by doubling).
const GLOBAL_INITIAL_ROWS: usize = 4096;

/// FP32 → BF16 bits, round to nearest even (the reference's `.to(bf16)`).
pub fn bf16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return (x.to_bits() >> 16) as u16 | 0x40;
    }
    let b = x.to_bits();
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_from_f64(x: f64) -> u16 {
    let f = x as f32;
    if !x.is_finite() || f as f64 == x {
        return bf16_bits(f);
    }
    // Round to odd in F32 first, then RNE: one rounding of the F64 value.
    let mut b = f.to_bits();
    if (f as f64).abs() > x.abs() {
        b -= 1;
    }
    bf16_bits(f32::from_bits(b | 1))
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn hip<E: std::fmt::Debug>(what: &'static str) -> impl FnOnce(E) -> String {
    move |err| format!("inkling dspark: {what}: {err:?}")
}

/// Non-owning `shape` view of `t` starting `off` elements in.
fn view(t: &GpuTensor, off: usize, shape: &[usize]) -> GpuTensor {
    let es = t.dtype.size();
    let n: usize = shape.iter().product();
    GpuTensor {
        buf: t.buf.byte_view(off * es, n * es),
        shape: shape.to_vec(),
        dtype: t.dtype,
    }
}

fn round(gpu: &mut Gpu, t: &GpuTensor, n: usize) -> Result<(), String> {
    gpu.ffn_round_bf16_f32(t, n).map_err(hip("bf16 round"))
}

/// Typed dispatch of the draft's BF16-weight linears
/// (`KernelKey::GemmBf16XF32Batched`): `y[n, m] = x[n, k] · w[m, k]ᵀ`, F32
/// activations and output, F32 accumulation.
struct Lin {
    family: GemmFamily,
    ctx: DispatchCtx,
}

impl Lin {
    fn new(gpu: &Gpu) -> Self {
        Self {
            family: GemmFamily::new(),
            ctx: DispatchCtx::new(gpu),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &mut Gpu,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), DispatchError> {
        let w = WeightRef {
            buf: w,
            dtype: DType::BF16,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        };
        let params = GemmParams {
            w: &w,
            x,
            y,
            batch_size: n,
        };
        self.family
            .run_key(KernelKey::GemmBf16XF32Batched, &self.ctx, gpu, &params)
    }
}

/// `dst[dst_off..+n] = src[src_off..+n]` (F32 elements), stream ordered.
fn copy(
    gpu: &Gpu,
    dst: &GpuTensor,
    dst_off: usize,
    src: &GpuTensor,
    src_off: usize,
    n: usize,
) -> Result<(), String> {
    gpu.memcpy_dtod_at_auto(&dst.buf, dst_off * 4, &src.buf, src_off * 4, n * 4)
        .map_err(hip("d2d copy"))
}

fn upload_i32(gpu: &Gpu, dst: &GpuTensor, vals: &[i32]) -> Result<(), String> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.memcpy_htod_auto(&dst.buf.byte_view(0, bytes.len()), &bytes)
        .map_err(hip("upload i32"))
}

fn alloc(gpu: &mut Gpu, n: usize) -> Result<GpuTensor, String> {
    gpu.alloc_tensor(&[n], DType::F32).map_err(hip("alloc"))
}

fn upload_bf16(gpu: &mut Gpu, bytes: &[u8], shape: &[usize]) -> Result<GpuTensor, String> {
    let t = gpu.zeros(shape, DType::BF16).map_err(hip("alloc bf16"))?;
    gpu.memcpy_htod_auto(&t.buf, bytes)
        .map_err(hip("upload bf16"))?;
    Ok(t)
}

fn upload_f32(gpu: &mut Gpu, v: &[f32]) -> Result<GpuTensor, String> {
    gpu.upload_f32(v, &[v.len()]).map_err(hip("upload f32"))
}

fn widen(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// Raw BF16 bytes of `name` in a validated sidecar ([`InklingDsparkWeights::load`]
/// already checked the exact tensor inventory, dtypes and shapes).
fn sidecar_tensor<'a>(w: &'a InklingDsparkWeights, name: &str) -> Result<&'a [u8], String> {
    w.tensors
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t.data.as_slice())
        .ok_or_else(|| format!("inkling dspark: the sidecar has no {name}"))
}

/// The sidecar describes exactly the draft this body implements.
fn check_config(c: &InklingDsparkConfig) -> Result<(), String> {
    let ok = c.hidden_size == HIDDEN
        && c.num_hidden_layers == N_LAYER
        && c.num_attention_heads == N_HEAD
        && c.num_key_value_heads == N_KV
        && c.head_dim == HEAD_DIM
        && c.intermediate_size == FFN
        && c.block_size == BLOCK
        && c.proposal_capacity == K_MAX
        && c.markov_rank == RANK
        && c.markov_head_type == "rnn_hidden"
        && c.target_layer_ids == TAP_VISITS
        && c.local_layer_ids == [0, 2]
        && c.sliding_window_size == LOCAL_WINDOW
        && c.vocab_size == PADDED_VOCAB
        && c.unpadded_vocab_size == VOCAB
        && c.rms_norm_eps as f32 == EPS
        && c.rope_theta as f32 == ROPE_THETA
        && c.final_logit_softcapping as f32 == SOFTCAP;
    if ok {
        Ok(())
    } else {
        Err(format!(
            "inkling dspark: sidecar geometry {c:?} is not the v1 body's"
        ))
    }
}

/// `hidden_out` folded into the shared unembed: `w[v] = bf16(U[v] · W_hidden_out)`
/// (`[VOCAB, RANK]` BF16 bits) and `b[v] = bf16(U[v] · b_hidden_out)` (BF16-valued
/// F32), accumulated in F64 with one rounding, for the visible vocabulary.
pub struct InklingFold {
    pub w_bf16: Vec<u16>,
    pub b: Vec<f32>,
}

impl InklingFold {
    /// The fold the sidecar carries (`markov_head.hidden_out_fold.*`, derived
    /// by the packer from the paired trunk's effective unembed).
    pub fn from_sidecar(w: &InklingDsparkWeights) -> Result<Self, String> {
        let fw = sidecar_tensor(w, FOLD_WEIGHT)?;
        let fb = sidecar_tensor(w, FOLD_BIAS)?;
        if fw.len() < VOCAB * RANK * 2 || fb.len() < VOCAB * 2 {
            return Err("inkling dspark: sidecar fold shorter than the visible vocabulary".into());
        }
        Ok(Self {
            w_bf16: fw[..VOCAB * RANK * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect(),
            b: widen(&fb[..VOCAB * 2]),
        })
    }
}

impl InklingFold {
    /// Fold from the target's effective unembed rows (`unembed_row(v, out)`
    /// writes row `v`, `HIDDEN` F32) and the draft's `hidden_out`
    /// (`[HIDDEN, RANK]` weight, `[HIDDEN]` bias, F32 widenings).
    pub fn compute(
        unembed_row: &(dyn Fn(usize, &mut [f32]) + Sync),
        hidden_out_w: &[f32],
        hidden_out_b: &[f32],
    ) -> Result<Self, String> {
        if hidden_out_w.len() != HIDDEN * RANK || hidden_out_b.len() != HIDDEN {
            return Err("inkling dspark fold: hidden_out shape".into());
        }
        let rows: Vec<(Vec<u16>, f32)> = (0..VOCAB)
            .into_par_iter()
            .map_init(
                || vec![0.0f32; HIDDEN],
                |u, v| {
                    unembed_row(v, u);
                    Self::row(u, hidden_out_w, hidden_out_b)
                },
            )
            .collect();
        let mut w_bf16 = Vec::with_capacity(VOCAB * RANK);
        let mut b = Vec::with_capacity(VOCAB);
        for (w, bias) in rows {
            w_bf16.extend_from_slice(&w);
            b.push(bias);
        }
        Ok(Self { w_bf16, b })
    }

    /// One folded row from unembed row `u` (`HIDDEN`): `(w[RANK] BF16 bits, b)`.
    pub fn row(u: &[f32], hidden_out_w: &[f32], hidden_out_b: &[f32]) -> (Vec<u16>, f32) {
        let mut acc = [0.0f64; RANK];
        let mut b = 0.0f64;
        for (k, &uk) in u.iter().enumerate() {
            let uk = uk as f64;
            for (a, &h) in acc.iter_mut().zip(&hidden_out_w[k * RANK..(k + 1) * RANK]) {
                *a += uk * h as f64;
            }
            b += uk * hidden_out_b[k] as f64;
        }
        (
            acc.iter().map(|&a| bf16_from_f64(a)).collect(),
            bf16_to_f32(bf16_from_f64(b)),
        )
    }
}

/// The target tensors the draft shares: the input embedding through
/// `embed_norm` for the anchor row, and the unembed for the base logits.
pub trait InklingTargetHead {
    /// `out[0..HIDDEN] = bf16(rmsnorm(embed[id]) · embed_norm)` (F32).
    fn anchor_embedding(&mut self, gpu: &mut Gpu, id: u32, out: &GpuTensor) -> Result<(), String>;
    /// `out[r, v] = x[r] · U[v]` (F32) for `rows` rows of `x` (`[rows, HIDDEN]`)
    /// over the visible vocabulary `v < VOCAB`.
    fn unembed(
        &mut self,
        gpu: &mut Gpu,
        x: &GpuTensor,
        rows: usize,
        out: &GpuTensor,
    ) -> Result<(), String>;
    fn fork_lane(&self, gpu: &mut Gpu) -> Result<Box<dyn InklingTargetHead>, String> {
        let _ = gpu;
        Err("inkling dspark: target head cannot fork a lane".into())
    }
    fn free(self: Box<Self>, gpu: &mut Gpu);
}

struct Bf16TargetHeadWeights {
    embed: GpuTensor,
    embed_norm: GpuTensor,
    unembed: GpuTensor,
}

/// Raw BF16 target embedding / `embed_norm` / unembed, resident on the device
/// (the source teacher's tensors; the CPU reference binds the same ones).
pub struct Bf16TargetHead {
    weights: Arc<Bf16TargetHeadWeights>,
    id: GpuTensor,
    lin: Lin,
}

impl Bf16TargetHead {
    /// `embed`, `unembed`: `[PADDED_VOCAB, HIDDEN]` BF16 bytes; `embed_norm`:
    /// `[HIDDEN]` BF16 bytes.
    pub fn upload(
        gpu: &mut Gpu,
        embed: &[u8],
        embed_norm: &[u8],
        unembed: &[u8],
    ) -> Result<Self, String> {
        if embed.len() != PADDED_VOCAB * HIDDEN * 2
            || unembed.len() != PADDED_VOCAB * HIDDEN * 2
            || embed_norm.len() != HIDDEN * 2
        {
            return Err("inkling dspark target head: embed/unembed shape".into());
        }
        let weights = Arc::new(Bf16TargetHeadWeights {
            embed: upload_bf16(gpu, embed, &[PADDED_VOCAB, HIDDEN])?,
            embed_norm: upload_f32(gpu, &widen(embed_norm))?,
            unembed: upload_bf16(gpu, unembed, &[PADDED_VOCAB, HIDDEN])?,
        });
        Ok(Self {
            weights,
            id: gpu.upload_raw(&[0u8; 4], &[4]).map_err(hip("alloc id"))?,
            lin: Lin::new(gpu),
        })
    }
}

impl InklingTargetHead for Bf16TargetHead {
    fn anchor_embedding(&mut self, gpu: &mut Gpu, id: u32, out: &GpuTensor) -> Result<(), String> {
        if id as usize >= PADDED_VOCAB {
            return Err(format!(
                "inkling dspark: anchor id {id} outside the vocabulary"
            ));
        }
        upload_i32(gpu, &self.id, &[id as i32])?;
        let row = view(out, 0, &[HIDDEN]);
        gpu.embedding_lookup_bf16_batched(&self.weights.embed, &row, &self.id, 1, HIDDEN)
            .map_err(hip("anchor embedding"))?;
        gpu.rmsnorm_batched(&row, &self.weights.embed_norm, &row, 1, HIDDEN, EPS)
            .map_err(hip("anchor embed_norm"))?;
        round(gpu, &row, HIDDEN)
    }

    fn unembed(
        &mut self,
        gpu: &mut Gpu,
        x: &GpuTensor,
        rows: usize,
        out: &GpuTensor,
    ) -> Result<(), String> {
        let u = view(&self.weights.unembed, 0, &[VOCAB, HIDDEN]);
        self.lin
            .run(gpu, &u, x, out, VOCAB, HIDDEN, rows)
            .map_err(hip("unembed"))
    }

    fn fork_lane(&self, gpu: &mut Gpu) -> Result<Box<dyn InklingTargetHead>, String> {
        Ok(Box::new(Self {
            weights: Arc::clone(&self.weights),
            id: gpu.upload_raw(&[0u8; 4], &[4]).map_err(hip("alloc id"))?,
            lin: Lin::new(gpu),
        }))
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.id);
        if let Ok(weights) = Arc::try_unwrap(self.weights) {
            for t in [weights.embed, weights.embed_norm, weights.unembed] {
                let _ = gpu.free_tensor(t);
            }
        }
    }
}

/// The paired trunk's own packed head, bound without a second copy: the
/// unembed is a non-owning view of the trunk's device weight, `embed_norm` a
/// view of its F32 tensor, and the qt44 embedding table is read in place on the
/// host (a row decode per window; the table is never uploaded or cloned).
///
/// Base logits are the trunk's own head arithmetic (`weight_gemv` for one row,
/// the batched `weight_gemm` for 2..=[`K_MAX`] rows, as the prefill head does)
/// over the padded vocabulary, compacted to the visible one. The sidecar's fold
/// ([`InklingFold::from_sidecar`]) was derived from the same decoded unembed.
///
/// The views and the embedding pointer borrow the trunk: the body and its
/// lane forks must be freed before the trunk's `Inkling2GpuWeights`.
pub struct PackedTargetHead {
    weights: Arc<PackedTargetHeadWeights>,
    /// Owned scratch: `[K_MAX, PADDED_VOCAB]` raw logits before compaction.
    padded: GpuTensor,
}

struct PackedTargetHeadWeights {
    /// Non-owning: the trunk's unembed, all [`PADDED_VOCAB`] rows.
    unembed: WeightTensor,
    /// Non-owning: the trunk's F32 `embed_norm` (`[HIDDEN]`).
    embed_norm: GpuTensor,
    /// The trunk's host-resident qt44 embedding bytes (`PADDED_VOCAB` rows).
    embed: *const u8,
    embed_len: usize,
}

/// Packed bytes of one qt44 embedding row (`HIDDEN / 256` groups of 136 bytes).
const EMBED_ROW_BYTES: usize = HIDDEN / 256 * 136;

impl PackedTargetHead {
    /// Bind the packed head of `trunk`.
    ///
    /// # Safety
    /// `trunk` (its `unembed`, `embed_norm` and `embed_packed` allocations)
    /// must outlive the body and all lane forks and stay unmoved on device and
    /// host.
    pub unsafe fn bind(gpu: &mut Gpu, trunk: &Inkling2GpuWeights) -> Result<Self, String> {
        let u = &trunk.unembed;
        if u.m != PADDED_VOCAB || u.k != HIDDEN || u.awq_scale.is_some() {
            return Err(format!(
                "inkling dspark: trunk unembed is [{}, {}] (awq {}), not a plain [{PADDED_VOCAB}, {HIDDEN}]",
                u.m,
                u.k,
                u.awq_scale.is_some()
            ));
        }
        let e = &trunk.embed_packed;
        if e.quant_type != 44
            || e.rows != PADDED_VOCAB
            || e.cols != HIDDEN
            || e.bytes.len() != PADDED_VOCAB * EMBED_ROW_BYTES
        {
            return Err(format!(
                "inkling dspark: trunk embedding is qt{} [{}, {}] ({} bytes), not packed qt44 [{PADDED_VOCAB}, {HIDDEN}]",
                e.quant_type,
                e.rows,
                e.cols,
                e.bytes.len()
            ));
        }
        if trunk.embed_norm.numel() != HIDDEN || trunk.embed_norm.dtype != DType::F32 {
            return Err("inkling dspark: trunk embed_norm is not F32 [HIDDEN]".into());
        }
        let unembed = WeightTensor {
            buf: GpuTensor {
                buf: u.buf.buf.byte_view(0, u.buf.byte_size()),
                shape: u.buf.shape.clone(),
                dtype: u.buf.dtype,
            },
            gpu_dtype: u.gpu_dtype,
            m: u.m,
            k: u.k,
            row_stride: u.row_stride,
            awq_scale: None,
            lloyd_lut_e4m3: u.lloyd_lut_e4m3,
            lloyd_lut_f16: u.lloyd_lut_f16,
            lloyd_lut_c16: u.lloyd_lut_c16,
        };
        let weights = Arc::new(PackedTargetHeadWeights {
            unembed,
            embed_norm: view(&trunk.embed_norm, 0, &[HIDDEN]),
            embed: e.bytes.as_ptr(),
            embed_len: e.bytes.len(),
        });
        Ok(Self {
            weights,
            padded: alloc(gpu, K_MAX * PADDED_VOCAB)?,
        })
    }

    pub(crate) fn fork(&self, gpu: &mut Gpu) -> Result<Self, String> {
        Ok(Self {
            weights: Arc::clone(&self.weights),
            padded: alloc(gpu, K_MAX * PADDED_VOCAB)?,
        })
    }

    /// The host-decoded F32 row of embedding `id` (before `embed_norm`).
    pub fn embed_row(&self, id: u32) -> Result<Vec<f32>, String> {
        let id = id as usize;
        if id >= PADDED_VOCAB {
            return Err(format!(
                "inkling dspark: anchor id {id} outside the vocabulary"
            ));
        }
        debug_assert_eq!(self.weights.embed_len, PADDED_VOCAB * EMBED_ROW_BYTES);
        // SAFETY: bind keeps the trunk's packed bytes alive and unmodified.
        let packed = unsafe {
            std::slice::from_raw_parts(
                self.weights.embed.add(id * EMBED_ROW_BYTES),
                EMBED_ROW_BYTES,
            )
        };
        Ok(hipfire_runtime::weight_backend::dequantize_weight_to_f32(
            44, packed, HIDDEN,
        ))
    }

    /// The trunk head's raw logits over ALL [`PADDED_VOCAB`] rows for `rows`
    /// rows of `x`, into `out` (`[rows, PADDED_VOCAB]`). The same GEMV/GEMM
    /// as [`InklingTargetHead::unembed`] before its compaction; used only by
    /// the DFlash 2 oracle's padded-vocabulary negative control.
    pub fn unembed_padded(
        &mut self,
        gpu: &mut Gpu,
        x: &GpuTensor,
        rows: usize,
        out: &GpuTensor,
    ) -> Result<(), String> {
        if rows == 0 || rows > K_MAX {
            return Err(format!(
                "inkling dspark: padded unembed of {rows} rows outside 1..={K_MAX}"
            ));
        }
        let xv = view(x, 0, &[rows, HIDDEN]);
        let y = view(out, 0, &[rows, PADDED_VOCAB]);
        if rows == 1 {
            weight_gemv(
                gpu,
                &self.weights.unembed,
                &view(&xv, 0, &[HIDDEN]),
                &view(&y, 0, &[PADDED_VOCAB]),
            )
            .map_err(hip("padded unembed gemv"))
        } else {
            weight_gemm(gpu, &self.weights.unembed, &xv, &y, rows)
                .map_err(hip("padded unembed gemm"))
        }
    }
}

impl InklingTargetHead for PackedTargetHead {
    fn anchor_embedding(&mut self, gpu: &mut Gpu, id: u32, out: &GpuTensor) -> Result<(), String> {
        let row = self.embed_row(id)?;
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dst = view(out, 0, &[HIDDEN]);
        gpu.memcpy_htod_auto(&dst.buf, &bytes)
            .map_err(hip("anchor row upload"))?;
        gpu.rmsnorm_batched(&dst, &self.weights.embed_norm, &dst, 1, HIDDEN, EPS)
            .map_err(hip("anchor embed_norm"))?;
        round(gpu, &dst, HIDDEN)
    }

    fn unembed(
        &mut self,
        gpu: &mut Gpu,
        x: &GpuTensor,
        rows: usize,
        out: &GpuTensor,
    ) -> Result<(), String> {
        if rows == 0 || rows > K_MAX {
            return Err(format!(
                "inkling dspark: unembed of {rows} rows outside 1..={K_MAX}"
            ));
        }
        let xv = view(x, 0, &[rows, HIDDEN]);
        let y = view(&self.padded, 0, &[rows, PADDED_VOCAB]);
        if rows == 1 {
            weight_gemv(
                gpu,
                &self.weights.unembed,
                &view(&xv, 0, &[HIDDEN]),
                &view(&y, 0, &[PADDED_VOCAB]),
            )
            .map_err(hip("unembed gemv"))?;
        } else {
            weight_gemm(gpu, &self.weights.unembed, &xv, &y, rows).map_err(hip("unembed gemm"))?;
        }
        // [rows, PADDED_VOCAB] -> [rows, VOCAB]: drop the padding columns.
        gpu.memcpy_dtod_2d_at_ordered_async(
            &out.buf,
            0,
            VOCAB * 4,
            &self.padded.buf,
            0,
            PADDED_VOCAB * 4,
            VOCAB * 4,
            rows,
        )
        .map_err(hip("unembed compact"))
    }

    fn fork_lane(&self, gpu: &mut Gpu) -> Result<Box<dyn InklingTargetHead>, String> {
        Ok(Box::new(PackedTargetHead::fork(self, gpu)?))
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        // The unembed and embed_norm are the trunk's views: not freed here.
        let _ = gpu.free_tensor(self.padded);
    }
}

// ---------------------------------------------------------------------------
// Body
// ---------------------------------------------------------------------------

struct LayerWeights {
    local: bool,
    dflare_norm: GpuTensor,
    input_ln: GpuTensor,
    post_ln: GpuTensor,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
    k_norm_ctx: GpuTensor,
    /// `[q_proj; k_proj; v_proj]` rows, `[QD + 2 * KVD, HIDDEN]`.
    wqkv: GpuTensor,
    /// `[k_proj_ctx; v_proj_ctx]` rows, `[2 * KVD, HIDDEN]`.
    wkv_ctx: GpuTensor,
    wo: GpuTensor,
    /// `[gate_proj; up_proj]` rows, `[2 * FFN, HIDDEN]`.
    wgu: GpuTensor,
    w_down: GpuTensor,
}

impl LayerWeights {
    fn tensors(self) -> [GpuTensor; 11] {
        [
            self.dflare_norm,
            self.input_ln,
            self.post_ln,
            self.q_norm,
            self.k_norm,
            self.k_norm_ctx,
            self.wqkv,
            self.wkv_ctx,
            self.wo,
            self.wgu,
            self.w_down,
        ]
    }
}

struct Layer {
    weights: Arc<LayerWeights>,
    /// Context K/V for rows `[base, len)`, then `BLOCK` transient slots.
    k_ctx: GpuTensor,
    v_ctx: GpuTensor,
    slots: usize,
    base: usize,
}

impl Deref for Layer {
    type Target = LayerWeights;

    fn deref(&self) -> &Self::Target {
        &self.weights
    }
}

impl Layer {
    fn state_tensors(self) -> [GpuTensor; 2] {
        [self.k_ctx, self.v_ctx]
    }
}

/// Reusable activations.
struct Scratch {
    taps: GpuTensor,      // [INGEST_ROWS * TAP_ROW], BF16-rounded copy
    tap_major: GpuTensor, // [N_TAP * INGEST_ROWS * HIDDEN]
    mixed: GpuTensor,     // [INGEST_ROWS * HIDDEN]
    mix_tmp: GpuTensor,   // [INGEST_ROWS * HIDDEN]
    ctx_k: GpuTensor,     // [INGEST_ROWS * KVD]
    ctx_v: GpuTensor,     // [INGEST_ROWS * KVD]
    ctx_pos: GpuTensor,   // [INGEST_ROWS] i32
    x: GpuTensor,         // [BLOCK * HIDDEN]
    residual: GpuTensor,
    sum: GpuTensor,
    h: GpuTensor,
    o: GpuTensor,
    q: GpuTensor,    // [BLOCK * QD]
    attn: GpuTensor, // [BLOCK * QD]
    k: GpuTensor,    // [BLOCK * KVD]
    v: GpuTensor,
    g: GpuTensor, // [BLOCK * FFN]
    u: GpuTensor,
    act: GpuTensor,
    blk_pos: GpuTensor, // [BLOCK] i32
    frnn: GpuTensor,    // [HIDDEN]
    xctx: GpuTensor,    // [K_MAX * 2 * HIDDEN]
    ctx_raw: GpuTensor, // [K_MAX * 3 * RANK]
    sw: GpuTensor,      // [2 * RANK]: state | markov_w1[prev]
    rec: GpuTensor,     // [3 * RANK]
    raw: GpuTensor,     // [3 * RANK]
    keep: GpuTensor,    // [RANK]
    omg: GpuTensor,     // [RANK]
    upd: GpuTensor,     // [RANK]
    ones: GpuTensor,    // [RANK]
    base: GpuTensor,    // [K_MAX * VOCAB]
    bias: GpuTensor,    // [VOCAB]
    logits: GpuTensor,  // [VOCAB]
    prev: GpuTensor,    // Raw [4]
    picks: GpuTensor,   // Raw [4 * K_MAX]: device picks of the window
    st_a: GpuTensor,    // [RANK]: Markov state, ping
    st_b: GpuTensor,    // [RANK]: Markov state, pong
    zero_st: GpuTensor, // [RANK] zeros: the state before the first step
    latent: GpuTensor,  // [RANK]: the step's `hidden_out` input
    pick_ws: GpuTensor, // Raw, zero at rest: the pruned pick's workspace
    pick_hi: GpuTensor, // [VOCAB]: the pruned pick's upper bounds
}

impl Scratch {
    fn new(gpu: &mut Gpu) -> Result<Self, String> {
        let mut live: Vec<Option<GpuTensor>> = Vec::new();
        macro_rules! at {
            ($alloc:expr) => {
                match $alloc {
                    Ok(t) => {
                        live.push(Some(t));
                        live.len() - 1
                    }
                    Err(e) => {
                        for t in live.into_iter().rev().flatten() {
                            let _ = gpu.free_tensor(t);
                        }
                        return Err(e);
                    }
                }
            };
        }
        macro_rules! take {
            ($i:ident) => {
                live[$i].take().expect("scratch slot taken twice")
            };
        }
        let taps = at!(alloc(gpu, INGEST_ROWS * TAP_ROW));
        let tap_major = at!(alloc(gpu, N_TAP * INGEST_ROWS * HIDDEN));
        let mixed = at!(alloc(gpu, INGEST_ROWS * HIDDEN));
        let mix_tmp = at!(alloc(gpu, INGEST_ROWS * HIDDEN));
        let ctx_k = at!(alloc(gpu, INGEST_ROWS * KVD));
        let ctx_v = at!(alloc(gpu, INGEST_ROWS * KVD));
        let ctx_pos = at!(alloc(gpu, INGEST_ROWS));
        let x = at!(alloc(gpu, BLOCK * HIDDEN));
        let residual = at!(alloc(gpu, BLOCK * HIDDEN));
        let sum = at!(alloc(gpu, BLOCK * HIDDEN));
        let h = at!(alloc(gpu, BLOCK * HIDDEN));
        let o = at!(alloc(gpu, BLOCK * HIDDEN));
        let q = at!(alloc(gpu, BLOCK * QD));
        let attn = at!(alloc(gpu, BLOCK * QD));
        let k = at!(alloc(gpu, BLOCK * KVD));
        let v = at!(alloc(gpu, BLOCK * KVD));
        let g = at!(alloc(gpu, BLOCK * FFN));
        let u = at!(alloc(gpu, BLOCK * FFN));
        let act = at!(alloc(gpu, BLOCK * FFN));
        let blk_pos = at!(alloc(gpu, BLOCK));
        let frnn = at!(alloc(gpu, HIDDEN));
        let xctx = at!(alloc(gpu, K_MAX * 2 * HIDDEN));
        let ctx_raw = at!(alloc(gpu, K_MAX * 3 * RANK));
        let sw = at!(alloc(gpu, 2 * RANK));
        let rec = at!(alloc(gpu, 3 * RANK));
        let raw = at!(alloc(gpu, 3 * RANK));
        let keep = at!(alloc(gpu, RANK));
        let omg = at!(alloc(gpu, RANK));
        let upd = at!(alloc(gpu, RANK));
        let ones = at!(upload_f32(gpu, &[1.0f32; RANK]));
        let base = at!(alloc(gpu, K_MAX * VOCAB));
        let bias = at!(alloc(gpu, VOCAB));
        let logits = at!(alloc(gpu, VOCAB));
        let prev = at!(gpu.upload_raw(&[0u8; 4], &[4]).map_err(hip("alloc prev")));
        let picks = at!(gpu
            .upload_raw(&[0u8; 4 * K_MAX], &[4 * K_MAX])
            .map_err(hip("alloc picks")));
        let st_a = at!(alloc(gpu, RANK));
        let st_b = at!(alloc(gpu, RANK));
        let zero_st = at!(upload_f32(gpu, &[0.0f32; RANK]));
        let latent = at!(alloc(gpu, RANK));
        let pick_ws = at!(gpu
            .upload_raw(
                &vec![0u8; Gpu::DSPARK_PICK_WS_WORDS * 4],
                &[Gpu::DSPARK_PICK_WS_WORDS * 4],
            )
            .map_err(hip("alloc pick workspace")));
        let pick_hi = at!(alloc(gpu, VOCAB));
        Ok(Self {
            taps: take!(taps),
            tap_major: take!(tap_major),
            mixed: take!(mixed),
            mix_tmp: take!(mix_tmp),
            ctx_k: take!(ctx_k),
            ctx_v: take!(ctx_v),
            ctx_pos: take!(ctx_pos),
            x: take!(x),
            residual: take!(residual),
            sum: take!(sum),
            h: take!(h),
            o: take!(o),
            q: take!(q),
            attn: take!(attn),
            k: take!(k),
            v: take!(v),
            g: take!(g),
            u: take!(u),
            act: take!(act),
            blk_pos: take!(blk_pos),
            frnn: take!(frnn),
            xctx: take!(xctx),
            ctx_raw: take!(ctx_raw),
            sw: take!(sw),
            rec: take!(rec),
            raw: take!(raw),
            keep: take!(keep),
            omg: take!(omg),
            upd: take!(upd),
            ones: take!(ones),
            base: take!(base),
            bias: take!(bias),
            logits: take!(logits),
            prev: take!(prev),
            picks: take!(picks),
            st_a: take!(st_a),
            st_b: take!(st_b),
            zero_st: take!(zero_st),
            latent: take!(latent),
            pick_ws: take!(pick_ws),
            pick_hi: take!(pick_hi),
        })
    }

    fn tensors(self) -> Vec<GpuTensor> {
        vec![
            self.taps,
            self.tap_major,
            self.mixed,
            self.mix_tmp,
            self.ctx_k,
            self.ctx_v,
            self.ctx_pos,
            self.x,
            self.residual,
            self.sum,
            self.h,
            self.o,
            self.q,
            self.attn,
            self.k,
            self.v,
            self.g,
            self.u,
            self.act,
            self.blk_pos,
            self.frnn,
            self.xctx,
            self.ctx_raw,
            self.sw,
            self.rec,
            self.raw,
            self.keep,
            self.omg,
            self.upd,
            self.ones,
            self.base,
            self.bias,
            self.logits,
            self.prev,
            self.picks,
            self.st_a,
            self.st_b,
            self.zero_st,
            self.latent,
            self.pick_ws,
            self.pick_hi,
        ]
    }
}

/// What the last [`DsparkCommittedBody::score_block`] read, for state oracles.
#[derive(Clone, Debug, Default)]
pub struct InklingDraftTrace {
    /// Absolute position of the committed row `f_rnn` came from (`P - 1`).
    pub frnn_row: Option<usize>,
    /// The BF16-valued `f_rnn` vector (`[HIDDEN]`), when tracing.
    pub frnn: Vec<f32>,
    /// The Markov state after each step (`[k][RANK]`), when tracing.
    pub states: Vec<Vec<f32>>,
    /// The softcapped BF16-valued logits of each step (`[k][VOCAB]`), when tracing.
    pub logits: Vec<Vec<f32>>,
}

/// Which implementation of the draft tower `draft_block` runs. Both compute the
/// same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TowerRoute {
    /// The reference launch chain: typed-dispatch GEMMs and one launch per rounding,
    /// norm, rotation and add. The oracle the fused route is held bit-equal to.
    Chain,
    /// `rdna_compute::dspark_tower`: bandwidth-bound GEMMs with the BF16 roundings in
    /// their prologue and epilogue, and the post-projection and add-norm chains fused.
    Fused,
}

/// `(outputs per wave, k unroll)` of each tower GEMM of [`TowerRoute::Fused`]
/// (`DsparkGemmCfg::LAYOUTS`; `k % (32 * unroll) == 0`), and the fold's outputs per wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerGemms {
    /// `[q; k; v]` projection (K = [`HIDDEN`]).
    pub qkv: (usize, usize),
    /// Attention output projection (K = [`QD`]).
    pub o: (usize, usize),
    /// `[gate; up]` projection (K = [`HIDDEN`]).
    pub gu: (usize, usize),
    /// MLP down projection (K = [`FFN`]).
    pub down: (usize, usize),
    /// `[k_proj_ctx; v_proj_ctx]` of up to [`BLOCK`] committed rows (K = [`HIDDEN`]).
    pub kv: (usize, usize),
    /// The Markov head's per-row `rnn_proj` term (K = `2 * HIDDEN`).
    pub ctx: (usize, usize),
    /// Outputs per wave of the folded `hidden_out` GEMV (1, 2, 4 or 8).
    pub fold_os: usize,
}

impl TowerGemms {
    /// The layouts measured on `arch` (`BD-REPORT.md`).
    pub fn for_arch(_arch: &str) -> Self {
        Self {
            qkv: (2, 8),
            o: (2, 8),
            gu: (2, 8),
            down: (2, 8),
            kv: (2, 8),
            ctx: (1, 8),
            fold_os: 4,
        }
    }
}

pub struct InklingDsparkSharedWeights {
    layers: Vec<Arc<LayerWeights>>,
    norm: GpuTensor,
    mask_embed: GpuTensor,
    /// `mask_embed` repeated for the [`K_MAX`] fill-in rows.
    mask_rows: GpuTensor,
    markov_norm: GpuTensor,
    /// `bf16(softmax(fuse_weight[row]))`; rows 0..3 = draft layers, 3 = Markov.
    alpha: [[f32; N_TAP]; N_LAYER + 1],
    markov_w1: GpuTensor,
    /// `rnn_proj` columns `[2R, 2R + 2H)`: the per-row `[hidden, f_rnn]` term.
    rnn_w_ctx: GpuTensor,
    /// `rnn_proj` columns `[0, 2R)`: the sequential `[state, prev]` term.
    rnn_w_rec: GpuTensor,
    rnn_b: GpuTensor,
    fold_w: GpuTensor,
    fold_b: GpuTensor,
    /// 4-bit copy of `fold_w` (160 B per id) the pruned pick bounds the dot from.
    fold_pack: GpuTensor,
}

pub struct InklingDsparkState {
    shared: Arc<InklingDsparkSharedWeights>,
    layers: Vec<Layer>,
    head: Box<dyn InklingTargetHead>,
    /// BF16-rounded taps of the last `TAP_RING` committed rows, slot `pos % TAP_RING`.
    tap_ring: GpuTensor,
    s: Scratch,
    len: usize,
    position_capacity: usize,
    trace_enabled: bool,
    host_pick: bool,
    pruned_pick: bool,
    trace: InklingDraftTrace,
    lin: Lin,
    route: TowerRoute,
    gemms: TowerGemms,
}

impl Deref for InklingDsparkState {
    type Target = InklingDsparkSharedWeights;

    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}
impl InklingDsparkSharedWeights {
    fn free_gpu(self, gpu: &mut Gpu) {
        for layer in self.layers {
            if let Ok(weights) = Arc::try_unwrap(layer) {
                for t in weights.tensors() {
                    let _ = gpu.free_tensor(t);
                }
            }
        }
        for t in [
            self.norm,
            self.mask_embed,
            self.mask_rows,
            self.markov_norm,
            self.markov_w1,
            self.rnn_w_ctx,
            self.rnn_w_rec,
            self.rnn_b,
            self.fold_w,
            self.fold_b,
            self.fold_pack,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

fn free_layer_state(gpu: &mut Gpu, layers: Vec<Layer>) {
    for layer in layers {
        for t in layer.state_tensors() {
            let _ = gpu.free_tensor(t);
        }
    }
}

impl InklingDsparkState {
    fn fork(gpu: &mut Gpu, source: &Self) -> Result<Self, String> {
        let head = source.head.fork_lane(gpu)?;
        let mut layers = Vec::with_capacity(source.layers.len());
        for layer in &source.layers {
            let k_ctx = match alloc(gpu, layer.slots * KVD) {
                Ok(t) => t,
                Err(e) => {
                    free_layer_state(gpu, layers);
                    head.free(gpu);
                    return Err(e);
                }
            };
            let v_ctx = match alloc(gpu, layer.slots * KVD) {
                Ok(t) => t,
                Err(e) => {
                    let _ = gpu.free_tensor(k_ctx);
                    free_layer_state(gpu, layers);
                    head.free(gpu);
                    return Err(e);
                }
            };
            layers.push(Layer {
                weights: Arc::clone(&layer.weights),
                k_ctx,
                v_ctx,
                slots: layer.slots,
                base: 0,
            });
        }
        let s = match Scratch::new(gpu) {
            Ok(s) => s,
            Err(e) => {
                free_layer_state(gpu, layers);
                head.free(gpu);
                return Err(e);
            }
        };
        let tap_ring = match alloc(gpu, TAP_RING * TAP_ROW) {
            Ok(t) => t,
            Err(e) => {
                for t in s.tensors() {
                    let _ = gpu.free_tensor(t);
                }
                free_layer_state(gpu, layers);
                head.free(gpu);
                return Err(e);
            }
        };
        Ok(Self {
            shared: Arc::clone(&source.shared),
            layers,
            head,
            tap_ring,
            s,
            len: 0,
            position_capacity: source.position_capacity,
            trace_enabled: source.trace_enabled,
            host_pick: source.host_pick,
            pruned_pick: source.pruned_pick,
            trace: InklingDraftTrace::default(),
            lin: Lin::new(gpu),
            route: source.route,
            gemms: source.gemms,
        })
    }

    fn free(self, gpu: &mut Gpu) {
        let Self {
            shared,
            layers,
            head,
            tap_ring,
            s,
            ..
        } = self;
        head.free(gpu);
        free_layer_state(gpu, layers);
        for t in s.tensors() {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(tap_ring);
        if let Ok(shared) = Arc::try_unwrap(shared) {
            shared.free_gpu(gpu);
        }
    }
}

/// The Inkling-2-Mini DSpark draft body (see the module docs).
pub struct InklingDsparkBody {
    schema: DsparkTapSchema,
    state: InklingDsparkState,
}

impl Deref for InklingDsparkBody {
    type Target = InklingDsparkState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl std::ops::DerefMut for InklingDsparkBody {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

impl InklingDsparkBody {
    /// Upload the draft from a validated sidecar, bind the target `head` and
    /// the `fold` derived from that head's unembed ([`InklingFold::from_sidecar`]
    /// for the packed trunk). `position_capacity` bounds the absolute positions
    /// a drafted block may reach (the target's context capacity).
    pub fn load(
        gpu: &mut Gpu,
        src: &InklingDsparkWeights,
        head: Box<dyn InklingTargetHead>,
        fold: &InklingFold,
        position_capacity: usize,
    ) -> Result<Self, String> {
        if fold.w_bf16.len() != VOCAB * RANK || fold.b.len() != VOCAB {
            return Err("inkling dspark: fold shape".into());
        }
        let fold_w: Vec<u8> = fold.w_bf16.iter().flat_map(|w| w.to_le_bytes()).collect();
        Self::load_with_fold(gpu, src, head, &fold_w, &fold.b, position_capacity)
    }

    /// [`Self::load`] with the fold's `[VOCAB, RANK]` BF16 weight as raw
    /// little-endian bytes (the sidecar's stored form: no widening or copy).
    fn load_with_fold(
        gpu: &mut Gpu,
        src: &InklingDsparkWeights,
        head: Box<dyn InklingTargetHead>,
        fold_w_bytes: &[u8],
        fold_b: &[f32],
        position_capacity: usize,
    ) -> Result<Self, String> {
        check_config(&src.cfg)?;
        if fold_w_bytes.len() != VOCAB * RANK * 2 || fold_b.len() != VOCAB {
            return Err("inkling dspark: fold shape".into());
        }
        let bytes = |n: &str| sidecar_tensor(src, n);
        let f32w = |gpu: &mut Gpu, n: &str| -> Result<GpuTensor, String> {
            upload_f32(gpu, &widen(bytes(n)?))
        };
        let mut layers = Vec::with_capacity(N_LAYER);
        let mut shared_layers = Vec::with_capacity(N_LAYER);
        for (i, &local) in LOCAL_LAYERS.iter().enumerate() {
            let p = |n: &str| format!("layers.{i}.{n}");
            let bw = |gpu: &mut Gpu, n: &str, shape: &[usize]| -> Result<GpuTensor, String> {
                upload_bf16(gpu, bytes(&p(n))?, shape)
            };
            let bwc =
                |gpu: &mut Gpu, names: &[&str], shape: &[usize]| -> Result<GpuTensor, String> {
                    let mut all = Vec::new();
                    for n in names {
                        all.extend_from_slice(bytes(&p(n))?);
                    }
                    upload_bf16(gpu, &all, shape)
                };
            let slots = if local {
                2 * LOCAL_KEEP + INGEST_ROWS + BLOCK
            } else {
                position_capacity.min(GLOBAL_INITIAL_ROWS) + BLOCK
            };
            let weights = Arc::new(LayerWeights {
                local,
                dflare_norm: f32w(gpu, &p("dflare_norm.weight"))?,
                input_ln: f32w(gpu, &p("input_layernorm.weight"))?,
                post_ln: f32w(gpu, &p("post_attention_layernorm.weight"))?,
                q_norm: f32w(gpu, &p("self_attn.q_norm.weight"))?,
                k_norm: f32w(gpu, &p("self_attn.k_norm.weight"))?,
                k_norm_ctx: f32w(gpu, &p("self_attn.k_norm_ctx.weight"))?,
                wqkv: bwc(
                    gpu,
                    &[
                        "self_attn.q_proj.weight",
                        "self_attn.k_proj.weight",
                        "self_attn.v_proj.weight",
                    ],
                    &[QD + 2 * KVD, HIDDEN],
                )?,
                wkv_ctx: bwc(
                    gpu,
                    &["self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight"],
                    &[2 * KVD, HIDDEN],
                )?,
                wo: bw(gpu, "self_attn.o_proj.weight", &[HIDDEN, QD])?,
                wgu: bwc(
                    gpu,
                    &["mlp.gate_proj.weight", "mlp.up_proj.weight"],
                    &[2 * FFN, HIDDEN],
                )?,
                w_down: bw(gpu, "mlp.down_proj.weight", &[HIDDEN, FFN])?,
            });
            let k_ctx = alloc(gpu, slots * KVD)?;
            let v_ctx = match alloc(gpu, slots * KVD) {
                Ok(v) => v,
                Err(e) => {
                    let _ = gpu.free_tensor(k_ctx);
                    return Err(e);
                }
            };
            layers.push(Layer {
                weights: Arc::clone(&weights),
                k_ctx,
                v_ctx,
                slots,
                base: 0,
            });
            shared_layers.push(weights);
        }
        let fuse = widen(bytes("fuse_weight")?);
        let mut alpha = [[0.0f32; N_TAP]; N_LAYER + 1];
        for (r, row) in alpha.iter_mut().enumerate() {
            let x = &fuse[r * N_TAP..(r + 1) * N_TAP];
            let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (a, ev) in row.iter_mut().zip(&e) {
                *a = bf16_to_f32(bf16_bits(ev / sum));
            }
        }
        // Split rnn_proj [3R, 2R + 2H] by columns into the sequential and the
        // per-row operand.
        let rnn = bytes("markov_head.rnn_proj.weight")?;
        let cols = 2 * RANK + 2 * HIDDEN;
        let mut rec = Vec::with_capacity(3 * RANK * 2 * RANK * 2);
        let mut ctx = Vec::with_capacity(3 * RANK * 2 * HIDDEN * 2);
        for r in 0..3 * RANK {
            let row = &rnn[r * cols * 2..(r + 1) * cols * 2];
            rec.extend_from_slice(&row[..2 * RANK * 2]);
            ctx.extend_from_slice(&row[2 * RANK * 2..]);
        }
        let s = Scratch::new(gpu)?;
        let mask_rows = {
            let one = widen(bytes("mask_embed")?);
            let rows: Vec<f32> = (0..K_MAX).flat_map(|_| one.iter().copied()).collect();
            upload_f32(gpu, &rows)?
        };
        let shared = Arc::new(InklingDsparkSharedWeights {
            layers: shared_layers,
            norm: f32w(gpu, "norm.weight")?,
            mask_embed: f32w(gpu, "mask_embed")?,
            mask_rows,
            markov_norm: f32w(gpu, "markov_head.dflare_norm.weight")?,
            alpha,
            markov_w1: upload_bf16(
                gpu,
                bytes("markov_head.markov_w1.weight")?,
                &[PADDED_VOCAB, RANK],
            )?,
            rnn_w_ctx: upload_bf16(gpu, &ctx, &[3 * RANK, 2 * HIDDEN])?,
            rnn_w_rec: upload_bf16(gpu, &rec, &[3 * RANK, 2 * RANK])?,
            rnn_b: f32w(gpu, "markov_head.rnn_proj.bias")?,
            fold_w: upload_bf16(gpu, fold_w_bytes, &[VOCAB, RANK])?,
            fold_b: upload_f32(gpu, fold_b)?,
            fold_pack: gpu
                .zeros(&[VOCAB * Gpu::DSPARK_FOLD_PACK_ROW_BYTES], DType::Raw)
                .map_err(hip("alloc fold pack"))?,
        });
        let body = Self {
            schema: DsparkTapSchema {
                taps: TAP_VISITS.to_vec(),
                dim: HIDDEN,
            },
            state: InklingDsparkState {
                shared,
                layers,
                head,
                tap_ring: alloc(gpu, TAP_RING * TAP_ROW)?,
                s,
                len: 0,
                position_capacity,
                trace_enabled: false,
                host_pick: false,
                pruned_pick: true,
                trace: InklingDraftTrace::default(),
                lin: Lin::new(gpu),
                route: TowerRoute::Fused,
                gemms: TowerGemms::for_arch(&gpu.arch),
            },
        };
        gpu.dspark_fold_pack(&body.fold_w, &body.fold_pack, VOCAB)
            .map_err(hip("fold pack"))?;
        Ok(body)
    }
}

impl InklingDsparkState {
    /// `bf16(softmax(fuse_weight))` rows (draft layers 0..3, then Markov).
    pub fn alpha(&self) -> &[[f32; N_TAP]; N_LAYER + 1] {
        &self.alpha
    }

    /// Record `f_rnn` and the Markov states of each window (costs D2H copies).
    pub fn set_trace(&mut self, on: bool) {
        self.trace_enabled = on;
    }

    /// Pick each proposal on the host (download the softcapped logits, then
    /// [`argmax_first`]): the oracle for the device pick. Tracing implies it.
    pub fn set_host_pick(&mut self, on: bool) {
        self.host_pick = on;
    }

    /// Pick each device proposal without the full folded-logit pass (default on): the exact
    /// first maximum over the survivors of a norm bound (`rdna_compute::dspark_tower`, "Exact
    /// pick"); off runs the fold GEMV over every id and the argmax kernel, as the chain does.
    pub fn set_pruned_pick(&mut self, on: bool) {
        self.pruned_pick = on;
    }

    /// Survivors of the norm bound at the last pruned pick (0 before the first).
    pub fn last_pick_candidates(&self, gpu: &Gpu) -> Result<u32, String> {
        let b = gpu
            .download_raw_bytes(&raw_view(&self.s.pick_ws, 386 * 4, 4))
            .map_err(hip("pick candidates d2h"))?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Select the tower implementation (the fused route is the default; the chain is
    /// the oracle it is held bit-equal to).
    pub fn set_route(&mut self, route: TowerRoute) {
        self.route = route;
    }

    /// Override the fused route's GEMM layouts (the bench sweeps them).
    pub fn set_tower_gemms(&mut self, gemms: TowerGemms) {
        self.gemms = gemms;
    }

    /// The fused route's GEMM layouts.
    pub fn tower_gemms(&self) -> TowerGemms {
        self.gemms
    }

    /// What the last scored window read.
    pub fn trace(&self) -> &InklingDraftTrace {
        &self.trace
    }

    /// `out = Σ_t alpha[t] · src_t` (F32, tap order) for `n` values, where tap
    /// `t`'s values start `t * stride` elements into `src`.
    fn mix(
        gpu: &mut Gpu,
        alpha: &[f32; N_TAP],
        src: &GpuTensor,
        stride: usize,
        n: usize,
        out: &GpuTensor,
        tmp: &GpuTensor,
    ) -> Result<(), String> {
        let out_v = view(out, 0, &[n]);
        let tmp_v = view(tmp, 0, &[n]);
        copy(gpu, out, 0, src, 0, n)?;
        gpu.scale_f32(&out_v, alpha[0]).map_err(hip("mix scale"))?;
        for (t, &a) in alpha.iter().enumerate().skip(1) {
            copy(gpu, tmp, 0, src, t * stride, n)?;
            gpu.scale_f32(&tmp_v, a).map_err(hip("mix scale"))?;
            gpu.add_inplace_f32(&out_v, &tmp_v)
                .map_err(hip("mix add"))?;
        }
        Ok(())
    }

    /// Make room in `layer` for committed rows up to `new_len` plus the
    /// transient block tail.
    fn reserve(
        gpu: &mut Gpu,
        layer: &mut Layer,
        len: usize,
        new_len: usize,
        cap: usize,
    ) -> Result<(), String> {
        if new_len - layer.base + BLOCK <= layer.slots {
            return Ok(());
        }
        if layer.local {
            // Keep the last LOCAL_KEEP rows: a full window before any anchor a
            // one-window truncation can return to. Source and destination do
            // not overlap (`slots >= 2 * LOCAL_KEEP + INGEST_ROWS + BLOCK`).
            let keep = LOCAL_KEEP.min(len);
            let from = len - keep - layer.base;
            for t in [&layer.k_ctx, &layer.v_ctx] {
                copy(gpu, t, 0, t, from * KVD, keep * KVD)?;
            }
            layer.base = len - keep;
            if new_len - layer.base + BLOCK > layer.slots {
                return Err("inkling dspark: local context overflow".into());
            }
            return Ok(());
        }
        let slots = (2 * (layer.slots - BLOCK)).max(new_len).min(cap) + BLOCK;
        if new_len + BLOCK > slots {
            return Err(format!(
                "inkling dspark: {new_len} committed rows exceed the position capacity {cap}"
            ));
        }
        let k = alloc(gpu, slots * KVD)?;
        let v = alloc(gpu, slots * KVD)?;
        copy(gpu, &k, 0, &layer.k_ctx, 0, len * KVD)?;
        copy(gpu, &v, 0, &layer.v_ctx, 0, len * KVD)?;
        let _ = gpu.free_tensor(std::mem::replace(&mut layer.k_ctx, k));
        let _ = gpu.free_tensor(std::mem::replace(&mut layer.v_ctx, v));
        layer.slots = slots;
        Ok(())
    }

    /// Ingest committed rows `[start, start + rows)`, `rows <= INGEST_ROWS`,
    /// from `taps` rows `src_row..`.
    fn ingest_pass(
        &mut self,
        gpu: &mut Gpu,
        taps: &GpuTensor,
        src_row: usize,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        if self.route == TowerRoute::Fused {
            return self.ingest_pass_fused(gpu, taps, src_row, start, rows);
        }
        let s = &self.s;
        copy(gpu, &s.taps, 0, taps, src_row * TAP_ROW, rows * TAP_ROW)?;
        round(gpu, &s.taps, rows * TAP_ROW)?;
        for r in rows.saturating_sub(TAP_RING)..rows {
            let slot = (start + r) % TAP_RING;
            copy(
                gpu,
                &self.tap_ring,
                slot * TAP_ROW,
                &s.taps,
                r * TAP_ROW,
                TAP_ROW,
            )?;
        }
        // Tap-major copy so each tap of every row is one contiguous span.
        for t in 0..N_TAP {
            gpu.memcpy_dtod_2d_at_ordered_async(
                &s.tap_major.buf,
                t * rows * HIDDEN * 4,
                HIDDEN * 4,
                &s.taps.buf,
                t * HIDDEN * 4,
                TAP_ROW * 4,
                HIDDEN * 4,
                rows,
            )
            .map_err(hip("tap-major copy"))?;
        }
        let pos: Vec<i32> = (start..start + rows).map(|p| p as i32).collect();
        upload_i32(gpu, &s.ctx_pos, &pos)?;
        let n = rows * HIDDEN;
        let mixed = view(&s.mixed, 0, &[rows, HIDDEN]);
        let k = view(&s.ctx_k, 0, &[rows, KVD]);
        let v = view(&s.ctx_v, 0, &[rows, KVD]);
        let cap = self.position_capacity;
        for (l, layer) in self.layers.iter_mut().enumerate() {
            Self::reserve(gpu, layer, start, start + rows, cap)?;
            Self::mix(
                gpu,
                &self.shared.alpha[l],
                &s.tap_major,
                rows * HIDDEN,
                n,
                &s.mixed,
                &s.mix_tmp,
            )?;
            gpu.rmsnorm_batched(&mixed, &layer.dflare_norm, &mixed, rows, HIDDEN, EPS)
                .map_err(hip("dflare_norm"))?;
            round(gpu, &mixed, n)?;
            self.lin
                .run(
                    gpu,
                    &view(&layer.wkv_ctx, 0, &[KVD, HIDDEN]),
                    &mixed,
                    &k,
                    KVD,
                    HIDDEN,
                    rows,
                )
                .map_err(hip("k_proj_ctx"))?;
            self.lin
                .run(
                    gpu,
                    &view(&layer.wkv_ctx, KVD * HIDDEN, &[KVD, HIDDEN]),
                    &mixed,
                    &v,
                    KVD,
                    HIDDEN,
                    rows,
                )
                .map_err(hip("v_proj_ctx"))?;
            round(gpu, &k, rows * KVD)?;
            round(gpu, &v, rows * KVD)?;
            gpu.rmsnorm_batched(&k, &layer.k_norm_ctx, &k, rows * N_KV, HEAD_DIM, EPS)
                .map_err(hip("k_norm_ctx"))?;
            round(gpu, &k, rows * KVD)?;
            gpu.rope_batched_f32(&k, &k, &s.ctx_pos, 0, N_KV, HEAD_DIM, ROPE_THETA, rows)
                .map_err(hip("ctx rope"))?;
            round(gpu, &k, rows * KVD)?;
            let slot = start - layer.base;
            copy(gpu, &layer.k_ctx, slot * KVD, &k, 0, rows * KVD)?;
            copy(gpu, &layer.v_ctx, slot * KVD, &v, 0, rows * KVD)?;
        }
        self.len = start + rows;
        Ok(())
    }

    /// One draft layer over the block in `s.h` (normalized input) and
    /// `s.residual`, leaving the next normalized input in `s.h`.
    fn block_layer(&mut self, gpu: &mut Gpu, l: usize, position: usize) -> Result<(), String> {
        let s = &self.s;
        let layer = &self.layers[l];
        let h = view(&s.h, 0, &[BLOCK, HIDDEN]);
        let q = view(&s.q, 0, &[BLOCK, QD]);
        let k = view(&s.k, 0, &[BLOCK, KVD]);
        let v = view(&s.v, 0, &[BLOCK, KVD]);
        self.lin
            .run(
                gpu,
                &view(&layer.wqkv, 0, &[QD, HIDDEN]),
                &h,
                &q,
                QD,
                HIDDEN,
                BLOCK,
            )
            .map_err(hip("q_proj"))?;
        self.lin
            .run(
                gpu,
                &view(&layer.wqkv, QD * HIDDEN, &[KVD, HIDDEN]),
                &h,
                &k,
                KVD,
                HIDDEN,
                BLOCK,
            )
            .map_err(hip("k_proj"))?;
        self.lin
            .run(
                gpu,
                &view(&layer.wqkv, (QD + KVD) * HIDDEN, &[KVD, HIDDEN]),
                &h,
                &v,
                KVD,
                HIDDEN,
                BLOCK,
            )
            .map_err(hip("v_proj"))?;
        round(gpu, &q, BLOCK * QD)?;
        round(gpu, &k, BLOCK * KVD)?;
        round(gpu, &v, BLOCK * KVD)?;
        gpu.rmsnorm_batched(&q, &layer.q_norm, &q, BLOCK * N_HEAD, HEAD_DIM, EPS)
            .map_err(hip("q_norm"))?;
        gpu.rmsnorm_batched(&k, &layer.k_norm, &k, BLOCK * N_KV, HEAD_DIM, EPS)
            .map_err(hip("k_norm"))?;
        round(gpu, &q, BLOCK * QD)?;
        round(gpu, &k, BLOCK * KVD)?;
        gpu.rope_batched_f32(
            &q, &k, &s.blk_pos, N_HEAD, N_KV, HEAD_DIM, ROPE_THETA, BLOCK,
        )
        .map_err(hip("block rope"))?;
        round(gpu, &q, BLOCK * QD)?;
        round(gpu, &k, BLOCK * KVD)?;
        // The block's K/V sit in the transient slots right after the committed
        // rows, so the keys `[lo, P + BLOCK)` are one contiguous span.
        let tail = position - layer.base;
        copy(gpu, &layer.k_ctx, tail * KVD, &k, 0, BLOCK * KVD)?;
        copy(gpu, &layer.v_ctx, tail * KVD, &v, 0, BLOCK * KVD)?;
        let lo = if layer.local {
            position.saturating_sub(LOCAL_WINDOW)
        } else {
            0
        };
        if lo < layer.base {
            return Err(format!(
                "inkling dspark: layer {l} window starts at {lo} below its retained base {}",
                layer.base
            ));
        }
        let nk = position - lo + BLOCK;
        let kk = view(&layer.k_ctx, (lo - layer.base) * KVD, &[nk, KVD]);
        let vv = view(&layer.v_ctx, (lo - layer.base) * KVD, &[nk, KVD]);
        let attn = view(&s.attn, 0, &[BLOCK, QD]);
        gpu.attention_dflash_f32(&q, &kk, &vv, &attn, BLOCK, nk, N_HEAD, N_KV, HEAD_DIM)
            .map_err(hip("block attention"))?;
        round(gpu, &attn, BLOCK * QD)?;
        let n = BLOCK * HIDDEN;
        let o = view(&s.o, 0, &[BLOCK, HIDDEN]);
        self.lin
            .run(gpu, &layer.wo, &attn, &o, HIDDEN, QD, BLOCK)
            .map_err(hip("o_proj"))?;
        round(gpu, &o, n)?;
        // fused_add_rmsnorm: residual += o (stored BF16), norm of the F32 sum.
        let sum = view(&s.sum, 0, &[BLOCK, HIDDEN]);
        let residual = view(&s.residual, 0, &[BLOCK, HIDDEN]);
        gpu.add_f32(&residual, &o, &sum)
            .map_err(hip("attn residual"))?;
        copy(gpu, &residual, 0, &sum, 0, n)?;
        round(gpu, &residual, n)?;
        gpu.rmsnorm_batched(&sum, &layer.post_ln, &h, BLOCK, HIDDEN, EPS)
            .map_err(hip("post_attention_layernorm"))?;
        round(gpu, &h, n)?;
        let g = view(&s.g, 0, &[BLOCK, FFN]);
        let u = view(&s.u, 0, &[BLOCK, FFN]);
        let act = view(&s.act, 0, &[BLOCK, FFN]);
        self.lin
            .run(
                gpu,
                &view(&layer.wgu, 0, &[FFN, HIDDEN]),
                &h,
                &g,
                FFN,
                HIDDEN,
                BLOCK,
            )
            .map_err(hip("gate_proj"))?;
        self.lin
            .run(
                gpu,
                &view(&layer.wgu, FFN * HIDDEN, &[FFN, HIDDEN]),
                &h,
                &u,
                FFN,
                HIDDEN,
                BLOCK,
            )
            .map_err(hip("up_proj"))?;
        round(gpu, &g, BLOCK * FFN)?;
        round(gpu, &u, BLOCK * FFN)?;
        gpu.silu_mul_f32(&g, &u, &act).map_err(hip("silu_mul"))?;
        round(gpu, &act, BLOCK * FFN)?;
        self.lin
            .run(gpu, &layer.w_down, &act, &o, HIDDEN, FFN, BLOCK)
            .map_err(hip("down_proj"))?;
        round(gpu, &o, n)?;
        gpu.add_f32(&residual, &o, &sum)
            .map_err(hip("mlp residual"))?;
        copy(gpu, &residual, 0, &sum, 0, n)?;
        round(gpu, &residual, n)?;
        let next = if l + 1 < N_LAYER {
            &self.layers[l + 1].input_ln
        } else {
            &self.norm
        };
        gpu.rmsnorm_batched(&sum, next, &h, BLOCK, HIDDEN, EPS)
            .map_err(hip("next norm"))?;
        round(gpu, &h, n)
    }

    /// [`Self::block_layer`] over the fused tower kernels (`rdna_compute::dspark_tower`),
    /// bit for bit the same arithmetic: `s.h` and `s.residual` enter as in the chain, the
    /// closing add-norm stores the next normalized input (`next` norm weight) to `out`.
    fn block_layer_fused(
        &mut self,
        gpu: &mut Gpu,
        l: usize,
        position: usize,
        next: &GpuTensor,
        out: &GpuTensor,
    ) -> Result<(), String> {
        let s = &self.s;
        let layer = &self.layers[l];
        let cfg = |g: (usize, usize), round_x: bool| DsparkGemmCfg {
            os: g.0,
            ur: g.1,
            round_x,
            round_out: true,
        };
        let h = view(&s.h, 0, &[BLOCK, HIDDEN]);
        let q = view(&s.q, 0, &[BLOCK, QD]);
        let k = view(&s.k, 0, &[BLOCK, KVD]);
        let v = view(&s.v, 0, &[BLOCK, KVD]);
        gpu.dspark_gemm(
            cfg(self.gemms.qkv, false),
            &layer.wqkv,
            &h,
            [&q, &k, &v],
            QD + 2 * KVD,
            HIDDEN,
            BLOCK,
            QD,
            QD + KVD,
        )
        .map_err(hip("qkv_proj"))?;
        // The block's K/V sit in the transient slots right after the committed rows.
        let tail = position - layer.base;
        let k_dst = view(&layer.k_ctx, tail * KVD, &[BLOCK, KVD]);
        let v_dst = view(&layer.v_ctx, tail * KVD, &[BLOCK, KVD]);
        gpu.dspark_qk_post(
            &q,
            &k,
            &v,
            &k_dst,
            &v_dst,
            &layer.q_norm,
            &layer.k_norm,
            &s.blk_pos,
            N_HEAD,
            N_KV,
            BLOCK,
            EPS,
            ROPE_THETA,
        )
        .map_err(hip("qk_post"))?;
        let lo = if layer.local {
            position.saturating_sub(LOCAL_WINDOW)
        } else {
            0
        };
        if lo < layer.base {
            return Err(format!(
                "inkling dspark: layer {l} window starts at {lo} below its retained base {}",
                layer.base
            ));
        }
        let nk = position - lo + BLOCK;
        let kk = view(&layer.k_ctx, (lo - layer.base) * KVD, &[nk, KVD]);
        let vv = view(&layer.v_ctx, (lo - layer.base) * KVD, &[nk, KVD]);
        let attn = view(&s.attn, 0, &[BLOCK, QD]);
        gpu.attention_dflash_f32(&q, &kk, &vv, &attn, BLOCK, nk, N_HEAD, N_KV, HEAD_DIM)
            .map_err(hip("block attention"))?;
        let o = view(&s.o, 0, &[BLOCK, HIDDEN]);
        gpu.dspark_gemm(
            cfg(self.gemms.o, true),
            &layer.wo,
            &attn,
            [&o, &o, &o],
            HIDDEN,
            QD,
            BLOCK,
            HIDDEN,
            HIDDEN,
        )
        .map_err(hip("o_proj"))?;
        let residual = view(&s.residual, 0, &[BLOCK, HIDDEN]);
        gpu.dspark_add_norm(
            &residual,
            Some(&o),
            Some(&residual),
            &layer.post_ln,
            &h,
            BLOCK,
            HIDDEN,
            EPS,
        )
        .map_err(hip("post_attention_layernorm"))?;
        let g = view(&s.g, 0, &[BLOCK, FFN]);
        let u = view(&s.u, 0, &[BLOCK, FFN]);
        let act = view(&s.act, 0, &[BLOCK, FFN]);
        gpu.dspark_gemm(
            cfg(self.gemms.gu, false),
            &layer.wgu,
            &h,
            [&g, &u, &u],
            2 * FFN,
            HIDDEN,
            BLOCK,
            FFN,
            2 * FFN,
        )
        .map_err(hip("gate_up_proj"))?;
        gpu.silu_mul_f32(&g, &u, &act).map_err(hip("silu_mul"))?;
        gpu.dspark_gemm(
            cfg(self.gemms.down, true),
            &layer.w_down,
            &act,
            [&o, &o, &o],
            HIDDEN,
            FFN,
            BLOCK,
            HIDDEN,
            HIDDEN,
        )
        .map_err(hip("down_proj"))?;
        gpu.dspark_add_norm(
            &residual,
            Some(&o),
            Some(&residual),
            next,
            out,
            BLOCK,
            HIDDEN,
            EPS,
        )
        .map_err(hip("next norm"))
    }

    /// The block through the fused tower: the anchor row and the broadcast mask rows,
    /// the first input norm, three layers, the final norm into `x_head`.
    fn draft_block_fused(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        x_head: &GpuTensor,
    ) -> Result<(), String> {
        if x_head.numel() < BLOCK * HIDDEN {
            return Err("inkling dspark: x_head shorter than the block".into());
        }
        self.head.anchor_embedding(gpu, seed, &self.s.x)?;
        copy(gpu, &self.s.x, HIDDEN, &self.mask_rows, 0, K_MAX * HIDDEN)?;
        let pos: Vec<i32> = (position..position + BLOCK).map(|p| p as i32).collect();
        upload_i32(gpu, &self.s.blk_pos, &pos)?;
        let x = view(&self.s.x, 0, &[BLOCK, HIDDEN]);
        let h = view(&self.s.h, 0, &[BLOCK, HIDDEN]);
        let residual = view(&self.s.residual, 0, &[BLOCK, HIDDEN]);
        gpu.dspark_add_norm(
            &x,
            None,
            Some(&residual),
            &self.layers[0].input_ln,
            &h,
            BLOCK,
            HIDDEN,
            EPS,
        )
        .map_err(hip("input_layernorm"))?;
        let x_out = view(x_head, 0, &[BLOCK, HIDDEN]);
        for l in 0..N_LAYER {
            // `next` is a non-owning view: `self` stays free for the layer's own borrow.
            let next = if l + 1 < N_LAYER {
                view(&self.layers[l + 1].input_ln, 0, &[HIDDEN])
            } else {
                view(&self.norm, 0, &[HIDDEN])
            };
            let out = if l + 1 < N_LAYER { &h } else { &x_out };
            self.block_layer_fused(gpu, l, position, &next, out)?;
        }
        Ok(())
    }

    /// [`Self::ingest_pass`] over the fused kernels (`rdna_compute::dspark_tower`), bit for
    /// bit the same arithmetic: the taps are read in place (rounded on load) by one mix + norm
    /// launch per layer, the K/V projection of up to [`BLOCK`] rows is one GEMM, and one
    /// post-projection launch writes the cache slots.
    fn ingest_pass_fused(
        &mut self,
        gpu: &mut Gpu,
        taps: &GpuTensor,
        src_row: usize,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        let s = &self.s;
        let r0 = rows.saturating_sub(TAP_RING);
        let kept = view(taps, (src_row + r0) * TAP_ROW, &[(rows - r0) * TAP_ROW]);
        gpu.dspark_tap_ring(
            &kept,
            &self.tap_ring,
            (start + r0) % TAP_RING,
            TAP_RING,
            rows - r0,
            TAP_ROW,
        )
        .map_err(hip("tap ring"))?;
        let pos: Vec<i32> = (start..start + rows).map(|p| p as i32).collect();
        upload_i32(gpu, &s.ctx_pos, &pos)?;
        let src = view(taps, src_row * TAP_ROW, &[rows * TAP_ROW]);
        let mixed = view(&s.mixed, 0, &[rows, HIDDEN]);
        let k = view(&s.ctx_k, 0, &[rows, KVD]);
        let v = view(&s.ctx_v, 0, &[rows, KVD]);
        let cap = self.position_capacity;
        let cfg = DsparkGemmCfg {
            os: self.gemms.kv.0,
            ur: self.gemms.kv.1,
            round_x: false,
            round_out: true,
        };
        for (l, layer) in self.layers.iter_mut().enumerate() {
            Self::reserve(gpu, layer, start, start + rows, cap)?;
            gpu.dspark_mix_norm(
                &src,
                self.shared.alpha[l],
                TAP_ROW,
                HIDDEN,
                &layer.dflare_norm,
                &mixed,
                rows,
                HIDDEN,
                EPS,
            )
            .map_err(hip("dflare mix"))?;
            if rows <= BLOCK {
                gpu.dspark_gemm(
                    cfg,
                    &layer.wkv_ctx,
                    &mixed,
                    [&k, &v, &v],
                    2 * KVD,
                    HIDDEN,
                    rows,
                    KVD,
                    2 * KVD,
                )
                .map_err(hip("kv_proj_ctx"))?;
            } else {
                self.lin
                    .run(
                        gpu,
                        &view(&layer.wkv_ctx, 0, &[KVD, HIDDEN]),
                        &mixed,
                        &k,
                        KVD,
                        HIDDEN,
                        rows,
                    )
                    .map_err(hip("k_proj_ctx"))?;
                self.lin
                    .run(
                        gpu,
                        &view(&layer.wkv_ctx, KVD * HIDDEN, &[KVD, HIDDEN]),
                        &mixed,
                        &v,
                        KVD,
                        HIDDEN,
                        rows,
                    )
                    .map_err(hip("v_proj_ctx"))?;
                round(gpu, &k, rows * KVD)?;
                round(gpu, &v, rows * KVD)?;
            }
            let slot = start - layer.base;
            let k_dst = view(&layer.k_ctx, slot * KVD, &[rows, KVD]);
            let v_dst = view(&layer.v_ctx, slot * KVD, &[rows, KVD]);
            gpu.dspark_qk_post(
                &s.q,
                &k,
                &v,
                &k_dst,
                &v_dst,
                &layer.k_norm_ctx,
                &layer.k_norm_ctx,
                &s.ctx_pos,
                0,
                N_KV,
                rows,
                EPS,
                ROPE_THETA,
            )
            .map_err(hip("ctx post"))?;
        }
        self.len = start + rows;
        Ok(())
    }

    /// [`DsparkCommittedBody::score_block`] over the fused kernels: the f_rnn mix, the batched
    /// per-row `rnn_proj` term with its bias, and per step one Markov-step launch, one fold
    /// launch (logit epilogue included) and the pick.
    fn score_block_fused(
        &mut self,
        gpu: &mut Gpu,
        x_head: &GpuTensor,
        seed: u32,
        k: usize,
    ) -> Result<DraftResult, String> {
        let s = &self.s;
        let frnn_row = self.len - 1;
        let ring = view(&self.tap_ring, (frnn_row % TAP_RING) * TAP_ROW, &[TAP_ROW]);
        gpu.dspark_mix_norm(
            &ring,
            self.alpha[N_LAYER],
            TAP_ROW,
            HIDDEN,
            &self.markov_norm,
            &s.frnn,
            1,
            HIDDEN,
            EPS,
        )
        .map_err(hip("markov mix"))?;
        let rows = view(x_head, HIDDEN, &[k, HIDDEN]);
        let base = view(&s.base, 0, &[k, VOCAB]);
        self.head.unembed(gpu, &rows, k, &base)?;
        round(gpu, &base, k * VOCAB)?;
        // Per-row operand: rnn_b + [hidden_j, f_rnn] · W[:, 2R:].
        let ctx_raw = view(&s.ctx_raw, 0, &[k, 3 * RANK]);
        gpu.dspark_gemm_ex(
            DsparkGemmCfg {
                os: self.gemms.ctx.0,
                ur: self.gemms.ctx.1,
                round_x: false,
                round_out: false,
            },
            DsparkGemmIo {
                x_stride: HIDDEN,
                x_shared: Some((&s.frnn, HIDDEN)),
                bias: Some(&self.rnn_b),
            },
            &self.rnn_w_ctx,
            &rows,
            [&ctx_raw, &ctx_raw, &ctx_raw],
            3 * RANK,
            2 * HIDDEN,
            k,
            3 * RANK,
            3 * RANK,
        )
        .map_err(hip("rnn_proj ctx"))?;
        let mut trace = InklingDraftTrace {
            frnn_row: Some(frnn_row),
            ..Default::default()
        };
        if self.trace_enabled {
            trace.frnn = gpu
                .download_f32(&view(&s.frnn, 0, &[HIDDEN]))
                .map_err(hip("trace f_rnn"))?;
        }
        if seed as usize >= PADDED_VOCAB {
            return Err(format!(
                "inkling dspark: previous id {seed} outside the vocabulary"
            ));
        }
        let host_pick = self.host_pick || self.trace_enabled;
        let mut tokens = Vec::with_capacity(k);
        let mut host = Vec::new();
        let logits = view(&s.logits, 0, &[VOCAB]);
        for step in 0..k {
            let prev = if host_pick {
                let prev = tokens.last().copied().unwrap_or(seed);
                upload_i32(gpu, &s.prev, &[prev as i32])?;
                raw_view(&s.prev, 0, 4)
            } else if step == 0 {
                upload_i32(gpu, &s.prev, &[seed as i32])?;
                raw_view(&s.prev, 0, 4)
            } else {
                raw_view(&s.picks, (step - 1) * 4, 4)
            };
            let st_in = if step == 0 {
                &s.zero_st
            } else if step % 2 == 1 {
                &s.st_a
            } else {
                &s.st_b
            };
            let st_out = if step % 2 == 0 { &s.st_a } else { &s.st_b };
            let ctx_row = view(&s.ctx_raw, step * 3 * RANK, &[3 * RANK]);
            gpu.dspark_markov_step(
                &self.markov_w1,
                &prev,
                st_in,
                st_out,
                &self.rnn_w_rec,
                &ctx_row,
                &s.latent,
            )
            .map_err(hip("markov step"))?;
            let base_row = view(&s.base, step * VOCAB, &[VOCAB]);
            if host_pick || !self.pruned_pick {
                gpu.dspark_fold(
                    self.gemms.fold_os,
                    &self.fold_w,
                    &s.latent,
                    &self.fold_b,
                    &base_row,
                    &logits,
                    VOCAB,
                    SOFTCAP,
                )
                .map_err(hip("fold"))?;
            }
            if host_pick {
                gpu.download_f32_into(&logits, &mut host)
                    .map_err(hip("logits d2h"))?;
                if self.trace_enabled {
                    trace.states.push(
                        gpu.download_f32(&view(st_out, 0, &[RANK]))
                            .map_err(hip("trace state"))?,
                    );
                    trace.logits.push(host.clone());
                }
                tokens.push(argmax_first(&host));
            } else if self.pruned_pick {
                gpu.dspark_pick_fold(
                    &self.fold_w,
                    &self.fold_pack,
                    &s.latent,
                    &self.fold_b,
                    &base_row,
                    &s.pick_hi,
                    &s.pick_ws,
                    &raw_view(&s.picks, step * 4, 4),
                    VOCAB,
                    SOFTCAP,
                )
                .map_err(hip("pruned pick"))?;
            } else {
                argmax_f32(
                    gpu,
                    &ArgmaxF32 {
                        logits: &logits,
                        indices: &raw_view(&s.picks, step * 4, 4),
                        rows: 1,
                        vocab: VOCAB,
                    },
                )
                .map_err(hip("device pick"))?;
            }
        }
        if !host_pick {
            let picks = gpu
                .download_raw_bytes(&raw_view(&s.picks, 0, 4 * k))
                .map_err(hip("picks d2h"))?;
            tokens.extend(
                picks
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c)),
            );
        }
        self.trace = trace;
        Ok(DraftResult {
            tokens,
            logits: Vec::new(),
            confidence: Vec::new(),
        })
    }
}

/// First maximum; NaN never wins. The host oracle of the device pick
/// ([`pick_first_max`]): the draft's logits are softcapped, hence finite, and
/// on finite values the two agree on every tie.
pub fn argmax_first(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        let x = if x.is_nan() { f32::NEG_INFINITY } else { x };
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best as u32
}

/// Non-owning `Raw` view of `len` bytes of `t` starting `off` bytes in.
fn raw_view(t: &GpuTensor, off: usize, len: usize) -> GpuTensor {
    GpuTensor {
        buf: t.buf.byte_view(off, len),
        shape: vec![len],
        dtype: DType::Raw,
    }
}

/// The device pick: per row of `logits` (`[rows, vocab]` F32) the first index
/// of the largest finite value, read back (`rows` ids). The same kernel and
/// tie rule as the product scorer, which keeps the ids on the device between
/// steps. Equal to [`argmax_first`] on finite rows, ties included.
pub fn pick_first_max(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    rows: usize,
    vocab: usize,
) -> Result<Vec<u32>, String> {
    let idx = gpu
        .upload_raw(&vec![0u8; 4 * rows], &[4 * rows])
        .map_err(hip("alloc picks"))?;
    let r = argmax_f32(
        gpu,
        &ArgmaxF32 {
            logits,
            indices: &idx,
            rows,
            vocab,
        },
    )
    .map_err(hip("device pick"))
    .and_then(|()| gpu.download_raw_bytes(&idx).map_err(hip("picks d2h")));
    let _ = gpu.free_tensor(idx);
    Ok(r?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// Bind the draft to the artifact's packed trunk: the sidecar's draft tensors
/// and stored fold (`markov_head.hidden_out_fold.*`, uploaded straight from the
/// sidecar bytes, never refolded) plus the trunk's own embedding, `embed_norm`
/// and unembed as a [`PackedTargetHead`], so no second BF16 target tensor is
/// held. `src` must have been loaded against the identity of the same trunk
/// file `trunk` was uploaded from ([`InklingDsparkWeights::load`] checks the
/// embed, embed norm, unembed and fold digests); `position_capacity` is the
/// target's context capacity.
///
/// # Safety
/// The returned body and its lane forks borrow `trunk`'s unembed,
/// `embed_norm` and host embedding bytes: the parent frees all lanes and the
/// body before the trunk and keeps the trunk's weights unmoved.
pub unsafe fn load_packed_body(
    gpu: &mut Gpu,
    src: &InklingDsparkWeights,
    trunk: &Inkling2GpuWeights,
    position_capacity: usize,
) -> Result<InklingDsparkBody, String> {
    check_config(&src.cfg)?;
    let fw = sidecar_tensor(src, FOLD_WEIGHT)?;
    let fb = sidecar_tensor(src, FOLD_BIAS)?;
    if fw.len() < VOCAB * RANK * 2 || fb.len() < VOCAB * 2 {
        return Err("inkling dspark: sidecar fold shorter than the visible vocabulary".into());
    }
    let fold_b = widen(&fb[..VOCAB * 2]);
    let head = PackedTargetHead::bind(gpu, trunk)?;
    InklingDsparkBody::load_with_fold(
        gpu,
        src,
        Box::new(head),
        &fw[..VOCAB * RANK * 2],
        &fold_b,
        position_capacity,
    )
}

impl DsparkCommittedBody for InklingDsparkBody {
    fn tap_schema(&self) -> &DsparkTapSchema {
        &self.schema
    }
    fn fork_lane(&self, gpu: &mut Gpu) -> Option<Result<Box<dyn DsparkCommittedBody>, String>> {
        Some(InklingDsparkState::fork(gpu, &self.state).map(|state| {
            Box::new(Self {
                schema: self.schema.clone(),
                state,
            }) as Box<dyn DsparkCommittedBody>
        }))
    }

    fn block_size(&self) -> usize {
        BLOCK
    }

    fn proposal_capacity(&self) -> usize {
        K_MAX
    }

    fn committed_len(&self) -> usize {
        self.len
    }

    fn position_capacity(&self) -> usize {
        self.position_capacity
    }

    fn ingest_committed(
        &mut self,
        gpu: &mut Gpu,
        taps: &GpuTensor,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        if start != self.len {
            return Err(format!(
                "inkling dspark: ingest at {start} but {} rows are committed",
                self.len
            ));
        }
        if taps.numel() < rows * TAP_ROW || taps.dtype != DType::F32 {
            return Err("inkling dspark: tap rows shorter than the schema".into());
        }
        if start + rows + BLOCK > self.position_capacity + BLOCK {
            return Err(format!(
                "inkling dspark: committed rows through {} exceed the position capacity {}",
                start + rows,
                self.position_capacity
            ));
        }
        let mut done = 0;
        while done < rows {
            let n = (rows - done).min(INGEST_ROWS);
            self.ingest_pass(gpu, taps, done, start + done, n)?;
            done += n;
        }
        Ok(())
    }

    fn truncate_committed(&mut self, _gpu: &mut Gpu, len: usize) -> Result<(), String> {
        if len > self.len || self.len - len > BLOCK {
            return Err(format!(
                "inkling dspark: truncate {} committed rows to {len} (at most one window)",
                self.len
            ));
        }
        self.len = len;
        Ok(())
    }

    fn draft_block(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        x_head: &GpuTensor,
    ) -> Result<(), String> {
        if position != self.len {
            return Err(format!(
                "inkling dspark: anchor at {position} but {} rows are committed",
                self.len
            ));
        }
        if position == 0 {
            return Err("inkling dspark: no committed row before the anchor".into());
        }
        if position + BLOCK > self.position_capacity {
            return Err("inkling dspark: block crosses the position capacity".into());
        }
        if self.route == TowerRoute::Fused {
            return self.draft_block_fused(gpu, seed, position, x_head);
        }
        let n = BLOCK * HIDDEN;
        let (head, s) = (&mut self.state.head, &self.state.s);
        head.anchor_embedding(gpu, seed, &s.x)?;
        for j in 1..BLOCK {
            copy(gpu, &self.s.x, j * HIDDEN, &self.mask_embed, 0, HIDDEN)?;
        }
        copy(gpu, &self.s.residual, 0, &self.s.x, 0, n)?;
        let pos: Vec<i32> = (position..position + BLOCK).map(|p| p as i32).collect();
        upload_i32(gpu, &self.s.blk_pos, &pos)?;
        let x = view(&self.s.x, 0, &[BLOCK, HIDDEN]);
        let h = view(&self.s.h, 0, &[BLOCK, HIDDEN]);
        gpu.rmsnorm_batched(&x, &self.layers[0].input_ln, &h, BLOCK, HIDDEN, EPS)
            .map_err(hip("input_layernorm"))?;
        round(gpu, &h, n)?;
        for l in 0..N_LAYER {
            self.block_layer(gpu, l, position)?;
        }
        if x_head.numel() < n {
            return Err("inkling dspark: x_head shorter than the block".into());
        }
        copy(gpu, x_head, 0, &self.s.h, 0, n)
    }

    fn score_block_with(
        &mut self,
        gpu: &mut Gpu,
        x_head: &GpuTensor,
        seed: u32,
        k: usize,
        mut pick: Option<&mut DraftPick<'_>>,
    ) -> Result<DraftResult, String> {
        let body = &mut self.state;
        if k == 0 || k > K_MAX {
            return Err(format!("inkling dspark: k {k} outside 1..={K_MAX}"));
        }
        if body.len == 0 {
            return Err("inkling dspark: no committed row for f_rnn".into());
        }
        if body.route == TowerRoute::Fused {
            return body.score_block_fused(gpu, x_head, seed, k);
        }
        let s = &body.s;
        // f_rnn from the last committed row, P - 1 (never the anchor's row).
        let frnn_row = body.len - 1;
        let ring = view(&body.tap_ring, (frnn_row % TAP_RING) * TAP_ROW, &[TAP_ROW]);
        InklingDsparkState::mix(
            gpu,
            &body.shared.alpha[N_LAYER],
            &ring,
            HIDDEN,
            HIDDEN,
            &s.frnn,
            &s.mix_tmp,
        )?;
        let frnn = view(&s.frnn, 0, &[1, HIDDEN]);
        gpu.rmsnorm_batched(&frnn, &body.shared.markov_norm, &frnn, 1, HIDDEN, EPS)
            .map_err(hip("markov dflare_norm"))?;
        round(gpu, &frnn, HIDDEN)?;
        // Base logits of fill-in rows 1..=k.
        let rows = view(x_head, HIDDEN, &[k, HIDDEN]);
        let base = view(&s.base, 0, &[k, VOCAB]);
        body.head.unembed(gpu, &rows, k, &base)?;
        round(gpu, &base, k * VOCAB)?;
        // Per-row operand: rnn_b + [hidden_j, f_rnn] · W[:, 2R:].
        for j in 0..k {
            copy(
                gpu,
                &s.xctx,
                j * 2 * HIDDEN,
                x_head,
                (j + 1) * HIDDEN,
                HIDDEN,
            )?;
            copy(gpu, &s.xctx, j * 2 * HIDDEN + HIDDEN, &s.frnn, 0, HIDDEN)?;
        }
        let xctx = view(&s.xctx, 0, &[k, 2 * HIDDEN]);
        let ctx_raw = view(&s.ctx_raw, 0, &[k, 3 * RANK]);
        body.lin
            .run(
                gpu,
                &body.shared.rnn_w_ctx,
                &xctx,
                &ctx_raw,
                3 * RANK,
                2 * HIDDEN,
                k,
            )
            .map_err(hip("rnn_proj ctx"))?;
        for j in 0..k {
            let row = view(&s.ctx_raw, j * 3 * RANK, &[3 * RANK]);
            gpu.add_inplace_f32(&row, &body.shared.rnn_b)
                .map_err(hip("rnn_proj bias"))?;
        }
        let state = view(&s.sw, 0, &[RANK]);
        let w1 = view(&s.sw, RANK, &[RANK]);
        gpu.fill_f32(&state, 0.0).map_err(hip("zero state"))?;
        let gate = view(&s.raw, 0, &[RANK]);
        let cand = view(&s.raw, RANK, &[RANK]);
        let co = view(&s.raw, RANK, &[2 * RANK]);
        let latent = view(&s.raw, 2 * RANK, &[1, RANK]);
        let bias = view(&s.bias, 0, &[VOCAB]);
        let logits = view(&s.logits, 0, &[VOCAB]);
        let mut trace = InklingDraftTrace {
            frnn_row: Some(frnn_row),
            ..Default::default()
        };
        if body.trace_enabled {
            trace.frnn = gpu
                .download_f32(&view(&s.frnn, 0, &[HIDDEN]))
                .map_err(hip("trace f_rnn"))?;
        }
        if seed as usize >= PADDED_VOCAB {
            return Err(format!(
                "inkling dspark: previous id {seed} outside the vocabulary"
            ));
        }
        // Product path: each step's argmax stays on the device (it is the next
        // step's previous id) and the window's ids are read back once. The host
        // path (oracle, and tracing) downloads every step's logits instead.
        // A sampled proposal reads each step's row on the host too.
        let host_pick = body.host_pick || body.trace_enabled || pick.is_some();
        let mut tokens = Vec::with_capacity(k);
        let mut host = Vec::new();
        for step in 0..k {
            if host_pick {
                let prev = tokens.last().copied().unwrap_or(seed);
                upload_i32(gpu, &s.prev, &[prev as i32])?;
            } else if step == 0 {
                upload_i32(gpu, &s.prev, &[seed as i32])?;
            } else {
                copy(gpu, &s.prev, 0, &s.picks, step - 1, 1)?;
            }
            gpu.embedding_lookup_bf16_batched(&body.shared.markov_w1, &w1, &s.prev, 1, RANK)
                .map_err(hip("markov_w1"))?;
            let sw = view(&s.sw, 0, &[1, 2 * RANK]);
            let rec = view(&s.rec, 0, &[1, 3 * RANK]);
            body.lin
                .run(
                    gpu,
                    &body.shared.rnn_w_rec,
                    &sw,
                    &rec,
                    3 * RANK,
                    2 * RANK,
                    1,
                )
                .map_err(hip("rnn_proj rec"))?;
            let ctx_row = view(&s.ctx_raw, step * 3 * RANK, &[3 * RANK]);
            let raw = view(&s.raw, 0, &[3 * RANK]);
            gpu.add_f32(&ctx_row, &rec, &raw).map_err(hip("rnn raw"))?;
            round(gpu, &raw, 3 * RANK)?;
            // markov_gate: gate = σ, candidate and output = tanh, BF16 between.
            gpu.sigmoid_f32(&gate).map_err(hip("gate sigmoid"))?;
            gpu.logit_softcap_f32(&co, 2 * RANK, 1.0)
                .map_err(hip("tanh"))?;
            round(gpu, &raw, 3 * RANK)?;
            gpu.mul_f32(&gate, &state, &s.keep).map_err(hip("keep"))?;
            round(gpu, &s.keep, RANK)?;
            copy(gpu, &s.omg, 0, &s.raw, 0, RANK)?;
            gpu.scale_f32(&s.omg, -1.0).map_err(hip("1 - gate"))?;
            gpu.add_f32(&s.ones, &s.omg, &s.omg)
                .map_err(hip("1 - gate"))?;
            round(gpu, &s.omg, RANK)?;
            gpu.mul_f32(&s.omg, &cand, &s.upd).map_err(hip("update"))?;
            round(gpu, &s.upd, RANK)?;
            gpu.add_f32(&s.keep, &s.upd, &state).map_err(hip("state"))?;
            round(gpu, &state, RANK)?;
            // Folded hidden_out correction, then the target softcap.
            body.lin
                .run(gpu, &body.shared.fold_w, &latent, &bias, VOCAB, RANK, 1)
                .map_err(hip("fold"))?;
            gpu.add_inplace_f32(&bias, &body.shared.fold_b)
                .map_err(hip("fold bias"))?;
            round(gpu, &bias, VOCAB)?;
            let base_row = view(&s.base, step * VOCAB, &[VOCAB]);
            gpu.add_f32(&base_row, &bias, &logits)
                .map_err(hip("logits"))?;
            round(gpu, &logits, VOCAB)?;
            gpu.logit_softcap_f32(&logits, VOCAB, SOFTCAP)
                .map_err(hip("softcap"))?;
            round(gpu, &logits, VOCAB)?;
            if host_pick {
                gpu.download_f32_into(&logits, &mut host)
                    .map_err(hip("logits d2h"))?;
                if body.trace_enabled {
                    trace
                        .states
                        .push(gpu.download_f32(&state).map_err(hip("trace state"))?);
                    trace.logits.push(host.clone());
                }
                tokens.push(match pick.as_mut() {
                    Some(f) => f(step, &mut host)?,
                    None => argmax_first(&host),
                });
            } else {
                argmax_f32(
                    gpu,
                    &ArgmaxF32 {
                        logits: &logits,
                        indices: &raw_view(&s.picks, step * 4, 4),
                        rows: 1,
                        vocab: VOCAB,
                    },
                )
                .map_err(hip("device pick"))?;
            }
        }
        if !host_pick {
            let picks = gpu
                .download_raw_bytes(&raw_view(&s.picks, 0, 4 * k))
                .map_err(hip("picks d2h"))?;
            tokens.extend(
                picks
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c)),
            );
        }
        body.trace = trace;
        Ok(DraftResult {
            tokens,
            logits: Vec::new(),
            confidence: Vec::new(),
        })
    }

    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.len = 0;
        for layer in &mut self.layers {
            layer.base = 0;
        }
        self.trace = InklingDraftTrace::default();
        Ok(())
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        self.state.free(gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_matches_the_reference() {
        assert_eq!(bf16_bits(1.0), 0x3F80);
        // Ties to even: 1 + 2^-8 sits halfway between 1 and 1 + 2^-7.
        assert_eq!(bf16_bits(1.0 + 1.0 / 256.0), 0x3F80);
        assert_eq!(bf16_bits(1.0 + 3.0 / 256.0), 0x3F82);
        assert_eq!(bf16_to_f32(bf16_bits(-2.5)), -2.5);
        // F64 rounds once: just above a tie rounds up even when F32 lands on it.
        let tie = 1.0f64 + 1.0 / 256.0;
        assert_eq!(bf16_from_f64(tie + 1e-12), 0x3F81);
        assert_eq!(bf16_from_f64(tie), 0x3F80);
    }

    #[test]
    fn taps_are_the_inputs_to_visits_5_23_41_and_the_final_norm() {
        assert_eq!(TAP_VISITS, [5, 23, 41, 48]);
        assert_eq!(TAP_ROW, 4 * 2304);
    }

    #[test]
    fn fold_accumulates_in_f64_and_rounds_once() {
        let mut hw = vec![0.0f32; HIDDEN * RANK];
        let mut hb = vec![0.0f32; HIDDEN];
        hw[0] = 1.0; // w[v][0] = U[v][0]
        hw[RANK + 1] = 0.5; // w[v][1] = U[v][1] / 2
        hb[0] = 2.0;
        let row = |v: usize, out: &mut [f32]| {
            out.fill(0.0);
            out[0] = v as f32;
            out[1] = 3.0;
        };
        let f = InklingFold::compute(&row, &hw, &hb).unwrap();
        assert_eq!(f.w_bf16.len(), VOCAB * RANK);
        assert_eq!(bf16_to_f32(f.w_bf16[7 * RANK]), 7.0);
        assert_eq!(bf16_to_f32(f.w_bf16[7 * RANK + 1]), 1.5);
        assert_eq!(f.b[7], 14.0);
        // 1001 is not BF16-representable: one RNE rounding.
        assert_eq!(f.b[1001] as f64, bf16_to_f32(bf16_from_f64(2002.0)) as f64);
    }

    #[test]
    fn argmax_takes_the_first_maximum_and_never_nan() {
        assert_eq!(argmax_first(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_first(&[f32::NAN, 0.5, 0.5]), 1);
    }
}
