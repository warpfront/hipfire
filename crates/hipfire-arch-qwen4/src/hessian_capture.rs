// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! In-forward routed-expert Hessian capture for GPTQ-style requantization of the
//! Qwen4 MoE experts.
//!
//! For a chosen set of MoE layers the production chunk forward feeds, per routed
//! expert `e`, two unnormalized Gram matrices (F32 accumulate, F32 store):
//!
//! * **gate/up input**, `K = hidden`: the MoE input rows (`scratch.hc_mixed`, the
//!   RMS-normalized activation before any FWHT) of every token routed to `e`.
//! * **down input**, `K = moe_intermediate`: the raw SwiGLU activation
//!   `silu(gate) * up` of those routed slots, before the down projection's FWHT.
//!   It is read through the typed [`SwigluTap`] seam of the sealed grouped chain
//!   (one extra read-only unscatter into this module's buffer), so it is the capture
//!   model's own activation with the recipe's BF16 round trips; routes that do not
//!   materialize it report themselves and the capture fails loudly instead of
//!   skipping rows.
//!
//! Each matrix comes in two weightings, selectable with [`HessianWeights`]:
//!
//! * `unit`: `G = Σ x xᵀ` — the plain unnormalized Hessian numerator.
//! * `p2`: `G = Σ p² x xᵀ` with `p` the entry's routing probability (the
//!   `moe_topk_weights` the combine applies). This is the objective of the
//!   Flash-Next requant solver, which forms `H = (x·p)ᵀ(x·p) / n`,
//!   so `p2 / count` reproduces its `H`.
//!
//! Accumulation is on the GPU, one batched launch per layer and chunk
//! (`Gpu::calib_hessian_routed_f32`): the host counting-sorts the chunk's routed
//! entries by expert (small index/weight uploads) and the kernel tiles every
//! expert's `K × K` upper triangle in one grid. The lower triangle is mirrored when a
//! layer is written. [`cpu_routed_gram`] is the same arithmetic on the host and the
//! unit-test oracle.
//!
//! # Output
//!
//! One pass covers a layer subset; at the end of the pass every layer is written, one
//! layer at a time, so a caller can pipeline capture → solve → delete:
//!
//! * `L{LL}.p2.hfhs`, `L{LL}.unit.hfhs` (per selected [`HessianWeights`]): HFHS v1
//!   (the `hessian_io` sidecar format of `hipfire-quantize`), `2 * experts` records of
//!   dense row-major F32 `K × K`, named `model.language_model.layers.{L}.mlp.experts.
//!   gate_up_proj` (`K = hidden`) and `…down_proj` (`K = moe_intermediate`) with
//!   `expert_idx = e` (the fused expert tensors' safetensors names). Values are
//!   UNNORMALIZED sums; divide by the sidecar's per-expert `count` for the mean.
//! * `L{LL}.json`, written last (its presence marks the layer complete): per-expert
//!   routed-token `count` (the accumulated windows) and `sum_p` / `sum_p2`, plus
//!   `count_even` / `count_odd` — the routed tokens of even / odd window indices of the
//!   windows that were run, the "≥ 128 tokens per half" admission count of the solver's
//!   chunk-parity train/test split (a split run skips the other parity's windows, so that
//!   half reads 0 and the sidecar says `parity_counts_complete: false`).
//!
//! Files are written to `*.partial` and renamed, so a visible `.hfhs` is complete.

use crate::config::Qwen4Config;
use hipfire_dispatch::pipeline::moe_capture::{install_swiglu_tap, SwigluTap, SwigluTapGuard};
use hipfire_dispatch::pipeline::MoeStepHooks;
use hipfire_dispatch::types::DispatchError;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

/// Tile edge of the routed Hessian kernel (`calib_reduce.hip`): the lower triangle is
/// whole tiles strictly below the tile diagonal.
pub const TILE: usize = 16;

/// Schema tag of the per-layer sidecar JSON.
pub const SIDECAR_SCHEMA: &str = "hipfire.qwen4.hessian_capture.layer.v1";

/// Which weightings of `x xᵀ` are accumulated and written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HessianWeights {
    /// `Σ p² x xᵀ` only (the requant solver's objective).
    P2,
    /// `Σ x xᵀ` only.
    Unit,
    /// Both, as two files per layer (twice the device memory and disk).
    Both,
    /// Raw MoE input activations (`x` in F16 + `topk_ids` + `topk_weights`, `Q4AC` format)
    /// for block-wise GSQ refinement; allocates zero GPU accumulator VRAM so all layers
    /// can be captured in a single pass.
    Acts,
}

impl HessianWeights {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "p2" => Ok(Self::P2),
            "unit" => Ok(Self::Unit),
            "both" => Ok(Self::Both),
            "acts" => Ok(Self::Acts),
            other => Err(format!(
                "hessian weights `{other}`: expected p2, unit, both or acts"
            )),
        }
    }

    pub fn p2(self) -> bool {
        matches!(self, Self::P2 | Self::Both)
    }

    pub fn unit(self) -> bool {
        matches!(self, Self::Unit | Self::Both)
    }

    pub fn acts(self) -> bool {
        matches!(self, Self::Acts)
    }

    pub fn variants(self) -> usize {
        usize::from(self.p2()) + usize::from(self.unit())
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::P2 => "p2",
            Self::Unit => "unit",
            Self::Both => "both",
            Self::Acts => "acts",
        }
    }
}

/// Which windows (by index) are accumulated. Counts per parity are recorded for every
/// window either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSplit {
    All,
    Even,
    Odd,
}

impl WindowSplit {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "all" => Ok(Self::All),
            "even" => Ok(Self::Even),
            "odd" => Ok(Self::Odd),
            other => Err(format!(
                "hessian split `{other}`: expected all, even or odd"
            )),
        }
    }

    pub fn accumulates(self, window: usize) -> bool {
        match self {
            Self::All => true,
            Self::Even => window % 2 == 0,
            Self::Odd => window % 2 == 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Even => "even",
            Self::Odd => "odd",
        }
    }
}

/// Parse a layer list such as `4,24,40-44` (inclusive ranges), sorted and de-duplicated,
/// every layer below `num_layers`.
pub fn parse_layers(spec: &str, num_layers: usize) -> Result<Vec<usize>, String> {
    let mut layers = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let number = |text: &str| {
            text.trim()
                .parse::<usize>()
                .map_err(|e| format!("layer `{text}`: {e}"))
        };
        match part.split_once('-') {
            Some((lo, hi)) => {
                let (lo, hi) = (number(lo)?, number(hi)?);
                if lo > hi {
                    return Err(format!("layer range `{part}` is empty"));
                }
                layers.extend(lo..=hi);
            }
            None => layers.push(number(part)?),
        }
    }
    layers.sort_unstable();
    layers.dedup();
    if layers.is_empty() {
        return Err("no layers selected".into());
    }
    if let Some(&bad) = layers.iter().find(|&&l| l >= num_layers) {
        return Err(format!(
            "layer {bad} is outside the model's {num_layers} layers"
        ));
    }
    Ok(layers)
}

/// Split `layers` into consecutive passes of at most `per_pass` layers.
pub fn plan_passes(layers: &[usize], per_pass: usize) -> Vec<Vec<usize>> {
    layers
        .chunks(per_pass.max(1))
        .map(<[usize]>::to_vec)
        .collect()
}

/// The shapes the capture runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HessianGeometry {
    pub hidden: usize,
    pub moe_intermediate: usize,
    pub experts: usize,
    pub top_k: usize,
    pub num_layers: usize,
    /// Largest forward chunk (rows) the scratch holds.
    pub max_rows: usize,
}

impl HessianGeometry {
    pub fn new(config: &Qwen4Config, max_rows: usize) -> Self {
        Self {
            hidden: config.hidden_size,
            moe_intermediate: config.moe_intermediate_size,
            experts: config.num_experts,
            top_k: config.num_experts_per_tok,
            num_layers: config.num_hidden_layers,
            max_rows,
        }
    }

    /// F32 payload bytes of one variant of one layer: `experts * (hidden² + mi²) * 4`.
    pub fn layer_payload_bytes(&self) -> u64 {
        let (h, i, e) = (
            self.hidden as u64,
            self.moe_intermediate as u64,
            self.experts as u64,
        );
        e * (h * h + i * i) * 4
    }

    /// Exact bytes of one variant's HFHS file for `layer` (header, record headers, names, payload).
    pub fn layer_file_bytes(&self, layer: usize) -> u64 {
        let mut bytes = HFHS_HEADER as u64 + self.layer_payload_bytes();
        for kind in [Kind::GateUp, Kind::Down] {
            let name = tensor_name(layer, kind);
            bytes += self.experts as u64 * (4 + name.len() as u64 + 12);
        }
        bytes
    }

    /// Exact bytes of one layer's `L{LL}.acts` (`Q4AC`) file and host-RAM accumulation buffer
    /// for `tokens` captured tokens: 28-byte header + per-token F16 hidden (`hidden * 2`),
    /// `top_k` `u16` expert IDs (`top_k * 2`), and `top_k` `f32` router weights (`top_k * 4`).
    /// For Qwen4-35B-A3B (hidden=2048, top_k=8) over 131,072 tokens, this is ~0.506 GiB/layer
    /// (plus per-window staging; ~20-40 GiB host RAM for all 40 layers in a single pass depending
    /// on total captured tokens).
    pub fn layer_acts_bytes(&self, tokens: u64) -> u64 {
        let per_token =
            (self.hidden as u64) * 2 + (self.top_k as u64) * 2 + (self.top_k as u64) * 4;
        28u64.saturating_add(tokens.saturating_mul(per_token))
    }

    fn k(&self, kind: Kind) -> usize {
        match kind {
            Kind::GateUp => self.hidden,
            Kind::Down => self.moe_intermediate,
        }
    }
}

/// The two matrices of an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Gate/up input, `K = hidden`.
    GateUp,
    /// Down input (raw SwiGLU), `K = moe_intermediate`.
    Down,
}

/// HFHS record name of `kind` in `layer` (the safetensors tensor name of the fused expert tensor).
pub fn tensor_name(layer: usize, kind: Kind) -> String {
    let leaf = match kind {
        Kind::GateUp => "gate_up_proj",
        Kind::Down => "down_proj",
    };
    format!("model.language_model.layers.{layer}.mlp.experts.{leaf}")
}

// ---------------------------------------------------------------------------
// Routing: host counting sort and per-expert statistics.
// ---------------------------------------------------------------------------

/// One chunk's routed entries sorted by expert (stable in slot order).
#[derive(Clone, Debug, PartialEq)]
pub struct RouteBatch {
    /// `experts + 1` offsets into the entry arrays.
    pub offsets: Vec<i32>,
    /// Source token row of each entry (the gate/up input row).
    pub token_rows: Vec<i32>,
    /// Slot (`row * top_k + rank`) of each entry (the down input row).
    pub slot_rows: Vec<i32>,
    /// `p²` of each entry.
    pub p2: Vec<f32>,
}

/// Counting-sort the `rows * top_k` routed slots by expert.
pub fn sort_route(
    ids: &[i32],
    weights: &[f32],
    rows: usize,
    top_k: usize,
    experts: usize,
) -> Result<RouteBatch, String> {
    let slots = rows * top_k;
    if ids.len() != slots || weights.len() != slots {
        return Err(format!(
            "route holds {} ids / {} weights, {rows} rows x top-{top_k} need {slots}",
            ids.len(),
            weights.len()
        ));
    }
    let mut offsets = vec![0i32; experts + 1];
    for (slot, &id) in ids.iter().enumerate() {
        if id < 0 || id as usize >= experts {
            return Err(format!(
                "slot {slot} routes to expert {id}, outside 0..{experts}"
            ));
        }
        if !weights[slot].is_finite() {
            return Err(format!("slot {slot} has a non-finite routing weight"));
        }
        offsets[id as usize + 1] += 1;
    }
    for e in 0..experts {
        offsets[e + 1] += offsets[e];
    }
    let mut cursor: Vec<i32> = offsets[..experts].to_vec();
    let mut token_rows = vec![0i32; slots];
    let mut slot_rows = vec![0i32; slots];
    let mut p2 = vec![0f32; slots];
    for (slot, &id) in ids.iter().enumerate() {
        let at = cursor[id as usize] as usize;
        cursor[id as usize] += 1;
        token_rows[at] = (slot / top_k) as i32;
        slot_rows[at] = slot as i32;
        p2[at] = weights[slot] * weights[slot];
    }
    Ok(RouteBatch {
        offsets,
        token_rows,
        slot_rows,
        p2,
    })
}

/// Per-expert routing statistics of a layer.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteStats {
    /// Routed tokens of the accumulated windows (the normalizer of the matrices).
    pub count: Vec<u64>,
    /// Routed tokens of even-index windows, accumulated or not.
    pub count_even: Vec<u64>,
    /// Routed tokens of odd-index windows, accumulated or not.
    pub count_odd: Vec<u64>,
    /// `Σ p` over the accumulated entries.
    pub sum_p: Vec<f64>,
    /// `Σ p²` over the accumulated entries.
    pub sum_p2: Vec<f64>,
}

impl RouteStats {
    pub fn new(experts: usize) -> Self {
        Self {
            count: vec![0; experts],
            count_even: vec![0; experts],
            count_odd: vec![0; experts],
            sum_p: vec![0.0; experts],
            sum_p2: vec![0.0; experts],
        }
    }

    /// Record one chunk of `window`; `accumulated` says whether the matrices take it.
    pub fn observe(&mut self, ids: &[i32], weights: &[f32], window: usize, accumulated: bool) {
        for (&id, &p) in ids.iter().zip(weights) {
            let e = id as usize;
            if window % 2 == 0 {
                self.count_even[e] += 1;
            } else {
                self.count_odd[e] += 1;
            }
            if accumulated {
                self.count[e] += 1;
                self.sum_p[e] += f64::from(p);
                self.sum_p2[e] += f64::from(p) * f64::from(p);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host mirror of the kernel arithmetic (and the unit-test oracle).
// ---------------------------------------------------------------------------

/// Host twin of `calib_hessian_routed_f32`: for every expert `e` (range
/// `offsets[e]..offsets[e+1]`) adds, for each `(i, j)` whose tile column is not below
/// its tile row (`j / TILE >= i / TILE`),
/// `unit[e,i,j] += Σ x[sel[s],i] x[sel[s],j]` and
/// `weighted[e,i,j] += Σ w[s] x[sel[s],i] x[sel[s],j]`, accumulated in F32 in entry order
/// per output (as one kernel thread does) and then added to the destination. The lower
/// tiles stay untouched; [`mirror_upper_tiles`] completes a matrix.
#[allow(clippy::too_many_arguments)]
pub fn cpu_routed_gram(
    x: &[f32],
    k: usize,
    sel: &[i32],
    w: Option<&[f32]>,
    offsets: &[i32],
    mut unit: Option<&mut [f32]>,
    mut weighted: Option<&mut [f32]>,
) {
    let experts = offsets.len() - 1;
    for e in 0..experts {
        let (s0, s1) = (offsets[e] as usize, offsets[e + 1] as usize);
        if s1 <= s0 {
            continue;
        }
        for i in 0..k {
            for j in (i / TILE * TILE)..k {
                let (mut acc_a, mut acc_b) = (0f32, 0f32);
                for s in s0..s1 {
                    let row = sel[s] as usize * k;
                    let prod = x[row + i] * x[row + j];
                    acc_a += prod;
                    if let Some(w) = w {
                        acc_b += w[s] * prod;
                    }
                }
                let at = e * k * k + i * k + j;
                if let Some(unit) = unit.as_deref_mut() {
                    unit[at] += acc_a;
                }
                if let Some(weighted) = weighted.as_deref_mut() {
                    weighted[at] += acc_b;
                }
            }
        }
    }
}

/// Complete a `k × k` matrix accumulated by the routed kernel: every entry in a tile
/// strictly below the tile diagonal takes its transpose.
pub fn mirror_upper_tiles(h: &mut [f32], k: usize) {
    assert_eq!(h.len(), k * k, "mirror_upper_tiles: not a k x k matrix");
    for i in 0..k {
        for j in 0..k.min(i / TILE * TILE) {
            h[i * k + j] = h[j * k + i];
        }
    }
}

// ---------------------------------------------------------------------------
// HFHS v1 writer.
// ---------------------------------------------------------------------------

const HFHS_MAGIC: &[u8; 4] = b"HFHS";
const HFHS_VERSION: u32 = 1;
const HFHS_HEADER: usize = 24;
const HFHS_DTYPE_F32: u32 = 1;

/// Streaming HFHS v1 writer (`hipfire-quantize::hessian_io` reads it): header
/// `"HFHS", u32 version = 1, u64 n_records, u64 reserved`, then per record
/// `u32 name_len, name, u32 expert_idx, u32 k, u32 dtype (1 = F32)` and `k * k`
/// little-endian F32, row-major.
pub struct HfhsWriter<W: Write> {
    out: W,
    sha: Sha256,
    remaining: u64,
    bytes: u64,
}

impl<W: Write> HfhsWriter<W> {
    pub fn new(out: W, records: u64) -> Result<Self, String> {
        let mut writer = Self {
            out,
            sha: Sha256::new(),
            remaining: records,
            bytes: 0,
        };
        writer.put(HFHS_MAGIC)?;
        writer.put(&HFHS_VERSION.to_le_bytes())?;
        writer.put(&records.to_le_bytes())?;
        writer.put(&0u64.to_le_bytes())?;
        Ok(writer)
    }

    fn put(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.sha.update(bytes);
        self.bytes += bytes.len() as u64;
        self.out.write_all(bytes).map_err(|e| e.to_string())
    }

    pub fn record(
        &mut self,
        name: &str,
        expert_idx: u32,
        k: usize,
        h: &[f32],
    ) -> Result<(), String> {
        if self.remaining == 0 {
            return Err("HFHS writer: more records than declared".into());
        }
        if h.len() != k * k {
            return Err(format!("{name}: {} values for K={k}", h.len()));
        }
        self.remaining -= 1;
        self.put(&(name.len() as u32).to_le_bytes())?;
        self.put(name.as_bytes())?;
        self.put(&expert_idx.to_le_bytes())?;
        self.put(&(k as u32).to_le_bytes())?;
        self.put(&HFHS_DTYPE_F32.to_le_bytes())?;
        // Chunked so the payload need not be duplicated whole.
        let mut buf = Vec::with_capacity(1 << 20);
        for chunk in h.chunks(1 << 18) {
            buf.clear();
            for v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            self.put(&buf)?;
        }
        Ok(())
    }

    /// Flush; `(bytes written, sha256 hex)`. Errors when fewer records than declared arrived.
    pub fn finish(mut self) -> Result<(u64, String), String> {
        if self.remaining != 0 {
            return Err(format!(
                "HFHS writer: {} declared records were never written",
                self.remaining
            ));
        }
        self.out.flush().map_err(|e| e.to_string())?;
        Ok((self.bytes, format!("{:x}", self.sha.finalize())))
    }
}

/// Where a layer's matrices come from when it is written: fill `buf` (`k * k` F32,
/// the routed kernel's upper-tile accumulation) for `(kind, expert)`.
pub type FetchBlock<'a> = dyn FnMut(Kind, usize, &mut Vec<f32>) -> Result<(), String> + 'a;

/// Write one variant of one layer to `path` (through `path.partial`): `2 * experts`
/// records, gate/up then down per expert, each completed with [`mirror_upper_tiles`] and
/// checked finite with a non-negative diagonal. Returns `(bytes, sha256)`.
pub fn write_layer_hfhs(
    path: &Path,
    layer: usize,
    geo: &HessianGeometry,
    fetch: &mut FetchBlock<'_>,
) -> Result<(u64, String), String> {
    let partial = PathBuf::from(format!("{}.partial", path.display()));
    let file = std::fs::File::create(&partial)
        .map_err(|e| format!("create {}: {e}", partial.display()))?;
    let out = std::io::BufWriter::with_capacity(8 << 20, file);
    let mut writer = HfhsWriter::new(out, 2 * geo.experts as u64)?;
    let mut buf: Vec<f32> = Vec::new();
    for e in 0..geo.experts {
        for kind in [Kind::GateUp, Kind::Down] {
            let k = geo.k(kind);
            fetch(kind, e, &mut buf)?;
            if buf.len() != k * k {
                return Err(format!(
                    "layer {layer} expert {e} {kind:?}: fetched {} values for K={k}",
                    buf.len()
                ));
            }
            mirror_upper_tiles(&mut buf, k);
            let name = tensor_name(layer, kind);
            if let Some(at) = buf.iter().position(|v| !v.is_finite()) {
                return Err(format!("{name} expert {e}: non-finite entry at {at}"));
            }
            if let Some(i) = (0..k).find(|&i| buf[i * k + i] < 0.0) {
                return Err(format!("{name} expert {e}: negative diagonal at {i}"));
            }
            writer.record(&name, e as u32, k, &buf)?;
        }
    }
    let (bytes, sha) = writer.finish()?;
    std::fs::rename(&partial, path)
        .map_err(|e| format!("rename {} -> {}: {e}", partial.display(), path.display()))?;
    Ok((bytes, sha))
}

/// File name of one variant of `layer`.
pub fn layer_file_name(layer: usize, variant: &str) -> String {
    format!("L{layer:02}.{variant}.hfhs")
}

/// File name of the layer's sidecar JSON.
pub fn layer_json_name(layer: usize) -> String {
    format!("L{layer:02}.json")
}

// ---------------------------------------------------------------------------
// GPU capture.
// ---------------------------------------------------------------------------

/// Capture settings.
#[derive(Clone, Copy, Debug)]
pub struct HessianCaptureConfig {
    pub weights: HessianWeights,
    pub split: WindowSplit,
    /// Tokens per window (recorded in the sidecar; the parity counts are per window).
    pub window_tokens: usize,
}

struct LayerAcc {
    gate_unit: Option<GpuTensor>,
    gate_p2: Option<GpuTensor>,
    down_unit: Option<GpuTensor>,
    down_p2: Option<GpuTensor>,
    acts_x_f16: Vec<u16>,
    acts_ids: Vec<u16>,
    acts_weights: Vec<f32>,
    stats: RouteStats,
    rows_this_window: usize,
    windows_accumulated: usize,
    tokens_accumulated: u64,
}

struct Scratch {
    sel_gate: GpuTensor,
    sel_down: GpuTensor,
    weights: GpuTensor,
    offsets: GpuTensor,
    swiglu: GpuTensor,
    swiglu_elements: usize,
}

struct Inner {
    cfg: HessianCaptureConfig,
    geo: HessianGeometry,
    pass: BTreeMap<usize, LayerAcc>,
    scratch: Option<Scratch>,
    window: usize,
    windows_seen: usize,
    windows_skipped: usize,
    /// Layer of the MoE call in flight that wants its rows.
    armed: Option<usize>,
    swiglu_ready: Option<(usize, usize)>,
    swiglu_route: Option<&'static str>,
}

/// Shared handle on a capture: the forward's hooks and the driver hold clones.
#[derive(Clone)]
pub struct HessianCapture {
    inner: Arc<Mutex<Inner>>,
}

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn hip<T>(result: Result<T, impl std::fmt::Display>) -> Result<T, String> {
    result.map_err(|e| e.to_string())
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_i32(gpu: &Gpu, tensor: &GpuTensor, count: usize) -> Result<Vec<i32>, String> {
    let mut bytes = vec![0u8; count * 4];
    if tensor.buf.size() < bytes.len() {
        return Err(format!(
            "route tensor holds {} bytes, {} needed",
            tensor.buf.size(),
            bytes.len()
        ));
    }
    hip(gpu.hip.memcpy_dtoh(&mut bytes, &tensor.buf))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn read_f32(gpu: &Gpu, tensor: &GpuTensor, count: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; count * 4];
    if tensor.buf.size() < bytes.len() {
        return Err(format!(
            "route tensor holds {} bytes, {} needed",
            tensor.buf.size(),
            bytes.len()
        ));
    }
    hip(gpu.hip.memcpy_dtoh(&mut bytes, &tensor.buf))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

impl HessianCapture {
    pub fn new(cfg: HessianCaptureConfig, geo: HessianGeometry) -> Result<Self, String> {
        if geo.experts == 0 || geo.top_k == 0 || geo.hidden == 0 || geo.moe_intermediate == 0 {
            return Err("hessian capture: empty MoE geometry".into());
        }
        if geo.experts > 65535 {
            return Err("hessian capture: more than 65535 experts".into());
        }
        if cfg.window_tokens == 0 {
            return Err("hessian capture: window_tokens must be positive".into());
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(Inner {
                cfg,
                geo,
                pass: BTreeMap::new(),
                scratch: None,
                window: 0,
                windows_seen: 0,
                windows_skipped: 0,
                armed: None,
                swiglu_ready: None,
                swiglu_route: None,
            })),
        })
    }

    pub fn geometry(&self) -> HessianGeometry {
        lock(&self.inner).geo
    }

    /// Device bytes a pass over `layers` needs for its accumulators.
    pub fn pass_device_bytes(&self, layers: usize) -> u64 {
        let inner = lock(&self.inner);
        inner.geo.layer_payload_bytes() * inner.cfg.weights.variants() as u64 * layers as u64
    }

    /// Allocate the accumulators of `layers` (zeroed) and the shared scratch. Refuses
    /// when the accumulators do not fit the card's free memory.
    pub fn begin_pass(&self, gpu: &mut Gpu, layers: &[usize]) -> Result<(), String> {
        let mut inner = lock(&self.inner);
        if !inner.pass.is_empty() {
            return Err("hessian capture: a pass is already open".into());
        }
        let geo = inner.geo;
        let weights = inner.cfg.weights;
        let need = geo.layer_payload_bytes() * weights.variants() as u64 * layers.len() as u64;
        let (free, _total) = hip(gpu.hip.get_vram_info())?;
        const HEADROOM: u64 = 512 << 20;
        if need + HEADROOM > free as u64 {
            return Err(format!(
                "hessian capture: {} layer(s) x {} variant(s) need {:.2} GiB of accumulators, \
                 the card has {:.2} GiB free (use fewer layers per pass or --hess-weights p2)",
                layers.len(),
                weights.variants(),
                need as f64 / (1u64 << 30) as f64,
                free as f64 / (1u64 << 30) as f64
            ));
        }
        let mut acc_layers = BTreeMap::new();
        let alloc = |gpu: &mut Gpu, enabled: bool, k: usize| -> Result<Option<GpuTensor>, String> {
            if !enabled {
                return Ok(None);
            }
            let elements = geo
                .experts
                .checked_mul(k)
                .and_then(|n| n.checked_mul(k))
                .ok_or("hessian accumulator extent overflows")?;
            Ok(Some(hip(gpu.zeros(&[elements], DType::F32))?))
        };
        for &layer in layers {
            if layer >= geo.num_layers {
                return Err(format!("layer {layer} is outside the model"));
            }
            acc_layers.insert(
                layer,
                LayerAcc {
                    gate_unit: alloc(gpu, weights.unit(), geo.hidden)?,
                    gate_p2: alloc(gpu, weights.p2(), geo.hidden)?,
                    down_unit: alloc(gpu, weights.unit(), geo.moe_intermediate)?,
                    down_p2: alloc(gpu, weights.p2(), geo.moe_intermediate)?,
                    acts_x_f16: Vec::new(),
                    acts_ids: Vec::new(),
                    acts_weights: Vec::new(),
                    stats: RouteStats::new(geo.experts),
                    rows_this_window: 0,
                    windows_accumulated: 0,
                    tokens_accumulated: 0,
                },
            );
        }
        if !weights.acts() && inner.scratch.is_none() {
            let slots = geo.max_rows.max(1) * geo.top_k;
            let swiglu_elements = slots * geo.moe_intermediate;
            inner.scratch = Some(Scratch {
                sel_gate: hip(gpu.zeros(&[slots], DType::F32))?,
                sel_down: hip(gpu.zeros(&[slots], DType::F32))?,
                weights: hip(gpu.zeros(&[slots], DType::F32))?,
                offsets: hip(gpu.zeros(&[geo.experts + 1], DType::F32))?,
                swiglu: hip(gpu.zeros(&[swiglu_elements], DType::F32))?,
                swiglu_elements,
            });
        }
        inner.pass = acc_layers;
        inner.windows_seen = 0;
        inner.windows_skipped = 0;
        inner.window = 0;
        Ok(())
    }

    /// The window `index` is not run: under `--hess-split even|odd` a window of the other
    /// parity contributes nothing, so the driver skips its forward entirely (the receipt
    /// then reports `windows_skipped` and incomplete parity counts).
    pub fn skip_window(&self, index: usize) {
        let mut inner = lock(&self.inner);
        debug_assert!(!inner.cfg.split.accumulates(index));
        inner.windows_skipped += 1;
    }

    /// The last layer of the open pass: a forward may stop after it (`None` without a pass).
    pub fn last_layer(&self) -> Option<usize> {
        lock(&self.inner).pass.keys().next_back().copied()
    }

    /// Start window `index` (its parity decides whether it is accumulated).
    pub fn begin_window(&self, index: usize) {
        let mut inner = lock(&self.inner);
        inner.window = index;
        inner.windows_seen += 1;
        for layer in inner.pass.values_mut() {
            layer.rows_this_window = 0;
        }
    }

    /// After a window's forward: every pass layer saw exactly `tokens` routed rows. A
    /// layer that saw none means the forward did not run through the capture hook (an
    /// S1 layer-major prefill, a non-MoE layer index, ...).
    pub fn end_window(&self, tokens: usize) -> Result<(), String> {
        let mut inner = lock(&self.inner);
        let accumulates = inner.cfg.split.accumulates(inner.window);
        for (&layer, acc) in inner.pass.iter_mut() {
            if acc.rows_this_window != tokens {
                return Err(format!(
                    "layer {layer}: the capture hook saw {} rows in a {tokens}-token window \
                     (the forward must run chunk-major with every MoE step observed; \
                     disable the S1 layer-major prefill and name only MoE layers)",
                    acc.rows_this_window
                ));
            }
            if accumulates {
                acc.windows_accumulated += 1;
            }
        }
        Ok(())
    }

    /// Whether this capture needs the SwiGLU tap (false for raw `acts` capture, which only
    /// reads `hc_mixed`, `topk_indices`, and `topk_weights` and can run on the native A8 route).
    pub fn needs_swiglu_tap(&self) -> bool {
        !lock(&self.inner).cfg.weights.acts()
    }

    /// Install the SwiGLU tap on this thread until the guard drops.
    pub fn install_tap(&self) -> Result<SwigluTapGuard, String> {
        install_swiglu_tap(Box::new(CaptureTap {
            inner: self.inner.clone(),
        }))
        .map_err(|e| format!("{e:?}"))
    }

    /// Whether the open pass observes MoE `layer`.
    pub fn wants(&self, layer: usize) -> bool {
        lock(&self.inner).pass.contains_key(&layer)
    }

    fn before_moe(&self, layer: Option<usize>) {
        let mut inner = lock(&self.inner);
        let armed = layer
            .filter(|l| inner.pass.contains_key(l) && inner.cfg.split.accumulates(inner.window));
        inner.armed = armed;
        inner.swiglu_ready = None;
        inner.swiglu_route = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn after_moe(
        &self,
        gpu: &mut Gpu,
        layer: usize,
        rows: usize,
        hc_mixed: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
    ) -> Result<(), String> {
        let mut guard = lock(&self.inner);
        let inner = &mut *guard;
        let armed = inner.armed.take() == Some(layer);
        let ready = inner.swiglu_ready.take();
        let route = inner.swiglu_route.take();
        if !inner.pass.contains_key(&layer) {
            return Ok(());
        }
        let geo = inner.geo;
        let (top_k, experts, hidden, mi) =
            (geo.top_k, geo.experts, geo.hidden, geo.moe_intermediate);
        let slots = rows * top_k;
        hip(gpu.hip.device_synchronize())?;
        let ids = read_i32(gpu, topk_indices, slots)?;
        let weights = read_f32(gpu, topk_weights, slots)?;
        if let Some(bad) = ids.iter().find(|&&id| id < 0 || id as usize >= experts) {
            return Err(format!(
                "layer {layer}: routed expert id {bad} outside 0..{experts}"
            ));
        }
        let window = inner.window;
        let weights_cfg = inner.cfg.weights;
        let acc = inner.pass.get_mut(&layer).expect("checked above");
        acc.rows_this_window += rows;
        acc.stats.observe(&ids, &weights, window, armed);
        if !armed {
            return Ok(());
        }
        if hc_mixed.dtype != DType::F32 {
            return Err(format!(
                "layer {layer}: hc_mixed is {:?}, the capture reads F32 rows",
                hc_mixed.dtype
            ));
        }
        if hc_mixed.buf.size() < rows * hidden * 4 {
            return Err(format!(
                "layer {layer}: hc_mixed holds {} bytes, {rows} x {hidden} F32 needed",
                hc_mixed.buf.size()
            ));
        }
        if weights_cfg.acts() {
            // Run the same route validation (finite weights, bounds) as the Hessian path.
            let _ = sort_route(&ids, &weights, rows, top_k, experts)?;
            let x_f32 = read_f32(gpu, hc_mixed, rows * hidden)?;
            let mut f16_buf = Vec::with_capacity(x_f32.len());
            for (idx, v) in x_f32.into_iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "layer {layer}: non-finite activation {v} at flat index {idx} in acts capture"
                    ));
                }
                let f16_val = half::f16::from_f32(v);
                if !f16_val.is_finite() {
                    return Err(format!(
                        "layer {layer}: activation {v} overflows F16 at flat index {idx} in acts capture"
                    ));
                }
                f16_buf.push(f16_val.to_bits());
            }
            acc.acts_x_f16.extend(f16_buf);
            acc.acts_ids.extend(ids.iter().map(|&id| id as u16));
            acc.acts_weights.extend_from_slice(&weights);
            acc.tokens_accumulated += rows as u64;
            return Ok(());
        }
        // The down input must have been exposed by this very call.
        match ready {
            Some((exposed_slots, exposed_mi)) if exposed_mi == mi && exposed_slots >= slots => {}
            Some((exposed_slots, exposed_mi)) => {
                return Err(format!(
                    "layer {layer}: the SwiGLU tap exposed {exposed_slots} x {exposed_mi}, \
                     {slots} x {mi} were needed"
                ));
            }
            None => {
                return Err(format!(
                    "layer {layer}: the MoE call did not expose its raw SwiGLU rows{}: \
                     capture needs the F32 grouped chain (symmetric IU4, slab, SiLU-epilogue, \
                     BF16 and exact few-row routes are refused)",
                    route.map_or(String::new(), |r| format!(" (route `{r}`)"))
                ));
            }
        }
        let batch = sort_route(&ids, &weights, rows, top_k, experts)?;
        acc.tokens_accumulated += rows as u64;
        let scratch = inner
            .scratch
            .as_ref()
            .ok_or("hessian capture: no open pass")?;
        if slots > scratch.sel_gate.numel() {
            return Err(format!(
                "layer {layer}: {slots} routed slots exceed the capture scratch ({})",
                scratch.sel_gate.numel()
            ));
        }
        hip(gpu
            .hip
            .memcpy_htod(&scratch.sel_gate.buf, &i32_bytes(&batch.token_rows)))?;
        hip(gpu
            .hip
            .memcpy_htod(&scratch.sel_down.buf, &i32_bytes(&batch.slot_rows)))?;
        hip(gpu
            .hip
            .memcpy_htod(&scratch.weights.buf, &f32_bytes(&batch.p2)))?;
        hip(gpu
            .hip
            .memcpy_htod(&scratch.offsets.buf, &i32_bytes(&batch.offsets)))?;
        let w = weights_cfg.p2().then_some(&scratch.weights);
        let swiglu = scratch.swiglu.sub_offset(0, slots * mi);
        hip(gpu.calib_hessian_routed_f32(
            hc_mixed,
            &scratch.sel_gate,
            w,
            &scratch.offsets,
            acc.gate_unit.as_ref(),
            acc.gate_p2.as_ref(),
            experts,
            hidden,
        ))?;
        hip(gpu.calib_hessian_routed_f32(
            &swiglu,
            &scratch.sel_down,
            w,
            &scratch.offsets,
            acc.down_unit.as_ref(),
            acc.down_p2.as_ref(),
            experts,
            mi,
        ))?;
        Ok(())
    }

    /// Write every pass layer (one at a time) into `out_dir`, free the accumulators and
    /// close the pass. Returns each layer's sidecar JSON, written last.
    pub fn finish_pass(
        &self,
        gpu: &mut Gpu,
        out_dir: &Path,
        run: &serde_json::Value,
    ) -> Result<Vec<serde_json::Value>, String> {
        let mut inner = lock(&self.inner);
        hip(gpu.hip.device_synchronize())?;
        std::fs::create_dir_all(out_dir)
            .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
        let geo = inner.geo;
        let cfg = inner.cfg;
        let windows_seen = inner.windows_seen;
        let windows_skipped = inner.windows_skipped;
        let pass = std::mem::take(&mut inner.pass);
        let mut receipts = Vec::new();
        let mut failure: Option<String> = None;
        for (layer, acc) in pass {
            let result = if failure.is_none() {
                if cfg.weights.acts() {
                    write_layer_acts(
                        out_dir,
                        layer,
                        &acc,
                        &geo,
                        &cfg,
                        windows_seen,
                        windows_skipped,
                        run,
                    )
                } else {
                    write_layer(
                        gpu,
                        out_dir,
                        layer,
                        &acc,
                        &geo,
                        &cfg,
                        windows_seen,
                        windows_skipped,
                        run,
                    )
                }
            } else {
                Err("skipped after an earlier layer failed".into())
            };
            for tensor in [acc.gate_unit, acc.gate_p2, acc.down_unit, acc.down_p2]
                .into_iter()
                .flatten()
            {
                let _ = gpu.free_tensor(tensor);
            }
            match result {
                Ok(receipt) => receipts.push(receipt),
                Err(error) if failure.is_none() => {
                    failure = Some(format!("layer {layer}: {error}"))
                }
                Err(_) => {}
            }
        }
        if let Some(scratch) = inner.scratch.take() {
            for tensor in [
                scratch.sel_gate,
                scratch.sel_down,
                scratch.weights,
                scratch.offsets,
                scratch.swiglu,
            ] {
                let _ = gpu.free_tensor(tensor);
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(receipts),
        }
    }
}

/// Filename of the `Q4AC` activation capture for `layer`.
pub fn layer_acts_name(layer: usize) -> String {
    format!("L{layer:02}.acts")
}

/// Filename of the per-layer capture lock file.
pub fn layer_lock_name(layer: usize) -> String {
    format!("L{layer:02}.lock")
}

/// Verify that `out_dir` has no published capture, active `.lock`, or leftover `.partial` files
/// for `layer` before starting a capture pass.
pub fn check_layer_capture_clean(out_dir: &Path, layer: usize, acts: bool) -> Result<(), String> {
    let json_name = layer_json_name(layer);
    let mut candidates = vec![
        json_name.clone(),
        format!("{json_name}.partial"),
        layer_lock_name(layer),
    ];
    if acts {
        let acts_name = layer_acts_name(layer);
        candidates.push(acts_name.clone());
        candidates.push(format!("{acts_name}.partial"));
    } else {
        for variant in ["p2", "unit"] {
            let hfhs = layer_file_name(layer, variant);
            candidates.push(hfhs.clone());
            candidates.push(format!("{hfhs}.partial"));
        }
    }
    for name in candidates {
        let path = out_dir.join(&name);
        if path.exists() {
            return Err(format!(
                "{} already exists: a layer capture is never overwritten and leftover .lock/.partial \
                 files must be cleared before starting (use a fresh --output)",
                path.display()
            ));
        }
    }
    Ok(())
}

struct LayerLockGuard(PathBuf);

impl Drop for LayerLockGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn acquire_layer_lock(out_dir: &Path, layer: usize) -> Result<LayerLockGuard, String> {
    let lock_path = out_dir.join(layer_lock_name(layer));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
        .map_err(|e| {
            format!(
                "layer {layer} capture lock {} busy or unwritable (concurrent writer?): {e}",
                lock_path.display()
            )
        })?;
    Ok(LayerLockGuard(lock_path))
}

#[allow(clippy::too_many_arguments)]
fn write_layer_acts(
    out_dir: &Path,
    layer: usize,
    acc: &LayerAcc,
    geo: &HessianGeometry,
    cfg: &HessianCaptureConfig,
    windows_seen: usize,
    windows_skipped: usize,
    run: &serde_json::Value,
) -> Result<serde_json::Value, String> {
    use std::io::Write;
    if acc.tokens_accumulated == 0 {
        return Err(format!(
            "layer {layer}: refusing to publish empty acts capture (0 tokens accumulated; check --hess-split and --max-chunks)"
        ));
    }
    let _lock = acquire_layer_lock(out_dir, layer)?;
    let file_name = layer_acts_name(layer);
    let path = out_dir.join(&file_name);
    let json_name = layer_json_name(layer);
    let json_path = out_dir.join(&json_name);
    let tmp_path = out_dir.join(format!("{file_name}.partial"));
    let json_tmp = out_dir.join(format!("{json_name}.partial"));
    if path.exists() || json_path.exists() || tmp_path.exists() || json_tmp.exists() {
        return Err(format!(
            "{} / {} (or a leftover .partial) already exists: an acts capture is never overwritten \
             (use a fresh --output)",
            path.display(),
            json_path.display()
        ));
    }
    let mut total_bytes: u64 = 0;
    let mut hasher = Sha256::new();
    let write_res = (|| -> Result<(), String> {
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(&tmp_path)
                .map_err(|e| format!("create {}: {e}", tmp_path.display()))?,
        );
        let mut emit = |bytes: &[u8]| -> Result<(), String> {
            f.write_all(bytes).map_err(|e| e.to_string())?;
            hasher.update(bytes);
            total_bytes += bytes.len() as u64;
            Ok(())
        };
        let n_tokens = acc.tokens_accumulated as u32;
        emit(b"Q4AC")?;
        for v in [
            1u32,
            layer as u32,
            n_tokens,
            geo.hidden as u32,
            geo.top_k as u32,
            geo.experts as u32,
        ] {
            emit(&v.to_le_bytes())?;
        }
        for &h in &acc.acts_x_f16 {
            emit(&h.to_le_bytes())?;
        }
        for &id in &acc.acts_ids {
            emit(&id.to_le_bytes())?;
        }
        for &w in &acc.acts_weights {
            emit(&w.to_le_bytes())?;
        }
        f.flush().map_err(|e| e.to_string())?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    let sha = format!("{:x}", hasher.finalize());
    std::fs::rename(&tmp_path, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("rename {} to {}: {e}", tmp_path.display(), path.display())
    })?;
    let receipt = serde_json::json!({
        "layer": layer,
        "weights": cfg.weights.name(),
        "split": cfg.split.name(),
        "window_tokens": cfg.window_tokens,
        "windows_seen": windows_seen,
        "windows_skipped": windows_skipped,
        "tokens": acc.tokens_accumulated,
        "geometry": {
            "hidden": geo.hidden,
            "moe_intermediate": geo.moe_intermediate,
            "experts": geo.experts,
            "top_k": geo.top_k,
        },
        "files": {
            "acts": {
                "file": file_name,
                "bytes": total_bytes,
                "sha256": sha,
            }
        },
        "run": run,
    });
    let json_bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    std::fs::write(&json_tmp, json_bytes)
        .map_err(|e| format!("write {}: {e}", json_tmp.display()))?;
    std::fs::rename(&json_tmp, &json_path).map_err(|e| {
        let _ = std::fs::remove_file(&json_tmp);
        format!(
            "rename {} to {}: {e}",
            json_tmp.display(),
            json_path.display()
        )
    })?;
    Ok(receipt)
}

#[allow(clippy::too_many_arguments)]
fn write_layer(
    gpu: &mut Gpu,
    out_dir: &Path,
    layer: usize,
    acc: &LayerAcc,
    geo: &HessianGeometry,
    cfg: &HessianCaptureConfig,
    windows_seen: usize,
    windows_skipped: usize,
    run: &serde_json::Value,
) -> Result<serde_json::Value, String> {
    let mut files = serde_json::Map::new();
    for (variant, gate, down) in [
        ("p2", acc.gate_p2.as_ref(), acc.down_p2.as_ref()),
        ("unit", acc.gate_unit.as_ref(), acc.down_unit.as_ref()),
    ] {
        let (Some(gate), Some(down)) = (gate, down) else {
            continue;
        };
        let name = layer_file_name(layer, variant);
        let path = out_dir.join(&name);
        let mut bytes = Vec::<u8>::new();
        let mut fetch = |kind: Kind, expert: usize, buf: &mut Vec<f32>| -> Result<(), String> {
            let k = geo.k(kind);
            let tensor = match kind {
                Kind::GateUp => gate,
                Kind::Down => down,
            };
            bytes.resize(k * k * 4, 0);
            hip(gpu
                .hip
                .memcpy_dtoh_at(&mut bytes, &tensor.buf, expert * k * k * 4))?;
            buf.clear();
            buf.extend(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
            );
            Ok(())
        };
        let (size, sha) = write_layer_hfhs(&path, layer, geo, &mut fetch)?;
        files.insert(
            variant.to_string(),
            json!({"file": name, "bytes": size, "sha256": sha}),
        );
    }
    let receipt = layer_receipt(
        layer,
        geo,
        cfg,
        windows_seen,
        windows_skipped,
        acc,
        files,
        run,
    );
    let json_path = out_dir.join(layer_json_name(layer));
    let partial = PathBuf::from(format!("{}.partial", json_path.display()));
    std::fs::write(
        &partial,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {}: {e}", partial.display()))?;
    std::fs::rename(&partial, &json_path)
        .map_err(|e| format!("rename {}: {e}", json_path.display()))?;
    Ok(receipt)
}

/// The sidecar JSON of one layer.
#[allow(clippy::too_many_arguments)]
pub fn layer_receipt(
    layer: usize,
    geo: &HessianGeometry,
    cfg: &HessianCaptureConfig,
    windows_seen: usize,
    windows_skipped: usize,
    acc_view: &impl AccView,
    files: serde_json::Map<String, serde_json::Value>,
    run: &serde_json::Value,
) -> serde_json::Value {
    let stats = acc_view.stats();
    json!({
        "schema": SIDECAR_SCHEMA,
        "layer": layer,
        "files": files,
        "format": "HFHS v1: per expert one gate_up record (K = hidden) and one down record \
                   (K = moe_intermediate), dense row-major F32, UNNORMALIZED sums; mean = value / count; \
                   p2 files weight each routed entry by its routing probability squared (the \
                   requant solver's objective), unit files by 1; tensor names are the safetensors \
                   names; expert_idx = expert",
        "geometry": {
            "hidden": geo.hidden,
            "moe_intermediate": geo.moe_intermediate,
            "experts": geo.experts,
            "top_k": geo.top_k,
        },
        "weights": cfg.weights.name(),
        "split": cfg.split.name(),
        "window_tokens": cfg.window_tokens,
        "windows_seen": windows_seen,
        "windows_skipped": windows_skipped,
        "parity_counts_complete": windows_skipped == 0,
        "windows_accumulated": acc_view.windows_accumulated(),
        "tokens_accumulated": acc_view.tokens_accumulated(),
        "gate_up_input": "scratch.hc_mixed rows (normalized MoE input, pre-FWHT)",
        "down_input": "raw silu(gate)*up of the routed slots (pre-FWHT), F32 with the recipe's BF16 round trips",
        "count": stats.count,
        "count_even": stats.count_even,
        "count_odd": stats.count_odd,
        "sum_p": stats.sum_p,
        "sum_p2": stats.sum_p2,
        "run": run,
    })
}

/// The read-only view of a layer's host statistics [`layer_receipt`] needs (so tests
/// can supply them without a device).
pub trait AccView {
    fn stats(&self) -> &RouteStats;
    fn windows_accumulated(&self) -> usize;
    fn tokens_accumulated(&self) -> u64;
}

impl AccView for LayerAcc {
    fn stats(&self) -> &RouteStats {
        &self.stats
    }
    fn windows_accumulated(&self) -> usize {
        self.windows_accumulated
    }
    fn tokens_accumulated(&self) -> u64 {
        self.tokens_accumulated
    }
}

struct CaptureTap {
    inner: Arc<Mutex<Inner>>,
}

impl SwigluTap for CaptureTap {
    fn armed(&self) -> bool {
        let inner = lock(&self.inner);
        inner.armed.is_some() && !inner.cfg.weights.acts()
    }

    fn destination(&mut self, _gpu: &mut Gpu, elements: usize) -> Result<GpuTensor, DispatchError> {
        let inner = lock(&self.inner);
        let scratch = inner
            .scratch
            .as_ref()
            .ok_or_else(|| DispatchError::Hip("hessian capture: no open pass".into()))?;
        if elements > scratch.swiglu_elements {
            return Err(DispatchError::Hip(format!(
                "hessian capture: {elements} SwiGLU elements exceed the scratch ({})",
                scratch.swiglu_elements
            )));
        }
        Ok(scratch.swiglu.sub_offset(0, elements))
    }

    fn filled(&mut self, _gpu: &mut Gpu, slots: usize, mi: usize) -> Result<(), DispatchError> {
        lock(&self.inner).swiglu_ready = Some((slots, mi));
        Ok(())
    }

    fn unavailable(&mut self, route: &'static str) {
        lock(&self.inner).swiglu_route = Some(route);
    }
}

/// The interpreter hook of one forward call: `layers[ordinal]` is the layer of the
/// `ordinal`-th `Step::Moe` of the program.
pub(crate) struct HessianHooks {
    pub(crate) capture: HessianCapture,
    pub(crate) layers: Vec<usize>,
    pub(crate) ordinal: usize,
    pub(crate) rows: usize,
    /// Non-owning views of the forward's scratch (`hc_mixed` rows, route ids and weights).
    pub(crate) hc_mixed: GpuTensor,
    pub(crate) topk_indices: GpuTensor,
    pub(crate) topk_weights: GpuTensor,
}

impl MoeStepHooks for HessianHooks {
    fn before_moe(&mut self, _gpu: &mut Gpu) -> Result<(), DispatchError> {
        self.capture
            .before_moe(self.layers.get(self.ordinal).copied());
        Ok(())
    }

    fn after_moe(&mut self, gpu: &mut Gpu) -> Result<(), DispatchError> {
        let layer = self.layers.get(self.ordinal).copied().ok_or_else(|| {
            DispatchError::Hip(format!(
                "hessian capture: MoE step {} has no layer index",
                self.ordinal
            ))
        })?;
        self.ordinal += 1;
        self.capture
            .after_moe(
                gpu,
                layer,
                self.rows,
                &self.hc_mixed,
                &self.topk_indices,
                &self.topk_weights,
            )
            .map_err(|e| DispatchError::Hip(format!("hessian capture: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in [-1, 1).
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    struct Fixture {
        rows: usize,
        top_k: usize,
        experts: usize,
        ids: Vec<i32>,
        weights: Vec<f32>,
    }

    /// 11 tokens, top-3 of 5 experts; expert 4 is never routed.
    fn fixture() -> Fixture {
        let (rows, top_k, experts) = (11usize, 3usize, 5usize);
        let mut seed = 7u64;
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for _ in 0..rows {
            let mut chosen = Vec::new();
            while chosen.len() < top_k {
                let e = ((lcg(&mut seed) + 1.0) * 0.5 * 4.0) as i32 % 4; // experts 0..4
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            let mut raw: Vec<f32> = (0..top_k).map(|_| lcg(&mut seed).abs() + 0.1).collect();
            let sum: f32 = raw.iter().sum();
            raw.iter_mut().for_each(|v| *v /= sum);
            ids.extend(chosen);
            weights.extend(raw);
        }
        Fixture {
            rows,
            top_k,
            experts,
            ids,
            weights,
        }
    }

    /// Naive per-token f64 Gram: `Σ w x xᵀ` over the entries of `expert`.
    fn naive(
        x: &[f32],
        k: usize,
        fx: &Fixture,
        expert: usize,
        row_of: impl Fn(usize) -> usize,
        weight: impl Fn(usize) -> f64,
    ) -> Vec<f64> {
        let mut h = vec![0f64; k * k];
        for slot in 0..fx.rows * fx.top_k {
            if fx.ids[slot] as usize != expert {
                continue;
            }
            let row = row_of(slot) * k;
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += weight(slot) * f64::from(x[row + i]) * f64::from(x[row + j]);
                }
            }
        }
        h
    }

    #[test]
    fn sort_route_groups_entries_by_expert_in_slot_order() {
        let fx = fixture();
        let batch = sort_route(&fx.ids, &fx.weights, fx.rows, fx.top_k, fx.experts).unwrap();
        assert_eq!(batch.offsets.len(), fx.experts + 1);
        assert_eq!(*batch.offsets.last().unwrap() as usize, fx.rows * fx.top_k);
        assert_eq!(batch.offsets[4], batch.offsets[5], "expert 4 is unrouted");
        for e in 0..fx.experts {
            let (a, b) = (batch.offsets[e] as usize, batch.offsets[e + 1] as usize);
            let mut previous = None;
            for s in a..b {
                let slot = batch.slot_rows[s] as usize;
                assert_eq!(fx.ids[slot] as usize, e);
                assert_eq!(batch.token_rows[s] as usize, slot / fx.top_k);
                assert_eq!(batch.p2[s], fx.weights[slot] * fx.weights[slot]);
                assert!(previous.is_none_or(|p| p < slot), "stable slot order");
                previous = Some(slot);
            }
        }
    }

    #[test]
    fn sort_route_rejects_bad_routes() {
        assert!(sort_route(&[0, 5], &[0.5, 0.5], 1, 2, 5).is_err());
        assert!(sort_route(&[0, -1], &[0.5, 0.5], 1, 2, 5).is_err());
        assert!(sort_route(&[0, 1], &[0.5, f32::NAN], 1, 2, 5).is_err());
        assert!(sort_route(&[0, 1], &[0.5], 1, 2, 5).is_err());
    }

    #[test]
    fn route_stats_count_parity_for_every_window_and_sums_for_accumulated_ones() {
        let mut stats = RouteStats::new(3);
        stats.observe(&[0, 1], &[0.75, 0.25], 0, true);
        stats.observe(&[0, 2], &[0.5, 0.5], 1, false);
        stats.observe(&[0, 0], &[0.5, 0.25], 2, true);
        assert_eq!(stats.count, vec![3, 1, 0]);
        assert_eq!(stats.count_even, vec![3, 1, 0]);
        assert_eq!(stats.count_odd, vec![1, 0, 1]);
        assert_eq!(stats.sum_p, vec![1.5, 0.25, 0.0]);
        assert_eq!(stats.sum_p2, vec![0.5625 + 0.25 + 0.0625, 0.0625, 0.0]);
    }

    #[test]
    fn routed_gram_matches_the_naive_per_token_sum_for_both_inputs() {
        // K = 37 crosses two tile boundaries with a ragged last tile.
        let fx = fixture();
        let (gate_k, down_k) = (37usize, 21usize);
        let mut seed = 99u64;
        let x: Vec<f32> = (0..fx.rows * gate_k).map(|_| lcg(&mut seed)).collect();
        let h: Vec<f32> = (0..fx.rows * fx.top_k * down_k)
            .map(|_| lcg(&mut seed))
            .collect();
        let batch = sort_route(&fx.ids, &fx.weights, fx.rows, fx.top_k, fx.experts).unwrap();
        for (what, k, sel, source) in [
            ("gate/up", gate_k, &batch.token_rows, &x),
            ("down", down_k, &batch.slot_rows, &h),
        ] {
            let mut unit = vec![0f32; fx.experts * k * k];
            let mut weighted = vec![0f32; fx.experts * k * k];
            // Two launches accumulate into the same destination.
            for _ in 0..2 {
                cpu_routed_gram(
                    source,
                    k,
                    sel,
                    Some(&batch.p2),
                    &batch.offsets,
                    Some(&mut unit),
                    Some(&mut weighted),
                );
            }
            for e in 0..fx.experts {
                let row_of = |slot: usize| {
                    if what == "gate/up" {
                        slot / fx.top_k
                    } else {
                        slot
                    }
                };
                let want_unit = naive(source, k, &fx, e, row_of, |_| 2.0);
                let want_p2 = naive(source, k, &fx, e, row_of, |slot| {
                    2.0 * f64::from(fx.weights[slot]) * f64::from(fx.weights[slot])
                });
                let mut got_unit = unit[e * k * k..(e + 1) * k * k].to_vec();
                let mut got_p2 = weighted[e * k * k..(e + 1) * k * k].to_vec();
                // Before mirroring, the lower tiles are untouched zeros.
                assert_eq!(got_unit[(TILE + 1) * k], 0.0, "{what} e{e} lower tile");
                mirror_upper_tiles(&mut got_unit, k);
                mirror_upper_tiles(&mut got_p2, k);
                for (got, want, tag) in [(&got_unit, &want_unit, "unit"), (&got_p2, &want_p2, "p2")]
                {
                    for idx in 0..k * k {
                        let tol = 1e-4 * (1.0 + want[idx].abs());
                        assert!(
                            (f64::from(got[idx]) - want[idx]).abs() <= tol,
                            "{what} e{e} {tag} [{}, {}]: {} vs {}",
                            idx / k,
                            idx % k,
                            got[idx],
                            want[idx]
                        );
                    }
                    for i in 0..k {
                        for j in 0..k {
                            assert_eq!(
                                got[i * k + j],
                                got[j * k + i],
                                "{what} e{e} {tag} symmetric"
                            );
                        }
                    }
                }
            }
            // The unrouted expert stays exactly zero.
            assert!(unit[4 * k * k..].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn routed_gram_variants_can_be_selected_independently() {
        let fx = fixture();
        let k = 18;
        let mut seed = 5u64;
        let x: Vec<f32> = (0..fx.rows * k).map(|_| lcg(&mut seed)).collect();
        let batch = sort_route(&fx.ids, &fx.weights, fx.rows, fx.top_k, fx.experts).unwrap();
        let mut both_unit = vec![0f32; fx.experts * k * k];
        let mut both_w = vec![0f32; fx.experts * k * k];
        cpu_routed_gram(
            &x,
            k,
            &batch.token_rows,
            Some(&batch.p2),
            &batch.offsets,
            Some(&mut both_unit),
            Some(&mut both_w),
        );
        let mut only_unit = vec![0f32; fx.experts * k * k];
        cpu_routed_gram(
            &x,
            k,
            &batch.token_rows,
            None,
            &batch.offsets,
            Some(&mut only_unit),
            None,
        );
        let mut only_w = vec![0f32; fx.experts * k * k];
        cpu_routed_gram(
            &x,
            k,
            &batch.token_rows,
            Some(&batch.p2),
            &batch.offsets,
            None,
            Some(&mut only_w),
        );
        assert_eq!(both_unit, only_unit);
        assert_eq!(both_w, only_w);
    }

    /// Independent HFHS v1 parser written from the `hessian_io::HessianSidecar::open`
    /// layout: `(name, expert_idx, k, payload)`.
    fn parse_hfhs(bytes: &[u8]) -> Vec<(String, u32, usize, Vec<f32>)> {
        assert_eq!(&bytes[0..4], b"HFHS");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 0);
        let mut pos = 24;
        let mut records = Vec::new();
        for _ in 0..n {
            let name_len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let name = std::str::from_utf8(&bytes[pos..pos + name_len])
                .unwrap()
                .to_string();
            pos += name_len;
            let expert = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let k = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let dtype = u32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
            assert_eq!(dtype, 1, "F32");
            pos += 12;
            let payload: Vec<f32> = bytes[pos..pos + k * k * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            pos += k * k * 4;
            records.push((name, expert, k, payload));
        }
        assert_eq!(pos, bytes.len(), "no trailing bytes");
        records
    }

    #[test]
    fn hfhs_writer_round_trips_through_an_independent_parser() {
        let a: Vec<f32> = (0..9).map(|v| v as f32).collect();
        let b: Vec<f32> = (0..4).map(|v| -(v as f32)).collect();
        let mut out = Vec::new();
        let mut writer = HfhsWriter::new(&mut out, 2).unwrap();
        writer.record("t.a", 3, 3, &a).unwrap();
        writer.record("t.b", 0, 2, &b).unwrap();
        assert!(
            writer.record("t.c", 0, 2, &b).is_err(),
            "undeclared extra record"
        );
        let (bytes, sha) = writer.finish().unwrap();
        assert_eq!(bytes as usize, out.len());
        assert_eq!(sha, format!("{:x}", Sha256::digest(&out)));
        let records = parse_hfhs(&out);
        assert_eq!(records.len(), 2);
        assert_eq!(records[0], ("t.a".to_string(), 3, 3, a));
        assert_eq!(records[1], ("t.b".to_string(), 0, 2, b));
        let mut short = Vec::new();
        let writer = HfhsWriter::new(&mut short, 1).unwrap();
        assert!(writer.finish().is_err(), "a declared record never written");
        assert!(HfhsWriter::new(Vec::new(), 1)
            .unwrap()
            .record("t", 0, 2, &[0.0; 3])
            .is_err());
    }

    #[test]
    fn layer_file_round_trips_the_mirrored_matrices_and_has_the_predicted_size() {
        let fx = fixture();
        let geo = HessianGeometry {
            hidden: 19,
            moe_intermediate: 17,
            experts: fx.experts,
            top_k: fx.top_k,
            num_layers: 8,
            max_rows: fx.rows,
        };
        let mut seed = 11u64;
        let x: Vec<f32> = (0..fx.rows * geo.hidden).map(|_| lcg(&mut seed)).collect();
        let h: Vec<f32> = (0..fx.rows * fx.top_k * geo.moe_intermediate)
            .map(|_| lcg(&mut seed))
            .collect();
        let batch = sort_route(&fx.ids, &fx.weights, fx.rows, fx.top_k, fx.experts).unwrap();
        let mut gate = vec![0f32; fx.experts * geo.hidden * geo.hidden];
        let mut down = vec![0f32; fx.experts * geo.moe_intermediate * geo.moe_intermediate];
        cpu_routed_gram(
            &x,
            geo.hidden,
            &batch.token_rows,
            Some(&batch.p2),
            &batch.offsets,
            None,
            Some(&mut gate),
        );
        cpu_routed_gram(
            &h,
            geo.moe_intermediate,
            &batch.slot_rows,
            Some(&batch.p2),
            &batch.offsets,
            None,
            Some(&mut down),
        );

        let dir = std::env::temp_dir().join(format!("qwen4-hessian-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(layer_file_name(5, "p2"));
        let mut fetch = |kind: Kind, e: usize, buf: &mut Vec<f32>| -> Result<(), String> {
            let (src, k) = match kind {
                Kind::GateUp => (&gate, geo.hidden),
                Kind::Down => (&down, geo.moe_intermediate),
            };
            buf.clear();
            buf.extend_from_slice(&src[e * k * k..(e + 1) * k * k]);
            Ok(())
        };
        let (bytes, sha) = write_layer_hfhs(&path, 5, &geo, &mut fetch).unwrap();
        let file = std::fs::read(&path).unwrap();
        assert!(!dir.join("L05.p2.hfhs.partial").exists());
        assert_eq!(bytes as usize, file.len());
        assert_eq!(bytes, geo.layer_file_bytes(5));
        assert_eq!(sha, format!("{:x}", Sha256::digest(&file)));
        let records = parse_hfhs(&file);
        assert_eq!(records.len(), 2 * fx.experts);
        for e in 0..fx.experts {
            let (name, expert, k, got) = &records[2 * e];
            assert_eq!(name, &tensor_name(5, Kind::GateUp));
            assert_eq!((*expert as usize, *k), (e, geo.hidden));
            let want = naive(
                &x,
                *k,
                &fx,
                e,
                |slot| slot / fx.top_k,
                |slot| f64::from(fx.weights[slot]) * f64::from(fx.weights[slot]),
            );
            for idx in 0..k * k {
                assert!((f64::from(got[idx]) - want[idx]).abs() <= 1e-4 * (1.0 + want[idx].abs()));
            }
            let (name, expert, k, got) = &records[2 * e + 1];
            assert_eq!(name, &tensor_name(5, Kind::Down));
            assert_eq!((*expert as usize, *k), (e, geo.moe_intermediate));
            let want = naive(
                &h,
                *k,
                &fx,
                e,
                |slot| slot,
                |slot| f64::from(fx.weights[slot]) * f64::from(fx.weights[slot]),
            );
            for idx in 0..k * k {
                assert!((f64::from(got[idx]) - want[idx]).abs() <= 1e-4 * (1.0 + want[idx].abs()));
            }
        }
        // A negative diagonal or NaN is refused and leaves no complete file behind.
        let bad = dir.join(layer_file_name(6, "p2"));
        let mut poison = |_: Kind, _: usize, buf: &mut Vec<f32>| -> Result<(), String> {
            buf.clear();
            buf.resize(geo.hidden * geo.hidden, f32::NAN);
            Ok(())
        };
        assert!(write_layer_hfhs(&bad, 6, &geo, &mut poison).is_err());
        assert!(!bad.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_receipt_carries_counts_and_geometry() {
        struct View(RouteStats);
        impl AccView for View {
            fn stats(&self) -> &RouteStats {
                &self.0
            }
            fn windows_accumulated(&self) -> usize {
                2
            }
            fn tokens_accumulated(&self) -> u64 {
                1024
            }
        }
        let mut stats = RouteStats::new(2);
        stats.observe(&[0, 1], &[0.5, 0.5], 0, true);
        stats.observe(&[1, 1], &[0.25, 0.25], 1, false);
        let geo = HessianGeometry {
            hidden: 8,
            moe_intermediate: 4,
            experts: 2,
            top_k: 2,
            num_layers: 3,
            max_rows: 16,
        };
        let cfg = HessianCaptureConfig {
            weights: HessianWeights::Both,
            split: WindowSplit::Even,
            window_tokens: 512,
        };
        let receipt = layer_receipt(
            2,
            &geo,
            &cfg,
            4,
            2,
            &View(stats),
            serde_json::Map::new(),
            &json!({"tokens": "t.u32"}),
        );
        assert_eq!(receipt["schema"], SIDECAR_SCHEMA);
        assert_eq!(receipt["count"], json!([1, 1]));
        assert_eq!(receipt["count_even"], json!([1, 1]));
        assert_eq!(receipt["count_odd"], json!([0, 2]));
        assert_eq!(receipt["weights"], "both");
        assert_eq!(receipt["split"], "even");
        assert_eq!(receipt["window_tokens"], 512);
        assert_eq!(receipt["geometry"]["experts"], 2);
        assert_eq!(receipt["windows_accumulated"], 2);
        assert_eq!(receipt["windows_skipped"], 2);
        assert_eq!(receipt["parity_counts_complete"], false);
    }

    #[test]
    fn layer_lists_parse_sort_dedup_and_bound_check() {
        assert_eq!(
            parse_layers("4,24,40-42, 24", 48).unwrap(),
            vec![4, 24, 40, 41, 42]
        );
        assert!(parse_layers("48", 48).is_err());
        assert!(parse_layers("5-3", 48).is_err());
        assert!(parse_layers("", 48).is_err());
        assert!(parse_layers("a", 48).is_err());
        assert_eq!(
            plan_passes(&[1, 2, 3, 4, 5], 2),
            vec![vec![1, 2], vec![3, 4], vec![5]]
        );
        assert_eq!(plan_passes(&[1, 2], 0), vec![vec![1], vec![2]]);
        assert_eq!(HessianWeights::parse("both").unwrap().variants(), 2);
        assert!(HessianWeights::parse("x").is_err());
        assert!(WindowSplit::parse("even").unwrap().accumulates(4));
        assert!(!WindowSplit::parse("even").unwrap().accumulates(3));
        assert!(WindowSplit::parse("odd").unwrap().accumulates(3));
        assert!(WindowSplit::parse("all").unwrap().accumulates(7));
        assert!(WindowSplit::parse("x").is_err());
    }

    #[test]
    fn a3b_layer_size_is_256_experts_of_2048_and_512() {
        let geo = HessianGeometry {
            hidden: 2048,
            moe_intermediate: 512,
            experts: 256,
            top_k: 8,
            num_layers: 40,
            max_rows: 2048,
        };
        // 256 * (2048^2 + 512^2) * 4 B.
        assert_eq!(geo.layer_payload_bytes(), 4_563_402_752);
        let name_gate = tensor_name(7, Kind::GateUp).len() as u64;
        let name_down = tensor_name(7, Kind::Down).len() as u64;
        assert_eq!(
            geo.layer_file_bytes(7),
            24 + 4_563_402_752 + 256 * (16 + name_gate) + 256 * (16 + name_down)
        );
        assert_eq!(
            tensor_name(7, Kind::GateUp),
            "model.language_model.layers.7.mlp.experts.gate_up_proj"
        );
    }

    fn empty_acc(experts: usize) -> LayerAcc {
        LayerAcc {
            gate_unit: None,
            gate_p2: None,
            down_unit: None,
            down_p2: None,
            acts_x_f16: Vec::new(),
            acts_ids: Vec::new(),
            acts_weights: Vec::new(),
            stats: RouteStats::new(experts),
            rows_this_window: 0,
            windows_accumulated: 0,
            tokens_accumulated: 0,
        }
    }

    #[test]
    fn windows_arm_by_parity_and_end_window_demands_every_row() {
        let geo = HessianGeometry {
            hidden: 16,
            moe_intermediate: 16,
            experts: 4,
            top_k: 2,
            num_layers: 6,
            max_rows: 8,
        };
        let capture = HessianCapture::new(
            HessianCaptureConfig {
                weights: HessianWeights::P2,
                split: WindowSplit::Even,
                window_tokens: 8,
            },
            geo,
        )
        .unwrap();
        lock(&capture.inner).pass.insert(3, empty_acc(4));
        assert!(capture.wants(3) && !capture.wants(2));

        // Even window: layer 3 is armed, layer 2 (not in the pass) is not.
        capture.begin_window(0);
        capture.before_moe(Some(3));
        assert_eq!(lock(&capture.inner).armed, Some(3));
        capture.before_moe(Some(2));
        assert_eq!(lock(&capture.inner).armed, None);
        // A pass layer that saw too few rows fails the window.
        lock(&capture.inner)
            .pass
            .get_mut(&3)
            .unwrap()
            .rows_this_window = 5;
        assert!(capture.end_window(8).unwrap_err().contains("layer 3"));
        lock(&capture.inner)
            .pass
            .get_mut(&3)
            .unwrap()
            .rows_this_window = 8;
        capture.end_window(8).unwrap();
        assert_eq!(lock(&capture.inner).pass[&3].windows_accumulated, 1);

        // Odd window under `even`: not armed, not counted as accumulated.
        capture.begin_window(1);
        capture.before_moe(Some(3));
        assert_eq!(lock(&capture.inner).armed, None);
        lock(&capture.inner)
            .pass
            .get_mut(&3)
            .unwrap()
            .rows_this_window = 8;
        capture.end_window(8).unwrap();
        assert_eq!(lock(&capture.inner).pass[&3].windows_accumulated, 1);
        assert_eq!(lock(&capture.inner).windows_seen, 2);
        // begin_window zeroes the per-window row counts.
        capture.begin_window(2);
        assert_eq!(lock(&capture.inner).pass[&3].rows_this_window, 0);
        assert!(capture.end_window(8).is_err());
    }

    #[test]
    fn capture_refuses_empty_geometry_and_window() {
        let geo = HessianGeometry {
            hidden: 16,
            moe_intermediate: 16,
            experts: 4,
            top_k: 2,
            num_layers: 6,
            max_rows: 8,
        };
        let cfg = HessianCaptureConfig {
            weights: HessianWeights::Both,
            split: WindowSplit::All,
            window_tokens: 8,
        };
        assert!(HessianCapture::new(
            HessianCaptureConfig {
                window_tokens: 0,
                ..cfg
            },
            geo
        )
        .is_err());
        assert!(HessianCapture::new(cfg, HessianGeometry { experts: 0, ..geo }).is_err());
        assert!(HessianCapture::new(
            cfg,
            HessianGeometry {
                experts: 70000,
                ..geo
            }
        )
        .is_err());
        // 4 experts x (16^2 + 16^2) x 4 B per variant per layer, two variants, two layers.
        assert_eq!(
            HessianCapture::new(cfg, geo).unwrap().pass_device_bytes(2),
            2 * 2 * 4 * (256 + 256) * 4
        );
    }

    #[test]
    fn write_layer_acts_is_atomic_writes_receipt_and_refuses_overwrite() {
        let dir =
            std::env::temp_dir().join(format!("hipfire-acts-capture-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let geo = HessianGeometry {
            hidden: 8,
            moe_intermediate: 4,
            experts: 4,
            top_k: 2,
            num_layers: 2,
            max_rows: 4,
        };
        let cfg = HessianCaptureConfig {
            weights: HessianWeights::Acts,
            split: WindowSplit::All,
            window_tokens: 2,
        };
        let mut acc = LayerAcc {
            gate_unit: None,
            gate_p2: None,
            down_unit: None,
            down_p2: None,
            acts_x_f16: vec![0x3c00u16; 2 * 8],
            acts_ids: vec![0u16, 1, 2, 3],
            acts_weights: vec![0.5f32; 4],
            tokens_accumulated: 2,
            stats: RouteStats::new(4),
            windows_accumulated: 1,
            rows_this_window: 0,
        };
        let run = serde_json::json!({"test": true});
        let receipt = write_layer_acts(&dir, 0, &acc, &geo, &cfg, 1, 0, &run).unwrap();
        let written = std::fs::read(dir.join(layer_acts_name(0))).unwrap();
        assert_eq!(receipt["files"]["acts"]["file"], "L00.acts");
        assert_eq!(receipt["files"]["acts"]["bytes"], geo.layer_acts_bytes(2));
        assert_eq!(
            receipt["files"]["acts"]["sha256"],
            format!("{:x}", Sha256::digest(&written))
        );
        assert!(dir.join(layer_acts_name(0)).is_file());
        assert!(dir.join(layer_json_name(0)).is_file());
        assert!(!dir.join("L00.acts.partial").exists());
        assert_eq!(written.len() as u64, geo.layer_acts_bytes(2));
        // Pre-capture check rejects published files as well as leftover .lock / .partial files.
        assert!(check_layer_capture_clean(&dir, 0, true).is_err());
        assert!(check_layer_capture_clean(&dir, 2, true).is_ok());
        std::fs::write(dir.join(layer_lock_name(2)), b"").unwrap();
        assert!(check_layer_capture_clean(&dir, 2, true).is_err());
        std::fs::remove_file(dir.join(layer_lock_name(2))).unwrap();
        std::fs::write(dir.join("L02.acts.partial"), b"stale").unwrap();
        assert!(check_layer_capture_clean(&dir, 2, true).is_err());
        std::fs::remove_file(dir.join("L02.acts.partial")).unwrap();
        assert!(check_layer_capture_clean(&dir, 2, true).is_ok());
        // Second write must refuse instead of overwriting existing .acts / .json.
        assert!(write_layer_acts(&dir, 0, &acc, &geo, &cfg, 1, 0, &run).is_err());
        // Removing only .json still refuses because .acts exists.
        std::fs::remove_file(dir.join(layer_json_name(0))).unwrap();
        acc.tokens_accumulated = 1;
        assert!(write_layer_acts(&dir, 0, &acc, &geo, &cfg, 1, 0, &run).is_err());
        // Empty capture (0 tokens) is refused even on a fresh layer.
        let mut empty_acc = acc;
        empty_acc.tokens_accumulated = 0;
        assert!(write_layer_acts(&dir, 1, &empty_acc, &geo, &cfg, 0, 1, &run).is_err());
        assert!(!dir.join(layer_acts_name(1)).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_layer_acts_concurrent_writers_barrier_no_corruption() {
        use std::sync::{Arc, Barrier};
        let dir = std::env::temp_dir().join(format!(
            "hipfire-acts-concurrent-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let geo = HessianGeometry {
            hidden: 8,
            moe_intermediate: 4,
            experts: 4,
            top_k: 2,
            num_layers: 2,
            max_rows: 4,
        };
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for (split, fill_bits) in [
            (WindowSplit::Even, 0x3c00u16),
            (WindowSplit::Odd, 0x4000u16),
        ] {
            let dir_c = dir.clone();
            let bar_c = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let cfg = HessianCaptureConfig {
                    weights: HessianWeights::Acts,
                    split,
                    window_tokens: 2,
                };
                let acc = LayerAcc {
                    gate_unit: None,
                    gate_p2: None,
                    down_unit: None,
                    down_p2: None,
                    acts_x_f16: vec![fill_bits; 2 * 8],
                    acts_ids: vec![0u16, 1, 2, 3],
                    acts_weights: vec![0.5f32; 4],
                    tokens_accumulated: 2,
                    stats: RouteStats::new(4),
                    windows_accumulated: 1,
                    rows_this_window: 0,
                };
                let run = serde_json::json!({"split": split.name()});
                bar_c.wait();
                write_layer_acts(&dir_c, 0, &acc, &geo, &cfg, 1, 1, &run)
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let ok_count = results.iter().filter(|r| r.is_ok()).count();
        let err_count = results.iter().filter(|r| r.is_err()).count();
        assert_eq!(ok_count, 1, "exactly one concurrent writer must win");
        assert_eq!(err_count, 1, "the second concurrent writer must fail");
        assert!(!dir.join("L00.lock").exists());
        assert!(!dir.join("L00.acts.partial").exists());
        let acts_bytes = std::fs::read(dir.join(layer_acts_name(0))).unwrap();
        assert_eq!(acts_bytes.len() as u64, geo.layer_acts_bytes(2));
        assert_eq!(&acts_bytes[0..4], b"Q4AC");
        let receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(layer_json_name(0))).unwrap()).unwrap();
        let expected_fill: u16 = if receipt["split"] == "even" {
            0x3c00
        } else {
            0x4000
        };
        for chunk in acts_bytes[28..28 + 2 * 8 * 2].chunks_exact(2) {
            assert_eq!(u16::from_le_bytes([chunk[0], chunk[1]]), expected_fill);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
