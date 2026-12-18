// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen4 target side of the DFlash2 drafter (`hipfire_runtime::dflash2_spec`):
//! the drafter's target features (each listed trunk layer's completed output
//! averaged over the hyper-connection streams, or the next layer's HC mixed
//! read for a profile whose drafter reads that, captured between the
//! forward's steps), the raw embedding rows of its noise block, and the
//! target head over draft rows. Speculation itself is the shared runtime's.

use crate::bundle::{BundleError, Qwen4Bundle};
use crate::gpu_forward::{dense_ref, Qwen4LayerCapture};
use hipfire_dispatch::pipeline::{execute_embedding, EmbeddingOp};
use rdna_compute::{DType, Gpu, GpuTensor};
use smallvec::SmallVec;

/// The drafter's target layers and the device rows they are captured into.
pub(crate) struct Qwen4DflashTarget {
    layers: SmallVec<[usize; 8]>,
    /// F32 `[capture_rows × layers × hidden]`, sized by [`Qwen4Bundle::ensure_dflash_capture`].
    capture: Option<GpuTensor>,
    capture_rows: usize,
    /// One-row embedding lookup: token id (i32), F32 row, rotation staging.
    embed: Option<[GpuTensor; 3]>,
    /// Multi-row device embedding scratch: `(rows_cap, ids [rows_cap], rot [rows_cap * hidden])`.
    embed_batch: Option<(usize, GpuTensor, GpuTensor)>,
    /// Rows of the drafter's feature sink a prefill keeps (its window);
    /// `None` keeps every row.
    window: Option<usize>,
    /// The ranked draft head ([`Qwen4Bundle::dflash_lm_head_topk_ranked`]), built on first use.
    rank: Option<Qwen4RankHead>,
    /// Building the ranked head failed once: the dense head stays for this target.
    rank_unavailable: bool,
    /// Pinned readback of the capture rows, queued by the verify forward.
    prefetch: std::sync::Mutex<CapturePrefetch>,
}

/// The capture rows' pinned readback. The verify forward queues the copy right
/// after its body, so it runs ahead of the lm-head instead of after the
/// top-1 read; [`Qwen4Bundle::read_dflash_capture`] then finds it complete.
#[derive(Default)]
struct CapturePrefetch {
    /// Row count of the verify window that asked for the prefetch (0: none).
    armed_rows: usize,
    buffer: Option<hip_bridge::PinnedTransferBuffer>,
    /// Bytes of the copy queued into `buffer` and not yet read (0: none).
    queued_bytes: usize,
}

/// Device state of the ranked draft head: the MQ2 copy of the target's MQ6 `lm_head` and the
/// per-row candidate, exact-logit and selection scratch ([`rdna_compute::rank_head`]).
struct Qwen4RankHead {
    copy: GpuTensor,
    /// Rows the scratch below holds.
    rows: usize,
    cand: GpuTensor,
    exact: GpuTensor,
    scratch: GpuTensor,
}

impl Qwen4RankHead {
    fn tensors(self) -> [GpuTensor; 4] {
        [self.copy, self.cand, self.exact, self.scratch]
    }
}

impl Qwen4DflashTarget {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) -> Result<(), hip_bridge::HipError> {
        let mut first = None;
        for tensor in self
            .capture
            .into_iter()
            .chain(self.embed.into_iter().flatten())
            .chain(self.embed_batch.into_iter().flat_map(|(_, a, b)| [a, b]))
            .chain(self.rank.into_iter().flat_map(Qwen4RankHead::tensors))
        {
            if let Err(error) = gpu.free_tensor(tensor) {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}

/// Whether the Qwen4 DFlash2 draft head ranks the vocabulary with an MQ2 copy of the target head
/// and rescores the candidates exactly (`developer.qwen4_dflash2_rank_head`, env
/// `HIPFIRE_QWEN4_DFLASH2_RANK_HEAD`). Default on; `0`/`false` opts out. The arch gate (exact
/// gfx1201) is `Gpu::rank_head_enabled`.
fn rank_head_requested() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        hipfire_config::developer_typed_bool("HIPFIRE_QWEN4_DFLASH2_RANK_HEAD") != Some(false)
    });
    *ON
}

/// What the ranked draft head and the dense head produced for the same draft rows, for the lab
/// oracle ([`Qwen4Bundle::dflash_rank_head_probe`]); every matrix is row-major over `rows`.
pub struct RankHeadProbe {
    pub rows: usize,
    pub vocab: usize,
    /// Selector K of `ranked_*` / `dense_*`.
    pub k: usize,
    /// Candidates per row ([`rdna_compute::rank_head::RANK_HEAD_CANDIDATES`]).
    pub candidates: usize,
    /// MQ2-copy logits `[rows, vocab]`.
    pub approx: Vec<f32>,
    /// Dense MQ6 logits `[rows, vocab]`.
    pub dense: Vec<f32>,
    /// Candidate token ids `[rows, candidates]` and their exact logits.
    pub cand: Vec<i32>,
    pub exact: Vec<f32>,
    /// The ranked head's top-K (`-1` first id: row not certified).
    pub ranked_ids: Vec<i32>,
    pub ranked_vals: Vec<f32>,
    /// The selector's top-K over the dense logits (`topk_values_batched_f32`).
    pub dense_ids: Vec<i32>,
    pub dense_vals: Vec<f32>,
}

fn forward_error(message: impl Into<String>) -> BundleError {
    BundleError::Forward(message.into())
}

/// Validates DFlash2 target layer indices against the trunk and capture mode.
///
/// With `mixed_read`, each captured layer `L` reads `hc_mixed` before the mixer
/// of layer `L + 1`, so the last trunk layer (`trunk - 1`) has no capture point.
pub(crate) fn validate_dflash_target_layers(
    layers: &[usize],
    trunk: usize,
    ple_layer: Option<usize>,
    mixed_read: bool,
) -> Result<(), String> {
    if layers.len() > 8
        || layers.windows(2).any(|pair| pair[0] >= pair[1])
        || layers.iter().any(|&layer| layer >= trunk)
        || layers.iter().any(|&layer| Some(layer + 1) == ple_layer)
        || (mixed_read && layers.iter().any(|&layer| layer + 1 >= trunk))
    {
        return Err(format!(
            "DFlash2 target layers {layers:?} must be at most 8 ascending trunk layers below \
             {trunk}, none right before the PLE layer {ple_layer:?} (mixed read: none the \
             last trunk layer)"
        ));
    }
    Ok(())
}

impl Qwen4Bundle {
    /// Arm the DFlash2 capture of `layers` (zero-based, the drafter's
    /// `target_layer_ids`). Checked and allocated by
    /// [`Self::ensure_dflash_capture`]; an empty list disarms.
    pub(crate) fn set_dflash_layers(&mut self, layers: Vec<usize>) {
        self.dflash = (!layers.is_empty()).then(|| Qwen4DflashTarget {
            layers: layers.into_iter().collect(),
            capture: None,
            capture_rows: 0,
            embed: None,
            embed_batch: None,
            window: None,
            rank: None,
            rank_unavailable: false,
            prefetch: Default::default(),
        });
    }

    pub(crate) fn dflash_layers(&self) -> Option<&[usize]> {
        self.dflash.as_ref().map(|target| target.layers.as_slice())
    }

    /// The drafter reads only the last `rows` feature rows.
    pub(crate) fn set_dflash_window(&mut self, rows: usize) {
        if let Some(target) = self.dflash.as_mut() {
            target.window = Some(rows);
        }
    }

    /// Drop leading rows of the drafter's feature sink past its window,
    /// preserving `prefix_rows` while a staged prefill can still rewind there.
    pub(crate) fn trim_dflash_rows(&self, out: &mut Vec<f32>, prefix_rows: usize) -> bool {
        let Some(window) = self.dflash.as_ref().and_then(|target| target.window) else {
            return false;
        };
        let row_elems = self.dflash_row_width();
        if prefix_rows == 0 {
            hipfire_runtime::dflash2_spec::trim_feature_rows(out, row_elems, window);
            return false;
        }
        let held = out.len() / row_elems;
        let suffix_rows = held.saturating_sub(prefix_rows);
        if suffix_rows > 2 * window {
            let drop = suffix_rows - window;
            out.drain(prefix_rows * row_elems..(prefix_rows + drop) * row_elems);
            true
        } else {
            false
        }
    }

    /// Feature row width: `layers × hidden` F32.
    pub(crate) fn dflash_row_width(&self) -> usize {
        self.dflash
            .as_ref()
            .map_or(0, |target| target.layers.len() * self.config.hidden_size)
    }

    /// Capture rows for a `rows`-row verify and every prompt chunk, plus the
    /// embedding scratch; checks the armed layers against the trunk first.
    pub(crate) fn ensure_dflash_capture(
        &mut self,
        gpu: &mut Gpu,
        rows: usize,
    ) -> Result<(), BundleError> {
        self.ep_refuse("DFlash2 speculative decoding")?;
        if self.pp.is_some() || self.pp_band.is_some() {
            return Err(forward_error(
                "DFlash2 speculative decoding is not supported under qwen4 topology.pp",
            ));
        }
        let layers = self
            .dflash_layers()
            .ok_or_else(|| forward_error("DFlash2 target layers are not set"))?;
        let trunk = self.config.num_hidden_layers;
        // The PLE block opens its layer and adds to the streams before that
        // layer's mixer, so the layer before it has no clean capture point.
        let ple_layer = self
            .config
            .ple
            .as_ref()
            .and(self.config.ple_layer_ids.first())
            .and_then(|id| id.checked_sub(1));
        // The mixed read of layer `L` is the HC read of layer `L + 1`: the
        // trunk's last layer has none.
        let mixed_read = self.config.profile.dflash2_mixed_read();
        validate_dflash_target_layers(layers, trunk, ple_layer, mixed_read)
            .map_err(forward_error)?;
        // Per-row rollback points of a `rows`-row verify, so a partial accept
        // keeps its rows without a replay forward.
        let history = self.config.linear_conv_kernel_dim - 1;
        self.state
            .ensure_row_capture(gpu, rows, history)
            .map_err(|error| forward_error(error.to_string()))?;
        let chunk = self.spec_chunk_rows().unwrap_or(rows).max(1);
        let rows = crate::bundle::spec_hidden_capacity_rows(
            rows.max(chunk),
            chunk,
            self.npu_trunk_pipelined(),
        )
        .ok_or_else(|| forward_error("DFlash2 capture rows overflow"))?;
        let width = self.dflash_row_width();
        let hidden = self.config.hidden_size;
        let target = self.dflash.as_mut().expect("layers checked above");
        if target.capture_rows < rows {
            if let Some(old) = target.capture.take() {
                gpu.free_tensor(old).map_err(BundleError::Hip)?;
            }
            target.capture_rows = 0;
            let elements = rows
                .checked_mul(width)
                .ok_or_else(|| forward_error("DFlash2 capture rows overflow"))?;
            target.capture = Some(
                gpu.zeros(&[elements], DType::F32)
                    .map_err(BundleError::Hip)?,
            );
            target.capture_rows = rows;
        }
        if target.embed.is_none() {
            let ids = gpu.zeros(&[1], DType::F32).map_err(BundleError::Hip)?;
            let out = match gpu.zeros(&[hidden], DType::F32) {
                Ok(out) => out,
                Err(error) => {
                    let _ = gpu.free_tensor(ids);
                    return Err(BundleError::Hip(error));
                }
            };
            let rot = match gpu.zeros(&[hidden], DType::F32) {
                Ok(rot) => rot,
                Err(error) => {
                    let _ = gpu.free_tensor(ids);
                    let _ = gpu.free_tensor(out);
                    return Err(BundleError::Hip(error));
                }
            };
            target.embed = Some([ids, out, rot]);
        }
        Ok(())
    }

    /// The forward-side capture of a `rows`-row request when the DFlash2
    /// drafter is armed (`None` otherwise).
    pub(crate) fn dflash_layer_capture(
        &self,
        rows: usize,
    ) -> Result<Option<Qwen4LayerCapture>, BundleError> {
        let Some(target) = self.dflash.as_ref() else {
            return Ok(None);
        };
        let capture = target
            .capture
            .as_ref()
            .filter(|_| rows <= target.capture_rows)
            .ok_or_else(|| {
                forward_error(format!(
                    "DFlash2 capture holds {} rows, the forward needs {rows}",
                    target.capture_rows
                ))
            })?;
        Ok(Some(Qwen4LayerCapture {
            layers: target.layers.clone(),
            rows: capture.sub_offset(0, rows * self.dflash_row_width()),
            row: 0,
            mixed_read: self.config.profile.dflash2_mixed_read(),
        }))
    }

    /// [`Self::dflash_layer_capture`] of a lane step: `None` unless the step's
    /// store runs DFlash2 windows (`windows`: an external-verify store, read by
    /// the caller from the store it holds; the bundle's slot is empty during a
    /// lane step) and a DFlash2 request allocated the capture. AR-only lane
    /// stores never attach the capture.
    pub(crate) fn dflash_lane_capture(
        &self,
        windows: bool,
        rows: usize,
    ) -> Result<Option<Qwen4LayerCapture>, BundleError> {
        if !windows
            || self
                .dflash
                .as_ref()
                .is_none_or(|target| target.capture.is_none())
        {
            return Ok(None);
        }
        self.dflash_layer_capture(rows)
    }

    /// Append the first `rows` captured feature rows (`layers × hidden` F32
    /// each, layer-ascending) of the last capturing forward to `out`.
    pub(crate) fn read_dflash_capture(
        &self,
        gpu: &mut Gpu,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BundleError> {
        let capture = self
            .dflash
            .as_ref()
            .and_then(|target| {
                target
                    .capture
                    .as_ref()
                    .filter(|_| rows <= target.capture_rows)
            })
            .ok_or_else(|| forward_error("DFlash2 capture is not allocated"))?;
        let elements = rows * self.dflash_row_width();
        let start = out.len();
        out.resize(start + elements, 0.0);
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out[start..].as_mut_ptr() as *mut u8, elements * 4)
        };
        {
            let target = self.dflash.as_ref().expect("a capture implies its target");
            let mut prefetch = target
                .prefetch
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let queued = std::mem::take(&mut prefetch.queued_bytes);
            if let Some(buffer) = prefetch.buffer.as_mut().filter(|_| queued != 0) {
                // The copy was queued ahead of the head; the top-1 read already
                // waited past it, so this wait returns at once.
                buffer.complete(&gpu.hip).map_err(BundleError::Hip)?;
                if queued == bytes.len() {
                    bytes.copy_from_slice(&buffer.as_bytes_mut()[..queued]);
                    return gpu.take_device_wait_error().map_err(BundleError::Hip);
                }
            }
        }
        gpu.hip
            .memcpy_dtoh(bytes, &capture.sub_offset(0, elements).buf)
            .map_err(BundleError::Hip)?;
        gpu.take_device_wait_error().map_err(BundleError::Hip)
    }

    /// Ask the next verify forward of `rows` rows to queue the capture
    /// readback ahead of its head.
    pub(crate) fn arm_dflash_capture_prefetch(&self, rows: usize) {
        if let Some(target) = self.dflash.as_ref() {
            target
                .prefetch
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .armed_rows = rows;
        }
    }

    /// Withdraw [`Self::arm_dflash_capture_prefetch`].
    pub(crate) fn disarm_dflash_capture_prefetch(&self) {
        self.arm_dflash_capture_prefetch(0);
    }

    /// Queue the pinned readback of `capture` (the `rows`-row view the forward
    /// just filled) when this window armed it. Called by the forward between
    /// its body and its head, on the stream the body ran on.
    pub(crate) fn prefetch_dflash_capture(
        &self,
        gpu: &mut Gpu,
        capture: &GpuTensor,
        rows: usize,
    ) -> Result<(), BundleError> {
        let Some(target) = self.dflash.as_ref() else {
            return Ok(());
        };
        let mut prefetch = target
            .prefetch
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let bytes = rows * self.dflash_row_width() * 4;
        if prefetch.armed_rows != rows
            || gpu.graphs.capture_mode
            || gpu.replay.is_recording()
            || bytes > capture.buf.size()
        {
            return Ok(());
        }
        prefetch.armed_rows = 0;
        if prefetch
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < bytes)
        {
            // First use or growth; the old buffer drains in its Drop.
            prefetch.buffer = None;
            prefetch.buffer = Some(
                gpu.hip
                    .transfer_buffer(bytes.max(64 * 1024))
                    .map_err(BundleError::Hip)?,
            );
        }
        let buffer = prefetch.buffer.as_mut().expect("pinned capture buffer");
        buffer
            .download_async(&gpu.hip, &capture.buf, 0, bytes, gpu.active_stream.as_ref())
            .map_err(BundleError::Hip)?;
        prefetch.queued_bytes = bytes;
        Ok(())
    }

    /// The embedding table's row of `token`, as F32 (the drafter's raw
    /// noise embedding: no scale, no PLE).
    pub(crate) fn dflash_embed_row(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
    ) -> Result<Vec<f32>, BundleError> {
        let hidden = self.config.hidden_size;
        if token as usize >= self.config.vocab_size {
            return Err(forward_error(format!(
                "DFlash2 embedding token {token} is outside the vocabulary"
            )));
        }
        let [ids, out, rot] = self
            .dflash
            .as_ref()
            .and_then(|target| target.embed.as_ref())
            .ok_or_else(|| forward_error("DFlash2 embedding scratch is not allocated"))?;
        gpu.hip
            .memcpy_htod(&ids.buf, &(token as i32).to_ne_bytes())
            .map_err(BundleError::Hip)?;
        let table = self
            .weights
            .resident(&self.weights.root.embedding)
            .map_err(|error| forward_error(error.to_string()))?;
        execute_embedding(
            gpu,
            &EmbeddingOp {
                table,
                rotated: rot,
                token_ids: ids,
                output: out,
                rows: 1,
                dim: hidden,
            },
        )
        .map_err(|error| forward_error(format!("DFlash2 embedding: {error:?}")))?;
        gpu.download_f32(out).map_err(BundleError::Hip)
    }

    /// Look up `tokens` and write their raw F32 embedding rows (`[tokens.len(), hidden]`)
    /// directly into `out` on the GPU, avoiding any DtoH sync or CPU noise-block assembly.
    pub(crate) fn dflash_embed_rows_device(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        out: &GpuTensor,
    ) -> Result<(), BundleError> {
        let rows = tokens.len();
        let hidden = self.config.hidden_size;
        if rows == 0 || out.dtype != DType::F32 || out.numel() < rows * hidden {
            return Err(forward_error(format!(
                "DFlash2 batched embedding needs {rows} F32 rows of {hidden}"
            )));
        }
        for &token in tokens {
            if token as usize >= self.config.vocab_size {
                return Err(forward_error(format!(
                    "DFlash2 embedding token {token} is outside the vocabulary"
                )));
            }
        }
        let target = self
            .dflash
            .as_mut()
            .ok_or_else(|| forward_error("DFlash2 target is not armed"))?;
        let need_alloc = target
            .embed_batch
            .as_ref()
            .is_none_or(|(cap, _, _)| *cap < rows);
        if need_alloc {
            if let Some((_, old_ids, old_rot)) = target.embed_batch.take() {
                let _ = gpu.free_tensor(old_ids);
                let _ = gpu.free_tensor(old_rot);
            }
            let cap = rows.max(16);
            let ids = gpu.zeros(&[cap], DType::F32).map_err(BundleError::Hip)?;
            let rot = match gpu.zeros(&[cap * hidden], DType::F32) {
                Ok(rot) => rot,
                Err(error) => {
                    let _ = gpu.free_tensor(ids);
                    return Err(BundleError::Hip(error));
                }
            };
            target.embed_batch = Some((cap, ids, rot));
        }
        let (_, ids, rot) = target.embed_batch.as_ref().expect("allocated above");
        let mut raw_ids = [0i32; 32];
        let ids_slice: &[i32] = if rows <= raw_ids.len() {
            for (dst, &src) in raw_ids[..rows].iter_mut().zip(tokens.iter()) {
                *dst = src as i32;
            }
            &raw_ids[..rows]
        } else {
            return Err(forward_error(format!(
                "DFlash2 batched embedding rows {rows} exceeds inline cap {}",
                raw_ids.len()
            )));
        };
        let bytes =
            unsafe { std::slice::from_raw_parts(ids_slice.as_ptr() as *const u8, rows * 4) };
        gpu.hip
            .memcpy_htod_offset(&ids.buf, 0, bytes)
            .map_err(BundleError::Hip)?;
        let table = self
            .weights
            .resident(&self.weights.root.embedding)
            .map_err(|error| forward_error(error.to_string()))?;
        let out_view = out.sub_offset(0, rows * hidden);
        let rot_view = rot.sub_offset(0, rows * hidden);
        let ids_view = ids.sub_offset(0, rows);
        execute_embedding(
            gpu,
            &EmbeddingOp {
                table,
                rotated: &rot_view,
                token_ids: &ids_view,
                output: &out_view,
                rows,
                dim: hidden,
            },
        )
        .map_err(|error| forward_error(format!("DFlash2 batched embedding: {error:?}")))
    }

    /// Device buffer holding the most recently captured DFlash2 feature rows.
    pub(crate) fn dflash_capture_device_tensor(&self) -> Option<&GpuTensor> {
        self.dflash.as_ref().and_then(|t| t.capture.as_ref())
    }

    /// The target head over `rows` F32 rows of `hidden` (the draft's final
    /// rows), left on the device: a view of the spec logits, valid until the
    /// next speculative forward.
    pub(crate) fn dflash_lm_head(
        &mut self,
        gpu: &mut Gpu,
        hidden: &GpuTensor,
        rows: usize,
    ) -> Result<GpuTensor, BundleError> {
        let width = self.config.hidden_size;
        if rows == 0 || hidden.dtype != DType::F32 || hidden.numel() < rows * width {
            return Err(forward_error(format!(
                "DFlash2 head needs {rows} F32 rows of {width}"
            )));
        }
        let logits = self.spec_logits_rows(0, rows)?;
        let forward = self
            .execution
            .as_ref()
            .ok_or_else(|| forward_error("Qwen4 forward resources are not attached"))?;
        if forward.scratch.rotation.numel() < rows * width {
            return Err(forward_error("Qwen4 head rotation scratch is too small"));
        }
        let rotation = forward.scratch.rotation.sub_offset(0, rows * width);
        let lm_head = dense_ref(&self.weights, &self.weights.root.lm_head)
            .map_err(|error| forward_error(error.to_string()))?;
        // The draft rows take the gfx1151 PM row kernels like a verify forward.
        let rows_scope = std::mem::replace(&mut gpu.lane_rows_scope, true);
        let result = crate::program::execute_lm_head(
            gpu,
            &lm_head,
            &hidden.sub_offset(0, rows * width),
            &logits,
            rows,
            rows,
            Some(&rotation),
        );
        gpu.lane_rows_scope = rows_scope;
        result.map_err(|error| forward_error(format!("DFlash2 head: {error:?}")))?;
        Ok(logits)
    }

    /// Whether the ranked draft head applies to this target on this device: the typed key is not
    /// `false` (default on; `force` is the lab oracle), exact gfx1201, the Qwen4-35B-A3B head
    /// (hidden 2048, MQ6G256V2 rows of the vocabulary's width) and no open Redline recording.
    fn rank_head_applies(&self, gpu: &Gpu, force: bool) -> bool {
        use rdna_compute::rank_head::{RANK_HEAD_CANDIDATES, RANK_HEAD_HIDDEN};
        (force || rank_head_requested())
            && gpu.rank_head_enabled()
            && self.dflash.is_some()
            && self.config.profile.is_moe_35b()
            && self.config.hidden_size == RANK_HEAD_HIDDEN
            && self.config.vocab_size >= RANK_HEAD_CANDIDATES
            && dense_ref(&self.weights, &self.weights.root.lm_head).is_ok_and(|head| {
                head.dtype == DType::MQ6G256V2
                    && head.m == self.config.vocab_size
                    && head.k == RANK_HEAD_HIDDEN
            })
    }

    /// Build the ranked head's MQ2 copy once and size its scratch for `rows` draft rows.
    fn ensure_rank_head(&mut self, gpu: &mut Gpu, rows: usize) -> Result<(), BundleError> {
        use rdna_compute::rank_head::{RANK_HEAD_CANDIDATES, RANK_HEAD_ROW_WORDS};
        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        let have = self
            .dflash
            .as_ref()
            .and_then(|target| target.rank.as_ref())
            .map(|rank| rank.rows);
        if have.is_some_and(|have| have >= rows) {
            return Ok(());
        }
        let copy = match self.dflash.as_mut().and_then(|target| target.rank.take()) {
            Some(old) => {
                let [copy, cand, exact, scratch] = old.tensors();
                for stale in [cand, exact, scratch] {
                    gpu.free_tensor(stale).map_err(BundleError::Hip)?;
                }
                copy
            }
            None => {
                let head = dense_ref(&self.weights, &self.weights.root.lm_head)
                    .map_err(|error| forward_error(error.to_string()))?;
                gpu.requant_g256(head.buf, vocab, hidden, DType::MQ2G256V2)
                    .map_err(BundleError::Hip)?
            }
        };
        let alloc = |gpu: &mut Gpu, elements: usize| {
            gpu.zeros(&[elements], DType::F32).map_err(BundleError::Hip)
        };
        let mut made: Vec<GpuTensor> = Vec::with_capacity(3);
        for elements in [
            rows * RANK_HEAD_CANDIDATES,
            rows * RANK_HEAD_CANDIDATES,
            rows * RANK_HEAD_ROW_WORDS,
        ] {
            match alloc(gpu, elements) {
                Ok(tensor) => made.push(tensor),
                Err(error) => {
                    for tensor in made.into_iter().chain(std::iter::once(copy)) {
                        let _ = gpu.free_tensor(tensor);
                    }
                    return Err(error);
                }
            }
        }
        let mut made = made.into_iter();
        let (cand, exact, scratch) = (
            made.next().expect("three"),
            made.next().expect("three"),
            made.next().expect("three"),
        );
        self.dflash
            .as_mut()
            .expect("checked by rank_head_applies")
            .rank = Some(Qwen4RankHead {
            copy,
            rows,
            cand,
            exact,
            scratch,
        });
        Ok(())
    }

    /// The ranked draft head's launches over `rows` F32 rows of `hidden`: rotate, rank the
    /// vocabulary with the MQ2 copy (the approximate logits land in the spec logits rows),
    /// select the top candidates, rescore them exactly, merge to the top-`k` into `ids` / `vals`.
    fn run_rank_head(
        &mut self,
        gpu: &mut Gpu,
        hidden: &GpuTensor,
        rows: usize,
        k: usize,
        ids: &GpuTensor,
        vals: &GpuTensor,
    ) -> Result<(), BundleError> {
        let width = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        if rows == 0 || hidden.dtype != DType::F32 || hidden.numel() < rows * width {
            return Err(forward_error(format!(
                "DFlash2 ranked head needs {rows} F32 rows of {width}"
            )));
        }
        self.ensure_rank_head(gpu, rows)?;
        let approx = self.spec_logits_rows(0, rows)?;
        let forward = self
            .execution
            .as_ref()
            .ok_or_else(|| forward_error("Qwen4 forward resources are not attached"))?;
        if forward.scratch.rotation.numel() < rows * width {
            return Err(forward_error("Qwen4 head rotation scratch is too small"));
        }
        let rotation = forward.scratch.rotation.sub_offset(0, rows * width);
        let rank = self
            .dflash
            .as_ref()
            .and_then(|target| target.rank.as_ref())
            .expect("ensure_rank_head");
        let head = dense_ref(&self.weights, &self.weights.root.lm_head)
            .map_err(|error| forward_error(error.to_string()))?;
        let rows_in = hidden.sub_offset(0, rows * width);
        let hip = BundleError::Hip;
        gpu.rotate_x_mq_batched(&rows_in, &rotation, width, rows)
            .map_err(hip)?;
        // The ranking projection is the gfx12 WMMA MQ2 GEMM (each weight row dequantized once for
        // all rows); it zeroes `approx` and accumulates into it.
        gpu.rank_head_project(&rank.copy, &rotation, &approx, vocab, width, rows)
            .map_err(hip)?;
        gpu.rank_head_select(&approx, &rank.scratch, &rank.cand, vocab, rows)
            .map_err(hip)?;
        gpu.rank_head_rescore(head.buf, &rotation, &rank.cand, &rank.exact, rows)
            .map_err(hip)?;
        gpu.rank_head_topk_merge(&rank.exact, &rank.cand, ids, vals, k, rows)
            .map_err(hip)
    }

    /// [`SpecTarget::lm_head_topk_ranked_device`]: the ranked draft head, when its key is on and
    /// it applies to this target and device (`Ok(false)` otherwise, nothing enqueued).
    pub(crate) fn dflash_lm_head_topk_ranked(
        &mut self,
        gpu: &mut Gpu,
        hidden: &GpuTensor,
        rows: usize,
        k: usize,
        ids: &GpuTensor,
        vals: &GpuTensor,
    ) -> Result<bool, BundleError> {
        if !self.rank_head_applies(gpu, false)
            || self
                .dflash
                .as_ref()
                .is_some_and(|target| target.rank_unavailable)
        {
            return Ok(false);
        }
        // The copy is built on first use: a device without room for it keeps the dense head.
        if let Err(error) = self.ensure_rank_head(gpu, rows) {
            eprintln!("[dflash2] ranked head unavailable, keeping the dense head: {error}");
            if let Some(target) = self.dflash.as_mut() {
                target.rank_unavailable = true;
            }
            return Ok(false);
        }
        self.run_rank_head(gpu, hidden, rows, k, ids, vals)?;
        Ok(true)
    }

    /// Lab oracle: run the ranked head and the dense head over the same `rows` draft rows
    /// (`hidden`, F32) and hand back everything either produced ([`RankHeadProbe`]). Ignores the
    /// typed key; `Ok(None)` where the ranked head does not apply (not exact gfx1201, not the
    /// 35B MQ6 head). Leaves the spec logits rows holding the dense logits.
    pub fn dflash_rank_head_probe(
        &mut self,
        gpu: &mut Gpu,
        hidden: &GpuTensor,
        rows: usize,
        k: usize,
    ) -> Result<Option<RankHeadProbe>, BundleError> {
        use rdna_compute::rank_head::RANK_HEAD_CANDIDATES;
        if !self.rank_head_applies(gpu, true) || !(1..=16).contains(&k) {
            return Ok(None);
        }
        let vocab = self.config.vocab_size;
        let hip = BundleError::Hip;
        let ids = gpu.zeros(&[rows * k], DType::F32).map_err(hip)?;
        let vals = gpu.zeros(&[rows * k], DType::F32).map_err(hip)?;
        let dense_ids = gpu.zeros(&[rows * k], DType::F32).map_err(hip)?;
        let dense_vals = gpu.zeros(&[rows * k], DType::F32).map_err(hip)?;
        let probe = (|| -> Result<RankHeadProbe, BundleError> {
            self.run_rank_head(gpu, hidden, rows, k, &ids, &vals)?;
            let approx = gpu
                .download_f32(&self.spec_logits_rows(0, rows)?)
                .map_err(hip)?;
            let rank = self
                .dflash
                .as_ref()
                .and_then(|target| target.rank.as_ref())
                .expect("run_rank_head");
            let n = rows * RANK_HEAD_CANDIDATES;
            let cand = gpu
                .download_f32(&rank.cand.sub_offset(0, n))
                .map_err(hip)?
                .into_iter()
                .map(|word| word.to_bits() as i32)
                .collect();
            let exact = gpu
                .download_f32(&rank.exact.sub_offset(0, n))
                .map_err(hip)?;
            let as_ids = |words: Vec<f32>| -> Vec<i32> {
                words.into_iter().map(|w| w.to_bits() as i32).collect()
            };
            let ranked_ids = as_ids(gpu.download_f32(&ids).map_err(hip)?);
            let ranked_vals = gpu.download_f32(&vals).map_err(hip)?;
            let dense_logits = self.dflash_lm_head(gpu, hidden, rows)?;
            let dense = gpu.download_f32(&dense_logits).map_err(hip)?;
            gpu.topk_values_batched_f32(&dense_logits, &dense_ids, &dense_vals, vocab, k, rows)
                .map_err(hip)?;
            Ok(RankHeadProbe {
                rows,
                vocab,
                k,
                candidates: RANK_HEAD_CANDIDATES,
                approx,
                dense,
                cand,
                exact,
                ranked_ids,
                ranked_vals,
                dense_ids: as_ids(gpu.download_f32(&dense_ids).map_err(hip)?),
                dense_vals: gpu.download_f32(&dense_vals).map_err(hip)?,
            })
        })();
        for tensor in [ids, vals, dense_ids, dense_vals] {
            let _ = gpu.free_tensor(tensor);
        }
        probe.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::validate_dflash_target_layers;

    #[test]
    fn mixed_read_rejects_last_trunk_layer_and_allows_35b_layers() {
        // Qwen4-35B-A3B: 40 trunk layers, 1-based ple_layer_ids = [1] -> ple_layer = Some(0).
        assert!(validate_dflash_target_layers(&[19, 23, 27, 31, 35], 40, Some(0), true).is_ok());
        assert!(validate_dflash_target_layers(&[38], 40, Some(0), true).is_ok());
        assert!(validate_dflash_target_layers(&[39], 40, Some(0), true).is_err());
        // Stream-mean capture (Flash-Next) allows the last trunk layer.
        assert!(validate_dflash_target_layers(&[39], 40, None, false).is_ok());
        assert!(validate_dflash_target_layers(&[40], 40, None, false).is_err());
        // Both modes reject layer right before PLE, non-ascending, and > 8 layers.
        assert!(validate_dflash_target_layers(&[14], 40, Some(15), true).is_err());
        assert!(validate_dflash_target_layers(&[14], 40, Some(15), false).is_err());
        assert!(validate_dflash_target_layers(&[23, 23], 40, None, true).is_err());
        assert!(
            validate_dflash_target_layers(&[0, 1, 2, 3, 4, 5, 6, 7, 8], 40, None, true).is_err()
        );
    }
}
