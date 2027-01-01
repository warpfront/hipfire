// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared multimodal contracts and CPU vision building blocks.
//!
//! Model-family-agnostic types for the G12 vision engine seam:
//!
//! - [`ImageSource`], [`ImagePayload`], [`ImageFingerprint`] — unified image
//!   decoding, size caps, header-only dimension probing, and SHA-256 identity.
//! - [`smart_resize`], [`normalize_chw`], [`composite_rgba_on_white`],
//!   [`extract_spatial_merge_patches`] — shared preprocessing math.
//! - [`ImageSpan`], [`MropePositions`], [`MropeSchedule`], [`EmbedSplicePlan`],
//!   [`RowCopy`] — pure value-typed 3D M-RoPE and visual row splice geometry
//!   (no thread-local state).
//! - [`MediaIdentity`] / [`MediaSlot`] — content-addressed prefix-cache and
//!   lane-record isolation, plus multi-turn skip-encode planning.
//! - [`VisionPlaceholderSpec`] / [`expand_placeholders`] — declarative framed
//!   and tiled placeholder token expansion.
//! - [`VisionEncoder`] and [`PrefillMedia`] — the trait and payload crossing
//!   between `hipfire-generate::engine::vision` and `MeshFamily`.

use crate::tokenizer::Tokenizer;
use base64::Engine as _;
pub use hipfire_dispatch::vision::RowCopy;
use rdna_compute::{Gpu, GpuTensor};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::Path;

// ─── Image payload decode & fingerprint ─────────────────────────────────────

/// Default encoded payload cap (40 MiB, matching the daemon wire guard).
pub const MAX_BASE64_ENCODED_LEN: usize = 40 * 1024 * 1024;

/// Default raw file byte cap (32 MiB) enforced before reading an image from disk.
pub const MAX_IMAGE_FILE_BYTES: usize = 32 * 1024 * 1024;

/// Unified image source passed into the vision engine seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSource<'a> {
    Path(&'a str),
    Base64(&'a str),
    DataUrl(&'a str),
}

/// Content-addressed SHA-256 digest of an image's encoded payload bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ImageFingerprint(pub [u8; 32]);

impl ImageFingerprint {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let digest = Sha256::digest(bytes);
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Self(out)
    }

    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.0 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

impl fmt::Debug for ImageFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ImageFingerprint({})", &self.to_hex()[..16])
    }
}

impl fmt::Display for ImageFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Strip an optional `data:<mime>;base64,` URL prefix from a base64 payload.
///
/// Returns an error if the string begins with `data:` but has no `,` separator.
pub fn strip_data_url_prefix(raw: &str) -> Result<&str, String> {
    match raw.strip_prefix("data:") {
        Some(rest) => rest
            .split_once(',')
            .map(|(_, after)| after)
            .ok_or_else(|| "malformed data URL: missing ',' separator".to_string()),
        None => Ok(raw),
    }
}

/// Decoded image bytes paired with header-probed dimensions and SHA-256 identity.
///
/// Pixels are NOT decoded until an encoder actually encodes the image, so
/// multi-turn cache hits skip both pixel decode and GPU vision work.
#[derive(Debug, Clone)]
pub struct ImagePayload {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub fingerprint: ImageFingerprint,
}

impl ImagePayload {
    /// Decode an [`ImageSource`] with an encoded-length cap, probe its header
    /// dimensions through [`crate::imagedec::probe_dimensions`], and compute its
    /// SHA-256 [`ImageFingerprint`].
    pub fn decode(source: &ImageSource<'_>, max_encoded_bytes: usize) -> Result<Self, String> {
        let bytes = match *source {
            ImageSource::Path(path) => {
                let p = Path::new(path);
                let meta = std::fs::metadata(p)
                    .map_err(|e| format!("failed to open image {}: {e}", p.display()))?;
                if meta.len() > max_encoded_bytes as u64 {
                    return Err(format!(
                        "image file exceeds maximum size ({max_encoded_bytes} bytes)"
                    ));
                }
                std::fs::read(p)
                    .map_err(|e| format!("failed to open image {}: {e}", p.display()))?
            }
            ImageSource::Base64(b64) => {
                if b64.len() > max_encoded_bytes {
                    return Err(format!(
                        "image payload exceeds maximum encoded size ({max_encoded_bytes} bytes)"
                    ));
                }
                let raw_b64 = strip_data_url_prefix(b64)?;
                base64::engine::general_purpose::STANDARD
                    .decode(raw_b64)
                    .map_err(|e| format!("base64 decode failed: {e}"))?
            }
            ImageSource::DataUrl(url) => {
                if url.len() > max_encoded_bytes {
                    return Err(format!(
                        "image payload exceeds maximum encoded size ({max_encoded_bytes} bytes)"
                    ));
                }
                if !url.starts_with("data:") {
                    return Err("malformed data URL: missing 'data:' prefix".to_string());
                }
                let raw_b64 = strip_data_url_prefix(url)?;
                base64::engine::general_purpose::STANDARD
                    .decode(raw_b64)
                    .map_err(|e| format!("base64 decode failed: {e}"))?
            }
        };
        Self::from_bytes(bytes)
    }

    /// Construct from already-decoded image file bytes (PNG/JPEG), probing
    /// dimensions from the header only.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let (width, height) = crate::imagedec::probe_dimensions(&bytes)?;
        let fingerprint = ImageFingerprint::from_bytes(&bytes);
        Ok(Self {
            bytes,
            width,
            height,
            fingerprint,
        })
    }
}

// ─── Shared preprocessing helpers ───────────────────────────────────────────

/// Parameters for [`smart_resize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmartResizeParams {
    /// Grid alignment factor (`patch_size * spatial_merge_size`).
    pub factor: usize,
    /// Lower bound on resized total pixels (`h * w`).
    pub min_pixels: usize,
    /// Upper bound on resized total pixels (`h * w`).
    pub max_pixels: usize,
    /// Optional aspect ratio ceiling (`max(h, w) / min(h, w) <= ceiling`).
    pub max_aspect_ratio: Option<f64>,
}

/// Parameterized HF/Qwen2-VL/dots-ocr `smart_resize`.
///
/// Rounds `(orig_h, orig_w)` to multiples of `params.factor` while keeping
/// `h * w` within `[params.min_pixels, params.max_pixels]` and preserving aspect
/// ratio as closely as rounding permits.
pub fn smart_resize(
    orig_h: usize,
    orig_w: usize,
    params: &SmartResizeParams,
) -> Result<(usize, usize), String> {
    smart_resize_impl(orig_h, orig_w, params, true)
}

/// LFM3-VL resize order: keep rounded dimensions after the minimum-pixel step,
/// even when that rounding puts the result above the maximum-pixel target.
pub fn smart_resize_lfm3_vl(
    orig_h: usize,
    orig_w: usize,
    params: &SmartResizeParams,
) -> Result<(usize, usize), String> {
    smart_resize_impl(orig_h, orig_w, params, false)
}

fn smart_resize_impl(
    orig_h: usize,
    orig_w: usize,
    params: &SmartResizeParams,
    rescale_min_overshoot: bool,
) -> Result<(usize, usize), String> {
    if params.factor == 0 {
        return Err("smart_resize: factor must be positive".to_string());
    }
    if orig_h == 0 || orig_w == 0 {
        return Err(format!(
            "smart_resize: zero-dimension input image ({orig_h}x{orig_w})"
        ));
    }
    if let Some(max_ratio) = params.max_aspect_ratio {
        let max_dim = orig_h.max(orig_w) as f64;
        let min_dim = orig_h.min(orig_w) as f64;
        let ratio = max_dim / min_dim;
        if ratio > max_ratio {
            return Err(format!(
                "smart_resize: aspect ratio {ratio:.1} exceeds {max_ratio} (input {orig_h}x{orig_w})"
            ));
        }
    }

    let factor = params.factor;
    let factor_f = factor as f64;
    let h = orig_h as f64;
    let w = orig_w as f64;

    let h_round = ((h / factor_f).round() as usize) * factor;
    let w_round = ((w / factor_f).round() as usize) * factor;
    let hround_wround = (h_round as u64) * (w_round as u64);

    let (h_out, w_out) = if hround_wround > params.max_pixels as u64 {
        let beta = (h * w / params.max_pixels as f64).sqrt();
        let h_scaled = factor.max(((h / beta / factor_f).floor() as usize) * factor);
        let w_scaled = factor.max(((w / beta / factor_f).floor() as usize) * factor);
        (h_scaled, w_scaled)
    } else if hround_wround < params.min_pixels as u64 {
        let beta = (params.min_pixels as f64 / (h * w)).sqrt();
        let h_scaled = factor.max(((h * beta / factor_f).ceil() as usize) * factor);
        let w_scaled = factor.max(((w * beta / factor_f).ceil() as usize) * factor);
        let hs_ws = (h_scaled as u64) * (w_scaled as u64);
        if hs_ws > params.max_pixels as u64 && rescale_min_overshoot {
            let beta = (hs_ws as f64 / params.max_pixels as f64).sqrt();
            let h_re = factor.max(((h_scaled as f64 / beta / factor_f).floor() as usize) * factor);
            let w_re = factor.max(((w_scaled as f64 / beta / factor_f).floor() as usize) * factor);
            (h_re, w_re)
        } else {
            (h_scaled, w_scaled)
        }
    } else {
        (h_round, w_round)
    };

    if h_out == 0 || w_out == 0 {
        return Err(format!(
            "smart_resize: produced zero dimension ({h_out}x{w_out}) from {orig_h}x{orig_w}"
        ));
    }
    Ok((h_out, w_out))
}

/// Composite an RGBA image onto a white background (`rgb = c * a/255 + 255 * (1 - a/255)`).
pub fn composite_rgba_on_white(rgba: &image::RgbaImage) -> image::RgbImage {
    let mut out = image::RgbImage::new(rgba.width(), rgba.height());
    for (x, y, pix) in rgba.enumerate_pixels() {
        let a = pix[3] as u32;
        let inv_a = 255 - a;
        let blend = |c: u8| ((c as u32 * a + 255 * inv_a) / 255) as u8;
        out.put_pixel(
            x,
            y,
            image::Rgb([blend(pix[0]), blend(pix[1]), blend(pix[2])]),
        );
    }
    out
}

/// Convert any [`image::DynamicImage`] to [`image::RgbImage`], compositing
/// alpha-bearing formats (`Rgba8`, `LumaA8`) onto white.
pub fn dynamic_to_rgb_on_white(img: &image::DynamicImage) -> image::RgbImage {
    match img {
        image::DynamicImage::ImageRgba8(rgba) => composite_rgba_on_white(rgba),
        image::DynamicImage::ImageLumaA8(la) => {
            composite_rgba_on_white(&image::DynamicImage::ImageLumaA8(la.clone()).to_rgba8())
        }
        other => other.to_rgb8(),
    }
}

/// Normalize a tightly-packed HWC RGB8 buffer `[h * w * 3]` into CHW F32 `[3 * h * w]`:
/// `out[c, y, x] = (rgb[y, x, c] / 255.0 - mean[c]) / std[c]`.
pub fn normalize_chw(rgb: &[u8], h: usize, w: usize, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    assert_eq!(
        rgb.len(),
        h * w * 3,
        "normalize_chw: expected H*W*3={} bytes, got {}",
        h * w * 3,
        rgb.len()
    );
    let plane = h * w;
    let mut out = vec![0.0f32; 3 * plane];
    let inv_255 = 1.0f32 / 255.0;
    for y in 0..h {
        for x in 0..w {
            let src = (y * w + x) * 3;
            let dst = y * w + x;
            for c in 0..3 {
                let v = rgb[src + c] as f32 * inv_255;
                out[c * plane + dst] = (v - mean[c]) / std[c];
            }
        }
    }
    out
}

/// Extract patches from a CHW F32 image in `spatial_merge_size × spatial_merge_size`
/// grouped block-major order (`(outer_y, outer_x, inner_y, inner_x)`), matching
/// HuggingFace `Qwen2VLImageProcessor` / dots.ocr `transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)`.
///
/// Within each patch, elements are laid out `(channel, temporal, dy, dx)`.
/// When `temporal_patch_size > 1`, the single frame is duplicated across `t`.
pub fn extract_spatial_merge_patches(
    chw: &[f32],
    h: usize,
    w: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
) -> Vec<f32> {
    assert!(patch_size > 0 && spatial_merge_size > 0 && temporal_patch_size > 0);
    assert_eq!(
        chw.len(),
        3 * h * w,
        "extract_spatial_merge_patches: expected 3*{h}*{w}={} elements, got {}",
        3 * h * w,
        chw.len()
    );
    assert_eq!(
        h % patch_size,
        0,
        "h={h} not divisible by patch_size={patch_size}"
    );
    assert_eq!(
        w % patch_size,
        0,
        "w={w} not divisible by patch_size={patch_size}"
    );
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    assert_eq!(
        grid_h % spatial_merge_size,
        0,
        "grid_h={grid_h} not divisible by spatial_merge_size={spatial_merge_size}"
    );
    assert_eq!(
        grid_w % spatial_merge_size,
        0,
        "grid_w={grid_w} not divisible by spatial_merge_size={spatial_merge_size}"
    );

    let outer_h = grid_h / spatial_merge_size;
    let outer_w = grid_w / spatial_merge_size;
    let n_patches = grid_h * grid_w;
    let patch_elems = 3 * temporal_patch_size * patch_size * patch_size;
    let mut out = vec![0.0f32; n_patches * patch_elems];

    let mut patch_idx = 0;
    for oy in 0..outer_h {
        for ox in 0..outer_w {
            for sy in 0..spatial_merge_size {
                for sx in 0..spatial_merge_size {
                    let py = oy * spatial_merge_size + sy;
                    let px = ox * spatial_merge_size + sx;
                    let base = patch_idx * patch_elems;
                    let mut k = 0;
                    for c in 0..3 {
                        for _t in 0..temporal_patch_size {
                            for dy in 0..patch_size {
                                for dx in 0..patch_size {
                                    let y = py * patch_size + dy;
                                    let x = px * patch_size + dx;
                                    out[base + k] = chw[c * h * w + y * w + x];
                                    k += 1;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }
    out
}

// ─── M-RoPE and splice geometry (pure value types, no thread-local) ─────────

/// Default `mrope_section` for the Qwen3.5 / Qwen4 family: 11 T + 11 H + 10 W = 32.
pub const DEFAULT_MROPE_SECTION: [usize; 3] = [11, 11, 10];

/// One contiguous run of visual tokens in a prompt with its pre-merge grid size
/// (for 3D M-RoPE position construction).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    /// Index of the first visual token.
    pub start: usize,
    /// Visual token count, post-merge (`(grid_h / merge) * (grid_w / merge)`).
    pub len: usize,
    /// Pre-merge grid height.
    pub grid_h: usize,
    /// Pre-merge grid width.
    pub grid_w: usize,
}

/// 3D M-RoPE coordinates and trailing decode offset for a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropePositions {
    /// Per-token `(t, h, w)`.
    pub positions: Vec<[i32; 3]>,
    /// `positions.max() + 1 - n_tokens`. Added to the running KV slot during decode.
    pub rope_delta: i32,
}

/// Which position axis frequency index `d` reads: `0 = T`, `1 = H`, `2 = W`.
pub fn mrope_axis_for_freq(d: usize, section: [usize; 3]) -> usize {
    match d % 3 {
        1 if d < 3 * section[1] => 1,
        2 if d < 3 * section[2] => 2,
        _ => 0,
    }
}

/// Build per-token `(t, h, w)` positions for a prompt containing `spans`
/// image runs. `spans` must be sorted by `start` and non-overlapping.
pub fn build_mrope_positions(
    n_tokens: usize,
    spans: &[ImageSpan],
    spatial_merge_size: usize,
) -> MropePositions {
    assert!(
        spatial_merge_size > 0,
        "spatial_merge_size must be positive"
    );
    let mut positions = Vec::with_capacity(n_tokens);
    let mut cursor: i32 = 0;
    let mut tok = 0usize;

    for span in spans {
        debug_assert!(span.start >= tok, "image spans must be sorted and disjoint");
        while tok < span.start && tok < n_tokens {
            positions.push([cursor; 3]);
            cursor += 1;
            tok += 1;
        }
        let lh = span.grid_h / spatial_merge_size;
        let lw = span.grid_w / spatial_merge_size;
        for hh in 0..lh {
            for ww in 0..lw {
                positions.push([cursor, cursor + hh as i32, cursor + ww as i32]);
            }
        }
        tok += lh * lw;
        cursor += (span.grid_h.max(span.grid_w) / spatial_merge_size) as i32;
    }

    while tok < n_tokens {
        positions.push([cursor; 3]);
        cursor += 1;
        tok += 1;
    }

    let max_pos = positions
        .iter()
        .flat_map(|p| p.iter().copied())
        .max()
        .unwrap_or(0);
    let rope_delta = max_pos + 1 - n_tokens as i32;

    MropePositions {
        positions,
        rope_delta,
    }
}

/// Absolute 3D M-RoPE schedule attached to an [`EmbedSplicePlan`] for prompts
/// starting at KV slot `base`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropeSchedule {
    /// Absolute KV slot where `positions[0]` sits.
    pub base: usize,
    /// Per-token `(t, h, w)` relative to `base` (already shifted by `base`).
    pub positions: Vec<[i32; 3]>,
    /// Offset added to `kv_pos` for decode tokens beyond the prompt.
    pub rope_delta: i32,
    /// Interleaved axis section `[T, H, W]`.
    pub section: [usize; 3],
}

impl MropeSchedule {
    /// Build a schedule starting at KV slot `base` from prompt-relative [`MropePositions`].
    pub fn from_positions(base: usize, mrope: MropePositions, section: [usize; 3]) -> Self {
        let base_i32 = base as i32;
        let positions = if base == 0 {
            mrope.positions
        } else {
            mrope
                .positions
                .into_iter()
                .map(|[t, h, w]| [t + base_i32, h + base_i32, w + base_i32])
                .collect()
        };
        Self {
            base,
            positions,
            rope_delta: mrope.rope_delta,
            section,
        }
    }

    /// Absolute `(t, h, w)` coordinate for KV slot `slot`.
    pub fn pos3(&self, slot: usize) -> [i32; 3] {
        if let Some(rel) = slot.checked_sub(self.base) {
            if let Some(&p) = self.positions.get(rel) {
                return p;
            }
            return [slot as i32 + self.rope_delta; 3];
        }
        [slot as i32; 3]
    }

    /// 1D effective RoPE position for a decode row at `kv_pos` (`kv_pos + rope_delta`).
    pub fn decode_rope_pos(&self, kv_pos: usize) -> usize {
        (kv_pos as isize + self.rope_delta as isize).max(0) as usize
    }
}

/// One contiguous run of visual embedding rows to splice into absolute KV slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceSpan {
    /// Absolute KV slot of the first row in the run.
    pub slot_start: usize,
    /// Number of rows in the run.
    pub len: usize,
    /// First row index inside the packed `visual_embeds` device tensor.
    pub emb_row_start: usize,
}

/// Scan `prompt_tokens` (starting at KV slot `prompt_start`) for contiguous runs
/// of `image_pad_id`, assigning `emb_row_start` sequentially up to `n_visual`.
pub fn image_splice_spans(
    prompt_tokens: &[u32],
    image_pad_id: u32,
    prompt_start: usize,
    n_visual: usize,
) -> Vec<SpliceSpan> {
    let mut spans = Vec::new();
    let mut used = 0usize;
    let mut i = 0usize;
    while i < prompt_tokens.len() && used < n_visual {
        if prompt_tokens[i] != image_pad_id {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < prompt_tokens.len()
            && prompt_tokens[i] == image_pad_id
            && used + (i - run_start) < n_visual
        {
            i += 1;
        }
        let len = i - run_start;
        spans.push(SpliceSpan {
            slot_start: prompt_start + run_start,
            len,
            emb_row_start: used,
        });
        used += len;
    }
    spans
}

/// Pure value-typed geometry of one multimodal prefill: where visual embeddings
/// splice into prompt chunks and optional 3D M-RoPE coordinates.
///
/// Replaces thread-local `VlPlan` scopes. Passed explicitly inside
/// [`PrefillMedia`] through `MeshFamily::begin_multimodal_prompt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedSplicePlan {
    spans: Vec<SpliceSpan>,
    prompt_start: usize,
    prompt_len: usize,
    mrope: Option<MropeSchedule>,
}

impl EmbedSplicePlan {
    pub fn new(
        spans: Vec<SpliceSpan>,
        prompt_start: usize,
        prompt_len: usize,
        mrope: Option<MropeSchedule>,
    ) -> Result<Self, String> {
        let prompt_end = prompt_start
            .checked_add(prompt_len)
            .ok_or("vision splice plan: prompt range overflows")?;
        let mut prev_end = prompt_start;
        for s in &spans {
            let end = s
                .slot_start
                .checked_add(s.len)
                .ok_or("vision splice plan: span overflows")?;
            if s.len == 0 || s.slot_start < prev_end || end > prompt_end {
                return Err(format!(
                    "vision splice plan: span [{}, {end}) is empty, overlaps a previous span, or leaves [{prompt_start}, {prompt_end})",
                    s.slot_start
                ));
            }
            prev_end = end;
        }
        if let Some(mc) = mrope.as_ref() {
            if mc.base != prompt_start {
                return Err(format!(
                    "vision splice plan: mrope base {} != prompt start {prompt_start}",
                    mc.base
                ));
            }
        }
        Ok(Self {
            spans,
            prompt_start,
            prompt_len,
            mrope,
        })
    }

    pub fn empty(prompt_start: usize, prompt_len: usize) -> Self {
        Self {
            spans: Vec::new(),
            prompt_start,
            prompt_len,
            mrope: None,
        }
    }

    pub fn spans(&self) -> &[SpliceSpan] {
        &self.spans
    }

    /// Total visual embedding rows addressed by the plan (`max(emb_row_start + len)`).
    pub fn embed_rows_needed(&self) -> usize {
        self.spans
            .iter()
            .map(|s| s.emb_row_start + s.len)
            .max()
            .unwrap_or(0)
    }

    pub fn prompt_start(&self) -> usize {
        self.prompt_start
    }

    pub fn prompt_end(&self) -> usize {
        self.prompt_start + self.prompt_len
    }

    pub fn in_prompt(&self, start: usize, n: usize) -> bool {
        n > 0 && start < self.prompt_end() && start.saturating_add(n) > self.prompt_start
    }

    /// Chunk-local [`RowCopy`] list for rows `[start, start + n)`.
    pub fn splice_ranges(&self, start: usize, n: usize) -> Vec<RowCopy> {
        let end = start.saturating_add(n);
        let mut out = Vec::new();
        for s in &self.spans {
            let lo = start.max(s.slot_start);
            let hi = end.min(s.slot_start + s.len);
            if lo < hi {
                out.push(RowCopy {
                    dst_row: lo - start,
                    emb_row: s.emb_row_start + (lo - s.slot_start),
                    rows: hi - lo,
                });
            }
        }
        out
    }

    pub fn splices(&self, start: usize, n: usize) -> bool {
        let end = start.saturating_add(n);
        self.spans
            .iter()
            .any(|s| start.max(s.slot_start) < end.min(s.slot_start + s.len))
    }

    pub fn needs_rope(&self, start: usize, n: usize) -> bool {
        self.mrope.is_some() && self.in_prompt(start, n)
    }

    pub fn overlaps(&self, start: usize, n: usize) -> bool {
        self.splices(start, n) || self.needs_rope(start, n)
    }

    pub fn pos3_rows(&self, start: usize, n: usize) -> Vec<[i32; 3]> {
        let mc = self.mrope.as_ref();
        (start..start + n)
            .map(|p| match mc {
                Some(mc) => mc.pos3(p),
                None => [p as i32; 3],
            })
            .collect()
    }

    pub fn section(&self) -> Option<[usize; 3]> {
        self.mrope.as_ref().map(|m| m.section)
    }

    pub fn mrope(&self) -> Option<&MropeSchedule> {
        self.mrope.as_ref()
    }
}

// ─── Media identity for cache & lane isolation ──────────────────────────────

/// One image's content-addressed position inside a rendered prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediaSlot {
    pub fingerprint: ImageFingerprint,
    /// First token index of this image's visual placeholders in the prompt.
    pub slot_start: usize,
    /// Total token span covered by this image (all pad rows and any internal markers).
    pub len: usize,
}

/// Ordered content-addressed media identity of a prompt or cached conversation.
///
/// Prevents prefix-cache or lane-record aliasing between distinct images that
/// share identical `<|imgpad|>` placeholder token IDs, and identifies which
/// images are already resident in KV on multi-turn continuations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct MediaIdentity {
    pub slots: Vec<MediaSlot>,
}

impl MediaIdentity {
    pub fn empty() -> Self {
        Self { slots: Vec::new() }
    }

    pub fn new(slots: Vec<MediaSlot>) -> Self {
        Self { slots }
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn slots(&self) -> &[MediaSlot] {
        &self.slots
    }

    /// True iff `self` and `other` have identical media slots across `[0, prefix_len)`.
    ///
    /// Every slot in either identity that starts before `prefix_len` must appear
    /// at the exact same `(fingerprint, slot_start, len)` in both identities.
    pub fn prefix_matches(&self, other: &MediaIdentity, prefix_len: usize) -> bool {
        let a: Vec<&MediaSlot> = self
            .slots
            .iter()
            .filter(|s| s.slot_start < prefix_len)
            .collect();
        let b: Vec<&MediaSlot> = other
            .slots
            .iter()
            .filter(|s| s.slot_start < prefix_len)
            .collect();
        a == b
    }

    /// Largest prefix length `<= token_lcp` where `self.prefix_matches(other, p)` holds.
    ///
    /// Clamps at the start of the earliest slot that differs between `self` and `other`.
    pub fn max_matching_prefix(&self, other: &MediaIdentity, token_lcp: usize) -> usize {
        let mut limit = token_lcp;
        let max_slots = self.slots.len().max(other.slots.len());
        for i in 0..max_slots {
            match (self.slots.get(i), other.slots.get(i)) {
                (Some(a), Some(b)) if a == b => continue,
                (Some(a), Some(b)) => {
                    limit = limit.min(a.slot_start.min(b.slot_start));
                    break;
                }
                (Some(a), None) => {
                    limit = limit.min(a.slot_start);
                    break;
                }
                (None, Some(b)) => {
                    limit = limit.min(b.slot_start);
                    break;
                }
                (None, None) => break,
            }
        }
        limit
    }

    /// True iff at least one non-empty media slot lies wholly inside `[0, prefix_len)`.
    pub fn has_covered_slot(&self, prefix_len: usize) -> bool {
        self.slots
            .iter()
            .any(|s| s.len > 0 && s.slot_start.saturating_add(s.len) <= prefix_len)
    }

    /// Indices of images in `self` that are NOT fully covered by a cached
    /// prefix of `reuse_len` tokens and therefore must still be encoded.
    pub fn unencoded_indices(&self, reuse_len: usize) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                let end = s.slot_start.saturating_add(s.len);
                (end > reuse_len).then_some(idx)
            })
            .collect()
    }

    /// Truncate media identity to slots that end at or before `kept_tokens`
    /// (used when a live prefix rewinds or commits a prefix).
    pub fn truncate_to(&self, kept_tokens: usize) -> Self {
        Self {
            slots: self
                .slots
                .iter()
                .copied()
                .filter(|s| s.slot_start.saturating_add(s.len) <= kept_tokens)
                .collect(),
        }
    }

    /// `tokens` with every position of each media slot replaced by an id
    /// derived from the slot's fingerprint and offset, for caches keyed by token
    /// ids alone. Derived ids have the high bit set, so they never equal a
    /// vocabulary id, and distinct images behind identical placeholders differ.
    pub fn key_tokens<'a>(&self, tokens: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        if self.slots.iter().all(|s| s.slot_start >= tokens.len()) {
            return std::borrow::Cow::Borrowed(tokens);
        }
        let mut keyed = tokens.to_vec();
        for s in &self.slots {
            let fp = &s.fingerprint.0;
            let seed = u32::from_le_bytes([fp[0], fp[1], fp[2], fp[3]]);
            let end = s.slot_start.saturating_add(s.len).min(keyed.len());
            for (i, t) in keyed.iter_mut().enumerate().take(end).skip(s.slot_start) {
                let offset = (i - s.slot_start) as u32;
                *t = 0x8000_0000 | ((seed ^ offset.wrapping_mul(0x9E37_79B9)) & 0x7FFF_FFFF);
            }
        }
        std::borrow::Cow::Owned(keyed)
    }
}

// ─── Declarative placeholder expansion ──────────────────────────────────────

/// Tiled sub-image layout for models such as LFM2-VL (`<|img_row_r_col_c|>` +
/// optional `<|img_thumbnail|>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledGeometry {
    pub tile_rows: usize,
    pub tile_cols: usize,
    pub tokens_per_tile: usize,
    /// Number of thumbnail visual tokens (0 when no thumbnail is emitted).
    pub thumbnail_tokens: usize,
}

/// Probed visual geometry of one image (CPU-only, before GPU encoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGeometry {
    /// Post-merge visual token count emitted by the vision encoder.
    pub n_visual_tokens: usize,
    /// Pre-merge patch grid height.
    pub grid_h: usize,
    /// Pre-merge patch grid width.
    pub grid_w: usize,
    /// Optional tiled marker breakdown (used with [`VisionPlaceholderSpec::Tiled`]).
    pub tiles: Option<TiledGeometry>,
}

/// Declarative specification of how each image slot expands into prompt tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionPlaceholderSpec {
    /// Framed single-span markers, e.g.
    /// `<|vision_start|><|image_pad|>...<|vision_end|>` or
    /// `<|img|><|imgpad|>...<|endofimg|>`.
    Framed {
        start_token: Option<u32>,
        pad_token: u32,
        end_token: Option<u32>,
    },
    /// Tiled markers, e.g. LFM2-VL:
    /// `<|image_start|>(<|img_row_R_col_C|><pad>...)...(<|img_thumbnail|><pad>...)?<|image_end|>`.
    Tiled {
        image_start: u32,
        image_end: u32,
        pad_token: u32,
        thumbnail_marker: Option<u32>,
    },
}

/// Output of [`expand_placeholders`]: final prompt tokens, per-span splice
/// geometry, and content-addressed [`MediaIdentity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedPrompt {
    pub tokens: Vec<u32>,
    /// Contiguous visual-pad spans across all images (with `emb_row_start`
    /// indexing across all images' concatenated visual tokens).
    pub splice_spans: Vec<SpliceSpan>,
    /// Per-image `ImageSpan` entries (for M-RoPE construction).
    pub image_spans: Vec<ImageSpan>,
    /// Per-image content-addressed media identity.
    pub media: MediaIdentity,
    /// For each image `i`, the range of `splice_spans` belonging to image `i`.
    pub image_span_ranges: Vec<std::ops::Range<usize>>,
}

/// Expand every occurrence of `slot_token` in `template_tokens` according to
/// `spec`, `geometries`, and `fingerprints`.
///
/// `resolve_tile_marker(row, col)` is invoked only for [`VisionPlaceholderSpec::Tiled`]
/// when `geometry.tiles` is `Some` and multi-tile (`tile_rows * tile_cols > 1` or
/// `tokens_per_tile > 0` with tile headers).
pub fn expand_placeholders<F>(
    template_tokens: &[u32],
    slot_token: u32,
    spec: &VisionPlaceholderSpec,
    geometries: &[VisionGeometry],
    fingerprints: &[ImageFingerprint],
    mut resolve_tile_marker: F,
) -> Result<ExpandedPrompt, String>
where
    F: FnMut(usize, usize) -> Result<u32, String>,
{
    if geometries.len() != fingerprints.len() {
        return Err(format!(
            "expand_placeholders: {} geometries != {} fingerprints",
            geometries.len(),
            fingerprints.len()
        ));
    }
    let slot_count = template_tokens.iter().filter(|&&t| t == slot_token).count();
    if slot_count != geometries.len() {
        return Err(format!(
            "expand_placeholders: prompt has {slot_count} image slots but {} images were supplied",
            geometries.len()
        ));
    }

    let extra_tokens: usize = geometries.iter().map(|g| g.n_visual_tokens + 8).sum();
    let mut tokens = Vec::with_capacity(template_tokens.len() + extra_tokens);
    let mut splice_spans = Vec::new();
    let mut image_spans = Vec::new();
    let mut media_slots = Vec::with_capacity(geometries.len());
    let mut image_span_ranges = Vec::with_capacity(geometries.len());
    let mut img_idx = 0usize;
    let mut emb_cursor = 0usize;

    for &tok in template_tokens {
        if tok != slot_token {
            tokens.push(tok);
            continue;
        }
        let geom = geometries[img_idx];
        let fp = fingerprints[img_idx];
        let span_begin = splice_spans.len();
        match *spec {
            VisionPlaceholderSpec::Framed {
                start_token,
                pad_token,
                end_token,
            } => {
                if let Some(s) = start_token {
                    tokens.push(s);
                }
                let pad_start = tokens.len();
                tokens.resize(pad_start + geom.n_visual_tokens, pad_token);
                if geom.n_visual_tokens > 0 {
                    splice_spans.push(SpliceSpan {
                        slot_start: pad_start,
                        len: geom.n_visual_tokens,
                        emb_row_start: emb_cursor,
                    });
                }
                image_spans.push(ImageSpan {
                    start: pad_start,
                    len: geom.n_visual_tokens,
                    grid_h: geom.grid_h,
                    grid_w: geom.grid_w,
                });
                media_slots.push(MediaSlot {
                    fingerprint: fp,
                    slot_start: pad_start,
                    len: geom.n_visual_tokens,
                });
                emb_cursor += geom.n_visual_tokens;
                if let Some(e) = end_token {
                    tokens.push(e);
                }
            }
            VisionPlaceholderSpec::Tiled {
                image_start,
                image_end,
                pad_token,
                thumbnail_marker,
            } => {
                tokens.push(image_start);
                let media_start = tokens.len();
                let mut total_pads = 0usize;
                if let Some(tiles) = geom.tiles {
                    let n_tiles = tiles.tile_rows * tiles.tile_cols;
                    if n_tiles > 1 {
                        for r in 0..tiles.tile_rows {
                            for c in 0..tiles.tile_cols {
                                tokens.push(resolve_tile_marker(r, c)?);
                                let run_start = tokens.len();
                                tokens.resize(run_start + tiles.tokens_per_tile, pad_token);
                                if tiles.tokens_per_tile > 0 {
                                    splice_spans.push(SpliceSpan {
                                        slot_start: run_start,
                                        len: tiles.tokens_per_tile,
                                        emb_row_start: emb_cursor,
                                    });
                                    emb_cursor += tiles.tokens_per_tile;
                                    total_pads += tiles.tokens_per_tile;
                                }
                            }
                        }
                        if tiles.thumbnail_tokens > 0 {
                            let thumb = thumbnail_marker.ok_or_else(|| {
                                "tiled image requires thumbnail_marker but spec has None"
                                    .to_string()
                            })?;
                            tokens.push(thumb);
                            let run_start = tokens.len();
                            tokens.resize(run_start + tiles.thumbnail_tokens, pad_token);
                            splice_spans.push(SpliceSpan {
                                slot_start: run_start,
                                len: tiles.thumbnail_tokens,
                                emb_row_start: emb_cursor,
                            });
                            emb_cursor += tiles.thumbnail_tokens;
                            total_pads += tiles.thumbnail_tokens;
                        }
                    } else {
                        let run_start = tokens.len();
                        tokens.resize(run_start + geom.n_visual_tokens, pad_token);
                        if geom.n_visual_tokens > 0 {
                            splice_spans.push(SpliceSpan {
                                slot_start: run_start,
                                len: geom.n_visual_tokens,
                                emb_row_start: emb_cursor,
                            });
                            emb_cursor += geom.n_visual_tokens;
                            total_pads += geom.n_visual_tokens;
                        }
                    }
                } else {
                    let run_start = tokens.len();
                    tokens.resize(run_start + geom.n_visual_tokens, pad_token);
                    if geom.n_visual_tokens > 0 {
                        splice_spans.push(SpliceSpan {
                            slot_start: run_start,
                            len: geom.n_visual_tokens,
                            emb_row_start: emb_cursor,
                        });
                        emb_cursor += geom.n_visual_tokens;
                        total_pads += geom.n_visual_tokens;
                    }
                }
                if total_pads != geom.n_visual_tokens {
                    return Err(format!(
                        "expand_placeholders: tiled pads ({total_pads}) != geometry n_visual_tokens ({})",
                        geom.n_visual_tokens
                    ));
                }
                let media_len = tokens.len() - media_start;
                image_spans.push(ImageSpan {
                    start: media_start,
                    len: media_len,
                    grid_h: geom.grid_h,
                    grid_w: geom.grid_w,
                });
                media_slots.push(MediaSlot {
                    fingerprint: fp,
                    slot_start: media_start,
                    len: media_len,
                });
                tokens.push(image_end);
            }
        }
        image_span_ranges.push(span_begin..splice_spans.len());
        img_idx += 1;
    }

    Ok(ExpandedPrompt {
        tokens,
        splice_spans,
        image_spans,
        media: MediaIdentity::new(media_slots),
        image_span_ranges,
    })
}

/// Convenience wrapper for [`expand_placeholders`] that resolves LFM2-VL tile
/// markers directly from `tokenizer`. The markers count from 1
/// (`<|img_row_1_col_1|>` is the top-left tile), as in HF's processor.
pub fn expand_placeholders_with_tokenizer(
    tokenizer: &Tokenizer,
    template_tokens: &[u32],
    slot_token: u32,
    spec: &VisionPlaceholderSpec,
    geometries: &[VisionGeometry],
    fingerprints: &[ImageFingerprint],
) -> Result<ExpandedPrompt, String> {
    expand_placeholders(
        template_tokens,
        slot_token,
        spec,
        geometries,
        fingerprints,
        |row, col| {
            let name = format!("<|img_row_{}_col_{}|>", row + 1, col + 1);
            tokenizer
                .special_token_id(&name)
                .ok_or_else(|| format!("tokenizer missing {name}"))
        },
    )
}

// ─── Engine seam types & VisionEncoder trait ────────────────────────────────

/// Multimodal payload delivered to [`crate::mesh_family::MeshFamily::begin_multimodal_prompt`].
///
/// Owns any GPU-resident visual embeddings for unencoded images in this prompt.
/// Callers MUST release `visual_embeds` via [`Self::free_gpu`] on every exit path
/// (done, cancel, error, or decline).
pub struct PrefillMedia {
    /// Splice geometry and optional 3D M-RoPE schedule for this prompt.
    pub plan: EmbedSplicePlan,
    /// Concatenated `[n_unencoded_visual, dim]` F32 device embeddings, or `None`
    /// when every image in the prompt is already covered by KV prefix reuse.
    pub visual_embeds: Option<GpuTensor>,
    /// Full content-addressed media identity of the prompt.
    pub identity: MediaIdentity,
}

impl PrefillMedia {
    /// Release device visual embeddings, if any.
    pub fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(t) = self.visual_embeds {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Failure category returned by [`VisionEncoder::encode`].
///
/// Separates CPU image decode / validation errors (which must not reset the
/// live conversation or emit a fail-closed `"gpu"` error) from device errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionEncodeError {
    /// Invalid or corrupt image payload detected on CPU before touching GPU state.
    Validation(String),
    /// Device allocation, upload, or vision-tower forward failure.
    Device(String),
    /// Outstanding, uncancelled GPU work after a failed encode: the process
    /// must report and exit without GPU cleanup (the supervisor restarts it).
    TerminalSync(String),
}

impl std::fmt::Display for VisionEncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Validation(msg) | Self::Device(msg) | Self::TerminalSync(msg) => f.write_str(msg),
        }
    }
}

/// Architecture-agnostic vision encoder seam exposed by [`crate::arch_model::ArchModel::vision_encoder`].
pub trait VisionEncoder: Send {
    /// Declarative placeholder token spec for this vision model.
    fn spec(&self) -> VisionPlaceholderSpec;

    /// Compute the visual token count and patch grid from header-probed
    /// [`ImagePayload`] dimensions (CPU-only, no pixel decode or GPU work).
    fn probe(&self, payload: &ImagePayload) -> Result<VisionGeometry, String>;

    /// Preprocess and encode one image on `gpu`, polling `abort` between layers.
    /// `sole_image`: this is the only image the request encodes.
    ///
    /// Returns:
    /// - `Ok(Some(tensor))`: device-resident `[n_visual, dim]` F32 embeddings.
    /// - `Ok(None)`: aborted cleanly before completion (all temporaries freed).
    /// - `Err(VisionEncodeError::Validation(msg))`: corrupt/invalid image on CPU.
    /// - `Err(VisionEncodeError::Device(msg))`: GPU allocation/forward error.
    /// - `Err(VisionEncodeError::TerminalSync(msg))`: the caller must exit.
    fn encode(
        &self,
        gpu: &mut Gpu,
        payload: &ImagePayload,
        sole_image: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<GpuTensor>, VisionEncodeError>;

    /// Maximum images accepted per request (1 for single-image families).
    fn max_images(&self) -> usize {
        1
    }

    /// Optional interleaved 3D M-RoPE section (`Some([11, 11, 10])` for Qwen3.5/Qwen4-VL;
    /// `None` for 1D-RoPE vision models such as dots-ocr, LFM2-VL, LFM3-VL).
    fn mrope_section(&self) -> Option<[usize; 3]> {
        None
    }

    /// Spatial merge factor used for M-RoPE grid division.
    fn spatial_merge_size(&self) -> usize {
        2
    }

    /// Optional family-specific prompt renderer for models whose image turn
    /// uses a custom frame rather than Jinja + `IMAGE_SLOT` (e.g. dots-ocr).
    ///
    /// Returning `Ok(None)` directs `engine::vision::run_vision` to use standard
    /// Jinja / `WireProtocol` rendering followed by [`expand_placeholders`].
    fn render_image_prompt(
        &self,
        _tokenizer: &Tokenizer,
        _prompt: &str,
        _geometries: &[VisionGeometry],
        _fingerprints: &[ImageFingerprint],
    ) -> Result<Option<ExpandedPrompt>, String> {
        Ok(None)
    }
}

// ─── Unit tests ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_png_bytes(w: u32, h: u32, rgba: bool) -> Vec<u8> {
        let mut out = Vec::new();
        if rgba {
            let img = image::RgbaImage::from_fn(w, h, |x, y| {
                image::Rgba([(x * 20) as u8, (y * 30) as u8, 128, 128])
            });
            image::DynamicImage::ImageRgba8(img)
                .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .unwrap();
        } else {
            let img = image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([(x * 10) as u8, (y * 15) as u8, 200])
            });
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .unwrap();
        }
        out
    }

    #[test]
    fn image_payload_decode_base64_data_url_path_and_caps() {
        let png = tiny_png_bytes(56, 28, false);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let data_url = format!("data:image/png;base64,{b64}");

        let p_b64 = ImagePayload::decode(&ImageSource::Base64(&b64), MAX_BASE64_ENCODED_LEN)
            .expect("base64 decode");
        let p_url = ImagePayload::decode(&ImageSource::DataUrl(&data_url), MAX_BASE64_ENCODED_LEN)
            .expect("data URL decode");
        let p_b64_url =
            ImagePayload::decode(&ImageSource::Base64(&data_url), MAX_BASE64_ENCODED_LEN)
                .expect("base64 with data URL prefix");

        // File path decode and cap enforcement.
        let tmp_path = std::env::temp_dir().join(format!(
            "hipfire_vision_test_{}_{}.png",
            std::process::id(),
            png.len()
        ));
        std::fs::write(&tmp_path, &png).expect("write temp png");
        let tmp_str = tmp_path.to_str().expect("utf-8 temp path");
        let p_path = ImagePayload::decode(&ImageSource::Path(tmp_str), MAX_IMAGE_FILE_BYTES)
            .expect("path decode");
        assert!(ImagePayload::decode(&ImageSource::Path(tmp_str), png.len() - 1).is_err());
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!((p_b64.width, p_b64.height), (56, 28));
        assert_eq!(p_b64.fingerprint, p_url.fingerprint);
        assert_eq!(p_b64.fingerprint, p_b64_url.fingerprint);
        assert_eq!(p_b64.fingerprint, p_path.fingerprint);

        // Size cap enforced before base64 decode.
        assert!(ImagePayload::decode(&ImageSource::Base64(&b64), b64.len() - 1).is_err());
        assert!(
            ImagePayload::decode(&ImageSource::DataUrl(&data_url), data_url.len() - 1).is_err()
        );

        // Malformed data URL rejected.
        assert!(
            ImagePayload::decode(&ImageSource::DataUrl("data:image/png;base64"), 1024).is_err()
        );
        assert!(ImagePayload::decode(&ImageSource::DataUrl(&b64), 1024).is_err());

        // Distinct image yields distinct fingerprint.
        let png2 = tiny_png_bytes(56, 28, true);
        let p2 = ImagePayload::from_bytes(png2).unwrap();
        assert_ne!(p_b64.fingerprint, p2.fingerprint);
    }

    #[test]
    fn smart_resize_normalize_and_patch_extraction() {
        let params = SmartResizeParams {
            factor: 28,
            min_pixels: 56 * 56,
            max_pixels: 11_289_600,
            max_aspect_ratio: Some(200.0),
        };
        assert_eq!(smart_resize(280, 560, &params).unwrap(), (280, 560));
        assert!(smart_resize(1, 500, &params).is_err());
        assert!(smart_resize(0, 100, &params).is_err());
        let (h, w) = smart_resize(8000, 8000, &params).unwrap();
        assert_eq!(h, w);
        assert_eq!(h % 28, 0);
        assert!(h * w <= params.max_pixels);

        // RGBA compositing on white: alpha=0 -> white (255), alpha=255 -> src.
        let mut rgba = image::RgbaImage::new(2, 1);
        rgba.put_pixel(0, 0, image::Rgba([10, 20, 30, 0]));
        rgba.put_pixel(1, 0, image::Rgba([10, 20, 30, 255]));
        let rgb = composite_rgba_on_white(&rgba);
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(rgb.get_pixel(1, 0).0, [10, 20, 30]);

        // 2x2 spatial-merge block-major patch extraction:
        // 2x4 patch grid (h=4, w=8, patch_size=2, merge=2, tps=1).
        let (ph, pw) = (4usize, 8usize);
        let mut chw = vec![0.0f32; 3 * ph * pw];
        for py in 0..2 {
            for px in 0..4 {
                let tag = (py * 10 + px) as f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let y = py * 2 + dy;
                        let x = px * 2 + dx;
                        chw[y * pw + x] = tag;
                    }
                }
            }
        }
        let patches = extract_spatial_merge_patches(&chw, ph, pw, 2, 2, 1);
        let stride = 3 * 2 * 2;
        // Expected patch order: block (0,0) -> (0,0),(0,1),(1,0),(1,1); block (0,1) -> (0,2),(0,3),(1,2),(1,3).
        let got: Vec<f32> = (0..8).map(|i| patches[i * stride]).collect();
        assert_eq!(got, vec![0.0, 1.0, 10.0, 11.0, 2.0, 3.0, 12.0, 13.0]);

        // Temporal patch size 2 duplicates frame across t inside each channel.
        let patches_t2 = extract_spatial_merge_patches(&chw, ph, pw, 2, 2, 2);
        assert_eq!(patches_t2.len(), 8 * 3 * 2 * 2 * 2);
        assert_eq!(patches_t2[0], patches_t2[4]);
    }

    #[test]
    fn lfm3_vl_smart_resize_keeps_hf_minimum_rounding() {
        let minimum_cap = SmartResizeParams {
            factor: 32,
            min_pixels: 65_536,
            max_pixels: 65_536,
            max_aspect_ratio: None,
        };
        assert_eq!(smart_resize(100, 200, &minimum_cap).unwrap(), (160, 352));
        assert_eq!(
            smart_resize_lfm3_vl(100, 200, &minimum_cap).unwrap(),
            (192, 384)
        );

        let default_cap = SmartResizeParams {
            max_pixels: 1_048_576,
            ..minimum_cap
        };
        assert_eq!(
            smart_resize_lfm3_vl(1, 20_000, &default_cap).unwrap(),
            (32, 36_224)
        );
    }

    #[test]
    fn mrope_schedule_and_embed_splice_plan() {
        assert_eq!(mrope_axis_for_freq(0, DEFAULT_MROPE_SECTION), 0);
        assert_eq!(mrope_axis_for_freq(1, DEFAULT_MROPE_SECTION), 1);
        assert_eq!(mrope_axis_for_freq(2, DEFAULT_MROPE_SECTION), 2);
        assert_eq!(mrope_axis_for_freq(31, DEFAULT_MROPE_SECTION), 1);
        assert_eq!(mrope_axis_for_freq(30, DEFAULT_MROPE_SECTION), 0);

        let span = ImageSpan {
            start: 2,
            len: 4,
            grid_h: 4,
            grid_w: 4,
        };
        let pos = build_mrope_positions(8, &[span], 2);
        // 2 text (0,1), 4 image at t=2 h=2..4 w=2..4 (cursor advances by max(4,4)/2=2 -> 4), 2 text (4,5).
        assert_eq!(pos.positions[0], [0, 0, 0]);
        assert_eq!(pos.positions[2], [2, 2, 2]);
        assert_eq!(pos.positions[5], [2, 3, 3]);
        assert_eq!(pos.positions[6], [4, 4, 4]);
        assert_eq!(pos.positions[7], [5, 5, 5]);
        assert_eq!(pos.rope_delta, 6 - 8);

        let sched = MropeSchedule::from_positions(10, pos, DEFAULT_MROPE_SECTION);
        assert_eq!(sched.pos3(10), [10, 10, 10]);
        assert_eq!(sched.pos3(12), [12, 12, 12]);
        assert_eq!(sched.pos3(17), [15, 15, 15]);
        // Beyond prompt: kv_pos=18 -> 18 + (-2) = 16.
        assert_eq!(sched.pos3(18), [16, 16, 16]);
        assert_eq!(sched.decode_rope_pos(18), 16);

        let spans = vec![SpliceSpan {
            slot_start: 12,
            len: 4,
            emb_row_start: 0,
        }];
        let plan = EmbedSplicePlan::new(spans, 10, 8, Some(sched)).unwrap();
        assert_eq!(plan.embed_rows_needed(), 4);
        assert!(!plan.splices(10, 2));
        assert!(plan.splices(10, 4));
        assert_eq!(
            plan.splice_ranges(11, 3),
            vec![RowCopy {
                dst_row: 1,
                emb_row: 0,
                rows: 2,
            }]
        );
        assert_eq!(
            plan.splice_ranges(14, 4),
            vec![RowCopy {
                dst_row: 0,
                emb_row: 2,
                rows: 2,
            }]
        );
        // Validation rejects overlap and out-of-range spans.
        assert!(EmbedSplicePlan::new(
            vec![
                SpliceSpan {
                    slot_start: 10,
                    len: 3,
                    emb_row_start: 0
                },
                SpliceSpan {
                    slot_start: 12,
                    len: 2,
                    emb_row_start: 3
                },
            ],
            10,
            8,
            None,
        )
        .is_err());
    }

    #[test]
    fn media_identity_isolation_and_multiturn_skip_encode() {
        let fp_a = ImageFingerprint::from_bytes(b"image-A");
        let fp_b = ImageFingerprint::from_bytes(b"image-B");

        let id_a = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_a,
            slot_start: 2,
            len: 200,
        }]);
        let id_b = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_b,
            slot_start: 2,
            len: 200,
        }]);
        let id_text = MediaIdentity::empty();

        // Same image matches at full prefix; unencoded_indices skips image 0.
        assert!(id_a.prefix_matches(&id_a, 211));
        assert_eq!(id_a.max_matching_prefix(&id_a, 211), 211);
        assert_eq!(id_a.unencoded_indices(211), Vec::<usize>::new());
        assert!(id_a.has_covered_slot(211));

        // Same-size image swap fails prefix_matches across image span.
        assert!(!id_a.prefix_matches(&id_b, 211));
        assert_eq!(id_a.max_matching_prefix(&id_b, 211), 2);
        assert!(!id_b.has_covered_slot(2));
        assert_eq!(id_b.unencoded_indices(0), vec![0]);

        // Text-after-image does not match across image span.
        assert!(!id_a.prefix_matches(&id_text, 211));
        assert_eq!(id_a.max_matching_prefix(&id_text, 211), 2);

        // Multi-turn chat adding image B after resident image A:
        let id_ab = MediaIdentity::new(vec![
            MediaSlot {
                fingerprint: fp_a,
                slot_start: 2,
                len: 200,
            },
            MediaSlot {
                fingerprint: fp_b,
                slot_start: 250,
                len: 100,
            },
        ]);
        assert!(id_a.prefix_matches(&id_ab, 240));
        assert_eq!(id_a.max_matching_prefix(&id_ab, 240), 240);
        // Image 0 is already resident (end 202 <= 240); only image 1 needs encoding.
        assert_eq!(id_ab.unencoded_indices(240), vec![1]);
    }

    #[test]
    fn placeholder_expansion_framed_and_tiled() {
        let fp = ImageFingerprint::from_bytes(b"img");
        let slot = 999_999u32;

        // Framed (dots-ocr style)
        let framed = VisionPlaceholderSpec::Framed {
            start_token: Some(151666),
            pad_token: 151665,
            end_token: Some(151667),
        };
        let geom = VisionGeometry {
            n_visual_tokens: 4,
            grid_h: 4,
            grid_w: 4,
            tiles: None,
        };
        let exp = expand_placeholders(
            &[220, slot, 42, 151672],
            slot,
            &framed,
            &[geom],
            &[fp],
            |_, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(
            exp.tokens,
            vec![220, 151666, 151665, 151665, 151665, 151665, 151667, 42, 151672]
        );
        assert_eq!(
            exp.splice_spans,
            vec![SpliceSpan {
                slot_start: 2,
                len: 4,
                emb_row_start: 0,
            }]
        );
        assert_eq!(exp.media.slots[0].slot_start, 2);
        assert_eq!(exp.media.slots[0].len, 4);

        // Tiled (LFM2-VL style: 1x2 tiles of 2 pads + 3 thumbnail pads = 7 visual tokens)
        let tiled = VisionPlaceholderSpec::Tiled {
            image_start: 10,
            image_end: 11,
            pad_token: 12,
            thumbnail_marker: Some(13),
        };
        let tiled_geom = VisionGeometry {
            n_visual_tokens: 7,
            grid_h: 0,
            grid_w: 0,
            tiles: Some(TiledGeometry {
                tile_rows: 1,
                tile_cols: 2,
                tokens_per_tile: 2,
                thumbnail_tokens: 3,
            }),
        };
        let exp_t =
            expand_placeholders(&[1, slot, 2], slot, &tiled, &[tiled_geom], &[fp], |r, c| {
                Ok(100 + (r * 10 + c) as u32)
            })
            .unwrap();
        assert_eq!(
            exp_t.tokens,
            vec![1, 10, 100, 12, 12, 101, 12, 12, 13, 12, 12, 12, 11, 2]
        );
        assert_eq!(
            exp_t.splice_spans,
            vec![
                SpliceSpan {
                    slot_start: 3,
                    len: 2,
                    emb_row_start: 0
                },
                SpliceSpan {
                    slot_start: 6,
                    len: 2,
                    emb_row_start: 2
                },
                SpliceSpan {
                    slot_start: 9,
                    len: 3,
                    emb_row_start: 4
                },
            ]
        );
        assert_eq!(exp_t.media.slots[0].slot_start, 2);
        assert_eq!(exp_t.media.slots[0].len, 10);
    }

    /// Token-keyed caches see different keys for different images behind the
    /// same placeholder ids, the same key for the same image, and plain text
    /// unchanged; a key never equals a vocabulary id.
    #[test]
    fn media_key_tokens_separates_images_and_keeps_text() {
        let slot = |fp: &[u8]| MediaSlot {
            fingerprint: ImageFingerprint::from_bytes(fp),
            slot_start: 2,
            len: 3,
        };
        let tokens = [7u32, 8, 9, 9, 9, 10, 11];
        let a = MediaIdentity::new(vec![slot(b"A")]);
        let b = MediaIdentity::new(vec![slot(b"B")]);
        let ka = a.key_tokens(&tokens);
        let kb = b.key_tokens(&tokens);
        assert_eq!(&ka[..2], &tokens[..2]);
        assert_eq!(&ka[5..], &tokens[5..]);
        assert!(ka[2..5].iter().all(|&t| t & 0x8000_0000 != 0));
        assert_ne!(ka[2..5], kb[2..5]);
        assert_ne!(ka[2], ka[3], "each slot position has its own key");
        assert_eq!(ka, MediaIdentity::new(vec![slot(b"A")]).key_tokens(&tokens));
        // A prefix that ends inside the slot keys only its own positions.
        assert_eq!(a.key_tokens(&tokens[..3])[..], ka[..3]);
        assert!(matches!(
            MediaIdentity::empty().key_tokens(&tokens),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn media_identity_partial_overlap_truncate_and_zero_len_slot() {
        let fp_a = ImageFingerprint::from_bytes(b"img-A");
        let fp_b = ImageFingerprint::from_bytes(b"img-B");
        let id = MediaIdentity::new(vec![
            MediaSlot {
                fingerprint: fp_a,
                slot_start: 2,
                len: 10, // [2, 12)
            },
            MediaSlot {
                fingerprint: fp_b,
                slot_start: 20,
                len: 10, // [20, 30)
            },
        ]);

        // Exact end covers image 0, leaves image 1 unencoded.
        assert_eq!(id.unencoded_indices(12), vec![1]);
        // Partial overlap of image 1 (slot_start=20 < reuse_len=25 < end=30) must
        // still require encoding image 1 (kills M2).
        assert_eq!(id.unencoded_indices(25), vec![1]);
        // Partial overlap of image 0 requires encoding both.
        assert_eq!(id.unencoded_indices(11), vec![0, 1]);
        // Exact end of image 1 covers both.
        assert_eq!(id.unencoded_indices(30), Vec::<usize>::new());

        // truncate_to keeps only slots ending at or before kept_tokens (kills M4).
        assert!(id.truncate_to(11).is_empty());
        assert_eq!(id.truncate_to(12).slots(), &id.slots()[..1]);
        assert_eq!(id.truncate_to(25).slots(), &id.slots()[..1]);
        assert_eq!(id.truncate_to(30).slots(), id.slots());

        // Zero-length slot must not count as covered (N2).
        let zero = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_a,
            slot_start: 1,
            len: 0,
        }]);
        assert!(!zero.has_covered_slot(10));
    }

    #[test]
    fn image_splice_spans_multiple_runs_offset_and_cap() {
        let pad = 99u32;
        let prompt = [1, pad, pad, 2, 3, pad, pad, pad, 4];

        // Multiple runs with non-zero prompt_start (kills M7).
        assert_eq!(
            image_splice_spans(&prompt, pad, 10, 5),
            vec![
                SpliceSpan {
                    slot_start: 11,
                    len: 2,
                    emb_row_start: 0,
                },
                SpliceSpan {
                    slot_start: 15,
                    len: 3,
                    emb_row_start: 2,
                },
            ]
        );
        // Capped at n_visual=3 truncates the second run.
        assert_eq!(
            image_splice_spans(&prompt, pad, 0, 3),
            vec![
                SpliceSpan {
                    slot_start: 1,
                    len: 2,
                    emb_row_start: 0,
                },
                SpliceSpan {
                    slot_start: 5,
                    len: 1,
                    emb_row_start: 2,
                },
            ]
        );
        // No pads or zero cap returns empty.
        assert!(image_splice_spans(&[1, 2, 3], pad, 0, 4).is_empty());
        assert!(image_splice_spans(&prompt, pad, 0, 0).is_empty());
    }

    #[test]
    fn embed_splice_plan_and_mrope_schedule_edge_cases() {
        let mrope_at = |base: usize| {
            let pos = build_mrope_positions(
                9,
                &[ImageSpan {
                    start: 2,
                    len: 4,
                    grid_h: 4,
                    grid_w: 4,
                }],
                2,
            );
            MropeSchedule::from_positions(base, pos, DEFAULT_MROPE_SECTION)
        };
        let span = |slot_start, len, emb_row_start| SpliceSpan {
            slot_start,
            len,
            emb_row_start,
        };

        // Bad geometry validation (kills M6).
        assert!(EmbedSplicePlan::new(vec![span(2, 0, 0)], 0, 9, None).is_err());
        assert!(EmbedSplicePlan::new(vec![span(2, 9, 0)], 0, 9, None).is_err());
        assert!(EmbedSplicePlan::new(vec![span(2, 3, 0)], 5, 9, None).is_err());
        assert!(EmbedSplicePlan::new(vec![span(2, 3, 0)], 0, 9, Some(mrope_at(1))).is_err());
        assert!(EmbedSplicePlan::new(vec![span(2, 3, 0)], 0, 9, Some(mrope_at(0))).is_ok());

        // in_prompt, needs_rope, overlaps, and below-base fallback (kills M12).
        let plan = EmbedSplicePlan::new(vec![span(12, 4, 0)], 10, 9, Some(mrope_at(10))).unwrap();
        assert_eq!((plan.prompt_start(), plan.prompt_end()), (10, 19));
        assert!(!plan.in_prompt(0, 10));
        assert!(plan.in_prompt(0, 11));
        assert!(plan.in_prompt(18, 1));
        assert!(!plan.in_prompt(19, 4));
        assert!(!plan.in_prompt(10, 0));
        assert!(plan.needs_rope(10, 2));
        assert!(plan.needs_rope(16, 3));
        assert!(!plan.needs_rope(19, 5));
        assert!(plan.overlaps(16, 3));
        assert!(!plan.overlaps(19, 5));

        // Slot below base falls back to [slot, slot, slot] (kills M12).
        assert_eq!(plan.pos3_rows(9, 2), vec![[9, 9, 9], [10, 10, 10]]);
        assert_eq!(plan.pos3_rows(13, 2), vec![[12, 12, 13], [12, 13, 12]]);
        assert_eq!(plan.pos3_rows(17, 2), vec![[15, 15, 15], [16, 16, 16]]);

        // Straddling prompt end falls back to slot + rope_delta (-2).
        let plan0 = EmbedSplicePlan::new(vec![span(2, 4, 0)], 0, 9, Some(mrope_at(0))).unwrap();
        assert_eq!(
            plan0.pos3_rows(7, 4),
            vec![[5, 5, 5], [6, 6, 6], [7, 7, 7], [8, 8, 8]]
        );

        // Without M-RoPE schedule, needs_rope is false and overlaps only covers splice spans.
        let splice_only = EmbedSplicePlan::new(vec![span(2, 4, 0)], 0, 9, None).unwrap();
        assert!(!splice_only.needs_rope(0, 9));
        assert!(splice_only.section().is_none());
        assert!(splice_only.overlaps(0, 4));
        assert!(!splice_only.overlaps(6, 3));
    }
}
