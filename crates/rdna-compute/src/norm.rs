// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Element-wise norm, activation, arithmetic, cast, transpose, and
//! convolution dispatch methods.

use std::ffi::c_void;

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::{DeviceBuffer, HipResult};

/// 16-bit format of the dense TP partial-sum exchange (`HIPFIRE_TP_EXCHANGE`).
/// Both round to nearest even; bf16 keeps the f32 range, f16 has three more
/// mantissa bits but turns `|v| > 65504` into infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpExchange16 {
    Bf16,
    F16,
}

impl TpExchange16 {
    pub fn pack_kernel(self) -> &'static str {
        match self {
            Self::Bf16 => "tp_pack16_bf16",
            Self::F16 => "tp_pack16_f16",
        }
    }

    pub fn fold_kernel(self) -> &'static str {
        match self {
            Self::Bf16 => "tp_fold16_bf16",
            Self::F16 => "tp_fold16_f16",
        }
    }

    pub fn graph_reduce_kernel(self) -> &'static str {
        match self {
            Self::Bf16 => "tp_graph_signal_reduce16_bf16_gfx1100",
            Self::F16 => "tp_graph_signal_reduce16_f16_gfx1100",
        }
    }
}

/// Monotonic per-launch counter feeding the Q8 GatedDeltaNet state
/// stochastic-rounding dither. Supplies fresh, data-INDEPENDENT entropy each
/// requant so the rounding is genuinely unbiased across the recurrence — the
/// old seed used the state-derived `my_max` with no temporal term, which made
/// the dither a deterministic, data-correlated function and accumulated a
/// systematic bias that drifted the recurrent state on long generations.
static GDN_REQUANT_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Reserve the same monotonically increasing stochastic-rounding frame IDs
/// used by ordinary HIP GatedDeltaNet launches. Direct AQL replay calls this
/// before submission so bypassing the Rust launch wrapper does not freeze the
/// captured frame scalar.
pub fn reserve_gdn_requant_frames(count: u32) -> u32 {
    GDN_REQUANT_FRAME.fetch_add(count, std::sync::atomic::Ordering::Relaxed)
}

/// Kernarg byte offset of the requant frame in the single-token GDN launch
/// ABI (`gated_delta_net_q8{,_fast}`, the compact variants): eight pointers,
/// then `n_tokens`, `n_heads`, `head_dim`, `frame`.
#[cfg(feature = "deltanet")]
const GDN_FRAME_KERNARG_OFFSET: u32 = 8 * 8 + 3 * 4;

/// The frame dword as a declared railgun word: the launch reserved `frames`
/// frames, so a replay of it must reserve the same count per submit.
#[cfg(feature = "deltanet")]
fn gdn_frame_word(frames: u32) -> [railgun::kernel::DeclaredWord; 1] {
    [railgun::kernel::DeclaredWord {
        offset: GDN_FRAME_KERNARG_OFFSET,
        role: railgun::kernel::WordRole::GdnFrame { frames },
    }]
}

/// Snapshot the next Q8 GatedDeltaNet frame for a single-threaded coherence
/// experiment. Production replay only reserves frames monotonically.
pub fn gdn_requant_frame_checkpoint() -> u32 {
    GDN_REQUANT_FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

/// Restore a coherence-experiment checkpoint so two mutually exclusive arms
/// consume identical stochastic-rounding frame IDs.
pub fn restore_gdn_requant_frame_checkpoint(frame: u32) {
    GDN_REQUANT_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
}

/// Q8 DeltaNet-state requant cadence for batched (n_tokens>1) launches.
/// `false` (DEFAULT) = single-end requant at the last token only (MQ4-fast path,
/// recovers the per-token-requant DFlash regression). `true` = per-token Q8
/// roundtrip (higher drift-echo correctness, ~1.8× slower batched). Strictly OFF
/// for MQ4/HFQ; opt in via `HIPFIRE_DN_REQUANT_PER_TOKEN=1` for checkpoints
/// that need it (shisa-ai A3B). For n_tokens==1 (AR decode / DFlash draft) both are identical.
pub(crate) fn dn_requant_per_token() -> bool {
    // Truthy (non-empty, non-"0") predicate preserved verbatim from the
    // cached form; only the process-global cache is gone (the snapshot is
    // the cache now).
    hipfire_config::developer_var("HIPFIRE_DN_REQUANT_PER_TOKEN")
        .map(|v| {
            let v = v.trim();
            !v.is_empty() && v != "0"
        })
        .unwrap_or(false)
}

/// Use the chunked (parallel) FP32 GDN kernel on the multi-token (n>1) linear
/// arm instead of the sequential batch_seq. DEFAULT OFF. Correctness-first
/// PoC: each chunk is a separate host-side launch (cross-chunk is serial).
/// Numerically EQUAL to batch_seq (oracle gdn_chunked_f32, 1.3e-15).
pub fn gdn_chunked() -> bool {
    // Same truthy-predicate note as `dn_requant_per_token`.
    hipfire_config::developer_var("HIPFIRE_GDN_CHUNKED")
        .map(|v| {
            let v = v.trim();
            !v.is_empty() && v != "0"
        })
        .unwrap_or(false)
}

/// Chunk size CS for the chunked FP32 GDN kernel. Default 16 (fits 64 KB LDS
/// with occupancy headroom). Clamped to [1, 32] (CS_MAX). CS=32 is opt-in and
/// occupancy-1; CS>32 is refused (LDS overflow).
pub fn gdn_chunk_size() -> usize {
    let cs = hipfire_config::developer_var("HIPFIRE_GDN_CHUNK_SIZE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(16);
    cs.clamp(1, 32)
}

/// Storage of the GDN chunk-scan `out` plane (`[T][n_value_heads][128]` elements, see
/// [`Gpu::gdn_chunk_scan_segment`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnScanOut {
    /// The shipped f32 plane.
    F32,
    /// gfx1201 only: the same values rounded to bf16 RNE, half the bytes. Read
    /// only by the LA output producers' `_xbf16` twins.
    Bf16,
}

#[cfg(feature = "deltanet")]
use crate::gdn_stream::{
    next_boundary, GdnAppendSchedule, GdnCarryGeometry, GdnCarryView, GdnLiveState, GdnPrefillPlan,
    GdnQ8Planes, GdnScanAlgorithm, GdnScanEntry, GdnScanExit, GdnSeqInputs, GdnStateQuant,
    GdnStreamConsts, GdnStreamInput, GdnStreamMeta, GdnStreamPhase, GdnStreamRaw, GdnStreamScratch,
    GdnStreamWorkspace, GdnTensorFormat, GDN_STREAM_SCHEMA_VERSION, GS_ENTRY_F32, GS_ENTRY_Q8,
    GS_ENTRY_Q8EF, GS_EXIT_EF, GS_EXIT_F32, GS_EXIT_NONE, GS_EXIT_SEAL, GS_EXIT_SEAM,
};

/// Device addresses of the per-row inputs and the `out` plane of one chunk-scan launch.
#[cfg(feature = "deltanet")]
#[derive(Clone, Copy)]
pub(crate) struct GdnScanPtrs {
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub a: *mut c_void,
    pub g: *mut c_void,
    pub beta: *mut c_void,
    pub out: *mut c_void,
}

/// Lowered typed entry/exit modes: the plane pointers and mode words of one launch.
#[cfg(feature = "deltanet")]
#[derive(Clone, Copy)]
pub(crate) struct GdnScanState {
    pub sq: *mut c_void,
    pub sc: *mut c_void,
    pub ef: *mut c_void,
    pub h0: *mut c_void,
    pub ht: *mut c_void,
    pub entry_mode: i32,
    pub exit_mode: i32,
}

/// `p + bytes` on a device address (never dereferenced on the host).
#[cfg(feature = "deltanet")]
fn padd(p: *mut c_void, bytes: usize) -> *mut c_void {
    (p as *mut u8).wrapping_add(bytes) as *mut c_void
}

/// Resolved geometry, modules and borrowed views of one Scan64 stream call.
#[cfg(feature = "deltanet")]
struct GdnStreamCtx<'a> {
    hk: usize,
    hv: usize,
    scan_module: &'static str,
    scan_twin: bool,
    /// The multi-segment bf16 kernel (and batched KKT) serve aligned runs.
    mseg: bool,
    kkt_batched: bool,
    planes: GdnQ8Planes<'a>,
    carry: GdnCarryView<'a>,
    consts: GdnStreamConsts<'a>,
    /// Byte strides of one row of x / alpha+beta / q+k planes / v plane / out / A.
    xrow: usize,
    arow: usize,
    qrow: usize,
    vrow: usize,
    orow: usize,
    a_row: usize,
    conv_bytes: usize,
}

#[cfg(feature = "deltanet")]
impl<'a> GdnStreamCtx<'a> {
    /// The live Q8 planes as a scan entry (plain Q8 reconstructs without EF).
    fn q8_entry(&self) -> GdnScanEntry<'a> {
        match self.planes.ef {
            Some(ef) => GdnScanEntry::Q8Ef {
                codes: self.planes.codes,
                scales: self.planes.scales,
                ef,
            },
            None => GdnScanEntry::Q8 {
                codes: self.planes.codes,
                scales: self.planes.scales,
            },
        }
    }

    /// Exit of a launch whose last tile ends at absolute row `end`: a commit seam
    /// quantizes (and reconstructs the next tile entry), anything else keeps the
    /// FP32 accumulator.
    fn exit_at(&self, end: u64) -> GdnScanExit<'a> {
        if end % 512 == 0 {
            GdnScanExit::Seam {
                codes: self.planes.codes,
                scales: self.planes.scales,
                ef: self.planes.ef,
                next: self.carry.tile_entry_f32,
            }
        } else {
            GdnScanExit::F32 {
                state: self.carry.tile_entry_f32,
            }
        }
    }
}

/// Rows one launch may cover on an axis the kernel reads from `blockIdx.y`.
///
/// Raw HIP rejects `gridDim.y`/`gridDim.z` >= 65536 on gfx1201 (see
/// `hip_bridge::launch_grid`), while the token count of a prefill chunk is not
/// capped (`HIPFIRE_PREFILL_MAX_BATCH` only has a lower bound). The batched
/// row kernels below are row-independent, so a larger batch is issued as
/// consecutive launches of at most this many rows, each over real sub-views
/// of every row-major operand (`rows_tensor` / `rows_buffer`) and with the
/// chunk's own row count as the kernel's `batch`/`N` argument. Per-row
/// arithmetic is untouched; a batch that fits keeps its single launch.
const GRID_Y_ROW_CHUNK: usize = hip_bridge::GFX1201_MAX_GRID_YZ as usize;

/// Consecutive `(first_row, rows)` windows of at most [`GRID_Y_ROW_CHUNK`]
/// rows that exactly cover `0..total`.
fn grid_y_row_chunks(total: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..total)
        .step_by(GRID_Y_ROW_CHUNK)
        .map(move |r0| (r0, GRID_Y_ROW_CHUNK.min(total - r0)))
}

/// Non-owning view of `rows` rows (`row_bytes` each) of `buf`, starting at row
/// `first_row`. Bounds-checked against the parent allocation.
fn rows_buffer(
    buf: &DeviceBuffer,
    first_row: usize,
    rows: usize,
    row_bytes: usize,
) -> DeviceBuffer {
    let off = first_row
        .checked_mul(row_bytes)
        .expect("row view offset overflow");
    let len = rows
        .checked_mul(row_bytes)
        .expect("row view length overflow");
    assert!(
        off.checked_add(len).is_some_and(|end| end <= buf.size()),
        "row view exceeds accessible buffer"
    );
    // SAFETY: `[off, off + len)` lies inside `buf`; the view is non-owning
    // (`Borrowed`), so dropping it never frees the parent allocation.
    unsafe { DeviceBuffer::from_raw((buf.as_ptr() as *mut u8).add(off) as *mut c_void, len) }
}

/// [`rows_buffer`] over a tensor, preserving its dtype.
fn rows_tensor(t: &GpuTensor, first_row: usize, rows: usize, row_bytes: usize) -> GpuTensor {
    let buf = rows_buffer(&t.buf, first_row, rows, row_bytes);
    let elems = buf.size() / t.dtype.size();
    GpuTensor {
        buf,
        shape: vec![elems],
        dtype: t.dtype,
    }
}

/// Independent decode lanes ride `blockIdx.y`/`blockIdx.z` and their active
/// set is a `u64` bitmask, so a lane count above 64 is a caller bug (the
/// qwen35 callers already reject it through `valid_lane_mask`). Refuse
/// instead of launching a grid that no mask can describe.
#[cfg(feature = "deltanet")]
fn check_independent_lanes(op: &str, lanes: usize) -> HipResult<()> {
    if lanes > 64 {
        return Err(hip_bridge::HipError::new(
            1,
            &format!("{op}: {lanes} independent lanes exceeds the 64-lane active_mask limit"),
        ));
    }
    Ok(())
}

/// Pure predicate for the runtime Q/K head ratio of the sequential Q8 GDN
/// kernels: the ratio must be positive and divide the value-head count.
#[cfg(feature = "deltanet")]
fn valid_gdn_qk_head_ratio(n_heads: usize, qk_head_ratio: usize) -> bool {
    qk_head_ratio > 0 && n_heads % qk_head_ratio == 0
}

#[cfg(feature = "deltanet")]
fn check_gdn_qk_head_ratio(op: &str, n_heads: usize, qk_head_ratio: usize) -> HipResult<()> {
    if !valid_gdn_qk_head_ratio(n_heads, qk_head_ratio) {
        return Err(hip_bridge::HipError::new(
            1,
            &format!(
                "{op}: qk_head_ratio {qk_head_ratio} must be > 0 and divide n_heads {n_heads}"
            ),
        ));
    }
    Ok(())
}

pub(crate) fn nemo_tensor_len(t: &GpuTensor) -> Result<usize, String> {
    t.shape
        .iter()
        .try_fold(1usize, |len, &dimension| len.checked_mul(dimension))
        .ok_or_else(|| "tensor extent overflows".to_string())
}

pub(crate) fn nemo_f32_bytes(len: usize) -> Result<usize, String> {
    len.checked_mul(4)
        .ok_or_else(|| "F32 byte extent overflows".to_string())
}

pub(crate) fn nemo_expect_f32(t: &GpuTensor, expected: usize, what: &str) -> Result<(), String> {
    let actual = nemo_tensor_len(t).map_err(|error| format!("{what}: {error}"))?;
    if actual != expected {
        return Err(format!(
            "{what} holds {actual} elements, expected {expected}"
        ));
    }
    if t.dtype != DType::F32 {
        return Err(format!("{what} must be F32, got {:?}", t.dtype));
    }
    let bytes = nemo_f32_bytes(expected).map_err(|error| format!("{what}: {error}"))?;
    if t.buf.size() < bytes {
        return Err(format!(
            "{what} buffer holds {} bytes, needs {bytes}",
            t.buf.size()
        ));
    }
    Ok(())
}

pub(crate) fn nemo_overlaps(
    a: *mut c_void,
    a_bytes: usize,
    b: *mut c_void,
    b_bytes: usize,
) -> bool {
    let (a, b) = (a as usize, b as usize);
    a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
}

fn nemo_check_disjoint(
    op: &str,
    a: &GpuTensor,
    a_len: usize,
    b: &GpuTensor,
    b_len: usize,
    allow_same: bool,
    what: &str,
) -> Result<(), String> {
    let a_bytes = nemo_f32_bytes(a_len)?;
    let b_bytes = nemo_f32_bytes(b_len)?;
    if !nemo_overlaps(a.buf.as_ptr(), a_bytes, b.buf.as_ptr(), b_bytes) {
        return Ok(());
    }
    if allow_same && a_len == b_len && a.buf.as_ptr() == b.buf.as_ptr() {
        return Ok(());
    }
    Err(format!("{op}: {what} overlaps"))
}

/// Pure host validation for [`Gpu::relu_clamp_sq`].
pub fn relu_clamp_sq_check(x: &GpuTensor, clamp: f32) -> Result<(), String> {
    if !clamp.is_finite() || clamp <= 0.0 {
        return Err("relu_clamp_sq: clamp must be finite and > 0".to_string());
    }
    let n = nemo_tensor_len(x).map_err(|error| format!("x: {error}"))?;
    if n == 0 {
        return Err("relu_clamp_sq: n=0".to_string());
    }
    if n > i32::MAX as usize {
        return Err("relu_clamp_sq: n exceeds i32".to_string());
    }
    if n.div_ceil(256) > u32::MAX as usize {
        return Err("relu_clamp_sq: launch grid exceeds u32".to_string());
    }
    nemo_expect_f32(x, n, "x")?;
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_wide_read`].
pub fn nemochonk_wide_read_check(
    streams: &GpuTensor,
    read_logit: &GpuTensor,
    norm: &GpuTensor,
    out: &GpuTensor,
    n_tokens: usize,
    eps: f32,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Err("nemochonk_wide_read: T=0".to_string());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("nemochonk_wide_read: eps must be finite and > 0".to_string());
    }
    let dim = nemo_tensor_len(norm).map_err(|error| format!("norm: {error}"))?;
    if dim == 0 {
        return Err("nemochonk_wide_read: dim=0".to_string());
    }
    if n_tokens > i32::MAX as usize || dim > i32::MAX as usize {
        return Err("nemochonk_wide_read: T or dim exceeds i32".to_string());
    }
    let token_dim = n_tokens
        .checked_mul(dim)
        .ok_or_else(|| "nemochonk_wide_read: T*dim overflows".to_string())?;
    let streams_len = token_dim
        .checked_mul(3)
        .ok_or_else(|| "nemochonk_wide_read: 3*T*dim overflows".to_string())?;
    nemo_expect_f32(streams, streams_len, "streams")?;
    nemo_expect_f32(read_logit, 3, "read_logit")?;
    nemo_expect_f32(norm, dim, "norm")?;
    nemo_expect_f32(out, token_dim, "out")?;

    let streams_bytes = nemo_f32_bytes(streams_len)?;
    let out_bytes = nemo_f32_bytes(token_dim)?;
    let norm_bytes = nemo_f32_bytes(dim)?;
    let logit_bytes = nemo_f32_bytes(3)?;
    if nemo_overlaps(
        out.buf.as_ptr(),
        out_bytes,
        streams.buf.as_ptr(),
        streams_bytes,
    ) {
        return Err("nemochonk_wide_read: out overlaps streams".to_string());
    }
    if nemo_overlaps(out.buf.as_ptr(), out_bytes, norm.buf.as_ptr(), norm_bytes)
        || nemo_overlaps(
            out.buf.as_ptr(),
            out_bytes,
            read_logit.buf.as_ptr(),
            logit_bytes,
        )
    {
        return Err("nemochonk_wide_read: out overlaps a read-only input".to_string());
    }
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_wide_write`].
pub fn nemochonk_wide_write_check(
    streams: &GpuTensor,
    update: &GpuTensor,
    write_logit: &GpuTensor,
    retention_logit: &GpuTensor,
    max_forget: f32,
    n_tokens: usize,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Err("nemochonk_wide_write: T=0".to_string());
    }
    if !max_forget.is_finite() || !(0.0..=1.0).contains(&max_forget) {
        return Err("nemochonk_wide_write: max_forget must be in [0, 1]".to_string());
    }
    if n_tokens > i32::MAX as usize {
        return Err("nemochonk_wide_write: T exceeds i32".to_string());
    }
    let update_len = nemo_tensor_len(update).map_err(|error| format!("update: {error}"))?;
    if update_len == 0 || update_len % n_tokens != 0 {
        return Err(
            "nemochonk_wide_write: update extent must be a nonzero multiple of T".to_string(),
        );
    }
    let dim = update_len / n_tokens;
    if dim == 0 || dim > i32::MAX as usize {
        return Err("nemochonk_wide_write: dim=0 or dim exceeds i32".to_string());
    }
    let token_dim = n_tokens
        .checked_mul(dim)
        .ok_or_else(|| "nemochonk_wide_write: T*dim overflows".to_string())?;
    let streams_len = token_dim
        .checked_mul(3)
        .ok_or_else(|| "nemochonk_wide_write: 3*T*dim overflows".to_string())?;
    nemo_expect_f32(streams, streams_len, "streams")?;
    nemo_expect_f32(update, update_len, "update")?;
    nemo_expect_f32(write_logit, 3, "write_logit")?;
    nemo_expect_f32(retention_logit, 3, "retention_logit")?;
    let grid = streams_len.div_ceil(256);
    if grid > u32::MAX as usize {
        return Err("nemochonk_wide_write: launch grid exceeds u32".to_string());
    }

    let streams_bytes = nemo_f32_bytes(streams_len)?;
    let update_bytes = nemo_f32_bytes(update_len)?;
    let logit_bytes = nemo_f32_bytes(3)?;
    if nemo_overlaps(
        update.buf.as_ptr(),
        update_bytes,
        streams.buf.as_ptr(),
        streams_bytes,
    ) {
        return Err("nemochonk_wide_write: update overlaps streams".to_string());
    }
    if nemo_overlaps(
        write_logit.buf.as_ptr(),
        logit_bytes,
        streams.buf.as_ptr(),
        streams_bytes,
    ) || nemo_overlaps(
        retention_logit.buf.as_ptr(),
        logit_bytes,
        streams.buf.as_ptr(),
        streams_bytes,
    ) {
        return Err("nemochonk_wide_write: a logit overlaps streams".to_string());
    }
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_conv_seq`].
pub fn nemochonk_conv_seq_check(
    raw: &GpuTensor,
    weight: &GpuTensor,
    ring: &GpuTensor,
    post: &GpuTensor,
    channels: usize,
    n_tokens: usize,
) -> Result<(), String> {
    if channels == 0 {
        return Err("nemochonk_conv_seq: C=0".to_string());
    }
    if n_tokens == 0 {
        return Err("nemochonk_conv_seq: T=0".to_string());
    }
    if channels > i32::MAX as usize || n_tokens > i32::MAX as usize {
        return Err("nemochonk_conv_seq: C or T exceeds i32".to_string());
    }
    let token_len = n_tokens
        .checked_mul(channels)
        .ok_or_else(|| "nemochonk_conv_seq: T*C overflows".to_string())?;
    let weight_len = channels
        .checked_mul(4)
        .ok_or_else(|| "nemochonk_conv_seq: 4*C overflows".to_string())?;
    let ring_len = channels
        .checked_mul(3)
        .ok_or_else(|| "nemochonk_conv_seq: 3*C overflows".to_string())?;
    let grid = channels.div_ceil(256);
    if grid > u32::MAX as usize {
        return Err("nemochonk_conv_seq: launch grid exceeds u32".to_string());
    }
    nemo_expect_f32(raw, token_len, "raw")?;
    nemo_expect_f32(weight, weight_len, "weight")?;
    nemo_expect_f32(ring, ring_len, "ring")?;
    nemo_expect_f32(post, token_len, "post")?;

    nemo_check_disjoint(
        "nemochonk_conv_seq",
        raw,
        token_len,
        post,
        token_len,
        true,
        "raw and post",
    )?;
    for (a, a_len, b, b_len, what) in [
        (raw, token_len, weight, weight_len, "raw and weight"),
        (raw, token_len, ring, ring_len, "raw and ring"),
        (post, token_len, weight, weight_len, "post and weight"),
        (post, token_len, ring, ring_len, "post and ring"),
        (weight, weight_len, ring, ring_len, "weight and ring"),
    ] {
        nemo_check_disjoint("nemochonk_conv_seq", a, a_len, b, b_len, false, what)?;
    }
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_gdp_norm`].
pub fn nemochonk_gdp_norm_check(
    x: &GpuTensor,
    o_norm: &GpuTensor,
    out: &GpuTensor,
    n_tokens: usize,
    eps: f32,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Err("nemochonk_gdp_norm: T=0".to_string());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("nemochonk_gdp_norm: eps must be finite and > 0".to_string());
    }
    if n_tokens > i32::MAX as usize {
        return Err("nemochonk_gdp_norm: T exceeds i32".to_string());
    }
    let rows = n_tokens
        .checked_mul(24)
        .ok_or_else(|| "nemochonk_gdp_norm: T*24 overflows".to_string())?;
    let len = rows
        .checked_mul(64)
        .ok_or_else(|| "nemochonk_gdp_norm: T*24*64 overflows".to_string())?;
    if rows > u32::MAX as usize || len > i32::MAX as usize {
        return Err("nemochonk_gdp_norm: launch extent exceeds kernel limits".to_string());
    }
    nemo_expect_f32(x, len, "x")?;
    nemo_expect_f32(o_norm, 24 * 64, "o_norm")?;
    nemo_expect_f32(out, len, "out")?;
    nemo_check_disjoint("nemochonk_gdp_norm", x, len, out, len, true, "x and out")?;
    nemo_check_disjoint(
        "nemochonk_gdp_norm",
        out,
        len,
        o_norm,
        24 * 64,
        false,
        "out and o_norm",
    )?;
    Ok(())
}

/// Rows one wave owns in `nemochonk_gdp_scan`; matches the default of
/// `NEMO_GDP_SCAN_ROWS` in `kernels/src/nemochonk_gdp_scan.hip`.
pub const NEMOCHONK_GDP_SCAN_ROWS: usize = 4;

/// Pure host validation for [`Gpu::nemochonk_gdp_scan`].
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_gdp_scan_check(
    state: &GpuTensor,
    q_norm: &GpuTensor,
    k_norm: &GpuTensor,
    v_post: &GpuTensor,
    decay: &GpuTensor,
    beta: &GpuTensor,
    ov: &GpuTensor,
    n_tokens: usize,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Err("nemochonk_gdp_scan: T=0".to_string());
    }
    if n_tokens > i32::MAX as usize {
        return Err("nemochonk_gdp_scan: T exceeds i32".to_string());
    }
    let state_len = 24 * 64 * 128;
    let q_len = n_tokens
        .checked_mul(24 * 128)
        .ok_or_else(|| "nemochonk_gdp_scan: q extent overflows".to_string())?;
    let k_len = n_tokens
        .checked_mul(72 * 128)
        .ok_or_else(|| "nemochonk_gdp_scan: k extent overflows".to_string())?;
    let v_len = n_tokens
        .checked_mul(72 * 64)
        .ok_or_else(|| "nemochonk_gdp_scan: v extent overflows".to_string())?;
    let decay_len = n_tokens
        .checked_mul(24)
        .ok_or_else(|| "nemochonk_gdp_scan: decay extent overflows".to_string())?;
    let beta_len = n_tokens
        .checked_mul(72)
        .ok_or_else(|| "nemochonk_gdp_scan: beta extent overflows".to_string())?;
    let ov_len = n_tokens
        .checked_mul(24 * 64)
        .ok_or_else(|| "nemochonk_gdp_scan: ov extent overflows".to_string())?;
    nemo_expect_f32(state, state_len, "state")?;
    nemo_expect_f32(q_norm, q_len, "q_norm")?;
    nemo_expect_f32(k_norm, k_len, "k_norm")?;
    nemo_expect_f32(v_post, v_len, "v_post")?;
    nemo_expect_f32(decay, decay_len, "decay")?;
    nemo_expect_f32(beta, beta_len, "beta")?;
    nemo_expect_f32(ov, ov_len, "ov")?;

    nemo_check_disjoint(
        "nemochonk_gdp_scan",
        state,
        state_len,
        ov,
        ov_len,
        false,
        "state and ov",
    )?;
    for (a, a_len, b, b_len, what) in [
        (state, state_len, q_norm, q_len, "state and q_norm"),
        (state, state_len, k_norm, k_len, "state and k_norm"),
        (state, state_len, v_post, v_len, "state and v_post"),
        (state, state_len, decay, decay_len, "state and decay"),
        (state, state_len, beta, beta_len, "state and beta"),
        (ov, ov_len, q_norm, q_len, "ov and q_norm"),
        (ov, ov_len, k_norm, k_len, "ov and k_norm"),
        (ov, ov_len, v_post, v_len, "ov and v_post"),
        (ov, ov_len, decay, decay_len, "ov and decay"),
        (ov, ov_len, beta, beta_len, "ov and beta"),
    ] {
        nemo_check_disjoint("nemochonk_gdp_scan", a, a_len, b, b_len, false, what)?;
    }
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_gdp_decay_beta`].
pub fn nemochonk_gdp_decay_beta_check(
    decay_raw: &GpuTensor,
    dt_bias: &GpuTensor,
    a_log: &GpuTensor,
    beta_raw: &GpuTensor,
    decay: &GpuTensor,
    beta: &GpuTensor,
    n_tokens: usize,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Err("nemochonk_gdp_decay_beta: T=0".to_string());
    }
    if n_tokens > i32::MAX as usize {
        return Err("nemochonk_gdp_decay_beta: T exceeds i32".to_string());
    }
    let decay_len = n_tokens
        .checked_mul(24)
        .ok_or_else(|| "nemochonk_gdp_decay_beta: decay extent overflows".to_string())?;
    let beta_len = n_tokens
        .checked_mul(72)
        .ok_or_else(|| "nemochonk_gdp_decay_beta: beta extent overflows".to_string())?;
    let grid = beta_len.div_ceil(256);
    if grid > u32::MAX as usize {
        return Err("nemochonk_gdp_decay_beta: launch grid exceeds u32".to_string());
    }
    nemo_expect_f32(decay_raw, decay_len, "decay_raw")?;
    nemo_expect_f32(dt_bias, 24, "dt_bias")?;
    nemo_expect_f32(a_log, 24, "a_log")?;
    nemo_expect_f32(beta_raw, beta_len, "beta_raw")?;
    nemo_expect_f32(decay, decay_len, "decay")?;
    nemo_expect_f32(beta, beta_len, "beta")?;

    nemo_check_disjoint(
        "nemochonk_gdp_decay_beta",
        decay,
        decay_len,
        decay_raw,
        decay_len,
        true,
        "decay and decay_raw",
    )?;
    nemo_check_disjoint(
        "nemochonk_gdp_decay_beta",
        beta,
        beta_len,
        beta_raw,
        beta_len,
        true,
        "beta and beta_raw",
    )?;
    for (a, a_len, b, b_len, what) in [
        (decay, decay_len, beta, beta_len, "decay and beta"),
        (decay, decay_len, dt_bias, 24, "decay and dt_bias"),
        (decay, decay_len, a_log, 24, "decay and a_log"),
        (decay, decay_len, beta_raw, beta_len, "decay and beta_raw"),
        (beta, beta_len, dt_bias, 24, "beta and dt_bias"),
        (beta, beta_len, a_log, 24, "beta and a_log"),
        (beta, beta_len, decay_raw, decay_len, "beta and decay_raw"),
    ] {
        nemo_check_disjoint("nemochonk_gdp_decay_beta", a, a_len, b, b_len, false, what)?;
    }
    Ok(())
}

impl Gpu {
    /// In-place squared ReLU-tanh activation.
    pub fn relu_clamp_sq(&mut self, x: &GpuTensor, clamp: f32) -> HipResult<()> {
        self.bind_thread()?;
        relu_clamp_sq_check(x, clamp).map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel("relu_clamp_sq", kernels::RELU_CLAMP_SQ_SRC, "relu_clamp_sq")?;

        let n = x.numel();
        let mut x_ptr = x.buf.as_ptr();
        let mut n_val = n as i32;
        let mut clamp_val = clamp;
        let mut params: Vec<*mut c_void> = vec![
            &mut x_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut clamp_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "relu_clamp_sq",
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(x_ptr);
                blob.push_i32(n_val);
                blob.push_f32(clamp_val);
                blob
            },
        )
    }

    /// Wide three-stream residual read followed by shared RMSNorm.
    pub fn nemochonk_wide_read(
        &mut self,
        streams: &GpuTensor,
        read_logit: &GpuTensor,
        norm: &GpuTensor,
        out: &GpuTensor,
        n_tokens: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_wide_read_check(streams, read_logit, norm, out, n_tokens, eps)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_wide_read",
            kernels::NEMOCHONK_WIDE_READ_SRC,
            "nemochonk_wide_read",
        )?;

        let dim = norm.numel();
        let mut streams_ptr = streams.buf.as_ptr();
        let mut read_logit_ptr = read_logit.buf.as_ptr();
        let mut norm_ptr = norm.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_tokens_val = n_tokens as i32;
        let mut dim_val = dim as i32;
        let mut eps_val = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut streams_ptr as *mut _ as *mut c_void,
            &mut read_logit_ptr as *mut _ as *mut c_void,
            &mut norm_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
            &mut dim_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        self.launch_maybe_blob(
            "nemochonk_wide_read",
            [n_tokens as u32, 1, 1],
            [block, 1, 1],
            block * 4,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(streams_ptr);
                blob.push_ptr(read_logit_ptr);
                blob.push_ptr(norm_ptr);
                blob.push_ptr(out_ptr);
                blob.push_i32(n_tokens_val);
                blob.push_i32(dim_val);
                blob.push_f32(eps_val);
                blob
            },
        )
    }

    /// In-place wide three-stream residual write with retention and gain.
    pub fn nemochonk_wide_write(
        &mut self,
        streams: &GpuTensor,
        update: &GpuTensor,
        write_logit: &GpuTensor,
        retention_logit: &GpuTensor,
        max_forget: f32,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_wide_write_check(
            streams,
            update,
            write_logit,
            retention_logit,
            max_forget,
            n_tokens,
        )
        .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_wide_write",
            kernels::NEMOCHONK_WIDE_WRITE_SRC,
            "nemochonk_wide_write",
        )?;

        let dim = update.numel() / n_tokens;
        let mut streams_ptr = streams.buf.as_ptr();
        let mut update_ptr = update.buf.as_ptr();
        let mut write_logit_ptr = write_logit.buf.as_ptr();
        let mut retention_logit_ptr = retention_logit.buf.as_ptr();
        let mut max_forget_val = max_forget;
        let mut n_tokens_val = n_tokens as i32;
        let mut dim_val = dim as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut streams_ptr as *mut _ as *mut c_void,
            &mut update_ptr as *mut _ as *mut c_void,
            &mut write_logit_ptr as *mut _ as *mut c_void,
            &mut retention_logit_ptr as *mut _ as *mut c_void,
            &mut max_forget_val as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
            &mut dim_val as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = streams.numel().div_ceil(block as usize) as u32;
        self.launch_maybe_blob(
            "nemochonk_wide_write",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(streams_ptr);
                blob.push_ptr(update_ptr);
                blob.push_ptr(write_logit_ptr);
                blob.push_ptr(retention_logit_ptr);
                blob.push_f32(max_forget_val);
                blob.push_i32(n_tokens_val);
                blob.push_i32(dim_val);
                blob
            },
        )
    }

    /// Sequence convolution with SiLU and a persistent newest-at-0 ring.
    pub fn nemochonk_conv_seq(
        &mut self,
        raw: &GpuTensor,
        weight: &GpuTensor,
        ring: &GpuTensor,
        post: &GpuTensor,
        channels: usize,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_conv_seq_check(raw, weight, ring, post, channels, n_tokens)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_conv_seq",
            kernels::NEMOCHONK_CONV_SEQ_SRC,
            "nemochonk_conv_seq",
        )?;

        let mut raw_ptr = raw.buf.as_ptr();
        let mut weight_ptr = weight.buf.as_ptr();
        let mut ring_ptr = ring.buf.as_ptr();
        let mut post_ptr = post.buf.as_ptr();
        let mut channels_val = channels as i32;
        let mut n_tokens_val = n_tokens as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut raw_ptr as *mut _ as *mut c_void,
            &mut weight_ptr as *mut _ as *mut c_void,
            &mut ring_ptr as *mut _ as *mut c_void,
            &mut post_ptr as *mut _ as *mut c_void,
            &mut channels_val as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = channels.div_ceil(block as usize) as u32;
        self.launch_maybe_blob(
            "nemochonk_conv_seq",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(raw_ptr);
                blob.push_ptr(weight_ptr);
                blob.push_ptr(ring_ptr);
                blob.push_ptr(post_ptr);
                blob.push_i32(channels_val);
                blob.push_i32(n_tokens_val);
                blob
            },
        )
    }

    /// Per-token, per-head 64-wide GDP output norm.
    pub fn nemochonk_gdp_norm(
        &mut self,
        x: &GpuTensor,
        o_norm: &GpuTensor,
        out: &GpuTensor,
        n_tokens: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_gdp_norm_check(x, o_norm, out, n_tokens, eps)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_gdp_norm",
            kernels::NEMOCHONK_GDP_NORM_SRC,
            "nemochonk_gdp_norm",
        )?;

        let mut x_ptr = x.buf.as_ptr();
        let mut o_norm_ptr = o_norm.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_tokens_val = n_tokens as i32;
        let mut eps_val = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut x_ptr as *mut _ as *mut c_void,
            &mut o_norm_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
        ];
        let block = 64u32;
        let grid = (n_tokens * 24) as u32;
        self.launch_maybe_blob(
            "nemochonk_gdp_norm",
            [grid, 1, 1],
            [block, 1, 1],
            block * 4,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(x_ptr);
                blob.push_ptr(o_norm_ptr);
                blob.push_ptr(out_ptr);
                blob.push_i32(n_tokens_val);
                blob.push_f32(eps_val);
                blob
            },
        )
    }

    /// Rank-3 GDP scan with persistent head-major state.
    #[allow(clippy::too_many_arguments)]
    pub fn nemochonk_gdp_scan(
        &mut self,
        state: &GpuTensor,
        q_norm: &GpuTensor,
        k_norm: &GpuTensor,
        v_post: &GpuTensor,
        decay: &GpuTensor,
        beta: &GpuTensor,
        ov: &GpuTensor,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_gdp_scan_check(state, q_norm, k_norm, v_post, decay, beta, ov, n_tokens)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_gdp_scan",
            kernels::NEMOCHONK_GDP_SCAN_SRC,
            "nemochonk_gdp_scan",
        )?;

        let mut state_ptr = state.buf.as_ptr();
        let mut q_norm_ptr = q_norm.buf.as_ptr();
        let mut k_norm_ptr = k_norm.buf.as_ptr();
        let mut v_post_ptr = v_post.buf.as_ptr();
        let mut decay_ptr = decay.buf.as_ptr();
        let mut beta_ptr = beta.buf.as_ptr();
        let mut ov_ptr = ov.buf.as_ptr();
        let mut n_tokens_val = n_tokens as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut state_ptr as *mut _ as *mut c_void,
            &mut q_norm_ptr as *mut _ as *mut c_void,
            &mut k_norm_ptr as *mut _ as *mut c_void,
            &mut v_post_ptr as *mut _ as *mut c_void,
            &mut decay_ptr as *mut _ as *mut c_void,
            &mut beta_ptr as *mut _ as *mut c_void,
            &mut ov_ptr as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        // Eight waves per block, each owning NEMOCHONK_GDP_SCAN_ROWS rows
        // of one head: 24 heads * 64 rows / (8 waves * rows per wave).
        let grid = (24usize * 64 / ((block as usize / 32) * NEMOCHONK_GDP_SCAN_ROWS)) as u32;
        self.launch_maybe_blob(
            "nemochonk_gdp_scan",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(state_ptr);
                blob.push_ptr(q_norm_ptr);
                blob.push_ptr(k_norm_ptr);
                blob.push_ptr(v_post_ptr);
                blob.push_ptr(decay_ptr);
                blob.push_ptr(beta_ptr);
                blob.push_ptr(ov_ptr);
                blob.push_i32(n_tokens_val);
                blob
            },
        )
    }

    /// Batched GDP decay and beta preparation in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn nemochonk_gdp_decay_beta(
        &mut self,
        decay_raw: &GpuTensor,
        dt_bias: &GpuTensor,
        a_log: &GpuTensor,
        beta_raw: &GpuTensor,
        decay: &GpuTensor,
        beta: &GpuTensor,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_gdp_decay_beta_check(decay_raw, dt_bias, a_log, beta_raw, decay, beta, n_tokens)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_gdp_decay_beta",
            kernels::NEMOCHONK_GDP_DECAY_BETA_SRC,
            "nemochonk_gdp_decay_beta",
        )?;

        let mut decay_raw_ptr = decay_raw.buf.as_ptr();
        let mut dt_bias_ptr = dt_bias.buf.as_ptr();
        let mut a_log_ptr = a_log.buf.as_ptr();
        let mut beta_raw_ptr = beta_raw.buf.as_ptr();
        let mut decay_ptr = decay.buf.as_ptr();
        let mut beta_ptr = beta.buf.as_ptr();
        let mut n_tokens_val = n_tokens as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut decay_raw_ptr as *mut _ as *mut c_void,
            &mut dt_bias_ptr as *mut _ as *mut c_void,
            &mut a_log_ptr as *mut _ as *mut c_void,
            &mut beta_raw_ptr as *mut _ as *mut c_void,
            &mut decay_ptr as *mut _ as *mut c_void,
            &mut beta_ptr as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = (n_tokens * 72).div_ceil(block as usize) as u32;
        self.launch_maybe_blob(
            "nemochonk_gdp_decay_beta",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(decay_raw_ptr);
                blob.push_ptr(dt_bias_ptr);
                blob.push_ptr(a_log_ptr);
                blob.push_ptr(beta_raw_ptr);
                blob.push_ptr(decay_ptr);
                blob.push_ptr(beta_ptr);
                blob.push_i32(n_tokens_val);
                blob
            },
        )
    }

    /// out = rmsnorm(x, weight, eps)
    pub fn rmsnorm_f32(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let batch = if x.shape.len() > 1 { x.shape[0] } else { 1 };
        let n = x.shape.last().copied().unwrap() as i32;
        let x_ptr = x.buf.as_ptr();
        let w_ptr = weight.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        // gfx1201 / gfx1151 / gfx1100 decode (one row): n/256 workgroups, each recomputing the
        // row's rms (bit-identical). Other workgroups still read x while one
        // writes, so `out` must not overlap `x`. Batched rows keep one
        // workgroup per row: the split re-reads every row n/256 times.
        let row_bytes = n as usize * 4;
        let disjoint = (x_ptr as usize).saturating_add(row_bytes) <= out_ptr as usize
            || (out_ptr as usize).saturating_add(row_bytes) <= x_ptr as usize;
        let rowsplit = self.flags.dec_norm_grids_enabled()
            && batch == 1
            && n > 256
            && n % 256 == 0
            && disjoint;
        let symbol = if rowsplit {
            "rmsnorm_f32_rowsplit"
        } else {
            "rmsnorm_f32"
        };
        if rowsplit {
            self.ensure_kernel(symbol, kernels::RMSNORM_ROWSPLIT_SRC, symbol)?;
        } else {
            self.ensure_kernel(symbol, kernels::RMSNORM_SRC, symbol)?;
        }
        let n_val = n;
        let eps_val = eps;

        let mut params: Vec<*mut c_void> = vec![
            &x_ptr as *const _ as *mut c_void,
            &w_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
            &eps_val as *const _ as *mut c_void,
        ];

        let block_size = 256u32.min(n as u32);
        let shared_mem = block_size * 4;
        let grid = if rowsplit {
            [n as u32 / 256, 1, 1]
        } else {
            [batch as u32, 1, 1]
        };

        let bytes = crate::profile::rmsnorm_bytes(batch * n as usize);
        let timer = crate::profile::begin_timer(&self.hip, "rmsnorm", symbol, bytes);
        let result = self.launch_maybe_blob(
            symbol,
            grid,
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(x_ptr);
                b.push_ptr(w_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b.push_f32(eps_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched RMSNorm: normalize `batch` vectors of length `n` independently.
    /// x and out can be the same buffer (in-place). Weight is [n], applied per vector.
    pub fn rmsnorm_batched(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        batch: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("rmsnorm", kernels::RMSNORM_SRC, "rmsnorm_f32")?;

        let mut x_ptr = x.buf.as_ptr();
        let mut w_ptr = weight.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_val = n as i32;
        let mut eps_val = eps;

        let mut params: Vec<*mut c_void> = vec![
            &mut x_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
        ];

        let block_size = 256u32.min(n as u32);
        let shared_mem = block_size * 4;
        let bytes = crate::profile::rmsnorm_bytes(batch * n);
        let timer = crate::profile::begin_timer(&self.hip, "rmsnorm", "rmsnorm_batched", bytes);
        let result = self.launch_maybe_blob(
            "rmsnorm_f32",
            [batch as u32, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(x_ptr);
                b.push_ptr(w_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b.push_f32(eps_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Gemma4 batched weighted RMSNorm for independent Q, K, and optional V
    /// heads. `q_heads` and `kv_heads` count all tokens; each tensor is in-place.
    pub fn gemma4_rmsnorm_qkv_f32(
        &mut self,
        q: &GpuTensor,
        qw: &GpuTensor,
        k: &GpuTensor,
        kw: &GpuTensor,
        v: &GpuTensor,
        vw: Option<&GpuTensor>,
        q_heads: usize,
        kv_heads: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemma4_rmsnorm_f32",
            kernels::GEMMA4_RMSNORM_F32_SRC,
            "gemma4_rmsnorm_qkv_f32",
        )?;

        let q_ptr = q.buf.as_ptr();
        let qw_ptr = qw.buf.as_ptr();
        let k_ptr = k.buf.as_ptr();
        let kw_ptr = kw.buf.as_ptr();
        let v_ptr = v.buf.as_ptr();
        let vw_ptr = vw.map_or(std::ptr::null_mut(), |w| w.buf.as_ptr());
        let q_heads_val = q_heads as i32;
        let kv_heads_val = kv_heads as i32;
        let n_val = n as i32;
        let eps_val = eps;
        let v_heads = if vw.is_some() { kv_heads } else { 0 };
        let heads = q_heads + kv_heads + v_heads;

        let mut params: [*mut c_void; 10] = [
            &q_ptr as *const _ as *mut c_void,
            &qw_ptr as *const _ as *mut c_void,
            &k_ptr as *const _ as *mut c_void,
            &kw_ptr as *const _ as *mut c_void,
            &v_ptr as *const _ as *mut c_void,
            &vw_ptr as *const _ as *mut c_void,
            &q_heads_val as *const _ as *mut c_void,
            &kv_heads_val as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
            &eps_val as *const _ as *mut c_void,
        ];

        let block_size = 256u32.min(n as u32);
        let shared_mem = block_size * 4;
        let bytes = crate::profile::rmsnorm_bytes(heads * n);
        let timer =
            crate::profile::begin_timer(&self.hip, "rmsnorm", "gemma4_rmsnorm_qkv_f32", bytes);
        let result = self.launch_maybe_blob(
            "gemma4_rmsnorm_qkv_f32",
            [heads as u32, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(q_ptr);
                b.push_ptr(qw_ptr);
                b.push_ptr(k_ptr);
                b.push_ptr(kw_ptr);
                b.push_ptr(v_ptr);
                b.push_ptr(vw_ptr);
                b.push_i32(q_heads_val);
                b.push_i32(kv_heads_val);
                b.push_i32(n_val);
                b.push_f32(eps_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Gemma4 batched RMSNorm plus a non-aliasing residual add, byte-identical
    /// to `rmsnorm_batched` followed by an f32 residual add.
    /// `x`, `w`, `residual`, and `out` must not alias.
    pub fn gemma4_rmsnorm_residual_f32(
        &mut self,
        x: &GpuTensor,
        w: &GpuTensor,
        residual: &GpuTensor,
        out: &GpuTensor,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemma4_rmsnorm_f32",
            kernels::GEMMA4_RMSNORM_F32_SRC,
            "gemma4_rmsnorm_residual_f32",
        )?;

        let x_ptr = x.buf.as_ptr();
        let w_ptr = w.buf.as_ptr();
        let residual_ptr = residual.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let rows_val = rows as i32;
        let n_val = n as i32;
        let eps_val = eps;
        let mut params: [*mut c_void; 7] = [
            &x_ptr as *const _ as *mut c_void,
            &w_ptr as *const _ as *mut c_void,
            &residual_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &rows_val as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
            &eps_val as *const _ as *mut c_void,
        ];

        let block_size = 256u32.min(n as u32);
        let shared_mem = block_size * 4;
        let bytes = crate::profile::rmsnorm_bytes(rows * n);
        let timer =
            crate::profile::begin_timer(&self.hip, "rmsnorm", "gemma4_rmsnorm_residual_f32", bytes);
        let result = self.launch_maybe_blob(
            "gemma4_rmsnorm_residual_f32",
            [rows as u32, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(x_ptr);
                b.push_ptr(w_ptr);
                b.push_ptr(residual_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(rows_val);
                b.push_i32(n_val);
                b.push_f32(eps_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fused sandwich post-norm + residual-add (gemma4 L4):
    ///   out[r,i] = residual[r,i] + rmsnorm(x[r,i], weight[i])
    /// Collapses the (rmsnorm_f32 -> memcpy(out<-residual) -> add_inplace_f32)
    /// 3-launch pattern into ONE launch. One block per row. `out` MUST NOT alias
    /// `x` (read after the reduction) or `residual`; gemma4 uses distinct
    /// scratch (x=tmp/ffn_out, residual=residual, out=state.x). hipGraph-safe
    /// via launch_maybe_blob. Not byte-identical to the unfused path (the
    /// residual add rounds in the same kernel) -- coherence-validated.
    pub fn rmsnorm_residual_add_f32(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        residual: &GpuTensor,
        out: &GpuTensor,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "rmsnorm_residual_add",
            kernels::RMSNORM_RESIDUAL_ADD_SRC,
            "rmsnorm_residual_add_f32",
        )?;

        let batch = if x.shape.len() > 1 { x.shape[0] } else { 1 };
        let n = x.shape.last().copied().unwrap() as i32;

        let x_ptr = x.buf.as_ptr();
        let w_ptr = weight.buf.as_ptr();
        let res_ptr = residual.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let n_val = n;
        let eps_val = eps;

        let mut params: Vec<*mut c_void> = vec![
            &x_ptr as *const _ as *mut c_void,
            &w_ptr as *const _ as *mut c_void,
            &res_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
            &eps_val as *const _ as *mut c_void,
        ];

        let block_size = 256u32.min(n as u32);
        let shared_mem = block_size * 4;

        let bytes = crate::profile::rmsnorm_bytes(batch * n as usize);
        let timer =
            crate::profile::begin_timer(&self.hip, "rmsnorm", "rmsnorm_residual_add_f32", bytes);
        let result = self.launch_maybe_blob(
            "rmsnorm_residual_add_f32",
            [batch as u32, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(x_ptr);
                b.push_ptr(w_ptr);
                b.push_ptr(res_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b.push_f32(eps_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// `c = a + b`, element-wise.
    ///
    /// Launched through the shared dispatch funnel so the kernarg pointers survive
    /// stream capture and the launch reaches the retained recorder. The funnel
    /// falls back to the ordinary `kernelParams` launch when nothing is capturing
    /// or recording, so this is the plain path in the steady state.
    pub fn add_f32(&mut self, a: &GpuTensor, b: &GpuTensor, c: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("add", kernels::ADD_SRC, "add_f32")?;

        let n = a.numel() as i32;
        let mut a_ptr = a.buf.as_ptr();
        let mut b_ptr = b.buf.as_ptr();
        let mut c_ptr = c.buf.as_ptr();
        let mut n_val = n;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut b_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = (n as u32).div_ceil(block);
        self.launch_maybe_blob(
            "add_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(a_ptr);
                blob.push_ptr(b_ptr);
                blob.push_ptr(c_ptr);
                blob.push_i32(n_val);
                blob
            },
        )
    }

    /// `c[i] = a[i] + b[(i / (branches * hidden)) * hidden + i % hidden]` over
    /// `rows * branches * hidden` elements: each row of `b` (`hidden` wide) is
    /// added to the `branches` branch rows of the matching row of `a` (what
    /// `branches` [`Gpu::add_f32`] launches over one row do, for every row at
    /// once). Same funnel launch as [`Gpu::add_f32`].
    pub fn broadcast_add_rows_f32(
        &mut self,
        a: &GpuTensor,
        b: &GpuTensor,
        c: &GpuTensor,
        branches: usize,
        hidden: usize,
        rows: usize,
    ) -> HipResult<()> {
        let total = branches
            .checked_mul(hidden)
            .and_then(|wide| wide.checked_mul(rows));
        let block = 256u32;
        let grid = match total {
            Some(total) if total > 0 => u32::try_from(total.div_ceil(block as usize)).ok(),
            _ => None,
        };
        let (Some(grid), true) = (
            grid,
            i32::try_from(branches).is_ok()
                && i32::try_from(hidden).is_ok()
                && i32::try_from(rows).is_ok(),
        ) else {
            return Err(hip_bridge::HipError::new(
                1,
                "broadcast_add_rows_f32 needs non-zero branches/hidden/rows within i32",
            ));
        };
        self.bind_thread()?;
        self.ensure_kernel("add", kernels::ADD_SRC, "broadcast_add_rows_f32")?;

        let mut a_ptr = a.buf.as_ptr();
        let mut b_ptr = b.buf.as_ptr();
        let mut c_ptr = c.buf.as_ptr();
        let mut branches_val = branches as i32;
        let mut hidden_val = hidden as i32;
        let mut rows_val = rows as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut b_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut branches_val as *mut _ as *mut c_void,
            &mut hidden_val as *mut _ as *mut c_void,
            &mut rows_val as *mut _ as *mut c_void,
        ];

        self.launch_maybe_blob(
            "broadcast_add_rows_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(a_ptr);
                blob.push_ptr(b_ptr);
                blob.push_ptr(c_ptr);
                blob.push_i32(branches_val);
                blob.push_i32(hidden_val);
                blob.push_i32(rows_val);
                blob
            },
        )
    }

    /// a += b (in-place element-wise add)
    pub fn add_inplace_f32(&mut self, a: &GpuTensor, b: &GpuTensor) -> HipResult<()> {
        self.add_inplace_f32_raw(a.buf.as_ptr(), b.buf.as_ptr(), a.numel())
    }

    /// `a[0..n] += b[0..n]` over raw device pointers.
    pub(crate) fn add_inplace_f32_raw(
        &mut self,
        a_ptr: *mut c_void,
        b_ptr: *mut c_void,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("add_inplace", kernels::ADD_INPLACE_SRC, "add_inplace_f32")?;

        let n = n as i32;
        let n_val = n;

        let mut params: Vec<*mut c_void> = vec![
            &a_ptr as *const _ as *mut c_void,
            &b_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise_bytes(n as usize);
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", "add_inplace_f32", bytes);
        let result = self.launch_maybe_blob(
            "add_inplace_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut bb = hip_bridge::KernargBlob::new();
                bb.push_ptr(a_ptr);
                bb.push_ptr(b_ptr);
                bb.push_i32(n_val);
                bb
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Symmetric direct-peer-read residual add: `x[i] = x[i] + (p_local[i] + p_peer[i])`.
    ///
    /// `p_local` is a same-device buffer; `peer_ptr` is a raw device pointer to
    /// the peer rank's partial, dereferenceable via P2P mapping (the caller
    /// must have waited on the peer's producer event). The caller passes the
    /// lower rank's partial as `p_local` so both ranks evaluate `p0 + p1` in
    /// rank order — bit-identical to the rooted fold. `count` is an element
    /// count, not bytes.
    pub fn add_peer_residual_f32(
        &mut self,
        x: &GpuTensor,
        p_local: &GpuTensor,
        peer_ptr: *const c_void,
        count: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "add_peer_residual",
            kernels::ADD_PEER_RESIDUAL_SRC,
            "add_peer_residual_f32",
        )?;

        let x_ptr = x.buf.as_ptr();
        let local_ptr = p_local.buf.as_ptr();
        let count_val = count as i32;

        let mut params: Vec<*mut c_void> = vec![
            &x_ptr as *const _ as *mut c_void,
            &local_ptr as *const _ as *mut c_void,
            &peer_ptr as *const _ as *mut c_void,
            &count_val as *const _ as *mut c_void,
        ];

        // The kernel vectorizes over count/4 float4s; the grid covers the
        // vector part and the grid-stride tail covers count%4 (and all of
        // count when count < 4, hence at least one block).
        let vec = count / 4;
        let block = 256u32;
        let grid = (((vec as u32) + block - 1) / block).max(1);
        // 3 reads (x, p_local, p_peer) + 1 write per element.
        let bytes = count * 4 * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "add_peer_residual_f32", bytes);
        let result = self.launch_maybe_blob(
            "add_peer_residual_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut bb = hip_bridge::KernargBlob::new();
                bb.push_ptr(x_ptr);
                bb.push_ptr(local_ptr);
                bb.push_ptr(peer_ptr);
                bb.push_i32(count_val);
                bb
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Resolve the 16-bit TP exchange kernels (`tp_pack16_*`, `tp_fold16_*`)
    /// so a later launch never JIT-compiles (graph capture and sealed route
    /// plans refuse a post-ready compile).
    pub fn ensure_tp_exchange16_kernels(&mut self, fmt: TpExchange16) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "tp_exchange16",
            kernels::TP_EXCHANGE16_SRC,
            fmt.pack_kernel(),
        )?;
        self.ensure_kernel(
            "tp_exchange16",
            kernels::TP_EXCHANGE16_SRC,
            fmt.fold_kernel(),
        )
    }

    /// Convert `count` f32 partials at `src` to 16-bit `fmt` at `dst`
    /// (round-to-nearest-even). Both are device pointers on this device; the
    /// destination holds `2 * count` bytes and is what peers read.
    pub fn tp_pack16(
        &mut self,
        fmt: TpExchange16,
        src: *const c_void,
        dst: *mut c_void,
        count: usize,
    ) -> HipResult<()> {
        self.ensure_tp_exchange16_kernels(fmt)?;
        let count_val = i32::try_from(count)
            .map_err(|_| hip_bridge::HipError::new(0, "tp_pack16 count exceeds i32"))?;
        let mut params: Vec<*mut c_void> = vec![
            &src as *const _ as *mut c_void,
            &dst as *const _ as *mut c_void,
            &count_val as *const _ as *mut c_void,
        ];
        let vec = count / 4;
        let block = 256u32;
        let grid = ((vec as u32).div_ceil(block)).max(1);
        // 4 B read + 2 B write per element.
        let bytes = count * 6;
        let name = fmt.pack_kernel();
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", name, bytes);
        let result =
            self.launch_maybe_blob(name, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut bb = hip_bridge::KernargBlob::new();
                bb.push_ptr(src);
                bb.push_ptr(dst);
                bb.push_i32(count_val);
                bb
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Rank-ordered 16-bit fold: `sum = [r(first_f32)] + up(srcs[0]) + ...`
    /// (left-associated, f32 adds), then `sum_out = sum` (when non-null) and
    /// `x = x + sum` (when `x` is non-null). `first_f32` (null for none) is a
    /// local f32 partial taken as term 0 through the 16-bit round trip;
    /// `srcs` are 16-bit `fmt` buffers (up to four, any of them may be a
    /// P2P-mapped peer buffer) holding `count` elements each. With
    /// `first_f32` null and two sources this is `x + (r(p0) + r(p1))`.
    #[allow(clippy::too_many_arguments)]
    pub fn tp_fold16(
        &mut self,
        fmt: TpExchange16,
        sum_out: *mut c_void,
        x: *mut c_void,
        first_f32: *const c_void,
        srcs: &[*const c_void],
        count: usize,
    ) -> HipResult<()> {
        if srcs.is_empty() && first_f32.is_null() || srcs.len() > 4 {
            return Err(hip_bridge::HipError::new(
                0,
                "tp_fold16 takes 1..=4 sources (plus an optional f32 first term)",
            ));
        }
        self.ensure_tp_exchange16_kernels(fmt)?;
        let count_val = i32::try_from(count)
            .map_err(|_| hip_bridge::HipError::new(0, "tp_fold16 count exceeds i32"))?;
        let nsrc = srcs.len() as i32;
        let mut s = [std::ptr::null::<c_void>(); 4];
        s[..srcs.len()].copy_from_slice(srcs);
        let mut params: Vec<*mut c_void> = vec![
            &sum_out as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &first_f32 as *const _ as *mut c_void,
            &s[0] as *const _ as *mut c_void,
            &s[1] as *const _ as *mut c_void,
            &s[2] as *const _ as *mut c_void,
            &s[3] as *const _ as *mut c_void,
            &nsrc as *const _ as *mut c_void,
            &count_val as *const _ as *mut c_void,
        ];
        let vec = count / 4;
        let block = 256u32;
        let grid = ((vec as u32).div_ceil(block)).max(1);
        let bytes = count * (2 * srcs.len() + 8);
        let name = fmt.fold_kernel();
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", name, bytes);
        let result =
            self.launch_maybe_blob(name, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut bb = hip_bridge::KernargBlob::new();
                bb.push_ptr(sum_out);
                bb.push_ptr(x);
                bb.push_ptr(first_f32);
                bb.push_ptr(s[0]);
                bb.push_ptr(s[1]);
                bb.push_ptr(s[2]);
                bb.push_ptr(s[3]);
                bb.push_i32(nsrc);
                bb.push_i32(count_val);
                bb
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    pub fn zero_f32(&mut self, x: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("zero_f32", kernels::ZERO_F32_SRC, "zero_f32")?;
        let xp = x.buf.as_ptr();
        let n = x.numel() as i32;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = (n as u32).div_ceil(block);
        self.launch_maybe_blob(
            "zero_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(n);
                b
            },
        )
    }
    /// Zero inactive rows of a 2D F32 tensor [rows, cols] row-major.
    /// `active_mask` lane bit i selects row i as active. Only inactive rows
    /// are written with exact +0.0f; active rows are left byte-identical.
    /// Full-mask callers skip the dispatch for exact parity. Supports up to
    /// 64 rows without unsafe shift. Allocation-free.
    pub fn zero_inactive_rows_f32(
        &mut self,
        data: &GpuTensor,
        rows: usize,
        cols: usize,
        active_mask: u64,
    ) -> HipResult<()> {
        let full_mask = if rows >= 64 {
            u64::MAX
        } else if rows == 0 {
            0u64
        } else {
            (1u64 << rows) - 1
        };
        if active_mask == full_mask {
            return Ok(());
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| hip_bridge::HipError::new(0, "zero_inactive_rows_f32 total overflow"))?;
        // If every inactive row is already zero, the caller could skip, but we
        // still need to guarantee the write for isolation; cheap no-op if mask==full.
        // Early exit if active_mask == 0 is handled by the kernel (zeros all rows)
        // but we still launch; the full-mask early return above already handled the
        // no-op case.
        self.bind_thread()?;
        self.ensure_kernel(
            "zero_inactive_rows_f32",
            kernels::ZERO_INACTIVE_ROWS_F32_SRC,
            "zero_inactive_rows_f32",
        )?;
        let dp = data.buf.as_ptr();
        let r = rows as i32;
        let c = cols as i32;
        let mask = active_mask;
        let mut params: Vec<*mut c_void> = vec![
            &dp as *const _ as *mut c_void,
            &r as *const _ as *mut c_void,
            &c as *const _ as *mut c_void,
            &mask as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = (total as u32).div_ceil(block);
        self.launch_maybe_blob(
            "zero_inactive_rows_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(dp);
                b.push_i32(r);
                b.push_i32(c);
                b.push_u64(mask);
                b
            },
        )
    }

    /// c = a * b (element-wise)
    pub fn mul_f32(&mut self, a: &GpuTensor, b: &GpuTensor, c: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("mul", kernels::MUL_SRC, "mul_f32")?;

        let n = a.numel() as i32;
        let a_ptr = a.buf.as_ptr();
        let b_ptr = b.buf.as_ptr();
        let c_ptr = c.buf.as_ptr();

        let mut params: Vec<*mut c_void> = vec![
            &a_ptr as *const _ as *mut c_void,
            &b_ptr as *const _ as *mut c_void,
            &c_ptr as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise_bytes(n as usize);
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", "mul_f32", bytes);
        let result = self.launch_maybe_blob(
            "mul_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(a_ptr);
                blob.push_ptr(b_ptr);
                blob.push_ptr(c_ptr);
                blob.push_i32(n);
                blob
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// out = silu(x)
    pub fn silu_f32(&mut self, x: &GpuTensor, out: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("silu", kernels::SILU_SRC, "silu_f32")?;

        let n = x.numel() as i32;
        let x_ptr = x.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let n_val = n;

        let mut params: [*mut c_void; 3] = [
            &x_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        self.launch_maybe_blob(
            "silu_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(x_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b
            },
        )
    }

    /// out = silu(gate) * up — fused to avoid intermediate buffer
    pub fn silu_mul_f32(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        out: &GpuTensor,
    ) -> HipResult<()> {
        self.silu_mul_launch(
            "silu_mul",
            kernels::SILU_MUL_SRC,
            "silu_mul_f32",
            gate,
            up,
            out,
        )
    }

    /// [`Gpu::silu_mul_f32`] of BF16-round-tripped gate and up, the result
    /// round-tripped too ([`Gpu::bf16_round_trip_f32`]'s rounding): the
    /// round trip / silu_mul / round trip sequence in one pass.
    pub fn silu_mul_bf16_rt_f32(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        out: &GpuTensor,
    ) -> HipResult<()> {
        self.silu_mul_launch(
            "qwen4_silu_mul",
            kernels::QWEN4_SILU_MUL_SRC,
            "silu_mul_bf16_rt_f32",
            gate,
            up,
            out,
        )
    }

    fn silu_mul_launch(
        &mut self,
        module: &str,
        source: &str,
        kernel: &'static str,
        gate: &GpuTensor,
        up: &GpuTensor,
        out: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(module, source, kernel)?;

        let n = gate.numel() as i32;
        let mut gate_ptr = gate.buf.as_ptr();
        let mut up_ptr = up.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_val = n;

        let mut params: Vec<*mut c_void> = vec![
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut up_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise_bytes(n as usize);
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", kernel, bytes);
        let result =
            self.launch_maybe_blob(kernel, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gate_ptr);
                b.push_ptr(up_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// [`Gpu::silu_mul_bf16_rt_f32`] of the shared expert's gate/up plus, for
    /// each of the first `selectors` tokens, the selector gate
    /// `selector[t] = sigmoid(bf16_round_trip(selector[t]))`, in one launch
    /// (bitwise the round trip / sigmoid / silu_mul launches).
    pub fn shared_expert_activation_bf16_f32(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        out: &GpuTensor,
        selector: &GpuTensor,
        selectors: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const KERNEL: &str = "shared_expert_activation_bf16_f32";
        self.ensure_kernel("qwen4_silu_mul", kernels::QWEN4_SILU_MUL_SRC, KERNEL)?;
        let n = gate.numel() as i32;
        let selectors = selectors as i32;
        let gate_ptr = gate.buf.as_ptr();
        let up_ptr = up.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let selector_ptr = selector.buf.as_ptr();
        let mut params: Vec<*mut c_void> = vec![
            &gate_ptr as *const _ as *mut c_void,
            &up_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &selector_ptr as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
            &selectors as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = (n.max(selectors) as u32).max(1).div_ceil(block);
        self.launch_maybe_blob(KERNEL, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(gate_ptr);
            b.push_ptr(up_ptr);
            b.push_ptr(out_ptr);
            b.push_ptr(selector_ptr);
            b.push_i32(n);
            b.push_i32(selectors);
            b
        })
    }

    /// In-place softmax over last dimension
    pub fn softmax_f32(&mut self, x: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("softmax", kernels::SOFTMAX_SRC, "softmax_f32")?;

        let rows = if x.shape.len() > 1 { x.shape[0] } else { 1 };
        let n = x.shape.last().copied().unwrap() as i32;

        let x_ptr = x.buf.as_ptr();
        let n_val = n;

        let mut params: Vec<*mut c_void> = vec![
            &x_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
        ];

        let block = 256u32.min(n as u32);
        let shared_mem = block * 4;

        // Graph-safe launch via launch_maybe_blob. Path B inserts this
        // call into the MoE forward path which gets captured under the
        // verify/HIPFIRE_GRAPH path; raw self.hip.launch_kernel would
        // capture stack-borne kernarg pointers that go dangling on replay.
        self.launch_maybe_blob(
            "softmax_f32",
            [rows as u32, 1, 1],
            [block, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(x_ptr);
                b.push_i32(n_val);
                b
            },
        )
    }

    /// Batched temperature-scaled softmax, out-of-place. For each of `rows`
    /// rows of width `vocab`, writes `probs[r] = softmax(logits[r] / temp)`
    /// into `probs` and leaves `logits` untouched.
    ///
    /// Mirrors the host `softmax_temp_into` (apply temp to each logit, max over
    /// scaled logits, exp(scaled - max), normalize). The GPU reduction order
    /// (tree) differs from the host sequential sum, so the result is
    /// DISTRIBUTION-parity with the host, NOT byte-identical. Users: the DFlash
    /// sampled path, and the routed-only softmax MoE prefill route (temp 1).
    pub fn softmax_temp_batched_into_f32(
        &mut self,
        logits: &GpuTensor,
        probs: &GpuTensor,
        vocab: usize,
        rows: usize,
        temp: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "softmax_temp_batched",
            kernels::SOFTMAX_TEMP_BATCHED_SRC,
            "softmax_temp_batched_f32",
        )?;

        let logits_ptr = logits.buf.as_ptr();
        let probs_ptr = probs.buf.as_ptr();
        let n_val = vocab as i32;
        let inv_t = 1.0f32 / temp;

        let mut params: Vec<*mut c_void> = vec![
            &logits_ptr as *const _ as *mut c_void,
            &probs_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
            &inv_t as *const _ as *mut c_void,
        ];

        let block = 256u32.min(vocab as u32).max(1);
        let shared_mem = block * 4;

        self.launch_maybe_blob(
            "softmax_temp_batched_f32",
            [rows as u32, 1, 1],
            [block, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(logits_ptr);
                b.push_ptr(probs_ptr);
                b.push_i32(n_val);
                b.push_f32(inv_t);
                b
            },
        )
    }

    /// Batched temperature-scaled softmax that ALSO emits, per row, the nucleus
    /// (top_p) threshold `tau_cut[r]` and kept mass `Z[r]` so the host can apply
    /// `p_i = (p_i >= tau_cut[r]) ? p_i / Z[r] : 0` (AR-equivalent nucleus
    /// truncation). `tau_cut` and `Z` must each be `[rows]`-shaped F32 tensors.
    ///
    /// `probs` is left as the FULL normalized softmax (the kernel does NOT
    /// truncate on-device; the host helper does, so the kernel stays a pure read
    /// plus two scalars). When `top_p >= 1.0` the nucleus phase is skipped and
    /// `tau_cut=0, Z=1` so host truncation is identity → byte-equivalent to
    /// `softmax_temp_batched_into_f32`.
    ///
    /// `tau_cut` is found by bisection over the mass predicate (no sort); see the
    /// kernel doc in `softmax_temp_batched.hip`. Distribution-parity (tree
    /// reduction), not byte-parity, to the host softmax — used on the DFlash
    /// sampled path.
    #[allow(clippy::too_many_arguments)]
    pub fn softmax_temp_topp_batched_into_f32(
        &mut self,
        logits: &GpuTensor,
        probs: &GpuTensor,
        tau_cut: &GpuTensor,
        z: &GpuTensor,
        vocab: usize,
        rows: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
        min_p: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "softmax_temp_topp_batched",
            kernels::SOFTMAX_TEMP_BATCHED_SRC,
            "softmax_temp_topp_batched_f32",
        )?;

        let logits_ptr = logits.buf.as_ptr();
        let probs_ptr = probs.buf.as_ptr();
        let tau_ptr = tau_cut.buf.as_ptr();
        let z_ptr = z.buf.as_ptr();
        let n_val = vocab as i32;
        let inv_t = 1.0f32 / temp;
        let top_p_val = top_p;
        let top_k_val = top_k as i32;
        let min_p_val = min_p;

        let mut params: Vec<*mut c_void> = vec![
            &logits_ptr as *const _ as *mut c_void,
            &probs_ptr as *const _ as *mut c_void,
            &tau_ptr as *const _ as *mut c_void,
            &z_ptr as *const _ as *mut c_void,
            &n_val as *const _ as *mut c_void,
            &inv_t as *const _ as *mut c_void,
            &top_p_val as *const _ as *mut c_void,
            &top_k_val as *const _ as *mut c_void,
            &min_p_val as *const _ as *mut c_void,
        ];

        // Wider block than the plain softmax (256): the nucleus bisection
        // re-reads the row ~20×, and the grid is only `rows` blocks (~31), so
        // a wider block puts more threads on each active CU to hide memory
        // latency. shared_mem auto-scales (one float per thread for the reduce).
        let block = 1024u32.min(vocab as u32).max(1);
        let shared_mem = block * 4;

        self.launch_maybe_blob(
            "softmax_temp_topp_batched_f32",
            [rows as u32, 1, 1],
            [block, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(logits_ptr);
                b.push_ptr(probs_ptr);
                b.push_ptr(tau_ptr);
                b.push_ptr(z_ptr);
                b.push_i32(n_val);
                b.push_f32(inv_t);
                b.push_f32(top_p_val);
                b.push_i32(top_k_val);
                b.push_f32(min_p_val);
                b
            },
        )
    }

    /// GPU-side RoPE (rotary positional embedding) applied in-place to Q and K.
    /// pos_buf: GPU buffer containing a single i32 position value.
    pub fn rope_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf: &DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        freq_base: f32,
    ) -> HipResult<()> {
        self.rope_scaled_f32(
            q,
            k,
            pos_buf,
            n_heads_q,
            n_heads_k,
            head_dim,
            freq_base,
            crate::rope::RopeLlama3::OFF,
        )
    }

    /// [`Self::rope_f32`] with the Llama-3 inverse-frequency remap.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_scaled_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf: &DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        freq_base: f32,
        llama3: crate::rope::RopeLlama3,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("rope", kernels::ROPE_SRC, "rope_f32")?;
        let func = &self.functions["rope_f32"];

        let q_ptr = q.buf.as_ptr();
        let k_ptr = k.buf.as_ptr();
        let pos_ptr = pos_buf.as_ptr();
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;
        let fb = freq_base;
        let (l3f, l3m, l3a) = (llama3.inv_factor, llama3.smooth_mul, llama3.smooth_add);

        let mut params: Vec<*mut c_void> = vec![
            &q_ptr as *const _ as *mut c_void,
            &k_ptr as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
            &l3f as *const _ as *mut c_void,
            &l3m as *const _ as *mut c_void,
            &l3a as *const _ as *mut c_void,
        ];

        let half = (head_dim / 2) as u32;
        let block = 256u32.min(half);
        let grid = (half + block - 1) / block;

        self.launch_maybe_blob(
            "rope_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(q_ptr);
                b.push_ptr(k_ptr);
                b.push_ptr(pos_ptr);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_f32(fb);
                b.push_f32(l3f);
                b.push_f32(l3m);
                b.push_f32(l3a);
                b
            },
        )
    }

    /// Batched RoPE: apply to [batch_size] positions in one launch.
    /// q: [batch_size × q_dim], k: [batch_size × kv_dim].
    /// positions: GPU buffer of [batch_size] i32 position indices.
    pub fn rope_batched_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        freq_base: f32,
        batch_size: usize,
    ) -> HipResult<()> {
        self.rope_batched_scaled_f32(
            q,
            k,
            positions,
            n_heads_q,
            n_heads_k,
            head_dim,
            freq_base,
            batch_size,
            crate::rope::RopeLlama3::OFF,
        )
    }

    /// [`Self::rope_batched_f32`] with the Llama-3 inverse-frequency remap.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batched_scaled_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        freq_base: f32,
        batch_size: usize,
        llama3: crate::rope::RopeLlama3,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if batch_size > GRID_Y_ROW_CHUNK {
            let (q_row, k_row) = (n_heads_q * head_dim * 4, n_heads_k * head_dim * 4);
            for (r0, rows) in grid_y_row_chunks(batch_size) {
                self.rope_batched_scaled_f32(
                    &rows_tensor(q, r0, rows, q_row),
                    &rows_tensor(k, r0, rows, k_row),
                    &rows_tensor(positions, r0, rows, 4),
                    n_heads_q,
                    n_heads_k,
                    head_dim,
                    freq_base,
                    rows,
                    llama3,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "rope_batched",
            kernels::ROPE_BATCHED_SRC,
            "rope_batched_f32",
        )?;
        let mut q_ptr = q.buf.as_ptr();
        let mut k_ptr = k.buf.as_ptr();
        let mut pos_ptr = positions.buf.as_ptr();
        let mut nhq = n_heads_q as i32;
        let mut nhk = n_heads_k as i32;
        let mut hd = head_dim as i32;
        let mut fb = freq_base;
        let mut bs = batch_size as i32;
        let (mut l3f, mut l3m, mut l3a) = (llama3.inv_factor, llama3.smooth_mul, llama3.smooth_add);
        let mut params: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut k_ptr as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut nhq as *mut _ as *mut c_void,
            &mut nhk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut l3f as *mut _ as *mut c_void,
            &mut l3m as *mut _ as *mut c_void,
            &mut l3a as *mut _ as *mut c_void,
        ];
        let half = (head_dim / 2) as u32;
        let block = 256u32.min(half);
        let grid_x = (half + block - 1) / block;
        self.launch_maybe_blob(
            "rope_batched_f32",
            [grid_x, batch_size as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(q_ptr);
                b.push_ptr(k_ptr);
                b.push_ptr(pos_ptr);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_f32(fb);
                b.push_i32(bs);
                b.push_f32(l3f);
                b.push_f32(l3m);
                b.push_f32(l3a);
                b
            },
        )
    }

    // ── DeltaNet ops (feature-gated) ─────────────────────────────────────

    /// Partial interleaved RoPE for Qwen3.5 full attention layers.
    #[cfg(feature = "deltanet")]
    /// Single-token RoPE. `pos_buf` is a device buffer holding one i32 position
    /// value (graph-capture-safe: the pointer is stable, content updated before replay).
    pub fn rope_partial_interleaved_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf: &hip_bridge::DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // RoPE convention for Qwen3.5 partial rotary: HF
        // `transformers/models/qwen3_5/modeling_qwen3_5.py:573-579` uses
        // `rotate_half` — pairs are (i, i + n_rot/2), NOT (2i, 2i+1).
        // hipfire-quantize does NOT permute Q/K weights at quantize time, so
        // the half-split kernel below is the mathematically-correct match for
        // HF-converted weights and is the DEFAULT since 2026-05-12. The legacy
        // interleaved kernel produced a ~0.4 nat engine-drift floor on Qwen3.5
        // models (docs/plans/qwen35-mq4-quality-gap.md §"RoPE convention
        // probe / halfsplit fix") and is retained behind
        // HIPFIRE_ROPE_INTERLEAVED_LEGACY=1 for any caller that needs
        // bit-for-bit reproduction of pre-flip outputs (legacy regression
        // probes, comparisons to historical benches).
        //
        // Function name kept as `rope_partial_interleaved_f32` to avoid a
        // workspace-wide rename in this commit; the dispatched kernel is now
        // `rope_partial_halfsplit_f32` by default.
        let legacy = self.flags.rope_interleaved_legacy;
        let (src, entry) = if legacy {
            (
                kernels::ROPE_PARTIAL_INTERLEAVED_SRC,
                "rope_partial_interleaved_f32",
            )
        } else {
            (
                kernels::ROPE_PARTIAL_HALFSPLIT_SRC,
                "rope_partial_halfsplit_f32",
            )
        };
        let cache_key = if legacy {
            "rope_partial_interleaved"
        } else {
            "rope_partial_halfsplit"
        };
        // gfx1201/gfx1151 decode: one workgroup per head instead of one wave looping
        // over all heads (bit-identical; each workgroup owns its head).
        let headgrid = !legacy && self.flags.g12_dec_norm_enabled();
        let (src, entry, cache_key) = if headgrid {
            (
                kernels::ROPE_PARTIAL_HALFSPLIT_HEADGRID_SRC,
                "rope_partial_halfsplit_f32_headgrid",
                "rope_partial_halfsplit_f32_headgrid",
            )
        } else {
            (src, entry, cache_key)
        };
        self.ensure_kernel(cache_key, src, entry)?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;
        let nr = n_rot as i32;
        let fb = freq_base;
        let n_pairs = (n_rot / 2) as u32;
        let block = 32u32.min(n_pairs);
        let grid_y = if headgrid {
            (n_heads_q + n_heads_k) as u32
        } else {
            1
        };
        let grid = [(n_pairs + block - 1) / block, grid_y, 1];
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim);
        let timer = crate::profile::begin_timer(&self.hip, "rope", entry, bytes);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nr as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
        ];
        let result = self.launch_maybe_blob(entry, grid, [block, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(qp);
            b.push_ptr(kp);
            b.push_ptr(pp);
            b.push_i32(nhq);
            b.push_i32(nhk);
            b.push_i32(hd);
            b.push_i32(nr);
            b.push_f32(fb);
            b
        });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// LFM3 zero-tail partial RoPE (`full_attention` layers,
    /// partial_rotary_factor < 1.0): rotates pairs (d, d + head_dim/2) for
    /// d < rope_angles with freq base^(-2d/head_dim) — HF
    /// modeling_lfm3.py `compute_default_rope_parameters`. Dims in
    /// [rope_angles, head_dim/2) and their rotate_half partners pass through.
    /// `rope_partial_halfsplit_f32` cannot express this layout (see the
    /// kernel header); full-rotary layers (partial = 1.0) keep the halfsplit
    /// kernel, where the two coincide.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_zero_tail_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf: &hip_bridge::DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        rope_angles: usize,
        freq_base: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "rope_zero_tail",
            kernels::ROPE_ZERO_TAIL_SRC,
            "rope_zero_tail_f32",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;
        let ra = rope_angles as i32;
        let fb = freq_base;
        let n_pairs = rope_angles as u32;
        let block = 32u32.min(n_pairs).max(1);
        let grid = [(n_pairs + block - 1) / block, 1, 1];
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim);
        let timer = crate::profile::begin_timer(&self.hip, "rope", "rope_zero_tail_f32", bytes);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &ra as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
        ];
        let result = self.launch_maybe_blob(
            "rope_zero_tail_f32",
            grid,
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(pp);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_i32(ra);
                b.push_f32(fb);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Kernarg image for `rope_zero_tail_batched_f32`: the `q`, `k`, and
    /// `positions` pointers, then the seven scalars `n_heads_q`, `n_heads_k`,
    /// `head_dim`, `rope_angles`, `freq_base`, `batch_size`, `pos_offset`
    /// (52 explicit bytes; the launch funnel pads the blob to 16 B, so 64 B
    /// are recorded). Shared with the replay contract test
    /// (`lfm3_zero_tail_batched_effect_contracts`) so the production builder
    /// is the code under test (HIPF-1629, review HIPF-1628 S1).
    #[cfg(any(feature = "deltanet", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope_zero_tail_batched_blob(
        qp: *mut c_void,
        kp: *mut c_void,
        pp: *mut c_void,
        nhq: i32,
        nhk: i32,
        hd: i32,
        ra: i32,
        fb: f32,
        bs: i32,
        po: i32,
    ) -> hip_bridge::KernargBlob {
        let mut b = hip_bridge::KernargBlob::new();
        b.push_ptr(qp);
        b.push_ptr(kp);
        b.push_ptr(pp);
        b.push_i32(nhq);
        b.push_i32(nhk);
        b.push_i32(hd);
        b.push_i32(ra);
        b.push_f32(fb);
        b.push_i32(bs);
        b.push_i32(po);
        b
    }

    /// Batched per-row twin of [`Self::rope_zero_tail_f32`] (LFM3
    /// `full_attention` layers): one workgroup per row `b` rotates that row
    /// at `positions[b] + pos_offset`. `q` and `k` are contiguous
    /// `[batch_size, n_heads, head_dim]`; `positions` holds `batch_size`
    /// i32. Each row agrees with `rope_zero_tail_f32` at the same position
    /// (bit-equal or within 1 ULP). `pos_offset` carries
    /// `kv_cache.compact_offset` so post-eviction rows rotate at absolute
    /// phase; pass 0 when there is no compaction.
    ///
    /// A recorded (Redline) launch fixes `pos_offset` at record time: the
    /// offset is a kernarg scalar baked into the tape, so a tape recorded at
    /// one compaction offset replays at that offset — re-record when the
    /// offset changes. Untested paths: the grid-Y row split above
    /// `GRID_Y_ROW_CHUNK` (batch above 65536 rows) and effective positions
    /// above about 2340 (the parity oracle covers positions up to 2336).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_zero_tail_f32_batched(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        rope_angles: usize,
        freq_base: f32,
        batch_size: usize,
        pos_offset: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // The kernel pairs (d, d + head_dim/2) for d < rope_angles; more
        // angles than half the head would overlap pairs.
        debug_assert!(rope_angles <= head_dim / 2);
        if batch_size > GRID_Y_ROW_CHUNK {
            let (q_row, k_row) = (n_heads_q * head_dim * 4, n_heads_k * head_dim * 4);
            for (r0, rows) in grid_y_row_chunks(batch_size) {
                self.rope_zero_tail_f32_batched(
                    &rows_tensor(q, r0, rows, q_row),
                    &rows_tensor(k, r0, rows, k_row),
                    &rows_tensor(positions, r0, rows, 4),
                    n_heads_q,
                    n_heads_k,
                    head_dim,
                    rope_angles,
                    freq_base,
                    rows,
                    pos_offset,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "rope_zero_tail_batched",
            kernels::ROPE_ZERO_TAIL_BATCHED_SRC,
            "rope_zero_tail_batched_f32",
        )?;
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut pp = positions.buf.as_ptr();
        let mut nhq = n_heads_q as i32;
        let mut nhk = n_heads_k as i32;
        let mut hd = head_dim as i32;
        let mut ra = rope_angles as i32;
        let mut fb = freq_base;
        let mut bs = batch_size as i32;
        let mut po = pos_offset;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nhq as *mut _ as *mut c_void,
            &mut nhk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ra as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let shared_bytes = 2 * rope_angles as u32 * std::mem::size_of::<f32>() as u32;
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim) * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "rope", "rope_zero_tail_batched_f32", bytes);
        let result = self.launch_maybe_blob(
            "rope_zero_tail_batched_f32",
            [1, batch_size as u32, 1],
            [block, 1, 1],
            shared_bytes,
            &mut params,
            || Self::rope_zero_tail_batched_blob(qp, kp, pp, nhq, nhk, hd, ra, fb, bs, po),
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Exact gfx1100 Qwen3.6 full-attention preparation. Replaces the
    /// dependent deinterleave, Q RMS, K RMS, and partial half-split RoPE
    /// dispatches with one head-local launch. Admission is enforced by the
    /// architecture layer; this launcher exposes only the fixed 16Q/2K,
    /// 16Q/4K, and 24Q/4K, head_dim=256, n_rot=64 shapes.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_fa_prep_gfx1100(
        &mut self,
        q_interleaved: &GpuTensor,
        q: &GpuTensor,
        gate: &GpuTensor,
        k: &GpuTensor,
        q_weight: &GpuTensor,
        k_weight: &GpuTensor,
        pos_buf: &hip_bridge::DeviceBuffer,
        eps: f32,
        freq_base: f32,
        n_heads: usize,
        n_kv_heads: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if !matches!((n_heads, n_kv_heads), (16, 2) | (16, 4) | (24, 4)) {
            return Err(hip_bridge::HipError::new(
                1,
                "fused FA prep requires 16Q/2K, 16Q/4K, or 24Q/4K heads",
            ));
        }
        let (module, src, kernel) = if n_heads == 24 {
            if self.arch_caps.is_gfx1100() {
                (
                    "qwen36_27b_fa_prep_gfx1100",
                    kernels::qwen36_27b_fa_prep_gfx1100_src(),
                    "qwen36_27b_fa_prep_gfx1100",
                )
            } else if self.arch_caps.is_gfx1201() {
                (
                    "qwen36_27b_fa_prep_gfx1201",
                    kernels::qwen36_27b_fa_prep_gfx1201_src(),
                    "qwen36_27b_fa_prep_gfx1201",
                )
            } else {
                return Err(hip_bridge::HipError::new(
                    1,
                    "24Q/4K fused FA prep is certified only on gfx1100 and gfx1201",
                ));
            }
        } else if self.arch_caps.is_gfx1201() {
            (
                "qwen35_fa_prep_gfx1201",
                kernels::QWEN35_FA_PREP_GFX1201_SRC,
                "qwen35_fa_prep_gfx1201",
            )
        } else if self.arch_caps.is_gfx1151() {
            (
                "qwen35_fa_prep_gfx1151",
                kernels::QWEN35_FA_PREP_GFX1151_SRC,
                "qwen35_fa_prep_gfx1151",
            )
        } else {
            (
                "qwen35_fa_prep_gfx1100",
                kernels::QWEN35_FA_PREP_GFX1100_SRC,
                "qwen35_fa_prep_gfx1100",
            )
        };
        self.ensure_kernel(module, src, kernel)?;

        let qip = q_interleaved.buf.as_ptr();
        let qp = q.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let qwp = q_weight.buf.as_ptr();
        let kwp = k_weight.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let ep = eps;
        let fb = freq_base;
        let mut params: Vec<*mut c_void> = vec![
            &qip as *const _ as *mut c_void,
            &qp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &qwp as *const _ as *mut c_void,
            &kwp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
        ];
        let bytes = (n_heads * 256 * 3 + n_kv_heads * 256 * 2 + (n_heads + n_kv_heads) * 256) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "fused", kernel, bytes);
        let result = self.launch_maybe_blob(
            kernel,
            [(n_heads + n_kv_heads) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qip);
                b.push_ptr(qp);
                b.push_ptr(gp);
                b.push_ptr(kp);
                b.push_ptr(qwp);
                b.push_ptr(kwp);
                b.push_ptr(pp);
                b.push_f32(ep);
                b.push_f32(fb);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// gfx1100 twin of [`Self::qwen35_fa_prep_gfx1100`] with a folded Q8_0
    /// KV-cache epilogue: the K workgroups quantize their finished rope'd row
    /// into `k_cache` and `n_kv_heads` extra tail workgroups
    /// quantize `v_src` into `v_cache`, replacing one
    /// `kv_cache_write_q8_0_pair` launch per full-attention layer. Cache bytes
    /// are bit-identical to the pair writer (same quantizer expressions on the
    /// same values). Certified shape only: 16Q/4K, head_dim 256, single token.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_fa_prep_kvwrite_gfx1100(
        &mut self,
        q_interleaved: &GpuTensor,
        q: &GpuTensor,
        gate: &GpuTensor,
        k: &GpuTensor,
        v_src: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        q_weight: &GpuTensor,
        k_weight: &GpuTensor,
        pos_buf: &hip_bridge::DeviceBuffer,
        eps: f32,
        freq_base: f32,
        n_heads: usize,
        n_kv_heads: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if !matches!((n_heads, n_kv_heads), (16, 4)) {
            return Err(hip_bridge::HipError::new(
                1,
                "fused FA prep + KV fold requires the certified 16Q/4K shape",
            ));
        }
        if !(self.arch_caps.is_gfx1100()
            || (self.arch_caps.is_gfx1101()
                && hipfire_config::developer_var("HIPFIRE_GFX1101_GFX1100_CAMPAIGN").as_deref()
                    == Ok("1")))
        {
            return Err(hip_bridge::HipError::new(
                1,
                "fused FA prep + KV fold is certified only on gfx1100",
            ));
        }
        const KERNEL: &str = "qwen35_fa_prep_kvwrite_gfx1100";
        self.ensure_kernel(KERNEL, kernels::QWEN35_FA_KVWRITE_GFX1100_SRC, KERNEL)?;

        let qip = q_interleaved.buf.as_ptr();
        let qp = q.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vs = v_src.buf.as_ptr();
        let kc = k_cache.buf.as_ptr();
        let vc = v_cache.buf.as_ptr();
        let qwp = q_weight.buf.as_ptr();
        let kwp = k_weight.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let ep = eps;
        let fb = freq_base;
        let mut params: Vec<*mut c_void> = vec![
            &qip as *const _ as *mut c_void,
            &qp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vs as *const _ as *mut c_void,
            &kc as *const _ as *mut c_void,
            &vc as *const _ as *mut c_void,
            &qwp as *const _ as *mut c_void,
            &kwp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
        ];
        let bytes = (n_heads * 256 * 3 + n_kv_heads * 256 * 2 + (n_heads + n_kv_heads) * 256) * 4
            + crate::profile::kv_cache_write_q8_0_bytes(n_kv_heads, 256) * 2;
        let timer = crate::profile::begin_timer(&self.hip, "fused", KERNEL, bytes);
        let result = self.launch_maybe_blob(
            KERNEL,
            [(n_heads + 2 * n_kv_heads) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qip);
                b.push_ptr(qp);
                b.push_ptr(gp);
                b.push_ptr(kp);
                b.push_ptr(vs);
                b.push_ptr(kc);
                b.push_ptr(vc);
                b.push_ptr(qwp);
                b.push_ptr(kwp);
                b.push_ptr(pp);
                b.push_f32(ep);
                b.push_f32(fb);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Full GPT-J **interleaved** RoPE — rotates pairs (2i, 2i+1) of the first
    /// `n_rot` dims. Matches HF Cohere2's `rotate_half` (`x1=x[..., ::2]`,
    /// `x2=x[..., 1::2]`, `rot=cat(-x2, x1)`), which is explicitly *different
    /// from Llama*. Unlike `rope_partial_interleaved_f32` — which despite its
    /// name dispatches the HALF-SPLIT kernel by default and only interleaves
    /// under `HIPFIRE_ROPE_INTERLEAVED_LEGACY=1` — this ALWAYS dispatches the
    /// interleaved kernel with no global flag, so it is safe alongside
    /// half-split callers (Qwen3.5) in a shared daemon. Pass `n_rot = head_dim`
    /// for full rotary (Cohere2 has no partial_rotary_factor). arch_id 12.
    #[cfg(feature = "deltanet")]
    pub fn rope_interleaved_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf: &hip_bridge::DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "rope_partial_interleaved",
            kernels::ROPE_PARTIAL_INTERLEAVED_SRC,
            "rope_partial_interleaved_f32",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;
        let nr = n_rot as i32;
        let fb = freq_base;
        let n_pairs = (n_rot / 2) as u32;
        let block = 32u32.min(n_pairs);
        let grid = [(n_pairs + block - 1) / block, 1, 1];
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim);
        let timer =
            crate::profile::begin_timer(&self.hip, "rope", "rope_partial_interleaved_f32", bytes);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nr as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
        ];
        let result = self.launch_maybe_blob(
            "rope_partial_interleaved_f32",
            grid,
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(pp);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_i32(nr);
                b.push_f32(fb);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched partial-interleaved RoPE. Each batch row reads its absolute
    /// position from positions[b] and rotates the first n_rot dims of every
    /// Q and K head. Q/K are [batch_size × n_heads × head_dim] row-major.
    /// Byte-exact with rope_partial_interleaved_f32 at batch_size=1.
    #[cfg(feature = "deltanet")]
    pub fn rope_partial_interleaved_f32_batched(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
        batch_size: usize,
        // Added to each positions[b] for the RoPE angle only (the caller's KV-write
        // keeps the raw physical positions). Pass kv_cache.compact_offset so batched
        // Q/K rotate at absolute phase after eviction/compaction; pass 0 when there
        // is no compaction (the common case) — it's a literal no-op offset then.
        pos_offset: i32,
    ) -> HipResult<()> {
        self.rope_partial_halfsplit_capture_f32_batched(
            Some(q),
            k,
            positions,
            n_heads_q,
            n_heads_k,
            head_dim,
            n_rot,
            freq_base,
            batch_size,
            pos_offset,
            None,
        )
    }

    /// [`Self::rope_partial_interleaved_f32_batched`] with two generalizations that are
    /// runtime arguments of the one halfsplit kernel (`rope_partial_halfsplit_batched_f32`),
    /// both off for every other caller:
    ///
    /// * `q = None` is a K-only launch (requires `n_heads_q == 0`; the kernel then never
    ///   reads or writes Q).
    /// * `angles = Some(table)` additionally stores the exact `cosf`/`sinf` floats the rotation
    ///   consumes, per row `[n_rot]` f32: `cos[0..n_rot/2]` then `sin[n_rot/2..n_rot]`
    ///   (A3B F5 PM Q prep, `fa_qprep_pm`, rotates Q by this same table). K arithmetic is
    ///   unchanged. Requires the non-legacy half-split kernel and `table` of at least
    ///   `batch_size * n_rot * 4` bytes. The kernel always receives the table pointer
    ///   explicitly (null when `None`).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_partial_halfsplit_capture_f32_batched(
        &mut self,
        q: Option<&GpuTensor>,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
        batch_size: usize,
        pos_offset: i32,
        angles: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if q.is_none() && n_heads_q != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "rope_partial_halfsplit_capture_f32_batched: a K-only launch (q = None) requires n_heads_q == 0",
            ));
        }
        if let Some(table) = angles {
            if self.flags.rope_interleaved_legacy {
                return Err(hip_bridge::HipError::new(
                    0,
                    "rope_partial_halfsplit_capture_f32_batched: angle capture requires the half-split kernel (HIPFIRE_ROPE_INTERLEAVED_LEGACY is set)",
                ));
            }
            let need = batch_size
                .checked_mul(n_rot)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| {
                    hip_bridge::HipError::new(
                        0,
                        "rope_partial_halfsplit_capture_f32_batched: angle table extent overflow",
                    )
                })?;
            if table.buf.size() < need {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "rope_partial_halfsplit_capture_f32_batched: angle table needs {need} bytes, has {}",
                        table.buf.size()
                    ),
                ));
            }
        }
        if batch_size > GRID_Y_ROW_CHUNK {
            let (q_row, k_row) = (n_heads_q * head_dim * 4, n_heads_k * head_dim * 4);
            for (r0, rows) in grid_y_row_chunks(batch_size) {
                let q_rows = q.map(|q| rows_tensor(q, r0, rows, q_row));
                let angle_rows = angles.map(|t| rows_tensor(t, r0, rows, n_rot * 4));
                self.rope_partial_halfsplit_capture_f32_batched(
                    q_rows.as_ref(),
                    &rows_tensor(k, r0, rows, k_row),
                    &rows_tensor(positions, r0, rows, 4),
                    n_heads_q,
                    n_heads_k,
                    head_dim,
                    n_rot,
                    freq_base,
                    rows,
                    pos_offset,
                    angle_rows.as_ref(),
                )?;
            }
            return Ok(());
        }
        // Halfsplit is the default since 2026-05-12; HIPFIRE_ROPE_INTERLEAVED_LEGACY=1
        // restores the pre-flip interleaved kernel for legacy reproducibility.
        // Function name retained for source-tree stability; the dispatched
        // kernel is halfsplit by default. See sibling
        // `rope_partial_interleaved_f32` for the rationale.
        let legacy = self.flags.rope_interleaved_legacy;
        let (cache_key, src, entry) = if legacy {
            (
                "rope_partial_interleaved_batched",
                kernels::ROPE_PARTIAL_INTERLEAVED_BATCHED_SRC,
                "rope_partial_interleaved_batched_f32",
            )
        } else {
            (
                "rope_partial_halfsplit_batched",
                kernels::ROPE_PARTIAL_HALFSPLIT_BATCHED_SRC,
                "rope_partial_halfsplit_batched_f32",
            )
        };
        self.ensure_kernel(cache_key, src, entry)?;
        // K-only: the Q pointer is never dereferenced (n_heads_q == 0); alias K.
        let mut qp = q.unwrap_or(k).buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut pp = positions.buf.as_ptr();
        let mut nhq = n_heads_q as i32;
        let mut nhk = n_heads_k as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut fb = freq_base;
        let mut bs = batch_size as i32;
        let mut po = pos_offset;
        // Explicit trailing kernarg of the half-split kernel: the angle table, or null.
        let mut ap: *mut c_void = angles.map_or(std::ptr::null_mut(), |t| t.buf.as_ptr());
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nhq as *mut _ as *mut c_void,
            &mut nhk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
        ];
        if !legacy {
            params.push(&mut ap as *mut _ as *mut c_void);
        }
        let n_pairs = (n_rot / 2) as u32;
        let (grid_x, block, shared_bytes) = if legacy {
            let block = 32u32.min(n_pairs);
            ((n_pairs + block - 1) / block, block, 0)
        } else {
            (1, 256, 2 * n_pairs * std::mem::size_of::<f32>() as u32)
        };
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim) * batch_size;
        let timer = crate::profile::begin_timer(&self.hip, "rope", entry, bytes);
        let result = self.launch_maybe_blob(
            entry,
            [grid_x, batch_size as u32, 1],
            [block, 1, 1],
            shared_bytes,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(pp);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_i32(nr);
                b.push_f32(fb);
                b.push_i32(bs);
                b.push_i32(po);
                if !legacy {
                    b.push_ptr(ap);
                }
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// 3D mrope, half-split. `pos_buf3` holds exactly 3 i32: (t, h, w).
    /// `section` is `mrope_section`; only [1] and [2] are needed by the
    /// kernel (T is the fallback axis).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_mrope_halfsplit_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf3: &hip_bridge::DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
        section: [usize; 3],
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "rope_mrope_halfsplit_f32",
            kernels::ROPE_MROPE_HALFSPLIT_SRC,
            "rope_mrope_halfsplit_f32",
        )?;
        let func = &self.functions["rope_mrope_halfsplit_f32"];
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut pp = pos_buf3.as_ptr();
        let mut nhq = n_heads_q as i32;
        let mut nhk = n_heads_k as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut fb = freq_base;
        let mut sh = section[1] as i32;
        let mut sw = section[2] as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nhq as *mut _ as *mut c_void,
            &mut nhk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut sh as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
        ];
        let half = (n_rot / 2) as u32;
        let block = 64u32;
        let grid = half.div_ceil(block);
        unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// Batched 3D mrope, half-split. `positions` is `[batch_size][3]` i32.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_mrope_halfsplit_f32_batched(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &hip_bridge::DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
        batch_size: usize,
        pos_offset: i32,
        section: [usize; 3],
    ) -> HipResult<()> {
        self.bind_thread()?;
        if batch_size > GRID_Y_ROW_CHUNK {
            let (q_row, k_row) = (n_heads_q * head_dim * 4, n_heads_k * head_dim * 4);
            for (r0, rows) in grid_y_row_chunks(batch_size) {
                self.rope_mrope_halfsplit_f32_batched(
                    &rows_tensor(q, r0, rows, q_row),
                    &rows_tensor(k, r0, rows, k_row),
                    &rows_buffer(positions, r0, rows, 3 * 4),
                    n_heads_q,
                    n_heads_k,
                    head_dim,
                    n_rot,
                    freq_base,
                    rows,
                    pos_offset,
                    section,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "rope_mrope_halfsplit_batched_f32",
            kernels::ROPE_MROPE_HALFSPLIT_BATCHED_SRC,
            "rope_mrope_halfsplit_batched_f32",
        )?;
        let func = &self.functions["rope_mrope_halfsplit_batched_f32"];
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut pp = positions.as_ptr();
        let mut nhq = n_heads_q as i32;
        let mut nhk = n_heads_k as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut fb = freq_base;
        let mut bs = batch_size as i32;
        let mut po = pos_offset;
        let mut sh = section[1] as i32;
        let mut sw = section[2] as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nhq as *mut _ as *mut c_void,
            &mut nhk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut sh as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
        ];
        let half = (n_rot / 2) as u32;
        let block = 64u32;
        let grid = half.div_ceil(block);
        unsafe {
            self.hip.launch_kernel(
                func,
                [grid, batch_size as u32, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// Batched GPT-J **interleaved** RoPE — always dispatches the interleaved
    /// batched kernel (no legacy flag), the batched twin of `rope_interleaved_f32`.
    /// For Cohere2 sliding layers in batched prefill; pos_offset = 0 (prefill
    /// does no KV compaction). arch_id 12.
    #[cfg(feature = "deltanet")]
    pub fn rope_interleaved_f32_batched(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if batch_size > GRID_Y_ROW_CHUNK {
            let (q_row, k_row) = (n_heads_q * head_dim * 4, n_heads_k * head_dim * 4);
            for (r0, rows) in grid_y_row_chunks(batch_size) {
                self.rope_interleaved_f32_batched(
                    &rows_tensor(q, r0, rows, q_row),
                    &rows_tensor(k, r0, rows, k_row),
                    &rows_tensor(positions, r0, rows, 4),
                    n_heads_q,
                    n_heads_k,
                    head_dim,
                    n_rot,
                    freq_base,
                    rows,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "rope_partial_interleaved_batched",
            kernels::ROPE_PARTIAL_INTERLEAVED_BATCHED_SRC,
            "rope_partial_interleaved_batched_f32",
        )?;
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut pp = positions.buf.as_ptr();
        let mut nhq = n_heads_q as i32;
        let mut nhk = n_heads_k as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut fb = freq_base;
        let mut bs = batch_size as i32;
        let mut po = 0i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nhq as *mut _ as *mut c_void,
            &mut nhk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
        ];
        let n_pairs = (n_rot / 2) as u32;
        let block = 32u32.min(n_pairs);
        let grid_x = (n_pairs + block - 1) / block;
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim) * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "rope",
            "rope_partial_interleaved_batched_f32",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "rope_partial_interleaved_batched_f32",
            [grid_x, batch_size as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(pp);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_i32(nr);
                b.push_f32(fb);
                b.push_i32(bs);
                b.push_i32(po);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// 2-D spatial RoPE with precomputed per-patch cos/sin tables.
    ///
    /// Used by the dots.ocr (Qwen2-VL family) vision tower. Applies a
    /// halfsplit rotation in-place to Q and K — pairs `(d, d + head_dim/2)`
    /// of each head are rotated by `cos[patch, d] / sin[patch, d]` from
    /// the precomputed tables.
    ///
    /// # Arguments
    ///
    /// - `q`: `[n_patches, n_heads_q, head_dim]` row-major, f32.
    /// - `k`: `[n_patches, n_heads_k, head_dim]` row-major, f32. For
    ///   vision attention `n_heads_q == n_heads_k` (no GQA in
    ///   `DotsVisionTransformer`).
    /// - `cos_table` / `sin_table`: `[n_patches, head_dim]` f32 each.
    ///   Built by `hipfire_arch_dots_ocr::rope::build_rope_2d_tables`
    ///   on the host and uploaded once per image. The second half of
    ///   each row is a copy of the first half (the quarter-repeat
    ///   invariant from `apply_rotary_pos_emb_vision`), but the kernel
    ///   reads `cos[patch, e]` / `sin[patch, e]` independently so the
    ///   same kernel works for any "halfsplit + per-position tables"
    ///   case.
    /// - `head_dim`: must be even (halfsplit requires `head_dim/2`
    ///   pairs).
    ///
    /// # See also
    ///
    /// - `kernels/src/rope_2d_halfsplit.hip` — kernel source.
    /// - `crates/hipfire-arch-dots-ocr/src/rope.rs::build_rope_2d_tables`
    ///   — host-side cos/sin builder.
    /// - docs/plans/dots-ocr-prd.md §1.6 — algorithm spec.
    pub fn rope_2d_halfsplit_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        cos_table: &GpuTensor,
        sin_table: &GpuTensor,
        n_patches: usize,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // The dots.ocr 2-D RoPE layout (`[hc, wc, hc, wc]` quarter-
        // repeat) requires head_dim to split into four equal quarters;
        // `head_dim % 4 == 0` is the load-bearing constraint, not just
        // evenness. Match the `rope::build_rope_2d_tables` panic.
        assert!(
            head_dim % 4 == 0,
            "rope_2d_halfsplit_f32: head_dim={head_dim} must be a multiple of 4 \
             (the dots.ocr quarter-repeat layout splits head_dim into [hc, wc, hc, wc])",
        );
        assert!(
            n_patches > 0,
            "rope_2d_halfsplit_f32: n_patches must be > 0"
        );
        assert!(
            n_heads_q > 0 || n_heads_k > 0,
            "rope_2d_halfsplit_f32: must rotate at least one of Q/K"
        );
        self.ensure_kernel(
            "rope_2d_halfsplit",
            kernels::ROPE_2D_HALFSPLIT_SRC,
            "rope_2d_halfsplit_f32",
        )?;

        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let cp = cos_table.buf.as_ptr();
        let sp = sin_table.buf.as_ptr();
        let np = n_patches as i32;
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;

        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &np as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
        ];

        let half = (head_dim / 2) as u32;
        let max_heads = n_heads_q.max(n_heads_k) as u32;
        // Grid: (n_patches, max_heads, 1), block: (head_dim/2, 1, 1).
        // For dots.ocr's 19520 patches × 12 heads × 64 threads per
        // block this is ~234k blocks of 64 threads — large but fine
        // on RDNA.
        let grid = [n_patches as u32, max_heads, 1];
        let block = [half, 1, 1];
        // Bytes-touched estimate for the profile timer: Q+K reads/writes
        // + cos/sin reads. Each thread touches 2 q/k entries and 2
        // cos/sin entries (cd, ce, sd, se).
        let max_heads_us = n_heads_q.max(n_heads_k);
        let bytes = (n_patches * max_heads_us * head_dim * 4 * 2)  // Q+K RMW
                  + (n_patches * head_dim * 4 * 2); // cos+sin reads
        let timer =
            crate::profile::begin_timer(&self.hip, "rope_2d", "rope_2d_halfsplit_f32", bytes);
        let result =
            self.launch_maybe_blob("rope_2d_halfsplit_f32", grid, block, 0, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(cp);
                b.push_ptr(sp);
                b.push_i32(np);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Split a fused interleaved `[n_patches, 3 * hidden]` QKV buffer
    /// into three separate `[n_patches, hidden]` Q, K, V buffers.
    /// Used by the dots.ocr vision encoder when feeding the
    /// non-causal `attention_dflash_f32` kernel (which expects Q/K/V
    /// as separate flat buffers).
    ///
    /// `hidden` here is `n_heads * head_dim` — the second axis of each
    /// of Q, K, V within the fused buffer.
    pub fn qkv_split_interleaved_f32(
        &mut self,
        qkv: &GpuTensor,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        n_patches: usize,
        hidden: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            n_patches > 0,
            "qkv_split_interleaved_f32: n_patches must be > 0"
        );
        assert!(hidden > 0, "qkv_split_interleaved_f32: hidden must be > 0");
        self.ensure_kernel(
            "qkv_split_interleaved",
            kernels::QKV_SPLIT_INTERLEAVED_SRC,
            "qkv_split_interleaved_f32",
        )?;

        let qkvp = qkv.buf.as_ptr();
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let np = n_patches as i32;
        let hd = hidden as i32;

        let mut params: Vec<*mut c_void> = vec![
            &qkvp as *const _ as *mut c_void,
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &np as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
        ];

        let block_size = 256u32;
        let grid_y = ((hidden as u32) + block_size - 1) / block_size;
        let grid = [n_patches as u32, grid_y, 1];
        let block = [block_size, 1, 1];
        // Bytes-touched estimate: 3 reads + 3 writes per (patch, j) thread.
        let bytes = n_patches * hidden * 4 * 6;
        let timer =
            crate::profile::begin_timer(&self.hip, "qkv_split", "qkv_split_interleaved_f32", bytes);
        let result = self.launch_maybe_blob(
            "qkv_split_interleaved_f32",
            grid,
            block,
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qkvp);
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_i32(np);
                b.push_i32(hd);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// In-place F32 → bf16 → F32 round-trip on `x`. Used by the
    /// dots.ocr vision encoder for HF-bf16-precision emulation
    /// (see `kernels/src/bf16_round_trip.hip`).
    pub fn bf16_round_trip_f32(&mut self, x: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "bf16_round_trip",
            kernels::BF16_ROUND_TRIP_SRC,
            "bf16_round_trip_f32",
        )?;
        let xp = x.buf.as_ptr();
        let n = x.numel() as i32;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        let block_size = 256u32;
        let grid = (((n as u32) + block_size - 1) / block_size).max(1);
        let bytes = crate::profile::elementwise_bytes(n as usize);
        let timer =
            crate::profile::begin_timer(&self.hip, "bf16_round_trip", "bf16_round_trip_f32", bytes);
        let result = self.launch_maybe_blob(
            "bf16_round_trip_f32",
            [grid, 1, 1],
            [block_size, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(n);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// In-place exact BF16 round-trip over a contiguous slice in each strided
    /// row. QSA uses this for the index-K half of an interleaved projection;
    /// keep this on the bit-level round-trip kernel rather than the generic
    /// tensor-op cast path.
    pub fn bf16_round_trip_f32_strided(
        &mut self,
        x: &GpuTensor,
        rows: usize,
        row_offset: usize,
        row_stride: usize,
        width: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if x.dtype != DType::F32
            || rows == 0
            || width == 0
            || row_offset
                .checked_add(width)
                .map_or(true, |end| end > row_stride)
        {
            return Err(hip_bridge::HipError::new(
                0,
                "bf16_round_trip_f32_strided: invalid shape",
            ));
        }
        let last = (rows - 1)
            .checked_mul(row_stride)
            .and_then(|base| base.checked_add(row_offset))
            .and_then(|base| base.checked_add(width))
            .ok_or_else(|| {
                hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: shape overflow")
            })?;
        if last > x.numel() {
            return Err(hip_bridge::HipError::new(
                0,
                "bf16_round_trip_f32_strided: buffer too small",
            ));
        }
        let total = rows.checked_mul(width).ok_or_else(|| {
            hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: extent overflow")
        })?;
        let rows_i = i32::try_from(rows).map_err(|_| {
            hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: rows exceed i32")
        })?;
        let row_offset_i = i32::try_from(row_offset).map_err(|_| {
            hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: offset exceeds i32")
        })?;
        let row_stride_i = i32::try_from(row_stride).map_err(|_| {
            hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: stride exceeds i32")
        })?;
        let width_i = i32::try_from(width).map_err(|_| {
            hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: width exceeds i32")
        })?;
        let total_i = i32::try_from(total).map_err(|_| {
            hip_bridge::HipError::new(0, "bf16_round_trip_f32_strided: extent exceeds i32")
        })?;
        self.ensure_kernel(
            "qwen4_bf16_round_trip",
            kernels::QWEN4_BF16_ROUND_TRIP_SRC,
            "bf16_round_trip_f32_strided",
        )?;
        let xp = x.buf.as_ptr();
        let block_size = 256u32;
        let grid = ((total_i as u32 + block_size - 1) / block_size).max(1);
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &rows_i as *const _ as *mut c_void,
            &row_offset_i as *const _ as *mut c_void,
            &row_stride_i as *const _ as *mut c_void,
            &width_i as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "bf16_round_trip_f32_strided",
            [grid, 1, 1],
            [block_size, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(rows_i);
                b.push_i32(row_offset_i);
                b.push_i32(row_stride_i);
                b.push_i32(width_i);
                b
            },
        )
    }

    /// Sigmoid activation, in-place.
    #[cfg(feature = "deltanet")]
    /// Repeat-interleave Q and K key heads up to value heads count.
    /// Replaces the per-head memcpy loop in DeltaNet for ratio>1 configs:
    /// `dst[(kh*ratio+r)*hd + d] = src[kh*hd + d]`. Does Q and K together
    /// in one launch. For Qwen3.5 9B (24 layers × 64 D2D each), this saves
    /// ~1500 hipMemcpy calls per forward.
    pub fn repeat_interleave_qk_f32(
        &mut self,
        q_src: &GpuTensor,
        k_src: &GpuTensor,
        q_dst: &GpuTensor,
        k_dst: &GpuTensor,
        n_key_heads: usize,
        ratio: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "repeat_interleave_qk",
            kernels::REPEAT_INTERLEAVE_QK_SRC,
            "repeat_interleave_qk_f32",
        )?;
        let qsp = q_src.buf.as_ptr();
        let ksp = k_src.buf.as_ptr();
        let qdp = q_dst.buf.as_ptr();
        let kdp = k_dst.buf.as_ptr();
        let nkh = n_key_heads as i32;
        let r = ratio as i32;
        let hd = head_dim as i32;
        let mut params: Vec<*mut c_void> = vec![
            &qsp as *const _ as *mut c_void,
            &ksp as *const _ as *mut c_void,
            &qdp as *const _ as *mut c_void,
            &kdp as *const _ as *mut c_void,
            &nkh as *const _ as *mut c_void,
            &r as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
        ];
        let total = (n_key_heads * ratio * head_dim) as u32;
        let block = 256u32;
        let grid = (total + block - 1) / block;
        let bytes = (n_key_heads * head_dim * 4) * 2 // Q/K reads
                  + (n_key_heads * ratio * head_dim * 4) * 2; // Q/K writes
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "repeat_interleave_qk_f32",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "repeat_interleave_qk_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qsp);
                b.push_ptr(ksp);
                b.push_ptr(qdp);
                b.push_ptr(kdp);
                b.push_i32(nkh);
                b.push_i32(r);
                b.push_i32(hd);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched repeat-interleave: repeat key heads across N batch elements in one launch.
    /// q_src/k_src: [N × n_key_heads × head_dim], q_dst/k_dst: [N × n_key_heads × ratio × head_dim].
    pub fn repeat_interleave_qk_f32_batched(
        &mut self,
        q_src: &GpuTensor,
        k_src: &GpuTensor,
        q_dst: &GpuTensor,
        k_dst: &GpuTensor,
        n_key_heads: usize,
        ratio: usize,
        head_dim: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if n > GRID_Y_ROW_CHUNK {
            let src_row = n_key_heads * head_dim * 4;
            let dst_row = n_key_heads * ratio * head_dim * 4;
            for (r0, rows) in grid_y_row_chunks(n) {
                self.repeat_interleave_qk_f32_batched(
                    &rows_tensor(q_src, r0, rows, src_row),
                    &rows_tensor(k_src, r0, rows, src_row),
                    &rows_tensor(q_dst, r0, rows, dst_row),
                    &rows_tensor(k_dst, r0, rows, dst_row),
                    n_key_heads,
                    ratio,
                    head_dim,
                    rows,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "repeat_interleave_qk_batched",
            kernels::REPEAT_INTERLEAVE_QK_BATCHED_SRC,
            "repeat_interleave_qk_f32_batched",
        )?;
        let mut qsp = q_src.buf.as_ptr();
        let mut ksp = k_src.buf.as_ptr();
        let mut qdp = q_dst.buf.as_ptr();
        let mut kdp = k_dst.buf.as_ptr();
        let mut nkh = n_key_heads as i32;
        let mut r = ratio as i32;
        let mut hd = head_dim as i32;
        let mut nn = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qsp as *mut _ as *mut c_void,
            &mut ksp as *mut _ as *mut c_void,
            &mut qdp as *mut _ as *mut c_void,
            &mut kdp as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        let total = (n_key_heads * ratio * head_dim) as u32;
        let block = 256u32;
        let grid_x = (total + block - 1) / block;
        let bytes =
            n * ((n_key_heads * head_dim * 4) * 2 + (n_key_heads * ratio * head_dim * 4) * 2);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "repeat_interleave_qk_f32_batched",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "repeat_interleave_qk_f32_batched",
            [grid_x, n as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qsp);
                b.push_ptr(ksp);
                b.push_ptr(qdp);
                b.push_ptr(kdp);
                b.push_i32(nkh);
                b.push_i32(r);
                b.push_i32(hd);
                b.push_i32(nn);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Deinterleave: split [A_h0(hd), B_h0(hd), A_h1(hd), B_h1(hd), ...] into A and B.
    /// Replaces per-head memcpy loop (n_heads × 2 ioctls → 1 dispatch).
    pub fn deinterleave_f32(
        &mut self,
        interleaved: &GpuTensor,
        out_a: &GpuTensor,
        out_b: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deinterleave",
            kernels::DEINTERLEAVE_SRC,
            "deinterleave_f32",
        )?;
        let inp = interleaved.buf.as_ptr();
        let ap = out_a.buf.as_ptr();
        let bp = out_b.buf.as_ptr();
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let mut params: Vec<*mut c_void> = vec![
            &inp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
        ];
        let total = (n_heads * head_dim) as u32;
        let block = 256u32;
        let grid = (total + block - 1) / block;
        let bytes = n_heads * head_dim * 4 * 3; // read interleaved, write both outputs
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "deinterleave_f32", bytes);
        let result = self.launch_maybe_blob(
            "deinterleave_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(inp);
                b.push_ptr(ap);
                b.push_ptr(bp);
                b.push_i32(nh);
                b.push_i32(hd);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched deinterleave: split [N × n_heads × head_dim × 2] interleaved
    /// Q+Gate into separate [N × n_heads × head_dim] Q and Gate tensors.
    /// Replaces the per-token gather/deinterleave/scatter loop in the FA
    /// batched prefill path.
    pub fn deinterleave_f32_batched(
        &mut self,
        interleaved: &GpuTensor,
        out_q: &GpuTensor,
        out_gate: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if n > GRID_Y_ROW_CHUNK {
            let row = n_heads * head_dim * 4;
            for (r0, rows) in grid_y_row_chunks(n) {
                self.deinterleave_f32_batched(
                    &rows_tensor(interleaved, r0, rows, 2 * row),
                    &rows_tensor(out_q, r0, rows, row),
                    &rows_tensor(out_gate, r0, rows, row),
                    n_heads,
                    head_dim,
                    rows,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "deinterleave_batched",
            kernels::DEINTERLEAVE_BATCHED_SRC,
            "deinterleave_f32_batched",
        )?;
        let mut inp = interleaved.buf.as_ptr();
        let mut qp = out_q.buf.as_ptr();
        let mut gp = out_gate.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut nn = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut inp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        let total = (n_heads * head_dim) as u32;
        let block = 256u32;
        let grid_x = (total + block - 1) / block;
        let bytes = n * n_heads * head_dim * 4 * 3;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "deinterleave_f32_batched",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "deinterleave_f32_batched",
            [grid_x, n as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(inp);
                b.push_ptr(qp);
                b.push_ptr(gp);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_i32(nn);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// T-C Halo prefill fusion: batched deinterleave with the FullAttention Q
    /// RMSNorm folded in. Bit-identical q_out/gate_out to the
    /// `deinterleave_f32_batched` + in-place `rmsnorm_batched(q)` sequence;
    /// the Q global-memory round trip is gone. Uses the same blockDim the
    /// unfused `rmsnorm_batched` would pick (min(256, head_dim)) so the
    /// reduction order matches exactly. `q_out` must not alias `interleaved`.
    #[allow(clippy::too_many_arguments)]
    pub fn deinterleave_q_rmsnorm_f32_batched(
        &mut self,
        interleaved: &GpuTensor,
        q_out: &GpuTensor,
        gate_out: &GpuTensor,
        q_norm: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if n > GRID_Y_ROW_CHUNK {
            let row = n_heads * head_dim * 4;
            for (r0, rows) in grid_y_row_chunks(n) {
                self.deinterleave_q_rmsnorm_f32_batched(
                    &rows_tensor(interleaved, r0, rows, 2 * row),
                    &rows_tensor(q_out, r0, rows, row),
                    &rows_tensor(gate_out, r0, rows, row),
                    q_norm,
                    n_heads,
                    head_dim,
                    rows,
                    eps,
                )?;
            }
            return Ok(());
        }
        let block = 256u32.min(head_dim as u32);
        if head_dim > 8 * block as usize {
            return Err(hip_bridge::HipError::new(
                0,
                "deinterleave+qnorm fusion requires head_dim<=2048",
            ));
        }
        const KERNEL: &str = "deinterleave_q_rmsnorm_f32_batched";
        self.ensure_kernel(KERNEL, kernels::DEINTERLEAVE_Q_RMSNORM_BATCHED_SRC, KERNEL)?;
        let mut inp = interleaved.buf.as_ptr();
        let mut qp = q_out.buf.as_ptr();
        let mut gp = gate_out.buf.as_ptr();
        let mut wp = q_norm.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut nn = n as i32;
        let mut ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut inp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        // Fused traffic: interleaved read + Q/gate writes + norm weight;
        // the Q store+reload round trip is gone.
        let bytes = n * n_heads * head_dim * 4 * 4 + head_dim * 4;
        let timer = crate::profile::begin_timer(&self.hip, "fused", KERNEL, bytes);
        let result = self.launch_maybe_blob(
            KERNEL,
            [n_heads as u32, n as u32, 1],
            [block, 1, 1],
            block * 4,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(inp);
                b.push_ptr(qp);
                b.push_ptr(gp);
                b.push_ptr(wp);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_i32(nn);
                b.push_f32(ep);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    #[cfg(feature = "deltanet")]
    pub fn sigmoid_f32(&mut self, x: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("sigmoid", kernels::SIGMOID_SRC, "sigmoid_f32")?;
        let xp = x.buf.as_ptr();
        let n = x.numel() as i32;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise1_bytes(n as usize);
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", "sigmoid_f32", bytes);
        let result = self.launch_maybe_blob(
            "sigmoid_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(n);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// L2 normalization per head, in-place. One warp per head.
    #[cfg(feature = "deltanet")]
    pub fn l2_norm_f32(
        &mut self,
        x: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("l2_norm", kernels::L2_NORM_SRC, "l2_norm_f32")?;
        let func = &self.functions["l2_norm_f32"];
        let mut xp = x.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut xp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        let bytes = crate::profile::elementwise1_bytes(n_heads * head_dim);
        let timer = crate::profile::begin_timer(&self.hip, "rmsnorm", "l2_norm_f32", bytes);
        let result = unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fused `out *= sigmoid(gate)`. Replaces the sigmoid_f32+mul_f32 pair
    /// in the FA attention epilogue (one launch per full-attention layer).
    pub fn sigmoid_mul_f32(&mut self, out: &GpuTensor, gate: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("sigmoid_mul", kernels::SIGMOID_MUL_SRC, "sigmoid_mul_f32")?;
        let mut op = out.buf.as_ptr();
        let mut gp = gate.buf.as_ptr();
        let mut n = out.numel() as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut op as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise1_bytes(n as usize) * 3;
        let timer = crate::profile::begin_timer(&self.hip, "fused", "sigmoid_mul_f32", bytes);
        let result = self.launch_maybe_blob(
            "sigmoid_mul_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(op);
                b.push_ptr(gp);
                b.push_i32(n);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        // `out` is a stable batched scratch rewritten every layer; drop any
        // pointer-keyed F16/FP8 conversion cached from its previous contents
        // (the Q8 residual WMMA consumer would otherwise reuse stale X).
        self.invalidate_x_caches_for(out.buf.as_ptr());
        result
    }

    /// LFM3 attention output gate: `out[i] *= sigmoid(gate[i / head_dim])`.
    /// `out` is `[n_heads * head_dim]` in/out; `gate` is `[n_heads]` pre-sigmoid
    /// logits. One launch replaces `sigmoid_f32(gate)` + a per-head broadcast
    /// multiply — the gate LFM3's `Lfm3Attention` applies before `o_proj`.
    pub fn sigmoid_head_gate_mul_f32(
        &mut self,
        out: &GpuTensor,
        gate: &GpuTensor,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "sigmoid_head_gate_mul",
            kernels::SIGMOID_HEAD_GATE_MUL_SRC,
            "sigmoid_head_gate_mul_f32",
        )?;
        let op = out.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let hd = head_dim as i32;
        let total = out.numel() as i32;
        let mut params: Vec<*mut c_void> = vec![
            &op as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &total as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((total as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise1_bytes(total as usize) * 3;
        let timer =
            crate::profile::begin_timer(&self.hip, "fused", "sigmoid_head_gate_mul_f32", bytes);
        let result = self.launch_maybe_blob(
            "sigmoid_head_gate_mul_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(op);
                b.push_ptr(gp);
                b.push_i32(hd);
                b.push_i32(total);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// LFM2 LIV double-gated short-conv, single-token decode. Reads the in_proj
    /// output `bcx` [batch, 3*channels] (B | C_gate | x layout), applies the
    /// B*x pre-gate, runs the depthwise causal conv over the rolling `state`
    /// [batch, channels, K-1] history, applies the C_gate post-gate into
    /// `out_y` [batch, channels], and advances `state` in place. kernel_size K
    /// is a runtime arg (LFM2 K=3); conv_bias is always false.
    pub fn conv1d_gated_decode_f32(
        &mut self,
        bcx: &GpuTensor,
        state: &GpuTensor,
        weight: &GpuTensor,
        out_y: &GpuTensor,
        batch: usize,
        channels: usize,
        kernel_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "conv1d_gated_decode",
            kernels::CONV1D_GATED_DECODE_SRC,
            "conv1d_gated_decode_f32",
        )?;
        let bp = bcx.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let oyp = out_y.buf.as_ptr();
        let bb = batch as i32;
        let cc = channels as i32;
        let kk = kernel_size as i32;
        let mut params: Vec<*mut c_void> = vec![
            &bp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &oyp as *const _ as *mut c_void,
            &bb as *const _ as *mut c_void,
            &cc as *const _ as *mut c_void,
            &kk as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = (((batch * channels) as u32) + block - 1) / block;
        self.launch_maybe_blob(
            "conv1d_gated_decode_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(bp);
                b.push_ptr(sp);
                b.push_ptr(wp);
                b.push_ptr(oyp);
                b.push_i32(bb);
                b.push_i32(cc);
                b.push_i32(kk);
                b
            },
        )
    }

    /// Gated output norm: rmsnorm(x) * silu(z). Fused kernel.
    #[cfg(feature = "deltanet")]
    pub fn gated_norm_f32(
        &mut self,
        x: &GpuTensor,
        z: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gated_norm", kernels::GATED_NORM_SRC, "gated_norm_f32")?;
        let xp = x.buf.as_ptr();
        let zp = z.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let op = out.buf.as_ptr();
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &zp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
        ];
        let bytes = crate::profile::gated_norm_bytes(n_heads * head_dim);
        let timer = crate::profile::begin_timer(&self.hip, "rmsnorm", "gated_norm_f32", bytes);
        let result = self.launch_maybe_blob(
            "gated_norm_f32",
            [n_heads as u32, 1, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(zp);
                b.push_ptr(wp);
                b.push_ptr(op);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_f32(ep);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched `gated_norm_f32`. Grid.y is the batch dim.
    #[cfg(feature = "deltanet")]
    pub fn gated_norm_f32_batched(
        &mut self,
        x: &GpuTensor,
        z: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if batch_size > GRID_Y_ROW_CHUNK {
            let row = n_heads * head_dim * 4;
            for (r0, rows) in grid_y_row_chunks(batch_size) {
                self.gated_norm_f32_batched(
                    &rows_tensor(x, r0, rows, row),
                    &rows_tensor(z, r0, rows, row),
                    weight,
                    &rows_tensor(out, r0, rows, row),
                    n_heads,
                    head_dim,
                    eps,
                    rows,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel("gated_norm", kernels::GATED_NORM_SRC, "gated_norm_f32")?;
        let mut xp = x.buf.as_ptr();
        let mut zp = z.buf.as_ptr();
        let mut wp = weight.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut xp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        let bytes = crate::profile::gated_norm_bytes(n_heads * head_dim) * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "rmsnorm", "gated_norm_f32_batched", bytes);
        let result = self.launch_maybe_blob(
            "gated_norm_f32",
            [n_heads as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(zp);
                b.push_ptr(wp);
                b.push_ptr(op);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_f32(ep);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        // `out` is a stable batched scratch rewritten every layer; drop any
        // pointer-keyed F16/FP8 conversion cached from its previous contents
        // (the Q8 residual WMMA consumer would otherwise reuse stale X).
        self.invalidate_x_caches_for(out.buf.as_ptr());
        result
    }

    /// Gated Delta Net recurrence. S matrix in LDS. Processes all tokens sequentially.
    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_delta_net",
            kernels::GATED_DELTA_NET_SRC,
            "gated_delta_net_f32",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let op = output.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
        ];
        // 32 threads, tiled S in LDS (4KB per tile). Grid: [n_heads, 128/8=16].
        let n_tiles = (128 / 4) as u32;
        self.launch_maybe_blob(
            "gated_delta_net_f32",
            [n_heads as u32, n_tiles, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(gp);
                b.push_ptr(bp);
                b.push_ptr(sp);
                b.push_ptr(op);
                b.push_i32(nt);
                b.push_i32(nh);
                b.push_i32(hd);
                b
            },
        )
    }

    /// GDN recurrence with Q8-quantized S state — tiled LDS + warp-shuffle.
    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_q8(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        s_q8: &GpuTensor,
        s_scales: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        ef_residual: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let sp = s_q8.buf.as_ptr();
        let scp = s_scales.buf.as_ptr();
        let op = output.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let fr = reserve_gdn_requant_frames(1) as i32;
        let efp: *mut c_void = ef_residual
            .map(|t| t.buf.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        let n_tiles = (128 / 4) as u32;
        let bytes = crate::profile::gated_delta_net_q8_bytes(n_tokens, n_heads, head_dim);

        // Use the lean "fast" kernel for the default path (no per-token requant).
        // The fast kernel keeps the requant OUTSIDE the per-token loop, avoiding
        // the VGPR spill-to-scratch on gfx906 wave64 that the full kernel suffers
        // when both code paths are compiled into one function (108→172 bytes scratch).
        // EF residual is supported in both paths; the split is only about cadence.
        let use_fast = !dn_requant_per_token();

        let result = if use_fast {
            self.ensure_kernel(
                "gated_delta_net_q8_fast",
                kernels::GATED_DELTA_NET_Q8_FAST_SRC,
                "gated_delta_net_q8_fast",
            )?;
            let qk_ratio = 1i32;
            let mut params: Vec<*mut c_void> = vec![
                &qp as *const _ as *mut c_void,
                &kp as *const _ as *mut c_void,
                &vp as *const _ as *mut c_void,
                &gp as *const _ as *mut c_void,
                &bp as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &scp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &nh as *const _ as *mut c_void,
                &hd as *const _ as *mut c_void,
                &fr as *const _ as *mut c_void,
                &efp as *const _ as *mut c_void,
                &qk_ratio as *const _ as *mut c_void,
            ];
            let timer = crate::profile::begin_timer(
                &self.hip,
                "deltanet",
                "gated_delta_net_q8_fast",
                bytes,
            );
            let r = self.launch_maybe_blob_declared(
                "gated_delta_net_q8_fast",
                [n_heads as u32, n_tiles, 1],
                [32, 1, 1],
                0,
                &mut params,
                &gdn_frame_word(1),
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(qk_ratio);
                    b
                },
            );
            if let Some(t) = timer {
                t.finish(&self.hip);
            }
            r
        } else {
            self.ensure_kernel(
                "gated_delta_net_q8",
                kernels::GATED_DELTA_NET_Q8_SRC,
                "gated_delta_net_q8",
            )?;
            let rpt = 1i32; // per_token is always true in this path
            let qk_ratio = 1i32;
            let mut params: Vec<*mut c_void> = vec![
                &qp as *const _ as *mut c_void,
                &kp as *const _ as *mut c_void,
                &vp as *const _ as *mut c_void,
                &gp as *const _ as *mut c_void,
                &bp as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &scp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &nh as *const _ as *mut c_void,
                &hd as *const _ as *mut c_void,
                &fr as *const _ as *mut c_void,
                &efp as *const _ as *mut c_void,
                &rpt as *const _ as *mut c_void,
                &qk_ratio as *const _ as *mut c_void,
            ];
            let timer =
                crate::profile::begin_timer(&self.hip, "deltanet", "gated_delta_net_q8", bytes);
            let r = self.launch_maybe_blob_declared(
                "gated_delta_net_q8",
                [n_heads as u32, n_tiles, 1],
                [32, 1, 1],
                0,
                &mut params,
                &gdn_frame_word(1),
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(rpt);
                    b.push_i32(qk_ratio);
                    b
                },
            );
            if let Some(t) = timer {
                t.finish(&self.hip);
            }
            r
        };
        result
    }

    /// Decode-only Q8 GDN path for a compact value-head:QK-head layout.
    ///
    /// `q` and `k` remain compact (`n_heads / qk_head_div` heads). The kernel
    /// maps state head `h` to Q/K head `h / qk_head_div`, avoiding a separate
    /// repeat-interleave materialization. The launch ABI intentionally matches
    /// the regular fast kernel so replay's dynamic frame patch is shared.
    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_q8_compact(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        s_q8: &GpuTensor,
        s_scales: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        qk_head_div: usize,
        ef_residual: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if !matches!(qk_head_div, 2 | 3) || n_heads % qk_head_div != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "compact GDN requires a divisible 2:1 or 3:1 value-head:QK-head ratio",
            ));
        }
        let gfx1151_r8 = self.arch_caps.is_gfx1151()
            && hipfire_config::developer_var("HIPFIRE_GFX1151_GDN_R8").as_deref() == Ok("1");
        let gfx1151_r4x2 = self.arch_caps.is_gfx1151()
            && hipfire_config::developer_var("HIPFIRE_GFX1151_GDN_R4X2").as_deref() == Ok("1");
        let gfx1151_dpp = self.arch_caps.is_gfx1151()
            && hipfire_config::developer_var("HIPFIRE_GFX1151_GDN_DPP").as_deref() == Ok("1");
        let (kernel_name, kernel_src, n_tiles, block_size) = if qk_head_div == 3 {
            (
                "gated_delta_net_q8_compact3_b2",
                kernels::GATED_DELTA_NET_Q8_COMPACT3_B2_SRC,
                128 / 4,
                32,
            )
        } else if gfx1151_dpp {
            (
                "gated_delta_net_q8_compact2_dpp_gfx1151",
                kernels::GATED_DELTA_NET_Q8_COMPACT2_DPP_GFX1151_SRC,
                128 / 4,
                32,
            )
        } else if gfx1151_r4x2 {
            (
                "gated_delta_net_q8_compact2_r4x2_gfx1151",
                kernels::GATED_DELTA_NET_Q8_COMPACT2_R4X2_GFX1151_SRC,
                128 / 8,
                64,
            )
        } else if gfx1151_r8 {
            (
                "gated_delta_net_q8_compact2_r8_gfx1151",
                kernels::GATED_DELTA_NET_Q8_COMPACT2_R8_GFX1151_SRC,
                128 / 8,
                32,
            )
        } else {
            let (kernel_name, kernel_src) =
                match hipfire_config::developer_var("HIPFIRE_GDN_COMPACT2_SHAPE")
                    .ok()
                    .as_deref()
                {
                    Some("b2") => (
                        "gated_delta_net_q8_compact2_b2",
                        kernels::GATED_DELTA_NET_Q8_COMPACT2_B2_SRC,
                    ),
                    Some("b4") => (
                        "gated_delta_net_q8_compact2_b4",
                        kernels::GATED_DELTA_NET_Q8_COMPACT2_B4_SRC,
                    ),
                    Some("b8") => (
                        "gated_delta_net_q8_compact2_b8",
                        kernels::GATED_DELTA_NET_Q8_COMPACT2_B8_SRC,
                    ),
                    Some("b12") => (
                        "gated_delta_net_q8_compact2_b12",
                        kernels::GATED_DELTA_NET_Q8_COMPACT2_B12_SRC,
                    ),
                    Some("b16") => (
                        "gated_delta_net_q8_compact2_b16",
                        kernels::GATED_DELTA_NET_Q8_COMPACT2_B16_SRC,
                    ),
                    _ => (
                        "gated_delta_net_q8_compact2_b2",
                        kernels::GATED_DELTA_NET_Q8_COMPACT2_B2_SRC,
                    ),
                };
            (kernel_name, kernel_src, 128 / 4, 32)
        };
        self.ensure_kernel(kernel_name, kernel_src, kernel_name)?;

        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let sp = s_q8.buf.as_ptr();
        let scp = s_scales.buf.as_ptr();
        let op = output.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let fr = reserve_gdn_requant_frames(1) as i32;
        let efp: *mut c_void = ef_residual
            .map(|t| t.buf.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        let bytes = crate::profile::gated_delta_net_q8_bytes(n_tokens, n_heads, head_dim);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &scp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &fr as *const _ as *mut c_void,
            &efp as *const _ as *mut c_void,
        ];
        let timer = crate::profile::begin_timer(&self.hip, "deltanet", kernel_name, bytes);
        let result = self.launch_maybe_blob_declared(
            kernel_name,
            [n_heads as u32, n_tiles as u32, 1],
            [block_size, 1, 1],
            0,
            &mut params,
            &gdn_frame_word(1),
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(gp);
                b.push_ptr(bp);
                b.push_ptr(sp);
                b.push_ptr(scp);
                b.push_ptr(op);
                b.push_i32(nt);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_i32(fr);
                b.push_ptr(efp);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched sequential `gated_delta_net_q8` for prefill.
    ///
    /// Launches the single-token kernel N times with offset pointers into
    /// [N × stride]-laid-out Q/K/V/gate/beta/output buffers. This preserves
    /// bit-exact semantics with N × `gated_delta_net_q8(n_tokens=1)` calls
    /// (i.e., dequant→update→requant per token, with stochastic rounding
    /// applied each step) — critical for byte-exact quality gate compliance.
    ///
    /// Why not just call the kernel once with `n_tokens=N`? The existing
    /// kernel dequants S_q8 once at start, runs N updates in FP32 inside
    /// LDS, and requants once at end. That collapses N rounding steps into
    /// one, producing numerically different output from sequential calls —
    /// diverges from the decode-path baseline.
    ///
    /// Q/K/V/output are [N × n_heads × head_dim] row-major.
    /// gate/beta are [N × n_heads] row-major.
    /// S_q8 / s_scales are the shared state (advanced N steps).
    ///
    /// There is deliberately NO slot axis on this kernel. DeltaNet's S state is
    /// fixed-size and per-slot independent, and one launch advances exactly one
    /// slot, so a caller serving slot `i` simply passes slot `i`'s own state
    /// tensors — SP3 holds one `DeltaNetState` per slot for that reason.
    ///
    /// An earlier revision added `row_slot` / `s_stride_elems` kernel params to
    /// express the slot axis as a stride. That was wrong twice over: one stride
    /// cannot serve both `s_q8` ([n_heads x HD x HD] per slot) and `s_scales`
    /// ([n_heads x HD] per slot), and `s_ef_residual` was never strided at all.
    /// It was also actively harmful — `gated_delta_net_q8_fast.hip` is the
    /// shared source for the compact Q/K variants too, so
    /// two extra params changed the ABI of kernels whose launch sites still
    /// packed the old 13, and the single-sequence decode path segfaulted inside
    /// hipModuleLaunchKernel. The params are gone; the ABI is single again.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_q8_batch_seq(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_q8: &GpuTensor,
        s_scales: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        // Optional f16 error-feedback residual; see gated_delta_net_q8. The
        // batched path requants per token in-launch, so EF carries token-to-token
        // (and chunk-boundary) error — consistent with the per-token decode/replay.
        ef_residual: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.gated_delta_net_q8_batch_seq_indexed(
            q_batch,
            k_batch,
            v_batch,
            gate_batch,
            beta_batch,
            s_q8,
            s_scales,
            output_batch,
            n_tokens,
            n_heads,
            head_dim,
            ef_residual,
            1,
        )
    }

    /// [`Self::gated_delta_net_q8_batch_seq`] with a runtime Q/K head ratio.
    ///
    /// `q_batch` / `k_batch` hold `n_heads / qk_head_ratio` heads per token
    /// (`[N × (n_heads / qk_head_ratio) × head_dim]`); state head `h` reads Q/K
    /// head `h / qk_head_ratio`, which is the mapping
    /// `repeat_interleave_qk_f32_batched` materializes
    /// (`kernels/src/repeat_interleave_qk_batched.hip`: `kh = (idx/head_dim)/ratio`).
    /// V, gate, beta, output and state keep `n_heads`. `qk_head_ratio == 1` is
    /// the canonical entry's launch (Q/K already expanded). Errors unless
    /// `qk_head_ratio > 0` and divides `n_heads`.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_q8_batch_seq_indexed(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_q8: &GpuTensor,
        s_scales: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        ef_residual: Option<&GpuTensor>,
        qk_head_ratio: usize,
    ) -> HipResult<()> {
        check_gdn_qk_head_ratio(
            "gated_delta_net_q8_batch_seq_indexed",
            n_heads,
            qk_head_ratio,
        )?;
        self.bind_thread()?;

        let use_fast = !dn_requant_per_token();
        let (kernel_name, kernel_src, kernel_fn) = if use_fast {
            (
                "gated_delta_net_q8_fast",
                kernels::GATED_DELTA_NET_Q8_FAST_SRC,
                "gated_delta_net_q8_fast",
            )
        } else {
            (
                "gated_delta_net_q8",
                kernels::GATED_DELTA_NET_Q8_SRC,
                "gated_delta_net_q8",
            )
        };
        self.ensure_kernel(kernel_name, kernel_src, kernel_fn)?;

        let n_tiles = (128 / 4) as u32;

        let mut qp = q_batch.buf.as_ptr();
        let mut kp = k_batch.buf.as_ptr();
        let mut vp = v_batch.buf.as_ptr();
        let mut gp = gate_batch.buf.as_ptr();
        let mut bp = beta_batch.buf.as_ptr();
        let mut sp = s_q8.buf.as_ptr();
        let mut scp = s_scales.buf.as_ptr();
        let mut op = output_batch.buf.as_ptr();
        let mut nt = n_tokens as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        // Reserve n_tokens sequential frame IDs so each token in the
        // single batched launch gets the same stochastic-rounding dither
        // seed it would have gotten from n_tokens sequential per-token
        // launches. The kernel indexes these as `frame + t` (t = 0..n-1).
        let mut fr = reserve_gdn_requant_frames(n_tokens as u32) as i32;
        let mut efp: *mut c_void = ef_residual
            .map(|t| t.buf.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        let mut rpt = dn_requant_per_token() as i32;
        let mut qk_ratio = qk_head_ratio as i32;
        let bytes = crate::profile::gated_delta_net_q8_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_q8_batch_seq",
            bytes,
        );

        let result = if use_fast {
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut efp as *mut _ as *mut c_void,
                &mut qk_ratio as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                kernel_name,
                [n_heads as u32, n_tiles, 1],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(qk_ratio);
                    b
                },
            )
        } else {
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut efp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void,
                &mut qk_ratio as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "gated_delta_net_q8",
                [n_heads as u32, n_tiles, 1],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(rpt);
                    b.push_i32(qk_ratio);
                    b
                },
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// One launch for every live slot's Q8 GDN recurrence.
    ///
    /// Each table row is one independent sequence (disjoint S / scales / EF).
    /// Q/K/V/gate/beta/output point at that slot's packed-batch rows. The
    /// kernarg keeps the scalar `gated_delta_net_q8_fast` prefix so retained
    /// PM4 patches the requant frame at offset 76. Lane 0 is those prefix
    /// pointers (HIP Resource wait sees them). Lanes 1..=3 follow as nine
    /// explicit pointer args each (`SLOTS_MAX = 4` lanes; a by-value table
    /// hid them from alias analysis). All rows share `n_tokens` (decode is
    /// 1), and `lanes.len()` is grid.z, 1..=`SLOTS_MAX`.
    /// Byte-identical to one `gated_delta_net_q8_batch_seq` per row
    /// over that row's views, with frames reserved once as
    /// `n_tokens * n_lanes`.
    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_q8_fast_slots(
        &mut self,
        lanes: &[crate::dflash_gdn_replay::GdnLayerTable],
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        const SLOTS_MAX: usize = 4;
        if lanes.is_empty() || n_tokens == 0 {
            return Ok(());
        }
        if !(1..=SLOTS_MAX).contains(&lanes.len()) {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "gated_delta_net_q8_fast_slots: {} lanes outside 1..={SLOTS_MAX}",
                    lanes.len()
                ),
            ));
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_delta_net_q8_fast_slots",
            kernels::GATED_DELTA_NET_Q8_FAST_SLOTS_SRC,
            "gated_delta_net_q8_fast_slots",
        )?;
        let n_tiles = (128 / 4) as u32;
        let empty = crate::dflash_gdn_replay::GdnLayerTable {
            q: 0,
            k: 0,
            v: 0,
            gate: 0,
            beta: 0,
            s_q8: 0,
            s_scales: 0,
            output: 0,
            ef: 0,
        };
        let lane0 = lanes[0];
        let lane1 = lanes.get(1).copied().unwrap_or(empty);
        let lane2 = lanes.get(2).copied().unwrap_or(empty);
        let lane3 = lanes.get(3).copied().unwrap_or(empty);
        let mut qp = lane0.q as *mut c_void;
        let mut kp = lane0.k as *mut c_void;
        let mut vp = lane0.v as *mut c_void;
        let mut gp = lane0.gate as *mut c_void;
        let mut bp = lane0.beta as *mut c_void;
        let mut sp = lane0.s_q8 as *mut c_void;
        let mut scp = lane0.s_scales as *mut c_void;
        let mut op = lane0.output as *mut c_void;
        let mut nt = n_tokens as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut fr = reserve_gdn_requant_frames((n_tokens * lanes.len()) as u32) as i32;
        let mut efp = lane0.ef as *mut c_void;
        let mut qk_ratio = 1i32;
        let mut q1 = lane1.q as *mut c_void;
        let mut k1 = lane1.k as *mut c_void;
        let mut v1 = lane1.v as *mut c_void;
        let mut g1 = lane1.gate as *mut c_void;
        let mut b1 = lane1.beta as *mut c_void;
        let mut s1 = lane1.s_q8 as *mut c_void;
        let mut sc1 = lane1.s_scales as *mut c_void;
        let mut o1 = lane1.output as *mut c_void;
        let mut ef1 = lane1.ef as *mut c_void;
        let mut q2 = lane2.q as *mut c_void;
        let mut k2 = lane2.k as *mut c_void;
        let mut v2 = lane2.v as *mut c_void;
        let mut g2 = lane2.gate as *mut c_void;
        let mut b2 = lane2.beta as *mut c_void;
        let mut s2 = lane2.s_q8 as *mut c_void;
        let mut sc2 = lane2.s_scales as *mut c_void;
        let mut o2 = lane2.output as *mut c_void;
        let mut ef2 = lane2.ef as *mut c_void;
        let mut q3 = lane3.q as *mut c_void;
        let mut k3 = lane3.k as *mut c_void;
        let mut v3 = lane3.v as *mut c_void;
        let mut g3 = lane3.gate as *mut c_void;
        let mut b3 = lane3.beta as *mut c_void;
        let mut s3 = lane3.s_q8 as *mut c_void;
        let mut sc3 = lane3.s_scales as *mut c_void;
        let mut o3 = lane3.output as *mut c_void;
        let mut ef3 = lane3.ef as *mut c_void;
        let bytes =
            crate::profile::gated_delta_net_q8_bytes(n_tokens, n_heads, head_dim) * lanes.len();
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_q8_fast_slots",
            bytes,
        );
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut fr as *mut _ as *mut c_void,
            &mut efp as *mut _ as *mut c_void,
            &mut qk_ratio as *mut _ as *mut c_void,
            &mut q1 as *mut _ as *mut c_void,
            &mut k1 as *mut _ as *mut c_void,
            &mut v1 as *mut _ as *mut c_void,
            &mut g1 as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut sc1 as *mut _ as *mut c_void,
            &mut o1 as *mut _ as *mut c_void,
            &mut ef1 as *mut _ as *mut c_void,
            &mut q2 as *mut _ as *mut c_void,
            &mut k2 as *mut _ as *mut c_void,
            &mut v2 as *mut _ as *mut c_void,
            &mut g2 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut sc2 as *mut _ as *mut c_void,
            &mut o2 as *mut _ as *mut c_void,
            &mut ef2 as *mut _ as *mut c_void,
            &mut q3 as *mut _ as *mut c_void,
            &mut k3 as *mut _ as *mut c_void,
            &mut v3 as *mut _ as *mut c_void,
            &mut g3 as *mut _ as *mut c_void,
            &mut b3 as *mut _ as *mut c_void,
            &mut s3 as *mut _ as *mut c_void,
            &mut sc3 as *mut _ as *mut c_void,
            &mut o3 as *mut _ as *mut c_void,
            &mut ef3 as *mut _ as *mut c_void,
        ];
        let n_lanes = lanes.len() as u32;
        let result = self.launch_maybe_blob(
            "gated_delta_net_q8_fast_slots",
            [n_heads as u32, n_tiles, n_lanes],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(gp);
                b.push_ptr(bp);
                b.push_ptr(sp);
                b.push_ptr(scp);
                b.push_ptr(op);
                b.push_i32(nt);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_i32(fr);
                b.push_ptr(efp);
                b.push_i32(qk_ratio);
                b.push_ptr(q1);
                b.push_ptr(k1);
                b.push_ptr(v1);
                b.push_ptr(g1);
                b.push_ptr(b1);
                b.push_ptr(s1);
                b.push_ptr(sc1);
                b.push_ptr(o1);
                b.push_ptr(ef1);
                b.push_ptr(q2);
                b.push_ptr(k2);
                b.push_ptr(v2);
                b.push_ptr(g2);
                b.push_ptr(b2);
                b.push_ptr(s2);
                b.push_ptr(sc2);
                b.push_ptr(o2);
                b.push_ptr(ef2);
                b.push_ptr(q3);
                b.push_ptr(k3);
                b.push_ptr(v3);
                b.push_ptr(g3);
                b.push_ptr(b3);
                b.push_ptr(s3);
                b.push_ptr(sc3);
                b.push_ptr(o3);
                b.push_ptr(ef3);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// One-token recurrent update for several independent sequence lanes.
    /// State tensors are lane-major; the kernel uses grid.z as the lane id.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_q8_independent(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_q8: &GpuTensor,
        s_scales: &GpuTensor,
        output_batch: &GpuTensor,
        batch_size: usize,
        n_heads: usize,
        head_dim: usize,
        ef_residual: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        check_independent_lanes("gated_delta_net_q8_independent", batch_size)?;
        let use_fast = !dn_requant_per_token();
        let kernel_name = if use_fast {
            "gated_delta_net_q8_fast"
        } else {
            "gated_delta_net_q8"
        };
        let kernel_src = if use_fast {
            kernels::GATED_DELTA_NET_Q8_FAST_SRC
        } else {
            kernels::GATED_DELTA_NET_Q8_SRC
        };
        let kernel_fn = if use_fast {
            "gated_delta_net_q8_fast"
        } else {
            "gated_delta_net_q8"
        };
        self.ensure_kernel(kernel_name, kernel_src, kernel_fn)?;
        let n_tiles = (128 / 4) as u32;
        let mut qp = q_batch.buf.as_ptr();
        let mut kp = k_batch.buf.as_ptr();
        let mut vp = v_batch.buf.as_ptr();
        let mut gp = gate_batch.buf.as_ptr();
        let mut bp = beta_batch.buf.as_ptr();
        let mut sp = s_q8.buf.as_ptr();
        let mut scp = s_scales.buf.as_ptr();
        let mut op = output_batch.buf.as_ptr();
        let mut nt = 1i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut fr = reserve_gdn_requant_frames(batch_size as u32) as i32;
        let mut efp: *mut c_void = ef_residual
            .map(|t| t.buf.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        let mut rpt = dn_requant_per_token() as i32;
        let mut qk_ratio = 1i32;
        let bytes = crate::profile::gated_delta_net_q8_bytes(1, n_heads, head_dim) * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_q8_batch_seq",
            bytes,
        );
        let result = if use_fast {
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut efp as *mut _ as *mut c_void,
                &mut qk_ratio as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "gated_delta_net_q8_fast",
                [n_heads as u32, n_tiles, batch_size as u32],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(qk_ratio);
                    b
                },
            )
        } else {
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut efp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void,
                &mut qk_ratio as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "gated_delta_net_q8",
                [n_heads as u32, n_tiles, batch_size as u32],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(rpt);
                    b.push_i32(qk_ratio);
                    b
                },
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Masked independent-sequence variant of `gated_delta_net_q8_independent`.
    /// Derives physical lane from grid z (blockIdx.z, same as the unmasked
    /// independent kernel) and returns before any inactive-lane read/write.
    /// Full-mask callers are routed through the existing unmasked API for
    /// exact parity. Supports up to 64 lanes without unsafe shift. Selects
    /// the fast (single-end requant) or non-fast sibling by the same
    /// `dn_requant_per_token()` gate as the unmasked path.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_q8_independent_masked(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_q8: &GpuTensor,
        s_scales: &GpuTensor,
        output_batch: &GpuTensor,
        batch_size: usize,
        n_heads: usize,
        head_dim: usize,
        ef_residual: Option<&GpuTensor>,
        active_mask: u64,
    ) -> HipResult<()> {
        check_independent_lanes("gated_delta_net_q8_independent_masked", batch_size)?;
        let full_mask = if batch_size >= 64 {
            u64::MAX
        } else if batch_size == 0 {
            0u64
        } else {
            (1u64 << batch_size) - 1
        };
        if active_mask == full_mask {
            return self.gated_delta_net_q8_independent(
                q_batch,
                k_batch,
                v_batch,
                gate_batch,
                beta_batch,
                s_q8,
                s_scales,
                output_batch,
                batch_size,
                n_heads,
                head_dim,
                ef_residual,
            );
        }
        if active_mask == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        let use_fast = !dn_requant_per_token();
        let (kernel_name, kernel_src, kernel_fn) = if use_fast {
            (
                "gated_delta_net_q8_fast_independent_masked",
                kernels::GATED_DELTA_NET_Q8_FAST_SRC,
                "gated_delta_net_q8_fast_independent_masked",
            )
        } else {
            (
                "gated_delta_net_q8_independent_masked",
                kernels::GATED_DELTA_NET_Q8_SRC,
                "gated_delta_net_q8_independent_masked",
            )
        };
        self.ensure_kernel(kernel_name, kernel_src, kernel_fn)?;
        let n_tiles = (128 / 4) as u32;
        let mut qp = q_batch.buf.as_ptr();
        let mut kp = k_batch.buf.as_ptr();
        let mut vp = v_batch.buf.as_ptr();
        let mut gp = gate_batch.buf.as_ptr();
        let mut bp = beta_batch.buf.as_ptr();
        let mut sp = s_q8.buf.as_ptr();
        let mut scp = s_scales.buf.as_ptr();
        let mut op = output_batch.buf.as_ptr();
        let mut nt = 1i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut fr = reserve_gdn_requant_frames(batch_size as u32) as i32;
        let mut efp: *mut c_void = ef_residual
            .map(|t| t.buf.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        let mut rpt = dn_requant_per_token() as i32;
        let mut mask = active_mask;
        let bytes = crate::profile::gated_delta_net_q8_bytes(1, n_heads, head_dim) * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_q8_batch_seq",
            bytes,
        );
        let result = if use_fast {
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut efp as *mut _ as *mut c_void,
                &mut mask as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "gated_delta_net_q8_fast_independent_masked",
                [n_heads as u32, n_tiles, batch_size as u32],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_u64(mask);
                    b
                },
            )
        } else {
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut efp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void,
                &mut mask as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "gated_delta_net_q8_independent_masked",
                [n_heads as u32, n_tiles, batch_size as u32],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(scp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(fr);
                    b.push_ptr(efp);
                    b.push_i32(rpt);
                    b.push_u64(mask);
                    b
                },
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Batched-sequential FP32 GDN recurrence — full-precision, same 32×32-tile
    /// parallelism as `gated_delta_net_q8_batch_seq`. Use on the FP32
    /// `StateQuant` batched prefill/verify path instead of the slow
    /// 128-thread single-token `gated_delta_net`. State advanced in place.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_batch_seq(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_f32: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_delta_net_f32_batch_seq",
            kernels::GATED_DELTA_NET_F32_BATCH_SEQ_SRC,
            "gated_delta_net_f32_batch_seq",
        )?;

        let n_tiles = (128 / 4) as u32;

        let mut qp = q_batch.buf.as_ptr();
        let mut kp = k_batch.buf.as_ptr();
        let mut vp = v_batch.buf.as_ptr();
        let mut gp = gate_batch.buf.as_ptr();
        let mut bp = beta_batch.buf.as_ptr();
        let mut sp = s_f32.buf.as_ptr();
        let mut op = output_batch.buf.as_ptr();
        let mut nt = n_tokens as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];

        let bytes = crate::profile::gated_delta_net_q8_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f32_batch_seq",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "gated_delta_net_f32_batch_seq",
            [n_heads as u32, n_tiles, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(gp);
                b.push_ptr(bp);
                b.push_ptr(sp);
                b.push_ptr(op);
                b.push_i32(nt);
                b.push_i32(nh);
                b.push_i32(hd);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Chunked (parallel) FP32 GDN — numerically EQUAL to
    /// `gated_delta_net_f32_batch_seq` (oracle gdn_chunked_f32). Same buffer
    /// args plus a `chunk_size` scalar. The cross-chunk dependency (chunk ci's
    /// S_in = chunk ci-1's S_out) is serialized HERE by a host loop over
    /// chunks: one launch per chunk, grid `[n_heads, 1, 1]`, `chunk_index`
    /// passed as a scalar. S advances in place in `s_f32` (same as batch_seq).
    /// `chunk_size` is clamped to [1, 32]; the kernel's static LDS is sized for
    /// CS_MAX=32.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_chunked(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_f32: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        chunk_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_delta_net_f32_chunked",
            kernels::GATED_DELTA_NET_F32_CHUNKED_SRC,
            "gated_delta_net_f32_chunked",
        )?;

        let cs = chunk_size.clamp(1, 32);
        let n_chunks = n_tokens.div_ceil(cs);
        // Threads per workgroup (BLK). The chunked kernel is parameterized over
        // blockDim.x: 32 = 1 wave/4-rows-per-lane, 128 = 4 waves (latency
        // hiding + 1 HD row/lane), 256 = 8 waves. Default 128; override for
        // perf sweeps via HIPFIRE_GDN_BLK.
        let blk: u32 = hipfire_config::developer_var("HIPFIRE_GDN_BLK")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|b| (b.clamp(32, 256) / 32) * 32)
            .unwrap_or(128);

        let qp = q_batch.buf.as_ptr();
        let kp = k_batch.buf.as_ptr();
        let vp = v_batch.buf.as_ptr();
        let gp = gate_batch.buf.as_ptr();
        let bp = beta_batch.buf.as_ptr();
        let sp = s_f32.buf.as_ptr();
        let op = output_batch.buf.as_ptr();

        let bytes = crate::profile::gated_delta_net_q8_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f32_chunked",
            bytes,
        );

        // Host loop over chunks — cross-chunk is serial (S_in = prev S_out).
        for ci in 0..n_chunks {
            let mut qp = qp;
            let mut kp = kp;
            let mut vp = vp;
            let mut gp = gp;
            let mut bp = bp;
            let mut sp = sp;
            let mut op = op;
            let mut nt = n_tokens as i32;
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut cs_i = cs as i32;
            let mut ci_i = ci as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut cs_i as *mut _ as *mut c_void,
                &mut ci_i as *mut _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "gated_delta_net_f32_chunked",
                [n_heads as u32, 1, 1],
                [blk, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(qp);
                    b.push_ptr(kp);
                    b.push_ptr(vp);
                    b.push_ptr(gp);
                    b.push_ptr(bp);
                    b.push_ptr(sp);
                    b.push_ptr(op);
                    b.push_i32(nt);
                    b.push_i32(nh);
                    b.push_i32(hd);
                    b.push_i32(cs_i);
                    b.push_i32(ci_i);
                    b
                },
            )?;
        }

        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        Ok(())
    }

    /// GDN recurrence with Q4-quantized S state.
    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_q4(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        s_q4: &GpuTensor,
        s_scales: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_delta_net_q4",
            kernels::GATED_DELTA_NET_Q4_SRC,
            "gated_delta_net_q4",
        )?;
        let func = &self.functions["gated_delta_net_q4"];
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut gp = gate.buf.as_ptr();
        let mut bp = beta.buf.as_ptr();
        let mut sp = s_q4.buf.as_ptr();
        let mut scp = s_scales.buf.as_ptr();
        let mut op = output.buf.as_ptr();
        let mut nt = n_tokens as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [128, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// Alpha gate compute: alpha[i] = softplus(alpha[i] + dt_bias[i]) * (-exp(a_log[i])).
    /// Replaces 85µs CPU roundtrip with ~3µs GPU kernel.
    #[cfg(feature = "deltanet")]
    pub fn alpha_gate_f32(
        &mut self,
        alpha: &GpuTensor,
        dt_bias: &GpuTensor,
        a_log: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("alpha_gate", kernels::ALPHA_GATE_SRC, "alpha_gate_f32")?;
        let func = &self.functions["alpha_gate_f32"];
        let mut ap = alpha.buf.as_ptr();
        let mut dp = dt_bias.buf.as_ptr();
        let mut lp = a_log.buf.as_ptr();
        let mut nv = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut ap as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = n * 4 * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", "alpha_gate_f32", bytes);
        let result = unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Scale vector by constant: x[i] *= scale. Replaces 48µs CPU roundtrip.
    #[cfg(feature = "deltanet")]
    pub fn scale_f32(&mut self, x: &GpuTensor, scale: f32) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("scale_f32", kernels::SCALE_F32_SRC, "scale_f32")?;
        let func = &self.functions["scale_f32"];
        let n = x.numel();
        let mut xp = x.buf.as_ptr();
        let mut nv = n as i32;
        let mut sv = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut xp as *mut _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
            &mut sv as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise1_bytes(n);
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", "scale_f32", bytes);
        let result = unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Recorder-aware scale for kernels that are part of a retained forward.
    /// Input staging intentionally uses [`Self::scale_f32`] outside the tape.
    #[cfg(feature = "deltanet")]
    pub fn scale_f32_recorded(&mut self, x: &GpuTensor, scale: f32) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("scale_f32", kernels::SCALE_F32_SRC, "scale_f32")?;
        let n = x.numel();
        let xp = x.buf.as_ptr();
        let nv = n as i32;
        let sv = scale;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &nv as *const _ as *mut c_void,
            &sv as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        self.launch_maybe_blob(
            "scale_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(nv);
                b.push_f32(sv);
                b
            },
        )
    }

    /// Fused `y[i] += c * x[i]` with a CPU-supplied scalar. Merges the
    /// (scale_f32 + add_inplace_f32) pair used by the MoE routed-expert
    /// epilogue — one kernel launch instead of two.
    pub fn scaled_add_inplace_cpu_scalar_f32(
        &mut self,
        y: &GpuTensor,
        x: &GpuTensor,
        c: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "scaled_add_inplace",
            kernels::SCALED_ADD_INPLACE_SRC,
            "scaled_add_inplace_cpu_scalar_f32",
        )?;
        let func = &self.functions["scaled_add_inplace_cpu_scalar_f32"];
        let n = y.numel();
        let mut yp = y.buf.as_ptr();
        let mut xp = x.buf.as_ptr();
        let mut cv = c;
        let mut nv = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut yp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut cv as *mut _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise1_bytes(n);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "scaled_add_inplace_cpu_scalar_f32",
            bytes,
        );
        let result = unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fused `y[i] += c_buf[0] * x[i]` where `c_buf` is a 1-element GPU
    /// tensor. Used by the MoE shared-expert epilogue: the scalar gate
    /// is `sigmoid(W_shared_gate · x)` computed entirely on-device, so
    /// passing the result by device pointer saves the D2H sync that a
    /// plain `scale_f32(c_host)` would require.
    pub fn scaled_add_inplace_gpu_scalar_f32(
        &mut self,
        y: &GpuTensor,
        x: &GpuTensor,
        c_buf: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "scaled_add_inplace",
            kernels::SCALED_ADD_INPLACE_SRC,
            "scaled_add_inplace_gpu_scalar_f32",
        )?;
        let n = y.numel();
        let yp = y.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let cp = c_buf.buf.as_ptr();
        let nv = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &yp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &nv as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise1_bytes(n);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "scaled_add_inplace_gpu_scalar_f32",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "scaled_add_inplace_gpu_scalar_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(xp);
                b.push_ptr(cp);
                b.push_i32(nv);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fused conv1d (kernel_size=4) + SiLU decode.
    /// Batched sigmoid-scaled residual add: `y[t,:] += sigmoid(scalars[t]) * x[t,:]`.
    /// `y` and `x` are `[n × dim]` f32; `scalars` is `[n]` pre-sigmoid logits.
    /// Batched analog of `sigmoid_f32` + `scaled_add_inplace_gpu_scalar_f32` used
    /// to fold the Q8 shared-expert down output into the residual stream in the
    /// E8 MoE batched-prefill body.
    pub fn sigmoid_scaled_residual_add_batched_f32(
        &mut self,
        y: &GpuTensor,
        x: &GpuTensor,
        scalars: &GpuTensor,
        n: usize,
        dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "sigmoid_scaled_residual_add_batched",
            kernels::SIGMOID_SCALED_RESIDUAL_ADD_BATCHED_SRC,
            "sigmoid_scaled_residual_add_batched_f32",
        )?;
        let yp = y.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let sp = scalars.buf.as_ptr();
        let nv = n as i32;
        let dv = dim as i32;
        let total = (n * dim) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &yp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &nv as *const _ as *mut c_void,
            &dv as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = (total + block - 1) / block;
        self.launch_maybe_blob(
            "sigmoid_scaled_residual_add_batched_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(xp);
                b.push_ptr(sp);
                b.push_i32(nv);
                b.push_i32(dv);
                b
            },
        )
    }

    #[cfg(feature = "deltanet")]
    pub fn conv1d_silu_f32(
        &mut self,
        output: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        n_channels: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("conv1d_silu", kernels::CONV1D_SILU_SRC, "conv1d_silu_f32")?;
        let func = &self.functions["conv1d_silu_f32"];
        let mut op = output.buf.as_ptr();
        let mut ip = input.buf.as_ptr();
        let mut wp = weight.buf.as_ptr();
        let mut sp = state.buf.as_ptr();
        let mut nc = n_channels as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut op as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        let block = 256u32;
        let grid = ((n_channels as u32) + block - 1) / block;
        let bytes = crate::profile::conv1d_silu_bytes(n_channels);
        let timer = crate::profile::begin_timer(&self.hip, "deltanet", "conv1d_silu_f32", bytes);
        let result = unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fused conv1d+SiLU that writes directly to Q/K/V buffers, replacing
    /// the conv1d_silu_f32 + three DtoD split copies in the DeltaNet path.
    /// Channel layout: [Q (k_dim) | K (k_dim) | V (v_dim)] — matches the
    /// wqkv projection output layout.
    #[cfg(feature = "deltanet")]
    pub fn conv1d_silu_split_f32(
        &mut self,
        q_out: &GpuTensor,
        k_out: &GpuTensor,
        v_out: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        k_dim: usize,
        v_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.conv1d_silu_split_f32_n(q_out, k_out, v_out, input, weight, state, k_dim, v_dim, 1)
    }

    /// gfx1100/gfx1201 decode-only conv+SiLU+Q/K normalization fusion. The five
    /// compile-time block shapes are intentionally separate kernels so the
    /// screen changes cooperative work distribution rather than only metadata.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_split_qknorm(
        &mut self,
        q_out: &GpuTensor,
        k_out: &GpuTensor,
        v_out: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        k_dim: usize,
        v_dim: usize,
        n_heads: usize,
        head_dim: usize,
        q_scale: f32,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (kernel_name, kernel_src, block) =
            match hipfire_config::developer_var("HIPFIRE_CONV_QKNORM_SHAPE")
                .ok()
                .as_deref()
            {
                Some("b32") => (
                    "conv1d_silu_split_qknorm_b32",
                    kernels::CONV1D_SILU_SPLIT_QKNORM_B32_SRC,
                    32u32,
                ),
                Some("b64") => (
                    "conv1d_silu_split_qknorm_b64",
                    kernels::CONV1D_SILU_SPLIT_QKNORM_B64_SRC,
                    64u32,
                ),
                Some("b128") => (
                    "conv1d_silu_split_qknorm_b128",
                    kernels::CONV1D_SILU_SPLIT_QKNORM_B128_SRC,
                    128u32,
                ),
                Some("b512") => (
                    "conv1d_silu_split_qknorm_b512",
                    kernels::CONV1D_SILU_SPLIT_QKNORM_B512_SRC,
                    512u32,
                ),
                _ => (
                    "conv1d_silu_split_qknorm_b256",
                    kernels::CONV1D_SILU_SPLIT_QKNORM_B256_SRC,
                    256u32,
                ),
            };
        self.ensure_kernel(kernel_name, kernel_src, kernel_name)?;

        let qp = q_out.buf.as_ptr();
        let kp = k_out.buf.as_ptr();
        let vp = v_out.buf.as_ptr();
        let ip = input.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let qs = q_scale;
        let ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &qs as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
        ];
        let heads_per_wg = if block >= 256 { block / 256 } else { 1 };
        let qk_blocks = (n_heads as u32 + heads_per_wg - 1) / heads_per_wg;
        let v_blocks = (v_dim as u32 + block - 1) / block;
        let grid = qk_blocks + v_blocks;
        let bytes = crate::profile::conv1d_silu_bytes(2 * k_dim + v_dim);
        let timer = crate::profile::begin_timer(&self.hip, "deltanet", kernel_name, bytes);
        let result = self.launch_maybe_blob(
            kernel_name,
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_f32(qs);
                b.push_f32(ep);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// gfx1100 decode experiment: use one extra workgroup in the existing
    /// conv/QK-normalization launch to prepare the independent DeltaNet beta
    /// and alpha scalars. This removes the standalone scalar launch without
    /// enlarging the hot QKVZA projection kernel.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_split_qknorm_scalar_prep_gfx1100(
        &mut self,
        q_out: &GpuTensor,
        k_out: &GpuTensor,
        v_out: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        beta: &GpuTensor,
        alpha: &GpuTensor,
        dt_bias: &GpuTensor,
        a_log: &GpuTensor,
        k_dim: usize,
        v_dim: usize,
        n_heads: usize,
        head_dim: usize,
        q_scale: f32,
        eps: f32,
        n_v_heads: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let gfx1100_route = self.arch_caps.is_gfx1100()
            || (self.arch_caps.is_gfx1101()
                && hipfire_config::developer_var("HIPFIRE_GFX1101_GFX1100_CAMPAIGN").as_deref()
                    == Ok("1"));
        if !gfx1100_route || head_dim != 128 || n_v_heads > 256 {
            return Err(hip_bridge::HipError::new(
                0,
                "conv scalar-prep fusion requires gfx1100, head_dim=128, n_v_heads<=256",
            ));
        }

        const KERNEL: &str = "conv1d_silu_split_qknorm_b256_scalar_prep";
        const BLOCK: u32 = 256;
        self.ensure_kernel(
            KERNEL,
            kernels::CONV1D_SILU_SPLIT_QKNORM_B256_SCALAR_PREP_SRC,
            KERNEL,
        )?;

        let qp = q_out.buf.as_ptr();
        let kp = k_out.buf.as_ptr();
        let vp = v_out.buf.as_ptr();
        let ip = input.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let ap = alpha.buf.as_ptr();
        let dp = dt_bias.buf.as_ptr();
        let lp = a_log.buf.as_ptr();
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let qs = q_scale;
        let ep = eps;
        let nvh = n_v_heads as i32;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &dp as *const _ as *mut c_void,
            &lp as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &qs as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
            &nvh as *const _ as *mut c_void,
        ];
        let heads_per_wg = BLOCK / 256;
        let qk_blocks = (n_heads as u32 + heads_per_wg - 1) / heads_per_wg;
        let v_blocks = (v_dim as u32 + BLOCK - 1) / BLOCK;
        let grid = qk_blocks + v_blocks + 1;
        let bytes = crate::profile::conv1d_silu_bytes(2 * k_dim + v_dim) + n_v_heads * 4 * 4;
        let timer = crate::profile::begin_timer(&self.hip, "deltanet", KERNEL, bytes);
        let result =
            self.launch_maybe_blob(KERNEL, [grid, 1, 1], [BLOCK, 1, 1], 0, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_ptr(bp);
                b.push_ptr(ap);
                b.push_ptr(dp);
                b.push_ptr(lp);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_f32(qs);
                b.push_f32(ep);
                b.push_i32(nvh);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched conv1d + silu + Q/K/V split. Processes `n_tokens` tokens in
    /// order through the conv, advancing the ring-buffer state N times
    /// (identical state trajectory to calling the single-token variant N
    /// times). `input` / `q_out` / `k_out` / `v_out` are all [N × stride]
    /// row-major.
    #[cfg(feature = "deltanet")]
    pub fn conv1d_silu_split_f32_n(
        &mut self,
        q_out: &GpuTensor,
        k_out: &GpuTensor,
        v_out: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        k_dim: usize,
        v_dim: usize,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "conv1d_silu_split",
            kernels::CONV1D_SILU_SPLIT_SRC,
            "conv1d_silu_split_f32",
        )?;
        let qp = q_out.buf.as_ptr();
        let kp = k_out.buf.as_ptr();
        let vp = v_out.buf.as_ptr();
        let ip = input.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let nt = n_tokens as i32;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        let n_channels = 2 * k_dim + v_dim;
        let block = 256u32;
        let grid = ((n_channels as u32) + block - 1) / block;
        let bytes = crate::profile::conv1d_silu_bytes(n_channels) * n_tokens;
        let timer =
            crate::profile::begin_timer(&self.hip, "deltanet", "conv1d_silu_split_f32_n", bytes);
        let result = self.launch_maybe_blob(
            "conv1d_silu_split_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(nt);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// gfx1201 batched prefill GDN preamble fusion (slice P): sigmoid(beta) +
    /// alpha gate + conv1d + SiLU + split + Q/K norm + scale + interleave in
    /// ONE launch (`gdn_pre_batched_gfx1201`). Byte-exact vs the 3-launch
    /// sequence; the launcher gates every admission condition the kernel
    /// header requires (exact gfx1201 is checked at the dispatch site).
    /// `q_raw`/`k_raw` stores are kept (v1).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_pre_batched_gfx1201(
        &mut self,
        beta: &GpuTensor,
        alpha: &GpuTensor,
        dt_bias: &GpuTensor,
        a_log: &GpuTensor,
        qkv_in: &GpuTensor,
        conv_w: &GpuTensor,
        conv_state: &GpuTensor,
        q_raw: &GpuTensor,
        k_raw: &GpuTensor,
        v_out: &GpuTensor,
        q_dst: &GpuTensor,
        k_dst: &GpuTensor,
        n_v_heads: usize,
        n_key_heads: usize,
        ratio: usize,
        k_dim: usize,
        v_dim: usize,
        n_tokens: usize,
        q_scale: f32,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const KERNEL: &str = "gdn_pre_batched_gfx1201";
        const BLOCK: u32 = 256;
        const R: usize = 32;
        self.ensure_kernel(KERNEL, kernels::GDN_PRE_BATCHED_GFX1201_SRC, KERNEL)?;
        let bp = beta.buf.as_ptr();
        let ap = alpha.buf.as_ptr();
        let dtp = dt_bias.buf.as_ptr();
        let alp = a_log.buf.as_ptr();
        let ip = qkv_in.buf.as_ptr();
        let wp = conv_w.buf.as_ptr();
        let sp = conv_state.buf.as_ptr();
        let qrp = q_raw.buf.as_ptr();
        let krp = k_raw.buf.as_ptr();
        let vp = v_out.buf.as_ptr();
        let qdp = q_dst.buf.as_ptr();
        let kdp = k_dst.buf.as_ptr();
        let nvh = n_v_heads as i32;
        let nkh = n_key_heads as i32;
        let ra = ratio as i32;
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let qkv = (2 * k_dim + v_dim) as i32;
        let nt = n_tokens as i32;
        let qs = q_scale;
        let ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &bp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &dtp as *const _ as *mut c_void,
            &alp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &qrp as *const _ as *mut c_void,
            &krp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &qdp as *const _ as *mut c_void,
            &kdp as *const _ as *mut c_void,
            &nvh as *const _ as *mut c_void,
            &nkh as *const _ as *mut c_void,
            &ra as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &qkv as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &qs as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
        ];
        let n_groups = (n_tokens + R - 1) / R;
        let qk_blocks = n_key_heads * n_groups;
        let v_blocks = (v_dim + BLOCK as usize - 1) / BLOCK as usize;
        let grid = (qk_blocks + v_blocks * n_groups + n_groups) as u32;
        // Distinct DRAM: qkv read + raw write + normed q/k write +
        // beta/alpha read+write (weights/ring negligible, L2-resident).
        let n = n_tokens;
        let bytes = n * (2 * k_dim + v_dim) * 4
            + n * (2 * k_dim + v_dim) * 4
            + 2 * n * n_v_heads * 128 * 4
            + 4 * n * n_v_heads * 4;
        let timer = crate::profile::begin_timer(&self.hip, "deltanet", KERNEL, bytes);
        let result =
            self.launch_maybe_blob(KERNEL, [grid, 1, 1], [BLOCK, 1, 1], 0, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(bp);
                b.push_ptr(ap);
                b.push_ptr(dtp);
                b.push_ptr(alp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_ptr(qrp);
                b.push_ptr(krp);
                b.push_ptr(vp);
                b.push_ptr(qdp);
                b.push_ptr(kdp);
                b.push_i32(nvh);
                b.push_i32(nkh);
                b.push_i32(ra);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(qkv);
                b.push_i32(nt);
                b.push_f32(qs);
                b.push_f32(ep);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Runtime head geometry of the gfx1201-source GDN chunk kernels (head dim
    /// 128): key head `h` serves value heads `h * ratio..(h + 1) * ratio`, and
    /// their per-head tables hold at most 48 value heads.
    #[cfg(feature = "deltanet")]
    fn gdn_chunk_check_heads(n_key_heads: usize, n_value_heads: usize) -> HipResult<()> {
        if n_key_heads == 0
            || n_value_heads == 0
            || n_value_heads > 48
            || n_value_heads % n_key_heads != 0
        {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "GDN chunk kernels: unsupported heads (key {n_key_heads}, value \
                     {n_value_heads}); need 0 < key, 0 < value <= 48, value % key == 0"
                ),
            ));
        }
        Ok(())
    }

    /// The gfx11-specific chunk kernels (`gdn_chunk_prep_gfx11`,
    /// `gdn_chunk_kkt_solve_gfx1100`, `gdn_chunk_scan_gfx1151`) keep the fixed
    /// 16 key / 48 value head geometry and their original kernarg ABI.
    #[cfg(feature = "deltanet")]
    fn gdn_chunk_fixed_heads(n_key_heads: usize, n_value_heads: usize) -> HipResult<()> {
        if (n_key_heads, n_value_heads) != (16, 48) {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "GDN chunk: the gfx11-specific kernels support only 16 key / 48 value \
                     heads, got {n_key_heads} / {n_value_heads}"
                ),
            ));
        }
        Ok(())
    }

    /// Row-major GDN preparation is exact on gfx11.
    #[cfg(feature = "deltanet")]
    fn gdn_chunk_prep_gfx11(&self) -> bool {
        matches!(self.arch.as_str(), "gfx1100" | "gfx1151")
    }

    #[cfg(feature = "deltanet")]
    fn gdn_chunk_kkt_gfx1100(&self) -> bool {
        self.arch == "gfx1100"
    }

    /// One KKT launch per layer ([`Self::gdn_chunk_kkt_solve_batched`]) instead
    /// of one per commit segment (exact gfx1201, byte-identical). The caller
    /// also requires 64-row-aligned segments and more than one of them.
    #[cfg(feature = "deltanet")]
    pub fn gdn_kkt_batched_enabled(&self) -> bool {
        self.arch == "gfx1201"
    }

    /// One chunk-scan launch per layer ([`Self::gdn_chunk_scan_layer_mseg`])
    /// instead of one per 512-row commit segment (gfx1201 bf16 `out` only).
    /// The caller also requires batched KKT A blocks for every row.
    #[cfg(feature = "deltanet")]
    pub fn gdn_scan_mseg_enabled(&self, out: GdnScanOut, segment_rows: usize) -> bool {
        self.arch == "gfx1201"
            && out == GdnScanOut::Bf16
            && segment_rows == 512
            && hipfire_config::developer_var("HIPFIRE_GDN_SCAN_OUT_EMU").is_err()
    }

    /// Every 512-row commit segment of one layer's GDN chunk scan in one
    /// launch (`gdn_chunk_scan_bf16_mseg`): the same segments, in order, as
    /// successive [`Self::gdn_chunk_scan_segment`] calls with `kkt = false`
    /// over `a` holding the batched KKT's A for all `n_tokens` rows. Between
    /// segments the state takes the q8/scale/EF round trip in registers, so
    /// `out` and the final state are byte-identical; only the last segment
    /// stores the state. The state enters as Q8 + EF and leaves quantized at the
    /// call end; [`Self::gdn_chunk_scan_layer_mseg_ex`] takes explicit modes.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk_scan_layer_mseg(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        a: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        state_q8: &GpuTensor,
        state_scales: &GpuTensor,
        ef_residual: &GpuTensor,
        out: &GpuTensor,
        n_tokens: usize,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        if n_tokens == 0 {
            return Ok(());
        }
        self.gdn_chunk_scan_layer_mseg_ex(
            q,
            k,
            v,
            a,
            g,
            beta,
            &GdnScanEntry::Q8Ef {
                codes: state_q8,
                scales: state_scales,
                ef: ef_residual,
            },
            &GdnScanExit::Seal {
                codes: state_q8,
                scales: state_scales,
                ef: Some(ef_residual),
            },
            out,
            n_tokens,
            n_key_heads,
            n_value_heads,
        )
    }

    /// Resolve the gfx1100/gfx1151/gfx1201 chunk scan modules before any
    /// admitted route mutates its input scratch or persistent convolution state.
    /// `out` selects the scan variant [`Self::gdn_chunk_scan_segment`] will run.
    #[cfg(feature = "deltanet")]
    pub fn gdn_chunk_prepare(&mut self, out: GdnScanOut) -> HipResult<()> {
        self.gdn_chunk_prep_module()?;
        if self.gdn_chunk_kkt_gfx1100() {
            self.ensure_kernel(
                "gdn_chunk_kkt_solve_gfx1100",
                kernels::GDN_CHUNK_KKT_SOLVE_GFX1100_SRC,
                "gdn_chunk_kkt_solve_gfx1100",
            )?;
        } else {
            self.ensure_kernel(
                "gdn_chunk_kkt_solve",
                kernels::GDN_CHUNK_KKT_SOLVE_SRC,
                "gdn_chunk_kkt_solve",
            )?;
            if self.gdn_kkt_batched_enabled() {
                self.ensure_kernel(
                    "gdn_chunk_kkt_solve_batched",
                    kernels::GDN_CHUNK_KKT_SOLVE_BATCHED_SRC,
                    "gdn_chunk_kkt_solve_batched",
                )?;
            }
        }
        let (scan_module, scan_source) = self.gdn_chunk_scan_module(out)?;
        self.ensure_kernel(scan_module, scan_source, scan_module)?;
        if self.gdn_kkt_batched_enabled() && self.gdn_scan_mseg_enabled(out, 512) {
            self.ensure_kernel(
                "gdn_chunk_scan_bf16_mseg",
                kernels::GDN_CHUNK_SCAN_BF16_MSEG_SRC,
                "gdn_chunk_scan_bf16_mseg",
            )?;
        }
        Ok(())
    }

    /// Chunk-scan `out` format for a gfx1201 LA layer whose output producer has
    /// an `_xbf16` twin; `route_default` is that route's shipped format.
    /// `HIPFIRE_GDN_SCAN_OUT=f32|bf16` overrides it; the
    /// `HIPFIRE_GDN_SCAN_OUT_EMU` diagnostic implies the f32 plane. Always f32
    /// off gfx1201.
    #[cfg(feature = "deltanet")]
    pub fn gdn_scan_out(&self, route_default: GdnScanOut) -> HipResult<GdnScanOut> {
        if self.arch != "gfx1201" {
            return Ok(GdnScanOut::F32);
        }
        let emu = hipfire_config::developer_var("HIPFIRE_GDN_SCAN_OUT_EMU").is_ok();
        match hipfire_config::developer_var("HIPFIRE_GDN_SCAN_OUT").ok().as_deref() {
            None if emu => Ok(GdnScanOut::F32),
            None => Ok(route_default),
            Some("f32") => Ok(GdnScanOut::F32),
            Some("bf16") if !emu => Ok(GdnScanOut::Bf16),
            Some(v) => Err(hip_bridge::HipError::new(
                0,
                &format!("HIPFIRE_GDN_SCAN_OUT={v}: expected f32|bf16 (bf16 excludes HIPFIRE_GDN_SCAN_OUT_EMU)"),
            )),
        }
    }

    #[cfg(feature = "deltanet")]
    fn gdn_chunk_prep_module(&mut self) -> HipResult<()> {
        self.bind_thread()?;
        if self.gdn_chunk_prep_gfx11() {
            self.ensure_kernel(
                "gdn_chunk_prep_gfx11",
                kernels::GDN_CHUNK_PREP_GFX11_SRC,
                "gdn_chunk_prep_gfx11",
            )
        } else {
            self.ensure_kernel(
                "gdn_chunk_prep",
                kernels::GDN_CHUNK_PREP_SRC,
                "gdn_chunk_prep",
            )
        }
    }

    /// Chunk-scan module (= symbol) writing `out` in the given format.
    /// `HIPFIRE_GDN_SCAN_OUT_EMU=bf16|f16` (gfx1201, f32 `out` only) is a
    /// quality diagnostic that rounds every `out` value to bf16/f16 RNE while
    /// keeping the f32 store; `emu_bf16` is the byte oracle of the bf16 plane.
    /// Exact gfx1151 runs its pipelined twin (`gdn_chunk_scan_gfx1151`,
    /// byte-identical).
    #[cfg(feature = "deltanet")]
    fn gdn_chunk_scan_module(&self, out: GdnScanOut) -> HipResult<(&'static str, &'static str)> {
        let emu = hipfire_config::developer_var("HIPFIRE_GDN_SCAN_OUT_EMU").ok();
        match (self.arch.as_str(), out, emu.as_deref()) {
            ("gfx1201", GdnScanOut::Bf16, None) => Ok(("gdn_chunk_scan_bf16", kernels::GDN_CHUNK_SCAN_BF16_SRC)),
            ("gfx1151", GdnScanOut::F32, None) => {
                Ok(("gdn_chunk_scan_gfx1151", kernels::GDN_CHUNK_SCAN_GFX1151_SRC))
            }
            (_, GdnScanOut::F32, None) => Ok(("gdn_chunk_scan", kernels::GDN_CHUNK_SCAN_SRC)),
            ("gfx1201", GdnScanOut::F32, Some("bf16")) => {
                Ok(("gdn_chunk_scan_emu_bf16", kernels::GDN_CHUNK_SCAN_EMU_BF16_SRC))
            }
            ("gfx1201", GdnScanOut::F32, Some("f16")) => {
                Ok(("gdn_chunk_scan_emu_f16", kernels::GDN_CHUNK_SCAN_EMU_F16_SRC))
            }
            (arch, out, emu) => Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "GDN chunk scan: out {out:?} with HIPFIRE_GDN_SCAN_OUT_EMU={emu:?} is unsupported on {arch} \
                     (emulation needs gfx1201, an f32 plane and bf16|f16)"
                ),
            )),
        }
    }
    /// GDN chunk scan preamble for gfx1100/gfx1151/gfx1201. The compact Q/K/V
    /// buffers are BF16 byte views borrowed from the ordinary prefill scratch.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk_prep(
        &mut self,
        input: &GpuTensor,
        conv_weight: &GpuTensor,
        conv_state: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        dt_bias: &GpuTensor,
        a_log: &GpuTensor,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        n_tokens: usize,
        q_scale: f32,
        eps: f32,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        self.gdn_chunk_prep_launch(
            [
                input,
                conv_weight,
                conv_state,
                g,
                beta,
                dt_bias,
                a_log,
                q,
                k,
                v,
            ]
            .map(|t| t.buf.as_ptr()),
            n_tokens,
            q_scale,
            eps,
            n_key_heads,
            n_value_heads,
        )
    }

    /// [`Self::gdn_chunk_prep`] over device addresses in the argument order
    /// `[input, conv_weight, conv_state, g, beta, dt_bias, a_log, q, k, v]` (row
    /// views of larger planes: the stream executor preps tile groups in place).
    #[cfg(feature = "deltanet")]
    fn gdn_chunk_prep_launch(
        &mut self,
        ptrs: [*mut c_void; 10],
        n_tokens: usize,
        q_scale: f32,
        eps: f32,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        self.gdn_chunk_prep_module()?;
        let gfx11 = self.gdn_chunk_prep_gfx11();
        if gfx11 {
            Self::gdn_chunk_fixed_heads(n_key_heads, n_value_heads)?;
        }
        let prep_module = if gfx11 {
            "gdn_chunk_prep_gfx11"
        } else {
            "gdn_chunk_prep"
        };
        let chunks = ((n_tokens + 63) / 64) as u32;
        let units_y = (2 * n_key_heads + n_value_heads).div_ceil(8) as u32;
        let grid = if gfx11 {
            [10, chunks, 1]
        } else {
            [chunks, units_y, 1]
        };

        let [xp, wp, sp, gp, bp, dtp, alp, qp, kp, vp] = ptrs;
        let nt = n_tokens as i32;
        let qs = q_scale;
        let ep = eps;
        let (hk, hv) = (n_key_heads as u32, n_value_heads as u32);
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &dtp as *const _ as *mut c_void,
            &alp as *const _ as *mut c_void,
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &qs as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
        ];
        if !gfx11 {
            params.push(&hk as *const _ as *mut c_void);
            params.push(&hv as *const _ as *mut c_void);
        }
        self.launch_maybe_blob(prep_module, grid, [256, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(xp);
            b.push_ptr(wp);
            b.push_ptr(sp);
            b.push_ptr(gp);
            b.push_ptr(bp);
            b.push_ptr(dtp);
            b.push_ptr(alp);
            b.push_ptr(qp);
            b.push_ptr(kp);
            b.push_ptr(vp);
            b.push_i32(nt);
            b.push_f32(qs);
            b.push_f32(ep);
            if !gfx11 {
                b.push_u32(hk);
                b.push_u32(hv);
            }
            b
        })
    }

    /// The fused F2 QKVZA+GDN route (gfx1201). The GEMM itself is admitted
    /// separately by [`Self::gemm_qkvza_mq4g256v2_fp8_gdn_prepared`].
    #[cfg(feature = "deltanet")]
    pub fn gdn_prep_fused_enabled(&self) -> bool {
        self.arch == "gfx1201"
    }

    /// JIT the completion pass before the projection mutates anything.
    #[cfg(feature = "deltanet")]
    pub fn gdn_chunk_prep_fixup_prepare(&mut self) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gdn_chunk_prep_fixup",
            kernels::GDN_CHUNK_PREP_FIXUP_SRC,
            "gdn_chunk_prep_fixup",
        )
    }

    /// Completion pass after the F2 QKVZA+GDN GEMM (`gemm_mq4g256v2_fp8_qkvzagdn_row_b1`):
    /// same ABI as [`Self::gdn_chunk_prep`], where `input` holds only the raw rows
    /// that GEMM left (tile positions 0..2 / 125..127 and the last three tokens).
    /// Grid `(max(ceil(T/64), ceil(T/128)), 1 + ceil((2 * n_key_heads + n_value_heads) / 8))`:
    /// row 0 owns the C64 gates, the rest the q/k/v units of every tile head and the
    /// persistent conv ring (27B: 16 key / 48 value heads, grid y 11).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk_prep_fixup(
        &mut self,
        input: &GpuTensor,
        conv_weight: &GpuTensor,
        conv_state: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        dt_bias: &GpuTensor,
        a_log: &GpuTensor,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        n_tokens: usize,
        q_scale: f32,
        eps: f32,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        self.gdn_chunk_prep_fixup_launch(
            [
                input,
                conv_weight,
                conv_state,
                g,
                beta,
                dt_bias,
                a_log,
                q,
                k,
                v,
            ]
            .map(|t| t.buf.as_ptr()),
            n_tokens,
            q_scale,
            eps,
            n_key_heads,
            n_value_heads,
        )
    }

    /// [`Self::gdn_chunk_prep_fixup`] over device addresses in the argument order
    /// `[input, conv_weight, conv_state, g, beta, dt_bias, a_log, q, k, v]` (row
    /// views of larger planes: the stream executor completes the fused QKVZA's
    /// whole-tile run in place). Mirrors [`Self::gdn_chunk_prep_launch`].
    #[cfg(feature = "deltanet")]
    fn gdn_chunk_prep_fixup_launch(
        &mut self,
        ptrs: [*mut c_void; 10],
        n_tokens: usize,
        q_scale: f32,
        eps: f32,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        const MODULE: &str = "gdn_chunk_prep_fixup";
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        self.gdn_chunk_prep_fixup_prepare()?;
        let grid_x = n_tokens.div_ceil(64).max(n_tokens.div_ceil(128)) as u32;
        let grid_y = (1 + (2 * n_key_heads + n_value_heads).div_ceil(8)) as u32;
        let (hk, hv) = (n_key_heads as u32, n_value_heads as u32);
        let nt = n_tokens as i32;
        let mut params: Vec<*mut c_void> =
            ptrs.iter().map(|p| p as *const _ as *mut c_void).collect();
        params.extend([
            &nt as *const _ as *mut c_void,
            &q_scale as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &hk as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
        ]);
        self.launch_maybe_blob(
            MODULE,
            [grid_x, grid_y, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                for p in ptrs {
                    b.push_ptr(p);
                }
                b.push_i32(nt);
                b.push_f32(q_scale);
                b.push_f32(eps);
                b.push_u32(hk);
                b.push_u32(hv);
                b
            },
        )
    }

    /// [`Self::gdn_chunk_scan_segment`]'s KKT solve for every row of the layer
    /// chunk in one launch (`gdn_chunk_kkt_solve_batched`, row0 = 0, T =
    /// `n_tokens`, grid [n_key_heads, chunks]): chunk c's A block lands at
    /// row 64c of `a`, so the segment at `row0` (a multiple of 64) reads it
    /// from `a` offset by `row0` rows. Gated by
    /// [`Self::gdn_kkt_batched_enabled`]; each segment then runs with `kkt = false`.
    #[cfg(feature = "deltanet")]
    pub fn gdn_chunk_kkt_solve_batched(
        &mut self,
        k: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        a: &GpuTensor,
        n_tokens: usize,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        self.gdn_chunk_kkt_batched_launch(
            k.buf.as_ptr(),
            g.buf.as_ptr(),
            beta.buf.as_ptr(),
            a.buf.as_ptr(),
            n_tokens,
            n_key_heads,
            n_value_heads,
        )
    }

    /// [`Self::gdn_chunk_kkt_solve_batched`] over device addresses (row views of a
    /// larger plane: the stream executor solves tile groups in place).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_chunk_kkt_batched_launch(
        &mut self,
        kp: *mut c_void,
        gp: *mut c_void,
        bp: *mut c_void,
        ap: *mut c_void,
        n_tokens: usize,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        self.bind_thread()?;
        const SYMBOL: &str = "gdn_chunk_kkt_solve_batched";
        self.ensure_kernel(SYMBOL, kernels::GDN_CHUNK_KKT_SOLVE_BATCHED_SRC, SYMBOL)?;
        let r0 = 0i32;
        let nt = n_tokens as i32;
        let (hk, hv) = (n_key_heads as u32, n_value_heads as u32);
        let mut params: Vec<*mut c_void> = vec![
            &kp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &r0 as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &hk as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            SYMBOL,
            [hk, n_tokens.div_ceil(64) as u32, 1],
            [128, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(kp);
                b.push_ptr(gp);
                b.push_ptr(bp);
                b.push_ptr(ap);
                b.push_i32(r0);
                b.push_i32(nt);
                b.push_u32(hk);
                b.push_u32(hv);
                b
            },
        )
    }

    /// One non-batched KKT launch (`gdn_chunk_kkt_solve` / `_gfx1100`, `t <= 512`):
    /// k/g/beta are read from row `row0` and the A blocks land at `ap`, relative
    /// to that segment. The caller has resolved the module.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_chunk_kkt_segment_launch(
        &mut self,
        kp: *mut c_void,
        gp: *mut c_void,
        bp: *mut c_void,
        ap: *mut c_void,
        row0: i32,
        t: usize,
        hk: u32,
        hv: u32,
    ) -> HipResult<()> {
        let gfx1100 = self.gdn_chunk_kkt_gfx1100();
        let (symbol, heads) = if gfx1100 {
            ("gdn_chunk_kkt_solve_gfx1100", 48u32)
        } else {
            ("gdn_chunk_kkt_solve", hk)
        };
        let nt = t as i32;
        let mut params: Vec<*mut c_void> = vec![
            &kp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &row0 as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        if !gfx1100 {
            params.push(&hk as *const _ as *mut c_void);
            params.push(&hv as *const _ as *mut c_void);
        }
        self.launch_maybe_blob(
            symbol,
            [t.div_ceil(64) as u32, heads, 1],
            [128, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(kp);
                b.push_ptr(gp);
                b.push_ptr(bp);
                b.push_ptr(ap);
                b.push_i32(row0);
                b.push_i32(nt);
                if !gfx1100 {
                    b.push_u32(hk);
                    b.push_u32(hv);
                }
                b
            },
        )
    }

    /// Bind one state-plane kernarg slot, refusing two different buffers: the
    /// scan kernels load and store the Q8 planes through one pointer set.
    #[cfg(feature = "deltanet")]
    fn gdn_scan_bind(slot: &mut *mut c_void, ptr: *mut c_void, what: &str) -> HipResult<()> {
        if !slot.is_null() && *slot != ptr {
            return Err(hip_bridge::HipError::new(
                0,
                &format!("GDN chunk scan: entry and exit name different {what} planes"),
            ));
        }
        *slot = ptr;
        Ok(())
    }

    /// Lower the typed entry/exit modes to the kernel's mode words and plane pointers.
    #[cfg(feature = "deltanet")]
    fn gdn_scan_state(entry: &GdnScanEntry<'_>, exit: &GdnScanExit<'_>) -> HipResult<GdnScanState> {
        let mut s = GdnScanState {
            sq: std::ptr::null_mut(),
            sc: std::ptr::null_mut(),
            ef: std::ptr::null_mut(),
            h0: std::ptr::null_mut(),
            ht: std::ptr::null_mut(),
            entry_mode: GS_ENTRY_Q8,
            exit_mode: GS_EXIT_NONE,
        };
        let p = |t: &GpuTensor| t.buf.as_ptr();
        match entry {
            GdnScanEntry::Q8 { codes, scales } => {
                s.sq = p(codes);
                s.sc = p(scales);
                s.entry_mode = GS_ENTRY_Q8;
            }
            GdnScanEntry::Q8Ef { codes, scales, ef } => {
                s.sq = p(codes);
                s.sc = p(scales);
                s.ef = p(ef);
                s.entry_mode = GS_ENTRY_Q8EF;
            }
            GdnScanEntry::F32 { state } => {
                s.h0 = p(state);
                s.entry_mode = GS_ENTRY_F32;
            }
        }
        match exit {
            GdnScanExit::Seal { codes, scales, ef }
            | GdnScanExit::Seam {
                codes, scales, ef, ..
            } => {
                Self::gdn_scan_bind(&mut s.sq, p(codes), "code")?;
                Self::gdn_scan_bind(&mut s.sc, p(scales), "scale")?;
                let mut mode = if matches!(exit, GdnScanExit::Seal { .. }) {
                    GS_EXIT_SEAL
                } else {
                    GS_EXIT_SEAM
                };
                if let Some(ef) = ef {
                    Self::gdn_scan_bind(&mut s.ef, p(ef), "EF")?;
                    mode |= GS_EXIT_EF;
                }
                if let GdnScanExit::Seam { next, .. } = exit {
                    s.ht = p(next);
                }
                s.exit_mode = mode;
            }
            GdnScanExit::F32 { state } => {
                s.ht = p(state);
                s.exit_mode = GS_EXIT_F32;
            }
            GdnScanExit::Discard => s.exit_mode = GS_EXIT_NONE,
        }
        Ok(s)
    }

    /// Launch one chunk-scan kernel (`mseg`: the multi-segment bf16 module). The
    /// caller resolved the module and the heads.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_scan_launch(
        &mut self,
        module: &str,
        twin: bool,
        p: &GdnScanPtrs,
        s: &GdnScanState,
        row0: i32,
        t: i32,
        hk: u32,
        hv: u32,
    ) -> HipResult<()> {
        let (qp, kp, vp, ap, gp, bp, op) = (p.q, p.k, p.v, p.a, p.g, p.beta, p.out);
        let (sqp, scp, efp, h0p, htp) = (s.sq, s.sc, s.ef, s.h0, s.ht);
        let (em, xm) = (s.entry_mode, s.exit_mode);
        // The gfx1151 twin runs one BV=64 value half of a head per 256-thread
        // workgroup; every other scan module runs both halves in 512 threads.
        let (grid, block) = if twin {
            ([2, 48, 1], [256, 1, 1])
        } else {
            ([1, hv, 1], [512, 1, 1])
        };
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &sqp as *const _ as *mut c_void,
            &scp as *const _ as *mut c_void,
            &efp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &row0 as *const _ as *mut c_void,
            &t as *const _ as *mut c_void,
        ];
        if !twin {
            params.push(&hk as *const _ as *mut c_void);
            params.push(&hv as *const _ as *mut c_void);
        }
        params.push(&h0p as *const _ as *mut c_void);
        params.push(&htp as *const _ as *mut c_void);
        params.push(&em as *const _ as *mut c_void);
        params.push(&xm as *const _ as *mut c_void);
        self.launch_maybe_blob(module, grid, block, 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            for ptr in [qp, kp, vp, ap, gp, bp, sqp, scp, efp, op] {
                b.push_ptr(ptr);
            }
            b.push_i32(row0);
            b.push_i32(t);
            if !twin {
                b.push_u32(hk);
                b.push_u32(hv);
            }
            b.push_ptr(h0p);
            b.push_ptr(htp);
            b.push_i32(em);
            b.push_i32(xm);
            b
        })
    }

    /// [`Self::gdn_chunk_scan_layer_mseg`] with explicit state entry/exit modes
    /// ([`GdnScanEntry`], [`GdnScanExit`]). The multi-segment kernel quantizes
    /// between its own 512-row segments in registers; `exit` applies to the last
    /// segment (`Seam` is only meaningful when `n_tokens % 512 == 0`).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk_scan_layer_mseg_ex(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        a: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        entry: &GdnScanEntry<'_>,
        exit: &GdnScanExit<'_>,
        out: &GpuTensor,
        n_tokens: usize,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        const MODULE: &str = "gdn_chunk_scan_bf16_mseg";
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        if n_tokens == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "gdn_chunk_scan_layer_mseg: zero rows (use gdn_chunk_scan_segment_ex for a pure state conversion)",
            ));
        }
        self.bind_thread()?;
        self.ensure_kernel(MODULE, kernels::GDN_CHUNK_SCAN_BF16_MSEG_SRC, MODULE)?;
        let state = Self::gdn_scan_state(entry, exit)?;
        // Same frame cadence as one reservation per segment launch.
        for row0 in (0..n_tokens).step_by(512) {
            let _frame = reserve_gdn_requant_frames((n_tokens - row0).min(512) as u32);
        }
        let ptrs = GdnScanPtrs {
            q: q.buf.as_ptr(),
            k: k.buf.as_ptr(),
            v: v.buf.as_ptr(),
            a: a.buf.as_ptr(),
            g: g.buf.as_ptr(),
            beta: beta.buf.as_ptr(),
            out: out.buf.as_ptr(),
        };
        self.gdn_scan_launch(
            MODULE,
            false,
            &ptrs,
            &state,
            0,
            n_tokens as i32,
            n_key_heads as u32,
            n_value_heads as u32,
        )
    }

    /// GDN KKT solve and fused scan for one legacy segment.
    /// All parent arrays remain unsliced; `row0` selects the segment and state
    /// stays the single unsliced persistent owner. `out` is `[T][n_value_heads][128]` in
    /// `out_fmt` elements (4 or 2 bytes). `kkt = false` skips the KKT launch
    /// when [`Self::gdn_chunk_kkt_solve_batched`] already wrote this segment's
    /// A blocks and `a` points at the segment's first row. The state enters as
    /// Q8 + EF and leaves quantized (call end); see
    /// [`Self::gdn_chunk_scan_segment_ex`] for the explicit modes.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk_scan_segment(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        a: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        state_q8: &GpuTensor,
        state_scales: &GpuTensor,
        ef_residual: &GpuTensor,
        out: &GpuTensor,
        out_fmt: GdnScanOut,
        row0: usize,
        n_tokens: usize,
        kkt: bool,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        self.gdn_chunk_scan_segment_ex(
            q,
            k,
            v,
            a,
            g,
            beta,
            &GdnScanEntry::Q8Ef {
                codes: state_q8,
                scales: state_scales,
                ef: ef_residual,
            },
            &GdnScanExit::Seal {
                codes: state_q8,
                scales: state_scales,
                ef: Some(ef_residual),
            },
            out,
            out_fmt,
            row0,
            n_tokens,
            kkt,
            n_key_heads,
            n_value_heads,
        )
    }

    /// [`Self::gdn_chunk_scan_segment`] with explicit state entry/exit modes.
    /// `n_tokens == 0` is a pure state conversion (`kkt` must be false): open
    /// (Q8 -> FP32 `Exit::F32`) or seal (FP32 `Entry::F32` -> Q8 `Exit::Seal`).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk_scan_segment_ex(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        a: &GpuTensor,
        g: &GpuTensor,
        beta: &GpuTensor,
        entry: &GdnScanEntry<'_>,
        exit: &GdnScanExit<'_>,
        out: &GpuTensor,
        out_fmt: GdnScanOut,
        row0: usize,
        n_tokens: usize,
        kkt: bool,
        n_key_heads: usize,
        n_value_heads: usize,
    ) -> HipResult<()> {
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        if kkt && n_tokens == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "gdn_chunk_scan_segment: a KKT solve over zero rows",
            ));
        }
        self.bind_thread()?;
        let kkt_gfx1100 = self.gdn_chunk_kkt_gfx1100();
        if kkt && kkt_gfx1100 {
            Self::gdn_chunk_fixed_heads(n_key_heads, n_value_heads)?;
        }
        if kkt {
            let (kkt_module, kkt_source) = if kkt_gfx1100 {
                (
                    "gdn_chunk_kkt_solve_gfx1100",
                    kernels::GDN_CHUNK_KKT_SOLVE_GFX1100_SRC,
                )
            } else {
                ("gdn_chunk_kkt_solve", kernels::GDN_CHUNK_KKT_SOLVE_SRC)
            };
            self.ensure_kernel(kkt_module, kkt_source, kkt_module)?;
        }
        let (scan_module, scan_source) = self.gdn_chunk_scan_module(out_fmt)?;
        self.ensure_kernel(scan_module, scan_source, scan_module)?;
        let gfx1151_twin = scan_module == "gdn_chunk_scan_gfx1151";
        if gfx1151_twin {
            Self::gdn_chunk_fixed_heads(n_key_heads, n_value_heads)?;
        }
        let state = Self::gdn_scan_state(entry, exit)?;

        let kp = k.buf.as_ptr();
        let gp = g.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let ap = a.buf.as_ptr();
        let r0 = row0 as i32;
        let (hk, hv) = (n_key_heads as u32, n_value_heads as u32);
        if kkt {
            self.gdn_chunk_kkt_segment_launch(kp, gp, bp, ap, r0, n_tokens, hk, hv)?;
        }

        // Preserve the incumbent deterministic frame cadence even though the
        // required EF path does not consume the stochastic seed.
        let _frame = reserve_gdn_requant_frames(n_tokens as u32);
        let ptrs = GdnScanPtrs {
            q: q.buf.as_ptr(),
            k: kp,
            v: v.buf.as_ptr(),
            a: ap,
            g: gp,
            beta: bp,
            out: out.buf.as_ptr(),
        };
        self.gdn_scan_launch(
            scan_module,
            gfx1151_twin,
            &ptrs,
            &state,
            r0,
            n_tokens as i32,
            hk,
            hv,
        )
    }

    // ------------------------------------------------------------------
    // Canonical GDN prefill stream (CHUNK-CANONICAL-DESIGN §3.3). The edge
    // executor runs the head to the next absolute 64-row tile boundary and the
    // incomplete final tile from the saved raw prefix, with the incumbent bulk
    // kernels in between; quantization happens only at absolute 512-row seams
    // and at `gdn_stream_seal`.
    // ------------------------------------------------------------------

    /// Allocate the fixed 64-row edge workspace of the Scan64 stream executor.
    #[cfg(feature = "deltanet")]
    pub fn gdn_stream_workspace_alloc(
        &mut self,
        n_key_heads: usize,
        n_value_heads: usize,
        out_fmt: GdnScanOut,
    ) -> HipResult<GdnStreamWorkspace> {
        Self::gdn_chunk_check_heads(n_key_heads, n_value_heads)?;
        let (hk, hv) = (n_key_heads, n_value_heads);
        let out_elem = match out_fmt {
            GdnScanOut::F32 => 4,
            GdnScanOut::Bf16 => 2,
        };
        let sizes = crate::gdn_stream::stream_workspace_plane_bytes(hk, hv, out_elem);
        let mut made: Vec<GpuTensor> = Vec::with_capacity(sizes.len());
        for bytes in sizes {
            match self.zeros(&[bytes], DType::Raw) {
                Ok(t) => made.push(t),
                Err(e) => {
                    for t in made {
                        let _ = self.free_tensor(t);
                    }
                    return Err(e);
                }
            }
        }
        let mut it = made.into_iter();
        let mut next = || it.next().expect("workspace plane");
        Ok(GdnStreamWorkspace {
            hk,
            hv,
            out_fmt,
            x: next(),
            alpha: next(),
            beta: next(),
            q: next(),
            k: next(),
            v: next(),
            a: next(),
            out: next(),
            conv: next(),
        })
    }

    #[cfg(feature = "deltanet")]
    pub fn gdn_stream_workspace_free(&mut self, ws: GdnStreamWorkspace) -> HipResult<()> {
        let GdnStreamWorkspace {
            x,
            alpha,
            beta,
            q,
            k,
            v,
            a,
            out,
            conv,
            ..
        } = ws;
        for t in [x, alpha, beta, q, k, v, a, out, conv] {
            self.free_tensor(t)?;
        }
        Ok(())
    }

    /// Validate the plan, geometry and every borrowed buffer extent of the Scan64
    /// executor and resolve all device modules, without touching any state.
    #[cfg(feature = "deltanet")]
    fn gdn_stream_context<'a>(
        &mut self,
        plan: &GdnPrefillPlan,
        consts: &GdnStreamConsts<'a>,
        live: &GdnLiveState<'a>,
        carry: &GdnCarryView<'a>,
        ws: &GdnStreamWorkspace,
    ) -> HipResult<GdnStreamCtx<'a>> {
        let fail = |m: String| hip_bridge::HipError::new(0, &format!("gdn_stream: {m}"));
        if plan.algorithm != GdnScanAlgorithm::Scan64 || plan.micro_rows != 64 {
            return Err(fail(format!(
                "the edge executor runs Scan64 (micro_rows 64), plan is {:?}/{}",
                plan.algorithm, plan.micro_rows
            )));
        }
        if plan.commit_rows != 512 {
            return Err(fail(format!("commit_rows {} != 512", plan.commit_rows)));
        }
        let out_fmt = match plan.scan_output_format {
            GdnTensorFormat::F32 => GdnScanOut::F32,
            GdnTensorFormat::Bf16 => GdnScanOut::Bf16,
            GdnTensorFormat::F16 => return Err(fail("the scan has no f16 output plane".into())),
        };
        match (plan.state_quant, live.planes.ef.is_some()) {
            (GdnStateQuant::Q8, false) | (GdnStateQuant::Q8Ef, true) => {}
            (GdnStateQuant::F32, _) => {
                return Err(fail(
                    "Scan64 streams carry a Q8/Q8Ef state (F32 has no seam)".into(),
                ));
            }
            (q, has_ef) => {
                return Err(fail(format!(
                    "plan state {q:?} but EF plane present = {has_ef}"
                )));
            }
        }
        if ws.out_fmt != out_fmt || ws.hk != consts.n_key_heads || ws.hv != consts.n_value_heads {
            return Err(fail(
                "workspace was allocated for another geometry/output format".into(),
            ));
        }
        let (hk, hv) = (consts.n_key_heads, consts.n_value_heads);
        Self::gdn_chunk_check_heads(hk, hv)?;
        let xdim = (2 * hk + hv) * 128;
        let geom = GdnCarryGeometry {
            hk,
            hv,
            head_dim: 128,
            conv_hist_rows: 3,
            micro_rows: 64,
        };
        carry.check(&geom).map_err(fail)?;
        let state_elems = hv * 128 * 128;
        let need = |what: &str, have: usize, want: usize| -> HipResult<()> {
            if have < want {
                Err(fail(format!("{what}: {have} bytes, needs {want}")))
            } else {
                Ok(())
            }
        };
        let p = live.planes;
        need("state codes", p.codes.byte_size(), state_elems)?;
        need("state scales", p.scales.byte_size(), hv * 128 * 4)?;
        if let Some(ef) = p.ef {
            need("state EF", ef.byte_size(), state_elems * 2)?;
        }
        need("live conv", live.conv.byte_size(), geom.conv_bytes())?;
        need("conv weight", consts.conv_weight.byte_size(), xdim * 4 * 4)?;
        need("dt_bias", consts.dt_bias.byte_size(), hv * 4)?;
        need("a_log", consts.a_log.byte_size(), hv * 4)?;

        // Every module the executor can launch, resolved before any mutation.
        self.gdn_chunk_prepare(out_fmt)?;
        let (scan_module, scan_source) = self.gdn_chunk_scan_module(out_fmt)?;
        self.ensure_kernel(scan_module, scan_source, scan_module)?;
        let scan_twin = scan_module == "gdn_chunk_scan_gfx1151";
        if self.gdn_chunk_prep_gfx11() || self.gdn_chunk_kkt_gfx1100() || scan_twin {
            Self::gdn_chunk_fixed_heads(hk, hv)?;
        }
        let kkt_batched = self.gdn_kkt_batched_enabled();
        let mseg = kkt_batched && self.gdn_scan_mseg_enabled(out_fmt, 512);
        let out_elem = match out_fmt {
            GdnScanOut::F32 => 4,
            GdnScanOut::Bf16 => 2,
        };
        Ok(GdnStreamCtx {
            hk,
            hv,
            scan_module,
            scan_twin,
            mseg,
            kkt_batched,
            planes: live.planes,
            carry: *carry,
            consts: *consts,
            xrow: xdim * 4,
            arow: hv * 4,
            qrow: hk * 128 * 2,
            vrow: hv * 128 * 2,
            orow: hv * 128 * out_elem,
            a_row: hv * 64 * 2,
            conv_bytes: geom.conv_bytes(),
        })
    }

    #[cfg(feature = "deltanet")]
    fn gdn_stream_check_meta(plan: &GdnPrefillPlan, meta: &GdnStreamMeta) -> HipResult<()> {
        // A sealed state that no stream has bound yet (`GdnStreamMeta::sealed_at`)
        // has recipe 0; every other state must match the plan exactly.
        let unbound = meta.phase == GdnStreamPhase::Sealed && meta.recipe_id == 0;
        if meta.recipe_id != plan.recipe_id && !unbound {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "gdn_stream: recipe {:#x} != plan recipe {:#x}",
                    meta.recipe_id, plan.recipe_id
                ),
            ));
        }
        Ok(())
    }

    #[cfg(feature = "deltanet")]
    fn gdn_stream_cp(
        &self,
        dst: &GpuTensor,
        dst_off: usize,
        src: &GpuTensor,
        src_off: usize,
        bytes: usize,
    ) -> HipResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.memcpy_dtod_at_ordered_async(&dst.buf, dst_off, &src.buf, src_off, bytes)
    }

    /// Prep the rows at `x` (conv ring `conv`, in/out gates `g`/`b`, planes q/k/v).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_stream_prep(
        &mut self,
        c: &GdnStreamCtx<'_>,
        x: *mut c_void,
        conv: *mut c_void,
        g: *mut c_void,
        b: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        t: usize,
    ) -> HipResult<()> {
        let cs = &c.consts;
        self.gdn_chunk_prep_launch(
            [
                x,
                cs.conv_weight.buf.as_ptr(),
                conv,
                g,
                b,
                cs.dt_bias.buf.as_ptr(),
                cs.a_log.buf.as_ptr(),
                q,
                k,
                v,
            ],
            t,
            cs.q_scale,
            cs.eps,
            c.hk,
            c.hv,
        )
    }

    /// [`Self::gdn_stream_prep`] for rows whose q/k/v the fused QKVZA already
    /// wrote: the completion pass (tile heads, C64 gates, conv ring).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_stream_prep_fixup(
        &mut self,
        c: &GdnStreamCtx<'_>,
        x: *mut c_void,
        conv: *mut c_void,
        g: *mut c_void,
        b: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        t: usize,
    ) -> HipResult<()> {
        let cs = &c.consts;
        self.gdn_chunk_prep_fixup_launch(
            [
                x,
                cs.conv_weight.buf.as_ptr(),
                conv,
                g,
                b,
                cs.dt_bias.buf.as_ptr(),
                cs.a_log.buf.as_ptr(),
                q,
                k,
                v,
            ],
            t,
            cs.q_scale,
            cs.eps,
            c.hk,
            c.hv,
        )
    }

    #[cfg(feature = "deltanet")]
    fn gdn_stream_kkt(&mut self, c: &GdnStreamCtx<'_>, p: &GdnScanPtrs, t: usize) -> HipResult<()> {
        if c.kkt_batched {
            self.gdn_chunk_kkt_batched_launch(p.k, p.g, p.beta, p.a, t, c.hk, c.hv)
        } else {
            self.gdn_chunk_kkt_segment_launch(p.k, p.g, p.beta, p.a, 0, t, c.hk as u32, c.hv as u32)
        }
    }

    /// One scan launch with the stream's entry authority: the first launch of an
    /// Open phase reconstructs the live Q8(+EF) state once; every other launch
    /// continues from the FP32 tile-entry plane.
    #[cfg(feature = "deltanet")]
    fn gdn_stream_scan(
        &mut self,
        c: &GdnStreamCtx<'_>,
        p: &GdnScanPtrs,
        t: usize,
        mseg: bool,
        exit: &GdnScanExit<'_>,
        open: &mut bool,
    ) -> HipResult<()> {
        if *open && matches!(exit, GdnScanExit::Discard) {
            // A transient replay cannot reconstruct as it goes: convert the live
            // state into the carry first.
            self.gdn_stream_convert(
                c,
                &c.q8_entry(),
                &GdnScanExit::F32 {
                    state: c.carry.tile_entry_f32,
                },
            )?;
            *open = false;
        }
        let entry = if *open {
            *open = false;
            c.q8_entry()
        } else {
            GdnScanEntry::F32 {
                state: c.carry.tile_entry_f32,
            }
        };
        let state = Self::gdn_scan_state(&entry, exit)?;
        let (module, twin) = if mseg {
            ("gdn_chunk_scan_bf16_mseg", false)
        } else {
            (c.scan_module, c.scan_twin)
        };
        self.gdn_scan_launch(
            module,
            twin,
            p,
            &state,
            0,
            t as i32,
            c.hk as u32,
            c.hv as u32,
        )
    }

    /// Pure state conversion (`T = 0` scan): open (Q8 -> FP32) or seal (FP32 -> Q8).
    #[cfg(feature = "deltanet")]
    fn gdn_stream_convert(
        &mut self,
        c: &GdnStreamCtx<'_>,
        entry: &GdnScanEntry<'_>,
        exit: &GdnScanExit<'_>,
    ) -> HipResult<()> {
        let state = Self::gdn_scan_state(entry, exit)?;
        let nul = std::ptr::null_mut();
        let p = GdnScanPtrs {
            q: nul,
            k: nul,
            v: nul,
            a: nul,
            g: nul,
            beta: nul,
            out: nul,
        };
        self.gdn_scan_launch(
            c.scan_module,
            c.scan_twin,
            &p,
            &state,
            0,
            0,
            c.hk as u32,
            c.hv as u32,
        )
    }

    /// Append `rows` raw rows of one Scan64 layer at absolute `start_pos`
    /// (CHUNK-CANONICAL-DESIGN §3.3). Preflight first (plan, meta, geometry,
    /// every borrowed extent, every module) with no mutation; then: reconstruct
    /// the live Q8(+EF) state once if the phase is Sealed; replay the head tile
    /// (saved raw prefix + the new rows to the next absolute tile boundary) in the
    /// workspace from `tile_entry_*`; run the whole tiles through the incumbent
    /// bulk kernels (one multi-segment launch per aligned run on gfx1201 bf16);
    /// replay the incomplete final tile as a transient run and save its raw
    /// prefix. Outputs are published for the new rows only, in `out`
    /// (`[rows][n_value_heads][128]` in the plan's scan output format).
    ///
    /// `raw.alpha`/`raw.beta` rows past the head are rewritten in place (gates /
    /// sigmoid), as in the whole-call route. Returns the candidate metadata; the
    /// caller commits it only after every layer succeeded (device state is not
    /// rolled back here: use the owner's transaction ticket).
    ///
    /// `raw.input == FusedPrepped` (gfx1201 A4 fused `qkvzagdn` projection): the
    /// whole-tile run's plain `gdn_chunk_prep` is replaced by
    /// `gdn_chunk_prep_fixup` over the same pointers and row count. Admitted
    /// only when [`GdnAppendSchedule::fused_prep_eligible`] holds (no head
    /// replay, at least one complete tile; fails closed before any mutation
    /// otherwise, never converted to Raw). The fused GEMM stores the raw rows
    /// the fixup reads for the complete prefix plus every raw tail row (the
    /// producer export mask), so the raw tail `[rc, n)` is saved to the carry
    /// pending buffers before any in-place gate rewrite, the fixup runs with
    /// `T = rc` (never `n`), and a non-empty tail is then prepped raw from the
    /// ring saved in `tile_entry_conv` and scanned with a Discard exit.
    /// Byte-exactness: the fused
    /// epilogue and the fixup run the plain prep's per-element expressions
    /// (`gdn_arith::IU4_G12`: one arithmetic with the separate SETs), the C64
    /// gate chunks and 128-row producer tiles start at the call's first row,
    /// which is an absolute tile boundary, and the persistent ring is updated by
    /// the fixup from the last three prefix raw rows exactly as the plain prep does.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_stream_append(
        &mut self,
        plan: &GdnPrefillPlan,
        meta: &GdnStreamMeta,
        start_pos: u64,
        rows: usize,
        consts: &GdnStreamConsts<'_>,
        raw: &GdnStreamRaw<'_>,
        scratch: &GdnStreamScratch<'_>,
        out: &GpuTensor,
        live: &GdnLiveState<'_>,
        carry: &GdnCarryView<'_>,
        ws: &GdnStreamWorkspace,
    ) -> HipResult<GdnStreamMeta> {
        let fail = |m: String| hip_bridge::HipError::new(0, &format!("gdn_stream_append: {m}"));
        self.bind_thread()?;
        let c = self.gdn_stream_context(plan, consts, live, carry, ws)?;
        Self::gdn_stream_check_meta(plan, meta)?;
        let sched = GdnAppendSchedule::new(meta, start_pos, rows, 64, 512).map_err(fail)?;
        let (rc, rt) = (sched.bulk_complete, sched.bulk_tail);
        let r = rc + rt;
        let fused = raw.input == GdnStreamInput::FusedPrepped;
        if fused {
            if !sched.fused_prep_eligible(self.iu4_gdn_tail_export()) {
                return Err(fail(format!(
                    "fused-prepped input needs no head replay, a complete-tile prefix and, \
                     for a tail, a producer bundle with the final-tile raw export \
                     (head {}, complete rows {rc}, tail rows {rt})",
                    sched.head
                )));
            }
            // JIT/load failure must precede every mutation.
            self.gdn_chunk_prep_fixup_prepare()?;
        }
        let need = |what: &str, have: usize, want: usize| -> HipResult<()> {
            if have < want {
                Err(fail(format!("{what}: {have} bytes, needs {want}")))
            } else {
                Ok(())
            }
        };
        need("raw qkv", raw.qkv.byte_size(), rows * c.xrow)?;
        need("raw alpha", raw.alpha.byte_size(), rows * c.arow)?;
        need("raw beta", raw.beta.byte_size(), rows * c.arow)?;
        need("out", out.byte_size(), rows * c.orow)?;
        need("scratch q", scratch.q.byte_size(), r * c.qrow)?;
        need("scratch k", scratch.k.byte_size(), r * c.qrow)?;
        need("scratch v", scratch.v.byte_size(), r * c.vrow)?;
        need(
            "scratch A",
            scratch.a.byte_size(),
            r.div_ceil(64) * 64 * c.a_row,
        )?;

        // ---- mutation ----
        // One frame reservation per appended row, as the whole-call route made
        // per segment (the scan itself consumes no stochastic seed).
        let _frames = reserve_gdn_requant_frames(rows as u32);
        let (xrow, arow, orow) = (c.xrow, c.arow, c.orow);
        let mut open = meta.phase == GdnStreamPhase::Sealed;
        if open {
            // The tile entry of the first (clipped) tile is the live ring.
            self.gdn_stream_cp(carry.tile_entry_conv, 0, live.conv, 0, c.conv_bytes)?;
        }
        let end = start_pos + rows as u64;
        let ptr = |t: &GpuTensor| t.buf.as_ptr();

        if sched.head {
            let (m, kh) = (sched.head_pending, sched.head_new);
            let hr = m + kh;
            self.gdn_stream_cp(&ws.x, 0, carry.pending_qkv, 0, m * xrow)?;
            self.gdn_stream_cp(&ws.x, m * xrow, raw.qkv, 0, kh * xrow)?;
            self.gdn_stream_cp(&ws.alpha, 0, carry.pending_alpha, 0, m * arow)?;
            self.gdn_stream_cp(&ws.alpha, m * arow, raw.alpha, 0, kh * arow)?;
            self.gdn_stream_cp(&ws.beta, 0, carry.pending_beta, 0, m * arow)?;
            self.gdn_stream_cp(&ws.beta, m * arow, raw.beta, 0, kh * arow)?;
            self.gdn_stream_cp(&ws.conv, 0, carry.tile_entry_conv, 0, c.conv_bytes)?;
            let p = GdnScanPtrs {
                q: ptr(&ws.q),
                k: ptr(&ws.k),
                v: ptr(&ws.v),
                a: ptr(&ws.a),
                g: ptr(&ws.alpha),
                beta: ptr(&ws.beta),
                out: ptr(&ws.out),
            };
            self.gdn_stream_prep(
                &c,
                ptr(&ws.x),
                ptr(&ws.conv),
                p.g,
                p.beta,
                p.q,
                p.k,
                p.v,
                hr,
            )?;
            self.gdn_stream_kkt(&c, &p, hr)?;
            let exit = if !sched.head_complete {
                GdnScanExit::Discard
            } else {
                c.exit_at(start_pos + kh as u64)
            };
            self.gdn_stream_scan(&c, &p, hr, false, &exit, &mut open)?;
            // Only the new rows are published; the replayed pending rows were
            // published by earlier appends.
            self.gdn_stream_cp(out, 0, &ws.out, m * orow, kh * orow)?;
            self.gdn_stream_cp(live.conv, 0, &ws.conv, 0, c.conv_bytes)?;
            if !sched.head_complete {
                self.gdn_stream_cp(carry.pending_qkv, m * xrow, raw.qkv, 0, kh * xrow)?;
                self.gdn_stream_cp(carry.pending_alpha, m * arow, raw.alpha, 0, kh * arow)?;
                self.gdn_stream_cp(carry.pending_beta, m * arow, raw.beta, 0, kh * arow)?;
            }
        }

        if r > 0 {
            let kh = sched.head_new;
            let pb = start_pos + kh as u64;
            let xb = padd(ptr(raw.qkv), kh * xrow);
            let alb = padd(ptr(raw.alpha), kh * arow);
            let beb = padd(ptr(raw.beta), kh * arow);
            let ob = padd(ptr(out), kh * orow);
            let (qs, ks, vs, asp) = (
                ptr(scratch.q),
                ptr(scratch.k),
                ptr(scratch.v),
                ptr(scratch.a),
            );
            let live_conv = ptr(live.conv);
            // The incomplete final tile's raw prefix is the next append's replay
            // input: save it before any prep rewrites alpha/beta in place.
            if rt > 0 {
                self.gdn_stream_cp(carry.pending_qkv, 0, raw.qkv, (kh + rc) * xrow, rt * xrow)?;
                self.gdn_stream_cp(
                    carry.pending_alpha,
                    0,
                    raw.alpha,
                    (kh + rc) * arow,
                    rt * arow,
                )?;
                self.gdn_stream_cp(carry.pending_beta, 0, raw.beta, (kh + rc) * arow, rt * arow)?;
            }
            if rc > 0 {
                if fused {
                    // The fused projection already wrote q/k/v for every row but
                    // the 3-row tile heads; the completion pass finishes those,
                    // the C64 gates and the ring over the complete prefix only
                    // (T = rc); a raw tail is prepped below.
                    self.gdn_stream_prep_fixup(&c, xb, live_conv, alb, beb, qs, ks, vs, rc)?;
                } else {
                    self.gdn_stream_prep(&c, xb, live_conv, alb, beb, qs, ks, vs, rc)?;
                }
            }
            if rt > 0 {
                // The ring after the whole tiles is the incomplete tile's entry.
                self.gdn_stream_cp(carry.tile_entry_conv, 0, live.conv, 0, c.conv_bytes)?;
                self.gdn_stream_prep(
                    &c,
                    padd(xb, rc * xrow),
                    live_conv,
                    padd(alb, rc * arow),
                    padd(beb, rc * arow),
                    padd(qs, rc * c.qrow),
                    padd(ks, rc * c.qrow),
                    padd(vs, rc * c.vrow),
                    rt,
                )?;
            }
            let rows_at = |start: usize| GdnScanPtrs {
                q: padd(qs, start * c.qrow),
                k: padd(ks, start * c.qrow),
                v: padd(vs, start * c.vrow),
                a: padd(asp, start * c.a_row),
                g: padd(alb, start * arow),
                beta: padd(beb, start * arow),
                out: padd(ob, start * orow),
            };
            // Whole tiles: a clipped first frame up to the next absolute seam,
            // then seam-aligned frames.
            let mut done = 0usize;
            if rc > 0 && pb % 512 != 0 {
                let len = rc.min((next_boundary(pb, 512) - pb) as usize);
                let p = rows_at(0);
                self.gdn_stream_kkt(&c, &p, len)?;
                self.gdn_stream_scan(&c, &p, len, false, &c.exit_at(pb + len as u64), &mut open)?;
                done = len;
            }
            if rc > done {
                let aligned = rc - done;
                if c.mseg && aligned > 512 {
                    let p = rows_at(done);
                    self.gdn_stream_kkt(&c, &p, aligned)?;
                    let exit = c.exit_at(pb + rc as u64);
                    self.gdn_stream_scan(&c, &p, aligned, true, &exit, &mut open)?;
                } else {
                    let mut off = done;
                    while off < rc {
                        let len = (rc - off).min(512);
                        let p = rows_at(off);
                        self.gdn_stream_kkt(&c, &p, len)?;
                        let exit = c.exit_at(pb + (off + len) as u64);
                        self.gdn_stream_scan(&c, &p, len, false, &exit, &mut open)?;
                        off += len;
                    }
                }
            }
            if rt > 0 {
                let p = rows_at(rc);
                self.gdn_stream_kkt(&c, &p, rt)?;
                self.gdn_stream_scan(&c, &p, rt, false, &GdnScanExit::Discard, &mut open)?;
            }
        }
        if sched.meta.pending_rows == 0 {
            // Pending 0: the tile entry's ring is the live ring.
            self.gdn_stream_cp(carry.tile_entry_conv, 0, live.conv, 0, c.conv_bytes)?;
        }
        debug_assert!(!open && sched.meta.position == end);
        let mut next = sched.meta;
        next.recipe_id = plan.recipe_id;
        Ok(next)
    }

    /// Quantize an Open stream's end state exactly once for decode/verify
    /// (CHUNK-CANONICAL-DESIGN §3.5): at a commit seam (or an opened phase with
    /// no rows) the live Q8 planes already hold it; with whole tiles only the
    /// FP32 tile entry is quantized; with a pending prefix that tile is replayed
    /// from `tile_entry_*` and its end state quantized. The live ring is already
    /// the ring at `position` and is not touched. A Sealed meta is returned as is.
    #[cfg(feature = "deltanet")]
    pub fn gdn_stream_seal(
        &mut self,
        plan: &GdnPrefillPlan,
        meta: &GdnStreamMeta,
        consts: &GdnStreamConsts<'_>,
        live: &GdnLiveState<'_>,
        carry: &GdnCarryView<'_>,
        ws: &GdnStreamWorkspace,
    ) -> HipResult<GdnStreamMeta> {
        let fail = |m: String| hip_bridge::HipError::new(0, &format!("gdn_stream_seal: {m}"));
        self.bind_thread()?;
        let c = self.gdn_stream_context(plan, consts, live, carry, ws)?;
        Self::gdn_stream_check_meta(plan, meta)?;
        let sealed = GdnStreamMeta {
            schema_version: GDN_STREAM_SCHEMA_VERSION,
            recipe_id: plan.recipe_id,
            phase: GdnStreamPhase::Sealed,
            position: meta.position,
            phase_start: meta.phase_start,
            frame_base: meta.position,
            tile_base: meta.position,
            pending_rows: 0,
            owner_generation: meta.owner_generation,
        };
        if meta.phase == GdnStreamPhase::Sealed {
            return Ok(GdnStreamMeta {
                recipe_id: plan.recipe_id,
                ..*meta
            });
        }
        // Validates phase_start / tile_base / pending / frame_base consistency.
        GdnAppendSchedule::new(meta, meta.position, 1, 64, 512).map_err(fail)?;
        let m = meta.pending_rows as usize;
        let ptr = |t: &GpuTensor| t.buf.as_ptr();
        if meta.position == meta.frame_base {
            return Ok(sealed);
        }
        let f32_entry = GdnScanEntry::F32 {
            state: carry.tile_entry_f32,
        };
        let seal_exit = GdnScanExit::Seal {
            codes: live.planes.codes,
            scales: live.planes.scales,
            ef: live.planes.ef,
        };
        if m == 0 {
            self.gdn_stream_convert(&c, &f32_entry, &seal_exit)?;
            return Ok(sealed);
        }
        let (xrow, arow) = (c.xrow, c.arow);
        self.gdn_stream_cp(&ws.x, 0, carry.pending_qkv, 0, m * xrow)?;
        self.gdn_stream_cp(&ws.alpha, 0, carry.pending_alpha, 0, m * arow)?;
        self.gdn_stream_cp(&ws.beta, 0, carry.pending_beta, 0, m * arow)?;
        self.gdn_stream_cp(&ws.conv, 0, carry.tile_entry_conv, 0, c.conv_bytes)?;
        let p = GdnScanPtrs {
            q: ptr(&ws.q),
            k: ptr(&ws.k),
            v: ptr(&ws.v),
            a: ptr(&ws.a),
            g: ptr(&ws.alpha),
            beta: ptr(&ws.beta),
            out: ptr(&ws.out),
        };
        self.gdn_stream_prep(&c, ptr(&ws.x), ptr(&ws.conv), p.g, p.beta, p.q, p.k, p.v, m)?;
        self.gdn_stream_kkt(&c, &p, m)?;
        let mut open = false;
        self.gdn_stream_scan(&c, &p, m, false, &seal_exit, &mut open)?;
        Ok(sealed)
    }

    /// Append rows of the sequential (C = 1) algorithm: the recurrence continues
    /// from the FP32 accumulator `carry_f32` between calls and quantizes only at
    /// absolute 512-row seams (`frame` of the plain-Q8 stochastic rounding is the
    /// absolute seam position). At a frame start the live Q8(+EF) planes are the
    /// authoritative entry; mid-frame the FP32 carry is. Prepared inputs only
    /// ([`GdnSeqInputs`]); the caller's producer owns the convolution.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_stream_append_sequential(
        &mut self,
        plan: &GdnPrefillPlan,
        meta: &GdnStreamMeta,
        start_pos: u64,
        rows: usize,
        inp: &GdnSeqInputs<'_>,
        out: &GpuTensor,
        planes: &GdnQ8Planes<'_>,
        carry_f32: &GpuTensor,
        n_heads: usize,
    ) -> HipResult<GdnStreamMeta> {
        let fail =
            |m: String| hip_bridge::HipError::new(0, &format!("gdn_stream_append_sequential: {m}"));
        self.bind_thread()?;
        self.gdn_seq_check_plan(plan, planes, carry_f32, n_heads)?;
        Self::gdn_stream_check_meta(plan, meta)?;
        let sched = GdnAppendSchedule::new(meta, start_pos, rows, 1, 512).map_err(fail)?;
        let ratio = inp.qk_head_ratio;
        if ratio == 0 || n_heads % ratio != 0 {
            return Err(fail(format!(
                "qk_head_ratio {ratio} does not divide {n_heads} heads"
            )));
        }
        let (qrow, vrow, grow) = ((n_heads / ratio) * 128 * 4, n_heads * 128 * 4, n_heads * 4);
        let need = |what: &str, have: usize, want: usize| -> HipResult<()> {
            if have < want {
                Err(fail(format!("{what}: {have} bytes, needs {want}")))
            } else {
                Ok(())
            }
        };
        need("q", inp.q.byte_size(), rows * qrow)?;
        need("k", inp.k.byte_size(), rows * qrow)?;
        need("v", inp.v.byte_size(), rows * vrow)?;
        need("gate", inp.gate.byte_size(), rows * grow)?;
        need("beta", inp.beta.byte_size(), rows * grow)?;
        need("out", out.byte_size(), rows * vrow)?;

        let phase_start = if meta.phase == GdnStreamPhase::Open {
            meta.phase_start
        } else {
            start_pos
        };
        let end = start_pos + rows as u64;
        let _frames = reserve_gdn_requant_frames(rows as u32);
        let mut s = start_pos;
        while s < end {
            let e = end.min(next_boundary(s, 512));
            let (off, len) = ((s - start_pos) as usize, (e - s) as usize);
            let entry = if s == phase_start || s % 512 == 0 {
                match planes.ef {
                    Some(ef) => GdnScanEntry::Q8Ef {
                        codes: planes.codes,
                        scales: planes.scales,
                        ef,
                    },
                    None => GdnScanEntry::Q8 {
                        codes: planes.codes,
                        scales: planes.scales,
                    },
                }
            } else {
                GdnScanEntry::F32 { state: carry_f32 }
            };
            let exit = if e % 512 == 0 {
                GdnScanExit::Seal {
                    codes: planes.codes,
                    scales: planes.scales,
                    ef: planes.ef,
                }
            } else {
                GdnScanExit::F32 { state: carry_f32 }
            };
            let state = Self::gdn_scan_state(&entry, &exit)?;
            let ptr = |t: &GpuTensor, row: usize, stride: usize| padd(t.buf.as_ptr(), row * stride);
            self.gdn_seq_launch(
                [
                    ptr(inp.q, off, qrow),
                    ptr(inp.k, off, qrow),
                    ptr(inp.v, off, vrow),
                    ptr(inp.gate, off, grow),
                    ptr(inp.beta, off, grow),
                    ptr(out, off, vrow),
                ],
                &state,
                len,
                n_heads,
                ratio,
                e as u32,
            )?;
            s = e;
        }
        let mut next = sched.meta;
        next.recipe_id = plan.recipe_id;
        Ok(next)
    }

    /// Seal the sequential algorithm: a seam (or an opened phase with no rows)
    /// already left the quantized state in the live planes; mid-frame the FP32
    /// carry is quantized once.
    #[cfg(feature = "deltanet")]
    pub fn gdn_stream_seal_sequential(
        &mut self,
        plan: &GdnPrefillPlan,
        meta: &GdnStreamMeta,
        planes: &GdnQ8Planes<'_>,
        carry_f32: &GpuTensor,
        n_heads: usize,
    ) -> HipResult<GdnStreamMeta> {
        self.bind_thread()?;
        self.gdn_seq_check_plan(plan, planes, carry_f32, n_heads)?;
        Self::gdn_stream_check_meta(plan, meta)?;
        let sealed = GdnStreamMeta {
            schema_version: GDN_STREAM_SCHEMA_VERSION,
            recipe_id: plan.recipe_id,
            phase: GdnStreamPhase::Sealed,
            position: meta.position,
            phase_start: meta.phase_start,
            frame_base: meta.position,
            tile_base: meta.position,
            pending_rows: 0,
            owner_generation: meta.owner_generation,
        };
        if meta.phase == GdnStreamPhase::Sealed {
            return Ok(GdnStreamMeta {
                recipe_id: plan.recipe_id,
                ..*meta
            });
        }
        GdnAppendSchedule::new(meta, meta.position, 1, 1, 512).map_err(|m| {
            hip_bridge::HipError::new(0, &format!("gdn_stream_seal_sequential: {m}"))
        })?;
        if meta.position == meta.phase_start || meta.position % 512 == 0 {
            return Ok(sealed);
        }
        let entry = GdnScanEntry::F32 { state: carry_f32 };
        let exit = GdnScanExit::Seal {
            codes: planes.codes,
            scales: planes.scales,
            ef: planes.ef,
        };
        let state = Self::gdn_scan_state(&entry, &exit)?;
        let nul = std::ptr::null_mut();
        self.gdn_seq_launch([nul; 6], &state, 0, n_heads, 1, meta.position as u32)?;
        Ok(sealed)
    }

    #[cfg(feature = "deltanet")]
    fn gdn_seq_check_plan(
        &mut self,
        plan: &GdnPrefillPlan,
        planes: &GdnQ8Planes<'_>,
        carry_f32: &GpuTensor,
        n_heads: usize,
    ) -> HipResult<()> {
        let fail =
            |m: String| hip_bridge::HipError::new(0, &format!("gdn_stream (sequential): {m}"));
        if plan.algorithm != GdnScanAlgorithm::Sequential || plan.micro_rows != 1 {
            return Err(fail(format!(
                "plan is {:?}/{}, not Sequential/1",
                plan.algorithm, plan.micro_rows
            )));
        }
        if plan.commit_rows != 512 {
            return Err(fail(format!("commit_rows {} != 512", plan.commit_rows)));
        }
        match (plan.state_quant, planes.ef.is_some()) {
            (GdnStateQuant::Q8, false) | (GdnStateQuant::Q8Ef, true) => {}
            (q, has_ef) => {
                return Err(fail(format!(
                    "plan state {q:?} with EF plane present = {has_ef}"
                )));
            }
        }
        let elems = n_heads * 128 * 128;
        for (what, have, want) in [
            ("state codes", planes.codes.byte_size(), elems),
            ("state scales", planes.scales.byte_size(), n_heads * 128 * 4),
            ("FP32 carry", carry_f32.byte_size(), elems * 4),
        ] {
            if have < want {
                return Err(fail(format!("{what}: {have} bytes, needs {want}")));
            }
        }
        if let Some(ef) = planes.ef {
            if ef.byte_size() < elems * 2 {
                return Err(fail(format!(
                    "state EF: {} bytes, needs {}",
                    ef.byte_size(),
                    elems * 2
                )));
            }
        }
        self.ensure_kernel(
            "gated_delta_net_q8_fast_stream",
            kernels::GATED_DELTA_NET_Q8_FAST_STREAM_SRC,
            "gated_delta_net_q8_fast_stream",
        )
    }

    /// One `gated_delta_net_q8_fast_stream` launch over `len` rows
    /// (`rows = [q, k, v, gate, beta, out]` already offset to the first row).
    /// `len == 0` is a pure state conversion.
    #[cfg(feature = "deltanet")]
    fn gdn_seq_launch(
        &mut self,
        rows: [*mut c_void; 6],
        s: &GdnScanState,
        len: usize,
        n_heads: usize,
        qk_ratio: usize,
        frame: u32,
    ) -> HipResult<()> {
        const SYMBOL: &str = "gated_delta_net_q8_fast_stream";
        let [qp, kp, vp, gp, bp, op] = rows;
        let (sqp, scp, efp, h0p, htp) = (s.sq, s.sc, s.ef, s.h0, s.ht);
        let (nt, nh, hd, fr, qr) = (len as i32, n_heads as i32, 128i32, frame, qk_ratio as i32);
        let (em, xm) = (s.entry_mode, s.exit_mode);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &sqp as *const _ as *mut c_void,
            &scp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &fr as *const _ as *mut c_void,
            &efp as *const _ as *mut c_void,
            &qr as *const _ as *mut c_void,
            &h0p as *const _ as *mut c_void,
            &htp as *const _ as *mut c_void,
            &em as *const _ as *mut c_void,
            &xm as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            SYMBOL,
            [n_heads as u32, 32, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                for ptr in [qp, kp, vp, gp, bp, sqp, scp, op] {
                    b.push_ptr(ptr);
                }
                b.push_i32(nt);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_u32(fr);
                b.push_ptr(efp);
                b.push_i32(qr);
                b.push_ptr(h0p);
                b.push_ptr(htp);
                b.push_i32(em);
                b.push_i32(xm);
                b
            },
        )
    }

    /// Independent-sequence decode variant of [`Self::conv1d_silu_split_f32_n`].
    /// Each row owns a distinct convolution ring; no token in one lane can
    /// advance another lane's state.
    #[cfg(feature = "deltanet")]
    pub fn conv1d_silu_split_f32_independent(
        &mut self,
        q_out: &GpuTensor,
        k_out: &GpuTensor,
        v_out: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        k_dim: usize,
        v_dim: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        check_independent_lanes("conv1d_silu_split_f32_independent", batch_size)?;
        self.ensure_kernel(
            "conv1d_silu_split",
            kernels::CONV1D_SILU_SPLIT_SRC,
            "conv1d_silu_split_f32",
        )?;
        let qp = q_out.buf.as_ptr();
        let kp = k_out.buf.as_ptr();
        let vp = v_out.buf.as_ptr();
        let ip = input.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let mut nt = 1i32;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
        ];
        let n_channels = 2 * k_dim + v_dim;
        let block = 256u32;
        let grid = ((n_channels as u32) + block - 1) / block;
        let bytes = crate::profile::conv1d_silu_bytes(n_channels) * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "deltanet", "conv1d_silu_split_f32_n", bytes);
        let result = self.launch_maybe_blob(
            "conv1d_silu_split_f32",
            [grid, batch_size as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(nt);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Masked independent-sequence variant of `conv1d_silu_split_f32_independent`.
    /// Derives physical lane from grid y (blockIdx.y, same as the unmasked
    /// independent kernel) and returns before any inactive-lane read/write.
    /// Full-mask callers are routed through the existing unmasked API for
    /// exact parity. Supports up to 64 lanes without unsafe shift.
    #[cfg(feature = "deltanet")]
    pub fn conv1d_silu_split_f32_independent_masked(
        &mut self,
        q_out: &GpuTensor,
        k_out: &GpuTensor,
        v_out: &GpuTensor,
        input: &GpuTensor,
        weight: &GpuTensor,
        state: &GpuTensor,
        k_dim: usize,
        v_dim: usize,
        batch_size: usize,
        active_mask: u64,
    ) -> HipResult<()> {
        check_independent_lanes("conv1d_silu_split_f32_independent_masked", batch_size)?;
        let full_mask = if batch_size >= 64 {
            u64::MAX
        } else if batch_size == 0 {
            0u64
        } else {
            (1u64 << batch_size) - 1
        };
        if active_mask == full_mask {
            return self.conv1d_silu_split_f32_independent(
                q_out, k_out, v_out, input, weight, state, k_dim, v_dim, batch_size,
            );
        }
        if active_mask == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "conv1d_silu_split_f32_masked",
            kernels::CONV1D_SILU_SPLIT_SRC,
            "conv1d_silu_split_f32_masked",
        )?;
        let qp = q_out.buf.as_ptr();
        let kp = k_out.buf.as_ptr();
        let vp = v_out.buf.as_ptr();
        let ip = input.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let mut nt = 1i32;
        let mask = active_mask;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mask as *const _ as *mut c_void,
        ];
        let n_channels = 2 * k_dim + v_dim;
        let block = 256u32;
        let grid = ((n_channels as u32) + block - 1) / block;
        let bytes = crate::profile::conv1d_silu_bytes(n_channels) * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "deltanet", "conv1d_silu_split_f32_n", bytes);
        let result = self.launch_maybe_blob(
            "conv1d_silu_split_f32_masked",
            [grid, batch_size as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(vp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(nt);
                b.push_u64(mask);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    // ═══ Vision encoder dispatch (GEMM, LayerNorm, GELU, bias-add) ═══

    /// LayerNorm with bias (batched): out = gamma * (x - mean) / sqrt(var + eps) + beta
    pub fn layernorm_batched(
        &mut self,
        x: &GpuTensor,
        gamma: &GpuTensor,
        beta: &GpuTensor,
        out: &GpuTensor,
        batch: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("layernorm_f32", kernels::LAYERNORM_SRC, "layernorm_f32")?;
        let func = &self.functions["layernorm_f32"];
        let mut xp = x.buf.as_ptr();
        let mut gp = gamma.buf.as_ptr();
        let mut bp = beta.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut ni = n as i32;
        let mut ep = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        let block_size = std::cmp::min(256, n) as u32;
        // Round up to power of 2 for reduction
        let block_size = block_size.next_power_of_two();
        let shared_mem = block_size * 4;
        unsafe {
            self.hip.launch_kernel(
                func,
                [batch as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// GELU tanh approximation (in-place capable if x == out)
    pub fn gelu_tanh_f32(&mut self, x: &GpuTensor, out: &GpuTensor, n: usize) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gelu_tanh_f32", kernels::GELU_TANH_SRC, "gelu_tanh_f32")?;
        let xp = x.buf.as_ptr();
        let op = out.buf.as_ptr();
        let ni = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        self.launch_maybe_blob(
            "gelu_tanh_f32",
            [blocks, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(op);
                b.push_i32(ni);
                b
            },
        )
    }

    /// Exact (erf) GELU: 0.5 * x * (1 + erf(x/sqrt(2))). In-place capable.
    /// Used by the LFM3-VL multi-modal projector (nn.GELU, approximate="none").
    /// GRAPH-1: launches via `launch_maybe_blob` — the raw `launch_kernel`
    /// path dangles its stack kernargs under hipGraph capture.
    pub fn gelu_erf_f32(&mut self, x: &GpuTensor, out: &GpuTensor, n: usize) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gelu_erf_f32", kernels::GELU_ERF_SRC, "gelu_erf_f32")?;
        let xp = x.buf.as_ptr();
        let op = out.buf.as_ptr();
        let ni = n as i32;
        let blocks = ((n + 255) / 256) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "gelu_erf_f32",
            [blocks, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(op);
                b.push_i32(ni);
                b
            },
        )
    }

    /// LFM3-VL vision conv layer: double-gated depthwise 2D convolution.
    /// `bcx` is `[N, 3*hidden]` (B|C|x), `weight` is `[hidden, 3, 3]` flattened
    /// (`[hidden*9]`), `out` is `[N, hidden]` = C * depthwise_conv(B*x). Patches
    /// are in `(gy,gx,sy,sx)` merge-grouped order; the conv runs over the full
    /// `(grid_h, grid_w)` raster grid with zero padding.
    pub fn conv2d_gated_f32(
        &mut self,
        bcx: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        n: usize,
        hidden: usize,
        grid_h: usize,
        grid_w: usize,
        sms: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "conv2d_gated_f32",
            kernels::CONV2D_GATED_SRC,
            "conv2d_gated_f32",
        )?;
        // GRAPH-1: launches via `launch_maybe_blob` — the raw `launch_kernel`
        // path dangles its stack kernargs under hipGraph capture.
        let bp = bcx.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let op = out.buf.as_ptr();
        let ni = n as i32;
        let hi = hidden as i32;
        let gh = grid_h as i32;
        let gw = grid_w as i32;
        let sm = sms as i32;
        let mut params: Vec<*mut c_void> = vec![
            &bp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
            &hi as *const _ as *mut c_void,
            &gh as *const _ as *mut c_void,
            &gw as *const _ as *mut c_void,
            &sm as *const _ as *mut c_void,
        ];
        // 16x16 thread block → grid [ceil(N/16), ceil(hidden/16)].
        let bx = 16u32;
        let by = 16u32;
        let gx = ((n as u32) + bx - 1) / bx;
        let gy = ((hidden as u32) + by - 1) / by;
        self.launch_maybe_blob(
            "conv2d_gated_f32",
            [gx, gy, 1],
            [bx, by, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(bp);
                b.push_ptr(wp);
                b.push_ptr(op);
                b.push_i32(ni);
                b.push_i32(hi);
                b.push_i32(gh);
                b.push_i32(gw);
                b.push_i32(sm);
                b
            },
        )
    }

    /// Bias-add: x[batch, n] += bias[n] (in-place, broadcast over batch dim)
    pub fn bias_add_f32(
        &mut self,
        x: &GpuTensor,
        bias: &GpuTensor,
        batch: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("bias_add_f32", kernels::BIAS_ADD_SRC, "bias_add_f32")?;
        let func = &self.functions["bias_add_f32"];
        let xp = x.buf.as_ptr();
        let bp = bias.buf.as_ptr();
        let ni = n as i32;
        let total = (batch * n) as i32;
        let ti = total;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
            &ti as *const _ as *mut c_void,
        ];
        let blocks = ((total as usize + 255) / 256) as u32;
        self.launch_maybe_blob(
            "bias_add_f32",
            [blocks, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(bp);
                b.push_i32(ni);
                b.push_i32(ti);
                b
            },
        )
    }

    /// Transpose [rows, cols] → [cols, rows]
    pub fn transpose_f32(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        rows: usize,
        cols: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("transpose_f32", kernels::TRANSPOSE_SRC, "transpose_f32")?;
        let func = &self.functions["transpose_f32"];
        let mut sp = src.buf.as_ptr();
        let mut dp = dst.buf.as_ptr();
        let mut ri = rows as i32;
        let mut ci = cols as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
        ];
        let total = rows * cols;
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [blocks, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// f32 → f16 elementwise cast. `src` must be `DType::F32`, `dst`
    /// must be `DType::F16`, both with the same logical length. Single
    /// pass over the buffer; block [256], grid `ceil(n / 256)`.
    pub fn cast_f32_to_f16(&mut self, src: &GpuTensor, dst: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(src.dtype, DType::F32, "cast_f32_to_f16: src must be F32");
        assert_eq!(dst.dtype, DType::F16, "cast_f32_to_f16: dst must be F16");
        let n_src: usize = src.shape.iter().product();
        let n_dst: usize = dst.shape.iter().product();
        assert_eq!(
            n_src, n_dst,
            "cast_f32_to_f16: src and dst element counts must match (src={n_src}, dst={n_dst})",
        );
        self.ensure_kernel(
            "cast_f32_to_f16",
            kernels::CAST_F32_TO_F16_SRC,
            "cast_f32_to_f16",
        )?;
        let func = &self.functions["cast_f32_to_f16"];
        let mut in_ptr = src.buf.as_ptr();
        let mut out_ptr = dst.buf.as_ptr();
        let mut n_val = n_src as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut in_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];
        let grid = ((n_src + 255) / 256) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// Row-pitched f32 → f16 cast: packed `src` `[rows, cols]` F32 into `dst`
    /// `[rows, pitch]` F16 (`pitch >= cols`). The `pitch - cols` pad columns
    /// of every row are written as zeros on every launch, so `dst` need not
    /// be pre-zeroed. Block [256], grid `ceil(rows * pitch / 256)`.
    pub fn cast_f32_to_f16_pitched(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        rows: usize,
        cols: usize,
        pitch: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            src.dtype,
            DType::F32,
            "cast_f32_to_f16_pitched: src must be F32"
        );
        assert_eq!(
            dst.dtype,
            DType::F16,
            "cast_f32_to_f16_pitched: dst must be F16"
        );
        assert!(
            pitch >= cols,
            "cast_f32_to_f16_pitched: pitch {pitch} < cols {cols}"
        );
        assert!(
            src.numel() >= rows * cols && dst.numel() >= rows * pitch,
            "cast_f32_to_f16_pitched: operands too small for [{rows}, {cols}] -> pitch {pitch}"
        );
        assert!(
            rows * pitch <= i32::MAX as usize,
            "cast_f32_to_f16_pitched: {rows} x {pitch} overflows i32"
        );
        if rows == 0 || pitch == 0 {
            return Ok(());
        }
        self.ensure_kernel(
            "cast_f32_to_f16",
            kernels::CAST_F32_TO_F16_SRC,
            "cast_f32_to_f16_pitched",
        )?;
        let func = &self.functions["cast_f32_to_f16_pitched"];
        let mut in_ptr = src.buf.as_ptr();
        let mut out_ptr = dst.buf.as_ptr();
        let mut rows_val = rows as i32;
        let mut cols_val = cols as i32;
        let mut pitch_val = pitch as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut in_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut rows_val as *mut _ as *mut c_void,
            &mut cols_val as *mut _ as *mut c_void,
            &mut pitch_val as *mut _ as *mut c_void,
        ];
        let grid = (rows * pitch).div_ceil(256) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [grid, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    pub fn deepseek4_convert_f32_to_f16(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        n: i64,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_convert_f32_to_f16",
            kernels::V4F_CONVERT_F32_TO_F16_SRC,
            "deepseek4_convert_f32_to_f16",
        )?;
        let sp = src.buf.as_ptr();
        let dp = dst.buf.as_ptr();
        let mut nn = n;
        let mut params: Vec<*mut c_void> = vec![
            &sp as *const _ as *mut c_void,
            &dp as *const _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        let n_wgs = ((n + 127) / 128) as u32;
        self.launch_maybe_blob(
            "deepseek4_convert_f32_to_f16",
            [n_wgs, 1, 1],
            [128, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(sp);
                b.push_ptr(dp);
                b.push_u64(nn as u64);
                b
            },
        )
    }
    pub fn fused_rmsnorm_rotate_mq_plain(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        x_rot: &GpuTensor,
        x_plain: &GpuTensor,
        k: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.fused_rmsnorm_rotate_mq_plain_with_policy(x, weight, x_rot, x_plain, k, eps, false)
    }

    /// DeepSeek4-only sibling whose admitted wave32 routes pin the no-XOR
    /// reduction. Keeping the policy argument off the generic method prevents
    /// Qwen/MiniMax from inheriting a loaded DS4 model's route.
    pub fn deepseek4_fused_rmsnorm_rotate_mq_plain(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        x_rot: &GpuTensor,
        x_plain: &GpuTensor,
        k: usize,
        eps: f32,
        deepseek4_wave32_route: bool,
    ) -> HipResult<()> {
        self.fused_rmsnorm_rotate_mq_plain_with_policy(
            x,
            weight,
            x_rot,
            x_plain,
            k,
            eps,
            deepseek4_wave32_route,
        )
    }

    fn fused_rmsnorm_rotate_mq_plain_with_policy(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        x_rot: &GpuTensor,
        x_plain: &GpuTensor,
        k: usize,
        eps: f32,
        deepseek4_wave32_route: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_mq_signs()?;
        let nox = matches!(self.arch.as_str(), "gfx1151" | "gfx1201") && deepseek4_wave32_route;
        let symbol = if nox {
            "fused_rmsnorm_mq_rotate_plain_nox"
        } else {
            "fused_rmsnorm_mq_rotate_plain"
        };
        self.ensure_kernel(symbol, kernels::FUSED_RMSNORM_MQ_ROTATE_PLAIN_SRC, symbol)?;
        let s1_ptr = self.scratch.mq_signs1.as_ref().unwrap().buf.as_ptr();
        let s2_ptr = self.scratch.mq_signs2.as_ref().unwrap().buf.as_ptr();

        let xp = x.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let xrp = x_rot.buf.as_ptr();
        let xpp = x_plain.buf.as_ptr();
        let s1 = s1_ptr;
        let s2 = s2_ptr;
        let kv = k as i32;
        let eps_v = eps;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &s1 as *const _ as *mut c_void,
            &s2 as *const _ as *mut c_void,
            &xrp as *const _ as *mut c_void,
            &xpp as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &eps_v as *const _ as *mut c_void,
        ];

        let block_size = 256u32;
        let shared_mem = if nox { 8 * 4 } else { ((k + 256) * 4) as u32 };
        let bytes = k * 4 * 4 + 2 * 256 * 4; // +1 K*4 for x_plain write
        let timer =
            crate::profile::begin_timer(&self.hip, "fused", "fused_rmsnorm_mq_rotate_plain", bytes);
        let result = self.launch_maybe_blob(
            symbol,
            [1, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(wp);
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_ptr(xrp);
                b.push_ptr(xpp);
                b.push_i32(kv);
                b.push_f32(eps_v);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        self.scratch.invalidate_x_caches_for(xrp);
        self.scratch.invalidate_x_caches_for(xpp);
        result
    }
    pub fn fused_rmsnorm_rotate_mq_plain_batched(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        x_rot: &GpuTensor,
        x_plain: &GpuTensor,
        k: usize,
        eps: f32,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_mq_signs()?;
        self.ensure_kernel(
            "fused_rmsnorm_mq_rotate_plain",
            kernels::FUSED_RMSNORM_MQ_ROTATE_PLAIN_SRC,
            "fused_rmsnorm_mq_rotate_plain",
        )?;
        let s1_ptr = self.scratch.mq_signs1.as_ref().unwrap().buf.as_ptr();
        let s2_ptr = self.scratch.mq_signs2.as_ref().unwrap().buf.as_ptr();

        let mut xp = x.buf.as_ptr();
        let mut wp = weight.buf.as_ptr();
        let mut xrp = x_rot.buf.as_ptr();
        let mut xpp = x_plain.buf.as_ptr();
        let mut s1 = s1_ptr;
        let mut s2 = s2_ptr;
        let mut kv = k as i32;
        let mut eps_v = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut xrp as *mut _ as *mut c_void,
            &mut xpp as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
            &mut eps_v as *mut _ as *mut c_void,
        ];
        let block_size = 256u32;
        let shared_mem = ((k + 256) * 4) as u32;
        let bytes = (k * 4 * 4 + 2 * 256 * 4) * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "fused",
            "fused_rmsnorm_mq_rotate_plain_batched",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "fused_rmsnorm_mq_rotate_plain",
            [batch_size as u32, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_ptr(wp);
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_ptr(xrp);
                b.push_ptr(xpp);
                b.push_i32(kv);
                b.push_f32(eps_v);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        self.scratch.invalidate_x_caches_for(xrp);
        self.scratch.invalidate_x_caches_for(xpp);
        result
    }
    pub fn rmsnorm_f32_at_slot_buf(
        &mut self,
        base: &GpuTensor,
        weight: &GpuTensor,
        slot_buf: &GpuTensor,
        n: i32,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "rmsnorm_f32_at_slot_buf",
            kernels::RMSNORM_AT_SLOT_BUF_SRC,
            "rmsnorm_f32_at_slot_buf",
        )?;
        let bp = base.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let sb = slot_buf.buf.as_ptr();
        let mut nv = n;
        let mut ev = eps;
        let mut params: Vec<*mut c_void> = vec![
            &bp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sb as *const _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
            &mut ev as *mut _ as *mut c_void,
        ];
        let block = 256u32.min(n as u32).next_power_of_two().max(32);
        let shared = block * 4;
        let blob_builder = || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(bp);
            b.push_ptr(wp);
            b.push_ptr(sb);
            b.push_i32(nv);
            b.push_f32(ev);
            b
        };
        self.launch_maybe_blob(
            "rmsnorm_f32_at_slot_buf",
            [1, 1, 1],
            [block, 1, 1],
            shared,
            &mut params,
            blob_builder,
        )
    }
    pub fn sqrt_softplus_f32(&mut self, x: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "sqrt_softplus_f32",
            kernels::SQRT_SOFTPLUS_F32_SRC,
            "sqrt_softplus_f32",
        )?;
        let n = x.numel() as i32;
        let xp = x.buf.as_ptr();
        let mut nv = n;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
        ];
        let grid_x = ((n + 255) / 256) as u32;
        self.launch_maybe_blob(
            "sqrt_softplus_f32",
            [grid_x, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(nv);
                b
            },
        )
    }
    pub fn deepseek4_fused_silu_mul_clamp_mq_rotate(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        x_rot: &GpuTensor,
        k: usize,
        swiglu_limit: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_mq_signs()?;
        self.ensure_kernel(
            "deepseek4_fused_silu_mul_clamp_mq_rotate",
            kernels::V4F_FUSED_SILU_MUL_CLAMP_MQ_ROTATE_SRC,
            "deepseek4_fused_silu_mul_clamp_mq_rotate",
        )?;
        let s1_ptr = self.scratch.mq_signs1.as_ref().unwrap().buf.as_ptr();
        let s2_ptr = self.scratch.mq_signs2.as_ref().unwrap().buf.as_ptr();
        let n_groups = (k / 256) as u32;
        let gp = gate.buf.as_ptr();
        let up_p = up.buf.as_ptr();
        let xrp = x_rot.buf.as_ptr();
        let kv = k as i32;
        let lim = swiglu_limit;
        let mut params: Vec<*mut c_void> = vec![
            &gp as *const _ as *mut c_void,
            &up_p as *const _ as *mut c_void,
            &s1_ptr as *const _ as *mut c_void,
            &s2_ptr as *const _ as *mut c_void,
            &xrp as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &lim as *const _ as *mut c_void,
        ];
        let bytes = k * 4 * 3 + 2 * 256 * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "fused",
            "deepseek4_fused_silu_mul_clamp_mq_rotate",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "deepseek4_fused_silu_mul_clamp_mq_rotate",
            [n_groups, 1, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(up_p);
                b.push_ptr(s1_ptr);
                b.push_ptr(s2_ptr);
                b.push_ptr(xrp);
                b.push_i32(kv);
                b.push_f32(lim);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        self.scratch.invalidate_x_caches_for(xrp);
        result
    }
    pub fn deepseek4_silu_mul_clamp_f32(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        out: &GpuTensor,
        swiglu_limit: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_silu_mul_clamp",
            kernels::V4F_SILU_MUL_CLAMP_SRC,
            "deepseek4_silu_mul_clamp_f32",
        )?;

        let n = gate.numel() as i32;
        let mut gate_ptr = gate.buf.as_ptr();
        let mut up_ptr = up.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_val = n;
        let mut limit_val = swiglu_limit;

        let mut params: Vec<*mut c_void> = vec![
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut up_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut limit_val as *mut _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = ((n as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise_bytes(n as usize);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "deepseek4_silu_mul_clamp_f32",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "deepseek4_silu_mul_clamp_f32",
            [grid, 1, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gate_ptr);
                b.push_ptr(up_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b.push_f32(limit_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    pub fn deepseek4_silu_mul_clamp_f32_batched(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        out: &GpuTensor,
        n: usize,
        batch: usize,
        swiglu_limit: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if batch > GRID_Y_ROW_CHUNK {
            for (r0, rows) in grid_y_row_chunks(batch) {
                self.deepseek4_silu_mul_clamp_f32_batched(
                    &rows_tensor(gate, r0, rows, n * 4),
                    &rows_tensor(up, r0, rows, n * 4),
                    &rows_tensor(out, r0, rows, n * 4),
                    n,
                    rows,
                    swiglu_limit,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "deepseek4_silu_mul_clamp",
            kernels::V4F_SILU_MUL_CLAMP_SRC,
            "deepseek4_silu_mul_clamp_f32",
        )?;

        let n_i32 = n as i32;
        let mut gate_ptr = gate.buf.as_ptr();
        let mut up_ptr = up.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_val = n_i32;
        let mut limit_val = swiglu_limit;

        let mut params: Vec<*mut c_void> = vec![
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut up_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut limit_val as *mut _ as *mut c_void,
        ];

        let block = 256u32;
        let grid = ((n_i32 as u32) + block - 1) / block;
        let bytes = crate::profile::elementwise_bytes(n) * batch;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "deepseek4_silu_mul_clamp_f32_batched",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "deepseek4_silu_mul_clamp_f32",
            [grid, batch as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gate_ptr);
                b.push_ptr(up_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(n_val);
                b.push_f32(limit_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    // ── Gemma 4 ops (final-logit softcap + full-attention partial RoPE) ──

    /// Final-logit soft-capping in-place (Gemma 4): x = tanh(x/cap)*cap.
    /// Applied to the LM-head output vector (e.g. 262144 floats) before sampling.
    /// 1D grid over n, block 256.
    pub fn logit_softcap_f32(&mut self, x: &GpuTensor, n: usize, cap: f32) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "logit_softcap_f32",
            kernels::LOGIT_SOFTCAP_SRC,
            "logit_softcap_f32",
        )?;
        let xp = x.buf.as_ptr();
        let ni = n as i32;
        let cp = cap;
        let mut params: Vec<*mut c_void> = vec![
            &xp as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
        ];
        let blocks = ((n + 255) / 256) as u32;
        let bytes = crate::profile::elementwise1_bytes(n);
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "logit_softcap_f32", bytes);
        let result = self.launch_maybe_blob(
            "logit_softcap_f32",
            [blocks, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(xp);
                b.push_i32(ni);
                b.push_f32(cp);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Gemma 4 full-attention partial RoPE (head_dim=512, n_rot_pairs=64).
    /// HF `rotate_half` pairing — pair i = (dim i, dim i+head_dim/2); the first
    /// `n_rot_pairs` pairs rotate, the rest are NoPE pass-through. `pos_buf` is a
    /// device buffer holding one i32 position (graph-capture-safe). Grid over
    /// n_rot_pairs, block 256.
    pub fn rope_partial_halved_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        pos_buf: &DeviceBuffer,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot_pairs: usize,
        freq_base: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "rope_partial_halved",
            kernels::ROPE_PARTIAL_HALVED_SRC,
            "rope_partial_halved_f32",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;
        let nrp = n_rot_pairs as i32;
        let fb = freq_base;
        let block = 256u32;
        let grid = [((n_rot_pairs as u32) + block - 1) / block, 1, 1];
        let bytes = crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim);
        let timer =
            crate::profile::begin_timer(&self.hip, "rope", "rope_partial_halved_f32", bytes);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nrp as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
        ];
        let result = self.launch_maybe_blob(
            "rope_partial_halved_f32",
            grid,
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(pp);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_i32(nrp);
                b.push_f32(fb);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// gemma4 L3: fused per-head weighted q/k RMSNorm + q prescale + dual RoPE
    /// in ONE launch. Replaces:
    ///   rmsnorm_batched(q, q_norm_w, n_heads, head_dim)
    ///   rmsnorm_batched(k, k_norm_w, n_kv,    head_dim)
    ///   scale_f32(q, q_scale)
    ///   rope_partial_halved_f32(q, k, .., n_rot_pairs, freq_base)
    /// V is untouched (caller keeps v_norm + k_eq_v k->v capture outside).
    /// Decode-only (single position). Grid [n_heads], block 32 (wave32);
    /// requires n_kv <= n_heads. hipGraph-safe via launch_maybe_blob. Not
    /// byte-identical to the unfused chain -- coherence-validated.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_gemma4_qk_norm_rope_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        q_norm_w: &GpuTensor,
        k_norm_w: &GpuTensor,
        pos_buf: &DeviceBuffer,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        n_rot_pairs: usize,
        q_scale: f32,
        freq_base: f32,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "fused_gemma4_qk_norm_rope",
            kernels::FUSED_GEMMA4_QK_NORM_ROPE_SRC,
            "fused_gemma4_qk_norm_rope_f32",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let qnw = q_norm_w.buf.as_ptr();
        let knw = k_norm_w.buf.as_ptr();
        let pp = pos_buf.as_ptr();
        let nh = n_heads as i32;
        let nkv = n_kv as i32;
        let hd = head_dim as i32;
        let nrp = n_rot_pairs as i32;
        let qs = q_scale;
        let fb = freq_base;
        let ep = eps;
        let block = 32u32;
        let grid = [n_heads as u32, 1, 1];
        let bytes = crate::profile::rope_bytes(n_heads, n_kv, head_dim);
        let timer =
            crate::profile::begin_timer(&self.hip, "rope", "fused_gemma4_qk_norm_rope_f32", bytes);
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &qnw as *const _ as *mut c_void,
            &knw as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nkv as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nrp as *const _ as *mut c_void,
            &qs as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
        ];
        let result = self.launch_maybe_blob(
            "fused_gemma4_qk_norm_rope_f32",
            grid,
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(qnw);
                b.push_ptr(knw);
                b.push_ptr(pp);
                b.push_i32(nh);
                b.push_i32(nkv);
                b.push_i32(hd);
                b.push_i32(nrp);
                b.push_f32(qs);
                b.push_f32(fb);
                b.push_f32(ep);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Batched (N-token) Gemma 4 full-attention partial RoPE — twin of
    /// `rope_partial_halved_f32`. Reads one i32 position per token from a device
    /// array. Q/K are [batch × n_heads × head_dim] row-major. Grid over
    /// n_rot_pairs × batch, block 256.
    pub fn rope_partial_halved_f32_batched(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        positions: &GpuTensor,
        n_heads_q: usize,
        n_heads_k: usize,
        head_dim: usize,
        n_rot_pairs: usize,
        freq_base: f32,
        batch: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if batch > GRID_Y_ROW_CHUNK {
            let (q_row, k_row) = (n_heads_q * head_dim * 4, n_heads_k * head_dim * 4);
            for (r0, rows) in grid_y_row_chunks(batch) {
                self.rope_partial_halved_f32_batched(
                    &rows_tensor(q, r0, rows, q_row),
                    &rows_tensor(k, r0, rows, k_row),
                    &rows_tensor(positions, r0, rows, 4),
                    n_heads_q,
                    n_heads_k,
                    head_dim,
                    n_rot_pairs,
                    freq_base,
                    rows,
                )?;
            }
            return Ok(());
        }
        self.ensure_kernel(
            "rope_partial_halved_batched",
            kernels::ROPE_PARTIAL_HALVED_BATCHED_SRC,
            "rope_partial_halved_f32_batched",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let pp = positions.buf.as_ptr();
        let nhq = n_heads_q as i32;
        let nhk = n_heads_k as i32;
        let hd = head_dim as i32;
        let nrp = n_rot_pairs as i32;
        let fb = freq_base;
        let bz = batch as i32;
        let block = 256u32;
        let grid = [((n_rot_pairs as u32) + block - 1) / block, batch as u32, 1];
        let bytes = batch * crate::profile::rope_bytes(n_heads_q, n_heads_k, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "rope",
            "rope_partial_halved_f32_batched",
            bytes,
        );
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &pp as *const _ as *mut c_void,
            &nhq as *const _ as *mut c_void,
            &nhk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nrp as *const _ as *mut c_void,
            &fb as *const _ as *mut c_void,
            &bz as *const _ as *mut c_void,
        ];
        let result = self.launch_maybe_blob(
            "rope_partial_halved_f32_batched",
            grid,
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qp);
                b.push_ptr(kp);
                b.push_ptr(pp);
                b.push_i32(nhq);
                b.push_i32(nhk);
                b.push_i32(hd);
                b.push_i32(nrp);
                b.push_f32(fb);
                b.push_i32(bz);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Dynamic causal convolution (DFlash2): left-zero-padded, grouped per-position kernel.
    ///
    /// `output[row,c] = sum_{off=0..kernel_size-1, row>=off} (base[off,c] + dynamic[row,off,c/group_size]) * input[row-off,c]`
    ///
    /// Layouts are row-major F32: `input`/`output` `[rows, hidden]`, `base` `[kernel_size, hidden]`,
    /// `dynamic` is a per-row strided window `[rows, dynamic_row_stride]` where the logical
    /// `kernel_size*groups` window for this call starts at `dynamic_offset` inside each row:
    /// `dynamic[row*stride + offset + off*groups + g]` with `g=c/group_size`, `groups=hidden/group_size`.
    ///
    /// Compact: `stride=kernel_size*groups`, `offset=0` (single contiguous `[rows,kernel_size,groups]`).
    /// DFlash2 checkpoint `kernel_projection` is `[B,2,kernel_size,groups]` row-major (`stride=2*kernel_size*groups`);
    /// prepare reads phase 0 (`offset=0`), finish reads phase 1 (`offset=kernel_size*groups`) without repacking
    /// or a deinterleave scratch. Validates `stride >= offset + kernel_size*groups` so the per-row half is
    /// always in-bounds even though the two halves are not globally contiguous.
    ///
    /// `kernel_size` is runtime-general; `kernel_size==2` is unrolled (DFlash2 group 16) but the generic loop
    /// remains correct for any `kernel_size` the caller passes. Caller supplies distinct `output` (no in-place
    /// aliasing assumed); no scratch allocation or host round-trip is performed.
    #[allow(clippy::too_many_arguments)]
    pub fn dynamic_causal_conv_f32(
        &mut self,
        input: &GpuTensor,
        base: &GpuTensor,
        dynamic: &GpuTensor,
        output: &GpuTensor,
        rows: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
        dynamic_row_stride: usize,
        dynamic_offset: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if rows == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_causal_conv_f32: rows must be > 0",
            ));
        }
        if hidden == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_causal_conv_f32: hidden must be > 0",
            ));
        }
        if kernel_size == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_causal_conv_f32: kernel_size must be > 0",
            ));
        }
        if group_size == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_causal_conv_f32: group_size must be > 0",
            ));
        }
        if hidden % group_size != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_causal_conv_f32: hidden {hidden} must be divisible by group_size {group_size}"
                ),
            ));
        }
        let groups = hidden / group_size;
        if dynamic_row_stride == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_causal_conv_f32: dynamic_row_stride must be > 0",
            ));
        }
        let window = kernel_size.checked_mul(groups).ok_or_else(|| {
            hip_bridge::HipError::new(0, "dynamic_causal_conv_f32: kernel_size*groups overflow")
        })?;
        if dynamic_offset
            .checked_add(window)
            .is_none_or(|e| e > dynamic_row_stride)
        {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_causal_conv_f32: dynamic_row_stride {dynamic_row_stride} must be >= dynamic_offset {dynamic_offset} + kernel_size*groups {window} (window overruns stride)"
                ),
            ));
        }
        // i32 limits for kernargs (HIP kernel ABI uses int).
        if rows > i32::MAX as usize
            || hidden > i32::MAX as usize
            || kernel_size > i32::MAX as usize
            || groups > i32::MAX as usize
            || group_size > i32::MAX as usize
            || dynamic_row_stride > i32::MAX as usize
            || dynamic_offset > i32::MAX as usize
        {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_causal_conv_f32: rows/hidden/kernel_size/groups/group_size/stride/offset exceed i32::MAX",
            ));
        }
        // dtype checks: F32 only (caller's contract).
        for (name, t) in [
            ("input", input),
            ("base", base),
            ("dynamic", dynamic),
            ("output", output),
        ] {
            if t.dtype != DType::F32 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "dynamic_causal_conv_f32: {name} dtype must be F32 (got {:?})",
                        t.dtype
                    ),
                ));
            }
        }
        // Buffer size checks (bytes).
        let f32 = DType::F32.size();
        let input_need = rows
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(f32))
            .ok_or_else(|| {
                hip_bridge::HipError::new(0, "dynamic_causal_conv_f32: rows*hidden overflow")
            })?;
        let base_need = kernel_size
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(f32))
            .ok_or_else(|| {
                hip_bridge::HipError::new(0, "dynamic_causal_conv_f32: kernel_size*hidden overflow")
            })?;
        let dynamic_need = rows
            .checked_mul(dynamic_row_stride)
            .and_then(|n| n.checked_mul(f32))
            .ok_or_else(|| {
                hip_bridge::HipError::new(
                    0,
                    "dynamic_causal_conv_f32: rows*dynamic_row_stride overflow",
                )
            })?;
        let output_need = input_need;
        if input.buf.size() < input_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_causal_conv_f32: input buffer too small (have {} need {input_need} for [{rows},{hidden}] F32)",
                    input.buf.size()
                ),
            ));
        }
        if base.buf.size() < base_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_causal_conv_f32: base buffer too small (have {} need {base_need} for [{kernel_size},{hidden}] F32)",
                    base.buf.size()
                ),
            ));
        }
        if dynamic.buf.size() < dynamic_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_causal_conv_f32: dynamic buffer too small (have {} need {dynamic_need} for [{rows},{dynamic_row_stride}] F32 stride {dynamic_row_stride} offset {dynamic_offset})",
                    dynamic.buf.size()
                ),
            ));
        }
        if output.buf.size() < output_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_causal_conv_f32: output buffer too small (have {} need {output_need} for [{rows},{hidden}] F32)",
                    output.buf.size()
                ),
            ));
        }
        // Optional shape cross-check when caller populated shape metadata.
        let check_shape = |name: &str, t: &GpuTensor, expected: usize| -> HipResult<()> {
            if !t.shape.is_empty() {
                let n: usize = t.shape.iter().product();
                if n * f32 < expected && t.shape.len() != 0 {
                    // shape product smaller than required window (e.g. [rows,hidden] vs flat)
                    // buffer check above already failed if truly too small; this catches metadata mismatch
                    // that would otherwise be a silent logic bug.
                    if n * f32 != expected && t.shape.len() == 2 {
                        // allow flat len-1 shape that equals expected; otherwise require exact
                        return Err(hip_bridge::HipError::new(
                            0,
                            &format!(
                                "dynamic_causal_conv_f32: {name} shape {:?} product {} != expected {expected}/{} bytes",
                                t.shape, n, expected
                            ),
                        ));
                    }
                }
            }
            Ok(())
        };
        // input/output are [rows,hidden]; base is [kernel_size,hidden]; dynamic is at least [rows,stride]
        check_shape("input", input, input_need)?;
        check_shape("output", output, output_need)?;
        check_shape("base", base, base_need)?;
        // dynamic logical shape is rows*stride, not kernel_size*groups compact; allow either
        if !dynamic.shape.is_empty() {
            let n: usize = dynamic.shape.iter().product();
            if n * f32 < dynamic_need {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "dynamic_causal_conv_f32: dynamic shape {:?} product {} too small for stride {dynamic_row_stride} (need {dynamic_need} bytes)",
                        dynamic.shape, n
                    ),
                ));
            }
        }
        const KERNEL: &str = "dynamic_causal_conv_f32";
        self.ensure_kernel(
            "dynamic_conv_f32",
            crate::kernels::DYNAMIC_CONV_F32_SRC,
            KERNEL,
        )?;
        let input_ptr = input.buf.as_ptr();
        let base_ptr = base.buf.as_ptr();
        let dynamic_ptr = dynamic.buf.as_ptr();
        let output_ptr = output.buf.as_ptr();
        let rows_i32 = rows as i32;
        let hidden_i32 = hidden as i32;
        let kernel_size_i32 = kernel_size as i32;
        let groups_i32 = groups as i32;
        let group_size_i32 = group_size as i32;
        let stride_i32 = dynamic_row_stride as i32;
        let offset_i32 = dynamic_offset as i32;
        let total = rows.checked_mul(hidden).unwrap();
        let block = 256u32;
        let grid = total.div_ceil(block as usize) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &input_ptr as *const _ as *mut c_void,
            &base_ptr as *const _ as *mut c_void,
            &dynamic_ptr as *const _ as *mut c_void,
            &output_ptr as *const _ as *mut c_void,
            &rows_i32 as *const _ as *mut c_void,
            &hidden_i32 as *const _ as *mut c_void,
            &kernel_size_i32 as *const _ as *mut c_void,
            &groups_i32 as *const _ as *mut c_void,
            &group_size_i32 as *const _ as *mut c_void,
            &stride_i32 as *const _ as *mut c_void,
            &offset_i32 as *const _ as *mut c_void,
        ];
        let bytes = input_need + base_need + dynamic_need + output_need;
        let timer = crate::profile::begin_timer(&self.hip, "dynamic_conv", KERNEL, bytes);
        let result =
            self.launch_maybe_blob(KERNEL, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(input_ptr);
                blob.push_ptr(base_ptr);
                blob.push_ptr(dynamic_ptr);
                blob.push_ptr(output_ptr);
                blob.push_i32(rows_i32);
                blob.push_i32(hidden_i32);
                blob.push_i32(kernel_size_i32);
                blob.push_i32(groups_i32);
                blob.push_i32(group_size_i32);
                blob.push_i32(stride_i32);
                blob.push_i32(offset_i32);
                blob
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Compact alias: `dynamic` is contiguous `[rows, kernel_size, groups]` (stride = kernel_size*groups, offset = 0).
    /// Preferred path is [`Self::dynamic_causal_conv_f32`] with explicit stride/offset so the DFlash2 2-phase
    /// `[B,2,K,G]` projection can be consumed without repacking. This wrapper validates the compact contract and
    /// launches the compact `dynamic_conv_f32` kernel (9 kernargs). The strided version is preferred for
    /// DFlash2 checkpoints; both kernels share the same left-zero-padded grouped formula.
    pub fn dynamic_conv_f32(
        &mut self,
        input: &GpuTensor,
        base: &GpuTensor,
        dynamic: &GpuTensor,
        output: &GpuTensor,
        rows: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if rows == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_conv_f32: rows must be > 0",
            ));
        }
        if hidden == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_conv_f32: hidden must be > 0",
            ));
        }
        if kernel_size == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_conv_f32: kernel_size must be > 0",
            ));
        }
        if group_size == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_conv_f32: group_size must be > 0",
            ));
        }
        if hidden % group_size != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_conv_f32: hidden {hidden} must be divisible by group_size {group_size}"
                ),
            ));
        }
        let groups = hidden / group_size;
        if rows > i32::MAX as usize
            || hidden > i32::MAX as usize
            || kernel_size > i32::MAX as usize
            || groups > i32::MAX as usize
            || group_size > i32::MAX as usize
        {
            return Err(hip_bridge::HipError::new(
                0,
                "dynamic_conv_f32: rows/hidden/kernel_size/groups/group_size exceed i32::MAX",
            ));
        }
        for (name, t) in [
            ("input", input),
            ("base", base),
            ("dynamic", dynamic),
            ("output", output),
        ] {
            if t.dtype != DType::F32 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "dynamic_conv_f32: {name} dtype must be F32 (got {:?})",
                        t.dtype
                    ),
                ));
            }
        }
        let f32 = DType::F32.size();
        let input_need = rows
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(f32))
            .unwrap();
        let base_need = kernel_size
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(f32))
            .unwrap();
        let groups_stride = kernel_size.checked_mul(groups).unwrap();
        let dynamic_need = rows
            .checked_mul(groups_stride)
            .and_then(|n| n.checked_mul(f32))
            .unwrap();
        let output_need = input_need;
        if input.buf.size() < input_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_conv_f32: input buffer too small (have {} need {input_need} for [{rows},{hidden}] F32)",
                    input.buf.size()
                ),
            ));
        }
        if base.buf.size() < base_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_conv_f32: base buffer too small (have {} need {base_need} for [{kernel_size},{hidden}] F32)",
                    base.buf.size()
                ),
            ));
        }
        if dynamic.buf.size() < dynamic_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_conv_f32: dynamic buffer too small (have {} need {dynamic_need} for [{rows},{kernel_size},{groups}] F32)",
                    dynamic.buf.size()
                ),
            ));
        }
        if output.buf.size() < output_need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "dynamic_conv_f32: output buffer too small (have {} need {output_need} for [{rows},{hidden}] F32)",
                    output.buf.size()
                ),
            ));
        }
        const KERNEL: &str = "dynamic_conv_f32";
        self.ensure_kernel(
            "dynamic_conv_f32",
            crate::kernels::DYNAMIC_CONV_F32_SRC,
            KERNEL,
        )?;
        let input_ptr = input.buf.as_ptr();
        let base_ptr = base.buf.as_ptr();
        let dynamic_ptr = dynamic.buf.as_ptr();
        let output_ptr = output.buf.as_ptr();
        let rows_i32 = rows as i32;
        let hidden_i32 = hidden as i32;
        let kernel_size_i32 = kernel_size as i32;
        let groups_i32 = groups as i32;
        let group_size_i32 = group_size as i32;
        let total = rows * hidden;
        let block = 256u32;
        let grid = total.div_ceil(block as usize) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &input_ptr as *const _ as *mut c_void,
            &base_ptr as *const _ as *mut c_void,
            &dynamic_ptr as *const _ as *mut c_void,
            &output_ptr as *const _ as *mut c_void,
            &rows_i32 as *const _ as *mut c_void,
            &hidden_i32 as *const _ as *mut c_void,
            &kernel_size_i32 as *const _ as *mut c_void,
            &groups_i32 as *const _ as *mut c_void,
            &group_size_i32 as *const _ as *mut c_void,
        ];
        let bytes = input_need + base_need + dynamic_need + output_need;
        let timer = crate::profile::begin_timer(&self.hip, "dynamic_conv", KERNEL, bytes);
        let result =
            self.launch_maybe_blob(KERNEL, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(input_ptr);
                blob.push_ptr(base_ptr);
                blob.push_ptr(dynamic_ptr);
                blob.push_ptr(output_ptr);
                blob.push_i32(rows_i32);
                blob.push_i32(hidden_i32);
                blob.push_i32(kernel_size_i32);
                blob.push_i32(groups_i32);
                blob.push_i32(group_size_i32);
                blob
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// FLUX.1 2D axial RoPE, in-place (seed for the MMDiT forward's image
    /// rotation). Matches the CPU `flux::rope_2d`: `x` is a
    /// `[n_all, heads*head_dim]` row-major buffer; only rows in
    /// `[row_offset, row_offset + n_img)` are rotated (the BFL text-first
    /// concat means image rows sit at the end, so `row_offset` = n_text).
    /// Positions are `(0, row, col, 0)` with `row = t/grid_w`, `col =
    /// t%grid_w`, unless `ids` is given (an F32 `[n_img, 4]` table of
    /// per-image-row positions, for FLUX.2 Klein's reference-image time
    /// axis); `head_dim` splits into the `axes_dim` axial regions `[ax0,
    /// ax1, ax2, ax3]` (real FLUX.1: `[16, 56, 56, 0]`, summing to head_dim).
    pub fn rope_2d_flux_f32(
        &mut self,
        x: &GpuTensor,
        row_offset: usize,
        n_img: usize,
        heads: usize,
        head_dim: usize,
        grid_w: usize,
        axes_dim: [usize; 4],
        theta: f64,
        ids: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if n_img == 0 || heads == 0 || head_dim == 0 || grid_w == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "rope_2d_flux_f32: dims must be > 0",
            ));
        }
        if x.dtype != DType::F32 {
            return Err(hip_bridge::HipError::new(
                0,
                &format!("rope_2d_flux_f32: x dtype must be F32 (got {:?})", x.dtype),
            ));
        }
        let sum_ax: usize = axes_dim.iter().sum();
        if sum_ax != head_dim {
            return Err(hip_bridge::HipError::new(
                0,
                &format!("rope_2d_flux_f32: axes_dim {axes_dim:?} must sum to head_dim {head_dim}"),
            ));
        }
        for a in axes_dim {
            if a % 2 != 0 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!("rope_2d_flux_f32: axes_dim must be even (got {a})"),
                ));
            }
        }
        if let Some(t) = ids {
            if t.dtype != DType::F32 || t.numel() < n_img * 4 {
                return Err(hip_bridge::HipError::new(
                    0,
                    "rope_2d_flux_f32: ids must be F32 [n_img, 4]",
                ));
            }
        }
        let f32 = DType::F32.size();
        let n_all = row_offset + n_img;
        let need = n_all
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(f32))
            .unwrap();
        if x.buf.size() < need {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "rope_2d_flux_f32: x buffer too small (have {} need {need} for [{n_all}, {heads}*{head_dim}] F32)",
                    x.buf.size()
                ),
            ));
        }
        // The tuned kernel: same ABI and same math as the seed kernel, but
        // without the per-pair f64 `pow` that made it run ~12x slower than a
        // plain copy of the same bytes.
        let (kernel, src) = (
            "rope_2d_flux_f32_fast",
            crate::kernels::ROPE_2D_FLUX_F32_FAST_SRC,
        );
        let kernel: &str = kernel;
        self.ensure_kernel(kernel, src, kernel)?;
        let x_ptr = x.buf.as_ptr();
        let ids_ptr = ids.map_or(std::ptr::null_mut(), |t| t.buf.as_ptr());
        let row_offset_i = row_offset as i32;
        let n_img_i = n_img as i32;
        let heads_i = heads as i32;
        let hd_i = head_dim as i32;
        let grid_w_i = grid_w as i32;
        let ax0_i = axes_dim[0] as i32;
        let ax1_i = axes_dim[1] as i32;
        let ax2_i = axes_dim[2] as i32;
        let ax3_i = axes_dim[3] as i32;
        // One thread per (row, head, pair) so that adjacent lanes touch
        // adjacent memory.
        let total = n_img * heads * (head_dim / 2);
        let block = 256u32;
        let grid = total.div_ceil(block as usize) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &x_ptr as *const _ as *mut c_void,
            &ids_ptr as *const _ as *mut c_void,
            &row_offset_i as *const _ as *mut c_void,
            &n_img_i as *const _ as *mut c_void,
            &heads_i as *const _ as *mut c_void,
            &hd_i as *const _ as *mut c_void,
            &grid_w_i as *const _ as *mut c_void,
            &ax0_i as *const _ as *mut c_void,
            &ax1_i as *const _ as *mut c_void,
            &ax2_i as *const _ as *mut c_void,
            &ax3_i as *const _ as *mut c_void,
            &theta as *const _ as *mut c_void,
        ];
        let bytes = need;
        let timer = crate::profile::begin_timer(&self.hip, "rope_2d_flux_f32", kernel, bytes);
        let result =
            self.launch_maybe_blob(kernel, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(x_ptr);
                blob.push_ptr(ids_ptr);
                blob.push_i32(row_offset_i);
                blob.push_i32(n_img_i);
                blob.push_i32(heads_i);
                blob.push_i32(hd_i);
                blob.push_i32(grid_w_i);
                blob.push_i32(ax0_i);
                blob.push_i32(ax1_i);
                blob.push_i32(ax2_i);
                blob.push_i32(ax3_i);
                blob.push_u64(theta.to_bits()); // double is 64-bit, no push_f64
                blob
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// FLUX adaLN-Zero modulation affine, broadcast over rows (seed for the
    /// MMDiT forward): `out[r,i] = x[r,i]*(1 + scale[i]) + shift[i]`
    /// with `d`-wide `shift`/`scale` row vectors shared by every row. Covers
    /// the double-block (twice per stream), single-block, and final-head
    /// modulations. `output` may alias `x` (in-place) but not `shift`/`scale`.
    pub fn modulate_f32(
        &mut self,
        x: &GpuTensor,
        shift: &GpuTensor,
        scale: &GpuTensor,
        output: &GpuTensor,
        n_rows: usize,
        d: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if n_rows == 0 || d == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "modulate_f32: dims must be > 0",
            ));
        }
        for (name, t) in [
            ("x", x),
            ("shift", shift),
            ("scale", scale),
            ("output", output),
        ] {
            if t.dtype != DType::F32 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!("modulate_f32: {name} dtype must be F32 (got {:?})", t.dtype),
                ));
            }
        }
        let f32 = DType::F32.size();
        let need_rows = n_rows
            .checked_mul(d)
            .and_then(|v| v.checked_mul(f32))
            .unwrap();
        let need_d = d.checked_mul(f32).unwrap();
        for (name, t, need) in [
            ("x", x, need_rows),
            ("output", output, need_rows),
            ("shift", shift, need_d),
            ("scale", scale, need_d),
        ] {
            if t.buf.size() < need {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "modulate_f32: {name} buffer too small (have {} need {need} F32)",
                        t.buf.size()
                    ),
                ));
            }
        }
        const KERNEL: &str = "modulate_f32";
        self.ensure_kernel("modulate_f32", crate::kernels::MODULATE_F32_SRC, KERNEL)?;
        let x_ptr = x.buf.as_ptr();
        let shift_ptr = shift.buf.as_ptr();
        let scale_ptr = scale.buf.as_ptr();
        let out_ptr = output.buf.as_ptr();
        let n_rows_i = n_rows as i32;
        let d_i = d as i32;
        let total = n_rows * d;
        let block = 256u32;
        let grid = total.div_ceil(block as usize) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &x_ptr as *const _ as *mut c_void,
            &shift_ptr as *const _ as *mut c_void,
            &scale_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &n_rows_i as *const _ as *mut c_void,
            &d_i as *const _ as *mut c_void,
        ];
        let bytes = need_rows;
        let timer = crate::profile::begin_timer(&self.hip, "modulate_f32", KERNEL, bytes);
        let result =
            self.launch_maybe_blob(KERNEL, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(x_ptr);
                blob.push_ptr(shift_ptr);
                blob.push_ptr(scale_ptr);
                blob.push_ptr(out_ptr);
                blob.push_i32(n_rows_i);
                blob.push_i32(d_i);
                blob
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// FLUX gated residual accumulation, in-place on `acc` (seed for the
    /// MMDiT forward): `acc[r,i] += gate[i]*x[r,i]` with a
    /// `d`-wide `gate` row vector shared by every row. Covers the double
    /// block's `g1` (attn-proj) and `g2` (mlp) gates and the single block's
    /// `g1` residual gate.
    pub fn gated_add_f32(
        &mut self,
        acc: &GpuTensor,
        gate: &GpuTensor,
        x: &GpuTensor,
        n_rows: usize,
        d: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if n_rows == 0 || d == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "gated_add_f32: dims must be > 0",
            ));
        }
        for (name, t) in [("acc", acc), ("gate", gate), ("x", x)] {
            if t.dtype != DType::F32 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "gated_add_f32: {name} dtype must be F32 (got {:?})",
                        t.dtype
                    ),
                ));
            }
        }
        let f32 = DType::F32.size();
        let need_rows = n_rows
            .checked_mul(d)
            .and_then(|v| v.checked_mul(f32))
            .unwrap();
        let need_d = d.checked_mul(f32).unwrap();
        for (name, t, need) in [
            ("acc", acc, need_rows),
            ("x", x, need_rows),
            ("gate", gate, need_d),
        ] {
            if t.buf.size() < need {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "gated_add_f32: {name} buffer too small (have {} need {need} F32)",
                        t.buf.size()
                    ),
                ));
            }
        }
        const KERNEL: &str = "gated_add_f32";
        self.ensure_kernel("gated_add_f32", crate::kernels::GATED_ADD_F32_SRC, KERNEL)?;
        let acc_ptr = acc.buf.as_ptr();
        let gate_ptr = gate.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let n_rows_i = n_rows as i32;
        let d_i = d as i32;
        let total = n_rows * d;
        let block = 256u32;
        let grid = total.div_ceil(block as usize) as u32;
        let mut params: Vec<*mut c_void> = vec![
            &acc_ptr as *const _ as *mut c_void,
            &gate_ptr as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &n_rows_i as *const _ as *mut c_void,
            &d_i as *const _ as *mut c_void,
        ];
        let bytes = need_rows;
        let timer = crate::profile::begin_timer(&self.hip, "gated_add_f32", KERNEL, bytes);
        let result =
            self.launch_maybe_blob(KERNEL, [grid, 1, 1], [block, 1, 1], 0, &mut params, || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(acc_ptr);
                blob.push_ptr(gate_ptr);
                blob.push_ptr(x_ptr);
                blob.push_i32(n_rows_i);
                blob.push_i32(d_i);
                blob
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

#[cfg(all(test, feature = "deltanet"))]
mod gdn_qk_head_ratio_tests {
    use super::{check_gdn_qk_head_ratio, valid_gdn_qk_head_ratio};

    #[test]
    fn ratio_must_be_positive_and_divide_heads() {
        assert!(valid_gdn_qk_head_ratio(32, 1));
        assert!(valid_gdn_qk_head_ratio(32, 2));
        assert!(valid_gdn_qk_head_ratio(48, 3));
        assert!(valid_gdn_qk_head_ratio(32, 32));
        assert!(!valid_gdn_qk_head_ratio(32, 0));
        assert!(!valid_gdn_qk_head_ratio(32, 3));
        assert!(!valid_gdn_qk_head_ratio(32, 64));
        assert!(!valid_gdn_qk_head_ratio(0, 0));
    }

    #[test]
    fn check_reports_op_and_values() {
        assert!(check_gdn_qk_head_ratio("op", 32, 2).is_ok());
        assert!(check_gdn_qk_head_ratio("op", 32, 0).is_err());
        assert!(check_gdn_qk_head_ratio("op", 30, 4).is_err());
    }
}

#[cfg(test)]
mod gemma4_rmsnorm_exact_tests {
    use super::{DType, Gpu};

    fn signed_values(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let magnitude = ((state >> 8) as f32) * (1.0 / 16_777_216.0);
                if state & 0x8000_0000 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect()
    }

    #[test]
    #[ignore = "requires gfx1151"]
    fn gemma4_residual_norm_matches_norm_then_add_bits() {
        const ROWS: usize = 3;
        const N: usize = 2560;
        const EPS: f32 = 1e-6;
        let mut gpu = Gpu::init().expect("gpu init");
        assert_eq!(gpu.arch, "gfx1151");

        let x = signed_values(ROWS * N, 0x1357_9bdf);
        let w = signed_values(N, 0x2468_ace1);
        let residual = signed_values(ROWS * N, 0xfedc_ba98);
        let x_gpu = gpu.upload_f32(&x, &[ROWS, N]).expect("upload x");
        let w_gpu = gpu.upload_f32(&w, &[N]).expect("upload weight");
        let residual_gpu = gpu
            .upload_f32(&residual, &[ROWS, N])
            .expect("upload residual");
        let expected = gpu
            .upload_f32(&residual, &[ROWS, N])
            .expect("upload expected residual");
        let norm = gpu
            .alloc_tensor(&[ROWS, N], DType::F32)
            .expect("alloc norm");
        let got = gpu
            .alloc_tensor(&[ROWS, N], DType::F32)
            .expect("alloc fused output");

        gpu.rmsnorm_batched(&x_gpu, &w_gpu, &norm, ROWS, N, EPS)
            .expect("reference rmsnorm");
        gpu.add_inplace_f32(&expected, &norm)
            .expect("reference residual add");
        gpu.gemma4_rmsnorm_residual_f32(&x_gpu, &w_gpu, &residual_gpu, &got, ROWS, N, EPS)
            .expect("fused residual rmsnorm");

        let expected = gpu.download_f32(&expected).expect("download expected");
        let got = gpu.download_f32(&got).expect("download fused");
        for (i, (expected, got)) in expected.iter().zip(&got).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "mismatch at element {i}: got {got:?}, expected {expected:?}"
            );
        }
    }
}
