// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU weight bundle + per-visit decode state for Inkling-2-Mini (arch 24).
//!
//! Brief 01 owns this file. It uploads the full weight set to VRAM and
//! allocates the per-visit decode state, with a correct free path. No
//! forward, no kernels, no generation — the forward lives in brief 03's
//! `gpu_forward.rs`, which consumes these structs read-only.
//!
//! Load path mirrors `hipfire-arch-cohere2moe` (`load_wt` / `wt_from_raw` /
//! `load_f32` / `LoadTransaction`): quantized tensors stay packed on the GPU,
//! one-dimensional keeps land as F32, the loop controllers stay their on-disk F16
//! halves (`load_f16_compact`), and a mid-load failure frees everything
//! already allocated via [`LoadTx`]'s `Drop`.
//!
//! Binding decisions from the brief (do not "simplify" these away):
//! * `down_proj` is `[2304, 1152]` (`K % 256 != 0`) on disk as a flat 1D
//!   stream. It is decoded to F32, each row zero-padded `1152 -> 1280`,
//!   forward-FWHT-256-rotated per 256-group and re-encoded to MQ4G256V2,
//!   uploaded as legal `[2304, 1280]` (`2304*5*136 = 1,566,720` B, +0.45 GiB
//!   model-wide). Brief 03 sees `K = 1280` only.
//! * `embed.weight` stays packed on the host (246 MB qt44, never widened to
//!   F32); one row (9 groups x 136 B = 1,224 B) decodes per token on demand.
//! * Short conv weights are pre-transformed at upload to `[kernel, channels]`
//!   F32 with row 0 the oldest tap and row `kernel-1` the current token; full
//!   layers' `static_w` is flipped along the kernel axis once here, so brief
//!   03 never flips/transposes per visit.
//! * KV codec is [`Inkling2KvCodec`] (F16 default, or the shared Q8_0 layout),
//!   chosen per load from `LoadCtx::kv_mode_override` and carried by the state.
//!   Q4 and fwht4/lloyd4 are crate-internal bring-up only, with no public selector.
//! * Indexed by visit (0..48), never by physical layer.

use crate::config::Inkling2Config;
use crate::weights::Inkling2Weights;
use hipfire_dispatch::pipeline::PrefillActTier;
use hipfire_runtime::llama::WeightTensor;
use hipfire_runtime::lloyd_lut::{
    apply_lloyd_centering, lloyd_levels_from_sidecar, lloyd_lut_c16_from_levels,
    lloyd_luts_from_levels, lloyd_sidecar_name,
};
use rdna_compute::inkling2_attention::{
    INKLING2_ATTN_HEADS, INKLING2_ATTN_HEAD_DIM, INKLING2_ATTN_MAX_SPLITS,
};
use rdna_compute::{DType, Gpu, GpuTensor};

// ── Constants (brief 03 reads the conv width; the KV codec is per load) ───

/// Element type of an F16-codec K/V head plane ([`Inkling2KvCodec::F16`]).
/// SWA-aware total 1,241,513,984 B = 1.156 GiB at max_seq 32768 (the plan's
/// f16 row); fits the 24 GiB budget with the +0.45 GiB down-proj repack inside
/// ~14.5 GiB.
const KV_F16_DTYPE: DType = DType::F16;

/// Bytes of one row of one side of a Q8_0 KV plane: 8 KV heads x 4 blocks x
/// 34 B (f16 scale + 32 int8), the layout the shared `kv_cache_write_q8_0`
/// writers produce. Row stride 1088 B, head stride 136 B.
pub const INKLING2_Q8_ROW_BYTES: usize = 8 * (128 / 32) * 34;

/// The KV codec of a load. F16: `[visit][kv_head]` F16 `[rows, 128]` planes
/// (the default; every F16 route is unchanged). Q8: ONE shared-Q8_0 byte plane
/// per visit and side (`rows * 1088` B), read by the FA2 Q8 readers only.
/// Q4: per-head packed HFQ4-G128 planes (72 B records at D128). Packed
/// bring-up codecs are crate-internal only, with no public selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Inkling2KvCodec {
    #[default]
    F16,
    Q8,
    Q4,
    #[doc(hidden)]
    Fwht4Lloyd4,
    #[doc(hidden)]
    Fwht3Lloyd3,
    #[doc(hidden)]
    Fwht2Lloyd2,
}

impl Inkling2KvCodec {
    /// Element dtype of one K/V head row. Packed bring-up codecs have no
    /// generic row formula; Inkling2 stores their records in explicitly
    /// sized raw buffers.
    pub fn dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::Q8 => DType::Q8_0,
            // HFQ4-G128 has no generic DType row-byte formula; Inkling2 stores
            // its packed 72-byte records in explicitly sized raw buffers.
            Self::Q4 | Self::Fwht4Lloyd4 | Self::Fwht3Lloyd3 | Self::Fwht2Lloyd2 => DType::Raw,
        }
    }

    /// Encoded bytes of one K or V head row. Q8_0 packs each 32 values into
    /// one f16 scale plus 32 int8 codes (34 bytes). Q4 HFQ4-G128 is one
    /// 128-value record: f32 scale, f32 zero, then 64 nibble bytes. The
    /// fwht4/lloyd4 pair is one f32 cnorm plus 64 nibble bytes (68 B at D128).
    /// The fwht3/lloyd3 pair stores 48 packed bytes (52 B at D128). The
    /// fwht2/lloyd2 pair stores 32 packed bytes (36 B at D128).
    pub fn kv_row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::F16 => head_dim * 2,
            Self::Q8 => head_dim / 32 * 34,
            Self::Q4 => 8 + head_dim / 2,
            Self::Fwht4Lloyd4 => 4 + head_dim / 2,
            Self::Fwht3Lloyd3 => 4 + head_dim * 3 / 8,
            Self::Fwht2Lloyd2 => 4 + head_dim / 4,
        }
    }

    /// Spelling of the load summary and the evidence receipts.
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::Fwht4Lloyd4 => "fwht4-lloyd4",
            Self::Fwht3Lloyd3 => "fwht3-lloyd3",
            Self::Fwht2Lloyd2 => "fwht2-lloyd2",
        }
    }

    pub fn is_q8(self) -> bool {
        self == Self::Q8
    }

    /// The codec a load's `kv_mode_override` names (the Inkling site of
    /// `hipfire_runtime::kv_mode`: unset / `auto` / `f16` -> F16, `q8` -> Q8,
    /// anything else is an error naming the string).
    pub fn from_kv_mode(raw: Option<&str>) -> Result<Self, String> {
        use hipfire_runtime::kv_mode::{resolve_inkling2, KvMode};
        match resolve_inkling2(raw)? {
            KvMode::F16 => Ok(Self::F16),
            KvMode::Q8 => Ok(Self::Q8),
            other => Err(format!(
                "inkling2: kv mode {other:?} has no Inkling KV codec"
            )),
        }
    }

    /// The blocked/frozen attention kernels consume F16 rows only.
    pub(crate) const fn supports_fa2(self) -> bool {
        matches!(self, Self::F16)
    }

    /// Decode-FA2 admission of this load's KV encoding on this device: F16 on
    /// every blocked-prefill card; Q4 and fwht4/lloyd4 on exact gfx1100 only
    /// (the KT64 one-row decode kernels). Q8 admission is owned by the native
    /// Q8 stack; every other packed mode stays scalar. Selects the load's
    /// attn_fa2; the frozen/graph/PM4 row stays F16-only by its own checks.
    pub(crate) fn decode_fa2_admitted(self, caps: &rdna_compute::arch_caps::ArchCaps) -> bool {
        match self {
            Self::F16 => self.supports_fa2() && crate::gpu_prefill::blocked_prefill_arch(caps),
            // Native Q8 FA2 readers (fa2_decode) run on the same arch set.
            Self::Q8 => crate::gpu_prefill::blocked_prefill_arch(caps),
            Self::Q4 | Self::Fwht4Lloyd4 => caps.is_gfx1100(),
            _ => false,
        }
    }

    /// Whether the one-row decode path attends through an FA2 kernel rather
    /// than the scalar mode kernel on an FA2-admitted load: the F16 split-KV
    /// kernel, or the Q4/fwht4 KT64 kernel on exact gfx1100. Every other
    /// packed mode keeps the scalar kernel even when FA2 is on.
    pub(crate) const fn one_row_fa2(self, attn_fa2: bool) -> bool {
        attn_fa2 && matches!(self, Self::F16 | Self::Q4 | Self::Fwht4Lloyd4)
    }

    /// Typed refusal of the scalar decode attention (no Q8 reader): a Q8 load
    /// never runs F16 math on Q8 bytes.
    pub fn refuse_scalar_attention(self) -> Result<(), String> {
        match self {
            Self::F16 | Self::Q4 | Self::Fwht4Lloyd4 | Self::Fwht3Lloyd3 | Self::Fwht2Lloyd2 => {
                Ok(())
            }
            Self::Q8 => Err(
                "inkling2: KV codec q8 has no scalar decode attention reader; Q8 KV runs on the \
                 FA2 attention only (gfx1201, gfx1100, gfx1151)"
                    .to_string(),
            ),
        }
    }
}

/// Device-free admission for the packed bring-up codecs (Q4, fwht/lloyd):
/// exact gfx1100 with head_dim 128. F16/Q8 admission lives with their own
/// loaders; this keeps the bring-up gates testable without a device.
pub(crate) fn packed_codec_admission_error(
    codec: Inkling2KvCodec,
    is_gfx1100: bool,
    head_dim: usize,
) -> Option<String> {
    if !is_gfx1100 {
        return Some(format!(
            "inkling2: {} KV is gfx1100-only in this phase",
            codec.name()
        ));
    }
    if head_dim != 128 {
        return Some(format!(
            "inkling2: {} KV requires head_dim=128, got {head_dim}",
            codec.name()
        ));
    }
    None
}

/// Unified conv state width: `2*n_embd_kv + 2*n_embd` = 2*1024 + 2*2304.
pub const INKLING2_CONV_WIDTH: usize = 6656;

/// Ragged-K repack: logical (on-disk) vs physical (on-device) down_proj K.
pub const DOWN_K_LOGICAL: usize = 1152;
pub const DOWN_K_PADDED: usize = 1280;

/// SWA sliding-window rows kept per SWA visit; full visits keep `max_seq`.
/// SWA rows are a physical ring: past this many tokens the oldest row is
/// evicted on write (slot `pos % rows`, true positions in `visit_pos_tags`).
pub const SWA_WINDOW_ROWS: usize = 1024;

/// Physical slot for `pos` in a ring of `rows` rows. Below the ring size
/// this is the identity (`slot == pos`).
pub fn swa_slot(pos: usize, rows: usize) -> usize {
    pos % rows
}

/// Trailing window length held at `pos` in a ring of `rows` rows.
pub fn swa_window_len(pos: usize, rows: usize) -> usize {
    (pos + 1).min(rows)
}

/// Logical window at `pos`: per-row physical slots in oldest-to-newest order
/// plus the relative-bias distances, both read from the position tags (the
/// slot index no longer implies position once the ring wraps). Fails closed
/// on a tag mismatch (out-of-order write) instead of mis-addressing keys.
///
/// `staged_from`: keys at positions `>= staged_from` are the rows of the step
/// in flight. Their tags are published only after the whole step succeeded
/// ([`Inkling2GpuState::commit_step_rows`]), so they are not read from `tags`:
/// each such key carries its own position by construction (the step writes its
/// rows in order). Every earlier key is checked against the committed tags.
/// `usize::MAX` = nothing staged.
pub fn swa_gather_map(
    tags: &[u32],
    staged_from: usize,
    pos: usize,
    rows: usize,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    if rows == 0 {
        return Err("inkling2: SWA ring has 0 rows".to_string());
    }
    if tags.len() != rows {
        return Err(format!(
            "inkling2: SWA tags len {} != rows {rows}",
            tags.len()
        ));
    }
    let n_kv = swa_window_len(pos, rows);
    let start = pos + 1 - n_kv;
    let mut slots = Vec::with_capacity(n_kv);
    let mut dists = Vec::with_capacity(n_kv);
    for k in 0..n_kv {
        let key_pos = start + k;
        let slot = swa_slot(key_pos, rows);
        if key_pos < staged_from {
            let tag = tags[slot] as usize;
            if tag != key_pos {
                return Err(format!(
                    "inkling2: SWA tag mismatch at slot {slot}: tag {tag} != key_pos {key_pos}"
                ));
            }
        }
        slots.push(slot as i32);
        dists.push((pos - key_pos) as i32);
    }
    Ok((slots, dists))
}

/// Loader slack carried in the VRAM accounting (qwen35 precedent).
pub const VRAM_SLACK_BYTES: u64 = 128 << 20;

// ── Load helpers (cohere2moe shape) ───────────────────────────────────────

/// Quant type -> GPU dtype. cohere2moe's table plus `44 => MQ4G256V2` (every
/// dense tensor in `inkling2-mini-mq4.hfq`), `47 => MQ6G256V2` (admitted,
/// unused by this artifact) and `49 => MQ3G256V2` (symmetric qt49: admitted for
/// the routed-expert gate_up of the typed layout only, [`wt_from_raw`] refuses it
/// by tensor name anywhere else).
fn dtype_for_quant_type(qt: u8) -> Result<DType, String> {
    match qt {
        1 => Ok(DType::F16),
        2 => Ok(DType::F32),
        16 => Ok(DType::BF16),
        3 => Ok(DType::Q8_0),
        6 => Ok(DType::HFQ4G256),
        8 => Ok(DType::HFQ6G256),
        13 => Ok(DType::MQ4G256),
        15 => Ok(DType::MQ6G256),
        17 => Ok(DType::MQ3G256),
        18 => Ok(DType::MQ2G256),
        19 => Ok(DType::MQ2G256Lloyd),
        20 => Ok(DType::MQ3G256Lloyd),
        30 => Ok(DType::MQ4G256Lloyd),
        44 => Ok(DType::MQ4G256V2),
        47 => Ok(DType::MQ6G256V2),
        49 => Ok(DType::MQ3G256V2),
        // qt52 (MQ4L-experts artifact): wire-identical to qt44 (136 B/group);
        // the per-tensor codebook LUTs ride WeightTensor (wired at upload).
        52 => Ok(DType::MQ4G256V2Lloyd),
        other => Err(format!("inkling2: unsupported quant_type {other}")),
    }
}

/// Exact encoded byte count of one logical row; rejects ragged K the way
/// `cohere2moe::validate_raw_layout` does (ragged tensors go through the
/// dedicated repack path instead).
fn encoded_row_bytes(dtype: DType, k: usize) -> Result<usize, String> {
    let group_k = match dtype {
        DType::F32 | DType::F16 | DType::BF16 => 1,
        DType::Q8_0 => 32,
        DType::HFQ4G256
        | DType::MQ4G256
        | DType::MQ4G256V2
        | DType::HFQ6G256
        | DType::MQ6G256
        | DType::MQ6G256V2
        | DType::MQ3G256
        | DType::MQ2G256
        | DType::MQ2G256Lloyd
        | DType::MQ3G256Lloyd
        | DType::MQ4G256Lloyd
        | DType::MQ4G256V2Lloyd => 256,
        DType::MQ3G256V2 => 256,
        other => return Err(format!("inkling2: no encoded row formula for {other:?}")),
    };
    if k % group_k != 0 {
        return Err(format!(
            "{dtype:?} weights require K divisible by {group_k}, got K={k}"
        ));
    }
    if dtype == DType::MQ3G256V2 {
        // `DType::row_bytes` has no MQ3G256V2 arm: 104 B per 256-group.
        return Ok(k / 256 * rdna_compute::MQ3G256V2_GROUP_BYTES);
    }
    if dtype == DType::MQ4G256V2Lloyd {
        return DType::MQ4G256V2
            .row_bytes(k)
            .ok_or_else(|| format!("{dtype:?} encoded row byte length for K={k} overflows"));
    }
    dtype
        .row_bytes(k)
        .ok_or_else(|| format!("{dtype:?} encoded row byte length for K={k} overflows"))
}

/// Repack equal-length qt49 wire tensors into the GPU layout (`moe_grouped_qt49_a8::repack_planes`), one tensor after
/// the other in `out` (resized to `wires.len()` tensors; the buffer is reused across layers), across threads: the
/// repack is ~4 GB/s per core and a full 3-bit gate/up load is several GB.
fn repack_qt49_tensors(wires: &[&[u8]], out: &mut Vec<u8>) -> Result<(), String> {
    let Some(first) = wires.first() else {
        out.clear();
        return Ok(());
    };
    let per = first.len();
    if per == 0
        || per % rdna_compute::MQ3G256V2_GROUP_BYTES != 0
        || wires.iter().any(|w| w.len() != per)
    {
        return Err(format!(
            "inkling2: qt49 tensors must all be whole {}-byte-group tensors of {per} bytes",
            rdna_compute::MQ3G256V2_GROUP_BYTES
        ));
    }
    out.resize(per * wires.len(), 0);
    let threads = std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .clamp(1, 16)
        .min(wires.len());
    let per_thread = wires.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (ws, os) in wires
            .chunks(per_thread)
            .zip(out.chunks_mut(per_thread * per))
        {
            s.spawn(move || {
                for (w, o) in ws.iter().zip(os.chunks_mut(per)) {
                    rdna_compute::moe_grouped_qt49_a8::repack_planes(w, o);
                }
            });
        }
    });
    Ok(())
}

/// Parse a qt52 tensor's per-tensor codebook from its `<stem>.lloyd_levels.weight`
/// sidecar (F32[16]). Hard-fails when absent or malformed -- a Lloyd tensor
/// without its codebook must fail the load, never decode on the uniform grid.
pub(crate) fn load_lloyd_levels(
    weights: &Inkling2Weights,
    name: &str,
) -> Result<[f32; 16], String> {
    let side = weights.get(&lloyd_sidecar_name(name)).ok_or_else(|| {
        format!(
            "inkling2: MQ4G256V2Lloyd weight {name} has no codebook sidecar {}",
            lloyd_sidecar_name(name)
        )
    })?;
    lloyd_levels_from_sidecar(side.info.quant_type, &side.info.shape, &side.data)
        .map_err(|e| format!("inkling2: {name} sidecar invalid: {e}"))
}

/// Validate + upload one packed tensor. Returns the weight and the exact GPU
/// bytes (the accounting source of truth, not allocator rounding). A qt49 tensor is uploaded in the
/// GPU layout (`moe_grouped_qt49_a8::repack_planes` of the wire bytes, same length).
fn wt_from_raw(
    gpu: &mut Gpu,
    name: &str,
    qt: u8,
    data: &[u8],
    m: usize,
    k: usize,
) -> Result<(WeightTensor, u64), String> {
    wt_from_raw_in(gpu, name, qt, data, None, m, k)
}

/// [`wt_from_raw`] with the qt49 GPU-layout bytes already repacked by the caller (`qt49_planes`, same length as
/// `data`: a slice of [`repack_qt49_tensors`]); `None` repacks `data` here. Ignored for every other wire type.
fn wt_from_raw_in(
    gpu: &mut Gpu,
    name: &str,
    qt: u8,
    data: &[u8],
    qt49_planes: Option<&[u8]>,
    m: usize,
    k: usize,
) -> Result<(WeightTensor, u64), String> {
    let dtype = dtype_for_quant_type(qt)?;
    if dtype == DType::MQ3G256V2 && crate::weights::routed_gate_up_unit(name).is_none() {
        return Err(format!(
            "inkling2: {name} is qt49; qt49 is admitted only for routed-expert gate_up tensors"
        ));
    }
    let row_stride = encoded_row_bytes(dtype, k)?;
    let expected = row_stride
        .checked_mul(m)
        .ok_or_else(|| format!("inkling2: {name} byte count overflows"))?;
    if data.len() != expected {
        return Err(format!(
            "inkling2: {name} bytes {} != {m} rows x {row_stride} ({expected} total)",
            data.len()
        ));
    }
    let repacked: Vec<u8>;
    let device_bytes: &[u8] = match (dtype, qt49_planes) {
        (DType::MQ3G256V2, Some(p)) if p.len() == data.len() => p,
        (DType::MQ3G256V2, Some(p)) => {
            return Err(format!(
                "inkling2: {name} repacked qt49 bytes {} != {} wire bytes",
                p.len(),
                data.len()
            ))
        }
        (DType::MQ3G256V2, None) => {
            let mut v = vec![0u8; data.len()];
            rdna_compute::moe_grouped_qt49_a8::repack_planes(data, &mut v);
            repacked = v;
            &repacked
        }
        _ => data,
    };
    let buf = gpu
        .upload_raw(device_bytes, &[device_bytes.len()])
        .map_err(|e| format!("inkling2: upload {name}: {e:?}"))?;
    Ok((
        WeightTensor {
            buf,
            gpu_dtype: dtype,
            m,
            k,
            row_stride,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        },
        data.len() as u64,
    ))
}

/// Load a 1D/raw F16/F32/Q8 keep -> F32 tensor with the exact stored shape.
fn load_f32(
    gpu: &mut Gpu,
    weights: &Inkling2Weights,
    name: &str,
    shape: &[usize],
) -> Result<(GpuTensor, u64), String> {
    let t = weights
        .get(name)
        .ok_or_else(|| format!("inkling2: missing tensor {name}"))?;
    let vals: Vec<f32> = match t.info.quant_type {
        1 => t
            .data
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        2 => t
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        3 => hipfire_runtime::llama::dequantize_q8_0(&t.data, shape.iter().product::<usize>()),
        qt => {
            return Err(format!(
                "inkling2: expected F16/F32/Q8 keep for {name}, got qt={qt}"
            ))
        }
    };
    let want: usize = shape.iter().product();
    if vals.len() != want {
        return Err(format!(
            "inkling2: {name} decoded to {} values, expected {want}",
            vals.len()
        ));
    }
    let bytes = (vals.len() * 4) as u64;
    let tensor = gpu
        .upload_f32(&vals, shape)
        .map_err(|e| format!("inkling2: upload {name}: {e:?}"))?;
    Ok((tensor, bytes))
}

/// Index of the first non-finite half (`Inf` or `NaN`: exponent field all ones) in little-endian F16
/// `bytes`, or `None` when every half is finite (`-0` and the subnormals included).
fn first_non_finite_half(bytes: &[u8]) -> Option<usize> {
    bytes
        .chunks_exact(2)
        .position(|c| u16::from_le_bytes([c[0], c[1]]) & 0x7c00 == 0x7c00)
}

/// Whether a stored controller tensor is eligible for the compact F16 backing: the stored type is F16
/// (qt1) with exactly `shape` elements and every half is finite. The compact kernels feed a half as the
/// hi weight operand with `lo = +0`, which is the hi/lo split of the widened value only for finite
/// halves. An ineligible tensor fails the load; there is no F32 fallback route.
fn check_compact_controller(
    name: &str,
    quant_type: u8,
    data: &[u8],
    shape: &[usize],
) -> Result<(), String> {
    if quant_type != 1 {
        return Err(format!(
            "inkling2: controller {name} must be F16 (qt1), got qt={quant_type} (no F32 fallback route)"
        ));
    }
    let want: usize = shape.iter().product();
    if data.len() != want * 2 {
        return Err(format!(
            "inkling2: controller {name} has {} bytes, expected {} for {shape:?} F16",
            data.len(),
            want * 2
        ));
    }
    if let Some(i) = first_non_finite_half(data) {
        return Err(format!(
            "inkling2: controller {name} half {i} is not finite (compact F16 controllers are finite-only)"
        ));
    }
    Ok(())
}

/// Load one loop-controller tensor as the compact F16 backing: the on-disk halves land in VRAM
/// verbatim (one `[shape]` buffer per tensor, no F32 copy), and every consumer widens them in
/// register. Eligibility is [`check_compact_controller`].
fn load_f16_compact(
    gpu: &mut Gpu,
    weights: &Inkling2Weights,
    name: &str,
    shape: &[usize],
) -> Result<(GpuTensor, u64), String> {
    let t = weights
        .get(name)
        .ok_or_else(|| format!("inkling2: missing tensor {name}"))?;
    check_compact_controller(name, t.info.quant_type, &t.data, shape)?;
    let tensor = gpu
        .alloc_weight_tensor(shape, DType::F16)
        .map_err(|e| format!("inkling2: alloc {name}: {e:?}"))?;
    if let Err(e) = gpu.hip.memcpy_htod(&tensor.buf, &t.data) {
        let _ = gpu.free_tensor(tensor);
        return Err(format!("inkling2: upload {name}: {e:?}"));
    }
    Ok((tensor, t.data.len() as u64))
}

// ── FWHT-256 + MQ4G256V2 repack (down_proj ragged-K) ──────────────────────
// Mirrors `hipfire-quantize/src/quant_fwht.rs::quantize_mq4g256v2_impl`
// (asymmetric): seeds 42/1042, signs1 -> butterfly -> 1/16 -> signs2, per-half
// f16 (scale, zero), `floor((w-z)/st + 0.5)` codes, degenerate half -> all 0.

fn fwht_signs(seed: u32) -> [f32; 256] {
    let mut state = seed;
    let mut out = [0.0f32; 256];
    for v in out.iter_mut() {
        state = state.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
        *v = if (state >> 16) & 1 == 1 { 1.0 } else { -1.0 };
    }
    out
}

fn fwht256_forward(group: &mut [f32; 256], s1: &[f32; 256], s2: &[f32; 256]) {
    for i in 0..256 {
        group[i] *= s1[i];
    }
    let mut stride = 1;
    while stride < 256 {
        let mut j = 0;
        while j < 256 {
            for k in 0..stride {
                let a = group[j + k];
                let b = group[j + k + stride];
                group[j + k] = a + b;
                group[j + k + stride] = a - b;
            }
            j += stride * 2;
        }
        stride <<= 1;
    }
    for i in 0..256 {
        group[i] *= 0.0625 * s2[i];
    }
}

/// Inverse FWHT-256 (scalar Lloyd decode): pre-scale by `s2`, butterfly,
/// post-scale by `1/16 * s1` â€” the mirror order of [`fwht256_forward`], which
/// is what makes the two mutually inverse. Same convention as
/// `weight_backend::fwht256_inplace` and `hipfire_cpu::quant::fwht256_inplace`.
fn fwht256_inverse(group: &mut [f32; 256], s1: &[f32; 256], s2: &[f32; 256]) {
    for i in 0..256 {
        group[i] *= s2[i];
    }
    let mut stride = 1;
    while stride < 256 {
        let mut j = 0;
        while j < 256 {
            for k in 0..stride {
                let a = group[j + k];
                let b = group[j + k + stride];
                group[j + k] = a + b;
                group[j + k + stride] = a - b;
            }
            j += stride * 2;
        }
        stride <<= 1;
    }
    for i in 0..256 {
        group[i] *= 0.0625 * s1[i];
    }
}

/// Scalar (CPU) decode of one QT_MQ4_LLOYD (qt52) blob to F32 in the ORIGINAL
/// (un-rotated) basis. Port of brief 06's `decode_mq4v2_lloyd_to_f32`
/// (`c362f4119`, not in this tree's `lloyd_lut.rs`): per 136 B group the
/// centered codebook math (`w = sc*(L[q]-7.5) + zp'`, mirroring
/// [`apply_lloyd_centering`] bit-for-bit), then inverse-FWHT per group.
/// Flat blocking matches the quantizer: `ceil(m*K/256)` groups over the flat
/// `m*K` stream; a padded tail is decoded then DROPPED, so the output is
/// exactly `m*K` f32s in row-major `[m, K]` order.
pub(crate) fn decode_mq4v2_lloyd_flat(
    data: &[u8],
    m: usize,
    k: usize,
    levels: &[f32; 16],
) -> Result<Vec<f32>, String> {
    let n = m
        .checked_mul(k)
        .ok_or_else(|| format!("inkling2: MQ4G256V2Lloyd decode: m*k overflows ({m}*{k})"))?;
    let groups = n.div_ceil(256);
    let expected = groups
        .checked_mul(136)
        .ok_or_else(|| "inkling2: MQ4G256V2Lloyd decode: blob size overflows".to_string())?;
    if data.len() != expected {
        return Err(format!(
            "inkling2: MQ4G256V2Lloyd decode blob length mismatch: expected {expected} \
             (m={m} k={k}, {groups} groups), got {}",
            data.len()
        ));
    }
    let s1 = fwht_signs(42);
    let s2 = fwht_signs(1042);
    let rd = |grp: &[u8], o: usize| {
        half::f16::from_bits(u16::from_le_bytes([grp[o], grp[o + 1]])).to_f32()
    };
    let mut out = vec![0.0f32; groups * 256];
    for (g, chunk) in out.chunks_exact_mut(256).enumerate() {
        let base = g * 136;
        let grp: &[u8; 136] = data[base..base + 136]
            .try_into()
            .map_err(|_| "inkling2: MQ4G256V2Lloyd decode: group slice is not 136")?;
        let (sc0, sc1) = (rd(grp, 0), rd(grp, 4));
        // Mirror apply_lloyd_centering (including its f16 rounding of zp').
        let zp0 = half::f16::from_f32(rd(grp, 2) + 7.5 * sc0).to_f32();
        let zp1 = half::f16::from_f32(rd(grp, 6) + 7.5 * sc1).to_f32();
        let slot: &mut [f32; 256] = chunk
            .try_into()
            .map_err(|_| "inkling2: MQ4G256V2Lloyd decode: group slice is not 256")?;
        for i in 0..256 {
            let (sc, zp) = if i < 128 { (sc0, zp0) } else { (sc1, zp1) };
            let byte = grp[8 + i / 2];
            let q = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
            slot[i] = sc * (levels[q as usize] - 7.5) + zp;
        }
        fwht256_inverse(slot, &s1, &s2);
    }
    out.truncate(n);
    Ok(out)
}

/// Repack one `1152`-wide F32 row to legal MQ4G256V2 bytes (`5 x 136` B):
/// zero-pad to 1280, forward-rotate each 256-group, per-half min/max grid.
fn repack_row_mq4g256v2(row1152: &[f32]) -> Vec<u8> {
    debug_assert_eq!(row1152.len(), DOWN_K_LOGICAL);
    let s1 = fwht_signs(42);
    let s2 = fwht_signs(1042);
    let mut padded = [0.0f32; DOWN_K_PADDED];
    padded[..DOWN_K_LOGICAL].copy_from_slice(row1152);
    let mut out = vec![0u8; 5 * 136];
    for (g, chunk) in out.chunks_exact_mut(136).enumerate() {
        let mut group = [0.0f32; 256];
        group.copy_from_slice(&padded[g * 256..(g + 1) * 256]);
        fwht256_forward(&mut group, &s1, &s2);
        let mut scales = [0u16; 2];
        let mut zeros = [0u16; 2];
        let mut codes = [0u8; 256];
        for half in 0..2 {
            let v = &group[half * 128..(half + 1) * 128];
            let lo = v.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let step = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
            scales[half] = if hi == lo {
                0
            } else {
                half::f16::from_f32(step).to_bits()
            };
            zeros[half] = half::f16::from_f32(lo).to_bits();
            let st = half::f16::from_bits(scales[half]).to_f32();
            let z = half::f16::from_bits(zeros[half]).to_f32();
            if hi != lo && step != 0.0 && st != 0.0 {
                let inv = 1.0 / st;
                for i in 0..128 {
                    codes[half * 128 + i] = ((group[half * 128 + i] - z) * inv + 0.5)
                        .floor()
                        .clamp(0.0, 15.0) as u8;
                }
            }
        }
        chunk[..2].copy_from_slice(&scales[0].to_le_bytes());
        chunk[2..4].copy_from_slice(&zeros[0].to_le_bytes());
        chunk[4..6].copy_from_slice(&scales[1].to_le_bytes());
        chunk[6..8].copy_from_slice(&zeros[1].to_le_bytes());
        for i in 0..128 {
            chunk[8 + i] = codes[2 * i] | (codes[2 * i + 1] << 4);
        }
    }
    out
}

/// Repack one `1280`-wide natural-domain row to legal MQ4G256V2-Lloyd bytes
/// (`5 x 136` B): zero tail is already in place, forward-rotate each 256-group
/// like [`repack_row_mq4g256v2`], then per-half min/max grid with codes as the
/// nearest scaled-codebook entry (the parity test's assignment:
/// `argmin_q |v - (sc*(L[q]-7.5)+zp)|`, absolute domain == scaled domain
/// ordering). Degenerate halves keep codes 0, exactly like the uniform twin.
fn repack_row_mq4g256v2_lloyd(row1280: &[f32], levels: &[f32; 16]) -> Vec<u8> {
    debug_assert_eq!(row1280.len(), DOWN_K_PADDED);
    let s1 = fwht_signs(42);
    let s2 = fwht_signs(1042);
    let mut out = vec![0u8; 5 * 136];
    for (g, chunk) in out.chunks_exact_mut(136).enumerate() {
        let mut group = [0.0f32; 256];
        group.copy_from_slice(&row1280[g * 256..(g + 1) * 256]);
        fwht256_forward(&mut group, &s1, &s2);
        let mut scales = [0u16; 2];
        let mut zeros = [0u16; 2];
        let mut codes = [0u8; 256];
        for half in 0..2 {
            let v = &group[half * 128..(half + 1) * 128];
            let lo = v.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let step = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
            scales[half] = if hi == lo {
                0
            } else {
                half::f16::from_f32(step).to_bits()
            };
            zeros[half] = half::f16::from_f32(lo).to_bits();
            let st = half::f16::from_bits(scales[half]).to_f32();
            let z = half::f16::from_bits(zeros[half]).to_f32();
            // Center BEFORE code assignment: the kernel (and the loader's
            // apply_lloyd_centering) decode against zp' = fp16(z + 7.5*st),
            // so nearest-level must minimize in that domain. Headers on disk
            // stay UNcentered (the loader centers once at upload).
            let zc = half::f16::from_f32(z + 7.5 * st).to_f32();
            if hi != lo && step != 0.0 && st != 0.0 {
                for i in 0..128 {
                    let v = group[half * 128 + i];
                    let mut best = 0u8;
                    let mut bd = f32::INFINITY;
                    for (qi, lv) in levels.iter().enumerate() {
                        let d = (v - (st * (lv - 7.5) + zc)).abs();
                        if d < bd {
                            bd = d;
                            best = qi as u8;
                        }
                    }
                    codes[half * 128 + i] = best;
                }
            }
        }
        chunk[..2].copy_from_slice(&scales[0].to_le_bytes());
        chunk[2..4].copy_from_slice(&zeros[0].to_le_bytes());
        chunk[4..6].copy_from_slice(&scales[1].to_le_bytes());
        chunk[6..8].copy_from_slice(&zeros[1].to_le_bytes());
        for i in 0..128 {
            chunk[8 + i] = codes[2 * i] | (codes[2 * i + 1] << 4);
        }
    }
    out
}

/// Repack a full qt52 `down_proj` tensor (flat `m*1152` 1D stream) to legal
/// `[m, 1280]` MQ4G256V2-Lloyd bytes: flat-decode with the per-tensor levels,
/// reshape rows, zero-pad, re-encode per row with the same levels. Headers
/// stay UNcentered here; the caller centers the blob once via
/// [`apply_lloyd_centering`] before upload (K=1280 passes the guard).
/// `pub` for the grouped-parity kill-test harness (same bytes as the loader
/// path, no duplicated codec).
pub fn repack_down_proj_lloyd(
    data: &[u8],
    m: usize,
    levels: &[f32; 16],
) -> Result<Vec<u8>, String> {
    use rayon::prelude::*;
    let n = m
        .checked_mul(DOWN_K_LOGICAL)
        .ok_or_else(|| "inkling2: down_proj element count overflows".to_string())?;
    let groups = n.div_ceil(256);
    if data.len() != groups * 136 {
        return Err(format!(
            "inkling2: down_proj flat qt52 bytes {} != {m}x{DOWN_K_LOGICAL} stream",
            data.len()
        ));
    }
    let vals = decode_mq4v2_lloyd_flat(data, m, DOWN_K_LOGICAL, levels)?;
    if vals.len() != n {
        return Err(format!(
            "inkling2: down_proj decoded to {} values, expected {n}",
            vals.len()
        ));
    }
    let rows: Vec<Vec<u8>> = vals
        .par_chunks_exact(DOWN_K_LOGICAL)
        .map(|row| {
            let mut padded = [0.0f32; DOWN_K_PADDED];
            padded[..DOWN_K_LOGICAL].copy_from_slice(row);
            repack_row_mq4g256v2_lloyd(&padded, levels)
        })
        .collect();
    if rows.len() != m {
        return Err(format!(
            "inkling2: down_proj repacked {} rows, expected {m}",
            rows.len()
        ));
    }
    Ok(rows.concat())
}

/// Repack a full `down_proj` tensor (`[m, 1152]` flat 1D qt13 stream) to
/// legal `[m, 1280]` MQ4G256V2 bytes. Rows are independent: rayon over rows.
fn repack_down_proj(qt: u8, data: &[u8], m: usize) -> Result<Vec<u8>, String> {
    use rayon::prelude::*;
    if qt != 13 {
        return Err(format!(
            "inkling2: down_proj repack expects flat qt13, got qt={qt}"
        ));
    }
    let n = m
        .checked_mul(DOWN_K_LOGICAL)
        .ok_or_else(|| "inkling2: down_proj element count overflows".to_string())?;
    if data.len() != n / 256 * 136 {
        return Err(format!(
            "inkling2: down_proj flat bytes {} != {m}x{DOWN_K_LOGICAL} stream",
            data.len()
        ));
    }
    let vals = hipfire_runtime::weight_backend::dequantize_weight_to_f32(qt, data, n);
    if vals.len() != n {
        return Err(format!(
            "inkling2: down_proj decoded to {} values, expected {n}",
            vals.len()
        ));
    }
    let rows: Vec<Vec<u8>> = vals
        .par_chunks_exact(DOWN_K_LOGICAL)
        .map(repack_row_mq4g256v2)
        .collect();
    if rows.len() != m {
        return Err(format!(
            "inkling2: down_proj repacked {} rows, expected {m}",
            rows.len()
        ));
    }
    Ok(rows.concat())
}

// ── Conv pre-transform ────────────────────────────────────────────────────
// Upload layout (brief 03's contract): `[kernel, channels]` row-major F32,
// row 0 scales the OLDEST tap, row `kernel-1` the current token — the same
// tap convention as `oracle::convolve_static` (`weight[l*n_ch+c]` multiplies
// `x[t+l]`, `x = [past_0..past_{k-2}, current]`). SWA `[C,1,K]` transposes;
// full-layer `static_w` `[K,C]` flips along the kernel axis once here.

fn transform_conv(
    shape: &[u32],
    vals: Vec<f32>,
    kernel: usize,
    name: &str,
) -> Result<Vec<f32>, String> {
    let n_ch = vals.len() / kernel;
    if vals.len() != n_ch * kernel {
        return Err(format!("inkling2: {name} length mismatch"));
    }
    let mut out = vec![0.0f32; vals.len()];
    if shape.len() == 3 {
        // [channels, 1, kernel] -> [kernel, channels], no flip.
        if shape[0] as usize != n_ch || shape[2] as usize != kernel {
            return Err(format!(
                "inkling2: {name} shape {shape:?} vs kernel {kernel}"
            ));
        }
        for c in 0..n_ch {
            for k in 0..kernel {
                out[k * n_ch + c] = vals[c * kernel + k];
            }
        }
    } else if shape.len() == 2 && shape[0] as usize == kernel {
        // static_w [kernel, channels]: flip the kernel axis once.
        if shape[1] as usize != n_ch {
            return Err(format!(
                "inkling2: {name} shape {shape:?} vs kernel {kernel}"
            ));
        }
        for k in 0..kernel {
            for c in 0..n_ch {
                out[k * n_ch + c] = vals[(kernel - 1 - k) * n_ch + c];
            }
        }
    } else {
        return Err(format!("inkling2: {name} unexpected conv shape {shape:?}"));
    }
    Ok(out)
}

// ── Transactional owner registry ──────────────────────────────────────────

enum PendingOwner {
    Tensor(GpuTensor),
    Weight(WeightTensor),
}

/// Mid-load failure frees everything already allocated (cohere2moe pattern).
struct LoadTx {
    gpu: *mut Gpu,
    owners: Vec<Option<PendingOwner>>,
    committed: bool,
}

impl LoadTx {
    fn new(gpu: &mut Gpu) -> Self {
        Self {
            gpu,
            owners: Vec::new(),
            committed: false,
        }
    }

    fn hold_tensor(&mut self, tensor: GpuTensor) -> usize {
        self.owners.push(Some(PendingOwner::Tensor(tensor)));
        self.owners.len() - 1
    }

    fn hold_weight(&mut self, weight: WeightTensor) -> usize {
        self.owners.push(Some(PendingOwner::Weight(weight)));
        self.owners.len() - 1
    }

    fn take_tensor(&mut self, slot: usize) -> Result<GpuTensor, String> {
        match self.owners.get_mut(slot).and_then(Option::take) {
            Some(PendingOwner::Tensor(t)) => Ok(t),
            _ => Err(format!("inkling2: load slot {slot} is not a tensor")),
        }
    }

    fn take_weight(&mut self, slot: usize) -> Result<WeightTensor, String> {
        match self.owners.get_mut(slot).and_then(Option::take) {
            Some(PendingOwner::Weight(w)) => Ok(w),
            _ => Err(format!("inkling2: load slot {slot} is not a weight")),
        }
    }

    /// Mutable access to a still-pending weight (typed-XTS sidecar attach).
    fn weight_mut(&mut self, slot: usize) -> Result<&mut WeightTensor, String> {
        match self.owners.get_mut(slot) {
            Some(Some(PendingOwner::Weight(w))) => Ok(w),
            _ => Err(format!(
                "inkling2: load slot {slot} is not a pending weight"
            )),
        }
    }

    fn commit(&mut self) {
        self.committed = true;
        self.owners.clear();
    }
}

impl Drop for LoadTx {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let gpu = unsafe { &mut *self.gpu };
        let parked_before = gpu.pool_parked_bytes();
        for owner in self.owners.drain(..).rev().flatten() {
            match owner {
                PendingOwner::Tensor(t) => {
                    let _ = gpu.free_tensor(t);
                }
                PendingOwner::Weight(w) => w.free_all(gpu),
            }
        }
        // The quantized weight uploads (`Gpu::upload_raw`) are direct
        // `hipMalloc`s that never reclaim the pool (the F32 keeps go through
        // `alloc_tensor`, which does). A load whose weights are not
        // slab-packed (allocation registry on, `HIPFIRE_WEIGHT_SLAB=off`, a
        // plan tape) owns each tensor as its own allocation, and
        // `free_tensor` parks every one of at most `MAX_PARKED_BYTES` in the
        // pool instead of returning it to HIP: a rolled-back load (a refused
        // KV admission, a failed prefill floor) would leave all of its
        // weights parked, and an in-process retry then could not allocate its
        // own weights beside them (gfx1100 lab arm: 19,069 MiB parked, the
        // retry's `hipMalloc` failed in layer 6). A packed load's slab views
        // are released by the scope close that follows this drop. Return what
        // the rollback parked to HIP now.
        if gpu.pool_parked_bytes() > parked_before {
            gpu.drain_pool();
        }
    }
}

// ── Bundle types ──────────────────────────────────────────────────────────

/// One loop controller triple: `down [rank, 2*n_embd]`, `gain`/`forget`
/// `[n_embd, rank]`, verbatim HFQ layout (matches `oracle::control`). Every
/// tensor is the compact F16 backing: the on-disk halves, one buffer each, widened
/// in register by every consumer (there is no F32 copy).
pub struct Inkling2Controller {
    pub down: GpuTensor,
    pub gain: GpuTensor,
    pub forget: GpuTensor,
}

impl Inkling2Controller {
    fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.down);
        let _ = gpu.free_tensor(self.gain);
        let _ = gpu.free_tensor(self.forget);
    }
}

pub struct Inkling2Expert {
    pub gate_up: WeightTensor, // [2*inter, n_embd], original qt
    pub down: WeightTensor,    // [n_embd, 1280] MQ4G256V2 (repacked)
}

impl Inkling2Expert {
    fn free_gpu(self, gpu: &mut Gpu) {
        self.gate_up.free_all(gpu);
        self.down.free_all(gpu);
    }
}

/// Typed-layout (`qt44-padded-awq-v1`) decode tables of one physical layer,
/// built ONCE at load and owned by the layer (freed with it, on unload and on
/// a failed load). Legacy layers carry `None`.
///
/// The per-expert F32 AWQ vectors live packed in two row-major tensors
/// (`gu_awq` `[n_experts, n_embd]`, `down_awq` `[n_experts, down_k_physical]`,
/// the down tail exactly 1.0); the pointer tables are `n_experts` `u64`s of raw
/// device addresses, in the form the indexed launchers expect.
pub struct Inkling2XtsLayer {
    /// Wire dtype of every expert's gate_up buffer of this layer: `MQ4G256V2` (qt44) or
    /// `MQ3G256V2` (qt49 symmetric, a listed [`crate::config::Qt49Units`] unit). One per
    /// (layer, site): all 128 experts share it. The down buffers are `MQ4G256V2` always.
    pub gu_dtype: DType,
    pub gu_awq: GpuTensor,
    pub down_awq: GpuTensor,
    /// entry e -> expert e's `[2*inter, n_embd]` qt44 gate_up buffer.
    pub gu_ptrs: GpuTensor,
    /// entry e -> expert e's `[n_embd, down_k_physical]` qt44 down buffer.
    pub down_ptrs: GpuTensor,
    /// entry e -> row e of `gu_awq` (`F32[n_embd]`).
    pub gu_awq_ptrs: GpuTensor,
    /// entry e -> row e of `down_awq` (`F32[down_k_physical]`).
    pub down_awq_ptrs: GpuTensor,
}

impl Inkling2XtsLayer {
    fn free_gpu(self, gpu: &mut Gpu) {
        for t in [
            self.gu_awq,
            self.down_awq,
            self.gu_ptrs,
            self.down_ptrs,
            self.gu_awq_ptrs,
            self.down_awq_ptrs,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

pub struct Inkling2GpuLayer {
    pub wq: WeightTensor,
    pub wk: WeightTensor,
    pub wv: WeightTensor,
    pub wr: WeightTensor,
    pub wgate: WeightTensor,
    pub wo: WeightTensor,
    pub sink: GpuTensor,                 // [n_head, n_embd] F32
    pub rel_table: GpuTensor,            // [n_rel, n_extent] F32
    pub q_clip: GpuTensor,               // [n_head, head_dim] F32
    pub rel_clip: GpuTensor,             // [n_head, n_rel] F32
    pub attn_norm: Option<GpuTensor>,    // SWA layers only
    pub q_input_norm: Option<GpuTensor>, // full layers only
    pub k_input_norm: Option<GpuTensor>,
    pub v_input_norm: Option<GpuTensor>,
    pub mlp_norm: GpuTensor,
    /// `[kernel, channels]` F32, row 0 = oldest tap (see module docs).
    pub k_conv: GpuTensor,
    pub v_conv: GpuTensor,
    pub k_proj: Option<GpuTensor>, // full layers only, verbatim shape
    pub v_proj: Option<GpuTensor>,
    pub attn_post_conv: GpuTensor, // [kernel, n_embd] F32
    pub mlp_post_conv: GpuTensor,
    /// Loop controllers; `Some` on core layers only (6..18 carry them).
    pub controllers: Option<[Inkling2Controller; 4]>,
    /// `attn_queries.{phys-1}`; `None` on layer 0 (no query feeds it).
    pub attn_query: Option<GpuTensor>,
    pub mlp_query: GpuTensor,
    pub router: WeightTensor,           // [n_experts, n_embd]
    pub router_bias: Option<GpuTensor>, // [n_experts] F32
    pub experts: Vec<Inkling2Expert>,   // n_experts
    /// `Some` iff the file is the typed XTS layout; see [`Inkling2XtsLayer`].
    pub xts: Option<Inkling2XtsLayer>,
    /// Typed layout: `wq`, `wr` and `wgate` (which share their input) carry
    /// byte-identical AWQ sidecars, so one AWQ+FWHT producer serves all three.
    pub qrg_awq_shared: bool,
}

impl Inkling2GpuLayer {
    fn free_gpu(self, gpu: &mut Gpu) {
        self.wq.free_all(gpu);
        self.wk.free_all(gpu);
        self.wv.free_all(gpu);
        self.wr.free_all(gpu);
        self.wgate.free_all(gpu);
        self.wo.free_all(gpu);
        let _ = gpu.free_tensor(self.sink);
        let _ = gpu.free_tensor(self.rel_table);
        let _ = gpu.free_tensor(self.q_clip);
        let _ = gpu.free_tensor(self.rel_clip);
        if let Some(t) = self.attn_norm {
            let _ = gpu.free_tensor(t);
        }
        for t in [self.q_input_norm, self.k_input_norm, self.v_input_norm] {
            if let Some(t) = t {
                let _ = gpu.free_tensor(t);
            }
        }
        let _ = gpu.free_tensor(self.mlp_norm);
        let _ = gpu.free_tensor(self.k_conv);
        let _ = gpu.free_tensor(self.v_conv);
        if let Some(t) = self.k_proj {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = self.v_proj {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.attn_post_conv);
        let _ = gpu.free_tensor(self.mlp_post_conv);
        if let Some(cs) = self.controllers {
            for c in cs {
                c.free_gpu(gpu);
            }
        }
        if let Some(t) = self.attn_query {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.mlp_query);
        self.router.free_all(gpu);
        if let Some(t) = self.router_bias {
            let _ = gpu.free_tensor(t);
        }
        for e in self.experts {
            e.free_gpu(gpu);
        }
        if let Some(x) = self.xts {
            x.free_gpu(gpu);
        }
    }
}

/// Packed `embed.weight` retained on the host (row-lookup side is HOST):
/// 246 MB qt44, never widened to F32 (1.85 GiB would blow the weight budget).
pub struct EmbedPacked {
    pub quant_type: u8,
    pub rows: usize,
    pub cols: usize,
    pub bytes: Vec<u8>,
}

impl EmbedPacked {
    /// Packed bytes of one qt44 row: `cols / 256` groups of 136 bytes.
    fn packed_row(&self, token: u32) -> Result<&[u8], String> {
        if self.quant_type != 44 {
            return Err(format!(
                "inkling2: embed row decode expects qt44, got qt={}",
                self.quant_type
            ));
        }
        let row = token as usize;
        if row >= self.rows {
            return Err(format!(
                "inkling2: token {row} out of embed range {}",
                self.rows
            ));
        }
        // K = 2304 = 9 x 256 groups, rows are group-aligned.
        let stride = self.cols / 256 * 136;
        let off = row * stride;
        self.bytes
            .get(off..off + stride)
            .ok_or_else(|| "inkling2: embed packed bytes truncated".to_string())
    }

    /// Decode one row to 2304 F32 on demand (~9 KB of device traffic later).
    pub fn row_f32(&self, token: u32) -> Result<Vec<f32>, String> {
        Ok(hipfire_runtime::weight_backend::dequantize_weight_to_f32(
            self.quant_type,
            self.packed_row(token)?,
            self.cols,
        ))
    }

    /// Packed rows of `tokens`, back to back into `out` (cleared first): the
    /// staging bytes [`rdna_compute::Gpu::inkling2_embed_qt44_rows`] decodes on
    /// the device, bitwise [`Self::row_f32`] per row. No host decode.
    pub fn gather_rows(&self, tokens: &[u32], out: &mut Vec<u8>) -> Result<(), String> {
        out.clear();
        out.reserve(tokens.len() * self.cols / 256 * 136);
        for &t in tokens {
            out.extend_from_slice(self.packed_row(t)?);
        }
        Ok(())
    }

    /// Packed bytes of one qt44 row (`cols / 256` groups of 136 bytes).
    pub fn row_bytes(&self) -> usize {
        self.cols / 256 * 136
    }

    /// The host-only refusals of [`Self::copy_row`] (wrong quant type, token
    /// out of range), so a caller can tell them from a failed device stage.
    pub fn check_token(&self, token: u32) -> Result<(), String> {
        self.packed_row(token).map(|_| ())
    }

    /// Copy one token's packed row into `dst` (exactly [`Self::row_bytes`]
    /// long): the decode step's staged embedding record, no allocation.
    pub fn copy_row(&self, token: u32, dst: &mut [u8]) -> Result<(), String> {
        let src = self.packed_row(token)?;
        if dst.len() != src.len() {
            return Err(format!(
                "inkling2: embed row dst {} != {} bytes",
                dst.len(),
                src.len()
            ));
        }
        dst.copy_from_slice(src);
        Ok(())
    }
}

/// Exact VRAM census of one load: every byte below was uploaded by name.
pub struct VramSummary {
    pub weight_bytes: u64,
    pub weight_tensors: usize,
    pub kv_bytes: u64,
    /// The load's KV codec ([`Inkling2KvCodec`]).
    pub kv_codec: Inkling2KvCodec,
    pub conv_bytes: u64,
    pub down_pad_extra_bytes: u64,
    pub max_seq: usize,
    pub full_visits: usize,
    pub swa_visits: usize,
    /// Persistent blocked-prefill scratch ([`crate::gpu_prefill::PrefillScratch`])
    /// and the block rows it is sized for (0 / 0 when the load has none).
    pub prefill_scratch_bytes: u64,
    pub prefill_block_rows: usize,
    /// The rung choice behind `prefill_block_rows` (`None` without the
    /// blocked prefill): its pooled working set (reserved, allocated by the
    /// first prefill, not counted in [`Self::total_bytes`]) and the free VRAM
    /// it was chosen against.
    pub prefill_plan: Option<crate::gpu_prefill::PrefillBlockPlan>,
}

impl VramSummary {
    fn gib(b: u64) -> f64 {
        b as f64 / (1u64 << 30) as f64
    }

    /// Bytes resident after the load (what the measured load delta sees).
    pub fn total_bytes(&self) -> u64 {
        self.weight_bytes
            + self.kv_bytes
            + self.conv_bytes
            + self.prefill_scratch_bytes
            + VRAM_SLACK_BYTES
    }

    pub fn text(&self) -> String {
        let plan = match &self.prefill_plan {
            Some(p) => format!(
                "; + prefill working set {:.3} GiB at the first prefill (rung {} of {:?}, chosen against {} free)",
                Self::gib(p.working_set_bytes),
                p.rows,
                crate::gpu_prefill::PREFILL_BLOCK_RUNGS,
                p.budget_bytes
                    .map_or("unknown".to_string(), |b| format!("{:.3} GiB", Self::gib(b))),
            ),
            None => String::new(),
        };
        format!(
            "inkling2 gpu load summary: weights {:.3} GiB ({} tensors, incl. down_proj pad +{:.3} GiB), \
             KV{kv_tag} {:.3} GiB ({} full + {} SWA visits, max_seq {}), conv {:.4} GiB, \
             prefill scratch {:.3} GiB ({} rows), slack {:.3} GiB -> \
             total {:.3} GiB (fits 24 GiB: {}){plan}",
            Self::gib(self.weight_bytes),
            self.weight_tensors,
            Self::gib(self.down_pad_extra_bytes),
            Self::gib(self.kv_bytes),
            self.full_visits,
            self.swa_visits,
            self.max_seq,
            Self::gib(self.conv_bytes),
            Self::gib(self.prefill_scratch_bytes),
            self.prefill_block_rows,
            Self::gib(VRAM_SLACK_BYTES),
            Self::gib(self.total_bytes()),
            if self.total_bytes() < (24u64 << 30) {
                "yes"
            } else {
                "NO"
            },
            kv_tag = if self.kv_codec.is_q8() { " q8" } else { "" },
        )
    }
}

/// Whether one Qwen-class activation-quantized route is usable by a typed-XTS
/// load, as resolved from the existing config/flag readers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XtsRouteState {
    /// Capability holds (flags, device, symmetric verdict).
    Admitted,
    /// Capability does not hold and nothing forced it: informational.
    NotAdmitted(String),
    /// The user explicitly forced the route and it cannot run.
    Refused(String),
}

impl XtsRouteState {
    pub fn is_admitted(&self) -> bool {
        matches!(self, Self::Admitted)
    }
}

/// Raw knob/device facts [`resolve_xts_routes`] decides from (pure data so the
/// resolution is CPU-testable). Every value comes from the existing readers:
/// `FeatureFlags` (`kernel.iu4_prefill` / `HIPFIRE_IU4_PREFILL`,
/// `HIPFIRE_A8_PREFILL` / `kernel.gfx11_a8_prefill`, `HIPFIRE_QWEN4_MOE_EP_A8`),
/// `Gpu::moe_sym_iu4_requested` and `hipfire_config::developer_typed_bool`
/// (`developer.moe_sym_iu4` / `HIPFIRE_MOE_SYM_IU4`), `Gpu::qwen4_moe_down_a8_requested`.
#[derive(Clone, Debug)]
pub struct XtsRouteInputs {
    pub arch: String,
    /// `kernel.iu4_prefill` as set (`None` = unset).
    pub iu4_prefill_flag: Option<bool>,
    /// `FeatureFlags::iu4_prefill_enabled`: on unless killed, on an arch with an IU4 consumer.
    pub iu4_prefill_enabled: bool,
    /// `developer.moe_sym_iu4` as set (`None` = unset).
    pub moe_sym_iu4_flag: Option<bool>,
    /// `Gpu::moe_sym_iu4_requested`: not killed and the device has the symmetric IU4 MoE objects.
    pub moe_sym_iu4_requested: bool,
    /// `FeatureFlags::a8_prefill_enabled` (opt-in, arch scoped).
    pub a8_prefill_enabled: bool,
    /// Either raw A8 opt-in set (`a8_prefill` / `gfx11_a8_prefill`).
    pub a8_prefill_forced: bool,
    /// `Gpu::qwen4_moe_down_a8_requested`.
    pub qwen4_down_a8_requested: bool,
    /// `HIPFIRE_QWEN4_MOE_EP_A8`.
    pub qwen4_ep_a8: Option<bool>,
    /// `kernel.gfx12_mq4v2_fp8_resid` (`HIPFIRE_GFX12_MQ4V2_FP8_RESID`): the
    /// `kernel.iu4_prefill=false` dense arm is FP8 when on, F16 when off.
    pub fp8_resid: bool,
    /// [`crate::gpu_prefill::blocked_prefill_arch`]: the device the blocked prefill's kernels exist for.
    pub blocked_prefill_device: bool,
}

/// Blocked-prefill activation tiers from the existing Qwen knobs. An explicitly
/// set knob keeps its Qwen meaning: the A8 opt-in (`HIPFIRE_A8_PREFILL`) runs A8
/// dense and experts; `kernel.iu4_prefill=true` runs A4 dense and, unless
/// `developer.moe_sym_iu4=false`, A4 experts; `kernel.iu4_prefill=false` runs
/// the FP8 residual dense arm (F16 with `HIPFIRE_GFX12_MQ4V2_FP8_RESID=0`) and
/// the weight-only experts; `developer.moe_sym_iu4` alone sets the experts.
/// Unset knobs take `defaults`, the evidence-chosen Inkling routes. `None`
/// when the blocked prefill does not run on this load (not gfx1201); a tier
/// whose symmetric-weight capability does not hold resolves to F16.
pub fn resolve_prefill_routes(
    dense_all: bool,
    experts_all: bool,
    f: &XtsRouteInputs,
    defaults: crate::gpu_prefill::PrefillRoutes,
) -> Option<crate::gpu_prefill::PrefillRoutes> {
    use hipfire_dispatch::pipeline::PrefillActTier as T;
    if !f.blocked_prefill_device {
        return None;
    }
    let gfx11 = matches!(f.arch.as_str(), "gfx1100" | "gfx1151");
    let mut dense = defaults.dense;
    let mut experts = defaults.experts;
    if f.a8_prefill_forced {
        dense = T::A8;
        experts = T::A8;
    } else {
        match f.iu4_prefill_flag {
            Some(true) => {
                dense = T::A4;
                // gfx11 has no generic grouped W4A4: `kernel.iu4_prefill=true` is
                // dense A4 plus the W4A8 / F16 experts the defaults chose.
                if !gfx11 {
                    experts = T::A4;
                }
            }
            Some(false) => {
                dense = if f.fp8_resid && !gfx11 {
                    T::Fp8
                } else {
                    T::F16
                };
                experts = T::F16;
            }
            None => {}
        }
        match f.moe_sym_iu4_flag {
            // `HIPFIRE_MOE_SYM_IU4=1` asks for grouped A4: refused by name on
            // gfx11 ([`resolve_xts_routes`]), the experts keep their tier.
            Some(true) if gfx11 => {}
            Some(true) if f.iu4_prefill_flag != Some(false) => experts = T::A4,
            Some(false) if experts == T::A4 => experts = T::F16,
            _ => {}
        }
    }
    if !dense_all {
        dense = T::F16;
    }
    if !experts_all {
        experts = T::F16;
    }
    Some(crate::gpu_prefill::PrefillRoutes { dense, experts })
}

/// Route-capability record of a typed-XTS load, exposed on
/// [`Inkling2GpuWeights::xts_route_capability`]. The scalar decode executes
/// none of the activation routes; the blocked prefill
/// ([`crate::gpu_prefill::forward_prefill_gpu`]) executes [`Self::prefill`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XtsRouteCapability {
    pub n_layers: usize,
    /// Layers whose attention qt44 halves are all symmetric.
    pub dense_symmetric_layers: usize,
    /// Layers whose routed-expert qt44 halves are all symmetric.
    pub expert_symmetric_layers: usize,
    /// Layers symmetric in both (24/24 expected).
    pub symmetric_layers: usize,
    /// The standalone unembed is symmetric.
    pub unembed_symmetric: bool,
    pub awq_sidecars: usize,
    pub down_k_logical: usize,
    pub down_k_physical: usize,
    /// `kernel.iu4_prefill` W4A4 dense/expert prefill.
    pub iu4_prefill: XtsRouteState,
    /// `developer.moe_sym_iu4` symmetric IU4 grouped routed-expert prefill.
    pub moe_sym_iu4: XtsRouteState,
    /// A8 expert route family (`HIPFIRE_A8_PREFILL`, `kernel.gfx11_a8_prefill`,
    /// `HIPFIRE_QWEN4_MOE_DOWN_A8`, `HIPFIRE_QWEN4_MOE_EP_A8`).
    pub moe_a8: XtsRouteState,
    /// Activation tiers the blocked prefill executes (`None`: no blocked prefill
    /// on this device, the prompt runs the scalar loop).
    pub prefill: Option<crate::gpu_prefill::PrefillRoutes>,
}

impl XtsRouteCapability {
    /// The one load line (stderr). Routes are listed as admitted by capability;
    /// an explicitly forced route that cannot run is reported as refused.
    pub fn load_line(&self) -> String {
        let routes = [
            ("iu4_prefill", &self.iu4_prefill),
            ("moe_sym_iu4", &self.moe_sym_iu4),
            ("moe_a8", &self.moe_a8),
        ];
        let admitted: Vec<&str> = routes
            .iter()
            .filter(|(_, s)| s.is_admitted())
            .map(|(n, _)| *n)
            .collect();
        let refused: Vec<String> = routes
            .iter()
            .filter_map(|(n, s)| match s {
                XtsRouteState::Refused(why) => Some(format!("{n} ({why})")),
                _ => None,
            })
            .collect();
        let executing = match &self.prefill {
            Some(r) => format!(
                "blocked prefill dense={:?} experts={:?}, scalar decode",
                r.dense, r.experts
            ),
            None => "scalar prefill + decode (no blocked prefill on this device)".to_string(),
        };
        format!(
            "inkling2 xts: symmetric {}/{} layers (dense+experts), awq {} sidecars; \
             routes admitted by capability: {}; {}executing: {executing}",
            self.symmetric_layers,
            self.n_layers,
            self.awq_sidecars,
            if admitted.is_empty() {
                "none".to_string()
            } else {
                admitted.join(", ")
            },
            if refused.is_empty() {
                String::new()
            } else {
                format!("refused (forced, cannot run): {}; ", refused.join(", "))
            },
        )
    }
}

/// Pure route resolution behind [`XtsRouteCapability`]. `dense_all` / `experts_all`:
/// every layer's dense / routed-expert qt44 halves verified symmetric.
/// `moe_geometry_ok`: top-k <= 8, hidden % 256 == 0 and intermediate % 128 == 0.
pub fn resolve_xts_routes(
    dense_all: bool,
    experts_all: bool,
    moe_geometry_ok: bool,
    f: &XtsRouteInputs,
) -> (XtsRouteState, XtsRouteState, XtsRouteState) {
    let pick = |capable: bool, forced: bool, why: String| {
        if capable {
            XtsRouteState::Admitted
        } else if forced {
            XtsRouteState::Refused(why)
        } else {
            XtsRouteState::NotAdmitted(why)
        }
    };
    let sym_all = dense_all && experts_all;
    let iu4 = pick(
        sym_all && f.iu4_prefill_enabled,
        f.iu4_prefill_flag == Some(true),
        if !sym_all {
            "not every layer's dense+expert qt44 is symmetric".to_string()
        } else if f.iu4_prefill_flag == Some(false) {
            "kernel.iu4_prefill=false".to_string()
        } else {
            format!("no W4A4 consumer on {}", f.arch)
        },
    );
    let gfx11 = matches!(f.arch.as_str(), "gfx1100" | "gfx1151");
    let moe_sym = pick(
        experts_all && f.moe_sym_iu4_requested && moe_geometry_ok && !gfx11,
        f.moe_sym_iu4_flag == Some(true),
        if gfx11 {
            format!(
                "HIPFIRE_MOE_SYM_IU4: grouped W4A4 experts have no {} kernel (experts run W4A8 or F16)",
                f.arch
            )
        } else if !experts_all {
            "routed experts not verified symmetric".to_string()
        } else if f.moe_sym_iu4_flag == Some(false) || f.iu4_prefill_flag == Some(false) {
            "killed by HIPFIRE_MOE_SYM_IU4=0 / HIPFIRE_IU4_PREFILL=0".to_string()
        } else if !f.moe_sym_iu4_requested {
            format!("{} lacks the symmetric IU4 MoE objects", f.arch)
        } else {
            "expert geometry outside top-k<=8, hidden%256==0, intermediate%128==0".to_string()
        },
    );
    let qwen4_forced = f.qwen4_down_a8_requested || f.qwen4_ep_a8 == Some(true);
    let a8 = pick(
        experts_all && f.a8_prefill_enabled,
        f.a8_prefill_forced || qwen4_forced,
        if !experts_all {
            "routed experts not verified symmetric".to_string()
        } else if f.a8_prefill_forced {
            format!("A8 prefill opt-in set but {} has no A8 consumer", f.arch)
        } else if qwen4_forced {
            "Qwen4 expert-parallel A8 knobs have no Inkling consumer".to_string()
        } else {
            "A8 prefill is opt-in (HIPFIRE_A8_PREFILL / kernel.gfx11_a8_prefill)".to_string()
        },
    );
    (iu4, moe_sym, a8)
}

/// Build the route-capability record of a certified XTS load from the device's
/// existing flag readers.
fn xts_route_capability(
    cert: &crate::weights::XtsCertificate,
    cfg: &Inkling2Config,
    gpu: &Gpu,
) -> XtsRouteCapability {
    let inputs = XtsRouteInputs {
        arch: gpu.arch.clone(),
        iu4_prefill_flag: gpu.flags.iu4_prefill,
        iu4_prefill_enabled: gpu.flags.iu4_prefill_enabled(),
        moe_sym_iu4_flag: hipfire_config::developer_typed_bool("HIPFIRE_MOE_SYM_IU4"),
        moe_sym_iu4_requested: gpu.moe_sym_iu4_requested(),
        a8_prefill_enabled: gpu.flags.a8_prefill_enabled(),
        a8_prefill_forced: gpu.flags.a8_prefill_enabled(),
        qwen4_down_a8_requested: gpu.qwen4_moe_down_a8_requested(),
        qwen4_ep_a8: gpu.flags.qwen4_moe_ep_a8,
        fp8_resid: gpu.flags.gfx12_mq4v2_fp8_resid,
        blocked_prefill_device: crate::gpu_prefill::blocked_prefill_arch(&gpu.arch_caps),
    };
    let dense = cert.layers.iter().filter(|l| l.dense_symmetric).count();
    let experts = cert.layers.iter().filter(|l| l.experts_symmetric).count();
    let n = cert.layers.len();
    let geometry_ok = cfg.n_expert_used <= 8 && cfg.n_embd % 256 == 0 && cfg.inter % 128 == 0;
    let (iu4_prefill, moe_sym_iu4, moe_a8) =
        resolve_xts_routes(dense == n, experts == n, geometry_ok, &inputs);
    XtsRouteCapability {
        n_layers: n,
        dense_symmetric_layers: dense,
        expert_symmetric_layers: experts,
        symmetric_layers: cert.symmetric_layers(),
        unembed_symmetric: cert.unembed_symmetric,
        awq_sidecars: cert.awq_sidecars,
        down_k_logical: cert.down_k_logical,
        down_k_physical: cert.down_k_physical,
        iu4_prefill,
        moe_sym_iu4,
        moe_a8,
        prefill: resolve_prefill_routes(
            dense == n,
            experts == n && geometry_ok,
            &inputs,
            crate::gpu_prefill::prefill_routes_default(&inputs.arch),
        ),
    }
}

/// Whether a load that carries qt49 (`MQ3G256V2`) gate_up experts has a route that can run them:
/// the blocked body's grouped W3A8 core (prefill, and decode through the one-row twin) only.
/// Not product routes for this artifact, and refused here by name: the scalar prefill + decode loop
/// (its expanded `xts_expert_stage` has no qt49 GEMV), the row-exact oracle mode (expanded indexed
/// chain), and the grouped A4 / FP8 / F16 expert tiers (no qt49 kernel; gfx1201-only or weight-only
/// cores outside the A8 product tier). Pure.
pub fn qt49_routes_admitted(caps: &XtsRouteCapability) -> Result<(), String> {
    match caps.prefill {
        None => Err(
            "inkling2: qt49 gate_up experts need the blocked A8 expert route, but this device/load has \
             no blocked prefill (the scalar loop's expanded expert stage has no qt49 kernel)"
                .to_string(),
        ),
        Some(r) if r.experts != hipfire_dispatch::pipeline::PrefillActTier::A8 => Err(format!(
            "inkling2: qt49 gate_up experts run only the grouped W3A8 core, but the expert tier resolved to \
             {:?} (the grouped A4 / FP8 / F16 cores have no qt49 kernel; leave the \
             HIPFIRE_IU4_PREFILL / HIPFIRE_MOE_SYM_IU4 knobs at their defaults)",
            r.experts
        )),
        Some(_) => Ok(()),
    }
}

impl Inkling2GpuWeights {
    /// The typed-XTS route-capability record, `None` for the legacy layout.
    pub fn xts_route_capability(&self) -> Option<&XtsRouteCapability> {
        self.xts_routes.as_ref()
    }
}

pub struct Inkling2GpuWeights {
    pub layers: Vec<Inkling2GpuLayer>,
    pub unembed: WeightTensor,
    pub norm: GpuTensor,
    pub embed_norm: GpuTensor,
    pub output_query: GpuTensor,
    /// 12 per-core-layer `[4, n_embd]` F32 tensors, rows `[Q, K, V, FFN]`
    /// (packed at load from the two cross-pass globals via
    /// `forward::pack_message_queries`).
    pub cross_pass: Vec<GpuTensor>,
    pub embed_packed: EmbedPacked,
    pub summary: VramSummary,
    /// Route-capability record of a typed-XTS load (`None` for the legacy layout).
    pub xts_routes: Option<XtsRouteCapability>,
    /// Every routed expert of every layer is qt52-Lloyd with its codebook
    /// sidecar (host-certified by `weights.mq4l`); the blocked prefill's
    /// Lloyd grouped tiers key on this, never on dtypes alone.
    pub mq4l_experts: bool,
    /// `Some(previous)` when this typed-XTS load set the device flag
    /// `Gpu::mq4v2_symmetric` (after certifying every qt44 attention / expert /
    /// unembed header); `free_gpu` restores it. `None` for the legacy layout,
    /// which never touches the flag.
    pub mq4v2_symmetric_prev: Option<bool>,
}

impl Inkling2GpuWeights {
    pub fn free_gpu(self, gpu: &mut Gpu) {
        for layer in self.layers {
            layer.free_gpu(gpu);
        }
        self.unembed.free_all(gpu);
        let _ = gpu.free_tensor(self.norm);
        let _ = gpu.free_tensor(self.embed_norm);
        let _ = gpu.free_tensor(self.output_query);
        for t in self.cross_pass {
            let _ = gpu.free_tensor(t);
        }
        if let Some(prev) = self.mq4v2_symmetric_prev {
            gpu.mq4v2_symmetric = prev;
        }
        drop(self.embed_packed);
    }
}

/// Whether a load's decode state may take another step.
///
/// Latched on [`Inkling2GpuState`]. Every decode entry point checks it before
/// its first effect. A step that fails after its input was staged leaves the
/// KV, conv and logits of that position partly written in place, and the host
/// cursors say nothing about it, so no second step may run on the same prefix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodeHealth {
    /// Steps may run.
    #[default]
    Usable,
    /// A step failed after stage and the device was joined. Only a successful
    /// [`Inkling2GpuState::reset_session_state`] clears it.
    NeedsReset,
    /// Retirement of device work could not be proven (a join or a release
    /// failed, or the PM4 executor lost its proof). Nothing may touch the
    /// device state again: no step, no reset, no rollback sync. Terminal.
    Quarantined,
}

/// The typed refusal of a decode entry point whose state is not
/// [`DecodeHealth::Usable`]. Converts to the `String` error of the decode APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeHealthError {
    pub health: DecodeHealth,
    /// The first failure that latched the state.
    pub reason: String,
}

impl std::fmt::Display for DecodeHealthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.health {
            DecodeHealth::Usable => write!(f, "inkling2 decode: state usable"),
            DecodeHealth::NeedsReset => write!(
                f,
                "inkling2 decode: a step failed after its input was staged; the state needs a session reset before any further step ({})",
                self.reason
            ),
            DecodeHealth::Quarantined => write!(
                f,
                "inkling2 decode: the retained PM4 route lost retirement proof; this load is quarantined and must be reloaded ({})",
                self.reason
            ),
        }
    }
}

impl std::error::Error for DecodeHealthError {}

impl From<DecodeHealthError> for String {
    fn from(e: DecodeHealthError) -> String {
        e.to_string()
    }
}

/// The latch behind [`DecodeHealth`]: the transitions are pure so the CPU
/// tests exercise exactly what the entry points run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodeHealthLatch {
    health: DecodeHealth,
    reason: Option<String>,
}

impl DecodeHealthLatch {
    pub fn health(&self) -> DecodeHealth {
        self.health
    }

    /// `Ok` only while [`DecodeHealth::Usable`].
    pub fn check(&self) -> Result<(), DecodeHealthError> {
        match self.health {
            DecodeHealth::Usable => Ok(()),
            health => Err(DecodeHealthError {
                health,
                reason: self.reason.clone().unwrap_or_default(),
            }),
        }
    }

    /// Usable -> NeedsReset. Never weakens Quarantined; keeps the first reason.
    pub fn needs_reset(&mut self, reason: impl Into<String>) {
        if self.health == DecodeHealth::Usable {
            self.health = DecodeHealth::NeedsReset;
            self.reason = Some(reason.into());
        }
    }

    /// Any -> Quarantined (terminal). Keeps the first reason.
    pub fn quarantine(&mut self, reason: impl Into<String>) {
        if self.health != DecodeHealth::Quarantined {
            self.health = DecodeHealth::Quarantined;
            self.reason = Some(reason.into());
        }
    }

    /// NeedsReset -> Usable. The ONE clearing site: called by
    /// [`Inkling2GpuState::reset_session_state`] after its fills are joined.
    /// Quarantined stays.
    fn cleared_by_reset(&mut self) {
        if self.health == DecodeHealth::NeedsReset {
            self.health = DecodeHealth::Usable;
            self.reason = None;
        }
    }
}

pub struct Inkling2GpuState {
    /// F16 codec: `[visit][kv_head]` K buffers, `[cap_rows, head_dim]` F16.
    /// Q8 codec: `[visit][0]` ONE Q8_0 byte plane of `cap_rows * 1088` B.
    /// Q4 codec: `[visit][kv_head]` raw planes of `cap_rows * kv_row_bytes` B.
    pub k_cache: Vec<Vec<GpuTensor>>,
    /// V buffers, shaped like [`Self::k_cache`].
    pub v_cache: Vec<Vec<GpuTensor>>,
    /// One unified `[kernel-1, 6656]` F32 conv state per visit (zeroed).
    pub conv: Vec<GpuTensor>,
    /// Rows already cached per visit (KV cursors).
    pub visit_cap: Vec<usize>,
    /// Row budget per visit (full visits: max_seq, SWA: min(max_seq, 1024)).
    pub visit_rows: Vec<usize>,
    /// True `key_pos` per physical KV row (host-side, zero VRAM). The slot
    /// index no longer implies position once an SWA ring wraps, so the
    /// relative-bias distance (`pos - key_pos`) is read from these tags.
    /// Full visits maintain them too (tag == slot there); SWA visits wrap.
    pub visit_pos_tags: Vec<Vec<u32>>,
    pub seq_pos: usize,
    pub max_seq: usize,
    pub kv_bytes: u64,
    /// The load's KV codec (never changes after the load).
    pub kv_codec: Inkling2KvCodec,
    pub conv_bytes: u64,
    /// Decode attention route: `false` = the scalar mode-specific kernel,
    /// `true` = a split-KV FA2 kernel (F16 `Gpu::inkling2_attn_decode_fa2`,
    /// or the Q4/fwht4 KT64 kernel on exact gfx1100 in the one-row path).
    /// Set by `Inkling2KvCodec::decode_fa2_admitted`; every other packed
    /// mode always uses scalar attention.
    pub attn_fa2: bool,
    /// FA2 partition scratch, `lse [MAX_SPLITS,24]` and `oacc [MAX_SPLITS,24,128]`
    /// F32 (~400 KB), allocated once per state so a visit does no HIP
    /// alloc/free for it. Visits run in order on one stream, so one pair is
    /// shared by all 48 visits.
    pub fa2_lse: GpuTensor,
    pub fa2_oacc: GpuTensor,
    /// Read-only full-attention τ table of this load: `[max_seq - log_floor]`
    /// F32, entry `i` = [`Inkling2Config::full_attention_tau`]`(log_floor + i)`.
    /// `None` when every position sits below the floor (no non-unit row;
    /// [`OwnedCapClass::AtOrBelowFloor`]). An exact-size allocation of its own,
    /// never a weight-slab view ([`upload_tau_table`]). Built once at load,
    /// never re-uploaded per step; recorded decode tapes bind its address
    /// (released before it).
    pub tau_table: Option<GpuTensor>,
    /// `log_floor` of [`Self::tau_table`].
    pub tau_floor: u32,
    /// Activation tier of each blocked-prefill GEMM site
    /// ([`crate::gpu_prefill::forward_prefill_gpu`]).
    pub prefill_routes: crate::gpu_prefill::PrefillRoutes,
    /// Persistent blocked-prefill scratch of this load (`None` without the
    /// blocked prefill): the per-visit buffers too big for the pool's parking
    /// limit at the block size, and the packed embed staging. Counted in
    /// [`VramSummary::prefill_scratch_bytes`].
    pub prefill_scratch: Option<crate::gpu_prefill::PrefillScratch>,
    /// The frozen decode step's dedicated M=1 arena
    /// ([`crate::decode_step::DecodeArena`]), created on demand by
    /// [`crate::decode_step::ensure_decode_arena`]; freed with the state.
    pub decode_arena: Option<crate::decode_step::DecodeArena>,
    /// The serving state of the one-row plain-AR decode (graph executor,
    /// counters; [`crate::decode_serve::forward_plain_ar_gpu`]), created on the
    /// first served step and released before the arena, KV and weights it names.
    pub decode_serve: Option<crate::decode_serve::DecodeServe>,
    /// A batched verify window ([`crate::spec_target::verify_window`]) holds
    /// this state: its rows, the committed prefix and the undo descriptor are
    /// owned by the open ticket, so every ordinary forward and every reset is
    /// refused until the ticket resolves.
    pub verify_open: bool,
    /// Whether this state may take another decode step ([`DecodeHealth`]).
    /// Private: it is latched by the decode executors and cleared only by
    /// [`Self::reset_session_state`].
    decode_health: DecodeHealthLatch,
    /// The exact batched verify window's journal arena
    /// ([`crate::spec_target::verify_window::VerifyWindow`]), allocated only
    /// when the explicit speculation route arms the n-gram copy lane
    /// ([`crate::spec_target::attach_copy_window`]) and freed with the state.
    /// A request's spec target moves it out for the request and back at its
    /// end.
    pub spec_window: Option<crate::spec_target::verify_window::VerifyWindow>,
    /// The engine-loop manifest of this state: per visit slot its KV rows and
    /// its conv history ([`crate::mesh_family`]).
    pub mesh_state: Vec<hipfire_runtime::weight_manifest::StateEntry>,
    /// The host logits row of the engine loop's epochs, reused per epoch.
    pub engine_logits: Vec<f32>,
    /// The engine loop's prompt snapshot cache ([`crate::session`]); `None`
    /// when the load attached none.
    pub session: Option<hipfire_runtime::session_cache::SessionDriver>,
    /// The engine loop's staged lanes ([`crate::lanes`]); `None` without.
    pub lanes: Option<crate::lanes::Inkling2Lanes>,
    /// The runtime half of the staged lanes ([`hipfire_runtime::lane_store`]):
    /// the lane table and the window lanes' drafters.
    pub lane_store: Option<hipfire_runtime::lane_store::LaneStore>,
    /// Lab fault seam ([`Self::lab_plant_eager_fault`]): `(pos, visit)`.
    #[cfg(any(test, feature = "lab"))]
    planted_eager_fault: Option<(usize, usize)>,
}

/// Device memory a load keeps free past its KV state: the blocked prefill's
/// floor rung ([`crate::gpu_prefill::PrefillBlockPlan::need_bytes`]: its
/// scratch, its pooled working set and the headroom for the decode arena,
/// replay and transients) plus [`INKLING2_STATE_SLACK_BYTES`]. Gfx11 loads
/// fail closed when the floor does not fit after the state, so an admitted
/// `max_seq` always leaves the floor room.
pub fn state_reserve_bytes(cfg: &Inkling2Config) -> u64 {
    let floor =
        crate::gpu_prefill::PREFILL_BLOCK_RUNGS[crate::gpu_prefill::PREFILL_BLOCK_RUNGS.len() - 1];
    crate::gpu_prefill::PrefillBlockPlan::need_bytes(cfg, floor) + INKLING2_STATE_SLACK_BYTES
}

/// The state's allocations [`kv_state_bytes`] does not count (FA2 split
/// scratch, allocator rounding of the small conv / ring tensors).
pub const INKLING2_STATE_SLACK_BYTES: u64 = 64 << 20;

/// HIP rounds a device allocation larger than [`DEVICE_ALLOC_SMALL`] up to a
/// multiple of this (measured: 128 full-visit KV planes of 69.3 MiB at max_seq
/// 283,881 on gfx1100 took 88 MiB more than their bytes).
const DEVICE_ALLOC_GRANULE: u64 = 2 << 20;

/// Allocations up to this size are packed by HIP's small-block allocator
/// (measured on gfx1201: 640 F16 SWA head planes of 256 KiB cost their bytes,
/// while 80 Q8 SWA planes of 1.06 MiB took about 2 MiB each).
const DEVICE_ALLOC_SMALL: u64 = 1 << 20;

/// Device bytes one allocation of `bytes` takes ([`DEVICE_ALLOC_GRANULE`]).
fn device_alloc_bytes(bytes: u64) -> u64 {
    if bytes > DEVICE_ALLOC_SMALL {
        bytes.next_multiple_of(DEVICE_ALLOC_GRANULE)
    } else {
        bytes
    }
}

/// The two shapes of the decode program a load builds, by KV capacity. Every other fact the capacity carries
/// (the plane extents, the τ table length, the ring row counts, the FA2 grid width) is a kernel argument or a
/// binding size, none of which the mixed-profile digest (`railgun::g4::mixed_profile_digest`) covers, so the
/// program digest of a bucket depends on the capacity through this class alone (census:
/// `receipts/g4mixed/capdigest`). The class is a pure function of `(max_seq, log_floor)` and is closed: every
/// `max_seq` of a load (`1..=INKLING2_NATIVE_CONTEXT`) has exactly one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OwnedCapClass {
    /// `max_seq <= log_floor`: no position has a non-unit τ, the load has no τ table, and the fused attention
    /// producers of the full visits take a null τ operand (no effect on it in the program).
    AtOrBelowFloor,
    /// `max_seq > log_floor`: the load has a τ table (an allocation of its own, [`upload_tau_table`]) that every
    /// full-attention producer reads: one more read-only resource and one more read effect on each of the 8
    /// full-attention nodes.
    AboveFloor,
}

impl OwnedCapClass {
    /// Stable name (the census and the inventory tool print it).
    pub const fn name(self) -> &'static str {
        match self {
            Self::AtOrBelowFloor => "at-or-below-floor",
            Self::AboveFloor => "above-floor",
        }
    }
}

/// The [`OwnedCapClass`] of a load of `max_seq` rows on a model whose τ floor is `log_floor`
/// ([`Inkling2Config::log_floor`]). The τ table exists exactly when this is [`OwnedCapClass::AboveFloor`].
pub const fn owned_cap_class(max_seq: usize, log_floor: usize) -> OwnedCapClass {
    if max_seq > log_floor {
        OwnedCapClass::AboveFloor
    } else {
        OwnedCapClass::AtOrBelowFloor
    }
}

/// Upload the full-attention τ table as an allocation of its own: an exact-size device allocation, never a
/// weight-slab view. The owned decode program identifies a resource by its probed allocation, so a view names
/// the weight slab it was packed into: a table of `4 * (max_seq - log_floor)` bytes went to a slab chosen by
/// its size (a few bytes, caps just above the floor: the last slab, which also holds the head weights, so the
/// τ operand and the head's reads were one resource; 96 KiB at cap 32,768: the slab of an earlier layer), and
/// the program digest followed the capacity through that packing. An allocation of its own is one resource
/// of its own at every capacity.
fn upload_tau_table(gpu: &mut Gpu, vals: &[f32]) -> Result<GpuTensor, String> {
    let t = gpu
        .alloc_tensor_exact(&[vals.len()], DType::F32)
        .map_err(|e| format!("{e:?}"))?;
    if t.buf.is_slab_view() {
        let _ = gpu.free_tensor(t);
        return Err("the tau table allocation is a weight-slab view".into());
    }
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    if let Err(e) = gpu.hip.memcpy_htod(&t.buf, &bytes) {
        let _ = gpu.free_tensor(t);
        return Err(format!("{e:?}"));
    }
    Ok(t)
}

/// Device bytes of the per-visit state at `max_seq`: K+V of every visit
/// (global visits `max_seq` rows, SWA rings `min(max_seq, 1024)`), conv states
/// and the τ table, in u64. F16: one `[rows, head_dim]` plane per KV head and
/// side. Q8: one `rows * 1088` B plane per side. Each allocation is rounded to
/// the allocation granule.
pub fn kv_state_bytes(cfg: &Inkling2Config, max_seq: usize, codec: Inkling2KvCodec) -> u64 {
    let planes: u64 = (0..cfg.loop_cfg.n_slot())
        .map(|v| {
            let rows = if cfg.swa_layers[cfg.loop_cfg.layer_phys(v)] {
                max_seq.min(SWA_WINDOW_ROWS)
            } else {
                max_seq
            } as u64;
            match codec {
                Inkling2KvCodec::F16 => {
                    let plane_row = (cfg.head_dim * KV_F16_DTYPE.size()) as u64;
                    2 * cfg.n_head_kv as u64 * device_alloc_bytes(rows * plane_row)
                }
                Inkling2KvCodec::Q8 => 2 * device_alloc_bytes(rows * INKLING2_Q8_ROW_BYTES as u64),
                Inkling2KvCodec::Q4
                | Inkling2KvCodec::Fwht4Lloyd4
                | Inkling2KvCodec::Fwht3Lloyd3
                | Inkling2KvCodec::Fwht2Lloyd2 => {
                    let plane_row = codec.kv_row_bytes(cfg.head_dim) as u64;
                    2 * cfg.n_head_kv as u64 * device_alloc_bytes(rows * plane_row)
                }
            }
        })
        .sum();
    let conv = (cfg.loop_cfg.n_slot() * (cfg.conv_kernel - 1) * INKLING2_CONV_WIDTH * 4) as u64;
    let tau = device_alloc_bytes(max_seq.saturating_sub(cfg.log_floor) as u64 * 4);
    planes + conv + tau
}

/// Outcome of [`plan_kv_admission`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum KvAdmission {
    /// The state fits the device's free memory as HIP reports it.
    Fits,
    /// The state fits only when the pool-parked bytes are counted free. The
    /// planes of a Q8 state ([`alloc_q8_plane`]: an exact `hipMalloc`) do not
    /// reclaim the pool (the F16 planes and the τ table go through the pool
    /// allocator, which drains on out-of-memory), so the caller returns the
    /// pool to HIP before the first allocation and re-plans against what HIP
    /// then reports (see [`plan_kv_admission`] with nothing parked).
    FitsAfterDrain,
    /// Over the budget: the largest `max_seq` the same budget admits.
    Refused(KvRefusal),
}

/// A refused KV admission (the figures of the load refusal message).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct KvRefusal {
    /// State bytes the request needs.
    pub need: u64,
    /// Free device bytes less the working reserve.
    pub budget: u64,
    /// The working reserve ([`state_reserve_bytes`]).
    pub reserve: u64,
    /// Largest `max_seq` whose state fits the budget (0 when none does).
    pub reachable: usize,
}

impl KvRefusal {
    /// The load refusal. The tail `this device admits max_seq <= N` is parsed
    /// by the capacity harness (`tests/longctx_cap_hw.rs`).
    pub(crate) fn message(&self, max_seq: usize) -> String {
        format!(
            "inkling2: max_seq {max_seq} needs {} MiB of KV state, over the {} MiB free after weights less the {} MiB working reserve; this device admits max_seq <= {}",
            self.need >> 20,
            self.budget >> 20,
            self.reserve >> 20,
            self.reachable
        )
    }
}

/// KV admission of `max_seq` rows against `device_free` bytes (HIP's free
/// figure after the weights are resident, whatever their layout: a packed
/// load and an unpacked one, e.g. with the allocation registry on, leave
/// different free memory and are priced by what HIP reports) and
/// `pool_parked` bytes parked in the pool, with `reserve` kept free for the
/// prefill scratch, the decode arena and the pool. `state_bytes(rows)` is the
/// state's device bytes at `rows`; it grows with `rows`.
pub(crate) fn plan_kv_admission(
    max_seq: usize,
    device_free: u64,
    pool_parked: u64,
    reserve: u64,
    state_bytes: impl Fn(usize) -> u64,
) -> KvAdmission {
    let need = state_bytes(max_seq);
    if need <= device_free.saturating_sub(reserve) {
        return KvAdmission::Fits;
    }
    let budget = device_free
        .saturating_add(pool_parked)
        .saturating_sub(reserve);
    if need <= budget {
        return KvAdmission::FitsAfterDrain;
    }
    // Bytes grow with rows: binary search the largest fit.
    let (mut lo, mut hi) = (0usize, max_seq);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if state_bytes(mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    KvAdmission::Refused(KvRefusal {
        need,
        budget,
        reserve,
        reachable: lo,
    })
}

/// One Q8_0 KV plane of exactly `bytes` (a whole number of 1088 B rows: the Q8
/// readers check the buffer size, so an oversized pool reuse is not allowed),
/// zeroed like the F16 planes' first use.
fn alloc_q8_plane(gpu: &mut Gpu, bytes: usize) -> Result<GpuTensor, String> {
    let t = gpu
        .alloc_tensor_exact(&[bytes], DType::Raw)
        .map_err(|e| format!("{e:?}"))?;
    let zeroed = match gpu.active_stream.as_ref() {
        Some(stream) => gpu.hip.memset_async(&t.buf, 0, bytes, stream),
        None => gpu.hip.memset(&t.buf, 0, bytes),
    };
    if let Err(e) = zeroed {
        let _ = gpu.free_tensor(t);
        return Err(format!("zero fill: {e:?}"));
    }
    Ok(t)
}

impl Inkling2GpuState {
    /// Allocate per-visit state. `max_seq` comes from `LoadCtx` (never a
    /// silent default): full visits keep `max_seq` rows, SWA visits keep
    /// `min(max_seq, 1024)` — never 48 x max_seq. `kv_codec` is the load's KV
    /// codec; Q8 is admitted only where its FA2 readers run (gfx1201, gfx1100,
    /// gfx1151) with the Mini 8 x 128 KV geometry.
    pub fn new_with_max_seq(
        gpu: &mut Gpu,
        cfg: &Inkling2Config,
        max_seq: usize,
        kv_codec: Inkling2KvCodec,
    ) -> Result<Self, String> {
        Self::new_with_max_seq_and_codec(gpu, cfg, max_seq, kv_codec)
    }

    /// Crate-internal codec override for bring-up gates. Production callers use
    /// [`Self::new_with_max_seq`], so Q4 remains unreachable from user config.
    pub(crate) fn new_with_max_seq_and_codec(
        gpu: &mut Gpu,
        cfg: &Inkling2Config,
        max_seq: usize,
        kv_codec: Inkling2KvCodec,
    ) -> Result<Self, String> {
        if max_seq == 0 {
            return Err("inkling2: max_seq must be >= 1".into());
        }
        if cfg.swa_layers.len() != cfg.n_phys {
            return Err("inkling2: swa_layers length != n_phys".into());
        }
        if matches!(
            kv_codec,
            Inkling2KvCodec::Q4
                | Inkling2KvCodec::Fwht4Lloyd4
                | Inkling2KvCodec::Fwht3Lloyd3
                | Inkling2KvCodec::Fwht2Lloyd2
        ) {
            if let Some(e) =
                packed_codec_admission_error(kv_codec, gpu.arch_caps.is_gfx1100(), cfg.head_dim)
            {
                return Err(e);
            }
        }
        if kv_codec.is_q8() {
            if cfg.n_head_kv != 8 || cfg.head_dim != 128 {
                return Err(format!(
                    "inkling2: KV codec q8 is the 8 KV head x head_dim 128 plane (got {} x {})",
                    cfg.n_head_kv, cfg.head_dim
                ));
            }
            if !crate::gpu_prefill::blocked_prefill_arch(&gpu.arch_caps) {
                return Err(format!(
                    "{} (device {})",
                    kv_codec.refuse_scalar_attention().unwrap_err(),
                    gpu.arch
                ));
            }
        }
        let n_slot = cfg.loop_cfg.n_slot();
        let n_kv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        // Admission before any allocation: the whole KV (8 global visits of
        // `max_seq` rows, SWA rings of min(max_seq, 1024)) plus the τ table
        // must fit the device's free memory with the working reserve left for
        // prefill scratch, the decode arena and the pool. Refused with the
        // requested and reachable rows instead of failing mid-allocation.
        let reserve = state_reserve_bytes(cfg);
        if let Ok((free, _)) = gpu.device_mem_info() {
            let state_bytes = |rows: usize| kv_state_bytes(cfg, rows, kv_codec);
            let mut plan = plan_kv_admission(
                max_seq,
                free as u64,
                gpu.pool_parked_bytes() as u64,
                reserve,
                &state_bytes,
            );
            if plan == KvAdmission::FitsAfterDrain {
                // Admitted on the pool-parked bytes: return them to HIP
                // before the first allocation (the exact Q8 planes allocate
                // straight from HIP and cannot reclaim the pool; the pooled
                // F16 planes and the τ table could), then admit against what
                // HIP reports with nothing parked.
                gpu.drain_pool();
                plan = match gpu.device_mem_info() {
                    Ok((free, _)) => {
                        plan_kv_admission(max_seq, free as u64, 0, reserve, &state_bytes)
                    }
                    Err(_) => KvAdmission::Fits,
                };
            }
            if let KvAdmission::Refused(refusal) = plan {
                return Err(refusal.message(max_seq));
            }
        }
        let mut k_cache = Vec::with_capacity(n_slot);
        let mut v_cache = Vec::with_capacity(n_slot);
        let mut conv = Vec::with_capacity(n_slot);
        let visit_cap = vec![0usize; n_slot];
        let mut visit_rows = Vec::with_capacity(n_slot);
        let mut visit_pos_tags = Vec::with_capacity(n_slot);
        let mut kv_bytes = 0u64;
        let mut conv_bytes = 0u64;
        // Local cleanup on mid-alloc failure (weights have their own tx).
        let free_partial = |k_cache: &mut Vec<Vec<GpuTensor>>,
                            v_cache: &mut Vec<Vec<GpuTensor>>,
                            conv: &mut Vec<GpuTensor>,
                            gpu: &mut Gpu| {
            for row in k_cache.drain(..) {
                for t in row {
                    let _ = gpu.free_tensor(t);
                }
            }
            for row in v_cache.drain(..) {
                for t in row {
                    let _ = gpu.free_tensor(t);
                }
            }
            for t in conv.drain(..) {
                let _ = gpu.free_tensor(t);
            }
        };
        for visit in 0..n_slot {
            let phys = cfg.loop_cfg.layer_phys(visit);
            let full = !cfg.swa_layers[phys];
            let rows = if full {
                max_seq
            } else {
                max_seq.min(SWA_WINDOW_ROWS)
            };
            visit_rows.push(rows);
            visit_pos_tags.push(vec![0u32; rows]);
            let (k_row, v_row) = if kv_codec.is_q8() {
                let bytes = rows * INKLING2_Q8_ROW_BYTES;
                let k = match alloc_q8_plane(gpu, bytes) {
                    Ok(t) => t,
                    Err(e) => {
                        free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                        return Err(format!("inkling2: KV alloc visit {visit}: {e}"));
                    }
                };
                let v = match alloc_q8_plane(gpu, bytes) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = gpu.free_tensor(k);
                        free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                        return Err(format!("inkling2: KV alloc visit {visit}: {e}"));
                    }
                };
                kv_bytes += (k.buf.size() + v.buf.size()) as u64;
                (vec![k], vec![v])
            } else {
                let (kv_shape, kv_dtype) = if matches!(
                    kv_codec,
                    Inkling2KvCodec::Q4
                        | Inkling2KvCodec::Fwht4Lloyd4
                        | Inkling2KvCodec::Fwht3Lloyd3
                        | Inkling2KvCodec::Fwht2Lloyd2
                ) {
                    (vec![rows * kv_codec.kv_row_bytes(hd)], DType::Raw)
                } else {
                    (vec![rows, hd], KV_F16_DTYPE)
                };
                let mut k_row = Vec::with_capacity(n_kv);
                let mut v_row = Vec::with_capacity(n_kv);
                for _ in 0..n_kv {
                    match gpu.alloc_tensor(&kv_shape, kv_dtype) {
                        Ok(t) => {
                            kv_bytes += t.byte_size() as u64;
                            k_row.push(t);
                        }
                        Err(e) => {
                            for t in k_row.drain(..) {
                                let _ = gpu.free_tensor(t);
                            }
                            for t in v_row.drain(..) {
                                let _ = gpu.free_tensor(t);
                            }
                            free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                            return Err(format!("inkling2: KV alloc visit {visit}: {e:?}"));
                        }
                    }
                    match gpu.alloc_tensor(&kv_shape, kv_dtype) {
                        Ok(t) => {
                            kv_bytes += t.byte_size() as u64;
                            v_row.push(t);
                        }
                        Err(e) => {
                            for t in k_row.drain(..) {
                                let _ = gpu.free_tensor(t);
                            }
                            for t in v_row.drain(..) {
                                let _ = gpu.free_tensor(t);
                            }
                            free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                            return Err(format!("inkling2: KV alloc visit {visit}: {e:?}"));
                        }
                    }
                }
                (k_row, v_row)
            };
            k_cache.push(k_row);
            v_cache.push(v_row);
            match gpu.zeros(&[cfg.conv_kernel - 1, INKLING2_CONV_WIDTH], DType::F32) {
                Ok(t) => {
                    conv_bytes += t.byte_size() as u64;
                    conv.push(t);
                }
                Err(e) => {
                    free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                    return Err(format!("inkling2: conv alloc visit {visit}: {e:?}"));
                }
            }
        }
        let (s, h, d) = (
            INKLING2_ATTN_MAX_SPLITS,
            INKLING2_ATTN_HEADS,
            INKLING2_ATTN_HEAD_DIM,
        );
        let fa2_lse = match gpu.zeros(&[s, h], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                return Err(format!("inkling2: FA2 lse scratch alloc: {e:?}"));
            }
        };
        let fa2_oacc = match gpu.zeros(&[s, h, d], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.free_tensor(fa2_lse);
                free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                return Err(format!("inkling2: FA2 oacc scratch alloc: {e:?}"));
            }
        };
        let tau_floor = match u32::try_from(cfg.log_floor) {
            Ok(f) if f > 0 => f,
            _ => {
                let _ = gpu.free_tensor(fa2_lse);
                let _ = gpu.free_tensor(fa2_oacc);
                free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                return Err(format!("inkling2: invalid log_floor {}", cfg.log_floor));
            }
        };
        let tau_table = if owned_cap_class(max_seq, cfg.log_floor) == OwnedCapClass::AboveFloor {
            let vals: Vec<f32> = (cfg.log_floor..max_seq)
                .map(|p| cfg.full_attention_tau(p))
                .collect();
            match upload_tau_table(gpu, &vals) {
                Ok(t) => Some(t),
                Err(e) => {
                    let _ = gpu.free_tensor(fa2_lse);
                    let _ = gpu.free_tensor(fa2_oacc);
                    free_partial(&mut k_cache, &mut v_cache, &mut conv, gpu);
                    return Err(format!("inkling2: tau table upload: {e}"));
                }
            }
        } else {
            None
        };
        Ok(Self {
            k_cache,
            v_cache,
            conv,
            visit_cap,
            visit_rows,
            visit_pos_tags,
            seq_pos: 0,
            max_seq,
            kv_bytes,
            kv_codec,
            conv_bytes,
            attn_fa2: kv_codec.decode_fa2_admitted(&gpu.arch_caps),
            fa2_lse,
            fa2_oacc,
            tau_table,
            tau_floor,
            prefill_routes: crate::gpu_prefill::PrefillRoutes::F16,
            prefill_scratch: None,
            decode_arena: None,
            decode_serve: None,
            verify_open: false,
            decode_health: DecodeHealthLatch::default(),
            spec_window: None,
            mesh_state: crate::mesh_family::inkling2_state_manifest(cfg, kv_codec.name()),
            engine_logits: Vec::new(),
            session: None,
            lanes: None,
            lane_store: None,
            #[cfg(any(test, feature = "lab"))]
            planted_eager_fault: None,
        })
    }

    /// Zero the 48 conv states, reset KV cursors, tags and `seq_pos`. KV payloads
    /// are not zeroed: cursors gate every read, and brief 03 owns the
    /// write-before-read invariant.
    pub fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.verify_open {
            return Err("inkling2: reset while a verify window is open".into());
        }
        // Quarantined: the device may still be running work on these owners;
        // no fill, no sync, no cursor change.
        if self.decode_health.health() == DecodeHealth::Quarantined {
            return Err(self.decode_health.check().unwrap_err().into());
        }
        for (v, t) in self.conv.iter().enumerate() {
            gpu.fill_f32(t, 0.0)
                .map_err(|e| format!("inkling2: reset conv visit {v}: {e:?}"))?;
        }
        for c in self.visit_cap.iter_mut() {
            *c = 0;
        }
        for tags in self.visit_pos_tags.iter_mut() {
            for t in tags.iter_mut() {
                *t = 0;
            }
        }
        // The ONE site that clears NeedsReset, and only after the fills above
        // are joined: a join error leaves the device unproven (Quarantined).
        if self.decode_health.health() == DecodeHealth::NeedsReset {
            if let Err(e) = gpu.hip.device_synchronize() {
                let why = format!("inkling2: reset join failed: {e:?}");
                self.decode_health.quarantine(why.clone());
                return Err(why);
            }
        }
        self.decode_health.cleared_by_reset();
        self.seq_pos = 0;
        if let Some(serve) = self.decode_serve.as_mut() {
            serve.reset_session();
        }
        Ok(())
    }

    /// The decode health of this state (see [`DecodeHealth`]).
    pub fn decode_health(&self) -> DecodeHealth {
        self.decode_health.health()
    }

    /// Refuse unless [`DecodeHealth::Usable`]. Every decode entry point calls
    /// this before its first effect.
    pub fn check_decode_health(&self) -> Result<(), DecodeHealthError> {
        self.decode_health.check()
    }

    /// A step failed after its input was staged and the device was joined.
    pub fn latch_decode_needs_reset(&mut self, reason: impl Into<String>) {
        self.decode_health.needs_reset(reason);
    }

    /// Retirement could not be proven (a join or release failed).
    pub fn latch_decode_quarantined(&mut self, reason: impl Into<String>) {
        self.decode_health.quarantine(reason);
    }

    /// Swap the per-request state (KV planes, conv histories, cursors, tags,
    /// `seq_pos` and decode health) with `other`, a state of the same shape:
    /// the load's scratch, arena and serve state stay where they are
    /// ([`crate::lanes`]).
    pub(crate) fn swap_request_state(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.k_cache, &mut other.k_cache);
        std::mem::swap(&mut self.v_cache, &mut other.v_cache);
        std::mem::swap(&mut self.conv, &mut other.conv);
        std::mem::swap(&mut self.visit_cap, &mut other.visit_cap);
        std::mem::swap(&mut self.visit_pos_tags, &mut other.visit_pos_tags);
        std::mem::swap(&mut self.seq_pos, &mut other.seq_pos);
        std::mem::swap(&mut self.decode_health, &mut other.decode_health);
    }

    /// Publish the host cursors of a successful eager step of `n` rows from
    /// `p`, every visit at once: the trailing `min(n, ring)` rows' position
    /// tags (slot `pos % ring`), the KV cursor `p + n` and `seq_pos`. The ONE
    /// publication site of the stock eager decode and prefill: no visit moves a
    /// tag, cursor or `seq_pos` while the step runs (a failed step leaves them
    /// as it found them, and latches [`DecodeHealth::NeedsReset`]), exactly as
    /// [`crate::decode_step::finish_decode_step`] does for the frozen body.
    pub(crate) fn commit_step_rows(&mut self, p: usize, n: usize) {
        for v in 0..self.visit_rows.len() {
            let ring = self.visit_rows[v];
            for i in n.saturating_sub(ring)..n {
                let pos = p + i;
                self.visit_pos_tags[v][pos % ring] = pos as u32;
            }
            self.visit_cap[v] = p + n;
        }
        self.seq_pos = p + n;
    }

    /// Lab fault seam (compiled only under `cfg(test)` / the `lab` feature; the
    /// product build has none): the next eager step (scalar, blocked or
    /// row-exact; decode or prefill) whose rows cover `pos` fails as visit
    /// `visit` begins, after the visits before it have written their KV rows and
    /// conv state. One-shot.
    #[cfg(any(test, feature = "lab"))]
    pub fn lab_plant_eager_fault(&mut self, pos: usize, visit: usize) {
        self.planted_eager_fault = Some((pos, visit));
    }

    /// Fails with the planted fault if one is armed for this visit of the step
    /// of `n` rows from `p`.
    #[cfg(any(test, feature = "lab"))]
    pub(crate) fn eager_fault_check(
        &mut self,
        p: usize,
        n: usize,
        visit: usize,
    ) -> Result<(), String> {
        match self.planted_eager_fault {
            Some((pos, v)) if v == visit && (p..p + n).contains(&pos) => {
                self.planted_eager_fault = None;
                Err(format!(
                    "inkling2 eager: planted host fault at pos {pos}, visit {visit}"
                ))
            }
            _ => Ok(()),
        }
    }

    #[cfg(not(any(test, feature = "lab")))]
    #[inline(always)]
    pub(crate) fn eager_fault_check(
        &mut self,
        _p: usize,
        _n: usize,
        _visit: usize,
    ) -> Result<(), String> {
        Ok(())
    }

    /// A state with no device memory, for CPU tests of the decode gates. Its
    /// tensors are null: it must never reach a HIP call.
    #[cfg(test)]
    pub(crate) fn cpu_stub() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            conv: Vec::new(),
            visit_cap: Vec::new(),
            visit_rows: Vec::new(),
            visit_pos_tags: Vec::new(),
            seq_pos: 0,
            max_seq: 0,
            kv_bytes: 0,
            kv_codec: Inkling2KvCodec::F16,
            conv_bytes: 0,
            attn_fa2: false,
            fa2_lse: GpuTensor::null_for_test(),
            fa2_oacc: GpuTensor::null_for_test(),
            tau_table: None,
            tau_floor: 0,
            prefill_routes: crate::gpu_prefill::PrefillRoutes::F16,
            prefill_scratch: None,
            decode_arena: None,
            decode_serve: None,
            verify_open: false,
            decode_health: DecodeHealthLatch::default(),
            spec_window: None,
            mesh_state: Vec::new(),
            engine_logits: Vec::new(),
            session: None,
            lanes: None,
            lane_store: None,
            planted_eager_fault: None,
        }
    }

    pub fn free_gpu(mut self, gpu: &mut Gpu) {
        if let Some(store) = self.lane_store.take() {
            store.free_gpu(gpu);
        }
        if let Some(lanes) = self.lanes.take() {
            lanes.free_gpu(gpu);
        }
        if let Some(mut session) = self.session.take() {
            session.clear(gpu);
        }
        if let Some(mut s) = self.decode_serve.take() {
            if !s.release(gpu) {
                // Retirement of a retained PM4 submission is unproven: the
                // tape's owners are never freed or reused (leaked, quarantined).
                std::mem::forget(self);
                return;
            }
        }
        for row in self.k_cache {
            for t in row {
                let _ = gpu.free_tensor(t);
            }
        }
        for row in self.v_cache {
            for t in row {
                let _ = gpu.free_tensor(t);
            }
        }
        for t in self.conv {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.fa2_lse);
        let _ = gpu.free_tensor(self.fa2_oacc);
        if let Some(t) = self.tau_table {
            let _ = gpu.free_tensor(t);
        }
        if let Some(s) = self.prefill_scratch {
            s.free(gpu);
        }
        if let Some(a) = self.decode_arena {
            a.free(gpu);
        }
        if let Some(w) = self.spec_window {
            w.free(gpu);
        }
    }

    /// The fused producer's τ operand of a visit: the load's table on full
    /// visits, `None` on SWA visits and loads entirely below the floor.
    pub fn tau_operand(
        &self,
        swa: bool,
    ) -> Option<rdna_compute::inkling2_fuse_post::Inkling2Tau<'_>> {
        if swa {
            return None;
        }
        self.tau_table
            .as_ref()
            .map(|table| rdna_compute::inkling2_fuse_post::Inkling2Tau {
                table,
                floor: self.tau_floor,
            })
    }
}

// ── Upload ────────────────────────────────────────────────────────────────

fn raw<'a>(
    weights: &'a Inkling2Weights,
    name: &str,
) -> Result<&'a crate::weights::RawTensor, String> {
    weights
        .get(name)
        .ok_or_else(|| format!("inkling2: missing tensor {name}"))
}

fn shape_of(weights: &Inkling2Weights, name: &str) -> Result<Vec<usize>, String> {
    Ok(raw(weights, name)?
        .info
        .shape
        .iter()
        .map(|&d| d as usize)
        .collect())
}

/// Weight-slab scope guard: packs this load's weight uploads at 64 MiB
/// granularity (qwen35 precedent). Nest-safe: under the loader's outer scope
/// the outer mode wins; standalone (tests, harnesses) this scope is outermost
/// and 64m applies. Always closed, even on the error path.
struct SlabScope {
    gpu: *mut Gpu,
}

impl SlabScope {
    fn begin(gpu: &mut Gpu) -> Self {
        gpu.weight_slab_scope_begin_with(Some(hip_bridge::SlabMode::Up64M));
        Self { gpu }
    }
}

impl Drop for SlabScope {
    fn drop(&mut self) {
        let gpu = unsafe { &*self.gpu };
        gpu.weight_slab_scope_end();
    }
}

/// Sets the device flag `Gpu::mq4v2_symmetric` for a certified typed-XTS load
/// and restores the previous value unless [`Self::keep`] disarms it (failure path).
struct SymFlagGuard {
    gpu: *mut Gpu,
    prev: bool,
    armed: bool,
}

impl SymFlagGuard {
    fn set(gpu: &mut Gpu) -> Self {
        let prev = gpu.mq4v2_symmetric;
        gpu.mq4v2_symmetric = true;
        Self {
            gpu,
            prev,
            armed: true,
        }
    }

    /// The load committed: leave the flag set, hand back the value to restore on unload.
    fn keep(&mut self) -> bool {
        self.armed = false;
        self.prev
    }
}

impl Drop for SymFlagGuard {
    fn drop(&mut self) {
        if self.armed {
            unsafe { (*self.gpu).mq4v2_symmetric = self.prev };
        }
    }
}

// ── Typed layout `qt44-padded-awq-v1` upload ──────────────────────────────
// Everything below is reached only when `Inkling2Config::mq4_layout` is the
// typed layout (`weights.xts` certified at `Inkling2Weights::load`).

/// Transaction slots of one XTS layer's decode tables (see [`Inkling2XtsLayer`]).
struct XtsTableSlots {
    gu_dtype: DType,
    gu_awq: usize,
    down_awq: usize,
    gu_ptrs: usize,
    down_ptrs: usize,
    gu_awq_ptrs: usize,
    down_awq_ptrs: usize,
}

/// F16 `[k]` sidecar of `weight_name` widened to F32 (exact).
fn xts_sidecar_f32(
    weights: &Inkling2Weights,
    weight_name: &str,
    k: usize,
) -> Result<Vec<f32>, String> {
    let sn = crate::weights::awq_sidecar_name(weight_name);
    let t = raw(weights, &sn)?;
    if t.info.quant_type != 1 || t.data.len() != 2 * k {
        return Err(format!(
            "inkling2 xts: {sn} must be F16 [{k}] (qt {} / {} bytes)",
            t.info.quant_type,
            t.data.len()
        ));
    }
    Ok(t.data
        .chunks_exact(2)
        .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

/// Attach an all-ones F32 `[k]` sidecar as `WeightTensor::awq_scale` (weight
/// Lever 2): the MQ4L-experts file carries no AWQ sidecars, so its dense
/// projections take the exact XTS code path (producers, `linear_rot`,
/// `gemv_one_row`) over unit scales. Dividing by 1.0 is bitwise a no-op, so
/// the asymmetric uniform dense decodes exactly and no downstream branch
/// changes. The symmetric-gated quantized dense arms stay out: the device
/// `mq4v2_symmetric` flag is only set for certified XTS loads.
fn mq4l_attach_unit_awq(
    tx: &mut LoadTx,
    slot: usize,
    k: usize,
    bytes: &mut u64,
    tensors: &mut usize,
) -> Result<(), String> {
    let g = unsafe { &mut *tx.gpu };
    let t = g
        .upload_f32(&vec![1.0f32; k], &[k])
        .map_err(|e| format!("inkling2: upload mq4l unit sidecar: {e:?}"))?;
    match tx.weight_mut(slot) {
        Ok(w) => w.awq_scale = Some(t),
        Err(e) => {
            let g = unsafe { &mut *tx.gpu };
            let _ = g.free_tensor(t);
            return Err(e);
        }
    }
    *bytes += (4 * k) as u64;
    *tensors += 1;
    Ok(())
}

/// Attach the weight's F32 `[k]` AWQ sidecar as `WeightTensor::awq_scale`, so
/// `weight_gemv` divides x by it before the FWHT.
fn xts_attach_awq(
    tx: &mut LoadTx,
    weights: &Inkling2Weights,
    slot: usize,
    weight_name: &str,
    k: usize,
    bytes: &mut u64,
    tensors: &mut usize,
) -> Result<(), String> {
    let s = xts_sidecar_f32(weights, weight_name, k)?;
    let g = unsafe { &mut *tx.gpu };
    let t = g
        .upload_f32(&s, &[k])
        .map_err(|e| format!("inkling2: upload sidecar of {weight_name}: {e:?}"))?;
    match tx.weight_mut(slot) {
        Ok(w) => w.awq_scale = Some(t),
        Err(e) => {
            let g = unsafe { &mut *tx.gpu };
            let _ = g.free_tensor(t);
            return Err(e);
        }
    }
    *bytes += (4 * k) as u64;
    *tensors += 1;
    Ok(())
}

/// Upload one device pointer table (`n_experts` little-endian `u64`s) as an allocation of its own: an
/// exact-size `hipMalloc`, never a weight-slab view and never a pool checkout. The owned decode program
/// (`railgun_decode` / `owned_program`) binds a table through its whole probed allocation, and the registry then
/// holds one `Malloc` entry per table; a view at any slab offset (offset zero included) would not be one.
/// Costs nothing: a packed view is 4 KiB aligned and a `hipMalloc` of at most 1 MiB is charged in 4 KiB granules,
/// so the 1,024-byte tables take the same 4 KiB either way. Every arch, every arm.
fn upload_pointer_table(gpu: &Gpu, data: &[u8]) -> Result<GpuTensor, String> {
    gpu.bind_thread()
        .map_err(|e| format!("bind thread: {e:?}"))?;
    let buf = gpu
        .hip
        .malloc(data.len())
        .map_err(|e| format!("hipMalloc({}): {e:?}", data.len()))?;
    if buf.is_slab_view() || buf.size() != data.len() {
        let _ = gpu.hip.free(buf);
        return Err("the pointer table allocation is not an exact-size hipMalloc".into());
    }
    if let Err(e) = gpu.hip.memcpy_htod(&buf, data) {
        // A never-pooled allocation: `hip.free`, not `free_tensor`.
        let _ = gpu.hip.free(buf);
        return Err(format!("{e:?}"));
    }
    Ok(GpuTensor {
        buf,
        shape: vec![data.len()],
        dtype: DType::Raw,
    })
}

/// Upload one XTS layer's routed experts directly (gate_up `[2*inter, e]` qt44, or qt49 for a
/// listed [`crate::config::Qt49Units`] layer, uploaded in the GPU layout `repack_planes(wire)` while the
/// certified wire bytes stay untouched; qt44 down `[e, phys]` row stride 680 B, NO repack)
/// plus the per-expert F32 AWQ vectors and the four device pointer tables, all held by `tx`.
/// All 128 experts of the layer's gate_up share one wire quant type (the certifier checked it;
/// re-checked here per tensor). Returns the `(gate_up, down)` weight slots and the table slots.
fn xts_upload_layer(
    tx: &mut LoadTx,
    weights: &Inkling2Weights,
    cfg: &Inkling2Config,
    il: usize,
    bytes: &mut u64,
    tensors: &mut usize,
    qt49_planes: &mut Vec<u8>,
) -> Result<(Vec<(usize, usize)>, XtsTableSlots), String> {
    let e = cfg.n_embd;
    let (_, phys) = crate::weights::xts_down_dims(cfg);
    let n = cfg.n_experts;
    let p = format!("model.llm.layers.{il}.");
    let gu_qt: u8 = if cfg.qt49.gate_up_is_qt49(il) { 49 } else { 44 };
    let gu_dtype = dtype_for_quant_type(gu_qt)?;
    let mut slots = Vec::with_capacity(n);
    let mut gu_ptrs: Vec<u8> = Vec::with_capacity(8 * n);
    let mut dn_ptrs: Vec<u8> = Vec::with_capacity(8 * n);
    // qt49: the layer's 128 gate_up tensors in the GPU layout (`repack_planes` of the wire bytes, repacked across
    // threads into `qt49_planes`, one buffer the caller reuses across layers); the certified wire bytes in
    // `weights` are never touched.
    let mut qt49_per = 0usize;
    if gu_dtype == DType::MQ3G256V2 {
        let mut wires: Vec<&[u8]> = Vec::with_capacity(n);
        for ex in 0..n {
            wires.push(&raw(weights, &format!("{p}mlp.experts.{ex}.gate_up_proj.weight"))?.data);
        }
        repack_qt49_tensors(&wires, qt49_planes)?;
        qt49_per = wires.first().map_or(0, |w| w.len());
    }
    let mut gu_awq: Vec<f32> = Vec::with_capacity(n * e);
    let mut dn_awq: Vec<f32> = Vec::with_capacity(n * phys);
    for ex in 0..n {
        let gname = format!("{p}mlp.experts.{ex}.gate_up_proj.weight");
        let dname = format!("{p}mlp.experts.{ex}.down_proj.weight");
        for (name, qt, m, k) in [(&gname, gu_qt, 2 * cfg.inter, e), (&dname, 44u8, e, phys)] {
            let t = raw(weights, name)?;
            let shape: Vec<usize> = t.info.shape.iter().map(|&d| d as usize).collect();
            if t.info.quant_type != qt || shape != [m, k] {
                return Err(format!(
                    "inkling2 xts: {name} must be qt{qt} [{m}, {k}], got qt={} {shape:?}",
                    t.info.quant_type
                ));
            }
        }
        let gt = raw(weights, &gname)?;
        let g = unsafe { &mut *tx.gpu };
        let planes = (gu_dtype == DType::MQ3G256V2)
            .then(|| &qt49_planes[ex * qt49_per..(ex + 1) * qt49_per]);
        let (gate_up, gb) = wt_from_raw_in(g, &gname, gu_qt, &gt.data, planes, 2 * cfg.inter, e)?;
        *bytes += gb;
        *tensors += 1;
        gu_ptrs.extend_from_slice(&(gate_up.buf.buf.as_ptr() as u64).to_ne_bytes());
        let gs = tx.hold_weight(gate_up);
        let dt = raw(weights, &dname)?;
        let g = unsafe { &mut *tx.gpu };
        let (down, db) = wt_from_raw(g, &dname, 44, &dt.data, e, phys)?;
        *bytes += db;
        *tensors += 1;
        dn_ptrs.extend_from_slice(&(down.buf.buf.as_ptr() as u64).to_ne_bytes());
        let ds = tx.hold_weight(down);
        slots.push((gs, ds));
        gu_awq.extend_from_slice(&xts_sidecar_f32(weights, &gname, e)?);
        dn_awq.extend_from_slice(&xts_sidecar_f32(weights, &dname, phys)?);
    }
    let g = unsafe { &mut *tx.gpu };
    let gu_awq_t = g
        .upload_f32(&gu_awq, &[n, e])
        .map_err(|e2| format!("inkling2: upload layer {il} gate_up AWQ: {e2:?}"))?;
    *bytes += (4 * gu_awq.len()) as u64;
    *tensors += 1;
    let gu_awq_base = gu_awq_t.buf.as_ptr() as u64;
    let gu_awq_slot = tx.hold_tensor(gu_awq_t);
    let g = unsafe { &mut *tx.gpu };
    let dn_awq_t = g
        .upload_f32(&dn_awq, &[n, phys])
        .map_err(|e2| format!("inkling2: upload layer {il} down AWQ: {e2:?}"))?;
    *bytes += (4 * dn_awq.len()) as u64;
    *tensors += 1;
    let dn_awq_base = dn_awq_t.buf.as_ptr() as u64;
    let dn_awq_slot = tx.hold_tensor(dn_awq_t);
    let row_ptrs = |base: u64, row_bytes: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|ex| (base + (ex * row_bytes) as u64).to_ne_bytes())
            .collect()
    };
    let gu_awq_ptrs = row_ptrs(gu_awq_base, 4 * e);
    let dn_awq_ptrs = row_ptrs(dn_awq_base, 4 * phys);
    let mut table = |tx: &mut LoadTx, data: &[u8]| -> Result<usize, String> {
        let g = unsafe { &mut *tx.gpu };
        let t = upload_pointer_table(g, data)
            .map_err(|e2| format!("inkling2: upload layer {il} pointer table: {e2}"))?;
        *bytes += data.len() as u64;
        *tensors += 1;
        Ok(tx.hold_tensor(t))
    };
    let gu_ptrs_slot = table(tx, &gu_ptrs)?;
    let down_ptrs_slot = table(tx, &dn_ptrs)?;
    let gu_awq_ptrs_slot = table(tx, &gu_awq_ptrs)?;
    let down_awq_ptrs_slot = table(tx, &dn_awq_ptrs)?;
    Ok((
        slots,
        XtsTableSlots {
            gu_dtype,
            gu_awq: gu_awq_slot,
            down_awq: dn_awq_slot,
            gu_ptrs: gu_ptrs_slot,
            down_ptrs: down_ptrs_slot,
            gu_awq_ptrs: gu_awq_ptrs_slot,
            down_awq_ptrs: down_awq_ptrs_slot,
        },
    ))
}

/// Transaction slots for one layer: every allocated tensor is held by the tx
/// until the whole load commits, so a mid-load failure frees all of them.
struct LayerSlots {
    wq: usize,
    wk: usize,
    wv: usize,
    wr: usize,
    wgate: usize,
    qrg_awq_shared: bool,
    wo: usize,
    sink: usize,
    rel_table: usize,
    q_clip: usize,
    rel_clip: usize,
    attn_norm: Option<usize>,
    q_in: Option<usize>,
    k_in: Option<usize>,
    v_in: Option<usize>,
    mlp_norm: usize,
    k_conv: usize,
    v_conv: usize,
    k_proj: Option<usize>,
    v_proj: Option<usize>,
    attn_post: usize,
    mlp_post: usize,
    controllers: Option<[[usize; 3]; 4]>,
    attn_query: Option<usize>,
    mlp_query: usize,
    router: usize,
    router_bias: Option<usize>,
    experts: Vec<(usize, usize)>,
    /// Typed-XTS decode-table slots (`None` for the legacy layout).
    xts: Option<XtsTableSlots>,
}

/// Upload the full weight set + allocate per-visit state. `max_seq` comes
/// from `LoadCtx` (carrier); `kv_codec` is the load's KV codec. On any error
/// the transaction frees what landed.
pub fn upload(
    weights: &Inkling2Weights,
    cfg: &Inkling2Config,
    gpu: &mut Gpu,
    max_seq: usize,
    kv_codec: Inkling2KvCodec,
) -> Result<(Inkling2GpuWeights, Inkling2GpuState), String> {
    // Default on exact gfx1151 (`HIPFIRE_INKLING2_MIX_PM=0` is the kill): bind the certified mix/norm/rotate PM
    // family for this load. The developer variable is read once here (the process snapshot) and the binding is
    // immutable afterwards; an explicit `=1` off gfx1151 is refused by the bind. Any spelling other than `0`/`1`
    // is refused, so a mistyped kill (`off`, `false`) cannot silently leave the family bound.
    let mix_pm_env = rdna_compute::inkling2_mix_pm::ENV;
    let mix_pm_var = match hipfire_config::developer_var(mix_pm_env).as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        Ok(other) => return Err(format!("{mix_pm_env}={other:?}: expected 0 (kill) or 1")),
        Err(_) => None,
    };
    if rdna_compute::inkling2_mix_pm::load_binds(&gpu.arch, mix_pm_var) {
        gpu.inkling2_mix_pm_bind()?;
        let d = gpu.inkling2_mix_pm_digests();
        eprintln!(
            "  inkling2 mix PM ({}): bound {} objects on {}, loaded owners proven: {}",
            rdna_compute::inkling2_mix_pm::ENV,
            d.len(),
            gpu.arch,
            d.iter()
                .map(|(c, a, _, _)| format!("{c}={}", &a[..12]))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    use rayon::prelude::*;
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let ekv = nkv * hd;
    let eattn = nh * hd;
    let erel = nh * cfg.n_rel;
    let kk = cfg.conv_kernel;
    // Pack this load's weight uploads into slabs (64m default when outermost;
    // nested under the loader's scope the outer mode wins). Closed by Drop on
    // every path so a failed load never leaks the scope.
    let _slab = SlabScope::begin(gpu);
    // Reborrow for the tx (cohere2moe pattern): uploads use `gpu` directly,
    // the tx only derefs its pointer in `Drop` on the failure path.
    let mut tx = LoadTx::new(&mut *gpu);

    // Byte accounting: one accumulator struct (sequential method calls
    // borrow its counters one at a time).
    struct UpAcc {
        bytes: u64,
        tensors: usize,
    }
    impl UpAcc {
        // Upload one packed tensor with exact-layout validation.
        fn wt(
            &mut self,
            gpu: &mut Gpu,
            weights: &Inkling2Weights,
            name: &str,
            m: usize,
            k: usize,
        ) -> Result<WeightTensor, String> {
            let t = raw(weights, name)?;
            let (w, bytes) = wt_from_raw(gpu, name, t.info.quant_type, &t.data, m, k)?;
            self.bytes += bytes;
            self.tensors += 1;
            Ok(w)
        }
        // Upload one F32 keep with exact element-count validation.
        fn f32t(
            &mut self,
            gpu: &mut Gpu,
            weights: &Inkling2Weights,
            name: &str,
            shape: &[usize],
        ) -> Result<GpuTensor, String> {
            let (t, bytes) = load_f32(gpu, weights, name, shape)?;
            self.bytes += bytes;
            self.tensors += 1;
            Ok(t)
        }
        // Upload one loop-controller tensor as the compact F16 backing (qt1 + all-finite).
        fn f16c(
            &mut self,
            gpu: &mut Gpu,
            weights: &Inkling2Weights,
            name: &str,
            shape: &[usize],
        ) -> Result<GpuTensor, String> {
            let (t, bytes) = load_f16_compact(gpu, weights, name, shape)?;
            self.bytes += bytes;
            self.tensors += 1;
            Ok(t)
        }
        // Upload one pre-transformed conv ([C,1,K] or [K,C] -> [K,C] F32).
        fn conv(
            &mut self,
            gpu: &mut Gpu,
            weights: &Inkling2Weights,
            name: &str,
            ch: usize,
            kk: usize,
        ) -> Result<GpuTensor, String> {
            let t = raw(weights, name)?;
            if t.info.quant_type != 1 {
                return Err(format!(
                    "inkling2: {name} conv keep must be F16 qt1, got qt={}",
                    t.info.quant_type
                ));
            }
            let vals: Vec<f32> = t
                .data
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect();
            if vals.len() != ch * kk {
                return Err(format!(
                    "inkling2: {name} has {} values, expected {ch}x{kk}",
                    vals.len()
                ));
            }
            let out = transform_conv(&t.info.shape, vals, kk, name)?;
            let bytes = (out.len() * 4) as u64;
            let ten = gpu
                .upload_f32(&out, &[kk, ch])
                .map_err(|e| format!("inkling2: upload {name}: {e:?}"))?;
            self.bytes += bytes;
            self.tensors += 1;
            Ok(ten)
        }
    }
    let mut acc = UpAcc {
        bytes: 0,
        tensors: 0,
    };

    // Fresh `&mut Gpu` for each upload (reborrowed from the tx pointer; the
    // tx itself never touches the device while uncommitted).
    // NOTE: each `let g = ...` shadows the previous borrow, which ends at
    // the `up_*` call that consumes it.
    let mut layer_slots = Vec::with_capacity(cfg.n_phys);
    // host buffer of one layer's qt49 gate_up tensors in the GPU layout, reused across layers
    let mut qt49_planes: Vec<u8> = Vec::new();
    let xts = cfg.mq4_layout.is_xts();
    if xts && weights.xts.is_none() {
        return Err(
            "inkling2: typed XTS layout without a load-time certificate (Inkling2Weights::load certifies it)"
                .into(),
        );
    }
    // qt49 gate_up has exactly one executing route (grouped W3A8 in the blocked body, prefill and
    // one-row decode); refuse the load before any upload when this device/flag set cannot run it.
    if let Some(cert) = weights.xts.as_ref() {
        if cert.layers.iter().any(|l| l.gate_up_qt == 49) {
            let caps = xts_route_capability(cert, cfg, &*gpu);
            qt49_routes_admitted(&caps)?;
        }
    }
    // Certified (`weights.xts`): every qt44 attention / expert / unembed header
    // was verified symmetric on the host, so the device-level symmetric
    // contract the Qwen-class integer routes key on holds for this file. The
    // embedding is exempt (affine, a host row lookup, never an activation GEMM).
    let mut sym_flag = if xts {
        Some(SymFlagGuard::set(gpu))
    } else {
        None
    };
    for il in 0..cfg.n_phys {
        let p = format!("model.llm.layers.{il}.");
        let swa = *cfg
            .swa_layers
            .get(il)
            .ok_or_else(|| format!("inkling2: no swa flag for layer {il}"))?;
        let nm = |s: &str| format!("{p}{s}");

        // Decode + repack the 128 down_proj tensors in parallel (CPU-bound:
        // ~2.65M F32 decode + FWHT + re-encode each), then upload serially.
        // `Inkling2Weights` is not Sync (f32 cache), so stage owned blobs
        // first; the rayon jobs then only touch Sync data.
        let down_names: Vec<String> = (0..cfg.n_experts)
            .filter(|_| !xts)
            .map(|ex| nm(&format!("mlp.experts.{ex}.down_proj.weight")))
            .collect();
        let mut down_src: Vec<(String, u8, Vec<u8>, Option<[f32; 16]>)> =
            Vec::with_capacity(cfg.n_experts);
        for name in &down_names {
            let t = raw(weights, name)?;
            let shape: Vec<usize> = t.info.shape.iter().map(|&d| d as usize).collect();
            if shape != [e, cfg.inter] {
                return Err(format!(
                    "inkling2: {name} shape {shape:?}, expected [{e}, {}]",
                    cfg.inter
                ));
            }
            // qt52 experts carry their codebook in the per-tensor sidecar;
            // parse it here (serial, fail fast) so the rayon stage stays pure.
            let levels = if t.info.quant_type == 52 {
                Some(load_lloyd_levels(weights, name)?)
            } else {
                None
            };
            down_src.push((name.clone(), t.info.quant_type, t.data.clone(), levels));
        }
        let down_blobs: Vec<(Vec<u8>, Option<[f32; 16]>)> = down_src
            .par_iter()
            .map(|(name, qt, data, levels)| {
                let blob = match qt {
                    13 => repack_down_proj(*qt, data, e),
                    52 => repack_down_proj_lloyd(
                        data,
                        e,
                        levels
                            .as_ref()
                            .ok_or_else(|| format!("inkling2: {name} qt52 without levels"))?,
                    ),
                    _ => Err(format!("inkling2: down_proj qt={qt} not admitted")),
                }
                .map_err(|e2| format!("{name}: {e2}"))?;
                Ok((blob, *levels))
            })
            .collect::<Result<Vec<_>, String>>()?;

        // Every upload lands in the tx immediately: a later failure frees it.
        let g = unsafe { &mut *tx.gpu };
        let wq = tx.hold_weight(acc.wt(g, weights, &nm("attn.wq_du.weight"), eattn, e)?);
        let g = unsafe { &mut *tx.gpu };
        let wk = tx.hold_weight(acc.wt(g, weights, &nm("attn.wk_dv.weight"), ekv, e)?);
        let g = unsafe { &mut *tx.gpu };
        let wv = tx.hold_weight(acc.wt(g, weights, &nm("attn.wv_dv.weight"), ekv, e)?);
        let g = unsafe { &mut *tx.gpu };
        let wr = tx.hold_weight(acc.wt(g, weights, &nm("attn.wr_du.weight"), erel, e)?);
        let g = unsafe { &mut *tx.gpu };
        let wgate = tx.hold_weight(acc.wt(g, weights, &nm("attn.gate_attn.weight"), eattn, e)?);
        let g = unsafe { &mut *tx.gpu };
        let wo = tx.hold_weight(acc.wt(g, weights, &nm("attn.wo_ud.weight"), e, eattn)?);
        if xts {
            // Typed layout: each attention weight carries its F32 AWQ sidecar,
            // so `weight_gemv` divides x by it before the FWHT.
            for (slot, stem, k) in [
                (wq, "attn.wq_du.weight", e),
                (wk, "attn.wk_dv.weight", e),
                (wv, "attn.wv_dv.weight", e),
                (wr, "attn.wr_du.weight", e),
                (wgate, "attn.gate_attn.weight", e),
                (wo, "attn.wo_ud.weight", eattn),
            ] {
                xts_attach_awq(
                    &mut tx,
                    weights,
                    slot,
                    &nm(stem),
                    k,
                    &mut acc.bytes,
                    &mut acc.tensors,
                )?;
            }
        } else if weights.mq4l.is_some() {
            // MQ4L-experts (weight Lever 2): the dense projections are uniform
            // qt44 with no file sidecars, so each takes an all-ones F32 AWQ
            // sidecar and runs the exact XTS dense path (dividing by 1.0 is
            // bitwise a no-op). Every other legacy file keeps no sidecar.
            for (slot, k) in [(wq, e), (wk, e), (wv, e), (wr, e), (wgate, e), (wo, eattn)] {
                mq4l_attach_unit_awq(&mut tx, slot, k, &mut acc.bytes, &mut acc.tensors)?;
            }
        }
        // MQ4L-experts: every dense unit sidecar above is byte-identical (all
        // ones), so the three Q-producer inputs share one rotation exactly
        // like an XTS load (whose sidecars the cert proved byte-identical).
        let qrg_awq_shared = weights.mq4l.is_some()
            || (xts && {
                let side = |stem: &str| {
                    raw(weights, &crate::weights::awq_sidecar_name(&nm(stem))).map(|t| &t.data)
                };
                let q = side("attn.wq_du.weight")?;
                q == side("attn.wr_du.weight")? && q == side("attn.gate_attn.weight")?
            });
        let g = unsafe { &mut *tx.gpu };
        let sink =
            tx.hold_tensor(acc.f32t(g, weights, &nm("attn.attn_sink_proj.weight"), &[nh, e])?);
        let g = unsafe { &mut *tx.gpu };
        let rel_table = tx.hold_tensor(acc.f32t(
            g,
            weights,
            &nm("attn.rel_logits_proj.proj"),
            &[cfg.n_rel, cfg.n_extent],
        )?);
        let g = unsafe { &mut *tx.gpu };
        let q_clip =
            tx.hold_tensor(acc.f32t(g, weights, &nm("attn.q_l2_clip.scale"), &[nh, hd])?);
        let g = unsafe { &mut *tx.gpu };
        let rel_clip = tx.hold_tensor(acc.f32t(
            g,
            weights,
            &nm("attn.rel_l2_clip.scale"),
            &[nh, cfg.n_rel],
        )?);

        let (attn_norm, q_in, k_in, v_in) = if swa {
            let g = unsafe { &mut *tx.gpu };
            (
                Some(tx.hold_tensor(acc.f32t(g, weights, &nm("attn_norm.weight"), &[e])?)),
                None,
                None,
                None,
            )
        } else {
            let g = unsafe { &mut *tx.gpu };
            let q = tx.hold_tensor(acc.f32t(g, weights, &nm("q_input_norm.weight"), &[e])?);
            let g = unsafe { &mut *tx.gpu };
            let k = tx.hold_tensor(acc.f32t(g, weights, &nm("k_input_norm.weight"), &[e])?);
            let g = unsafe { &mut *tx.gpu };
            let v = tx.hold_tensor(acc.f32t(g, weights, &nm("v_input_norm.weight"), &[e])?);
            (None, Some(q), Some(k), Some(v))
        };
        let g = unsafe { &mut *tx.gpu };
        let mlp_norm = tx.hold_tensor(acc.f32t(g, weights, &nm("mlp_norm.weight"), &[e])?);

        // Convs: SWA layers carry `.weight [C,1,K]`; full layers carry
        // `.static_w [K,C]` + `.weight_proj`. Both land as [K,C] F32.
        let k_conv_name = if weights.get(&nm("attn.k_sconv.weight")).is_some() {
            nm("attn.k_sconv.weight")
        } else {
            nm("attn.k_sconv.static_w")
        };
        let v_conv_name = if weights.get(&nm("attn.v_sconv.weight")).is_some() {
            nm("attn.v_sconv.weight")
        } else {
            nm("attn.v_sconv.static_w")
        };
        let g = unsafe { &mut *tx.gpu };
        let k_conv = tx.hold_tensor(acc.conv(g, weights, &k_conv_name, ekv, kk)?);
        let g = unsafe { &mut *tx.gpu };
        let v_conv = tx.hold_tensor(acc.conv(g, weights, &v_conv_name, ekv, kk)?);
        let (k_proj, v_proj) = if swa {
            (None, None)
        } else {
            let kpn = nm("attn.k_sconv.weight_proj");
            let vpn = nm("attn.v_sconv.weight_proj");
            let kshape = shape_of(weights, &kpn)?;
            let vshape = shape_of(weights, &vpn)?;
            let g = unsafe { &mut *tx.gpu };
            let kp = tx.hold_tensor(acc.f32t(g, weights, &kpn, &kshape)?);
            let g = unsafe { &mut *tx.gpu };
            let vp = tx.hold_tensor(acc.f32t(g, weights, &vpn, &vshape)?);
            (Some(kp), Some(vp))
        };
        let g = unsafe { &mut *tx.gpu };
        let attn_post = tx.hold_tensor(acc.conv(g, weights, &nm("attn_sconv.weight"), e, kk)?);
        let g = unsafe { &mut *tx.gpu };
        let mlp_post = tx.hold_tensor(acc.conv(g, weights, &nm("mlp_sconv.weight"), e, kk)?);

        let controllers = if il >= cfg.loop_cfg.core_start && il < cfg.loop_cfg.core_end {
            let mut arr = [[0usize; 3]; 4];
            for (ci, cname) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                let g = unsafe { &mut *tx.gpu };
                arr[ci][0] = tx.hold_tensor(acc.f16c(
                    g,
                    weights,
                    &nm(&format!("controllers.{cname}.down_weight")),
                    &[cfg.loop_cfg.gate_rank, 2 * e],
                )?);
                let g = unsafe { &mut *tx.gpu };
                arr[ci][1] = tx.hold_tensor(acc.f16c(
                    g,
                    weights,
                    &nm(&format!("controllers.{cname}.gain_weight")),
                    &[e, cfg.loop_cfg.gate_rank],
                )?);
                let g = unsafe { &mut *tx.gpu };
                arr[ci][2] = tx.hold_tensor(acc.f16c(
                    g,
                    weights,
                    &nm(&format!("controllers.{cname}.forget_weight")),
                    &[e, cfg.loop_cfg.gate_rank],
                )?);
            }
            Some(arr)
        } else {
            None
        };

        let attn_query = if il == 0 {
            None
        } else {
            let qname = format!("model.llm.attn_res.attn_queries.{}", il - 1);
            let shape = shape_of(weights, &qname)?;
            let g = unsafe { &mut *tx.gpu };
            Some(tx.hold_tensor(acc.f32t(g, weights, &qname, &shape)?))
        };
        let g = unsafe { &mut *tx.gpu };
        let mlp_query = tx.hold_tensor(acc.f32t(
            g,
            weights,
            &format!("model.llm.attn_res.mlp_queries.{il}"),
            &[e],
        )?);

        let g = unsafe { &mut *tx.gpu };
        // Non-F16 router (uniform qt44 or Lloyd qt52, as shipped in the
        // mq4l artifact): decode to F16 at upload so forward math (F16 GEMV +
        // top-k) is unchanged.
        let router = {
            let t = raw(weights, &nm("mlp.gate.weight"))?;
            if t.info.quant_type == 44 || t.info.quant_type == 52 {
                use hipfire_runtime::weight_backend::dequantize_weight_to_f32;
                let f32v = if t.info.quant_type == 52 {
                    let levels = load_lloyd_levels(weights, &nm("mlp.gate.weight"))?;
                    decode_mq4v2_lloyd_flat(&t.data, cfg.n_experts, e, &levels)?
                } else {
                    dequantize_weight_to_f32(44, &t.data, cfg.n_experts * e)
                };
                let mut f16bytes = Vec::with_capacity(f32v.len() * 2);
                for v in &f32v {
                    f16bytes.extend_from_slice(&half::f16::from_f32(*v).to_le_bytes());
                }
                let buf = g
                    .upload_raw(&f16bytes, &[f16bytes.len()])
                    .map_err(|e| format!("inkling2: upload router: {e:?}"))?;
                acc.bytes += f16bytes.len() as u64;
                acc.tensors += 1;
                tx.hold_weight(WeightTensor {
                    buf,
                    gpu_dtype: DType::F16,
                    m: cfg.n_experts,
                    k: e,
                    row_stride: e * 2,
                    awq_scale: None,
                    lloyd_lut_e4m3: None,
                    lloyd_lut_f16: None,
                    lloyd_lut_c16: None,
                })
            } else {
                tx.hold_weight(acc.wt(g, weights, &nm("mlp.gate.weight"), cfg.n_experts, e)?)
            }
        };
        let router_bias = match weights.get(&nm("mlp.gate.bias")) {
            Some(_) => {
                let g = unsafe { &mut *tx.gpu };
                Some(tx.hold_tensor(acc.f32t(
                    g,
                    weights,
                    &nm("mlp.gate.bias"),
                    &[cfg.n_experts],
                )?))
            }
            None => None,
        };

        let mut experts = Vec::with_capacity(cfg.n_experts);
        let xts_slots = if xts {
            let (slots, tables) = xts_upload_layer(
                &mut tx,
                weights,
                cfg,
                il,
                &mut acc.bytes,
                &mut acc.tensors,
                &mut qt49_planes,
            )?;
            experts.extend(slots);
            Some(tables)
        } else {
            None
        };
        for (ex, (down_blob, down_levels)) in down_blobs.into_iter().enumerate() {
            let gname = nm(&format!("mlp.experts.{ex}.gate_up_proj.weight"));
            let gt = raw(weights, &gname)?;
            let gshape: Vec<usize> = gt.info.shape.iter().map(|&d| d as usize).collect();
            if gshape != [2 * cfg.inter, e] {
                return Err(format!("inkling2: {gname} shape {gshape:?}"));
            }
            let gqt = gt.info.quant_type;
            // qt52 gate_up: center an owned copy of the headers BEFORE upload
            // (verbatim bytes carry the uncentered zp) and attach the
            // per-tensor codebook LUTs. Every other qt keeps the exact
            // uniform path below.
            let glevels = if gqt == 52 {
                Some(load_lloyd_levels(weights, &gname)?)
            } else {
                None
            };
            let g = unsafe { &mut *tx.gpu };
            let (gate_up, gb) = if let Some(levels) = &glevels {
                let mut centered = gt.data.clone();
                apply_lloyd_centering(&mut centered, 2 * cfg.inter, e)
                    .map_err(|e2| format!("{gname}: {e2}"))?;
                let (mut w, b) = wt_from_raw(g, &gname, gqt, &centered, 2 * cfg.inter, e)?;
                let (e4m3, f16) = lloyd_luts_from_levels(levels);
                let c16 =
                    lloyd_lut_c16_from_levels(levels).map_err(|e2| format!("{gname}: {e2}"))?;
                w.lloyd_lut_e4m3 = Some(e4m3);
                w.lloyd_lut_f16 = Some(f16);
                w.lloyd_lut_c16 = Some(c16);
                (w, b)
            } else {
                wt_from_raw(g, &gname, gqt, &gt.data, 2 * cfg.inter, e)?
            };
            acc.bytes += gb;
            acc.tensors += 1;
            let gs = tx.hold_weight(gate_up);
            let g = unsafe { &mut *tx.gpu };
            // qt52 down arrives repacked (K=1280 passes the centering guard):
            // center once here and wire the per-tensor LUTs. Uniform keeps
            // the exact path below.
            let mut down_blob = down_blob;
            let down_wt = if let Some(levels) = &down_levels {
                apply_lloyd_centering(&mut down_blob, e, DOWN_K_PADDED)
                    .map_err(|e2| format!("inkling2: upload down expert {ex}: {e2}"))?;
                let (e4m3, f16) = lloyd_luts_from_levels(levels);
                let c16 = lloyd_lut_c16_from_levels(levels)
                    .map_err(|e2| format!("inkling2: upload down expert {ex}: {e2}"))?;
                let buf = g
                    .upload_raw(&down_blob, &[down_blob.len()])
                    .map_err(|e| format!("inkling2: upload down expert {ex}: {e:?}"))?;
                acc.bytes += down_blob.len() as u64;
                acc.tensors += 1;
                WeightTensor {
                    buf,
                    gpu_dtype: DType::MQ4G256V2Lloyd,
                    m: e,
                    k: DOWN_K_PADDED,
                    row_stride: 5 * 136,
                    awq_scale: None,
                    lloyd_lut_e4m3: Some(e4m3),
                    lloyd_lut_f16: Some(f16),
                    lloyd_lut_c16: Some(c16),
                }
            } else {
                let buf = g
                    .upload_raw(&down_blob, &[down_blob.len()])
                    .map_err(|e| format!("inkling2: upload down expert {ex}: {e:?}"))?;
                acc.bytes += down_blob.len() as u64;
                acc.tensors += 1;
                WeightTensor {
                    buf,
                    gpu_dtype: DType::MQ4G256V2,
                    m: e,
                    k: DOWN_K_PADDED,
                    row_stride: 5 * 136,
                    awq_scale: None,
                    lloyd_lut_e4m3: None,
                    lloyd_lut_f16: None,
                    lloyd_lut_c16: None,
                }
            };
            let ds = tx.hold_weight(down_wt);
            experts.push((gs, ds));
        }

        layer_slots.push(LayerSlots {
            wq,
            wk,
            wv,
            wr,
            wgate,
            wo,
            qrg_awq_shared,
            sink,
            rel_table,
            q_clip,
            rel_clip,
            attn_norm,
            q_in,
            k_in,
            v_in,
            mlp_norm,
            k_conv,
            v_conv,
            k_proj,
            v_proj,
            attn_post,
            mlp_post,
            controllers,
            attn_query,
            mlp_query,
            router,
            router_bias,
            experts,
            xts: xts_slots,
        });
    }

    let g = unsafe { &mut *tx.gpu };
    let unembed =
        tx.hold_weight(acc.wt(g, weights, "model.llm.unembed.weight", cfg.vocab_size, e)?);
    let g = unsafe { &mut *tx.gpu };
    let norm = tx.hold_tensor(acc.f32t(g, weights, "model.llm.norm.weight", &[e])?);
    let g = unsafe { &mut *tx.gpu };
    let embed_norm = tx.hold_tensor(acc.f32t(g, weights, "model.llm.embed_norm.weight", &[e])?);
    let g = unsafe { &mut *tx.gpu };
    let output_query =
        tx.hold_tensor(acc.f32t(g, weights, "model.llm.attn_res.output_query", &[e])?);

    // Cross-pass globals -> per-core-layer [4, n_embd] [Q, K, V, FFN].
    let packed_msgs = crate::forward::pack_message_queries(weights, cfg)?;
    let mut cross_slots = Vec::with_capacity(packed_msgs.len());
    for (i, msgs) in packed_msgs.iter().enumerate() {
        let mut flat = Vec::with_capacity(4 * e);
        for m in msgs {
            if m.len() != e {
                return Err(format!("inkling2: cross-pass message {i} len {}", m.len()));
            }
            flat.extend_from_slice(m);
        }
        let g = unsafe { &mut *tx.gpu };
        let ten = g
            .upload_f32(&flat, &[4, e])
            .map_err(|e| format!("inkling2: upload cross_pass {i}: {e:?}"))?;
        acc.bytes += (flat.len() * 4) as u64;
        acc.tensors += 1;
        cross_slots.push(tx.hold_tensor(ten));
    }

    // embed stays packed on the host (row-lookup side is HOST).
    let et = raw(weights, "model.llm.embed.weight")?;
    let eshape: Vec<usize> = et.info.shape.iter().map(|&d| d as usize).collect();
    if eshape != [cfg.vocab_size, e] {
        return Err(format!("inkling2: embed shape {eshape:?}"));
    }
    if et.info.quant_type != 44 {
        return Err(format!(
            "inkling2: embed must be packed qt44, got qt={}",
            et.info.quant_type
        ));
    }
    let embed_packed = EmbedPacked {
        quant_type: et.info.quant_type,
        rows: cfg.vocab_size,
        cols: e,
        bytes: et.data.clone(),
    };

    // Per-visit state (own cleanup on failure; weights stay in the tx).
    let g = unsafe { &mut *tx.gpu };
    let xts_routes = weights
        .xts
        .as_ref()
        .map(|cert| xts_route_capability(cert, cfg, &*g));
    // EXPERT-M1 product selector attestation: every layer's routed-expert halves symmetric.
    g.note_experts_symmetric(
        xts_routes
            .as_ref()
            .is_some_and(|c| c.n_layers > 0 && c.expert_symmetric_layers == c.n_layers),
    );
    let mut state = Inkling2GpuState::new_with_max_seq(g, cfg, max_seq, kv_codec)?;
    // MQ4L-experts (weight Lever 2 + option A): the F16 control is the
    // default — weight-only F32 Lloyd grouped experts; the dense sites stay
    // scalar on this file (no AWQ). An explicit A8 opt-in
    // (`kernel.gfx11_a8_prefill` / HIPFIRE_GFX11_A8_PREFILL) selects the A8
    // Lloyd grouped experts instead (dense stays F16); the A8 activation
    // tier is a quality change and stays KLD-gated, never the default.
    // Exact gfx1100 + F16 KV only; every other combo keeps the scalar loop.
    let mq4l_prefill = (weights.mq4l.is_some()
        && g.arch_caps.is_gfx1100()
        && state.kv_codec == Inkling2KvCodec::F16)
        .then_some(if g.flags.gfx11_a8_prefill {
            crate::gpu_prefill::PrefillRoutes {
                dense: PrefillActTier::F16,
                experts: PrefillActTier::A8,
            }
        } else {
            crate::gpu_prefill::PrefillRoutes::F16
        });
    let mut prefill_plan = None;
    if crate::gpu_prefill::blocked_prefill_kv_supported(state.kv_codec, g) {
        if let Some(r) = xts_routes.as_ref().and_then(|c| c.prefill).or(mq4l_prefill) {
            state.prefill_routes = r;
            // The blocked prefill's persistent scratch, sized for the widest block
            // rung the VRAM left after the weights, KV and conv admits (parked
            // pool buffers count as free: an allocation drains them first).
            if crate::gpu_prefill::prefill_geometry_supported(cfg, g) {
                let budget = g
                    .device_mem_info()
                    .ok()
                    .map(|(free, _)| (free + g.pool_parked_bytes()) as u64);
                let plan = crate::gpu_prefill::PrefillBlockPlan::choose(cfg, budget);
                // gfx1100 / gfx1151 fail closed: a certified XTS load there either
                // gets a rung its known free VRAM admits or fails here with the
                // bytes, never a prefill that cannot hold its working set
                // (gfx1201 keeps the floor and lets the scratch allocation decide).
                if !g.arch_caps.is_gfx1201() {
                    if let Some(why) = plan.unfit(cfg) {
                        state.free_gpu(g);
                        return Err(why);
                    }
                }
                match crate::gpu_prefill::PrefillScratch::new(g, cfg, plan.rows) {
                    Ok(s) => state.prefill_scratch = Some(s),
                    Err(e) => {
                        state.free_gpu(g);
                        return Err(e);
                    }
                }
                prefill_plan = Some(plan);
            }
        }
    }

    let full_visits = state.visit_rows.iter().filter(|&&r| r == max_seq).count();
    let swa_visits = state.visit_rows.len() - full_visits;
    let down_pad_extra_bytes =
        (cfg.n_phys * cfg.n_experts * e * (DOWN_K_PADDED - DOWN_K_LOGICAL) / 256 * 136) as u64;

    // Materialize: move everything out of the transaction, then commit.
    let take_w = |tx: &mut LoadTx, slot: usize| tx.take_weight(slot);
    let take_t = |tx: &mut LoadTx, slot: usize| tx.take_tensor(slot);
    let take_opt_t = |tx: &mut LoadTx, slot: Option<usize>| -> Result<Option<GpuTensor>, String> {
        match slot {
            Some(s) => Ok(Some(tx.take_tensor(s)?)),
            None => Ok(None),
        }
    };
    let take_ctrl = |tx: &mut LoadTx, slots: [usize; 3]| -> Result<Inkling2Controller, String> {
        Ok(Inkling2Controller {
            down: tx.take_tensor(slots[0])?,
            gain: tx.take_tensor(slots[1])?,
            forget: tx.take_tensor(slots[2])?,
        })
    };
    let mut layers = Vec::with_capacity(layer_slots.len());
    for s in layer_slots {
        let mut experts = Vec::with_capacity(s.experts.len());
        for (gs, ds) in s.experts {
            experts.push(Inkling2Expert {
                gate_up: take_w(&mut tx, gs)?,
                down: take_w(&mut tx, ds)?,
            });
        }
        layers.push(Inkling2GpuLayer {
            qrg_awq_shared: s.qrg_awq_shared,
            wq: take_w(&mut tx, s.wq)?,
            wk: take_w(&mut tx, s.wk)?,
            wv: take_w(&mut tx, s.wv)?,
            wr: take_w(&mut tx, s.wr)?,
            wgate: take_w(&mut tx, s.wgate)?,
            wo: take_w(&mut tx, s.wo)?,
            sink: take_t(&mut tx, s.sink)?,
            rel_table: take_t(&mut tx, s.rel_table)?,
            q_clip: take_t(&mut tx, s.q_clip)?,
            rel_clip: take_t(&mut tx, s.rel_clip)?,
            attn_norm: take_opt_t(&mut tx, s.attn_norm)?,
            q_input_norm: take_opt_t(&mut tx, s.q_in)?,
            k_input_norm: take_opt_t(&mut tx, s.k_in)?,
            v_input_norm: take_opt_t(&mut tx, s.v_in)?,
            mlp_norm: take_t(&mut tx, s.mlp_norm)?,
            k_conv: take_t(&mut tx, s.k_conv)?,
            v_conv: take_t(&mut tx, s.v_conv)?,
            k_proj: take_opt_t(&mut tx, s.k_proj)?,
            v_proj: take_opt_t(&mut tx, s.v_proj)?,
            attn_post_conv: take_t(&mut tx, s.attn_post)?,
            mlp_post_conv: take_t(&mut tx, s.mlp_post)?,
            controllers: match s.controllers {
                Some([a, b, c, d]) => Some([
                    take_ctrl(&mut tx, a)?,
                    take_ctrl(&mut tx, b)?,
                    take_ctrl(&mut tx, c)?,
                    take_ctrl(&mut tx, d)?,
                ]),
                None => None,
            },
            attn_query: take_opt_t(&mut tx, s.attn_query)?,
            mlp_query: take_t(&mut tx, s.mlp_query)?,
            router: take_w(&mut tx, s.router)?,
            router_bias: take_opt_t(&mut tx, s.router_bias)?,
            experts,
            xts: match s.xts {
                Some(x) => Some(Inkling2XtsLayer {
                    gu_dtype: x.gu_dtype,
                    gu_awq: take_t(&mut tx, x.gu_awq)?,
                    down_awq: take_t(&mut tx, x.down_awq)?,
                    gu_ptrs: take_t(&mut tx, x.gu_ptrs)?,
                    down_ptrs: take_t(&mut tx, x.down_ptrs)?,
                    gu_awq_ptrs: take_t(&mut tx, x.gu_awq_ptrs)?,
                    down_awq_ptrs: take_t(&mut tx, x.down_awq_ptrs)?,
                }),
                None => None,
            },
        });
    }
    let unembed = take_w(&mut tx, unembed)?;
    let norm = take_t(&mut tx, norm)?;
    let embed_norm = take_t(&mut tx, embed_norm)?;
    let output_query = take_t(&mut tx, output_query)?;
    let mut cross_pass = Vec::with_capacity(cross_slots.len());
    for slot in cross_slots {
        cross_pass.push(take_t(&mut tx, slot)?);
    }
    tx.commit();
    let mq4v2_symmetric_prev = sym_flag.as_mut().map(SymFlagGuard::keep);

    let kv_bytes = state.kv_bytes;
    let conv_bytes = state.conv_bytes;
    let summary = VramSummary {
        weight_bytes: acc.bytes,
        weight_tensors: acc.tensors,
        kv_bytes,
        kv_codec,
        conv_bytes,
        down_pad_extra_bytes,
        max_seq,
        full_visits,
        swa_visits,
        prefill_scratch_bytes: state.prefill_scratch.as_ref().map_or(0, |s| s.bytes()),
        prefill_block_rows: state.prefill_scratch.as_ref().map_or(0, |s| s.rows()),
        prefill_plan,
    };
    Ok((
        Inkling2GpuWeights {
            layers,
            unembed,
            norm,
            embed_norm,
            output_query,
            cross_pass,
            embed_packed,
            summary,
            xts_routes,
            mq4l_experts: weights.mq4l.is_some(),
            mq4v2_symmetric_prev,
        },
        state,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_kv_state_bytes_is_one_1088_byte_plane_per_visit_and_side() {
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        assert_eq!(INKLING2_Q8_ROW_BYTES, 1088);
        // Packed up to 1 MiB, whole 2 MiB granules past it.
        let granule = 2u64 << 20;
        let up = |b: u64| {
            if b > 1 << 20 {
                b.next_multiple_of(granule)
            } else {
                b
            }
        };
        for max_seq in [1usize, 1000, 1024, 1025, 4096, 32768, 1 << 20] {
            let mut planes = 0u64;
            for v in 0..cfg.loop_cfg.n_slot() {
                let rows = if cfg.swa_layers[cfg.loop_cfg.layer_phys(v)] {
                    max_seq.min(SWA_WINDOW_ROWS)
                } else {
                    max_seq
                } as u64;
                planes += 2 * up(rows * 1088);
            }
            let conv =
                (cfg.loop_cfg.n_slot() * (cfg.conv_kernel - 1) * INKLING2_CONV_WIDTH * 4) as u64;
            let tau = up(max_seq.saturating_sub(cfg.log_floor) as u64 * 4);
            assert_eq!(
                kv_state_bytes(&cfg, max_seq, Inkling2KvCodec::Q8),
                planes + conv + tau,
                "max_seq {max_seq}"
            );
        }
        // At 32768 rows a global plane is exactly 1088 * 32768 B (a granule
        // multiple), so the Q8 planes are 1088/2048 of the F16 planes.
        let q8 = kv_state_bytes(&cfg, 32768, Inkling2KvCodec::Q8);
        let f16 = kv_state_bytes(&cfg, 32768, Inkling2KvCodec::F16);
        assert!(q8 < f16, "{q8} < {f16}");
    }

    /// The cap class is the τ-floor predicate: a total pure function whose boundary is `log_floor` (the τ table
    /// exists exactly above it, which is also where `kv_state_bytes` starts to charge it), and the classes are
    /// the whole range of a load.
    #[test]
    fn the_owned_cap_class_is_the_tau_floor_predicate() {
        use OwnedCapClass::{AboveFloor, AtOrBelowFloor};
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let floor = cfg.log_floor;
        assert_eq!(floor, 8192, "Inkling-2-Mini");
        // The caps of the inventories and the largest one the card admits at Q8 (532,480), the default load (4,096),
        // the native context.
        for (max_seq, want) in [
            (1usize, AtOrBelowFloor),
            (128, AtOrBelowFloor),
            (2053, AtOrBelowFloor),
            (4096, AtOrBelowFloor),
            (4100, AtOrBelowFloor),
            (8191, AtOrBelowFloor),
            (8192, AtOrBelowFloor),
            (8193, AboveFloor),
            (8200, AboveFloor),
            (16384, AboveFloor),
            (32768, AboveFloor),
            (65536, AboveFloor),
            (131072, AboveFloor),
            (262144, AboveFloor),
            (532_480, AboveFloor),
            (crate::INKLING2_MAX_CONTEXT, AboveFloor),
            (crate::INKLING2_NATIVE_CONTEXT, AboveFloor),
        ] {
            assert_eq!(owned_cap_class(max_seq, floor), want, "max_seq {max_seq}");
            // The τ table is charged by `kv_state_bytes` exactly in the class that builds it.
            let tau_rows = max_seq.saturating_sub(floor);
            assert_eq!(tau_rows > 0, want == AboveFloor, "max_seq {max_seq}");
        }
        // Monotone and total: one switch, at the floor, over the whole load range.
        let mut prev = AtOrBelowFloor;
        let mut switches = 0;
        for max_seq in (1..=crate::INKLING2_NATIVE_CONTEXT).step_by(4097) {
            let c = owned_cap_class(max_seq, floor);
            switches += usize::from(c != prev);
            assert!(c >= prev, "the class never goes back at {max_seq}");
            prev = c;
        }
        assert_eq!((switches, prev), (1, AboveFloor));
        assert_eq!(AtOrBelowFloor.name(), "at-or-below-floor");
        assert_eq!(AboveFloor.name(), "above-floor");
    }

    #[test]
    fn kv_codec_parses_the_load_override_and_names_the_refusal() {
        assert_eq!(
            Inkling2KvCodec::from_kv_mode(None).unwrap(),
            Inkling2KvCodec::F16
        );
        assert_eq!(
            Inkling2KvCodec::from_kv_mode(Some("auto")).unwrap(),
            Inkling2KvCodec::F16
        );
        assert_eq!(
            Inkling2KvCodec::from_kv_mode(Some("f16")).unwrap(),
            Inkling2KvCodec::F16
        );
        assert_eq!(
            Inkling2KvCodec::from_kv_mode(Some("q8")).unwrap(),
            Inkling2KvCodec::Q8
        );
        let e = Inkling2KvCodec::from_kv_mode(Some("fp8")).unwrap_err();
        assert!(e.contains("inkling2") && e.contains("fp8"), "{e}");
        assert!(Inkling2KvCodec::F16.refuse_scalar_attention().is_ok());
        let e = Inkling2KvCodec::Q8.refuse_scalar_attention().unwrap_err();
        assert!(e.contains("q8") && e.contains("scalar"), "{e}");
    }

    #[test]
    fn dtype_map_adds_44_and_47() {
        assert_eq!(dtype_for_quant_type(44).unwrap(), DType::MQ4G256V2);
        assert_eq!(dtype_for_quant_type(47).unwrap(), DType::MQ6G256V2);
        assert_eq!(dtype_for_quant_type(13).unwrap(), DType::MQ4G256);
        assert_eq!(dtype_for_quant_type(1).unwrap(), DType::F16);
        assert!(dtype_for_quant_type(99).is_err());
    }

    #[test]
    fn encoded_rows_reject_ragged_k() {
        assert!(encoded_row_bytes(DType::MQ4G256V2, 1152).is_err());
        assert_eq!(encoded_row_bytes(DType::MQ4G256V2, 1280).unwrap(), 5 * 136);
    }

    #[test]
    fn qt49_is_a_gate_up_only_wire_with_104_byte_groups() {
        assert_eq!(dtype_for_quant_type(49).unwrap(), DType::MQ3G256V2);
        // 9 groups of 104 B per 2304-wide gate_up row; 2304 rows = 2,156,544 B per expert.
        assert_eq!(encoded_row_bytes(DType::MQ3G256V2, 2304).unwrap(), 9 * 104);
        assert_eq!(2304 * 9 * 104, 2_156_544);
        assert!(encoded_row_bytes(DType::MQ3G256V2, 1152).is_err());
        // 3072 gate_up tensors, each 663,552 B smaller than its qt44 form (2,820,096 B).
        assert_eq!(3072 * (2_820_096 - 2_156_544), 2_038_431_744);
        // the name gate: routed gate_up weights only
        assert!(crate::weights::routed_gate_up_unit(
            "model.llm.layers.3.mlp.experts.9.gate_up_proj.weight"
        )
        .is_some());
        for no in [
            "model.llm.layers.3.mlp.experts.9.down_proj.weight",
            "model.llm.layers.3.attn.wq_du.weight",
            "model.llm.unembed.weight",
        ] {
            assert!(crate::weights::routed_gate_up_unit(no).is_none(), "{no}");
        }
    }

    /// The layer repack is `repack_planes` per tensor, in tensor order, however the work is split across threads.
    #[test]
    fn qt49_layer_repack_is_the_per_tensor_repack_in_order() {
        use rdna_compute::moe_grouped_qt49_a8::repack_planes;
        let per = 104 * 9 * 3;
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        };
        let tensors: Vec<Vec<u8>> = (0..37)
            .map(|_| (0..per).map(|_| next()).collect())
            .collect();
        let wires: Vec<&[u8]> = tensors.iter().map(|t| t.as_slice()).collect();
        let mut got = vec![0xAAu8; 5]; // the buffer is reused: stale contents and length do not matter
        repack_qt49_tensors(&wires, &mut got).unwrap();
        let mut want = vec![0u8; per * tensors.len()];
        for (t, o) in tensors.iter().zip(want.chunks_mut(per)) {
            repack_planes(t, o);
        }
        assert_eq!(got, want);
        assert_ne!(
            got[8..per],
            tensors[0][8..per],
            "the planes differ from the wire bits"
        );
        // a ragged or non-group-multiple tensor set is refused, not a panic inside a worker
        let short = vec![0u8; per - 104];
        let mixed: Vec<&[u8]> = vec![&tensors[0], &short];
        assert!(repack_qt49_tensors(&mixed, &mut got).is_err());
        let odd = vec![0u8; 100];
        assert!(repack_qt49_tensors(&[odd.as_slice()], &mut got).is_err());
        assert!(repack_qt49_tensors(&[], &mut got).is_ok() && got.is_empty());
    }

    /// Device-free admission table behind the load's `attn_fa2`: F16 on every
    /// blocked-prefill card, Q4, Q8 and fwht4 on exact gfx1100 only, every other
    /// packed mode scalar everywhere (no device, no kernels).
    #[test]
    fn decode_fa2_admission_is_f16_q8_blocked_cards_and_q4_fwht4_exact_gfx1100() {
        use rdna_compute::arch_caps::ArchCaps;
        use rdna_compute::feature_flags::FeatureFlags;
        use std::sync::Arc;
        let caps = |arch: &str| ArchCaps::new(arch, Arc::new(FeatureFlags::for_test(arch)));
        let gfx1201 = caps("gfx1201");
        let gfx1100 = caps("gfx1100");
        let gfx1151 = caps("gfx1151");
        let gfx942 = caps("gfx942");
        use Inkling2KvCodec::*;
        assert!(F16.decode_fa2_admitted(&gfx1201));
        assert!(F16.decode_fa2_admitted(&gfx1100));
        assert!(F16.decode_fa2_admitted(&gfx1151));
        assert!(!F16.decode_fa2_admitted(&gfx942));
        assert!(Q4.decode_fa2_admitted(&gfx1100));
        assert!(!Q4.decode_fa2_admitted(&gfx1201));
        assert!(!Q4.decode_fa2_admitted(&gfx1151));
        assert!(!Q4.decode_fa2_admitted(&gfx942));
        // Q8 admission follows the native FA2 readers' arch set.
        assert!(Q8.decode_fa2_admitted(&gfx1100));
        assert!(Q8.decode_fa2_admitted(&gfx1201));
        assert!(Q8.decode_fa2_admitted(&gfx1151));
        assert!(!Q8.decode_fa2_admitted(&gfx942));
        assert!(Fwht4Lloyd4.decode_fa2_admitted(&gfx1100));
        assert!(!Fwht4Lloyd4.decode_fa2_admitted(&gfx1201));
        assert!(!Fwht4Lloyd4.decode_fa2_admitted(&gfx1151));
        assert!(!Fwht4Lloyd4.decode_fa2_admitted(&gfx942));
        for m in [Fwht3Lloyd3, Fwht2Lloyd2] {
            for c in [&gfx1201, &gfx1100, &gfx1151, &gfx942] {
                assert!(!m.decode_fa2_admitted(c), "{m:?}");
            }
        }
    }

    /// Device-free one-row dispatch table: F16, Q4, Q8 and fwht4 take the FA2
    /// kernel on an admitted load, every other packed mode keeps the scalar kernel
    /// even when FA2 is on, and everything is scalar when FA2 is off.
    #[test]
    fn one_row_fa2_routes_f16_q4_and_fwht4_only_when_admitted() {
        use Inkling2KvCodec::*;
        for m in [F16, Q4, Fwht4Lloyd4] {
            assert!(m.one_row_fa2(true));
            assert!(!m.one_row_fa2(false));
        }
        for m in [Fwht3Lloyd3, Fwht2Lloyd2] {
            assert!(!m.one_row_fa2(true), "{m:?}");
            assert!(!m.one_row_fa2(false), "{m:?}");
        }
    }

    #[test]
    fn packed_codec_admission_is_internal_gfx1100_d128_only() {
        use Inkling2KvCodec::Fwht4Lloyd4;
        assert!(packed_codec_admission_error(Fwht4Lloyd4, true, 128).is_none());
        assert!(packed_codec_admission_error(Fwht4Lloyd4, true, 64).is_some());
        assert!(packed_codec_admission_error(Fwht4Lloyd4, true, 256).is_some());
        assert!(packed_codec_admission_error(Fwht4Lloyd4, true, 0).is_some());
        assert!(packed_codec_admission_error(Fwht4Lloyd4, false, 128).is_some());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Q4, true, 128).is_none());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Q4, false, 128).is_some());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Fwht3Lloyd3, true, 128).is_none());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Fwht3Lloyd3, true, 64).is_some());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Fwht3Lloyd3, false, 128).is_some());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Fwht2Lloyd2, true, 128).is_none());
        assert!(packed_codec_admission_error(Inkling2KvCodec::Fwht2Lloyd2, false, 128).is_some());
    }

    #[test]
    fn down_pad_byte_math_matches_brief() {
        // 3072 tensors x 156,672 B = +0.45 GiB model-wide.
        assert_eq!(DOWN_K_PADDED - DOWN_K_LOGICAL, 128);
        assert_eq!(2304 * 5 * 136, 1_566_720);
        assert_eq!(1_566_720 - 1_410_048, 156_672);
        assert_eq!(3072 * 156_672, 481_296_384);
        assert!((481_296_384f64 / (1u64 << 30) as f64 - 0.448).abs() < 0.01);
    }

    #[test]
    fn fwht_forward_is_inverse_of_decode() {
        // rotate then inverse == identity (orthonormal up to fp error).
        let s1 = fwht_signs(42);
        let s2 = fwht_signs(1042);
        let mut g = [0.0f32; 256];
        for i in 0..256 {
            g[i] = ((i * 7919) % 257) as f32 / 257.0 - 0.5;
        }
        let orig = g;
        fwht256_forward(&mut g, &s1, &s2);
        // Inverse: pre-scale s2, butterfly, post-scale 1/16 * s1.
        for i in 0..256 {
            g[i] *= s2[i];
        }
        let mut stride = 1;
        while stride < 256 {
            let mut j = 0;
            while j < 256 {
                for k in 0..stride {
                    let a = g[j + k];
                    let b = g[j + k + stride];
                    g[j + k] = a + b;
                    g[j + k + stride] = a - b;
                }
                j += stride * 2;
            }
            stride <<= 1;
        }
        for i in 0..256 {
            g[i] *= 0.0625 * s1[i];
        }
        let err: f32 = g
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 1e-4, "fwht roundtrip err {err}");
    }

    #[test]
    fn repack_row_has_legal_layout_and_zero_tail() {
        let row: Vec<f32> = (0..DOWN_K_LOGICAL)
            .map(|i| ((i as u32).wrapping_mul(2654435761) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let bytes = repack_row_mq4g256v2(&row);
        assert_eq!(bytes.len(), 5 * 136);
        let back = hipfire_runtime::weight_backend::dequantize_weight_to_f32(44, &bytes, 1280);
        assert_eq!(back.len(), 1280);
        // Encoder contract, checked in the rotated domain: each weight must
        // land within half its group's grid step (rotation preserves energy
        // but not range, so no natural-domain bound this tight exists).
        let s1 = fwht_signs(42);
        let s2 = fwht_signs(1042);
        let mut padded = [0.0f32; DOWN_K_PADDED];
        padded[..DOWN_K_LOGICAL].copy_from_slice(&row);
        let mut rot_orig = padded;
        for c in rot_orig.chunks_exact_mut(256) {
            let g: &mut [f32; 256] = c.try_into().unwrap();
            fwht256_forward(g, &s1, &s2);
        }
        let mut rot_back = [0.0f32; DOWN_K_PADDED];
        rot_back.copy_from_slice(&back);
        for c in rot_back.chunks_exact_mut(256) {
            let g: &mut [f32; 256] = c.try_into().unwrap();
            fwht256_forward(g, &s1, &s2);
        }
        for g in 0..5 {
            let o = &rot_orig[g * 256..(g + 1) * 256];
            let b = &rot_back[g * 256..(g + 1) * 256];
            for half in 0..2 {
                let v = &o[half * 128..(half + 1) * 128];
                let lo = v.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let step = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
                let st = half::f16::from_f32(if hi == lo { 0.0 } else { step }).to_f32();
                for i in 0..128 {
                    let err = (b[half * 128 + i] - v[i]).abs();
                    assert!(
                        err <= st / 2.0 + 2e-3,
                        "group {g} half {half} rotated err {err} step {st}"
                    );
                }
            }
        }
        // Pad tail: natural-domain reconstruction of the zero region stays at
        // the grid-noise floor (loose inverse-spread bound, catches a missing
        // pad which would read O(range) garbage).
        let mut tail = 0.0f32;
        for i in DOWN_K_LOGICAL..DOWN_K_PADDED {
            tail = tail.max(back[i].abs());
        }
        let range: f32 = row.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(
            tail <= range / 15.0 * 8.0 + 1e-2,
            "pad tail {tail} range {range}"
        );
    }

    #[test]
    fn repack_row_degenerate_half_is_all_zero_codes() {
        let row = vec![0.0f32; DOWN_K_LOGICAL];
        let bytes = repack_row_mq4g256v2(&row);
        // Every group header is (scale 0, zero +/-0.0) with zero nibbles.
        // -0.0 arises from the FWHT sign flips on exact zeros and decodes
        // identically; the reference encoder behaves the same.
        for g in 0..5 {
            let h = &bytes[g * 136..(g + 1) * 136];
            assert_eq!(&h[..2], &[0, 0], "group {g}");
            assert!(h[2..4] == [0, 0] || h[2..4] == [0, 128], "group {g}");
            assert_eq!(&h[4..6], &[0, 0], "group {g}");
            assert!(h[6..8] == [0, 0] || h[6..8] == [0, 128], "group {g}");
            assert!(h[8..].iter().all(|&b| b == 0), "group {g}");
        }
    }

    #[test]
    fn conv_transform_matches_oracle_tap_convention() {
        // 3D SWA [C,1,K]: out[k][c] = v[c*K+k], no flip.
        let vals: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let out = transform_conv(&[2, 1, 3], vals, 3, "t").unwrap();
        assert_eq!(out, vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        // 2D static_w [K,C]: flip the kernel axis once.
        let vals: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let out = transform_conv(&[3, 2], vals, 3, "t").unwrap();
        assert_eq!(out, vec![4.0, 5.0, 2.0, 3.0, 0.0, 1.0]);
        assert!(transform_conv(&[5], vec![0.0; 5], 3, "t").is_err());
    }

    #[test]
    fn kv_cap_math_matches_vram_plan() {
        // max_seq 32768: 8 full slots + 40 SWA(1024) slots, F16, 8 heads x 128.
        let full_rows = 32768usize;
        let swa_rows = 1024usize;
        let per_vec = 128 * 2; // F16
        let per_slot = 8 * 2 * per_vec;
        let kv = (8 * full_rows + 40 * swa_rows) as u64 * per_slot as u64;
        assert_eq!(kv, 1_241_513_984);
        assert!((kv as f64 / (1u64 << 30) as f64 - 1.156).abs() < 0.001);
        let q8_per_slot = 8 * 2 * Inkling2KvCodec::Q8.kv_row_bytes(128);
        let q8_kv = (8 * full_rows + 40 * swa_rows) as u64 * q8_per_slot as u64;
        assert_eq!(q8_kv, 659_554_304);
        let q4_per_slot = 8 * 2 * Inkling2KvCodec::Q4.kv_row_bytes(128);
        let q4_kv = (8 * full_rows + 40 * swa_rows) as u64 * q4_per_slot as u64;
        assert_eq!(q4_kv, 349_175_808);
        assert_eq!(Inkling2KvCodec::Q4.kv_row_bytes(128), 72);
        assert_eq!(Inkling2KvCodec::Q4.dtype(), DType::Raw);
        assert_eq!(Inkling2KvCodec::Q4.name(), "q4");
        assert!(Inkling2KvCodec::from_kv_mode(Some("q4")).is_err());
        let fwht4_per_slot = 8 * 2 * Inkling2KvCodec::Fwht4Lloyd4.kv_row_bytes(128);
        let fwht4_kv = (8 * full_rows + 40 * swa_rows) as u64 * fwht4_per_slot as u64;
        assert_eq!(fwht4_kv, 329_777_152);
        assert_eq!(Inkling2KvCodec::Fwht4Lloyd4.kv_row_bytes(128), 68);
        assert_eq!(Inkling2KvCodec::Fwht4Lloyd4.dtype(), DType::Raw);
        assert_eq!(Inkling2KvCodec::Fwht4Lloyd4.name(), "fwht4-lloyd4");
        assert!(Inkling2KvCodec::from_kv_mode(Some("fwht4-lloyd4")).is_err());
        let fwht3_per_slot = 8 * 2 * Inkling2KvCodec::Fwht3Lloyd3.kv_row_bytes(128);
        let fwht3_kv = (8 * full_rows + 40 * swa_rows) as u64 * fwht3_per_slot as u64;
        assert_eq!(fwht3_kv, 252_182_528);
        assert_eq!(Inkling2KvCodec::Fwht3Lloyd3.kv_row_bytes(128), 52);
        assert_eq!(Inkling2KvCodec::Fwht3Lloyd3.dtype(), DType::Raw);
        assert_eq!(Inkling2KvCodec::Fwht3Lloyd3.name(), "fwht3-lloyd3");
        assert!(Inkling2KvCodec::from_kv_mode(Some("fwht3-lloyd3")).is_err());
        let fwht2_per_slot = 8 * 2 * Inkling2KvCodec::Fwht2Lloyd2.kv_row_bytes(128);
        let fwht2_kv = (8 * full_rows + 40 * swa_rows) as u64 * fwht2_per_slot as u64;
        assert_eq!(fwht2_kv, 174_587_904);
        assert_eq!(Inkling2KvCodec::Fwht2Lloyd2.kv_row_bytes(128), 36);
        assert_eq!(Inkling2KvCodec::Fwht2Lloyd2.dtype(), DType::Raw);
        assert_eq!(Inkling2KvCodec::Fwht2Lloyd2.name(), "fwht2-lloyd2");
        assert!(Inkling2KvCodec::from_kv_mode(Some("fwht2-lloyd2")).is_err());
        // conv: 48 visits x 6656 x 3 taps x 4 B.
        assert_eq!(48 * INKLING2_CONV_WIDTH * 3 * 4, 3_833_856);
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        // kv_state_bytes prices each plane at its allocation granule, with the
        // encoded row bytes counted once per head (never multiplied by
        // head_dim a second time).
        let overhead =
            3_833_856u64 + device_alloc_bytes(32768usize.saturating_sub(cfg.log_floor) as u64 * 4);
        for codec in [
            Inkling2KvCodec::F16,
            Inkling2KvCodec::Q8,
            Inkling2KvCodec::Q4,
            Inkling2KvCodec::Fwht4Lloyd4,
            Inkling2KvCodec::Fwht3Lloyd3,
            Inkling2KvCodec::Fwht2Lloyd2,
        ] {
            let planes: u64 = (0..cfg.loop_cfg.n_slot())
                .map(|v| {
                    let rows = if cfg.swa_layers[cfg.loop_cfg.layer_phys(v)] {
                        1024u64
                    } else {
                        32768u64
                    };
                    if codec.is_q8() {
                        2 * device_alloc_bytes(rows * INKLING2_Q8_ROW_BYTES as u64)
                    } else {
                        2 * cfg.n_head_kv as u64
                            * device_alloc_bytes(rows * codec.kv_row_bytes(cfg.head_dim) as u64)
                    }
                })
                .sum();
            assert_eq!(
                kv_state_bytes(&cfg, 32768, codec),
                planes + overhead,
                "{}",
                codec.name()
            );
        }
    }

    #[test]
    fn kv_planes_round_to_the_allocation_granule() {
        // gfx1100 receipt: a 283,881-row F16 plane (69.3 MiB) takes 70 MiB.
        assert_eq!(device_alloc_bytes(283_881 * 256), 70 << 20);
        assert_eq!(device_alloc_bytes(2 << 20), 2 << 20);
        // Past the small-block bound (a Q8 SWA ring plane, 1024 x 1088 B):
        // a whole granule.
        assert_eq!(device_alloc_bytes(1024 * 1088), 2 << 20);
        // Small blocks (F16 SWA head planes, conv): the bytes themselves.
        assert_eq!(device_alloc_bytes(1024 * 256), 1024 * 256);
        assert_eq!(device_alloc_bytes(1 << 20), 1 << 20);
    }

    /// Plan `max_seq` rows of `codec` on a card whose KV budget (HIP free
    /// after the weights, less the working reserve) is `budget_mib`.
    fn plan_on_budget(
        cfg: &Inkling2Config,
        codec: Inkling2KvCodec,
        max_seq: usize,
        budget_mib: u64,
        parked: u64,
    ) -> KvAdmission {
        let reserve = state_reserve_bytes(cfg);
        plan_kv_admission(
            max_seq,
            (budget_mib << 20) + reserve,
            parked,
            reserve,
            |rows| kv_state_bytes(cfg, rows, codec),
        )
    }

    #[test]
    fn kv_admission_prices_what_hip_reports_after_the_weights() {
        // gfx1100 24 GiB receipts (job j6749, `longctx_cap_hw`, request
        // 1,048,576): the budget is what HIP reports free after the weights,
        // less the working reserve. Packed weights (64m slabs) leave 8,979
        // MiB, the unpacked layout of the lab arm (allocation registry on:
        // one `hipMalloc` per tensor) leaves 3,567 MiB. The planner is
        // layout-blind: it prices the memory that is left, so the lab arm is
        // admitted at what it really has.
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        assert_eq!(state_reserve_bytes(&cfg) >> 20, 1592);
        for (codec, budget_mib, reachable) in [
            (Inkling2KvCodec::F16, 8979u64, 278_528usize),
            (Inkling2KvCodec::Q8, 8979, 530_070),
            (Inkling2KvCodec::F16, 3567, 106_496),
            (Inkling2KvCodec::Q8, 3567, 204_318),
        ] {
            let KvAdmission::Refused(r) =
                plan_on_budget(&cfg, codec, crate::INKLING2_NATIVE_CONTEXT, budget_mib, 0)
            else {
                panic!("{codec:?} {budget_mib}: the native context must not fit");
            };
            assert_eq!(r.budget >> 20, budget_mib);
            assert_eq!(r.reachable, reachable, "{codec:?} budget {budget_mib} MiB");
            assert!(r
                .message(crate::INKLING2_NATIVE_CONTEXT)
                .ends_with(&format!("this device admits max_seq <= {reachable}")));
            // The named rows are the boundary: they fit, one more does not,
            // and the planner agrees on both.
            let budget = r.budget;
            assert!(kv_state_bytes(&cfg, reachable, codec) <= budget);
            assert!(kv_state_bytes(&cfg, reachable + 1, codec) > budget);
            assert_eq!(
                plan_on_budget(&cfg, codec, reachable, budget_mib, 0),
                KvAdmission::Fits
            );
            assert!(matches!(
                plan_on_budget(&cfg, codec, reachable + 1, budget_mib, 0),
                KvAdmission::Refused(_)
            ));
        }
    }

    #[test]
    fn kv_admission_counts_parked_bytes_only_through_a_drain() {
        // One byte per row of state, a 1,000,000 B working reserve.
        let state = |rows: usize| rows as u64;
        let reserve = 1_000_000u64;
        let plan = |max_seq: usize, free: u64, parked: u64| {
            plan_kv_admission(max_seq, free, parked, reserve, state)
        };
        // Fits what HIP reports: no drain, parked bytes irrelevant.
        assert_eq!(plan(500_000, 1_500_000, 0), KvAdmission::Fits);
        assert_eq!(plan(500_000, 1_500_000, 9_000_000), KvAdmission::Fits);
        assert_eq!(plan(500_000, 1_500_001, 0), KvAdmission::Fits);
        // One byte over HIP's free: admitted only on the parked bytes, so
        // the caller must return them to HIP first.
        assert_eq!(plan(500_001, 1_500_000, 1), KvAdmission::FitsAfterDrain);
        assert_eq!(
            plan(1_500_000, 1_500_000, 1_000_000),
            KvAdmission::FitsAfterDrain
        );
        // After the drain nothing is parked and HIP reports the freed bytes:
        // the same request is `Fits` when the drain returned them, and an
        // explicit refusal when it did not.
        assert_eq!(plan(1_500_000, 2_500_000, 0), KvAdmission::Fits);
        assert_eq!(
            plan(1_500_000, 1_500_000, 0),
            KvAdmission::Refused(KvRefusal {
                need: 1_500_000,
                budget: 500_000,
                reserve,
                reachable: 500_000,
            })
        );
        // A refusal names the credited budget (parked bytes included) and
        // the rows that budget holds.
        assert_eq!(
            plan(2_000_000, 1_500_000, 400_000),
            KvAdmission::Refused(KvRefusal {
                need: 2_000_000,
                budget: 900_000,
                reserve,
                reachable: 900_000,
            })
        );
        // Free memory below the reserve admits no rows at all.
        assert_eq!(
            plan(10, 999_999, 0),
            KvAdmission::Refused(KvRefusal {
                need: 10,
                budget: 0,
                reserve,
                reachable: 0,
            })
        );
    }

    #[test]
    fn kv_admission_after_a_rolled_back_unpacked_load_needs_the_weights_returned() {
        // The lab arm's retry: a refused load at the native context rolls its
        // 13 GiB of unpacked weights back into the pool (19,069 MiB charged,
        // all of it parked) and HIP reports only the unrelated remainder
        // free. Admission on the parked bytes is not an admission: it asks
        // for the drain, and refuses once the drain returned nothing.
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let reserve = state_reserve_bytes(&cfg);
        let parked = 19_069u64 << 20;
        for codec in [Inkling2KvCodec::F16, Inkling2KvCodec::Q8] {
            let need = kv_state_bytes(&cfg, 106_496, codec);
            let free = 1u64 << 30; // below the reserve: nothing fits unparked
            let state = |rows: usize| kv_state_bytes(&cfg, rows, codec);
            assert_eq!(
                plan_kv_admission(106_496, free, parked, reserve, state),
                KvAdmission::FitsAfterDrain,
                "{codec:?}"
            );
            assert!(matches!(
                plan_kv_admission(106_496, free, 0, reserve, state),
                KvAdmission::Refused(_)
            ));
            assert_eq!(
                plan_kv_admission(106_496, free + parked, 0, reserve, state),
                KvAdmission::Fits,
                "{codec:?} need {} MiB",
                need >> 20
            );
        }
    }

    #[test]
    fn unpacked_expert_tensors_cost_a_granule_each() {
        // Why the registry-on (unpacked) load leaves 5.4 GiB less free than
        // the packed one: every routed-expert tensor is its own `hipMalloc`,
        // and ROCr charges one above 1 MiB in whole 2 MiB granules. Mini
        // typed-XTS: gate_up `[2 * inter, n_embd]` qt44 (136 B per 256
        // weights) and down `[n_embd, 1280]` qt44, 24 layers x 128 experts.
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let (_, phys) = crate::weights::xts_down_dims(&cfg);
        let gate_up = 2 * cfg.inter * (cfg.n_embd / 256) * 136;
        let down = cfg.n_embd * (phys / 256) * 136;
        assert_eq!((gate_up, down), (2_820_096, 1_566_720));
        let charge = hip_bridge::device_alloc_charge;
        assert_eq!(charge(gate_up), 4 << 20);
        assert_eq!(charge(down), 2 << 20);
        let tensors = cfg.n_phys * cfg.n_experts;
        let waste = tensors * ((charge(gate_up) - gate_up) + (charge(down) - down));
        assert_eq!(waste, 5580 << 20);
    }

    #[test]
    fn embed_row_slices_group_aligned_rows() {
        // Slicing proof with distinctive impulses: row 0 is zeros, row 1
        // carries two spikes. A row-stride bug shows up as O(signal) error,
        // far above the grid-noise floor.
        let row0 = vec![0.0f32; 2304];
        let mut row1 = vec![0.0f32; 2304];
        row1[100] = 5.0;
        row1[2000] = -3.0;
        let mut bytes = repack_row_to_2304qt44(&row0);
        bytes.extend_from_slice(&repack_row_to_2304qt44(&row1));
        let packed = EmbedPacked {
            quant_type: 44,
            rows: 2,
            cols: 2304,
            bytes,
        };
        let got0 = packed.row_f32(0).unwrap();
        assert_eq!(got0.len(), 2304);
        assert!(got0.iter().all(|&v| v.abs() < 0.35), "row 0 must stay ~0");
        let got1 = packed.row_f32(1).unwrap();
        assert!((got1[100] - 5.0).abs() < 0.35, "spike {}", got1[100]);
        assert!((got1[2000] + 3.0).abs() < 0.35, "spike {}", got1[2000]);
        assert!(packed.row_f32(2).is_err());
    }

    /// Test-only: encode a 2304-wide row to qt44 (9 groups, same header/code
    /// layout as [`repack_row_mq4g256v2`], no padding).
    fn repack_row_to_2304qt44(row: &[f32]) -> Vec<u8> {
        assert_eq!(row.len(), 2304);
        let s1 = fwht_signs(42);
        let s2 = fwht_signs(1042);
        let mut out = vec![0u8; 9 * 136];
        for (g, chunk) in out.chunks_exact_mut(136).enumerate() {
            let mut group = [0.0f32; 256];
            group.copy_from_slice(&row[g * 256..(g + 1) * 256]);
            fwht256_forward(&mut group, &s1, &s2);
            for half in 0..2 {
                let v = &group[half * 128..(half + 1) * 128];
                let lo = v.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let step = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
                let sbits = if hi == lo {
                    0
                } else {
                    half::f16::from_f32(step).to_bits()
                };
                let zbits = half::f16::from_f32(lo).to_bits();
                chunk[half * 4..half * 4 + 2].copy_from_slice(&sbits.to_le_bytes());
                chunk[half * 4 + 2..half * 4 + 4].copy_from_slice(&zbits.to_le_bytes());
                let st = half::f16::from_bits(sbits).to_f32();
                let z = half::f16::from_bits(zbits).to_f32();
                if hi != lo && step != 0.0 && st != 0.0 {
                    let inv = 1.0 / st;
                    for i in 0..128 {
                        let q = ((group[half * 128 + i] - z) * inv + 0.5)
                            .floor()
                            .clamp(0.0, 15.0) as u8;
                        let at = 8 + (half * 128 + i) / 2;
                        if (half * 128 + i) % 2 == 0 {
                            chunk[at] |= q;
                        } else {
                            chunk[at] |= q << 4;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    #[ignore = "requires gfx1100 + the 14 GB inkling2-mini-mq4.hfq artifact: full upload + free x3, VRAM must return to baseline"]
    fn upload_unload_x3_returns_to_baseline() {
        let path = std::path::Path::new(r"D:\hipfire-models\inkling2-mini-mq4.hfq");
        let hfq = hipfire_runtime::hfq::HfqFile::open(path).expect("open artifact");
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let weights = Inkling2Weights::load(&hfq, &cfg).expect("index weights");
        let mut gpu = Gpu::init().expect("gpu init");
        let (free0, total) = gpu.device_mem_info().expect("mem info");
        eprintln!("baseline: free {free0} / total {total}");
        for i in 0..3 {
            let (gw, gs) =
                upload(&weights, &cfg, &mut gpu, 32768, Inkling2KvCodec::F16).expect("upload");
            let (free1, _) = gpu.device_mem_info().expect("mem info");
            let (pnew, reused, bnew) = gpu.pool_stats();
            eprintln!(
                "iter {i}: pool new={pnew} reused={reused} bytes_new={bnew} ({} MiB) parked={} slabs={:?}",
                bnew / (1 << 20),
                gpu.pool_parked_bytes(),
                gpu.pinned_weight_slabs().map(|s| (s.slabs, s.slab_bytes, s.live_views)),
            );
            eprintln!(
                "iter {i}: after upload free {free1} (delta {} MiB); {}",
                (free0 as i64 - free1 as i64) / (1 << 20),
                gw.summary.text()
            );
            let expect = gw.summary.total_bytes();
            let got = free0.saturating_sub(free1);
            assert!(
                (got as i64 - expect as i64).abs() < 2i64 << 30,
                "measured delta {got} vs accounting {expect}"
            );
            gs.free_gpu(&mut gpu);
            gw.free_gpu(&mut gpu);
            gpu.drain_pool();
            let (free2, _) = gpu.device_mem_info().expect("mem info");
            eprintln!(
                "iter {i}: after free+drain free {free2} (leak {} MiB)",
                (free0 as i64 - free2 as i64) / (1 << 20)
            );
            assert!(
                (free0 as i64 - free2 as i64).abs() < 16i64 << 20,
                "VRAM leak after iter {i}: baseline {free0} vs {free2}"
            );
        }
    }

    #[test]
    #[ignore = "requires the 14 GB inkling2-mini-mq4.hfq artifact: real down_proj repack fidelity"]
    fn real_down_proj_repack_fidelity() {
        let path = std::path::Path::new(r"D:\hipfire-models\inkling2-mini-mq4.hfq");
        let hfq = hipfire_runtime::hfq::HfqFile::open(path).expect("open artifact");
        let name = "model.llm.layers.0.mlp.experts.0.down_proj.weight";
        let (info, data) = hfq.tensor_data_vec(name).expect("tensor");
        assert_eq!(info.quant_type, 13);
        let m = 2304usize;
        let orig = hipfire_runtime::weight_backend::dequantize_weight_to_f32(
            13,
            &data,
            m * DOWN_K_LOGICAL,
        );
        let repacked = repack_down_proj(13, &data, m).expect("repack");
        assert_eq!(repacked.len(), m * 5 * 136);
        let back =
            hipfire_runtime::weight_backend::dequantize_weight_to_f32(44, &repacked, m * 1280);
        let mut err = 0.0f32;
        let mut tail = 0.0f32;
        for r in 0..m {
            for c in 0..DOWN_K_LOGICAL {
                err = err.max((back[r * 1280 + c] - orig[r * 1152 + c]).abs());
            }
            for c in DOWN_K_LOGICAL..DOWN_K_PADDED {
                tail = tail.max(back[r * 1280 + c].abs());
            }
        }
        let range: f32 = orig.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
        eprintln!("repack fidelity: max err {err}, pad tail {tail}, range {range}");
        assert!(err <= range / 15.0 + 1e-3, "repack err {err} range {range}");
        assert!(tail <= range / 15.0 + 1e-3, "pad tail {tail}");
    }
}

#[cfg(test)]
mod xts_gpu_tests {
    use super::*;
    use crate::weights::xts_tests::{build, f16_vec, put, sym_qt44, tiny_cfg, weights_with};
    use crate::weights::{certify_xts, AWQ_SIDECAR_SUFFIX};

    fn inputs(arch: &str) -> XtsRouteInputs {
        XtsRouteInputs {
            arch: arch.to_string(),
            iu4_prefill_flag: None,
            iu4_prefill_enabled: true,
            moe_sym_iu4_flag: None,
            moe_sym_iu4_requested: true,
            a8_prefill_enabled: false,
            a8_prefill_forced: false,
            qwen4_down_a8_requested: false,
            qwen4_ep_a8: None,
            fp8_resid: true,
            blocked_prefill_device: matches!(arch, "gfx1201" | "gfx1100" | "gfx1151"),
        }
    }

    #[test]
    fn prefill_routes_follow_the_qwen_knobs() {
        use crate::gpu_prefill::PrefillRoutes;
        use hipfire_dispatch::pipeline::PrefillActTier::*;
        let d = PrefillRoutes {
            dense: Fp8,
            experts: A8,
        };
        let r = |f: &XtsRouteInputs| resolve_prefill_routes(true, true, f, d).unwrap();
        let rt = |dense, experts| PrefillRoutes { dense, experts };
        // Unset knobs take the defaults; off the admitted cards there is no blocked prefill.
        assert_eq!(r(&inputs("gfx1201")), d);
        assert_eq!(
            resolve_prefill_routes(true, true, &inputs("gfx1030"), d),
            None
        );
        // gfx11: no generic grouped W4A4 and no FP8: IU4 is dense A4 over the default
        // experts, `HIPFIRE_MOE_SYM_IU4=1` never changes the experts, `=0` dense F16.
        let d11 = PrefillRoutes {
            dense: A8,
            experts: A8,
        };
        for arch in ["gfx1100", "gfx1151"] {
            let r11 = |f: &XtsRouteInputs| resolve_prefill_routes(true, true, f, d11).unwrap();
            assert_eq!(r11(&inputs(arch)), d11);
            let mut f = inputs(arch);
            f.iu4_prefill_flag = Some(true);
            assert_eq!(r11(&f), rt(A4, A8));
            f.moe_sym_iu4_flag = Some(true);
            assert_eq!(r11(&f), rt(A4, A8));
            let mut f = inputs(arch);
            f.moe_sym_iu4_flag = Some(true);
            assert_eq!(r11(&f), d11);
            let mut f = inputs(arch);
            f.iu4_prefill_flag = Some(false);
            assert_eq!(r11(&f), rt(F16, F16));
            let mut f = inputs(arch);
            f.a8_prefill_forced = true;
            f.iu4_prefill_flag = Some(true);
            assert_eq!(r11(&f), rt(A8, A8));
            // The named refusal of the grouped A4 request.
            let mut f = inputs(arch);
            f.moe_sym_iu4_flag = Some(true);
            let (_, sym, _) = resolve_xts_routes(true, true, true, &f);
            assert!(matches!(&sym, XtsRouteState::Refused(w) if w.contains("HIPFIRE_MOE_SYM_IU4")));
        }
        // kernel.iu4_prefill=true: A4 both; developer.moe_sym_iu4=false keeps the experts off A4.
        let mut f = inputs("gfx1201");
        f.iu4_prefill_flag = Some(true);
        assert_eq!(r(&f), rt(A4, A4));
        f.moe_sym_iu4_flag = Some(false);
        assert_eq!(r(&f), rt(A4, F16));
        // kernel.iu4_prefill=false: the FP8 residual arm (F16 when it is off), weight-only experts,
        // and the IU4 kill wins over a forced developer.moe_sym_iu4.
        let mut f = inputs("gfx1201");
        f.iu4_prefill_flag = Some(false);
        f.moe_sym_iu4_flag = Some(true);
        assert_eq!(r(&f), rt(Fp8, F16));
        f.fp8_resid = false;
        assert_eq!(r(&f), rt(F16, F16));
        // developer.moe_sym_iu4 alone moves only the experts.
        let mut f = inputs("gfx1201");
        f.moe_sym_iu4_flag = Some(true);
        assert_eq!(r(&f), rt(Fp8, A4));
        // The A8 opt-in takes precedence over everything.
        let mut f = inputs("gfx1201");
        f.a8_prefill_forced = true;
        f.iu4_prefill_flag = Some(true);
        assert_eq!(r(&f), rt(A8, A8));
        // A side without verified symmetric weights stays F16.
        let f = inputs("gfx1201");
        assert_eq!(
            resolve_prefill_routes(false, true, &f, d),
            Some(rt(F16, A8))
        );
        assert_eq!(
            resolve_prefill_routes(true, false, &f, d),
            Some(rt(Fp8, F16))
        );
    }

    #[test]
    fn default_prefill_routes_are_a4_dense_on_gfx11_only() {
        use crate::gpu_prefill::{prefill_routes_default, PrefillRoutes};
        use hipfire_dispatch::pipeline::PrefillActTier::*;
        let rt = |dense, experts| PrefillRoutes { dense, experts };
        let r = |f: &XtsRouteInputs| {
            resolve_prefill_routes(true, true, f, prefill_routes_default(&f.arch))
        };
        // No knob set: A4/A8 where it is faster, A8/A8 elsewhere.
        assert_eq!(r(&inputs("gfx1100")), Some(rt(A4, A8)));
        assert_eq!(r(&inputs("gfx1151")), Some(rt(A4, A8)));
        assert_eq!(r(&inputs("gfx1201")), Some(rt(A8, A8)));
        for arch in ["gfx1030", "gfx906", "gfx942", "gfx1200"] {
            assert_eq!(prefill_routes_default(arch), rt(A8, A8), "{arch}");
        }
        // Kill path: the A8 opt-in restores A8/A8 on gfx11.
        for arch in ["gfx1100", "gfx1151"] {
            let mut f = inputs(arch);
            f.a8_prefill_forced = true;
            assert_eq!(r(&f), Some(rt(A8, A8)), "{arch}");
        }
    }

    #[test]
    fn route_resolution_truth_table() {
        use XtsRouteState::*;
        // Capable device, defaults: W4A4 and symmetric-IU4 by capability; A8 is opt-in.
        let f = inputs("gfx1201");
        let (iu4, sym, a8) = resolve_xts_routes(true, true, true, &f);
        assert_eq!((iu4, sym), (Admitted, Admitted));
        assert!(matches!(a8, NotAdmitted(_)));

        // Explicit kill of the shared switch: nothing admitted, nothing refused (not forced).
        let mut k = inputs("gfx1201");
        k.iu4_prefill_flag = Some(false);
        k.iu4_prefill_enabled = false;
        k.moe_sym_iu4_requested = false;
        let (iu4, sym, _) = resolve_xts_routes(true, true, true, &k);
        assert!(matches!(&iu4, NotAdmitted(w) if w.contains("kernel.iu4_prefill=false")));
        assert!(matches!(&sym, NotAdmitted(w) if w.contains("killed")));

        // Forced on an arch with no consumer: refused, never admitted.
        let mut forced = inputs("gfx1030");
        forced.iu4_prefill_flag = Some(true);
        forced.iu4_prefill_enabled = false;
        forced.moe_sym_iu4_flag = Some(true);
        forced.moe_sym_iu4_requested = false;
        let (iu4, sym, _) = resolve_xts_routes(true, true, true, &forced);
        assert!(matches!(&iu4, Refused(w) if w.contains("gfx1030")));
        assert!(matches!(&sym, Refused(w) if w.contains("gfx1030")));

        // Forced A8 knobs: an enabled A8 prefill is admitted; a Qwen4-only knob is refused.
        let mut a8f = inputs("gfx1201");
        a8f.a8_prefill_enabled = true;
        a8f.a8_prefill_forced = true;
        assert_eq!(resolve_xts_routes(true, true, true, &a8f).2, Admitted);
        let mut q4 = inputs("gfx1201");
        q4.qwen4_ep_a8 = Some(true);
        assert!(
            matches!(&resolve_xts_routes(true, true, true, &q4).2, Refused(w) if w.contains("Qwen4"))
        );
        let mut a8_arch = inputs("gfx1100");
        a8_arch.a8_prefill_forced = true; // set, but not enabled on this arch
        assert!(matches!(
            &resolve_xts_routes(true, true, true, &a8_arch).2,
            Refused(w) if w.contains("no A8 consumer")
        ));

        // A layer that is not symmetric admits nothing; geometry gates only the MoE route.
        let (iu4, sym, a8) = resolve_xts_routes(true, false, true, &f);
        assert!(matches!(iu4, NotAdmitted(_)) && matches!(sym, NotAdmitted(_)));
        assert!(matches!(a8, NotAdmitted(_)));
        let (iu4, sym, _) = resolve_xts_routes(true, true, false, &f);
        assert_eq!(iu4, Admitted);
        assert!(matches!(&sym, NotAdmitted(w) if w.contains("geometry")));
    }

    fn cap(iu4: XtsRouteState, sym: XtsRouteState, a8: XtsRouteState) -> XtsRouteCapability {
        XtsRouteCapability {
            n_layers: 24,
            dense_symmetric_layers: 24,
            expert_symmetric_layers: 24,
            symmetric_layers: 24,
            unembed_symmetric: true,
            awq_sidecars: 6288,
            down_k_logical: 1152,
            down_k_physical: 1280,
            iu4_prefill: iu4,
            moe_sym_iu4: sym,
            moe_a8: a8,
            prefill: Some(crate::gpu_prefill::PrefillRoutes::F16),
        }
    }

    #[test]
    fn qt49_gate_up_runs_only_the_blocked_a8_route() {
        use crate::gpu_prefill::PrefillRoutes;
        use hipfire_dispatch::pipeline::PrefillActTier as T;
        use XtsRouteState::*;
        let mut c = cap(Admitted, Admitted, Admitted);
        // no blocked prefill on the device: the scalar loop has no qt49 expert stage
        c.prefill = None;
        assert!(qt49_routes_admitted(&c)
            .unwrap_err()
            .contains("no blocked prefill"));
        for experts in [T::F16, T::A4, T::Fp8] {
            c.prefill = Some(PrefillRoutes {
                dense: T::A8,
                experts,
            });
            let e = qt49_routes_admitted(&c).unwrap_err();
            assert!(
                e.contains("only the grouped W3A8 core") && e.contains(&format!("{experts:?}")),
                "{e}"
            );
        }
        c.prefill = Some(PrefillRoutes {
            dense: T::F16,
            experts: T::A8,
        });
        qt49_routes_admitted(&c).unwrap();
        for arch in ["gfx1201", "gfx1100", "gfx1151"] {
            c.prefill = Some(crate::gpu_prefill::prefill_routes_default(arch));
            qt49_routes_admitted(&c).unwrap();
        }
    }

    #[test]
    fn load_line_names_admitted_and_refused_routes() {
        use XtsRouteState::*;
        let all = cap(Admitted, Admitted, Admitted).load_line();
        assert_eq!(
            all,
            "inkling2 xts: symmetric 24/24 layers (dense+experts), awq 6288 sidecars; \
             routes admitted by capability: iu4_prefill, moe_sym_iu4, moe_a8; \
             executing: blocked prefill dense=F16 experts=F16, scalar decode"
        );
        let mut some = cap(
            Admitted,
            NotAdmitted("n/a".into()),
            Refused("Qwen4 expert-parallel A8 knobs have no Inkling consumer".into()),
        );
        some.prefill = None;
        let some = some.load_line();
        assert!(
            some.contains("routes admitted by capability: iu4_prefill; "),
            "{some}"
        );
        assert!(
            some.contains("refused (forced, cannot run): moe_a8 (Qwen4 expert-parallel A8 knobs"),
            "{some}"
        );
        assert!(
            some.ends_with(
                "executing: scalar prefill + decode (no blocked prefill on this device)"
            ),
            "{some}"
        );
        let none = cap(
            NotAdmitted("a".into()),
            NotAdmitted("b".into()),
            NotAdmitted("c".into()),
        )
        .load_line();
        assert!(
            none.contains("routes admitted by capability: none; executing"),
            "{none}"
        );
    }

    /// Non-unit, per-(expert, column) sidecars so a wrong table / wrong divide shows.
    fn vary_expert_sidecars(
        map: &mut std::collections::HashMap<String, crate::weights::RawTensor>,
        inter: usize,
    ) {
        for (name, t) in map.iter_mut() {
            if !(name.contains(".mlp.experts.") && name.ends_with(AWQ_SIDECAR_SUFFIX)) {
                continue;
            }
            let k = t.data.len() / 2;
            let live = if name.contains("down_proj") { inter } else { k };
            let salt = name.len();
            for i in 0..k {
                let v = if i < live {
                    0.5 + ((i * 13 + salt * 7) % 11) as f32 * 0.25
                } else {
                    1.0
                };
                t.data[2 * i..2 * i + 2]
                    .copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn xts_expert_stage_matches_cpu_f32_reference_hw() {
        stage_matches_cpu(tiny_cfg());
    }

    /// Production widths: hidden 2304 (gate_up K), SiTU 1152 -> physical 1280 (down K).
    #[test]
    #[ignore = "needs a GPU"]
    fn xts_expert_stage_matches_cpu_f32_reference_mini_widths_hw() {
        let mut cfg = tiny_cfg();
        cfg.n_embd = 2304;
        cfg.inter = 1152;
        cfg.n_phys = 1;
        stage_matches_cpu(cfg);
    }

    fn stage_matches_cpu(cfg: Inkling2Config) {
        let mut map = build(&cfg);
        vary_expert_sidecars(&mut map, cfg.inter);
        let cert = certify_xts(&map, &cfg).unwrap();
        let w = weights_with(map, Some(cert));
        let e = cfg.n_embd;
        let inter = cfg.inter;
        let mut gpu = Gpu::init().expect("GPU required");

        let mut tx = LoadTx::new(&mut gpu);
        let (mut bytes, mut nt) = (0u64, 0usize);
        let (slots, tabs) =
            xts_upload_layer(&mut tx, &w, &cfg, 0, &mut bytes, &mut nt, &mut Vec::new())
                .expect("xts upload");
        let mut weights_held = Vec::new();
        for (g, d) in slots {
            weights_held.push(tx.take_weight(g).unwrap());
            weights_held.push(tx.take_weight(d).unwrap());
        }
        let xl = Inkling2XtsLayer {
            gu_dtype: tabs.gu_dtype,
            gu_awq: tx.take_tensor(tabs.gu_awq).unwrap(),
            down_awq: tx.take_tensor(tabs.down_awq).unwrap(),
            gu_ptrs: tx.take_tensor(tabs.gu_ptrs).unwrap(),
            down_ptrs: tx.take_tensor(tabs.down_ptrs).unwrap(),
            gu_awq_ptrs: tx.take_tensor(tabs.gu_awq_ptrs).unwrap(),
            down_awq_ptrs: tx.take_tensor(tabs.down_awq_ptrs).unwrap(),
        };
        tx.commit();
        assert!(bytes > 0 && nt > 0);

        let mut s = 0x1234_5678u32;
        let x: Vec<f32> = (0..e)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        // Repeated experts and one unrouted (-1) slot.
        let ids: [i32; 8] = [0, 1, 1, 0, 1, -1, 0, 1];
        let xt = gpu.upload_f32(&x, &[e]).unwrap();
        let idt = gpu.alloc_tensor(&[8], DType::F32).unwrap();
        let idb: Vec<u8> = ids.iter().flat_map(|v| v.to_ne_bytes()).collect();
        gpu.hip.memcpy_htod(&idt.buf, &idb).unwrap();
        let mut tmp = vec![xt, idt];
        let mut capture = None;
        let di =
            crate::gpu_forward::xts_expert_stage(&mut gpu, &cfg, &xl, &mut tmp, 0, 1, &mut capture)
                .expect("xts stage");
        let got = gpu.download_f32(&tmp[di]).unwrap();
        assert_eq!(got.len(), 8 * e);

        let matvec = |m: &[f32], rows: usize, cols: usize, v: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    m[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(v)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect()
        };
        let mut worst = 0.0f32;
        let mut peak = 0.0f32;
        for (r, &id) in ids.iter().enumerate() {
            let row = &got[r * e..(r + 1) * e];
            if id < 0 {
                assert!(
                    row.iter().all(|&v| v == 0.0),
                    "unrouted rank {r} must be zero"
                );
                continue;
            }
            let p = "model.llm.layers.0.mlp.experts";
            let (_, wgu) = w.f32(&format!("{p}.{id}.gate_up_proj.weight")).unwrap();
            let (dshape, wd) = w.f32(&format!("{p}.{id}.down_proj.weight")).unwrap();
            assert_eq!(dshape, vec![e, inter]);
            let gu = matvec(&wgu, 2 * inter, e, &x);
            let act: Vec<f32> = (0..inter)
                .map(|j| {
                    crate::oracle::situ(gu[j], gu[inter + j], cfg.situ_beta, cfg.situ_linear_beta)
                })
                .collect();
            let want = matvec(&wd, e, inter, &act);
            for (a, b) in row.iter().zip(&want) {
                worst = worst.max((a - b).abs());
                peak = peak.max(b.abs());
            }
        }
        assert!(
            peak > 0.0,
            "reference is all zero: the test would be vacuous"
        );
        assert!(
            worst <= 2e-3 * peak,
            "xts stage vs CPU f32 reference: max abs err {worst}, peak {peak}"
        );

        for t in tmp {
            let _ = gpu.free_tensor(t);
        }
        xl.free_gpu(&mut gpu);
        for wt in weights_held {
            wt.free_all(&mut gpu);
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn xts_upload_failure_unwinds_cleanly_hw() {
        let cfg = tiny_cfg();
        let mut map = build(&cfg);
        // Expert 1's down sidecar goes missing after expert 0 already uploaded.
        map.remove(&crate::weights::awq_sidecar_name(
            "model.llm.layers.0.mlp.experts.1.down_proj.weight",
        ));
        let w = weights_with(map, None);
        let mut gpu = Gpu::init().expect("GPU required");
        {
            let mut tx = LoadTx::new(&mut gpu);
            let (mut bytes, mut nt) = (0u64, 0usize);
            let err = xts_upload_layer(&mut tx, &w, &cfg, 0, &mut bytes, &mut nt, &mut Vec::new())
                .err()
                .expect("must fail");
            assert!(
                err.contains("missing") && err.contains("awq_scale"),
                "{err}"
            );
            // tx drops here uncommitted and frees everything it held.
        }
        // The rollback freed unpacked weights (no slab scope is open here):
        // `free_tensor` parks them, so the rollback must have returned them
        // to HIP (`LoadTx::drop`), not left them in the pool.
        assert_eq!(
            gpu.pool_parked_bytes(),
            0,
            "a rolled-back unpacked load left its weights parked in the pool"
        );
        let t = gpu
            .alloc_tensor(&[16], DType::F32)
            .expect("device still usable");
        let _ = gpu.free_tensor(t);
    }

    /// An attention-shaped qt44 weight with a non-unit F32 sidecar attached by the
    /// loader's own `xts_attach_awq` runs through `weight_gemv` (x / S before the
    /// FWHT) and equals the CPU `deq(W) / S` matvec; the F16 router goes through the
    /// existing F16 GEMV dispatch of `weight_gemv`.
    #[test]
    #[ignore = "needs a GPU"]
    fn xts_dense_awq_gemv_and_f16_router_match_cpu_hw() {
        use hipfire_runtime::llama::weight_gemv;
        let (m, k) = (128usize, 2304usize);
        let name = "model.llm.layers.0.attn.wk_dv.weight";
        let w_bytes = sym_qt44(m, k, 5);
        // Multiples of 1/8: exact in F16, so the F32 vector is the sidecar bit for bit.
        let s: Vec<f32> = (0..k).map(|i| 0.5 + (i % 9) as f32 * 0.375).collect();
        let mut map = std::collections::HashMap::new();
        put(&mut map, name, 44, &[m, k], w_bytes.clone());
        put(
            &mut map,
            &crate::weights::awq_sidecar_name(name),
            1,
            &[k],
            f16_vec(&s),
        );
        let w = weights_with(map, None);
        let mut gpu = Gpu::init().expect("GPU required");

        let mut x_state = 0x9e37_79b9u32;
        let mut rnd = move || {
            x_state = x_state.wrapping_mul(1664525).wrapping_add(1013904223);
            (x_state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        };
        let x: Vec<f32> = (0..k).map(|_| rnd()).collect();
        let xt = gpu.upload_f32(&x, &[k]).unwrap();

        // Dense qt44 + sidecar.
        let mut tx = LoadTx::new(&mut gpu);
        let t = raw(&w, name).unwrap();
        let (wt, _) = wt_from_raw(&mut gpu, name, 44, &t.data, m, k).unwrap();
        let slot = tx.hold_weight(wt);
        let (mut b, mut n) = (0u64, 0usize);
        xts_attach_awq(&mut tx, &w, slot, name, k, &mut b, &mut n).unwrap();
        let wt = tx.take_weight(slot).unwrap();
        tx.commit();
        assert!(wt.awq_scale.is_some() && n == 1 && b == 4 * k as u64);
        let yt = gpu.alloc_tensor(&[m], DType::F32).unwrap();
        weight_gemv(&mut gpu, &wt, &xt, &yt).unwrap();
        let got = gpu.download_f32(&yt).unwrap();
        let base = hipfire_runtime::weight_backend::dequantize_weight_to_f32(44, &w_bytes, m * k);
        let want: Vec<f32> = (0..m)
            .map(|r| (0..k).map(|c| base[r * k + c] / s[c] * x[c]).sum())
            .collect();
        let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |a, (g, r)| a.max((g - r).abs()));
        eprintln!("dense awq gemv: worst {worst} peak {peak}");
        assert!(
            peak > 0.0 && worst <= 2e-3 * peak,
            "awq gemv: worst {worst} peak {peak}"
        );
        // Without the sidecar the result must differ (the divide is observable).
        let plain_want: Vec<f32> = (0..m)
            .map(|r| (0..k).map(|c| base[r * k + c] * x[c]).sum())
            .collect();
        let gap = plain_want
            .iter()
            .zip(&want)
            .fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(
            gap > 10.0 * worst,
            "sidecar not observable: gap {gap} vs worst {worst}"
        );
        wt.free_all(&mut gpu);
        let _ = gpu.free_tensor(yt);

        // F16 router [128, 2304] through the F16 GEMV dispatch.
        let rvals: Vec<f32> = (0..128 * k).map(|_| rnd() * 0.5).collect();
        let rbytes = f16_vec(&rvals);
        let (router, _) = wt_from_raw(&mut gpu, "router", 1, &rbytes, 128, k).unwrap();
        assert_eq!(router.gpu_dtype, DType::F16);
        let ry = gpu.alloc_tensor(&[128], DType::F32).unwrap();
        weight_gemv(&mut gpu, &router, &xt, &ry).unwrap();
        let rgot = gpu.download_f32(&ry).unwrap();
        let rdec: Vec<f32> = rbytes
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let rwant: Vec<f32> = (0..128)
            .map(|r| (0..k).map(|c| rdec[r * k + c] * x[c]).sum())
            .collect();
        let rpeak = rwant.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let rworst = rgot
            .iter()
            .zip(&rwant)
            .fold(0.0f32, |a, (g, r)| a.max((g - r).abs()));
        eprintln!("f16 router gemv: worst {rworst} peak {rpeak}");
        assert!(
            rpeak > 0.0 && rworst <= 5e-3 * rpeak,
            "router: worst {rworst} peak {rpeak}"
        );
        router.free_all(&mut gpu);
        let _ = gpu.free_tensor(ry);
        let _ = gpu.free_tensor(xt);
    }
}

#[cfg(test)]
mod decode_health_tests {
    use super::*;

    #[test]
    fn latch_transitions_and_the_single_clearing_site() {
        let mut l = DecodeHealthLatch::default();
        assert_eq!(l.health(), DecodeHealth::Usable);
        assert!(l.check().is_ok());

        l.needs_reset("replay at 7 failed");
        assert_eq!(l.health(), DecodeHealth::NeedsReset);
        let e = l.check().unwrap_err();
        assert_eq!(e.health, DecodeHealth::NeedsReset);
        assert!(e.reason.contains("replay at 7"));
        // A second failure keeps the first reason.
        l.needs_reset("second");
        assert!(l.check().unwrap_err().reason.contains("replay at 7"));
        // Only the reset's clearing site returns the state to Usable.
        l.cleared_by_reset();
        assert_eq!(l.health(), DecodeHealth::Usable);
        assert!(l.check().is_ok());

        // Quarantined is terminal: nothing weakens or clears it.
        l.quarantine("join failed");
        assert_eq!(l.health(), DecodeHealth::Quarantined);
        l.needs_reset("late");
        l.cleared_by_reset();
        assert_eq!(l.health(), DecodeHealth::Quarantined);
        assert!(l.check().unwrap_err().reason.contains("join failed"));
        // NeedsReset escalates to Quarantined.
        let mut l = DecodeHealthLatch::default();
        l.needs_reset("a");
        l.quarantine("b");
        assert_eq!(l.health(), DecodeHealth::Quarantined);
    }

    #[test]
    fn health_error_converts_to_the_string_error_of_the_decode_apis() {
        let nr: String = DecodeHealthError {
            health: DecodeHealth::NeedsReset,
            reason: "r".into(),
        }
        .into();
        assert!(nr.contains("needs a session reset"));
        let q: String = DecodeHealthError {
            health: DecodeHealth::Quarantined,
            reason: "r".into(),
        }
        .into();
        assert!(q.contains("quarantined"));
    }

    #[test]
    fn a_latched_state_refuses_without_touching_the_device_or_the_cursors() {
        let mut gs = Inkling2GpuState::cpu_stub();
        gs.seq_pos = 7;
        let fx0 = hip_bridge::memory_effects::snapshot();
        // What a failed R replay after stage leaves behind.
        gs.latch_decode_needs_reset("replay at 7 failed");
        for _ in 0..2 {
            // The second `step` at the same position: refused at the gate.
            let e = gs.check_decode_health().unwrap_err();
            assert_eq!(e.health, DecodeHealth::NeedsReset);
        }
        let fx = hip_bridge::memory_effects::snapshot().since(fx0);
        assert_eq!(fx.launches, 0);
        assert_eq!((fx.htod, fx.dtod, fx.dtoh, fx.memset), (0, 0, 0, 0));
        assert_eq!(gs.seq_pos, 7);
        assert_eq!(gs.decode_health(), DecodeHealth::NeedsReset);
        gs.latch_decode_quarantined("join failed");
        assert_eq!(gs.decode_health(), DecodeHealth::Quarantined);
    }

    #[test]
    fn swap_request_state_isolates_decode_health() {
        let mut resident = Inkling2GpuState::cpu_stub();
        let mut lane = Inkling2GpuState::cpu_stub();
        resident.seq_pos = 12;
        lane.seq_pos = 5;

        // Swap lane into resident, latch NeedsReset on the failed step, then
        // swap back: the latch belongs to the lane and resident stays Usable.
        resident.swap_request_state(&mut lane);
        assert_eq!(resident.seq_pos, 5);
        resident.latch_decode_needs_reset("lane step failed");
        resident.swap_request_state(&mut lane);
        assert_eq!(resident.seq_pos, 12);
        assert_eq!(resident.decode_health(), DecodeHealth::Usable);
        assert_eq!(lane.seq_pos, 5);
        assert_eq!(lane.decode_health(), DecodeHealth::NeedsReset);

        // Quarantined follows the same rule.
        resident.swap_request_state(&mut lane);
        assert_eq!(resident.decode_health(), DecodeHealth::NeedsReset);
        resident.latch_decode_quarantined("lane join failed");
        resident.swap_request_state(&mut lane);
        assert_eq!(resident.decode_health(), DecodeHealth::Usable);
        assert_eq!(lane.decode_health(), DecodeHealth::Quarantined);
    }
}

#[cfg(test)]
mod commit_step_tests {
    use super::*;

    /// A device-free state with an SWA ring of 8 rows and a full visit of 32.
    fn stub() -> Inkling2GpuState {
        let mut gs = Inkling2GpuState::cpu_stub();
        gs.visit_rows = vec![8, 32];
        gs.visit_pos_tags = vec![vec![0; 8], vec![0; 32]];
        gs.visit_cap = vec![0, 0];
        gs
    }

    #[test]
    fn one_row_step_publishes_tag_cursor_and_seq_pos_together() {
        let mut gs = stub();
        for pos in 0..12 {
            gs.commit_step_rows(pos, 1);
            assert_eq!(gs.seq_pos, pos + 1);
            assert_eq!(gs.visit_cap, vec![pos + 1, pos + 1]);
            assert_eq!(gs.visit_pos_tags[0][pos % 8], pos as u32);
            assert_eq!(gs.visit_pos_tags[1][pos], pos as u32);
        }
    }

    #[test]
    fn a_block_wider_than_the_ring_keeps_only_the_trailing_rows() {
        let mut gs = stub();
        gs.commit_step_rows(0, 20);
        assert_eq!((gs.seq_pos, gs.visit_cap.clone()), (20, vec![20, 20]));
        // Ring of 8: rows 12..20 survive, each in slot `pos % 8`.
        for pos in 12..20 {
            assert_eq!(gs.visit_pos_tags[0][pos % 8], pos as u32);
        }
        // The full visit holds every row.
        for pos in 0..20 {
            assert_eq!(gs.visit_pos_tags[1][pos], pos as u32);
        }
        // The next block reads true positions through the staged gather map.
        let (slots, dists) = swa_gather_map(&gs.visit_pos_tags[0], 20, 20, 8).unwrap();
        assert_eq!(slots.len(), 8);
        assert_eq!(dists[0], 7);
    }

    #[test]
    fn planted_fault_is_one_shot_and_moves_no_cursor() {
        // The lab seam fails a step before it commits; the cursors stay as the
        // last committed step left them.
        let mut gs = stub();
        gs.commit_step_rows(0, 5);
        let before = (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone());
        let planted = gs.eager_fault_check(5, 1, 3);
        assert!(planted.is_ok(), "nothing armed");
        gs.lab_plant_eager_fault(5, 3);
        // Armed for another visit / another position: no fault.
        assert!(gs.eager_fault_check(5, 1, 2).is_ok());
        assert!(gs.eager_fault_check(6, 1, 3).is_ok());
        // Armed visit and covered position: one fault, then disarmed.
        let e = gs.eager_fault_check(4, 3, 3).unwrap_err();
        assert!(e.contains("planted host fault at pos 5, visit 3"), "{e}");
        assert!(gs.eager_fault_check(4, 3, 3).is_ok(), "one-shot");
        assert_eq!(
            (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone()),
            before
        );
    }
}

#[cfg(test)]
mod compact_controller_tests {
    use super::*;

    /// The incumbent hi/lo split of one F32 value (`hl_split` of `rdna-compute/src/inkling2_hilo.rs`):
    /// `hi = f16(v)` (round to nearest even), `lo = f16((v - hi) * 2048)`.
    fn hl_split(v: f32) -> (u16, u16) {
        let hi = half::f16::from_f32(v);
        let lo = half::f16::from_f32((v - hi.to_f32()) * 2048.0);
        (hi.to_bits(), lo.to_bits())
    }

    /// The exhaustive 65,536-pattern widen oracle, host side: the compact kernels feed a stored half
    /// as `hi` with `lo = +0`; that must equal `hl_split(widen(h))` for every finite half (normals,
    /// subnormals, `+0` and `-0`), and the loader must refuse exactly the non-finite ones. (The GPU
    /// side of the same oracle is `rdna-compute/tests/inkling2_h1_compact_hw.rs`.)
    #[test]
    fn every_finite_half_splits_to_itself_and_plus_zero_and_the_rest_are_refused() {
        let (mut finite, mut refused) = (0usize, 0usize);
        let (mut neg_zero, mut subnormal) = (0usize, 0usize);
        for bits in 0..=u16::MAX {
            let h = half::f16::from_bits(bits);
            let bytes = bits.to_le_bytes();
            let non_finite = first_non_finite_half(&bytes).is_some();
            assert_eq!(non_finite, !h.is_finite(), "pattern {bits:#06x}");
            if non_finite {
                refused += 1;
                continue;
            }
            finite += 1;
            let wide = h.to_f32();
            // The widen is exact and keeps the sign of zero.
            assert_eq!(half::f16::from_f32(wide).to_bits(), bits, "{bits:#06x}");
            assert_eq!(wide.is_sign_negative(), bits & 0x8000 != 0, "{bits:#06x}");
            assert_eq!(hl_split(wide), (bits, 0), "pattern {bits:#06x}");
            neg_zero += (bits == 0x8000) as usize;
            subnormal += (bits & 0x7c00 == 0 && bits & 0x3ff != 0) as usize;
        }
        assert_eq!(finite, 65_536 - 2 * 1024);
        assert_eq!(refused, 2 * 1024);
        assert_eq!((neg_zero, subnormal), (1, 2 * 1023));
    }

    #[test]
    fn the_first_non_finite_half_is_named() {
        let halves = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
        assert_eq!(first_non_finite_half(&[]), None);
        assert_eq!(
            first_non_finite_half(&halves(&[0x3c00, 0x8000, 0x0001, 0x7bff, 0xfbff])),
            None
        );
        assert_eq!(
            first_non_finite_half(&halves(&[0x3c00, 0x7c00, 0x7e00])),
            Some(1)
        );
        assert_eq!(first_non_finite_half(&halves(&[0x3c00, 0xfc01])), Some(1));
        assert_eq!(first_non_finite_half(&halves(&[0xfe00])), Some(0));
    }

    #[test]
    fn only_a_finite_qt1_tensor_of_the_exact_shape_is_eligible() {
        let halves = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
        let ok = halves(&[0x3c00, 0x8000, 0x0001, 0x7bff, 0x0000, 0xfbff]);
        assert!(check_compact_controller("w", 1, &ok, &[2, 3]).is_ok());
        // Not F16 (F32 qt2, Q8 qt3): no silent F32 route.
        for qt in [0u8, 2, 3, 13] {
            let e = check_compact_controller("w", qt, &ok, &[2, 3]).unwrap_err();
            assert!(
                e.contains("must be F16") && e.contains("no F32 fallback"),
                "{e}"
            );
        }
        // Wrong element count.
        assert!(check_compact_controller("w", 1, &ok, &[2, 2]).is_err());
        assert!(check_compact_controller("w", 1, &ok[..10], &[2, 3]).is_err());
        // A non-finite half anywhere fails the load, naming the tensor and the half.
        for bad in [0x7c00u16, 0xfc00, 0x7e00, 0xffff] {
            for at in 0..6 {
                let mut v = vec![0x3c00u16; 6];
                v[at] = bad;
                let e =
                    check_compact_controller("layer6.gain", 1, &halves(&v), &[2, 3]).unwrap_err();
                assert!(
                    e.contains("layer6.gain") && e.contains(&format!("half {at}")),
                    "{e}"
                );
            }
        }
    }
}
