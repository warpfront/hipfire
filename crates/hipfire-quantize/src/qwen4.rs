// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

//! Streaming producer for the native Qwen4/Qwen3.8-Flash-Next artifact.
//!
//! This path is deliberately separate from the legacy model recipes.  It reads
//! safetensors payloads with positional, bounded reads, quantizes complete
//! logical rows, and writes the HFQM index before any large payload is copied.
//! No source tensor (and in particular no stacked expert tensor or PLE shard) is
//! ever collected into one `Vec<u8>`.
//!
//! Production admission is config/index-driven.  The expected shard, tensor,
//! I64, vision and output-entry counts, the PLE row geometry and the routed
//! expert geometry are derived from the parsed `config.json` and the source's
//! own safetensors index; the Flash-Next numbers survive only as a checked
//! case ([`FlashNextPins`]) applied when the parsed profile is Flash-Next.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hipfire_arch_qwen4::config::{Qwen4Config, Qwen4FfnConfig, Qwen4PleConfig};
use hipfire_arch_qwen4::ple::PleHashMetadata;
use hipfire_arch_qwen4::weights::{Qwen4Manifest, ROUTED_DOWN_DTYPE, ROUTED_GATE_UP_DTYPE};
use hipfire_runtime::weight_manifest::ShardPolicy;
use rdna_compute::DType;
use serde_json::{json, Map, Value};

use crate::quant_e8::quantize_mfp4g32_e8_soa_2d;
use crate::quant_fwht::{
    gen_fwht_signs, quantize_mq4g128v2, quantize_mq4g128v2_symmetric, quantize_mq4g256v2,
    quantize_mq4g256v2_symmetric, quantize_mq6g256v2, quantize_mq6g256v2_symmetric,
};
use crate::quant_q4::quantize_q8f16;
use crate::qwen4_expert_codes::{
    trunk_expert_layer, ExpertCodeSet, ExpertMatrix, RecordStatus,
    CALIBRATION as EXPERT_CALIBRATION, METADATA_KEY as EXPERT_CALIBRATION_KEY,
    RTN_SYM_CALIBRATION as EXPERT_RTN_SYM_CALIBRATION,
};

#[cfg(feature = "qwen4-dev-profiles")]
mod dev_tiny;
#[cfg(feature = "qwen4-dev-profiles")]
pub(crate) use dev_tiny::{run_dev_tiny_cli, Qwen4DevTinyEncoding};

mod stock_fp8;
pub(crate) use stock_fp8::run_stock_fp8_cli;
pub(crate) use stock_fp8::run_stock_fp8_mtp_sidecar_cli;
mod vision;
pub(crate) use vision::run_vision_cli;

/// SoA row geometry: `16 + ((n_blocks + 15) >> 4) << 4 + n_blocks * 16`, with
/// `n_blocks = k / 32`.  Returned as `(row_stride, extent)`; the padded scale
/// block is why this cannot go through the uniform `(group, bytes)` model.
///
/// The `K % 256` precondition is the encoder's own, not a cosmetic tightening:
/// rows are rotated in 256-wide FWHT segments and the decode GEMV/GEMM assert
/// the same alignment, so an E8 payload whose K only satisfied the 32-weight
/// block size would pass every byte count here and then panic at encode time.
fn mfp4e8soa_row_geometry(rows: u64, k: u64) -> Result<(u64, u64), Qwen4Error> {
    if k == 0 || k % MFP4G32E8SOA_K_ALIGNMENT != 0 {
        return Err(Qwen4Error::Invalid(format!(
            "MFP4G32E8SOA requires a nonzero K multiple of {MFP4G32E8SOA_K_ALIGNMENT}, got K={k}"
        )));
    }
    let n_blocks = k / MFP4G32E8SOA_BLOCK_SIZE;
    let scale_padded = ((n_blocks + 15) >> 4) << 4;
    let row_stride = 16u64
        .checked_add(scale_padded)
        .and_then(|bytes| bytes.checked_add(n_blocks.checked_mul(16)?))
        .ok_or_else(|| Qwen4Error::Invalid("MFP4G32E8SOA row stride overflows".to_string()))?;
    let extent = rows
        .checked_mul(row_stride)
        .ok_or_else(|| Qwen4Error::Invalid("MFP4G32E8SOA extent overflows".to_string()))?;
    Ok((row_stride, extent))
}
use hipfire_quantize::float16::bf16_to_f32;

/// Native Qwen4 architecture ID reserved by the runtime registry.
pub(crate) const QWEN4_ARCH_ID: u32 = 16;

const QWEN4_PLE_VERSION: u32 = 1;
/// The three exact I64 hash-metadata arrays a PLE-carrying checkpoint holds
/// (layer multipliers, head offsets, head vocabulary sizes).
const PLE_I64_RECORD_COUNT: usize = 3;
const MQ4G256V2_GROUP_SIZE: u64 = 256;
const MQ4G256V2_GROUP_BYTES: u64 = 136;
const MQ4G128V2_GROUP_SIZE: u64 = 128;
const MQ4G128V2_GROUP_BYTES: u64 = 68;
const MQ4G256V2_QUANT_TYPE: u8 = 44;
const MQ4G128V2_QUANT_TYPE: u8 = 53;
/// W3G256 (qt=60) / W3G128 (qt=61): 3.125 bpw symmetric planar W3 (50 B/128 weights effective).
const W3G256_GROUP_SIZE: u64 = 256;
const W3G256_GROUP_BYTES: u64 = 100;
const W3G128_GROUP_SIZE: u64 = 128;
const W3G128_GROUP_BYTES: u64 = 50;
const W3G256_QUANT_TYPE: u8 = 60;
const W3G128_QUANT_TYPE: u8 = 61;
/// W6G256 (qt=62) / W6G128 (qt=63): 6.125 bpw symmetric planar W6 (98 B/128 weights effective).
const W6G256_GROUP_SIZE: u64 = 256;
const W6G256_GROUP_BYTES: u64 = 196;
const W6G128_GROUP_SIZE: u64 = 128;
const W6G128_GROUP_BYTES: u64 = 98;
const W6G256_QUANT_TYPE: u8 = 62;
const W6G128_QUANT_TYPE: u8 = 63;
/// W5G256 (qt=64) / W5G128 (qt=65): 5.125 bpw symmetric planar W5 (82 B/128 weights effective).
const W5G256_GROUP_SIZE: u64 = 256;
const W5G256_GROUP_BYTES: u64 = 164;
const W5G128_GROUP_SIZE: u64 = 128;
const W5G128_GROUP_BYTES: u64 = 82;
const W5G256_QUANT_TYPE: u8 = 64;
const W5G128_QUANT_TYPE: u8 = 65;
/// W2G256 (qt=66) / W2G128 (qt=67): 2.125 bpw symmetric planar W2 (34 B/128 weights effective).
const W2G256_GROUP_SIZE: u64 = 256;
const W2G256_GROUP_BYTES: u64 = 68;
const W2G128_GROUP_SIZE: u64 = 128;
const W2G128_GROUP_BYTES: u64 = 34;
const W2G256_QUANT_TYPE: u8 = 66;
const W2G128_QUANT_TYPE: u8 = 67;
/// NL3G256 (qt=68) / NL3G128 (qt=69): 3.375 bpw non-uniform G=16 planar NL3 (54 B/128 weights).
const NL3G256_GROUP_SIZE: u64 = 256;
const NL3G256_GROUP_BYTES: u64 = 108;
const NL3G128_GROUP_SIZE: u64 = 128;
const NL3G128_GROUP_BYTES: u64 = 54;
const NL3G256_QUANT_TYPE: u8 = 68;
const NL3G128_QUANT_TYPE: u8 = 69;
/// NL4G256 (qt=70) / NL4G128 (qt=71): 4.375 bpw non-uniform G=16 planar NL4 (70 B/128 weights).
const NL4G256_GROUP_SIZE: u64 = 256;
const NL4G256_GROUP_BYTES: u64 = 140;
const NL4G128_GROUP_SIZE: u64 = 128;
const NL4G128_GROUP_BYTES: u64 = 70;
const NL4G256_QUANT_TYPE: u8 = 70;
const NL4G128_QUANT_TYPE: u8 = 71;
/// NL34G256 (qt=72) / NL34G128 (qt=73): per-expert mixed NL3/NL4 with 256 B mask header
/// (`[u32 mask[8] LE; 224 B zeros]`) + tightly packed per-expert NL3 (54 B/128) or NL4 (70 B/128) slabs.
const NL34G256_GROUP_SIZE: u64 = 256;
const NL34G128_GROUP_SIZE: u64 = 128;
const NL34G256_QUANT_TYPE: u8 = 72;
const NL34G128_QUANT_TYPE: u8 = 73;
const NL34_HEADER_BYTES: u64 = 256;
/// NL234G256 (qt=74) / NL234G128 (qt=75): per-expert 3-tier mixed NL2/NL3/NL4 with 256 B header
/// (`[u32 nl4_mask[8] LE; u32 nl2_mask[8] LE; 192 B zeros]`) + tight NL2 (38 B/128), NL3 (54 B/128),
/// or NL4 (70 B/128) slabs.
const NL2G128_GROUP_BYTES: u64 = 38;
const NL234G256_GROUP_SIZE: u64 = 256;
const NL234G128_GROUP_SIZE: u64 = 128;
const NL234G256_QUANT_TYPE: u8 = 74;
const NL234G128_QUANT_TYPE: u8 = 75;
/// MQ6G256V2 (qt=47) shares the aligned-K 256 group with MQ4G256V2 but carries
/// four more bits per weight (200 B/group instead of 136 B/group).
const MQ6G256V2_GROUP_SIZE: u64 = 256;
const MQ6G256V2_GROUP_BYTES: u64 = 200;
const MQ6G256V2_QUANT_TYPE: u8 = 47;
/// Q8F16 (qt=3): f16 scale + 32 int8 per block, 34 bytes per 32 weights.  Not
/// FWHT-rotated, and the tier the MoE fixed classes (embed, lm_head, router)
/// take instead of a four-bit matrix format.
const Q8F16_BLOCK_SIZE: u64 = 32;
const Q8F16_BLOCK_BYTES: u64 = 34;
const Q8F16_QUANT_TYPE: u8 = 3;
/// MFP4G32E8SOA (qt=35): E8 lattice VQ over 32-weight blocks, 4.25 bpw, FWHT-rotated
/// with the same 256-wide basis as the MQ4/MQ6 families.  SoA layout is the only
/// one with both a dense decode GEMV and a dense prefill GEMM on gfx1151.
const MFP4G32E8SOA_QUANT_TYPE: u8 = 35;
const MFP4G32E8SOA_BLOCK_SIZE: u64 = 32;
/// One FWHT-256 rotation segment: the unit the encoder rotates and the decode
/// kernels assert (`assert!(k % 256 == 0)`).
const MFP4G32E8SOA_K_ALIGNMENT: u64 = 256;
/// Raw signed-I64 records are a distinct HFQ type.  TidI32 is not a valid
/// representation for Qwen4's hash metadata. (qt=52 is MQ4G256V2L.)
const QWEN4_I64_QUANT_TYPE: u8 = 54;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CONFIG_BYTES: u64 = 16 * 1024 * 1024;
const MAX_REOPEN_REGION_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;
/// Admission numbers of the pinned Qwen3.8-Flash-Next checkpoint.
///
/// Production admission is config/index-driven: the expected shard, tensor,
/// I64, vision and output-entry counts and the PLE / MoE geometry are derived
/// from the parsed config, its manifest and the source's own shard index (see
/// [`SourceAdmission`] and [`ModelGeometry`]), so another pinned MoE profile
/// is admitted without touching this table.  When the parsed profile is
/// Flash-Next, [`FlashNextPins::check`] additionally asserts every derived
/// value against the table, so a Flash-Next config that drifts from the pinned
/// checkpoint is still refused.  The stock-FP8 recipes, which only ever read
/// the Flash-Next checkpoint, use the table directly.
///
/// The pinned checkpoint contains 1,658 records: 1,655 BF16 (including the
/// positively excluded vision tower) and three exact I64 metadata arrays.
#[derive(Clone, Copy, Debug)]
struct FlashNextPins {
    shard_count: usize,
    source_tensor_count: usize,
    bf16_tensor_count: usize,
    i64_tensor_count: usize,
    vision_tensor_count: usize,
    output_entry_count: usize,
    ple_shard_count: usize,
    ple_shard_rows: u64,
    ple_row_width: u64,
    ple_head_count: usize,
    ple_padding_multiple: u64,
    routed_experts: u64,
    router_top_k: u32,
    hidden_width: u64,
    /// Stacked gate+up rows per expert (`2 * moe_intermediate_size`).
    gate_up_rows: u64,
    /// Routed down-projection K (`moe_intermediate_size`).
    down_k: u64,
    // Derived from the pinned config plus all 1,658 safetensors headers.  The
    // payload is not read to compute these values; they are regression anchors
    // for the production preflight's dynamic prediction.
    #[cfg(test)]
    metadata_bytes: u64,
    #[cfg(test)]
    index_bytes: u64,
    #[cfg(test)]
    payload_bytes: u64,
    /// Two tier changes move the pinned checkpoint's stored size away from its
    /// source payload: the Q8 trunk tier (3,759,329,280 B below the previously
    /// pinned matrices) and the PLE row tier (128 x 2,500,012 x (320 - 170) =
    /// 48,000,230,400 B). Both terms are asserted in
    /// `pinned_output_prediction_is_exact_before_payload_reads`, so a drift in
    /// either tier trips the anchor.
    #[cfg(test)]
    predicted_output_bytes: u64,
}

const FLASH_NEXT_PINS: FlashNextPins = FlashNextPins {
    shard_count: 131,
    source_tensor_count: 1_658,
    bf16_tensor_count: 1_655,
    i64_tensor_count: 3,
    vision_tensor_count: 333,
    output_entry_count: 1_325,
    ple_shard_count: 128,
    ple_shard_rows: 2_500_012,
    ple_row_width: 160,
    ple_head_count: 16,
    ple_padding_multiple: 128,
    routed_experts: 512,
    router_top_k: 10,
    hidden_width: 2_560,
    gate_up_rows: 1_280,
    down_k: 640,
    #[cfg(test)]
    metadata_bytes: 4_000,
    #[cfg(test)]
    index_bytes: 116_418,
    #[cfg(test)]
    payload_bytes: 177_986_811_416,
    #[cfg(test)]
    predicted_output_bytes: 126_227_374_616,
};
/// Default bounded source row chunk. Quantized matrices derive a smaller
/// physical chunk when raw BF16, decoded F32, and encoded output together
/// approach the 96 MiB aggregate scratch ceiling.
pub(crate) const DEFAULT_ROW_CHUNK: usize = 4_096;
/// External PLE shards are quantized to Q8F16 rows on write; the chunk bounds
/// both the BF16 read and the f32 decode for one bounded pass. A 65,536-row
/// range is a ~20 MiB source request (plus decode and encode scratch) while
/// reducing HTTP request overhead for the 128 large PLE shards.
const EXTERNAL_PLE_ROW_CHUNK: usize = 65_536;
const MAX_CHUNK_BYTES: u64 = 96 * 1024 * 1024;
/// Do not let an accidental CLI value turn a row stream into a tensor buffer.
const MAX_ROW_CHUNK: usize = 4_096;
const CAPACITY_OVERRIDE_ENV: &str = "HIPFIRE_QWEN4_CAPACITY_BYTES";
/// Number of retries after the initial remote range attempt.  Retries are
/// deliberately bounded because every failed range is replayed from byte zero.
const REMOTE_RANGE_MAX_RETRIES: usize = 4;
const REMOTE_RANGE_RETRY_BACKOFF_MS: u64 = 250;
const REMOTE_RANGE_RETRY_BACKOFF_MAX_MS: u64 = 1_000;

fn validate_row_chunk(row_chunk: usize) -> Result<(), Qwen4Error> {
    if row_chunk == 0 || row_chunk > MAX_ROW_CHUNK {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 row chunk must be in 1..={MAX_ROW_CHUNK}, got {row_chunk}"
        )));
    }
    Ok(())
}

fn qwen4_quantized_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::MQ4G256V2
            | DType::MQ4G128V2
            | DType::MQ6G256V2
            | DType::MFP4G32E8SOA
            | DType::Q8_0
            | DType::W3G256
            | DType::W3G128
            | DType::W6G256
            | DType::W6G128
            | DType::W5G256
            | DType::W5G128
            | DType::W2G256
            | DType::W2G128
            | DType::NL3G256
            | DType::NL3G128
            | DType::NL4G256
            | DType::NL4G128
            | DType::NL34G256
            | DType::NL34G128
            | DType::NL234G256
            | DType::NL234G128
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LayerGrid {
    W2,
    W3,
    Nl3,
    Nl34,
    Nl234,
    Mq4,
    Nl4,
    W5,
    W6,
}

impl LayerGrid {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "w2" => Ok(Self::W2),
            "w3" => Ok(Self::W3),
            "nl3" => Ok(Self::Nl3),
            "nl34" => Ok(Self::Nl34),
            "nl234" => Ok(Self::Nl234),
            "mq4" | "symmetric" | "w4" => Ok(Self::Mq4),
            "nl4" => Ok(Self::Nl4),
            "w5" => Ok(Self::W5),
            "w6" => Ok(Self::W6),
            other => Err(format!(
                "unknown layer grid `{other}` (expected w2, w3, nl3, nl34, nl234, mq4, nl4, w5, or w6)"
            )),
        }
    }

    fn dtype(self, kind: ExpertKind) -> DType {
        match (self, kind) {
            (Self::W2, ExpertKind::GateUp) => DType::W2G256,
            (Self::W2, ExpertKind::Down) => DType::W2G128,
            (Self::W3, ExpertKind::GateUp) => DType::W3G256,
            (Self::W3, ExpertKind::Down) => DType::W3G128,
            (Self::Nl3, ExpertKind::GateUp) => DType::NL3G256,
            (Self::Nl3, ExpertKind::Down) => DType::NL3G128,
            (Self::Nl34, ExpertKind::GateUp) => DType::NL34G256,
            (Self::Nl34, ExpertKind::Down) => DType::NL34G128,
            (Self::Nl234, ExpertKind::GateUp) => DType::NL234G256,
            (Self::Nl234, ExpertKind::Down) => DType::NL234G128,
            (Self::Mq4, ExpertKind::GateUp) => DType::MQ4G256V2,
            (Self::Mq4, ExpertKind::Down) => DType::MQ4G128V2,
            (Self::Nl4, ExpertKind::GateUp) => DType::NL4G256,
            (Self::Nl4, ExpertKind::Down) => DType::NL4G128,
            (Self::W5, ExpertKind::GateUp) => DType::W5G256,
            (Self::W5, ExpertKind::Down) => DType::W5G128,
            (Self::W6, ExpertKind::GateUp) => DType::W6G256,
            (Self::W6, ExpertKind::Down) => DType::W6G128,
        }
    }

    fn from_dtype(dtype: DType) -> Option<(bool, Self)> {
        match dtype {
            DType::W2G256 => Some((false, Self::W2)),
            DType::W2G128 => Some((true, Self::W2)),
            DType::W3G256 => Some((false, Self::W3)),
            DType::W3G128 => Some((true, Self::W3)),
            DType::NL3G256 => Some((false, Self::Nl3)),
            DType::NL3G128 => Some((true, Self::Nl3)),
            DType::NL34G256 => Some((false, Self::Nl34)),
            DType::NL34G128 => Some((true, Self::Nl34)),
            DType::NL234G256 => Some((false, Self::Nl234)),
            DType::NL234G128 => Some((true, Self::Nl234)),
            DType::MQ4G256V2 => Some((false, Self::Mq4)),
            DType::MQ4G128V2 => Some((true, Self::Mq4)),
            DType::NL4G256 => Some((false, Self::Nl4)),
            DType::NL4G128 => Some((true, Self::Nl4)),
            DType::W5G256 => Some((false, Self::W5)),
            DType::W5G128 => Some((true, Self::W5)),
            DType::W6G256 => Some((false, Self::W6)),
            DType::W6G128 => Some((true, Self::W6)),
            _ => None,
        }
    }
}

fn parse_nl34_hot_mask(spec: &str) -> Result<[u32; 8], String> {
    let mut mask = [0u32; 8];
    if let Some(rest) = spec.strip_prefix("hot=") {
        let rest = rest.trim();
        if rest.is_empty() || rest.eq_ignore_ascii_case("none") {
            return Ok(mask);
        }
        for tok in rest.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let e: usize = tok
                .parse()
                .map_err(|_| format!("invalid NL34 expert index `{tok}`"))?;
            if e >= 256 {
                return Err(format!("NL34 expert index {e} out of range 0..256"));
            }
            mask[e >> 5] |= 1u32 << (e & 31);
        }
        return Ok(mask);
    }
    let hex = spec.strip_prefix("hex:").unwrap_or(spec);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid NL34 mask `{spec}` (expected `hot=e0,e1,...` or 64-hex-char LE bytes)"
        ));
    }
    let mut bytes = [0u8; 32];
    for i in 0..32 {
        bytes[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
            .map_err(|_| format!("invalid hex byte in NL34 mask `{spec}`"))?;
    }
    for w in 0..8 {
        mask[w] = u32::from_le_bytes([
            bytes[4 * w],
            bytes[4 * w + 1],
            bytes[4 * w + 2],
            bytes[4 * w + 3],
        ]);
    }
    Ok(mask)
}

#[inline]
fn nl34_is_hot(mask: &[u32; 8], expert: usize) -> bool {
    ((mask[expert >> 5] >> (expert & 31)) & 1) != 0
}

fn nl34_data_len(
    experts: u64,
    rows: u64,
    k: u64,
    group_size: u64,
    mask: &[u32; 8],
) -> Result<u64, Qwen4Error> {
    if experts == 0 || experts > 256 || k == 0 || k % group_size != 0 {
        return Err(Qwen4Error::Invalid(format!(
            "NL34 invalid geometry E={experts} R={rows} K={k} (group_size={group_size})"
        )));
    }
    let hot = (0..experts as usize)
        .filter(|&e| nl34_is_hot(mask, e))
        .count() as u64;
    let cold = experts - hot;
    let nl3_exp = rows
        .checked_mul(k / 128)
        .and_then(|v| v.checked_mul(NL3G128_GROUP_BYTES))
        .ok_or_else(|| Qwen4Error::Invalid("NL34 NL3 expert size overflows".to_string()))?;
    let nl4_exp = rows
        .checked_mul(k / 128)
        .and_then(|v| v.checked_mul(NL4G128_GROUP_BYTES))
        .ok_or_else(|| Qwen4Error::Invalid("NL34 NL4 expert size overflows".to_string()))?;
    NL34_HEADER_BYTES
        .checked_add(
            cold.checked_mul(nl3_exp)
                .ok_or_else(|| Qwen4Error::Invalid("NL34 cold bytes overflow".to_string()))?,
        )
        .and_then(|v| v.checked_add(hot.checked_mul(nl4_exp)?))
        .ok_or_else(|| Qwen4Error::Invalid("NL34 total bytes overflow".to_string()))
}

fn parse_nl34_cold_mask(spec: &str) -> Result<[u32; 8], String> {
    if let Some(rest) = spec.strip_prefix("cold=") {
        parse_nl34_hot_mask(&format!("hot={rest}"))
    } else {
        parse_nl34_hot_mask(spec)
    }
}

fn nl234_data_len(
    experts: u64,
    rows: u64,
    k: u64,
    group_size: u64,
    hot_mask: &[u32; 8],
    cold_mask: &[u32; 8],
) -> Result<u64, Qwen4Error> {
    if experts == 0 || experts > 256 || k == 0 || k % group_size != 0 {
        return Err(Qwen4Error::Invalid(format!(
            "NL234 invalid geometry E={experts} R={rows} K={k} (group_size={group_size})"
        )));
    }
    let mut n_hot = 0u64;
    let mut n_cold = 0u64;
    for e in 0..experts as usize {
        let h = nl34_is_hot(hot_mask, e);
        let c = nl34_is_hot(cold_mask, e);
        if h && c {
            return Err(Qwen4Error::Invalid(format!(
                "NL234 expert {e} is marked both hot (NL4) and cold (NL2)"
            )));
        }
        if h {
            n_hot += 1;
        } else if c {
            n_cold += 1;
        }
    }
    let n_mid = experts - n_hot - n_cold;
    let groups = rows
        .checked_mul(k / 128)
        .ok_or_else(|| Qwen4Error::Invalid("NL234 groups overflow".to_string()))?;
    let nl2_exp = groups * NL2G128_GROUP_BYTES;
    let nl3_exp = groups * NL3G128_GROUP_BYTES;
    let nl4_exp = groups * NL4G128_GROUP_BYTES;
    NL34_HEADER_BYTES
        .checked_add(n_cold * nl2_exp + n_mid * nl3_exp + n_hot * nl4_exp)
        .ok_or_else(|| Qwen4Error::Invalid("NL234 total bytes overflow".to_string()))
}

#[derive(Clone, Debug)]
pub(crate) struct LayerMapEntry {
    pub(crate) gate_up: LayerGrid,
    pub(crate) down: LayerGrid,
    pub(crate) codes_dir: Option<PathBuf>,
    pub(crate) nl4_codes_dir: Option<PathBuf>,
    pub(crate) nl2_codes_dir: Option<PathBuf>,
    pub(crate) hot_mask: Option<[u32; 8]>,
    pub(crate) cold_mask: Option<[u32; 8]>,
}

pub(crate) fn parse_layer_map_file(path: &Path) -> Result<BTreeMap<usize, LayerMapEntry>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read failed: {e}"))?;
    let mut map = BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        // Only treat `#` as a trailing comment when preceded by whitespace so `#` inside a
        // directory path is preserved.
        let line = match trimmed.find(" #").or_else(|| trimmed.find("\t#")) {
            Some(pos) => trimmed[..pos].trim(),
            None => trimmed,
        };
        if line.is_empty() {
            continue;
        }
        let (lhs, rhs) = line.split_once(':').ok_or_else(|| {
            format!(
                "line {}: expected `<layer>: <gate_up> <down> [codes_dir [nl4_codes_dir [nl2_codes_dir] mask...]]`",
                idx + 1
            )
        })?;
        let parts: Vec<&str> = rhs.split_whitespace().collect();
        let (gu, dn, codes_dir, nl4_codes_dir, nl2_codes_dir, hot_mask, cold_mask) =
            match parts.as_slice() {
                [both] => {
                    let g = LayerGrid::parse(both)?;
                    (g, g, None, None, None, None, None)
                }
                [gu, dn] => (
                    LayerGrid::parse(gu)?,
                    LayerGrid::parse(dn)?,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                [gu, dn, dir] => (
                    LayerGrid::parse(gu)?,
                    LayerGrid::parse(dn)?,
                    Some(PathBuf::from(dir)),
                    None,
                    None,
                    None,
                    None,
                ),
                [gu, dn, nl3_dir, nl4_dir, mask_spec] => {
                    let nl3_p = if *nl3_dir == "-" {
                        None
                    } else {
                        Some(PathBuf::from(nl3_dir))
                    };
                    let nl4_p = if *nl4_dir == "-" {
                        None
                    } else {
                        Some(PathBuf::from(nl4_dir))
                    };
                    let mask = parse_nl34_hot_mask(mask_spec)
                        .map_err(|e| format!("line {}: {e}", idx + 1))?;
                    (
                        LayerGrid::parse(gu)?,
                        LayerGrid::parse(dn)?,
                        nl3_p,
                        nl4_p,
                        None,
                        Some(mask),
                        None,
                    )
                }
                [gu, dn, nl3_dir, nl4_dir, nl2_dir, hot_spec, cold_spec] => {
                    let opt_p = |s: &str| {
                        if s == "-" {
                            None
                        } else {
                            Some(PathBuf::from(s))
                        }
                    };
                    let hmask = parse_nl34_hot_mask(hot_spec)
                        .map_err(|e| format!("line {}: {e}", idx + 1))?;
                    let cmask = parse_nl34_cold_mask(cold_spec)
                        .map_err(|e| format!("line {}: {e}", idx + 1))?;
                    for w in 0..8 {
                        if (hmask[w] & cmask[w]) != 0 {
                            return Err(format!(
                                "line {}: NL234 hot and cold masks overlap in word {w}",
                                idx + 1
                            ));
                        }
                    }
                    (
                        LayerGrid::parse(gu)?,
                        LayerGrid::parse(dn)?,
                        opt_p(nl3_dir),
                        opt_p(nl4_dir),
                        opt_p(nl2_dir),
                        Some(hmask),
                        Some(cmask),
                    )
                }
                _ => {
                    return Err(format!(
                        "line {}: expected 1, 2, 3, 5, or 7 tokens after `:`",
                        idx + 1
                    ))
                }
            };
        if (gu == LayerGrid::Nl34 || dn == LayerGrid::Nl34) && hot_mask.is_none() {
            return Err(format!(
                "line {}: `nl34` requires `<nl3_dir|-> <nl4_dir|-> <hot=...|64-hex>`",
                idx + 1
            ));
        }
        if (gu == LayerGrid::Nl234 || dn == LayerGrid::Nl234)
            && (hot_mask.is_none() || cold_mask.is_none())
        {
            return Err(format!(
                "line {}: `nl234` requires `<nl3_dir|-> <nl4_dir|-> <nl2_dir|-> <hot=...> <cold=...>`",
                idx + 1
            ));
        }
        let entry = LayerMapEntry {
            gate_up: gu,
            down: dn,
            codes_dir,
            nl4_codes_dir,
            nl2_codes_dir,
            hot_mask,
            cold_mask,
        };
        const MAX_LAYER_INDEX: usize = 1024;
        let mut added = 0usize;
        for tok in lhs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((a, b)) = tok.split_once('-') {
                let lo: usize = a
                    .parse()
                    .map_err(|_| format!("line {}: invalid range `{tok}`", idx + 1))?;
                let hi: usize = b
                    .parse()
                    .map_err(|_| format!("line {}: invalid range `{tok}`", idx + 1))?;
                if hi < lo || hi > MAX_LAYER_INDEX {
                    return Err(format!(
                        "line {}: invalid layer range `{tok}` (need lo <= hi <= {MAX_LAYER_INDEX})",
                        idx + 1
                    ));
                }
                for l in lo..=hi {
                    if map.insert(l, entry.clone()).is_some() {
                        return Err(format!(
                            "line {}: duplicate layer {l} in layer map",
                            idx + 1
                        ));
                    }
                    added += 1;
                }
            } else {
                let l: usize = tok
                    .parse()
                    .map_err(|_| format!("line {}: invalid layer `{tok}`", idx + 1))?;
                if l > MAX_LAYER_INDEX {
                    return Err(format!(
                        "line {}: layer `{tok}` exceeds maximum {MAX_LAYER_INDEX}",
                        idx + 1
                    ));
                }
                if map.insert(l, entry.clone()).is_some() {
                    return Err(format!(
                        "line {}: duplicate layer {l} in layer map",
                        idx + 1
                    ));
                }
                added += 1;
            }
        }
        if added == 0 {
            return Err(format!("line {}: empty layer list before `:`", idx + 1));
        }
    }
    if map.is_empty() {
        return Err("layer map defines no layers".to_string());
    }
    Ok(map)
}

pub(crate) fn parse_grid_codes_specs(
    specs: &[String],
) -> Result<BTreeMap<(bool, LayerGrid), PathBuf>, String> {
    let mut out = BTreeMap::new();
    for spec in specs {
        let (key, dir) = spec
            .split_once('=')
            .ok_or_else(|| format!("expected `<grid>=<dir>`, got `{spec}`"))?;
        let key_lc = key.trim().to_ascii_lowercase();
        let path = PathBuf::from(dir.trim());
        if let Some(base) = key_lc
            .strip_suffix("_gu")
            .or_else(|| key_lc.strip_suffix("_gate_up"))
        {
            out.insert((false, LayerGrid::parse(base)?), path);
        } else if let Some(base) = key_lc.strip_suffix("_down") {
            out.insert((true, LayerGrid::parse(base)?), path);
        } else {
            let g = LayerGrid::parse(&key_lc)?;
            out.insert((false, g), path.clone());
            out.insert((true, g), path);
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Qwen4Mode {
    Production,
    CompactFixture,
}

#[derive(Debug)]
pub(crate) struct Qwen4Options<'a> {
    pub(crate) input: &'a Path,
    pub(crate) output: &'a Path,
    pub(crate) row_chunk: usize,
    pub(crate) mode: Qwen4Mode,
    /// `--qwen4-expert-codes`: solved routed-expert records to pack instead of
    /// encoding the experts from the BF16 source.
    pub(crate) expert_codes: Option<&'a Path>,
    /// `--qwen4-w3-expert-codes`: solved W3 routed-expert records for hybrid packing.
    pub(crate) w3_expert_codes: Option<&'a Path>,
    /// `--qwen4-mq4-layers`: when `Some`, trunk layers in this set pack MQ4 and all other trunk
    /// layers pack W3.
    pub(crate) hybrid_mq4_layers: Option<BTreeSet<usize>>,
    /// `--qwen4-w6-layers`: when `Some`, trunk layers in this set pack 6.125 bpw W6 and all other
    /// trunk layers pack MQ4.
    pub(crate) hybrid_w6_layers: Option<BTreeSet<usize>>,
    /// `--qwen4-expert-grid symmetric`: encode every routed expert with the
    /// symmetric RTN encoder (implied by `expert_codes`).
    pub(crate) symmetric_experts: bool,
    /// `--qwen4-expert-grid w3`: encode/pack every routed expert in the 3.125 bpw
    /// symmetric planar W3 format (`W3G256` gate/up, `W3G128` down).
    pub(crate) w3_experts: bool,
    /// `--qwen4-expert-grid w6`: encode/pack every routed expert in the 6.125 bpw
    /// symmetric planar W6 format (`W6G256` gate/up, `W6G128` down).
    pub(crate) w6_experts: bool,
    /// `--qwen4-expert-grid w5`: encode/pack every routed expert in the 5.125 bpw
    /// symmetric planar W5 format (`W5G256` gate/up, `W5G128` down).
    pub(crate) w5_experts: bool,
    /// `--qwen4-expert-grid w2`: encode/pack every routed expert in the 2.125 bpw
    /// symmetric planar W2 format (`W2G256` gate/up, `W2G128` down).
    pub(crate) w2_experts: bool,
    /// `--qwen4-expert-grid nl3`: encode/pack every routed expert in 3.375 bpw NL3.
    pub(crate) nl3_experts: bool,
    /// `--qwen4-expert-grid nl4`: encode/pack every routed expert in 4.375 bpw NL4.
    pub(crate) nl4_experts: bool,
    /// `--qwen4-expert-down-grid`: optional independent grid for `down_proj`
    /// (enabling asymmetric expert pairs such as `W2G256 + MQ4G128V2` or `W3G256 + W5G128`).
    pub(crate) down_grid: Option<crate::cli::Qwen4ExpertGrid>,
    /// `--qwen4-layer-map`: per-layer `(gate_up, down, optional codes_dir)` overrides for RCO mixed precision.
    pub(crate) layer_map: Option<BTreeMap<usize, LayerMapEntry>>,
    /// `--qwen4-grid-codes`: per-`(is_down, LayerGrid)` solved code directories.
    pub(crate) grid_codes: BTreeMap<(bool, LayerGrid), PathBuf>,
}

impl<'a> Qwen4Options<'a> {
    pub(crate) fn new(input: &'a Path, output: &'a Path) -> Self {
        Self {
            input,
            output,
            row_chunk: DEFAULT_ROW_CHUNK,
            mode: Qwen4Mode::Production,
            expert_codes: None,
            w3_expert_codes: None,
            hybrid_mq4_layers: None,
            hybrid_w6_layers: None,
            symmetric_experts: false,
            w3_experts: false,
            w6_experts: false,
            w5_experts: false,
            w2_experts: false,
            nl3_experts: false,
            nl4_experts: false,
            down_grid: None,
            layer_map: None,
            grid_codes: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    fn compact_fixture(input: &'a Path, output: &'a Path) -> Self {
        Self {
            input,
            output,
            row_chunk: 2,
            mode: Qwen4Mode::CompactFixture,
            expert_codes: None,
            w3_expert_codes: None,
            hybrid_mq4_layers: None,
            hybrid_w6_layers: None,
            symmetric_experts: false,
            w3_experts: false,
            w6_experts: false,
            w5_experts: false,
            w2_experts: false,
            nl3_experts: false,
            nl4_experts: false,
            down_grid: None,
            layer_map: None,
            grid_codes: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Qwen4Summary {
    pub(crate) entries: usize,
    pub(crate) resident_entries: usize,
    pub(crate) expert_entries: usize,
    pub(crate) ple_shards: usize,
    pub(crate) resident_bytes: u64,
    pub(crate) external_ple_bytes: u64,
    pub(crate) predicted_output_bytes: u64,
    pub(crate) scratch_high_water_bytes: u64,
    /// `Some` when the experts were written from `--qwen4-expert-codes`.
    pub(crate) expert_codes: Option<ExpertCodesSummary>,
}

/// Routed-expert matrices (one gate/up and one down per expert) by origin under
/// `--qwen4-expert-codes`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ExpertCodesSummary {
    /// Packed from a calibrated (`measured`) record.
    pub(crate) measured_matrices: usize,
    /// Packed from a record the solver itself left at symmetric RTN.
    pub(crate) rtn_fallback_matrices: usize,
    /// No record: encoded here by the symmetric RTN encoder.
    pub(crate) no_record_matrices: usize,
}

impl ExpertCodesSummary {
    pub(crate) fn from_records(&self) -> usize {
        self.measured_matrices + self.rtn_fallback_matrices
    }
}

#[derive(Debug)]
pub(crate) enum Qwen4Error {
    Io {
        context: String,
        source: io::Error,
    },
    Json {
        context: String,
        source: serde_json::Error,
    },
    Invalid(String),
}

impl Qwen4Error {
    fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        Self::Json {
            context: context.into(),
            source,
        }
    }

    fn into_io(self) -> io::Error {
        let message = self.to_string();
        match self {
            Self::Io { source, .. } => source,
            Self::Json { .. } | Self::Invalid(_) => {
                io::Error::new(io::ErrorKind::InvalidData, message)
            }
        }
    }
}

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::Json { context, source } => write!(f, "{context}: {source}"),
            Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Qwen4Error {}

/// CLI-facing producer entry point.  The existing quantizer routes do not call
/// this function unless `--qwen4-flash-next` is explicitly selected.
pub(crate) fn run_cli(input: &Path, output: &Path) -> Result<Qwen4Summary, Qwen4Error> {
    run_cli_with_mode(
        input,
        output,
        Qwen4Mode::Production,
        None,
        None,
        None,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        None,
        BTreeMap::new(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cli_with_mode(
    input: &Path,
    output: &Path,
    mode: Qwen4Mode,
    expert_codes: Option<&Path>,
    w3_expert_codes: Option<&Path>,
    hybrid_mq4_layers: Option<BTreeSet<usize>>,
    hybrid_w6_layers: Option<BTreeSet<usize>>,
    symmetric_experts: bool,
    w3_experts: bool,
    w6_experts: bool,
    w5_experts: bool,
    w2_experts: bool,
    nl3_experts: bool,
    nl4_experts: bool,
    down_grid: Option<crate::cli::Qwen4ExpertGrid>,
    layer_map: Option<BTreeMap<usize, LayerMapEntry>>,
    grid_codes: BTreeMap<(bool, LayerGrid), PathBuf>,
) -> Result<Qwen4Summary, Qwen4Error> {
    let mut options = Qwen4Options::new(input, output);
    options.mode = mode;
    options.expert_codes = expert_codes;
    options.w3_expert_codes = w3_expert_codes;
    options.hybrid_mq4_layers = hybrid_mq4_layers;
    options.hybrid_w6_layers = hybrid_w6_layers;
    options.symmetric_experts = symmetric_experts;
    options.w3_experts = w3_experts;
    options.w6_experts = w6_experts;
    options.w5_experts = w5_experts;
    options.w2_experts = w2_experts;
    options.nl3_experts = nl3_experts;
    options.nl4_experts = nl4_experts;
    options.down_grid = down_grid;
    options.layer_map = layer_map;
    options.grid_codes = grid_codes;
    write_qwen4_artifact(&options)
}

/// Build one transactional Qwen4 HFQM artifact.
///
/// The writer's index is planned entirely from safetensors headers first.  A
/// temporary file is written and reopened with the bounded plan reader before
/// the final rename, so a malformed source or short callback never publishes
/// a partially written candidate over an existing artifact.
pub(crate) fn write_qwen4_artifact(options: &Qwen4Options<'_>) -> Result<Qwen4Summary, Qwen4Error> {
    validate_row_chunk(options.row_chunk)?;
    if options.output.exists() {
        return Err(Qwen4Error::Invalid(format!(
            "refusing to replace existing Qwen4 artifact {}",
            options.output.display()
        )));
    }
    let expert_codes = open_expert_codes(options.expert_codes)?;
    let w3_expert_codes = open_expert_codes(options.w3_expert_codes)?;
    let mut grid_code_sets: BTreeMap<(bool, LayerGrid), ExpertCodeSet> = BTreeMap::new();
    for (&key, dir) in &options.grid_codes {
        let opened = ExpertCodeSet::open(dir).map_err(Qwen4Error::Invalid)?;
        grid_code_sets.insert(key, opened);
    }
    let mut layer_code_sets_by_path: BTreeMap<PathBuf, ExpertCodeSet> = BTreeMap::new();
    let mut layer_code_paths: BTreeMap<usize, PathBuf> = BTreeMap::new();
    let mut layer_nl4_paths: BTreeMap<usize, PathBuf> = BTreeMap::new();
    let mut layer_nl2_paths: BTreeMap<usize, PathBuf> = BTreeMap::new();
    let mut layer_hot_masks: BTreeMap<usize, [u32; 8]> = BTreeMap::new();
    let mut layer_cold_masks: BTreeMap<usize, [u32; 8]> = BTreeMap::new();
    if let Some(lm) = &options.layer_map {
        for (&layer, entry) in lm {
            if let Some(dir) = &entry.codes_dir {
                if !layer_code_sets_by_path.contains_key(dir) {
                    let opened = ExpertCodeSet::open(dir).map_err(Qwen4Error::Invalid)?;
                    layer_code_sets_by_path.insert(dir.clone(), opened);
                }
                layer_code_paths.insert(layer, dir.clone());
            }
            if let Some(dir) = &entry.nl4_codes_dir {
                if !layer_code_sets_by_path.contains_key(dir) {
                    let opened = ExpertCodeSet::open(dir).map_err(Qwen4Error::Invalid)?;
                    layer_code_sets_by_path.insert(dir.clone(), opened);
                }
                layer_nl4_paths.insert(layer, dir.clone());
            }
            if let Some(dir) = &entry.nl2_codes_dir {
                if !layer_code_sets_by_path.contains_key(dir) {
                    let opened = ExpertCodeSet::open(dir).map_err(Qwen4Error::Invalid)?;
                    layer_code_sets_by_path.insert(dir.clone(), opened);
                }
                layer_nl2_paths.insert(layer, dir.clone());
            }
            if let Some(mask) = entry.hot_mask {
                layer_hot_masks.insert(layer, mask);
            }
            if let Some(mask) = entry.cold_mask {
                layer_cold_masks.insert(layer, mask);
            }
        }
    }
    let source = source_paths(options.input)?;
    let config_value = load_optional_config(&source)?.ok_or_else(|| {
        Qwen4Error::Invalid("Qwen4 input is missing required config.json".to_string())
    })?;
    if options.mode == Qwen4Mode::CompactFixture {
        if options.layer_map.is_some()
            || !options.grid_codes.is_empty()
            || options.down_grid.is_some()
        {
            return Err(Qwen4Error::Invalid(
                "--qwen4-layer-map, --qwen4-grid-codes, and --qwen4-expert-down-grid are not supported in compact-fixture mode"
                    .to_string(),
            ));
        }
        let tensors = load_inventory(&source)?;
        return write_compact_artifact(options, &source, tensors, &config_value);
    }
    // Production admission is config/index-driven: the expectations below come
    // from the parsed config, its manifest and the source's own shard index.
    // Only a Flash-Next profile is additionally held to the pinned numbers.
    let config = Qwen4Config::from_value(&config_value)
        .map_err(|error| Qwen4Error::Invalid(format!("Qwen4 config is invalid: {error}")))?;
    let manifest = Qwen4Manifest::build(&config).map_err(|error| {
        Qwen4Error::Invalid(format!("Qwen4 manifest could not be built: {error}"))
    })?;
    let geometry = ModelGeometry::from_config(&config)?;
    let admission = SourceAdmission::derive(
        &config,
        &manifest,
        &config_value,
        validate_source_shards(&source)?,
    )?;
    if config.profile.is_flash_next() {
        FLASH_NEXT_PINS.check(&admission, &geometry)?;
    }
    let tensors = load_inventory(&source)?;
    admission.validate_inventory(&tensors)?;
    let tokenizer = load_tokenizer_metadata(&source)?;

    let plan = plan_entries(
        tensors,
        options.row_chunk,
        &manifest,
        &geometry,
        options.w3_experts,
        options.w6_experts,
        options.w5_experts,
        options.w2_experts,
        options.nl3_experts,
        options.nl4_experts,
        options.down_grid,
        options.hybrid_mq4_layers.as_ref(),
        options.hybrid_w6_layers.as_ref(),
        options.layer_map.as_ref(),
    )?;
    let ple_metadata = plan.ple_metadata.as_ref().ok_or_else(|| {
        Qwen4Error::Invalid("Qwen4 plan did not produce PLE metadata".to_string())
    })?;
    admission.validate_output(plan.entries.len())?;
    let metadata_json = build_metadata(Some(&config_value), &plan, ple_metadata, Some(&tokenizer))?;
    let (metadata_json, mut calibration) = plan_expert_calibration(
        expert_codes.as_ref(),
        w3_expert_codes.as_ref(),
        &grid_code_sets,
        &layer_code_paths,
        &layer_nl4_paths,
        &layer_nl2_paths,
        &layer_hot_masks,
        &layer_cold_masks,
        &layer_code_sets_by_path,
        options.symmetric_experts,
        &plan.entries,
        metadata_json,
    )?;
    if plan.entries.len() > u32::MAX as usize {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 artifact has too many entries: {}",
            plan.entries.len()
        )));
    }
    let stream_entries: Vec<hipfire_runtime::hfq::HfqStreamEntry> = plan
        .entries
        .iter()
        .map(|entry| hipfire_runtime::hfq::HfqStreamEntry {
            name: entry.name.clone(),
            quant_type: entry.quant_type,
            shape: entry.shape.clone(),
            group_size: entry.group_size,
            data_len: entry.data_len,
        })
        .collect();
    let predicted_output_bytes = predicted_output_bytes(&metadata_json, &stream_entries)?;
    capacity_preflight(options.output, predicted_output_bytes)?;

    let signs1_256 = gen_fwht_signs(42, 256);
    let signs2_256 = gen_fwht_signs(1042, 256);
    let signs1_128 = gen_fwht_signs(43, 128);
    let signs2_128 = gen_fwht_signs(1043, 128);
    let temporary = temporary_output_path(options.output)?;
    let mut scratch = ScratchTracker::default();
    let write_result = hipfire_runtime::hfq::write_hfqm_package_streaming(
        &temporary,
        QWEN4_ARCH_ID,
        &metadata_json,
        &stream_entries,
        |index, writer| {
            stream_entry_with(
                &plan.entries[index],
                options.row_chunk,
                &signs1_256,
                &signs2_256,
                &signs1_128,
                &signs2_128,
                calibration.as_mut(),
                &mut scratch,
                writer,
            )
            .map_err(Qwen4Error::into_io)
        },
    );
    if let Err(error) = write_result {
        let _ = fs::remove_file(&temporary);
        return Err(Qwen4Error::io(
            format!("write Qwen4 artifact {}", options.output.display()),
            error,
        ));
    }
    let expert_codes_summary = match calibration.map(ExpertCalibration::finish).transpose() {
        Ok(summary) => summary,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    if let Err(error) = sync_file(&temporary) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(error) = source.verify_identity() {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }

    // Reopen without mmap'ing the large payload.  The plan reader checks the
    // header/index extents, qtypes, shapes, and exact byte ranges against the
    // precomputed stream plan before retaining only index-sized allocations.
    let reopened = match Qwen4ReopenPlan::open_for(&temporary, &plan.geometry.ple) {
        Ok(plan) => plan,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    if let Err(error) = reopened.validate_against(&metadata_json, &stream_entries) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(error) = publish_qwen4(&temporary, options.output) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }

    Ok(Qwen4Summary {
        entries: plan.entries.len(),
        resident_entries: plan.resident_entries,
        expert_entries: plan.expert_entries,
        ple_shards: plan.ple_shards,
        resident_bytes: plan.resident_bytes,
        external_ple_bytes: plan.external_ple_bytes,
        predicted_output_bytes,
        scratch_high_water_bytes: scratch.high_water,
        expert_codes: expert_codes_summary,
    })
}

fn write_compact_artifact(
    options: &Qwen4Options<'_>,
    source: &SourceSet,
    tensors: Vec<SourceTensor>,
    config: &Value,
) -> Result<Qwen4Summary, Qwen4Error> {
    let plan = plan_compact_entries(tensors, options.row_chunk)?;
    let ple = plan
        .ple_metadata
        .as_ref()
        .ok_or_else(|| Qwen4Error::Invalid("compact Qwen4 plan has no PLE metadata".to_string()))?;
    let metadata_json = build_metadata(Some(config), &plan, ple, None)?;
    let expert_codes = open_expert_codes(options.expert_codes)?;
    let empty_grid_sets = BTreeMap::new();
    let empty_layer_paths = BTreeMap::new();
    let empty_layer_nl4_paths = BTreeMap::new();
    let empty_layer_nl2_paths = BTreeMap::new();
    let empty_layer_hot_masks = BTreeMap::new();
    let empty_layer_cold_masks = BTreeMap::new();
    let empty_layer_sets = BTreeMap::new();
    let (metadata_json, mut calibration) = plan_expert_calibration(
        expert_codes.as_ref(),
        None,
        &empty_grid_sets,
        &empty_layer_paths,
        &empty_layer_nl4_paths,
        &empty_layer_nl2_paths,
        &empty_layer_hot_masks,
        &empty_layer_cold_masks,
        &empty_layer_sets,
        options.symmetric_experts,
        &plan.entries,
        metadata_json,
    )?;
    let stream_entries: Vec<hipfire_runtime::hfq::HfqStreamEntry> = plan
        .entries
        .iter()
        .map(|entry| hipfire_runtime::hfq::HfqStreamEntry {
            name: entry.name.clone(),
            quant_type: entry.quant_type,
            shape: entry.shape.clone(),
            group_size: entry.group_size,
            data_len: entry.data_len,
        })
        .collect();
    let predicted_output_bytes = predicted_output_bytes(&metadata_json, &stream_entries)?;
    capacity_preflight(options.output, predicted_output_bytes)?;
    let signs1_256 = gen_fwht_signs(42, 256);
    let signs2_256 = gen_fwht_signs(1042, 256);
    let signs1_128 = gen_fwht_signs(43, 128);
    let signs2_128 = gen_fwht_signs(1043, 128);
    let temporary = temporary_output_path(options.output)?;
    let mut scratch = ScratchTracker::default();
    let write_result = hipfire_runtime::hfq::write_hfqm_package_streaming(
        &temporary,
        QWEN4_ARCH_ID,
        &metadata_json,
        &stream_entries,
        |index, writer| {
            stream_entry_with(
                &plan.entries[index],
                options.row_chunk,
                &signs1_256,
                &signs2_256,
                &signs1_128,
                &signs2_128,
                calibration.as_mut(),
                &mut scratch,
                writer,
            )
            .map_err(Qwen4Error::into_io)
        },
    );
    if let Err(error) = write_result {
        let _ = fs::remove_file(&temporary);
        return Err(Qwen4Error::io(
            format!("write compact Qwen4 artifact {}", options.output.display()),
            error,
        ));
    }
    let expert_codes_summary = match calibration.map(ExpertCalibration::finish).transpose() {
        Ok(summary) => summary,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    if let Err(error) = sync_file(&temporary) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(error) = source.verify_identity() {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    let reopened = match Qwen4ReopenPlan::open(&temporary) {
        Ok(plan) => plan,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    if let Err(error) = reopened.validate_against(&metadata_json, &stream_entries) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(error) = publish_qwen4(&temporary, options.output) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    Ok(Qwen4Summary {
        entries: plan.entries.len(),
        resident_entries: plan.resident_entries,
        expert_entries: plan.expert_entries,
        ple_shards: plan.ple_shards,
        resident_bytes: plan.resident_bytes,
        external_ple_bytes: plan.external_ple_bytes,
        predicted_output_bytes,
        scratch_high_water_bytes: scratch.high_water,
        expert_codes: expert_codes_summary,
    })
}

fn plan_compact_entries(
    tensors: Vec<SourceTensor>,
    row_chunk: usize,
) -> Result<EntryPlan, Qwen4Error> {
    let geometry = ModelGeometry::flash_next();
    let mut metadata_sources = BTreeMap::<I64Role, SourceTensor>::new();
    let mut ple_sources = BTreeMap::<usize, SourceTensor>::new();
    let mut resident = Vec::new();
    let mut metadata_entries = Vec::new();
    let mut expert_entries = 0usize;
    for tensor in tensors {
        if let Some(role) = i64_role(&tensor.name) {
            if tensor.dtype != "I64" {
                return Err(Qwen4Error::Invalid(format!(
                    "{} compact fixture metadata must be I64",
                    tensor.name
                )));
            }
            let expected = match role {
                I64Role::Multipliers => 3,
                I64Role::VocabSizes | I64Role::Offsets => geometry.ple.head_count,
            };
            if tensor.shape != [expected as u64] || tensor.data_len() != (expected * 8) as u64 {
                return Err(Qwen4Error::Invalid(format!(
                    "{} compact fixture I64 shape/extent is invalid",
                    tensor.name
                )));
            }
            if metadata_sources.insert(role, tensor).is_some() {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate compact fixture I64 role {role:?}"
                )));
            }
            continue;
        }
        if let Some(index) = ple_shard_index(&tensor.name) {
            if tensor.dtype != "BF16"
                || tensor.shape.len() != 2
                || tensor.shape[1] != geometry.ple.row_width
            {
                return Err(Qwen4Error::Invalid(format!(
                    "{} compact fixture PLE must be BF16 [rows, {}]",
                    tensor.name, geometry.ple.row_width
                )));
            }
            let expected = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
            if tensor.data_len() != expected {
                return Err(Qwen4Error::Invalid(format!(
                    "{} compact fixture PLE extent is {}, expected {expected}",
                    tensor.name,
                    tensor.data_len()
                )));
            }
            if ple_sources.insert(index, tensor).is_some() {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate compact fixture PLE shard index {index}"
                )));
            }
            continue;
        }
        if tensor.dtype != "BF16" {
            return Err(Qwen4Error::Invalid(format!(
                "{} compact fixture source must be BF16 or I64",
                tensor.name
            )));
        }
        let source_len = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
        if tensor.data_len() != source_len {
            return Err(Qwen4Error::Invalid(format!(
                "{} compact fixture source extent is {}, expected {source_len}",
                tensor.name,
                tensor.data_len()
            )));
        }
        let shape = shape_u32(&tensor.shape, &tensor.name)?;
        let is_gate_up = tensor.name.ends_with(".experts.gate_up_proj") && tensor.shape.len() == 3;
        let is_down = tensor.name.ends_with(".experts.down_proj") && tensor.shape.len() == 3;
        let (quant_type, group_size, data_len, kind) = if is_gate_up || is_down {
            let rows = tensor.shape[0]
                .checked_mul(tensor.shape[1])
                .ok_or_else(|| Qwen4Error::Invalid(format!("{} rows overflow", tensor.name)))?;
            let k = tensor.shape[2];
            // A compact fixture is read back through the same manifest and the
            // same loader as a production artifact, so it must carry the tier
            // the family declares for that role rather than a tier of its own.
            let dtype = if is_gate_up {
                ROUTED_GATE_UP_DTYPE
            } else {
                ROUTED_DOWN_DTYPE
            };
            let source_len = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
            if tensor.data_len() != source_len {
                return Err(Qwen4Error::Invalid(format!(
                    "{} compact fixture expert extent is {}, expected {source_len}",
                    tensor.name,
                    tensor.data_len()
                )));
            }
            let (quant_type, group_size) = matrix_quant_type(dtype)?;
            (
                quant_type,
                group_size,
                quantized_data_len_for_dtype(dtype, rows, k)?,
                EntryKind::Quant(dtype),
            )
        } else {
            (
                16,
                0,
                checked_bf16_bytes(&tensor.shape, &tensor.name)?,
                EntryKind::Bf16,
            )
        };
        if matches!(kind, EntryKind::Quant(_)) {
            expert_entries += 1;
        }
        resident.push(PlannedEntry {
            name: tensor.name.clone(),
            source: tensor,
            quant_type,
            shape,
            group_size,
            data_len,
            kind,
        });
    }
    let mut ple_metadata = PleMetadata {
        multipliers: vec![3, 5, 7],
        vocab_sizes: vec![127; geometry.ple.head_count],
        prefix_offsets: (0..geometry.ple.head_count)
            .map(|index| (index * 127) as i64)
            .collect(),
    };
    if let Some(source) = metadata_sources.get(&I64Role::Multipliers) {
        ple_metadata.multipliers = read_i64_array(source, 3)?;
    }
    if let Some(source) = metadata_sources.get(&I64Role::VocabSizes) {
        ple_metadata.vocab_sizes = read_i64_array(source, geometry.ple.head_count)?;
    }
    if let Some(source) = metadata_sources.get(&I64Role::Offsets) {
        ple_metadata.prefix_offsets = read_i64_array(source, geometry.ple.head_count)?;
    }
    validate_ple_metadata(
        &ple_metadata.multipliers,
        &ple_metadata.vocab_sizes,
        &ple_metadata.prefix_offsets,
        &geometry.ple,
    )?;
    for role in [I64Role::Multipliers, I64Role::VocabSizes, I64Role::Offsets] {
        if let Some(source) = metadata_sources.remove(&role) {
            metadata_entries.push(PlannedEntry {
                name: source.name.clone(),
                shape: shape_u32(&source.shape, &source.name)?,
                quant_type: QWEN4_I64_QUANT_TYPE,
                group_size: 0,
                data_len: source.data_len(),
                kind: EntryKind::I64(role),
                source,
            });
        }
    }
    resident.sort_by(|left, right| left.name.cmp(&right.name));
    if ple_sources.is_empty() {
        return Err(Qwen4Error::Invalid(
            "compact fixture has no PLE shards".to_string(),
        ));
    }
    for (expected, actual) in ple_sources.keys().enumerate() {
        if *actual != expected {
            return Err(Qwen4Error::Invalid(format!(
                "compact fixture PLE shard indexes must be contiguous from zero, found {actual}"
            )));
        }
    }
    let mut ple_entries = Vec::with_capacity(ple_sources.len());
    for (index, source) in ple_sources {
        let _ = index;
        let rows = source.shape.first().copied().ok_or_else(|| {
            Qwen4Error::Invalid(format!("{} compact PLE shard has no rows", source.name))
        })?;
        ple_entries.push(PlannedEntry {
            name: source.name.clone(),
            shape: shape_u32(&source.shape, &source.name)?,
            quant_type: Q8F16_QUANT_TYPE,
            group_size: Q8F16_BLOCK_SIZE as u32,
            data_len: rows
                .checked_mul(geometry.ple.encoded_row_bytes())
                .ok_or_else(|| {
                    Qwen4Error::Invalid("compact PLE entry length overflows".to_string())
                })?,
            kind: EntryKind::Ple,
            source,
        });
    }
    let resident_bytes = resident.iter().try_fold(0u64, |sum, entry| {
        sum.checked_add(entry.data_len)
            .ok_or_else(|| Qwen4Error::Invalid("compact resident byte count overflows".to_string()))
    })?;
    let external_ple_bytes = ple_entries.iter().try_fold(0u64, |sum, entry| {
        sum.checked_add(entry.data_len)
            .ok_or_else(|| Qwen4Error::Invalid("compact PLE byte count overflows".to_string()))
    })?;
    let ple_shards = ple_entries.len();
    let resident_entries = resident.len();
    let mut entries = ple_entries;
    entries.extend(resident);
    entries.extend(metadata_entries);
    Ok(EntryPlan {
        entries,
        ple_metadata: Some(ple_metadata),
        row_chunk,
        resident_entries,
        expert_entries,
        resident_bytes,
        external_ple_bytes,
        ple_shards,
        geometry,
    })
}

fn temporary_output_path(output: &Path) -> Result<PathBuf, Qwen4Error> {
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("qwen4.hfq");
    for nonce in 0..32u32 {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = parent.join(format!(
            ".{file_name}.qwen4-tmp-{}-{timestamp:x}-{nonce}",
            std::process::id()
        ));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => {
                fs::remove_file(&path).map_err(|error| {
                    Qwen4Error::io(
                        format!("reserve temporary Qwen4 artifact {}", path.display()),
                        error,
                    )
                })?;
                return Ok(path);
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(Qwen4Error::io(
                    format!("reserve temporary Qwen4 artifact {}", path.display()),
                    error,
                ));
            }
        }
    }
    Err(Qwen4Error::Invalid(format!(
        "could not allocate a unique temporary Qwen4 artifact beside {}",
        output.display()
    )))
}

fn sync_file(path: &Path) -> Result<(), Qwen4Error> {
    let file = File::open(path)
        .map_err(|error| Qwen4Error::io(format!("open {} for fsync", path.display()), error))?;
    file.sync_all()
        .map_err(|error| Qwen4Error::io(format!("fsync {}", path.display()), error))
}

fn publish_qwen4(temporary: &Path, output: &Path) -> Result<(), Qwen4Error> {
    if output.exists() {
        return Err(Qwen4Error::Invalid(format!(
            "refusing to replace existing Qwen4 artifact {}",
            output.display()
        )));
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        let old = std::ffi::CString::new(temporary.as_os_str().as_bytes()).map_err(|_| {
            Qwen4Error::Invalid(format!(
                "temporary Qwen4 path contains NUL: {}",
                temporary.display()
            ))
        })?;
        let new = std::ffi::CString::new(output.as_os_str().as_bytes()).map_err(|_| {
            Qwen4Error::Invalid(format!(
                "output Qwen4 path contains NUL: {}",
                output.display()
            ))
        })?;
        // SAFETY: both C strings are NUL-terminated paths and AT_FDCWD
        // resolves them relative to the current working directory.
        let result = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                libc::AT_FDCWD,
                old.as_ptr(),
                libc::AT_FDCWD,
                new.as_ptr(),
                1u32, // RENAME_NOREPLACE
            )
        };
        if result != 0 {
            let error = io::Error::last_os_error();
            if renameat2_needs_hard_link_fallback(&error) {
                publish_qwen4_hard_link(temporary, output)?;
            } else {
                return Err(Qwen4Error::io(
                    format!("publish Qwen4 artifact {}", output.display()),
                    error,
                ));
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        fs::rename(temporary, output).map_err(|error| {
            Qwen4Error::io(
                format!("publish Qwen4 artifact {}", output.display()),
                error,
            )
        })?;
    }
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    #[cfg(unix)]
    {
        let directory = File::open(parent).map_err(|error| {
            Qwen4Error::io(format!("open {} for fsync", parent.display()), error)
        })?;
        directory
            .sync_all()
            .map_err(|error| Qwen4Error::io(format!("fsync {}", parent.display()), error))?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn renameat2_needs_hard_link_fallback(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::EINVAL) | Some(libc::ENOSYS) | Some(libc::EOPNOTSUPP)
    )
}

#[cfg(target_os = "linux")]
fn publish_qwen4_hard_link(temporary: &Path, output: &Path) -> Result<(), Qwen4Error> {
    // A hard link publishes the complete, fsynced temporary inode atomically
    // without replacing an existing destination.  If the process crashes
    // before unlinking the temporary name, both names remain for cleanup; the
    // final output is already a valid complete artifact.
    fs::hard_link(temporary, output).map_err(|error| {
        Qwen4Error::io(
            format!("publish Qwen4 artifact {} via hard link", output.display()),
            error,
        )
    })?;
    fs::remove_file(temporary).map_err(|error| {
        Qwen4Error::io(
            format!(
                "remove temporary Qwen4 artifact {} after publish",
                temporary.display()
            ),
            error,
        )
    })
}
#[derive(Debug, Default)]
struct ScratchTracker {
    high_water: u64,
}

impl ScratchTracker {
    fn observe(
        &mut self,
        raw_bytes: usize,
        value_bytes: usize,
        output_bytes: usize,
    ) -> Result<(), Qwen4Error> {
        let total = (raw_bytes as u64)
            .checked_add(value_bytes as u64)
            .and_then(|value| value.checked_add(output_bytes as u64))
            .ok_or_else(|| Qwen4Error::Invalid("Qwen4 scratch high-water overflows".to_string()))?;
        if total > MAX_CHUNK_BYTES {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 scratch high-water {total} exceeds bounded {MAX_CHUNK_BYTES} bytes"
            )));
        }
        self.high_water = self.high_water.max(total);
        Ok(())
    }
}
fn chunk_scratch_bytes(dtype: DType, rows: u64, k: u64) -> Result<u64, Qwen4Error> {
    let elements = rows
        .checked_mul(k)
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 chunk element count overflows".to_string()))?;
    let raw_bytes = elements
        .checked_mul(2)
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 raw chunk bytes overflow".to_string()))?;
    let value_bytes = elements
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 decoded chunk bytes overflow".to_string()))?;
    let encoded_bytes = quantized_data_len_for_dtype(dtype, rows, k)?;
    raw_bytes
        .checked_add(value_bytes)
        .and_then(|bytes| bytes.checked_add(encoded_bytes))
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 chunk scratch bytes overflow".to_string()))
}

fn bounded_rows_for_scratch(dtype: DType, k: u64, max_rows: u64) -> Result<u64, Qwen4Error> {
    let mut low = 0;
    let mut high = max_rows;
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if chunk_scratch_bytes(dtype, mid, k)? <= MAX_CHUNK_BYTES {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(low)
}

fn predicted_output_bytes(
    metadata_json: &str,
    entries: &[hipfire_runtime::hfq::HfqStreamEntry],
) -> Result<u64, Qwen4Error> {
    let metadata_len = u64::try_from(metadata_json.len())
        .map_err(|_| Qwen4Error::Invalid("Qwen4 metadata length does not fit u64".to_string()))?;
    let mut index_len = 4u64;
    for entry in entries {
        let name_len = u64::try_from(entry.name.len())
            .map_err(|_| Qwen4Error::Invalid("Qwen4 entry name length overflows".to_string()))?;
        let dims = u64::try_from(entry.shape.len())
            .map_err(|_| Qwen4Error::Invalid("Qwen4 shape rank overflows".to_string()))?;
        index_len = index_len
            .checked_add(2)
            .and_then(|value| value.checked_add(name_len))
            .and_then(|value| value.checked_add(2))
            .and_then(|value| value.checked_add(dims.checked_mul(4)?))
            .and_then(|value| value.checked_add(4))
            .and_then(|value| value.checked_add(8))
            .ok_or_else(|| Qwen4Error::Invalid("Qwen4 index length overflows".to_string()))?;
    }
    let data_start = 32u64
        .checked_add(metadata_len)
        .and_then(|value| value.checked_add(index_len))
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 output header length overflows".to_string()))?;
    let data_offset = data_start
        .checked_add(4095)
        .map(|value| value & !4095)
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 output alignment overflows".to_string()))?;
    let payload = entries.iter().try_fold(0u64, |sum, entry| {
        sum.checked_add(entry.data_len)
            .ok_or_else(|| Qwen4Error::Invalid("Qwen4 output payload length overflows".to_string()))
    })?;
    data_offset
        .checked_add(payload)
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 output length overflows".to_string()))
}

fn capacity_preflight(path: &Path, predicted: u64) -> Result<(), Qwen4Error> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let available = match env::var(CAPACITY_OVERRIDE_ENV) {
        Ok(value) => Some(value.parse::<u64>().map_err(|_| {
            Qwen4Error::Invalid(format!(
                "{CAPACITY_OVERRIDE_ENV} must be an unsigned byte count, got {value:?}"
            ))
        })?),
        Err(_) => available_capacity(parent)?,
    };
    if let Some(available) = available {
        if available < predicted {
            return Err(Qwen4Error::Invalid(format!(
                "insufficient destination capacity for Qwen4 artifact: \
                 predicted {predicted} bytes, available {available} bytes"
            )));
        }
    }
    Ok(())
}

fn available_capacity(path: &Path) -> Result<Option<u64>, Qwen4Error> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = path.as_os_str().as_bytes();
        let c_path = std::ffi::CString::new(bytes).map_err(|_| {
            Qwen4Error::Invalid(format!("destination path contains NUL: {}", path.display()))
        })?;
        let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: c_path is NUL-terminated and stats points to writable
        // statvfs storage owned by this function.
        let result = unsafe { libc::statvfs(c_path.as_ptr(), stats.as_mut_ptr()) };
        if result != 0 {
            return Err(Qwen4Error::io(
                format!("stat free space for {}", path.display()),
                io::Error::last_os_error(),
            ));
        }
        // SAFETY: statvfs initialized stats on success.
        let stats = unsafe { stats.assume_init() };
        return stats
            .f_bavail
            .checked_mul(stats.f_frsize)
            .map(Some)
            .ok_or_else(|| Qwen4Error::Invalid("destination capacity overflows".to_string()));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(None)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RemoteSpec {
    owner: String,
    repo: String,
    revision: String,
}

/// Parse the only remote source syntax accepted by the Qwen4 producer.
///
/// A revision is deliberately required to be a full commit ID.  Resolving
/// `main`, a tag, or a short SHA would make an artifact depend on mutable
/// repository state and is therefore never allowed here.
fn parse_remote_spec(input: &str) -> Result<Option<RemoteSpec>, Qwen4Error> {
    let Some(rest) = input.strip_prefix("hf://") else {
        return Ok(None);
    };
    let (repository, revision) = rest.split_once('@').ok_or_else(|| {
        Qwen4Error::Invalid(
            "Qwen4 remote input must be hf://OWNER/REPO@40_HEX_REVISION".to_string(),
        )
    })?;
    if repository.is_empty() || revision.is_empty() || revision.contains('@') {
        return Err(Qwen4Error::Invalid(
            "Qwen4 remote input must be hf://OWNER/REPO@40_HEX_REVISION".to_string(),
        ));
    }
    let mut components = repository.split('/');
    let owner = components.next().unwrap_or_default();
    let repo = components.next().unwrap_or_default();
    if components.next().is_some() || !valid_hf_component(owner) || !valid_hf_component(repo) {
        return Err(Qwen4Error::Invalid(format!(
            "invalid Qwen4 Hugging Face repository {repository:?}; expected OWNER/REPO"
        )));
    }
    if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 Hugging Face revision must be exactly 40 hexadecimal characters, got {revision:?}"
        )));
    }
    Ok(Some(RemoteSpec {
        owner: owner.to_string(),
        repo: repo.to_string(),
        revision: revision.to_string(),
    }))
}

fn valid_hf_component(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RemoteObjectIdentity {
    etag: String,
    length: u64,
}

#[derive(Debug, Default)]
struct RemoteIdentityState {
    revision: Option<String>,
    objects: HashMap<String, RemoteObjectIdentity>,
}

#[derive(Debug)]
enum RemoteAttemptError {
    Retryable(Qwen4Error),
    Fatal(Qwen4Error),
}

impl RemoteAttemptError {
    fn fatal(error: Qwen4Error) -> Self {
        Self::Fatal(error)
    }
}

fn retryable_remote_status(status: u16) -> bool {
    status == 429 || (500..=599).contains(&status)
}

fn retryable_transport_io(error: &io::Error) -> bool {
    if matches!(
        error.kind(),
        io::ErrorKind::UnexpectedEof
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::TimedOut
    ) {
        return true;
    }
    error
        .get_ref()
        .and_then(|source| source.downcast_ref::<ureq::Error>())
        .is_some_and(retryable_ureq_error)
}

fn retryable_ureq_error(error: &ureq::Error) -> bool {
    match error {
        ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed => true,
        ureq::Error::Io(error) => retryable_transport_io(error),
        _ => false,
    }
}

fn remote_request_error(url: &str, error: ureq::Error) -> RemoteAttemptError {
    let retryable = retryable_ureq_error(&error);
    let error = Qwen4Error::Invalid(format!("remote GET {url} failed: {error}"));
    if retryable {
        RemoteAttemptError::Retryable(error)
    } else {
        RemoteAttemptError::Fatal(error)
    }
}

fn remote_body_error(path: &str, error: io::Error) -> RemoteAttemptError {
    let retryable = retryable_transport_io(&error);
    let error = Qwen4Error::io(format!("read remote {path} body"), error);
    if retryable {
        RemoteAttemptError::Retryable(error)
    } else {
        RemoteAttemptError::Fatal(error)
    }
}

fn sleep_before_remote_retry(retry_index: usize) {
    let multiplier = 1u64 << retry_index.min(2);
    let delay_ms = REMOTE_RANGE_RETRY_BACKOFF_MS
        .saturating_mul(multiplier)
        .min(REMOTE_RANGE_RETRY_BACKOFF_MAX_MS);
    std::thread::sleep(Duration::from_millis(delay_ms));
}

struct RemoteSource {
    spec: RemoteSpec,
    base_url: String,
    agent: ureq::Agent,
    authorization: Option<String>,
    identity: Mutex<RemoteIdentityState>,
}

impl std::fmt::Debug for RemoteSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteSource")
            .field("spec", &self.spec)
            .field("base_url", &self.base_url)
            .field("authenticated", &self.authorization.is_some())
            .finish()
    }
}

impl RemoteSource {
    fn new(spec: RemoteSpec) -> Result<Self, Qwen4Error> {
        let base_url = env::var("HIPFIRE_HF_BASE")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .or_else(|| {
                env::var("HF_ENDPOINT")
                    .ok()
                    .filter(|value| !value.trim().is_empty())
            })
            .unwrap_or_else(|| "https://huggingface.co".to_string())
            .trim_end_matches('/')
            .to_string();
        if !base_url.starts_with("https://") && !base_url.starts_with("http://") {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 Hugging Face endpoint must use http:// or https://, got {base_url:?}"
            )));
        }
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(24 * 60 * 60)))
            .timeout_recv_body(Some(Duration::from_secs(24 * 60 * 60)))
            .http_status_as_error(false)
            .build()
            .into();
        let authorization = hipfire_config::http_auth::hf_authorization()
            .map_err(|error| Qwen4Error::Invalid(error.to_string()))?;
        Ok(Self {
            spec,
            base_url,
            agent,
            authorization,
            identity: Mutex::new(RemoteIdentityState::default()),
        })
    }

    fn url_for(&self, path: &str) -> String {
        format!(
            "{}/{}/{}/resolve/{}/{}",
            self.base_url, self.spec.owner, self.spec.repo, self.spec.revision, path
        )
    }

    fn remember_identity(
        &self,
        path: &str,
        headers: &ureq::http::HeaderMap,
        length: u64,
    ) -> Result<(), Qwen4Error> {
        let etag = headers
            .get("etag")
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
            .ok_or_else(|| Qwen4Error::Invalid(format!("remote {path} response is missing ETag")))?
            .to_string();
        // The immutable revision is part of the resolved URL.  HF's CDN
        // returns `x-repo-commit` for small JSON responses but commonly omits
        // it for shard ranges; when present, it must still agree with the
        // pinned URL revision.
        let response_revision = ["x-repo-commit", "x-revision", "x-repo-revision"]
            .iter()
            .find_map(|name| headers.get(*name))
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty());
        if let Some(response_revision) = response_revision {
            if response_revision != self.spec.revision {
                return Err(Qwen4Error::Invalid(format!(
                    "remote {path} response revision {response_revision:?} disagrees with pinned {}",
                    self.spec.revision
                )));
            }
        }
        let revision = self.spec.revision.clone();
        let mut identity = self.identity.lock().map_err(|_| {
            Qwen4Error::Invalid("remote source identity lock is poisoned".to_string())
        })?;
        if let Some(expected) = &identity.revision {
            if expected != &revision {
                return Err(Qwen4Error::Invalid(format!(
                    "remote source revision changed from {expected:?} to {revision:?}"
                )));
            }
        } else {
            identity.revision = Some(revision);
        }
        let object = RemoteObjectIdentity { etag, length };
        if let Some(expected) = identity.objects.get(path) {
            if expected != &object {
                return Err(Qwen4Error::Invalid(format!(
                    "remote source identity changed for {path}: \
                     expected ETag/length {:?}/{}, got {:?}/{}",
                    expected.etag, expected.length, object.etag, object.length
                )));
            }
        } else {
            identity.objects.insert(path.to_string(), object);
        }
        Ok(())
    }

    fn read_json(&self, path: &str, max_bytes: u64) -> Result<Value, Qwen4Error> {
        validate_remote_path(path, None)?;
        let bytes = self.read_bounded(path, max_bytes)?;
        serde_json::from_slice(&bytes)
            .map_err(|error| Qwen4Error::json(format!("parse remote {path}"), error))
    }

    /// Read a bounded object with a Range request.  Even small JSON objects
    /// use 206 so a proxy cannot silently turn an unbounded download into a
    /// metadata request.
    fn read_bounded(&self, path: &str, max_bytes: u64) -> Result<Vec<u8>, Qwen4Error> {
        if max_bytes == 0 {
            return Err(Qwen4Error::Invalid(
                "Qwen4 bounded remote read must have non-zero capacity".to_string(),
            ));
        }
        let mut retry_index = 0;
        loop {
            match self.read_bounded_attempt(path, max_bytes) {
                Ok(bytes) => return Ok(bytes),
                Err(RemoteAttemptError::Fatal(error)) => return Err(error),
                Err(RemoteAttemptError::Retryable(_)) if retry_index < REMOTE_RANGE_MAX_RETRIES => {
                    sleep_before_remote_retry(retry_index);
                    retry_index += 1;
                }
                Err(RemoteAttemptError::Retryable(error)) => return Err(error),
            }
        }
    }

    fn read_bounded_attempt(
        &self,
        path: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, RemoteAttemptError> {
        let mut response = self.range_request(path, 0, max_bytes)?;
        let content_range = response
            .headers()
            .get("content-range")
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| {
                RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                    "remote {path} response is missing a valid Content-Range"
                )))
            })?;
        let (start, end, total) =
            parse_content_range(content_range).map_err(RemoteAttemptError::fatal)?;
        let body_len = end
            .checked_sub(start)
            .and_then(|length| length.checked_add(1))
            .ok_or_else(|| {
                RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                    "remote {path} Content-Range length overflows"
                )))
            })?;
        if start != 0 || body_len > max_bytes || total != body_len {
            return Err(RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} bounded range {content_range:?} is not the complete object within {} bytes",
                max_bytes
            ))));
        }
        self.remember_identity(path, response.headers(), total)
            .map_err(RemoteAttemptError::fatal)?;
        let announced =
            content_length(response.headers(), path).map_err(RemoteAttemptError::fatal)?;
        if announced != body_len {
            return Err(RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} Content-Length {announced} disagrees with Content-Range length {body_len}"
            ))));
        }
        let length = usize::try_from(body_len).map_err(|_| {
            RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} response does not fit usize"
            )))
        })?;
        let mut bytes = vec![0u8; length];
        read_response_exact(&mut response, &mut bytes, path)
            .map_err(|error| remote_body_error(path, error))?;
        Ok(bytes)
    }

    /// Read exactly `dst.len()` bytes from one immutable remote shard range.
    /// `expected_total` is omitted only for the initial eight-byte read used
    /// to discover a safetensors shard's total length.
    ///
    /// Each attempt fills the caller's staging buffer but no stream writer
    /// sees it until this method returns successfully.  A failed body read is
    /// therefore safely replayed from byte zero with the same Range header.
    fn read_range(
        &self,
        path: &str,
        offset: u64,
        dst: &mut [u8],
        expected_total: Option<u64>,
    ) -> Result<u64, Qwen4Error> {
        if dst.is_empty() {
            return Err(Qwen4Error::Invalid(format!(
                "remote {path} requested an empty range"
            )));
        }
        validate_remote_path(path, Some("safetensors"))?;
        let length = u64::try_from(dst.len())
            .map_err(|_| Qwen4Error::Invalid(format!("remote {path} range is too large")))?;
        let mut retry_index = 0;
        loop {
            match self.read_range_attempt(path, offset, dst, length, expected_total) {
                Ok(total) => return Ok(total),
                Err(RemoteAttemptError::Fatal(error)) => return Err(error),
                Err(RemoteAttemptError::Retryable(_)) if retry_index < REMOTE_RANGE_MAX_RETRIES => {
                    sleep_before_remote_retry(retry_index);
                    retry_index += 1;
                }
                Err(RemoteAttemptError::Retryable(error)) => return Err(error),
            }
        }
    }

    fn read_range_attempt(
        &self,
        path: &str,
        offset: u64,
        dst: &mut [u8],
        length: u64,
        expected_total: Option<u64>,
    ) -> Result<u64, RemoteAttemptError> {
        let mut response = self.range_request(path, offset, length)?;
        let content_range = response
            .headers()
            .get("content-range")
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| {
                RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                    "remote {path} response is missing a valid Content-Range"
                )))
            })?;
        let (start, end, total) =
            parse_content_range(content_range).map_err(RemoteAttemptError::fatal)?;
        let body_len = end
            .checked_sub(start)
            .and_then(|length| length.checked_add(1))
            .ok_or_else(|| {
                RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                    "remote {path} Content-Range length overflows"
                )))
            })?;
        if start != offset
            || body_len != length
            || expected_total.is_some_and(|expected| total != expected)
        {
            let expected_total = expected_total
                .map(|value| format!(" / {value}"))
                .unwrap_or_default();
            return Err(RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} returned range {content_range:?}, expected bytes {offset}-{}{expected_total}",
                offset.saturating_add(length).saturating_sub(1)
            ))));
        }
        self.remember_identity(path, response.headers(), total)
            .map_err(RemoteAttemptError::fatal)?;
        let announced =
            content_length(response.headers(), path).map_err(RemoteAttemptError::fatal)?;
        if announced != length {
            return Err(RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} Content-Length {announced} disagrees with requested range length {length}"
            ))));
        }
        read_response_exact(&mut response, dst, path)
            .map_err(|error| remote_body_error(path, error))?;
        Ok(total)
    }

    fn range_request(
        &self,
        path: &str,
        offset: u64,
        length: u64,
    ) -> Result<ureq::http::Response<ureq::Body>, RemoteAttemptError> {
        if length == 0 {
            return Err(RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} requested an empty range"
            ))));
        }
        let end = offset.checked_add(length - 1).ok_or_else(|| {
            RemoteAttemptError::fatal(Qwen4Error::Invalid(format!(
                "remote {path} range overflows"
            )))
        })?;
        let url = self.url_for(path);
        let mut request = self
            .agent
            .get(&url)
            .header("Range", &format!("bytes={offset}-{end}"));
        if let Some(authorization) = &self.authorization {
            request = request.header("Authorization", authorization);
        }
        let response = request
            .call()
            .map_err(|error| remote_request_error(&url, error))?;
        let status = response.status().as_u16();
        if status != 206 {
            let error = Qwen4Error::Invalid(format!(
                "remote GET {url} returned HTTP {status}, expected 206 Partial Content"
            ));
            return Err(if retryable_remote_status(status) {
                RemoteAttemptError::Retryable(error)
            } else {
                RemoteAttemptError::Fatal(error)
            });
        }
        Ok(response)
    }

    fn enumerate_shards(&self) -> Result<Vec<String>, Qwen4Error> {
        let index = self.read_json("model.safetensors.index.json", MAX_CONFIG_BYTES)?;
        let weight_map = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                Qwen4Error::Invalid(
                    "remote model.safetensors.index.json is missing an object weight_map"
                        .to_string(),
                )
            })?;
        let mut paths = BTreeSet::new();
        for shard in weight_map.values() {
            let shard = shard.as_str().ok_or_else(|| {
                Qwen4Error::Invalid(
                    "remote safetensors index weight_map contains a non-string shard".to_string(),
                )
            })?;
            if !shard.ends_with(".safetensors") {
                continue;
            }
            validate_remote_path(shard, Some("safetensors"))?;
            paths.insert(shard.to_string());
        }
        if paths.is_empty() {
            return Err(Qwen4Error::Invalid(
                "remote safetensors index references no .safetensors shards".to_string(),
            ));
        }
        Ok(paths.into_iter().collect())
    }
}

fn validate_remote_path(path: &str, required_suffix: Option<&str>) -> Result<(), Qwen4Error> {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.split('/').any(|part| {
            part.is_empty()
                || part == "."
                || part == ".."
                || !part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        })
    {
        return Err(Qwen4Error::Invalid(format!(
            "remote Hugging Face path {path:?} is not a safe relative path"
        )));
    }
    if let Some(suffix) = required_suffix {
        if !path.ends_with(suffix) {
            return Err(Qwen4Error::Invalid(format!(
                "remote path {path:?} does not end with .{suffix}"
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LocalFileIdentity {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

fn local_file_identity(path: &Path) -> Result<LocalFileIdentity, Qwen4Error> {
    let metadata = fs::metadata(path)
        .map_err(|error| Qwen4Error::io(format!("stat {}", path.display()), error))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(LocalFileIdentity {
            len: metadata.len(),
            modified: metadata.modified().ok(),
            device: metadata.dev(),
            inode: metadata.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(LocalFileIdentity {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }
}

fn verify_local_file_identity(path: &Path, expected: &LocalFileIdentity) -> Result<(), Qwen4Error> {
    let actual = local_file_identity(path)?;
    if &actual != expected {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 source identity changed for {}",
            path.display()
        )));
    }
    Ok(())
}
fn parse_content_range(value: &str) -> Result<(u64, u64, u64), Qwen4Error> {
    let (unit, range) = value.split_once(' ').ok_or_else(|| {
        Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; expected bytes START-END/TOTAL"
        ))
    })?;
    if unit != "bytes" || range.contains(' ') {
        return Err(Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; expected bytes START-END/TOTAL"
        )));
    }
    let (offsets, total) = range.split_once('/').ok_or_else(|| {
        Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; expected bytes START-END/TOTAL"
        ))
    })?;
    if total == "*" || total.is_empty() || total.contains('/') {
        return Err(Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; total length must be explicit"
        )));
    }
    let (start, end) = offsets.split_once('-').ok_or_else(|| {
        Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; expected bytes START-END/TOTAL"
        ))
    })?;
    if start.is_empty() || end.is_empty() || end.contains('-') {
        return Err(Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; expected bytes START-END/TOTAL"
        )));
    }
    let start = start.parse::<u64>().map_err(|_| {
        Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; start is not an integer"
        ))
    })?;
    let end = end.parse::<u64>().map_err(|_| {
        Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; end is not an integer"
        ))
    })?;
    let total = total.parse::<u64>().map_err(|_| {
        Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; total is not an integer"
        ))
    })?;
    if start > end || total <= end {
        return Err(Qwen4Error::Invalid(format!(
            "invalid Content-Range {value:?}; require START <= END < TOTAL"
        )));
    }
    Ok((start, end, total))
}

fn content_length(headers: &ureq::http::HeaderMap, path: &str) -> Result<u64, Qwen4Error> {
    let value = headers
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| {
            Qwen4Error::Invalid(format!("remote {path} response is missing Content-Length"))
        })?;
    value.parse::<u64>().map_err(|_| {
        Qwen4Error::Invalid(format!(
            "remote {path} response has invalid Content-Length {value:?}"
        ))
    })
}

fn read_response_exact(
    response: &mut ureq::http::Response<ureq::Body>,
    dst: &mut [u8],
    path: &str,
) -> io::Result<()> {
    let mut reader = response.body_mut().as_reader();
    let mut filled = 0usize;
    while filled < dst.len() {
        let count = reader.read(&mut dst[filled..])?;
        if count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "remote {path} body ended after {filled} bytes, expected {}",
                    dst.len()
                ),
            ));
        }
        filled += count;
    }
    let mut extra = [0u8; 1];
    let count = reader.read(&mut extra)?;
    if count != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "remote {path} body exceeded the announced {} bytes",
                dst.len()
            ),
        ));
    }
    Ok(())
}

enum SourceSet {
    Local {
        paths: Vec<PathBuf>,
        identities: Vec<LocalFileIdentity>,
    },
    Remote {
        source: Arc<RemoteSource>,
        paths: Vec<String>,
    },
}

impl SourceSet {
    fn shard_count(&self) -> usize {
        match self {
            Self::Local { paths, .. } => paths.len(),
            Self::Remote { paths, .. } => paths.len(),
        }
    }

    fn verify_identity(&self) -> Result<(), Qwen4Error> {
        match self {
            Self::Local { paths, identities } => {
                if paths.len() != identities.len() {
                    return Err(Qwen4Error::Invalid(
                        "Qwen4 local source identity seal is incomplete".to_string(),
                    ));
                }
                for (path, expected) in paths.iter().zip(identities) {
                    verify_local_file_identity(path, expected)?;
                }
            }
            Self::Remote { source, paths } => {
                let identity = source.identity.lock().map_err(|_| {
                    Qwen4Error::Invalid("remote source identity lock is poisoned".to_string())
                })?;
                for path in paths {
                    if !identity.objects.contains_key(path) {
                        return Err(Qwen4Error::Invalid(format!(
                            "remote source shard {path} was not identity-sealed"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Flash-Next-pinned shard-count check.  Only the stock-FP8 recipes (which
/// only ever read the Flash-Next checkpoint) still use it; the packed producer
/// derives its expected shard count from the source's own index
/// ([`validate_source_shards`]) and applies the 131-shard pin through
/// [`FlashNextPins::check`].
fn validate_source_shard_count(source: &SourceSet, mode: Qwen4Mode) -> Result<(), Qwen4Error> {
    if mode == Qwen4Mode::Production {
        let count = source.shard_count();
        if count != FLASH_NEXT_PINS.shard_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 production admission requires exactly {} safetensors shards, found {count}",
                FLASH_NEXT_PINS.shard_count
            )));
        }
    }
    Ok(())
}

const SAFETENSORS_INDEX_NAME: &str = "model.safetensors.index.json";

/// Distinct `.safetensors` shard files a `model.safetensors.index.json`
/// `weight_map` names.
fn shard_names_from_index(index: &Value, origin: &Path) -> Result<BTreeSet<String>, Qwen4Error> {
    let weight_map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            Qwen4Error::Invalid(format!(
                "{} is missing an object weight_map",
                origin.display()
            ))
        })?;
    let mut names = BTreeSet::new();
    for shard in weight_map.values() {
        let shard = shard.as_str().ok_or_else(|| {
            Qwen4Error::Invalid(format!(
                "{} weight_map contains a non-string shard",
                origin.display()
            ))
        })?;
        if shard.ends_with(".safetensors") {
            names.insert(shard.to_string());
        }
    }
    if names.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "{} references no .safetensors shards",
            origin.display()
        )));
    }
    Ok(names)
}

fn sample_list(names: &[&str]) -> String {
    const SHOWN: usize = 8;
    let mut text = names
        .iter()
        .take(SHOWN)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    if names.len() > SHOWN {
        text.push_str(&format!(" (+{} more)", names.len() - SHOWN));
    }
    text
}

/// The shard count a production source must have, taken from the source
/// itself: a remote source's shard list *is* its index; a local directory
/// that carries `model.safetensors.index.json` must hold exactly the shard
/// files that index names (every named shard present, no unnamed extras).  A
/// local source with no index is only as large as what is on disk.
fn validate_source_shards(source: &SourceSet) -> Result<usize, Qwen4Error> {
    let found = source.shard_count();
    let SourceSet::Local { paths, .. } = source else {
        return Ok(found);
    };
    let first = paths.first().ok_or_else(|| {
        Qwen4Error::Invalid("Qwen4 local source has no safetensors shards".to_string())
    })?;
    let directory = first.parent().unwrap_or_else(|| Path::new("."));
    let index_path = directory.join(SAFETENSORS_INDEX_NAME);
    let Some(index) = read_local_json(&index_path, MAX_CONFIG_BYTES)? else {
        return Ok(found);
    };
    let named = shard_names_from_index(&index, &index_path)?;
    let present: BTreeSet<String> = paths
        .iter()
        .filter_map(|path| path.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .collect();
    let missing: Vec<&str> = named
        .iter()
        .filter(|name| !present.contains(*name))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "{} names {} safetensors shards but {} are missing from {}: {}",
            index_path.display(),
            named.len(),
            missing.len(),
            directory.display(),
            sample_list(&missing)
        )));
    }
    let unnamed: Vec<&str> = present
        .iter()
        .filter(|name| !named.contains(*name))
        .map(String::as_str)
        .collect();
    if !unnamed.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "{} holds safetensors shards its index does not name: {}",
            directory.display(),
            sample_list(&unnamed)
        )));
    }
    Ok(named.len())
}

/// Tensors of one vision block: attention proj/qkv, MLP fc1/fc2 and the two
/// norms, each a weight and a bias.
const VISION_TENSORS_PER_BLOCK: u64 = 12;
/// Vision tensors outside the blocks: patch embedding (weight, bias), position
/// embedding, and the merger (two linears and a norm, weight and bias each).
const VISION_TENSORS_OUTSIDE_BLOCKS: u64 = 9;

/// Count of vision-tower source tensors implied by `vision_config.depth`
/// (0 when the config declares no tower).
fn vision_tensor_count(config: &Value) -> Result<usize, Qwen4Error> {
    let vision = match config.get("vision_config") {
        None | Some(Value::Null) => return Ok(0),
        Some(vision) => vision,
    };
    let depth = vision.get("depth").and_then(Value::as_u64).ok_or_else(|| {
        Qwen4Error::Invalid(
            "Qwen4 config vision_config.depth must be a non-negative integer".to_string(),
        )
    })?;
    depth
        .checked_mul(VISION_TENSORS_PER_BLOCK)
        .and_then(|blocks| blocks.checked_add(VISION_TENSORS_OUTSIDE_BLOCKS))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| {
            Qwen4Error::Invalid(format!(
                "Qwen4 config vision_config.depth {depth} implies an unrepresentable tensor count"
            ))
        })
}

/// Source/output counts a production source must have, derived from the
/// parsed config, its manifest and the source's shard index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SourceAdmission {
    shard_count: usize,
    /// Text manifest records plus the vision tower: every tensor in the files.
    source_tensor_count: usize,
    bf16_tensor_count: usize,
    i64_tensor_count: usize,
    vision_tensor_count: usize,
    /// One output entry per non-vision source record (tied aliases are logical).
    output_entry_count: usize,
}

impl SourceAdmission {
    fn derive(
        config: &Qwen4Config,
        manifest: &Qwen4Manifest,
        config_json: &Value,
        shard_count: usize,
    ) -> Result<Self, Qwen4Error> {
        let i64_tensor_count = if config.ple.is_some() {
            PLE_I64_RECORD_COUNT
        } else {
            0
        };
        if manifest.metadata.len() != i64_tensor_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 manifest declares {} I64 metadata records, the config's PLE geometry implies {i64_tensor_count}",
                manifest.metadata.len()
            )));
        }
        Self::from_counts(
            shard_count,
            manifest.source_tensor_count(),
            i64_tensor_count,
            vision_tensor_count(config_json)?,
        )
    }

    /// `text_tensor_count` is the manifest's non-vision source record count
    /// (it includes the I64 metadata records).
    fn from_counts(
        shard_count: usize,
        text_tensor_count: usize,
        i64_tensor_count: usize,
        vision_tensor_count: usize,
    ) -> Result<Self, Qwen4Error> {
        let source_tensor_count = text_tensor_count
            .checked_add(vision_tensor_count)
            .ok_or_else(|| {
                Qwen4Error::Invalid("Qwen4 source tensor count overflows".to_string())
            })?;
        let bf16_tensor_count = source_tensor_count
            .checked_sub(i64_tensor_count)
            .ok_or_else(|| {
                Qwen4Error::Invalid(format!(
                    "Qwen4 source declares {i64_tensor_count} I64 records but only {source_tensor_count} tensors"
                ))
            })?;
        Ok(Self {
            shard_count,
            source_tensor_count,
            bf16_tensor_count,
            i64_tensor_count,
            vision_tensor_count,
            output_entry_count: text_tensor_count,
        })
    }

    fn validate_inventory(&self, tensors: &[SourceTensor]) -> Result<(), Qwen4Error> {
        if tensors.len() != self.source_tensor_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 production admission requires exactly {} source tensors \
                 (manifest text records + vision tower), found {}",
                self.source_tensor_count,
                tensors.len()
            )));
        }
        let bf16 = tensors
            .iter()
            .filter(|tensor| tensor.dtype == "BF16")
            .count();
        let i64 = tensors
            .iter()
            .filter(|tensor| tensor.dtype == "I64")
            .count();
        let vision = tensors
            .iter()
            .filter(|tensor| is_vision_tensor(&tensor.name))
            .count();
        if bf16 != self.bf16_tensor_count || i64 != self.i64_tensor_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 production inventory requires {} BF16 and {} I64 tensors, found {bf16} BF16 and {i64} I64",
                self.bf16_tensor_count, self.i64_tensor_count
            )));
        }
        if vision != self.vision_tensor_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 production inventory requires {} positively identified vision tensors, found {vision}",
                self.vision_tensor_count
            )));
        }
        if tensors
            .iter()
            .any(|tensor| tensor.dtype != "BF16" && tensor.dtype != "I64")
        {
            return Err(Qwen4Error::Invalid(
                "Qwen4 production inventory contains a source dtype other than BF16 or I64"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn validate_output(&self, entries: usize) -> Result<(), Qwen4Error> {
        if entries != self.output_entry_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 output manifest has {entries} entries, expected {}",
                self.output_entry_count
            )));
        }
        Ok(())
    }
}

impl FlashNextPins {
    fn ple_geometry(&self) -> PleGeometry {
        PleGeometry::new(
            self.ple_shard_count,
            self.ple_shard_rows,
            self.ple_row_width,
            self.ple_head_count,
            self.ple_padding_multiple,
            None,
        )
        .expect("pinned Flash-Next PLE geometry is valid")
    }

    fn moe_geometry(&self) -> MoeGeometry {
        MoeGeometry {
            experts: self.routed_experts,
            top_k: self.router_top_k,
            hidden: self.hidden_width,
            gate_up_rows: self.gate_up_rows,
            down_k: self.down_k,
        }
    }

    /// Assert every derived admission value against the pinned checkpoint.
    fn check(
        &self,
        admission: &SourceAdmission,
        geometry: &ModelGeometry,
    ) -> Result<(), Qwen4Error> {
        let rows: &[(&str, u64, u64)] = &[
            (
                "safetensors shards",
                admission.shard_count as u64,
                self.shard_count as u64,
            ),
            (
                "source tensors",
                admission.source_tensor_count as u64,
                self.source_tensor_count as u64,
            ),
            (
                "BF16 source tensors",
                admission.bf16_tensor_count as u64,
                self.bf16_tensor_count as u64,
            ),
            (
                "I64 source tensors",
                admission.i64_tensor_count as u64,
                self.i64_tensor_count as u64,
            ),
            (
                "vision tensors",
                admission.vision_tensor_count as u64,
                self.vision_tensor_count as u64,
            ),
            (
                "output entries",
                admission.output_entry_count as u64,
                self.output_entry_count as u64,
            ),
            (
                "PLE shards",
                geometry.ple.shard_count as u64,
                self.ple_shard_count as u64,
            ),
            (
                "PLE rows per shard",
                geometry.ple.shard_rows,
                self.ple_shard_rows,
            ),
            ("PLE row width", geometry.ple.row_width, self.ple_row_width),
            (
                "PLE heads",
                geometry.ple.head_count as u64,
                self.ple_head_count as u64,
            ),
            (
                "PLE padding multiple",
                geometry.ple.padding_multiple,
                self.ple_padding_multiple,
            ),
            ("routed experts", geometry.moe.experts, self.routed_experts),
            (
                "router top-k",
                u64::from(geometry.moe.top_k),
                u64::from(self.router_top_k),
            ),
            ("hidden width", geometry.moe.hidden, self.hidden_width),
            (
                "gate/up rows per expert",
                geometry.moe.gate_up_rows,
                self.gate_up_rows,
            ),
            ("down K", geometry.moe.down_k, self.down_k),
        ];
        let mismatches: Vec<String> = rows
            .iter()
            .filter(|(_, observed, pinned)| observed != pinned)
            .map(|(what, observed, pinned)| format!("{what} {observed} (pinned {pinned})"))
            .collect();
        if mismatches.is_empty() {
            return Ok(());
        }
        Err(Qwen4Error::Invalid(format!(
            "Qwen4 Flash-Next production pins disagree with the config/index: {}",
            mismatches.join(", ")
        )))
    }
}

/// External PLE table geometry, taken from the config's [`Qwen4PleConfig`]
/// for a production source.  The Flash-Next fixture form
/// ([`PleGeometry::flash_next`]) carries no typed hash geometry and serves
/// the compact fixtures, the stock-FP8 recipes and Flash-Next-shaped reopen.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PleGeometry {
    shard_count: usize,
    /// Rows per external shard (`padded_rows / shard_count`).
    shard_rows: u64,
    /// BF16 values per row; a multiple of the Q8F16 block.
    row_width: u64,
    /// Stored hash heads (`2 * heads_per_ngram`).
    head_count: usize,
    padding_multiple: u64,
    /// When present, the stored I64 hash arrays must also satisfy
    /// [`Qwen4PleConfig::check_hash_metadata`].
    hash: Option<Qwen4PleConfig>,
}

impl PleGeometry {
    fn new(
        shard_count: usize,
        shard_rows: u64,
        row_width: u64,
        head_count: usize,
        padding_multiple: u64,
        hash: Option<Qwen4PleConfig>,
    ) -> Result<Self, Qwen4Error> {
        if shard_count == 0 || shard_rows == 0 || head_count == 0 || padding_multiple == 0 {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 PLE geometry has a zero dimension: {shard_count} shards x {shard_rows} rows, \
                 {head_count} heads, padding multiple {padding_multiple}"
            )));
        }
        if row_width == 0 || row_width % Q8F16_BLOCK_SIZE != 0 {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 PLE row width {row_width} must be a nonzero multiple of the Q8F16 block \
                 ({Q8F16_BLOCK_SIZE}) so a chunk-wide quantization never straddles two rows"
            )));
        }
        Ok(Self {
            shard_count,
            shard_rows,
            row_width,
            head_count,
            padding_multiple,
            hash,
        })
    }

    fn from_config(ple: &Qwen4PleConfig) -> Result<Self, Qwen4Error> {
        let geometry = Self::new(
            ple.shard_count,
            ple.shard_rows as u64,
            ple.row_width as u64,
            ple.head_count,
            ple.padding_multiple as u64,
            Some(ple.clone()),
        )?;
        if geometry.physical_rows()? != ple.padded_rows {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 PLE config: {} shards x {} rows disagrees with padded_rows {}",
                ple.shard_count, ple.shard_rows, ple.padded_rows
            )));
        }
        Ok(geometry)
    }

    /// The pinned Flash-Next numbers without the typed hash check.
    fn flash_next() -> Self {
        FLASH_NEXT_PINS.ple_geometry()
    }

    /// Encoded bytes of one external PLE row: `row_width` is a multiple of
    /// the Q8F16 block, so whole blocks cover a row exactly.
    fn encoded_row_bytes(&self) -> u64 {
        (self.row_width / Q8F16_BLOCK_SIZE) * Q8F16_BLOCK_BYTES
    }

    fn physical_rows(&self) -> Result<u64, Qwen4Error> {
        (self.shard_count as u64)
            .checked_mul(self.shard_rows)
            .ok_or_else(|| {
                Qwen4Error::Invalid("Qwen4 PLE physical row count overflows".to_string())
            })
    }

    fn check_shard_shape(&self, name: &str, shape: &[u64]) -> Result<(), Qwen4Error> {
        if shape != [self.shard_rows, self.row_width] {
            return Err(Qwen4Error::Invalid(format!(
                "{name} has {shape:?}, expected the config's PLE shard geometry [{}, {}]",
                self.shard_rows, self.row_width
            )));
        }
        Ok(())
    }
}

/// Routed-expert geometry: gate/up `[E, 2*I, H]` (MQ4G256V2) and down
/// `[E, H, I]` (MQ4G128V2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MoeGeometry {
    experts: u64,
    top_k: u32,
    hidden: u64,
    /// Stacked gate+up rows per expert (`2 * moe_intermediate_size`).
    gate_up_rows: u64,
    /// Routed down K (`moe_intermediate_size`).
    down_k: u64,
}

impl MoeGeometry {
    fn new(experts: u64, top_k: u32, hidden: u64, intermediate: u64) -> Result<Self, Qwen4Error> {
        if experts == 0
            || top_k == 0
            || u64::from(top_k) > experts
            || hidden == 0
            || intermediate == 0
        {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 routed-expert geometry is invalid: {experts} experts, top-k {top_k}, \
                 hidden {hidden}, moe_intermediate_size {intermediate}"
            )));
        }
        if hidden % MQ4G256V2_GROUP_SIZE != 0 {
            return Err(Qwen4Error::Invalid(format!(
                "routed gate/up is MQ4G256V2: hidden size {hidden} is not a multiple of \
                 its group size {MQ4G256V2_GROUP_SIZE}"
            )));
        }
        if intermediate % MQ4G128V2_GROUP_SIZE != 0 {
            return Err(Qwen4Error::Invalid(format!(
                "routed down is MQ4G128V2: moe_intermediate_size {intermediate} is not a \
                 multiple of its group size {MQ4G128V2_GROUP_SIZE}"
            )));
        }
        let gate_up_rows = intermediate
            .checked_mul(2)
            .ok_or_else(|| Qwen4Error::Invalid("Qwen4 gate/up row count overflows".to_string()))?;
        Ok(Self {
            experts,
            top_k,
            hidden,
            gate_up_rows,
            down_k: intermediate,
        })
    }

    fn from_config(config: &Qwen4Config) -> Result<Self, Qwen4Error> {
        let Qwen4FfnConfig::Moe {
            num_experts,
            top_k,
            intermediate_size,
            ..
        } = &config.ffn
        else {
            return Err(Qwen4Error::Invalid(
                "Qwen4 production admission requires a routed-expert (MoE) feed-forward block"
                    .to_string(),
            ));
        };
        let top_k = u32::try_from(*top_k).map_err(|_| {
            Qwen4Error::Invalid(format!("Qwen4 router top-k {top_k} does not fit u32"))
        })?;
        Self::new(
            *num_experts as u64,
            top_k,
            config.hidden_size as u64,
            *intermediate_size as u64,
        )
    }

    fn expert_shape(&self, kind: ExpertKind) -> [u64; 3] {
        match kind {
            ExpertKind::GateUp => [self.experts, self.gate_up_rows, self.hidden],
            ExpertKind::Down => [self.experts, self.hidden, self.down_k],
        }
    }

    fn check_expert_shape(
        &self,
        name: &str,
        kind: ExpertKind,
        shape: &[u64],
    ) -> Result<(), Qwen4Error> {
        let expected = self.expert_shape(kind);
        if shape != expected {
            return Err(Qwen4Error::Invalid(format!(
                "{name} has {shape:?}, expected {expected:?} from the config's expert geometry"
            )));
        }
        Ok(())
    }
}

/// PLE and routed-expert geometry of one production profile.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ModelGeometry {
    ple: PleGeometry,
    moe: MoeGeometry,
}

impl ModelGeometry {
    fn from_config(config: &Qwen4Config) -> Result<Self, Qwen4Error> {
        let ple = config.ple.as_ref().ok_or_else(|| {
            Qwen4Error::Invalid(
                "Qwen4 production admission requires PLE geometry; the config declares no \
                 n-gram embedding"
                    .to_string(),
            )
        })?;
        Ok(Self {
            ple: PleGeometry::from_config(ple)?,
            moe: MoeGeometry::from_config(config)?,
        })
    }

    /// The pinned Flash-Next numbers, for the compact fixtures.
    fn flash_next() -> Self {
        Self {
            ple: FLASH_NEXT_PINS.ple_geometry(),
            moe: FLASH_NEXT_PINS.moe_geometry(),
        }
    }
}

enum SourceKind {
    Local {
        file: Arc<File>,
    },
    Remote {
        source: Arc<RemoteSource>,
        path: String,
    },
}

struct SourceShard {
    path: PathBuf,
    kind: SourceKind,
    file_len: u64,
    local_identity: Option<LocalFileIdentity>,
}

impl Clone for SourceShard {
    fn clone(&self) -> Self {
        Self {
            path: self.path.clone(),
            kind: match &self.kind {
                SourceKind::Local { file } => SourceKind::Local {
                    file: Arc::clone(file),
                },
                SourceKind::Remote { source, path } => SourceKind::Remote {
                    source: Arc::clone(source),
                    path: path.clone(),
                },
            },
            file_len: self.file_len,
            local_identity: self.local_identity.clone(),
        }
    }
}

impl std::fmt::Debug for SourceShard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceShard")
            .field("path", &self.path)
            .field("file_len", &self.file_len)
            .finish()
    }
}

impl SourceShard {
    fn verify_identity(&self) -> Result<(), Qwen4Error> {
        if let Some(expected) = &self.local_identity {
            verify_local_file_identity(&self.path, expected)?;
        }
        Ok(())
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), Qwen4Error> {
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
            Qwen4Error::Invalid(format!("{} source range overflows", self.path.display()))
        })?;
        if end > self.file_len {
            return Err(Qwen4Error::Invalid(format!(
                "{} source range [{offset}, {end}) exceeds {} bytes",
                self.path.display(),
                self.file_len
            )));
        }
        self.verify_identity()?;
        match &self.kind {
            SourceKind::Local { file } => read_exact_at(file, offset, dst)
                .map_err(|error| Qwen4Error::io(format!("read {}", self.path.display()), error)),
            SourceKind::Remote { source, path } => {
                source.read_range(path, offset, dst, Some(self.file_len))?;
                Ok(())
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SourceTensor {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    data_start: u64,
    data_end: u64,
    shard: Arc<SourceShard>,
}

impl SourceTensor {
    fn data_len(&self) -> u64 {
        self.data_end - self.data_start
    }

    fn read_range(&self, relative: u64, dst: &mut [u8]) -> Result<(), Qwen4Error> {
        let len = dst.len() as u64;
        let end = relative
            .checked_add(len)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{} range overflows", self.name)))?;
        if end > self.data_len() {
            return Err(Qwen4Error::Invalid(format!(
                "{} range [{relative}, {end}) exceeds tensor payload {}",
                self.name,
                self.data_len()
            )));
        }
        let offset = self
            .data_start
            .checked_add(relative)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{} file offset overflows", self.name)))?;
        self.shard.read_exact_at(offset, dst)
    }
}

fn source_paths(input: &Path) -> Result<SourceSet, Qwen4Error> {
    if let Some(raw) = input.to_str() {
        if let Some(spec) = parse_remote_spec(raw)? {
            let source = Arc::new(RemoteSource::new(spec)?);
            let paths = source.enumerate_shards()?;
            return Ok(SourceSet::Remote { source, paths });
        }
    }
    let metadata =
        fs::metadata(input).map_err(|error| Qwen4Error::io(input.display().to_string(), error))?;
    if metadata.is_file() {
        if input.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 input file must have .safetensors extension: {}",
                input.display()
            )));
        }
        let identity = local_file_identity(input)?;
        return Ok(SourceSet::Local {
            paths: vec![input.to_path_buf()],
            identities: vec![identity],
        });
    }
    if !metadata.is_dir() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 input is neither a directory nor a safetensors file: {}",
            input.display()
        )));
    }
    let mut paths = Vec::new();
    let entries = fs::read_dir(input)
        .map_err(|error| Qwen4Error::io(format!("read Qwen4 input {}", input.display()), error))?;
    for entry in entries {
        let entry = entry.map_err(|error| Qwen4Error::io("read Qwen4 directory entry", error))?;
        let path = entry.path();
        if entry
            .file_type()
            .map_err(|error| Qwen4Error::io(format!("stat {}", path.display()), error))?
            .is_file()
            && path.extension().and_then(|ext| ext.to_str()) == Some("safetensors")
        {
            paths.push(path);
        }
    }
    paths.sort_by(|left, right| left.as_os_str().cmp(right.as_os_str()));
    if paths.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 input directory contains no .safetensors shards: {}",
            input.display()
        )));
    }
    let identities = paths
        .iter()
        .map(|path| local_file_identity(path))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SourceSet::Local { paths, identities })
}

fn load_inventory(source: &SourceSet) -> Result<Vec<SourceTensor>, Qwen4Error> {
    let mut tensors = HashMap::<String, SourceTensor>::new();
    match source {
        SourceSet::Local { paths, .. } => {
            for path in paths {
                for tensor in parse_safetensors_header(path)? {
                    if tensors.insert(tensor.name.clone(), tensor).is_some() {
                        return Err(Qwen4Error::Invalid(format!(
                            "duplicate safetensors tensor name in Qwen4 input: {}",
                            path.display()
                        )));
                    }
                }
            }
        }
        SourceSet::Remote { source, paths } => {
            for path in paths {
                for tensor in parse_remote_safetensors_header(Arc::clone(source), path)? {
                    if tensors.insert(tensor.name.clone(), tensor).is_some() {
                        return Err(Qwen4Error::Invalid(format!(
                            "duplicate safetensors tensor name in remote shard {path}"
                        )));
                    }
                }
            }
        }
    }
    let mut tensors: Vec<_> = tensors.into_values().collect();
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(tensors)
}

fn parse_safetensors_header(path: &Path) -> Result<Vec<SourceTensor>, Qwen4Error> {
    let file =
        File::open(path).map_err(|error| Qwen4Error::io(path.display().to_string(), error))?;
    let local_identity = local_file_identity(path)?;
    let file_len = local_identity.len;
    let mut length_bytes = [0u8; 8];
    read_exact_at(&file, 0, &mut length_bytes).map_err(|error| {
        Qwen4Error::io(
            format!("read safetensors header length {}", path.display()),
            error,
        )
    })?;
    let shard = Arc::new(SourceShard {
        path: path.to_path_buf(),
        kind: SourceKind::Local {
            file: Arc::new(file),
        },
        file_len,
        local_identity: Some(local_identity),
    });
    parse_safetensors_header_from_shard(shard, length_bytes)
}

fn parse_remote_safetensors_header(
    source: Arc<RemoteSource>,
    path: &str,
) -> Result<Vec<SourceTensor>, Qwen4Error> {
    validate_remote_path(path, Some("safetensors"))?;
    let mut length_bytes = [0u8; 8];
    let file_len = source.read_range(path, 0, &mut length_bytes, None)?;
    let shard = Arc::new(SourceShard {
        path: PathBuf::from(source.url_for(path)),
        kind: SourceKind::Remote {
            source: Arc::clone(&source),
            path: path.to_string(),
        },
        file_len,
        local_identity: None,
    });
    parse_safetensors_header_from_shard(shard, length_bytes)
}

fn parse_safetensors_header_from_shard(
    shard: Arc<SourceShard>,
    length_bytes: [u8; 8],
) -> Result<Vec<SourceTensor>, Qwen4Error> {
    let path = shard.path.display().to_string();
    let file_len = shard.file_len;
    let header_len = u64::from_le_bytes(length_bytes);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(Qwen4Error::Invalid(format!(
            "{path} safetensors header length {header_len} is outside 1..={MAX_HEADER_BYTES}"
        )));
    }
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{path} header offset overflows")))?;
    if header_end > file_len {
        return Err(Qwen4Error::Invalid(format!(
            "{path} safetensors header is truncated: end {header_end}, file {file_len}"
        )));
    }
    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| Qwen4Error::Invalid(format!("{path} header is too large")))?;
    let mut header_bytes = vec![0u8; header_len_usize];
    shard.read_exact_at(8, &mut header_bytes)?;
    let header: Value = serde_json::from_slice(&header_bytes)
        .map_err(|error| Qwen4Error::json(format!("parse safetensors header {path}"), error))?;
    let object = header.as_object().ok_or_else(|| {
        Qwen4Error::Invalid(format!("{path} safetensors header is not an object"))
    })?;
    let mut tensors = Vec::with_capacity(object.len().saturating_sub(1));
    for (name, descriptor) in object {
        if name == "__metadata__" {
            continue;
        }
        let descriptor = descriptor.as_object().ok_or_else(|| {
            Qwen4Error::Invalid(format!("{name} descriptor in {path} is not an object"))
        })?;
        let dtype = descriptor
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} is missing a dtype")))?
            .to_string();
        let shape = descriptor
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} is missing a shape")))?
            .iter()
            .map(|dimension| {
                dimension.as_u64().ok_or_else(|| {
                    Qwen4Error::Invalid(format!("{name} has a non-integer shape dimension"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = descriptor
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} is missing data_offsets")))?;
        if offsets.len() != 2 {
            return Err(Qwen4Error::Invalid(format!(
                "{name} data_offsets must have exactly two elements"
            )));
        }
        let relative_start = offsets[0]
            .as_u64()
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} has a non-integer start offset")))?;
        let relative_end = offsets[1]
            .as_u64()
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} has a non-integer end offset")))?;
        let relative_len = relative_end
            .checked_sub(relative_start)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} data_offsets are reversed")))?;
        let expected_len = match dtype.as_str() {
            "BF16" => checked_bf16_bytes(&shape, name)?,
            "I64" => checked_product(&shape, name)?
                .checked_mul(8)
                .ok_or_else(|| Qwen4Error::Invalid(format!("{name} I64 length overflows")))?,
            // One byte per element: stock FP8 checkpoints (`--recipe stock-fp8`).
            "F8_E4M3" => checked_product(&shape, name)?,
            _ => relative_len,
        };
        if relative_len != expected_len {
            return Err(Qwen4Error::Invalid(format!(
                "{name} payload is {relative_len} bytes, expected {expected_len} for dtype {dtype}"
            )));
        }
        let data_start = header_end
            .checked_add(relative_start)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} data start overflows")))?;
        let data_end = header_end
            .checked_add(relative_end)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} data end overflows")))?;
        if data_end > file_len {
            return Err(Qwen4Error::Invalid(format!(
                "{name} payload [{data_start}, {data_end}) exceeds {file_len} bytes"
            )));
        }
        tensors.push(SourceTensor {
            name: name.clone(),
            dtype,
            shape,
            data_start,
            data_end,
            shard: Arc::clone(&shard),
        });
    }
    Ok(tensors)
}

fn load_optional_config(source: &SourceSet) -> Result<Option<Value>, Qwen4Error> {
    match source {
        SourceSet::Remote { source, .. } => {
            Ok(Some(source.read_json("config.json", MAX_CONFIG_BYTES)?))
        }
        SourceSet::Local { paths, .. } => {
            let first = paths.first().ok_or_else(|| {
                Qwen4Error::Invalid("Qwen4 local source has no safetensors shards".to_string())
            })?;
            let path = first
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("config.json");
            let metadata = match fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(error) => {
                    return Err(Qwen4Error::io(format!("stat {}", path.display()), error));
                }
            };
            if metadata.len() > MAX_CONFIG_BYTES {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 config {} is larger than {MAX_CONFIG_BYTES} bytes",
                    path.display()
                )));
            }
            let mut file = File::open(&path)
                .map_err(|error| Qwen4Error::io(path.display().to_string(), error))?;
            let mut bytes = Vec::with_capacity(metadata.len() as usize);
            file.read_to_end(&mut bytes)
                .map_err(|error| Qwen4Error::io(format!("read {}", path.display()), error))?;
            let value = serde_json::from_slice(&bytes)
                .map_err(|error| Qwen4Error::json(format!("parse {}", path.display()), error))?;
            Ok(Some(value))
        }
    }
}

/// Canonical HF tokenizer contract copied into every production Qwen4 HFQM
/// artifact. The tokenizer JSON is required and validated before any payload
/// quantization; sidecars remain optional but are embedded when present.
#[derive(Debug, Clone)]
struct TokenizerMetadata {
    tokenizer: String,
    tokenizer_config: Option<Value>,
    generation_config: Option<Value>,
}

fn load_tokenizer_metadata(source: &SourceSet) -> Result<TokenizerMetadata, Qwen4Error> {
    let (tokenizer_bytes, mut tokenizer_config, generation_config, chat_template) = match source {
        SourceSet::Local { paths, .. } => {
            let first = paths.first().ok_or_else(|| {
                Qwen4Error::Invalid("Qwen4 local source has no safetensors shards".to_string())
            })?;
            let parent = first.parent().unwrap_or_else(|| Path::new("."));
            let tokenizer_path = require_local_tokenizer(parent)?;
            (
                read_local_bytes(&tokenizer_path, MAX_TOKENIZER_BYTES, true)?
                    .expect("required local tokenizer"),
                read_local_with_compat(parent, "tokenizer_config.json", read_local_json)?,
                read_local_json(&parent.join("generation_config.json"), MAX_CONFIG_BYTES)?,
                read_local_with_compat(parent, "chat_template.jinja", read_local_text)?,
            )
        }
        SourceSet::Remote { source, .. } => (
            match source.read_bounded("tokenizer.json", MAX_TOKENIZER_BYTES) {
                Ok(bytes) => bytes,
                Err(error) if error.to_string().contains("returned HTTP 404") => source
                    .read_bounded(
                        &format!("{TOKENIZER_COMPAT_DIR}/tokenizer.json"),
                        MAX_TOKENIZER_BYTES,
                    )?,
                Err(error) => return Err(error),
            },
            read_remote_with_compat(source, "tokenizer_config.json", read_remote_optional_json)?,
            read_remote_optional_json(source, "generation_config.json", MAX_CONFIG_BYTES)?,
            read_remote_with_compat(source, "chat_template.jinja", read_remote_optional_text)?,
        ),
    };
    let tokenizer = String::from_utf8(tokenizer_bytes).map_err(|error| {
        Qwen4Error::Invalid(format!("Qwen4 tokenizer.json is not UTF-8: {error}"))
    })?;
    hipfire_runtime::tokenizer::Tokenizer::from_hf_json(&tokenizer).map_err(|error| {
        Qwen4Error::Invalid(format!("Qwen4 tokenizer.json is invalid: {error}"))
    })?;

    if let Some(template) = chat_template {
        let config = tokenizer_config.get_or_insert_with(|| Value::Object(Map::new()));
        let object = config.as_object_mut().ok_or_else(|| {
            Qwen4Error::Invalid("Qwen4 tokenizer_config.json must be a JSON object".to_string())
        })?;
        let has_template = object
            .get("chat_template")
            .map(|value| !value.is_null())
            .unwrap_or(false);
        if !has_template {
            object.insert("chat_template".to_string(), Value::String(template));
        }
    }

    Ok(TokenizerMetadata {
        tokenizer,
        tokenizer_config,
        generation_config,
    })
}

/// Subdirectory of a source that holds a converted HF tokenizer when the
/// checkpoint's own layout ships only a tiktoken vocabulary (Qwen4-35B-A3B).
const TOKENIZER_COMPAT_DIR: &str = "tokenizer-compat";

/// `<dir>/tokenizer.json` when present, else `<dir>/tokenizer-compat/tokenizer.json`.
/// The Flash-Next layout (top-level file) is therefore resolved exactly as
/// before.
fn require_local_tokenizer(directory: &Path) -> Result<PathBuf, Qwen4Error> {
    let top_level = directory.join("tokenizer.json");
    if top_level.is_file() {
        return Ok(top_level);
    }
    let compat = directory.join(TOKENIZER_COMPAT_DIR).join("tokenizer.json");
    if compat.is_file() {
        return Ok(compat);
    }
    Err(Qwen4Error::Invalid(format!(
        "Qwen4 production admission requires an HF tokenizer.json, found neither {} nor {}; a \
         checkpoint that ships only a tiktoken vocabulary and a python encoder must be converted \
         to tokenizer.json (e.g. under {TOKENIZER_COMPAT_DIR}/) first",
        top_level.display(),
        compat.display()
    )))
}

/// Read `<dir>/<name>`; only when it is absent fall back to
/// `<dir>/tokenizer-compat/<name>` (the top-level file is always the base).
fn read_local_with_compat<T>(
    directory: &Path,
    name: &str,
    read: fn(&Path, u64) -> Result<Option<T>, Qwen4Error>,
) -> Result<Option<T>, Qwen4Error> {
    match read(&directory.join(name), MAX_CONFIG_BYTES)? {
        Some(value) => Ok(Some(value)),
        None => read(
            &directory.join(TOKENIZER_COMPAT_DIR).join(name),
            MAX_CONFIG_BYTES,
        ),
    }
}

/// Remote counterpart of [`read_local_with_compat`].
fn read_remote_with_compat<T>(
    source: &RemoteSource,
    name: &str,
    read: fn(&RemoteSource, &str, u64) -> Result<Option<T>, Qwen4Error>,
) -> Result<Option<T>, Qwen4Error> {
    match read(source, name, MAX_CONFIG_BYTES)? {
        Some(value) => Ok(Some(value)),
        None => read(
            source,
            &format!("{TOKENIZER_COMPAT_DIR}/{name}"),
            MAX_CONFIG_BYTES,
        ),
    }
}

/// The source config's own `model_type` (`qwen4_exp` or `qwen4_moe`), written
/// as the artifact's root `model_type`; `qwen4_exp` only when there is no
/// config to read it from.
fn source_model_type(config: Option<&Value>) -> String {
    config
        .and_then(|config| config.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("qwen4_exp")
        .to_string()
}

fn read_local_bytes(
    path: &Path,
    max_bytes: u64,
    required: bool,
) -> Result<Option<Vec<u8>>, Qwen4Error> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound && !required => return Ok(None),
        Err(error) => return Err(Qwen4Error::io(format!("stat {}", path.display()), error)),
    };
    if metadata.len() > max_bytes {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 metadata file {} is larger than {max_bytes} bytes",
            path.display()
        )));
    }
    let capacity = usize::try_from(metadata.len()).map_err(|_| {
        Qwen4Error::Invalid(format!(
            "Qwen4 metadata file {} is too large",
            path.display()
        ))
    })?;
    let mut file =
        File::open(path).map_err(|error| Qwen4Error::io(path.display().to_string(), error))?;
    let mut bytes = Vec::with_capacity(capacity);
    file.read_to_end(&mut bytes)
        .map_err(|error| Qwen4Error::io(format!("read {}", path.display()), error))?;
    if bytes.len() as u64 > max_bytes {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 metadata file {} grew above {max_bytes} bytes while reading",
            path.display()
        )));
    }
    Ok(Some(bytes))
}

fn read_local_text(path: &Path, max_bytes: u64) -> Result<Option<String>, Qwen4Error> {
    let Some(bytes) = read_local_bytes(path, max_bytes, false)? else {
        return Ok(None);
    };
    String::from_utf8(bytes).map(Some).map_err(|error| {
        Qwen4Error::Invalid(format!(
            "Qwen4 metadata {} is not UTF-8: {error}",
            path.display()
        ))
    })
}

fn read_local_json(path: &Path, max_bytes: u64) -> Result<Option<Value>, Qwen4Error> {
    let Some(bytes) = read_local_bytes(path, max_bytes, false)? else {
        return Ok(None);
    };
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| Qwen4Error::json(format!("parse {}", path.display()), error))
}

fn read_remote_optional_json(
    source: &RemoteSource,
    path: &str,
    max_bytes: u64,
) -> Result<Option<Value>, Qwen4Error> {
    match source.read_json(path, max_bytes) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.to_string().contains("returned HTTP 404") => Ok(None),
        Err(error) => Err(error),
    }
}

fn read_remote_optional_text(
    source: &RemoteSource,
    path: &str,
    max_bytes: u64,
) -> Result<Option<String>, Qwen4Error> {
    match source.read_bounded(path, max_bytes) {
        Ok(bytes) => String::from_utf8(bytes)
            .map(Some)
            .map_err(|error| Qwen4Error::Invalid(format!("remote {path} is not UTF-8: {error}"))),
        Err(error) if error.to_string().contains("returned HTTP 404") => Ok(None),
        Err(error) => Err(error),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum I64Role {
    Multipliers,
    VocabSizes,
    Offsets,
}

fn i64_role(name: &str) -> Option<I64Role> {
    if name.ends_with(".layer_multipliers") {
        Some(I64Role::Multipliers)
    } else if name.ends_with(".ngram_heads_vocab_sizes") {
        Some(I64Role::VocabSizes)
    } else if name.ends_with(".ngram_heads_offsets") {
        Some(I64Role::Offsets)
    } else {
        None
    }
}

fn ple_shard_index(name: &str) -> Option<usize> {
    let marker = ".ngram_embedding.shard_";
    let start = name.find(marker)? + marker.len();
    let rest = &name[start..];
    let digits_end = rest.find(".weight")?;
    if digits_end == 0 || &rest[digits_end..] != ".weight" {
        return None;
    }
    let digits = &rest[..digits_end];
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn is_vision_tensor(name: &str) -> bool {
    [
        "model.visual.",
        "model.vision_tower.",
        "model.vision_projection.",
        "model.multi_modal_projector.",
        "vision_tower.",
        "visual.",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ManifestRole {
    Bf16,
    Matrix(DType),
    /// Rank-3 routed expert block (`[experts, rows, K]`).  The role carries the
    /// manifest's declared target so the plan packs exactly what the loader
    /// expects; a role that only knew "expert" would have to guess, and a guess
    /// that drifts from the manifest is a mis-decoded weight, not an error.
    GateUp(DType),
    Down(DType),
    Ple,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ManifestExpectation {
    shape: Vec<u64>,
    role: ManifestRole,
    is_mtp: bool,
    ple_index: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MetadataExpectation {
    role: I64Role,
    shape: Vec<u64>,
}

#[derive(Debug)]
struct ManifestIndex {
    required: BTreeMap<String, ManifestExpectation>,
    aliases: BTreeMap<String, ManifestExpectation>,
    metadata: BTreeMap<String, MetadataExpectation>,
    ple_names: BTreeMap<usize, String>,
    manifest_order: HashMap<String, usize>,
}
impl ManifestIndex {
    fn build(manifest: &Qwen4Manifest, ple: &PleGeometry) -> Result<Self, Qwen4Error> {
        let mut required = BTreeMap::new();
        let mut aliases = BTreeMap::new();
        let mut ple_names = BTreeMap::new();
        let mut manifest_order = HashMap::new();
        for (order, entry) in manifest.weights.iter().enumerate() {
            manifest_order.insert(entry.name.clone(), order);
            let shape = entry
                .logical_shape
                .iter()
                .map(|&dimension| {
                    u64::try_from(dimension).map_err(|_| {
                        Qwen4Error::Invalid(format!(
                            "Qwen4 manifest shape for {} does not fit u64",
                            entry.name
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let role = if entry.residency.is_external() {
                ManifestRole::Ple
            } else if entry.name.ends_with(".experts.gate_up_proj") && shape.len() == 3 {
                ManifestRole::GateUp(entry.dtype)
            } else if entry.name.ends_with(".experts.down_proj") && shape.len() == 3 {
                ManifestRole::Down(entry.dtype)
            } else if qwen4_quantized_dtype(entry.dtype) {
                ManifestRole::Matrix(entry.dtype)
            } else if entry.dtype == DType::BF16 {
                ManifestRole::Bf16
            } else {
                // Silent demotion to BF16 here is exactly how a packed trunk
                // once shipped unpacked: the manifest asked for a matrix quant
                // the predicate did not recognise and the plan quietly carried
                // source bytes instead.  Fail instead of demoting.
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 manifest offers {} as {:?}, which no plan role can carry; \
                     a matrix target must be BF16, Q8_0 or MFP4G32E8SOA",
                    entry.name, entry.dtype
                )));
            };
            let ple_index = if role == ManifestRole::Ple {
                let index = ple_shard_index(&entry.name).ok_or_else(|| {
                    Qwen4Error::Invalid(format!(
                        "Qwen4 manifest external record is not a numeric PLE shard: {}",
                        entry.name
                    ))
                })?;
                if index >= ple.shard_count {
                    return Err(Qwen4Error::Invalid(format!(
                        "Qwen4 manifest PLE shard index {index} is outside 0..{}",
                        ple.shard_count - 1
                    )));
                }
                if ple_names.insert(index, entry.name.clone()).is_some() {
                    return Err(Qwen4Error::Invalid(format!(
                        "Qwen4 manifest has duplicate PLE shard index {index}"
                    )));
                }
                Some(index)
            } else {
                None
            };
            let expectation = ManifestExpectation {
                shape,
                role,
                is_mtp: entry.name.starts_with("mtp."),
                ple_index,
            };
            let is_alias = matches!(entry.policy, ShardPolicy::Tied { .. });
            if required.contains_key(&entry.name) || aliases.contains_key(&entry.name) {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 manifest has duplicate weight name {}",
                    entry.name
                )));
            }
            if is_alias {
                aliases.insert(entry.name.clone(), expectation);
            } else {
                required.insert(entry.name.clone(), expectation);
            }
        }
        if ple_names.len() != ple.shard_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 manifest requires {} numeric PLE shards, found {}",
                ple.shard_count,
                ple_names.len()
            )));
        }

        let mut metadata = BTreeMap::new();
        for record in &manifest.metadata {
            let role = i64_role(&record.name).ok_or_else(|| {
                Qwen4Error::Invalid(format!(
                    "Qwen4 manifest has unknown I64 metadata record {}",
                    record.name
                ))
            })?;
            let shape = record
                .shape
                .iter()
                .map(|&dimension| {
                    u64::try_from(dimension).map_err(|_| {
                        Qwen4Error::Invalid(format!(
                            "Qwen4 metadata shape for {} does not fit u64",
                            record.name
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if record.source_dtype != "I64" {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 metadata {} has source dtype {}, expected I64",
                    record.name, record.source_dtype
                )));
            }
            if required.contains_key(&record.name)
                || aliases.contains_key(&record.name)
                || metadata
                    .insert(record.name.clone(), MetadataExpectation { role, shape })
                    .is_some()
            {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 manifest has duplicate metadata name {}",
                    record.name
                )));
            }
        }
        let roles: BTreeSet<_> = metadata.values().map(|record| record.role).collect();
        if roles.len() != 3
            || !roles.contains(&I64Role::Multipliers)
            || !roles.contains(&I64Role::VocabSizes)
            || !roles.contains(&I64Role::Offsets)
        {
            return Err(Qwen4Error::Invalid(
                "Qwen4 manifest must declare exactly three distinct PLE I64 metadata roles"
                    .to_string(),
            ));
        }
        Ok(Self {
            required,
            aliases,
            metadata,
            ple_names,
            manifest_order,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertKind {
    GateUp,
    Down,
}

fn checked_product(values: &[u64], what: &str) -> Result<u64, Qwen4Error> {
    values.iter().try_fold(1u64, |product, &value| {
        product
            .checked_mul(value)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{what} dimensions overflow u64")))
    })
}

fn checked_bf16_bytes(shape: &[u64], what: &str) -> Result<u64, Qwen4Error> {
    checked_product(shape, what)?
        .checked_mul(2)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{what} BF16 byte length overflows u64")))
}

fn shape_u32(shape: &[u64], name: &str) -> Result<Vec<u32>, Qwen4Error> {
    if shape.len() > u8::MAX as usize {
        return Err(Qwen4Error::Invalid(format!(
            "{name} has {} dimensions, HFQM supports at most {}",
            shape.len(),
            u8::MAX
        )));
    }
    shape
        .iter()
        .map(|&dimension| {
            u32::try_from(dimension).map_err(|_| {
                Qwen4Error::Invalid(format!("{name} dimension {dimension} does not fit u32"))
            })
        })
        .collect()
}

fn validate_expert_shape(
    tensor: &SourceTensor,
    kind: ExpertKind,
    expected: &[u64],
) -> Result<(u64, u64), Qwen4Error> {
    if tensor.shape != expected {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {:?}, expected {:?}; Qwen4 never pads expert K",
            tensor.name, tensor.shape, expected
        )));
    }
    if tensor.shape.len() != 3 {
        return Err(Qwen4Error::Invalid(format!(
            "{} manifest expert role {kind:?} requires a rank-3 tensor",
            tensor.name
        )));
    }
    let rows = tensor.shape[0]
        .checked_mul(tensor.shape[1])
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} row count overflows", tensor.name)))?;
    let k = tensor.shape[2];
    let expected_bytes = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
    if tensor.data_len() != expected_bytes {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {} payload bytes, expected {}",
            tensor.name,
            tensor.data_len(),
            expected_bytes
        )));
    }
    Ok((rows, k))
}

fn validate_matrix_shape(
    tensor: &SourceTensor,
    expected: &[u64],
) -> Result<(u64, u64), Qwen4Error> {
    if tensor.shape != expected {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {:?}, expected manifest matrix shape {:?}",
            tensor.name, tensor.shape, expected
        )));
    }
    if tensor.shape.len() != 2 {
        return Err(Qwen4Error::Invalid(format!(
            "{} manifest matrix role requires a rank-2 tensor",
            tensor.name
        )));
    }
    let rows = tensor.shape[0];
    let k = tensor.shape[1];
    let expected_bytes = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
    if tensor.data_len() != expected_bytes {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {} payload bytes, expected {}",
            tensor.name,
            tensor.data_len(),
            expected_bytes
        )));
    }
    Ok((rows, k))
}

/// Wire tag and group size for a packed matrix dtype.  A dtype with no tag is
/// an error rather than an `unreachable!`: the plan's role derivation and this
/// table drifting apart is how a quantized trunk once shipped unpacked, and a
/// panic is a poor way to learn that.
fn matrix_quant_type(dtype: DType) -> Result<(u8, u32), Qwen4Error> {
    match dtype {
        DType::MQ4G256V2 => Ok((MQ4G256V2_QUANT_TYPE, MQ4G256V2_GROUP_SIZE as u32)),
        DType::MQ4G128V2 => Ok((MQ4G128V2_QUANT_TYPE, MQ4G128V2_GROUP_SIZE as u32)),
        DType::MQ6G256V2 => Ok((MQ6G256V2_QUANT_TYPE, MQ6G256V2_GROUP_SIZE as u32)),
        DType::Q8_0 => Ok((Q8F16_QUANT_TYPE, Q8F16_BLOCK_SIZE as u32)),
        DType::MFP4G32E8SOA => Ok((MFP4G32E8SOA_QUANT_TYPE, MFP4G32E8SOA_BLOCK_SIZE as u32)),
        DType::W3G256 => Ok((W3G256_QUANT_TYPE, W3G256_GROUP_SIZE as u32)),
        DType::W3G128 => Ok((W3G128_QUANT_TYPE, W3G128_GROUP_SIZE as u32)),
        DType::W6G256 => Ok((W6G256_QUANT_TYPE, W6G256_GROUP_SIZE as u32)),
        DType::W6G128 => Ok((W6G128_QUANT_TYPE, W6G128_GROUP_SIZE as u32)),
        DType::W5G256 => Ok((W5G256_QUANT_TYPE, W5G256_GROUP_SIZE as u32)),
        DType::W5G128 => Ok((W5G128_QUANT_TYPE, W5G128_GROUP_SIZE as u32)),
        DType::W2G256 => Ok((W2G256_QUANT_TYPE, W2G256_GROUP_SIZE as u32)),
        DType::W2G128 => Ok((W2G128_QUANT_TYPE, W2G128_GROUP_SIZE as u32)),
        DType::NL3G256 => Ok((NL3G256_QUANT_TYPE, NL3G256_GROUP_SIZE as u32)),
        DType::NL3G128 => Ok((NL3G128_QUANT_TYPE, NL3G128_GROUP_SIZE as u32)),
        DType::NL4G256 => Ok((NL4G256_QUANT_TYPE, NL4G256_GROUP_SIZE as u32)),
        DType::NL4G128 => Ok((NL4G128_QUANT_TYPE, NL4G128_GROUP_SIZE as u32)),
        DType::NL34G256 => Ok((NL34G256_QUANT_TYPE, NL34G256_GROUP_SIZE as u32)),
        DType::NL34G128 => Ok((NL34G128_QUANT_TYPE, NL34G128_GROUP_SIZE as u32)),
        DType::NL234G256 => Ok((NL234G256_QUANT_TYPE, NL234G256_GROUP_SIZE as u32)),
        DType::NL234G128 => Ok((NL234G128_QUANT_TYPE, NL234G128_GROUP_SIZE as u32)),
        other => Err(Qwen4Error::Invalid(format!(
            "Qwen4 matrix quant dtype {other:?} has no wire tag; add it to matrix_quant_type"
        ))),
    }
}

fn quantized_data_len_for_dtype(dtype: DType, rows: u64, k: u64) -> Result<u64, Qwen4Error> {
    if dtype == DType::MFP4G32E8SOA {
        return mfp4e8soa_row_geometry(rows, k).map(|(_, extent)| extent);
    }
    let (group_size, group_bytes, require_aligned_k) = match dtype {
        DType::MQ4G256V2 => (MQ4G256V2_GROUP_SIZE, MQ4G256V2_GROUP_BYTES, true),
        DType::MQ4G128V2 => (MQ4G128V2_GROUP_SIZE, MQ4G128V2_GROUP_BYTES, false),
        DType::MQ6G256V2 => (MQ6G256V2_GROUP_SIZE, MQ6G256V2_GROUP_BYTES, true),
        DType::Q8_0 => (Q8F16_BLOCK_SIZE, Q8F16_BLOCK_BYTES, false),
        DType::W3G256 => (W3G256_GROUP_SIZE, W3G256_GROUP_BYTES, true),
        DType::W3G128 => (W3G128_GROUP_SIZE, W3G128_GROUP_BYTES, true),
        DType::W6G256 => (W6G256_GROUP_SIZE, W6G256_GROUP_BYTES, true),
        DType::W6G128 => (W6G128_GROUP_SIZE, W6G128_GROUP_BYTES, true),
        DType::W5G256 => (W5G256_GROUP_SIZE, W5G256_GROUP_BYTES, true),
        DType::W5G128 => (W5G128_GROUP_SIZE, W5G128_GROUP_BYTES, true),
        DType::W2G256 => (W2G256_GROUP_SIZE, W2G256_GROUP_BYTES, true),
        DType::W2G128 => (W2G128_GROUP_SIZE, W2G128_GROUP_BYTES, true),
        DType::NL3G256 => (NL3G256_GROUP_SIZE, NL3G256_GROUP_BYTES, true),
        DType::NL3G128 => (NL3G128_GROUP_SIZE, NL3G128_GROUP_BYTES, true),
        DType::NL4G256 => (NL4G256_GROUP_SIZE, NL4G256_GROUP_BYTES, true),
        DType::NL4G128 => (NL4G128_GROUP_SIZE, NL4G128_GROUP_BYTES, true),
        _ => {
            return Err(Qwen4Error::Invalid(format!(
                "unsupported Qwen4 matrix quant dtype {dtype:?}"
            )));
        }
    };
    if require_aligned_k && k % group_size != 0 {
        return Err(Qwen4Error::Invalid(format!(
            "matrix K={k} is not aligned to quantizer group {group_size}"
        )));
    }
    let groups = if require_aligned_k {
        k / group_size
    } else {
        k.checked_add(group_size - 1)
            .and_then(|rounded| rounded.checked_div(group_size))
            .ok_or_else(|| {
                Qwen4Error::Invalid("quantized matrix group count overflows".to_string())
            })?
    };
    rows.checked_mul(groups)
        .and_then(|groups| groups.checked_mul(group_bytes))
        .ok_or_else(|| Qwen4Error::Invalid("quantized matrix byte length overflows".to_string()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    Bf16,
    /// A packed matrix: rank-2, or rank-3 for a routed expert block, whose
    /// leading dimensions flatten into the row count the format streams.  The
    /// dtype is the manifest's declaration, never re-derived here — a planner
    /// that second-guessed it would pack a geometry the loader cannot decode.
    Quant(DType),
    Ple,
    I64(I64Role),
}

#[derive(Clone, Debug)]
struct PlannedEntry {
    source: SourceTensor,
    name: String,
    quant_type: u8,
    shape: Vec<u32>,
    group_size: u32,
    data_len: u64,
    kind: EntryKind,
}
#[derive(Clone, Debug)]
struct PleMetadata {
    multipliers: Vec<i64>,
    vocab_sizes: Vec<i64>,
    prefix_offsets: Vec<i64>,
}

#[derive(Debug)]
struct EntryPlan {
    entries: Vec<PlannedEntry>,
    ple_metadata: Option<PleMetadata>,
    row_chunk: usize,
    resident_entries: usize,
    expert_entries: usize,
    resident_bytes: u64,
    external_ple_bytes: u64,
    ple_shards: usize,
    geometry: ModelGeometry,
}

fn read_i64_array(tensor: &SourceTensor, expected_len: usize) -> Result<Vec<i64>, Qwen4Error> {
    if tensor.dtype != "I64" {
        return Err(Qwen4Error::Invalid(format!(
            "{} has dtype {}, expected I64 metadata",
            tensor.name, tensor.dtype
        )));
    }
    if tensor.shape != [expected_len as u64] {
        return Err(Qwen4Error::Invalid(format!(
            "{} has shape {:?}, expected [{expected_len}]",
            tensor.name, tensor.shape
        )));
    }
    let expected_bytes = (expected_len as u64)
        .checked_mul(8)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} I64 byte length overflows", tensor.name)))?;
    if tensor.data_len() != expected_bytes {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {} payload bytes, expected {}",
            tensor.name,
            tensor.data_len(),
            expected_bytes
        )));
    }
    let mut bytes = vec![0u8; expected_bytes as usize];
    tensor.read_range(0, &mut bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("chunks_exact(8)")))
        .collect())
}

fn is_prime(value: i64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3i64;
    while divisor <= value / divisor {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

fn validate_ple_metadata(
    multipliers: &[i64],
    vocab_sizes: &[i64],
    prefix_offsets: &[i64],
    ple: &PleGeometry,
) -> Result<u64, Qwen4Error> {
    if multipliers.len() != 3 {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 PLE multipliers must have length 3, got {}",
            multipliers.len()
        )));
    }
    let heads = ple.head_count;
    if vocab_sizes.len() != heads || prefix_offsets.len() != heads {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 PLE metadata requires {heads} vocab sizes and offsets"
        )));
    }
    let mut valid_rows = 0u64;
    for (index, &vocab_size) in vocab_sizes.iter().enumerate() {
        if vocab_size <= 0 || !is_prime(vocab_size) {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 PLE vocabulary size at head {index} is not a positive prime: {vocab_size}"
            )));
        }
        valid_rows = valid_rows.checked_add(vocab_size as u64).ok_or_else(|| {
            Qwen4Error::Invalid("Qwen4 PLE valid row count overflows".to_string())
        })?;
        let expected_offset = if index == 0 {
            0
        } else {
            prefix_offsets[index - 1]
                .checked_add(vocab_sizes[index - 1])
                .ok_or_else(|| {
                    Qwen4Error::Invalid("Qwen4 PLE prefix offset overflows i64".to_string())
                })?
        };
        if prefix_offsets[index] != expected_offset {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 PLE offset {index} is {}, expected {expected_offset}",
                prefix_offsets[index]
            )));
        }
    }
    if prefix_offsets[0] != 0 {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 PLE first prefix offset is {}, expected 0",
            prefix_offsets[0]
        )));
    }
    let final_end = prefix_offsets[heads - 1]
        .checked_add(vocab_sizes[heads - 1])
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 PLE final offset overflows i64".to_string()))?;
    if final_end < 0 || final_end as u64 != valid_rows {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 PLE final offset {final_end} does not equal valid rows {valid_rows}"
        )));
    }
    let physical_rows = ple.physical_rows()?;
    if valid_rows > physical_rows {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 PLE valid rows {valid_rows} exceed physical rows {physical_rows}"
        )));
    }
    if let Some(config) = &ple.hash {
        // The stored arrays must be exactly the hash geometry the config
        // declares: its successive primes, valid rows and padding.
        let unsigned = |values: &[i64], what: &str| -> Result<Vec<u64>, Qwen4Error> {
            values
                .iter()
                .map(|&value| {
                    u64::try_from(value).map_err(|_| {
                        Qwen4Error::Invalid(format!("Qwen4 PLE {what} holds a negative value"))
                    })
                })
                .collect()
        };
        let metadata = PleHashMetadata::from_parts(
            [multipliers[0], multipliers[1], multipliers[2]],
            &unsigned(vocab_sizes, "head vocabulary sizes")?,
            &unsigned(prefix_offsets, "head offsets")?,
            config.padded_rows,
            config.padding_multiple as u64,
        )
        .map_err(|error| {
            Qwen4Error::Invalid(format!("Qwen4 PLE hash metadata is invalid: {error}"))
        })?;
        config.check_hash_metadata(&metadata).map_err(|error| {
            Qwen4Error::Invalid(format!(
                "Qwen4 PLE hash metadata disagrees with the config geometry: {error}"
            ))
        })?;
    }

    Ok(valid_rows)
}
fn validate_manifest_inventory_names(
    tensors: &[SourceTensor],
    inventory: &ManifestIndex,
) -> Result<(), Qwen4Error> {
    let mut seen_metadata = BTreeSet::new();
    let mut seen_required = BTreeSet::new();
    let mut seen_aliases = BTreeSet::new();
    for tensor in tensors {
        if inventory.metadata.contains_key(&tensor.name) {
            if !seen_metadata.insert(tensor.name.clone()) {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 I64 metadata record {}",
                    tensor.name
                )));
            }
        } else if inventory.required.contains_key(&tensor.name) {
            if !seen_required.insert(tensor.name.clone()) {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 manifest source record {}",
                    tensor.name
                )));
            }
        } else if inventory.aliases.contains_key(&tensor.name) {
            if !seen_aliases.insert(tensor.name.clone()) {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 manifest alias record {}",
                    tensor.name
                )));
            }
        } else if !is_vision_tensor(&tensor.name) {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 source tensor {} is not declared by the manifest",
                tensor.name
            )));
        }
    }
    let missing_metadata: Vec<_> = inventory
        .metadata
        .keys()
        .filter(|name| !seen_metadata.contains(*name))
        .map(String::as_str)
        .collect();
    if !missing_metadata.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 source is missing manifest metadata records {missing_metadata:?}"
        )));
    }
    let missing_required: Vec<_> = inventory
        .required
        .keys()
        .filter(|name| !seen_required.contains(*name))
        .map(String::as_str)
        .collect();
    if !missing_required.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 source is missing {} manifest records: {missing_required:?}",
            missing_required.len()
        )));
    }
    Ok(())
}

fn validate_manifest_source(
    tensor: &SourceTensor,
    expected: &ManifestExpectation,
) -> Result<(), Qwen4Error> {
    if tensor.dtype != "BF16" {
        return Err(Qwen4Error::Invalid(format!(
            "{} has dtype {}, expected source BF16",
            tensor.name, tensor.dtype
        )));
    }
    if tensor.shape != expected.shape {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {:?}, expected manifest shape {:?}",
            tensor.name, tensor.shape, expected.shape
        )));
    }
    let expected_bytes = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
    if tensor.data_len() != expected_bytes {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {} payload bytes, expected {}",
            tensor.name,
            tensor.data_len(),
            expected_bytes
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn plan_entries(
    tensors: Vec<SourceTensor>,
    row_chunk: usize,
    manifest: &Qwen4Manifest,
    geometry: &ModelGeometry,
    w3_experts: bool,
    w6_experts: bool,
    w5_experts: bool,
    w2_experts: bool,
    nl3_experts: bool,
    nl4_experts: bool,
    down_grid: Option<crate::cli::Qwen4ExpertGrid>,
    hybrid_mq4_layers: Option<&BTreeSet<usize>>,
    hybrid_w6_layers: Option<&BTreeSet<usize>>,
    layer_map: Option<&BTreeMap<usize, LayerMapEntry>>,
) -> Result<EntryPlan, Qwen4Error> {
    let inventory = ManifestIndex::build(manifest, &geometry.ple)?;
    validate_manifest_inventory_names(&tensors, &inventory)?;
    if let Some(dg) = down_grid {
        if !matches!(
            dg,
            crate::cli::Qwen4ExpertGrid::Symmetric
                | crate::cli::Qwen4ExpertGrid::W2
                | crate::cli::Qwen4ExpertGrid::W3
                | crate::cli::Qwen4ExpertGrid::Nl3
                | crate::cli::Qwen4ExpertGrid::Nl4
                | crate::cli::Qwen4ExpertGrid::W5
                | crate::cli::Qwen4ExpertGrid::W6
        ) {
            return Err(Qwen4Error::Invalid(format!(
                "--qwen4-expert-down-grid accepts only symmetric, w2, w3, nl3, nl4, w5, or w6 \
                 (got {dg:?})"
            )));
        }
    }
    let valid_trunk_layers: BTreeSet<usize> = inventory
        .required
        .keys()
        .filter_map(|name| trunk_expert_layer(name).map(|(layer, _)| layer))
        .collect();
    if let Some(w6_set) = hybrid_w6_layers {
        if w6_set.is_empty() {
            return Err(Qwen4Error::Invalid(
                "--qwen4-w6-layers must select at least one trunk MoE layer".to_string(),
            ));
        }
        if let Some(&bad) = w6_set.iter().find(|l| !valid_trunk_layers.contains(l)) {
            return Err(Qwen4Error::Invalid(format!(
                "--qwen4-w6-layers includes layer {bad}, which is not a trunk MoE layer in this \
                 checkpoint (valid trunk MoE layers: {}..={})",
                valid_trunk_layers.first().copied().unwrap_or(0),
                valid_trunk_layers.last().copied().unwrap_or(0)
            )));
        }
    }
    if let Some(lm) = layer_map {
        if let Some(&bad) = lm.keys().find(|l| !valid_trunk_layers.contains(l)) {
            return Err(Qwen4Error::Invalid(format!(
                "--qwen4-layer-map includes layer {bad}, which is not a trunk MoE layer in this \
                 checkpoint (valid trunk MoE layers: {}..={})",
                valid_trunk_layers.first().copied().unwrap_or(0),
                valid_trunk_layers.last().copied().unwrap_or(0)
            )));
        }
    }
    let mut metadata_sources: BTreeMap<I64Role, SourceTensor> = BTreeMap::new();
    let mut ple_sources: BTreeMap<usize, SourceTensor> = BTreeMap::new();
    let mut metadata_entries = Vec::new();
    let mut resident = Vec::new();
    let mut seen_metadata = BTreeSet::new();
    let mut seen_required = BTreeSet::new();
    let mut seen_aliases = BTreeSet::new();
    let mut expert_entries = 0usize;
    let mut gate_up_count = 0usize;
    let mut down_count = 0usize;
    let mut mtp_gate_up = false;
    let mut mtp_down = false;

    for tensor in tensors {
        if let Some(expected) = inventory.metadata.get(&tensor.name) {
            if !seen_metadata.insert(tensor.name.clone()) {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 I64 metadata record {}",
                    tensor.name
                )));
            }
            if tensor.dtype != "I64" {
                return Err(Qwen4Error::Invalid(format!(
                    "{} has dtype {}, expected manifest I64 metadata",
                    tensor.name, tensor.dtype
                )));
            }
            if tensor.shape != expected.shape {
                return Err(Qwen4Error::Invalid(format!(
                    "{} has {:?}, expected manifest metadata shape {:?}",
                    tensor.name, tensor.shape, expected.shape
                )));
            }
            let data_len = checked_product(&tensor.shape, &tensor.name)?
                .checked_mul(8)
                .ok_or_else(|| {
                    Qwen4Error::Invalid(format!("{} I64 payload length overflows", tensor.name))
                })?;
            if tensor.data_len() != data_len {
                return Err(Qwen4Error::Invalid(format!(
                    "{} has {} payload bytes, expected {}",
                    tensor.name,
                    tensor.data_len(),
                    data_len
                )));
            }
            metadata_sources.insert(expected.role, tensor);
            continue;
        }

        if let Some(expected) = inventory.required.get(&tensor.name) {
            if !seen_required.insert(tensor.name.clone()) {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 manifest source record {}",
                    tensor.name
                )));
            }
            validate_manifest_source(&tensor, expected)?;
            match expected.role {
                ManifestRole::Ple => {
                    let index = expected
                        .ple_index
                        .expect("manifest PLE role has a numeric shard index");
                    geometry
                        .ple
                        .check_shard_shape(&tensor.name, &tensor.shape)?;
                    if ple_sources.insert(index, tensor).is_some() {
                        return Err(Qwen4Error::Invalid(format!(
                            "duplicate Qwen4 PLE shard index {index}"
                        )));
                    }
                }
                ManifestRole::GateUp(dtype) | ManifestRole::Down(dtype) => {
                    let kind = match expected.role {
                        ManifestRole::GateUp(_) => ExpertKind::GateUp,
                        ManifestRole::Down(_) => ExpertKind::Down,
                        ManifestRole::Bf16 | ManifestRole::Matrix(_) | ManifestRole::Ple => {
                            unreachable!("matched expert manifest role")
                        }
                    };
                    let layer_is_w3 = if let Some(mq4_set) = hybrid_mq4_layers {
                        match trunk_expert_layer(&tensor.name) {
                            Some((layer, _)) => !mq4_set.contains(&layer),
                            None => false, // keep MTP experts in MQ4
                        }
                    } else {
                        w3_experts
                    };
                    let layer_is_w6 = if let Some(w6_set) = hybrid_w6_layers {
                        match trunk_expert_layer(&tensor.name) {
                            Some((layer, _)) => w6_set.contains(&layer),
                            None => false, // keep MTP experts in MQ4
                        }
                    } else {
                        w6_experts
                    };
                    let mapped_dtype = if !expected.is_mtp {
                        layer_map.and_then(|lm| {
                            trunk_expert_layer(&tensor.name).and_then(|(layer, _)| {
                                lm.get(&layer).map(|e| match kind {
                                    ExpertKind::GateUp => e.gate_up.dtype(kind),
                                    ExpertKind::Down => e.down.dtype(kind),
                                })
                            })
                        })
                    } else {
                        None
                    };
                    let dtype = if let Some(dt) = mapped_dtype {
                        dt
                    } else if kind == ExpertKind::Down && !expected.is_mtp && down_grid.is_some() {
                        match down_grid.unwrap() {
                            crate::cli::Qwen4ExpertGrid::W6 => DType::W6G128,
                            crate::cli::Qwen4ExpertGrid::W5 => DType::W5G128,
                            crate::cli::Qwen4ExpertGrid::W3 => DType::W3G128,
                            crate::cli::Qwen4ExpertGrid::W2 => DType::W2G128,
                            crate::cli::Qwen4ExpertGrid::Nl3 => DType::NL3G128,
                            crate::cli::Qwen4ExpertGrid::Nl4 => DType::NL4G128,
                            crate::cli::Qwen4ExpertGrid::Symmetric
                            | crate::cli::Qwen4ExpertGrid::Asymmetric
                            | crate::cli::Qwen4ExpertGrid::Hybrid
                            | crate::cli::Qwen4ExpertGrid::HybridW6 => dtype,
                        }
                    } else if nl3_experts {
                        match kind {
                            ExpertKind::GateUp => DType::NL3G256,
                            ExpertKind::Down => DType::NL3G128,
                        }
                    } else if nl4_experts {
                        match kind {
                            ExpertKind::GateUp => DType::NL4G256,
                            ExpertKind::Down => DType::NL4G128,
                        }
                    } else if layer_is_w6 {
                        match kind {
                            ExpertKind::GateUp => DType::W6G256,
                            ExpertKind::Down => DType::W6G128,
                        }
                    } else if w5_experts {
                        match kind {
                            ExpertKind::GateUp => DType::W5G256,
                            ExpertKind::Down => DType::W5G128,
                        }
                    } else if w2_experts {
                        match kind {
                            ExpertKind::GateUp => DType::W2G256,
                            ExpertKind::Down => DType::W2G128,
                        }
                    } else if layer_is_w3 {
                        match kind {
                            ExpertKind::GateUp => DType::W3G256,
                            ExpertKind::Down => DType::W3G128,
                        }
                    } else {
                        dtype
                    };
                    let (rows, k) = validate_expert_shape(&tensor, kind, &expected.shape)?;
                    geometry
                        .moe
                        .check_expert_shape(&tensor.name, kind, &tensor.shape)?;
                    let (quant_type, group_size) = matrix_quant_type(dtype)?;
                    let data_len = if matches!(dtype, DType::NL34G256 | DType::NL34G128) {
                        let mask = trunk_expert_layer(&tensor.name)
                            .and_then(|(layer, _)| layer_map.and_then(|lm| lm.get(&layer)))
                            .and_then(|e| e.hot_mask)
                            .ok_or_else(|| {
                                Qwen4Error::Invalid(format!(
                                    "{}: NL34 dtype requires a layer-map hot mask",
                                    tensor.name
                                ))
                            })?;
                        let experts_dim = tensor.shape[0];
                        let per_expert_rows = tensor.shape[1];
                        nl34_data_len(
                            experts_dim,
                            per_expert_rows,
                            k,
                            u64::from(group_size),
                            &mask,
                        )?
                    } else if matches!(dtype, DType::NL234G256 | DType::NL234G128) {
                        let lm_entry = trunk_expert_layer(&tensor.name)
                            .and_then(|(layer, _)| layer_map.and_then(|lm| lm.get(&layer)))
                            .ok_or_else(|| {
                                Qwen4Error::Invalid(format!(
                                    "{}: NL234 dtype requires a layer-map entry",
                                    tensor.name
                                ))
                            })?;
                        let hmask = lm_entry.hot_mask.ok_or_else(|| {
                            Qwen4Error::Invalid(format!(
                                "{}: NL234 dtype requires a hot mask",
                                tensor.name
                            ))
                        })?;
                        let cmask = lm_entry.cold_mask.ok_or_else(|| {
                            Qwen4Error::Invalid(format!(
                                "{}: NL234 dtype requires a cold mask",
                                tensor.name
                            ))
                        })?;
                        let experts_dim = tensor.shape[0];
                        let per_expert_rows = tensor.shape[1];
                        nl234_data_len(
                            experts_dim,
                            per_expert_rows,
                            k,
                            u64::from(group_size),
                            &hmask,
                            &cmask,
                        )?
                    } else {
                        quantized_data_len_for_dtype(dtype, rows, k)?
                    };
                    match kind {
                        ExpertKind::GateUp => {
                            gate_up_count += 1;
                            mtp_gate_up |= expected.is_mtp;
                        }
                        ExpertKind::Down => {
                            down_count += 1;
                            mtp_down |= expected.is_mtp;
                        }
                    }
                    let shape = shape_u32(&expected.shape, &tensor.name)?;
                    expert_entries += 1;
                    resident.push(PlannedEntry {
                        source: tensor,
                        name: String::new(),
                        quant_type,
                        shape,
                        group_size,
                        data_len,
                        kind: EntryKind::Quant(dtype),
                    });
                }
                ManifestRole::Matrix(dtype) => {
                    let (rows, k) = validate_matrix_shape(&tensor, &expected.shape)?;
                    let expected_len = quantized_data_len_for_dtype(dtype, rows, k)?;
                    let shape = shape_u32(&expected.shape, &tensor.name)?;
                    resident.push(PlannedEntry {
                        source: tensor,
                        name: String::new(),
                        quant_type: matrix_quant_type(dtype)?.0,
                        shape,
                        group_size: matrix_quant_type(dtype)?.1,
                        data_len: expected_len,
                        kind: EntryKind::Quant(dtype),
                    });
                }
                ManifestRole::Bf16 => {
                    let expected_len = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
                    let shape = shape_u32(&expected.shape, &tensor.name)?;
                    resident.push(PlannedEntry {
                        source: tensor,
                        name: String::new(),
                        quant_type: 16,
                        shape,
                        group_size: 0,
                        data_len: expected_len,
                        kind: EntryKind::Bf16,
                    });
                }
            }
            continue;
        }

        if let Some(expected) = inventory.aliases.get(&tensor.name) {
            if !seen_aliases.insert(tensor.name.clone()) {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 manifest alias record {}",
                    tensor.name
                )));
            }
            validate_manifest_source(&tensor, expected)?;
            // Tied records are logical aliases, not duplicate source records.
            continue;
        }

        if is_vision_tensor(&tensor.name) {
            // The Qwen4 text artifact intentionally omits only positively
            // identified vision records.
            continue;
        }

        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 source tensor {} is not declared by the manifest",
            tensor.name
        )));
    }

    let missing_metadata: Vec<_> = inventory
        .metadata
        .iter()
        .filter(|(name, _)| !seen_metadata.contains(*name))
        .map(|(name, _)| name.as_str())
        .collect();
    if !missing_metadata.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 source is missing manifest metadata records {missing_metadata:?}"
        )));
    }
    let missing_required: Vec<_> = inventory
        .required
        .keys()
        .filter(|name| !seen_required.contains(*name))
        .map(String::as_str)
        .collect();
    if !missing_required.is_empty() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 source is missing {} manifest records: {missing_required:?}",
            missing_required.len()
        )));
    }

    let multipliers = metadata_sources
        .get(&I64Role::Multipliers)
        .ok_or_else(|| {
            Qwen4Error::Invalid("missing Qwen4 layer_multipliers I64 tensor".to_string())
        })
        .and_then(|tensor| read_i64_array(tensor, 3))?;
    let vocab_sizes = metadata_sources
        .get(&I64Role::VocabSizes)
        .ok_or_else(|| {
            Qwen4Error::Invalid("missing Qwen4 ngram_heads_vocab_sizes I64 tensor".to_string())
        })
        .and_then(|tensor| read_i64_array(tensor, geometry.ple.head_count))?;
    let prefix_offsets = metadata_sources
        .get(&I64Role::Offsets)
        .ok_or_else(|| {
            Qwen4Error::Invalid("missing Qwen4 ngram_heads_offsets I64 tensor".to_string())
        })
        .and_then(|tensor| read_i64_array(tensor, geometry.ple.head_count))?;
    let _valid_rows =
        validate_ple_metadata(&multipliers, &vocab_sizes, &prefix_offsets, &geometry.ple)?;
    for role in [I64Role::Multipliers, I64Role::VocabSizes, I64Role::Offsets] {
        let source = metadata_sources
            .get(&role)
            .expect("manifest metadata role presence was validated")
            .clone();
        let shape = shape_u32(&source.shape, &source.name)?;
        let data_len = (checked_product(&source.shape, &source.name)?)
            .checked_mul(8)
            .ok_or_else(|| {
                Qwen4Error::Invalid(format!("{} I64 payload length overflows", source.name))
            })?;
        metadata_entries.push(PlannedEntry {
            name: source.name.clone(),
            source,
            quant_type: QWEN4_I64_QUANT_TYPE,
            shape,
            group_size: 0,
            data_len,
            kind: EntryKind::I64(role),
        });
    }

    let ple = &geometry.ple;
    if ple_sources.len() != ple.shard_count {
        let missing: Vec<usize> = (0..ple.shard_count)
            .filter(|index| !ple_sources.contains_key(index))
            .collect();
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 requires all {} manifest PLE shards; found {}, missing {:?}",
            ple.shard_count,
            ple_sources.len(),
            missing
        )));
    }
    let physical_rows = ple.physical_rows()?;
    // The source shards are BF16 rows; the artifact stores Q8F16 rows. Both
    // byte counts cover the same physical table, so each is checked against its
    // own row width rather than against each other.
    let source_ple_bytes = physical_rows
        .checked_mul(ple.row_width)
        .and_then(|elements| elements.checked_mul(2))
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 PLE source byte count overflows".to_string()))?;
    let external_ple_bytes = physical_rows
        .checked_mul(ple.encoded_row_bytes())
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 PLE payload byte count overflows".to_string()))?;
    let mapped_ple_bytes = ple_sources.values().try_fold(0u64, |sum, source| {
        sum.checked_add(source.data_len())
            .ok_or_else(|| Qwen4Error::Invalid("Qwen4 PLE source byte sum overflows".to_string()))
    })?;
    if mapped_ple_bytes != source_ple_bytes {
        return Err(Qwen4Error::Invalid(
            "Qwen4 PLE shard payload lengths do not sum to the BF16 physical table".to_string(),
        ));
    }
    if gate_up_count == 0 || down_count == 0 {
        return Err(Qwen4Error::Invalid(
            "Qwen4 input is missing routed gate/up or down experts".to_string(),
        ));
    }
    if !mtp_gate_up || !mtp_down {
        return Err(Qwen4Error::Invalid(
            "Qwen4 input is missing native MTP gate/up and down experts".to_string(),
        ));
    }
    if row_chunk == 0 {
        return Err(Qwen4Error::Invalid(
            "Qwen4 row chunk cannot be zero".to_string(),
        ));
    }

    for entry in &mut resident {
        entry.name = entry.source.name.clone();
    }
    resident.sort_by_key(|entry| {
        inventory
            .manifest_order
            .get(&entry.name)
            .copied()
            .unwrap_or(usize::MAX)
    });

    let ple_metadata = PleMetadata {
        multipliers,
        vocab_sizes,
        prefix_offsets,
    };
    let mut ple_entries = Vec::with_capacity(ple.shard_count);
    for index in 0..ple.shard_count {
        let source = ple_sources.remove(&index).expect("validated PLE index set");
        let shape = shape_u32(&source.shape, &source.name)?;
        ple_entries.push(PlannedEntry {
            name: source.name.clone(),
            source,
            quant_type: Q8F16_QUANT_TYPE,
            shape,
            group_size: Q8F16_BLOCK_SIZE as u32,
            data_len: ple
                .shard_rows
                .checked_mul(ple.encoded_row_bytes())
                .ok_or_else(|| {
                    Qwen4Error::Invalid("Qwen4 PLE entry length overflows".to_string())
                })?,
            kind: EntryKind::Ple,
        });
    }

    let resident_bytes = resident.iter().try_fold(0u64, |sum, entry| {
        sum.checked_add(entry.data_len)
            .ok_or_else(|| Qwen4Error::Invalid("Qwen4 resident byte count overflows".to_string()))
    })?;
    // A production artifact whose manifest declares no packed rank-2 matrix
    // would decode every trunk projection through the unpacked BF16 path.  That
    // is a recipe error rather than a variant, so it cannot be produced silently.
    if !resident
        .iter()
        .any(|entry| matches!(entry.kind, EntryKind::Quant(_)))
    {
        return Err(Qwen4Error::Invalid(
            "Qwen4 production plan packs no rank-2 matrix: the arch manifest declares \
             every trunk matrix BF16, which is the unpacked decode path"
                .to_string(),
        ));
    }
    let resident_entries = resident.len();
    let mut entries = ple_entries;
    entries.extend(resident);
    entries.extend(metadata_entries);
    Ok(EntryPlan {
        entries,
        ple_metadata: Some(ple_metadata),
        row_chunk,
        resident_entries,
        expert_entries,
        resident_bytes,
        external_ple_bytes,
        ple_shards: ple.shard_count,
        geometry: geometry.clone(),
    })
}

/// The trunk formats this plan actually wrote, read back from the plan rather
/// than restated: a hardcoded recipe can disagree with the artifact it
/// describes, and a redline preflight that reads it would then be blind.
fn plan_matrix_recipe(plan: &EntryPlan) -> Value {
    let mut formats = BTreeMap::<u8, (String, u64)>::new();
    for entry in &plan.entries {
        if !matches!(entry.kind, EntryKind::Quant(_)) {
            continue;
        }
        let format = match entry.quant_type {
            MQ4G256V2_QUANT_TYPE => "MQ4G256V2",
            MQ4G128V2_QUANT_TYPE => "MQ4G128V2",
            MQ6G256V2_QUANT_TYPE => "MQ6G256V2",
            MFP4G32E8SOA_QUANT_TYPE => "MFP4G32E8SOA",
            W3G256_QUANT_TYPE => "W3G256",
            W3G128_QUANT_TYPE => "W3G128",
            W6G256_QUANT_TYPE => "W6G256",
            W6G128_QUANT_TYPE => "W6G128",
            W5G256_QUANT_TYPE => "W5G256",
            W5G128_QUANT_TYPE => "W5G128",
            W2G256_QUANT_TYPE => "W2G256",
            W2G128_QUANT_TYPE => "W2G128",
            NL3G256_QUANT_TYPE => "NL3G256",
            NL3G128_QUANT_TYPE => "NL3G128",
            NL4G256_QUANT_TYPE => "NL4G256",
            NL4G128_QUANT_TYPE => "NL4G128",
            NL34G256_QUANT_TYPE => "NL34G256",
            NL34G128_QUANT_TYPE => "NL34G128",
            NL234G256_QUANT_TYPE => "NL234G256",
            NL234G128_QUANT_TYPE => "NL234G128",
            Q8F16_QUANT_TYPE => "Q8F16",
            _ => "unknown",
        };
        formats.insert(
            entry.quant_type,
            (format.to_string(), u64::from(entry.group_size)),
        );
    }
    let listed: Vec<Value> = formats
        .iter()
        .map(|(quant_type, (format, group_size))| {
            json!({"quant_type": quant_type, "format": format, "group_size": group_size})
        })
        .collect();
    json!({"trunk": listed})
}

fn build_metadata(
    config: Option<&Value>,
    plan: &EntryPlan,
    ple: &PleMetadata,
    tokenizer: Option<&TokenizerMetadata>,
) -> Result<String, Qwen4Error> {
    let moe = &plan.geometry.moe;
    let stage_desc = |qt: u8| -> (&'static str, u64) {
        match qt {
            W3G256_QUANT_TYPE => ("W3G256", W3G256_GROUP_SIZE),
            W3G128_QUANT_TYPE => ("W3G128", W3G128_GROUP_SIZE),
            W2G256_QUANT_TYPE => ("W2G256", W2G256_GROUP_SIZE),
            W2G128_QUANT_TYPE => ("W2G128", W2G128_GROUP_SIZE),
            NL3G256_QUANT_TYPE => ("NL3G256", NL3G256_GROUP_SIZE),
            NL3G128_QUANT_TYPE => ("NL3G128", NL3G128_GROUP_SIZE),
            NL4G256_QUANT_TYPE => ("NL4G256", NL4G256_GROUP_SIZE),
            NL4G128_QUANT_TYPE => ("NL4G128", NL4G128_GROUP_SIZE),
            NL34G256_QUANT_TYPE => ("NL34G256", NL34G256_GROUP_SIZE),
            NL34G128_QUANT_TYPE => ("NL34G128", NL34G128_GROUP_SIZE),
            NL234G256_QUANT_TYPE => ("NL234G256", NL234G256_GROUP_SIZE),
            NL234G128_QUANT_TYPE => ("NL234G128", NL234G128_GROUP_SIZE),
            W6G256_QUANT_TYPE => ("W6G256", W6G256_GROUP_SIZE),
            W6G128_QUANT_TYPE => ("W6G128", W6G128_GROUP_SIZE),
            W5G256_QUANT_TYPE => ("W5G256", W5G256_GROUP_SIZE),
            W5G128_QUANT_TYPE => ("W5G128", W5G128_GROUP_SIZE),
            MQ4G256V2_QUANT_TYPE => ("MQ4G256V2", MQ4G256V2_GROUP_SIZE),
            MQ4G128V2_QUANT_TYPE => ("MQ4G128V2", MQ4G128V2_GROUP_SIZE),
            _ => ("unknown", 0),
        }
    };
    let mut trunk_gu_qts = BTreeSet::new();
    let mut trunk_dn_qts = BTreeSet::new();
    let mut mtp_qts = BTreeSet::new();
    let mut w6_trunk_layers = BTreeSet::new();
    for e in &plan.entries {
        if !matches!(e.kind, EntryKind::Quant(_)) {
            continue;
        }
        if let Some((layer, matrix)) = trunk_expert_layer(&e.name) {
            match matrix {
                ExpertMatrix::GateUp => {
                    trunk_gu_qts.insert(e.quant_type);
                    if e.quant_type == W6G256_QUANT_TYPE {
                        w6_trunk_layers.insert(layer);
                    }
                }
                ExpertMatrix::Down => {
                    trunk_dn_qts.insert(e.quant_type);
                }
            }
        } else if e.name.starts_with("mtp.")
            && (e.name.ends_with(".experts.gate_up_proj") || e.name.ends_with(".experts.down_proj"))
        {
            mtp_qts.insert(e.quant_type);
        }
    }
    let stage_json = |qts: &BTreeSet<u8>, default_qt: u8, k: u64| -> Value {
        if qts.len() <= 1 {
            let qt = qts.iter().next().copied().unwrap_or(default_qt);
            let (fmt, gs) = stage_desc(qt);
            json!({"quant_type": qt, "format": fmt, "group_size": gs, "k": k})
        } else {
            let formats: Vec<Value> = qts
                .iter()
                .map(|&qt| {
                    let (fmt, gs) = stage_desc(qt);
                    json!({"quant_type": qt, "format": fmt, "group_size": gs})
                })
                .collect();
            json!({"format": "hybrid", "formats": formats, "k": k})
        }
    };
    let gate_up_meta = stage_json(&trunk_gu_qts, MQ4G256V2_QUANT_TYPE, moe.hidden);
    let down_meta = stage_json(&trunk_dn_qts, MQ4G128V2_QUANT_TYPE, moe.down_k);
    let mtp_matches_trunk = trunk_gu_qts.len() == 1
        && trunk_dn_qts.len() == 1
        && mtp_qts
            .iter()
            .all(|qt| trunk_gu_qts.contains(qt) || trunk_dn_qts.contains(qt));
    let mtp_experts_meta: Value = if mtp_matches_trunk {
        json!("same_as_trunk")
    } else {
        json!(mtp_qts
            .iter()
            .map(|&qt| stage_desc(qt).0)
            .collect::<Vec<_>>())
    };
    let mut recipe = json!({
        "version": 2,
        "stacked_experts": true,
        "routing": {"num_experts": moe.experts, "top_k": moe.top_k},
        "matrix": plan_matrix_recipe(plan),
        "gate_up": gate_up_meta,
        "down": down_meta,
        // The eight-bit classes: the token embedding and the language head,
        // which every MoE recipe in this tree holds at Q8F16 rather than at
        // a four-bit matrix tier.
        "eight_bit": ["embed_tokens.weight", "lm_head.weight"],
        // Parameters that keep source BF16 bytes; they are covered by
        // neither format above.
        "source_exact": [
            "hyper_connection",
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight"
        ],
        "mtp_experts": mtp_experts_meta
    });
    if trunk_gu_qts.len() > 1 && !w6_trunk_layers.is_empty() {
        recipe["hybrid_w6_layers"] = json!(w6_trunk_layers.into_iter().collect::<Vec<_>>());
    }
    let streaming = json!({
        "version": 1,
        "row_chunk": plan.row_chunk,
        "resident_entries": plan.resident_entries,
        "expert_entries": plan.expert_entries,
        "external_ple_entries": plan.ple_shards,
    });
    build_metadata_document(
        config,
        recipe,
        streaming,
        ple,
        &plan.geometry.ple,
        tokenizer,
    )
}

/// Shared HFQM metadata envelope.  `recipe` becomes `qwen4_recipe` and
/// `streaming` becomes `qwen4_streaming`; config, the PLE marker and the
/// tokenizer are identical across recipes.
fn build_metadata_document(
    config: Option<&Value>,
    recipe: Value,
    streaming: Value,
    ple: &PleMetadata,
    ple_geometry: &PleGeometry,
    tokenizer: Option<&TokenizerMetadata>,
) -> Result<String, Qwen4Error> {
    let _valid_rows = validate_ple_metadata(
        &ple.multipliers,
        &ple.vocab_sizes,
        &ple.prefix_offsets,
        ple_geometry,
    )?;
    let physical_rows = ple_geometry.physical_rows()?;

    let mut root = Map::new();
    root.insert("format".to_string(), Value::String("hfqm".to_string()));
    root.insert("format_version".to_string(), json!(1));
    root.insert("arch_id".to_string(), json!(QWEN4_ARCH_ID));
    root.insert(
        "model_type".to_string(),
        Value::String(source_model_type(config)),
    );
    root.insert(
        "config".to_string(),
        config
            .cloned()
            .unwrap_or_else(|| json!({"model_type": "qwen4_exp"})),
    );
    root.insert("qwen4_recipe".to_string(), recipe);
    root.insert(
        "qwen4_ple".to_string(),
        json!({
            "version": QWEN4_PLE_VERSION,
            "multipliers": ple.multipliers.clone(),
            "head_vocab_sizes": ple.vocab_sizes.clone(),
            "head_offsets": ple.prefix_offsets.clone(),
            "padded_rows": physical_rows,
        }),
    );
    root.insert("qwen4_streaming".to_string(), streaming);
    if let Some(tokenizer) = tokenizer {
        root.insert(
            "tokenizer".to_string(),
            Value::String(tokenizer.tokenizer.clone()),
        );
        if let Some(config) = &tokenizer.tokenizer_config {
            root.insert("tokenizer_config".to_string(), config.clone());
        }
        if let Some(config) = &tokenizer.generation_config {
            root.insert("generation_config".to_string(), config.clone());
        }
    }
    serde_json::to_string(&Value::Object(root))
        .map_err(|error| Qwen4Error::json("serialize Qwen4 metadata", error))
}

fn decode_bf16(raw: &[u8], values: &mut Vec<f32>) -> Result<(), Qwen4Error> {
    if raw.len() % 2 != 0 {
        return Err(Qwen4Error::Invalid(format!(
            "BF16 source chunk has odd byte length {}",
            raw.len()
        )));
    }
    values.clear();
    values.reserve(raw.len() / 2);
    for bytes in raw.chunks_exact(2) {
        values.push(bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])));
    }
    Ok(())
}

fn stream_raw_rows(
    tensor: &SourceTensor,
    row_width: u64,
    element_bytes: u64,
    row_chunk: usize,
    scratch: &mut ScratchTracker,
    writer: &mut dyn Write,
) -> Result<(), Qwen4Error> {
    let rows = if tensor.shape.len() <= 1 {
        1
    } else {
        tensor.shape[0]
    };
    let expected_elements = if tensor.shape.len() <= 1 {
        checked_product(&tensor.shape, &tensor.name)?
    } else {
        checked_product(&tensor.shape[1..], &tensor.name)?
    };
    if expected_elements != row_width {
        return Err(Qwen4Error::Invalid(format!(
            "{} row width {row_width} does not match shape {:?}",
            tensor.name, tensor.shape
        )));
    }
    let row_bytes = row_width
        .checked_mul(element_bytes)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} row bytes overflow", tensor.name)))?;
    let max_chunk_bytes = (row_chunk as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} chunk length overflows", tensor.name)))?;
    if max_chunk_bytes > MAX_CHUNK_BYTES {
        return Err(Qwen4Error::Invalid(format!(
            "{} logical-row chunk is {max_chunk_bytes} bytes, exceeds bounded {MAX_CHUNK_BYTES}-byte staging",
            tensor.name
        )));
    }
    let expected_len = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} payload length overflow", tensor.name)))?;
    if expected_len != tensor.data_len() {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {} bytes, expected {}",
            tensor.name,
            tensor.data_len(),
            expected_len
        )));
    }
    let mut raw = Vec::new();
    let mut row = 0u64;
    while row < rows {
        let count = (rows - row).min(row_chunk as u64);
        let bytes = count.checked_mul(row_bytes).ok_or_else(|| {
            Qwen4Error::Invalid(format!("{} chunk length overflows", tensor.name))
        })?;
        let bytes_usize = usize::try_from(bytes).map_err(|_| {
            Qwen4Error::Invalid(format!("{} chunk does not fit usize", tensor.name))
        })?;
        raw.resize(bytes_usize, 0);
        let offset = row
            .checked_mul(row_bytes)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{} row offset overflows", tensor.name)))?;
        tensor.read_range(offset, &mut raw)?;
        scratch.observe(raw.len(), 0, 0)?;
        writer
            .write_all(&raw)
            .map_err(|error| Qwen4Error::io(format!("write {}", tensor.name), error))?;
        row += count;
    }
    Ok(())
}

fn stream_quantized_rows(
    tensor: &SourceTensor,
    dtype: DType,
    rows: u64,
    k: u64,
    row_chunk: usize,
    expert_rows: Option<u64>,
    signs1_256: &[f32],
    signs2_256: &[f32],
    signs1_128: &[f32],
    signs2_128: &[f32],
    scratch: &mut ScratchTracker,
    writer: &mut dyn Write,
) -> Result<(), Qwen4Error> {
    let row_bytes = k
        .checked_mul(2)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} row bytes overflow", tensor.name)))?;
    let requested_rows = if let Some(expert_rows) = expert_rows {
        if expert_rows == 0 || rows % expert_rows != 0 {
            return Err(Qwen4Error::Invalid(format!(
                "{} expert rows {expert_rows} do not partition {rows} logical rows",
                tensor.name
            )));
        }
        let requested = row_chunk as u64;
        if requested < expert_rows {
            expert_rows
        } else {
            requested / expert_rows * expert_rows
        }
    } else {
        row_chunk as u64
    };
    let candidate_rows = requested_rows.min(rows);
    let bounded_rows = bounded_rows_for_scratch(dtype, k, candidate_rows)?;
    let rows_per_chunk = if let Some(expert_rows) = expert_rows {
        bounded_rows / expert_rows * expert_rows
    } else {
        bounded_rows
    };
    if rows_per_chunk == 0 {
        return Err(Qwen4Error::Invalid(format!(
            "{} cannot fit one logical row within bounded {MAX_CHUNK_BYTES}-byte scratch",
            tensor.name
        )));
    }
    let max_chunk_scratch = chunk_scratch_bytes(dtype, rows_per_chunk, k)?;
    if max_chunk_scratch > MAX_CHUNK_BYTES {
        return Err(Qwen4Error::Invalid(format!(
            "{} scratch high-water {max_chunk_scratch} exceeds bounded {MAX_CHUNK_BYTES} bytes",
            tensor.name
        )));
    }
    let expected_source = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| Qwen4Error::Invalid(format!("{} source length overflow", tensor.name)))?;
    if expected_source != tensor.data_len() {
        return Err(Qwen4Error::Invalid(format!(
            "{} has {} bytes, expected {}",
            tensor.name,
            tensor.data_len(),
            expected_source
        )));
    }
    let mut raw = Vec::new();
    let mut values = Vec::new();
    let mut row = 0u64;
    let k_usize = usize::try_from(k)
        .map_err(|_| Qwen4Error::Invalid(format!("{} K does not fit usize", tensor.name)))?;
    while row < rows {
        let count = (rows - row).min(rows_per_chunk);
        let bytes = count.checked_mul(row_bytes).ok_or_else(|| {
            Qwen4Error::Invalid(format!("{} chunk length overflows", tensor.name))
        })?;
        let bytes_usize = usize::try_from(bytes).map_err(|_| {
            Qwen4Error::Invalid(format!("{} chunk does not fit usize", tensor.name))
        })?;
        raw.resize(bytes_usize, 0);
        let offset = row
            .checked_mul(row_bytes)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{} row offset overflows", tensor.name)))?;
        tensor.read_range(offset, &mut raw)?;
        decode_bf16(&raw, &mut values)?;
        let count_usize = usize::try_from(count).map_err(|_| {
            Qwen4Error::Invalid(format!("{} row count does not fit usize", tensor.name))
        })?;
        let quantized = match dtype {
            DType::MQ4G256V2 => {
                quantize_mq4g256v2(&values, count_usize, k_usize, signs1_256, signs2_256)
            }
            DType::MQ4G128V2 => {
                quantize_mq4g128v2(&values, count_usize, k_usize, signs1_128, signs2_128)
                    .map_err(Qwen4Error::Invalid)?
            }
            DType::MQ6G256V2 => {
                let sym_mq6 = matches!(
                    hipfire_config::developer_var("HIPFIRE_QWEN4_TRUNK_TIER").as_deref(),
                    Ok("mq6sym")
                ) || matches!(
                    hipfire_config::developer_var("HIPFIRE_QWEN4_TRUNK_SYM").as_deref(),
                    Ok("1")
                );
                if sym_mq6 {
                    quantize_mq6g256v2_symmetric(
                        &values,
                        count_usize,
                        k_usize,
                        signs1_256,
                        signs2_256,
                    )
                } else {
                    quantize_mq6g256v2(&values, count_usize, k_usize, signs1_256, signs2_256)
                }
            }
            DType::Q8_0 => quantize_q8f16(&values),
            DType::MFP4G32E8SOA => {
                quantize_mfp4g32_e8_soa_2d(&values, count_usize, k_usize, signs1_256, signs2_256)
            }
            _ => {
                return Err(Qwen4Error::Invalid(format!(
                    "{} has unsupported Qwen4 quant dtype {dtype:?}",
                    tensor.name
                )));
            }
        };
        scratch.observe(
            raw.capacity(),
            values.capacity() * std::mem::size_of::<f32>(),
            quantized.len(),
        )?;
        writer
            .write_all(&quantized)
            .map_err(|error| Qwen4Error::io(format!("write {}", tensor.name), error))?;
        row += count;
    }
    Ok(())
}

/// [`stream_entry_with`] without expert calibration: the production encoders.
#[cfg_attr(not(any(test, feature = "qwen4-dev-profiles")), allow(dead_code))]
fn stream_entry(
    entry: &PlannedEntry,
    row_chunk: usize,
    signs1_256: &[f32],
    signs2_256: &[f32],
    signs1_128: &[f32],
    signs2_128: &[f32],
    scratch: &mut ScratchTracker,
    writer: &mut dyn Write,
) -> Result<(), Qwen4Error> {
    stream_entry_with(
        entry, row_chunk, signs1_256, signs2_256, signs1_128, signs2_128, None, scratch, writer,
    )
}

fn stream_entry_with(
    entry: &PlannedEntry,
    row_chunk: usize,
    signs1_256: &[f32],
    signs2_256: &[f32],
    signs1_128: &[f32],
    signs2_128: &[f32],
    calibration: Option<&mut ExpertCalibration<'_>>,
    scratch: &mut ScratchTracker,
    writer: &mut dyn Write,
) -> Result<(), Qwen4Error> {
    match entry.kind {
        EntryKind::Bf16 => {
            let row_width = if entry.source.shape.len() <= 1 {
                checked_product(&entry.source.shape, &entry.source.name)?
            } else {
                checked_product(&entry.source.shape[1..], &entry.source.name)?
            };
            stream_raw_rows(&entry.source, row_width, 2, row_chunk, scratch, writer)
        }
        EntryKind::Ple => {
            // External PLE shards are stored as Q8F16 rows: the source rows are
            // BF16 and the row width is a multiple of the Q8F16 block (checked
            // by `PleGeometry::new` at admission and again here), so each row
            // quantizes independently inside a chunk-wide pass.
            let &[rows, row_width] = entry.source.shape.as_slice() else {
                return Err(Qwen4Error::Invalid(format!(
                    "{} PLE shard must be a [rows, width] matrix, got {:?}",
                    entry.name, entry.source.shape
                )));
            };
            if row_width == 0 || row_width % Q8F16_BLOCK_SIZE != 0 {
                return Err(Qwen4Error::Invalid(format!(
                    "{} PLE row width {row_width} is not a multiple of the Q8F16 block {Q8F16_BLOCK_SIZE}",
                    entry.name
                )));
            }
            stream_quantized_rows(
                &entry.source,
                DType::Q8_0,
                rows,
                row_width,
                EXTERNAL_PLE_ROW_CHUNK,
                None,
                signs1_256,
                signs2_256,
                signs1_128,
                signs2_128,
                scratch,
                writer,
            )
        }
        EntryKind::I64(_) => {
            let row_width = if entry.source.shape.len() <= 1 {
                checked_product(&entry.source.shape, &entry.source.name)?
            } else {
                checked_product(&entry.source.shape[1..], &entry.source.name)?
            };
            stream_raw_rows(&entry.source, row_width, 8, row_chunk, scratch, writer)
        }
        EntryKind::Quant(dtype) => {
            // Rank-2 is a plain matrix; rank-3 is a routed expert block that the
            // format flattens into rows-by-K, keeping each expert's rows
            // contiguous — exactly the slicing the loader performs when it hands
            // each expert a byte view of the stacked tensor.
            let rank = entry.source.shape.len();
            if rank < 2 {
                return Err(Qwen4Error::Invalid(format!(
                    "{} {dtype:?} stream requires a matrix source shape, got {:?}",
                    entry.name, entry.source.shape
                )));
            }
            if let (Some(calibration), 3) = (calibration, rank) {
                return stream_calibrated_experts(
                    entry,
                    dtype,
                    calibration,
                    signs1_256,
                    signs2_256,
                    signs1_128,
                    signs2_128,
                    scratch,
                    writer,
                );
            }
            let rows = checked_product(&entry.source.shape[..rank - 1], &entry.name)?;
            let k = entry.source.shape[rank - 1];
            let expert_rows = (rank == 3).then(|| entry.source.shape[1]);
            stream_quantized_rows(
                &entry.source,
                dtype,
                rows,
                k,
                row_chunk,
                expert_rows,
                signs1_256,
                signs2_256,
                signs1_128,
                signs2_128,
                scratch,
                writer,
            )
        }
    }
}

// ─── Calibrated routed experts (`--qwen4-expert-codes`) ─────────────────────

fn open_expert_codes(path: Option<&Path>) -> Result<Option<ExpertCodeSet>, Qwen4Error> {
    path.map(|dir| ExpertCodeSet::open(dir).map_err(Qwen4Error::Invalid))
        .transpose()
}

/// The state of one `--qwen4-expert-codes` write: the record index, the counts
/// the plan promised (and put in the metadata), and the counts streamed so far.
#[derive(Debug)]
struct ExpertCalibration<'a> {
    /// `None`: `--qwen4-expert-grid symmetric` without records.
    set: Option<&'a ExpertCodeSet>,
    /// Separate W3 code set for `--qwen4-expert-grid hybrid`.
    w3_set: Option<&'a ExpertCodeSet>,
    /// Per-`(is_down, LayerGrid)` code sets for `--qwen4-grid-codes`.
    grid_sets: &'a BTreeMap<(bool, LayerGrid), ExpertCodeSet>,
    /// Per-layer coherent code-directory overrides from `--qwen4-layer-map`.
    layer_paths: &'a BTreeMap<usize, PathBuf>,
    /// Per-layer NL4 hot-expert code-directory overrides for `NL34`/`NL234` layers.
    layer_nl4_paths: &'a BTreeMap<usize, PathBuf>,
    /// Per-layer NL2 cold-expert code-directory overrides for `NL234` layers.
    layer_nl2_paths: &'a BTreeMap<usize, PathBuf>,
    /// Per-layer 256-bit hot-expert mask for `NL34`/`NL234` layers (`bit e == 1` => NL4).
    layer_hot_masks: &'a BTreeMap<usize, [u32; 8]>,
    /// Per-layer 256-bit cold-expert mask for `NL234` layers (`bit e == 1` => NL2).
    layer_cold_masks: &'a BTreeMap<usize, [u32; 8]>,
    layer_sets: &'a BTreeMap<PathBuf, ExpertCodeSet>,
    expected: ExpertCodesSummary,
    counted: ExpertCodesSummary,
}

impl ExpertCalibration<'_> {
    /// Fails when streaming produced other counts than the metadata recorded.
    fn finish(self) -> Result<ExpertCodesSummary, Qwen4Error> {
        if self.counted != self.expected {
            return Err(Qwen4Error::Invalid(format!(
                "expert-code write produced {:?} expert matrices but the plan recorded {:?}",
                self.counted, self.expected
            )));
        }
        Ok(self.counted)
    }
}

/// Check the records against the plan, count what each routed-expert matrix
/// will be written from, and stamp the calibration provenance into the metadata.
///
/// The records must describe the planned experts exactly: a layer receipt whose
/// expert count or matrix shape differs from the checkpoint's, a layer the
/// checkpoint does not have, and a routed-expert tier other than the production
/// qt44 gate/up and qt53 down are all refused rather than skipped.
fn plan_expert_calibration<'a>(
    set: Option<&'a ExpertCodeSet>,
    w3_set: Option<&'a ExpertCodeSet>,
    grid_sets: &'a BTreeMap<(bool, LayerGrid), ExpertCodeSet>,
    layer_paths: &'a BTreeMap<usize, PathBuf>,
    layer_nl4_paths: &'a BTreeMap<usize, PathBuf>,
    layer_nl2_paths: &'a BTreeMap<usize, PathBuf>,
    layer_hot_masks: &'a BTreeMap<usize, [u32; 8]>,
    layer_cold_masks: &'a BTreeMap<usize, [u32; 8]>,
    layer_sets: &'a BTreeMap<PathBuf, ExpertCodeSet>,
    symmetric_rtn: bool,
    entries: &[PlannedEntry],
    metadata_json: String,
) -> Result<(String, Option<ExpertCalibration<'a>>), Qwen4Error> {
    if set.is_none()
        && w3_set.is_none()
        && grid_sets.is_empty()
        && layer_paths.is_empty()
        && layer_nl4_paths.is_empty()
        && layer_nl2_paths.is_empty()
        && layer_hot_masks.is_empty()
        && layer_cold_masks.is_empty()
        && !symmetric_rtn
    {
        return Ok((metadata_json, None));
    }
    let mut expected = ExpertCodesSummary::default();
    let mut planned_layers = BTreeSet::new();
    // Track selected `(layer -> (experts, gate_up_set, down_set))` to verify AWQ fold
    // compatibility across `(gate_up, down)` and compute exact selected-record provenance.
    let mut layer_pair_sets: BTreeMap<
        usize,
        (usize, Option<&'a ExpertCodeSet>, Option<&'a ExpertCodeSet>),
    > = BTreeMap::new();
    let mut selected_hash_lines: Vec<String> = Vec::new();
    let mut selected_unique_records: BTreeMap<
        (usize, usize, String),
        crate::qwen4_expert_codes::RecordStatus,
    > = BTreeMap::new();
    let has_mq4_trunk = entries.iter().any(|e| {
        trunk_expert_layer(&e.name).is_some()
            && matches!(
                e.kind,
                EntryKind::Quant(DType::MQ4G256V2 | DType::MQ4G128V2)
            )
    });
    for entry in entries {
        let EntryKind::Quant(dtype) = entry.kind else {
            continue;
        };
        let shape = entry.source.shape.as_slice();
        let (Some(matrix), &[experts, rows, k]) = (
            if entry.name.ends_with(".experts.gate_up_proj") {
                Some(ExpertMatrix::GateUp)
            } else if entry.name.ends_with(".experts.down_proj") {
                Some(ExpertMatrix::Down)
            } else {
                None
            },
            shape,
        ) else {
            continue;
        };
        let production_ok = match matrix {
            ExpertMatrix::GateUp => {
                matches!(
                    dtype,
                    DType::MQ4G256V2
                        | DType::W2G256
                        | DType::W3G256
                        | DType::W5G256
                        | DType::W6G256
                        | DType::NL3G256
                        | DType::NL4G256
                        | DType::NL34G256
                        | DType::NL234G256
                )
            }
            ExpertMatrix::Down => {
                matches!(
                    dtype,
                    DType::MQ4G128V2
                        | DType::W2G128
                        | DType::W3G128
                        | DType::W5G128
                        | DType::W6G128
                        | DType::NL3G128
                        | DType::NL4G128
                        | DType::NL34G128
                        | DType::NL234G128
                )
            }
        };
        if !production_ok {
            return Err(Qwen4Error::Invalid(format!(
                "{} is planned as {dtype:?}; --qwen4-expert-codes packs MQ4/W2/W3/W5/W6/NL3/NL4/NL34/NL234 routed experts",
                entry.name
            )));
        }
        if matches!(
            dtype,
            DType::NL34G256 | DType::NL34G128 | DType::NL234G256 | DType::NL234G128
        ) {
            let is_234 = matches!(dtype, DType::NL234G256 | DType::NL234G128);
            let Some((layer, _)) = trunk_expert_layer(&entry.name) else {
                return Err(Qwen4Error::Invalid(format!(
                    "{}: NL34/NL234 is only supported on trunk routed experts",
                    entry.name
                )));
            };
            let mask = layer_hot_masks.get(&layer).ok_or_else(|| {
                Qwen4Error::Invalid(format!(
                    "{}: NL34/NL234 layer {layer} missing hot mask",
                    entry.name
                ))
            })?;
            let zero_mask = [0u32; 8];
            let cold_mask = if is_234 {
                layer_cold_masks.get(&layer).ok_or_else(|| {
                    Qwen4Error::Invalid(format!(
                        "{}: NL234 layer {layer} missing cold mask",
                        entry.name
                    ))
                })?
            } else {
                &zero_mask
            };
            let check_nl34_side = |opt_set: Option<&'a ExpertCodeSet>,
                                   want_codec: crate::qwen4_expert_codes::MatrixCodec|
             -> Result<
                Option<&'a crate::qwen4_expert_codes::LayerCodes>,
                Qwen4Error,
            > {
                let Some(s) = opt_set else { return Ok(None) };
                let Some(codes) = s.layer(layer) else {
                    return Ok(None);
                };
                let dims = match matrix {
                    ExpertMatrix::GateUp => codes.gate_up,
                    ExpertMatrix::Down => codes.down,
                };
                if codes.experts as u64 != experts || (dims.0 as u64, dims.1 as u64) != (rows, k) {
                    return Err(Qwen4Error::Invalid(format!(
                        "NL34/NL234 {} records of layer {layer} describe {} experts of {}x{}, expected {experts}x{rows}x{k}",
                        want_codec.name(), codes.experts, dims.0, dims.1
                    )));
                }
                if let Some(c) = s
                    .layer_matrix_codec(layer, matrix)
                    .map_err(Qwen4Error::Invalid)?
                {
                    if c != want_codec {
                        return Err(Qwen4Error::Invalid(format!(
                            "{}: NL34/NL234 expected {} records for layer {layer}, got {}",
                            entry.name,
                            want_codec.name(),
                            c.name()
                        )));
                    }
                }
                Ok(Some(codes))
            };
            let nl3_set = layer_paths.get(&layer).and_then(|p| layer_sets.get(p));
            let nl4_set = layer_nl4_paths.get(&layer).and_then(|p| layer_sets.get(p));
            let nl2_set = if is_234 {
                layer_nl2_paths.get(&layer).and_then(|p| layer_sets.get(p))
            } else {
                None
            };
            let nl3_codes = check_nl34_side(nl3_set, crate::qwen4_expert_codes::MatrixCodec::Nl3)?;
            let nl4_codes = check_nl34_side(nl4_set, crate::qwen4_expert_codes::MatrixCodec::Nl4)?;
            let nl2_codes = check_nl34_side(nl2_set, crate::qwen4_expert_codes::MatrixCodec::Nl2)?;
            if nl3_codes.is_some() || nl4_codes.is_some() || nl2_codes.is_some() {
                planned_layers.insert(layer);
            }
            for e in 0..experts as usize {
                let codes = if nl34_is_hot(mask, e) {
                    nl4_codes
                } else if nl34_is_hot(cold_mask, e) {
                    nl2_codes
                } else {
                    nl3_codes
                };
                match codes.and_then(|c| c.expert_status(e)) {
                    Some(RecordStatus::Measured) => expected.measured_matrices += 1,
                    Some(RecordStatus::RtnFallback) => expected.rtn_fallback_matrices += 1,
                    None => expected.no_record_matrices += 1,
                }
            }
            continue;
        }
        let expected_codec = match dtype {
            DType::MQ4G256V2 | DType::MQ4G128V2 => crate::qwen4_expert_codes::MatrixCodec::Mq4,
            DType::W2G256 | DType::W2G128 => crate::qwen4_expert_codes::MatrixCodec::W2,
            DType::W3G256 | DType::W3G128 => crate::qwen4_expert_codes::MatrixCodec::W3,
            DType::W5G256 | DType::W5G128 => crate::qwen4_expert_codes::MatrixCodec::W5,
            DType::W6G256 | DType::W6G128 => crate::qwen4_expert_codes::MatrixCodec::W6,
            DType::NL3G256 | DType::NL3G128 => crate::qwen4_expert_codes::MatrixCodec::Nl3,
            DType::NL4G256 | DType::NL4G128 => crate::qwen4_expert_codes::MatrixCodec::Nl4,
            _ => unreachable!("validated above"),
        };
        let trunk_layer = trunk_expert_layer(&entry.name).map(|(l, _)| l);
        let resolved: Option<(
            usize,
            &'a ExpertCodeSet,
            &'a crate::qwen4_expert_codes::LayerCodes,
        )> = match trunk_layer {
            Some(layer) => {
                let bound_layer_path = layer_paths.get(&layer);
                let from_override = if let Some(bound_path) = bound_layer_path {
                    let Some(s) = layer_sets.get(bound_path) else {
                        return Err(Qwen4Error::Invalid(format!(
                            "{} (layer {layer}) is explicitly bound to code dir '{}' in \
                             --qwen4-layer-map, but that directory was not loaded",
                            entry.name,
                            bound_path.display()
                        )));
                    };
                    if s.layer(layer).is_none() {
                        return Err(Qwen4Error::Invalid(format!(
                            "{} (layer {layer}) is explicitly bound to code dir '{}' in \
                             --qwen4-layer-map, but that directory has no receipt for layer {layer}",
                            entry.name,
                            bound_path.display()
                        )));
                    }
                    Some(s)
                } else {
                    LayerGrid::from_dtype(dtype)
                        .and_then(|k| grid_sets.get(&k))
                        .or_else(|| {
                            if matches!(dtype, DType::W3G256 | DType::W3G128) {
                                w3_set
                            } else {
                                None
                            }
                        })
                };
                let active_set = from_override.or(set);
                if let Some(s) = active_set {
                    if let Some(codes) = s.layer(layer) {
                        let rec_codec = s
                            .layer_matrix_codec(layer, matrix)
                            .map_err(Qwen4Error::Invalid)?;
                        match rec_codec {
                            Some(c) if c == expected_codec => Some((layer, s, codes)),
                            Some(crate::qwen4_expert_codes::MatrixCodec::Mq4)
                                if from_override.is_none()
                                    && expected_codec
                                        != crate::qwen4_expert_codes::MatrixCodec::Mq4
                                    && has_mq4_trunk =>
                            {
                                // Hybrid pack with a default MQ4 code dir: non-MQ4 layers use RTN.
                                None
                            }
                            Some(c) => {
                                return Err(Qwen4Error::Invalid(format!(
                                    "{} expects {} expert records ({dtype:?}), \
                                     but layer {layer} records are {}",
                                    entry.name,
                                    expected_codec.name(),
                                    c.name()
                                )));
                            }
                            None => Some((layer, s, codes)),
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            None => None,
        };
        if let Some(l) = trunk_layer {
            let slot = layer_pair_sets
                .entry(l)
                .or_insert((experts as usize, None, None));
            let picked = resolved.map(|(_, s, _)| s);
            match matrix {
                ExpertMatrix::GateUp => slot.1 = picked,
                ExpertMatrix::Down => slot.2 = picked,
            }
        }
        match resolved {
            Some((layer, _, codes)) => {
                let dims = match matrix {
                    ExpertMatrix::GateUp => codes.gate_up,
                    ExpertMatrix::Down => codes.down,
                };
                if codes.experts as u64 != experts || (dims.0 as u64, dims.1 as u64) != (rows, k) {
                    return Err(Qwen4Error::Invalid(format!(
                        "expert records of layer {layer} describe {} experts of {}x{}, but {} \
                         is {experts} experts of {rows}x{k}",
                        codes.experts, dims.0, dims.1, entry.name
                    )));
                }
                planned_layers.insert(layer);
                let (measured, rtn) = codes.status_counts();
                expected.measured_matrices += measured;
                expected.rtn_fallback_matrices += rtn;
                expected.no_record_matrices += experts as usize - codes.record_count();
                let mtag = match matrix {
                    ExpertMatrix::GateUp => "gate_up",
                    ExpertMatrix::Down => "down",
                };
                for (exp, status, digest) in codes.record_entries() {
                    selected_hash_lines.push(format!("L{layer:02}.{mtag}.E{exp:03}\t{digest}\n"));
                    selected_unique_records
                        .entry((layer, exp, digest.to_string()))
                        .or_insert(status);
                }
            }
            None => expected.no_record_matrices += experts as usize,
        }
    }
    // Blocker 1: refuse mixing two AWQ folds within one expert (`gate_up` and `down` must come
    // from the same record or from two records with identical `alpha` and `gate_up` codes; never
    // combine a folded record on one matrix with uncalibrated RTN fallback on the other).
    for (layer, (n_experts, gu_opt, dn_opt)) in &layer_pair_sets {
        match (gu_opt, dn_opt) {
            (Some(gu), Some(dn)) if std::ptr::eq(*gu, *dn) => {}
            (Some(gu), Some(dn)) => {
                for e in 0..*n_experts {
                    let g = gu.load(*layer, e).map_err(Qwen4Error::Invalid)?;
                    let d = dn.load(*layer, e).map_err(Qwen4Error::Invalid)?;
                    match (g, d) {
                        (None, None) => {}
                        (Some(_), None) | (None, Some(_)) => {
                            return Err(Qwen4Error::Invalid(format!(
                                "layer {layer} expert {e}: gate_up and down come from different \
                                 code sets and only one has a record (mixing an AWQ-folded record \
                                 with RTN fallback corrupts expert weights)"
                            )));
                        }
                        (Some(gr), Some(dr)) => {
                            if gr.alpha.to_bits() != dr.alpha.to_bits() || gr.gate_up != dr.gate_up
                            {
                                return Err(Qwen4Error::Invalid(format!(
                                    "layer {layer} expert {e}: gate_up and down come from \
                                     different AWQ folds (alpha {} vs {}, gate_up codes equal={}); \
                                     solve down with --reuse-gate-up or bind both matrices to the \
                                     same code set",
                                    gr.alpha,
                                    dr.alpha,
                                    gr.gate_up == dr.gate_up
                                )));
                            }
                        }
                    }
                }
            }
            (Some(present), None) | (None, Some(present)) => {
                if present
                    .layer(*layer)
                    .is_some_and(|codes| codes.record_count() > 0)
                {
                    return Err(Qwen4Error::Invalid(format!(
                        "layer {layer}: only one of gate_up / down resolved to calibrated expert \
                         records while the other fell back to RTN (would mix an AWQ fold with \
                         unfolded RTN weights)"
                    )));
                }
            }
            (None, None) => {}
        }
    }
    let has_non_mq4 = entries.iter().any(|e| {
        matches!(
            e.kind,
            EntryKind::Quant(
                DType::W6G256
                    | DType::W6G128
                    | DType::W5G256
                    | DType::W5G128
                    | DType::W3G256
                    | DType::W3G128
                    | DType::W2G256
                    | DType::W2G128
            )
        )
    });
    if w3_set.is_none() && grid_sets.is_empty() && layer_paths.is_empty() && !has_non_mq4 {
        if let Some((layer, _)) = set
            .into_iter()
            .flat_map(|set| set.layers())
            .find(|(layer, _)| !planned_layers.contains(layer))
        {
            return Err(Qwen4Error::Invalid(format!(
                "expert records name layer {layer}, whose routed experts this checkpoint does not have"
            )));
        }
    }
    let mut metadata: Value = serde_json::from_str(&metadata_json).map_err(|error| {
        Qwen4Error::json("reparse Qwen4 metadata for the expert calibration", error)
    })?;
    let provenance = if w3_set.is_none() && grid_sets.is_empty() && layer_sets.is_empty() {
        match set {
            Some(set) => json!({
                "calibration": EXPERT_CALIBRATION,
                "grid": "symmetric",
                "record_set_sha256": set.record_set_sha256(),
                "records": set.total_records(),
                "measured_records": set.measured_records(),
                "rtn_fallback_records": set.rtn_fallback_records(),
                "layers": set.layers().map(|(layer, _)| layer).collect::<Vec<_>>(),
                "expert_matrices_from_records": expected.from_records(),
                "expert_matrices_without_record": expected.no_record_matrices,
            }),
            None => json!({
                "calibration": EXPERT_RTN_SYM_CALIBRATION,
                "grid": "symmetric",
                "records": 0,
                "expert_matrices_without_record": expected.no_record_matrices,
            }),
        }
    } else {
        // Content-addressed provenance over the exact selected `(layer, matrix, expert, digest)`
        // records (no path names, no unselected layers, no duplicate counting of bare `w5=DIR`).
        selected_hash_lines.sort();
        let combined_sha =
            crate::qwen4_expert_codes::sha256_hex(selected_hash_lines.concat().as_bytes());
        let total_records = selected_unique_records.len();
        let measured_records = selected_unique_records
            .values()
            .filter(|&&s| s == crate::qwen4_expert_codes::RecordStatus::Measured)
            .count();
        let rtn_fallback_records = total_records - measured_records;
        let selected_layers: Vec<usize> = planned_layers.iter().copied().collect();
        json!({
            "calibration": if expected.from_records() > 0 { EXPERT_CALIBRATION } else { EXPERT_RTN_SYM_CALIBRATION },
            "grid": "symmetric",
            "record_set_sha256": combined_sha,
            "records": total_records,
            "measured_records": measured_records,
            "rtn_fallback_records": rtn_fallback_records,
            "layers": selected_layers,
            "planned_layers": planned_layers.into_iter().collect::<Vec<_>>(),
            "expert_matrices_from_records": expected.from_records(),
            "expert_matrices_without_record": expected.no_record_matrices,
        })
    };
    metadata
        .as_object_mut()
        .ok_or_else(|| Qwen4Error::Invalid("Qwen4 metadata is not an object".to_string()))?
        .insert(EXPERT_CALIBRATION_KEY.to_string(), provenance);
    let metadata_json = serde_json::to_string(&metadata).map_err(|error| {
        Qwen4Error::json(
            "serialize Qwen4 metadata with the expert calibration",
            error,
        )
    })?;
    Ok((
        metadata_json,
        Some(ExpertCalibration {
            set,
            w3_set,
            grid_sets,
            layer_paths,
            layer_nl4_paths,
            layer_nl2_paths,
            layer_hot_masks,
            layer_cold_masks,
            layer_sets,
            expected,
            counted: ExpertCodesSummary::default(),
        }),
    ))
}

/// One rank-3 routed-expert block, expert by expert: an expert with a record is
/// packed from it (no rounding happens here), any other is encoded by the
/// symmetric RTN encoder from its BF16 source rows.
fn stream_calibrated_experts(
    entry: &PlannedEntry,
    dtype: DType,
    calibration: &mut ExpertCalibration<'_>,
    signs1_256: &[f32],
    signs2_256: &[f32],
    signs1_128: &[f32],
    signs2_128: &[f32],
    scratch: &mut ScratchTracker,
    writer: &mut dyn Write,
) -> Result<(), Qwen4Error> {
    let &[experts, rows, k] = entry.source.shape.as_slice() else {
        return Err(Qwen4Error::Invalid(format!(
            "{} is not a [experts, rows, K] block",
            entry.name
        )));
    };
    let invalid = |message: String| Qwen4Error::Invalid(format!("{}: {message}", entry.name));
    if matches!(
        dtype,
        DType::NL34G256 | DType::NL34G128 | DType::NL234G256 | DType::NL234G128
    ) {
        let is_234 = matches!(dtype, DType::NL234G256 | DType::NL234G128);
        let matrix = if matches!(dtype, DType::NL34G256 | DType::NL234G256) {
            ExpertMatrix::GateUp
        } else {
            ExpertMatrix::Down
        };
        let layer = trunk_expert_layer(&entry.name)
            .map(|(l, _)| l)
            .ok_or_else(|| invalid("NL34/NL234 requires trunk expert tensor".to_string()))?;
        let mask = *calibration
            .layer_hot_masks
            .get(&layer)
            .ok_or_else(|| invalid(format!("NL34/NL234 layer {layer} missing hot mask")))?;
        let cold_mask = if is_234 {
            *calibration
                .layer_cold_masks
                .get(&layer)
                .ok_or_else(|| invalid(format!("NL234 layer {layer} missing cold mask")))?
        } else {
            [0u32; 8]
        };
        let nl3_set = calibration
            .layer_paths
            .get(&layer)
            .and_then(|p| calibration.layer_sets.get(p));
        let nl4_set = calibration
            .layer_nl4_paths
            .get(&layer)
            .and_then(|p| calibration.layer_sets.get(p));
        let nl2_set = if is_234 {
            calibration
                .layer_nl2_paths
                .get(&layer)
                .and_then(|p| calibration.layer_sets.get(p))
        } else {
            None
        };
        let nl2_len = rows * (k / 128) * NL2G128_GROUP_BYTES;
        let nl3_len = quantized_data_len_for_dtype(
            if matrix == ExpertMatrix::GateUp {
                DType::NL3G256
            } else {
                DType::NL3G128
            },
            rows,
            k,
        )?;
        let nl4_len = quantized_data_len_for_dtype(
            if matrix == ExpertMatrix::GateUp {
                DType::NL4G256
            } else {
                DType::NL4G128
            },
            rows,
            k,
        )?;
        let expert_values = checked_product(&[rows, k], &entry.name)?;
        let expert_bytes = expert_values
            .checked_mul(2)
            .ok_or_else(|| invalid("expert byte count overflows".to_string()))?;
        let (rows_usize, k_usize) = (rows as usize, k as usize);
        let mut hdr = [0u8; NL34_HEADER_BYTES as usize];
        for w in 0..8 {
            hdr[4 * w..4 * w + 4].copy_from_slice(&mask[w].to_le_bytes());
        }
        if is_234 {
            for w in 0..8 {
                hdr[32 + 4 * w..32 + 4 * w + 4].copy_from_slice(&cold_mask[w].to_le_bytes());
            }
        }
        writer
            .write_all(&hdr)
            .map_err(|error| Qwen4Error::io(format!("write {} header", entry.name), error))?;
        let mut raw = Vec::new();
        let mut values = Vec::new();
        for expert in 0..experts {
            let is_hot = nl34_is_hot(&mask, expert as usize);
            let is_cold = is_234 && nl34_is_hot(&cold_mask, expert as usize);
            let (active_set, want_len, tier_tag) = if is_hot {
                (nl4_set, nl4_len, 1u8)
            } else if is_cold {
                (nl2_set, nl2_len, 2u8)
            } else {
                (nl3_set, nl3_len, 0u8)
            };
            let record = match active_set {
                Some(s) if s.layer(layer).is_some() => s
                    .load(layer, expert as usize)
                    .map_err(Qwen4Error::Invalid)?,
                _ => None,
            };
            let packed = match record {
                Some(record) => {
                    let solved = match matrix {
                        ExpertMatrix::GateUp => &record.gate_up,
                        ExpertMatrix::Down => &record.down,
                    };
                    if (solved.rows, solved.k) != (rows_usize, k_usize) {
                        return Err(invalid(format!(
                            "expert {expert} record is {}x{}, expected {rows}x{k}",
                            solved.rows, solved.k
                        )));
                    }
                    match record.status {
                        RecordStatus::Measured => calibration.counted.measured_matrices += 1,
                        RecordStatus::RtnFallback => calibration.counted.rtn_fallback_matrices += 1,
                    }
                    match tier_tag {
                        1 => solved.pack_nl4(),
                        2 => solved.pack_nl2(),
                        _ => solved.pack_nl3(),
                    }
                    .map_err(|error| {
                        invalid(format!("expert {expert} NL34/NL234 record: {error}"))
                    })?
                }
                None => {
                    raw.resize(expert_bytes as usize, 0);
                    entry.source.read_range(expert * expert_bytes, &mut raw)?;
                    decode_bf16(&raw, &mut values)?;
                    calibration.counted.no_record_matrices += 1;
                    match matrix {
                        ExpertMatrix::GateUp => {
                            for block in values.chunks_exact_mut(256) {
                                crate::quant_fwht::cpu_fwht_256(block, signs1_256, signs2_256);
                            }
                        }
                        ExpertMatrix::Down => {
                            for block in values.chunks_exact_mut(128) {
                                crate::quant_fwht::cpu_fwht_128(block, signs1_128, signs2_128);
                            }
                        }
                    }
                    match tier_tag {
                        1 => {
                            let (scales, subs, codes) = crate::qwen4_gptq3::nl_grid_fit_pub(
                                &values, rows_usize, k_usize, 4,
                            );
                            crate::qwen4_expert_codes::MatrixCodes::from_codes_nl4(
                                rows_usize, k_usize, scales, &subs, &codes,
                            )
                            .and_then(|m| m.pack_nl4())
                            .map_err(|error| invalid(format!("expert {expert} NL4 RTN: {error}")))?
                        }
                        2 => {
                            let (scales, subs, codes) = crate::qwen4_gptq3::nl_grid_fit_pub(
                                &values, rows_usize, k_usize, 2,
                            );
                            crate::qwen4_expert_codes::MatrixCodes::from_codes_nl2(
                                rows_usize, k_usize, scales, &subs, &codes,
                            )
                            .and_then(|m| m.pack_nl2())
                            .map_err(|error| invalid(format!("expert {expert} NL2 RTN: {error}")))?
                        }
                        _ => {
                            let (scales, subs, codes) = crate::qwen4_gptq3::nl_grid_fit_pub(
                                &values, rows_usize, k_usize, 3,
                            );
                            crate::qwen4_expert_codes::MatrixCodes::from_codes_nl3(
                                rows_usize, k_usize, scales, &subs, &codes,
                            )
                            .and_then(|m| m.pack_nl3())
                            .map_err(|error| invalid(format!("expert {expert} NL3 RTN: {error}")))?
                        }
                    }
                }
            };
            if packed.len() as u64 != want_len {
                return Err(invalid(format!(
                    "NL34/NL234 expert {expert} (tier={tier_tag}) packed to {} bytes, expected {want_len}",
                    packed.len()
                )));
            }
            scratch.observe(
                raw.capacity(),
                values.capacity() * std::mem::size_of::<f32>(),
                packed.len(),
            )?;
            writer
                .write_all(&packed)
                .map_err(|error| Qwen4Error::io(format!("write {}", entry.name), error))?;
        }
        return Ok(());
    }
    let (matrix, is_w2, is_w3, is_w6, is_w5, is_nl3, is_nl4) = match dtype {
        DType::MQ4G256V2 => (
            ExpertMatrix::GateUp,
            false,
            false,
            false,
            false,
            false,
            false,
        ),
        DType::MQ4G128V2 => (ExpertMatrix::Down, false, false, false, false, false, false),
        DType::W2G256 => (
            ExpertMatrix::GateUp,
            true,
            false,
            false,
            false,
            false,
            false,
        ),
        DType::W2G128 => (ExpertMatrix::Down, true, false, false, false, false, false),
        DType::W3G256 => (
            ExpertMatrix::GateUp,
            false,
            true,
            false,
            false,
            false,
            false,
        ),
        DType::W3G128 => (ExpertMatrix::Down, false, true, false, false, false, false),
        DType::W6G256 => (
            ExpertMatrix::GateUp,
            false,
            false,
            true,
            false,
            false,
            false,
        ),
        DType::W6G128 => (ExpertMatrix::Down, false, false, true, false, false, false),
        DType::W5G256 => (
            ExpertMatrix::GateUp,
            false,
            false,
            false,
            true,
            false,
            false,
        ),
        DType::W5G128 => (ExpertMatrix::Down, false, false, false, true, false, false),
        DType::NL3G256 => (
            ExpertMatrix::GateUp,
            false,
            false,
            false,
            false,
            true,
            false,
        ),
        DType::NL3G128 => (ExpertMatrix::Down, false, false, false, false, true, false),
        DType::NL4G256 => (
            ExpertMatrix::GateUp,
            false,
            false,
            false,
            false,
            false,
            true,
        ),
        DType::NL4G128 => (ExpertMatrix::Down, false, false, false, false, false, true),
        other => {
            return Err(invalid(format!(
                "{other:?} routed experts cannot be written from expert records"
            )))
        }
    };
    let layer = trunk_expert_layer(&entry.name).map(|(layer, _)| layer);
    let packed_len = quantized_data_len_for_dtype(dtype, rows, k)?;
    let expert_values = checked_product(&[rows, k], &entry.name)?;
    let expert_bytes = expert_values
        .checked_mul(2)
        .ok_or_else(|| invalid("expert byte count overflows".to_string()))?;
    let (rows_usize, k_usize) = (rows as usize, k as usize);
    let mut raw = Vec::new();
    let mut values = Vec::new();
    let active_set = layer
        .and_then(|l| calibration.layer_paths.get(&l))
        .and_then(|p| calibration.layer_sets.get(p))
        .or_else(|| LayerGrid::from_dtype(dtype).and_then(|k| calibration.grid_sets.get(&k)))
        .or_else(|| {
            if is_w3 {
                calibration.w3_set.or(calibration.set)
            } else {
                calibration.set
            }
        });
    let expected_codec = if is_nl3 {
        crate::qwen4_expert_codes::MatrixCodec::Nl3
    } else if is_nl4 {
        crate::qwen4_expert_codes::MatrixCodec::Nl4
    } else if is_w6 {
        crate::qwen4_expert_codes::MatrixCodec::W6
    } else if is_w5 {
        crate::qwen4_expert_codes::MatrixCodec::W5
    } else if is_w3 {
        crate::qwen4_expert_codes::MatrixCodec::W3
    } else if is_w2 {
        crate::qwen4_expert_codes::MatrixCodec::W2
    } else {
        crate::qwen4_expert_codes::MatrixCodec::Mq4
    };
    let layer_codec = match (layer, active_set) {
        (Some(l), Some(s)) => s
            .layer_matrix_codec(l, matrix)
            .map_err(Qwen4Error::Invalid)?,
        _ => None,
    };
    let layer_has_matching_records = layer_codec == Some(expected_codec);
    if (is_w6 || is_w5) && !layer_has_matching_records {
        // Parallel clipped symmetric planar W5/W6 RTN encoding bounded by
        // `MAX_CHUNK_BYTES` (96 MiB) and observed through `ScratchTracker`.
        use rayon::prelude::*;
        let per_expert_values_bytes = expert_values
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| invalid("expert f32 byte count overflows".to_string()))?;
        let per_expert_scratch = expert_bytes
            .checked_add(per_expert_values_bytes)
            .and_then(|v| v.checked_add(packed_len))
            .ok_or_else(|| invalid("expert scratch byte count overflows".to_string()))?;
        let chunk_experts = (MAX_CHUNK_BYTES / per_expert_scratch.max(1)).clamp(1, 32);
        let mut e0 = 0u64;
        while e0 < experts {
            let cnt = (experts - e0).min(chunk_experts);
            scratch.observe(
                (cnt * expert_bytes) as usize,
                (cnt * per_expert_values_bytes) as usize,
                (cnt * packed_len) as usize,
            )?;
            let mut batch_raw = vec![0u8; (cnt * expert_bytes) as usize];
            entry.source.read_range(e0 * expert_bytes, &mut batch_raw)?;
            let encoded: Vec<Vec<u8>> = (0..cnt as usize)
                .into_par_iter()
                .map(|i| {
                    let slice =
                        &batch_raw[i * expert_bytes as usize..(i + 1) * expert_bytes as usize];
                    let mut vals = Vec::with_capacity(rows_usize * k_usize);
                    for pair in slice.chunks_exact(2) {
                        let bits = u16::from_le_bytes([pair[0], pair[1]]);
                        vals.push(f32::from_bits(u32::from(bits) << 16));
                    }
                    match matrix {
                        ExpertMatrix::GateUp => {
                            for block in vals.chunks_exact_mut(256) {
                                crate::quant_fwht::cpu_fwht_256(block, signs1_256, signs2_256);
                            }
                        }
                        ExpertMatrix::Down => {
                            for block in vals.chunks_exact_mut(128) {
                                crate::quant_fwht::cpu_fwht_128(block, signs1_128, signs2_128);
                            }
                        }
                    }
                    if is_w5 {
                        quantize_w5_planar_rotated(&vals, rows_usize, k_usize)
                    } else {
                        quantize_w6_planar_rotated(&vals, rows_usize, k_usize)
                    }
                })
                .collect();
            for (i, packed) in encoded.into_iter().enumerate() {
                calibration.counted.no_record_matrices += 1;
                if packed.len() as u64 != packed_len {
                    return Err(invalid(format!(
                        "expert {} packed to {} bytes, expected {packed_len}",
                        e0 + i as u64,
                        packed.len()
                    )));
                }
                writer
                    .write_all(&packed)
                    .map_err(|error| Qwen4Error::io(format!("write {}", entry.name), error))?;
            }
            e0 += cnt;
        }
        return Ok(());
    }
    for expert in 0..experts {
        let record = if layer_has_matching_records {
            match layer {
                Some(layer) => match active_set {
                    Some(set) => set
                        .load(layer, expert as usize)
                        .map_err(Qwen4Error::Invalid)?,
                    None => None,
                },
                None => None,
            }
        } else {
            None
        };
        let packed = match record {
            Some(record) => {
                let solved = match matrix {
                    ExpertMatrix::GateUp => &record.gate_up,
                    ExpertMatrix::Down => &record.down,
                };
                if (solved.rows, solved.k) != (rows_usize, k_usize) {
                    return Err(invalid(format!(
                        "expert {expert} record is {}x{}, the tensor's experts are {rows}x{k}",
                        solved.rows, solved.k
                    )));
                }
                match record.status {
                    RecordStatus::Measured => calibration.counted.measured_matrices += 1,
                    RecordStatus::RtnFallback => calibration.counted.rtn_fallback_matrices += 1,
                }
                if is_w2 {
                    solved.pack_w2()
                } else if is_w3 {
                    solved.pack_w3()
                } else if is_nl3 {
                    solved.pack_nl3()
                } else if is_nl4 {
                    solved.pack_nl4()
                } else if is_w6 {
                    solved.pack_w6()
                } else if is_w5 {
                    solved.pack_w5()
                } else {
                    match matrix {
                        ExpertMatrix::GateUp => solved.pack_mq4g256v2(),
                        ExpertMatrix::Down => solved.pack_mq4g128v2(),
                    }
                }
                .map_err(|error| invalid(format!("expert {expert} record: {error}")))?
            }
            None => {
                raw.resize(expert_bytes as usize, 0);
                entry.source.read_range(expert * expert_bytes, &mut raw)?;
                decode_bf16(&raw, &mut values)?;
                calibration.counted.no_record_matrices += 1;
                if is_w2 || is_w3 || is_w5 || is_w6 || is_nl3 || is_nl4 {
                    match matrix {
                        ExpertMatrix::GateUp => {
                            for block in values.chunks_exact_mut(256) {
                                crate::quant_fwht::cpu_fwht_256(block, signs1_256, signs2_256);
                            }
                        }
                        ExpertMatrix::Down => {
                            for block in values.chunks_exact_mut(128) {
                                crate::quant_fwht::cpu_fwht_128(block, signs1_128, signs2_128);
                            }
                        }
                    }
                    if is_w2 {
                        let (scales, codes) =
                            crate::qwen4_gptq3::sym_grid_w2_pub(&values, rows_usize, k_usize);
                        crate::qwen4_expert_codes::MatrixCodes::from_codes_w2(
                            rows_usize, k_usize, scales, &codes,
                        )
                        .and_then(|m| m.pack_w2())
                        .map_err(|error| invalid(format!("expert {expert} W2 RTN: {error}")))?
                    } else if is_w3 {
                        let (scales, codes) =
                            crate::qwen4_gptq3::sym_grid_w3_pub(&values, rows_usize, k_usize);
                        crate::qwen4_expert_codes::MatrixCodes::from_codes_w3(
                            rows_usize, k_usize, scales, &codes,
                        )
                        .and_then(|m| m.pack_w3())
                        .map_err(|error| invalid(format!("expert {expert} W3 RTN: {error}")))?
                    } else if is_nl3 {
                        let (scales, subs, codes) =
                            crate::qwen4_gptq3::nl_grid_fit_pub(&values, rows_usize, k_usize, 3);
                        crate::qwen4_expert_codes::MatrixCodes::from_codes_nl3(
                            rows_usize, k_usize, scales, &subs, &codes,
                        )
                        .and_then(|m| m.pack_nl3())
                        .map_err(|error| invalid(format!("expert {expert} NL3 RTN: {error}")))?
                    } else if is_nl4 {
                        let (scales, subs, codes) =
                            crate::qwen4_gptq3::nl_grid_fit_pub(&values, rows_usize, k_usize, 4);
                        crate::qwen4_expert_codes::MatrixCodes::from_codes_nl4(
                            rows_usize, k_usize, scales, &subs, &codes,
                        )
                        .and_then(|m| m.pack_nl4())
                        .map_err(|error| invalid(format!("expert {expert} NL4 RTN: {error}")))?
                    } else if is_w5 {
                        quantize_w5_planar_rotated(&values, rows_usize, k_usize)
                    } else {
                        quantize_w6_planar_rotated(&values, rows_usize, k_usize)
                    }
                } else {
                    match matrix {
                        ExpertMatrix::GateUp => quantize_mq4g256v2_symmetric(
                            &values, rows_usize, k_usize, signs1_256, signs2_256,
                        ),
                        ExpertMatrix::Down => quantize_mq4g128v2_symmetric(
                            &values, rows_usize, k_usize, signs1_128, signs2_128,
                        )
                        .map_err(|error| invalid(format!("expert {expert}: {error}")))?,
                    }
                }
            }
        };
        if packed.len() as u64 != packed_len {
            return Err(invalid(format!(
                "expert {expert} packed to {} bytes, expected {packed_len}",
                packed.len()
            )));
        }
        scratch.observe(
            raw.capacity(),
            values.capacity() * std::mem::size_of::<f32>(),
            packed.len(),
        )?;
        writer
            .write_all(&packed)
            .map_err(|error| Qwen4Error::io(format!("write {}", entry.name), error))?;
    }
    Ok(())
}

/// Encode already-FWHT-rotated weights (`[rows, k]`, `k % 128 == 0`) into the 6.125 bpw
/// symmetric planar W6 wire layout:
///   `[lo4 plane: rows * (k / 2)][hi2 plane: rows * (k / 4)][scales plane: rows * (k / 128) * 2]`
/// Dequantized value: `sc * (q - 32)` for 6-bit unsigned code `q = lo4 | (hi2 << 4)` in `0..=63`.
/// Per-128 group scale is chosen by clipped L2 MSE minimization over `[0.84, 0.88, 0.92, 0.96, 1.00]`.
fn quantize_w6_planar_rotated(rotated: &[f32], rows: usize, k: usize) -> Vec<u8> {
    use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};
    const CLIPS: [f32; 5] = [0.84, 0.88, 0.92, 0.96, 1.00];
    debug_assert_eq!(rotated.len(), rows * k);
    debug_assert_eq!(k % 128, 0);

    let groups_per_row = k / 128;
    let lo_plane_bytes = rows * (k / 2);
    let hi_plane_bytes = rows * (k / 4);
    let sc_plane_bytes = rows * groups_per_row * 2;
    let mut out = vec![0u8; lo_plane_bytes + hi_plane_bytes + sc_plane_bytes];
    let (lo_plane, rest) = out.split_at_mut(lo_plane_bytes);
    let (hi_plane, sc_plane) = rest.split_at_mut(hi_plane_bytes);

    let mut q_buf = [32u8; 128];
    for r in 0..rows {
        let row_src = &rotated[r * k..(r + 1) * k];
        let row_lo = &mut lo_plane[r * (k / 2)..(r + 1) * (k / 2)];
        let row_hi = &mut hi_plane[r * (k / 4)..(r + 1) * (k / 4)];
        let row_sc = &mut sc_plane[r * groups_per_row * 2..(r + 1) * groups_per_row * 2];

        for g in 0..groups_per_row {
            let grp = &row_src[g * 128..(g + 1) * 128];
            let mut amax = 0.0f32;
            for &v in grp {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let best_bits = if amax == 0.0 || !amax.is_finite() {
                q_buf.fill(32u8);
                0u16
            } else {
                let mut best_bits = f32_to_f16(amax / 31.5);
                let mut best_err = f64::INFINITY;
                for &clip in &CLIPS {
                    let bits = f32_to_f16((amax * clip) / 31.5);
                    let sc = f16_to_f32(bits);
                    if !(sc.is_finite() && sc > 0.0) {
                        continue;
                    }
                    let inv = 1.0 / sc;
                    let mut err = 0.0f64;
                    for &v in grp {
                        let q = (v * inv + 32.0).round().clamp(0.0, 63.0);
                        let diff = f64::from(v - (q - 32.0) * sc);
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_bits = bits;
                    }
                }
                let sc = f16_to_f32(best_bits);
                if !(sc.is_finite() && sc > 0.0) {
                    q_buf.fill(32u8);
                    0u16
                } else {
                    let inv = 1.0 / sc;
                    for (dst, &v) in q_buf.iter_mut().zip(grp) {
                        *dst = (v * inv + 32.0).round().clamp(0.0, 63.0) as u8;
                    }
                    best_bits
                }
            };

            let glo = &mut row_lo[g * 64..(g + 1) * 64];
            for j in 0..64 {
                glo[j] = (q_buf[2 * j] & 0x0F) | ((q_buf[2 * j + 1] & 0x0F) << 4);
            }
            let ghi = &mut row_hi[g * 32..(g + 1) * 32];
            for j in 0..32 {
                ghi[j] = ((q_buf[4 * j] >> 4) & 0x03)
                    | (((q_buf[4 * j + 1] >> 4) & 0x03) << 2)
                    | (((q_buf[4 * j + 2] >> 4) & 0x03) << 4)
                    | (((q_buf[4 * j + 3] >> 4) & 0x03) << 6);
            }
            row_sc[g * 2..g * 2 + 2].copy_from_slice(&best_bits.to_le_bytes());
        }
    }
    out
}

/// Encode already-FWHT-rotated weights (`[rows, k]`, `k % 128 == 0`) into the 5.125 bpw
/// symmetric planar W5 wire layout:
///   `[lo4 plane: rows * (k / 2)][hi1 plane: rows * (k / 8)][scales plane: rows * (k / 128) * 2]`
/// Dequantized value: `sc * (q - 16)` for 5-bit unsigned code `q = lo4 | (hi1 << 4)` in `0..=31`.
fn quantize_w5_planar_rotated(rotated: &[f32], rows: usize, k: usize) -> Vec<u8> {
    use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};
    const CLIPS: [f32; 5] = [0.84, 0.88, 0.92, 0.96, 1.00];
    debug_assert_eq!(rotated.len(), rows * k);
    debug_assert_eq!(k % 128, 0);

    let groups_per_row = k / 128;
    let lo_plane_bytes = rows * (k / 2);
    let hi_plane_bytes = rows * (k / 8);
    let sc_plane_bytes = rows * groups_per_row * 2;
    let mut out = vec![0u8; lo_plane_bytes + hi_plane_bytes + sc_plane_bytes];
    let (lo_plane, rest) = out.split_at_mut(lo_plane_bytes);
    let (hi_plane, sc_plane) = rest.split_at_mut(hi_plane_bytes);

    let mut q_buf = [16u8; 128];
    for r in 0..rows {
        let row_src = &rotated[r * k..(r + 1) * k];
        let row_lo = &mut lo_plane[r * (k / 2)..(r + 1) * (k / 2)];
        let row_hi = &mut hi_plane[r * (k / 8)..(r + 1) * (k / 8)];
        let row_sc = &mut sc_plane[r * groups_per_row * 2..(r + 1) * groups_per_row * 2];

        for g in 0..groups_per_row {
            let grp = &row_src[g * 128..(g + 1) * 128];
            let mut amax = 0.0f32;
            for &v in grp {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let best_bits = if amax == 0.0 || !amax.is_finite() {
                q_buf.fill(16u8);
                0u16
            } else {
                let mut best_bits = f32_to_f16(amax / 15.5);
                let mut best_err = f64::INFINITY;
                for &clip in &CLIPS {
                    let bits = f32_to_f16((amax * clip) / 15.5);
                    let sc = f16_to_f32(bits);
                    if !(sc.is_finite() && sc > 0.0) {
                        continue;
                    }
                    let inv = 1.0 / sc;
                    let mut err = 0.0f64;
                    for &v in grp {
                        let q = (v * inv + 16.0).round().clamp(0.0, 31.0);
                        let diff = f64::from(v - (q - 16.0) * sc);
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_bits = bits;
                    }
                }
                let sc = f16_to_f32(best_bits);
                if !(sc.is_finite() && sc > 0.0) {
                    q_buf.fill(16u8);
                    0u16
                } else {
                    let inv = 1.0 / sc;
                    for (dst, &v) in q_buf.iter_mut().zip(grp) {
                        *dst = (v * inv + 16.0).round().clamp(0.0, 31.0) as u8;
                    }
                    best_bits
                }
            };

            let glo = &mut row_lo[g * 64..(g + 1) * 64];
            for j in 0..64 {
                glo[j] = (q_buf[2 * j] & 0x0F) | ((q_buf[2 * j + 1] & 0x0F) << 4);
            }
            let ghi = &mut row_hi[g * 16..(g + 1) * 16];
            for j in 0..16 {
                let mut byte = 0u8;
                for bit in 0..8 {
                    byte |= ((q_buf[8 * j + bit] >> 4) & 0x01) << bit;
                }
                ghi[j] = byte;
            }
            row_sc[g * 2..g * 2 + 2].copy_from_slice(&best_bits.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod w6_planar_tests {
    use super::*;
    use hipfire_quantize::float16::f16_to_f32;

    #[test]
    fn w6_planar_pack_dequant_and_swar_unpack_match() {
        let rows = 2usize;
        let k = 256usize;
        let mut src = vec![0.0f32; rows * k];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin() * 0.45) + ((i as f32 * 0.13).cos() * 0.15);
        }
        let packed = quantize_w6_planar_rotated(&src, rows, k);
        assert_eq!(packed.len(), rows * (k / 128) * 98);
        let lo_plane = &packed[..rows * (k / 2)];
        let hi_plane = &packed[rows * (k / 2)..rows * (k / 2) + rows * (k / 4)];
        let sc_plane = &packed[rows * (k / 2) + rows * (k / 4)..];

        let mut max_err = 0.0f32;
        for r in 0..rows {
            for g in 0..(k / 128) {
                let sc_off = (r * (k / 128) + g) * 2;
                let sc = f16_to_f32(u16::from_le_bytes([sc_plane[sc_off], sc_plane[sc_off + 1]]));
                for w in 0..16 {
                    // Check 8 consecutive weights via exact SWAR unpack formula from ep_a8_w6.gfx12.hip
                    let lo_off = r * (k / 2) + g * 64 + w * 4;
                    let lo32 = u32::from_le_bytes([
                        lo_plane[lo_off],
                        lo_plane[lo_off + 1],
                        lo_plane[lo_off + 2],
                        lo_plane[lo_off + 3],
                    ]);
                    let hi_off = r * (k / 4) + g * 32 + w * 2;
                    let hi16 = u16::from_le_bytes([hi_plane[hi_off], hi_plane[hi_off + 1]]) as u32;
                    let lo_e = lo32 & 0x0F0F_0F0Fu32;
                    let lo_o = (lo32 >> 4) & 0x0F0F_0F0Fu32;
                    let h_e = ((hi16 & 0x0003) << 4)
                        | ((hi16 & 0x0030) << 8)
                        | ((hi16 & 0x0300) << 12)
                        | ((hi16 & 0x3000) << 16);
                    let ho = hi16 >> 2;
                    let h_o = ((ho & 0x0003) << 4)
                        | ((ho & 0x0030) << 8)
                        | ((ho & 0x0300) << 12)
                        | ((ho & 0x3000) << 16);
                    let q_e = lo_e | h_e;
                    let q_o = lo_o | h_o;
                    let swar_e = (((q_e | 0x8080_8080u32).wrapping_sub(0x2020_2020u32))
                        ^ 0x8080_8080u32)
                        .to_le_bytes();
                    let swar_o = (((q_o | 0x8080_8080u32).wrapping_sub(0x2020_2020u32))
                        ^ 0x8080_8080u32)
                        .to_le_bytes();
                    for lane in 0..4 {
                        let c_e = swar_e[lane] as i8;
                        let c_o = swar_o[lane] as i8;
                        assert!((-32..=31).contains(&c_e));
                        assert!((-32..=31).contains(&c_o));
                        let idx_e = r * k + g * 128 + w * 8 + lane * 2;
                        let idx_o = idx_e + 1;
                        max_err = max_err.max((src[idx_e] - f32::from(c_e) * sc).abs());
                        max_err = max_err.max((src[idx_o] - f32::from(c_o) * sc).abs());
                    }
                }
            }
        }
        // 6-bit symmetric step for amax ~0.6 is ~0.019, half-step ~0.010
        assert!(
            max_err < 0.02,
            "unexpectedly large W6 quant error: {max_err}"
        );
    }
}

/// Bounded, mmap-free reopen plan used both by the producer and by fixture
/// tests.  It is intentionally a plan rather than a payload reader: loading
#[derive(Debug)]
pub(crate) struct Qwen4ReopenPlan {
    pub(crate) arch_id: u32,
    pub(crate) metadata_json: String,
    pub(crate) entries: Vec<Qwen4PlanEntry>,
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen4PlanEntry {
    pub(crate) name: String,
    pub(crate) quant_type: u8,
    pub(crate) shape: Vec<u32>,
    pub(crate) group_size: u32,
    pub(crate) data_offset: u64,
    pub(crate) data_len: u64,
}

impl Qwen4ReopenPlan {
    /// Reopen a Flash-Next-shaped artifact (the compact fixtures and
    /// Flash-Next reader tests: 16 heads, 128 x 2,500,012 PLE rows).
    pub(crate) fn open(path: &Path) -> Result<Self, Qwen4Error> {
        Self::open_for(path, &PleGeometry::flash_next())
    }

    /// Reopen a production artifact whose PLE metadata and I64 record shapes
    /// are validated against the geometry it was built from.
    pub(crate) fn open_for(path: &Path, ple: &PleGeometry) -> Result<Self, Qwen4Error> {
        Self::open_with(path, Some(ple))
    }

    /// Reopen a developer-profile artifact.  The container, index, offsets and
    /// per-entry extents are validated exactly as for Flash-Next; only the
    /// Flash-Next-pinned PLE metadata object and I64 record shapes are not (the
    /// profile's own geometry is checked by runtime admission).
    #[cfg(feature = "qwen4-dev-profiles")]
    pub(crate) fn open_developer(path: &Path) -> Result<Self, Qwen4Error> {
        Self::open_with(path, None)
    }

    /// `production_ple` is the production PLE geometry; `None` selects the
    /// developer-profile validation.
    fn open_with(path: &Path, production_ple: Option<&PleGeometry>) -> Result<Self, Qwen4Error> {
        let file =
            File::open(path).map_err(|error| Qwen4Error::io(path.display().to_string(), error))?;
        let file_len = file
            .metadata()
            .map_err(|error| Qwen4Error::io(format!("stat {}", path.display()), error))?
            .len();
        if file_len < 32 {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 artifact {} is shorter than its 32-byte header",
                path.display()
            )));
        }
        let mut header = [0u8; 32];
        read_exact_at(&file, 0, &mut header).map_err(|error| {
            Qwen4Error::io(
                format!("read Qwen4 artifact header {}", path.display()),
                error,
            )
        })?;
        if &header[..4] != b"HFQM" {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 artifact {} has wrong HFQM magic",
                path.display()
            )));
        }
        let version = u32::from_le_bytes(header[4..8].try_into().expect("header slice"));
        if version != 1 {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 artifact {} has unsupported version {version}",
                path.display()
            )));
        }
        let arch_id = u32::from_le_bytes(header[8..12].try_into().expect("header slice"));
        if arch_id != QWEN4_ARCH_ID {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 artifact has arch id {arch_id}, expected {QWEN4_ARCH_ID}"
            )));
        }
        let tensor_count =
            u32::from_le_bytes(header[12..16].try_into().expect("header slice")) as usize;
        let metadata_offset = u64::from_le_bytes(header[16..24].try_into().expect("header slice"));
        let data_offset = u64::from_le_bytes(header[24..32].try_into().expect("header slice"));
        if metadata_offset < 32 || metadata_offset > data_offset || data_offset > file_len {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 artifact has invalid metadata/data offsets {metadata_offset}/{data_offset} for file {file_len}"
            )));
        }
        let region_len = data_offset - metadata_offset;
        if region_len > MAX_REOPEN_REGION_BYTES {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 metadata/index region is {region_len} bytes, exceeds {MAX_REOPEN_REGION_BYTES}"
            )));
        }
        let region_len_usize = usize::try_from(region_len).map_err(|_| {
            Qwen4Error::Invalid("Qwen4 metadata/index region does not fit usize".to_string())
        })?;
        let mut region = vec![0u8; region_len_usize];
        read_exact_at(&file, metadata_offset, &mut region).map_err(|error| {
            Qwen4Error::io(
                format!("read Qwen4 metadata/index {}", path.display()),
                error,
            )
        })?;
        let json_end = json_blob_end(&region).ok_or_else(|| {
            Qwen4Error::Invalid("Qwen4 metadata JSON is not terminated".to_string())
        })?;
        let metadata_json = String::from_utf8(region[..json_end].to_vec()).map_err(|error| {
            Qwen4Error::Invalid(format!("Qwen4 metadata is not UTF-8: {error}"))
        })?;
        let metadata: Value = serde_json::from_str(&metadata_json)
            .map_err(|error| Qwen4Error::json("parse reopened Qwen4 metadata", error))?;
        match production_ple {
            Some(ple) => validate_reopened_metadata(&metadata, ple)?,
            None => validate_developer_reopened_metadata(&metadata)?,
        }

        let mut pos = json_end;
        let read_u8 = |region: &[u8], pos: &mut usize, what: &str| -> Result<u8, Qwen4Error> {
            if *pos >= region.len() {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 index truncated while reading {what}"
                )));
            }
            let value = region[*pos];
            *pos += 1;
            Ok(value)
        };
        let read_u16 = |region: &[u8], pos: &mut usize, what: &str| -> Result<u16, Qwen4Error> {
            if region.len().saturating_sub(*pos) < 2 {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 index truncated while reading {what}"
                )));
            }
            let value = u16::from_le_bytes(region[*pos..*pos + 2].try_into().expect("index slice"));
            *pos += 2;
            Ok(value)
        };
        let read_u32 = |region: &[u8], pos: &mut usize, what: &str| -> Result<u32, Qwen4Error> {
            if region.len().saturating_sub(*pos) < 4 {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 index truncated while reading {what}"
                )));
            }
            let value = u32::from_le_bytes(region[*pos..*pos + 4].try_into().expect("index slice"));
            *pos += 4;
            Ok(value)
        };
        let read_u64 = |region: &[u8], pos: &mut usize, what: &str| -> Result<u64, Qwen4Error> {
            if region.len().saturating_sub(*pos) < 8 {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 index truncated while reading {what}"
                )));
            }
            let value = u64::from_le_bytes(region[*pos..*pos + 8].try_into().expect("index slice"));
            *pos += 8;
            Ok(value)
        };
        let index_count = read_u32(&region, &mut pos, "tensor count")? as usize;
        if index_count != tensor_count {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 header has {tensor_count} tensors but index has {index_count}"
            )));
        }
        let mut entries = Vec::with_capacity(index_count);
        let mut names = HashMap::with_capacity(index_count);
        let mut cumulative_offset = data_offset;
        for _ in 0..index_count {
            let name_len = read_u16(&region, &mut pos, "name length")? as usize;
            if region.len().saturating_sub(pos) < name_len {
                return Err(Qwen4Error::Invalid(
                    "Qwen4 index truncated while reading tensor name".to_string(),
                ));
            }
            let name =
                String::from_utf8(region[pos..pos + name_len].to_vec()).map_err(|error| {
                    Qwen4Error::Invalid(format!("Qwen4 tensor name is not UTF-8: {error}"))
                })?;
            pos += name_len;
            let quant_type = read_u8(&region, &mut pos, "quant type")?;
            if !matches!(
                quant_type,
                16 | MQ4G256V2_QUANT_TYPE
                    | MQ4G128V2_QUANT_TYPE
                    | MQ6G256V2_QUANT_TYPE
                    | Q8F16_QUANT_TYPE
                    | MFP4G32E8SOA_QUANT_TYPE
                    | W3G256_QUANT_TYPE
                    | W3G128_QUANT_TYPE
                    | W6G256_QUANT_TYPE
                    | W6G128_QUANT_TYPE
                    | W5G256_QUANT_TYPE
                    | W5G128_QUANT_TYPE
                    | W2G256_QUANT_TYPE
                    | W2G128_QUANT_TYPE
                    | NL3G256_QUANT_TYPE
                    | NL3G128_QUANT_TYPE
                    | NL4G256_QUANT_TYPE
                    | NL4G128_QUANT_TYPE
                    | NL34G256_QUANT_TYPE
                    | NL34G128_QUANT_TYPE
                    | NL234G256_QUANT_TYPE
                    | NL234G128_QUANT_TYPE
                    | QWEN4_I64_QUANT_TYPE
            ) {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 artifact tensor {name} uses unknown quant type {quant_type}"
                )));
            }
            let n_dims = read_u8(&region, &mut pos, "dimension count")? as usize;
            let mut shape = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                shape.push(read_u32(&region, &mut pos, "shape dimension")?);
            }
            let group_size = read_u32(&region, &mut pos, "group size")?;
            let data_len = read_u64(&region, &mut pos, "data length")?;
            let end = cumulative_offset.checked_add(data_len).ok_or_else(|| {
                Qwen4Error::Invalid(format!("Qwen4 tensor {name} payload overflows"))
            })?;
            if end > file_len {
                return Err(Qwen4Error::Invalid(format!(
                    "Qwen4 tensor {name} payload [{cumulative_offset},{end}) exceeds file {file_len}"
                )));
            }
            if names.insert(name.clone(), ()).is_some() {
                return Err(Qwen4Error::Invalid(format!(
                    "duplicate Qwen4 output tensor {name}"
                )));
            }
            match production_ple {
                Some(ple) => validate_output_entry_len(&name, quant_type, &shape, data_len, ple)?,
                None => validate_developer_output_entry_len(&name, quant_type, &shape, data_len)?,
            }
            entries.push(Qwen4PlanEntry {
                name,
                quant_type,
                shape,
                group_size,
                data_offset: cumulative_offset,
                data_len,
            });
            cumulative_offset = end;
        }
        if cumulative_offset != file_len {
            return Err(Qwen4Error::Invalid(format!(
                "Qwen4 artifact payload ends at {cumulative_offset}, file ends at {file_len}"
            )));
        }
        if pos > region.len() {
            return Err(Qwen4Error::Invalid(
                "Qwen4 index exceeds metadata/data region".to_string(),
            ));
        }
        Ok(Self {
            arch_id,
            metadata_json,
            entries,
        })
    }
}
impl Qwen4ReopenPlan {
    fn validate_against(
        &self,
        metadata_json: &str,
        expected: &[hipfire_runtime::hfq::HfqStreamEntry],
    ) -> Result<(), Qwen4Error> {
        if self.arch_id != QWEN4_ARCH_ID {
            return Err(Qwen4Error::Invalid(format!(
                "reopened Qwen4 architecture id {} disagrees with planned {}",
                self.arch_id, QWEN4_ARCH_ID
            )));
        }
        if self.metadata_json != metadata_json {
            return Err(Qwen4Error::Invalid(
                "reopened Qwen4 metadata disagrees with planned config/recipe".to_string(),
            ));
        }
        if self.entries.len() != expected.len() {
            return Err(Qwen4Error::Invalid(format!(
                "reopened Qwen4 entry count {} disagrees with planned {}",
                self.entries.len(),
                expected.len()
            )));
        }
        let mut end = self
            .entries
            .first()
            .map(|entry| entry.data_offset)
            .unwrap_or(0);
        for (index, (actual, planned)) in self.entries.iter().zip(expected).enumerate() {
            if actual.name != planned.name
                || actual.quant_type != planned.quant_type
                || actual.shape != planned.shape
                || actual.group_size != planned.group_size
                || actual.data_len != planned.data_len
            {
                return Err(Qwen4Error::Invalid(format!(
                    "reopened Qwen4 entry {index} disagrees with planned source record {}",
                    planned.name
                )));
            }
            if actual.data_offset != end {
                return Err(Qwen4Error::Invalid(format!(
                    "reopened Qwen4 entry {} has non-contiguous payload offset {} (expected {end})",
                    actual.name, actual.data_offset
                )));
            }
            end = end.checked_add(actual.data_len).ok_or_else(|| {
                Qwen4Error::Invalid("reopened Qwen4 payload overflows".to_string())
            })?;
        }
        Ok(())
    }
}

fn validate_quantized_output_len(
    name: &str,
    shape: &[u32],
    data_len: u64,
    dtype: DType,
) -> Result<(), Qwen4Error> {
    if shape.len() < 2 || shape.iter().any(|&dimension| dimension == 0) {
        return Err(Qwen4Error::Invalid(format!(
            "{name} {dtype:?} output requires a nonzero rank-2-or-higher matrix shape, got {shape:?}"
        )));
    }
    let shape_u64 = shape
        .iter()
        .map(|&dimension| dimension as u64)
        .collect::<Vec<_>>();
    let rows = checked_product(&shape_u64[..shape_u64.len() - 1], name)?;
    let k = *shape_u64.last().expect("rank checked above");
    let expected = quantized_data_len_for_dtype(dtype, rows, k)?;
    if expected != data_len {
        return Err(Qwen4Error::Invalid(format!(
            "{name} {dtype:?} payload is {data_len} bytes, expected {expected} for rows={rows} K={k}"
        )));
    }
    Ok(())
}

fn validate_output_entry_len(
    name: &str,
    quant_type: u8,
    shape: &[u32],
    data_len: u64,
    ple: &PleGeometry,
) -> Result<(), Qwen4Error> {
    if quant_type != QWEN4_I64_QUANT_TYPE {
        return validate_non_i64_output_entry_len(name, quant_type, shape, data_len);
    }
    let role = i64_role(name).ok_or_else(|| {
        Qwen4Error::Invalid(format!(
            "Qwen4 raw-I64 output {name} is not a recognized PLE metadata tensor"
        ))
    })?;
    let heads = u32::try_from(ple.head_count).map_err(|_| {
        Qwen4Error::Invalid(format!(
            "Qwen4 PLE head count {} does not fit u32",
            ple.head_count
        ))
    })?;
    let expected_shape: Vec<u32> = match role {
        I64Role::Multipliers => vec![3],
        I64Role::VocabSizes | I64Role::Offsets => vec![heads],
    };
    if shape != expected_shape.as_slice() {
        return Err(Qwen4Error::Invalid(format!(
            "{name} raw-I64 shape {:?} is not {:?}",
            shape, expected_shape
        )));
    }
    let expected = checked_product(
        &shape.iter().map(|&value| value as u64).collect::<Vec<_>>(),
        name,
    )?
    .checked_mul(8)
    .ok_or_else(|| Qwen4Error::Invalid(format!("{name} I64 length overflows")))?;
    if expected != data_len {
        return Err(Qwen4Error::Invalid(format!(
            "{name} I64 payload is {data_len} bytes, expected {expected}"
        )));
    }
    Ok(())
}

/// Output-entry validation for every tag except the raw-I64 PLE records, whose
/// shapes depend on the profile's PLE geometry.
fn validate_non_i64_output_entry_len(
    name: &str,
    quant_type: u8,
    shape: &[u32],
    data_len: u64,
) -> Result<(), Qwen4Error> {
    match quant_type {
        16 => {
            let expected = checked_product(
                &shape.iter().map(|&value| value as u64).collect::<Vec<_>>(),
                name,
            )?
            .checked_mul(2)
            .ok_or_else(|| Qwen4Error::Invalid(format!("{name} BF16 length overflows")))?;
            if expected != data_len {
                return Err(Qwen4Error::Invalid(format!(
                    "{name} BF16 payload is {data_len} bytes, expected {expected}"
                )));
            }
        }
        MQ4G256V2_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::MQ4G256V2)?;
        }
        MQ4G128V2_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::MQ4G128V2)?;
        }
        MQ6G256V2_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::MQ6G256V2)?;
        }
        Q8F16_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::Q8_0)?;
        }
        MFP4G32E8SOA_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::MFP4G32E8SOA)?;
        }
        W3G256_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W3G256)?;
        }
        W3G128_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W3G128)?;
        }
        W6G256_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W6G256)?;
        }
        W6G128_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W6G128)?;
        }
        W5G256_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W5G256)?;
        }
        W5G128_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W5G128)?;
        }
        W2G256_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W2G256)?;
        }
        W2G128_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::W2G128)?;
        }
        NL3G256_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::NL3G256)?;
        }
        NL3G128_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::NL3G128)?;
        }
        NL4G256_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::NL4G256)?;
        }
        NL4G128_QUANT_TYPE => {
            validate_quantized_output_len(name, shape, data_len, DType::NL4G128)?;
        }
        NL34G256_QUANT_TYPE | NL34G128_QUANT_TYPE | NL234G256_QUANT_TYPE | NL234G128_QUANT_TYPE => {
            let is_234 = matches!(quant_type, NL234G256_QUANT_TYPE | NL234G128_QUANT_TYPE);
            let group_size = if matches!(quant_type, NL34G256_QUANT_TYPE | NL234G256_QUANT_TYPE) {
                NL34G256_GROUP_SIZE
            } else {
                NL34G128_GROUP_SIZE
            };
            let &[e, r, k] = shape else {
                return Err(Qwen4Error::Invalid(format!(
                    "{name} NL34/NL234 output requires 3D [E, R, K] shape, got {shape:?}"
                )));
            };
            let (e, r, k) = (u64::from(e), u64::from(r), u64::from(k));
            if e == 0 || e > 256 || r == 0 || k == 0 || k % group_size != 0 {
                return Err(Qwen4Error::Invalid(format!(
                    "{name} NL34/NL234 invalid shape [{e}, {r}, {k}]"
                )));
            }
            let nl2_exp = r * (k / 128) * NL2G128_GROUP_BYTES;
            let nl3_exp = r * (k / 128) * NL3G128_GROUP_BYTES;
            let nl4_exp = r * (k / 128) * NL4G128_GROUP_BYTES;
            let diff = nl4_exp - nl3_exp;
            let min_len = NL34_HEADER_BYTES + e * if is_234 { nl2_exp } else { nl3_exp };
            let max_len = NL34_HEADER_BYTES + e * nl4_exp;
            if data_len < min_len || data_len > max_len || (data_len - min_len) % diff != 0 {
                return Err(Qwen4Error::Invalid(format!(
                    "{name} NL34/NL234 payload is {data_len} bytes, outside valid range [{min_len}, {max_len}] step {diff}"
                )));
            }
        }
        other => {
            return Err(Qwen4Error::Invalid(format!(
                "{name} uses unsupported Qwen4 output quant_type {other}"
            )));
        }
    }
    Ok(())
}

fn validate_reopened_metadata(metadata: &Value, geometry: &PleGeometry) -> Result<(), Qwen4Error> {
    let object = metadata.as_object().ok_or_else(|| {
        Qwen4Error::Invalid("reopened Qwen4 metadata is not an object".to_string())
    })?;
    if object.get("arch_id").and_then(Value::as_u64) != Some(QWEN4_ARCH_ID as u64) {
        return Err(Qwen4Error::Invalid(
            "reopened Qwen4 metadata arch_id is not 16".to_string(),
        ));
    }
    let ple = object
        .get("qwen4_ple")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            Qwen4Error::Invalid("reopened Qwen4 metadata is missing qwen4_ple".to_string())
        })?;
    const FIELDS: [&str; 5] = [
        "version",
        "multipliers",
        "head_vocab_sizes",
        "head_offsets",
        "padded_rows",
    ];
    for field in ple.keys() {
        if !FIELDS.contains(&field.as_str()) {
            return Err(Qwen4Error::Invalid(format!(
                "reopened qwen4_ple metadata has unknown field `{field}`"
            )));
        }
    }
    let version = ple.get("version").and_then(Value::as_u64).ok_or_else(|| {
        Qwen4Error::Invalid("reopened qwen4_ple version is not an integer".into())
    })?;
    if version != QWEN4_PLE_VERSION as u64 {
        return Err(Qwen4Error::Invalid(format!(
            "reopened qwen4_ple metadata has unsupported version {version}"
        )));
    }
    let read_i64_array = |field: &'static str, expected: usize| -> Result<Vec<i64>, Qwen4Error> {
        let value = ple.get(field).ok_or_else(|| {
            Qwen4Error::Invalid(format!("reopened qwen4_ple metadata is missing `{field}`"))
        })?;
        let values = value.as_array().ok_or_else(|| {
            Qwen4Error::Invalid(format!("reopened qwen4_ple `{field}` is not an array"))
        })?;
        if values.len() != expected {
            return Err(Qwen4Error::Invalid(format!(
                "reopened qwen4_ple `{field}` has {} values, expected {expected}",
                values.len()
            )));
        }
        values
            .iter()
            .map(|value| {
                value.as_i64().ok_or_else(|| {
                    Qwen4Error::Invalid(format!(
                        "reopened qwen4_ple `{field}` contains a non-i64 value"
                    ))
                })
            })
            .collect()
    };
    let multipliers = read_i64_array("multipliers", 3)?;
    let vocab_sizes = read_i64_array("head_vocab_sizes", geometry.head_count)?;
    let prefix_offsets = read_i64_array("head_offsets", geometry.head_count)?;
    let padded_rows = ple
        .get("padded_rows")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            Qwen4Error::Invalid("reopened qwen4_ple `padded_rows` is not an integer".into())
        })?;
    let valid_rows = validate_ple_metadata(&multipliers, &vocab_sizes, &prefix_offsets, geometry)?;
    let expected_padded_rows = geometry.physical_rows()?;
    if padded_rows != expected_padded_rows {
        return Err(Qwen4Error::Invalid(format!(
            "reopened qwen4_ple padded_rows is {padded_rows}, expected {expected_padded_rows}"
        )));
    }
    if padded_rows < valid_rows || padded_rows % geometry.padding_multiple != 0 {
        return Err(Qwen4Error::Invalid(
            "reopened qwen4_ple padding is inconsistent with valid rows".to_string(),
        ));
    }
    Ok(())
}

/// Developer-artifact counterpart of [`validate_reopened_metadata`]: the
/// Flash-Next PLE object is pinned to 16 heads and 128 x 2,500,012 rows, which
/// a synthetic profile does not share, so only the envelope is checked here.
fn validate_developer_reopened_metadata(metadata: &Value) -> Result<(), Qwen4Error> {
    let object = metadata.as_object().ok_or_else(|| {
        Qwen4Error::Invalid("reopened Qwen4 metadata is not an object".to_string())
    })?;
    if object.get("arch_id").and_then(Value::as_u64) != Some(QWEN4_ARCH_ID as u64) {
        return Err(Qwen4Error::Invalid(
            "reopened Qwen4 metadata arch_id is not 16".to_string(),
        ));
    }
    Ok(())
}

/// Developer-artifact counterpart of [`validate_output_entry_len`]: identical
/// for every tag except the raw-I64 PLE records, whose length is `8 x elements`
/// of the declared shape rather than the Flash-Next 3/16/16.
fn validate_developer_output_entry_len(
    name: &str,
    quant_type: u8,
    shape: &[u32],
    data_len: u64,
) -> Result<(), Qwen4Error> {
    if quant_type != QWEN4_I64_QUANT_TYPE {
        return validate_non_i64_output_entry_len(name, quant_type, shape, data_len);
    }
    if i64_role(name).is_none() {
        return Err(Qwen4Error::Invalid(format!(
            "Qwen4 raw-I64 output {name} is not a recognized PLE metadata tensor"
        )));
    }
    let expected = checked_product(
        &shape.iter().map(|&value| value as u64).collect::<Vec<_>>(),
        name,
    )?
    .checked_mul(8)
    .ok_or_else(|| Qwen4Error::Invalid(format!("{name} I64 length overflows")))?;
    if expected != data_len {
        return Err(Qwen4Error::Invalid(format!(
            "{name} I64 payload is {data_len} bytes, expected {expected}"
        )));
    }
    Ok(())
}

fn json_blob_end(bytes: &[u8]) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    for (index, &byte) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_string && byte == b'\\' {
            escape = true;
            continue;
        }
        if byte == b'"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(index + 1);
                }
                if depth < 0 {
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(dst, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < dst.len() {
        let read = file.seek_read(&mut dst[done..], offset + done as u64)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short positional read",
            ));
        }
        done += read;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut file = file.try_clone()?;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(dst)
}

#[cfg(test)]
mod expert_codes_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_e8::dequant_mfp4g32_e8_soa;
    use crate::quant_fwht::cpu_fwht_256;
    use rdna_compute::Gpu;
    use std::env;
    use std::net::TcpListener;
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    use std::thread::{self, JoinHandle};
    use tempfile::{tempdir, NamedTempFile};

    fn test_remote_source(base_url: &str) -> RemoteSource {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(5)))
            .http_status_as_error(false)
            .build()
            .into();
        RemoteSource {
            spec: RemoteSpec {
                owner: "owner".to_string(),
                repo: "repo".to_string(),
                revision: "0123456789abcdef0123456789abcdef01234567".to_string(),
            },
            base_url: base_url.trim_end_matches('/').to_string(),
            agent,
            authorization: None,
            identity: Mutex::new(RemoteIdentityState::default()),
        }
    }

    fn spawn_http_response(
        status: u16,
        content_range: Option<&str>,
        body: &[u8],
        announced_length: Option<usize>,
        assert_range: Option<&str>,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let address = listener.local_addr().expect("mock server address");
        let content_range = content_range.map(str::to_string);
        let body = body.to_vec();
        let announced = announced_length.unwrap_or(body.len());
        let assert_range = assert_range.map(str::to_string);
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept mock request");
            let mut request = [0u8; 4096];
            let count = stream.read(&mut request).expect("read mock request");
            let request = String::from_utf8_lossy(&request[..count]);
            if let Some(expected) = assert_range {
                assert!(
                    request
                        .lines()
                        .any(|line| line.eq_ignore_ascii_case(&format!("Range: {expected}"))),
                    "request did not contain expected Range header: {request}"
                );
            }
            let reason = match status {
                206 => "Partial Content",
                200 => "OK",
                _ => "Response",
            };
            let mut response = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Length: {announced}\r\n\
                     ETag: \"fixture-etag\"\r\n\
                     X-Repo-Commit: 0123456789abcdef0123456789abcdef01234567\r\n"
            );
            if let Some(content_range) = content_range {
                response.push_str(&format!("Content-Range: {content_range}\r\n"));
            }
            response.push_str("Connection: close\r\n\r\n");
            stream
                .write_all(response.as_bytes())
                .expect("write mock headers");
            stream.write_all(&body).expect("write mock body");
        });
        (format!("http://{address}"), handle)
    }

    #[derive(Clone, Copy)]
    struct MockHttpResponse {
        status: u16,
        content_range: Option<&'static str>,
        body: &'static [u8],
        announced_length: usize,
        etag: &'static str,
    }

    fn spawn_http_sequence(
        responses: Vec<MockHttpResponse>,
        assert_range: &str,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let address = listener.local_addr().expect("mock server address");
        let expected_range = assert_range.to_string();
        let handle = thread::spawn(move || {
            for response_spec in responses {
                let (mut stream, _) = listener.accept().expect("accept mock request");
                let mut request = [0u8; 4096];
                let count = stream.read(&mut request).expect("read mock request");
                let request = String::from_utf8_lossy(&request[..count]);
                assert!(
                    request
                        .lines()
                        .any(|line| line.eq_ignore_ascii_case(&format!("Range: {expected_range}"))),
                    "request did not contain expected Range header: {request}"
                );
                let reason = match response_spec.status {
                    206 => "Partial Content",
                    200 => "OK",
                    _ => "Response",
                };
                let mut response = format!(
                    "HTTP/1.1 {} {reason}\r\nContent-Length: {}\r\n\
                     ETag: \"{}\"\r\n\
                     X-Repo-Commit: 0123456789abcdef0123456789abcdef01234567\r\n",
                    response_spec.status, response_spec.announced_length, response_spec.etag
                );
                if let Some(content_range) = response_spec.content_range {
                    response.push_str(&format!("Content-Range: {content_range}\r\n"));
                }

                response.push_str("Connection: close\r\n\r\n");
                stream
                    .write_all(response.as_bytes())
                    .expect("write mock headers");
                stream
                    .write_all(response_spec.body)
                    .expect("write mock body");
            }
        });
        (format!("http://{address}"), handle)
    }
    fn spawn_http_range_counter(
        total: u64,
        expected_requests: usize,
    ) -> (String, JoinHandle<Vec<(u64, u64)>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind range counter");
        let address = listener.local_addr().expect("range counter address");
        let handle = thread::spawn(move || {
            let mut ranges = Vec::with_capacity(expected_requests);
            for _ in 0..expected_requests {
                let (mut stream, _) = listener.accept().expect("accept range request");
                let mut request = Vec::new();
                loop {
                    let mut chunk = [0u8; 1024];
                    let count = stream.read(&mut chunk).expect("read range request");
                    assert!(count > 0, "range request ended before headers");
                    request.extend_from_slice(&chunk[..count]);
                    assert!(
                        request.len() <= 16 * 1024,
                        "range request headers exceeded test bound"
                    );
                    if request.windows(4).any(|window| window == b"\r\n\r\n") {
                        break;
                    }
                }
                let request = String::from_utf8(request).expect("range request is UTF-8");
                let value = request
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("Range").then(|| value.trim())
                    })
                    .expect("range request header");
                let (start, end) = value
                    .strip_prefix("bytes=")
                    .expect("bytes range")
                    .split_once('-')
                    .expect("range bounds");
                let start = start.parse::<u64>().expect("range start");
                let end = end.parse::<u64>().expect("range end");
                assert!(start <= end && end < total, "range exceeds fixture");
                let length = end - start + 1;
                let response = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {length}\r\n\
                     Content-Range: bytes {start}-{end}/{total}\r\n\
                     ETag: \"fixture-etag\"\r\n\
                     X-Repo-Commit: 0123456789abcdef0123456789abcdef01234567\r\n\
                     Connection: close\r\n\r\n"
                );
                stream
                    .write_all(response.as_bytes())
                    .expect("write range headers");
                let mut body = [0u8; 16 * 1024];
                let mut written = 0u64;
                while written < length {
                    let count = (length - written).min(body.len() as u64) as usize;
                    for (index, byte) in body[..count].iter_mut().enumerate() {
                        *byte = ((start + written + index as u64) % 251) as u8;
                    }
                    stream.write_all(&body[..count]).expect("write range body");
                    written += count as u64;
                }
                ranges.push((start, end));
            }
            ranges
        });
        (format!("http://{address}"), handle)
    }

    #[test]
    fn remote_spec_requires_full_immutable_revision() {
        for input in [
            "hf://owner/repo",
            "hf://owner/repo@main",
            "hf://owner/repo@0123456789abcdef",
            "hf://owner/repo@0123456789abcdef0123456789abcdef0123456z",
            "hf://owner/repo@0123456789abcdef0123456789abcdef01234567@main",
        ] {
            assert!(
                parse_remote_spec(input).is_err(),
                "accepted invalid spec {input}"
            );
        }
        let spec = parse_remote_spec("hf://owner/repo@0123456789ABCDEF0123456789abcdef01234567")
            .expect("parse valid remote spec")
            .expect("remote spec");
        assert_eq!(spec.owner, "owner");
        assert_eq!(spec.repo, "repo");
        assert_eq!(spec.revision, "0123456789ABCDEF0123456789abcdef01234567");
        assert!(parse_remote_spec("weights/model.safetensors")
            .expect("local path is not remote")
            .is_none());
    }

    /// The only test that builds a `RemoteSource`, so it may own `HF_TOKEN`.
    #[test]
    fn remote_source_rejects_malformed_hf_token_naming_the_variable() {
        let previous = env::var_os("HF_TOKEN");
        env::set_var("HF_TOKEN", "hf_bad\ntoken");
        let spec = parse_remote_spec("hf://owner/repo@0123456789abcdef0123456789abcdef01234567")
            .expect("parse valid remote spec")
            .expect("remote spec");
        let result = RemoteSource::new(spec);
        match previous {
            Some(value) => env::set_var("HF_TOKEN", value),
            None => env::remove_var("HF_TOKEN"),
        }
        let message = result
            .expect_err("newline in token must be refused")
            .to_string();
        assert!(
            message.contains("environment variable HF_TOKEN"),
            "{message}"
        );
        assert!(message.contains("a newline at character 7"), "{message}");
        assert!(!message.contains("bad"), "{message}");
    }

    #[test]
    fn remote_url_targets_exact_repo_revision_and_object() {
        let source = test_remote_source("https://huggingface.co/");
        assert_eq!(
            source.url_for("weights/model.safetensors"),
            "https://huggingface.co/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/weights/model.safetensors"
        );
    }

    #[test]
    fn content_range_parser_requires_explicit_valid_bounds() {
        assert_eq!(parse_content_range("bytes 2-5/8").unwrap(), (2, 5, 8));
        for value in [
            "bytes 2-5/*",
            "bytes 5-2/8",
            "bytes 0-8/8",
            "bytes 0-3/8 extra",
            "items 0-3/8",
            "bytes 0-3",
            "bytes 0-a/8",
        ] {
            assert!(parse_content_range(value).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn remote_range_reader_accepts_exact_partial_response() {
        let (base, handle) =
            spawn_http_response(206, Some("bytes 2-5/8"), b"cdef", None, Some("bytes=2-5"));
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        assert_eq!(
            source
                .read_range("model.safetensors", 2, &mut bytes, Some(8))
                .unwrap(),
            8
        );
        assert_eq!(&bytes, b"cdef");
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_rejects_full_response() {
        let (base, handle) = spawn_http_response(200, None, b"cdef", None, None);
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        assert!(source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .is_err());
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_rejects_mismatched_content_range() {
        let (base, handle) =
            spawn_http_response(206, Some("bytes 0-3/8"), b"cdef", None, Some("bytes=2-5"));
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        assert!(source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .is_err());
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_rejects_short_body() {
        let (base, handle) =
            spawn_http_response(206, Some("bytes 2-5/8"), b"cde", Some(4), Some("bytes=2-5"));
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        assert!(source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .is_err());
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_retries_peer_disconnect_before_commit() {
        let (base, handle) = spawn_http_sequence(
            vec![
                MockHttpResponse {
                    status: 206,
                    content_range: Some("bytes 2-5/8"),
                    body: b"cd",
                    announced_length: 4,
                    etag: "fixture-etag",
                },
                MockHttpResponse {
                    status: 206,
                    content_range: Some("bytes 2-5/8"),
                    body: b"cdef",
                    announced_length: 4,
                    etag: "fixture-etag",
                },
            ],
            "bytes=2-5",
        );
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        assert_eq!(
            source
                .read_range("model.safetensors", 2, &mut bytes, Some(8))
                .unwrap(),
            8
        );
        assert_eq!(&bytes, b"cdef");
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_retries_retryable_statuses_before_success() {
        let (base, handle) = spawn_http_sequence(
            vec![
                MockHttpResponse {
                    status: 503,
                    content_range: None,
                    body: b"",
                    announced_length: 0,
                    etag: "fixture-etag",
                },
                MockHttpResponse {
                    status: 429,
                    content_range: None,
                    body: b"",
                    announced_length: 0,
                    etag: "fixture-etag",
                },
                MockHttpResponse {
                    status: 206,
                    content_range: Some("bytes 2-5/8"),
                    body: b"cdef",
                    announced_length: 4,
                    etag: "fixture-etag",
                },
            ],
            "bytes=2-5",
        );
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .unwrap();
        assert_eq!(&bytes, b"cdef");
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_stops_after_bounded_transient_failures() {
        let responses = (0..=REMOTE_RANGE_MAX_RETRIES)
            .map(|_| MockHttpResponse {
                status: 206,
                content_range: Some("bytes 2-5/8"),
                body: b"cd",
                announced_length: 4,
                etag: "fixture-etag",
            })
            .collect();
        let (base, handle) = spawn_http_sequence(responses, "bytes=2-5");
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        let error = source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .unwrap_err();
        assert!(
            error.to_string().contains("Peer disconnected"),
            "unexpected terminal error: {error}"
        );
        handle.join().unwrap();
    }

    #[test]
    fn remote_range_reader_rejects_identity_change_without_retry() {
        let (base, handle) = spawn_http_sequence(
            vec![
                MockHttpResponse {
                    status: 206,
                    content_range: Some("bytes 2-5/8"),
                    body: b"cdef",
                    announced_length: 4,
                    etag: "fixture-etag-a",
                },
                MockHttpResponse {
                    status: 206,
                    content_range: Some("bytes 2-5/8"),
                    body: b"cdef",
                    announced_length: 4,
                    etag: "fixture-etag-b",
                },
            ],
            "bytes=2-5",
        );
        let source = test_remote_source(&base);
        let mut bytes = [0u8; 4];
        source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .unwrap();
        let error = source
            .read_range("model.safetensors", 2, &mut bytes, Some(8))
            .unwrap_err();
        assert!(
            error.to_string().contains("identity changed"),
            "unexpected identity error: {error}"
        );
        handle.join().unwrap();
    }

    fn source_tensor(bytes: &[u8], shape: Vec<u64>, dtype: &str) -> (NamedTempFile, SourceTensor) {
        let mut file = NamedTempFile::new().expect("temp source");
        file.write_all(bytes).expect("source bytes");
        file.as_file().sync_all().expect("sync source");
        let path = file.path().to_path_buf();
        let source = Arc::new(SourceShard {
            path: path.clone(),
            kind: SourceKind::Local {
                file: Arc::new(file.reopen().expect("reopen source")),
            },
            file_len: bytes.len() as u64,
            local_identity: Some(local_file_identity(&path).expect("source identity")),
        });
        (
            file,
            SourceTensor {
                name: "fixture.tensor".to_string(),
                dtype: dtype.to_string(),
                shape,
                data_start: 0,
                data_end: bytes.len() as u64,
                shard: source,
            },
        )
    }

    fn named_source(
        name: &str,
        bytes: &[u8],
        shape: Vec<u64>,
        dtype: &str,
    ) -> (NamedTempFile, SourceTensor) {
        let (file, mut tensor) = source_tensor(bytes, shape, dtype);
        tensor.name = name.to_string();
        (file, tensor)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn qwen4_publication_fallback_errno_classification() {
        assert!(renameat2_needs_hard_link_fallback(
            &io::Error::from_raw_os_error(libc::EINVAL)
        ));
        assert!(renameat2_needs_hard_link_fallback(
            &io::Error::from_raw_os_error(libc::ENOSYS)
        ));
        assert!(renameat2_needs_hard_link_fallback(
            &io::Error::from_raw_os_error(libc::EOPNOTSUPP)
        ));
        assert!(!renameat2_needs_hard_link_fallback(
            &io::Error::from_raw_os_error(libc::ENOENT)
        ));
        assert!(!renameat2_needs_hard_link_fallback(&io::Error::new(
            io::ErrorKind::Other,
            "missing errno",
        )));
    }

    #[test]
    fn qwen4_publication_publishes_complete_temp_without_overwrite() {
        let destination = tempdir().expect("destination tempdir");
        let temporary = destination.path().join(".fixture.tmp");
        let output = destination.path().join("fixture.mq4r");
        fs::write(&temporary, b"complete artifact").expect("temporary artifact");

        publish_qwen4(&temporary, &output).expect("publish artifact");

        assert_eq!(
            fs::read(&output).expect("read published artifact"),
            b"complete artifact"
        );
        assert!(!temporary.exists(), "temporary artifact remained");
    }

    #[test]
    fn qwen4_publication_refuses_existing_destination() {
        let destination = tempdir().expect("destination tempdir");
        let temporary = destination.path().join(".fixture.tmp");
        let output = destination.path().join("fixture.mq4r");
        fs::write(&temporary, b"new artifact").expect("temporary artifact");
        fs::write(&output, b"existing artifact").expect("existing artifact");

        let error = publish_qwen4(&temporary, &output).expect_err("replace was allowed");

        assert!(
            error
                .to_string()
                .contains("refusing to replace existing Qwen4 artifact"),
            "unexpected publication error: {error}"
        );
        assert_eq!(
            fs::read(&temporary).expect("read temporary artifact"),
            b"new artifact"
        );
        assert_eq!(
            fs::read(&output).expect("read existing artifact"),
            b"existing artifact"
        );
    }

    #[test]
    fn compact_transaction_removes_temp_after_terminal_source_failure() {
        let destination = tempdir().expect("destination tempdir");
        let output = destination.path().join("fixture.hfq");
        let (mut ple_file, ple) = named_source(
            "model.ple.ngram_embedding.shard_0.weight",
            &vec![0u8; (FLASH_NEXT_PINS.ple_row_width * 2) as usize],
            vec![1, FLASH_NEXT_PINS.ple_row_width],
            "BF16",
        );
        let (_resident_file, resident) =
            named_source("fixture.tensor", &[0, 0, 0, 0], vec![2], "BF16");
        let source_path = ple_file.path().to_path_buf();
        let source_identity = local_file_identity(&source_path).expect("source identity");
        let source = SourceSet::Local {
            paths: vec![source_path],
            identities: vec![source_identity],
        };
        ple_file
            .as_file_mut()
            .set_len(0)
            .expect("truncate source after identity seal");
        let options = Qwen4Options::compact_fixture(Path::new("unused"), &output);
        let error = write_compact_artifact(&options, &source, vec![ple, resident], &json!({}))
            .expect_err("truncated source must fail");
        assert!(
            error.to_string().contains("source identity changed"),
            "unexpected terminal error: {error}"
        );
        assert!(!output.exists(), "failed transaction published output");
        let leftovers: Vec<_> = fs::read_dir(destination.path())
            .expect("read destination")
            .map(|entry| entry.expect("destination entry").path())
            .collect();
        assert!(
            leftovers.is_empty(),
            "failed transaction left temporary artifacts: {leftovers:?}"
        );
    }

    fn focused_manifest_index() -> ManifestIndex {
        let mut required = BTreeMap::new();
        required.insert(
            "required.weight".to_string(),
            ManifestExpectation {
                shape: vec![2],
                role: ManifestRole::Bf16,
                is_mtp: false,
                ple_index: None,
            },
        );
        let mut aliases = BTreeMap::new();
        aliases.insert(
            "mtp.embed_tokens.weight".to_string(),
            ManifestExpectation {
                shape: vec![2],
                role: ManifestRole::Bf16,
                is_mtp: true,
                ple_index: None,
            },
        );
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "metadata.i64".to_string(),
            MetadataExpectation {
                role: I64Role::Multipliers,
                shape: vec![1],
            },
        );
        ManifestIndex {
            required,
            aliases,
            metadata,
            ple_names: BTreeMap::new(),
            manifest_order: HashMap::new(),
        }
    }

    #[test]
    fn manifest_inventory_rejects_missing_source_records() {
        let inventory = focused_manifest_index();
        let (_metadata_file, metadata) = named_source("metadata.i64", &[0; 8], vec![1], "I64");
        let error = validate_manifest_inventory_names(&[metadata], &inventory).unwrap_err();
        assert!(error.to_string().contains("missing 1 manifest records"));
    }

    #[test]
    fn manifest_inventory_rejects_duplicate_records() {
        let inventory = focused_manifest_index();
        let (_metadata_file, metadata) = named_source("metadata.i64", &[0; 8], vec![1], "I64");
        let (_first_file, first) = named_source("required.weight", &[0; 4], vec![2], "BF16");
        let (_second_file, second) = named_source("required.weight", &[0; 4], vec![2], "BF16");
        let error =
            validate_manifest_inventory_names(&[metadata, first, second], &inventory).unwrap_err();
        assert!(error
            .to_string()
            .contains("duplicate Qwen4 manifest source record"));
    }

    #[test]
    fn manifest_inventory_excludes_only_positive_vision_records() {
        let inventory = focused_manifest_index();
        let (_metadata_file, metadata) = named_source("metadata.i64", &[0; 8], vec![1], "I64");
        let (_required_file, required) = named_source("required.weight", &[0; 4], vec![2], "BF16");
        let (_vision_file, vision) =
            named_source("model.visual.patch_embed.weight", &[0; 2], vec![1], "BF16");
        validate_manifest_inventory_names(&[metadata, required, vision], &inventory).unwrap();
    }
    #[test]
    fn pinned_inventory_uses_333_positive_vision_names_and_1325_outputs() {
        let positive: Vec<String> = (0..FLASH_NEXT_PINS.vision_tensor_count)
            .map(|index| format!("model.visual.blocks.{index}.attn.weight"))
            .collect();
        assert_eq!(
            positive
                .iter()
                .filter(|name| is_vision_tensor(name))
                .count(),
            FLASH_NEXT_PINS.vision_tensor_count
        );
        for name in [
            "model.language_model.visual_projection.weight",
            "model.visualization.weight",
            "model.language_model.layers.0.attn.weight",
        ] {
            assert!(
                !is_vision_tensor(name),
                "misclassified non-vision name {name}"
            );
        }
        assert_eq!(
            FLASH_NEXT_PINS.source_tensor_count - FLASH_NEXT_PINS.vision_tensor_count,
            FLASH_NEXT_PINS.output_entry_count
        );
    }

    /// Successive primes at or above `base`, as upstream sizes the PLE head tables.
    fn successive_primes_from(base: i64, count: usize) -> Vec<i64> {
        let mut primes = Vec::with_capacity(count);
        let mut candidate = base;
        while primes.len() < count {
            if is_prime(candidate) {
                primes.push(candidate);
            }
            candidate += 1;
        }
        primes
    }

    fn prefix_offsets_of(sizes: &[i64]) -> Vec<i64> {
        sizes
            .iter()
            .scan(0i64, |sum, &size| {
                let offset = *sum;
                *sum += size;
                Some(offset)
            })
            .collect()
    }

    /// Qwen4-35B-A3B's PLE geometry (config.json: `ple_layer_ids` [2],
    /// `ple_embed_dim` 2048, `ple_conv_kernel_size` 4, `split_ngram_parts` 128,
    /// `heads_per_ngram` 8, `ngram_size` 3, `ngram_vocab_size_base` 10,000,000,
    /// `make_ngram_vocab_size_divisible_by` 512).
    fn moe_35b_ple_config() -> Qwen4PleConfig {
        Qwen4PleConfig::new(&[2], 2048, 4, 128, 8, 3, 10_000_000, 512, None)
            .expect("35B PLE geometry")
    }

    #[test]
    fn production_admission_arithmetic_is_derived_for_the_35b_checkpoint() {
        // 35B: 1,133 text records (three of them I64) + 333 vision tensors =
        // 1,466 file tensors across 33 shards.
        let admission = SourceAdmission::from_counts(33, 1_133, PLE_I64_RECORD_COUNT, 333).unwrap();
        assert_eq!(
            admission,
            SourceAdmission {
                shard_count: 33,
                source_tensor_count: 1_466,
                bf16_tensor_count: 1_463,
                i64_tensor_count: 3,
                vision_tensor_count: 333,
                output_entry_count: 1_133,
            }
        );
        admission.validate_output(1_133).unwrap();
        assert!(admission.validate_output(1_325).is_err());

        // The same derivation reproduces every Flash-Next pin ...
        let flash = SourceAdmission::from_counts(131, 1_325, 3, 333).unwrap();
        assert_eq!(
            flash.source_tensor_count,
            FLASH_NEXT_PINS.source_tensor_count
        );
        assert_eq!(flash.bf16_tensor_count, FLASH_NEXT_PINS.bf16_tensor_count);
        FLASH_NEXT_PINS
            .check(&flash, &ModelGeometry::flash_next())
            .unwrap();
        // ... and the checked case refuses a source that is not that checkpoint.
        let error = FLASH_NEXT_PINS
            .check(&admission, &ModelGeometry::flash_next())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("safetensors shards 33 (pinned 131)"),
            "{error}"
        );
        assert!(
            error.contains("source tensors 1466 (pinned 1658)"),
            "{error}"
        );
        assert!(admission.validate_output(0).is_err());
        assert!(SourceAdmission::from_counts(1, 2, 3, 0).is_err());
    }

    #[test]
    fn derived_inventory_census_rejects_a_count_mismatch() {
        // Two text records (one BF16, one I64) and one vision tensor.
        let admission = SourceAdmission::from_counts(1, 2, 1, 1).unwrap();
        let (_text_file, text) =
            named_source("model.language_model.weight", &[0; 4], vec![2], "BF16");
        let (_i64_file, i64_record) = named_source("x.layer_multipliers", &[0; 8], vec![1], "I64");
        let (_vision_file, vision) =
            named_source("model.visual.patch_embed.weight", &[0; 2], vec![1], "BF16");
        admission
            .validate_inventory(&[text.clone(), i64_record.clone(), vision])
            .unwrap();
        let error = admission
            .validate_inventory(&[text.clone(), i64_record.clone()])
            .unwrap_err()
            .to_string();
        assert!(error.contains("exactly 3 source tensors"), "{error}");
        let (_extra_file, extra) =
            named_source("model.language_model.other", &[0; 4], vec![2], "BF16");
        let error = admission
            .validate_inventory(&[text, i64_record, extra])
            .unwrap_err()
            .to_string();
        assert!(error.contains("vision tensors"), "{error}");
    }

    #[test]
    fn vision_tensor_count_is_derived_from_the_declared_depth() {
        assert_eq!(
            vision_tensor_count(&json!({"vision_config": {"depth": 27}})).unwrap(),
            FLASH_NEXT_PINS.vision_tensor_count
        );
        assert_eq!(
            vision_tensor_count(&json!({"language_model_only": true})).unwrap(),
            0
        );
        assert_eq!(
            vision_tensor_count(&json!({"vision_config": null})).unwrap(),
            0
        );
        assert!(vision_tensor_count(&json!({"vision_config": {"width": 1}})).is_err());
    }

    #[test]
    fn ple_geometry_for_35b_comes_from_the_config() {
        let config = moe_35b_ple_config();
        let sizes = successive_primes_from(10_000_000, 16);
        let valid_rows = sizes.iter().sum::<i64>() as u64;
        assert_eq!(config.valid_rows, valid_rows);
        assert_eq!(config.padded_rows, 160_003_584);
        assert_eq!(config.padded_rows, valid_rows.div_ceil(512) * 512);
        let geometry = PleGeometry::from_config(&config).unwrap();
        assert_eq!(
            (
                geometry.shard_count,
                geometry.shard_rows,
                geometry.row_width,
                geometry.head_count,
                geometry.padding_multiple
            ),
            (128, 1_250_028, 128, 16, 512)
        );
        assert_eq!(geometry.physical_rows().unwrap(), 128 * 1_250_028);
        assert_eq!(geometry.physical_rows().unwrap(), 160_003_584);
        assert_eq!(geometry.encoded_row_bytes(), 136);
        geometry
            .check_shard_shape("shard", &[1_250_028, 128])
            .unwrap();
        assert!(geometry
            .check_shard_shape("shard", &[2_500_012, 160])
            .is_err());

        let offsets = prefix_offsets_of(&sizes);
        assert_eq!(
            validate_ple_metadata(&[3, 5, 7], &sizes, &offsets, &geometry).unwrap(),
            valid_rows
        );
        let error = validate_ple_metadata(&[3, 5, 7], &sizes[..8], &offsets[..8], &geometry)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires 16 vocab sizes"), "{error}");
        // A different prime for the last head is arithmetically consistent but
        // is not the config's hash geometry.
        let mut tampered = sizes.clone();
        tampered[15] = successive_primes_from(sizes[15] + 1, 1)[0];
        let error = validate_ple_metadata(
            &[3, 5, 7],
            &tampered,
            &prefix_offsets_of(&tampered),
            &geometry,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("PLE hash metadata"), "{error}");

        // The reopened artifact's PLE object is checked against the same
        // geometry, not the Flash-Next numbers.
        let metadata = json!({
            "arch_id": 16,
            "qwen4_ple": {
                "version": 1,
                "multipliers": [3, 5, 7],
                "head_vocab_sizes": sizes,
                "head_offsets": offsets,
                "padded_rows": 160_003_584u64,
            }
        });
        validate_reopened_metadata(&metadata, &geometry).unwrap();
        assert!(validate_reopened_metadata(&metadata, &PleGeometry::flash_next()).is_err());
        validate_output_entry_len(
            "x.ngram_heads_offsets",
            QWEN4_I64_QUANT_TYPE,
            &[16],
            128,
            &geometry,
        )
        .unwrap();
        assert!(validate_output_entry_len(
            "x.ngram_heads_offsets",
            QWEN4_I64_QUANT_TYPE,
            &[8],
            64,
            &geometry
        )
        .is_err());
    }

    #[test]
    fn ple_row_width_must_tile_the_q8f16_block() {
        assert!(PleGeometry::new(128, 1_250_028, 128, 16, 512, None).is_ok());
        let error = PleGeometry::new(128, 1_250_028, 100, 16, 512, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("multiple of the Q8F16 block"), "{error}");
        assert!(PleGeometry::new(128, 1_250_028, 0, 16, 512, None).is_err());
        assert_eq!(PleGeometry::flash_next().encoded_row_bytes(), 170);
    }

    #[test]
    fn moe_geometry_for_35b_comes_from_the_config() {
        let moe = MoeGeometry::new(256, 8, 2048, 512).unwrap();
        assert_eq!(moe.expert_shape(ExpertKind::GateUp), [256, 1024, 2048]);
        assert_eq!(moe.expert_shape(ExpertKind::Down), [256, 2048, 512]);
        moe.check_expert_shape("gate_up", ExpertKind::GateUp, &[256, 1024, 2048])
            .unwrap();
        moe.check_expert_shape("down", ExpertKind::Down, &[256, 2048, 512])
            .unwrap();
        assert!(moe
            .check_expert_shape("gate_up", ExpertKind::GateUp, &[256, 1280, 2048])
            .is_err());
        // gate/up stays MQ4G256V2 and down stays MQ4G128V2, exactly as the
        // Flash-Next recipe, even though the 35B down K = 512 would also tile
        // into 256-groups.
        assert_eq!(
            quantized_data_len_for_dtype(DType::MQ4G256V2, 256 * 1024, 2048).unwrap(),
            256 * 1024 * (2048 / 256) * MQ4G256V2_GROUP_BYTES
        );
        assert_eq!(
            quantized_data_len_for_dtype(DType::MQ4G128V2, 256 * 2048, 512).unwrap(),
            256 * 2048 * (512 / 128) * MQ4G128V2_GROUP_BYTES
        );
        let error = MoeGeometry::new(256, 8, 2000, 512).unwrap_err().to_string();
        assert!(
            error.contains("not a multiple of its group size 256"),
            "{error}"
        );
        let error = MoeGeometry::new(256, 8, 2048, 200).unwrap_err().to_string();
        assert!(
            error.contains("not a multiple of its group size 128"),
            "{error}"
        );
        assert!(MoeGeometry::new(256, 300, 2048, 512).is_err());
        assert_eq!(
            FLASH_NEXT_PINS.moe_geometry(),
            MoeGeometry::new(512, 10, 2560, 640).unwrap()
        );
    }

    #[test]
    fn local_shard_count_comes_from_the_index_and_requires_every_named_shard() {
        let dir = tempdir().expect("source directory");
        let shard = |index: u32| format!("model-0000{index}-of-00003.safetensors");
        let index = json!({"weight_map": {
            "a": shard(1), "b": shard(2), "c": shard(3), "d": shard(1),
        }});
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            index.to_string(),
        )
        .expect("index");
        for name in [shard(1), shard(3)] {
            fs::write(dir.path().join(name), b"x").expect("shard");
        }
        let source = source_paths(dir.path()).expect("source paths");
        let error = validate_source_shards(&source).unwrap_err().to_string();
        assert!(error.contains(&shard(2)), "{error}");
        assert!(error.contains("names 3 safetensors shards"), "{error}");

        fs::write(dir.path().join(shard(2)), b"x").expect("shard");
        let source = source_paths(dir.path()).expect("source paths");
        assert_eq!(validate_source_shards(&source).unwrap(), 3);

        fs::write(dir.path().join("stray.safetensors"), b"x").expect("stray shard");
        let source = source_paths(dir.path()).expect("source paths");
        let error = validate_source_shards(&source).unwrap_err().to_string();
        assert!(error.contains("stray.safetensors"), "{error}");

        // Without an index a local source is as large as what is on disk.
        let bare = tempdir().expect("bare directory");
        fs::write(bare.path().join("a.safetensors"), b"x").expect("shard");
        fs::write(bare.path().join("b.safetensors"), b"x").expect("shard");
        let source = source_paths(bare.path()).expect("source paths");
        assert_eq!(validate_source_shards(&source).unwrap(), 2);
    }

    fn tokenizer_fixture(extra_token: &str) -> String {
        serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "<|startoftext|>": 1,
                    "<|endoftext|>": 2,
                    extra_token: 3,
                    "i": 4,
                    "\u{2581}": 5
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<|startoftext|>", "special": true},
                {"id": 2, "content": "<|endoftext|>", "special": true}
            ]
        })
        .to_string()
    }

    fn write_under(dir: &Path, relative: &str, contents: &str) {
        let path = dir.join(relative);
        fs::create_dir_all(path.parent().expect("parent")).expect("create directory");
        fs::write(path, contents).expect("write fixture file");
    }

    #[test]
    fn tokenizer_lookup_prefers_top_level_files_and_falls_back_to_tokenizer_compat() {
        // Qwen4-35B-A3B layout: only the converted tokenizer lives under
        // tokenizer-compat/; tokenizer_config.json / generation_config.json
        // are top-level and the top-level config stays the base.
        let compat_only = tempdir().expect("35B-style source");
        write_under(compat_only.path(), "model.safetensors", "fixture");
        write_under(
            compat_only.path(),
            "tokenizer-compat/tokenizer.json",
            &tokenizer_fixture("c"),
        );
        write_under(
            compat_only.path(),
            "tokenizer-compat/chat_template.jinja",
            "compat-template",
        );
        write_under(
            compat_only.path(),
            "tokenizer-compat/tokenizer_config.json",
            r#"{"from":"compat"}"#,
        );
        write_under(
            compat_only.path(),
            "tokenizer_config.json",
            r#"{"from":"top"}"#,
        );
        write_under(
            compat_only.path(),
            "generation_config.json",
            r#"{"eos_token_id":[2,1]}"#,
        );
        let source = source_paths(compat_only.path()).expect("source paths");
        let metadata = load_tokenizer_metadata(&source).expect("compat tokenizer");
        assert_eq!(metadata.tokenizer, tokenizer_fixture("c"));
        let config = metadata.tokenizer_config.expect("tokenizer config");
        assert_eq!(config["from"], "top");
        assert_eq!(config["chat_template"], "compat-template");
        assert_eq!(
            metadata.generation_config.expect("generation config")["eos_token_id"],
            json!([2, 1])
        );

        // Flash-Next layout: top-level files win over a compat directory.
        let top_level = tempdir().expect("Flash-Next-style source");
        write_under(top_level.path(), "model.safetensors", "fixture");
        write_under(top_level.path(), "tokenizer.json", &tokenizer_fixture("t"));
        write_under(top_level.path(), "chat_template.jinja", "top-template");
        write_under(
            top_level.path(),
            "tokenizer-compat/tokenizer.json",
            &tokenizer_fixture("c"),
        );
        write_under(
            top_level.path(),
            "tokenizer-compat/chat_template.jinja",
            "compat-template",
        );
        write_under(
            top_level.path(),
            "tokenizer-compat/tokenizer_config.json",
            r#"{"from":"compat"}"#,
        );
        let source = source_paths(top_level.path()).expect("source paths");
        let metadata = load_tokenizer_metadata(&source).expect("top-level tokenizer");
        assert_eq!(metadata.tokenizer, tokenizer_fixture("t"));
        let config = metadata
            .tokenizer_config
            .expect("compat config is the fallback");
        assert_eq!(config["from"], "compat");
        assert_eq!(config["chat_template"], "top-template");

        // Neither location: the error names both paths.
        let missing = tempdir().expect("tokenizer-less source");
        write_under(missing.path(), "model.safetensors", "fixture");
        let source = source_paths(missing.path()).expect("source paths");
        let error = load_tokenizer_metadata(&source).unwrap_err().to_string();
        assert!(
            error.contains(&missing.path().join("tokenizer.json").display().to_string()),
            "{error}"
        );
        assert!(
            error.contains(
                &missing
                    .path()
                    .join("tokenizer-compat")
                    .join("tokenizer.json")
                    .display()
                    .to_string()
            ),
            "{error}"
        );
    }

    #[test]
    fn artifact_model_type_is_the_source_configs_own() {
        assert_eq!(
            source_model_type(Some(&json!({"model_type": "qwen4_moe"}))),
            "qwen4_moe"
        );
        assert_eq!(
            source_model_type(Some(&json!({"model_type": "qwen4_exp"}))),
            "qwen4_exp"
        );
        assert_eq!(source_model_type(Some(&json!({}))), "qwen4_exp");
        assert_eq!(source_model_type(None), "qwen4_exp");
        let ple = PleMetadata {
            multipliers: vec![3, 5, 7],
            vocab_sizes: vec![127; 16],
            prefix_offsets: (0..16).map(|index| index * 127).collect(),
        };
        let document = build_metadata_document(
            Some(&json!({"model_type": "qwen4_moe"})),
            json!({}),
            json!({}),
            &ple,
            &PleGeometry::flash_next(),
            None,
        )
        .expect("metadata document");
        let root: Value = serde_json::from_str(&document).expect("metadata object");
        assert_eq!(root["model_type"], "qwen4_moe");
        assert_eq!(root["config"]["model_type"], "qwen4_moe");
    }

    #[test]
    fn manifest_inventory_does_not_require_tied_alias_source() {
        let inventory = focused_manifest_index();
        let (_metadata_file, metadata) = named_source("metadata.i64", &[0; 8], vec![1], "I64");
        let (_required_file, required) = named_source("required.weight", &[0; 4], vec![2], "BF16");
        validate_manifest_inventory_names(&[metadata.clone(), required.clone()], &inventory)
            .unwrap();
        let (_alias_file, alias) =
            named_source("mtp.embed_tokens.weight", &[0; 4], vec![2], "BF16");
        validate_manifest_inventory_names(&[metadata, required, alias], &inventory).unwrap();
    }

    #[test]
    fn manifest_source_dtype_is_bf16_even_when_output_role_is_quantized() {
        let expected = ManifestExpectation {
            shape: vec![2, 2, 2],
            role: ManifestRole::GateUp(DType::MFP4G32E8SOA),
            is_mtp: false,
            ple_index: None,
        };
        let (_source_file, source) = named_source("gate_up", &[0; 16], vec![2, 2, 2], "BF16");
        validate_manifest_source(&source, &expected).unwrap();
        let (_output_file, output) = named_source("gate_up", &[0; 16], vec![2, 2, 2], "MQ4G256V2");
        let error = validate_manifest_source(&output, &expected).unwrap_err();
        assert!(error.to_string().contains("expected source BF16"));
    }

    #[test]
    fn qwen4_expert_and_trunk_geometry_follow_the_declared_tiers() {
        let moe = FLASH_NEXT_PINS.moe_geometry();
        // Routed experts: rank-3 blocks flattened to rows-by-K at the group
        // geometry their declared tier uses.
        let gate_up_rows = moe.experts * moe.gate_up_rows;
        assert_eq!(
            quantized_data_len_for_dtype(DType::MQ4G256V2, gate_up_rows, moe.hidden).unwrap(),
            gate_up_rows * (moe.hidden / 256) * MQ4G256V2_GROUP_BYTES
        );
        let down_rows = moe.experts * moe.hidden;
        assert_eq!(
            quantized_data_len_for_dtype(DType::MQ4G128V2, down_rows, moe.down_k).unwrap(),
            down_rows * (moe.down_k / 128) * MQ4G128V2_GROUP_BYTES
        );

        // The E8 lattice format remains a producer capability, and its geometry
        // is `16 + pad16(K/32) + (K/32) * 16` bytes per row.  It is a capability
        // the routed down projection cannot use: the codec rotates and encodes
        // in 256-wide FWHT segments (`groups_per_row = K / 256` in the kernels),
        // and `moe_intermediate_size = 640` is not a multiple of 256.  That is a
        // refusal with a message, not a panic inside the encoder.
        assert_eq!(
            quantized_data_len_for_dtype(DType::MFP4G32E8SOA, 4, moe.hidden).unwrap(),
            4 * (16 + 80 + 80 * 16)
        );
        let refused = quantized_data_len_for_dtype(DType::MFP4G32E8SOA, 4, moe.down_k)
            .expect_err("K = 640 is not one FWHT-256 segment");
        assert!(
            refused.to_string().contains("multiple of 256"),
            "the refusal must name the alignment it needs: {refused}"
        );
        assert!(quantized_data_len_for_dtype(DType::MFP4G32E8SOA, 1, 128).is_err());

        // Rank-2 trunk matrices are eight-bit blocks and carry any K.
        assert_eq!(
            quantized_data_len_for_dtype(DType::Q8_0, 2, 129).unwrap(),
            2 * 5 * Q8F16_BLOCK_BYTES
        );
        assert!(moe
            .check_expert_shape("gate_up", ExpertKind::GateUp, &[512, 1280, 2559])
            .is_err());
    }
    #[test]
    fn compact_plan_preserves_nonexpert_bf16_and_quantizes_only_rank3_experts() {
        let (_ple_file, ple) = named_source(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            &vec![0u8; FLASH_NEXT_PINS.ple_row_width as usize * 2],
            vec![1, FLASH_NEXT_PINS.ple_row_width],
            "BF16",
        );
        let (_q_file, q_proj) = named_source(
            "model.language_model.layers.0.self_attn.q_proj.weight",
            &vec![0u8; 2 * 256 * 2],
            vec![2, 256],
            "BF16",
        );
        let (_shared_file, shared_up) = named_source(
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
            &vec![0u8; 2 * 256 * 2],
            vec![2, 256],
            "BF16",
        );
        let (_gate_file, gate_up) = named_source(
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            &vec![0u8; 2 * 2 * 256 * 2],
            vec![2, 2, 256],
            "BF16",
        );
        let (_down_file, down) = named_source(
            "mtp.layers.0.mlp.experts.down_proj",
            &vec![0u8; 2 * 2 * 128 * 2],
            vec![2, 2, 128],
            "BF16",
        );

        let plan = plan_compact_entries(vec![ple, q_proj, shared_up, gate_up, down], 2)
            .expect("compact plan");
        let entry = |name: &str| {
            plan.entries
                .iter()
                .find(|entry| entry.name == name)
                .unwrap_or_else(|| panic!("missing planned entry {name}"))
        };

        for name in [
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        ] {
            let entry = entry(name);
            assert_eq!(entry.kind, EntryKind::Bf16, "{name} plan kind");
            assert_eq!(entry.quant_type, 16, "{name} quant type");
            assert_eq!(entry.group_size, 0, "{name} group size");
            assert_eq!(entry.data_len, 2 * 256 * 2, "{name} byte count");
        }

        // PLE shards are external rows and are quantized on write: one 160-value
        // row is five Q8F16 blocks, however many rows the fixture has.
        let ple =
            entry("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
        assert_eq!(ple.kind, EntryKind::Ple);
        assert_eq!(ple.quant_type, Q8F16_QUANT_TYPE);
        assert_eq!(ple.group_size, Q8F16_BLOCK_SIZE as u32);
        assert_eq!(ple.data_len, PleGeometry::flash_next().encoded_row_bytes());
        assert_eq!(PleGeometry::flash_next().encoded_row_bytes(), 170);

        // Rank-3 experts flatten to four rows of K=256 and carry the tiers the
        // manifest declares for their roles: gate/up takes the aligned-K group
        // (136 B per 256 weights), and a K the aligned group cannot carry falls
        // to the row-local 68 B per 128.
        let gate_up = entry("model.language_model.layers.0.mlp.experts.gate_up_proj");
        assert_eq!(gate_up.kind, EntryKind::Quant(DType::MQ4G256V2));
        assert_eq!(gate_up.quant_type, MQ4G256V2_QUANT_TYPE);
        assert_eq!(gate_up.group_size, MQ4G256V2_GROUP_SIZE as u32);
        assert_eq!(gate_up.data_len, 4 * MQ4G256V2_GROUP_BYTES);

        let down = entry("mtp.layers.0.mlp.experts.down_proj");
        assert_eq!(down.kind, EntryKind::Quant(DType::MQ4G128V2));
        assert_eq!(down.quant_type, MQ4G128V2_QUANT_TYPE);
        assert_eq!(down.group_size, MQ4G128V2_GROUP_SIZE as u32);
        assert_eq!(down.data_len, 4 * MQ4G128V2_GROUP_BYTES);
        assert_eq!(plan.expert_entries, 2);
    }
    #[test]
    fn production_chunk_budget_covers_pinned_gate_up_and_rejects_oversized_values() {
        let rows = MAX_ROW_CHUNK as u64;
        let hidden = FLASH_NEXT_PINS.hidden_width;
        let row_bytes = hidden.checked_mul(2).unwrap();
        let raw_bytes = rows.checked_mul(row_bytes).unwrap();
        let value_bytes = rows
            .checked_mul(hidden)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>() as u64))
            .unwrap();
        let encoded_bytes =
            quantized_data_len_for_dtype(DType::MFP4G32E8SOA, rows, hidden).unwrap();
        let worst = raw_bytes
            .checked_add(value_bytes)
            .and_then(|bytes| bytes.checked_add(encoded_bytes))
            .unwrap();

        assert_eq!(MAX_CHUNK_BYTES, 96 * 1024 * 1024);
        assert_eq!(raw_bytes, 20_971_520);
        assert_eq!(value_bytes, 41_943_040);
        // E8 SoA at K = 2560: 16 B header + 80 scale bytes + 80 * 16 B codewords.
        assert_eq!(encoded_bytes, rows * (16 + 80 + 80 * 16));
        assert_eq!(encoded_bytes, 5_636_096);
        assert_eq!(worst, 68_550_656);
        assert!(worst < MAX_CHUNK_BYTES);

        let mut tracker = ScratchTracker::default();
        tracker
            .observe(
                usize::try_from(raw_bytes).unwrap(),
                usize::try_from(value_bytes).unwrap(),
                usize::try_from(encoded_bytes).unwrap(),
            )
            .unwrap();
        assert_eq!(tracker.high_water, worst);

        let mut over_cap = ScratchTracker::default();
        assert!(over_cap
            .observe(usize::try_from(MAX_CHUNK_BYTES).unwrap(), 1, 0)
            .is_err());
        assert!(validate_row_chunk(MAX_ROW_CHUNK).is_ok());
        assert!(validate_row_chunk(MAX_ROW_CHUNK + 1).is_err());
        assert!(validate_row_chunk(0).is_err());
    }
    #[test]
    fn production_chunk_budget_splits_pinned_qsa_o_projection_exactly() {
        // The pinned q_proj width is 24 heads * 256 head_dim = 6,144.
        // o_proj is [hidden=2,560, q_width=6,144], so the old single
        // chunk exceeded the aggregate raw+F32+encoded scratch bound.
        let rows = FLASH_NEXT_PINS.hidden_width;
        let k = 24 * 256;
        let dtype = DType::Q8_0;
        let unsplit = chunk_scratch_bytes(dtype, rows, k).unwrap();
        assert_eq!(unsplit, 111_083_520);
        assert!(unsplit > MAX_CHUNK_BYTES);

        let bounded_rows = bounded_rows_for_scratch(dtype, k, rows).unwrap();
        assert_eq!(bounded_rows, 2_319);
        let bounded = chunk_scratch_bytes(dtype, bounded_rows, k).unwrap();
        assert_eq!(bounded, 100_626_048);
        assert!(bounded <= MAX_CHUNK_BYTES);
        assert!(chunk_scratch_bytes(dtype, bounded_rows + 1, k).unwrap() > MAX_CHUNK_BYTES);

        let raw_bytes = bounded_rows.checked_mul(k).unwrap().checked_mul(2).unwrap();
        let value_bytes = bounded_rows
            .checked_mul(k)
            .unwrap()
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .unwrap();
        let encoded_bytes = quantized_data_len_for_dtype(dtype, bounded_rows, k).unwrap();
        let mut tracker = ScratchTracker::default();
        tracker
            .observe(
                usize::try_from(raw_bytes).unwrap(),
                usize::try_from(value_bytes).unwrap(),
                usize::try_from(encoded_bytes).unwrap(),
            )
            .unwrap();
        assert_eq!(tracker.high_water, bounded);
    }

    #[test]
    fn qwen4_metadata_initializes_embedded_tokenizer() {
        let tokenizer_json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "<|startoftext|>": 1,
                    "<|endoftext|>": 2,
                    "h": 3,
                    "i": 4,
                    "\u{2581}": 5
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<|startoftext|>", "special": true},
                {"id": 2, "content": "<|endoftext|>", "special": true}
            ]
        })
        .to_string();
        let ple = PleMetadata {
            multipliers: vec![3, 5, 7],
            vocab_sizes: vec![127; PleGeometry::flash_next().head_count],
            prefix_offsets: (0..PleGeometry::flash_next().head_count)
                .map(|index| (index * 127) as i64)
                .collect(),
        };
        let plan = EntryPlan {
            entries: Vec::new(),
            ple_metadata: None,
            row_chunk: 1,
            resident_entries: 0,
            expert_entries: 0,
            resident_bytes: 0,
            external_ple_bytes: 0,
            ple_shards: 0,
            geometry: ModelGeometry::flash_next(),
        };
        let tokenizer = TokenizerMetadata {
            tokenizer: tokenizer_json.clone(),
            tokenizer_config: Some(serde_json::json!({"add_bos_token": true})),
            generation_config: Some(serde_json::json!({
                "bos_token_id": 1,
                "eos_token_id": 2
            })),
        };
        let metadata_json =
            build_metadata(None, &plan, &ple, Some(&tokenizer)).expect("metadata JSON");
        let metadata: Value = serde_json::from_str(&metadata_json).expect("metadata object");
        assert_eq!(
            metadata.get("tokenizer").and_then(Value::as_str),
            Some(tokenizer_json.as_str())
        );
        let runtime_tokenizer =
            hipfire_runtime::tokenizer::Tokenizer::from_hfq_metadata(&metadata_json)
                .expect("embedded tokenizer initializes");
        assert_eq!(runtime_tokenizer.bos_id, 1);
        assert_eq!(runtime_tokenizer.eos_id, 2);
        assert_eq!(runtime_tokenizer.encode("hi").first().copied(), Some(1));
    }

    #[test]
    fn qwen4_source_metadata_loads_tokenizer_and_sidecars() {
        let dir = tempdir().expect("source directory");
        std::fs::write(dir.path().join("model.safetensors"), b"fixture").expect("source shard");
        let tokenizer_json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "<|startoftext|>": 1,
                    "<|endoftext|>": 2,
                    "h": 3,
                    "i": 4,
                    "\u{2581}": 5
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<|startoftext|>", "special": true},
                {"id": 2, "content": "<|endoftext|>", "special": true}
            ]
        })
        .to_string();
        std::fs::write(dir.path().join("tokenizer.json"), &tokenizer_json).expect("tokenizer");
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"add_bos_token":true}"#,
        )
        .expect("tokenizer config");
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"bos_token_id":1,"eos_token_id":2}"#,
        )
        .expect("generation config");
        std::fs::write(dir.path().join("chat_template.jinja"), "{{ bos_token }}")
            .expect("chat template");

        let source = source_paths(dir.path()).expect("source paths");
        let metadata = load_tokenizer_metadata(&source).expect("tokenizer metadata");
        assert_eq!(metadata.tokenizer, tokenizer_json);
        assert_eq!(
            metadata
                .tokenizer_config
                .as_ref()
                .and_then(|config| config.get("chat_template"))
                .and_then(Value::as_str),
            Some("{{ bos_token }}")
        );
        assert_eq!(
            metadata
                .generation_config
                .as_ref()
                .and_then(|config| config.get("bos_token_id"))
                .and_then(Value::as_u64),
            Some(1)
        );
        let envelope = serde_json::json!({
            "tokenizer": metadata.tokenizer,
            "tokenizer_config": metadata.tokenizer_config,
            "generation_config": metadata.generation_config,
        })
        .to_string();
        let tokenizer = hipfire_runtime::tokenizer::Tokenizer::from_hfq_metadata(&envelope)
            .expect("runtime tokenizer");
        assert_eq!(tokenizer.bos_id, 1);
        assert_eq!(tokenizer.eos_id, 2);
    }

    #[test]
    fn pinned_output_prediction_is_exact_before_payload_reads() {
        let pins = FLASH_NEXT_PINS;
        assert_eq!(
            pins.source_tensor_count - pins.vision_tensor_count,
            pins.output_entry_count
        );
        let data_start = 32 + pins.metadata_bytes + pins.index_bytes;
        assert_eq!(data_start, 120_450);
        let data_offset = (data_start + 4_095) & !4_095;
        assert_eq!(data_offset, 122_880);
        // Two tier changes separate the pinned checkpoint's stored size from its
        // source payload: the Q8 trunk matrices (3,759,329,280 B below the
        // previously pinned tiers) and the PLE row tier, whose 128 shards of
        // 2,500,012 rows are written as Q8F16 rows (170 B) instead of BF16 rows
        // (320 B).
        let trunk_saved = 3_759_329_280u64;
        let ple = PleGeometry::flash_next();
        let ple_saved = (ple.shard_count as u64)
            .checked_mul(ple.shard_rows)
            .and_then(|rows| rows.checked_mul(ple.row_width * 2 - ple.encoded_row_bytes()))
            .expect("PLE saving");
        assert_eq!(ple_saved, 48_000_230_400);
        assert_eq!(
            data_offset + pins.payload_bytes - trunk_saved - ple_saved,
            pins.predicted_output_bytes
        );
    }

    #[test]
    fn ple_suffix_sort_is_numeric_not_lexical() {
        let mut names = [
            "model.ple.ngram_embedding.shard_10.weight",
            "model.ple.ngram_embedding.shard_2.weight",
            "model.ple.ngram_embedding.shard_0.weight",
        ];
        names.sort_by_key(|name| ple_shard_index(name).unwrap());
        assert_eq!(names[0], "model.ple.ngram_embedding.shard_0.weight");
        assert_eq!(names[1], "model.ple.ngram_embedding.shard_2.weight");
        assert_eq!(names[2], "model.ple.ngram_embedding.shard_10.weight");
    }

    #[test]
    fn bf16_stream_preserves_source_bytes() {
        let bytes = [0x00, 0x3f, 0x80, 0xbf, 0x34, 0x12, 0xff, 0x7f];
        let (_file, tensor) = source_tensor(&bytes, vec![2, 2], "BF16");
        let mut output = Vec::new();
        let mut scratch = ScratchTracker::default();
        stream_raw_rows(&tensor, 2, 2, 1, &mut scratch, &mut output).unwrap();
        assert_eq!(output, bytes);
    }

    /// The production PLE rasterization for a fixture: every source BF16 row
    /// decoded to f32 and quantized with the production encoder, in row order.
    /// Tests compare against this so row order and chunk boundaries are what is
    /// under test, not the encoder internals.
    fn expected_ple_q8_bytes(bytes: &[u8], rows: u64) -> Vec<u8> {
        let geometry = PleGeometry::flash_next();
        let row_bytes = geometry.row_width as usize * 2;
        let mut out = Vec::with_capacity(rows as usize * geometry.encoded_row_bytes() as usize);
        for row in 0..rows as usize {
            let mut values = vec![0f32; geometry.row_width as usize];
            decode_bf16(&bytes[row * row_bytes..(row + 1) * row_bytes], &mut values)
                .expect("decode fixture PLE row");
            out.extend_from_slice(&quantize_q8f16(&values));
        }
        out
    }

    #[test]
    fn external_ple_stream_uses_bounded_ranges_and_reduces_request_count() {
        let ple = PleGeometry::flash_next();
        let row_bytes = ple.row_width * 2;
        let rows = EXTERNAL_PLE_ROW_CHUNK as u64 + 1;
        let total = rows.checked_mul(row_bytes).expect("fixture length");
        let max_range_bytes = (EXTERNAL_PLE_ROW_CHUNK as u64)
            .checked_mul(row_bytes)
            .expect("range length");
        let requests_per_shard = ple.shard_rows.div_ceil(EXTERNAL_PLE_ROW_CHUNK as u64);
        let default_requests_per_shard = ple.shard_rows.div_ceil(DEFAULT_ROW_CHUNK as u64);
        assert_eq!(max_range_bytes, 20 * 1024 * 1024);
        assert_eq!(requests_per_shard, 39);
        assert_eq!(default_requests_per_shard, 611);
        assert_eq!(
            ple.shard_count * requests_per_shard as usize,
            4_992,
            "all external PLE shards use the larger raw range"
        );
        assert_eq!(
            ple.shard_count * default_requests_per_shard as usize,
            78_208,
            "the old 4096-row request count remains the comparison baseline"
        );

        let (base, handle) = spawn_http_range_counter(total, 2);
        let remote = Arc::new(test_remote_source(&base));
        let path = "model.safetensors".to_string();
        let tensor = SourceTensor {
            name: "model.ple.ngram_embedding.shard_0.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![rows, ple.row_width],
            data_start: 0,
            data_end: total,
            shard: Arc::new(SourceShard {
                path: PathBuf::from(&path),
                kind: SourceKind::Remote {
                    source: Arc::clone(&remote),
                    path,
                },
                file_len: total,
                local_identity: None,
            }),
        };
        let entry = PlannedEntry {
            source: tensor,
            name: "model.ple.ngram_embedding.shard_0.weight".to_string(),
            quant_type: Q8F16_QUANT_TYPE,
            shape: vec![rows as u32, ple.row_width as u32],
            group_size: Q8F16_BLOCK_SIZE as u32,
            data_len: rows * ple.encoded_row_bytes(),
            kind: EntryKind::Ple,
        };
        let mut scratch = ScratchTracker::default();
        let mut output = Vec::with_capacity(entry.data_len as usize);
        stream_entry(
            &entry,
            DEFAULT_ROW_CHUNK,
            &[],
            &[],
            &[],
            &[],
            &mut scratch,
            &mut output,
        )
        .expect("external PLE stream");
        let source: Vec<u8> = (0..total).map(|offset| (offset % 251) as u8).collect();
        let expected = expected_ple_q8_bytes(&source, rows);
        assert_eq!(
            output, expected,
            "quantized rows must be written in source row order"
        );
        assert_eq!(output.len() as u64, entry.data_len);
        // One bounded pass holds the BF16 read, its f32 decode, and the Q8F16
        // encode for every row of the chunk.
        let chunk_rows = rows.min(EXTERNAL_PLE_ROW_CHUNK as u64);
        assert_eq!(
            scratch.high_water,
            chunk_rows * (ple.row_width * 2 + ple.row_width * 4 + ple.encoded_row_bytes())
        );

        let ranges = handle.join().expect("range counter");
        assert_eq!(
            ranges,
            vec![(0, max_range_bytes - 1), (max_range_bytes, total - 1)]
        );
        assert_eq!(
            ranges.iter().map(|(start, end)| end - start + 1).max(),
            Some(max_range_bytes)
        );
    }

    #[test]
    fn external_ple_stream_preserves_artifact_bytes_and_plan() {
        let rows: u32 = 3;
        let geometry = PleGeometry::flash_next();
        let row_bytes = geometry.row_width as usize * 2;
        let bytes: Vec<u8> = (0..(rows as usize) * row_bytes)
            .map(|offset| (offset % 251) as u8)
            .collect();
        let (_file, tensor) = source_tensor(&bytes, vec![rows as u64, geometry.row_width], "BF16");
        let expected = expected_ple_q8_bytes(&bytes, rows as u64);
        let entry = PlannedEntry {
            source: tensor,
            name: "model.ple.ngram_embedding.shard_0.weight".to_string(),
            quant_type: Q8F16_QUANT_TYPE,
            shape: vec![rows, geometry.row_width as u32],
            group_size: Q8F16_BLOCK_SIZE as u32,
            data_len: expected.len() as u64,
            kind: EntryKind::Ple,
        };

        let mut optimized = Vec::new();
        let mut optimized_scratch = ScratchTracker::default();
        stream_entry(
            &entry,
            DEFAULT_ROW_CHUNK,
            &[],
            &[],
            &[],
            &[],
            &mut optimized_scratch,
            &mut optimized,
        )
        .expect("optimized PLE stream");
        assert_eq!(
            optimized, expected,
            "PLE payload must be the quantized rows in source order"
        );

        let ple = PleMetadata {
            multipliers: vec![3, 5, 7],
            vocab_sizes: vec![127; geometry.head_count],
            prefix_offsets: (0..geometry.head_count)
                .map(|index| (index * 127) as i64)
                .collect(),
        };
        let plan = EntryPlan {
            entries: vec![entry.clone()],
            ple_metadata: Some(ple.clone()),
            row_chunk: DEFAULT_ROW_CHUNK,
            resident_entries: 0,
            expert_entries: 0,
            resident_bytes: 0,
            external_ple_bytes: expected.len() as u64,
            ple_shards: 1,
            geometry: ModelGeometry::flash_next(),
        };
        let metadata_json = build_metadata(None, &plan, plan.ple_metadata.as_ref().unwrap(), None)
            .expect("PLE metadata");
        let stream_entries = vec![hipfire_runtime::hfq::HfqStreamEntry {
            name: entry.name.clone(),
            quant_type: entry.quant_type,
            shape: entry.shape.clone(),
            group_size: entry.group_size,
            data_len: entry.data_len,
        }];
        let artifact = NamedTempFile::new().expect("artifact");
        hipfire_runtime::hfq::write_hfqm_package_streaming(
            artifact.path(),
            QWEN4_ARCH_ID,
            &metadata_json,
            &stream_entries,
            |index, writer| {
                assert_eq!(index, 0);
                stream_entry(
                    &entry,
                    DEFAULT_ROW_CHUNK,
                    &[],
                    &[],
                    &[],
                    &[],
                    &mut ScratchTracker::default(),
                    writer,
                )
                .map_err(Qwen4Error::into_io)
            },
        )
        .expect("write artifact");
        let reopened = Qwen4ReopenPlan::open(artifact.path()).expect("reopen artifact");
        reopened
            .validate_against(&metadata_json, &stream_entries)
            .expect("artifact plan");
        let metadata: Value = serde_json::from_str(&metadata_json).expect("metadata JSON");
        assert_eq!(
            metadata["qwen4_streaming"]["row_chunk"].as_u64(),
            Some(DEFAULT_ROW_CHUNK as u64)
        );
        let file = std::fs::File::open(artifact.path()).expect("open artifact payload");
        let mut payload = vec![0u8; expected.len()];
        read_exact_at(&file, reopened.entries[0].data_offset, &mut payload)
            .expect("read artifact payload");
        assert_eq!(
            payload, expected,
            "artifact payload must carry the quantized PLE rows"
        );
    }

    #[test]
    fn i64_metadata_keeps_signed_values_exactly() {
        let values = [i64::MIN + 7, -19, i64::MAX - 11];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let (_file, tensor) = source_tensor(&bytes, vec![3], "I64");
        assert_eq!(read_i64_array(&tensor, 3).unwrap(), values);
        assert_eq!(i64_role("x.layer_multipliers"), Some(I64Role::Multipliers));
        assert_eq!(QWEN4_I64_QUANT_TYPE, 54);
        let ple = PleGeometry::flash_next();
        assert!(validate_output_entry_len(
            "x.layer_multipliers",
            QWEN4_I64_QUANT_TYPE,
            &[3],
            24,
            &ple
        )
        .is_ok());
        assert!(validate_output_entry_len("x.layer_multipliers", 22, &[3], 12, &ple).is_err());
    }

    #[test]
    fn reopen_plan_reads_small_fixture_without_mapping_payload() {
        let temp = NamedTempFile::new().unwrap();
        let mut offsets = Vec::new();
        for head in 0..PleGeometry::flash_next().head_count {
            offsets.push((head * 127) as i64);
        }
        let metadata = json!({
            "arch_id": 16,
            "qwen4_ple": {
                "version": 1,
                "multipliers": [3, 5, 7],
                "head_vocab_sizes": [127,127,127,127,127,127,127,127,127,127,127,127,127,127,127,127],
                "head_offsets": offsets,
                "padded_rows": PleGeometry::flash_next().physical_rows().unwrap()
            }
        })
        .to_string();
        let payload = [0x00u8, 0x3f, 0x80, 0xbf];
        let entry = hipfire_runtime::hfq::HfqStreamEntry {
            name: "fixture.weight".to_string(),
            quant_type: 16,
            shape: vec![2],
            group_size: 0,
            data_len: payload.len() as u64,
        };
        hipfire_runtime::hfq::write_hfqm_package_streaming(
            temp.path(),
            16,
            &metadata,
            &[entry],
            |_, writer| writer.write_all(&payload),
        )
        .unwrap();
        let plan = Qwen4ReopenPlan::open(temp.path()).unwrap();
        assert_eq!(plan.arch_id, 16);
        assert_eq!(plan.entries.len(), 1);
        assert_eq!(plan.entries[0].data_len, payload.len() as u64);
    }
    /// Construct the production output plan from headers only.  Unlike
    /// `plan_entries`, this deliberately does not read the three I64 payloads;
    /// it is the bounded admission proof for a sparse full-checkpoint fixture.
    fn sparse_header_plan(
        tensors: &[SourceTensor],
        inventory: &ManifestIndex,
        geometry: &ModelGeometry,
    ) -> Result<EntryPlan, Qwen4Error> {
        validate_manifest_inventory_names(tensors, inventory)?;
        let mut ple_entries = Vec::with_capacity(geometry.ple.shard_count);
        let mut resident = Vec::new();
        let mut metadata_entries = Vec::new();
        let mut expert_entries = 0usize;
        let mut gate_up_count = 0usize;
        let mut down_count = 0usize;
        let mut mtp_gate_up = false;
        let mut mtp_down = false;

        for tensor in tensors {
            if let Some(expected) = inventory.metadata.get(&tensor.name) {
                if tensor.dtype != "I64" || tensor.shape != expected.shape {
                    return Err(Qwen4Error::Invalid(format!(
                        "{} header metadata is {:?}/{:?}, expected I64/{:?}",
                        tensor.name, tensor.dtype, tensor.shape, expected.shape
                    )));
                }
                let data_len = checked_product(&tensor.shape, &tensor.name)?
                    .checked_mul(8)
                    .ok_or_else(|| {
                        Qwen4Error::Invalid(format!("{} I64 payload length overflows", tensor.name))
                    })?;
                if tensor.data_len() != data_len {
                    return Err(Qwen4Error::Invalid(format!(
                        "{} header payload is {}, expected {}",
                        tensor.name,
                        tensor.data_len(),
                        data_len
                    )));
                }
                metadata_entries.push(PlannedEntry {
                    source: tensor.clone(),
                    name: tensor.name.clone(),
                    quant_type: QWEN4_I64_QUANT_TYPE,
                    shape: shape_u32(&tensor.shape, &tensor.name)?,
                    group_size: 0,
                    data_len,
                    kind: EntryKind::I64(expected.role),
                });
                continue;
            }

            if let Some(expected) = inventory.required.get(&tensor.name) {
                validate_manifest_source(tensor, expected)?;
                match expected.role {
                    ManifestRole::Ple => {
                        let index = expected
                            .ple_index
                            .expect("manifest PLE role has a numeric shard index");
                        let data_len = (geometry.ple.shard_rows)
                            .checked_mul(geometry.ple.row_width)
                            .and_then(|elements| elements.checked_mul(2))
                            .ok_or_else(|| {
                                Qwen4Error::Invalid(
                                    "sparse header PLE payload length overflows".to_string(),
                                )
                            })?;
                        if tensor.data_len() != data_len {
                            return Err(Qwen4Error::Invalid(format!(
                                "{} header PLE payload is {}, expected {}",
                                tensor.name,
                                tensor.data_len(),
                                data_len
                            )));
                        }
                        ple_entries.push(PlannedEntry {
                            source: tensor.clone(),
                            name: tensor.name.clone(),
                            quant_type: 16,
                            shape: shape_u32(&tensor.shape, &tensor.name)?,
                            group_size: 0,
                            data_len,
                            kind: EntryKind::Ple,
                        });
                    }
                    ManifestRole::GateUp(dtype) | ManifestRole::Down(dtype) => {
                        let kind = match expected.role {
                            ManifestRole::GateUp(_) => ExpertKind::GateUp,
                            ManifestRole::Down(_) => ExpertKind::Down,
                            _ => unreachable!("matched expert role"),
                        };
                        let (rows, k) = validate_expert_shape(tensor, kind, &expected.shape)?;
                        let (quant_type, group_size) = matrix_quant_type(dtype)?;
                        let data_len = quantized_data_len_for_dtype(dtype, rows, k)?;
                        resident.push(PlannedEntry {
                            source: tensor.clone(),
                            name: tensor.name.clone(),
                            quant_type,
                            shape: shape_u32(&tensor.shape, &tensor.name)?,
                            group_size,
                            data_len,
                            kind: EntryKind::Quant(dtype),
                        });
                        expert_entries += 1;
                        match kind {
                            ExpertKind::GateUp => {
                                gate_up_count += 1;
                                mtp_gate_up |= expected.is_mtp;
                            }
                            ExpertKind::Down => {
                                down_count += 1;
                                mtp_down |= expected.is_mtp;
                            }
                        }
                    }
                    ManifestRole::Matrix(dtype) => {
                        let (rows, k) = validate_matrix_shape(tensor, &expected.shape)?;
                        let data_len = quantized_data_len_for_dtype(dtype, rows, k)?;
                        resident.push(PlannedEntry {
                            source: tensor.clone(),
                            name: tensor.name.clone(),
                            quant_type: matrix_quant_type(dtype)?.0,
                            shape: shape_u32(&tensor.shape, &tensor.name)?,
                            group_size: matrix_quant_type(dtype)?.1,
                            data_len,
                            kind: EntryKind::Quant(dtype),
                        });
                    }
                    ManifestRole::Bf16 => {
                        let data_len = checked_bf16_bytes(&tensor.shape, &tensor.name)?;
                        resident.push(PlannedEntry {
                            source: tensor.clone(),
                            name: tensor.name.clone(),
                            quant_type: 16,
                            shape: shape_u32(&tensor.shape, &tensor.name)?,
                            group_size: 0,
                            data_len,
                            kind: EntryKind::Bf16,
                        });
                    }
                }
                continue;
            }

            if inventory.aliases.contains_key(&tensor.name) || is_vision_tensor(&tensor.name) {
                continue;
            }
            return Err(Qwen4Error::Invalid(format!(
                "sparse header tensor {} is not declared by the manifest",
                tensor.name
            )));
        }

        if ple_entries.len() != geometry.ple.shard_count {
            return Err(Qwen4Error::Invalid(format!(
                "sparse header plan found {} PLE shards, expected {}",
                ple_entries.len(),
                geometry.ple.shard_count
            )));
        }
        ple_entries.sort_by_key(|entry| ple_shard_index(&entry.name).expect("PLE entry name"));
        let external_ple_bytes = (geometry.ple.shard_count as u64)
            .checked_mul(geometry.ple.shard_rows)
            .and_then(|rows| rows.checked_mul(geometry.ple.row_width))
            .and_then(|elements| elements.checked_mul(2))
            .ok_or_else(|| Qwen4Error::Invalid("sparse PLE bytes overflow".to_string()))?;
        let source_ple_bytes = ple_entries.iter().try_fold(0u64, |sum, entry| {
            sum.checked_add(entry.source.data_len())
                .ok_or_else(|| Qwen4Error::Invalid("sparse source PLE bytes overflow".to_string()))
        })?;
        if source_ple_bytes != external_ple_bytes {
            return Err(Qwen4Error::Invalid(format!(
                "sparse source PLE bytes {source_ple_bytes}, expected {external_ple_bytes}"
            )));
        }
        if gate_up_count == 0 || down_count == 0 || !mtp_gate_up || !mtp_down {
            return Err(Qwen4Error::Invalid(
                "sparse header plan is missing trunk or MTP gate/up/down experts".to_string(),
            ));
        }
        resident.sort_by_key(|entry| inventory.manifest_order.get(&entry.name).copied());
        metadata_entries.sort_by_key(|entry| inventory.manifest_order.get(&entry.name).copied());
        let resident_bytes = resident.iter().try_fold(0u64, |sum, entry| {
            sum.checked_add(entry.data_len)
                .ok_or_else(|| Qwen4Error::Invalid("sparse resident bytes overflow".to_string()))
        })?;
        let resident_entries = resident.len();
        let mut entries = ple_entries;
        entries.extend(resident);
        entries.extend(metadata_entries);
        Ok(EntryPlan {
            entries,
            ple_metadata: Some(PleMetadata {
                multipliers: hipfire_arch_qwen4::ple::PLE_MULTIPLIERS.to_vec(),
                vocab_sizes: hipfire_arch_qwen4::ple::PLE_HEAD_VOCAB_SIZES
                    .iter()
                    .map(|&value| value as i64)
                    .collect(),
                prefix_offsets: hipfire_arch_qwen4::ple::PLE_HEAD_OFFSETS
                    .iter()
                    .map(|&value| value as i64)
                    .collect(),
            }),
            row_chunk: DEFAULT_ROW_CHUNK,
            resident_entries,
            expert_entries,
            resident_bytes,
            external_ple_bytes,
            ple_shards: geometry.ple.shard_count,
            geometry: geometry.clone(),
        })
    }

    #[test]
    #[ignore = "network-backed sparse pinned-checkpoint campaign; set QWEN4_SPARSE_INVENTORY_DIR"]
    fn production_pinned_sparse_headers_validate_without_payload_reads() {
        let root = env::var_os("QWEN4_SPARSE_INVENTORY_DIR")
            .map(std::path::PathBuf::from)
            .expect("QWEN4_SPARSE_INVENTORY_DIR must point to fetched sparse headers");
        let source = source_paths(&root).expect("sparse source paths");
        validate_source_shard_count(&source, Qwen4Mode::Production).expect("131 shard admission");
        let tensors = load_inventory(&source).expect("header inventory");
        assert_eq!(tensors.len(), FLASH_NEXT_PINS.source_tensor_count);
        assert_eq!(
            tensors
                .iter()
                .filter(|tensor| tensor.dtype == "BF16")
                .count(),
            FLASH_NEXT_PINS.bf16_tensor_count
        );
        assert_eq!(
            tensors
                .iter()
                .filter(|tensor| tensor.dtype == "I64")
                .count(),
            FLASH_NEXT_PINS.i64_tensor_count
        );
        assert_eq!(
            tensors
                .iter()
                .filter(|tensor| is_vision_tensor(&tensor.name))
                .count(),
            FLASH_NEXT_PINS.vision_tensor_count
        );

        #[cfg(unix)]
        let blocks_before: Vec<_> = match &source {
            SourceSet::Local { paths, .. } => paths
                .iter()
                .map(|path| std::fs::metadata(path).expect("sparse shard stat").blocks())
                .collect(),
            SourceSet::Remote { .. } => Vec::new(),
        };
        let config_value = load_optional_config(&source)
            .expect("sparse config")
            .expect("sparse config.json");
        let config = Qwen4Config::from_value(&config_value).expect("pinned Qwen4 config");
        let manifest = Qwen4Manifest::build(&config).expect("pinned Qwen4 manifest");
        let geometry = ModelGeometry::from_config(&config).expect("pinned Qwen4 geometry");
        let admission = SourceAdmission::derive(
            &config,
            &manifest,
            &config_value,
            validate_source_shards(&source).expect("index-driven shard count"),
        )
        .expect("derived admission");
        FLASH_NEXT_PINS
            .check(&admission, &geometry)
            .expect("Flash-Next pins");
        admission
            .validate_inventory(&tensors)
            .expect("pinned source census");
        let inventory = ManifestIndex::build(&manifest, &geometry.ple).expect("manifest index");
        let plan =
            sparse_header_plan(&tensors, &inventory, &geometry).expect("header-only output plan");
        assert_eq!(plan.entries.len(), FLASH_NEXT_PINS.output_entry_count);
        assert_eq!(plan.ple_shards, geometry.ple.shard_count);
        assert_eq!(plan.external_ple_bytes, 102_400_491_520);
        assert_eq!(
            plan.entries
                .iter()
                .filter(|entry| matches!(entry.kind, EntryKind::I64(_)))
                .count(),
            FLASH_NEXT_PINS.i64_tensor_count
        );
        let ple = plan.ple_metadata.as_ref().expect("pinned PLE metadata");
        let tokenizer = load_tokenizer_metadata(&source).expect("pinned tokenizer metadata");
        let metadata_json = build_metadata(Some(&config_value), &plan, ple, Some(&tokenizer))
            .expect("metadata JSON");
        println!("sparse metadata bytes={}", metadata_json.len());
        let stream_entries: Vec<_> = plan
            .entries
            .iter()
            .map(|entry| hipfire_runtime::hfq::HfqStreamEntry {
                name: entry.name.clone(),
                quant_type: entry.quant_type,
                shape: entry.shape.clone(),
                group_size: entry.group_size,
                data_len: entry.data_len,
            })
            .collect();
        let predicted = predicted_output_bytes(&metadata_json, &stream_entries)
            .expect("header-only predicted output bytes");
        let data_start = 32 + metadata_json.len() as u64 + FLASH_NEXT_PINS.index_bytes;
        let data_offset = (data_start + 4_095) & !4_095;
        assert_eq!(predicted, data_offset + FLASH_NEXT_PINS.payload_bytes);
        assert_eq!(
            plan.entries
                .iter()
                .filter(|entry| entry.kind == EntryKind::Ple)
                .count(),
            geometry.ple.shard_count
        );
        assert_eq!(
            plan.entries
                .iter()
                .filter(|entry| matches!(entry.kind, EntryKind::I64(_)))
                .count(),
            FLASH_NEXT_PINS.i64_tensor_count
        );
        source.verify_identity().expect("sparse source identities");
        #[cfg(unix)]
        if let SourceSet::Local { paths, .. } = &source {
            let blocks_after: Vec<_> = paths
                .iter()
                .map(|path| std::fs::metadata(path).expect("sparse shard stat").blocks())
                .collect();
            assert_eq!(
                blocks_after, blocks_before,
                "header-only admission must not fault/write source payload blocks"
            );
        }
        println!(
            "PASS sparse production headers: shards=131 source_tensors={} excluded_vision={} output_entries={} ple_shards={} i64={} metadata_bytes={} predicted_output_bytes={} payload_reads=0",
            tensors.len(),
            FLASH_NEXT_PINS.vision_tensor_count,
            plan.entries.len(),
            plan.ple_shards,
            FLASH_NEXT_PINS.i64_tensor_count,
            metadata_json.len(),
            predicted
        );
    }

    // ── E8-SoA numerics probe ──────────────────────────────────────────────
    //
    // The E8 tier is only trustworthy if the producer's encoder, the decode
    // path's rotation helper, and both kernel arms agree with a plain f32
    // reference.  The kernels are shared with other families; the wiring
    // (sign tables, rotation basis, SoA row stride, batch argument) is ours,
    // and every one of those has produced silent garbage in this tree before.

    fn e8_probe_bytes(values: &[f32]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values))
        }
    }

    fn e8_probe_bytes_mut(values: &mut [f32]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                values.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(values),
            )
        }
    }

    /// Deterministic small-magnitude weights: real weight rows, not lattice
    /// friendly constants.
    fn e8_probe_weights(m: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..m * k)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 33) & 0xffff) as f32 / 65536.0;
                (unit - 0.5) * 0.04
            })
            .collect()
    }

    /// Activations are multiples of 1/128, so every value is exact in f16: the
    /// batched WMMA arm stages its input through f16 internally and that
    /// rounding must not be part of the wiring error being measured.
    fn e8_probe_activations(rows: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..rows * k)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let value = ((state >> 40) % 257) as i32 - 128;
                value as f32 / 128.0
            })
            .collect()
    }

    fn e8_probe_fwht(values: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<f32> {
        let mut rotated = values.to_vec();
        for segment in rotated.chunks_mut(256) {
            cpu_fwht_256(segment, signs1, signs2);
        }
        rotated
    }

    fn e8_probe_rel_l2(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len(), "probe length mismatch");
        let numerator: f32 = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let denominator: f32 = expected.iter().map(|b| b * b).sum::<f32>().sqrt();
        numerator / denominator.max(f32::MIN_POSITIVE)
    }

    #[test]
    #[ignore = "device-backed: run `cargo test --release -p hipfire-quantize --bin hipfire-quantize -- --ignored e8_soa_projection --nocapture`"]
    fn e8_soa_projection_matches_f32_reference_on_device() {
        // 32 rows x 512 K keeps the two expert geometries honest (K % 256 == 0)
        // while the batch of 24 crosses the 16-token tile the batched arm
        // writes per block.
        const M: usize = 32;
        const K: usize = 512;
        const BATCH: usize = 24;
        const POISON: f32 = 12345.625;

        // The producer's own sign tables (see `Qwen4Plan`/`stream_entry`).
        let signs1 = gen_fwht_signs(42, 256);
        let signs2 = gen_fwht_signs(1042, 256);

        let weights = e8_probe_weights(M, K, 0x5eed_1234_abcd_0001);
        let packed = quantize_mfp4g32_e8_soa_2d(&weights, M, K, &signs1, &signs2);
        let (row_stride, extent) = mfp4e8soa_row_geometry(M as u64, K as u64).unwrap();
        assert_eq!(row_stride, 16 + 16 + 16 * 16);
        assert_eq!(packed.len() as u64, extent);

        let decoded = dequant_mfp4g32_e8_soa(&packed, M, K);
        let project = |rotated: &[f32]| -> Vec<f32> {
            (0..M)
                .map(|row| {
                    decoded[row * K..(row + 1) * K]
                        .iter()
                        .zip(rotated)
                        .map(|(weight, activation)| weight * activation)
                        .sum::<f32>()
                })
                .collect()
        };

        let x = e8_probe_activations(1, K, 0x0abc_def0_0000_0002);
        let x_rotated_cpu = e8_probe_fwht(&x, &signs1, &signs2);
        let gemv_reference = project(&x_rotated_cpu);
        // The FWHT is orthonormal, so `dot(rotated_weight, rotated_x)` is the
        // same scalar as the natural-basis dot product: this is the true output
        // the f32 weights would produce, and the gap to `gemv_reference` is the
        // tier's own contribution.
        let rotated_weights = e8_probe_fwht(&weights, &signs1, &signs2);
        let exact_reference: Vec<f32> = (0..M)
            .map(|row| {
                rotated_weights[row * K..(row + 1) * K]
                    .iter()
                    .zip(&x_rotated_cpu)
                    .map(|(weight, activation)| weight * activation)
                    .sum::<f32>()
            })
            .collect();

        // Encoder floor: element-wise, so no dot-product cancellation masks the
        // lattice granularity.  Reported, never asserted: the tier's quality is
        // measured on a real artifact, not on probe data.
        let element_error = e8_probe_rel_l2(&decoded, &rotated_weights);
        let norm_ratio = decoded
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt()
            / rotated_weights
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
        println!(
            "E8-SoA probe encoder M={M} K={K}: element rel_l2={element_error:.4} \
             decoded/rotated norm ratio={norm_ratio:.4}"
        );

        let mut gpu = Gpu::init().expect("device init");
        let arch = gpu.arch.clone();

        let download = |gpu: &Gpu, tensor: &rdna_compute::GpuTensor, len: usize| -> Vec<f32> {
            let mut host = vec![0f32; len];
            gpu.hip
                .memcpy_dtoh(e8_probe_bytes_mut(&mut host), &tensor.buf)
                .expect("download");
            host
        };

        let weight_gpu = gpu
            .upload_raw(&packed, &[packed.len()])
            .expect("upload E8 SoA weights");
        let x_gpu = gpu.alloc_tensor(&[K], DType::F32).expect("alloc x");
        gpu.hip
            .memcpy_htod(&x_gpu.buf, e8_probe_bytes(&x))
            .expect("upload x");
        let rotated_gpu = gpu.alloc_tensor(&[K], DType::F32).expect("alloc x_rot");
        let y_gpu = gpu.alloc_tensor(&[M], DType::F32).expect("alloc y");
        gpu.rotate_x_mq(&x_gpu, &rotated_gpu, K)
            .expect("rotate_x_mq");
        gpu.gemv_mfp4g32_e8_soa_prerotated(&weight_gpu, &rotated_gpu, &y_gpu, M, K)
            .expect("gemv_mfp4g32_e8_soa_prerotated");
        gpu.hip.device_synchronize().expect("sync");

        let rotated_gpu_host = download(&gpu, &rotated_gpu, K);
        let gemv_host = download(&gpu, &y_gpu, M);
        let rotation_error = e8_probe_rel_l2(&rotated_gpu_host, &x_rotated_cpu);
        let gemv_wiring_error = e8_probe_rel_l2(&gemv_host, &gemv_reference);
        let format_error = e8_probe_rel_l2(&gemv_reference, &exact_reference);
        println!(
            "E8-SoA probe arch={arch} single row M={M} K={K}: rotation rel_l2={rotation_error:.3e} \
             gemv rel_l2={gemv_wiring_error:.3e} format rel_l2={format_error:.3e}"
        );
        assert!(
            rotation_error < 1e-5,
            "the decode rotation basis must equal the producer's FWHT-256 basis"
        );
        assert!(
            gemv_wiring_error < 5e-4,
            "single-row E8 GEMV disagrees with the encoded weight's own dequant"
        );
        assert!(
            element_error < 0.5,
            "the encoder must reproduce its own row to within the lattice's granularity"
        );
        assert!(
            (0.9..=1.1).contains(&norm_ratio),
            "the encoder must preserve row energy: a scale factor outside this band \
             means the QUANT_STEP was folded twice (or not at all)"
        );

        // Batched arm (the prefill shape): gfx1151 WMMA, per-row GEMV elsewhere.
        let batch_x = e8_probe_activations(BATCH, K, 0x0abc_def0_0000_0003);
        let mut batch_reference = Vec::with_capacity(BATCH * M);
        for row in 0..BATCH {
            let rotated = e8_probe_fwht(&batch_x[row * K..(row + 1) * K], &signs1, &signs2);
            batch_reference.extend(project(&rotated));
        }

        let batch_x_gpu = gpu
            .alloc_tensor(&[BATCH * K], DType::F32)
            .expect("alloc batch x");
        gpu.hip
            .memcpy_htod(&batch_x_gpu.buf, e8_probe_bytes(&batch_x))
            .expect("upload batch x");
        let batch_rot_gpu = gpu
            .alloc_tensor(&[BATCH * K], DType::F32)
            .expect("alloc batch x_rot");
        // Poison the destination: an unwritten output row keeps the sentinel and
        // is reported as such instead of passing as a plausible number.
        let mut poisoned = vec![POISON; BATCH * M];
        let batch_y_gpu = gpu
            .alloc_tensor(&[BATCH * M], DType::F32)
            .expect("alloc batch y");
        gpu.hip
            .memcpy_htod(&batch_y_gpu.buf, e8_probe_bytes(&poisoned))
            .expect("poison batch y");
        gpu.rotate_x_mq_batched(&batch_x_gpu, &batch_rot_gpu, K, BATCH)
            .expect("rotate_x_mq_batched");
        gpu.gemm_mfp4g32_e8_soa_wmma(&weight_gpu, &batch_rot_gpu, &batch_y_gpu, M, K, BATCH)
            .expect("gemm_mfp4g32_e8_soa_wmma");
        gpu.hip.device_synchronize().expect("sync");

        let batch_host = download(&gpu, &batch_y_gpu, BATCH * M);
        poisoned = batch_host.clone();
        let unwritten = poisoned.iter().filter(|value| **value == POISON).count();
        let batch_wiring_error = e8_probe_rel_l2(&batch_host, &batch_reference);
        let per_row_errors: Vec<f32> = (0..BATCH)
            .map(|row| {
                e8_probe_rel_l2(
                    &batch_host[row * M..(row + 1) * M],
                    &batch_reference[row * M..(row + 1) * M],
                )
            })
            .collect();
        println!(
            "E8-SoA probe batched M={M} K={K} B={BATCH}: rel_l2={batch_wiring_error:.3e} \
             unwritten_outputs={unwritten} worst_row rel_l2={:.3e}",
            per_row_errors.iter().cloned().fold(0f32, f32::max)
        );
        assert_eq!(
            unwritten, 0,
            "every batched output column must be written: the kernel covers 16 tokens per block"
        );
        assert!(
            batch_wiring_error < 5e-4,
            "batched E8 projection disagrees with the encoded weight's own dequant"
        );
    }

    #[test]
    fn calibrated_pack_rejects_corrupt_sha_and_wrong_width_and_supports_sparse_w5_w6() {
        use crate::qwen4_expert_codes::{
            receipt_file_name, record_dir_name, record_file_name, sha256_hex, ExpertRecord,
            MatrixCodes, RecordStatus, CALIBRATION, RECEIPT_SCHEMA,
        };
        use hipfire_quantize::float16::f32_to_f16;

        let dir = std::env::temp_dir().join(format!(
            "hipfire-qwen4-wide-cal-tests-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let experts = 2usize;
        let rows = 2usize;
        let k = 256usize;
        let count = rows * k;
        let scales = vec![f32_to_f16(0.05); count / 128];

        let make_set = |subdir: &str,
                        codec: crate::qwen4_expert_codes::MatrixCodec,
                        sparse_only_e1: bool,
                        corrupt_e0: bool|
         -> ExpertCodeSet {
            use crate::qwen4_expert_codes::MatrixCodec;
            let root = dir.join(subdir);
            let ldir = root.join(record_dir_name(0));
            std::fs::create_dir_all(&ldir).unwrap();
            let mk_mat = |c: MatrixCodec| match c {
                MatrixCodec::Mq4 => {
                    MatrixCodes::from_codes(rows, k, scales.clone(), &vec![8u8; count]).unwrap()
                }
                MatrixCodec::W2 => {
                    MatrixCodes::from_codes_w2(rows, k, scales.clone(), &vec![2u8; count]).unwrap()
                }
                MatrixCodec::W3 => {
                    MatrixCodes::from_codes_w3(rows, k, scales.clone(), &vec![4u8; count]).unwrap()
                }
                MatrixCodec::W5 => {
                    MatrixCodes::from_codes_w5(rows, k, scales.clone(), &vec![16u8; count]).unwrap()
                }
                MatrixCodec::W6 => {
                    MatrixCodes::from_codes_w6(rows, k, scales.clone(), &vec![32u8; count]).unwrap()
                }
                MatrixCodec::Nl2 => MatrixCodes::from_codes_nl2(
                    rows,
                    k,
                    scales.clone(),
                    &vec![0x8888_8888u32; count / 128],
                    &vec![2u8; count],
                )
                .unwrap(),
                MatrixCodec::Nl3 => MatrixCodes::from_codes_nl3(
                    rows,
                    k,
                    scales.clone(),
                    &vec![0x8888_8888u32; count / 128],
                    &vec![4u8; count],
                )
                .unwrap(),
                MatrixCodec::Nl4 => MatrixCodes::from_codes_nl4(
                    rows,
                    k,
                    scales.clone(),
                    &vec![0x8888_8888u32; count / 128],
                    &vec![8u8; count],
                )
                .unwrap(),
            };
            let list: &[usize] = if sparse_only_e1 { &[1] } else { &[0, 1] };
            let mut recs = Vec::new();
            for &e in list {
                let rec = ExpertRecord {
                    layer: 0,
                    expert: e as u32,
                    status: RecordStatus::Measured,
                    alpha: 0.25,
                    gate_up: mk_mat(codec),
                    down: mk_mat(codec),
                };
                let mut bytes = rec.encode();
                let sha = sha256_hex(&bytes);
                if corrupt_e0 && e == 0 {
                    *bytes.last_mut().unwrap() ^= 0xff;
                }
                let fname = record_file_name(e);
                std::fs::write(ldir.join(&fname), &bytes).unwrap();
                recs.push(json!({
                    "expert": e,
                    "status": "measured",
                    "file": fname,
                    "sha256": sha,
                }));
            }
            let receipt = json!({
                "schema": RECEIPT_SCHEMA,
                "calibration": CALIBRATION,
                "layer": 0,
                "experts": experts,
                "gate_up": {"rows": rows, "k": k},
                "down": {"rows": rows, "k": k},
                "records": recs,
            });
            std::fs::write(
                root.join(receipt_file_name(0)),
                serde_json::to_vec_pretty(&receipt).unwrap(),
            )
            .unwrap();
            ExpertCodeSet::open(&root).unwrap()
        };

        let src_path = dir.join("dummy_bf16.bin");
        std::fs::create_dir_all(&dir).unwrap();
        let src_len = (experts * count * 2) as u64;
        std::fs::write(&src_path, vec![0u8; src_len as usize]).unwrap();
        let shard = Arc::new(SourceShard {
            path: src_path.clone(),
            kind: SourceKind::Local {
                file: Arc::new(File::open(&src_path).unwrap()),
            },
            file_len: src_len,
            local_identity: None,
        });
        let make_entry = |name: &str, dtype: DType| PlannedEntry {
            name: name.to_string(),
            source: SourceTensor {
                name: name.to_string(),
                dtype: "BF16".to_string(),
                shape: vec![experts as u64, rows as u64, k as u64],
                data_start: 0,
                data_end: src_len,
                shard: Arc::clone(&shard),
            },
            quant_type: matrix_quant_type(dtype).unwrap().0,
            shape: vec![experts as u32, rows as u32, k as u32],
            group_size: matrix_quant_type(dtype).unwrap().1,
            data_len: quantized_data_len_for_dtype(dtype, rows as u64, k as u64).unwrap()
                * experts as u64,
            kind: EntryKind::Quant(dtype),
        };

        let empty_grid = BTreeMap::new();
        let empty_paths = BTreeMap::new();
        let empty_nl4_paths = BTreeMap::new();
        let empty_nl2_paths = BTreeMap::new();
        let empty_masks = BTreeMap::new();
        let empty_cold_masks = BTreeMap::new();
        let empty_layer_sets = BTreeMap::new();

        // 1. Corrupt E000 SHA must propagate an error (not turn into silent RTN fallback).
        use crate::qwen4_expert_codes::MatrixCodec;
        let corrupt = make_set("corrupt_w6", MatrixCodec::W6, false, true);
        let w6_entries = vec![
            make_entry(
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                DType::W6G256,
            ),
            make_entry(
                "model.language_model.layers.0.mlp.experts.down_proj",
                DType::W6G128,
            ),
        ];
        let err = plan_expert_calibration(
            Some(&corrupt),
            None,
            &empty_grid,
            &empty_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &empty_layer_sets,
            true,
            &w6_entries,
            "{}".to_string(),
        )
        .expect_err("corrupt E000 SHA must error");
        assert!(err.to_string().contains("SHA-256"), "unexpected err: {err}");

        // 2. W2, W3, W5, and W6 records must be refused when packing MQ4 layers.
        let mq4_entries = vec![
            make_entry(
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                DType::MQ4G256V2,
            ),
            make_entry(
                "model.language_model.layers.0.mlp.experts.down_proj",
                DType::MQ4G128V2,
            ),
        ];
        for (tag, codec) in [
            ("w2_to_mq4", MatrixCodec::W2),
            ("w3_to_mq4", MatrixCodec::W3),
            ("w5_to_mq4", MatrixCodec::W5),
            ("w6_to_mq4", MatrixCodec::W6),
        ] {
            let wrong_set = make_set(tag, codec, false, false);
            let err = plan_expert_calibration(
                Some(&wrong_set),
                None,
                &empty_grid,
                &empty_paths,
                &empty_nl4_paths,
                &empty_nl2_paths,
                &empty_masks,
                &empty_cold_masks,
                &empty_layer_sets,
                true,
                &mq4_entries,
                "{}".to_string(),
            )
            .expect_err("non-MQ4 records against MQ4 must be refused");
            assert!(
                err.to_string().contains("expects MQ4"),
                "unexpected err for {tag}: {err}"
            );
        }

        // 3. Sparse/partial receipts (expert 0 absent, expert 1 present) must pack cleanly across
        // W2, W3, W5, and W6 using matching RTN for expert 0 and record bytes for expert 1.
        let signs1_256 = vec![1.0f32; 256];
        let signs2_256 = vec![1.0f32; 256];
        let signs1_128 = vec![1.0f32; 128];
        let signs2_128 = vec![1.0f32; 128];
        for (tag, codec, gu_dt, dn_dt) in [
            ("sparse_w2", MatrixCodec::W2, DType::W2G256, DType::W2G128),
            ("sparse_w3", MatrixCodec::W3, DType::W3G256, DType::W3G128),
            ("sparse_w5", MatrixCodec::W5, DType::W5G256, DType::W5G128),
            ("sparse_w6", MatrixCodec::W6, DType::W6G256, DType::W6G128),
        ] {
            let sparse = make_set(tag, codec, true, false);
            let entries = vec![
                make_entry(
                    "model.language_model.layers.0.mlp.experts.gate_up_proj",
                    gu_dt,
                ),
                make_entry("model.language_model.layers.0.mlp.experts.down_proj", dn_dt),
            ];
            let (_, mut cal) = plan_expert_calibration(
                Some(&sparse),
                None,
                &empty_grid,
                &empty_paths,
                &empty_nl4_paths,
                &empty_nl2_paths,
                &empty_masks,
                &empty_cold_masks,
                &empty_layer_sets,
                true,
                &entries,
                "{}".to_string(),
            )
            .unwrap();
            let cal = cal.as_mut().unwrap();
            let mut scratch = ScratchTracker::default();
            for (entry, dt) in entries.iter().zip([gu_dt, dn_dt]) {
                let mut out = Vec::new();
                stream_calibrated_experts(
                    entry,
                    dt,
                    cal,
                    &signs1_256,
                    &signs2_256,
                    &signs1_128,
                    &signs2_128,
                    &mut scratch,
                    &mut out,
                )
                .unwrap();
                assert_eq!(out.len() as u64, entry.data_len);
            }
            assert_eq!(cal.counted.measured_matrices, 2);
            assert_eq!(cal.counted.no_record_matrices, 2);
            assert!(scratch.high_water > 0 && scratch.high_water <= MAX_CHUNK_BYTES);
        }

        // 4. Layer-map / grid-set AND W3-only (`w3_set`) provenance must report `gptq3-v1` and
        // non-zero records even when the default `set` is None.
        let w6_set = make_set("prov_w6", MatrixCodec::W6, false, false);
        let mut layer_paths = BTreeMap::new();
        let mut layer_sets = BTreeMap::new();
        let ldir_key = dir.join("prov_w6");
        layer_paths.insert(0usize, ldir_key.clone());
        layer_sets.insert(ldir_key, w6_set);
        let (meta_json, _) = plan_expert_calibration(
            None,
            None,
            &empty_grid,
            &layer_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &layer_sets,
            true,
            &w6_entries,
            "{}".to_string(),
        )
        .unwrap();
        let meta: Value = serde_json::from_str(&meta_json).unwrap();
        let cal_meta = &meta[EXPERT_CALIBRATION_KEY];
        assert_eq!(cal_meta["calibration"], EXPERT_CALIBRATION);
        assert_eq!(cal_meta["records"], 2);
        assert_eq!(cal_meta["expert_matrices_from_records"], 4);

        let w3_set = make_set("prov_w3", MatrixCodec::W3, false, false);
        let w3_entries = vec![
            make_entry(
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                DType::W3G256,
            ),
            make_entry(
                "model.language_model.layers.0.mlp.experts.down_proj",
                DType::W3G128,
            ),
        ];
        let (w3_meta_json, _) = plan_expert_calibration(
            None,
            Some(&w3_set),
            &empty_grid,
            &empty_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &empty_layer_sets,
            true,
            &w3_entries,
            "{}".to_string(),
        )
        .unwrap();
        let w3_meta: Value = serde_json::from_str(&w3_meta_json).unwrap();
        assert_eq!(
            w3_meta[EXPERT_CALIBRATION_KEY]["calibration"],
            EXPERT_CALIBRATION
        );
        assert_eq!(w3_meta[EXPERT_CALIBRATION_KEY]["records"], 2);

        // 5. parse_layer_map_file must reject reversed ranges (`15-0`), oversized bounds,
        // empty ranges (`: mq4 w5`), duplicate layer keys, and preserve `#` inside paths.
        let bad_rev = dir.join("bad_rev.map");
        std::fs::write(&bad_rev, "15-0: w6 w6\n").unwrap();
        assert!(parse_layer_map_file(&bad_rev).is_err());
        let bad_huge = dir.join("bad_huge.map");
        std::fs::write(&bad_huge, "0-999999999: w6 w6\n").unwrap();
        assert!(parse_layer_map_file(&bad_huge).is_err());
        let bad_empty = dir.join("bad_empty.map");
        std::fs::write(&bad_empty, ": mq4 w5\n").unwrap();
        assert!(parse_layer_map_file(&bad_empty).is_err());
        let bad_dup = dir.join("bad_dup.map");
        std::fs::write(&bad_dup, "0-1: mq4 mq4\n1: w5 w5\n").unwrap();
        assert!(parse_layer_map_file(&bad_dup).is_err());
        let ok_hash_path = dir.join("ok_hash.map");
        std::fs::write(&ok_hash_path, "0: w6 w6 /tmp/dir#1 # trailing comment\n").unwrap();
        let parsed = parse_layer_map_file(&ok_hash_path).unwrap();
        assert_eq!(
            parsed[&0].codes_dir.as_deref(),
            Some(Path::new("/tmp/dir#1"))
        );

        // 6. Blocker 1: mixing two AWQ folds across gate_up and down must be refused; matching
        // alpha + gate_up codes across distinct directories is accepted; bare grid provenance
        // counts each selected record once and hashes content (not paths).
        let make_set_with_alpha = |name: &str, alpha: f32, down_code: u8| -> ExpertCodeSet {
            let sub = dir.join(name);
            let ldir = sub.join("L00");
            std::fs::create_dir_all(&ldir).unwrap();
            let mut recs = Vec::new();
            for e in 0..2u32 {
                let gu = MatrixCodes::from_codes(
                    2,
                    256,
                    vec![0x3c00; (2 * 256) / 128],
                    &vec![7u8; 2 * 256],
                )
                .unwrap();
                let dn = MatrixCodes::from_codes(
                    2,
                    256,
                    vec![0x3c00; (2 * 256) / 128],
                    &vec![down_code; 2 * 256],
                )
                .unwrap();
                let rec = ExpertRecord {
                    layer: 0,
                    expert: e,
                    status: RecordStatus::Measured,
                    alpha,
                    gate_up: gu,
                    down: dn,
                };
                let bytes = rec.encode();
                let fname = format!("E{e:03}.qxc");
                std::fs::write(ldir.join(&fname), &bytes).unwrap();
                recs.push(json!({
                    "expert": e,
                    "status": "measured",
                    "file": fname,
                    "sha256": sha256_hex(&bytes),
                }));
            }
            let receipt = json!({
                "schema": RECEIPT_SCHEMA,
                "calibration": CALIBRATION,
                "layer": 0,
                "experts": 2,
                "gate_up": {"rows": 2, "k": 256},
                "down": {"rows": 2, "k": 256},
                "records": recs,
            });
            std::fs::write(
                sub.join("L00.receipt.json"),
                serde_json::to_vec_pretty(&receipt).unwrap(),
            )
            .unwrap();
            ExpertCodeSet::open(&sub).unwrap()
        };
        let mq4_entries = vec![
            make_entry(
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                DType::MQ4G256V2,
            ),
            make_entry(
                "model.language_model.layers.0.mlp.experts.down_proj",
                DType::MQ4G128V2,
            ),
        ];
        let set_a = make_set_with_alpha("fold_a", 0.25, 5);
        let set_b_diff_alpha = make_set_with_alpha("fold_b", 0.50, 6);
        let set_c_same_fold = make_set_with_alpha("fold_c", 0.25, 6);
        let mut grid_mismatch = BTreeMap::new();
        grid_mismatch.insert((false, LayerGrid::Mq4), set_a);
        grid_mismatch.insert((true, LayerGrid::Mq4), set_b_diff_alpha);
        let err = plan_expert_calibration(
            None,
            None,
            &grid_mismatch,
            &empty_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &empty_layer_sets,
            true,
            &mq4_entries,
            "{}".to_string(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("different AWQ folds"),
            "unexpected error: {err}"
        );
        // Same alpha + identical gate_up codes across distinct sets is allowed.
        let mut grid_match = BTreeMap::new();
        grid_match.insert(
            (false, LayerGrid::Mq4),
            make_set_with_alpha("fold_a2", 0.25, 5),
        );
        grid_match.insert((true, LayerGrid::Mq4), set_c_same_fold);
        assert!(plan_expert_calibration(
            None,
            None,
            &grid_match,
            &empty_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &empty_layer_sets,
            true,
            &mq4_entries,
            "{}".to_string(),
        )
        .is_ok());
        // Bare grid binding (`mq4=DIR` inserted under both false and true) must count 2 records
        // once (not 4) and produce a path-independent content hash.
        let mut grid_bare = BTreeMap::new();
        grid_bare.insert(
            (false, LayerGrid::Mq4),
            make_set_with_alpha("bare1", 0.25, 5),
        );
        grid_bare.insert(
            (true, LayerGrid::Mq4),
            make_set_with_alpha("bare2", 0.25, 5),
        );
        let (meta_bare, _) = plan_expert_calibration(
            None,
            None,
            &grid_bare,
            &empty_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &empty_layer_sets,
            true,
            &mq4_entries,
            "{}".to_string(),
        )
        .unwrap();
        let meta_bare_v: Value = serde_json::from_str(&meta_bare).unwrap();
        assert_eq!(meta_bare_v[EXPERT_CALIBRATION_KEY]["records"], 2);
        assert_eq!(meta_bare_v[EXPERT_CALIBRATION_KEY]["measured_records"], 2);
        let sha1 = meta_bare_v[EXPERT_CALIBRATION_KEY]["record_set_sha256"]
            .as_str()
            .unwrap()
            .to_string();
        let mut grid_bare_diff_content = BTreeMap::new();
        grid_bare_diff_content.insert(
            (false, LayerGrid::Mq4),
            make_set_with_alpha("bare3", 0.25, 6),
        );
        grid_bare_diff_content.insert(
            (true, LayerGrid::Mq4),
            make_set_with_alpha("bare4", 0.25, 6),
        );
        let (meta_bare2, _) = plan_expert_calibration(
            None,
            None,
            &grid_bare_diff_content,
            &empty_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &empty_layer_sets,
            true,
            &mq4_entries,
            "{}".to_string(),
        )
        .unwrap();
        let meta_bare2_v: Value = serde_json::from_str(&meta_bare2).unwrap();
        assert_ne!(
            sha1,
            meta_bare2_v[EXPERT_CALIBRATION_KEY]["record_set_sha256"]
                .as_str()
                .unwrap()
        );
        // Layer-map line binding layer 1 to a code dir that only holds L00 must fail loudly
        // instead of silently packing RTN with gptq3-v1 metadata.
        let l1_entries = vec![
            make_entry(
                "model.language_model.layers.1.mlp.experts.gate_up_proj",
                DType::MQ4G256V2,
            ),
            make_entry(
                "model.language_model.layers.1.mlp.experts.down_proj",
                DType::MQ4G128V2,
            ),
        ];
        let only_l00_path = dir.join("only_l00");
        let only_l00_set = make_set_with_alpha("only_l00", 0.25, 5);
        let mut bound_paths = BTreeMap::new();
        bound_paths.insert(1usize, only_l00_path.clone());
        let mut bound_sets = BTreeMap::new();
        bound_sets.insert(only_l00_path, only_l00_set);
        let err = plan_expert_calibration(
            None,
            None,
            &BTreeMap::new(),
            &bound_paths,
            &empty_nl4_paths,
            &empty_nl2_paths,
            &empty_masks,
            &empty_cold_masks,
            &bound_sets,
            true,
            &l1_entries,
            "{}".to_string(),
        )
        .unwrap_err();
        let err_s = err.to_string();
        assert!(
            err_s.contains("explicitly bound to code dir")
                && err_s.contains("no receipt for layer 1"),
            "unexpected error: {err_s}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
