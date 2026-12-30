// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Solved routed-expert records of the Qwen4 `gptq3` requant, and their reader.
//!
//! `hipfire-quantize qwen4-gptq3 solve` writes one record per expert of a layer
//! and a layer receipt; `hipfire-quantize --qwen4-flash-next --qwen4-expert-codes
//! DIR` reads them back and packs them into the production routed-expert tensors
//! (qt44 `MQ4G256V2` gate/up, qt53 `MQ4G128V2` down) without any further
//! rounding: a record is already the final code and scale of every weight.
//!
//! # Layout of `DIR`
//!
//! ```text
//! DIR/L{LL}/E{EEE}.qxc        one expert (gate/up + down), QXC1
//! DIR/L{LL}.receipt.json      written last; its presence marks the layer complete
//! ```
//!
//! # QXC1 (little-endian)
//!
//! | bytes | field |
//! |---|---|
//! | 4 | `"QXC1"` |
//! | 4 | version (1) |
//! | 4 x 3 | layer, expert, status (0 measured, 1 rtn_fallback) |
//! | 4 | AWQ alpha (f32) |
//! | 4 x 4 | gate/up rows and K, down rows and K |
//! | `rows*K/128 * 2` | gate/up f16 scale of every 128-weight group, row-major |
//! | `rows*K/2` | gate/up 4-bit codes, row-major, even index in the low nibble |
//! | same two blocks | down |
//!
//! The codes and scales are in the FWHT basis the production encoder rotates
//! into (gate/up FWHT-256, down FWHT-128 per K block, with the AWQ fold already
//! applied to the weights that were quantized). The zero point is not stored:
//! the grid is symmetric, `z = f16(-8 s)`, and a zero scale means "all-zero
//! group, mid code 8" exactly as the production symmetric encoder writes it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};
use serde::Deserialize;
use sha2::{Digest, Sha256};

pub(crate) const RECORD_MAGIC: [u8; 4] = *b"QXC1";
pub(crate) const RECORD_VERSION: u32 = 1;
pub(crate) const RECORD_VERSION_W6: u32 = 2;
pub(crate) const RECORD_VERSION_W5: u32 = 3;
/// Mixed `(gate_up, down)` codec-tag record format. Version 4 is intentionally skipped
/// (reserved for the sub-4-bit TQ3 trellis record format in downstream PR #1456).
pub(crate) const RECORD_VERSION_MIXED: u32 = 5;

const CODEC_NIBBLES: u8 = 0;
const CODEC_W6: u8 = 1;
const CODEC_W5: u8 = 2;

fn matrix_codec_tag(m: &MatrixCodes) -> u8 {
    let count = m.rows * m.k;
    if m.hi2.is_empty() {
        CODEC_NIBBLES
    } else if m.hi2.len() == count / 4 {
        CODEC_W6
    } else if m.hi2.len() == count / 8 {
        CODEC_W5
    } else {
        panic!(
            "invalid MatrixCodes hi2 length {} for {}x{} matrix",
            m.hi2.len(),
            m.rows,
            m.k
        );
    }
}
/// Calibration label recorded in the artifact metadata.
pub(crate) const CALIBRATION: &str = "gptq3-v1";
/// Provenance label of `--qwen4-expert-grid symmetric` without records.
pub(crate) const RTN_SYM_CALIBRATION: &str = "rtn-sym";
pub(crate) const RECEIPT_SCHEMA: &str = "hipfire.qwen4.expert_codes.layer.v1";
/// Top-level artifact metadata key carrying the calibration provenance.
pub(crate) const METADATA_KEY: &str = "hipfire_qwen4_expert_calibration";
/// Every grid (scale + zero) group of both routed matrices is 128 weights wide.
pub(crate) const GROUP: usize = 128;
const HEADER_BYTES: usize = 4 + 4 + 4 * 3 + 4 + 4 * 4;
const MQ4V2_GROUP_BYTES: usize = 136;
const MQ4G128V2_GROUP_BYTES: usize = 68;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordStatus {
    /// Calibrated: AWQ fold, Hessian GPTQ and scale refit.
    Measured,
    /// Below the token floor (or no usable Hessian): symmetric RTN.
    RtnFallback,
}

impl RecordStatus {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::RtnFallback => "rtn_fallback",
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Measured => 0,
            Self::RtnFallback => 1,
        }
    }

    fn from_code(code: u32) -> Result<Self, String> {
        match code {
            0 => Ok(Self::Measured),
            1 => Ok(Self::RtnFallback),
            other => Err(format!("unknown expert-record status {other}")),
        }
    }

    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        match text {
            "measured" => Ok(Self::Measured),
            "rtn_fallback" => Ok(Self::RtnFallback),
            other => Err(format!("unknown expert-record status `{other}`")),
        }
    }
}

/// One solved matrix: an f16 scale per 128-weight group and a 4-bit (or 6-bit
/// when `hi2` is populated) code per weight, both row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MatrixCodes {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    /// `rows * k / 128` f16 bit patterns.
    pub(crate) scales: Vec<u16>,
    /// `rows * k / 2` bytes, even weight index in the low nibble (`lo4`).
    pub(crate) nibbles: Vec<u8>,
    /// Empty for 3/4-bit (`QXC1` v1); `rows * k / 4` bytes of 2-bit upper crumbs
    /// (`hi2`, 4 weights/byte) for 6-bit W6 (`QXC1` v2).
    pub(crate) hi2: Vec<u8>,
}

impl MatrixCodes {
    /// Build from unpacked 3/4-bit codes (one `0..=15` value per weight).
    pub(crate) fn from_codes(
        rows: usize,
        k: usize,
        scales: Vec<u16>,
        codes: &[u8],
    ) -> Result<Self, String> {
        let count = Self::checked_count(rows, k)?;
        if scales.len() != count / GROUP {
            return Err(format!(
                "{} scales for a {rows}x{k} matrix, expected {}",
                scales.len(),
                count / GROUP
            ));
        }
        if codes.len() != count {
            return Err(format!(
                "{} codes for a {rows}x{k} matrix, expected {count}",
                codes.len()
            ));
        }
        if let Some(bad) = codes.iter().position(|&code| code > 15) {
            return Err(format!("code {} at index {bad} exceeds uint4", codes[bad]));
        }
        let nibbles = codes
            .chunks_exact(2)
            .map(|pair| pair[0] | (pair[1] << 4))
            .collect();
        Ok(Self {
            rows,
            k,
            scales,
            nibbles,
            hi2: Vec::new(),
        })
    }

    /// Build from unpacked 6-bit W6 codes (one `0..=63` value per weight).
    pub(crate) fn from_codes_w6(
        rows: usize,
        k: usize,
        scales: Vec<u16>,
        codes: &[u8],
    ) -> Result<Self, String> {
        let count = Self::checked_count(rows, k)?;
        if scales.len() != count / GROUP {
            return Err(format!(
                "{} scales for a {rows}x{k} matrix, expected {}",
                scales.len(),
                count / GROUP
            ));
        }
        if codes.len() != count {
            return Err(format!(
                "{} codes for a {rows}x{k} matrix, expected {count}",
                codes.len()
            ));
        }
        if let Some(bad) = codes.iter().position(|&code| code > 63) {
            return Err(format!("code {} at index {bad} exceeds uint6", codes[bad]));
        }
        let nibbles = codes
            .chunks_exact(2)
            .map(|pair| (pair[0] & 0x0f) | ((pair[1] & 0x0f) << 4))
            .collect();
        let hi2 = codes
            .chunks_exact(4)
            .map(|quad| {
                ((quad[0] >> 4) & 0x3)
                    | (((quad[1] >> 4) & 0x3) << 2)
                    | (((quad[2] >> 4) & 0x3) << 4)
                    | (((quad[3] >> 4) & 0x3) << 6)
            })
            .collect();
        Ok(Self {
            rows,
            k,
            scales,
            nibbles,
            hi2,
        })
    }

    /// Build from unpacked 5-bit W5 codes (one `0..=31` value per weight).
    pub(crate) fn from_codes_w5(
        rows: usize,
        k: usize,
        scales: Vec<u16>,
        codes: &[u8],
    ) -> Result<Self, String> {
        let count = Self::checked_count(rows, k)?;
        if scales.len() != count / GROUP {
            return Err(format!(
                "{} scales for a {rows}x{k} matrix, expected {}",
                scales.len(),
                count / GROUP
            ));
        }
        if codes.len() != count {
            return Err(format!(
                "{} codes for a {rows}x{k} matrix, expected {count}",
                codes.len()
            ));
        }
        if let Some(bad) = codes.iter().position(|&code| code > 31) {
            return Err(format!("code {} at index {bad} exceeds uint5", codes[bad]));
        }
        let nibbles = codes
            .chunks_exact(2)
            .map(|pair| (pair[0] & 0x0f) | ((pair[1] & 0x0f) << 4))
            .collect();
        let hi1 = codes
            .chunks_exact(8)
            .map(|oct| {
                let mut byte = 0u8;
                for (i, &c) in oct.iter().enumerate() {
                    byte |= ((c >> 4) & 0x1) << i;
                }
                byte
            })
            .collect();
        Ok(Self {
            rows,
            k,
            scales,
            nibbles,
            hi2: hi1,
        })
    }

    fn checked_count(rows: usize, k: usize) -> Result<usize, String> {
        if rows == 0 || k == 0 || k % GROUP != 0 {
            return Err(format!(
                "matrix {rows}x{k} must be nonempty with K a multiple of {GROUP}"
            ));
        }
        rows.checked_mul(k)
            .ok_or_else(|| format!("matrix {rows}x{k} overflows"))
    }

    /// The unpacked code of weight `index` (row-major).
    #[cfg(test)]
    pub(crate) fn code(&self, index: usize) -> u8 {
        let byte = self.nibbles[index / 2];
        if index % 2 == 0 {
            byte & 0x0f
        } else {
            byte >> 4
        }
    }

    /// Dequantized weight `index` in the FWHT basis: `code * s + z`.
    #[cfg(test)]
    pub(crate) fn dequant(&self, index: usize) -> Result<f32, String> {
        let (scale_bits, zero_bits) = group_header(self.scales[index / GROUP])?;
        if scale_bits == 0 {
            return Ok(0.0);
        }
        Ok(f32::from(self.code(index)) * f16_to_f32(scale_bits) + f16_to_f32(zero_bits))
    }

    fn payload_bytes(&self) -> usize {
        self.scales.len() * 2 + self.nibbles.len() + self.hi2.len()
    }

    /// Bit width encoded in this matrix record (`4`, `5`, or `6`), or an error if `hi2` length
    /// does not match any supported width.
    pub(crate) fn bit_width(&self) -> Result<u8, String> {
        let count = Self::checked_count(self.rows, self.k)?;
        if self.hi2.is_empty() {
            Ok(4)
        } else if self.hi2.len() == count / 8 {
            Ok(5)
        } else if self.hi2.len() == count / 4 {
            Ok(6)
        } else {
            Err(format!(
                "unexpected high-bit plane length {} for {}x{} matrix",
                self.hi2.len(),
                self.rows,
                self.k
            ))
        }
    }

    /// Production `MQ4G256V2` (qt44) bytes: per 256 weights
    /// `[s0 z0 s1 z1][128 B nibbles]`, 136 B.
    pub(crate) fn pack_mq4g256v2(&self) -> Result<Vec<u8>, String> {
        if !self.hi2.is_empty() {
            return Err(format!(
                "cannot pack wide ({}-bit, {} high-bit bytes) expert record into 4-bit MQ4G256V2",
                self.bit_width().unwrap_or(0),
                self.hi2.len()
            ));
        }
        if self.k % 256 != 0 {
            return Err(format!("MQ4G256V2 needs K % 256 == 0, got K={}", self.k));
        }
        let groups = self.rows * self.k / 256;
        let mut out = vec![0u8; groups * MQ4V2_GROUP_BYTES];
        for group in 0..groups {
            let dst = &mut out[group * MQ4V2_GROUP_BYTES..(group + 1) * MQ4V2_GROUP_BYTES];
            let nibbles = &self.nibbles[group * 128..(group + 1) * 128];
            dst[8..].copy_from_slice(nibbles);
            for half in 0..2 {
                let (scale_bits, zero_bits) = group_header(self.scales[group * 2 + half])?;
                dst[half * 4..half * 4 + 2].copy_from_slice(&scale_bits.to_le_bytes());
                dst[half * 4 + 2..half * 4 + 4].copy_from_slice(&zero_bits.to_le_bytes());
                if scale_bits == 0 {
                    dst[8 + half * 64..8 + (half + 1) * 64].fill(0x88);
                }
            }
        }
        Ok(out)
    }

    /// Production `MQ4G128V2` (qt53) bytes: row-local groups of 128,
    /// `[s z][64 B nibbles]`, 68 B.
    pub(crate) fn pack_mq4g128v2(&self) -> Result<Vec<u8>, String> {
        if !self.hi2.is_empty() {
            return Err(format!(
                "cannot pack wide ({}-bit, {} high-bit bytes) expert record into 4-bit MQ4G128V2",
                self.bit_width().unwrap_or(0),
                self.hi2.len()
            ));
        }
        let groups = self.rows * self.k / GROUP;
        let mut out = vec![0u8; groups * MQ4G128V2_GROUP_BYTES];
        for group in 0..groups {
            let dst = &mut out[group * MQ4G128V2_GROUP_BYTES..(group + 1) * MQ4G128V2_GROUP_BYTES];
            let (scale_bits, zero_bits) = group_header(self.scales[group])?;
            dst[..2].copy_from_slice(&scale_bits.to_le_bytes());
            dst[2..4].copy_from_slice(&zero_bits.to_le_bytes());
            if scale_bits == 0 {
                dst[4..].fill(0x88);
            } else {
                dst[4..].copy_from_slice(&self.nibbles[group * 64..(group + 1) * 64]);
            }
        }
        Ok(out)
    }

    /// 6.125 bpw symmetric planar W6 (`W6G256` qt=62 / `W6G128` qt=63):
    /// `[lo4 plane: M * K / 2][hi2 plane: M * K / 4][scales plane: M * (K / 128) LE f16]`.
    pub(crate) fn pack_w6(&self) -> Result<Vec<u8>, String> {
        let count = self.rows * self.k;
        let groups = count / GROUP;
        let lo_bytes = count / 2;
        let hi_bytes = count / 4;
        if self.hi2.len() != hi_bytes {
            return Err(format!(
                "record has {} hi2 bytes, expected {hi_bytes} for 6-bit W6",
                self.hi2.len()
            ));
        }
        let scales_bytes = groups * 2;
        let mut out = vec![0u8; lo_bytes + hi_bytes + scales_bytes];
        let (lo_plane, rest) = out.split_at_mut(lo_bytes);
        let (hi_plane, scales_plane) = rest.split_at_mut(hi_bytes);
        lo_plane.copy_from_slice(&self.nibbles);
        hi_plane.copy_from_slice(&self.hi2);
        for group in 0..groups {
            let scale_bits = self.scales[group];
            if scale_bits != 0 && (scale_bits & 0x8000 != 0 || (scale_bits >> 10) & 0x1f == 0x1f) {
                return Err(format!(
                    "W6 group {group} scale 0x{scale_bits:04x} is negative or not finite"
                ));
            }
            scales_plane[group * 2..group * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
            if scale_bits == 0 {
                // Canonical zero group: code 32 = (lo=0, hi=2) => 32 - 32 = 0.
                lo_plane[group * 64..(group + 1) * 64].fill(0x00);
                hi_plane[group * 32..(group + 1) * 32].fill(0xAA);
            }
        }
        Ok(out)
    }

    /// 5.125 bpw symmetric planar W5 (`W5G256` qt=64 / `W5G128` qt=65):
    /// `[lo4 plane: M * K / 2][hi1 plane: M * K / 8][scales plane: M * (K / 128) LE f16]`.
    pub(crate) fn pack_w5(&self) -> Result<Vec<u8>, String> {
        let count = self.rows * self.k;
        let groups = count / GROUP;
        let lo_bytes = count / 2;
        let hi_bytes = count / 8;
        if self.hi2.len() != hi_bytes {
            return Err(format!(
                "record has {} hi1 bytes, expected {hi_bytes} for 5-bit W5",
                self.hi2.len()
            ));
        }
        let scales_bytes = groups * 2;
        let mut out = vec![0u8; lo_bytes + hi_bytes + scales_bytes];
        let (lo_plane, rest) = out.split_at_mut(lo_bytes);
        let (hi_plane, scales_plane) = rest.split_at_mut(hi_bytes);
        lo_plane.copy_from_slice(&self.nibbles);
        hi_plane.copy_from_slice(&self.hi2);
        for group in 0..groups {
            let scale_bits = self.scales[group];
            if scale_bits != 0 && (scale_bits & 0x8000 != 0 || (scale_bits >> 10) & 0x1f == 0x1f) {
                return Err(format!(
                    "W5 group {group} scale 0x{scale_bits:04x} is negative or not finite"
                ));
            }
            scales_plane[group * 2..group * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
            if scale_bits == 0 {
                // Canonical zero group: code 16 = (lo=0, hi=1) => 16 - 16 = 0.
                lo_plane[group * 64..(group + 1) * 64].fill(0x00);
                hi_plane[group * 16..(group + 1) * 16].fill(0xFF);
            }
        }
        Ok(out)
    }
}

/// `(scale, zero)` bits of a symmetric group: `z = f16(-8 s)`; a zero scale is
/// the canonical `(0, -0.0)` all-zero group.
pub(crate) fn group_header(scale_bits: u16) -> Result<(u16, u16), String> {
    if scale_bits == 0 {
        return Ok((0, 0x8000));
    }
    if scale_bits & 0x8000 != 0 || (scale_bits >> 10) & 0x1f == 0x1f {
        return Err(format!(
            "group scale 0x{scale_bits:04x} is negative or not finite"
        ));
    }
    let zero_bits = f32_to_f16(-8.0 * f16_to_f32(scale_bits));
    if (zero_bits >> 10) & 0x1f == 0x1f {
        return Err(format!(
            "group scale 0x{scale_bits:04x} overflows the f16 zero point"
        ));
    }
    Ok((scale_bits, zero_bits))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExpertRecord {
    pub(crate) layer: u32,
    pub(crate) expert: u32,
    pub(crate) status: RecordStatus,
    pub(crate) alpha: f32,
    pub(crate) gate_up: MatrixCodes,
    pub(crate) down: MatrixCodes,
}

impl ExpertRecord {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let gu_tag = matrix_codec_tag(&self.gate_up);
        let dn_tag = matrix_codec_tag(&self.down);
        let version = if gu_tag == dn_tag {
            match gu_tag {
                CODEC_NIBBLES => RECORD_VERSION,
                CODEC_W6 => RECORD_VERSION_W6,
                CODEC_W5 => RECORD_VERSION_W5,
                _ => unreachable!(),
            }
        } else {
            RECORD_VERSION_MIXED
        };
        let extra = if version == RECORD_VERSION_MIXED {
            2
        } else {
            0
        };
        let mut out = Vec::with_capacity(
            HEADER_BYTES + extra + self.gate_up.payload_bytes() + self.down.payload_bytes(),
        );
        out.extend_from_slice(&RECORD_MAGIC);
        for word in [
            version,
            self.layer,
            self.expert,
            self.status.code(),
            self.alpha.to_bits(),
            self.gate_up.rows as u32,
            self.gate_up.k as u32,
            self.down.rows as u32,
            self.down.k as u32,
        ] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        if version == RECORD_VERSION_MIXED {
            out.push(gu_tag);
            out.push(dn_tag);
        }
        for (matrix, tag) in [(&self.gate_up, gu_tag), (&self.down, dn_tag)] {
            for scale in &matrix.scales {
                out.extend_from_slice(&scale.to_le_bytes());
            }
            out.extend_from_slice(&matrix.nibbles);
            if tag != CODEC_NIBBLES {
                out.extend_from_slice(&matrix.hi2);
            }
        }
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_BYTES || bytes[..4] != RECORD_MAGIC {
            return Err("not a QXC1 expert record".to_string());
        }
        let word = |index: usize| {
            u32::from_le_bytes(bytes[4 + index * 4..8 + index * 4].try_into().unwrap())
        };
        let version = word(0);
        if version != RECORD_VERSION
            && version != RECORD_VERSION_W6
            && version != RECORD_VERSION_W5
            && version != RECORD_VERSION_MIXED
        {
            return Err(format!("unsupported QXC1 version {version}"));
        }
        let (layer, expert) = (word(1), word(2));
        let status = RecordStatus::from_code(word(3))?;
        let alpha = f32::from_bits(word(4));
        let dims = [word(5), word(6), word(7), word(8)].map(|value| value as usize);
        let mut position = HEADER_BYTES;
        let tags = if version == RECORD_VERSION_MIXED {
            if bytes.len() < position + 2 {
                return Err("QXC1 v5 record truncated before codec tags".to_string());
            }
            let t = [bytes[position], bytes[position + 1]];
            position += 2;
            t
        } else {
            let tag = match version {
                RECORD_VERSION => CODEC_NIBBLES,
                RECORD_VERSION_W6 => CODEC_W6,
                RECORD_VERSION_W5 => CODEC_W5,
                _ => unreachable!(),
            };
            [tag, tag]
        };
        let mut matrices = Vec::with_capacity(2);
        for ((rows, k), tag) in [(dims[0], dims[1]), (dims[2], dims[3])]
            .into_iter()
            .zip(tags)
        {
            let count = MatrixCodes::checked_count(rows, k)?;
            let scale_bytes = count / GROUP * 2;
            let (nibble_bytes, hi2_bytes) = match tag {
                CODEC_NIBBLES => (count / 2, 0),
                CODEC_W6 => (count / 2, count / 4),
                CODEC_W5 => (count / 2, count / 8),
                other => return Err(format!("unknown QXC1 v5 matrix codec tag {other}")),
            };
            let end = position
                .checked_add(scale_bytes + nibble_bytes + hi2_bytes)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| "QXC1 record is truncated".to_string())?;
            let scales = bytes[position..position + scale_bytes]
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            let nib_end = position + scale_bytes + nibble_bytes;
            let nibbles = bytes[position + scale_bytes..nib_end].to_vec();
            let hi2 = if hi2_bytes > 0 {
                bytes[nib_end..end].to_vec()
            } else {
                Vec::new()
            };
            matrices.push(MatrixCodes {
                rows,
                k,
                scales,
                nibbles,
                hi2,
            });
            position = end;
        }
        if position != bytes.len() {
            return Err(format!(
                "QXC1 record has {} trailing bytes",
                bytes.len() - position
            ));
        }
        let down = matrices.pop().unwrap();
        let gate_up = matrices.pop().unwrap();
        Ok(Self {
            layer,
            expert,
            status,
            alpha,
            gate_up,
            down,
        })
    }

    /// Decode only `(gate_up_bits, down_bits)` from an existing `.qxc` file header on disk
    /// (used when resuming a solve to prevent mixing widths). Legacy `QXC1` v1 is `(4, 4)`.
    pub(crate) fn peek_matrix_bits(bytes: &[u8]) -> Result<(u8, u8), String> {
        if bytes.len() < 8 || bytes[..4] != RECORD_MAGIC {
            return Err("not a QXC1 expert record".to_string());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let tag_bits = |tag: u8| match tag {
            CODEC_NIBBLES => Ok(4u8),
            CODEC_W6 => Ok(6u8),
            CODEC_W5 => Ok(5u8),
            other => Err(format!("unknown QXC1 v5 matrix codec tag {other}")),
        };
        match version {
            RECORD_VERSION => Ok((4, 4)),
            RECORD_VERSION_W5 => Ok((5, 5)),
            RECORD_VERSION_W6 => Ok((6, 6)),
            RECORD_VERSION_MIXED => {
                if bytes.len() < HEADER_BYTES + 2 {
                    return Err("QXC1 v5 record truncated before codec tags".to_string());
                }
                Ok((
                    tag_bits(bytes[HEADER_BYTES])?,
                    tag_bits(bytes[HEADER_BYTES + 1])?,
                ))
            }
            other => Err(format!("unsupported QXC1 version {other}")),
        }
    }
}

pub(crate) fn record_dir_name(layer: usize) -> String {
    format!("L{layer:02}")
}

pub(crate) fn record_file_name(expert: usize) -> String {
    format!("E{expert:03}.qxc")
}

pub(crate) fn receipt_file_name(layer: usize) -> String {
    format!("L{layer:02}.receipt.json")
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[derive(Debug, Deserialize)]
struct ReceiptDims {
    rows: usize,
    k: usize,
}

#[derive(Debug, Deserialize)]
struct ReceiptRecord {
    expert: usize,
    status: String,
    file: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct ReceiptView {
    schema: String,
    calibration: String,
    layer: usize,
    experts: usize,
    gate_up: ReceiptDims,
    down: ReceiptDims,
    records: Vec<ReceiptRecord>,
}

#[derive(Debug)]
struct RecordRef {
    status: RecordStatus,
    path: PathBuf,
    sha256: String,
}

#[derive(Debug)]
pub(crate) struct LayerCodes {
    pub(crate) experts: usize,
    pub(crate) gate_up: (usize, usize),
    pub(crate) down: (usize, usize),
    records: BTreeMap<usize, RecordRef>,
}

impl LayerCodes {
    pub(crate) fn record_count(&self) -> usize {
        self.records.len()
    }

    /// `(measured, rtn_fallback)` record counts of this layer.
    pub(crate) fn status_counts(&self) -> (usize, usize) {
        let measured = self
            .records
            .values()
            .filter(|record| record.status == RecordStatus::Measured)
            .count();
        (measured, self.records.len() - measured)
    }

    pub(crate) fn first_expert(&self) -> Option<usize> {
        self.records.keys().next().copied()
    }

    pub(crate) fn record_entries(&self) -> impl Iterator<Item = (usize, RecordStatus, &str)> {
        self.records
            .iter()
            .map(|(&expert, rec)| (expert, rec.status, rec.sha256.as_str()))
    }
}

/// The records of a `--qwen4-expert-codes DIR`, indexed by their receipts.
#[derive(Debug)]
pub(crate) struct ExpertCodeSet {
    layers: BTreeMap<usize, LayerCodes>,
    record_set_sha256: String,
    measured: usize,
    rtn_fallback: usize,
}

impl ExpertCodeSet {
    /// Index every `L{LL}.receipt.json` of `dir`. Record payloads are read, and
    /// checked against their receipt hash, only when [`load`](Self::load)ed.
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let entries = std::fs::read_dir(dir)
            .map_err(|error| format!("read expert-code directory {}: {error}", dir.display()))?;
        let mut layers = BTreeMap::new();
        let mut lines = Vec::new();
        let (mut measured, mut rtn_fallback) = (0usize, 0usize);
        for entry in entries {
            let entry = entry.map_err(|error| format!("read {}: {error}", dir.display()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".receipt.json") else {
                continue;
            };
            let layer: usize = stem
                .strip_prefix('L')
                .and_then(|digits| digits.parse().ok())
                .ok_or_else(|| format!("unrecognized receipt file name `{name}`"))?;
            let text = std::fs::read_to_string(entry.path())
                .map_err(|error| format!("read {}: {error}", entry.path().display()))?;
            let view: ReceiptView = serde_json::from_str(&text)
                .map_err(|error| format!("parse {}: {error}", entry.path().display()))?;
            if view.schema != RECEIPT_SCHEMA || view.calibration != CALIBRATION {
                return Err(format!(
                    "{name}: schema `{}` / calibration `{}`, expected `{RECEIPT_SCHEMA}` / \
                     `{CALIBRATION}`",
                    view.schema, view.calibration
                ));
            }
            if view.layer != layer {
                return Err(format!("{name} describes layer {}", view.layer));
            }
            let mut records = BTreeMap::new();
            for record in view.records {
                if record.expert >= view.experts {
                    return Err(format!(
                        "{name}: expert {} outside 0..{}",
                        record.expert, view.experts
                    ));
                }
                let status = RecordStatus::parse(&record.status)?;
                match status {
                    RecordStatus::Measured => measured += 1,
                    RecordStatus::RtnFallback => rtn_fallback += 1,
                }
                lines.push(format!(
                    "L{layer:02}.E{:03}\t{}\n",
                    record.expert, record.sha256
                ));
                let path = dir.join(record_dir_name(layer)).join(&record.file);
                if records
                    .insert(
                        record.expert,
                        RecordRef {
                            status,
                            path,
                            sha256: record.sha256,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("{name}: expert {} listed twice", record.expert));
                }
            }
            layers.insert(
                layer,
                LayerCodes {
                    experts: view.experts,
                    gate_up: (view.gate_up.rows, view.gate_up.k),
                    down: (view.down.rows, view.down.k),
                    records,
                },
            );
        }
        if layers.is_empty() {
            return Err(format!(
                "{} holds no `L{{LL}}.receipt.json` layer receipt",
                dir.display()
            ));
        }
        lines.sort();
        let record_set_sha256 = sha256_hex(lines.concat().as_bytes());
        Ok(Self {
            layers,
            record_set_sha256,
            measured,
            rtn_fallback,
        })
    }

    pub(crate) fn layers(&self) -> impl Iterator<Item = (usize, &LayerCodes)> {
        self.layers.iter().map(|(layer, codes)| (*layer, codes))
    }

    pub(crate) fn layer(&self, layer: usize) -> Option<&LayerCodes> {
        self.layers.get(&layer)
    }

    pub(crate) fn record_set_sha256(&self) -> &str {
        &self.record_set_sha256
    }

    pub(crate) fn total_records(&self) -> usize {
        self.measured + self.rtn_fallback
    }

    pub(crate) fn measured_records(&self) -> usize {
        self.measured
    }

    pub(crate) fn rtn_fallback_records(&self) -> usize {
        self.rtn_fallback
    }

    /// Bit width of the requested matrix (`gate_up` or `down`) from the first listed record in
    /// `layer` (checked with full SHA-256 and decode verification), or `Ok(None)` if `layer` has
    /// no receipt or no listed records. Propagates any read, SHA-256 mismatch, or decode error
    /// rather than treating a corrupt record as absent.
    pub(crate) fn layer_matrix_bits(
        &self,
        layer: usize,
        matrix: ExpertMatrix,
    ) -> Result<Option<u8>, String> {
        let Some(first_expert) = self.layers.get(&layer).and_then(LayerCodes::first_expert) else {
            return Ok(None);
        };
        let Some(record) = self.load(layer, first_expert)? else {
            return Ok(None);
        };
        let target = match matrix {
            ExpertMatrix::GateUp => &record.gate_up,
            ExpertMatrix::Down => &record.down,
        };
        Ok(Some(target.bit_width()?))
    }

    /// The record of `(layer, expert)`, or `None` when the layer has no
    /// receipt or the receipt lists no such expert.
    pub(crate) fn load(&self, layer: usize, expert: usize) -> Result<Option<ExpertRecord>, String> {
        let Some(reference) = self
            .layers
            .get(&layer)
            .and_then(|codes| codes.records.get(&expert))
        else {
            return Ok(None);
        };
        let bytes = std::fs::read(&reference.path)
            .map_err(|error| format!("read {}: {error}", reference.path.display()))?;
        if sha256_hex(&bytes) != reference.sha256 {
            return Err(format!(
                "{} does not match the SHA-256 of its layer receipt",
                reference.path.display()
            ));
        }
        let record = ExpertRecord::decode(&bytes)
            .map_err(|error| format!("{}: {error}", reference.path.display()))?;
        if record.layer as usize != layer
            || record.expert as usize != expert
            || record.status != reference.status
        {
            return Err(format!(
                "{} names layer {} expert {} ({}), its receipt says layer {layer} expert \
                 {expert} ({})",
                reference.path.display(),
                record.layer,
                record.expert,
                record.status.as_str(),
                reference.status.as_str()
            ));
        }
        Ok(Some(record))
    }
}

/// Parse `model.language_model.layers.{L}.mlp.experts.{gate_up_proj|down_proj}`.
/// Native MTP experts (`mtp.layers.*`) have no solved layer and return `None`.
pub(crate) fn trunk_expert_layer(name: &str) -> Option<(usize, ExpertMatrix)> {
    let rest = name.strip_prefix("model.language_model.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let matrix = match tail {
        "mlp.experts.gate_up_proj" => ExpertMatrix::GateUp,
        "mlp.experts.down_proj" => ExpertMatrix::Down,
        _ => return None,
    };
    Some((layer.parse().ok()?, matrix))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertMatrix {
    GateUp,
    Down,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, k: usize, salt: u8) -> MatrixCodes {
        let count = rows * k;
        let scales = (0..count / GROUP)
            .map(|g| {
                if g % 5 == 3 {
                    0
                } else {
                    f32_to_f16(0.01 * (g as f32 + 1.0))
                }
            })
            .collect();
        let codes: Vec<u8> = (0..count)
            .map(|i| ((i as u8).wrapping_mul(7).wrapping_add(salt)) & 15)
            .collect();
        MatrixCodes::from_codes(rows, k, scales, &codes).unwrap()
    }

    #[test]
    fn record_round_trips_through_bytes() {
        let record = ExpertRecord {
            layer: 7,
            expert: 201,
            status: RecordStatus::Measured,
            alpha: 0.25,
            gate_up: sample(4, 512, 1),
            down: sample(8, 256, 2),
        };
        let bytes = record.encode();
        assert_eq!(ExpertRecord::decode(&bytes).unwrap(), record);
        assert!(ExpertRecord::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(ExpertRecord::decode(&longer).is_err());
    }

    #[test]
    fn packers_match_the_production_wire_layout() {
        let matrix = sample(3, 512, 4);
        let packed = matrix.pack_mq4g256v2().unwrap();
        assert_eq!(packed.len(), 3 * 2 * MQ4V2_GROUP_BYTES);
        for group in 0..6 {
            let block = &packed[group * 136..(group + 1) * 136];
            for half in 0..2 {
                let scale = matrix.scales[group * 2 + half];
                let (s, z) = group_header(scale).unwrap();
                assert_eq!(
                    u16::from_le_bytes([block[half * 4], block[half * 4 + 1]]),
                    s
                );
                assert_eq!(
                    u16::from_le_bytes([block[half * 4 + 2], block[half * 4 + 3]]),
                    z
                );
                for i in 0..128 {
                    let weight = group * 256 + half * 128 + i;
                    let byte = block[8 + half * 64 + i / 2];
                    let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                    let expected = if scale == 0 { 8 } else { matrix.code(weight) };
                    assert_eq!(code, expected, "group {group} half {half} weight {i}");
                }
            }
        }
        let down = sample(2, 256, 9).pack_mq4g128v2().unwrap();
        assert_eq!(down.len(), 4 * MQ4G128V2_GROUP_BYTES);
    }

    #[test]
    fn zero_scale_group_is_the_canonical_midpoint_group() {
        assert_eq!(group_header(0).unwrap(), (0, 0x8000));
        let (scale, zero) = group_header(f32_to_f16(0.5)).unwrap();
        assert_eq!(f16_to_f32(zero), -4.0);
        assert_eq!(f16_to_f32(scale), 0.5);
        assert!(group_header(0x8400).is_err(), "negative scale");
        assert!(group_header(0x7c00).is_err(), "infinite scale");
        assert!(group_header(f32_to_f16(30000.0)).is_err(), "zero overflows");
    }

    #[test]
    fn expert_layer_names_parse_only_for_the_trunk() {
        assert_eq!(
            trunk_expert_layer("model.language_model.layers.12.mlp.experts.down_proj"),
            Some((12, ExpertMatrix::Down))
        );
        assert_eq!(
            trunk_expert_layer("model.language_model.layers.3.mlp.experts.gate_up_proj"),
            Some((3, ExpertMatrix::GateUp))
        );
        assert_eq!(
            trunk_expert_layer("mtp.layers.0.mlp.experts.down_proj"),
            None
        );
        assert_eq!(
            trunk_expert_layer("model.language_model.layers.3.mlp.shared_expert.up_proj.weight"),
            None
        );
    }

    #[test]
    fn mq4_packers_reject_w5_and_w6_records() {
        let rows = 2;
        let k = 256;
        let count = rows * k;
        let scales = vec![f32_to_f16(0.05); count / GROUP];
        let w5_codes: Vec<u8> = (0..count).map(|i| (i % 32) as u8).collect();
        let w6_codes: Vec<u8> = (0..count).map(|i| (i % 64) as u8).collect();
        let w5 = MatrixCodes::from_codes_w5(rows, k, scales.clone(), &w5_codes).unwrap();
        let w6 = MatrixCodes::from_codes_w6(rows, k, scales, &w6_codes).unwrap();
        assert_eq!(w5.bit_width().unwrap(), 5);
        assert_eq!(w6.bit_width().unwrap(), 6);
        assert!(w5.pack_mq4g256v2().is_err());
        assert!(w5.pack_mq4g128v2().is_err());
        assert!(w6.pack_mq4g256v2().is_err());
        assert!(w6.pack_mq4g128v2().is_err());
        assert!(w5.pack_w6().is_err());
        assert!(w6.pack_w5().is_err());
        assert!(w5.pack_w5().is_ok());
        assert!(w6.pack_w6().is_ok());
    }

    #[test]
    fn qxc1_v5_mixed_pairs_roundtrip_and_error_paths() {
        let rows = 2;
        let k = 256;
        let count = rows * k;
        let scales = vec![f32_to_f16(0.05); count / GROUP];
        let w4 = MatrixCodes::from_codes(
            rows,
            k,
            scales.clone(),
            &(0..count).map(|i| (i % 16) as u8).collect::<Vec<_>>(),
        )
        .unwrap();
        let w5 = MatrixCodes::from_codes_w5(
            rows,
            k,
            scales.clone(),
            &(0..count).map(|i| (i % 32) as u8).collect::<Vec<_>>(),
        )
        .unwrap();
        let w6 = MatrixCodes::from_codes_w6(
            rows,
            k,
            scales,
            &(0..count).map(|i| (i % 64) as u8).collect::<Vec<_>>(),
        )
        .unwrap();

        for (gu, dn, expected_bits) in [
            (w5.clone(), w6.clone(), (5u8, 6u8)),
            (w6.clone(), w4.clone(), (6u8, 4u8)),
            (w4.clone(), w5.clone(), (4u8, 5u8)),
        ] {
            let rec = ExpertRecord {
                layer: 3,
                expert: 7,
                status: RecordStatus::Measured,
                alpha: 0.2,
                gate_up: gu,
                down: dn,
            };
            let bytes = rec.encode();
            assert_eq!(
                ExpertRecord::peek_matrix_bits(&bytes).unwrap(),
                expected_bits
            );
            assert_eq!(ExpertRecord::decode(&bytes).unwrap(), rec);

            // Truncated before codec tags.
            assert!(ExpertRecord::decode(&bytes[..HEADER_BYTES + 1]).is_err());
            assert!(ExpertRecord::peek_matrix_bits(&bytes[..HEADER_BYTES + 1]).is_err());

            // Unknown codec tag.
            let mut bad_tag = bytes.clone();
            bad_tag[HEADER_BYTES + 1] = 99;
            assert!(ExpertRecord::decode(&bad_tag).is_err());
            assert!(ExpertRecord::peek_matrix_bits(&bad_tag).is_err());

            // Trailing byte.
            let mut trailing = bytes;
            trailing.push(0);
            assert!(ExpertRecord::decode(&trailing).is_err());
        }
    }
}
