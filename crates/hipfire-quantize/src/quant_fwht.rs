// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};

// ─── HFQ4-G256 Quantization ─────────────────────────────────────────────────

/// Quantize F32 weights to HFQ4-G256: flat 4-bit with 256-weight groups.
/// Block: [f32 scale][f32 zero][128B nibbles] = 136 bytes per 256 weights (0.531 B/w).
/// 18 VGPRs, 100% occupancy on RDNA1. Beats Q4_K at all matrix sizes.
/// CPU-side FWHT (Walsh-Hadamard Transform) on a 256-element group.
/// Matches the GPU-side fwht_forward_256 in turbo_common: signs1 → butterfly → scale → signs2.
pub(crate) fn cpu_fwht_256(x: &mut [f32], signs1: &[f32], signs2: &[f32]) {
    assert!(x.len() == 256);
    for i in 0..256 {
        x[i] *= signs1[i];
    }
    let mut stride = 1;
    while stride < 256 {
        let mut i = 0;
        while i < 256 {
            for j in 0..stride {
                let a = x[i + j];
                let b = x[i + j + stride];
                x[i + j] = a + b;
                x[i + j + stride] = a - b;
            }
            i += stride * 2;
        }
        stride <<= 1;
    }
    let scale = 0.0625; // 1/sqrt(256) = 1/16
    for i in 0..256 {
        x[i] *= scale * signs2[i];
    }
}
/// CPU-side FWHT on a 128-element group.
///
/// The transform is the same sign/butterfly/sign sequence as the G256
/// rotation, with `1/sqrt(128)` normalization.  MQ4G128V2 keeps this helper
/// separate from the legacy G128 encoder so its wire contract cannot be
/// mistaken for the old 72-byte MQ4G128 layout.
pub(crate) fn cpu_fwht_128(x: &mut [f32], signs1: &[f32], signs2: &[f32]) {
    assert!(x.len() == 128);
    assert!(signs1.len() == 128);
    assert!(signs2.len() == 128);
    for i in 0..128 {
        x[i] *= signs1[i];
    }
    let mut stride = 1;
    while stride < 128 {
        let mut i = 0;
        while i < 128 {
            for j in 0..stride {
                let a = x[i + j];
                let b = x[i + j + stride];
                x[i + j] = a + b;
                x[i + j + stride] = a - b;
            }
            i += stride * 2;
        }
        stride <<= 1;
    }
    let scale = 1.0f32 / (128.0f32).sqrt();
    for i in 0..128 {
        x[i] *= scale * signs2[i];
    }
}

/// Generate FWHT sign table (matches engine's gen_fwht_signs).
pub(crate) fn gen_fwht_signs(seed: u32, n: usize) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fffffff;
            if (state >> 16) & 1 == 1 {
                1.0f32
            } else {
                -1.0f32
            }
        })
        .collect()
}

/// MagnumQuant HFQ4-G256: FWHT-rotated 4-bit quantization.
/// Same binary format as HFQ4-G256 (136 bytes/group) — the rotation is baked
/// into the weights. The GEMV kernel rotates x instead of inverse-rotating w.
pub(crate) fn quantize_mq4g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 136;
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);

        // Copy group and pad to 256
        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);

        // Apply FWHT rotation — this equalizes outliers across the group
        cpu_fwht_256(&mut group, signs1, signs2);

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 15.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());

        for i in 0..128 {
            let lo_q = ((group[2 * i] - min_val) * inv_scale + 0.5) as u8;
            let hi_q = ((group[2 * i + 1] - min_val) * inv_scale + 0.5) as u8;
            output[out_off + 8 + i] = lo_q.min(15) | (hi_q.min(15) << 4);
        }
    }

    output
}

pub(crate) const MQ4V2_GROUP_BYTES: usize = 136;
pub(crate) const MQ4C_GROUP_BYTES: usize = 136;
pub(crate) const MQ6V2_GROUP_BYTES: usize = 200;
pub(crate) const MQ5V2_GROUP_BYTES: usize = 168;
/// MQ4G128V2 wire size: fp16 scale + fp16 zero + 64 B of nibble payload.
pub(crate) const MQ4G128V2_GROUP_BYTES: usize = 68;

/// MQ4CG256 encoder — single-scale per-256 asymmetric, fp16 header, 136 B/group (pad layout).
///
/// For each 256-weight group after FWHT:
///   lo = min(group); hi = max(group)
///   step_f32 = (hi - lo) / 15; scale=f16(step); zero=f16(lo)
///   st=f32(scale); z=f32(zero); // round-tripped
///   for i in 0..256: q[i]=clamp(rint((w[i]-z)/st),0,15)
/// Degenerate group (hi==lo): scale=0, zero=f16(lo), all q=0.
///
/// Pad layout (per weight tensor with `m` rows, `gpr = K/256` groups/row, `n = m*gpr`):
///   per group, 136 B stride: `[0..4)` fp16 header, `[4..8)` zero padding, `[8..136)` 128 B nibbles.
pub(crate) fn quantize_mq4cg256(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    let group_size = 256;
    let n = w.len();
    assert!(k % 256 == 0, "MQ4CG256 requires K % 256 == 0, got K={k}");
    let gpr = k / 256;
    let total_groups = m * gpr;
    assert_eq!(n, m * k, "w.len() {} != m*k {}*{}={}", n, m, k, m * k);
    let expected_len = total_groups * MQ4C_GROUP_BYTES;
    assert_eq!(expected_len, m * gpr * 136, "total bytes must be m*gpr*136");
    assert_eq!(expected_len, total_groups * 136);
    let mut output = vec![0u8; expected_len];
    for b in 0..total_groups {
        let start = b * group_size;
        let end = (start + group_size).min(n);
        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&w[start..end]);
        cpu_fwht_256(&mut group, signs1, signs2);
        let lo = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let step_f32 = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
        let sc_bits = if hi == lo { 0u16 } else { f32_to_f16(step_f32) };
        let z_bits = f32_to_f16(lo);
        let st = f16_to_f32(sc_bits);
        let z = f16_to_f32(z_bits);
        let degenerate = hi == lo || step_f32 == 0.0 || st == 0.0;
        let base = b * 136;
        output[base..base + 2].copy_from_slice(&sc_bits.to_le_bytes());
        output[base + 2..base + 4].copy_from_slice(&z_bits.to_le_bytes());
        if degenerate {
        } else {
            let inv = 1.0 / st;
            let mut q = [0u8; 256];
            for i in 0..256 {
                let qq = ((group[i] - z) * inv + 0.5).floor().clamp(0.0, 15.0) as u8;
                q[i] = qq;
            }
            for i in 0..128 {
                let lo_q = q[2 * i];
                let hi_q = q[2 * i + 1];
                output[base + 8 + i] = (lo_q & 0xF) | ((hi_q & 0xF) << 4);
            }
        }
    }
    assert_eq!(output.len(), m * gpr * 136);
    output
}

/// MQ4G256 v2 encoder — per-128 asymmetric, fp16 header, byte-identical nibble payload to v1.
///
/// See `docs/quant-formats/mq4-v2.md` §3. For each 256-weight group after FWHT:
/// for each half `h` in {0,1} over weights `128h..128h+127`:
///   lo = min(w in half); hi = max(w in half)
///   step_f32 = (hi-lo)/15; scale[h]=f16(step); zero[h]=f16(lo)
///   st=f32(scale[h]); z=f32(zero[h]); // round-tripped
///   for i in half: q[i]=clamp(rint((w[i]-z)/st),0,15)
/// Degenerate half (hi==lo): scale=0, zero=f16(lo), all q=0.
/// Header: [0..2) fp16 scale h0, [2..4) fp16 zero h0, [4..6) fp16 scale h1, [6..8) fp16 zero h1, [8..136) nibbles.
fn write_mq4g256v2_group(output: &mut [u8], scales: [u16; 2], zeros: [u16; 2], codes: &[u8]) {
    debug_assert_eq!(output.len(), MQ4V2_GROUP_BYTES);
    debug_assert_eq!(codes.len(), 256);
    output[..2].copy_from_slice(&scales[0].to_le_bytes());
    output[2..4].copy_from_slice(&zeros[0].to_le_bytes());
    output[4..6].copy_from_slice(&scales[1].to_le_bytes());
    output[6..8].copy_from_slice(&zeros[1].to_le_bytes());
    for i in 0..128 {
        output[8 + i] = codes[2 * i] | (codes[2 * i + 1] << 4);
    }
}

/// Pack already-selected MQ4V2 codes without applying FWHT or rounding again.
///
/// `headers` is one `[scale0, zero0, scale1, zero1]` F16-bit tuple per
/// 256-weight group. `codes` is row-major and contains one unpacked uint4 code
/// per weight. This is the export boundary used by learned-rounding tools.
pub(crate) fn pack_mq4g256v2_from_codes(
    m: usize,
    k: usize,
    headers: &[[u16; 4]],
    codes: &[u8],
) -> Result<Vec<u8>, String> {
    if k % 256 != 0 {
        return Err(format!(
            "MQ4V2 learned codes require K % 256 == 0, got K={k}"
        ));
    }
    let expected_codes = m
        .checked_mul(k)
        .ok_or_else(|| format!("MQ4V2 shape overflows: {m}x{k}"))?;
    if codes.len() != expected_codes {
        return Err(format!(
            "MQ4V2 learned code count {} != M*K {}",
            codes.len(),
            expected_codes
        ));
    }
    let group_count = expected_codes / 256;
    if headers.len() != group_count {
        return Err(format!(
            "MQ4V2 learned header count {} != M*K/256 {}",
            headers.len(),
            group_count
        ));
    }
    if let Some((index, code)) = codes.iter().enumerate().find(|(_, code)| **code > 15) {
        return Err(format!("MQ4V2 code {code} at index {index} exceeds uint4"));
    }

    let mut output = vec![0u8; group_count * MQ4V2_GROUP_BYTES];
    for group in 0..group_count {
        let header = headers[group];
        let group_codes = &codes[group * 256..(group + 1) * 256];
        for half in 0..2 {
            if header[half * 2] == 0
                && group_codes[half * 128..(half + 1) * 128]
                    .iter()
                    .any(|&code| code != 0)
            {
                return Err(format!(
                    "MQ4V2 group {group} half {half} has zero scale with nonzero codes"
                ));
            }
        }
        write_mq4g256v2_group(
            &mut output[group * MQ4V2_GROUP_BYTES..(group + 1) * MQ4V2_GROUP_BYTES],
            [header[0], header[2]],
            [header[1], header[3]],
            group_codes,
        );
    }
    Ok(output)
}

/// Pack the frozen C3 `[M,K/256,2,2]` F16 `(d,z)` grid and unpacked U8
/// codes directly. This function only serializes: it never applies FWHT or
/// selects a grid/code, so trained codes cross the export boundary exactly once.
pub(crate) fn pack_mq4g256v2_from_f16_grid(
    m: usize,
    k: usize,
    d_z_f16: &[u8],
    codes: &[u8],
) -> Result<Vec<u8>, String> {
    if k % 256 != 0 {
        return Err(format!("MQ4V2 final codes require K % 256 == 0, got K={k}"));
    }
    let group_count = m
        .checked_mul(k)
        .ok_or_else(|| format!("MQ4V2 shape overflows: {m}x{k}"))?
        / 256;
    let expected_grid_bytes = group_count
        .checked_mul(8)
        .ok_or_else(|| format!("MQ4V2 grid byte count overflows: {m}x{k}"))?;
    if d_z_f16.len() != expected_grid_bytes {
        return Err(format!(
            "MQ4V2 d_z_f16 byte count {} != M*K/256*2*2*2 {}",
            d_z_f16.len(),
            expected_grid_bytes
        ));
    }
    let headers: Vec<[u16; 4]> = d_z_f16
        .chunks_exact(8)
        .map(|bytes| {
            [
                u16::from_le_bytes([bytes[0], bytes[1]]),
                u16::from_le_bytes([bytes[2], bytes[3]]),
                u16::from_le_bytes([bytes[4], bytes[5]]),
                u16::from_le_bytes([bytes[6], bytes[7]]),
            ]
        })
        .collect();
    pack_mq4g256v2_from_codes(m, k, &headers, codes)
}

pub(crate) fn quantize_mq4g256v2(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    quantize_mq4g256v2_impl(w, m, k, signs1, signs2, false)
}

/// MQ4V2 with a symmetric per-128 grid in the existing affine wire format.
///
/// The stored zero point is exactly `-8*d`, so code 8 reconstructs zero and
/// shipped decoders remain byte-format compatible. The four scale candidates
/// mirror the runtime A4 producer ladder, shifted to the 15-interval midpoint
/// grid; selection includes fp16 round-trip error.
pub(crate) fn quantize_mq4g256v2_symmetric(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    quantize_mq4g256v2_impl(w, m, k, signs1, signs2, true)
}

fn quantize_mq4g256v2_impl(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
    symmetric: bool,
) -> Vec<u8> {
    assert!(k % 256 == 0, "MQ4V2 requires K % 256 == 0, got K={k}");
    assert_eq!(
        w.len(),
        m * k,
        "w.len() {} != m*k {}*{}={}",
        w.len(),
        m,
        k,
        m * k
    );
    let group_count = w.len() / 256;
    let mut output = vec![0u8; group_count * MQ4V2_GROUP_BYTES];
    for group_index in 0..group_count {
        let mut group = [0.0f32; 256];
        group.copy_from_slice(&w[group_index * 256..(group_index + 1) * 256]);
        cpu_fwht_256(&mut group, signs1, signs2);

        let mut scales = [0u16; 2];
        let mut zeros = [0u16; 2];
        let mut codes = [0u8; 256];
        for half in 0..2 {
            let offset = half * 128;
            let values = &group[offset..offset + 128];
            if symmetric {
                let (scale_bits, zero_bits) =
                    hipfire_quantize::mq_symmetric::quantize_symmetric_half(
                        values,
                        15,
                        &mut codes[offset..offset + 128],
                    );
                scales[half] = scale_bits;
                zeros[half] = zero_bits;
            } else {
                let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let step_f32 = if hi > lo { (hi - lo) / 15.0 } else { 0.0 };
                scales[half] = if hi == lo { 0 } else { f32_to_f16(step_f32) };
                zeros[half] = f32_to_f16(lo);
                let scale = f16_to_f32(scales[half]);
                let zero = f16_to_f32(zeros[half]);
                if hi != lo && step_f32 != 0.0 && scale != 0.0 {
                    let inverse = 1.0 / scale;
                    for i in 0..128 {
                        codes[offset + i] = ((group[offset + i] - zero) * inverse + 0.5)
                            .floor()
                            .clamp(0.0, 15.0) as u8;
                    }
                }
            }
        }
        write_mq4g256v2_group(
            &mut output[group_index * MQ4V2_GROUP_BYTES..(group_index + 1) * MQ4V2_GROUP_BYTES],
            scales,
            zeros,
            &codes,
        );
    }
    output
}

/// MQ4G128V2 encoder — row-local, per-128 asymmetric fp16 header.
///
/// Every logical row is tiled independently as `ceil(K / 128)` groups.  The
/// final group in a row is zero-padded before the FWHT, so no row can consume
/// its neighbour's values.  The wire group is exactly 68 bytes:
/// `[0..2)` fp16 scale, `[2..4)` fp16 zero, `[4..68)` 64 low-even nibbles.
pub(crate) fn quantize_mq4g128v2(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Result<Vec<u8>, String> {
    quantize_mq4g128v2_impl(w, m, k, signs1, signs2, false)
}

/// MQ4G128V2 with a symmetric per-128 grid in the unchanged 68-byte wire
/// group.
///
/// Same row-local zero-padded tiling and `cpu_fwht_128` rotation as
/// [`quantize_mq4g128v2`]; each rotated 128-group goes through the shared
/// `mq_symmetric::quantize_symmetric_half` (max code 15), so the stored zero
/// is exactly `f16(-8 * scale)` and code 8 reconstructs zero. An all-zero or
/// all-candidates-underflow group is `(scale 0, zero 0x8000)` with every code
/// 8 (byte `0x88`), exactly as that helper returns it. A group whose scale
/// overflows fp16 is an error, never a silent zero group.
pub(crate) fn quantize_mq4g128v2_symmetric(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Result<Vec<u8>, String> {
    quantize_mq4g128v2_impl(w, m, k, signs1, signs2, true)
}

fn quantize_mq4g128v2_impl(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
    symmetric: bool,
) -> Result<Vec<u8>, String> {
    const GROUP_SIZE: usize = 128;
    if m == 0 || k == 0 {
        return Err(format!(
            "MQ4G128V2 requires nonzero dimensions, got M={m} K={k}"
        ));
    }
    let expected_values = m
        .checked_mul(k)
        .ok_or_else(|| format!("MQ4G128V2 dimensions overflow: M={m} K={k}"))?;
    if w.len() != expected_values {
        return Err(format!(
            "MQ4G128V2 source length {} != M*K {}*{}={expected_values}",
            w.len(),
            m,
            k
        ));
    }
    if signs1.len() != GROUP_SIZE || signs2.len() != GROUP_SIZE {
        return Err(format!(
            "MQ4G128V2 requires 128 signs per table, got {} and {}",
            signs1.len(),
            signs2.len()
        ));
    }
    if signs1.iter().any(|value| !value.is_finite())
        || signs2.iter().any(|value| !value.is_finite())
    {
        return Err("MQ4G128V2 signs contain non-finite values".to_string());
    }
    if w.iter().any(|value| !value.is_finite()) {
        return Err("MQ4G128V2 source contains non-finite values".to_string());
    }
    let groups_per_row = k
        .checked_add(GROUP_SIZE - 1)
        .ok_or_else(|| format!("MQ4G128V2 K overflows group rounding: K={k}"))?
        / GROUP_SIZE;
    let total_groups = m
        .checked_mul(groups_per_row)
        .ok_or_else(|| "MQ4G128V2 group count overflows usize".to_string())?;
    let output_len = total_groups
        .checked_mul(MQ4G128V2_GROUP_BYTES)
        .ok_or_else(|| "MQ4G128V2 output length overflows usize".to_string())?;
    let mut output = vec![0u8; output_len];

    for row in 0..m {
        let row_start = row
            .checked_mul(k)
            .ok_or_else(|| format!("MQ4G128V2 row offset overflows at row {row}"))?;
        for group_index in 0..groups_per_row {
            let group_start = group_index
                .checked_mul(GROUP_SIZE)
                .ok_or_else(|| "MQ4G128V2 group offset overflows".to_string())?;
            let actual = k.saturating_sub(group_start).min(GROUP_SIZE);
            let mut group = [0.0f32; GROUP_SIZE];
            if actual != 0 {
                let source_start = row_start
                    .checked_add(group_start)
                    .ok_or_else(|| "MQ4G128V2 source offset overflows".to_string())?;
                let source_end = source_start
                    .checked_add(actual)
                    .ok_or_else(|| "MQ4G128V2 source end overflows".to_string())?;
                group[..actual].copy_from_slice(&w[source_start..source_end]);
            }
            cpu_fwht_128(&mut group, signs1, signs2);
            if group.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "MQ4G128V2 FWHT produced non-finite values at row {row}, group {group_index}"
                ));
            }
            let out_group = row
                .checked_mul(groups_per_row)
                .and_then(|base| base.checked_add(group_index))
                .and_then(|index| index.checked_mul(MQ4G128V2_GROUP_BYTES))
                .ok_or_else(|| "MQ4G128V2 output offset overflows".to_string())?;
            if symmetric {
                let mut codes = [0u8; GROUP_SIZE];
                let (scale_bits, zero_bits) =
                    hipfire_quantize::mq_symmetric::quantize_symmetric_half(&group, 15, &mut codes);
                let scale = f16_to_f32(scale_bits);
                let zero = f16_to_f32(zero_bits);
                if !scale.is_finite() || !zero.is_finite() {
                    return Err(format!(
                        "MQ4G128V2 symmetric header is non-finite at row {row}, group {group_index}"
                    ));
                }
                if scale_bits == 0 {
                    // Legitimate only for an all-zero group or one whose every
                    // scale candidate underflows fp16. The largest candidate
                    // is `amax / 7.5`; if it is representable, the helper
                    // skipped every candidate because of overflow.
                    let amax = group
                        .iter()
                        .fold(0.0f32, |acc, &value| acc.max(value.abs()));
                    if amax != 0.0 && f32_to_f16(amax / 7.5) != 0 {
                        return Err(format!(
                            "MQ4G128V2 symmetric scale overflows fp16 at row {row}, group {group_index}"
                        ));
                    }
                    if zero_bits != 0x8000 {
                        return Err(format!(
                            "MQ4G128V2 symmetric zero-scale header is not -0.0 at row {row}, group {group_index}"
                        ));
                    }
                } else if zero_bits != f32_to_f16(-8.0 * scale) {
                    return Err(format!(
                        "MQ4G128V2 symmetric zero is not -8*scale at row {row}, group {group_index}"
                    ));
                }
                output[out_group..out_group + 2].copy_from_slice(&scale_bits.to_le_bytes());
                output[out_group + 2..out_group + 4].copy_from_slice(&zero_bits.to_le_bytes());
                for index in 0..GROUP_SIZE / 2 {
                    output[out_group + 4 + index] =
                        (codes[2 * index] & 0x0f) | ((codes[2 * index + 1] & 0x0f) << 4);
                }
                continue;
            }
            let lo = group.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let range = hi - lo;
            if !range.is_finite() {
                return Err(format!(
                    "MQ4G128V2 range is non-finite at row {row}, group {group_index}"
                ));
            }
            let step = if hi > lo { range / 15.0 } else { 0.0 };
            if !step.is_finite() {
                return Err(format!(
                    "MQ4G128V2 scale is non-finite at row {row}, group {group_index}"
                ));
            }
            let mut scale_bits = f32_to_f16(step);
            let zero_bits = f32_to_f16(lo);
            let mut scale = f16_to_f32(scale_bits);
            let zero = f16_to_f32(zero_bits);
            if !zero.is_finite() {
                return Err(format!(
                    "MQ4G128V2 zero is non-finite at row {row}, group {group_index}"
                ));
            }
            // A constant group, or a step too small for fp16, has no usable
            // affine scale.  Keep the finite fp16 zero and q=0 so decode is
            // deterministic and does not divide by zero.
            let degenerate = hi == lo || step == 0.0 || scale == 0.0;
            if !degenerate && !scale.is_finite() {
                return Err(format!(
                    "MQ4G128V2 fp16 scale is non-finite at row {row}, group {group_index}"
                ));
            }
            if degenerate {
                scale_bits = 0;
                scale = 0.0;
            }
            output[out_group..out_group + 2].copy_from_slice(&scale_bits.to_le_bytes());
            output[out_group + 2..out_group + 4].copy_from_slice(&zero_bits.to_le_bytes());
            if !degenerate {
                let inv_scale = 1.0 / scale;
                if !inv_scale.is_finite() {
                    return Err(format!(
                        "MQ4G128V2 inverse scale is non-finite at row {row}, group {group_index}"
                    ));
                }
                for index in 0..GROUP_SIZE {
                    let normalized = (group[index] - zero) * inv_scale;
                    if !normalized.is_finite() {
                        return Err(format!(
                            "MQ4G128V2 quantization value is non-finite at row {row}, group {group_index}"
                        ));
                    }
                    let quantized = (normalized + 0.5).floor().clamp(0.0, 15.0) as u8;
                    let byte = out_group + 4 + index / 2;
                    if index & 1 == 0 {
                        output[byte] = quantized & 0x0f;
                    } else {
                        output[byte] |= (quantized & 0x0f) << 4;
                    }
                }
            }
        }
    }
    Ok(output)
}

/// MQ6G256V2 encoder — per-128 asymmetric fp16 header, neutral-size GEMM/GEMV.
///
/// Layout per 256-weight group: `[0..2) fp16 s0,[2..4) fp16 z0,[4..6) fp16 s1,[6..8) fp16 z1,[8..200) 192B packed 6-bit`.
/// Payload unchanged from MQ6G256: 4 values per 3 bytes (q0 | q1<<6, etc).
/// Half 0 covers q[0..128), half 1 q[128..256); reconstruction q*f32(s[h])+f32(z[h]).
/// Encoder round-trips s/z through fp16 before selecting q; degenerate half: scale=0, zero=f16(lo), q=0.
/// K%256 required.
pub(crate) fn quantize_mq6g256v2(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    assert!(k % 256 == 0, "MQ6G256V2 requires K % 256 == 0, got K={k}");
    let n = w.len();
    assert_eq!(n, m * k, "w.len() {} != m*k {}*{}={}", n, m, k, m * k);
    let gpr = k / 256;
    let total_groups = m * gpr;
    let block_bytes = MQ6V2_GROUP_BYTES;
    let mut output = vec![0u8; total_groups * block_bytes];
    for b in 0..total_groups {
        let start = b * 256;
        let mut group = [0.0f32; 256];
        group.copy_from_slice(&w[start..start + 256]);
        cpu_fwht_256(&mut group, signs1, signs2);
        let mut scales = [0u16; 2];
        let mut zeros = [0u16; 2];
        let mut sts = [0.0f32; 2];
        let mut zs = [0.0f32; 2];
        let mut degenerate = [false; 2];
        for h in 0..2 {
            let off = h * 128;
            let slice = &group[off..off + 128];
            let lo = slice.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let step_f32 = if hi > lo { (hi - lo) / 63.0 } else { 0.0 };
            let mut sc_bits = f32_to_f16(step_f32);
            if hi == lo {
                sc_bits = 0u16;
            }
            let z_bits = f32_to_f16(lo);
            let st = f16_to_f32(sc_bits);
            let z = f16_to_f32(z_bits);
            scales[h] = sc_bits;
            zeros[h] = z_bits;
            sts[h] = st;
            zs[h] = z;
            degenerate[h] = hi == lo || step_f32 == 0.0 || st == 0.0;
        }
        let out_off = b * block_bytes;
        output[out_off..out_off + 2].copy_from_slice(&scales[0].to_le_bytes());
        output[out_off + 2..out_off + 4].copy_from_slice(&zeros[0].to_le_bytes());
        output[out_off + 4..out_off + 6].copy_from_slice(&scales[1].to_le_bytes());
        output[out_off + 6..out_off + 8].copy_from_slice(&zeros[1].to_le_bytes());
        let mut q = [0u8; 256];
        for h in 0..2 {
            let off = h * 128;
            if degenerate[h] {
                for i in 0..128 {
                    q[off + i] = 0;
                }
            } else {
                let st = sts[h];
                let z = zs[h];
                let inv = 1.0 / st;
                for i in 0..128 {
                    let v = group[off + i];
                    let qq = ((v - z) * inv + 0.5).floor().clamp(0.0, 63.0) as u8;
                    q[off + i] = qq;
                }
            }
        }
        for i in (0..256).step_by(4) {
            let bo = out_off + 8 + (i / 4) * 3;
            let q0 = q[i] & 63;
            let q1 = q[i + 1] & 63;
            let q2 = q[i + 2] & 63;
            let q3 = q[i + 3] & 63;
            output[bo] = q0 | (q1 << 6);
            output[bo + 1] = (q1 >> 2) | (q2 << 4);
            output[bo + 2] = (q2 >> 4) | (q3 << 2);
        }
    }
    output
}

/// MQ6G256V2 with a symmetric per-128 grid in the existing affine wire format.
///
/// The stored zero point is exactly `-32*d`, so code 32 reconstructs zero
/// and shipped decoders stay byte-format compatible. Packing is unchanged
/// from [`quantize_mq6g256v2`] (only the per-half grid differs).
pub(crate) fn quantize_mq6g256v2_symmetric(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    quantize_mq6g256v2_impl(w, m, k, signs1, signs2, true)
}

fn quantize_mq6g256v2_impl(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
    symmetric: bool,
) -> Vec<u8> {
    assert!(k % 256 == 0, "MQ6G256V2 requires K % 256 == 0, got K={k}");
    let n = w.len();
    assert_eq!(n, m * k, "w.len() {} != m*k {}*{}={}", n, m, k, m * k);
    let gpr = k / 256;
    let total_groups = m * gpr;
    let block_bytes = MQ6V2_GROUP_BYTES;
    let mut output = vec![0u8; total_groups * block_bytes];
    for b in 0..total_groups {
        let start = b * 256;
        let mut group = [0.0f32; 256];
        group.copy_from_slice(&w[start..start + 256]);
        cpu_fwht_256(&mut group, signs1, signs2);
        let mut scales = [0u16; 2];
        let mut zeros = [0u16; 2];
        let mut sts = [0.0f32; 2];
        let mut zs = [0.0f32; 2];
        let mut degenerate = [false; 2];
        let mut q = [0u8; 256];
        for h in 0..2 {
            let off = h * 128;
            if symmetric {
                let (sc_bits, z_bits) = hipfire_quantize::mq_symmetric::quantize_symmetric_half(
                    &group[off..off + 128],
                    63,
                    &mut q[off..off + 128],
                );
                scales[h] = sc_bits;
                zeros[h] = z_bits;
                sts[h] = f16_to_f32(sc_bits);
                zs[h] = f16_to_f32(z_bits);
                degenerate[h] = sc_bits == 0;
                continue;
            }
            let slice = &group[off..off + 128];
            let lo = slice.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let step_f32 = if hi > lo { (hi - lo) / 63.0 } else { 0.0 };
            let mut sc_bits = f32_to_f16(step_f32);
            if hi == lo {
                sc_bits = 0u16;
            }
            let z_bits = f32_to_f16(lo);
            let st = f16_to_f32(sc_bits);
            let z = f16_to_f32(z_bits);
            scales[h] = sc_bits;
            zeros[h] = z_bits;
            sts[h] = st;
            zs[h] = z;
            degenerate[h] = hi == lo || step_f32 == 0.0 || st == 0.0;
        }
        let out_off = b * block_bytes;
        output[out_off..out_off + 2].copy_from_slice(&scales[0].to_le_bytes());
        output[out_off + 2..out_off + 4].copy_from_slice(&zeros[0].to_le_bytes());
        output[out_off + 4..out_off + 6].copy_from_slice(&scales[1].to_le_bytes());
        output[out_off + 6..out_off + 8].copy_from_slice(&zeros[1].to_le_bytes());
        if !symmetric {
            for h in 0..2 {
                let off = h * 128;
                if degenerate[h] {
                    for i in 0..128 {
                        q[off + i] = 0;
                    }
                } else {
                    let st = sts[h];
                    let z = zs[h];
                    let inv = 1.0 / st;
                    for i in 0..128 {
                        let v = group[off + i];
                        let qq = ((v - z) * inv + 0.5).floor().clamp(0.0, 63.0) as u8;
                        q[off + i] = qq;
                    }
                }
            }
        }
        for i in (0..256).step_by(4) {
            let bo = out_off + 8 + (i / 4) * 3;
            let q0 = q[i] & 63;
            let q1 = q[i + 1] & 63;
            let q2 = q[i + 2] & 63;
            let q3 = q[i + 3] & 63;
            output[bo] = q0 | (q1 << 6);
            output[bo + 1] = (q1 >> 2) | (q2 << 4);
            output[bo + 2] = (q2 >> 4) | (q3 << 2);
        }
    }
    output
}
/// MQ5G256V2 encoder — per-128 asymmetric fp16 header, neutral-size.
///
/// Layout per 256-weight group: `[0..2) fp16 s0,[2..4) fp16 z0,[4..6) fp16 s1,[6..8) fp16 z1,[8..168) 160B packed 5-bit`.
/// Payload unchanged from MQ5G256: 8 values per 5 bytes.
pub(crate) fn quantize_mq5g256v2(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    quantize_mq5g256v2_impl(w, m, k, signs1, signs2, false)
}

/// MQ5G256V2 with a symmetric per-128 grid in the existing affine wire format.
///
/// The stored zero point is exactly `-16*d`, so code 16 reconstructs zero
/// and shipped decoders stay byte-format compatible. The four scale
/// candidates mirror the runtime A4 producer ladder, shifted to the
/// 31-interval midpoint grid; selection includes fp16 round-trip error.
/// Packing is unchanged from [`quantize_mq5g256v2`] (only the per-half
/// scale/zero/code selection differs).
pub(crate) fn quantize_mq5g256v2_symmetric(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    quantize_mq5g256v2_impl(w, m, k, signs1, signs2, true)
}

fn quantize_mq5g256v2_impl(
    w: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
    symmetric: bool,
) -> Vec<u8> {
    assert!(k % 256 == 0, "MQ5G256V2 requires K % 256 == 0, got K={k}");
    let n = w.len();
    assert_eq!(n, m * k, "w.len() {} != m*k {}*{}={}", n, m, k, m * k);
    let gpr = k / 256;
    let total_groups = m * gpr;
    let block_bytes = MQ5V2_GROUP_BYTES;
    let mut output = vec![0u8; total_groups * block_bytes];
    for b in 0..total_groups {
        let start = b * 256;
        let mut group = [0.0f32; 256];
        group.copy_from_slice(&w[start..start + 256]);
        cpu_fwht_256(&mut group, signs1, signs2);
        let mut scales = [0u16; 2];
        let mut zeros = [0u16; 2];
        let mut sts = [0.0f32; 2];
        let mut zs = [0.0f32; 2];
        let mut degenerate = [false; 2];
        let mut q = [0u8; 256];
        for h in 0..2 {
            let off = h * 128;
            if symmetric {
                let (sc_bits, z_bits) = hipfire_quantize::mq_symmetric::quantize_symmetric_half(
                    &group[off..off + 128],
                    31,
                    &mut q[off..off + 128],
                );
                scales[h] = sc_bits;
                zeros[h] = z_bits;
                sts[h] = f16_to_f32(sc_bits);
                zs[h] = f16_to_f32(z_bits);
                degenerate[h] = sc_bits == 0;
                continue;
            }
            let slice = &group[off..off + 128];
            let lo = slice.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let step_f32 = if hi > lo { (hi - lo) / 31.0 } else { 0.0 };
            let mut sc_bits = f32_to_f16(step_f32);
            if hi == lo {
                sc_bits = 0u16;
            }
            let z_bits = f32_to_f16(lo);
            let st = f16_to_f32(sc_bits);
            let z = f16_to_f32(z_bits);
            scales[h] = sc_bits;
            zeros[h] = z_bits;
            sts[h] = st;
            zs[h] = z;
            degenerate[h] = hi == lo || step_f32 == 0.0 || st == 0.0;
        }
        let out_off = b * block_bytes;
        output[out_off..out_off + 2].copy_from_slice(&scales[0].to_le_bytes());
        output[out_off + 2..out_off + 4].copy_from_slice(&zeros[0].to_le_bytes());
        output[out_off + 4..out_off + 6].copy_from_slice(&scales[1].to_le_bytes());
        output[out_off + 6..out_off + 8].copy_from_slice(&zeros[1].to_le_bytes());
        if !symmetric {
            for h in 0..2 {
                let off = h * 128;
                if degenerate[h] {
                    for i in 0..128 {
                        q[off + i] = 0;
                    }
                } else {
                    let st = sts[h];
                    let z = zs[h];
                    let inv = 1.0 / st;
                    for i in 0..128 {
                        let v = group[off + i];
                        let qq = ((v - z) * inv + 0.5).floor().clamp(0.0, 31.0) as u8;
                        q[off + i] = qq;
                    }
                }
            }
        }
        for i in (0..256).step_by(8) {
            let bo = out_off + 8 + (i / 8) * 5;
            let q0 = q[i] & 31;
            let q1 = q[i + 1] & 31;
            let q2 = q[i + 2] & 31;
            let q3 = q[i + 3] & 31;
            let q4 = q[i + 4] & 31;
            let q5 = q[i + 5] & 31;
            let q6 = q[i + 6] & 31;
            let q7 = q[i + 7] & 31;
            output[bo] = q0 | (q1 << 5);
            output[bo + 1] = (q1 >> 3) | (q2 << 2) | (q3 << 7);
            output[bo + 2] = (q3 >> 1) | (q4 << 4);
            output[bo + 3] = (q4 >> 4) | (q5 << 1) | (q6 << 6);
            output[bo + 4] = (q6 >> 2) | (q7 << 3);
        }
    }
    output
}
/// MagnumQuant MQ6-G256: FWHT-rotated 6-bit quantization.
/// Same binary format as HFQ6-G256 (200 bytes/group) — the rotation is baked
/// into the weights. The GEMV kernel rotates x instead of inverse-rotating w.
pub(crate) fn quantize_mq6g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 200; // 8 (scale+zero) + 192 (packed 6-bit)
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);

        // Copy group and pad to 256
        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);

        // Apply FWHT rotation — this equalizes outliers across the group
        cpu_fwht_256(&mut group, signs1, signs2);

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 63.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());

        // Pack 4 values per 3 bytes: v0[5:0]|v1[1:0], v1[5:2]|v2[3:0], v2[5:4]|v3[5:0]
        for i in (0..256).step_by(4) {
            let q0 = ((group[i] - min_val) * inv_scale + 0.5) as u8;
            let q1 = ((group[i + 1] - min_val) * inv_scale + 0.5) as u8;
            let q2 = ((group[i + 2] - min_val) * inv_scale + 0.5) as u8;
            let q3 = ((group[i + 3] - min_val) * inv_scale + 0.5) as u8;
            let q0 = q0.min(63);
            let q1 = q1.min(63);
            let q2 = q2.min(63);
            let q3 = q3.min(63);

            let byte_off = 8 + (i / 4) * 3;
            output[out_off + byte_off] = q0 | (q1 << 6);
            output[out_off + byte_off + 1] = (q1 >> 2) | (q2 << 4);
            output[out_off + byte_off + 2] = (q2 >> 4) | (q3 << 2);
        }
    }

    output
}

/// MagnumQuant MQ5-G256: FWHT-rotated 5-bit quantization.
/// 168 bytes/group = 8 B affine header (f32 scale + f32 min) + 160 B payload
/// (5 bits x 256 weights = 1280 bits). 5.25 bpw. Sits between MQ4 (136 B/group)
/// and MQ6 (200 B/group). The 5-bit codes cross byte boundaries: 8 values pack
/// into 5 bytes (8*5 = 40 bits). The rotation is baked into the weights; the
/// GEMV kernel rotates x instead of inverse-rotating w.
///
/// Pack layout (q0..q7 each 5-bit, clamped to 31), per 5-byte chunk:
///   b0 = q0        | (q1 << 5)              // q0[4:0], q1[2:0]
///   b1 = (q1 >> 3) | (q2 << 2) | (q3 << 7)  // q1[4:3], q2[4:0], q3[0]
///   b2 = (q3 >> 1) | (q4 << 4)              // q3[4:1], q4[3:0]
///   b3 = (q4 >> 4) | (q5 << 1) | (q6 << 6)  // q4[4], q5[4:0], q6[1:0]
///   b4 = (q6 >> 2) | (q7 << 3)              // q6[4:2], q7[4:0]
/// The HIP unpacker reverses this (read 5 bytes -> 8 codes), then
///   val = q * scale + min.
pub(crate) fn quantize_mq5g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 168; // 8 (scale+min) + 160 (packed 5-bit)
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);

        // Copy group and pad to 256
        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);

        // Apply FWHT rotation — this equalizes outliers across the group
        cpu_fwht_256(&mut group, signs1, signs2);

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 31.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());

        // Pack 8 values per 5 bytes (8*5 = 40 bits). 256/8 = 32 chunks ->
        // 32*5 = 160 payload bytes. byte_off = 8 + (i/8)*5.
        for i in (0..256).step_by(8) {
            let q0 = (((group[i] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q1 = (((group[i + 1] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q2 = (((group[i + 2] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q3 = (((group[i + 3] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q4 = (((group[i + 4] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q5 = (((group[i + 5] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q6 = (((group[i + 6] - min_val) * inv_scale + 0.5) as u8).min(31);
            let q7 = (((group[i + 7] - min_val) * inv_scale + 0.5) as u8).min(31);

            let byte_off = 8 + (i / 8) * 5;
            output[out_off + byte_off] = q0 | (q1 << 5);
            output[out_off + byte_off + 1] = (q1 >> 3) | (q2 << 2) | (q3 << 7);
            output[out_off + byte_off + 2] = (q3 >> 1) | (q4 << 4);
            output[out_off + byte_off + 3] = (q4 >> 4) | (q5 << 1) | (q6 << 6);
            output[out_off + byte_off + 4] = (q6 >> 2) | (q7 << 3);
        }
    }

    output
}

/// MagnumQuant MQ8-G256: FWHT-rotated symmetric INT8 quantization.
/// Format: [f16 scale][int8 × 256] = 258 bytes per 256 weights (1.008 B/w).
/// Symmetric: scale = max(abs(group)) / 127, q = round(val / scale), no zero-point.
/// Target: dp4a (v_dot4_i32_iu8) on gfx1100 for 4x VALU throughput.
pub(crate) fn quantize_mq8g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 258; // 2 (f16 scale) + 256 (int8 values)
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);

        // Copy and pad to 256
        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);

        // FWHT rotation
        cpu_fwht_256(&mut group, signs1, signs2);

        // Symmetric quantization: scale = max(|val|) / 127
        let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };

        let out_off = b * block_bytes;
        // Store scale as f16 (2 bytes)
        let scale_f16 = f32_to_f16(scale);
        output[out_off] = (scale_f16 & 0xFF) as u8;
        output[out_off + 1] = (scale_f16 >> 8) as u8;

        // Quantize to signed INT8
        for i in 0..256 {
            let q = (group[i] * inv_scale).round().clamp(-128.0, 127.0) as i8;
            output[out_off + 2 + i] = q as u8;
        }
    }

    output
}

pub(crate) fn quantize_hfq4g256(f32_data: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 136;
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);
        let group = &f32_data[start..end];

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 15.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());

        let actual_len = end - start;
        // Pack 256 weights into 128 bytes of nibbles
        // byte[i] = weight[2*i] (lo nibble) | weight[2*i+1] (hi nibble)
        for i in 0..128 {
            let idx_lo = 2 * i;
            let idx_hi = 2 * i + 1;
            let lo_val = if idx_lo < actual_len {
                group[idx_lo]
            } else {
                min_val
            };
            let hi_val = if idx_hi < actual_len {
                group[idx_hi]
            } else {
                min_val
            };

            let lo_q = ((lo_val - min_val) * inv_scale + 0.5) as u8;
            let hi_q = ((hi_val - min_val) * inv_scale + 0.5) as u8;

            output[out_off + 8 + i] = lo_q.min(15) | (hi_q.min(15) << 4);
        }
    }

    output
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mq4g256v2_roundtrip_shape() {
        let m = 2usize;
        let k = 256usize;
        let w: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01).sin()).collect();
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let blob = quantize_mq4g256v2(&w, m, k, &s1, &s2);
        let n_blocks = (w.len() + 255) / 256;
        assert_eq!(blob.len(), n_blocks * MQ4V2_GROUP_BYTES);
        assert_eq!(MQ4V2_GROUP_BYTES, 136);
        // header 8B + 128B payload per block, nibbles present
        assert!(blob.len() >= 136);
    }

    #[test]
    fn mq4g256v2_learned_code_export_is_byte_exact() {
        let m = 2usize;
        let k = 512usize;
        let w: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.03125).sin() * 3.0) + (i % 11) as f32)
            .collect();
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let encoded = quantize_mq4g256v2(&w, m, k, &s1, &s2);
        let mut headers = Vec::new();
        let mut codes = Vec::new();
        for block in encoded.chunks_exact(MQ4V2_GROUP_BYTES) {
            headers.push([
                u16::from_le_bytes([block[0], block[1]]),
                u16::from_le_bytes([block[2], block[3]]),
                u16::from_le_bytes([block[4], block[5]]),
                u16::from_le_bytes([block[6], block[7]]),
            ]);
            for &packed in &block[8..] {
                codes.push(packed & 0x0f);
                codes.push(packed >> 4);
            }
        }
        let repacked = pack_mq4g256v2_from_codes(m, k, &headers, &codes).unwrap();
        assert_eq!(repacked, encoded);
        let d_z_f16: Vec<u8> = headers
            .iter()
            .flat_map(|header| header.iter().flat_map(|bits| bits.to_le_bytes()))
            .collect();
        let repacked_from_grid = pack_mq4g256v2_from_f16_grid(m, k, &d_z_f16, &codes).unwrap();
        assert_eq!(repacked_from_grid, encoded);
    }

    #[test]
    fn mq4cg256_pad_layout_136() {
        let m = 2usize;
        let k = 512usize;
        let w: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.5).collect();
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let blob = quantize_mq4cg256(&w, m, k, &s1, &s2);
        let gpr = k / 256;
        assert_eq!(blob.len(), m * gpr * MQ4C_GROUP_BYTES);
        assert_eq!(MQ4C_GROUP_BYTES, 136);
        // pad bytes [4..8) must be zero
        for g in 0..m * gpr {
            let base = g * 136;
            assert_eq!(
                &blob[base + 4..base + 8],
                &[0u8; 4],
                "pad bytes must be zero at group {g}"
            );
            // header scale/zero are fp16 values — at least not all zero for non-degenerate
            // (first group should have non-zero scale for this synthetic data)
        }
    }

    #[test]
    fn mq4g128v2_is_row_local_and_ceil_tiled() {
        let m = 2usize;
        let k = 129usize;
        let signs1 = gen_fwht_signs(43, 128);
        let signs2 = gen_fwht_signs(1043, 128);
        let w: Vec<f32> = (0..m * k)
            .map(|index| (index as f32 * 0.037).sin())
            .collect();
        let blob = quantize_mq4g128v2(&w, m, k, &signs1, &signs2).expect("encode");
        assert_eq!(blob.len(), m * k.div_ceil(128) * MQ4G128V2_GROUP_BYTES);
        assert_eq!(MQ4G128V2_GROUP_BYTES, 68);
        // Encoding each row independently must produce the exact corresponding
        // slices; a flat ceil over M*K would leak row 0's tail into row 1.
        for row in 0..m {
            let one = quantize_mq4g128v2(&w[row * k..(row + 1) * k], 1, k, &signs1, &signs2)
                .expect("single-row encode");
            let start = row * k.div_ceil(128) * MQ4G128V2_GROUP_BYTES;
            assert_eq!(
                &blob[start..start + one.len()],
                one.as_slice(),
                "row {row} was not encoded independently"
            );
        }
        for group in blob.chunks_exact(MQ4G128V2_GROUP_BYTES) {
            assert!(f16_to_f32(u16::from_le_bytes([group[0], group[1]])).is_finite());
            assert!(f16_to_f32(u16::from_le_bytes([group[2], group[3]])).is_finite());
        }
    }

    // ---- symmetric MQ4G128V2 (qt53) -------------------------------------

    /// Verbatim copy of `quantize_mq4g128v2` before the symmetric variant
    /// was added. It is the byte-identity oracle for the asymmetric path.
    fn frozen_quantize_mq4g128v2(
        w: &[f32],
        m: usize,
        k: usize,
        signs1: &[f32],
        signs2: &[f32],
    ) -> Result<Vec<u8>, String> {
        const GROUP_SIZE: usize = 128;
        if m == 0 || k == 0 {
            return Err(format!(
                "MQ4G128V2 requires nonzero dimensions, got M={m} K={k}"
            ));
        }
        let expected_values = m
            .checked_mul(k)
            .ok_or_else(|| format!("MQ4G128V2 dimensions overflow: M={m} K={k}"))?;
        if w.len() != expected_values {
            return Err(format!(
                "MQ4G128V2 source length {} != M*K {}*{}={expected_values}",
                w.len(),
                m,
                k
            ));
        }
        if signs1.len() != GROUP_SIZE || signs2.len() != GROUP_SIZE {
            return Err(format!(
                "MQ4G128V2 requires 128 signs per table, got {} and {}",
                signs1.len(),
                signs2.len()
            ));
        }
        if signs1.iter().any(|value| !value.is_finite())
            || signs2.iter().any(|value| !value.is_finite())
        {
            return Err("MQ4G128V2 signs contain non-finite values".to_string());
        }
        if w.iter().any(|value| !value.is_finite()) {
            return Err("MQ4G128V2 source contains non-finite values".to_string());
        }
        let groups_per_row = k
            .checked_add(GROUP_SIZE - 1)
            .ok_or_else(|| format!("MQ4G128V2 K overflows group rounding: K={k}"))?
            / GROUP_SIZE;
        let total_groups = m
            .checked_mul(groups_per_row)
            .ok_or_else(|| "MQ4G128V2 group count overflows usize".to_string())?;
        let output_len = total_groups
            .checked_mul(MQ4G128V2_GROUP_BYTES)
            .ok_or_else(|| "MQ4G128V2 output length overflows usize".to_string())?;
        let mut output = vec![0u8; output_len];

        for row in 0..m {
            let row_start = row
                .checked_mul(k)
                .ok_or_else(|| format!("MQ4G128V2 row offset overflows at row {row}"))?;
            for group_index in 0..groups_per_row {
                let group_start = group_index
                    .checked_mul(GROUP_SIZE)
                    .ok_or_else(|| "MQ4G128V2 group offset overflows".to_string())?;
                let actual = k.saturating_sub(group_start).min(GROUP_SIZE);
                let mut group = [0.0f32; GROUP_SIZE];
                if actual != 0 {
                    let source_start = row_start
                        .checked_add(group_start)
                        .ok_or_else(|| "MQ4G128V2 source offset overflows".to_string())?;
                    let source_end = source_start
                        .checked_add(actual)
                        .ok_or_else(|| "MQ4G128V2 source end overflows".to_string())?;
                    group[..actual].copy_from_slice(&w[source_start..source_end]);
                }
                cpu_fwht_128(&mut group, signs1, signs2);
                if group.iter().any(|value| !value.is_finite()) {
                    return Err(format!(
                        "MQ4G128V2 FWHT produced non-finite values at row {row}, group {group_index}"
                    ));
                }
                let lo = group.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let range = hi - lo;
                if !range.is_finite() {
                    return Err(format!(
                        "MQ4G128V2 range is non-finite at row {row}, group {group_index}"
                    ));
                }
                let step = if hi > lo { range / 15.0 } else { 0.0 };
                if !step.is_finite() {
                    return Err(format!(
                        "MQ4G128V2 scale is non-finite at row {row}, group {group_index}"
                    ));
                }
                let mut scale_bits = f32_to_f16(step);
                let zero_bits = f32_to_f16(lo);
                let mut scale = f16_to_f32(scale_bits);
                let zero = f16_to_f32(zero_bits);
                if !zero.is_finite() {
                    return Err(format!(
                        "MQ4G128V2 zero is non-finite at row {row}, group {group_index}"
                    ));
                }
                let degenerate = hi == lo || step == 0.0 || scale == 0.0;
                if !degenerate && !scale.is_finite() {
                    return Err(format!(
                        "MQ4G128V2 fp16 scale is non-finite at row {row}, group {group_index}"
                    ));
                }
                if degenerate {
                    scale_bits = 0;
                    scale = 0.0;
                }
                let out_group = row
                    .checked_mul(groups_per_row)
                    .and_then(|base| base.checked_add(group_index))
                    .and_then(|index| index.checked_mul(MQ4G128V2_GROUP_BYTES))
                    .ok_or_else(|| "MQ4G128V2 output offset overflows".to_string())?;
                output[out_group..out_group + 2].copy_from_slice(&scale_bits.to_le_bytes());
                output[out_group + 2..out_group + 4].copy_from_slice(&zero_bits.to_le_bytes());
                if !degenerate {
                    let inv_scale = 1.0 / scale;
                    if !inv_scale.is_finite() {
                        return Err(format!(
                            "MQ4G128V2 inverse scale is non-finite at row {row}, group {group_index}"
                        ));
                    }
                    for index in 0..GROUP_SIZE {
                        let normalized = (group[index] - zero) * inv_scale;
                        if !normalized.is_finite() {
                            return Err(format!(
                                "MQ4G128V2 quantization value is non-finite at row {row}, group {group_index}"
                            ));
                        }
                        let quantized = (normalized + 0.5).floor().clamp(0.0, 15.0) as u8;
                        let byte = out_group + 4 + index / 2;
                        if index & 1 == 0 {
                            output[byte] = quantized & 0x0f;
                        } else {
                            output[byte] |= (quantized & 0x0f) << 4;
                        }
                    }
                }
            }
        }
        Ok(output)
    }

    fn sym_signs() -> (Vec<f32>, Vec<f32>) {
        (gen_fwht_signs(43, 128), gen_fwht_signs(1043, 128))
    }

    /// Deterministic xorshift32 values uniform in `[-amplitude, amplitude)`.
    fn sym_values(seed: u32, n: usize, amplitude: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (((state >> 8) as f32) / 8_388_608.0 - 1.0) * amplitude
            })
            .collect()
    }

    /// Exact inverse of `cpu_fwht_128`: `D1 * c * H * D2` (the forward
    /// transform is `D2 * c * H * D1` with `H * H = 128 I`, `c = 1/sqrt(128)`).
    fn sym_ifwht_128(x: &mut [f32], signs1: &[f32], signs2: &[f32]) {
        assert_eq!(x.len(), 128);
        for i in 0..128 {
            x[i] *= signs2[i];
        }
        let mut stride = 1;
        while stride < 128 {
            let mut i = 0;
            while i < 128 {
                for j in 0..stride {
                    let a = x[i + j];
                    let b = x[i + j + stride];
                    x[i + j] = a + b;
                    x[i + j + stride] = a - b;
                }
                i += stride * 2;
            }
            stride <<= 1;
        }
        let scale = 1.0f32 / (128.0f32).sqrt();
        for i in 0..128 {
            x[i] *= scale * signs1[i];
        }
    }

    fn sym_header(group: &[u8]) -> (u16, u16) {
        (
            u16::from_le_bytes([group[0], group[1]]),
            u16::from_le_bytes([group[2], group[3]]),
        )
    }

    fn sym_codes(group: &[u8]) -> Vec<u8> {
        let mut codes = Vec::with_capacity(128);
        for &byte in &group[4..MQ4G128V2_GROUP_BYTES] {
            codes.push(byte & 0x0f);
            codes.push(byte >> 4);
        }
        codes
    }

    #[test]
    fn mq4g128v2_symmetric_test_inverse_inverts_forward() {
        let (s1, s2) = sym_signs();
        let source = sym_values(7, 128, 1.0);
        let mut x = source.clone();
        cpu_fwht_128(&mut x, &s1, &s2);
        sym_ifwht_128(&mut x, &s1, &s2);
        for (a, b) in x.iter().zip(&source) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn mq4g128v2_symmetric_shapes_row_local_and_deterministic() {
        let (s1, s2) = sym_signs();
        for m in [1usize, 2] {
            for k in [127usize, 128, 129, 512] {
                let w = sym_values((m * 1000 + k) as u32, m * k, 0.7);
                let blob = quantize_mq4g128v2_symmetric(&w, m, k, &s1, &s2).expect("encode");
                let groups_per_row = k.div_ceil(128);
                let row_bytes = groups_per_row * MQ4G128V2_GROUP_BYTES;
                assert_eq!(
                    blob.len(),
                    m * groups_per_row * MQ4G128V2_GROUP_BYTES,
                    "m={m} k={k}"
                );
                // Determinism.
                assert_eq!(
                    blob,
                    quantize_mq4g128v2_symmetric(&w, m, k, &s1, &s2).unwrap(),
                    "m={m} k={k}"
                );
                // Encoding each row alone is identical to its slice.
                for row in 0..m {
                    let one =
                        quantize_mq4g128v2_symmetric(&w[row * k..(row + 1) * k], 1, k, &s1, &s2)
                            .expect("single-row encode");
                    assert_eq!(
                        &blob[row * row_bytes..(row + 1) * row_bytes],
                        one.as_slice(),
                        "row {row} m={m} k={k}"
                    );
                }
                if m == 2 {
                    let mut mutated = w.clone();
                    for value in &mut mutated[k..] {
                        *value = -*value * 1.5 + 0.25;
                    }
                    let other = quantize_mq4g128v2_symmetric(&mutated, m, k, &s1, &s2).unwrap();
                    assert_eq!(
                        &other[..row_bytes],
                        &blob[..row_bytes],
                        "row 0 moved, k={k}"
                    );
                    assert_ne!(
                        &other[row_bytes..],
                        &blob[row_bytes..],
                        "row 1 unchanged, k={k}"
                    );
                    let mut mutated = w.clone();
                    for value in &mut mutated[..k] {
                        *value = -*value * 1.5 + 0.25;
                    }
                    let other = quantize_mq4g128v2_symmetric(&mutated, m, k, &s1, &s2).unwrap();
                    assert_eq!(
                        &other[row_bytes..],
                        &blob[row_bytes..],
                        "row 1 moved, k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn mq4g128v2_symmetric_headers_are_symmetric_and_finite() {
        let (s1, s2) = sym_signs();
        let amplitudes = [1.0e3f32, 4.0, 1.0, 1.0e-2, 1.0e-4, 1.0e-6, 6.0e-7, 1.0e-9];
        let mut live = 0usize;
        let mut zero_scale = 0usize;
        for (amplitude_index, &amplitude) in amplitudes.iter().enumerate() {
            for seed in 1u32..=12 {
                let w = sym_values(seed * 31 + amplitude_index as u32, 2 * 129, amplitude);
                let blob = quantize_mq4g128v2_symmetric(&w, 2, 129, &s1, &s2).expect("encode");
                for group in blob.chunks_exact(MQ4G128V2_GROUP_BYTES) {
                    let (scale_bits, zero_bits) = sym_header(group);
                    let scale = f16_to_f32(scale_bits);
                    assert!(scale.is_finite() && scale >= 0.0 && scale_bits >> 15 == 0);
                    assert!(f16_to_f32(zero_bits).is_finite());
                    assert_eq!(
                        zero_bits,
                        f32_to_f16(-8.0 * f16_to_f32(scale_bits)),
                        "amplitude={amplitude} seed={seed}"
                    );
                    if scale_bits == 0 {
                        zero_scale += 1;
                        assert_eq!(zero_bits, 0x8000);
                        assert!(group[4..].iter().all(|&byte| byte == 0x88));
                    } else {
                        live += 1;
                    }
                }
            }
        }
        assert!(
            live > 0 && zero_scale > 0,
            "live={live} zero_scale={zero_scale}"
        );
    }

    #[test]
    fn mq4g128v2_symmetric_degenerate_and_extreme_groups() {
        let (s1, s2) = sym_signs();
        // All-zero group (including -0.0).
        let mut zeros = vec![0.0f32; 128];
        zeros[9] = -0.0;
        let blob = quantize_mq4g128v2_symmetric(&zeros, 1, 128, &s1, &s2).unwrap();
        assert_eq!(sym_header(&blob), (0, 0x8000));
        assert!(blob[4..].iter().all(|&byte| byte == 0x88));
        // Subnormal / tiny group: every scale candidate underflows fp16.
        let mut tiny = vec![1.0e-9f32; 128];
        tiny[3] = -1.0e-9;
        tiny[100] = 0.5e-9;
        let blob = quantize_mq4g128v2_symmetric(&tiny, 1, 128, &s1, &s2).unwrap();
        assert_eq!(sym_header(&blob), (0, 0x8000));
        assert!(blob[4..].iter().all(|&byte| byte == 0x88));
        // The asymmetric encoder keeps its own q=0 convention for the same input.
        let asym = quantize_mq4g128v2(&tiny, 1, 128, &s1, &s2).unwrap();
        assert_ne!(asym[4..], blob[4..]);
        // Constant group: whatever the rotation makes of it, the header is
        // finite and exactly symmetric.
        let constant = vec![0.37f32; 128];
        let blob = quantize_mq4g128v2_symmetric(&constant, 1, 128, &s1, &s2).unwrap();
        let (scale_bits, zero_bits) = sym_header(&blob);
        assert!(f16_to_f32(scale_bits).is_finite());
        assert_eq!(zero_bits, f32_to_f16(-8.0 * f16_to_f32(scale_bits)));
        // Large-but-finite values: finite headers or a clean Err, never a
        // panic or an inf header.
        for fill in [100.0f32, 6.0e4] {
            let large = vec![fill; 128];
            match quantize_mq4g128v2_symmetric(&large, 1, 128, &s1, &s2) {
                Ok(blob) => {
                    let (scale_bits, zero_bits) = sym_header(&blob);
                    assert!(f16_to_f32(scale_bits).is_finite());
                    assert!(f16_to_f32(zero_bits).is_finite());
                    assert_eq!(zero_bits, f32_to_f16(-8.0 * f16_to_f32(scale_bits)));
                }
                Err(error) => assert!(error.contains("overflow"), "{error}"),
            }
        }
        assert!(quantize_mq4g128v2_symmetric(&vec![100.0f32; 128], 1, 128, &s1, &s2).is_ok());
        // One huge spike rotates to a flat ~8.8e5 magnitude: every scale
        // candidate's zero (-8*scale) overflows fp16, so the helper returns a
        // zero-scale header; the encoder must refuse it, not store it.
        let mut spike = vec![0.0f32; 128];
        spike[5] = 1.0e7;
        let error = quantize_mq4g128v2_symmetric(&spike, 1, 128, &s1, &s2).unwrap_err();
        assert!(error.contains("overflow"), "{error}");
    }

    #[test]
    fn mq4g128v2_symmetric_rejects_invalid_inputs_like_asymmetric() {
        let (s1, s2) = sym_signs();
        let good = vec![0.25f32; 128];
        let mut nan = good.clone();
        nan[17] = f32::NAN;
        let mut pos_inf = good.clone();
        pos_inf[0] = f32::INFINITY;
        let mut neg_inf = good.clone();
        neg_inf[127] = f32::NEG_INFINITY;
        let mut bad_sign = s1.clone();
        bad_sign[4] = f32::NAN;
        let long_signs = gen_fwht_signs(43, 129);
        let cases: Vec<(Vec<f32>, usize, usize, Vec<f32>, Vec<f32>)> = vec![
            (vec![], 0, 128, s1.clone(), s2.clone()),
            (vec![], 1, 0, s1.clone(), s2.clone()),
            (good[..127].to_vec(), 1, 128, s1.clone(), s2.clone()),
            (good.clone(), 1, 128, s1[..127].to_vec(), s2.clone()),
            (good.clone(), 1, 128, s1.clone(), long_signs),
            (good.clone(), 1, 128, bad_sign, s2.clone()),
            (nan, 1, 128, s1.clone(), s2.clone()),
            (pos_inf, 1, 128, s1.clone(), s2.clone()),
            (neg_inf, 1, 128, s1.clone(), s2.clone()),
        ];
        for (index, (w, m, k, a, b)) in cases.iter().enumerate() {
            let symmetric = quantize_mq4g128v2_symmetric(w, *m, *k, a, b);
            assert!(symmetric.is_err(), "case {index} accepted");
            assert_eq!(
                symmetric,
                quantize_mq4g128v2(w, *m, *k, a, b),
                "case {index}"
            );
        }
    }

    #[test]
    fn mq4g128v2_symmetric_low_even_nibble_layout() {
        let (s1, s2) = sym_signs();
        // Craft rotated-domain targets whose codes are scale-independent:
        // +4.0 clamps to code 15 for every scale candidate, 0.0 is code 8.
        for (even, odd, expected) in [(4.0f32, 0.0f32, 0x8fu8), (0.0, 4.0, 0xf8)] {
            let mut source = [0.0f32; 128];
            for (index, value) in source.iter_mut().enumerate() {
                *value = if index % 2 == 0 { even } else { odd };
            }
            sym_ifwht_128(&mut source, &s1, &s2);
            let blob = quantize_mq4g128v2_symmetric(&source, 1, 128, &s1, &s2).unwrap();
            assert_eq!(blob.len(), MQ4G128V2_GROUP_BYTES);
            assert!(
                blob[4..].iter().all(|&byte| byte == expected),
                "even={even} odd={odd} got {:02x?}",
                &blob[4..12]
            );
        }
        // Against the shared helper on the rotated group: byte i = q[2i] | q[2i+1] << 4.
        let source = sym_values(99, 128, 0.5);
        let mut rotated = [0.0f32; 128];
        rotated.copy_from_slice(&source);
        cpu_fwht_128(&mut rotated, &s1, &s2);
        let mut codes = [0u8; 128];
        let (scale_bits, zero_bits) =
            hipfire_quantize::mq_symmetric::quantize_symmetric_half(&rotated, 15, &mut codes);
        let blob = quantize_mq4g128v2_symmetric(&source, 1, 128, &s1, &s2).unwrap();
        assert_eq!(sym_header(&blob), (scale_bits, zero_bits));
        for index in 0..64 {
            assert_eq!(
                blob[4 + index],
                codes[2 * index] | (codes[2 * index + 1] << 4)
            );
        }
        assert_eq!(sym_codes(&blob), codes.to_vec());
    }

    #[test]
    fn mq4g128v2_symmetric_decodes_within_half_a_step() {
        let (s1, s2) = sym_signs();
        let mut checked = 0usize;
        for (m, k, amplitude) in [
            (2usize, 129usize, 0.8f32),
            (1, 512, 0.05),
            (2, 128, 3.0),
            (1, 127, 1.0e-3),
        ] {
            let w = sym_values((k * 7 + m) as u32, m * k, amplitude);
            let blob = quantize_mq4g128v2_symmetric(&w, m, k, &s1, &s2).unwrap();
            let groups_per_row = k.div_ceil(128);
            for row in 0..m {
                for group_index in 0..groups_per_row {
                    let group = &blob[(row * groups_per_row + group_index) * MQ4G128V2_GROUP_BYTES
                        ..(row * groups_per_row + group_index + 1) * MQ4G128V2_GROUP_BYTES];
                    let (scale_bits, zero_bits) = sym_header(group);
                    let scale = f16_to_f32(scale_bits);
                    let zero = f16_to_f32(zero_bits);
                    assert!(scale > 0.0);
                    let mut source = [0.0f32; 128];
                    let start = group_index * 128;
                    let actual = k.saturating_sub(start).min(128);
                    source[..actual].copy_from_slice(&w[row * k + start..row * k + start + actual]);
                    let mut rotated = source;
                    cpu_fwht_128(&mut rotated, &s1, &s2);
                    let codes = sym_codes(group);
                    let mut decoded = [0.0f32; 128];
                    let mut clamped = false;
                    let mut rotated_sq_err = 0.0f64;
                    for index in 0..128 {
                        decoded[index] = codes[index] as f32 * scale + zero;
                        let lo = zero;
                        let hi = 15.0 * scale + zero;
                        let error = (decoded[index] - rotated[index]).abs();
                        rotated_sq_err += f64::from(error) * f64::from(error);
                        if rotated[index] >= lo && rotated[index] <= hi {
                            assert!(
                                error <= scale * 0.5 * 1.001 + 1e-6,
                                "row {row} group {group_index} i={index}: err {error} scale {scale}"
                            );
                            checked += 1;
                        } else {
                            clamped = true;
                        }
                    }
                    // The rotation is orthonormal, so the original-domain L2
                    // error equals the rotated-domain one.
                    let mut reconstructed = decoded;
                    sym_ifwht_128(&mut reconstructed, &s1, &s2);
                    let original_sq_err: f64 = reconstructed
                        .iter()
                        .zip(&source)
                        .map(|(a, b)| f64::from(a - b) * f64::from(a - b))
                        .sum();
                    assert!(
                        (original_sq_err - rotated_sq_err).abs()
                            <= 1e-3 * rotated_sq_err.max(1e-12) + 1e-12,
                        "{original_sq_err} vs {rotated_sq_err}"
                    );
                    if !clamped {
                        let bound = (128.0f64).sqrt() * f64::from(scale) * 0.5 * 1.001 + 1e-5;
                        for index in 0..actual {
                            assert!(
                                f64::from((reconstructed[index] - source[index]).abs()) <= bound
                            );
                        }
                    }
                }
            }
        }
        assert!(checked > 500, "checked {checked}");
    }

    #[test]
    fn mq4g128v2_asymmetric_is_byte_identical_to_frozen_copy() {
        let s1 = gen_fwht_signs(43, 128);
        let s2 = gen_fwht_signs(1043, 128);
        let mut inputs: Vec<(Vec<f32>, usize, usize)> = Vec::new();
        for (index, &(m, k)) in [(1usize, 127usize), (1, 128), (2, 129), (3, 512), (2, 300)]
            .iter()
            .enumerate()
        {
            for (amplitude_index, &amplitude) in [3.0f32, 1.0e-2, 1.0e-6, 1.0e-9].iter().enumerate()
            {
                inputs.push((
                    sym_values((index * 10 + amplitude_index) as u32 + 1, m * k, amplitude),
                    m,
                    k,
                ));
            }
        }
        inputs.push((vec![0.0; 256], 2, 128));
        inputs.push((vec![0.37; 256], 2, 128));
        let mut nan = vec![0.5f32; 128];
        nan[3] = f32::NAN;
        inputs.push((nan, 1, 128));
        for (index, (w, m, k)) in inputs.iter().enumerate() {
            assert_eq!(
                quantize_mq4g128v2(w, *m, *k, &s1, &s2),
                frozen_quantize_mq4g128v2(w, *m, *k, &s1, &s2),
                "input {index}"
            );
        }
    }

    #[test]
    fn mq4g128v2_symmetric_expert_slice_encoding_is_thread_count_independent() {
        use rayon::prelude::*;
        let (s1, s2) = sym_signs();
        let slices: Vec<Vec<f32>> = (0..8u32)
            .map(|expert| sym_values(expert + 500, 4 * 512, 0.1 + expert as f32 * 0.01))
            .collect();
        let encode = |slice: &Vec<f32>| quantize_mq4g128v2_symmetric(slice, 4, 512, &s1, &s2);
        let sequential: Vec<_> = slices.iter().map(encode).collect();
        assert!(sequential.iter().all(Result::is_ok));
        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let parallel: Vec<_> = pool.install(|| slices.par_iter().map(encode).collect());
            assert_eq!(parallel, sequential, "threads={threads}");
        }
    }

    #[test]
    fn mq4g128v2_rejects_invalid_inputs() {
        let signs1 = gen_fwht_signs(43, 128);
        let signs2 = gen_fwht_signs(1043, 128);
        assert!(quantize_mq4g128v2(&[], 0, 128, &signs1, &signs2).is_err());
        assert!(quantize_mq4g128v2(&[0.0; 128], 1, 128, &signs1[..127], &signs2).is_err());
        assert!(quantize_mq4g128v2(&[0.0; 127], 1, 128, &signs1, &signs2).is_err());
        let mut nonfinite = vec![0.0; 128];
        nonfinite[17] = f32::NAN;
        assert!(quantize_mq4g128v2(&nonfinite, 1, 128, &signs1, &signs2).is_err());
    }

    #[test]
    fn mq4_flags_map_to_quant_types() {
        // codec mapping reachability: wire ids map via QuantType
        use crate::hfq::QuantType;
        assert_eq!(QuantType::from_u8(44), Some(QuantType::MQ4G256V2));
        assert_eq!(QuantType::from_u8(45), Some(QuantType::MQ4CG256));
        assert_eq!(QuantType::MQ4G256V2 as u8, 44);
        assert_eq!(QuantType::MQ4CG256 as u8, 45);
        // new V2 family
        assert_eq!(QuantType::from_u8(47), Some(QuantType::MQ6G256V2));
        assert_eq!(QuantType::from_u8(48), Some(QuantType::MQ5G256V2));
        assert_eq!(QuantType::from_u8(49), Some(QuantType::MQ3G256V2));
        assert_eq!(QuantType::from_u8(50), Some(QuantType::MQ2G256V2));
        assert_eq!(QuantType::MQ6G256V2 as u8, 47);
        assert_eq!(QuantType::MQ5G256V2 as u8, 48);
        assert_eq!(QuantType::MQ3G256V2 as u8, 49);
        assert_eq!(QuantType::MQ2G256V2 as u8, 50);
        // 51 = MQ2G256LloydU, the unrotated MQ2-Lloyd sibling (Maple native
        // ternary), claimed 2026-08-22. This line previously pinned 51 as free.
        assert_eq!(QuantType::from_u8(51), Some(QuantType::MQ2G256LloydU));
        assert_eq!(QuantType::MQ2G256LloydU as u8, 51);
        // 52 = MQ4G256V2L (MQ4v2 + per-tensor Lloyd codebook). Claimed with this PR.
        assert_eq!(QuantType::from_u8(52), Some(QuantType::MQ4G256V2L));
        assert_eq!(QuantType::MQ4G256V2L as u8, 52);
        // 53 = MQ4G128V2 (Qwen4 G128 V2 rows). 54 is Qwen4 raw-I64 metadata,
        // a non-weight record the Qwen4 quantizer writes directly.
        assert_eq!(QuantType::from_u8(53), Some(QuantType::MQ4G128V2));
        assert_eq!(QuantType::MQ4G128V2 as u8, 53);
        // unknown remains rejected — 46 is the next genuinely free id
        assert_eq!(QuantType::from_u8(46), None);
        assert_eq!(QuantType::from_u8(255), None);
    }

    #[test]
    fn mq6v2_mq5v2_wire_layout() {
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        // byte count: m*ceil(k/256)*B
        for (m, k, b) in [
            (1usize, 256usize, MQ6V2_GROUP_BYTES),
            (2usize, 512usize, MQ6V2_GROUP_BYTES),
            (4, 1024, MQ6V2_GROUP_BYTES),
        ] {
            let w = vec![0.1f32; m * k];
            let blob = quantize_mq6g256v2(&w, m, k, &s1, &s2);
            assert_eq!(blob.len(), m * (k / 256) * b, "mq6v2 bytes m={m} k={k}");
            assert_eq!(b, 200);
        }
        for (m, k, b) in [
            (1usize, 256usize, MQ5V2_GROUP_BYTES),
            (3, 768, MQ5V2_GROUP_BYTES),
        ] {
            let w = vec![-0.2f32; m * k];
            let blob = quantize_mq5g256v2(&w, m, k, &s1, &s2);
            assert_eq!(blob.len(), m * (k / 256) * b, "mq5v2 bytes m={m} k={k}");
            assert_eq!(b, 168);
        }
        // fp16 header positions, payload offset, degenerate halves. FWHT sign
        // multiplication can turn +0.0 into -0.0, and the wire contract stores
        // f16(lo), so either signed-zero encoding is valid.
        let m = 2;
        let k = 256;
        let w_zero = vec![0.0f32; m * k];
        for (name, group_bytes, blob) in [
            (
                "mq6v2",
                MQ6V2_GROUP_BYTES,
                quantize_mq6g256v2(&w_zero, m, k, &s1, &s2),
            ),
            (
                "mq5v2",
                MQ5V2_GROUP_BYTES,
                quantize_mq5g256v2(&w_zero, m, k, &s1, &s2),
            ),
        ] {
            for g in 0..m * (k / 256) {
                let base = g * group_bytes;
                let s0 = u16::from_le_bytes([blob[base], blob[base + 1]]);
                let z0 = u16::from_le_bytes([blob[base + 2], blob[base + 3]]);
                let s1b = u16::from_le_bytes([blob[base + 4], blob[base + 5]]);
                let z1 = u16::from_le_bytes([blob[base + 6], blob[base + 7]]);
                assert_eq!(s0, 0, "{name} degenerate scale half0 must be 0");
                assert_eq!(s1b, 0, "{name} degenerate scale half1 must be 0");
                assert_eq!(z0 & 0x7fff, 0, "{name} half0 zero must be signed f16 zero");
                assert_eq!(z1 & 0x7fff, 0, "{name} half1 zero must be signed f16 zero");
                assert!(
                    blob[base + 8..base + group_bytes]
                        .iter()
                        .all(|&byte| byte == 0),
                    "{name} degenerate payload must be 0"
                );
            }
        }
        // non-degenerate: ensure header bytes are valid fp16 and payload non-zero
        let w_rand: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.007).sin() * 2.0).collect();
        let blob = quantize_mq5g256v2(&w_rand, m, k, &s1, &s2);
        for g in 0..m * (k / 256) {
            let base = g * MQ5V2_GROUP_BYTES;
            let s0 = u16::from_le_bytes([blob[base], blob[base + 1]]);
            let s1b = u16::from_le_bytes([blob[base + 4], blob[base + 5]]);
            // At least one half must be non-degenerate for this synthetic data
            assert!(s0 != 0 || s1b != 0, "expected non-degenerate header");
            // payload after 8 must contain packed codes (not all zero)
            // 5-bit payload is 160B, check not all zero
            let payload = &blob[base + 8..base + MQ5V2_GROUP_BYTES];
            assert_eq!(payload.len(), MQ5V2_GROUP_BYTES - 8);
            assert!(payload.iter().any(|&b| b != 0));
        }
    }
    fn decode_mq4g128v2_dot_reference(blob: &[u8], row: usize, k: usize, x_rot: &[f32]) -> f32 {
        assert_eq!(x_rot.len(), k);
        let groups_per_row = k.div_ceil(128);
        let row_stride = groups_per_row * MQ4G128V2_GROUP_BYTES;
        let row_base = row * row_stride;
        let mut acc = 0.0f32;
        for group in 0..groups_per_row {
            let base = row_base + group * MQ4G128V2_GROUP_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([blob[base], blob[base + 1]]));
            let zero = f16_to_f32(u16::from_le_bytes([blob[base + 2], blob[base + 3]]));
            let logical = (k - group * 128).min(128);
            for i in 0..logical {
                let qbyte = blob[base + 4 + i / 2];
                let q = if i & 1 == 0 { qbyte & 0x0f } else { qbyte >> 4 };
                acc += (scale * f32::from(q) + zero) * x_rot[group * 128 + i];
            }
        }
        acc
    }

    #[test]
    fn mq4g128v2_cpu_reference_covers_ragged_row_local_k() {
        for &k in &[1usize, 127, 128, 129, 160, 320, 640] {
            let m = 2usize;
            let groups_per_row = k.div_ceil(128);
            let row_stride = groups_per_row * MQ4G128V2_GROUP_BYTES;
            let mut blob = vec![0u8; m * row_stride];
            for row in 0..m {
                for group in 0..groups_per_row {
                    let base = row * row_stride + group * MQ4G128V2_GROUP_BYTES;
                    blob[base..base + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    blob[base + 2..base + 4].copy_from_slice(&0u16.to_le_bytes());
                    for i in 0..128 {
                        let q = ((row * 5 + group * 3 + i) & 0x0f) as u8;
                        let byte = &mut blob[base + 4 + i / 2];
                        if i & 1 == 0 {
                            *byte = q;
                        } else {
                            *byte |= q << 4;
                        }
                    }
                }
            }
            let x_rot: Vec<f32> = (0..k).map(|i| 0.25 + i as f32 * 0.007).collect();
            for row in 0..m {
                let expected = (0..k)
                    .map(|i| {
                        let group = i / 128;
                        let in_group = i & 127;
                        let base = row * row_stride + group * MQ4G128V2_GROUP_BYTES;
                        let qbyte = blob[base + 4 + in_group / 2];
                        let q = if in_group & 1 == 0 {
                            qbyte & 0x0f
                        } else {
                            qbyte >> 4
                        };
                        f32::from(q) * x_rot[i]
                    })
                    .sum::<f32>();
                let actual = decode_mq4g128v2_dot_reference(&blob, row, k, &x_rot);
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "qt53 CPU reference mismatch at row={row}, K={k}: {actual} vs {expected}"
                );
            }

            let weights: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.013).sin() - 0.2).collect();
            let signs1 = gen_fwht_signs(43, 128);
            let signs2 = gen_fwht_signs(1043, 128);
            let encoded = quantize_mq4g128v2(&weights, m, k, &signs1, &signs2)
                .expect("qt53 encoder accepts reference dimensions");
            assert_eq!(
                encoded.len(),
                m * groups_per_row * MQ4G128V2_GROUP_BYTES,
                "qt53 row extent at K={k}"
            );
        }
    }

    // ── MQ6G256 (qt15) vs MQ6G256V2 (qt47): dequantized-value relation ──────────
    //
    // Both are 200 B / 256-weight groups with the same 6-bit packing scheme
    // (4 codes per 3 bytes) and FWHT rotation (signs 42/1042). V1 uses one
    // f32 (scale,min) grid; V2 uses two fp16 (scale,zero) grids. The grids
    // and selected codes differ, so this is not a layout-only change.

    fn mq6_unpack_group(payload: &[u8], q: &mut [u8; 256]) {
        for c in 0..64 {
            let (b0, b1, b2) = (payload[c * 3], payload[c * 3 + 1], payload[c * 3 + 2]);
            q[c * 4] = b0 & 63;
            q[c * 4 + 1] = (b0 >> 6) | ((b1 & 0x0f) << 2);
            q[c * 4 + 2] = (b1 >> 4) | ((b2 & 0x03) << 4);
            q[c * 4 + 3] = b2 >> 2;
        }
    }

    /// MQ6G256 (qt15): [f32 scale][f32 min][192 B payload]; value = q*scale + min.
    fn mq6_v1_dequant_rotated(blob: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(blob.len() / MQ6V2_GROUP_BYTES * 256);
        let mut q = [0u8; 256];
        for g in blob.chunks_exact(MQ6V2_GROUP_BYTES) {
            let scale = f32::from_le_bytes([g[0], g[1], g[2], g[3]]);
            let min = f32::from_le_bytes([g[4], g[5], g[6], g[7]]);
            mq6_unpack_group(&g[8..], &mut q);
            out.extend(q.iter().map(|&c| f32::from(c) * scale + min));
        }
        out
    }

    /// MQ6G256V2 (qt47): [fp16 s0][fp16 z0][fp16 s1][fp16 z1][192 B payload].
    fn mq6_v2_dequant_rotated(blob: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(blob.len() / MQ6V2_GROUP_BYTES * 256);
        let mut q = [0u8; 256];
        for g in blob.chunks_exact(MQ6V2_GROUP_BYTES) {
            let h = |o: usize| f16_to_f32(u16::from_le_bytes([g[o], g[o + 1]]));
            let (s0, z0, s1, z1) = (h(0), h(2), h(4), h(6));
            mq6_unpack_group(&g[8..], &mut q);
            for (i, &c) in q.iter().enumerate() {
                let (s, z) = if i < 128 { (s0, z0) } else { (s1, z1) };
                out.push(f32::from(c) * s + z);
            }
        }
        out
    }

    /// Inverse of `cpu_fwht_256` (signs2 -> butterfly -> 1/16 * signs1): the
    /// transform is orthonormal, so this recovers original-domain weights.
    fn cpu_ifwht_256(x: &mut [f32], signs1: &[f32], signs2: &[f32]) {
        for i in 0..256 {
            x[i] *= signs2[i];
        }
        let mut stride = 1;
        while stride < 256 {
            let mut i = 0;
            while i < 256 {
                for j in 0..stride {
                    let a = x[i + j];
                    let b = x[i + j + stride];
                    x[i + j] = a + b;
                    x[i + j + stride] = a - b;
                }
                i += stride * 2;
            }
            stride <<= 1;
        }
        for i in 0..256 {
            x[i] *= 0.0625 * signs1[i];
        }
    }

    /// First `rows` rows (of expert 0 for a fused 3-D expert tensor) of a BF16
    /// tensor as f32, plus K. Panics loudly if the checkpoint is missing.
    fn mq6_real_bf16_rows(
        dir: &std::path::Path,
        shard: u32,
        name: &str,
        rows: Option<usize>,
    ) -> (Vec<f32>, usize) {
        let path = dir.join(format!("model.safetensors-{shard:05}-of-00014.safetensors"));
        let file = hipfire_quantize::safetensors_file::SafetensorsFile::open(&path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let (meta, bytes) = file
            .tensor_data(name)
            .unwrap_or_else(|| panic!("{name} not in {}", path.display()));
        assert_eq!(meta.dtype, "BF16", "{name} dtype");
        let k = *meta.shape.last().unwrap();
        let tensor_rows = meta.shape[meta.shape.len() - 2];
        let rows = rows.unwrap_or(tensor_rows);
        assert!(rows <= tensor_rows, "{name}: {rows} rows > {tensor_rows}");
        let vals = bytes[..rows * k * 2]
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        (vals, k)
    }

    /// Real-checkpoint regression: MQ6G256 (qt15) vs MQ6G256V2 (qt47)
    /// dequantized values on every Promote6 role of Qwen3.5-35B-A3B (BF16
    /// original, layer 0 = linear attention + MoE, edge layer 39 = full
    /// attention + MoE): LA qkv/z/a/b/out, FA q/k/v/o, routed gate_up/down (expert 0), shared
    /// gate/up/down.
    ///
    /// Envelope asserted (rotated domain, per element, per 256-group):
    ///   V1: |dq - ref| <= 0.5*scale*(1+1e-4) + 1e-6*amax
    ///   V2: |dq - ref| <= 0.5*step*(1+1e-4) + 64*(step*2^-10 + 2^-24)
    ///                     + |lo|*2^-10 + 2^-24 + 1e-6*amax   (per 128-half;
    ///       step=(hi-lo)/63; float16::f32_to_f16 truncates, so header error
    ///       allows a full fp16 ULP, including the 2^-24 subnormal spacing)
    ///   |V1 - V2| <= bound1 + bound2.
    /// Original domain (inverse-rotated vs BF16 weights): V2 mean-abs and
    /// relative-L2 error must be <= V1's. Max-abs is reported, not assumed
    /// monotone; neither these sampled errors nor kernel arithmetic imply
    /// byte-identical model decode.
    ///
    /// Run (needs the NAS checkpoint, ~16 MB of tensor pages touched):
    ///   cargo test --release -p hipfire-quantize --bin hipfire-quantize -- \
    ///     --ignored mq6_v1_v2_dequant_envelope_on_real_a3b_roles --nocapture
    /// Override the checkpoint dir with MQ6_REAL_A3B_DIR.
    #[test]
    #[ignore = "real-checkpoint: needs /mnt/nas/kaden/models/Qwen3.5-35B-A3B (or MQ6_REAL_A3B_DIR)"]
    fn mq6_v1_v2_dequant_envelope_on_real_a3b_roles() {
        let dir = std::path::PathBuf::from(
            std::env::var("MQ6_REAL_A3B_DIR")
                .unwrap_or_else(|_| "/mnt/nas/kaden/models/Qwen3.5-35B-A3B".to_string()),
        );
        const L: &str = "model.language_model.layers.";
        // (role, shard, tensor, rows)
        let roles: [(&str, u32, String, Option<usize>); 14] = [
            (
                "LA in_proj_qkv",
                13,
                format!("{L}0.linear_attn.in_proj_qkv.weight"),
                Some(512),
            ),
            (
                "LA in_proj_z",
                13,
                format!("{L}0.linear_attn.in_proj_z.weight"),
                Some(512),
            ),
            (
                "LA out_proj",
                13,
                format!("{L}0.linear_attn.out_proj.weight"),
                Some(256),
            ),
            (
                "LA in_proj_a",
                14,
                format!("{L}0.linear_attn.in_proj_a.weight"),
                None,
            ),
            (
                "LA in_proj_b",
                14,
                format!("{L}0.linear_attn.in_proj_b.weight"),
                None,
            ),
            (
                "FA q_proj",
                13,
                format!("{L}39.self_attn.q_proj.weight"),
                Some(512),
            ),
            (
                "FA k_proj",
                14,
                format!("{L}39.self_attn.k_proj.weight"),
                None,
            ),
            (
                "FA v_proj",
                14,
                format!("{L}39.self_attn.v_proj.weight"),
                None,
            ),
            (
                "FA o_proj",
                13,
                format!("{L}39.self_attn.o_proj.weight"),
                Some(256),
            ),
            (
                "routed gate_up e0",
                6,
                format!("{L}0.mlp.experts.gate_up_proj"),
                Some(1024),
            ),
            (
                "routed down e0",
                12,
                format!("{L}0.mlp.experts.down_proj"),
                Some(512),
            ),
            (
                "shared gate",
                14,
                format!("{L}0.mlp.shared_expert.gate_proj.weight"),
                None,
            ),
            (
                "shared up",
                14,
                format!("{L}0.mlp.shared_expert.up_proj.weight"),
                None,
            ),
            (
                "shared down",
                14,
                format!("{L}0.mlp.shared_expert.down_proj.weight"),
                None,
            ),
        ];
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let fp16_rel = 1.0f32 / 1024.0;
        let fp16_sub = 1.0f32 / 16_777_216.0;
        for (role, shard, name, rows) in roles {
            let (w, k) = mq6_real_bf16_rows(&dir, shard, &name, rows);
            assert_eq!(k % 256, 0, "{role}: K={k} not 256-aligned");
            let m = w.len() / k;
            let n_groups = w.len() / 256;
            let v1 = quantize_mq6g256(&w, &s1, &s2);
            let v2 = quantize_mq6g256v2(&w, m, k, &s1, &s2);
            assert_eq!(v1.len(), n_groups * MQ6V2_GROUP_BYTES, "{role}: v1 size");
            assert_eq!(
                v2.len(),
                v1.len(),
                "{role}: v1/v2 container size must match"
            );
            let d1 = mq6_v1_dequant_rotated(&v1);
            let d2 = mq6_v2_dequant_rotated(&v2);

            let mut worst1 = 0.0f32; // max err / bound
            let mut worst2 = 0.0f32;
            let mut worst12 = 0.0f32;
            let (mut sum1, mut sum2, mut sq1, mut sq2, mut sqw) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut max1, mut max2) = (0.0f32, 0.0f32);
            for g in 0..n_groups {
                let mut rot = [0.0f32; 256];
                rot.copy_from_slice(&w[g * 256..(g + 1) * 256]);
                cpu_fwht_256(&mut rot, &s1, &s2);
                let amax = rot.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let hdr = &v1[g * MQ6V2_GROUP_BYTES..];
                let scale1 = f32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
                let tol1 = 0.5 * scale1 * (1.0 + 1e-4) + 1e-6 * amax;
                for h in 0..2 {
                    let half = &rot[h * 128..(h + 1) * 128];
                    let lo = half.iter().cloned().fold(f32::INFINITY, f32::min);
                    let hi = half.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let step = if hi > lo { (hi - lo) / 63.0 } else { 0.0 };
                    let tol2 = 0.5 * step * (1.0 + 1e-4)
                        + 64.0 * (step * fp16_rel + fp16_sub)
                        + lo.abs() * fp16_rel
                        + fp16_sub
                        + 1e-6 * amax;
                    for i in h * 128..(h + 1) * 128 {
                        let e1 = (d1[g * 256 + i] - rot[i]).abs();
                        let e2 = (d2[g * 256 + i] - rot[i]).abs();
                        let e12 = (d1[g * 256 + i] - d2[g * 256 + i]).abs();
                        assert!(e1 <= tol1, "{role} g={g} i={i}: v1 err {e1} > {tol1}");
                        assert!(e2 <= tol2, "{role} g={g} i={i}: v2 err {e2} > {tol2}");
                        assert!(
                            e12 <= tol1 + tol2,
                            "{role} g={g} i={i}: |v1-v2| {e12} > {}",
                            tol1 + tol2
                        );
                        worst1 = worst1.max(e1 / tol1);
                        worst2 = worst2.max(e2 / tol2);
                        worst12 = worst12.max(e12 / (tol1 + tol2));
                    }
                }
                let mut o1 = [0.0f32; 256];
                let mut o2 = [0.0f32; 256];
                o1.copy_from_slice(&d1[g * 256..(g + 1) * 256]);
                o2.copy_from_slice(&d2[g * 256..(g + 1) * 256]);
                cpu_ifwht_256(&mut o1, &s1, &s2);
                cpu_ifwht_256(&mut o2, &s1, &s2);
                for i in 0..256 {
                    let orig = w[g * 256 + i];
                    let (e1, e2) = ((o1[i] - orig).abs(), (o2[i] - orig).abs());
                    max1 = max1.max(e1);
                    max2 = max2.max(e2);
                    sum1 += f64::from(e1);
                    sum2 += f64::from(e2);
                    sq1 += f64::from(e1) * f64::from(e1);
                    sq2 += f64::from(e2) * f64::from(e2);
                    sqw += f64::from(orig) * f64::from(orig);
                }
            }
            let n = w.len() as f64;
            let (mean1, mean2) = (sum1 / n, sum2 / n);
            let (rel1, rel2) = ((sq1 / sqw).sqrt(), (sq2 / sqw).sqrt());
            eprintln!(
                "{role:<18} [{m}x{k}] rot err/bound v1={worst1:.4} v2={worst2:.4} |v1-v2|={worst12:.4} | orig max v1={max1:.3e} v2={max2:.3e} mean v1={mean1:.3e} v2={mean2:.3e} rel-L2 v1={rel1:.5} v2={rel2:.5}"
            );
            assert!(mean2 <= mean1, "{role}: V2 mean-abs {mean2} > V1 {mean1}");
            assert!(rel2 <= rel1, "{role}: V2 rel-L2 {rel2} > V1 {rel1}");
        }
    }

    /// Unpack one 200 B MQ6V2 group's 256 6-bit codes (payload `[8..200)`).
    fn mq6v2_codes(group: &[u8]) -> Vec<u8> {
        assert_eq!(group.len(), MQ6V2_GROUP_BYTES);
        let mut codes = Vec::with_capacity(256);
        for chunk in group[8..].chunks_exact(3) {
            let b = [chunk[0] as u32, chunk[1] as u32, chunk[2] as u32];
            codes.extend_from_slice(&[
                (b[0] & 0x3f) as u8,
                (((b[0] >> 6) & 0x03) | ((b[1] & 0x0f) << 2)) as u8,
                (((b[1] >> 4) & 0x0f) | ((b[2] & 0x03) << 4)) as u8,
                ((b[2] >> 2) & 0x3f) as u8,
            ]);
        }
        codes
    }

    /// Unpack one 168 B MQ5V2 group's 256 5-bit codes (payload `[8..168)`).
    fn mq5v2_codes(group: &[u8]) -> Vec<u8> {
        assert_eq!(group.len(), MQ5V2_GROUP_BYTES);
        let mut codes = Vec::with_capacity(256);
        for chunk in group[8..].chunks_exact(5) {
            let b = [
                chunk[0] as u32,
                chunk[1] as u32,
                chunk[2] as u32,
                chunk[3] as u32,
                chunk[4] as u32,
            ];
            codes.extend_from_slice(&[
                (b[0] & 0x1f) as u8,
                (((b[0] >> 5) & 0x07) | ((b[1] & 0x03) << 3)) as u8,
                ((b[1] >> 2) & 0x1f) as u8,
                (((b[1] >> 7) & 0x01) | ((b[2] & 0x0f) << 1)) as u8,
                (((b[2] >> 4) & 0x0f) | ((b[3] & 0x01) << 4)) as u8,
                ((b[3] >> 1) & 0x1f) as u8,
                (((b[3] >> 6) & 0x03) | ((b[4] & 0x07) << 2)) as u8,
                ((b[4] >> 3) & 0x1f) as u8,
            ]);
        }
        codes
    }

    #[test]
    fn mq5g256v2_symmetric_header_predicates() {
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        // Deterministic pseudo-random weights plus an all-zero row (degenerate).
        let (m, k) = (3usize, 512usize);
        let mut w: Vec<f32> = (0..m * k)
            .map(|i| {
                let mut s = (i as u32).wrapping_mul(2654435761).wrapping_add(7);
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (((s >> 8) as f32) / 8_388_608.0 - 0.5) * 0.4
            })
            .collect();
        for v in &mut w[2 * k..] {
            *v = 0.0;
        }
        let blob = quantize_mq5g256v2_symmetric(&w, m, k, &s1, &s2);
        assert_eq!(blob.len(), m * (k / 256) * MQ5V2_GROUP_BYTES);
        assert_eq!(MQ5V2_GROUP_BYTES, 168);
        for (g, group) in blob.chunks_exact(MQ5V2_GROUP_BYTES).enumerate() {
            for half in 0..2 {
                let d_bits = u16::from_le_bytes([group[4 * half], group[4 * half + 1]]);
                let z_bits = u16::from_le_bytes([group[4 * half + 2], group[4 * half + 3]]);
                let d = f16_to_f32(d_bits);
                assert!(
                    d_bits & 0x8000 == 0 && d.is_finite(),
                    "g={g} h={half}: d must be >= +0 finite"
                );
                assert_eq!(
                    z_bits,
                    f32_to_f16(-16.0 * d),
                    "g={g} h={half}: z must be f16(-16d)"
                );
                assert!(
                    f16_to_f32(z_bits).is_finite(),
                    "g={g} h={half}: z must be finite"
                );
            }
            assert!(
                mq5v2_codes(group).iter().all(|&c| c <= 31),
                "g={g}: every code <= 31"
            );
        }
        // The all-zero row's groups are degenerate: (0, 0x8000) + all-16 codes.
        for g in 2 * (k / 256)..3 * (k / 256) {
            let group = &blob[g * MQ5V2_GROUP_BYTES..(g + 1) * MQ5V2_GROUP_BYTES];
            for half in 0..2 {
                assert_eq!(
                    u16::from_le_bytes([group[4 * half], group[4 * half + 1]]),
                    0,
                    "g={g} h={half}: degenerate scale"
                );
                assert_eq!(
                    u16::from_le_bytes([group[4 * half + 2], group[4 * half + 3]]),
                    0x8000,
                    "g={g} h={half}: degenerate zero"
                );
            }
            assert!(
                mq5v2_codes(group).iter().all(|&c| c == 16),
                "g={g}: degenerate codes are the mid code 16"
            );
        }
    }

    #[test]
    fn mq5g256v2_symmetric_cpu_roundtrip() {
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let (m, k) = (4usize, 512usize);
        let w: Vec<f32> = (0..m * k)
            .map(|i| (i as f32 * 0.013).sin() * 1.7 + ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let blob = quantize_mq5g256v2_symmetric(&w, m, k, &s1, &s2);
        let deq = hipfire_runtime::weight_backend::dequantize_weight_to_f32(48, &blob, m * k);
        assert_eq!(deq.len(), m * k);
        // The CPU decoder inverse-rotates, so `deq` is in the original domain
        // and compares against `w`. Error is injected in the rotated domain
        // (half-step amax_rot/31 per coordinate) and the inverse FWHT spreads
        // one rotated error over 256 outputs with a 1/16 normalization, so the
        // worst-case max-abs bound is 16/31 of the rotated amplitude; the mean
        // stays near the half-step RMS. Bound both, against the rotated
        // amplitude (the grid's own scale), not the raw one.
        let mut rotated = w.clone();
        for chunk in rotated.chunks_exact_mut(256) {
            let mut g = [0.0f32; 256];
            g.copy_from_slice(chunk);
            cpu_fwht_256(&mut g, &s1, &s2);
            chunk.copy_from_slice(&g);
        }
        let amax = rotated.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let mut worst = 0.0f32;
        let mut sum = 0.0f64;
        for (d, o) in deq.iter().zip(&w) {
            let e = (d - o).abs();
            worst = worst.max(e);
            sum += e as f64;
        }
        let mean = sum / (m * k) as f64;
        assert!(
            worst <= 0.6 * amax,
            "worst {worst} > 60% of rotated amax {amax}"
        );
        assert!(
            mean <= 0.02 * amax as f64,
            "mean {mean} > 2% of rotated amax {amax}"
        );
        // The zero grid point is exact: an all-zero input decodes to all zeros.
        let blob0 = quantize_mq5g256v2_symmetric(&vec![0.0; 256], 1, 256, &s1, &s2);
        let deq0 = hipfire_runtime::weight_backend::dequantize_weight_to_f32(48, &blob0, 256);
        assert!(deq0.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn mq6g256v2_symmetric_header_predicates() {
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        // Deterministic pseudo-random weights plus an all-zero row (degenerate).
        let (m, k) = (3usize, 512usize);
        let mut w: Vec<f32> = (0..m * k)
            .map(|i| {
                let mut s = (i as u32).wrapping_mul(2654435761).wrapping_add(7);
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (((s >> 8) as f32) / 8_388_608.0 - 0.5) * 0.4
            })
            .collect();
        for v in &mut w[2 * k..] {
            *v = 0.0;
        }
        let blob = quantize_mq6g256v2_symmetric(&w, m, k, &s1, &s2);
        assert_eq!(blob.len(), m * (k / 256) * MQ6V2_GROUP_BYTES);
        assert_eq!(MQ6V2_GROUP_BYTES, 200);
        for (g, group) in blob.chunks_exact(MQ6V2_GROUP_BYTES).enumerate() {
            for half in 0..2 {
                let d_bits = u16::from_le_bytes([group[4 * half], group[4 * half + 1]]);
                let z_bits = u16::from_le_bytes([group[4 * half + 2], group[4 * half + 3]]);
                let d = f16_to_f32(d_bits);
                assert!(
                    d_bits & 0x8000 == 0 && d.is_finite(),
                    "g={g} h={half}: d must be >= +0 finite"
                );
                assert_eq!(
                    z_bits,
                    f32_to_f16(-32.0 * d),
                    "g={g} h={half}: z must be f16(-32d)"
                );
                assert!(
                    f16_to_f32(z_bits).is_finite(),
                    "g={g} h={half}: z must be finite"
                );
            }
            assert!(
                mq6v2_codes(group).iter().all(|&c| c <= 63),
                "g={g}: every code <= 63"
            );
        }
        // The all-zero row's groups are degenerate: (0, 0x8000) + all-32 codes.
        for g in 2 * (k / 256)..3 * (k / 256) {
            let group = &blob[g * MQ6V2_GROUP_BYTES..(g + 1) * MQ6V2_GROUP_BYTES];
            for half in 0..2 {
                assert_eq!(
                    u16::from_le_bytes([group[4 * half], group[4 * half + 1]]),
                    0,
                    "g={g} h={half}: degenerate scale"
                );
                assert_eq!(
                    u16::from_le_bytes([group[4 * half + 2], group[4 * half + 3]]),
                    0x8000,
                    "g={g} h={half}: degenerate zero"
                );
            }
            assert!(
                mq6v2_codes(group).iter().all(|&c| c == 32),
                "g={g}: degenerate codes are the mid code 32"
            );
        }
    }

    #[test]
    fn mq6g256v2_symmetric_cpu_roundtrip() {
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let (m, k) = (4usize, 512usize);
        let w: Vec<f32> = (0..m * k)
            .map(|i| (i as f32 * 0.013).sin() * 1.7 + ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let blob = quantize_mq6g256v2_symmetric(&w, m, k, &s1, &s2);
        let deq = hipfire_runtime::weight_backend::dequantize_weight_to_f32(47, &blob, m * k);
        assert_eq!(deq.len(), m * k);
        // Same argument as the mq5 roundtrip: the CPU decoder inverse-rotates,
        // so `deq` compares against `w` in the original domain. A correct 6-bit
        // grid clears the mq5 test's loose bounds with wide margin.
        let mut rotated = w.clone();
        for chunk in rotated.chunks_exact_mut(256) {
            let mut g = [0.0f32; 256];
            g.copy_from_slice(chunk);
            cpu_fwht_256(&mut g, &s1, &s2);
            chunk.copy_from_slice(&g);
        }
        let amax = rotated.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let mut worst = 0.0f32;
        let mut sum = 0.0f64;
        for (d, o) in deq.iter().zip(&w) {
            let e = (d - o).abs();
            worst = worst.max(e);
            sum += e as f64;
        }
        let mean = sum / (m * k) as f64;
        assert!(
            worst <= 0.6 * amax,
            "worst {worst} > 60% of rotated amax {amax}"
        );
        assert!(
            mean <= 0.02 * amax as f64,
            "mean {mean} > 2% of rotated amax {amax}"
        );
        // The zero grid point is exact: an all-zero input decodes to all zeros.
        let blob0 = quantize_mq6g256v2_symmetric(&vec![0.0; 256], 1, 256, &s1, &s2);
        let deq0 = hipfire_runtime::weight_backend::dequantize_weight_to_f32(47, &blob0, 256);
        assert!(deq0.iter().all(|&v| v == 0.0));
    }
}
