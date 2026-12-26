// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Trellis-coded 3-bit quantization (`TQ3G256`, qt=58; `TQ3G128`, qt=59) for Qwen4 routed experts.
//!
//! Format (row-local, 52 bytes per 128 weights = 3.25 bpw, 4-byte aligned everywhere):
//!   - `[0..2)`:  `u16` FP16 scale `sc` (`f16_to_f32(sc)`).
//!   - `[2..4)`:  `u16` initial 7-bit trellis state `init_state` (`0..128`, optimal Viterbi boundary).
//!   - `[4..52)`: `12 x u32` (48 bytes = 384 bits = 128 x 3-bit codes `c[0..128)`), packed LSB-first.
//!
//! Element order inside each 128-weight FWHT-rotated group matches the `block_i8_128` / WMMA
//! activation nibble-pair order so the `gfx1201` kernel performs zero shuffles and zero LDS loads:
//!   for `t in 0..128`: `hi = t >> 6`, `step = (t >> 3) & 7`, `pos = t & 7`:
//!   logical index = `64 * hi + 8 * step + PERM8[pos]`, where `PERM8 = [0, 2, 4, 6, 1, 3, 5, 7]`.
//!
//! Shift-register trellis (`L = 10`, 128 states, 1024 transitions, zero LUT / register-only VALU):
//!   - `trans = ((state << 3) | c[t]) & 0x3FF`
//!   - `h = (trans.wrapping_mul(0x9E37_79B1)) >> 16`
//!   - `q_i8 = ((h & 0xF) + ((h >> 4) & 0xF) + ((h >> 8) & 0xF) + ((h >> 12) & 0xF)) - 30` in `[-30..+30]`
//!   - `w = f16_to_f32(sc) * (q_i8 as f32)`
//!   - `state = trans & 0x7F`
//!
//! On `gfx1201` wave32, lane `hi=0` decodes `t=0..64` from `w[0..6]` starting at `init_state`;
//! lane `hi=1` decodes `t=64..128` from `w[6..12]` receiving `hi=0`'s final 7-bit state via
//! 1-cycle `v_permlanex16` (`DPP16` cross-half carry).

use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};
use rayon::prelude::*;

use crate::quant_fwht::{cpu_fwht_128, cpu_fwht_256};

pub(crate) const TQ3_GROUP_SIZE: usize = 128;
pub(crate) const TQ3_GROUP_BYTES: usize = 52;
pub(crate) const TQ3_STATES: usize = 128;
pub(crate) const TQ3_TRANSITIONS: usize = 1024;
const TQ3_HASH_MUL: u32 = 0x9E37_79B1;
const PERM8: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// Stateless 1-multiply Irwin-Hall Gaussian `i8` decode in `[-30..+30]`.
/// Bit-identical to the GPU `tq3_decode_i8` device helper in `qwen4_moe_ep_a8_tq3.gfx12.hip`.
#[inline(always)]
pub(crate) fn tq3_decode_i8(trans10: u32) -> i8 {
    let h = (trans10 & 0x3FF).wrapping_mul(TQ3_HASH_MUL) >> 16;
    let sum = (h & 0xF) + ((h >> 4) & 0xF) + ((h >> 8) & 0xF) + ((h >> 12) & 0xF);
    (sum as i32 - 30) as i8
}

/// Precomputed codebook table for fast CPU Viterbi search (`L = 10`, 1024 entries).
struct Tq3Codebook {
    q_f32: [f32; TQ3_TRANSITIONS],
    /// Standard deviation of raw Irwin-Hall codebook entries `q_f32`.
    std: f32,
    /// Pre-grouped by `(c, hi3, lo)` for contiguous 16-wide SIMD inner-loop Viterbi access:
    /// `by_c_hi3_lo[c][hi3][lo] = q_unit[(((hi3 << 4) | lo) << 3) | c]`.
    by_c_hi3_lo: [[[f32; 16]; 8]; 8],
}

fn codebook() -> &'static Tq3Codebook {
    static CB: std::sync::OnceLock<Tq3Codebook> = std::sync::OnceLock::new();
    CB.get_or_init(|| {
        let mut q_f32 = [0.0f32; TQ3_TRANSITIONS];
        let mut var = 0.0f64;
        for t in 0..TQ3_TRANSITIONS {
            let v = tq3_decode_i8(t as u32) as f32;
            q_f32[t] = v;
            var += (v as f64) * (v as f64);
        }
        let std = (var / TQ3_TRANSITIONS as f64).sqrt() as f32;
        let inv_std = 1.0f32 / std;
        let mut by_c_hi3_lo = [[[0.0f32; 16]; 8]; 8];
        for c in 0..8 {
            for hi3 in 0..8 {
                for lo in 0..16 {
                    let ps = (hi3 << 4) | lo;
                    let trans = (ps << 3) | c;
                    by_c_hi3_lo[c][hi3][lo] = q_f32[trans] * inv_std;
                }
            }
        }
        Tq3Codebook {
            q_f32,
            std,
            by_c_hi3_lo,
        }
    })
}

#[inline(always)]
pub(crate) fn tq3_logical_index(t: usize) -> usize {
    let hi = t >> 6;
    let step = (t >> 3) & 7;
    let pos = t & 7;
    hi * 64 + step * 8 + PERM8[pos]
}

pub(crate) fn tq3_codebook_q_f32() -> &'static [f32; TQ3_TRANSITIONS] {
    &codebook().q_f32
}

pub(crate) fn tq3_codebook_std() -> f32 {
    codebook().std
}

pub(crate) fn pack_tq3_block(
    sc_f16: u16,
    init_state: u16,
    codes: &[u8; TQ3_GROUP_SIZE],
    out: &mut [u8; TQ3_GROUP_BYTES],
) {
    out[0..2].copy_from_slice(&sc_f16.to_le_bytes());
    out[2..4].copy_from_slice(&init_state.to_le_bytes());
    let mut words = [0u32; 12];
    for half in 0..2 {
        for j in 0..64 {
            let c = (codes[half * 64 + j] & 7) as u32;
            let bit = j * 3;
            let widx = half * 6 + (bit >> 5);
            let sh = bit & 31;
            words[widx] |= c << sh;
            if sh > 29 {
                words[widx + 1] |= c >> (32 - sh);
            }
        }
    }
    for (i, w) in words.iter().enumerate() {
        out[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// Encode one 128-element FWHT-rotated group into 52 bytes (`[f16 sc][u16 init_state][48 B codes]`).
///
/// The input `rotated` is in logical order `[0..128)`; internally it is permuted into
/// `block_i8_128` / WMMA nibble-pair order before running Viterbi search.
pub(crate) fn encode_tq3_group(rotated: &[f32; TQ3_GROUP_SIZE], out: &mut [u8; TQ3_GROUP_BYTES]) {
    let cb = codebook();
    // Permute logical [0..128) -> WMMA/A8 lane order.
    let mut x = [0.0f32; TQ3_GROUP_SIZE];
    let mut sum_sq = 0.0f32;
    for t in 0..TQ3_GROUP_SIZE {
        let hi = t >> 6;
        let step = (t >> 3) & 7;
        let pos = t & 7;
        let v = rotated[hi * 64 + step * 8 + PERM8[pos]];
        x[t] = v;
        sum_sq += v * v;
    }
    let rms = (sum_sq / TQ3_GROUP_SIZE as f32).sqrt();
    if rms < 1e-12 || !rms.is_finite() {
        out.fill(0);
        return;
    }

    // Normalize input by target search scale (0.94 * rms matches Gaussian tail clipping).
    let inv_s0 = 1.0f32 / (rms * 0.94);

    // Viterbi DP over 128 states (7-bit state, 3-bit code -> 10-bit transition).
    // Free optimal initial state (`dp = [0.0; 128]`), stored in bytes [2..4).
    let mut dp = [0.0f32; TQ3_STATES];
    let mut dp_next = [0.0f32; TQ3_STATES];
    let mut back = [[0u8; TQ3_STATES]; TQ3_GROUP_SIZE];

    for t in 0..TQ3_GROUP_SIZE {
        let xt = x[t] * inv_s0;
        let back_t = &mut back[t];
        for c in 0..8usize {
            let cb_c = &cb.by_c_hi3_lo[c];
            let mut best_cost = [0.0f32; 16];
            let mut best_hi = [0u8; 16];
            let dp0 = &dp[0..16];
            let cb0 = &cb_c[0];
            for lo in 0..16usize {
                let diff = xt - cb0[lo];
                best_cost[lo] = dp0[lo] + diff * diff;
            }
            for hi3 in 1..8usize {
                let dp_h = &dp[hi3 * 16..(hi3 + 1) * 16];
                let cb_h = &cb_c[hi3];
                for lo in 0..16usize {
                    let diff = xt - cb_h[lo];
                    let cost = dp_h[lo] + diff * diff;
                    if cost < best_cost[lo] {
                        best_cost[lo] = cost;
                        best_hi[lo] = hi3 as u8;
                    }
                }
            }
            for lo in 0..16usize {
                let ns = (lo << 3) | c;
                dp_next[ns] = best_cost[lo];
                back_t[ns] = best_hi[lo];
            }
        }
        dp = dp_next;
    }

    // Backtrack optimal path and compute exact least-squares FP16 scale.
    let mut state = 0usize;
    let mut best_end = f32::INFINITY;
    for (s, &cost) in dp.iter().enumerate() {
        if cost < best_end {
            best_end = cost;
            state = s;
        }
    }

    let mut codes = [0u8; TQ3_GROUP_SIZE];
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for t in (0..TQ3_GROUP_SIZE).rev() {
        let c = (state & 7) as u8;
        let hi3 = back[t][state] as usize;
        let ps = (hi3 << 4) | (state >> 3);
        let trans = (ps << 3) | (c as usize);
        codes[t] = c;
        let q = cb.q_f32[trans] as f64;
        num += (x[t] as f64) * q;
        den += q * q;
        state = ps;
    }
    let init_state = (state & 0x7F) as u16;
    let scale = if den > 1e-12 {
        (num / den) as f32
    } else {
        0.0f32
    };
    let sc_f16 = f32_to_f16(scale);

    // Pack header [0..4): [f16 sc][u16 init_state].
    out[0..2].copy_from_slice(&sc_f16.to_le_bytes());
    out[2..4].copy_from_slice(&init_state.to_le_bytes());

    // Pack 128 x 3-bit codes into 12 x u32 (two 64-code / 6-dword halves).
    let mut words = [0u32; 12];
    for half in 0..2 {
        for j in 0..64 {
            let c = (codes[half * 64 + j] & 7) as u32;
            let bit = j * 3;
            let widx = half * 6 + (bit >> 5);
            let sh = bit & 31;
            words[widx] |= c << sh;
            if sh > 29 {
                words[widx + 1] |= c >> (32 - sh);
            }
        }
    }
    for (i, w) in words.iter().enumerate() {
        out[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// CPU reference dequantizer of one 52-byte TQ3 group into logical order `[0..128)`.
pub(crate) fn decode_tq3_group(block: &[u8; TQ3_GROUP_BYTES]) -> [f32; TQ3_GROUP_SIZE] {
    let sc = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut state = (u16::from_le_bytes([block[2], block[3]]) & 0x7F) as u32;
    let mut words = [0u32; 12];
    for i in 0..12 {
        words[i] = u32::from_le_bytes([
            block[4 + i * 4],
            block[5 + i * 4],
            block[6 + i * 4],
            block[7 + i * 4],
        ]);
    }
    let mut out = [0.0f32; TQ3_GROUP_SIZE];
    for half in 0..2 {
        for j in 0..64 {
            let bit = j * 3;
            let widx = half * 6 + (bit >> 5);
            let sh = bit & 31;
            let mut c = (words[widx] >> sh) & 7;
            if sh > 29 {
                c |= (words[widx + 1] << (32 - sh)) & 7;
            }
            let trans = ((state << 3) | c) & 0x3FF;
            let q = tq3_decode_i8(trans) as f32;
            let t = half * 64 + j;
            let hi = t >> 6;
            let step = (t >> 3) & 7;
            let pos = t & 7;
            out[hi * 64 + step * 8 + PERM8[pos]] = sc * q;
            state = trans & 0x7F;
        }
    }
    out
}

/// Quantize a `[rows, k]` F32 matrix with FWHT-256 rotation into `TQ3G256` (qt=58).
/// `k` must be a nonzero multiple of 256. Output is `rows * (k / 128) * 52` bytes.
pub(crate) fn quantize_tq3g256(
    f32_data: &[f32],
    rows: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    assert!(
        k > 0 && k % 256 == 0,
        "TQ3G256 requires k % 256 == 0, got {k}"
    );
    assert_eq!(f32_data.len(), rows * k);
    let groups_per_row = k / TQ3_GROUP_SIZE;
    let row_bytes = groups_per_row * TQ3_GROUP_BYTES;
    let mut out = vec![0u8; rows * row_bytes];
    // Ensure codebook OnceLock is initialized before parallel fan-out.
    let _ = codebook();

    out.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(r, row_out)| {
            let src = &f32_data[r * k..(r + 1) * k];
            let mut rot256 = [0.0f32; 256];
            for g256 in 0..(k / 256) {
                rot256.copy_from_slice(&src[g256 * 256..(g256 + 1) * 256]);
                cpu_fwht_256(&mut rot256, signs1, signs2);
                let mut half0 = [0.0f32; 128];
                let mut half1 = [0.0f32; 128];
                half0.copy_from_slice(&rot256[0..128]);
                half1.copy_from_slice(&rot256[128..256]);
                {
                    let b0: &mut [u8; TQ3_GROUP_BYTES] = (&mut row_out
                        [(2 * g256) * TQ3_GROUP_BYTES..(2 * g256 + 1) * TQ3_GROUP_BYTES])
                        .try_into()
                        .unwrap();
                    encode_tq3_group(&half0, b0);
                }
                {
                    let b1: &mut [u8; TQ3_GROUP_BYTES] = (&mut row_out
                        [(2 * g256 + 1) * TQ3_GROUP_BYTES..(2 * g256 + 2) * TQ3_GROUP_BYTES])
                        .try_into()
                        .unwrap();
                    encode_tq3_group(&half1, b1);
                }
            }
        });
    out
}

/// Quantize a `[rows, k]` F32 matrix with FWHT-128 rotation into `TQ3G128` (qt=59).
/// `k` must be a nonzero multiple of 128. Output is `rows * (k / 128) * 52` bytes.
pub(crate) fn quantize_tq3g128(
    f32_data: &[f32],
    rows: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Result<Vec<u8>, String> {
    if k == 0 || k % 128 != 0 {
        return Err(format!("TQ3G128 requires k % 128 == 0, got {k}"));
    }
    if f32_data.len() != rows * k {
        return Err(format!(
            "TQ3G128 input length {} != {rows} * {k}",
            f32_data.len()
        ));
    }
    let groups_per_row = k / TQ3_GROUP_SIZE;
    let row_bytes = groups_per_row * TQ3_GROUP_BYTES;
    let mut out = vec![0u8; rows * row_bytes];
    let _ = codebook();

    out.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(r, row_out)| {
            let src = &f32_data[r * k..(r + 1) * k];
            let mut rot128 = [0.0f32; 128];
            for g128 in 0..groups_per_row {
                rot128.copy_from_slice(&src[g128 * 128..(g128 + 1) * 128]);
                cpu_fwht_128(&mut rot128, signs1, signs2);
                let blk: &mut [u8; TQ3_GROUP_BYTES] = (&mut row_out
                    [g128 * TQ3_GROUP_BYTES..(g128 + 1) * TQ3_GROUP_BYTES])
                    .try_into()
                    .unwrap();
                encode_tq3_group(&rot128, blk);
            }
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_fwht::gen_fwht_signs;

    #[test]
    fn tq3_viterbi_sqnr_and_dpp_half_carry_exact() {
        // Generate deterministic pseudo-Gaussian rotated groups via Box-Muller.
        let mut seed = 0x1234_5678u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 = (((seed >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };

        let mut mse = 0.0f64;
        let mut energy = 0.0f64;
        for _ in 0..32 {
            let mut grp = [0.0f32; 128];
            for v in &mut grp {
                *v = next_f32();
            }
            let mut blk = [0u8; TQ3_GROUP_BYTES];
            encode_tq3_group(&grp, &mut blk);

            // Verify GPU half-carry formula: hi=1's starting 7-bit state equals
            // the last 7 bits pushed by c[61], c[62], c[63] in w[5].
            let mut state = (u16::from_le_bytes([blk[2], blk[3]]) & 0x7F) as u32;
            let mut w = [0u32; 12];
            for i in 0..12 {
                w[i] = u32::from_le_bytes([
                    blk[4 + i * 4],
                    blk[5 + i * 4],
                    blk[6 + i * 4],
                    blk[7 + i * 4],
                ]);
            }
            for j in 0..64 {
                let bit = j * 3;
                let widx = bit >> 5;
                let sh = bit & 31;
                let mut c = (w[widx] >> sh) & 7;
                if sh > 29 {
                    c |= (w[widx + 1] << (32 - sh)) & 7;
                }
                state = ((state << 3) | c) & 0x7F;
            }
            let carry = (((w[5] >> 23) & 1) << 6) | (((w[5] >> 26) & 7) << 3) | ((w[5] >> 29) & 7);
            assert_eq!(state, carry, "DPP16 cross-half state carry mismatch");

            let rec = decode_tq3_group(&blk);
            for i in 0..128 {
                let d = (grp[i] - rec[i]) as f64;
                mse += d * d;
                energy += (grp[i] as f64) * (grp[i] as f64);
            }
        }
        let sqnr_db = 10.0 * (energy / mse).log10();
        assert!(
            sqnr_db > 16.0,
            "expected TQ3 Viterbi SQNR > 16.0 dB, got {sqnr_db:.2} dB"
        );

        // Verify matrix-level FWHT-256 and FWHT-128 encoders produce exact byte lengths.
        let s1_256 = gen_fwht_signs(42, 256);
        let s2_256 = gen_fwht_signs(1042, 256);
        let mat256 = vec![0.1f32; 4 * 512];
        let enc256 = quantize_tq3g256(&mat256, 4, 512, &s1_256, &s2_256);
        assert_eq!(enc256.len(), 4 * 4 * TQ3_GROUP_BYTES);

        let s1_128 = gen_fwht_signs(43, 128);
        let s2_128 = gen_fwht_signs(1043, 128);
        let enc128 = quantize_tq3g128(&mat256, 4, 512, &s1_128, &s2_128).unwrap();
        assert_eq!(enc128.len(), 4 * 4 * TQ3_GROUP_BYTES);
    }
}
