// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! EXPERT-M1 CPU oracle (slice S1): integer + F32 reference for the one-row grouped W4A8 Inkling
//! decode expert (qt44 weights x `block_i8_128` activations), both sign conventions and both K.
//!
//! Reuse from another test target (S2 shadow harness):
//!
//! ```ignore
//! #[path = "expert_m1_oracle/mod.rs"]
//! mod expert_m1_oracle;
//! use expert_m1_oracle::*;
//! let goldens = load_goldens(&golden_path()).unwrap();      // tests/fixtures/expert_m1_goldens_v1.bin
//! for g in &goldens { /* g.kind, g.k, g.rows, g.w, g.x, g.c12, g.c11, g.y12, g.y11 */ }
//! let y = fold_row(Conv::Gfx11, w_row, x_slot_records, k);  // live-row oracle (C_h list + F32 Y)
//! ```
//!
//! Data model (all bytes as the incumbent kernels read them):
//! - qt44 W row = `K/256` groups of 136 B: `[dword0: f16 sc(even K128 epoch) | junk][dword1: f16 sc(odd
//!   epoch) | junk][128 nibble bytes]`; epoch `2g+f` payload = 64 B at `8 + 64 f`. Payload dword `n`
//!   (0..15) pairs with activation bytes `8n..8n+7`: low nibble of byte `j` with activation `8n+j`, high
//!   nibble of byte `j` with activation `8n+4+j`. Weight value = `sc * (u - 8)`.
//! - `block_i8_128` X record = 136 B `[f32 d][i32 s_h][128 i8]`, epoch-major (one slot here).
//! - Per output, ascending epoch `h` from `+0`: `sum = fma(RN(sc_h * d_h), float(C_h), sum)`.
//!   gfx12: `C_h = sum (u-8) x` (signed W, sidecar `s` ignored). gfx11: `C_h = sum u x - 8 s_h`
//!   (unsigned W, header `s_h`). Design split: `x = u4(L) + 16 i4(Hn)`, `C = reduce8(lo + 16 hi)`.
#![allow(dead_code)]

use half::f16;
use std::path::PathBuf;

pub const POISON: u32 = 0xFFC0_DEAD;
pub const BLOCK: usize = 136;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Conv {
    /// gfx12: `u^8` signed W, sidecar sum ignored.
    Gfx12,
    /// gfx11: unsigned W, `-8 s_h` seed from the activation header.
    Gfx11,
}

// ---------------------------------------------------------------- dot8 (silicon probe oracle)

#[inline]
fn nib(w: u32, i: u32, signed: bool) -> i32 {
    let v = ((w >> (4 * i)) & 0xf) as i32;
    if signed && v >= 8 {
        v - 16
    } else {
        v
    }
}

/// `v_dot8_i32_iu4` with clamp off: `acc + sum_i a_i * b_i`, per-source signedness, wrapping.
pub fn dot8_ref(a_signed: bool, a: u32, b_signed: bool, b: u32, acc: i32) -> i32 {
    let mut s = acc;
    for i in 0..8 {
        s = s.wrapping_add(nib(a, i, a_signed) * nib(b, i, b_signed));
    }
    s
}

// ---------------------------------------------------------------- X plane split (design section 3)

/// `(L, Hn)` dword planes of one 8-activation item from its even (`e8`: bytes 0..3) and odd (`o8`: bytes
/// 4..7) words. `x = u4(L nibble) + 16 * i4(Hn nibble)`.
pub fn split_xplane(e8: u32, o8: u32) -> (u32, u32) {
    let m = 0x0f0f_0f0fu32;
    let l = (e8 & m) | ((o8 & m) << 4);
    let hn = ((e8 >> 4) & m) | (o8 & 0xf0f0_f0f0);
    (l, hn)
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Exact `sum (u - 8) * x` over one 128-element epoch (i64, no split): payload = 64 B, x = 128 i8.
pub fn epoch_exact_signed(payload: &[u8], x: &[i8]) -> i64 {
    let mut s = 0i64;
    for n in 0..16 {
        for j in 0..4 {
            let b = payload[4 * n + j];
            s += (i64::from(b & 15) - 8) * i64::from(x[8 * n + j]);
            s += (i64::from(b >> 4) - 8) * i64::from(x[8 * n + 4 + j]);
        }
    }
    s
}

/// Exact `sum u * x` (unsigned codes).
pub fn epoch_exact_unsigned(payload: &[u8], x: &[i8]) -> i64 {
    let mut s = 0i64;
    for n in 0..16 {
        for j in 0..4 {
            let b = payload[4 * n + j];
            s += i64::from(b & 15) * i64::from(x[8 * n + j]);
            s += i64::from(b >> 4) * i64::from(x[8 * n + 4 + j]);
        }
    }
    s
}

/// Defect planted into the design arithmetic (gate-3 negative controls).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Defect {
    None,
    /// L signed, Hn unsigned (swapped nibble signs).
    SwappedNibbleSign,
    /// gfx11 chain seed `-8 s_h` lost.
    LostSeed,
}

/// Per-lane partials (8 lanes q, each handles dwords 2q, 2q+1) of one epoch: returns the 8 `lo + 16*hi`
/// partial sums in the design's convention (before `reduce8` and the gfx11 seed).
pub fn epoch_lane_partials(conv: Conv, payload: &[u8], x: &[i8], defect: Defect) -> [i32; 8] {
    let mut out = [0i32; 8];
    for (q, o) in out.iter_mut().enumerate() {
        let mut lo = 0i32;
        let mut hi = 0i32;
        for i in 2 * q..2 * q + 2 {
            let xb = |k: usize| x[8 * i + k] as u8 as u32;
            let e8 = xb(0) | xb(1) << 8 | xb(2) << 16 | xb(3) << 24;
            let o8 = xb(4) | xb(5) << 8 | xb(6) << 16 | xb(7) << 24;
            let (l, hn) = split_xplane(e8, o8);
            let u = rd32(payload, 4 * i);
            let (w, wsign) = match conv {
                Conv::Gfx12 => (u ^ 0x8888_8888, true),
                Conv::Gfx11 => (u, false),
            };
            let (ls, hs) = if defect == Defect::SwappedNibbleSign {
                (true, false)
            } else {
                (false, true)
            };
            lo = dot8_ref(wsign, w, ls, l, lo);
            hi = dot8_ref(wsign, w, hs, hn, hi);
        }
        // 16*hi as shift/add with defined 32-bit behaviour.
        *o = lo.wrapping_add(hi.wrapping_shl(4));
    }
    out
}

/// `C_h` of one epoch per the design (eight-lane integer reduce, gfx11 seed from `s_h`).
pub fn epoch_c(conv: Conv, payload: &[u8], x: &[i8], s_h: i32, defect: Defect) -> i32 {
    let mut c = 0i32;
    for p in epoch_lane_partials(conv, payload, x, defect) {
        c = c.wrapping_add(p);
    }
    if conv == Conv::Gfx11 && defect != Defect::LostSeed {
        c = c.wrapping_sub(s_h.wrapping_mul(8));
    }
    c
}

// ---------------------------------------------------------------- row fold

/// Row-level fold defects (F32 side).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FoldDefect {
    None,
    /// Scale of epoch 2g+f taken from header dword (1-f).
    HalfOrderSwap,
    /// `round(round(p*C) + sum)` instead of one fma.
    NonFused,
    /// Epochs folded descending.
    EpochOrderReversed,
    /// Last epoch omitted.
    DropLastEpoch,
}

pub struct RowResult {
    pub c: Vec<i32>,
    pub y: f32,
}

/// Oracle for one output row against one live slot. `w_row` = `K/256` groups of 136 B; `xs` = `K/128`
/// X records of 136 B for the slot.
pub fn fold_row_ex(
    conv: Conv,
    w_row: &[u8],
    xs: &[u8],
    k: usize,
    bdef: Defect,
    fdef: FoldDefect,
) -> RowResult {
    let ne = k / 128;
    let mut c = vec![0i32; ne];
    let mut terms: Vec<(f32, i32)> = Vec::new();
    for h in 0..ne {
        let (g, f) = (h / 2, h % 2);
        let grp = &w_row[g * BLOCK..(g + 1) * BLOCK];
        let payload = &grp[8 + 64 * f..8 + 64 * f + 64];
        let rec = &xs[h * BLOCK..(h + 1) * BLOCK];
        let d = f32::from_bits(rd32(rec, 0));
        let s_h = rd32(rec, 4) as i32;
        let x: Vec<i8> = rec[8..136].iter().map(|&b| b as i8).collect();
        c[h] = epoch_c(conv, payload, &x, s_h, bdef);
        let sc_idx = if fdef == FoldDefect::HalfOrderSwap {
            1 - f
        } else {
            f
        };
        let sc = f16::from_bits((rd32(grp, 4 * sc_idx) & 0xffff) as u16).to_f32();
        terms.push((sc * d, c[h]));
    }
    let mut order: Vec<usize> = (0..ne).collect();
    if fdef == FoldDefect::EpochOrderReversed {
        order.reverse();
    }
    if fdef == FoldDefect::DropLastEpoch {
        order.pop();
    }
    let mut sum = 0.0f32;
    for h in order {
        let (p, ch) = terms[h];
        sum = if fdef == FoldDefect::NonFused {
            p * (ch as f32) + sum
        } else {
            p.mul_add(ch as f32, sum)
        };
    }
    RowResult { c, y: sum }
}

pub fn fold_row(conv: Conv, w_row: &[u8], xs: &[u8], k: usize) -> RowResult {
    fold_row_ex(conv, w_row, xs, k, Defect::None, FoldDefect::None)
}

// ---------------------------------------------------------------- deterministic data

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn u32(&mut self) -> u32 {
        (self.next() >> 16) as u32
    }
}

/// f16 bit patterns for the extreme symmetric scales (finite, sign clear).
pub const SCALES_EXTREME: [u16; 6] = [
    0x7bff, // 65504 max normal
    0x0001, // min subnormal
    0x0000, // +0
    0x0400, // min normal
    0x03ff, // max subnormal
    0x3c00, // 1.0
];

pub fn make_w_row(
    k: usize,
    mut byte: impl FnMut(usize, usize) -> u8,
    mut scale_bits: impl FnMut(usize) -> u16,
) -> Vec<u8> {
    let ng = k / 256;
    let mut w = vec![0u8; ng * BLOCK];
    for g in 0..ng {
        let grp = &mut w[g * BLOCK..(g + 1) * BLOCK];
        for f in 0..2 {
            let sc = scale_bits(2 * g + f) as u32;
            // junk in the high half proves only the low f16 is read
            grp[4 * f..4 * f + 4].copy_from_slice(&(sc | 0xBEEF_0000).to_le_bytes());
        }
        for i in 0..128 {
            grp[8 + i] = byte(g, i);
        }
    }
    w
}

pub fn make_x(
    k: usize,
    mut val: impl FnMut(usize, usize) -> i8,
    mut d: impl FnMut(usize) -> f32,
) -> Vec<u8> {
    let ne = k / 128;
    let mut x = vec![0u8; ne * BLOCK];
    for h in 0..ne {
        let rec = &mut x[h * BLOCK..(h + 1) * BLOCK];
        let mut s = 0i32;
        for i in 0..128 {
            let v = val(h, i);
            rec[8 + i] = v as u8;
            s += i32::from(v);
        }
        rec[0..4].copy_from_slice(&d(h).to_bits().to_le_bytes());
        rec[4..8].copy_from_slice(&s.to_le_bytes());
    }
    x
}

// ---------------------------------------------------------------- goldens

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// One live slot (slot 0) + 15 pad slots (all pad Y rows = +0).
    Live = 0,
    /// Valid tile whose 16 slots are all pad (X = 0, d = +0, s = 0): every Y = +0.
    AllPad = 1,
    /// Sentinel expert (e < 0 || e >= E): tile untouched (Y keeps its poison).
    Sentinel = 2,
    /// Live, but the X header `s_h` is deliberately altered (diagnostic: gfx11 differs from gfx12).
    AlteredS = 3,
}

pub struct Golden {
    pub name: String,
    pub kind: Kind,
    pub k: usize,
    pub rows: usize,
    /// `rows * (K/256) * 136` B.
    pub w: Vec<u8>,
    /// `K/128` records x 136 B for the live slot (zeros for AllPad).
    pub x: Vec<u8>,
    /// `[rows][K/128]` C_h per convention (gfx11 uses the header s_h as stored).
    pub c12: Vec<i32>,
    pub c11: Vec<i32>,
    /// live-row F32 bits per row per convention. Pad rows (15 per row) are `PAD_BITS`; sentinel `POISON`.
    pub y12: Vec<u32>,
    pub y11: Vec<u32>,
}

pub const PAD_BITS: u32 = 0;

impl Golden {
    pub fn row_bytes(&self) -> usize {
        self.k / 256 * BLOCK
    }
    pub fn w_row(&self, r: usize) -> &[u8] {
        &self.w[r * self.row_bytes()..(r + 1) * self.row_bytes()]
    }
}

fn build(name: &str, kind: Kind, k: usize, w_rows: Vec<Vec<u8>>, x: Vec<u8>) -> Golden {
    let rows = w_rows.len();
    let ne = k / 128;
    let (mut c12, mut c11, mut y12, mut y11) = (vec![], vec![], vec![], vec![]);
    for r in &w_rows {
        match kind {
            Kind::Sentinel => {
                y12.push(POISON);
                y11.push(POISON);
                c12.extend(std::iter::repeat_n(0, ne));
                c11.extend(std::iter::repeat_n(0, ne));
            }
            _ => {
                let a = fold_row(Conv::Gfx12, r, &x, k);
                let b = fold_row(Conv::Gfx11, r, &x, k);
                c12.extend(&a.c);
                c11.extend(&b.c);
                y12.push(a.y.to_bits());
                y11.push(b.y.to_bits());
            }
        }
    }
    Golden {
        name: name.into(),
        kind,
        k,
        rows,
        w: w_rows.concat(),
        x,
        c12,
        c11,
        y12,
        y11,
    }
}

fn pattern_x(k: usize, pat: usize, rng: &mut Rng) -> Vec<u8> {
    let dvals = [
        1.0f32,
        0.5,
        3.7e-3,
        1.1920929e-7,
        f32::from_bits(0x0040_0000),
        1.0e18,
        6.0e-8,
        2.5,
    ];
    let d = |h: usize| dvals[h % dvals.len()];
    match pat {
        0 => make_x(k, |_, _| -128, d),
        1 => make_x(k, |_, _| -1, d),
        2 => make_x(k, |_, _| 127, d),
        3 => make_x(k, |_, _| 0, d),
        4 => make_x(k, |_, i| if i % 2 == 0 { -128 } else { 127 }, d),
        // near-cancelling folds: alternating sign epochs, identical d
        5 => make_x(k, |h, _| if h % 2 == 0 { 127 } else { -127 }, |_| 1.0),
        // every int8 value (all low/high nibble combinations)
        6 => make_x(
            k,
            |h, i| ((h * 128 + i) as u32).wrapping_mul(37) as u8 as i8,
            d,
        ),
        _ => {
            let mut v = vec![0i8; k];
            for e in v.iter_mut() {
                *e = rng.u32() as u8 as i8;
            }
            make_x(k, |h, i| v[h * 128 + i], d)
        }
    }
}

const PAT_NAMES: [&str; 8] = [
    "m128", "m1", "p127", "zero", "alt", "cancel", "allint8", "rand",
];

fn weight_rows(k: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut rows = Vec::new();
    let one = |_| 0x3c00u16;
    // uniform nibble 0,7,8,15 (all 8 nibbles of each dword equal)
    for n in [0u8, 7, 8, 15] {
        rows.push(make_w_row(k, |_, _| n | n << 4, one));
    }
    // alternate nibble positions: (lo, hi) pairs
    for (lo, hi) in [
        (0u8, 7u8),
        (7, 0),
        (8, 15),
        (15, 8),
        (0, 15),
        (15, 0),
        (7, 8),
        (8, 7),
    ] {
        rows.push(make_w_row(k, |_, _| lo | hi << 4, one));
    }
    // extreme scales on nibble 15 and nibble 0, independent epoch halves
    for (i, &s) in SCALES_EXTREME.iter().enumerate() {
        let alt = SCALES_EXTREME[(i + 3) % SCALES_EXTREME.len()];
        rows.push(make_w_row(
            k,
            |_, _| 0xff,
            |e| if e % 2 == 0 { s } else { alt },
        ));
    }
    rows.push(make_w_row(
        k,
        |_, _| 0x00,
        |e| if e % 2 == 0 { 0x7bff } else { 0x0001 },
    ));
    // random nibbles, random finite scales
    for _ in 0..6 {
        let bytes: Vec<u8> = (0..k / 2).map(|_| rng.u32() as u8).collect();
        rows.push(make_w_row(
            k,
            |g, i| bytes[g * 128 + i],
            |e| {
                let s = (rng.u32() & 0x7bff) as u16; // finite, sign clear
                if e == 0 {
                    0x3c00
                } else {
                    s
                }
            },
        ));
    }
    rows
}

/// The deterministic golden set (both K, adversarial patterns, pad / sentinel / altered-s).
pub fn generate_goldens() -> Vec<Golden> {
    let mut out = Vec::new();
    for &k in &[2304usize, 1280] {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ k as u64);
        let rows = weight_rows(k, &mut rng);
        for pat in 0..8 {
            let x = pattern_x(k, pat, &mut rng);
            out.push(build(
                &format!("k{k}_{}", PAT_NAMES[pat]),
                Kind::Live,
                k,
                rows.clone(),
                x,
            ));
        }
        // all-pad tile: X = 0, d = +0, s = 0 (the producer's pad slots)
        let zero = make_x(k, |_, _| 0, |_| 0.0);
        out.push(build(
            &format!("k{k}_allpad"),
            Kind::AllPad,
            k,
            rows.clone(),
            zero,
        ));
        // sentinel tile: nothing computed, nothing written
        out.push(build(
            &format!("k{k}_sentinel"),
            Kind::Sentinel,
            k,
            rows[..4].to_vec(),
            vec![0u8; k / 128 * BLOCK],
        ));
        // altered small s_h on a live X (diagnostic gfx11 seed vs gfx12 ignoring it)
        let mut x = pattern_x(k, 7, &mut rng);
        for h in 0..k / 128 {
            let s = rd32(&x, h * BLOCK + 4) as i32 + 3;
            x[h * BLOCK + 4..h * BLOCK + 8].copy_from_slice(&s.to_le_bytes());
        }
        out.push(build(
            &format!("k{k}_altered_s"),
            Kind::AlteredS,
            k,
            rows.clone(),
            x,
        ));
    }
    out
}

// ---------------------------------------------------------------- file format

pub fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/expert_m1_goldens_v1.bin")
}

fn put32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

/// `"EM1G0001"`, u32 ncases, per case: u8 namelen, name, u32 kind, u32 K, u32 rows, W, X, c12 (i32),
/// c11 (i32), y12 (u32), y11 (u32); W/X lengths derived from (K, rows); little-endian.
pub fn serialize(gs: &[Golden]) -> Vec<u8> {
    let mut o = b"EM1G0001".to_vec();
    put32(&mut o, gs.len() as u32);
    for g in gs {
        o.push(g.name.len() as u8);
        o.extend_from_slice(g.name.as_bytes());
        put32(&mut o, g.kind as u32);
        put32(&mut o, g.k as u32);
        put32(&mut o, g.rows as u32);
        o.extend_from_slice(&g.w);
        o.extend_from_slice(&g.x);
        for v in g.c12.iter().chain(&g.c11) {
            put32(&mut o, *v as u32);
        }
        for v in g.y12.iter().chain(&g.y11) {
            put32(&mut o, *v);
        }
    }
    o
}

pub fn parse(b: &[u8]) -> Result<Vec<Golden>, String> {
    if b.len() < 12 || &b[..8] != b"EM1G0001" {
        return Err("bad magic".into());
    }
    let n = rd32(b, 8) as usize;
    let mut p = 12usize;
    let mut out = Vec::new();
    let take = |p: &mut usize, len: usize| -> Result<&[u8], String> {
        let s = b.get(*p..*p + len).ok_or("truncated")?;
        *p += len;
        Ok(s)
    };
    for _ in 0..n {
        let nl = take(&mut p, 1)?[0] as usize;
        let name = String::from_utf8(take(&mut p, nl)?.to_vec()).map_err(|e| e.to_string())?;
        let kind = match rd32(take(&mut p, 4)?, 0) {
            0 => Kind::Live,
            1 => Kind::AllPad,
            2 => Kind::Sentinel,
            3 => Kind::AlteredS,
            _ => return Err("bad kind".into()),
        };
        let k = rd32(take(&mut p, 4)?, 0) as usize;
        let rows = rd32(take(&mut p, 4)?, 0) as usize;
        let w = take(&mut p, rows * (k / 256) * BLOCK)?.to_vec();
        let x = take(&mut p, (k / 128) * BLOCK)?.to_vec();
        let ne = k / 128;
        let ri = |p: &mut usize, cnt: usize| -> Result<Vec<u32>, String> {
            let s = take(p, 4 * cnt)?;
            Ok((0..cnt).map(|i| rd32(s, 4 * i)).collect())
        };
        let c12 = ri(&mut p, rows * ne)?
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let c11 = ri(&mut p, rows * ne)?
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let y12 = ri(&mut p, rows)?;
        let y11 = ri(&mut p, rows)?;
        out.push(Golden {
            name,
            kind,
            k,
            rows,
            w,
            x,
            c12,
            c11,
            y12,
            y11,
        });
    }
    Ok(out)
}

pub fn load_goldens(path: &std::path::Path) -> Result<Vec<Golden>, String> {
    parse(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
}
