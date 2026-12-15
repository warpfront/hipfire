// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Wave-3 exit gate (design §7, M4): the authored leaf `pm_qt53_k640_cached_v1`
//! end to end.
//!
//! * R11: the shared corpus `tests/fixtures/qt53_k640_vectors.bin` (format v1),
//!   its reader with every rejection, and the `#[ignore]` generator that
//!   writes or reproduces it.
//! * §4 "Two different object proofs" A and R8: deterministic object and GNU
//!   archive, index parse, structural archive checker with damaged copies,
//!   object properties, re-lift equals recipe, leaf facts.
//! * ABI/structure mutants that `verify_leaf` must reject and value mutants
//!   that pass it but must fail the §3 scalar comparison.
//! * Corpus replay under the R10 domain rule, with every FMA activation read
//!   and every multishift row read checked against the §3 law.
//!
//! The case generator is deterministic: splitmix64 seeded from [`SEED`], one
//! independent stream per category (see [`CATEGORIES`]). Every case is named
//! by its global index and its category (`category[k]`).
//!
//! "Real reduction" in this file means: `sums[g]` is the sum of the group's 128
//! activations `x[128g..128g+128]`, added left to right in `f32`
//! (round-to-nearest-even) starting from `+0.0`.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::LazyLock;

use object::read::archive::ArchiveFile;
use object::{
    elf, Architecture, BinaryFormat, Endianness, Object, ObjectKind, ObjectSection, ObjectSymbol,
    RelocationFlags, RelocationTarget, SectionFlags, SymbolFlags, SymbolKind, SymbolSection,
};
use peacemaker_x86::effects::{self, Abi, LeafFacts};
use peacemaker_x86::model::{self, Inputs, Read, Region, Trace};
use peacemaker_x86::qt53::{self, Recipe, RecipeFixup, SYMBOL};
use peacemaker_x86::{
    emit, lift, table, Error, Features, FormId, Inst, Lifted, Mem, Operand, Reg, RelocKind,
    Selector, Stage,
};
use sha2::{Digest, Sha256};

// ------------------------------------------------------------------- pins

/// Seed of every generator stream (ASCII "QT53K640").
const SEED: u64 = 0x5154_3533_4B36_3430;
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Number of cases in the committed corpus.
const CASE_COUNT: u32 = 202;
/// SHA-256 of the committed corpus file.
const CORPUS_SHA256: &str = "381ff17a4a3e4f364ae1773a4c6fa90e73eeb258c98d3fc5fde8431ab6a5f20a";
/// SHA-256 of `emit::qt53_object()`.
const OBJECT_SHA256: &str = "1a2ef2d0292717c3030c6d592a056e257945e656345732750d17248c0484509e";
/// SHA-256 of `emit::qt53_archive()`.
const ARCHIVE_SHA256: &str = "b1abb7da0497b3bebc2f1ce07b8221157ca852e85473bfd2cef6a0dad727ec95";

const WRITE_ENV: &str = "PM_X86_WRITE_VECTORS";

// ----------------------------------------------------------- corpus format

const MAGIC: &[u8; 8] = b"QT53V001";
const FILE_HEADER: usize = 12;
const ROW_LEN: usize = 340;
const K: usize = 640;
const NSUMS: usize = 5;
const CASE_LEN: usize = 2924;
const X_AT: usize = ROW_LEN; // 340
const SUMS_AT: usize = X_AT + 4 * K; // 2900
const RESULT_AT: usize = SUMS_AT + 4 * NSUMS; // 2920

const _: () = assert!(RESULT_AT + 4 == CASE_LEN);

/// One committed case: inputs as bit patterns and the model's result bits.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Record {
    row: [u8; ROW_LEN],
    x: [u32; K],
    sums: [u32; NSUMS],
    result: u32,
}

impl Record {
    fn x_f32(&self) -> Vec<f32> {
        self.x.iter().map(|b| f32::from_bits(*b)).collect()
    }

    fn sums_f32(&self) -> Vec<f32> {
        self.sums.iter().map(|b| f32::from_bits(*b)).collect()
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.row);
        for v in &self.x {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.sums {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.result.to_le_bytes());
    }

    fn decode(b: &[u8]) -> Record {
        assert_eq!(b.len(), CASE_LEN);
        let u32_at = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let mut row = [0u8; ROW_LEN];
        row.copy_from_slice(&b[..ROW_LEN]);
        let mut x = [0u32; K];
        for (i, v) in x.iter_mut().enumerate() {
            *v = u32_at(X_AT + 4 * i);
        }
        let mut sums = [0u32; NSUMS];
        for (i, v) in sums.iter_mut().enumerate() {
            *v = u32_at(SUMS_AT + 4 * i);
        }
        Record {
            row,
            x,
            sums,
            result: u32_at(RESULT_AT),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CorpusError {
    BadMagic,
    ZeroCount,
    Overflow,
    Truncated { need: usize, have: usize },
    Trailing { extra: usize },
}

/// `FILE_HEADER + count * case_len`, or `None` when it does not fit `usize`.
fn total_len(count: u32, case_len: usize) -> Option<usize> {
    usize::try_from(count)
        .ok()?
        .checked_mul(case_len)?
        .checked_add(FILE_HEADER)
}

/// R11 reader: magic, LE `u32` count (> 0), then exactly `count` records.
fn parse_corpus(b: &[u8]) -> Result<Vec<Record>, CorpusError> {
    if b.len() < MAGIC.len() {
        return Err(CorpusError::Truncated {
            need: FILE_HEADER,
            have: b.len(),
        });
    }
    if &b[..MAGIC.len()] != MAGIC {
        return Err(CorpusError::BadMagic);
    }
    if b.len() < FILE_HEADER {
        return Err(CorpusError::Truncated {
            need: FILE_HEADER,
            have: b.len(),
        });
    }
    let count = u32::from_le_bytes(b[8..12].try_into().unwrap());
    if count == 0 {
        return Err(CorpusError::ZeroCount);
    }
    let need = total_len(count, CASE_LEN).ok_or(CorpusError::Overflow)?;
    if b.len() < need {
        return Err(CorpusError::Truncated {
            need,
            have: b.len(),
        });
    }
    if b.len() > need {
        return Err(CorpusError::Trailing {
            extra: b.len() - need,
        });
    }
    let (cases, rest) = b[FILE_HEADER..].as_chunks::<CASE_LEN>();
    debug_assert!(rest.is_empty());
    Ok(cases.iter().map(|c| Record::decode(c)).collect())
}

fn serialize_corpus(records: &[Record]) -> Vec<u8> {
    assert!(!records.is_empty(), "a corpus has at least one case");
    let count = u32::try_from(records.len()).expect("case count fits u32");
    let mut out = Vec::with_capacity(total_len(count, CASE_LEN).expect("corpus size fits usize"));
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&count.to_le_bytes());
    for r in records {
        r.encode_into(&mut out);
    }
    out
}

fn hex_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qt53_k640_vectors.bin")
}

static COMMITTED_BYTES: LazyLock<Vec<u8>> = LazyLock::new(|| {
    std::fs::read(corpus_path()).unwrap_or_else(|e| {
        panic!(
            "cannot read {}: {e} (generate it with {WRITE_ENV}=1)",
            corpus_path().display()
        )
    })
});

static COMMITTED_RECORDS: LazyLock<Vec<Record>> =
    LazyLock::new(|| parse_corpus(&COMMITTED_BYTES).expect("committed corpus parses"));

static LIFTED_OBJECT: LazyLock<(Vec<u8>, Lifted)> = LazyLock::new(|| {
    let obj = emit::qt53_object().expect("qt53_object");
    let lifted = lift::checked(&obj, Selector::Symbol(SYMBOL)).expect("re-lift");
    (obj, lifted)
});

fn committed_bytes() -> &'static [u8] {
    &COMMITTED_BYTES
}

fn committed_records() -> &'static [Record] {
    &COMMITTED_RECORDS
}

fn lifted_object() -> &'static (Vec<u8>, Lifted) {
    &LIFTED_OBJECT
}

// ------------------------------------------------------------ PRNG + floats

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform-enough value in `0..n` (modulo bias is irrelevant here).
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    fn flip(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    fn fill(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

/// Random finite normal `f32` with biased exponent in `lo..=hi`.
fn normal_f32(rng: &mut Rng, lo: u32, hi: u32) -> u32 {
    let sign = (rng.below(2) as u32) << 31;
    let exp = lo + rng.below(u64::from(hi - lo + 1)) as u32;
    sign | (exp << 23) | rng.below(1 << 23) as u32
}

/// Random finite normal half with biased exponent in `lo..=hi` (1..=30).
fn half_normal(rng: &mut Rng, lo: u16, hi: u16) -> u16 {
    let sign = (rng.below(2) as u16) << 15;
    let exp = lo + rng.below(u64::from(hi - lo + 1)) as u16;
    sign | (exp << 10) | rng.below(1024) as u16
}

fn subnormal_f32(rng: &mut Rng) -> u32 {
    ((rng.below(2) as u32) << 31) | (1 + rng.below(0x7f_ffff) as u32)
}

fn subnormal_half(rng: &mut Rng) -> u16 {
    ((rng.below(2) as u16) << 15) | (1 + rng.below(1023) as u16)
}

fn bits(v: f32) -> u32 {
    v.to_bits()
}

/// The documented real reduction: each group's 128 activations summed left to
/// right in `f32` from `+0.0`.
fn real_sums(x: &[u32; K]) -> [u32; NSUMS] {
    let mut out = [0u32; NSUMS];
    for (g, o) in out.iter_mut().enumerate() {
        let mut s = 0.0f32;
        for i in 0..128 {
            s += f32::from_bits(x[128 * g + i]);
        }
        *o = s.to_bits();
    }
    out
}

// ------------------------------------------------------------------- cases

#[derive(Clone)]
struct Case {
    row: [u8; ROW_LEN],
    x: [u32; K],
    sums: [u32; NSUMS],
}

impl Case {
    fn zero() -> Case {
        Case {
            row: [0; ROW_LEN],
            x: [0; K],
            sums: [0; NSUMS],
        }
    }

    fn set_s(&mut self, g: usize, v: u16) {
        self.row[68 * g..68 * g + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn set_t(&mut self, g: usize, v: u16) {
        self.row[68 * g + 2..68 * g + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn set_header(&mut self, g: usize, s: u16, t: u16) {
        self.set_s(g, s);
        self.set_t(g, t);
    }

    fn payload(&mut self, g: usize) -> &mut [u8] {
        &mut self.row[68 * g + 4..68 * g + 68]
    }

    /// Nibble `i` (0..16) of qword `j` (0..8) of group `g`.
    fn set_nibble(&mut self, g: usize, j: usize, i: usize, v: u8) {
        let at = 68 * g + 4 + 8 * j + i / 2;
        let sh = 4 * (i & 1);
        self.row[at] = (self.row[at] & !(0xF << sh)) | ((v & 0xF) << sh);
    }

    /// Activation of group `g`, step `j`, lane `i`.
    fn set_x(&mut self, g: usize, j: usize, i: usize, v: u32) {
        self.x[128 * g + 16 * j + i] = v;
    }
}

/// The §3 lane program for one group with plain `f32` arithmetic (finite
/// inputs only): the group's `dot`.
fn group_dot(c: &Case, g: usize) -> u32 {
    let mut z = [0.0f32; 16];
    for j in 0..8 {
        let at = 68 * g + 4 + 8 * j;
        let w = u64::from_le_bytes(c.row[at..at + 8].try_into().unwrap());
        for i in 0..16 {
            let n = ((w >> (4 * i)) & 15) as f32;
            z[i] = n.mul_add(f32::from_bits(c.x[128 * g + 16 * j + i]), z[i]);
        }
    }
    let mut a = [0.0f32; 8];
    for i in 0..8 {
        a[i] = z[i] + z[i + 8];
    }
    let mut b = [0.0f32; 4];
    for i in 0..4 {
        b[i] = a[i] + a[i + 4];
    }
    ((b[0] + b[1]) + (b[2] + b[3])).to_bits()
}

/// Random finite row and activations with real reductions. `mode` selects the
/// magnitude ranges (cycled mod 4).
fn random_case(rng: &mut Rng, mode: usize) -> Case {
    let mut c = Case::zero();
    rng.fill(&mut c.row);
    let (hlo, hhi, xlo, xhi) = match mode % 4 {
        0 => (10, 18, 120, 134),
        1 => (1, 30, 120, 134),
        2 => (10, 18, 80, 170),
        _ => (8, 20, 100, 150),
    };
    for g in 0..5 {
        let (s, t) = (half_normal(rng, hlo, hhi), half_normal(rng, hlo, hhi));
        c.set_header(g, s, t);
    }
    for v in c.x.iter_mut() {
        *v = normal_f32(rng, xlo, xhi);
    }
    c.sums = real_sums(&c.x);
    c
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Domain {
    Finite,
    NonFinite,
}

/// What the category promises about the result bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    Any,
    /// Exactly `+0.0` (round-to-nearest cannot produce `-0.0` here: the
    /// accumulator starts at `+0` and `+0 + -0 = +0`).
    PlusZero,
    Infinite,
    /// The x86 default NaN `0xFFC00000`.
    DefaultNan,
}

struct Category {
    name: &'static str,
    count: usize,
    domain: Domain,
    expect: Expect,
    build: fn(&mut Rng, usize) -> Case,
}

fn random_real_sums(rng: &mut Rng, k: usize) -> Case {
    random_case(rng, k)
}

fn random_independent_sums(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, k);
    for s in c.sums.iter_mut() {
        *s = normal_f32(rng, 100, 150);
    }
    c
}

fn random_mutated_sums(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, k);
    let g = k % NSUMS;
    c.sums[g] ^= 1 << rng.below(23);
    if k % 4 == 3 {
        c.sums[(g + 2) % NSUMS] ^= 0x8000_0000;
    }
    c
}

/// `t = -s`, `sums = dot` in every group: each affine term is exactly `+0`.
fn cancel_exact(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, k);
    for g in 0..5 {
        let s = half_normal(rng, 10, 18);
        c.set_header(g, s, s ^ 0x8000);
        c.sums[g] = group_dot(&c, g);
    }
    c
}

/// As [`cancel_exact`] but one sum is one ulp off.
fn cancel_near(rng: &mut Rng, k: usize) -> Case {
    let mut c = cancel_exact(rng, k);
    c.sums[k % NSUMS] += 1;
    c
}

/// Groups 0 and 1 are identical with negated headers; groups 2..4 are
/// zero-headed: the five terms cancel to `+0`.
fn cancel_across_groups(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, k);
    let p0: [u8; 64] = c.payload(0).try_into().unwrap();
    c.payload(1).copy_from_slice(&p0);
    for i in 0..128 {
        c.x[128 + i] = c.x[i];
    }
    c.sums[1] = c.sums[0];
    let (s, t) = (half_normal(rng, 10, 18), half_normal(rng, 10, 18));
    c.set_header(0, s, t);
    c.set_header(1, s ^ 0x8000, t ^ 0x8000);
    for g in 2..5 {
        c.set_header(g, 0, 0);
    }
    c
}

/// All nibbles 1 and activations alternating `+v`/`-v` per step: every
/// accumulator lane returns to exactly `+0`; sums are zeros.
fn cancel_lanes(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 0);
    for g in 0..5 {
        c.payload(g).fill(0x11);
        for i in 0..16 {
            let v = normal_f32(rng, 120, 134);
            for j in 0..8 {
                c.set_x(g, j, i, if j % 2 == 0 { v } else { v ^ 0x8000_0000 });
            }
        }
        c.sums[g] = match k {
            0 => 0,
            1 => 0x8000_0000,
            _ => {
                if g % 2 == 0 {
                    0
                } else {
                    0x8000_0000
                }
            }
        };
    }
    c
}

fn signed_zero(rng: &mut Rng, k: usize) -> Case {
    match k {
        0 | 1 => {
            let mut c = Case::zero();
            for g in 0..5 {
                c.set_header(g, 0xBC00, 0xBC00);
            }
            for v in c.x.iter_mut() {
                *v = normal_f32(rng, 120, 134);
            }
            c.sums = [if k == 0 { 0 } else { 0x8000_0000 }; NSUMS];
            c
        }
        2 => {
            let mut c = random_case(rng, 0);
            for g in 0..5 {
                c.set_header(g, 0x3C00, 0x3C00);
            }
            c.x = [0x8000_0000; K];
            c.sums = [0; NSUMS];
            c
        }
        3 => {
            let mut c = random_case(rng, 0);
            for g in 0..5 {
                c.set_header(g, 0x8000, 0x0000);
            }
            c
        }
        4 => {
            let mut c = random_case(rng, 0);
            for g in 0..5 {
                c.set_header(g, 0x8000, 0x8000);
            }
            c.sums = [0; NSUMS];
            c
        }
        _ => {
            // -(2^-24) * 2^-130 underflows to -0 in both products.
            let mut c = Case::zero();
            c.set_header(0, 0x8001, 0x8001);
            c.set_nibble(0, 0, 0, 1);
            c.set_x(0, 0, 0, 0x0008_0000);
            c.sums[0] = 0x0008_0000;
            c
        }
    }
}

fn subnormal_halves(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 3);
    for g in 0..5 {
        let (s, t) = match k {
            0 => (0x0001, 0x0001),
            1 => (0x03FF, 0x03FF),
            2 => (0x8001, 0x8001),
            3 => (0x83FF, 0x83FF),
            _ => {
                let t = if rng.flip() {
                    subnormal_half(rng)
                } else {
                    half_normal(rng, 10, 18)
                };
                (subnormal_half(rng), t)
            }
        };
        c.set_header(g, s, t);
    }
    c
}

fn subnormal_acts(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 0);
    for v in c.x.iter_mut() {
        *v = if k < 4 || rng.flip() {
            subnormal_f32(rng)
        } else {
            normal_f32(rng, 1, 10)
        };
    }
    c.sums = real_sums(&c.x);
    if k % 2 == 1 {
        for s in c.sums.iter_mut() {
            *s = subnormal_f32(rng);
        }
    }
    c
}

fn extremal_halves(rng: &mut Rng, k: usize) -> Case {
    let mut c = Case::zero();
    if k < 4 {
        rng.fill(&mut c.row);
    } else {
        c.row.fill(0xFF);
    }
    for g in 0..5 {
        let flip = if g % 2 == 1 { 0x8000 } else { 0 };
        let s = if k & 1 == 0 { 0x7BFF } else { 0xFBFF } ^ flip;
        let t = if k & 2 == 0 { 0x7BFF } else { 0xFBFF } ^ flip;
        c.set_header(g, s, t);
    }
    for v in c.x.iter_mut() {
        *v = normal_f32(rng, 124, 130);
    }
    c.sums = real_sums(&c.x);
    c
}

fn nibble_uniform(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 0);
    for g in 0..5 {
        c.payload(g).fill((k as u8) * 0x11);
    }
    c
}

fn nibble_rotate(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 0);
    for g in 0..5 {
        for j in 0..8 {
            for i in 0..16 {
                c.set_nibble(g, j, i, ((i + k + j + g) & 15) as u8);
            }
        }
    }
    c
}

/// Groups 0..3 are all-zero rows, zero activations and zero sums.
fn fifth_group_only(rng: &mut Rng, k: usize) -> Case {
    let mut c = Case::zero();
    let fill_x = |c: &mut Case, rng: &mut Rng| {
        for i in 0..128 {
            c.x[512 + i] = normal_f32(rng, 120, 134);
        }
    };
    match k {
        0 => {
            rng.fill(c.payload(4));
            let (s, t) = (half_normal(rng, 10, 18), half_normal(rng, 10, 18));
            c.set_header(4, s, t);
            fill_x(&mut c, rng);
            c.sums[4] = normal_f32(rng, 120, 134);
        }
        1 => {
            c.payload(4).fill(0xFF);
            c.set_header(4, 0x3C00, 0x3C00);
            fill_x(&mut c, rng);
            let mut x = [0u32; K];
            x[512..].copy_from_slice(&c.x[512..]);
            c.sums = real_sums(&x);
        }
        2 => {
            let (s, t) = (half_normal(rng, 10, 18), half_normal(rng, 10, 18));
            c.set_header(4, s, t);
            fill_x(&mut c, rng);
            c.sums[4] = normal_f32(rng, 120, 134);
        }
        3 => {
            rng.fill(c.payload(4));
            c.set_header(4, 0, 0);
            fill_x(&mut c, rng);
            c.sums[4] = normal_f32(rng, 120, 134);
        }
        4 => {
            c.set_header(4, 0x4000, 0x3C00);
            c.set_nibble(4, 7, 15, 7);
            c.x[639] = normal_f32(rng, 120, 134);
        }
        _ => {
            c.set_header(4, 0x3C00, 0x0000);
            c.set_nibble(4, 0, 0, 15);
            c.x[512] = normal_f32(rng, 120, 134);
        }
    }
    c
}

fn overflow_inf(_rng: &mut Rng, k: usize) -> Case {
    let big = bits(3.0e38);
    let half_max = bits(2.5e38);
    let neg = 0x8000_0000u32;
    let mut c = Case::zero();
    match k {
        0 => {
            c.set_s(0, 0x3C00);
            c.set_nibble(0, 0, 0, 15);
            c.set_x(0, 0, 0, big);
        }
        1 => {
            c.set_s(0, 0x3C00);
            c.set_nibble(0, 0, 0, 15);
            c.set_x(0, 0, 0, big | neg);
        }
        2 => {
            c.set_s(0, 0x7BFF);
            c.set_nibble(0, 0, 0, 1);
            c.set_x(0, 0, 0, bits(1.0e35));
        }
        3 => {
            c.set_t(0, 0x7BFF);
            c.sums[0] = big;
        }
        4 | 5 => {
            let sign = if k == 5 { neg } else { 0 };
            for g in 0..2 {
                c.set_s(g, 0x3C00);
                c.set_nibble(g, 0, 0, 1);
                c.set_x(g, 0, 0, half_max | sign);
            }
        }
        6 => {
            c.set_s(0, 0x3C00);
            c.set_nibble(0, 0, 0, 1);
            c.set_nibble(0, 0, 8, 1);
            c.set_x(0, 0, 0, half_max);
            c.set_x(0, 0, 8, half_max);
        }
        _ => {
            c.set_s(0, 0x3C00);
            c.set_nibble(0, 0, 0, 1);
            c.set_nibble(0, 0, 4, 1);
            c.set_x(0, 0, 0, half_max | neg);
            c.set_x(0, 0, 4, half_max | neg);
        }
    }
    c
}

fn invalid_nan(_rng: &mut Rng, k: usize) -> Case {
    let big = bits(3.0e38);
    let neg = 0x8000_0000u32;
    let mut c = Case::zero();
    match k {
        0 => {
            for (g, sign) in [(0, 0), (1, neg)] {
                c.set_s(g, 0x3C00);
                c.set_nibble(g, 0, 0, 15);
                c.set_x(g, 0, 0, big | sign);
            }
        }
        1 | 2 => {
            if k == 2 {
                c.set_s(0, 0x8000);
            }
            c.set_nibble(0, 0, 0, 15);
            c.set_x(0, 0, 0, big);
        }
        3..=6 => {
            // Inf - Inf at the a, b, first final-add and outer final-add stages.
            let (p, q) = match k {
                3 => (0, 8),
                4 => (0, 4),
                5 => (0, 1),
                _ => (0, 2),
            };
            c.set_s(0, 0x3C00);
            c.set_nibble(0, 0, p, 15);
            c.set_nibble(0, 0, q, 15);
            c.set_x(0, 0, p, big);
            c.set_x(0, 0, q, big | neg);
        }
        _ => {
            c.set_header(0, 0x7BFF, 0xFBFF);
            c.set_nibble(0, 0, 0, 1);
            c.set_x(0, 0, 0, bits(1.0e35));
            c.sums[0] = big;
        }
    }
    c
}

fn nonfinite(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 0);
    let pinf = 0x7F80_0000u32;
    let ninf = 0xFF80_0000u32;
    match k {
        0 => c.set_s(0, 0x7E00),
        1 => c.set_s(2, 0x7C01),
        2 => c.set_t(4, 0xFE00),
        3 => c.set_s(1, 0x7C00),
        4 => c.set_s(3, 0xFC00),
        5 => c.set_t(0, 0x7C00),
        6 => c.set_t(2, 0xFC00),
        7 => c.x[0] = 0x7FC0_1234,
        8 => c.x[639] = 0x7F80_0001,
        9 => c.x[300] = 0xFFC1_2345,
        10 => c.x[5] = pinf,
        11 => c.x[200] = ninf,
        12 => {
            c.x[0] = pinf;
            c.set_nibble(0, 0, 0, 0);
        }
        13 => {
            c.x[0] = pinf;
            c.x[16] = ninf;
            c.set_nibble(0, 0, 0, 1);
            c.set_nibble(0, 1, 0, 1);
        }
        14 => c.sums[0] = 0x7FC0_0001,
        15 => c.sums[3] = 0xFF80_0001,
        16 => c.sums[1] = pinf,
        17 => c.sums[4] = ninf,
        18 => {
            c.set_t(1, 0x0000);
            c.sums[1] = pinf;
        }
        19 => {
            c.sums[0] = pinf;
            c.sums[2] = ninf;
        }
        20 => {
            c.set_s(2, 0x7C00);
            c.payload(2).fill(0);
        }
        _ => {
            c.set_s(1, 0x7E00);
            c.x[400] = 0x7FC0_AAAA;
            c.sums[4] = 0xFFC0_BBBB;
        }
    }
    c
}

/// Payload bytes 0..4 of each group are the dead half lanes of the widened
/// header: make them look like half NaNs/Infs. They are not part of the R10
/// finite test.
fn finite_dead_lanes(rng: &mut Rng, k: usize) -> Case {
    let mut c = random_case(rng, 0);
    let pat: [u8; 4] = match k {
        0 => [0x00, 0x7E, 0x01, 0x7C],
        1 => [0x00, 0xFC, 0xFF, 0x7F],
        2 => [0xFF; 4],
        _ => [0x00, 0x7C, 0x00, 0xFC],
    };
    for g in 0..5 {
        c.payload(g)[..4].copy_from_slice(&pat);
    }
    c
}

macro_rules! cat {
    ($name:literal, $count:expr, $dom:ident, $exp:ident, $f:ident) => {
        Category {
            name: $name,
            count: $count,
            domain: Domain::$dom,
            expect: Expect::$exp,
            build: $f,
        }
    };
}

/// The corpus layout: categories in file order. Case index → category is the
/// prefix-sum of the counts.
const CATEGORIES: &[Category] = &[
    cat!("random-real-sums", 48, Finite, Any, random_real_sums),
    cat!(
        "random-independent-sums",
        16,
        Finite,
        Any,
        random_independent_sums
    ),
    cat!("random-mutated-sums", 16, Finite, Any, random_mutated_sums),
    cat!("cancel-exact", 3, Finite, PlusZero, cancel_exact),
    cat!("cancel-near", 3, Finite, Any, cancel_near),
    cat!(
        "cancel-across-groups",
        3,
        Finite,
        PlusZero,
        cancel_across_groups
    ),
    cat!("cancel-lanes", 3, Finite, PlusZero, cancel_lanes),
    cat!("signed-zero", 6, Finite, PlusZero, signed_zero),
    cat!("subnormal-halves", 8, Finite, Any, subnormal_halves),
    cat!("subnormal-acts", 8, Finite, Any, subnormal_acts),
    cat!("extremal-halves", 8, Finite, Any, extremal_halves),
    cat!("nibble-uniform", 16, Finite, Any, nibble_uniform),
    cat!("nibble-rotate", 16, Finite, Any, nibble_rotate),
    cat!("fifth-group-only", 6, Finite, Any, fifth_group_only),
    cat!("overflow-inf", 8, Finite, Infinite, overflow_inf),
    cat!("invalid-nan", 8, Finite, DefaultNan, invalid_nan),
    cat!("nonfinite", 22, NonFinite, Any, nonfinite),
    cat!("finite-dead-lanes", 4, Finite, Any, finite_dead_lanes),
];

fn total_cases() -> usize {
    CATEGORIES.iter().map(|c| c.count).sum()
}

/// Category and index-within-category of global case `index`.
fn locate(index: usize) -> (&'static Category, usize) {
    let mut left = index;
    for c in CATEGORIES {
        if left < c.count {
            return (c, left);
        }
        left -= c.count;
    }
    panic!(
        "case index {index} is beyond the {} defined cases",
        total_cases()
    );
}

fn case_name(index: usize) -> String {
    let (c, k) = locate(index);
    format!("#{index} {}[{k}]", c.name)
}

fn expectation(cat: &Category, result: u32) -> Result<(), String> {
    let ok = match cat.expect {
        Expect::Any => true,
        Expect::PlusZero => result == 0,
        Expect::Infinite => f32::from_bits(result).is_infinite(),
        Expect::DefaultNan => result == 0xFFC0_0000,
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "category {} promises {:?} but the result is {result:#010x}",
            cat.name, cat.expect
        ))
    }
}

fn run_bits(lifted: &Lifted, row: &[u8], x: &[u32; K], sums: &[u32; NSUMS]) -> u32 {
    let xf: Vec<f32> = x.iter().map(|b| f32::from_bits(*b)).collect();
    let sf: Vec<f32> = sums.iter().map(|b| f32::from_bits(*b)).collect();
    model::run(lifted, Inputs::new(row, &xf, &sf))
        .expect("model run")
        .result_bits()
}

/// Every case of every category; result bits = `model::run` over the re-lifted
/// checked object.
fn build_records() -> Vec<Record> {
    let lifted = &lifted_object().1;
    let mut out = Vec::with_capacity(total_cases());
    for (ci, cat) in CATEGORIES.iter().enumerate() {
        let mut rng = Rng::new(SEED ^ (ci as u64 + 1).wrapping_mul(GOLDEN));
        for k in 0..cat.count {
            let c = (cat.build)(&mut rng, k);
            let result = run_bits(lifted, &c.row, &c.x, &c.sums);
            let rec = Record {
                row: c.row,
                x: c.x,
                sums: c.sums,
                result,
            };
            let finite = Inputs::new(&rec.row, &rec.x_f32(), &rec.sums_f32()).finite_domain();
            assert_eq!(
                finite,
                cat.domain == Domain::Finite,
                "{}: domain mismatch",
                case_name(out.len())
            );
            if let Err(e) = expectation(cat, result) {
                panic!("{}: {e}", case_name(out.len()));
            }
            out.push(rec);
        }
    }
    out
}

// ------------------------------------------------------------- corpus tests

fn synthetic(count: u32, records: usize) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    b.extend_from_slice(&count.to_le_bytes());
    b.resize(FILE_HEADER + records * CASE_LEN, 0);
    b
}

#[test]
fn corpus_reader_accepts_a_well_formed_buffer() {
    let b = synthetic(2, 2);
    let recs = parse_corpus(&b).expect("two zero records");
    assert_eq!(recs.len(), 2);
    assert_eq!(serialize_corpus(&recs), b);
    assert_eq!(
        total_len(2, CASE_LEN),
        Some(FILE_HEADER + 2 * CASE_LEN),
        "layout"
    );
}

#[test]
fn corpus_reader_decodes_fields_at_the_r11_offsets() {
    let mut b = synthetic(1, 1);
    b[FILE_HEADER] = 0xAB; // row byte 0
    b[FILE_HEADER + 339] = 0xCD; // row byte 339
    b[FILE_HEADER + 340..FILE_HEADER + 344].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    b[FILE_HEADER + 2896..FILE_HEADER + 2900].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    b[FILE_HEADER + 2900..FILE_HEADER + 2904].copy_from_slice(&0x99AA_BBCCu32.to_le_bytes());
    b[FILE_HEADER + 2916..FILE_HEADER + 2920].copy_from_slice(&0x0102_0304u32.to_le_bytes());
    b[FILE_HEADER + 2920..FILE_HEADER + 2924].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let r = &parse_corpus(&b).unwrap()[0];
    assert_eq!((r.row[0], r.row[339]), (0xAB, 0xCD));
    assert_eq!((r.x[0], r.x[639]), (0x1122_3344, 0x5566_7788));
    assert_eq!((r.sums[0], r.sums[4]), (0x99AA_BBCC, 0x0102_0304));
    assert_eq!(r.result, 0xDEAD_BEEF);
}

#[test]
fn corpus_reader_rejects_bad_magic() {
    let mut b = synthetic(1, 1);
    b[7] = b'2';
    assert_eq!(parse_corpus(&b), Err(CorpusError::BadMagic));
    let mut b = synthetic(1, 1);
    b[0] = b'q';
    assert_eq!(parse_corpus(&b), Err(CorpusError::BadMagic));
}

#[test]
fn corpus_reader_rejects_zero_count() {
    assert_eq!(parse_corpus(&synthetic(0, 0)), Err(CorpusError::ZeroCount));
    // Zero count with data behind it is still a zero count.
    assert_eq!(parse_corpus(&synthetic(0, 1)), Err(CorpusError::ZeroCount));
}

#[test]
fn corpus_reader_rejects_count_and_length_overflow() {
    assert_eq!(total_len(u32::MAX, usize::MAX / 2), None);
    assert_eq!(total_len(2, usize::MAX), None);
    assert_eq!(total_len(1, usize::MAX - FILE_HEADER + 1), None);
    // A count that promises far more than the buffer holds is truncation, not
    // an allocation or a panic.
    let b = synthetic(u32::MAX, 1);
    assert!(matches!(
        parse_corpus(&b),
        Err(CorpusError::Truncated { .. } | CorpusError::Overflow)
    ));
}

#[test]
fn corpus_reader_rejects_truncation() {
    assert!(matches!(
        parse_corpus(&[]),
        Err(CorpusError::Truncated { .. })
    ));
    assert!(matches!(
        parse_corpus(&MAGIC[..5]),
        Err(CorpusError::Truncated { .. })
    ));
    let mut b = synthetic(1, 1);
    b.truncate(FILE_HEADER - 1);
    assert!(matches!(
        parse_corpus(&b),
        Err(CorpusError::Truncated { .. })
    ));
    let mut b = synthetic(2, 2);
    b.pop();
    assert_eq!(
        parse_corpus(&b),
        Err(CorpusError::Truncated {
            need: FILE_HEADER + 2 * CASE_LEN,
            have: FILE_HEADER + 2 * CASE_LEN - 1
        })
    );
    // Count says 3, two records present.
    let b = synthetic(3, 2);
    assert!(matches!(
        parse_corpus(&b),
        Err(CorpusError::Truncated { .. })
    ));
}

#[test]
fn corpus_reader_rejects_trailing_data() {
    let mut b = synthetic(1, 1);
    b.push(0);
    assert_eq!(parse_corpus(&b), Err(CorpusError::Trailing { extra: 1 }));
    // Count says 1, two records present.
    let b = synthetic(1, 2);
    assert_eq!(
        parse_corpus(&b),
        Err(CorpusError::Trailing { extra: CASE_LEN })
    );
}

#[test]
fn corpus_layout_constants_match_r11() {
    assert_eq!(CASE_LEN, 2924);
    assert_eq!((X_AT, SUMS_AT, RESULT_AT), (340, 2900, 2920));
    assert_eq!(total_cases(), CASE_COUNT as usize);
}

#[test]
fn committed_corpus_is_pinned() {
    let bytes = committed_bytes();
    assert_eq!(
        bytes.len(),
        FILE_HEADER + CASE_COUNT as usize * CASE_LEN,
        "corpus length"
    );
    assert_eq!(hex_sha256(bytes), CORPUS_SHA256, "corpus SHA-256");
    let recs = committed_records();
    assert_eq!(recs.len(), CASE_COUNT as usize);
    assert_eq!(serialize_corpus(recs), bytes, "round trip");
}

#[test]
fn committed_corpus_covers_every_category_and_the_section_4_domain() {
    let recs = committed_records();
    let mut finite = 0;
    let mut nonfinite = 0;
    for (i, r) in recs.iter().enumerate() {
        let (cat, _) = locate(i);
        let (xf, sf) = (r.x_f32(), r.sums_f32());
        let is_finite = Inputs::new(&r.row, &xf, &sf).finite_domain();
        assert_eq!(
            is_finite,
            cat.domain == Domain::Finite,
            "{}: domain",
            case_name(i)
        );
        if is_finite {
            finite += 1;
        } else {
            nonfinite += 1;
        }
    }
    eprintln!(
        "corpus: {} cases, {finite} finite, {nonfinite} non-finite, SHA-256 {}",
        recs.len(),
        hex_sha256(committed_bytes())
    );
    let want_nonfinite: usize = CATEGORIES
        .iter()
        .filter(|c| c.domain == Domain::NonFinite)
        .map(|c| c.count)
        .sum();
    assert_eq!(nonfinite, want_nonfinite);
    assert!(finite > 0 && nonfinite > 0);
}

/// Writes the corpus when `PM_X86_WRITE_VECTORS=1`; otherwise regenerates it in
/// memory and demands byte equality with the committed file and the pins.
#[test]
#[ignore = "generator: PM_X86_WRITE_VECTORS=1 rewrites the committed corpus; otherwise it checks reproducibility"]
fn generate_qt53_k640_vectors() {
    let bytes = serialize_corpus(&build_records());
    let sha = hex_sha256(&bytes);
    if std::env::var(WRITE_ENV).as_deref() == Ok("1") {
        std::fs::write(corpus_path(), &bytes).expect("write corpus");
        eprintln!(
            "wrote {}: {} cases, {} bytes, SHA-256 {sha}",
            corpus_path().display(),
            bytes.len().saturating_sub(FILE_HEADER) / CASE_LEN,
            bytes.len()
        );
        return;
    }
    assert_eq!(
        bytes.len(),
        FILE_HEADER + CASE_COUNT as usize * CASE_LEN,
        "case count"
    );
    assert_eq!(sha, CORPUS_SHA256, "regenerated corpus SHA-256");
    assert!(
        bytes == committed_bytes(),
        "regenerated corpus differs from the committed file"
    );
}

// ------------------------------------------------- object, archive, recipe

fn recipe() -> Recipe {
    qt53::k640().expect("k640")
}

#[test]
fn object_and_archive_are_deterministic_and_pinned() {
    let a = emit::qt53_object().expect("object");
    let b = emit::qt53_object().expect("object");
    let x = emit::qt53_archive().expect("archive");
    let y = emit::qt53_archive().expect("archive");
    eprintln!(
        "object SHA-256 {} ({} bytes), archive SHA-256 {} ({} bytes)",
        hex_sha256(&a),
        a.len(),
        hex_sha256(&x),
        x.len()
    );
    assert_eq!(a, b, "two object emissions");
    assert_eq!(x, y, "two archive emissions");
    assert_eq!(hex_sha256(&a), OBJECT_SHA256, "object SHA-256");
    assert_eq!(hex_sha256(&x), ARCHIVE_SHA256, "archive SHA-256");
    // The unchecked writer is deterministic on the same recipe.
    assert_eq!(emit::object(&recipe()).unwrap(), a);
}

fn be32(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .map(|s| u32::from_be_bytes(s.try_into().unwrap()))
        .ok_or_else(|| format!("short read at {at}"))
}

/// Parses a 60-byte member header at `at`, checking the fixed fields, and
/// returns `(name field trimmed, mode field trimmed, size)`.
fn ar_header(a: &[u8], at: usize) -> Result<(String, String, usize), String> {
    let h = a
        .get(at..at + 60)
        .ok_or_else(|| format!("no header at {at}"))?;
    if &h[58..60] != b"`\n" {
        return Err(format!("header at {at}: bad terminator"));
    }
    if &h[16..28] != b"0           " || &h[28..34] != b"0     " || &h[34..40] != b"0     " {
        return Err(format!("header at {at}: ambient date/uid/gid"));
    }
    let field = |r: std::ops::Range<usize>| String::from_utf8_lossy(&h[r]).trim_end().to_string();
    let size = field(48..58);
    if size.is_empty() || !size.bytes().all(|c| c.is_ascii_digit()) {
        return Err(format!("header at {at}: size field {size:?}"));
    }
    let size: usize = size
        .parse()
        .map_err(|_| "size does not parse".to_string())?;
    Ok((field(0..16), field(40..48), size))
}

/// Independent structural checker for the R8 archive. Parses the bytes by
/// hand and again through `object::read::archive`; both must agree with the
/// layout rules.
fn check_archive(a: &[u8], obj: &[u8]) -> Result<(), String> {
    if a.get(..8) != Some(b"!<arch>\n".as_slice()) {
        return Err("bad magic".into());
    }
    let (name, mode, index_len) = ar_header(a, 8)?;
    if name != "/" || mode != "0" {
        return Err(format!(
            "first member is {name:?} mode {mode:?}, not the index"
        ));
    }
    let payload = a.get(68..68 + index_len).ok_or("index payload truncated")?;
    if be32(payload, 0)? != 1 {
        return Err("index symbol count is not 1".into());
    }
    let off = be32(payload, 4)? as usize;
    let mut want_name = SYMBOL.as_bytes().to_vec();
    want_name.push(0);
    if payload.get(8..) != Some(want_name.as_slice()) {
        return Err("index symbol name is not the leaf symbol, NUL-terminated".into());
    }
    let pad = index_len % 2;
    if pad == 1 && a.get(68 + index_len) != Some(&b'\n') {
        return Err("index padding is not LF".into());
    }
    let want_off = 8 + 60 + index_len + pad;
    if off != want_off {
        return Err(format!("index offset {off} != member header at {want_off}"));
    }
    let (mname, mmode, msize) = ar_header(a, off)?;
    if mname != "qt53.o/" || mmode != "100644" {
        return Err(format!("object member header {mname:?} mode {mmode:?}"));
    }
    let data = a
        .get(off + 60..off + 60 + msize)
        .ok_or("object member truncated")?;
    if data != obj {
        return Err("object member differs from the object".into());
    }
    let tail = msize % 2;
    if a.len() != off + 60 + msize + tail {
        return Err("trailing or missing bytes after the object member".into());
    }
    if tail == 1 && a.last() != Some(&b'\n') {
        return Err("object padding is not LF".into());
    }
    // Same facts through the object crate's GNU archive reader.
    let ar = ArchiveFile::parse(a).map_err(|e| format!("object::read: {e}"))?;
    if ar.kind() != object::read::archive::ArchiveKind::Gnu {
        return Err(format!("archive kind {:?}", ar.kind()));
    }
    let mut syms = ar
        .symbols()
        .map_err(|e| format!("object::read symbols: {e}"))?
        .ok_or("no symbol index")?;
    let sym = syms
        .next()
        .ok_or("empty symbol index")?
        .map_err(|e| format!("{e}"))?;
    if syms.next().is_some() {
        return Err("more than one indexed symbol".into());
    }
    if sym.name() != SYMBOL.as_bytes() {
        return Err("indexed symbol name".into());
    }
    if sym.offset().0 != off as u64 {
        return Err("indexed member offset".into());
    }
    let m = ar
        .member(sym.offset())
        .map_err(|e| format!("member at indexed offset: {e}"))?;
    let mname = String::from_utf8_lossy(m.name())
        .trim_end_matches('/')
        .to_string();
    if mname != "qt53.o" {
        return Err(format!("indexed member is {mname:?}"));
    }
    if m.data(a).map_err(|e| format!("{e}"))? != obj {
        return Err("indexed member data differs".into());
    }
    let members: Vec<_> = ar.members().collect();
    if members.len() != 1 {
        return Err(format!("{} members, expected 1", members.len()));
    }
    Ok(())
}

#[test]
fn archive_parses_with_the_object_reader_and_the_structural_checker() {
    let obj = emit::qt53_object().unwrap();
    let ar = emit::qt53_archive().unwrap();
    check_archive(&ar, &obj).expect("archive is well formed");
    assert_eq!(&ar[..8], &[0x21, 0x3c, 0x61, 0x72, 0x63, 0x68, 0x3e, 0x0a]);
    // 8 + 60 + (8 + 22 + 1 = 31) + 1 pad.
    assert_eq!(be32(&ar, 72).unwrap(), 8 + 60 + 31 + 1);
    // Exactly one member named qt53.o holding the object.
    let parsed = ArchiveFile::parse(ar.as_slice()).unwrap();
    let members: Vec<_> = parsed.members().collect::<Result<_, _>>().unwrap();
    assert_eq!(members.len(), 1);
    assert_eq!(
        members[0]
            .name()
            .strip_suffix(b"/")
            .unwrap_or(members[0].name()),
        b"qt53.o"
    );
    assert_eq!(members[0].data(ar.as_slice()).unwrap(), obj.as_slice());
}

#[test]
fn archive_checker_rejects_damaged_and_missing_indexes_and_wrong_offsets() {
    let obj = emit::qt53_object().unwrap();
    let good = emit::qt53_archive().unwrap();
    let index_len = 31usize;
    let idx = 68usize; // payload start
    let member = 8 + 60 + index_len + 1;

    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut mutate = |name: &'static str, f: &dyn Fn(&mut Vec<u8>)| {
        let mut v = good.clone();
        f(&mut v);
        assert_ne!(v, good, "{name}: mutation changed nothing");
        cases.push((name, v));
    };
    // Missing index: magic followed directly by the object member.
    mutate("missing index", &|v| {
        v.drain(8..member);
    });
    mutate("count 0", &|v| v[idx + 3] = 0);
    mutate("count 2", &|v| v[idx + 3] = 2);
    mutate("symbol byte flipped", &|v| v[idx + 8] ^= 1);
    mutate("symbol NUL dropped", &|v| v[idx + index_len - 1] = b'x');
    mutate("symbol renamed longer", &|v| {
        v.insert(idx + index_len - 1, b'z');
    });
    mutate("offset + 1", &|v| v[idx + 7] += 1);
    mutate("offset at index header", &|v| {
        v[idx + 4..idx + 8].copy_from_slice(&8u32.to_be_bytes())
    });
    mutate("offset at member data", &|v| {
        v[idx + 4..idx + 8].copy_from_slice(&(member as u32 + 60).to_be_bytes())
    });
    mutate("offset 0", &|v| {
        v[idx + 4..idx + 8].copy_from_slice(&0u32.to_be_bytes())
    });
    mutate("offset past the end", &|v| {
        v[idx + 4..idx + 8].copy_from_slice(&u32::MAX.to_be_bytes())
    });
    mutate("index name //", &|v| v[9] = b'/');
    mutate("index size off by one digit", &|v| v[8 + 48 + 1] = b'0');
    mutate("member name", &|v| v[member + 1] = b'p');
    mutate("member size", &|v| v[member + 48 + 8] = b'0');
    mutate("truncated", &|v| {
        v.pop();
    });
    mutate("trailing byte", &|v| v.push(b'\n'));
    mutate("object byte flipped", &|v| v[member + 60 + 100] ^= 1);
    mutate("magic", &|v| v[7] = b'!');

    for (name, bad) in &cases {
        let verdict = check_archive(bad, &obj);
        assert!(
            verdict.is_err(),
            "{name}: checker accepted a damaged archive"
        );
        eprintln!("archive mutant {name:?}: {}", verdict.unwrap_err());
    }
}

#[test]
fn object_has_the_documented_elf_properties() {
    let obj = emit::qt53_object().unwrap();
    // Header, by hand.
    assert_eq!(&obj[..4], b"\x7fELF");
    assert_eq!(obj[4], 2, "ELFCLASS64");
    assert_eq!(obj[5], 1, "little endian");
    assert_eq!(u16::from_le_bytes([obj[16], obj[17]]), elf::ET_REL);
    assert_eq!(u16::from_le_bytes([obj[18], obj[19]]), elf::EM_X86_64);

    let file = object::File::parse(obj.as_slice()).expect("parse");
    assert_eq!(file.format(), BinaryFormat::Elf);
    assert_eq!(file.architecture(), Architecture::X86_64);
    assert_eq!(file.endianness(), Endianness::Little);
    assert!(file.is_64());
    assert_eq!(file.kind(), ObjectKind::Relocatable);

    let text_name = format!(".text.{SYMBOL}");
    let text = file.section_by_name(&text_name).expect("text section");
    let ro = file.section_by_name(".rodata.pm_qt53").expect("constants");
    let note = file.section_by_name(".note.GNU-stack").expect("note");
    let flags = |s: &object::read::Section| match s.flags() {
        SectionFlags::Elf { sh_flags } => sh_flags,
        other => panic!("non-ELF section flags {other:?}"),
    };
    let (w, a, x) = (
        u64::from(elf::SHF_WRITE),
        u64::from(elf::SHF_ALLOC),
        u64::from(elf::SHF_EXECINSTR),
    );
    let tf = flags(&text);
    assert!(
        tf & a != 0 && tf & x != 0 && tf & w == 0,
        "text flags {tf:#x}"
    );
    let rf = flags(&ro);
    assert!(
        rf & a != 0 && rf & x == 0 && rf & w == 0,
        "rodata flags {rf:#x}"
    );
    let nf = flags(&note);
    assert!(nf & x == 0 && nf & a == 0, "note flags {nf:#x}");
    assert_eq!(note.size(), 0);
    // No writable section at all; only the text section is executable.
    for s in file.sections() {
        let f = flags(&s);
        assert_eq!(f & w, 0, "writable section {:?}", s.name());
        if s.index() != text.index() {
            assert_eq!(f & x, 0, "executable section {:?}", s.name());
        }
    }

    // Symbols.
    let facts = verify(&obj);
    let mut globals = Vec::new();
    let mut locals = Vec::new();
    for s in file.symbols() {
        assert!(!s.is_undefined(), "undefined symbol {:?}", s.name());
        if matches!(s.kind(), SymbolKind::Section | SymbolKind::File) {
            continue;
        }
        if s.is_global() {
            globals.push(s);
        } else {
            locals.push(s);
        }
    }
    assert_eq!(globals.len(), 1, "one global symbol");
    let f = &globals[0];
    assert_eq!(f.name(), Ok(SYMBOL));
    assert_eq!(f.section(), SymbolSection::Section(text.index()));
    assert_eq!(f.address(), 0);
    assert_eq!(f.size(), text.size());
    assert_eq!(f.size(), facts.code_bytes());
    let SymbolFlags::Elf { st_info, st_other } = f.flags() else {
        panic!("non-ELF symbol flags")
    };
    assert_eq!(st_info & 0xf, elf::STT_FUNC);
    assert_eq!(st_info >> 4, elf::STB_GLOBAL);
    assert_eq!(st_other & 3, elf::STV_HIDDEN, "hidden visibility");

    assert_eq!(locals.len(), 2, "two local constant symbols");
    let ro_data = ro.data().unwrap();
    let r = recipe();
    for sym in &locals {
        let name = sym.name().unwrap();
        let c = r
            .constants()
            .iter()
            .find(|c| c.name() == name)
            .unwrap_or_else(|| panic!("unexpected local symbol {name:?}"));
        assert!(sym.is_local());
        assert_eq!(sym.section(), SymbolSection::Section(ro.index()));
        assert_eq!(sym.size(), c.bytes().len() as u64);
        let SymbolFlags::Elf { st_info, .. } = sym.flags() else {
            panic!("non-ELF symbol flags")
        };
        assert_eq!(st_info & 0xf, elf::STT_OBJECT);
        assert_eq!(sym.address() % c.align(), 0, "{} alignment", c.name());
        let at = sym.address() as usize;
        assert_eq!(
            &ro_data[at..at + c.bytes().len()],
            c.bytes(),
            "{}",
            c.name()
        );
    }
    assert_eq!(ro.align(), 64);
    assert_eq!(text.align(), 16);

    // Relocations: only in text, two of them, each a local PC32 with addend -4
    // to a constant, at the disp32 field of its instruction.
    for s in file.sections() {
        if s.index() != text.index() {
            assert_eq!(s.relocations().count(), 0, "relocations in {:?}", s.name());
        }
    }
    let relocs: Vec<_> = text.relocations().collect();
    assert_eq!(relocs.len(), 2);
    let lifted = &lifted_object().1;
    for (n, (off, r)) in relocs.iter().enumerate() {
        assert_eq!(
            r.flags(),
            RelocationFlags::Elf {
                r_type: elf::R_X86_64_PC32
            }
        );
        assert_eq!(r.addend(), -4);
        let RelocationTarget::Symbol(si) = r.target() else {
            panic!("relocation {n} target is not a symbol")
        };
        let target = file.symbol_by_index(si).unwrap();
        assert!(target.is_local() && !target.is_undefined());
        assert_eq!(target.section(), SymbolSection::Section(ro.index()));
        assert_eq!(target.name(), Ok(recipe().constants()[n].name()));
        assert_eq!(*off, lifted.fixups()[n].offset());
        assert_eq!(lifted.fixups()[n].kind(), RelocKind::Pc32);
    }
}

fn verify(obj: &[u8]) -> LeafFacts {
    let lifted = lift::checked(obj, Selector::Symbol(SYMBOL)).expect("lift");
    effects::verify_leaf(&lifted, Abi::qt53_k640()).expect("verify_leaf")
}

#[test]
fn relift_equals_the_recipe_and_the_leaf_facts_hold() {
    let (obj, lifted) = lifted_object();
    let r = recipe();
    let [f] = lifted.functions() else {
        panic!("one function expected")
    };
    assert_eq!(f.symbol(), SYMBOL);
    assert_eq!(f.start(), 0);
    let got: Vec<Inst> = f.insts().iter().map(|i| *i.inst()).collect();
    assert_eq!(got, r.insts(), "re-lifted instructions equal the recipe");
    assert_eq!(got.len(), 230);
    // Fixups: one per RIP operand, attached to the recipe's instructions.
    assert_eq!(lifted.fixups().len(), r.fixups().len());
    for (rf, (k, fx)) in r.fixups().iter().zip(lifted.fixups().iter().enumerate()) {
        let li = &f.insts()[rf.inst()];
        assert_eq!(li.fixup(), Some(k));
        assert_eq!(fx.offset(), li.next_pc() - 4, "disp32 is the last field");
        assert_eq!(fx.kind(), RelocKind::Pc32);
        assert_eq!(fx.addend(), -4);
        assert_eq!(fx.symbol(), r.constants()[rf.constant()].name());
    }
    // Constants in the lifted data section equal the recipe's.
    let [data] = lifted.data() else {
        panic!("one constants section expected")
    };
    assert_eq!(&data.bytes()[..64], r.constants()[0].bytes());
    assert_eq!(&data.bytes()[64..68], r.constants()[1].bytes());

    let facts = verify(obj);
    assert_eq!(facts.fma_count(), 40, "all 40 dot FMAs");
    assert_eq!(facts.form_count(FormId::Vfmadd231psZZm), 40);
    assert_eq!(facts.form_count(FormId::VpmultishiftqbZZmb), 40);
    assert_eq!(facts.spill_bytes(), 0, "no spills");
    assert_eq!(facts.inst_count(), 230);
    assert_eq!(facts.arg_interval(0), Some((0, 339)), "row bytes");
    assert_eq!(facts.arg_interval(1), Some((0, 2559)), "x bytes");
    assert_eq!(facts.arg_interval(2), Some((0, 19)), "sums bytes");
    assert_eq!(
        facts.features(),
        Features::AVX
            .union(Features::F16C)
            .union(Features::AVX512F)
            .union(Features::AVX512VBMI)
    );
}

// ------------------------------------------------------------- mutants

fn insts_of(r: &Recipe, id: FormId) -> Vec<usize> {
    r.insts()
        .iter()
        .enumerate()
        .filter(|(_, i)| i.id() == id)
        .map(|(n, _)| n)
        .collect()
}

fn rebuilt(insts: Vec<Inst>, fixups: Option<Vec<RecipeFixup>>) -> Result<Recipe, Error> {
    let b = recipe();
    Recipe::new(
        b.symbol(),
        insts,
        b.constants().to_vec(),
        fixups.unwrap_or_else(|| b.fixups().to_vec()),
    )
}

fn edited(inst: &Inst, f: impl FnOnce(&mut [Option<Operand>; 4])) -> Inst {
    let mut a = *inst.args();
    f(&mut a);
    table::canonical(inst.id(), a).expect("mutated instruction is encodable")
}

fn with_disp(inst: &Inst, disp: i32) -> Inst {
    edited(inst, |a| {
        for o in a.iter_mut() {
            if let Some(Operand::Mem(m)) = o {
                *m = Mem::new(m.base(), m.index(), m.scale(), disp, m.bytes()).unwrap();
            }
        }
    })
}

fn mem_disp(inst: &Inst) -> i32 {
    inst.args()
        .iter()
        .find_map(|a| match a {
            Some(Operand::Mem(m)) => Some(m.disp()),
            _ => None,
        })
        .expect("memory operand")
}

fn reg(op: Result<Reg, Error>) -> Option<Operand> {
    Some(Operand::Reg(op.unwrap()))
}

/// Emit `r` and expect: re-lift succeeds, `verify_leaf` fails at `Stage::Abi`.
fn assert_abi_reject(name: &str, r: &Recipe) {
    let obj = emit::object(r).unwrap_or_else(|e| panic!("{name}: emit failed: {e}"));
    let lifted = lift::checked(&obj, Selector::Symbol(SYMBOL))
        .unwrap_or_else(|e| panic!("{name}: the mutant must still lift: {e}"));
    let e = effects::verify_leaf(&lifted, Abi::qt53_k640())
        .err()
        .unwrap_or_else(|| panic!("{name}: verify_leaf accepted the mutant"));
    assert_eq!(e.stage, Stage::Abi, "{name}: {e}");
    eprintln!("abi mutant {name:?}: {e}");
}

#[test]
fn abi_illegal_register_is_rejected() {
    let r = recipe();
    let and = insts_of(&r, FormId::VpanddZZZ)[0];
    let mut v = r.insts().to_vec();
    v[and] = edited(&v[and], |a| a[1] = reg(Reg::z(16)));
    assert_abi_reject("zmm16 source", &rebuilt(v, None).unwrap());

    let mut v = r.insts().to_vec();
    let and = insts_of(&r, FormId::VpanddZZZ)[0];
    v[and] = edited(&v[and], |a| a[0] = reg(Reg::z(31)));
    assert_abi_reject("zmm31 destination", &rebuilt(v, None).unwrap());

    // Read of a register nothing wrote.
    let fma = insts_of(&r, FormId::Vfmadd231psZZm)[0];
    let mut v = r.insts().to_vec();
    v[fma] = edited(&v[fma], |a| a[1] = reg(Reg::z(13)));
    assert_abi_reject("undefined zmm13 read", &rebuilt(v, None).unwrap());
}

#[test]
fn abi_clobbers_are_rejected() {
    let r = recipe();
    let zero16 = table::canonical(
        FormId::VpxordZZZ,
        [reg(Reg::z(16)), reg(Reg::z(16)), reg(Reg::z(16)), None],
    )
    .unwrap();
    // After both RIP loads so the recipe fixup indices stay valid.
    let mut v = r.insts().to_vec();
    v.insert(2, zero16);
    assert_abi_reject("zmm16 clobber", &rebuilt(v, None).unwrap());

    let zup = insts_of(&r, FormId::Vzeroupper)[0];
    let mut v = r.insts().to_vec();
    v.remove(zup);
    assert_abi_reject("vzeroupper dropped", &rebuilt(v, None).unwrap());

    // The accumulator is never zeroed: xmm0 is read undefined.
    let zero0 = r
        .insts()
        .iter()
        .position(|i| i.id() == FormId::VpxordZZZ && i.args()[0] == reg(Reg::z(0)))
        .unwrap();
    let mut v = r.insts().to_vec();
    v.remove(zero0);
    assert_abi_reject("accumulator never zeroed", &rebuilt(v, None).unwrap());
}

#[test]
fn recipe_rejects_a_missing_or_extra_ret() {
    let r = recipe();
    let ret = table::canonical(FormId::Ret, [None; 4]).unwrap();
    let mut no_ret = r.insts().to_vec();
    no_ret.pop();
    assert!(rebuilt(no_ret, None).is_err(), "no ret");

    let mut early = r.insts().to_vec();
    let zup = insts_of(&r, FormId::Vzeroupper)[0];
    early.insert(zup, ret);
    assert!(rebuilt(early, None).is_err(), "ret before vzeroupper");

    let mut twice = r.insts().to_vec();
    twice.push(ret);
    assert!(rebuilt(twice, None).is_err(), "two final rets");

    let mut swapped = r.insts().to_vec();
    let n = swapped.len();
    swapped[n - 1] = table::canonical(FormId::Vzeroupper, [None; 4]).unwrap();
    assert!(rebuilt(swapped, None).is_err(), "ret replaced");
}

#[test]
fn abi_bad_fixups_are_rejected() {
    let r = recipe();
    // Both loads aimed at the 4-byte mask: the 64-byte load runs off its end.
    let both_mask = vec![RecipeFixup::new(0, 1), RecipeFixup::new(1, 1)];
    assert_abi_reject(
        "64-byte load at the mask constant",
        &rebuilt(r.insts().to_vec(), Some(both_mask)).unwrap(),
    );
    // Fixups swapped between the two loads.
    let swapped = vec![RecipeFixup::new(0, 1), RecipeFixup::new(1, 0)];
    assert_abi_reject(
        "fixups exchanged",
        &rebuilt(r.insts().to_vec(), Some(swapped)).unwrap(),
    );
    // A fixup on an instruction without a RIP operand cannot even be a recipe.
    let wrong_inst = vec![RecipeFixup::new(0, 0), RecipeFixup::new(2, 1)];
    assert!(rebuilt(r.insts().to_vec(), Some(wrong_inst)).is_err());
    let extra = vec![
        RecipeFixup::new(0, 0),
        RecipeFixup::new(1, 1),
        RecipeFixup::new(1, 0),
    ];
    assert!(rebuilt(r.insts().to_vec(), Some(extra)).is_err());
    let missing = vec![RecipeFixup::new(0, 0)];
    assert!(rebuilt(r.insts().to_vec(), Some(missing)).is_err());
}

/// Rewrites the `r_addend` of the relocation at `field` in the emitted bytes.
fn patch_addend(obj: &[u8], field: u64, delta: i64) -> Vec<u8> {
    let file = object::File::parse(obj).unwrap();
    let rela = file
        .sections()
        .find(|s| s.name().is_ok_and(|n| n.starts_with(".rela")))
        .expect("a relocation section");
    let (start, len) = rela.file_range().expect("file range");
    let (start, len) = (start as usize, len as usize);
    assert_eq!(len % 24, 0);
    let mut out = obj.to_vec();
    let mut patched = 0;
    for e in (start..start + len).step_by(24) {
        let r_offset = u64::from_le_bytes(obj[e..e + 8].try_into().unwrap());
        if r_offset == field {
            let at = e + 16;
            let old = i64::from_le_bytes(obj[at..at + 8].try_into().unwrap());
            out[at..at + 8].copy_from_slice(&(old + delta).to_le_bytes());
            patched += 1;
        }
    }
    assert_eq!(patched, 1, "exactly one relocation at {field}");
    out
}

fn field_of_fixup(n: usize) -> u64 {
    lifted_object().1.fixups()[n].offset()
}

#[test]
fn abi_patched_relocation_addends_are_rejected() {
    let obj = lifted_object().0.clone();
    // Control: patching by zero changes nothing.
    assert_eq!(patch_addend(&obj, field_of_fixup(0), 0), obj);
    for (name, n, delta) in [
        ("ctrl load shifted past its constant", 0usize, 64i64),
        ("mask load shifted past its constant", 1, 4),
        ("ctrl load shifted before the section", 0, -4),
    ] {
        let bad = patch_addend(&obj, field_of_fixup(n), delta);
        assert_ne!(bad, obj);
        let verdict = lift::checked(&bad, Selector::Symbol(SYMBOL))
            .and_then(|l| effects::verify_leaf(&l, Abi::qt53_k640()));
        let e = verdict
            .err()
            .unwrap_or_else(|| panic!("{name}: the patched object was accepted"));
        assert!(
            matches!(e.stage, Stage::Abi | Stage::Elf),
            "{name}: unexpected stage: {e}"
        );
        eprintln!("addend mutant {name:?}: {e}");
    }
}

#[test]
fn abi_bad_offsets_are_rejected() {
    let r = recipe();
    let fmas = insts_of(&r, FormId::Vfmadd231psZZm);
    let last = *fmas.last().unwrap();
    assert_eq!(mem_disp(&r.insts()[last]), 2496);
    let mut v = r.insts().to_vec();
    v[last] = with_disp(&v[last], 2560);
    assert_abi_reject("last FMA at [rsi + 2560]", &rebuilt(v, None).unwrap());

    let mut v = r.insts().to_vec();
    v[last] = with_disp(&v[last], 2497);
    assert_abi_reject("last FMA one byte over", &rebuilt(v, None).unwrap());

    let mut v = r.insts().to_vec();
    v[fmas[0]] = with_disp(&v[fmas[0]], -64);
    assert_abi_reject("FMA at [rsi - 64]", &rebuilt(v, None).unwrap());

    let hdrs = insts_of(&r, FormId::Vcvtph2psXm);
    assert_eq!(mem_disp(&r.insts()[hdrs[4]]), 272);
    let mut v = r.insts().to_vec();
    v[hdrs[4]] = with_disp(&v[hdrs[4]], 336);
    assert_abi_reject("last header read past 340", &rebuilt(v, None).unwrap());

    let ms = insts_of(&r, FormId::VpmultishiftqbZZmb);
    let last_ms = *ms.last().unwrap();
    assert_eq!(mem_disp(&r.insts()[last_ms]), 332);
    let mut v = r.insts().to_vec();
    v[last_ms] = with_disp(&v[last_ms], 333);
    assert_abi_reject("last multishift past 340", &rebuilt(v, None).unwrap());

    let sums = insts_of(&r, FormId::VmulssXXm);
    assert_eq!(mem_disp(&r.insts()[sums[4]]), 16);
    let mut v = r.insts().to_vec();
    v[sums[4]] = with_disp(&v[sums[4]], 20);
    assert_abi_reject("fifth sum past 20 bytes", &rebuilt(v, None).unwrap());
}

/// The mutant passes `verify_leaf` (ABI-valid) but `model::run` disagrees with
/// the §3 scalar law on at least one finite committed case.
fn assert_value_mutant_obj(name: &str, obj: &[u8]) {
    let lifted = lift::checked(obj, Selector::Symbol(SYMBOL))
        .unwrap_or_else(|e| panic!("{name}: lift: {e}"));
    effects::verify_leaf(&lifted, Abi::qt53_k640())
        .unwrap_or_else(|e| panic!("{name}: verify_leaf must accept a value mutant: {e}"));
    let (mut finite, mut differing) = (0, 0);
    for rec in committed_records() {
        let (xf, sf) = (rec.x_f32(), rec.sums_f32());
        let inputs = Inputs::new(&rec.row, &xf, &sf);
        if !inputs.finite_domain() {
            continue;
        }
        finite += 1;
        let want = model::scalar(&rec.row, &xf, &sf).unwrap();
        let got = model::run(&lifted, inputs)
            .unwrap_or_else(|e| panic!("{name}: run: {e}"))
            .result_bits();
        if got != want {
            differing += 1;
        }
    }
    assert!(
        differing > 0,
        "{name}: no finite corpus case distinguishes the mutant from the scalar law"
    );
    eprintln!("value mutant {name:?}: differs on {differing}/{finite} finite cases");
}

fn assert_value_mutant(name: &str, r: &Recipe) {
    let obj = emit::object(r).unwrap_or_else(|e| panic!("{name}: emit: {e}"));
    assert_value_mutant_obj(name, &obj);
}

#[test]
fn value_mutant_wrong_lane_is_caught() {
    let r = recipe();
    let fma = insts_of(&r, FormId::Vfmadd231psZZm)[0];
    assert_eq!(mem_disp(&r.insts()[fma]), 0);
    let mut v = r.insts().to_vec();
    v[fma] = with_disp(&v[fma], 64);
    assert_value_mutant(
        "FMA activation shifted by 64 bytes",
        &rebuilt(v, None).unwrap(),
    );

    // The multishift row operand one qword over.
    let ms = insts_of(&r, FormId::VpmultishiftqbZZmb)[0];
    let d = mem_disp(&r.insts()[ms]);
    let mut v = r.insts().to_vec();
    v[ms] = with_disp(&v[ms], d + 8);
    assert_value_mutant(
        "multishift row qword shifted by 8",
        &rebuilt(v, None).unwrap(),
    );
}

#[test]
fn value_mutant_wrong_fma_accumulator_is_caught() {
    let r = recipe();
    let mut v = r.insts().to_vec();
    for (k, &n) in insts_of(&r, FormId::Vfmadd231psZZm).iter().enumerate() {
        match k % 5 {
            0 => v[n] = edited(&v[n], |a| a[0] = reg(Reg::z(2))),
            1 => v[n] = edited(&v[n], |a| a[0] = reg(Reg::z(1))),
            _ => {}
        }
    }
    assert_value_mutant(
        "groups 0 and 1 swap accumulators",
        &rebuilt(v, None).unwrap(),
    );
}

#[test]
fn value_mutant_wrong_affine_is_caught() {
    let r = recipe();
    let mut v = r.insts().to_vec();
    for &n in &insts_of(&r, FormId::Vcvtph2psXm) {
        v[n] = edited(&v[n], |a| a[0] = reg(Reg::x(11)));
    }
    for &n in &insts_of(&r, FormId::VmovshdupXX) {
        v[n] = edited(&v[n], |a| {
            a[0] = reg(Reg::x(10));
            a[1] = reg(Reg::x(11));
        });
    }
    assert_value_mutant(
        "scale and zero swapped (xmm10/xmm11)",
        &rebuilt(v, None).unwrap(),
    );
}

#[test]
fn value_mutant_wrong_reduction_is_caught() {
    let r = recipe();
    // Groups reduced and accumulated in the order 4, 3, 2, 1, 0.
    let starts = insts_of(&r, FormId::Vextractf64x4YZi);
    assert_eq!(starts.len(), 5);
    for w in starts.windows(2) {
        assert_eq!(w[1] - w[0], 12, "twelve instructions per group");
    }
    let zup = insts_of(&r, FormId::Vzeroupper)[0];
    assert_eq!(zup, starts[4] + 12);
    let mut v: Vec<Inst> = r.insts()[..starts[0]].to_vec();
    for g in (0..5).rev() {
        v.extend_from_slice(&r.insts()[starts[g]..starts[g] + 12]);
    }
    v.extend_from_slice(&r.insts()[zup..]);
    assert_value_mutant(
        "group accumulation order reversed",
        &rebuilt(v, None).unwrap(),
    );

    // The wrong 256-bit half is folded.
    let mut v = r.insts().to_vec();
    for &n in &starts {
        v[n] = edited(&v[n], |a| a[2] = Some(Operand::Imm(0)));
    }
    assert_value_mutant(
        "low half folded instead of high",
        &rebuilt(v, None).unwrap(),
    );
}

#[test]
fn value_mutant_wrong_constant_is_caught() {
    let r = recipe();
    // The mask load reads the control constant's first dword (zero).
    let fx = vec![RecipeFixup::new(0, 0), RecipeFixup::new(1, 0)];
    assert_value_mutant(
        "mask load aimed at the control constant",
        &rebuilt(r.insts().to_vec(), Some(fx)).unwrap(),
    );
    // Same through patched relocation bytes: the mask load moves to the last
    // dword of the control constant (0x3c, not 0x0f).
    let obj = lifted_object().0.clone();
    let bad = patch_addend(&obj, field_of_fixup(1), -4);
    assert_value_mutant_obj("mask relocation addend patched by -4", &bad);
}

// ------------------------------------------------------------ corpus replay

/// Same class: NaN with NaN, infinity with identical sign, otherwise identical
/// bits.
fn same_class(a: u32, b: u32) -> bool {
    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
    if fa.is_nan() || fb.is_nan() {
        fa.is_nan() && fb.is_nan()
    } else {
        // Infinities of the same sign and all other classes: identical bits.
        a == b
    }
}

/// §3 law on the trace of one run: the n-th FMA reads `x[128g+16j..]`, the
/// n-th multishift reads `row+68g+4+8j`, plus the header, sums and constant
/// reads.
fn check_trace_law(name: &str, t: &Trace) {
    let reads: &[Read] = t.reads();
    let at_pc = |pc: u64| -> Vec<&Read> { reads.iter().filter(|r| r.pc() == pc).collect() };
    let (mut fma, mut ms, mut hdr, mut sum, mut consts) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for st in t.steps() {
        let rs = at_pc(st.pc());
        match st.form() {
            FormId::Vfmadd231psZZm => {
                let (j, g) = (fma / 5, fma % 5);
                assert_eq!(rs.len(), 1, "{name}: FMA {fma} reads");
                let want = 4 * (128 * g + 16 * j) as u64;
                assert_eq!(
                    (rs[0].region(), rs[0].offset(), rs[0].width()),
                    (Region::X, want, 64),
                    "{name}: FMA {fma} (g={g}, j={j}) activation read"
                );
                fma += 1;
            }
            FormId::VpmultishiftqbZZmb => {
                let (j, g) = (ms / 5, ms % 5);
                assert_eq!(rs.len(), 1, "{name}: multishift {ms} reads");
                let want = (68 * g + 4 + 8 * j) as u64;
                assert_eq!(
                    (rs[0].region(), rs[0].offset(), rs[0].width()),
                    (Region::Row, want, 8),
                    "{name}: multishift {ms} (g={g}, j={j}) row read"
                );
                ms += 1;
            }
            FormId::Vcvtph2psXm => {
                assert_eq!(rs.len(), 1);
                assert_eq!(
                    (rs[0].region(), rs[0].offset(), rs[0].width()),
                    (Region::Row, (68 * hdr) as u64, 8),
                    "{name}: header {hdr}"
                );
                hdr += 1;
            }
            FormId::VmulssXXm => {
                assert_eq!(rs.len(), 1);
                assert_eq!(
                    (rs[0].region(), rs[0].offset(), rs[0].width()),
                    (Region::Sums, (4 * sum) as u64, 4),
                    "{name}: sum {sum}"
                );
                sum += 1;
            }
            FormId::Vmovdqu64Zm | FormId::VpbroadcastdZm => {
                assert_eq!(rs.len(), 1);
                assert!(matches!(rs[0].region(), Region::Const(_)), "{name}");
                consts += 1;
            }
            other => assert!(rs.is_empty(), "{name}: {other:?} must not read memory"),
        }
    }
    assert_eq!((fma, ms, hdr, sum, consts), (40, 40, 5, 5, 2), "{name}");
    assert_eq!(reads.len(), 92, "{name}: total checked reads");
}

#[test]
fn corpus_replay_model_equals_scalar_equals_stored() {
    let lifted = &lifted_object().1;
    let records = committed_records();
    assert_eq!(records.len(), CASE_COUNT as usize);
    let (mut finite, mut nonfinite) = (0, 0);
    for (i, rec) in records.iter().enumerate() {
        let name = case_name(i);
        let (cat, _) = locate(i);
        let (xf, sf) = (rec.x_f32(), rec.sums_f32());
        let inputs = Inputs::new(&rec.row, &xf, &sf);
        let is_finite = inputs.finite_domain();
        assert_eq!(is_finite, cat.domain == Domain::Finite, "{name}: domain");
        let trace = model::run(lifted, inputs).unwrap_or_else(|e| panic!("{name}: run: {e}"));
        let scalar = model::scalar(&rec.row, &xf, &sf).unwrap_or_else(|e| panic!("{name}: {e}"));
        let run = trace.result_bits();
        if let Err(e) = expectation(cat, rec.result) {
            panic!("{name}: {e}");
        }
        if is_finite {
            finite += 1;
            assert_eq!(run, scalar, "{name}: model::run vs model::scalar bits");
            assert_eq!(run, rec.result, "{name}: model::run vs stored bits");
        } else {
            nonfinite += 1;
            assert!(
                same_class(run, scalar) && same_class(rec.result, scalar),
                "{name}: result class differs: run {run:#010x} scalar {scalar:#010x} stored {:#010x}",
                rec.result
            );
            assert_eq!(run, rec.result, "{name}: stored bits are the model's");
            eprintln!(
                "non-finite {name}: run {run:#010x} scalar {scalar:#010x} stored {:#010x}",
                rec.result
            );
        }
        check_trace_law(&name, &trace);
    }
    eprintln!("replayed {finite} finite and {nonfinite} non-finite cases");
    assert!(finite > 0 && nonfinite > 0);
}

#[test]
fn corpus_stored_results_are_stable_under_a_fresh_lift() {
    // The same corpus replayed through an independently re-lifted object.
    let obj = emit::qt53_object().unwrap();
    let lifted = lift::checked(&obj, Selector::Symbol(SYMBOL)).unwrap();
    let mut by_result: HashMap<u32, usize> = HashMap::new();
    for (i, rec) in committed_records().iter().enumerate() {
        assert_eq!(
            run_bits(&lifted, &rec.row, &rec.x, &rec.sums),
            rec.result,
            "{}",
            case_name(i)
        );
        *by_result.entry(rec.result).or_default() += 1;
    }
    assert!(by_result.len() > 1);
}
