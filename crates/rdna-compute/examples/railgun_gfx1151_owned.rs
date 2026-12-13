// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! I2 / ticket D1: exact gfx1151 (Strix Halo) RAW/WAR/WAW fixture, eager side.
//!
//! One fixed `K = 256` four-node program of the already-pinned native PM GEMV
//! `gemv_mq6g256v2_xbatch_pm` (`T = W0·X`, `Y = W1·T`, `T = W2·U`, `T = W3·V`),
//! staged on one designated HIP stream, run serially by two independent eager
//! arms: the identical loaded PM object (raw-blob launch) and the incumbent
//! HIP `gemv_mq6g256v2` singleton rows. Every F32 word of Y, final T, the
//! prefix intermediates (programs 0, 0..1, 0..2 from a restored snapshot), the
//! consumer outputs, all guards/tails and the unchanged weights/inputs are
//! compared bitwise; the first mismatch is reported as
//! phase/node/element/expected/actual bits.
//!
//! There is NO owned-transport executor here: the candidate arm and the
//! `stress`/`time` modes are an explicit refusal until ticket C lands. This is
//! the eager-side receipt of the ladder in `I2-DESIGN.md` §4, with the
//! verdict's changes 7 (reference distinctness), 9 (memory domain) and the
//! eager-side power controls of change 11/D1.

#[path = "railgun_gfx1151_owned/domain.rs"]
mod domain;
#[path = "railgun_gfx1151_owned/owned.rs"]
mod owned;

use hip_bridge::KernargBlob;
use railgun::mq6::{self, Mq6Facts, Mq6Op, Mq6Part, Mq6Span};
use railgun_corpus::{ArtifactKey, JitCorpus, Lookup};
use rdna_compute::{kernels, DType, Gpu, GpuTensor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Result<T, E = String> = std::result::Result<T, E>;

const K: usize = 256;
const MT: usize = 256; // rows of the T producers
const MY: usize = 19; // rows of the Y consumer
const MAX_B: usize = 8;
const GUARD: usize = 64; // F32 words of front and back guard
const HIP_ANCHOR: &str = "gemv_mq6g256v2";
const PM_SINGLE: &str = "gemv_mq6g256v2_xbatch_pm";
const PM_MODULE: &str = "qwen4_lane_rows_pm";
const EXIT_REFUSED: i32 = 3;

fn err(value: impl std::fmt::Display) -> String {
    value.to_string()
}
fn check(value: bool, why: impl Into<String>) -> Result<()> {
    if value {
        Ok(())
    } else {
        Err(why.into())
    }
}
fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn bytes_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn hex(bits: u32) -> String {
    format!("{bits:#010x} ({})", f32::from_bits(bits))
}

struct Evidence(BufWriter<File>);
impl Evidence {
    fn emit(&mut self, value: Value) -> Result<()> {
        serde_json::to_writer(&mut self.0, &value).map_err(err)?;
        self.0.write_all(b"\n").map_err(err)?;
        self.0.flush().map_err(err)?;
        println!("{value}");
        Ok(())
    }
}

// ---------------------------------------------------------------- seeded data

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }
    fn fill(&mut self, out: &mut [u8]) {
        let mut chunks = out.chunks_exact_mut(8);
        for chunk in &mut chunks {
            chunk.copy_from_slice(&self.next().to_le_bytes());
        }
        let rest = chunks.into_remainder();
        let tail = self.next().to_le_bytes();
        rest.copy_from_slice(&tail[..rest.len()]);
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn f16(&mut self, lo: u16, hi: u16) -> u16 {
        let sign = (self.below(2) as u16) << 15;
        match self.below(32) {
            0 => sign,
            1 => sign | (1 + self.below(0x3ff) as u16),
            _ => {
                sign | ((15 - lo + self.below(u64::from(lo + hi + 1)) as u16) << 10)
                    | self.below(0x400) as u16
            }
        }
    }
}

/// MQ6G256V2 wire bytes for `m` rows of `K` columns (200 bytes per group).
fn gen_weight(m: usize, rng: &mut Rng) -> Vec<u8> {
    let mut bytes = vec![0u8; m * (K / 256) * 200];
    for group in bytes.chunks_exact_mut(200) {
        rng.fill(&mut group[8..]);
        for half in 0..2 {
            let scale = rng.f16(9, 2);
            let zero = rng.f16(7, 5);
            group[half * 4..half * 4 + 2].copy_from_slice(&scale.to_le_bytes());
            group[half * 4 + 2..half * 4 + 4].copy_from_slice(&zero.to_le_bytes());
        }
    }
    bytes
}

/// `[MAX_B, K]` finite F32 input bits; every column nondegenerate (a nonzero
/// amplitude) so no writer can collapse to an all-zero column.
fn gen_input(rng: &mut Rng) -> Vec<u32> {
    const AMPS: [f32; MAX_B] = [1.0, 0.5, 2.0, 0.25, 4.0, 0.125, 3.0, 0.75];
    let mut out = Vec::with_capacity(MAX_B * K);
    for amp in AMPS {
        for _ in 0..K {
            let v = match rng.below(64) {
                0 => 0.0,
                1 => f32::from_bits(rng.below(1 << 23) as u32), // denormal
                _ => rng.unit() * amp,
            };
            out.push(v.to_bits());
        }
    }
    out
}

/// Finite poison of `len` words. Magnitudes 1..11, never zero.
fn gen_poison(seed: u64, len: usize) -> Vec<u32> {
    let mut rng = Rng(seed | 1);
    (0..len)
        .map(|_| {
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            (sign * (1.0 + 10.0 * (rng.unit() * 0.5 + 0.5))).to_bits()
        })
        .collect()
}

// ------------------------------------------------------------------ fixture

/// A guarded original allocation: `[GUARD | MAX_B * m | GUARD]` F32 words.
struct Buf {
    owner: GpuTensor,
    m: usize,
}
impl Buf {
    fn words(m: usize) -> usize {
        2 * GUARD + MAX_B * m
    }
    /// All `MAX_B` columns, aligned interior view.
    fn view(&self) -> GpuTensor {
        self.owner.sub_offset(GUARD, MAX_B * self.m)
    }
    fn active(&self, n: usize) -> GpuTensor {
        self.owner.sub_offset(GUARD, n * self.m)
    }
}

struct InputSet {
    x: Vec<u32>,
    u: Vec<u32>,
    v: Vec<u32>,
}

struct Fx {
    w: Vec<GpuTensor>,
    host_w: Vec<Vec<u8>>,
    x: GpuTensor,
    u: GpuTensor,
    v: GpuTensor,
    wrong_x: GpuTensor,
    t: Buf,
    y: Buf,
    ct: Buf,
    cy: Buf,
    sets: [InputSet; 2],
    wrong: Vec<u32>,
    // Scratch for the reference-side `W1 · v` evaluations of change 7.
    scratch_x: GpuTensor,
    scratch_y: GpuTensor,
}

#[derive(Clone)]
struct Poison {
    seed: u64,
    t: Vec<u32>,
    y: Vec<u32>,
    ct: Vec<u32>,
    cy: Vec<u32>,
}
impl Poison {
    fn new(seed: u64) -> Self {
        Self {
            seed,
            t: gen_poison(seed ^ 0x7001, Buf::words(MT)),
            y: gen_poison(seed ^ 0x7002, Buf::words(MY)),
            ct: gen_poison(seed ^ 0x7003, Buf::words(MT)),
            cy: gen_poison(seed ^ 0x7004, Buf::words(MY)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    Pm,
    Hip,
}

/// Node table: (weight index, output rows).
fn node_rows(node: usize) -> usize {
    if node == 1 {
        MY
    } else {
        MT
    }
}

struct Operands {
    w: usize,
    x: GpuTensor,
    y: GpuTensor,
    m: usize,
}
fn operands(fx: &Fx, node: usize, wrong_x: bool) -> Operands {
    let full = |t: &GpuTensor| t.sub_offset(0, MAX_B * K);
    let (x, y) = match node {
        0 => (full(if wrong_x { &fx.wrong_x } else { &fx.x }), fx.t.view()),
        1 => (fx.t.view(), fx.y.view()),
        2 => (full(&fx.u), fx.t.view()),
        3 => (full(&fx.v), fx.t.view()),
        _ => unreachable!("four nodes"),
    };
    Operands {
        w: node,
        x,
        y,
        m: node_rows(node),
    }
}

/// The 36 explicit loader bytes of `gemv_mq6g256v2_xbatch_pm`.
fn pm_blob(w: &GpuTensor, x: &GpuTensor, y: &GpuTensor, m: usize, n: usize) -> KernargBlob {
    let mut blob = KernargBlob::new();
    blob.push_ptr(w.buf.as_ptr());
    blob.push_ptr(x.buf.as_ptr());
    blob.push_ptr(y.buf.as_ptr());
    blob.push_i32(m as i32);
    blob.push_i32(K as i32);
    blob.push_i32(n as i32);
    blob
}

fn launch_node(gpu: &Gpu, fx: &Fx, arm: Arm, node: usize, n: usize, wrong_x: bool) -> Result<()> {
    let o = operands(fx, node, wrong_x);
    match arm {
        Arm::Pm => {
            let mut blob = pm_blob(&fx.w[o.w], &o.x, &o.y, o.m, n);
            check(blob.len() == 36, "PM explicit ABI is 36 bytes")?;
            gpu.launch_kernel_blob(
                PM_SINGLE,
                [o.m.div_ceil(4) as u32, 1, 1],
                [32, 1, 1],
                0,
                blob.as_mut_slice(),
            )
            .map_err(err)
        }
        Arm::Hip => {
            // Independent incumbent singleton rows (anchor: mq6_railgun_oracle
            // `reference_with_x`): one `gemv_mq6g256v2` launch per column.
            for column in 0..n {
                let xp = o.x.sub_offset(column * K, K);
                let yp = o.y.sub_offset(column * o.m, o.m);
                let mut blob = KernargBlob::new();
                blob.push_ptr(fx.w[o.w].buf.as_ptr());
                blob.push_ptr(xp.buf.as_ptr());
                blob.push_ptr(yp.buf.as_ptr());
                blob.push_i32(o.m as i32);
                blob.push_i32(K as i32);
                check(blob.len() == 32, "independent scalar anchor ABI")?;
                gpu.launch_kernel_blob(
                    HIP_ANCHOR,
                    [o.m as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    blob.as_mut_slice(),
                )
                .map_err(err)?;
            }
            Ok(())
        }
    }
}

fn stream_sync(gpu: &Gpu) -> Result<()> {
    let stream = gpu.active_stream.as_ref().ok_or("no designated stream")?;
    gpu.hip.stream_synchronize(stream).map_err(err)?;
    gpu.hip.device_synchronize().map_err(err)
}

fn put(gpu: &Gpu, dst: &GpuTensor, words: &[u32], keep: &mut Vec<Vec<u8>>) -> Result<()> {
    let stream = gpu.active_stream.as_ref().ok_or("no designated stream")?;
    let bytes = words_bytes(words);
    check(
        bytes.len() <= dst.buf.size(),
        "staging larger than allocation",
    )?;
    gpu.hip
        .memcpy_htod_async(&dst.buf, &bytes, stream)
        .map_err(err)?;
    keep.push(bytes);
    Ok(())
}

/// Restore the defined snapshot on the designated stream: weights, the
/// selected input set, the wrong live input and the arm's poison in every
/// output/consumer allocation. Returns after the stream is drained.
fn stage(gpu: &Gpu, fx: &Fx, set: usize, poison: &Poison) -> Result<()> {
    let mut keep = Vec::new();
    for (w, host) in fx.w.iter().zip(&fx.host_w) {
        let words = bytes_words(host);
        put(gpu, w, &words, &mut keep)?;
    }
    let s = &fx.sets[set];
    put(gpu, &fx.x, &s.x, &mut keep)?;
    put(gpu, &fx.u, &s.u, &mut keep)?;
    put(gpu, &fx.v, &s.v, &mut keep)?;
    put(gpu, &fx.wrong_x, &fx.wrong, &mut keep)?;
    put(gpu, &fx.t.owner, &poison.t, &mut keep)?;
    put(gpu, &fx.y.owner, &poison.y, &mut keep)?;
    put(gpu, &fx.ct.owner, &poison.ct, &mut keep)?;
    put(gpu, &fx.cy.owner, &poison.cy, &mut keep)?;
    stream_sync(gpu)?;
    drop(keep);
    Ok(())
}

/// GPU consumers enqueued right after the last node, on the same stream:
/// `cy = Y + Y` (HIP elementwise kernel) and `ct = T` (typed HIP copy kernel).
fn consume(gpu: &mut Gpu, fx: &Fx, n: usize) -> Result<()> {
    let yv = fx.y.active(n);
    let tv = fx.t.active(n);
    let cy = fx.cy.active(n);
    let ct = fx.ct.active(n);
    gpu.add_f32(&yv, &yv, &cy).map_err(err)?;
    gpu.copy_f32_buffer(&ct, &tv, n * MT).map_err(err)
}

#[derive(Clone)]
struct State {
    t: Vec<u32>,
    y: Vec<u32>,
    ct: Vec<u32>,
    cy: Vec<u32>,
    w: Vec<Vec<u8>>,
    x: Vec<u32>,
    u: Vec<u32>,
    v: Vec<u32>,
}

fn read_bytes(gpu: &Gpu, t: &GpuTensor) -> Result<Vec<u8>> {
    let mut b = vec![0u8; t.buf.size()];
    gpu.hip.memcpy_dtoh(&mut b, &t.buf).map_err(err)?;
    Ok(b)
}
fn read_state(gpu: &Gpu, fx: &Fx) -> Result<State> {
    stream_sync(gpu)?;
    Ok(State {
        t: bytes_words(&read_bytes(gpu, &fx.t.owner)?),
        y: bytes_words(&read_bytes(gpu, &fx.y.owner)?),
        ct: bytes_words(&read_bytes(gpu, &fx.ct.owner)?),
        cy: bytes_words(&read_bytes(gpu, &fx.cy.owner)?),
        w: fx
            .w
            .iter()
            .map(|w| read_bytes(gpu, w))
            .collect::<Result<_>>()?,
        x: bytes_words(&read_bytes(gpu, &fx.x)?),
        u: bytes_words(&read_bytes(gpu, &fx.u)?),
        v: bytes_words(&read_bytes(gpu, &fx.v)?),
    })
}

struct RunSpec<'a> {
    arm: Arm,
    order: &'a [usize],
    n: usize,
    set: usize,
    poison: &'a Poison,
    consume: bool,
    wrong_x: bool,
}
fn run(gpu: &mut Gpu, fx: &Fx, s: &RunSpec) -> Result<State> {
    stage(gpu, fx, s.set, s.poison)?;
    for &node in s.order {
        launch_node(gpu, fx, s.arm, node, s.n, s.wrong_x)?;
    }
    if s.consume {
        consume(gpu, fx, s.n)?;
    }
    read_state(gpu, fx)
}

// ------------------------------------------------------------------ compare

#[derive(Debug, Clone)]
struct Mismatch {
    phase: String,
    buffer: String,
    node: String,
    region: String,
    column: Option<usize>,
    element: Option<usize>,
    word_index: usize,
    expected: u32,
    actual: u32,
}
impl Mismatch {
    fn json(&self) -> Value {
        json!({"phase":self.phase,"buffer":self.buffer,"node":self.node,"region":self.region,
            "column":self.column,"element":self.element,"word_index":self.word_index,
            "expected_bits":format!("{:#010x}",self.expected),
            "actual_bits":format!("{:#010x}",self.actual),
            "expected":hex(self.expected),"actual":hex(self.actual)})
    }
}
impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "phase={} buffer={} node={} region={} col={:?} elem={:?} word={} expected={} actual={}",
            self.phase,
            self.buffer,
            self.node,
            self.region,
            self.column,
            self.element,
            self.word_index,
            hex(self.expected),
            hex(self.actual)
        )
    }
}

/// Last writer of T and the writer of Y within an executed node list.
fn writers(order: &[usize]) -> (Option<usize>, Option<usize>) {
    (
        order.iter().rev().copied().find(|n| *n != 1),
        order.contains(&1).then_some(1),
    )
}

fn region(idx: usize, m: usize, n: usize) -> (String, Option<usize>, Option<usize>) {
    if idx < GUARD {
        ("front_guard".into(), None, None)
    } else if idx < GUARD + n * m {
        let i = idx - GUARD;
        ("active".into(), Some(i / m), Some(i % m))
    } else if idx < GUARD + MAX_B * m {
        ("inactive_tail".into(), None, None)
    } else {
        ("back_guard".into(), None, None)
    }
}

struct Exp<'a> {
    st: &'a State,
    order: &'a [usize],
}

/// Compare `act` against the expectation derived from `exp` (the reference
/// state and the node list it executed) for the phase named `phase`.
/// Outputs: active columns from the reference, every other word the ACTUAL
/// arm's own poison. Consumers only when `consumers`. Returns the number of
/// F32 words (4-byte units) compared, or the first mismatch.
#[allow(clippy::too_many_arguments)]
fn compare(
    fx: &Fx,
    phase: &str,
    exp: &Exp,
    act: &State,
    poison: &Poison,
    n: usize,
    set: usize,
    consumers: bool,
) -> std::result::Result<u64, Mismatch> {
    let mut count = 0u64;
    let (t_writer, y_writer) = writers(exp.order);
    let outs: [(
        &str,
        &Vec<u32>,
        &Vec<u32>,
        &Vec<u32>,
        usize,
        Option<bool>,
        String,
    ); 4] = [
        (
            "T",
            &exp.st.t,
            &act.t,
            &poison.t,
            MT,
            Some(t_writer.is_some()),
            t_writer.map_or("none (T never written)".into(), |w| format!("node {w}")),
        ),
        (
            "Y",
            &exp.st.y,
            &act.y,
            &poison.y,
            MY,
            Some(y_writer.is_some()),
            y_writer.map_or("none (Y never written)".into(), |w| format!("node {w}")),
        ),
        (
            "consumer_T(copy_f32_buffer)",
            &exp.st.ct,
            &act.ct,
            &poison.ct,
            MT,
            consumers.then_some(true),
            "consumer".into(),
        ),
        (
            "consumer_Y(add_f32 Y+Y)",
            &exp.st.cy,
            &act.cy,
            &poison.cy,
            MY,
            consumers.then_some(true),
            "consumer".into(),
        ),
    ];
    for (name, reference, actual, poison_words, m, written, node) in outs {
        let Some(written) = written else { continue };
        if reference.len() != actual.len() || actual.len() != Buf::words(m) {
            return Err(Mismatch {
                phase: phase.into(),
                buffer: name.into(),
                node,
                region: "length".into(),
                column: None,
                element: None,
                word_index: 0,
                expected: Buf::words(m) as u32,
                actual: actual.len() as u32,
            });
        }
        for (i, &got) in actual.iter().enumerate() {
            let in_active = i >= GUARD && i < GUARD + n * m;
            let want = if written && in_active {
                reference[i]
            } else {
                poison_words[i]
            };
            count += 1;
            if got != want {
                let (region, column, element) = region(i, m, n);
                let node = if in_active {
                    node.clone()
                } else {
                    "none (untouched guard/tail/unwritten region)".into()
                };
                return Err(Mismatch {
                    phase: phase.into(),
                    buffer: name.into(),
                    node,
                    region,
                    column,
                    element,
                    word_index: i,
                    expected: want,
                    actual: got,
                });
            }
        }
    }
    for (i, (want, got)) in fx.host_w.iter().zip(&act.w).enumerate() {
        count += (want.len() / 4) as u64;
        if let Some(b) = want.iter().zip(got).position(|(a, b)| a != b) {
            let word = b / 4;
            return Err(Mismatch {
                phase: phase.into(),
                buffer: format!("W{i}"),
                node: "none (immutable weight)".into(),
                region: "weights".into(),
                column: None,
                element: Some(word),
                word_index: word,
                expected: bytes_words(&want[word * 4..word * 4 + 4])[0],
                actual: bytes_words(&got[word * 4..word * 4 + 4])[0],
            });
        }
    }
    let s = &fx.sets[set];
    for (name, want, got) in [
        ("X", &s.x, &act.x),
        ("U", &s.u, &act.u),
        ("V", &s.v, &act.v),
    ] {
        count += want.len() as u64;
        if let Some(i) = want.iter().zip(got.iter()).position(|(a, b)| a != b) {
            return Err(Mismatch {
                phase: phase.into(),
                buffer: name.into(),
                node: "none (immutable input)".into(),
                region: "input".into(),
                column: Some(i / K),
                element: Some(i % K),
                word_index: i,
                expected: want[i],
                actual: got[i],
            });
        }
    }
    Ok(count)
}

/// Consumer outputs against the host's own arithmetic on the same arm's
/// device results: `ct == T` and `cy == Y + Y`, bit for bit.
fn consumers_host(act: &State, n: usize, phase: &str) -> std::result::Result<u64, Mismatch> {
    let mut count = 0;
    for i in 0..n * MT {
        count += 1;
        let (want, got) = (act.t[GUARD + i], act.ct[GUARD + i]);
        if want != got {
            return Err(Mismatch {
                phase: phase.into(),
                buffer: "consumer_T vs host copy of T".into(),
                node: "consumer".into(),
                region: "active".into(),
                column: Some(i / MT),
                element: Some(i % MT),
                word_index: GUARD + i,
                expected: want,
                actual: got,
            });
        }
    }
    for i in 0..n * MY {
        count += 1;
        let y = f32::from_bits(act.y[GUARD + i]);
        let want = (y + y).to_bits();
        let got = act.cy[GUARD + i];
        if want != got {
            return Err(Mismatch {
                phase: phase.into(),
                buffer: "consumer_Y vs host Y+Y".into(),
                node: "consumer".into(),
                region: "active".into(),
                column: Some(i / MY),
                element: Some(i % MY),
                word_index: GUARD + i,
                expected: want,
                actual: got,
            });
        }
    }
    Ok(count)
}

// ------------------------------------------------- change 7: distinctness

fn column(words: &[u32], m: usize, c: usize) -> &[u32] {
    &words[GUARD + c * m..GUARD + (c + 1) * m]
}

fn pairwise_distinct(label: &str, items: &[(&str, &[u32])]) -> Result<Value> {
    let mut rows = Vec::new();
    for a in 0..items.len() {
        for b in a + 1..items.len() {
            let differing = items[a]
                .1
                .iter()
                .zip(items[b].1)
                .filter(|(p, q)| p != q)
                .count();
            check(
                items[a].1.len() == items[b].1.len() && differing > 0,
                format!(
                    "fixture indistinguishable: {label}: {} == {} bitwise",
                    items[a].0, items[b].0
                ),
            )?;
            rows.push(
                json!({"a":items[a].0,"b":items[b].0,"differing_words":differing,
                "of":items[a].1.len()}),
            );
        }
    }
    Ok(Value::Array(rows))
}

/// `W1 · vector[c]` for each of the first `n` columns through the HIP anchor
/// (the same independent incumbent arithmetic as the reference), from host
/// words, into a fresh poisoned buffer. Result is the `[GUARD | .. | GUARD]`
/// layout of a Y buffer with only the active region meaningful.
fn ref_w1(gpu: &mut Gpu, fx: &Fx, t_active: &[u32], n: usize) -> Result<Vec<u32>> {
    check(t_active.len() == n * MT, "W1 input length")?;
    let mut keep = Vec::new();
    let mut xw = vec![0u32; MAX_B * K];
    xw[..n * K].copy_from_slice(t_active);
    put(gpu, &fx.scratch_x, &xw, &mut keep)?;
    put(
        gpu,
        &fx.scratch_y,
        &gen_poison(0x5c7a, MAX_B * MY),
        &mut keep,
    )?;
    stream_sync(gpu)?;
    for column in 0..n {
        let xp = fx.scratch_x.sub_offset(column * K, K);
        let yp = fx.scratch_y.sub_offset(column * MY, MY);
        let mut blob = KernargBlob::new();
        blob.push_ptr(fx.w[1].buf.as_ptr());
        blob.push_ptr(xp.buf.as_ptr());
        blob.push_ptr(yp.buf.as_ptr());
        blob.push_i32(MY as i32);
        blob.push_i32(K as i32);
        gpu.launch_kernel_blob(
            HIP_ANCHOR,
            [MY as u32, 1, 1],
            [32, 1, 1],
            0,
            blob.as_mut_slice(),
        )
        .map_err(err)?;
    }
    stream_sync(gpu)?;
    let got = bytes_words(&read_bytes(gpu, &fx.scratch_y)?);
    let mut out = vec![0u32; Buf::words(MY)];
    out[GUARD..GUARD + n * MY].copy_from_slice(&got[..n * MY]);
    Ok(out)
}

/// Change 7: per batch column, bitwise pairwise distinctness of
/// {T0,T2,T3,poison_T} and {W1·T0,W1·T2,W1·T3,W1·poison_T,poison_Y}.
fn distinctness(
    gpu: &mut Gpu,
    fx: &Fx,
    refs: &[State; 4],
    poison: &Poison,
    n: usize,
) -> Result<Value> {
    let t = |s: &State| s.t[GUARD..GUARD + n * MT].to_vec();
    let (t0, t2, t3, tp) = (
        t(&refs[0]),
        t(&refs[2]),
        t(&refs[3]),
        poison.t[GUARD..GUARD + n * MT].to_vec(),
    );
    let y0 = &refs[1].y; // W1·T0 as computed by the reference's own node 1
    let w1_t0 = ref_w1(gpu, fx, &t0, n)?;
    check(
        w1_t0[GUARD..GUARD + n * MY] == y0[GUARD..GUARD + n * MY],
        "reference determinism: W1·T0 recomputed != reference Y",
    )?;
    let (w1_t2, w1_t3, w1_tp) = (
        ref_w1(gpu, fx, &t2, n)?,
        ref_w1(gpu, fx, &t3, n)?,
        ref_w1(gpu, fx, &tp, n)?,
    );
    let mut cols = Vec::new();
    for c in 0..n {
        let tcol = |v: &[u32]| v[c * MT..(c + 1) * MT].to_vec();
        let (a0, a2, a3, ap) = (tcol(&t0), tcol(&t2), tcol(&t3), tcol(&tp));
        let t_rows = pairwise_distinct(
            &format!("T column {c}"),
            &[
                ("T0", &a0[..]),
                ("T2", &a2[..]),
                ("T3", &a3[..]),
                ("poison_T", &ap[..]),
            ],
        )?;
        let y_rows = pairwise_distinct(
            &format!("Y column {c}"),
            &[
                ("W1.T0", column(y0, MY, c)),
                ("W1.T2", column(&w1_t2, MY, c)),
                ("W1.T3", column(&w1_t3, MY, c)),
                ("W1.poison_T", column(&w1_tp, MY, c)),
                ("poison_Y", column(&poison.y, MY, c)),
            ],
        )?;
        cols.push(json!({"column":c,"T_pairs":t_rows,"Y_pairs":y_rows}));
    }
    Ok(json!({"batch":n,"poison_seed":poison.seed,"pairwise_distinct":true,"columns":cols}))
}

// ----------------------------------------------------------- program binding

fn span(gpu: &Gpu, t: &GpuTensor) -> Result<Mq6Span> {
    let address = t.buf.as_ptr() as usize as u64;
    Ok(Mq6Span {
        address,
        allocation: gpu.railgun_probe_allocation(address)?,
        bytes: t.buf.size() as u64,
    })
}

/// Author the four-node program from the verified corpus facts and bind it to
/// the eager launches: grid/block/words and kernarg image must equal the
/// bytes the eager PM launches use (no executor; structure + identity only).
fn author_binding(gpu: &Gpu, facts: &Mq6Facts, fx: &Fx, n: usize) -> Result<Value> {
    let part = |w: usize, y: &GpuTensor, m: usize| -> Result<Mq6Part> {
        Ok(Mq6Part {
            weight: span(gpu, &fx.w[w])?,
            output: span(gpu, y)?,
            m: m as u32,
        })
    };
    let op = |w: usize, x: &GpuTensor, y: &GpuTensor, m: usize| -> Result<Mq6Op> {
        Ok(Mq6Op::Single {
            part: part(w, y, m)?,
            x: span(gpu, x)?,
            k: K as u32,
            batch: n as u32,
        })
    };
    let (tv, yv) = (fx.t.view(), fx.y.view());
    let ops = [
        op(0, &fx.x, &tv, MT)?,
        op(1, &tv, &yv, MY)?,
        op(2, &fx.u, &tv, MT)?,
        op(3, &fx.v, &tv, MT)?,
    ];
    let program = mq6::author(facts, &ops)?;
    check(program.nodes.len() == 4, "authored node count")?;
    let words = program.authored_words();
    check(words.is_empty(), "authored shapes must be constants")?;
    let mut nodes = Vec::new();
    for node in 0..4 {
        let kn = &program.nodes[node];
        let o = operands(fx, node, false);
        let blob = pm_blob(&fx.w[o.w], &o.x, &o.y, o.m, n);
        let image = program.kernarg_image(node, 36, &words)?;
        check(
            kn.symbol == PM_SINGLE
                && kn.grid == [o.m.div_ceil(4) as u32, 1, 1]
                && kn.block == [32, 1, 1]
                && kn.dynamic_lds == 0
                && image == blob.as_bytes(),
            format!("authored node {node} differs from the eager launch it must mirror"),
        )?;
        nodes.push(
            json!({"node":node,"symbol":kn.symbol,"grid":kn.grid,"block":kn.block,
            "kernarg_sha256":sha(&image),"explicit_bytes":kn.explicit_bytes,
            "segment_bytes":kn.segment_bytes}),
        );
    }
    // W0..W3, X, U, V, T (one allocation for all T views), Y.
    check(
        program.resources.len() == 9,
        format!(
            "expected 9 distinct resources, got {}",
            program.resources.len()
        ),
    )?;
    Ok(
        json!({"batch":n,"nodes":nodes,"resources":program.resources.len(),
        "authored_from":"verified corpus hit via Mq6Facts::from_hit + mq6::author",
        "eager_launch_bytes_equal_authored_kernarg_image":true}),
    )
}

// ---------------------------------------------------------------- batch run

#[derive(Default)]
struct Tally {
    words: u64,
    comparisons: u64,
}
impl Tally {
    fn add(&mut self, words: u64) {
        self.words += words;
        self.comparisons += 1;
    }
}

const PHASES: [(&str, &[usize]); 4] = [
    ("p0", &[0]),
    ("p01", &[0, 1]),
    ("p012", &[0, 1, 2]),
    ("full", &[0, 1, 2, 3]),
];
const FULL: &[usize] = &[0, 1, 2, 3];

struct ControlSpec {
    name: &'static str,
    why: &'static str,
    want_buffer: &'static str,
    want_node: &'static str,
    want_phase: &'static str,
}

fn expect_trip(
    log: &mut Evidence,
    controls: &mut Vec<Value>,
    spec: &ControlSpec,
    n: usize,
    outcome: std::result::Result<u64, Mismatch>,
) -> Result<()> {
    match outcome {
        Ok(words) => Err(format!(
            "POWER CONTROL DID NOT FIRE: {} B={n} ({}): {words} words compared equal",
            spec.name, spec.why
        )),
        Err(m) => {
            let named = m.buffer == spec.want_buffer
                && m.node == spec.want_node
                && m.phase == spec.want_phase;
            let row = json!({"kind":"control","control":spec.name,"batch":n,"why":spec.why,
                "required_trip":{"phase":spec.want_phase,"buffer":spec.want_buffer,"node":spec.want_node},
                "first_mismatch":m.json(),"tripped_named_comparison":named});
            log.emit(row.clone())?;
            controls.push(row);
            check(
                named,
                format!(
                    "control {} tripped the WRONG comparison: wanted {}/{}/{}, got {m}",
                    spec.name, spec.want_phase, spec.want_buffer, spec.want_node
                ),
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
    gpu: &mut Gpu,
    fx: &Fx,
    n: usize,
    log: &mut Evidence,
    tally: &mut Tally,
    controls: &mut Vec<Value>,
    distinct: &mut Vec<Value>,
    seed: u64,
) -> Result<()> {
    let pr = Poison::new(seed ^ 0xa11c_e001 ^ n as u64);
    let pe1 = Poison::new(seed ^ 0xe1e1_0001 ^ n as u64);
    let pe2 = Poison::new(seed ^ 0xe2e2_0002 ^ n as u64);
    let pc = Poison::new(seed ^ 0xc0c0_0003 ^ n as u64);

    // ---- reference arm: independent incumbent HIP rows, restored snapshot per phase.
    let mut refs: Vec<State> = Vec::new();
    for (name, order) in PHASES {
        let st = run(
            gpu,
            fx,
            &RunSpec {
                arm: Arm::Hip,
                order,
                n,
                set: 0,
                poison: &pr,
                consume: name == "full",
                wrong_x: false,
            },
        )?;
        // The reference's own guards/tails/inputs/weights must be intact.
        let w = compare(
            fx,
            &format!("reference:{name}"),
            &Exp { st: &st, order },
            &st,
            &pr,
            n,
            0,
            name == "full",
        )
        .map_err(|m| format!("HIP reference self-check failed: {m}"))?;
        tally.add(w);
        refs.push(st);
    }
    let refs: [State; 4] = refs.try_into().map_err(|_| "four phases")?;
    // Reference set B (stale-B control), full program.
    let ref_b = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Hip,
            order: FULL,
            n,
            set: 1,
            poison: &pr,
            consume: true,
            wrong_x: false,
        },
    )?;

    // ---- change 7: distinctness on the reference, BEFORE any candidate/eager arm.
    for (role, p) in [
        ("reference", &pr),
        ("eager_e1", &pe1),
        ("eager_e2", &pe2),
        ("controls", &pc),
    ] {
        let detail = distinctness(gpu, fx, &refs, p, n)?;
        log.emit(json!({"kind":"distinctness","batch":n,"poison_role":role,"passed":true,"detail":detail}))?;
        distinct.push(detail);
    }

    // ---- eager PM arm, two rounds (forward phases, then reversed), distinct poisons.
    let mut full_e1: Option<State> = None;
    for (round, poison) in [&pe1, &pe2].into_iter().enumerate() {
        let phases: Vec<_> = if round == 0 {
            PHASES.to_vec()
        } else {
            PHASES.iter().rev().copied().collect()
        };
        for (name, order) in phases {
            let idx = PHASES.iter().position(|p| p.0 == name).unwrap();
            let consume = name == "full";
            let st = run(
                gpu,
                fx,
                &RunSpec {
                    arm: Arm::Pm,
                    order,
                    n,
                    set: 0,
                    poison,
                    consume,
                    wrong_x: false,
                },
            )?;
            let words = compare(
                fx,
                name,
                &Exp {
                    st: &refs[idx],
                    order,
                },
                &st,
                poison,
                n,
                0,
                consume,
            )
            .map_err(|m| format!("EAGER PM != HIP ANCHOR (batch {n}, round {round}): {}", m))?;
            tally.add(words);
            let mut extra = 0;
            if consume {
                extra = consumers_host(&st, n, name)
                    .map_err(|m| format!("consumer host check failed: {m}"))?;
                tally.add(extra);
            }
            log.emit(
                json!({"kind":"exact","arm":"eager_pm_vs_hip_anchor","batch":n,
                "round":round,"phase":name,"nodes":order,"poison_seed":poison.seed,
                "words_compared":words,"consumer_host_words":extra,"bitwise_equal":true,
                "t_sha256":sha(&words_bytes(&st.t)),"y_sha256":sha(&words_bytes(&st.y))}),
            )?;
            if round == 0 && name == "full" {
                full_e1 = Some(st);
            }
        }
    }
    let full_e1 = full_e1.ok_or("missing eager full state")?;

    // ---- eager-side power controls. Each must trip the NAMED comparison.
    let full = &refs[3];
    let exp_full = Exp {
        st: full,
        order: FULL,
    };
    let cmp_full = |gpu_state: &State, set: usize, p: &Poison, e: &Exp<'_>| {
        compare(fx, "full", e, gpu_state, p, n, set, false)
    };
    // 1. no-write: nothing launched.
    let st = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Pm,
            order: &[],
            n,
            set: 0,
            poison: &pc,
            consume: false,
            wrong_x: false,
        },
    )?;
    expect_trip(
        log,
        controls,
        &ControlSpec {
            name: "no_write",
            why: "eager arm launches nothing; outputs stay poison",
            want_buffer: "T",
            want_node: "node 3",
            want_phase: "full",
        },
        n,
        cmp_full(&st, 0, &pc, &exp_full),
    )?;
    // 2. skip the final writer (WAW last-writer bytes).
    let st = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Pm,
            order: &[0, 1, 2],
            n,
            set: 0,
            poison: &pc,
            consume: false,
            wrong_x: false,
        },
    )?;
    expect_trip(
        log,
        controls,
        &ControlSpec {
            name: "skip_final_writer",
            why: "node 3 omitted: T keeps node 2's bytes",
            want_buffer: "T",
            want_node: "node 3",
            want_phase: "full",
        },
        n,
        cmp_full(&st, 0, &pc, &exp_full),
    )?;
    // 3. skip node 1: Y never written.
    let st = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Pm,
            order: &[0, 2, 3],
            n,
            set: 0,
            poison: &pc,
            consume: false,
            wrong_x: false,
        },
    )?;
    expect_trip(
        log,
        controls,
        &ControlSpec {
            name: "skip_node1_y_unwritten",
            why: "Y keeps its poison",
            want_buffer: "Y",
            want_node: "node 1",
            want_phase: "full",
        },
        n,
        cmp_full(&st, 0, &pc, &exp_full),
    )?;
    // 4. wrong same-size live input in node 0's X slot: p0 and full.
    let st = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Pm,
            order: &[0],
            n,
            set: 0,
            poison: &pc,
            consume: false,
            wrong_x: true,
        },
    )?;
    expect_trip(
        log,
        controls,
        &ControlSpec {
            name: "wrong_same_size_input@p0",
            why: "node 0 reads a different live [8,256] F32 tensor",
            want_buffer: "T",
            want_node: "node 0",
            want_phase: "p0",
        },
        n,
        compare(
            fx,
            "p0",
            &Exp {
                st: &refs[0],
                order: &[0],
            },
            &st,
            &pc,
            n,
            0,
            false,
        ),
    )?;
    let st = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Pm,
            order: FULL,
            n,
            set: 0,
            poison: &pc,
            consume: false,
            wrong_x: true,
        },
    )?;
    expect_trip(
        log,
        controls,
        &ControlSpec {
            name: "wrong_same_size_input@full",
            why: "RAW(T) consumer sees T0' != T0 (final T unchanged, Y moves)",
            want_buffer: "Y",
            want_node: "node 1",
            want_phase: "full",
        },
        n,
        cmp_full(&st, 0, &pc, &exp_full),
    )?;
    // 5. stale B for A: legitimate program on input set B vs the A reference,
    //    and the same bytes must match the B reference (valid control).
    let st = run(
        gpu,
        fx,
        &RunSpec {
            arm: Arm::Pm,
            order: FULL,
            n,
            set: 1,
            poison: &pc,
            consume: true,
            wrong_x: false,
        },
    )?;
    let b_words = compare(
        fx,
        "full",
        &Exp {
            st: &ref_b,
            order: FULL,
        },
        &st,
        &pc,
        n,
        1,
        true,
    )
    .map_err(|m| format!("stale-B control is not a valid program: eager B != HIP B: {m}"))?;
    tally.add(b_words);
    log.emit(
        json!({"kind":"exact","arm":"eager_pm_vs_hip_anchor","batch":n,"phase":"full",
        "input_set":"B","words_compared":b_words,"bitwise_equal":true}),
    )?;
    expect_trip(
        log,
        controls,
        &ControlSpec {
            name: "stale_B_for_A",
            why: "eager arm ran on input set B, compared with the A reference",
            want_buffer: "T",
            want_node: "node 3",
            want_phase: "full",
        },
        n,
        compare(fx, "full", &exp_full, &st, &pc, n, 0, false),
    )?;
    // 6. host-side reference variants (independently scheduled HIP references)
    //    compared with the correct eager result.
    for (name, order, why, buffer, node) in [
        (
            "ref_variant_swap_last_two_writers",
            &[0usize, 1, 3, 2][..],
            "reference swaps nodes 2,3: final T = T2",
            "T",
            "node 2",
        ),
        (
            "ref_variant_omit_final_writer",
            &[0usize, 1, 2][..],
            "reference omits node 3: final T = T2",
            "T",
            "node 2",
        ),
        (
            "ref_variant_swap_nodes_1_2",
            &[0usize, 2, 1, 3][..],
            "reference runs the T overwrite before the RAW reader: Y = W1·T2",
            "Y",
            "node 1",
        ),
    ] {
        let variant = run(
            gpu,
            fx,
            &RunSpec {
                arm: Arm::Hip,
                order,
                n,
                set: 0,
                poison: &pr,
                consume: false,
                wrong_x: false,
            },
        )?;
        let e1 = Exp {
            st: &variant,
            order,
        };
        expect_trip(
            log,
            controls,
            &ControlSpec {
                name,
                why,
                want_buffer: buffer,
                want_node: node,
                want_phase: "full",
            },
            n,
            compare(fx, "full", &e1, &full_e1, &pe1, n, 0, false),
        )?;
    }
    // 7. device-side corruption of one real output word after handback.
    let (tcol, telem) = (n - 1, 5usize);
    let tword = GUARD + tcol * MT + telem;
    let ybyte_word = if n < MAX_B {
        GUARD + n * MY // first inactive-tail word of Y
    } else {
        GUARD + MAX_B * MY + 3 // back guard
    };
    for (what, buf, word, buffer, node) in [
        ("T active word", &fx.t.owner, tword, "T", "node 3"),
        (
            "Y inactive/guard word",
            &fx.y.owner,
            ybyte_word,
            "Y",
            "none (untouched guard/tail/unwritten region)",
        ),
    ] {
        let st = run(
            gpu,
            fx,
            &RunSpec {
                arm: Arm::Pm,
                order: FULL,
                n,
                set: 0,
                poison: &pc,
                consume: false,
                wrong_x: false,
            },
        )?;
        compare(fx, "full", &exp_full, &st, &pc, n, 0, false)
            .map_err(|m| format!("device-corruption control baseline not exact: {m}"))?;
        let flipped = bytes_words(&read_bytes(gpu, buf)?)[word] ^ 0x0040_0000;
        gpu.hip
            .memcpy_htod_offset(&buf.buf, word * 4, &flipped.to_le_bytes())
            .map_err(err)?;
        let broken = read_state(gpu, fx)?;
        expect_trip(
            log,
            controls,
            &ControlSpec {
                name: if what.starts_with('T') {
                    "device_word_flip_T"
                } else {
                    "device_word_flip_Y_guard_tail"
                },
                why: "one real device word flipped after the exact eager result",
                want_buffer: buffer,
                want_node: node,
                want_phase: "full",
            },
            n,
            compare(fx, "full", &exp_full, &broken, &pc, n, 0, false),
        )?;
    }
    Ok(())
}

// ----------------------------------------------------------- allocation / run

struct Alloc<'a> {
    bdf: &'a str,
    table: Vec<Value>,
    start: domain::Snap,
}
impl Alloc<'_> {
    fn tensor(&mut self, gpu: &mut Gpu, name: &str, words: usize) -> Result<GpuTensor> {
        let before = domain::snap(self.bdf);
        let t = gpu.alloc_tensor_exact(&[words], DType::F32).map_err(err)?;
        let after = domain::snap(self.bdf);
        let (label, evidence) = domain::classify(&before, &after, t.buf.size() as u64);
        self.table.push(json!({"name":name,"bytes":t.buf.size(),
            "address":format!("{:#x}",t.buf.as_ptr() as usize),"domain":label,"evidence":evidence}));
        Ok(t)
    }
    fn buf(&mut self, gpu: &mut Gpu, name: &str, m: usize) -> Result<Buf> {
        Ok(Buf {
            owner: self.tensor(gpu, name, Buf::words(m))?,
            m,
        })
    }
}

/// Fill the carveout with hipMalloc ballast so later allocations must use the
/// other domain. Halving chunks; a chunk that lands outside the carveout is
/// freed. Returns the evidence and the live ballast (kept to process exit).
fn carveout_ballast(
    gpu: &mut Gpu,
    bdf: &str,
    keep: &mut Vec<hip_bridge::DeviceBuffer>,
) -> Result<Value> {
    let mut rows = Vec::new();
    let mut first_domain = None;
    for chunk in [64usize << 20, 16 << 20, 4 << 20, 1 << 20, 256 << 10] {
        for _ in 0..64 {
            let before = domain::snap(bdf);
            let Ok(buf) = gpu.hip.malloc(chunk) else {
                break;
            };
            let after = domain::snap(bdf);
            let (label, evidence) = domain::classify(&before, &after, chunk as u64);
            first_domain.get_or_insert(label);
            rows.push(json!({"chunk":chunk,"domain":label,"evidence":evidence}));
            if label == "carveout" {
                keep.push(buf);
            } else {
                gpu.hip.free(buf).map_err(err)?;
                break;
            }
        }
        if first_domain.is_some_and(|d| d != "carveout") {
            break;
        }
    }
    let kept: usize = keep.iter().map(|b| b.size()).sum();
    Ok(json!({"mode":"carveout","ballast_bytes_in_carveout":kept,
        "first_chunk_domain":first_domain,"carveout_free_after":domain::carveout_free(bdf),
        "default_domain_is_carveout":first_domain==Some("carveout"),
        "note":"if first_chunk_domain != carveout the carveout is not used by hipMalloc here: the other-domain (carveout) arm is UNTESTED",
        "chunks":rows}))
}

struct Args {
    corpus: PathBuf,
    expect_bdf: String,
    expect_uuid: Option<String>,
    out: PathBuf,
    mode: String,
    seed: u64,
    ballast: Option<String>,
    source_head: Option<String>,
    candidate: Option<String>,
    arm: Option<String>,
    iters: usize,
    rounds: usize,
    warm: usize,
}

fn parse_args() -> Result<Args> {
    let (mut corpus, mut bdf, mut uuid, mut out, mut mode, mut seed, mut ballast, mut head) =
        (None, None, None, None, None, 0u64, None, None);
    let (mut candidate, mut arm, mut iters, mut rounds, mut warm) =
        (None, None, 250usize, 8usize, 100usize);
    let mut args = std::env::args().skip(1);
    while let Some(key) = args.next() {
        let value = args.next().ok_or_else(|| format!("{key} needs a value"))?;
        match key.as_str() {
            "--corpus" => corpus = Some(PathBuf::from(value)),
            "--expect-bdf" => bdf = Some(value),
            "--expect-uuid" => uuid = Some(value),
            "--out" => out = Some(PathBuf::from(value)),
            "--mode" => mode = Some(value),
            "--seed" => seed = value.parse().map_err(err)?,
            "--ballast" => ballast = Some(value),
            "--source-head" => head = Some(value),
            "--candidate" => candidate = Some(value),
            "--arm" => arm = Some(value),
            "--iters" => iters = value.parse().map_err(err)?,
            "--rounds" => rounds = value.parse().map_err(err)?,
            "--warm" => warm = value.parse().map_err(err)?,
            _ => return Err(format!("unknown argument {key}")),
        }
    }
    Ok(Args {
        corpus: corpus.ok_or("--corpus required")?,
        expect_bdf: bdf.ok_or("--expect-bdf required (domain:bus:device.function)")?,
        expect_uuid: uuid,
        out: out.ok_or("--out required (must not exist)")?,
        mode: mode.ok_or("--mode required (oracle|time)")?,
        seed,
        ballast,
        source_head: head,
        candidate,
        arm,
        iters,
        rounds,
        warm,
    })
}

fn canonical_bdf(s: &str) -> bool {
    let b = s.as_bytes();
    s.len() == 12
        && b[4] == b':'
        && b[7] == b':'
        && b[10] == b'.'
        && s.bytes().enumerate().all(|(i, c)| {
            matches!(i, 4 | 7 | 10) || c.is_ascii_digit() || (b'a'..=b'f').contains(&c)
        })
        && (b'0'..=b'7').contains(&b[11])
}

fn run_main() -> Result<()> {
    let args = parse_args()?;
    check(
        args.mode == "oracle" || args.mode == "time",
        "--mode must be oracle|time",
    )?;
    if let Some(c) = &args.candidate {
        check(c == "owned", "--candidate accepts only `owned`")?;
        check(
            args.mode == "oracle",
            "--candidate is an oracle-mode option",
        )?;
    }
    if let Some(b) = &args.ballast {
        check(b == "carveout", "--ballast accepts only `carveout`")?;
    }
    check(
        canonical_bdf(&args.expect_bdf),
        "--expect-bdf must be canonical lowercase domain:bus:device.function",
    )?;
    fs::create_dir(&args.out).map_err(|e| format!("--out {}: {e}", args.out.display()))?;
    let mut log = Evidence(BufWriter::new(
        File::create(args.out.join("cases.jsonl")).map_err(err)?,
    ));

    // ---- device admission: exact BDF, exact gfx1151, unique KFD node.
    let mut gpu = Gpu::init().map_err(err)?;
    check(
        gpu.arch == "gfx1151" && gpu.arch_caps.is_gfx1151(),
        format!("exact gfx1151 required, got {}", gpu.arch),
    )?;
    let bdf = gpu.railgun_device_pci_address()?;
    check(
        canonical_bdf(&bdf) && bdf == args.expect_bdf,
        format!("HIP device BDF {bdf} != --expect-bdf {}", args.expect_bdf),
    )?;
    let uuid = gpu
        .hip
        .device_uuid(gpu.device_id)
        .unwrap_or_else(|e| format!("unavailable: {e}"));
    if let Some(want) = &args.expect_uuid {
        check(
            &uuid == want,
            format!("HIP device UUID {uuid} != --expect-uuid {want}"),
        )?;
    }
    let kfd =
        hipfire_config::devices::enumerate_gpus(Path::new("/sys/class/kfd/kfd/topology/nodes"))
            .map_err(err)?;
    let at_bdf: Vec<_> = kfd.iter().filter(|d| d.bdf.to_string() == bdf).collect();
    check(
        at_bdf.len() == 1 && at_bdf[0].arch == "gfx1151",
        format!(
            "expected exactly one gfx1151 KFD node at {bdf}, found {}",
            at_bdf.len()
        ),
    )?;
    let kfd_node = at_bdf[0];
    if let (Some(want), Some(have)) = (&args.expect_uuid, kfd_node.uuid()) {
        check(
            want.ends_with(have.trim_start_matches("GPU-")) || &have == want,
            "KFD unique id disagrees with --expect-uuid",
        )?;
    }
    gpu.ensure_capture_stream().map_err(err)?;

    // ---- corpus: verified hit -> facts (the certification identity).
    let corpus = JitCorpus::open(&args.corpus).map_err(err)?;
    let hit = match corpus
        .lookup(&ArtifactKey {
            arch: "gfx1151",
            toolchain_pin: corpus.toolchain_pin(),
            artifact_sha256: mq6::BUNDLE_SHA256,
        })
        .map_err(err)?
    {
        Lookup::Hit(hit) => hit,
        Lookup::Missing => return Err("canonical MQ6 receipt absent from the corpus".into()),
    };
    let facts = Mq6Facts::from_hit(&hit)?;
    check(
        sha(kernels::QWEN4_LANE_ROWS_PM_GFX1151) == mq6::BUNDLE_SHA256,
        "embedded bundle != pinned bundle",
    )?;

    // ---- loaded objects: eager PM entry and the independent HIP anchor.
    gpu.ensure_lane_rows_pm_entry(PM_SINGLE).map_err(err)?;
    let (module, bundle, elf) = gpu.lab_kernel_device_identity(PM_SINGLE).map_err(err)?;
    check(
        module == PM_MODULE && bundle == mq6::BUNDLE_SHA256 && elf == mq6::DEVICE_ELF_SHA256,
        format!("loaded PM owner {module}/{bundle}/{elf} is not the certified object"),
    )?;
    check(
        hit.receipt.device_elf_sha256 == elf,
        "receipt device ELF != loaded device ELF",
    )?;
    gpu.ensure_kernel_public(
        "gemv_mq6g256v2_mq6v2",
        kernels::GEMV_MQ6G256V2_SRC,
        HIP_ANCHOR,
    )
    .map_err(err)?;
    let (anchor_module, anchor_object) = gpu.lab_kernel_identity(HIP_ANCHOR).map_err(err)?;
    check(
        anchor_module != PM_MODULE && anchor_object != mq6::BUNDLE_SHA256,
        "the HIP anchor must be a different object from the PM bundle",
    )?;

    let exe = std::env::current_exe().map_err(err)?;
    let env_rows: Vec<Value> = [
        "HIPFIRE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "HIPFIRE_KERNEL_CACHE",
        "FABRIC_JOB",
        "FABRIC_CARDS",
    ]
    .iter()
    .map(|k| json!([k, std::env::var(k).ok()]))
    .collect();
    let limits = domain::limits(&bdf);
    let start_snap = domain::snap(&bdf);
    log.emit(json!({"kind":"provenance","mode":"oracle","arch":gpu.arch,"bdf":bdf,
        "hip_uuid":uuid,"expect_uuid":args.expect_uuid,"kfd_node":kfd_node.node,
        "kfd_unique_id_nonzero":kfd_node.unique_id.is_some(),
        "kfd_uuid":kfd_node.uuid(),"pid":std::process::id(),"seed":args.seed,
        "source_head_claim":args.source_head,
        "corpus":args.corpus,"toolchain_pin":corpus.toolchain_pin(),
        "receipt_sha256":hit.record.receipt_sha256,"object_sha256":hit.receipt.object_sha256,
        "device_elf_sha256":hit.receipt.device_elf_sha256,"receipt_tier":hit.receipt.tier,
        "receipt_obligations":hit.receipt.obligations,
        "loaded_pm":{"module":module,"bundle_sha256":bundle,"device_elf_sha256":elf},
        "loaded_hip_anchor":{"module":anchor_module,"object_sha256":anchor_object},
        "binary_path":exe,"binary_sha256":sha(&fs::read(&exe).map_err(err)?),
        "compiled_source_sha256":sha(include_bytes!("railgun_gfx1151_owned.rs")),
        "compiled_domain_sha256":sha(include_bytes!("railgun_gfx1151_owned/domain.rs")),
        "kernel":fs::read_to_string("/proc/version").unwrap_or_default().trim(),
        "env":env_rows,
        "stream":"one designated stream (Gpu::ensure_capture_stream); all staging/poison/launch/consumers on it",
        "candidate":{"status":if args.candidate.is_some() || args.mode == "time" {"owned C->B"} else {"refused: eager-only D1 run"}}}))?;
    log.emit(
        json!({"kind":"domain_limits","limits":limits,"snapshot_at_start":start_snap.json()}),
    )?;

    // ---- change 9: optional ballast forcing the other domain.
    let mut ballast_keep = Vec::new();
    let ballast = match &args.ballast {
        Some(_) => {
            let v = carveout_ballast(&mut gpu, &bdf, &mut ballast_keep)?;
            log.emit(json!({"kind":"ballast","ballast":v}))?;
            Some(v)
        }
        None => None,
    };

    // ---- fixture: separate guarded original allocations, seeded distinct data.
    let mut rng = Rng(0x6d71_0f1e_2026_1130 ^ args.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut alloc = Alloc {
        bdf: &bdf,
        table: Vec::new(),
        start: domain::snap(&bdf),
    };
    let mut w = Vec::new();
    let mut host_w = Vec::new();
    for (i, m) in [MT, MY, MT, MT].into_iter().enumerate() {
        let bytes = gen_weight(m, &mut rng);
        w.push(alloc.tensor(&mut gpu, &format!("W{i}"), bytes.len() / 4)?);
        host_w.push(bytes);
    }
    let sets = [
        InputSet {
            x: gen_input(&mut rng),
            u: gen_input(&mut rng),
            v: gen_input(&mut rng),
        },
        InputSet {
            x: gen_input(&mut rng),
            u: gen_input(&mut rng),
            v: gen_input(&mut rng),
        },
    ];
    let wrong = gen_input(&mut rng);
    for (a, b) in [
        (&sets[0].x, &sets[1].x),
        (&sets[0].u, &sets[1].u),
        (&sets[0].v, &sets[1].v),
        (&sets[0].x, &wrong),
    ] {
        check(a != b, "A/B/wrong inputs must differ")?;
    }
    check(
        host_w.windows(2).all(|p| p[0] != p[1]),
        "W0..W3 must be distinct",
    )?;
    // Deliberate retention (I2 design §3, `PreparedHaloPmWindow` safety
    // contract): the original owners must stay live and unmoved to process
    // exit and are never freed on an unknown-quiescence outcome. A
    // `Quarantined` outcome exits the process without destructors.
    let fx: &'static Fx = Box::leak(Box::new(Fx {
        w,
        host_w,
        x: alloc.tensor(&mut gpu, "X", MAX_B * K)?,
        u: alloc.tensor(&mut gpu, "U", MAX_B * K)?,
        v: alloc.tensor(&mut gpu, "V", MAX_B * K)?,
        wrong_x: alloc.tensor(&mut gpu, "wrong_X", MAX_B * K)?,
        t: alloc.buf(&mut gpu, "T", MT)?,
        y: alloc.buf(&mut gpu, "Y", MY)?,
        ct: alloc.buf(&mut gpu, "consumer_T", MT)?,
        cy: alloc.buf(&mut gpu, "consumer_Y", MY)?,
        sets,
        wrong,
        scratch_x: alloc.tensor(&mut gpu, "scratch_X", MAX_B * K)?,
        scratch_y: alloc.tensor(&mut gpu, "scratch_Y", MAX_B * MY)?,
    }));
    let mut domain_table = alloc.table;
    let fixture_total = domain::finalize(&mut domain_table, &alloc.start, &domain::snap(&bdf));
    // Distinct original allocations, none overlapping.
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for t in fx.w.iter().chain([
        &fx.x,
        &fx.u,
        &fx.v,
        &fx.wrong_x,
        &fx.t.owner,
        &fx.y.owner,
        &fx.ct.owner,
        &fx.cy.owner,
    ]) {
        let a = gpu.railgun_probe_allocation(t.buf.as_ptr() as usize as u64)?;
        ranges.push((a.base, a.base + a.bytes));
    }
    ranges.sort();
    check(
        ranges.windows(2).all(|p| p[0].1 <= p[1].0),
        "fixture allocations overlap",
    )?;
    log.emit(
        json!({"kind":"fixture","k":K,"m_t":MT,"m_y":MY,"guard_words":GUARD,
        "weight_sha256":fx.host_w.iter().map(|b| sha(b)).collect::<Vec<_>>(),
        "x_a_sha256":sha(&words_bytes(&fx.sets[0].x)),"u_a_sha256":sha(&words_bytes(&fx.sets[0].u)),
        "v_a_sha256":sha(&words_bytes(&fx.sets[0].v)),
        "x_b_sha256":sha(&words_bytes(&fx.sets[1].x)),
        "distinct_original_allocations":ranges.len(),"domain_table":domain_table,
        "fixture_total_domain_evidence":fixture_total}),
    )?;

    // ---- program authored from the verified facts must mirror the eager launches.
    let mut bindings = Vec::new();
    for n in [1usize, 2, 8] {
        bindings.push(author_binding(&gpu, &facts, fx, n)?);
    }
    log.emit(json!({"kind":"authored_binding","bindings":bindings}))?;

    // ---- D2: the owned candidate arm (C -> B only) and the timing mode.
    let cx = owned::Ctx {
        facts: &facts,
        corpus: &corpus,
        qpath: args.out.join("quarantine.json"),
        seed: args.seed,
    };
    if args.mode == "time" {
        let cfg = owned::TimeCfg {
            arm: args.arm.clone().ok_or("--arm owned|eager required")?,
            iters: args.iters,
            rounds: args.rounds,
            warm: args.warm,
        };
        return owned::time(&mut gpu, fx, &cx, &cfg, &mut log, &args.out);
    }
    if args.candidate.is_some() {
        let mut tally = Tally::default();
        let mut controls = Vec::new();
        let mut distinct = Vec::new();
        for n in [2usize, 1, 8] {
            owned::ladder(
                &mut gpu,
                fx,
                &cx,
                n,
                &mut log,
                &mut tally,
                &mut controls,
                &mut distinct,
            )?;
        }
        let summary = json!({"status":"PASS","mode":"oracle","candidate":"owned (C->B: prepare_halo_pm_window/replay_joined)",
            "bdf":bdf,"pid":std::process::id(),"seed":args.seed,"batches":[2,1,8],
            "phases":["p0","p01","p012","full"],
            "kernarg_pool_env":std::env::var("HIPFIRE_PM4_KERNARG_POOL").ok(),
            "owned_equals_eager_same_object_and_hip_anchor_bitwise":true,
            "comparisons":tally.comparisons,"f32_words_compared":tally.words,
            "distinctness_asserted":distinct.len(),"controls_fired":controls.len(),"controls":controls,
            "domain":{"limits":domain::limits(&bdf),"table":domain_table,"fixture_total":fixture_total,
                "snapshot_start":start_snap.json(),"snapshot_end":domain::snap(&bdf).json()},
            "scope":"owned vs eager same-object vs independent HIP anchor, restored snapshot, one designated stream, GTT-only data operands"});
        fs::write(
            args.out.join("summary.json"),
            serde_json::to_vec_pretty(&summary).map_err(err)?,
        )
        .map_err(err)?;
        log.emit(json!({"kind":"summary","status":"PASS","mode":"oracle","candidate":"owned",
            "comparisons":tally.comparisons,"f32_words_compared":tally.words,"controls_fired":controls.len()}))?;
        return Ok(());
    }

    // ---- the oracle (eager side, D1).
    let mut tally = Tally::default();
    let mut controls = Vec::new();
    let mut distinct = Vec::new();
    for n in [2usize, 1, 8] {
        run_batch(
            &mut gpu,
            fx,
            n,
            &mut log,
            &mut tally,
            &mut controls,
            &mut distinct,
            args.seed,
        )?;
    }
    let end_snap = domain::snap(&bdf);
    let summary = json!({"status":"PASS","mode":"oracle","bdf":bdf,"pid":std::process::id(),
        "seed":args.seed,"batches":[1,2,8],"phases":["p0","p01","p012","full"],
        "eager_pm_equals_hip_anchor_bitwise":true,"comparisons":tally.comparisons,
        "f32_words_compared":tally.words,"distinctness_asserted":distinct.len(),
        "controls_fired":controls.len(),"controls":controls,
        "domain":{"limits":domain::limits(&bdf),"table":domain_table,"fixture_total":fixture_total,"ballast":ballast,
            "snapshot_start":start_snap.json(),"snapshot_end":end_snap.json()},
        "candidate":{"status":"refused","reason":"needs ticket C"},
        "scope":"eager same-object PM vs independent HIP anchor, restored-snapshot, single designated stream; no executor, no timing, no cache-coherence claim"});
    fs::write(
        args.out.join("summary.json"),
        serde_json::to_vec_pretty(&summary).map_err(err)?,
    )
    .map_err(err)?;
    log.emit(
        json!({"kind":"summary","status":"PASS","comparisons":tally.comparisons,
        "f32_words_compared":tally.words,"controls_fired":controls.len()}),
    )?;
    // Original owners are intentionally leaked to process exit (no candidate
    // owner exists in D1; nothing is in flight).
    drop(ballast_keep);
    Ok(())
}

fn main() {
    if let Err(failure) = run_main() {
        eprintln!("railgun_gfx1151_owned: FAIL: {failure}");
        std::process::exit(1);
    }
}
