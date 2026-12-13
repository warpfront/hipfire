// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Oracle and negative controls for long-prompt QSA prefill (Qwen4 35B-A3B geometry: selector 4 heads x 128,
//! query row stride 640, compress 4, budget 512 blocks, capacity 2051; attention 16 Q / 2 KV heads, D=256, RDNA
//! E4M3 fp8 state, 516-byte K/V rows). Everything here exercises the INCUMBENT routes (the fused selector, the
//! split score + exact filter route, the gathered PM attention); a future selector or attention candidate is
//! checked by the same `check_*` functions on the same fixtures.
//!
//! Layers, in the order the design asks for them (selector rows first):
//!
//! 1. Scores. The GPU reference is the fused selector's own per-block helper (`indexed_attention_select_score4_f32`,
//!    launched through an appended lab kernel). Every live score word must equal an independent CPU chain
//!    (per head a chained F32 FMA dot over d, `max(dot / sqrt(128), 0)`, heads summed in order from +0); inactive
//!    cells and the guard past the score rows stay poisoned.
//! 2. Ordered selection. Fused incumbent (`indexed_attention_select_batch_pm_arm(.., Hipcc)`), the split score +
//!    exact filter route and the public mirrored entry must agree byte for byte with each other first, then with an
//!    independent CPU stable ranking (integer key `bits(score) << 32 | (0xffffffff - block)`) of the GPU scores,
//!    expanded to `[R, C]` with tail and `-1` fill: all `R*C*4` bytes, the persistent mirror, and the poisoned bands.
//! 3. Attention on a frozen selection. The incumbent gathered PM route against an independent f64
//!    dequant/dot/softmax/gate over the same ordered ids (screening limits 0.08 / 0.05 / 0.09 inherited from the
//!    dense oracle), the exact per-head route as a third opinion, and a byte-exact check of the converter's decoded
//!    K/V layout against a CPU decode.
//! 4. Physical visits. Independent enumeration of each row's visited token set and each launch-relative pair's
//!    union / intersection, no future, invalid or duplicate id.
//! 5. Causality and seams. Rows before a perturbation keep their bytes; a chunk split at an arbitrary (odd) start
//!    reproduces the single-call rows; launch-relative pairing at odd `P`.
//! 6. Negative controls. Every planted mutation of the design's table must fail its NAMED assertion; the
//!    positive control and an unchanged-repeat digest run before any mutation.
//! 7. Real captures (`#[ignore]`, `QSA_LONG_FIXTURES=<dir>` of `qwen4_qsa_ctx` `QSA_LONG_FIXTURE=1` captures):
//!    the same controls on frozen per-layer operands, the pair union `u`, neighbour overlap and the incumbent's
//!    effective bandwidth.
//! 8. `#[ignore]`d `qsa_long_stage_split_table`: score-only / filter-only / fused time of the existing kernels.
//!
//! Missing hardware or a refused route is fatal.
//!
//!   cargo test -p rdna-compute --release --features lab --test qsa_long_prefill -- --nocapture
//!   QSA_LONG_FIXTURES=<dir> cargo test -p rdna-compute --release --features lab --test qsa_long_prefill -- --ignored --nocapture real_
//!   cargo test -p rdna-compute --release --features lab --test qsa_long_prefill -- --ignored --nocapture qsa_long_stage_split_table
#![cfg(feature = "lab")]

use hip_bridge::KernargBlob;
use rdna_compute::feature_flags::QsaLongArm;
use rdna_compute::qsa_long_route::{
    indexed_attention_attend_routed, indexed_attention_select_routed,
};
use rdna_compute::tensor_ops::{
    indexed_attention_attention_batch, indexed_attention_attention_batch_exact,
    indexed_attention_gathered_batch, indexed_attention_select_batch_bf16_split_arm,
    indexed_attention_select_batch_mirrored, indexed_attention_select_batch_pm_arm,
    qsa_filter_select_from_scores_lab, qsa_incumbent_select_from_scores_lab,
    reserve_qsa_bf16_split_scratch, reserve_qsa_gathered_wmma_scratch,
    IndexedAttentionAttentionBatch, IndexedAttentionSelectBatch, QsaBf16SplitArm, QsaFilterKnobs,
    QsaFromScores, QsaKvFormat, QsaSelectPmArm,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest, Sha256};
use std::sync::Arc;

const TENSOR_OPS_SRC: &str = concat!(
    include_str!("../../../kernels/src/mq_fwht256.h"),
    include_str!("../../../kernels/src/rope_yarn.h"),
    include_str!("../../../kernels/src/tensor_ops.hip")
);
const SCORES_SRC: &str = include_str!("../../../kernels/src/qsa_bf16_scores.hip");
const SCORES_MODULE: &str = "qsa_bf16_scores";
const ROWS16: &str = "indexed_attention_select_scores_rows16_bf16";
const GATHER_SRC: &str =
    include_str!("../../../kernels/src/indexed_attention_gathered_wmma.gfx1201.hip");
const GATHER_MODULE: &str = "qsa_long_gather_hipcc_twin";
const CONVERT: &str = "indexed_attention_kv_f16vb_fp8_gfx1201";
const ORACLE_MODULE: &str = "qsa_long_fused_score_oracle";
const ORACLE: &str = "qsa_long_fused_score_oracle";
/// One thread per `(row, block)` cell: the fused BF16 selector's own per-block score, same visibility rule as the
/// score kernels: `block >= b(row)` writes nothing.
const ORACLE_KERNEL: &str = r#"
extern "C" __global__ __launch_bounds__(256) void qsa_long_fused_score_oracle(
    const float* query, const __hip_bfloat16* pooled, float* scores, int rows,
    int query_row_stride, int block_count, int index_dim, int compress,
    int position_start, int score_stride) {
    const int row = (int)blockIdx.y;
    const int block = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (row >= rows || block >= block_count) return;
    if (block >= (position_start + row + 1) / compress) return;
    scores[row * score_stride + block] = indexed_attention_select_score4_f32(
        query + row * query_row_stride, pooled, block, 4, index_dim);
}
"#;

const IHEADS: usize = 4;
const IDIM: usize = 128;
const QSTRIDE: usize = (IHEADS + 1) * IDIM; // 640: [4 query heads | 1 key head] per row
const QWIDTH: usize = IHEADS * IDIM;
const C: usize = 4; // compress
const K: usize = 512; // budget blocks
const CAP: usize = K * C + C - 1; // 2051
const AH: usize = 16;
const KVH: usize = 2;
const HD: usize = 256;
const KV_ROW: usize = KVH * (HD + 2); // 516
const POISON: u8 = 0xa5;
const POISON_WORD: u32 = 0xa5a5_a5a5;
const CANARY: usize = 4096;
const HOT: u16 = 0x4100; // BF16 8.0

const MAX_ABS_OVER_MAX_REF: f64 = 0.08;
const RMS_OVER_REF_RMS: f64 = 0.05;
const WORST_ROW_RMS_REL: f64 = 0.09;
const ABS_FLOOR: f64 = 1e-6;

// ---------------------------------------------------------------------------------------------
// plain helpers

fn gpu_for_gate() -> Gpu {
    let gpu = Gpu::init().expect("QSA long-prefill qualification requires a working GPU");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "QSA long-prefill qualification is gfx1201 only (got {})",
        gpu.arch
    );
    gpu
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16_777_216.0
    }
}

fn mix(x: usize) -> u32 {
    let mut h = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 32) as u32
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f16_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// OCP E4M3 (RDNA `v_cvt_f32_fp8`), NaN for S.1111.111.
fn e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((code >> 3) & 0xf) as i32;
    let man = (code & 7) as f32;
    if exp == 15 && code & 7 == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// The wrong decode of the FNUZ mutation: bias 8 instead of 7.
fn e4m3_fnuz(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((code >> 3) & 0xf) as i32;
    let man = (code & 7) as f32;
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-7)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 8)
    }
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_i32(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}
fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}
fn bytes_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|w| u16::from_le_bytes([w[0], w[1]]))
        .collect()
}
fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

fn par_rows<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(4)
        .min(32);
    let out: Vec<std::sync::Mutex<Option<T>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                *out[i].lock().unwrap() = Some(f(i));
            });
        }
    });
    out.into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect()
}

fn poisoned(gpu: &mut Gpu, len: usize) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[len], DType::Raw)
        .expect("alloc poisoned");
    poison(gpu, &t);
    t
}
fn poison(gpu: &Gpu, t: &GpuTensor) {
    gpu.hip
        .memset(&t.buf, POISON as i32, t.byte_size())
        .expect("poison");
}
fn upload_bf16(gpu: &mut Gpu, bits: &[u16]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[bits.len().max(1)], DType::BF16)
        .expect("alloc bf16");
    if !bits.is_empty() {
        gpu.hip
            .memcpy_htod(&t.buf, &u16_bytes(bits))
            .expect("bf16 upload");
    }
    t
}
fn upload_raw(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[bytes.len().max(1)], DType::Raw)
        .expect("alloc raw");
    if !bytes.is_empty() {
        gpu.hip.memcpy_htod(&t.buf, bytes).expect("raw upload");
    }
    t
}

/// Median of 7 event-timed calls after one warm call, ms.
fn time_ms(gpu: &mut Gpu, f: &mut dyn FnMut(&mut Gpu)) -> f64 {
    let e0 = gpu.hip.event_create().expect("event");
    let e1 = gpu.hip.event_create().expect("event");
    f(gpu);
    gpu.hip.device_synchronize().expect("sync");
    let mut s = Vec::new();
    for _ in 0..7 {
        gpu.hip.event_record(&e0, None).expect("event");
        f(gpu);
        gpu.hip.event_record(&e1, None).expect("event");
        gpu.hip.event_synchronize(&e1).expect("sync");
        s.push(gpu.hip.event_elapsed_ms(&e0, &e1).expect("elapsed") as f64);
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[3]
}

// ---------------------------------------------------------------------------------------------
// named assertions

#[derive(Debug, Clone)]
struct Fail {
    name: &'static str,
    detail: String,
}
type Check = Result<(), Fail>;
fn fail<T>(name: &'static str, detail: String) -> Result<T, Fail> {
    Err(Fail { name, detail })
}

/// A planted mutation must fail `want`; any other outcome (pass or a different name) is an error of the harness.
fn must_fail(mutation: &str, want: &str, got: Check) {
    match got {
        Ok(()) => panic!(
            "negative control `{mutation}`: expected `{want}`, the checker PASSED the mutant"
        ),
        Err(f) => {
            assert_eq!(
                f.name, want,
                "negative control `{mutation}`: failed `{}` ({}) instead of `{want}`",
                f.name, f.detail
            );
            println!(
                "negative control {mutation:<44} -> {} ({})",
                f.name, f.detail
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// selector fixtures and CPU equations

#[derive(Clone, Copy, Debug)]
enum Keys {
    Dense,
    Ties,
    Zero,
    Const,
    NearTie,
    Cancel,
    /// A few blocks of huge keys: scores overflow to +inf.
    Inf,
    /// Tiny keys: products and sums land in the subnormal range.
    Subnormal,
    /// All blocks equal except `highs` distinct high blocks: the rank-k boundary sits inside a tie group.
    Cutoff(usize),
}

fn keys_bf16(kind: Keys, blocks: usize) -> Vec<u16> {
    let mut rng = Lcg(0x7d3b_91a5 ^ blocks as u64);
    let mut f = vec![0f32; blocks * IDIM];
    for block in 0..blocks {
        let h = mix(block);
        let row = &mut f[block * IDIM..(block + 1) * IDIM];
        match kind {
            Keys::Dense => {
                let neg = h % 10 == 0;
                for v in row {
                    *v = if neg {
                        -(rng.unit() + 0.01)
                    } else {
                        rng.unit() - 0.25
                    };
                }
            }
            Keys::Ties => match h % 10 {
                0..=3 => row.fill([1.0, 0.9, 0.7, 0.5][((h >> 8) % 4) as usize]),
                4 => row.iter_mut().for_each(|v| *v = -rng.unit() - 0.01),
                _ => row.iter_mut().for_each(|v| *v = rng.unit() - 0.25),
            },
            Keys::Zero => {}
            Keys::Const => row.fill(0.5),
            Keys::NearTie => {
                row.fill(0.5);
                if block % 2 == 1 {
                    row[0] = 0.503_906_25;
                }
            }
            Keys::Cancel => {
                for (d, v) in row.iter_mut().enumerate() {
                    let m = (1.0 + rng.unit()) * 2f32.powi(((d * 7 + block) & 7) as i32 - 3);
                    *v = if d % 2 == 0 { m } else { -m };
                }
            }
            Keys::Inf => {
                if h % 17 == 0 {
                    row.fill(1.0e38);
                } else {
                    row.iter_mut().for_each(|v| *v = rng.unit() - 0.25);
                }
            }
            Keys::Subnormal => row
                .iter_mut()
                .for_each(|v| *v = (rng.unit() - 0.25) * 1.0e-19),
            Keys::Cutoff(highs) => {
                // blocks [blocks-highs-8, blocks-8) distinct high; everything else one constant.
                let hi = blocks.saturating_sub(8);
                if block >= hi.saturating_sub(highs) && block < hi {
                    row.iter_mut().for_each(|v| *v = 0.8 + 0.2 * rng.unit());
                } else {
                    row.fill(0.5);
                }
            }
        }
    }
    f.into_iter().map(bf16_bits).collect()
}

/// `[rows, QSTRIDE]` query rows: 4 live heads then the row's own key head, which a selector must never read as
/// query (huge, so a stride or width slip changes the score).
fn query_rows(rows: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(0x51ca_17b3 ^ seed);
    let mut q = vec![3.0e19f32; rows * QSTRIDE];
    for r in 0..rows {
        for v in &mut q[r * QSTRIDE..r * QSTRIDE + QWIDTH] {
            *v = (rng.unit() - 0.3) * 1.7;
        }
    }
    q
}

#[derive(Clone)]
struct Sel {
    p: usize,
    r: usize,
    /// Launch complete-block count `B = (P + R) / C`.
    b: usize,
    query: Vec<f32>,
    pooled: Vec<u16>,
}
impl Sel {
    fn new(kind: Keys, p: usize, r: usize, seed: u64) -> Self {
        let b = (p + r) / C;
        Self {
            p,
            r,
            b,
            query: query_rows(r, seed),
            pooled: keys_bf16(kind, b),
        }
    }
    fn visible(&self, row: usize) -> usize {
        self.p + row + 1
    }
    fn blocks_of(&self, row: usize) -> usize {
        self.b.min(self.visible(row) / C)
    }
}

/// One cell, CPU: per head a chained F32 FMA dot over d, `max(dot / sqrt(128), 0)`, heads summed from +0.
fn cpu_score(q: &[f32], pooled: &[u16], block: usize) -> f32 {
    let scale = (IDIM as f32).sqrt();
    let key = &pooled[block * IDIM..(block + 1) * IDIM];
    let mut score = 0.0f32;
    for h in 0..IHEADS {
        let mut dot = 0.0f32;
        for d in 0..IDIM {
            dot = q[h * IDIM + d].mul_add(bf16_f32(key[d]), dot);
        }
        score += (dot / scale).max(0.0);
    }
    score
}

/// Live scores of the rows in `rows`, `[len(rows)][blocks_of(row)]`.
fn cpu_scores(s: &Sel, rows: &[usize]) -> Vec<Vec<f32>> {
    par_rows(rows.len(), |i| {
        let r = rows[i];
        let q = &s.query[r * QSTRIDE..r * QSTRIDE + QWIDTH];
        (0..s.blocks_of(r))
            .map(|b| cpu_score(q, &s.pooled, b))
            .collect()
    })
}

/// Integer rank key of the design: `bits(score) << 32 | (0xffffffff - block)`, signed zero normalized.
fn rank_key(score: f32, block: usize) -> u64 {
    let s = if score == 0.0 { 0.0f32 } else { score };
    ((s.to_bits() as u64) << 32) | (0xffff_ffffu64 - block as u64)
}

/// Winners of one row, in rank order (first `min(K, b)` by descending score, ascending block).
fn cpu_winners(scores: &[f32]) -> Vec<usize> {
    let mut keys: Vec<u64> = scores
        .iter()
        .enumerate()
        .map(|(b, &s)| rank_key(s, b))
        .collect();
    keys.sort_unstable_by(|a, b| b.cmp(a));
    keys.truncate(K.min(scores.len()));
    keys.iter()
        .map(|k| (0xffff_ffffu64 - (k & 0xffff_ffff)) as usize)
        .collect()
}

/// `[CAP]` ids: winners' tokens in rank order, the unscored tail `C*b .. v`, then -1.
fn expand_row(winners: &[usize], visible: usize, blocks: usize) -> Vec<i32> {
    let mut row = vec![-1i32; CAP];
    let mut n = 0;
    for &w in winners {
        for o in 0..C {
            if n < CAP {
                row[n] = (w * C + o) as i32;
            }
            n += 1;
        }
    }
    for t in blocks * C..visible {
        if n < CAP {
            row[n] = t as i32;
        }
        n += 1;
    }
    row
}

fn cpu_selection_row(scores: &[f32], visible: usize) -> Vec<i32> {
    // `scores` has the row's b live blocks; the row's complete blocks are floor(v / C) clamped by launch B, which is
    // `scores.len()`.
    expand_row(&cpu_winners(scores), visible, scores.len())
}

/// Tie-break reversed (descending block among equals): the planted mutant.
fn cpu_selection_row_reverse_tie(scores: &[f32], visible: usize) -> Vec<i32> {
    let mut keys: Vec<(u32, usize)> = scores
        .iter()
        .enumerate()
        .map(|(b, &s)| ((if s == 0.0 { 0.0f32 } else { s }).to_bits(), b))
        .collect();
    keys.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let w: Vec<usize> = keys.iter().take(K.min(scores.len())).map(|k| k.1).collect();
    expand_row(&w, visible, scores.len())
}

fn row_len(visible: usize) -> usize {
    (K.min(visible / C) * C + visible - (visible / C) * C).min(CAP)
}

/// Candidate `[R, CAP]` bytes against the independent CPU expansion of `scores` (live per-row blocks).
fn check_selection(s: &Sel, rows: &[usize], scores: &[Vec<f32>], cand: &[u8]) -> Check {
    if cand.len() < s.r * CAP * 4 {
        return fail(
            "sel.extent",
            format!("{} bytes < {}", cand.len(), s.r * CAP * 4),
        );
    }
    let got = bytes_i32(&cand[..s.r * CAP * 4]);
    let mut bad: Vec<(usize, &'static str, usize)> = Vec::new();
    for (i, &r) in rows.iter().enumerate() {
        let v = s.visible(r);
        let want = cpu_selection_row(&scores[i], v);
        let g = &got[r * CAP..(r + 1) * CAP];
        if g == want.as_slice() {
            continue;
        }
        let len = row_len(v);
        let first = (0..CAP).find(|&j| g[j] != want[j]).unwrap();
        let kind = if g[len..] != want[len..] {
            "sel.padding"
        } else if g[K.min(v / C) * C..len] != want[K.min(v / C) * C..len] {
            "sel.tail"
        } else {
            let mut a = g[..len].to_vec();
            let mut b = want[..len].to_vec();
            a.sort_unstable();
            b.sort_unstable();
            if a == b {
                "sel.rank_order"
            } else {
                "sel.set"
            }
        };
        bad.push((r, kind, first));
    }
    if bad.is_empty() {
        return Ok(());
    }
    // report the highest-priority class present
    for name in ["sel.padding", "sel.tail", "sel.set", "sel.rank_order"] {
        if let Some(&(row, _, first)) = bad.iter().find(|b| b.1 == name) {
            let r0 = rows.iter().position(|&x| x == row).unwrap();
            let v = s.visible(row);
            let want = cpu_selection_row(&scores[r0], v);
            return fail(
                name,
                format!(
                    "{} of {} rows differ; first row {row} rank/slot {first} got {} want {}",
                    bad.len(),
                    rows.len(),
                    got[row * CAP + first],
                    want[first]
                ),
            );
        }
    }
    unreachable!()
}

fn check_mirror(cand_mirror: &[u8], cand_sel: &[u8], s: &Sel) -> Check {
    if cand_mirror.len() < CAP * 4 + CANARY {
        return fail(
            "mirror.extent",
            "mirror allocation shorter than C*4 + canary".into(),
        );
    }
    let last = &cand_sel[(s.r - 1) * CAP * 4..s.r * CAP * 4];
    if cand_mirror[..CAP * 4] != *last {
        let g = bytes_i32(&cand_mirror[..CAP * 4]);
        let w = bytes_i32(last);
        let first = (0..CAP).find(|&j| g[j] != w[j]).unwrap();
        return fail(
            "mirror.final_row",
            format!("slot {first} got {} want {}", g[first], w[first]),
        );
    }
    if cand_mirror[CAP * 4..].iter().any(|&b| b != POISON) {
        return fail("mirror.guard", "bytes past C*4 changed".into());
    }
    Ok(())
}

fn check_guard(cand: &[u8], from: usize) -> Check {
    if cand[from..].iter().any(|&b| b != POISON) {
        return fail(
            "sel.guard",
            format!("bytes past R*C*4 (from {from}) changed"),
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// GPU selector drivers

struct SelGpu {
    query: GpuTensor,
    pooled: GpuTensor,
}
impl SelGpu {
    fn new(gpu: &mut Gpu, s: &Sel) -> Self {
        Self {
            query: gpu.upload_f32(&s.query, &[s.query.len()]).expect("query"),
            pooled: upload_bf16(gpu, &s.pooled),
        }
    }
    fn free(self, gpu: &mut Gpu) {
        gpu.free_tensor(self.query).unwrap();
        gpu.free_tensor(self.pooled).unwrap();
    }
    fn params<'a>(&'a self, s: &Sel, selected: &'a GpuTensor) -> IndexedAttentionSelectBatch<'a> {
        IndexedAttentionSelectBatch {
            query: &self.query,
            pooled: &self.pooled,
            pooled_bf16: None,
            pooled_bf16_valid_blocks: 0,
            selected,
            rows: s.r,
            query_row_stride: QSTRIDE,
            block_count: s.b,
            index_heads: IHEADS,
            index_dim: IDIM,
            budget_blocks: K,
            compress: C,
            position_start: s.p,
            capacity: CAP,
            shape_blocks: s.b.max(1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    /// `indexed_attention_select_batch_pm_arm(.., Hipcc)`: the fused one-WG-per-row selector.
    Fused,
    /// Score + exact filter trio (the production route at >= 8192 blocks for many rows).
    SplitFilter,
    /// Score + select-from-scores.
    SplitSelect,
    /// The public mirrored entry (decides by shape).
    Public,
}

struct SelOut {
    selected: Vec<u8>,
    mirror: Vec<u8>,
    persisted: bool,
}

fn run_select(gpu: &mut Gpu, sg: &SelGpu, s: &Sel, route: Route) -> SelOut {
    let selected = poisoned(gpu, s.r * CAP * 4 + CANARY);
    let mirror = poisoned(gpu, CAP * 4 + CANARY);
    let p = sg.params(s, &selected);
    let persisted = match route {
        Route::Fused => {
            indexed_attention_select_batch_pm_arm(gpu, &p, Some(&mirror), QsaSelectPmArm::Hipcc)
                .expect("fused select")
        }
        Route::SplitFilter => {
            indexed_attention_select_batch_bf16_split_arm(
                gpu,
                &p,
                Some(&mirror),
                QsaBf16SplitArm::Filter(QsaFilterKnobs::default()),
                false,
                false,
            )
            .expect("split filter select")
            .0
        }
        Route::SplitSelect => {
            indexed_attention_select_batch_bf16_split_arm(
                gpu,
                &p,
                Some(&mirror),
                QsaBf16SplitArm::Select,
                false,
                false,
            )
            .expect("split select")
            .0
        }
        Route::Public => {
            indexed_attention_select_batch_mirrored(gpu, &p, &mirror).expect("public select")
        }
    };
    gpu.hip.device_synchronize().expect("sync");
    let mut out = SelOut {
        selected: gpu.download_raw_bytes(&selected).expect("selected"),
        mirror: gpu.download_raw_bytes(&mirror).expect("mirror"),
        persisted,
    };
    if !persisted {
        // the caller's copy (`if !selection_persisted` in the production arm)
        let last = out.selected[(s.r - 1) * CAP * 4..s.r * CAP * 4].to_vec();
        out.mirror[..CAP * 4].copy_from_slice(&last);
    }
    gpu.free_tensor(selected).unwrap();
    gpu.free_tensor(mirror).unwrap();
    out
}

/// GPU score rows via the fused helper: `[R][stride]`, poisoned where the cell is not live.
fn gpu_scores(gpu: &mut Gpu, sg: &SelGpu, s: &Sel, qstride_override: Option<usize>) -> Vec<u8> {
    gpu.ensure_kernel_public(
        ORACLE_MODULE,
        &format!("{TENSOR_OPS_SRC}\n{ORACLE_KERNEL}"),
        ORACLE,
    )
    .expect("fused score oracle");
    let stride = s.b + 3;
    let bytes = s.r * stride * 4 + CANARY;
    let scores = poisoned(gpu, bytes);
    let mut args = KernargBlob::new();
    args.push_ptr(sg.query.buf.as_ptr());
    args.push_ptr(sg.pooled.buf.as_ptr());
    args.push_ptr(scores.buf.as_ptr());
    for v in [
        s.r,
        qstride_override.unwrap_or(QSTRIDE),
        s.b,
        IDIM,
        C,
        s.p,
        stride,
    ] {
        args.push_i32(v as i32);
    }
    args.pad_to(16);
    gpu.launch_kernel_blob(
        ORACLE,
        [s.b.div_ceil(256).max(1) as u32, s.r as u32, 1],
        [256, 1, 1],
        0,
        args.as_mut_slice(),
    )
    .expect("oracle launch");
    gpu.hip.device_synchronize().expect("sync");
    let out = gpu.download_raw_bytes(&scores).expect("scores");
    gpu.free_tensor(scores).unwrap();
    out
}

/// GPU scores against the CPU chain, every live cell, plus inactive-cell/guard integrity.
fn check_scores(s: &Sel, rows: &[usize], got: &[u8], cpu: &[Vec<f32>]) -> Check {
    let stride = s.b + 3;
    let w = bytes_f32(&got[..s.r * stride * 4]);
    let mut live = 0usize;
    for (i, &r) in rows.iter().enumerate() {
        let b = s.blocks_of(r);
        for blk in 0..b {
            let g = w[r * stride + blk];
            if g.to_bits() != cpu[i][blk].to_bits() {
                return fail(
                    "score.word",
                    format!(
                        "row {r} block {blk}: gpu {g:e} ({:#010x}) cpu {:e} ({:#010x})",
                        g.to_bits(),
                        cpu[i][blk],
                        cpu[i][blk].to_bits()
                    ),
                );
            }
            live += 1;
        }
        for blk in b..stride {
            if w[r * stride + blk].to_bits() != POISON_WORD {
                return fail("score.inactive", format!("row {r} block {blk} written"));
            }
        }
    }
    if got[s.r * stride * 4..].iter().any(|&b| b != POISON) {
        return fail("score.guard", "canary past the score rows changed".into());
    }
    let _ = live;
    Ok(())
}

fn all_rows(s: &Sel) -> Vec<usize> {
    (0..s.r).collect()
}

/// Rows of interest: every row when small, else boundary rows plus a stride (CPU cost control).
fn sample_rows(r: usize, want: usize) -> Vec<usize> {
    if r <= want {
        return (0..r).collect();
    }
    let mut v: Vec<usize> = (0..r).step_by((r / want).max(1)).collect();
    for x in [0, 1, 2, 3, 15, 16, 17, 255, 256, 257, r - 2, r - 1] {
        if x < r {
            v.push(x);
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

// ---------------------------------------------------------------------------------------------
// attention: fixtures, CPU references, checks

struct Layer {
    end: usize,
    keys: Vec<u8>,
    values: Vec<u8>,
    qgate: Vec<f32>,
}

fn random_kv(rng: &mut Lcg, tokens: usize) -> Vec<u8> {
    let mut out = vec![0u8; tokens * KV_ROW];
    for t in 0..tokens {
        let row = &mut out[t * KV_ROW..(t + 1) * KV_ROW];
        for c in row[..KVH * HD].iter_mut() {
            let mut code = (rng.next() >> 8) as u8;
            if code & 0x7f == 0x7f {
                code ^= 1;
            }
            // keep magnitudes moderate: exponent field <= 11
            if (code >> 3) & 0xf > 11 {
                code = (code & 0x87) | (((code >> 3) & 0x7) + 4) << 3;
            }
            *c = code;
        }
        for h in 0..KVH {
            let exp = 10 + (rng.next() % 5) as u16; // scales 2^-5 .. 2^-1 (x mantissa)
            let man = (rng.next() % 1024) as u16;
            let bits = (exp << 10) | man;
            row[KVH * HD + 2 * h..KVH * HD + 2 * h + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

fn random_layer(end: usize, rows: usize, seed: u64) -> Layer {
    let mut rng = Lcg(seed);
    let keys = random_kv(&mut rng, end);
    let values = random_kv(&mut rng, end);
    let mut qgate = vec![0f32; rows * AH * 2 * HD];
    for (i, x) in qgate.iter_mut().enumerate() {
        let v = (rng.unit() * 2.0 - 1.0) * 2.0;
        *x = if (i / HD) % 2 == 1 { v * 1.5 } else { v };
    }
    Layer {
        end,
        keys,
        values,
        qgate,
    }
}

/// Decode / address mutations of the reference (the planted attention-input mutants).
#[derive(Clone, Copy, Debug, PartialEq)]
enum DecodeMut {
    None,
    /// 516-byte row read as 512.
    Stride512,
    /// K and V scales swapped.
    SwapScales,
    /// E4M3 read as FNUZ.
    Fnuz,
    /// lane-half transpose: dims `d` and `d ^ 8` exchanged.
    HalfSwap,
    /// head offset swapped (kv head 0 reads head 1's codes).
    HeadSwap,
}

fn decode_row(row: &[u8], other: &[u8], kvh: usize, m: DecodeMut, out: &mut [f32]) {
    let (codes, scales) = row.split_at(KVH * HD);
    let scale_bytes = if m == DecodeMut::SwapScales {
        &other[KVH * HD..]
    } else {
        scales
    };
    let h = if m == DecodeMut::HeadSwap {
        1 - kvh
    } else {
        kvh
    };
    let scale = f16_f32(u16::from_le_bytes([
        scale_bytes[2 * kvh],
        scale_bytes[2 * kvh + 1],
    ]));
    for d in 0..HD {
        let dd = if m == DecodeMut::HalfSwap { d ^ 8 } else { d };
        let code = codes[h * HD + dd];
        let v = if m == DecodeMut::Fnuz {
            e4m3_fnuz(code)
        } else {
            e4m3(code)
        };
        out[d] = v * scale;
    }
}

/// f64 attention of one row for all 16 heads over `ids` (the row's ordered selection, valid ids only).
fn cpu_attention_row(l: &Layer, row: usize, ids: &[i32], v: usize, m: DecodeMut) -> Vec<f64> {
    let stride = if m == DecodeMut::Stride512 {
        512
    } else {
        KV_ROW
    };
    let toks: Vec<usize> = ids
        .iter()
        .filter(|&&t| t >= 0 && (t as usize) < v)
        .map(|&t| t as usize)
        .collect();
    let group = AH / KVH;
    let mut kd = vec![0f32; HD];
    let mut out = vec![0f64; AH * HD];
    // decode K/V once per kv head
    let mut kcache: Vec<Vec<f32>> = Vec::new();
    let mut vcache: Vec<Vec<f32>> = Vec::new();
    for kvh in 0..KVH {
        let mut kk = vec![0f32; toks.len() * HD];
        let mut vv = vec![0f32; toks.len() * HD];
        for (i, &t) in toks.iter().enumerate() {
            let kr = &l.keys[t * stride..t * stride + KV_ROW.min(l.keys.len() - t * stride)];
            let vr = &l.values[t * stride..t * stride + KV_ROW.min(l.values.len() - t * stride)];
            let kr = if kr.len() < KV_ROW {
                &l.keys[t * KV_ROW..(t + 1) * KV_ROW]
            } else {
                kr
            };
            let vr = if vr.len() < KV_ROW {
                &l.values[t * KV_ROW..(t + 1) * KV_ROW]
            } else {
                vr
            };
            decode_row(kr, vr, kvh, m, &mut kd);
            kk[i * HD..(i + 1) * HD].copy_from_slice(&kd);
            decode_row(vr, kr, kvh, m, &mut kd);
            vv[i * HD..(i + 1) * HD].copy_from_slice(&kd);
        }
        kcache.push(kk);
        vcache.push(vv);
    }
    for h in 0..AH {
        let kvh = h / group;
        let q = &l.qgate[row * AH * 2 * HD + h * 2 * HD..row * AH * 2 * HD + h * 2 * HD + HD];
        let gate =
            &l.qgate[row * AH * 2 * HD + h * 2 * HD + HD..row * AH * 2 * HD + (h + 1) * 2 * HD];
        if toks.is_empty() {
            continue;
        }
        let mut sc = vec![0f64; toks.len()];
        for i in 0..toks.len() {
            let k = &kcache[kvh][i * HD..(i + 1) * HD];
            sc[i] = q
                .iter()
                .zip(k)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>()
                / 16.0;
        }
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut den = 0f64;
        let mut acc = vec![0f64; HD];
        for i in 0..toks.len() {
            let p = (sc[i] - mx).exp();
            den += p;
            for d in 0..HD {
                acc[d] += p * vcache[kvh][i * HD + d] as f64;
            }
        }
        for d in 0..HD {
            out[h * HD + d] = acc[d] / den / (1.0 + (-(gate[d] as f64)).exp());
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct AttnMetrics {
    max_abs: f64,
    max_ref: f64,
    rms_rel: f64,
    worst_row_rel: f64,
}

fn compare_attention(got: &[f32], refs: &[(usize, Vec<f64>)]) -> Result<AttnMetrics, Fail> {
    let (mut max_abs, mut max_ref, mut se, mut sr, mut worst) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (row, want) in refs {
        let g = &got[row * AH * HD..(row + 1) * AH * HD];
        let (mut e, mut r) = (0f64, 0f64);
        for (i, (&a, &w)) in g.iter().zip(want).enumerate() {
            if !a.is_finite() {
                return fail(
                    "attn.nonfinite",
                    format!("row {row} elem {i} (head {} dim {}) = {a}", i / HD, i % HD),
                );
            }
            if !w.is_finite() {
                return fail(
                    "attn.nonfinite_ref",
                    format!(
                        "row {row} elem {i} (head {} dim {}): reference = {w}",
                        i / HD,
                        i % HD
                    ),
                );
            }
            let d = (a as f64 - w).abs();
            max_abs = max_abs.max(d);
            max_ref = max_ref.max(w.abs());
            e += d * d;
            r += w * w;
        }
        se += e;
        sr += r;
        worst = worst.max((e / r.max(1e-30)).sqrt());
    }
    Ok(AttnMetrics {
        max_abs,
        max_ref,
        rms_rel: (se / sr.max(1e-30)).sqrt(),
        worst_row_rel: worst,
    })
}

fn check_attention(got: &[f32], refs: &[(usize, Vec<f64>)]) -> Result<AttnMetrics, Fail> {
    let m = compare_attention(got, refs)?;
    if m.max_abs > MAX_ABS_OVER_MAX_REF * m.max_ref.max(ABS_FLOOR) {
        return fail(
            "attn.max_abs",
            format!(
                "{:.4e} > {} x {:.4e}",
                m.max_abs, MAX_ABS_OVER_MAX_REF, m.max_ref
            ),
        );
    }
    if m.rms_rel > RMS_OVER_REF_RMS {
        return fail("attn.rms", format!("{:.4} > {RMS_OVER_REF_RMS}", m.rms_rel));
    }
    if m.worst_row_rel > WORST_ROW_RMS_REL {
        return fail(
            "attn.worst_row",
            format!("{:.4} > {WORST_ROW_RMS_REL}", m.worst_row_rel),
        );
    }
    Ok(m)
}

fn check_attention_ok(got: &[f32], refs: &[(usize, Vec<f64>)]) -> Check {
    check_attention(got, refs).map(|_| ())
}

struct AttnGpu {
    qgate: GpuTensor,
    keys: GpuTensor,
    values: GpuTensor,
    full_capacity: usize,
}
impl AttnGpu {
    fn new(gpu: &mut Gpu, l: &Layer) -> Self {
        let full_capacity = l.end + 8;
        let mut k = l.keys.clone();
        let mut v = l.values.clone();
        k.resize(full_capacity * KV_ROW, 0);
        v.resize(full_capacity * KV_ROW, 0);
        Self {
            qgate: gpu.upload_f32(&l.qgate, &[l.qgate.len()]).expect("qgate"),
            keys: upload_raw(gpu, &k),
            values: upload_raw(gpu, &v),
            full_capacity,
        }
    }
    fn free(self, gpu: &mut Gpu) {
        for t in [self.qgate, self.keys, self.values] {
            gpu.free_tensor(t).unwrap();
        }
    }
    fn batch<'a>(
        &'a self,
        selected: &'a GpuTensor,
        output: &'a GpuTensor,
        rows: usize,
        position_start: usize,
    ) -> IndexedAttentionAttentionBatch<'a> {
        IndexedAttentionAttentionBatch {
            q_with_gate: &self.qgate,
            full_keys: &self.keys,
            full_values: &self.values,
            selected,
            output,
            rows,
            position_start,
            n_heads: AH,
            n_kv_heads: KVH,
            head_dim: HD,
            budget_blocks: K,
            compress: C,
            capacity: CAP,
            full_capacity: self.full_capacity,
            format: QsaKvFormat::Fp8,
            shape_selected: CAP,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Attn {
    GatheredPm,
    Public,
    Exact,
}

fn run_attention(
    gpu: &mut Gpu,
    ag: &AttnGpu,
    sel: &[u8],
    rows: usize,
    p: usize,
    which: Attn,
) -> Vec<f32> {
    reserve_qsa_gathered_wmma_scratch(gpu, QsaKvFormat::Fp8, KVH, ag.full_capacity)
        .expect("gather scratch");
    let selected = upload_raw(gpu, sel);
    let out = gpu.zeros(&[rows * AH * HD], DType::F32).expect("out");
    let b = ag.batch(&selected, &out, rows, p);
    match which {
        Attn::GatheredPm => indexed_attention_gathered_batch(gpu, &b, true).expect("gathered pm"),
        Attn::Public => indexed_attention_attention_batch(gpu, &b).expect("public attention"),
        Attn::Exact => indexed_attention_attention_batch_exact(gpu, &b).expect("exact attention"),
    }
    gpu.hip.device_synchronize().expect("sync");
    let got = gpu.download_f32(&out).expect("download");
    gpu.free_tensor(out).unwrap();
    gpu.free_tensor(selected).unwrap();
    got
}

fn attention_refs(
    l: &Layer,
    p: usize,
    sel: &[i32],
    rows: &[usize],
    m: DecodeMut,
) -> Vec<(usize, Vec<f64>)> {
    par_rows(rows.len(), |i| {
        let r = rows[i];
        (
            r,
            cpu_attention_row(l, r, &sel[r * CAP..(r + 1) * CAP], p + r + 1, m),
        )
    })
}

// ---------------------------------------------------------------------------------------------
// physical visits

/// Per-row visit check: every id valid, below the row's visible end, no duplicate; returns the token count.
fn check_row_ids(row: &[i32], visible: usize, full_capacity: usize) -> Result<usize, Fail> {
    let mut seen = std::collections::HashSet::new();
    let mut n = 0;
    let mut ended = false;
    for (slot, &t) in row.iter().enumerate() {
        if t < 0 {
            ended = true;
            continue;
        }
        if ended {
            return fail("visit.hole", format!("slot {slot} live after -1 fill"));
        }
        if t as usize >= visible {
            return fail(
                "visit.future",
                format!("slot {slot} id {t} >= visible {visible}"),
            );
        }
        if t as usize >= full_capacity {
            return fail(
                "visit.invalid",
                format!("slot {slot} id {t} >= capacity {full_capacity}"),
            );
        }
        if !seen.insert(t) {
            return fail("visit.duplicate", format!("slot {slot} id {t} repeated"));
        }
        n += 1;
    }
    Ok(n)
}

#[derive(Default, Clone, Copy, Debug)]
struct PairStat {
    len_a: usize,
    len_b: usize,
    union: usize,
    inter: usize,
}

/// Launch-relative pairs (`r >> 1`) over `[rows, CAP]` ids; `A` is the even row, `B` the odd one. Independent of the
/// device: two enumerations (hash set and sorted merge) must agree.
fn pair_stats(sel: &[i32], rows: usize) -> Vec<PairStat> {
    (0..rows.div_ceil(2))
        .map(|i| {
            let a: Vec<i32> = sel[2 * i * CAP..(2 * i + 1) * CAP]
                .iter()
                .copied()
                .filter(|&t| t >= 0)
                .collect();
            let b: Vec<i32> = if 2 * i + 1 < rows {
                sel[(2 * i + 1) * CAP..(2 * i + 2) * CAP]
                    .iter()
                    .copied()
                    .filter(|&t| t >= 0)
                    .collect()
            } else {
                Vec::new()
            };
            let set_a: std::collections::HashSet<i32> = a.iter().copied().collect();
            let inter_hash = b.iter().filter(|t| set_a.contains(t)).count();
            let (mut sa, mut sb) = (a.clone(), b.clone());
            sa.sort_unstable();
            sb.sort_unstable();
            let (mut x, mut y, mut inter_merge) = (0, 0, 0);
            while x < sa.len() && y < sb.len() {
                match sa[x].cmp(&sb[y]) {
                    std::cmp::Ordering::Less => x += 1,
                    std::cmp::Ordering::Greater => y += 1,
                    std::cmp::Ordering::Equal => {
                        inter_merge += 1;
                        x += 1;
                        y += 1;
                    }
                }
            }
            assert_eq!(
                inter_hash, inter_merge,
                "pair {i}: intersection enumerations disagree"
            );
            PairStat {
                len_a: a.len(),
                len_b: b.len(),
                union: a.len() + b.len() - inter_hash,
                inter: inter_hash,
            }
        })
        .collect()
}

/// Union visits of a pair: A's visit sequence in physical id order, then B-only in physical order. `mask_a_from_b`
/// is the planted leak: A visits the union.
fn pair_visit_lists(a: &[i32], b: &[i32], mask_a_from_b: bool) -> (Vec<i32>, Vec<i32>) {
    let mut sa: Vec<i32> = a.iter().copied().filter(|&t| t >= 0).collect();
    let sb: Vec<i32> = b.iter().copied().filter(|&t| t >= 0).collect();
    sa.sort_unstable();
    let set_a: std::collections::HashSet<i32> = sa.iter().copied().collect();
    let mut b_only: Vec<i32> = sb.iter().copied().filter(|t| !set_a.contains(t)).collect();
    b_only.sort_unstable();
    if mask_a_from_b {
        sa.extend(b_only.iter().copied());
        sa.sort_unstable();
    }
    (sa, b_only)
}

/// Phase I visits of row A must be exactly A's set, once each, independent of B.
fn check_pair_visits(a: &[i32], b: &[i32], va: usize, mask_a_from_b: bool) -> Check {
    let (visit_a, _) = pair_visit_lists(a, b, mask_a_from_b);
    let want: std::collections::BTreeSet<i32> = a.iter().copied().filter(|&t| t >= 0).collect();
    let got: std::collections::BTreeSet<i32> = visit_a.iter().copied().collect();
    if visit_a.len() != got.len() {
        return fail("visit.duplicate", "A visited a token twice".into());
    }
    if got != want {
        let extra = got.difference(&want).next().copied();
        return fail("visit.mask", format!("A visit set differs from its own selection (first extra {extra:?}, A sees tokens < {va})"));
    }
    if let Some(&t) = got.iter().find(|&&t| t as usize >= va) {
        return fail(
            "visit.future",
            format!("A visits token {t} >= its visible end {va}"),
        );
    }
    Ok(())
}

/// K F16 / block-transposed V bytes of the converter against a CPU decode. First offender is reported by
/// token / head / dim.
fn check_converter(k16: &[u8], vb16: &[u8], l: &Layer, tokens: usize, m: DecodeMut) -> Check {
    let width = KVH * HD;
    let stride = if m == DecodeMut::Stride512 {
        512
    } else {
        KV_ROW
    };
    let mut kd = vec![0f32; HD];
    for t in 0..tokens {
        for h in 0..KVH {
            let kr = &l.keys[t * stride..t * stride + KV_ROW.min(l.keys.len() - t * stride)];
            let vr = &l.values[t * stride..t * stride + KV_ROW.min(l.values.len() - t * stride)];
            let kr = if kr.len() < KV_ROW {
                &l.keys[t * KV_ROW..(t + 1) * KV_ROW]
            } else {
                kr
            };
            let vr = if vr.len() < KV_ROW {
                &l.values[t * KV_ROW..(t + 1) * KV_ROW]
            } else {
                vr
            };
            decode_row(kr, vr, h, m, &mut kd);
            for d in 0..HD {
                let want = kd[d] as f64;
                let off = (t * width + h * HD + d) * 2;
                let got = f16_f32(u16::from_le_bytes([k16[off], k16[off + 1]])) as f64;
                // CPU decode rounded to F16 as the converter does
                if (got - want).abs() > want.abs() * 1.0e-3 + 1e-9 {
                    return fail(
                        "decode.k16",
                        format!("token {t} head {h} dim {d}: got {got:e} want {want:e}"),
                    );
                }
            }
            decode_row(vr, kr, h, m, &mut kd);
            for d in 0..HD {
                let want = kd[d] as f64;
                let off = (((t >> 2) * width + h * HD + d) * 4 + (t & 3)) * 2;
                let got = f16_f32(u16::from_le_bytes([vb16[off], vb16[off + 1]])) as f64;
                if (got - want).abs() > want.abs() * 1.0e-3 + 1e-9 {
                    return fail(
                        "decode.vb16",
                        format!("token {t} head {h} dim {d}: got {got:e} want {want:e}"),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Run the hipcc converter twin on the layer and read back K F16 / V block-transposed bytes.
fn gpu_converter(gpu: &mut Gpu, ag: &AttnGpu, tokens: usize) -> (Vec<u8>, Vec<u8>) {
    gpu.ensure_kernel_public(GATHER_MODULE, GATHER_SRC, CONVERT)
        .expect("converter twin");
    let width = KVH * HD;
    let k16 = poisoned(gpu, tokens * width * 2);
    let vbytes = tokens.div_ceil(4) * 4 * width * 2;
    let vb16 = poisoned(gpu, vbytes);
    let mut args = KernargBlob::new();
    args.push_ptr(ag.keys.buf.as_ptr());
    args.push_ptr(ag.values.buf.as_ptr());
    args.push_ptr(k16.buf.as_ptr());
    args.push_ptr(vb16.buf.as_ptr());
    args.push_i32(tokens as i32);
    args.push_i32(KVH as i32);
    args.pad_to(16);
    gpu.launch_kernel_blob(
        CONVERT,
        [tokens as u32, KVH as u32, 1],
        [256, 1, 1],
        0,
        args.as_mut_slice(),
    )
    .expect("converter launch");
    gpu.hip.device_synchronize().expect("sync");
    let out = (
        gpu.download_raw_bytes(&k16).unwrap(),
        gpu.download_raw_bytes(&vb16).unwrap(),
    );
    gpu.free_tensor(k16).unwrap();
    gpu.free_tensor(vb16).unwrap();
    out
}

// ---------------------------------------------------------------------------------------------
// selector tests

/// Shapes: launch geometry `(P, R)` with the interesting partitions of the design table.
fn selector_cases() -> Vec<(Keys, usize, usize)> {
    vec![
        (Keys::Dense, 0, 37),
        (Keys::Dense, 2000, 100), // v crosses 2048..2052
        (Keys::Ties, 2040, 20),
        (Keys::Dense, 8189, 16), // odd start, 8193 boundary
        (Keys::Ties, 8191, 9),
        (Keys::Const, 4096, 255),
        (Keys::Dense, 4097, 256),
        (Keys::Ties, 4097, 257),
        (Keys::Zero, 3001, 33),
        (Keys::NearTie, 6000, 48),
        (Keys::Cancel, 6001, 31),
        (Keys::Inf, 5000, 17),
        (Keys::Subnormal, 5001, 18),
        (Keys::Cutoff(3), 5003, 12),
        (Keys::Cutoff(1), 4103, 16),
        (Keys::Dense, 1020, 513),  // all blocks chosen, permuted by score
        (Keys::Ties, 4090, 1030),  // leaf list odd counts (>= 1024-block region)
        (Keys::Dense, 16383, 17),  // v = 16384..16400: the 4096-block pooled boundary region
        (Keys::Const, 4090, 30),   // all-way tie across the 1023/1024-block leaf boundary
        (Keys::Ties, 8185, 20),    // v crosses 8192 / 8193 / 8196 (2048 and 2049 blocks)
        (Keys::Ties, 32000, 800), // 8200 blocks, > 256 rows: the public route is the split filter (8192-block crossover)
        (Keys::Dense, 32767, 300), // odd start, 8192 blocks, > 256 rows
    ]
}

#[test]
fn selector_scores_match_cpu_fma_and_inactive_cells_stay_poisoned() {
    let mut gpu = gpu_for_gate();
    for (kind, p, r) in selector_cases() {
        let s = Sel::new(kind, p, r, (p * 31 + r) as u64);
        let sg = SelGpu::new(&mut gpu, &s);
        let rows = sample_rows(s.r, 40);
        let cpu = cpu_scores(&s, &rows);
        let got = gpu_scores(&mut gpu, &sg, &s, None);
        check_scores(&s, &rows, &got, &cpu)
            .unwrap_or_else(|f| panic!("{kind:?} P={p} R={r}: {f:?}"));
        sg.free(&mut gpu);
    }
}

#[test]
fn selector_routes_agree_and_match_the_independent_cpu_ranking() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32832)
        .expect("split scratch reservation");
    for (kind, p, r) in selector_cases() {
        let s = Sel::new(kind, p, r, (p * 31 + r) as u64);
        let sg = SelGpu::new(&mut gpu, &s);
        let label = format!("{kind:?} P={p} R={r} B={}", s.b);
        // positive control + unchanged-repeat digest BEFORE any comparison to a mutant
        let fused = run_select(&mut gpu, &sg, &s, Route::Fused);
        let fused2 = run_select(&mut gpu, &sg, &s, Route::Fused);
        assert_eq!(
            digest(&fused.selected),
            digest(&fused2.selected),
            "{label}: repeat digest (fused)"
        );
        let split = run_select(&mut gpu, &sg, &s, Route::SplitFilter);
        let split_sel = run_select(&mut gpu, &sg, &s, Route::SplitSelect);
        let public = run_select(&mut gpu, &sg, &s, Route::Public);
        for (name, o) in [
            ("split filter", &split),
            ("split select", &split_sel),
            ("public", &public),
        ] {
            assert_eq!(
                fused.selected, o.selected,
                "{label}: {name} route differs from the fused incumbent (all R*C*4 bytes)"
            );
            assert_eq!(fused.mirror, o.mirror, "{label}: {name} mirror differs");
        }
        // CPU ranking of the GPU's own scores (all rows)
        let sc = gpu_scores(&mut gpu, &sg, &s, None);
        let stride = s.b + 3;
        let w = bytes_f32(&sc[..s.r * stride * 4]);
        let rows = all_rows(&s);
        let scores: Vec<Vec<f32>> = rows
            .iter()
            .map(|&r| w[r * stride..r * stride + s.blocks_of(r)].to_vec())
            .collect();
        check_selection(&s, &rows, &scores, &fused.selected)
            .unwrap_or_else(|f| panic!("{label}: {f:?}"));
        check_guard(&fused.selected, s.r * CAP * 4).unwrap_or_else(|f| panic!("{label}: {f:?}"));
        check_mirror(&fused.mirror, &fused.selected, &s)
            .unwrap_or_else(|f| panic!("{label}: {f:?}"));
        for row in 0..s.r {
            check_row_ids(
                &bytes_i32(&fused.selected)[row * CAP..(row + 1) * CAP],
                s.visible(row),
                usize::MAX,
            )
            .unwrap_or_else(|f| panic!("{label} row {row}: {f:?}"));
        }
        // CPU scores agree with the GPU helper on the checked rows (the independent equation)
        let cr = sample_rows(s.r, 24);
        let cpu = cpu_scores(&s, &cr);
        for (i, &row) in cr.iter().enumerate() {
            for b in 0..s.blocks_of(row) {
                assert_eq!(
                    cpu[i][b].to_bits(),
                    scores[row][b].to_bits(),
                    "{label}: cpu vs gpu score row {row} block {b}"
                );
            }
        }
        sg.free(&mut gpu);
    }
}

// ---------------------------------------------------------------------------------------------
// attention + visits tests

fn attention_case(gpu: &mut Gpu, p: usize, r: usize, seed: u64) {
    let s = Sel::new(Keys::Dense, p, r, seed);
    let end = p + r;
    let layer = random_layer(end, r, seed ^ 0xabc);
    let sg = SelGpu::new(gpu, &s);
    let sel = run_select(gpu, &sg, &s, Route::Fused);
    let ids = bytes_i32(&sel.selected[..r * CAP * 4]);
    let ag = AttnGpu::new(gpu, &layer);
    let rows = sample_rows(r, 24);
    let refs = attention_refs(&layer, p, &ids, &rows, DecodeMut::None);
    let pm = run_attention(
        gpu,
        &ag,
        &sel.selected[..r * CAP * 4],
        r,
        p,
        Attn::GatheredPm,
    );
    let pm2 = run_attention(
        gpu,
        &ag,
        &sel.selected[..r * CAP * 4],
        r,
        p,
        Attn::GatheredPm,
    );
    assert_eq!(
        digest(&f32_bytes(&pm)),
        digest(&f32_bytes(&pm2)),
        "P={p} R={r}: gathered repeat digest"
    );
    let m = check_attention(&pm, &refs)
        .unwrap_or_else(|f| panic!("P={p} R={r}: gathered PM vs f64: {f:?}"));
    println!(
        "attention P={p} R={r}: gathered-PM vs f64 max_abs {:.3e} (max|ref| {:.3e}) rms_rel {:.4} worst_row {:.4}",
        m.max_abs, m.max_ref, m.rms_rel, m.worst_row_rel
    );
    let exact = run_attention(gpu, &ag, &sel.selected[..r * CAP * 4], r, p, Attn::Exact);
    let me = check_attention(&exact, &refs)
        .unwrap_or_else(|f| panic!("P={p} R={r}: exact per-head vs f64: {f:?}"));
    println!(
        "attention P={p} R={r}: exact per-head vs f64 max_abs {:.3e} rms_rel {:.4}",
        me.max_abs, me.rms_rel
    );
    let public = run_attention(gpu, &ag, &sel.selected[..r * CAP * 4], r, p, Attn::Public);
    check_attention_ok(&public, &refs)
        .unwrap_or_else(|f| panic!("P={p} R={r}: public attention vs f64: {f:?}"));
    // visits: every row's ids valid; pair stats via two enumerations
    for row in 0..r {
        check_row_ids(
            &ids[row * CAP..(row + 1) * CAP],
            s.visible(row),
            ag.full_capacity,
        )
        .unwrap_or_else(|f| panic!("row {row}: {f:?}"));
    }
    let _ = pair_stats(&ids, r);
    // converter layout against the CPU decode (all tokens of the prefix)
    let (k16, vb16) = gpu_converter(gpu, &ag, end);
    check_converter(&k16, &vb16, &layer, end, DecodeMut::None)
        .unwrap_or_else(|f| panic!("P={p} R={r}: {f:?}"));
    ag.free(gpu);
    sg.free(gpu);
}

#[test]
fn incumbent_attention_matches_the_high_precision_reference_on_the_real_selection() {
    let mut gpu = gpu_for_gate();
    for (p, r, seed) in [
        (0, 64, 1u64),
        (2040, 40, 2),
        (5001, 33, 3),
        (4097, 130, 4),
        (8189, 24, 5),
        (512, 640, 6),
    ] {
        attention_case(&mut gpu, p, r, seed);
    }
}

// ---------------------------------------------------------------------------------------------
// routed `select-set-pair` arm (S1 scorer -> S2 set emit -> F2 paired-union FP8 attention)

/// Reference of the pair arm against the independent f64 evaluation on the ids it actually selected: the dense
/// route's measured 0.042 for `max_abs / max|ref|` (F2's 27 real captures measure at most 0.0279 on its own row
/// sample; denser row samples reach about 0.045). The hard assertion is the inherited screening limit; a capture
/// above the dense route's figure is reported (`over_dense`), not failed, and the long-context KLD arbitrates it.
const PAIR_DENSE_MAX_ABS_OVER_MAX_REF: f64 = 0.042;
const PAIR_RMS_REL: f64 = 0.02;

struct Routed {
    selected: Vec<u8>,
    mirror: Vec<u8>,
    out: Vec<f32>,
    pair: bool,
    persisted: bool,
}

/// `indexed_attention_select_routed` then `indexed_attention_attend_routed` of one launch under lab arm `arm`
/// (the production call order of the layer), selected / mirror / attention output downloaded.
fn run_routed(
    gpu: &mut Gpu,
    sg: &SelGpu,
    s: &Sel,
    ag: &AttnGpu,
    arm: Option<QsaLongArm>,
) -> Routed {
    Arc::make_mut(&mut gpu.flags).qwen4_qsa_long_arm = arm;
    reserve_qsa_gathered_wmma_scratch(gpu, QsaKvFormat::Fp8, KVH, ag.full_capacity)
        .expect("gather scratch");
    let selected = poisoned(gpu, s.r * CAP * 4 + CANARY);
    let mirror = poisoned(gpu, CAP * 4 + CANARY);
    let out = gpu.zeros(&[s.r * AH * HD], DType::F32).expect("out");
    let params = sg.params(s, &selected);
    let attention = ag.batch(&selected, &out, s.r, s.p);
    let routed =
        indexed_attention_select_routed(gpu, &params, &attention, &mirror).expect("routed select");
    indexed_attention_attend_routed(gpu, &attention, None, routed.pair_attention)
        .expect("routed attention");
    gpu.hip.device_synchronize().expect("sync");
    let mut got = Routed {
        selected: gpu.download_raw_bytes(&selected).expect("selected"),
        mirror: gpu.download_raw_bytes(&mirror).expect("mirror"),
        out: gpu.download_f32(&out).expect("out"),
        pair: routed.pair_attention,
        persisted: routed.mirror_written,
    };
    if !got.persisted {
        // the caller's copy (`if !selection_persisted` in the production arm)
        let last = got.selected[(s.r - 1) * CAP * 4..s.r * CAP * 4].to_vec();
        got.mirror[..CAP * 4].copy_from_slice(&last);
    }
    for t in [selected, mirror, out] {
        gpu.free_tensor(t).unwrap();
    }
    Arc::make_mut(&mut gpu.flags).qwen4_qsa_long_arm = None;
    got
}

/// The routed pair arm on one launch against the routed incumbent arm: the same selected SETS (final row and mirror
/// in the incumbent's bytes, nothing written past the rows), the pair attention within the f64 bounds on the ids it
/// read, deterministic on a repeat, and the default policy (unset) equal to the pair arm, with the `select` arm keeping the incumbent's attention bytes.
/// `cap_selected` / `cap_mirror` are a frozen capture's bytes (real runs).
#[allow(clippy::too_many_arguments)]
fn pair_route_case(
    gpu: &mut Gpu,
    s: &Sel,
    layer: &Layer,
    label: &str,
    cap: Option<(&[u8], &[u8])>,
    arows: usize,
) -> (AttnMetrics, AttnMetrics) {
    let (p, r) = (s.p, s.r);
    let sg = SelGpu::new(gpu, s);
    let ag = AttnGpu::new(gpu, layer);
    let inc = run_routed(gpu, &sg, s, &ag, Some(QsaLongArm::Incumbent));
    let exact = run_routed(gpu, &sg, s, &ag, Some(QsaLongArm::Select));
    let dflt = run_routed(gpu, &sg, s, &ag, None);
    let pair = run_routed(gpu, &sg, s, &ag, Some(QsaLongArm::SelectSetPair));
    let pair2 = run_routed(gpu, &sg, s, &ag, Some(QsaLongArm::SelectSetPair));
    let n = r * CAP * 4;
    assert!(
        pair.pair && pair2.pair,
        "{label}: the pair arm did not take the qualified shape"
    );
    assert!(
        !inc.pair && !exact.pair,
        "{label}: incumbent / select took the pair attention"
    );
    assert!(
        dflt.pair,
        "{label}: the default policy did not take the pair attention"
    );
    assert!(
        pair.persisted,
        "{label}: the pair arm did not report the mirror written"
    );
    // `select` = the exact selector arm: the incumbent's selection and attention bytes
    assert_eq!(
        exact.selected[..n],
        inc.selected[..n],
        "{label}: select arm selection bytes"
    );
    assert_eq!(
        digest(&f32_bytes(&exact.out)),
        digest(&f32_bytes(&inc.out)),
        "{label}: select arm attention bytes"
    );
    // default policy = the pair arm
    assert_eq!(
        dflt.selected[..n],
        pair.selected[..n],
        "{label}: default policy selection bytes"
    );
    assert_eq!(
        digest(&f32_bytes(&dflt.out)),
        digest(&f32_bytes(&pair.out)),
        "{label}: default policy attention bytes"
    );
    // selection: the incumbent's sets in ascending id, final row + mirror in the incumbent's bytes
    let want_sets = to_set_form(&inc.selected, r);
    assert_eq!(
        pair.selected[..(r - 1) * CAP * 4],
        want_sets[..(r - 1) * CAP * 4],
        "{label}: pair-arm rows are not the incumbent's sets in ascending id"
    );
    check_final_row(&pair.selected[(r - 1) * CAP * 4..n], &inc.selected, s)
        .unwrap_or_else(|f| panic!("{label}: {f:?}"));
    assert_eq!(
        pair.mirror, inc.mirror,
        "{label}: mirror bytes (and the canary past it)"
    );
    assert!(
        pair.selected[n..].iter().all(|&x| x == POISON),
        "{label}: wrote past the selected rows"
    );
    if let Some((cap_selected, cap_mirror)) = cap {
        assert_eq!(
            inc.selected[..n],
            cap_selected[..n],
            "{label}: routed incumbent selection vs the captured one"
        );
        assert_eq!(
            pair.mirror[..CAP * 4],
            cap_mirror[..CAP * 4],
            "{label}: pair mirror vs the captured mirror"
        );
        assert_eq!(
            pair.selected[..(r - 1) * CAP * 4],
            to_set_form(cap_selected, r)[..(r - 1) * CAP * 4],
            "{label}: pair rows vs the captured selection's sets"
        );
    }
    // attention: deterministic, and inside the f64 bounds on the ids the pair arm itself selected
    assert_eq!(
        digest(&f32_bytes(&pair.out)),
        digest(&f32_bytes(&pair2.out)),
        "{label}: repeat digest of the pair arm"
    );
    let ids = bytes_i32(&pair.selected[..n]);
    let rows = sample_rows(r, arows);
    let refs = attention_refs(layer, p, &ids, &rows, DecodeMut::None);
    let mp = compare_attention(&pair.out, &refs).unwrap_or_else(|f| panic!("{label}: pair: {f:?}"));
    let inc_ids = bytes_i32(&inc.selected[..n]);
    let inc_refs = attention_refs(layer, p, &inc_ids, &rows, DecodeMut::None);
    let mi = compare_attention(&inc.out, &inc_refs)
        .unwrap_or_else(|f| panic!("{label}: incumbent: {f:?}"));
    // The kernel's own arithmetic law (E4M3 Q per head, F16 P and V, four-wave partitions) evaluated in f64 on the
    // ids the arm selected: tight on any data, so a visit, address or decode fault shows on synthetic rows too.
    let lrows = sample_rows(r, 16);
    let law = candidate_refs(layer, p, &ids, &lrows, LAW);
    check_law(&pair.out, &law)
        .unwrap_or_else(|f| panic!("{label}: pair vs its arithmetic law: {f:?}"));
    // The f64 bounds hold on real captures only: random-code synthetic softmaxes amplify the E4M3 Q law (the same
    // reason the incumbent oracle enforces its screening limits on the real captures).
    if cap.is_some() {
        assert!(
            mp.max_abs <= MAX_ABS_OVER_MAX_REF * mp.max_ref.max(ABS_FLOOR),
            "{label}: pair max_abs/max|ref| {:.4} > {MAX_ABS_OVER_MAX_REF}",
            mp.max_abs / mp.max_ref
        );
        assert!(
            mp.rms_rel <= PAIR_RMS_REL && mp.worst_row_rel <= WORST_ROW_RMS_REL,
            "{label}: pair rms_rel {:.4} (ceiling {PAIR_RMS_REL}) worst_row {:.4} (ceiling {WORST_ROW_RMS_REL})",
            mp.rms_rel,
            mp.worst_row_rel
        );
    }
    println!(
        "{label}: routed select-set-pair vs f64 ({} rows): max_abs/max|ref| {:.4} rms_rel {:.5} worst_row {:.4} | incumbent max_abs/max|ref| {:.4} rms_rel {:.5}",
        rows.len(),
        mp.max_abs / mp.max_ref,
        mp.rms_rel,
        mp.worst_row_rel,
        mi.max_abs / mi.max_ref,
        mi.rms_rel
    );
    ag.free(gpu);
    sg.free(gpu);
    (mp, mi)
}

#[test]
fn routed_pair_arm_selects_the_incumbent_sets_and_attends_within_the_f64_bounds() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    // (keys, P, R): the qualified shape needs a context past 2051 tokens and at least 512 rows; odd starts and an
    // odd row count (the pair engine's single final row) are included.
    for (i, (kind, p, r)) in [
        (Keys::Dense, 0usize, 2052usize),
        (Keys::Dense, 4096, 600),
        (Keys::Ties, 4097, 701),
        (Keys::Dense, 8189, 520),
        (Keys::Ties, 12288, 1024),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = 0x9a1d + i as u64;
        let s = Sel::new(kind, p, r, seed);
        let layer = random_layer(p + r, r, seed ^ 0xabc);
        pair_route_case(
            &mut gpu,
            &s,
            &layer,
            &format!("pair route P={p} R={r}"),
            None,
            24,
        );
    }
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES"]
fn real_routed_pair_arm_on_captures() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    let (mut worst_abs, mut worst_rms, mut over_dense, mut n) = (0f64, 0f64, 0usize, 0usize);
    for dir in fixture_dirs() {
        let cap = load_capture(&dir);
        let (p, r) = (cap.p, cap.r);
        let s = Sel {
            p,
            r,
            b: cap.b,
            query: cap.index.clone(),
            pooled: cap.pooled.clone(),
        };
        let layer = Layer {
            end: p + r,
            keys: cap.keys.clone(),
            values: cap.values.clone(),
            qgate: cap.qgate.clone(),
        };
        let (mp, mi) = pair_route_case(
            &mut gpu,
            &s,
            &layer,
            &format!("{} P={p} R={r}", cap.name),
            Some((&cap.selected, &cap.new_mirror)),
            48,
        );
        worst_abs = worst_abs.max(mp.max_abs / mp.max_ref);
        worst_rms = worst_rms.max(mp.rms_rel);
        n += 1;
        let over = mp.max_abs / mp.max_ref > PAIR_DENSE_MAX_ABS_OVER_MAX_REF;
        over_dense += usize::from(over);
        println!(
            "RESULT {} P={p} R={r} pair_max_abs_over_max_ref={:.4} over_dense={over} pair_rms_rel={:.5} incumbent_max_abs_over_max_ref={:.4} incumbent_rms_rel={:.5}",
            cap.name,
            mp.max_abs / mp.max_ref,
            mp.rms_rel,
            mi.max_abs / mi.max_ref,
            mi.rms_rel
        );
    }
    println!("worst over captures: pair max_abs/max|ref| {worst_abs:.4}, rms_rel {worst_rms:.5}; {over_dense} of {n} above the dense route's {PAIR_DENSE_MAX_ABS_OVER_MAX_REF}");
}

#[test]
fn pair_union_enumerations_are_independent_and_leak_free() {
    let mut gpu = gpu_for_gate();
    let s = Sel::new(Keys::Ties, 8189, 64, 9);
    let sg = SelGpu::new(&mut gpu, &s);
    let sel = run_select(&mut gpu, &sg, &s, Route::Fused);
    let ids = bytes_i32(&sel.selected[..s.r * CAP * 4]);
    let stats = pair_stats(&ids, s.r);
    for (i, st) in stats.iter().enumerate() {
        assert_eq!(st.union, st.len_a + st.len_b - st.inter, "pair {i}");
        let a = &ids[2 * i * CAP..(2 * i + 1) * CAP];
        let b = &ids[(2 * i + 1) * CAP..(2 * i + 2) * CAP];
        check_pair_visits(a, b, s.visible(2 * i), false)
            .unwrap_or_else(|f| panic!("pair {i}: {f:?}"));
    }
    sg.free(&mut gpu);
}

// ---------------------------------------------------------------------------------------------
// causality and seams

#[test]
fn causality_and_chunk_seams_on_the_incumbent() {
    let mut gpu = gpu_for_gate();
    // selector: perturb the future, and later queries
    let (p, r) = (4097usize, 130usize);
    let s = Sel::new(Keys::Ties, p, r, 21);
    let sg = SelGpu::new(&mut gpu, &s);
    let base = run_select(&mut gpu, &sg, &s, Route::Fused);
    let r0 = 57usize;
    let first_future_block = (p + r0 + 1) / C;
    let mut s2 = s.clone();
    for b in first_future_block..s.b {
        s2.pooled[b * IDIM..(b + 1) * IDIM].fill(HOT);
    }
    for row in r0 + 1..r {
        for v in &mut s2.query[row * QSTRIDE..row * QSTRIDE + QWIDTH] {
            *v = -*v + 0.37;
        }
    }
    let sg2 = SelGpu::new(&mut gpu, &s2);
    let pert = run_select(&mut gpu, &sg2, &s2, Route::Fused);
    assert_eq!(
        &base.selected[..(r0 + 1) * CAP * 4],
        &pert.selected[..(r0 + 1) * CAP * 4],
        "selector: rows <= {r0} changed when only future pooled blocks / later queries changed"
    );
    assert_ne!(
        &base.selected[(r0 + 1) * CAP * 4..r * CAP * 4],
        &pert.selected[(r0 + 1) * CAP * 4..r * CAP * 4],
        "perturbation had no effect on later rows (vacuous control)"
    );
    // chunk seam at an odd start: [P, R) in one call == (P, R1) + (P + R1, R2)
    let r1 = 53usize;
    for route in [Route::Fused, Route::Public] {
        let whole = run_select(&mut gpu, &sg, &s, route);
        let ba = (p + r1) / C;
        let s_a = Sel {
            p,
            r: r1,
            b: ba,
            query: s.query[..r1 * QSTRIDE].to_vec(),
            pooled: s.pooled[..ba * IDIM].to_vec(),
        };
        let s_b = Sel {
            p: p + r1,
            r: r - r1,
            b: s.b,
            query: s.query[r1 * QSTRIDE..].to_vec(),
            pooled: s.pooled.clone(),
        };
        let (ga, gb) = (SelGpu::new(&mut gpu, &s_a), SelGpu::new(&mut gpu, &s_b));
        let oa = run_select(&mut gpu, &ga, &s_a, route);
        let ob = run_select(&mut gpu, &gb, &s_b, route);
        assert_eq!(
            &whole.selected[..r1 * CAP * 4],
            &oa.selected[..r1 * CAP * 4],
            "{route:?}: seam first chunk rows"
        );
        assert_eq!(
            &whole.selected[r1 * CAP * 4..r * CAP * 4],
            &ob.selected[..(r - r1) * CAP * 4],
            "{route:?}: seam second chunk rows"
        );
        assert_eq!(
            &whole.mirror[..CAP * 4],
            &ob.mirror[..CAP * 4],
            "{route:?}: final mirror after the split equals the single call"
        );
        ga.free(&mut gpu);
        gb.free(&mut gpu);
    }
    sg2.free(&mut gpu);
    sg.free(&mut gpu);

    // attention: future K/V and later queries must not change earlier rows; chunk split reproduces rows
    let (p, r) = (2049usize, 70usize);
    let s = Sel::new(Keys::Dense, p, r, 23);
    let layer = random_layer(p + r, r, 24);
    let sg = SelGpu::new(&mut gpu, &s);
    let sel = run_select(&mut gpu, &sg, &s, Route::Fused);
    let sel_b = &sel.selected[..r * CAP * 4];
    let ag = AttnGpu::new(&mut gpu, &layer);
    let base = run_attention(&mut gpu, &ag, sel_b, r, p, Attn::GatheredPm);
    let r0 = 20usize;
    let mut l2 = random_layer(p + r, r, 24);
    let v0 = p + r0 + 1;
    for t in v0..p + r {
        let rnd = random_kv(&mut Lcg(99 + t as u64), 1);
        l2.keys[t * KV_ROW..(t + 1) * KV_ROW].copy_from_slice(&rnd);
        l2.values[t * KV_ROW..(t + 1) * KV_ROW].copy_from_slice(&rnd);
    }
    for row in r0 + 1..r {
        for x in &mut l2.qgate[row * AH * 2 * HD..(row + 1) * AH * 2 * HD] {
            *x = -*x;
        }
    }
    let ag2 = AttnGpu::new(&mut gpu, &l2);
    let pert = run_attention(&mut gpu, &ag2, sel_b, r, p, Attn::GatheredPm);
    assert_eq!(
        f32_bytes(&base[..(r0 + 1) * AH * HD]),
        f32_bytes(&pert[..(r0 + 1) * AH * HD]),
        "attention: rows <= {r0} changed when only future K/V or later Q changed"
    );
    assert_ne!(
        f32_bytes(&base[(r0 + 1) * AH * HD..]),
        f32_bytes(&pert[(r0 + 1) * AH * HD..]),
        "attention perturbation vacuous"
    );
    // chunk split at an odd row: rows reproduce byte for byte
    let r1 = 31usize;
    let mut ql = layer.qgate.clone();
    let tail_q: Vec<f32> = ql.split_off(r1 * AH * 2 * HD);
    let ag_a = AttnGpu::new(
        &mut gpu,
        &Layer {
            end: p + r1,
            keys: layer.keys[..(p + r1) * KV_ROW].to_vec(),
            values: layer.values[..(p + r1) * KV_ROW].to_vec(),
            qgate: ql,
        },
    );
    let ag_b = AttnGpu::new(
        &mut gpu,
        &Layer {
            end: p + r,
            keys: layer.keys.clone(),
            values: layer.values.clone(),
            qgate: tail_q,
        },
    );
    let out_a = run_attention(
        &mut gpu,
        &ag_a,
        &sel_b[..r1 * CAP * 4],
        r1,
        p,
        Attn::GatheredPm,
    );
    let out_b = run_attention(
        &mut gpu,
        &ag_b,
        &sel_b[r1 * CAP * 4..],
        r - r1,
        p + r1,
        Attn::GatheredPm,
    );
    assert_eq!(
        f32_bytes(&base[..r1 * AH * HD]),
        f32_bytes(&out_a),
        "attention seam: first chunk"
    );
    assert_eq!(
        f32_bytes(&base[r1 * AH * HD..]),
        f32_bytes(&out_b),
        "attention seam: second chunk (odd start)"
    );
    // launch-relative pairing at odd P: pairs of the split second chunk are (r1, r1+1), (r1+2, r1+3)... of the
    // chunk, not of the absolute id; the union stats are those of the chunk-relative rows.
    let ids = bytes_i32(sel_b);
    let abs_pairs = pair_stats(&ids, r);
    let rel_pairs = pair_stats(&ids[r1 * CAP..], r - r1);
    assert!(!rel_pairs.is_empty() && !abs_pairs.is_empty());
    for g in [ag_a, ag_b, ag2, ag] {
        g.free(&mut gpu);
    }
    sg.free(&mut gpu);
}

// ---------------------------------------------------------------------------------------------
// negative controls

#[test]
fn negative_controls_fail_their_named_assertions() {
    let mut gpu = gpu_for_gate();

    // ---- scores / visible extents (positive controls first)
    let s = Sel::new(Keys::NearTie, 6000, 40, 31);
    let sg = SelGpu::new(&mut gpu, &s);
    let rows = all_rows(&s);
    let cpu = cpu_scores(&s, &rows);
    let got = gpu_scores(&mut gpu, &sg, &s, None);
    check_scores(&s, &rows, &got, &cpu).expect("positive control: scores");
    let got2 = gpu_scores(&mut gpu, &sg, &s, None);
    assert_eq!(
        digest(&got),
        digest(&got2),
        "unchanged repeat digest (scores)"
    );
    // one ULP at the cutoff: perturb the CPU score of a live cell by one ULP; the word check must name it
    let mut c1 = cpu.clone();
    let r_mut = 17;
    let cell = c1[r_mut].len() / 2;
    c1[r_mut][cell] = f32::from_bits(c1[r_mut][cell].to_bits() + 1);
    must_fail(
        "flip one score ULP",
        "score.word",
        check_scores(&s, &rows, &got, &c1),
    );
    // query stride 640 -> 512: GPU helper reads the wrong rows
    let bad = gpu_scores(&mut gpu, &sg, &s, Some(512));
    must_fail(
        "query stride 640 -> 512",
        "score.word",
        check_scores(&s, &rows, &bad, &cpu),
    );
    // shifted pooled index: CPU reads block+1
    let mut shifted = s.clone();
    shifted.pooled.rotate_left(IDIM);
    let cpu_sh = cpu_scores(&shifted, &rows);
    must_fail(
        "shift pooled index by one block",
        "score.word",
        check_scores(&s, &rows, &got, &cpu_sh),
    );
    // future block with a planted huge score: reference visibility b+1 sees it
    let mut fut = s.clone();
    let blk = (fut.p + 5 + 1) / C; // first block invisible to row 5
    fut.pooled[blk * IDIM..(blk + 1) * IDIM].fill(HOT);
    let sgf = SelGpu::new(&mut gpu, &fut);
    let gf = gpu_scores(&mut gpu, &sgf, &fut, None);
    let cf = cpu_scores(&fut, &rows);
    check_scores(&fut, &rows, &gf, &cf)
        .expect("positive control: future-hot scores (live extent excludes the planted block)");
    let mut over = cf.clone();
    over[5].push(cpu_score(
        &fut.query[5 * QSTRIDE..5 * QSTRIDE + QWIDTH],
        &fut.pooled,
        blk,
    ));
    // a scorer that read one block past the row's visible end writes that cell: the inactive-cell check must name it
    let mut written = bytes_f32(&gf[..fut.r * (fut.b + 3) * 4]);
    written[5 * (fut.b + 3) + blk] = over[5][over[5].len() - 1];
    let mut wb = f32_bytes(&written);
    wb.extend_from_slice(&gf[fut.r * (fut.b + 3) * 4..]);
    must_fail(
        "score of a future block written",
        "score.inactive",
        check_scores(&fut, &rows, &wb, &cf),
    );
    sgf.free(&mut gpu);
    sg.free(&mut gpu);

    // ---- ordered selection / mirror
    for kind in [Keys::Ties, Keys::Dense, Keys::Cutoff(2)] {
        let s = Sel::new(kind, 4097, 40, 41);
        let sg = SelGpu::new(&mut gpu, &s);
        let out = run_select(&mut gpu, &sg, &s, Route::Fused);
        let sc = gpu_scores(&mut gpu, &sg, &s, None);
        let stride = s.b + 3;
        let w = bytes_f32(&sc[..s.r * stride * 4]);
        let rows = all_rows(&s);
        let scores: Vec<Vec<f32>> = rows
            .iter()
            .map(|&r| w[r * stride..r * stride + s.blocks_of(r)].to_vec())
            .collect();
        check_selection(&s, &rows, &scores, &out.selected).expect("positive control: selection");
        check_mirror(&out.mirror, &out.selected, &s).expect("positive control: mirror");
        check_guard(&out.selected, s.r * CAP * 4).expect("positive control: guard");
        let out2 = run_select(&mut gpu, &sg, &s, Route::Fused);
        assert_eq!(
            digest(&out.selected),
            digest(&out2.selected),
            "unchanged repeat digest ({kind:?})"
        );
        let ids = bytes_i32(&out.selected[..s.r * CAP * 4]);
        let row = s.r - 1;
        let v = s.visible(row);
        let len = row_len(v);
        let blocks = K.min(v / C);

        // reverse tie-break (needs a tie-rich fixture)
        if matches!(kind, Keys::Ties | Keys::Cutoff(_)) {
            let mut m = ids.clone();
            let mut changed = false;
            for r in 0..s.r {
                let rv = cpu_selection_row_reverse_tie(&scores[r], s.visible(r));
                changed |= rv != m[r * CAP..(r + 1) * CAP];
                m[r * CAP..(r + 1) * CAP].copy_from_slice(&rv);
            }
            assert!(
                changed,
                "{kind:?}: the fixture has no ties at the cutoff: reverse tie-break is vacuous"
            );
            let mb = i32_bytes(&m);
            let r = must_fail_name(check_selection(&s, &rows, &scores, &mb));
            assert!(
                r == "sel.rank_order" || r == "sel.set",
                "reverse tie-break failed `{r}`"
            );
            println!("negative control reverse tie-break ({kind:?}) -> {r}");
        }
        if matches!(kind, Keys::Dense) {
            // winners appended unsorted (physical id order, as an atomic append would): same set, rank only
            let mut m = ids.clone();
            for r in 0..s.r {
                let b = K.min(s.visible(r) / C);
                let mut w: Vec<i32> = m[r * CAP..r * CAP + b * C].to_vec();
                // sort whole blocks by id
                let mut blocks_v: Vec<Vec<i32>> = w.chunks(C).map(|c| c.to_vec()).collect();
                blocks_v.sort_by_key(|c| c[0]);
                w = blocks_v.concat();
                m[r * CAP..r * CAP + b * C].copy_from_slice(&w);
            }
            must_fail(
                "unsorted winner append (same set)",
                "sel.rank_order",
                check_selection(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // omit the tail
            let mut m = ids.clone();
            let tail_start = blocks * C;
            assert!(len > tail_start, "fixture row has a tail");
            m[row * CAP + tail_start] = -1;
            must_fail(
                "omit tail",
                "sel.tail",
                check_selection(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // dirty padding word
            let mut m = ids.clone();
            m[row * CAP + CAP - 1] = 7;
            must_fail(
                "dirty last padding word",
                "sel.padding",
                check_selection(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // swap two winners' ranks (rank-only)
            let mut m = ids.clone();
            for j in 0..C {
                m.swap(row * CAP + j, row * CAP + C + j);
            }
            must_fail(
                "swap rank 0 and 1",
                "sel.rank_order",
                check_selection(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // replace the lowest winner with a non-winner block (set change)
            let mut m = ids.clone();
            let last_slot = (blocks - 1) * C;
            let worst = m[row * CAP + last_slot] / C as i32;
            let replace = (0..s.blocks_of(row) as i32)
                .find(|b| {
                    !m[row * CAP..row * CAP + blocks * C]
                        .iter()
                        .any(|t| t / C as i32 == *b)
                        && *b != worst
                })
                .unwrap();
            for j in 0..C {
                m[row * CAP + last_slot + j] = replace * C as i32 + j as i32;
            }
            must_fail(
                "lowest winner replaced",
                "sel.set",
                check_selection(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // mirror taken from the end of the first group instead of the final row
            let mut bad_mirror = out.mirror.clone();
            let g = (s.r / 2).min(s.r - 2);
            bad_mirror[..CAP * 4].copy_from_slice(&out.selected[g * CAP * 4..(g + 1) * CAP * 4]);
            must_fail(
                "mirror = end of first group",
                "mirror.final_row",
                check_mirror(&bad_mirror, &out.selected, &s),
            );
            // last padding word of the mirror left dirty
            let mut dirty = out.mirror.clone();
            dirty[CAP * 4 - 4..CAP * 4].copy_from_slice(&7i32.to_le_bytes());
            must_fail(
                "mirror padding word dirty",
                "mirror.final_row",
                check_mirror(&dirty, &out.selected, &s),
            );
            // guard past the selected rows
            let mut g2 = out.selected.clone();
            let n = g2.len();
            g2[n - 1] ^= 1;
            must_fail(
                "write past selected rows",
                "sel.guard",
                check_guard(&g2, s.r * CAP * 4),
            );
        }
        sg.free(&mut gpu);
    }

    // ---- physical visits and decode inputs
    let (p, r) = (4097usize, 40usize);
    let s = Sel::new(Keys::Ties, p, r, 51);
    let layer = random_layer(p + r, r, 52);
    let sg = SelGpu::new(&mut gpu, &s);
    let sel = run_select(&mut gpu, &sg, &s, Route::Fused);
    let ids = bytes_i32(&sel.selected[..r * CAP * 4]);
    let ag = AttnGpu::new(&mut gpu, &layer);
    let (k16, vb16) = gpu_converter(&mut gpu, &ag, p + r);
    check_converter(&k16, &vb16, &layer, p + r, DecodeMut::None)
        .expect("positive control: converter decode");
    for (m, want) in [
        (DecodeMut::Stride512, "decode.k16"),
        (DecodeMut::SwapScales, "decode.k16"),
        (DecodeMut::Fnuz, "decode.k16"),
        (DecodeMut::HalfSwap, "decode.k16"),
        (DecodeMut::HeadSwap, "decode.k16"),
    ] {
        must_fail(
            &format!("converter decode mutant {m:?}"),
            want,
            check_converter(&k16, &vb16, &layer, p + r, m),
        );
    }
    // attention outputs against mutated references (aggregate limits must trip as well)
    let rows = sample_rows(r, 12);
    let good_refs = attention_refs(&layer, p, &ids, &rows, DecodeMut::None);
    let out = run_attention(
        &mut gpu,
        &ag,
        &sel.selected[..r * CAP * 4],
        r,
        p,
        Attn::GatheredPm,
    );
    check_attention_ok(&out, &good_refs).expect("positive control: attention");
    for m in [
        DecodeMut::Stride512,
        DecodeMut::SwapScales,
        DecodeMut::Fnuz,
        DecodeMut::HalfSwap,
        DecodeMut::HeadSwap,
    ] {
        let bad = attention_refs(&layer, p, &ids, &rows, m);
        let f = check_attention(&out, &bad).expect_err(&format!("attention mutant {m:?} passed"));
        assert!(f.name.starts_with("attn."), "{m:?}: {f:?}");
        println!(
            "negative control attention reference mutant {m:<10?}-> {} ({})",
            f.name, f.detail
        );
    }
    // transposed output halves and a NaN
    let mut nan = out.clone();
    nan[rows[0] * AH * HD + 5] = f32::NAN;
    must_fail(
        "NaN in output",
        "attn.nonfinite",
        check_attention_ok(&nan, &good_refs),
    );
    // visit mutants
    let row = r - 1;
    let v = s.visible(row);
    let mut dup = ids[row * CAP..(row + 1) * CAP].to_vec();
    dup[1] = dup[0];
    must_fail(
        "duplicate id in a row",
        "visit.duplicate",
        check_row_ids(&dup, v, usize::MAX).map(|_| ()),
    );
    let mut fut = ids[row * CAP..(row + 1) * CAP].to_vec();
    fut[3] = v as i32;
    must_fail(
        "future id in a row",
        "visit.future",
        check_row_ids(&fut, v, usize::MAX).map(|_| ()),
    );
    let mut hole = ids[row * CAP..(row + 1) * CAP].to_vec();
    let l = row_len(v);
    hole[(l + 1).min(CAP - 1)] = 5;
    must_fail(
        "live id after the -1 fill",
        "visit.hole",
        check_row_ids(&hole, v, usize::MAX).map(|_| ()),
    );
    let a = &ids[(r - 2) * CAP..(r - 1) * CAP];
    let b = &ids[(r - 1) * CAP..r * CAP];
    check_pair_visits(a, b, s.visible(r - 2), false).expect("positive control: pair visits");
    let leaks = {
        // A's list must really differ from the union for the mask-leak control to be meaningful
        let (visit_leak, _) = pair_visit_lists(a, b, true);
        visit_leak.len() > a.iter().filter(|&&t| t >= 0).count()
    };
    assert!(
        leaks,
        "fixture pair has no B-only tokens: the mask-A-from-B control is vacuous"
    );
    must_fail(
        "mask A from B",
        "visit.mask",
        check_pair_visits(a, b, s.visible(r - 2), true),
    );

    // ---- causality mutant: a candidate row that sees one future block
    let rows = all_rows(&s);
    let sc = gpu_scores(&mut gpu, &sg, &s, None);
    let stride = s.b + 3;
    let w = bytes_f32(&sc[..s.r * stride * 4]);
    let mut scores: Vec<Vec<f32>> = rows
        .iter()
        .map(|&r| w[r * stride..r * stride + s.blocks_of(r)].to_vec())
        .collect();
    check_selection(&s, &rows, &scores, &sel.selected).expect("positive control: selection");
    // reference whose row 3 (v around a block boundary) includes the next block's planted huge score
    let next_block = s.blocks_of(3);
    if next_block < s.b {
        scores[3].push(f32::MAX);
        // winners now include the future block; a causal candidate cannot match it
        let c = check_selection(&s, &rows, &scores, &sel.selected);
        assert!(c.is_err(), "a reference that lets row 3 see a future block must disagree with the causal GPU selection");
        println!(
            "negative control row sees one future block -> {}",
            c.unwrap_err().name
        );
    }
    ag.free(&mut gpu);
    sg.free(&mut gpu);
}

fn must_fail_name(c: Check) -> &'static str {
    c.expect_err("mutant passed").name
}

// ---------------------------------------------------------------------------------------------
// O1 timing: the existing score-only and filter-only kernels

#[test]
#[ignore = "timing table; run on an idle card"]
fn qsa_long_stage_split_table() {
    let mut gpu = gpu_for_gate();
    gpu.ensure_kernel_public(SCORES_MODULE, SCORES_SRC, ROWS16)
        .expect("score kernel");
    let knobs = QsaFilterKnobs::default();
    println!("arch={} stage split of the incumbent exact selector (event-timed median of 7, ms per call)", gpu.arch);
    println!("rows  blocks  fused_ms  score_rows16_ms  filter_from_scores_ms  select_from_scores_ms  split_filter_total_ms  score_TFs");
    for rows in [2048usize, 4096] {
        for blocks in [2048usize, 4096, 8192, 32768] {
            let p = (blocks * C + 1).saturating_sub(rows);
            let s = Sel::new(Keys::Dense, p, rows, 77);
            let sg = SelGpu::new(&mut gpu, &s);
            let selected = poisoned(&mut gpu, rows * CAP * 4 + CANARY);
            let mirror = poisoned(&mut gpu, CAP * 4 + CANARY);
            let stride = blocks + 7;
            let scores = gpu
                .zeros(&[rows * stride + CANARY / 4], DType::F32)
                .expect("scores");
            let params = sg.params(&s, &selected);
            let fused = time_ms(&mut gpu, &mut |g| {
                indexed_attention_select_batch_pm_arm(
                    g,
                    &params,
                    Some(&mirror),
                    QsaSelectPmArm::Hipcc,
                )
                .expect("fused");
            });
            let split = time_ms(&mut gpu, &mut |g| {
                indexed_attention_select_batch_bf16_split_arm(
                    g,
                    &params,
                    Some(&mirror),
                    QsaBf16SplitArm::Filter(knobs),
                    false,
                    false,
                )
                .expect("split");
            });
            let score = time_ms(&mut gpu, &mut |g| {
                let mut args = KernargBlob::new();
                args.push_ptr(sg.query.buf.as_ptr());
                args.push_ptr(sg.pooled.buf.as_ptr());
                args.push_ptr(scores.buf.as_ptr());
                for v in [rows, QSTRIDE, blocks, IDIM, C, p, stride] {
                    args.push_i32(v as i32);
                }
                args.pad_to(16);
                g.launch_kernel_blob(
                    ROWS16,
                    [blocks.div_ceil(256) as u32, rows.div_ceil(16) as u32, 1],
                    [256, 1, 1],
                    0,
                    args.as_mut_slice(),
                )
                .expect("score");
            });
            // scores are now filled; time the stages that read them
            let fs = QsaFromScores {
                scores: &scores,
                score_stride: stride,
                selected: &selected,
                rows,
                block_count: blocks,
                budget_blocks: K,
                compress: C,
                position_start: p,
                capacity: CAP,
            };
            let filter = time_ms(&mut gpu, &mut |g| {
                qsa_filter_select_from_scores_lab(g, &fs, Some(&mirror), knobs).expect("filter");
            });
            let select = time_ms(&mut gpu, &mut |g| {
                qsa_incumbent_select_from_scores_lab(g, &fs, Some(&mirror), false).expect("select");
            });
            // useful score FLOPs: sum over rows of b(row) * 4 heads * 128 * 2
            let cells: f64 = (0..rows).map(|r| s.blocks_of(r) as f64).sum();
            let tf = cells * (IHEADS * IDIM * 2) as f64 / (score * 1e-3) / 1e12;
            println!("{rows:>4}  {blocks:>6}  {fused:>8.3}  {score:>15.3}  {filter:>21.3}  {select:>21.3}  {split:>21.3}  {tf:>9.2}");
            for t in [selected, mirror, scores] {
                gpu.free_tensor(t).unwrap();
            }
            sg.free(&mut gpu);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// real captures

fn fixture_dirs() -> Vec<std::path::PathBuf> {
    let root = std::env::var("QSA_LONG_FIXTURES").expect(
        "real_* tests need QSA_LONG_FIXTURES=<dir of qwen4_qsa_ctx QSA_LONG_FIXTURE captures>",
    );
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("{root}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("manifest.json").exists())
        .collect();
    dirs.sort();
    assert!(
        !dirs.is_empty(),
        "{root}: no fixtures (a missing capture is not a pass)"
    );
    dirs
}

struct Capture {
    name: String,
    manifest: serde_json::Value,
    p: usize,
    r: usize,
    b: usize,
    qgate: Vec<f32>,
    index: Vec<f32>,
    pooled: Vec<u16>,
    keys: Vec<u8>,
    values: Vec<u8>,
    orig_mirror: Vec<u8>,
    selected: Vec<u8>,
    new_mirror: Vec<u8>,
    output: Vec<f32>,
}

fn load_capture(dir: &std::path::Path) -> Capture {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).expect("manifest"))
            .expect("manifest json");
    let u = |k: &str| {
        manifest[k]
            .as_u64()
            .unwrap_or_else(|| panic!("manifest.{k}")) as usize
    };
    assert_eq!(manifest["schema"], "qsa-long-fixture-v1");
    assert_eq!(
        (u("c"), u("k"), u("C"), u("qstride")),
        (C, K, CAP, QSTRIDE),
        "{}: geometry is not the production one",
        dir.display()
    );
    assert_eq!(manifest["format"], "fp8", "{}: format", dir.display());
    let file = |n: &str| {
        let bytes =
            std::fs::read(dir.join(n)).unwrap_or_else(|e| panic!("{}: {n}: {e}", dir.display()));
        let want = manifest["files"][n]["sha256"]
            .as_str()
            .unwrap_or_else(|| panic!("manifest hash for {n}"));
        assert_eq!(
            digest(&bytes),
            want,
            "{}: {n} hash differs from the manifest",
            dir.display()
        );
        bytes
    };
    Capture {
        name: dir.file_name().unwrap().to_string_lossy().into_owned(),
        p: u("P"),
        r: u("R"),
        b: u("B"),
        qgate: bytes_f32(&file("qgate.f32")),
        index: bytes_f32(&file("index-projection.f32")),
        pooled: bytes_u16(&file("pooled.bf16")),
        keys: file("keys.fp8"),
        values: file("values.fp8"),
        orig_mirror: file("orig-mirror.i32"),
        selected: file("selected.i32"),
        new_mirror: file("new-mirror.i32"),
        output: bytes_f32(&file("output.f32")),
        manifest,
    }
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES"]
fn real_capture_controls_union_and_bandwidth() {
    let mut gpu = gpu_for_gate();
    gpu.ensure_kernel_public(SCORES_MODULE, SCORES_SRC, ROWS16)
        .expect("score kernel");
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).ok();
    for dir in fixture_dirs() {
        let cap = load_capture(&dir);
        let (p, r) = (cap.p, cap.r);
        let end = p + r;
        let s = Sel {
            p,
            r,
            b: cap.b,
            query: cap.index.clone(),
            pooled: cap.pooled.clone(),
        };
        let sg = SelGpu::new(&mut gpu, &s);
        println!(
            "== {} P={p} R={r} B={} layer-slot={}",
            cap.name, cap.b, cap.manifest["layer_slot"]
        );
        // ---- selector controls on the frozen operands
        let fused = run_select(&mut gpu, &sg, &s, Route::Fused);
        let fused2 = run_select(&mut gpu, &sg, &s, Route::Fused);
        assert_eq!(
            digest(&fused.selected),
            digest(&fused2.selected),
            "{}: repeat digest",
            cap.name
        );
        let split = run_select(&mut gpu, &sg, &s, Route::SplitFilter);
        let public = run_select(&mut gpu, &sg, &s, Route::Public);
        assert_eq!(
            fused.selected, split.selected,
            "{}: fused vs split filter differ",
            cap.name
        );
        assert_eq!(
            fused.selected, public.selected,
            "{}: fused vs public differ",
            cap.name
        );
        assert_eq!(
            fused.selected[..r * CAP * 4],
            cap.selected[..r * CAP * 4],
            "{}: rerun of the incumbent selector on the frozen operands differs from the captured selection",
            cap.name
        );
        assert_eq!(
            fused.mirror[..CAP * 4],
            cap.new_mirror[..CAP * 4],
            "{}: mirror vs capture",
            cap.name
        );
        let sc = gpu_scores(&mut gpu, &sg, &s, None);
        let stride = s.b + 3;
        let w = bytes_f32(&sc[..r * stride * 4]);
        let rows = all_rows(&s);
        let scores: Vec<Vec<f32>> = rows
            .iter()
            .map(|&x| w[x * stride..x * stride + s.blocks_of(x)].to_vec())
            .collect();
        check_selection(&s, &rows, &scores, &cap.selected)
            .unwrap_or_else(|f| panic!("{}: captured selection vs CPU ranking: {f:?}", cap.name));
        check_selection_set(&s, &rows, &scores, &to_set_form(&cap.selected, r))
            .unwrap_or_else(|f| panic!("{}: captured selection, set form: {f:?}", cap.name));
        let cr = sample_rows(r, 32);
        let cpu = cpu_scores(&s, &cr);
        for (i, &x) in cr.iter().enumerate() {
            for b in 0..s.blocks_of(x) {
                assert_eq!(
                    cpu[i][b].to_bits(),
                    scores[x][b].to_bits(),
                    "{}: cpu vs gpu score row {x} block {b}",
                    cap.name
                );
            }
        }
        let ids = bytes_i32(&cap.selected[..r * CAP * 4]);
        for x in 0..r {
            check_row_ids(&ids[x * CAP..(x + 1) * CAP], s.visible(x), p + r + 8)
                .unwrap_or_else(|f| panic!("{} row {x}: {f:?}", cap.name));
        }
        // ---- attention on the frozen selection
        let layer = Layer {
            end,
            keys: cap.keys.clone(),
            values: cap.values.clone(),
            qgate: cap.qgate.clone(),
        };
        let ag = AttnGpu::new(&mut gpu, &layer);
        let out = run_attention(
            &mut gpu,
            &ag,
            &cap.selected[..r * CAP * 4],
            r,
            p,
            Attn::GatheredPm,
        );
        let pub_out = run_attention(
            &mut gpu,
            &ag,
            &cap.selected[..r * CAP * 4],
            r,
            p,
            Attn::Public,
        );
        let same_as_capture = f32_bytes(&out) == f32_bytes(&cap.output);
        let public_same = f32_bytes(&pub_out) == f32_bytes(&cap.output);
        println!("   incumbent attention bytes == captured output: gathered-PM {same_as_capture}, public {public_same}");
        let arows = sample_rows(r, 48);
        let refs = attention_refs(&layer, p, &ids, &arows, DecodeMut::None);
        let m = check_attention(&out, &refs)
            .unwrap_or_else(|f| panic!("{}: gathered PM vs f64: {f:?}", cap.name));
        let mc = check_attention(&cap.output, &refs)
            .unwrap_or_else(|f| panic!("{}: captured output vs f64: {f:?}", cap.name));
        println!(
            "   attention vs f64 (rows {}): max_abs {:.3e} max|ref| {:.3e} rms_rel {:.4} worst_row {:.4}; captured: rms_rel {:.4}",
            arows.len(), m.max_abs, m.max_ref, m.rms_rel, m.worst_row_rel, mc.rms_rel
        );
        {
            // candidate-arithmetic law on the real rows, side by side with the incumbent (both against f64)
            let lrows = sample_rows(r, 16);
            let f64r = attention_refs(&layer, p, &ids, &lrows, DecodeMut::None);
            let law = candidate_refs(&layer, p, &ids, &lrows, LAW);
            let ml = check_attention(&to_f32(&law, r), &f64r)
                .unwrap_or_else(|f| panic!("{}: candidate law vs f64: {f:?}", cap.name));
            let mi = compare_attention(&out, &f64r).expect("incumbent vs f64");
            println!(
                "   side by side vs f64 ({} rows): incumbent max_abs/max|ref| {:.4} rms_rel {:.5} | candidate law max_abs/max|ref| {:.4} rms_rel {:.5} worst_row {:.4}",
                lrows.len(), mi.max_abs / mi.max_ref, mi.rms_rel, ml.max_abs / ml.max_ref, ml.rms_rel, ml.worst_row_rel
            );
            // order fixture on the real selection: permuted ids stay within the screen, bytes may move (incumbent)
            let perm = permute_rows(&cap.selected, r, 5);
            let po = run_attention(&mut gpu, &ag, &perm, r, p, Attn::GatheredPm);
            let mp = check_attention(&po, &f64r)
                .unwrap_or_else(|f| panic!("{}: permuted ids vs f64: {f:?}", cap.name));
            println!("   permuted-id attention vs f64 rms_rel {:.5}; bytes equal to list-order output: {}", mp.rms_rel, f32_bytes(&po) == f32_bytes(&out));
        }
        // ---- pair union and bandwidth
        let ps = pair_stats(&ids, r);
        let (mut un, mut ln, mut it) = (0f64, 0f64, 0f64);
        for st in &ps {
            un += st.union as f64;
            ln += (st.len_a + st.len_b) as f64 / 2.0;
            it += st.inter as f64;
        }
        let u = un / ln;
        let total_len: f64 = (0..r)
            .map(|x| {
                ids[x * CAP..(x + 1) * CAP]
                    .iter()
                    .filter(|&&t| t >= 0)
                    .count() as f64
            })
            .sum();
        let mut distinct = std::collections::HashSet::new();
        for &t in &ids {
            if t >= 0 {
                distinct.insert(t);
            }
        }
        // logical bytes of the incumbent's attend: per (row, kv head) every selected token's F16 K and V row (2 x 256 x 2 B)
        let logical = total_len * KVH as f64 * (2 * HD * 2) as f64;
        let attend_ms = time_ms(&mut gpu, &mut |g| {
            let selected = upload_raw(g, &cap.selected[..r * CAP * 4]);
            let o = g.zeros(&[r * AH * HD], DType::F32).unwrap();
            let b = ag.batch(&selected, &o, r, p);
            indexed_attention_gathered_batch(g, &b, true).expect("gathered");
            g.hip.device_synchronize().unwrap();
            g.free_tensor(o).unwrap();
            g.free_tensor(selected).unwrap();
        });
        let selected_gpu = upload_raw(&mut gpu, &cap.selected[..r * CAP * 4]);
        let select_ms = {
            let params = sg.params(&s, &selected_gpu);
            let mirror = poisoned(&mut gpu, CAP * 4 + CANARY);
            let t = time_ms(&mut gpu, &mut |g| {
                indexed_attention_select_batch_mirrored(g, &params, &mirror).expect("select");
            });
            gpu.free_tensor(mirror).unwrap();
            t
        };
        gpu.free_tensor(selected_gpu).unwrap();
        println!(
            "   pairs {} mean |A|,|B| {:.1} mean union {:.1} u {:.3} mean overlap/|A| {:.3}; mean L {:.1}; distinct tokens in chunk {} ({:.1} MB fp8 K+V)",
            ps.len(), ln / ps.len() as f64, un / ps.len() as f64, u, it / (ln.max(1.0)), total_len / r as f64, distinct.len(),
            distinct.len() as f64 * (2 * KV_ROW) as f64 / 1e6
        );
        println!(
            "   incumbent gathered attend+convert {attend_ms:.3} ms/chunk: logical F16 K+V loads {:.2} GB = {:.2} TB/s (event time incl. converter); public select {select_ms:.3} ms",
            logical / 1e9,
            logical / (attend_ms * 1e-3) / 1e12
        );
        println!(
            "RESULT {} P={p} R={r} u={u:.4} meanL={:.2} attend_ms={attend_ms:.3} select_ms={select_ms:.3} logical_tbs={:.3} attn_rms_rel={:.4}",
            cap.name, total_len / r as f64, logical / (attend_ms * 1e-3) / 1e12, m.rms_rel
        );
        ag.free(&mut gpu);
        sg.free(&mut gpu);
    }
}

// ---------------------------------------------------------------------------------------------
// set-emit selection (S2): per-row SET equality in ascending physical id

/// Ascending physical id per row (winners' tokens and tail merged), `-1` fill: the set-emit form of an ordered row.
fn to_set_form(sel: &[u8], rows: usize) -> Vec<u8> {
    let ids = bytes_i32(&sel[..rows * CAP * 4]);
    let mut out = vec![-1i32; rows * CAP];
    for r in 0..rows {
        let mut v: Vec<i32> = ids[r * CAP..(r + 1) * CAP]
            .iter()
            .copied()
            .filter(|&t| t >= 0)
            .collect();
        v.sort_unstable();
        out[r * CAP..r * CAP + v.len()].copy_from_slice(&v);
    }
    i32_bytes(&out)
}

/// Candidate set-emit rows against the independent CPU ranking: the row's id SET (winners = descending score,
/// ties to the lower block id; plus the tail) must equal the reference set, the ids must ascend strictly, the tail
/// must be present and every slot past `L(v)` must be `-1`.
fn check_selection_set(s: &Sel, rows: &[usize], scores: &[Vec<f32>], cand: &[u8]) -> Check {
    let got = bytes_i32(&cand[..s.r * CAP * 4]);
    let mut first: Option<(&'static str, String)> = None;
    let rank = |n: &str| {
        ["set.padding", "set.tail", "set.ids", "set.order"]
            .iter()
            .position(|x| *x == n)
            .unwrap()
    };
    let mut bad = 0usize;
    for (i, &r) in rows.iter().enumerate() {
        let v = s.visible(r);
        let len = row_len(v);
        let mut want: Vec<i32> = cpu_selection_row(&scores[i], v)
            .into_iter()
            .filter(|&t| t >= 0)
            .collect();
        want.sort_unstable();
        let g = &got[r * CAP..(r + 1) * CAP];
        let tail_from = (K.min(v / C) * C) as i32; // first tail token is `C * (v / C)`, handled below
        let _ = tail_from;
        let class = if g[len..].iter().any(|&t| t != -1) {
            Some((
                "set.padding",
                format!("row {r}: a slot past L={len} is not -1"),
            ))
        } else {
            let live: Vec<i32> = g[..len].to_vec();
            let tail_start = (v / C * C) as i32;
            let want_tail: Vec<i32> = want.iter().copied().filter(|&t| t >= tail_start).collect();
            let got_tail: Vec<i32> = live.iter().copied().filter(|&t| t >= tail_start).collect();
            let mut sorted = live.clone();
            sorted.sort_unstable();
            if want_tail != got_tail {
                Some((
                    "set.tail",
                    format!("row {r}: tail ids {got_tail:?} want {want_tail:?}"),
                ))
            } else if sorted != want {
                let extra = sorted.iter().find(|t| !want.contains(t)).copied();
                let missing = want.iter().find(|t| !sorted.contains(t)).copied();
                Some((
                    "set.ids",
                    format!("row {r}: first extra id {extra:?}, first missing id {missing:?}"),
                ))
            } else if live.windows(2).any(|w| w[0] >= w[1]) {
                let k = live.windows(2).position(|w| w[0] >= w[1]).unwrap();
                Some((
                    "set.order",
                    format!(
                        "row {r}: slot {k} id {} not below slot {} id {}",
                        live[k],
                        k + 1,
                        live[k + 1]
                    ),
                ))
            } else {
                None
            }
        };
        if let Some((n, d)) = class {
            bad += 1;
            if first.as_ref().map_or(true, |(fn_, _)| rank(n) < rank(fn_)) {
                first = Some((n, d));
            }
        }
    }
    match first {
        None => Ok(()),
        Some((n, d)) => fail(n, format!("{bad} of {} rows differ; {d}", rows.len())),
    }
}

/// The set-emit arm still owes the final row in the incumbent's ORDERED bytes (the one-row mirrored call).
fn check_final_row(cand_final_row: &[u8], ordered_sel: &[u8], s: &Sel) -> Check {
    let want = &ordered_sel[(s.r - 1) * CAP * 4..s.r * CAP * 4];
    if cand_final_row != want {
        let (g, w) = (bytes_i32(cand_final_row), bytes_i32(want));
        let k = (0..CAP).find(|&j| g[j] != w[j]).unwrap();
        return fail(
            "final.row_bytes",
            format!("slot {k} got {} want {}", g[k], w[k]),
        );
    }
    Ok(())
}

#[test]
fn set_emit_checks_and_their_mutants() {
    let mut gpu = gpu_for_gate();
    for kind in [Keys::Ties, Keys::Dense, Keys::Cutoff(2), Keys::Const] {
        let s = Sel::new(kind, 4097, 40, 61);
        let sg = SelGpu::new(&mut gpu, &s);
        let out = run_select(&mut gpu, &sg, &s, Route::Fused);
        let sc = gpu_scores(&mut gpu, &sg, &s, None);
        let stride = s.b + 3;
        let w = bytes_f32(&sc[..s.r * stride * 4]);
        let rows = all_rows(&s);
        let scores: Vec<Vec<f32>> = rows
            .iter()
            .map(|&r| w[r * stride..r * stride + s.blocks_of(r)].to_vec())
            .collect();
        let ordered = &out.selected[..s.r * CAP * 4];
        let set = to_set_form(ordered, s.r);
        // positive controls and repeat digest before any mutant
        check_selection_set(&s, &rows, &scores, &set).unwrap_or_else(|f| {
            panic!("{kind:?}: positive control (set form of the incumbent): {f:?}")
        });
        assert_eq!(
            digest(&to_set_form(ordered, s.r)),
            digest(&set),
            "{kind:?}: set-form repeat digest"
        );
        check_final_row(&ordered[(s.r - 1) * CAP * 4..], ordered, &s)
            .expect("positive control: final row");
        check_mirror(&out.mirror, &out.selected, &s).expect("positive control: mirror");
        let ids = bytes_i32(&set);
        let row = s.r - 1;
        let v = s.visible(row);
        let len = row_len(v);
        // reverse tie-break (descending block id among equals): the SET differs only when a tie straddles the cutoff
        if matches!(kind, Keys::Cutoff(_) | Keys::Const) {
            let mut m = ids.clone();
            let mut changed = false;
            for r in 0..s.r {
                let mut rv: Vec<i32> = cpu_selection_row_reverse_tie(&scores[r], s.visible(r))
                    .into_iter()
                    .filter(|&t| t >= 0)
                    .collect();
                rv.sort_unstable();
                rv.resize(CAP, -1);
                changed |= rv != m[r * CAP..(r + 1) * CAP];
                m[r * CAP..(r + 1) * CAP].copy_from_slice(&rv);
            }
            assert!(
                changed,
                "{kind:?}: no tie at the cutoff, reverse tie-break is vacuous"
            );
            must_fail(
                &format!("set: ties to the higher block id ({kind:?})"),
                "set.ids",
                check_selection_set(&s, &rows, &scores, &i32_bytes(&m)),
            );
        }
        if matches!(kind, Keys::Dense) {
            // descending physical order (same set)
            let mut m = ids.clone();
            m[row * CAP..row * CAP + len].reverse();
            must_fail(
                "set: ids descending (same set)",
                "set.order",
                check_selection_set(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // incumbent ORDERED rows presented as the set form (rank order, not ascending)
            must_fail(
                "set: ordered (rank) rows instead of ascending",
                "set.order",
                check_selection_set(&s, &rows, &scores, ordered),
            );
            // tail dropped
            let mut m = ids.clone();
            m[row * CAP + len - 1] = -1;
            must_fail(
                "set: tail token dropped",
                "set.tail",
                check_selection_set(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // one winner replaced by a non-winner
            let mut m = ids.clone();
            m[row * CAP + 5] = (v / C * C) as i32 - 3 - 4 * 200; // some block id, off the winner set with high probability
            let c = check_selection_set(&s, &rows, &scores, &i32_bytes(&m));
            assert!(c.is_err(), "winner replaced: mutant passed");
            println!(
                "negative control set: one id replaced -> {}",
                c.unwrap_err().name
            );
            // dirty padding
            let mut m = ids.clone();
            m[row * CAP + CAP - 1] = 9;
            must_fail(
                "set: dirty padding",
                "set.padding",
                check_selection_set(&s, &rows, &scores, &i32_bytes(&m)),
            );
            // final row delivered in set form instead of the ordered bytes
            must_fail(
                "final row in set form, not ordered bytes",
                "final.row_bytes",
                check_final_row(&set[(s.r - 1) * CAP * 4..], ordered, &s),
            );
            // mirror persisted from the set form
            let mut bad_mirror = out.mirror.clone();
            bad_mirror[..CAP * 4].copy_from_slice(&set[(s.r - 1) * CAP * 4..]);
            must_fail(
                "mirror from the set-form final row",
                "mirror.final_row",
                check_mirror(&bad_mirror, ordered, &s),
            );
        }
        sg.free(&mut gpu);
    }
}

// ---------------------------------------------------------------------------------------------
// order independence (F invariant): output bytes must not depend on the order of ids within a row

fn permute_rows(sel: &[u8], rows: usize, seed: u64) -> Vec<u8> {
    let mut ids = bytes_i32(&sel[..rows * CAP * 4]);
    let mut rng = Lcg(seed);
    for r in 0..rows {
        let row = &mut ids[r * CAP..(r + 1) * CAP];
        let n = row.iter().take_while(|&&t| t >= 0).count();
        for i in (1..n).rev() {
            let j = (rng.next() as usize) % (i + 1);
            row.swap(i, j);
        }
    }
    i32_bytes(&ids)
}

/// `attend(selection bytes)` must return the same output bytes for the canonical selection and any permutation of
/// each row's ids (three seeds). The first differing row / head / dim is reported.
fn check_order_independent(
    attend: &mut dyn FnMut(&[u8]) -> Vec<f32>,
    sel: &[u8],
    rows: usize,
) -> Check {
    let base = attend(&sel[..rows * CAP * 4]);
    for seed in [1u64, 2, 3] {
        let perm = permute_rows(sel, rows, seed);
        if perm == sel[..rows * CAP * 4] {
            return fail(
                "order.vacuous",
                "permutation left the selection unchanged".into(),
            );
        }
        let got = attend(&perm);
        if let Some(i) = (0..base.len()).find(|&i| base[i].to_bits() != got[i].to_bits()) {
            let (row, rem) = (i / (AH * HD), i % (AH * HD));
            return fail(
                "order.bytes",
                format!(
                    "seed {seed}: row {row} head {} dim {}: {:e} vs {:e}",
                    rem / HD,
                    rem % HD,
                    base[i],
                    got[i]
                ),
            );
        }
    }
    Ok(())
}

#[test]
fn order_independence_fixture_on_the_incumbent() {
    let mut gpu = gpu_for_gate();
    let (p, r) = (4097usize, 24usize);
    let s = Sel::new(Keys::Dense, p, r, 71);
    let layer = random_layer(p + r, r, 72);
    let sg = SelGpu::new(&mut gpu, &s);
    let sel = run_select(&mut gpu, &sg, &s, Route::Fused);
    let sel_b = sel.selected[..r * CAP * 4].to_vec();
    let ag = AttnGpu::new(&mut gpu, &layer);
    // (a) the incumbent attends in list order: it is order-DEPENDENT, which makes the fixture non-vacuous
    {
        let mut att = |bytes: &[u8]| run_attention(&mut gpu, &ag, bytes, r, p, Attn::GatheredPm);
        must_fail(
            "incumbent attends in list order",
            "order.bytes",
            check_order_independent(&mut att, &sel_b, r),
        );
    }
    // ... but every permutation stays within the screening limits of the f64 reference (rounding order only)
    let ids = bytes_i32(&sel_b);
    let rows = sample_rows(r, 8);
    let refs = attention_refs(&layer, p, &ids, &rows, DecodeMut::None);
    for seed in [1u64, 2] {
        let perm = permute_rows(&sel_b, r, seed);
        let out = run_attention(&mut gpu, &ag, &perm, r, p, Attn::GatheredPm);
        let m =
            check_attention(&out, &refs).unwrap_or_else(|f| panic!("permuted ids vs f64: {f:?}"));
        println!("order fixture: permuted (seed {seed}) vs f64 rms_rel {:.5} (list order rms_rel is the same class)", m.rms_rel);
    }
    // (b) positive control of the checker: sort each row ascending before attending (what F must do internally)
    {
        let mut att = |bytes: &[u8]| {
            let sorted = to_set_form(bytes, r);
            run_attention(&mut gpu, &ag, &sorted, r, p, Attn::GatheredPm)
        };
        check_order_independent(&mut att, &sel_b, r)
            .expect("positive control: ascending-visit wrapper is order independent");
    }
    ag.free(&mut gpu);
    sg.free(&mut gpu);
}

// ---------------------------------------------------------------------------------------------
// candidate-arithmetic reference (quantised Q, tile and partition law) and the tile-law mutants

fn round_f16(x: f32) -> f32 {
    f16_f32(f32_to_f16_bits(x))
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let ne = e - 127 + 15;
    if ne >= 31 {
        return sign | 0x7c00;
    }
    if ne <= 0 {
        if ne < -10 {
            return sign;
        }
        let m2 = m | 0x80_0000;
        let shift = (14 - ne) as u32;
        let mut h = (m2 >> shift) as u16;
        let rem = m2 & ((1 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = sign | ((ne as u16) << 10) | ((m >> 13) as u16);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    h
}

/// Round-to-nearest-even E4M3 (OCP) of `x`, saturating at 448; ties go to the even code.
fn e4m3_encode(x: f32) -> u8 {
    let a = x.abs().min(448.0);
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7e {
        let err = (e4m3(code) - a).abs();
        if err < best_err || (err == best_err && code & 1 == 0 && best & 1 == 1) {
            best = code;
            best_err = err;
        }
    }
    best | if x.is_sign_negative() && best != 0 {
        0x80
    } else {
        0
    }
}

/// The frozen candidate law and its planted violations.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Law {
    /// rescale `O` by `alpha = exp(m_old - m_new)` when the running max moves
    alpha: bool,
    /// mask the padded slots of a partial tile (false: they enter the softmax with score 0 and V = 0)
    mask_pad: bool,
    /// partitions (waves) merged at the end; 4 is the law
    waves: usize,
    /// sigmoid gate divisions applied to the merged output; 1 is the law
    gate_times: usize,
}
const LAW: Law = Law {
    alpha: true,
    mask_pad: true,
    waves: 4,
    gate_times: 1,
};

/// One row, all 16 heads: Q quantised per head to E4M3 (`maxabs / 448`, 1 for an all-zero head), K codes exact with the
/// per-token F16 scale applied after the F32 dot (`* kscale * qscale / 16`), tiles of 16 keys in ASCENDING physical
/// token order, wave `w` owns tiles `w, w+4, ...` with its own online softmax `(m, l, O)`, `P` rounded to F16 for PV
/// against `round_f16(code * vscale)`, the four partitions merged once in wave order, gate applied once.
fn cpu_candidate_row(l: &Layer, row: usize, ids: &[i32], v: usize, law: Law) -> Vec<f64> {
    let mut toks: Vec<usize> = ids
        .iter()
        .filter(|&&t| t >= 0 && (t as usize) < v)
        .map(|&t| t as usize)
        .collect();
    toks.sort_unstable();
    let group = AH / KVH;
    let mut out = vec![0f64; AH * HD];
    if toks.is_empty() {
        return out;
    }
    for h in 0..AH {
        let kvh = h / group;
        let qrow = &l.qgate[row * AH * 2 * HD + h * 2 * HD..row * AH * 2 * HD + h * 2 * HD + HD];
        let gate =
            &l.qgate[row * AH * 2 * HD + h * 2 * HD + HD..row * AH * 2 * HD + (h + 1) * 2 * HD];
        let maxabs = qrow.iter().fold(0f32, |m, x| m.max(x.abs()));
        let qscale = if maxabs == 0.0 { 1.0 } else { maxabs / 448.0 };
        let qd: Vec<f32> = qrow
            .iter()
            .map(|&x| e4m3(e4m3_encode(x / qscale)))
            .collect();
        let tiles = toks.len().div_ceil(16);
        let mut m = [f64::NEG_INFINITY; 4];
        let mut lsum = [0f64; 4];
        let mut o = vec![[0f64; HD]; 4];
        for t in 0..tiles {
            let w = t % 4;
            let slots: Vec<Option<usize>> =
                (0..16).map(|i| toks.get(t * 16 + i).copied()).collect();
            let mut s = [f64::NEG_INFINITY; 16];
            for (i, tok) in slots.iter().enumerate() {
                match *tok {
                    Some(tk) => {
                        let kr = &l.keys[tk * KV_ROW..(tk + 1) * KV_ROW];
                        let ks = f16_f32(u16::from_le_bytes([
                            kr[KVH * HD + 2 * kvh],
                            kr[KVH * HD + 2 * kvh + 1],
                        ]));
                        let mut dot = 0f32;
                        for d in 0..HD {
                            dot += e4m3(kr[kvh * HD + d]) * qd[d];
                        }
                        s[i] = (dot * ks * qscale / 16.0) as f64;
                    }
                    None => {
                        if !law.mask_pad {
                            s[i] = 0.0;
                        }
                    }
                }
            }
            let mt = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let m_new = m[w].max(mt);
            let a = if law.alpha && m[w] != f64::NEG_INFINITY {
                (m[w] - m_new).exp()
            } else if m[w] == f64::NEG_INFINITY {
                0.0
            } else {
                1.0
            };
            // `alpha` omitted: l is still rescaled by the true factor, O is not (the planted fault is on O only)
            let a_l = if m[w] == f64::NEG_INFINITY {
                0.0
            } else {
                (m[w] - m_new).exp()
            };
            let mut tl = 0f64;
            let mut acc = vec![0f64; HD];
            for (i, tok) in slots.iter().enumerate() {
                if s[i] == f64::NEG_INFINITY {
                    continue;
                }
                let p = (s[i] - m_new).exp();
                tl += p;
                if let Some(tk) = *tok {
                    let ph = round_f16(p as f32) as f64;
                    let vr = &l.values[tk * KV_ROW..(tk + 1) * KV_ROW];
                    let vs = f16_f32(u16::from_le_bytes([
                        vr[KVH * HD + 2 * kvh],
                        vr[KVH * HD + 2 * kvh + 1],
                    ]));
                    for d in 0..HD {
                        acc[d] += ph * round_f16(e4m3(vr[kvh * HD + d]) * vs) as f64;
                    }
                }
            }
            lsum[w] = a_l * lsum[w] + tl;
            for d in 0..HD {
                o[w][d] = a * o[w][d] + acc[d];
            }
            m[w] = m_new;
        }
        let live: Vec<usize> = (0..law.waves.min(4)).filter(|&w| lsum[w] > 0.0).collect();
        let mm = live.iter().map(|&w| m[w]).fold(f64::NEG_INFINITY, f64::max);
        let (mut den, mut num) = (0f64, vec![0f64; HD]);
        for &w in &live {
            let e = (m[w] - mm).exp();
            den += e * lsum[w];
            for d in 0..HD {
                num[d] += e * o[w][d];
            }
        }
        for d in 0..HD {
            let mut x = if den > 0.0 { num[d] / den } else { 0.0 };
            for _ in 0..law.gate_times {
                x /= 1.0 + (-(gate[d] as f64)).exp();
            }
            out[h * HD + d] = x;
        }
    }
    out
}

fn candidate_refs(
    l: &Layer,
    p: usize,
    sel: &[i32],
    rows: &[usize],
    law: Law,
) -> Vec<(usize, Vec<f64>)> {
    par_rows(rows.len(), |i| {
        let r = rows[i];
        (
            r,
            cpu_candidate_row(l, r, &sel[r * CAP..(r + 1) * CAP], p + r + 1, law),
        )
    })
}

/// A candidate's output against the candidate-law reference: the law is arithmetic, so the agreement is far tighter
/// than the screening limits (fault localisation, check (c) of the design).
const LAW_MAX_ABS: f64 = 2.0e-3;
const LAW_RMS: f64 = 1.0e-3;

fn check_law(got: &[f32], law_refs: &[(usize, Vec<f64>)]) -> Check {
    let m = compare_attention(got, law_refs)?;
    if m.max_abs > LAW_MAX_ABS * m.max_ref.max(ABS_FLOOR) {
        return fail(
            "law.max_abs",
            format!("{:.3e} > {LAW_MAX_ABS} x {:.3e}", m.max_abs, m.max_ref),
        );
    }
    if m.rms_rel > LAW_RMS {
        return fail("law.rms", format!("{:.3e} > {LAW_RMS}", m.rms_rel));
    }
    Ok(())
}

fn to_f32(rows: &[(usize, Vec<f64>)], n_rows: usize) -> Vec<f32> {
    let mut out = vec![0f32; n_rows * AH * HD];
    for (r, v) in rows {
        for (i, x) in v.iter().enumerate() {
            out[r * AH * HD + i] = *x as f32;
        }
    }
    out
}

#[test]
fn candidate_law_reference_and_tile_law_mutants() {
    let mut gpu = gpu_for_gate();
    // short rows (v <= 256) on a low-score layer: partial last tiles dominate, several tiles per wave, scores near 0
    let (p, r) = (0usize, 256usize);
    let s = Sel::new(Keys::Dense, p, r, 81);
    let mut layer = random_layer(p + r, r, 82);
    for row in 0..r {
        for h in 0..AH {
            let base = row * AH * 2 * HD + h * 2 * HD;
            for x in &mut layer.qgate[base..base + HD] {
                *x *= 0.05;
            }
        }
    }
    let sg = SelGpu::new(&mut gpu, &s);
    let sel = run_select(&mut gpu, &sg, &s, Route::Fused);
    let ids = bytes_i32(&sel.selected[..r * CAP * 4]);
    let ag = AttnGpu::new(&mut gpu, &layer);
    let rows: Vec<usize> = (0..r)
        .step_by(3)
        .chain([r - 1, 79, 80, 81, 95, 96, 97])
        .collect();
    let f64_refs = attention_refs(&layer, p, &ids, &rows, DecodeMut::None);
    let cand = candidate_refs(&layer, p, &ids, &rows, LAW);
    let cand2 = candidate_refs(&layer, p, &ids, &rows, LAW);
    assert_eq!(
        f32_bytes(&to_f32(&cand, r)),
        f32_bytes(&to_f32(&cand2, r)),
        "law reference repeat digest"
    );
    // positive controls: the law agrees with the f64 reference within the screening limits (quantised Q), the
    // incumbent agrees with the f64 reference far tighter; both reported side by side
    let inc = run_attention(
        &mut gpu,
        &ag,
        &sel.selected[..r * CAP * 4],
        r,
        p,
        Attn::GatheredPm,
    );
    let mi = check_attention(&inc, &f64_refs).expect("positive control: incumbent vs f64");
    let law_as_out = to_f32(&cand, r);
    let mc = check_attention(&law_as_out, &f64_refs)
        .unwrap_or_else(|f| panic!("positive control: candidate law vs f64: {f:?}"));
    println!(
        "error vs f64 (low-score short-row layer): incumbent gathered-PM max_abs/max|ref| {:.4} rms_rel {:.5} worst_row {:.5} | candidate law max_abs/max|ref| {:.4} rms_rel {:.5} worst_row {:.5}",
        mi.max_abs / mi.max_ref, mi.rms_rel, mi.worst_row_rel, mc.max_abs / mc.max_ref, mc.rms_rel, mc.worst_row_rel
    );
    check_law(&law_as_out, &cand).expect("positive control: law vs itself");
    // the planted tile-law violations: each must trip the law check (and the screening limits where large enough)
    for (name, law) in [
        (
            "alpha omitted on O",
            Law {
                alpha: false,
                ..LAW
            },
        ),
        (
            "padded zeros in the softmax",
            Law {
                mask_pad: false,
                ..LAW
            },
        ),
        ("a dropped wave", Law { waves: 3, ..LAW }),
        (
            "double sigmoid",
            Law {
                gate_times: 2,
                ..LAW
            },
        ),
    ] {
        let bad = candidate_refs(&layer, p, &ids, &rows, law);
        let bad_out = to_f32(&bad, r);
        let f = check_law(&bad_out, &cand)
            .expect_err(&format!("tile-law mutant `{name}` passed the law check"));
        assert!(f.name.starts_with("law."), "{name}: {f:?}");
        let screen = check_attention(&bad_out, &f64_refs)
            .err()
            .map(|f| f.name)
            .unwrap_or("passes screening");
        println!(
            "negative control tile law: {name:<28} -> {} ({}); screening limits: {screen}",
            f.name, f.detail
        );
    }
    ag.free(&mut gpu);
    sg.free(&mut gpu);
}
