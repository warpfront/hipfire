// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Gate and lab for the tiled exact QSA scorer + exact filter trio (`qsa_long_select`).
//!
//! Geometry is the Qwen4 35B-A3B selector: 4 index heads x 128, query row stride 640, compress 4,
//! budget 512 blocks, selected capacity 2051.
//!
//! * `scores_are_bit_identical_*`: every live score word of `qsa_long_score` equals the fused BF16
//!   selector's per-block helper and the shipped `rows16` scorer; words past a row's visible
//!   blocks and the guard past the score rows stay poisoned.
//! * `select_long_matches_production_*`: all `R * C * 4` selection bytes, the final-row mirror, the
//!   persisted flag and the canary past the selected rows equal the fused selector and the public
//!   production route (which must agree with each other first).
//! * `real_*` (`#[ignore]`, `QSA_LONG_FIXTURES=<dir of qsa-long-fixture-v1 captures>`): the same on
//!   frozen per-layer operands, against the captured selection and mirror.
//! * `tile_table` / `real_timing` (`#[ignore]`): score-only rate against `rows16`, all-in selector
//!   time against the production route, filter-stage cost.
//!
//!   cargo test -p rdna-compute --release --features lab --test qsa_long_select -- --nocapture
//!   QSA_LONG_FIXTURES=<dir> cargo test -p rdna-compute --release --features lab --test qsa_long_select -- --ignored --nocapture real_
#![cfg(feature = "lab")]

use std::sync::Arc;

use hip_bridge::KernargBlob;
use rdna_compute::feature_flags::QsaLongArm;
use rdna_compute::qsa_long_route::{
    indexed_attention_select_routed, qsa_long_select_admits, QsaLongDecline,
};
use rdna_compute::qsa_long_select::{
    qsa_long_score_group, qsa_long_score_group_with, qsa_long_select_launches, select_long,
    select_long_set, QSA_LONG_SELECT_GFX1201_SRC,
};
use rdna_compute::tensor_ops::{
    indexed_attention_select_batch_mirrored, indexed_attention_select_batch_pm_arm,
    reserve_qsa_bf16_split_scratch, IndexedAttentionAttentionBatch, IndexedAttentionSelectBatch,
    QsaKvFormat, QsaSelectPmArm,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest, Sha256};

const TENSOR_OPS_SRC: &str = concat!(
    include_str!("../../../kernels/src/mq_fwht256.h"),
    include_str!("../../../kernels/src/rope_yarn.h"),
    include_str!("../../../kernels/src/tensor_ops.hip")
);
const SCORES_SRC: &str = include_str!("../../../kernels/src/qsa_bf16_scores.hip");
const SCORES_MODULE: &str = "qsa_bf16_scores";
const ROWS16: &str = "indexed_attention_select_scores_rows16_bf16";
const ORACLE_MODULE: &str = "qsa_long_select_fused_score_oracle";
const ORACLE: &str = "qsa_long_fused_score_oracle";
/// One thread per `(row, block)` cell: the fused BF16 selector's own per-block score.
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
const QSTRIDE: usize = (IHEADS + 1) * IDIM; // 640
const C: usize = 4;
const K: usize = 512;
const CAP: usize = K * C + C - 1; // 2051
const POISON: u8 = 0xa5;
const POISON_WORD: u32 = 0xa5a5_a5a5;
const CANARY: usize = 4096;

fn gpu_for_gate() -> Gpu {
    let gpu = Gpu::init().expect("QSA long select qualification requires a working GPU");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "QSA long select is gfx1201 only (got {})",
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
    fn signed(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn bytes_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn digest(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn poisoned(gpu: &mut Gpu, len: usize) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[len], DType::Raw)
        .expect("alloc poisoned");
    gpu.hip
        .memset(&t.buf, POISON as i32, t.byte_size())
        .expect("poison");
    t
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

/// Median of 7 event-timed calls after one warm call, ms.
fn time_ms(gpu: &mut Gpu, f: &mut dyn FnMut(&mut Gpu)) -> f64 {
    let e0 = gpu.hip.event_create().expect("event");
    let e1 = gpu.hip.event_create().expect("event");
    // Warm the clocks as well as the code: 20 untimed calls.
    for _ in 0..20 {
        f(gpu);
    }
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
// operands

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
    fn visible_blocks(&self, row: usize) -> usize {
        self.b.min((self.p + row + 1) / C)
    }
    /// Useful score FLOPs of the call: 4 heads x 128 d x (mul + add) per visible cell.
    fn flops(&self) -> f64 {
        (0..self.r)
            .map(|x| self.visible_blocks(x) as f64)
            .sum::<f64>()
            * (IHEADS * IDIM * 2) as f64
    }
}

#[derive(Clone, Copy)]
enum Keys {
    Random,
    /// Runs of identical keys (identical scores: tie-break stress) plus zero, hot and subnormal rows.
    Ties,
}

fn synthetic(kind: Keys, p: usize, r: usize, seed: u64) -> Sel {
    let b = (p + r) / C;
    let mut rng = Lcg(seed);
    let mut query = vec![0f32; r * QSTRIDE];
    for row in 0..r {
        let scale = 0.25 + (row % 7) as f32 * 0.5;
        for i in 0..QSTRIDE {
            query[row * QSTRIDE + i] = rng.signed() * scale;
        }
        if row % 31 == 5 {
            query[row * QSTRIDE..row * QSTRIDE + IHEADS * IDIM].fill(0.0);
        }
    }
    let mut pooled = vec![0u16; b * IDIM];
    for blk in 0..b {
        let dup = matches!(kind, Keys::Ties) && blk % 97 >= 40;
        for d in 0..IDIM {
            let v = if dup {
                ((d * 31 + (blk / 97)) % 17) as f32 * 0.125 - 1.0
            } else {
                rng.signed()
            };
            pooled[blk * IDIM + d] = bf16_bits(v);
        }
        if matches!(kind, Keys::Ties) {
            match blk % 211 {
                0 => pooled[blk * IDIM..(blk + 1) * IDIM].fill(0),
                1 => pooled[blk * IDIM..(blk + 1) * IDIM].fill(0x4100), // BF16 8.0
                2 => pooled[blk * IDIM..(blk + 1) * IDIM].fill(0x0001), // subnormal
                _ => {}
            }
        }
    }
    Sel {
        p,
        r,
        b,
        query,
        pooled,
    }
}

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

// ---------------------------------------------------------------------------------------------
// scores

/// Tag and source of the kernel built with `nr` rows per wave and `nb` blocks per lane. The
/// source is the embedded module unless `QSA_LONG_SRC` names a file (kernel tuning without a
/// rebuild of the crate); `QSA_LONG_DEFS` adds `#define`s to it.
fn tile_source(nr: usize, nb: usize) -> (String, String) {
    let body = match std::env::var("QSA_LONG_SRC") {
        Ok(path) => std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")),
        Err(_) => QSA_LONG_SELECT_GFX1201_SRC.to_string(),
    };
    let defs: String = std::env::var("QSA_LONG_DEFS")
        .unwrap_or_default()
        .split_whitespace()
        .map(|d| format!("#define {d} 1\n"))
        .collect();
    (
        format!("t{nr}x{nb}"),
        format!("#define QSA_LONG_NR {nr}\n#define QSA_LONG_NB {nb}\n{defs}{body}"),
    )
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Scorer {
    /// The shipped `rows16` kernel.
    Rows16,
    /// The fused selector's per-block helper, one thread per cell.
    FusedHelper,
    /// `qsa_long_score`, the whole call in one area.
    Long,
    /// `qsa_long_score` on a tile build.
    LongTile(usize, usize),
}

/// `[R][stride]` score words (poisoned where not written) plus `CANARY` guard bytes.
fn gpu_scores(gpu: &mut Gpu, sg: &SelGpu, s: &Sel, stride: usize, which: Scorer) -> Vec<u8> {
    let scores = poisoned(gpu, s.r * stride * 4 + CANARY);
    let sel = poisoned(gpu, s.r * CAP * 4);
    let p = sg.params(s, &sel);
    match which {
        Scorer::Long => qsa_long_score_group(gpu, &p, 0, s.r, &scores, stride).expect("long score"),
        Scorer::LongTile(nr, nb) => {
            let (tag, src) = tile_source(nr, nb);
            qsa_long_score_group_with(gpu, &p, 0, s.r, &scores, stride, &tag, &src, nr, nb)
                .expect("tile score")
        }
        Scorer::Rows16 | Scorer::FusedHelper => {
            let (module, src, kernel, grid) = if which == Scorer::Rows16 {
                (
                    SCORES_MODULE,
                    SCORES_SRC.to_string(),
                    ROWS16,
                    (s.b.div_ceil(256), s.r.div_ceil(16)),
                )
            } else {
                (
                    ORACLE_MODULE,
                    format!("{TENSOR_OPS_SRC}\n{ORACLE_KERNEL}"),
                    ORACLE,
                    (s.b.div_ceil(256), s.r),
                )
            };
            gpu.ensure_kernel_public(module, &src, kernel)
                .expect("score kernel");
            if s.b > 0 {
                let mut args = KernargBlob::new();
                args.push_ptr(sg.query.buf.as_ptr());
                args.push_ptr(sg.pooled.buf.as_ptr());
                args.push_ptr(scores.buf.as_ptr());
                args.push_i32(s.r as i32);
                args.push_i32(QSTRIDE as i32);
                args.push_i32(s.b as i32);
                args.push_i32(IDIM as i32);
                args.push_i32(C as i32);
                args.push_i32(s.p as i32);
                args.push_i32(stride as i32);
                args.pad_to(16);
                gpu.launch_kernel_blob(
                    kernel,
                    [grid.0 as u32, grid.1 as u32, 1],
                    [256, 1, 1],
                    0,
                    args.as_mut_slice(),
                )
                .expect("launch score");
            }
        }
    }
    gpu.hip.device_synchronize().expect("sync");
    let out = gpu.download_raw_bytes(&scores).expect("scores");
    gpu.free_tensor(scores).unwrap();
    gpu.free_tensor(sel).unwrap();
    out
}

/// First mismatch between two score areas over the live cells; non-live cells and the guard must
/// still be poison in both.
fn compare_scores(s: &Sel, stride: usize, a: &[u8], b: &[u8], what: &str) {
    let (wa, wb) = (
        bytes_f32(&a[..s.r * stride * 4]),
        bytes_f32(&b[..s.r * stride * 4]),
    );
    for row in 0..s.r {
        let live = s.visible_blocks(row);
        for blk in 0..stride {
            let (x, y) = (
                wa[row * stride + blk].to_bits(),
                wb[row * stride + blk].to_bits(),
            );
            if blk < live {
                assert_eq!(
                    x, y,
                    "{what}: row {row} block {blk}: {x:#010x} vs {y:#010x}"
                );
            } else {
                assert_eq!(
                    x, POISON_WORD,
                    "{what}: row {row} block {blk} (not live) written by A"
                );
                assert_eq!(
                    y, POISON_WORD,
                    "{what}: row {row} block {blk} (not live) written by B"
                );
            }
        }
    }
    assert!(
        a[s.r * stride * 4..].iter().all(|&x| x == POISON),
        "{what}: A wrote the guard"
    );
    assert!(
        b[s.r * stride * 4..].iter().all(|&x| x == POISON),
        "{what}: B wrote the guard"
    );
}

fn score_gate(gpu: &mut Gpu, s: &Sel, name: &str) {
    let sg = SelGpu::new(gpu, s);
    let stride = s.b + 3;
    let long = gpu_scores(gpu, &sg, s, stride, Scorer::Long);
    let long2 = gpu_scores(gpu, &sg, s, stride, Scorer::Long);
    assert_eq!(digest(&long), digest(&long2), "{name}: repeat digest");
    let rows16 = gpu_scores(gpu, &sg, s, stride, Scorer::Rows16);
    let fused = gpu_scores(gpu, &sg, s, stride, Scorer::FusedHelper);
    compare_scores(
        s,
        stride,
        &rows16,
        &fused,
        &format!("{name}: rows16 vs fused helper"),
    );
    compare_scores(
        s,
        stride,
        &long,
        &fused,
        &format!("{name}: qsa_long_score vs fused helper"),
    );
    compare_scores(
        s,
        stride,
        &long,
        &rows16,
        &format!("{name}: qsa_long_score vs rows16"),
    );
    println!(
        "score words identical: {name} (P={} R={} B={})",
        s.p, s.r, s.b
    );
    sg.free(gpu);
}

// ---------------------------------------------------------------------------------------------
// selection

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Fused,
    Public,
    Long,
    Set,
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
        Route::Public => {
            indexed_attention_select_batch_mirrored(gpu, &p, &mirror).expect("public select")
        }
        Route::Long => select_long(gpu, &p, Some(&mirror)).expect("long select"),
        Route::Set => select_long_set(gpu, &p, Some(&mirror)).expect("long set select"),
    };
    gpu.hip.device_synchronize().expect("sync");
    let out = SelOut {
        selected: gpu.download_raw_bytes(&selected).expect("selected"),
        mirror: gpu.download_raw_bytes(&mirror).expect("mirror"),
        persisted,
    };
    gpu.free_tensor(selected).unwrap();
    gpu.free_tensor(mirror).unwrap();
    out
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Every row of `got` but the last (set form: ascending live ids, then `-1`) holds the same set of token ids and
/// the same live length as the same row of `want` (the incumbent's ordered form); the last row is the incumbent's
/// ordered row itself.
fn assert_set_rows(want: &[u8], got: &[u8], rows: usize, name: &str) {
    let words = |b: &[u8], row: usize| -> Vec<i32> {
        b[row * CAP * 4..(row + 1) * CAP * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    for row in 0..rows {
        let (w, g) = (words(want, row), words(got, row));
        let live = w.iter().take_while(|&&x| x >= 0).count();
        assert!(
            w[live..].iter().all(|&x| x == -1),
            "{name}: row {row}: incumbent row is not live ids then -1"
        );
        let glive = g.iter().take_while(|&&x| x >= 0).count();
        assert_eq!(glive, live, "{name}: row {row}: live length");
        assert!(
            g[glive..].iter().all(|&x| x == -1),
            "{name}: row {row}: set row is not live ids then -1"
        );
        if row + 1 == rows {
            // The final row is the incumbent's ordered row, byte for byte.
            assert_eq!(w[..live], g[..glive], "{name}: row {row}: final row order");
            continue;
        }
        assert!(
            g[..glive].windows(2).all(|p| p[0] < p[1]),
            "{name}: row {row}: set row is not strictly ascending"
        );
        let mut sorted = w[..live].to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, g[..glive], "{name}: row {row}: selected set");
    }
}

fn select_gate(gpu: &mut Gpu, s: &Sel, name: &str, captured: Option<(&[u8], &[u8])>) {
    let sg = SelGpu::new(gpu, s);
    let fused = run_select(gpu, &sg, s, Route::Fused);
    let fused2 = run_select(gpu, &sg, s, Route::Fused);
    assert_eq!(
        digest(&fused.selected),
        digest(&fused2.selected),
        "{name}: incumbent repeat digest"
    );
    let public = run_select(gpu, &sg, s, Route::Public);
    assert_eq!(
        first_diff(&fused.selected, &public.selected),
        None,
        "{name}: fused vs public production route differ"
    );
    assert_eq!(
        first_diff(&fused.mirror, &public.mirror),
        None,
        "{name}: fused vs public mirror differ"
    );
    let long = run_select(gpu, &sg, s, Route::Long);
    let long2 = run_select(gpu, &sg, s, Route::Long);
    assert_eq!(
        digest(&long.selected),
        digest(&long2.selected),
        "{name}: select_long repeat digest"
    );
    let n = s.r * CAP * 4;
    if let Some(i) = first_diff(&fused.selected, &long.selected) {
        let (row, word) = (i / 4 / CAP, i / 4 % CAP);
        let w = |o: &SelOut| {
            i32::from_le_bytes(o.selected[i / 4 * 4..i / 4 * 4 + 4].try_into().unwrap())
        };
        panic!(
            "{name}: select_long differs from the production selector at row {row} slot {word} (byte {i} of {n}; \
             incumbent {} vs long {}; selected region {})",
            w(&fused),
            w(&long),
            if i < n { "live" } else { "canary" }
        );
    }
    assert!(
        long.selected[n..].iter().all(|&x| x == POISON),
        "{name}: select_long wrote past the selected rows"
    );
    assert_eq!(
        first_diff(&fused.mirror, &long.mirror),
        None,
        "{name}: mirror differs (incl. guard)"
    );
    assert!(
        long.persisted,
        "{name}: select_long did not report the mirror write"
    );
    println!(
        "persisted flags: fused {} public {} long {}",
        fused.persisted, public.persisted, long.persisted
    );
    if let Some((sel, mir)) = captured {
        assert_eq!(
            first_diff(&long.selected[..n], &sel[..n]),
            None,
            "{name}: vs captured selection"
        );
        assert_eq!(
            first_diff(&long.mirror[..CAP * 4], &mir[..CAP * 4]),
            None,
            "{name}: vs captured mirror"
        );
        println!("select_long == captured selection and mirror: {name}");
    }
    // The set arm: every row is the incumbent's set (ascending ids), the final row, the mirror and the
    // persisted flag are the incumbent's bytes.
    let set = run_select(gpu, &sg, s, Route::Set);
    let set2 = run_select(gpu, &sg, s, Route::Set);
    assert_eq!(
        digest(&set.selected),
        digest(&set2.selected),
        "{name}: select_long_set repeat digest"
    );
    assert_set_rows(&fused.selected[..n], &set.selected[..n], s.r, name);
    let last = (s.r - 1) * CAP * 4;
    assert_eq!(
        first_diff(&fused.selected[last..n], &set.selected[last..n]),
        None,
        "{name}: set arm final row is not the incumbent's ordered row"
    );
    assert!(
        set.selected[n..].iter().all(|&x| x == POISON),
        "{name}: select_long_set wrote past the selected rows"
    );
    assert_eq!(
        first_diff(&fused.mirror, &set.mirror),
        None,
        "{name}: set arm mirror differs (incl. guard)"
    );
    assert!(
        set.persisted,
        "{name}: select_long_set did not report the mirror write"
    );
    if let Some((sel, _)) = captured {
        assert_set_rows(
            &sel[..n],
            &set.selected[..n],
            s.r,
            &format!("{name} vs captured"),
        );
        println!("select_long_set rows == captured selection sets: {name}");
    }
    println!(
        "selection bytes identical: {name} (P={} R={} B={}; {n} bytes, {} launches/call)",
        s.p,
        s.r,
        s.b,
        qsa_long_select_launches(s.r, s.b).unwrap()
    );
    sg.free(gpu);
}

fn cases() -> Vec<(Keys, usize, usize)> {
    vec![
        (Keys::Random, 0, 1),
        (Keys::Random, 0, 3),
        (Keys::Random, 0, 5),
        (Keys::Random, 0, 33),
        (Keys::Random, 0, 517),
        (Keys::Random, 3, 517),
        (Keys::Random, 100, 1000),
        (Keys::Ties, 7, 4096),
        (Keys::Random, 2048, 2048),
        (Keys::Ties, 8192, 4096),
        (Keys::Random, 12288, 4096),
        (Keys::Ties, 16384, 2048),
        (Keys::Random, 28668, 4101),
        (Keys::Ties, 126976, 640),
    ]
}

#[test]
fn scores_are_bit_identical_to_the_incumbent_scorers() {
    let mut gpu = gpu_for_gate();
    for (i, (kind, p, r)) in cases().into_iter().enumerate() {
        score_gate(
            &mut gpu,
            &synthetic(kind, p, r, 0x9e37 + i as u64),
            &format!("case {i}"),
        );
    }
}

#[test]
fn select_long_matches_production_bytes() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    for (i, (kind, p, r)) in cases().into_iter().enumerate() {
        select_gate(
            &mut gpu,
            &synthetic(kind, p, r, 0x51ed + i as u64),
            &format!("case {i}"),
            None,
        );
    }
}

/// The routed selector (`indexed_attention_select_routed`) under every lab arm: admitted exactly
/// where the design admits it; the `select` arm and every decline are the incumbent's bytes, the
/// `select-set` arm is the incumbent's sets with its final row and mirror bytes. The attention
/// operands here are placeholders that the pair attention refuses, so `select-set-pair` must
/// decline the whole arm to the incumbent's bytes (its admitted form is
/// `routed_pair_arm_*` in qsa_long_prefill.rs).
#[test]
fn routed_select_follows_the_arm_and_keeps_the_bytes() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    let cases = [
        (Keys::Ties, 8192, 4096),
        (Keys::Random, 12288, 4096),
        (Keys::Random, 2048, 2048),
        (Keys::Ties, 126976, 640),
        // Not admitted: dense (the whole prefix is selected) and fewer rows than a chunk.
        (Keys::Random, 3, 517),
        (Keys::Random, 100, 1000),
        (Keys::Random, 8192, 100),
    ];
    let arms = [
        None,
        Some(QsaLongArm::Select),
        Some(QsaLongArm::SelectSet),
        Some(QsaLongArm::Incumbent),
        Some(QsaLongArm::SelectSetPair),
        Some(QsaLongArm::Attend),
        Some(QsaLongArm::Both),
    ];
    let scratch = poisoned(&mut gpu, 4096);
    for (i, (kind, p, r)) in cases.into_iter().enumerate() {
        let s = synthetic(kind, p, r, 0x7041 + i as u64);
        let sg = SelGpu::new(&mut gpu, &s);
        let fused = run_select(&mut gpu, &sg, &s, Route::Fused);
        let qualified = p + r > CAP && r >= 512;
        let n = s.r * CAP * 4;
        for arm in arms {
            Arc::make_mut(&mut gpu.flags).qwen4_qsa_long_arm = arm;
            let selected = poisoned(&mut gpu, s.r * CAP * 4 + CANARY);
            let mirror = poisoned(&mut gpu, CAP * 4 + CANARY);
            let params = sg.params(&s, &selected);
            let attention = IndexedAttentionAttentionBatch {
                q_with_gate: &scratch,
                full_keys: &scratch,
                full_values: &scratch,
                selected: &scratch,
                output: &scratch,
                rows: s.r,
                position_start: s.p,
                n_heads: 16,
                n_kv_heads: 2,
                head_dim: 256,
                budget_blocks: K,
                compress: C,
                capacity: CAP,
                full_capacity: s.p + s.r,
                format: QsaKvFormat::Fp8,
                shape_selected: CAP,
            };
            let admits = qsa_long_select_admits(&gpu, &params, &attention);
            let want = qualified
                && matches!(
                    arm,
                    None | Some(QsaLongArm::Select) | Some(QsaLongArm::SelectSet)
                );
            assert_eq!(
                admits.is_ok(),
                want,
                "case {i} arm {arm:?}: admission {admits:?}"
            );
            let set_form = admits == Ok(QsaLongArm::SelectSet);
            let routed = indexed_attention_select_routed(&mut gpu, &params, &attention, &mirror)
                .expect("routed select");
            let persisted = routed.mirror_written;
            assert!(
                !routed.pair_attention,
                "case {i} arm {arm:?}: the pair attention was admitted on placeholder operands"
            );
            if arm == Some(QsaLongArm::SelectSetPair) {
                assert_eq!(
                    matches!(admits, Err(QsaLongDecline::Attend(_))),
                    qualified,
                    "case {i}: pair arm admission {admits:?}"
                );
            }
            gpu.hip.device_synchronize().expect("sync");
            let got = gpu.download_raw_bytes(&selected).expect("selected");
            let got_mirror = gpu.download_raw_bytes(&mirror).expect("mirror");
            if want {
                assert!(persisted, "case {i} arm {arm:?}: mirror not reported");
            }
            if set_form {
                assert_set_rows(&fused.selected[..n], &got[..n], s.r, &format!("case {i}"));
                let last = (s.r - 1) * CAP * 4;
                assert_eq!(
                    first_diff(&fused.selected[last..n], &got[last..n]),
                    None,
                    "case {i} arm {arm:?}: final row bytes"
                );
            } else {
                assert_eq!(
                    first_diff(&fused.selected[..n], &got[..n]),
                    None,
                    "case {i} arm {arm:?}: selection bytes"
                );
            }
            assert!(
                got[n..].iter().all(|&x| x == POISON),
                "case {i} arm {arm:?}: wrote past the selected rows"
            );
            assert_eq!(
                first_diff(&fused.mirror, &got_mirror),
                None,
                "case {i} arm {arm:?}: mirror bytes"
            );
            gpu.free_tensor(selected).unwrap();
            gpu.free_tensor(mirror).unwrap();
        }
        println!(
            "routed select: case {i} (P={p} R={r}) admitted={qualified}: every arm as specified"
        );
        sg.free(&mut gpu);
    }
    Arc::make_mut(&mut gpu.flags).qwen4_qsa_long_arm = None;
    gpu.free_tensor(scratch).unwrap();
}

#[test]
fn tile_variants_are_bit_identical() {
    let mut gpu = gpu_for_gate();
    let s = synthetic(Keys::Ties, 4093, 1111, 77);
    let sg = SelGpu::new(&mut gpu, &s);
    let stride = s.b + 3;
    let want = gpu_scores(&mut gpu, &sg, &s, stride, Scorer::Rows16);
    for (nr, nb) in [(4, 4), (4, 2), (2, 4), (2, 8), (8, 2), (1, 8), (3, 3)] {
        let got = gpu_scores(&mut gpu, &sg, &s, stride, Scorer::LongTile(nr, nb));
        compare_scores(
            &s,
            stride,
            &got,
            &want,
            &format!("tile {nr}x{nb} vs rows16"),
        );
    }
    sg.free(&mut gpu);
}

// ---------------------------------------------------------------------------------------------
// real captures

fn fixture_dirs() -> Vec<std::path::PathBuf> {
    let root = std::env::var("QSA_LONG_FIXTURES")
        .expect("real_* tests need QSA_LONG_FIXTURES=<dir of qsa-long-fixture-v1 captures>");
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
    sel: Sel,
    selected: Vec<u8>,
    new_mirror: Vec<u8>,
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
        "{}: geometry",
        dir.display()
    );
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
    let (p, r, b) = (u("P"), u("R"), u("B"));
    assert_eq!(b, (p + r) / C);
    Capture {
        name: dir.file_name().unwrap().to_string_lossy().into_owned(),
        sel: Sel {
            p,
            r,
            b,
            query: bytes_f32(&file("index-projection.f32")),
            pooled: bytes_u16(&file("pooled.bf16")),
        },
        selected: file("selected.i32"),
        new_mirror: file("new-mirror.i32"),
    }
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES"]
fn real_capture_bytes() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    for dir in fixture_dirs() {
        let cap = load_capture(&dir);
        println!(
            "== {} P={} R={} B={}",
            cap.name, cap.sel.p, cap.sel.r, cap.sel.b
        );
        score_gate(&mut gpu, &cap.sel, &cap.name);
        select_gate(
            &mut gpu,
            &cap.sel,
            &cap.name,
            Some((&cap.selected, &cap.new_mirror)),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// timing

/// Rows per score group of the lab loops (fits the 64 MiB score budget).
fn group_rows(bound: usize, rows: usize) -> usize {
    ((64usize << 20) / (bound.max(1) * 4) / 16 * 16)
        .clamp(16, rows.max(16))
        .min(rows)
}

struct Timing {
    rows16_ms: f64,
    long_ms: f64,
    fused_ms: f64,
    public_ms: f64,
    long_all_in_ms: f64,
    flops: f64,
}

fn time_call(gpu: &mut Gpu, s: &Sel) -> Timing {
    let sg = SelGpu::new(gpu, s);
    let selected = poisoned(gpu, s.r * CAP * 4 + CANARY);
    let mirror = poisoned(gpu, CAP * 4 + CANARY);
    let g = group_rows(s.b, s.r);
    let stride = s.b.max(1);
    let scores = poisoned(gpu, g * stride * 4);
    gpu.ensure_kernel_public(SCORES_MODULE, SCORES_SRC, ROWS16)
        .expect("rows16");
    let p = sg.params(s, &selected);
    let rows16_ms = time_ms(gpu, &mut |gpu| {
        let mut g0 = 0;
        while g0 < s.r {
            let n = g.min(s.r - g0);
            let mut args = KernargBlob::new();
            // SAFETY: row g0 is inside the uploaded query rows.
            args.push_ptr(
                unsafe { (sg.query.buf.as_ptr() as *mut f32).add(g0 * QSTRIDE) } as *const _,
            );
            args.push_ptr(sg.pooled.buf.as_ptr());
            args.push_ptr(scores.buf.as_ptr());
            for v in [n, QSTRIDE, s.b, IDIM, C, s.p + g0, stride] {
                args.push_i32(v as i32);
            }
            args.pad_to(16);
            gpu.launch_kernel_blob(
                ROWS16,
                [s.b.div_ceil(256) as u32, n.div_ceil(16) as u32, 1],
                [256, 1, 1],
                0,
                args.as_mut_slice(),
            )
            .expect("rows16");
            g0 += n;
        }
    });
    let long_ms = time_ms(gpu, &mut |gpu| {
        let mut g0 = 0;
        while g0 < s.r {
            let n = g.min(s.r - g0);
            qsa_long_score_group(gpu, &p, g0, n, &scores, stride).expect("long score");
            g0 += n;
        }
    });
    let fused_ms = time_ms(gpu, &mut |gpu| {
        indexed_attention_select_batch_pm_arm(gpu, &p, Some(&mirror), QsaSelectPmArm::Hipcc)
            .expect("fused");
    });
    let public_ms = time_ms(gpu, &mut |gpu| {
        indexed_attention_select_batch_mirrored(gpu, &p, &mirror).expect("public");
    });
    let long_all_in_ms = time_ms(gpu, &mut |gpu| {
        select_long(gpu, &p, Some(&mirror)).expect("select_long");
    });
    gpu.free_tensor(scores).unwrap();
    gpu.free_tensor(selected).unwrap();
    gpu.free_tensor(mirror).unwrap();
    let t = Timing {
        rows16_ms,
        long_ms,
        fused_ms,
        public_ms,
        long_all_in_ms,
        flops: s.flops(),
    };
    sg.free(gpu);
    t
}

fn report(name: &str, s: &Sel, t: &Timing) {
    let tf = |ms: f64| t.flops / (ms * 1e-3) / 1e12;
    println!(
        "RESULT {name} P={} R={} B={} score_GF={:.1} | rows16 {:.3} ms {:.2} TF/s | long {:.3} ms {:.2} TF/s | \
         fused {:.3} ms | public {:.3} ms | select_long all-in {:.3} ms (filter+overhead {:.3} ms, {} launches)",
        s.p,
        s.r,
        s.b,
        t.flops / 1e9,
        t.rows16_ms,
        tf(t.rows16_ms),
        t.long_ms,
        tf(t.long_ms),
        t.fused_ms,
        t.public_ms,
        t.long_all_in_ms,
        t.long_all_in_ms - t.long_ms,
        qsa_long_select_launches(s.r, s.b).unwrap()
    );
}

#[test]
#[ignore = "timing table; run on an idle card"]
fn tile_table() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    for (p, r) in [(16384usize, 4096usize), (126976, 4096)] {
        let s = synthetic(Keys::Random, p, r, 5);
        let sg = SelGpu::new(&mut gpu, &s);
        let selected = poisoned(&mut gpu, s.r * CAP * 4);
        let g = group_rows(s.b, s.r);
        let stride = s.b;
        let scores = poisoned(&mut gpu, g * stride * 4);
        let par = sg.params(&s, &selected);
        let flops = s.flops();
        for (nr, nb) in [
            (4, 4),
            (4, 2),
            (2, 4),
            (2, 8),
            (8, 2),
            (4, 1),
            (2, 2),
            (1, 8),
            (1, 4),
            (3, 4),
            (6, 2),
        ] {
            let ms = time_ms(&mut gpu, &mut |gpu| {
                let mut g0 = 0;
                while g0 < s.r {
                    let n = g.min(s.r - g0);
                    let (tag, src) = tile_source(nr, nb);
                    qsa_long_score_group_with(
                        gpu, &par, g0, n, &scores, stride, &tag, &src, nr, nb,
                    )
                    .expect("tile");
                    g0 += n;
                }
            });
            println!(
                "TILE P={p} R={r} B={} nr={nr} nb={nb}: {ms:.3} ms {:.2} TF/s",
                s.b,
                flops / (ms * 1e-3) / 1e12
            );
        }
        gpu.free_tensor(scores).unwrap();
        gpu.free_tensor(selected).unwrap();
        sg.free(&mut gpu);
    }
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES; timing, run on an idle card"]
fn real_timing() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    for dir in fixture_dirs() {
        let cap = load_capture(&dir);
        let t = time_call(&mut gpu, &cap.sel);
        report(&cap.name, &cap.sel, &t);
    }
}

/// Whole-prompt selector cost: every forward of a `pp`-token prompt in 4,096-row chunks (the last
/// one the remainder), ten layers each, on synthetic operands of the right shape. Score time is data
/// independent; the filter time of synthetic random keys is only indicative (the real-capture rows
/// of `real_timing` are the filter evidence). Prints ms per 1,000 tokens.
#[test]
#[ignore = "timing table; run on an idle card"]
fn pass_table() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).expect("reserve");
    for pp in [18432usize, 131072] {
        let mut forwards = Vec::new();
        let mut p = 0;
        while p < pp {
            let r = 4096.min(pp - p);
            forwards.push((p, r));
            p += r;
        }
        let (mut r16, mut long, mut fused, mut public, mut all_in, mut flops, mut launches) =
            (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
        for (i, &(p, r)) in forwards.iter().enumerate() {
            let s = synthetic(Keys::Random, p, r, 0xfeed + i as u64);
            let t = time_call(&mut gpu, &s);
            r16 += t.rows16_ms;
            long += t.long_ms;
            fused += t.fused_ms;
            public += t.public_ms;
            all_in += t.long_all_in_ms;
            flops += t.flops;
            launches += qsa_long_select_launches(r, s.b).unwrap();
        }
        // Ten full-attention layers per forward; per 1,000 tokens.
        let per_1k = |ms: f64| ms * 10.0 / (pp as f64 / 1000.0);
        println!(
            "PASS pp{pp}: score-only rows16 {:.3} ms/1k ({:.2} TF/s) | qsa_long_score {:.3} ms/1k ({:.2} TF/s) | \
             fused {:.3} | production {:.3} | select_long all-in {:.3} (filter+overhead {:.3}) ms/1k | {} launches/layer-pass",
            per_1k(r16),
            flops / (r16 * 1e-3) / 1e12,
            per_1k(long),
            flops / (long * 1e-3) / 1e12,
            per_1k(fused),
            per_1k(public),
            per_1k(all_in),
            per_1k(all_in - long),
            launches
        );
    }
}
