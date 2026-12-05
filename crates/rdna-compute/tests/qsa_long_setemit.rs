// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Gate tests of the long-prompt QSA set-emit rank stage (`rdna_compute::qsa_long_setemit`, Qwen4 35B
//! geometry: compress 4, budget 512 blocks, row capacity 2051).
//!
//! 1. `set_emit_matches_the_cpu_ranking_on_adversarial_scores` drives the kernel directly on crafted score rows
//!    (ties at the cutoff, all-equal, all-zero, +inf, sampler-aliasing and monotone rows, rows on both sides of
//!    the 512-block, 2048-candidate and 32768-block boundaries) and compares every `R*C*4` output byte with an
//!    independent CPU ranking (integer key `bits(score) << 32 | (0xffffffff - block)`, winners sorted ascending,
//!    expanded, tail, `-1` fill). Unread score cells are NaN, guard words past each row stay poisoned.
//! 2. `#[ignore]`d `real_captures_set_equal_to_production` (`QSA_LONG_FIXTURES=<dir>`): real 18K / 128K captures.
//!    Per row the id SET must equal the production row's set (as sets, bytes of the ascending form), the
//!    final row selected by the existing one-row mirrored call and the mirror must equal the production bytes.
//! 3. `#[ignore]`d `real_stage_timing`: rank-stage time of the set-emit arm against the incumbent routes on the
//!    real pooled keys, ms per 1000 tokens (10 QSA layers) over the whole prompt grid.
//!
//!   cargo test -p rdna-compute --release --features lab --test qsa_long_setemit -- --nocapture
//!   QSA_LONG_FIXTURES=<dir> cargo test -p rdna-compute --release --features lab --test qsa_long_setemit -- --ignored --nocapture real_
#![cfg(feature = "lab")]

use rdna_compute::qsa_long_setemit::{
    qsa_long_set_emit, qsa_long_set_select_lab, QsaLongLabMode, QsaLongSetEmit,
    QSA_LONG_SETEMIT_STAT_WORDS,
};
use rdna_compute::tensor_ops::{
    indexed_attention_select_batch_bf16_split_arm, indexed_attention_select_batch_mirrored,
    reserve_qsa_bf16_split_scratch, IndexedAttentionSelectBatch, QsaBf16SplitArm, QsaFilterKnobs,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest, Sha256};

const C: usize = 4;
const K: usize = 512;
const CAP: usize = K * C + C - 1; // 2051
const IHEADS: usize = 4;
const IDIM: usize = 128;
const QSTRIDE: usize = (IHEADS + 1) * IDIM;
const POISON_WORD: u32 = 0xa5a5_a5a5;
const CANARY_WORDS: usize = 1024;

fn gpu_for_gate() -> Gpu {
    let gpu = Gpu::init().expect("set-emit qualification requires a working GPU");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "set-emit qualification is gfx1201 only (got {})",
        gpu.arch
    );
    gpu
}

fn mix(x: u64) -> u32 {
    let mut h = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 32;
    h as u32
}

fn unit(x: u64) -> f32 {
    (mix(x) >> 8) as f32 / 16_777_216.0
}

fn bytes_i32(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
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
    format!("{:x}", Sha256::digest(b))
}

fn upload_raw(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[bytes.len().max(4)], DType::Raw)
        .expect("alloc raw");
    if !bytes.is_empty() {
        gpu.hip.memcpy_htod(&t.buf, bytes).expect("raw upload");
    }
    t
}

fn poisoned(gpu: &mut Gpu, words: usize) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[words * 4], DType::Raw)
        .expect("alloc poisoned");
    gpu.hip.memset(&t.buf, 0xa5, t.byte_size()).expect("poison");
    t
}

// ---------------------------------------------------------------------------------------------
// CPU reference

fn rank_key(score: f32, block: usize) -> u64 {
    ((score.to_bits() as u64) << 32) | (0xffff_ffffu64 - block as u64)
}

/// One output row of the set-emit stage: winners ascending (expanded), tail, `-1`.
fn cpu_set_row(scores: &[f32], visible: usize, block_count: usize) -> Vec<i32> {
    let rbc = (visible / C).min(block_count);
    let chosen = rbc.min(K);
    let mut winners: Vec<usize> = if chosen == rbc {
        (0..rbc).collect()
    } else {
        let mut ids: Vec<usize> = (0..rbc).collect();
        ids.sort_unstable_by_key(|&b| std::cmp::Reverse(rank_key(scores[b], b)));
        ids.truncate(chosen);
        ids
    };
    winners.sort_unstable();
    let mut row = Vec::with_capacity(CAP);
    for b in winners {
        for s in 0..C {
            row.push((b * C + s) as i32);
        }
    }
    for t in rbc * C..visible {
        if row.len() < CAP {
            row.push(t as i32);
        }
    }
    row.resize(CAP, -1);
    row
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    Uniform,
    Ties,
    Const,
    Zero,
    Inf,
    TopTies,
    Alias,
    Descend,
    Ascend,
    Cluster,
}
const KINDS: [Kind; 10] = [
    Kind::Uniform,
    Kind::Ties,
    Kind::Const,
    Kind::Zero,
    Kind::Inf,
    Kind::TopTies,
    Kind::Alias,
    Kind::Descend,
    Kind::Ascend,
    Kind::Cluster,
];

fn score_cell(kind: Kind, seed: u64, row: usize, b: usize, rbc: usize) -> f32 {
    let h = |x: u64| unit(seed ^ x.wrapping_mul(0x1000_0000_01b3) ^ ((row as u64) << 40));
    match kind {
        Kind::Uniform => 40.0 * h(b as u64).powi(3),
        Kind::Ties => (mix(seed ^ (b as u64) ^ ((row as u64) << 32)) % 8) as f32 * 0.25,
        Kind::Const => 1.5,
        Kind::Zero => 0.0,
        Kind::Inf => {
            let x = h(b as u64);
            if x < 0.03 {
                f32::INFINITY
            } else if x < 0.4 {
                0.0
            } else {
                x * 10.0
            }
        }
        // 1200 blocks at one high value scattered over the row (ties straddle the 512th key), rest low
        Kind::TopTies => {
            if mix(seed ^ (b as u64) ^ ((row as u64) << 32)) % (rbc.max(1200) as u32) < 1200 {
                7.0
            } else {
                h(b as u64)
            }
        }
        // a stride-4 sampler sees only every fourth block: make exactly those tiny
        Kind::Alias => {
            if b % 4 == 0 {
                1e-6 * h(b as u64)
            } else {
                1.0 + h(b as u64)
            }
        }
        Kind::Descend => 100.0 - b as f32 * 0.001,
        Kind::Ascend => b as f32 * 0.001 + h(b as u64) * 1e-4,
        // one contiguous run of high scores, uniform noise elsewhere
        Kind::Cluster => {
            if (b * 7 / rbc.max(1)) == 3 {
                50.0 + h(b as u64)
            } else {
                h(b as u64) * 5.0
            }
        }
    }
}

struct Case {
    p: usize,
    r: usize,
}

/// Compare the kernel's rows with the CPU ranking; the first differing row names the failure.
fn check_rows(
    got: &[i32],
    scores: &[f32],
    stride: usize,
    c: &Case,
    block_count: usize,
) -> Result<(), String> {
    for r in 0..c.r {
        let visible = c.p + r + 1;
        let rbc = (visible / C).min(block_count);
        let want = cpu_set_row(&scores[r * stride..r * stride + rbc], visible, block_count);
        let g = &got[r * CAP..(r + 1) * CAP];
        if g != want.as_slice() {
            let k = (0..CAP).find(|&i| g[i] != want[i]).unwrap();
            let gs: std::collections::BTreeSet<i32> =
                g.iter().copied().filter(|&t| t >= 0).collect();
            let ws: std::collections::BTreeSet<i32> =
                want.iter().copied().filter(|&t| t >= 0).collect();
            return Err(format!(
                "row {r} (rbc {rbc}): slot {k} got {} want {}; set differs: {} (extra {:?}, missing {:?})",
                g[k],
                want[k],
                gs != ws,
                gs.difference(&ws).next(),
                ws.difference(&gs).next()
            ));
        }
    }
    Ok(())
}

fn run_case(gpu: &mut Gpu, kind: Kind, c: &Case, seed: u64) -> (Vec<u32>, usize) {
    let block_count = (c.p + c.r) / C;
    let stride = block_count + 5;
    let mut scores = vec![f32::from_bits(0x7fc0_0000); c.r * stride + 32];
    for r in 0..c.r {
        let rbc = ((c.p + r + 1) / C).min(block_count);
        for b in 0..rbc {
            scores[r * stride + b] = score_cell(kind, seed, r, b, rbc);
        }
    }
    let scores_t = gpu
        .alloc_tensor(&[scores.len()], DType::F32)
        .expect("scores");
    gpu.hip
        .memcpy_htod(
            &scores_t.buf,
            &scores
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("upload");
    let out = poisoned(gpu, c.r * CAP + CANARY_WORDS);
    let stats = upload_raw(gpu, &[0u8; 4 * QSA_LONG_SETEMIT_STAT_WORDS]);
    qsa_long_set_emit(
        gpu,
        &QsaLongSetEmit {
            scores: scores_t.buf.as_ptr(),
            selected: out.buf.as_ptr(),
            stats: stats.buf.as_ptr(),
            score_stride: stride,
            rows: c.r,
            block_count,
            budget_blocks: K,
            compress: C,
            position_start: c.p,
            capacity: CAP,
        },
    )
    .expect("set emit");
    gpu.hip.device_synchronize().expect("sync");
    let bytes = gpu.download_raw_bytes(&out).expect("download");
    let words = bytes_i32(&bytes);
    assert!(
        words[c.r * CAP..].iter().all(|&w| w as u32 == POISON_WORD),
        "{kind:?} {}+{}: a write landed past the last row",
        c.p,
        c.r
    );
    let st: Vec<u32> = gpu
        .download_raw_bytes(&stats)
        .expect("stats")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let res = check_rows(&words[..c.r * CAP], &scores, stride, c, block_count);
    gpu.free_tensor(scores_t).unwrap();
    gpu.free_tensor(out).unwrap();
    gpu.free_tensor(stats).unwrap();
    if let Err(e) = res {
        panic!("{kind:?} P={} R={}: {e}", c.p, c.r);
    }
    (st, block_count)
}

#[test]
fn set_emit_matches_the_cpu_ranking_on_adversarial_scores() {
    let mut gpu = gpu_for_gate();
    let cases = [
        Case { p: 0, r: 2400 },     // b 0..600: identity, 512 boundary, small
        Case { p: 4000, r: 300 },   // b ~1000..1075
        Case { p: 8000, r: 400 },   // b 2000..2100: the 2048-candidate boundary
        Case { p: 16000, r: 300 },  // b ~4000..4075
        Case { p: 126000, r: 300 }, // b ~31500
        Case { p: 131000, r: 72 },  // b up to 32768
    ];
    println!("kind          case              repaired/rows   mean candidates");
    for kind in KINDS {
        for (i, c) in cases.iter().enumerate() {
            let (st, blocks) = run_case(&mut gpu, kind, c, 1000 + i as u64);
            let mean = if st[2] > 0 {
                st[1] as f64 / st[2] as f64
            } else {
                0.0
            };
            println!(
                "{:<13} P={:<6} R={:<5} B={:<5} {:>4}/{:<5}   {:.0}",
                format!("{kind:?}"),
                c.p,
                c.r,
                blocks,
                st[0],
                st[2],
                mean
            );
        }
    }
}

#[test]
fn the_checker_names_every_planted_mutation() {
    let (p, r) = (4000usize, 40usize);
    let block_count = (p + r) / C;
    let stride = block_count;
    let mut scores = vec![0f32; r * stride];
    for row in 0..r {
        for b in 0..(p + row + 1) / C {
            scores[row * stride + b] = score_cell(Kind::Ties, 7, row, b, (p + row + 1) / C);
        }
    }
    let c = Case { p, r };
    let mut good = Vec::new();
    for row in 0..r {
        let visible = p + row + 1;
        let rbc = (visible / C).min(block_count);
        good.extend(cpu_set_row(
            &scores[row * stride..row * stride + rbc],
            visible,
            block_count,
        ));
    }
    check_rows(&good, &scores, stride, &c, block_count).expect("positive control");
    let mutants: [(&str, Box<dyn Fn(&mut Vec<i32>)>); 5] = [
        (
            "descending order",
            Box::new(|g: &mut Vec<i32>| g[..CAP].reverse()),
        ),
        (
            "one winner swapped for a non-winner",
            Box::new(|g: &mut Vec<i32>| g[10] += 4),
        ),
        (
            "tail dropped",
            Box::new(|g: &mut Vec<i32>| {
                let row = &mut g[(r - 1) * CAP..r * CAP];
                let live = row.iter().rposition(|&t| t >= 0).unwrap();
                row[live] = -1;
            }),
        ),
        (
            "dirty padding",
            Box::new(|g: &mut Vec<i32>| g[CAP * 3 - 1] = 9),
        ),
        (
            "last winner shifted by one block",
            Box::new(|g: &mut Vec<i32>| {
                // exchange the largest kept id of row 5 with the smallest non-kept id
                let row = &mut g[5 * CAP..6 * CAP];
                let last = row.iter().rposition(|&t| t >= 0 && t % 4 == 3).unwrap();
                row[last] -= 4;
            }),
        ),
    ];
    for (name, m) in mutants {
        let mut bad = good.clone();
        m(&mut bad);
        assert!(
            check_rows(&bad, &scores, stride, &c, block_count).is_err(),
            "mutant passed: {name}"
        );
    }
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
    p: usize,
    r: usize,
    b: usize,
    pooled_capacity: usize,
    index: Vec<f32>,
    pooled: Vec<u16>,
    selected: Vec<u8>,
    new_mirror: Vec<u8>,
}

fn load_capture(dir: &std::path::Path, with_selected: bool) -> Capture {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).expect("manifest"))
            .expect("json");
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
    Capture {
        name: dir.file_name().unwrap().to_string_lossy().into_owned(),
        p: u("P"),
        r: u("R"),
        b: u("B"),
        pooled_capacity: u("pooled_capacity"),
        index: bytes_f32(&file("index-projection.f32")),
        pooled: bytes_u16(&file("pooled.bf16")),
        selected: if with_selected {
            file("selected.i32")
        } else {
            Vec::new()
        },
        new_mirror: if with_selected {
            file("new-mirror.i32")
        } else {
            Vec::new()
        },
    }
}

/// Ascending physical id per row (`-1` fill): the set form of a production ordered row.
fn to_set_form(sel: &[u8], rows: usize) -> Vec<i32> {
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
    out
}

struct Dev {
    query: GpuTensor,
    pooled: GpuTensor,
}
impl Dev {
    fn new(gpu: &mut Gpu, index: &[f32], pooled: &[u16]) -> Self {
        let pt = gpu
            .alloc_tensor(&[pooled.len().max(1)], DType::BF16)
            .expect("pooled");
        gpu.hip
            .memcpy_htod(&pt.buf, &u16_bytes(pooled))
            .expect("pooled upload");
        Self {
            query: gpu.upload_f32(index, &[index.len()]).expect("query"),
            pooled: pt,
        }
    }
    fn free(self, gpu: &mut Gpu) {
        gpu.free_tensor(self.query).unwrap();
        gpu.free_tensor(self.pooled).unwrap();
    }
    fn params<'a>(
        &'a self,
        selected: &'a GpuTensor,
        p: usize,
        r: usize,
        b: usize,
        shape_blocks: usize,
    ) -> IndexedAttentionSelectBatch<'a> {
        IndexedAttentionSelectBatch {
            query: &self.query,
            pooled: &self.pooled,
            pooled_bf16: None,
            pooled_bf16_valid_blocks: 0,
            selected,
            rows: r,
            query_row_stride: QSTRIDE,
            block_count: b,
            index_heads: IHEADS,
            index_dim: IDIM,
            budget_blocks: K,
            compress: C,
            position_start: p,
            capacity: CAP,
            shape_blocks,
        }
    }
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES"]
fn real_captures_set_equal_to_production() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).ok();
    let mut total_rows = 0usize;
    for dir in fixture_dirs() {
        let cap = load_capture(&dir, true);
        let dev = Dev::new(&mut gpu, &cap.index, &cap.pooled);
        let selected = poisoned(&mut gpu, cap.r * CAP + CANARY_WORDS);
        let final_row = poisoned(&mut gpu, CAP + CANARY_WORDS);
        let mirror = poisoned(&mut gpu, CAP + CANARY_WORDS);
        let stats = upload_raw(&mut gpu, &[0u8; 4 * QSA_LONG_SETEMIT_STAT_WORDS]);
        let p = dev.params(&selected, cap.p, cap.r, cap.b, cap.pooled_capacity);
        let lab = qsa_long_set_select_lab(
            &mut gpu,
            &p,
            &final_row,
            &mirror,
            Some(&stats),
            QsaLongLabMode::Full,
        )
        .expect("set select lab");
        gpu.hip.device_synchronize().expect("sync");
        let got = bytes_i32(&gpu.download_raw_bytes(&selected).expect("selected"));
        let want = to_set_form(&cap.selected, cap.r);
        // per-row set identity (both sides ascending with -1 fill)
        let mut bad_rows = 0usize;
        let mut first = None;
        for r in 0..cap.r {
            if got[r * CAP..(r + 1) * CAP] != want[r * CAP..(r + 1) * CAP] {
                bad_rows += 1;
                first.get_or_insert(r);
            }
        }
        assert!(
            got[cap.r * CAP..].iter().all(|&w| w as u32 == POISON_WORD),
            "{}: a write landed past the last row",
            cap.name
        );
        // final row (ordered bytes) and mirror against production
        let final_got = gpu.download_raw_bytes(&final_row).expect("final");
        let want_final = &cap.selected[(cap.r - 1) * CAP * 4..cap.r * CAP * 4];
        let mirror_got = if lab.mirror_persisted {
            gpu.download_raw_bytes(&mirror).expect("mirror")[..CAP * 4].to_vec()
        } else {
            final_got[..CAP * 4].to_vec()
        };
        let final_ok = &final_got[..CAP * 4] == want_final;
        let mirror_ok = mirror_got == cap.new_mirror;
        let st: Vec<u32> = gpu
            .download_raw_bytes(&stats)
            .expect("stats")
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        println!(
            "{:<28} P={:<6} R={:<5} B={:<5} rows_differ={bad_rows} final_row_bytes={} mirror_bytes={} \
             persisted={} group={} emit_launches={} repaired={}/{} mean_cand={:.0}",
            cap.name,
            cap.p,
            cap.r,
            cap.b,
            if final_ok { "identical" } else { "DIFFER" },
            if mirror_ok { "identical" } else { "DIFFER" },
            lab.mirror_persisted,
            lab.group_rows,
            lab.emit_launches,
            st[0],
            st[2],
            if st[2] > 0 { st[1] as f64 / st[2] as f64 } else { 0.0 }
        );
        assert_eq!(
            bad_rows, 0,
            "{}: {bad_rows} rows differ from production as sets, first row {first:?}",
            cap.name
        );
        assert!(
            final_ok,
            "{}: final row bytes differ from production",
            cap.name
        );
        assert!(
            mirror_ok,
            "{}: mirror bytes differ from production",
            cap.name
        );
        total_rows += cap.r;
        for t in [selected, final_row, mirror, stats] {
            gpu.free_tensor(t).unwrap();
        }
        dev.free(&mut gpu);
    }
    println!("set-equal rows: {total_rows}");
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

/// Rank-stage time over the prompt grid on real pooled keys and index rows (the largest-B capture supplies the
/// pooled keys, a 4096-row capture the index rows). Prints per-chunk ms and ms per 1000 tokens over 10 layers.
#[test]
#[ignore = "needs QSA_LONG_FIXTURES; timing: run exclusive on a quiet card"]
fn real_stage_timing() {
    let mut gpu = gpu_for_gate();
    reserve_qsa_bf16_split_scratch(&mut gpu, DType::BF16, 32768 + 64).ok();
    let dirs = fixture_dirs();
    for (tag, pp) in [("p18432-l9-", 18432usize), ("p131072-l9-", 131072usize)] {
        let names: Vec<_> = dirs
            .iter()
            .filter(|d| d.file_name().unwrap().to_string_lossy().starts_with(tag))
            .collect();
        if names.is_empty() {
            println!("{tag}: no fixtures, skipped");
            continue;
        }
        let caps: Vec<Capture> = names.iter().map(|d| load_capture(d, false)).collect();
        let big = caps.iter().max_by_key(|c| c.b).unwrap();
        let rows_cap = caps
            .iter()
            .find(|c| c.r == 4096)
            .unwrap_or_else(|| caps.iter().max_by_key(|c| c.r).unwrap());
        let dev = Dev::new(&mut gpu, &rows_cap.index, &big.pooled);
        let chunks: Vec<(usize, usize)> = if pp == 18432 {
            vec![
                (0, 4096),
                (4096, 4096),
                (8192, 4096),
                (12288, 4096),
                (16384, 2048),
            ]
        } else {
            (0..32).map(|k| (k * 4096, 4096)).collect()
        };
        println!(
            "== {tag} pooled from {} (B {}), index rows from {}",
            big.name, big.b, rows_cap.name
        );
        println!("P      R     B     score_only emit_only final_row | set(emit+final) public_rank filter_arm_rank  (ms per layer-chunk)");
        let mut sums = [0f64; 6];
        for (p0, r) in chunks {
            let b = (p0 + r) / C;
            assert!(
                b <= big.b && r <= rows_cap.index.len() / QSTRIDE,
                "shape outside the captured operands"
            );
            let selected = poisoned(&mut gpu, r * CAP + CANARY_WORDS);
            let final_row = poisoned(&mut gpu, CAP);
            let mirror = poisoned(&mut gpu, CAP);
            let p = dev.params(&selected, p0, r, b, big.pooled_capacity);
            let lab = |gpu: &mut Gpu, mode| {
                qsa_long_set_select_lab(gpu, &p, &final_row, &mirror, None, mode).expect("lab");
            };
            lab(&mut gpu, QsaLongLabMode::Full);
            let score = time_ms(&mut gpu, &mut |g| lab(g, QsaLongLabMode::ScoreOnly));
            let emit = time_ms(&mut gpu, &mut |g| lab(g, QsaLongLabMode::EmitOnly));
            // the final row alone (existing one-row mirrored call)
            let last_query = dev.query.sub_offset((r - 1) * QSTRIDE, QSTRIDE);
            let one = IndexedAttentionSelectBatch {
                query: &last_query,
                rows: 1,
                position_start: p0 + r - 1,
                ..dev.params(&final_row, p0, 1, b, big.pooled_capacity)
            };
            let fin = time_ms(&mut gpu, &mut |g| {
                indexed_attention_select_batch_mirrored(g, &one, &mirror).expect("final row");
            });
            let full = time_ms(&mut gpu, &mut |g| lab(g, QsaLongLabMode::Full));
            let public = time_ms(&mut gpu, &mut |g| {
                indexed_attention_select_batch_mirrored(g, &p, &mirror).expect("public");
            });
            let filt = time_ms(&mut gpu, &mut |g| {
                indexed_attention_select_batch_bf16_split_arm(
                    g,
                    &p,
                    Some(&mirror),
                    QsaBf16SplitArm::Filter(QsaFilterKnobs::default()),
                    false,
                    false,
                )
                .expect("filter arm");
            });
            println!(
                "{p0:<6} {r:<5} {b:<5} {score:>9.3} {emit:>9.3} {fin:>9.3} | {full:>9.3} (rank {:>7.3}) {:>9.3} {:>9.3}",
                emit + fin,
                public - score,
                filt - score
            );
            for (s, v) in
                sums.iter_mut()
                    .zip([score, emit, fin, full, public - score, filt - score])
            {
                *s += v;
            }
            for t in [selected, final_row, mirror] {
                gpu.free_tensor(t).unwrap();
            }
        }
        let per_1k = |ms: f64| ms * 10.0 / pp as f64 * 1000.0;
        println!(
            "ms per 1k tokens (10 layers): score_only {:.3} | set emit {:.3} + final row {:.3} = set rank {:.3} \
             (set total with score {:.3}) | incumbent public rank {:.3} | forced filter-trio rank {:.3}",
            per_1k(sums[0]),
            per_1k(sums[1]),
            per_1k(sums[2]),
            per_1k(sums[1] + sums[2]),
            per_1k(sums[3]),
            per_1k(sums[4]),
            per_1k(sums[5]),
        );
        dev.free(&mut gpu);
    }
}
