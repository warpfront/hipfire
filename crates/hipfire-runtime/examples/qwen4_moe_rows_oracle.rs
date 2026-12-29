// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! qwen4_moe_rows_oracle — byte oracle of the Qwen4 35B-A3B row-exact verify window's
//! few-row routed kernels (exact gfx1201) against the one-row decode singletons, on REAL
//! artifact tensors, every layer, 1..=16 rows.
//!
//! Kernels under test (each launched once over R rows) and their references (the singleton
//! launched R times, once per row, on that row's views):
//!   * router: `moe_router_softmax_topk_k8_wave64_bf16rt_rows` vs
//!     `moe_router_softmax_topk_k8_wave64_bf16rt`, `norm_topk` on and off;
//!   * gate_up: `gemv_mq4g256v2_moe_gate_up_k8_dedup_bf16rt_rows`
//!     (`Gpu::qwen4_moe_gate_up_dedup_bf16rt_rows`) vs `Gpu::gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt`
//!     (the `..._k2048_nolds_bf16rt_gfx1201` kernel), activation rows as the router's, routes as
//!     the down's;
//!   * down: the expert-deduplicating pair `gemv_mq4g128v2_moe_down_dedup_bf16rt_rows` +
//!     `gemv_mq4g128v2_moe_down_combine_bf16rt_rows` (`Gpu::qwen4_moe_down_dedup_bf16rt_rows`)
//!     vs `gemv_mq4g128v2_moe_ninepath_d4_bf16rt` into the same residual rows.
//!
//! Router inputs per (layer, R, case): logits from the layer's real `mlp.gate.weight`
//! (BF16 `[256, 2048]`) applied on the CPU to synthetic activation rows, plus adversarial rows
//! (tied logits across experts, all logits equal, a row repeated across the window, huge
//! magnitudes).
//!
//! Down inputs per (layer, R, case): the layer's real routed down experts, routes of six kinds
//! (real-router routes of correlated rows, so rows share experts; every row on one expert set in
//! rotated slot order; experts repeated across the slots of one row; a pool of 8 experts drawn
//! per slot; disjoint sets; out-of-range ids), weights with exact zeros, gate/up rows with
//! zeros, negative zeros and saturating silu inputs, BF16-rounded on every other case.
//!
//! Outputs are NaN-poisoned with a guard tail past the R live rows; every word (live and
//! guard) must equal the reference.
//!
//! Negative controls prove the comparator is not vacuous: perturbing one row's input (router:
//! drop its top expert; down: one gate/up element of a live slot) must change that row's
//! output, and the reference over the window with its rows reversed must mismatch.
//!
//! Usage:
//!   cargo build --release -p hipfire-runtime --features lab --example qwen4_moe_rows_oracle
//!   qwen4_moe_rows_oracle --model <35b-a3b .hfq> [--layers all|0,5,..] [--rows 1-16]
//!     [--kernels router,gate_up,down] [--cases N] [--seed S]
//!
//! Exit: 0 every word equal and every control detected; 1 otherwise.

use hipfire_runtime::hfq::HfqFile;
use rdna_compute::{Gpu, GpuTensor};
use std::path::Path;

type Res<T> = Result<T, String>;

const HIDDEN: usize = 2048;
const N_EXP: usize = 256;
const K_TOP: usize = 8;
const LAYERS: usize = 40;
const MAX_ROWS: usize = 16;
const GUARD: usize = 64;
const NAN_BITS: u32 = 0x7fc0_dead;

fn he<T, E: std::fmt::Debug>(r: Result<T, E>) -> Res<T> {
    r.map_err(|e| format!("{e:?}"))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    fn gauss(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit()) * 0.866_025_4
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

/// Synthetic activation row: Gaussian at one of six amplitudes, with exact and negative zeros.
fn act_row(rng: &mut Rng, idx: usize) -> Vec<f32> {
    let amp = [1.0f32, 0.25, 4.0, 1.0 / 16.0, 2.0, 0.5][idx % 6];
    (0..HIDDEN)
        .map(|c| match (idx + c) % 211 {
            0 => 0.0,
            1 => -0.0,
            _ => rng.gauss() * amp,
        })
        .collect()
}

/// The layer's router logits of `x` (CPU, F32): input data only, not a reference.
fn logits(router: &[f32], x: &[f32]) -> Vec<f32> {
    (0..N_EXP)
        .map(|e| {
            router[e * HIDDEN..(e + 1) * HIDDEN]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// Case `case` of a window of `rows` rows: real-router logits, with adversarial rows mixed in.
fn window_logits(router: &[f32], rng: &mut Rng, rows: usize, case: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * N_EXP);
    let mut prev: Option<Vec<f32>> = None;
    for r in 0..rows {
        let mut row = logits(router, &act_row(rng, case * 31 + r));
        match (case + r) % 7 {
            // Ties: the top logit copied onto three other experts.
            1 => {
                let top = (0..N_EXP)
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .unwrap();
                for _ in 0..3 {
                    let e = rng.below(N_EXP);
                    if e != top {
                        row[e] = row[top];
                    }
                }
            }
            // Every logit equal.
            2 if case % 3 == 0 => row.iter_mut().for_each(|v| *v = 0.375),
            // The previous row again (rows of a window share routes).
            3 => {
                if let Some(p) = &prev {
                    row.clone_from(p);
                }
            }
            // Huge magnitudes.
            4 => row.iter_mut().for_each(|v| *v *= 1.0e4),
            _ => {}
        }
        out.extend_from_slice(&row);
        prev = Some(row);
    }
    out
}

fn poisoned(gpu: &mut Gpu, n: usize) -> Res<GpuTensor> {
    he(gpu.upload_f32(&vec![f32::from_bits(NAN_BITS); n], &[n]))
}

fn repoison(gpu: &mut Gpu, t: &GpuTensor) -> Res<()> {
    let n = t.buf.size() / 4;
    let bytes: Vec<u8> = std::iter::repeat_n(NAN_BITS.to_le_bytes(), n)
        .flatten()
        .collect();
    he(gpu.hip.memcpy_htod(&t.buf, &bytes))
}

fn fetch(gpu: &Gpu, t: &GpuTensor) -> Res<Vec<u32>> {
    he(gpu.hip.device_synchronize())?;
    Ok(he(gpu.download_f32(t))?
        .iter()
        .map(|v| v.to_bits())
        .collect())
}

fn diff(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

struct RouterIo {
    logits: GpuTensor,
    idx: GpuTensor,
    w: GpuTensor,
    ref_idx: GpuTensor,
    ref_w: GpuTensor,
}

/// Rows launch into `io.idx`/`io.w`, singleton per row into `io.ref_idx`/`io.ref_w`; returns
/// (rows words, reference words), each `[idx || w]` over the live rows and the guard tail.
fn run_router(
    gpu: &mut Gpu,
    io: &RouterIo,
    host_logits: &[f32],
    rows: usize,
    norm: bool,
) -> Res<(Vec<u32>, Vec<u32>)> {
    he(gpu.hip.memcpy_htod(&io.logits.buf, f32_bytes(host_logits)))?;
    for t in [&io.idx, &io.w, &io.ref_idx, &io.ref_w] {
        repoison(gpu, t)?;
    }
    he(gpu.moe_router_softmax_topk_k8_wave64_bf16rt_rows(
        &io.logits, &io.idx, &io.w, N_EXP, norm, rows,
    ))?;
    for r in 0..rows {
        let l = io.logits.sub_offset(r * N_EXP, N_EXP);
        let i = io.ref_idx.sub_offset(r * K_TOP, K_TOP);
        let w = io.ref_w.sub_offset(r * K_TOP, K_TOP);
        he(gpu.moe_router_softmax_topk_k8_wave64_bf16rt(&l, &i, &w, N_EXP, norm))?;
    }
    let mut got = fetch(gpu, &io.idx)?;
    got.extend(fetch(gpu, &io.w)?);
    let mut want = fetch(gpu, &io.ref_idx)?;
    want.extend(fetch(gpu, &io.ref_w)?);
    Ok((got, want))
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and any byte pattern is a valid u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

struct Args(Vec<String>);
impl Args {
    fn value(&self, k: &str) -> Option<&str> {
        self.0
            .iter()
            .position(|a| a == k)
            .and_then(|i| self.0.get(i + 1))
            .map(|s| s.as_str())
    }
}

fn parse_list(s: &str, all: usize) -> Res<Vec<usize>> {
    if s == "all" {
        return Ok((0..all).collect());
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        if let Some((a, b)) = part.split_once('-') {
            let (a, b): (usize, usize) = (
                a.trim().parse().map_err(|e| format!("{part}: {e}"))?,
                b.trim().parse().map_err(|e| format!("{part}: {e}"))?,
            );
            out.extend(a..=b);
        } else {
            out.push(part.trim().parse().map_err(|e| format!("{part}: {e}"))?);
        }
    }
    Ok(out)
}

/// Pass/fail counts of one kernel family.
#[derive(Default)]
struct Tally {
    cells: usize,
    fails: usize,
    controls: usize,
    control_a: usize,
    control_b: usize,
}

impl Tally {
    fn pass(&self) -> bool {
        self.fails == 0 && self.control_a == self.controls && self.control_b == self.controls
    }
}

fn check_router(
    gpu: &mut Gpu,
    io: &RouterIo,
    router: &[f32],
    rng: &mut Rng,
    layer: usize,
    rows_list: &[usize],
    cases: usize,
    t: &mut Tally,
) -> Res<usize> {
    let mut layer_fails = 0usize;
    for &rows in rows_list {
        for case in 0..cases {
            let host = window_logits(router, rng, rows, case);
            for norm in [true, false] {
                let (got, want) = run_router(gpu, io, &host, rows, norm)?;
                t.cells += 1;
                let d = diff(&got, &want);
                if d != 0 {
                    layer_fails += 1;
                    t.fails += 1;
                    println!(
                        "FAIL router layer {layer} R={rows} case {case} norm={norm}: {d} words"
                    );
                }
            }
            // Controls (norm on): dropping one row's first top expert (its logit set below the
            // row minimum) must change that row; the reference with rows reversed must
            // mismatch (R >= 2, rows that differ).
            let (got, _) = run_router(gpu, io, &host, rows, true)?;
            let r = case % rows;
            let mut bumped = host.clone();
            let row = &mut bumped[r * N_EXP..(r + 1) * N_EXP];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let min = row.iter().copied().fold(f32::INFINITY, f32::min);
            let top = row.iter().position(|&v| v == max).unwrap();
            row[top] = min - min.abs() - 1.0;
            let (got_bumped, _) = run_router(gpu, io, &bumped, rows, true)?;
            t.controls += 1;
            t.control_a += usize::from(diff(&got, &got_bumped) > 0);
            if rows >= 2 && host[..N_EXP] != host[(rows - 1) * N_EXP..rows * N_EXP] {
                let mut reversed = Vec::with_capacity(host.len());
                for rr in (0..rows).rev() {
                    reversed.extend_from_slice(&host[rr * N_EXP..(rr + 1) * N_EXP]);
                }
                let (_, want_rev) = run_router(gpu, io, &reversed, rows, true)?;
                t.control_b += usize::from(diff(&got, &want_rev) > 0);
            } else {
                t.control_b += 1;
            }
        }
    }
    Ok(layer_fails)
}

// ---------------------------------------------------------------- routed experts

const MI: usize = 512;
const DN_BYTES: usize = HIDDEN * (MI / 128) * 68; // 557,056

fn ptr_table(gpu: &mut Gpu, base: &GpuTensor, per: usize) -> Res<GpuTensor> {
    let b = base.buf.as_ptr() as usize as u64;
    let bytes: Vec<u8> = (0..N_EXP)
        .flat_map(|i| (b + (i * per) as u64).to_le_bytes())
        .collect();
    he(gpu.upload_raw(&bytes, &[bytes.len()]))
}

/// Top-8 of `x` under the real router, descending (ties by index), softmax weights over the
/// eight (what the decode router writes, up to rounding: inputs only).
fn route_row(router: &[f32], x: &[f32]) -> ([i32; K_TOP], [f32; K_TOP]) {
    let l = logits(router, x);
    let mut order: Vec<usize> = (0..N_EXP).collect();
    order.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    let m = l[order[0]];
    let ex: Vec<f32> = order[..K_TOP].iter().map(|&e| (l[e] - m).exp()).collect();
    let z: f32 = ex.iter().sum();
    (
        std::array::from_fn(|i| order[i] as i32),
        std::array::from_fn(|i| ex[i] / z),
    )
}

/// Route kind names, in `case % ROUTE_KINDS.len()` order.
const ROUTE_KINDS: [&str; 6] = [
    "router",
    "same-set",
    "dup-slots",
    "small-pool",
    "disjoint",
    "out-of-range",
];

/// Top-k ids and weights of a window (`rows * 8` each) for route kind `case % 6`: real-router
/// routes of correlated rows (rows of a window share experts), every row on one set in rotated
/// slot order, experts repeated across slots of one row, a pool of 8 experts drawn per slot
/// (collisions within and across rows), disjoint sets, and out-of-range ids mixed in.
fn window_routes(router: &[f32], rng: &mut Rng, rows: usize, case: usize) -> (Vec<i32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(rows * K_TOP);
    let mut w = Vec::with_capacity(rows * K_TOP);
    let base = act_row(rng, case);
    let set: Vec<i32> = (0..K_TOP).map(|_| rng.below(N_EXP) as i32).collect();
    for r in 0..rows {
        let row_ids: [i32; K_TOP] = match case % ROUTE_KINDS.len() {
            0 => {
                let x: Vec<f32> = base.iter().map(|v| v + 0.35 * rng.gauss()).collect();
                let (i, wt) = route_row(router, &x);
                w.extend_from_slice(&wt);
                ids.extend_from_slice(&i);
                continue;
            }
            1 => std::array::from_fn(|k| set[(k + r) % K_TOP]),
            2 => {
                let a = rng.below(N_EXP) as i32;
                let b = set[r % K_TOP];
                [a, a, b, set[(r + 1) % K_TOP], b, b, a, set[(r + 2) % K_TOP]]
            }
            3 => std::array::from_fn(|_| set[rng.below(K_TOP)]),
            4 => std::array::from_fn(|k| ((r * K_TOP + k + case * 7) % N_EXP) as i32),
            _ => std::array::from_fn(|k| match (r + k) % 5 {
                0 => N_EXP as i32,
                1 => -1,
                2 => 300,
                _ => rng.below(N_EXP) as i32,
            }),
        };
        ids.extend_from_slice(&row_ids);
        for k in 0..K_TOP {
            w.push(if (r + k + case) % 11 == 0 {
                0.0
            } else {
                0.05 + 0.2 * rng.unit().abs()
            });
        }
    }
    (ids, w)
}

fn bf16_round(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let u = v.to_bits();
    f32::from_bits((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF_0000)
}

/// Routed gate or up rows (`rows * 8 * 512`): Gaussian at several scales, exact and negative
/// zeros, saturating silu inputs (|v| up to 120), BF16-rounded on every other case (the
/// singleton gate/up stores BF16-rounded rows).
fn routed_rows(rng: &mut Rng, rows: usize, case: usize, salt: usize) -> Vec<f32> {
    (0..rows * K_TOP * MI)
        .map(|i| {
            let v = match (i + salt) % 97 {
                0 => 0.0,
                1 => -0.0,
                2 => 120.0 * rng.unit(),
                3 => -88.0,
                _ => rng.gauss() * [1.0f32, 3.0, 0.125, 8.0][(i / MI + case) % 4],
            };
            if case % 2 == 0 {
                bf16_round(v)
            } else {
                v
            }
        })
        .collect()
}

struct DownIo {
    ids: GpuTensor,
    w: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    expanded: GpuTensor,
    out: GpuTensor,
    out_ref: GpuTensor,
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|e| e.to_le_bytes()).collect()
}

#[derive(Clone)]
struct DownCase {
    ids: Vec<i32>,
    w: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    resid: Vec<f32>,
}

impl DownCase {
    /// The same window with its rows in reverse order.
    fn reversed(&self, rows: usize) -> DownCase {
        let rev = |v: &[f32], n: usize| -> Vec<f32> {
            (0..rows)
                .rev()
                .flat_map(|r| v[r * n..(r + 1) * n].to_vec())
                .collect()
        };
        DownCase {
            ids: (0..rows)
                .rev()
                .flat_map(|r| self.ids[r * K_TOP..(r + 1) * K_TOP].to_vec())
                .collect(),
            w: rev(&self.w, K_TOP),
            gate: rev(&self.gate, K_TOP * MI),
            up: rev(&self.up, K_TOP * MI),
            resid: rev(&self.resid, HIDDEN),
        }
    }
}

/// Dedup pair into `io.out`, the singleton per row into `io.out_ref`; both start from the same
/// residual rows, NaN-poisoned past them. Returns (dedup words, reference words).
fn run_down(
    gpu: &mut Gpu,
    io: &DownIo,
    ptrs: &GpuTensor,
    c: &DownCase,
    rows: usize,
) -> Res<(Vec<u32>, Vec<u32>)> {
    he(gpu.hip.memcpy_htod(&io.ids.buf, &i32_bytes(&c.ids)))?;
    he(gpu.hip.memcpy_htod(&io.w.buf, f32_bytes(&c.w)))?;
    he(gpu.hip.memcpy_htod(&io.gate.buf, f32_bytes(&c.gate)))?;
    he(gpu.hip.memcpy_htod(&io.up.buf, f32_bytes(&c.up)))?;
    for t in [&io.out, &io.out_ref, &io.expanded] {
        repoison(gpu, t)?;
    }
    he(gpu.hip.memcpy_htod(&io.out.buf, f32_bytes(&c.resid)))?;
    he(gpu.hip.memcpy_htod(&io.out_ref.buf, f32_bytes(&c.resid)))?;
    he(gpu.qwen4_moe_down_dedup_bf16rt_rows(
        ptrs,
        &io.ids,
        &io.w,
        &io.gate,
        &io.up,
        &io.expanded,
        &io.out,
        N_EXP,
        rows,
    ))?;
    for r in 0..rows {
        he(gpu.gemv_mq4g128v2_moe_ninepath_d4_bf16rt(
            ptrs,
            &io.ids.sub_offset(r * K_TOP, K_TOP),
            &io.w.sub_offset(r * K_TOP, K_TOP),
            &io.gate.sub_offset(r * K_TOP * MI, K_TOP * MI),
            &io.up.sub_offset(r * K_TOP * MI, K_TOP * MI),
            &io.out_ref.sub_offset(r * HIDDEN, HIDDEN),
            HIDDEN,
            MI,
            N_EXP,
        ))?;
    }
    Ok((fetch(gpu, &io.out)?, fetch(gpu, &io.out_ref)?))
}

#[allow(clippy::too_many_arguments)]
fn check_down(
    gpu: &mut Gpu,
    io: &DownIo,
    ptrs: &GpuTensor,
    router: &[f32],
    rng: &mut Rng,
    layer: usize,
    rows_list: &[usize],
    cases: usize,
    t: &mut Tally,
) -> Res<usize> {
    let mut layer_fails = 0usize;
    for &rows in rows_list {
        for case in 0..cases {
            let (ids, w) = window_routes(router, rng, rows, case);
            let c = DownCase {
                ids,
                w,
                gate: routed_rows(rng, rows, case, 0),
                up: routed_rows(rng, rows, case, 41),
                resid: (0..rows * HIDDEN).map(|_| rng.gauss() * 0.5).collect(),
            };
            let (got, want) = run_down(gpu, io, ptrs, &c, rows)?;
            t.cells += 1;
            let d = diff(&got, &want);
            if d != 0 {
                layer_fails += 1;
                t.fails += 1;
                println!(
                    "FAIL down layer {layer} R={rows} case {case} ({}): {d} words",
                    ROUTE_KINDS[case % ROUTE_KINDS.len()]
                );
            }
            // Controls: +1 on one gate element of a live slot of one row must change that
            // row; the reference over the reversed window must mismatch (rows that differ).
            let r = case % rows;
            let live = (0..K_TOP).find(|&k| {
                let e = c.ids[r * K_TOP + k];
                (0..N_EXP as i32).contains(&e) && c.w[r * K_TOP + k] != 0.0
            });
            t.controls += 1;
            match live {
                Some(k) => {
                    let mut bumped = c.clone();
                    // One activation element set to silu(3) * 8 (about 23): after the FWHT128
                    // every rotated element of that group moves by about 2, far above the BF16
                    // rounding of the rotated activation and of the slot parts.
                    let j = (r * K_TOP + k) * MI + (case * 13) % MI;
                    bumped.gate[j] = 3.0;
                    bumped.up[j] = if c.up[j] == 8.0 { -8.0 } else { 8.0 };
                    let (got_b, _) = run_down(gpu, io, ptrs, &bumped, rows)?;
                    t.control_a += usize::from(diff(&got, &got_b) > 0);
                }
                None => t.control_a += 1,
            }
            if rows >= 2 {
                let (_, want_rev) = run_down(gpu, io, ptrs, &c.reversed(rows), rows)?;
                t.control_b += usize::from(diff(&got, &want_rev) > 0);
            } else {
                t.control_b += 1;
            }
        }
    }
    Ok(layer_fails)
}

const GU_BYTES: usize = 2 * MI * (HIDDEN / 256) * 136; // 1,114,112

struct GateUpIo {
    ids: GpuTensor,
    x: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    gate_ref: GpuTensor,
    up_ref: GpuTensor,
}

/// Dedup launch into `io.gate`/`io.up`, the singleton per row into `io.gate_ref`/`io.up_ref`
/// (all NaN-poisoned first). Returns (dedup words, reference words), each `[gate || up]`.
fn run_gate_up(
    gpu: &mut Gpu,
    io: &GateUpIo,
    ptrs: &GpuTensor,
    ids: &[i32],
    x: &[f32],
    rows: usize,
) -> Res<(Vec<u32>, Vec<u32>)> {
    he(gpu.hip.memcpy_htod(&io.ids.buf, &i32_bytes(ids)))?;
    he(gpu.hip.memcpy_htod(&io.x.buf, f32_bytes(x)))?;
    for t in [&io.gate, &io.up, &io.gate_ref, &io.up_ref] {
        repoison(gpu, t)?;
    }
    he(gpu.qwen4_moe_gate_up_dedup_bf16rt_rows(ptrs, &io.ids, &io.x, &io.gate, &io.up, rows))?;
    for r in 0..rows {
        he(gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt(
            ptrs,
            &io.ids.sub_offset(r * K_TOP, K_TOP),
            &io.x.sub_offset(r * HIDDEN, HIDDEN),
            &io.gate_ref.sub_offset(r * K_TOP * MI, K_TOP * MI),
            &io.up_ref.sub_offset(r * K_TOP * MI, K_TOP * MI),
            2 * MI,
            HIDDEN,
        ))?;
    }
    let mut got = fetch(gpu, &io.gate)?;
    got.extend(fetch(gpu, &io.up)?);
    let mut want = fetch(gpu, &io.gate_ref)?;
    want.extend(fetch(gpu, &io.up_ref)?);
    Ok((got, want))
}

#[allow(clippy::too_many_arguments)]
fn check_gate_up(
    gpu: &mut Gpu,
    io: &GateUpIo,
    ptrs: &GpuTensor,
    router: &[f32],
    rng: &mut Rng,
    layer: usize,
    rows_list: &[usize],
    cases: usize,
    t: &mut Tally,
) -> Res<usize> {
    let mut layer_fails = 0usize;
    for &rows in rows_list {
        for case in 0..cases {
            let (ids, _) = window_routes(router, rng, rows, case);
            let x: Vec<f32> = (0..rows)
                .flat_map(|r| act_row(rng, case * 17 + r))
                .collect();
            let (got, want) = run_gate_up(gpu, io, ptrs, &ids, &x, rows)?;
            t.cells += 1;
            let d = diff(&got, &want);
            if d != 0 {
                layer_fails += 1;
                t.fails += 1;
                println!(
                    "FAIL gate_up layer {layer} R={rows} case {case} ({}): {d} words",
                    ROUTE_KINDS[case % ROUTE_KINDS.len()]
                );
            }
            // Controls: one activation element of one row set to 64 must change that row
            // (when it routes to any valid expert); the reference over the reversed window
            // must mismatch.
            let r = case % rows;
            let live = (0..K_TOP).any(|k| (0..N_EXP as i32).contains(&ids[r * K_TOP + k]));
            t.controls += 1;
            if live {
                let mut bumped = x.clone();
                bumped[r * HIDDEN + (case * 29) % HIDDEN] = 64.0;
                let (got_b, _) = run_gate_up(gpu, io, ptrs, &ids, &bumped, rows)?;
                t.control_a += usize::from(diff(&got, &got_b) > 0);
            } else {
                t.control_a += 1;
            }
            if rows >= 2 {
                let rev_ids: Vec<i32> = (0..rows)
                    .rev()
                    .flat_map(|rr| ids[rr * K_TOP..(rr + 1) * K_TOP].to_vec())
                    .collect();
                let rev_x: Vec<f32> = (0..rows)
                    .rev()
                    .flat_map(|rr| x[rr * HIDDEN..(rr + 1) * HIDDEN].to_vec())
                    .collect();
                let (_, want_rev) = run_gate_up(gpu, io, ptrs, &rev_ids, &rev_x, rows)?;
                t.control_b += usize::from(diff(&got, &want_rev) > 0);
            } else {
                t.control_b += 1;
            }
        }
    }
    Ok(layer_fails)
}

fn run() -> Res<i32> {
    let args = Args(std::env::args().skip(1).collect());
    let model = args.value("--model").ok_or("--model required")?;
    let layers = parse_list(args.value("--layers").unwrap_or("all"), LAYERS)?;
    let rows_list = parse_list(args.value("--rows").unwrap_or("1-16"), MAX_ROWS)?;
    if rows_list.iter().any(|&r| r == 0 || r > MAX_ROWS) {
        return Err(format!("--rows must be within 1..={MAX_ROWS}"));
    }
    let kernels: Vec<String> = args
        .value("--kernels")
        .unwrap_or("router,gate_up,down")
        .split(',')
        .map(str::to_string)
        .collect();
    if let Some(k) = kernels
        .iter()
        .find(|k| !["router", "gate_up", "down"].contains(&k.as_str()))
    {
        return Err(format!("--kernels: unknown kernel {k}"));
    }
    let cases: usize = args
        .value("--cases")
        .unwrap_or("6")
        .parse()
        .map_err(|e| format!("--cases: {e}"))?;
    let seed: u64 = args
        .value("--seed")
        .map(|s| s.parse().map_err(|e| format!("--seed: {e}")))
        .transpose()?
        .unwrap_or(0x35b0_a3b0_0e11);

    let hfq = HfqFile::open(Path::new(model)).map_err(|e| format!("open {model}: {e}"))?;
    let mut gpu = he(Gpu::init())?;
    if !gpu.qwen4_moe_rows_bf16rt_admitted(1) {
        return Err(format!("exact gfx1201 only, got {}", gpu.arch));
    }
    he(gpu.ensure_mq_signs_128())?;
    println!(
        "arch {} layers={} rows={rows_list:?} cases={cases} kernels={kernels:?}",
        gpu.arch,
        layers.len()
    );

    let router_io = RouterIo {
        logits: poisoned(&mut gpu, MAX_ROWS * N_EXP)?,
        idx: poisoned(&mut gpu, MAX_ROWS * K_TOP + GUARD)?,
        w: poisoned(&mut gpu, MAX_ROWS * K_TOP + GUARD)?,
        ref_idx: poisoned(&mut gpu, MAX_ROWS * K_TOP + GUARD)?,
        ref_w: poisoned(&mut gpu, MAX_ROWS * K_TOP + GUARD)?,
    };
    let down_io = DownIo {
        ids: poisoned(&mut gpu, MAX_ROWS * K_TOP)?,
        w: poisoned(&mut gpu, MAX_ROWS * K_TOP)?,
        gate: poisoned(&mut gpu, MAX_ROWS * K_TOP * MI)?,
        up: poisoned(&mut gpu, MAX_ROWS * K_TOP * MI)?,
        expanded: poisoned(&mut gpu, MAX_ROWS * K_TOP * HIDDEN)?,
        out: poisoned(&mut gpu, MAX_ROWS * HIDDEN + GUARD)?,
        out_ref: poisoned(&mut gpu, MAX_ROWS * HIDDEN + GUARD)?,
    };
    let gu_io = GateUpIo {
        ids: poisoned(&mut gpu, MAX_ROWS * K_TOP)?,
        x: poisoned(&mut gpu, MAX_ROWS * HIDDEN)?,
        gate: poisoned(&mut gpu, MAX_ROWS * K_TOP * MI + GUARD)?,
        up: poisoned(&mut gpu, MAX_ROWS * K_TOP * MI + GUARD)?,
        gate_ref: poisoned(&mut gpu, MAX_ROWS * K_TOP * MI + GUARD)?,
        up_ref: poisoned(&mut gpu, MAX_ROWS * K_TOP * MI + GUARD)?,
    };

    let (mut router_t, mut gu_t, mut down_t) =
        (Tally::default(), Tally::default(), Tally::default());
    for &layer in &layers {
        let p = format!("model.language_model.layers.{layer}.mlp");
        let get = |name: String| -> Res<&[u8]> {
            hfq.tensor_data(&name)
                .map(|(_, d)| d)
                .ok_or_else(|| format!("tensor {name} missing"))
        };
        let bytes = get(format!("{p}.gate.weight"))?;
        if bytes.len() != N_EXP * HIDDEN * 2 {
            return Err(format!("layer {layer}: router bytes {}", bytes.len()));
        }
        let router: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(c[0], c[1]))
            .collect();
        let mut rng = Rng(seed ^ ((layer as u64 + 1) << 32) | 1);
        let mut line = format!("layer {layer}:");
        if kernels.iter().any(|k| k == "router") {
            let f = check_router(
                &mut gpu,
                &router_io,
                &router,
                &mut rng,
                layer,
                &rows_list,
                cases,
                &mut router_t,
            )?;
            line += &format!(" router {f} failing");
        }
        if kernels.iter().any(|k| k == "gate_up") {
            let gu = get(format!("{p}.experts.gate_up_proj"))?;
            if gu.len() != N_EXP * GU_BYTES {
                return Err(format!("layer {layer}: gate_up bytes {}", gu.len()));
            }
            let gu = he(gpu.upload_raw(gu, &[gu.len()]))?;
            let ptrs = ptr_table(&mut gpu, &gu, GU_BYTES)?;
            let f = check_gate_up(
                &mut gpu, &gu_io, &ptrs, &router, &mut rng, layer, &rows_list, cases, &mut gu_t,
            )?;
            he(gpu.free_tensor(ptrs))?;
            he(gpu.free_tensor(gu))?;
            line += &format!(" gate_up {f} failing");
        }
        if kernels.iter().any(|k| k == "down") {
            let dn = get(format!("{p}.experts.down_proj"))?;
            if dn.len() != N_EXP * DN_BYTES {
                return Err(format!("layer {layer}: down bytes {}", dn.len()));
            }
            let dn = he(gpu.upload_raw(dn, &[dn.len()]))?;
            let ptrs = ptr_table(&mut gpu, &dn, DN_BYTES)?;
            let f = check_down(
                &mut gpu,
                &down_io,
                &ptrs,
                &router,
                &mut rng,
                layer,
                &rows_list,
                cases,
                &mut down_t,
            )?;
            he(gpu.free_tensor(ptrs))?;
            he(gpu.free_tensor(dn))?;
            line += &format!(" down {f} failing");
        }
        println!("{line} ({} rows x {cases} cases)", rows_list.len());
    }
    let mut pass = true;
    for (name, t, on) in [
        ("ROUTER", &router_t, kernels.iter().any(|k| k == "router")),
        ("GATE_UP", &gu_t, kernels.iter().any(|k| k == "gate_up")),
        ("DOWN", &down_t, kernels.iter().any(|k| k == "down")),
    ] {
        if on {
            println!(
                "{name} cells={} failing={} controls perturbed={}/{} reversed={}/{}",
                t.cells, t.fails, t.control_a, t.controls, t.control_b, t.controls
            );
            pass &= t.pass();
        }
    }
    println!("VERDICT {}", if pass { "PASS" } else { "FAIL" });
    Ok(if pass { 0 } else { 1 })
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("qwen4_moe_rows_oracle: {e}");
            std::process::exit(2);
        }
    }
}
