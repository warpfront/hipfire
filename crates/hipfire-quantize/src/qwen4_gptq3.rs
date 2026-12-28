// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `hipfire-quantize qwen4-gptq3 solve`: per-layer `gptq3` solve of the Qwen4
//! routed experts from captured Hessians.
//!
//! The method is the `gptq3` arm of the Flash-Next requant kill screen, applied
//! to Qwen4-35B-A3B (gate/up `[2I, H]` as qt44 `MQ4G256V2` in the FWHT-256
//! basis, down `[H, I]` as qt53 `MQ4G128V2` in the FWHT-128 basis, both on a
//! symmetric per-128 grid with `z = f16(-8 s)`):
//!
//! 1. **AWQ fold on the routed hidden.** `sd = awq_scales(Σ p² h², alpha)` is
//!    folded into the up rows (`/ sd`) and the down columns (`* sd`), so no
//!    input-side sidecar exists. `alpha` is chosen per expert from a grid on
//!    the *train* Hessian (down-only quadratic form when `down_bits == bits`,
//!    combined baseline-normalized gate/up + down objective
//!    `up_loss/base_up + down_loss/base_down` when `down_bits != bits`, or
//!    reused from `--reuse-gate-up`).
//! 2. **Hessian GPTQ** per matrix: symmetric grid from the rotated weights,
//!    descending-diagonal permutation, damping `1.0 * mean(diag H)`, 128-column
//!    blocks with the lazy trailing update, in f64.
//! 3. **Scale refit**, at most three rounds: the per-group scale that minimizes
//!    the Hessian-weighted error for the fixed codes (`num/den` over the group's
//!    128x128 diagonal Hessian block, truncated to f16); a round is kept only if
//!    the whole-matrix objective improves.
//! 4. **RTN fallback** (symmetric, no fold) for experts with fewer than
//!    `--min-tokens` routed tokens on either window-parity half.
//!
//! # Hessian-space objective
//!
//! The kill screen scored a candidate by running the expert on the routed
//! activation rows. A capture holds the Hessians, not the rows, so every
//! objective here is the quadratic form `tr((W_q - W) H (W_q - W)^T) / n`
//! (`n` = routed tokens of that Hessian's windows, `H = sum p^2 x x^T`), which
//! is the exact p^2-weighted squared output error of the matrix on those
//! tokens, with the other matrix held exact. Two consequences:
//!
//! * The AWQ `alpha` is selected on the **down** quadratic form of the folded
//!   weights, `tr(E H' E^T)` with `H' = D^-1 H D^-1`. The gate/up side is
//!   alpha-independent: a row of the folded up projection quantizes exactly as
//!   the unfolded row divided by its `sd` (the grid candidates scale with the
//!   row's `amax`), so up to f16 scale truncation the fold changes nothing there.
//! * Train and held-out numbers use the same code with different Hessians:
//!   capture the train half with `--hess-split even` and the held-out half with
//!   `--hess-split odd` and pass the latter as `--test-capture`. The reported
//!   `rtn` and `final` values are in the unfolded weight domain (up rows are
//!   rescaled back by `sd`), so they compare directly.
//!
//! A capture taken with `--hess-split all` can still be solved; there is then no
//! held-out Hessian and the receipt's `test` blocks are `null`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use faer::linalg::matmul::matmul;
use faer::mat::{MatMut, MatRef};
use faer::{Accum, Mat, Par, Side};
use hipfire_quantize::float16::{bf16_to_f32, f16_to_f32, f32_to_f16};
use hipfire_quantize::hessian_io::HessianSidecar;
use hipfire_quantize::mq_symmetric::quantize_symmetric_half;
use hipfire_quantize::safetensors_file::SafetensorsFile;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::quant_fwht::{cpu_fwht_128, cpu_fwht_256, gen_fwht_signs};
use crate::qwen4_expert_codes::{
    receipt_file_name, record_dir_name, record_file_name, sha256_hex, ExpertRecord, MatrixCodes,
    RecordStatus, CALIBRATION, GROUP, RECEIPT_SCHEMA,
};

/// FWHT sign seeds of the production producer (`crate::qwen4`).
const GATE_UP_SEEDS: (u32, u32) = (42, 1042);
const DOWN_SEEDS: (u32, u32) = (43, 1043);
const GATE_UP_ROTATION: usize = 256;
const DOWN_ROTATION: usize = 128;
/// kill.py's alpha grid.
const DEFAULT_ALPHAS: [f64; 10] = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.55];
/// H2's damping: a full `mean(diag H)` added to the diagonal.
const DAMP_FRACTION: f64 = 1.0;
const GPTQ_BLOCK: usize = 128;
const MAX_REFIT_ROUNDS: usize = 3;
/// kill.py's per-parity-half routed-token floor for a calibrated solve (a solver
/// admission rule, not a dispatch row selector).
const DEFAULT_TOKEN_FLOOR: u64 = 128;

#[derive(Debug, Parser)]
#[command(
    name = "hipfire-quantize qwen4-gptq3",
    about = "Qwen4 routed-expert gptq3 solver"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Solve every expert of one layer from its captured p2 Hessians and write
    /// the expert records and a layer receipt into `--out`.
    ///
    /// The records feed `hipfire-quantize --qwen4-flash-next --qwen4-expert-codes
    /// DIR`. A layer is complete when `L{LL}.receipt.json` exists; an interrupted
    /// run resumes (finished experts are kept) when re-run with the same flags.
    Solve(SolveArgs),
}

#[derive(Debug, Parser)]
struct SolveArgs {
    /// Layer index to solve.
    #[arg(long)]
    layer: usize,
    /// BF16 source checkpoint directory (safetensors shards and, when sharded,
    /// `model.safetensors.index.json`).
    #[arg(long, value_name = "DIR")]
    model: PathBuf,
    /// Hessian capture directory holding `L{LL}.json` and `L{LL}.p2.hfhs`: the
    /// train Hessians (a `--hess-split even` capture when `--test-capture` is
    /// given).
    #[arg(long, value_name = "DIR")]
    capture: PathBuf,
    /// Held-out capture directory (a `--hess-split odd` capture of the same
    /// layer and tokens). Omit for no held-out objective.
    #[arg(long, value_name = "DIR")]
    test_capture: Option<PathBuf>,
    /// Output directory (created); shared by all layers.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Worker threads; each solves one expert at a time, single-threaded.
    #[arg(long, default_value_t = 4)]
    workers: usize,
    /// Minimum routed tokens required on BOTH window-parity halves (the
    /// capture's `count_even` / `count_odd`) for a calibrated solve.
    #[arg(long, default_value_t = DEFAULT_TOKEN_FLOOR)]
    min_tokens: u64,
    /// Comma list of AWQ alphas searched per expert.
    #[arg(long, value_delimiter = ',', default_values_t = DEFAULT_ALPHAS)]
    alphas: Vec<f64>,
    /// After the global alpha, coordinate-search one alpha per 128 hidden
    /// channels (kill.py's group search; 0.34 % median objective gain at 5x
    /// the alpha-search cost).
    #[arg(long)]
    awq_groups: bool,
    /// Solve only these experts (comma list with inclusive ranges, e.g.
    /// `0-3,17`). The layer receipt is written once every expert has a record.
    #[arg(long, value_name = "LIST")]
    experts: Option<String>,
    /// Replace an existing layer receipt and every record of this layer.
    #[arg(long)]
    force: bool,
    /// Quantization bit-width: 2 = W2 planar symmetric (`d*(2*q-3)`),
    /// 3 = W3 MQ3-I4 symmetric (`d*(2*q-7)`), 4 = MQ4 symmetric (`s*(q-8)`),
    /// 5 = W5 planar symmetric (`s*(q-16)`), 6 = W6 planar symmetric (`s*(q-32)`).
    #[arg(long, default_value_t = 4)]
    bits: u8,
    /// Use non-uniform Gaussian Lloyd-Max + G=16 u4 sub-scale planar codec (`NL3` 3.375 bpw
    /// with `--bits 3`, `NL4` 4.375 bpw with `--bits 4`).
    #[arg(long)]
    nl: bool,
    /// Optional separate bit-width for `down_proj` (defaults to `--bits`). Enables
    /// asymmetric expert pairs such as `W2G256 + MQ4G128V2` (`--bits 2 --down-bits 4`)
    /// or `NL3G256 + NL4G128` (`--bits 3 --nl --down-bits 4 --down-nl`), solved jointly under one AWQ fold.
    #[arg(long)]
    down_bits: Option<u8>,
    /// Use non-uniform G=16 NL3/NL4 codec for `down_proj` (defaults to `--nl` when `--down-bits`
    /// is omitted, or `false` when `--down-bits` is explicitly set).
    #[arg(long)]
    down_nl: bool,
    /// Reuse already-solved `gate_up` codes and stored `f32` AWQ `alpha` from an existing codes
    /// directory (`DIR/L{LL}/E{EEE}.qxc`), rebuilding `sd` from that `alpha` and the train
    /// Hessian (within 1 ulp of the original fold) and solving only `down_proj`.
    #[arg(long, value_name = "DIR")]
    reuse_gate_up: Option<PathBuf>,
}

pub(crate) fn run(argv: Vec<String>) -> i32 {
    let cli =
        Cli::parse_from(std::iter::once("hipfire-quantize qwen4-gptq3".to_string()).chain(argv));
    let result = match cli.command {
        Command::Solve(args) => run_solve(&args),
    };
    match result {
        Ok(report) => {
            println!("{report}");
            0
        }
        Err(error) => {
            eprintln!("error: qwen4-gptq3 solve: {error}");
            1
        }
    }
}

// ─── dense helpers ─────────────────────────────────────────────────────────

/// Row-major f64 matrix.
#[derive(Clone, Debug)]
struct Dense {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Dense {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    fn at(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    fn row(&self, row: usize) -> &[f64] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    fn mat(&self) -> MatRef<'_, f64> {
        MatRef::from_row_major_slice(&self.data, self.rows, self.cols)
    }

    fn mat_mut(&mut self) -> MatMut<'_, f64> {
        MatMut::from_row_major_slice_mut(&mut self.data, self.rows, self.cols)
    }

    fn transpose_square_in_place(&mut self) {
        let n = self.rows;
        debug_assert_eq!(n, self.cols);
        const TILE: usize = 32;
        for bi in (0..n).step_by(TILE) {
            for bj in (bi..n).step_by(TILE) {
                for i in bi..(bi + TILE).min(n) {
                    for j in bj.max(if bi == bj { i + 1 } else { 0 })..(bj + TILE).min(n) {
                        self.data.swap(i * n + j, j * n + i);
                    }
                }
            }
        }
    }
}

/// `sum_ij (E H)_ij E_ij` for row-major `E` (`rows x k`, f64) and symmetric `H`.
fn trace_form(error: &[f64], rows: usize, h: &Dense) -> f64 {
    let k = h.rows;
    debug_assert_eq!(error.len(), rows * k);
    const CHUNK: usize = 128;
    let mut scratch = vec![0.0f64; CHUNK.min(rows) * k];
    let mut total = 0.0f64;
    let mut start = 0;
    while start < rows {
        let count = CHUNK.min(rows - start);
        let block = &error[start * k..(start + count) * k];
        matmul(
            MatMut::from_row_major_slice_mut(&mut scratch[..count * k], count, k),
            Accum::Replace,
            MatRef::from_row_major_slice(block, count, k),
            h.mat(),
            1.0,
            Par::Seq,
        );
        total += scratch[..count * k]
            .iter()
            .zip(block)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        start += count;
    }
    total
}

// ─── FWHT in f64 ───────────────────────────────────────────────────────────

/// The production FWHT (`quant_fwht::cpu_fwht_{128,256}`) in f64, for rotating
/// Hessians: `x -> F x` with `F = diag(s2) (H_n / sqrt n) diag(s1)`, applied to
/// every `n`-wide block of the K axis.
struct Fwht {
    n: usize,
    s1: Vec<f64>,
    s2: Vec<f64>,
    scale: f64,
}

impl Fwht {
    fn new(n: usize, seeds: (u32, u32)) -> Self {
        let widen = |signs: Vec<f32>| signs.into_iter().map(f64::from).collect();
        Self {
            n,
            s1: widen(gen_fwht_signs(seeds.0, n)),
            s2: widen(gen_fwht_signs(seeds.1, n)),
            scale: 1.0 / (n as f64).sqrt(),
        }
    }

    fn apply(&self, x: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            x[i] *= self.s1[i];
        }
        let mut stride = 1;
        while stride < n {
            let mut i = 0;
            while i < n {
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
        for i in 0..n {
            x[i] *= self.scale * self.s2[i];
        }
    }

    /// `H -> R H R^T` for the block-diagonal `R` of this transform.
    fn rotate_symmetric(&self, h: &mut Dense) {
        let k = h.rows;
        assert!(k % self.n == 0 && h.cols == k);
        // (H F^T) by transforming every row, then F (H F^T) = (F (H F^T)^T)^T:
        // transpose, transform every row again; the result is symmetric.
        for pass in 0..2 {
            for row in 0..k {
                for block in h.data[row * k..(row + 1) * k].chunks_exact_mut(self.n) {
                    self.apply(block);
                }
            }
            if pass == 0 {
                h.transpose_square_in_place();
            }
        }
    }
}

// ─── grids, RTN, dequantization ────────────────────────────────────────────

/// Rotate every row of `w` (`rows x k`) by the production f32 FWHT.
fn rotate_rows(w: &[f32], rows: usize, k: usize, group: usize, seeds: (u32, u32)) -> Vec<f32> {
    let s1 = gen_fwht_signs(seeds.0, group);
    let s2 = gen_fwht_signs(seeds.1, group);
    let mut out = w.to_vec();
    debug_assert_eq!(out.len(), rows * k);
    for block in out.chunks_exact_mut(group) {
        if group == 256 {
            cpu_fwht_256(block, &s1, &s2);
        } else {
            cpu_fwht_128(block, &s1, &s2);
        }
    }
    out
}

/// Symmetric per-128 RTN of FWHT-basis weights: f16 scale bits and unpacked
/// codes (a zero scale carries the mid code 8).
fn sym_grid(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    let groups = rows * k / GROUP;
    let mut scales = Vec::with_capacity(groups);
    let mut codes = vec![0u8; rows * k];
    for (values, codes) in w.chunks_exact(GROUP).zip(codes.chunks_exact_mut(GROUP)) {
        let (scale_bits, _zero_bits) = quantize_symmetric_half(values, 15, codes);
        scales.push(scale_bits);
    }
    (scales, codes)
}

/// Symmetric mid-riser 2-bit (`W2`: `d * (2*c - 3)`, `c in 0..=3`) per-128 RTN
/// with clipped scale search to minimize unweighted group MSE before GPTQ.
pub(crate) fn sym_grid_w2_pub(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    sym_grid_w2(w, rows, k)
}

fn sym_grid_w2(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    const CLIPS: [f32; 11] = [
        0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.76, 0.82, 0.88, 0.94, 1.00,
    ];
    let groups = rows * k / GROUP;
    let mut scales = Vec::with_capacity(groups);
    let mut codes = vec![0u8; rows * k];
    for (values, out_codes) in w.chunks_exact(GROUP).zip(codes.chunks_exact_mut(GROUP)) {
        let mut amax = 0.0f32;
        for &v in values {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            scales.push(0u16);
            out_codes.fill(2u8);
            continue;
        }
        let mut best_bits = 0u16;
        let mut best_err = f64::INFINITY;
        for &clip in &CLIPS {
            let bits = f32_to_f16((amax * clip) / 3.0);
            let d = f16_to_f32(bits);
            if !(d.is_finite() && d > 0.0) {
                continue;
            }
            let inv_2d = 0.5 / d;
            let mut err = 0.0f64;
            for &v in values {
                let c = (v * inv_2d + 1.5).round().clamp(0.0, 3.0);
                let q = (2.0 * c - 3.0) * d;
                let diff = f64::from(v - q);
                err += diff * diff;
            }
            if err < best_err {
                best_err = err;
                best_bits = bits;
            }
        }
        let d = f16_to_f32(best_bits);
        if !(d.is_finite() && d > 0.0) {
            scales.push(0u16);
            out_codes.fill(2u8);
            continue;
        }
        scales.push(best_bits);
        let inv_2d = 0.5 / d;
        for (dst, &v) in out_codes.iter_mut().zip(values) {
            *dst = (v * inv_2d + 1.5).round().clamp(0.0, 3.0) as u8;
        }
    }
    (scales, codes)
}

/// Symmetric mid-riser 3-bit (`W3` / `MQ3I4`: `d * (2*c - 7)`, `c in 0..=7`) per-128 RTN
/// with clipped scale search to minimize unweighted group MSE before GPTQ.
pub(crate) fn sym_grid_w3_pub(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    sym_grid_w3(w, rows, k)
}

fn sym_grid_w3(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    const CLIPS: [f32; 7] = [0.70, 0.76, 0.82, 0.88, 0.93, 0.97, 1.00];
    let groups = rows * k / GROUP;
    let mut scales = Vec::with_capacity(groups);
    let mut codes = vec![0u8; rows * k];
    for (values, out_codes) in w.chunks_exact(GROUP).zip(codes.chunks_exact_mut(GROUP)) {
        let mut amax = 0.0f32;
        for &v in values {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            scales.push(0u16);
            out_codes.fill(4u8);
            continue;
        }
        let mut best_bits = 0u16;
        let mut best_err = f64::INFINITY;
        for &clip in &CLIPS {
            let bits = f32_to_f16((amax * clip) / 7.0);
            let d = f16_to_f32(bits);
            if !(d.is_finite() && d > 0.0) {
                continue;
            }
            let inv_2d = 0.5 / d;
            let mut err = 0.0f64;
            for &v in values {
                let c = (v * inv_2d + 3.5).round().clamp(0.0, 7.0);
                let q = (2.0 * c - 7.0) * d;
                let diff = f64::from(v - q);
                err += diff * diff;
            }
            if err < best_err {
                best_err = err;
                best_bits = bits;
            }
        }
        let d = f16_to_f32(best_bits);
        if !(d.is_finite() && d > 0.0) {
            scales.push(0u16);
            out_codes.fill(4u8);
            continue;
        }
        scales.push(best_bits);
        let inv_2d = 0.5 / d;
        for (dst, &v) in out_codes.iter_mut().zip(values) {
            *dst = (v * inv_2d + 3.5).round().clamp(0.0, 7.0) as u8;
        }
    }
    (scales, codes)
}

/// 6-bit symmetric W6 grid (`s * (q - 32)`, `q in 0..=63`) with per-128-group clipped MSE scale.
fn sym_grid_w6(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    const CLIPS: [f32; 5] = [0.84, 0.88, 0.92, 0.96, 1.00];
    let groups = rows * k / GROUP;
    let mut scales = Vec::with_capacity(groups);
    let mut codes = vec![0u8; rows * k];
    for (values, out_codes) in w.chunks_exact(GROUP).zip(codes.chunks_exact_mut(GROUP)) {
        let mut amax = 0.0f32;
        for &v in values {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            scales.push(0u16);
            out_codes.fill(32u8);
            continue;
        }
        let mut best_bits = 0u16;
        let mut best_err = f64::INFINITY;
        for &clip in &CLIPS {
            let bits = f32_to_f16((amax * clip) / 31.5);
            let sc = f16_to_f32(bits);
            if !(sc.is_finite() && sc > 0.0) {
                continue;
            }
            let inv = 1.0 / sc;
            let mut err = 0.0f64;
            for &v in values {
                let c = (v * inv + 32.0).round().clamp(0.0, 63.0);
                let q = (c - 32.0) * sc;
                let diff = f64::from(v - q);
                err += diff * diff;
            }
            if err < best_err {
                best_err = err;
                best_bits = bits;
            }
        }
        let sc = f16_to_f32(best_bits);
        if !(sc.is_finite() && sc > 0.0) {
            scales.push(0u16);
            out_codes.fill(32u8);
            continue;
        }
        scales.push(best_bits);
        let inv = 1.0 / sc;
        for (dst, &v) in out_codes.iter_mut().zip(values) {
            *dst = (v * inv + 32.0).round().clamp(0.0, 63.0) as u8;
        }
    }
    (scales, codes)
}

/// 5-bit symmetric W5 grid (`s * (q - 16)`, `q in 0..=31`) with per-128-group clipped MSE scale.
fn sym_grid_w5(w: &[f32], rows: usize, k: usize) -> (Vec<u16>, Vec<u8>) {
    const CLIPS: [f32; 5] = [0.84, 0.88, 0.92, 0.96, 1.00];
    let groups = rows * k / GROUP;
    let mut scales = Vec::with_capacity(groups);
    let mut codes = vec![0u8; rows * k];
    for (values, out_codes) in w.chunks_exact(GROUP).zip(codes.chunks_exact_mut(GROUP)) {
        let mut amax = 0.0f32;
        for &v in values {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            scales.push(0u16);
            out_codes.fill(16u8);
            continue;
        }
        let mut best_bits = 0u16;
        let mut best_err = f64::INFINITY;
        for &clip in &CLIPS {
            let bits = f32_to_f16((amax * clip) / 15.5);
            let sc = f16_to_f32(bits);
            if !(sc.is_finite() && sc > 0.0) {
                continue;
            }
            let inv = 1.0 / sc;
            let mut err = 0.0f64;
            for &v in values {
                let c = (v * inv + 16.0).round().clamp(0.0, 31.0);
                let q = (c - 16.0) * sc;
                let diff = f64::from(v - q);
                err += diff * diff;
            }
            if err < best_err {
                best_err = err;
                best_bits = bits;
            }
        }
        let sc = f16_to_f32(best_bits);
        if !(sc.is_finite() && sc > 0.0) {
            scales.push(0u16);
            out_codes.fill(16u8);
            continue;
        }
        scales.push(best_bits);
        let inv = 1.0 / sc;
        for (dst, &v) in out_codes.iter_mut().zip(values) {
            *dst = (v * inv + 16.0).round().clamp(0.0, 31.0) as u8;
        }
    }
    (scales, codes)
}

fn sym_grid_for_bits(w: &[f32], rows: usize, k: usize, bits: u8) -> (Vec<u16>, Vec<u8>) {
    match bits {
        2 => sym_grid_w2(w, rows, k),
        3 => sym_grid_w3(w, rows, k),
        5 => sym_grid_w5(w, rows, k),
        6 => sym_grid_w6(w, rows, k),
        _ => sym_grid(w, rows, k),
    }
}

/// `(2 * code - 3) * s` (2-bit), `(2 * code - 7) * s` (3-bit), `code * s + z` with
/// `z = -8 s` (4-bit), `(code - 16) * s` (5-bit), or `(code - 32) * s` (6-bit);
/// zero scale -> 0.
fn dequant_for_bits(scales: &[f32], codes: &[u8], bits: u8) -> Vec<f32> {
    let mut out = vec![0.0f32; codes.len()];
    for ((codes, out), &scale) in codes
        .chunks_exact(GROUP)
        .zip(out.chunks_exact_mut(GROUP))
        .zip(scales)
    {
        if scale == 0.0 {
            continue;
        }
        if bits == 2 {
            for (value, &code) in out.iter_mut().zip(codes) {
                *value = (2.0 * f32::from(code) - 3.0) * scale;
            }
        } else if bits == 3 {
            for (value, &code) in out.iter_mut().zip(codes) {
                *value = (2.0 * f32::from(code) - 7.0) * scale;
            }
        } else if bits == 5 {
            for (value, &code) in out.iter_mut().zip(codes) {
                *value = (f32::from(code) - 16.0) * scale;
            }
        } else if bits == 6 {
            for (value, &code) in out.iter_mut().zip(codes) {
                *value = (f32::from(code) - 32.0) * scale;
            }
        } else {
            let zero = -8.0 * scale;
            for (value, &code) in out.iter_mut().zip(codes) {
                *value = f32::from(code) * scale + zero;
            }
        }
    }
    out
}

/// `code * s + z` with `z = -8 s`; a zero scale reconstructs 0.
fn dequant(scales: &[f32], codes: &[u8]) -> Vec<f32> {
    dequant_for_bits(scales, codes, 4)
}

fn scales_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16_to_f32(b)).collect()
}

/// `(w - q) * row_scale[row]` widened to f64.
fn weighted_error(w: &[f32], q: &[f32], rows: usize, row_scale: Option<&[f32]>) -> Vec<f64> {
    let k = w.len() / rows;
    let mut out = vec![0.0f64; w.len()];
    for r in 0..rows {
        let scale = f64::from(row_scale.map_or(1.0, |s| s[r]));
        for c in r * k..(r + 1) * k {
            out[c] = (f64::from(w[c]) - f64::from(q[c])) * scale;
        }
    }
    out
}

// ─── Hessian GPTQ ──────────────────────────────────────────────────────────

fn argsort_descending_diagonal(h: &Dense) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..h.rows).collect();
    // `sort_by` is stable: equal diagonals keep their original order.
    perm.sort_by(|&a, &b| h.at(b, b).total_cmp(&h.at(a, a)));
    perm
}

fn permute_symmetric(h: &Dense, perm: &[usize]) -> Dense {
    let k = h.rows;
    let mut out = Dense::zeros(k, k);
    for (i, &pi) in perm.iter().enumerate() {
        let src = h.row(pi);
        let dst = &mut out.data[i * k..(i + 1) * k];
        for (d, &pj) in dst.iter_mut().zip(perm) {
            *d = src[pj];
        }
    }
    out
}

/// Upper Cholesky factor `U` of `(H + damp I)^-1` (`U^T U = (H + damp I)^-1`),
/// `damp = DAMP_FRACTION * mean(diag H)`.
fn inverse_cholesky_upper(h: &Dense) -> Result<Dense, String> {
    let k = h.rows;
    let mean = (0..k).map(|i| h.at(i, i)).sum::<f64>() / k as f64;
    if !(mean.is_finite() && mean > 0.0) {
        return Err(format!("Hessian diagonal mean {mean} is not positive"));
    }
    let mut damped = h.clone();
    for i in 0..k {
        damped.data[i * k + i] += DAMP_FRACTION * mean;
    }
    let lower = {
        let llt = damped
            .mat()
            .llt(Side::Lower)
            .map_err(|error| format!("damped Hessian is not positive definite: {error:?}"))?;
        let factor = llt.L();
        let mut lower = Mat::<f64>::zeros(k, k);
        for j in 0..k {
            for i in j..k {
                lower[(i, j)] = factor[(i, j)];
            }
        }
        lower
    };
    drop(damped);
    let mut inverse = Mat::<f64>::zeros(k, k);
    faer::linalg::triangular_inverse::invert_lower_triangular(
        inverse.as_mut(),
        lower.as_ref(),
        Par::Seq,
    );
    drop(lower);
    let mut gram = Mat::<f64>::zeros(k, k);
    matmul(
        gram.as_mut(),
        Accum::Replace,
        inverse.as_ref().transpose(),
        inverse.as_ref(),
        1.0,
        Par::Seq,
    );
    drop(inverse);
    let second = gram
        .as_ref()
        .llt(Side::Lower)
        .map_err(|error| format!("inverse Hessian is not positive definite: {error:?}"))?;
    let factor = second.L();
    let mut upper = Dense::zeros(k, k);
    for i in 0..k {
        for j in i..k {
            upper.data[i * k + j] = factor[(j, i)];
        }
    }
    Ok(upper)
}

/// One GPTQ pass over frozen per-group scales. `w` is the FWHT-basis target
/// (`rows x k`), `scales` one f32 (f16-valued) scale per 128-group in original
/// column order, `perm` the processing order, `u` the inverse-Cholesky factor of
/// the permuted Hessian. Returns codes in original column order.
fn gptq_solve(
    w: &[f32],
    rows: usize,
    k: usize,
    scales: &[f32],
    perm: &[usize],
    u: &Dense,
    bits: u8,
) -> Vec<u8> {
    let groups = k / GROUP;
    let mut codes = vec![0u8; rows * k];
    let mut residual = Dense::zeros(rows, k);
    for r in 0..rows {
        let src = &w[r * k..(r + 1) * k];
        for (j, &p) in perm.iter().enumerate() {
            residual.data[r * k + j] = f64::from(src[p]);
        }
    }
    let mut errors = vec![0.0f64; rows * GPTQ_BLOCK];
    let mut start = 0;
    while start < k {
        let end = (start + GPTQ_BLOCK).min(k);
        let width = end - start;
        for r in 0..rows {
            let row = &mut residual.data[r * k..(r + 1) * k];
            let row_scales = &scales[r * groups..(r + 1) * groups];
            for j in start..end {
                let scale = row_scales[perm[j] / GROUP];
                let value = row[j];
                let (code, quantized) = if scale == 0.0 {
                    (
                        match bits {
                            2 => 2u8,
                            3 => 4u8,
                            5 => 16u8,
                            6 => 32u8,
                            _ => 8u8,
                        },
                        0.0f64,
                    )
                } else if bits == 2 {
                    let code = ((value as f32 / scale + 3.0) * 0.5).round().clamp(0.0, 3.0);
                    (code as u8, f64::from((2.0 * code - 3.0) * scale))
                } else if bits == 3 {
                    let code = ((value as f32 / scale + 7.0) * 0.5).round().clamp(0.0, 7.0);
                    (code as u8, f64::from((2.0 * code - 7.0) * scale))
                } else if bits == 5 {
                    let code = (value as f32 / scale + 16.0).round().clamp(0.0, 31.0);
                    (code as u8, f64::from((code - 16.0) * scale))
                } else if bits == 6 {
                    let code = (value as f32 / scale + 32.0).round().clamp(0.0, 63.0);
                    (code as u8, f64::from((code - 32.0) * scale))
                } else {
                    let zero = -8.0f32 * scale;
                    let code = ((value as f32 - zero) / scale + 0.5)
                        .floor()
                        .clamp(0.0, 15.0);
                    (code as u8, f64::from(zero + code * scale))
                };
                let diag = u.at(j, j);
                let error = (value - quantized) / diag;
                errors[r * GPTQ_BLOCK + (j - start)] = error;
                codes[r * k + perm[j]] = code;
                let u_row = u.row(j);
                for t in j + 1..end {
                    row[t] -= error * u_row[t];
                }
            }
        }
        if end < k {
            let tail = k - end;
            // errors is `rows x GPTQ_BLOCK` with stride GPTQ_BLOCK; the last
            // block of a K that is not a multiple of it is narrower.
            let lhs = MatRef::from_row_major_slice(&errors, rows, GPTQ_BLOCK).subcols(0, width);
            matmul(
                residual.mat_mut().submatrix_mut(0, end, rows, tail),
                Accum::Add,
                lhs,
                u.mat().submatrix(start, end, width, tail),
                -1.0,
                Par::Seq,
            );
        }
        start = end;
    }
    codes
}

/// Per-group scale minimizing `(w - c s) H_b (w - c s)^T` for fixed centered
/// codes `c = code - 8`: `s = <w, H_b c> / <c, H_b c>`, floored at 0 and
/// truncated to f16. A group with no positive denominator, or a zero scale, keeps
/// its current value.
fn refit_scales(
    w: &[f32],
    codes: &[u8],
    current: &[u16],
    rows: usize,
    k: usize,
    h: &Dense,
    bits: u8,
) -> Vec<u16> {
    let groups = k / GROUP;
    let mut out = current.to_vec();
    let mut centered = vec![0.0f64; rows * GROUP];
    let mut block_h = Dense::zeros(GROUP, GROUP);
    let mut weighted = vec![0.0f64; rows * GROUP];
    for b in 0..groups {
        for i in 0..GROUP {
            block_h.data[i * GROUP..(i + 1) * GROUP]
                .copy_from_slice(&h.row(b * GROUP + i)[b * GROUP..(b + 1) * GROUP]);
        }
        for r in 0..rows {
            for c in 0..GROUP {
                let code = f64::from(codes[r * k + b * GROUP + c]);
                centered[r * GROUP + c] = match bits {
                    2 => 2.0 * code - 3.0,
                    3 => 2.0 * code - 7.0,
                    5 => code - 16.0,
                    6 => code - 32.0,
                    _ => code - 8.0,
                };
            }
        }
        matmul(
            MatMut::from_row_major_slice_mut(&mut weighted, rows, GROUP),
            Accum::Replace,
            MatRef::from_row_major_slice(&centered, rows, GROUP),
            block_h.mat(),
            1.0,
            Par::Seq,
        );
        for r in 0..rows {
            let index = r * groups + b;
            if current[index] == 0 {
                continue;
            }
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for c in 0..GROUP {
                let hc = weighted[r * GROUP + c];
                num += f64::from(w[r * k + b * GROUP + c]) * hc;
                den += centered[r * GROUP + c] * hc;
            }
            if den > 0.0 {
                let proposal = (num / den).max(0.0) as f32;
                let bits = f32_to_f16(proposal);
                if f16_to_f32(bits).is_finite() {
                    out[index] = bits;
                }
            }
        }
    }
    out
}

struct Gptq3 {
    scales: Vec<u16>,
    codes: Vec<u8>,
    refit_rounds: usize,
}

/// `gptq3` on one rotated matrix with its rotated, normalized Hessian.
fn gptq3_matrix(w: &[f32], rows: usize, k: usize, h: &Dense, bits: u8) -> Result<Gptq3, String> {
    let (mut scales, _rtn_codes) = sym_grid_for_bits(w, rows, k, bits);
    let perm = argsort_descending_diagonal(h);
    let u = {
        let permuted = permute_symmetric(h, &perm);
        inverse_cholesky_upper(&permuted)?
    };
    let objective = |q: &[f32]| trace_form(&weighted_error(w, q, rows, None), rows, h);
    let mut codes = gptq_solve(w, rows, k, &scales_f32(&scales), &perm, &u, bits);
    let mut score = objective(&dequant_for_bits(&scales_f32(&scales), &codes, bits));
    let mut accepted = 0;
    for round in 1..=MAX_REFIT_ROUNDS {
        let proposal = refit_scales(w, &codes, &scales, rows, k, h, bits);
        let candidate = gptq_solve(w, rows, k, &scales_f32(&proposal), &perm, &u, bits);
        let candidate_score =
            objective(&dequant_for_bits(&scales_f32(&proposal), &candidate, bits));
        if candidate_score >= score {
            break;
        }
        scales = proposal;
        codes = candidate;
        score = candidate_score;
        accepted = round;
    }
    Ok(Gptq3 {
        scales,
        codes,
        refit_rounds: accepted,
    })
}

// ─── Non-Uniform Gaussian Lloyd-Max + G=16 u4_shift (`NL2` / `NL3` / `NL4`) ──

const NL2_I8: [i8; 4] = [-127, -38, 38, 127];
const NL2_NORM: [f32; 4] = [-127.0 / 127.0, -38.0 / 127.0, 38.0 / 127.0, 127.0 / 127.0];
const NL2_MIDS: [f32; 3] = [-82.5 / 127.0, 0.0, 82.5 / 127.0];

const NL3_I8: [i8; 8] = [-125, -78, -44, -14, 14, 44, 78, 125];
const NL3_NORM: [f32; 8] = [
    -125.0 / 125.0,
    -78.0 / 125.0,
    -44.0 / 125.0,
    -14.0 / 125.0,
    14.0 / 125.0,
    44.0 / 125.0,
    78.0 / 125.0,
    125.0 / 125.0,
];
const NL3_MIDS: [f32; 7] = [
    -101.5 / 125.0,
    -61.0 / 125.0,
    -29.0 / 125.0,
    0.0,
    29.0 / 125.0,
    61.0 / 125.0,
    101.5 / 125.0,
];

const NL4_MAG_I8: [i8; 8] = [6, 18, 31, 44, 58, 75, 96, 127];
const NL4_MAG_NORM: [f32; 8] = [
    6.0 / 127.0,
    18.0 / 127.0,
    31.0 / 127.0,
    44.0 / 127.0,
    58.0 / 127.0,
    75.0 / 127.0,
    96.0 / 127.0,
    127.0 / 127.0,
];
const NL4_MAG_MIDS: [f32; 7] = [
    12.0 / 127.0,
    24.5 / 127.0,
    37.5 / 127.0,
    51.0 / 127.0,
    66.5 / 127.0,
    85.5 / 127.0,
    111.5 / 127.0,
];

#[inline]
fn nl_centroid(code: u8, bits: u8) -> f32 {
    if bits == 2 {
        NL2_NORM[(code & 3) as usize]
    } else if bits == 3 {
        NL3_NORM[(code & 7) as usize]
    } else {
        let mag = NL4_MAG_NORM[(code & 7) as usize];
        if (code & 8) != 0 {
            -mag
        } else {
            mag
        }
    }
}

#[inline]
fn nl_snap(x_norm: f32, bits: u8) -> (u8, f32) {
    if bits == 2 {
        let mut idx = 0usize;
        while idx < 3 && x_norm > NL2_MIDS[idx] {
            idx += 1;
        }
        (idx as u8, NL2_NORM[idx])
    } else if bits == 3 {
        let mut idx = 0usize;
        while idx < 7 && x_norm > NL3_MIDS[idx] {
            idx += 1;
        }
        (idx as u8, NL3_NORM[idx])
    } else {
        let neg = x_norm < 0.0;
        let a = x_norm.abs();
        let mut idx = 0usize;
        while idx < 7 && a > NL4_MAG_MIDS[idx] {
            idx += 1;
        }
        let mag = NL4_MAG_NORM[idx];
        if neg {
            ((idx as u8) | 8, -mag)
        } else {
            (idx as u8, mag)
        }
    }
}

/// Fit per-128 f16 super-scale + 8 x u4 G=16 sub-scales + non-uniform codes (RTN / initial grid).
pub(crate) fn nl_grid_fit_pub(
    w: &[f32],
    rows: usize,
    k: usize,
    bits: u8,
) -> (Vec<u16>, Vec<u32>, Vec<u8>) {
    nl_grid_fit(w, rows, k, bits)
}

fn nl_grid_fit(w: &[f32], rows: usize, k: usize, bits: u8) -> (Vec<u16>, Vec<u32>, Vec<u8>) {
    let groups = rows * k / GROUP;
    let mut scales = vec![0u16; groups];
    let mut subs = vec![0u32; groups];
    let mut codes = vec![0u8; rows * k];
    for g in 0..groups {
        let gw = &w[g * GROUP..(g + 1) * GROUP];
        let gcodes = &mut codes[g * GROUP..(g + 1) * GROUP];
        // Step 1: per-16 continuous L2-optimal sub-scale fit (3 alternating Lloyd-Max steps).
        let mut s_cont = [0.0f32; 8];
        let mut s_max = 0.0f32;
        for sg in 0..8 {
            let sw = &gw[sg * 16..(sg + 1) * 16];
            let amax = sw.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if amax == 0.0 || !amax.is_finite() {
                continue;
            }
            let mut s = amax * match bits {
                2 => 0.80,
                3 => 0.90,
                _ => 0.95,
            };
            for _ in 0..3 {
                let inv = 1.0 / s.max(1e-30);
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for &v in sw {
                    let (_, c) = nl_snap(v * inv, bits);
                    num += v * c;
                    den += c * c;
                }
                if den > 0.0 {
                    let s_next = (num / den).max(1e-30);
                    if s_next.is_finite() {
                        s = s_next;
                    }
                }
            }
            s_cont[sg] = s;
            if s > s_max {
                s_max = s;
            }
        }
        if s_max == 0.0 || !s_max.is_finite() {
            continue;
        }
        // Step 2: quantize D_f16 and 8 x u4 sub-scales `(nib + 1) / 16` with local neighborhood
        // L2 search + closed-form super-scale refit.
        let mut d_bits = f32_to_f16(s_max);
        let mut d = f16_to_f32(d_bits);
        if !(d.is_finite() && d > 0.0) {
            continue;
        }
        let mut nibs = [0u8; 8];
        for sg in 0..8 {
            nibs[sg] = (16.0 * s_cont[sg] / d - 1.0).round().clamp(0.0, 15.0) as u8;
        }
        for pass in 0..2 {
            // Refine each sub-group's u4 nibble over {nib-1, nib, nib+1} by exact L2 error.
            let mut num_d = 0.0f64;
            let mut den_d = 0.0f64;
            for sg in 0..8 {
                let sw = &gw[sg * 16..(sg + 1) * 16];
                let lo = nibs[sg].saturating_sub(1);
                let hi = (nibs[sg] + 1).min(15);
                let mut best_nib = nibs[sg];
                let mut best_err = f64::INFINITY;
                for cand in lo..=hi {
                    let eff = d * f32::from(cand + 1) * (1.0 / 16.0);
                    let inv = 1.0 / eff;
                    let mut err = 0.0f64;
                    for &v in sw {
                        let (_, c) = nl_snap(v * inv, bits);
                        let diff = f64::from(v) - f64::from(eff * c);
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_nib = cand;
                    }
                }
                nibs[sg] = best_nib;
                let sub_f = f32::from(best_nib + 1) * (1.0 / 16.0);
                let eff = d * sub_f;
                let inv = 1.0 / eff;
                for (i, &v) in sw.iter().enumerate() {
                    let (code, c) = nl_snap(v * inv, bits);
                    gcodes[sg * 16 + i] = code;
                    let sc = f64::from(sub_f * c);
                    num_d += f64::from(v) * sc;
                    den_d += sc * sc;
                }
            }
            if pass == 0 && den_d > 0.0 {
                let prop = f32_to_f16((num_d / den_d).max(0.0) as f32);
                let prop_f = f16_to_f32(prop);
                if prop_f.is_finite() && prop_f > 0.0 {
                    d_bits = prop;
                    d = prop_f;
                }
            }
        }
        let mut sub_u4 = 0u32;
        for sg in 0..8 {
            sub_u4 |= u32::from(nibs[sg] & 15) << (4 * sg);
        }
        scales[g] = d_bits;
        subs[g] = sub_u4;
    }
    (scales, subs, codes)
}

fn nl_dequant(scales: &[f32], subs: &[u32], codes: &[u8], bits: u8) -> Vec<f32> {
    let mut out = vec![0.0f32; codes.len()];
    let inv_norm = if bits == 3 {
        1.0f32 / (16.0 * 125.0)
    } else {
        1.0f32 / (16.0 * 127.0)
    };
    for (((gc, go), &d), &sub_u4) in codes
        .chunks_exact(GROUP)
        .zip(out.chunks_exact_mut(GROUP))
        .zip(scales)
        .zip(subs)
    {
        if d == 0.0 {
            continue;
        }
        let d_base = d * inv_norm;
        for sg in 0..8 {
            let mul = d_base * f32::from(((sub_u4 >> (4 * sg)) & 15) as u8 + 1);
            let sc = &gc[sg * 16..(sg + 1) * 16];
            let so = &mut go[sg * 16..(sg + 1) * 16];
            if bits == 2 {
                for (dst, &c) in so.iter_mut().zip(sc) {
                    *dst = mul * f32::from(NL2_I8[(c & 3) as usize]);
                }
            } else if bits == 3 {
                for (dst, &c) in so.iter_mut().zip(sc) {
                    *dst = mul * f32::from(NL3_I8[(c & 7) as usize]);
                }
            } else {
                for (dst, &c) in so.iter_mut().zip(sc) {
                    let mag = f32::from(NL4_MAG_I8[(c & 7) as usize]);
                    *dst = mul * if (c & 8) != 0 { -mag } else { mag };
                }
            }
        }
    }
    out
}

fn gptq_solve_nl(
    w: &[f32],
    rows: usize,
    k: usize,
    scales: &[f32],
    subs: &[u32],
    perm: &[usize],
    u: &Dense,
    bits: u8,
) -> Vec<u8> {
    let groups = k / GROUP;
    let mut codes = vec![0u8; rows * k];
    let mut residual = Dense::zeros(rows, k);
    for r in 0..rows {
        let src = &w[r * k..(r + 1) * k];
        for (j, &p) in perm.iter().enumerate() {
            residual.data[r * k + j] = f64::from(src[p]);
        }
    }
    let mut errors = vec![0.0f64; rows * GPTQ_BLOCK];
    let mut start = 0;
    while start < k {
        let end = (start + GPTQ_BLOCK).min(k);
        let width = end - start;
        for r in 0..rows {
            let row = &mut residual.data[r * k..(r + 1) * k];
            let row_scales = &scales[r * groups..(r + 1) * groups];
            let row_subs = &subs[r * groups..(r + 1) * groups];
            for j in start..end {
                let col = perm[j];
                let grp = col / GROUP;
                let sg = (col % GROUP) / 16;
                let d = row_scales[grp];
                let value = row[j];
                let (code, quantized) = if d == 0.0 {
                    (0u8, 0.0f64)
                } else {
                    let nib = ((row_subs[grp] >> (4 * sg)) & 15) as u8;
                    let eff = d * f32::from(nib + 1) * (1.0 / 16.0);
                    let (c, cent) = nl_snap((value as f32) / eff, bits);
                    (c, f64::from(eff * cent))
                };
                let diag = u.at(j, j);
                let error = (value - quantized) / diag;
                errors[r * GPTQ_BLOCK + (j - start)] = error;
                codes[r * k + col] = code;
                let u_row = u.row(j);
                for t in j + 1..end {
                    row[t] -= error * u_row[t];
                }
            }
        }
        if end < k {
            let tail = k - end;
            let lhs = MatRef::from_row_major_slice(&errors, rows, GPTQ_BLOCK).subcols(0, width);
            matmul(
                residual.mat_mut().submatrix_mut(0, end, rows, tail),
                Accum::Add,
                lhs,
                u.mat().submatrix(start, end, width, tail),
                -1.0,
                Par::Seq,
            );
        }
        start = end;
    }
    codes
}

/// Hessian-optimal refit of per-128 f16 super-scale and 8 x u4 G=16 sub-scales for fixed codes.
fn refit_scales_nl(
    w: &[f32],
    codes: &[u8],
    cur_scales: &[u16],
    cur_subs: &[u32],
    rows: usize,
    k: usize,
    h: &Dense,
    bits: u8,
) -> (Vec<u16>, Vec<u32>) {
    let groups = k / GROUP;
    let mut out_scales = cur_scales.to_vec();
    let mut out_subs = cur_subs.to_vec();
    let mut q_sub = vec![0.0f64; rows * GROUP];
    let mut block_h = Dense::zeros(GROUP, GROUP);
    let mut weighted = vec![0.0f64; rows * GROUP];
    let mut resid = vec![0.0f64; rows * GROUP];
    let mut resid_h = vec![0.0f64; rows * GROUP];
    for b in 0..groups {
        for i in 0..GROUP {
            block_h.data[i * GROUP..(i + 1) * GROUP]
                .copy_from_slice(&h.row(b * GROUP + i)[b * GROUP..(b + 1) * GROUP]);
        }
        // 1. Update each G=16 sub-scale nibble using exact 128x128 block residual against H_b.
        for r in 0..rows {
            let idx = r * groups + b;
            let d = f64::from(f16_to_f32(cur_scales[idx]));
            let su = cur_subs[idx];
            for c in 0..GROUP {
                let sg = c / 16;
                let nib = ((su >> (4 * sg)) & 15) as u8;
                let cent = f64::from(nl_centroid(codes[r * k + b * GROUP + c], bits));
                let qv = d * (f64::from(nib + 1) / 16.0) * cent;
                resid[r * GROUP + c] = f64::from(w[r * k + b * GROUP + c]) - qv;
            }
        }
        matmul(
            MatMut::from_row_major_slice_mut(&mut resid_h, rows, GROUP),
            Accum::Replace,
            MatRef::from_row_major_slice(&resid, rows, GROUP),
            block_h.mat(),
            1.0,
            Par::Seq,
        );
        for r in 0..rows {
            let idx = r * groups + b;
            let d = f64::from(f16_to_f32(cur_scales[idx]));
            if cur_scales[idx] == 0 || d <= 0.0 {
                continue;
            }
            let cur_su = cur_subs[idx];
            let mut new_su = 0u32;
            for sg in 0..8 {
                let old_nib = ((cur_su >> (4 * sg)) & 15) as u8;
                let a_old = d * (f64::from(old_nib + 1) / 16.0);
                let base = sg * 16;
                let mut cs = [0.0f64; 16];
                for i in 0..16 {
                    cs[i] = f64::from(nl_centroid(codes[r * k + b * GROUP + base + i], bits));
                }
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for i in 0..16 {
                    num += resid_h[r * GROUP + base + i] * cs[i];
                    let hrow = &block_h.data[(base + i) * GROUP + base..(base + i) * GROUP + base + 16];
                    let mut hc = 0.0f64;
                    for j in 0..16 {
                        hc += hrow[j] * cs[j];
                    }
                    den += cs[i] * hc;
                }
                let nib = if den > 1e-30 {
                    let a_new = (a_old + num / den).max(0.0);
                    (16.0 * a_new / d - 1.0).round().clamp(0.0, 15.0) as u8
                } else {
                    old_nib
                };
                new_su |= u32::from(nib & 15) << (4 * sg);
            }
            out_subs[idx] = new_su;
        }
        // 2. Closed-form Hessian super-scale refit for the updated sub-scales.
        for r in 0..rows {
            let su = out_subs[r * groups + b];
            for c in 0..GROUP {
                let sg = c / 16;
                let nib = ((su >> (4 * sg)) & 15) as u8;
                let cent = f64::from(nl_centroid(codes[r * k + b * GROUP + c], bits));
                q_sub[r * GROUP + c] = (f64::from(nib + 1) / 16.0) * cent;
            }
        }
        matmul(
            MatMut::from_row_major_slice_mut(&mut weighted, rows, GROUP),
            Accum::Replace,
            MatRef::from_row_major_slice(&q_sub, rows, GROUP),
            block_h.mat(),
            1.0,
            Par::Seq,
        );
        for r in 0..rows {
            let idx = r * groups + b;
            if cur_scales[idx] == 0 {
                continue;
            }
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for c in 0..GROUP {
                let hc = weighted[r * GROUP + c];
                num += f64::from(w[r * k + b * GROUP + c]) * hc;
                den += q_sub[r * GROUP + c] * hc;
            }
            if den > 0.0 {
                let proposal = (num / den).max(0.0) as f32;
                let bits16 = f32_to_f16(proposal);
                if f16_to_f32(bits16).is_finite() {
                    out_scales[idx] = bits16;
                }
            }
        }
    }
    (out_scales, out_subs)
}

struct Gptq3Nl {
    scales: Vec<u16>,
    subs: Vec<u32>,
    codes: Vec<u8>,
    refit_rounds: usize,
}

fn gptq3_matrix_nl(
    w: &[f32],
    rows: usize,
    k: usize,
    h: &Dense,
    bits: u8,
) -> Result<Gptq3Nl, String> {
    let (mut scales, mut subs, _rtn_codes) = nl_grid_fit(w, rows, k, bits);
    let perm = argsort_descending_diagonal(h);
    let u = {
        let permuted = permute_symmetric(h, &perm);
        inverse_cholesky_upper(&permuted)?
    };
    let objective = |q: &[f32]| trace_form(&weighted_error(w, q, rows, None), rows, h);
    let mut codes = gptq_solve_nl(w, rows, k, &scales_f32(&scales), &subs, &perm, &u, bits);
    let mut score = objective(&nl_dequant(&scales_f32(&scales), &subs, &codes, bits));
    let mut accepted = 0;
    for round in 1..=MAX_REFIT_ROUNDS {
        let (prop_scales, prop_subs) =
            refit_scales_nl(w, &codes, &scales, &subs, rows, k, h, bits);
        let cand_codes = gptq_solve_nl(
            w,
            rows,
            k,
            &scales_f32(&prop_scales),
            &prop_subs,
            &perm,
            &u,
            bits,
        );
        let cand_score = objective(&nl_dequant(
            &scales_f32(&prop_scales),
            &prop_subs,
            &cand_codes,
            bits,
        ));
        if cand_score >= score {
            break;
        }
        scales = prop_scales;
        subs = prop_subs;
        codes = cand_codes;
        score = cand_score;
        accepted = round;
    }
    Ok(Gptq3Nl {
        scales,
        subs,
        codes,
        refit_rounds: accepted,
    })
}

// ─── AWQ ───────────────────────────────────────────────────────────────────

/// `s = max(stat, 1e-12)^(alpha/2) / geomean`, as the kill screen's helper.
fn awq_scales(stats: &[f64], alpha: f64) -> Vec<f32> {
    let powered: Vec<f64> = stats
        .iter()
        .map(|&x| x.max(1e-12).powf(alpha / 2.0))
        .collect();
    let geomean = (powered.iter().map(|x| x.ln()).sum::<f64>() / powered.len() as f64).exp();
    powered.into_iter().map(|x| (x / geomean) as f32).collect()
}

/// `H' = D^-1 H D^-1`.
fn fold_hessian(h: &Dense, sd: &[f32]) -> Dense {
    let mut out = h.clone();
    for i in 0..h.rows {
        let inv_i = 1.0 / f64::from(sd[i]);
        for j in 0..h.cols {
            out.data[i * h.cols + j] *= inv_i / f64::from(sd[j]);
        }
    }
    out
}

fn fold_down(w: &[f32], rows: usize, k: usize, sd: &[f32]) -> Vec<f32> {
    let mut out = w.to_vec();
    for row in out.chunks_exact_mut(k) {
        for (value, &s) in row.iter_mut().zip(sd) {
            *value *= s;
        }
    }
    debug_assert_eq!(out.len(), rows * k);
    out
}

// ─── per-expert solve ──────────────────────────────────────────────────────

/// One expert's Hessians in the unrotated basis: normalized (`/ count`) f64.
pub(crate) struct ExpertHessians {
    gate_up: Dense,
    down: Dense,
    /// `diag(down)` of the unnormalized sum: the AWQ statistic `sum p^2 h^2`.
    down_diagonal_raw: Vec<f64>,
}

impl ExpertHessians {
    /// From unnormalized row-major f32 sums and the routed-token count.
    pub(crate) fn from_sums(
        gate_up: impl Iterator<Item = f64>,
        hidden: usize,
        down: impl Iterator<Item = f64>,
        inter: usize,
        count: u64,
    ) -> Result<Self, String> {
        if count == 0 {
            return Err("no routed tokens".to_string());
        }
        let inverse = 1.0 / count as f64;
        let take = |source: &mut dyn Iterator<Item = f64>, k: usize| -> Result<Dense, String> {
            let mut out = Dense::zeros(k, k);
            for (slot, value) in out.data.iter_mut().zip(source) {
                *slot = value * inverse;
            }
            if out.data.iter().any(|v| !v.is_finite()) {
                return Err("Hessian contains non-finite values".to_string());
            }
            Ok(out)
        };
        let gate_up = take(&mut { gate_up }, hidden)?;
        let down = take(&mut { down }, inter)?;
        let down_diagonal_raw = (0..inter).map(|i| down.at(i, i) * count as f64).collect();
        Ok(Self {
            gate_up,
            down,
            down_diagonal_raw,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Objective {
    pub(crate) rtn: f64,
    pub(crate) final_: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitObjectives {
    pub(crate) gate_up: Objective,
    pub(crate) down: Objective,
}

pub(crate) struct ExpertReport {
    pub(crate) status: RecordStatus,
    pub(crate) reason: Option<String>,
    pub(crate) alpha: f64,
    pub(crate) group_alphas: Option<Vec<f64>>,
    pub(crate) awq_objective: Vec<(f64, f64)>,
    pub(crate) gate_up_refit_rounds: usize,
    pub(crate) down_refit_rounds: usize,
    pub(crate) train: Option<SplitObjectives>,
    pub(crate) test: Option<SplitObjectives>,
}

pub(crate) struct SolverConfig {
    pub(crate) alphas: Vec<f64>,
    pub(crate) awq_groups: bool,
    pub(crate) bits: u8,
    pub(crate) nl: bool,
    pub(crate) down_bits: u8,
    pub(crate) down_nl: bool,
}

/// The weights of one expert (BF16 source widened to f32).
pub(crate) struct ExpertWeights<'a> {
    pub(crate) gate_up: &'a [f32],
    pub(crate) down: &'a [f32],
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
}

impl ExpertWeights<'_> {
    fn gate_up_rows(&self) -> usize {
        2 * self.inter
    }

    fn check(&self) -> Result<(), String> {
        if self.hidden % GATE_UP_ROTATION != 0 || self.inter % DOWN_ROTATION != 0 {
            return Err(format!(
                "hidden {} must be a multiple of {GATE_UP_ROTATION} and the intermediate {} of \
                 {DOWN_ROTATION}",
                self.hidden, self.inter
            ));
        }
        if self.gate_up.len() != self.gate_up_rows() * self.hidden
            || self.down.len() != self.hidden * self.inter
        {
            return Err("expert weight lengths do not match hidden/intermediate".to_string());
        }
        Ok(())
    }
}

fn pack_matrix(
    rows: usize,
    k: usize,
    scales: Vec<u16>,
    codes: &[u8],
    bits: u8,
) -> Result<MatrixCodes, String> {
    match bits {
        6 => MatrixCodes::from_codes_w6(rows, k, scales, codes),
        5 => MatrixCodes::from_codes_w5(rows, k, scales, codes),
        4 => MatrixCodes::from_codes(rows, k, scales, codes),
        3 => MatrixCodes::from_codes_w3(rows, k, scales, codes),
        2 => MatrixCodes::from_codes_w2(rows, k, scales, codes),
        other => Err(format!("unsupported planar bit width {other}")),
    }
}

/// Symmetric RTN, no fold: the record the production symmetric encoder would
/// write for this expert.
pub(crate) fn rtn_record(
    layer: u32,
    expert: u32,
    weights: &ExpertWeights<'_>,
) -> Result<ExpertRecord, String> {
    rtn_record_with_bits(layer, expert, weights, 4)
}

pub(crate) fn rtn_record_with_bits(
    layer: u32,
    expert: u32,
    weights: &ExpertWeights<'_>,
    bits: u8,
) -> Result<ExpertRecord, String> {
    rtn_record_with_codecs(layer, expert, weights, bits, bits)
}

pub(crate) fn rtn_record_with_codecs(
    layer: u32,
    expert: u32,
    weights: &ExpertWeights<'_>,
    gu_bits: u8,
    dn_bits: u8,
) -> Result<ExpertRecord, String> {
    rtn_record_with_modes(layer, expert, weights, gu_bits, false, dn_bits, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rtn_record_with_modes(
    layer: u32,
    expert: u32,
    weights: &ExpertWeights<'_>,
    gu_bits: u8,
    gu_nl: bool,
    dn_bits: u8,
    dn_nl: bool,
) -> Result<ExpertRecord, String> {
    weights.check()?;
    let gate_rows = weights.gate_up_rows();
    let gate = rotate_rows(
        weights.gate_up,
        gate_rows,
        weights.hidden,
        GATE_UP_ROTATION,
        GATE_UP_SEEDS,
    );
    let down = rotate_rows(
        weights.down,
        weights.hidden,
        weights.inter,
        DOWN_ROTATION,
        DOWN_SEEDS,
    );
    let gate_up = if gu_nl {
        let (sc, su, co) = nl_grid_fit(&gate, gate_rows, weights.hidden, gu_bits);
        match gu_bits {
            2 => MatrixCodes::from_codes_nl2(gate_rows, weights.hidden, sc, &su, &co)?,
            3 => MatrixCodes::from_codes_nl3(gate_rows, weights.hidden, sc, &su, &co)?,
            _ => MatrixCodes::from_codes_nl4(gate_rows, weights.hidden, sc, &su, &co)?,
        }
    } else {
        let (gate_scales, gate_codes) =
            sym_grid_for_bits(&gate, gate_rows, weights.hidden, gu_bits);
        pack_matrix(gate_rows, weights.hidden, gate_scales, &gate_codes, gu_bits)?
    };
    let down_packed = if dn_nl {
        let (sc, su, co) = nl_grid_fit(&down, weights.hidden, weights.inter, dn_bits);
        match dn_bits {
            2 => MatrixCodes::from_codes_nl2(weights.hidden, weights.inter, sc, &su, &co)?,
            3 => MatrixCodes::from_codes_nl3(weights.hidden, weights.inter, sc, &su, &co)?,
            _ => MatrixCodes::from_codes_nl4(weights.hidden, weights.inter, sc, &su, &co)?,
        }
    } else {
        let (down_scales, down_codes) =
            sym_grid_for_bits(&down, weights.hidden, weights.inter, dn_bits);
        pack_matrix(
            weights.hidden,
            weights.inter,
            down_scales,
            &down_codes,
            dn_bits,
        )?
    };
    Ok(ExpertRecord {
        layer,
        expert,
        status: RecordStatus::RtnFallback,
        alpha: 0.0,
        gate_up,
        down: down_packed,
    })
}

/// RTN `tr(E H E^T)` of unfolded weights, for the baseline column.
fn rtn_objective(
    rotated: &[f32],
    rows: usize,
    k: usize,
    h: &Dense,
    bits: u8,
    nl: bool,
) -> f64 {
    if nl {
        let (scales, subs, codes) = nl_grid_fit(rotated, rows, k, bits);
        let q = nl_dequant(&scales_f32(&scales), &subs, &codes, bits);
        return trace_form(&weighted_error(rotated, &q, rows, None), rows, h);
    }
    let (scales, codes) = sym_grid_for_bits(rotated, rows, k, bits);
    let q = dequant_for_bits(&scales_f32(&scales), &codes, bits);
    trace_form(&weighted_error(rotated, &q, rows, None), rows, h)
}

/// The down objective of a fold `sd` on a Hessian: RTN of the folded rotated
/// weights against `H' = D^-1 H D^-1` rotated.
fn folded_down_objective(
    weights: &ExpertWeights<'_>,
    h: &Dense,
    sd: &[f32],
    rotation: &Fwht,
    bits: u8,
    nl: bool,
) -> f64 {
    let folded = fold_down(weights.down, weights.hidden, weights.inter, sd);
    let rotated = rotate_rows(
        &folded,
        weights.hidden,
        weights.inter,
        DOWN_ROTATION,
        DOWN_SEEDS,
    );
    let mut hessian = fold_hessian(h, sd);
    rotation.rotate_symmetric(&mut hessian);
    rtn_objective(
        &rotated,
        weights.hidden,
        weights.inter,
        &hessian,
        bits,
        nl,
    )
}

/// The `up` projection RTN objective under an AWQ fold `sd`: `up` rows are divided by `sd`,
/// quantized in the rotated basis, and evaluated back in the unfolded domain (`row_scale = sd`).
/// Used during asymmetric (`gu_bits != dn_bits`) alpha search so folding balances `up` and `down`.
fn folded_up_objective(
    weights: &ExpertWeights<'_>,
    gate_h_rot: &Dense,
    sd: &[f32],
    gu_bits: u8,
    gu_nl: bool,
) -> f64 {
    let (hidden, inter) = (weights.hidden, weights.inter);
    let mut folded_up = vec![0.0f32; inter * hidden];
    for row in 0..inter {
        let src = &weights.gate_up[(inter + row) * hidden..(inter + row + 1) * hidden];
        let dst = &mut folded_up[row * hidden..(row + 1) * hidden];
        let inv = 1.0 / sd[row];
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * inv;
        }
    }
    let rotated = rotate_rows(&folded_up, inter, hidden, GATE_UP_ROTATION, GATE_UP_SEEDS);
    let q = if gu_nl {
        let (scales, subs, codes) = nl_grid_fit(&rotated, inter, hidden, gu_bits);
        nl_dequant(&scales_f32(&scales), &subs, &codes, gu_bits)
    } else {
        let (scales, codes) = sym_grid_for_bits(&rotated, inter, hidden, gu_bits);
        dequant_for_bits(&scales_f32(&scales), &codes, gu_bits)
    };
    let err = weighted_error(&rotated, &q, inter, Some(sd));
    trace_form(&err, inter, gate_h_rot)
}

/// Calibrated solve of one expert; the full pipeline of the module docs.
pub(crate) fn solve_expert(
    layer: u32,
    expert: u32,
    weights: &ExpertWeights<'_>,
    train: &ExpertHessians,
    test: Option<&ExpertHessians>,
    config: &SolverConfig,
) -> Result<(ExpertRecord, ExpertReport), String> {
    weights.check()?;
    let (hidden, inter) = (weights.hidden, weights.inter);
    let gate_rows = weights.gate_up_rows();
    let gate_rotation = Fwht::new(GATE_UP_ROTATION, GATE_UP_SEEDS);
    let down_rotation = Fwht::new(DOWN_ROTATION, DOWN_SEEDS);

    let gu_bits = config.bits;
    let gu_nl = config.nl;
    let dn_bits = config.down_bits;
    let dn_nl = config.down_nl;
    let asymmetric = gu_bits != dn_bits || gu_nl != dn_nl;

    let mut gate_h = train.gate_up.clone();
    gate_rotation.rotate_symmetric(&mut gate_h);

    // ── alpha search on the train objective ──
    // For uniform codecs, search on `down` (matching the original gptq3 pipeline).
    // For asymmetric codecs where `gate_up` differs in width from `down`, search on the
    // normalized sum of `up` and `down` relative errors so folding balances both projections.
    let (base_up, base_dn) = if asymmetric {
        let ones = vec![1.0f32; inter];
        let u0 = folded_up_objective(weights, &gate_h, &ones, gu_bits, gu_nl).max(1e-30);
        let d0 = folded_down_objective(
            weights,
            &train.down,
            &ones,
            &down_rotation,
            dn_bits,
            dn_nl,
        )
        .max(1e-30);
        (u0, d0)
    } else {
        (1.0, 1.0)
    };
    let score_fold = |sd: &[f32]| -> f64 {
        let dn_loss =
            folded_down_objective(weights, &train.down, sd, &down_rotation, dn_bits, dn_nl);
        if asymmetric {
            let up_loss = folded_up_objective(weights, &gate_h, sd, gu_bits, gu_nl);
            (up_loss / base_up) + (dn_loss / base_dn)
        } else {
            dn_loss
        }
    };
    let mut awq_objective = Vec::with_capacity(config.alphas.len());
    let mut best: Option<(f64, f64, Vec<f32>)> = None;
    for &alpha in &config.alphas {
        let sd = awq_scales(&train.down_diagonal_raw, alpha);
        let loss = score_fold(&sd);
        awq_objective.push((alpha, loss));
        if loss.is_finite() && best.as_ref().map_or(true, |(score, _, _)| loss < *score) {
            best = Some((loss, alpha, sd));
        }
    }
    let (mut score, alpha, mut sd) = best
        .map(|(s, a, sd)| (s, a, sd))
        .ok_or("no finite AWQ objective")?;
    let mut group_alphas = None;
    if config.awq_groups {
        let mut chosen = vec![alpha; inter / DOWN_ROTATION];
        for group in 0..inter / DOWN_ROTATION {
            let slice = group * DOWN_ROTATION..(group + 1) * DOWN_ROTATION;
            for &candidate in &config.alphas {
                let mut proposal = sd.clone();
                proposal[slice.clone()].copy_from_slice(&awq_scales(
                    &train.down_diagonal_raw[slice.clone()],
                    candidate,
                ));
                let loss = score_fold(&proposal);
                if loss < score {
                    score = loss;
                    sd = proposal;
                    chosen[group] = candidate;
                }
            }
        }
        group_alphas = Some(chosen);
    }

    // ── fold, rotate, solve ──
    let mut folded_gate = weights.gate_up.to_vec();
    for row in inter..gate_rows {
        let divisor = sd[row - inter];
        for value in &mut folded_gate[row * hidden..(row + 1) * hidden] {
            *value /= divisor;
        }
    }
    let gate_rotated = rotate_rows(
        &folded_gate,
        gate_rows,
        hidden,
        GATE_UP_ROTATION,
        GATE_UP_SEEDS,
    );
    drop(folded_gate);

    let folded_down = fold_down(weights.down, hidden, inter, &sd);
    let down_rotated = rotate_rows(&folded_down, hidden, inter, DOWN_ROTATION, DOWN_SEEDS);
    drop(folded_down);
    let mut down_h = fold_hessian(&train.down, &sd);
    down_rotation.rotate_symmetric(&mut down_h);

    let (gate_codes_packed, gate_final, gate_refit_rounds) = if gu_nl {
        let s = gptq3_matrix_nl(&gate_rotated, gate_rows, hidden, &gate_h, gu_bits)?;
        let dq = nl_dequant(&scales_f32(&s.scales), &s.subs, &s.codes, gu_bits);
        let mc = match gu_bits {
            2 => MatrixCodes::from_codes_nl2(gate_rows, hidden, s.scales, &s.subs, &s.codes)?,
            3 => MatrixCodes::from_codes_nl3(gate_rows, hidden, s.scales, &s.subs, &s.codes)?,
            _ => MatrixCodes::from_codes_nl4(gate_rows, hidden, s.scales, &s.subs, &s.codes)?,
        };
        (mc, dq, s.refit_rounds)
    } else {
        let gate_solved = gptq3_matrix(&gate_rotated, gate_rows, hidden, &gate_h, gu_bits)?;
        let gate_dq = dequant_for_bits(
            &scales_f32(&gate_solved.scales),
            &gate_solved.codes,
            gu_bits,
        );
        (
            pack_matrix(
                gate_rows,
                hidden,
                gate_solved.scales,
                &gate_solved.codes,
                gu_bits,
            )?,
            gate_dq,
            gate_solved.refit_rounds,
        )
    };
    let (down_codes_packed, down_final, down_refit_rounds) = if dn_nl {
        let s = gptq3_matrix_nl(&down_rotated, hidden, inter, &down_h, dn_bits)?;
        let dq = nl_dequant(&scales_f32(&s.scales), &s.subs, &s.codes, dn_bits);
        let mc = match dn_bits {
            2 => MatrixCodes::from_codes_nl2(hidden, inter, s.scales, &s.subs, &s.codes)?,
            3 => MatrixCodes::from_codes_nl3(hidden, inter, s.scales, &s.subs, &s.codes)?,
            _ => MatrixCodes::from_codes_nl4(hidden, inter, s.scales, &s.subs, &s.codes)?,
        };
        (mc, dq, s.refit_rounds)
    } else {
        let down_solved = gptq3_matrix(&down_rotated, hidden, inter, &down_h, dn_bits)?;
        let down_dq = dequant_for_bits(
            &scales_f32(&down_solved.scales),
            &down_solved.codes,
            dn_bits,
        );
        (
            pack_matrix(
                hidden,
                inter,
                down_solved.scales,
                &down_solved.codes,
                dn_bits,
            )?,
            down_dq,
            down_solved.refit_rounds,
        )
    };
    drop(gate_h);
    drop(down_h);

    // ── objectives, unfolded domain ──
    let gate_row_scale: Vec<f32> = (0..gate_rows)
        .map(|row| if row < inter { 1.0 } else { sd[row - inter] })
        .collect();
    let unfolded_gate = rotate_rows(
        weights.gate_up,
        gate_rows,
        hidden,
        GATE_UP_ROTATION,
        GATE_UP_SEEDS,
    );
    let unfolded_down = rotate_rows(weights.down, hidden, inter, DOWN_ROTATION, DOWN_SEEDS);
    let gate_error_final =
        weighted_error(&gate_rotated, &gate_final, gate_rows, Some(&gate_row_scale));
    let down_error_final = weighted_error(&down_rotated, &down_final, hidden, None);
    let evaluate = |hessians: &ExpertHessians| -> SplitObjectives {
        let mut gate_h = hessians.gate_up.clone();
        gate_rotation.rotate_symmetric(&mut gate_h);
        let mut down_plain = hessians.down.clone();
        down_rotation.rotate_symmetric(&mut down_plain);
        let mut down_folded = fold_hessian(&hessians.down, &sd);
        down_rotation.rotate_symmetric(&mut down_folded);
        SplitObjectives {
            gate_up: Objective {
                rtn: rtn_objective(
                    &unfolded_gate,
                    gate_rows,
                    hidden,
                    &gate_h,
                    gu_bits,
                    gu_nl,
                ),
                final_: trace_form(&gate_error_final, gate_rows, &gate_h),
            },
            down: Objective {
                rtn: rtn_objective(
                    &unfolded_down,
                    hidden,
                    inter,
                    &down_plain,
                    dn_bits,
                    dn_nl,
                ),
                final_: trace_form(&down_error_final, hidden, &down_folded),
            },
        }
    };
    let train_objectives = evaluate(train);
    let test_objectives = test.map(evaluate);

    let record = ExpertRecord {
        layer,
        expert,
        status: RecordStatus::Measured,
        alpha: alpha as f32,
        gate_up: gate_codes_packed,
        down: down_codes_packed,
    };
    let report = ExpertReport {
        status: RecordStatus::Measured,
        reason: None,
        alpha,
        group_alphas,
        awq_objective,
        gate_up_refit_rounds: gate_refit_rounds,
        down_refit_rounds: down_refit_rounds,
        train: Some(train_objectives),
        test: test_objectives,
    };
    Ok((record, report))
}

fn objective_json(split: &Option<SplitObjectives>) -> Value {
    let one = |objective: &Objective| {
        json!({
            "rtn": objective.rtn,
            "final": objective.final_,
            "ratio": if objective.rtn > 0.0 { objective.final_ / objective.rtn } else { 1.0 },
        })
    };
    match split {
        Some(split) => json!({"gate_up": one(&split.gate_up), "down": one(&split.down)}),
        None => Value::Null,
    }
}

// ─── CLI orchestration ─────────────────────────────────────────────────────

fn parse_expert_list(text: &str, experts: usize) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in text.split(',').filter(|p| !p.trim().is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a, b),
            None => (part, part),
        };
        let (a, b): (usize, usize) = (
            a.trim()
                .parse()
                .map_err(|_| format!("bad expert `{part}`"))?,
            b.trim()
                .parse()
                .map_err(|_| format!("bad expert `{part}`"))?,
        );
        if a > b || b >= experts {
            return Err(format!("expert range `{part}` outside 0..{experts}"));
        }
        out.extend(a..=b);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

struct Capture {
    json: Value,
    sidecar: HessianSidecar,
    json_sha256: String,
}

fn open_capture(dir: &Path, layer: usize) -> Result<Capture, String> {
    let json_path = dir.join(format!("L{layer:02}.json"));
    let text = fs::read(&json_path).map_err(|e| format!("read {}: {e}", json_path.display()))?;
    let json: Value =
        serde_json::from_slice(&text).map_err(|e| format!("parse {}: {e}", json_path.display()))?;
    if json["schema"] != "hipfire.qwen4.hessian_capture.layer.v1" || json["layer"] != layer {
        return Err(format!(
            "{} is not the layer-{layer} capture receipt",
            json_path.display()
        ));
    }
    if json["weights"] != "p2" && json["weights"] != "both" {
        return Err(format!("{} holds no p2 Hessian", json_path.display()));
    }
    let p2 = dir.join(format!("L{layer:02}.p2.hfhs"));
    let sidecar = HessianSidecar::open(&p2).map_err(|e| format!("open {}: {e}", p2.display()))?;
    Ok(Capture {
        json,
        sidecar,
        json_sha256: sha256_hex(&text),
    })
}

fn counts(json: &Value, key: &str) -> Result<Vec<u64>, String> {
    json[key]
        .as_array()
        .ok_or_else(|| format!("capture receipt has no `{key}` array"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| format!("`{key}` holds a non-integer"))
        })
        .collect()
}

fn load_hessians(
    capture: &Capture,
    layer: usize,
    expert: usize,
    hidden: usize,
    inter: usize,
    count: u64,
) -> Result<ExpertHessians, String> {
    let prefix = format!("model.language_model.layers.{layer}.mlp.experts");
    let fetch = |matrix: &str, k: usize| -> Result<_, String> {
        let name = format!("{prefix}.{matrix}");
        let record = capture
            .sidecar
            .get(&name, expert as u32)
            .ok_or_else(|| format!("Hessian record {name}[{expert}] is missing"))?;
        if record.k != k {
            return Err(format!("{name}[{expert}] has K={}, expected {k}", record.k));
        }
        Ok(record)
    };
    let gate_up = fetch("gate_up_proj", hidden)?;
    let down = fetch("down_proj", inter)?;
    ExpertHessians::from_sums(gate_up.iter_f64(), hidden, down.iter_f64(), inter, count)
}

struct ModelWeights {
    files: BTreeMap<String, SafetensorsFile>,
    names: BTreeMap<String, String>,
}

impl ModelWeights {
    fn open(dir: &Path, layer: usize) -> Result<Self, String> {
        let needed = [
            format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
            format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
        ];
        let index_path = dir.join("model.safetensors.index.json");
        let shard_of: BTreeMap<String, String> = if index_path.is_file() {
            let index: Value = serde_json::from_slice(
                &fs::read(&index_path)
                    .map_err(|e| format!("read {}: {e}", index_path.display()))?,
            )
            .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
            needed
                .iter()
                .map(|name| {
                    index["weight_map"][name]
                        .as_str()
                        .map(|shard| (name.clone(), shard.to_string()))
                        .ok_or_else(|| format!("{name} is not in the checkpoint index"))
                })
                .collect::<Result<_, _>>()?
        } else {
            needed
                .iter()
                .map(|name| (name.clone(), "model.safetensors".to_string()))
                .collect()
        };
        let mut files = BTreeMap::new();
        for shard in shard_of.values() {
            if !files.contains_key(shard) {
                let path = dir.join(shard);
                let file = SafetensorsFile::open(&path)
                    .map_err(|e| format!("open {}: {e}", path.display()))?;
                files.insert(shard.clone(), file);
            }
        }
        Ok(Self {
            files,
            names: shard_of,
        })
    }

    /// Expert `e` of a stacked `[E, rows, k]` BF16 tensor, widened to f32.
    fn expert(
        &self,
        name: &str,
        expert: usize,
        experts: usize,
        rows: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        let shard = &self.names[name];
        let (meta, bytes) = self.files[shard]
            .tensor_data(name)
            .ok_or_else(|| format!("{name} is missing from {shard}"))?;
        if meta.dtype != "BF16" || meta.shape != [experts, rows, k] {
            return Err(format!(
                "{name} is {} {:?}, expected BF16 [{experts}, {rows}, {k}]",
                meta.dtype, meta.shape
            ));
        }
        let span = rows * k * 2;
        Ok(bytes[expert * span..(expert + 1) * span]
            .chunks_exact(2)
            .map(|pair| bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
            .collect())
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let temporary = path.with_extension(format!(
        "{}.partial",
        path.extension().and_then(|e| e.to_str()).unwrap_or("tmp")
    ));
    fs::write(&temporary, bytes).map_err(|e| format!("write {}: {e}", temporary.display()))?;
    fs::rename(&temporary, path)
        .map_err(|e| format!("rename {} to {}: {e}", temporary.display(), path.display()))
}

fn peak_rss_kib() -> u64 {
    // SAFETY: `getrusage` only writes the zero-initialized struct we pass.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            usage.ru_maxrss as u64
        } else {
            0
        }
    }
}

struct LayerContext<'a> {
    layer: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    min_tokens: u64,
    config: SolverConfig,
    train: Capture,
    test: Option<Capture>,
    train_count: Vec<u64>,
    test_count: Vec<u64>,
    count_even: Vec<u64>,
    count_odd: Vec<u64>,
    weights: ModelWeights,
    out_dir: &'a Path,
    reuse_gate_up: Option<&'a Path>,
}

/// Re-solve only `down_proj` under an existing record's stored `f32` `alpha` and `gate_up` codes.
/// Because `gate_up` is copied verbatim and not re-evaluated, the returned report records `0.0`
/// for `gate_up` objectives and `test: None`.
fn solve_down_reusing_gate_up(
    prior: &ExpertRecord,
    weights: &ExpertWeights<'_>,
    train: &ExpertHessians,
    dn_bits: u8,
    dn_nl: bool,
) -> Result<(ExpertRecord, ExpertReport), String> {
    weights.check()?;
    let (hidden, inter) = (weights.hidden, weights.inter);
    let alpha = f64::from(prior.alpha);
    let sd = awq_scales(&train.down_diagonal_raw, alpha);
    let down_rotation = Fwht::new(DOWN_ROTATION, DOWN_SEEDS);
    let folded_down = fold_down(weights.down, hidden, inter, &sd);
    let down_rotated = rotate_rows(&folded_down, hidden, inter, DOWN_ROTATION, DOWN_SEEDS);
    drop(folded_down);
    let mut down_h = fold_hessian(&train.down, &sd);
    down_rotation.rotate_symmetric(&mut down_h);

    let (down_codes_packed, down_final, down_refit_rounds) = if dn_nl {
        let s = gptq3_matrix_nl(&down_rotated, hidden, inter, &down_h, dn_bits)?;
        let dq = nl_dequant(&scales_f32(&s.scales), &s.subs, &s.codes, dn_bits);
        let mc = match dn_bits {
            2 => MatrixCodes::from_codes_nl2(hidden, inter, s.scales, &s.subs, &s.codes)?,
            3 => MatrixCodes::from_codes_nl3(hidden, inter, s.scales, &s.subs, &s.codes)?,
            _ => MatrixCodes::from_codes_nl4(hidden, inter, s.scales, &s.subs, &s.codes)?,
        };
        (mc, dq, s.refit_rounds)
    } else {
        let down_solved = gptq3_matrix(&down_rotated, hidden, inter, &down_h, dn_bits)?;
        let down_dq = dequant_for_bits(
            &scales_f32(&down_solved.scales),
            &down_solved.codes,
            dn_bits,
        );
        (
            pack_matrix(
                hidden,
                inter,
                down_solved.scales,
                &down_solved.codes,
                dn_bits,
            )?,
            down_dq,
            down_solved.refit_rounds,
        )
    };
    let unfolded_down = rotate_rows(weights.down, hidden, inter, DOWN_ROTATION, DOWN_SEEDS);
    let mut down_plain = train.down.clone();
    down_rotation.rotate_symmetric(&mut down_plain);
    let down_error_final = weighted_error(&down_rotated, &down_final, hidden, None);
    let dn_rtn = rtn_objective(
        &unfolded_down,
        hidden,
        inter,
        &down_plain,
        dn_bits,
        dn_nl,
    );
    let dn_fin = trace_form(&down_error_final, hidden, &down_h);
    let record = ExpertRecord {
        layer: prior.layer,
        expert: prior.expert,
        status: prior.status,
        alpha: prior.alpha,
        gate_up: prior.gate_up.clone(),
        down: down_codes_packed,
    };
    let report = ExpertReport {
        status: prior.status,
        reason: None,
        alpha,
        group_alphas: None,
        awq_objective: Vec::new(),
        gate_up_refit_rounds: 0,
        down_refit_rounds,
        train: Some(SplitObjectives {
            gate_up: Objective {
                rtn: 0.0,
                final_: 0.0,
            },
            down: Objective {
                rtn: dn_rtn,
                final_: dn_fin,
            },
        }),
        test: None,
    };
    Ok((record, report))
}

/// Solve one expert and write its record and report; returns the report JSON.
fn process_expert(ctx: &LayerContext<'_>, expert: usize) -> Result<Value, String> {
    let started = Instant::now();
    let layer = ctx.layer;
    let prefix = format!("model.language_model.layers.{layer}.mlp.experts");
    let gate_up = ctx.weights.expert(
        &format!("{prefix}.gate_up_proj"),
        expert,
        ctx.experts,
        2 * ctx.inter,
        ctx.hidden,
    )?;
    let down = ctx.weights.expert(
        &format!("{prefix}.down_proj"),
        expert,
        ctx.experts,
        ctx.hidden,
        ctx.inter,
    )?;
    let weights = ExpertWeights {
        gate_up: &gate_up,
        down: &down,
        hidden: ctx.hidden,
        inter: ctx.inter,
    };
    let admitted = ctx.count_even[expert].min(ctx.count_odd[expert]) >= ctx.min_tokens
        && ctx.train_count[expert] > 0;
    let mut fallback_reason = (!admitted).then(|| {
        format!(
            "below the {}-token floor on a parity half (even {}, odd {})",
            ctx.min_tokens, ctx.count_even[expert], ctx.count_odd[expert]
        )
    });
    let prior_reuse = match ctx.reuse_gate_up {
        Some(reuse_dir) => {
            let prior_path = reuse_dir
                .join(record_dir_name(layer))
                .join(record_file_name(expert));
            let prior_bytes = fs::read(&prior_path)
                .map_err(|e| format!("read reuse record {}: {e}", prior_path.display()))?;
            let prior = ExpertRecord::decode(&prior_bytes)
                .map_err(|e| format!("decode reuse record {}: {e}", prior_path.display()))?;
            let expected_gu_codec =
                crate::qwen4_expert_codes::MatrixCodec::from_bits_mode(
                    ctx.config.bits,
                    ctx.config.nl,
                )?;
            let prior_gu_codec = prior.gate_up.codec();
            if prior_gu_codec != expected_gu_codec {
                return Err(format!(
                    "reuse record {} has {} gate_up, expected {} (--bits {} --nl={})",
                    prior_path.display(),
                    prior_gu_codec.name(),
                    expected_gu_codec.name(),
                    ctx.config.bits,
                    ctx.config.nl
                ));
            }
            Some(prior)
        }
        None => None,
    };
    let solved = if admitted {
        let attempt = (|| {
            let train = load_hessians(
                &ctx.train,
                layer,
                expert,
                ctx.hidden,
                ctx.inter,
                ctx.train_count[expert],
            )?;
            let test = match &ctx.test {
                Some(capture) if ctx.test_count[expert] > 0 => Some(load_hessians(
                    capture,
                    layer,
                    expert,
                    ctx.hidden,
                    ctx.inter,
                    ctx.test_count[expert],
                )?),
                _ => None,
            };
            if let Some(prior) = prior_reuse.as_ref() {
                return solve_down_reusing_gate_up(
                    prior,
                    &weights,
                    &train,
                    ctx.config.down_bits,
                    ctx.config.down_nl,
                );
            }
            solve_expert(
                layer as u32,
                expert as u32,
                &weights,
                &train,
                test.as_ref(),
                &ctx.config,
            )
        })();
        match attempt {
            Ok(done) => Some(done),
            Err(error) => {
                fallback_reason = Some(format!("solver failed: {error}"));
                None
            }
        }
    } else {
        None
    };
    let (record, report) = match solved {
        Some(done) => done,
        None => {
            let record = rtn_record_with_modes(
                layer as u32,
                expert as u32,
                &weights,
                ctx.config.bits,
                ctx.config.nl,
                ctx.config.down_bits,
                ctx.config.down_nl,
            )?;
            let report = ExpertReport {
                status: RecordStatus::RtnFallback,
                reason: fallback_reason,
                alpha: 0.0,
                group_alphas: None,
                awq_objective: Vec::new(),
                gate_up_refit_rounds: 0,
                down_refit_rounds: 0,
                train: None,
                test: None,
            };
            (record, report)
        }
    };
    let bytes = record.encode();
    let sha256 = sha256_hex(&bytes);
    let dir = ctx.out_dir.join(record_dir_name(layer));
    let file = record_file_name(expert);
    write_atomic(&dir.join(&file), &bytes)?;
    let summary = json!({
        "expert": expert,
        "status": report.status.as_str(),
        "reason": report.reason,
        "file": file,
        "sha256": sha256,
        "alpha": report.alpha,
        "group_alphas": report.group_alphas,
        "awq_objective": report.awq_objective.iter().map(|(a, l)| json!([a, l])).collect::<Vec<_>>(),
        "gate_up_refit_rounds": report.gate_up_refit_rounds,
        "down_refit_rounds": report.down_refit_rounds,
        "count_train": ctx.train_count[expert],
        "count_test": ctx.test_count[expert],
        "count_even": ctx.count_even[expert],
        "count_odd": ctx.count_odd[expert],
        "train": objective_json(&report.train),
        "test": objective_json(&report.test),
        "seconds": started.elapsed().as_secs_f64(),
    });
    let sidecar = serde_json::to_vec_pretty(&summary).map_err(|e| e.to_string())?;
    write_atomic(&dir.join(format!("E{expert:03}.json")), &sidecar)?;
    Ok(summary)
}

fn run_solve(args: &SolveArgs) -> Result<String, String> {
    if args.workers == 0 {
        return Err("--workers must be at least 1".to_string());
    }
    if !matches!(args.bits, 2 | 3 | 4 | 5 | 6) {
        return Err(format!(
            "--bits must be 2, 3, 4, 5, or 6, got {}",
            args.bits
        ));
    }
    if args.nl && !matches!(args.bits, 2 | 3 | 4) {
        return Err(format!(
            "--nl requires --bits 2, 3, or 4, got bits={}",
            args.bits
        ));
    }
    let down_bits = args.down_bits.unwrap_or(args.bits);
    if !matches!(down_bits, 2 | 3 | 4 | 5 | 6) {
        return Err(format!(
            "--down-bits must be 2, 3, 4, 5, or 6, got {down_bits}"
        ));
    }
    let down_nl = if args.down_bits.is_some() {
        args.down_nl
    } else {
        args.nl || args.down_nl
    };
    if down_nl && !matches!(down_bits, 2 | 3 | 4) {
        return Err(format!(
            "--down-nl requires --down-bits 2, 3, or 4, got down_bits={down_bits}"
        ));
    }
    if args.alphas.is_empty() || args.alphas.iter().any(|a| !a.is_finite() || *a < 0.0) {
        return Err("--alphas must be non-negative finite numbers".to_string());
    }
    // Every worker is single-threaded; faer's Cholesky follows the global setting.
    faer::set_global_parallelism(Par::Seq);
    let layer = args.layer;
    let train = open_capture(&args.capture, layer)?;
    if let Some(reuse_dir) = args.reuse_gate_up.as_deref() {
        let same_dir = match (fs::canonicalize(&args.out), fs::canonicalize(reuse_dir)) {
            (Ok(a), Ok(b)) => a == b,
            _ => args.out == reuse_dir,
        };
        if same_dir {
            return Err(format!(
                "--out ({}) must not be the same directory as --reuse-gate-up ({})",
                args.out.display(),
                reuse_dir.display()
            ));
        }
        validate_reuse_layer_receipt(
            reuse_dir,
            layer,
            &train.json_sha256,
            args.bits,
            args.nl,
            args.awq_groups,
        )?;
    }
    let test = args
        .test_capture
        .as_deref()
        .map(|dir| open_capture(dir, layer))
        .transpose()?;
    let geometry = &train.json["geometry"];
    let (hidden, inter, experts) = (
        geometry["hidden"]
            .as_u64()
            .ok_or("capture geometry has no `hidden`")? as usize,
        geometry["moe_intermediate"]
            .as_u64()
            .ok_or("capture geometry has no `moe_intermediate`")? as usize,
        geometry["experts"]
            .as_u64()
            .ok_or("capture geometry has no `experts`")? as usize,
    );
    if let Some(test) = &test {
        if test.json["geometry"] != train.json["geometry"] {
            return Err("train and test captures disagree on geometry".to_string());
        }
        if train.json["split"] != "even" || test.json["split"] != "odd" {
            return Err(format!(
                "--test-capture needs a train capture with split `even` and a test capture \
                 with split `odd`, got `{}` and `{}`; a shared window would leak into the \
                 held-out objective",
                train.json["split"], test.json["split"]
            ));
        }
        if train.json["window_tokens"] != test.json["window_tokens"] {
            return Err("train and test captures use different window sizes".to_string());
        }
    }
    let train_count = counts(&train.json, "count")?;
    let test_count = match &test {
        Some(test) => counts(&test.json, "count")?,
        None => vec![0; experts],
    };
    // A parity-split capture skips the other parity's windows (`parity_counts_complete:
    // false`), so its `count_odd` reads 0. Take each parity from the run that accumulated it:
    // even from the train capture, odd from the held-out capture.
    let parity_complete = train.json["parity_counts_complete"].as_bool() != Some(false);
    let count_even = counts(&train.json, "count_even")?;
    let count_odd = match (&test, parity_complete) {
        (_, true) => counts(&train.json, "count_odd")?,
        (Some(test), false) => counts(&test.json, "count_odd")?,
        (None, false) => {
            return Err(
                "the train capture skipped its odd windows (parity_counts_complete: \
                        false); pass the odd-split capture with --test-capture so the odd \
                        parity count is known"
                    .to_string(),
            )
        }
    };
    for (name, values) in [
        ("count", &train_count),
        ("test count", &test_count),
        ("count_even", &count_even),
        ("count_odd", &count_odd),
    ] {
        if values.len() != experts {
            return Err(format!(
                "{name} has {} entries for {experts} experts",
                values.len()
            ));
        }
    }
    let weights = ModelWeights::open(&args.model, layer)?;
    let selected = match &args.experts {
        Some(list) => parse_expert_list(list, experts)?,
        None => (0..experts).collect(),
    };

    let layer_dir = args.out.join(record_dir_name(layer));
    let receipt_path = args.out.join(receipt_file_name(layer));
    if receipt_path.exists() && !args.force {
        return Err(format!(
            "{} exists; pass --force to re-solve the layer",
            receipt_path.display()
        ));
    }
    if args.force && layer_dir.exists() {
        fs::remove_dir_all(&layer_dir)
            .map_err(|e| format!("clear {}: {e}", layer_dir.display()))?;
    }
    if args.force && receipt_path.exists() {
        fs::remove_file(&receipt_path)
            .map_err(|e| format!("remove {}: {e}", receipt_path.display()))?;
    }
    fs::create_dir_all(&layer_dir).map_err(|e| format!("create {}: {e}", layer_dir.display()))?;

    let ctx = LayerContext {
        layer,
        experts,
        hidden,
        inter,
        min_tokens: args.min_tokens,
        config: SolverConfig {
            alphas: args.alphas.clone(),
            awq_groups: args.awq_groups,
            bits: args.bits,
            nl: args.nl,
            down_bits,
            down_nl,
        },
        train,
        test,
        train_count,
        test_count,
        count_even,
        count_odd,
        weights,
        out_dir: &args.out,
        reuse_gate_up: args.reuse_gate_up.as_deref(),
    };
    let expected_gu_codec =
        crate::qwen4_expert_codes::MatrixCodec::from_bits_mode(args.bits, args.nl)?;
    let expected_dn_codec =
        crate::qwen4_expert_codes::MatrixCodec::from_bits_mode(down_bits, down_nl)?;
    let mut pending = Vec::new();
    for &e in &selected {
        let rec_path = layer_dir.join(record_file_name(e));
        let json_path = layer_dir.join(format!("E{e:03}.json"));
        if rec_path.is_file() && json_path.is_file() {
            check_existing_record_codecs(&rec_path, expected_gu_codec, expected_dn_codec)?;
        } else {
            pending.push(e);
        }
    }
    eprintln!(
        "qwen4-gptq3: layer {layer}: {} of {} selected experts to solve with {} workers",
        pending.len(),
        selected.len(),
        args.workers
    );
    let started = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers)
        .build()
        .map_err(|e| format!("build worker pool: {e}"))?;
    let done = std::sync::atomic::AtomicUsize::new(0);
    let total = pending.len();
    let results: Vec<Result<Value, String>> = pool.install(|| {
        pending
            .par_iter()
            .map(|&expert| {
                let result = process_expert(&ctx, expert);
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if let Ok(summary) = &result {
                    eprintln!(
                        "qwen4-gptq3: layer {layer} expert {expert} {} alpha {} ({n}/{total}, {:.1}s, elapsed {:.0}s)",
                        summary["status"].as_str().unwrap_or("?"),
                        summary["alpha"],
                        summary["seconds"].as_f64().unwrap_or(0.0),
                        started.elapsed().as_secs_f64()
                    );
                }
                result
            })
            .collect()
    });
    for result in &results {
        if let Err(error) = result {
            return Err(error.clone());
        }
    }

    // The receipt is written once every expert of the layer has a record.
    let mut records = Vec::with_capacity(experts);
    for expert in 0..experts {
        let path = layer_dir.join(format!("E{expert:03}.json"));
        match fs::read(&path) {
            Ok(bytes) => {
                check_existing_record_codecs(
                    &layer_dir.join(record_file_name(expert)),
                    expected_gu_codec,
                    expected_dn_codec,
                )?;
                records.push(
                    serde_json::from_slice::<Value>(&bytes)
                        .map_err(|e| format!("parse {}: {e}", path.display()))?,
                );
            }
            Err(_) => {
                return Ok(format!(
                    "layer {layer}: {} of {experts} experts have records; receipt not written",
                    records.len()
                ));
            }
        }
    }
    let mut measured = 0usize;
    let mut fallback = 0usize;
    let mut sums = [[0.0f64; 4]; 2]; // [train, test] x [gate rtn, gate final, down rtn, down final]
    let mut alphas: Vec<f64> = Vec::new();
    let mut seconds = 0.0f64;
    for record in &records {
        seconds += record["seconds"].as_f64().unwrap_or(0.0);
        if record["status"] == "measured" {
            measured += 1;
            alphas.push(record["alpha"].as_f64().unwrap_or(0.0));
            for (slot, split) in ["train", "test"].iter().enumerate() {
                if record[split].is_null() {
                    continue;
                }
                for (offset, (matrix, key)) in [
                    ("gate_up", "rtn"),
                    ("gate_up", "final"),
                    ("down", "rtn"),
                    ("down", "final"),
                ]
                .iter()
                .enumerate()
                {
                    sums[slot][offset] += record[split][matrix][key].as_f64().unwrap_or(0.0);
                }
            }
        } else {
            fallback += 1;
        }
    }
    alphas.sort_by(f64::total_cmp);
    let pooled = |slot: usize| {
        let s = &sums[slot];
        if s[0] == 0.0 && s[2] == 0.0 {
            return Value::Null;
        }
        json!({
            "gate_up_ratio": s[1] / s[0], "down_ratio": s[3] / s[2],
            "gate_up_rtn": s[0], "gate_up_final": s[1], "down_rtn": s[2], "down_final": s[3],
        })
    };
    let train_run = &ctx.train;
    let (gu_format, down_format, grid_desc, qxc1_version) =
        receipt_format_and_grid(args.bits, args.nl, down_bits, down_nl)?;
    let awq_score = if args.reuse_gate_up.is_some() {
        "reused alpha and gate_up from --reuse-gate-up"
    } else if down_bits != args.bits || down_nl != args.nl {
        "asymmetric combined gate_up + down unfolded objective"
    } else {
        "train down quadratic form"
    };
    let awq_desc = if args.reuse_gate_up.is_some() {
        "reused alpha and gate_up from --reuse-gate-up; sd rebuilt from stored f32 alpha for down"
    } else if down_bits != args.bits {
        "fold into up rows and down columns, alpha searched on the combined gate_up + down unfolded objective"
    } else {
        "fold into up rows and down columns, alpha searched on the train down quadratic form"
    };
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "calibration": CALIBRATION,
        "layer": layer,
        "experts": experts,
        "bits": args.bits,
        "nl": args.nl,
        "down_bits": down_bits,
        "down_nl": down_nl,
        "qxc1_version": qxc1_version,
        "gate_up": {"rows": 2 * inter, "k": hidden, "format": gu_format, "rotation": GATE_UP_ROTATION},
        "down": {"rows": hidden, "k": inter, "format": down_format, "rotation": DOWN_ROTATION},
        "grid": grid_desc,
        "method": {
            "bits": args.bits,
            "nl": args.nl,
            "down_bits": down_bits,
            "down_nl": down_nl,
            "reuse_gate_up": args.reuse_gate_up.is_some(),
            "awq": awq_desc,
            "awq_score": awq_score,
            "gptq": {"damping": DAMP_FRACTION, "order": "descending diagonal", "block": GPTQ_BLOCK},
            "scale_refit_rounds_max": MAX_REFIT_ROUNDS,
            "alphas": args.alphas,
            "awq_groups": args.awq_groups,
            "min_tokens_per_half": args.min_tokens,
            "objective": "tr((Wq-W) H (Wq-W)^T) / routed tokens, unfolded weight domain",
        },
        "capture": {
            "train_receipt_sha256": train_run.json_sha256,
            "test_receipt_sha256": ctx.test.as_ref().map(|t| t.json_sha256.clone()),
            "train_split": train_run.json["split"],
            "run": train_run.json["run"],
        },
        "summary": {
            "measured": measured,
            "rtn_fallback": fallback,
            "alpha_median": alphas.get(alphas.len() / 2),
            "train": pooled(0),
            "test": pooled(1),
            "expert_seconds_total": seconds,
            "peak_rss_kib_last_run": peak_rss_kib(),
        },
        "records": records,
    });
    write_atomic(
        &receipt_path,
        (serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n").as_bytes(),
    )?;
    Ok(format!(
        "layer {layer}: {measured} measured, {fallback} rtn_fallback; receipt {}",
        receipt_path.display()
    ))
}

fn receipt_format_and_grid(
    gu_bits: u8,
    gu_nl: bool,
    down_bits: u8,
    down_nl: bool,
) -> Result<(&'static str, &'static str, String, u32), String> {
    let gu_codec = crate::qwen4_expert_codes::MatrixCodec::from_bits_mode(gu_bits, gu_nl)?;
    let dn_codec = crate::qwen4_expert_codes::MatrixCodec::from_bits_mode(down_bits, down_nl)?;
    let (gu_fmt, gu_zp) = match gu_codec {
        crate::qwen4_expert_codes::MatrixCodec::W2 => ("W2G256", "2-bit symmetric planar"),
        crate::qwen4_expert_codes::MatrixCodec::W3 => ("W3G256", "3-bit symmetric planar"),
        crate::qwen4_expert_codes::MatrixCodec::Mq4 => ("MQ4G256V2", "z = f16(-8 s)"),
        crate::qwen4_expert_codes::MatrixCodec::W5 => ("W5G256", "z = f16(-16 s)"),
        crate::qwen4_expert_codes::MatrixCodec::W6 => ("W6G256", "z = f16(-32 s)"),
        crate::qwen4_expert_codes::MatrixCodec::Nl2 => ("NL2G256", "2.375-bit NL2 G=16 planar"),
        crate::qwen4_expert_codes::MatrixCodec::Nl3 => ("NL3G256", "3.375-bit NL3 G=16 planar"),
        crate::qwen4_expert_codes::MatrixCodec::Nl4 => ("NL4G256", "4.375-bit NL4 G=16 planar"),
    };
    let (dn_fmt, dn_zp) = match dn_codec {
        crate::qwen4_expert_codes::MatrixCodec::W2 => ("W2G128", "2-bit symmetric planar"),
        crate::qwen4_expert_codes::MatrixCodec::W3 => ("W3G128", "3-bit symmetric planar"),
        crate::qwen4_expert_codes::MatrixCodec::Mq4 => ("MQ4G128V2", "z = f16(-8 s)"),
        crate::qwen4_expert_codes::MatrixCodec::W5 => ("W5G128", "z = f16(-16 s)"),
        crate::qwen4_expert_codes::MatrixCodec::W6 => ("W6G128", "z = f16(-32 s)"),
        crate::qwen4_expert_codes::MatrixCodec::Nl2 => ("NL2G128", "2.375-bit NL2 G=16 planar"),
        crate::qwen4_expert_codes::MatrixCodec::Nl3 => ("NL3G128", "3.375-bit NL3 G=16 planar"),
        crate::qwen4_expert_codes::MatrixCodec::Nl4 => ("NL4G128", "4.375-bit NL4 G=16 planar"),
    };
    let (grid, qxc1_version) = if gu_codec == dn_codec {
        let ver = match gu_codec {
            crate::qwen4_expert_codes::MatrixCodec::Mq4 => {
                crate::qwen4_expert_codes::RECORD_VERSION
            }
            crate::qwen4_expert_codes::MatrixCodec::W6 => {
                crate::qwen4_expert_codes::RECORD_VERSION_W6
            }
            crate::qwen4_expert_codes::MatrixCodec::W5 => {
                crate::qwen4_expert_codes::RECORD_VERSION_W5
            }
            crate::qwen4_expert_codes::MatrixCodec::W3
            | crate::qwen4_expert_codes::MatrixCodec::W2
            | crate::qwen4_expert_codes::MatrixCodec::Nl2
            | crate::qwen4_expert_codes::MatrixCodec::Nl3
            | crate::qwen4_expert_codes::MatrixCodec::Nl4 => {
                crate::qwen4_expert_codes::RECORD_VERSION_MIXED
            }
        };
        (format!("symmetric, {gu_zp}"), ver)
    } else {
        (
            format!("symmetric, gate_up {gu_zp}, down {dn_zp}"),
            crate::qwen4_expert_codes::RECORD_VERSION_MIXED,
        )
    };
    Ok((gu_fmt, dn_fmt, grid, qxc1_version))
}

/// Validate that `--reuse-gate-up` is safe to reuse for `layer`:
/// - refuses if `--awq-groups` is requested now or was used in the prior receipt (per-group `sd`
///   is not stored in QXC1 records, so rebuilding global `sd` would corrupt the up/down fold);
/// - verifies the prior receipt's `capture.train_receipt_sha256` matches the current `--capture`;
/// - verifies the prior receipt's `gate_up` codec matches `--bits`.
fn validate_reuse_layer_receipt(
    reuse_dir: &Path,
    layer: usize,
    train_receipt_sha256: &str,
    expected_gu_bits: u8,
    expected_gu_nl: bool,
    current_awq_groups: bool,
) -> Result<(), String> {
    if current_awq_groups {
        return Err(
            "--reuse-gate-up cannot be combined with --awq-groups because per-group AWQ scales \
             are not stored in QXC1 records"
                .to_string(),
        );
    }
    let receipt_path = reuse_dir.join(receipt_file_name(layer));
    let bytes = fs::read(&receipt_path).map_err(|e| {
        format!(
            "--reuse-gate-up requires prior layer receipt {}: {e}",
            receipt_path.display()
        )
    })?;
    let prior: Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("parse {}: {e}", receipt_path.display()))?;
    if prior["method"]["awq_groups"].as_bool() == Some(true)
        || prior["records"]
            .as_array()
            .is_some_and(|recs| recs.iter().any(|r| !r["group_alphas"].is_null()))
    {
        return Err(format!(
            "--reuse-gate-up refused: {} was solved with --awq-groups, whose refined per-group \
             AWQ scales cannot be reconstructed from global alpha",
            receipt_path.display()
        ));
    }
    let prior_sha = prior["capture"]["train_receipt_sha256"]
        .as_str()
        .ok_or_else(|| {
            format!(
                "--reuse-gate-up refused: {} is missing capture.train_receipt_sha256",
                receipt_path.display()
            )
        })?;
    if prior_sha != train_receipt_sha256 {
        return Err(format!(
            "--reuse-gate-up refused: {} was solved against train capture {prior_sha}, \
             but current --capture has {train_receipt_sha256}",
            receipt_path.display()
        ));
    }
    let (expected_gu_fmt, _, _, _) = receipt_format_and_grid(
        expected_gu_bits,
        expected_gu_nl,
        expected_gu_bits,
        expected_gu_nl,
    )?;
    if let Some(prior_gu_bits) = prior["bits"]
        .as_u64()
        .or_else(|| prior["method"]["bits"].as_u64())
    {
        if prior_gu_bits != u64::from(expected_gu_bits) {
            return Err(format!(
                "--reuse-gate-up refused: {} has gate_up bits={prior_gu_bits}, expected --bits \
                 {expected_gu_bits}",
                receipt_path.display()
            ));
        }
    }
    if let Some(prior_gu_fmt) = prior["gate_up"]["format"].as_str() {
        if prior_gu_fmt != expected_gu_fmt {
            return Err(format!(
                "--reuse-gate-up refused: {} has gate_up format `{prior_gu_fmt}`, expected \
                 `{expected_gu_fmt}`",
                receipt_path.display()
            ));
        }
    }
    Ok(())
}

/// Refuse resuming a layer solve when an already-written `.qxc` record in the output directory
/// was solved with a different `(gate_up, down)` codec (legacy `QXC1` v1 is `(Mq4, Mq4)`).
fn check_existing_record_codecs(
    path: &Path,
    expected_gu: crate::qwen4_expert_codes::MatrixCodec,
    expected_dn: crate::qwen4_expert_codes::MatrixCodec,
) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let (found_gu, found_dn) = ExpertRecord::peek_matrix_codecs(&bytes)
        .map_err(|e| format!("inspect {}: {e}", path.display()))?;
    if (found_gu, found_dn) != (expected_gu, expected_dn) {
        return Err(format!(
            "{} is a ({}, {}) QXC1 record, cannot resume with ({}, {}) \
             (use a fresh --out or pass --force)",
            path.display(),
            found_gu.name(),
            found_dn.name(),
            expected_gu.name(),
            expected_dn.name()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
