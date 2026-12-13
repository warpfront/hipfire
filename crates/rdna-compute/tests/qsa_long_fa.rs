// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Oracle and lab timing for the standalone selected-set FP8 FlashAttention (`qsa_long_fa_gfx1201`,
//! `rdna_compute::qsa_long_fa::attend_long`), Qwen4 35B-A3B geometry: 16 query / 2 KV heads of 256, RDNA E4M3
//! state of 516-byte token rows, compress 4, budget 512 blocks, selected capacity 2051.
//!
//! Rows (design section 5 / verdict section 7, slice F1):
//!   3. Attention on a frozen selection: the candidate against an independent f64 dequant/dot/softmax/gate over the
//!      same ids (screening limits 0.08 / 0.05 / 0.09), next to the incumbent gathered PM route on the same ids.
//!   4. Physical visits: the kernel's own visit list against an independent enumeration of each row's id set, no
//!      future, invalid or duplicate token; the output bytes do not change when ids are permuted inside a row, when
//!      future / invalid ids are injected, or when the row is replayed.
//!   N. Negative controls: planted mutants must fail their named assertion.
//! Slice F2 (`pair_*` tests, `attend_long_pair`): the paired union engine. Union lists against an independent
//! enumeration; the even row of every pair byte-identical to the single-row engine and independent of its partner
//! (other ids, empty, absent) and of later rows; the odd row against the f64 reference and within a documented bound
//! of the single-row engine; byte identity under permutation of the id groups; planted kernel mutants (a statement
//! of the embedded source changed, compiled under fresh symbols) that must fail a named assertion.
//! Real captures (`#[ignore]`, `QSA_LONG_FIXTURES=<dir of qwen4_qsa_ctx QSA_LONG_FIXTURE=1 captures>`): the same
//! checks on frozen per-layer operands and the lab timing against the single-row engine and the incumbent.
//!
//!   cargo test -p rdna-compute --release --features lab --test qsa_long_fa -- --nocapture
//!   QSA_LONG_FIXTURES=<dir> cargo test -p rdna-compute --release --features lab --test qsa_long_fa -- --ignored --nocapture real_

#![cfg(feature = "lab")]

use hip_bridge::KernargBlob;
use rdna_compute::qsa_long_fa::{
    attend_long, attend_long_pair, attend_long_pair_visits_lab, attend_long_visits_lab,
    qsa_long_fa_lds_bytes, qsa_long_fa_pair_lds_bytes, qsa_long_fa_pair_vis_words,
    qsa_long_fa_vis_words, qsa_long_pair_decline,
};
use rdna_compute::tensor_ops::{
    indexed_attention_gathered_batch, reserve_qsa_gathered_wmma_scratch,
    IndexedAttentionAttentionBatch, QsaKvFormat,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest, Sha256};

const C: usize = 4;
const K: usize = 512;
const CAP: usize = K * C + C - 1; // 2051
const AH: usize = 16;
const KVH: usize = 2;
const HD: usize = 256;
const KV_ROW: usize = KVH * (HD + 2); // 516

const MAX_ABS_OVER_MAX_REF: f64 = 0.08;
const RMS_OVER_REF_RMS: f64 = 0.05;
const WORST_ROW_RMS_REL: f64 = 0.09;
const ABS_FLOOR: f64 = 1e-6;

// ---------------------------------------------------------------------------------------------
// plain helpers

fn gpu_for_gate() -> Gpu {
    let gpu = Gpu::init().expect("QSA long FA qualification requires a working GPU");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "gfx1201 only (got {})",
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
fn bytes_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}
fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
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

#[derive(Debug, Clone)]
struct Fail {
    name: &'static str,
    detail: String,
}
type Check = Result<(), Fail>;
fn fail<T>(name: &'static str, detail: String) -> Result<T, Fail> {
    Err(Fail { name, detail })
}

/// A planted mutation must fail `want`; any other outcome is an error of the harness.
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
// layer fixtures and the f64 reference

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
            if (code >> 3) & 0xf > 11 {
                code = (code & 0x87) | (((code >> 3) & 0x7) + 4) << 3;
            }
            *c = code;
        }
        for h in 0..KVH {
            let exp = 10 + (rng.next() % 5) as u16;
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
        // query half at 0.15x: scores of O(1..5), the softmax the real captures have (a peaked random-code softmax
        // amplifies the E4M3 query quantisation far beyond anything a captured layer shows)
        *x = if (i / HD) % 2 == 1 { v * 1.5 } else { v * 0.15 };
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
    Stride512,
    SwapScales,
    Fnuz,
    HalfSwap,
    HeadSwap,
}

/// Round an F32 to the nearest F16 (ties to even) and back.
fn f16_round(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    if x.abs() < 6.103515625e-5 {
        return (x / 5.960464477539063e-8).round_ties_even() * 5.960464477539063e-8;
    }
    let b = x.to_bits();
    let lsb = (b >> 13) & 1;
    f32::from_bits((b.wrapping_add(0x0fff + lsb)) & !0x1fff)
}

/// E4M3 (OCP) RNE of `x`, saturating at 448: nearest of the 126 finite magnitudes, ties to the even code.
fn e4m3_quant(x: f32) -> f32 {
    let a = x.abs().min(448.0);
    let mut best = (f32::INFINITY, 0u8);
    for code in 0u8..0x7f {
        let d = (e4m3(code) - a).abs();
        if d < best.0 || (d == best.0 && code & 1 == 0) {
            best = (d, code);
        }
    }
    let v = e4m3(best.1);
    if x < 0.0 {
        -v
    } else {
        v
    }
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

/// f64 attention of one row for all 16 heads over the SET of valid ids `< v`.
fn cpu_attention_row(
    l: &Layer,
    row: usize,
    ids: &[i32],
    v: usize,
    m: DecodeMut,
    qq: bool,
) -> Vec<f64> {
    let stride = if m == DecodeMut::Stride512 {
        512
    } else {
        KV_ROW
    };
    let mut set: Vec<usize> = ids
        .iter()
        .filter(|&&t| t >= 0 && (t as usize) < v)
        .map(|&t| t as usize)
        .collect();
    set.sort_unstable();
    set.dedup();
    let toks = set;
    let group = AH / KVH;
    let mut kd = vec![0f32; HD];
    let mut out = vec![0f64; AH * HD];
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
            if qq {
                for x in kd.iter_mut() {
                    *x = f16_round(*x);
                }
            }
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
        let qe: Vec<f32> = if qq {
            let a = q.iter().fold(0f32, |m, x| m.max(x.abs()));
            let scale = if a == 0.0 { 1.0 } else { a / 448.0 };
            q.iter().map(|x| e4m3_quant(x / scale) * scale).collect()
        } else {
            q.to_vec()
        };
        let mut sc = vec![0f64; toks.len()];
        for i in 0..toks.len() {
            let k = &kcache[kvh][i * HD..(i + 1) * HD];
            sc[i] = qe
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

/// The candidate against the f64 evaluation of its own arithmetic (E4M3 Q, F16 V): only accumulation order, F16 P and
/// exp differ, so the agreement is tight and any visit / address / decode fault shows.
fn check_arith(got: &[f32], refs_q: &[(usize, Vec<f64>)]) -> Check {
    let m = compare_attention(got, refs_q)?;
    if m.rms_rel > 3e-3 || m.max_abs > 0.02 * m.max_ref.max(ABS_FLOOR) {
        return fail(
            "attn.arith",
            format!(
                "rms_rel {:.5} max_abs {:.3e} max|ref| {:.3e}",
                m.rms_rel, m.max_abs, m.max_ref
            ),
        );
    }
    Ok(())
}

fn attention_refs(
    l: &Layer,
    p: usize,
    sel: &[i32],
    rows: &[usize],
    m: DecodeMut,
) -> Vec<(usize, Vec<f64>)> {
    attention_refs_q(l, p, sel, rows, m, false)
}

fn attention_refs_q(
    l: &Layer,
    p: usize,
    sel: &[i32],
    rows: &[usize],
    m: DecodeMut,
    qq: bool,
) -> Vec<(usize, Vec<f64>)> {
    par_rows(rows.len(), |i| {
        let r = rows[i];
        (
            r,
            cpu_attention_row(l, r, &sel[r * CAP..(r + 1) * CAP], p + r + 1, m, qq),
        )
    })
}

fn sample_rows(r: usize, want: usize) -> Vec<usize> {
    if r <= want {
        return (0..r).collect();
    }
    let mut v: Vec<usize> = (0..want).map(|i| i * (r - 1) / (want - 1)).collect();
    v.dedup();
    v
}

// ---------------------------------------------------------------------------------------------
// synthetic selector-ABI lists: first min(K, b) blocks by a random score, expanded, tail, -1 fill

fn visible(p: usize, row: usize) -> usize {
    p + row + 1
}

/// `[rows, CAP]` ordered ids of the selector ABI (winners in rank order, blocks expanded, unscored tail, -1 fill).
fn synthetic_lists(p: usize, rows: usize, seed: u64, local: bool) -> Vec<i32> {
    let mut rng = Lcg(seed);
    let mut out = vec![-1i32; rows * CAP];
    for r in 0..rows {
        let v = visible(p, r);
        let b = v / C;
        let h = K.min(b);
        let mut chosen: Vec<usize> = Vec::with_capacity(h);
        if h == b {
            chosen = (0..b).collect();
            // permuted rank order
            for i in (1..chosen.len()).rev() {
                let j = rng.next() as usize % (i + 1);
                chosen.swap(i, j);
            }
        } else {
            let mut seen = std::collections::HashSet::new();
            while chosen.len() < h {
                let x = if local && rng.next() % 2 == 0 {
                    // neighbouring rows share a lot: draw near the previous row's region
                    ((r * 7919) % b + (rng.next() as usize % 600)) % b
                } else {
                    rng.next() as usize % b
                };
                if seen.insert(x) {
                    chosen.push(x);
                }
            }
        }
        let row = &mut out[r * CAP..(r + 1) * CAP];
        let mut n = 0;
        for &w in &chosen {
            for o in 0..C {
                if n < CAP {
                    row[n] = (w * C + o) as i32;
                }
                n += 1;
            }
        }
        for t in b * C..v {
            if n < CAP {
                row[n] = t as i32;
            }
            n += 1;
        }
    }
    out
}

fn permute_rows(ids: &mut [i32], rows: usize, seed: u64) {
    let mut rng = Lcg(seed);
    for r in 0..rows {
        let row = &mut ids[r * CAP..(r + 1) * CAP];
        let live = row.iter().position(|&t| t < 0).unwrap_or(CAP);
        for i in (1..live).rev() {
            let j = rng.next() as usize % (i + 1);
            row.swap(i, j);
        }
    }
}

/// Independent enumeration of a row's visit list: ascending `(block << 4) | mask`.
fn cpu_visits(row: &[i32], v: usize, full_capacity: usize) -> Vec<u32> {
    let lim = v.min(full_capacity);
    let mut blocks: std::collections::BTreeMap<usize, u32> = std::collections::BTreeMap::new();
    for &t in row {
        if t >= 0 && (t as usize) < lim {
            *blocks.entry(t as usize / 4).or_insert(0) |= 1 << (t as usize % 4);
        }
    }
    blocks
        .into_iter()
        .map(|(b, m)| ((b as u32) << 4) | m)
        .collect()
}

fn row_len(v: usize, cap: usize) -> usize {
    (K.min(v / C) * C + v - (v / C) * C).min(cap)
}

// ---------------------------------------------------------------------------------------------
// GPU side

struct AttnGpu {
    qgate: GpuTensor,
    keys: GpuTensor,
    values: GpuTensor,
    full_capacity: usize,
}
impl AttnGpu {
    fn new(gpu: &mut Gpu, l: &Layer, full_capacity: usize) -> Self {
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

/// `attend_long`, or (lab iteration without a Rust rebuild) the kernel source in `QLF_SRC` with `QLF_DEFINES`
/// (a `;`-separated list of macro names / `NAME=VALUE`) prepended, launched with the same ABI and grid.
fn launch_new(gpu: &mut Gpu, b: &IndexedAttentionAttentionBatch<'_>) {
    let Ok(path) = std::env::var("QLF_SRC") else {
        attend_long(gpu, b).expect("attend_long");
        return;
    };
    let mut src = String::new();
    for d in std::env::var("QLF_DEFINES")
        .unwrap_or_default()
        .split(';')
        .filter(|d| !d.is_empty())
    {
        src.push_str(&format!("#define {}\n", d.replacen('=', " ", 1)));
    }
    src.push_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")));
    let module = format!("qlf_var_{}", &digest(src.as_bytes())[..16]);
    gpu.ensure_kernel_public(&module, &src, "qsa_long_fa_gfx1201")
        .expect("variant compile");
    let lds = qsa_long_fa_lds_bytes(b.position_start + b.rows, b.capacity).expect("lds") as u32;
    let mut args = KernargBlob::new();
    args.push_ptr(b.q_with_gate.buf.as_ptr());
    args.push_ptr(b.full_keys.buf.as_ptr());
    args.push_ptr(b.full_values.buf.as_ptr());
    args.push_ptr(b.selected.buf.as_ptr());
    args.push_ptr(b.output.buf.as_ptr());
    args.push_i32(b.rows as i32);
    args.push_i32(b.position_start as i32);
    args.push_i32(b.full_capacity as i32);
    args.push_i32(b.capacity as i32);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        "qsa_long_fa_gfx1201",
        [b.rows as u32, KVH as u32, 1],
        [128, 1, 1],
        lds,
        args.as_mut_slice(),
        rdna_compute::ReplayLaunchBindings::NONE,
    )
    .expect("variant launch");
}

fn run_long(gpu: &mut Gpu, ag: &AttnGpu, ids: &[i32], rows: usize, p: usize) -> Vec<f32> {
    let selected = upload_raw(gpu, &i32_bytes(&ids[..rows * CAP]));
    let out = gpu.zeros(&[rows * AH * HD], DType::F32).expect("out");
    let b = ag.batch(&selected, &out, rows, p);
    launch_new(gpu, &b);
    gpu.hip.device_synchronize().expect("sync");
    let got = gpu.download_f32(&out).expect("download");
    gpu.free_tensor(out).unwrap();
    gpu.free_tensor(selected).unwrap();
    got
}

fn run_incumbent(gpu: &mut Gpu, ag: &AttnGpu, ids: &[i32], rows: usize, p: usize) -> Vec<f32> {
    reserve_qsa_gathered_wmma_scratch(gpu, QsaKvFormat::Fp8, KVH, ag.full_capacity)
        .expect("gather scratch");
    let selected = upload_raw(gpu, &i32_bytes(&ids[..rows * CAP]));
    let out = gpu.zeros(&[rows * AH * HD], DType::F32).expect("out");
    let b = ag.batch(&selected, &out, rows, p);
    indexed_attention_gathered_batch(gpu, &b, true).expect("gathered pm");
    gpu.hip.device_synchronize().expect("sync");
    let got = gpu.download_f32(&out).expect("download");
    gpu.free_tensor(out).unwrap();
    gpu.free_tensor(selected).unwrap();
    got
}

fn gpu_visits(
    gpu: &mut Gpu,
    ag: &AttnGpu,
    ids: &[i32],
    rows: usize,
    p: usize,
) -> (Vec<u32>, Vec<i32>) {
    let vw = qsa_long_fa_vis_words(CAP);
    let selected = upload_raw(gpu, &i32_bytes(&ids[..rows * CAP]));
    let out = gpu.zeros(&[rows * AH * HD], DType::F32).expect("out");
    let entries = upload_raw(gpu, &vec![0xa5u8; rows * vw * 4]);
    let counts = upload_raw(gpu, &vec![0xa5u8; rows * 4]);
    let b = ag.batch(&selected, &out, rows, p);
    attend_long_visits_lab(gpu, &b, &entries, &counts).expect("visits");
    gpu.hip.device_synchronize().expect("sync");
    let e = bytes_u32(&gpu.download_raw_bytes(&entries).expect("entries")[..rows * vw * 4]);
    let c = bytes_i32(&gpu.download_raw_bytes(&counts).expect("counts")[..rows * 4]);
    for t in [selected, out, entries, counts] {
        gpu.free_tensor(t).unwrap();
    }
    (e, c)
}

/// Visit lists against the independent enumeration of each row's id set; first offender by row / entry.
fn check_visits(
    ids: &[i32],
    p: usize,
    rows: usize,
    full_capacity: usize,
    e: &[u32],
    c: &[i32],
) -> Check {
    let vw = qsa_long_fa_vis_words(CAP);
    for r in 0..rows {
        let v = visible(p, r);
        let want = cpu_visits(&ids[r * CAP..(r + 1) * CAP], v, full_capacity);
        let n = c[r] as usize;
        if n != want.len() {
            return fail(
                "visit.count",
                format!("row {r}: {n} entries, expected {}", want.len()),
            );
        }
        let got = &e[r * vw..r * vw + vw];
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                return fail(
                    "visit.entry",
                    format!("row {r} entry {i}: {g:#x} expected {w:#x}"),
                );
            }
        }
        if let Some(i) = got.iter().skip(want.len()).position(|&x| x != 0) {
            return fail(
                "visit.tail",
                format!(
                    "row {r}: entry {} past the count is {:#x}",
                    want.len() + i,
                    got[want.len() + i]
                ),
            );
        }
        for w in want.windows(2) {
            if (w[0] >> 4) >= (w[1] >> 4) {
                return fail(
                    "visit.order",
                    format!("row {r}: blocks not strictly ascending"),
                );
            }
        }
        // no future / invalid token in any entry
        for &g in &want {
            let (blk, m) = ((g >> 4) as usize, g & 15);
            for j in 0..4 {
                if m >> j & 1 == 1 && (blk * 4 + j >= v || blk * 4 + j >= full_capacity) {
                    return fail(
                        "visit.future",
                        format!("row {r}: token {} >= visible {v}", blk * 4 + j),
                    );
                }
            }
        }
    }
    Ok(())
}

fn full_capacity_for(end: usize) -> usize {
    end + 8
}

// ---------------------------------------------------------------------------------------------
// tests

fn case(gpu: &mut Gpu, p: usize, r: usize, seed: u64, local: bool) {
    let end = p + r;
    let fc = full_capacity_for(end);
    let layer = random_layer(end, r, seed ^ 0xabc);
    let ag = AttnGpu::new(gpu, &layer, fc);
    let ids = synthetic_lists(p, r, seed, local);
    for row in 0..r {
        let v = visible(p, row);
        let live = ids[row * CAP..(row + 1) * CAP]
            .iter()
            .filter(|&&t| t >= 0)
            .count();
        assert_eq!(live, row_len(v, CAP), "synthetic row {row} length");
    }
    // row 4: visits
    let (e, c) = gpu_visits(gpu, &ag, &ids, r, p);
    check_visits(&ids, p, r, fc, &e, &c).unwrap_or_else(|f| panic!("P={p} R={r}: {f:?}"));
    // row 3: attention vs the f64 reference, next to the incumbent
    let rows = sample_rows(r, 24);
    let refs = attention_refs(&layer, p, &ids, &rows, DecodeMut::None);
    let out = run_long(gpu, &ag, &ids, r, p);
    let out2 = run_long(gpu, &ag, &ids, r, p);
    assert_eq!(
        digest(&f32_bytes(&out)),
        digest(&f32_bytes(&out2)),
        "P={p} R={r}: repeat digest"
    );
    // fault localisation: the candidate's own arithmetic (Q quantised to E4M3 per head, V rounded to F16) in f64
    let refs_q = attention_refs_q(&layer, p, &ids, &rows, DecodeMut::None, true);
    let mq = compare_attention(&out, &refs_q).unwrap();
    let mf = compare_attention(&out, &refs).unwrap();
    println!(
        "attention P={p} R={r}: vs candidate-arithmetic ref: max_abs {:.3e} max|ref| {:.3e} rms_rel {:.5} worst_row {:.5}; vs plain f64: max_abs {:.3e} rms_rel {:.5} worst_row {:.5}",
        mq.max_abs, mq.max_ref, mq.rms_rel, mq.worst_row_rel, mf.max_abs, mf.rms_rel, mf.worst_row_rel
    );
    check_arith(&out, &refs_q)
        .unwrap_or_else(|f| panic!("P={p} R={r}: candidate vs its own arithmetic: {f:?}"));
    let inc = run_incumbent(gpu, &ag, &ids, r, p);
    let mi = check_attention(&inc, &refs)
        .unwrap_or_else(|f| panic!("P={p} R={r}: incumbent vs f64: {f:?}"));
    println!(
        "attention P={p} R={r}: incumbent vs f64 max_abs {:.3e} rms_rel {:.4} worst_row {:.4} (the screening limits are enforced on the real captures: random-code synthetic softmaxes amplify the E4M3 Q law)",
        mi.max_abs, mi.rms_rel, mi.worst_row_rel
    );
    // order independence: permute ids inside every row; inject invalid / future ids into the fill band
    let mut perm = ids.clone();
    permute_rows(&mut perm, r, seed ^ 0x77);
    let out_perm = run_long(gpu, &ag, &perm, r, p);
    assert_eq!(
        digest(&f32_bytes(&out)),
        digest(&f32_bytes(&out_perm)),
        "P={p} R={r}: output bytes depend on id order inside a row"
    );
    let (e2, c2) = gpu_visits(gpu, &ag, &perm, r, p);
    check_visits(&perm, p, r, fc, &e2, &c2)
        .unwrap_or_else(|f| panic!("P={p} R={r} permuted: {f:?}"));
    assert_eq!(
        e, e2,
        "P={p} R={r}: visit lists differ between the ordered and the permuted ids"
    );
    // ids at/after the row length are never read: poison the fill band with in-range ids
    let mut dirty = ids.clone();
    for row in 0..r {
        let v = visible(p, row);
        let len = row_len(v, CAP);
        for s in len..CAP {
            dirty[row * CAP + s] = (s % (end.max(1))) as i32;
        }
    }
    let out_dirty = run_long(gpu, &ag, &dirty, r, p);
    assert_eq!(
        digest(&f32_bytes(&out)),
        digest(&f32_bytes(&out_dirty)),
        "P={p} R={r}: slots past L(v) were read"
    );
    // invalid ids inside the live range are rejected: replace the first id of some rows by -7 / v / full_capacity /
    // huge and compare against the reference over the remaining set
    let mut bad = ids.clone();
    for row in (0..r).step_by(3) {
        let v = visible(p, row);
        let len = row_len(v, CAP);
        if len < 8 {
            continue;
        }
        let base = row * CAP;
        let seq = [-7i32, v as i32, fc as i32, i32::MAX];
        for (k, bad_id) in seq.iter().enumerate() {
            bad[base + len - 1 - k] = *bad_id;
        }
    }
    let (e3, c3) = gpu_visits(gpu, &ag, &bad, r, p);
    check_visits(&bad, p, r, fc, &e3, &c3)
        .unwrap_or_else(|f| panic!("P={p} R={r} invalid ids: {f:?}"));
    let refs_bad = attention_refs_q(&layer, p, &bad, &rows, DecodeMut::None, true);
    let out_bad = run_long(gpu, &ag, &bad, r, p);
    check_arith(&out_bad, &refs_bad).unwrap_or_else(|f| panic!("P={p} R={r} invalid ids: {f:?}"));
    ag.free(gpu);
}

#[test]
fn visits_and_attention_on_synthetic_selector_lists() {
    let mut gpu = gpu_for_gate();
    for (p, r, seed, local) in [
        (0, 64, 1u64, false),
        (2040, 40, 2, false),
        (5001, 33, 3, true),
        (4097, 130, 4, true),
        (8189, 24, 5, false),
        (512, 640, 6, true),
        (16380, 70, 7, true),
    ] {
        case(&mut gpu, p, r, seed, local);
    }
}

#[test]
fn lds_footprint_is_inside_32_kib_for_18k_and_128k() {
    for end in [2051usize, 18432, 131072] {
        let b = qsa_long_fa_lds_bytes(end, CAP).expect("LDS bytes");
        println!("lds end={end}: {b} bytes");
        assert!(b <= 32 * 1024);
    }
}

#[test]
fn negative_controls_fail_their_named_assertions() {
    let mut gpu = gpu_for_gate();
    let (p, r) = (5001usize, 40usize);
    let end = p + r;
    let fc = full_capacity_for(end);
    let layer = random_layer(end, r, 41);
    let ag = AttnGpu::new(&mut gpu, &layer, fc);
    let ids = synthetic_lists(p, r, 42, true);
    let rows = sample_rows(r, 16);
    let refs = attention_refs_q(&layer, p, &ids, &rows, DecodeMut::None, true);
    let out = run_long(&mut gpu, &ag, &ids, r, p);
    let ok = |o: &[f32]| check_arith(o, &refs);
    ok(&out).expect("positive control: candidate vs its own arithmetic");
    // reference-side input mutants (decode / address): the kernel output must fail every one
    for (name, m) in [
        ("516 read as 512", DecodeMut::Stride512),
        ("K/V scales swapped", DecodeMut::SwapScales),
        ("E4M3 read as FNUZ", DecodeMut::Fnuz),
        ("lane-half dim swap", DecodeMut::HalfSwap),
        ("kv head swapped", DecodeMut::HeadSwap),
    ] {
        let bad_refs = attention_refs_q(&layer, p, &ids, &rows, m, true);
        let f = check_arith(&out, &bad_refs).expect_err(&format!("mutant `{name}` passed"));
        assert!(
            f.name.starts_with("attn."),
            "mutant `{name}`: unexpected failure {f:?}"
        );
        println!("negative control {name:<44} -> {} ({})", f.name, f.detail);
    }
    // kernel-side input mutants. Dropping half of every row's blocks moves the output past the screening limits;
    // dropping one block must still fail the exact visit check.
    let mut half_set = ids.clone();
    for row in 0..r {
        let len = row_len(visible(p, row), CAP);
        for s in (len / 2)..len.saturating_sub(3) {
            half_set[row * CAP + s] = -1;
        }
    }
    let got = run_long(&mut gpu, &ag, &half_set, r, p);
    must_fail("kernel visits half of the set", "attn.arith", ok(&got));
    let mut drop_block = ids.clone();
    for row in 0..r {
        for s in 0..4 {
            drop_block[row * CAP + s] = -1;
        }
    }
    let (e, c) = gpu_visits(&mut gpu, &ag, &drop_block, r, p);
    must_fail(
        "visit list of ids missing one block",
        "visit.count",
        check_visits(&ids, p, r, fc, &e, &c),
    );
    // a visit entry beyond the visible end must trip the checker
    let (mut e_future, c0) = gpu_visits(&mut gpu, &ag, &ids, r, p);
    let n0 = c0[0] as usize;
    e_future[n0 - 1] = (((visible(p, 0) as u32) / 4 + 1) << 4) | 1;
    must_fail(
        "visit entry beyond the visible end",
        "visit.entry",
        check_visits(&ids, p, r, fc, &e_future, &c0),
    );
    // a descending pair must trip the checker
    let (mut e_order, c_order) = gpu_visits(&mut gpu, &ag, &ids, r, p);
    let vwn = qsa_long_fa_vis_words(CAP);
    let n = c_order[r - 1] as usize;
    e_order.swap((r - 1) * vwn, (r - 1) * vwn + n - 1);
    must_fail(
        "visit list not ascending",
        "visit.entry",
        check_visits(&ids, p, r, fc, &e_order, &c_order),
    );
    ag.free(&mut gpu);
}

// ---------------------------------------------------------------------------------------------
// real captures

fn fixture_dirs() -> Vec<std::path::PathBuf> {
    let root = std::env::var("QSA_LONG_FIXTURES")
        .expect("real_* tests need QSA_LONG_FIXTURES=<dir of captures>");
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
    qgate: Vec<f32>,
    keys: Vec<u8>,
    values: Vec<u8>,
    selected: Vec<u8>,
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
        (u("c"), u("k"), u("C")),
        (C, K, CAP),
        "{}: geometry",
        dir.display()
    );
    assert_eq!(manifest["format"], "fp8");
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
        name: format!(
            "{}/{}",
            dir.parent()
                .and_then(|p| p.file_name())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            dir.file_name().unwrap().to_string_lossy()
        ),
        p: u("P"),
        r: u("R"),
        qgate: bytes_f32(&file("qgate.f32")),
        keys: file("keys.fp8"),
        values: file("values.fp8"),
        selected: file("selected.i32"),
        output: bytes_f32(&file("output.f32")),
        manifest,
    }
}

/// Fixture dirs may be a root of capture dirs or a root of roots (`fx/<tag>/<capture>`).
fn all_capture_dirs() -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let root = std::env::var("QSA_LONG_FIXTURES").expect("QSA_LONG_FIXTURES");
    let mut stack = vec![std::path::PathBuf::from(root)];
    while let Some(d) = stack.pop() {
        if d.join("manifest.json").exists() {
            out.push(d);
            continue;
        }
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                if e.path().is_dir() {
                    stack.push(e.path());
                }
            }
        }
    }
    out.sort();
    assert!(
        !out.is_empty(),
        "no fixtures (a missing capture is not a pass)"
    );
    let _ = fixture_dirs;
    out
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES"]
fn real_capture_controls_and_timing() {
    let mut gpu = gpu_for_gate();
    let only = std::env::var("QSA_LONG_ONLY").ok();
    for dir in all_capture_dirs() {
        let cap = load_capture(&dir);
        if let Some(o) = &only {
            if !cap.name.contains(o.as_str()) {
                continue;
            }
        }
        let (p, r) = (cap.p, cap.r);
        let end = p + r;
        let fc = cap.manifest["full_capacity"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or(end + 8)
            .max(end + 8);
        let layer = Layer {
            end,
            keys: cap.keys.clone(),
            values: cap.values.clone(),
            qgate: cap.qgate.clone(),
        };
        let ag = AttnGpu::new(&mut gpu, &layer, fc);
        let sel = bytes_i32(&cap.selected[..r * CAP * 4]);
        println!("== {} P={p} R={r}", cap.name);
        let timing_only = std::env::var("QLF_TIMING_ONLY").is_ok();
        let zero = AttnMetrics {
            max_abs: 0.0,
            max_ref: 0.0,
            rms_rel: 0.0,
            worst_row_rel: 0.0,
        };
        let (m, mi) = if timing_only {
            (zero, zero)
        } else {
            // row 4: visits on the frozen ids, then the permuted ids
            let (e, c) = gpu_visits(&mut gpu, &ag, &sel, r, p);
            check_visits(&sel, p, r, fc, &e, &c).unwrap_or_else(|f| panic!("{}: {f:?}", cap.name));
            let mut perm = sel.clone();
            permute_rows(&mut perm, r, 99);
            // row 3: attention vs f64 and vs the captured incumbent
            let out = run_long(&mut gpu, &ag, &sel, r, p);
            let out_perm = run_long(&mut gpu, &ag, &perm, r, p);
            assert_eq!(
                digest(&f32_bytes(&out)),
                digest(&f32_bytes(&out_perm)),
                "{}: bytes depend on id order",
                cap.name
            );
            let rows = sample_rows(r, 48);
            let refs = attention_refs(&layer, p, &sel, &rows, DecodeMut::None);
            let m = check_attention(&out, &refs)
                .unwrap_or_else(|f| panic!("{}: candidate vs f64: {f:?}", cap.name));
            let mi = check_attention(&cap.output, &refs)
                .unwrap_or_else(|f| panic!("{}: captured incumbent vs f64: {f:?}", cap.name));
            let mrel = {
                let refs_inc: Vec<(usize, Vec<f64>)> = rows
                    .iter()
                    .map(|&x| {
                        (
                            x,
                            cap.output[x * AH * HD..(x + 1) * AH * HD]
                                .iter()
                                .map(|&v| v as f64)
                                .collect(),
                        )
                    })
                    .collect();
                compare_attention(&out, &refs_inc).unwrap()
            };
            println!(
                "   candidate vs f64: max_abs {:.3e} max|ref| {:.3e} rms_rel {:.4} worst_row {:.4} | captured incumbent vs f64: max_abs {:.3e} rms_rel {:.4} worst_row {:.4} | candidate vs incumbent rms_rel {:.4}",
                m.max_abs, m.max_ref, m.rms_rel, m.worst_row_rel, mi.max_abs, mi.rms_rel, mi.worst_row_rel, mrel.rms_rel
            );
            (m, mi)
        };
        // lab timing: candidate alone, incumbent (gathered PM incl. its converter) alone
        reserve_qsa_gathered_wmma_scratch(&mut gpu, QsaKvFormat::Fp8, KVH, fc).expect("scratch");
        let selected = upload_raw(&mut gpu, &cap.selected[..r * CAP * 4]);
        let o1 = gpu.zeros(&[r * AH * HD], DType::F32).unwrap();
        let t_new = {
            let b = ag.batch(&selected, &o1, r, p);
            time_ms(&mut gpu, &mut |g| launch_new(g, &b))
        };
        let t_inc = {
            let b = ag.batch(&selected, &o1, r, p);
            time_ms(&mut gpu, &mut |g| {
                indexed_attention_gathered_batch(g, &b, true).expect("gathered")
            })
        };
        let per1k = |ms: f64| ms / r as f64 * 1000.0 * 10.0;
        println!(
            "RESULT {} P={p} R={r} new_ms={t_new:.3} inc_ms={t_inc:.3} new_ms_per_1k_10L={:.3} inc_ms_per_1k_10L={:.3} ratio={:.3} cand_rms_rel={:.4} inc_rms_rel={:.4}",
            cap.name, per1k(t_new), per1k(t_inc), t_new / t_inc, m.rms_rel, mi.rms_rel
        );
        gpu.free_tensor(o1).unwrap();
        gpu.free_tensor(selected).unwrap();
        ag.free(&mut gpu);
    }
}

// =============================================================================================================
// F2: the paired union engine (`attend_long_pair`, kernel `qsa_long_fa_pair_gfx1201`)
//
// Rows (verdict section 7, slice F2): the visit lists of the pair engine against an independent enumeration;
// causality (the even row of a pair is byte-identical to the single-row engine on the same ids and does not move
// when its partner's ids change, when the partner is absent, or when later rows are not launched); the odd row
// against the f64 reference and against the single-row engine (documented bound); byte identity when the groups
// of ids are permuted inside a row; planted kernel mutants.

const PAIR_SYMBOL: &str = "qsa_long_fa_pair_gfx1201";
const PAIR_VISITS_SYMBOL: &str = "qsa_long_fa_pair_visits_lab";

/// A kernel source other than the embedded one: its symbol names (a planted mutant gets fresh ones, the loader
/// caches functions by name).
struct PairVariant {
    src: String,
    pair_sym: String,
    visits_sym: String,
}

/// `QLF_SRC` (+ `QLF_DEFINES`): lab iteration on the kernel file without a Rust rebuild.
fn default_variant() -> Option<PairVariant> {
    let path = std::env::var("QLF_SRC").ok()?;
    let mut src = String::new();
    for d in std::env::var("QLF_DEFINES")
        .unwrap_or_default()
        .split(';')
        .filter(|d| !d.is_empty())
    {
        src.push_str(&format!("#define {}\n", d.replacen('=', " ", 1)));
    }
    src.push_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")));
    Some(PairVariant {
        src,
        pair_sym: PAIR_SYMBOL.into(),
        visits_sym: PAIR_VISITS_SYMBOL.into(),
    })
}

/// The embedded kernel source with `from` replaced by `to`, under fresh symbols. `from` occurs exactly once in the
/// pair kernel (the text from its definition on) or, failing that, exactly once in the helpers before it.
fn mutant(k: usize, from: &str, to: &str) -> PairVariant {
    let src = rdna_compute::qsa_long_fa::QSA_LONG_FA_GFX1201_SRC;
    let (head, tail) = src.split_at(
        src.find(&format!("void {PAIR_SYMBOL}("))
            .expect("pair kernel definition"),
    );
    let src = if tail.matches(from).count() == 1 {
        format!("{head}{}", tail.replacen(from, to, 1))
    } else {
        assert_eq!(
            tail.matches(from).count(),
            0,
            "mutation anchor {from:?} is ambiguous in the pair kernel"
        );
        assert_eq!(
            head.matches(from).count(),
            1,
            "mutation anchor {from:?} must occur exactly once"
        );
        format!("{}{tail}", head.replacen(from, to, 1))
    };
    let pair_sym = format!("qsa_long_fa_pair_mut{k}");
    let visits_sym = format!("qsa_long_fa_pair_visits_mut{k}");
    let src = src
        .replacen(
            &format!("void {PAIR_SYMBOL}("),
            &format!("void {pair_sym}("),
            1,
        )
        .replacen(
            &format!("void {PAIR_VISITS_SYMBOL}("),
            &format!("void {visits_sym}("),
            1,
        );
    assert!(
        src.contains(&format!("void {pair_sym}(")) && src.contains(&format!("void {visits_sym}("))
    );
    PairVariant {
        src,
        pair_sym,
        visits_sym,
    }
}

/// Dynamic LDS of a variant launch: the library's figure, or a larger `QLF_LDS` (bytes) to measure what it costs.
fn pair_lds(b: &IndexedAttentionAttentionBatch<'_>) -> u32 {
    let want =
        qsa_long_fa_pair_lds_bytes(b.position_start + b.rows, b.capacity).expect("lds") as u32;
    std::env::var("QLF_LDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .map_or(want, |x: u32| {
            assert!(
                x >= want,
                "QLF_LDS {x} is below the {want} bytes the kernel addresses"
            );
            x
        })
}

fn launch_pair_from(gpu: &mut Gpu, b: &IndexedAttentionAttentionBatch<'_>, v: &PairVariant) {
    let module = format!("qlf_var_{}", &digest(v.src.as_bytes())[..16]);
    gpu.ensure_kernel_public(&module, &v.src, &v.pair_sym)
        .expect("pair variant compile");
    let lds = pair_lds(b);
    let mut args = KernargBlob::new();
    args.push_ptr(b.q_with_gate.buf.as_ptr());
    args.push_ptr(b.full_keys.buf.as_ptr());
    args.push_ptr(b.full_values.buf.as_ptr());
    args.push_ptr(b.selected.buf.as_ptr());
    args.push_ptr(b.output.buf.as_ptr());
    args.push_i32(b.rows as i32);
    args.push_i32(b.position_start as i32);
    args.push_i32(b.full_capacity as i32);
    args.push_i32(b.capacity as i32);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        &v.pair_sym,
        [(b.rows as u32).div_ceil(2), KVH as u32, 1],
        [128, 1, 1],
        lds,
        args.as_mut_slice(),
        rdna_compute::ReplayLaunchBindings::NONE,
    )
    .expect("pair variant launch");
}

fn launch_pair_visits_from(
    gpu: &mut Gpu,
    b: &IndexedAttentionAttentionBatch<'_>,
    entries: &GpuTensor,
    counts: &GpuTensor,
    v: &PairVariant,
) {
    let module = format!("qlf_var_{}", &digest(v.src.as_bytes())[..16]);
    gpu.ensure_kernel_public(&module, &v.src, &v.visits_sym)
        .expect("pair visits variant compile");
    let lds = pair_lds(b);
    let mut args = KernargBlob::new();
    args.push_ptr(b.selected.buf.as_ptr());
    args.push_ptr(entries.buf.as_ptr());
    args.push_ptr(counts.buf.as_ptr());
    args.push_i32(b.rows as i32);
    args.push_i32(b.position_start as i32);
    args.push_i32(b.full_capacity as i32);
    args.push_i32(b.capacity as i32);
    args.push_i32(qsa_long_fa_pair_vis_words(b.capacity) as i32);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        &v.visits_sym,
        [(b.rows as u32).div_ceil(2), 1, 1],
        [128, 1, 1],
        lds,
        args.as_mut_slice(),
        rdna_compute::ReplayLaunchBindings::NONE,
    )
    .expect("pair visits variant launch");
}

fn launch_pair(gpu: &mut Gpu, b: &IndexedAttentionAttentionBatch<'_>) {
    match default_variant() {
        Some(v) => launch_pair_from(gpu, b, &v),
        None => attend_long_pair(gpu, b).expect("attend_long_pair"),
    }
}

/// The pair engine over `rows` rows of `ids`; the output is NaN-poisoned first, so a lost store is a failure.
fn run_pair_v(
    gpu: &mut Gpu,
    ag: &AttnGpu,
    ids: &[i32],
    rows: usize,
    p: usize,
    v: Option<&PairVariant>,
) -> Vec<f32> {
    let selected = upload_raw(gpu, &i32_bytes(&ids[..rows * CAP]));
    let out = gpu
        .upload_f32(&vec![f32::NAN; rows * AH * HD], &[rows * AH * HD])
        .expect("out");
    let b = ag.batch(&selected, &out, rows, p);
    match v {
        Some(v) => launch_pair_from(gpu, &b, v),
        None => launch_pair(gpu, &b),
    }
    gpu.hip.device_synchronize().expect("sync");
    let got = gpu.download_f32(&out).expect("download");
    gpu.free_tensor(out).unwrap();
    gpu.free_tensor(selected).unwrap();
    got
}

fn run_pair(gpu: &mut Gpu, ag: &AttnGpu, ids: &[i32], rows: usize, p: usize) -> Vec<f32> {
    run_pair_v(gpu, ag, ids, rows, p, None)
}

fn gpu_pair_visits_v(
    gpu: &mut Gpu,
    ag: &AttnGpu,
    ids: &[i32],
    rows: usize,
    p: usize,
    v: Option<&PairVariant>,
) -> (Vec<u32>, Vec<i32>) {
    let vw = qsa_long_fa_pair_vis_words(CAP);
    let pairs = rows.div_ceil(2);
    let selected = upload_raw(gpu, &i32_bytes(&ids[..rows * CAP]));
    let out = gpu.zeros(&[rows * AH * HD], DType::F32).expect("out");
    let entries = upload_raw(gpu, &vec![0xa5u8; pairs * vw * 4]);
    let counts = upload_raw(gpu, &vec![0xa5u8; pairs * 8]);
    let b = ag.batch(&selected, &out, rows, p);
    match v {
        Some(v) => launch_pair_visits_from(gpu, &b, &entries, &counts, v),
        None => match default_variant() {
            Some(dv) => launch_pair_visits_from(gpu, &b, &entries, &counts, &dv),
            None => attend_long_pair_visits_lab(gpu, &b, &entries, &counts).expect("pair visits"),
        },
    }
    gpu.hip.device_synchronize().expect("sync");
    let e = bytes_u32(&gpu.download_raw_bytes(&entries).expect("entries")[..pairs * vw * 4]);
    let c = bytes_i32(&gpu.download_raw_bytes(&counts).expect("counts")[..pairs * 8]);
    for t in [selected, out, entries, counts] {
        gpu.free_tensor(t).unwrap();
    }
    (e, c)
}

fn gpu_pair_visits(
    gpu: &mut Gpu,
    ag: &AttnGpu,
    ids: &[i32],
    rows: usize,
    p: usize,
) -> (Vec<u32>, Vec<i32>) {
    gpu_pair_visits_v(gpu, ag, ids, rows, p, None)
}

/// The block map of one row under the canonical-row contract: an aligned group of four live ids that are the four
/// tokens of one block (in any order) is that complete block; the valid ids of any other group that lie in the
/// row's own incomplete tail block are tail tokens; everything else is dropped. Only the first `row_len` ids count.
fn cpu_row_blocks(
    row: &[i32],
    v: usize,
    full_capacity: usize,
) -> std::collections::BTreeMap<usize, u32> {
    let lim = v.min(full_capacity);
    let live = &row[..row_len(v, CAP).min(row.len())];
    let tail_block = v / 4;
    let valid = |x: i32| x >= 0 && (x as usize) < lim;
    let mut blocks = std::collections::BTreeMap::new();
    for g in live.chunks(4) {
        let mut t = [-1i32; 4];
        t[..g.len()].copy_from_slice(g);
        let blk = t[0] >> 2;
        let complete = t.iter().all(|&x| valid(x) && (x >> 2) == blk)
            && t.iter().fold(0u32, |m, &x| m | (1 << (x & 3))) == 15;
        if complete {
            blocks.insert(blk as usize, 15u32);
        } else {
            for &x in &t {
                if valid(x) && x as usize / 4 == tail_block {
                    *blocks.entry(tail_block).or_insert(0) |= 1 << (x & 3);
                }
            }
        }
    }
    blocks
}

/// Independent enumeration of the union list of one pair: phase I = the even row's blocks ascending with
/// `(maskB << 4) | maskA`, phase II = the odd row's other blocks ascending, each phase zero-padded to a multiple of
/// four. Returns (entries, na, nb).
fn cpu_pair_entries(
    a: &[i32],
    va: usize,
    b: Option<&[i32]>,
    full_capacity: usize,
) -> (Vec<u32>, usize, usize) {
    let ba = cpu_row_blocks(a, va, full_capacity);
    let bb = b
        .map(|b| cpu_row_blocks(b, va + 1, full_capacity))
        .unwrap_or_default();
    let mut ent: Vec<u32> = Vec::new();
    for (&blk, &ma) in &ba {
        let mb = bb.get(&blk).copied().unwrap_or(0);
        ent.push(((blk as u32) << 8) | (mb << 4) | ma);
    }
    let na = ent.len();
    while ent.len() % 4 != 0 {
        ent.push(0);
    }
    let mut nb = 0;
    for (&blk, &mb) in &bb {
        if !ba.contains_key(&blk) {
            ent.push(((blk as u32) << 8) | (mb << 4));
            nb += 1;
        }
    }
    while ent.len() % 4 != 0 {
        ent.push(0);
    }
    (ent, na, nb)
}

fn pair_of<'a>(ids: &'a [i32], rows: usize, pair: usize) -> (&'a [i32], Option<&'a [i32]>) {
    let (ra, rb) = (2 * pair, 2 * pair + 1);
    (
        &ids[ra * CAP..(ra + 1) * CAP],
        (rb < rows).then(|| &ids[rb * CAP..(rb + 1) * CAP]),
    )
}

/// The kernel's union lists against the independent enumeration, pair by pair; first offender by pair / entry.
fn check_pair_visits(
    ids: &[i32],
    p: usize,
    rows: usize,
    full_capacity: usize,
    e: &[u32],
    c: &[i32],
) -> Check {
    let vw = qsa_long_fa_pair_vis_words(CAP);
    for pair in 0..rows.div_ceil(2) {
        let va = visible(p, 2 * pair);
        let (a, b) = pair_of(ids, rows, pair);
        let (want, wa, wb) = cpu_pair_entries(a, va, b, full_capacity);
        if c[2 * pair] as usize != wa {
            return fail(
                "pvisit.count_a",
                format!(
                    "pair {pair}: {} even-row blocks, expected {wa}",
                    c[2 * pair]
                ),
            );
        }
        if c[2 * pair + 1] as usize != wb {
            return fail(
                "pvisit.count_b",
                format!(
                    "pair {pair}: {} odd-only blocks, expected {wb}",
                    c[2 * pair + 1]
                ),
            );
        }
        let got = &e[pair * vw..(pair + 1) * vw];
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                return fail(
                    "pvisit.entry",
                    format!("pair {pair} entry {i}: {g:#x} expected {w:#x}"),
                );
            }
        }
        if let Some(i) = got.iter().skip(want.len()).position(|&x| x != 0) {
            return fail(
                "pvisit.tail",
                format!(
                    "pair {pair}: entry {} past the lists is {:#x}",
                    want.len() + i,
                    got[want.len() + i]
                ),
            );
        }
        // no entry names a token at or beyond its row's visible end
        for &g in &want {
            let blk = (g >> 8) as usize;
            for (shift, v) in [(0u32, va), (4, va + 1)] {
                let m = (g >> shift) & 15;
                for j in 0..4 {
                    if m >> j & 1 == 1 && (blk * 4 + j >= v || blk * 4 + j >= full_capacity) {
                        return fail(
                            "pvisit.future",
                            format!("pair {pair}: token {} >= visible {v}", blk * 4 + j),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Union statistics of a launch from the independent enumeration: (pair tiles, single-row tiles, mean even-row
/// blocks, mean odd-only blocks) over the sampled pairs.
fn pair_stats(ids: &[i32], p: usize, rows: usize, fc: usize, step: usize) -> (f64, f64, f64, f64) {
    let (mut pt, mut st, mut sa, mut sb, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for pair in (0..rows.div_ceil(2)).step_by(step) {
        let va = visible(p, 2 * pair);
        let (a, b) = pair_of(ids, rows, pair);
        let (_, na, nb) = cpu_pair_entries(a, va, b, fc);
        let nrow_a = cpu_row_blocks(a, va, fc).len();
        let nrow_b = b.map(|b| cpu_row_blocks(b, va + 1, fc).len()).unwrap_or(0);
        pt += (na.div_ceil(4) + nb.div_ceil(4)) as f64;
        st += (nrow_a.div_ceil(4) + nrow_b.div_ceil(4)) as f64;
        sa += na as f64;
        sb += nb as f64;
        n += 1.0;
    }
    (pt, st, sa / n, sb / n)
}

// ---- paired selector lists

#[derive(Clone, Copy, PartialEq, Debug)]
enum Overlap {
    /// independent random winners (the `synthetic_lists` ABI generator), `local` neighbours share a region
    Random,
    Local,
    /// the odd row repeats the even row's winners in another rank order
    Identical,
    /// even row from the even blocks, odd row from the odd blocks (needs 1025+ blocks)
    Disjoint,
    /// the odd row's winners include the block the even row's raw tail has just completed
    NewBlock,
}

fn draw_blocks(rng: &mut Lcg, pool: &[usize], h: usize, force: Option<usize>) -> Vec<usize> {
    let mut v: Vec<usize> = pool.iter().copied().filter(|&x| Some(x) != force).collect();
    let need = h - usize::from(force.is_some());
    for i in 0..need.min(v.len()) {
        let j = i + rng.next() as usize % (v.len() - i);
        v.swap(i, j);
    }
    v.truncate(need);
    if let Some(f) = force {
        v.push(f);
    }
    for i in (1..v.len()).rev() {
        let j = rng.next() as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

fn write_row(row: &mut [i32], v: usize, order: &[usize]) {
    let b = v / C;
    let mut n = 0;
    for &w in order {
        for o in 0..C {
            row[n] = (w * C + o) as i32;
            n += 1;
        }
    }
    for t in b * C..v {
        row[n] = t as i32;
        n += 1;
    }
}

fn pair_lists(p: usize, rows: usize, seed: u64, kind: Overlap) -> Vec<i32> {
    if matches!(kind, Overlap::Random | Overlap::Local) {
        return synthetic_lists(p, rows, seed, kind == Overlap::Local);
    }
    let mut rng = Lcg(seed);
    let mut out = vec![-1i32; rows * CAP];
    for pair in 0..rows.div_ceil(2) {
        let (ra, rb) = (2 * pair, 2 * pair + 1);
        let (va, vb) = (visible(p, ra), visible(p, ra) + 1);
        let (ba, bb) = (va / C, vb / C);
        let (ha, hb) = (K.min(ba), K.min(bb));
        let all_a: Vec<usize> = (0..ba).collect();
        let all_b: Vec<usize> = (0..bb).collect();
        let (order_a, order_b) = match kind {
            Overlap::Identical => {
                let a = draw_blocks(&mut rng, &all_a, ha, None);
                let mut b = a.clone();
                if hb > ha {
                    b = all_b.clone();
                }
                for i in (1..b.len()).rev() {
                    let j = rng.next() as usize % (i + 1);
                    b.swap(i, j);
                }
                (a, b)
            }
            Overlap::Disjoint => {
                let even: Vec<usize> = all_a.iter().copied().filter(|x| x % 2 == 0).collect();
                let odd: Vec<usize> = all_b.iter().copied().filter(|x| x % 2 == 1).collect();
                assert!(
                    even.len() >= ha && odd.len() >= hb,
                    "Disjoint needs at least {} blocks",
                    2 * K + 1
                );
                (
                    draw_blocks(&mut rng, &even, ha, None),
                    draw_blocks(&mut rng, &odd, hb, None),
                )
            }
            _ => {
                let force = (bb > ba).then_some(bb - 1);
                (
                    draw_blocks(&mut rng, &all_a, ha, None),
                    draw_blocks(&mut rng, &all_b, hb, force),
                )
            }
        };
        write_row(&mut out[ra * CAP..(ra + 1) * CAP], va, &order_a);
        if rb < rows {
            write_row(&mut out[rb * CAP..(rb + 1) * CAP], vb, &order_b);
        }
    }
    out
}

/// Permute, inside every row, the order of the id groups, the ids inside each group and the tail ids (the
/// canonical-row contract: a block's four ids stay one aligned group).
fn permute_groups(ids: &mut [i32], rows: usize, p: usize, seed: u64) {
    let mut rng = Lcg(seed);
    for r in 0..rows {
        let v = visible(p, r);
        let h = K.min(v / C);
        let len = row_len(v, CAP);
        let row = &mut ids[r * CAP..(r + 1) * CAP];
        for g in 0..h {
            for i in (1..C).rev() {
                let j = rng.next() as usize % (i + 1);
                row.swap(4 * g + i, 4 * g + j);
            }
        }
        for g in (1..h).rev() {
            let j = rng.next() as usize % (g + 1);
            for o in 0..C {
                row.swap(4 * g + o, 4 * j + o);
            }
        }
        let tail = &mut row[4 * h..len];
        for i in (1..tail.len()).rev() {
            let j = rng.next() as usize % (i + 1);
            tail.swap(i, j);
        }
    }
}

fn rows_with_partners(r: usize, want: usize) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for x in sample_rows(r, want) {
        v.push(x);
        if (x ^ 1) < r {
            v.push(x ^ 1);
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn row_bytes_equal(a: &[f32], b: &[f32], rows: impl Iterator<Item = usize>) -> Result<(), usize> {
    for row in rows {
        let (x, y) = (
            &a[row * AH * HD..(row + 1) * AH * HD],
            &b[row * AH * HD..(row + 1) * AH * HD],
        );
        if x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()) {
            return Err(row);
        }
    }
    Ok(())
}

fn rms_rel_rows(a: &[f32], b: &[f32], rows: impl Iterator<Item = usize>) -> f64 {
    let (mut e, mut s) = (0f64, 0f64);
    for row in rows {
        for (x, y) in a[row * AH * HD..(row + 1) * AH * HD]
            .iter()
            .zip(&b[row * AH * HD..(row + 1) * AH * HD])
        {
            e += ((*x - *y) as f64).powi(2);
            s += (*y as f64).powi(2);
        }
    }
    (e / s.max(1e-30)).sqrt()
}

/// Bound on the odd row of a pair against the single-row engine: only the tile composition (and with it the
/// accumulation order and the F16 P roundings) differs, the E4M3 Q, K, V and the arithmetic are the same.
const ODD_ROW_VS_SINGLE_RMS_REL: f64 = 1.0e-3;

/// The pair engine's output against everything it must equal: even rows byte-identical to the single-row engine,
/// every sampled row against the candidate-arithmetic f64 reference.
fn check_pair(out: &[f32], single: &[f32], refs_q: &[(usize, Vec<f64>)], r: usize) -> Check {
    if let Err(row) = row_bytes_equal(out, single, (0..r).step_by(2)) {
        return fail(
            "pair.causal_f1",
            format!("even row {row} differs from the single-row engine"),
        );
    }
    check_arith(out, refs_q)
}

fn case_pair(gpu: &mut Gpu, p: usize, r: usize, seed: u64, kind: Overlap) {
    let tag = format!("P={p} R={r} {kind:?}");
    let end = p + r;
    let fc = full_capacity_for(end);
    let layer = random_layer(end, r, seed ^ 0xabc);
    let ag = AttnGpu::new(gpu, &layer, fc);
    let ids = pair_lists(p, r, seed, kind);
    for row in 0..r {
        let live = ids[row * CAP..(row + 1) * CAP]
            .iter()
            .filter(|&&t| t >= 0)
            .count();
        assert_eq!(
            live,
            row_len(visible(p, row), CAP),
            "{tag}: synthetic row {row} length"
        );
    }
    // union lists
    let (e, c) = gpu_pair_visits(gpu, &ag, &ids, r, p);
    check_pair_visits(&ids, p, r, fc, &e, &c).unwrap_or_else(|f| panic!("{tag}: {f:?}"));
    // attention: candidate-arithmetic reference, plain f64, incumbent, single-row engine
    let rows = rows_with_partners(r, 24);
    let refs = attention_refs(&layer, p, &ids, &rows, DecodeMut::None);
    let refs_q = attention_refs_q(&layer, p, &ids, &rows, DecodeMut::None, true);
    let out = run_pair(gpu, &ag, &ids, r, p);
    let single = run_long(gpu, &ag, &ids, r, p);
    check_pair(&out, &single, &refs_q, r).unwrap_or_else(|f| panic!("{tag}: {f:?}"));
    let out2 = run_pair(gpu, &ag, &ids, r, p);
    assert_eq!(
        digest(&f32_bytes(&out)),
        digest(&f32_bytes(&out2)),
        "{tag}: repeat digest"
    );
    let odd = (1..r).step_by(2);
    let odd_dev = if r >= 2 {
        rms_rel_rows(&out, &single, odd.clone())
    } else {
        0.0
    };
    assert!(
        odd_dev <= ODD_ROW_VS_SINGLE_RMS_REL,
        "{tag}: odd rows vs the single-row engine rms_rel {odd_dev:.3e}"
    );
    let mq = compare_attention(&out, &refs_q).unwrap();
    let mf = compare_attention(&out, &refs).unwrap();
    let inc = run_incumbent(gpu, &ag, &ids, r, p);
    let mi =
        check_attention(&inc, &refs).unwrap_or_else(|f| panic!("{tag}: incumbent vs f64: {f:?}"));
    println!(
        "pair {tag}: vs candidate-arithmetic ref max_abs {:.3e} rms_rel {:.5} worst_row {:.5}; vs plain f64 max_abs {:.3e} rms_rel {:.5}; incumbent vs f64 rms_rel {:.4}; odd rows vs single-row engine rms_rel {odd_dev:.3e}",
        mq.max_abs, mq.rms_rel, mq.worst_row_rel, mf.max_abs, mf.rms_rel, mi.rms_rel
    );
    // causality: the even rows do not move when the odd rows' ids change, when the odd rows are empty, or when
    // later rows are not launched
    let alt = pair_lists(p, r, seed ^ 0x5151, Overlap::Random);
    let mut other = ids.clone();
    let mut empty = ids.clone();
    for row in (1..r).step_by(2) {
        other[row * CAP..(row + 1) * CAP].copy_from_slice(&alt[row * CAP..(row + 1) * CAP]);
        empty[row * CAP..(row + 1) * CAP].fill(-1);
    }
    let out_other = run_pair(gpu, &ag, &other, r, p);
    let out_empty = run_pair(gpu, &ag, &empty, r, p);
    row_bytes_equal(&out, &out_other, (0..r).step_by(2))
        .unwrap_or_else(|row| panic!("{tag}: even row {row} moved when its partner's ids changed"));
    row_bytes_equal(&out, &out_empty, (0..r).step_by(2))
        .unwrap_or_else(|row| panic!("{tag}: even row {row} moved when its partner is empty"));
    if r >= 2 {
        // an empty partner stores +0 for every odd-row element, and the odd rows follow their own ids
        for row in (1..r).step_by(2) {
            assert!(
                out_empty[row * AH * HD..(row + 1) * AH * HD]
                    .iter()
                    .all(|x| x.to_bits() == 0),
                "{tag}: odd row {row} of an empty partner is not +0"
            );
        }
        assert!(
            row_bytes_equal(&out, &out_empty, (1..r).step_by(2)).is_err(),
            "{tag}: the odd rows did not follow their own ids"
        );
    }
    let half = (r / 2) & !1;
    if half >= 2 {
        let out_prefix = run_pair(gpu, &ag, &ids, half, p);
        row_bytes_equal(&out, &out_prefix, 0..half).unwrap_or_else(|row| {
            panic!("{tag}: row {row} moved when later rows were not launched")
        });
    }
    // order independence: permute the id groups inside every row
    let mut perm = ids.clone();
    permute_groups(&mut perm, r, p, seed ^ 0x77);
    let out_perm = run_pair(gpu, &ag, &perm, r, p);
    assert_eq!(
        digest(&f32_bytes(&out)),
        digest(&f32_bytes(&out_perm)),
        "{tag}: output bytes depend on id order inside a row"
    );
    let (e2, c2) = gpu_pair_visits(gpu, &ag, &perm, r, p);
    check_pair_visits(&perm, p, r, fc, &e2, &c2)
        .unwrap_or_else(|f| panic!("{tag} permuted: {f:?}"));
    assert_eq!(
        e, e2,
        "{tag}: union lists differ between the ordered and the permuted ids"
    );
    // ids at/after the row length are never read
    let mut dirty = ids.clone();
    for row in 0..r {
        let len = row_len(visible(p, row), CAP);
        for s in len..CAP {
            dirty[row * CAP + s] = (s % end.max(1)) as i32;
        }
    }
    let out_dirty = run_pair(gpu, &ag, &dirty, r, p);
    assert_eq!(
        digest(&f32_bytes(&out)),
        digest(&f32_bytes(&out_dirty)),
        "{tag}: slots past L(v) were read"
    );
    // invalid ids: the first group replaced by invalid ids, the tail ids replaced by a future id / a negative id
    let mut bad = ids.clone();
    for row in (0..r).step_by(3) {
        let v = visible(p, row);
        let len = row_len(v, CAP);
        let h = K.min(v / C);
        let base = row * CAP;
        if h >= 2 {
            for (k, id) in [-7i32, v as i32, fc as i32, i32::MAX].iter().enumerate() {
                bad[base + k] = *id;
            }
        }
        let tl = len - 4 * h;
        if tl >= 1 {
            bad[base + len - 1] = v as i32;
        }
        if tl >= 2 {
            bad[base + 4 * h] = -7;
        }
    }
    let (e3, c3) = gpu_pair_visits(gpu, &ag, &bad, r, p);
    check_pair_visits(&bad, p, r, fc, &e3, &c3)
        .unwrap_or_else(|f| panic!("{tag} invalid ids: {f:?}"));
    let refs_bad = attention_refs_q(&layer, p, &bad, &rows, DecodeMut::None, true);
    let out_bad = run_pair(gpu, &ag, &bad, r, p);
    check_arith(&out_bad, &refs_bad).unwrap_or_else(|f| panic!("{tag} invalid ids: {f:?}"));
    // a group that is not one complete block is dropped, never visited: group 1 loses its fourth id
    let mut split = ids.clone();
    let mut expect = ids.clone();
    for row in (0..r).step_by(2) {
        let v = visible(p, row);
        if K.min(v / C) >= 3 {
            let base = row * CAP;
            split[base + 7] = -7;
            for k in 4..8 {
                expect[base + k] = -1;
            }
        }
    }
    let (e4, c4) = gpu_pair_visits(gpu, &ag, &split, r, p);
    check_pair_visits(&split, p, r, fc, &e4, &c4)
        .unwrap_or_else(|f| panic!("{tag} split group: {f:?}"));
    let out_split = run_pair(gpu, &ag, &split, r, p);
    let out_expect = run_pair(gpu, &ag, &expect, r, p);
    assert_eq!(
        digest(&f32_bytes(&out_split)),
        digest(&f32_bytes(&out_expect)),
        "{tag}: a split group was partly visited"
    );
    ag.free(gpu);
}

#[test]
fn pair_visits_and_attention_on_synthetic_selector_lists() {
    let mut gpu = gpu_for_gate();
    for (p, r, seed, kind) in [
        (0, 64, 1u64, Overlap::Random),
        (2040, 41, 2, Overlap::Random),
        (5001, 33, 3, Overlap::Local),
        (4097, 130, 4, Overlap::Local),
        (8189, 25, 5, Overlap::Random),
        (512, 640, 6, Overlap::Local),
        (16380, 71, 7, Overlap::Local),
        (4098, 40, 8, Overlap::NewBlock),
        (6000, 38, 9, Overlap::Identical),
        (4200, 36, 10, Overlap::Disjoint),
        (9003, 34, 11, Overlap::NewBlock),
        (3, 1, 12, Overlap::Random),
        (7000, 2, 13, Overlap::Identical),
    ] {
        case_pair(&mut gpu, p, r, seed, kind);
    }
}

#[test]
fn pair_lds_footprint_is_inside_32_kib_for_18k_and_128k() {
    for end in [2051usize, 18432, 131072] {
        let b = qsa_long_fa_pair_lds_bytes(end, CAP).expect("pair LDS bytes");
        println!("pair lds end={end}: {b} bytes");
        assert!(b <= 32 * 1024);
    }
}

#[test]
fn pair_negative_controls_fail_their_named_assertions() {
    let mut gpu = gpu_for_gate();
    let (p, r) = (5001usize, 40usize);
    let end = p + r;
    let fc = full_capacity_for(end);
    let layer = random_layer(end, r, 41);
    let ag = AttnGpu::new(&mut gpu, &layer, fc);
    let ids = pair_lists(p, r, 42, Overlap::Local);
    let rows = rows_with_partners(r, 16);
    let refs = attention_refs_q(&layer, p, &ids, &rows, DecodeMut::None, true);
    let single = run_long(&mut gpu, &ag, &ids, r, p);
    let out = run_pair(&mut gpu, &ag, &ids, r, p);
    check_pair(&out, &single, &refs, r)
        .expect("positive control: pair engine vs the single-row engine and its own arithmetic");
    // reference-side input mutants (decode / address): the kernel output must fail every one
    for (name, m) in [
        ("516 read as 512", DecodeMut::Stride512),
        ("K/V scales swapped", DecodeMut::SwapScales),
        ("E4M3 read as FNUZ", DecodeMut::Fnuz),
        ("lane-half dim swap", DecodeMut::HalfSwap),
        ("kv head swapped", DecodeMut::HeadSwap),
    ] {
        let bad_refs = attention_refs_q(&layer, p, &ids, &rows, m, true);
        let f = check_arith(&out, &bad_refs).expect_err(&format!("mutant `{name}` passed"));
        assert!(
            f.name.starts_with("attn."),
            "mutant `{name}`: unexpected failure {f:?}"
        );
        println!("negative control {name:<44} -> {} ({})", f.name, f.detail);
    }
    // kernel-side input mutants
    let mut half_set = ids.clone();
    for row in 0..r {
        let len = row_len(visible(p, row), CAP);
        for s in (len / 2)..len.saturating_sub(3) {
            half_set[row * CAP + s] = -1;
        }
    }
    let got = run_pair(&mut gpu, &ag, &half_set, r, p);
    must_fail(
        "pair kernel visits half of the set",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let mut drop_block = ids.clone();
    for row in 0..r {
        for s in 0..4 {
            drop_block[row * CAP + s] = -1;
        }
    }
    let (e, c) = gpu_pair_visits(&mut gpu, &ag, &drop_block, r, p);
    must_fail(
        "union list of ids missing one block",
        "pvisit.count_a",
        check_pair_visits(&ids, p, r, fc, &e, &c),
    );
    let (mut e_future, c0) = gpu_pair_visits(&mut gpu, &ag, &ids, r, p);
    let na0 = c0[0] as usize;
    e_future[na0 - 1] = (((visible(p, 0) as u32) / 4 + 1) << 8) | 1;
    must_fail(
        "union entry beyond the visible end",
        "pvisit.entry",
        check_pair_visits(&ids, p, r, fc, &e_future, &c0),
    );
    let (mut e_order, c_order) = gpu_pair_visits(&mut gpu, &ag, &ids, r, p);
    let vw = qsa_long_fa_pair_vis_words(CAP);
    let last = (r / 2 - 1) * vw;
    e_order.swap(last, last + (c_order[2 * (r / 2 - 1)] as usize) - 1);
    must_fail(
        "union list not ascending",
        "pvisit.entry",
        check_pair_visits(&ids, p, r, fc, &e_order, &c_order),
    );
    // planted kernel mutants (the embedded source with one statement changed, under fresh symbols)
    let mut k = 0usize;
    let mut run_mut = |gpu: &mut Gpu, from: &str, to: &str| {
        k += 1;
        let v = mutant(k, from, to);
        run_pair_v(gpu, &ag, &ids, r, p, Some(&v))
    };
    let got = run_mut(
        &mut gpu,
        "const unsigned pm = ((eb[0] >> csh) & 15u) | (((eb[1] >> csh) & 15u) << 4);",
        "const unsigned pm = ((eb[0] | (eb[0] >> 4)) & 15u) | ((((eb[1] | (eb[1] >> 4)) & 15u)) << 4);",
    );
    must_fail(
        "mutant: every column sees the union (A sees B-only blocks)",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let got = run_mut(
        &mut gpu,
        "const int csh = (l16 >> 3) * 4;",
        "const int csh = 4 - (l16 >> 3) * 4;",
    );
    must_fail(
        "mutant: columns read each other's nibble",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let got = run_mut(
        &mut gpu,
        "for (int dc = 0; dc < 16; ++dc) o[dc] *= alpha;",
        "for (int dc = 0; dc < 16; ++dc) o[dc] *= 1.0f;",
    );
    must_fail(
        "mutant: alpha omitted on O",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let got = run_mut(
        &mut gpu,
        "sv[i] = ((pm >> i) & 1u) ? s : -INFINITY;",
        "sv[i] = ((pm >> i) & 1u) ? s : 0.0f;",
    );
    must_fail(
        "mutant: padded zeros in the softmax",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let got = run_mut(
        &mut gpu,
        "osum += e.w * ob[(3 * 16 + h) * 68 + d];",
        "osum += 0.0f * ob[(3 * 16 + h) * 68 + d];",
    );
    must_fail(
        "mutant: a dropped wave in the merge",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let got = run_mut(
        &mut gpu,
        "r = qlf_div(osum, lr.x, lr.y) / (1.0f + expf(-g));",
        "r = qlf_div(osum, lr.x, lr.y) / (1.0f + expf(-g)) / (1.0f + expf(-g));",
    );
    must_fail(
        "mutant: double sigmoid",
        "pair.causal_f1",
        check_pair(&got, &single, &refs, r),
    );
    let got = run_mut(
        &mut gpu,
        "const int nt1 = r4a >> 2, nt2 = (nbo + 3) >> 2;",
        "const int nt1 = r4a >> 2, nt2 = 0 * nbo;",
    );
    must_fail(
        "mutant: phase II skipped (B-only blocks dropped)",
        "attn.arith",
        check_pair(&got, &single, &refs, r),
    );
    // visit-list mutants through the lab dump of the mutated source
    k += 1;
    let v = mutant(
        k,
        "const unsigned ma = (b == tba) ? tna : 15u;",
        "const unsigned ma = 15u;",
    );
    let (e, c) = gpu_pair_visits_v(&mut gpu, &ag, &ids, r, p, Some(&v));
    must_fail(
        "mutant: tail nibble ignored (partial block read whole)",
        "pvisit.entry",
        check_pair_visits(&ids, p, r, fc, &e, &c),
    );
    k += 1;
    let v = mutant(k, "unsigned* pb = pa + words;", "unsigned* pb = pa;");
    let (e, c) = gpu_pair_visits_v(&mut gpu, &ag, &ids, r, p, Some(&v));
    must_fail(
        "mutant: the two block planes alias",
        "pvisit.count_a",
        check_pair_visits(&ids, p, r, fc, &e, &c),
    );
    ag.free(&mut gpu);
}

#[test]
#[ignore = "needs QSA_LONG_FIXTURES"]
fn real_pair_capture_controls_and_timing() {
    let mut gpu = gpu_for_gate();
    let only = std::env::var("QSA_LONG_ONLY").ok();
    for dir in all_capture_dirs() {
        let cap = load_capture(&dir);
        if let Some(o) = &only {
            if !cap.name.contains(o.as_str()) {
                continue;
            }
        }
        let (p, r) = (cap.p, cap.r);
        let end = p + r;
        let fc = cap.manifest["full_capacity"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or(end + 8)
            .max(end + 8);
        let layer = Layer {
            end,
            keys: cap.keys.clone(),
            values: cap.values.clone(),
            qgate: cap.qgate.clone(),
        };
        let ag = AttnGpu::new(&mut gpu, &layer, fc);
        let sel = bytes_i32(&cap.selected[..r * CAP * 4]);
        println!("== {} P={p} R={r}", cap.name);
        let timing_only = std::env::var("QLF_TIMING_ONLY").is_ok();
        let zero = AttnMetrics {
            max_abs: 0.0,
            max_ref: 0.0,
            rms_rel: 0.0,
            worst_row_rel: 0.0,
        };
        let (m, mi) = if timing_only {
            (zero, zero)
        } else {
            let (e, c) = gpu_pair_visits(&mut gpu, &ag, &sel, r, p);
            check_pair_visits(&sel, p, r, fc, &e, &c)
                .unwrap_or_else(|f| panic!("{}: {f:?}", cap.name));
            let (pt, st, ma, mb) = pair_stats(&sel, p, r, fc, 8);
            let out = run_pair(&mut gpu, &ag, &sel, r, p);
            let single = run_long(&mut gpu, &ag, &sel, r, p);
            row_bytes_equal(&out, &single, (0..r).step_by(2)).unwrap_or_else(|row| {
                panic!(
                    "{}: even row {row} differs from the single-row engine",
                    cap.name
                )
            });
            let mut empty = sel.clone();
            for row in (1..r).step_by(2) {
                empty[row * CAP..(row + 1) * CAP].fill(-1);
            }
            let out_empty = run_pair(&mut gpu, &ag, &empty, r, p);
            row_bytes_equal(&out, &out_empty, (0..r).step_by(2)).unwrap_or_else(|row| {
                panic!(
                    "{}: even row {row} moved when its partner is empty",
                    cap.name
                )
            });
            let mut perm = sel.clone();
            permute_groups(&mut perm, r, p, 99);
            let out_perm = run_pair(&mut gpu, &ag, &perm, r, p);
            assert_eq!(
                digest(&f32_bytes(&out)),
                digest(&f32_bytes(&out_perm)),
                "{}: bytes depend on id order",
                cap.name
            );
            let rows = rows_with_partners(r, 48);
            let refs = attention_refs(&layer, p, &sel, &rows, DecodeMut::None);
            let m = check_attention(&out, &refs)
                .unwrap_or_else(|f| panic!("{}: pair vs f64: {f:?}", cap.name));
            assert!(
                m.max_abs <= 0.042 * m.max_ref,
                "{}: pair max_abs/max|ref| {:.4} above the dense route's 0.042",
                cap.name,
                m.max_abs / m.max_ref
            );
            let m1 = check_attention(&single, &refs)
                .unwrap_or_else(|f| panic!("{}: single-row vs f64: {f:?}", cap.name));
            let mi = check_attention(&cap.output, &refs)
                .unwrap_or_else(|f| panic!("{}: captured incumbent vs f64: {f:?}", cap.name));
            let odd_rows: Vec<(usize, Vec<f64>)> =
                refs.iter().filter(|(x, _)| x % 2 == 1).cloned().collect();
            let m_odd = compare_attention(&out, &odd_rows).unwrap();
            let odd_dev = rms_rel_rows(&out, &single, (1..r).step_by(2));
            assert!(
                odd_dev <= ODD_ROW_VS_SINGLE_RMS_REL,
                "{}: odd rows vs the single-row engine rms_rel {odd_dev:.3e}",
                cap.name
            );
            println!(
                "   pair vs f64: max_abs {:.3e} max|ref| {:.3e} (ratio {:.4}) rms_rel {:.4} worst_row {:.4} | odd rows only: max_abs {:.3e} rms_rel {:.4} | single-row vs f64: max_abs {:.3e} (ratio {:.4}) rms_rel {:.4} | captured incumbent vs f64: max_abs {:.3e} (ratio {:.4}) rms_rel {:.4} | odd rows vs single-row rms_rel {odd_dev:.3e} | tiles pair {pt:.0} single {st:.0} (x{:.3}), mean blocks even {ma:.1} odd-only {mb:.1}",
                m.max_abs, m.max_ref, m.max_abs / m.max_ref, m.rms_rel, m.worst_row_rel, m_odd.max_abs, m_odd.rms_rel,
                m1.max_abs, m1.max_abs / m1.max_ref, m1.rms_rel, mi.max_abs, mi.max_abs / mi.max_ref, mi.rms_rel, pt / st
            );
            (m, mi)
        };
        // lab timing: pair engine, single-row engine, incumbent (gathered PM incl. its converter), same ids
        reserve_qsa_gathered_wmma_scratch(&mut gpu, QsaKvFormat::Fp8, KVH, fc).expect("scratch");
        let selected = upload_raw(&mut gpu, &cap.selected[..r * CAP * 4]);
        let o1 = gpu.zeros(&[r * AH * HD], DType::F32).unwrap();
        let t_pair = {
            let b = ag.batch(&selected, &o1, r, p);
            time_ms(&mut gpu, &mut |g| launch_pair(g, &b))
        };
        let t_one = {
            let b = ag.batch(&selected, &o1, r, p);
            time_ms(&mut gpu, &mut |g| launch_new(g, &b))
        };
        let t_inc = {
            let b = ag.batch(&selected, &o1, r, p);
            time_ms(&mut gpu, &mut |g| {
                indexed_attention_gathered_batch(g, &b, true).expect("gathered")
            })
        };
        let per1k = |ms: f64| ms / r as f64 * 1000.0 * 10.0;
        println!(
            "RESULT {} P={p} R={r} pair_ms={t_pair:.3} single_ms={t_one:.3} inc_ms={t_inc:.3} pair_ms_per_1k_10L={:.3} single_ms_per_1k_10L={:.3} inc_ms_per_1k_10L={:.3} pair_over_single={:.3} pair_over_inc={:.3} pair_rms_rel={:.4} inc_rms_rel={:.4}",
            cap.name, per1k(t_pair), per1k(t_one), per1k(t_inc), t_pair / t_one, t_pair / t_inc, m.rms_rel, mi.rms_rel
        );
        gpu.free_tensor(o1).unwrap();
        gpu.free_tensor(selected).unwrap();
        ag.free(&mut gpu);
    }
}

/// The serve state maps its K/V arenas on demand: a buffer covers the context so far (`end` rows rounded up to the
/// mapping granule), far below `full_capacity` rows. The pair route must take such a call (the kernel reads rows
/// below `end` only) and give the bytes of a full-capacity buffer; a buffer short of `end` rows must be declined.
#[test]
fn pair_takes_kv_buffers_covering_the_context_not_the_capacity() {
    let mut gpu = gpu_for_gate();
    let (p, r) = (4096usize, 64usize);
    let end = p + r;
    let fc = end + 16384;
    let layer = random_layer(end, r, 77);
    let ids = synthetic_lists(p, r, 78, true);
    let full = AttnGpu::new(&mut gpu, &layer, fc);
    let want = run_pair(&mut gpu, &full, &ids, r, p);
    // the same rows in buffers of exactly `end` rows
    let mut tight = AttnGpu::new(&mut gpu, &layer, end);
    tight.full_capacity = fc;
    let selected = upload_raw(&mut gpu, &i32_bytes(&ids[..r * CAP]));
    let out = gpu.zeros(&[r * AH * HD], DType::F32).expect("out");
    {
        let b = tight.batch(&selected, &out, r, p);
        assert_eq!(
            qsa_long_pair_decline(&gpu, &b),
            None,
            "a buffer of `end` rows is declined"
        );
    }
    let got = run_pair(&mut gpu, &tight, &ids, r, p);
    assert_eq!(
        digest(&f32_bytes(&got)),
        digest(&f32_bytes(&want)),
        "output depends on the unread capacity tail of the K/V buffers"
    );
    // one row short of `end`: declined for either buffer
    let mut short = AttnGpu::new(&mut gpu, &layer, end - 1);
    short.full_capacity = fc;
    let b = short.batch(&selected, &out, r, p);
    assert_eq!(
        qsa_long_pair_decline(&gpu, &b),
        Some("operand extent"),
        "a buffer short of `end` rows is admitted"
    );
    gpu.free_tensor(out).unwrap();
    gpu.free_tensor(selected).unwrap();
    short.free(&mut gpu);
    tight.free(&mut gpu);
    full.free(&mut gpu);
}
