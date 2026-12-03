// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Slice 1C of the window design: the hipcc few-row dense entry
//! `verify_rows::rows_x4_window_hip` (kernel
//! `kernels/src/gemv_mq4g256v2_rows_x4_window.gfx1201.hip`, launcher
//! `rdna_compute::window_rows`) against the shipped C1 one-row GEMV and the
//! existing PeaceMaker tile `verify_rows::rows_x4`. Exact gfx1201 only; every
//! test is `#[ignore]`d.
//!
//! * `window_rows_synth_parity_hw` (no model): random MQ4G256V2 weights in the
//!   real layout at the real shapes (K = 2304 and 3072, a group tail and odd
//!   m included), N = 1..=8 columns, 1..=4 parts, random and adversarial
//!   activations; every output bit == the per-row singleton
//!   `Gpu::gemv_mq4g256v2`. Negative control: one flipped activation bit.
//! * `window_rows_real_parity_hw` (typed-XTS artifact): the 193 window use
//!   sites of the real weights (per visit: `[wq, wr, wgate]` if the AWQ
//!   sidecars are shared else singles, `wk`, `wv`, `wo`; plus the LM head), at
//!   N = 1..=8, on random activations and on real hidden-state activations
//!   (the decode taps, FWHT-rotated; `wo` has no real analogue and runs random
//!   only). Each output element must equal the per-row C1 GEMV
//!   (`weight_gemv_prerotated`; the head via the C1 head's `weight_gemv`); the
//!   PM tile is compared too and reported. The first mismatching site and
//!   element is printed and fails the test.
//! * `window_rows_dense_bench_hw`: CORRECT-CLASS wall (host `Instant` around
//!   the 193 launches of a window + one sync, L2 flushed before every pass;
//!   NOT a timing-class measurement and not a timing claim): hipcc entry vs the
//!   PM tile summed over the 193 sites per window, median of >= 20 reps, with
//!   PM-vs-PM and HIP-vs-HIP A/A pairs.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   cargo test --release -p hipfire-arch-inkling2 --test dense_window_hw -- \
//!   --ignored --nocapture --test-threads=1 <name>
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::dspark_body::TAP_ROW;
use hipfire_arch_inkling2::forward_decode_gpu_taps;
use hipfire_dispatch::ops::verify_rows;
use hipfire_runtime::llama::{
    rotate_x_mq_batched_for, weight_gemv, weight_gemv_prerotated, WeightTensor,
};
use oracle::{load_kv, prefill, tokens};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const MAXN: usize = 8;
const FLUSH_BYTES: usize = 192 << 20;

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        f32::from_bits(0x3F80_0000 | (self.next_u32() & 0x7F_FFFF)) - 1.0
    }
    fn signed(&mut self) -> f32 {
        let v = self.unit();
        if self.next_u32() & 1 == 1 {
            -v
        } else {
            v
        }
    }
    fn f16_normal(&mut self, lo: u32, hi: u32, signed: bool) -> u16 {
        let exp = lo + self.next_u32() % (hi - lo + 1);
        let mant = self.next_u32() & 0x3FF;
        let sign = if signed { self.next_u32() & 1 } else { 0 };
        ((sign << 15) | (exp << 10) | mant) as u16
    }
}

fn f32_bytes(d: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding.
    unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, d.len() * 4) }
}

fn up_f32(gpu: &mut Gpu, d: &[f32]) -> GpuTensor {
    let t = gpu.alloc_tensor(&[d.len()], DType::F32).expect("alloc f32");
    gpu.hip.memcpy_htod(&t.buf, f32_bytes(d)).expect("htod f32");
    t
}

fn up_u8(gpu: &mut Gpu, d: &[u8]) -> GpuTensor {
    let t = gpu.alloc_tensor(&[d.len()], DType::Raw).expect("alloc u8");
    gpu.hip.memcpy_htod(&t.buf, d).expect("htod u8");
    t
}

fn poison(gpu: &mut Gpu, t: &GpuTensor, n: usize) {
    let v = vec![0x7FC0_DEADu32; n];
    // SAFETY: u32 has no padding.
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n * 4) };
    gpu.hip.memcpy_htod(&t.buf, b).expect("poison");
}

fn dl(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    // SAFETY: u32 has no padding.
    let b = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    gpu.hip.memcpy_dtoh(b, &t.buf).expect("dtoh");
    out
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<(usize, u32, u32)> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .map(|i| (i, a[i], b[i]))
}

type Part<'a> = (&'a GpuTensor, &'a GpuTensor, usize);

/// Pad `parts` to the four slots `rows_x4*` take (unused slots `m == 0`).
fn four<'a>(parts: &[Part<'a>]) -> [Part<'a>; 4] {
    assert!((1..=4).contains(&parts.len()));
    let none = (parts[0].0, parts[0].1, 0usize);
    let mut p = [none; 4];
    for (s, &q) in p.iter_mut().zip(parts) {
        *s = q;
    }
    p
}

fn ensure_gfx1201(gpu: &Gpu) {
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "dense_window_hw needs exact gfx1201, got {}",
        gpu.arch
    );
}

// ---------------------------------------------------------------------------
// Synthetic parity (no model)
// ---------------------------------------------------------------------------

/// MQ4G256V2 rows: `groups` x 136 B `[sc0:f16][zp0:f16][sc1:f16][zp1:f16]
/// [128 nibble bytes]` per row, sane f16 headers, random nibbles.
fn synth_rows(rows: usize, groups: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = vec![0u8; rows * groups * 136];
    for g in 0..rows * groups {
        let off = g * 136;
        for half in 0..2 {
            let sc = rng.f16_normal(4, 12, false);
            let zp = rng.f16_normal(3, 12, true);
            out[off + 4 * half..off + 4 * half + 2].copy_from_slice(&sc.to_le_bytes());
            out[off + 4 * half + 2..off + 4 * half + 4].copy_from_slice(&zp.to_le_bytes());
        }
        for w in 0..32 {
            let pk = rng.next_u32() ^ (rng.next_u32() << 16);
            out[off + 8 + 4 * w..off + 12 + 4 * w].copy_from_slice(&pk.to_le_bytes());
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum Pat {
    Random(f32),
    Zeros,
    Large,
    Overflow,
    Denormal,
    Ones,
    Alternating,
}

fn synth_x(rows: usize, k: usize, pat: Pat, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..rows * k)
        .map(|i| match pat {
            Pat::Random(s) => rng.signed() * s,
            Pat::Zeros => 0.0,
            Pat::Large => rng.signed() * 3.0e18,
            Pat::Overflow => rng.signed() * 3.0e38,
            Pat::Denormal => f32::from_bits(rng.next_u32() & 0x007F_FFFF),
            Pat::Ones => 1.0,
            Pat::Alternating => {
                if i & 1 == 0 {
                    1.0e7
                } else {
                    -1.0e7
                }
            }
        })
        .collect()
}

/// Per-row singleton `Gpu::gemv_mq4g256v2` of every part's rows into `refs`.
fn singleton_rows(
    gpu: &mut Gpu,
    parts: &[Part<'_>],
    x: &GpuTensor,
    k: usize,
    n: usize,
) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for &(w, y, m) in parts {
        poison(gpu, y, n * m);
        for r in 0..n {
            let xr = x.sub_offset(r * k, k);
            let yr = y.sub_offset(r * m, m);
            gpu.gemv_mq4g256v2(w, &xr, &yr, m, k).expect("singleton");
        }
        gpu.hip.device_synchronize().expect("sync");
        out.push(dl(gpu, y, n * m));
    }
    out
}

#[test]
#[ignore]
fn window_rows_synth_parity_hw() {
    let mut gpu = Gpu::init().expect("gpu");
    ensure_gfx1201(&gpu);
    // (m, k) per real matrix class plus tail / odd / tiny shapes.
    let shapes: &[(usize, usize)] = &[
        (3072, 2304), // wq, wgate
        (1024, 2304), // wk, wv
        (192, 2304),  // wr-like
        (2304, 3072), // wo
        (4097, 2304), // odd m, group tail 1
        (5, 768),     // tiny odd m, tail 3
        (2, 512),
        (7, 1280), // tail 1 after 1 quad
        (1, 256),
    ];
    let pats = [
        Pat::Random(1.0),
        Pat::Random(1.0e-3),
        Pat::Zeros,
        Pat::Large,
        Pat::Overflow,
        Pat::Denormal,
        Pat::Ones,
        Pat::Alternating,
    ];
    let mut checked = 0usize;
    let mut bad = Vec::new();
    for (si, &(m, k)) in shapes.iter().enumerate() {
        // Up to four parts of this (m, k) sharing x; part p has its own weights.
        let max_parts = 4;
        let ws: Vec<GpuTensor> = (0..max_parts)
            .map(|p| {
                let bytes = synth_rows(m, k / 256, 0x1000 + (si * 8 + p) as u64);
                up_u8(&mut gpu, &bytes)
            })
            .collect();
        let ys: Vec<GpuTensor> = (0..max_parts)
            .map(|_| gpu.alloc_tensor(&[MAXN * m], DType::F32).expect("y"))
            .collect();
        let yr: Vec<GpuTensor> = (0..max_parts)
            .map(|_| gpu.alloc_tensor(&[MAXN * m], DType::F32).expect("yr"))
            .collect();
        for (pi, &pat) in pats.iter().enumerate() {
            let xh = synth_x(MAXN, k, pat, 0x9000 + (si * 16 + pi) as u64);
            let x = up_f32(&mut gpu, &xh);
            for n in 1..=MAXN {
                for np in [1usize, 2, 3, 4] {
                    // The same parts for both arms; refs go to a separate y.
                    let ref_parts: Vec<Part<'_>> = (0..np).map(|p| (&ws[p], &yr[p], m)).collect();
                    let refs = singleton_rows(&mut gpu, &ref_parts, &x, k, n);
                    let parts: Vec<Part<'_>> = (0..np).map(|p| (&ws[p], &ys[p], m)).collect();
                    for y in &ys {
                        poison(&mut gpu, y, MAXN * m);
                    }
                    {
                        for y in &ys {
                            poison(&mut gpu, y, MAXN * m);
                        }
                        verify_rows::rows_x4_window_hip(&mut gpu, four(&parts), &x, k, n)
                            .expect("window hip");
                        gpu.hip.device_synchronize().expect("sync");
                        for p in 0..np {
                            let got = dl(&gpu, &ys[p], n * m);
                            checked += n * m;
                            if let Some((i, g, w)) = first_diff(&got, &refs[p]) {
                                bad.push(format!(
                                    "shape m{m} k{k} pat {pat:?} N{n} parts{np}: part {p} row {} elem {} got {g:#010x} want {w:#010x}",
                                    i / m,
                                    i % m
                                ));
                            }
                        }
                    }
                }
            }
            // Negative control: one flipped activation bit must change the output.
            if matches!(pat, Pat::Random(1.0)) {
                let mut xf = xh.clone();
                xf[k + 7] = f32::from_bits(xf[k + 7].to_bits() ^ 0x0040_0000);
                let xt = up_f32(&mut gpu, &xf);
                let refs = singleton_rows(&mut gpu, &[(&ws[0], &yr[0], m)], &x, k, 2);
                poison(&mut gpu, &ys[0], MAXN * m);
                verify_rows::rows_x4_window_hip(&mut gpu, four(&[(&ws[0], &ys[0], m)]), &xt, k, 2)
                    .expect("negative");
                gpu.hip.device_synchronize().expect("sync");
                let got = dl(&gpu, &ys[0], 2 * m);
                assert!(
                    first_diff(&got, &refs[0]).is_some(),
                    "negative control (flipped x bit, shape m{m} k{k}) did not change the output"
                );
                gpu.free_tensor(xt).ok();
            }
            gpu.free_tensor(x).ok();
        }
        for t in ws.into_iter().chain(ys).chain(yr) {
            gpu.free_tensor(t).ok();
        }
    }
    println!(
        "synthetic parity: {checked} output elements compared, {} mismatches",
        bad.len()
    );
    for b in bad.iter().take(20) {
        println!("MISMATCH {b}");
    }
    assert!(bad.is_empty(), "first mismatch: {}", bad[0]);
}

// ---------------------------------------------------------------------------
// Real model: the 193 window use sites
// ---------------------------------------------------------------------------

struct Site<'a> {
    visit: usize,
    name: &'static str,
    ws: Vec<&'a WeightTensor>,
    k: usize,
    head: bool,
}

/// The window's dense/head launches in order: per visit `[wq, wr, wgate]` (the
/// shared-sidecar group, else singles), `wk`, `wv`, `wo`; then the LM head.
fn sites(b: &Inkling2Bundle) -> Vec<Site<'_>> {
    let gw = b.gpu_weights.as_ref().expect("gpu weights");
    let lc = &b.config.loop_cfg;
    let mut out = Vec::new();
    for v in 0..lc.n_slot() {
        let l = &gw.layers[lc.layer_phys(v)];
        let k = l.wq.k;
        if l.qrg_awq_shared {
            out.push(Site {
                visit: v,
                name: "qrg",
                ws: vec![&l.wq, &l.wr, &l.wgate],
                k,
                head: false,
            });
        } else {
            out.push(Site {
                visit: v,
                name: "q",
                ws: vec![&l.wq],
                k,
                head: false,
            });
            out.push(Site {
                visit: v,
                name: "r",
                ws: vec![&l.wr],
                k,
                head: false,
            });
            out.push(Site {
                visit: v,
                name: "gate",
                ws: vec![&l.wgate],
                k,
                head: false,
            });
        }
        out.push(Site {
            visit: v,
            name: "k",
            ws: vec![&l.wk],
            k: l.wk.k,
            head: false,
        });
        out.push(Site {
            visit: v,
            name: "v",
            ws: vec![&l.wv],
            k: l.wv.k,
            head: false,
        });
        out.push(Site {
            visit: v,
            name: "o",
            ws: vec![&l.wo],
            k: l.wo.k,
            head: false,
        });
    }
    out.push(Site {
        visit: usize::MAX,
        name: "head",
        ws: vec![&gw.unembed],
        k: gw.unembed.k,
        head: true,
    });
    out
}

/// `[8, k]` pre-rotated activation rows per distinct k: random, and (k == n_embd)
/// real hidden states rotated by the model's FWHT.
struct Acts {
    random: Vec<(usize, GpuTensor)>,
    real: Vec<(usize, GpuTensor)>,
    /// Unrotated real hidden `[8, e]` (for the head's C1 `weight_gemv`).
    real_hidden: Option<GpuTensor>,
}

fn rand_rows(rows: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..rows * k)
        .map(|i| {
            let s = if i % 97 == 0 { 8.0 } else { 1.0 };
            rng.signed() * s
        })
        .collect()
}

fn build_acts(b: &mut Inkling2Bundle, gpu: &mut Gpu, ks: &[usize]) -> Acts {
    let e = b.config.n_embd;
    // Real hidden states: 2 decode steps x 4 taps = 8 rows.
    prefill(b, gpu, &tokens(48));
    let toks = tokens(52);
    let taps = gpu
        .alloc_tensor(&[2 * TAP_ROW], DType::F32)
        .expect("taps alloc");
    for i in 0..2 {
        let row = GpuTensor {
            buf: taps.buf.byte_view(i * TAP_ROW * 4, TAP_ROW * 4),
            shape: vec![TAP_ROW],
            dtype: DType::F32,
        };
        forward_decode_gpu_taps(b, gpu, toks[48 + i], 48 + i, &row).expect("decode taps");
    }
    let hidden_host = gpu.download_f32(&taps).expect("taps dl");
    assert_eq!(hidden_host.len(), 8 * e, "8 tap rows of n_embd");
    assert!(hidden_host.iter().all(|v| v.is_finite()), "tap rows finite");
    let hidden = up_f32(gpu, &hidden_host);
    let gw = b.gpu_weights.as_ref().expect("gw");
    gpu.ensure_mq_signs().expect("signs");
    let mut random = Vec::new();
    let mut real = Vec::new();
    for &k in ks {
        random.push((k, up_f32(gpu, &rand_rows(MAXN, k, 0xA000 + k as u64))));
        if k == e {
            let xr = gpu.alloc_tensor(&[MAXN * k], DType::F32).expect("xr");
            rotate_x_mq_batched_for(gpu, &gw.unembed, &hidden, &xr, k, MAXN).expect("rotate");
            gpu.scratch.invalidate_x_caches_for(xr.buf.as_ptr());
            real.push((k, xr));
        }
    }
    gpu.free_tensor(taps).ok();
    Acts {
        random,
        real,
        real_hidden: Some(hidden),
    }
}

fn get(v: &[(usize, GpuTensor)], k: usize) -> Option<&GpuTensor> {
    v.iter().find(|(kk, _)| *kk == k).map(|(_, t)| t)
}

/// Per-row C1 for one part: dense = `weight_gemv_prerotated` (the shipped
/// one-row projection), head = the C1 head's `weight_gemv` on the unrotated row.
fn c1_part(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x_rot: &GpuTensor,
    hidden: Option<&GpuTensor>,
    y: &GpuTensor,
    n: usize,
    head: bool,
) {
    for r in 0..n {
        let yr = y.sub_offset(r * w.m, w.m);
        if head {
            let e = w.k;
            let hv = hidden.expect("head hidden").sub_offset(r * e, e);
            weight_gemv(gpu, w, &hv, &yr).expect("c1 head");
        } else {
            let xr = x_rot.sub_offset(r * w.k, w.k);
            weight_gemv_prerotated(gpu, w, &xr, Some(&xr), &yr).expect("c1 dense");
        }
    }
}

fn setup_b() -> (Gpu, Inkling2Bundle) {
    let mut gpu = Gpu::init().expect("gpu");
    ensure_gfx1201(&gpu);
    // Small cache: the sites never touch the KV planes.
    let b = load_kv(&mut gpu, 256, hipfire_arch_inkling2::Inkling2KvCodec::F16);
    (gpu, b)
}

#[test]
#[ignore]
fn window_rows_real_parity_hw() {
    let (mut gpu, mut b) = setup_b();
    let e = b.config.n_embd;
    let mut ks: Vec<usize> = Vec::new();
    for s in sites(&b) {
        if !ks.contains(&s.k) {
            ks.push(s.k);
        }
    }
    println!("n_embd {e}, distinct K {ks:?}");
    let acts = build_acts(&mut b, &mut gpu, &ks);
    let ss = sites(&b);
    println!("window use sites: {}", ss.len());
    assert_eq!(
        ss.len(),
        193,
        "the window has 193 dense/head launches per window"
    );
    let mut elems = 0usize;
    let mut groups = 0usize;
    let mut bad: Vec<String> = Vec::new();
    let mut pm_bad = 0usize;
    {
        for (set, label) in [(&acts.random, "random"), (&acts.real, "real")] {
            for n in 1..=MAXN {
                for s in &ss {
                    let Some(x) = get(set, s.k) else {
                        continue; // real activations exist for k == n_embd only
                    };
                    // Head: C1 reads the unrotated hidden, so the real head pass uses the
                    // real hidden/rotated pair; the random pass has no unrotated pair, so
                    // its head reference is the same per-row GEMV on the prerotated row.
                    let head_real = s.head && label == "real";
                    let ys: Vec<GpuTensor> =
                        s.ws.iter()
                            .map(|w| gpu.alloc_tensor(&[MAXN * w.m], DType::F32).expect("y"))
                            .collect();
                    let yr: Vec<GpuTensor> = ys
                        .iter()
                        .map(|y| gpu.alloc_tensor(&[y.shape[0]], DType::F32).expect("yr"))
                        .collect();
                    let yp: Vec<GpuTensor> = ys
                        .iter()
                        .map(|y| gpu.alloc_tensor(&[y.shape[0]], DType::F32).expect("yp"))
                        .collect();
                    for (w, ((y, r), p)) in s.ws.iter().zip(ys.iter().zip(&yr).zip(&yp)) {
                        poison(&mut gpu, y, MAXN * w.m);
                        poison(&mut gpu, r, MAXN * w.m);
                        poison(&mut gpu, p, MAXN * w.m);
                    }
                    let hip_parts: Vec<Part<'_>> =
                        s.ws.iter()
                            .zip(&ys)
                            .map(|(w, y)| (&w.buf, y, w.m))
                            .collect();
                    verify_rows::rows_x4_window_hip(&mut gpu, four(&hip_parts), x, s.k, n)
                        .expect("window hip");
                    let pm_parts: Vec<Part<'_>> =
                        s.ws.iter()
                            .zip(&yp)
                            .map(|(w, y)| (&w.buf, y, w.m))
                            .collect();
                    verify_rows::rows_x4(&mut gpu, four(&pm_parts), x, s.k, n).expect("pm tile");
                    for (w, y) in s.ws.iter().zip(&yr) {
                        if head_real {
                            c1_part(&mut gpu, w, x, acts.real_hidden.as_ref(), y, n, true);
                        } else {
                            c1_part(&mut gpu, w, x, None, y, n, false);
                        }
                    }
                    gpu.hip.device_synchronize().expect("sync");
                    for (pi, w) in s.ws.iter().enumerate() {
                        let cnt = n * w.m;
                        let got = dl(&gpu, &ys[pi], cnt);
                        let want = dl(&gpu, &yr[pi], cnt);
                        let pm = dl(&gpu, &yp[pi], cnt);
                        elems += cnt;
                        groups += 1;
                        if let Some((i, g, wv)) = first_diff(&got, &want) {
                            bad.push(format!(
                                "{label} N{n} visit {} site {} part {pi} (m {} k {}): row {} elem {} hip {g:#010x} c1 {wv:#010x}",
                                if s.visit == usize::MAX { "head".into() } else { s.visit.to_string() },
                                s.name,
                                w.m,
                                s.k,
                                i / w.m,
                                i % w.m
                            ));
                        }
                        if first_diff(&pm, &want).is_some() {
                            pm_bad += 1;
                        }
                    }
                    for t in ys.into_iter().chain(yr).chain(yp) {
                        gpu.free_tensor(t).ok();
                    }
                }
            }
        }
    }
    // Negative control: a flipped activation bit must change the hipcc output.
    {
        let s = &ss[0];
        let x = get(&acts.random, s.k).expect("x");
        let mut xh = gpu.download_f32(x).expect("dl x");
        let i = s.k + 5;
        xh[i] = f32::from_bits(xh[i].to_bits() ^ 0x0040_0000);
        let xt = up_f32(&mut gpu, &xh);
        let y1 = gpu
            .alloc_tensor(&[MAXN * s.ws[0].m], DType::F32)
            .expect("y1");
        let yr = gpu
            .alloc_tensor(&[MAXN * s.ws[0].m], DType::F32)
            .expect("yr");
        verify_rows::rows_x4_window_hip(
            &mut gpu,
            four(&[(&s.ws[0].buf, &y1, s.ws[0].m)]),
            &xt,
            s.k,
            2,
        )
        .expect("neg hip");
        c1_part(&mut gpu, s.ws[0], x, None, &yr, 2, false);
        gpu.hip.device_synchronize().expect("sync");
        let m = s.ws[0].m;
        assert!(
            first_diff(&dl(&gpu, &y1, 2 * m), &dl(&gpu, &yr, 2 * m)).is_some(),
            "negative control did not change the output"
        );
        println!(
            "negative control (one flipped activation bit): output differs from C1 as required"
        );
    }
    println!(
        "real parity: {elems} output elements over {} sites x N 1..=8 x (random|real); hipcc != C1 on {} part-groups; PM tile != C1 on {pm_bad} of {} part-groups",
        ss.len(),
        bad.len(),
        groups
    );
    for m in bad.iter().take(20) {
        println!("MISMATCH {m}");
    }
    assert!(bad.is_empty(), "first mismatching site: {}", bad[0]);
}

// ---------------------------------------------------------------------------
// Bench: correct-class wall, hipcc entry vs the PM tile over the 193 sites
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Pm,
    /// The hipcc entry (`verify_rows::rows_x4_window_hip`).
    Hip,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[test]
#[ignore]
fn window_rows_dense_bench_hw() {
    let (mut gpu, mut b) = setup_b();
    let mut ks: Vec<usize> = Vec::new();
    for s in sites(&b) {
        if !ks.contains(&s.k) {
            ks.push(s.k);
        }
    }
    let acts = build_acts(&mut b, &mut gpu, &ks);
    let ss = sites(&b);
    assert_eq!(ss.len(), 193);
    // One y per part per site (distinct, like the window's arena outputs).
    let ys: Vec<Vec<GpuTensor>> = ss
        .iter()
        .map(|s| {
            s.ws.iter()
                .map(|w| gpu.alloc_tensor(&[MAXN * w.m], DType::F32).expect("y"))
                .collect()
        })
        .collect();
    let flush = gpu.alloc_tensor(&[FLUSH_BYTES], DType::Raw).expect("flush");
    let reps: usize = std::env::var("DENSE_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25);
    assert!(reps >= 20, "median of >= 20 reps");
    type Class = (&'static str, Box<dyn Fn(&Site<'_>) -> bool>);
    let classes: [Class; 6] = [
        ("ALL 193", Box::new(|_| true)),
        (
            "qrg (q,r,gate)",
            Box::new(|s| matches!(s.name, "qrg" | "q" | "r" | "gate")),
        ),
        ("k", Box::new(|s| s.name == "k")),
        ("v", Box::new(|s| s.name == "v")),
        ("o", Box::new(|s| s.name == "o")),
        ("head", Box::new(|s| s.head)),
    ];
    {
        for n in [8usize, 4, 2] {
            for (cname, pred) in &classes {
                let sel: Vec<usize> = (0..ss.len()).filter(|&i| pred(&ss[i])).collect();
                let pass = |gpu: &mut Gpu, arm: Arm| -> f64 {
                    gpu.hip.memset(&flush.buf, 0, FLUSH_BYTES).expect("flush");
                    gpu.hip.device_synchronize().expect("sync");
                    let t0 = Instant::now();
                    for &i in &sel {
                        let s = &ss[i];
                        let x = get(&acts.random, s.k).expect("x");
                        let parts: Vec<Part<'_>> =
                            s.ws.iter()
                                .zip(&ys[i])
                                .map(|(w, y)| (&w.buf, y, w.m))
                                .collect();
                        match arm {
                            Arm::Pm => {
                                verify_rows::rows_x4(gpu, four(&parts), x, s.k, n).expect("pm")
                            }
                            Arm::Hip => {
                                verify_rows::rows_x4_window_hip(gpu, four(&parts), x, s.k, n)
                                    .expect("hip")
                            }
                        }
                    }
                    gpu.hip.device_synchronize().expect("sync");
                    t0.elapsed().as_secs_f64() * 1e3
                };
                for _ in 0..3 {
                    pass(&mut gpu, Arm::Pm);
                    pass(&mut gpu, Arm::Hip);
                }
                let (mut pm1, mut pm2, mut h1, mut h2) = (vec![], vec![], vec![], vec![]);
                for r in 0..reps {
                    // ABBA / BAAB alternation so slow drift and order effects cancel.
                    if r % 2 == 0 {
                        pm1.push(pass(&mut gpu, Arm::Pm));
                        h1.push(pass(&mut gpu, Arm::Hip));
                        h2.push(pass(&mut gpu, Arm::Hip));
                        pm2.push(pass(&mut gpu, Arm::Pm));
                    } else {
                        h1.push(pass(&mut gpu, Arm::Hip));
                        pm1.push(pass(&mut gpu, Arm::Pm));
                        pm2.push(pass(&mut gpu, Arm::Pm));
                        h2.push(pass(&mut gpu, Arm::Hip));
                    }
                }
                let (m_pm1, m_pm2, m_h1, m_h2) = (
                    median(&mut pm1),
                    median(&mut pm2),
                    median(&mut h1),
                    median(&mut h2),
                );
                let pm = 0.5 * (m_pm1 + m_pm2);
                let hip = 0.5 * (m_h1 + m_h2);
                println!(
                "BENCH(correct-class wall, non-timing) N{n} {cname:<15} sites {:>3}: PM {pm:8.3} ms (A/A {m_pm1:.3}/{m_pm2:.3}, d {:+.3})  HIP {hip:8.3} ms (A/A {m_h1:.3}/{m_h2:.3}, d {:+.3})  Delta(HIP-PM) {:+.3} ms  reps {reps}",
                sel.len(),
                m_pm2 - m_pm1,
                m_h2 - m_h1,
                hip - pm,
            );
            }
        }
    }
}

/// GPU kernel time source for [`window_rows_dense_bench_hw`]'s numbers: the same
/// passes with no host timing, to run under `rocprofv3 --kernel-trace` (the
/// per-kernel durations exclude the host launch gaps that dominate the wall
/// above). Per section `N`, in this order: 3 warm (PM, HIP) pass pairs,
/// then `reps` ABBA / BAAB rounds of `PM1, HIP1, HIP2, PM2` (even rounds) or
/// `HIP1, PM1, PM2, HIP2` (odd rounds); one pass = the 193 launches of a window.
/// Env: `DENSE_TRACE_N` (default 8,4,2), `DENSE_BENCH_REPS` (default 25).
#[test]
#[ignore]
fn window_rows_dense_trace_hw() {
    let (mut gpu, mut b) = setup_b();
    let mut ks: Vec<usize> = Vec::new();
    for s in sites(&b) {
        if !ks.contains(&s.k) {
            ks.push(s.k);
        }
    }
    let acts = build_acts(&mut b, &mut gpu, &ks);
    let ss = sites(&b);
    assert_eq!(ss.len(), 193);
    let ys: Vec<Vec<GpuTensor>> = ss
        .iter()
        .map(|s| {
            s.ws.iter()
                .map(|w| gpu.alloc_tensor(&[MAXN * w.m], DType::F32).expect("y"))
                .collect()
        })
        .collect();
    let flush = gpu.alloc_tensor(&[FLUSH_BYTES], DType::Raw).expect("flush");
    let list = |name: &str, d: &str| -> Vec<usize> {
        std::env::var(name)
            .unwrap_or_else(|_| d.into())
            .split(',')
            .map(|v| v.parse().expect(name))
            .collect()
    };
    let reps: usize = std::env::var("DENSE_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25);
    assert!(reps >= 20, "median of >= 20 reps");
    {
        for n in list("DENSE_TRACE_N", "8,4,2") {
            let pass = |gpu: &mut Gpu, arm: Arm| {
                gpu.hip.memset(&flush.buf, 0, FLUSH_BYTES).expect("flush");
                gpu.hip.device_synchronize().expect("sync");
                for (i, s) in ss.iter().enumerate() {
                    let x = get(&acts.random, s.k).expect("x");
                    let parts: Vec<Part<'_>> =
                        s.ws.iter()
                            .zip(&ys[i])
                            .map(|(w, y)| (&w.buf, y, w.m))
                            .collect();
                    match arm {
                        Arm::Pm => verify_rows::rows_x4(gpu, four(&parts), x, s.k, n).expect("pm"),
                        Arm::Hip => verify_rows::rows_x4_window_hip(gpu, four(&parts), x, s.k, n)
                            .expect("hip"),
                    }
                }
                gpu.hip.device_synchronize().expect("sync");
            };
            println!("TRACE_SECTION N {n} reps {reps} sites {}", ss.len());
            for _ in 0..3 {
                pass(&mut gpu, Arm::Pm);
                pass(&mut gpu, Arm::Hip);
            }
            for r in 0..reps {
                if r % 2 == 0 {
                    pass(&mut gpu, Arm::Pm);
                    pass(&mut gpu, Arm::Hip);
                    pass(&mut gpu, Arm::Hip);
                    pass(&mut gpu, Arm::Pm);
                } else {
                    pass(&mut gpu, Arm::Hip);
                    pass(&mut gpu, Arm::Pm);
                    pass(&mut gpu, Arm::Pm);
                    pass(&mut gpu, Arm::Hip);
                }
            }
        }
    }
}

// Planted negatives: test-only mechanism faults on the hipcc entry's operands
// (one row short; swapped part order). Each must make the bitwise parity check
// against per-row C1 FAIL.
#[test]
#[ignore]
fn window_rows_planted_faults_hw() {
    let mut gpu = Gpu::init().expect("gpu");
    ensure_gfx1201(&gpu);
    let (m, k, n) = (1024usize, 2304usize, 8usize);
    let ws: Vec<GpuTensor> = (0..2)
        .map(|p| {
            let bytes = synth_rows(m, k / 256, 0x7700 + p as u64);
            up_u8(&mut gpu, &bytes)
        })
        .collect();
    let ys: Vec<GpuTensor> = (0..2)
        .map(|_| gpu.alloc_tensor(&[MAXN * m], DType::F32).expect("y"))
        .collect();
    let yr: Vec<GpuTensor> = (0..2)
        .map(|_| gpu.alloc_tensor(&[MAXN * m], DType::F32).expect("yr"))
        .collect();
    let xh = synth_x(MAXN, k, Pat::Random(1.0), 0x7711);
    let x = up_f32(&mut gpu, &xh);
    let ref_parts: Vec<Part<'_>> = (0..2).map(|p| (&ws[p], &yr[p], m)).collect();
    let refs = singleton_rows(&mut gpu, &ref_parts, &x, k, n);
    let run = |gpu: &mut Gpu, parts: [Part<'_>; 2], rows: usize| -> Vec<Vec<u32>> {
        for y in &ys {
            poison(gpu, y, MAXN * m);
        }
        let [a, b] = parts;
        verify_rows::rows_x4_window_hip(gpu, four(&[a, b]), &x, k, rows).expect("hip");
        gpu.hip.device_synchronize().expect("sync");
        ys.iter().map(|y| dl(gpu, y, n * m)).collect()
    };
    // Control: the unfaulted entry matches C1 bit for bit.
    let good = run(&mut gpu, [(&ws[0], &ys[0], m), (&ws[1], &ys[1], m)], n);
    for p in 0..2 {
        assert!(
            first_diff(&good[p], &refs[p]).is_none(),
            "control part {p} must match C1"
        );
    }
    // Fault 1: one row short (the last row stays unwritten).
    let short = run(&mut gpu, [(&ws[0], &ys[0], m), (&ws[1], &ys[1], m)], n - 1);
    assert!(
        (0..2).any(|p| first_diff(&short[p], &refs[p]).is_some()),
        "planted short-row fault was not detected"
    );
    // Fault 2: the two parts' weights swapped against their outputs.
    let swapped = run(&mut gpu, [(&ws[1], &ys[0], m), (&ws[0], &ys[1], m)], n);
    assert!(
        (0..2).all(|p| first_diff(&swapped[p], &refs[p]).is_some()),
        "planted swapped-part fault was not detected"
    );
    println!("planted faults: short-row and swapped-part both fail the parity check as required");
}
