// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (gfx11 / gfx12) for the Inkling-2 blocked-prefill hi/lo-F16 WMMA projections
//! (`rdna_compute::inkling2_hilo`) at the model's shapes, against f64 references:
//!
//! * `inkling2_gemm_hilo_f32`: controller down (64 x 4608, three problems), dynamic conv
//!   taps (32 x 2304, two problems sharing x), sinks (24 x 2304, ragged M); rows 1, 37,
//!   300, 512. Error bar: `|y - ref| <= 1e-5 * sum_k |w x|` (F32 class; the worst normalised
//!   error is printed beside a sequential CPU F32 sum's for scale);
//! * `inkling2_control_up_blend_hilo`: gain/forget (2304 x 64, three problems) and the
//!   blend tail against an f64 controller tail;
//! * no write past the output, bitwise run-to-run, and refused shapes;
//! * information: median ms per launch at 512 rows.
//!
//! Operands span magnitudes (a few at 3e-6 and at 900) so the lo plane's pre-scale and the
//! hi plane's range both matter.
//!
//! `#[ignore]`d: needs a gfx11 (gfx1100 / gfx1151) or gfx12 GPU, and skips on any other card.
//! Per card the gate is the card's own: the one-row launch is bitwise row 0 of the tiled launch
//! *on that card*, not bitwise the other generation's. Besides the F64 bar, each GEMM shape is
//! compared with the F32 rows primitive (`ink_pf_gemv_f32_rows`, the row-exact control) and its
//! time, and `inkling2_hilo_chain_vs_rows_hw` times the whole controller chain against the
//! rows chain, printing which primitive wins per shape. Router (gfx11 only):
//! `inkling2_router_f16_set_hw` (see its comments; set `INKLING2_ROUTER_CAPTURE` to a captured
//! Mini router file for the real-row arm).
//!
//! Run explicitly (through the GPU fabric):
//!
//!   cargo test -p rdna-compute --release --test inkling2_hilo_hw -- --ignored --nocapture

use rdna_compute::inkling2_hilo::{Inkling2HiloBlend, Inkling2HiloGemm};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const SENTINEL: u32 = 0x7fc0_dead;

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32 as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = self.unit();
                match i % 97 {
                    0 => v * 3.0e-6,
                    1 => v * 900.0 * scale.min(1.0),
                    _ => v * scale,
                }
            })
            .collect()
    }
}

fn up(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload")
}

/// Round to F16 and widen back: the values the compact backing holds.
fn widen_f16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

/// Upload `v` (already F16-representable) as the compact F16 backing.
fn up_h16(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    let bits: Vec<u16> = v
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    gpu.upload_f16_bits(&bits, &[v.len()]).expect("upload f16")
}

fn sentinel(gpu: &mut Gpu, n: usize) -> GpuTensor {
    up(gpu, &vec![f32::from_bits(SENTINEL); n])
}

fn median_ms(gpu: &mut Gpu, mut f: impl FnMut(&mut Gpu)) -> f64 {
    let mut samples = Vec::new();
    for round in 0..12 {
        let t = Instant::now();
        for _ in 0..20 {
            f(gpu);
        }
        gpu.hip.device_synchronize().unwrap();
        if round >= 2 {
            samples.push(t.elapsed().as_secs_f64() * 1e3 / 20.0);
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

/// (f64 dot, sum |w x|, sequential F32 dot) of row `r` of x against row `o` of w.
fn dot(w: &[f32], x: &[f32], o: usize, r: usize, k: usize) -> (f64, f64, f32) {
    let (wr, xr) = (&w[o * k..(o + 1) * k], &x[r * k..(r + 1) * k]);
    let mut d = 0f64;
    let mut a = 0f64;
    let mut s = 0f32;
    for (&p, &q) in wr.iter().zip(xr) {
        d += f64::from(p) * f64::from(q);
        a += (f64::from(p) * f64::from(q)).abs();
        s += p * q;
    }
    (d, a, s)
}

/// `problems` independent (w, x) pairs (x shared when `shared_x`) of `[m, k]` x `[n, k]`.
fn gemm_case(
    gpu: &mut Gpu,
    g: &mut Lcg,
    problems: usize,
    m: usize,
    k: usize,
    n: usize,
    shared_x: bool,
    time: bool,
    w16: bool,
) {
    let ws: Vec<Vec<f32>> = (0..problems).map(|_| g.vec(m * k, 0.03)).collect();
    let xs: Vec<Vec<f32>> = (0..problems)
        .map(|p| {
            if shared_x && p > 0 {
                Vec::new()
            } else {
                g.vec(n * k, 1.5)
            }
        })
        .collect();
    // `w16`: the compact F16 backing (the weights are rounded to F16 first, so the F32 references and
    // the F32 rows control see the same values).
    let ws: Vec<Vec<f32>> = if w16 {
        ws.iter().map(|w| widen_f16(w)).collect()
    } else {
        ws
    };
    let wt: Vec<GpuTensor> = ws
        .iter()
        .map(|w| if w16 { up_h16(gpu, w) } else { up(gpu, w) })
        .collect();
    let wr: Vec<GpuTensor> = if w16 {
        ws.iter().map(|w| up(gpu, w)).collect()
    } else {
        Vec::new()
    };
    let wrow = |p: usize| if w16 { &wr[p] } else { &wt[p] };
    let xt: Vec<GpuTensor> = xs
        .iter()
        .filter(|x| !x.is_empty())
        .map(|x| up(gpu, x))
        .collect();
    let yt: Vec<GpuTensor> = (0..problems).map(|_| sentinel(gpu, n * m + m)).collect();
    let xi = |p: usize| if shared_x { 0 } else { p };
    let probs: Vec<Inkling2HiloGemm<'_>> = (0..problems)
        .map(|p| Inkling2HiloGemm {
            w: &wt[p],
            x: &xt[xi(p)],
            y: &yt[p],
        })
        .collect();
    gpu.inkling2_gemm_hilo_f32(&probs, m, k, n)
        .expect("hilo gemm");
    gpu.hip.device_synchronize().expect("sync");
    let first: Vec<Vec<f32>> = yt.iter().map(|y| gpu.download_f32(y).unwrap()).collect();
    // Run to run: bitwise.
    gpu.inkling2_gemm_hilo_f32(&probs, m, k, n)
        .expect("hilo gemm");
    gpu.hip.device_synchronize().expect("sync");
    let (mut worst, mut worst_f32) = (0f64, 0f64);
    for p in 0..problems {
        let again = gpu.download_f32(&yt[p]).unwrap();
        let x = &xs[xi(p)];
        for (i, (a, b)) in first[p].iter().zip(&again).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "m {m} k {k} n {n} p {p}: run-to-run differs at {i}"
            );
        }
        for (i, v) in first[p].iter().enumerate().skip(n * m) {
            assert_eq!(
                v.to_bits(),
                SENTINEL,
                "m {m} k {k} n {n} p {p}: wrote past the output at {i}"
            );
        }
        for r in 0..n {
            for o in 0..m {
                let (d, a, s) = dot(&ws[p], x, o, r, k);
                let got = f64::from(first[p][r * m + o]);
                let e = (got - d).abs() / a.max(1e-30);
                assert!(
                    e <= 1e-5,
                    "m {m} k {k} n {n} p {p} row {r} out {o}: {got} vs f64 {d} (normalised error {e:.2e})"
                );
                worst = worst.max(e);
                worst_f32 = worst_f32.max((f64::from(s) - d).abs() / a.max(1e-30));
            }
        }
    }
    // The F32 rows control (singleton arithmetic, `ink_pf_gemv_f32_rows`): the hi/lo result agrees
    // with it to the F32-class bar; its own error against f64 is printed for scale.
    let ry: Vec<GpuTensor> = (0..problems).map(|_| sentinel(gpu, n * m)).collect();
    for p in 0..problems {
        rows_control(gpu, wrow(p), &xt[xi(p)], &ry[p], m, k, n);
    }
    gpu.hip.device_synchronize().expect("sync");
    let (mut worst_rows, mut worst_vs) = (0f64, 0f64);
    for p in 0..problems {
        let r = gpu.download_f32(&ry[p]).unwrap();
        let x = &xs[xi(p)];
        for ri in 0..n {
            for o in 0..m {
                let (d, a, _) = dot(&ws[p], x, o, ri, k);
                let rv = f64::from(r[ri * m + o]);
                worst_rows = worst_rows.max((rv - d).abs() / a.max(1e-30));
                let e = (f64::from(first[p][ri * m + o]) - rv).abs() / a.max(1e-30);
                assert!(
                    e <= 2e-5,
                    "m {m} k {k} n {n} p {p} row {ri} out {o}: hilo vs rows {e:.2e}"
                );
                worst_vs = worst_vs.max(e);
            }
        }
    }
    eprintln!(
        "    rows control: worst vs f64 {worst_rows:.2e}; worst |hilo - rows| / sum|wx| {worst_vs:.2e}"
    );
    eprintln!(
        "gemm  P {problems} m {m:5} k {k:5} n {n:4}: worst |y - f64| / sum|wx| {worst:.2e} (sequential F32 {worst_f32:.2e})"
    );
    if time {
        let ms = median_ms(gpu, |gg| {
            gg.inkling2_gemm_hilo_f32(&probs, m, k, n).unwrap()
        });
        let ms_rows = median_ms(gpu, |gg| {
            for p in 0..problems {
                rows_control(gg, wrow(p), &xt[xi(p)], &ry[p], m, k, n);
            }
        });
        eprintln!(
            "    ms per launch: hilo {ms:.4} vs F32 rows {ms_rows:.4} ({:.2}x) -> use {}",
            ms_rows / ms,
            if ms < ms_rows { "hilo" } else { "rows" }
        );
    }
    drop(probs);
    for t in wt.into_iter().chain(wr).chain(xt).chain(yt).chain(ry) {
        gpu.free_tensor(t).unwrap();
    }
}

fn blend_case(
    gpu: &mut Gpu,
    g: &mut Lcg,
    problems: usize,
    m: usize,
    k: usize,
    n: usize,
    time: bool,
) {
    let gw: Vec<Vec<f32>> = (0..problems)
        .map(|_| widen_f16(&g.vec(m * k, 0.05)))
        .collect();
    let fw: Vec<Vec<f32>> = (0..problems)
        .map(|_| widen_f16(&g.vec(m * k, 0.05)))
        .collect();
    let gs: Vec<Vec<f32>> = (0..problems).map(|_| g.vec(n * k, 4.0)).collect();
    let curs: Vec<Vec<f32>> = (0..problems).map(|_| g.vec(n * m, 2.0)).collect();
    let msgs: Vec<Vec<f32>> = (0..problems).map(|_| g.vec(n * m, 2.0)).collect();
    let gwt: Vec<GpuTensor> = gw.iter().map(|v| up_h16(gpu, v)).collect();
    let fwt: Vec<GpuTensor> = fw.iter().map(|v| up_h16(gpu, v)).collect();
    let gt: Vec<GpuTensor> = gs.iter().map(|v| up(gpu, v)).collect();
    let ct: Vec<GpuTensor> = curs.iter().map(|v| up(gpu, v)).collect();
    let mt: Vec<GpuTensor> = msgs.iter().map(|v| up(gpu, v)).collect();
    let ot: Vec<GpuTensor> = (0..problems).map(|_| sentinel(gpu, n * m + m)).collect();
    let probs: Vec<Inkling2HiloBlend<'_>> = (0..problems)
        .map(|p| Inkling2HiloBlend {
            gain_w: &gwt[p],
            forget_w: &fwt[p],
            g: &gt[p],
            cur: &ct[p],
            msg: &mt[p],
            out: &ot[p],
        })
        .collect();
    gpu.inkling2_control_up_blend_hilo(&probs, m, k, n)
        .expect("blend");
    gpu.hip.device_synchronize().expect("sync");
    let mut worst = 0f64;
    for p in 0..problems {
        let out = gpu.download_f32(&ot[p]).unwrap();
        for (i, v) in out.iter().enumerate().skip(n * m) {
            assert_eq!(
                v.to_bits(),
                SENTINEL,
                "blend m {m} n {n} p {p}: wrote past the output at {i}"
            );
        }
        for r in 0..n {
            for o in 0..m {
                let (a, aa, _) = dot(&gw[p], &gs[p], o, r, k);
                let (f, fa, _) = dot(&fw[p], &gs[p], o, r, k);
                let i = r * m + o;
                let (c, ms) = (f64::from(curs[p][i]), f64::from(msgs[p][i]));
                let want = c - f.tanh() * c + a.tanh() * ms;
                // tanh' <= 1: the projection error bar carries through, plus F32 rounding of the tail.
                let bar = 1e-5 * (fa * c.abs() + aa * ms.abs())
                    + 4e-7 * (c.abs() + ms.abs() + want.abs());
                let got = f64::from(out[i]);
                assert!(
                    (got - want).abs() <= bar,
                    "blend m {m} k {k} n {n} p {p} row {r} out {o}: {got} vs f64 {want} (bar {bar:.2e})"
                );
                worst = worst.max((got - want).abs() / bar);
            }
        }
    }
    eprintln!("blend P {problems} m {m:5} k {k:5} n {n:4}: worst error / bar {worst:.3}");
    if time {
        let ms = median_ms(gpu, |gg| {
            gg.inkling2_control_up_blend_hilo(&probs, m, k, n).unwrap()
        });
        eprintln!("    ms per launch {ms:.4}");
    }
    drop(probs);
    for t in gwt
        .into_iter()
        .chain(fwt)
        .chain(gt)
        .chain(ct)
        .chain(mt)
        .chain(ot)
    {
        gpu.free_tensor(t).unwrap();
    }
}

#[test]
#[ignore = "needs a gfx11 or gfx12 GPU"]
fn inkling2_hilo_projections_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !wmma_ok(&gpu) {
        eprintln!("skip: {} has no wave32 WMMA", gpu.arch);
        return;
    }
    eprintln!("arch {}", gpu.arch);
    let mut g = Lcg(0x1d10_6e44);
    // Controller down (compact F16 weights): three controllers per launch.
    for n in [1, 37, 512] {
        gemm_case(&mut gpu, &mut g, 3, 64, 4608, n, false, n == 512, true);
    }
    // The 32-row tiling (m >= 64) off its tile grid: ragged M and N, one split-K wave.
    gemm_case(&mut gpu, &mut g, 2, 80, 256, 45, false, false, false);
    gemm_case(&mut gpu, &mut g, 2, 80, 256, 45, false, false, true);
    // Dynamic conv taps (K and V share the normed input on SWA-free layers) and sinks.
    gemm_case(&mut gpu, &mut g, 2, 32, 2304, 512, true, true, false);
    gemm_case(&mut gpu, &mut g, 2, 32, 2304, 300, false, false, false);
    gemm_case(&mut gpu, &mut g, 1, 24, 2304, 1, false, false, false);
    gemm_case(&mut gpu, &mut g, 1, 24, 2304, 512, false, true, false);
    // M <= 32 at every row count that matters: n == 1 (decode, r1), ragged column tiles.
    gemm_case(&mut gpu, &mut g, 2, 32, 2304, 1, false, false, false);
    gemm_case(&mut gpu, &mut g, 1, 16, 512, 5, false, false, false);
    gemm_case(&mut gpu, &mut g, 1, 24, 2304, 17, false, false, false);
    gemm_case(&mut gpu, &mut g, 1, 16, 512, 5, false, false, true);
    gemm_case(&mut gpu, &mut g, 1, 24, 2304, 17, false, false, true);
    // Controller gain/forget (compact F16 weights) + blend.
    for n in [1, 37, 512] {
        blend_case(&mut gpu, &mut g, 3, 2304, 64, n, n == 512);
    }
    blend_case(&mut gpu, &mut g, 1, 2304, 64, 300, false);

    // Refused, never mis-launched.
    let t = gpu.alloc_tensor(&[64 * 64], DType::F32).unwrap();
    let p = || Inkling2HiloGemm {
        w: &t,
        x: &t,
        y: &t,
    };
    assert!(
        gpu.inkling2_gemm_hilo_f32(&[p()], 8, 24, 8).is_err(),
        "k % 16 != 0"
    );
    assert!(
        gpu.inkling2_gemm_hilo_f32(&[], 16, 16, 16).is_err(),
        "no problems"
    );
    assert!(
        gpu.inkling2_gemm_hilo_f32(&[p(), p(), p(), p(), p()], 16, 16, 16)
            .is_err(),
        "five problems"
    );
    assert!(
        gpu.inkling2_gemm_hilo_f32(&[p()], 64, 64, 100).is_err(),
        "short operands"
    );
    gpu.free_tensor(t).unwrap();
    // The controller backing is F16 only for the blend, and a launch never mixes weight formats.
    let th = up_h16(&mut gpu, &vec![0.0f32; 64 * 64]);
    // (operand extents are checked after the weight format, so the shape is irrelevant here)
    fn blend<'a>(gw: &'a GpuTensor, fw: &'a GpuTensor) -> Inkling2HiloBlend<'a> {
        Inkling2HiloBlend {
            gain_w: gw,
            forget_w: fw,
            g: gw,
            cur: gw,
            msg: gw,
            out: gw,
        }
    }
    let tf = gpu.alloc_tensor(&[64 * 64], DType::F32).unwrap();
    assert!(
        gpu.inkling2_control_up_blend_hilo(&[blend(&tf, &tf)], 64, 64, 1)
            .is_err(),
        "F32 gain / forget"
    );
    assert!(
        gpu.inkling2_control_up_blend_hilo(&[blend(&th, &tf)], 64, 64, 1)
            .is_err(),
        "mixed gain / forget formats"
    );
    let mixed = [
        Inkling2HiloGemm {
            w: &th,
            x: &tf,
            y: &tf,
        },
        Inkling2HiloGemm {
            w: &tf,
            x: &tf,
            y: &tf,
        },
    ];
    assert!(
        gpu.inkling2_gemm_hilo_f32(&mixed, 64, 64, 1).is_err(),
        "mixed weight formats in one launch"
    );
    drop(mixed);
    gpu.free_tensor(th).unwrap();
    gpu.free_tensor(tf).unwrap();
}

/// The one-row (decode) launch of `inkling2_gemm_hilo_f32` writes, bit for bit, row 0 of
/// the tiled launch over two rows (the same WMMA chains and wave-ordered sums).
fn gemm_one_row_case(gpu: &mut Gpu, g: &mut Lcg, problems: usize, m: usize, k: usize, w16: bool) {
    let ws: Vec<GpuTensor> = (0..problems)
        .map(|_| {
            let w = g.vec(m * k, 0.03);
            if w16 {
                up_h16(gpu, &widen_f16(&w))
            } else {
                up(gpu, &w)
            }
        })
        .collect();
    let xs: Vec<GpuTensor> = (0..problems).map(|_| up(gpu, &g.vec(2 * k, 1.5))).collect();
    let y2: Vec<GpuTensor> = (0..problems).map(|_| sentinel(gpu, 2 * m)).collect();
    let y1: Vec<GpuTensor> = (0..problems).map(|_| sentinel(gpu, 2 * m)).collect();
    fn probs<'a>(
        ws: &'a [GpuTensor],
        xs: &'a [GpuTensor],
        ys: &'a [GpuTensor],
    ) -> Vec<Inkling2HiloGemm<'a>> {
        ws.iter()
            .zip(xs)
            .zip(ys)
            .map(|((w, x), y)| Inkling2HiloGemm { w, x, y })
            .collect()
    }
    let (p2, p1) = (probs(&ws, &xs, &y2), probs(&ws, &xs, &y1));
    gpu.inkling2_gemm_hilo_f32(&p2, m, k, 2).expect("two rows");
    gpu.inkling2_gemm_hilo_f32(&p1, m, k, 1).expect("one row");
    gpu.hip.device_synchronize().expect("sync");
    for p in 0..problems {
        let (a, b) = (
            gpu.download_f32(&y2[p]).unwrap(),
            gpu.download_f32(&y1[p]).unwrap(),
        );
        for o in 0..m {
            assert_eq!(
                a[o].to_bits(),
                b[o].to_bits(),
                "gemm P {problems} m {m} k {k} p {p}: one row differs at {o}"
            );
        }
        assert!(
            b[m..].iter().all(|v| v.to_bits() == SENTINEL),
            "gemm m {m}: one row wrote past its output"
        );
    }
    let ms = median_ms(gpu, |gg| gg.inkling2_gemm_hilo_f32(&p1, m, k, 1).unwrap());
    eprintln!(
        "gemm  P {problems} m {m:5} k {k:5} n 1 ({}): bitwise row 0 of n 2; ms per launch {ms:.4}",
        if w16 { "F16 weights" } else { "F32 weights" }
    );
    drop((p1, p2));
    for t in ws.into_iter().chain(xs).chain(y2).chain(y1) {
        gpu.free_tensor(t).unwrap();
    }
}

#[test]
#[ignore = "needs a gfx11 or gfx12 GPU"]
fn inkling2_hilo_one_row_bitwise_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !wmma_ok(&gpu) {
        eprintln!("skip: {} has no wave32 WMMA", gpu.arch);
        return;
    }
    eprintln!("arch {}", gpu.arch);
    let mut g = Lcg(0x51ce_0001);
    // Controller down (three and one per launch), dynamic taps, sinks, ragged M / one wave.
    for w16 in [false, true] {
        for &(p, m, k) in &[
            (3, 64, 4608),
            (1, 64, 4608),
            (2, 32, 2304),
            (1, 24, 2304),
            (1, 80, 256),
            (4, 40, 4096),
        ] {
            gemm_one_row_case(&mut gpu, &mut g, p, m, k, w16);
        }
    }
}

// ---------------------------------------------------------------------------
// Control chain: hi/lo projections vs the F32 rows primitive, per shape.
// ---------------------------------------------------------------------------

impl Lcg {
    /// Plain uniform values in `[-scale, scale]` (no outliers): realistic gate / activation rows.
    fn plain(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

/// The singleton-arithmetic F32 rows primitive the blocked row-exact mode runs
/// (`ink_pf_gemv_f32_rows` of `hipfire-arch-inkling2`, copied verbatim): the control the hi/lo
/// kernels must beat to stay.
const ROWS_SRC: &str = r#"
#include <hip/hip_runtime.h>
#define PF_GR 8
extern "C" __global__ void ink_pf_gemv_f32_rows(
    const float* __restrict__ A,
    const float* __restrict__ x, int x_ld,
    float* __restrict__ y, int y_ld,
    int M, int K, int rows)
{
    extern __shared__ float sdata[];
    const int m = blockIdx.x;
    const int r0 = blockIdx.y * PF_GR;
    const int t = threadIdx.x;
    const int bs = blockDim.x;
    if (m >= M) return;
    float sum[PF_GR];
#pragma unroll
    for (int rr = 0; rr < PF_GR; ++rr) sum[rr] = 0.0f;
    for (int k = t; k < K; k += bs) {
        const float a = A[m * K + k];
#pragma unroll
        for (int rr = 0; rr < PF_GR; ++rr) {
            if (r0 + rr < rows) sum[rr] += a * x[(size_t)(r0 + rr) * x_ld + k];
        }
    }
#pragma unroll
    for (int rr = 0; rr < PF_GR; ++rr) sdata[rr * bs + t] = sum[rr];
    __syncthreads();
    for (int s = bs / 2; s > 0; s >>= 1) {
        if (t < s) {
#pragma unroll
            for (int rr = 0; rr < PF_GR; ++rr) sdata[rr * bs + t] += sdata[rr * bs + t + s];
        }
        __syncthreads();
    }
    if (t < PF_GR && r0 + t < rows) y[(size_t)(r0 + t) * y_ld + m] = sdata[t * bs];
}
"#;

/// `y [rows, m] = x [rows, k] . w^T` with the F32 rows primitive.
fn rows_control(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
) {
    gpu.ensure_kernel_public("inkling2_hilo_test_rows", ROWS_SRC, "ink_pf_gemv_f32_rows")
        .expect("rows kernel");
    let bs = 256usize.min(k);
    let mut b = hip_bridge::KernargBlob::new();
    b.push_ptr(w.buf.as_ptr());
    b.push_ptr(x.buf.as_ptr());
    b.push_i32(k as i32);
    b.push_ptr(y.buf.as_ptr());
    b.push_i32(m as i32);
    b.push_i32(m as i32);
    b.push_i32(k as i32);
    b.push_i32(rows as i32);
    b.pad_to(16);
    gpu.launch_kernel_blob(
        "ink_pf_gemv_f32_rows",
        [m as u32, rows.div_ceil(8) as u32, 1],
        [bs as u32, 1, 1],
        (8 * bs * 4) as u32,
        b.as_mut_slice(),
    )
    .expect("rows launch");
}

fn wmma_ok(gpu: &Gpu) -> bool {
    gpu.arch_caps.has_wmma_w32_gfx12() || gpu.arch_caps.has_wmma_w32()
}

/// One controller step over `n` rows, `p` controllers per launch (down `[rank, 2e]`, gain/forget
/// `[e, rank]`): the hi/lo chain (down GEMM + up/blend) against the rows chain (down, gain, forget
/// rows kernels + elementwise blend per controller). Prints the verdict per shape; the outputs
/// agree to the F32-class bar.
fn chain_case(gpu: &mut Gpu, g: &mut Lcg, p: usize, n: usize) {
    let (e, rank) = (2304usize, 64usize);
    // The controllers are the compact F16 backing; the rows chain runs the same (widened) values as F32.
    let down_v: Vec<Vec<f32>> = (0..p)
        .map(|_| widen_f16(&g.plain(rank * 2 * e, 0.02)))
        .collect();
    let gain_v: Vec<Vec<f32>> = (0..p)
        .map(|_| widen_f16(&g.plain(e * rank, 0.05)))
        .collect();
    let forget_v: Vec<Vec<f32>> = (0..p)
        .map(|_| widen_f16(&g.plain(e * rank, 0.05)))
        .collect();
    let down: Vec<GpuTensor> = down_v.iter().map(|v| up_h16(gpu, v)).collect();
    let down32: Vec<GpuTensor> = down_v.iter().map(|v| up(gpu, v)).collect();
    let gate: Vec<GpuTensor> = (0..p).map(|_| up(gpu, &g.plain(n * 2 * e, 1.0))).collect();
    let gain: Vec<GpuTensor> = gain_v.iter().map(|v| up_h16(gpu, v)).collect();
    let gain32: Vec<GpuTensor> = gain_v.iter().map(|v| up(gpu, v)).collect();
    let forget: Vec<GpuTensor> = forget_v.iter().map(|v| up_h16(gpu, v)).collect();
    let forget32: Vec<GpuTensor> = forget_v.iter().map(|v| up(gpu, v)).collect();
    let cur: Vec<GpuTensor> = (0..p).map(|_| up(gpu, &g.plain(n * e, 2.0))).collect();
    let msg: Vec<GpuTensor> = (0..p).map(|_| up(gpu, &g.plain(n * e, 2.0))).collect();
    let gs: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * rank)).collect();
    let out_h: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * e)).collect();
    let out_r: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * e)).collect();
    let gn: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * e)).collect();
    let fg: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * e)).collect();

    let hilo = |gg: &mut Gpu| {
        let downs: Vec<Inkling2HiloGemm<'_>> = (0..p)
            .map(|i| Inkling2HiloGemm {
                w: &down[i],
                x: &gate[i],
                y: &gs[i],
            })
            .collect();
        gg.inkling2_gemm_hilo_f32(&downs, rank, 2 * e, n).unwrap();
        let blends: Vec<Inkling2HiloBlend<'_>> = (0..p)
            .map(|i| Inkling2HiloBlend {
                gain_w: &gain[i],
                forget_w: &forget[i],
                g: &gs[i],
                cur: &cur[i],
                msg: &msg[i],
                out: &out_h[i],
            })
            .collect();
        gg.inkling2_control_up_blend_hilo(&blends, e, rank, n)
            .unwrap();
    };
    let rows = |gg: &mut Gpu| {
        for i in 0..p {
            rows_control(gg, &down32[i], &gate[i], &gs[i], rank, 2 * e, n);
            rows_control(gg, &gain32[i], &gs[i], &gn[i], e, rank, n);
            rows_control(gg, &forget32[i], &gs[i], &fg[i], e, rank, n);
            gg.inkling2_control_blend_gpu_f32(&cur[i], &msg[i], &gn[i], &fg[i], &out_r[i], n * e)
                .unwrap();
        }
    };
    hilo(gpu);
    rows(gpu);
    gpu.hip.device_synchronize().unwrap();
    let mut worst = 0f64;
    for i in 0..p {
        let (a, b) = (
            gpu.download_f32(&out_h[i]).unwrap(),
            gpu.download_f32(&out_r[i]).unwrap(),
        );
        let c = gpu.download_f32(&cur[i]).unwrap();
        let mm = gpu.download_f32(&msg[i]).unwrap();
        for j in 0..n * e {
            // |d out| <= |d forget| |cur| + |d gain| |msg|; both chains are F32 class.
            let bar = 1e-4 * (f64::from(c[j]).abs() + f64::from(mm[j]).abs()) + 1e-6;
            let d = (f64::from(a[j]) - f64::from(b[j])).abs();
            assert!(
                d <= bar,
                "chain P {p} n {n} ctrl {i} at {j}: hilo {} vs rows {}",
                a[j],
                b[j]
            );
            worst = worst.max(d / bar);
        }
    }
    let (t_h, t_r) = (median_ms(gpu, hilo), median_ms(gpu, rows));
    eprintln!(
        "chain P {p} n {n:5}: hilo {t_h:.4} ms vs F32 rows {t_r:.4} ms ({:.2}x) worst diff/bar {worst:.3} -> use {}",
        t_r / t_h,
        if t_h < t_r { "hilo" } else { "rows" }
    );
    for t in down
        .into_iter()
        .chain(down32)
        .chain(gate)
        .chain(gain)
        .chain(gain32)
        .chain(forget)
        .chain(forget32)
        .chain(cur)
        .chain(msg)
        .chain(gs)
        .chain(out_h)
        .chain(out_r)
        .chain(gn)
        .chain(fg)
    {
        gpu.free_tensor(t).unwrap();
    }
}

#[test]
#[ignore = "needs a gfx11 or gfx12 GPU"]
fn inkling2_hilo_chain_vs_rows_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !wmma_ok(&gpu) {
        eprintln!("skip: {} has no wave32 WMMA", gpu.arch);
        return;
    }
    eprintln!("arch {}", gpu.arch);
    let mut g = Lcg(0xc4a1_0001);
    for &(p, n) in &[(3, 1), (3, 16), (3, 128), (3, 512), (3, 2048), (1, 512)] {
        chain_case(&mut gpu, &mut g, p, n);
    }
}

// ---------------------------------------------------------------------------
// Router SET (gfx1100 / gfx1151): `Gpu::inkling2_router_f16_set`.
// ---------------------------------------------------------------------------

use rdna_compute::ffn_activation::{router_select_reference, MoeRouterTopK, RouterKind};

fn f16_bits(v: &[f32]) -> Vec<u16> {
    v.iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect()
}

fn f16_round(x: f32) -> f64 {
    f64::from(half::f16::from_f32(x).to_f32())
}

/// (ids, weights) of the device router top-k over `rows` logit rows.
fn device_picks(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    bias: Option<&GpuTensor>,
    rows: usize,
    e: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let idx = gpu.alloc_tensor(&[rows * 8], DType::F32).unwrap();
    let w = gpu.alloc_tensor(&[rows * 8], DType::F32).unwrap();
    gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
        kind: RouterKind::SigmoidBiasRenorm { eps: 1e-20, scale },
        logits,
        correction_bias: bias,
        topk_indices: &idx,
        topk_weights: &w,
        rows,
        n_experts: e,
        top_k: 8,
    })
    .expect("router topk");
    gpu.hip.device_synchronize().unwrap();
    let ib = gpu.download_raw_bytes(&idx).unwrap();
    let ids: Vec<i32> = ib[..rows * 32]
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ws = gpu.download_f32(&w).unwrap()[..rows * 8].to_vec();
    gpu.free_tensor(idx).unwrap();
    gpu.free_tensor(w).unwrap();
    (ids, ws)
}

struct RouterReport {
    worst_vs_f64: f64,
    worst_vs_ref: f64,
}

/// SET vs zero+ADD on one `[e, k]` F16 router and `n` F32 rows: whole logits bitwise, poisoned Y
/// fully written (nothing past it touched), no `-0.0`, F64 bar, ordered picks/weights bitwise
/// between the two logit sets and equal to the host reference order. `logits_ref` (scalar
/// logits of the same rows, other arithmetic) is compared to the F32-class bar when given.
#[allow(clippy::too_many_arguments)]
fn router_case(
    gpu: &mut Gpu,
    label: &str,
    wbits: &[u16],
    bias: Option<&[f32]>,
    x: &[f32],
    n: usize,
    e: usize,
    k: usize,
    scale: f32,
    logits_ref: Option<&[f32]>,
    time: bool,
) -> RouterReport {
    let w = gpu.upload_f16_bits(wbits, &[e, k]).unwrap();
    let xt = gpu.upload_f32(x, &[n, k]).unwrap();
    let y_set = sentinel(gpu, n * e + e);
    let y_add = sentinel(gpu, n * e + e);
    gpu.inkling2_router_f16_set(&w, &xt, &y_set, e, k, n)
        .expect("router set");
    if k % 32 == 0 {
        gpu.gemm_f16_batched_lmhead(&w, &xt, &y_add, e, k, n)
            .expect("router add");
    } else {
        // The incumbent K2 loop needs k % 32 == 0 (it reads past a row otherwise): no zero+ADD
        // reference exists for an odd trailing slab; SET is held to the f64 bar alone there.
        gpu.inkling2_router_f16_set(&w, &xt, &y_add, e, k, n)
            .expect("router set again");
    }
    gpu.hip.device_synchronize().unwrap();
    let (s, a) = (
        gpu.download_f32(&y_set).unwrap(),
        gpu.download_f32(&y_add).unwrap(),
    );
    for i in 0..n * e {
        assert_ne!(s[i].to_bits(), SENTINEL, "{label}: Y[{i}] left poisoned");
        assert_ne!(
            s[i].to_bits(),
            0x8000_0000,
            "{label}: Y[{i}] is -0.0 (zero+ADD never leaves it)"
        );
        assert_eq!(
            s[i].to_bits(),
            a[i].to_bits(),
            "{label}: SET vs zero+ADD differ at {i}: {} vs {}",
            s[i],
            a[i]
        );
    }
    for i in n * e..n * e + e {
        assert_eq!(s[i].to_bits(), SENTINEL, "{label}: SET wrote past Y at {i}");
    }
    // F64 bar (the F16-rounded x against the F16 weight, exact products).
    let wf: Vec<f64> = wbits
        .iter()
        .map(|&b| f64::from(half::f16::from_bits(b).to_f32()))
        .collect();
    let stride = if n <= 64 { 1 } else { 13 };
    let mut worst = 0f64;
    for r in (0..n).step_by(stride) {
        for o in 0..e {
            let (mut d, mut abs) = (0f64, 0f64);
            for j in 0..k {
                let p = wf[o * k + j] * f16_round(x[r * k + j]);
                d += p;
                abs += p.abs();
            }
            let err = (f64::from(s[r * e + o]) - d).abs() / abs.max(1e-30);
            assert!(
                err <= 2e-5,
                "{label}: row {r} expert {o}: {} vs f64 {d} (error {err:.2e})",
                s[r * e + o]
            );
            worst = worst.max(err);
        }
    }
    // Captured scalar logits: same inputs, other arithmetic.
    let mut worst_ref = 0f64;
    if let Some(lr) = logits_ref {
        for r in 0..n.min(lr.len() / e) {
            for o in 0..e {
                let abs: f64 = (0..k)
                    .map(|j| (wf[o * k + j] * f16_round(x[r * k + j])).abs())
                    .sum();
                let err =
                    (f64::from(s[r * e + o]) - f64::from(lr[r * e + o])).abs() / abs.max(1e-30);
                assert!(
                    err <= 1e-4,
                    "{label}: row {r} expert {o} vs scalar logits {err:.2e}"
                );
                worst_ref = worst_ref.max(err);
            }
        }
    }
    // Ordered picks / weights.
    let bt = bias.map(|b| up(gpu, b));
    let (ids_s, w_s) = device_picks(gpu, &y_set, bt.as_ref(), n, e, scale);
    let (ids_a, w_a) = device_picks(gpu, &y_add, bt.as_ref(), n, e, scale);
    assert_eq!(ids_s, ids_a, "{label}: ordered picks differ SET vs ADD");
    for (p, q) in w_s.iter().zip(&w_a) {
        assert_eq!(
            p.to_bits(),
            q.to_bits(),
            "{label}: pick weights differ SET vs ADD"
        );
    }
    for r in 0..n {
        let (ri, rw) = router_select_reference(
            RouterKind::SigmoidBiasRenorm { eps: 1e-20, scale },
            &s[r * e..(r + 1) * e],
            bias,
            8,
        );
        assert_eq!(
            &ids_s[r * 8..r * 8 + 8],
            &ri[..],
            "{label}: row {r} picks vs host reference order"
        );
        for q in 0..8 {
            let d = (w_s[r * 8 + q] - rw[q]).abs();
            assert!(
                d <= 1e-5 * rw[q].abs().max(1e-3),
                "{label}: row {r} rank {q} weight {} vs {}",
                w_s[r * 8 + q],
                rw[q]
            );
        }
    }
    if time {
        let t_set = median_ms(gpu, |gg| {
            gg.inkling2_router_f16_set(&w, &xt, &y_set, e, k, n)
                .unwrap()
        });
        let t_add = median_ms(gpu, |gg| {
            gg.gemm_f16_batched_lmhead(&w, &xt, &y_add, e, k, n)
                .unwrap()
        });
        eprintln!("    {label}: ms SET {t_set:.4} vs memset+ADD {t_add:.4}");
    }
    eprintln!("router {label}: n {n:4} e {e} k {k}: bitwise SET == zero+ADD (logits, picks, weights); worst vs f64 {worst:.2e}");
    for t in [w, xt, y_set, y_add].into_iter().chain(bt) {
        gpu.free_tensor(t).unwrap();
    }
    RouterReport {
        worst_vs_f64: worst,
        worst_vs_ref: worst_ref,
    }
}

struct Capture {
    e: usize,
    k: usize,
    scale: f32,
    /// (phys, f16 weight bits, bias)
    layers: Vec<(u32, Vec<u16>, Vec<f32>, bool)>,
    /// (phys, pos, x, logits_ref)
    rows: Vec<(u32, u32, Vec<f32>, Vec<f32>)>,
}

fn read_capture(path: &str) -> Capture {
    let b = std::fs::read(path).expect("capture file");
    let mut o = 0usize;
    let u32_ = |o: &mut usize| {
        let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
        *o += 4;
        v
    };
    assert_eq!(u32_(&mut o), 0x5043_5452, "capture magic");
    let e = u32_(&mut o) as usize;
    let k = u32_(&mut o) as usize;
    let _top_k = u32_(&mut o);
    let scale = f32::from_bits(u32_(&mut o));
    let nl = u32_(&mut o) as usize;
    let f32s = |o: &mut usize, n: usize| -> Vec<f32> {
        let v = b[*o..*o + 4 * n]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        *o += 4 * n;
        v
    };
    let mut layers = Vec::new();
    for _ in 0..nl {
        let phys = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let has_bias = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) != 0;
        o += 8;
        let w: Vec<u16> = b[o..o + e * k * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        o += e * k * 2;
        let bias = f32s(&mut o, e);
        layers.push((phys, w, bias, has_bias));
    }
    let nr = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    o += 4;
    let mut rows = Vec::new();
    for _ in 0..nr {
        let phys = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let pos = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap());
        o += 8;
        let x = f32s(&mut o, k);
        let lg = f32s(&mut o, e);
        rows.push((phys, pos, x, lg));
    }
    Capture {
        e,
        k,
        scale,
        layers,
        rows,
    }
}

#[test]
#[ignore = "needs a gfx11 GPU (gfx1100 / gfx1151)"]
fn inkling2_router_f16_set_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gpu.arch_caps.has_wmma_w32() {
        eprintln!("skip: {} is not a gfx11 WMMA card", gpu.arch);
        return;
    }
    eprintln!("arch {}", gpu.arch);
    let mut g = Lcg(0x4007_e701);
    let (e, k) = (128usize, 2304usize);
    let scale = 8.0f32;

    // Synthetic Mini geometry: row counts around every tile and block edge.
    let wr: Vec<f32> = g.plain(e * k, 0.03);
    let wb = f16_bits(&wr);
    let bias: Vec<f32> = g.plain(e, 0.5);
    for &n in &[1usize, 2, 7, 16, 17, 63, 64, 65, 512, 2048] {
        let x = g.plain(n * k, 1.0);
        router_case(
            &mut gpu,
            "synthetic",
            &wb,
            Some(&bias),
            &x,
            n,
            e,
            k,
            scale,
            None,
            n == 512 || n == 2048,
        );
    }
    // No bias; ragged expert count and a K with an odd trailing 16-slab (k % 32 != 0).
    {
        let (e2, k2, n2) = (100usize, 272usize, 37usize);
        let wb2 = f16_bits(&g.plain(e2 * k2, 0.1));
        let x2 = g.plain(n2 * k2, 1.0);
        router_case(
            &mut gpu, "ragged", &wb2, None, &x2, n2, e2, k2, scale, None, false,
        );
    }
    // Ties: twelve experts with one identical strong row saturate the sigmoid at exactly 1.0, so
    // the top-8 is decided by the lower-id tie rule; SET and zero+ADD must pick alike.
    {
        let mut w = g.plain(e * k, 0.02);
        for &t in &[3usize, 4, 10, 11, 20, 21, 22, 50, 51, 90, 91, 127] {
            for j in 0..k {
                w[t * k + j] = 0.05;
            }
        }
        let wbt = f16_bits(&w);
        for &n in &[1usize, 33] {
            let x: Vec<f32> = g.plain(n * k, 0.5).iter().map(|v| v.abs() + 0.1).collect();
            router_case(
                &mut gpu, "ties", &wbt, None, &x, n, e, k, scale, None, false,
            );
            let xt = gpu.upload_f32(&x, &[n, k]).unwrap();
            let wt = gpu.upload_f16_bits(&wbt, &[e, k]).unwrap();
            let y = sentinel(&mut gpu, n * e);
            gpu.inkling2_router_f16_set(&wt, &xt, &y, e, k, n).unwrap();
            let (ids, _) = device_picks(&mut gpu, &y, None, n, e, scale);
            for r in 0..n {
                assert_eq!(
                    &ids[r * 8..r * 8 + 8],
                    &[3, 4, 10, 11, 20, 21, 22, 50],
                    "ties: lower ids win"
                );
            }
            for t in [xt, wt, y] {
                gpu.free_tensor(t).unwrap();
            }
        }
    }
    // The shared F16-x scratch caches its source pointer: a fresh row set at a reused address
    // must be converted again.
    {
        let n = 16usize;
        let xa = g.plain(n * k, 1.0);
        let xb = g.plain(n * k, 1.0);
        let w = gpu.upload_f16_bits(&wb, &[e, k]).unwrap();
        let ta = gpu.upload_f32(&xa, &[n, k]).unwrap();
        let ya = sentinel(&mut gpu, n * e);
        gpu.inkling2_router_f16_set(&w, &ta, &ya, e, k, n).unwrap();
        let a_ptr = ta.buf.as_ptr();
        gpu.free_tensor(ta).unwrap();
        let tb = gpu.upload_f32(&xb, &[n, k]).unwrap();
        let reused = tb.buf.as_ptr() == a_ptr;
        let yb = sentinel(&mut gpu, n * e);
        gpu.inkling2_router_f16_set(&w, &tb, &yb, e, k, n).unwrap();
        let yref = sentinel(&mut gpu, n * e);
        gpu.gemm_f16_batched_lmhead(&w, &tb, &yref, e, k, n)
            .unwrap();
        gpu.hip.device_synchronize().unwrap();
        let (a, b) = (
            gpu.download_f32(&yb).unwrap(),
            gpu.download_f32(&yref).unwrap(),
        );
        assert!(
            a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
            "reused x address: stale rows"
        );
        eprintln!("router reuse: fresh rows converted after a prior projection (x address reused: {reused})");
        for t in [w, tb, ya, yb, yref] {
            gpu.free_tensor(t).unwrap();
        }
    }
    // Refused, never mis-launched.
    {
        let w = gpu
            .upload_f16_bits(&f16_bits(&[0.0; 64 * 32]), &[64, 32])
            .unwrap();
        let x = up(&mut gpu, &[0.0; 4 * 32]);
        let y = up(&mut gpu, &[0.0; 4 * 64]);
        assert!(
            gpu.inkling2_router_f16_set(&w, &x, &y, 64, 24, 4).is_err(),
            "k % 16 != 0"
        );
        assert!(
            gpu.inkling2_router_f16_set(&w, &x, &y, 64, 32, 0).is_err(),
            "n == 0"
        );
        assert!(
            gpu.inkling2_router_f16_set(&w, &x, &y, 64, 32, 8).is_err(),
            "short x"
        );
        assert!(
            gpu.inkling2_router_f16_set(&w, &x, &y, 65, 32, 4).is_err(),
            "short w"
        );
        assert!(
            gpu.inkling2_router_f16_set(&w, &x, &y, 64, 32, 4).is_ok(),
            "exact fit"
        );
        for t in [w, x, y] {
            gpu.free_tensor(t).unwrap();
        }
    }

    // Captured Mini rows (real ffn_normed inputs of three MoE visits, their layers' real F16
    // routers and biases, scalar-path logits for scale), when a capture file is given.
    if let Ok(path) = std::env::var("INKLING2_ROUTER_CAPTURE") {
        let cap = read_capture(&path);
        assert_eq!((cap.e, cap.k), (e, k));
        let mut worst = (0f64, 0f64);
        for (phys, wbits, bias, has_bias) in &cap.layers {
            let rows: Vec<&(u32, u32, Vec<f32>, Vec<f32>)> =
                cap.rows.iter().filter(|r| r.0 == *phys).collect();
            let x: Vec<f32> = rows.iter().flat_map(|r| r.2.iter().copied()).collect();
            let lr: Vec<f32> = rows.iter().flat_map(|r| r.3.iter().copied()).collect();
            let b = has_bias.then_some(&bias[..]);
            // Whole captured block, the first row alone, and a ragged prefix.
            for &n in &[rows.len(), 1, 17.min(rows.len())] {
                let r = router_case(
                    &mut gpu,
                    &format!("captured layer {phys}"),
                    wbits,
                    b,
                    &x[..n * k],
                    n,
                    e,
                    k,
                    cap.scale,
                    Some(&lr[..n * e]),
                    false,
                );
                worst = (worst.0.max(r.worst_vs_f64), worst.1.max(r.worst_vs_ref));
            }
        }
        eprintln!(
            "captured: {} rows over {} layers; worst vs f64 {:.2e}, vs scalar logits {:.2e}",
            cap.rows.len(),
            cap.layers.len(),
            worst.0,
            worst.1
        );
    } else {
        eprintln!("INKLING2_ROUTER_CAPTURE unset: captured-row arm not run");
    }
}
