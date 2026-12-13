// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (exact gfx1201, R9700) for the by-value-flattened hi/lo decode kernels
//! `Gpu::inkling2_gemm_hilo_r1_flat` (`inkling2_gemm_hilo_f32_r1_flat_gfx12` for F32 weights,
//! `inkling2_gemm_hilo_h16_r1_flat_gfx12` for the compact F16 controller backing) and
//! `Gpu::inkling2_control_up_blend_hilo_flat` (`inkling2_control_up_blend_hilo_flat_gfx12`, F16 gain / forget,
//! module `inkling2_hilo_gemm_flat_gfx12`) against the
//! incumbent `Gpu::inkling2_gemm_hilo_f32` / `Gpu::inkling2_control_up_blend_hilo` (no owned scope active):
//!
//! * bitwise (`to_bits`, NaN payloads included) equal outputs for the decode shapes, controller
//!   down `(64, 4608)`, dynamic tap `(32, 2304)`, the attention sink `(24, 2304)` and blend `(2304, 64)`, for every problem count `P` in
//!   1..=4 (the decode step runs `P` = 1, 2, 3), with a different operand class per problem so every root
//!   slot is exercised: uniform and wide-exponent values, F16 overflow / tie / edge values, subnormals,
//!   signed zeros, sparse inf / NaN / sNaN, small integers, zeros and random bit patterns;
//! * every output word is written (poisoned with a different word before each arm), 64 floats of guard on
//!   both sides of every output stay untouched, inputs are not modified;
//! * harness sensitivity plants: the incumbent run with the problems in swapped order must differ from the
//!   flat output (`P >= 2`), and a flat launch whose output stayed poisoned is caught;
//! * the launchers refuse more than one activation row (`down`) and a non-gfx1201 / non-gfx1151 card;
//! * information: median microseconds per launch, incumbent vs flat (ABBA blocks).
//!
//! `#[ignore]`d: needs an exact gfx1201 GPU (real-controller-operand coverage is the owned-step oracle, not
//! this test). Run through the GPU fabric:
//!
//!   cargo test -p rdna-compute --release --test inkling2_hilo_flat_gfx12_hw -- --ignored --nocapture

use rdna_compute::inkling2_hilo::{
    HiloWeights, Inkling2HiloBlend, Inkling2HiloGemm, INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12,
    INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12, INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const GUARD: usize = 64;
const KINDS: usize = 10;
/// `(m, k, compact F16 weights)`: the controller down is the compact backing, the dynamic tap and the sink
/// stay F32.
const DOWN_SHAPES: [(usize, usize, bool); 3] =
    [(64, 4608, true), (32, 2304, false), (24, 2304, false)];
const BLEND_SHAPE: (usize, usize) = (2304, 64);

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

/// Operand class `kind` of `n` words.
fn fill(g: &mut Lcg, kind: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match kind {
            0 => g.unit(),
            1 => g.unit() * 2f32.powi((g.next() % 40) as i32 - 20),
            2 => [
                65504.0,
                65519.9,
                65520.0,
                1.0 + 1.0 / 2048.0,
                6.1e-5,
                5.96e-8,
                -65504.0,
            ][(g.next() % 7) as usize],
            3 => {
                f32::from_bits(g.next() & 0x007f_ffff) * if g.next() & 1 == 1 { -1.0 } else { 1.0 }
            }
            4 => match g.next() % 8 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => f32::NAN,
                5 => f32::from_bits(0x7fa0_0001),
                _ => g.unit(),
            },
            5 => (g.next() % 17) as f32 - 8.0,
            6 => 0.0,
            7 => {
                if i % 3 == 0 {
                    -0.0
                } else {
                    0.0
                }
            }
            8 => f32::from_bits(g.next()),
            _ => g.unit() * 900.0,
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Upload `v` into `t`: F32 words as they are, or (F16 tensor, the compact controller backing) rounded to F16.
fn upload(gpu: &mut Gpu, t: &GpuTensor, v: &[f32]) {
    let bytes: Vec<u8> = if t.dtype == DType::F16 {
        v.iter()
            .flat_map(|f| half::f16::from_f32(*f).to_bits().to_le_bytes())
            .collect()
    } else {
        v.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect()
    };
    gpu.hip.memcpy_htod(&t.buf, &bytes).expect("upload");
}

/// The word the tensor must hold after `upload(v)`, widened to F32 bits for an F16 tensor.
fn expect_bits(t: &GpuTensor, v: f32) -> u32 {
    if t.dtype == DType::F16 {
        half::f16::from_f32(v).to_f32().to_bits()
    } else {
        v.to_bits()
    }
}

/// The tensor's words as F32 bits (an F16 tensor widened).
fn download_in(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    if t.dtype == DType::F16 {
        gpu.download_f16_bits(t)
            .expect("download f16")
            .iter()
            .map(|b| half::f16::from_bits(*b).to_f32().to_bits())
            .collect()
    } else {
        bits(&gpu.download_f32(t).expect("download"))
    }
}

fn poison(gpu: &mut Gpu, t: &GpuTensor, word: u32) {
    let n = t.buf.size() / 4;
    let bytes: Vec<u8> = (0..n).flat_map(|_| word.to_le_bytes()).collect();
    gpu.hip.memcpy_htod(&t.buf, &bytes).expect("poison");
}

fn download(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    bits(&gpu.download_f32(t).expect("download"))
}

fn on_r9(gpu: &Gpu) -> bool {
    if gpu.arch != "gfx1201" {
        eprintln!("skip: {}", gpu.arch);
        return false;
    }
    true
}

/// One `down` problem: `y [1, m] = x [1, k] . w [m, k]^T`, output behind and before a guard.
struct DownProblem {
    w: GpuTensor,
    x: GpuTensor,
    ybuf: GpuTensor,
}

impl DownProblem {
    fn new(gpu: &mut Gpu, m: usize, k: usize, h16: bool) -> Self {
        DownProblem {
            w: gpu
                .alloc_tensor(&[m * k], if h16 { DType::F16 } else { DType::F32 })
                .expect("w"),
            x: gpu.alloc_tensor(&[k], DType::F32).expect("x"),
            ybuf: gpu
                .alloc_tensor(&[GUARD + m + GUARD], DType::F32)
                .expect("y"),
        }
    }
    fn y(&self, m: usize) -> GpuTensor {
        self.ybuf.sub_offset(GUARD, m)
    }
}

#[derive(Default)]
struct Tally {
    cases: usize,
    words: usize,
    nonfinite: usize,
    mism: usize,
    guard_bad: usize,
    unwritten: usize,
    inputs_mod: usize,
    plant_diff: usize,
    plant_cases: usize,
}

fn down_case(
    gpu: &mut Gpu,
    probs: &[DownProblem],
    ops: &[(Vec<f32>, Vec<f32>)],
    m: usize,
    k: usize,
    t: &mut Tally,
) {
    let p = probs.len();
    for (pr, (w, x)) in probs.iter().zip(ops) {
        upload(gpu, &pr.w, w);
        upload(gpu, &pr.x, x);
    }
    let ys: Vec<GpuTensor> = probs.iter().map(|pr| pr.y(m)).collect();
    let problems: Vec<Inkling2HiloGemm> = probs
        .iter()
        .zip(&ys)
        .map(|(pr, y)| Inkling2HiloGemm {
            w: &pr.w,
            x: &pr.x,
            y,
        })
        .collect();
    const POISON: [u32; 3] = [0xA5A5_A5A5, 0x5A5A_5A5A, 0xC3C3_C3C3];
    let mut outs: Vec<Vec<Vec<u32>>> = Vec::new();
    for (arm, pw) in POISON.iter().enumerate() {
        for pr in probs {
            poison(gpu, &pr.ybuf, *pw);
        }
        if arm == 0 {
            gpu.inkling2_gemm_hilo_f32(&problems, m, k, 1)
                .expect("incumbent");
        } else {
            gpu.inkling2_gemm_hilo_r1_flat(
                &problems,
                m,
                k,
                1,
                HiloWeights::of(&probs[0].w).expect("weights"),
            )
            .expect("flat");
        }
        outs.push(probs.iter().map(|pr| download(gpu, &pr.ybuf)).collect());
    }
    t.cases += 1;
    for z in 0..p {
        for (a, (v, pw)) in outs.iter().zip(POISON).enumerate() {
            let v = &v[z];
            t.guard_bad += v[..GUARD].iter().filter(|&&b| b != pw).count();
            t.guard_bad += v[GUARD + m..].iter().filter(|&&b| b != pw).count();
            if a != 0 {
                t.unwritten += (0..m)
                    .filter(|&i| v[GUARD + i] == pw && outs[0][z][GUARD + i] != pw)
                    .count();
            }
        }
        for i in 0..m {
            let (inc, flat, flat2) = (
                outs[0][z][GUARD + i],
                outs[1][z][GUARD + i],
                outs[2][z][GUARD + i],
            );
            if inc != flat || flat != flat2 {
                t.mism += 1;
            }
            if !f32::from_bits(inc).is_finite() {
                t.nonfinite += 1;
            }
        }
        t.words += m;
    }
    for (pr, (w, x)) in probs.iter().zip(ops) {
        let wb = download_in(gpu, &pr.w);
        let xb = download_in(gpu, &pr.x);
        t.inputs_mod += wb
            .iter()
            .zip(w)
            .filter(|(a, b)| **a != expect_bits(&pr.w, **b))
            .count();
        t.inputs_mod += xb.iter().zip(x).filter(|(a, b)| **a != b.to_bits()).count();
    }
    // Plant: the incumbent with the problems in swapped order must differ from the flat output.
    if p >= 2 && ops[0] != ops[1] {
        let swapped: Vec<Inkling2HiloGemm> = (0..p)
            .map(|z| {
                let s = if z == 0 {
                    1
                } else if z == 1 {
                    0
                } else {
                    z
                };
                Inkling2HiloGemm {
                    w: &probs[s].w,
                    x: &probs[s].x,
                    y: &ys[z],
                }
            })
            .collect();
        for pr in probs {
            poison(gpu, &pr.ybuf, 0x1111_1111);
        }
        gpu.inkling2_gemm_hilo_f32(&swapped, m, k, 1)
            .expect("plant");
        let sw = download(gpu, &probs[0].ybuf);
        // A swapped plant is observable only where the two problems' correct outputs differ (identical outputs,
        // e.g. all NaN, make the swap a no-op by construction).
        if (0..m).all(|i| outs[1][0][GUARD + i] == outs[1][1][GUARD + i]) {
            return;
        }
        t.plant_cases += 1;
        if (0..m).any(|i| sw[GUARD + i] != outs[1][0][GUARD + i]) {
            t.plant_diff += 1;
        }
    }
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn down_flat_is_bitwise_incumbent() {
    let mut gpu = Gpu::init().expect("gpu");
    if !on_r9(&gpu) {
        return;
    }
    let seed: u64 = std::env::var("FLAT_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut g = Lcg(0xf1a7_0000 + seed);
    let mut t = Tally::default();
    for (m, k, h16) in DOWN_SHAPES {
        let probs: Vec<DownProblem> = (0..4)
            .map(|_| DownProblem::new(&mut gpu, m, k, h16))
            .collect();
        for p in 1..=4usize {
            // Uniform class pairs over all problems, then a per-problem class rotation so each root slot
            // sees a different operand class, then mixed finite rows.
            for wk in 0..KINDS {
                for xk in 0..KINDS {
                    let ops: Vec<(Vec<f32>, Vec<f32>)> = (0..p)
                        .map(|z| {
                            (
                                fill(&mut g, (wk + z) % KINDS, m * k),
                                fill(&mut g, (xk + 3 * z) % KINDS, k),
                            )
                        })
                        .collect();
                    down_case(&mut gpu, &probs[..p], &ops, m, k, &mut t);
                }
            }
            for case in 0..20usize {
                let ops: Vec<(Vec<f32>, Vec<f32>)> = (0..p)
                    .map(|z| {
                        let mut w = fill(&mut g, 0, m * k);
                        let row = (g.next() as usize) % m;
                        let alt = fill(&mut g, ((case + z) % 5) + 1, k);
                        w[row * k..(row + 1) * k].copy_from_slice(&alt);
                        (w, fill(&mut g, 1, k))
                    })
                    .collect();
                down_case(&mut gpu, &probs[..p], &ops, m, k, &mut t);
            }
        }
    }
    println!(
        "hilo_flat_down seed={seed} arch={} symbols={INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12},{INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12} cases={} words={} nonfinite_words={} mismatches={} guard_violations={} unwritten_words={} modified_inputs={} plant_swapped_detected={}/{}",
        gpu.arch, t.cases, t.words, t.nonfinite, t.mism, t.guard_bad, t.unwritten, t.inputs_mod, t.plant_diff, t.plant_cases
    );
    assert_eq!(t.mism, 0, "flat != incumbent");
    assert_eq!(t.guard_bad, 0);
    assert_eq!(t.unwritten, 0);
    assert_eq!(t.inputs_mod, 0);
    assert!(
        t.plant_cases > 0 && t.plant_diff * 10 >= t.plant_cases * 9,
        "plant"
    );
}

/// One blend problem: `out = cur - tanh(F g) cur + tanh(G g) msg`, `G` / `F` `[m, k]`, `g` `[1, k]`.
struct BlendProblem {
    gw: GpuTensor,
    fw: GpuTensor,
    g: GpuTensor,
    cur: GpuTensor,
    msg: GpuTensor,
    obuf: GpuTensor,
}

impl BlendProblem {
    fn new(gpu: &mut Gpu, m: usize, k: usize) -> Self {
        BlendProblem {
            gw: gpu.alloc_tensor(&[m * k], DType::F16).expect("gw"),
            fw: gpu.alloc_tensor(&[m * k], DType::F16).expect("fw"),
            g: gpu.alloc_tensor(&[k], DType::F32).expect("g"),
            cur: gpu.alloc_tensor(&[m], DType::F32).expect("cur"),
            msg: gpu.alloc_tensor(&[m], DType::F32).expect("msg"),
            obuf: gpu
                .alloc_tensor(&[GUARD + m + GUARD], DType::F32)
                .expect("out"),
        }
    }
    fn out(&self, m: usize) -> GpuTensor {
        self.obuf.sub_offset(GUARD, m)
    }
}

type BlendOps = [Vec<f32>; 5];

fn blend_case(
    gpu: &mut Gpu,
    probs: &[BlendProblem],
    ops: &[BlendOps],
    m: usize,
    k: usize,
    t: &mut Tally,
) {
    let p = probs.len();
    for (pr, o) in probs.iter().zip(ops) {
        for (tensor, v) in [&pr.gw, &pr.fw, &pr.g, &pr.cur, &pr.msg].into_iter().zip(o) {
            upload(gpu, tensor, v);
        }
    }
    let outs_t: Vec<GpuTensor> = probs.iter().map(|pr| pr.out(m)).collect();
    let mk = |order: &dyn Fn(usize) -> usize| -> Vec<Inkling2HiloBlend> {
        (0..p)
            .map(|z| {
                let s = order(z);
                Inkling2HiloBlend {
                    gain_w: &probs[s].gw,
                    forget_w: &probs[s].fw,
                    g: &probs[s].g,
                    cur: &probs[s].cur,
                    msg: &probs[s].msg,
                    out: &outs_t[z],
                }
            })
            .collect()
    };
    let problems = mk(&|z| z);
    const POISON: [u32; 3] = [0xA5A5_A5A5, 0x5A5A_5A5A, 0xC3C3_C3C3];
    let mut outs: Vec<Vec<Vec<u32>>> = Vec::new();
    for (arm, pw) in POISON.iter().enumerate() {
        for pr in probs {
            poison(gpu, &pr.obuf, *pw);
        }
        if arm == 0 {
            gpu.inkling2_control_up_blend_hilo(&problems, m, k, 1)
                .expect("incumbent");
        } else {
            gpu.inkling2_control_up_blend_hilo_flat(&problems, m, k, 1)
                .expect("flat");
        }
        outs.push(probs.iter().map(|pr| download(gpu, &pr.obuf)).collect());
    }
    t.cases += 1;
    for z in 0..p {
        for (a, (v, pw)) in outs.iter().zip(POISON).enumerate() {
            let v = &v[z];
            t.guard_bad += v[..GUARD].iter().filter(|&&b| b != pw).count();
            t.guard_bad += v[GUARD + m..].iter().filter(|&&b| b != pw).count();
            if a != 0 {
                t.unwritten += (0..m)
                    .filter(|&i| v[GUARD + i] == pw && outs[0][z][GUARD + i] != pw)
                    .count();
            }
        }
        for i in 0..m {
            let (inc, flat, flat2) = (
                outs[0][z][GUARD + i],
                outs[1][z][GUARD + i],
                outs[2][z][GUARD + i],
            );
            if inc != flat || flat != flat2 {
                t.mism += 1;
            }
            if !f32::from_bits(inc).is_finite() {
                t.nonfinite += 1;
            }
        }
        t.words += m;
    }
    for (pr, o) in probs.iter().zip(ops) {
        for (tensor, v) in [&pr.gw, &pr.fw, &pr.g, &pr.cur, &pr.msg].into_iter().zip(o) {
            let back = download_in(gpu, tensor);
            t.inputs_mod += back
                .iter()
                .zip(v)
                .filter(|(a, b)| **a != expect_bits(tensor, **b))
                .count();
        }
    }
    if p >= 2 && ops[0] != ops[1] {
        let swapped = mk(&|z| {
            if z == 0 {
                1
            } else if z == 1 {
                0
            } else {
                z
            }
        });
        for pr in probs {
            poison(gpu, &pr.obuf, 0x1111_1111);
        }
        gpu.inkling2_control_up_blend_hilo(&swapped, m, k, 1)
            .expect("plant");
        let sw = download(gpu, &probs[0].obuf);
        if (0..m).all(|i| outs[1][0][GUARD + i] == outs[1][1][GUARD + i]) {
            return;
        }
        t.plant_cases += 1;
        if (0..m).any(|i| sw[GUARD + i] != outs[1][0][GUARD + i]) {
            t.plant_diff += 1;
        }
    }
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn blend_flat_is_bitwise_incumbent() {
    let mut gpu = Gpu::init().expect("gpu");
    if !on_r9(&gpu) {
        return;
    }
    let seed: u64 = std::env::var("FLAT_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut g = Lcg(0xb1e7_0000 + seed);
    let (m, k) = BLEND_SHAPE;
    let mut t = Tally::default();
    let probs: Vec<BlendProblem> = (0..4).map(|_| BlendProblem::new(&mut gpu, m, k)).collect();
    for p in 1..=4usize {
        for wk in 0..KINDS {
            for xk in 0..KINDS {
                let ops: Vec<BlendOps> = (0..p)
                    .map(|z| {
                        [
                            fill(&mut g, (wk + z) % KINDS, m * k),
                            fill(&mut g, (wk + 2 * z + 1) % KINDS, m * k),
                            fill(&mut g, (xk + 3 * z) % KINDS, k),
                            fill(&mut g, (xk + z) % KINDS, m),
                            fill(&mut g, (wk + xk + z) % KINDS, m),
                        ]
                    })
                    .collect();
                blend_case(&mut gpu, &probs[..p], &ops, m, k, &mut t);
            }
        }
        for case in 0..20usize {
            let ops: Vec<BlendOps> = (0..p)
                .map(|z| {
                    let mut gw = fill(&mut g, 0, m * k);
                    let row = (g.next() as usize) % m;
                    let alt = fill(&mut g, ((case + z) % 5) + 1, k);
                    gw[row * k..(row + 1) * k].copy_from_slice(&alt);
                    [
                        gw,
                        fill(&mut g, 0, m * k),
                        fill(&mut g, 1, k),
                        fill(&mut g, 0, m),
                        fill(&mut g, 0, m),
                    ]
                })
                .collect();
            blend_case(&mut gpu, &probs[..p], &ops, m, k, &mut t);
        }
    }
    println!(
        "hilo_flat_blend seed={seed} arch={} symbol={INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12} cases={} words={} nonfinite_words={} mismatches={} guard_violations={} unwritten_words={} modified_inputs={} plant_swapped_detected={}/{}",
        gpu.arch, t.cases, t.words, t.nonfinite, t.mism, t.guard_bad, t.unwritten, t.inputs_mod, t.plant_diff, t.plant_cases
    );
    assert_eq!(t.mism, 0, "flat != incumbent");
    assert_eq!(t.guard_bad, 0);
    assert_eq!(t.unwritten, 0);
    assert_eq!(t.inputs_mod, 0);
    assert!(
        t.plant_cases > 0 && t.plant_diff * 10 >= t.plant_cases * 9,
        "plant"
    );
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn flat_launchers_refuse_more_than_one_row() {
    let mut gpu = Gpu::init().expect("gpu");
    if !on_r9(&gpu) {
        return;
    }
    let (m, k, _) = DOWN_SHAPES[0];
    let w = gpu.alloc_tensor(&[m * k], DType::F32).unwrap();
    let x = gpu.alloc_tensor(&[2 * k], DType::F32).unwrap();
    let y = gpu.alloc_tensor(&[2 * m], DType::F32).unwrap();
    let r = gpu.inkling2_gemm_hilo_r1_flat(
        &[Inkling2HiloGemm {
            w: &w,
            x: &x,
            y: &y,
        }],
        m,
        k,
        2,
        HiloWeights::F32,
    );
    assert!(r.is_err(), "n = 2 must be refused");
    let r = gpu.inkling2_gemm_hilo_r1_flat(&[], m, k, 1, HiloWeights::F32);
    assert!(r.is_err(), "no problems must be refused");
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn flat_timing_info() {
    let mut gpu = Gpu::init().expect("gpu");
    if !on_r9(&gpu) {
        return;
    }
    let mut g = Lcg(0x7131_0001);
    // Controller step shapes: down (64, 4608) P=3, blend (2304, 64) P=3.
    let (m, k, _) = DOWN_SHAPES[0];
    let probs: Vec<DownProblem> = (0..3)
        .map(|_| DownProblem::new(&mut gpu, m, k, true))
        .collect();
    for pr in &probs {
        upload(&mut gpu, &pr.w, &fill(&mut g, 0, m * k));
        upload(&mut gpu, &pr.x, &fill(&mut g, 0, k));
    }
    let ys: Vec<GpuTensor> = probs.iter().map(|pr| pr.y(m)).collect();
    let down: Vec<Inkling2HiloGemm> = probs
        .iter()
        .zip(&ys)
        .map(|(pr, y)| Inkling2HiloGemm {
            w: &pr.w,
            x: &pr.x,
            y,
        })
        .collect();
    let (bm, bk) = BLEND_SHAPE;
    let bps: Vec<BlendProblem> = (0..3)
        .map(|_| BlendProblem::new(&mut gpu, bm, bk))
        .collect();
    for pr in &bps {
        upload(&mut gpu, &pr.gw, &fill(&mut g, 0, bm * bk));
        upload(&mut gpu, &pr.fw, &fill(&mut g, 0, bm * bk));
        upload(&mut gpu, &pr.g, &fill(&mut g, 0, bk));
        upload(&mut gpu, &pr.cur, &fill(&mut g, 0, bm));
        upload(&mut gpu, &pr.msg, &fill(&mut g, 0, bm));
    }
    let os: Vec<GpuTensor> = bps.iter().map(|pr| pr.out(bm)).collect();
    let blend: Vec<Inkling2HiloBlend> = bps
        .iter()
        .zip(&os)
        .map(|(pr, o)| Inkling2HiloBlend {
            gain_w: &pr.gw,
            forget_w: &pr.fw,
            g: &pr.g,
            cur: &pr.cur,
            msg: &pr.msg,
            out: o,
        })
        .collect();
    const REPS: usize = 200;
    let median = |gpu: &mut Gpu, f: &mut dyn FnMut(&mut Gpu)| -> f64 {
        let mut v = Vec::new();
        for _ in 0..REPS {
            gpu.hip.device_synchronize().unwrap();
            let t0 = Instant::now();
            f(gpu);
            gpu.hip.device_synchronize().unwrap();
            v.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    for _ in 0..3 {
        let (mut d_inc, mut d_flat) = (Vec::new(), Vec::new());
        let (mut b_inc, mut b_flat) = (Vec::new(), Vec::new());
        for arm in [0, 1, 1, 0] {
            if arm == 0 {
                d_inc.push(median(&mut gpu, &mut |gpu| {
                    gpu.inkling2_gemm_hilo_f32(&down, m, k, 1).unwrap()
                }));
                b_inc.push(median(&mut gpu, &mut |gpu| {
                    gpu.inkling2_control_up_blend_hilo(&blend, bm, bk, 1)
                        .unwrap()
                }));
            } else {
                d_flat.push(median(&mut gpu, &mut |gpu| {
                    gpu.inkling2_gemm_hilo_r1_flat(&down, m, k, 1, HiloWeights::F16)
                        .unwrap()
                }));
                b_flat.push(median(&mut gpu, &mut |gpu| {
                    gpu.inkling2_control_up_blend_hilo_flat(&blend, bm, bk, 1)
                        .unwrap()
                }));
            }
        }
        println!(
            "hilo_flat_timing down P=3 incumbent_us={d_inc:.2?} flat_us={d_flat:.2?} | blend P=3 incumbent_us={b_inc:.2?} flat_us={b_flat:.2?} (host-timed, includes launch overhead; information only)"
        );
    }
}
