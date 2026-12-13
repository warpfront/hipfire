// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (gfx11) for the owned attention-sink projection
//! `Gpu::inkling2_gemm_hilo_f32_r1_owned` (`inkling2_gemm_hilo_f32_r1_own_gfx11`) against the
//! incumbent `Gpu::inkling2_gemm_hilo_f32` at the sink shape `(M, K, N) = (24, 2304, 1)`, one problem:
//!
//! * bitwise (`to_bits`, NaN payloads included) equal outputs over operand classes that cover
//!   uniform and wide-exponent values, F16 overflow / tie / edge values, subnormals, signed zeros,
//!   sparse inf / NaN / sNaN, small integers, zeros and random bit patterns in `w` and `x`
//!   independently;
//! * every output word is written (poisoned with a different word before each arm), 64 floats of
//!   guard on both sides of the output stay untouched, inputs are not modified;
//! * the launcher refuses every other shape and a non-gfx11 card;
//! * information: median microseconds per launch, incumbent vs owned (ABBA blocks).
//!
//! `#[ignore]`d: needs a gfx11 GPU. Run through the GPU fabric:
//!
//!   cargo test -p rdna-compute --release --test inkling2_hilo_sink_hw -- --ignored --nocapture

use rdna_compute::inkling2_hilo::{
    Inkling2HiloGemm, INKLING2_HILO_SINK_GFX11_SYMBOL, INKLING2_HILO_SINK_K, INKLING2_HILO_SINK_M,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const M: usize = INKLING2_HILO_SINK_M;
const K: usize = INKLING2_HILO_SINK_K;
const GUARD: usize = 64;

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

const KINDS: usize = 10;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

struct Rig {
    w: GpuTensor,
    x: GpuTensor,
    ybuf: GpuTensor,
}

impl Rig {
    fn new(gpu: &mut Gpu) -> Self {
        Rig {
            w: gpu.alloc_tensor(&[M * K], DType::F32).expect("w"),
            x: gpu.alloc_tensor(&[K], DType::F32).expect("x"),
            ybuf: gpu
                .alloc_tensor(&[GUARD + M + GUARD], DType::F32)
                .expect("y"),
        }
    }
    fn y(&self) -> GpuTensor {
        self.ybuf.sub_offset(GUARD, M)
    }
}

fn poison(gpu: &mut Gpu, r: &Rig, word: u32) {
    let p = vec![f32::from_bits(word); GUARD + M + GUARD];
    let bytes: Vec<u8> = p.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
    gpu.hip.memcpy_htod(&r.ybuf.buf, &bytes).expect("poison");
}

fn upload(gpu: &mut Gpu, t: &GpuTensor, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
    gpu.hip.memcpy_htod(&t.buf, &bytes).expect("upload");
}

fn run_inc(gpu: &mut Gpu, r: &Rig) {
    let y = r.y();
    gpu.inkling2_gemm_hilo_f32(
        &[Inkling2HiloGemm {
            w: &r.w,
            x: &r.x,
            y: &y,
        }],
        M,
        K,
        1,
    )
    .expect("incumbent");
}

fn run_own(gpu: &mut Gpu, r: &Rig) {
    let y = r.y();
    gpu.inkling2_gemm_hilo_f32_r1_owned(
        &Inkling2HiloGemm {
            w: &r.w,
            x: &r.x,
            y: &y,
        },
        M,
        K,
        1,
    )
    .expect("owned");
}

fn out(gpu: &Gpu, r: &Rig) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    bits(&gpu.download_f32(&r.ybuf).expect("download"))
}

#[test]
#[ignore = "needs a gfx11 GPU"]
fn sink_owned_is_bitwise_incumbent() {
    let mut gpu = Gpu::init().expect("gpu");
    if !gpu.arch.starts_with("gfx11") {
        eprintln!("skip: {}", gpu.arch);
        return;
    }
    let seed: u64 = std::env::var("SINK_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut g = Lcg(0x5eed_0000 + seed);
    let r = Rig::new(&mut gpu);
    let (
        mut cases,
        mut words,
        mut nonfinite,
        mut mism,
        mut guard_bad,
        mut unwritten,
        mut inputs_mod,
    ) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for wk in 0..KINDS {
        for xk in 0..KINDS {
            pairs.push((wk, xk));
        }
    }
    // Mixed finite cases: a row of w from a different class than the rest.
    for case in 0..pairs.len() + 20 {
        let (w, x) = if case < pairs.len() {
            let (wk, xk) = pairs[case];
            (fill(&mut g, wk, M * K), fill(&mut g, xk, K))
        } else {
            let mut w = fill(&mut g, 0, M * K);
            let row = (g.next() as usize) % M;
            let alt = fill(&mut g, (case % 5) + 1, K);
            w[row * K..(row + 1) * K].copy_from_slice(&alt);
            (w, fill(&mut g, 1, K))
        };
        upload(&mut gpu, &r.w, &w);
        upload(&mut gpu, &r.x, &x);
        poison(&mut gpu, &r, 0xA5A5_A5A5);
        run_inc(&mut gpu, &r);
        let inc = out(&gpu, &r);
        poison(&mut gpu, &r, 0x5A5A_5A5A);
        run_own(&mut gpu, &r);
        let own = out(&gpu, &r);
        poison(&mut gpu, &r, 0xC3C3_C3C3);
        run_own(&mut gpu, &r);
        let own2 = out(&gpu, &r);
        cases += 1;
        for (name, v, p) in [
            ("inc", &inc, 0xA5A5_A5A5u32),
            ("own", &own, 0x5A5A_5A5A),
            ("own2", &own2, 0xC3C3_C3C3),
        ] {
            guard_bad += v[..GUARD].iter().filter(|&&b| b != p).count();
            guard_bad += v[GUARD + M..].iter().filter(|&&b| b != p).count();
            // A computed word equal to the poison pattern is a possible coincidence; count it only when
            // the other arm (a different poison) differs at the same word.
            if name != "inc" {
                unwritten += (0..M)
                    .filter(|&i| v[GUARD + i] == p && inc[GUARD + i] != p)
                    .count();
            }
        }
        for i in 0..M {
            if inc[GUARD + i] != own[GUARD + i] || own[GUARD + i] != own2[GUARD + i] {
                mism += 1;
            }
            if !f32::from_bits(inc[GUARD + i]).is_finite() {
                nonfinite += 1;
            }
        }
        words += M;
        let w_back = bits(&gpu.download_f32(&r.w).unwrap());
        let x_back = bits(&gpu.download_f32(&r.x).unwrap());
        inputs_mod += w_back
            .iter()
            .zip(&w)
            .filter(|(a, b)| **a != b.to_bits())
            .count();
        inputs_mod += x_back
            .iter()
            .zip(&x)
            .filter(|(a, b)| **a != b.to_bits())
            .count();
    }
    println!(
        "sink_oracle seed={seed} arch={} symbol={} cases={cases} words={words} nonfinite_words={nonfinite} mismatches={mism} guard_violations={guard_bad} unwritten_words={unwritten} modified_inputs={inputs_mod}",
        gpu.arch, INKLING2_HILO_SINK_GFX11_SYMBOL
    );
    assert_eq!(mism, 0, "owned != incumbent");
    assert_eq!(guard_bad, 0);
    assert_eq!(unwritten, 0);
    assert_eq!(inputs_mod, 0);
}

#[test]
#[ignore = "needs a gfx11 GPU"]
fn sink_owned_refuses_other_shapes() {
    let mut gpu = Gpu::init().expect("gpu");
    if !gpu.arch.starts_with("gfx11") {
        return;
    }
    let r = Rig::new(&mut gpu);
    let y = r.y();
    let p = Inkling2HiloGemm {
        w: &r.w,
        x: &r.x,
        y: &y,
    };
    for (m, k, n) in [
        (24, 2304, 2),
        (16, 2304, 1),
        (32, 2304, 1),
        (24, 4608, 1),
        (25, 2304, 1),
        (24, 1152, 1),
        (0, 2304, 1),
    ] {
        assert!(
            gpu.inkling2_gemm_hilo_f32_r1_owned(&p, m, k, n).is_err(),
            "shape ({m}, {k}, {n}) must be refused"
        );
    }
    // Too-small operands are refused, not read past.
    let small = gpu.alloc_tensor(&[K], DType::F32).expect("small");
    let p2 = Inkling2HiloGemm {
        w: &small,
        x: &r.x,
        y: &y,
    };
    assert!(gpu.inkling2_gemm_hilo_f32_r1_owned(&p2, M, K, 1).is_err());
}

#[test]
#[ignore = "needs a gfx11 GPU"]
fn sink_owned_timing_info() {
    let mut gpu = Gpu::init().expect("gpu");
    if !gpu.arch.starts_with("gfx11") {
        return;
    }
    let mut g = Lcg(77);
    let r = Rig::new(&mut gpu);
    upload(&mut gpu, &r.w, &fill(&mut g, 0, M * K));
    upload(&mut gpu, &r.x, &fill(&mut g, 0, K));
    // 48 distinct weight sets would be cold; here hot, back to back, one join per block.
    let reps = 200;
    let mut time = |gpu: &mut Gpu, own: bool| -> f64 {
        gpu.hip.device_synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..reps {
            if own {
                run_own(gpu, &r);
            } else {
                run_inc(gpu, &r);
            }
        }
        gpu.hip.device_synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    };
    for _ in 0..3 {
        time(&mut gpu, false);
        time(&mut gpu, true);
    }
    let (mut inc, mut own) = (Vec::new(), Vec::new());
    for _ in 0..6 {
        inc.push(time(&mut gpu, false));
        own.push(time(&mut gpu, true));
        own.push(time(&mut gpu, true));
        inc.push(time(&mut gpu, false));
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    println!(
        "sink_timing arch={} incumbent_us_median={:.2} owned_us_median={:.2} (hot, {reps} launches per block, host-wall incl. launch)",
        gpu.arch,
        med(&mut inc),
        med(&mut own)
    );
}
