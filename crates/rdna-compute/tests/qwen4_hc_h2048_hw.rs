// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte-exactness gate and microbench for `hyper_write_norm_h2048_f32` (exact gfx1201, exact gfx1151): the Qwen4
//! 35B HC write + next read norm + next write's gate quarters + absorbed clear at the stream width
//! 2048, vs `hyper_write` + `hyper_norm` + the k4 gate GEMV + the next `hyper_write` it feeds,
//! rows 1..=8 and wider.
//!
//! Every case compares raw output words of the fused launch against the unfused chain, checks a
//! canary tail past every output and the absorbed clear, and (once per amplitude class) runs a
//! negative control: one flipped stream exponent bit must change the write.
//!
//! `#[ignore]`d: needs an exact gfx1201 or gfx1151 device, no model files.
//!
//!   cargo test -p rdna-compute --release --test qwen4_hc_h2048_hw -- --ignored --nocapture

use rdna_compute::tensor_ops::{
    hyper_norm, hyper_norm_gate_k4_outputs, hyper_write, hyper_write_norm, HyperNextGates,
    HyperNorm, HyperNormGateK4Outputs, HyperWrite,
};
use rdna_compute::{DType, Gpu, GpuTensor};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// Full-mantissa f32 in [-1, 1).
    fn f32_signed(&mut self) -> f32 {
        let a = self.next_u32() & 0x7F_FFFF;
        let sign = self.next_u32() & 1;
        let v = f32::from_bits(0x3F80_0000 | a) - 1.0;
        if sign == 1 {
            -v
        } else {
            v
        }
    }
}

const CANARY: u32 = 0x7FC0_DEAD;

fn upload_f32(gpu: &mut Gpu, data: &[f32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let t = gpu
        .alloc_tensor(&[data.len()], DType::F32)
        .expect("alloc f32");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod f32");
    t
}

fn download_words(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    gpu.hip.memcpy_dtoh(bytes, &t.buf).expect("dtoh");
    out
}

fn mismatches(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn gfx1201_or_skip(gpu: &Gpu) -> bool {
    if !gpu.arch_caps.is_gfx1201() && !gpu.arch_caps.is_gfx1151() {
        eprintln!("SKIP — requires exact gfx1201 or gfx1151.");
        return false;
    }
    true
}

/// Logit rows spanning magnitudes, with exact ties, saturated values and (control rows) non-finite

// ---------------------------------------------------------------------------
// Microbench (not a gate): microseconds per launch group, chain vs fused.
// ---------------------------------------------------------------------------

const BENCH_REPEATS: usize = 64;
const BENCH_BLOCKS: usize = 9;

/// Microseconds per call of `body` over `BENCH_REPEATS` back-to-back calls (hipEvent timed).
fn time_us(gpu: &mut Gpu, body: &mut dyn FnMut(&mut Gpu, usize)) -> f64 {
    let start = gpu.hip.event_create().expect("start event");
    let stop = gpu.hip.event_create().expect("stop event");
    gpu.hip.event_record(&start, None).expect("record start");
    for i in 0..BENCH_REPEATS {
        body(gpu, i);
    }
    gpu.hip.event_record(&stop, None).expect("record stop");
    gpu.hip.event_synchronize(&stop).expect("sync");
    gpu.hip.event_elapsed_ms(&start, &stop).expect("elapsed") as f64 * 1_000.0
        / BENCH_REPEATS as f64
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Interleaved blocks of two variants; prints one RESULT line.
fn ab(
    gpu: &mut Gpu,
    name: &str,
    chain: &mut dyn FnMut(&mut Gpu, usize),
    fused: &mut dyn FnMut(&mut Gpu, usize),
) {
    // Warm both.
    let _ = time_us(gpu, chain);
    let _ = time_us(gpu, fused);
    let (mut c, mut f) = (Vec::new(), Vec::new());
    for _ in 0..BENCH_BLOCKS {
        c.push(time_us(gpu, chain));
        f.push(time_us(gpu, fused));
    }
    let (cm, fm) = (median(&mut c), median(&mut f));
    println!(
        "RESULT {name}: chain {cm:.2} us, fused {fm:.2} us, saved {:.2} us per call",
        cm - fm
    );
}

// ---------------------------------------------------------------------------
// HC write + next read norm at hidden 2048 (exact gfx1201 and exact gfx1151)
// ---------------------------------------------------------------------------

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn upload_bf16(gpu: &mut Gpu, values: &[f32]) -> GpuTensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();
    let mut t = gpu.upload_raw(&bytes, &[bytes.len()]).expect("bf16 upload");
    t.shape = vec![values.len()];
    t.dtype = DType::BF16;
    t
}

fn gauss_like(rng: &mut Lcg, n: usize, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = rng.f32_signed() + rng.f32_signed() + rng.f32_signed();
            let v = match rng.next_u32() % 64 {
                0 => 0.0,
                1 => -0.0,
                2 => x * 40.0,
                3 => x * 0.001,
                _ => x,
            };
            v * amp + if i % 4099 == 17 { 1.0e-30 } else { 0.0 }
        })
        .collect()
}

#[test]
#[ignore = "needs an exact gfx1201 or gfx1151 GPU"]
fn hyper_write_norm_h2048_matches_unfused_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    const HIDDEN: usize = 2048;
    const BRANCHES: usize = 4;
    const WIDE: usize = HIDDEN * BRANCHES;
    let mut cells = 0usize;
    let mut words = 0usize;
    for seed in 0..6u64 {
        let mut rng = Lcg(0x4857_0000 + seed * 7919);
        let norm_w = upload_bf16(&mut gpu, &gauss_like(&mut rng, WIDE, 0.5));
        let next_w = upload_bf16(&mut gpu, &gauss_like(&mut rng, WIDE, 0.5));
        let inject = upload_bf16(&mut gpu, &gauss_like(&mut rng, BRANCHES * WIDE, 0.05));
        for &amp in &[1.0f32, 1.0 / 1024.0, 48.0] {
            for rows in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33, 64] {
                let x0 = gauss_like(&mut rng, rows * WIDE, amp);
                let m0 = gauss_like(&mut rng, rows * HIDDEN, amp);
                let m1 = gauss_like(&mut rng, rows * HIDDEN, amp);
                let g0: Vec<f32> = (0..rows * BRANCHES)
                    .map(|_| rng.f32_signed() * 6.0)
                    .collect();
                let clear_len = rows * HIDDEN;

                // Unfused chain: write, norm, next norm, k4 gate GEMV, next write, norm.
                let ux0 = upload_f32(&mut gpu, &x0);
                let um0 = upload_f32(&mut gpu, &m0);
                let um1 = upload_f32(&mut gpu, &m1);
                let ug0 = upload_f32(&mut gpu, &g0);
                let ux1 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * WIDE + 16]);
                let un1 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * WIDE + 16]);
                let unn = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * WIDE + 16]);
                let ug1 = upload_f32(
                    &mut gpu,
                    &vec![f32::from_bits(CANARY); rows * BRANCHES + 16],
                );
                let ux2 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * WIDE + 16]);
                let un2 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * WIDE + 16]);
                let wr = |gpu: &mut Gpu,
                          input: &GpuTensor,
                          mixed: &GpuTensor,
                          gates: &GpuTensor,
                          out: &GpuTensor| {
                    hyper_write(
                        gpu,
                        &HyperWrite {
                            input,
                            normalized: input,
                            mixed,
                            gates,
                            output: out,
                            branches: BRANCHES,
                            hidden: HIDDEN,
                            state_bf16: false,
                        },
                    )
                    .expect("hyper_write");
                };
                let nm = |gpu: &mut Gpu, input: &GpuTensor, w: &GpuTensor, out: &GpuTensor| {
                    hyper_norm(
                        gpu,
                        &HyperNorm {
                            input,
                            norm_weight: w,
                            normalized: out,
                            branches: BRANCHES,
                            hidden: HIDDEN,
                            state_bf16: false,
                        },
                    )
                    .expect("hyper_norm");
                };
                let live = rows * WIDE;
                let (ux1v, un1v, unnv) = (
                    ux1.sub_offset(0, live),
                    un1.sub_offset(0, live),
                    unn.sub_offset(0, live),
                );
                let (ug1v, ux2v, un2v) = (
                    ug1.sub_offset(0, rows * BRANCHES),
                    ux2.sub_offset(0, live),
                    un2.sub_offset(0, live),
                );
                wr(&mut gpu, &ux0, &um0, &ug0, &ux1v);
                nm(&mut gpu, &ux1v, &norm_w, &un1v);
                nm(&mut gpu, &ux1v, &next_w, &unnv);
                gpu.gemv_bf16_xf32_k4_rows(&inject, &unnv, &ug1v, BRANCHES, WIDE, None, rows)
                    .expect("k4 gate GEMV");
                wr(&mut gpu, &ux1v, &um1, &ug1v, &ux2v);
                nm(&mut gpu, &ux2v, &norm_w, &un2v);

                // Fused chain: write_norm (+ quarters for the next write, + absorbed clear), then
                // the next write_norm consuming the quarters.
                let fx0 = upload_f32(&mut gpu, &x0);
                let fm0 = upload_f32(&mut gpu, &m0);
                let fm1 = upload_f32(&mut gpu, &m1);
                let fg0 = upload_f32(&mut gpu, &g0);
                let fx1 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); live + 16]);
                let fn1 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); live + 16]);
                let fq = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * 16 + 16]);
                let fg_unused =
                    upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); rows * BRANCHES]);
                let fx2 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); live + 16]);
                let fn2 = upload_f32(&mut gpu, &vec![f32::from_bits(CANARY); live + 16]);
                let clear = upload_f32(&mut gpu, &vec![7.5f32; clear_len + 16]);
                let (fx1v, fn1v, fx2v, fn2v) = (
                    fx1.sub_offset(0, live),
                    fn1.sub_offset(0, live),
                    fx2.sub_offset(0, live),
                    fn2.sub_offset(0, live),
                );
                let q_view = fq.sub_offset(0, rows * 16);
                let next = HyperNextGates {
                    norm_weight: &next_w,
                    inject: &inject,
                    quarters: &q_view,
                };
                let clear_view = clear.sub_offset(0, clear_len);
                hyper_write_norm(
                    &mut gpu,
                    &HyperWrite {
                        input: &fx0,
                        normalized: &fx0,
                        mixed: &fm0,
                        gates: &fg0,
                        output: &fx1v,
                        branches: BRANCHES,
                        hidden: HIDDEN,
                        state_bf16: false,
                    },
                    &norm_w,
                    &fn1v,
                    None,
                    Some(&next),
                    Some(&clear_view),
                )
                .expect("write_norm h2048 #1");
                hyper_write_norm(
                    &mut gpu,
                    &HyperWrite {
                        input: &fx1v,
                        normalized: &fx1v,
                        mixed: &fm1,
                        gates: &fg_unused,
                        output: &fx2v,
                        branches: BRANCHES,
                        hidden: HIDDEN,
                        state_bf16: false,
                    },
                    &norm_w,
                    &fn2v,
                    Some(&q_view),
                    None,
                    None,
                )
                .expect("write_norm h2048 #2");
                gpu.hip.device_synchronize().expect("sync");

                for (name, a, b, n) in [
                    ("x1", &ux1, &fx1, live),
                    ("n1", &un1, &fn1, live),
                    ("x2", &ux2, &fx2, live),
                    ("n2", &un2, &fn2, live),
                ] {
                    let aw = download_words(&gpu, a, n + 16);
                    let bw = download_words(&gpu, b, n + 16);
                    assert_eq!(
                        mismatches(&aw[..n], &bw[..n]),
                        0,
                        "seed {seed} amp {amp} rows {rows}: {name} != unfused chain"
                    );
                    assert!(
                        bw[n..].iter().all(|w| *w == CANARY),
                        "seed {seed} rows {rows}: {name} wrote past its live extent"
                    );
                    words += n;
                }
                // The absorbed clear zeroed exactly its extent.
                let cw = download_words(&gpu, &clear, clear_len + 16);
                assert!(
                    cw[..clear_len].iter().all(|w| *w == 0),
                    "rows {rows}: clear incomplete"
                );
                assert!(
                    cw[clear_len..].iter().all(|w| *w == 7.5f32.to_bits()),
                    "rows {rows}: clear overran"
                );
                // Quarters folded as the next write folds them equal the k4 GEMV's gates.
                let qw = download_words(&gpu, &fq, rows * 16 + 16);
                let gw = download_words(&gpu, &ug1, rows * BRANCHES + 16);
                for r in 0..rows {
                    for b in 0..BRANCHES {
                        let q = |i: usize| f32::from_bits(qw[r * 16 + b * 4 + i]);
                        let fold = (q(0) + q(1)) + (q(2) + q(3));
                        assert_eq!(
                            fold.to_bits(),
                            gw[r * BRANCHES + b],
                            "seed {seed} rows {rows} row {r} gate {b}: folded quarters != k4 gate GEMV"
                        );
                        words += 1;
                    }
                }
                cells += 1;

                // Negative control (once per amp class): one flipped stream exponent bit must
                // change the fused chain's outputs, so the comparison is not vacuous.
                if seed == 0 && rows == 3 {
                    let mut bad = x0.clone();
                    bad[WIDE + 17] = f32::from_bits(bad[WIDE + 17].to_bits() ^ 0x0100_0000);
                    let bx0 = upload_f32(&mut gpu, &bad);
                    let bx1 = upload_f32(&mut gpu, &vec![0.0; rows * WIDE]);
                    let bn1 = upload_f32(&mut gpu, &vec![0.0; rows * WIDE]);
                    hyper_write_norm(
                        &mut gpu,
                        &HyperWrite {
                            input: &bx0,
                            normalized: &bx0,
                            mixed: &fm0,
                            gates: &fg0,
                            output: &bx1,
                            branches: BRANCHES,
                            hidden: HIDDEN,
                            state_bf16: false,
                        },
                        &norm_w,
                        &bn1,
                        None,
                        None,
                        None,
                    )
                    .expect("control launch");
                    gpu.hip.device_synchronize().expect("sync");
                    let good = download_words(&gpu, &ux1, live);
                    let flipped = download_words(&gpu, &bx1, live);
                    assert!(
                        mismatches(&good, &flipped) > 0,
                        "negative control blind: a flipped stream bit did not change the write"
                    );
                }
            }
        }
    }
    eprintln!("hyper_write_norm_h2048: {cells} cells, {words} words compared, 0 mismatches");
}

#[test]
#[ignore = "microbench: needs an exact gfx1201 or gfx1151 GPU"]
fn bench_hc_h2048_us() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    const HIDDEN: usize = 2048;
    const BRANCHES: usize = 4;
    const WIDE: usize = HIDDEN * BRANCHES;
    let mut rng = Lcg(0xBE_C0DE);
    let norm_w = upload_bf16(&mut gpu, &gauss_like(&mut rng, WIDE, 0.5));
    let next_w = upload_bf16(&mut gpu, &gauss_like(&mut rng, WIDE, 0.5));
    let inject = upload_bf16(&mut gpu, &gauss_like(&mut rng, BRANCHES * WIDE, 0.05));
    for rows in [1usize, 3] {
        let x0 = upload_f32(&mut gpu, &gauss_like(&mut rng, rows * WIDE, 1.0));
        let m0 = upload_f32(&mut gpu, &gauss_like(&mut rng, rows * HIDDEN, 1.0));
        let g0 = upload_f32(&mut gpu, &gauss_like(&mut rng, rows * BRANCHES, 3.0));
        let x1 = upload_f32(&mut gpu, &vec![0.0; rows * WIDE]);
        let n1 = upload_f32(&mut gpu, &vec![0.0; rows * WIDE]);
        let gates = upload_f32(&mut gpu, &vec![0.0; rows * BRANCHES]);
        let q = upload_f32(&mut gpu, &vec![0.0; rows * 16]);
        let clear = upload_f32(&mut gpu, &vec![1.0; rows * HIDDEN]);
        let write = |gpu: &mut Gpu| {
            hyper_write(
                gpu,
                &HyperWrite {
                    input: &x0,
                    normalized: &x0,
                    mixed: &m0,
                    gates: &g0,
                    output: &x1,
                    branches: BRANCHES,
                    hidden: HIDDEN,
                    state_bf16: false,
                },
            )
            .unwrap();
        };
        ab(
            &mut gpu,
            &format!("HC step rows={rows}: write + norm + k4 gate GEMV (today) vs write + pair kernel (norm+gates)"),
            &mut |g, _| {
                write(g);
                hyper_norm(
                    g,
                    &HyperNorm {
                        input: &x1,
                        norm_weight: &norm_w,
                        normalized: &n1,
                        branches: BRANCHES,
                        hidden: HIDDEN,
                        state_bf16: false,
                    },
                )
                .unwrap();
                g.gemv_bf16_xf32_k4_rows(&inject, &n1, &gates, BRANCHES, WIDE, None, rows)
                    .unwrap();
            },
            &mut |g, _| {
                write(g);
                hyper_norm_gate_k4_outputs(
                    g,
                    &HyperNormGateK4Outputs {
                        input: &x1,
                        norm_weight: &norm_w,
                        gate_weight: &inject,
                        normalized: &n1,
                        gates: &gates,
                        rows,
                        branches: BRANCHES,
                        hidden: HIDDEN,
                        state_bf16: false,
                    },
                )
                .unwrap();
            },
        );
        let next = HyperNextGates {
            norm_weight: &next_w,
            inject: &inject,
            quarters: &q,
        };
        ab(
            &mut gpu,
            &format!("HC step rows={rows}: write + norm + k4 gate GEMV + zero_f32 (today) vs write_norm(+quarters+clear)"),
            &mut |g, _| {
                write(g);
                hyper_norm(
                    g,
                    &HyperNorm {
                        input: &x1,
                        norm_weight: &norm_w,
                        normalized: &n1,
                        branches: BRANCHES,
                        hidden: HIDDEN,
                        state_bf16: false,
                    },
                )
                .unwrap();
                g.gemv_bf16_xf32_k4_rows(&inject, &n1, &gates, BRANCHES, WIDE, None, rows)
                    .unwrap();
                g.zero_f32(&clear).unwrap();
            },
            &mut |g, _| {
                hyper_write_norm(
                    g,
                    &HyperWrite {
                        input: &x0,
                        normalized: &x0,
                        mixed: &m0,
                        gates: &g0,
                        output: &x1,
                        branches: BRANCHES,
                        hidden: HIDDEN,
                        state_bf16: false,
                    },
                    &norm_w,
                    &n1,
                    None,
                    Some(&next),
                    Some(&clear),
                )
                .unwrap();
            },
        );
    }
}
