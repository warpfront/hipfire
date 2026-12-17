// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Lab gate (O1): the seed-matched split gate/up of the Qwen4 35B-A3B few-row MoE stage
//! (`gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt`,
//! `kernels/src/qwen4_gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt.gfx1151.hip`) against
//! N launches of the single-row paired kernel
//! (`gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt`), one per row, at the production geometry
//! (M = 1024, K = 2048, 256 distinct experts, top-8), N = 1..=8.
//!
//! The CONTROL is the candidate split with the incumbent term-0 gate order selected through the lab
//! control switch, plus two `bf16_round_trip_f32` launches. It must differ from the paired reference
//! in the gate plane and never in the up plane; otherwise the reference pin is wrong.
//!
//! The discriminator puts `x0 = 1 + 2^-23`, `x1 = -x0` and nibbles 3, 3 (scale 1, zero 0, so
//! `w0 = w1 = 3`) at one unroll position at a time (both loop trips, groups 0..=3, lanes 0, 15,
//! 16, 31): the paired kernel and candidate store `b4000000` in both planes; the control stores
//! `34000000` in the gate plane and `b4000000` in the up plane.
//!
//! `#[ignore]`d: needs an exact gfx1151 device, no model files.
//!
//!   cargo test -p rdna-compute --release --features lab --test moe_gate_up_split_rows \
//!       -- --ignored --nocapture --test-threads=1
#![cfg(feature = "lab")]

use rdna_compute::{DType, Gpu, GpuTensor};

const HIDDEN: usize = 2048;
const N_EXP: usize = 256;
const K_TOP: usize = 8;
const MI: usize = 512;
const M: usize = 2 * MI;
const MAXL: usize = 8;
const PLANE: usize = K_TOP * MI; // words per row and plane
const POISON: u32 = 0x7FC0_DEAD;

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f32_unit(&mut self) -> f32 {
        let a = self.next_u32() & 0x7F_FFFF;
        f32::from_bits(0x3F80_0000 | a) - 1.0
    }
    fn f32_signed(&mut self) -> f32 {
        let v = self.f32_unit();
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
    fn below(&mut self, n: usize) -> usize {
        self.next_u32() as usize % n
    }
}

fn f32_bytes(d: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, d.len() * 4) }
}
fn i32_bytes(d: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, d.len() * 4) }
}
fn upload_u8(gpu: &mut Gpu, data: &[u8]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[data.len()], DType::Raw)
        .expect("alloc u8");
    gpu.hip.memcpy_htod(&t.buf, data).expect("htod u8");
    t
}
fn upload_u64(gpu: &mut Gpu, data: &[u64]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    upload_u8(gpu, bytes)
}
fn poisoned(gpu: &mut Gpu, n: usize) -> GpuTensor {
    let t = gpu.alloc_tensor(&[n], DType::F32).expect("alloc poison");
    poison(gpu, &t, n);
    t
}
fn poison(gpu: &mut Gpu, t: &GpuTensor, n: usize) {
    let v = vec![POISON; n];
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n * 4) };
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("poison");
}
fn put_f32(gpu: &mut Gpu, t: &GpuTensor, off: usize, data: &[f32]) {
    let view = t.sub_offset(off, data.len());
    gpu.hip
        .memcpy_htod(&view.buf, f32_bytes(data))
        .expect("put");
}
fn put_i32(gpu: &mut Gpu, t: &GpuTensor, off: usize, data: &[i32]) {
    let view = t.sub_offset(off, data.len());
    gpu.hip
        .memcpy_htod(&view.buf, i32_bytes(data))
        .expect("put");
}
fn dl(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    gpu.hip.memcpy_dtoh(bytes, &t.buf).expect("dtoh");
    out
}
fn sync(gpu: &Gpu) {
    gpu.hip.device_synchronize().expect("sync");
}

fn require_gfx1151() -> Gpu {
    let gpu = Gpu::init().expect("GPU required");
    assert!(
        gpu.arch_caps.is_gfx1151(),
        "this gate requires an exact gfx1151 device (got {})",
        gpu.arch
    );
    gpu
}

/// MQ4G256V2 (qt=44) rows: `groups` x 136 B of random headers and nibbles.
fn synth_qt44(rows: usize, groups: usize, seed: u64, sc_lo: u32, sc_hi: u32) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = vec![0u8; rows * groups * 136];
    for r in 0..rows * groups {
        let off = r * 136;
        for half in 0..2 {
            let sc = rng.f16_normal(sc_lo, sc_hi, false);
            let zp = rng.f16_normal(sc_lo - 1, sc_hi, true);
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

struct Weights {
    gu_ptrs: GpuTensor,
    _keep: Vec<GpuTensor>,
}

/// 256 DISTINCT experts (no blob sharing). Every 16th expert carries encoder-style degenerate
/// groups (scale 0, nibbles 0) in every other group, so constant groups are covered.
fn build_weights(gpu: &mut Gpu, seed: u64) -> Weights {
    let mut keep = Vec::new();
    let mut tab = Vec::new();
    for e in 0..N_EXP {
        let mut bytes = synth_qt44(M, 8, seed.wrapping_mul(31) ^ (0x100 + e as u64), 7, 9);
        if e % 16 == 15 {
            for r in 0..M {
                for g in (0..8).step_by(2) {
                    let off = (r * 8 + g) * 136;
                    bytes[off..off + 2].fill(0);
                    bytes[off + 4..off + 6].fill(0);
                    bytes[off + 8..off + 136].fill(0);
                }
            }
        }
        let t = upload_u8(gpu, &bytes);
        tab.push(t.buf.as_ptr() as u64);
        keep.push(t);
    }
    let gu_ptrs = upload_u64(gpu, &tab);
    Weights {
        gu_ptrs,
        _keep: keep,
    }
}

// ---------------------------------------------------------------------------
// Routing scenarios (per row, 8 slots)
// ---------------------------------------------------------------------------

type Ids = Vec<[i32; K_TOP]>;

fn distinct_ids(rng: &mut Lcg, pool: &[i32], k: usize) -> [i32; K_TOP] {
    let mut out = [0i32; K_TOP];
    let mut taken: Vec<i32> = Vec::new();
    while taken.len() < k {
        let c = pool[rng.below(pool.len())];
        if !taken.contains(&c) {
            taken.push(c);
        }
    }
    out[..k].copy_from_slice(&taken);
    out
}

fn scenario_ids(kind: &str, n: usize, seed: u64) -> Ids {
    let mut rng = Lcg(0xDED0_0000 ^ seed.wrapping_mul(0x9E37_79B9));
    let all: Vec<i32> = (0..N_EXP as i32).collect();
    let base = distinct_ids(&mut rng, &all, K_TOP);
    (0..n)
        .map(|l| match kind {
            "same" => base,
            "rotated" => {
                let mut r = base;
                r.rotate_left(l % K_TOP);
                r
            }
            "partial" => {
                let mut r = base;
                let fresh = distinct_ids(&mut rng, &all, K_TOP);
                for i in 4..K_TOP {
                    if !r[..i].contains(&fresh[i]) && !base[..4].contains(&fresh[i]) {
                        r[i] = fresh[i];
                    }
                }
                let mut seen = Vec::new();
                for v in r.iter_mut() {
                    while seen.contains(v) {
                        *v = (*v + 1) % N_EXP as i32;
                    }
                    seen.push(*v);
                }
                r
            }
            "disjoint" => {
                let mut r = [0i32; K_TOP];
                for (i, v) in r.iter_mut().enumerate() {
                    *v = ((l * K_TOP + i) * 3 + 1) as i32 % N_EXP as i32;
                }
                r
            }
            "random256" => distinct_ids(&mut rng, &all, K_TOP),
            "small12" => {
                let pool: Vec<i32> = (0..12).map(|i| (i * 21 + 5) as i32).collect();
                distinct_ids(&mut rng, &pool, K_TOP)
            }
            "small20" => {
                let pool: Vec<i32> = (0..20).map(|i| (i * 13 + 2) as i32).collect();
                distinct_ids(&mut rng, &pool, K_TOP)
            }
            "slotshift" => {
                let mut r = [0i32; K_TOP];
                for i in 0..K_TOP {
                    r[(i + l) % K_TOP] = base[i];
                }
                r
            }
            "invalid" => {
                // out-of-range ids (-1 and 256) mixed with valid ones.
                let mut r = distinct_ids(&mut rng, &[3, 77, 200, 9, 140, 31], 6);
                r[6] = 256;
                r[7] = -1;
                if l % 3 == 0 {
                    r[6] = -1;
                    r[7] = 256;
                }
                r
            }
            other => panic!("unknown scenario {other}"),
        })
        .collect()
}

const KINDS: [&str; 10] = [
    "same",
    "rotated",
    "partial",
    "disjoint",
    "random256",
    "small12",
    "small20",
    "slotshift",
    "random256",
    "invalid",
];

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

const X_MODES: usize = 7;

fn make_x(seed: u64, lane: usize) -> Vec<f32> {
    let mut rng = Lcg(0xA3B0_D0D0 ^ seed.wrapping_mul(0x9E37_79B9) ^ ((lane as u64) << 40));
    let mode = (seed as usize + lane) % X_MODES;
    let mag = 0.25 + ((seed as usize + lane) % 5) as f32 * 0.75;
    let mut x: Vec<f32> = (0..HIDDEN)
        .map(|i| match mode {
            // wide dynamic range
            1 => rng.f32_signed() * 10f32.powi((rng.below(9) as i32) - 4),
            // exact / negative zeros and sparse
            2 => match rng.below(6) {
                0 => 0.0,
                1 => -0.0,
                _ => rng.f32_signed() * mag,
            },
            // alternating large / tiny
            3 => {
                if i % 2 == 0 {
                    rng.f32_signed() * 1.0e4
                } else {
                    rng.f32_signed() * 1.0e-4
                }
            }
            // BF16 ties and neighbours: low half 0x8000 / 0x7FFF / 0x8001 / 0
            4 => {
                let hi = ((rng.next_u32() & 1) << 15)
                    | ((120 + rng.next_u32() % 16) << 7)
                    | (rng.next_u32() & 0x7F);
                let lo = [0x8000u32, 0x7FFF, 0x8001, 0][rng.below(4)];
                f32::from_bits((hi << 16) | lo)
            }
            _ => rng.f32_signed() * mag,
        })
        .collect();
    match mode {
        // constant groups: each 256-block one value (some blocks zero)
        5 => {
            for g in 0..HIDDEN / 256 {
                let v = if rng.below(4) == 0 {
                    0.0
                } else {
                    rng.f32_signed() * mag
                };
                x[g * 256..(g + 1) * 256].fill(v);
            }
        }
        // cancellation pairs: x[2i+1] = -x[2i] up to one ulp
        6 => {
            for i in 0..HIDDEN / 2 {
                let a = 1.0 + rng.f32_unit();
                let ulp = (rng.next_u32() % 3) as i32 - 1;
                let b = f32::from_bits((a.to_bits() as i32 + ulp) as u32);
                x[2 * i] = a;
                x[2 * i + 1] = -b;
            }
        }
        _ => {}
    }
    x
}

// ---------------------------------------------------------------------------
// Arms
// ---------------------------------------------------------------------------

struct Rig {
    idx: GpuTensor,
    x: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
}

fn alloc_rig(gpu: &mut Gpu) -> Rig {
    Rig {
        idx: poisoned(gpu, MAXL * K_TOP),
        x: poisoned(gpu, MAXL * HIDDEN),
        gate: poisoned(gpu, MAXL * PLANE),
        up: poisoned(gpu, MAXL * PLANE),
    }
}

fn load_inputs(gpu: &mut Gpu, rig: &Rig, ids: &Ids, xs: &[Vec<f32>]) {
    for (r, (i, x)) in ids.iter().zip(xs).enumerate() {
        put_i32(gpu, &rig.idx, r * K_TOP, i);
        put_f32(gpu, &rig.x, r * HIDDEN, x);
    }
}

fn clear_outputs(gpu: &mut Gpu, rig: &Rig) {
    poison(gpu, &rig.gate, MAXL * PLANE);
    poison(gpu, &rig.up, MAXL * PLANE);
}

/// N launches of the single-row paired bf16rt kernel, one per row.
fn run_reference(gpu: &mut Gpu, w: &Weights, rig: &Rig, n: usize) -> (Vec<u32>, Vec<u32>) {
    clear_outputs(gpu, rig);
    for r in 0..n {
        gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt(
            &w.gu_ptrs,
            &rig.idx.sub_offset(r * K_TOP, K_TOP),
            &rig.x.sub_offset(r * HIDDEN, HIDDEN),
            &rig.gate.sub_offset(r * PLANE, PLANE),
            &rig.up.sub_offset(r * PLANE, PLANE),
            M,
            HIDDEN,
        )
        .expect("reference launch");
    }
    sync(gpu);
    (
        dl(gpu, &rig.gate, MAXL * PLANE),
        dl(gpu, &rig.up, MAXL * PLANE),
    )
}

/// One launch of the candidate over N rows.
fn run_candidate(gpu: &mut Gpu, w: &Weights, rig: &Rig, n: usize) -> (Vec<u32>, Vec<u32>) {
    clear_outputs(gpu, rig);
    launch_candidate(gpu, w, rig, n);
    sync(gpu);
    (
        dl(gpu, &rig.gate, MAXL * PLANE),
        dl(gpu, &rig.up, MAXL * PLANE),
    )
}

fn launch_candidate(gpu: &mut Gpu, w: &Weights, rig: &Rig, n: usize) {
    gpu.gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt(
        &w.gu_ptrs, &rig.idx, &rig.x, &rig.gate, &rig.up, M, HIDDEN, K_TOP, n,
    )
    .expect("candidate launch");
}

/// The incumbent-order candidate split + two bf16 round trips over the N live rows of each plane.
fn launch_control(gpu: &mut Gpu, w: &Weights, rig: &Rig, n: usize) {
    rdna_compute::gemv::gu_screen::set_incumbent_control(true);
    launch_candidate(gpu, w, rig, n);
    rdna_compute::gemv::gu_screen::set_incumbent_control(false);
    gpu.bf16_round_trip_f32(&rig.gate.sub_offset(0, n * PLANE))
        .expect("control rt gate");
    gpu.bf16_round_trip_f32(&rig.up.sub_offset(0, n * PLANE))
        .expect("control rt up");
}

fn run_control(gpu: &mut Gpu, w: &Weights, rig: &Rig, n: usize) -> (Vec<u32>, Vec<u32>) {
    clear_outputs(gpu, rig);
    launch_control(gpu, w, rig, n);
    sync(gpu);
    (
        dl(gpu, &rig.gate, MAXL * PLANE),
        dl(gpu, &rig.up, MAXL * PLANE),
    )
}

#[derive(Default, Clone, Copy)]
struct Tally {
    words: usize,
    gate_bad: usize,
    up_bad: usize,
    guard_bad: usize,
}

/// Compares the N live rows of both planes and checks every guard word past them.
fn compare(
    tag: &str,
    n: usize,
    got: &(Vec<u32>, Vec<u32>),
    want: &(Vec<u32>, Vec<u32>),
    t: &mut Tally,
    first: &mut Option<String>,
) {
    for (plane, g, wnt) in [("gate", &got.0, &want.0), ("up", &got.1, &want.1)] {
        for i in 0..n * PLANE {
            t.words += 1;
            if g[i] != wnt[i] {
                if plane == "gate" {
                    t.gate_bad += 1;
                } else {
                    t.up_bad += 1;
                }
                if first.is_none() {
                    *first = Some(format!(
                        "{tag}: {plane} row {} slot {} col {}: got {:08x} want {:08x}",
                        i / PLANE,
                        (i % PLANE) / MI,
                        i % MI,
                        g[i],
                        wnt[i]
                    ));
                }
            }
        }
        for (i, v) in g.iter().enumerate().skip(n * PLANE) {
            if *v != POISON {
                t.guard_bad += 1;
                if first.is_none() {
                    *first = Some(format!(
                        "{tag}: {plane} guard word {i} overwritten: {v:08x}"
                    ));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// O1 oracle
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs an exact gfx1151 GPU"]
fn o1_split_rows_equals_paired_singleton_hw() {
    let mut gpu = require_gfx1151();
    let w = build_weights(&mut gpu, 5);
    let rig = alloc_rig(&mut gpu);
    let mut fatal: Vec<String> = Vec::new();
    eprintln!(
        "{:<3} {:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "N", "scenarios", "words", "cand_gate", "cand_up", "cand_grd", "ctrl_gate", "ctrl_up"
    );
    for n in 1..=MAXL {
        let mut cand = Tally::default();
        let mut ctrl = Tally::default();
        let mut scenarios = 0usize;
        let mut first_cand = None;
        let mut first_ctrl = None;
        for (ki, kind) in KINDS.iter().enumerate() {
            for seed in [3u64, 11] {
                let seed = seed + ki as u64 * 101 + n as u64;
                let ids = scenario_ids(kind, n, seed);
                let xs: Vec<Vec<f32>> = (0..n).map(|l| make_x(seed, l)).collect();
                load_inputs(&mut gpu, &rig, &ids, &xs);
                let want = run_reference(&mut gpu, &w, &rig, n);
                let tag = format!("N={n} {kind} seed={seed}");
                let got = run_candidate(&mut gpu, &w, &rig, n);
                compare(&tag, n, &got, &want, &mut cand, &mut first_cand);
                let c = run_control(&mut gpu, &w, &rig, n);
                compare(&tag, n, &c, &want, &mut ctrl, &mut first_ctrl);
                scenarios += 1;
            }
        }
        eprintln!(
            "{n:<3} {scenarios:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            cand.words, cand.gate_bad, cand.up_bad, cand.guard_bad, ctrl.gate_bad, ctrl.up_bad
        );
        if let Some(f) = &first_cand {
            fatal.push(format!("K-a candidate: {f}"));
        }
        if cand.gate_bad + cand.up_bad + cand.guard_bad != 0 {
            fatal.push(format!(
                "K-a N={n}: candidate differs from the paired singleton"
            ));
        }
        if ctrl.up_bad != 0 {
            fatal.push(format!(
                "K-b N={n}: control up mismatches {} (first: {:?})",
                ctrl.up_bad, first_ctrl
            ));
        }
        if ctrl.gate_bad == 0 {
            fatal.push(format!("K-b N={n}: control shows no gate mismatch"));
        }
        if ctrl.guard_bad != 0 {
            fatal.push(format!(
                "N={n}: control overwrote {} guard words",
                ctrl.guard_bad
            ));
        }
        if let Some(f) = &first_ctrl {
            eprintln!("  control first gate mismatch: {f}");
        }
    }
    assert!(fatal.is_empty(), "O1 failed:\n{}", fatal.join("\n"));
}

#[test]
#[ignore = "needs an exact gfx1151 GPU"]
fn o1_split_rows_back_to_back_and_locality_hw() {
    let mut gpu = require_gfx1151();
    let w = build_weights(&mut gpu, 5);
    let rig = alloc_rig(&mut gpu);
    let n = MAXL;
    let ids = scenario_ids("random256", n, 77);
    let mut xs: Vec<Vec<f32>> = (0..n).map(|l| make_x(77, l)).collect();
    load_inputs(&mut gpu, &rig, &ids, &xs);
    let want = run_reference(&mut gpu, &w, &rig, n);

    // 200 back-to-back launches into two alternating output sets, no sync between.
    let rig2 = alloc_rig(&mut gpu);
    put_i32(&mut gpu, &rig2.idx, 0, &ids.concat());
    put_f32(&mut gpu, &rig2.x, 0, &xs.concat());
    clear_outputs(&mut gpu, &rig);
    clear_outputs(&mut gpu, &rig2);
    for i in 0..200 {
        let r = if i % 2 == 0 { &rig } else { &rig2 };
        launch_candidate(&mut gpu, &w, r, n);
    }
    sync(&gpu);
    let mut t = Tally::default();
    let mut first = None;
    for r in [&rig, &rig2] {
        let got = (
            dl(&gpu, &r.gate, MAXL * PLANE),
            dl(&gpu, &r.up, MAXL * PLANE),
        );
        compare("200 back-to-back", n, &got, &want, &mut t, &mut first);
    }
    eprintln!(
        "back-to-back: words {} gate_bad {} up_bad {} guard_bad {}",
        t.words, t.gate_bad, t.up_bad, t.guard_bad
    );
    assert_eq!(t.gate_bad + t.up_bad + t.guard_bad, 0, "{first:?}");

    // One perturbed input bit changes that row only.
    let base = run_candidate(&mut gpu, &w, &rig, n);
    for r in [0usize, 3, 7] {
        let saved = xs[r].clone();
        // an even index (the large value of the alternating-magnitude rows) and the top
        // mantissa bit, so the flip survives the BF16 rounding of the stored values
        let p = 1000;
        xs[r][p] = f32::from_bits(xs[r][p].to_bits() ^ (1 << 22));
        load_inputs(&mut gpu, &rig, &ids, &xs);
        let got = run_candidate(&mut gpu, &w, &rig, n);
        let want_p = run_reference(&mut gpu, &w, &rig, n);
        let mut t = Tally::default();
        let mut first = None;
        compare(
            &format!("perturbed row {r}"),
            n,
            &got,
            &want_p,
            &mut t,
            &mut first,
        );
        assert_eq!(t.gate_bad + t.up_bad + t.guard_bad, 0, "{first:?}");
        let mut other_rows_moved = 0usize;
        let mut this_row_moved = 0usize;
        for row in 0..n {
            for plane in 0..2 {
                let (g, b) = if plane == 0 {
                    (&got.0, &base.0)
                } else {
                    (&got.1, &base.1)
                };
                let moved = (0..PLANE)
                    .filter(|i| g[row * PLANE + i] != b[row * PLANE + i])
                    .count();
                if row == r {
                    this_row_moved += moved;
                } else {
                    other_rows_moved += moved;
                }
            }
        }
        eprintln!(
            "perturb row {r}: row words changed {this_row_moved}, other rows {other_rows_moved}"
        );
        assert_eq!(other_rows_moved, 0, "perturbing row {r} moved another row");
        assert!(this_row_moved > 0, "perturbing row {r} changed nothing");
        xs[r] = saved;
    }
}

// ---------------------------------------------------------------------------
// Discriminator
// ---------------------------------------------------------------------------

/// Expert whose every row has nibbles 3, 3 (scale 1, zero 0) at weights (l*8, l*8+1) of
/// group `g` for lane `l` only; everything else is weight 0.
fn discriminator_expert(g: usize, lane: usize) -> Vec<u8> {
    let mut out = vec![0u8; M * 8 * 136];
    for r in 0..M {
        for gg in 0..8 {
            let off = (r * 8 + gg) * 136;
            for half in 0..2 {
                out[off + 4 * half..off + 4 * half + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
            }
            if gg == g {
                out[off + 8 + 4 * lane] = 0x33;
            }
        }
    }
    out
}

#[test]
#[ignore = "needs an exact gfx1151 GPU"]
fn o1_discriminator_every_unroll_position_hw() {
    let mut gpu = require_gfx1151();
    // positions: both loop trips (group = q*4 + j), lanes 0, 15, 16, 31
    let mut positions = Vec::new();
    for g in 0..8usize {
        for lane in [0usize, 15, 16, 31] {
            positions.push((g, lane));
        }
    }
    assert_eq!(positions.len(), 32);
    let mut keep = Vec::new();
    let mut tab = Vec::new();
    for &(g, lane) in &positions {
        let t = upload_u8(&mut gpu, &discriminator_expert(g, lane));
        tab.push(t.buf.as_ptr() as u64);
        keep.push(t);
    }
    let w = Weights {
        gu_ptrs: upload_u64(&mut gpu, &tab),
        _keep: keep,
    };
    let rig = alloc_rig(&mut gpu);
    let x0 = f32::from_bits(0x3F80_0001); // 1 + 2^-23
    let mut x = vec![0.0f32; HIDDEN];
    for pair in 0..HIDDEN / 2 {
        x[2 * pair] = x0;
        x[2 * pair + 1] = -x0;
    }
    // rows 0..=3 x slots 0..=7 = 32 positions; each row sees every position once
    let n = 4;
    let ids: Ids = (0..n)
        .map(|r| {
            let mut a = [0i32; K_TOP];
            for (s, v) in a.iter_mut().enumerate() {
                *v = (r * K_TOP + s) as i32;
            }
            a
        })
        .collect();
    let xs = vec![x; n];
    load_inputs(&mut gpu, &rig, &ids, &xs);
    let reference = run_reference(&mut gpu, &w, &rig, n);
    let cand = run_candidate(&mut gpu, &w, &rig, n);
    let ctrl = run_control(&mut gpu, &w, &rig, n);
    let (mut ref_ok, mut cand_ok, mut ctrl_ok) = (0usize, 0usize, 0usize);
    for (name, planes, gate_want, up_want, ok) in [
        (
            "paired",
            &reference,
            0xB400_0000u32,
            0xB400_0000u32,
            &mut ref_ok,
        ),
        ("candidate", &cand, 0xB400_0000, 0xB400_0000, &mut cand_ok),
        ("control", &ctrl, 0x3400_0000, 0xB400_0000, &mut ctrl_ok),
    ] {
        for r in 0..n {
            for s in 0..K_TOP {
                for c in 0..MI {
                    let i = r * PLANE + s * MI + c;
                    let (g, u) = (planes.0[i], planes.1[i]);
                    assert!(
                        g == gate_want && u == up_want,
                        "{name} row {r} slot {s} (group {}, lane {}) col {c}: gate {g:08x} up {u:08x}, want {gate_want:08x}/{up_want:08x}",
                        positions[r * K_TOP + s].0,
                        positions[r * K_TOP + s].1
                    );
                    *ok += 1;
                }
            }
        }
    }
    eprintln!(
        "discriminator: 32 positions; paired {ref_ok} words b4000000/b4000000, candidate {cand_ok} words b4000000/b4000000, control {ctrl_ok} words 34000000/b4000000"
    );
}

// ---------------------------------------------------------------------------
// Timing (diagnostic only)
// ---------------------------------------------------------------------------

fn stats(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0])
}

#[test]
#[ignore = "needs an exact gfx1151 GPU; timing (run with --class timing), diagnostic only"]
fn o1_split_rows_timing_hw() {
    let mut gpu = require_gfx1151();
    let w = build_weights(&mut gpu, 5);
    let rig = alloc_rig(&mut gpu);
    let ev0 = gpu.hip.event_create().unwrap();
    let ev1 = gpu.hip.event_create().unwrap();
    let iters = 300usize;
    eprintln!(
        "hipEvent timing per sequence (us), warm back-to-back, {iters} iters; diagnostic only"
    );
    eprintln!(
        "{:<10} {:<3} {:<26} {:>9} {:>9}",
        "routing", "N", "arm", "median", "min"
    );
    for kind in ["random256", "same"] {
        for n in 2..=MAXL {
            let ids = scenario_ids(kind, n, 9);
            let xs: Vec<Vec<f32>> = (0..n).map(|l| make_x(9, l)).collect();
            load_inputs(&mut gpu, &rig, &ids, &xs);
            for arm in ["paired x N", "term-0 gate control + 2 RT", "candidate"] {
                let run = |gpu: &mut Gpu| match arm {
                    "paired x N" => {
                        for r in 0..n {
                            gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt(
                                &w.gu_ptrs,
                                &rig.idx.sub_offset(r * K_TOP, K_TOP),
                                &rig.x.sub_offset(r * HIDDEN, HIDDEN),
                                &rig.gate.sub_offset(r * PLANE, PLANE),
                                &rig.up.sub_offset(r * PLANE, PLANE),
                                M,
                                HIDDEN,
                            )
                            .unwrap();
                        }
                    }
                    "term-0 gate control + 2 RT" => launch_control(gpu, &w, &rig, n),
                    _ => launch_candidate(gpu, &w, &rig, n),
                };
                for _ in 0..20 {
                    run(&mut gpu);
                }
                sync(&gpu);
                let mut s = Vec::with_capacity(iters);
                for _ in 0..iters {
                    gpu.hip.event_record(&ev0, None).unwrap();
                    run(&mut gpu);
                    gpu.hip.event_record(&ev1, None).unwrap();
                    gpu.hip.event_synchronize(&ev1).unwrap();
                    s.push(gpu.hip.event_elapsed_ms(&ev0, &ev1).unwrap() as f64 * 1000.0);
                }
                let (med, min) = stats(s);
                eprintln!("{kind:<10} {n:<3} {arm:<26} {med:>9.1} {min:>9.1}");
            }
        }
    }
    gpu.hip.event_destroy(ev0).unwrap();
    gpu.hip.event_destroy(ev1).unwrap();
}
