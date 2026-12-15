// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Microbench and byte oracle of the qt53 (MQ4G128V2) nine-path expert down + combine kernel
//! (`gemv_mq4g128v2_moe_ninepath_d4_bf16rt`, Qwen4-35B-A3B AR decode, gfx1151) against candidate
//! variants of `gemv_mq4g128v2_moe_ninepath_d4_pf.hip`.
//!
//!   cargo run --release -p rdna-compute --example ninepath_down_screen -- \
//!       [--reps N] [--chain N] [--only substr] [--list]
//!
//! Synthetic experts (512 x 557,056 B of valid qt53 groups: sane f16 scale / zero, random
//! nibbles), 8 distinct experts per launch. Per variant:
//!   * `bytes`: raw output bits against the incumbent on 6 routes with a non-zero initial `out`
//!     (the kernel accumulates `out += ...`).
//!   * `chain`: 40 launches (distinct experts each, > MALL of weights) between two events after a
//!     192 MiB flush, microseconds per launch: the cold, back-to-back launch an AR step issues.
//!   * `warm`: one route relaunched back to back (weights cache-resident): the compute floor.
//! Variants are interleaved per repetition so host-load and clock drift hit all of them alike.
//! GB/s = 4,456,448 weight bytes (+ activation reads) per launch / chain time.

use rdna_compute::{DType, Gpu, GpuTensor};

const DOWN_M: usize = 2048;
const ROW_BYTES: usize = 272;
const EXPERT_BYTES: usize = DOWN_M * ROW_BYTES; // 557,056
const N_EXP: usize = 512;
const FLUSH_BYTES: usize = 192 << 20;
const WEIGHT_BYTES_PER_LAUNCH: f64 = (8 * EXPERT_BYTES) as f64;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

const INC_SRC: &str = include_str!("../../../kernels/src/gemv_mq4g128v2_moe_ninepath_d4.hip");
const PF_SRC: &str = include_str!("../../../kernels/src/gemv_mq4g128v2_moe_ninepath_d4_pf.hip");

struct Variant {
    name: String,
    src: String,
    rpb: usize,
}

fn incumbent(name: &str, rpb: usize) -> Variant {
    Variant {
        name: name.to_string(),
        src: format!(
            "#define HIPFIRE_MQ4G128V2_NINEPATH_BF16RT 1\n#define HIPFIRE_MQ4G128V2_NINEPATH_KERNEL {name}\n#define HIPFIRE_MQ4G128V2_NINEPATH_RPB {rpb}\n{INC_SRC}"
        ),
        rpb,
    }
}

fn pf(name: &str, rpb: usize, pf_rows: usize, unroll: usize, global: u32, extra: &str) -> Variant {
    Variant {
        name: name.to_string(),
        src: format!(
            "#define HIPFIRE_MQ4G128V2_NINEPATH_BF16RT 1\n#define HIPFIRE_MQ4G128V2_NINEPATH_KERNEL {name}\n#define HIPFIRE_MQ4G128V2_NINEPATH_RPB {rpb}\n#define HIPFIRE_MQ4G128V2_NINEPATH_PF {pf_rows}\n#define NINEPATH_UNROLL {unroll}\n#define NINEPATH_GLOBAL {global}\n{extra}{PF_SRC}"
        ),
        rpb,
    }
}

fn variants() -> Vec<Variant> {
    let mut v = vec![incumbent("inc_r16", 16)];
    // name, rpb, preload rows, unroll, extra defines
    for &(rpb, pfr, un, touch) in &[
        (16usize, 0usize, 16usize, 0u32),
        (16, 0, 4, 0),
        (16, 0, 16, 1),
        (16, 0, 8, 1),
        (16, 0, 4, 1),
        (16, 2, 16, 1),
        (16, 4, 16, 1),
        (8, 0, 8, 0),
        (8, 0, 8, 1),
        (8, 4, 8, 1),
        (32, 0, 16, 1),
        (4, 0, 4, 1),
    ] {
        let name = format!("pf_r{rpb}_p{pfr}_u{un}_t{touch}");
        let extra = format!("#define NINEPATH_TOUCH {touch}\n");
        v.push(pf(&name, rpb, pfr, un, 1, &extra));
    }
    // lab-only decompositions (NOT exact): where does a cold launch go?
    for (name, a, l) in [
        ("diag_noact_r16", 1, 0),
        ("diag_noload_r16", 0, 1),
        ("diag_neither_r16", 1, 1),
    ] {
        let extra = format!("#define NINEPATH_DIAG_NOACT {a}\n#define NINEPATH_DIAG_NOLOAD {l}\n");
        v.push(pf(name, 16, 0, 16, 1, &extra));
    }
    v
}

fn he<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

fn pct(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f32 * p).round() as usize]
}

fn f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

fn bytes_of_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn bytes_of_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: usize| -> usize {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let only = args
        .iter()
        .position(|a| a == "--only")
        .and_then(|i| args.get(i + 1).cloned());
    let reps = get("--reps", 40);
    let chain = get("--chain", 40);
    let mut vars = variants();
    if args.iter().any(|a| a == "--list") {
        for v in &vars {
            println!("{}", v.name);
        }
        return;
    }
    if let Some(o) = &only {
        vars.retain(|v| v.name == "inc_r16" || v.name.contains(o.as_str()));
    }

    let mut gpu = Gpu::init().expect("gpu init");
    println!(
        "arch {} variants {} reps {reps} chain {chain}",
        gpu.arch,
        vars.len()
    );

    // ---- synthetic qt53 experts ----
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut host = vec![0u8; N_EXP * EXPERT_BYTES];
    for grp in host.chunks_exact_mut(68) {
        let scale = 0.004 + 0.03 * rng.f32();
        let zero = -0.15 * rng.f32() - 0.02;
        let hdr = (f16_bits(scale) as u32) | ((f16_bits(zero) as u32) << 16);
        grp[..4].copy_from_slice(&hdr.to_le_bytes());
        for b in grp[4..].chunks_exact_mut(8) {
            b.copy_from_slice(&rng.next().to_le_bytes());
        }
    }
    let weights = he(gpu.upload_raw(&host, &[host.len()]));
    drop(host);
    let base = weights.buf.as_ptr() as u64;
    let ptr_tab: Vec<u8> = (0..N_EXP)
        .flat_map(|e| (base + (e * EXPERT_BYTES) as u64).to_le_bytes())
        .collect();
    let expert_ptrs = he(gpu.upload_raw(&ptr_tab, &[ptr_tab.len()]));

    let gate: Vec<f32> = (0..4096).map(|_| (rng.f32() - 0.5) * 6.0).collect();
    let up: Vec<f32> = (0..4096).map(|_| (rng.f32() - 0.5) * 4.0).collect();
    let sign = |rng: &mut Rng| -> Vec<f32> {
        (0..128)
            .map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 })
            .collect()
    };
    let (s1, s2) = (sign(&mut rng), sign(&mut rng));
    let up_t = he(gpu.upload_raw(&bytes_of_f32(&up), &[4096 * 4]));
    let gate_t = he(gpu.upload_raw(&bytes_of_f32(&gate), &[4096 * 4]));
    let s1_t = he(gpu.upload_raw(&bytes_of_f32(&s1), &[128 * 4]));
    let s2_t = he(gpu.upload_raw(&bytes_of_f32(&s2), &[128 * 4]));
    let tw: Vec<f32> = (0..8).map(|_| 0.05 + 0.2 * rng.f32()).collect();
    let tw_t = he(gpu.upload_raw(&bytes_of_f32(&tw), &[8 * 4]));
    let out_init: Vec<f32> = (0..DOWN_M).map(|_| rng.f32() - 0.5).collect();
    let out_t = he(gpu.alloc_tensor(&[DOWN_M], DType::F32));
    let flush = he(gpu.hip.malloc(FLUSH_BYTES));

    // route sets: 4 sets x `chain` launches, 8 distinct experts each, chain-distinct within a set
    let n_sets = 4usize;
    let mut routes: Vec<Vec<GpuTensor>> = Vec::new();
    for s in 0..n_sets {
        let mut set = Vec::new();
        for i in 0..chain {
            let idx: Vec<i32> = (0..8)
                .map(|j| (((s * chain + i) * 8 + j + s * 37) % N_EXP) as i32)
                .collect();
            set.push(he(gpu.upload_raw(&bytes_of_i32(&idx), &[8 * 4])));
        }
        routes.push(set);
    }

    for v in &vars {
        he(gpu.ensure_kernel_public(&v.name, &v.src, &v.name));
    }

    let launch = |gpu: &Gpu, v: &Variant, idx: &GpuTensor| {
        let mut b = hip_bridge::KernargBlob::new();
        b.push_ptr(expert_ptrs.buf.as_ptr());
        b.push_ptr(idx.buf.as_ptr());
        b.push_ptr(tw_t.buf.as_ptr());
        b.push_ptr(gate_t.buf.as_ptr());
        b.push_ptr(up_t.buf.as_ptr());
        b.push_ptr(s1_t.buf.as_ptr());
        b.push_ptr(s2_t.buf.as_ptr());
        b.push_ptr(out_t.buf.as_ptr());
        b.push_i32(DOWN_M as i32);
        b.push_i32(512);
        b.push_i32(N_EXP as i32);
        b.pad_to(16);
        he(gpu.launch_kernel_blob(
            &v.name,
            [(DOWN_M / v.rpb) as u32, 1, 1],
            [256, 1, 1],
            0,
            b.as_mut_slice(),
        ));
    };

    // ---- bytes ----
    let out_bytes = bytes_of_f32(&out_init);
    let mut ref_out: Vec<Vec<u32>> = Vec::new();
    let mut byte_ok: Vec<bool> = Vec::new();
    for (vi, v) in vars.iter().enumerate() {
        let mut ok = true;
        for (ri, r) in [0usize, 1, 2, 3, 5, 11].iter().enumerate() {
            he(gpu.hip.memcpy_htod(&out_t.buf, &out_bytes));
            launch(&gpu, v, &routes[r % n_sets][r % chain]);
            he(gpu.hip.device_synchronize());
            let got: Vec<u32> = he(gpu.download_f32(&out_t))
                .iter()
                .map(|x| x.to_bits())
                .collect();
            if vi == 0 {
                ref_out.push(got);
            } else if got != ref_out[ri] {
                if !v.name.starts_with("diag_") {
                    ok = false;
                }
                let bad = got.iter().zip(&ref_out[ri]).filter(|(a, b)| a != b).count();
                if !v.name.starts_with("diag_") {
                    println!("MISMATCH {} route {ri}: {bad}/{DOWN_M} words", v.name);
                }
            }
        }
        byte_ok.push(ok);
    }

    // ---- timing ----
    let e0 = he(gpu.hip.event_create());
    let e1 = he(gpu.hip.event_create());
    let mut chain_us: Vec<Vec<f32>> = vec![Vec::new(); vars.len()];
    let mut warm_us: Vec<Vec<f32>> = vec![Vec::new(); vars.len()];
    let nv = vars.len();
    for rep in 0..reps + 2 {
        for k in 0..nv {
            let vi = (k + rep) % nv;
            let v = &vars[vi];
            he(gpu.hip.memcpy_htod(&out_t.buf, &out_bytes));
            he(gpu.hip.memset(&flush, (rep & 0xff) as i32, FLUSH_BYTES));
            he(gpu.hip.event_record(&e0, None));
            for i in 0..chain {
                launch(&gpu, v, &routes[rep % n_sets][i]);
            }
            he(gpu.hip.event_record(&e1, None));
            he(gpu.hip.event_synchronize(&e1));
            let c = he(gpu.hip.event_elapsed_ms(&e0, &e1)) * 1000.0 / chain as f32;
            // warm: one route repeated
            let wr = &routes[rep % n_sets][rep % chain];
            launch(&gpu, v, wr);
            he(gpu.hip.event_record(&e0, None));
            for _ in 0..chain {
                launch(&gpu, v, wr);
            }
            he(gpu.hip.event_record(&e1, None));
            he(gpu.hip.event_synchronize(&e1));
            let w = he(gpu.hip.event_elapsed_ms(&e0, &e1)) * 1000.0 / chain as f32;
            if rep >= 2 {
                chain_us[vi].push(c);
                warm_us[vi].push(w);
            }
        }
    }

    println!(
        "{:<28} {:>6} {:>9} {:>9} {:>9} {:>8} {:>9} {:>7}",
        "variant", "bytes", "chain_p10", "chain_med", "chain_p90", "GB/s", "warm_med", "vs inc"
    );
    let inc_med = pct(&mut chain_us[0].clone(), 0.5);
    for (vi, v) in vars.iter().enumerate() {
        let p10 = pct(&mut chain_us[vi].clone(), 0.1);
        let med = pct(&mut chain_us[vi].clone(), 0.5);
        let p90 = pct(&mut chain_us[vi].clone(), 0.9);
        let w = pct(&mut warm_us[vi].clone(), 0.5);
        println!(
            "{:<28} {:>6} {:>9.2} {:>9.2} {:>9.2} {:>8.1} {:>9.2} {:>+7.2}",
            v.name,
            if v.name.starts_with("diag_") {
                "n/a"
            } else if byte_ok[vi] {
                "same"
            } else {
                "DIFF"
            },
            p10,
            med,
            p90,
            WEIGHT_BYTES_PER_LAUNCH / (med as f64 * 1e3),
            w,
            med - inc_med
        );
    }
    let bad = byte_ok.iter().filter(|b| !**b).count();
    println!("DONE variants={} byte_mismatch_variants={bad}", vars.len());
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
