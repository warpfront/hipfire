//! Byte-exact fixture and timing for the fused Inkling-2 prefill router
//! (`Gpu::inkling2_router_prefill_fused`, gfx1201) against the production
//! chain it replaces: `gemm_f16_wmma_cols_gfx12` + `ffn_moe_router_topk_f32`
//! (`SigmoidBiasRenorm`, eps 1e-20) + `moe_scatter_fused_k8`.
//!
//! Every output is compared as raw bytes: top-8 ids, weights, counts, offsets,
//! the full sorted-slot table, the full tile table and the inverse map, under
//! uniform, skewed, tie, NaN / inf, signed-zero and degenerate-bias inputs, at
//! several shapes. The fused kernel never emits an out-of-range rank (a NaN or
//! -inf selection score ranks lowest but stays selectable), so the all-NaN and
//! all--inf rows are the nearest "invalid score" cases; the unrouted-id
//! contract belongs to the unchanged placement kernels and is covered by
//! `test_moe_scatter_permute_k8`.
//!
//! Run:
//!   cargo run --release -p rdna-compute --example test_inkling2_router_fused

use rdna_compute::ffn_activation::{MoeRouterTopK, RouterKind};
use rdna_compute::{DType, Gpu, GpuTensor};

const E: usize = 128;
const TOPK: usize = 8;
const BLOCK_M: usize = 16;
const EPS: f32 = 1e-20;
const SCALE: f32 = 2.5;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit().max(1e-7), self.unit());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
    }
}

fn f16_bits(x: f32) -> u16 {
    // Round-to-nearest-even f32 -> f16.
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && (half & 1) == 1) {
            1
        } else {
            0
        };
        return sign | (half + r) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        1
    } else {
        0
    };
    sign | (half + r) as u16
}

fn bytes_of_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn upload_i32(gpu: &mut Gpu, data: &[i32]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[data.len() * 4], DType::Raw)
        .expect("alloc i32");
    gpu.hip
        .memcpy_htod(&t.buf, bytes_of_i32(data))
        .expect("htod i32");
    t
}

fn download_i32(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<i32> {
    let mut d = vec![0i32; n];
    let b: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr() as *mut u8, n * 4) };
    gpu.hip.memcpy_dtoh(b, &t.buf).expect("dtoh");
    d
}

struct Outs {
    idx: GpuTensor,
    w: GpuTensor,
    counts: GpuTensor,
    offsets: GpuTensor,
    sorted: GpuTensor,
    tiles: GpuTensor,
    inv: GpuTensor,
    part: GpuTensor,
}

fn poisoned(gpu: &mut Gpu, n: usize, m_total: usize) -> Outs {
    let slots = n * TOPK;
    let p = |gpu: &mut Gpu, len: usize, v: i32| upload_i32(gpu, &vec![v; len]);
    Outs {
        idx: p(gpu, slots, 0x5a5a_5a5a),
        w: p(gpu, slots, 0x5a5a_5a5a),
        counts: p(gpu, E, 0x5a5a_5a5a),
        offsets: p(gpu, E + 1, 0x5a5a_5a5a),
        sorted: p(gpu, m_total, 0x5a5a_5a5a),
        tiles: p(gpu, m_total / BLOCK_M, 0x5a5a_5a5a),
        inv: p(gpu, slots, 0x5a5a_5a5a),
        part: p(gpu, n / 32 * E, 0x5a5a_5a5a),
    }
}

fn m_total_bound(slots: usize) -> usize {
    let raw = slots + slots.min(E) * (BLOCK_M - 1);
    raw.div_ceil(BLOCK_M) * BLOCK_M
}

struct Case {
    name: String,
    n: usize,
    k: usize,
    w: Vec<u16>,
    x: Vec<f32>,
    bias: Vec<f32>,
}

fn base(n: usize, k: usize, seed: u64) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    let mut r = Rng(seed);
    let w: Vec<u16> = (0..E * k).map(|_| f16_bits(r.normal() * 0.04)).collect();
    let x: Vec<f32> = (0..n * k).map(|_| r.normal()).collect();
    let bias: Vec<f32> = (0..E).map(|_| (r.unit() - 0.5) * 0.2).collect();
    (w, x, bias)
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for &(n, k) in &[
        (2048usize, 2304usize),
        (512, 2304),
        (4096, 2304),
        (1024, 2048),
        (2080, 2304),
    ] {
        let (w, x, bias) = base(n, k, 0x9e37_79b9 ^ (n as u64 * 31 + k as u64));
        v.push(Case {
            name: format!("uniform n={n} k={k}"),
            n,
            k,
            w: w.clone(),
            x: x.clone(),
            bias: bias.clone(),
        });
        if n == 2048 {
            // Skewed: 10 experts dominate through bias and through large weights.
            let mut b = bias.clone();
            for (i, bb) in b.iter_mut().enumerate().take(10) {
                *bb += 3.0 + i as f32 * 1e-3;
            }
            let mut ws = w.clone();
            for e in 0..4 {
                for kk in 0..k {
                    ws[e * k + kk] = f16_bits(0.6 * if (kk + e) % 3 == 0 { 1.0 } else { -0.2 });
                }
            }
            v.push(Case {
                name: "skewed bias+weights".into(),
                n,
                k,
                w: ws,
                x: x.clone(),
                bias: b,
            });
            // Single-expert hot spot: every token's best is expert 77.
            let mut b = vec![-10.0f32; E];
            b[77] = 10.0;
            v.push(Case {
                name: "skewed one-hot bias".into(),
                n,
                k,
                w: w.clone(),
                x: x.clone(),
                bias: b,
            });
            // Ties: groups of 16 experts share weights (identical logits) and bias;
            // every third token is all zeros (all 128 logits 0).
            let mut wt = w.clone();
            for e in 0..E {
                let src = e % 16;
                for kk in 0..k {
                    wt[e * k + kk] = w[src * k + kk];
                }
            }
            let mut xt = x.clone();
            for t in (0..n).step_by(3) {
                for kk in 0..k {
                    xt[t * k + kk] = 0.0;
                }
            }
            let bt: Vec<f32> = (0..E).map(|e| ((e % 16) as f32) * 0.01).collect();
            v.push(Case {
                name: "ties (16-fold duplicate experts, zero rows)".into(),
                n,
                k,
                w: wt.clone(),
                x: xt.clone(),
                bias: bt,
            });
            v.push(Case {
                name: "ties all-equal bias".into(),
                n,
                k,
                w: wt,
                x: xt,
                bias: vec![0.25f32; E],
            });
            // NaN / inf activations and weights.
            let mut xn = x.clone();
            for t in (0..n).step_by(7) {
                xn[t * k + (t * 13) % k] = f32::NAN;
            }
            for t in (3..n).step_by(11) {
                xn[t * k + (t * 5) % k] = f32::INFINITY;
            }
            for t in (5..n).step_by(13) {
                for kk in 0..k {
                    xn[t * k + kk] = f32::NAN;
                }
            }
            for t in (6..n).step_by(17) {
                for kk in 0..k {
                    xn[t * k + kk] = f32::NEG_INFINITY;
                }
            }
            v.push(Case {
                name: "NaN / inf activations (incl. all-NaN, all--inf rows)".into(),
                n,
                k,
                w: w.clone(),
                x: xn.clone(),
                bias: bias.clone(),
            });
            let mut wn = w.clone();
            wn[9 * k + 100] = 0x7c00; // +inf
            wn[33 * k + 7] = 0x7e01; // NaN
            wn[34 * k + 8] = 0xfc00; // -inf
            v.push(Case {
                name: "inf / NaN weights".into(),
                n,
                k,
                w: wn,
                x: x.clone(),
                bias: bias.clone(),
            });
            // Degenerate bias values.
            let mut bd = bias.clone();
            bd[3] = f32::NAN;
            bd[4] = f32::INFINITY;
            bd[5] = f32::NEG_INFINITY;
            bd[6] = -0.0;
            bd[7] = 0.0;
            v.push(Case {
                name: "NaN / inf / -0 bias".into(),
                n,
                k,
                w: w.clone(),
                x: xn,
                bias: bd,
            });
            // Signed zeros: weights with -0, rows of -0 / +0 activations.
            let mut wz = w.clone();
            for e in 0..E {
                for kk in (0..k).step_by(5) {
                    wz[e * k + kk] = 0x8000;
                }
            }
            let mut xz = x.clone();
            for t in (0..n).step_by(4) {
                for kk in 0..k {
                    xz[t * k + kk] = if (t / 4) % 2 == 0 { -0.0 } else { 0.0 };
                }
            }
            v.push(Case {
                name: "signed zeros".into(),
                n,
                k,
                w: wz,
                x: xz,
                bias: vec![0.0f32; E],
            });
            // Saturated sigmoid: scaled activations, exact ties at sg == 1.
            let xs: Vec<f32> = x.iter().map(|a| a * 4.0e3).collect();
            v.push(Case {
                name: "saturated scores".into(),
                n,
                k,
                w: w.clone(),
                x: xs,
                bias: vec![0.0f32; E],
            });
        }
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn run_incumbent(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    bias: &GpuTensor,
    logits: &GpuTensor,
    o: &Outs,
    n: usize,
    k: usize,
    m_total: usize,
) {
    gpu.gemm_f16_wmma_cols_gfx12(w, x, logits, E, k, n)
        .expect("incumbent gemm");
    gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
        kind: RouterKind::SigmoidBiasRenorm {
            eps: EPS,
            scale: SCALE,
        },
        logits,
        correction_bias: Some(bias),
        topk_indices: &o.idx,
        topk_weights: &o.w,
        rows: n,
        n_experts: E,
        top_k: TOPK,
    })
    .expect("incumbent topk");
    gpu.moe_scatter_fused_k8(
        &o.idx,
        &o.counts,
        &o.offsets,
        &o.sorted,
        &o.tiles,
        &o.inv,
        n * TOPK,
        E,
        m_total,
        BLOCK_M,
    )
    .expect("incumbent scatter");
}

#[allow(clippy::too_many_arguments)]
fn run_fused(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    bias: &GpuTensor,
    o: &Outs,
    n: usize,
    k: usize,
    m_total: usize,
) {
    gpu.inkling2_router_prefill_fused(
        w, x, bias, &o.idx, &o.w, &o.part, &o.counts, &o.offsets, &o.sorted, &o.tiles, &o.inv, k,
        n, m_total, BLOCK_M, EPS, SCALE,
    )
    .expect("fused router");
}

fn compare(gpu: &Gpu, a: &Outs, b: &Outs, n: usize, m_total: usize) -> Vec<String> {
    let slots = n * TOPK;
    let mut bad = Vec::new();
    let mut chk = |name: &str, ta: &GpuTensor, tb: &GpuTensor, len: usize| {
        let (da, db) = (download_i32(gpu, ta, len), download_i32(gpu, tb, len));
        if da != db {
            let first = da.iter().zip(&db).position(|(p, q)| p != q).unwrap();
            let nd = da.iter().zip(&db).filter(|(p, q)| p != q).count();
            bad.push(format!(
                "{name}: {nd} words differ, first at {first}: {:#x} vs {:#x}",
                da[first], db[first]
            ));
        }
    };
    chk("topk_idx", &a.idx, &b.idx, slots);
    chk("topk_w(bits)", &a.w, &b.w, slots);
    chk("counts", &a.counts, &b.counts, E);
    chk("offsets", &a.offsets, &b.offsets, E + 1);
    chk("sorted", &a.sorted, &b.sorted, m_total);
    chk("tiles", &a.tiles, &b.tiles, m_total / BLOCK_M);
    chk("inverse", &a.inv, &b.inv, slots);
    bad
}

fn timing(gpu: &mut Gpu, n: usize, k: usize) {
    let (w, x, bias) = base(n, k, 0x1234_5678);
    let (dw, dx, db) = (
        gpu.upload_f16_bits(&w, &[E, k]).unwrap(),
        gpu.upload_f32(&x, &[n, k]).unwrap(),
        gpu.upload_f32(&bias, &[E]).unwrap(),
    );
    let m_total = m_total_bound(n * TOPK);
    let logits = gpu.alloc_tensor(&[n * E], DType::F32).unwrap();
    let a = poisoned(gpu, n, m_total);
    let b = poisoned(gpu, n, m_total);
    let flush = std::env::var("RF_FLUSH")
        .ok()
        .map(|_| gpu.alloc_tensor(&[256 << 20], DType::Raw).unwrap());
    let (start, stop) = (
        gpu.hip.event_create().unwrap(),
        gpu.hip.event_create().unwrap(),
    );
    for arm in 0..2 {
        let mut samples = Vec::new();
        for rep in 0..40 {
            gpu.hip.device_synchronize().unwrap();
            gpu.hip
                .event_record(&start, gpu.active_stream.as_ref())
                .unwrap();
            for it in 0..8 {
                if let Some(f) = &flush {
                    // Cold-cache probe (RF_FLUSH=1): evict L2/MALL before every visit. The
                    // event window then includes the flush; read the kernel durations from a
                    // rocprofv3 trace instead.
                    gpu.hip.memset(&f.buf, it, 256 << 20).unwrap();
                }
                if arm == 0 {
                    run_incumbent(gpu, &dw, &dx, &db, &logits, &a, n, k, m_total);
                } else {
                    run_fused(gpu, &dw, &dx, &db, &b, n, k, m_total);
                }
            }
            gpu.hip
                .event_record(&stop, gpu.active_stream.as_ref())
                .unwrap();
            gpu.hip.event_synchronize(&stop).unwrap();
            if rep >= 8 {
                samples
                    .push(f64::from(gpu.hip.event_elapsed_ms(&start, &stop).unwrap()) * 1e3 / 8.0);
            }
        }
        samples.sort_by(|p, q| p.partial_cmp(q).unwrap());
        println!(
            "TIMING n={n} k={k} {}: median {:.1} us/visit  (min {:.1}, max {:.1})  x48 visits = {:.3} ms",
            if arm == 0 { "incumbent chain" } else { "fused chain   " },
            samples[samples.len() / 2],
            samples[0],
            samples[samples.len() - 1],
            samples[samples.len() / 2] * 48.0 / 1e3
        );
    }
}

fn main() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("Arch: {}", gpu.arch);
    // Developer loop: RF_SRC=<file> swaps the kernel text (RF_DEFS prepends
    // `#define` lines) without rebuilding this binary. The stable module name
    // makes the launcher's own ensure a no-op.
    if let Ok(path) = std::env::var("RF_SRC") {
        let mut src = std::fs::read_to_string(&path).expect("RF_SRC readable");
        if let Ok(defs) = std::env::var("RF_DEFS") {
            src = format!("{defs}\n{src}");
        }
        gpu.ensure_kernel_public(
            "inkling2_router_fused_gfx12",
            &src,
            "inkling2_router_fused_gfx12",
        )
        .expect("RF_SRC compiles");
        println!("kernel override: {path}");
    }
    let mut fails = 0usize;
    for c in cases() {
        let m_total = m_total_bound(c.n * TOPK);
        let dw = gpu.upload_f16_bits(&c.w, &[E, c.k]).unwrap();
        let dx = gpu.upload_f32(&c.x, &[c.n, c.k]).unwrap();
        let db = gpu.upload_f32(&c.bias, &[E]).unwrap();
        let logits = gpu.alloc_tensor(&[c.n * E], DType::F32).unwrap();
        let a = poisoned(&mut gpu, c.n, m_total);
        let b = poisoned(&mut gpu, c.n, m_total);
        run_incumbent(&mut gpu, &dw, &dx, &db, &logits, &a, c.n, c.k, m_total);
        run_fused(&mut gpu, &dw, &dx, &db, &b, c.n, c.k, m_total);
        gpu.hip.device_synchronize().unwrap();
        let bad = compare(&gpu, &a, &b, c.n, m_total);
        if bad.is_empty() {
            println!("PASS  {}", c.name);
        } else {
            fails += 1;
            println!("FAIL  {}", c.name);
            for m in bad {
                println!("      {m}");
            }
        }
    }
    // Shapes outside the admission contract must be refused, never launched.
    for &(n, k) in &[
        (2064usize, 2304usize),
        (2048, 2320),
        (480, 2304),
        (2050, 2304),
    ] {
        let (w, x, _) = base(32, k, 7);
        let dw = gpu.upload_f16_bits(&w, &[E, k]).unwrap();
        let dx = gpu.upload_f32(&x, &[32, k]).unwrap();
        // Extents are irrelevant to the shape test: admission reads sizes first, so
        // size the operands for the claimed shape.
        let big_w = gpu.alloc_tensor(&[E * k], DType::F16).unwrap();
        let big_x = gpu.alloc_tensor(&[n * k], DType::F32).unwrap();
        let _ = (&dw, &dx);
        if gpu.inkling2_router_prefill_fused_admitted(&big_w, &big_x, E, k, n, TOPK) {
            fails += 1;
            println!("FAIL  shape n={n} k={k} admitted but outside the contract");
        } else {
            println!("PASS  shape n={n} k={k} refused");
        }
    }
    for &(n, k) in &[(2048usize, 2304usize), (512, 2304)] {
        timing(&mut gpu, n, k);
    }
    if fails == 0 {
        println!("\nALL CASES PASS");
    } else {
        eprintln!("\nFAIL cases={fails}");
        std::process::exit(1);
    }
}
