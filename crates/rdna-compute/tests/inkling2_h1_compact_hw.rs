// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware oracles of the compact-F16 loop controllers (H1) on gfx11 / gfx12.
//!
//! The controllers stay in VRAM as their on-disk F16 halves and every consumer widens them in
//! register: the F16-weight hi/lo kernels feed each half as the `hi` weight operand with
//! `lo = +0`. That is bitwise the F32 kernels' split of the widened half exactly when
//! `hl_split(widen(h)) == (h, +0)` for every finite half, and the rest of the arithmetic is
//! unchanged. Two oracles pin it:
//!
//! * `h1_widen_oracle_hw`: all 65,536 half patterns through the product's own `hl_split` (the
//!   source text before the tile code of `INKLING2_HILO[_GFX11]_HIP_SRC`): the GPU widen equals the
//!   host loader's `to_f32` bits and `hl_split(widen(h))` is `(h, +0)` on every finite pattern
//!   (63,488 of them: normals, subnormals, `+0` and `-0`), reported per pattern class. The 2,048
//!   non-finite patterns are the ones the loader refuses.
//! * `h1_kernel_bitwise_hw`: every output word of the F16-weight launches equals the pre-H1
//!   F32-weight kernels fed the widened weights, bit for bit: the one-row and tiled controller
//!   down projections against the product's F32 launcher, and the controller up+blend tail against
//!   the pre-H1 F32 blend kernel (`tests/fixtures/inkling2_hilo_f32_incumbent_gfx*.hip`, verbatim),
//!   over weights that tile all 63,488 finite patterns and over specials-laden activations; a
//!   planted one-bit weight defect must change the output (the comparison can fail).
//!
//! Both are `#[ignore]`d (a gfx11 or gfx12 card; they skip on any other):
//!
//!   cargo test -p rdna-compute --release --test inkling2_h1_compact_hw -- --ignored --nocapture

use rdna_compute::inkling2_hilo::{
    Inkling2HiloBlend, Inkling2HiloGemm, INKLING2_HILO_GFX11_HIP_SRC, INKLING2_HILO_HIP_SRC,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const INCUMBENT_BLEND_G12: &str = include_str!("fixtures/inkling2_hilo_f32_incumbent_gfx12.hip");
const INCUMBENT_BLEND_G11: &str = include_str!("fixtures/inkling2_hilo_f32_incumbent_gfx11.hip");
const SENTINEL: u32 = 0x7fc0_dead;

fn wmma_gfx12(gpu: &Gpu) -> Option<bool> {
    if gpu.arch_caps.has_wmma_w32_gfx12() {
        Some(true)
    } else if gpu.arch_caps.has_wmma_w32() {
        Some(false)
    } else {
        None
    }
}

// ─────────────────────────── 65,536-pattern widen oracle ───────────────────────────

fn h16_class(b: u16) -> &'static str {
    let (e, m) = ((b >> 10) & 31, b & 0x3FF);
    match (e, m) {
        (31, 0) => "inf",
        (31, _) => "nan",
        (0, 0) if b & 0x8000 != 0 => "zero_neg",
        (0, 0) => "zero_pos",
        (0, _) => "subnormal",
        _ => "normal",
    }
}

const PROBE_G12: &str = r#"
typedef unsigned short __attribute__((ext_vector_type(8))) u16x8_t;
extern "C" __global__ void inkling2_h1_widen_probe(const unsigned short* in, unsigned* wid, unsigned short* hi, unsigned short* lo, unsigned short* hiv, unsigned short* lov)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const _Float16 h = __builtin_bit_cast(_Float16, in[t * 8 + j]);
        v[j] = (float)h;
        wid[t * 8 + j] = __builtin_bit_cast(unsigned, v[j]);
    }
    const f32x4_t a = {v[0], v[1], v[2], v[3]};
    const f32x4_t b = {v[4], v[5], v[6], v[7]};
    half8_t H, L;
    hl_split(a, b, H, L);
    // Per-element read through the integer view of the whole vector. A scalar `H[j]` read of the half
    // vector (then a bit_cast) is miscompiled by hipcc (ROCm 7.16, amd-clang 24.0.0git d6f6cb691863):
    // the stores all take element 0 of the vector (gfx1201 hardware: hi[8 k + j] == H[0] for every
    // j, so only 1 pattern in 8 matched; the gfx1100 / gfx1151 ISA has the same shape).
    const u16x8_t HB = __builtin_bit_cast(u16x8_t, H);
    const u16x8_t LB = __builtin_bit_cast(u16x8_t, L);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        hi[t * 8 + j] = HB[j];
        lo[t * 8 + j] = LB[j];
    }
    *(half8_t*)(hiv + t * 8) = H;
    *(half8_t*)(lov + t * 8) = L;
}
"#;

const PROBE_G11: &str = r#"
typedef unsigned short __attribute__((ext_vector_type(16))) u16x16_t;
extern "C" __global__ void inkling2_h1_widen_probe(const unsigned short* in, unsigned* wid, unsigned short* hi, unsigned short* lo, unsigned short* hiv, unsigned short* lov)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const _Float16 h = __builtin_bit_cast(_Float16, in[t * 16 + j]);
        v[j] = (float)h;
        wid[t * 16 + j] = __builtin_bit_cast(unsigned, v[j]);
    }
    f32x4_t a[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) a[q] = (f32x4_t){v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]};
    half16_t H, L;
    hl_split(a, H, L);
    // Per-element read through the integer view of the whole vector. A scalar `H[j]` read of the half
    // vector (then a bit_cast) is miscompiled by hipcc (ROCm 7.16, amd-clang 24.0.0git d6f6cb691863):
    // the stores all take element 0 of the vector (the gfx1100 / gfx1151 ISA has the same shape as
    // the gfx1201 one, where hi[8 k + j] == H[0] for every j on hardware).
    const u16x16_t HB = __builtin_bit_cast(u16x16_t, H);
    const u16x16_t LB = __builtin_bit_cast(u16x16_t, L);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        hi[t * 16 + j] = HB[j];
        lo[t * 16 + j] = LB[j];
    }
    *(half16_t*)(hiv + t * 16) = H;
    *(half16_t*)(lov + t * 16) = L;
}
"#;

/// The product's typedefs and `hl_split` (the source before the tile code) plus the probe kernel.
fn probe_source(gfx12: bool) -> String {
    let src = if gfx12 {
        INKLING2_HILO_HIP_SRC
    } else {
        INKLING2_HILO_GFX11_HIP_SRC
    };
    let cut = src.find("// One wave's").expect("tile marker");
    format!(
        "{}{}",
        &src[..cut],
        if gfx12 { PROBE_G12 } else { PROBE_G11 }
    )
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "needs a gfx11 or gfx12 GPU"]
fn h1_widen_oracle_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    let Some(gfx12) = wmma_gfx12(&gpu) else {
        eprintln!("skip: {} has no wave32 WMMA", gpu.arch);
        return;
    };
    let n = 65_536usize;
    let wpt = if gfx12 { 8 } else { 16 };
    let sym = "inkling2_h1_widen_probe";
    gpu.ensure_kernel_public(
        if gfx12 {
            "inkling2_h1_widen_probe_g12"
        } else {
            "inkling2_h1_widen_probe_g11"
        },
        &probe_source(gfx12),
        sym,
    )
    .expect("probe kernel");
    let bits: Vec<u16> = (0..n as u32).map(|i| i as u16).collect();
    let din = gpu.upload_f16_bits(&bits, &[n]).expect("upload patterns");
    // n u32 words / n u16 halves, held in F32-typed buffers of the right byte size.
    let wid = gpu.alloc_tensor(&[n], DType::F32).unwrap();
    let outs: Vec<GpuTensor> = (0..4)
        .map(|_| gpu.alloc_tensor(&[n / 2], DType::F32).unwrap())
        .collect();
    let mut b = hip_bridge::KernargBlob::new();
    b.push_ptr(din.buf.as_ptr());
    b.push_ptr(wid.buf.as_ptr());
    for o in &outs {
        b.push_ptr(o.buf.as_ptr());
    }
    b.pad_to(16);
    gpu.launch_kernel_blob(
        sym,
        [(n / wpt / 64) as u32, 1, 1],
        [64, 1, 1],
        0,
        b.as_mut_slice(),
    )
    .expect("probe launch");
    gpu.hip.device_synchronize().expect("sync");
    let wid_h = u32s(&gpu.download_raw_bytes(&wid).unwrap());
    let rd = |gpu: &mut Gpu, t: &GpuTensor| u16s(&gpu.download_raw_bytes(t).unwrap());
    let (hi, lo, hiv, lov) = (
        rd(&mut gpu, &outs[0]),
        rd(&mut gpu, &outs[1]),
        rd(&mut gpu, &outs[2]),
        rd(&mut gpu, &outs[3]),
    );
    // class -> [patterns, widen == host to_f32, split == (h, +0) elementwise, split == (h, +0) whole-vector]
    let mut classes: std::collections::BTreeMap<&str, [usize; 4]> = Default::default();
    for i in 0..n {
        let h = i as u16;
        let host = half::f16::from_bits(h).to_f32().to_bits();
        let c = classes.entry(h16_class(h)).or_default();
        c[0] += 1;
        c[1] += (wid_h[i] == host) as usize;
        c[2] += (hi[i] == h && lo[i] == 0) as usize;
        c[3] += (hiv[i] == h && lov[i] == 0) as usize;
    }
    let (mut fin, mut fin_w, mut fin_s, mut fin_v) = (0, 0, 0, 0);
    for (c, v) in &classes {
        eprintln!(
            "WIDEN arch {} class {c:9}: patterns {:5} widen==host {:5} split==(h,+0) {:5} (vector store {:5})",
            gpu.arch, v[0], v[1], v[2], v[3]
        );
        if matches!(*c, "normal" | "subnormal" | "zero_pos" | "zero_neg") {
            fin += v[0];
            fin_w += v[1];
            fin_s += v[2];
            fin_v += v[3];
        }
    }
    assert_eq!(fin, n - 2 * 1024, "finite pattern count");
    assert_eq!(fin_w, fin, "GPU widen != loader to_f32 on a finite pattern");
    assert_eq!(
        fin_s, fin,
        "hl_split(widen(h)) != (h, +0) on a finite pattern (per-element read)"
    );
    assert_eq!(
        fin_v, fin,
        "hl_split(widen(h)) != (h, +0) on a finite pattern (whole-vector store)"
    );
    for t in outs {
        gpu.free_tensor(t).unwrap();
    }
    gpu.free_tensor(wid).unwrap();
    gpu.free_tensor(din).unwrap();
}

// ─────────────────────────── bitwise kernel oracle ───────────────────────────

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    }
    /// Activations: mostly normals over a spread of scales, with `+-0`, F32 subnormals and large
    /// finite values mixed in.
    fn acts(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| match i % 61 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(0x0000_0007),
                3 => -f32::from_bits(0x0040_0000),
                4 => 3.0e4 * self.unit(),
                5 => 1.0e-6 * self.unit(),
                _ => scale * self.unit(),
            })
            .collect()
    }
}

/// Every finite half, ascending.
fn finite_halves() -> Vec<u16> {
    (0..=u16::MAX).filter(|b| (b >> 10) & 31 != 31).collect()
}

/// `count` finite halves cycling through every finite pattern from `start`.
fn tile_patterns(fin: &[u16], start: usize, count: usize) -> Vec<u16> {
    (0..count).map(|i| fin[(start + i) % fin.len()]).collect()
}

fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect()
}

fn up(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload")
}

fn up16(gpu: &mut Gpu, bits: &[u16]) -> GpuTensor {
    gpu.upload_f16_bits(bits, &[bits.len()])
        .expect("upload f16")
}

fn sentinel(gpu: &mut Gpu, n: usize) -> GpuTensor {
    up(gpu, &vec![f32::from_bits(SENTINEL); n])
}

fn words(gpu: &mut Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    u32s(&gpu.download_raw_bytes(t).unwrap())
}

fn free_all(gpu: &mut Gpu, ts: Vec<GpuTensor>) {
    for t in ts {
        gpu.free_tensor(t).unwrap();
    }
}

/// Output words that differ between two equally long result buffers.
fn diff(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// The F16-weight launch of `p` problems `[m, k]` x `[n, k]` against the F32-weight launch fed the
/// widened weights. Returns the differing output words (0 = bitwise equal); `flip` plants a one-bit
/// defect in the first weight row of the F16 operand only.
fn down_case(
    gpu: &mut Gpu,
    rng: &mut Rng,
    fin: &[u16],
    p: usize,
    (m, k, n): (usize, usize, usize),
    flip: bool,
) -> usize {
    let bits: Vec<Vec<u16>> = (0..p)
        .map(|z| tile_patterns(fin, z * 7919 + m, m * k))
        .collect();
    let mut bits16 = bits.clone();
    if flip {
        for b in bits16[0][..k].iter_mut() {
            *b ^= 1;
        }
    }
    let w16: Vec<GpuTensor> = bits16.iter().map(|b| up16(gpu, b)).collect();
    let w32: Vec<GpuTensor> = bits.iter().map(|b| up(gpu, &widen(b))).collect();
    let x: Vec<GpuTensor> = (0..p)
        .map(|_| {
            let v = rng.acts(n * k, 1.5);
            up(gpu, &v)
        })
        .collect();
    let y16: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * m + m)).collect();
    let y32: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * m + m)).collect();
    let mk16: Vec<Inkling2HiloGemm<'_>> = (0..p)
        .map(|z| Inkling2HiloGemm {
            w: &w16[z],
            x: &x[z],
            y: &y16[z],
        })
        .collect();
    let mk32: Vec<Inkling2HiloGemm<'_>> = (0..p)
        .map(|z| Inkling2HiloGemm {
            w: &w32[z],
            x: &x[z],
            y: &y32[z],
        })
        .collect();
    gpu.inkling2_gemm_hilo_f32(&mk16, m, k, n)
        .expect("F16 gemm");
    gpu.inkling2_gemm_hilo_f32(&mk32, m, k, n)
        .expect("F32 gemm");
    drop((mk16, mk32));
    let mut bad = 0;
    for z in 0..p {
        let (a, b) = (words(gpu, &y16[z]), words(gpu, &y32[z]));
        bad += diff(&a, &b);
        assert!(
            a[n * m..].iter().all(|&w| w == SENTINEL),
            "down m {m} k {k} n {n}: the F16 launch wrote past its output"
        );
    }
    free_all(
        gpu,
        w16.into_iter()
            .chain(w32)
            .chain(x)
            .chain(y16)
            .chain(y32)
            .collect(),
    );
    bad
}

/// The F16-weight controller up+blend against the pre-H1 F32 blend kernel (fixture, verbatim) fed
/// the widened gain / forget.
fn blend_case(
    gpu: &mut Gpu,
    rng: &mut Rng,
    fin: &[u16],
    gfx12: bool,
    p: usize,
    n: usize,
    flip: bool,
) -> usize {
    let (m, k) = (2304usize, 64usize);
    let gb: Vec<Vec<u16>> = (0..p)
        .map(|z| tile_patterns(fin, z * 104_729, m * k))
        .collect();
    let fb: Vec<Vec<u16>> = (0..p)
        .map(|z| tile_patterns(fin, z * 130_363 + 5003, m * k))
        .collect();
    let mut gb16 = gb.clone();
    if flip {
        for b in gb16[0][..k].iter_mut() {
            *b ^= 1;
        }
    }
    let gw16: Vec<GpuTensor> = gb16.iter().map(|b| up16(gpu, b)).collect();
    let fw16: Vec<GpuTensor> = fb.iter().map(|b| up16(gpu, b)).collect();
    let gw32: Vec<GpuTensor> = gb.iter().map(|b| up(gpu, &widen(b))).collect();
    let fw32: Vec<GpuTensor> = fb.iter().map(|b| up(gpu, &widen(b))).collect();
    let gs: Vec<GpuTensor> = (0..p)
        .map(|_| {
            let v = rng.acts(n * k, 4.0);
            up(gpu, &v)
        })
        .collect();
    let cur: Vec<GpuTensor> = (0..p)
        .map(|_| {
            let v = rng.acts(n * m, 2.0);
            up(gpu, &v)
        })
        .collect();
    let msg: Vec<GpuTensor> = (0..p)
        .map(|_| {
            let v = rng.acts(n * m, 2.0);
            up(gpu, &v)
        })
        .collect();
    let o16: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * m + m)).collect();
    let o32: Vec<GpuTensor> = (0..p).map(|_| sentinel(gpu, n * m + m)).collect();
    let probs: Vec<Inkling2HiloBlend<'_>> = (0..p)
        .map(|z| Inkling2HiloBlend {
            gain_w: &gw16[z],
            forget_w: &fw16[z],
            g: &gs[z],
            cur: &cur[z],
            msg: &msg[z],
            out: &o16[z],
        })
        .collect();
    gpu.inkling2_control_up_blend_hilo(&probs, m, k, n)
        .expect("F16 blend");
    drop(probs);
    // The pre-H1 F32 blend kernel under a private symbol (a verbatim source, only the name differs).
    let (module, sym, src) = if gfx12 {
        (
            "inkling2_h1_incumbent_blend_g12",
            "inkling2_h1_inc_blend",
            INCUMBENT_BLEND_G12,
        )
    } else {
        (
            "inkling2_h1_incumbent_blend_g11",
            "inkling2_h1_inc_blend_gfx11",
            INCUMBENT_BLEND_G11,
        )
    };
    let src = src.replace("inkling2_control_up_blend_hilo", "inkling2_h1_inc_blend");
    gpu.ensure_kernel_public(module, &src, sym)
        .expect("incumbent blend kernel");
    let ptrs = |ts: &[GpuTensor]| -> Vec<u64> {
        let mut v: Vec<u64> = ts.iter().map(|t| t.buf.as_ptr() as u64).collect();
        v.resize(4, 0);
        v
    };
    let mut blob = hip_bridge::KernargBlob::new();
    for set in [&gw32, &fw32, &gs, &cur, &msg, &o32] {
        for q in ptrs(set) {
            blob.push_ptr(q as usize as *const std::ffi::c_void);
        }
    }
    blob.push_i32(m as i32);
    blob.push_i32(k as i32);
    blob.push_i32(n as i32);
    blob.pad_to(16);
    // split-K waves of K = 64: one; no LDS reduction.
    gpu.launch_kernel_blob(
        sym,
        [m.div_ceil(16) as u32, n.div_ceil(16) as u32, p as u32],
        [32, 1, 1],
        0,
        blob.as_mut_slice(),
    )
    .expect("incumbent blend launch");
    let mut bad = 0;
    for z in 0..p {
        let (a, b) = (words(gpu, &o16[z]), words(gpu, &o32[z]));
        bad += diff(&a, &b);
        assert!(
            a[n * m..].iter().all(|&w| w == SENTINEL),
            "blend n {n}: the F16 launch wrote past its output"
        );
    }
    free_all(
        gpu,
        gw16.into_iter()
            .chain(fw16)
            .chain(gw32)
            .chain(fw32)
            .chain(gs)
            .chain(cur)
            .chain(msg)
            .chain(o16)
            .chain(o32)
            .collect(),
    );
    bad
}

#[test]
#[ignore = "needs a gfx11 or gfx12 GPU"]
fn h1_kernel_bitwise_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    let Some(gfx12) = wmma_gfx12(&gpu) else {
        eprintln!("skip: {} has no wave32 WMMA", gpu.arch);
        return;
    };
    eprintln!("arch {}", gpu.arch);
    let fin = finite_halves();
    assert_eq!(fin.len(), 65_536 - 2 * 1024);
    let mut rng = Rng(0x48_31_c0_de);
    let mut total = 0usize;
    // Controller down: the one-row decode launch (P = 1..4), the tiled launches, off-grid M / N.
    for &(p, shape) in &[
        (1, (64, 4608, 1)),
        (3, (64, 4608, 1)),
        (4, (64, 4608, 1)),
        (3, (64, 4608, 37)),
        (1, (64, 4608, 512)),
        (2, (80, 256, 45)),
        (1, (16, 512, 5)),
        (2, (32, 2304, 3)),
    ] {
        let bad = down_case(&mut gpu, &mut rng, &fin, p, shape, false);
        eprintln!("down P {p} {shape:?}: {bad} differing words");
        total += bad;
    }
    // Controller gain / forget + blend (P = 1..3, one row and tiled rows).
    for &(p, n) in &[(1, 1), (3, 1), (1, 37), (3, 37), (2, 300)] {
        let bad = blend_case(&mut gpu, &mut rng, &fin, gfx12, p, n, false);
        eprintln!("blend P {p} n {n}: {bad} differing words");
        total += bad;
    }
    assert_eq!(total, 0, "F16-weight launches are not bitwise the F32 ones");
    // The comparison can fail: a one-bit weight defect in the first row changes the output.
    let bad = down_case(&mut gpu, &mut rng, &fin, 1, (64, 4608, 37), true);
    assert!(bad > 0, "planted down defect not detected");
    let bad = blend_case(&mut gpu, &mut rng, &fin, gfx12, 1, 37, true);
    assert!(bad > 0, "planted blend defect not detected");
}
