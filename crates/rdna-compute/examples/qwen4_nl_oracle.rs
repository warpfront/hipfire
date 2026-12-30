// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU parity oracle for the exact-gfx1201 Gaussian Lloyd-Max G=16 non-uniform
//! routed-expert codecs (`NL2`, `NL3`, `NL4`, `NL34`, `NL234`).
//!
//! Compares every K8 GEMV and A8 WMMA kernel against an exact CPU dequant + matmul
//! reference (including exact CPU FWHT-256 / FWHT-128 and `block_i8_128` activation
//! quantization for the A8 paths), plus negative control checks that inject a corrupted
//! pointer tag or flipped weight code and assert the comparator catches both.
//!
//! ```text
//! cargo run --release --features lab -p rdna-compute --example qwen4_nl_oracle
//! ```
//!
//! Exit 0 when every parity check passes and every negative control is detected,
//! 1 on any parity failure or missed negative control, 2 on a non-gfx1201 device.

use half::{bf16, f16};
use rdna_compute::{gen_fwht_signs, DType, Gpu, GpuTensor, Qwen4ExpertLayout};
use serde_json::json;
use std::time::Instant;

const HIDDEN: usize = 2048;
const INTER: usize = 512;
const GATE_UP_M: usize = 2 * INTER;
const N_EXPERTS: usize = 8;
const K_TOP: usize = 8;
const GROUP: usize = 128;

const NL2_I8: [i8; 4] = [-127, -38, 38, 127];
const NL3_I8: [i8; 8] = [-125, -78, -44, -14, 14, 44, 78, 125];
const NL4_MAG_I8: [i8; 8] = [6, 18, 31, 44, 58, 75, 96, 127];

const NL2_INV_NORM: f32 = 1.0 / (16.0 * 127.0);
const NL3_INV_NORM: f32 = 1.0 / (16.0 * 125.0);
const NL4_INV_NORM: f32 = 1.0 / (16.0 * 127.0);

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / 16_777_216.0
    }

    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NlCodec {
    Nl2,
    Nl3,
    Nl4,
}

impl NlCodec {
    fn tag(self) -> u64 {
        match self {
            Self::Nl3 => 0,
            Self::Nl4 => 1,
            Self::Nl2 => 2,
        }
    }

    fn inv_norm(self) -> f32 {
        match self {
            Self::Nl2 => NL2_INV_NORM,
            Self::Nl3 => NL3_INV_NORM,
            Self::Nl4 => NL4_INV_NORM,
        }
    }

    fn centroid_i8(self, code: u8) -> i8 {
        match self {
            Self::Nl2 => NL2_I8[(code & 3) as usize],
            Self::Nl3 => NL3_I8[(code & 7) as usize],
            Self::Nl4 => {
                let mag = NL4_MAG_I8[(code & 7) as usize];
                if (code & 8) != 0 {
                    -mag
                } else {
                    mag
                }
            }
        }
    }
}

struct PackedExpert {
    codec: NlCodec,
    k: usize,
    wire: Vec<u8>,
    /// Exact dequantized F32 weights `[rows, k]` in the rotated FWHT basis.
    dequant: Vec<f32>,
    /// Raw int8 centroids `[rows, k]` + per-128 f16 super-scale + per-128 `sub_u4` for exact A8 ref.
    centroids: Vec<i8>,
    supers: Vec<f32>,
    subs: Vec<u32>,
}

fn generate_packed_expert(rng: &mut Rng, codec: NlCodec, rows: usize, k: usize) -> PackedExpert {
    assert_eq!(k % GROUP, 0);
    let count = rows * k;
    let groups = count / GROUP;
    let mut supers_bits = vec![0u16; groups];
    let mut supers = vec![0.0f32; groups];
    let mut subs = vec![0u32; groups];
    let mut codes = vec![0u8; count];
    let mut centroids = vec![0i8; count];
    let mut dequant = vec![0.0f32; count];

    let mask = match codec {
        Nl2 => 3u8,
        Nl3 => 7u8,
        Nl4 => 15u8,
    };
    let inv_norm = codec.inv_norm();

    for g in 0..groups {
        let s_val = if g % 29 == 13 {
            0.0f32
        } else {
            0.02 + 0.12 * rng.unit()
        };
        let sb = f16::from_f32(s_val).to_bits();
        let sf = f16::from_bits(sb).to_f32();
        supers_bits[g] = sb;
        supers[g] = sf;
        let su = if sb == 0 {
            0u32
        } else {
            (rng.next() & 0xFFFF_FFFF) as u32
        };
        subs[g] = su;

        for c in 0..GROUP {
            let idx = g * GROUP + c;
            let code = if sb == 0 {
                0
            } else {
                (rng.next() as u8) & mask
            };
            codes[idx] = code;
            let ci = codec.centroid_i8(code);
            centroids[idx] = ci;
            let sg = c / 16;
            let nib = ((su >> (4 * sg)) & 15) + 1;
            dequant[idx] = (sf * inv_norm) * (nib as f32) * f32::from(ci);
        }
    }

    let code_bytes_per_group = match codec {
        NlCodec::Nl2 => 32,
        NlCodec::Nl3 => 48,
        NlCodec::Nl4 => 64,
    };
    let mut wire = Vec::with_capacity(groups * (code_bytes_per_group + 4 + 2));
    match codec {
        NlCodec::Nl2 => {
            for quad in codes.chunks_exact(4) {
                wire.push(
                    (quad[0] & 3)
                        | ((quad[1] & 3) << 2)
                        | ((quad[2] & 3) << 4)
                        | ((quad[3] & 3) << 6),
                );
            }
        }
        NlCodec::Nl3 => {
            for oct in codes.chunks_exact(8) {
                let v = u32::from(oct[0] & 7)
                    | (u32::from(oct[1] & 7) << 3)
                    | (u32::from(oct[2] & 7) << 6)
                    | (u32::from(oct[3] & 7) << 9)
                    | (u32::from(oct[4] & 7) << 12)
                    | (u32::from(oct[5] & 7) << 15)
                    | (u32::from(oct[6] & 7) << 18)
                    | (u32::from(oct[7] & 7) << 21);
                wire.push((v & 0xFF) as u8);
                wire.push(((v >> 8) & 0xFF) as u8);
                wire.push(((v >> 16) & 0xFF) as u8);
            }
        }
        NlCodec::Nl4 => {
            for pair in codes.chunks_exact(2) {
                wire.push((pair[0] & 15) | ((pair[1] & 15) << 4));
            }
        }
    }
    for &su in &subs {
        wire.extend_from_slice(&su.to_le_bytes());
    }
    for &sb in &supers_bits {
        wire.extend_from_slice(&sb.to_le_bytes());
    }

    PackedExpert {
        codec,
        k,
        wire,
        dequant,
        centroids,
        supers,
        subs,
    }
}

use NlCodec::{Nl2, Nl3, Nl4};

fn bf16_rt(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn silu_mul(g: f32, u: f32) -> f32 {
    (g / (1.0 + (-g).exp())) * u
}

fn cpu_fwht_block(x: &mut [f32], s1: &[f32], s2: &[f32]) {
    let n = x.len();
    for (v, &s) in x.iter_mut().zip(s1) {
        *v *= s;
    }
    let mut step = 1usize;
    while step < n {
        for base in (0..n).step_by(step * 2) {
            for i in 0..step {
                let a = x[base + i];
                let b = x[base + i + step];
                x[base + i] = a + b;
                x[base + i + step] = a - b;
            }
        }
        step *= 2;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for (v, &s) in x.iter_mut().zip(s2) {
        *v = *v * scale * s;
    }
}

fn quantize_a8_blocks(x_rot: &[f32]) -> (Vec<f32>, Vec<i8>) {
    assert_eq!(x_rot.len() % GROUP, 0);
    let groups = x_rot.len() / GROUP;
    let mut scales = vec![0.0f32; groups];
    let mut qs = vec![0i8; x_rot.len()];
    for g in 0..groups {
        let slice = &x_rot[g * GROUP..(g + 1) * GROUP];
        let mut amax = 0.0f32;
        for &v in slice {
            amax = amax.max(v.abs());
        }
        if amax == 0.0 || !amax.is_finite() {
            continue;
        }
        let d = amax / 127.0;
        let inv = 1.0 / d;
        scales[g] = d;
        for c in 0..GROUP {
            let q = (slice[c] * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
            qs[g * GROUP + c] = q as i8;
        }
    }
    (scales, qs)
}

fn cpu_dot_dequant(expert: &PackedExpert, row: usize, x: &[f32]) -> f32 {
    let w = &expert.dequant[row * expert.k..(row + 1) * expert.k];
    let mut acc = 0.0f64;
    for (&wi, &xi) in w.iter().zip(x) {
        acc += f64::from(wi) * f64::from(xi);
    }
    acc as f32
}

fn cpu_dot_a8(expert: &PackedExpert, row: usize, x_scales: &[f32], x_qs: &[i8]) -> f32 {
    let groups = expert.k / GROUP;
    let inv_norm = expert.codec.inv_norm();
    let mut acc = 0.0f32;
    for h in 0..groups {
        let gidx = row * groups + h;
        let sup = expert.supers[gidx] * inv_norm;
        let su = expert.subs[gidx];
        let xd = x_scales[h];
        let c_base = row * expert.k + h * GROUP;
        let x_base = h * GROUP;
        for s in 0..8 {
            let sub = (((su >> (4 * s)) & 15) + 1) as f32;
            let sc = sup * sub;
            let mut dot_i32 = 0i32;
            for j in 0..16 {
                dot_i32 += i32::from(expert.centroids[c_base + s * 16 + j])
                    * i32::from(x_qs[x_base + s * 16 + j]);
            }
            acc = (sc * xd).mul_add(dot_i32 as f32, acc);
        }
    }
    acc
}

fn upload_i32(gpu: &Gpu, vals: &[i32]) -> GpuTensor {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.upload_raw(&bytes, &[vals.len()]).expect("upload i32")
}

fn upload_u64_ptrs(gpu: &Gpu, ptrs: &[u64]) -> GpuTensor {
    let bytes: Vec<u8> = ptrs.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.upload_raw(&bytes, &[ptrs.len()]).expect("upload u64")
}

struct ErrorMetrics {
    max_abs: f32,
    rel_l2: f32,
}

fn compare(got: &[f32], want: &[f32]) -> ErrorMetrics {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() || !w.is_finite() {
            return ErrorMetrics {
                max_abs: f32::INFINITY,
                rel_l2: f32::INFINITY,
            };
        }
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        err_sq += f64::from(g - w) * f64::from(g - w);
        ref_sq += f64::from(w) * f64::from(w);
    }
    let rel_l2 = if ref_sq > 0.0 {
        (err_sq / ref_sq).sqrt() as f32
    } else {
        err_sq.sqrt() as f32
    };
    ErrorMetrics { max_abs, rel_l2 }
}

struct Tally {
    cases: usize,
    failures: usize,
}

impl Tally {
    fn record(&mut self, suite: &str, case: &str, m: ErrorMetrics, max_abs_tol: f32, rel_tol: f32) {
        self.cases += 1;
        let ok = m.max_abs <= max_abs_tol && m.rel_l2 <= rel_tol;
        if !ok {
            self.failures += 1;
        }
        println!(
            "{}",
            json!({
                "suite": suite,
                "case": case,
                "pass": ok,
                "max_abs": m.max_abs,
                "rel_l2": m.rel_l2,
                "tol_max_abs": max_abs_tol,
                "tol_rel_l2": rel_tol,
            })
        );
    }

    fn record_negative_control(&mut self, case: &str, m: ErrorMetrics, min_rel_l2: f32) {
        self.cases += 1;
        let detected = !m.rel_l2.is_finite() || m.rel_l2 >= min_rel_l2;
        if !detected {
            self.failures += 1;
        }
        println!(
            "{}",
            json!({
                "suite": "negative_control",
                "case": case,
                "detected": detected,
                "max_abs": m.max_abs,
                "rel_l2": m.rel_l2,
                "min_expected_rel_l2": min_rel_l2,
            })
        );
    }
}

struct SuiteSpec {
    name: &'static str,
    layout: Qwen4ExpertLayout,
    codecs: [NlCodec; N_EXPERTS],
    tag_ptrs: bool,
}

struct UploadedExperts {
    cpu_gu: Vec<PackedExpert>,
    cpu_dn: Vec<PackedExpert>,
    gpu_gu_bufs: Vec<GpuTensor>,
    gpu_dn_bufs: Vec<GpuTensor>,
    gu_ptrs_raw: Vec<u64>,
    gu_ptrs: GpuTensor,
    dn_ptrs: GpuTensor,
}

impl UploadedExperts {
    fn build(gpu: &Gpu, rng: &mut Rng, spec: &SuiteSpec) -> Self {
        let mut cpu_gu = Vec::with_capacity(N_EXPERTS);
        let mut cpu_dn = Vec::with_capacity(N_EXPERTS);
        let mut gpu_gu_bufs = Vec::with_capacity(N_EXPERTS);
        let mut gpu_dn_bufs = Vec::with_capacity(N_EXPERTS);
        let mut gu_ptrs_raw = Vec::with_capacity(N_EXPERTS);
        let mut dn_ptrs_raw = Vec::with_capacity(N_EXPERTS);

        for &codec in &spec.codecs {
            let gu = generate_packed_expert(rng, codec, GATE_UP_M, HIDDEN);
            let dn = generate_packed_expert(rng, codec, HIDDEN, INTER);
            let gu_buf = gpu
                .upload_raw(&gu.wire, &[gu.wire.len()])
                .expect("upload gu");
            let dn_buf = gpu
                .upload_raw(&dn.wire, &[dn.wire.len()])
                .expect("upload dn");
            let gu_addr = gu_buf.buf.as_ptr() as u64;
            let dn_addr = dn_buf.buf.as_ptr() as u64;
            assert_eq!(gu_addr & 3, 0, "expert weight buffer must be >= 4B aligned");
            assert_eq!(dn_addr & 3, 0, "expert weight buffer must be >= 4B aligned");
            let tag = if spec.tag_ptrs { codec.tag() } else { 0 };
            gu_ptrs_raw.push(gu_addr | tag);
            dn_ptrs_raw.push(dn_addr | tag);
            cpu_gu.push(gu);
            cpu_dn.push(dn);
            gpu_gu_bufs.push(gu_buf);
            gpu_dn_bufs.push(dn_buf);
        }

        let gu_ptrs = upload_u64_ptrs(gpu, &gu_ptrs_raw);
        let dn_ptrs = upload_u64_ptrs(gpu, &dn_ptrs_raw);
        Self {
            cpu_gu,
            cpu_dn,
            gpu_gu_bufs,
            gpu_dn_bufs,
            gu_ptrs_raw,
            gu_ptrs,
            dn_ptrs,
        }
    }

    fn free(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.gu_ptrs);
        let _ = gpu.free_tensor(self.dn_ptrs);
        for t in self.gpu_gu_bufs {
            let _ = gpu.free_tensor(t);
        }
        for t in self.gpu_dn_bufs {
            let _ = gpu.free_tensor(t);
        }
    }
}

fn check_k8_gemv(
    gpu: &mut Gpu,
    rng: &mut Rng,
    spec: &SuiteSpec,
    exp: &UploadedExperts,
    s1_128: &[f32],
    s2_128: &[f32],
    tally: &mut Tally,
) {
    gpu.set_expert_layout(spec.layout);
    gpu.set_down_expert_layout(spec.layout);

    // 1. Single-row indexed gate/up (plain F32 & BF16RT).
    let x_vec: Vec<f32> = (0..HIDDEN).map(|_| 0.5 * rng.signed()).collect();
    let topk: [i32; K_TOP] = [0, 1, 2, 3, 4, 5, 6, 7];
    let x_gpu = gpu.upload_f32(&x_vec, &[HIDDEN]).expect("x_gpu");
    let topk_gpu = upload_i32(gpu, &topk);
    let y_gate = gpu
        .alloc_tensor(&[K_TOP, INTER], DType::F32)
        .expect("y_gate");
    let y_up = gpu.alloc_tensor(&[K_TOP, INTER], DType::F32).expect("y_up");

    let mut ref_gate = vec![0.0f32; K_TOP * INTER];
    let mut ref_up = vec![0.0f32; K_TOP * INTER];
    for (k_i, &e_id) in topk.iter().enumerate() {
        let e = &exp.cpu_gu[e_id as usize];
        for r in 0..INTER {
            ref_gate[k_i * INTER + r] = cpu_dot_dequant(e, r, &x_vec);
            ref_up[k_i * INTER + r] = cpu_dot_dequant(e, r + INTER, &x_vec);
        }
    }

    gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed(
        &exp.gu_ptrs,
        &topk_gpu,
        &x_gpu,
        &y_gate,
        &y_up,
        GATE_UP_M,
        HIDDEN,
    )
    .expect("gate_up_k8_indexed");
    let got_gate = gpu.download_f32(&y_gate).expect("dl gate");
    let got_up = gpu.download_f32(&y_up).expect("dl up");
    tally.record(
        spec.name,
        "gemv_gate_up_k8_indexed_gate",
        compare(&got_gate, &ref_gate),
        1e-3,
        1e-4,
    );
    tally.record(
        spec.name,
        "gemv_gate_up_k8_indexed_up",
        compare(&got_up, &ref_up),
        1e-3,
        1e-4,
    );

    gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt(
        &exp.gu_ptrs,
        &topk_gpu,
        &x_gpu,
        &y_gate,
        &y_up,
        GATE_UP_M,
        HIDDEN,
    )
    .expect("gate_up_k8_indexed_bf16rt");
    let got_gate_bf16 = gpu.download_f32(&y_gate).expect("dl gate bf16");
    let got_up_bf16 = gpu.download_f32(&y_up).expect("dl up bf16");
    let ref_gate_bf16: Vec<f32> = ref_gate.iter().map(|&v| bf16_rt(v)).collect();
    let ref_up_bf16: Vec<f32> = ref_up.iter().map(|&v| bf16_rt(v)).collect();
    tally.record(
        spec.name,
        "gemv_gate_up_k8_indexed_bf16rt_gate",
        compare(&got_gate_bf16, &ref_gate_bf16),
        2e-2,
        1e-2,
    );
    tally.record(
        spec.name,
        "gemv_gate_up_k8_indexed_bf16rt_up",
        compare(&got_up_bf16, &ref_up_bf16),
        2e-2,
        1e-2,
    );

    // 2. Ninepath fused activation + FWHT-128 + down + combine (plain F32 & BF16RT).
    let weights_w: [f32; K_TOP] = [0.20, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09, 0.08];
    let weights_gpu = gpu.upload_f32(&weights_w, &[K_TOP]).expect("weights_gpu");
    let gate_in = gpu.upload_f32(&ref_gate, &[K_TOP, INTER]).expect("gate_in");
    let up_in = gpu.upload_f32(&ref_up, &[K_TOP, INTER]).expect("up_in");
    let out_gpu = gpu.alloc_tensor(&[HIDDEN], DType::F32).expect("out_gpu");

    for bf16_mode in [false, true] {
        if bf16_mode {
            gpu.gemv_mq4g128v2_moe_ninepath_d4_bf16rt(
                &exp.dn_ptrs,
                &topk_gpu,
                &weights_gpu,
                &gate_in,
                &up_in,
                &out_gpu,
                HIDDEN,
                INTER,
                N_EXPERTS,
            )
            .expect("ninepath_d4_bf16rt");
        } else {
            gpu.gemv_mq4g128v2_moe_ninepath_d4(
                &exp.dn_ptrs,
                &topk_gpu,
                &weights_gpu,
                &gate_in,
                &up_in,
                &out_gpu,
                HIDDEN,
                INTER,
                N_EXPERTS,
            )
            .expect("ninepath_d4");
        }
        let got_out = gpu.download_f32(&out_gpu).expect("dl ninepath");

        let mut ref_out = vec![0.0f32; HIDDEN];
        for (k_i, (&e_id, &wt)) in topk.iter().zip(&weights_w).enumerate() {
            let mut h = vec![0.0f32; INTER];
            for c in 0..INTER {
                h[c] = silu_mul(ref_gate[k_i * INTER + c], ref_up[k_i * INTER + c]);
            }
            for blk in h.chunks_exact_mut(GROUP) {
                cpu_fwht_block(blk, s1_128, s2_128);
            }
            if bf16_mode {
                for v in &mut h {
                    *v = bf16_rt(*v);
                }
            }
            let e = &exp.cpu_dn[e_id as usize];
            for r in 0..HIDDEN {
                let d = cpu_dot_dequant(e, r, &h);
                let d_used = if bf16_mode { bf16_rt(d) } else { d };
                ref_out[r] += wt * d_used;
            }
        }
        let case = if bf16_mode {
            "gemv_ninepath_d4_bf16rt"
        } else {
            "gemv_ninepath_d4"
        };
        let (abs_tol, rel_tol) = if bf16_mode {
            (2e-2, 1e-2)
        } else {
            (2e-3, 5e-4)
        };
        tally.record(
            spec.name,
            case,
            compare(&got_out, &ref_out),
            abs_tol,
            rel_tol,
        );
    }

    // 3. Batched gate/up K8 + batched expanded down K8 (`batch_size = 3`).
    let batch = 3usize;
    let x_batch: Vec<f32> = (0..batch * HIDDEN).map(|_| 0.5 * rng.signed()).collect();
    let topk_batch: Vec<i32> = (0..batch)
        .flat_map(|b| (0..K_TOP).map(move |k| ((b * 3 + k) % N_EXPERTS) as i32))
        .collect();
    let xb_gpu = gpu.upload_f32(&x_batch, &[batch, HIDDEN]).expect("xb_gpu");
    let tb_gpu = upload_i32(gpu, &topk_batch);
    let yg_b = gpu
        .alloc_tensor(&[batch, K_TOP, INTER], DType::F32)
        .expect("yg_b");
    let yu_b = gpu
        .alloc_tensor(&[batch, K_TOP, INTER], DType::F32)
        .expect("yu_b");

    gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_batched(
        &exp.gu_ptrs,
        &tb_gpu,
        &xb_gpu,
        &yg_b,
        &yu_b,
        GATE_UP_M,
        HIDDEN,
        K_TOP,
        batch,
    )
    .expect("gate_up_k8_batched");
    let got_yg_b = gpu.download_f32(&yg_b).expect("dl yg_b");
    let got_yu_b = gpu.download_f32(&yu_b).expect("dl yu_b");
    let mut ref_yg_b = vec![0.0f32; batch * K_TOP * INTER];
    let mut ref_yu_b = vec![0.0f32; batch * K_TOP * INTER];
    for b in 0..batch {
        let xr = &x_batch[b * HIDDEN..(b + 1) * HIDDEN];
        for k_i in 0..K_TOP {
            let e = &exp.cpu_gu[topk_batch[b * K_TOP + k_i] as usize];
            let base = (b * K_TOP + k_i) * INTER;
            for r in 0..INTER {
                ref_yg_b[base + r] = cpu_dot_dequant(e, r, xr);
                ref_yu_b[base + r] = cpu_dot_dequant(e, r + INTER, xr);
            }
        }
    }
    tally.record(
        spec.name,
        "gemv_gate_up_k8_batched_gate",
        compare(&got_yg_b, &ref_yg_b),
        1e-3,
        1e-4,
    );
    tally.record(
        spec.name,
        "gemv_gate_up_k8_batched_up",
        compare(&got_yu_b, &ref_yu_b),
        1e-3,
        1e-4,
    );

    let hid_batch: Vec<f32> = (0..batch * K_TOP * INTER)
        .map(|_| 0.4 * rng.signed())
        .collect();
    let hb_gpu = gpu
        .upload_f32(&hid_batch, &[batch, K_TOP, INTER])
        .expect("hb_gpu");
    let dn_out_b = gpu
        .alloc_tensor(&[batch, K_TOP, HIDDEN], DType::F32)
        .expect("dn_out_b");
    gpu.gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded(
        &exp.dn_ptrs,
        &tb_gpu,
        &hb_gpu,
        &dn_out_b,
        HIDDEN,
        INTER,
        batch,
        N_EXPERTS,
        K_TOP,
    )
    .expect("down_k8_batched_expanded");
    let got_dn_b = gpu.download_f32(&dn_out_b).expect("dl dn_b");
    let mut ref_dn_b = vec![0.0f32; batch * K_TOP * HIDDEN];
    for b in 0..batch {
        for k_i in 0..K_TOP {
            let e = &exp.cpu_dn[topk_batch[b * K_TOP + k_i] as usize];
            let hb = &hid_batch[(b * K_TOP + k_i) * INTER..(b * K_TOP + k_i + 1) * INTER];
            let base = (b * K_TOP + k_i) * HIDDEN;
            for r in 0..HIDDEN {
                ref_dn_b[base + r] = cpu_dot_dequant(e, r, hb);
            }
        }
    }
    tally.record(
        spec.name,
        "gemv_down_k8_batched_expanded",
        compare(&got_dn_b, &ref_dn_b),
        1e-3,
        1e-4,
    );

    for t in [
        x_gpu,
        topk_gpu,
        y_gate,
        y_up,
        weights_gpu,
        gate_in,
        up_in,
        out_gpu,
        xb_gpu,
        tb_gpu,
        yg_b,
        yu_b,
        hb_gpu,
        dn_out_b,
    ] {
        let _ = gpu.free_tensor(t);
    }
}

fn check_a8_wmma(
    gpu: &mut Gpu,
    rng: &mut Rng,
    spec: &SuiteSpec,
    exp: &UploadedExperts,
    s1_256: &[f32],
    s2_256: &[f32],
    s1_128: &[f32],
    s2_128: &[f32],
    tally: &mut Tally,
) {
    gpu.set_expert_layout(spec.layout);
    gpu.set_down_expert_layout(spec.layout);

    // Exercise both NT=1 (`grouped_rows = 16`, 1 tile) and NT=2 (`grouped_rows = 64`, 4 tiles
    // covering a 2-tile same-expert run, a partial tile with `-1` padding slots, and a sentinel tile).
    let rows = 6usize;
    let total_slots = rows * K_TOP;
    let x_norm: Vec<f32> = (0..rows * HIDDEN).map(|_| 0.5 * rng.signed()).collect();
    let x_norm_gpu = gpu
        .upload_f32(&x_norm, &[rows, HIDDEN])
        .expect("x_norm_gpu");

    // Precompute CPU FWHT-256 + A8 quantized activations for each source row.
    let mut cpu_x_scales = Vec::with_capacity(rows);
    let mut cpu_x_qs = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut row = x_norm[r * HIDDEN..(r + 1) * HIDDEN].to_vec();
        for blk in row.chunks_exact_mut(256) {
            cpu_fwht_block(blk, s1_256, s2_256);
        }
        let (sc, qs) = quantize_a8_blocks(&row);
        cpu_x_scales.push(sc);
        cpu_x_qs.push(qs);
    }

    let configs: [(&str, Vec<i32>, Vec<i32>); 2] = [
        (
            "nt1",
            vec![2],
            (0..16).map(|i| if i < 12 { i } else { -1 }).collect(),
        ),
        (
            "nt2",
            vec![0, 0, 2, -1],
            (0..64)
                .map(|i| {
                    if i < 32 {
                        i
                    } else if i < 44 {
                        i
                    } else {
                        -1
                    }
                })
                .collect(),
        ),
    ];

    for (tag, tile_ids, sorted_slots) in configs {
        let grouped_rows = sorted_slots.len();
        let tiles_gpu = upload_i32(gpu, &tile_ids);
        let sorted_gpu = upload_i32(gpu, &sorted_slots);
        let y_gu_gpu = gpu
            .alloc_tensor(&[grouped_rows, INTER], DType::BF16)
            .expect("y_gu_gpu");
        let y_dn_gpu = gpu
            .alloc_tensor(&[grouped_rows, HIDDEN], DType::BF16)
            .expect("y_dn_gpu");

        // Exact CPU reference for gate/up BF16 and down BF16.
        let mut ref_gu = vec![0.0f32; grouped_rows * INTER];
        let mut ref_dn = vec![0.0f32; grouped_rows * HIDDEN];
        for (pos, &slot) in sorted_slots.iter().enumerate() {
            let e_id = tile_ids[pos / 16];
            if e_id < 0 || slot < 0 {
                continue;
            }
            let src_row = (slot as usize) / K_TOP;
            let gu_exp = &exp.cpu_gu[e_id as usize];
            let mut h_bf16 = vec![0.0f32; INTER];
            for c in 0..INTER {
                let g = bf16_rt(cpu_dot_a8(
                    gu_exp,
                    c,
                    &cpu_x_scales[src_row],
                    &cpu_x_qs[src_row],
                ));
                let u = bf16_rt(cpu_dot_a8(
                    gu_exp,
                    c + INTER,
                    &cpu_x_scales[src_row],
                    &cpu_x_qs[src_row],
                ));
                let v = bf16_rt(silu_mul(g, u));
                h_bf16[c] = v;
                ref_gu[pos * INTER + c] = v;
            }
            let mut h_rot = h_bf16;
            for blk in h_rot.chunks_exact_mut(GROUP) {
                cpu_fwht_block(blk, s1_128, s2_128);
            }
            let (dn_sc, dn_qs) = quantize_a8_blocks(&h_rot);
            let dn_exp = &exp.cpu_dn[e_id as usize];
            for c in 0..HIDDEN {
                ref_dn[pos * HIDDEN + c] = bf16_rt(cpu_dot_a8(dn_exp, c, &dn_sc, &dn_qs));
            }
        }

        // Unfused A8 WMMA path.
        let xq = gpu
            .qwen4_moe_rotate256_i8(&x_norm_gpu, HIDDEN, rows)
            .expect("rotate256_i8");
        gpu.gemm_qwen4_moe_gate_up_silu_a8_sym(
            &exp.gu_ptrs,
            &tiles_gpu,
            &sorted_gpu,
            &xq,
            &y_gu_gpu,
            GATE_UP_M,
            HIDDEN,
            K_TOP,
            grouped_rows,
            rows,
        )
        .expect("a8_gate_up_sym");
        let got_gu: Vec<f32> = gpu
            .download_f16_bits(&y_gu_gpu)
            .expect("dl y_gu")
            .into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect();
        // Compare live tiles only (sentinel tiles are documented untouched).
        let live_end = tile_ids.iter().take_while(|&&e| e >= 0).count() * 16;
        tally.record(
            spec.name,
            &format!("a8_unfused_gate_up_{tag}"),
            compare(&got_gu[..live_end * INTER], &ref_gu[..live_end * INTER]),
            2e-2,
            1e-2,
        );

        let xq_dn = gpu
            .qwen4_moe_rotate128_i8(&y_gu_gpu, &sorted_gpu, INTER, grouped_rows, total_slots)
            .expect("rotate128_i8");
        gpu.gemm_qwen4_moe_down_a8_sym(
            &exp.dn_ptrs,
            &tiles_gpu,
            &sorted_gpu,
            &xq_dn,
            &y_dn_gpu,
            HIDDEN,
            INTER,
            1,
            grouped_rows,
            total_slots,
        )
        .expect("a8_down_sym");
        let got_dn_unfused: Vec<f32> = gpu
            .download_f16_bits(&y_dn_gpu)
            .expect("dl y_dn unfused")
            .into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect();
        tally.record(
            spec.name,
            &format!("a8_unfused_down_{tag}"),
            compare(
                &got_dn_unfused[..live_end * HIDDEN],
                &ref_dn[..live_end * HIDDEN],
            ),
            2e-2,
            1e-2,
        );

        // Fused opt_rot A8 WMMA path (`gate_up_rot` + `down`).
        let xq2 = gpu
            .qwen4_moe_rotate256_i8(&x_norm_gpu, HIDDEN, rows)
            .expect("rotate256_i8 opt_rot");
        gpu.gemm_qwen4_moe_gate_up_silu_a8_opt_rot_sym(
            &exp.gu_ptrs,
            &tiles_gpu,
            &sorted_gpu,
            &xq2,
            GATE_UP_M,
            HIDDEN,
            K_TOP,
            grouped_rows,
            rows,
        )
        .expect("a8_gate_up_opt_rot");
        gpu.gemm_qwen4_moe_down_a8_opt_rot_sym(
            &exp.dn_ptrs,
            &tiles_gpu,
            &sorted_gpu,
            &y_dn_gpu,
            HIDDEN,
            INTER,
            grouped_rows,
            total_slots,
        )
        .expect("a8_down_opt_rot");
        let got_dn_fused: Vec<f32> = gpu
            .download_f16_bits(&y_dn_gpu)
            .expect("dl y_dn fused")
            .into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect();
        tally.record(
            spec.name,
            &format!("a8_fused_opt_rot_down_{tag}"),
            compare(
                &got_dn_fused[..live_end * HIDDEN],
                &ref_dn[..live_end * HIDDEN],
            ),
            2e-2,
            1e-2,
        );

        for t in [tiles_gpu, sorted_gpu, y_gu_gpu, y_dn_gpu] {
            let _ = gpu.free_tensor(t);
        }
    }

    let _ = gpu.free_tensor(x_norm_gpu);
}

fn check_negative_controls(
    gpu: &mut Gpu,
    rng: &mut Rng,
    s1_256: &[f32],
    s2_256: &[f32],
    tally: &mut Tally,
) {
    // Negative control 1: swap pointer tag on expert 0 from NL3 (0) -> NL4 (1) in an NL234 table
    // and assert K8 GEMV comparator detects the mismatch.
    let spec = SuiteSpec {
        name: "neg_ctrl_nl234",
        layout: Qwen4ExpertLayout::Nl234,
        codecs: [Nl3, Nl4, Nl2, Nl3, Nl4, Nl2, Nl3, Nl4],
        tag_ptrs: true,
    };
    let exp = UploadedExperts::build(gpu, rng, &spec);
    let mut bad_ptrs = exp.gu_ptrs_raw.clone();
    bad_ptrs[0] = (bad_ptrs[0] & !3u64) | Nl4.tag();
    let bad_ptrs_gpu = upload_u64_ptrs(gpu, &bad_ptrs);

    let x_vec: Vec<f32> = (0..HIDDEN).map(|_| 0.5 * rng.signed()).collect();
    let topk: [i32; K_TOP] = [0, 1, 2, 3, 4, 5, 6, 7];
    let x_gpu = gpu.upload_f32(&x_vec, &[HIDDEN]).expect("neg x");
    let topk_gpu = upload_i32(gpu, &topk);
    let y_gate = gpu
        .alloc_tensor(&[K_TOP, INTER], DType::F32)
        .expect("neg yg");
    let y_up = gpu
        .alloc_tensor(&[K_TOP, INTER], DType::F32)
        .expect("neg yu");

    gpu.set_expert_layout(Qwen4ExpertLayout::Nl234);
    gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed(
        &bad_ptrs_gpu,
        &topk_gpu,
        &x_gpu,
        &y_gate,
        &y_up,
        GATE_UP_M,
        HIDDEN,
    )
    .expect("neg gemv");
    let got_gate = gpu.download_f32(&y_gate).expect("neg dl gate");
    let mut ref_gate = vec![0.0f32; K_TOP * INTER];
    for (k_i, &e_id) in topk.iter().enumerate() {
        let e = &exp.cpu_gu[e_id as usize];
        for r in 0..INTER {
            ref_gate[k_i * INTER + r] = cpu_dot_dequant(e, r, &x_vec);
        }
    }
    tally.record_negative_control(
        "k8_gemv_swapped_nl3_to_nl4_ptr_tag",
        compare(&got_gate[..INTER], &ref_gate[..INTER]),
        0.05,
    );

    // Negative control 2: invert the code bytes of expert 0 in an NL3 A8 WMMA table and assert
    // the A8 WMMA comparator catches the corruption.
    let mut corrupt_wire = exp.cpu_gu[0].wire.clone();
    for b in corrupt_wire.iter_mut().take(4096) {
        *b ^= 0xFF;
    }
    let corrupt_buf = gpu
        .upload_raw(&corrupt_wire, &[corrupt_wire.len()])
        .expect("neg corrupt buf");
    let mut corrupt_ptrs = exp.gu_ptrs_raw.clone();
    corrupt_ptrs[0] = corrupt_buf.buf.as_ptr() as u64;
    let corrupt_ptrs_gpu = upload_u64_ptrs(gpu, &corrupt_ptrs);

    let rows = 2usize;
    let x_norm: Vec<f32> = (0..rows * HIDDEN).map(|_| 0.5 * rng.signed()).collect();
    let x_norm_gpu = gpu
        .upload_f32(&x_norm, &[rows, HIDDEN])
        .expect("neg x_norm");
    let tile_ids = vec![0i32];
    let sorted_slots: Vec<i32> = (0..16).map(|i| if i < 8 { i } else { -1 }).collect();
    let tiles_gpu = upload_i32(gpu, &tile_ids);
    let sorted_gpu = upload_i32(gpu, &sorted_slots);
    let y_gu_gpu = gpu
        .alloc_tensor(&[16, INTER], DType::BF16)
        .expect("neg y_gu");

    gpu.set_expert_layout(Qwen4ExpertLayout::Nl3);
    let xq = gpu
        .qwen4_moe_rotate256_i8(&x_norm_gpu, HIDDEN, rows)
        .expect("neg rotate256");
    gpu.gemm_qwen4_moe_gate_up_silu_a8_sym(
        &corrupt_ptrs_gpu,
        &tiles_gpu,
        &sorted_gpu,
        &xq,
        &y_gu_gpu,
        GATE_UP_M,
        HIDDEN,
        K_TOP,
        16,
        rows,
    )
    .expect("neg a8");
    let got_a8: Vec<f32> = gpu
        .download_f16_bits(&y_gu_gpu)
        .expect("neg dl a8")
        .into_iter()
        .map(|b| bf16::from_bits(b).to_f32())
        .collect();

    let mut row0 = x_norm[..HIDDEN].to_vec();
    for blk in row0.chunks_exact_mut(256) {
        cpu_fwht_block(blk, s1_256, s2_256);
    }
    let (sc0, qs0) = quantize_a8_blocks(&row0);
    let mut ref_a8 = vec![0.0f32; INTER];
    for c in 0..INTER {
        let g = bf16_rt(cpu_dot_a8(&exp.cpu_gu[0], c, &sc0, &qs0));
        let u = bf16_rt(cpu_dot_a8(&exp.cpu_gu[0], c + INTER, &sc0, &qs0));
        ref_a8[c] = bf16_rt(silu_mul(g, u));
    }
    tally.record_negative_control(
        "a8_wmma_corrupted_nl3_codes",
        compare(&got_a8[..INTER], &ref_a8),
        0.05,
    );

    for t in [
        bad_ptrs_gpu,
        x_gpu,
        topk_gpu,
        y_gate,
        y_up,
        corrupt_buf,
        corrupt_ptrs_gpu,
        x_norm_gpu,
        tiles_gpu,
        sorted_gpu,
        y_gu_gpu,
    ] {
        let _ = gpu.free_tensor(t);
    }
    exp.free(gpu);
}

fn main() {
    let started = Instant::now();
    let mut gpu = Gpu::init().expect("gpu init");
    if !gpu.arch_caps.is_gfx1201() {
        eprintln!(
            "qwen4_nl_oracle: exact gfx1201 only (detected {})",
            gpu.arch
        );
        std::process::exit(2);
    }
    gpu.reserve_qwen4_moe_ep_a8(16, K_TOP, HIDDEN, INTER)
        .expect("reserve_qwen4_moe_ep_a8");
    gpu.prewarm_qwen4_moe_non_mq4_experts(false, false, false, false, true, true)
        .expect("prewarm NL kernels");

    let s1_256 = gen_fwht_signs(42, 256);
    let s2_256 = gen_fwht_signs(1042, 256);
    let s1_128 = gen_fwht_signs(43, 128);
    let s2_128 = gen_fwht_signs(1043, 128);

    let suites = [
        SuiteSpec {
            name: "nl2_via_nl234",
            layout: Qwen4ExpertLayout::Nl234,
            codecs: [Nl2; N_EXPERTS],
            tag_ptrs: true,
        },
        SuiteSpec {
            name: "nl3",
            layout: Qwen4ExpertLayout::Nl3,
            codecs: [Nl3; N_EXPERTS],
            tag_ptrs: false,
        },
        SuiteSpec {
            name: "nl4",
            layout: Qwen4ExpertLayout::Nl4,
            codecs: [Nl4; N_EXPERTS],
            tag_ptrs: false,
        },
        SuiteSpec {
            name: "nl34_mixed",
            layout: Qwen4ExpertLayout::Nl34,
            codecs: [Nl3, Nl4, Nl3, Nl4, Nl4, Nl3, Nl4, Nl3],
            tag_ptrs: true,
        },
        SuiteSpec {
            name: "nl234_mixed",
            layout: Qwen4ExpertLayout::Nl234,
            codecs: [Nl3, Nl4, Nl2, Nl3, Nl4, Nl2, Nl2, Nl4],
            tag_ptrs: true,
        },
    ];

    let mut rng = Rng(0x2026_0970_0153_9001);
    let mut tally = Tally {
        cases: 0,
        failures: 0,
    };

    for spec in &suites {
        let exp = UploadedExperts::build(&gpu, &mut rng, spec);
        check_k8_gemv(&mut gpu, &mut rng, spec, &exp, &s1_128, &s2_128, &mut tally);
        check_a8_wmma(
            &mut gpu, &mut rng, spec, &exp, &s1_256, &s2_256, &s1_128, &s2_128, &mut tally,
        );
        exp.free(&mut gpu);
    }
    check_negative_controls(&mut gpu, &mut rng, &s1_256, &s2_256, &mut tally);

    println!(
        "{}",
        json!({
            "summary": true,
            "arch": gpu.arch,
            "cases": tally.cases,
            "failures": tally.failures,
            "all_passed": tally.failures == 0,
            "secs": started.elapsed().as_secs_f64(),
        })
    );
    std::process::exit(if tally.failures == 0 { 0 } else { 1 });
}
