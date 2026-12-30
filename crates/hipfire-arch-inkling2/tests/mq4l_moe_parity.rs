// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Brief 13 gate 1: MQ4G256V2-Lloyd (qt52) indexed MoE kernel-vs-CPU parity
//! at model dims (tolerance 1e-4), plus fail-closed refusal probes.
//!
//! - gate_up: REAL mq4l-experts artifact bytes (layer 0, expert 0,
//!   K=2304 = 9 groups: 2 quads + 1 tail) through
//!   `gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched` vs a scalar CPU decode
//!   of the same centered bytes (sc*C[q]+zp', C[q]=L[q]-7.5).
//! - down: synthetic K=1280 Lloyd tensor (5 groups: 1 quad + 1 tail, the
//!   model down-K including the 1152->1280 zero-tail contract) through
//!   `gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded` vs scalar decode.
//! - refusal: K=1152 (ragged, not K%256==0... it IS divisible; the refusal
//!   probe uses K=1151) and LUT=None both fail closed.
//!
//! `#[ignore]`d: needs the mq4l artifact and a gfx1100 GPU. Run fresh-process,
//! one gate at a time:
//!
//! ```powershell
//! $env:HIPFIRE_HOME = 'D:\hipfire-models\inkling2-home'
//! $env:HIPFIRE_GRAPH = '0'
//! cargo test -p hipfire-arch-inkling2 --release --test mq4l_moe_parity -- --ignored --nocapture
//! ```
//!
//! Artifact under test: D:\hipfire-models\inkling2-mini-mq4l.hfq
//! (md5 8bf8674fc1aee056380bb5a2b80ebb67, experts-only Lloyd).

use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::lloyd_lut::{
    apply_lloyd_centering, lloyd_levels_from_sidecar, lloyd_luts_from_levels, lloyd_sidecar_name,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const ART: &str = r"D:\hipfire-models\inkling2-mini-mq4l.hfq";
const K_TOP: usize = 8;
/// Brief gate bar (kernel-vs-CPU scalar decode).
const TOL: f32 = 1e-4;

fn ensure_home() {
    if std::env::var("HIPFIRE_HOME").is_err() {
        std::env::set_var("HIPFIRE_HOME", r"D:\hipfire-models\inkling2-home");
    }
    assert_eq!(
        std::env::var("HIPFIRE_GRAPH").as_deref(),
        Ok("0"),
        "gates require HIPFIRE_GRAPH=0"
    );
}

fn upload_bytes(gpu: &mut Gpu, data: &[u8]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[data.len()], DType::Raw)
        .expect("alloc raw");
    gpu.hip.memcpy_htod(&t.buf, data).expect("htod");
    t
}

fn upload_f32(gpu: &mut Gpu, data: &[f32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let t = gpu
        .alloc_tensor(&[data.len()], DType::F32)
        .expect("alloc f32");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod f32");
    t
}

fn upload_i32(gpu: &mut Gpu, data: &[i32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let t = gpu
        .alloc_tensor(&[data.len() * 4], DType::Raw)
        .expect("alloc i32");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod i32");
    t
}

fn upload_u64(gpu: &mut Gpu, data: &[u64]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    let t = gpu
        .alloc_tensor(&[data.len() * 8], DType::Raw)
        .expect("alloc u64");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod u64");
    t
}

fn alloc_f32_zeros(gpu: &mut Gpu, n: usize) -> GpuTensor {
    let t = gpu.alloc_tensor(&[n], DType::F32).expect("alloc zeros");
    gpu.hip.memset(&t.buf, 0, n * 4).expect("memset");
    t
}

fn download_f32(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    gpu.hip.memcpy_dtoh(bytes, &t.buf).expect("dtoh");
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Scalar Lloyd decode of one centered row: w = sc*(L[q]-7.5) + zp'.
fn deq_lloyd_row(centered: &[u8], row: usize, groups: usize, levels: &[f32; 16]) -> Vec<f32> {
    let rb = groups * 136;
    let mut w = vec![0f32; groups * 256];
    for g in 0..groups {
        let off = row * rb + g * 136;
        for half in 0..2 {
            let sc = f16_to_f32(u16::from_le_bytes(
                centered[off + half * 4..off + half * 4 + 2]
                    .try_into()
                    .unwrap(),
            ));
            let zp = f16_to_f32(u16::from_le_bytes(
                centered[off + half * 4 + 2..off + half * 4 + 4]
                    .try_into()
                    .unwrap(),
            ));
            for t in 0..16 {
                let pk = u32::from_le_bytes(
                    centered[off + 8 + 4 * (half * 16 + t)..off + 12 + 4 * (half * 16 + t)]
                        .try_into()
                        .unwrap(),
                );
                for n in 0..8 {
                    let q = ((pk >> (4 * n)) & 0xF) as usize;
                    w[g * 256 + half * 128 + t * 8 + n] = sc * (levels[q] - 7.5) + zp;
                }
            }
        }
    }
    w
}

fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

/// FWHT-256 forward with LCG signs — mirror of `gpu.rs::fwht256_forward` /
/// `fwht_signs` (test-only copy; gpu.rs is not this brief's file).
fn fwht_signs(seed: u32) -> [f32; 256] {
    let mut state = seed;
    let mut out = [0.0f32; 256];
    for v in out.iter_mut() {
        state = state.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
        *v = if (state >> 16) & 1 == 1 { 1.0 } else { -1.0 };
    }
    out
}

fn fwht256_forward(group: &mut [f32; 256], s1: &[f32; 256], s2: &[f32; 256]) {
    for i in 0..256 {
        group[i] *= s1[i];
    }
    let mut stride = 1;
    while stride < 256 {
        let mut j = 0;
        while j < 256 {
            for k in 0..stride {
                let a = group[j + k];
                let b = group[j + k + stride];
                group[j + k] = a + b;
                group[j + k + stride] = a - b;
            }
            j += stride * 2;
        }
        stride <<= 1;
    }
    for i in 0..256 {
        group[i] *= 0.0625 * s2[i];
    }
}

fn open_weights() -> (Inkling2Config, Inkling2Weights) {
    let hfq = HfqFile::open(std::path::Path::new(ART)).expect("open mq4l artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("parse config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("index weights");
    (cfg, weights)
}

#[test]
#[ignore = "needs the mq4l-experts artifact + gfx1100"]
fn mq4l_gate_up_kernel_parity_k2304() {
    ensure_home();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP — no GPU ({e:?}).");
            return;
        }
    };
    if !gpu.arch_caps.is_wave32() {
        eprintln!("SKIP — requires an RDNA wave32 device.");
        return;
    }
    let (cfg, weights) = open_weights();
    let (m, k) = (2 * cfg.inter, cfg.n_embd);
    assert_eq!((m, k), (2304, 2304), "model dims for gate_up");

    // Real expert bytes + real sidecar levels.
    let name = "model.llm.layers.0.mlp.experts.0.gate_up_proj.weight";
    let t = weights.get(name).expect("expert tensor");
    assert_eq!(
        t.info.quant_type, 52,
        "experts must be qt52 in this artifact"
    );
    let side = weights
        .get(&lloyd_sidecar_name(name))
        .expect("lloyd sidecar");
    let levels = lloyd_levels_from_sidecar(side.info.quant_type, &side.info.shape, &side.data)
        .expect("parse levels");
    let (_, lut_f16) = lloyd_luts_from_levels(&levels);

    let mut centered = t.data.clone();
    apply_lloyd_centering(&mut centered, m, k).expect("center headers");

    // Random input, FWHT-rotated on GPU (isolates kernel math like the
    // tail-parity precedent); reference dots the downloaded rotated row.
    let mut st = 0x12345678u64;
    let x: Vec<f32> = (0..k)
        .map(|_| {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let x_buf = upload_f32(&mut gpu, &x);
    let xr = alloc_f32_zeros(&mut gpu, k);
    gpu.rotate_x_mq(&x_buf, &xr, k).expect("rotate_x_mq");
    gpu.hip.device_synchronize().expect("rot sync");
    let x_ref = download_f32(&gpu, &xr, k);

    let expert = upload_bytes(&mut gpu, &centered);
    let ptrs = upload_u64(&mut gpu, &[expert.buf.as_ptr() as u64]);
    // 7 valid picks + 1 invalid (id 99, n_experts=1) -> zeros arm.
    let topk: Vec<i32> = vec![0, 0, 0, 0, 0, 0, 0, 99];
    let topk_buf = upload_i32(&mut gpu, &topk);
    let mi = m / 2;
    let y_gate = alloc_f32_zeros(&mut gpu, K_TOP * mi);
    let y_up = alloc_f32_zeros(&mut gpu, K_TOP * mi);
    gpu.gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
        &ptrs,
        &topk_buf,
        &xr,
        &y_gate,
        &y_up,
        m,
        k,
        K_TOP,
        1,
        Some(lut_f16),
    )
    .expect("lloyd gate_up launch");
    gpu.hip.device_synchronize().expect("launch sync");
    let got_gate = download_f32(&gpu, &y_gate, K_TOP * mi);
    let got_up = download_f32(&gpu, &y_up, K_TOP * mi);

    let groups = k / 256;
    let mut max_err = 0f32;
    for j in 0..K_TOP {
        for row in 0..mi {
            let (got, w) = if j < 7 {
                (
                    got_gate[j * mi + row],
                    deq_lloyd_row(&centered, row, groups, &levels),
                )
            } else {
                (got_gate[j * mi + row], vec![0.0; k]) // invalid expert -> zeros
            };
            let want = if j < 7 { dot(&w, &x_ref) } else { 0.0 };
            max_err = max_err.max((got - want).abs());
        }
        for row in 0..mi {
            let (got, w) = if j < 7 {
                (
                    got_up[j * mi + row],
                    deq_lloyd_row(&centered, row + mi, groups, &levels),
                )
            } else {
                (got_up[j * mi + row], vec![0.0; k])
            };
            let want = if j < 7 { dot(&w, &x_ref) } else { 0.0 };
            max_err = max_err.max((got - want).abs());
        }
    }
    println!("mq4l gate_up K=2304 real-bytes max|d| = {max_err:e}");
    assert!(max_err <= TOL, "gate_up parity {max_err:e} exceeds {TOL:e}");
}

#[test]
#[ignore = "needs the mq4l-experts artifact + gfx1100"]
fn mq4l_down_kernel_parity_k1280() {
    ensure_home();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP — no GPU ({e:?}).");
            return;
        }
    };
    if !gpu.arch_caps.is_wave32() {
        eprintln!("SKIP — requires an RDNA wave32 device.");
        return;
    }
    let (_cfg, weights) = open_weights();
    // Real sidecar levels (expert 0 down), synthetic K=1280 rows honoring
    // the 1152-logical/1280-physical contract (natural-domain zero tail).
    let name = "model.llm.layers.0.mlp.experts.0.down_proj.weight";
    let side = weights
        .get(&lloyd_sidecar_name(name))
        .expect("lloyd sidecar");
    let levels = lloyd_levels_from_sidecar(side.info.quant_type, &side.info.shape, &side.data)
        .expect("parse levels");
    let (_, lut_f16) = lloyd_luts_from_levels(&levels);

    const M: usize = 64;
    const K: usize = 1280;
    const GROUPS: usize = K / 256;
    let s1 = fwht_signs(42);
    let s2 = fwht_signs(1042);
    let mut st = 0xDEADBEEFu64;
    let mut natural = vec![0f32; M * K];
    for r in 0..M {
        for c in 0..1152 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            natural[r * K + c] = ((st >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
        }
    }
    // Realistic headers: borrow per-group sc/zp from the real artifact down
    // tensor (layer 0, expert 0, rows 0..M mod its row count), center them,
    // and assign each rotated value to its nearest scaled codebook entry.
    // (The artifact down is K=1152 flat; only its headers are reused — the
    // payload here is synthetic K=1280 honoring the padded contract.)
    let dname = "model.llm.layers.0.mlp.experts.0.down_proj.weight";
    let dt = weights.get(dname).expect("real down tensor");
    let dgroups = 1152 / 256;
    let drb = dgroups * 136;
    assert!(dt.data.len() >= M * drb, "down rows for header borrow");
    let mut packed = vec![0u8; M * GROUPS * 136];
    let mut ref_rows: Vec<Vec<f32>> = Vec::with_capacity(M);
    for r in 0..M {
        let mut ref_row = vec![0f32; K];
        for g in 0..GROUPS {
            let mut grp = [0f32; 256];
            grp.copy_from_slice(&natural[r * K + g * 256..r * K + (g + 1) * 256]);
            fwht256_forward(&mut grp, &s1, &s2);
            let off = r * GROUPS * 136 + g * 136;
            // Cycle the real headers across groups (real tensor has 4.5
            // groups/row; group g borrows real group g % dgroups of row r).
            let rg = g % dgroups;
            let roff = r * drb + rg * 136;
            for half in 0..2 {
                let sc = f16_to_f32(u16::from_le_bytes(
                    dt.data[roff + half * 4..roff + half * 4 + 2]
                        .try_into()
                        .unwrap(),
                ));
                let zp_d = f16_to_f32(u16::from_le_bytes(
                    dt.data[roff + half * 4 + 2..roff + half * 4 + 4]
                        .try_into()
                        .unwrap(),
                ));
                let zp = f16_to_f32(f32_to_f16_bits(zp_d + 7.5 * sc));
                packed[off + half * 4..off + half * 4 + 2]
                    .copy_from_slice(&f32_to_f16_bits(sc).to_le_bytes());
                packed[off + half * 4 + 2..off + half * 4 + 4]
                    .copy_from_slice(&f32_to_f16_bits(zp).to_le_bytes());
                for tt in 0..16 {
                    let mut pk = 0u32;
                    for n in 0..8 {
                        let v = grp[half * 128 + tt * 8 + n];
                        let mut best = 0;
                        let mut bd = f32::INFINITY;
                        for (qi, lv) in levels.iter().enumerate() {
                            let d = (v - (sc * (lv - 7.5) + zp)).abs();
                            if d < bd {
                                bd = d;
                                best = qi;
                            }
                        }
                        pk |= (best as u32) << (4 * n);
                        ref_row[g * 256 + half * 128 + tt * 8 + n] = sc * (levels[best] - 7.5) + zp;
                    }
                    packed[off + 8 + 4 * (half * 16 + tt)..off + 12 + 4 * (half * 16 + tt)]
                        .copy_from_slice(&pk.to_le_bytes());
                }
            }
        }
        ref_rows.push(ref_row);
    }

    let mut stx = 0x1234u64;
    let x: Vec<f32> = (0..K)
        .map(|_| {
            stx = stx
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((stx >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let x_buf = upload_f32(&mut gpu, &x);
    let xr = alloc_f32_zeros(&mut gpu, K);
    gpu.rotate_x_mq(&x_buf, &xr, K).expect("rotate_x_mq");
    gpu.hip.device_synchronize().expect("rot sync");
    let x_ref = download_f32(&gpu, &xr, K);

    // rot_batch [N=1 × K_TOP × K]: same rotated row per krank.
    let mut rot = vec![0f32; K_TOP * K];
    for j in 0..K_TOP {
        rot[j * K..(j + 1) * K].copy_from_slice(&x_ref);
    }
    let rot_buf = upload_f32(&mut gpu, &rot);
    let expert = upload_bytes(&mut gpu, &packed);
    let ptrs = upload_u64(&mut gpu, &[expert.buf.as_ptr() as u64]);
    let topk: Vec<i32> = vec![0; K_TOP];
    let topk_buf = upload_i32(&mut gpu, &topk);
    let out = alloc_f32_zeros(&mut gpu, K_TOP * M);
    gpu.gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
        &ptrs,
        &topk_buf,
        &rot_buf,
        &out,
        M,
        K,
        K_TOP,
        1,
        Some(lut_f16),
    )
    .expect("lloyd down launch");
    gpu.hip.device_synchronize().expect("launch sync");
    let got = download_f32(&gpu, &out, K_TOP * M);
    let mut max_err = 0f32;
    for j in 0..K_TOP {
        for row in 0..M {
            let want = dot(&ref_rows[row], &x_ref);
            max_err = max_err.max((got[j * M + row] - want).abs());
        }
    }
    println!("mq4l down K=1280 synthetic max|d| = {max_err:e}");
    assert!(max_err <= TOL, "down parity {max_err:e} exceeds {TOL:e}");
}

#[test]
#[ignore = "needs a gfx1100 GPU (fail-closed probes, no artifact)"]
fn mq4l_launchers_fail_closed() {
    ensure_home();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP — no GPU ({e:?}).");
            return;
        }
    };
    let dummy = alloc_f32_zeros(&mut gpu, 8);
    let lut = Some([0u32; 8]);
    // Ragged K is refused, never silently truncated (1152 % 256 = 128).
    let err = gpu
        .gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
            &dummy, &dummy, &dummy, &dummy, &dummy, 64, 1152, K_TOP, 1, lut,
        )
        .expect_err("K=1152 must fail");
    println!("gate_up K=1152 refusal: {err:?}");
    let err = gpu
        .gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
            &dummy, &dummy, &dummy, &dummy, 64, 1151, K_TOP, 1, lut,
        )
        .expect_err("K=1151 must fail");
    println!("down K=1151 refusal: {err:?}");
    // Missing LUT is refused, never decoded on the uniform grid.
    let err = gpu
        .gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
            &dummy, &dummy, &dummy, &dummy, &dummy, 64, 2304, K_TOP, 1, None,
        )
        .expect_err("None LUT must fail");
    println!("gate_up None-LUT refusal: {err:?}");
    let err = gpu
        .gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
            &dummy, &dummy, &dummy, &dummy, 64, 1280, K_TOP, 1, None,
        )
        .expect_err("None LUT must fail");
    println!("down None-LUT refusal: {err:?}");
}
