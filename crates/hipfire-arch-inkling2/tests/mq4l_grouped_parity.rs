// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Brief 13 gate 1 for the grouped core (weight Lever 2): MQ4G256V2-Lloyd
//! (qt52) grouped MoE GEMM-vs-CPU parity at model widths (tolerance 1e-4),
//! plus fail-closed refusal probes.
//!
//! Grouped sister of `mq4l_moe_parity.rs` (same TOL, same single-LUT
//! convention — `experts[0]`'s codebook for every expert of the launch, the
//! scalar loop's convention): the gate_up arm runs REAL mq4l-experts artifact
//! bytes (layer 0, expert 0, K=2304) through
//! `gemm_mq4g256v2l_moe_grouped_f32` vs a scalar CPU decode of the same
//! centered bytes; the down arm runs a synthetic K=1280 Lloyd tensor (same
//! synthesis as the indexed down parity: borrowed real headers, nearest-level
//! assignment, the 1152-logical/1280-physical contract). Both arms use one
//! expert and 16 flat slots (one CTA tile), F32 X rows.
//!
//! `#[ignore]`d: needs the mq4l artifact and a gfx1100 GPU. Run fresh-process,
//! one gate at a time:
//!
//! ```powershell
//! $env:HIPFIRE_HOME = 'D:\hipfire-models\inkling2-home'
//! $env:HIPFIRE_GRAPH = '0'
//! cargo test -p hipfire-arch-inkling2 --release --test mq4l_grouped_parity -- --ignored --nocapture
//! ```
//!
//! Artifact under test: D:\hipfire-models\inkling2-mini-mq4l.hfq
//! (md5 8bf8674fc1aee056380bb5a2b80ebb67, experts-only Lloyd).

use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_dispatch::pipeline::{
    grouped_mq4l_gemm_prepared, grouped_mq4l_gemm_tier, GroupedMq4lTables, PrefillActTier,
};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::lloyd_lut::lloyd_lut_c16_from_levels;
use hipfire_runtime::lloyd_lut::{
    apply_lloyd_centering, lloyd_levels_from_sidecar, lloyd_luts_from_levels, lloyd_sidecar_name,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const ART: &str = r"D:\hipfire-models\inkling2-mini-mq4l.hfq";
/// Brief gate bar (grouped kernel-vs-CPU scalar decode), same as the indexed twins.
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

/// FWHT-256 forward with LCG signs — mirror of `gpu.rs::fwht256_forward`
/// (test-only copy).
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

fn expert_levels(weights: &Inkling2Weights, name: &str) -> [f32; 16] {
    let side = weights
        .get(&lloyd_sidecar_name(name))
        .expect("lloyd sidecar");
    lloyd_levels_from_sidecar(side.info.quant_type, &side.info.shape, &side.data)
        .expect("parse levels")
}

#[test]
#[ignore = "needs the mq4l-experts artifact + gfx1100"]
fn mq4l_grouped_gate_up_parity_k2304() {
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

    // Real expert bytes + real sidecar levels, centered like the loader.
    let name = "model.llm.layers.0.mlp.experts.0.gate_up_proj.weight";
    let t = weights.get(name).expect("expert tensor");
    assert_eq!(
        t.info.quant_type, 52,
        "experts must be qt52 in this artifact"
    );
    let levels = expert_levels(&weights, name);
    let (_, lut_f16) = lloyd_luts_from_levels(&levels);
    let mut centered = t.data.clone();
    apply_lloyd_centering(&mut centered, m, k).expect("center headers");

    // 16 flat slots on one expert, random F32 rows rotated on GPU (isolates
    // kernel math like the indexed parity precedent).
    const SLOTS: usize = 16;
    let mut st = 0x12345678u64;
    let x: Vec<f32> = (0..SLOTS * k)
        .map(|_| {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let x_buf = upload_f32(&mut gpu, &x);
    let xr = alloc_f32_zeros(&mut gpu, SLOTS * k);
    gpu.rotate_x_mq_batched(&x_buf, &xr, k, SLOTS)
        .expect("rotate_x_mq_batched");
    gpu.hip.device_synchronize().expect("rot sync");
    let x_ref = download_f32(&gpu, &xr, SLOTS * k);

    let expert = upload_bytes(&mut gpu, &centered);
    let ptrs = upload_u64(&mut gpu, &[expert.buf.as_ptr() as u64]);
    let tiles = upload_i32(&mut gpu, &[0]);
    let sorted: Vec<i32> = (0..SLOTS as i32).collect();
    let sorted_buf = upload_i32(&mut gpu, &sorted);
    let tables = GroupedMq4lTables {
        expert_weight_ptrs: &ptrs,
        expert_tile_ids: &tiles,
        sorted_slot_index: &sorted_buf,
        expert_offsets: None,
    };
    let y = alloc_f32_zeros(&mut gpu, SLOTS * m);
    grouped_mq4l_gemm_tier(
        &mut gpu,
        PrefillActTier::F16,
        &tables,
        &xr,
        &y,
        m,
        k,
        1,
        SLOTS,
        Some(lut_f16),
    )
    .expect("lloyd grouped gate_up launch");
    gpu.hip.device_synchronize().expect("launch sync");
    let got = download_f32(&gpu, &y, SLOTS * m);

    let groups = k / 256;
    let mut max_err = 0f32;
    for s in 0..SLOTS {
        for row in 0..m {
            let w = deq_lloyd_row(&centered, row, groups, &levels);
            let want = dot(&w, &x_ref[s * k..(s + 1) * k]);
            // Y_grouped is [m_total, M]: slot s, weight row `row`.
            max_err = max_err.max((got[s * m + row] - want).abs());
        }
    }
    println!("mq4l grouped gate_up K=2304 real-bytes max|d| = {max_err:e}");
    assert!(
        max_err <= TOL,
        "grouped gate_up parity {max_err:e} exceeds {TOL:e}"
    );
}

#[test]
#[ignore = "needs the mq4l-experts artifact + gfx1100"]
fn mq4l_grouped_down_parity_k1280() {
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
    // Real sidecar levels (expert 0 down), synthetic K=1280 rows honoring the
    // 1152-logical/1280-physical contract — the indexed down parity's
    // synthesis (borrowed real headers, nearest-level assignment).
    let name = "model.llm.layers.0.mlp.experts.0.down_proj.weight";
    let levels = expert_levels(&weights, name);
    let (_, lut_f16) = lloyd_luts_from_levels(&levels);

    const M: usize = 64;
    const K: usize = 1280;
    const GROUPS: usize = K / 256;
    const SLOTS: usize = 16;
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
    let x: Vec<f32> = (0..SLOTS * K)
        .map(|_| {
            stx = stx
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((stx >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let x_buf = upload_f32(&mut gpu, &x);
    let expert = upload_bytes(&mut gpu, &packed);
    let ptrs = upload_u64(&mut gpu, &[expert.buf.as_ptr() as u64]);
    let tiles = upload_i32(&mut gpu, &[0]);
    let sorted: Vec<i32> = (0..SLOTS as i32).collect();
    let sorted_buf = upload_i32(&mut gpu, &sorted);
    let tables = GroupedMq4lTables {
        expert_weight_ptrs: &ptrs,
        expert_tile_ids: &tiles,
        sorted_slot_index: &sorted_buf,
        expert_offsets: None,
    };
    let y = alloc_f32_zeros(&mut gpu, SLOTS * M);
    grouped_mq4l_gemm_tier(
        &mut gpu,
        PrefillActTier::F16,
        &tables,
        &x_buf,
        &y,
        M,
        K,
        1,
        SLOTS,
        Some(lut_f16),
    )
    .expect("lloyd grouped down launch");
    gpu.hip.device_synchronize().expect("launch sync");
    let got = download_f32(&gpu, &y, SLOTS * M);
    let mut max_err = 0f32;
    for s in 0..SLOTS {
        for row in 0..M {
            let want = dot(&ref_rows[row], &x[s * K..(s + 1) * K]);
            max_err = max_err.max((got[s * M + row] - want).abs());
        }
    }
    println!("mq4l grouped down K=1280 synthetic max|d| = {max_err:e}");
    assert!(
        max_err <= TOL,
        "grouped down parity {max_err:e} exceeds {TOL:e}"
    );
}

fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (
        a.iter().map(|&x| x as f64).sum::<f64>() / n,
        b.iter().map(|&x| x as f64).sum::<f64>() / n,
    );
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (dx, dy) = (x as f64 - ma, y as f64 - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    sab / (saa * sbb).sqrt()
}

/// Option-A core gate: the grouped i8-MMQ Lloyd core on real mq4l expert
/// bytes vs the CPU scalar Lloyd reference (exact F32 decode of the centered
/// stream). X rows are rotated on-device and quantized through the same
/// `block_i8_128` path production uses, so the gap is the A8 quantization
/// noise plus any core error. Bar is r >= 0.999 per slot-block (quantization
/// noise is ~1e-4; a codebook/decode bug blows through by orders of
/// magnitude) — an envelope bar, never a kernel-vs-scalar bitwise one.
/// Covers gate_up (M=64 rows, K=2304) and down (M=64 rows, K=1280): same
/// kernel, different K-loop trip counts.
#[test]
#[ignore = "needs the mq4l-experts artifact + gfx1100"]
fn mq4l_grouped_a8_mmq_parity() {
    use hipfire_runtime::lloyd_lut::apply_lloyd_centering;
    ensure_home();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP — no GPU ({e:?}).");
            return;
        }
    };
    if !gpu.arch_caps.is_gfx1100() {
        eprintln!("SKIP — the A8 Lloyd core admits exact gfx1100 only.");
        return;
    }
    let (_cfg, weights) = open_weights();
    const SLOTS: usize = 64;
    const ROWS: usize = 64;
    for (tag, name, k) in [
        (
            "gate_up",
            "model.llm.layers.0.mlp.experts.0.gate_up_proj.weight",
            2304usize,
        ),
        (
            "down",
            "model.llm.layers.0.mlp.experts.0.down_proj.weight",
            1280usize,
        ),
    ] {
        let t = weights.get(name).expect("expert tensor");
        assert_eq!(t.info.quant_type, 52, "experts must be qt52");
        let levels = expert_levels(&weights, name);
        let c16 = lloyd_lut_c16_from_levels(&levels).expect("C16 codebook");
        // First ROWS rows, centered exactly like the loader.
        let stride = (k / 256) * 136;
        let mut centered = t.data[..ROWS * stride].to_vec();
        apply_lloyd_centering(&mut centered, ROWS, k).expect("center headers");
        let expert = upload_bytes(&mut gpu, &centered);
        let ptrs = upload_u64(&mut gpu, &[expert.buf.as_ptr() as u64]);
        let tiles = upload_i32(&mut gpu, &[0, 0, 0, 0]);
        let sorted: Vec<i32> = (0..SLOTS as i32).collect();
        let sorted_buf = upload_i32(&mut gpu, &sorted);
        let offsets = upload_i32(&mut gpu, &[0, SLOTS as i32]);
        let tables = GroupedMq4lTables {
            expert_weight_ptrs: &ptrs,
            expert_tile_ids: &tiles,
            sorted_slot_index: &sorted_buf,
            expert_offsets: Some(&offsets),
        };
        let mut st = 0x9e3779b97f4a7c15u64.wrapping_add(k as u64);
        let x: Vec<f32> = (0..SLOTS * k)
            .map(|_| {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((st >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        let x_buf = upload_f32(&mut gpu, &x);
        let xr = alloc_f32_zeros(&mut gpu, SLOTS * k);
        gpu.rotate_x_mq_batched(&x_buf, &xr, k, SLOTS)
            .expect("rotate_x_mq_batched");
        gpu.hip.device_synchronize().expect("rot sync");
        let x_ref = download_f32(&gpu, &xr, SLOTS * k);
        let xq = gpu.ensure_int8_mmq_x(&xr, SLOTS, k).expect("int8 quantize");
        let y = alloc_f32_zeros(&mut gpu, SLOTS * ROWS);
        grouped_mq4l_gemm_prepared(
            &mut gpu,
            PrefillActTier::A8,
            &tables,
            xq,
            &y,
            ROWS,
            k,
            1,
            SLOTS,
            SLOTS,
            Some(c16),
        )
        .expect("lloyd grouped A8 launch");
        gpu.hip.device_synchronize().expect("launch sync");
        let got = download_f32(&gpu, &y, SLOTS * ROWS);
        let groups = k / 256;
        let mut worst_r = 1f64;
        let mut worst_d = 0f32;
        for s in 0..SLOTS {
            let want_block: Vec<f32> = (0..ROWS)
                .map(|row| {
                    dot(
                        &deq_lloyd_row(&centered, row, groups, &levels),
                        &x_ref[s * k..(s + 1) * k],
                    )
                })
                .collect();
            for row in 0..ROWS {
                worst_d = worst_d.max((got[s * ROWS + row] - want_block[row]).abs());
            }
            let r = pearson(&got[s * ROWS..(s + 1) * ROWS], &want_block);
            worst_r = worst_r.min(r);
        }
        println!("mq4l grouped A8 {tag} K={k}: worst slot r={worst_r:.7}, max|d|={worst_d:e}");
        assert!(
            worst_r >= 0.999,
            "grouped A8 {tag}: r {worst_r:.7} < 0.999 (codebook/decode bug?)"
        );
    }
}

#[test]
#[ignore = "needs a gfx1100 GPU (fail-closed probes, no artifact)"]
fn mq4l_grouped_launchers_fail_closed() {
    ensure_home();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP — no GPU ({e:?}).");
            return;
        }
    };
    let dummy = alloc_f32_zeros(&mut gpu, 8);
    let tables = GroupedMq4lTables {
        expert_weight_ptrs: &dummy,
        expert_tile_ids: &dummy,
        sorted_slot_index: &dummy,
        expert_offsets: None,
    };
    let lut = Some([0u32; 8]);
    // A8 runs only through the prepared sidecar entry (the fused slot
    // producer owns the slot gather); A4/FP8 have no Lloyd core at all.
    for tier in [PrefillActTier::A8, PrefillActTier::A4, PrefillActTier::Fp8] {
        let err = grouped_mq4l_gemm_tier(
            &mut gpu, tier, &tables, &dummy, &dummy, 64, 2304, 1, 16, lut,
        )
        .expect_err("non-F16 tier must fail");
        println!("grouped tier {tier:?} refusal: {err:?}");
    }
    // The prepared A8 entry fails closed without offsets, without a C16
    // codebook, and on a non-A8 tier.
    let xq = std::ptr::null_mut();
    for (tier, msg) in [
        (PrefillActTier::A8, "missing offsets"),
        (PrefillActTier::F16, "non-A8 tier"),
    ] {
        let err = grouped_mq4l_gemm_prepared(
            &mut gpu,
            tier,
            &tables,
            xq,
            &dummy,
            2304,
            2304,
            1,
            512,
            64,
            Some([0u32; 4]),
        )
        .expect_err("prepared misuse must fail");
        println!("grouped prepared {msg} refusal: {err:?}");
    }
    let tables_off = GroupedMq4lTables {
        expert_weight_ptrs: &dummy,
        expert_tile_ids: &dummy,
        sorted_slot_index: &dummy,
        expert_offsets: Some(&dummy),
    };
    let err = grouped_mq4l_gemm_prepared(
        &mut gpu,
        PrefillActTier::A8,
        &tables_off,
        xq,
        &dummy,
        2304,
        2304,
        1,
        512,
        64,
        None,
    )
    .expect_err("missing C16 must fail");
    println!("grouped prepared missing-C16 refusal: {err:?}");
    // Ragged K is refused, never silently truncated.
    let err = grouped_mq4l_gemm_tier(
        &mut gpu,
        PrefillActTier::F16,
        &tables,
        &dummy,
        &dummy,
        64,
        1152,
        1,
        16,
        lut,
    )
    .expect_err("K=1152 must fail");
    println!("grouped K=1152 refusal: {err:?}");
    // Missing LUT is refused, never decoded on the uniform grid.
    let err = grouped_mq4l_gemm_tier(
        &mut gpu,
        PrefillActTier::F16,
        &tables,
        &dummy,
        &dummy,
        64,
        2304,
        1,
        16,
        None,
    )
    .expect_err("None LUT must fail");
    println!("grouped None-LUT refusal: {err:?}");
}
