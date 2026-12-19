// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Check RDNA3 DeepSeek4 WMMA scores and top-k against the CPU.
//! On gfx1151 also compare the portable and cooperative K kernels.

use rdna_compute::{DType, Gpu, GpuTensor};

const H: usize = 64;
const D: usize = 128;
const POISON_BITS: u32 = 0x7fc0_1234;

struct Case {
    name: &'static str,
    batch: usize,
    n_iter: usize,
    n_stride: usize,
}

fn upload_i32(gpu: &mut Gpu, values: &[i32]) -> GpuTensor {
    let tensor = gpu
        .alloc_tensor(&[values.len() * 4], DType::Raw)
        .expect("alloc i32 tensor");
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    };
    gpu.hip
        .memcpy_htod(&tensor.buf, bytes)
        .expect("upload i32 tensor");
    tensor
}

fn deterministic_f32(len: usize, mul: usize, add: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let centered = ((i.wrapping_mul(mul).wrapping_add(add)) % 257) as i32 - 128;
            centered as f32 * scale
        })
        .collect()
}

fn n_per_batch(case: &Case) -> Vec<i32> {
    (0..case.batch)
        .map(|b| case.n_iter.saturating_sub((case.batch - 1 - b).div_ceil(4)) as i32)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn launch(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k: &GpuTensor,
    weights: &GpuTensor,
    n_valid: &GpuTensor,
    scores: &GpuTensor,
    case: &Case,
    candidate: bool,
) {
    if candidate {
        gpu.indexer_relu_score_wmma_batched_klds_gfx1151(
            q,
            k,
            weights,
            n_valid,
            scores,
            H as i32,
            D as i32,
            case.n_stride as i32,
            case.batch as i32,
        )
        .expect("launch cooperative K candidate");
    } else {
        gpu.indexer_relu_score_wmma_batched_f32(
            q,
            k,
            weights,
            n_valid,
            scores,
            H as i32,
            D as i32,
            case.n_stride as i32,
            case.batch as i32,
        )
        .expect("launch portable reference");
    }
}

#[allow(clippy::too_many_arguments)]
fn time_arm(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k: &GpuTensor,
    weights: &GpuTensor,
    n_valid: &GpuTensor,
    scores: &GpuTensor,
    case: &Case,
    candidate: bool,
) -> f64 {
    let iterations = if case.batch == 4 {
        500
    } else if case.n_stride <= 8192 {
        3
    } else {
        2
    };
    launch(gpu, q, k, weights, n_valid, scores, case, candidate);
    gpu.hip.device_synchronize().expect("sync warmup");
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        launch(gpu, q, k, weights, n_valid, scores, case, candidate);
    }
    gpu.hip.device_synchronize().expect("sync timing");
    start.elapsed().as_secs_f64() * 1e3 / iterations as f64
}

fn first_raw_diff(reference: &[f32], candidate: &[f32]) -> Option<(usize, u32, u32)> {
    reference
        .iter()
        .zip(candidate)
        .enumerate()
        .find_map(|(slot, (reference, candidate))| {
            let reference_bits = reference.to_bits();
            let candidate_bits = candidate.to_bits();
            (reference_bits != candidate_bits).then_some((slot, reference_bits, candidate_bits))
        })
}

fn check_scores(gpu: &mut Gpu) {
    const K: usize = 512;
    let case = Case {
        name: "ranked",
        batch: 4,
        n_iter: 1024,
        n_stride: 1041,
    };
    // Integer Q and K survive F16 conversion. Wider weights separate the top 512.
    let mut seed = 42u32;
    let mut inputs = |len, bits: u32| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> (32 - bits)) as f32 - (1u32 << (bits - 1)) as f32
            })
            .collect::<Vec<_>>()
    };
    let q = inputs(case.batch * H * D, 4);
    let keys = inputs(case.n_stride * D, 4);
    let weights = inputs(case.batch * H, 12);
    let counts = n_per_batch(&case);
    let mut expected = vec![-1e30f32; case.batch * case.n_stride];
    let mut ranks = Vec::new();
    for (b, row) in expected.chunks_mut(case.n_stride).enumerate() {
        for (n, score) in row.iter_mut().take(counts[b] as usize).enumerate() {
            *score = (b * H..(b + 1) * H)
                .map(|h| {
                    let dot: f32 = (0..D).map(|d| q[h * D + d] * keys[n * D + d]).sum();
                    dot.max(0.0) * weights[h]
                })
                .sum();
        }
        let mut ids: Vec<_> = (0..counts[b]).collect();
        ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        // WMMA can round even integer products. No accepted error can change a rank.
        for pair in ids[..=K].windows(2) {
            assert!(row[pair[0] as usize] - row[pair[1] as usize] > 4.0);
        }
        ranks.extend_from_slice(&ids[..K]);
    }
    let q = gpu.upload_f32(&q, &[case.batch, H, D]).unwrap();
    let keys = gpu.upload_f32(&keys, &[case.n_stride, D]).unwrap();
    let weights = gpu.upload_f32(&weights, &[case.batch, H]).unwrap();
    let valid = upload_i32(gpu, &counts);
    let mut failed = false;
    for klds in [false, true] {
        if klds && !gpu.arch_caps.is_gfx1151() {
            continue;
        }
        let scores = gpu
            .upload_f32(
                &vec![f32::NAN; expected.len()],
                &[case.batch, case.n_stride],
            )
            .unwrap();
        let out = upload_i32(gpu, &vec![-1; ranks.len()]);
        launch(gpu, &q, &keys, &weights, &valid, &scores, &case, klds);
        let stride = case.n_stride as i32;
        let batch = case.batch as i32;
        if klds {
            gpu.indexer_top_k_batched_bounded_gfx1151(
                &scores,
                &out,
                1,
                stride,
                case.n_iter as i32,
                K as i32,
                K as i32,
                batch,
            )
            .unwrap();
        } else {
            gpu.indexer_top_k_batched_buf(&scores, &out, &valid, 1, stride, K as i32, batch)
                .unwrap();
        }
        gpu.hip.device_synchronize().unwrap();
        let actual = gpu.download_f32(&scores).unwrap();
        let mut bytes = vec![0; ranks.len() * 4];
        gpu.hip.memcpy_dtoh(&mut bytes, &out.buf).unwrap();
        let wrong_scores = actual
            .iter()
            .zip(&expected)
            .filter(|&(&a, &b)| !a.is_finite() || (a - b).abs() > 2.0)
            .count();
        let wrong_ranks = bytes
            .chunks_exact(4)
            .zip(&ranks)
            .filter(|(a, b)| *a != b.to_ne_bytes())
            .count();
        let peak = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "CPU klds={klds} peak={peak} wrong_scores={wrong_scores} wrong_ranks={wrong_ranks}"
        );
        failed |= wrong_scores != 0 || wrong_ranks != 0;
    }
    assert!(!failed);
}

fn main() {
    let mut gpu = Gpu::init().expect("GPU init");
    assert!(gpu.arch_caps.has_wmma_w32(), "requires RDNA3 WMMA");
    if !gpu.arch_caps.is_gfx1151() {
        return check_scores(&mut gpu);
    }
    eprintln!("detected_arch={} arch_gate=PASS", gpu.arch);

    let cases = [
        Case {
            name: "verify_live1024_b4",
            batch: 4,
            n_iter: 1024,
            n_stride: 2048,
        },
        Case {
            name: "capacity2048_live512_b1024",
            batch: 1024,
            n_iter: 512,
            n_stride: 2048,
        },
        Case {
            name: "ctx21k_capacity8192_live5338_b1024",
            batch: 1024,
            n_iter: 5338,
            n_stride: 8192,
        },
        Case {
            name: "ctx85k_capacity32768_live21423_b1024",
            batch: 1024,
            n_iter: 21423,
            n_stride: 32768,
        },
    ];

    let mut failed = false;
    for case in &cases {
        let q_host = deterministic_f32(case.batch * H * D, 17, 3, 1.0 / 512.0);
        let k_host = deterministic_f32(case.n_stride * D, 29, 11, 1.0 / 512.0);
        let weights_host = deterministic_f32(case.batch * H, 13, 7, 1.0 / 128.0);
        let n_valid_host = n_per_batch(case);
        let poison = f32::from_bits(POISON_BITS);
        let score_slots = case.batch * case.n_stride;

        let q = gpu
            .upload_f32(&q_host, &[case.batch, H, D])
            .expect("upload q");
        let k = gpu
            .upload_f32(&k_host, &[case.n_stride, D])
            .expect("upload k");
        let weights = gpu
            .upload_f32(&weights_host, &[case.batch, H])
            .expect("upload weights");
        let n_valid = upload_i32(&mut gpu, &n_valid_host);
        let reference = gpu
            .upload_f32(&vec![poison; score_slots], &[case.batch, case.n_stride])
            .expect("upload reference scores");
        let candidate = gpu
            .upload_f32(&vec![poison; score_slots], &[case.batch, case.n_stride])
            .expect("upload candidate scores");

        launch(
            &mut gpu, &q, &k, &weights, &n_valid, &reference, case, false,
        );
        launch(&mut gpu, &q, &k, &weights, &n_valid, &candidate, case, true);
        gpu.hip.device_synchronize().expect("sync parity");

        let reference_host = gpu.download_f32(&reference).expect("download reference");
        let candidate_host = gpu.download_f32(&candidate).expect("download candidate");
        let raw_diff = first_raw_diff(&reference_host, &candidate_host);

        // ABBA order keeps either arm from owning the same thermal/order slot.
        let reference_a = time_arm(
            &mut gpu, &q, &k, &weights, &n_valid, &reference, case, false,
        );
        let candidate_a = time_arm(&mut gpu, &q, &k, &weights, &n_valid, &candidate, case, true);
        let candidate_b = time_arm(&mut gpu, &q, &k, &weights, &n_valid, &candidate, case, true);
        let reference_b = time_arm(
            &mut gpu, &q, &k, &weights, &n_valid, &reference, case, false,
        );
        let reference_ms = (reference_a + reference_b) * 0.5;
        let candidate_ms = (candidate_a + candidate_b) * 0.5;
        let pass = raw_diff.is_none();
        failed |= !pass;
        eprintln!(
            "CASE name={} batch={} n_iter={} n_stride={} raw_bits_equal={} \
             reference_ms={:.6} candidate_ms={:.6} speedup={:.3}x verdict={}",
            case.name,
            case.batch,
            case.n_iter,
            case.n_stride,
            pass,
            reference_ms,
            candidate_ms,
            reference_ms / candidate_ms,
            if pass { "PASS" } else { "FAIL" },
        );
        if let Some((slot, reference_bits, candidate_bits)) = raw_diff {
            let row = slot / case.n_stride;
            let column = slot % case.n_stride;
            eprintln!(
                "  RAW_DIFF slot={slot} row={row} column={column} row_mod16={} \
                 reference=0x{reference_bits:08x} candidate=0x{candidate_bits:08x}",
                row % 16,
            );
        }
    }

    check_scores(&mut gpu);
    if failed {
        eprintln!("OVERALL=FAIL");
        std::process::exit(1);
    }
    eprintln!("OVERALL=PASS");
}
