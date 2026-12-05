// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen4-35B-A3B decode / few-row verify projections of the decode copies (HC down / up, shared
//! gate+up, shared down) against the BF16 sources they replace: BF16 route, Q8_0 route and Q8G256
//! route (every output tile), one launch family per (shape, rows). Diagnostic only: run under
//! `rocprofv3 --kernel-trace`, whose per-launch device times are the figure of merit (host launch
//! time is not: the retained decode body replays these launches gap-free). Exits 2 on a failed
//! Q8G256 check.
//!
//! Every group starts with a `__amd_rocclr_fillBufferUnAligned` marker (a tiny `hipMemset`, after a
//! ~60 ms device copy burn that raises the clocks) and prints one `GROUP <id> <label> warm=<w>
//! reps=<r>` line to stdout; group `i` is the launches between marker `i` and marker `i + 1` of the
//! trace (copy-engine kernels ignored), the first `warm` calls of each being warmup. Weights rotate
//! over a ring of copies (>= 256 MiB per format) so they are not cache-resident.
//!
//! Checks (`CHECK` lines): the Q8G256 values against the Q8_0 copy of the same BF16 weight (max
//! relative difference of the row-1 outputs, which differ only in summation order) and each Q8G256
//! launch's rows against the rows == 1 launches (must be bitwise equal).
//!
//! usage: bench_q8_decode35 [rows ...]   (default 1 2 3 4 5 6 8)
use rdna_compute::{DType, Gpu, GpuTensor};

const WARM: usize = 10;
const REPS: usize = 60;
const RING_BYTES: usize = 256 << 20;

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*s >> 33) as u32) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn wrap(ptr: *mut std::ffi::c_void, bytes: usize, shape: Vec<usize>, dtype: DType) -> GpuTensor {
    GpuTensor {
        buf: unsafe { hip_bridge::DeviceBuffer::from_raw(ptr, bytes) },
        shape,
        dtype,
    }
}

/// One weight of a shape: a ring of BF16 sources and of their Q8_0 and Q8G256 decode copies.
struct Ring {
    m: usize,
    k: usize,
    bf16: Vec<GpuTensor>,
    q8: Vec<GpuTensor>,
    q8g: Vec<GpuTensor>,
}

fn make_ring(gpu: &mut Gpu, m: usize, k: usize, seed: u64) -> Ring {
    let mut s = seed;
    let host: Vec<u8> = (0..m * k)
        .flat_map(|_| bf16_bits(lcg(&mut s) * 0.05).to_le_bytes())
        .collect();
    let n_bf16 = (RING_BYTES / (m * k * 2)).clamp(2, 256);
    let mut bf16 = Vec::new();
    for _ in 0..n_bf16 {
        let b = gpu.hip.malloc(host.len()).unwrap();
        gpu.hip.memcpy_htod(&b, &host).unwrap();
        bf16.push(GpuTensor {
            buf: b,
            shape: vec![m, k],
            dtype: DType::BF16,
        });
    }
    let q8_bytes = m * (k / 32) * 34;
    let n_q8 = (RING_BYTES / q8_bytes).clamp(2, 512);
    let mut q8 = Vec::new();
    let mut q8g = Vec::new();
    for i in 0..n_q8 {
        q8.push(gpu.quantize_bf16_q8_0(&bf16[i % n_bf16], m, k).unwrap());
        q8g.push(gpu.quantize_bf16_q8g256(&bf16[i % n_bf16], m, k).unwrap());
    }
    gpu.hip.device_synchronize().unwrap();
    Ring {
        m,
        k,
        bf16,
        q8,
        q8g,
    }
}

fn download_f32(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<f32> {
    gpu.hip.device_synchronize().unwrap();
    let mut raw = vec![0u8; n * 4];
    gpu.hip.memcpy_dtoh(&mut raw, &t.buf).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let mut gpu = Gpu::init().expect("gpu init");
    eprintln!("arch {}", gpu.arch);
    let rows_list: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let rows_list = if rows_list.is_empty() {
        vec![1, 2, 3, 4, 5, 6, 8]
    } else {
        rows_list
    };
    let marker = gpu.hip.malloc(256).unwrap();
    let burn_a = gpu.hip.malloc(256 << 20).unwrap();
    let burn_b = gpu.hip.malloc(256 << 20).unwrap();
    let mut group = 0usize;
    let mut mark = |gpu: &mut Gpu, label: &str| {
        gpu.hip.device_synchronize().unwrap();
        for _ in 0..40 {
            gpu.hip.memcpy_dtod(&burn_b, &burn_a, 256 << 20).unwrap();
        }
        gpu.hip.device_synchronize().unwrap();
        gpu.hip.memset(&marker, 0, 256).unwrap();
        gpu.hip.device_synchronize().unwrap();
        println!("GROUP {group} {label} warm={WARM} reps={REPS}");
        group += 1;
    };
    let r_down = make_ring(&mut gpu, 256, 8192, 1);
    let r_up = make_ring(&mut gpu, 8192, 256, 2);
    // (no shared-expert rings: the gfx1201 copies are the HC mixers only)
    let max_rows = *rows_list.iter().max().unwrap();
    let mut s = 77u64;
    let xmax = max_rows * 8192;
    let xh: Vec<u8> = (0..xmax).flat_map(|_| lcg(&mut s).to_le_bytes()).collect();
    let xb = gpu.hip.malloc(xh.len()).unwrap();
    gpu.hip.memcpy_htod(&xb, &xh).unwrap();
    let x = wrap(xb.as_ptr(), xh.len(), vec![xmax], DType::F32);
    let ymax = max_rows * 8192 * 4;
    let ya = gpu.hip.malloc(ymax).unwrap();
    let yb = gpu.hip.malloc(ymax).unwrap();
    let yc = gpu.hip.malloc(ymax).unwrap();
    let y1 = wrap(ya.as_ptr(), ymax, vec![ymax / 4], DType::F32);
    let y2 = wrap(yb.as_ptr(), ymax, vec![ymax / 4], DType::F32);
    let y3 = wrap(yc.as_ptr(), ymax, vec![ymax / 4], DType::F32);
    let mut bad = 0usize;

    // ---- checks: Q8G256 vs Q8_0 values, rows vs rows == 1 ----
    for (label, ring, act) in [
        ("hc_down", &r_down, Some(0.25f32)),
        ("hc_up", &r_up, None),
        // (the shared expert keeps its BF16 sources on gfx1201: no shared decode copies)
    ] {
        let (m, k) = (ring.m, ring.k);
        // The Q8_0 oracle through its own singleton (K % 256 == 0 here, no activation).
        let x1 = x.sub_offset(0, k);
        let ref_y = y3.sub_offset(0, m);
        if act.is_none() {
            gpu.gemv_q8_0(&ring.q8[0], &x1, &ref_y, m, k).unwrap();
        } else {
            gpu.gemv_q8_0_k8_rows(&ring.q8[0], &x1, &ref_y, m, k, act, 1)
                .unwrap();
        }
        let yr = y1.sub_offset(0, m);
        if label == "hc_down" {
            gpu.gemv_q8g_hc_down_rows(&ring.q8g[0], &x1, &yr, m, k, act, 1)
                .unwrap();
        } else {
            gpu.gemv_q8g_rows(&ring.q8g[0], &x1, &yr, m, k, 1).unwrap();
        }
        let a = download_f32(&gpu, &yr, m);
        let b = download_f32(&gpu, &ref_y, m);
        let scale = b.iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-30);
        let diff = a
            .iter()
            .zip(&b)
            .fold(0f32, |acc, (p, q)| acc.max((p - q).abs()));
        println!(
            "CHECK {label} q8g vs q8_0 row-1: max |diff| / max |y| = {:.3e}",
            diff / scale
        );
        if diff / scale > if act.is_some() { 1e-2 } else { 2e-4 } {
            bad += 1;
        }
        // rows vs rows == 1, every tile
        for &rows in rows_list.iter().filter(|&&r| r > 1) {
            let xr = x.sub_offset(0, rows * k);
            let yrows = y2.sub_offset(0, rows * m);
            let tiles: &[usize] = if label == "hc_down" { &[1] } else { &[1, 2] };
            let mut ones = Vec::new();
            for r in 0..rows {
                let xr1 = x.sub_offset(r * k, k);
                let yo = y3.sub_offset(0, m);
                if label == "hc_down" {
                    gpu.gemv_q8g_hc_down_rows(&ring.q8g[0], &xr1, &yo, m, k, act, 1)
                        .unwrap();
                } else {
                    gpu.gemv_q8g_rows(&ring.q8g[0], &xr1, &yo, m, k, 1).unwrap();
                }
                ones.push(download_f32(&gpu, &yo, m));
            }
            for &no in tiles {
                if label == "hc_down" {
                    gpu.gemv_q8g_hc_down_rows_tile(&ring.q8g[0], &xr, &yrows, m, k, act, rows, no)
                        .unwrap();
                } else {
                    gpu.gemv_q8g_rows_tile(&ring.q8g[0], &xr, &yrows, m, k, rows, no)
                        .unwrap();
                }
                let got = download_f32(&gpu, &yrows, rows * m);
                let mut mism = 0usize;
                for r in 0..rows {
                    for i in 0..m {
                        if got[r * m + i].to_bits() != ones[r][i].to_bits() {
                            mism += 1;
                        }
                    }
                }
                if mism != 0 {
                    bad += 1;
                    println!(
                        "CHECK {label} rows={rows} tile={no}: {mism} words differ from rows == 1"
                    );
                }
            }
        }
        println!("CHECK {label} rows-vs-1 done");
    }

    for &rows in &rows_list {
        // ---- HC down (m 256, K 8192, hc_act epilogue) ----
        let (m, k) = (256usize, 8192usize);
        let xr = x.sub_offset(0, rows * k);
        let yr = y1.sub_offset(0, rows * m);
        mark(&mut gpu, &format!("hc_down bf16 rows={rows}"));
        for i in 0..WARM + REPS {
            let w = &r_down.bf16[i % r_down.bf16.len()];
            if rows == 1 {
                gpu.gemv_bf16_xf32_k4(w, &xr, &yr, m, k, Some(0.25))
                    .unwrap();
            } else {
                gpu.gemv_bf16_xf32_k4_rows(w, &xr, &yr, m, k, Some(0.25), rows)
                    .unwrap();
            }
        }
        mark(&mut gpu, &format!("hc_down q8 rows={rows}"));
        for i in 0..WARM + REPS {
            let w = &r_down.q8[i % r_down.q8.len()];
            gpu.gemv_q8_0_k8_rows(w, &xr, &yr, m, k, Some(0.25), rows)
                .unwrap();
        }
        for no in [1usize] {
            mark(&mut gpu, &format!("hc_down q8g o{no} rows={rows}"));
            for i in 0..WARM + REPS {
                let w = &r_down.q8g[i % r_down.q8g.len()];
                gpu.gemv_q8g_hc_down_rows_tile(w, &xr, &yr, m, k, Some(0.25), rows, no)
                    .unwrap();
            }
        }
        // ---- HC up (m 8192, K 256) ----
        let (m, k) = (8192usize, 256usize);
        let xr = x.sub_offset(0, rows * k);
        let yr = y1.sub_offset(0, rows * m);
        mark(&mut gpu, &format!("hc_up bf16 rows={rows}"));
        for i in 0..WARM + REPS {
            let w = &r_up.bf16[i % r_up.bf16.len()];
            if rows == 1 {
                gpu.gemv_bf16_xf32(w, &xr, &yr, m, k).unwrap();
            } else {
                let part = (w, &yr, m);
                let none = (w, &yr, 0);
                gpu.gemv_bf16_xf32_x4_rows([part, none, none, none], &xr, k, rows)
                    .unwrap();
            }
        }
        mark(&mut gpu, &format!("hc_up q8 rows={rows}"));
        for i in 0..WARM + REPS {
            let w = &r_up.q8[i % r_up.q8.len()];
            if rows == 1 {
                gpu.gemv_q8_0(w, &xr, &yr, m, k).unwrap();
            } else {
                gpu.gemv_q8_0_rows_exact(w, &xr, &yr, m, k, rows).unwrap();
            }
        }
        for no in [1usize, 2] {
            mark(&mut gpu, &format!("hc_up q8g o{no} rows={rows}"));
            for i in 0..WARM + REPS {
                let w = &r_up.q8g[i % r_up.q8g.len()];
                gpu.gemv_q8g_rows_tile(w, &xr, &yr, m, k, rows, no).unwrap();
            }
        }
    }
    mark(&mut gpu, "end");
    println!("CHECKS FAILED: {bad}");
    for r in [r_down, r_up] {
        for t in r.bf16.into_iter().chain(r.q8).chain(r.q8g) {
            gpu.free_tensor(t).ok();
        }
    }
    if bad != 0 {
        std::process::exit(2);
    }
}
