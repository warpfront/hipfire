// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen4-35B-A3B decode / few-row verify projections of the decode copies (HC down / up, shared
//! gate+up, shared down, router) against the BF16 sources they replace: BF16 route, Q8_0 route and
//! Q8G256 route (every output tile), one launch family per (shape, rows). Diagnostic only: run under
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
    let r_gu = make_ring(&mut gpu, 512, 2048, 3);
    let r_gu2 = make_ring(&mut gpu, 512, 2048, 4);
    let r_sd = make_ring(&mut gpu, 2048, 512, 5);
    let r_router = make_ring(&mut gpu, 256, 2048, 6);
    let r_sel = make_ring(&mut gpu, 1, 2048, 7);
    let max_rows = *rows_list.iter().max().unwrap();
    let mut s = 77u64;
    // One activation row of slack: the negative controls read the rows shifted by one row.
    let xmax = (max_rows + 1) * 8192;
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
        ("shared_gate", &r_gu, None),
        ("shared_down", &r_sd, None),
        ("router", &r_router, None),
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
            // Negative control: the same launch on the activation rows shifted by one row must differ
            // from the one-row launches (the comparison above can fail).
            let xs = x.sub_offset(k, rows * k);
            if label == "hc_down" {
                gpu.gemv_q8g_hc_down_rows_tile(&ring.q8g[0], &xs, &yrows, m, k, act, rows, 1)
                    .unwrap();
            } else {
                gpu.gemv_q8g_rows_tile(&ring.q8g[0], &xs, &yrows, m, k, rows, 1)
                    .unwrap();
            }
            let got = download_f32(&gpu, &yrows, rows * m);
            let caught =
                (0..rows).any(|r| (0..m).any(|i| got[r * m + i].to_bits() != ones[r][i].to_bits()));
            if !caught {
                bad += 1;
                println!(
                    "CHECK {label} rows={rows} negative control: shifted-x launch NOT detected"
                );
            }
        }
        println!("CHECK {label} rows-vs-1 done");
    }

    // ---- checks: the multi-segment launch against the plain rows launches, bitwise ----
    for &rows in &rows_list {
        let k = 2048usize;
        let xr = x.sub_offset(0, rows * k);
        let (gm, rm) = (512usize, 256usize);
        let (ga, gb, gc, gd) = (
            y1.sub_offset(0, rows * gm),
            y1.sub_offset(rows * gm, rows * gm),
            y1.sub_offset(2 * rows * gm, rows * rm),
            y1.sub_offset(2 * rows * gm + rows * rm, rows),
        );
        let (oa, ob, oc, od) = (
            y2.sub_offset(0, rows * gm),
            y2.sub_offset(rows * gm, rows * gm),
            y2.sub_offset(2 * rows * gm, rows * rm),
            y2.sub_offset(2 * rows * gm + rows * rm, rows),
        );
        // The reference is the one-row (decode) launch on every activation row; the plain rows launch of
        // all the rows is checked against it too.
        for r in 0..rows {
            let x1 = x.sub_offset(r * k, k);
            gpu.gemv_q8g_rows(&r_gu.q8g[0], &x1, &oa.sub_offset(r * gm, gm), gm, k, 1)
                .unwrap();
            gpu.gemv_q8g_rows(&r_gu2.q8g[0], &x1, &ob.sub_offset(r * gm, gm), gm, k, 1)
                .unwrap();
            gpu.gemv_q8g_rows(&r_router.q8g[0], &x1, &oc.sub_offset(r * rm, rm), rm, k, 1)
                .unwrap();
            gpu.gemv_q8g_rows(&r_sel.q8g[0], &x1, &od.sub_offset(r, 1), 1, k, 1)
                .unwrap();
        }
        let want: Vec<Vec<f32>> = [(&oa, gm), (&ob, gm), (&oc, rm), (&od, 1)]
            .iter()
            .map(|(t, m)| download_f32(&gpu, t, rows * m))
            .collect();
        let mism_of = |got: &[Vec<f32>]| -> usize {
            got.iter()
                .zip(&want)
                .map(|(g, w)| {
                    g.iter()
                        .zip(w)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count()
                })
                .sum()
        };
        gpu.gemv_q8g_rows(&r_gu.q8g[0], &xr, &ga, gm, k, rows)
            .unwrap();
        gpu.gemv_q8g_rows(&r_gu2.q8g[0], &xr, &gb, gm, k, rows)
            .unwrap();
        gpu.gemv_q8g_rows(&r_router.q8g[0], &xr, &gc, rm, k, rows)
            .unwrap();
        gpu.gemv_q8g_rows(&r_sel.q8g[0], &xr, &gd, 1, k, rows)
            .unwrap();
        let got_rows: Vec<Vec<f32>> = [(&ga, gm), (&gb, gm), (&gc, rm), (&gd, 1)]
            .iter()
            .map(|(t, m)| download_f32(&gpu, t, rows * m))
            .collect();
        let mism = mism_of(&got_rows);
        if mism != 0 {
            bad += 1;
            println!(
                "CHECK rows launches rows={rows}: {mism} words differ from the one-row launches"
            );
        }
        for no in [1usize, 2] {
            gpu.gemv_q8g_multi_tile(
                &[
                    (&r_gu.q8g[0], &ga, gm),
                    (&r_gu2.q8g[0], &gb, gm),
                    (&r_router.q8g[0], &gc, rm),
                    (&r_sel.q8g[0], &gd, 1),
                ],
                &xr,
                k,
                rows,
                no,
            )
            .unwrap();
            let got: Vec<Vec<f32>> = [(&ga, gm), (&gb, gm), (&gc, rm), (&gd, 1)]
                .iter()
                .map(|(t, m)| download_f32(&gpu, t, rows * m))
                .collect();
            let mism = mism_of(&got);
            if mism != 0 {
                bad += 1;
                println!(
                    "CHECK multi rows={rows} tile={no}: {mism} words differ from the one-row launches"
                );
            }
        }
        // The product launcher (one launch per row count, its own tile) on the same four parts.
        gpu.gemv_q8g_multi(
            &[
                (&r_gu.q8g[0], &ga, gm),
                (&r_gu2.q8g[0], &gb, gm),
                (&r_router.q8g[0], &gc, rm),
                (&r_sel.q8g[0], &gd, 1),
            ],
            &xr,
            k,
            rows,
        )
        .unwrap();
        let got: Vec<Vec<f32>> = [(&ga, gm), (&gb, gm), (&gc, rm), (&gd, 1)]
            .iter()
            .map(|(t, m)| download_f32(&gpu, t, rows * m))
            .collect();
        let mism = mism_of(&got);
        if mism != 0 {
            bad += 1;
            println!("CHECK multi rows={rows} product launcher: {mism} words differ from the one-row launches");
        }
        // Negative control: the same launch on the activation rows shifted by one row must be caught
        // by the comparison (a checker that cannot fail proves nothing).
        let xs = x.sub_offset(k, rows * k);
        gpu.gemv_q8g_multi(
            &[
                (&r_gu.q8g[0], &ga, gm),
                (&r_gu2.q8g[0], &gb, gm),
                (&r_router.q8g[0], &gc, rm),
                (&r_sel.q8g[0], &gd, 1),
            ],
            &xs,
            k,
            rows,
        )
        .unwrap();
        let got: Vec<Vec<f32>> = [(&ga, gm), (&gb, gm), (&gc, rm), (&gd, 1)]
            .iter()
            .map(|(t, m)| download_f32(&gpu, t, rows * m))
            .collect();
        if mism_of(&got) == 0 {
            bad += 1;
            println!("CHECK multi rows={rows} negative control: shifted-x launch NOT detected");
        } else {
            println!("CHECK multi rows={rows} negative control: detected");
        }
    }
    println!("CHECK multi vs rows done");
    // ---- check: the shared down's scaled-add launch against the rows launch + bf16_scaled_add ----
    {
        let (m, k) = (2048usize, 512usize);
        let x1 = x.sub_offset(0, k);
        let tmp = y2.sub_offset(0, m);
        let scalar = y3.sub_offset(0, 1);
        let mut s2 = 5u64;
        let host: Vec<u8> = (0..m)
            .flat_map(|_| (lcg(&mut s2) * 3.0).to_le_bytes())
            .collect();
        let res_a = y1.sub_offset(0, m);
        let res_b = y3.sub_offset(8, m);
        gpu.hip.memcpy_htod(&res_a.buf, &host).unwrap();
        gpu.hip.memcpy_htod(&res_b.buf, &host).unwrap();
        gpu.hip
            .memcpy_htod(&scalar.buf, &0.37f32.to_le_bytes())
            .unwrap();
        gpu.gemv_q8g_rows(&r_sd.q8g[0], &x1, &tmp, m, k, 1).unwrap();
        rdna_compute::tensor_ops::bf16_scaled_add(
            &mut gpu,
            &rdna_compute::tensor_ops::Bf16ScaledAdd {
                residual: &res_b,
                value: &tmp,
                scalar: &scalar,
                elements: m,
            },
        )
        .unwrap();
        gpu.gemv_q8g_sadd(&r_sd.q8g[0], &x1, &res_a, &scalar, m, k)
            .unwrap();
        let a = download_f32(&gpu, &res_a, m);
        let b = download_f32(&gpu, &res_b, m);
        let mism = a
            .iter()
            .zip(&b)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        println!("CHECK sadd vs rows + bf16_scaled_add: {mism} words differ");
        if mism != 0 {
            bad += 1;
        }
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
        // ---- gate side (K 2048): BF16 x4 (router + selector + gate + up) vs Q8G multi ----
        let k = 2048usize;
        let xr = x.sub_offset(0, rows * k);
        let (ra, rb, rc, rd) = (
            y1.sub_offset(0, rows * 256),
            y1.sub_offset(rows * 256, rows),
            y1.sub_offset(rows * 257, rows * 512),
            y1.sub_offset(rows * 769, rows * 512),
        );
        let sel = &r_router.bf16[0];
        mark(&mut gpu, &format!("gate_side bf16 x4 rows={rows}"));
        for i in 0..WARM + REPS {
            let (g, u) = (
                &r_gu.bf16[i % r_gu.bf16.len()],
                &r_gu2.bf16[i % r_gu2.bf16.len()],
            );
            let rt = &r_router.bf16[i % r_router.bf16.len()];
            let parts = [(rt, &ra, 256), (sel, &rb, 1), (g, &rc, 512), (u, &rd, 512)];
            if rows == 1 {
                gpu.gemv_bf16_xf32_x4(parts, &xr, k).unwrap();
            } else {
                gpu.gemv_bf16_xf32_x4_rows(parts, &xr, k, rows).unwrap();
            }
        }
        mark(
            &mut gpu,
            &format!("gate_side bf16 router+selector only rows={rows}"),
        );
        for i in 0..WARM + REPS {
            let rt = &r_router.bf16[i % r_router.bf16.len()];
            let parts = [(rt, &ra, 256), (sel, &rb, 1), (sel, &rb, 0), (sel, &rb, 0)];
            if rows == 1 {
                gpu.gemv_bf16_xf32_x4(parts, &xr, k).unwrap();
            } else {
                gpu.gemv_bf16_xf32_x4_rows(parts, &xr, k, rows).unwrap();
            }
        }
        for no in [1usize, 2] {
            mark(&mut gpu, &format!("gate_up q8g multi o{no} rows={rows}"));
            for i in 0..WARM + REPS {
                let (g, u) = (
                    &r_gu.q8g[i % r_gu.q8g.len()],
                    &r_gu2.q8g[i % r_gu2.q8g.len()],
                );
                gpu.gemv_q8g_multi_tile(&[(g, &rc, 512), (u, &rd, 512)], &xr, k, rows, no)
                    .unwrap();
            }
        }
        for no in [1usize, 2] {
            mark(
                &mut gpu,
                &format!("router+gate_up q8g multi o{no} rows={rows}"),
            );
            for i in 0..WARM + REPS {
                let (g, u) = (
                    &r_gu.q8g[i % r_gu.q8g.len()],
                    &r_gu2.q8g[i % r_gu2.q8g.len()],
                );
                let rt = &r_router.q8g[i % r_router.q8g.len()];
                gpu.gemv_q8g_multi_tile(
                    &[(rt, &ra, 256), (g, &rc, 512), (u, &rd, 512)],
                    &xr,
                    k,
                    rows,
                    no,
                )
                .unwrap();
            }
        }
        // ---- shared down (m 2048, K 512) ----
        let (m, k) = (2048usize, 512usize);
        let xr = x.sub_offset(0, rows * k);
        let yr = y2.sub_offset(0, rows * m);
        let scalar = y3.sub_offset(0, 1);
        let res = y1.sub_offset(0, rows * m);
        mark(&mut gpu, &format!("shared_down bf16 rows={rows}"));
        for i in 0..WARM + REPS {
            let w = &r_sd.bf16[i % r_sd.bf16.len()];
            if rows == 1 {
                gpu.gemv_bf16_xf32_bf16_scaled_add(w, &xr, &res, &scalar, m, k)
                    .unwrap();
            } else {
                let part = (w, &yr, m);
                let none = (w, &yr, 0);
                gpu.gemv_bf16_xf32_x4_rows([part, none, none, none], &xr, k, rows)
                    .unwrap();
            }
        }
        if rows == 1 {
            mark(&mut gpu, "shared_down q8g sadd rows=1");
            for i in 0..WARM + REPS {
                let w = &r_sd.q8g[i % r_sd.q8g.len()];
                gpu.gemv_q8g_sadd(w, &xr, &res, &scalar, m, k).unwrap();
            }
        }
        for no in [1usize, 2] {
            mark(&mut gpu, &format!("shared_down q8g rows o{no} rows={rows}"));
            for i in 0..WARM + REPS {
                let w = &r_sd.q8g[i % r_sd.q8g.len()];
                gpu.gemv_q8g_rows_tile(w, &xr, &yr, m, k, rows, no).unwrap();
            }
        }
    }
    mark(&mut gpu, "end");
    println!("CHECKS FAILED: {bad}");
    for r in [r_down, r_up, r_gu, r_gu2, r_sd, r_router, r_sel] {
        for t in r.bf16.into_iter().chain(r.q8).chain(r.q8g) {
            gpu.free_tensor(t).ok();
        }
    }
    if bad != 0 {
        std::process::exit(2);
    }
}
