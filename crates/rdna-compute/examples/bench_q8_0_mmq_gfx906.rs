// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1727 microbench: the gfx906 wave64 dp4a Q8_0 MMQ head kernel
//! (`gemm_q8_0_mmq_gfx906_batched`) against the incumbent routes at the
//! exact Muse Glimmer 1.5 lm_head shape (M=202048, K=6656, real .mq4r
//! weight bytes), B=1..16 — the decode / DFlash-2 verify head calls.
//!
//! Arms:
//!   scalar      gpu.gemm_q8_0_batched            (pre-HIPF-1678 route)
//!   wide_exact  gpu.gemm_q8_0_batched_wide_exact  (HIPF-1678 head arm)
//!   perrow      B launches of gpu.gemv_q8_0       (the AR singleton head)
//!   mmq_direct  gpu.gemm_q8_0_mmq_gfx906_batched  (HIPF-1727 kernel,
//!               incl. its Q8_1 activation pre-quantize)
//!   mmq_route   gpu.gemm_q8_0_batched_f32_chunked (end-to-end: proves
//!               the HIPF-1727 gate fires and pays the same cost)
//!
//! Measurement discipline (from the HIPF-1678 kit): >= 16 warmup launches
//! per arm, device-sync around a batch of launches, 3 samples interleaved
//! arm-by-arm, report MIN and MEDIAN per-launch us, achieved GB/s =
//! weight bytes streamed / us against the MI50 roofline (728 GB/s saxpy).
//! The kernel symbol that fired is printed per arm via
//! rdna_compute::profile::{start,stop}.
//!
//! Run (on halo, inside `halo-gpu-run --device mi50`):
//!   cargo build --release -p rdna-compute --example bench_q8_0_mmq_gfx906
//!   ./target/release/examples/bench_q8_0_mmq_gfx906 \
//!     ~/mesh-validation/HIPF-1623/artifacts/muse-glimmer-1.5-30b.mq4r

use rdna_compute::{DType, Gpu};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

const ROOFLINE_GBS: f64 = 728.0; // MI50 HBM2, measured with saxpy (HIPF-1678)
const WARMUP: usize = 16;
const LAUNCHES: usize = 24;
const SAMPLES: usize = 3;
const BS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16];

const MODEL_DEFAULT: &str =
    "/home/bjoern/mesh-validation/HIPF-1623/artifacts/muse-glimmer-1.5-30b.mq4r";

struct HfqTensor {
    name: String,
    qt: u8,
    shape: Vec<u32>,
    data_off: usize,
    data_len: usize,
}

fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn u64le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Minimal HFQ index parse mirroring HfqFile::open_at_offset (hfq.rs:445+).
fn parse_hfq_index(path: &std::path::Path) -> (String, Vec<HfqTensor>) {
    let canon = std::fs::canonicalize(path)
        .unwrap_or_else(|e| panic!("canonicalize {}: {e}", path.display()));
    let mut f = File::open(&canon).expect("open hfq");
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr).expect("read hfq header");
    assert_eq!(&hdr[0..4], b"HFQM", "not an HFQ container");
    let n_tensors = u32le(&hdr[12..16]) as usize;
    let metadata_offset = u64le(&hdr[16..24]) as usize;
    let data_offset = u64le(&hdr[24..32]) as usize;
    assert!(metadata_offset <= data_offset, "bad meta/data offsets");
    let region_len = data_offset - metadata_offset;
    let mut region = vec![0u8; region_len];
    f.seek(SeekFrom::Start(metadata_offset as u64)).unwrap();
    f.read_exact(&mut region).expect("read hfq meta+index");
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut json_end = 0usize;
    for (i, &b) in region.iter().enumerate() {
        if esc {
            esc = false;
            continue;
        }
        if b == b'\\' && in_str {
            esc = true;
            continue;
        }
        if b == b'"' {
            in_str = !in_str;
            continue;
        }
        if !in_str {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    json_end = i + 1;
                    break;
                }
            }
        }
    }
    assert!(json_end > 0, "metadata JSON not brace-terminated");
    let mut pos = json_end;
    let idx_n = u32le(&region[pos..pos + 4]) as usize;
    assert_eq!(idx_n, n_tensors, "index count != header count");
    pos += 4;
    let mut tensors = Vec::with_capacity(n_tensors);
    let mut cum = data_offset;
    for _ in 0..n_tensors {
        let nl = u16::from_le_bytes([region[pos], region[pos + 1]]) as usize;
        pos += 2;
        let name = String::from_utf8_lossy(&region[pos..pos + nl]).to_string();
        pos += nl;
        let qt = region[pos];
        pos += 1;
        let nd = region[pos] as usize;
        pos += 1;
        let mut shape = Vec::with_capacity(nd);
        for _ in 0..nd {
            shape.push(u32le(&region[pos..pos + 4]));
            pos += 4;
        }
        pos += 4; // group_size
        let data_len = u64le(&region[pos..pos + 8]) as usize;
        pos += 8;
        tensors.push(HfqTensor {
            name,
            qt,
            shape,
            data_off: cum,
            data_len,
        });
        cum += data_len;
    }
    (canon.display().to_string(), tensors)
}

fn find_tensor<'a>(tensors: &'a [HfqTensor], suffix: &str) -> &'a HfqTensor {
    tensors
        .iter()
        .find(|t| t.name.ends_with(suffix))
        .unwrap_or_else(|| panic!("tensor not found: *{suffix}"))
}

fn read_tensor_bytes(path: &str, t: &HfqTensor) -> Vec<u8> {
    let mut f = File::open(path).expect("reopen hfq for payload");
    f.seek(SeekFrom::Start(t.data_off as u64)).unwrap();
    let mut buf = vec![0u8; t.data_len];
    f.read_exact(&mut buf).expect("read tensor payload");
    buf
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn random_x(nk: usize, seed: u64) -> Vec<f32> {
    let mut st = seed | 1;
    (0..nk)
        .map(|_| {
            let r = (xorshift64(&mut st) >> 11) as f64 / (u64::MAX >> 11) as f64;
            (r as f32 * 2.0 - 1.0).clamp(-1.0, 1.0)
        })
        .collect()
}

fn sync(gpu: &Gpu) {
    gpu.hip.device_synchronize().unwrap();
}

/// Time `LAUNCHES` launches of `launch`; returns per-launch us.
fn time_batch(gpu: &mut Gpu, launch: &mut dyn FnMut(&mut Gpu)) -> f64 {
    sync(gpu);
    let t0 = std::time::Instant::now();
    for _ in 0..LAUNCHES {
        launch(gpu);
    }
    sync(gpu);
    t0.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64
}

/// One profiled launch -> the kernel symbol that actually fired.
fn profile_symbol(gpu: &mut Gpu, launch: &mut dyn FnMut(&mut Gpu)) -> String {
    rdna_compute::profile::start();
    launch(gpu);
    let entries = rdna_compute::profile::stop().unwrap_or_default();
    sync(gpu);
    entries
        .last()
        .map(|e| e.kernel.to_string())
        .unwrap_or_else(|| "(no profile entry)".to_string())
}

fn main() {
    let model_arg = std::env::args().nth(1);
    let model_path = model_arg.as_deref().unwrap_or(MODEL_DEFAULT);
    let (canon, tensors) = parse_hfq_index(std::path::Path::new(model_path));
    println!("model: {canon}");
    println!("tensors in index: {}", tensors.len());

    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch: {}", gpu.arch_caps.arch());
    assert!(
        gpu.arch_caps.is_gfx906(),
        "this bench targets gfx906 (MI50), got {}",
        gpu.arch_caps.arch()
    );

    // ---- head weight (Q8_0 lm_head) -------------------------------------
    let head_t = find_tensor(&tensors, "lm_head.weight");
    println!(
        "lm_head: qt={} shape={:?} data_len={}",
        head_t.qt, head_t.shape, head_t.data_len
    );
    let head_bytes = read_tensor_bytes(&canon, head_t);
    let head_m = head_t.shape[0] as usize;
    let head_k = if head_t.shape.len() > 1 {
        head_t.shape[1] as usize
    } else {
        0
    };
    let head = gpu
        .upload_raw(&head_bytes, &[head_bytes.len()])
        .expect("upload w");
    println!("head: M={head_m} K={head_k} bytes={}", head_bytes.len());
    println!("roofline: {ROOFLINE_GBS} GB/s (saxpy, HIPF-1678)");

    // ---- head arms ---------------------------------------------------------
    println!(
        "\n=== HEAD (M={head_m} K={head_k} w_bytes={}) ===",
        head_bytes.len()
    );
    println!(
        "{:>4} {:>11} {:>10} {:>10} {:>8}  {}",
        "B", "arm", "min_us", "med_us", "GB/s", "kernel symbol"
    );
    for &b in BS.iter() {
        let x_vec = random_x(b * head_k, 0x1727 + b as u64);
        let x = gpu.upload_f32(&x_vec, &[b, head_k]).expect("upload x");
        let y = gpu.zeros(&[b * head_m], DType::F32).expect("alloc y");
        let wb = head_bytes.len();

        let mut arms: Vec<(&str, Box<dyn FnMut(&mut Gpu)>, usize)> = vec![
            (
                "scalar",
                Box::new(|g: &mut Gpu| {
                    g.gemm_q8_0_batched(&head, &x, &y, head_m, head_k, b)
                        .unwrap();
                }),
                wb,
            ),
            (
                "wide_exact",
                Box::new(|g: &mut Gpu| {
                    g.gemm_q8_0_batched_wide_exact(&head, &x, &y, head_m, head_k, b)
                        .unwrap();
                }),
                wb * (b.div_ceil(8)),
            ),
            (
                "perrow",
                Box::new(|g: &mut Gpu| {
                    for r in 0..b {
                        let xr = x.sub_offset(r * head_k, head_k);
                        let yr = y.sub_offset(r * head_m, head_m);
                        g.gemv_q8_0(&head, &xr, &yr, head_m, head_k).unwrap();
                    }
                }),
                wb * b,
            ),
            (
                "mmq_direct",
                Box::new(|g: &mut Gpu| {
                    g.gemm_q8_0_mmq_gfx906_batched(&head, &x, &y, head_m, head_k, b)
                        .unwrap();
                }),
                wb,
            ),
            (
                "mmq_route",
                Box::new(|g: &mut Gpu| {
                    g.gemm_q8_0_batched_f32_chunked(&head, &x, &y, head_m, head_k, b)
                        .unwrap();
                }),
                wb,
            ),
        ];
        // warmup + symbol, then interleaved samples arm-by-arm
        for (label, launch, streamed) in arms.iter_mut() {
            for _ in 0..WARMUP {
                launch(&mut gpu);
            }
            let sym = profile_symbol(&mut gpu, launch);
            let mut samples = Vec::new();
            for _ in 0..SAMPLES {
                samples.push(time_batch(&mut gpu, launch));
            }
            let min_us = samples.iter().cloned().fold(f64::INFINITY, f64::min);
            let med_us = median(samples);
            println!(
                "{:>4} {:>11} {:>10.1} {:>10.1} {:>8.1}  {}",
                b,
                label,
                min_us,
                med_us,
                *streamed as f64 / med_us / 1e3,
                sym
            );
        }
    }
    println!("\ndone.");
}
