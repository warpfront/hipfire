// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! `Gpu::deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed_rows` (the HIPF-1297
//! batched-rows MoE gate/up GEMV) oracle: every output word of an N-row call
//! must be BIT-IDENTICAL (`f32::to_bits`) to the singleton
//! `Gpu::deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed` launched alone on
//! that activation row with that row's top-k slice.
//!
//! The point of the shapes: the kernel's tail loop runs when the groups per
//! row (K / 256) leave a remainder mod 4 (tail = groups & 3). The only
//! fixture that runs this kernel end to end, `maple-preview.mq2lloydu`, has
//! K = 2048 (8 groups, tail 0), so the tail never executes there (HIPF-2156
//! N3). The shapes below cover tail 1, 2 and 3 (K = 1280, 1536, 1792) plus
//! the fixture's tail-0 shape (K = 2048) as a control, at m = 128
//! (MI = 64), k_top = 4, n_exp = 8, rows N in {2, 3, 8}.
//!
//! Weights are synthetic MQ2-G256-Lloyd: per 256-weight group 72 bytes —
//! [0..8) 4 fp16 codebook entries (sorted ascending, exactly-representable
//! values so the f16->f32 widening is exact) and [8..72) 64 bytes of packed
//! 2-bit indices (index j of a group at byte 8 + j/4, bits (j%4)*2). One
//! top-k slot per row names an out-of-range expert id to exercise the
//! zero-fill path, which the singleton shares. Activations are the natural
//! basis (MQ2G256LloydU experts take no FWHT rotate). Outputs start as a NaN
//! sentinel with a guard region past the end, so an unwritten, misplaced or
//! overrun word fails.
//!
//! `#[ignore]`d: needs a HIP GPU. Run explicitly:
//!
//!   cargo test -p rdna-compute --release --test gemv_mq2g256_lloyd_moe_gate_up_rows -- --ignored --nocapture

use rdna_compute::{DType, Gpu, GpuTensor};

const SENTINEL: u32 = 0x7fc0_dead;

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 24
}

/// One exactly-representable fp16 value as (f16 bits, f32 value): random sign,
/// exponent 2^-3..=2^3, random mantissa. No f32->f16 rounding is involved, so
/// the kernel's `__half2float` widening is exact.
fn codebook_entry(seed: &mut u64) -> (u16, f32) {
    let sign = (next(seed) & 1) as u16;
    let exp = 12 + (next(seed) % 7) as u16; // 2^-3 ..= 2^3
    let mant = (next(seed) & 0x3ff) as u16;
    let bits = (sign << 15) | (exp << 10) | mant;
    let f32_bits =
        ((sign as u32) << 31) | (((exp as u32) - 15 + 127) << 23) | ((mant as u32) << 13);
    (bits, f32::from_bits(f32_bits))
}

/// Synthetic MQ2-G256-Lloyd weight for one expert: `m` rows of
/// `(k / 256)` 72-byte groups.
fn mq2_lloyd_weight(seed: &mut u64, m: usize, k: usize) -> Vec<u8> {
    let groups = k / 256;
    let mut w = Vec::with_capacity(m * groups * 72);
    for _ in 0..m * groups {
        let mut cb = [
            codebook_entry(seed),
            codebook_entry(seed),
            codebook_entry(seed),
            codebook_entry(seed),
        ];
        cb.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        for (bits, _) in &cb {
            w.extend_from_slice(&bits.to_le_bytes());
        }
        for _ in 0..64usize {
            let mut byte = 0u8;
            for i in 0..4 {
                byte |= ((next(seed) & 3) as u8) << (2 * i);
            }
            w.push(byte);
        }
    }
    w
}

fn activations(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let u = (next(seed) as u32 & 0xff_ffff) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            u * (1u32 << (next(seed) % 5)) as f32
        })
        .collect()
}

fn sentinel(gpu: &mut Gpu, n: usize) -> GpuTensor {
    gpu.upload_f32(&vec![f32::from_bits(SENTINEL); n], &[n])
        .expect("upload sentinel")
}

fn bits(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.download_f32(t)
        .expect("download")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// (mismatching words, max abs diff over finite pairs) of two bit vectors.
fn compare(got: &[u32], want: &[u32]) -> (usize, f32) {
    let mut bad = 0;
    let mut max_abs = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        if g != w {
            bad += 1;
        }
        let d = (f32::from_bits(g) - f32::from_bits(w)).abs();
        if d.is_finite() && d > max_abs {
            max_abs = d;
        }
    }
    (bad, max_abs)
}

#[test]
#[ignore = "needs a HIP GPU"]
fn moe_gate_up_indexed_rows_is_bit_identical_to_the_singleton_on_tail_shapes() {
    let mut gpu = Gpu::init().expect("gpu init");
    let arch = gpu.arch.clone();
    let mut seed = 0x4d51_0001u64;
    println!("arch {arch}");

    let (m, k_top, n_exp) = (128usize, 4usize, 8usize);
    let mi = m / 2;
    // (k, groups per row, tail = groups & 3)
    let shapes: [(usize, usize, usize); 4] =
        [(1280, 5, 1), (1536, 6, 2), (1792, 7, 3), (2048, 8, 0)];

    let mut failures: Vec<String> = Vec::new();
    let mut cases = 0usize;
    for (k, groups, tail) in shapes {
        assert_eq!(groups, k / 256);
        assert_eq!(tail, groups & 3);
        // One weight tensor per expert plus the [n_exp] u64 device-pointer
        // table the indexed kernels read (the maple loader's layout:
        // [2*n_exp] F32 = n_exp u64 pointers).
        let mut experts: Vec<GpuTensor> = Vec::new();
        let mut ptr_bytes: Vec<u8> = Vec::new();
        for _ in 0..n_exp {
            let w = gpu
                .upload_raw(&mq2_lloyd_weight(&mut seed, m, k), &[m * groups * 72])
                .expect("upload expert weight");
            ptr_bytes.extend_from_slice(&(w.buf.as_ptr() as u64).to_ne_bytes());
            experts.push(w);
        }
        let ptr_table = gpu
            .alloc_tensor(&[2 * n_exp], DType::F32)
            .expect("alloc ptr table");
        gpu.hip
            .memcpy_htod(&ptr_table.buf, &ptr_bytes)
            .expect("htod ptr table");
        println!("== shape m={m} k={k} (groups {groups}, tail {tail}) k_top={k_top} n_exp={n_exp}");
        for rows in [2usize, 3, 8] {
            // top-k indices, i32-in-F32; one slot per row names an
            // out-of-range expert to exercise the shared zero-fill path.
            let mut idx: Vec<f32> = Vec::with_capacity(rows * k_top);
            for r in 0..rows {
                for j in 0..k_top {
                    let id = if j == k_top - 1 && r % 2 == 1 {
                        (n_exp + 3) as u32
                    } else {
                        (next(&mut seed) % n_exp as u64) as u32
                    };
                    idx.push(f32::from_bits(id));
                }
            }
            let indices = gpu
                .upload_f32(&idx, &[rows * k_top])
                .expect("upload topk indices");
            let x = gpu
                .upload_f32(&activations(&mut seed, rows * k), &[rows * k])
                .expect("upload x");
            let slot_elems = rows * k_top * mi;
            let guard = m; // guard region past the end of each output
            let y_gate = sentinel(&mut gpu, slot_elems + guard);
            let y_up = sentinel(&mut gpu, slot_elems + guard);
            gpu.deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed_rows(
                &ptr_table, &indices, &x, &y_gate, &y_up, m, k, k_top, rows,
            )
            .unwrap_or_else(|e| panic!("m={m} k={k} rows={rows}: rows kernel: {e:?}"));
            // Reference: the singleton launched alone per activation row, on
            // that row's top-k slice, x row and output slice.
            let ref_gate = sentinel(&mut gpu, slot_elems + guard);
            let ref_up = sentinel(&mut gpu, slot_elems + guard);
            for r in 0..rows {
                gpu.deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed(
                    &ptr_table,
                    &indices.sub_offset(r * k_top, k_top),
                    &x.sub_offset(r * k, k),
                    &ref_gate.sub_offset(r * k_top * mi, k_top * mi),
                    &ref_up.sub_offset(r * k_top * mi, k_top * mi),
                    m,
                    k,
                    k_top,
                )
                .unwrap_or_else(|e| panic!("m={m} k={k} rows={rows} row {r}: singleton: {e:?}"));
            }
            let got_gate = bits(&gpu, &y_gate);
            let got_up = bits(&gpu, &y_up);
            let want_gate = bits(&gpu, &ref_gate);
            let want_up = bits(&gpu, &ref_up);
            let guard_ok = got_gate[slot_elems..].iter().all(|&v| v == SENTINEL)
                && got_up[slot_elems..].iter().all(|&v| v == SENTINEL);
            let holes = want_gate[..slot_elems]
                .iter()
                .chain(&want_up[..slot_elems])
                .filter(|&&v| v == SENTINEL)
                .count();
            let (bad_g, max_g) = compare(&got_gate[..slot_elems], &want_gate[..slot_elems]);
            let (bad_u, max_u) = compare(&got_up[..slot_elems], &want_up[..slot_elems]);
            let bad = bad_g + bad_u;
            let max_abs = max_g.max(max_u);
            let pass = bad == 0 && guard_ok && holes == 0;
            cases += 1;
            println!(
                "{} m={m} k={k} rows={rows}: mismatching words {bad}/{}, max abs diff {max_abs:e}{}{}",
                if pass { "PASS" } else { "FAIL" },
                2 * slot_elems,
                if guard_ok { "" } else { ", WROTE PAST THE END" },
                if holes == 0 { "" } else { ", singleton left holes" },
            );
            if !pass {
                failures.push(format!(
                    "m={m} k={k} rows={rows} bad={bad} guard_ok={guard_ok} holes={holes}"
                ));
            }
            for t in [indices, x, y_gate, y_up, ref_gate, ref_up] {
                let _ = gpu.free_tensor(t);
            }
        }
        let _ = gpu.free_tensor(ptr_table);
        for w in experts {
            let _ = gpu.free_tensor(w);
        }
    }
    println!("{cases} comparisons, {} failed", failures.len());
    assert!(
        failures.is_empty(),
        "moe_gate_up_indexed_rows differs from the singleton on tail shapes: {failures:?}"
    );
}
