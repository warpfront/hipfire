// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! gfx1151: the hipcc combine twin `moe_down_combine_grouped_bf16in_x8_gfx1151` (eight
//! contiguous columns per lane) leaves the residual byte-identical to the v1 builder kernel
//! `moe_down_combine_grouped_bf16in_pm_gfx1151`, and both equal the host law (`acc = +0`,
//! ascending `k`, unsigned skip of `slot >= grouped_rows`, `fma(w, bf16, acc)`, one RN add).
//! Data: +-0, wide-range finite BF16, skipped slots (`>= rows`, negative), the last grouped row.
//!
//!   cargo test -p rdna-compute --release --test moe_combine_bf16in_x8 -- --ignored

use rdna_compute::{DType, Gpu, GpuTensor};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn f(&mut self) -> f32 {
        let mag = 2f32.powi((self.next() % 17) as i32 - 8);
        let v = (self.next() % 1_000_000) as f32 / 1_000_000.0 * mag;
        match self.next() % 16 {
            0 => 0.0,
            1 => -0.0,
            2..=8 => -v,
            _ => v,
        }
    }
}

fn htod<T>(gpu: &Gpu, t: &GpuTensor, data: &[T]) {
    // SAFETY: plain-old-data host slices reinterpreted as bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
}

fn host_law(
    y: &[u16],
    perm: &[i32],
    w: &[f32],
    res: &[f32],
    dim: usize,
    k: usize,
    rows: usize,
) -> Vec<u32> {
    let mut out = res.to_vec();
    for t in 0..res.len() / dim {
        for m in 0..dim {
            let mut acc = 0.0f32;
            for s in 0..k {
                let slot = perm[t * k + s] as u32 as usize;
                if slot >= rows {
                    continue;
                }
                let v = f32::from_bits((y[slot * dim + m] as u32) << 16);
                acc = w[t * k + s].mul_add(v, acc);
            }
            out[t * dim + m] += acc;
        }
    }
    out.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "needs a gfx1151 GPU"]
fn x8_twin_equals_v1_builder_kernel_and_host_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    if gpu.arch != "gfx1151" {
        eprintln!("skip: needs gfx1151, got {}", gpu.arch);
        return;
    }
    let mut cases = 0;
    for (i, &(n, dim, k)) in [
        (1usize, 2048usize, 8usize),
        (17, 2048, 8),
        (1147, 2048, 8),
        (65, 4096, 8),
        (33, 2048, 1),
    ]
    .iter()
    .enumerate()
    {
        let rows = n * k + 3840;
        let mut rng = Rng(0x0c0b_0000 + i as u64);
        let y: Vec<u16> = (0..rows * dim)
            .map(|_| (rng.f().to_bits() >> 16) as u16)
            .collect();
        let mut perm: Vec<i32> = (0..n * k)
            .map(|_| (rng.next() as usize % rows) as i32)
            .collect();
        perm[0] = (rows - 1) as i32;
        for (j, p) in perm.iter_mut().enumerate().skip(1) {
            match j % 23 {
                3 => *p = rows as i32,
                7 => *p = -1,
                11 => *p = i32::MIN,
                13 => *p = i32::MAX,
                _ => {}
            }
        }
        let w: Vec<f32> = (0..n * k).map(|_| rng.f()).collect();
        let res: Vec<f32> = (0..n * dim).map(|_| rng.f()).collect();
        let want = host_law(&y, &perm, &w, &res, dim, k, rows);

        let ty = gpu.alloc_tensor(&[rows, dim], DType::BF16).expect("y");
        let tp = gpu.alloc_tensor(&[n * k], DType::F32).expect("perm");
        let tw = gpu.alloc_tensor(&[n * k], DType::F32).expect("w");
        htod(&gpu, &ty, &y);
        htod(&gpu, &tp, &perm);
        htod(&gpu, &tw, &w);
        let mut got = Vec::new();
        for x8 in [false, true] {
            let tr = gpu.upload_f32(&res, &[n * dim]).expect("res");
            if x8 {
                assert!(gpu.moe_combine_x8_gfx1151_ok(&ty, &tr, dim, k, n, rows));
                gpu.moe_down_combine_grouped_bf16in_x8_gfx1151(&ty, &tp, &tw, &tr, dim, k, n, rows)
            } else {
                gpu.moe_down_combine_grouped_bf16in_pm(&ty, &tp, &tw, &tr, dim, k, n, rows)
            }
            .expect("launch");
            got.push(gpu.download_f32(&tr).expect("download"));
            gpu.free_tensor(tr).expect("free");
        }
        for (name, out) in ["v1", "x8"].iter().zip(&got) {
            for (j, (g, w)) in out.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), *w, "{name} vs host ({n},{dim},{k}) word {j}");
            }
        }
        assert_ne!(
            got[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            res.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "the combine changed nothing"
        );
        for t in [ty, tp, tw] {
            gpu.free_tensor(t).expect("free");
        }
        cases += 1;
    }
    eprintln!("x8 combine: {cases} cases byte-identical to v1 and the host law");
}
