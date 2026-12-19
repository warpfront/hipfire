// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! gfx1151, Qwen4-35B shared expert (gate / up 512 x 2048, down 2048 x 512): the BF16-weight F16
//! WMMA route (`Gpu::gemm_bf16_xf16_f16_wmma`) with its gfx1151 fill tiles (64 x 64, 128 x 128)
//! equals the tile it used before (128 x 128 at M 512, the auto 256 x 256 at M 2048) bit for bit,
//! at row counts around the tile edges and with non-finite X, and writes nothing past `rows * m`.
//!
//!   cargo test -p rdna-compute --release --test qwen4_shared_tiles_35b -- --ignored

use rdna_compute::gemm::LdsTile;
use rdna_compute::{DType, Gpu, GpuTensor};

const NAN_BITS: u32 = 0x7fc0_dead;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn gauss(&mut self) -> f32 {
        let r = self.next();
        (0..4)
            .map(|i| ((r >> (16 * i)) & 0xffff) as f32 / 32768.0 - 1.0)
            .sum::<f32>()
            * 0.866
    }
}

fn u16_tensor(gpu: &mut Gpu, v: &[u16], dtype: DType) -> GpuTensor {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut t = gpu.upload_raw(&bytes, &[v.len()]).expect("upload");
    t.dtype = dtype;
    t.shape = vec![v.len()];
    t
}

#[test]
#[ignore = "needs a gfx1151 GPU"]
fn shared_expert_fill_tiles_equal_the_old_tiles() {
    let mut gpu = Gpu::init().expect("gpu init");
    if gpu.arch != "gfx1151" {
        eprintln!("skip: needs gfx1151, got {}", gpu.arch);
        return;
    }
    let old_512 = LdsTile::new(128, 128, 32, 64, 64, false).pipelined();
    let old_2048 = LdsTile::new(256, 256, 64, 64, 64, false).pipelined();
    for (i, &(m, k, old)) in [(512usize, 2048usize, old_512), (2048, 512, old_2048)]
        .iter()
        .enumerate()
    {
        let mut rng = Rng(0x35b5_0000 + i as u64);
        // BF16 weights in F16 normal range: the host F16 copy is exact, as is the device shadow.
        let w_bf16: Vec<u16> = (0..m * k)
            .map(|_| ((rng.gauss() * 0.05).to_bits() >> 16) as u16)
            .collect();
        let w_f16: Vec<u16> = w_bf16
            .iter()
            .map(|&b| half::f16::from_f32(f32::from_bits((b as u32) << 16)).to_bits())
            .collect();
        let wb = u16_tensor(&mut gpu, &w_bf16, DType::BF16);
        let wf = u16_tensor(&mut gpu, &w_f16, DType::F16);
        for rows in [1usize, 63, 64, 65, 255, 256, 1147, 2049] {
            let mut x: Vec<u16> = (0..rows * k)
                .map(|_| half::f16::from_f32(rng.gauss()).to_bits())
                .collect();
            for r in (0..rows).filter(|r| r % 37 == 5) {
                x[r * k + r % k] = [0x7e00u16, 0x7c00, 0xfc00, 0x0001][r % 4];
            }
            let xt = u16_tensor(&mut gpu, &x, DType::F16);
            let n = rows * m;
            let fill = vec![f32::from_bits(NAN_BITS); n + 4096];
            let y_old = gpu.upload_f32(&fill, &[n + 4096]).expect("y old");
            let y_new = gpu.upload_f32(&fill, &[n + 4096]).expect("y new");
            gpu.gemm_f16_x_f16_wmma_lds_tiled_ld(&wf, &xt, &y_old, None, m, k, rows, old, k, k)
                .unwrap_or_else(|e| panic!("old tile ({m},{k},{rows}): {e:?}"));
            gpu.gemm_bf16_xf16_f16_wmma(&wb, &xt, &y_new, m, k, rows)
                .unwrap_or_else(|e| panic!("route ({m},{k},{rows}): {e:?}"));
            let a = gpu.download_f32(&y_old).expect("download old");
            let b = gpu.download_f32(&y_new).expect("download new");
            assert!(
                b[n..].iter().all(|v| v.to_bits() == NAN_BITS),
                "({m},{k},{rows}): route wrote past rows * m"
            );
            if let Some(j) = (0..n).find(|&j| a[j].to_bits() != b[j].to_bits()) {
                panic!(
                    "({m},{k},{rows}): row {} col {} old {:#010x} new {:#010x}",
                    j / m,
                    j % m,
                    a[j].to_bits(),
                    b[j].to_bits()
                );
            }
            eprintln!("({m},{k},{rows}): route == old tile");
            for t in [xt, y_old, y_new] {
                gpu.free_tensor(t).expect("free");
            }
        }
    }
}
