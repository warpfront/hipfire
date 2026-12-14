// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

use rdna_compute::{DType, Gpu};

#[test]
#[ignore = "requires gfx11 or gfx12 WMMA"]
fn q8_prefill_switches_head_dim_on_one_gpu() {
    let mut gpu = Gpu::init().unwrap();
    let pos = gpu.upload_raw(&[0, 0, 0, 0, 1, 0, 0, 0], &[2]).unwrap();
    for (hd, heads) in [(128, 1), (256, 1), (256, 2), (256, 4), (256, 6), (128, 2)] {
        // Zero Q makes the causal result the prefix mean of V (1, then 2).
        let mut kv = vec![0u8; 2 * (hd / 32) * 34];
        for (i, block) in kv.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
            block[2..].fill(if i < hd / 32 { 1 } else { 3 });
        }
        let cache = gpu.upload_raw(&kv, &[kv.len()]).unwrap();
        let row = heads * hd;
        let q = gpu.zeros(&[2 * row], DType::F32).unwrap();
        let out = gpu.zeros(&[2 * row], DType::F32).unwrap();
        gpu.attention_q8_0_flash_prefill_wmma(&q, &cache, &cache, &out, &pos, heads, 1, hd, 2, 2)
            .unwrap();
        for (r, values) in gpu
            .download_f32(&out)
            .unwrap()
            .chunks_exact(row)
            .enumerate()
        {
            assert!(
                values.iter().all(|&x| x == (r + 1) as f32),
                "hd={hd} GQA={heads} row={r}"
            );
        }
        for tensor in [q, cache, out] {
            gpu.free_tensor(tensor).unwrap();
        }
    }
}
