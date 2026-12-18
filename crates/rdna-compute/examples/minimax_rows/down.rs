// SPDX-License-Identifier: Apache-2.0
use half::f16;
use rdna_compute::Gpu;

const M: usize = 3072;
const K: usize = 1536;
const TOP: usize = 8;

pub fn check(g: &mut Gpu) {
    for bits in [2, 3] {
        let mut seed = 43u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let levels = 1 << bits;
        let group = levels * 2 + 32 * bits;
        let mut blob = vec![0u8; M * (K / 256) * group];
        let mut experts = Vec::new();
        let mut addresses = Vec::new();
        for _ in 0..4 * TOP {
            for block in blob.chunks_exact_mut(group) {
                let (table, codes) = block.split_at_mut(2 * levels);
                for level in table.chunks_exact_mut(2) {
                    let v = f16::from_f32(next() as i32 as f32 * 2e-12);
                    level.copy_from_slice(&v.to_le_bytes());
                }
                for c in codes {
                    *c = (next() >> 24) as u8;
                }
            }
            let w = g.upload_raw(&blob, &[blob.len()]).unwrap();
            addresses.extend_from_slice(&(w.buf.as_ptr() as u64).to_ne_bytes());
            experts.push(w);
        }
        let p = g.upload_raw(&addresses, &[addresses.len()]).unwrap();
        let ids: Vec<_> = (0..4 * TOP)
            .map(|j| f32::from_bits(((j * 13) % 32) as u32))
            .collect();
        let ids = g.upload_f32(&ids, &[ids.len()]).unwrap();
        let mut data = |n| {
            (0..n)
                .map(|_| next() as i32 as f32 * 4e-10)
                .collect::<Vec<_>>()
        };
        let weights = g.upload_f32(&data(4 * TOP), &[4 * TOP]).unwrap();
        let rot = g.upload_f32(&data(4 * TOP * K), &[4 * TOP * K]).unwrap();
        let exact = if bits == 2 {
            Gpu::gemv_mq2g256_lloyd_down_rows_exact
        } else {
            Gpu::gemv_mq3g256_lloyd_down_rows_exact
        };
        let old = if bits == 2 {
            Gpu::deepseek4_gemv_mq2g256_lloyd_moe_down_residual_scaled_indexed_batched_k4
        } else {
            Gpu::deepseek4_gemv_mq3g256_lloyd_moe_down_residual_scaled_indexed_batched_k4
        };
        for rows in 1..=4 {
            let residual = data(rows * M);
            let mut output = || g.upload_f32(&residual, &[rows * M]).unwrap();
            let (gold, one, batch, legacy) = (output(), output(), output(), output());
            let views: Vec<_> = (0..rows)
                .map(|r| {
                    (
                        ids.sub_offset(r * TOP, TOP),
                        weights.sub_offset(r * TOP, TOP),
                        rot.sub_offset(r * TOP * K, TOP * K),
                        gold.sub_offset(r * M, M),
                    )
                })
                .collect();
            let run = |g: &mut Gpu, shared: bool| {
                if shared {
                    exact(g, &p, &ids, &weights, &rot, &batch, M, K, TOP, rows).unwrap();
                } else {
                    for (id, w, x, y) in &views {
                        if bits == 2 {
                            g.deepseek4_gemv_mq2g256_lloyd_moe_down_residual_scaled_indexed(
                                &p, id, w, x, y, M, K, TOP, false,
                            )
                            .unwrap();
                        } else {
                            g.deepseek4_gemv_mq3g256_lloyd_moe_down_residual_scaled_indexed(
                                &p, id, w, x, y, M, K, TOP,
                            )
                            .unwrap();
                        }
                    }
                }
            };
            run(g, false);
            run(g, true);
            for (r, (id, w, x, _)) in views.iter().enumerate() {
                exact(g, &p, id, w, x, &one.sub_offset(r * M, M), M, K, TOP, 1).unwrap();
            }
            old(g, &p, &ids, &weights, &rot, &legacy, M, K, TOP, rows).unwrap();
            let expected = g.download_f32(&gold).unwrap();
            assert!(expected.iter().all(|v| v.is_finite()) && expected != residual);
            let diff = |t| {
                g.download_f32(t)
                    .unwrap()
                    .iter()
                    .zip(&expected)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count()
            };
            let one_diff = diff(&one);
            let batch_diff = diff(&batch);
            println!(
                "MQ{bits} rows={rows} old_diffs={} exact_one_diffs={} exact_batch_diffs={}",
                diff(&legacy),
                one_diff,
                batch_diff
            );
            assert_eq!(one_diff, 0);
            assert_eq!(batch_diff, 0);
            let [serial, shared] = super::times(g, run);
            println!(
                "PASS MQ{bits} rows={rows} exact={} serial/shared us {:.2}/{:.2}",
                expected.len(),
                serial,
                shared
            );
            for t in [gold, one, batch, legacy] {
                g.free_tensor(t).unwrap();
            }
        }
        for t in experts.into_iter().chain([p, ids, weights, rot]) {
            g.free_tensor(t).unwrap();
        }
    }
}
