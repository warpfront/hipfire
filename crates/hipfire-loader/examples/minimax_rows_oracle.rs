// SPDX-License-Identifier: Apache-2.0
//! gfx1151 MiniMax M2.7: compare independent rows with the typed singleton at every layer.
//! cargo run --release -p hipfire-loader --features lab --example minimax_rows_oracle -- MiniMax-M2.7.mq2
use hipfire_arch_minimax::forward;
use hipfire_runtime::llama::{fused_silu_mul_rotate_mq_batched_for, rotate_x_mq_batched_for};
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest, Sha256};

fn diff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn main() -> Result<(), String> {
    let mut g = Gpu::init().unwrap();
    assert!(g.arch_caps.is_gfx1151());
    let mut model = hipfire_loader::load_model(
        &std::env::args().nth(1).expect("MiniMax-M2.7.mq2"),
        512,
        None,
        None,
        None,
        None,
        1,
        Default::default(),
        &mut g,
    )?;
    let m = model.minimax_mut().unwrap();
    let (cfg, w, s) = (&m.config, &m.weights, &mut m.state);
    let (h, q, k, i, e, t) = (
        cfg.hidden_size,
        cfg.q_dim(),
        cfg.kv_dim(),
        cfg.intermediate_size,
        cfg.num_local_experts,
        cfg.num_experts_per_tok,
    );
    assert_eq!((h, q, k, i, e, t), (3072, 6144, 1024, 1536, 256, 8));
    let tokens = [1037, 2055, 3000, 410];
    let mut hidden = vec![Vec::new(); w.layers.len()];
    let mut logits = Vec::new();
    // Match the initial one-token prompt in HIPF-1282 before the four decode steps.
    forward::forward_batch(cfg, w, s, &mut g, &[1], 0)?;
    for (r, &token) in tokens.iter().enumerate() {
        forward::decode_step_capture(cfg, w, s, &mut g, token, r as u32 + 1, &mut hidden)?;
        logits.extend(g.download_f32(&s.logits).unwrap());
    }
    let mut alloc = |n| g.alloc_tensor(&[4 * n], DType::F32).unwrap();
    let [x, tmp, fq, fk, fv, a, o, rot, scores, ids, weights, gate, up, act, head] = [
        h,
        h,
        q,
        k,
        k,
        q,
        h,
        h,
        e,
        t,
        t,
        t * i,
        t * i,
        t * i,
        w.lm_head.m,
    ]
    .map(&mut alloc);
    let ref_q = alloc(q);
    let ref_k = alloc(k);
    let stride = k / 32 * 34;
    let cap = 512;
    let kc = alloc(cap * stride / 4);
    let vc = alloc(cap * stride / 4);
    let lanes = [3u32, 0, 2, 1];
    let map = g.upload_f32(&lanes.map(f32::from_bits), &[4]).unwrap();
    let pos = g
        .upload_f32(&[1, 2, 3, 4].map(f32::from_bits), &[4])
        .unwrap();
    for b in 2..=4 {
        let x = x.sub_offset(0, b * h);
        let scores = scores.sub_offset(0, b * e);
        for (r, &tok) in tokens[..b].iter().enumerate() {
            g.embedding_lookup_q8(&w.embed, &x.sub_offset(r * h, h), tok, h)
                .unwrap();
        }
        let mut old_diff = 0;
        let mut seen = std::collections::BTreeSet::new();
        for (l, layer) in w.layers.iter().enumerate() {
            let eps = cfg.rms_norm_eps;
            g.rmsnorm_batched(&x, &layer.attn_norm, &tmp, b, h, eps)
                .unwrap();
            for r in 0..b {
                g.rmsnorm_f32(&x.sub_offset(r * h, h), &layer.attn_norm, &s.tmp, eps)
                    .unwrap();
                assert_eq!(
                    diff(
                        &g.download_f32(&tmp.sub_offset(r * h, h)).unwrap(),
                        &g.download_f32(&s.tmp).unwrap()
                    ),
                    0,
                    "norm L{l} r{r}"
                );
            }
            for (mat, y) in [(&layer.wq, &fq), (&layer.wk, &fk), (&layer.wv, &fv)] {
                g.gemv_q8_0_rows_exact(&mat.buf, &tmp, y, mat.m, h, b)
                    .unwrap();
            }
            for r in 0..b {
                g.fused_qkv_q8_0(
                    &layer.wq.buf,
                    &layer.wk.buf,
                    &layer.wv.buf,
                    &tmp.sub_offset(r * h, h),
                    &s.fa_q,
                    &s.fa_k,
                    &s.fa_v,
                    q,
                    k,
                    k,
                    h,
                )
                .unwrap();
                for (y, one, n) in [(&fq, &s.fa_q, q), (&fk, &s.fa_k, k), (&fv, &s.fa_v, k)] {
                    assert_eq!(
                        diff(
                            &g.download_f32(&y.sub_offset(r * n, n)).unwrap(),
                            &g.download_f32(one).unwrap()
                        ),
                        0,
                        "QKV L{l} r{r}"
                    );
                }
                g.rmsnorm_f32(&s.fa_q, &layer.q_norm, &s.fa_q, eps).unwrap();
                g.rmsnorm_f32(&s.fa_k, &layer.k_norm, &s.fa_k, eps).unwrap();
                g.rope_partial_interleaved_f32(
                    &s.fa_q,
                    &s.fa_k,
                    &pos.sub_offset(r, 1).buf,
                    48,
                    8,
                    128,
                    cfg.rotary_dim,
                    cfg.rope_theta,
                )
                .unwrap();
                for (y, one, n) in [(&ref_q, &s.fa_q, q), (&ref_k, &s.fa_k, k)] {
                    g.hip
                        .memcpy_dtod_at(&y.buf, r * n * 4, &one.buf, 0, n * 4)
                        .unwrap();
                }
            }
            g.rmsnorm_batched(&fq, &layer.q_norm, &fq, b, q, eps)
                .unwrap();
            g.rmsnorm_batched(&fk, &layer.k_norm, &fk, b, k, eps)
                .unwrap();
            g.rope_partial_interleaved_f32_batched(
                &fq,
                &fk,
                &pos,
                48,
                8,
                128,
                cfg.rotary_dim,
                cfg.rope_theta,
                b,
                0,
            )
            .unwrap();
            for (y, reference, n) in [(&fq, &ref_q, q), (&fk, &ref_k, k)] {
                assert_eq!(
                    diff(
                        &g.download_f32(&y.sub_offset(0, b * n)).unwrap(),
                        &g.download_f32(&reference.sub_offset(0, b * n)).unwrap()
                    ),
                    0,
                    "QK norm/RoPE L{l}"
                );
            }
            for (src, cache, gold) in [(&fk, &kc, &s.kv.k_gpu[l]), (&fv, &vc, &s.kv.v_gpu[l])] {
                for (r, &lane) in lanes[..b].iter().enumerate() {
                    g.hip
                        .memcpy_dtod_at(
                            &cache.buf,
                            lane as usize * cap * stride,
                            &gold.buf,
                            0,
                            (r + 1) * stride,
                        )
                        .unwrap();
                }
                g.kv_cache_write_q8_0_independent_masked(
                    cache,
                    src,
                    &pos,
                    8,
                    128,
                    b,
                    cap,
                    (1 << b) - 1,
                    Some(&map),
                )
                .unwrap();
                for (r, &lane) in lanes[..b].iter().enumerate() {
                    let mut row = vec![0; stride];
                    let mut expected = vec![0; stride];
                    g.hip
                        .memcpy_dtoh_at(
                            &mut row,
                            &cache.buf,
                            (lane as usize * cap + r + 1) * stride,
                        )
                        .unwrap();
                    g.hip
                        .memcpy_dtoh_at(&mut expected, &gold.buf, (r + 1) * stride)
                        .unwrap();
                    assert!(row == expected, "KV L{l} r{r}");
                }
            }
            g.attention_q8_0_kv_independent_masked_windowed(
                &fq,
                &kc,
                &vc,
                &a,
                &pos,
                48,
                8,
                128,
                cap,
                b + 1,
                b,
                (1 << b) - 1,
                0,
                Some(&map),
            )
            .unwrap();
            let old = g.download_f32(&a.sub_offset(0, b * q)).unwrap();
            g.attention_q8_0_kv_rows_exact(&fq, &kc, &vc, &a, &pos, &map, 48, 8, 128, cap, b)
                .unwrap();
            for r in 0..b {
                g.attention_q8_0_kv(
                    &fq.sub_offset(r * q, q),
                    &s.kv.k_gpu[l],
                    &s.kv.v_gpu[l],
                    &s.fa_attn_out,
                    &pos.sub_offset(r, 1).buf,
                    r + 2,
                    48,
                    8,
                    128,
                    cap,
                )
                .unwrap();
                let expected = g.download_f32(&s.fa_attn_out).unwrap();
                let d = diff(&old[r * q..][..q], &expected);
                if l == 0 {
                    println!("L0 rows={b} pos={} old_attention_diffs={d}", r + 1);
                }
                old_diff += d;
                assert_eq!(
                    diff(&g.download_f32(&a.sub_offset(r * q, q)).unwrap(), &expected),
                    0,
                    "attention L{l} r{r}"
                );
            }
            let project = |g: &mut Gpu,
                           mat: &GpuTensor,
                           input: &GpuTensor,
                           out: &GpuTensor,
                           m: usize,
                           k: usize| {
                g.gemv_q8_0_rows_exact(mat, input, out, m, k, b).unwrap();
                for r in 0..b {
                    let one = s.logits.sub_offset(0, m);
                    g.gemv_q8_0(mat, &input.sub_offset(r * k, k), &one, m, k)
                        .unwrap();
                    assert_eq!(
                        diff(
                            &g.download_f32(&out.sub_offset(r * m, m)).unwrap(),
                            &g.download_f32(&one).unwrap()
                        ),
                        0,
                        "project m={m} L{l} r{r}"
                    );
                }
            };
            project(&mut g, &layer.wo.buf, &a, &o, h, q);
            g.add_inplace_f32(&x, &o.sub_offset(0, b * h)).unwrap();
            g.rmsnorm_batched(&x, &layer.ffn_norm, &tmp, b, h, eps)
                .unwrap();
            rotate_x_mq_batched_for(&mut g, &layer.experts[0].gate_up, &tmp, &rot, h, b).unwrap();
            project(&mut g, &layer.router.buf, &tmp, &scores, e, h);
            g.sigmoid_f32(&scores).unwrap();
            g.deepseek4_moe_topk_bias_aware_batched_f32(
                &scores,
                &layer.routing_bias,
                &ids,
                &weights,
                e as i32,
                t as i32,
                1.,
                b as i32,
            )
            .unwrap();
            g.deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed_batched_k4(
                &layer.expert_gate_up_ptrs,
                &ids,
                &rot,
                &gate,
                &up,
                2 * i,
                h,
                t,
                b,
            )
            .unwrap();
            for r in 0..b {
                g.deepseek4_moe_topk_bias_aware_f32(
                    &scores.sub_offset(r * e, e),
                    &layer.routing_bias,
                    &s.topk_indices,
                    &s.topk_weights,
                    e as i32,
                    t as i32,
                    1.,
                )
                .unwrap();
                g.deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed(
                    &layer.expert_gate_up_ptrs,
                    &s.topk_indices,
                    &rot.sub_offset(r * h, h),
                    &s.gate_batch,
                    &s.up_batch,
                    2 * i,
                    h,
                    t,
                )
                .unwrap();
                for (y, one, n) in [
                    (&ids, &s.topk_indices, t),
                    (&weights, &s.topk_weights, t),
                    (&gate, &s.gate_batch, t * i),
                    (&up, &s.up_batch, t * i),
                ] {
                    assert_eq!(
                        diff(
                            &g.download_f32(&y.sub_offset(r * n, n)).unwrap(),
                            &g.download_f32(one).unwrap()
                        ),
                        0,
                        "selection/gate/up L{l} r{r}"
                    );
                }
                seen.extend(
                    g.download_f32(&s.topk_indices)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits),
                );
            }
            fused_silu_mul_rotate_mq_batched_for(
                &mut g,
                &layer.experts[0].down,
                &gate,
                &up,
                &act,
                i,
                b * t,
            )
            .unwrap();
            let down = match layer.experts[0].down.gpu_dtype {
                DType::MQ3G256Lloyd => Gpu::gemv_mq3g256_lloyd_down_rows_exact,
                DType::MQ2G256Lloyd => Gpu::gemv_mq2g256_lloyd_down_rows_exact,
                other => panic!("{other:?}"),
            };
            down(
                &mut g,
                &layer.expert_down_ptrs,
                &ids,
                &weights,
                &act,
                &x,
                h,
                i,
                t,
                b,
            )
            .unwrap();
            assert_eq!(
                diff(&g.download_f32(&x).unwrap(), &hidden[l][..b * h]),
                0,
                "residual L{l} rows={b}"
            );
        }
        assert!(seen.len() > t && old_diff > 0);
        g.rmsnorm_batched(&x, &w.final_norm, &tmp, b, h, cfg.rms_norm_eps)
            .unwrap();
        g.gemv_q8_0_rows_exact(&w.lm_head.buf, &tmp, &head, w.lm_head.m, h, b)
            .unwrap();
        let n = b * w.lm_head.m;
        let out = g.download_f32(&head.sub_offset(0, n)).unwrap();
        let mut digest = Sha256::new();
        for value in &out {
            digest.update(value.to_le_bytes());
        }
        println!("rows={b} sha256={:x}", digest.finalize());
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(diff(&out, &logits[..n]), 0, "head");
        println!("PASS rows={b} layers={} experts={} old_attention_diffs={old_diff} KV_bytes={} exact_logits={n}",w.layers.len(),seen.len(),2*b*w.layers.len()*stride);
    }
    Ok(())
}
