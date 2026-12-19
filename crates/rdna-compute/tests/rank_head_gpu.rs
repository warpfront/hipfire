// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU checks of the DFlash2 ranked draft head kernels (`kernels/src/dflash2_rank_head.hip`)
//! against CPU models:
//!
//! - `rank_head_select`: each row's candidate SET is the N largest entries by (key desc, index
//!   asc) of the order-preserving float key (NaN lowest), for continuous, BF16-valued (ties),
//!   five-level (ties everywhere), constant and NaN-planted rows, vocabularies 248,320 / 100,003
//!   / 4,200, rows 1..=7;
//! - `rank_head_rescore`: every candidate's value is BIT-identical to the dense MQ6G256V2 dot
//!   (the `gemm_mq6g256v2_f32_rows_split_*` arithmetic: fma weights, x1*w1 then fma x0, x2..x7,
//!   four group streams, (a0+a1)+(a2+a3), shfl_down 16..1) computed on the host;
//! - `rank_head_topk_merge`: the top-K by (value desc, token asc), or the `-1` marker when the
//!   leading K+1 values are not strictly descending, exactly `topk_values_regrid_f32`'s contract.
//!
//! `#[ignore]`d: needs an exact gfx1201 GPU. Run through the GPU fabric:
//!
//!   cargo test -p rdna-compute --release --test rank_head_gpu -- --ignored --nocapture

use rdna_compute::rank_head::{RANK_HEAD_CANDIDATES, RANK_HEAD_ROW_WORDS};
use rdna_compute::{DType, Gpu, GpuTensor};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

fn bf16(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0xffff_0000)
}

fn key(v: f32) -> u32 {
    if v.is_nan() {
        return 0;
    }
    let u = v.to_bits();
    if u & 0x8000_0000 != 0 {
        !u
    } else {
        u | 0x8000_0000
    }
}

fn make_row(g: &mut Lcg, vocab: usize, flavour: usize) -> Vec<f32> {
    match flavour {
        0 => (0..vocab).map(|_| g.unit() * 8.0).collect(),
        1 => (0..vocab).map(|_| bf16(g.unit() * 14.0)).collect(),
        2 => (0..vocab).map(|_| (g.next() % 5) as f32).collect(),
        3 => vec![1.5; vocab],
        _ => {
            let mut r: Vec<f32> = (0..vocab).map(|_| bf16(g.unit() * 3.0)).collect();
            r[vocab / 3] = f32::NAN;
            r[vocab / 2] = f32::INFINITY;
            r[vocab / 2 + 1] = f32::NEG_INFINITY;
            r
        }
    }
}

fn i32_words(v: &[i32]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits(x as u32)).collect()
}

fn ids_of(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<i32> {
    gpu.download_f32(t).expect("download")[..n]
        .iter()
        .map(|w| w.to_bits() as i32)
        .collect()
}

fn require_gfx1201(gpu: &Gpu) {
    assert!(
        gpu.rank_head_enabled(),
        "the ranked head runs on exact gfx1201 only (this is {})",
        gpu.arch
    );
}

#[test]
#[ignore = "needs an exact gfx1201 GPU: run through the GPU fabric"]
fn select_returns_the_exact_top_n_set_with_lowest_ids_among_ties() {
    let mut gpu = Gpu::init().expect("gpu init");
    require_gfx1201(&gpu);
    let n = RANK_HEAD_CANDIDATES;
    let mut g = Lcg(0xdf1a5);
    let mut checked = 0usize;
    for vocab in [248_320usize, 100_003, 4_200] {
        for rows in [1usize, 3, 7] {
            for flavour in 0..5 {
                let mut data = Vec::with_capacity(rows * vocab);
                for r in 0..rows {
                    data.extend(make_row(&mut g, vocab, (flavour + r) % 5));
                }
                let logits = gpu.upload_f32(&data, &[data.len()]).expect("logits");
                let scratch = gpu
                    .zeros(&[rows * RANK_HEAD_ROW_WORDS], DType::F32)
                    .expect("scratch");
                // A dirty candidate buffer: every slot must be overwritten.
                let cand = gpu
                    .upload_f32(&vec![f32::from_bits(0x7fff_ffff); rows * n], &[rows * n])
                    .expect("cand");
                gpu.rank_head_select(&logits, &scratch, &cand, vocab, rows)
                    .expect("select");
                gpu.hip.device_synchronize().expect("sync");
                let got = ids_of(&gpu, &cand, rows * n);
                for r in 0..rows {
                    let row = &data[r * vocab..(r + 1) * vocab];
                    let mut order: Vec<usize> = (0..vocab).collect();
                    order.sort_by(|&a, &b| key(row[b]).cmp(&key(row[a])).then(a.cmp(&b)));
                    let mut want: Vec<i32> = order[..n].iter().map(|&i| i as i32).collect();
                    want.sort_unstable();
                    let mut have: Vec<i32> = got[r * n..(r + 1) * n].to_vec();
                    have.sort_unstable();
                    assert_eq!(
                        have, want,
                        "candidate set differs: vocab {vocab} rows {rows} flavour {flavour} row {r}"
                    );
                    checked += 1;
                }
                gpu.free_tensor(logits).ok();
                gpu.free_tensor(scratch).ok();
                gpu.free_tensor(cand).ok();
            }
        }
    }
    eprintln!("select: {checked} rows match the CPU top-{n} set");
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 31) as i32;
    let man = (h & 1023) as f32;
    assert!(exp != 0 && exp != 31, "test headers use normal halves only");
    sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
}

/// A half in `[0.001, 0.06)` (exponent 5..=11) with a random mantissa.
fn small_half(g: &mut Lcg) -> u16 {
    let exp = 5 + (g.next() % 7) as u16;
    ((exp << 10) | (g.next() % 1024) as u16) & 0x7fff
}

fn host_row_dot(head: &[u8], token: usize, x: &[f32]) -> f32 {
    let row = &head[token * 1600..(token + 1) * 1600];
    let mut acc = [[0.0f32; 4]; 32];
    for g in 0..8usize {
        let gp = &row[g * 200..(g + 1) * 200];
        for lane in 0..32usize {
            let half = if lane < 16 { 0 } else { 4 };
            let sc = f16_to_f32(u16::from_le_bytes([gp[half], gp[half + 1]]));
            let zp = f16_to_f32(u16::from_le_bytes([gp[half + 2], gp[half + 3]]));
            let d = &gp[8 + lane * 6..8 + lane * 6 + 6];
            let (b0, b1, b2, b3, b4, b5) = (
                d[0] as i32,
                d[1] as i32,
                d[2] as i32,
                d[3] as i32,
                d[4] as i32,
                d[5] as i32,
            );
            let q = [
                b0 & 63,
                (b0 >> 6) | ((b1 & 0xF) << 2),
                (b1 >> 4) | ((b2 & 3) << 4),
                b2 >> 2,
                b3 & 63,
                (b3 >> 6) | ((b4 & 0xF) << 2),
                (b4 >> 4) | ((b5 & 3) << 4),
                b5 >> 2,
            ];
            let w: Vec<f32> = q.iter().map(|&v| sc.mul_add(v as f32, zp)).collect();
            let xb = g * 256 + lane * 8;
            let mut dd = x[xb + 1] * w[1];
            for i in [0usize, 2, 3, 4, 5, 6, 7] {
                dd = x[xb + i].mul_add(w[i], dd);
            }
            acc[lane][g & 3] += dd;
        }
    }
    let mut lanes: Vec<f32> = acc.iter().map(|a| (a[0] + a[1]) + (a[2] + a[3])).collect();
    let mut offset = 16;
    while offset > 0 {
        let prev = lanes.clone();
        for lane in 0..32 {
            // __shfl_down: lanes past the wave keep their own value (never read by lane 0).
            let other = if lane + offset < 32 {
                prev[lane + offset]
            } else {
                prev[lane]
            };
            lanes[lane] = prev[lane] + other;
        }
        offset >>= 1;
    }
    lanes[0]
}

#[test]
#[ignore = "needs an exact gfx1201 GPU: run through the GPU fabric"]
fn rescore_equals_the_host_dense_dot_bitwise() {
    let mut gpu = Gpu::init().expect("gpu init");
    require_gfx1201(&gpu);
    let n = RANK_HEAD_CANDIDATES;
    let (vocab, rows) = (5_000usize, 3usize);
    let mut g = Lcg(0xbeef);
    let mut head = vec![0u8; vocab * 1600];
    for group in head.chunks_exact_mut(200) {
        group[0..2].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[2..4].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        group[4..6].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[6..8].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        for b in &mut group[8..] {
            *b = g.next() as u8;
        }
    }
    let x: Vec<f32> = (0..rows * 2048).map(|_| g.unit()).collect();
    let cand: Vec<i32> = (0..rows * n)
        .map(|_| (g.next() as usize % vocab) as i32)
        .collect();
    let head_t = gpu.upload_raw(&head, &[head.len()]).expect("head");
    let x_t = gpu.upload_f32(&x, &[x.len()]).expect("x");
    let cand_t = gpu
        .upload_f32(&i32_words(&cand), &[cand.len()])
        .expect("cand");
    let exact_t = gpu.zeros(&[rows * n], DType::F32).expect("exact");
    gpu.rank_head_rescore(&head_t, &x_t, &cand_t, &exact_t, rows)
        .expect("rescore");
    gpu.hip.device_synchronize().expect("sync");
    let got = gpu.download_f32(&exact_t).expect("download");
    for r in 0..rows {
        for c in 0..n {
            let token = cand[r * n + c] as usize;
            let want = host_row_dot(&head, token, &x[r * 2048..(r + 1) * 2048]);
            assert_eq!(
                got[r * n + c].to_bits(),
                want.to_bits(),
                "row {r} candidate {c} token {token}: {} vs {want}",
                got[r * n + c]
            );
        }
    }
    eprintln!(
        "rescore: {} candidate dots bit-identical to the host model",
        rows * n
    );
}

fn host_merge(exact: &[f32], cand: &[i32], k: usize) -> Option<(Vec<i32>, Vec<f32>)> {
    let mut items: Vec<(f32, i32)> = exact
        .iter()
        .zip(cand)
        .filter(|(v, _)| **v > f32::NEG_INFINITY)
        .map(|(v, i)| (*v, *i))
        .collect();
    items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    let mut lead: Vec<f32> = items.iter().take(k + 1).map(|p| p.0).collect();
    lead.resize(k + 1, f32::NEG_INFINITY);
    if (0..k).any(|j| !(lead[j] > lead[j + 1])) {
        return None;
    }
    Some((
        items.iter().take(k).map(|p| p.1).collect(),
        items.iter().take(k).map(|p| p.0).collect(),
    ))
}

#[test]
#[ignore = "needs an exact gfx1201 GPU: run through the GPU fabric"]
fn merge_matches_the_regrid_contract_including_the_tie_marker() {
    let mut gpu = Gpu::init().expect("gpu init");
    require_gfx1201(&gpu);
    let n = RANK_HEAD_CANDIDATES;
    let mut g = Lcg(0x7e57);
    let mut marked = 0usize;
    let mut plain = 0usize;
    for k in [1usize, 2, 8, 16] {
        for flavour in 0..5 {
            let rows = 4usize;
            let mut exact = Vec::with_capacity(rows * n);
            let mut cand = Vec::with_capacity(rows * n);
            for r in 0..rows {
                // Unique token ids in a shuffled order.
                let mut ids: Vec<i32> = (0..n as i32).map(|i| i * 7 + 3).collect();
                for i in (1..ids.len()).rev() {
                    ids.swap(i, g.next() as usize % (i + 1));
                }
                cand.extend_from_slice(&ids);
                for _ in 0..n {
                    exact.push(match (flavour + r) % 5 {
                        0 => g.unit() * 9.0,
                        1 => bf16(g.unit() * 9.0),
                        2 => (g.next() % 3) as f32,
                        3 => {
                            // A tie only at the very edge: K+1 values distinct, then repeats.
                            f32::NEG_INFINITY
                        }
                        _ => {
                            if g.next() % 5 == 0 {
                                f32::NAN
                            } else {
                                g.unit()
                            }
                        }
                    });
                }
                if (flavour + r) % 5 == 3 {
                    // Fewer than K+1 real values: -inf padding ties, so the row is marked.
                    for j in 0..k.min(3) {
                        exact[r * n + j * 11] = 5.0 - j as f32;
                    }
                }
            }
            let exact_t = gpu.upload_f32(&exact, &[exact.len()]).expect("exact");
            let cand_t = gpu
                .upload_f32(&i32_words(&cand), &[cand.len()])
                .expect("cand");
            let nan = vec![f32::from_bits(0x7fc0_dead); rows * k];
            let idx_t = gpu.upload_f32(&nan, &[rows * k]).expect("idx");
            let val_t = gpu.upload_f32(&nan, &[rows * k]).expect("val");
            gpu.rank_head_topk_merge(&exact_t, &cand_t, &idx_t, &val_t, k, rows)
                .expect("merge");
            gpu.hip.device_synchronize().expect("sync");
            let idx = ids_of(&gpu, &idx_t, rows * k);
            let val = gpu.download_f32(&val_t).expect("val");
            for r in 0..rows {
                let want = host_merge(&exact[r * n..(r + 1) * n], &cand[r * n..(r + 1) * n], k);
                match want {
                    None => {
                        marked += 1;
                        assert_eq!(idx[r * k], -1, "k {k} flavour {flavour} row {r}: marker");
                    }
                    Some((want_idx, want_val)) => {
                        plain += 1;
                        assert_eq!(
                            &idx[r * k..(r + 1) * k],
                            &want_idx[..],
                            "ids k {k} flavour {flavour} row {r}"
                        );
                        let got: Vec<u32> = val[r * k..(r + 1) * k]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        let want: Vec<u32> = want_val.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "values k {k} flavour {flavour} row {r}");
                    }
                }
            }
        }
    }
    eprintln!("merge: {plain} rows sorted, {marked} rows marked for the dense fallback");
    assert!(plain > 0 && marked > 0, "both outcomes must be exercised");
}

/// The whole ranked-head launch chain (rotate, zero, gfx12 WMMA MQ2 ranking GEMM, select,
/// rescore, merge) at the production shape, eager and as one retained PM4 body: the replayed
/// bytes of every intermediate and of the top-K equal the eager bytes, from poisoned buffers.
#[test]
#[ignore = "needs an exact gfx1201 GPU: run through the GPU fabric"]
fn pm4_record_replay_equals_eager_for_the_whole_ranked_chain() {
    use rdna_compute::replay::{ReplayBackendRequest, ReplayController, ReplayQuiescence};
    let mut gpu = Gpu::init().expect("gpu init");
    require_gfx1201(&gpu);
    let (vocab, width, k) = (248_320usize, 2048usize, 16usize);
    let n = RANK_HEAD_CANDIDATES;
    let mut g = Lcg(0x9a4e);
    let mut mq6 = vec![0u8; vocab * 1600];
    for group in mq6.chunks_exact_mut(200) {
        group[0..2].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[2..4].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        group[4..6].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[6..8].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        for b in &mut group[8..] {
            *b = g.next() as u8;
        }
    }
    let mut mq2 = vec![0u8; vocab * (width / 256) * 72];
    for group in mq2.chunks_exact_mut(72) {
        group[0..2].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[2..4].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        group[4..6].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[6..8].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        for b in &mut group[8..] {
            *b = g.next() as u8;
        }
    }
    let head6 = gpu.upload_raw(&mq6, &[mq6.len()]).expect("mq6");
    let head2 = gpu.upload_raw(&mq2, &[mq2.len()]).expect("mq2");
    for rows in [1usize, 3, 7] {
        let x: Vec<f32> = (0..rows * width).map(|_| g.unit()).collect();
        let hidden = gpu.upload_f32(&x, &[x.len()]).expect("hidden");
        let rot = gpu.zeros(&[rows * width], DType::F32).expect("rot");
        let approx = gpu.zeros(&[rows * vocab], DType::F32).expect("approx");
        let scratch = gpu
            .zeros(&[rows * RANK_HEAD_ROW_WORDS], DType::F32)
            .expect("scratch");
        let cand = gpu.zeros(&[rows * n], DType::F32).expect("cand");
        let exact = gpu.zeros(&[rows * n], DType::F32).expect("exact");
        let idx = gpu.zeros(&[rows * k], DType::F32).expect("idx");
        let val = gpu.zeros(&[rows * k], DType::F32).expect("val");
        let outs = [&rot, &approx, &scratch, &cand, &exact, &idx, &val];
        let chain = |gpu: &mut Gpu| {
            gpu.rotate_x_mq_batched(&hidden, &rot, width, rows)
                .expect("rotate");
            gpu.rank_head_project(&head2, &rot, &approx, vocab, width, rows)
                .expect("rank projection");
            gpu.rank_head_select(&approx, &scratch, &cand, vocab, rows)
                .expect("select");
            gpu.rank_head_rescore(&head6, &rot, &cand, &exact, rows)
                .expect("rescore");
            gpu.rank_head_topk_merge(&exact, &cand, &idx, &val, k, rows)
                .expect("merge");
        };
        let fetch = |gpu: &Gpu| -> Vec<Vec<u32>> {
            gpu.hip.device_synchronize().expect("sync");
            let mut bufs: Vec<Vec<u32>> = outs
                .iter()
                .map(|t| {
                    gpu.download_f32(t)
                        .expect("download")
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                })
                .collect();
            // The candidate list is a SET (the append order inside a row is not deterministic):
            // compare each row's (token, exact logit) pairs sorted.
            let (ids, vals) = (bufs[3].clone(), bufs[4].clone());
            for r in 0..rows {
                let mut pairs: Vec<(u32, u32)> =
                    (0..n).map(|c| (ids[r * n + c], vals[r * n + c])).collect();
                pairs.sort_unstable();
                for (c, (i, v)) in pairs.into_iter().enumerate() {
                    bufs[3][r * n + c] = i;
                    bufs[4][r * n + c] = v;
                }
            }
            bufs
        };
        // Eager reference; the first run also loads every module and sizes the F16 input scratch.
        gpu.replay = ReplayController::new(ReplayBackendRequest::Hip);
        chain(&mut gpu);
        let eager = fetch(&gpu);
        // Record the chain once with the manual PM4 controller.
        gpu.replay = ReplayController::new_manual_pm4();
        gpu.replay.set_forward_eligible(true);
        gpu.replay.begin_capture().expect("begin capture");
        chain(&mut gpu);
        gpu.replay.finish_capture().expect("finish capture");
        gpu.hip.device_synchronize().expect("sync");
        let recorded = gpu.replay.recorded_launches().len();
        let (dispatches, _, _) = gpu
            .replay
            .prepare_pm4_prefix(gpu.device_id as usize, recorded)
            .unwrap_or_else(|e| panic!("rows {rows}: prepare_pm4_prefix: {e}"));
        assert_eq!(
            dispatches, recorded,
            "rows {rows}: every recorded launch is a PM4 dispatch"
        );
        assert!(
            gpu.replay.prepared_pm4_plan_ready(),
            "rows {rows}: PM4 plan not ready"
        );
        eprintln!("rows {rows}: {dispatches} dispatches recorded");
        for t in outs {
            let poison: Vec<u8> = (0..t.numel())
                .flat_map(|_| 0x7fc0_beefu32.to_le_bytes())
                .collect();
            gpu.hip.memcpy_htod(&t.buf, &poison).expect("poison");
        }
        for rep in 0..2 {
            // SAFETY: every captured operand stays allocated and unmoved until synchronisation.
            match unsafe { gpu.replay.replay_pm4_checked(0) } {
                Ok(_) => {}
                Err(f) => panic!(
                    "rows {rows}: PM4 replay: {}; quiescence proven {}",
                    f.error,
                    f.quiescence == ReplayQuiescence::Proven
                ),
            }
            let replayed = fetch(&gpu);
            for (i, (a, b)) in eager.iter().zip(&replayed).enumerate() {
                assert!(
                    a == b,
                    "rows {rows} rep {rep}: buffer {i} differs between eager and PM4 replay"
                );
            }
        }
        gpu.replay = ReplayController::new(ReplayBackendRequest::Hip);
        eprintln!(
            "rows {rows}: PM4 replay == eager on all {} buffers (x2 replays)",
            outs.len()
        );
    }
}

#[test]
#[ignore = "needs an exact gfx1201 GPU: run through the GPU fabric"]
fn project_matches_wmma_reference_and_reports_timing() {
    use std::time::Instant;
    let mut gpu = Gpu::init().expect("gpu init");
    require_gfx1201(&gpu);
    let vocab = 248_320usize;
    let width = 2048usize;
    let mut g = Lcg(0x2026_1213);
    let mut mq2 = vec![0u8; vocab * (width / 256) * 72];
    for group in mq2.chunks_exact_mut(72) {
        group[0..2].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[2..4].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        group[4..6].copy_from_slice(&small_half(&mut g).to_le_bytes());
        group[6..8].copy_from_slice(&(small_half(&mut g) | 0x8000).to_le_bytes());
        for b in &mut group[8..] {
            *b = g.next() as u8;
        }
    }
    let head2 = gpu.upload_raw(&mq2, &[mq2.len()]).expect("mq2");
    for rows in [1usize, 3, 7] {
        let x: Vec<f32> = (0..rows * width).map(|_| g.unit()).collect();
        let rot = gpu.upload_f32(&x, &[rows * width]).expect("rot");
        let got_t = gpu.upload_f32(&vec![f32::NAN; rows * vocab], &[rows * vocab]).expect("got");
        let ref_t = gpu.zeros(&[rows * vocab], DType::F32).expect("ref");

        gpu.rank_head_project(&head2, &rot, &got_t, vocab, width, rows).expect("new");
        gpu.zero_f32(&ref_t).expect("zero");
        gpu.gemm_mq2g256v2_residual_wmma_gfx12(&head2, &rot, &ref_t, vocab, width, rows)
            .expect("ref wmma");
        gpu.hip.device_synchronize().expect("sync");

        let got = gpu.download_f32(&got_t).expect("dl got");
        let refv = gpu.download_f32(&ref_t).expect("dl ref");
        let mut max_abs = 0.0f32;
        for (idx, (&a, &b)) in got.iter().zip(&refv).enumerate() {
            assert!(a.is_finite(), "non-finite output at rows={rows} idx={idx} got={a} ref={b}");
            max_abs = max_abs.max((a - b).abs());
        }
        eprintln!("rows {rows}: max_abs_diff vs wmma = {max_abs:.6e}");
        assert!(max_abs < 5e-3, "rows {rows}: max_abs_diff {max_abs} too large");

        // Timing on 4 cold weight copies (~572 MB)
        if rows == 7 {
            let copies = 4usize;
            let mut heads = Vec::with_capacity(copies);
            for _ in 0..copies {
                heads.push(gpu.upload_raw(&mq2, &[mq2.len()]).expect("mq2 copy"));
            }
            let iters = 40usize;
            for i in 0..8 {
                gpu.rank_head_project(&heads[i % copies], &rot, &got_t, vocab, width, rows).unwrap();
            }
            gpu.hip.device_synchronize().unwrap();
            let t0 = Instant::now();
            for i in 0..iters {
                gpu.rank_head_project(&heads[i % copies], &rot, &got_t, vocab, width, rows).unwrap();
            }
            gpu.hip.device_synchronize().unwrap();
            let new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            for i in 0..8 {
                gpu.zero_f32(&ref_t).unwrap();
                gpu.gemm_mq2g256v2_residual_wmma_gfx12(&heads[i % copies], &rot, &ref_t, vocab, width, rows).unwrap();
            }
            gpu.hip.device_synchronize().unwrap();
            let t1 = Instant::now();
            for i in 0..iters {
                gpu.zero_f32(&ref_t).unwrap();
                gpu.gemm_mq2g256v2_residual_wmma_gfx12(&heads[i % copies], &rot, &ref_t, vocab, width, rows).unwrap();
            }
            gpu.hip.device_synchronize().unwrap();
            let old_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes = (mq2.len() + rows * vocab * 4) as f64;
            eprintln!(
                "TIMING rows=7 vocab={vocab} width={width}: old_wmma+zero={old_us:.1} us ({:.0} GB/s), new_dot2={new_us:.1} us ({:.0} GB/s), speedup={:.2}x",
                bytes / (old_us * 1e-6) / 1e9,
                bytes / (new_us * 1e-6) / 1e9,
                old_us / new_us,
            );
        }
    }
}
