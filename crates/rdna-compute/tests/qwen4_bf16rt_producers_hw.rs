// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte-exactness gates for the Qwen4 35B BF16-recipe producer fusions (exact gfx1201, and exact
//! gfx1151 for the wave64 exact twins and the routed gate/up):
//!
//! * `moe_router_softmax_topk_k8_wave64_bf16rt` (decode, one row) vs the chain it replaces:
//!   `bf16_round_trip_f32` over the logits row -> `moe_router_softmax_topk_k8_wave64` ->
//!   `bf16_round_trip_f32` over the eight stored weights.
//! * `moe_router_softmax_topk_k8_wave_bf16rt` (verify, rows 1..=8 and wider) vs
//!   `bf16_round_trip_f32` over the score rows -> `moe_router_softmax_topk_k8_wave` ->
//!   `bf16_round_trip_f32` over the weights.
//! * `moe_route_scatter_k8_wave_bf16rt` (verify, rows 1..=8: the wave router fused with the grouped
//!   scatter) vs `bf16_round_trip_f32` over the logits -> `moe_route_scatter_k8_wave` ->
//!   `bf16_round_trip_f32` over the weights, all seven output tables word for word.
//! * `gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt` vs `gemv_mq4g256v2_moe_gate_up_k8_indexed`
//!   followed by `bf16_round_trip_f32` over `y_gate` and `y_up`, at M = 1024 (where both
//!   launchers take the no-LDS arm: `_k2048_nolds_bf16rt_gfx1201` vs `_k2048_nolds_gfx1201`)
//!   and at M = 512 (both take the LDS-staged kernel).
//!
//! Every case compares raw output words (indices and weights, or the live gate/up words) of the
//! fused launch against the unfused chain and, as negative controls, asserts that (a) the plain
//! launch without the rounds differs from the chain on the same inputs (the rounds are not
//! vacuous), (b) a canary tail past every output is untouched, and (c) the fused launch leaves
//! its logits input unrounded (it never writes it).
//!
//! The exact-gfx1151 twins have their own gates at the end of the file:
//! `moe_router_softmax_topk_k8_wave64_exact_bf16rt` (decode, one row) vs round -> the plain exact
//! router -> round, `moe_route_scatter_k8_wave64_exact` / `_bf16rt` (verify, rows 1..=8) vs one
//! exact router launch per row + `moe_scatter_fused_k8` (with the rounds around them for the
//! twin), and `gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt` vs the plain launch + two rounds on
//! the LDS-staged kernel (gfx1151 has no no-LDS arm).
//!
//! `#[ignore]`d: needs an exact gfx1201 (or, for the gfx1151 gates, gfx1151) device, no model
//! files.
//!
//!   cargo test -p rdna-compute --release --test qwen4_bf16rt_producers_hw -- --ignored --nocapture

use rdna_compute::{DType, Gpu, GpuTensor};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// Full-mantissa f32 in [-1, 1).
    fn f32_signed(&mut self) -> f32 {
        let a = self.next_u32() & 0x7F_FFFF;
        let sign = self.next_u32() & 1;
        let v = f32::from_bits(0x3F80_0000 | a) - 1.0;
        if sign == 1 {
            -v
        } else {
            v
        }
    }
    /// Normal f16 bit pattern with biased exponent in `lo..=hi`.
    fn f16_normal(&mut self, lo: u32, hi: u32, signed: bool) -> u16 {
        let exp = lo + self.next_u32() % (hi - lo + 1);
        let mant = self.next_u32() & 0x3FF;
        let sign = if signed { self.next_u32() & 1 } else { 0 };
        ((sign << 15) | (exp << 10) | mant) as u16
    }
}

const CANARY: u32 = 0x7FC0_DEAD;

fn upload_u8(gpu: &mut Gpu, data: &[u8]) -> GpuTensor {
    let t = gpu
        .alloc_tensor(&[data.len()], DType::Raw)
        .expect("alloc u8");
    gpu.hip.memcpy_htod(&t.buf, data).expect("htod u8");
    t
}
fn upload_f32(gpu: &mut Gpu, data: &[f32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let t = gpu
        .alloc_tensor(&[data.len()], DType::F32)
        .expect("alloc f32");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod f32");
    t
}
fn upload_i32(gpu: &mut Gpu, data: &[i32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let t = gpu
        .alloc_tensor(&[data.len() * 4], DType::Raw)
        .expect("alloc i32");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod i32");
    t
}
fn upload_u64(gpu: &mut Gpu, data: &[u64]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    let t = gpu
        .alloc_tensor(&[data.len() * 8], DType::Raw)
        .expect("alloc u64");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod u64");
    t
}
fn download_words(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    gpu.hip.memcpy_dtoh(bytes, &t.buf).expect("dtoh");
    out
}

fn mismatches(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn gfx1201_or_skip(gpu: &Gpu) -> bool {
    if !gpu.arch_caps.is_gfx1201() {
        eprintln!("SKIP — requires exact gfx1201.");
        return false;
    }
    true
}

/// Logit rows spanning magnitudes, with exact ties, saturated values and (control rows) non-finite
/// entries, so the BF16 rounding changes the ranking, the softmax and the stored weights.
fn router_rows(rows: usize, seed: u64, n_exp: usize) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut v = Vec::with_capacity(rows * n_exp);
    for r in 0..rows {
        let mag = [0.25f32, 1.0, 3.0, 8.0, 20.0, 0.01][r % 6];
        for e in 0..n_exp {
            let mut x = rng.f32_signed() * mag;
            // Near-ties that only the BF16 grid collapses.
            if e % 17 == 3 {
                x = 1.0 + (rng.next_u32() & 0xFF) as f32 * 1e-6;
            }
            v.push(x);
        }
        match r % 5 {
            // A row of values the BF16 grid merges into exact ties.
            1 => {
                for e in (0..n_exp).step_by(5) {
                    v[r * n_exp + e] = 2.0 + (e as f32) * 1e-7;
                }
            }
            // Non-finite pass-through (rounding leaves them as they are).
            3 => {
                v[r * n_exp + 7] = f32::INFINITY;
                v[r * n_exp + 19] = f32::NEG_INFINITY;
            }
            _ => {}
        }
    }
    v
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn wave64_router_bf16rt_matches_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    const N_EXP: usize = 256;
    const K: usize = 8;
    let mut total = 0usize;
    let mut differs_plain = 0usize;
    for trial in 0..48u64 {
        let logits = router_rows(1, 0xB16_0000 + trial, N_EXP);
        for norm in [true, false] {
            // Chain oracle.
            let chain_logits = upload_f32(&mut gpu, &logits);
            let chain_idx = upload_i32(&mut gpu, &[-7; K]);
            let chain_w = upload_f32(&mut gpu, &[f32::from_bits(CANARY); K + 8]);
            gpu.bf16_round_trip_f32(&chain_logits)
                .expect("round logits");
            gpu.moe_router_softmax_topk_k8_wave64(&chain_logits, &chain_idx, &chain_w, N_EXP, norm)
                .expect("plain router");
            // Round the eight stored weights only (the dispatch's `slice(topk_weights, 0, k)`).
            let head = download_f32_vec(&gpu, &chain_w, K);
            let w_head = upload_f32(&mut gpu, &head);
            gpu.bf16_round_trip_f32(&w_head).expect("round weights");
            let want_w = download_words(&gpu, &w_head, K);
            let want_i = download_words(&gpu, &chain_idx, K);

            // Plain router on the unrounded logits (negative control: rounds are not vacuous).
            let plain_logits = upload_f32(&mut gpu, &logits);
            let plain_idx = upload_i32(&mut gpu, &[-7; K]);
            let plain_w = upload_f32(&mut gpu, &[f32::from_bits(CANARY); K + 8]);
            gpu.moe_router_softmax_topk_k8_wave64(&plain_logits, &plain_idx, &plain_w, N_EXP, norm)
                .expect("plain router, unrounded");
            let plain_words = download_words(&gpu, &plain_w, K);
            let plain_idx_words = download_words(&gpu, &plain_idx, K);

            // Candidate.
            let cand_logits = upload_f32(&mut gpu, &logits);
            let cand_idx = upload_i32(&mut gpu, &[-7; K]);
            let cand_w = upload_f32(&mut gpu, &[f32::from_bits(CANARY); K + 8]);
            gpu.moe_router_softmax_topk_k8_wave64_bf16rt(
                &cand_logits,
                &cand_idx,
                &cand_w,
                N_EXP,
                norm,
            )
            .expect("bf16rt router");
            gpu.hip.device_synchronize().expect("sync");
            let got_w_all = download_words(&gpu, &cand_w, K + 8);
            let got_i = download_words(&gpu, &cand_idx, K);
            let cand_logit_words = download_words(&gpu, &cand_logits, N_EXP);
            let logit_words: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();

            let canary_ok = got_w_all[K..].iter().all(|w| *w == CANARY);
            let bad = mismatches(&got_w_all[..K], &want_w) + mismatches(&got_i, &want_i);
            let logits_untouched = mismatches(&cand_logit_words, &logit_words) == 0;
            assert!(canary_ok, "trial {trial}: router wrote past topk_w[8]");
            assert!(
                logits_untouched,
                "trial {trial}: the fused router modified its logits input"
            );
            assert_eq!(bad, 0, "trial {trial} norm={norm}: fused router != chain");
            differs_plain +=
                mismatches(&plain_words, &want_w) + mismatches(&plain_idx_words, &want_i);
            total += K * 2;
        }
    }
    eprintln!(
        "wave64 bf16rt: {total} words equal the chain; the unrounded plain router differs from it in {differs_plain} words"
    );
    assert!(
        differs_plain > 0,
        "negative control blind: BF16 rounding never changed a router output"
    );
}

fn download_f32_vec(gpu: &Gpu, t: &GpuTensor, n: usize) -> Vec<f32> {
    download_words(gpu, t, n)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn wave_rows_router_bf16rt_matches_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    const N_EXP: usize = 256;
    const K: usize = 8;
    let mut total = 0usize;
    let mut differs_plain = 0usize;
    for rows in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16, 33, 64] {
        for trial in 0..8u64 {
            let logits = router_rows(rows, 0xA11_0000 + trial * 977 + rows as u64, N_EXP);
            // Weights buffer with a stale (unrounded) tail past the live rows, as the scratch has.
            let tail = 8usize;
            let stale: Vec<f32> = (0..(rows + tail) * K)
                .map(|i| f32::from_bits(0x3F80_0001 + i as u32 * 3))
                .collect();
            for norm in [true, false] {
                let chain_scores = upload_f32(&mut gpu, &logits);
                let chain_idx = upload_i32(&mut gpu, &vec![-7; (rows + tail) * K]);
                let chain_w = upload_f32(&mut gpu, &stale);
                gpu.bf16_round_trip_f32(&chain_scores)
                    .expect("round scores");
                gpu.moe_router_softmax_topk_k8_multirow_prefill(
                    &chain_scores,
                    &chain_idx,
                    &chain_w,
                    N_EXP,
                    norm,
                    rows,
                )
                .expect("plain wave router");
                gpu.bf16_round_trip_f32(&chain_w).expect("round weights");
                let want_w = download_words(&gpu, &chain_w, (rows + tail) * K);
                let want_i = download_words(&gpu, &chain_idx, (rows + tail) * K);

                let plain_scores = upload_f32(&mut gpu, &logits);
                let plain_idx = upload_i32(&mut gpu, &vec![-7; (rows + tail) * K]);
                let plain_w = upload_f32(&mut gpu, &stale);
                gpu.moe_router_softmax_topk_k8_multirow_prefill(
                    &plain_scores,
                    &plain_idx,
                    &plain_w,
                    N_EXP,
                    norm,
                    rows,
                )
                .expect("plain wave router, unrounded");
                let plain_words = download_words(&gpu, &plain_w, rows * K);
                let plain_idx_words = download_words(&gpu, &plain_idx, rows * K);

                let cand_scores = upload_f32(&mut gpu, &logits);
                let cand_idx = upload_i32(&mut gpu, &vec![-7; (rows + tail) * K]);
                let cand_w = upload_f32(&mut gpu, &stale);
                gpu.moe_router_softmax_topk_k8_multirow_prefill_bf16rt(
                    &cand_scores,
                    &cand_idx,
                    &cand_w,
                    N_EXP,
                    norm,
                    rows,
                )
                .expect("bf16rt wave router");
                gpu.hip.device_synchronize().expect("sync");
                let got_w = download_words(&gpu, &cand_w, (rows + tail) * K);
                let got_i = download_words(&gpu, &cand_idx, (rows + tail) * K);
                let got_scores = download_words(&gpu, &cand_scores, rows * N_EXP);
                let in_words: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();

                assert_eq!(
                    mismatches(&got_scores, &in_words),
                    0,
                    "rows {rows}: the fused router modified its scores input"
                );
                // Live rows: bitwise the chain. The stale tail past the live rows stays
                // exactly what the launch found there (the chain rounds it in place; no reader
                // consumes it, so only the live rows are contracted).
                let live = rows * K;
                assert_eq!(
                    mismatches(&got_w[..live], &want_w[..live]),
                    0,
                    "rows {rows} trial {trial} norm={norm}: weights != chain"
                );
                assert_eq!(
                    mismatches(&got_i[..live], &want_i[..live]),
                    0,
                    "rows {rows} trial {trial} norm={norm}: indices != chain"
                );
                let stale_words: Vec<u32> = stale.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    mismatches(&got_w[live..], &stale_words[live..]),
                    0,
                    "rows {rows}: wrote past its live rows"
                );
                differs_plain += mismatches(&plain_words, &want_w[..live])
                    + mismatches(&plain_idx_words, &want_i[..live]);
                total += live * 2;
            }
        }
    }
    eprintln!(
        "wave rows bf16rt: {total} words equal the chain; the unrounded plain router differs from it in {differs_plain} words"
    );
    assert!(
        differs_plain > 0,
        "negative control blind: BF16 rounding never changed a router output"
    );
}

/// The six outputs of one fused route + scatter launch, as raw words over their whole extent.
struct RouteScatterOut {
    idx: GpuTensor,
    w: GpuTensor,
    counts: GpuTensor,
    offsets: GpuTensor,
    sorted: GpuTensor,
    tiles: GpuTensor,
    inverse: GpuTensor,
    words: [usize; 7],
}

impl RouteScatterOut {
    fn new(gpu: &mut Gpu, rows: usize, m_total_max: usize, block_m: usize) -> Self {
        let words = [
            rows * 8,
            rows * 8,
            256,
            257,
            m_total_max,
            m_total_max / block_m,
            rows * 8,
        ];
        let fill = |gpu: &mut Gpu, n: usize| upload_f32(gpu, &vec![f32::from_bits(CANARY); n]);
        RouteScatterOut {
            idx: fill(gpu, words[0]),
            w: fill(gpu, words[1]),
            counts: fill(gpu, words[2]),
            offsets: fill(gpu, words[3]),
            sorted: fill(gpu, words[4]),
            tiles: fill(gpu, words[5]),
            inverse: fill(gpu, words[6]),
            words,
        }
    }

    fn download(&self, gpu: &Gpu) -> Vec<Vec<u32>> {
        [
            &self.idx,
            &self.w,
            &self.counts,
            &self.offsets,
            &self.sorted,
            &self.tiles,
            &self.inverse,
        ]
        .iter()
        .zip(self.words)
        .map(|(t, n)| download_words(gpu, t, n))
        .collect()
    }
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn route_scatter_bf16rt_matches_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    const N_EXP: usize = 256;
    const BLOCK_M: usize = 16;
    let mut total = 0usize;
    let mut differs_plain = 0usize;
    for rows in 1..=8usize {
        let m_total_max = rows * 8 + N_EXP * BLOCK_M;
        for trial in 0..10u64 {
            let logits = router_rows(rows, 0xB0_0000 + trial * 811 + rows as u64, N_EXP);
            for norm in [true, false] {
                let launch =
                    |gpu: &mut Gpu, scores: &GpuTensor, o: &RouteScatterOut, bf16rt: bool| {
                        let args = (
                            scores,
                            &o.idx,
                            &o.w,
                            rows,
                            norm,
                            &o.counts,
                            &o.offsets,
                            &o.sorted,
                            &o.tiles,
                            &o.inverse,
                            N_EXP,
                            8usize,
                            m_total_max,
                            BLOCK_M,
                        );
                        let launched = if bf16rt {
                            gpu.moe_route_scatter_k8_wave_bf16rt(
                                args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7,
                                args.8, args.9, args.10, args.11, args.12, args.13,
                            )
                        } else {
                            gpu.moe_route_scatter_k8_wave(
                                args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7,
                                args.8, args.9, args.10, args.11, args.12, args.13,
                            )
                        }
                        .expect("fused launch");
                        assert!(launched, "rows {rows}: fused launch not admitted");
                    };

                // The chain: round the logits in place, the landed fused launch, round the weights.
                let chain_scores = upload_f32(&mut gpu, &logits);
                let chain = RouteScatterOut::new(&mut gpu, rows, m_total_max, BLOCK_M);
                gpu.bf16_round_trip_f32(&chain_scores)
                    .expect("round logits");
                launch(&mut gpu, &chain_scores, &chain, false);
                gpu.bf16_round_trip_f32(&chain.w).expect("round weights");
                let want = chain.download(&gpu);

                // Negative control: the plain fused launch on the unrounded logits, no rounds.
                let plain_scores = upload_f32(&mut gpu, &logits);
                let plain = RouteScatterOut::new(&mut gpu, rows, m_total_max, BLOCK_M);
                launch(&mut gpu, &plain_scores, &plain, false);
                let plain_out = plain.download(&gpu);

                let cand_scores = upload_f32(&mut gpu, &logits);
                let cand = RouteScatterOut::new(&mut gpu, rows, m_total_max, BLOCK_M);
                launch(&mut gpu, &cand_scores, &cand, true);
                gpu.hip.device_synchronize().expect("sync");
                let got = cand.download(&gpu);
                let got_scores = download_words(&gpu, &cand_scores, rows * N_EXP);
                let in_words: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    mismatches(&got_scores, &in_words),
                    0,
                    "rows {rows}: the fused launch modified its logits input"
                );
                for (i, name) in [
                    "topk_idx",
                    "topk_w",
                    "expert_token_counts",
                    "expert_offsets",
                    "sorted_slot_index",
                    "expert_tile_ids",
                    "inverse_perm",
                ]
                .iter()
                .enumerate()
                {
                    assert_eq!(
                        mismatches(&got[i], &want[i]),
                        0,
                        "rows {rows} trial {trial} norm={norm}: {name} != chain"
                    );
                    total += got[i].len();
                }
                differs_plain +=
                    mismatches(&plain_out[0], &want[0]) + mismatches(&plain_out[1], &want[1]);
            }
        }
    }
    eprintln!(
        "route+scatter bf16rt: {total} words equal the chain; the unrounded plain launch differs from it in {differs_plain} topk words"
    );
    assert!(
        differs_plain > 0,
        "negative control blind: BF16 rounding never changed a routed index or weight"
    );
}

const GROUP_BYTES: usize = 136;

/// One synthetic qt44 (MQ4G256V2) expert tensor `[rows, k]`: random normal-range f16 headers and
/// random nibbles, so every accumulator is a full-mantissa f32 the BF16 round genuinely moves.
fn synth_qt44_rows(seed: u64, rows: usize, k: usize) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let groups = k / 256;
    let mut blob = Vec::with_capacity(rows * groups * GROUP_BYTES);
    for _ in 0..rows * groups {
        for _ in 0..2 {
            let scale = rng.f16_normal(9, 13, false);
            let zero = rng.f16_normal(8, 13, true);
            blob.extend_from_slice(&scale.to_le_bytes());
            blob.extend_from_slice(&zero.to_le_bytes());
        }
        for _ in 0..128 {
            blob.push(rng.next_u32() as u8);
        }
    }
    blob
}

/// The routed gate/up chain at `M = 2 * mi`, K = 2048. At `mi = 512` (M = 1024) the exact
/// gfx1201 launchers take the no-LDS arm (plain `_k2048_nolds_gfx1201`, fused
/// `_k2048_nolds_bf16rt_gfx1201`); at any other `mi` both take the LDS-staged kernel (plain
/// generic, fused `_bf16rt`). Either way the fused launch must equal the plain launch followed
/// by the two `bf16_round_trip_f32` launches.
fn gate_up_bf16rt_matches_chain(gpu: &mut Gpu, mi: usize) {
    const N_EXP: usize = 256;
    const K_TOP: usize = 8;
    const HIDDEN: usize = 2048;
    let m = 2 * mi;
    // Only the experts a trial selects are materialised; the table points the rest at expert 0.
    let mut keep: Vec<GpuTensor> = Vec::new();
    let mut ptrs = vec![0u64; N_EXP];
    for e in [0usize, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 255] {
        let t = upload_u8(gpu, &synth_qt44_rows(0x4400_0000 + e as u64, m, HIDDEN));
        ptrs[e] = t.buf.as_ptr() as u64;
        keep.push(t);
    }
    let fallback = ptrs[0];
    for p in ptrs.iter_mut() {
        if *p == 0 {
            *p = fallback;
        }
    }
    let expert_ptrs = upload_u64(gpu, &ptrs);
    let picks: [[i32; K_TOP]; 4] = [
        [0, 1, 2, 3, 5, 8, 13, 21],
        [255, 233, 144, 89, 55, 34, 21, 13],
        [0, 255, 1, 233, 2, 144, 3, 89],
        // One invalid id: the kernel stores zeros for the slot (BF16 of 0 is 0).
        [5, 8, -1, 13, 300, 34, 55, 89],
    ];
    let mut total = 0usize;
    let mut differs_plain = 0usize;
    for (trial, topk) in picks.iter().enumerate() {
        let mut rng = Lcg(0x6A7E_0000 + trial as u64);
        let mag = [1.0f32, 4.0, 0.25, 16.0][trial];
        let x: Vec<f32> = (0..HIDDEN).map(|_| rng.f32_signed() * mag).collect();
        let x_t = upload_f32(gpu, &x);
        let topk_t = upload_i32(gpu, topk);
        let live = K_TOP * mi;
        // Canary tail past the live words of both outputs.
        let fill = vec![f32::from_bits(CANARY); live + 64];

        let chain_g = upload_f32(gpu, &fill);
        let chain_u = upload_f32(gpu, &fill);
        gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed(
            &expert_ptrs,
            &topk_t,
            &x_t,
            &chain_g,
            &chain_u,
            m,
            HIDDEN,
        )
        .expect("plain gate/up");
        let plain_g = download_words(&gpu, &chain_g, live);
        let plain_u = download_words(&gpu, &chain_u, live);
        // The decode chain's two rounds over the live extent (a view, as the dispatch slices it).
        let g_view = upload_f32(
            gpu,
            &plain_g
                .iter()
                .map(|w| f32::from_bits(*w))
                .collect::<Vec<_>>(),
        );
        let u_view = upload_f32(
            gpu,
            &plain_u
                .iter()
                .map(|w| f32::from_bits(*w))
                .collect::<Vec<_>>(),
        );
        gpu.bf16_round_trip_f32(&g_view).expect("round gate");
        gpu.bf16_round_trip_f32(&u_view).expect("round up");
        let want_g = download_words(&gpu, &g_view, live);
        let want_u = download_words(&gpu, &u_view, live);

        let cand_g = upload_f32(gpu, &fill);
        let cand_u = upload_f32(gpu, &fill);
        gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt(
            &expert_ptrs,
            &topk_t,
            &x_t,
            &cand_g,
            &cand_u,
            m,
            HIDDEN,
        )
        .expect("bf16rt gate/up");
        gpu.hip.device_synchronize().expect("sync");
        let got_g = download_words(&gpu, &cand_g, live + 64);
        let got_u = download_words(&gpu, &cand_u, live + 64);
        assert!(
            got_g[live..]
                .iter()
                .chain(&got_u[live..])
                .all(|w| *w == CANARY),
            "trial {trial}: gate/up wrote past its live extent"
        );
        assert_eq!(
            mismatches(&got_g[..live], &want_g),
            0,
            "trial {trial}: gate != chain"
        );
        assert_eq!(
            mismatches(&got_u[..live], &want_u),
            0,
            "trial {trial}: up != chain"
        );
        differs_plain += mismatches(&plain_g, &want_g) + mismatches(&plain_u, &want_u);
        total += live * 2;
    }
    drop(keep);
    eprintln!(
        "gate/up bf16rt (m={m}): {total} words equal the chain; the unrounded plain launch differs from it in {differs_plain} words"
    );
    assert!(
        differs_plain > 0,
        "negative control blind: the BF16 rounds never changed a gate/up word"
    );
}

#[test]
#[ignore = "needs an exact gfx1201 GPU"]
fn mq4v2_gate_up_bf16rt_matches_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    // M = 1024 (no-LDS arm) and M = 512 (LDS-staged kernel).
    for mi in [512usize, 256] {
        gate_up_bf16rt_matches_chain(&mut gpu, mi);
    }
}

// ---------------------------------------------------------------------------
// Microbench (not a gate): microseconds per launch group, chain vs fused.
// ---------------------------------------------------------------------------

const BENCH_REPEATS: usize = 64;
const BENCH_BLOCKS: usize = 9;

/// Microseconds per call of `body` over `BENCH_REPEATS` back-to-back calls (hipEvent timed).
fn time_us(gpu: &mut Gpu, body: &mut dyn FnMut(&mut Gpu, usize)) -> f64 {
    let start = gpu.hip.event_create().expect("start event");
    let stop = gpu.hip.event_create().expect("stop event");
    gpu.hip.event_record(&start, None).expect("record start");
    for i in 0..BENCH_REPEATS {
        body(gpu, i);
    }
    gpu.hip.event_record(&stop, None).expect("record stop");
    gpu.hip.event_synchronize(&stop).expect("sync");
    gpu.hip.event_elapsed_ms(&start, &stop).expect("elapsed") as f64 * 1_000.0
        / BENCH_REPEATS as f64
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Interleaved blocks of two variants; prints one RESULT line.
fn ab(
    gpu: &mut Gpu,
    name: &str,
    chain: &mut dyn FnMut(&mut Gpu, usize),
    fused: &mut dyn FnMut(&mut Gpu, usize),
) {
    // Warm both.
    let _ = time_us(gpu, chain);
    let _ = time_us(gpu, fused);
    let (mut c, mut f) = (Vec::new(), Vec::new());
    for _ in 0..BENCH_BLOCKS {
        c.push(time_us(gpu, chain));
        f.push(time_us(gpu, fused));
    }
    let (cm, fm) = (median(&mut c), median(&mut f));
    println!(
        "RESULT {name}: chain {cm:.2} us, fused {fm:.2} us, saved {:.2} us per call",
        cm - fm
    );
}

#[test]
#[ignore = "microbench: needs an exact gfx1201 GPU"]
fn bench_bf16rt_producers_us() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1201_or_skip(&gpu) {
        return;
    }
    const N_EXP: usize = 256;
    // Decode router (one row).
    {
        let logits = router_rows(1, 0xBE_0001, N_EXP);
        let src = upload_f32(&mut gpu, &logits);
        let work = upload_f32(&mut gpu, &logits);
        let idx = upload_i32(&mut gpu, &[0; 8]);
        let w = upload_f32(&mut gpu, &[0.0; 8]);
        let _ = &src;
        ab(
            &mut gpu,
            "decode router (round + wave64 router + round vs bf16rt)",
            &mut |g, _| {
                g.bf16_round_trip_f32(&work).unwrap();
                g.moe_router_softmax_topk_k8_wave64(&work, &idx, &w, N_EXP, true)
                    .unwrap();
                g.bf16_round_trip_f32(&w).unwrap();
            },
            &mut |g, _| {
                g.moe_router_softmax_topk_k8_wave64_bf16rt(&work, &idx, &w, N_EXP, true)
                    .unwrap();
            },
        );
    }
    // Verify router (3 rows).
    for rows in [3usize, 8] {
        let logits = router_rows(rows, 0xBE_0002, N_EXP);
        let scores = upload_f32(&mut gpu, &logits);
        let idx = upload_i32(&mut gpu, &vec![0; 8 * 4096]);
        let w = upload_f32(&mut gpu, &vec![0.0; 8 * 4096]);
        ab(
            &mut gpu,
            &format!("verify router rows={rows} (round scores + wave router + round whole weights buffer vs bf16rt)"),
            &mut |g, _| {
                g.bf16_round_trip_f32(&scores).unwrap();
                g.moe_router_softmax_topk_k8_multirow_prefill(&scores, &idx, &w, N_EXP, true, rows)
                    .unwrap();
                g.bf16_round_trip_f32(&w).unwrap();
            },
            &mut |g, _| {
                g.moe_router_softmax_topk_k8_multirow_prefill_bf16rt(
                    &scores, &idx, &w, N_EXP, true, rows,
                )
                .unwrap();
            },
        );
    }
    // Shared selector / gate / up: three single-tensor round trips that the activation makes redundant.
    {
        let a = upload_f32(&mut gpu, &vec![1.2345f32; 1]);
        let b = upload_f32(&mut gpu, &vec![0.4321f32; 512]);
        let c = upload_f32(&mut gpu, &vec![0.9876f32; 512]);
        ab(
            &mut gpu,
            "shared selector/gate/up (3 round trips vs none)",
            &mut |g, _| {
                g.bf16_round_trip_f32(&a).unwrap();
                g.bf16_round_trip_f32(&b).unwrap();
                g.bf16_round_trip_f32(&c).unwrap();
            },
            &mut |_g, _| {},
        );
    }
    // Routed gate/up: 64 distinct experts rotated so each iteration reads cold weights.
    {
        const K_TOP: usize = 8;
        const MI: usize = 512;
        const HIDDEN: usize = 2048;
        const M: usize = 2 * MI;
        let mut keep: Vec<GpuTensor> = Vec::new();
        let mut ptrs = vec![0u64; N_EXP];
        for e in 0..N_EXP {
            let t = upload_u8(
                &mut gpu,
                &synth_qt44_rows(0x7700_0000 + e as u64, M, HIDDEN),
            );
            ptrs[e] = t.buf.as_ptr() as u64;
            keep.push(t);
        }
        let expert_ptrs = upload_u64(&mut gpu, &ptrs);
        let mut rng = Lcg(0x6A7E_BEEF);
        let x: Vec<f32> = (0..HIDDEN).map(|_| rng.f32_signed()).collect();
        let x_t = upload_f32(&mut gpu, &x);
        // 32 route tables, each 8 distinct experts; iteration i uses table i % 32.
        let tables: Vec<GpuTensor> = (0..32)
            .map(|t| {
                let ids: Vec<i32> = (0..K_TOP).map(|s| ((t * 8 + s) % N_EXP) as i32).collect();
                upload_i32(&mut gpu, &ids)
            })
            .collect();
        let g = upload_f32(&mut gpu, &vec![0.0; K_TOP * MI]);
        let u = upload_f32(&mut gpu, &vec![0.0; K_TOP * MI]);
        ab(
            &mut gpu,
            "routed gate/up (gate_up + 2 round trips vs bf16rt)",
            &mut |gpu, i| {
                gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed(
                    &expert_ptrs,
                    &tables[i % 32],
                    &x_t,
                    &g,
                    &u,
                    M,
                    HIDDEN,
                )
                .unwrap();
                gpu.bf16_round_trip_f32(&g).unwrap();
                gpu.bf16_round_trip_f32(&u).unwrap();
            },
            &mut |gpu, i| {
                gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt(
                    &expert_ptrs,
                    &tables[i % 32],
                    &x_t,
                    &g,
                    &u,
                    M,
                    HIDDEN,
                )
                .unwrap();
            },
        );
        drop(keep);
    }
}

// ---------------------------------------------------------------------------
// Exact gfx1151: the wave64 exact router twins (decode, verify window) and the routed gate/up twin.
// ---------------------------------------------------------------------------

fn gfx1151_or_skip(gpu: &Gpu) -> bool {
    if !gpu.arch_caps.is_gfx1151() {
        eprintln!("SKIP — requires exact gfx1151.");
        return false;
    }
    true
}

#[test]
#[ignore = "needs an exact gfx1151 GPU"]
fn wave64_exact_router_bf16rt_matches_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1151_or_skip(&gpu) {
        return;
    }
    const N_EXP: usize = 256;
    const K: usize = 8;
    let mut total = 0usize;
    let mut differs_plain = 0usize;
    for trial in 0..48u64 {
        let logits = router_rows(1, 0xB16_1151 + trial, N_EXP);
        for norm in [true, false] {
            // Chain oracle: round the logits row, the plain exact router, round the eight weights.
            let chain_logits = upload_f32(&mut gpu, &logits);
            let chain_idx = upload_i32(&mut gpu, &[-7; K]);
            let chain_w = upload_f32(&mut gpu, &[f32::from_bits(CANARY); K + 8]);
            gpu.bf16_round_trip_f32(&chain_logits)
                .expect("round logits");
            gpu.moe_router_softmax_topk_k8_wave64_exact(
                &chain_logits,
                &chain_idx,
                &chain_w,
                N_EXP,
                norm,
            )
            .expect("plain exact router");
            let head = download_f32_vec(&gpu, &chain_w, K);
            let w_head = upload_f32(&mut gpu, &head);
            gpu.bf16_round_trip_f32(&w_head).expect("round weights");
            let want_w = download_words(&gpu, &w_head, K);
            let want_i = download_words(&gpu, &chain_idx, K);

            // Negative control: the plain exact router on the unrounded logits.
            let plain_logits = upload_f32(&mut gpu, &logits);
            let plain_idx = upload_i32(&mut gpu, &[-7; K]);
            let plain_w = upload_f32(&mut gpu, &[f32::from_bits(CANARY); K + 8]);
            gpu.moe_router_softmax_topk_k8_wave64_exact(
                &plain_logits,
                &plain_idx,
                &plain_w,
                N_EXP,
                norm,
            )
            .expect("plain exact router, unrounded");
            let plain_words = download_words(&gpu, &plain_w, K);
            let plain_idx_words = download_words(&gpu, &plain_idx, K);

            let cand_logits = upload_f32(&mut gpu, &logits);
            let cand_idx = upload_i32(&mut gpu, &[-7; K]);
            let cand_w = upload_f32(&mut gpu, &[f32::from_bits(CANARY); K + 8]);
            gpu.moe_router_softmax_topk_k8_wave64_exact_bf16rt(
                &cand_logits,
                &cand_idx,
                &cand_w,
                N_EXP,
                norm,
            )
            .expect("bf16rt exact router");
            gpu.hip.device_synchronize().expect("sync");
            let got_w_all = download_words(&gpu, &cand_w, K + 8);
            let got_i = download_words(&gpu, &cand_idx, K);
            let cand_logit_words = download_words(&gpu, &cand_logits, N_EXP);
            let logit_words: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();

            assert!(
                got_w_all[K..].iter().all(|w| *w == CANARY),
                "trial {trial}: router wrote past topk_w[8]"
            );
            assert_eq!(
                mismatches(&cand_logit_words, &logit_words),
                0,
                "trial {trial}: the fused router modified its logits input"
            );
            assert_eq!(
                mismatches(&got_w_all[..K], &want_w) + mismatches(&got_i, &want_i),
                0,
                "trial {trial} norm={norm}: fused exact router != chain"
            );
            differs_plain +=
                mismatches(&plain_words, &want_w) + mismatches(&plain_idx_words, &want_i);
            total += K * 2;
        }
    }
    eprintln!(
        "wave64 exact bf16rt: {total} words equal the chain; the unrounded plain router differs from it in {differs_plain} words"
    );
    assert!(
        differs_plain > 0,
        "negative control blind: BF16 rounding never changed a router output"
    );
}

/// Per-expert ascending slot lists of a route + scatter output (the padding rows dropped), the
/// comparison that is order-independent inside one expert's bucket.
fn bucket_sets(out: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let offsets = &out[3];
    let sorted = &out[4];
    (0..256)
        .map(|e| {
            let mut members: Vec<u32> = sorted[offsets[e] as usize..offsets[e + 1] as usize]
                .iter()
                .copied()
                .filter(|v| *v != u32::MAX)
                .collect();
            members.sort_unstable();
            members
        })
        .collect()
}

#[test]
#[ignore = "needs an exact gfx1151 GPU"]
fn route_scatter_wave64_exact_matches_per_row_chain_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1151_or_skip(&gpu) {
        return;
    }
    const N_EXP: usize = 256;
    const BLOCK_M: usize = 16;
    let mut total = 0usize;
    let mut differs_plain = 0usize;
    for rows in 1..=8usize {
        let m_total_max = rows * 8 + N_EXP * BLOCK_M;
        for trial in 0..10u64 {
            let logits = router_rows(rows, 0xB0_1151 + trial * 811 + rows as u64, N_EXP);
            for norm in [true, false] {
                for bf16rt in [false, true] {
                    // The chain the verify window launches on gfx1151: (round the logits,) one
                    // exact router launch per row, the scatter, (round the weights).
                    let chain_scores = upload_f32(&mut gpu, &logits);
                    let chain = RouteScatterOut::new(&mut gpu, rows, m_total_max, BLOCK_M);
                    if bf16rt {
                        gpu.bf16_round_trip_f32(&chain_scores)
                            .expect("round logits");
                    }
                    for r in 0..rows {
                        let s_row = chain_scores.sub_offset(r * N_EXP, N_EXP);
                        let i_row = chain.idx.sub_offset(r * 8, 8);
                        let w_row = chain.w.sub_offset(r * 8, 8);
                        gpu.moe_router_softmax_topk_k8_wave64_exact(
                            &s_row, &i_row, &w_row, N_EXP, norm,
                        )
                        .expect("per-row exact router");
                    }
                    gpu.moe_scatter_fused_k8(
                        &chain.idx,
                        &chain.counts,
                        &chain.offsets,
                        &chain.sorted,
                        &chain.tiles,
                        &chain.inverse,
                        rows * 8,
                        N_EXP,
                        m_total_max,
                        BLOCK_M,
                    )
                    .expect("scatter");
                    if bf16rt {
                        gpu.bf16_round_trip_f32(&chain.w).expect("round weights");
                    }
                    let want = chain.download(&gpu);

                    let cand_scores = upload_f32(&mut gpu, &logits);
                    let cand = RouteScatterOut::new(&mut gpu, rows, m_total_max, BLOCK_M);
                    let launch = if bf16rt {
                        Gpu::moe_route_scatter_k8_wave64_exact_bf16rt
                    } else {
                        Gpu::moe_route_scatter_k8_wave64_exact
                    };
                    let launched = launch(
                        &mut gpu,
                        &cand_scores,
                        &cand.idx,
                        &cand.w,
                        rows,
                        norm,
                        &cand.counts,
                        &cand.offsets,
                        &cand.sorted,
                        &cand.tiles,
                        &cand.inverse,
                        N_EXP,
                        8,
                        m_total_max,
                        BLOCK_M,
                    )
                    .expect("fused launch");
                    assert!(launched, "rows {rows}: fused launch not admitted");
                    gpu.hip.device_synchronize().expect("sync");
                    let got = cand.download(&gpu);
                    let got_scores = download_words(&gpu, &cand_scores, rows * N_EXP);
                    let in_words: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
                    if bf16rt {
                        assert_eq!(
                            mismatches(&got_scores, &in_words),
                            0,
                            "rows {rows}: the fused launch modified its logits input"
                        );
                    }

                    // Word for word: the router outputs, counts, offsets and tile ids.
                    for (i, name) in [
                        (0usize, "topk_idx"),
                        (1, "topk_w"),
                        (2, "expert_token_counts"),
                        (3, "expert_offsets"),
                        (5, "expert_tile_ids"),
                    ] {
                        assert_eq!(
                            mismatches(&got[i], &want[i]),
                            0,
                            "rows {rows} trial {trial} norm={norm} bf16rt={bf16rt}: {name} != chain"
                        );
                        total += got[i].len();
                    }
                    // Buckets as sets (the chain's atomic fill leaves the order inside one expert's
                    // bucket to wave arrival), ascending in the fused launch, and the inverse
                    // permutation inverts the sorted table.
                    let (want_sets, got_sets) = (bucket_sets(&want), bucket_sets(&got));
                    assert_eq!(
                        want_sets, got_sets,
                        "rows {rows} trial {trial} norm={norm} bf16rt={bf16rt}: buckets != chain"
                    );
                    for e in 0..N_EXP {
                        let (lo, hi) = (got[3][e] as usize, got[3][e + 1] as usize);
                        let live: Vec<u32> = got[4][lo..hi]
                            .iter()
                            .copied()
                            .filter(|v| *v != u32::MAX)
                            .collect();
                        assert!(
                            live.windows(2).all(|w| w[0] < w[1]),
                            "rows {rows}: expert {e} bucket not ascending: {live:?}"
                        );
                    }
                    for s in 0..rows * 8 {
                        let p = got[6][s] as usize;
                        assert_eq!(
                            got[4][p] as usize, s,
                            "rows {rows}: inverse_perm[{s}] does not invert sorted_slot_index"
                        );
                    }

                    // Negative control: the plain fused launch on unrounded logits, no rounds,
                    // must differ from the rounded chain.
                    if bf16rt {
                        let plain_scores = upload_f32(&mut gpu, &logits);
                        let plain = RouteScatterOut::new(&mut gpu, rows, m_total_max, BLOCK_M);
                        let launched = gpu
                            .moe_route_scatter_k8_wave64_exact(
                                &plain_scores,
                                &plain.idx,
                                &plain.w,
                                rows,
                                norm,
                                &plain.counts,
                                &plain.offsets,
                                &plain.sorted,
                                &plain.tiles,
                                &plain.inverse,
                                N_EXP,
                                8,
                                m_total_max,
                                BLOCK_M,
                            )
                            .expect("plain fused launch");
                        assert!(launched);
                        let plain_out = plain.download(&gpu);
                        differs_plain += mismatches(&plain_out[0], &want[0])
                            + mismatches(&plain_out[1], &want[1]);
                    }
                }
            }
        }
    }
    eprintln!(
        "route+scatter wave64 exact: {total} words equal the per-row chain; the unrounded plain launch differs from the rounded chain in {differs_plain} topk words"
    );
    assert!(
        differs_plain > 0,
        "negative control blind: BF16 rounding never changed a routed index or weight"
    );
}

#[test]
#[ignore = "needs an exact gfx1151 GPU"]
fn mq4v2_gate_up_bf16rt_matches_chain_gfx1151_hw() {
    let mut gpu = Gpu::init().expect("GPU required");
    if !gfx1151_or_skip(&gpu) {
        return;
    }
    // gfx1151 has no no-LDS arm: M = 1024 and M = 512 both take the LDS-staged kernel.
    for mi in [512usize, 256] {
        gate_up_bf16rt_matches_chain(&mut gpu, mi);
    }
}
