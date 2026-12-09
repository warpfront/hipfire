// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte oracle and event timing of the fused E256/top-8 router + grouped scatter launch
//! (`Gpu::moe_route_scatter_k8_wave`, symbol `moe_route_scatter_k8_wave`, exact gfx1201;
//! `Gpu::moe_route_scatter_k8_wave64_exact`, symbol `moe_route_scatter_k8_wave64_exact`, exact
//! gfx1151; 1..=8 rows: the Qwen4 35B-A3B verify window) against the incumbent chain of the arch:
//! `Gpu::moe_router_softmax_topk_k8_multirow_prefill` + `Gpu::moe_scatter_fused_k8` on gfx1201,
//! one `Gpu::moe_router_softmax_topk_k8_wave64_exact` launch per row + `Gpu::moe_scatter_fused_k8`
//! on gfx1151.
//!
//! Per rows 1..=8 x norm {false, true} x input variant x seed, on identical logits and
//! sentinel-filled outputs: `topk_idx`, `topk_w`, `expert_token_counts`, `expert_offsets`,
//! `expert_tile_ids` are compared by raw bit pattern over their whole extent (padding included).
//! `sorted_slot_index` / `inverse_perm` are compared as the bucket SET (the incumbent's atomic
//! fill leaves the order inside one expert's bucket to wave arrival order): every sorted row of an
//! expert holds exactly the slots routed to it, the padding rows are -1, `inverse_perm` inverts
//! `sorted_slot_index`, and the fused launch's buckets are ascending in slot order (its ORDERED
//! fill). The fused launch is run twice per case and its two outputs must be bit-identical.
//!
//! Negative controls: a copy of the fused output with one `topk_w` bit flipped, one tile id
//! flipped, two `sorted_slot_index` entries swapped between buckets, or one `inverse_perm` bit
//! flipped must be flagged by the same comparator.
//!
//! Timing: event-timed median over 200 reps (20 warmups) of the chain and of the fused launch on
//! the random case at rows 2, 3 and 8, outputs rewritten every rep.
//!
//! Output: one JSON object per line; the last carries `all_byte_identical`. Exit 0 all pass,
//! 1 mismatch, 2 unusable device.
//!
//! `cargo run --release -p rdna-compute --features lab --example moe_route_scatter_k8_oracle`

use rdna_compute::{Gpu, GpuTensor};

const N_EXP: usize = 256;
const TOP_K: usize = 8;
const BLOCK_M: usize = 16;
const SENTINEL: u32 = 0xdead_beef;
const WARMUPS: usize = 20;
const REPS: usize = 200;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const VARIANTS: [&str; 5] = ["random", "allzero", "tie_heavy", "hot_experts", "extreme"];

fn make_logits(variant: &str, rows: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(0x1234_5678_9abc_def0 ^ ((rows as u64) << 32) ^ seed);
    let mut out = Vec::with_capacity(rows * N_EXP);
    for _ in 0..rows {
        match variant {
            "random" => out.extend((0..N_EXP).map(|_| rng.unit() * 24.0 - 12.0)),
            "allzero" => out.extend(std::iter::repeat_n(0.0, N_EXP)),
            "tie_heavy" => out.extend((0..N_EXP).map(|_| [3.0, 3.0, 2.0, 1.0, 0.0][rng.below(5)])),
            // Every row boosts the same 10 experts: buckets of up to `rows` slots.
            "hot_experts" => out.extend((0..N_EXP).map(|e| {
                let base = rng.unit() * 2.0;
                if e % 25 == 3 {
                    base + 9.0
                } else {
                    base
                }
            })),
            // Large dynamic range, negative maxima.
            _ => out.extend((0..N_EXP).map(|_| rng.unit() * 160.0 - 200.0)),
        }
    }
    out
}

struct Tables {
    idx: Vec<u32>,
    w: Vec<u32>,
    counts: Vec<u32>,
    offsets: Vec<u32>,
    sorted: Vec<u32>,
    tiles: Vec<u32>,
    inverse: Vec<u32>,
}

impl Tables {
    fn copy(&self) -> Tables {
        Tables {
            idx: self.idx.clone(),
            w: self.w.clone(),
            counts: self.counts.clone(),
            offsets: self.offsets.clone(),
            sorted: self.sorted.clone(),
            tiles: self.tiles.clone(),
            inverse: self.inverse.clone(),
        }
    }
}

struct Buffers {
    idx: GpuTensor,
    w: GpuTensor,
    counts: GpuTensor,
    offsets: GpuTensor,
    sorted: GpuTensor,
    tiles: GpuTensor,
    inverse: GpuTensor,
}

fn sentinel(gpu: &mut Gpu, n: usize) -> GpuTensor {
    gpu.upload_f32(&vec![f32::from_bits(SENTINEL); n], &[n])
        .expect("sentinel")
}

fn buffers(gpu: &mut Gpu, rows: usize, m_total_max: usize) -> Buffers {
    Buffers {
        idx: sentinel(gpu, rows * TOP_K),
        w: sentinel(gpu, rows * TOP_K),
        counts: sentinel(gpu, N_EXP),
        offsets: sentinel(gpu, N_EXP + 1),
        sorted: sentinel(gpu, m_total_max),
        tiles: sentinel(gpu, m_total_max / BLOCK_M),
        inverse: sentinel(gpu, rows * TOP_K),
    }
}

fn free(gpu: &mut Gpu, b: Buffers) {
    for t in [
        b.idx, b.w, b.counts, b.offsets, b.sorted, b.tiles, b.inverse,
    ] {
        gpu.free_tensor(t).expect("free");
    }
}

fn read(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.download_f32(t)
        .expect("download")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn download(gpu: &Gpu, b: &Buffers) -> Tables {
    Tables {
        idx: read(gpu, &b.idx),
        w: read(gpu, &b.w),
        counts: read(gpu, &b.counts),
        offsets: read(gpu, &b.offsets),
        sorted: read(gpu, &b.sorted),
        tiles: read(gpu, &b.tiles),
        inverse: read(gpu, &b.inverse),
    }
}

/// The incumbent router of the arch: the wave-per-row multirow router on exact gfx1201, one
/// `moe_router_softmax_topk_k8_wave64_exact` launch per row on exact gfx1151 (what the verify
/// window launches there).
fn router_chain(gpu: &mut Gpu, logits: &GpuTensor, b: &Buffers, rows: usize, norm: bool) {
    if gpu.arch == "gfx1151" {
        for r in 0..rows {
            let l = logits.sub_offset(r * N_EXP, N_EXP);
            let i = b.idx.sub_offset(r * TOP_K, TOP_K);
            let w = b.w.sub_offset(r * TOP_K, TOP_K);
            gpu.moe_router_softmax_topk_k8_wave64_exact(&l, &i, &w, N_EXP, norm)
                .expect("wave64 exact router");
        }
    } else {
        gpu.moe_router_softmax_topk_k8_multirow_prefill(logits, &b.idx, &b.w, N_EXP, norm, rows)
            .expect("multirow router");
    }
}

fn chain(gpu: &mut Gpu, logits: &GpuTensor, b: &Buffers, rows: usize, m_total_max: usize) {
    router_chain(gpu, logits, b, rows, true);
    scatter(gpu, b, rows, m_total_max);
}

fn scatter(gpu: &mut Gpu, b: &Buffers, rows: usize, m_total_max: usize) {
    gpu.moe_scatter_fused_k8(
        &b.idx,
        &b.counts,
        &b.offsets,
        &b.sorted,
        &b.tiles,
        &b.inverse,
        rows * TOP_K,
        N_EXP,
        m_total_max,
        BLOCK_M,
    )
    .expect("scatter");
}

fn chain_norm(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    b: &Buffers,
    rows: usize,
    norm: bool,
    m_total_max: usize,
) {
    router_chain(gpu, logits, b, rows, norm);
    scatter(gpu, b, rows, m_total_max);
}

fn fused(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    b: &Buffers,
    rows: usize,
    norm: bool,
    m_total_max: usize,
) {
    let launch = if gpu.arch == "gfx1151" {
        Gpu::moe_route_scatter_k8_wave64_exact
    } else {
        Gpu::moe_route_scatter_k8_wave
    };
    let launched = launch(
        gpu,
        logits,
        &b.idx,
        &b.w,
        rows,
        norm,
        &b.counts,
        &b.offsets,
        &b.sorted,
        &b.tiles,
        &b.inverse,
        N_EXP,
        TOP_K,
        m_total_max,
        BLOCK_M,
    )
    .expect("fused launch");
    assert!(launched, "fused launch not admitted at rows={rows}");
}

/// The first violated property of `got` against the incumbent `want`, or None.
fn compare(want: &Tables, got: &Tables, rows: usize, m_total_max: usize) -> Option<String> {
    for (name, a, b) in [
        ("topk_idx", &want.idx, &got.idx),
        ("topk_w", &want.w, &got.w),
        ("expert_token_counts", &want.counts, &got.counts),
        ("expert_offsets", &want.offsets, &got.offsets),
        ("expert_tile_ids", &want.tiles, &got.tiles),
    ] {
        if a != b {
            let at = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(0);
            return Some(format!(
                "{name}[{at}]: want {:#010x} got {:#010x}",
                a[at], b[at]
            ));
        }
    }
    let slots = rows * TOP_K;
    let total = got.offsets[N_EXP] as usize;
    if total > m_total_max {
        return Some(format!("offsets[E]={total} > m_total_max"));
    }
    for (label, t) in [("want", want), ("got", got)] {
        let mut seen = vec![false; slots];
        for e in 0..N_EXP {
            let (lo, hi) = (t.offsets[e] as usize, t.offsets[e + 1] as usize);
            let mut members = Vec::new();
            for p in lo..hi {
                let v = t.sorted[p];
                if v == u32::MAX {
                    continue;
                }
                let s = v as usize;
                if s >= slots || t.idx[s] as usize != e {
                    return Some(format!("{label}: sorted[{p}]={v} not routed to expert {e}"));
                }
                if seen[s] {
                    return Some(format!("{label}: slot {s} placed twice"));
                }
                seen[s] = true;
                if t.inverse[s] as usize != p {
                    return Some(format!(
                        "{label}: inverse_perm[{s}]={} != {p}",
                        t.inverse[s]
                    ));
                }
                members.push(s);
            }
            let routed = (0..slots).filter(|&s| t.idx[s] as usize == e).count();
            if members.len() != routed {
                return Some(format!(
                    "{label}: expert {e} holds {} of {routed} slots",
                    members.len()
                ));
            }
            if label == "got" && members.windows(2).any(|w| w[0] > w[1]) {
                return Some(format!("got: expert {e} bucket not ascending: {members:?}"));
            }
        }
        if let Some(s) = seen.iter().position(|&x| !x) {
            return Some(format!("{label}: slot {s} unplaced"));
        }
    }
    // The padding rows inside M_total are -1 on both sides.
    for p in 0..total {
        if (want.sorted[p] == u32::MAX) != (got.sorted[p] == u32::MAX) {
            return Some(format!("padding row {p} differs"));
        }
    }
    None
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0
}

fn time_us(gpu: &mut Gpu, run: &mut dyn FnMut(&mut Gpu)) -> f64 {
    let start = gpu.hip.event_create().expect("event");
    let stop = gpu.hip.event_create().expect("event");
    let mut samples = Vec::with_capacity(REPS);
    for rep in 0..WARMUPS + REPS {
        gpu.hip
            .event_record(&start, gpu.active_stream.as_ref())
            .expect("record");
        run(gpu);
        gpu.hip
            .event_record(&stop, gpu.active_stream.as_ref())
            .expect("record");
        gpu.hip.event_synchronize(&stop).expect("sync");
        let ms = gpu.hip.event_elapsed_ms(&start, &stop).expect("elapsed");
        if rep >= WARMUPS {
            samples.push(f64::from(ms) * 1_000.0);
        }
    }
    gpu.hip.event_destroy(start).expect("destroy");
    gpu.hip.event_destroy(stop).expect("destroy");
    median(samples)
}

fn main() {
    let mut gpu = Gpu::init().expect("GPU init");
    if gpu.arch != "gfx1201" && gpu.arch != "gfx1151" {
        eprintln!(
            "REJECT: moe_route_scatter_k8_oracle needs exact gfx1201 or gfx1151, got {}",
            gpu.arch
        );
        std::process::exit(2);
    }
    let mut comparisons = 0usize;
    let mut failures = 0usize;
    let mut first: Option<String> = None;
    for rows in 1..=8usize {
        let m_total_max = rows * TOP_K + N_EXP * BLOCK_M;
        for variant in VARIANTS {
            for seed in 0..6u64 {
                let host = make_logits(variant, rows, seed);
                let logits = gpu.upload_f32(&host, &[rows, N_EXP]).expect("logits");
                for norm in [false, true] {
                    let inc = buffers(&mut gpu, rows, m_total_max);
                    let fus = buffers(&mut gpu, rows, m_total_max);
                    let fus2 = buffers(&mut gpu, rows, m_total_max);
                    chain_norm(&mut gpu, &logits, &inc, rows, norm, m_total_max);
                    fused(&mut gpu, &logits, &fus, rows, norm, m_total_max);
                    fused(&mut gpu, &logits, &fus2, rows, norm, m_total_max);
                    let want = download(&gpu, &inc);
                    let got = download(&gpu, &fus);
                    let again = download(&gpu, &fus2);
                    comparisons += 2;
                    let tag = format!("rows={rows} variant={variant} seed={seed} norm={norm}");
                    if let Some(why) = compare(&want, &got, rows, m_total_max) {
                        failures += 1;
                        first.get_or_insert(format!("{tag}: {why}"));
                    }
                    let same = got.sorted == again.sorted
                        && got.inverse == again.inverse
                        && got.tiles == again.tiles
                        && got.idx == again.idx
                        && got.w == again.w;
                    if !same {
                        failures += 1;
                        first.get_or_insert(format!("{tag}: fused run not repeatable"));
                    }
                    for b in [inc, fus, fus2] {
                        free(&mut gpu, b);
                    }
                }
                gpu.free_tensor(logits).expect("free");
            }
        }
        println!("{{\"rows\":{rows},\"comparisons\":{comparisons},\"failures\":{failures}}}");
    }

    // Negative controls: the comparator must flag each planted defect.
    let rows = 3;
    let m_total_max = rows * TOP_K + N_EXP * BLOCK_M;
    let host = make_logits("random", rows, 99);
    let logits = gpu.upload_f32(&host, &[rows, N_EXP]).expect("logits");
    let inc = buffers(&mut gpu, rows, m_total_max);
    let fus = buffers(&mut gpu, rows, m_total_max);
    chain(&mut gpu, &logits, &inc, rows, m_total_max);
    fused(&mut gpu, &logits, &fus, rows, true, m_total_max);
    let want = download(&gpu, &inc);
    let good = download(&gpu, &fus);
    assert!(compare(&want, &good, rows, m_total_max).is_none());
    let mut weight = good.copy();
    weight.w[0] ^= 1;
    let mut tile = good.copy();
    tile.tiles[0] ^= 1;
    let mut swap = good.copy();
    let live: Vec<usize> = (0..swap.sorted.len())
        .filter(|&p| swap.sorted[p] < 64)
        .collect();
    let (a, b) = (live[0], live[live.len() - 1]);
    swap.sorted.swap(a, b);
    let mut inverse = good.copy();
    inverse.inverse[0] ^= 1;
    let mut controls_flagged = 0usize;
    for (label, t) in [
        ("weight_bit", &weight),
        ("tile_id", &tile),
        ("sorted_swap", &swap),
        ("inverse", &inverse),
    ] {
        let flagged = compare(&want, t, rows, m_total_max).is_some();
        println!("{{\"negative_control\":\"{label}\",\"flagged\":{flagged}}}");
        controls_flagged += usize::from(flagged);
    }
    free(&mut gpu, inc);
    free(&mut gpu, fus);
    gpu.free_tensor(logits).expect("free");

    // Timing on the verify-window shapes, outputs rewritten every rep.
    for rows in [2usize, 3, 8] {
        let m_total_max = rows * TOP_K + N_EXP * BLOCK_M;
        let host = make_logits("random", rows, 7);
        let logits = gpu.upload_f32(&host, &[rows, N_EXP]).expect("logits");
        let b = buffers(&mut gpu, rows, m_total_max);
        let c = time_us(&mut gpu, &mut |g| chain(g, &logits, &b, rows, m_total_max));
        let f = time_us(&mut gpu, &mut |g| {
            fused(g, &logits, &b, rows, true, m_total_max)
        });
        println!(
            "{{\"timing\":true,\"rows\":{rows},\"median_us\":{{\"chain_router_plus_scatter\":{c:.3},\"fused\":{f:.3}}},\"saved_us\":{:.3},\"warmups\":{WARMUPS},\"reps\":{REPS}}}",
            c - f
        );
        free(&mut gpu, b);
        gpu.free_tensor(logits).expect("free");
    }

    let all_byte_identical = failures == 0 && controls_flagged == 4;
    let first = first.unwrap_or_else(|| "null".into());
    println!(
        "{{\"summary\":true,\"all_byte_identical\":{all_byte_identical},\"comparisons\":{comparisons},\"failures\":{failures},\"negative_controls_flagged\":{controls_flagged},\"first_mismatch\":{first:?}}}"
    );
    if !all_byte_identical {
        std::process::exit(1);
    }
}
