// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R9 W8 oracle (exact gfx1201, R9700): both owned route-row closures (the split pair and the guarded fused row)
//! against the incumbent fused route row on
//! the REAL frozen decode operands, every one of the 48 occurrences of every replayed token.
//!
//! The real one-row decode body is collected in plan mode (`Gpu::with_plan_sink`, nothing runs) and
//! then executed launch by launch in plan order (`Gpu::launch_kernel_blob`: the same kernel, grid,
//! block, LDS and exact kernarg bytes the ordinary step launches). At every
//! `inkling2_fz_route_row_f32` launch the operands it is about to read (router logits, correction
//! bias, normed FFN row, the layer's per-expert AWQ pointer table) are cloned into fresh tensors
//! and routed through BOTH the incumbent launcher and the owned pair (`Gpu::inkling2_fz_route_row_owned`)
//! with poisoned outputs; the real launch then runs and its own outputs are read back too. The
//! incumbent clone run, the owned run and the real launch's outputs and A8 sidecar must agree
//! byte for byte. Finally the replayed step's logits are compared bitwise with the logits of the
//! ordinary `forward_decode_frozen` of the same positions from the same prefix (so the replay is
//! itself shown faithful, and the clone runs are shown not to perturb the step).
//!
//! ```sh
//! INKLING2_MQ4=.../typed-xts.hfq HIPFIRE_GRAPH=0 INKLING2_KV=f16|q8 \
//!   M4B2_CASES=c2053:127,c2053:2051,c4100:4098,c8200:8198 M4B2_STEPS=2 \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test r9_route_row_own_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact route_row_owned_on_real_decode_operands
//! ```

#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use std::ffi::c_void;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    enqueue_decode_body, ensure_decode_arena, finish_decode_step, forward_decode_frozen,
    forward_prefill_gpu, plan_decode_step, stage_decode_input, Inkling2KvCodec, PrefillLogits,
};
use oracle::{load_kv, reset, tokens};
use rdna_compute::inkling2_fuse_row::{Inkling2FzRouteRow, INKLING2_FZ_ROUTE_ROW};
use rdna_compute::plan_sink::{PlanSink, PlannedKernel, PlannedOp};
use rdna_compute::{Gpu, GpuTensor};

const POISON: u8 = 0xA5;

fn dtoh(gpu: &Gpu, ptr: u64, bytes: usize) -> Vec<u8> {
    // SAFETY: `ptr` is live device memory of at least `bytes` bytes (an operand of the launch the
    // plan holds); the borrowed wrapper neither owns nor frees it.
    let buf = unsafe { hip_bridge::DeviceBuffer::from_raw(ptr as usize as *mut c_void, bytes) };
    let mut v = vec![0u8; bytes];
    gpu.hip.memcpy_dtoh(&mut v, &buf).expect("dtoh");
    v
}

fn poison(gpu: &Gpu, ptr: *mut c_void, bytes: usize) {
    // SAFETY: as in `dtoh`.
    let buf = unsafe { hip_bridge::DeviceBuffer::from_raw(ptr, bytes) };
    gpu.hip.memset(&buf, POISON as i32, bytes).expect("poison");
}

fn word(k: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(k[i..i + 4].try_into().unwrap())
}

fn ptr_at(k: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(k[i..i + 8].try_into().unwrap())
}

/// Outputs of one route-row run, exact live extents.
#[derive(Clone, PartialEq, Debug, Default)]
struct Out {
    idx: Vec<u8>,
    w: Vec<u8>,
    counts: Vec<u8>,
    offsets: Vec<u8>,
    sorted: Vec<u8>,
    tiles: Vec<u8>,
    inverse: Vec<u8>,
    xq: Vec<u8>,
}

impl Out {
    fn parts(&self) -> [(&'static str, &Vec<u8>); 8] {
        [
            ("topk_idx", &self.idx),
            ("topk_w", &self.w),
            ("counts", &self.counts),
            ("offsets", &self.offsets),
            ("sorted", &self.sorted),
            ("tiles", &self.tiles),
            ("inverse", &self.inverse),
            ("xq", &self.xq),
        ]
    }
    fn bytes(&self) -> usize {
        self.parts().iter().map(|(_, p)| p.len()).sum()
    }
}

fn first_diff(a: &Out, b: &Out) -> Option<String> {
    for ((n, x), (_, y)) in a.parts().into_iter().zip(b.parts()) {
        if x.len() != y.len() {
            return Some(format!("{n}: length {} vs {}", x.len(), y.len()));
        }
        if let Some(i) = (0..x.len()).find(|&i| x[i] != y[i]) {
            return Some(format!("{n}: first differing byte {i}"));
        }
    }
    None
}

/// The operands of one real launch, read back from the device before it runs.
struct Operands {
    ne: usize,
    tk: usize,
    k: usize,
    mt: usize,
    bm: usize,
    eps: f32,
    scale: f32,
    logits: Vec<u8>,
    bias: Option<Vec<u8>>,
    x: Vec<u8>,
    awq_ptrs: Vec<u8>,
    xq_ptr: u64,
    outs: [u64; 7],
}

fn read_operands(gpu: &Gpu, k: &PlannedKernel) -> Operands {
    let a = &k.kernarg;
    assert!(a.len() >= 144, "route row blob {} B", a.len());
    let (ne, tk) = (word(a, 112) as usize, word(a, 116) as usize);
    let (eps, scale) = (f32::from_bits(word(a, 120)), f32::from_bits(word(a, 124)));
    let (kk, mt, bm) = (
        word(a, 128) as usize,
        word(a, 132) as usize,
        word(a, 136) as usize,
    );
    let bias_ptr = ptr_at(a, 8);
    Operands {
        ne,
        tk,
        k: kk,
        mt,
        bm,
        eps,
        scale,
        logits: dtoh(gpu, ptr_at(a, 0), ne * 4),
        bias: (bias_ptr != 0).then(|| dtoh(gpu, bias_ptr, ne * 4)),
        x: dtoh(gpu, ptr_at(a, 72), kk * 4),
        awq_ptrs: dtoh(gpu, ptr_at(a, 80), ne * 8),
        xq_ptr: ptr_at(a, 104),
        outs: [
            ptr_at(a, 16),
            ptr_at(a, 24),
            ptr_at(a, 32),
            ptr_at(a, 40),
            ptr_at(a, 48),
            ptr_at(a, 56),
            ptr_at(a, 64),
        ],
    }
}

/// Real launch outputs, exact extents, after it ran.
fn read_real(gpu: &Gpu, o: &Operands) -> Out {
    let n = |w: usize| w * 4;
    Out {
        idx: dtoh(gpu, o.outs[0], n(o.tk)),
        w: dtoh(gpu, o.outs[1], n(o.tk)),
        counts: dtoh(gpu, o.outs[2], n(o.ne)),
        offsets: dtoh(gpu, o.outs[3], n(o.ne + 1)),
        sorted: dtoh(gpu, o.outs[4], n(o.mt)),
        tiles: dtoh(gpu, o.outs[5], n(o.mt / o.bm)),
        inverse: dtoh(gpu, o.outs[6], n(o.tk)),
        xq: dtoh(gpu, o.xq_ptr, (o.k / 128) * o.tk * 136),
    }
}

fn poisoned(gpu: &mut Gpu, words: usize) -> GpuTensor {
    gpu.upload_raw(&vec![POISON; words * 4], &[words * 4])
        .expect("poisoned tensor")
}

/// Which route-row implementation `clone_run` launches.
#[derive(Clone, Copy)]
enum Mode {
    Incumbent,
    Split,
    Fused,
}

/// One launcher run on clones of the real operands with poisoned outputs.
fn clone_run(gpu: &mut Gpu, o: &Operands, mode: Mode) -> Out {
    let logits = gpu.upload_raw(&o.logits, &[o.logits.len()]).unwrap();
    let bias = o
        .bias
        .as_ref()
        .map(|b| gpu.upload_raw(b, &[b.len()]).unwrap());
    let x = gpu.upload_raw(&o.x, &[o.x.len()]).unwrap();
    let awq = gpu.upload_raw(&o.awq_ptrs, &[o.awq_ptrs.len()]).unwrap();
    let idx = poisoned(gpu, o.tk);
    let w = poisoned(gpu, o.tk);
    let counts = poisoned(gpu, o.ne);
    let offsets = poisoned(gpu, o.ne + 1);
    let sorted = poisoned(gpu, o.mt);
    let tiles = poisoned(gpu, o.mt / o.bm);
    let inverse = poisoned(gpu, o.tk);
    let xq_bytes = (o.k / 128) * o.tk * 136;
    let pre = gpu.reserve_int8_mmq(o.k, o.tk).expect("reserve");
    assert_eq!(
        pre.ptr() as usize as u64,
        o.xq_ptr,
        "the sidecar reservation is not the real launch's region"
    );
    poison(gpu, pre.ptr(), xq_bytes);
    let args = Inkling2FzRouteRow {
        logits: &logits,
        correction_bias: bias.as_ref(),
        eps: o.eps,
        scale: o.scale,
        topk_idx: &idx,
        topk_w: &w,
        counts: &counts,
        offsets: &offsets,
        sorted: &sorted,
        tiles: &tiles,
        inverse: &inverse,
        x: &x,
        awq_ptrs: &awq,
        n_experts: o.ne,
        top_k: o.tk,
        k: o.k,
        m_total_max: o.mt,
        block_m: o.bm,
    };
    let prepared = match mode {
        Mode::Split => gpu.inkling2_fz_route_row_owned(&args).expect("owned"),
        Mode::Fused => gpu.inkling2_fz_route_row_owned_fused(&args).expect("fused"),
        Mode::Incumbent => gpu.inkling2_fz_route_row(&args).expect("incumbent"),
    };
    gpu.hip.device_synchronize().expect("sync");
    let p = gpu
        .int8_mmq_prepared_ptr(&prepared, o.k, o.tk)
        .expect("prepared");
    let live = |gpu: &Gpu, t: &GpuTensor, words: usize| {
        let mut v = gpu.download_raw_bytes(t).expect("dtoh");
        v.truncate(words * 4);
        v
    };
    Out {
        idx: live(gpu, &idx, o.tk),
        w: live(gpu, &w, o.tk),
        counts: live(gpu, &counts, o.ne),
        offsets: live(gpu, &offsets, o.ne + 1),
        sorted: live(gpu, &sorted, o.mt),
        tiles: live(gpu, &tiles, o.mt / o.bm),
        inverse: live(gpu, &inverse, o.tk),
        xq: dtoh(gpu, p as usize as u64, xq_bytes),
    }
}

#[derive(Default)]
struct Stats {
    occurrences: usize,
    bytes: usize,
    control_total: usize,
    control_detected: usize,
    mismatches: Vec<String>,
}

/// One decode step replayed from its plan, with the route-row oracle at every occurrence.
fn replay_step(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tok: u32,
    pos: usize,
    logits: &mut Vec<f32>,
    stats: &mut Stats,
    label: &str,
) {
    ensure_decode_arena(gpu, b).expect("arena");
    let plan = plan_decode_step(b, gpu, pos).expect("plan");
    let mut sink = PlanSink::default();
    let cfg = &b.config;
    let gw = b.gpu_weights.as_ref().unwrap();
    let gs = b.gpu_state.as_mut().unwrap();
    let mut arena = gs.decode_arena.take().unwrap();
    stage_decode_input(gpu, gw, &mut arena, tok, pos as u32).expect("stage");
    gpu.with_plan_sink(&mut sink, |g| {
        enqueue_decode_body(g, cfg, gw, gs, &arena, &plan)
            .map_err(|e| hip_bridge::HipError::new(0, &e))
    })
    .expect("plan collection");
    let mut seen = 0usize;
    let mut prev_inc: Option<Out> = None;
    for (i, op) in sink.ops.iter().enumerate() {
        let PlannedOp::Kernel(k) = op else {
            panic!("{label}: plan op {i} is a copy/fill: the replay is not faithful");
        };
        if k.symbol == INKLING2_FZ_ROUTE_ROW {
            let o = read_operands(gpu, k);
            let inc = clone_run(gpu, &o, Mode::Incumbent);
            let own = clone_run(gpu, &o, Mode::Split);
            let fused = clone_run(gpu, &o, Mode::Fused);
            // The real launch (its own kernarg, its own buffers), then its outputs.
            gpu.launch_kernel_blob(
                &k.symbol,
                k.grid,
                k.block,
                k.dynamic_lds,
                &mut k.kernarg.clone(),
            )
            .expect("real route row launch");
            gpu.hip.device_synchronize().expect("sync");
            let real = read_real(gpu, &o);
            let ctx = format!("{label} visit-occurrence {seen} (plan op {i})");
            if let Some(d) = first_diff(&inc, &own) {
                stats
                    .mismatches
                    .push(format!("{ctx}: owned != incumbent clone: {d}"));
            }
            if let Some(d) = first_diff(&inc, &fused) {
                stats
                    .mismatches
                    .push(format!("{ctx}: fused != incumbent clone: {d}"));
            }
            if let Some(d) = first_diff(&real, &fused) {
                stats
                    .mismatches
                    .push(format!("{ctx}: fused != real launch: {d}"));
            }
            if let Some(d) = first_diff(&real, &own) {
                stats
                    .mismatches
                    .push(format!("{ctx}: owned != real launch: {d}"));
            }
            if let Some(d) = first_diff(&real, &inc) {
                stats
                    .mismatches
                    .push(format!("{ctx}: incumbent clone != real launch: {d}"));
            }
            if let Some(p) = &prev_inc {
                stats.control_total += 2;
                stats.control_detected += usize::from(first_diff(p, &own).is_some());
                stats.control_detected += usize::from(first_diff(p, &fused).is_some());
            }
            prev_inc = Some(inc);
            stats.occurrences += 1;
            stats.bytes += own.bytes();
            seen += 1;
        } else {
            gpu.launch_kernel_blob(
                &k.symbol,
                k.grid,
                k.block,
                k.dynamic_lds,
                &mut k.kernarg.clone(),
            )
            .unwrap_or_else(|e| panic!("{label}: replay of {} failed: {e:?}", k.symbol));
        }
    }
    assert_eq!(seen, 48, "{label}: route-row occurrences per token");
    finish_decode_step(gpu, gs, &arena, pos, logits).expect("finish");
    gs.decode_arena = Some(arena);
}

fn cases() -> Vec<(String, usize, usize)> {
    std::env::var("M4B2_CASES")
        .unwrap_or_else(|_| "c2053:127,c2053:2051,c4100:4098,c8200:8198".into())
        .split(',')
        .map(|c| {
            let (cap, pos) = c.split_once(':').expect("case cap:pos");
            let max_seq: usize = cap.trim_start_matches('c').parse().expect("cap");
            (cap.to_owned(), max_seq, pos.parse().expect("pos"))
        })
        .collect()
}

#[test]
#[ignore = "needs the typed-XTS artifact on an exact gfx1201 card"]
fn route_row_owned_on_real_decode_operands() {
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let steps: usize = std::env::var("M4B2_STEPS")
        .ok()
        .map(|s| s.parse().expect("M4B2_STEPS"))
        .unwrap_or(2);
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch == "gfx1201" && gpu.arch_caps.is_gfx1201(),
        "the R9 route-row oracle runs on exact gfx1201 (the gfx1100 one is m4b2_route_row_own_hw), got {}",
        gpu.arch
    );
    println!("arch {}", gpu.arch);
    let mut stats = Stats::default();
    let mut by_cap: Vec<(String, usize, usize)> = cases();
    by_cap.sort_by_key(|c| c.1);
    let mut i = 0;
    while i < by_cap.len() {
        let max_seq = by_cap[i].1;
        let group: Vec<_> = by_cap[i..]
            .iter()
            .take_while(|c| c.1 == max_seq)
            .cloned()
            .collect();
        i += group.len();
        let mut b = load_kv(&mut gpu, max_seq, codec);
        let toks = tokens(max_seq + 16);
        // Warm: resolve every module and scratch with one real step, then start over.
        reset(&mut b, &mut gpu);
        let mut l = Vec::new();
        forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm");
        for (name, _, p0) in group {
            // Reference: the ordinary frozen steps from a fresh prefix of `p0` tokens.
            let mut reference: Vec<Vec<f32>> = Vec::new();
            reset(&mut b, &mut gpu);
            if p0 > 0 {
                forward_prefill_gpu(&mut b, &mut gpu, &toks[..p0], 0, PrefillLogits::None)
                    .expect("prefill");
            }
            for s in 0..steps {
                let mut l = Vec::new();
                forward_decode_frozen(&mut b, &mut gpu, toks[p0 + s], p0 + s, &mut l)
                    .expect("reference step");
                reference.push(l);
            }
            // Replay with the oracle from the same prefix.
            reset(&mut b, &mut gpu);
            if p0 > 0 {
                forward_prefill_gpu(&mut b, &mut gpu, &toks[..p0], 0, PrefillLogits::None)
                    .expect("prefill");
            }
            for s in 0..steps {
                let mut l = Vec::new();
                let label = format!("{codec:?} {name}:{} step {s}", p0 + s);
                replay_step(
                    &mut b,
                    &mut gpu,
                    toks[p0 + s],
                    p0 + s,
                    &mut l,
                    &mut stats,
                    &label,
                );
                let same = l.len() == reference[s].len()
                    && l.iter()
                        .zip(&reference[s])
                        .all(|(a, r)| a.to_bits() == r.to_bits());
                if !same {
                    stats.mismatches.push(format!(
                        "{label}: replayed logits differ from forward_decode_frozen"
                    ));
                }
            }
            eprintln!(
                "r9 route_row {codec:?} {name} pos {p0}..{}: occurrences so far {}, mismatches {}",
                p0 + steps - 1,
                stats.occurrences,
                stats.mismatches.len()
            );
        }
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
    println!(
        "R9 route_row real-operand oracle {codec:?}: {} occurrences, {} output bytes compared per runner, {} mismatches; positive control (previous occurrence's incumbent vs this owned) detected {}/{}",
        stats.occurrences,
        stats.bytes,
        stats.mismatches.len(),
        stats.control_detected,
        stats.control_total
    );
    for m in &stats.mismatches {
        println!("MISMATCH {m}");
    }
    assert!(
        stats.mismatches.is_empty(),
        "{} mismatches",
        stats.mismatches.len()
    );
    assert!(stats.occurrences >= 48 * steps, "no occurrence compared");
    // Positive control: the oracle is not vacuous. The owned result of one occurrence compared
    // with the incumbent result of the PREVIOUS occurrence (another layer's routing) must differ.
    assert!(stats.control_total > 0, "no control comparison made");
    assert_eq!(
        stats.control_detected, stats.control_total,
        "the comparator missed a wrong-operand control"
    );
}

/// The lab switch on the live load: inside the owned gfx1201 scope the route-row seam collects as the closure the
/// registered tables name (the topk + prod pair by default, the guarded fused row under
/// `HIPFIRE_LAB_INKLING2_OWNED_ROUTE_FUSED=1`), 48 occurrences per step, and the census entries of that
/// closure equal the approved census of the mode; the other closure's symbols never appear. Counts only (the
/// other families are not closed in the R9 scope yet, so the whole-body census is not asserted here).
///
/// ```sh
/// INKLING2_MQ4=.../typed-xts.hfq INKLING2_KV=f16|q8 [HIPFIRE_LAB_INKLING2_OWNED_ROUTE_FUSED=1] \
///   cargo test --release -p hipfire-arch-inkling2 --features lab --test r9_route_row_own_hw -- \
///   --ignored --nocapture --test-threads=1 --exact the_owned_scope_collects_the_route_closure_the_switch_names
/// ```
#[test]
#[ignore = "needs the typed-XTS artifact on an exact gfx1201 card"]
fn the_owned_scope_collects_the_route_closure_the_switch_names() {
    use hipfire_arch_inkling2::owned_program::{approved_census_route, collect_body};
    use rdna_compute::owned_subst::{OwnedArch, RouteRowMode, LAB_ROUTE_ROW_FUSED_ENV};

    hip_bridge::registry::enable_programmatic();
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch == "gfx1201" && gpu.arch_caps.is_gfx1201(),
        "exact gfx1201 only, got {}",
        gpu.arch
    );
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let kv_f16 = codec == Inkling2KvCodec::F16;
    let max_seq = 2112;
    let mut b = load_kv(&mut gpu, max_seq, codec);
    let toks = tokens(max_seq + 16);
    // Warm token: resolves every module of the frozen body.
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm frozen step");
    let tables = gpu.owned_subst_register().expect("owned registration");
    let requested = std::env::var(LAB_ROUTE_ROW_FUSED_ENV).as_deref() == Ok("1");
    let mode = tables.route_row_mode();
    assert_eq!(mode, RouteRowMode::of(OwnedArch::Gfx1201, requested));
    let want = approved_census_route(OwnedArch::Gfx1201, kv_f16, mode);
    let route = [
        "inkling2_fz_route_topk_own_gfx11",
        "inkling2_fz_route_prod_own_gfx11",
        "inkling2_fz_route_row_f32_own_gfx11",
    ];
    for ctx in [128usize, 2048] {
        reset(&mut b, &mut gpu);
        oracle::prefill(&mut b, &mut gpu, &toks[..ctx]);
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        let plan = plan_decode_step(&b, &gpu, ctx).expect("plan");
        let gs = b.gpu_state.as_ref().unwrap();
        let gw = b.gpu_weights.as_ref().unwrap();
        let arena = gs.decode_arena.as_ref().unwrap();
        let ops = collect_body(&mut gpu, &b.config, gw, gs, arena, &plan, tables.clone())
            .unwrap_or_else(|e| panic!("collect at ctx {ctx}: {e}"));
        let count = |sym: &str| {
            ops.iter()
                .filter(|o| matches!(o, PlannedOp::Kernel(k) if k.symbol == sym))
                .count()
        };
        let got = route.map(count);
        println!(
            "R9-ROUTE-MODE {mode:?} codec {} ctx {ctx}: topk/prod/fused {got:?}",
            if kv_f16 { "f16" } else { "q8" }
        );
        // No stock route row survives the scope.
        assert_eq!(count("inkling2_fz_route_row_f32"), 0, "ctx {ctx}");
        for (sym, n) in route.iter().zip(got) {
            assert_eq!(
                n,
                want.get(*sym).copied().unwrap_or(0),
                "ctx {ctx}: {sym} occurrences"
            );
        }
        let want_route = match mode {
            RouteRowMode::Split => [48, 48, 0],
            RouteRowMode::Fused => [0, 0, 48],
        };
        assert_eq!(got, want_route, "ctx {ctx}");
    }
}
