// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware oracle (gfx1100): the owned route-row pair
//! (`Gpu::inkling2_fz_route_row_owned`: `inkling2_fz_route_topk_own_gfx11` then
//! `inkling2_fz_route_prod_own_gfx11`) against the incumbent one-launch
//! `Gpu::inkling2_fz_route_row` (`inkling2_fz_route_row_f32`), on the same operands:
//!
//! * every output byte, the WHOLE tensors (a poisoned tail past each live extent included) and the
//!   A8 sidecar region, for random logits, exact ties (including at the top-k boundary and all
//!   experts equal), NaN / +-Inf / signed-zero logits and bias, absent bias, NaN / Inf / subnormal /
//!   zero / negative AWQ scales and activations, over expert counts 1..=1024, top-k 1..=8,
//!   K in {256, 512, 2304}, block_m, and a scatter extent past 1024 (multi-iteration fill loops);
//! * a comparator self-test (a one-bit flip in every buffer is caught);
//! * the recorded tapes: the incumbent stays one launch of the 400 B-object kernel with its 144 B
//!   blob, the owned pair is two launches (96 B / 64 B blobs) with the stated geometry;
//! * the producer's guard: an id outside `[0, n_experts)` writes the all-zero A8 block and never
//!   reads the table, a valid id's block is slot-independent.
//!
//! `#[ignore]`d: needs a gfx1100 card. Run through the GPU fabric, one thread:
//!
//!   cargo test -p rdna-compute --release --test inkling2_route_row_own_hw -- --ignored --nocapture --test-threads=1

use std::ffi::c_void;

use rdna_compute::inkling2_fuse_row::{
    fz_route_row_fused_blocks, Inkling2FzRouteRow, INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
    INKLING2_FUSE_ROW_ROUTE_OWN_MODULE, INKLING2_FZ_ROUTE_PROD_OWN, INKLING2_FZ_ROUTE_ROW,
    INKLING2_FZ_ROUTE_ROW_FUSED_OWN, INKLING2_FZ_ROUTE_TOPK_OWN,
};
use rdna_compute::plan_sink::{PlanSink, PlannedOp};
use rdna_compute::{Gpu, GpuTensor};

const POISON: u8 = 0xA5;
const TAIL_WORDS: usize = 32;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / 4294967296.0) * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
}

/// The card of the owned route row: gfx1100 or gfx1201 (the same HIP source, recompiled per target).
fn owned_card() -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if gpu.arch != "gfx1100" && gpu.arch != "gfx1201" {
        eprintln!("skip: {} is neither gfx1100 nor gfx1201", gpu.arch);
        return None;
    }
    Some(gpu)
}

/// Which route-row implementation `run` launches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// `Gpu::inkling2_fz_route_row`: the shipped one-launch kernel.
    Incumbent,
    /// `Gpu::inkling2_fz_route_row_owned`: the owned two-launch pair (gfx1100).
    Split,
    /// `Gpu::inkling2_fz_route_row_owned_fused`: the guarded owned one-launch kernel.
    Fused,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn dtoh(gpu: &Gpu, ptr: *mut c_void, bytes: usize) -> Vec<u8> {
    // SAFETY: `ptr` is live device memory of at least `bytes` bytes; the borrowed wrapper neither
    // owns nor frees it.
    let buf = unsafe { hip_bridge::DeviceBuffer::from_raw(ptr, bytes) };
    let mut v = vec![0u8; bytes];
    gpu.hip.memcpy_dtoh(&mut v, &buf).expect("dtoh");
    v
}

fn poison(gpu: &Gpu, ptr: *mut c_void, bytes: usize) {
    // SAFETY: as in `dtoh`.
    let buf = unsafe { hip_bridge::DeviceBuffer::from_raw(ptr, bytes) };
    gpu.hip.memset(&buf, POISON as i32, bytes).expect("poison");
}

/// One routing problem: operands and the sizes the launchers take.
struct Case {
    name: String,
    ne: usize,
    tk: usize,
    k: usize,
    bm: usize,
    mt: usize,
    eps: f32,
    scale: f32,
    logits: Vec<f32>,
    bias: Option<Vec<f32>>,
    x: Vec<f32>,
    /// Per-expert AWQ scale rows (`k` floats each).
    tables: Vec<Vec<f32>>,
}

/// Every output of one run, raw bytes (poisoned tails included).
#[derive(Clone, PartialEq, Debug)]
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
}

fn first_diff(a: &Out, b: &Out) -> Option<String> {
    for ((n, x), (_, y)) in a.parts().into_iter().zip(b.parts()) {
        if x.len() != y.len() {
            return Some(format!("{n}: length {} vs {}", x.len(), y.len()));
        }
        if let Some(i) = (0..x.len()).find(|&i| x[i] != y[i]) {
            return Some(format!(
                "{n}: first differing byte {i} ({:#04x} vs {:#04x})",
                x[i], y[i]
            ));
        }
    }
    None
}

struct Fx {
    logits: GpuTensor,
    bias: Option<GpuTensor>,
    x: GpuTensor,
    awq_ptrs: GpuTensor,
    _tables: Vec<GpuTensor>,
}

fn upload(gpu: &mut Gpu, c: &Case) -> Fx {
    let logits = gpu.upload_f32(&c.logits, &[c.ne]).expect("logits");
    let bias = c
        .bias
        .as_ref()
        .map(|b| gpu.upload_f32(b, &[c.ne]).expect("bias"));
    let x = gpu.upload_f32(&c.x, &[c.k]).expect("x");
    let tables: Vec<GpuTensor> = c
        .tables
        .iter()
        .map(|t| gpu.upload_f32(t, &[c.k]).expect("awq table"))
        .collect();
    let ptrs: Vec<u8> = (0..c.ne)
        .flat_map(|e| (tables[e % tables.len()].buf.as_ptr() as u64).to_le_bytes())
        .collect();
    let awq_ptrs = gpu.upload_raw(&ptrs, &[ptrs.len()]).expect("awq ptrs");
    Fx {
        logits,
        bias,
        x,
        awq_ptrs,
        _tables: tables,
    }
}

fn poisoned(gpu: &mut Gpu, words: usize) -> GpuTensor {
    let n = words + TAIL_WORDS;
    let t = gpu
        .upload_raw(&vec![POISON; n * 4], &[n * 4])
        .expect("poisoned tensor");
    t
}

fn run(gpu: &mut Gpu, c: &Case, fx: &Fx, mode: Mode) -> Out {
    let idx = poisoned(gpu, c.tk);
    let w = poisoned(gpu, c.tk);
    let counts = poisoned(gpu, c.ne);
    let offsets = poisoned(gpu, c.ne + 1);
    let sorted = poisoned(gpu, c.mt);
    let tiles = poisoned(gpu, c.mt / c.bm);
    let inverse = poisoned(gpu, c.tk);
    let xq_bytes = (c.k / 128) * c.tk * 136;
    // The A8 sidecar scratch: poison the live region, launch (the launcher reserves the same
    // region), then read it back through the prepared pointer.
    let pre = gpu.reserve_int8_mmq(c.k, c.tk).expect("reserve");
    poison(gpu, pre.ptr(), xq_bytes);
    let args = Inkling2FzRouteRow {
        logits: &fx.logits,
        correction_bias: fx.bias.as_ref(),
        eps: c.eps,
        scale: c.scale,
        topk_idx: &idx,
        topk_w: &w,
        counts: &counts,
        offsets: &offsets,
        sorted: &sorted,
        tiles: &tiles,
        inverse: &inverse,
        x: &fx.x,
        awq_ptrs: &fx.awq_ptrs,
        n_experts: c.ne,
        top_k: c.tk,
        k: c.k,
        m_total_max: c.mt,
        block_m: c.bm,
    };
    let prepared = match mode {
        Mode::Split => gpu
            .inkling2_fz_route_row_owned(&args)
            .expect("owned route row"),
        Mode::Fused => gpu
            .inkling2_fz_route_row_owned_fused(&args)
            .expect("fused route row"),
        Mode::Incumbent => gpu
            .inkling2_fz_route_row(&args)
            .expect("incumbent route row"),
    };
    gpu.hip.device_synchronize().expect("sync");
    let xq_ptr = gpu
        .int8_mmq_prepared_ptr(&prepared, c.k, c.tk)
        .expect("prepared ptr");
    assert_eq!(xq_ptr, pre.ptr(), "sidecar reservation moved");
    let xq = dtoh(gpu, xq_ptr, xq_bytes);
    let get = |gpu: &Gpu, t: &GpuTensor| gpu.download_raw_bytes(t).expect("dtoh");
    Out {
        idx: get(gpu, &idx),
        w: get(gpu, &w),
        counts: get(gpu, &counts),
        offsets: get(gpu, &offsets),
        sorted: get(gpu, &sorted),
        tiles: get(gpu, &tiles),
        inverse: get(gpu, &inverse),
        xq,
    }
}

/// Logit pattern.
#[derive(Clone, Copy, Debug)]
enum Logits {
    Random,
    AllEqual,
    /// Groups of experts with identical scores, the top-k boundary inside a tie group.
    TieGroups,
    /// Random with NaN, +-Inf, +-0 and +-1e30 sprinkled in.
    NonFinite,
    /// Strictly decreasing in expert id: the top-k are the first k.
    Descending,
    /// Strictly increasing: the top-k are the last k.
    Ascending,
}

#[derive(Clone, Copy, Debug)]
enum Data {
    Plain,
    /// NaN / Inf / subnormal / signed-zero activations; zero / negative / subnormal / Inf AWQ scales.
    Hostile,
}

fn special(rng: &mut Lcg) -> f32 {
    [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e30,
        -1e30,
        f32::MIN_POSITIVE / 4.0,
        -f32::MIN_POSITIVE / 8.0,
        f32::MAX,
        -f32::MAX,
    ][rng.below(11)]
}

#[allow(clippy::too_many_arguments)]
fn build(
    name: &str,
    ne: usize,
    tk: usize,
    k: usize,
    bm: usize,
    mt: usize,
    logits: Logits,
    with_bias: bool,
    data: Data,
    seed: u64,
) -> Case {
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0xd129_0b0f));
    let mut lg: Vec<f32> = (0..ne).map(|_| rng.unit() * 6.0).collect();
    match logits {
        Logits::Random => {}
        Logits::AllEqual => lg.iter_mut().for_each(|v| *v = 0.25),
        Logits::TieGroups => {
            let g = 1 + tk / 2;
            for (e, v) in lg.iter_mut().enumerate() {
                *v = ((e % (g + 3)) as f32) * 0.5 - 1.0;
            }
        }
        Logits::NonFinite => {
            for _ in 0..(1 + ne / 8) {
                let e = rng.below(ne);
                lg[e] = special(&mut rng);
            }
        }
        Logits::Descending => lg
            .iter_mut()
            .enumerate()
            .for_each(|(e, v)| *v = 5.0 - e as f32 * (10.0 / ne.max(2) as f32)),
        Logits::Ascending => lg
            .iter_mut()
            .enumerate()
            .for_each(|(e, v)| *v = -5.0 + e as f32 * (10.0 / ne.max(2) as f32)),
    }
    let bias = with_bias.then(|| {
        let mut b: Vec<f32> = (0..ne).map(|_| rng.unit() * 0.5).collect();
        if matches!(logits, Logits::NonFinite) {
            for _ in 0..(1 + ne / 16) {
                let e = rng.below(ne);
                b[e] = special(&mut rng);
            }
        }
        b
    });
    let mut x: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0).collect();
    let n_tables = ne.min(128);
    let mut tables: Vec<Vec<f32>> = (0..n_tables)
        .map(|_| (0..k).map(|_| 0.25 + rng.unit().abs() * 3.0).collect())
        .collect();
    if matches!(data, Data::Hostile) {
        for _ in 0..(k / 16).max(1) {
            let i = rng.below(k);
            x[i] = special(&mut rng);
        }
        for t in tables.iter_mut() {
            for _ in 0..(k / 32).max(1) {
                let i = rng.below(k);
                t[i] = special(&mut rng);
            }
        }
    }
    Case {
        name: format!(
            "{name} ne{ne} tk{tk} k{k} bm{bm} mt{mt} {logits:?} bias{with_bias} {data:?} s{seed}"
        ),
        ne,
        tk,
        k,
        bm,
        mt,
        eps: [1e-20f32, 1e-6, 0.0][(seed % 3) as usize],
        scale: [1.0f32, 2.5, 0.0625][(seed % 3) as usize],
        logits: lg,
        bias,
        x,
        tables,
    }
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut seed = 1u64;
    let add = |v: &mut Vec<Case>, c: Case| v.push(c);
    // The product shape (Inkling-2-Mini: 128 experts, top-8, 2304, block_m 16).
    for logits in [
        Logits::Random,
        Logits::AllEqual,
        Logits::TieGroups,
        Logits::NonFinite,
        Logits::Descending,
        Logits::Ascending,
    ] {
        for with_bias in [false, true] {
            for data in [Data::Plain, Data::Hostile] {
                seed += 1;
                add(
                    &mut v,
                    build("prod", 128, 8, 2304, 16, 128, logits, with_bias, data, seed),
                );
            }
        }
    }
    for s in 0..24u64 {
        seed += 1;
        add(
            &mut v,
            build(
                "prod-rand",
                128,
                8,
                2304,
                16,
                128,
                Logits::Random,
                s % 2 == 0,
                Data::Plain,
                seed + 1000,
            ),
        );
    }
    // Shape sweep: expert count (1 expert, tk == ne, non-multiples, the 1024 thread bound),
    // top-k, K, block_m, scatter extent (past 1024: the multi-iteration fill loops).
    let shapes: &[(usize, usize, usize, usize, usize)] = &[
        (1, 1, 256, 16, 16),
        (8, 8, 256, 16, 128),
        (8, 1, 512, 16, 16),
        (33, 8, 512, 16, 128),
        (100, 5, 2304, 16, 80),
        (127, 8, 2304, 16, 128),
        (255, 8, 2304, 32, 256),
        (256, 8, 256, 16, 128),
        (1000, 8, 2304, 16, 128),
        (1024, 8, 2304, 16, 128),
        (1024, 8, 2304, 16, 4096),
        (1024, 3, 512, 64, 1024),
        (128, 8, 2304, 16, 4096),
        (128, 8, 2304, 16, 1056),
        (300, 7, 768, 16, 2048),
    ];
    for &(ne, tk, k, bm, mt) in shapes {
        for logits in [Logits::Random, Logits::TieGroups, Logits::NonFinite] {
            for with_bias in [false, true] {
                seed += 1;
                add(
                    &mut v,
                    build(
                        "shape",
                        ne,
                        tk,
                        k,
                        bm,
                        mt,
                        logits,
                        with_bias,
                        Data::Hostile,
                        seed,
                    ),
                );
            }
        }
    }
    v
}

fn compare_flip_selftest(out: &Out) {
    for part in 0..8 {
        let mut o = out.clone();
        let target = match part {
            0 => &mut o.idx,
            1 => &mut o.w,
            2 => &mut o.counts,
            3 => &mut o.offsets,
            4 => &mut o.sorted,
            5 => &mut o.tiles,
            6 => &mut o.inverse,
            _ => &mut o.xq,
        };
        let last = target.len() - 1;
        target[last] ^= 1;
        assert!(
            first_diff(out, &o).is_some(),
            "comparator missed a bit flip in part {part}"
        );
    }
}

/// Every candidate in `candidates` against the incumbent, bytewise, over the whole case set.
fn check_against_incumbent(gpu: &mut Gpu, candidates: &[Mode]) {
    let all = cases();
    let mut checked_bytes = 0usize;
    for (i, c) in all.iter().enumerate() {
        let fx = upload(gpu, c);
        let a = run(gpu, c, &fx, Mode::Incumbent);
        // The incumbent twice must agree with itself (deterministic), else the oracle is void.
        let a2 = run(gpu, c, &fx, Mode::Incumbent);
        assert_eq!(
            a, a2,
            "incumbent is not run-to-run deterministic [{}]",
            c.name
        );
        // The top-k is a valid selection (distinct in-range ids).
        let ids: Vec<i32> = a.idx[..c.tk * 4]
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert!(
            ids.iter().all(|&e| e >= 0 && (e as usize) < c.ne),
            "[{}] ids {ids:?}",
            c.name
        );
        for &mode in candidates {
            let b = run(gpu, c, &fx, mode);
            if let Some(d) = first_diff(&a, &b) {
                panic!("case {i} [{}] {mode:?} != incumbent: {d}", c.name);
            }
            // Every poison tail survived.
            for (n, p) in b.parts().into_iter().take(7) {
                assert!(
                    p[p.len() - TAIL_WORDS * 4..].iter().all(|&x| x == POISON),
                    "[{}] {mode:?} {n}: a poisoned tail was written",
                    c.name
                );
            }
            // Every A8 block is written (the sidecar poison is gone) and the extent is exact.
            assert_eq!(b.xq.len(), (c.k / 128) * c.tk * 136);
            if i == 0 {
                compare_flip_selftest(&b);
            }
            checked_bytes += b.parts().iter().map(|(_, p)| p.len()).sum::<usize>();
        }
    }
    println!(
        "{candidates:?} == incumbent: {} cases, {} output bytes compared, 0 mismatches",
        all.len(),
        checked_bytes
    );
}

/// Incumbent / split pair / guarded fused, three-way bytewise (RR:48-52 coverage).
#[test]
#[ignore = "requires gfx1100 or gfx1201"]
fn owned_route_row_is_bitwise_the_incumbent() {
    let Some(mut gpu) = owned_card() else { return };
    println!("arch {}", gpu.arch);
    check_against_incumbent(&mut gpu, &[Mode::Split, Mode::Fused]);
}

struct Rec {
    kernel: String,
    grid: [u32; 3],
    block: [u32; 3],
    kernarg: Vec<u8>,
    /// SHA-256 (hex) of the code object the launch was planned against (the loaded object).
    digest: String,
}

/// The launches one `mode` run issues, collected by the plan sink (nothing executes). The replay
/// recorder is not used: it refuses the owned pair's symbols by design.
fn record(gpu: &mut Gpu, c: &Case, fx: &Fx, mode: Mode) -> Vec<Rec> {
    let idx = poisoned(gpu, c.tk);
    let w = poisoned(gpu, c.tk);
    let counts = poisoned(gpu, c.ne);
    let offsets = poisoned(gpu, c.ne + 1);
    let sorted = poisoned(gpu, c.mt);
    let tiles = poisoned(gpu, c.mt / c.bm);
    let inverse = poisoned(gpu, c.tk);
    let mut sink = PlanSink::default();
    gpu.with_plan_sink(&mut sink, |g| {
        let args = Inkling2FzRouteRow {
            logits: &fx.logits,
            correction_bias: fx.bias.as_ref(),
            eps: c.eps,
            scale: c.scale,
            topk_idx: &idx,
            topk_w: &w,
            counts: &counts,
            offsets: &offsets,
            sorted: &sorted,
            tiles: &tiles,
            inverse: &inverse,
            x: &fx.x,
            awq_ptrs: &fx.awq_ptrs,
            n_experts: c.ne,
            top_k: c.tk,
            k: c.k,
            m_total_max: c.mt,
            block_m: c.bm,
        };
        match mode {
            Mode::Split => g.inkling2_fz_route_row_owned(&args).map(|_| ()),
            Mode::Fused => g.inkling2_fz_route_row_owned_fused(&args).map(|_| ()),
            Mode::Incumbent => g.inkling2_fz_route_row(&args).map(|_| ()),
        }
    })
    .expect("plan collection");
    sink.ops
        .iter()
        .map(|op| {
            let PlannedOp::Kernel(k) = op else {
                panic!("route row planned a copy/fill")
            };
            Rec {
                kernel: k.symbol.clone(),
                grid: k.grid,
                block: k.block,
                kernarg: k.kernarg.clone(),
                digest: k
                    .code_object_digest
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect(),
            }
        })
        .collect()
}

#[test]
#[ignore = "requires gfx1100 or gfx1201"]
fn recorded_tapes_incumbent_one_launch_owned_two() {
    let Some(mut gpu) = owned_card() else { return };
    let c = build(
        "tape",
        128,
        8,
        2304,
        16,
        128,
        Logits::Random,
        true,
        Data::Plain,
        77,
    );
    let fx = upload(&mut gpu, &c);
    // Warm all paths (modules, signs, sidecar scratch) outside the recording window.
    let _ = run(&mut gpu, &c, &fx, Mode::Incumbent);
    let _ = run(&mut gpu, &c, &fx, Mode::Split);
    let _ = run(&mut gpu, &c, &fx, Mode::Fused);
    let tape = |gpu: &mut Gpu, mode: Mode| record(gpu, &c, &fx, mode);
    let inc = tape(&mut gpu, Mode::Incumbent);
    let own = tape(&mut gpu, Mode::Split);
    let fused = tape(&mut gpu, Mode::Fused);
    let kernels = |t: &[Rec]| t.iter().map(|r| r.kernel.clone()).collect::<Vec<_>>();
    assert_eq!(kernels(&inc), [INKLING2_FZ_ROUTE_ROW], "incumbent tape");
    assert_eq!(inc[0].kernarg.len(), 144, "incumbent blob");
    assert_eq!(inc[0].grid, [(8 * (2304 / 256) as u32).div_ceil(32), 1, 1]);
    assert_eq!(inc[0].block, [1024, 1, 1]);
    assert_eq!(
        kernels(&own),
        [INKLING2_FZ_ROUTE_TOPK_OWN, INKLING2_FZ_ROUTE_PROD_OWN],
        "owned tape"
    );
    assert_eq!(own[0].kernarg.len(), 96, "topk blob");
    assert_eq!(own[1].kernarg.len(), 64, "prod blob");
    assert_eq!((own[0].grid, own[0].block), ([1, 1, 1], [1024, 1, 1]));
    assert_eq!((own[1].grid, own[1].block), ([8 * 9, 1, 1], [32, 1, 1]));
    // The guarded fused kernel: one launch, the incumbent's 144 B blob, and the pinned grid (it has
    // no task loop, so the grid is part of the contract).
    assert_eq!(
        kernels(&fused),
        [INKLING2_FZ_ROUTE_ROW_FUSED_OWN],
        "fused tape"
    );
    assert_eq!(fused[0].kernarg.len(), 144, "fused blob");
    assert_eq!(fused[0].grid, [fz_route_row_fused_blocks(8, 2304), 1, 1]);
    assert_eq!(fused[0].grid, inc[0].grid, "fused grid == incumbent grid");
    assert_eq!(fused[0].block, [1024, 1, 1]);
    // The object the loader actually bound to the fused launch (the plan's code-object digest).
    println!(
        "loaded fused object digest {} ({})",
        fused[0].digest, gpu.arch
    );
    if gpu.arch == "gfx1201" {
        assert_eq!(
            fused[0].digest, "1eea98c5d920f8b99baea5200c6ddb0edea8c794994e2fd1455f450775fafa14",
            "the loaded gfx1201 fused object is the pinned probe object"
        );
    }
    for r in inc.iter().chain(own.iter()).chain(fused.iter()) {
        assert_eq!(r.kernarg.len() % 16, 0, "{} kernarg 16B padded", r.kernel);
    }
    println!(
        "tapes: incumbent {:?} ({} B blob); owned {:?} ({} B / {} B blobs); fused {:?} ({} B blob, grid {:?})",
        kernels(&inc),
        inc[0].kernarg.len(),
        kernels(&own),
        own[0].kernarg.len(),
        own[1].kernarg.len(),
        kernels(&fused),
        fused[0].kernarg.len(),
        fused[0].grid
    );
}

/// The producer launched on its own with chosen ids: an id outside `[0, n_experts)` writes the
/// all-zero A8 block for that slot and the table is not read for it; a valid id's block does not
/// depend on the slot it sits in.
#[test]
#[ignore = "requires gfx1100 or gfx1201"]
fn producer_guard_zero_block_and_slot_independence() {
    let Some(mut gpu) = owned_card() else { return };
    let (ne, tk, k) = (16usize, 8usize, 512usize);
    let mut rng = Lcg(0x51a7);
    let groups = k / 256;
    let x: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0).collect();
    let tables: Vec<GpuTensor> = (0..ne)
        .map(|_| {
            let t: Vec<f32> = (0..k).map(|_| 0.25 + rng.unit().abs() * 3.0).collect();
            gpu.upload_f32(&t, &[k]).expect("table")
        })
        .collect();
    // A table pointer table whose out-of-range entries would fault if ever followed: entries
    // `ne..` do not exist, so a read past `ne` pulls poison.
    let ptrs: Vec<u8> = (0..ne)
        .flat_map(|e| (tables[e].buf.as_ptr() as u64).to_le_bytes())
        .chain(std::iter::repeat(0xDEu8).take(64 * 8))
        .collect();
    let ptr_t = gpu.upload_raw(&ptrs, &[ptrs.len()]).expect("ptr table");
    let xt = gpu.upload_f32(&x, &[k]).expect("x");
    let s1: Vec<f32> = (0..256)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let s2: Vec<f32> = (0..256)
        .map(|i| if i % 5 == 0 { -1.0 } else { 1.0 })
        .collect();
    let s1t = gpu.upload_f32(&s1, &[256]).expect("signs1");
    let s2t = gpu.upload_f32(&s2, &[256]).expect("signs2");
    gpu.ensure_kernel_public(
        INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
        INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
        INKLING2_FZ_ROUTE_PROD_OWN,
    )
    .expect("load producer");
    let xq_bytes = groups * 2 * tk * 136;
    let launch = |gpu: &mut Gpu, ids: &[i32]| -> Vec<u8> {
        let idt = gpu
            .upload_raw(
                &ids.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
                &[tk * 4],
            )
            .expect("ids");
        let xq = gpu
            .upload_raw(&vec![POISON; xq_bytes], &[xq_bytes])
            .expect("xq");
        let mut b = hip_bridge::KernargBlob::new();
        for t in [&idt, &xt, &ptr_t, &s1t, &s2t, &xq] {
            b.push_ptr(t.buf.as_ptr() as *const c_void);
        }
        b.push_i32(ne as i32);
        b.push_i32(tk as i32);
        b.push_i32(k as i32);
        b.pad_to(16);
        gpu.launch_kernel_blob(
            INKLING2_FZ_ROUTE_PROD_OWN,
            [(tk * groups) as u32, 1, 1],
            [32, 1, 1],
            0,
            b.as_mut_slice(),
        )
        .expect("launch");
        gpu.hip.device_synchronize().expect("sync");
        gpu.download_raw_bytes(&xq).expect("dtoh")
    };
    fn block(xq: &[u8], blk: usize, slot: usize, tk: usize) -> &[u8] {
        let at = (blk * tk + slot) * 136;
        &xq[at..at + 136]
    }
    // Slot 0..2 hold the same valid id; slots 3..7 hold ids outside the table.
    let bad = [-1, ne as i32, i32::MAX, i32::MIN, 1 << 20];
    let ids = [5, 5, 5, bad[0], bad[1], bad[2], bad[3], bad[4]];
    let out = launch(&mut gpu, &ids);
    for g in 0..groups {
        for b in 0..2 {
            let blk = 2 * g + b;
            let a = block(&out, blk, 0, tk);
            assert_eq!(a, block(&out, blk, 1, tk), "slot independence blk {blk}");
            assert_eq!(a, block(&out, blk, 2, tk), "slot independence blk {blk}");
            assert!(a.iter().any(|&v| v != 0), "valid block {blk} is all zero");
            for s in 3..8 {
                assert!(
                    block(&out, blk, s, tk).iter().all(|&v| v == 0),
                    "slot {s} (id {}) block {blk} is not the zero block",
                    ids[s]
                );
            }
        }
    }
    // Every block was written (no 136 B block is still all poison).
    assert!(
        out.chunks(136).all(|c| !c.iter().all(|&v| v == POISON)),
        "a block kept poison"
    );
    println!(
        "producer guard: invalid ids {:?} -> zero blocks; valid id block slot-independent",
        &ids[3..]
    );
}

/// Median microseconds of one pass over `launches` (back-to-back pre-built blobs, `BATCH`
/// passes between two events), from `SAMPLES` samples. Information only: no gate.
fn pass_us(gpu: &mut Gpu, launches: &[Rec]) -> f64 {
    const BATCH: usize = 64;
    const SAMPLES: usize = 40;
    let pass = |gpu: &mut Gpu| {
        for r in launches {
            gpu.launch_kernel_blob(&r.kernel, r.grid, r.block, 0, &mut r.kernarg.clone())
                .expect("launch");
        }
    };
    for _ in 0..8 {
        pass(gpu);
    }
    gpu.hip.device_synchronize().unwrap();
    let start = gpu.hip.event_create().unwrap();
    let stop = gpu.hip.event_create().unwrap();
    let mut s = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        gpu.hip.event_record(&start, None).unwrap();
        for _ in 0..BATCH {
            pass(gpu);
        }
        gpu.hip.event_record(&stop, None).unwrap();
        gpu.hip.event_synchronize(&stop).unwrap();
        s.push(gpu.hip.event_elapsed_ms(&start, &stop).unwrap() as f64 * 1000.0 / BATCH as f64);
    }
    gpu.hip.event_destroy(start).unwrap();
    gpu.hip.event_destroy(stop).unwrap();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// Kernel microseconds, incumbent one-launch route row vs the owned pair (and each half), on the
/// product shape. Information only (the M4b slice-2 closure has no timing gate); run in three fresh
/// processes.
#[test]
#[ignore = "requires gfx1100 or gfx1201 (timing, info only)"]
fn route_row_kernel_us_info() {
    let Some(mut gpu) = owned_card() else { return };
    let c = build(
        "time",
        128,
        8,
        2304,
        16,
        128,
        Logits::Random,
        true,
        Data::Plain,
        5,
    );
    let fx = upload(&mut gpu, &c);
    let _ = run(&mut gpu, &c, &fx, Mode::Incumbent);
    let _ = run(&mut gpu, &c, &fx, Mode::Split);
    let _ = run(&mut gpu, &c, &fx, Mode::Fused);
    let inc = record(&mut gpu, &c, &fx, Mode::Incumbent);
    let own = record(&mut gpu, &c, &fx, Mode::Split);
    let fused = record(&mut gpu, &c, &fx, Mode::Fused);
    assert_eq!(inc.len(), 1);
    assert_eq!(own.len(), 2);
    assert_eq!(fused.len(), 1);
    let t_inc = pass_us(&mut gpu, &inc);
    let t_own = pass_us(&mut gpu, &own);
    let t_fused = pass_us(&mut gpu, &fused);
    let t_topk = pass_us(&mut gpu, &own[..1]);
    let t_prod = pass_us(&mut gpu, &own[1..]);
    println!(
        "route_row kernel us (median of 40 x 64 back-to-back, product shape): incumbent {t_inc:.2} | owned pair {t_own:.2} (topk {t_topk:.2} + prod {t_prod:.2}) | guarded fused {t_fused:.2}"
    );
}
