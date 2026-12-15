// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Q8 split-K QSA decode attention (16 query heads over 2 KV heads, HD256,
//! exact gfx1151; lab runs also accept gfx1100): the production route `indexed_attention_attention_batch`
//! (policy `SplitKQ8`, `qsa_decode_splitk_partial_q8_g8`) against the per-head exact reference
//! `indexed_attention_attention_batch_exact`, on the same real Q8_0 K/V cache
//! (produced by `indexed_attention_cache_append_batch` from random F32 rows).
//!
//! The route is KLD-gated, not bit-exact: inside a slice every score, weight
//! and accumulation is the per-head kernel's, only the cross-slice merge
//! association differs. The oracle therefore checks a relative error bound
//! against the maximum reference magnitude, plus structural facts that are
//! exact: the policy is `SplitKQ8`, every output element is written (no
//! sentinel survives), rows past the visible window never influence an
//! output (the cache is random out to `FULL_CAP`, selected lists carry
//! negative, future and out-of-range tokens), and one split is bitwise the
//! per-head kernel up to the final merge rounding (reported, bounded).
//!
//! `qsa_splitk_q8_g8_planted_slice_control` is the planted wrong-split control: it poisons one
//! selected token's V in each of the 32 slices (only for the route under test) and requires the
//! comparison to flag every one, so a slice the kernel dropped or mis-bounded could not pass.
//!
//! Ignored hardware gates (need an exact gfx1151 or gfx1100 device); run serially:
//!
//!   cargo test -p rdna-compute --release --features lab --test qsa_decode_splitk_q8_g8 \
//!       -- --ignored --nocapture --test-threads=1

#![cfg(feature = "lab")]

use rdna_compute::tensor_ops::{
    indexed_attention_attention_batch, indexed_attention_attention_batch_exact,
    indexed_attention_attention_splitk_q8_g8_for_test, indexed_attention_cache_append_batch,
    qsa_decode_attention_policy_for_row_for_test, IndexedAttentionAttentionBatch,
    IndexedAttentionCacheAppendBatch, QsaDecodeAttentionPolicy, QsaKvFormat,
    QSA_DECODE_SPLITK_FP8_SPLITS,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const ROW_BYTES: usize = NKV * (HD / 32) * 34;
/// KV cache rows: above the longest context (4100 visible) with slack, so
/// tokens in [visible, FULL_CAP) are in-bounds cache rows the kernel must reject.
const FULL_CAP: usize = 4200;
const BUDGET: usize = 512;
const COMPRESS: usize = 4;
const CAPACITY: usize = BUDGET * COMPRESS + COMPRESS - 1;
const SENTINEL: u32 = 0x7fc0_dead;
/// Relative tolerance on max |reference|: the splits differ only in the merge
/// association of F32 sums and in the per-slice expf argument.
const REL_TOL: f64 = 2e-5;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 24
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn value(&mut self, scale: f32) -> f32 {
        (self.next() as u32 & 0xff_ffff) as f32 / (1u32 << 24) as f32 * 2.0 * scale - scale
    }
}

fn init_gpu() -> Gpu {
    let mut gpu = Gpu::init().expect("HIP device init");
    // The Qwen4 forward binds this per tile from the attended length; the oracle runs the route.
    gpu.set_qwen4_qsa_splitk_q8_long(true);
    assert!(
        matches!(gpu.arch.as_str(), "gfx1151" | "gfx1100"),
        "these tests need an exact gfx1151 or gfx1100 device"
    );
    gpu
}

fn sync(gpu: &Gpu) {
    gpu.hip.device_synchronize().expect("device sync");
}

struct Cache {
    k8: GpuTensor,
    v8: GpuTensor,
}

impl Cache {
    fn build(gpu: &mut Gpu, seed: u64) -> Self {
        let n = FULL_CAP * NKV * HD;
        let mut rng = Rng(seed);
        // Per (token, head) gain keeps the q8 block scales varied.
        let gen = |rng: &mut Rng| -> Vec<f32> {
            let mut x = vec![0f32; n];
            for tok in 0..FULL_CAP {
                for h in 0..NKV {
                    let gain = [1.0f32, 0.5, 0.25, 0.0625][(tok * 3 + h) % 4];
                    for c in 0..HD {
                        x[(tok * NKV + h) * HD + c] = rng.value(1.0) * gain;
                    }
                }
            }
            x
        };
        let kf = gen(&mut rng);
        let vf = gen(&mut rng);
        let k32 = gpu.upload_f32(&kf, &[n]).expect("upload F32 K");
        let v32 = gpu.upload_f32(&vf, &[n]).expect("upload F32 V");
        let k8 = gpu
            .zeros(&[FULL_CAP * ROW_BYTES], DType::Raw)
            .expect("q8 K cache");
        let v8 = gpu
            .zeros(&[FULL_CAP * ROW_BYTES], DType::Raw)
            .expect("q8 V cache");
        indexed_attention_cache_append_batch(
            gpu,
            &IndexedAttentionCacheAppendBatch {
                key: &k32,
                value: &v32,
                full_keys: &k8,
                full_values: &v8,
                rows: FULL_CAP,
                position_start: 0,
                kv_heads: NKV,
                head_dim: HD,
                format: QsaKvFormat::Q8,
            },
        )
        .expect("q8 cache append");
        sync(gpu);
        gpu.free_tensor(k32).expect("free");
        gpu.free_tensor(v32).expect("free");
        Cache { k8, v8 }
    }

    fn free(self, gpu: &mut Gpu) {
        gpu.free_tensor(self.k8).expect("free");
        gpu.free_tensor(self.v8).expect("free");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// The dense list `0..len`, ascending.
    Dense,
    /// Valid tokens in random order.
    Shuffled,
    /// ~25% invalid entries: negative, in [visible, FULL_CAP), >= FULL_CAP.
    Mixed,
    AllInvalid,
}

fn selected_len(visible: usize) -> usize {
    let blocks = visible / COMPRESS;
    let chosen = BUDGET.min(blocks);
    (chosen * COMPRESS + visible - blocks * COMPRESS).min(CAPACITY)
}

/// Longest selected list of `rows` rows starting at `position_start`.
fn max_selected(position_start: usize, rows: usize) -> usize {
    (0..rows)
        .map(|r| selected_len(position_start + r + 1))
        .max()
        .unwrap_or(0)
}

fn gen_row(rng: &mut Rng, mode: Mode, visible: usize) -> Vec<i32> {
    let len = selected_len(visible);
    let mut row = vec![0i32; CAPACITY];
    for (i, slot) in row.iter_mut().enumerate() {
        // Entries past `len` are never read; keep them valid-looking.
        *slot = (i % visible.max(1)) as i32;
    }
    for i in 0..len {
        row[i] = match mode {
            Mode::Dense => (i % visible) as i32,
            Mode::Shuffled => rng.below(visible as u64) as i32,
            Mode::AllInvalid => match i % 3 {
                0 => -1 - rng.below(1000) as i32,
                1 => (visible + rng.below((FULL_CAP - visible) as u64) as usize) as i32,
                _ => FULL_CAP as i32 + rng.below(1000) as i32,
            },
            Mode::Mixed => match rng.below(8) {
                0 => -1 - rng.below(1000) as i32,
                1 => (visible + rng.below((FULL_CAP - visible) as u64) as usize) as i32,
                2 => FULL_CAP as i32 + rng.below(1000) as i32,
                _ => rng.below(visible as u64) as i32,
            },
        };
    }
    row
}

struct Case {
    rows: usize,
    position_start: usize,
    q: Vec<f32>,
    sel: Vec<i32>,
}

fn make_case(rng: &mut Rng, rows: usize, position_start: usize, mode: Mode) -> Case {
    let mut q = Vec::with_capacity(rows * 2 * NH * HD);
    for _ in 0..rows * NH {
        q.extend((0..HD).map(|_| rng.value(2.0)));
        q.extend((0..HD).map(|_| rng.value(3.0)));
    }
    let mut sel = Vec::with_capacity(rows * CAPACITY);
    for r in 0..rows {
        let visible = position_start + r + 1;
        // Row 1 of a batch is empty-valid (all invalid), the rest follow `mode`.
        let row_mode = if r == 1 { Mode::AllInvalid } else { mode };
        sel.extend(gen_row(rng, row_mode, visible));
    }
    Case {
        rows,
        position_start,
        q,
        sel,
    }
}

fn batch<'a>(
    case: &Case,
    q: &'a GpuTensor,
    sel: &'a GpuTensor,
    cache: &'a Cache,
    out: &'a GpuTensor,
) -> IndexedAttentionAttentionBatch<'a> {
    IndexedAttentionAttentionBatch {
        q_with_gate: q,
        full_keys: &cache.k8,
        full_values: &cache.v8,
        selected: sel,
        output: out,
        rows: case.rows,
        position_start: case.position_start,
        n_heads: NH,
        n_kv_heads: NKV,
        head_dim: HD,
        budget_blocks: BUDGET,
        compress: COMPRESS,
        capacity: CAPACITY,
        full_capacity: FULL_CAP,
        format: QsaKvFormat::Q8,
        shape_selected: CAPACITY,
    }
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Exact,
    Production,
    Splits(usize),
}

fn run(gpu: &mut Gpu, route: Route, case: &Case, cache: &Cache) -> Vec<f32> {
    let q = gpu.upload_f32(&case.q, &[case.q.len()]).expect("upload q");
    let sel_bytes: Vec<u8> = case.sel.iter().flat_map(|t| t.to_le_bytes()).collect();
    let sel = gpu
        .upload_raw(&sel_bytes, &[sel_bytes.len()])
        .expect("upload selected");
    let n = case.rows * NH * HD;
    let out = gpu
        .upload_f32(&vec![f32::from_bits(SENTINEL); n], &[n])
        .expect("upload sentinel output");
    let mut p = batch(case, &q, &sel, cache, &out);
    if let Route::Splits(_) = route {
        // The tightest valid bound (the longest row's selected length; the
        // length is not monotonic across a budget edge), so one split still
        // fits the LDS limit on short contexts.
        p.shape_selected = max_selected(case.position_start, case.rows);
    }
    let result = match route {
        Route::Exact => indexed_attention_attention_batch_exact(gpu, &p),
        Route::Production => indexed_attention_attention_batch(gpu, &p),
        Route::Splits(s) => indexed_attention_attention_splitk_q8_g8_for_test(gpu, &p, s),
    };
    if let Err(e) = result {
        panic!(
            "{route:?} failed (rows {}, position_start {}): {e:?}",
            case.rows, case.position_start
        );
    }
    sync(gpu);
    let got = gpu.download_f32(&out).expect("download output");
    for t in [q, sel, out] {
        gpu.free_tensor(t).expect("free");
    }
    got
}

struct ErrStats {
    max_abs: f64,
    ref_max: f64,
    bitwise: usize,
    total: usize,
}

fn compare(want: &[f32], got: &[f32], label: &str) -> ErrStats {
    assert_eq!(want.len(), got.len());
    let mut e = ErrStats {
        max_abs: 0.0,
        ref_max: 0.0,
        bitwise: 0,
        total: want.len(),
    };
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert!(
            g.to_bits() != SENTINEL && g.is_finite(),
            "{label}: output element {i} is not finite or was not written ({g:e}, want {w:e})"
        );
        e.ref_max = e.ref_max.max((*w as f64).abs());
        e.max_abs = e.max_abs.max((*w as f64 - *g as f64).abs());
        e.bitwise += usize::from(w.to_bits() == g.to_bits());
    }
    e
}

fn policy(gpu: &mut Gpu, case: &Case, cache: &Cache) -> Option<QsaDecodeAttentionPolicy> {
    let q = gpu.upload_f32(&case.q, &[case.q.len()]).expect("upload q");
    let sel_bytes: Vec<u8> = case.sel.iter().flat_map(|t| t.to_le_bytes()).collect();
    let sel = gpu
        .upload_raw(&sel_bytes, &[sel_bytes.len()])
        .expect("upload selected");
    let out = gpu.zeros(&[case.rows * NH * HD], DType::F32).expect("out");
    let p = batch(case, &q, &sel, cache, &out);
    let policy = qsa_decode_attention_policy_for_row_for_test(gpu, &p, 0);
    for t in [q, sel, out] {
        gpu.free_tensor(t).expect("free");
    }
    policy
}

const POSITIONS: [usize; 11] = [0, 1, 5, 30, 127, 1000, 2047, 2048, 2051, 3000, 4090];
const ROW_COUNTS: [usize; 5] = [1, 2, 3, 5, 8];
const MODES: [Mode; 3] = [Mode::Dense, Mode::Shuffled, Mode::Mixed];

#[test]
#[ignore = "needs an exact gfx1151 or gfx1100 device"]
fn qsa_splitk_q8_g8_matches_per_head_exact() {
    let mut gpu = init_gpu();
    let cache = Cache::build(&mut gpu, 0x08f8_0001);
    let mut rng = Rng(0x5eed_0801);
    let (mut worst, mut cases, mut single_bits, mut single_total) = (0f64, 0usize, 0usize, 0usize);
    let mut fails = Vec::new();
    for &rows in &ROW_COUNTS {
        for &pos in &POSITIONS {
            if pos + rows > FULL_CAP - 8 {
                continue;
            }
            for &mode in &MODES {
                let case = make_case(&mut rng, rows, pos, mode);
                assert_eq!(
                    policy(&mut gpu, &case, &cache),
                    Some(QsaDecodeAttentionPolicy::SplitKQ8 {
                        splits: QSA_DECODE_SPLITK_FP8_SPLITS
                    }),
                    "rows {rows} pos {pos}"
                );
                let want = run(&mut gpu, Route::Exact, &case, &cache);
                let mut routes = vec![Route::Production];
                routes.extend([1usize, 2, 7, 16, 32, 48].map(Route::Splits));
                for route in routes {
                    // One split holds the whole list: 36 B per entry + 256 B static.
                    if matches!(route, Route::Splits(1))
                        && max_selected(pos, rows) * 36 + 256 > 64 * 1024
                    {
                        continue;
                    }
                    let got = run(&mut gpu, route, &case, &cache);
                    let label = format!("{route:?} rows {rows} pos {pos} {mode:?}");
                    let e = compare(&want, &got, &label);
                    let rel = e.max_abs / e.ref_max.max(1e-30);
                    worst = worst.max(rel);
                    if let Route::Splits(1) = route {
                        single_bits += e.bitwise;
                        single_total += e.total;
                    }
                    if rel > REL_TOL {
                        fails.push(format!("{label}: rel {rel:e} (abs {:e})", e.max_abs));
                    }
                }
                cases += 1;
            }
        }
    }
    eprintln!(
        "qsa_splitk_q8_g8: {cases} cases x 7 routes, worst relative error {worst:e}; \
         one split bitwise {single_bits}/{single_total} elements"
    );
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
    cache.free(&mut gpu);
}

/// A row with no valid token outputs exact zeros through every route.
#[test]
#[ignore = "needs an exact gfx1151 or gfx1100 device"]
fn qsa_splitk_q8_g8_all_invalid_row_is_zero() {
    let mut gpu = init_gpu();
    let cache = Cache::build(&mut gpu, 0x08f8_0002);
    let mut rng = Rng(0x5eed_0802);
    for pos in [0usize, 100, 2047, 3000] {
        let case = make_case(&mut rng, 1, pos, Mode::AllInvalid);
        for route in [Route::Exact, Route::Production, Route::Splits(32)] {
            let got = run(&mut gpu, route, &case, &cache);
            assert!(
                got.iter().all(|v| *v == 0.0),
                "{route:?} pos {pos}: a row without a valid token must be zero"
            );
        }
    }
    cache.free(&mut gpu);
}

/// Cache rows at and past `visible` never reach the output: perturbing them
/// (two caches that agree on the visible prefix only) leaves every row's
/// bytes unchanged through the production route.
#[test]
#[ignore = "needs an exact gfx1151 or gfx1100 device"]
fn qsa_splitk_q8_g8_future_rows_are_invisible() {
    let mut gpu = init_gpu();
    let a = Cache::build(&mut gpu, 0x08f8_0003);
    let b = Cache::build(&mut gpu, 0x08f8_0003);
    // Overwrite b's rows [1100, FULL_CAP) with another cache's bytes.
    let c = Cache::build(&mut gpu, 0x08f8_9999);
    let tail = 1100 * ROW_BYTES;
    let total = FULL_CAP * ROW_BYTES;
    for (dst, src) in [(&b.k8, &c.k8), (&b.v8, &c.v8)] {
        let mut d = gpu.download_raw_bytes(dst).expect("download");
        let s = gpu.download_raw_bytes(src).expect("download");
        d[tail..total].copy_from_slice(&s[tail..total]);
        gpu.hip
            .memcpy_htod(&dst.buf, &d)
            .expect("upload perturbed cache");
    }
    sync(&gpu);
    let mut rng = Rng(0x5eed_0803);
    // rows end at visible = 1100 (position_start 1095, 5 rows): rows >= 1100 are future.
    let case = make_case(&mut rng, 5, 1095, Mode::Mixed);
    let ra = run(&mut gpu, Route::Production, &case, &a);
    let rb = run(&mut gpu, Route::Production, &case, &b);
    assert!(
        ra.iter().zip(&rb).all(|(x, y)| x.to_bits() == y.to_bits()),
        "future cache rows changed an output"
    );
    for cache in [a, b, c] {
        cache.free(&mut gpu);
    }
}

/// Diagnostic timing (not a performance claim): per-call time of the exact
/// per-head kernel and the split routes at a short and a saturated context.
#[test]
#[ignore = "needs an exact gfx1151 or gfx1100 device"]
fn qsa_splitk_q8_g8_timing_table() {
    let mut gpu = init_gpu();
    let cache = Cache::build(&mut gpu, 0x08f8_0004);
    let mut rng = Rng(0x5eed_0804);
    const CALLS: usize = 300;
    for pos in [127usize, 1000, 2047, 4090] {
        let case = make_case(&mut rng, 1, pos, Mode::Dense);
        let q = gpu.upload_f32(&case.q, &[case.q.len()]).expect("upload q");
        let sel_bytes: Vec<u8> = case.sel.iter().flat_map(|t| t.to_le_bytes()).collect();
        let sel = gpu
            .upload_raw(&sel_bytes, &[sel_bytes.len()])
            .expect("upload selected");
        let out = gpu.zeros(&[NH * HD], DType::F32).expect("out");
        let p = batch(&case, &q, &sel, &cache, &out);
        let time = |gpu: &mut Gpu, f: &dyn Fn(&mut Gpu)| -> f64 {
            for _ in 0..20 {
                f(gpu);
            }
            sync(gpu);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for _ in 0..CALLS {
                    f(gpu);
                }
                sync(gpu);
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / CALLS as f64);
            }
            best
        };
        let exact = time(&mut gpu, &|g| {
            indexed_attention_attention_batch_exact(g, &p).expect("exact")
        });
        let mut line = format!("pos {pos:5}: per-head {exact:7.2} us");
        for s in [8usize, 16, 24, 32, 48] {
            let t = time(&mut gpu, &|g| {
                indexed_attention_attention_splitk_q8_g8_for_test(g, &p, s).expect("split")
            });
            line.push_str(&format!(" | S{s} {t:6.2}"));
        }
        eprintln!("{line}");
        for t in [q, sel, out] {
            gpu.free_tensor(t).expect("free");
        }
    }
    cache.free(&mut gpu);
}

/// Planted wrong-split control. For each of the 32 slices of a dense 4000-position row, poison
/// the V row of that slice's first selected token (scale 64.0, all codes 127) in a copy of the
/// cache and run the production route on the copy: the output must differ from the pristine
/// route's by far more than `REL_TOL` (every slice contributes), and the same poisoned cache
/// through the exact reference must move by the same amount within tolerance (the oracle
/// compares like with like). A kernel that dropped or mis-bounded a slice leaves that poison
/// unseen and fails the first check.
#[test]
#[ignore = "needs an exact gfx1151 or gfx1100 device"]
fn qsa_splitk_q8_g8_planted_slice_control() {
    let mut gpu = init_gpu();
    let cache = Cache::build(&mut gpu, 0x08f8_0005);
    let mut rng = Rng(0x5eed_0805);
    let pos = 3999usize;
    let case = make_case(&mut rng, 1, pos, Mode::Dense);
    let len = selected_len(pos + 1);
    let per = len.div_ceil(QSA_DECODE_SPLITK_FP8_SPLITS);
    let clean = run(&mut gpu, Route::Production, &case, &cache);
    let ref_max = clean.iter().fold(0f64, |m, v| m.max((*v as f64).abs()));
    let tail_start = |tok: usize| tok * ROW_BYTES;
    let mut poison_row = vec![0u8; ROW_BYTES];
    for blk in 0..NKV * (HD / 32) {
        poison_row[blk * 34..blk * 34 + 2].copy_from_slice(&0x5400u16.to_le_bytes());
        poison_row[blk * 34 + 2..(blk + 1) * 34].fill(127);
    }
    let mut missed = Vec::new();
    for split in 0..QSA_DECODE_SPLITK_FP8_SPLITS {
        let rank = split * per;
        if rank >= len {
            continue;
        }
        // Dense mode: selected rank i is token i % visible.
        let token = rank % (pos + 1);
        let mut bytes = gpu.download_raw_bytes(&cache.v8).expect("download V");
        bytes[tail_start(token)..tail_start(token) + ROW_BYTES].copy_from_slice(&poison_row);
        let poisoned = Cache {
            k8: gpu
                .upload_raw(
                    &gpu.download_raw_bytes(&cache.k8).expect("K"),
                    &[FULL_CAP * ROW_BYTES],
                )
                .expect("copy K"),
            v8: gpu
                .upload_raw(&bytes, &[FULL_CAP * ROW_BYTES])
                .expect("poisoned V"),
        };
        let got = run(&mut gpu, Route::Production, &case, &poisoned);
        let want = run(&mut gpu, Route::Exact, &case, &poisoned);
        let moved = clean
            .iter()
            .zip(&got)
            .fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()));
        let tracks = compare(&want, &got, "poisoned");
        let rel_vs_exact = tracks.max_abs / tracks.ref_max.max(1e-30);
        eprintln!(
            "slice {split:2} token {token:4}: poison moved the output by {moved:e} (clean max {ref_max:e}), \
             route vs exact rel {rel_vs_exact:e}"
        );
        if moved < 100.0 * REL_TOL * ref_max || rel_vs_exact > REL_TOL {
            missed.push(split);
        }
        poisoned.free(&mut gpu);
    }
    assert!(
        missed.is_empty(),
        "poison unseen or mismatched in slices {missed:?}"
    );
    cache.free(&mut gpu);
}
