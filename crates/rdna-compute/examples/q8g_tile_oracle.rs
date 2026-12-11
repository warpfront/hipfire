// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte oracle + timing of the Q8G256 few-row output tiles (`gemv_q8g_*`) at the Qwen4-35B-A3B
//! verify shapes: the HC down (`M = 256, K = 8192`, K-split), the HC up (`M = 8192, K = 256`), the
//! shared down (`M = 2048, K = 512`) and the four-part router / selector / shared gate / up launch
//! (`M = 256, 1, 512, 512, K = 2048`).
//!
//! ```text
//! q8g_tile_oracle            # correctness (all shapes) + timing
//! q8g_tile_oracle --no-time  # correctness only
//! q8g_tile_oracle --time-only
//! ```
//!
//! Correctness, per shape, seed and `R` in `1..=8` (activation rows include +-0, subnormal,
//! all-zero and cancelling rows, scale words include zero, negative and subnormal f16): the
//! reference is the public `rows == 1` launch on each activation row alone (the decode kernel);
//! every output tile export of the shape's family (weight rows per wave `NO`, waves per workgroup,
//! register-pinned x chunks) and the public launcher at `R` must equal it word for word. Output
//! allocations carry 64 NaN-sentinel guard floats on both sides. Exit status is nonzero on any
//! mismatch.
//!
//! Timing: the weights of a shape are replicated to > 256 MiB and cycled so every launch reads cold
//! HBM, like 40 layers back to back. One `TIME` line per (shape, R, variant): device microseconds
//! per launch (event-timed run of back-to-back launches, median of passes taken round-robin over
//! the variants); `^` marks the tile the launcher took before, `*` the tile it takes now on
//! gfx1201, and `public` is the launcher itself.

use hip_bridge::KernargBlob;
use rdna_compute::{kernels, DType, Gpu, GpuTensor};

const GUARD: usize = 64;
const MAX_R: usize = 8;
const SWEEP_MODULE: &str = "qwen4_gemv_q8g_sweep";
const SEEDS: [u64; 2] = [0x7138_6732_3536_7431, 0x0123_4567_89ab_cdef];
const PASSES: usize = 9;
const RING_BYTES: usize = 256 << 20;

#[derive(Clone, Copy, PartialEq)]
enum Fam {
    /// `gemv_q8g_k4_rows_o{no}{tag}_r{R}`: K-split HC down with the HC activation epilogue.
    K4,
    /// `gemv_q8g_rows_g{G}_o{no}{tag}_r{R}`: plain rows GEMV, `G` records per row.
    Rows(usize),
    /// `gemv_q8g_multi_g8_o{no}{tag}_r{R}`: up to four K = 2048 weights in one launch.
    Multi,
}

#[derive(Clone)]
struct Var {
    no: usize,
    tag: &'static str,
    /// Waves per workgroup (rows / multi families; the K-split is always four waves).
    wpb: usize,
}

impl Var {
    fn label(&self) -> String {
        format!("o{}{}", self.no, self.tag)
    }
}

struct Shape {
    name: &'static str,
    fam: Fam,
    ms: Vec<usize>,
    k: usize,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
}

/// Finite f16 scale word: subnormal, zero, negative and normal values mixed.
fn f16_word(rng: &mut Rng) -> u16 {
    let sign = if rng.below(2) == 0 { 0 } else { 0x8000 };
    match rng.below(8) {
        0 => sign | (1 + rng.below(0x3ff) as u16),
        1 => sign,
        2 => 0x8000 | (1 + rng.below(0x3ff) as u16),
        _ => sign | ((5 + rng.below(20) as u16) << 10) | rng.below(0x400) as u16,
    }
}

/// A Q8G256 `[m, k]` weight: per 272-byte record 256 random codes then eight f16 scales.
fn gen_weights(m: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let mut bytes = vec![0u8; m * (k / 256) * 272];
    for rec in bytes.chunks_exact_mut(272) {
        for b in &mut rec[..256] {
            *b = rng.next() as u8;
        }
        for h in 0..8 {
            rec[256 + h * 2..258 + h * 2].copy_from_slice(&f16_word(rng).to_le_bytes());
        }
    }
    bytes
}

fn wide(rng: &mut Rng, lo: i32, hi: i32) -> f32 {
    let e = lo + rng.below((hi - lo + 1) as u64) as i32;
    let sign = (rng.below(2) as u32) << 31;
    f32::from_bits(sign | (((e + 127) as u32) << 23) | (rng.next() as u32 & 0x7f_ffff))
}

fn gen_x_row(r: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let mut v = Vec::with_capacity(k);
    match r % 8 {
        0 => (0..k).for_each(|_| v.push(wide(rng, -20, 20))),
        1 => (0..k).for_each(|_| v.push(wide(rng, -60, -30))),
        2 => (0..k).for_each(|_| v.push(wide(rng, 10, 25))),
        3 => (0..k).for_each(|_| {
            v.push(match rng.below(4) {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(rng.next() as u32 & 0x7f_ffff),
                _ => f32::from_bits(0x8000_0000 | (rng.next() as u32 & 0x7f_ffff)),
            })
        }),
        4 => {
            while v.len() < k {
                let a = wide(rng, -20, 20);
                v.push(a);
                v.push(-a);
            }
            v.truncate(k);
        }
        5 => v.resize(k, 0.0),
        6 => (0..k).for_each(|_| {
            v.push(match rng.below(3) {
                0 => wide(rng, -20, 20),
                1 => 0.0,
                _ => f32::from_bits(rng.next() as u32 & 0x7f_ffff),
            })
        }),
        _ => {
            let c = rng.below(61) as i32 - 30;
            (0..k).for_each(|_| v.push(wide(rng, c - 3, c + 3)));
        }
    }
    v
}

fn err<E: std::fmt::Debug>(e: E) -> String {
    format!("{e:?}")
}

fn shapes() -> Vec<Shape> {
    vec![
        Shape {
            name: "hc_down",
            fam: Fam::K4,
            ms: vec![256],
            k: 8192,
        },
        Shape {
            name: "hc_up",
            fam: Fam::Rows(1),
            ms: vec![8192],
            k: 256,
        },
        Shape {
            name: "shared_down",
            fam: Fam::Rows(2),
            ms: vec![2048],
            k: 512,
        },
        Shape {
            name: "router_sel_gate_up",
            fam: Fam::Multi,
            ms: vec![256, 1, 512, 512],
            k: 2048,
        },
    ]
}

/// Every output tile export of a family the sweep covers.
fn variants(fam: Fam) -> Vec<Var> {
    let v = |no, tag, wpb| Var { no, tag, wpb };
    match fam {
        Fam::K4 => vec![v(1, "", 4), v(2, "", 4), v(1, "_pin", 4), v(2, "_pin", 4)],
        Fam::Rows(_) => vec![
            v(1, "", 2),
            v(2, "", 2),
            v(1, "_w4", 4),
            v(2, "_w4", 4),
            v(1, "_w1", 1),
            v(2, "_w1", 1),
            v(1, "_pin", 2),
            v(2, "_pin", 2),
        ],
        Fam::Multi => vec![v(1, "", 2), v(2, "", 2)],
    }
}

fn symbol(fam: Fam, v: &Var, rows: usize) -> String {
    match fam {
        Fam::K4 => format!("gemv_q8g_k4_rows_o{}{}_r{rows}", v.no, v.tag),
        Fam::Rows(g) => format!("gemv_q8g_rows_g{g}_o{}{}_r{rows}", v.no, v.tag),
        Fam::Multi => format!("gemv_q8g_multi_g8_o{}{}_r{rows}", v.no, v.tag),
    }
}

struct Set {
    ws: Vec<GpuTensor>,
}

fn upload_set(gpu: &mut Gpu, hosts: &[Vec<u8>], ms: &[usize], k: usize) -> Result<Set, String> {
    let mut ws = Vec::new();
    for (h, &m) in hosts.iter().zip(ms) {
        let mut t = gpu.upload_raw(h, &[m, k]).map_err(err)?;
        t.dtype = DType::Q8G256;
        ws.push(t);
    }
    Ok(Set { ws })
}

/// One export by symbol. `x` holds `rows` activation rows, `ys[p]` is `[rows, ms[p]]`.
#[allow(clippy::too_many_arguments)]
fn launch_sym(
    gpu: &Gpu,
    sh: &Shape,
    v: &Var,
    rows: usize,
    set: &Set,
    x: &GpuTensor,
    ys: &[GpuTensor],
    act: Option<f32>,
) -> Result<(), String> {
    let sym = symbol(sh.fam, v, rows);
    let mut b = KernargBlob::new();
    let (grid, block);
    match sh.fam {
        Fam::K4 => {
            b.push_ptr(set.ws[0].buf.as_ptr());
            b.push_ptr(x.buf.as_ptr());
            b.push_ptr(ys[0].buf.as_ptr());
            b.push_i32(sh.ms[0] as i32);
            b.push_f32(act.unwrap_or(1.0));
            b.push_i32(i32::from(act.is_some()));
            grid = sh.ms[0].div_ceil(v.no);
            block = 128;
        }
        Fam::Rows(_) => {
            b.push_ptr(set.ws[0].buf.as_ptr());
            b.push_ptr(x.buf.as_ptr());
            b.push_ptr(ys[0].buf.as_ptr());
            b.push_i32(sh.ms[0] as i32);
            grid = sh.ms[0].div_ceil(v.wpb * v.no);
            block = 32 * v.wpb;
        }
        Fam::Multi => {
            for w in &set.ws {
                b.push_ptr(w.buf.as_ptr());
            }
            for y in ys {
                b.push_ptr(y.buf.as_ptr());
            }
            b.push_ptr(x.buf.as_ptr());
            for &m in &sh.ms {
                b.push_i32(m as i32);
            }
            let tiles: usize = sh.ms.iter().map(|m| m.div_ceil(v.no)).sum();
            grid = tiles.div_ceil(v.wpb);
            block = 32 * v.wpb;
        }
    }
    gpu.launch_kernel_blob(
        &sym,
        [grid as u32, 1, 1],
        [block as u32, 1, 1],
        0,
        b.as_mut_slice(),
    )
    .map_err(err)
}

/// The public launcher at `rows` (the product tile choice).
fn launch_public(
    gpu: &mut Gpu,
    sh: &Shape,
    rows: usize,
    set: &Set,
    x: &GpuTensor,
    ys: &[GpuTensor],
    act: Option<f32>,
) -> Result<(), String> {
    match sh.fam {
        Fam::K4 => gpu
            .gemv_q8g_hc_down_rows(&set.ws[0], x, &ys[0], sh.ms[0], sh.k, act, rows)
            .map_err(err),
        Fam::Rows(_) => gpu
            .gemv_q8g_rows(&set.ws[0], x, &ys[0], sh.ms[0], sh.k, rows)
            .map_err(err),
        Fam::Multi => {
            let parts: Vec<(&GpuTensor, &GpuTensor, usize)> = set
                .ws
                .iter()
                .zip(ys)
                .zip(&sh.ms)
                .map(|((w, y), &m)| (w, y, m))
                .collect();
            gpu.gemv_q8g_multi(&parts, x, sh.k, rows).map_err(err)
        }
    }
}

fn alloc_ys(gpu: &mut Gpu, ms: &[usize]) -> Result<Vec<GpuTensor>, String> {
    let mut ys = Vec::new();
    for &m in ms {
        let t = gpu
            .alloc_tensor(&[2 * GUARD + MAX_R * m], DType::F32)
            .map_err(err)?;
        gpu.hip.memset(&t.buf, 0xff, t.buf.size()).map_err(err)?;
        ys.push(t);
    }
    Ok(ys)
}

#[derive(Default)]
struct Stats {
    cells: u64,
    words: u64,
    mismatches: u64,
}

/// Compare every word of each output allocation with the reference rows `refs[r][p]`.
fn check(
    gpu: &Gpu,
    ys: &[GpuTensor],
    ms: &[usize],
    rows: usize,
    refs: &[Vec<Vec<f32>>],
    tag: &str,
    st: &mut Stats,
) -> Result<(), String> {
    st.cells += 1;
    for (p, y) in ys.iter().enumerate() {
        let m = ms[p];
        let got = gpu.download_f32(y).map_err(err)?;
        let mut bad = 0u64;
        for (i, g) in got.iter().enumerate() {
            let want = if i < GUARD || i >= GUARD + rows * m {
                0xffff_ffffu32
            } else {
                let j = i - GUARD;
                refs[j / m][p][j % m].to_bits()
            };
            if g.to_bits() != want {
                bad += 1;
                if bad <= 3 {
                    eprintln!(
                        "MISMATCH {tag} part {p} word {i}: got {:#010x} want {want:#010x}",
                        g.to_bits()
                    );
                }
            }
        }
        st.words += got.len() as u64;
        st.mismatches += bad;
    }
    Ok(())
}

/// Run the public launcher once at every row count, before the sweep module is compiled: the
/// product exports load through the launcher's own `ensure_kernel`, so a launcher that names an
/// export it does not load fails here (the sweep module defines the same symbols).
fn load_public(gpu: &mut Gpu, sh: &Shape) -> Result<(), String> {
    let hosts: Vec<Vec<u8>> = sh
        .ms
        .iter()
        .map(|&m| vec![0u8; m * (sh.k / 256) * 272])
        .collect();
    let set = upload_set(gpu, &hosts, &sh.ms, sh.k)?;
    let x = gpu
        .upload_f32(&vec![0.0f32; MAX_R * sh.k], &[MAX_R, sh.k])
        .map_err(err)?;
    let ys = alloc_ys(gpu, &sh.ms)?;
    for rows in 1..=MAX_R {
        let xr = x.sub_offset(0, rows * sh.k);
        let views: Vec<GpuTensor> = ys
            .iter()
            .zip(&sh.ms)
            .map(|(y, &m)| y.sub_offset(GUARD, rows * m))
            .collect();
        launch_public(gpu, sh, rows, &set, &xr, &views, Some(0.25))?;
    }
    gpu.hip.device_synchronize().map_err(err)
}

/// Compile the module with every sweep export (`Q8G_SWEEP`) under its own module name and load the
/// exports of a shape's family.
fn preload(gpu: &mut Gpu, sh: &Shape) -> Result<(), String> {
    let src = format!("#define Q8G_SWEEP 1\n{}", kernels::QWEN4_GEMV_Q8G_SRC);
    for v in variants(sh.fam) {
        for rows in 1..=MAX_R {
            gpu.ensure_kernel_public(SWEEP_MODULE, &src, &symbol(sh.fam, &v, rows))
                .map_err(err)?;
        }
    }
    Ok(())
}

fn run_shape(gpu: &mut Gpu, sh: &Shape, seed: u64, st: &mut Stats) -> Result<(), String> {
    let k = sh.k;
    let mut rng = Rng(seed ^ (k as u64) ^ ((sh.ms[0] as u64) << 20) ^ 0x9e37_79b9_7f4a_7c15);
    let hosts: Vec<Vec<u8>> = sh.ms.iter().map(|&m| gen_weights(m, k, &mut rng)).collect();
    let mut xh = Vec::new();
    for r in 0..MAX_R {
        xh.extend(gen_x_row(r, k, &mut rng));
    }
    let set = upload_set(gpu, &hosts, &sh.ms, k)?;
    let x = gpu.upload_f32(&xh, &[MAX_R, k]).map_err(err)?;
    let acts: &[Option<f32>] = if sh.fam == Fam::K4 {
        &[None, Some(0.25)]
    } else {
        &[None]
    };
    for &act in acts {
        // Reference: the public one-row launch (the decode kernel) on each activation row alone.
        let mut refs: Vec<Vec<Vec<f32>>> = Vec::new();
        for r in 0..MAX_R {
            let xr = x.sub_offset(r * k, k);
            let ys = alloc_ys(gpu, &sh.ms)?;
            let views: Vec<GpuTensor> = ys
                .iter()
                .zip(&sh.ms)
                .map(|(y, &m)| y.sub_offset(GUARD, m))
                .collect();
            launch_public(gpu, sh, 1, &set, &xr, &views, act)?;
            let mut row = Vec::new();
            for (y, &m) in ys.iter().zip(&sh.ms) {
                let all = gpu.download_f32(y).map_err(err)?;
                row.push(all[GUARD..GUARD + m].to_vec());
            }
            refs.push(row);
        }
        for rows in 1..=MAX_R {
            let xr = x.sub_offset(0, rows * k);
            let run = |gpu: &mut Gpu,
                       tag: &str,
                       st: &mut Stats,
                       f: &dyn Fn(&mut Gpu, &[GpuTensor]) -> Result<(), String>|
             -> Result<(), String> {
                let ys = alloc_ys(gpu, &sh.ms)?;
                let views: Vec<GpuTensor> = ys
                    .iter()
                    .zip(&sh.ms)
                    .map(|(y, &m)| y.sub_offset(GUARD, rows * m))
                    .collect();
                f(gpu, &views)?;
                check(gpu, &ys, &sh.ms, rows, &refs, tag, st)
            };
            let tag = format!("{} act={act:?} R={rows} public", sh.name);
            run(gpu, &tag, st, &|g, ys| {
                launch_public(g, sh, rows, &set, &xr, ys, act)
            })?;
            for v in variants(sh.fam) {
                let tag = format!("{} act={act:?} R={rows} {}", sh.name, v.label());
                run(gpu, &tag, st, &|g, ys| {
                    launch_sym(g, sh, &v, rows, &set, &xr, ys, act)
                })?;
            }
        }
    }
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Device microseconds per launch of `iters` back-to-back launches.
fn event_us(
    gpu: &mut Gpu,
    iters: usize,
    f: &mut dyn FnMut(&mut Gpu, usize) -> Result<(), String>,
) -> Result<f64, String> {
    let start = gpu.hip.event_create().map_err(err)?;
    let stop = gpu.hip.event_create().map_err(err)?;
    gpu.hip.event_record(&start, None).map_err(err)?;
    for i in 0..iters {
        f(gpu, i)?;
    }
    gpu.hip.event_record(&stop, None).map_err(err)?;
    gpu.hip.event_synchronize(&stop).map_err(err)?;
    let ms = gpu.hip.event_elapsed_ms(&start, &stop).map_err(err)?;
    let _ = gpu.hip.event_destroy(start);
    let _ = gpu.hip.event_destroy(stop);
    Ok(ms as f64 * 1000.0 / iters as f64)
}

/// The tile the launcher took before this sweep (label), `^` in the table.
fn old_tile(fam: Fam, rows: usize) -> &'static str {
    match fam {
        Fam::K4 | Fam::Multi => "o1",
        Fam::Rows(1) => {
            if rows <= 3 {
                "o2"
            } else {
                "o1"
            }
        }
        Fam::Rows(_) => "o2",
    }
}

/// The tile the public launcher takes on gfx1201 now (label), `*` in the table.
fn new_tile(fam: Fam, rows: usize) -> &'static str {
    match (fam, rows) {
        (Fam::K4, 5 | 8) => "o2_pin",
        (Fam::Rows(1), 2..=8) => "o1_w1",
        (Fam::Multi, 5 | 6 | 8) => "o2",
        _ => old_tile(fam, rows),
    }
}

fn time_shape(gpu: &mut Gpu, sh: &Shape) -> Result<(), String> {
    let k = sh.k;
    let mut rng = Rng(SEEDS[0] ^ (k as u64));
    let hosts: Vec<Vec<u8>> = sh.ms.iter().map(|&m| gen_weights(m, k, &mut rng)).collect();
    let bytes: usize = sh.ms.iter().map(|m| m * (k / 256) * 272).sum();
    let copies = RING_BYTES.div_ceil(bytes).clamp(2, 512);
    let mut sets = Vec::new();
    for _ in 0..copies {
        sets.push(upload_set(gpu, &hosts, &sh.ms, k)?);
    }
    let mut xh = Vec::new();
    for r in 0..MAX_R {
        xh.extend(gen_x_row(r, k, &mut rng));
    }
    let x = gpu.upload_f32(&xh, &[MAX_R, k]).map_err(err)?;
    let ys = alloc_ys(gpu, &sh.ms)?;
    let vars = variants(sh.fam);
    let iters = (copies * 2).max(160);
    let act = (sh.fam == Fam::K4).then_some(0.25f32);
    // Warm every export once.
    for rows in 1..=MAX_R {
        let xr = x.sub_offset(0, rows * k);
        let views: Vec<GpuTensor> = ys
            .iter()
            .zip(&sh.ms)
            .map(|(y, &m)| y.sub_offset(GUARD, rows * m))
            .collect();
        for v in &vars {
            launch_sym(gpu, sh, v, rows, &sets[0], &xr, &views, act)?;
        }
        launch_public(gpu, sh, rows, &sets[0], &xr, &views, act)?;
    }
    gpu.hip.device_synchronize().map_err(err)?;
    for rows in 1..=MAX_R {
        let xr = x.sub_offset(0, rows * k);
        let views: Vec<GpuTensor> = ys
            .iter()
            .zip(&sh.ms)
            .map(|(y, &m)| y.sub_offset(GUARD, rows * m))
            .collect();
        // arm 0 = the public launcher, arms 1.. = the exports.
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); vars.len() + 1];
        for _ in 0..PASSES {
            for arm in 0..=vars.len() {
                let us = event_us(gpu, iters, &mut |g, i| {
                    let set = &sets[i % copies];
                    if arm == 0 {
                        launch_public(g, sh, rows, set, &xr, &views, act)
                    } else {
                        launch_sym(g, sh, &vars[arm - 1], rows, set, &xr, &views, act)
                    }
                })?;
                samples[arm].push(us);
            }
        }
        let (old, new) = (old_tile(sh.fam, rows), new_tile(sh.fam, rows));
        for (arm, s) in samples.iter_mut().enumerate() {
            let label = if arm == 0 {
                "public".to_string()
            } else {
                let l = vars[arm - 1].label();
                let star = if l == new { "*" } else { "" };
                let caret = if l == old { "^" } else { "" };
                format!("{l}{star}{caret}")
            };
            println!(
                "TIME {} M={} K={} R={rows} {label} us={:.2}",
                sh.name,
                sh.ms.iter().sum::<usize>(),
                k,
                median(s)
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let do_time = !args.iter().any(|a| a == "--no-time");
    let do_check = !args.iter().any(|a| a == "--time-only");
    let mut gpu = Gpu::init().map_err(err)?;
    let arch = gpu.arch.clone();
    let mut st = Stats::default();
    for sh in shapes() {
        load_public(&mut gpu, &sh)?;
    }
    for sh in shapes() {
        preload(&mut gpu, &sh)?;
    }
    if do_check {
        for sh in shapes() {
            for seed in SEEDS {
                let before = st.mismatches;
                run_shape(&mut gpu, &sh, seed, &mut st)?;
                eprintln!(
                    "{} seed {seed:#x}: mismatches so far {} (+{})",
                    sh.name,
                    st.mismatches,
                    st.mismatches - before
                );
            }
        }
        println!(
            "q8g_tile_oracle arch={arch} cells={} words={} mismatches={}",
            st.cells, st.words, st.mismatches
        );
        if st.mismatches != 0 {
            std::process::exit(1);
        }
    }
    if do_time {
        for sh in shapes() {
            time_shape(&mut gpu, &sh)?;
        }
    }
    Ok(())
}
