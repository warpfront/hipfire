// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte oracle + microbench: the Qwen4-35B-A3B few-row (2..=8) verify BF16 GEMV family on exact
//! gfx1201, at the 35B shapes, on REAL weights (HFQM container, read-only, layers 0..40) or
//! `--synthetic`.
//!
//! Cases (the BF16 launch sites of one verify window; `per window` = launches per R = 3 window):
//!   router 256x2048, selector 1x2048, gate / up 512x2048 (x80), shared down 2048x512 (x40),
//!   HC up 8192x256 (x2), merged gate-side launches (selector+gate+up, router+selector+gate+up),
//!   HC block-inject 4x8192 and HC down 256x8192 with `hc_act` (k4).
//!
//! Variants (all arms are checked word for word against the per-row singleton
//! `gemv_bf16_xf32` / `gemv_bf16_xf32_k4`, outputs sentinel-poisoned, guard words each side):
//!   inc          the routed incumbent launcher (`gemv_bf16_xf32_x4_rows` / `_k4_rows`)
//!   x4:w<W>o<NO>f<FG>p<WP>   `gemv_bf16_xf32_x4_rows_otile_body` template, W waves per block,
//!                            NO outputs per wave, FG pipelined groups, WP weight lookahead
//!   k4:o<NO>f<FG>p<WP>       the k4 template
//!   tile:<m1t4|m2t4u10|m4t4|m4t4u5>   the all-rows x4 tiles, direct
//!
//!   cargo run --release -p rdna-compute --features lab --example bf16_rows35_bench -- \
//!     (--model PATH | --synthetic) [--rows 2,3,4] [--cases a,b] [--x4 w1o1f0p0,...] \
//!     [--k4 o2f8p4,...] [--tiles] [--reps N] [--no-check] [--no-time]
//!
//! Timing is a hipGraph of CALLS launches over a weight ring (>= 192 MiB per matrix, so the
//! weights stream from DRAM as they do in a decode step); the figure is us per launch including
//! the graph's inter-kernel gap.

use hip_bridge::KernargBlob;
use rdna_compute::gemv::Bf16AllRowsTile;
use rdna_compute::kernels::QWEN4_GEMV_BF16_XF32_OTILE_SRC;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

const GUARD: usize = 64;
const SENTINEL: u32 = 0x7fc0_beef;
const LAYERS: usize = 40;
const RING_BYTES: usize = 192 << 20;
const MAXR: usize = 8;
const MODULE: &str = "bf16_rows35_bench";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

// ---- minimal HFQM index reader -------------------------------------------------------------

struct Hfq {
    file: File,
    tensors: BTreeMap<String, (u64, u64, Vec<u32>, u8)>,
}

impl Hfq {
    fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut hdr = [0u8; 32];
        file.read_exact_at(&mut hdr, 0)
            .map_err(|e| format!("header {path}: {e}"))?;
        if &hdr[..4] != b"HFQM" {
            return Err(format!("{path}: not an HFQM container"));
        }
        let n = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let meta_off = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let data_off = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let mut meta = vec![0u8; (data_off - meta_off) as usize];
        file.read_exact_at(&mut meta, meta_off)
            .map_err(|e| format!("index {path}: {e}"))?;
        let (mut depth, mut in_str, mut esc, mut end) = (0i32, false, false, 0usize);
        for (i, &b) in meta.iter().enumerate() {
            if esc {
                esc = false;
                continue;
            }
            if b == b'\\' && in_str {
                esc = true;
                continue;
            }
            if b == b'"' {
                in_str = !in_str;
                continue;
            }
            if !in_str {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        end = i + 1;
                        break;
                    }
                }
            }
        }
        if end == 0 {
            return Err(format!("{path}: metadata JSON not terminated"));
        }
        let mut pos = end;
        let idx_n = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
        if idx_n != n {
            return Err(format!("{path}: tensor count {idx_n} != {n}"));
        }
        pos += 4;
        let mut off = data_off;
        let mut tensors = BTreeMap::new();
        for _ in 0..n {
            let nl = u16::from_le_bytes(meta[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            let name = String::from_utf8_lossy(&meta[pos..pos + nl]).to_string();
            pos += nl;
            let qt = meta[pos];
            let nd = meta[pos + 1] as usize;
            pos += 2;
            let shape: Vec<u32> = (0..nd)
                .map(|d| u32::from_le_bytes(meta[pos + 4 * d..pos + 4 * d + 4].try_into().unwrap()))
                .collect();
            pos += 4 * nd;
            pos += 4;
            let size = u64::from_le_bytes(meta[pos..pos + 8].try_into().unwrap());
            pos += 8;
            tensors.insert(name, (off, size, shape, qt));
            off += size;
        }
        Ok(Hfq { file, tensors })
    }

    fn bf16(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        let (off, size, shape, qt) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor {name} missing"))?;
        if *qt != 16 {
            return Err(format!("{name}: not BF16 (quant type {qt})"));
        }
        if shape.as_slice() != [rows as u32, cols as u32] || *size as usize != rows * cols * 2 {
            return Err(format!(
                "{name}: shape {shape:?} / size {size} != [{rows}, {cols}]"
            ));
        }
        let mut buf = vec![0u8; *size as usize];
        self.file
            .read_exact_at(&mut buf, *off)
            .map_err(|e| format!("{name}: read: {e}"))?;
        Ok(buf)
    }
}

fn synth_bf16(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(2 * n);
    for _ in 0..n {
        let v = if rng.below(50) == 0 {
            0.0
        } else {
            (rng.unit() * 2.0 - 1.0) * 0.1
        };
        b.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    b
}

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> T {
    r.unwrap_or_else(|e| panic!("{what}: {e:?}"))
}

fn upload_bf16(gpu: &mut Gpu, bytes: &[u8], m: usize, k: usize) -> GpuTensor {
    assert_eq!(bytes.len(), m * k * 2);
    let mut t = gpu.alloc_tensor(&[bytes.len()], DType::Raw).expect("alloc");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
    t.dtype = DType::BF16;
    t.shape = vec![m, k];
    t
}

/// A weight ring: `slots` copies of (real) layer data.
struct Ring {
    m: usize,
    k: usize,
    slots: Vec<GpuTensor>,
}

fn load_ring(
    gpu: &mut Gpu,
    hfq: &Option<Hfq>,
    name: &dyn Fn(usize) -> String,
    m: usize,
    k: usize,
    rng: &mut Rng,
    src: &mut String,
) -> Ring {
    let bytes = m * k * 2;
    let n = RING_BYTES.div_ceil(bytes).clamp(2, 512);
    let mut host: Vec<Vec<u8>> = Vec::new();
    for l in 0..LAYERS {
        match hfq {
            Some(h) => match h.bf16(&name(l), m, k) {
                Ok(b) => host.push(b),
                Err(e) => {
                    if src.is_empty() {
                        *src = format!("synthetic fallback: {e}");
                    }
                    host.push(synth_bf16(rng, m * k))
                }
            },
            None => host.push(synth_bf16(rng, m * k)),
        }
        if l + 1 >= n.min(LAYERS) && hfq.is_none() {
            break;
        }
    }
    let slots = (0..n)
        .map(|s| upload_bf16(gpu, &host[s % host.len()], m, k))
        .collect();
    Ring { m, k, slots }
}

// ---- cases -----------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    X4,
    K4,
}

struct Case {
    name: &'static str,
    kind: Kind,
    /// (ring index, M) per part (1..=4); K from the first ring.
    parts: Vec<usize>,
    k: usize,
    act: Option<f32>,
    per_window: f64,
}

// ---- variants --------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Var {
    Inc,
    X4 {
        w: usize,
        no: usize,
        fg: usize,
        wp: usize,
    },
    K4 {
        no: usize,
        fg: usize,
        wp: usize,
    },
    Tile(Bf16AllRowsTile),
}

impl Var {
    fn label(&self) -> String {
        match *self {
            Var::Inc => "inc".into(),
            Var::X4 { w, no, fg, wp } => format!("x4:w{w}o{no}f{fg}p{wp}"),
            Var::K4 { no, fg, wp } => format!("k4:o{no}f{fg}p{wp}"),
            Var::Tile(t) => format!("tile:{}", t.entry().rsplit("allrows_").next().unwrap()),
        }
    }
    fn fname(&self, r: usize) -> String {
        match *self {
            Var::X4 { w, no, fg, wp } => format!("b35_x4_w{w}_o{no}_f{fg}_p{wp}_r{r}"),
            Var::K4 { no, fg, wp } => format!("b35_k4_o{no}_f{fg}_p{wp}_r{r}"),
            _ => unreachable!(),
        }
    }
}

fn parse_num(s: &str, tag: char) -> Option<(usize, &str)> {
    let s = s.strip_prefix(tag)?;
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    Some((s[..end].parse().ok()?, &s[end..]))
}

fn parse_x4(s: &str) -> Var {
    let (w, s) = parse_num(s, 'w').expect("w");
    let (no, s) = parse_num(s, 'o').expect("o");
    let (fg, s) = parse_num(s, 'f').expect("f");
    let (wp, _) = parse_num(s, 'p').expect("p");
    Var::X4 { w, no, fg, wp }
}

fn parse_k4(s: &str) -> Var {
    let (no, s) = parse_num(s, 'o').expect("o");
    let (fg, s) = parse_num(s, 'f').expect("f");
    let (wp, _) = parse_num(s, 'p').expect("p");
    Var::K4 { no, fg, wp }
}

fn gen_source(rows: &[usize], vars: &[Var]) -> String {
    let mut s = String::from(QWEN4_GEMV_BF16_XF32_OTILE_SRC);
    s.push('\n');
    for v in vars {
        for &r in rows {
            match *v {
                Var::X4 { w, no, fg, wp } => {
                    s.push_str(&format!(
                        r#"__launch_bounds__({tpb}) extern "C" __global__ void {name}(
    const unsigned short* __restrict__ W0, const unsigned short* __restrict__ W1,
    const unsigned short* __restrict__ W2, const unsigned short* __restrict__ W3,
    const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3, int M0, int M1, int M2, int M3, int K) {{
    gemv_bf16_xf32_x4_rows_otile_body<{r}, {no}, {fg}, {wp}>(
        W0, W1, W2, W3, x, y0, y1, y2, y3, M0, M1, M2, M3, K,
        (int)(blockIdx.x * {w} + (threadIdx.x >> 5)));
}}
"#,
                        tpb = 32 * w,
                        name = v.fname(r),
                    ));
                }
                Var::K4 { no, fg, wp } => {
                    s.push_str(&format!(
                        r#"__launch_bounds__(128) extern "C" __global__ void {name}(
    const unsigned short* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    int M, int K, float scale, int hc_act) {{
    gemv_bf16_xf32_k4_rows_otile_body<{r}, {no}, {fg}, {wp}>(W, x, y, M, K, scale, hc_act);
}}
"#,
                        name = v.fname(r),
                    ));
                }
                _ => {}
            }
        }
    }
    s
}

// ---- run -------------------------------------------------------------------------------------

struct Out {
    whole: GpuTensor,
    n: usize,
}

fn alloc_out(gpu: &mut Gpu, n: usize) -> Out {
    let whole = gpu
        .alloc_tensor(&[n + 2 * GUARD], DType::F32)
        .expect("alloc out");
    Out { whole, n }
}

impl Out {
    fn live(&self) -> GpuTensor {
        self.whole.sub_offset(GUARD, self.n)
    }
    fn poison(&self, gpu: &Gpu) {
        gpu.hip.device_synchronize().expect("sync");
        let bytes: Vec<u8> = SENTINEL.to_le_bytes().repeat(self.n + 2 * GUARD);
        gpu.hip
            .memcpy_htod(&self.whole.buf, &bytes)
            .expect("poison");
    }
    fn fetch(&self, gpu: &Gpu) -> Vec<u32> {
        gpu.hip.device_synchronize().expect("sync");
        gpu.download_f32(&self.whole)
            .expect("download")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }
}

struct Ctx {
    rings: Vec<Ring>,
    x: GpuTensor,
}

struct Launch<'a> {
    case: &'a Case,
    ctx: &'a Ctx,
    x: &'a GpuTensor,
    outs: &'a [Out],
    r: usize,
    slot: usize,
}

fn parts_of<'a>(l: &Launch<'a>, ys: &'a [GpuTensor]) -> [(&'a GpuTensor, &'a GpuTensor, usize); 4] {
    let part = |i: usize| {
        let j = i.min(l.case.parts.len() - 1);
        let ring = &l.ctx.rings[l.case.parts[j]];
        let w = &ring.slots[l.slot % ring.slots.len()];
        (w, &ys[j], if i < l.case.parts.len() { ring.m } else { 0 })
    };
    [part(0), part(1), part(2), part(3)]
}

fn blob_x4(l: &Launch, ys: &[GpuTensor]) -> KernargBlob {
    let p = parts_of(l, ys);
    let mut b = KernargBlob::new();
    for (w, _, _) in &p {
        b.push_ptr(w.buf.as_ptr() as *const c_void);
    }
    b.push_ptr(l.x.buf.as_ptr() as *const c_void);
    for (_, y, _) in &p {
        b.push_ptr(y.buf.as_ptr() as *const c_void);
    }
    for (_, _, m) in &p {
        b.push_i32(*m as i32);
    }
    b.push_i32(l.case.k as i32);
    b
}

/// One launch of `var` for `l`; direct kernels push their kernarg blob into `keep`.
fn launch(gpu: &mut Gpu, var: Var, l: &Launch, keep: &mut Vec<KernargBlob>) {
    let ys: Vec<GpuTensor> = l.outs.iter().map(|o| o.live()).collect();
    let k = l.case.k;
    let x = l.x;
    match (var, l.case.kind) {
        (Var::Inc, Kind::X4) => {
            let p = parts_of(l, &ys);
            hip(gpu.gemv_bf16_xf32_x4_rows(p, x, k, l.r), "inc x4");
        }
        (Var::Inc, Kind::K4) => {
            let ring = &l.ctx.rings[l.case.parts[0]];
            let w = &ring.slots[l.slot % ring.slots.len()];
            hip(
                gpu.gemv_bf16_xf32_k4_rows(w, x, &ys[0], ring.m, k, l.case.act, l.r),
                "inc k4",
            );
        }
        (Var::Tile(t), Kind::X4) => {
            let p = parts_of(l, &ys);
            hip(
                gpu.gemv_bf16_xf32_x4_rows_allrows_tile(t, p, x, k, l.r),
                "tile",
            );
        }
        (Var::X4 { w, no, .. }, Kind::X4) => {
            let mut b = blob_x4(l, &ys);
            b.pad_to(16);
            let tiles: usize = l
                .case
                .parts
                .iter()
                .map(|&pi| l.ctx.rings[pi].m.div_ceil(no))
                .sum();
            keep.push(b);
            let blob = keep.last_mut().unwrap();
            hip(
                gpu.launch_kernel_blob(
                    &var.fname(l.r),
                    [tiles.div_ceil(w) as u32, 1, 1],
                    [32 * w as u32, 1, 1],
                    0,
                    blob.as_mut_slice(),
                ),
                "x4 var",
            );
        }
        (Var::K4 { no, .. }, Kind::K4) => {
            let ring = &l.ctx.rings[l.case.parts[0]];
            let w = &ring.slots[l.slot % ring.slots.len()];
            let mut b = KernargBlob::new();
            b.push_ptr(w.buf.as_ptr() as *const c_void);
            b.push_ptr(x.buf.as_ptr() as *const c_void);
            b.push_ptr(ys[0].buf.as_ptr() as *const c_void);
            b.push_i32(ring.m as i32);
            b.push_i32(k as i32);
            b.push_f32(l.case.act.unwrap_or(1.0));
            b.push_i32(i32::from(l.case.act.is_some()));
            b.pad_to(16);
            keep.push(b);
            let blob = keep.last_mut().unwrap();
            hip(
                gpu.launch_kernel_blob(
                    &var.fname(l.r),
                    [ring.m.div_ceil(no) as u32, 1, 1],
                    [128, 1, 1],
                    0,
                    blob.as_mut_slice(),
                ),
                "k4 var",
            );
        }
        _ => panic!("variant {var:?} does not apply to this case"),
    }
}

fn applies(var: Var, c: &Case) -> bool {
    match (var, c.kind) {
        (Var::Inc, _) => true,
        (Var::X4 { .. } | Var::Tile(_), Kind::X4) => true,
        (Var::K4 { .. }, Kind::K4) => true,
        _ => false,
    }
}

/// Reference words: per-row singleton launches per part.
fn reference(gpu: &mut Gpu, c: &Case, ctx: &Ctx, slot: usize, r: usize) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for &pi in &c.parts {
        let ring = &ctx.rings[pi];
        let w = &ring.slots[slot % ring.slots.len()];
        let y = alloc_out(gpu, MAXR * ring.m);
        y.poison(gpu);
        let yl = y.live();
        for row in 0..r {
            let xr = ctx.x.sub_offset(row * ring.k, ring.k);
            let yr = yl.sub_offset(row * ring.m, ring.m);
            match c.kind {
                Kind::X4 => hip(gpu.gemv_bf16_xf32(w, &xr, &yr, ring.m, ring.k), "ref x4"),
                Kind::K4 => hip(
                    gpu.gemv_bf16_xf32_k4(w, &xr, &yr, ring.m, ring.k, c.act),
                    "ref k4",
                ),
            }
        }
        out.push(y.fetch(gpu));
        let _ = gpu.free_tensor(y.whole);
    }
    out
}

fn check(gpu: &mut Gpu, var: Var, c: &Case, ctx: &Ctx, r: usize, slots: &[usize]) -> usize {
    let mut bad = 0usize;
    for &slot in slots {
        let refw = reference(gpu, c, ctx, slot, r);
        let outs: Vec<Out> = c
            .parts
            .iter()
            .map(|&pi| alloc_out(gpu, MAXR * ctx.rings[pi].m))
            .collect();
        for o in &outs {
            o.poison(gpu);
        }
        let l = Launch {
            case: c,
            ctx,
            x: &ctx.x,
            outs: &outs,
            r,
            slot,
        };
        let mut keep = Vec::new();
        launch(gpu, var, &l, &mut keep);
        for (pi, o) in outs.iter().enumerate() {
            let got = o.fetch(gpu);
            let want = &refw[pi];
            // Words past r*m must still be the sentinel; the live rows must match the singleton.
            let m = ctx.rings[c.parts[pi]].m;
            let live = GUARD..GUARD + r * m;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                let exp = if live.contains(&i) { w } else { SENTINEL };
                if g != exp {
                    bad += 1;
                }
            }
        }
        for o in outs {
            let _ = gpu.free_tensor(o.whole);
        }
    }
    bad
}

/// Negative controls: the checker must flag an output computed from a one-row-offset activation
/// (`mode` 0) or from another layer's weights (`mode` 1).
fn control(gpu: &mut Gpu, c: &Case, ctx: &Ctx, r: usize, mode: u8) -> bool {
    let refw = reference(gpu, c, ctx, 0, r);
    let outs: Vec<Out> = c
        .parts
        .iter()
        .map(|&pi| alloc_out(gpu, MAXR * ctx.rings[pi].m))
        .collect();
    for o in &outs {
        o.poison(gpu);
    }
    let shifted = ctx.x.sub_offset(c.k, MAXR * 8192 - c.k);
    let l = if mode == 0 {
        Launch {
            case: c,
            ctx,
            x: &shifted,
            outs: &outs,
            r,
            slot: 0,
        }
    } else {
        Launch {
            case: c,
            ctx,
            x: &ctx.x,
            outs: &outs,
            r,
            slot: 1,
        }
    };
    let mut keep = Vec::new();
    launch(gpu, Var::Inc, &l, &mut keep);
    let mut bad = 0usize;
    for (pi, o) in outs.iter().enumerate() {
        let got = o.fetch(gpu);
        let m = ctx.rings[c.parts[pi]].m;
        for (i, (&g, &w)) in got.iter().zip(refw[pi].iter()).enumerate() {
            let live = (GUARD..GUARD + r * m).contains(&i);
            if g != if live { w } else { SENTINEL } {
                bad += 1;
            }
        }
    }
    for o in outs {
        let _ = gpu.free_tensor(o.whole);
    }
    bad > 0
}

const CALLS: usize = 64;

fn time_us(
    gpu: &mut Gpu,
    reps: usize,
    mut f: impl FnMut(&mut Gpu, usize, &mut Vec<KernargBlob>),
) -> f64 {
    let mut keep: Vec<KernargBlob> = Vec::with_capacity(CALLS + 8);
    for i in 0..3 {
        f(gpu, i, &mut keep);
    }
    gpu.hip.device_synchronize().expect("sync");
    keep.clear();
    gpu.ensure_capture_stream().expect("capture stream");
    hip(gpu.begin_stream_capture(), "begin capture");
    for i in 0..CALLS {
        f(gpu, i, &mut keep);
    }
    let graph = hip(gpu.end_stream_capture(), "end capture");
    let exec = hip(gpu.hip.graph_instantiate(&graph), "instantiate");
    for _ in 0..3 {
        hip(gpu.launch_graph(&exec), "warm replay");
    }
    let mut s: Vec<f64> = (0..reps)
        .map(|_| {
            gpu.hip.device_synchronize().expect("sync");
            let t = Instant::now();
            hip(gpu.launch_graph(&exec), "replay");
            gpu.hip.device_synchronize().expect("sync");
            t.elapsed().as_secs_f64() * 1e6 / CALLS as f64
        })
        .collect();
    gpu.hip.graph_exec_destroy(exec).expect("destroy exec");
    gpu.hip.graph_destroy(graph).expect("destroy graph");
    drop(keep);
    s.sort_by(f64::total_cmp);
    s[reps / 2]
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        argv.iter()
            .position(|a| a == name)
            .and_then(|i| argv.get(i + 1).cloned())
    };
    let flag = |name: &str| argv.iter().any(|a| a == name);
    let synthetic = flag("--synthetic");
    let model = match arg("--model") {
        Some(m) => m,
        None if synthetic => String::new(),
        None => {
            eprintln!("bf16_rows35_bench: pass --model PATH (a Qwen4-35B-A3B .hfq) or --synthetic");
            std::process::exit(2);
        }
    };
    let rows: Vec<usize> = arg("--rows")
        .unwrap_or_else(|| "2,3,4,5,6,7,8".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let reps: usize = arg("--reps").and_then(|s| s.parse().ok()).unwrap_or(11);
    let case_filter: Option<Vec<String>> =
        arg("--cases").map(|s| s.split(',').map(str::to_owned).collect());
    let mut vars = vec![Var::Inc];
    if let Some(s) = arg("--x4") {
        vars.extend(s.split(',').filter(|s| !s.is_empty()).map(parse_x4));
    }
    if let Some(s) = arg("--k4") {
        vars.extend(s.split(',').filter(|s| !s.is_empty()).map(parse_k4));
    }
    if flag("--tiles") {
        vars.extend(Bf16AllRowsTile::ALL.map(Var::Tile));
    }
    let do_check = !flag("--no-check");
    let do_time = !flag("--no-time");

    let mut gpu = Gpu::init().expect("gpu init");
    println!(
        "arch={} model={}",
        gpu.arch,
        if flag("--synthetic") {
            "synthetic"
        } else {
            &model
        }
    );
    assert_eq!(gpu.arch, "gfx1201", "gfx1201 only");
    let hfq = if flag("--synthetic") {
        None
    } else {
        Some(Hfq::open(&model).unwrap_or_else(|e| panic!("{e}")))
    };
    let mut rng = Rng(0x35B0_0035);
    let mut note = String::new();
    let mlp =
        |s: &'static str| move |l: usize| format!("model.language_model.layers.{l}.mlp.{s}.weight");
    let hc = |blk: &'static str, s: &'static str| {
        move |l: usize| format!("model.language_model.layers.{l}.{blk}.{s}.weight")
    };
    // ring indices
    const ROUTER: usize = 0;
    const SEL: usize = 1;
    const GATE: usize = 2;
    const UP: usize = 3;
    const DOWN: usize = 4;
    const HCUP: usize = 5;
    const INJECT: usize = 6;
    const HCDOWN: usize = 7;
    let rings = vec![
        load_ring(&mut gpu, &hfq, &mlp("gate"), 256, 2048, &mut rng, &mut note),
        load_ring(
            &mut gpu,
            &hfq,
            &mlp("shared_expert_gate"),
            1,
            2048,
            &mut rng,
            &mut note,
        ),
        load_ring(
            &mut gpu,
            &hfq,
            &mlp("shared_expert.gate_proj"),
            512,
            2048,
            &mut rng,
            &mut note,
        ),
        load_ring(
            &mut gpu,
            &hfq,
            &mlp("shared_expert.up_proj"),
            512,
            2048,
            &mut rng,
            &mut note,
        ),
        load_ring(
            &mut gpu,
            &hfq,
            &mlp("shared_expert.down_proj"),
            2048,
            512,
            &mut rng,
            &mut note,
        ),
        load_ring(
            &mut gpu,
            &hfq,
            &hc("mlp_hyper_connection", "input_mix_weight_up"),
            8192,
            256,
            &mut rng,
            &mut note,
        ),
        load_ring(
            &mut gpu,
            &hfq,
            &hc("mlp_hyper_connection", "block_inject_weight"),
            4,
            8192,
            &mut rng,
            &mut note,
        ),
        load_ring(
            &mut gpu,
            &hfq,
            &hc("mlp_hyper_connection", "input_mix_weight_down"),
            256,
            8192,
            &mut rng,
            &mut note,
        ),
    ];
    if !note.is_empty() {
        println!("NOTE {note}");
    }
    // Activations: 8 rows of the longest K (8192), rows distinct, wide magnitude spread.
    let kmax = 8192usize;
    let mut x_host = Vec::with_capacity(MAXR * kmax);
    for r in 0..MAXR * kmax / kmax {
        for i in 0..kmax {
            let g = (rng.unit() + rng.unit() + rng.unit() - 1.5) * 2.0;
            let scale = match (i + r) % 97 {
                0 => 64.0,
                1 => 1.0 / 64.0,
                _ => 1.0,
            };
            x_host.push(g * scale);
        }
    }
    let x = gpu.upload_f32(&x_host, &[x_host.len()]).expect("x");
    let ctx = Ctx { rings, x };

    let cases = vec![
        Case {
            name: "router",
            kind: Kind::X4,
            parts: vec![ROUTER],
            k: 2048,
            act: None,
            per_window: 40.0,
        },
        Case {
            name: "selector",
            kind: Kind::X4,
            parts: vec![SEL],
            k: 2048,
            act: None,
            per_window: 40.0,
        },
        Case {
            name: "gate",
            kind: Kind::X4,
            parts: vec![GATE],
            k: 2048,
            act: None,
            per_window: 80.0,
        },
        Case {
            name: "down",
            kind: Kind::X4,
            parts: vec![DOWN],
            k: 512,
            act: None,
            per_window: 40.0,
        },
        Case {
            name: "hcup",
            kind: Kind::X4,
            parts: vec![HCUP],
            k: 256,
            act: None,
            per_window: 2.0,
        },
        Case {
            name: "sgu",
            kind: Kind::X4,
            parts: vec![SEL, GATE, UP],
            k: 2048,
            act: None,
            per_window: 40.0,
        },
        Case {
            name: "rsgu",
            kind: Kind::X4,
            parts: vec![ROUTER, SEL, GATE, UP],
            k: 2048,
            act: None,
            per_window: 40.0,
        },
        Case {
            name: "inject",
            kind: Kind::K4,
            parts: vec![INJECT],
            k: 8192,
            act: None,
            per_window: 80.0,
        },
        Case {
            name: "hcdown",
            kind: Kind::K4,
            parts: vec![HCDOWN],
            k: 8192,
            act: Some(0.25),
            per_window: 1.0,
        },
    ];

    let direct: Vec<Var> = vars
        .iter()
        .copied()
        .filter(|v| matches!(v, Var::X4 { .. } | Var::K4 { .. }))
        .collect();
    if !direct.is_empty() {
        let src = gen_source(&rows, &direct);
        let mut fnames = Vec::new();
        for v in &direct {
            for &r in &rows {
                fnames.push(v.fname(r));
            }
        }
        for f in &fnames {
            hip(gpu.ensure_kernel_public(MODULE, &src, f), "jit variant");
        }
    }

    let mut bad_total = 0usize;
    let mut undetected = 0usize;
    for c in &cases {
        if let Some(f) = &case_filter {
            if !f.iter().any(|n| n == c.name) {
                continue;
            }
        }
        println!(
            "\n== {} (K {}, parts {:?}, per window {}) ==",
            c.name,
            c.k,
            c.parts.iter().map(|&p| ctx.rings[p].m).collect::<Vec<_>>(),
            c.per_window
        );
        let vs: Vec<Var> = vars.iter().copied().filter(|v| applies(*v, c)).collect();
        print!("{:>3}", "R");
        for v in &vs {
            print!(" {:>16}", v.label());
        }
        println!();
        for &r in &rows {
            print!("{r:>3}");
            for &v in &vs {
                let mut cell = String::new();
                if do_check {
                    let slots: Vec<usize> = if flag("--all-layers") {
                        (0..LAYERS).collect()
                    } else {
                        vec![0, 1, 7]
                    };
                    let bad = check(&mut gpu, v, c, &ctx, r, &slots);
                    if bad > 0 {
                        bad_total += bad;
                        cell.push_str(&format!("BAD{bad}!"));
                    }
                }
                if do_time {
                    let outs: Vec<Out> = c
                        .parts
                        .iter()
                        .map(|&pi| alloc_out(&mut gpu, MAXR * ctx.rings[pi].m))
                        .collect();
                    let t = time_us(&mut gpu, reps, |gpu, i, keep| {
                        let l = Launch {
                            case: c,
                            ctx: &ctx,
                            x: &ctx.x,
                            outs: &outs,
                            r,
                            slot: i,
                        };
                        launch(gpu, v, &l, keep);
                    });
                    for o in outs {
                        let _ = gpu.free_tensor(o.whole);
                    }
                    cell.push_str(&format!("{t:.2}"));
                }
                print!(" {cell:>16}");
            }
            println!();
        }
        if do_check && flag("--controls") {
            for &r in &rows {
                for mode in 0..2u8 {
                    let hit = control(&mut gpu, c, &ctx, r, mode);
                    if !hit {
                        undetected += 1;
                    }
                    println!(
                        "control r{r} {}: {}",
                        ["x row offset", "other layer weights"][mode as usize],
                        if hit { "detected" } else { "UNDETECTED" }
                    );
                }
            }
        }
    }
    println!("\nTOTAL mismatching words: {bad_total}  undetected controls: {undetected}");
    if bad_total > 0 || undetected > 0 {
        std::process::exit(1);
    }
}
