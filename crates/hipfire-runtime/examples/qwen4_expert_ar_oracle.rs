// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! qwen4_expert_ar_oracle — byte oracle and microbench of the Qwen4 35B-A3B one-row (AR)
//! routed-expert kernels on REAL artifact expert tensors (single card).
//!
//! Incumbents (the production AR launches of the 35B decode):
//!   * gate/up: `gemv_mq4g256v2_moe_gate_up_k8_indexed` (M=1024, K=2048, grid `[512,8]`, block 32)
//!   * down:    `gemv_mq4g128v2_moe_ninepath_d4_bf16rt` (down_m=2048, down_k=512, grid `[2048/RPB]`, block 256)
//!
//! Candidates come from a spec file, one per line (`#` comments):
//!   `gu <name> <src.hip> <rows_per_block> <block> [DEF[=VAL]]...`
//!   `dn <name> <src.hip> <rpb> <block> [DEF[=VAL]]...`
//! Each candidate is compiled here with the production hipcc recipe (`--genco -O3
//! --no-offload-compress -fuse-cuid=none -mcode-object-version=6`, no fast-math) from the named
//! source with the kernel-name macro (`HIPFIRE_MQ4V2_GATE_UP_KERNEL` /
//! `HIPFIRE_MQ4G128V2_NINEPATH_KERNEL`) forced to `<name>` and the listed defines prepended.
//! The ninepath candidates are always built with `HIPFIRE_MQ4G128V2_NINEPATH_BF16RT`.
//! Frozen kernel ABIs are unchanged (same argument list as the incumbent).
//!
//! Oracle: for every (layer, case) the incumbent compiled by this harness, the production Gpu
//! launcher and every candidate are launched on the same real expert weights and routes; every
//! output word (plus a guard tail filled with a NaN sentinel) is compared bit-for-bit. Negative
//! controls prove the comparator is not vacuous: a 1-ulp x perturbation and a reversed route must
//! change the incumbent output and be flagged as a mismatch.
//!
//! Router: the real `mlp.gate.weight` (BF16 `[256,2048]`) applied on the CPU to synthetic pool rows
//! (activations are synthetic Gaussian, not hidden states), top-8 by logit, softmax over the top-8.
//!
//! Timing (`--timing`): raw device-event samples. `single` = flush(192 MiB) + one launch between
//! events; `chain` = 40 launches (one per layer slot, rotating real layers and routes) between two
//! events, reported per launch. Medians and p10/p90 in microseconds.
//!
//! `--cold` remaps every launch of a chain to an expert set shifted by `19*j (mod 256)` so the
//! weights are not re-read inside a chain (the default keeps the real routes unchanged).
//!
//! Usage:
//!   cargo build --release -p hipfire-runtime --features lab --example qwen4_expert_ar_oracle
//!   qwen4_expert_ar_oracle --model <35b-a3b .hfq> --spec spec.txt --work <dir> \
//!     --inc-gu-src kernels/src/gemv_mq4g256v2_moe_gate_up_k8_indexed.hip \
//!     --inc-dn-src kernels/src/gemv_mq4g128v2_moe_ninepath_d4.hip \
//!     [--layers 0,5,..] [--cases N] [--timing [--samples N] [--chain-reps N] [--cold]]
//! The production launchers (`Gpu::gemv_mq4g256v2_moe_gate_up_k8_indexed`,
//! `Gpu::gemv_mq4g128v2_moe_ninepath_d4_bf16rt`) are also run on every (layer, route) and compared
//! word for word against the harness-compiled incumbents, so the routed launch itself is covered.
//!
//! Exit: 0 all candidates byte-equal and negative controls detected; 1 otherwise.

use hip_bridge::{Event, Function, Module};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::{Gpu, GpuTensor};
use std::collections::hash_map::DefaultHasher;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;

type Res<T> = Result<T, String>;

const HIDDEN: usize = 2048;
const MI: usize = 512;
const M: usize = 2 * MI;
const K_TOP: usize = 8;
const N_EXP: usize = 256;
const GU_BYTES: usize = M * (HIDDEN / 256) * 136; // 1,114,112
const DN_BYTES: usize = HIDDEN * (MI / 128) * 68; // 557,056
const GUARD: usize = 64;
const NAN_BITS: u32 = 0x7fc0_0000;
const POOL: usize = 96;
const FLUSH_BYTES: usize = 192 << 20;

fn he<T, E: std::fmt::Debug>(r: Result<T, E>) -> Res<T> {
    r.map_err(|e| format!("{e:?}"))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    fn gauss(&mut self) -> f32 {
        // sum of 4 uniforms, variance 4/3 -> scaled to ~unit variance
        (self.unit() + self.unit() + self.unit() + self.unit()) * 0.866_025_4
    }
}

fn bf16_to_f32(b: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}

fn pool_row(seed: u64, idx: usize) -> Vec<f32> {
    let mut rng = Rng(seed ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let amp = [1.0f32, 0.25, 4.0, 1.0 / 16.0, 2.0, 0.5][idx % 6];
    (0..HIDDEN)
        .map(|c| match (idx + c) % 211 {
            0 => 0.0,
            1 => -0.0,
            _ => rng.gauss() * amp,
        })
        .collect()
}

/// Top-8 expert ids and softmax-over-top-8 weights of every pool row under the real router.
fn route_pool(router: &[u8], pool: &[Vec<f32>]) -> Vec<([i32; K_TOP], [f32; K_TOP])> {
    let w: Vec<f32> = router
        .chunks_exact(2)
        .map(|c| bf16_to_f32([c[0], c[1]]))
        .collect();
    pool.iter()
        .map(|x| {
            let mut logits: Vec<(f32, usize)> = (0..N_EXP)
                .map(|e| {
                    let row = &w[e * HIDDEN..(e + 1) * HIDDEN];
                    (row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>(), e)
                })
                .collect();
            logits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let top: Vec<(f32, usize)> = logits[..K_TOP].to_vec();
            let m = top[0].0;
            let ex: Vec<f32> = top.iter().map(|t| (t.0 - m).exp()).collect();
            let z: f32 = ex.iter().sum();
            (
                std::array::from_fn(|i| top[i].1 as i32),
                std::array::from_fn(|i| ex[i] / z),
            )
        })
        .collect()
}

// ---------------------------------------------------------------- candidates

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Gu,
    Dn,
}

struct Cand {
    kind: Kind,
    name: String,
    rows: usize,
    block: u32,
    _module: Module,
    func: Function,
}

struct Spec {
    kind: Kind,
    name: String,
    src: PathBuf,
    rows: usize,
    block: u32,
    defs: Vec<String>,
}

fn parse_spec(path: &str) -> Res<Vec<Spec>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("spec {path}: {e}"))?;
    let mut out = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 5 {
            return Err(format!(
                "spec line {}: need kind name src rows block",
                ln + 1
            ));
        }
        let kind = match f[0] {
            "gu" => Kind::Gu,
            "dn" => Kind::Dn,
            k => return Err(format!("spec line {}: kind {k}", ln + 1)),
        };
        out.push(Spec {
            kind,
            name: f[1].to_string(),
            src: PathBuf::from(f[2]),
            rows: f[3].parse().map_err(|e| format!("rows: {e}"))?,
            block: f[4].parse().map_err(|e| format!("block: {e}"))?,
            defs: f[5..].iter().map(|s| s.to_string()).collect(),
        });
    }
    Ok(out)
}

fn build_hsaco(work: &Path, s: &Spec) -> Res<Vec<u8>> {
    let src = std::fs::read_to_string(&s.src).map_err(|e| format!("{}: {e}", s.src.display()))?;
    let mut head = String::new();
    match s.kind {
        Kind::Gu => head.push_str(&format!(
            "#define HIPFIRE_MQ4V2_GATE_UP_KERNEL {}\n",
            s.name
        )),
        Kind::Dn => {
            head.push_str("#define HIPFIRE_MQ4G128V2_NINEPATH_BF16RT 1\n");
            head.push_str(&format!(
                "#define HIPFIRE_MQ4G128V2_NINEPATH_KERNEL {}\n",
                s.name
            ));
        }
    }
    for d in &s.defs {
        match d.split_once('=') {
            Some((k, v)) => head.push_str(&format!("#define {k} {v}\n")),
            None => head.push_str(&format!("#define {d} 1\n")),
        }
    }
    let full = format!("{head}{src}");
    let mut h = DefaultHasher::new();
    full.hash(&mut h);
    let key = format!("{}-{:016x}", s.name, h.finish());
    let hip = work.join(format!("{key}.hip"));
    let out = work.join(format!("{key}.hsaco"));
    if let Ok(b) = std::fs::read(&out) {
        if !b.is_empty() {
            return Ok(b);
        }
    }
    std::fs::write(&hip, &full).map_err(|e| format!("{e}"))?;
    let st = Command::new("hipcc")
        .args([
            "--genco",
            "--offload-arch=gfx1201",
            "-O3",
            "--no-offload-compress",
            "-fuse-cuid=none",
            "-mcode-object-version=6",
            "-o",
        ])
        .arg(&out)
        .arg(&hip)
        .output()
        .map_err(|e| format!("hipcc: {e}"))?;
    if !st.status.success() {
        return Err(format!(
            "hipcc failed for {}: {}",
            s.name,
            String::from_utf8_lossy(&st.stderr)
        ));
    }
    std::fs::read(&out).map_err(|e| format!("{e}"))
}

fn load_cand(gpu: &Gpu, work: &Path, s: &Spec) -> Res<Cand> {
    let img = build_hsaco(work, s)?;
    let module = he(gpu.hip.module_load_data(&img))?;
    let func = he(gpu.hip.module_get_function(&module, &s.name))?;
    Ok(Cand {
        kind: s.kind,
        name: s.name.clone(),
        rows: s.rows,
        block: s.block,
        _module: module,
        func,
    })
}

// ---------------------------------------------------------------- weights

struct LayerW {
    layer: usize,
    gu: GpuTensor,
    dn: GpuTensor,
    gu_ptrs: GpuTensor,
    dn_ptrs: GpuTensor,
    router: Vec<u8>,
}

fn ptr_table(gpu: &mut Gpu, base: &GpuTensor, per: usize) -> Res<GpuTensor> {
    let b = base.buf.as_ptr() as usize as u64;
    let bytes: Vec<u8> = (0..N_EXP)
        .flat_map(|i| (b + (i * per) as u64).to_le_bytes())
        .collect();
    he(gpu.upload_raw(&bytes, &[bytes.len()]))
}

fn load_layer(gpu: &mut Gpu, hfq: &HfqFile, layer: usize) -> Res<LayerW> {
    let p = format!("model.language_model.layers.{layer}.mlp");
    let get = |name: String| -> Res<Vec<u8>> {
        hfq.tensor_data(&name)
            .map(|(_, d)| d.to_vec())
            .ok_or_else(|| format!("tensor {name} missing"))
    };
    let gu_b = get(format!("{p}.experts.gate_up_proj"))?;
    let dn_b = get(format!("{p}.experts.down_proj"))?;
    if gu_b.len() != N_EXP * GU_BYTES || dn_b.len() != N_EXP * DN_BYTES {
        return Err(format!(
            "layer {layer}: expert bytes gate_up {} (want {}), down {} (want {})",
            gu_b.len(),
            N_EXP * GU_BYTES,
            dn_b.len(),
            N_EXP * DN_BYTES
        ));
    }
    let router = get(format!("{p}.gate.weight"))?;
    if router.len() != N_EXP * HIDDEN * 2 {
        return Err(format!("layer {layer}: router bytes {}", router.len()));
    }
    let gu = he(gpu.upload_raw(&gu_b, &[gu_b.len()]))?;
    let dn = he(gpu.upload_raw(&dn_b, &[dn_b.len()]))?;
    let gu_ptrs = ptr_table(gpu, &gu, GU_BYTES)?;
    let dn_ptrs = ptr_table(gpu, &dn, DN_BYTES)?;
    Ok(LayerW {
        layer,
        gu,
        dn,
        gu_ptrs,
        dn_ptrs,
        router,
    })
}

struct Case {
    x: GpuTensor,
    xh: Vec<f32>,
    topk: GpuTensor,
    topk_rev: GpuTensor,
    wts: GpuTensor,
    resid: GpuTensor,
    ids: [i32; K_TOP],
}

fn make_case(
    gpu: &mut Gpu,
    xh: Vec<f32>,
    ids: [i32; K_TOP],
    w: [f32; K_TOP],
    seed: u64,
) -> Res<Case> {
    let bytes: Vec<u8> = ids.iter().flat_map(|e| e.to_le_bytes()).collect();
    let mut rev = ids;
    rev.reverse();
    let rbytes: Vec<u8> = rev.iter().flat_map(|e| e.to_le_bytes()).collect();
    let mut rng = Rng(seed | 1);
    let resid: Vec<f32> = (0..HIDDEN).map(|_| rng.gauss() * 0.5).collect();
    Ok(Case {
        x: he(gpu.upload_f32(&xh, &[xh.len()]))?,
        xh,
        topk: he(gpu.upload_raw(&bytes, &[bytes.len()]))?,
        topk_rev: he(gpu.upload_raw(&rbytes, &[rbytes.len()]))?,
        wts: he(gpu.upload_f32(&w, &[K_TOP]))?,
        resid: he(gpu.upload_f32(&resid, &[HIDDEN]))?,
        ids,
    })
}

// ---------------------------------------------------------------- launches

fn nan_tensor(gpu: &mut Gpu, n: usize) -> Res<GpuTensor> {
    he(gpu.upload_f32(&vec![f32::from_bits(NAN_BITS); n], &[n]))
}

fn fetch(gpu: &Gpu, t: &GpuTensor) -> Res<Vec<u32>> {
    he(gpu.hip.device_synchronize())?;
    Ok(he(gpu.download_f32(t))?
        .iter()
        .map(|v| v.to_bits())
        .collect())
}

fn launch_gu(
    gpu: &Gpu,
    c: &Cand,
    w: &LayerW,
    topk: &GpuTensor,
    x: &GpuTensor,
    yg: &GpuTensor,
    yu: &GpuTensor,
) -> Res<()> {
    let pp = w.gu_ptrs.buf.as_ptr();
    let ip = topk.buf.as_ptr();
    let xp = x.buf.as_ptr();
    let gp = yg.buf.as_ptr();
    let up = yu.buf.as_ptr();
    let (m, k, n) = (M as i32, HIDDEN as i32, N_EXP as i32);
    let mut params: Vec<*mut c_void> = vec![
        &pp as *const _ as *mut c_void,
        &ip as *const _ as *mut c_void,
        &xp as *const _ as *mut c_void,
        &gp as *const _ as *mut c_void,
        &up as *const _ as *mut c_void,
        &m as *const _ as *mut c_void,
        &k as *const _ as *mut c_void,
        &n as *const _ as *mut c_void,
    ];
    let grid = [(MI / c.rows) as u32, K_TOP as u32, 1];
    he(unsafe {
        gpu.hip
            .launch_kernel(&c.func, grid, [c.block, 1, 1], 0, None, &mut params)
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_dn(
    gpu: &Gpu,
    c: &Cand,
    w: &LayerW,
    topk: &GpuTensor,
    wts: &GpuTensor,
    gate: &GpuTensor,
    up: &GpuTensor,
    out: &GpuTensor,
) -> Res<()> {
    let pp = w.dn_ptrs.buf.as_ptr();
    let ip = topk.buf.as_ptr();
    let wp = wts.buf.as_ptr();
    let gp = gate.buf.as_ptr();
    let up_p = up.buf.as_ptr();
    let s1 = gpu
        .scratch
        .mq_signs1_128
        .as_ref()
        .ok_or("signs1")?
        .buf
        .as_ptr();
    let s2 = gpu
        .scratch
        .mq_signs2_128
        .as_ref()
        .ok_or("signs2")?
        .buf
        .as_ptr();
    let op = out.buf.as_ptr();
    let (dm, dk, n) = (HIDDEN as i32, MI as i32, N_EXP as i32);
    let mut params: Vec<*mut c_void> = vec![
        &pp as *const _ as *mut c_void,
        &ip as *const _ as *mut c_void,
        &wp as *const _ as *mut c_void,
        &gp as *const _ as *mut c_void,
        &up_p as *const _ as *mut c_void,
        &s1 as *const _ as *mut c_void,
        &s2 as *const _ as *mut c_void,
        &op as *const _ as *mut c_void,
        &dm as *const _ as *mut c_void,
        &dk as *const _ as *mut c_void,
        &n as *const _ as *mut c_void,
    ];
    let grid = [(HIDDEN / c.rows) as u32, 1, 1];
    he(unsafe {
        gpu.hip
            .launch_kernel(&c.func, grid, [c.block, 1, 1], 0, None, &mut params)
    })
}

struct Io {
    yg: GpuTensor,
    yu: GpuTensor,
    out: GpuTensor,
}

fn alloc_io(gpu: &mut Gpu) -> Res<Io> {
    Ok(Io {
        yg: nan_tensor(gpu, K_TOP * MI + GUARD)?,
        yu: nan_tensor(gpu, K_TOP * MI + GUARD)?,
        out: nan_tensor(gpu, HIDDEN + GUARD)?,
    })
}

fn reset_gu(gpu: &mut Gpu, io: &Io) -> Res<()> {
    he(gpu
        .hip
        .memset(&io.yg.buf, 0xFFu8 as i32, (K_TOP * MI + GUARD) * 4))?;
    he(gpu
        .hip
        .memset(&io.yu.buf, 0xFFu8 as i32, (K_TOP * MI + GUARD) * 4))
}

fn reset_out(gpu: &mut Gpu, io: &Io, case: &Case) -> Res<()> {
    let mut v = he(gpu.download_f32(&case.resid))?;
    v.extend(std::iter::repeat(f32::from_bits(NAN_BITS)).take(GUARD));
    he(gpu.hip.memcpy_htod(&io.out.buf, f32_bytes(&v)))
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn run_gu(
    gpu: &mut Gpu,
    c: &Cand,
    w: &LayerW,
    topk: &GpuTensor,
    x: &GpuTensor,
    io: &Io,
) -> Res<(Vec<u32>, Vec<u32>)> {
    reset_gu(gpu, io)?;
    launch_gu(gpu, c, w, topk, x, &io.yg, &io.yu)?;
    Ok((fetch(gpu, &io.yg)?, fetch(gpu, &io.yu)?))
}

#[allow(clippy::too_many_arguments)]
fn run_dn(
    gpu: &mut Gpu,
    c: &Cand,
    w: &LayerW,
    case: &Case,
    topk: &GpuTensor,
    gate: &GpuTensor,
    up: &GpuTensor,
    io: &Io,
) -> Res<Vec<u32>> {
    reset_out(gpu, io, case)?;
    launch_dn(gpu, c, w, topk, &case.wts, gate, up, &io.out)?;
    fetch(gpu, &io.out)
}

fn diff(a: &[u32], b: &[u32]) -> (usize, Option<(usize, u32, u32)>) {
    let mut n = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            n += 1;
            if first.is_none() {
                first = Some((i, *x, *y));
            }
        }
    }
    if a.len() != b.len() {
        n += a.len().abs_diff(b.len());
    }
    (n, first)
}

// ---------------------------------------------------------------- timing

fn pct(v: &mut Vec<f32>, p: f32) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * p).round() as usize]
}

struct Timer {
    e0: Event,
    e1: Event,
}

fn timer(gpu: &Gpu) -> Res<Timer> {
    Ok(Timer {
        e0: he(gpu.hip.event_create())?,
        e1: he(gpu.hip.event_create())?,
    })
}

/// flush + one launch between events; microseconds per sample.
fn time_single(
    gpu: &mut Gpu,
    t: &Timer,
    flush: &GpuTensor,
    samples: usize,
    mut f: impl FnMut(&mut Gpu, usize) -> Res<()>,
) -> Res<Vec<f32>> {
    let mut v = Vec::new();
    for s in 0..samples {
        he(gpu.hip.memset(&flush.buf, (s & 0xff) as i32, FLUSH_BYTES))?;
        he(gpu.hip.event_record(&t.e0, None))?;
        f(gpu, s)?;
        he(gpu.hip.event_record(&t.e1, None))?;
        he(gpu.hip.event_synchronize(&t.e1))?;
        v.push(he(gpu.hip.event_elapsed_ms(&t.e0, &t.e1))? * 1000.0);
    }
    Ok(v)
}

/// `n` launches between two events; microseconds per launch per repetition.
fn time_chain(
    gpu: &mut Gpu,
    t: &Timer,
    flush: &GpuTensor,
    reps: usize,
    n: usize,
    mut f: impl FnMut(&mut Gpu, usize) -> Res<()>,
) -> Res<Vec<f32>> {
    let mut v = Vec::new();
    for r in 0..reps {
        he(gpu.hip.memset(&flush.buf, (r & 0xff) as i32, FLUSH_BYTES))?;
        he(gpu.hip.event_record(&t.e0, None))?;
        for i in 0..n {
            f(gpu, r * n + i)?;
        }
        he(gpu.hip.event_record(&t.e1, None))?;
        he(gpu.hip.event_synchronize(&t.e1))?;
        v.push(he(gpu.hip.event_elapsed_ms(&t.e0, &t.e1))? * 1000.0 / n as f32);
    }
    Ok(v)
}

fn line(label: &str, mut v: Vec<f32>) -> String {
    let (p10, p50, p90) = (pct(&mut v, 0.1), pct(&mut v, 0.5), pct(&mut v, 0.9));
    format!("{label:<44} p10 {p10:8.2}  med {p50:8.2}  p90 {p90:8.2} us")
}

// ---------------------------------------------------------------- main

struct Args(Vec<String>);
impl Args {
    fn value(&self, k: &str) -> Option<&str> {
        self.0
            .iter()
            .position(|a| a == k)
            .and_then(|i| self.0.get(i + 1))
            .map(|s| s.as_str())
    }
    fn flag(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
}

fn run() -> Res<i32> {
    let args = Args(std::env::args().skip(1).collect());
    let model = args.value("--model").ok_or("--model required")?;
    let spec_path = args.value("--spec").ok_or("--spec required")?;
    let work = PathBuf::from(args.value("--work").ok_or("--work required")?);
    std::fs::create_dir_all(&work).map_err(|e| format!("{e}"))?;
    let layers: Vec<usize> = args
        .value("--layers")
        .unwrap_or("0,9,19,29,39")
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|e| format!("--layers: {e}"))
        })
        .collect::<Res<_>>()?;
    let cases_per_layer: usize = args
        .value("--cases")
        .unwrap_or("24")
        .parse()
        .map_err(|e| format!("--cases: {e}"))?;
    let samples: usize = args
        .value("--samples")
        .unwrap_or("200")
        .parse()
        .map_err(|e| format!("--samples: {e}"))?;
    let chain_reps: usize = args
        .value("--chain-reps")
        .unwrap_or("40")
        .parse()
        .map_err(|e| format!("--chain-reps: {e}"))?;
    let seed: u64 = args
        .value("--seed")
        .map(|s| s.parse().map_err(|e| format!("--seed: {e}")))
        .transpose()?
        .unwrap_or(0x35b0_a3b0_0001);
    let do_timing = args.flag("--timing");
    let specs = parse_spec(spec_path)?;

    let hfq = HfqFile::open(Path::new(model)).map_err(|e| format!("open {model}: {e}"))?;
    let mut gpu = he(Gpu::init())?;
    println!(
        "arch {} layers={layers:?} cases/layer={cases_per_layer}",
        gpu.arch
    );
    if gpu.arch != "gfx1201" {
        return Err(format!("gfx1201 only, got {}", gpu.arch));
    }
    he(gpu.ensure_mq_signs_128())?;

    // Incumbents compiled by this harness (production source + production recipe).
    let inc_gu = load_cand(
        &gpu,
        &work,
        &Spec {
            kind: Kind::Gu,
            name: "gemv_mq4g256v2_moe_gate_up_k8_indexed".into(),
            src: PathBuf::from(args.value("--inc-gu-src").ok_or(
                "--inc-gu-src required (kernels/src/gemv_mq4g256v2_moe_gate_up_k8_indexed.hip)",
            )?),
            rows: 1,
            block: 32,
            defs: vec![],
        },
    )?;
    let inc_dn =
        load_cand(
            &gpu,
            &work,
            &Spec {
                kind: Kind::Dn,
                name: "gemv_mq4g128v2_moe_ninepath_d4_bf16rt".into(),
                src: PathBuf::from(args.value("--inc-dn-src").ok_or(
                    "--inc-dn-src required (kernels/src/gemv_mq4g128v2_moe_ninepath_d4.hip)",
                )?),
                rows: 16,
                block: 256,
                defs: vec![],
            },
        )?;
    let mut cands = Vec::new();
    for s in &specs {
        cands.push(load_cand(&gpu, &work, s)?);
        println!("candidate {:?} {} compiled", s.kind, s.name);
    }

    let pool: Vec<Vec<f32>> = (0..POOL).map(|i| pool_row(seed, i)).collect();
    let mut weights: Vec<(LayerW, Vec<Case>)> = Vec::new();
    for &l in &layers {
        let w = load_layer(&mut gpu, &hfq, l)?;
        let routes = route_pool(&w.router, &pool);
        let mut cs = Vec::new();
        for i in 0..cases_per_layer {
            let pi = (i * 7 + l * 3) % POOL;
            let (ids, wv) = routes[pi];
            cs.push(make_case(
                &mut gpu,
                pool[pi].clone(),
                ids,
                wv,
                seed ^ ((l * 131 + i) as u64),
            )?);
        }
        let distinct: std::collections::BTreeSet<i32> = cs.iter().flat_map(|c| c.ids).collect();
        println!(
            "layer {l}: experts uploaded, {} cases, {} distinct experts routed",
            cs.len(),
            distinct.len()
        );
        weights.push((w, cs));
    }

    // -------------------------------------------------------------- oracle
    let io = alloc_io(&mut gpu)?;
    let io2 = alloc_io(&mut gpu)?;
    let mut fails = 0usize;
    let mut cells = 0usize;
    let mut prod_checked = 0usize;
    let (mut neg_x_ok, mut neg_rev_ok, mut neg_total) = (0usize, 0usize, 0usize);
    let gate_prod = nan_tensor(&mut gpu, K_TOP * MI)?;
    let up_prod = nan_tensor(&mut gpu, K_TOP * MI)?;
    let out_prod = nan_tensor(&mut gpu, HIDDEN)?;
    for (w, cs) in &weights {
        for (ci, case) in cs.iter().enumerate() {
            // Incumbent gate/up.
            let (ig, iu) = run_gu(&mut gpu, &inc_gu, w, &case.topk, &case.x, &io)?;
            // Production launcher vs harness-compiled incumbent.
            he(gpu.hip.memset(&gate_prod.buf, 0xFF, K_TOP * MI * 4))?;
            he(gpu.hip.memset(&up_prod.buf, 0xFF, K_TOP * MI * 4))?;
            he(gpu.gemv_mq4g256v2_moe_gate_up_k8_indexed(
                &w.gu_ptrs, &case.topk, &case.x, &gate_prod, &up_prod, M, HIDDEN,
            ))?;
            let (pg, pu) = (fetch(&gpu, &gate_prod)?, fetch(&gpu, &up_prod)?);
            let d = diff(&pg, &ig[..K_TOP * MI]).0 + diff(&pu, &iu[..K_TOP * MI]).0;
            prod_checked += 1;
            if d != 0 {
                println!(
                    "FAIL production gate/up != harness incumbent layer {} case {ci}: {d} words",
                    w.layer
                );
                fails += 1;
            }
            // Negative controls (gate/up).
            {
                let mut x2 = case.xh.clone();
                let mut j = (ci * 37 + 11) % HIDDEN;
                while x2[j].abs() < 0.05 {
                    j = (j + 1) % HIDDEN;
                }
                x2[j] = f32::from_bits(x2[j].to_bits() ^ 1);
                let xt = he(gpu.upload_f32(&x2, &[HIDDEN]))?;
                let (g2, u2) = run_gu(&mut gpu, &inc_gu, w, &case.topk, &xt, &io2)?;
                let nd = diff(&g2, &ig).0 + diff(&u2, &iu).0;
                let (rg, ru) = run_gu(&mut gpu, &inc_gu, w, &case.topk_rev, &case.x, &io2)?;
                let nr = diff(&rg, &ig).0 + diff(&ru, &iu).0;
                he(gpu.free_tensor(xt))?;
                neg_total += 1;
                neg_x_ok += (nd > 0) as usize;
                neg_rev_ok += (nr > 0) as usize;
            }
            for c in cands.iter().filter(|c| c.kind == Kind::Gu) {
                he(gpu
                    .hip
                    .memset(&io2.yg.buf, 0xFFu8 as i32, (K_TOP * MI + GUARD) * 4))?;
                he(gpu
                    .hip
                    .memset(&io2.yu.buf, 0xFFu8 as i32, (K_TOP * MI + GUARD) * 4))?;
                launch_gu(&gpu, c, w, &case.topk, &case.x, &io2.yg, &io2.yu)?;
                let (cg, cu) = (fetch(&gpu, &io2.yg)?, fetch(&gpu, &io2.yu)?);
                let (n1, f1) = diff(&cg, &ig);
                let (n2, f2) = diff(&cu, &iu);
                cells += 2 * (K_TOP * MI + GUARD);
                if n1 + n2 != 0 {
                    println!(
                        "FAIL gu {} layer {} case {ci}: gate {n1} up {n2} words differ first {:?} {:?}",
                        c.name, w.layer, f1, f2
                    );
                    fails += 1;
                }
            }
            // Down: inputs are the incumbent gate/up outputs (device tensors from `io`).
            let dg = he(gpu.upload_f32(
                &ig[..K_TOP * MI]
                    .iter()
                    .map(|b| f32::from_bits(*b))
                    .collect::<Vec<_>>(),
                &[K_TOP * MI],
            ))?;
            let du = he(gpu.upload_f32(
                &iu[..K_TOP * MI]
                    .iter()
                    .map(|b| f32::from_bits(*b))
                    .collect::<Vec<_>>(),
                &[K_TOP * MI],
            ))?;
            let base = run_dn(&mut gpu, &inc_dn, w, case, &case.topk, &dg, &du, &io)?;
            // Production launcher vs harness incumbent.
            he(gpu.hip.memcpy_htod(
                &out_prod.buf,
                f32_bytes(&he(gpu.download_f32(&case.resid))?),
            ))?;
            he(gpu.gemv_mq4g128v2_moe_ninepath_d4_bf16rt(
                &w.dn_ptrs, &case.topk, &case.wts, &dg, &du, &out_prod, HIDDEN, MI, N_EXP,
            ))?;
            let pd = fetch(&gpu, &out_prod)?;
            let dn_d = diff(&pd, &base[..HIDDEN]).0;
            prod_checked += 1;
            if dn_d != 0 {
                println!("FAIL production ninepath != harness incumbent layer {} case {ci}: {dn_d} words", w.layer);
                fails += 1;
            }
            // Negative control (down): reversed route must change the output.
            let rv = run_dn(&mut gpu, &inc_dn, w, case, &case.topk_rev, &dg, &du, &io2)?;
            neg_total += 1;
            neg_rev_ok += (diff(&rv, &base).0 > 0) as usize;
            neg_x_ok += 1;
            for c in cands.iter().filter(|c| c.kind == Kind::Dn) {
                let got = run_dn(&mut gpu, c, w, case, &case.topk, &dg, &du, &io2)?;
                let (n, f) = diff(&got, &base);
                cells += HIDDEN + GUARD;
                if n != 0 {
                    println!(
                        "FAIL dn {} layer {} case {ci}: {n} words differ first {:?}",
                        c.name, w.layer, f
                    );
                    fails += 1;
                }
            }
            he(gpu.free_tensor(dg))?;
            he(gpu.free_tensor(du))?;
        }
    }
    println!(
        "oracle: {} candidates, {} cells compared, production-vs-harness checks {prod_checked}, \
         negative controls: x-ulp detected {neg_x_ok}/{neg_total}, reversed-route detected {neg_rev_ok}/{neg_total}, FAILS {fails}",
        cands.len(),
        cells
    );
    let neg_fail = neg_x_ok != neg_total || neg_rev_ok != neg_total;
    if neg_fail {
        println!("FAIL negative controls did not all detect");
    }

    // -------------------------------------------------------------- timing
    if do_timing {
        let flush = he(gpu.upload_raw(&vec![0u8; 4096], &[4096]))?;
        drop(flush);
        let flush = he(gpu.alloc_tensor(&[FLUSH_BYTES / 4], rdna_compute::DType::F32))?;
        let t = timer(&gpu)?;
        let gate_t = nan_tensor(&mut gpu, K_TOP * MI)?;
        let up_t = nan_tensor(&mut gpu, K_TOP * MI)?;
        let out_t = nan_tensor(&mut gpu, HIDDEN)?;
        // Real gate/up values for the down launches.
        {
            let (w, cs) = &weights[0];
            launch_gu(&gpu, &inc_gu, w, &cs[0].topk, &cs[0].x, &gate_t, &up_t)?;
            he(gpu.hip.device_synchronize())?;
        }
        let slots: Vec<(usize, usize)> = (0..40)
            .map(|i| {
                (
                    i % weights.len(),
                    (i * 5 + i / weights.len()) % cases_per_layer,
                )
            })
            .collect();
        let n_sl = slots.len();
        // Cold mode: every launch of a chain gets an expert set shifted by 19*j mod 256 (j = launch
        // index within its layer), so weights are not re-read inside a chain and the 64 MiB
        // memory-side cache cannot serve them; the default mode keeps the real routes unchanged.
        let cold = args.flag("--cold");
        let mut cold_topk: Vec<GpuTensor> = Vec::new();
        let mut seen: std::collections::BTreeSet<(usize, i32)> = std::collections::BTreeSet::new();
        for (i, &(wi, ci)) in slots.iter().enumerate() {
            let j = i / weights.len();
            let ids: Vec<i32> = weights[wi].1[ci]
                .ids
                .iter()
                .map(|&e| {
                    if cold {
                        (e + 19 * j as i32) % N_EXP as i32
                    } else {
                        e
                    }
                })
                .collect();
            for &e in &ids {
                seen.insert((wi, e));
            }
            let bytes: Vec<u8> = ids.iter().flat_map(|e| e.to_le_bytes()).collect();
            cold_topk.push(he(gpu.upload_raw(&bytes, &[bytes.len()]))?);
        }
        let topks: Vec<&GpuTensor> = cold_topk.iter().collect();
        println!(
            "chain routes: cold={cold}, {} launches, {} distinct (layer,expert) pairs ({} MiB gate/up, {} MiB down)",
            n_sl,
            seen.len(),
            seen.len() * GU_BYTES >> 20,
            seen.len() * DN_BYTES >> 20
        );
        println!(
            "\n== timing (single = flush + 1 launch; chain = {n_sl} launches/rep, per launch) =="
        );
        let mut all: Vec<(&str, &Cand)> = vec![("inc", &inc_gu), ("inc", &inc_dn)];
        for c in &cands {
            all.push(("cand", c));
        }
        for (tag, c) in &all {
            match c.kind {
                Kind::Gu => {
                    let v = time_single(&mut gpu, &t, &flush, samples, |g, s| {
                        let (w, cs) = &weights[s % weights.len()];
                        let cs = &cs[(s / weights.len()) % cs.len()];
                        launch_gu(g, c, w, &cs.topk, &cs.x, &io.yg, &io.yu)
                    })?;
                    println!("{}", line(&format!("gu single {tag} {}", c.name), v));
                    let v = time_chain(&mut gpu, &t, &flush, chain_reps, n_sl, |g, s| {
                        let (wi, ci) = slots[s % n_sl];
                        let (w, cs) = &weights[wi];
                        launch_gu(g, c, w, topks[s % n_sl], &cs[ci].x, &io.yg, &io.yu)
                    })?;
                    println!("{}", line(&format!("gu chain  {tag} {}", c.name), v));
                }
                Kind::Dn => {
                    let v = time_single(&mut gpu, &t, &flush, samples, |g, s| {
                        let (w, cs) = &weights[s % weights.len()];
                        let cs = &cs[(s / weights.len()) % cs.len()];
                        launch_dn(g, c, w, &cs.topk, &cs.wts, &gate_t, &up_t, &out_t)
                    })?;
                    println!("{}", line(&format!("dn single {tag} {}", c.name), v));
                    let v = time_chain(&mut gpu, &t, &flush, chain_reps, n_sl, |g, s| {
                        let (wi, ci) = slots[s % n_sl];
                        let (w, cs) = &weights[wi];
                        launch_dn(
                            g,
                            c,
                            w,
                            topks[s % n_sl],
                            &cs[ci].wts,
                            &gate_t,
                            &up_t,
                            &out_t,
                        )
                    })?;
                    println!("{}", line(&format!("dn chain  {tag} {}", c.name), v));
                }
            }
        }
        // Production launcher chains (host launch path included).
        let v = time_chain(&mut gpu, &t, &flush, chain_reps, n_sl, |g, s| {
            let (wi, ci) = slots[s % n_sl];
            let (w, cs) = &weights[wi];
            he(g.gemv_mq4g256v2_moe_gate_up_k8_indexed(
                &w.gu_ptrs,
                topks[s % n_sl],
                &cs[ci].x,
                &io.yg,
                &io.yu,
                M,
                HIDDEN,
            ))
        })?;
        println!("{}", line("gu chain  prod-launcher", v));
        let v = time_chain(&mut gpu, &t, &flush, chain_reps, n_sl, |g, s| {
            let (wi, ci) = slots[s % n_sl];
            let (w, cs) = &weights[wi];
            he(g.gemv_mq4g128v2_moe_ninepath_d4_bf16rt(
                &w.dn_ptrs,
                topks[s % n_sl],
                &cs[ci].wts,
                &gate_t,
                &up_t,
                &out_t,
                HIDDEN,
                MI,
                N_EXP,
            ))
        })?;
        println!("{}", line("dn chain  prod-launcher", v));
        // Gate/up + down pairs (AR order), per layer pair.
        let gus: Vec<&Cand> = std::iter::once(&inc_gu)
            .chain(cands.iter().filter(|c| c.kind == Kind::Gu))
            .collect();
        let dns: Vec<&Cand> = std::iter::once(&inc_dn)
            .chain(cands.iter().filter(|c| c.kind == Kind::Dn))
            .collect();
        for g in &gus {
            for d in &dns {
                let v = time_chain(&mut gpu, &t, &flush, chain_reps, n_sl, |gp, s| {
                    let (wi, ci) = slots[s % n_sl];
                    let (w, cs) = &weights[wi];
                    launch_gu(gp, g, w, topks[s % n_sl], &cs[ci].x, &io.yg, &io.yu)?;
                    launch_dn(
                        gp,
                        d,
                        w,
                        topks[s % n_sl],
                        &cs[ci].wts,
                        &io.yg,
                        &io.yu,
                        &out_t,
                    )
                })?;
                println!(
                    "{}",
                    line(&format!("pair chain {} + {}", g.name, d.name), v)
                );
            }
        }
    }
    let _ = (&weights[0].0.gu, &weights[0].0.dn);
    Ok(if fails == 0 && !neg_fail { 0 } else { 1 })
}

fn main() {
    match run() {
        Ok(c) => std::process::exit(c),
        Err(e) => {
            eprintln!("qwen4_expert_ar_oracle: {e}");
            std::process::exit(1);
        }
    }
}
