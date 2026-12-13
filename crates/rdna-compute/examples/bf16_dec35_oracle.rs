// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte oracle (+ bench): the Qwen4 35B-A3B single-token BF16 decode GEMVs
//! (module `qwen4_gemv_bf16_xf32_dec35`, exact gfx1201) against the shipped kernels they replace.
//!
//! Ground truth is the shipped entry launched directly (`gemv_bf16_xf32_k4`, `gemv_bf16_xf32_x4`,
//! `gemv_bf16_xf32_bf16_scaled_add` of module `qwen4_gemv_bf16_xf32`, and `gemv_bf16_xf32` of the
//! shipped single-matrix module), outputs sentinel-poisoned with guard words each side. Arms, each
//! compared word for word (live words plus guards):
//!   routed   the public launcher (`Gpu::gemv_bf16_xf32_k4` / `_x4` / `_bf16_scaled_add` /
//!            `gemv_bf16_xf32`), which takes the dec35 entry on the 35B shapes
//!   direct   the dec35 entry launched directly, every production shape plus ragged M / odd row
//!            counts / empty x4 parts (K is fixed by each entry)
//!   pm4      the routed launches recorded, lowered to one retained PM4 body and replayed
//!
//! Production shapes (real tensors of an HFQM container, read-only, or `--synthetic`), per layer
//! block (attn / mlp) and per x vector kind (BF16-rounded like the HC / shared-expert inputs, and
//! full-mantissa F32): HC down 256 x 8192 (with and without `hc_act`), HC block-inject 4 x 8192,
//! HC up 8192 x 256 (not rerouted: shipped kernel on both sides), router + selector + shared
//! gate / up (256 + 1 + 512 + 512) x 2048, shared down 2048 x 512 scaled-add, PLE key / value
//! projections 8192 x 2048 and 2048 x 2048 (found by tensor-name suffix).
//!
//! Negative controls (each must be detected): a one-row weight offset on the shipped side.
//!
//!   cargo run --release -p rdna-compute --example bf16_dec35_oracle -- \
//!     [--model PATH] [--layers 0,17,39] [--seeds N] [--synthetic] [--no-pm4] \
//!     [--bench] [--bench-reps N]
//!
//! Exit nonzero on any mismatch, launch error, undetected control or non-gfx1201 device.

use rdna_compute::kernels;
use rdna_compute::replay::{ReplayBackendRequest, ReplayController, ReplayQuiescence};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

const GUARD: usize = 64;
const SENTINEL: u32 = 0x7fc0_beef;
const WIDE: usize = 8192;
const HC_RANK: usize = 256;
const HIDDEN: usize = 2048;
const SHARED_N: usize = 512;
const EXPERTS: usize = 256;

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

// ---- minimal HFQM index reader (tensor name -> byte range) ---------------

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
        // Metadata JSON ends at its closing top-level brace; the tensor index follows.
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
            pos += 4; // group size
            let size = u64::from_le_bytes(meta[pos..pos + 8].try_into().unwrap());
            pos += 8;
            tensors.insert(name, (off, size, shape, qt));
            off += size;
        }
        Ok(Hfq { file, tensors })
    }

    /// BF16 tensor `name` with the expected `[rows, cols]` shape, as raw u16 words.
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

    /// First tensor whose name ends with `suffix` (PLE / MTP tensors carry a layer index).
    fn bf16_suffix(&self, suffix: &str, rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        let name = self
            .tensors
            .keys()
            .find(|n| n.ends_with(suffix))
            .ok_or_else(|| format!("no tensor ending in {suffix}"))?
            .clone();
        self.bf16(&name, rows, cols)
    }
}

/// Random BF16 words as little-endian bytes: small magnitudes with occasional exact zeros,
/// negative zeros and tiny values (the sign-of-zero / FMA-against-zero cases).
fn synth_bf16(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(2 * n);
    for _ in 0..n {
        let v = match rng.below(40) {
            0 => 0.0f32,
            1 => -0.0f32,
            2 => 1.0e-40,
            3 => -3.0e-39,
            _ => (rng.unit() * 2.0 - 1.0) * 0.1,
        };
        b.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    b
}

/// Activation vector: `rounded` rounds every value to BF16 (what the HC and shared-expert inputs
/// are); otherwise full-mantissa F32. Occasional zeros and signed zeros.
fn synth_x(rng: &mut Rng, n: usize, rounded: bool) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let v = match rng.below(50) {
                0 => 0.0f32,
                1 => -0.0f32,
                _ => (rng.unit() * 2.0 - 1.0) * 2.0,
            };
            if rounded {
                f32::from_bits((v.to_bits() >> 16) << 16)
            } else {
                v
            }
        })
        .collect()
}

// ---- GPU helpers ----------------------------------------------------------

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> T {
    r.unwrap_or_else(|e| panic!("{what}: {e:?}"))
}

fn upload_bf16(gpu: &mut Gpu, bytes: &[u8], m: usize, k: usize) -> GpuTensor {
    assert_eq!(bytes.len(), m * k * 2, "bf16 weight bytes");
    let mut t = gpu.alloc_tensor(&[bytes.len()], DType::Raw).expect("alloc");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
    t.dtype = DType::BF16;
    t.shape = vec![m, k];
    t
}

fn upload_f32(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut t = gpu.alloc_tensor(&[bytes.len()], DType::Raw).expect("alloc");
    gpu.hip.memcpy_htod(&t.buf, &bytes).expect("htod");
    t.dtype = DType::F32;
    t.shape = vec![v.len()];
    t
}

/// `[GUARD][n][GUARD]` F32 output; the tensor is the live window. `init` is the live content
/// (residual for the in-place scaled add) the sentinel reset restores.
struct Out {
    whole: GpuTensor,
    live: GpuTensor,
    n: usize,
    init: Vec<f32>,
}

fn alloc_out(gpu: &mut Gpu, n: usize, init: Option<&[f32]>) -> Out {
    let whole = gpu
        .alloc_tensor(&[n + 2 * GUARD], DType::F32)
        .expect("alloc out");
    let live = whole.sub_offset(GUARD, n);
    let o = Out {
        whole,
        live,
        n,
        init: init.map_or_else(|| vec![f32::from_bits(SENTINEL); n], |v| v.to_vec()),
    };
    reset(gpu, &o);
    o
}

fn reset(gpu: &Gpu, o: &Out) {
    gpu.hip.device_synchronize().expect("sync");
    let mut words = vec![SENTINEL; o.n + 2 * GUARD];
    for (w, v) in words[GUARD..GUARD + o.n].iter_mut().zip(&o.init) {
        *w = v.to_bits();
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    gpu.hip.memcpy_htod(&o.whole.buf, &bytes).expect("reset");
}

fn fetch(gpu: &Gpu, o: &Out) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_f32(&o.whole)
        .expect("download")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn free_outs(gpu: &mut Gpu, outs: Vec<Out>) {
    for o in outs {
        let _ = gpu.free_tensor(o.whole);
    }
}

// ---- launches -------------------------------------------------------------

const MOD_SINGLE: &str = "gemv_bf16_xf32";
const MOD_QWEN4: &str = "qwen4_gemv_bf16_xf32";
const MOD_DEC: &str = "qwen4_gemv_bf16_xf32_dec35";
const DEC_K4: &str = "gemv_bf16_xf32_k4_k8192_dec";
const DEC_X4: &str = "gemv_bf16_xf32_x4_k2048_dec";
const DEC_SADD: &str = "gemv_bf16_xf32_bf16_scaled_add_k512_dec";

fn load_kernels(gpu: &mut Gpu) {
    hip(
        gpu.ensure_kernel_public(
            MOD_SINGLE,
            kernels::gemv_bf16_xf32_src(false),
            "gemv_bf16_xf32",
        ),
        "load gemv_bf16_xf32",
    );
    for f in [
        "gemv_bf16_xf32_k4",
        "gemv_bf16_xf32_x4",
        "gemv_bf16_xf32_bf16_scaled_add",
    ] {
        hip(
            gpu.ensure_kernel_public(MOD_QWEN4, kernels::QWEN4_GEMV_BF16_XF32_SRC, f),
            "load qwen4_gemv_bf16_xf32",
        );
    }
    for f in [DEC_K4, DEC_X4, DEC_SADD] {
        hip(
            gpu.ensure_kernel_public(MOD_DEC, kernels::QWEN4_GEMV_BF16_XF32_DEC35_SRC, f),
            "load dec35",
        );
    }
}

fn ptr(t: &GpuTensor) -> *const std::ffi::c_void {
    t.buf.as_ptr() as *const std::ffi::c_void
}

fn blob_launch(gpu: &Gpu, func: &str, grid: u32, block: u32, mut args: hip_bridge::KernargBlob) {
    args.pad_to(8);
    hip(
        gpu.launch_kernel_blob(func, [grid, 1, 1], [block, 1, 1], 0, args.as_mut_slice()),
        func,
    );
}

/// Shipped `gemv_bf16_xf32_k4`.
fn inc_k4(gpu: &Gpu, w: &GpuTensor, x: &GpuTensor, y: &GpuTensor, m: usize, k: usize, act: bool) {
    let mut a = hip_bridge::KernargBlob::new();
    a.push_ptr(ptr(w));
    a.push_ptr(ptr(x));
    a.push_ptr(ptr(y));
    a.push_i32(m as i32);
    a.push_i32(k as i32);
    a.push_f32(if act { 0.25 } else { 1.0 });
    a.push_i32(i32::from(act));
    blob_launch(gpu, "gemv_bf16_xf32_k4", m as u32, 128, a);
}

/// dec35 `gemv_bf16_xf32_k4_k8192_dec`.
fn dec_k4(gpu: &Gpu, w: &GpuTensor, x: &GpuTensor, y: &GpuTensor, m: usize, act: bool) {
    let mut a = hip_bridge::KernargBlob::new();
    a.push_ptr(ptr(w));
    a.push_ptr(ptr(x));
    a.push_ptr(ptr(y));
    a.push_i32(m as i32);
    a.push_f32(if act { 0.25 } else { 1.0 });
    a.push_i32(i32::from(act));
    blob_launch(gpu, DEC_K4, m as u32, 128, a);
}

type Parts<'a> = [(&'a GpuTensor, &'a GpuTensor, usize); 4];

/// Shipped `gemv_bf16_xf32_x4`.
fn inc_x4(gpu: &Gpu, parts: &Parts, x: &GpuTensor, k: usize) {
    let mut a = hip_bridge::KernargBlob::new();
    for p in parts {
        a.push_ptr(ptr(p.0));
    }
    a.push_ptr(ptr(x));
    for p in parts {
        a.push_ptr(ptr(p.1));
    }
    for p in parts {
        a.push_i32(p.2 as i32);
    }
    a.push_i32(k as i32);
    let rows: usize = parts.iter().map(|p| p.2).sum();
    blob_launch(gpu, "gemv_bf16_xf32_x4", rows as u32, 32, a);
}

/// dec35 `gemv_bf16_xf32_x4_k2048_dec`.
fn dec_x4(gpu: &Gpu, parts: &Parts, x: &GpuTensor) {
    let mut a = hip_bridge::KernargBlob::new();
    for p in parts {
        a.push_ptr(ptr(p.0));
    }
    a.push_ptr(ptr(x));
    for p in parts {
        a.push_ptr(ptr(p.1));
    }
    for p in parts {
        a.push_i32(p.2 as i32);
    }
    let rows: usize = parts.iter().map(|p| p.2).sum();
    blob_launch(gpu, DEC_X4, rows as u32, 32, a);
}

/// Shipped single-matrix `gemv_bf16_xf32`.
fn inc_plain(gpu: &Gpu, w: &GpuTensor, x: &GpuTensor, y: &GpuTensor, m: usize, k: usize) {
    let mut a = hip_bridge::KernargBlob::new();
    a.push_ptr(ptr(w));
    a.push_ptr(ptr(x));
    a.push_ptr(ptr(y));
    a.push_i32(m as i32);
    a.push_i32(k as i32);
    blob_launch(gpu, "gemv_bf16_xf32", m as u32, 32, a);
}

/// Shipped `gemv_bf16_xf32_bf16_scaled_add`.
#[allow(clippy::too_many_arguments)]
fn inc_sadd(
    gpu: &Gpu,
    w: &GpuTensor,
    x: &GpuTensor,
    res: &GpuTensor,
    s: &GpuTensor,
    m: usize,
    k: usize,
) {
    let mut a = hip_bridge::KernargBlob::new();
    a.push_ptr(ptr(w));
    a.push_ptr(ptr(x));
    a.push_ptr(ptr(res));
    a.push_ptr(ptr(s));
    a.push_i32(m as i32);
    a.push_i32(k as i32);
    blob_launch(gpu, "gemv_bf16_xf32_bf16_scaled_add", m as u32, 32, a);
}

/// dec35 `gemv_bf16_xf32_bf16_scaled_add_k512_dec`.
fn dec_sadd(gpu: &Gpu, w: &GpuTensor, x: &GpuTensor, res: &GpuTensor, s: &GpuTensor, m: usize) {
    let mut a = hip_bridge::KernargBlob::new();
    a.push_ptr(ptr(w));
    a.push_ptr(ptr(x));
    a.push_ptr(ptr(res));
    a.push_ptr(ptr(s));
    a.push_i32(m as i32);
    blob_launch(gpu, DEC_SADD, m.div_ceil(2) as u32, 32, a);
}

// ---- comparison -----------------------------------------------------------

#[derive(Default)]
struct Tally {
    arms: usize,
    mismatched_arms: usize,
    words: usize,
    diffs: usize,
    controls: usize,
    undetected: usize,
    errors: Vec<String>,
}

impl Tally {
    fn compare(&mut self, label: &str, truth: &[u32], got: &[u32]) {
        self.arms += 1;
        self.words += truth.len();
        let diff = truth.iter().zip(got).filter(|(a, b)| a != b).count();
        if diff != 0 || truth.len() != got.len() {
            self.mismatched_arms += 1;
            self.diffs += diff;
            let first = truth.iter().zip(got).position(|(a, b)| a != b).unwrap_or(0);
            let msg = format!(
                "MISMATCH {label}: {diff}/{} words, first at {first}: shipped {:08x} new {:08x}",
                truth.len(),
                truth.get(first).copied().unwrap_or(0),
                got.get(first).copied().unwrap_or(0)
            );
            println!("{msg}");
            self.errors.push(msg);
        }
    }

    fn control(&mut self, label: &str, truth: &[u32], got: &[u32]) {
        self.controls += 1;
        let diff = truth.iter().zip(got).filter(|(a, b)| a != b).count();
        if diff == 0 {
            self.undetected += 1;
            let msg = format!("UNDETECTED control {label}");
            println!("{msg}");
            self.errors.push(msg);
        } else {
            println!("control {label}: detected ({diff} words differ)");
        }
    }
}

// ---- weights ----------------------------------------------------------------

/// One HC block's / MoE layer's production tensors as raw BF16 bytes.
struct Layer {
    down: Vec<u8>,     // 256 x 8192
    inject: Vec<u8>,   // 4 x 8192
    up: Vec<u8>,       // 8192 x 256
    router: Vec<u8>,   // 256 x 2048
    selector: Vec<u8>, // 1 x 2048
    sgate: Vec<u8>,    // 512 x 2048
    sup: Vec<u8>,      // 512 x 2048
    sdown: Vec<u8>,    // 2048 x 512
}

fn real_layer(h: &Hfq, l: usize, block: &str) -> Result<Layer, String> {
    let hc = format!("model.language_model.layers.{l}.{block}_hyper_connection");
    let p = format!("model.language_model.layers.{l}.mlp");
    Ok(Layer {
        down: h.bf16(&format!("{hc}.input_mix_weight_down.weight"), HC_RANK, WIDE)?,
        inject: h.bf16(&format!("{hc}.block_inject_weight.weight"), 4, WIDE)?,
        up: h.bf16(&format!("{hc}.input_mix_weight_up.weight"), WIDE, HC_RANK)?,
        router: h.bf16(&format!("{p}.gate.weight"), EXPERTS, HIDDEN)?,
        selector: h.bf16(&format!("{p}.shared_expert_gate.weight"), 1, HIDDEN)?,
        sgate: h.bf16(
            &format!("{p}.shared_expert.gate_proj.weight"),
            SHARED_N,
            HIDDEN,
        )?,
        sup: h.bf16(
            &format!("{p}.shared_expert.up_proj.weight"),
            SHARED_N,
            HIDDEN,
        )?,
        sdown: h.bf16(
            &format!("{p}.shared_expert.down_proj.weight"),
            HIDDEN,
            SHARED_N,
        )?,
    })
}

fn synth_layer(rng: &mut Rng) -> Layer {
    Layer {
        down: synth_bf16(rng, HC_RANK * WIDE),
        inject: synth_bf16(rng, 4 * WIDE),
        up: synth_bf16(rng, WIDE * HC_RANK),
        router: synth_bf16(rng, EXPERTS * HIDDEN),
        selector: synth_bf16(rng, HIDDEN),
        sgate: synth_bf16(rng, SHARED_N * HIDDEN),
        sup: synth_bf16(rng, SHARED_N * HIDDEN),
        sdown: synth_bf16(rng, HIDDEN * SHARED_N),
    }
}

fn load_layer(hfq: &mut Option<Hfq>, l: usize, block: &str, rng: &mut Rng) -> (Layer, bool) {
    if let Some(h) = hfq.as_ref() {
        match real_layer(h, l, block) {
            Ok(layer) => return (layer, true),
            Err(e) => {
                println!("FALLBACK synthetic weights: layer {l} {block}: {e}");
                *hfq = None;
            }
        }
    }
    (synth_layer(rng), false)
}

fn ple_weight(
    hfq: &Option<Hfq>,
    suffix: &str,
    m: usize,
    k: usize,
    rng: &mut Rng,
) -> (Vec<u8>, bool) {
    if let Some(h) = hfq.as_ref() {
        match h.bf16_suffix(suffix, m, k) {
            Ok(b) => return (b, true),
            Err(e) => println!("FALLBACK synthetic weights: {suffix}: {e}"),
        }
    }
    (synth_bf16(rng, m * k), false)
}

// ---- the production-shape arms ----------------------------------------------

struct Tensors {
    down: GpuTensor,
    inject: GpuTensor,
    up: GpuTensor,
    router: GpuTensor,
    selector: GpuTensor,
    sgate: GpuTensor,
    sup: GpuTensor,
    sdown: GpuTensor,
}

fn upload_layer(gpu: &mut Gpu, l: &Layer) -> Tensors {
    Tensors {
        down: upload_bf16(gpu, &l.down, HC_RANK, WIDE),
        inject: upload_bf16(gpu, &l.inject, 4, WIDE),
        up: upload_bf16(gpu, &l.up, WIDE, HC_RANK),
        router: upload_bf16(gpu, &l.router, EXPERTS, HIDDEN),
        selector: upload_bf16(gpu, &l.selector, 1, HIDDEN),
        sgate: upload_bf16(gpu, &l.sgate, SHARED_N, HIDDEN),
        sup: upload_bf16(gpu, &l.sup, SHARED_N, HIDDEN),
        sdown: upload_bf16(gpu, &l.sdown, HIDDEN, SHARED_N),
    }
}

fn free_layer(gpu: &mut Gpu, t: Tensors) {
    for w in [
        t.down, t.inject, t.up, t.router, t.selector, t.sgate, t.sup, t.sdown,
    ] {
        let _ = gpu.free_tensor(w);
    }
}

/// Production shapes on one layer block, one x kind, shipped vs routed vs direct.
fn production_arms(
    gpu: &mut Gpu,
    t: &Tensors,
    rng: &mut Rng,
    rounded: bool,
    tag: &str,
    tally: &mut Tally,
) {
    let x8192 = upload_f32(gpu, &synth_x(rng, WIDE, rounded));
    let x256 = upload_f32(gpu, &synth_x(rng, HC_RANK, rounded));
    let x2048 = upload_f32(gpu, &synth_x(rng, HIDDEN, rounded));
    let x512 = upload_f32(gpu, &synth_x(rng, SHARED_N, rounded));
    let scalar = upload_f32(gpu, &[(rng.unit() * 2.0 - 1.0) * 1.5]);
    let residual: Vec<f32> = synth_x(rng, HIDDEN, false);

    // HC down (hc_act on / off) and block-inject.
    for (name, w, m, acts) in [
        ("hc_down", &t.down, HC_RANK, [true, false]),
        ("hc_inject", &t.inject, 4, [false, true]),
    ] {
        for act in acts {
            let label = format!("{tag} {name} {m}x{WIDE} act={act}");
            let truth = alloc_out(gpu, m, None);
            inc_k4(gpu, w, &x8192, &truth.live, m, WIDE, act);
            let truth_w = fetch(gpu, &truth);
            let routed = alloc_out(gpu, m, None);
            hip(
                gpu.gemv_bf16_xf32_k4(w, &x8192, &routed.live, m, WIDE, act.then_some(0.25)),
                "routed k4",
            );
            tally.compare(&format!("{label} routed"), &truth_w, &fetch(gpu, &routed));
            let direct = alloc_out(gpu, m, None);
            dec_k4(gpu, w, &x8192, &direct.live, m, act);
            tally.compare(&format!("{label} direct"), &truth_w, &fetch(gpu, &direct));
            free_outs(gpu, vec![truth, routed, direct]);
        }
    }

    // HC up: not rerouted, shipped kernel on both sides.
    {
        let label = format!("{tag} hc_up {WIDE}x{HC_RANK}");
        let truth = alloc_out(gpu, WIDE, None);
        inc_plain(gpu, &t.up, &x256, &truth.live, WIDE, HC_RANK);
        let truth_w = fetch(gpu, &truth);
        let routed = alloc_out(gpu, WIDE, None);
        hip(
            gpu.gemv_bf16_xf32(&t.up, &x256, &routed.live, WIDE, HC_RANK),
            "routed up",
        );
        tally.compare(&format!("{label} routed"), &truth_w, &fetch(gpu, &routed));
        free_outs(gpu, vec![truth, routed]);
    }

    // x4: router, selector, shared gate / up.
    {
        let ms = [EXPERTS, 1, SHARED_N, SHARED_N];
        let label = format!("{tag} x4 {EXPERTS}+1+{SHARED_N}+{SHARED_N} x {HIDDEN}");
        let alloc4 =
            |gpu: &mut Gpu| -> Vec<Out> { ms.iter().map(|&m| alloc_out(gpu, m, None)).collect() };
        let ws = [&t.router, &t.selector, &t.sgate, &t.sup];
        let truth = alloc4(gpu);
        {
            let parts: Parts = [
                (ws[0], &truth[0].live, ms[0]),
                (ws[1], &truth[1].live, ms[1]),
                (ws[2], &truth[2].live, ms[2]),
                (ws[3], &truth[3].live, ms[3]),
            ];
            inc_x4(gpu, &parts, &x2048, HIDDEN);
        }
        let truth_w: Vec<Vec<u32>> = truth.iter().map(|o| fetch(gpu, o)).collect();
        let routed = alloc4(gpu);
        {
            let parts: Parts = [
                (ws[0], &routed[0].live, ms[0]),
                (ws[1], &routed[1].live, ms[1]),
                (ws[2], &routed[2].live, ms[2]),
                (ws[3], &routed[3].live, ms[3]),
            ];
            hip(gpu.gemv_bf16_xf32_x4(parts, &x2048, HIDDEN), "routed x4");
        }
        let direct = alloc4(gpu);
        {
            let parts: Parts = [
                (ws[0], &direct[0].live, ms[0]),
                (ws[1], &direct[1].live, ms[1]),
                (ws[2], &direct[2].live, ms[2]),
                (ws[3], &direct[3].live, ms[3]),
            ];
            dec_x4(gpu, &parts, &x2048);
        }
        for (i, name) in ["router", "selector", "shared_gate", "shared_up"]
            .iter()
            .enumerate()
        {
            tally.compare(
                &format!("{label} {name} routed"),
                &truth_w[i],
                &fetch(gpu, &routed[i]),
            );
            tally.compare(
                &format!("{label} {name} direct"),
                &truth_w[i],
                &fetch(gpu, &direct[i]),
            );
        }
        free_outs(gpu, truth);
        free_outs(gpu, routed);
        free_outs(gpu, direct);
    }

    // Shared down scaled add (in place on the residual).
    {
        let label = format!("{tag} sadd {HIDDEN}x{SHARED_N}");
        let truth = alloc_out(gpu, HIDDEN, Some(residual.as_slice()));
        inc_sadd(gpu, &t.sdown, &x512, &truth.live, &scalar, HIDDEN, SHARED_N);
        let truth_w = fetch(gpu, &truth);
        let routed = alloc_out(gpu, HIDDEN, Some(residual.as_slice()));
        hip(
            gpu.gemv_bf16_xf32_bf16_scaled_add(
                &t.sdown,
                &x512,
                &routed.live,
                &scalar,
                HIDDEN,
                SHARED_N,
            ),
            "routed sadd",
        );
        tally.compare(&format!("{label} routed"), &truth_w, &fetch(gpu, &routed));
        let direct = alloc_out(gpu, HIDDEN, Some(residual.as_slice()));
        dec_sadd(gpu, &t.sdown, &x512, &direct.live, &scalar, HIDDEN);
        tally.compare(&format!("{label} direct"), &truth_w, &fetch(gpu, &direct));
        free_outs(gpu, vec![truth, routed, direct]);
    }

    // Negative control: shipped side one weight row off.
    {
        let truth = alloc_out(gpu, 4, None);
        inc_k4(gpu, &t.inject, &x8192, &truth.live, 4, WIDE, false);
        let truth_w = fetch(gpu, &truth);
        let off = alloc_out(gpu, 3, None);
        // Rows 1..4 of the block-inject weight against the direct entry's rows 0..3.
        let shifted = t.inject.sub_offset(WIDE, 3 * WIDE);
        dec_k4(gpu, &shifted, &x8192, &off.live, 3, false);
        let off_w = fetch(gpu, &off);
        // Compare the shifted run's live words with the shipped rows 0..3 (must differ).
        tally.control(
            &format!("{tag} hc_inject row-offset"),
            &truth_w[GUARD..GUARD + 3],
            &off_w[GUARD..GUARD + 3],
        );
        free_outs(gpu, vec![truth, off]);
    }

    for t in [x8192, x256, x2048, x512, scalar] {
        let _ = gpu.free_tensor(t);
    }
}

/// PLE key / value projections (K = 2048 single matrix).
fn ple_arms(gpu: &mut Gpu, hfq: &Option<Hfq>, rng: &mut Rng, rounded: bool, tally: &mut Tally) {
    for (suffix, m, label) in [
        ("ple.key_proj.weight", 8192usize, "ple_key"),
        ("ple.value_proj.weight", 2048usize, "ple_value"),
    ] {
        let (bytes, real) = ple_weight(hfq, suffix, m, HIDDEN, rng);
        let w = upload_bf16(gpu, &bytes, m, HIDDEN);
        let x = upload_f32(gpu, &synth_x(rng, HIDDEN, rounded));
        let truth = alloc_out(gpu, m, None);
        inc_plain(gpu, &w, &x, &truth.live, m, HIDDEN);
        let truth_w = fetch(gpu, &truth);
        let routed = alloc_out(gpu, m, None);
        hip(
            gpu.gemv_bf16_xf32(&w, &x, &routed.live, m, HIDDEN),
            "routed plain",
        );
        let name = format!(
            "{label} {m}x{HIDDEN} ({}) x={}",
            if real { "real" } else { "synthetic" },
            if rounded { "bf16" } else { "f32" }
        );
        tally.compare(&format!("{name} routed"), &truth_w, &fetch(gpu, &routed));
        let direct = alloc_out(gpu, m, None);
        {
            let parts: Parts = [
                (&w, &direct.live, m),
                (&w, &direct.live, 0),
                (&w, &direct.live, 0),
                (&w, &direct.live, 0),
            ];
            dec_x4(gpu, &parts, &x);
        }
        tally.compare(&format!("{name} direct"), &truth_w, &fetch(gpu, &direct));
        free_outs(gpu, vec![truth, routed, direct]);
        let _ = gpu.free_tensor(w);
        let _ = gpu.free_tensor(x);
    }
}

/// Ragged / odd shapes the production launcher never routes: dec35 entries launched directly.
fn ragged_arms(gpu: &mut Gpu, rng: &mut Rng, tally: &mut Tally) {
    // k4 at K = 8192, M ragged.
    for m in [1usize, 2, 3, 4, 5, 7, 255, 256, 257, 1000] {
        let w = upload_bf16(gpu, &synth_bf16(rng, m * WIDE), m, WIDE);
        let x = upload_f32(gpu, &synth_x(rng, WIDE, false));
        for act in [false, true] {
            let truth = alloc_out(gpu, m, None);
            inc_k4(gpu, &w, &x, &truth.live, m, WIDE, act);
            let truth_w = fetch(gpu, &truth);
            let direct = alloc_out(gpu, m, None);
            dec_k4(gpu, &w, &x, &direct.live, m, act);
            tally.compare(
                &format!("ragged k4 M={m} act={act}"),
                &truth_w,
                &fetch(gpu, &direct),
            );
            free_outs(gpu, vec![truth, direct]);
        }
        let _ = gpu.free_tensor(w);
        let _ = gpu.free_tensor(x);
    }
    // x4 at K = 2048, part rows ragged, empty parts.
    for ms in [
        [1usize, 0, 0, 0],
        [0, 0, 0, 5],
        [7, 0, 3, 0],
        [1, 1, 1, 1],
        [300, 0, 0, 0],
        [0, 33, 0, 64],
        [256, 1, 512, 512],
    ] {
        let ws: Vec<GpuTensor> = ms
            .iter()
            .map(|&m| upload_bf16(gpu, &synth_bf16(rng, m.max(1) * HIDDEN), m.max(1), HIDDEN))
            .collect();
        let x = upload_f32(gpu, &synth_x(rng, HIDDEN, false));
        let truth: Vec<Out> = ms.iter().map(|&m| alloc_out(gpu, m.max(1), None)).collect();
        {
            let parts: Parts = [
                (&ws[0], &truth[0].live, ms[0]),
                (&ws[1], &truth[1].live, ms[1]),
                (&ws[2], &truth[2].live, ms[2]),
                (&ws[3], &truth[3].live, ms[3]),
            ];
            inc_x4(gpu, &parts, &x, HIDDEN);
        }
        let truth_w: Vec<Vec<u32>> = truth.iter().map(|o| fetch(gpu, o)).collect();
        let direct: Vec<Out> = ms.iter().map(|&m| alloc_out(gpu, m.max(1), None)).collect();
        {
            let parts: Parts = [
                (&ws[0], &direct[0].live, ms[0]),
                (&ws[1], &direct[1].live, ms[1]),
                (&ws[2], &direct[2].live, ms[2]),
                (&ws[3], &direct[3].live, ms[3]),
            ];
            dec_x4(gpu, &parts, &x);
        }
        for i in 0..4 {
            tally.compare(
                &format!("ragged x4 {ms:?} part {i}"),
                &truth_w[i],
                &fetch(gpu, &direct[i]),
            );
        }
        free_outs(gpu, truth);
        free_outs(gpu, direct);
        for w in ws {
            let _ = gpu.free_tensor(w);
        }
        let _ = gpu.free_tensor(x);
    }
    // Single matrix at K = 2048 through the x4 entry, M ragged.
    for m in [1usize, 2, 5, 31, 2048, 2049, 8192] {
        let w = upload_bf16(gpu, &synth_bf16(rng, m * HIDDEN), m, HIDDEN);
        let x = upload_f32(gpu, &synth_x(rng, HIDDEN, false));
        let truth = alloc_out(gpu, m, None);
        inc_plain(gpu, &w, &x, &truth.live, m, HIDDEN);
        let truth_w = fetch(gpu, &truth);
        let direct = alloc_out(gpu, m, None);
        {
            let parts: Parts = [
                (&w, &direct.live, m),
                (&w, &direct.live, 0),
                (&w, &direct.live, 0),
                (&w, &direct.live, 0),
            ];
            dec_x4(gpu, &parts, &x);
        }
        tally.compare(
            &format!("ragged plain K=2048 M={m}"),
            &truth_w,
            &fetch(gpu, &direct),
        );
        free_outs(gpu, vec![truth, direct]);
        let _ = gpu.free_tensor(w);
        let _ = gpu.free_tensor(x);
    }
    // Scaled add at K = 512, M odd / tiny.
    for m in [1usize, 2, 3, 5, 2047, 2048, 2049] {
        let w = upload_bf16(gpu, &synth_bf16(rng, m * SHARED_N), m, SHARED_N);
        let x = upload_f32(gpu, &synth_x(rng, SHARED_N, true));
        let s = upload_f32(gpu, &[(rng.unit() * 2.0 - 1.0) * 1.5]);
        let residual = synth_x(rng, m, false);
        let truth = alloc_out(gpu, m, Some(residual.as_slice()));
        inc_sadd(gpu, &w, &x, &truth.live, &s, m, SHARED_N);
        let truth_w = fetch(gpu, &truth);
        let direct = alloc_out(gpu, m, Some(residual.as_slice()));
        dec_sadd(gpu, &w, &x, &direct.live, &s, m);
        tally.compare(
            &format!("ragged sadd M={m}"),
            &truth_w,
            &fetch(gpu, &direct),
        );
        free_outs(gpu, vec![truth, direct]);
        let _ = gpu.free_tensor(w);
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(s);
    }
}

// ---- PM4 recorded / retained arm ------------------------------------------------

/// The routed launches of one decode-shaped sequence, recorded, lowered to one retained PM4
/// body and replayed over poisoned outputs: every output word must equal the eager routed one.
fn pm4_arm(gpu: &mut Gpu, t: &Tensors, rng: &mut Rng, tally: &mut Tally) -> Result<(), String> {
    let x8192 = upload_f32(gpu, &synth_x(rng, WIDE, true));
    let x256 = upload_f32(gpu, &synth_x(rng, HC_RANK, true));
    let x2048 = upload_f32(gpu, &synth_x(rng, HIDDEN, true));
    let x512 = upload_f32(gpu, &synth_x(rng, SHARED_N, true));
    let scalar = upload_f32(gpu, &[0.75]);
    let residual = synth_x(rng, HIDDEN, false);
    let ms = [EXPERTS, 1, SHARED_N, SHARED_N];
    let down = alloc_out(gpu, HC_RANK, None);
    let inject = alloc_out(gpu, 4, None);
    let up = alloc_out(gpu, WIDE, None);
    let x4: Vec<Out> = ms.iter().map(|&m| alloc_out(gpu, m, None)).collect();
    let sadd = alloc_out(gpu, HIDDEN, Some(residual.as_slice()));
    let ple = alloc_out(gpu, 2048, None);
    let ple_w = upload_bf16(gpu, &synth_bf16(rng, 2048 * HIDDEN), 2048, HIDDEN);

    let sequence = |gpu: &mut Gpu| -> Result<(), String> {
        let e = |e: hip_bridge::HipError| format!("{e:?}");
        gpu.gemv_bf16_xf32_k4(&t.down, &x8192, &down.live, HC_RANK, WIDE, Some(0.25))
            .map_err(e)?;
        gpu.gemv_bf16_xf32_k4(&t.inject, &x8192, &inject.live, 4, WIDE, None)
            .map_err(e)?;
        gpu.gemv_bf16_xf32(&t.up, &x256, &up.live, WIDE, HC_RANK)
            .map_err(e)?;
        let parts: Parts = [
            (&t.router, &x4[0].live, ms[0]),
            (&t.selector, &x4[1].live, ms[1]),
            (&t.sgate, &x4[2].live, ms[2]),
            (&t.sup, &x4[3].live, ms[3]),
        ];
        gpu.gemv_bf16_xf32_x4(parts, &x2048, HIDDEN).map_err(e)?;
        gpu.gemv_bf16_xf32_bf16_scaled_add(&t.sdown, &x512, &sadd.live, &scalar, HIDDEN, SHARED_N)
            .map_err(e)?;
        gpu.gemv_bf16_xf32(&ple_w, &x2048, &ple.live, 2048, HIDDEN)
            .map_err(e)?;
        Ok(())
    };
    let all_outs = || -> Vec<&Out> {
        let mut v = vec![&down, &inject, &up, &sadd, &ple];
        v.extend(x4.iter());
        v
    };

    // Eager reference (also loads every kernel before the capture opens).
    gpu.replay = ReplayController::new(ReplayBackendRequest::Hip);
    sequence(gpu)?;
    let eager: Vec<Vec<u32>> = all_outs().iter().map(|o| fetch(gpu, o)).collect();

    for o in all_outs() {
        reset(gpu, o);
    }
    gpu.replay = ReplayController::new_manual_pm4();
    gpu.replay.set_forward_eligible(true);
    gpu.replay.begin_capture().map_err(|e| e.to_string())?;
    sequence(gpu)?;
    gpu.replay.finish_capture().map_err(|e| e.to_string())?;
    gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
    let recorded: Vec<String> = gpu
        .replay
        .recorded_launches()
        .iter()
        .map(|l| l.kernel.clone())
        .collect();
    let expected = [DEC_K4, DEC_K4, "gemv_bf16_xf32", DEC_X4, DEC_SADD, DEC_X4];
    if recorded != expected {
        return Err(format!("recorded kernels {recorded:?} != {expected:?}"));
    }
    let n = recorded.len();
    let (dispatches, _, _) = gpu
        .replay
        .prepare_pm4_prefix(gpu.device_id as usize, n)
        .map_err(|e| format!("prepare_pm4_prefix: {e}"))?;
    if dispatches != n || !gpu.replay.prepared_pm4_plan_ready() {
        return Err(format!("PM4 prepare census {dispatches}/{n}"));
    }
    // The capture itself ran the launches; poison every output, then replay only the PM4 body.
    for o in all_outs() {
        reset(gpu, o);
    }
    // SAFETY: every captured operand stays allocated and unmoved until after synchronisation.
    match unsafe { gpu.replay.replay_pm4_checked(0) } {
        Ok(_) => {}
        Err(failure) => {
            let proven = failure.quiescence == ReplayQuiescence::Proven;
            return Err(format!(
                "PM4 replay: {}; quiescence proven {proven}",
                failure.error
            ));
        }
    }
    gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
    let names = [
        "hc_down",
        "hc_inject",
        "hc_up",
        "sadd",
        "ple_value",
        "router",
        "selector",
        "shared_gate",
        "shared_up",
    ];
    for ((o, truth), name) in all_outs().iter().zip(&eager).zip(names) {
        tally.compare(
            &format!("pm4 retained replay {name}"),
            truth,
            &fetch(gpu, o),
        );
    }
    println!("pm4: {n} launches recorded as {recorded:?}, retained body replayed");
    free_outs(gpu, vec![down, inject, up, sadd, ple]);
    free_outs(gpu, x4);
    for t in [x8192, x256, x2048, x512, scalar, ple_w] {
        let _ = gpu.free_tensor(t);
    }
    gpu.replay = ReplayController::new(ReplayBackendRequest::Hip);
    Ok(())
}

// ---- bench ------------------------------------------------------------------------

/// Median us/launch of `launch` over `reps` batches of `n` back-to-back launches on a ring of
/// `ring` weight copies (so every launch streams cold weights).
fn bench<F: FnMut(&mut Gpu, usize)>(gpu: &mut Gpu, ring: usize, reps: usize, mut launch: F) -> f64 {
    let n = ring * 6;
    for i in 0..ring {
        launch(gpu, i);
    }
    gpu.hip.device_synchronize().expect("sync");
    let mut samples: Vec<f64> = (0..reps)
        .map(|_| {
            let t0 = Instant::now();
            for i in 0..n {
                launch(gpu, i % ring);
            }
            gpu.hip.device_synchronize().expect("sync");
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        })
        .collect();
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn bench_all(gpu: &mut Gpu, l: &Layer, rng: &mut Rng, reps: usize) {
    println!("\nstandalone us/launch (median of {reps} batches, ring of cold weight copies; host-launched back to back)");
    println!(
        "{:<34} {:>10} {:>10} {:>9}",
        "shape", "shipped us", "dec35 us", "delta us"
    );
    let x8192 = upload_f32(gpu, &synth_x(rng, WIDE, true));
    let x2048 = upload_f32(gpu, &synth_x(rng, HIDDEN, true));
    let x512 = upload_f32(gpu, &synth_x(rng, SHARED_N, true));
    let scalar = upload_f32(gpu, &[0.75]);
    let res = upload_f32(gpu, &synth_x(rng, HIDDEN, false));
    let y = gpu.alloc_tensor(&[WIDE + 8], DType::F32).expect("y");
    let ys: Vec<GpuTensor> = (0..4)
        .map(|_| gpu.alloc_tensor(&[1024], DType::F32).expect("y"))
        .collect();
    let ring_for = |bytes: usize| ((320usize << 20) / bytes).clamp(8, 4096);

    let ring_of = |gpu: &mut Gpu, bytes: &[u8], m: usize, k: usize| -> Vec<GpuTensor> {
        (0..ring_for(bytes.len()))
            .map(|_| upload_bf16(gpu, bytes, m, k))
            .collect()
    };

    // HC down / inject.
    for (name, bytes, m, act) in [
        ("hc_down 256x8192 hc_act", &l.down, HC_RANK, true),
        ("hc_inject 4x8192", &l.inject, 4, false),
    ] {
        let ws = ring_of(gpu, bytes, m, WIDE);
        let ring = ws.len();
        let old = bench(gpu, ring, reps, |g, i| {
            inc_k4(g, &ws[i], &x8192, &y, m, WIDE, act)
        });
        let new = bench(gpu, ring, reps, |g, i| {
            hip(
                g.gemv_bf16_xf32_k4(&ws[i], &x8192, &y, m, WIDE, act.then_some(0.25)),
                "k4",
            )
        });
        println!(
            "{name:<34} {old:>10.2} {new:>10.2} {:>9.2}  ({:.2} MB)",
            new - old,
            bytes.len() as f64 / 1e6
        );
        for w in ws {
            let _ = gpu.free_tensor(w);
        }
    }
    // x4.
    {
        let rows = EXPERTS + 1 + 2 * SHARED_N;
        let sets: Vec<[GpuTensor; 4]> = (0..ring_for(rows * HIDDEN * 2))
            .map(|_| {
                [
                    upload_bf16(gpu, &l.router, EXPERTS, HIDDEN),
                    upload_bf16(gpu, &l.selector, 1, HIDDEN),
                    upload_bf16(gpu, &l.sgate, SHARED_N, HIDDEN),
                    upload_bf16(gpu, &l.sup, SHARED_N, HIDDEN),
                ]
            })
            .collect();
        let ring = sets.len();
        let ms = [EXPERTS, 1, SHARED_N, SHARED_N];
        let old = bench(gpu, ring, reps, |g, i| {
            let p: Parts = [
                (&sets[i][0], &ys[0], ms[0]),
                (&sets[i][1], &ys[1], ms[1]),
                (&sets[i][2], &ys[2], ms[2]),
                (&sets[i][3], &ys[3], ms[3]),
            ];
            inc_x4(g, &p, &x2048, HIDDEN)
        });
        let new = bench(gpu, ring, reps, |g, i| {
            let p: Parts = [
                (&sets[i][0], &ys[0], ms[0]),
                (&sets[i][1], &ys[1], ms[1]),
                (&sets[i][2], &ys[2], ms[2]),
                (&sets[i][3], &ys[3], ms[3]),
            ];
            hip(g.gemv_bf16_xf32_x4(p, &x2048, HIDDEN), "x4")
        });
        println!(
            "{:<34} {old:>10.2} {new:>10.2} {:>9.2}",
            "x4 256+1+512+512 x2048",
            new - old
        );
        for s in sets {
            for w in s {
                let _ = gpu.free_tensor(w);
            }
        }
    }
    // Shared down scaled add.
    {
        let ws = ring_of(gpu, &l.sdown, HIDDEN, SHARED_N);
        let ring = ws.len();
        let old = bench(gpu, ring, reps, |g, i| {
            inc_sadd(g, &ws[i], &x512, &res, &scalar, HIDDEN, SHARED_N)
        });
        let new = bench(gpu, ring, reps, |g, i| {
            hip(
                g.gemv_bf16_xf32_bf16_scaled_add(&ws[i], &x512, &res, &scalar, HIDDEN, SHARED_N),
                "sadd",
            )
        });
        println!(
            "{:<34} {old:>10.2} {new:>10.2} {:>9.2}",
            "sadd 2048x512",
            new - old
        );
        for w in ws {
            let _ = gpu.free_tensor(w);
        }
    }
    // HC up (unchanged) and the PLE projections.
    {
        let ws = ring_of(gpu, &l.up, WIDE, HC_RANK);
        let ring = ws.len();
        let x256 = upload_f32(gpu, &synth_x(rng, HC_RANK, true));
        let old = bench(gpu, ring, reps, |g, i| {
            inc_plain(g, &ws[i], &x256, &y, WIDE, HC_RANK)
        });
        let new = bench(gpu, ring, reps, |g, i| {
            hip(g.gemv_bf16_xf32(&ws[i], &x256, &y, WIDE, HC_RANK), "up")
        });
        println!(
            "{:<34} {old:>10.2} {new:>10.2} {:>9.2}  (not rerouted)",
            "hc_up 8192x256",
            new - old
        );
        for w in ws {
            let _ = gpu.free_tensor(w);
        }
        let _ = gpu.free_tensor(x256);
    }
    for (name, m) in [
        ("ple_value 2048x2048", 2048usize),
        ("ple_key 8192x2048", 8192usize),
    ] {
        let bytes = synth_bf16(rng, m * HIDDEN);
        let ws = ring_of(gpu, &bytes, m, HIDDEN);
        let ring = ws.len();
        let old = bench(gpu, ring, reps, |g, i| {
            inc_plain(g, &ws[i], &x2048, &y, m, HIDDEN)
        });
        let new = bench(gpu, ring, reps, |g, i| {
            hip(g.gemv_bf16_xf32(&ws[i], &x2048, &y, m, HIDDEN), "plain")
        });
        println!("{name:<34} {old:>10.2} {new:>10.2} {:>9.2}", new - old);
        for w in ws {
            let _ = gpu.free_tensor(w);
        }
    }
    for t in [x8192, x2048, x512, scalar, res, y] {
        let _ = gpu.free_tensor(t);
    }
    for t in ys {
        let _ = gpu.free_tensor(t);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let val = |f: &str| {
        args.iter()
            .position(|a| a == f)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let model = val("--model");
    let layers: Vec<usize> = val("--layers")
        .unwrap_or_else(|| "0,17,39".to_string())
        .split(',')
        .map(|s| s.parse().expect("--layers"))
        .collect();
    let seeds: usize = val("--seeds").map_or(2, |s| s.parse().expect("--seeds"));
    let reps: usize = val("--bench-reps").map_or(5, |s| s.parse().expect("--bench-reps"));

    let mut hfq = match model {
        Some(path) if !flag("--synthetic") => match Hfq::open(&path) {
            Ok(h) => Some(h),
            Err(e) => {
                println!("FALLBACK synthetic weights: {e}");
                None
            }
        },
        _ => None,
    };
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch={} device={}", gpu.arch, gpu.device_id);
    if gpu.arch != "gfx1201" {
        println!("FAIL: needs an exact gfx1201 device (got {})", gpu.arch);
        std::process::exit(2);
    }
    load_kernels(&mut gpu);
    let mut tally = Tally::default();
    let mut rng = Rng(0xDEC3_5B16);
    let mut first: Option<Layer> = None;

    for &l in &layers {
        for block in ["attn", "mlp"] {
            let (layer, real) = load_layer(&mut hfq, l, block, &mut rng);
            println!(
                "== layer {l} {block} ({} weights)",
                if real { "real" } else { "synthetic" }
            );
            let t = upload_layer(&mut gpu, &layer);
            for seed in 0..seeds {
                for rounded in [true, false] {
                    let tag = format!(
                        "L{l} {block} s{seed} x={}",
                        if rounded { "bf16" } else { "f32" }
                    );
                    production_arms(&mut gpu, &t, &mut rng, rounded, &tag, &mut tally);
                }
            }
            if first.is_none() {
                first = Some(layer);
                if !flag("--no-pm4") {
                    match pm4_arm(&mut gpu, &t, &mut rng, &mut tally) {
                        Ok(()) => {}
                        Err(e) => {
                            println!("FAIL pm4: {e}");
                            tally.errors.push(format!("pm4: {e}"));
                        }
                    }
                }
            }
            free_layer(&mut gpu, t);
        }
    }
    for rounded in [true, false] {
        ple_arms(&mut gpu, &hfq, &mut rng, rounded, &mut tally);
    }
    ragged_arms(&mut gpu, &mut rng, &mut tally);

    if flag("--bench") {
        if let Some(l) = first.as_ref() {
            bench_all(&mut gpu, l, &mut rng, reps);
        }
    }

    println!(
        "\nsummary: {} arms, {} words compared, {} mismatched arms ({} words), {} controls ({} undetected)",
        tally.arms, tally.words, tally.mismatched_arms, tally.diffs, tally.controls, tally.undetected
    );
    if tally.errors.is_empty() && tally.arms > 0 && tally.controls > 0 {
        println!("PASS: dec35 entries byte-identical to the shipped kernels");
    } else {
        println!("FAIL ({} problems)", tally.errors.len());
        std::process::exit(1);
    }
}
