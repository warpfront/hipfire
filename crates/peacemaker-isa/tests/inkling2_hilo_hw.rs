// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M2 controller hi/lo hardware harness (PMRG-PLAN §4 M2): the price cells of the incumbent hipcc chain
//! (`inkling2_gemm_hilo_h16_r1[_gfx11]` + `inkling2_control_up_blend_hilo[_gfx11]`, `rdna-compute/src/
//! inkling2_hilo.rs`: the controller weights are the compact F16 backing) against measured streaming floors over
//! the same bytes; the F32 `inkling2_gemm_hilo_f32_r1[_gfx11]` prices the sink / dynamic-tap cells.
//!
//! ```text
//! HILO_ARCH=gfx1201 HILO_WORKDIR=<dir, not /tmp> HILO_OUT=<json> \
//!   cargo test --release -p peacemaker-isa --test inkling2_hilo_hw -- --ignored --nocapture price
//! ```
//!
//! Environment: `HILO_ARCH` (`gfx1201` | `gfx1100` | `gfx1151`, required), `HILO_WORKDIR` (required),
//! `HILO_SETS` (distinct weight sets, default 48: more bytes than any MALL), `HILO_REPS` (graph replays,
//! default 30), `HILO_OUT` (json path), `HILO_HIPCC` (default `hipcc`).
//!
//! Every cell is timed as graph replays of `HILO_SETS` chains over distinct weight sets (cold weights, as in
//! the decode body where 48 visits stream 48 different controller weights), per-chain microseconds; the same
//! cell is also timed as eager launches (host launch rate visible). Floors are streaming reads of the exact
//! byte ranges the chain touches (one dispatch and two dependent dispatches) and an empty two-kernel chain.
//!
//! `oracle`: PM `down_h` / `blend` against hipcc `h16_r1` / the blend over F16 weights (generated as finite
//! F16-representable F32 values, `-0`, subnormals and max-finite classes mixed in, then packed to F16 bits); hipcc's
//! `h16_r1` against its own F32 `f32_r1` fed the widened weights (the compact format's bitwise claim); the F32 PM
//! `down` twin against `f32_r1` (the dynamic conv taps). `HILO_PM_DOWN_CO` / `HILO_PM_DOWN_H_CO` / `HILO_PM_BLEND_CO`
//! substitute pinned PM images for the in-process native assembly.

use hip_bridge::{DeviceBuffer, Function, HipRuntime, KernargBlob, Stream};
use peacemaker_isa::kernels::inkling2_hilo as pm;
use peacemaker_isa::{native, Arch, Emitted};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

// ───────────────────────── Shapes (the controller on the real decode body) ─────────────────────────

/// Controller down projection `[64, 4608]`: `g = D x`.
const DOWN_M: usize = 64;
const DOWN_K: usize = 4608;
/// Controller gain / forget `[2304, 64]`.
const UP_M: usize = 2304;
const UP_K: usize = 64;
const MAXP: usize = 4;

struct Env {
    arch: Arch,
    workdir: PathBuf,
    sets: usize,
    reps: usize,
    out: Option<PathBuf>,
}

impl Env {
    fn read() -> Env {
        let arch = match std::env::var("HILO_ARCH").as_deref() {
            Ok("gfx1201") => Arch::Gfx1201,
            Ok("gfx1100") => Arch::Gfx1100,
            Ok("gfx1151") => Arch::Gfx1151,
            other => panic!("HILO_ARCH must be gfx1201|gfx1100|gfx1151, got {other:?}"),
        };
        let workdir =
            PathBuf::from(std::env::var("HILO_WORKDIR").expect("HILO_WORKDIR (not /tmp)"));
        assert!(
            !workdir.starts_with("/tmp"),
            "HILO_WORKDIR must not be under /tmp"
        );
        std::fs::create_dir_all(&workdir).expect("create HILO_WORKDIR");
        let num = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |s| s.parse().unwrap());
        Env {
            arch,
            workdir,
            sets: num("HILO_SETS", 48),
            reps: num("HILO_REPS", 30),
            out: std::env::var("HILO_OUT").ok().map(PathBuf::from),
        }
    }
    fn gfx12(&self) -> bool {
        self.arch == Arch::Gfx1201
    }
}

// ───────────────────────── Device helpers ─────────────────────────

struct Card {
    rt: HipRuntime,
}

impl Card {
    fn alloc(&self, bytes: usize) -> DeviceBuffer {
        self.rt.malloc(bytes.max(4)).expect("hipMalloc")
    }
    fn upload(&self, bytes: &[u8]) -> DeviceBuffer {
        let d = self.alloc(bytes.len());
        self.rt.memcpy_htod(&d, bytes).expect("upload");
        d
    }
    fn read(&self, d: &DeviceBuffer, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.rt.memcpy_dtoh(&mut v, d).expect("readback");
        v
    }
    fn sync(&self) {
        self.rt.device_synchronize().expect("synchronize");
    }
    fn load(&self, image: &[u8], symbols: &[&str]) -> Vec<Function> {
        let m = self.rt.module_load_data(image).expect("hipModuleLoadData");
        let out = symbols
            .iter()
            .map(|s| {
                self.rt
                    .module_get_function(&m, s)
                    .unwrap_or_else(|e| panic!("hipModuleGetFunction({s}): {e}"))
            })
            .collect();
        std::mem::forget(m);
        out
    }
}

fn splitmix(z: u64) -> u64 {
    let mut z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        let s = splitmix(seed);
        Rng(if s == 0 { 0x1234_5678_9ABC_DEF1 } else { s })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-1, 1).
    fn sym(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }
}

fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}
fn minimum(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

// ───────────────────────── Incumbent hipcc objects ─────────────────────────

/// `(gfx12 source, gfx11 source)`: the first two raw string literals of `inkling2_hilo.rs`.
fn hip_sources() -> (String, String) {
    const SRC: &str = include_str!("../../rdna-compute/src/inkling2_hilo.rs");
    let mut blocks: Vec<&str> = Vec::new();
    let mut rest = SRC;
    while let Some(i) = rest.find("r#\"") {
        let after = &rest[i + 3..];
        let j = after.find("\"#").expect("unterminated raw string literal");
        blocks.push(&after[..j]);
        rest = &after[j + 2..];
    }
    assert!(blocks.len() >= 2);
    assert!(blocks[0].contains("inkling2_gemm_hilo_f32_r1(") && blocks[0].contains("gfx12"));
    assert!(blocks[1].contains("inkling2_gemm_hilo_f32_r1_gfx11(") && blocks[1].contains("gfx11"));
    (blocks[0].to_string(), blocks[1].to_string())
}

/// Floor kernels (hipcc): an empty kernel and a streaming read of `n4` float4 with four independent loads
/// per thread (grid `ceil(n4 / 1024)`, block 256), a data-dependent never-taken store keeps the loads live.
const FLOOR_SRC: &str = r#"
#include <hip/hip_runtime.h>
extern "C" __global__ void hl_empty() {}
extern "C" __global__ void hl_rd(const float4* __restrict__ a, long n4, float* sink)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long T = (long)gridDim.x * blockDim.x;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const long i = t + k * T;
        if (i < n4) {
            const float4 v = a[i];
            s += v.x + v.y + v.z + v.w;
        }
    }
    if (s == 1.2345678e-33f) sink[0] = s;
}
"#;

fn compile_hipcc(env: &Env, stem: &str, src: &str) -> Vec<u8> {
    let stem = format!("{stem}.{}.{}", env.arch.name(), std::process::id());
    let hip = env.workdir.join(format!("{stem}.hip"));
    let co = env.workdir.join(format!("{stem}.co"));
    std::fs::write(&hip, src).expect("write hip");
    let hipcc = std::env::var("HILO_HIPCC").unwrap_or_else(|_| "hipcc".into());
    let out = Command::new(&hipcc)
        .args([
            "--genco",
            &format!("--offload-arch={}", env.arch.name()),
            "-O3",
            "--no-offload-compress",
            "-fuse-cuid=none",
            "-mcode-object-version=6",
        ])
        .arg("-o")
        .arg(&co)
        .arg(&hip)
        .output()
        .expect("run hipcc");
    assert!(
        out.status.success(),
        "hipcc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read(&co).expect("read co")
}

fn hipcc_hilo_co(env: &Env) -> &'static Vec<u8> {
    static CO: OnceLock<Vec<u8>> = OnceLock::new();
    CO.get_or_init(|| {
        let (g12, g11) = hip_sources();
        compile_hipcc(
            env,
            "inkling2_hilo_ref",
            if env.gfx12() { &g12 } else { &g11 },
        )
    })
}

fn sym_down(env: &Env) -> &'static str {
    if env.gfx12() {
        "inkling2_gemm_hilo_f32_r1"
    } else {
        "inkling2_gemm_hilo_f32_r1_gfx11"
    }
}
fn sym_down_h(env: &Env) -> &'static str {
    if env.gfx12() {
        "inkling2_gemm_hilo_h16_r1"
    } else {
        "inkling2_gemm_hilo_h16_r1_gfx11"
    }
}
fn sym_blend(env: &Env) -> &'static str {
    if env.gfx12() {
        "inkling2_control_up_blend_hilo"
    } else {
        "inkling2_control_up_blend_hilo_gfx11"
    }
}

/// `split_k` / `red_bytes` of `rdna-compute/src/inkling2_hilo.rs`.
fn split_k(k: usize) -> usize {
    (k / 256).clamp(1, 8)
}
fn red_bytes(ks: usize, accs: usize) -> u32 {
    ((ks - 1) * accs * 32 * 4) as u32
}

// ───────────────────────── One set of the controller chain ─────────────────────────

/// Weights (cold, distinct per set) and the small hot activations of one controller visit with `p` problems.
struct Set {
    /// `[W_z (down) | G_z | F_z]` for all problems, each region 4 KiB aligned.
    arena: DeviceBuffer,
    /// `x_z [4608] | g_z [64] | cur_z [2304] | msg_z [2304] | out_z [2304]` per problem (4 KiB aligned each).
    act: DeviceBuffer,
    p: usize,
    /// Down-projection shape (`dm` rows, `dk` deep).
    dm: usize,
    dk: usize,
    w_off: Vec<usize>,
    g_off: Vec<usize>,
    f_off: Vec<usize>,
    x_off: Vec<usize>,
    y_off: Vec<usize>,
    cur_off: Vec<usize>,
    msg_off: Vec<usize>,
    out_off: Vec<usize>,
    /// Bytes of the down region and of the blend (gain + forget) region of `arena`.
    down_bytes: usize,
    blend_bytes: usize,
    down_blob: Vec<u8>,
    blend_blob: Vec<u8>,
    pm_down_blob: Vec<u8>,
    pm_blend_blob: Vec<u8>,
}

fn al(n: usize) -> usize {
    (n + 4095) & !4095
}

fn ptr_at(b: &DeviceBuffer, off: usize) -> *const c_void {
    (b.as_ptr() as usize + off) as *const c_void
}

/// The kernarg image of `inkling2_gemm_hilo_f32_r1`: three `HlPtrs` and `M, K, N`, as the host launcher.
fn down_blob(
    w: &[*const c_void],
    x: &[*const c_void],
    y: &[*const c_void],
    m: i32,
    k: i32,
    n: i32,
) -> Vec<u8> {
    let mut b = KernargBlob::new();
    for set in [w, x, y] {
        for z in 0..MAXP {
            b.push_ptr(set.get(z).copied().unwrap_or(std::ptr::null()));
        }
    }
    b.push_i32(m);
    b.push_i32(k);
    b.push_i32(n);
    b.as_bytes().to_vec()
}

/// The kernarg image of `inkling2_control_up_blend_hilo`: six `HlPtrs` and `M, K, N`.
fn blend_blob(sets: [&[*const c_void]; 6], m: i32, k: i32, n: i32) -> Vec<u8> {
    let mut b = KernargBlob::new();
    for set in sets {
        for z in 0..MAXP {
            b.push_ptr(set.get(z).copied().unwrap_or(std::ptr::null()));
        }
    }
    b.push_i32(m);
    b.push_i32(k);
    b.push_i32(n);
    b.as_bytes().to_vec()
}

fn make_set(card: &Card, p: usize, rng: &mut Rng, fill: bool) -> Set {
    let wb = DOWN_M * DOWN_K * 2;
    let gb = UP_M * UP_K * 2;
    let mut w_off = vec![];
    let mut g_off = vec![];
    let mut f_off = vec![];
    let mut o = 0usize;
    for _ in 0..p {
        w_off.push(o);
        o += al(wb);
    }
    let down_bytes = o;
    for _ in 0..p {
        g_off.push(o);
        o += al(gb);
        f_off.push(o);
        o += al(gb);
    }
    let blend_bytes = o - down_bytes;
    let arena = card.alloc(o);
    let mut x_off = vec![];
    let mut y_off = vec![];
    let mut cur_off = vec![];
    let mut msg_off = vec![];
    let mut out_off = vec![];
    let mut a = 0usize;
    for _ in 0..p {
        x_off.push(a);
        a += al(DOWN_K * 4);
        y_off.push(a);
        a += al(DOWN_M * 4);
        cur_off.push(a);
        a += al(UP_M * 4);
        msg_off.push(a);
        a += al(UP_M * 4);
        out_off.push(a);
        a += al(UP_M * 4);
    }
    let act = card.alloc(a);
    if fill {
        // Weights ~ U(-s, s) with the controllers' magnitude (down: 1/sqrt(4608), up: 1/sqrt(64)), stored as F16.
        let mut buf = vec![0u8; o];
        for z in 0..p {
            let sd = 1.0 / (DOWN_K as f32).sqrt();
            let su = 1.0 / (UP_K as f32).sqrt();
            let v: Vec<f32> = (0..DOWN_M * DOWN_K).map(|_| rng.sym() * sd).collect();
            buf[w_off[z]..w_off[z] + wb].copy_from_slice(&f16s_to_bytes(&pack16(&v)));
            for off in [g_off[z], f_off[z]] {
                let v: Vec<f32> = (0..UP_M * UP_K).map(|_| rng.sym() * su).collect();
                buf[off..off + gb].copy_from_slice(&f16s_to_bytes(&pack16(&v)));
            }
        }
        card.rt.memcpy_htod(&arena, &buf).expect("arena upload");
        let mut abuf = vec![0u8; a];
        for z in 0..p {
            let v: Vec<f32> = (0..DOWN_K).map(|_| rng.sym() * 3.0).collect();
            abuf[x_off[z]..x_off[z] + DOWN_K * 4].copy_from_slice(&f32s_to_bytes(&v));
            for off in [cur_off[z], msg_off[z]] {
                let v: Vec<f32> = (0..UP_M).map(|_| rng.sym() * 2.0).collect();
                abuf[off..off + UP_M * 4].copy_from_slice(&f32s_to_bytes(&v));
            }
        }
        card.rt.memcpy_htod(&act, &abuf).expect("act upload");
    } else {
        card.rt.memset(&arena, 0, o).expect("memset");
        card.rt.memset(&act, 0, a).expect("memset");
    }
    let pa = |off: &Vec<usize>| -> Vec<*const c_void> {
        off.iter().map(|&x| ptr_at(&arena, x)).collect()
    };
    let pc =
        |off: &Vec<usize>| -> Vec<*const c_void> { off.iter().map(|&x| ptr_at(&act, x)).collect() };
    let (pw, pg, pf) = (pa(&w_off), pa(&g_off), pa(&f_off));
    let (px, py, pcur, pmsg, pout) = (
        pc(&x_off),
        pc(&y_off),
        pc(&cur_off),
        pc(&msg_off),
        pc(&out_off),
    );
    let down = down_blob(&pw, &px, &py, DOWN_M as i32, DOWN_K as i32, 1);
    let blend = blend_blob(
        [&pg, &pf, &py, &pcur, &pmsg, &pout],
        UP_M as i32,
        UP_K as i32,
        1,
    );
    let pm_down = pm_down_blob(&pw, &px, &py, DOWN_M as i32, DOWN_K as i32);
    let pm_blend = pm_blend_blob(
        [&pg, &pf, &py, &pcur, &pmsg, &pout],
        UP_M as i32,
        UP_K as i32,
    );
    Set {
        arena,
        act,
        p,
        dm: DOWN_M,
        dk: DOWN_K,
        w_off,
        g_off,
        f_off,
        x_off,
        y_off,
        cur_off,
        msg_off,
        out_off,
        down_bytes,
        blend_bytes,
        down_blob: down,
        blend_blob: blend,
        pm_down_blob: pm_down,
        pm_blend_blob: pm_blend,
    }
}

/// A single down-projection problem `y[m] = W[m, k] x[k]` (the attention sinks `[24, 2304]` and the dynamic conv taps
/// `[32, 2304]`): `arena = W`, `act = x | y`. Priced as its own cell, never as part of the controller chain.
fn make_proj_set(card: &Card, m: usize, k: usize, rng: &mut Rng, fill: bool) -> Set {
    let wb = m * k * 4;
    let arena = card.alloc(al(wb));
    let act = card.alloc(al(k * 4) + al(m * 4));
    if fill {
        let sd = 1.0 / (k as f32).sqrt();
        let v: Vec<f32> = (0..m * k).map(|_| rng.sym() * sd).collect();
        card.rt
            .memcpy_htod(&arena, &f32s_to_bytes(&v))
            .expect("upload");
        let mut abuf = vec![0u8; al(k * 4) + al(m * 4)];
        let xv: Vec<f32> = (0..k).map(|_| rng.sym() * 3.0).collect();
        abuf[..k * 4].copy_from_slice(&f32s_to_bytes(&xv));
        card.rt.memcpy_htod(&act, &abuf).expect("upload");
    } else {
        card.rt.memset(&arena, 0, al(wb)).expect("memset");
        card.rt
            .memset(&act, 0, al(k * 4) + al(m * 4))
            .expect("memset");
    }
    let (pw, px, py) = (ptr_at(&arena, 0), ptr_at(&act, 0), ptr_at(&act, al(k * 4)));
    let down = down_blob(&[pw], &[px], &[py], m as i32, k as i32, 1);
    Set {
        arena,
        act,
        p: 1,
        dm: m,
        dk: k,
        w_off: vec![0],
        g_off: vec![],
        f_off: vec![],
        x_off: vec![0],
        y_off: vec![al(k * 4)],
        cur_off: vec![],
        msg_off: vec![],
        out_off: vec![],
        down_bytes: al(wb),
        blend_bytes: 0,
        down_blob: down,
        blend_blob: vec![],
        pm_down_blob: vec![],
        pm_blend_blob: vec![],
    }
}

fn check_proj(card: &Card, s: &Set) {
    let arena = card.read(&s.arena, s.arena.size());
    let act = card.read(&s.act, s.act.size());
    let w = bytes_to_f32s(&arena[..s.dm * s.dk * 4]);
    let x = bytes_to_f32s(&act[..s.dk * 4]);
    let y = bytes_to_f32s(&act[s.y_off[0]..s.y_off[0] + s.dm * 4]);
    for j in 0..s.dm {
        let g: f64 = (0..s.dk)
            .map(|i| w[j * s.dk + i] as f64 * x[i] as f64)
            .sum();
        assert!(
            (g - y[j] as f64).abs() <= 2e-5 * (1.0 + g.abs()),
            "proj {}x{} row {j}: ref {g} got {}",
            s.dm,
            s.dk,
            y[j]
        );
    }
}

// ───────────────────────── Launch plans, graph + eager timing ─────────────────────────

#[derive(Clone, Copy)]
enum Step {
    /// The controller down: `inkling2_gemm_hilo_h16_r1` over the compact F16 backing.
    Down,
    /// The F32-weight projection `inkling2_gemm_hilo_f32_r1` (sinks, dynamic conv taps).
    Down32,
    Blend,
    /// The PM twins of `Down` (`down_h`) / `Blend` (gfx11 only).
    PmDown,
    PmBlend,
    /// Streaming read of `arena[off .. off + len)` of the set.
    Read {
        off: usize,
        len: usize,
    },
    Empty,
}

struct Kernels {
    down: Function,
    down32: Function,
    blend: Function,
    empty: Function,
    rd: Function,
    pm_down: Option<Function>,
    pm_blend: Option<Function>,
    sink: DeviceBuffer,
}

fn launch_step(card: &Card, k: &Kernels, s: &mut Set, step: Step, st: &Stream) {
    // SAFETY: every blob is the kernel's kernarg image over this set's live allocations.
    unsafe {
        match step {
            Step::Down | Step::Down32 => card.rt.launch_kernel_blob(
                if matches!(step, Step::Down32) {
                    &k.down32
                } else {
                    &k.down
                },
                [s.dm.div_ceil(16) as u32, 1, s.p as u32],
                [32, split_k(s.dk) as u32, 1],
                red_bytes(split_k(s.dk), 8),
                Some(st),
                &mut s.down_blob,
            ),
            Step::Blend => card.rt.launch_kernel_blob(
                &k.blend,
                [UP_M.div_ceil(16) as u32, 1, s.p as u32],
                [32, split_k(UP_K) as u32, 1],
                red_bytes(split_k(UP_K), 16),
                Some(st),
                &mut s.blend_blob,
            ),
            Step::PmDown => card.rt.launch_kernel_blob(
                k.pm_down.as_ref().expect("PM down not loaded"),
                pm::down_grid(s.dm, s.dk, s.p).expect("PM down launch out of domain"),
                [pm::DOWN_BLOCK, 1, 1],
                0,
                Some(st),
                &mut s.pm_down_blob,
            ),
            Step::PmBlend => card.rt.launch_kernel_blob(
                k.pm_blend.as_ref().expect("PM blend not loaded"),
                pm::blend_grid(UP_M, UP_K, s.p).expect("PM blend launch out of domain"),
                [pm::BLEND_BLOCK, 1, 1],
                0,
                Some(st),
                &mut s.pm_blend_blob,
            ),
            Step::Empty => {
                card.rt
                    .launch_kernel_blob(&k.empty, [1, 1, 1], [32, 1, 1], 0, Some(st), &mut [])
            }
            Step::Read { off, len } => {
                let n4 = len / 16;
                let mut b = KernargBlob::new();
                b.push_ptr(ptr_at(&s.arena, off));
                b.push_u64(n4 as u64);
                b.push_ptr(k.sink.as_ptr() as *const c_void);
                let mut v = b.as_bytes().to_vec();
                card.rt.launch_kernel_blob(
                    &k.rd,
                    [n4.div_ceil(1024) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    Some(st),
                    &mut v,
                )
            }
        }
        .expect("launch");
    }
}

/// Per-chain microseconds of `steps` over every set, as graph replays and as eager launches.
fn time_cell(
    card: &Card,
    k: &Kernels,
    sets: &mut [Set],
    steps: &[Step],
    reps: usize,
    st: &Stream,
    times: usize,
) -> (Vec<f64>, Vec<f64>) {
    let start = card.rt.event_create().expect("event");
    let stop = card.rt.event_create().expect("event");
    let n = sets.len() * times;
    // Graph.
    card.sync();
    card.rt.stream_begin_capture(st, 0).expect("begin capture");
    for i in 0..n {
        let len = sets.len();
        for &step in steps {
            launch_step(card, k, &mut sets[i % len], step, st);
        }
    }
    let g = card.rt.stream_end_capture(st).expect("end capture");
    let exec = card.rt.graph_instantiate(&g).expect("instantiate");
    let mut gv = vec![];
    for r in 0..reps + 3 {
        card.rt.event_record(&start, Some(st)).unwrap();
        card.rt.graph_launch(&exec, st).unwrap();
        card.rt.event_record(&stop, Some(st)).unwrap();
        card.rt.event_synchronize(&stop).unwrap();
        if r >= 3 {
            gv.push(card.rt.event_elapsed_ms(&start, &stop).unwrap() as f64 * 1000.0 / n as f64);
        }
    }
    card.rt.graph_exec_destroy(exec).unwrap();
    card.rt.graph_destroy(g).unwrap();
    // Eager.
    let mut ev = vec![];
    for r in 0..reps + 3 {
        card.rt.event_record(&start, Some(st)).unwrap();
        for i in 0..n {
            let len = sets.len();
            for &step in steps {
                launch_step(card, k, &mut sets[i % len], step, st);
            }
        }
        card.rt.event_record(&stop, Some(st)).unwrap();
        card.rt.event_synchronize(&stop).unwrap();
        if r >= 3 {
            ev.push(card.rt.event_elapsed_ms(&start, &stop).unwrap() as f64 * 1000.0 / n as f64);
        }
    }
    (gv, ev)
}

// ───────────────────────── CPU reference of the chain (sanity of the harness) ─────────────────────────

fn tanh_f64(x: f64) -> f64 {
    x.tanh()
}

fn check_chain(card: &Card, s: &Set) {
    let arena = card.read(&s.arena, s.arena.size());
    let act = card.read(&s.act, s.act.size());
    for z in 0..s.p {
        let w = bytes_f16_to_f32s(&arena[s.w_off[z]..s.w_off[z] + DOWN_M * DOWN_K * 2]);
        let x = bytes_to_f32s(&act[s.x_off[z]..s.x_off[z] + DOWN_K * 4]);
        let gw = bytes_f16_to_f32s(&arena[s.g_off[z]..s.g_off[z] + UP_M * UP_K * 2]);
        let fw = bytes_f16_to_f32s(&arena[s.f_off[z]..s.f_off[z] + UP_M * UP_K * 2]);
        let cur = bytes_to_f32s(&act[s.cur_off[z]..s.cur_off[z] + UP_M * 4]);
        let msg = bytes_to_f32s(&act[s.msg_off[z]..s.msg_off[z] + UP_M * 4]);
        let out = bytes_to_f32s(&act[s.out_off[z]..s.out_off[z] + UP_M * 4]);
        let y = bytes_to_f32s(&act[s.y_off[z]..s.y_off[z] + DOWN_M * 4]);
        let mut g = vec![0f64; DOWN_M];
        for j in 0..DOWN_M {
            g[j] = (0..DOWN_K)
                .map(|i| w[j * DOWN_K + i] as f64 * x[i] as f64)
                .sum();
            assert!(
                (g[j] - y[j] as f64).abs() <= 2e-5 * (1.0 + g[j].abs()),
                "down problem {z} row {j}: ref {} got {}",
                g[j],
                y[j]
            );
        }
        let mut worst = 0f64;
        for m in 0..UP_M {
            let a: f64 = (0..UP_K)
                .map(|i| gw[m * UP_K + i] as f64 * y[i] as f64)
                .sum();
            let f: f64 = (0..UP_K)
                .map(|i| fw[m * UP_K + i] as f64 * y[i] as f64)
                .sum();
            let r = cur[m] as f64 - tanh_f64(f) * cur[m] as f64 + tanh_f64(a) * msg[m] as f64;
            worst = worst.max((r - out[m] as f64).abs());
        }
        assert!(worst < 2e-5, "blend problem {z}: worst abs error {worst}");
    }
}

// ───────────────────────── Price test ─────────────────────────

fn open_card() -> Card {
    Card {
        rt: HipRuntime::load().expect("HipRuntime::load"),
    }
}

/// The hipcc objects the PM twins are measured against: the F16-weight controller down, the blend over F16 gain /
/// forget, and the F32-weight projection (sinks, dynamic taps, the F32 twin's reference).
struct Incumbent {
    down_h16: Function,
    blend: Function,
    down_f32: Function,
}

fn load_incumbent(card: &Card, env: &Env) -> Incumbent {
    let co = hipcc_hilo_co(env);
    let mut f = card
        .load(co, &[sym_down_h(env), sym_blend(env), sym_down(env)])
        .into_iter();
    Incumbent {
        down_h16: f.next().unwrap(),
        blend: f.next().unwrap(),
        down_f32: f.next().unwrap(),
    }
}

fn load_floor(card: &Card, env: &Env) -> (Function, Function) {
    let co = compile_hipcc(env, "inkling2_hilo_floor", FLOOR_SRC);
    let mut f = card.load(&co, &["hl_empty", "hl_rd"]).into_iter();
    (f.next().unwrap(), f.next().unwrap())
}

fn stat(v: &[f64]) -> Value {
    json!({"median": median(v), "min": minimum(v), "samples": v})
}

#[test]
#[ignore = "needs a gfx1201 / gfx1100 / gfx1151 card"]
fn price() {
    let env = Env::read();
    let card = open_card();
    let inc = load_incumbent(&card, &env);
    let (empty, rd) = load_floor(&card, &env);
    let sink = card.alloc(256);
    let ks_down = split_k(DOWN_K) as u32;
    let k = Kernels {
        down: inc.down_h16,
        down32: inc.down_f32,
        blend: inc.blend,
        empty,
        rd,
        pm_down: None,
        pm_blend: None,
        sink,
    };
    let st = card.rt.stream_create().expect("stream");
    let mut rng = Rng::new(0x41C1_0000_B10D);
    let mut report = json!({
        "arch": env.arch.name(),
        "sets": env.sets,
        "reps": env.reps,
        "hipcc_co_sha256": format!("{:x}", Sha256::digest(hipcc_hilo_co(&env))),
        "down_symbol": sym_down_h(&env),
        "down32_symbol": sym_down(&env),
        "blend_symbol": sym_blend(&env),
        "down_grid_block_lds": [[DOWN_M.div_ceil(16), 1], [32, ks_down], red_bytes(ks_down as usize, 8)],
        "cells": {},
    });
    for p in [3usize, 1] {
        // Warm-up + harness validation (one filled set), then the timing sets.
        let mut sets: Vec<Set> = (0..env.sets)
            .map(|i| make_set(&card, p, &mut rng, i == 0))
            .collect();
        {
            let (a, _) = sets.split_at_mut(1);
            launch_step(&card, &k, &mut a[0], Step::Down, &st);
            launch_step(&card, &k, &mut a[0], Step::Blend, &st);
            card.sync();
            check_chain(&card, &a[0]);
        }
        let (down_b, blend_b) = (sets[0].down_bytes, sets[0].blend_bytes);
        let cells: Vec<(&str, Vec<Step>)> = vec![
            ("chain", vec![Step::Down, Step::Blend]),
            ("down_only", vec![Step::Down]),
            ("blend_only", vec![Step::Blend]),
            (
                "floor_1dispatch",
                vec![Step::Read {
                    off: 0,
                    len: down_b + blend_b,
                }],
            ),
            (
                "floor_2dispatch",
                vec![
                    Step::Read {
                        off: 0,
                        len: down_b,
                    },
                    Step::Read {
                        off: down_b,
                        len: blend_b,
                    },
                ],
            ),
            (
                "floor_down_read",
                vec![Step::Read {
                    off: 0,
                    len: down_b,
                }],
            ),
            (
                "floor_blend_read",
                vec![Step::Read {
                    off: down_b,
                    len: blend_b,
                }],
            ),
            ("empty_2dispatch", vec![Step::Empty, Step::Empty]),
            ("empty_1dispatch", vec![Step::Empty]),
        ];
        let mut cj = serde_json::Map::new();
        for (name, steps) in &cells {
            let (g, e) = time_cell(&card, &k, &mut sets, steps, env.reps, &st, 1);
            println!(
                "PRICE arch {} P={p} cell {name}: graph median {:.2} us (min {:.2}), eager median {:.2} us (min {:.2})",
                env.arch.name(),
                median(&g),
                minimum(&g),
                median(&e),
                minimum(&e)
            );
            cj.insert(
                name.to_string(),
                json!({"graph_us": stat(&g), "eager_us": stat(&e)}),
            );
        }
        // Hot (one set replayed: every byte L2/MALL resident after the first chain) for the cold-vs-hot contrast.
        let mut one = vec![make_set(&card, p, &mut rng, false)];
        let mut hot = serde_json::Map::new();
        for (name, steps) in cells.iter().take(3) {
            let (g, _) = time_cell(&card, &k, &mut one, steps, env.reps, &st, 48);
            hot.insert(name.to_string(), json!({"graph_us_single_set": stat(&g)}));
        }
        cj.insert("hot_single_set".into(), Value::Object(hot));
        report["cells"][format!("P{p}")] = Value::Object(cj);
        report["cells"][format!("P{p}")]["bytes"] = json!({
            "down_weights": down_b,
            "blend_weights": blend_b,
            "total_weights": down_b + blend_b,
            "act_per_chain": p * (DOWN_K + DOWN_M + 3 * UP_M) * 4,
        });
    }
    // Sink / dynamic-tap projections: one down-kernel launch each, separate cells (never part of the chain).
    for (name, m) in [("sink_24x2304", 24usize), ("taps_32x2304", 32usize)] {
        let k_dim = 2304usize;
        let mut sets: Vec<Set> = (0..env.sets)
            .map(|i| make_proj_set(&card, m, k_dim, &mut rng, i == 0))
            .collect();
        launch_step(&card, &k, &mut sets[0], Step::Down32, &st);
        card.sync();
        check_proj(&card, &sets[0]);
        let db = sets[0].down_bytes;
        let mut cj = serde_json::Map::new();
        for (cell, steps) in [
            ("down_only", vec![Step::Down32]),
            ("floor_1dispatch", vec![Step::Read { off: 0, len: db }]),
            ("empty_1dispatch", vec![Step::Empty]),
        ] {
            let (g, e) = time_cell(&card, &k, &mut sets, &steps, env.reps, &st, 1);
            println!(
                "PRICE arch {} cell {name}/{cell}: graph median {:.2} us (min {:.2}), eager median {:.2} us",
                env.arch.name(),
                median(&g),
                minimum(&g),
                median(&e)
            );
            cj.insert(
                cell.to_string(),
                json!({"graph_us": stat(&g), "eager_us": stat(&e)}),
            );
        }
        cj.insert("bytes".into(), json!({"weights": db}));
        report["cells"][name] = Value::Object(cj);
    }
    let text = serde_json::to_string_pretty(&report).unwrap();
    println!("PRICE_JSON {}", text.replace('\n', " "));
    if let Some(o) = &env.out {
        std::fs::write(o, &text).expect("write HILO_OUT");
    }
}

// ───────────────────────── PM twins: load, guarded buffers, data kinds ─────────────────────────

struct PmFns {
    /// The F32-weight `down` twin (dynamic conv taps).
    down: Function,
    /// The F16-weight `down_h` twin (controller down).
    down_h: Function,
    blend: Function,
    down_sha: String,
    down_h_sha: String,
    blend_sha: String,
    down_src: String,
    down_h_src: String,
    blend_src: String,
}

fn pm_image(var: &str, e: Result<Emitted, String>, arch: Arch) -> (Vec<u8>, String) {
    if let Ok(path) = std::env::var(var) {
        (
            std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}")),
            path,
        )
    } else {
        let e = e.unwrap_or_else(|e| panic!("emit: {e}"));
        (
            native::assemble(&e.s_text, arch).unwrap_or_else(|e| panic!("assemble: {e}")),
            "in-process native::assemble".into(),
        )
    }
}

fn load_pm(card: &Card, env: &Env) -> PmFns {
    let (di, ds) = pm_image("HILO_PM_DOWN_CO", pm::emit_down(env.arch), env.arch);
    let (hi, hs) = pm_image("HILO_PM_DOWN_H_CO", pm::emit_down_h(env.arch), env.arch);
    let (bi, bs) = pm_image("HILO_PM_BLEND_CO", pm::emit_blend(env.arch), env.arch);
    let down = card
        .load(&di, &[pm::symbol_down(env.arch).as_str()])
        .pop()
        .unwrap();
    let down_h = card
        .load(&hi, &[pm::symbol_down_h(env.arch).as_str()])
        .pop()
        .unwrap();
    let blend = card
        .load(&bi, &[pm::symbol_blend(env.arch).as_str()])
        .pop()
        .unwrap();
    PmFns {
        down,
        down_h,
        blend,
        down_sha: format!("{:x}", Sha256::digest(&di)),
        down_h_sha: format!("{:x}", Sha256::digest(&hi)),
        blend_sha: format!("{:x}", Sha256::digest(&bi)),
        down_src: ds,
        down_h_src: hs,
        blend_src: bs,
    }
}

/// Kernarg image of the PM `down` twin: `W[4]` @0, `X[4]` @32, `Y[4]` @64, `M` @96, `K` @100.
fn pm_down_blob(
    w: &[*const c_void],
    x: &[*const c_void],
    y: &[*const c_void],
    m: i32,
    k: i32,
) -> Vec<u8> {
    let mut b = KernargBlob::new();
    for set in [w, x, y] {
        for z in 0..MAXP {
            b.push_ptr(set.get(z).copied().unwrap_or(std::ptr::null()));
        }
    }
    b.push_i32(m);
    b.push_i32(k);
    let v = b.as_bytes().to_vec();
    assert_eq!(v.len(), pm::DOWN_KERNARG_BYTES as usize);
    v
}

/// Kernarg image of the PM `blend` twin: gain, forget, g, cur, msg, out (4 pointers each), `M` @192, `K` @196.
fn pm_blend_blob(sets: [&[*const c_void]; 6], m: i32, k: i32) -> Vec<u8> {
    let mut b = KernargBlob::new();
    for set in sets {
        for z in 0..MAXP {
            b.push_ptr(set.get(z).copied().unwrap_or(std::ptr::null()));
        }
    }
    b.push_i32(m);
    b.push_i32(k);
    let v = b.as_bytes().to_vec();
    assert_eq!(v.len(), pm::BLEND_KERNARG_BYTES as usize);
    v
}

const GUARD: usize = 256;
const POISON_WORD: u32 = 0xA5A5_A5A5;
/// Input guard words: a NaN pattern, so a kernel that consumed an out-of-extent input would diverge.
const IN_GUARD_WORD: u32 = 0xFFC0_0001;

/// A device buffer of `n` data bytes between two 256-byte guards.
struct GBuf {
    dev: DeviceBuffer,
    n: usize,
}
impl GBuf {
    fn ptr(&self) -> *const c_void {
        (self.dev.as_ptr() as usize + GUARD) as *const c_void
    }
}

fn guard_bytes(word: u32) -> Vec<u8> {
    (0..GUARD / 4).flat_map(|_| word.to_le_bytes()).collect()
}

fn gbuf_in(card: &Card, data: &[f32]) -> GBuf {
    let mut h = guard_bytes(IN_GUARD_WORD);
    h.extend(f32s_to_bytes(data));
    h.extend(guard_bytes(IN_GUARD_WORD));
    GBuf {
        dev: card.upload(&h),
        n: data.len() * 4,
    }
}

/// Input buffer of F16 weights between two guard blocks (the guard words are a NaN pattern in F32 and, read as
/// halves, `0xFFC0` / `0x0001`: a NaN and a subnormal, so a kernel that consumed an out-of-extent weight diverges).
fn gbuf_in16(card: &Card, data: &[u16]) -> GBuf {
    let mut h = guard_bytes(IN_GUARD_WORD);
    h.extend(f16s_to_bytes(data));
    h.extend(guard_bytes(IN_GUARD_WORD));
    GBuf {
        dev: card.upload(&h),
        n: data.len() * 2,
    }
}

fn gbuf_out(card: &Card, floats: usize) -> GBuf {
    let g = GBuf {
        dev: card.alloc(floats * 4 + 2 * GUARD),
        n: floats * 4,
    };
    poison(card, &g);
    g
}

fn poison(card: &Card, g: &GBuf) {
    let h = guard_bytes(POISON_WORD);
    let mut full = h.clone();
    full.extend((0..g.n / 4).flat_map(|_| POISON_WORD.to_le_bytes()));
    full.extend(h);
    card.rt.memcpy_htod(&g.dev, &full).expect("poison");
}

fn read_all(card: &Card, g: &GBuf) -> Vec<u8> {
    card.read(&g.dev, g.n + 2 * GUARD)
}

/// Data kinds of the oracle: every kind is an adversary of some step of the split / WMMA / tanh DAG.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Normal,
    Wide,
    F16Edge,
    Ties,
    Tiny,
    Specials,
    Sparse,
    Ints,
}
const KINDS: [Kind; 8] = [
    Kind::Normal,
    Kind::Wide,
    Kind::F16Edge,
    Kind::Ties,
    Kind::Tiny,
    Kind::Specials,
    Kind::Sparse,
    Kind::Ints,
];

fn pow2(e: i32) -> f32 {
    f32::from_bits(((e + 127).clamp(1, 254) as u32) << 23)
}

fn gen(kind: Kind, n: usize, rng: &mut Rng, scale_exp: i32) -> Vec<f32> {
    let sign = |rng: &mut Rng| if rng.below(2) == 0 { 1.0f32 } else { -1.0 };
    (0..n)
        .map(|_| match kind {
            Kind::Normal => rng.sym() * pow2(scale_exp),
            Kind::Wide => sign(rng) * (1.0 + rng.unit()) * pow2(rng.below(81) as i32 - 40),
            Kind::F16Edge => {
                const T: [f32; 9] = [
                    6.103515625e-05,
                    5.960464477539063e-08,
                    65504.0,
                    65519.0,
                    65520.0,
                    1.0e-8,
                    3.0e-8,
                    2.9802322387695312e-08,
                    3.0517578125e-05,
                ];
                let base = T[rng.below(T.len() as u64) as usize];
                let k = rng.below(5) as i32 - 2;
                sign(rng)
                    * f32::from_bits((base.to_bits() as i64 + k as i64).max(1) as u32)
                    * if rng.below(4) == 0 {
                        1.0 + rng.unit() * 0.01
                    } else {
                        1.0
                    }
            }
            Kind::Ties => {
                let e = rng.below(30) as u32 + 113; // f16 normal range
                let frac = (rng.below(1024) as u32) << 13;
                let low = match rng.below(3) {
                    0 => 0x1000u32,
                    1 => 0x0fff,
                    _ => 0x1001,
                };
                f32::from_bits(((rng.below(2) as u32) << 31) | (e << 23) | frac | low)
            }
            Kind::Tiny => f32::from_bits(
                ((rng.below(2) as u32) << 31)
                    | ((rng.below(40) as u32) << 23)
                    | (rng.next_u64() as u32 & 0x7f_ffff),
            ),
            Kind::Specials => {
                if rng.below(100) < 15 {
                    const S: [u32; 12] = [
                        0x0000_0000,
                        0x8000_0000,
                        0x7f80_0000,
                        0xff80_0000,
                        0x7fc0_0000,
                        0xffc0_0001,
                        0x7f80_0001,
                        0x7f7f_ffff,
                        0xff7f_ffff,
                        0x0080_0000,
                        0x0000_0001,
                        0x477f_e000,
                    ];
                    f32::from_bits(S[rng.below(S.len() as u64) as usize])
                } else {
                    rng.sym() * pow2(scale_exp)
                }
            }
            Kind::Sparse => {
                if rng.below(100) < 95 {
                    0.0
                } else {
                    rng.sym() * pow2(scale_exp)
                }
            }
            Kind::Ints => (rng.below(17) as i32 - 8) as f32,
        })
        .collect()
}

// ───────────────────────── F16 weights ─────────────────────────

/// f32 -> f16 bits, round to nearest even, of a value that must be a finite half: overflow (`>= 65520`), `+-inf` map to
/// `+-65504` (`0x7bff`) and NaN to `+0`, so every packed weight is finite (the controllers' loaded weights all are).
fn f32_to_f16_finite(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let abs = b & 0x7fff_ffff;
    if abs > 0x7f80_0000 {
        return 0;
    }
    if abs >= 0x477f_e000 {
        return sign | 0x7bff;
    }
    if abs <= 0x3300_0000 {
        return sign; // <= 2^-25 rounds to zero (the tie goes to the even zero)
    }
    let e = (abs >> 23) as i32;
    if e < 113 {
        // f16 subnormal: units of 2^-24
        let m = (abs & 0x7f_ffff) | 0x80_0000;
        let s = (126 - e) as u32;
        let (q, rem, half) = (m >> s, m & ((1 << s) - 1), 1u32 << (s - 1));
        let r = if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        };
        return sign | r as u16;
    }
    let mant = abs & 0x7f_ffff;
    let mut h = (((e - 112) as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Exact widening of a finite half.
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        let v = m as f32 * f32::from_bits(103 << 23); // m * 2^-24
        if s != 0 {
            -v
        } else {
            v
        }
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

fn pack16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16_finite(x)).collect()
}

/// The finite-half values of `v`, as exactly representable F32.
fn round16(v: &[f32]) -> Vec<f32> {
    v.iter()
        .map(|&x| f16_to_f32(f32_to_f16_finite(x)))
        .collect()
}

fn f16s_to_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|h| h.to_le_bytes()).collect()
}

fn bytes_f16_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
        .collect()
}

/// How the weights of an oracle case are generated.
#[derive(Clone, Copy, Debug)]
enum WMix {
    /// The data kind, rounded to finite halves.
    Plain,
    /// The data kind with about one weight in eight replaced by a half class: `+-0`, the smallest / largest
    /// subnormal, the smallest normal, `+-1`, `+-65504`.
    Classes,
    /// Uniform finite half bit patterns (every exponent, all subnormals).
    Bits,
}

fn gen_w(kind: Kind, n: usize, rng: &mut Rng, scale_exp: i32, mix: WMix) -> Vec<f32> {
    const CLASSES: [u16; 12] = [
        0x8000, 0x0000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff,
        0xfbff,
    ];
    let base = gen(kind, n, rng, scale_exp);
    base.iter()
        .map(|&x| match mix {
            WMix::Plain => f16_to_f32(f32_to_f16_finite(x)),
            WMix::Classes => {
                if rng.below(8) == 0 {
                    f16_to_f32(CLASSES[rng.below(CLASSES.len() as u64) as usize])
                } else {
                    f16_to_f32(f32_to_f16_finite(x))
                }
            }
            WMix::Bits => loop {
                let h = rng.next_u64() as u16;
                if (h >> 10) & 0x1f != 0x1f {
                    break f16_to_f32(h);
                }
            },
        })
        .collect()
}

fn pick_mix(rng: &mut Rng) -> WMix {
    match rng.below(3) {
        0 => WMix::Plain,
        1 => WMix::Classes,
        _ => WMix::Bits,
    }
}

/// Harness self-check (no card): the pack / widen pair is exact on every finite half and rounds like the hardware
/// conversion at the edges.
#[test]
fn f16_helpers_are_exact() {
    for h in 0..=u16::MAX {
        if (h >> 10) & 0x1f == 0x1f {
            continue;
        }
        assert_eq!(f32_to_f16_finite(f16_to_f32(h)), h, "half {h:#06x}");
    }
    assert_eq!(f32_to_f16_finite(65519.0), 0x7bff);
    assert_eq!(
        f32_to_f16_finite(65520.0),
        0x7bff,
        "overflow clamps to max finite"
    );
    assert_eq!(f32_to_f16_finite(f32::INFINITY), 0x7bff);
    assert_eq!(f32_to_f16_finite(f32::NEG_INFINITY), 0xfbff);
    assert_eq!(f32_to_f16_finite(f32::NAN), 0);
    assert_eq!(f32_to_f16_finite(-0.0), 0x8000);
    assert_eq!(
        f32_to_f16_finite(2.9802322e-8),
        0x0000,
        "2^-25 ties to even"
    );
    assert_eq!(f32_to_f16_finite(3.0e-8), 0x0001);
    assert_eq!(f32_to_f16_finite(6.1035156e-5), 0x0400);
    assert_eq!(f32_to_f16_finite(1.0 + 1.0 / 2048.0), 0x3c00, "tie to even");
    assert_eq!(
        f32_to_f16_finite(1.0 + 3.0 / 2048.0),
        0x3c02,
        "tie to even (up)"
    );
    assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x3380_0000));
    assert_eq!(f16_to_f32(0x8001).to_bits(), 0xb380_0000);
    assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
}

// ───────────────────────── Oracle bookkeeping ─────────────────────────

#[derive(Default)]
struct Tally {
    cases: u64,
    words: u64,
    mism: u64,
    mism_nan_payload: u64,
    hip_guard_viol: u64,
    pm_guard_viol: u64,
    vacuous: u64,
    nan_words: u64,
    inf_words: u64,
    neg_checks: u64,
    neg_fail: u64,
    first: Vec<String>,
}

fn is_nan_w(w: u32) -> bool {
    (w & 0x7fff_ffff) > 0x7f80_0000
}
fn is_inf_w(w: u32) -> bool {
    (w & 0x7fff_ffff) == 0x7f80_0000
}

/// Compare one output buffer (guards included) of hipcc against PM, word for word.
fn compare(t: &mut Tally, label: &str, hip: &[u8], pmo: &[u8], n: usize) {
    assert_eq!(hip.len(), pmo.len());
    let words = |b: &[u8]| -> Vec<u32> {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let (h, p) = (words(hip), words(pmo));
    let g = GUARD / 4;
    let data = g..g + n / 4;
    let mut written = false;
    for (i, (&a, &b)) in h.iter().zip(&p).enumerate() {
        t.words += 1;
        let in_data = data.contains(&i);
        if !in_data && a != POISON_WORD {
            t.hip_guard_viol += 1;
        }
        if !in_data && b != POISON_WORD {
            t.pm_guard_viol += 1;
            if t.first.len() < 16 {
                t.first
                    .push(format!("{label}: PM wrote guard word {i}: {b:#010x}"));
            }
        }
        if in_data && a != POISON_WORD {
            written = true;
        }
        if in_data {
            if is_nan_w(a) {
                t.nan_words += 1;
            }
            if is_inf_w(a) {
                t.inf_words += 1;
            }
        }
        if a != b {
            if is_nan_w(a) && is_nan_w(b) {
                t.mism_nan_payload += 1;
            } else {
                t.mism += 1;
            }
            if t.first.len() < 16 {
                t.first
                    .push(format!("{label}: word {i} hipcc {a:#010x} pm {b:#010x}"));
            }
        }
    }
    if !written {
        t.vacuous += 1;
    }
}

fn lanes_ok(t: &Tally) -> bool {
    t.mism == 0
        && t.pm_guard_viol == 0
        && t.hip_guard_viol == 0
        && t.vacuous == 0
        && t.neg_fail == 0
}

// ───────────────────────── down: oracle runs ─────────────────────────

struct DownCase {
    id: String,
    m: usize,
    k: usize,
    p: usize,
    w: Vec<Vec<f32>>,
    x: Vec<Vec<f32>>,
}

fn launch_blob(
    card: &Card,
    f: &Function,
    grid: [u32; 3],
    block: [u32; 3],
    lds: u32,
    blob: &mut Vec<u8>,
) {
    // SAFETY: the blob is the kernel's kernarg image over live guarded buffers of the calling case.
    unsafe { card.rt.launch_kernel_blob(f, grid, block, lds, None, blob) }.expect("launch");
}

/// Run the hipcc `r1` kernel and the PM `down` twin on identical inputs; returns the Y buffers of both.
fn run_down(
    card: &Card,
    hip: &Function,
    pmf: &Function,
    c: &DownCase,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let ws: Vec<GBuf> = c.w.iter().map(|d| gbuf_in(card, d)).collect();
    let xs: Vec<GBuf> = c.x.iter().map(|d| gbuf_in(card, d)).collect();
    let yh: Vec<GBuf> = (0..c.p).map(|_| gbuf_out(card, c.m)).collect();
    let yp: Vec<GBuf> = (0..c.p).map(|_| gbuf_out(card, c.m)).collect();
    let pw: Vec<_> = ws.iter().map(|g| g.ptr()).collect();
    let px: Vec<_> = xs.iter().map(|g| g.ptr()).collect();
    let pyh: Vec<_> = yh.iter().map(|g| g.ptr()).collect();
    let pyp: Vec<_> = yp.iter().map(|g| g.ptr()).collect();
    let ks = split_k(c.k) as u32;
    let mut hb = down_blob(&pw, &px, &pyh, c.m as i32, c.k as i32, 1);
    launch_blob(
        card,
        hip,
        [c.m.div_ceil(16) as u32, 1, c.p as u32],
        [32, ks, 1],
        red_bytes(ks as usize, 8),
        &mut hb,
    );
    let mut pb = pm_down_blob(&pw, &px, &pyp, c.m as i32, c.k as i32);
    launch_blob(
        card,
        pmf,
        [c.m.div_ceil(16) as u32, 1, c.p as u32],
        [pm::DOWN_BLOCK, 1, 1],
        0,
        &mut pb,
    );
    card.sync();
    (
        yh.iter().map(|g| read_all(card, g)).collect(),
        yp.iter().map(|g| read_all(card, g)).collect(),
    )
}

struct DownHRun {
    /// hipcc `h16_r1` over the F16 weights.
    hip16: Vec<Vec<u8>>,
    /// hipcc `f32_r1` over the widened (F32) weights.
    hip32: Vec<Vec<u8>>,
    /// The PM `down_h` twin over the F16 weights.
    pm: Vec<Vec<u8>>,
}

/// Run hipcc `h16_r1`, hipcc `f32_r1` fed the widened weights and the PM `down_h` twin on identical inputs; returns
/// the Y buffers of all three. The case weights are finite F16-representable F32 values: packing is exact.
fn run_down_h(
    card: &Card,
    h16: &Function,
    f32k: &Function,
    pmf: &Function,
    c: &DownCase,
) -> DownHRun {
    for d in &c.w {
        assert!(
            d.iter()
                .zip(round16(d))
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{}: weights are not finite F16-representable",
            c.id
        );
    }
    let w16: Vec<GBuf> = c.w.iter().map(|d| gbuf_in16(card, &pack16(d))).collect();
    let w32: Vec<GBuf> = c.w.iter().map(|d| gbuf_in(card, d)).collect();
    let xs: Vec<GBuf> = c.x.iter().map(|d| gbuf_in(card, d)).collect();
    let outs = |card: &Card| -> Vec<GBuf> { (0..c.p).map(|_| gbuf_out(card, c.m)).collect() };
    let (y16, y32, yp) = (outs(card), outs(card), outs(card));
    let ptrs = |v: &Vec<GBuf>| -> Vec<*const c_void> { v.iter().map(|g| g.ptr()).collect() };
    let (pw16, pw32, px) = (ptrs(&w16), ptrs(&w32), ptrs(&xs));
    let (py16, py32, pyp) = (ptrs(&y16), ptrs(&y32), ptrs(&yp));
    let ks = split_k(c.k) as u32;
    let grid = [c.m.div_ceil(16) as u32, 1, c.p as u32];
    let mut hb = down_blob(&pw16, &px, &py16, c.m as i32, c.k as i32, 1);
    launch_blob(
        card,
        h16,
        grid,
        [32, ks, 1],
        red_bytes(ks as usize, 8),
        &mut hb,
    );
    let mut fb = down_blob(&pw32, &px, &py32, c.m as i32, c.k as i32, 1);
    launch_blob(
        card,
        f32k,
        grid,
        [32, ks, 1],
        red_bytes(ks as usize, 8),
        &mut fb,
    );
    let mut pb = pm_down_blob(&pw16, &px, &pyp, c.m as i32, c.k as i32);
    launch_blob(card, pmf, grid, [pm::DOWN_BLOCK, 1, 1], 0, &mut pb);
    card.sync();
    let read = |v: &Vec<GBuf>| -> Vec<Vec<u8>> { v.iter().map(|g| read_all(card, g)).collect() };
    DownHRun {
        hip16: read(&y16),
        hip32: read(&y32),
        pm: read(&yp),
    }
}

fn down_cases(rng: &mut Rng, rounds: usize, f16w: bool) -> Vec<DownCase> {
    let mut out = vec![];
    let shapes: [(usize, usize); 8] = [
        (64, 4608),
        (64, 2304),
        (16, 2304),
        (16, 4608),
        (48, 3456),
        (128, 4608),
        (32, 2304),
        (80, 3456),
    ];
    let mut n = 0;
    let mut push = |out: &mut Vec<DownCase>,
                    rng: &mut Rng,
                    m: usize,
                    k: usize,
                    p: usize,
                    kw: Kind,
                    kx: Kind,
                    tag: &str| {
        let sw = rng.below(13) as i32 - 9;
        let sx = rng.below(13) as i32 - 4;
        let mix = if f16w { Some(pick_mix(rng)) } else { None };
        let w = (0..p)
            .map(|_| match mix {
                Some(mix) => gen_w(kw, m * k, rng, sw, mix),
                None => gen(kw, m * k, rng, sw),
            })
            .collect();
        let x = (0..p).map(|_| gen(kx, k, rng, sx)).collect();
        n += 1;
        out.push(DownCase {
            id: format!(
                "{}#{n} {tag} m{m} k{k} p{p} w:{kw:?} x:{kx:?}",
                if f16w { "down_h" } else { "down" }
            ),
            m,
            k,
            p,
            w,
            x,
        });
    };
    // Every kind pair at the production shape and P = 3.
    for kw in KINDS {
        for kx in KINDS {
            push(&mut out, rng, 64, 4608, 3, kw, kx, "pairs");
        }
    }
    for r in 0..rounds {
        for &(m, k) in &shapes {
            let p = 1 + (r + m) % 4;
            let kw = KINDS[rng.below(8) as usize];
            let kx = KINDS[rng.below(8) as usize];
            push(&mut out, rng, m, k, p, kw, kx, "shape");
        }
        for p in 1..=4 {
            push(
                &mut out,
                rng,
                64,
                4608,
                p,
                Kind::Normal,
                Kind::Normal,
                "prod",
            );
            push(
                &mut out,
                rng,
                64,
                2304,
                p,
                Kind::Normal,
                Kind::Normal,
                "prod",
            );
        }
    }
    out
}

/// Domain negatives: the PM twin must return before any write (guards and poison untouched).
fn down_negatives(card: &Card, pmf: &Function, rng: &mut Rng, t: &mut Tally, f16w: bool) {
    for (m, k) in [
        (24usize, 2304usize),
        (64, 1152),
        (64, 4096),
        (64, 5760),
        (8, 4608),
    ] {
        let w = gen(Kind::Normal, m * k, rng, -4);
        let x = gen(Kind::Normal, k, rng, 0);
        let gw = if f16w {
            gbuf_in16(card, &pack16(&w))
        } else {
            gbuf_in(card, &w)
        };
        let (gx, gy) = (gbuf_in(card, &x), gbuf_out(card, m));
        let mut pb = pm_down_blob(&[gw.ptr()], &[gx.ptr()], &[gy.ptr()], m as i32, k as i32);
        launch_blob(
            card,
            pmf,
            [m.div_ceil(16) as u32, 1, 1],
            [pm::DOWN_BLOCK, 1, 1],
            0,
            &mut pb,
        );
        card.sync();
        let y = read_all(card, &gy);
        t.neg_checks += 1;
        let untouched = y
            .chunks_exact(4)
            .all(|c| u32::from_le_bytes(c.try_into().unwrap()) == POISON_WORD);
        if !untouched {
            t.neg_fail += 1;
            t.first.push(format!(
                "down negative m{m} k{k}: PM wrote outside its domain"
            ));
        }
    }
}

// ───────────────────────── blend: oracle runs ─────────────────────────

struct BlendCase {
    id: String,
    m: usize,
    p: usize,
    g_w: Vec<Vec<f32>>,
    f_w: Vec<Vec<f32>>,
    g: Vec<Vec<f32>>,
    cur: Vec<Vec<f32>>,
    msg: Vec<Vec<f32>>,
}

fn run_blend(
    card: &Card,
    hip: &Function,
    pmf: &Function,
    c: &BlendCase,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let gw: Vec<GBuf> = c.g_w.iter().map(|d| gbuf_in16(card, &pack16(d))).collect();
    let fw: Vec<GBuf> = c.f_w.iter().map(|d| gbuf_in16(card, &pack16(d))).collect();
    let gg: Vec<GBuf> = c.g.iter().map(|d| gbuf_in(card, d)).collect();
    let cu: Vec<GBuf> = c.cur.iter().map(|d| gbuf_in(card, d)).collect();
    let ms: Vec<GBuf> = c.msg.iter().map(|d| gbuf_in(card, d)).collect();
    let oh: Vec<GBuf> = (0..c.p).map(|_| gbuf_out(card, c.m)).collect();
    let op: Vec<GBuf> = (0..c.p).map(|_| gbuf_out(card, c.m)).collect();
    let ptrs = |v: &Vec<GBuf>| -> Vec<*const c_void> { v.iter().map(|g| g.ptr()).collect() };
    let (pg, pf, pgg, pcu, pms, poh, pop) = (
        ptrs(&gw),
        ptrs(&fw),
        ptrs(&gg),
        ptrs(&cu),
        ptrs(&ms),
        ptrs(&oh),
        ptrs(&op),
    );
    let mut hb = blend_blob(
        [&pg, &pf, &pgg, &pcu, &pms, &poh],
        c.m as i32,
        UP_K as i32,
        1,
    );
    launch_blob(
        card,
        hip,
        [c.m.div_ceil(16) as u32, 1, c.p as u32],
        [32, 1, 1],
        0,
        &mut hb,
    );
    let mut pb = pm_blend_blob([&pg, &pf, &pgg, &pcu, &pms, &pop], c.m as i32, UP_K as i32);
    launch_blob(
        card,
        pmf,
        [c.m.div_ceil(16) as u32, 1, c.p as u32],
        [pm::BLEND_BLOCK, 1, 1],
        0,
        &mut pb,
    );
    card.sync();
    (
        oh.iter().map(|g| read_all(card, g)).collect(),
        op.iter().map(|g| read_all(card, g)).collect(),
    )
}

fn blend_cases(rng: &mut Rng, rounds: usize) -> Vec<BlendCase> {
    let mut out = vec![];
    let mut n = 0;
    let mut push = |out: &mut Vec<BlendCase>,
                    rng: &mut Rng,
                    m: usize,
                    p: usize,
                    kg: Kind,
                    kg2: Kind,
                    kx: Kind,
                    kc: Kind,
                    tag: &str| {
        let sw = rng.below(15) as i32 - 10;
        let sx = rng.below(9) as i32 - 4;
        let mk = |kind: Kind, n: usize, e: i32, rng: &mut Rng| {
            (0..p).map(|_| gen(kind, n, rng, e)).collect::<Vec<_>>()
        };
        let mix = pick_mix(rng);
        let mkw = |kind: Kind, n: usize, e: i32, rng: &mut Rng| {
            (0..p)
                .map(|_| gen_w(kind, n, rng, e, mix))
                .collect::<Vec<_>>()
        };
        let g_w = mkw(kg, m * UP_K, sw, rng);
        let f_w = mkw(kg2, m * UP_K, sw, rng);
        let g = mk(kx, UP_K, sx, rng);
        let cur = mk(kc, m, 0, rng);
        let msg = mk(kc, m, 0, rng);
        n += 1;
        out.push(BlendCase {
            id: format!(
                "blend#{n} {tag} m{m} p{p} gw:{kg:?} fw:{kg2:?} g:{kx:?} c:{kc:?} wmix:{mix:?}"
            ),
            m,
            p,
            g_w,
            f_w,
            g,
            cur,
            msg,
        });
    };
    for kg in KINDS {
        for kx in KINDS {
            let kf = KINDS[rng.below(8) as usize];
            push(&mut out, rng, 2304, 3, kg, kf, kx, Kind::Normal, "pairs");
        }
    }
    for r in 0..rounds {
        for &m in &[2304usize, 16, 160, 48, 2288] {
            let p = 1 + (r + m / 16) % 4;
            let ks = [(); 4].map(|_| KINDS[rng.below(8) as usize]);
            push(&mut out, rng, m, p, ks[0], ks[1], ks[2], ks[3], "shape");
        }
        for p in 1..=4 {
            push(
                &mut out,
                rng,
                2304,
                p,
                Kind::Normal,
                Kind::Normal,
                Kind::Normal,
                Kind::Normal,
                "prod",
            );
        }
    }
    out
}

/// Values for the tanh sweep: uniform bit patterns, ULP neighbourhoods of the branch thresholds, wide exponents.
fn sweep_values(rng: &mut Rng, n: usize, mode: u64) -> Vec<f32> {
    const THRESH: [f32; 8] = [0.625, 44.361_42, 88.722_84, 0.0, 1.0e-38, 5.0e-8, 9.0, 20.0];
    (0..n)
        .map(|_| match mode % 3 {
            0 => f32::from_bits(rng.next_u64() as u32),
            1 => {
                let base = THRESH[rng.below(THRESH.len() as u64) as usize];
                let d = rng.below(129) as i64 - 64;
                let v = f32::from_bits((base.to_bits() as i64 + d).clamp(0, 0x7f7f_ffff) as u32);
                if rng.below(2) == 0 {
                    v
                } else {
                    -v
                }
            }
            _ => {
                let s = if rng.below(2) == 0 { 1.0f32 } else { -1.0 };
                s * (1.0 + rng.unit()) * pow2(rng.below(40) as i32 - 24)
            }
        })
        .collect()
}

/// One sweep case: every row of G (or F) is `[c, 0, ..., 0]` with `g = e0`, so the pre-activation is exactly `c`;
/// `cur = 0, msg = 1` isolates `tanh(a)` and `cur = 1, msg = 0` isolates `tanh(f)`.
fn sweep_case(rng: &mut Rng, idx: u64, isolate_f: bool) -> BlendCase {
    let (m, p) = (2304usize, 4usize);
    let mut g_w = vec![];
    let mut f_w = vec![];
    let mut g = vec![];
    let mut cur = vec![];
    let mut msg = vec![];
    for z in 0..p {
        let cs = sweep_values(rng, m, idx + z as u64);
        let mut w = vec![0.0f32; m * UP_K];
        for (r, &c) in cs.iter().enumerate() {
            w[r * UP_K] = f16_to_f32(f32_to_f16_finite(c)); // the weights are F16: the pre-activation is `c` as a finite half
        }
        let zero = vec![0.0f32; m * UP_K];
        if isolate_f {
            g_w.push(zero);
            f_w.push(w);
        } else {
            g_w.push(w);
            f_w.push(zero);
        }
        let mut e0 = vec![0.0f32; UP_K];
        e0[0] = 1.0;
        g.push(e0);
        cur.push(vec![if isolate_f { 1.0f32 } else { 0.0 }; m]);
        msg.push(vec![if isolate_f { 0.0f32 } else { 1.0 }; m]);
    }
    BlendCase {
        id: format!(
            "sweep#{idx} {}",
            if isolate_f { "tanh(f)" } else { "tanh(a)" }
        ),
        m,
        p,
        g_w,
        f_w,
        g,
        cur,
        msg,
    }
}

fn blend_negatives(card: &Card, pmf: &Function, rng: &mut Rng, t: &mut Tally) {
    for (m, k) in [(24usize, 64usize), (2304, 32), (2304, 128)] {
        let w = gen(Kind::Normal, m * k, rng, -4);
        let g = gen(Kind::Normal, k, rng, 0);
        let (a, b) = (gbuf_in16(card, &pack16(&w)), gbuf_in16(card, &pack16(&w)));
        let (gg, cu, ms, o) = (
            gbuf_in(card, &g),
            gbuf_in(card, &vec![1.0; m]),
            gbuf_in(card, &vec![1.0; m]),
            gbuf_out(card, m),
        );
        let mut pb = pm_blend_blob(
            [
                &[a.ptr()],
                &[b.ptr()],
                &[gg.ptr()],
                &[cu.ptr()],
                &[ms.ptr()],
                &[o.ptr()],
            ],
            m as i32,
            k as i32,
        );
        launch_blob(
            card,
            pmf,
            [m.div_ceil(16) as u32, 1, 1],
            [pm::BLEND_BLOCK, 1, 1],
            0,
            &mut pb,
        );
        card.sync();
        t.neg_checks += 1;
        let y = read_all(card, &o);
        if !y
            .chunks_exact(4)
            .all(|c| u32::from_le_bytes(c.try_into().unwrap()) == POISON_WORD)
        {
            t.neg_fail += 1;
            t.first.push(format!(
                "blend negative m{m} k{k}: PM wrote outside its domain"
            ));
        }
    }
}

fn tally_json(t: &Tally) -> Value {
    json!({
        "cases": t.cases,
        "words_compared": t.words,
        "mismatched_words": t.mism,
        "nan_payload_only_mismatches": t.mism_nan_payload,
        "hipcc_guard_violations": t.hip_guard_viol,
        "pm_guard_violations": t.pm_guard_viol,
        "vacuous_cases": t.vacuous,
        "hipcc_nan_output_words": t.nan_words,
        "hipcc_inf_output_words": t.inf_words,
        "negative_checks": t.neg_checks,
        "negative_failures": t.neg_fail,
        "first_mismatches": t.first,
    })
}

fn env_num(k: &str, d: usize) -> usize {
    std::env::var(k).ok().map_or(d, |s| s.parse().unwrap())
}

#[test]
#[ignore = "needs a gfx1100 / gfx1151 card"]
fn oracle() {
    let env = Env::read();
    assert!(!env.gfx12(), "the hi/lo twins are gfx11 only");
    let card = open_card();
    let inc = load_incumbent(&card, &env);
    let pmf = load_pm(&card, &env);
    let seed = std::env::var("HILO_SEED")
        .ok()
        .map_or(0x41C1_0000_D0A1, |s| s.parse().unwrap());
    let mut rng = Rng::new(seed);
    let allow_nan_payload = std::env::var("HILO_ALLOW_NAN_PAYLOAD").as_deref() == Ok("1");
    println!(
        "HILO_ORACLE_SETUP arch {} seed {seed:#x} hipcc_co_sha256 {} pm_down_sha256 {} ({}) pm_down_h_sha256 {} ({}) pm_blend_sha256 {} ({})",
        env.arch.name(),
        format!("{:x}", Sha256::digest(hipcc_hilo_co(&env))),
        pmf.down_sha,
        pmf.down_src,
        pmf.down_h_sha,
        pmf.down_h_src,
        pmf.blend_sha,
        pmf.blend_src
    );
    // F32 `down` twin vs hipcc `f32_r1` (the dynamic conv taps).
    let mut td = Tally::default();
    for c in down_cases(&mut rng, env_num("HILO_ROUNDS", 6), false) {
        let (h, p) = run_down(&card, &inc.down_f32, &pmf.down, &c);
        td.cases += 1;
        for z in 0..c.p {
            compare(&mut td, &format!("{} z{z}", c.id), &h[z], &p[z], c.m * 4);
        }
    }
    down_negatives(&card, &pmf.down, &mut rng, &mut td, false);
    // Control: PM on different inputs must not reproduce hipcc's outputs of this case (the comparison is not vacuous).
    {
        let c = &down_cases(&mut rng, 0, false)[0];
        let (h, _) = run_down(&card, &inc.down_f32, &pmf.down, c);
        let other = DownCase {
            id: "control".into(),
            m: c.m,
            k: c.k,
            p: c.p,
            w: c.w
                .iter()
                .map(|d| d.iter().map(|x| x * 1.5 + 0.125).collect())
                .collect(),
            x: c.x.clone(),
        };
        let (_, p2) = run_down(&card, &inc.down_f32, &pmf.down, &other);
        let same = (0..c.p).all(|z| h[z] == p2[z]);
        td.neg_checks += 1;
        if same {
            td.neg_fail += 1;
            td.first
                .push("down control: changed inputs reproduced the reference".into());
        }
    }
    // F16 `down_h` twin vs hipcc `h16_r1` (the controller down), and hipcc `h16_r1` vs hipcc `f32_r1` fed the widened
    // weights (the compact format changes no bit of the F32 formulation).
    let mut tdh = Tally::default();
    let mut tdx = Tally::default();
    for c in down_cases(&mut rng, env_num("HILO_ROUNDS", 6), true) {
        let r = run_down_h(&card, &inc.down_h16, &inc.down_f32, &pmf.down_h, &c);
        tdh.cases += 1;
        tdx.cases += 1;
        for z in 0..c.p {
            let label = format!("{} z{z}", c.id);
            compare(&mut tdh, &label, &r.hip16[z], &r.pm[z], c.m * 4);
            compare(&mut tdx, &label, &r.hip16[z], &r.hip32[z], c.m * 4);
        }
    }
    down_negatives(&card, &pmf.down_h, &mut rng, &mut tdh, true);
    {
        let c = &down_cases(&mut rng, 0, true)[0];
        let r = run_down_h(&card, &inc.down_h16, &inc.down_f32, &pmf.down_h, c);
        let other = DownCase {
            id: "control".into(),
            m: c.m,
            k: c.k,
            p: c.p,
            w: c.w
                .iter()
                .map(|d| round16(&d.iter().map(|x| x * 1.5 + 0.125).collect::<Vec<f32>>()))
                .collect(),
            x: c.x.clone(),
        };
        let r2 = run_down_h(&card, &inc.down_h16, &inc.down_f32, &pmf.down_h, &other);
        let same = (0..c.p).all(|z| r.hip16[z] == r2.pm[z]);
        tdh.neg_checks += 1;
        if same {
            tdh.neg_fail += 1;
            tdh.first
                .push("down_h control: changed inputs reproduced the reference".into());
        }
    }
    let mut tb = Tally::default();
    for c in blend_cases(&mut rng, env_num("HILO_ROUNDS", 6)) {
        let (h, p) = run_blend(&card, &inc.blend, &pmf.blend, &c);
        tb.cases += 1;
        for z in 0..c.p {
            compare(&mut tb, &format!("{} z{z}", c.id), &h[z], &p[z], c.m * 4);
        }
    }
    let mut ts = Tally::default();
    for i in 0..env_num("HILO_SWEEPS", 300) as u64 {
        for f in [false, true] {
            let c = sweep_case(&mut rng, i, f);
            let (h, p) = run_blend(&card, &inc.blend, &pmf.blend, &c);
            ts.cases += 1;
            for z in 0..c.p {
                compare(&mut ts, &format!("{} z{z}", c.id), &h[z], &p[z], c.m * 4);
            }
        }
    }
    blend_negatives(&card, &pmf.blend, &mut rng, &mut tb);
    let mut all_ok = true;
    for (name, t) in [
        ("down", &mut td),
        ("down_h", &mut tdh),
        ("h16_vs_f32_widened", &mut tdx),
        ("blend", &mut tb),
        ("tanh_sweep", &mut ts),
    ] {
        if allow_nan_payload {
            t.mism_nan_payload = 0;
        }
        let ok = lanes_ok(t) && t.mism_nan_payload == 0;
        all_ok &= ok;
        println!(
            "HILO_ORACLE {name} {} {}",
            if ok { "PASS" } else { "FAIL" },
            serde_json::to_string(&tally_json(t)).unwrap()
        );
    }
    let report = json!({
        "arch": env.arch.name(),
        "seed": seed,
        "hipcc_co_sha256": format!("{:x}", Sha256::digest(hipcc_hilo_co(&env))),
        "pm_down_sha256": pmf.down_sha,
        "pm_down_h_sha256": pmf.down_h_sha,
        "pm_blend_sha256": pmf.blend_sha,
        "down": tally_json(&td),
        "down_h": tally_json(&tdh),
        "h16_vs_f32_widened": tally_json(&tdx),
        "blend": tally_json(&tb),
        "tanh_sweep": tally_json(&ts),
        "pass": all_ok,
    });
    if let Some(o) = &env.out {
        std::fs::write(o, serde_json::to_string_pretty(&report).unwrap()).expect("write HILO_OUT");
    }
    assert!(all_ok, "PM twins differ from hipcc: see HILO_ORACLE lines");
}

// ───────────────────────── Interleaved A/B timing: hipcc chain vs PM chain ─────────────────────────

/// Per-chain microseconds of several arms over the same sets: every arm is captured once, then replays are
/// interleaved ABBA / BAAB so drift cancels (graph), and the eager launches are interleaved the same way.
fn time_arms(
    card: &Card,
    k: &Kernels,
    sets: &mut [Set],
    arms: &[(&str, Vec<Step>)],
    reps: usize,
    st: &Stream,
) -> Vec<(String, Vec<f64>, Vec<f64>)> {
    let start = card.rt.event_create().expect("event");
    let stop = card.rt.event_create().expect("event");
    let n = sets.len();
    let mut execs = vec![];
    let mut graphs = vec![];
    card.sync();
    for (_, steps) in arms {
        card.rt.stream_begin_capture(st, 0).expect("begin capture");
        for s in sets.iter_mut() {
            for &step in steps {
                launch_step(card, k, s, step, st);
            }
        }
        let g = card.rt.stream_end_capture(st).expect("end capture");
        execs.push(card.rt.graph_instantiate(&g).expect("instantiate"));
        graphs.push(g);
    }
    let mut gv: Vec<Vec<f64>> = vec![vec![]; arms.len()];
    let mut ev: Vec<Vec<f64>> = vec![vec![]; arms.len()];
    for r in 0..reps + 3 {
        let order: Vec<usize> = if r % 2 == 0 {
            (0..arms.len()).collect()
        } else {
            (0..arms.len()).rev().collect()
        };
        for &a in &order {
            card.rt.event_record(&start, Some(st)).unwrap();
            card.rt.graph_launch(&execs[a], st).unwrap();
            card.rt.event_record(&stop, Some(st)).unwrap();
            card.rt.event_synchronize(&stop).unwrap();
            if r >= 3 {
                gv[a].push(
                    card.rt.event_elapsed_ms(&start, &stop).unwrap() as f64 * 1000.0 / n as f64,
                );
            }
        }
        for &a in &order {
            card.rt.event_record(&start, Some(st)).unwrap();
            for s in sets.iter_mut() {
                for &step in &arms[a].1 {
                    launch_step(card, k, s, step, st);
                }
            }
            card.rt.event_record(&stop, Some(st)).unwrap();
            card.rt.event_synchronize(&stop).unwrap();
            if r >= 3 {
                ev[a].push(
                    card.rt.event_elapsed_ms(&start, &stop).unwrap() as f64 * 1000.0 / n as f64,
                );
            }
        }
    }
    for e in execs {
        card.rt.graph_exec_destroy(e).unwrap();
    }
    for g in graphs {
        card.rt.graph_destroy(g).unwrap();
    }
    arms.iter()
        .enumerate()
        .map(|(i, (name, _))| (name.to_string(), gv[i].clone(), ev[i].clone()))
        .collect()
}

/// PM chain vs hipcc chain on the same set must agree bitwise before anything is timed.
fn check_pm_chain(card: &Card, k: &Kernels, set: &mut Set, st: &Stream) {
    let out_bytes = |set: &Set| -> Vec<Vec<u8>> {
        let act = card.read(&set.act, set.act.size());
        (0..set.p)
            .map(|z| act[set.out_off[z]..set.out_off[z] + UP_M * 4].to_vec())
            .collect()
    };
    let y_bytes = |set: &Set| -> Vec<Vec<u8>> {
        let act = card.read(&set.act, set.act.size());
        (0..set.p)
            .map(|z| act[set.y_off[z]..set.y_off[z] + DOWN_M * 4].to_vec())
            .collect()
    };
    // The PM chain runs first, on outputs that are still zero from the upload: a PM no-op cannot pass by leaving
    // hipcc's results in place.
    launch_step(card, k, set, Step::PmDown, st);
    launch_step(card, k, set, Step::PmBlend, st);
    card.sync();
    let (yp, op) = (y_bytes(set), out_bytes(set));
    assert!(
        op.iter().any(|o| o.iter().any(|&b| b != 0)),
        "PM chain wrote nothing"
    );
    launch_step(card, k, set, Step::Down, st);
    launch_step(card, k, set, Step::Blend, st);
    card.sync();
    assert_eq!(
        yp,
        y_bytes(set),
        "PM down differs from hipcc on the timing set"
    );
    assert_eq!(
        op,
        out_bytes(set),
        "PM chain differs from hipcc on the timing set"
    );
}

#[test]
#[ignore = "needs a gfx1100 / gfx1151 card"]
fn time() {
    let env = Env::read();
    assert!(!env.gfx12(), "the hi/lo twins are gfx11 only");
    let card = open_card();
    let inc = load_incumbent(&card, &env);
    let (empty, rd) = load_floor(&card, &env);
    let pmf = load_pm(&card, &env);
    let sink = card.alloc(256);
    let k = Kernels {
        down: inc.down_h16,
        down32: inc.down_f32,
        blend: inc.blend,
        empty,
        rd,
        pm_down: Some(pmf.down_h),
        pm_blend: Some(pmf.blend),
        sink,
    };
    let st = card.rt.stream_create().expect("stream");
    let mut rng = Rng::new(0x41C1_0000_71E5);
    let mut report = json!({
        "arch": env.arch.name(),
        "sets": env.sets,
        "reps": env.reps,
        "hipcc_co_sha256": format!("{:x}", Sha256::digest(hipcc_hilo_co(&env))),
        "pm_down_h_sha256": pmf.down_h_sha,
        "pm_blend_sha256": pmf.blend_sha,
        "cells": {},
    });
    for p in [3usize, 1] {
        let mut sets: Vec<Set> = (0..env.sets)
            .map(|i| make_set(&card, p, &mut rng, i == 0))
            .collect();
        check_pm_chain(&card, &k, &mut sets[0], &st);
        let arms: Vec<(&str, Vec<Step>)> = vec![
            ("hip_chain", vec![Step::Down, Step::Blend]),
            ("pm_chain", vec![Step::PmDown, Step::PmBlend]),
            ("hip_chain_aa", vec![Step::Down, Step::Blend]),
            ("hip_down", vec![Step::Down]),
            ("pm_down", vec![Step::PmDown]),
            ("hip_blend", vec![Step::Blend]),
            ("pm_blend", vec![Step::PmBlend]),
            ("floor_2dispatch", {
                let (d, b) = (sets[0].down_bytes, sets[0].blend_bytes);
                vec![Step::Read { off: 0, len: d }, Step::Read { off: d, len: b }]
            }),
            ("empty_2dispatch", vec![Step::Empty, Step::Empty]),
        ];
        let res = time_arms(&card, &k, &mut sets, &arms, env.reps, &st);
        let mut cj = serde_json::Map::new();
        for (name, g, e) in &res {
            println!(
                "TIME arch {} P={p} {name}: graph median {:.2} us (min {:.2}), eager median {:.2} us",
                env.arch.name(),
                median(g),
                minimum(g),
                median(e)
            );
            cj.insert(
                name.clone(),
                json!({"graph_us": stat(g), "eager_us": stat(e)}),
            );
        }
        let by = |n: &str| res.iter().find(|r| r.0 == n).unwrap();
        let (h, pmr) = (median(&by("hip_chain").1), median(&by("pm_chain").1));
        cj.insert(
            "chain_saving_graph".into(),
            json!({"hip_us": h, "pm_us": pmr, "saving_fraction": 1.0 - pmr / h}),
        );
        report["cells"][format!("P{p}")] = Value::Object(cj);
    }
    let text = serde_json::to_string_pretty(&report).unwrap();
    println!("TIME_JSON {}", text.replace('\n', " "));
    if let Some(o) = &env.out {
        std::fs::write(o, &text).expect("write HILO_OUT");
    }
}
