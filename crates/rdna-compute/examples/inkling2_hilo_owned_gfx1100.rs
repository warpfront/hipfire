// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Lab-only: the certified Inkling-2 controller hi/lo PeaceMaker twins
// (`inkling2_hilo_down_pm_gfx1100` + `inkling2_hilo_blend_pm_gfx1100`,
// PMRG-PLAN M2) as ONE OWNED railgun program on the exact 7900 XTX (gfx1100),
// following the Raon owned-decode pattern (`hipfire-arch-raon/src/railgun_decode.rs`):
//
//   register  `Gpu::railgun_register_pinned_object` (pinned SHA-256 of the `.hxaco` bundle
//             from `objects/SHA256SUMS`, the `railgun-cert` receipt of that exact bundle)
//   bind      `NodeFacts` (= `KernelRef::from_pinned`) + `LaunchRecord` per launch, allocations probed
//   author    `railgun::kernel::author`; plan `CacheTable::for_arch("gfx1100")`, `RowPolicy::UnreceiptedSystem`
//   lower     `Gpu::railgun_lowering_context` (exact gfx1100 PCI selector) + `lower_railgun_window`
//   submit    one blocking owned IB per invocation, HIP join (device synchronize) on each side
//
// The program is one bounded dependent chain: `down [64, 4608]` (grid `4x1xP`) then `blend [2304, 64]`
// (grid `144x1xP`), P = 3 and P = 1, real controller shapes, guarded original allocations.
//
//   oracle OUT.json   bitwise oracle: owned-PM vs eager-hipcc vs eager-PM, A/B/A on one IB and fixed
//                     addresses with per-arm poison, negative controls (stale hash / object / receipt,
//                     wrong arch, dropped boundary)
//   time   OUT.json   all-in per-invocation timing (pre-join + work + post-join), ABBA, cold weight sets;
//                     the owned-vs-eager difference is the per-invocation handoff cost
//
// Run (gfx1100 only, through the fabric):
//   cargo build --release --features lab -p rdna-compute --example inkling2_hilo_owned_gfx1100
//   HILO_OWNED_ROOT=<receipts/m2hilo> HILO_SEED=<n> inkling2_hilo_owned_gfx1100 oracle|time OUT.json
// Exit 0 only when every bitwise comparison and every negative control held.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use hip_bridge::{DeviceBuffer, KernargBlob};
use railgun::kernel::{author, KernelProgram, LaunchRecord, NodeFacts};
use railgun::plan::{plan, Boundary, CacheTable, Pm4Plan, RowPolicy, Rung, Visibility};
use railgun::window::{submit_queue_nowait, NodeImage};
use rdna_compute::inkling2_hilo::{Inkling2HiloBlend, Inkling2HiloGemm};
use rdna_compute::railgun_window::RailgunWindowQueue;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const ARCH: &str = "gfx1100";
const DOWN_SYM: &str = "inkling2_hilo_down_pm_gfx1100";
const BLEND_SYM: &str = "inkling2_hilo_blend_pm_gfx1100";
const DOWN_MODULE: &str = "inkling2_hilo_down_pm_gfx1100";
const BLEND_MODULE: &str = "inkling2_hilo_blend_pm_gfx1100";
const DOWN_MODULE_1151: &str = "inkling2_hilo_down_pm_gfx1151";

/// Controller down `[64, 4608]` and gain / forget `[2304, 64]` (one decode-body controller visit).
const DOWN_M: usize = 64;
const DOWN_K: usize = 4608;
const UP_M: usize = 2304;
const UP_K: usize = 64;
const DOWN_BLOCK: u32 = 256;
const BLEND_BLOCK: u32 = 32;
const MAXP: usize = 4;

const GUARD: usize = 256;
const GUARD_WORD: u32 = 0xC0DE_F00D;
/// Per-arm output poison: every arm must overwrite every output word, so an unwritten word of any arm
/// differs from every other arm's.
const POISON: [u32; 4] = [0xA5A5_A5A5, 0x5A5A_5A5A, 0xC3C3_C3C3, 0x3C3C_3C3C];

// ───────────────────────────── helpers ─────────────────────────────

fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * q).round() as usize]
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Value kinds of the oracle (the PM twin's own harness kinds, reduced).
fn gen(kind: u32, n: usize, rng: &mut Rng, scale_exp: i32) -> Vec<f32> {
    const EDGE: [f32; 12] = [
        65504.0,
        65520.0,
        65536.0,
        1.0e6,
        6.1035156e-5,
        5.9604645e-8,
        2.9802322e-8,
        1.0e-8,
        0.99951171875,
        1.0004883,
        3.4e38,
        1.0e-30,
    ];
    const SPECIAL: [u32; 7] = [
        0x0000_0000,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0x7f80_0001,
        0xffc0_0123,
    ];
    (0..n)
        .map(|_| match kind {
            0 => rng.unit() * (scale_exp as f32).exp2(),
            1 => {
                let e = (rng.next() % 121) as i32 - 60;
                let m = rng.next() & 0x007f_ffff;
                let s = rng.next() & 0x8000_0000;
                f32::from_bits(s | (((e + 127) as u32) << 23) | m)
            }
            2 => {
                let e = EDGE[(rng.next() as usize) % EDGE.len()];
                let s = if rng.next() & 1 == 1 { -1.0 } else { 1.0 };
                if rng.next() & 3 == 0 {
                    rng.unit() * 65504.0
                } else {
                    e * s
                }
            }
            3 => {
                if rng.next() & 3 == 0 {
                    rng.unit() * 1.0e-37
                } else {
                    f32::from_bits((rng.next() & 0x8000_0000) | (rng.next() & 0x007f_ffff))
                }
            }
            4 => {
                if rng.next() % 32 == 0 {
                    f32::from_bits(SPECIAL[(rng.next() as usize) % SPECIAL.len()])
                } else {
                    rng.unit()
                }
            }
            5 => ((rng.next() % 17) as f32) - 8.0,
            // wide exponents that stay inside the f16 range of the hi/lo split (finite outputs)
            8 => {
                let e = (rng.next() % 31) as i32 - 20;
                let m = rng.next() & 0x007f_ffff;
                let s = rng.next() & 0x8000_0000;
                f32::from_bits(s | (((e + 127) as u32) << 23) | m)
            }
            6 => 0.0,
            _ => f32::from_bits(rng.next()),
        })
        .collect()
}

// ───────────────────────────── guarded device buffers ─────────────────────────────

/// One original device allocation: `[GUARD | data | tail guard]`; the kernels get `base + GUARD`.
struct GBuf {
    buf: DeviceBuffer,
    bytes: usize,
    total: usize,
}

impl GBuf {
    fn new(gpu: &Gpu, bytes: usize) -> Result<Self, String> {
        let total = GUARD + bytes.div_ceil(256) * 256 + GUARD;
        let buf = gpu.hip.malloc(total).map_err(|e| format!("malloc: {e}"))?;
        let g = Self { buf, bytes, total };
        g.write(gpu, &vec![0u8; bytes])?;
        Ok(g)
    }
    fn ptr(&self) -> u64 {
        self.buf.as_ptr() as u64 + GUARD as u64
    }
    fn image(&self, data: &[u8]) -> Vec<u8> {
        assert_eq!(data.len(), self.bytes);
        let mut v = Vec::with_capacity(self.total);
        v.extend(GUARD_WORD.to_le_bytes().repeat(GUARD / 4));
        v.extend_from_slice(data);
        v.extend(
            GUARD_WORD
                .to_le_bytes()
                .repeat((self.total - GUARD - self.bytes) / 4),
        );
        v
    }
    fn write(&self, gpu: &Gpu, data: &[u8]) -> Result<(), String> {
        gpu.hip
            .memcpy_htod(&self.buf, &self.image(data))
            .map_err(|e| format!("upload: {e}"))
    }
    fn poison(&self, gpu: &Gpu, word: u32) -> Result<(), String> {
        self.write(gpu, &word.to_le_bytes().repeat(self.bytes / 4))
    }
    fn read(&self, gpu: &Gpu) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; self.total];
        gpu.hip
            .memcpy_dtoh(&mut v, &self.buf)
            .map_err(|e| format!("readback: {e}"))?;
        Ok(v)
    }
    fn data<'a>(&self, whole: &'a [u8]) -> &'a [u8] {
        &whole[GUARD..GUARD + self.bytes]
    }
    /// Bytes of the whole allocation that are not data (head + tail guard) differing from the guard word.
    fn guard_violations(&self, whole: &[u8]) -> usize {
        let head = words(&whole[..GUARD]).filter(|w| *w != GUARD_WORD).count();
        let tail = words(&whole[GUARD + self.bytes..])
            .filter(|w| *w != GUARD_WORD)
            .count();
        head + tail
    }
    fn tensor(&self, shape: Vec<usize>) -> GpuTensor {
        // SAFETY: a non-owning view of the live interior of this guarded allocation; its drop never frees.
        let buf = unsafe { DeviceBuffer::from_raw(self.ptr() as usize as *mut c_void, self.bytes) };
        GpuTensor {
            buf,
            shape,
            dtype: DType::F32,
        }
    }
}

/// The only way this example builds twin launch grids: refuses out-of-domain shapes (the device kernels
/// would silently write nothing).
fn down_grid_for(m: usize, k: usize, p: usize) -> Result<[u32; 3], String> {
    peacemaker_isa::kernels::inkling2_hilo::down_grid(m, k, p)
}
fn blend_grid_for(m: usize, k: usize, p: usize) -> Result<[u32; 3], String> {
    peacemaker_isa::kernels::inkling2_hilo::blend_grid(m, k, p)
}

#[cfg(test)]
mod domain_tests {
    use super::*;

    #[test]
    fn out_of_domain_is_an_error() {
        assert!(down_grid_for(DOWN_M, DOWN_K, 3).is_ok());
        assert!(blend_grid_for(UP_M, UP_K, 1).is_ok());
        assert!(down_grid_for(24, 2304, 1).is_err(), "sink-down M=24");
        assert!(
            down_grid_for(DOWN_M, DOWN_K, MAXP + 1).is_err(),
            "unsupported P"
        );
        assert!(
            blend_grid_for(UP_M, UP_K, MAXP + 1).is_err(),
            "unsupported P"
        );
    }
}

/// One controller visit: weights and activations of `p` problems. `y` is both the down output and the
/// blend's `g`: the RAW dependence the program's boundary must cover.
struct Set {
    p: usize,
    w: Vec<GBuf>,
    x: Vec<GBuf>,
    y: Vec<GBuf>,
    gw: Vec<GBuf>,
    fw: Vec<GBuf>,
    cur: Vec<GBuf>,
    msg: Vec<GBuf>,
    out: Vec<GBuf>,
}

/// Host copies of one case's input tensors, per problem.
struct Inputs {
    w: Vec<Vec<f32>>,
    x: Vec<Vec<f32>>,
    gw: Vec<Vec<f32>>,
    fw: Vec<Vec<f32>>,
    cur: Vec<Vec<f32>>,
    msg: Vec<Vec<f32>>,
}

impl Set {
    fn new(gpu: &Gpu, p: usize) -> Result<Self, String> {
        let mk = |n: usize| -> Result<Vec<GBuf>, String> {
            (0..p).map(|_| GBuf::new(gpu, n * 4)).collect()
        };
        Ok(Self {
            p,
            w: mk(DOWN_M * DOWN_K)?,
            x: mk(DOWN_K)?,
            y: mk(DOWN_M)?,
            gw: mk(UP_M * UP_K)?,
            fw: mk(UP_M * UP_K)?,
            cur: mk(UP_M)?,
            msg: mk(UP_M)?,
            out: mk(UP_M)?,
        })
    }

    fn upload(&self, gpu: &Gpu, i: &Inputs) -> Result<(), String> {
        for z in 0..self.p {
            self.w[z].write(gpu, &f32_bytes(&i.w[z]))?;
            self.x[z].write(gpu, &f32_bytes(&i.x[z]))?;
            self.gw[z].write(gpu, &f32_bytes(&i.gw[z]))?;
            self.fw[z].write(gpu, &f32_bytes(&i.fw[z]))?;
            self.cur[z].write(gpu, &f32_bytes(&i.cur[z]))?;
            self.msg[z].write(gpu, &f32_bytes(&i.msg[z]))?;
        }
        Ok(())
    }

    fn poison_outputs(&self, gpu: &Gpu, word: u32) -> Result<(), String> {
        for z in 0..self.p {
            self.y[z].poison(gpu, word)?;
            self.out[z].poison(gpu, word)?;
        }
        Ok(())
    }

    fn ptrs(v: &[GBuf]) -> [u64; MAXP] {
        let mut p = [0u64; MAXP];
        for (s, b) in p.iter_mut().zip(v) {
            *s = b.ptr();
        }
        p
    }

    /// The PM `down` kernarg image (104 B): `W[4] @0, X[4] @32, Y[4] @64, M @96, K @100`.
    fn down_kernarg(&self) -> Vec<u8> {
        let mut b = KernargBlob::new();
        for set in [&self.w, &self.x, &self.y] {
            for p in Self::ptrs(set) {
                b.push_ptr(p as usize as *const c_void);
            }
        }
        b.push_i32(DOWN_M as i32);
        b.push_i32(DOWN_K as i32);
        let v = b.as_bytes().to_vec();
        assert_eq!(v.len(), 104);
        v
    }

    /// The PM `blend` kernarg image (200 B): gain, forget, g, cur, msg, out (4 pointers each), `M @192, K @196`.
    fn blend_kernarg(&self) -> Vec<u8> {
        let mut b = KernargBlob::new();
        for set in [&self.gw, &self.fw, &self.y, &self.cur, &self.msg, &self.out] {
            for p in Self::ptrs(set) {
                b.push_ptr(p as usize as *const c_void);
            }
        }
        b.push_i32(UP_M as i32);
        b.push_i32(UP_K as i32);
        let v = b.as_bytes().to_vec();
        assert_eq!(v.len(), 200);
        v
    }

    /// Fail-closed: errors for any shape outside the twin's domain (never a silent no-op launch).
    fn down_grid(&self) -> Result<[u32; 3], String> {
        down_grid_for(DOWN_M, DOWN_K, self.p)
    }
    fn blend_grid(&self) -> Result<[u32; 3], String> {
        blend_grid_for(UP_M, UP_K, self.p)
    }
}

/// The tensors the hipcc launcher takes, as non-owning views of a set's guarded interiors.
struct HipTensors {
    w: Vec<GpuTensor>,
    x: Vec<GpuTensor>,
    y: Vec<GpuTensor>,
    gw: Vec<GpuTensor>,
    fw: Vec<GpuTensor>,
    cur: Vec<GpuTensor>,
    msg: Vec<GpuTensor>,
    out: Vec<GpuTensor>,
}

impl HipTensors {
    fn of(s: &Set) -> Self {
        let t = |v: &[GBuf], shape: Vec<usize>| v.iter().map(|b| b.tensor(shape.clone())).collect();
        Self {
            w: t(&s.w, vec![DOWN_M, DOWN_K]),
            x: t(&s.x, vec![1, DOWN_K]),
            y: t(&s.y, vec![1, DOWN_M]),
            gw: t(&s.gw, vec![UP_M, UP_K]),
            fw: t(&s.fw, vec![UP_M, UP_K]),
            cur: t(&s.cur, vec![1, UP_M]),
            msg: t(&s.msg, vec![1, UP_M]),
            out: t(&s.out, vec![1, UP_M]),
        }
    }
}

// ───────────────────────────── the three arms ─────────────────────────────

fn run_hipcc(gpu: &mut Gpu, t: &HipTensors) -> Result<(), String> {
    let down: Vec<Inkling2HiloGemm> = (0..t.w.len())
        .map(|z| Inkling2HiloGemm {
            w: &t.w[z],
            x: &t.x[z],
            y: &t.y[z],
        })
        .collect();
    gpu.inkling2_gemm_hilo_f32(&down, DOWN_M, DOWN_K, 1)
        .map_err(|e| format!("hipcc down: {e}"))?;
    let blend: Vec<Inkling2HiloBlend> = (0..t.w.len())
        .map(|z| Inkling2HiloBlend {
            gain_w: &t.gw[z],
            forget_w: &t.fw[z],
            g: &t.y[z],
            cur: &t.cur[z],
            msg: &t.msg[z],
            out: &t.out[z],
        })
        .collect();
    gpu.inkling2_control_up_blend_hilo(&blend, UP_M, UP_K, 1)
        .map_err(|e| format!("hipcc blend: {e}"))
}

/// Eager PM launches of the very objects the owned program runs (loaded by the registration).
fn run_pm_eager(gpu: &Gpu, s: &Set, dk: &mut [u8], bk: &mut [u8]) -> Result<(), String> {
    gpu.launch_kernel_blob(DOWN_SYM, s.down_grid()?, [DOWN_BLOCK, 1, 1], 0, dk)
        .map_err(|e| format!("pm down: {e}"))?;
    gpu.launch_kernel_blob(BLEND_SYM, s.blend_grid()?, [BLEND_BLOCK, 1, 1], 0, bk)
        .map_err(|e| format!("pm blend: {e}"))
}

/// One authored, planned, lowered owned program over a fixed set of addresses.
struct Owned {
    queue: RailgunWindowQueue,
    images: Vec<Vec<u8>>,
    grids: Vec<[u32; 3]>,
    census: Value,
}

impl Owned {
    /// One blocking owned submit: `(submit-return us, completion-wait us)`.
    fn submit(&mut self) -> Result<(f64, f64), String> {
        let nodes: Vec<NodeImage<'_>> = self
            .images
            .iter()
            .zip(&self.grids)
            .map(|(k, g)| NodeImage {
                kernarg: k,
                grid: *g,
            })
            .collect();
        let t0 = Instant::now();
        let completion = submit_queue_nowait(&mut self.queue, &nodes, &[])
            .map_err(|f| format!("submit: {} ({:?})", f.message, f.quiescence))?;
        let t1 = Instant::now();
        completion
            .wait()
            .map_err(|f| format!("completion: {} ({:?})", f.message, f.quiescence))?;
        let t2 = Instant::now();
        Ok(((t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6))
    }
}

struct Facts {
    down: Arc<NodeFacts>,
    blend: Arc<NodeFacts>,
}

fn launch_records(
    gpu: &Gpu,
    f: &Facts,
    s: &Set,
    order: [usize; 2],
) -> Result<Vec<LaunchRecord>, String> {
    let one = |idx: usize| -> Result<LaunchRecord, String> {
        let (sym, grid, block, kernarg, facts) = if idx == 0 {
            (
                DOWN_SYM,
                s.down_grid()?,
                [DOWN_BLOCK, 1, 1],
                s.down_kernarg(),
                &f.down,
            )
        } else {
            (
                BLEND_SYM,
                s.blend_grid()?,
                [BLEND_BLOCK, 1, 1],
                s.blend_kernarg(),
                &f.blend,
            )
        };
        let mut allocations = Vec::new();
        for off in facts.facts.pointer_offsets() {
            let at = off as usize;
            let v = u64::from_le_bytes(kernarg[at..at + 8].try_into().unwrap());
            if v != 0 {
                allocations.push((off, gpu.railgun_probe_allocation(v)));
            }
        }
        Ok(LaunchRecord {
            symbol: sym.to_owned(),
            grid,
            block,
            dynamic_lds: 0,
            kernarg,
            declared: Vec::new(),
            facts: Ok(Arc::clone(facts)),
            allocations,
        })
    };
    order.iter().map(|i| one(*i)).collect()
}

fn plan_census(program: &KernelProgram, p: &Pm4Plan, images: &[Vec<u8>], dwords: u32) -> Value {
    let plan_json = serde_json::to_vec(p).unwrap_or_default();
    let mut img_all = Vec::new();
    for i in images {
        img_all.extend_from_slice(i);
    }
    json!({
        "nodes": program.nodes.iter().map(|n| json!({
            "symbol": n.symbol, "grid": n.grid, "block": n.block,
            "lowering": format!("{:?}", n.lowering), "segment_bytes": n.segment_bytes,
        })).collect::<Vec<_>>(),
        "segments": p.segments.iter().map(|s| json!([s.first, s.end])).collect::<Vec<_>>(),
        "boundaries": p.boundaries.iter().map(|b| json!({
            "visibility": format!("{:?}", b.visibility), "split": b.split,
            "edges": b.edges.iter().map(|e| format!("{:?} res{} {}->{}", e.hazard, e.resource, e.producer, e.consumer)).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "rows_used": format!("{:?}", p.rows_used),
        "policy": format!("{:?}", p.policy),
        "program_admission": format!("{:?}", program.admission()),
        "resources": program.resources.iter().map(|r| json!({"base": format!("{:#x}", r.base), "bytes": r.bytes})).collect::<Vec<_>>(),
        "plan_json_sha256": sha256_hex(&plan_json),
        "kernarg_images_sha256": sha256_hex(&img_all),
        "kernarg_image_bytes": images.iter().map(|i| i.len()).collect::<Vec<_>>(),
        "ib_command_dwords": dwords,
    })
}

type PlanEdit = Option<fn(&mut Pm4Plan)>;

fn build_owned(
    gpu: &Gpu,
    ctx: &mut rdna_compute::railgun_window::RailgunLoweringContext,
    f: &Facts,
    table: &CacheTable,
    s: &Set,
    order: [usize; 2],
    arch: &str,
    edit: PlanEdit,
) -> Result<Owned, String> {
    let records = launch_records(gpu, f, s, order)?;
    let program = author(arch, &records);
    for (i, n) in program.nodes.iter().enumerate() {
        if !n.lowering.is_pm4() {
            return Err(format!(
                "node {i} {} is not PM4: {:?}",
                n.symbol, n.lowering
            ));
        }
    }
    let w = program.authored_words();
    let mut images = Vec::new();
    let mut grids = Vec::new();
    for (i, n) in program.nodes.iter().enumerate() {
        let seg = n
            .segment_bytes
            .ok_or_else(|| format!("node {i} {}: no certified kernarg segment", n.symbol))?
            as usize;
        images.push(program.kernarg_image(i, seg, &w)?);
        grids.push(n.grid);
    }
    let mut p = plan(&program, table, RowPolicy::UnreceiptedSystem);
    if let Some(e) = edit {
        e(&mut p);
    }
    if !p.is_single_segment(program.nodes.len()) {
        return Err(format!("{} PM4 segments", p.segments.len()));
    }
    let queue = gpu.lower_railgun_window(ctx, &program, &p)?;
    let dwords = queue.command_dwords();
    let census = plan_census(&program, &p, &images, dwords);
    Ok(Owned {
        queue,
        images,
        grids,
        census,
    })
}

fn drop_boundary(p: &mut Pm4Plan) {
    p.boundaries[1] = Boundary {
        visibility: Visibility {
            wait_idle: false,
            acquire: Rung::None,
            pre_writer: false,
        },
        edges: Vec::new(),
        split: false,
    };
}

// ───────────────────────────── registration ─────────────────────────────

struct Root {
    dir: std::path::PathBuf,
    sums: Vec<(String, String)>,
}

impl Root {
    fn open() -> Result<Self, String> {
        let dir = std::path::PathBuf::from(
            std::env::var("HILO_OWNED_ROOT")
                .map_err(|_| "HILO_OWNED_ROOT (receipts/m2hilo) unset")?,
        );
        let sums = std::fs::read_to_string(dir.join("objects/SHA256SUMS"))
            .map_err(|e| format!("SHA256SUMS: {e}"))?
            .lines()
            .filter_map(|l| {
                let (h, p) = l.split_once("  ")?;
                Some((h.to_owned(), p.to_owned()))
            })
            .collect();
        Ok(Self { dir, sums })
    }
    /// `(bundle bytes, pinned sha256 from SHA256SUMS, receipt json)` of `<arch>/<sym>.hxaco`.
    fn object(&self, arch: &str, sym: &str) -> Result<(Vec<u8>, String, Vec<u8>), String> {
        let rel = format!("objects/{arch}/{sym}.hxaco");
        let pin = self
            .sums
            .iter()
            .find(|(_, p)| *p == rel)
            .map(|(h, _)| h.clone())
            .ok_or_else(|| format!("{rel} not in SHA256SUMS"))?;
        let image = std::fs::read(self.dir.join(&rel)).map_err(|e| format!("{rel}: {e}"))?;
        let receipt = std::fs::read(
            self.dir
                .join(format!("cert/receipts/{arch}/{pin}.receipt.json")),
        )
        .map_err(|e| format!("receipt {pin}: {e}"))?;
        Ok((image, pin, receipt))
    }
}

struct Registered {
    facts: Facts,
    report: Value,
}

fn register(gpu: &mut Gpu, root: &Root) -> Result<Registered, String> {
    let (di, dpin, drc) = root.object(ARCH, DOWN_SYM)?;
    let (bi, bpin, brc) = root.object(ARCH, BLEND_SYM)?;
    let down = gpu
        .railgun_register_pinned_object(
            DOWN_MODULE,
            Arc::from(di.as_slice()),
            &dpin,
            &drc,
            &[DOWN_SYM],
        )?
        .remove(0);
    let blend = gpu
        .railgun_register_pinned_object(
            BLEND_MODULE,
            Arc::from(bi.as_slice()),
            &bpin,
            &brc,
            &[BLEND_SYM],
        )?
        .remove(0);
    let report = json!({
        "down": {"module": DOWN_MODULE, "symbol": DOWN_SYM, "pinned_sha256": dpin,
            "bundle_bytes": di.len(), "receipt_file_sha256": down.kref.receipt_sha256,
            "artifact_sha256": down.kref.artifact_sha256, "kd_sha256": down.kref.kd_sha256,
            "tier": down.kref.tier, "obligations": down.kref.obligations},
        "blend": {"module": BLEND_MODULE, "symbol": BLEND_SYM, "pinned_sha256": bpin,
            "bundle_bytes": bi.len(), "receipt_file_sha256": blend.kref.receipt_sha256,
            "artifact_sha256": blend.kref.artifact_sha256, "kd_sha256": blend.kref.kd_sha256,
            "tier": blend.kref.tier, "obligations": blend.kref.obligations},
    });
    Ok(Registered {
        facts: Facts { down, blend },
        report,
    })
}

// ───────────────────────────── oracle ─────────────────────────────

#[derive(Default)]
struct Tally {
    cases: usize,
    words: usize,
    /// owned A1 vs hipcc / vs PM eager / owned A2 vs A1 / PM eager vs hipcc, over y and out.
    mm_owned_hipcc: usize,
    mm_owned_pm: usize,
    mm_owned_aba: usize,
    mm_pm_hipcc: usize,
    guard_violations: usize,
    input_modified: usize,
    unwritten: [usize; 4],
    nan_words: usize,
    case_failures: Vec<String>,
}

impl Tally {
    fn ok(&self) -> bool {
        self.mm_owned_hipcc == 0
            && self.mm_owned_pm == 0
            && self.mm_owned_aba == 0
            && self.mm_pm_hipcc == 0
            && self.guard_violations == 0
            && self.input_modified == 0
            && self.unwritten.iter().all(|u| *u == 0)
            && self.case_failures.is_empty()
    }
    fn json(&self) -> Value {
        json!({"cases": self.cases, "words_compared_per_pair": self.words,
            "mismatch_owned_vs_hipcc": self.mm_owned_hipcc,
            "mismatch_owned_vs_pm_eager": self.mm_owned_pm,
            "mismatch_owned_A2_vs_A1": self.mm_owned_aba,
            "mismatch_pm_eager_vs_hipcc": self.mm_pm_hipcc,
            "guard_violations": self.guard_violations,
            "input_bytes_modified_words": self.input_modified,
            "unwritten_output_words_per_arm [owned_A1, hipcc, pm_eager, owned_A2]": self.unwritten,
            "nan_output_words": self.nan_words,
            "case_failures": self.case_failures, "pass": self.ok()})
    }
}

struct ArmOut {
    /// Whole `y` then `out` allocations per problem, in order.
    y: Vec<Vec<u8>>,
    out: Vec<Vec<u8>>,
}

fn read_outputs(gpu: &Gpu, s: &Set) -> Result<ArmOut, String> {
    Ok(ArmOut {
        y: s.y.iter().map(|b| b.read(gpu)).collect::<Result<_, _>>()?,
        out: s
            .out
            .iter()
            .map(|b| b.read(gpu))
            .collect::<Result<_, _>>()?,
    })
}

fn mismatch(s: &Set, a: &ArmOut, b: &ArmOut) -> usize {
    let mut n = 0;
    for z in 0..s.p {
        n += s.y[z]
            .data(&a.y[z])
            .chunks(4)
            .zip(s.y[z].data(&b.y[z]).chunks(4))
            .filter(|(x, y)| x != y)
            .count();
        n += s.out[z]
            .data(&a.out[z])
            .chunks(4)
            .zip(s.out[z].data(&b.out[z]).chunks(4))
            .filter(|(x, y)| x != y)
            .count();
    }
    n
}

/// Arms in the order they run on one case: A1 (owned), B (eager hipcc), C (eager PM), A2 (owned again
/// on the same IB, same fixed addresses). Outputs are poisoned (a different word per arm) before each.
/// Inputs must already be uploaded; `snap` is the exact bytes written (for the untouched check).
fn abba_case(
    gpu: &mut Gpu,
    s: &Set,
    hip: &HipTensors,
    owned: &mut Owned,
    t: &mut Tally,
    label: &str,
    snap: Option<&Inputs>,
) -> Result<[ArmOut; 4], String> {
    let mut dk = s.down_kernarg();
    let mut bk = s.blend_kernarg();
    let mut outs: Vec<ArmOut> = Vec::new();
    for (arm, poison) in POISON.iter().enumerate() {
        s.poison_outputs(gpu, *poison)?;
        // HIP join before the arm; HIP join after it (the readback is also ordered after).
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
        match arm {
            0 | 3 => {
                owned.submit()?;
            }
            1 => run_hipcc(gpu, hip)?,
            _ => run_pm_eager(gpu, s, &mut dk, &mut bk)?,
        }
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
        let o = read_outputs(gpu, s)?;
        for z in 0..s.p {
            t.guard_violations +=
                s.y[z].guard_violations(&o.y[z]) + s.out[z].guard_violations(&o.out[z]);
            t.unwritten[arm] += words(s.y[z].data(&o.y[z]))
                .filter(|w| *w == *poison)
                .count()
                + words(s.out[z].data(&o.out[z]))
                    .filter(|w| *w == *poison)
                    .count();
        }
        outs.push(o);
    }
    // Inputs unchanged (whole allocations incl. guards).
    let mut input_mod = 0usize;
    for z in 0..s.p {
        let check = |g: &GBuf, want: Option<&Vec<f32>>| -> Result<usize, String> {
            let now = g.read(gpu)?;
            Ok(match want {
                Some(w) => now
                    .chunks(4)
                    .zip(g.image(&f32_bytes(w)).chunks(4))
                    .filter(|(a, b)| a != b)
                    .count(),
                None => g.guard_violations(&now),
            })
        };
        input_mod += check(&s.w[z], snap.map(|i| &i.w[z]))?;
        input_mod += check(&s.x[z], snap.map(|i| &i.x[z]))?;
        input_mod += check(&s.gw[z], snap.map(|i| &i.gw[z]))?;
        input_mod += check(&s.fw[z], snap.map(|i| &i.fw[z]))?;
        input_mod += check(&s.cur[z], snap.map(|i| &i.cur[z]))?;
        input_mod += check(&s.msg[z], snap.map(|i| &i.msg[z]))?;
    }
    t.input_modified += input_mod;
    t.cases += 1;
    t.words = s.p * (DOWN_M + UP_M) * t.cases;
    let (a1, bh, cp, a2) = (&outs[0], &outs[1], &outs[2], &outs[3]);
    let (m_oh, m_op, m_aba, m_ph) = (
        mismatch(s, a1, bh),
        mismatch(s, a1, cp),
        mismatch(s, a2, a1),
        mismatch(s, cp, bh),
    );
    t.mm_owned_hipcc += m_oh;
    t.mm_owned_pm += m_op;
    t.mm_owned_aba += m_aba;
    t.mm_pm_hipcc += m_ph;
    for z in 0..s.p {
        t.nan_words += words(s.out[z].data(&a1.out[z]))
            .chain(words(s.y[z].data(&a1.y[z])))
            .filter(|w| (w & 0x7f80_0000) == 0x7f80_0000 && (w & 0x007f_ffff) != 0)
            .count();
    }
    if m_oh + m_op + m_aba + m_ph != 0 {
        t.case_failures.push(format!(
            "{label}: owned/hipcc {m_oh}, owned/pm {m_op}, A2/A1 {m_aba}, pm/hipcc {m_ph}"
        ));
    }
    let mut it = outs.into_iter();
    Ok([
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
    ])
}

fn make_inputs(p: usize, rng: &mut Rng, kinds: [u32; 6], scale: i32) -> Inputs {
    let g = |n: usize, k: u32, rng: &mut Rng| -> Vec<Vec<f32>> {
        (0..p).map(|_| gen(k, n, rng, scale)).collect()
    };
    Inputs {
        w: g(DOWN_M * DOWN_K, kinds[0], rng),
        x: g(DOWN_K, kinds[1], rng),
        gw: g(UP_M * UP_K, kinds[2], rng),
        fw: g(UP_M * UP_K, kinds[3], rng),
        cur: g(UP_M, kinds[4], rng),
        msg: g(UP_M, kinds[5], rng),
    }
}

fn refused(r: Result<Vec<Arc<NodeFacts>>, String>) -> Value {
    match r {
        Ok(_) => json!({"refused": false, "message": null}),
        Err(m) => json!({"refused": true, "message": m}),
    }
}

fn flip_hex(sha: &str) -> String {
    let mut b = sha.as_bytes().to_vec();
    b[0] = if b[0] == b'0' { b'1' } else { b'0' };
    String::from_utf8(b).unwrap()
}

/// The registration negatives; every one must refuse before any object is loaded.
fn registration_negatives(gpu: &mut Gpu, root: &Root) -> Result<(Value, bool), String> {
    let (di, dpin, drc) = root.object(ARCH, DOWN_SYM)?;
    let img = |b: &[u8]| -> Arc<[u8]> { Arc::from(b) };
    // stale hash: the pin is not the object's digest
    let stale_pin = refused(gpu.railgun_register_pinned_object(
        DOWN_MODULE,
        img(&di),
        &flip_hex(&dpin),
        &drc,
        &[DOWN_SYM],
    ));
    // stale object: one byte of the bundle changed, the pin and receipt are the original's
    let mut bad = di.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0x01;
    let stale_object = refused(gpu.railgun_register_pinned_object(
        DOWN_MODULE,
        img(&bad),
        &dpin,
        &drc,
        &[DOWN_SYM],
    ));
    // stale receipt: the pin follows the changed bytes, the receipt still certifies the original
    let stale_receipt = refused(gpu.railgun_register_pinned_object(
        DOWN_MODULE,
        img(&bad),
        &sha256_hex(&bad),
        &drc,
        &[DOWN_SYM],
    ));
    // a symbol the receipt does not certify
    let wrong_symbol = refused(gpu.railgun_register_pinned_object(
        DOWN_MODULE,
        img(&di),
        &dpin,
        &drc,
        &["inkling2_hilo_blend_pm_gfx1100"],
    ));
    // wrong arch: the gfx1151 twin (own pin, own receipt) offered to this gfx1100 device
    let (xi, xpin, xrc) = root.object("gfx1151", "inkling2_hilo_down_pm_gfx1151")?;
    let wrong_arch_1151 = refused(gpu.railgun_register_pinned_object(
        DOWN_MODULE_1151,
        img(&xi),
        &xpin,
        &xrc,
        &["inkling2_hilo_down_pm_gfx1151"],
    ));
    // wrong arch: the gfx1100 receipt admitted for gfx1201
    let wrong_arch_1201 =
        match railgun_corpus::PinnedReceipt::admit(DOWN_MODULE, "gfx1201", &di, &dpin, &drc) {
            Ok(_) => json!({"refused": false, "message": null}),
            Err(m) => json!({"refused": true, "message": m}),
        };
    let all = [
        &stale_pin,
        &stale_object,
        &stale_receipt,
        &wrong_symbol,
        &wrong_arch_1151,
        &wrong_arch_1201,
    ]
    .iter()
    .all(|v| v["refused"] == json!(true));
    Ok((
        json!({"stale_hash_pin": stale_pin, "stale_object_bytes": stale_object,
            "stale_receipt": stale_receipt, "uncertified_symbol": wrong_symbol,
            "wrong_arch_gfx1151_object_on_gfx1100": wrong_arch_1151,
            "wrong_arch_gfx1201_admission": wrong_arch_1201}),
        all,
    ))
}

fn oracle(gpu: &mut Gpu, root: &Root, seed: u64) -> Result<(Value, bool), String> {
    let mut all_ok = true;
    let (neg_reg, neg_ok) = registration_negatives(gpu, root)?;
    all_ok &= neg_ok;
    let reg = register(gpu, root)?;
    let table = CacheTable::for_arch(ARCH).ok_or("no gfx1100 cache table")?;
    let mut ctx = gpu.railgun_lowering_context()?;
    let pci = gpu.railgun_device_pci_address()?;
    println!("registered both objects; gfx1100 PCI selector {pci}");
    let mut rng = Rng(0x41c1_0000_d0a1 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut programs = Vec::new();
    for p in [3usize, 1] {
        let s = Set::new(gpu, p)?;
        let hip = HipTensors::of(&s);
        let t_lower = Instant::now();
        let mut owned = build_owned(gpu, &mut ctx, &reg.facts, &table, &s, [0, 1], ARCH, None)?;
        let lower_ms = t_lower.elapsed().as_secs_f64() * 1e3;
        println!(
            "P={p}: lowered {} nodes, IB {} dwords, {lower_ms:.1} ms",
            owned.images.len(),
            owned.queue.command_dwords()
        );
        let mut t = Tally::default();
        // Warm the hipcc kernels (first use compiles them) outside any comparison.
        s.upload(gpu, &make_inputs(p, &mut rng, [0; 6], -2))?;
        run_hipcc(gpu, &hip)?;
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
        let mut digests = std::collections::BTreeSet::new();
        let mut finite_cases = 0usize;
        for c in 0..32usize {
            // Cases 0..8: every tensor one kind (the PM twin's edge kinds incl. NaN / inf / f16 overflow).
            // Later cases are mostly finite (so the outputs carry real values), with one special-valued
            // tensor in every third case.
            let kinds: [u32; 6] = if c < 8 {
                [c as u32; 6]
            } else {
                const FINITE: [u32; 6] = [0, 0, 8, 3, 5, 0];
                let mut k = [0u32; 6].map(|_| FINITE[(rng.next() as usize) % FINITE.len()]);
                if c % 3 == 0 {
                    const SPECIAL: [u32; 3] = [2, 4, 7];
                    k[(rng.next() as usize) % 6] = SPECIAL[(rng.next() as usize) % 3];
                }
                k
            };
            let scale = -((rng.next() % 7) as i32);
            let inputs = make_inputs(p, &mut rng, kinds, scale);
            s.upload(gpu, &inputs)?;
            let outs = abba_case(
                gpu,
                &s,
                &hip,
                &mut owned,
                &mut t,
                &format!("P{p} case {c} kinds {kinds:?}"),
                Some(&inputs),
            )?;
            let mut flat = Vec::new();
            let (mut finite, mut total) = (0usize, 0usize);
            for z in 0..p {
                for (g, whole) in [(&s.y[z], &outs[0].y[z]), (&s.out[z], &outs[0].out[z])] {
                    flat.extend_from_slice(g.data(whole));
                    for w in words(g.data(whole)) {
                        total += 1;
                        finite += usize::from((w & 0x7f80_0000) != 0x7f80_0000);
                    }
                }
            }
            digests.insert(sha256_hex(&flat));
            finite_cases += usize::from(finite * 2 > total);
        }
        // Changed-input control: flip one element of x[0] of the last case; the owned output must follow it
        // (and still equal hipcc): the program really consumes the live bytes at its fixed addresses.
        let mut inputs = make_inputs(p, &mut rng, [0; 6], -1);
        s.upload(gpu, &inputs)?;
        let before = abba_case(
            gpu,
            &s,
            &hip,
            &mut owned,
            &mut t,
            &format!("P{p} control base"),
            Some(&inputs),
        )?;
        inputs.x[0][17] += 0.5;
        s.upload(gpu, &inputs)?;
        let after = abba_case(
            gpu,
            &s,
            &hip,
            &mut owned,
            &mut t,
            &format!("P{p} control changed-x"),
            Some(&inputs),
        )?;
        let control_moved = mismatch(&s, &before[0], &after[0]);
        // Non-vacuity: the hipcc arm wrote real data and the cases differ.
        let nonvacuous = t.unwritten.iter().all(|u| *u == 0)
            && digests.len() >= 16
            && finite_cases >= 16
            && control_moved > 0;
        let ok = t.ok() && nonvacuous;
        all_ok &= ok;
        let mut j = t.json();
        j["control_changed_input_words_moved"] = json!(control_moved);
        j["distinct_output_digests"] = json!(digests.len());
        j["cases_with_mostly_finite_outputs"] = json!(finite_cases);
        j["non_vacuity"] = json!(nonvacuous);
        j["pass"] = json!(ok);
        println!(
            "P={p}: cases {} words/pair {} owned~hipcc {} owned~pm {} A2~A1 {} pm~hipcc {} guards {} inputs {} nan {} -> {}",
            t.cases, t.words, t.mm_owned_hipcc, t.mm_owned_pm, t.mm_owned_aba, t.mm_pm_hipcc,
            t.guard_violations, t.input_modified, t.nan_words, if ok { "OK" } else { "FAIL" }
        );
        programs.push(
            json!({"p": p, "lower_ms": lower_ms, "census": owned.census.clone(),
            "queue_admission": format!("{:?}", owned.queue.admission()), "oracle": j}),
        );
        if p == 3 {
            // Negative controls on the dependent chain (P = 3).
            let neg = chain_negatives(gpu, &mut ctx, &reg.facts, &table, &s, &hip, &mut rng)?;
            all_ok &= neg["pass"] == json!(true);
            programs.last_mut().unwrap()["chain_negatives"] = neg;
        }
        drop(owned);
    }
    Ok((
        json!({"mode": "oracle", "device_arch": gpu.arch, "gfx1100_pci": pci, "seed": seed,
            "registration": reg.report, "registration_negatives": neg_reg, "programs": programs,
            "pass": all_ok}),
        all_ok,
    ))
}

/// Dropped dependence boundary: (1) blend authored before down (program order swapped), (2) the right
/// order with the down->blend boundary stripped from the hazard plan. Each either refuses at lowering
/// (the packet gate) or must mismatch the eager reference; both outcomes are recorded.
fn chain_negatives(
    gpu: &mut Gpu,
    ctx: &mut rdna_compute::railgun_window::RailgunLoweringContext,
    f: &Facts,
    table: &CacheTable,
    s: &Set,
    hip: &HipTensors,
    rng: &mut Rng,
) -> Result<Value, String> {
    let inputs = make_inputs(s.p, rng, [0; 6], -2);
    s.upload(gpu, &inputs)?;
    // The eager hipcc reference outputs for these inputs.
    s.poison_outputs(gpu, POISON[1])?;
    run_hipcc(gpu, hip)?;
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    let reference = read_outputs(gpu, s)?;
    let mut run_variant = |gpu: &mut Gpu,
                           name: &str,
                           order: [usize; 2],
                           edit: PlanEdit,
                           reps: usize|
     -> Result<Value, String> {
        let mut owned = match build_owned(gpu, ctx, f, table, s, order, ARCH, edit) {
            Ok(o) => o,
            Err(m) => {
                return Ok(
                    json!({"variant": name, "outcome": "refused_at_lowering", "message": m, "pass": true}),
                )
            }
        };
        let mut mm_runs = Vec::new();
        let mut submit_refused = None;
        for _ in 0..reps {
            // y and out start from the same poison each time: only the dependence decides the result.
            s.poison_outputs(gpu, POISON[0])?;
            gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
            match owned.submit() {
                Ok(_) => {}
                Err(m) => {
                    submit_refused = Some(m);
                    break;
                }
            }
            gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
            mm_runs.push(mismatch(s, &read_outputs(gpu, s)?, &reference));
        }
        let outcome = if submit_refused.is_some() {
            "refused_at_submit"
        } else if mm_runs.iter().all(|m| *m > 0) {
            "executed_and_mismatched_every_run"
        } else if mm_runs.iter().any(|m| *m > 0) {
            "executed_mismatch_sometimes"
        } else {
            "executed_and_matched_every_run"
        };
        Ok(
            json!({"variant": name, "outcome": outcome, "submit_refusal": submit_refused,
            "mismatched_words_per_run": mm_runs, "census": owned.census.clone(),
            // A swapped program mismatching is required; a stripped boundary that still matches proves no
            // boundary was needed for these runs only if it never mismatches, which fails the control.
            "pass": outcome != "executed_and_matched_every_run"}),
        )
    };
    let swapped = run_variant(
        gpu,
        "blend_before_down (program order swapped)",
        [1, 0],
        None,
        3,
    )?;
    let stripped = run_variant(
        gpu,
        "down_then_blend with the boundary stripped from the plan",
        [0, 1],
        Some(drop_boundary),
        40,
    )?;
    // wrong arch program: authored for gfx1201, lowered on this gfx1100 device
    let wrong_arch = match build_owned(gpu, ctx, f, table, s, [0, 1], "gfx1201", None) {
        Ok(_) => json!({"refused": false}),
        Err(m) => json!({"refused": true, "message": m}),
    };
    let pass = swapped["pass"] == json!(true)
        && stripped["pass"] == json!(true)
        && wrong_arch["refused"] == json!(true);
    Ok(
        json!({"swapped_order": swapped, "boundary_stripped": stripped,
        "program_authored_for_gfx1201_on_gfx1100": wrong_arch, "pass": pass}),
    )
}

// ───────────────────────────── timing ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    Hipcc,
    PmEager,
    Owned,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Hipcc => "eager_hipcc",
            Arm::PmEager => "eager_pm",
            Arm::Owned => "owned_pm",
        }
    }
}

struct TimedSet {
    set: Set,
    hip: HipTensors,
    dk: Vec<u8>,
    bk: Vec<u8>,
    /// `None` for the eager-only sets of the pipelined reference (no program, no queue).
    owned: Option<Owned>,
}

const ARMS_ABBA: [Arm; 6] = [
    Arm::Hipcc,
    Arm::PmEager,
    Arm::Owned,
    Arm::Owned,
    Arm::PmEager,
    Arm::Hipcc,
];
/// Bytes the cold flush writes (a device memset larger than the 96 MiB MALL plus L2).
const FLUSH_BYTES: usize = 512 << 20;

#[derive(Default)]
struct Series {
    /// Per-phase medians of the all-in wall (us).
    phase_median: Vec<f64>,
    all: Vec<f64>,
    pre: Vec<f64>,
    submit_return: Vec<f64>,
    wait: Vec<f64>,
    post: Vec<f64>,
    /// All-in samples per live program (index = set).
    by_set: Vec<Vec<f64>>,
}

fn pool(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.unit() * 0.125).collect()
}

fn fill_timed(gpu: &Gpu, s: &Set, idx: usize, pool: &[f32]) -> Result<(), String> {
    let slice = |n: usize, salt: usize| -> Vec<f32> {
        let at = (idx * 131 + salt * 7919) % (pool.len() - n);
        pool[at..at + n].to_vec()
    };
    for z in 0..s.p {
        s.w[z].write(gpu, &f32_bytes(&slice(DOWN_M * DOWN_K, 1 + z)))?;
        s.x[z].write(gpu, &f32_bytes(&slice(DOWN_K, 11 + z)))?;
        s.gw[z].write(gpu, &f32_bytes(&slice(UP_M * UP_K, 21 + z)))?;
        s.fw[z].write(gpu, &f32_bytes(&slice(UP_M * UP_K, 31 + z)))?;
        s.cur[z].write(gpu, &f32_bytes(&slice(UP_M, 41 + z)))?;
        s.msg[z].write(gpu, &f32_bytes(&slice(UP_M, 51 + z)))?;
    }
    Ok(())
}

/// One timed phase: `n` invocations over the live sets, each `pre-join + work + post-join`. With `flush`,
/// a device memset of [`FLUSH_BYTES`] and a join run before every invocation, outside the timed region,
/// so the weights are cold.
fn phase(
    gpu: &mut Gpu,
    sets: &mut [TimedSet],
    arm: Arm,
    n: usize,
    flush: Option<&DeviceBuffer>,
    sr: &mut Series,
) -> Result<(), String> {
    let mut lap = Vec::with_capacity(n);
    for it in 0..n {
        let ts = &mut sets[it % sets.len()];
        if let Some(f) = flush {
            gpu.hip
                .memset(f, (it & 0xff) as i32, FLUSH_BYTES)
                .map_err(|e| e.to_string())?;
            gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
        }
        let t0 = Instant::now();
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?; // HIP join before
        let t1 = Instant::now();
        let (mut sub, mut wait) = (0.0, 0.0);
        match arm {
            Arm::Hipcc => run_hipcc(gpu, &ts.hip)?,
            Arm::PmEager => run_pm_eager(gpu, &ts.set, &mut ts.dk, &mut ts.bk)?,
            Arm::Owned => {
                (sub, wait) = ts
                    .owned
                    .as_mut()
                    .ok_or("owned arm on a set without a program")?
                    .submit()?
            }
        }
        let t2 = Instant::now();
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?; // HIP join after
        let t3 = Instant::now();
        let all = (t3 - t0).as_secs_f64() * 1e6;
        lap.push(all);
        sr.all.push(all);
        let k = it % sets.len();
        if sr.by_set.len() <= k {
            sr.by_set.resize(sets.len(), Vec::new());
        }
        sr.by_set[k].push(all);
        sr.pre.push((t1 - t0).as_secs_f64() * 1e6);
        sr.post.push((t3 - t2).as_secs_f64() * 1e6);
        if arm == Arm::Owned {
            sr.submit_return.push(sub);
            sr.wait.push(wait);
        } else {
            sr.submit_return.push((t2 - t1).as_secs_f64() * 1e6);
        }
    }
    sr.phase_median.push(median(&lap));
    Ok(())
}

/// Eager reference with no sync between chains (graph-replay-like pipelining): `n` chains, one sync.
fn pipelined(gpu: &mut Gpu, sets: &mut [TimedSet], arm: Arm, n: usize) -> Result<f64, String> {
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    for it in 0..n {
        let ts = &mut sets[it % sets.len()];
        match arm {
            Arm::Hipcc => run_hipcc(gpu, &ts.hip)?,
            Arm::PmEager => run_pm_eager(gpu, &ts.set, &mut ts.dk, &mut ts.bk)?,
            Arm::Owned => unreachable!("owned submits block"),
        }
    }
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    Ok(t0.elapsed().as_secs_f64() * 1e6 / n as f64)
}

fn summarize(s: &Series) -> Value {
    let p50 = quantile(&s.all, 0.5);
    let slow = s.all.iter().filter(|x| **x > 3.0 * p50).count();
    json!({"all_in_us": {"mean_of_phase_medians": mean(&s.phase_median), "median_of_phase_medians": median(&s.phase_median),
            "phase_medians": s.phase_median, "p10": quantile(&s.all, 0.1), "p50": p50, "p90": quantile(&s.all, 0.9),
            "p95": quantile(&s.all, 0.95), "p99": quantile(&s.all, 0.99), "max": quantile(&s.all, 1.0),
            "mean_of_all_samples": mean(&s.all), "fraction_over_3x_p50": slow as f64 / s.all.len() as f64,
            "mean_of_samples_within_3x_p50": mean(&s.all.iter().copied().filter(|x| *x <= 3.0 * p50).collect::<Vec<_>>()),
            "per_live_program_fraction_over_3x_p50": s.by_set.iter().map(|v| v.iter().filter(|x| **x > 3.0 * p50).count() as f64 / v.len().max(1) as f64).collect::<Vec<_>>(),
            "n": s.all.len()},
        "pre_join_us_p50": quantile(&s.pre, 0.5), "work_submit_return_us_p50": quantile(&s.submit_return, 0.5),
        "completion_wait_us_p50": if s.wait.is_empty() { Value::Null } else { json!(quantile(&s.wait, 0.5)) },
        "post_join_us_p50": quantile(&s.post, 0.5)})
}

fn time_mode(gpu: &mut Gpu, root: &Root, seed: u64) -> Result<(Value, bool), String> {
    let env = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |s| s.parse().unwrap());
    // Live owned programs per P. Each lowering owns a hardware queue: more than ~8 programs cycled makes the
    // queue scheduler time-slice them (the `latency` mode measures it), so the timing keeps it small.
    let nsets = env("HILO_OWNED_NSETS", 6);
    let pipe_sets = env("HILO_OWNED_PIPE_SETS", 48);
    let n_hot = env("HILO_OWNED_N", 240);
    let n_cold = env("HILO_OWNED_N_COLD", 120);
    let blocks = env("HILO_OWNED_BLOCKS", 5);
    let reg = register(gpu, root)?;
    let table = CacheTable::for_arch(ARCH).ok_or("no gfx1100 cache table")?;
    let mut ctx = gpu.railgun_lowering_context()?;
    let mut rng = Rng(0x7131_0000_aa55 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let pool = pool(4_000_000, &mut rng);
    let flush = gpu
        .hip
        .malloc(FLUSH_BYTES)
        .map_err(|e| format!("flush buffer: {e}"))?;
    let mut report = Vec::new();
    let mut all_ok = true;
    // (p, owned sets, eager-only cold sets, lowering ms per program)
    let mut by_p: Vec<(usize, Vec<TimedSet>, Vec<TimedSet>, f64)> = Vec::new();
    for p in [3usize, 1] {
        let mk = |gpu: &mut Gpu,
                  i: usize,
                  owned: Option<&mut rdna_compute::railgun_window::RailgunLoweringContext>|
         -> Result<TimedSet, String> {
            let set = Set::new(gpu, p)?;
            fill_timed(gpu, &set, i, &pool)?;
            let hip = HipTensors::of(&set);
            let owned = match owned {
                Some(ctx) => Some(build_owned(
                    gpu,
                    ctx,
                    &reg.facts,
                    &table,
                    &set,
                    [0, 1],
                    ARCH,
                    None,
                )?),
                None => None,
            };
            let (dk, bk) = (set.down_kernarg(), set.blend_kernarg());
            Ok(TimedSet {
                set,
                hip,
                dk,
                bk,
                owned,
            })
        };
        let t_lower = Instant::now();
        let mut sets = Vec::new();
        for i in 0..nsets {
            sets.push(mk(gpu, i, Some(&mut ctx))?);
        }
        let lower_ms = t_lower.elapsed().as_secs_f64() * 1e3 / nsets as f64;
        let mut cold_sets = Vec::new();
        for i in 0..pipe_sets {
            cold_sets.push(mk(gpu, 100 + i, None)?);
        }
        println!("P={p}: {nsets} programs lowered ({lower_ms:.2} ms each incl. allocation and upload), {pipe_sets} eager-only cold sets");
        by_p.push((p, sets, cold_sets, lower_ms));
    }
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    // Warm-up: ~2 s of busy all-in invocations of every arm (hipcc JIT, first submits, clocks, caches).
    let warm_start = Instant::now();
    let mut sink = Series::default();
    while warm_start.elapsed().as_secs_f64() < 2.0 {
        for (_, sets, _, _) in by_p.iter_mut() {
            for arm in [Arm::Hipcc, Arm::PmEager, Arm::Owned] {
                phase(gpu, sets, arm, 60, None, &mut sink)?;
            }
        }
    }
    // ABBA over three arms (H P O O P H) per block, hot and cold, both P in every block.
    type Key = (usize, bool, &'static str);
    let mut series: std::collections::BTreeMap<Key, Series> = Default::default();
    let mut pipe: std::collections::BTreeMap<(usize, &'static str), Vec<f64>> = Default::default();
    for _ in 0..blocks {
        for (p, sets, cold_sets, _) in by_p.iter_mut() {
            for flushed in [false, true] {
                for arm in ARMS_ABBA {
                    let sr = series.entry((*p, flushed, arm.name())).or_default();
                    let n = if flushed { n_cold } else { n_hot };
                    phase(gpu, sets, arm, n, flushed.then_some(&flush), sr)?;
                }
            }
            for arm in [Arm::Hipcc, Arm::PmEager, Arm::PmEager, Arm::Hipcc] {
                let us = pipelined(gpu, cold_sets, arm, n_hot)?;
                pipe.entry((*p, arm.name())).or_default().push(us);
            }
        }
    }
    // Post-timing identity: the three arms still agree bitwise on the first and last live program.
    for (p, sets, _, lower_ms) in by_p.iter_mut() {
        let mut t = Tally::default();
        for k in [0usize, nsets - 1] {
            let ts = &mut sets[k];
            abba_case(
                gpu,
                &ts.set,
                &ts.hip,
                ts.owned.as_mut().expect("owned set"),
                &mut t,
                &format!("P{p} set {k}"),
                None,
            )?;
        }
        all_ok &= t.ok();
        let mut cells = Vec::new();
        for flushed in [false, true] {
            let get = |a: &'static str| &series[&(*p, flushed, a)];
            let arms: Value = ["eager_hipcc", "eager_pm", "owned_pm"]
                .iter()
                .map(|a| (a.to_string(), summarize(get(a))))
                .collect::<serde_json::Map<_, _>>()
                .into();
            let pm = mean(&get("eager_pm").phase_median);
            let hc = mean(&get("eager_hipcc").phase_median);
            let ow = mean(&get("owned_pm").phase_median);
            cells.push(json!({"weights": if flushed { "cold (512 MiB memset before every invocation)" } else { "hot" },
                "arms": arms,
                "all_in_mean_of_phase_medians_us": {"eager_hipcc": hc, "eager_pm": pm, "owned_pm": ow},
                "handoff_owned_minus_eager_pm_us": ow - pm,
                "owned_minus_eager_hipcc_us": ow - hc,
                "saving_vs_hipcc_pct": {"eager_pm": 100.0 * (1.0 - pm / hc), "owned_pm": 100.0 * (1.0 - ow / hc)}}));
            println!(
                "P={p} {}: all-in us  hipcc {hc:.2}  pm_eager {pm:.2}  owned {ow:.2}  (handoff owned-pm {:+.2} us, owned vs hipcc {:+.2} us)",
                if flushed { "cold" } else { "hot " },
                ow - pm,
                ow - hc
            );
        }
        let pipe_j: Value = pipe
            .iter()
            .filter(|((pp, _), _)| pp == p)
            .map(|((_, a), v)| {
                (
                    a.to_string(),
                    json!({"mean_us_per_chain": mean(v), "runs": v}),
                )
            })
            .collect::<serde_json::Map<_, _>>()
            .into();
        let (ph, pp_) = (
            mean(&pipe[&(*p, "eager_hipcc")]),
            mean(&pipe[&(*p, "eager_pm")]),
        );
        println!(
            "P={p} eager pipelined (no sync, {pipe_sets} cold sets): hipcc {ph:.2} pm {pp_:.2} us/chain ({:.1}% saving)",
            100.0 * (1.0 - pp_ / ph)
        );
        report.push(json!({"p": p, "live_programs": nsets, "lower_ms_per_program": *lower_ms, "cells": cells,
            "eager_pipelined_no_sync_cold_sets": pipe_j,
            "pipelined_saving_pct": 100.0 * (1.0 - pp_ / ph),
            "post_timing_identity": t.json()}));
    }
    Ok((
        json!({"mode": "time", "device_arch": gpu.arch, "seed": seed, "live_programs": nsets, "pipe_sets": pipe_sets,
            "invocations_per_phase": {"hot": n_hot, "cold": n_cold}, "blocks": blocks, "abba_order": "H P O O P H",
            "registration": reg.report, "results": report, "pass": all_ok}),
        all_ok,
    ))
}

/// Where the owned submit's wall goes: one program, submit-to-completion wall under different idle
/// gaps before the submit (spin gaps, with and without a HIP join, after an eager HIP chain).
fn latency_mode(gpu: &mut Gpu, root: &Root) -> Result<(Value, bool), String> {
    let reg = register(gpu, root)?;
    let table = CacheTable::for_arch(ARCH).ok_or("no gfx1100 cache table")?;
    let mut ctx = gpu.railgun_lowering_context()?;
    let mut rng = Rng(0x1a7e_0000_0001);
    let pool = pool(1_000_000, &mut rng);
    let mut out = Vec::new();
    for p in [3usize, 1] {
        let set = Set::new(gpu, p)?;
        fill_timed(gpu, &set, 0, &pool)?;
        let hip = HipTensors::of(&set);
        let mut owned = build_owned(gpu, &mut ctx, &reg.facts, &table, &set, [0, 1], ARCH, None)?;
        let spin = |us: f64| {
            let t = Instant::now();
            while t.elapsed().as_secs_f64() * 1e6 < us {
                std::hint::spin_loop();
            }
        };
        let mut one =
            |gpu: &mut Gpu, gap_us: f64, join: bool, eager_before: bool| -> Result<f64, String> {
                if eager_before {
                    run_hipcc(gpu, &hip)?;
                }
                if join {
                    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                }
                spin(gap_us);
                let t0 = Instant::now();
                owned.submit()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6)
            };
        for _ in 0..50 {
            one(gpu, 0.0, true, false)?;
        }
        let mut cells = Vec::new();
        for (name, gap, join, eager) in [
            ("back_to_back_no_join", 0.0, false, false),
            ("join_then_submit", 0.0, true, false),
            ("gap_20us", 20.0, false, false),
            ("gap_100us", 100.0, false, false),
            ("gap_300us", 300.0, false, false),
            ("gap_1000us", 1000.0, false, false),
            ("gap_3000us", 3000.0, false, false),
            ("after_eager_hipcc_chain_no_join", 0.0, false, true),
            ("after_eager_hipcc_chain_join", 0.0, true, true),
        ] {
            let mut v = Vec::new();
            for _ in 0..200 {
                v.push(one(gpu, gap, join, eager)?);
            }
            cells.push(json!({"cell": name, "gap_us": gap, "p10": quantile(&v, 0.1), "p50": quantile(&v, 0.5),
                "p90": quantile(&v, 0.9), "min": quantile(&v, 0.0), "max": quantile(&v, 1.0),
                "first_30": v.iter().take(30).map(|x| x.round()).collect::<Vec<_>>()}));
            println!(
                "P={p} {name}: p50 {:.1} us p10 {:.1} p90 {:.1}",
                quantile(&v, 0.5),
                quantile(&v, 0.1),
                quantile(&v, 0.9)
            );
        }
        out.push(json!({"p": p, "cells": cells}));
        drop(owned);
    }
    // Queue-count scaling: 48 live programs (P = 3), submits cycling over the first n of them.
    let mut scaling = Vec::new();
    {
        let mut live = Vec::new();
        for i in 0..48 {
            let set = Set::new(gpu, 3)?;
            fill_timed(gpu, &set, i, &pool)?;
            let owned = build_owned(gpu, &mut ctx, &reg.facts, &table, &set, [0, 1], ARCH, None)?;
            live.push((set, owned));
        }
        for n in [1usize, 2, 4, 6, 8, 9, 10, 12, 16, 48] {
            let mut v = Vec::new();
            for it in 0..(n * 2 + 240) {
                gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                let t0 = Instant::now();
                live[it % n].1.submit()?;
                if it >= n * 2 {
                    v.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
            println!(
                "cycle over {n} live programs: p50 {:.1} us p10 {:.1} p90 {:.1}",
                quantile(&v, 0.5),
                quantile(&v, 0.1),
                quantile(&v, 0.9)
            );
            scaling.push(json!({"programs_cycled": n, "p10": quantile(&v, 0.1), "p50": quantile(&v, 0.5), "p90": quantile(&v, 0.9)}));
        }
        // Per-program wake tail after cold-flush work: which of n live programs submit slowly (> 150 us).
        let flush_d = gpu
            .hip
            .malloc(FLUSH_BYTES)
            .map_err(|e| format!("flush buffer: {e}"))?;
        for n in [1usize, 2, 3, 6] {
            for kind in ["memset_512MiB_join", "idle_900us_join"] {
                let iters = (n * 40).max(120);
                let mut slow = vec![0usize; n];
                let mut count = vec![0usize; n];
                let mut v = Vec::new();
                for it in 0..iters {
                    let k = it % n;
                    if kind.starts_with("memset") {
                        gpu.hip
                            .memset(&flush_d, (it & 0xff) as i32, FLUSH_BYTES)
                            .map_err(|e| e.to_string())?;
                        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                    } else {
                        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                        let t = Instant::now();
                        while t.elapsed().as_secs_f64() < 900e-6 {
                            std::hint::spin_loop();
                        }
                    }
                    let t0 = Instant::now();
                    live[k].1.submit()?;
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    if it >= n * 2 {
                        count[k] += 1;
                        slow[k] += usize::from(us > 150.0);
                        v.push(us);
                    }
                }
                println!(
                    "wake diag n={n} {kind}: p50 {:.1} p90 {:.1} slow per program {slow:?} of {count:?}",
                    quantile(&v, 0.5),
                    quantile(&v, 0.9)
                );
                scaling.push(json!({"wake_diag_programs": n, "before_submit": kind, "p50": quantile(&v, 0.5),
                    "p90": quantile(&v, 0.9), "slow_over_150us_per_program": slow, "samples_per_program": count}));
            }
        }
    }
    // Hot vs cold weights, ONE live program per arm set: the all-in invocation (join + work + join), with a
    // 512 MiB device memset (evicts the MALL) before the join, or none.
    let mut cold = Vec::new();
    let flush = gpu
        .hip
        .malloc(512 << 20)
        .map_err(|e| format!("flush buffer: {e}"))?;
    for p in [3usize, 1] {
        let set = Set::new(gpu, p)?;
        fill_timed(gpu, &set, 0, &pool)?;
        let hip = HipTensors::of(&set);
        let owned = build_owned(gpu, &mut ctx, &reg.facts, &table, &set, [0, 1], ARCH, None)?;
        let (dk, bk) = (set.down_kernarg(), set.blend_kernarg());
        let mut ts = TimedSet {
            set,
            hip,
            dk,
            bk,
            owned: Some(owned),
        };
        for flushed in [false, true] {
            for arm in [
                Arm::Hipcc,
                Arm::PmEager,
                Arm::Owned,
                Arm::Owned,
                Arm::PmEager,
                Arm::Hipcc,
            ] {
                let mut v = Vec::new();
                for it in 0..130 {
                    if flushed {
                        gpu.hip
                            .memset(&flush, (it & 0xff) as i32, 512 << 20)
                            .map_err(|e| e.to_string())?;
                    }
                    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                    let t0 = Instant::now();
                    match arm {
                        Arm::Hipcc => run_hipcc(gpu, &ts.hip)?,
                        Arm::PmEager => run_pm_eager(gpu, &ts.set, &mut ts.dk, &mut ts.bk)?,
                        Arm::Owned => {
                            ts.owned.as_mut().expect("owned").submit()?;
                        }
                    }
                    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                    if it >= 30 {
                        v.push(t0.elapsed().as_secs_f64() * 1e6);
                    }
                }
                println!(
                    "P={p} {} {}: p50 {:.1} us (p10 {:.1}, p90 {:.1})",
                    arm.name(),
                    if flushed {
                        "cold(memset 512MiB)"
                    } else {
                        "hot"
                    },
                    quantile(&v, 0.5),
                    quantile(&v, 0.1),
                    quantile(&v, 0.9)
                );
                cold.push(
                    json!({"p": p, "arm": arm.name(), "cold": flushed, "p10": quantile(&v, 0.1),
                    "p50": quantile(&v, 0.5), "p90": quantile(&v, 0.9)}),
                );
            }
        }
    }
    Ok((
        json!({"mode": "latency", "results": out, "queue_count_scaling": scaling, "hot_cold_single_program": cold, "pass": true}),
        true,
    ))
}

// ───────────────────────────── main ─────────────────────────────

fn run(mode: &str, out: &str) -> Result<bool, String> {
    let mut gpu = Gpu::init().map_err(|e| format!("gpu init: {e}"))?;
    if gpu.arch != ARCH {
        return Err(format!(
            "device is {}; this example runs only on {ARCH}",
            gpu.arch
        ));
    }
    let root = Root::open()?;
    let seed: u64 = std::env::var("HILO_SEED")
        .ok()
        .map_or(1, |s| s.parse().unwrap());
    let (report, ok) = match mode {
        "oracle" => oracle(&mut gpu, &root, seed)?,
        "time" => time_mode(&mut gpu, &root, seed)?,
        "latency" => latency_mode(&mut gpu, &root)?,
        other => return Err(format!("mode {other:?}: oracle | time | latency")),
    };
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap())
        .map_err(|e| format!("{out}: {e}"))?;
    Ok(ok)
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: inkling2_hilo_owned_gfx1100 oracle|time|latency OUT.json");
        return std::process::ExitCode::from(2);
    }
    match run(&args[1], &args[2]) {
        Ok(true) => {
            println!("inkling2_hilo_owned_gfx1100 {}: PASS", args[1]);
            std::process::ExitCode::SUCCESS
        }
        Ok(false) => {
            println!("inkling2_hilo_owned_gfx1100 {}: FAIL", args[1]);
            std::process::ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("inkling2_hilo_owned_gfx1100: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
