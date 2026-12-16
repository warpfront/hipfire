// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Device side of the slice-0a harness: guarded allocations, the arms B (product eager funnel), E (raw-blob
//! eager reference), U (strict owned, one IB per token) and D (kill-sizing, same lowering at 0x380), and the
//! timed token bracket.

use std::time::Instant;

use hip_bridge::DeviceBuffer;
use railgun::kernel::{KernelProgram, LaunchRecord};
use rdna_compute::railgun_window::{
    HaloPmLease, HaloPmOutcome, HaloPmPrepareReceipt, HaloPmProducers, HaloPmRecipe, HaloVariant,
    PreparedHaloPmWindow,
};
use rdna_compute::{Gpu, ReplayLaunchBindings};
use serde_json::{json, Value};

use crate::fixture::*;
use crate::util::*;

// ───────────────────────────── guarded device buffers ─────────────────────────────

pub struct GBuf {
    pub buf: DeviceBuffer,
    pub bytes: usize,
    pub total: usize,
}

impl GBuf {
    pub fn new(gpu: &Gpu, bytes: usize) -> Result<Self, String> {
        let total = GUARD + bytes.div_ceil(256) * 256 + GUARD;
        let buf = gpu
            .hip
            .malloc(total)
            .map_err(|e| format!("malloc {total}: {e}"))?;
        let g = Self { buf, bytes, total };
        let guard = |n: usize| GUARD_WORD.to_le_bytes().repeat(n / 4);
        gpu.hip
            .memcpy_htod_offset(&g.buf, 0, &guard(GUARD))
            .map_err(|e| format!("guard: {e}"))?;
        gpu.hip
            .memcpy_htod_offset(&g.buf, GUARD + bytes, &guard(total - GUARD - bytes))
            .map_err(|e| format!("guard: {e}"))?;
        Ok(g)
    }
    pub fn ptr(&self) -> u64 {
        self.buf.as_ptr() as u64 + GUARD as u64
    }
    pub fn write(&self, gpu: &Gpu, data: &[u8]) -> Result<(), String> {
        assert_eq!(data.len(), self.bytes);
        gpu.hip
            .memcpy_htod_offset(&self.buf, GUARD, data)
            .map_err(|e| format!("upload: {e}"))
    }
    pub fn read(&self, gpu: &Gpu) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; self.bytes];
        gpu.hip
            .memcpy_dtoh_at(&mut v, &self.buf, GUARD)
            .map_err(|e| format!("readback: {e}"))?;
        Ok(v)
    }
    pub fn read_range(&self, gpu: &Gpu, at: usize, len: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; len];
        gpu.hip
            .memcpy_dtoh_at(&mut v, &self.buf, GUARD + at)
            .map_err(|e| format!("readback: {e}"))?;
        Ok(v)
    }
    /// Head and tail guard words differing from the guard word.
    pub fn guard_violations(&self, gpu: &Gpu) -> Result<usize, String> {
        let mut head = vec![0u8; GUARD];
        gpu.hip
            .memcpy_dtoh_at(&mut head, &self.buf, 0)
            .map_err(|e| e.to_string())?;
        let mut tail = vec![0u8; self.total - GUARD - self.bytes];
        gpu.hip
            .memcpy_dtoh_at(&mut tail, &self.buf, GUARD + self.bytes)
            .map_err(|e| e.to_string())?;
        Ok(words(&head)
            .chain(words(&tail))
            .filter(|w| *w != GUARD_WORD)
            .count())
    }
    /// First and last 4 KiB of the data region (read-only integrity probe).
    pub fn sample(&self, gpu: &Gpu) -> Result<Vec<u8>, String> {
        let n = 4096.min(self.bytes);
        let mut v = self.read_range(gpu, 0, n)?;
        v.extend(self.read_range(gpu, self.bytes - n, n)?);
        Ok(v)
    }
    pub fn free(self, gpu: &Gpu) {
        let _ = gpu.hip.free(self.buf);
    }
}

const TEMPLATE: usize = 136 * 7710;

/// `len` bytes of `fill` data: one seeded template of about 1 MiB, tiled (the data of a Proven kernel never
/// changes what it touches; only physical placement and size matter for the traffic).
fn tiled(fill: Fill, seed: u64, len: usize) -> Vec<u8> {
    if len <= TEMPLATE {
        return gen_fill(fill, seed, len);
    }
    let t = gen_fill(fill, seed, TEMPLATE);
    let mut out = Vec::with_capacity(len);
    while out.len() + TEMPLATE <= len {
        out.extend_from_slice(&t);
    }
    out.extend_from_slice(&t[..len - out.len()]);
    out
}

pub struct Allocs {
    pub bufs: Vec<GBuf>,
    pub bases: Bases,
    /// First/last-bytes samples of the read-only allocations after upload.
    pub samples: Vec<Option<Vec<u8>>>,
}

impl Allocs {
    pub fn new(gpu: &Gpu, lay: &Layout, meta: &Meta, arena: Option<&[u8]>) -> Result<Self, String> {
        let mut bufs = Vec::new();
        for s in &lay.specs {
            bufs.push(GBuf::new(gpu, s.bytes)?);
        }
        let bases = bufs.iter().map(GBuf::ptr).collect();
        let mut a = Self {
            bufs,
            bases,
            samples: Vec::new(),
        };
        a.upload(gpu, lay, meta, arena, false)?;
        a.samples = (0..lay.specs.len())
            .map(|i| {
                if lay.specs[i].mutable {
                    Ok(None)
                } else {
                    a.bufs[i].sample(gpu).map(Some)
                }
            })
            .collect::<Result<_, String>>()?;
        Ok(a)
    }
    fn upload(
        &mut self,
        gpu: &Gpu,
        lay: &Layout,
        meta: &Meta,
        arena: Option<&[u8]>,
        only_mutable: bool,
    ) -> Result<(), String> {
        for (id, s) in lay.specs.iter().enumerate() {
            if only_mutable && !s.mutable {
                continue;
            }
            let data = if id == 0 {
                initial_image(lay, 0, meta, arena)
            } else {
                tiled(s.fill, s.seed, s.bytes)
            };
            self.bufs[id].write(gpu, &data)?;
        }
        Ok(())
    }
    /// Reset every mutable allocation to its initial image.
    pub fn reset(
        &mut self,
        gpu: &Gpu,
        lay: &Layout,
        meta: &Meta,
        arena: Option<&[u8]>,
    ) -> Result<(), String> {
        self.upload(gpu, lay, meta, arena, true)?;
        gpu.hip.device_synchronize().map_err(|e| e.to_string())
    }
    pub fn arena(&self) -> &GBuf {
        &self.bufs[0]
    }
    pub fn weight_bytes(&self, lay: &Layout) -> usize {
        lay.specs
            .iter()
            .filter(|s| !s.mutable)
            .map(|s| s.bytes)
            .sum()
    }
    pub fn free(self, gpu: &Gpu) {
        for b in self.bufs {
            b.free(gpu);
        }
    }
}

/// The whole mutable state, data regions only.
pub fn snapshot(gpu: &Gpu, a: &Allocs, lay: &Layout) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    for (id, s) in lay.specs.iter().enumerate() {
        if s.mutable {
            out.push(a.bufs[id].read(gpu)?);
        }
    }
    Ok(out)
}

/// Mismatching 32-bit words between two snapshots, with the labels of the first differing allocations.
pub fn diff_snapshots(lay: &Layout, a: &[Vec<u8>], b: &[Vec<u8>]) -> (usize, Vec<String>) {
    let labels: Vec<String> = lay
        .specs
        .iter()
        .filter(|s| s.mutable)
        .map(|s| s.label.clone())
        .collect();
    let mut total = 0usize;
    let mut first = Vec::new();
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let n = x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count();
        total += n;
        if n > 0 && first.len() < 6 {
            first.push(format!(
                "{}#{i}: {n} words",
                labels.get(i).cloned().unwrap_or_default()
            ));
        }
    }
    (total, first)
}

pub struct Guards {
    pub guard_violations: usize,
    pub readonly_modified: usize,
}

pub fn check_guards(gpu: &Gpu, al: &Allocs) -> Result<Guards, String> {
    let mut g = Guards {
        guard_violations: 0,
        readonly_modified: 0,
    };
    for (id, b) in al.bufs.iter().enumerate() {
        g.guard_violations += b.guard_violations(gpu)?;
        if let Some(want) = &al.samples[id] {
            if &b.sample(gpu)? != want {
                g.readonly_modified += 1;
            }
        }
    }
    Ok(g)
}

// ───────────────────────────── eager arms ─────────────────────────────

/// Arm B: the product eager launch path. Typed sites go through the `kernelParams` funnel
/// (`launch_maybe_blob`, the function every typed launcher of the decode body ends in); the sites the product
/// launches through `launch_blob_recorded` (the mix PM twins) use that function. No synchronization.
pub fn run_b(gpu: &mut Gpu, fin: &mut [FinalNode]) -> Result<(), String> {
    for f in fin.iter_mut() {
        match f.launcher {
            Launcher::Typed => gpu
                .lab_launch_funnel(&f.sym, f.grid, f.block, f.lds, &f.ka, &f.args)
                .map_err(|e| format!("B {}: {e}", f.sym))?,
            Launcher::Blob => gpu
                .launch_blob_recorded(
                    &f.sym,
                    f.grid,
                    f.block,
                    f.lds,
                    &mut f.ka,
                    ReplayLaunchBindings::NONE,
                )
                .map_err(|e| format!("B {}: {e}", f.sym))?,
        }
    }
    Ok(())
}

/// Arm E: the independent eager reference, a raw-blob loop over the same nodes (correctness only).
pub fn run_e(gpu: &Gpu, fin: &[FinalNode]) -> Result<(), String> {
    for f in fin {
        let mut ka = f.ka.clone();
        gpu.launch_kernel_blob(&f.sym, f.grid, f.block, f.lds, &mut ka)
            .map_err(|e| format!("E {}: {e}", f.sym))?;
    }
    gpu.hip.device_synchronize().map_err(|e| e.to_string())
}

// ───────────────────────────── owned arms ─────────────────────────────

pub struct Prog {
    win: Option<PreparedHaloPmWindow>,
    gens: Vec<u64>,
    pub variant: HaloVariant,
    pub lower_ms: f64,
}

/// Per-invocation costs of one owned replay, microseconds.
#[derive(Clone, Copy, Default)]
pub struct OwnedTiming {
    pub stream_join: f64,
    pub device_sync: f64,
    pub publish_wait: f64,
}

pub fn author_program(records: &[LaunchRecord]) -> Result<KernelProgram, String> {
    let program = railgun::kernel::author(ARCH, records);
    for (i, n) in program.nodes.iter().enumerate() {
        if !n.lowering.is_pm4() {
            return Err(format!(
                "node {i} {} is not certified PM4: {:?}",
                n.symbol, n.lowering
            ));
        }
    }
    Ok(program)
}

impl Prog {
    pub fn receipt(&self) -> &HaloPmPrepareReceipt {
        self.win.as_ref().expect("prepared window").receipt()
    }

    /// One blocking owned invocation: producers joined (stream, then device), IB published, checked wait.
    /// Any outcome but `Completed` ends the run: a `Quarantined` outcome leaves the process through the
    /// owner's quarantined exit (records, leaks, exits), never through unwinding.
    pub fn submit(&mut self, gpu: &mut Gpu) -> Result<OwnedTiming, String> {
        let mut consumer = |_: &mut Gpu| Ok(());
        let outcome = {
            let win = self.win.as_mut().ok_or("owner released")?;
            // SAFETY: every allocation the program names is a live same-device HIP allocation held by `Allocs`
            // (freed only after this owner is dropped) and nothing else accesses it during the call.
            unsafe {
                win.replay_joined(
                    gpu,
                    &self.gens,
                    HaloPmProducers::OnCurrentStream,
                    &mut consumer,
                )
            }
        };
        match outcome {
            HaloPmOutcome::Completed(r) => Ok(OwnedTiming {
                stream_join: r.timing.stream_join.as_secs_f64() * 1e6,
                device_sync: r.timing.device_sync.as_secs_f64() * 1e6,
                publish_wait: r.timing.publish_wait.as_secs_f64() * 1e6,
            }),
            HaloPmOutcome::Quarantined(rec) => {
                eprintln!("halo0a: QUARANTINED {rec:?}");
                let win = self.win.take().expect("window");
                let path = std::env::var("HALO0A_QUARANTINE_RECORD")
                    .unwrap_or_else(|_| "halo0a-quarantine.json".to_owned());
                win.exit_quarantined(std::path::Path::new(&path), Box::new(()))
            }
            HaloPmOutcome::DeclinedUntouched { phase, reason } => {
                Err(format!("owned replay declined at {phase:?}: {reason}"))
            }
            HaloPmOutcome::FailedRetired { phase, reason } => Err(format!(
                "owned replay failed (retired) at {phase:?}: {reason}"
            )),
        }
    }
}

/// Prepare an owned program: the strict arm U (`Strict`) or the kill-sizing arm D (`InterNodeKill`).
pub fn prepare(
    gpu: &mut Gpu,
    records: &[LaunchRecord],
    variant: HaloVariant,
) -> Result<Prog, String> {
    let t = Instant::now();
    let program = author_program(records)?;
    let leases: Vec<HaloPmLease> = program
        .resources
        .iter()
        .map(|b| HaloPmLease {
            allocation: *b,
            generation: 1,
        })
        .collect();
    let gens = vec![1u64; leases.len()];
    let recipe = HaloPmRecipe { program, leases };
    // SAFETY: as `Prog::submit`; the allocations outlive the returned owner.
    let win = unsafe { gpu.prepare_halo_pm_window_variant(recipe, variant)? };
    Ok(Prog {
        win: Some(win),
        gens,
        variant,
        lower_ms: t.elapsed().as_secs_f64() * 1e3,
    })
}

pub fn census_json(p: &Prog) -> Value {
    let r = p.receipt();
    json!({"variant": format!("{:?}", p.variant), "dispatches": r.dispatches, "partial_flushes": r.partial_flushes,
        "system_acquires": r.system_acquires, "inter_node_acquires": r.inter_node_acquires,
        "register_runs": r.register_runs, "ib_dwords": r.ib_dwords, "ib_bytes": r.ib_bytes,
        "ib_sha256": r.ib_sha256, "normalized_ib_sha256": r.normalized_ib_sha256,
        "boundaries_required": r.boundaries.iter().filter(|b| **b).count(),
        "rung_dwords": r.rung_dwords.iter().map(|(n, d, c)| json!({"rung": n,
            "dwords": d.iter().map(|x| format!("{x:#010x}")).collect::<Vec<_>>(), "count": c})).collect::<Vec<_>>(),
        "kernarg_device_local": r.kernarg_device_local.iter().filter(|b| **b).count(),
        "lower_ms": p.lower_ms})
}

// ───────────────────────────── the token bracket ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arm {
    B,
    U,
    D,
}

#[derive(Default, Clone)]
pub struct Series {
    pub wall: Vec<f64>,
    pub run: Vec<f64>,
    pub stage: Vec<f64>,
    pub d2h: Vec<f64>,
    pub stream_join: Vec<f64>,
    pub device_sync: Vec<f64>,
    pub publish_wait: Vec<f64>,
    pub phase_median: Vec<f64>,
}

pub struct Bracket<'a> {
    pub arena: &'a GBuf,
    pub stage_off: usize,
    pub stage: &'a [u8],
    pub logits_off: usize,
    pub flush: Option<&'a DeviceBuffer>,
}

pub struct Rig<'a> {
    pub fin: &'a mut Vec<FinalNode>,
    pub u: Option<Prog>,
    pub d: Option<Prog>,
}

/// One token: real stage H2D, the arm, real logits D2H. The gap is spun after the sample.
pub fn token(
    gpu: &mut Gpu,
    br: &Bracket<'_>,
    logits: &mut [u8],
    arm: Arm,
    rig: &mut Rig<'_>,
    it: usize,
    gap_us: f64,
    sr: &mut Series,
) -> Result<(), String> {
    if let Some(f) = br.flush {
        gpu.hip
            .memset(f, (it & 0xff) as i32, 512 << 20)
            .map_err(|e| e.to_string())?;
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    }
    let t0 = Instant::now();
    gpu.hip
        .memcpy_htod_offset(&br.arena.buf, GUARD + br.stage_off, br.stage)
        .map_err(|e| format!("stage: {e}"))?;
    let t1 = Instant::now();
    let mut ot = OwnedTiming::default();
    match arm {
        Arm::B => run_b(gpu, rig.fin)?,
        Arm::U => ot = rig.u.as_mut().ok_or("no U program")?.submit(gpu)?,
        Arm::D => ot = rig.d.as_mut().ok_or("no D program")?.submit(gpu)?,
    }
    let t2 = Instant::now();
    gpu.hip
        .memcpy_dtoh_at(logits, &br.arena.buf, GUARD + br.logits_off)
        .map_err(|e| format!("logits: {e}"))?;
    let t3 = Instant::now();
    sr.wall.push(us(t0, t3));
    sr.stage.push(us(t0, t1));
    sr.run.push(us(t1, t2));
    sr.d2h.push(us(t2, t3));
    if arm != Arm::B {
        sr.stream_join.push(ot.stream_join);
        sr.device_sync.push(ot.device_sync);
        sr.publish_wait.push(ot.publish_wait);
    }
    spin(gap_us);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn phase(
    gpu: &mut Gpu,
    br: &Bracket<'_>,
    logits: &mut [u8],
    arm: Arm,
    rig: &mut Rig<'_>,
    n: usize,
    gap_us: f64,
    sr: &mut Series,
) -> Result<(), String> {
    let before = sr.wall.len();
    for it in 0..n {
        token(gpu, br, logits, arm, rig, it, gap_us, sr)?;
    }
    sr.phase_median.push(quantile(&sr.wall[before..], 0.5));
    Ok(())
}

pub fn series_json(s: &Series) -> Value {
    let opt = |v: &[f64]| {
        if v.is_empty() {
            Value::Null
        } else {
            json!(quantile(v, 0.5))
        }
    };
    json!({"wall_us": stats(&s.wall), "tokens_us": s.wall, "run_us_p50": opt(&s.run), "stage_us_p50": opt(&s.stage),
        "d2h_us_p50": opt(&s.d2h), "stream_join_us_p50": opt(&s.stream_join),
        "device_sync_us_p50": opt(&s.device_sync), "publish_wait_us_p50": opt(&s.publish_wait),
        "phase_medians_us": s.phase_median})
}
