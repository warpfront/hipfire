// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (any of gfx1201 / gfx1100 / gfx1151) for the Inkling-2
//! full-attention τ epilogue (LONGCTX-PLAN §1, §5.1 item 1):
//!
//! * `Gpu::inkling2_fz_attn_post` (multirow blocks straddling the floor) and
//!   `Gpu::inkling2_fz_attn_post_decode` (device position): with the τ table,
//!   every clipped Q / Rel element of a row below the floor is byte-identical
//!   to the τ-less launch, and every element at or past it is exactly the F32
//!   product of the τ-less clipped value and the CPU τ of its row. K/V (F32 and
//!   F16 stores) and the conv state never change.
//! * `Gpu::inkling2_l2_clip_rows_tau_f32`: τ 1.0 is the plain clip bit for bit;
//!   any other τ is the plain clip times τ.
//! * Planted faults each fail a specific check: a table one row off, τ on Q
//!   only, a position past the table (NaN), and the real 8192 floor values.
//!
//! `#[ignore]`d: needs a card. Run through the GPU fabric, one thread:
//!
//!   cargo test -p rdna-compute --release --test inkling2_tau_hw -- --ignored --nocapture --test-threads=1

use std::ffi::c_void;

use rdna_compute::inkling2_fuse_post::{
    FzKv16, Inkling2DecodeAddr, Inkling2FzAttnPost, Inkling2Tau,
};
use rdna_compute::{Gpu, GpuTensor};

const H: usize = 24;
const KVH: usize = 8;
const D: usize = 128;
const NREL: usize = 16;
const STRIDE: usize = 6656;
const EKV: usize = KVH * D;
const DYN_LD: usize = KVH * 4;
const QK_CLIP: f32 = 4.0;
const REL_CLIP: f32 = 1.5;
const ALPHA: f32 = 0.1;

/// `hipfire_arch_inkling2::oracle::tau`, verbatim (no crate dependency).
fn tau(pos: usize, floor: usize, alpha: f32) -> f32 {
    let ratio = ((pos + 1) as f64 / floor as f64).max(1.0);
    1.0 + alpha * ratio.ln() as f32
}

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 32) as u32 as f32 / 4294967296.0) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

fn card() -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if !["gfx1201", "gfx1100", "gfx1151"].contains(&gpu.arch.as_str()) {
        eprintln!("skip: {}", gpu.arch);
        return None;
    }
    Some(gpu)
}

fn up(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload")
}

fn down(gpu: &mut Gpu, t: &GpuTensor) -> Vec<f32> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_f32(t).expect("dtoh")
}

fn bytes(gpu: &mut Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_raw_bytes(t).expect("dtoh")
}

/// Shared read-only operands of a visit (Q/Rel get re-uploaded per arm).
struct Fx {
    rows: usize,
    q0: Vec<f32>,
    rel0: Vec<f32>,
    state0: Vec<f32>,
    q_scale: GpuTensor,
    rel_scale: GpuTensor,
    k_raw: GpuTensor,
    v_raw: GpuTensor,
    k_sw: GpuTensor,
    v_sw: GpuTensor,
    dyn_k: GpuTensor,
    dyn_v: GpuTensor,
}

/// One launch's mutable outputs.
struct Out {
    q: GpuTensor,
    rel: GpuTensor,
    state: GpuTensor,
    k32: Option<GpuTensor>,
    v32: Option<GpuTensor>,
    kp: Vec<GpuTensor>,
    vp: Vec<GpuTensor>,
}

impl Fx {
    fn new(gpu: &mut Gpu, rows: usize, seed: u64) -> Self {
        let mut r = Lcg(seed);
        // Large magnitudes so the clip binds on most heads; a few tiny rows
        // stay unclipped (factor 1).
        let mut q0 = r.vec(rows * H * D, 3.0);
        let mut rel0 = r.vec(rows * H * NREL, 2.0);
        q0[5] = -0.0;
        rel0[7] = -0.0;
        for x in &mut q0[D..2 * D] {
            *x *= 1e-3;
        }
        let state0 = r.vec(3 * STRIDE, 1.0);
        let q_scale = r.vec(H * D, 1.5);
        let rel_scale = r.vec(H * NREL, 1.5);
        let k_raw = r.vec(rows * EKV, 2.0);
        let v_raw = r.vec(rows * EKV, 2.0);
        let k_sw = r.vec(4 * EKV, 0.5);
        let v_sw = r.vec(4 * EKV, 0.5);
        let dyn_k = r.vec(rows * DYN_LD, 0.5);
        let dyn_v = r.vec(rows * DYN_LD, 0.5);
        Self {
            rows,
            q0,
            rel0,
            state0,
            q_scale: up(gpu, &q_scale),
            rel_scale: up(gpu, &rel_scale),
            k_raw: up(gpu, &k_raw),
            v_raw: up(gpu, &v_raw),
            k_sw: up(gpu, &k_sw),
            v_sw: up(gpu, &v_sw),
            dyn_k: up(gpu, &dyn_k),
            dyn_v: up(gpu, &dyn_v),
        }
    }

    fn out(&self, gpu: &mut Gpu, ring: Option<usize>) -> Out {
        let planes = |gpu: &mut Gpu, n: usize| -> Vec<GpuTensor> {
            (0..KVH)
                .map(|_| gpu.upload_raw(&vec![0u8; n * D * 2], &[n * D * 2]).unwrap())
                .collect()
        };
        let (kp, vp, k32, v32) = match ring {
            Some(n) => (planes(gpu, n), planes(gpu, n), None, None),
            None => (
                planes(gpu, self.rows),
                planes(gpu, self.rows),
                Some(up(gpu, &vec![0.0; self.rows * EKV])),
                Some(up(gpu, &vec![0.0; self.rows * EKV])),
            ),
        };
        Out {
            q: up(gpu, &self.q0),
            rel: up(gpu, &self.rel0),
            state: up(gpu, &self.state0),
            k32,
            v32,
            kp,
            vp,
        }
    }

    fn args<'a>(
        &'a self,
        o: &'a Out,
        tau: Option<Inkling2Tau<'a>>,
        pos0: usize,
        decode: bool,
    ) -> Inkling2FzAttnPost<'a> {
        let ptrs = |v: &[GpuTensor]| -> [*const c_void; 8] {
            std::array::from_fn(|h| v[h].buf.as_ptr() as *const c_void)
        };
        Inkling2FzAttnPost {
            q: &o.q,
            q_scale: &self.q_scale,
            qk_clip: QK_CLIP,
            rel: &o.rel,
            rel_scale: &self.rel_scale,
            rel_clip: REL_CLIP,
            k_raw: &self.k_raw,
            v_raw: &self.v_raw,
            k_sw: &self.k_sw,
            v_sw: &self.v_sw,
            dyn_kv: Some((&self.dyn_k, &self.dyn_v, DYN_LD)),
            conv_scale: 1.0 / 3.0,
            state: &o.state,
            state_stride: STRIDE,
            k_off: 0,
            v_off: EKV,
            state_update: decode,
            v_eps: 1e-6,
            k_f32: o.k32.as_ref(),
            v_f32: o.v32.as_ref(),
            kv16: Some(FzKv16 {
                k: ptrs(&o.kp),
                v: ptrs(&o.vp),
                row_ld: if decode { 0 } else { D },
            }),
            rows: self.rows,
            nh: H,
            nkv: KVH,
            tau,
            pos0,
        }
    }
}

/// Every non-Q/Rel output byte of `a` and `b` is equal.
fn same_kv(gpu: &mut Gpu, a: &Out, b: &Out, ctx: &str) {
    assert_eq!(
        bytes(gpu, &a.state),
        bytes(gpu, &b.state),
        "{ctx}: conv state"
    );
    for (x, y) in [(&a.k32, &b.k32), (&a.v32, &b.v32)] {
        if let (Some(x), Some(y)) = (x, y) {
            assert_eq!(bytes(gpu, x), bytes(gpu, y), "{ctx}: F32 K/V");
        }
    }
    for (x, y) in a.kp.iter().zip(&b.kp).chain(a.vp.iter().zip(&b.vp)) {
        assert_eq!(bytes(gpu, x), bytes(gpu, y), "{ctx}: F16 K/V plane");
    }
}

/// Row `b` (absolute `pos0 + b`) of `scaled` vs `plain`: identical bytes below
/// `floor`, else `plain * want(p)` bit for bit. `want` returns the expected τ.
fn check_rows(
    plain: &[f32],
    scaled: &[f32],
    width: usize,
    rows: usize,
    pos_of: impl Fn(usize) -> usize,
    floor: usize,
    want: impl Fn(usize) -> f32,
    ctx: &str,
) -> Result<(), String> {
    for b in 0..rows {
        let p = pos_of(b);
        let t = want(p);
        for i in 0..width {
            let (x, y) = (plain[b * width + i], scaled[b * width + i]);
            let e = if p < floor { x } else { x * t };
            if e.to_bits() != y.to_bits() {
                return Err(format!(
                    "{ctx}: row {b} pos {p} elem {i}: got {y:e} ({:#x}) want {e:e} ({:#x}) plain {x:e}",
                    y.to_bits(),
                    e.to_bits()
                ));
            }
        }
    }
    Ok(())
}

fn table(gpu: &mut Gpu, floor: usize, len: usize, shift: usize) -> GpuTensor {
    let v: Vec<f32> = (0..len)
        .map(|i| tau(floor + i + shift, floor, ALPHA))
        .collect();
    up(gpu, &v)
}

/// Multirow block at `pos0`: τ-less vs τ launches.
fn block_case(gpu: &mut Gpu, fx: &Fx, floor: usize, len: usize, pos0: usize) {
    let ctx = format!("block floor {floor} pos0 {pos0} rows {}", fx.rows);
    let tab = table(gpu, floor, len, 0);
    let plain = fx.out(gpu, None);
    gpu.inkling2_fz_attn_post(&fx.args(&plain, None, pos0, false))
        .expect("plain");
    let sc = fx.out(gpu, None);
    let t = Inkling2Tau {
        table: &tab,
        floor: floor as u32,
    };
    gpu.inkling2_fz_attn_post(&fx.args(&sc, Some(t), pos0, false))
        .expect("tau");
    same_kv(gpu, &plain, &sc, &ctx);
    let w = |p: usize| tau(p, floor, ALPHA);
    let (qa, qb) = (down(gpu, &plain.q), down(gpu, &sc.q));
    let (ra, rb) = (down(gpu, &plain.rel), down(gpu, &sc.rel));
    check_rows(
        &qa,
        &qb,
        H * D,
        fx.rows,
        |b| pos0 + b,
        floor,
        w,
        &format!("{ctx} Q"),
    )
    .unwrap();
    check_rows(
        &ra,
        &rb,
        H * NREL,
        fx.rows,
        |b| pos0 + b,
        floor,
        w,
        &format!("{ctx} Rel"),
    )
    .unwrap();
    // Non-trivial: some row past the floor really changed.
    if pos0 + fx.rows > floor {
        assert_ne!(qa, qb, "{ctx}: τ had no effect");
        assert_ne!(ra, rb, "{ctx}: τ had no effect on Rel");
    }
    eprintln!("ok {ctx}");
}

/// Singleton decode at device position `pos` (ring slot `pos % ring`).
fn decode_case(gpu: &mut Gpu, fx: &Fx, floor: usize, len: usize, pos: usize) {
    let ring = 64;
    let ctx = format!("decode floor {floor} pos {pos}");
    let tab = table(gpu, floor, len, 0);
    let dpos = gpu
        .upload_raw(&(pos as u32).to_le_bytes(), &[4])
        .expect("pos");
    let addr = || Inkling2DecodeAddr {
        pos: &dpos,
        ring_rows: ring as u32,
    };
    let plain = fx.out(gpu, Some(ring));
    gpu.inkling2_fz_attn_post_decode(&fx.args(&plain, None, 0, true), addr())
        .expect("plain");
    let sc = fx.out(gpu, Some(ring));
    let t = Inkling2Tau {
        table: &tab,
        floor: floor as u32,
    };
    // pos0 deliberately wrong: the decode kernel must read the device word.
    gpu.inkling2_fz_attn_post_decode(&fx.args(&sc, Some(t), 0, true), addr())
        .expect("tau");
    same_kv(gpu, &plain, &sc, &ctx);
    let w = |p: usize| tau(p, floor, ALPHA);
    let (qa, qb) = (down(gpu, &plain.q), down(gpu, &sc.q));
    let (ra, rb) = (down(gpu, &plain.rel), down(gpu, &sc.rel));
    check_rows(&qa, &qb, H * D, 1, |_| pos, floor, w, &format!("{ctx} Q")).unwrap();
    check_rows(
        &ra,
        &rb,
        H * NREL,
        1,
        |_| pos,
        floor,
        w,
        &format!("{ctx} Rel"),
    )
    .unwrap();
    gpu.free_tensor(dpos).unwrap();
    eprintln!("ok {ctx}");
}

#[test]
#[ignore = "requires gfx1201, gfx1100 or gfx1151"]
fn fused_post_tau_is_clip_times_cpu_tau() {
    let Some(mut gpu) = card() else { return };
    let g = &mut gpu;
    // Real floor: blocks entirely below, straddling 8191|8192, and past it;
    // a non-multiple-of-64 tail.
    let fx = Fx::new(g, 64, 1);
    for pos0 in [0, 8192 - 64, 8192 - 37, 8192, 16383 - 10, 32767 - 63] {
        block_case(g, &fx, 8192, 32768 - 8192, pos0);
    }
    let fx = Fx::new(g, 13, 2);
    block_case(g, &fx, 8192, 32768 - 8192, 8185);
    // Tiny-floor fixture: rows at and around floor 8.
    let fx = Fx::new(g, 40, 3);
    block_case(g, &fx, 8, 64, 0);
    let fx = Fx::new(g, 1, 4);
    for pos in [0, 8190, 8191, 8192, 8193, 8194, 16383, 32767] {
        decode_case(g, &fx, 8192, 32768 - 8192, pos);
    }
    for pos in [6, 7, 8, 9, 63] {
        decode_case(g, &fx, 8, 64, pos);
    }
}

/// Planted faults (§5.1 item 1): each must be caught.
#[test]
#[ignore = "requires gfx1201, gfx1100 or gfx1151"]
fn fused_post_tau_planted_faults_fail() {
    let Some(mut gpu) = card() else { return };
    let g = &mut gpu;
    let floor = 8192;
    let fx = Fx::new(g, 8, 5);
    let pos0 = 8190; // rows 8190..8197
    let plain = fx.out(g, None);
    g.inkling2_fz_attn_post(&fx.args(&plain, None, pos0, false))
        .unwrap();
    let (qa, ra) = (down(g, &plain.q), down(g, &plain.rel));
    let w = |p: usize| tau(p, floor, ALPHA);
    // (1) Table one row off: entry i holds τ(floor + i + 1).
    let off = table(g, floor, 64, 1);
    let o = fx.out(g, None);
    let t = Inkling2Tau {
        table: &off,
        floor: floor as u32,
    };
    g.inkling2_fz_attn_post(&fx.args(&o, Some(t), pos0, false))
        .unwrap();
    let qb = down(g, &o.q);
    assert!(
        check_rows(&qa, &qb, H * D, 8, |b| pos0 + b, floor, w, "off-by-one").is_err(),
        "off-by-one table not caught"
    );
    // (2) Floor off by one (row 8191 scaled by τ(8191)=1 is invisible; use
    // floor 8191 with the true table: row 8191 then reads τ(8192)).
    let good = table(g, floor, 64, 0);
    let o2 = fx.out(g, None);
    let t = Inkling2Tau {
        table: &good,
        floor: floor as u32 - 1,
    };
    g.inkling2_fz_attn_post(&fx.args(&o2, Some(t), pos0, false))
        .unwrap();
    let qb = down(g, &o2.q);
    assert!(
        check_rows(&qa, &qb, H * D, 8, |b| pos0 + b, floor, w, "floor-1").is_err(),
        "floor off-by-one not caught"
    );
    // (3) Q-only τ (Rel left plain): the Rel check of the true run must reject
    // the plain Rel past the floor.
    assert!(
        check_rows(&ra, &ra, H * NREL, 8, |b| pos0 + b, floor, w, "rel-omitted").is_err(),
        "omitted Rel τ not caught"
    );
    // (4) Position past the table: NaN, never a silent unit τ (decode; the
    // multirow launcher refuses it on the host).
    let short = table(g, floor, 4, 0);
    let o3 = fx.out(g, None);
    let t = Inkling2Tau {
        table: &short,
        floor: floor as u32,
    };
    assert!(
        g.inkling2_fz_attn_post(&fx.args(&o3, Some(t), pos0, false))
            .is_err(),
        "host must refuse rows past the table"
    );
    let fx1 = Fx::new(g, 1, 6);
    let dpos = g.upload_raw(&8200u32.to_le_bytes(), &[4]).unwrap();
    let o4 = fx1.out(g, Some(64));
    g.inkling2_fz_attn_post_decode(
        &fx1.args(&o4, Some(t), 0, true),
        Inkling2DecodeAddr {
            pos: &dpos,
            ring_rows: 64,
        },
    )
    .unwrap();
    let q4 = down(g, &o4.q);
    assert!(
        q4.iter().all(|x| x.is_nan()),
        "past-table decode row must be NaN"
    );
    // (5) Real floor values (zero-based p), as plan §1 lists them.
    for (p, want) in [
        (8190usize, 1.0f64),
        (8191, 1.0),
        (8192, 1.0000121593),
        (8193, 1.0000244379),
        (16383, 1.0693147182),
        (32767, 1.1386294365),
        (131071, 1.2772588730),
        (1048575, 1.4852030277),
    ] {
        let got = tau(p, floor, ALPHA) as f64;
        assert!((got - want).abs() < 1e-7, "τ({p}) = {got} want {want}");
    }
    eprintln!("ok planted faults");
}

#[test]
#[ignore = "requires gfx1201, gfx1100 or gfx1151"]
fn scalar_clip_tau_is_clip_times_tau() {
    let Some(mut gpu) = card() else { return };
    let g = &mut gpu;
    let mut r = Lcg(7);
    for (rows, dim, thr) in [(H, D, QK_CLIP), (H, NREL, REL_CLIP)] {
        let x = r.vec(rows * dim, 3.0);
        let s = r.vec(rows * dim, 1.5);
        let st = g.upload_f32(&s, &[rows, dim]).unwrap();
        let run = |g: &mut Gpu, t: Option<f32>| -> Vec<f32> {
            let xt = g.upload_f32(&x, &[rows, dim]).unwrap();
            match t {
                None => g.inkling2_l2_clip_rows_f32(&xt, Some(&st), rows, dim, thr),
                Some(t) => g.inkling2_l2_clip_rows_tau_f32(&xt, Some(&st), rows, dim, thr, t),
            }
            .unwrap();
            let v = down(g, &xt);
            g.free_tensor(xt).unwrap();
            v
        };
        let plain = run(g, None);
        let unit = run(g, Some(1.0));
        assert_eq!(
            plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            unit.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "unit τ must be the plain clip"
        );
        for p in [8192usize, 8193, 16383, 131071, 1048575] {
            let t = tau(p, 8192, ALPHA);
            let got = run(g, Some(t));
            for (i, (a, b)) in plain.iter().zip(&got).enumerate() {
                assert_eq!((a * t).to_bits(), b.to_bits(), "dim {dim} p {p} elem {i}");
            }
        }
        g.free_tensor(st).unwrap();
    }
    eprintln!("ok scalar clip τ");
}
