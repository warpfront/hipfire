// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (exact gfx1151, Halo W3) for the owned singleton decode attention epilogue
//! `Gpu::inkling2_fz_attn_post_decode_owned` (`inkling2_fz_attn_post_decode_f32_own_gfx11`) against the
//! incumbent `Gpu::inkling2_fz_attn_post_decode` (`inkling2_fz_attn_post_decode_f32`).
//!
//! Both launches take the same operands; every byte of every output allocation is compared, GUARD bytes
//! around each output included (poisoned before the launch, so a stray or missing write cannot match):
//!
//! * the in-place clipped Q and Rel, the whole `[3, 6656]` conv state (history shifted once),
//! * all sixteen F16 K/V planes of the device-formed slot `pos % ring` (F16 codec), written rows and
//!   untouched rows alike,
//! * the F32 K/V rows (the Q8_0 codec's producer output that the shared Q8 writers quantize), alone (Q8) and
//!   together with the F16 planes,
//! * nullable planes (`nkv < 8`: the unused plane roots are null), nullable dynamic taps and τ table,
//!   τ below the floor / inside the table / past the table (NaN),
//! * data classes: random, NaN / ±Inf / denormal / extreme values in every input, and signed zero,
//! * rings 1000, 1024 (SWA), 2053, 4100, 8200 (the three caps), positions at every ring wrap, the bucket
//!   edges, cap - 1 and device positions near `u32::MAX`.
//!
//! A positive control launches the owned kernel with a wrong ring size and must be caught; a second test
//! pins that the two launches carry the same grid, block, LDS and kernarg bytes (only the symbol differs).
//!
//! `#[ignore]`d: needs an exact gfx1151 card. Run through the GPU fabric, one thread:
//!
//!   cargo test -p rdna-compute --release --test inkling2_attn_post_own_hw_gfx1151 -- --ignored --nocapture --test-threads=1

use std::ffi::c_void;

use rdna_compute::inkling2_fuse_post::{
    FzKv16, Inkling2DecodeAddr, Inkling2FzAttnPost, Inkling2Tau, INKLING2_FZ_ATTN_POST_DECODE,
    INKLING2_FZ_ATTN_POST_DECODE_OWN,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const H: usize = 24;
const D: usize = 128;
const NREL: usize = 16;
const STRIDE: usize = 6656;
const K_OFF: usize = 0;
const V_OFF: usize = 1024;
const QK_CLIP: f32 = 4.0;
const REL_CLIP: f32 = 1.5;
const V_EPS: f32 = 1e-6;
/// Poisoned bytes on each side of every output.
const GUARD: usize = 512;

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
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

fn halo() -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if gpu.arch != "gfx1151" || !gpu.arch_caps.is_gfx1151() {
        eprintln!("skip: {} is not exact gfx1151", gpu.arch);
        return None;
    }
    Some(gpu)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn put(gpu: &Gpu, t: &GpuTensor, bytes: &[u8]) {
    gpu.memcpy_htod_auto(&t.buf, bytes).expect("htod");
}

fn get(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_raw_bytes(t).expect("dtoh")
}

fn raw(gpu: &Gpu, bytes: &[u8]) -> GpuTensor {
    gpu.upload_raw(bytes, &[bytes.len()]).expect("upload raw")
}

fn f32t(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload f32")
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    (0..a.len()).find(|&i| a[i] != b[i])
}

fn assert_bytes_eq(what: &str, ctx: &str, a: &[u8], b: &[u8]) {
    if let Some(i) = first_diff(a, b) {
        let w = i / 4 * 4;
        let word = |s: &[u8]| {
            let mut x = [0u8; 4];
            let end = (w + 4).min(s.len());
            if w < end {
                x[..end - w].copy_from_slice(&s[w..end]);
            }
            u32::from_le_bytes(x)
        };
        panic!(
            "{what} [{ctx}]: first differing byte {i} (word {}: {:#010x} vs {:#010x}; lens {} / {})",
            w / 4,
            word(a),
            word(b),
            a.len(),
            b.len()
        );
    }
}

/// One output: the payload sits between two poisoned guard bands inside one allocation.
struct Guarded {
    whole: GpuTensor,
    view: GpuTensor,
    payload: usize,
}

impl Guarded {
    fn new(gpu: &Gpu, payload: usize, dtype: DType) -> Self {
        let whole = raw(gpu, &vec![0u8; GUARD + payload + GUARD]);
        let view = GpuTensor {
            buf: whole.buf.byte_view(GUARD, payload),
            shape: vec![payload / dtype.size().max(1)],
            dtype,
        };
        Self {
            whole,
            view,
            payload,
        }
    }

    /// Fill the payload with `init` and both guards with `0xC3`.
    fn load(&self, gpu: &Gpu, init: &[u8]) {
        assert_eq!(init.len(), self.payload);
        let mut b = vec![0xC3u8; GUARD];
        b.extend_from_slice(init);
        b.extend(std::iter::repeat_n(0xC3u8, GUARD));
        put(gpu, &self.whole, &b);
    }

    fn ptr(&self) -> *const c_void {
        self.view.buf.as_ptr() as *const c_void
    }

    /// Whole allocation, guards included, after checking the guards kept their poison.
    fn read(&self, gpu: &Gpu, what: &str, ctx: &str) -> Vec<u8> {
        let b = get(gpu, &self.whole);
        assert!(
            b[..GUARD].iter().all(|&x| x == 0xC3),
            "{what} [{ctx}]: lower guard overwritten"
        );
        assert!(
            b[GUARD + self.payload..].iter().all(|&x| x == 0xC3),
            "{what} [{ctx}]: upper guard overwritten"
        );
        b
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// F16 planes only (the F16 codec: no F32 rows).
    F16,
    /// F32 rows only, no planes (the Q8_0 codec: the shared writers take the rows).
    Q8,
    /// Both destinations.
    Both,
}

#[derive(Clone, Copy, Debug)]
struct Cfg {
    ring: usize,
    nkv: usize,
    mode: Mode,
    dynw: bool,
    /// `(floor, len)` of the τ table, or no table.
    tau: Option<(u32, usize)>,
}

struct Arm {
    q: Guarded,
    rel: Guarded,
    state: Guarded,
    kp: Vec<Guarded>,
    vp: Vec<Guarded>,
    kf: Guarded,
    vf: Guarded,
}

struct Fx {
    cfg: Cfg,
    q_scale: GpuTensor,
    rel_scale: GpuTensor,
    k_raw: GpuTensor,
    v_raw: GpuTensor,
    k_sw: GpuTensor,
    v_sw: GpuTensor,
    dyn_k: GpuTensor,
    dyn_v: GpuTensor,
    pos: GpuTensor,
    tau: Option<GpuTensor>,
    /// arm 0 = incumbent, arm 1 = owned.
    arms: [Arm; 2],
}

fn pos_bytes(pos: u32) -> [u8; 16] {
    // One u32 then 12 bytes of non-zero padding the kernels must never read.
    let mut b = [0xABu8; 16];
    b[..4].copy_from_slice(&pos.to_le_bytes());
    b
}

impl Fx {
    fn new(gpu: &mut Gpu, cfg: Cfg) -> Self {
        let ekv = cfg.nkv * D;
        let dyn_ld = cfg.nkv * 4;
        let z = |gpu: &mut Gpu, n: usize| f32t(gpu, &vec![0.0f32; n]);
        let arm = |gpu: &mut Gpu| Arm {
            q: Guarded::new(gpu, H * D * 4, DType::F32),
            rel: Guarded::new(gpu, H * NREL * 4, DType::F32),
            state: Guarded::new(gpu, 3 * STRIDE * 4, DType::F32),
            kp: (0..cfg.nkv)
                .map(|_| Guarded::new(gpu, cfg.ring * D * 2, DType::Raw))
                .collect(),
            vp: (0..cfg.nkv)
                .map(|_| Guarded::new(gpu, cfg.ring * D * 2, DType::Raw))
                .collect(),
            kf: Guarded::new(gpu, ekv * 4, DType::F32),
            vf: Guarded::new(gpu, ekv * 4, DType::F32),
        };
        let a0 = arm(gpu);
        let a1 = arm(gpu);
        Self {
            cfg,
            q_scale: z(gpu, H * D),
            rel_scale: z(gpu, H * NREL),
            k_raw: z(gpu, ekv),
            v_raw: z(gpu, ekv),
            k_sw: z(gpu, 4 * ekv),
            v_sw: z(gpu, 4 * ekv),
            dyn_k: z(gpu, dyn_ld),
            dyn_v: z(gpu, dyn_ld),
            pos: raw(gpu, &pos_bytes(0)),
            tau: cfg.tau.map(|(_, len)| z(gpu, len)),
            arms: [a0, a1],
        }
    }

    fn free(self, gpu: &mut Gpu) {
        let Fx {
            q_scale,
            rel_scale,
            k_raw,
            v_raw,
            k_sw,
            v_sw,
            dyn_k,
            dyn_v,
            pos,
            tau,
            arms,
            ..
        } = self;
        for t in [
            q_scale, rel_scale, k_raw, v_raw, k_sw, v_sw, dyn_k, dyn_v, pos,
        ]
        .into_iter()
        .chain(tau)
        {
            gpu.free_tensor(t).unwrap();
        }
        for a in arms {
            let Arm {
                q,
                rel,
                state,
                kp,
                vp,
                kf,
                vf,
            } = a;
            for g in [q, rel, state, kf, vf].into_iter().chain(kp).chain(vp) {
                gpu.free_tensor(g.whole).unwrap();
            }
        }
    }

    fn args<'a>(&'a self, arm: &'a Arm) -> Inkling2FzAttnPost<'a> {
        let cfg = &self.cfg;
        let want16 = matches!(cfg.mode, Mode::F16 | Mode::Both);
        let want32 = matches!(cfg.mode, Mode::Q8 | Mode::Both);
        let planes = |v: &[Guarded]| -> [*const c_void; 8] {
            std::array::from_fn(|h| v.get(h).map_or(std::ptr::null(), Guarded::ptr))
        };
        Inkling2FzAttnPost {
            q: &arm.q.view,
            q_scale: &self.q_scale,
            qk_clip: QK_CLIP,
            rel: &arm.rel.view,
            rel_scale: &self.rel_scale,
            rel_clip: REL_CLIP,
            k_raw: &self.k_raw,
            v_raw: &self.v_raw,
            k_sw: &self.k_sw,
            v_sw: &self.v_sw,
            dyn_kv: cfg.dynw.then_some((&self.dyn_k, &self.dyn_v, cfg.nkv * 4)),
            conv_scale: if cfg.dynw {
                1.0 / 3.0
            } else {
                1.0 / 5.0f32.sqrt()
            },
            state: &arm.state.view,
            state_stride: STRIDE,
            k_off: K_OFF,
            v_off: V_OFF,
            state_update: true,
            v_eps: V_EPS,
            k_f32: want32.then_some(&arm.kf.view),
            v_f32: want32.then_some(&arm.vf.view),
            kv16: want16.then(|| FzKv16 {
                k: planes(&arm.kp),
                v: planes(&arm.vp),
                row_ld: 0,
            }),
            rows: 1,
            nh: H,
            nkv: cfg.nkv,
            tau: self
                .tau
                .as_ref()
                .zip(cfg.tau)
                .map(|(table, (floor, _))| Inkling2Tau { table, floor }),
            pos0: 0,
        }
    }

    fn run(&self, gpu: &mut Gpu, owned: bool, arm: usize, ring_rows: u32) {
        let a = self.args(&self.arms[arm]);
        let addr = Inkling2DecodeAddr {
            pos: &self.pos,
            ring_rows,
        };
        if owned {
            gpu.inkling2_fz_attn_post_decode_owned(&a, addr)
                .expect("owned decode post");
        } else {
            gpu.inkling2_fz_attn_post_decode(&a, addr)
                .expect("incumbent decode post");
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Data {
    Random,
    Nonfinite,
    SignedZero,
}

fn specials(rng: &mut Lcg, v: &mut [f32], per_mille: u32) {
    const S: [u32; 12] = [
        0x7fc0_0000, // quiet NaN
        0xffc0_0001, // negative NaN with payload
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x0000_0001, // smallest denormal
        0x8000_0400, // negative denormal
        0x7f7f_ffff, // f32::MAX
        0xff7f_ffff, // -f32::MAX
        0x0080_0000, // smallest normal
        0x7fa0_0000, // signalling NaN
    ];
    for x in v.iter_mut() {
        if rng.next() % 1000 < per_mille {
            *x = f32::from_bits(S[(rng.next() % S.len() as u32) as usize]);
        }
    }
}

/// One case: identical operands into both arms, one incumbent and one owned launch, byte compare.
fn case(gpu: &mut Gpu, fx: &Fx, pos: u32, data: Data, rng: &mut Lcg, ring_for_owned: Option<u32>) {
    let cfg = fx.cfg;
    let ring = cfg.ring;
    let slot = (pos as usize) % ring;
    let nkv = cfg.nkv;
    let ekv = nkv * D;
    let dyn_ld = nkv * 4;
    let ctx = format!("{cfg:?} pos {pos} slot {slot} {data:?}");
    let mut k_raw = rng.vec(ekv, 2.0);
    let mut v_raw = rng.vec(ekv, 2.0);
    let mut k_sw = rng.vec(4 * ekv, 0.5);
    let mut v_sw = rng.vec(4 * ekv, 0.5);
    let mut dyn_k = rng.vec(dyn_ld, 0.5);
    let mut dyn_v = rng.vec(dyn_ld, 0.5);
    let mut q = rng.vec(H * D, 3.0);
    let mut rel = rng.vec(H * NREL, 3.0);
    let mut q_scale = rng.vec(H * D, 1.0);
    let mut rel_scale = rng.vec(H * NREL, 1.0);
    let mut state = rng.vec(3 * STRIDE, 2.0);
    match data {
        Data::Random => {}
        Data::Nonfinite => {
            for v in [
                &mut k_raw,
                &mut v_raw,
                &mut k_sw,
                &mut v_sw,
                &mut dyn_k,
                &mut dyn_v,
                &mut q,
                &mut rel,
                &mut q_scale,
                &mut rel_scale,
                &mut state,
            ] {
                specials(rng, v, 6);
            }
        }
        Data::SignedZero => {
            // Channel 0 of head 0 of K and V is exactly -0.0 end to end: history and current input
            // -0.0, every tap +0.0, so the stored F16 / F32 and the shifted history carry the sign.
            for (raw_row, sw, dynw, off) in [
                (&mut k_raw, &mut k_sw, &mut dyn_k, K_OFF),
                (&mut v_raw, &mut v_sw, &mut dyn_v, V_OFF),
            ] {
                raw_row[0] = -0.0;
                for t in 0..4 {
                    sw[t * ekv] = 0.0;
                }
                dynw[..4].fill(0.0);
                for r in 0..3 {
                    state[r * STRIDE + off] = -0.0;
                }
            }
        }
    }
    // Dirty planes / rows: every byte poisoned with random bits (NaN patterns included).
    let dirty = |rng: &mut Lcg, n: usize| -> Vec<u8> {
        let mut b = vec![0u8; n];
        for w in b.chunks_exact_mut(2) {
            w.copy_from_slice(&(rng.next() as u16).to_le_bytes());
        }
        b
    };
    let init_k: Vec<Vec<u8>> = (0..nkv).map(|_| dirty(rng, ring * D * 2)).collect();
    let init_v: Vec<Vec<u8>> = (0..nkv).map(|_| dirty(rng, ring * D * 2)).collect();
    let init_kf = dirty(rng, ekv * 4);
    let init_vf = dirty(rng, ekv * 4);
    for (t, v) in [
        (&fx.q_scale, &q_scale),
        (&fx.rel_scale, &rel_scale),
        (&fx.k_raw, &k_raw),
        (&fx.v_raw, &v_raw),
        (&fx.k_sw, &k_sw),
        (&fx.v_sw, &v_sw),
        (&fx.dyn_k, &dyn_k),
        (&fx.dyn_v, &dyn_v),
    ] {
        put(gpu, t, &f32_bytes(v));
    }
    if let (Some(t), Some((_, len))) = (&fx.tau, cfg.tau) {
        let tab: Vec<f32> = (0..len).map(|i| 0.5 + 0.001 * i as f32).collect();
        put(gpu, t, &f32_bytes(&tab));
    }
    for a in &fx.arms {
        a.q.load(gpu, &f32_bytes(&q));
        a.rel.load(gpu, &f32_bytes(&rel));
        a.state.load(gpu, &f32_bytes(&state));
        a.kf.load(gpu, &init_kf);
        a.vf.load(gpu, &init_vf);
        for h in 0..nkv {
            a.kp[h].load(gpu, &init_k[h]);
            a.vp[h].load(gpu, &init_v[h]);
        }
    }
    put(gpu, &fx.pos, &pos_bytes(pos));
    fx.run(gpu, false, 0, ring as u32);
    fx.run(gpu, true, 1, ring_for_owned.unwrap_or(ring as u32));

    let (a0, a1) = (&fx.arms[0], &fx.arms[1]);
    let cmp = |what: &str, g0: &Guarded, g1: &Guarded| {
        let (b0, b1) = (g0.read(gpu, what, &ctx), g1.read(gpu, what, &ctx));
        assert_bytes_eq(what, &ctx, &b0, &b1);
        (b0, b1)
    };
    cmp("q", &a0.q, &a1.q);
    cmp("rel", &a0.rel, &a1.rel);
    let (s0, s1) = cmp("conv state", &a0.state, &a1.state);
    assert_ne!(
        &s0[GUARD..GUARD + 3 * STRIDE * 4],
        &f32_bytes(&state)[..],
        "conv state unchanged [{ctx}]"
    );
    if data == Data::SignedZero {
        for off in [K_OFF, V_OFF] {
            let w = GUARD + off * 4;
            assert_eq!(
                u32::from_le_bytes(s1[w..w + 4].try_into().unwrap()),
                0x8000_0000,
                "history ch0 -0.0 [{ctx}]"
            );
        }
    }
    let want16 = matches!(cfg.mode, Mode::F16 | Mode::Both);
    let want32 = matches!(cfg.mode, Mode::Q8 | Mode::Both);
    let (kf0, kf1) = cmp("k_f32", &a0.kf, &a1.kf);
    let (vf0, vf1) = cmp("v_f32", &a0.vf, &a1.vf);
    if want32 {
        assert_ne!(
            &kf1[GUARD..GUARD + ekv * 4],
            &init_kf[..],
            "k_f32 not written [{ctx}]"
        );
        assert_ne!(
            &vf1[GUARD..GUARD + ekv * 4],
            &init_vf[..],
            "v_f32 not written [{ctx}]"
        );
        if data == Data::SignedZero {
            for (n, p) in [("K", &kf1), ("V", &vf1)] {
                assert_eq!(
                    u32::from_le_bytes(p[GUARD..GUARD + 4].try_into().unwrap()),
                    0x8000_0000,
                    "{n} f32 ch0 -0.0 [{ctx}]"
                );
            }
        }
    } else {
        // Not requested: the null F32 roots must leave the buffers untouched.
        assert_eq!(&kf0[GUARD..GUARD + ekv * 4], &init_kf[..], "{ctx}");
        assert_eq!(&vf0[GUARD..GUARD + ekv * 4], &init_vf[..], "{ctx}");
    }
    for h in 0..nkv {
        for (what, p0, p1, init) in [
            ("k plane", &a0.kp[h], &a1.kp[h], &init_k[h]),
            ("v plane", &a0.vp[h], &a1.vp[h], &init_v[h]),
        ] {
            let (b0, b1) = cmp(&format!("{what} {h}"), p0, p1);
            let pl1 = &b1[GUARD..GUARD + ring * D * 2];
            if want16 {
                let row = slot * D * 2..(slot + 1) * D * 2;
                assert_ne!(
                    &pl1[row.clone()],
                    &init[row.clone()],
                    "{what} {h} not written [{ctx}]"
                );
                assert_bytes_eq(
                    &format!("{what} {h} head"),
                    &ctx,
                    &pl1[..row.start],
                    &init[..row.start],
                );
                assert_bytes_eq(
                    &format!("{what} {h} tail"),
                    &ctx,
                    &pl1[row.end..],
                    &init[row.end..],
                );
                if data == Data::SignedZero && h == 0 {
                    let at = slot * D * 2;
                    assert_eq!(
                        u16::from_le_bytes([pl1[at], pl1[at + 1]]),
                        0x8000,
                        "{what} ch0 stored as F16 -0.0 [{ctx}]"
                    );
                }
            } else {
                assert_bytes_eq(&format!("{what} {h} untouched"), &ctx, pl1, init);
            }
            drop(b0);
        }
    }
}

/// Positions of REDLINE-PLAN §5 (plus the first rows, tile edges, bucket edges).
fn plan_positions() -> Vec<u32> {
    let mut p = vec![0u32, 1, 2, 63, 64, 65, 127, 128, 191, 192];
    for r in [
        126..=130u32,
        190..=194,
        1022..=1026,
        2046..=2050,
        4094..=4098,
        8190..=8194,
    ] {
        p.extend(r);
    }
    p.sort_unstable();
    p.dedup();
    p
}

fn positions_for(ring: usize, swa: bool) -> Vec<u32> {
    let mut v: Vec<u32> = plan_positions();
    v.extend([
        ring as u32 - 1,
        ring as u32,
        ring as u32 + 1,
        2 * ring as u32 + 3,
    ]);
    if swa {
        // A sliding ring is addressed by an unbounded device position: wraps, a long session, and
        // positions near the top of u32.
        v.extend([
            8199,
            100_000,
            4_000_000_007,
            0xFFFF_FFF0,
            0xFFFF_FFFE,
            u32::MAX,
        ]);
    } else {
        v.retain(|&p| (p as usize) < ring);
        v.push(ring as u32 - 1);
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn configs() -> Vec<(Cfg, bool)> {
    let tau = |floor, len| Some((floor, len));
    let c = |ring, nkv, mode, dynw, tau| Cfg {
        ring,
        nkv,
        mode,
        dynw,
        tau,
    };
    vec![
        // (config, sliding ring). SWA rings: no dynamic taps, no τ.
        (c(1024, 8, Mode::F16, false, None), true),
        (c(1024, 8, Mode::Q8, false, None), true),
        (c(1000, 3, Mode::Both, false, None), true),
        (c(640, 1, Mode::F16, false, None), true),
        // Full rings at the three caps: dynamic taps, τ below / inside / past its table.
        (c(2053, 8, Mode::F16, true, tau(1500, 400)), false),
        (c(2053, 8, Mode::Q8, true, tau(1500, 400)), false),
        (c(4100, 8, Mode::F16, true, tau(100, 4100)), false),
        (c(4100, 8, Mode::Q8, true, tau(100, 4100)), false),
        (c(8200, 8, Mode::F16, true, tau(4096, 4104)), false),
        (c(8200, 8, Mode::Q8, true, tau(4096, 4104)), false),
        (c(4100, 5, Mode::Both, true, tau(0, 64)), false),
    ]
}

#[test]
#[ignore = "requires gfx1151"]
fn owned_post_decode_is_bitwise_the_incumbent_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let mut rng = Lcg(0x4d4b_4232_5057_0001);
    let mut cases = 0usize;
    for (cfg, swa) in configs() {
        let fx = Fx::new(&mut gpu, cfg);
        let positions = positions_for(cfg.ring, swa);
        for (i, &p) in positions.iter().enumerate() {
            // Every position gets random data; a rotating subset also gets the nonfinite and
            // signed-zero classes (all three classes at the first and last positions).
            let edge = i == 0 || i + 1 == positions.len();
            case(&mut gpu, &fx, p, Data::Random, &mut rng, None);
            cases += 1;
            if edge || i % 3 == 0 {
                case(&mut gpu, &fx, p, Data::Nonfinite, &mut rng, None);
                cases += 1;
            }
            if edge || i % 4 == 0 {
                case(&mut gpu, &fx, p, Data::SignedZero, &mut rng, None);
                cases += 1;
            }
        }
        fx.free(&mut gpu);
    }
    println!("owned vs incumbent post decode: {cases} cases bit-identical, guards intact");
}

#[test]
#[ignore = "requires gfx1151"]
fn a_wrong_ring_is_caught_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let mut rng = Lcg(0x4d4b_4232_5057_0002);
    let cfg = Cfg {
        ring: 1024,
        nkv: 8,
        mode: Mode::F16,
        dynw: false,
        tau: None,
    };
    let fx = Fx::new(&mut gpu, cfg);
    // Positive control: the owned launch forms its slot from a different ring size, so the sixteen plane
    // rows land elsewhere; the byte compare must fail (and the identical-ring run must pass).
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        case(&mut gpu, &fx, 1500, Data::Random, &mut rng, Some(1000));
    }));
    assert!(ok.is_err(), "the control launch was not caught");
    fx.free(&mut gpu);
    println!("wrong-ring control caught");
}

#[test]
#[ignore = "requires gfx1151"]
fn owned_launch_carries_the_incumbent_kernarg_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let mut rng = Lcg(0x4d4b_4232_5057_0003);
    let cfg = Cfg {
        ring: 4100,
        nkv: 8,
        mode: Mode::Both,
        dynw: true,
        tau: Some((100, 4100)),
    };
    let fx = Fx::new(&mut gpu, cfg);
    case(&mut gpu, &fx, 7, Data::Random, &mut rng, None); // loads both kernels
                                                          // Same buffers for both launches, so the pointer words are comparable.
    gpu.replay.begin_g0_observation().expect("g0");
    fx.run(&mut gpu, false, 0, 4100);
    fx.run(&mut gpu, true, 0, 4100);
    let seen = gpu.replay.finish_g0_observation().expect("finish");
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].kernel, INKLING2_FZ_ATTN_POST_DECODE);
    assert_eq!(seen[1].kernel, INKLING2_FZ_ATTN_POST_DECODE_OWN);
    assert_eq!(seen[0].grid, seen[1].grid);
    assert_eq!(seen[0].block, seen[1].block);
    assert_eq!(seen[0].shared_mem, seen[1].shared_mem);
    assert_eq!(seen[0].kernarg, seen[1].kernarg, "kernarg bytes");
    assert_eq!(seen[0].kernarg.len(), 336, "332 B padded to 16");
    println!(
        "owned launch: grid {:?} block {:?} lds {} kernarg {} B identical to the incumbent's",
        seen[1].grid,
        seen[1].block,
        seen[1].shared_mem,
        seen[1].kernarg.len()
    );
    fx.free(&mut gpu);
}

/// Info only (no timing gate): device time per launch of the incumbent and the owned kernel on one
/// decode-shaped operand set, alternating rounds in one process. Run in three fresh processes.
#[test]
#[ignore = "requires gfx1151"]
fn owned_vs_incumbent_kernel_us_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let mut rng = Lcg(0x4d4b_4232_5057_0004);
    let cfg = Cfg {
        ring: 4100,
        nkv: 8,
        mode: Mode::F16,
        dynw: true,
        tau: Some((100, 4100)),
    };
    let fx = Fx::new(&mut gpu, cfg);
    case(&mut gpu, &fx, 2000, Data::Random, &mut rng, None);
    const N: usize = 4000;
    let mut best = [f32::MAX; 2];
    for _round in 0..5 {
        for owned in [false, true] {
            let (e0, e1) = (
                gpu.hip.event_create().unwrap(),
                gpu.hip.event_create().unwrap(),
            );
            gpu.hip.device_synchronize().unwrap();
            gpu.hip.event_record(&e0, None).unwrap();
            for _ in 0..N {
                fx.run(&mut gpu, owned, 0, 4100);
            }
            gpu.hip.event_record(&e1, None).unwrap();
            gpu.hip.event_synchronize(&e1).unwrap();
            let us = gpu.hip.event_elapsed_ms(&e0, &e1).unwrap() * 1000.0 / N as f32;
            best[usize::from(owned)] = best[usize::from(owned)].min(us);
            gpu.hip.event_destroy(e0).unwrap();
            gpu.hip.event_destroy(e1).unwrap();
        }
    }
    println!(
        "post decode kernel us/launch (best of 5 rounds x {N}): incumbent {:.3} owned {:.3}",
        best[0], best[1]
    );
    fx.free(&mut gpu);
}
