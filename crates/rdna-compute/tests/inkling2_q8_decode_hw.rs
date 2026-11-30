// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (gfx1201; also gfx1100 / gfx1151 through the separate gfx11
//! kernels) for the Q8_0-KV readers of the Inkling-2 split-KV FA2 decode
//! attention: `Gpu::inkling2_attn_decode_fa2_q8` (map path, `Fa2Bias::Rows` and
//! `Fa2Bias::Rel`) and `Gpu::inkling2_attn_decode_fa2_pos_q8` (device
//! position).
//!
//! Oracle: random shared-layout Q8_0 planes (`[rows][8 heads][4 blocks][34]`,
//! f16 scale + 32 int8; zero-scale blocks with negative int8, all-zero blocks,
//! `+-127` blocks, ordinary blocks) are dequantized on the CPU to eight F16
//! head planes with the exact formula `(f16)(f32(scale) * f32(q))`; the trusted
//! F16 launcher runs on those and the `_q8` launcher on the bytes; `out`, the
//! whole `lse` and the whole `oacc` scratch must be BITWISE equal. Cases:
//! global prefixes (identity slots), a wrapped SWA ring (slot `pos % ring`),
//! and device positions whose key count crosses the 128 / 192 / 2048 / 4096
//! split bands. Planted faults (a corrupted scale byte on a live row; head
//! stride 128 instead of 136) must make the same comparison fail, and
//! malformed Q8 operands must be refused.
//!
//! `#[ignore]`d: needs the named card. Run through the GPU fabric, one thread:
//!
//!   cargo test -p rdna-compute --release --test inkling2_q8_decode_hw -- --ignored --nocapture --test-threads=1

use rdna_compute::inkling2_attention::{
    inkling2_attn_fa2_long_splits, inkling2_attn_fa2_splits, Fa2Bias, Inkling2Fa2DecodePos,
    INKLING2_Q8_HEAD_BYTES, INKLING2_Q8_ROW_BYTES,
};
use rdna_compute::inkling2_fuse_post::Inkling2DecodeAddr;
use rdna_compute::{Gpu, GpuTensor};

const H: usize = 24;
const KVH: usize = 8;
const D: usize = 128;
const NREL: usize = 16;
const EXT: usize = 1024;
const MAX_SPLITS: usize = 32;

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

fn card(accept: &[&str]) -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if !accept.contains(&gpu.arch.as_str()) {
        eprintln!("skip: {} is not one of {accept:?}", gpu.arch);
        return None;
    }
    Some(gpu)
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

fn poison_f32(len: usize, tag: u32) -> Vec<u8> {
    (0..len as u32)
        .flat_map(|i| {
            (0x7fc0_0000u32 | ((i.wrapping_mul(2654435761) ^ tag) & 0x003f_ffff)).to_le_bytes()
        })
        .collect()
}

fn pos_bytes(pos: usize) -> [u8; 16] {
    let mut b = [0xABu8; 16];
    b[..4].copy_from_slice(&(pos as u32).to_le_bytes());
    b
}

// ---------------------------------------------------------------------------
// Q8_0 planes
// ---------------------------------------------------------------------------

/// `rows` Q8 rows of the shared layout: `[row][8][4][34]`.
fn q8_plane(rng: &mut Lcg, rows: usize, amp: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * INKLING2_Q8_ROW_BYTES);
    for _ in 0..rows * KVH * 4 {
        let kind = rng.next() % 8;
        let (scale, q): (half::f16, [i8; 32]) = match kind {
            // zero scale, arbitrary int8 (negative ints give -0.0 products)
            0 => (
                half::f16::from_bits(0),
                std::array::from_fn(|_| ((rng.next() % 255) as i32 - 127) as i8),
            ),
            // all-zero int8 under a live scale (+0)
            1 => (half::f16::from_f32(amp * rng.unit().abs() / 127.0), [0; 32]),
            // +-127 everywhere
            2 => (
                half::f16::from_f32(amp * (0.1 + rng.unit().abs()) / 127.0),
                std::array::from_fn(|_| if rng.next() & 1 == 0 { 127 } else { -127 }),
            ),
            // ordinary quantization of random values
            _ => {
                let mag = 0.05 + rng.unit().abs();
                let x: Vec<f32> = (0..32).map(|_| rng.unit() * amp * mag).collect();
                let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let sc = half::f16::from_f32(amax / 127.0);
                let s = sc.to_f32();
                let q = std::array::from_fn(|i| {
                    if s == 0.0 {
                        0
                    } else {
                        (x[i] / s).round().clamp(-127.0, 127.0) as i8
                    }
                });
                (sc, q)
            }
        };
        out.extend_from_slice(&scale.to_bits().to_le_bytes());
        out.extend(q.iter().map(|&v| v as u8));
    }
    out
}

/// Eight F16 head planes `[rows][128]` with `(f16)(f32(scale) * f32(q))`.
fn dequant(q8: &[u8], rows: usize) -> Vec<Vec<u8>> {
    let mut planes: Vec<Vec<u8>> = (0..KVH).map(|_| vec![0u8; rows * D * 2]).collect();
    for r in 0..rows {
        for h in 0..KVH {
            for b in 0..4 {
                let base = r * INKLING2_Q8_ROW_BYTES + h * INKLING2_Q8_HEAD_BYTES + b * 34;
                let sc =
                    half::f16::from_bits(u16::from_le_bytes([q8[base], q8[base + 1]])).to_f32();
                for i in 0..32 {
                    let v = half::f16::from_f32(sc * (q8[base + 2 + i] as i8 as f32));
                    let at = (r * D + b * 32 + i) * 2;
                    planes[h][at..at + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                }
            }
        }
    }
    planes
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Fault {
    None,
    /// The scales of row `row` (all heads, K and V) are corrupted on the Q8 side only.
    Scale {
        row: usize,
    },
    /// Planes laid out with head stride 128 instead of 136 on the Q8 side only.
    Stride128,
}

fn apply_fault(bytes: &[u8], rows: usize, fault: Fault) -> Vec<u8> {
    let mut b = bytes.to_vec();
    match fault {
        Fault::None => {}
        Fault::Scale { row } => {
            for h in 0..KVH {
                for blk in 0..4 {
                    let at = row * INKLING2_Q8_ROW_BYTES + h * INKLING2_Q8_HEAD_BYTES + blk * 34;
                    b[at + 1] ^= 0x04; // exponent bit of the f16 scale
                }
            }
        }
        Fault::Stride128 => {
            let mut out = vec![0u8; b.len()];
            for r in 0..rows {
                for h in 0..KVH {
                    let src = r * INKLING2_Q8_ROW_BYTES + h * INKLING2_Q8_HEAD_BYTES;
                    let dst = r * INKLING2_Q8_ROW_BYTES + h * 128;
                    out[dst..dst + 128].copy_from_slice(&b[src..src + 128]);
                }
            }
            b = out;
        }
    }
    b
}

fn free_all(gpu: &mut Gpu, ts: impl IntoIterator<Item = GpuTensor>) {
    for t in ts {
        gpu.free_tensor(t).unwrap();
    }
}

struct Outs {
    out: Vec<u8>,
    lse: Vec<u8>,
    oacc: Vec<u8>,
}

struct Scr {
    lse: GpuTensor,
    oacc: GpuTensor,
    out: GpuTensor,
}

fn scratch(gpu: &mut Gpu, tag: u32) -> Scr {
    let s = Scr {
        lse: f32t(gpu, &vec![0.0; MAX_SPLITS * H]),
        oacc: f32t(gpu, &vec![0.0; MAX_SPLITS * H * D]),
        out: f32t(gpu, &vec![0.0; H * D]),
    };
    put(gpu, &s.lse, &poison_f32(MAX_SPLITS * H, tag));
    put(gpu, &s.oacc, &poison_f32(MAX_SPLITS * H * D, tag));
    put(gpu, &s.out, &poison_f32(H * D, tag));
    s
}

fn read_scr(gpu: &Gpu, s: &Scr) -> Outs {
    Outs {
        out: get(gpu, &s.out),
        lse: get(gpu, &s.lse),
        oacc: get(gpu, &s.oacc),
    }
}

fn free_scr(gpu: &mut Gpu, s: Scr) {
    free_all(gpu, [s.lse, s.oacc, s.out]);
}

fn first_diff(what: &str, a: &[u8], b: &[u8]) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("{what}: length {} vs {}", a.len(), b.len()));
    }
    match (0..a.len()).find(|&i| a[i] != b[i]) {
        None => Ok(()),
        Some(i) => Err(format!("{what}: first differing byte {i}")),
    }
}

fn compare(f16: &Outs, q8: &Outs) -> Result<(), String> {
    first_diff("out", &f16.out, &q8.out)?;
    first_diff("lse", &f16.lse, &q8.lse)?;
    first_diff("oacc", &f16.oacc, &q8.oacc)
}

fn assert_finite_nonzero(o: &Outs, ctx: &str) {
    let mut any = false;
    for c in o.out.chunks_exact(4) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        assert!(v.is_finite(), "F16 oracle out not finite [{ctx}]");
        any |= v != 0.0;
    }
    assert!(any, "F16 oracle out all zero [{ctx}]");
}

// ---------------------------------------------------------------------------
// shared fixture operands
// ---------------------------------------------------------------------------

struct Ops {
    q: GpuTensor,
    rel: GpuTensor,
    table: GpuTensor,
    sink: GpuTensor,
}

impl Ops {
    fn new(gpu: &mut Gpu, rng: &mut Lcg) -> Self {
        let q = rng.vec(H * D, 1.0);
        let rel = rng.vec(H * NREL, 1.0);
        let table = rng.vec(NREL * EXT, 0.5);
        let sink = rng.vec(H, 1.0);
        Self {
            q: f32t(gpu, &q),
            rel: f32t(gpu, &rel),
            table: f32t(gpu, &table),
            sink: f32t(gpu, &sink),
        }
    }
    fn free(self, gpu: &mut Gpu) {
        free_all(gpu, [self.q, self.rel, self.table, self.sink]);
    }
}

// ---------------------------------------------------------------------------
// map path
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Bias {
    Rows,
    Rel,
}

/// One map-path case: a cache of `ring` rows, live window of `n` keys ending at
/// position `pos` (slot `(pos + 1 - n + j) % ring`). Returns the comparison.
#[allow(clippy::too_many_arguments)]
fn map_case(
    gpu: &mut Gpu,
    ops: &Ops,
    rng: &mut Lcg,
    ring: usize,
    pos: usize,
    n: usize,
    bias: Bias,
    fault: Fault,
    tag: &str,
) -> Result<(), String> {
    let ctx = format!("map ring {ring} pos {pos} n {n} {bias:?} {fault:?} {tag}");
    let kq = q8_plane(rng, ring, 1.5);
    let vq = q8_plane(rng, ring, 1.0);
    let kh: Vec<GpuTensor> = dequant(&kq, ring).iter().map(|b| raw(gpu, b)).collect();
    let vh: Vec<GpuTensor> = dequant(&vq, ring).iter().map(|b| raw(gpu, b)).collect();
    let kq_t = raw(gpu, &apply_fault(&kq, ring, fault));
    let vq_t = raw(gpu, &apply_fault(&vq, ring, fault));

    let start = pos + 1 - n;
    let slots: Vec<u8> = (0..n)
        .flat_map(|j| (((start + j) % ring) as i32).to_le_bytes())
        .collect();
    let dists: Vec<u8> = (0..n)
        .flat_map(|j| ((pos - (start + j)) as i32).to_le_bytes())
        .collect();
    let d_slots = raw(gpu, &slots);
    let d_dists = raw(gpu, &dists);
    let rows_bias = f32t(gpu, &rng.vec(H * n, 1.0));
    fn make_bias<'a>(
        bias: Bias,
        rows_bias: &'a GpuTensor,
        ops: &'a Ops,
        dists: &'a GpuTensor,
    ) -> Fa2Bias<'a> {
        match bias {
            Bias::Rows => Fa2Bias::Rows(rows_bias),
            Bias::Rel => Fa2Bias::Rel {
                rel: &ops.rel,
                table: &ops.table,
                sink: &ops.sink,
                dists,
                n_rel: NREL,
                n_extent: EXT,
            },
        }
    }
    let tagv = (pos as u32) ^ 0x5a5a;
    let splits = inkling2_attn_fa2_splits(n, inkling2_attn_fa2_long_splits(&gpu.arch_caps));

    let s16 = scratch(gpu, tagv);
    gpu.inkling2_attn_decode_fa2(
        &ops.q,
        &kh,
        &vh,
        make_bias(bias, &rows_bias, ops, &d_dists),
        &d_slots,
        &s16.lse,
        &s16.oacc,
        &s16.out,
        n,
        splits,
    )
    .expect("fa2 map f16");
    let o16 = read_scr(gpu, &s16);
    assert_finite_nonzero(&o16, &ctx);

    let s8 = scratch(gpu, tagv);
    gpu.inkling2_attn_decode_fa2_q8(
        &ops.q,
        std::slice::from_ref(&kq_t),
        std::slice::from_ref(&vq_t),
        make_bias(bias, &rows_bias, ops, &d_dists),
        &d_slots,
        &s8.lse,
        &s8.oacc,
        &s8.out,
        n,
        splits,
    )
    .expect("fa2 map q8");
    let o8 = read_scr(gpu, &s8);

    free_scr(gpu, s16);
    free_scr(gpu, s8);
    free_all(
        gpu,
        kh.into_iter()
            .chain(vh)
            .chain([kq_t, vq_t, d_slots, d_dists, rows_bias]),
    );
    compare(&o16, &o8).map_err(|e| format!("[{ctx}] {e}"))
}

fn map_suite(gpu: &mut Gpu, seed: u64) {
    let mut rng = Lcg(seed);
    let ops = Ops::new(gpu, &mut rng);
    let mut cases = 0usize;
    for bias in [Bias::Rows, Bias::Rel] {
        // Global prefixes (identity slots, max_seq rows) over the split bands.
        for n in [
            1usize, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 300, 513,
        ] {
            map_case(
                gpu,
                &ops,
                &mut rng,
                520,
                n - 1,
                n,
                bias,
                Fault::None,
                "global prefix",
            )
            .unwrap_or_else(|e| panic!("{e}"));
            cases += 1;
        }
        // Wrapped SWA ring: full ring after the wrap, and a partial first lap.
        for (ring, pos, n) in [
            (256usize, 700usize, 256usize),
            (256, 255, 256),
            (256, 256, 256),
            (130, 129, 130),
            (130, 400, 130),
            (192, 100, 101),
            (1024, 2000, 1024),
        ] {
            map_case(
                gpu,
                &ops,
                &mut rng,
                ring,
                pos,
                n,
                bias,
                Fault::None,
                "swa ring",
            )
            .unwrap_or_else(|e| panic!("{e}"));
            cases += 1;
        }
    }
    // Planted faults: the identical comparison must fail (positive control above).
    for bias in [Bias::Rows, Bias::Rel] {
        for (ring, pos, n) in [(256usize, 700usize, 256usize), (300, 299, 300)] {
            let last_slot = pos % ring;
            for fault in [Fault::Scale { row: last_slot }, Fault::Stride128] {
                let r = map_case(gpu, &ops, &mut rng, ring, pos, n, bias, fault, "planted");
                assert!(
                    r.is_err(),
                    "planted fault {fault:?} ring {ring} pos {pos} {bias:?} was NOT detected"
                );
            }
        }
    }
    ops.free(gpu);
    eprintln!("inkling2_q8_decode map: {cases} bitwise cases, planted faults detected");
}

/// Malformed Q8 operands are refused with an error (fail closed).
fn refusal_suite(gpu: &mut Gpu) {
    let mut rng = Lcg(77);
    let ops = Ops::new(gpu, &mut rng);
    let ring = 64usize;
    let n = 8usize;
    let good = raw(gpu, &q8_plane(&mut rng, ring, 1.0));
    let ragged = raw(gpu, &vec![0u8; ring * INKLING2_Q8_ROW_BYTES + 2]);
    let short = raw(gpu, &vec![0u8; INKLING2_Q8_ROW_BYTES - 2]);
    let eight: Vec<GpuTensor> = (0..KVH).map(|_| raw(gpu, &vec![0u8; ring * 256])).collect();
    let slots = raw(gpu, &vec![0u8; n * 4]);
    let dists = raw(gpu, &vec![0u8; n * 4]);
    let s = scratch(gpu, 1);
    let call = |gpu: &mut Gpu, k: &[GpuTensor], v: &[GpuTensor]| {
        gpu.inkling2_attn_decode_fa2_q8(
            &ops.q,
            k,
            v,
            Fa2Bias::Rel {
                rel: &ops.rel,
                table: &ops.table,
                sink: &ops.sink,
                dists: &dists,
                n_rel: NREL,
                n_extent: EXT,
            },
            &slots,
            &s.lse,
            &s.oacc,
            &s.out,
            n,
            2,
        )
    };
    assert!(
        call(gpu, &eight, &eight).is_err(),
        "eight head planes accepted by the Q8 launcher"
    );
    assert!(
        call(
            gpu,
            std::slice::from_ref(&ragged),
            std::slice::from_ref(&good)
        )
        .is_err(),
        "ragged K plane accepted"
    );
    assert!(
        call(
            gpu,
            std::slice::from_ref(&good),
            std::slice::from_ref(&short)
        )
        .is_err(),
        "sub-row V plane accepted"
    );
    assert!(call(gpu, &[], &[]).is_err(), "empty plane lists accepted");
    // pos launcher: a plane shorter than ring * 1088 is refused.
    let pos_t = raw(gpu, &pos_bytes(3));
    let big_ring = ring * 2;
    let r = gpu.inkling2_attn_decode_fa2_pos_q8(&Inkling2Fa2DecodePos {
        q: &ops.q,
        k_cache: std::slice::from_ref(&good),
        v_cache: std::slice::from_ref(&good),
        rel: &ops.rel,
        table: &ops.table,
        sink: &ops.sink,
        lse: &s.lse,
        oacc: &s.oacc,
        out: &s.out,
        addr: Inkling2DecodeAddr {
            pos: &pos_t,
            ring_rows: big_ring as u32,
        },
        n_rel: NREL,
        n_extent: EXT,
        split_cap: 2,
    });
    assert!(r.is_err(), "pos Q8 plane smaller than ring * 1088 accepted");
    let r = gpu.inkling2_attn_decode_fa2_pos_q8(&Inkling2Fa2DecodePos {
        q: &ops.q,
        k_cache: &eight,
        v_cache: &eight,
        rel: &ops.rel,
        table: &ops.table,
        sink: &ops.sink,
        lse: &s.lse,
        oacc: &s.oacc,
        out: &s.out,
        addr: Inkling2DecodeAddr {
            pos: &pos_t,
            ring_rows: ring as u32,
        },
        n_rel: NREL,
        n_extent: EXT,
        split_cap: 2,
    });
    assert!(r.is_err(), "pos Q8 launcher accepted eight planes");
    free_scr(gpu, s);
    free_all(
        gpu,
        eight
            .into_iter()
            .chain([good, ragged, short, slots, dists, pos_t]),
    );
    ops.free(gpu);
}

// ---------------------------------------------------------------------------
// device-position path
// ---------------------------------------------------------------------------

fn split_cap(ring: usize, long: usize) -> usize {
    (1..=ring)
        .map(|n| inkling2_attn_fa2_splits(n, long))
        .max()
        .unwrap()
        .min(MAX_SPLITS)
}

struct PosFx {
    ring: usize,
    kh: Vec<GpuTensor>,
    vh: Vec<GpuTensor>,
    kq_t: GpuTensor,
    vq_t: GpuTensor,
    pos: GpuTensor,
}

impl PosFx {
    fn new(gpu: &mut Gpu, rng: &mut Lcg, ring: usize, fault: Fault) -> Self {
        let kq = q8_plane(rng, ring, 1.5);
        let vq = q8_plane(rng, ring, 1.0);
        let kh = dequant(&kq, ring).iter().map(|b| raw(gpu, b)).collect();
        let vh = dequant(&vq, ring).iter().map(|b| raw(gpu, b)).collect();
        let kq_t = raw(gpu, &apply_fault(&kq, ring, fault));
        let vq_t = raw(gpu, &apply_fault(&vq, ring, fault));
        let pos = raw(gpu, &pos_bytes(0));
        Self {
            ring,
            kh,
            vh,
            kq_t,
            vq_t,
            pos,
        }
    }

    /// F16 launcher on the dequantized planes vs the Q8 launcher on the bytes.
    fn case(&self, gpu: &mut Gpu, ops: &Ops, pos: usize, tag: &str) -> Result<(), String> {
        let ctx = format!("pos ring {} pos {pos} {tag}", self.ring);
        put(gpu, &self.pos, &pos_bytes(pos));
        let cap = split_cap(self.ring, inkling2_attn_fa2_long_splits(&gpu.arch_caps));
        let tagv = (pos as u32) ^ 0xa5a5;
        let s16 = scratch(gpu, tagv);
        gpu.inkling2_attn_decode_fa2_pos(&Inkling2Fa2DecodePos {
            q: &ops.q,
            k_cache: &self.kh,
            v_cache: &self.vh,
            rel: &ops.rel,
            table: &ops.table,
            sink: &ops.sink,
            lse: &s16.lse,
            oacc: &s16.oacc,
            out: &s16.out,
            addr: Inkling2DecodeAddr {
                pos: &self.pos,
                ring_rows: self.ring as u32,
            },
            n_rel: NREL,
            n_extent: EXT,
            split_cap: cap,
        })
        .expect("fa2 pos f16");
        let o16 = read_scr(gpu, &s16);
        assert_finite_nonzero(&o16, &ctx);
        let s8 = scratch(gpu, tagv);
        gpu.inkling2_attn_decode_fa2_pos_q8(&Inkling2Fa2DecodePos {
            q: &ops.q,
            k_cache: std::slice::from_ref(&self.kq_t),
            v_cache: std::slice::from_ref(&self.vq_t),
            rel: &ops.rel,
            table: &ops.table,
            sink: &ops.sink,
            lse: &s8.lse,
            oacc: &s8.oacc,
            out: &s8.out,
            addr: Inkling2DecodeAddr {
                pos: &self.pos,
                ring_rows: self.ring as u32,
            },
            n_rel: NREL,
            n_extent: EXT,
            split_cap: cap,
        })
        .expect("fa2 pos q8");
        let o8 = read_scr(gpu, &s8);
        free_scr(gpu, s16);
        free_scr(gpu, s8);
        compare(&o16, &o8).map_err(|e| format!("[{ctx}] {e}"))
    }

    fn free(self, gpu: &mut Gpu) {
        free_all(
            gpu,
            self.kh
                .into_iter()
                .chain(self.vh)
                .chain([self.kq_t, self.vq_t, self.pos]),
        );
    }
}

fn pos_suite(gpu: &mut Gpu, seed: u64) {
    let mut rng = Lcg(seed);
    let ops = Ops::new(gpu, &mut rng);
    let mut cases = 0usize;

    // Full-context ring: key counts across every split band (n = pos + 1).
    let big = PosFx::new(gpu, &mut rng, 4224, Fault::None);
    for n in [
        1usize, 2, 64, 65, 127, 128, 129, 191, 192, 193, 2047, 2048, 2049, 4095, 4096, 4097, 4224,
    ] {
        big.case(gpu, &ops, n - 1, "global")
            .unwrap_or_else(|e| panic!("{e}"));
        cases += 1;
    }
    big.free(gpu);

    // SWA rings, including positions past the wrap and band crossings at the cap.
    for (ring, positions) in [
        (256usize, vec![0usize, 127, 128, 255, 256, 257, 700, 1023]),
        (130, vec![127, 128, 129, 130, 131, 400]),
        (
            1024,
            vec![190, 191, 192, 1022, 1023, 1024, 1025, 2047, 2048, 5000],
        ),
    ] {
        let fx = PosFx::new(gpu, &mut rng, ring, Fault::None);
        for p in positions {
            fx.case(gpu, &ops, p, "swa ring")
                .unwrap_or_else(|e| panic!("{e}"));
            cases += 1;
        }
        fx.free(gpu);
    }

    // Planted faults on a wrapped ring (positive control: Fault::None above).
    for fault in [Fault::Scale { row: 700 % 256 }, Fault::Stride128] {
        let fx = PosFx::new(gpu, &mut rng, 256, fault);
        let r = fx.case(gpu, &ops, 700, "planted");
        assert!(
            r.is_err(),
            "planted fault {fault:?} (pos path) NOT detected"
        );
        fx.free(gpu);
    }
    ops.free(gpu);
    eprintln!("inkling2_q8_decode pos: {cases} bitwise cases, planted faults detected");
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires gfx1201"]
fn q8_decode_map_matches_f16_dequant_gfx1201() {
    let Some(mut gpu) = card(&["gfx1201"]) else {
        return;
    };
    map_suite(&mut gpu, 0x51_0001);
}

#[test]
#[ignore = "requires gfx1201"]
fn q8_decode_pos_matches_f16_dequant_gfx1201() {
    let Some(mut gpu) = card(&["gfx1201"]) else {
        return;
    };
    pos_suite(&mut gpu, 0x51_0002);
}

#[test]
#[ignore = "requires gfx1201"]
fn q8_decode_refuses_malformed_operands_gfx1201() {
    let Some(mut gpu) = card(&["gfx1201"]) else {
        return;
    };
    refusal_suite(&mut gpu);
}

#[test]
#[ignore = "requires gfx1100 or gfx1151"]
fn q8_decode_map_matches_f16_dequant_gfx11() {
    let Some(mut gpu) = card(&["gfx1100", "gfx1151"]) else {
        return;
    };
    map_suite(&mut gpu, 0x51_1001);
}

#[test]
#[ignore = "requires gfx1100 or gfx1151"]
fn q8_decode_pos_matches_f16_dequant_gfx11() {
    let Some(mut gpu) = card(&["gfx1100", "gfx1151"]) else {
        return;
    };
    pos_suite(&mut gpu, 0x51_1002);
}

#[test]
#[ignore = "requires gfx1100 or gfx1151"]
fn q8_decode_refuses_malformed_operands_gfx11() {
    let Some(mut gpu) = card(&["gfx1100", "gfx1151"]) else {
        return;
    };
    refusal_suite(&mut gpu);
}
