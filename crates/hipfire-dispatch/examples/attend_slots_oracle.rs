// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-941 gate: lane row addressing of `Step::Attend` (`AttnParams::slots`)
//! and of `Step::SandwichAttention` (`KvRoute::Slots`) on every KV tier with
//! slot kernels: q8, bf16, fwht2/3/4 (fp8 runs on gfx1201 only, head_dim 256
//! only — its writer/reader kernels pin a fixed 32 lanes x 8 dims per head).
//!
//! A case puts `L` lanes in one slot arena (slot `s` at `s * (CAP + GAP)`
//! positions of the K and V arenas; the GAP positions hold 0xFF, a NaN in
//! every tier) and runs one epoch of rows: one row per lane (AR), blocks of
//! consecutive rows per lane (verify), or a mix of both, in a row order that
//! interleaves the lanes. The one-sequence prefill writes each lane's history
//! (positions `0..h`) into the lane's own cache, and the arena gets a copy.
//! Checks of `Step::Attend` per case:
//!   1. one lane: the K/V slab and the output rows of each lane are BIT-equal
//!      to the same slot route on the lane's own cache with one descriptor
//!      (the addressing is exact); the GAP bytes stay 0xFF.
//!   2. one sequence: the K/V slab is BIT-equal and the output rows are within
//!      `TOL` of `Step::Attend` without slots (decode for one row, batched for
//!      a block, windowed on sliding layers). The max abs diff and max ULP are
//!      printed. FWHT and fp8 have no one-sequence windowed kernel. A separate
//!      slot check changes only finite K/V prefix rows below the window,
//!      compares output bits, then drops the window and requires the output
//!      bits to change. A one-row lane takes the decode writer there, so only
//!      block slabs must be BIT-equal.
//!      Q8 slot rows must also match f64 CPU attention over the lane's
//!      slab within `CPU_TOL`.
//!
//! Checks of `Step::SandwichAttention` (Q8 projections on the Wide ladder):
//!   3. attend-only (KV sharing, `kv_proj: None`): both arenas stay
//!      BIT-unchanged and the output is BIT-equal to `run_attend_only` with
//!      slots on the op's own Q.
//!   4. with K/V projections: the arenas and the output are BIT-equal to
//!      `Step::Attend` with slots on the op's own Q/K/V and a copy of the arenas.
//!
//! cargo run --release -p hipfire-dispatch --features test-utils --example attend_slots_oracle
//! Exit 0 = all pass, 1 = a check failed, 2 = launch error. Skips without a GPU.

use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::attention::{AttentionFamily, AttnParams, AttnSlots};
use hipfire_dispatch::families::gemv::WeightRef;
use hipfire_dispatch::families::kv_tier::{F32AttnPolicy, KvTierInputs, KvTierPlan};
use hipfire_dispatch::pipeline::sandwich::{
    execute_sandwich_attention_partial, KvProjection, KvRoute, Rope, RopeKind, SandwichAttentionOp,
    SandwichKv, SandwichRoute, SandwichStream,
};
use hipfire_dispatch::pipeline::{execute_steps, RowsRoute, Step};
use rdna_compute::kv_slots::KvSlotDesc;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Positions of one lane, and the NaN positions between two slots.
const CAP: usize = 2048;
const GAP: usize = 16;
const TOL: f32 = 2e-2;
/// Max abs diff of Q8 slot rows against the f64 CPU reference (as in
/// `rdna-compute` `verify_gemma4_lanes`).
const CPU_TOL: f32 = 1e-4;
const HIDDEN: usize = 512;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Tier {
    Q8,
    Bf16,
    Fwht2,
    Fwht3,
    Fwht4,
    Fp8,
}

impl Tier {
    const ALL: [Tier; 6] = [
        Tier::Q8,
        Tier::Bf16,
        Tier::Fwht2,
        Tier::Fwht3,
        Tier::Fwht4,
        Tier::Fp8,
    ];

    fn fwht(self) -> bool {
        matches!(self, Tier::Fwht2 | Tier::Fwht3 | Tier::Fwht4)
    }

    /// head_dim envelope of the tier's batched tile.
    fn admits(self, hd: usize) -> bool {
        match self {
            Tier::Fwht3 => hd == 256,
            Tier::Fwht2 | Tier::Fwht4 => hd == 128 || hd == 256,
            // The fp8 writer/reader kernels pin a fixed 32 lanes x 8 dims
            // per head whatever head_dim says: head_dim 256 only, the same
            // envelope the KV pool refuses anything else at allocation.
            Tier::Fp8 => hd == 256,
            _ => true,
        }
    }

    fn k_stride(self, nkv: usize, hd: usize) -> usize {
        match self {
            Tier::Q8 => nkv * hd / 32 * 34,
            Tier::Bf16 => nkv * hd * 2,
            Tier::Fp8 => nkv * (hd + 2),
            Tier::Fwht2 => nkv * (4 + hd / 4),
            Tier::Fwht3 => nkv * (4 + hd * 3 / 8),
            Tier::Fwht4 => nkv * (4 + hd / 2),
        }
    }

    fn v_stride(self, nkv: usize, hd: usize) -> usize {
        if self.fwht() {
            nkv * hd / 32 * 34
        } else {
            self.k_stride(nkv, hd)
        }
    }

    /// `windowed` takes the tier's windowed one-sequence keys (q8, bf16).
    fn inputs(self, rows: usize, pos: usize, window: usize, windowed: bool) -> KvTierInputs {
        KvTierInputs {
            quant_asym4: self == Tier::Fwht4,
            quant_asym3: self == Tier::Fwht3,
            quant_asym2: self == Tier::Fwht2,
            quant_q8: self == Tier::Q8,
            quant_fwht: self.fwht(),
            quant_hfq4: false,
            quant_q4: false,
            quant_int8: false,
            quant_hfq8: false,
            quant_bf16: self == Tier::Bf16,
            quant_fp8: self == Tier::Fp8,
            f32_policy: F32AttnPolicy::Simple,
            v_mode_bits: 8,
            pos,
            flash_mode: 1,
            capture_mode: false,
            batch_size: rows,
            is_tree: false,
            is_boundary: false,
            q8_windowed: windowed,
            window: window as i32,
        }
    }
}

struct Shape {
    name: &'static str,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: usize,
}

/// Gemma 4 26B-A4B sliding and full layers, plus head_dim 128/512 windowed
/// coverage for the supported slot tiers.
const SHAPES: [Shape; 6] = [
    Shape {
        name: "hd128 w0",
        nh: 8,
        nkv: 2,
        hd: 128,
        window: 0,
    },
    Shape {
        name: "hd128 w96",
        nh: 8,
        nkv: 2,
        hd: 128,
        window: 96,
    },
    Shape {
        name: "hd256 w0",
        nh: 16,
        nkv: 8,
        hd: 256,
        window: 0,
    },
    Shape {
        name: "hd256 w1024",
        nh: 16,
        nkv: 8,
        hd: 256,
        window: 1024,
    },
    Shape {
        name: "hd512 w0",
        nh: 16,
        nkv: 2,
        hd: 512,
        window: 0,
    },
    Shape {
        name: "hd512 w1024",
        nh: 16,
        nkv: 2,
        hd: 512,
        window: 1024,
    },
];

/// `(history length, rows)` of each lane.
const LAYOUTS: [(&str, &[(usize, usize)]); 4] = [
    ("ar1", &[(1500, 1)]),
    ("ar5", &[(0, 1), (1, 1), (1023, 1), (1024, 1), (2000, 1)]),
    ("verify4x4", &[(1020, 4), (5, 4), (1500, 4), (300, 4)]),
    (
        "mixed64",
        &[
            (100, 1),
            (1010, 15),
            (2000, 2),
            (7, 9),
            (1500, 1),
            (600, 20),
            (1023, 8),
            (40, 8),
        ],
    ),
];

type R<T> = Result<T, String>;

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    fn f(&mut self) -> f32 {
        ((self.next() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

fn e<E: std::fmt::Debug>(what: &str) -> impl FnOnce(E) -> String + '_ {
    move |err| format!("{what}: {err:?}")
}

fn upload_i32(gpu: &mut Gpu, data: &[i32]) -> R<GpuTensor> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    gpu.upload_raw(&bytes, &[bytes.len()])
        .map_err(e("upload i32"))
}

fn upload_descs(gpu: &mut Gpu, descs: &[KvSlotDesc]) -> R<GpuTensor> {
    let bytes: Vec<u8> = descs
        .iter()
        .flat_map(|d| {
            let mut b = Vec::with_capacity(32);
            b.extend(d.block_table.to_le_bytes());
            b.extend(d.legacy_k_base.to_le_bytes());
            b.extend(d.legacy_v_base.to_le_bytes());
            b.extend(d.seq_len.to_le_bytes());
            b.extend(d.page_tokens.to_le_bytes());
            b
        })
        .collect();
    gpu.upload_raw(&bytes, &[bytes.len()])
        .map_err(e("upload descs"))
}

fn desc(k_base: usize, v_base: usize, seq_len: usize) -> KvSlotDesc {
    KvSlotDesc {
        block_table: 0,
        legacy_k_base: k_base as u64,
        legacy_v_base: v_base as u64,
        seq_len: seq_len as i32,
        page_tokens: 0,
    }
}

/// Monotone integer image of an f32, for ULP distances.
fn ordered(x: f32) -> i64 {
    let i = x.to_bits() as i32;
    if i < 0 {
        -((i & 0x7fff_ffff) as i64)
    } else {
        i as i64
    }
}

/// `(max abs diff, max ULP, all finite)` of `got` against `want`.
fn diff(got: &[f32], want: &[f32]) -> (f32, i64, bool) {
    got.iter()
        .zip(want)
        .fold((0.0, 0, true), |(m, u, fin), (&a, &b)| {
            (
                m.max((a - b).abs()),
                u.max((ordered(a) - ordered(b)).abs()),
                fin && a.is_finite() && b.is_finite(),
            )
        })
}

fn q8_slot_error(slots: &[f32], cpu: &[f32]) -> R<f32> {
    let (abs, _, finite) = diff(slots, cpu);
    if !finite {
        return Err("non-finite Q8 slot output or CPU reference".into());
    }
    Ok(abs)
}

#[test]
fn q8_rejects_nonfinite_slot_or_cpu_values_even_when_other_elements_match() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(q8_slot_error(&[1., 2.], &[1., bad]).is_err());
        assert!(q8_slot_error(&[1., bad], &[1., 2.]).is_err());
    }
    assert_eq!(q8_slot_error(&[1., 2.], &[1., 2.25]), Ok(0.25));
}

/// Exact output equality is a bitwise claim, including signed zero and NaNs.
fn bits_equal(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Device buffers shared by every run of one shape.
struct Scratch {
    partials: GpuTensor,
    signs1: GpuTensor,
    signs2: GpuTensor,
}

/// One `Step::Attend` (write and attend) of `rows` rows.
#[allow(clippy::too_many_arguments)]
fn step_attend(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    s: &Shape,
    tier: Tier,
    sc: &Scratch,
    windowed_keys: bool,
    caches: (&GpuTensor, &GpuTensor),
    qkv: (&GpuTensor, &GpuTensor, &GpuTensor),
    out: &GpuTensor,
    positions: &[usize],
    slots: Option<AttnSlots<'_>>,
) -> R<()> {
    let rows = positions.len();
    let pos0 = positions[0];
    let max_ctx = positions.iter().max().unwrap() + 1;
    let plan = KvTierPlan::derive(tier.inputs(rows, pos0, s.window, windowed_keys))
        .map_err(e("derive"))?;
    let pos_t = upload_i32(
        gpu,
        &positions.iter().map(|&p| p as i32).collect::<Vec<_>>(),
    )?;
    let fwht = tier.fwht();
    let io = AttnParams {
        q: qkv.0,
        k: qkv.1,
        v: qkv.2,
        k_cache: caches.0,
        v_cache: caches.1,
        k_scales: None,
        v_scales: None,
        pos_buf: &pos_t.buf,
        pos: pos0,
        positions: Some(&pos_t),
        n_heads: s.nh,
        n_kv_heads: s.nkv,
        head_dim: s.hd,
        physical_cap: CAP,
        batch_size: rows,
        max_ctx_len: max_ctx,
        flash_partials: Some(&sc.partials),
        givens_cos: fwht.then_some(&sc.signs1),
        givens_sin: fwht.then_some(&sc.signs2),
        tree_bias: None,
        block_start: 0,
        block_cols: 0,
        output_gate: None,
        output_awq_scale: None,
        output: out,
        slots,
    };
    let r = execute_steps(gpu, ctx, &[Step::Attend { plan, io }]).map_err(e("Step::Attend"));
    let _ = gpu.free_tensor(pos_t);
    r
}

/// Prefill `h` history rows of random K/V into one lane's own caches with the
/// one-sequence route, in chunks.
#[allow(clippy::too_many_arguments)]
fn write_history(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    s: &Shape,
    tier: Tier,
    sc: &Scratch,
    rng: &mut Rng,
    caches: (&GpuTensor, &GpuTensor),
    h: usize,
) -> R<()> {
    const CHUNK: usize = 512;
    let windowed = s.window > 0 && matches!(tier, Tier::Q8 | Tier::Bf16);
    let mut start = 0;
    while start < h {
        let n = CHUNK.min(h - start);
        let q = gpu
            .upload_f32(&rng.vec(n * s.nh * s.hd, 1.0), &[n * s.nh * s.hd])
            .map_err(e("q"))?;
        let k = gpu
            .upload_f32(&rng.vec(n * s.nkv * s.hd, 1.0), &[n * s.nkv * s.hd])
            .map_err(e("k"))?;
        let v = gpu
            .upload_f32(&rng.vec(n * s.nkv * s.hd, 1.0), &[n * s.nkv * s.hd])
            .map_err(e("v"))?;
        let out = gpu
            .alloc_tensor(&[n * s.nh * s.hd], DType::F32)
            .map_err(e("out"))?;
        let positions: Vec<usize> = (start..start + n).collect();
        let r = step_attend(
            gpu,
            ctx,
            s,
            tier,
            sc,
            windowed,
            caches,
            (&q, &k, &v),
            &out,
            &positions,
            None,
        );
        for t in [q, k, v, out] {
            let _ = gpu.free_tensor(t);
        }
        r?;
        start += n;
    }
    Ok(())
}

/// Rows of the epoch: `(lane, position)`, round robin over the lanes from the
/// last lane, so `row_slot` is not monotone.
fn epoch_rows(lanes: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let max_k = lanes.iter().map(|l| l.1).max().unwrap();
    let mut rows = Vec::new();
    for j in 0..max_k {
        for (l, &(h, k)) in lanes.iter().enumerate().rev() {
            if j < k {
                rows.push((l, h + j));
            }
        }
    }
    rows
}

struct Arena {
    k: Vec<u8>,
    v: Vec<u8>,
    k_slot: usize,
    v_slot: usize,
}

impl Arena {
    fn new(n: usize, k_stride: usize, v_stride: usize) -> Self {
        let (k_slot, v_slot) = ((CAP + GAP) * k_stride, (CAP + GAP) * v_stride);
        Arena {
            k: vec![0xff; n * k_slot],
            v: vec![0xff; n * v_slot],
            k_slot,
            v_slot,
        }
    }
}

/// The K/V bytes of one lane's slab, or of the gaps.
fn slab(bytes: &[u8], slot: usize, lane: usize, stride: usize) -> &[u8] {
    &bytes[lane * slot..lane * slot + CAP * stride]
}

fn gaps_intact(bytes: &[u8], slot: usize, stride: usize) -> bool {
    bytes
        .chunks(slot)
        .all(|c| c[CAP * stride..].iter().all(|&b| b == 0xff))
}

/// Random Q8_0 weight `[m, k]` with small scales.
fn q8_weight(rng: &mut Rng, m: usize, k: usize) -> Vec<u8> {
    let mut w = vec![0u8; m * k / 32 * 34];
    for blk in w.chunks_exact_mut(34) {
        let scale = rdna_compute::kv_slots::half_from_f32(0.0005 + 0.001 * rng.f().abs());
        blk[..2].copy_from_slice(&scale.to_le_bytes());
        for b in &mut blk[2..] {
            *b = ((rng.next() % 255) as i32 - 127) as i8 as u8;
        }
    }
    w
}

fn f16_to_f32(bits: u16) -> f32 {
    let (sign, exp, mant) = (
        (bits >> 15) as u32,
        ((bits >> 10) & 0x1f) as i32,
        (bits & 0x3ff) as f32,
    );
    let mag = match exp {
        0 => mant * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    };
    if sign == 1 {
        -mag
    } else {
        mag
    }
}

/// CPU attention (f64) of rows at `pos` over one lane's Q8_0 K/V slab, the
/// ground truth that decides which kernel is off when two kernels disagree.
fn cpu_q8(s: &Shape, q: &[f32], k: &[u8], v: &[u8], pos: &[usize]) -> Vec<f32> {
    let row_bytes = s.nkv * s.hd / 32 * 34;
    let rows = pos.iter().max().map_or(0, |p| p + 1);
    let deq = |cache: &[u8]| -> Vec<f64> {
        (0..rows * s.nkv * s.hd)
            .map(|i| {
                let (t, c) = (i / (s.nkv * s.hd), i % (s.nkv * s.hd));
                let b = &cache[t * row_bytes + c / 32 * 34..];
                f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64 * (b[2 + c % 32] as i8) as f64
            })
            .collect()
    };
    let (kf, vf) = (deq(k), deq(v));
    let at = |t: usize, kv_h: usize| (t * s.nkv + kv_h) * s.hd;
    let scale = 1.0 / (s.hd as f64).sqrt();
    let mut out = vec![0f32; pos.len() * s.nh * s.hd];
    for (r, &p) in pos.iter().enumerate() {
        let lo = if s.window > 0 {
            (p + 1).saturating_sub(s.window)
        } else {
            0
        };
        for h in 0..s.nh {
            let kv_h = h / (s.nh / s.nkv);
            let qh = &q[(r * s.nh + h) * s.hd..][..s.hd];
            let scores: Vec<f64> = (lo..=p)
                .map(|t| {
                    let kt = &kf[at(t, kv_h)..][..s.hd];
                    qh.iter().zip(kt).map(|(&a, &b)| a as f64 * b).sum::<f64>() * scale
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            let mut acc = vec![0f64; s.hd];
            for (t, w) in (lo..=p).zip(&e) {
                for (a, &x) in acc.iter_mut().zip(&vf[at(t, kv_h)..][..s.hd]) {
                    *a += w * x;
                }
            }
            for (d, a) in acc.iter().enumerate() {
                out[(r * s.nh + h) * s.hd + d] = (a / sum) as f32;
            }
        }
    }
    out
}

struct Case<'a> {
    s: &'a Shape,
    tier: Tier,
    layout: (&'static str, &'static [(usize, usize)]),
}

fn q8_multirow_writer_case(c: &Case<'_>) -> bool {
    c.tier == Tier::Q8 && c.s.name == "hd128 w0" && c.layout.0 == "mixed64"
}

/// Checks 1 and 2 for one case, then 3 and 4 for the larger layouts.
fn run_case(gpu: &mut Gpu, ctx: &DispatchCtx, sc: &Scratch, c: &Case) -> R<bool> {
    let (s, tier) = (c.s, c.tier);
    let (lname, lanes) = c.layout;
    let (ks, vs) = (tier.k_stride(s.nkv, s.hd), tier.v_stride(s.nkv, s.hd));
    let mut rng = Rng(0x941 ^ (s.hd as u32) << 8 ^ s.window as u32 ^ (tier as u32) << 20);
    let (q_dim, kv_dim) = (s.nh * s.hd, s.nkv * s.hd);

    // Histories through the one-sequence prefill, then the arena copy.
    let mut arena = Arena::new(lanes.len(), ks, vs);
    let mut hist = Vec::new();
    for (l, &(h, _)) in lanes.iter().enumerate() {
        let kc = gpu
            .upload_raw(&vec![0u8; CAP * ks], &[CAP * ks])
            .map_err(e("lane k"))?;
        let vc = gpu
            .upload_raw(&vec![0u8; CAP * vs], &[CAP * vs])
            .map_err(e("lane v"))?;
        write_history(gpu, ctx, s, tier, sc, &mut rng, (&kc, &vc), h)?;
        let kb = gpu.download_raw_bytes(&kc).map_err(e("dl k"))?;
        let vb = gpu.download_raw_bytes(&vc).map_err(e("dl v"))?;
        arena.k[l * arena.k_slot..l * arena.k_slot + CAP * ks].copy_from_slice(&kb);
        arena.v[l * arena.v_slot..l * arena.v_slot + CAP * vs].copy_from_slice(&vb);
        hist.push((kb, vb));
        for t in [kc, vc] {
            let _ = gpu.free_tensor(t);
        }
    }

    // The epoch through the slot route.
    let rows = epoch_rows(lanes);
    let n = rows.len();
    let q = rng.vec(n * q_dim, 2.0);
    let k = rng.vec(n * kv_dim, 1.0);
    let v = rng.vec(n * kv_dim, 1.0);
    let descs: Vec<KvSlotDesc> = lanes
        .iter()
        .enumerate()
        .map(|(l, &(h, kn))| desc(l * arena.k_slot, l * arena.v_slot, h + kn))
        .collect();
    let row_slot: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
    let positions: Vec<usize> = rows.iter().map(|r| r.1).collect();
    let mut reject_ok = true;
    for (&slot, &pos) in row_slot.iter().zip(&positions) {
        let d = &descs[slot as usize];
        assert!(pos < CAP && pos < d.seq_len as usize);
        if matches!(tier, Tier::Bf16 | Tier::Fp8) {
            assert_eq!(d.legacy_k_base, d.legacy_v_base);
        }
    }
    let mut prefix_ok = true;
    let (got_k, got_v, got_out) = {
        let ka = gpu
            .upload_raw(&arena.k, &[arena.k.len()])
            .map_err(e("arena k"))?;
        let va = gpu
            .upload_raw(&arena.v, &[arena.v.len()])
            .map_err(e("arena v"))?;
        let mut qt = gpu.upload_f32(&q, &[q.len()]).map_err(e("q"))?;
        let kt = gpu.upload_f32(&k, &[k.len()]).map_err(e("k"))?;
        let vt = gpu.upload_f32(&v, &[v.len()]).map_err(e("v"))?;
        let out = gpu.alloc_tensor(&[q.len()], DType::F32).map_err(e("out"))?;
        let dt = upload_descs(gpu, &descs)?;
        let rt = upload_i32(gpu, &row_slot)?;
        let slots = AttnSlots {
            slot_descs: &dt,
            row_slot: &rt,
        };
        if q8_multirow_writer_case(c) {
            qt.dtype = DType::F16;
            let result = step_attend(
                gpu,
                ctx,
                s,
                tier,
                sc,
                false,
                (&ka, &va),
                (&qt, &kt, &vt),
                &out,
                &positions,
                Some(slots),
            );
            qt.dtype = DType::F32;
            let rejected = result.is_err_and(|msg| msg.contains("slot Q"));
            let k_same = gpu.download_raw_bytes(&ka).map_err(e("reject K"))? == arena.k;
            let v_same = gpu.download_raw_bytes(&va).map_err(e("reject V"))? == arena.v;
            reject_ok = rejected && k_same && v_same;
            println!(
                "  {} {} Q8 Step::Attend rejected={rejected} cache unchanged={k_same}/{v_same}",
                if reject_ok { "PASS" } else { "FAIL" },
                s.name
            );
        }
        step_attend(
            gpu,
            ctx,
            s,
            tier,
            sc,
            false,
            (&ka, &va),
            (&qt, &kt, &vt),
            &out,
            &positions,
            Some(slots),
        )?;
        let r = (
            gpu.download_raw_bytes(&ka).map_err(e("dl ka"))?,
            gpu.download_raw_bytes(&va).map_err(e("dl va"))?,
            gpu.download_f32(&out).map_err(e("dl out"))?,
        );
        if lname == "ar1" && s.window > 0 && (tier.fwht() || tier == Tier::Fp8) {
            // Repeat a finite history row below the window. A masked NaN V can
            // propagate through a zero weight on the boundary tile.
            let excluded = positions[0] + 1 - s.window;
            assert!(excluded > 0);
            let perturb = |cache: &[u8], stride: usize| {
                let mut bytes = cache.to_vec();
                let edge = &cache[excluded * stride..(excluded + 1) * stride];
                for row in bytes[..excluded * stride].chunks_exact_mut(stride) {
                    row.copy_from_slice(edge);
                }
                bytes
            };
            let pk = gpu
                .upload_raw(&perturb(&arena.k, ks), &[arena.k.len()])
                .map_err(e("prefix K"))?;
            let pv = gpu
                .upload_raw(&perturb(&arena.v, vs), &[arena.v.len()])
                .map_err(e("prefix V"))?;
            // A window one token too short also ignores the prefix, but loses this row.
            let mut edge = arena.v.clone();
            edge.copy_within((excluded - 1) * vs..excluded * vs, excluded * vs);
            let ev = gpu
                .upload_raw(&edge, &[edge.len()])
                .map_err(e("window edge V"))?;
            let mut probe = |shape: &Shape, caches: (&GpuTensor, &GpuTensor)| -> R<Vec<f32>> {
                step_attend(
                    gpu,
                    ctx,
                    shape,
                    tier,
                    sc,
                    false,
                    caches,
                    (&qt, &kt, &vt),
                    &out,
                    &positions,
                    Some(slots),
                )?;
                gpu.download_f32(&out).map_err(e("prefix output"))
            };
            let changed = probe(s, (&pk, &pv))?;
            let excluded_ignored = bits_equal(&r.2, &changed);
            let included = probe(s, (&ka, &ev))?;
            let edge_detected = !bits_equal(&r.2, &included);
            let full = Shape { window: 0, ..*s };
            let original_full = probe(&full, (&ka, &va))?;
            let changed_full = probe(&full, (&pk, &pv))?;
            let full_detects = !bits_equal(&original_full, &changed_full);
            let shortened = Shape {
                window: s.window - 1,
                ..*s
            };
            let short_base = probe(&shortened, (&ka, &va))?;
            let short_perturbed = probe(&shortened, (&ka, &ev))?;
            let shortened_ignores = bits_equal(&short_base, &short_perturbed);
            let probe_finite =
                r.2.iter()
                    .chain(&changed)
                    .chain(&included)
                    .chain(&original_full)
                    .chain(&changed_full)
                    .chain(&short_base)
                    .chain(&short_perturbed)
                    .all(|x| x.is_finite());
            prefix_ok = excluded_ignored
                && edge_detected
                && full_detects
                && shortened_ignores
                && probe_finite;
            println!("  {} {} {tier:?} excluded-prefix ignored={excluded_ignored} window=0 detects={full_detects} included-edge={edge_detected} shortened-window ignores-edge={shortened_ignores} finite={probe_finite}", if prefix_ok {"PASS"} else {"FAIL"}, s.name);
            for t in [pk, pv, ev] {
                let _ = gpu.free_tensor(t);
            }
        }
        for t in [ka, va, qt, kt, vt, out, dt, rt] {
            let _ = gpu.free_tensor(t);
        }
        r
    };

    let gaps_ok = gaps_intact(&got_k, arena.k_slot, ks) && gaps_intact(&got_v, arena.v_slot, vs);
    if !gaps_ok {
        println!(
            "  FAIL {} {:?} {lname}: a slot write left its slab",
            s.name, tier
        );
    }
    let mut ok = gaps_ok && prefix_ok && reject_ok;
    let one_seq = s.window == 0 || matches!(tier, Tier::Q8 | Tier::Bf16);
    let (mut lane_bits, mut seq_bits, mut seq_abs, mut seq_ulp, mut finite) =
        (true, true, 0f32, 0i64, true);
    let mut decode_kv_diff = 0usize;
    // Q8 only: max abs of the slot rows and of the one-sequence rows against the CPU.
    let (mut cpu_slot, mut cpu_seq) = (0f32, 0f32);
    for (l, &(h, kn)) in lanes.iter().enumerate() {
        let idx: Vec<usize> = (0..n).filter(|&r| rows[r].0 == l).collect();
        let gather = |src: &[f32], w: usize| -> Vec<f32> {
            idx.iter()
                .flat_map(|&r| src[r * w..(r + 1) * w].iter().copied())
                .collect()
        };
        let (lq, lk, lv) = (gather(&q, q_dim), gather(&k, kv_dim), gather(&v, kv_dim));
        let want_out = gather(&got_out, q_dim);
        let cpu = (tier == Tier::Q8).then(|| {
            cpu_q8(
                s,
                &lq,
                slab(&got_k, arena.k_slot, l, ks),
                slab(&got_v, arena.v_slot, l, vs),
                &(h..h + kn).collect::<Vec<_>>(),
            )
        });
        if let Some(cpu) = &cpu {
            cpu_slot = cpu_slot.max(q8_slot_error(&want_out, cpu)?);
        }
        let lpos: Vec<usize> = idx.iter().map(|&r| rows[r].1).collect();
        debug_assert_eq!(lpos, (h..h + kn).collect::<Vec<_>>());
        let lane_k = slab(&got_k, arena.k_slot, l, ks);
        let lane_v = slab(&got_v, arena.v_slot, l, vs);
        // Check 1 (`slots: Some`) and check 2 (`None`) on the lane's own cache.
        for single in [true, false] {
            if !single && !one_seq {
                continue;
            }
            let kc = gpu
                .upload_raw(&hist[l].0, &[CAP * ks])
                .map_err(e("lane k"))?;
            let vc = gpu
                .upload_raw(&hist[l].1, &[CAP * vs])
                .map_err(e("lane v"))?;
            let qt = gpu.upload_f32(&lq, &[lq.len()]).map_err(e("q"))?;
            let kt = gpu.upload_f32(&lk, &[lk.len()]).map_err(e("k"))?;
            let vt = gpu.upload_f32(&lv, &[lv.len()]).map_err(e("v"))?;
            let out = gpu
                .alloc_tensor(&[lq.len()], DType::F32)
                .map_err(e("out"))?;
            let dt = upload_descs(gpu, &[desc(0, 0, h + kn)])?;
            let rt = upload_i32(gpu, &vec![0; kn])?;
            let slots = single.then_some(AttnSlots {
                slot_descs: &dt,
                row_slot: &rt,
            });
            let windowed = !single && s.window > 0;
            step_attend(
                gpu,
                ctx,
                s,
                tier,
                sc,
                windowed,
                (&kc, &vc),
                (&qt, &kt, &vt),
                &out,
                &lpos,
                slots,
            )?;
            let ref_k = gpu.download_raw_bytes(&kc).map_err(e("dl k"))?;
            let ref_v = gpu.download_raw_bytes(&vc).map_err(e("dl v"))?;
            let ref_out = gpu.download_f32(&out).map_err(e("dl out"))?;
            for t in [kc, vc, qt, kt, vt, out, dt, rt] {
                let _ = gpu.free_tensor(t);
            }
            let kv_eq = ref_k == lane_k && ref_v == lane_v;
            let (abs, ulp, fin) = diff(&want_out, &ref_out);
            finite &= fin;
            if single {
                lane_bits &= kv_eq && bits_equal(&want_out, &ref_out) && fin;
            } else {
                // A one-row lane takes the decode writer, a block the batched
                // writer the slot route also runs: only the block must match.
                seq_bits &= kv_eq || kn == 1;
                decode_kv_diff += usize::from(!kv_eq && kn == 1);
                seq_abs = seq_abs.max(abs);
                if let Some(cpu) = &cpu {
                    cpu_seq = cpu_seq.max(diff(&ref_out, cpu).0);
                }
                seq_ulp = seq_ulp.max(ulp);
            }
        }
    }
    let seq_ok = !one_seq || (seq_bits && finite && seq_abs <= TOL);
    ok &= lane_bits && seq_ok && (tier != Tier::Q8 || cpu_slot <= CPU_TOL);
    println!(
        "  {} {:<11} {:<5} {lname:<9} rows {n:>2}: 1-lane bit-equal={lane_bits} | 1-seq {}{}",
        if ok { "PASS" } else { "FAIL" },
        s.name,
        format!("{tier:?}"),
        if one_seq {
            format!(
                "block kv bit-equal={seq_bits} decode-writer lanes with other kv bytes={decode_kv_diff} out max_abs={seq_abs:.3e} max_ulp={seq_ulp} finite={finite}"
            )
        } else {
            "n/a (no one-sequence windowed kernel)".into()
        },
        if tier == Tier::Q8 {
            format!(" | cpu: slots max_abs={cpu_slot:.3e} 1-seq max_abs={cpu_seq:.3e}")
        } else {
            String::new()
        }
    );
    if matches!(lname, "ar5" | "mixed64") {
        ok &= sandwich(gpu, ctx, sc, c, &arena, &rows, &descs, &mut rng)?;
    }
    Ok(ok)
}

/// Checks 3 and 4: `Step::SandwichAttention` with `KvRoute::Slots`.
#[allow(clippy::too_many_arguments)]
fn sandwich(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    sc: &Scratch,
    c: &Case,
    arena: &Arena,
    rows: &[(usize, usize)],
    descs: &[KvSlotDesc],
    rng: &mut Rng,
) -> R<bool> {
    let (s, tier) = (c.s, c.tier);
    let n = rows.len();
    let (q_dim, kv_dim) = (s.nh * s.hd, s.nkv * s.hd);
    let wide = n * HIDDEN.max(q_dim);
    let up_f32 = |gpu: &mut Gpu, d: Vec<f32>| gpu.upload_f32(&d, &[d.len()]).map_err(e("f32"));
    let x = up_f32(gpu, rng.vec(n * HIDDEN, 1.0))?;
    let [residual, normed, x_rot, qs, ks, vs, attn_out] =
        std::array::from_fn(|_| gpu.alloc_tensor(&[wide], DType::F32));
    let (residual, normed, x_rot) = (
        residual.map_err(e("r"))?,
        normed.map_err(e("n"))?,
        x_rot.map_err(e("x"))?,
    );
    let (qs, ks, vs, attn_out) = (
        qs.map_err(e("q"))?,
        ks.map_err(e("k"))?,
        vs.map_err(e("v"))?,
        attn_out.map_err(e("o"))?,
    );
    let ones = |gpu: &mut Gpu, n: usize, rng: &mut Rng| {
        let d: Vec<f32> = (0..n).map(|_| 1.0 + 0.1 * rng.f()).collect();
        gpu.upload_f32(&d, &[n]).map_err(e("norm"))
    };
    let input_norm = ones(gpu, HIDDEN, rng)?;
    let q_norm = ones(gpu, s.hd, rng)?;
    let k_norm = ones(gpu, s.hd, rng)?;
    let w = |gpu: &mut Gpu, m: usize, k: usize, rng: &mut Rng| {
        let b = q8_weight(rng, m, k);
        gpu.upload_raw(&b, &[b.len()]).map_err(e("weight"))
    };
    let (wq, wk, wv, wo) = (
        w(gpu, q_dim, HIDDEN, rng)?,
        w(gpu, kv_dim, HIDDEN, rng)?,
        w(gpu, kv_dim, HIDDEN, rng)?,
        w(gpu, HIDDEN, q_dim, rng)?,
    );
    fn wref(t: &GpuTensor, m: usize, k: usize) -> WeightRef<'_> {
        WeightRef {
            buf: t,
            dtype: DType::Q8_0,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }
    let positions: Vec<i32> = rows.iter().map(|r| r.1 as i32).collect();
    let row_slot: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
    let max_ctx = rows.iter().map(|r| r.1).max().unwrap() + 1;
    let pos_t = upload_i32(gpu, &positions)?;
    let rt = upload_i32(gpu, &row_slot)?;
    let dt = upload_descs(gpu, descs)?;
    let slots = AttnSlots {
        slot_descs: &dt,
        row_slot: &rt,
    };
    let fwht = tier.fwht();
    let mut ok = true;
    for project_kv in [false, true] {
        let ka = gpu
            .upload_raw(&arena.k, &[arena.k.len()])
            .map_err(e("arena k"))?;
        let va = gpu
            .upload_raw(&arena.v, &[arena.v.len()])
            .map_err(e("arena v"))?;
        let make_op = |q| SandwichAttentionOp {
            stream: SandwichStream {
                rows: n,
                hidden: HIDDEN,
                eps: 1e-6,
                post_eps: 1e-6,
                x: &x,
                residual: &residual,
                normed: &normed,
                out: None,
                route: RowsRoute::Verify,
                kernels: SandwichRoute::Wide,
                bf16: None,
            },
            position: 0,
            n_heads: s.nh,
            n_kv_heads: s.nkv,
            head_dim: s.hd,
            input_norm: &input_norm,
            wq: wref(&wq, q_dim, HIDDEN),
            q_norm: &q_norm,
            kv_proj: project_kv.then(|| KvProjection {
                wk: wref(&wk, kv_dim, HIDDEN),
                wv: Some(wref(&wv, kv_dim, HIDDEN)),
                k_norm: &k_norm,
                v_norm: None,
            }),
            q_scale: 1.0,
            rope: Rope {
                kind: RopeKind::NoPe,
                theta: 1.0,
            },
            kv: SandwichKv {
                k_cache: &ka,
                v_cache: &va,
                physical_cap: CAP,
                window: s.window,
                route: KvRoute::Slots {
                    tier: tier.inputs(n, 0, s.window, false),
                    givens_cos: fwht.then_some(&sc.signs1),
                    givens_sin: fwht.then_some(&sc.signs2),
                    slots,
                    ctx_len: max_ctx,
                    flash_partials: &sc.partials,
                },
            },
            pos_buf: &pos_t.buf,
            attend_through: None,
            positions: Some(&pos_t),
            gate: None,
            wo: wref(&wo, HIDDEN, q_dim),
            post_norm: None,
            x_rot: &x_rot,
            q,
            k: &ks,
            v: &vs,
            attn_out: &attn_out,
        };
        let mut bad;
        if project_kv && q8_multirow_writer_case(c) {
            for t in [&qs, &ks, &vs] {
                gpu.hip
                    .memset(&t.buf, 0xff, t.numel() * 4)
                    .map_err(e("poison projection"))?;
            }
            bad = qs.sub_offset(0, qs.numel());
            bad.dtype = DType::F16;
            let rejected = execute_sandwich_attention_partial(gpu, ctx, &make_op(&bad))
                .is_err_and(|err| format!("{err:?}").contains("slot Q"));
            let mut intact = true;
            for t in [&qs, &ks, &vs] {
                intact &= gpu
                    .download_raw_bytes(t)
                    .map_err(e("check projection"))?
                    .iter()
                    .all(|&b| b == 0xff);
            }
            let k_same = gpu.download_raw_bytes(&ka).map_err(e("reject K"))? == arena.k;
            let v_same = gpu.download_raw_bytes(&va).map_err(e("reject V"))? == arena.v;
            let pass = rejected && intact && k_same && v_same;
            println!("  {} {} Q8 Sandwich partial rejected={rejected} QKV unchanged={intact} cache unchanged={k_same}/{v_same}", if pass {"PASS"} else {"FAIL"}, s.name);
            ok &= pass;
        }
        execute_steps(gpu, ctx, &[Step::SandwichAttention(make_op(&qs))]).map_err(e("sandwich"))?;
        let got_k = gpu.download_raw_bytes(&ka).map_err(e("dl ka"))?;
        let got_v = gpu.download_raw_bytes(&va).map_err(e("dl va"))?;
        let got = gpu.download_f32(&attn_out).map_err(e("dl out"))?;
        // The same rows through the attention family on a fresh arena copy.
        let kb = gpu
            .upload_raw(&arena.k, &[arena.k.len()])
            .map_err(e("arena k"))?;
        let vb = gpu
            .upload_raw(&arena.v, &[arena.v.len()])
            .map_err(e("arena v"))?;
        let out = gpu.alloc_tensor(&[wide], DType::F32).map_err(e("out"))?;
        let rpos: Vec<usize> = rows.iter().map(|r| r.1).collect();
        if project_kv {
            step_attend(
                gpu,
                ctx,
                s,
                tier,
                sc,
                false,
                (&kb, &vb),
                (&qs, &ks, &vs),
                &out,
                &rpos,
                Some(slots),
            )?;
        } else {
            let plan =
                KvTierPlan::derive(tier.inputs(n, 0, s.window, false)).map_err(e("derive"))?;
            let io = AttnParams {
                q: &qs,
                k: &ks,
                v: &vs,
                k_cache: &kb,
                v_cache: &vb,
                k_scales: None,
                v_scales: None,
                pos_buf: &pos_t.buf,
                pos: 0,
                positions: Some(&pos_t),
                n_heads: s.nh,
                n_kv_heads: s.nkv,
                head_dim: s.hd,
                physical_cap: CAP,
                batch_size: n,
                max_ctx_len: max_ctx,
                flash_partials: Some(&sc.partials),
                givens_cos: fwht.then_some(&sc.signs1),
                givens_sin: fwht.then_some(&sc.signs2),
                tree_bias: None,
                block_start: 0,
                block_cols: 0,
                output_gate: None,
                output_awq_scale: None,
                output: &out,
                slots: Some(slots),
            };
            AttentionFamily::new()
                .run_attend_only(ctx, gpu, &plan, &io)
                .map_err(e("run_attend_only"))?;
        }
        let ref_k = gpu.download_raw_bytes(&kb).map_err(e("dl kb"))?;
        let ref_v = gpu.download_raw_bytes(&vb).map_err(e("dl vb"))?;
        let want = gpu.download_f32(&out).map_err(e("dl out"))?;
        for t in [ka, va, kb, vb, out] {
            let _ = gpu.free_tensor(t);
        }
        let len = n * q_dim;
        let kv_ok = if project_kv {
            got_k == ref_k && got_v == ref_v
        } else {
            got_k == arena.k && got_v == arena.v
        };
        let (_, _, fin) = diff(&got[..len], &want[..len]);
        let output_bits = bits_equal(&got[..len], &want[..len]);
        let pass = kv_ok && output_bits && fin;
        ok &= pass;
        println!(
            "  {} {:<11} {:<5} sandwich {}: kv {} out bit-equal={}",
            if pass { "PASS" } else { "FAIL" },
            s.name,
            format!("{tier:?}"),
            if project_kv {
                "with K/V projections"
            } else {
                "attend-only (KV sharing)"
            },
            if project_kv {
                format!("bit-equal={kv_ok}")
            } else {
                format!("unchanged={kv_ok}")
            },
            output_bits && fin,
        );
    }
    for t in [
        x, residual, normed, x_rot, qs, ks, vs, attn_out, input_norm, q_norm, k_norm, wq, wk, wv,
        wo, pos_t, rt, dt,
    ] {
        let _ = gpu.free_tensor(t);
    }
    Ok(ok)
}

fn main() {
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(err) => {
            eprintln!("GPU initialization failed: {err}");
            std::process::exit(1);
        }
    };
    let ctx = DispatchCtx::new(&gpu);
    println!(
        "attend_slots_oracle on {} (attn_tile_size {})",
        gpu.arch,
        gpu.attn_tile_size()
    );
    let mut rng = Rng(0x5107);
    let mut ok = true;
    for s in &SHAPES {
        // Rows x heads x tiles x (2 + head_dim) of the smallest tile any of
        // the routes takes (16 positions).
        let partials_len = 64 * s.nh * CAP.div_ceil(16) * (2 + s.hd);
        let signs = |rng: &mut Rng| -> Vec<f32> {
            (0..256)
                .map(|_| if rng.next() & 1 == 1 { 1.0 } else { -1.0 })
                .collect()
        };
        let (s1, s2) = (signs(&mut rng), signs(&mut rng));
        let scratch = (|| -> R<Scratch> {
            Ok(Scratch {
                partials: gpu
                    .alloc_tensor(&[partials_len], DType::F32)
                    .map_err(e("partials"))?,
                signs1: gpu.upload_f32(&s1, &[256]).map_err(e("signs1"))?,
                signs2: gpu.upload_f32(&s2, &[256]).map_err(e("signs2"))?,
            })
        })();
        let sc = match scratch {
            Ok(sc) => sc,
            Err(err) => {
                eprintln!("ERROR {}: {err}", s.name);
                std::process::exit(2);
            }
        };
        println!(
            "=== {} (nh {} n_kv {} hd {} window {}) ===",
            s.name, s.nh, s.nkv, s.hd, s.window
        );
        for tier in Tier::ALL {
            if !tier.admits(s.hd) {
                if tier == Tier::Fp8 {
                    println!(
                        "  SKIP {} Fp8: geometry-blocked (fp8 KV kernels pin head_dim 256)",
                        s.name
                    );
                }
                continue;
            }
            if tier == Tier::Fp8 && gpu.arch != "gfx1201" {
                println!(
                    "  SKIP {} Fp8: hardware-blocked (fp8 tiles are gfx1201-only)",
                    s.name
                );
                continue;
            }
            for layout in LAYOUTS {
                match run_case(&mut gpu, &ctx, &sc, &Case { s, tier, layout }) {
                    Ok(pass) => ok &= pass,
                    Err(err) => {
                        eprintln!("ERROR {} {tier:?} {}: {err}", s.name, layout.0);
                        std::process::exit(2);
                    }
                }
            }
        }
        for t in [sc.partials, sc.signs1, sc.signs2] {
            let _ = gpu.free_tensor(t);
        }
    }
    println!(
        "{}",
        if ok {
            "PASS attend_slots_oracle"
        } else {
            "FAIL attend_slots_oracle"
        }
    );
    std::process::exit(if ok { 0 } else { 1 });
}
