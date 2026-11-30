// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (gfx1201, gfx1100, gfx1151) for the Inkling-2 blocked-prefill
//! FA2 attention (`Gpu::inkling2_attn_prefill_fa2`) against an f64 reference on
//! F16 K/V:
//!
//! * SWA and full-causal visits, ragged row counts (1, 37, 70, 300, 512) and
//!   `pos0` off the 16/32/64 grids, so partial query tiles, partial key tiles,
//!   the ring wrap and keys past the 1024-column extent are all exercised;
//! * bar `1e-5` absolute on every head of the sampled rows (the hi/lo FA2
//!   budget of `inkling2_rel_extent_hw`), finite everywhere, bitwise run to run;
//! * gfx11 (exact targets gfx1100 and gfx1151, the separate `_gfx11` kernel):
//!   a kill-gate fixture checked on EVERY row, channel and head (a wrong
//!   row/column or an unbounded error fails it), the full edge matrix (n = 1,
//!   odd rows, 512 / 1024 / 2048 blocks, full and SWA rings, ring wrap, blocks
//!   wider than the ring, keys past the relative extent) with NaN-poisoned
//!   cache slots no query may read, a sentinel canary around `out`, and
//!   byte-identical K/V planes after the launch (no stomp);
//! * a real-shape timing of the blocked kernel against the row-exact control
//!   (per row: relative-bias gather + the scalar decode attention, the
//!   `attn_row_exact` body of `hipfire-arch-inkling2`).
//!
//! `#[ignore]`d: needs the named card. Run explicitly (through the GPU fabric):
//!
//!   cargo test -p rdna-compute --release --test inkling2_attn_prefill_hw -- --ignored --nocapture --test-threads=1

use rdna_compute::inkling2_attention::{
    inkling2_attn_fa2_long_splits, inkling2_attn_fa2_splits, Fa2Bias, INKLING2_ATTN_MAX_SPLITS,
};
use rdna_compute::inkling2_attention_prefill::Inkling2PrefillAttn;
use rdna_compute::{DType, Gpu, GpuTensor};

const H: usize = 24;
const KVH: usize = 8;
const D: usize = 128;
const NREL: usize = 16;
const EXT: usize = 1024;
const BAR: f64 = 1e-5;

/// Q4 absolute bar: the 4-bit codec's F16 fill rounding plus 2048-key FA2
/// accumulation cannot hold the lossless-codec 1e-5 on the largest cell
/// (measured 5.6e-5 at 2048 full-causal keys; mapping bugs still show as
/// O(1) errors, and the model-level r/KL envelope is the acceptance metric).
const Q4_BAR: f64 = 1e-4;

/// fwht4/lloyd4 absolute bar: the same 4-bit budget as Q4 (codec F16 fill
/// rounding plus 2048-key FA2 accumulation over rotated coefficients; mapping
/// bugs still show as O(1) errors, and the model-level r/KL envelope is the
/// acceptance metric). Calibrate only with measured evidence if the extreme
/// cell exceeds it.
const FWHT4_BAR: f64 = 1e-4;

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32 as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * s).collect()
    }
}

/// F16 bytes of `v` and the F16-rounded values.
fn f16(v: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let bits: Vec<u16> = v
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    (
        bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
        bits.iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect(),
    )
}

struct Ops {
    q: Vec<f32>,
    rel: Vec<f32>,
    sinks: Vec<f32>,
    table: Vec<f32>,
    kf: Vec<Vec<f32>>,
    vf: Vec<Vec<f32>>,
}

/// f64 reference of block row `i`: keys `[max(0, pos - window + 1), pos]`, the
/// zero-score zero-value sink key, relative term zero past the extent.
fn reference(o: &Ops, pos0: usize, window: usize, i: usize) -> Vec<f64> {
    let pos = pos0 + i;
    let lo = if window > 0 {
        (pos + 1).saturating_sub(window)
    } else {
        0
    };
    let mut out = vec![0.0f64; H * D];
    for h in 0..H {
        let kv = h / 3;
        let qh = &o.q[(i * H + h) * D..(i * H + h + 1) * D];
        let rh = &o.rel[(i * H + h) * NREL..(i * H + h + 1) * NREL];
        let sink = o.sinks[i * H + h] as f64;
        let s: Vec<f64> = (lo..=pos)
            .map(|j| {
                let dot: f64 = (0..D)
                    .map(|d| qh[d] as f64 * o.kf[kv][j * D + d] as f64)
                    .sum();
                let dist = pos - j;
                let b: f64 = if dist < EXT {
                    (0..NREL)
                        .map(|r| o.table[r * EXT + dist] as f64 * rh[r] as f64)
                        .sum()
                } else {
                    0.0
                };
                dot / (D as f64).sqrt() + b - sink
            })
            .collect();
        let m = s.iter().copied().fold(0.0f64, f64::max);
        let mut l = (-m).exp();
        let oh = &mut out[h * D..(h + 1) * D];
        for (n, &sj) in s.iter().enumerate() {
            let e = (sj - m).exp();
            l += e;
            for d in 0..D {
                oh[d] += e * o.vf[kv][(lo + n) * D + d] as f64;
            }
        }
        oh.iter_mut().for_each(|x| *x /= l);
    }
    out
}

/// Cache slots no query row of the visit may read hold F16 NaNs.
const POISON_K: u16 = 0x7e01;
const POISON_V: u16 = 0xfe02;
const SENTINEL: u32 = 0x7fc0_dead;

fn case(
    gpu: &mut Gpu,
    rows: usize,
    pos0: usize,
    window: usize,
    all_rows: bool,
    poison: bool,
) -> f64 {
    let ring = if window > 0 { window } else { 2112 };
    let last = pos0 + rows - 1;
    let mut r = Lcg(0x9e37_79b9 ^ (rows * 131 + pos0 * 7 + window) as u64);
    let mut o = Ops {
        q: r.vec(rows * H * D, 2.0),
        rel: r.vec(rows * H * NREL, 1.0),
        sinks: r.vec(rows * H, 1.0),
        table: r.vec(NREL * EXT, 0.5),
        kf: vec![],
        vf: vec![],
    };
    let (mut kc, mut vc, mut ksb, mut vsb) = (vec![], vec![], vec![], vec![]);
    let (mut kc_bytes, mut vc_bytes) = (vec![], vec![]);
    for _ in 0..KVH {
        let (kb, kr) = f16(&r.vec((last + 1) * D, 1.0));
        let (vb, vr) = f16(&r.vec((last + 1) * D, 1.0));
        let mut kcb = vec![0u8; ring * D * 2];
        let mut vcb = vec![0u8; ring * D * 2];
        if poison {
            for w in kcb.chunks_exact_mut(2) {
                w.copy_from_slice(&POISON_K.to_le_bytes());
            }
            for w in vcb.chunks_exact_mut(2) {
                w.copy_from_slice(&POISON_V.to_le_bytes());
            }
        }
        let lo = if window > 0 {
            pos0.saturating_sub(window)
        } else {
            0
        };
        for j in lo..pos0 {
            let s = (j % ring) * D * 2;
            kcb[s..s + D * 2].copy_from_slice(&kb[j * D * 2..(j + 1) * D * 2]);
            vcb[s..s + D * 2].copy_from_slice(&vb[j * D * 2..(j + 1) * D * 2]);
        }
        kc.push(gpu.upload_raw(&kcb, &[kcb.len()]).unwrap());
        vc.push(gpu.upload_raw(&vcb, &[vcb.len()]).unwrap());
        kc_bytes.push(kcb);
        vc_bytes.push(vcb);
        ksb.extend_from_slice(&kb[pos0 * D * 2..]);
        vsb.extend_from_slice(&vb[pos0 * D * 2..]);
        o.kf.push(kr);
        o.vf.push(vr);
    }
    let sentinel: Vec<u8> = (0..(rows + 1) * H * D)
        .flat_map(|_| SENTINEL.to_le_bytes())
        .collect();
    let a = Inkling2PrefillAttn {
        q: &gpu.upload_f32(&o.q, &[rows, H, D]).unwrap(),
        rel: &gpu.upload_f32(&o.rel, &[rows, H, NREL]).unwrap(),
        sinks: &gpu.upload_f32(&o.sinks, &[rows, H]).unwrap(),
        table: &gpu.upload_f32(&o.table, &[NREL, EXT]).unwrap(),
        k_cache: &kc,
        v_cache: &vc,
        k_stage: &gpu.upload_raw(&ksb, &[ksb.len()]).unwrap(),
        v_stage: &gpu.upload_raw(&vsb, &[vsb.len()]).unwrap(),
        // One extra row past the block: the canary of an out-of-bounds store.
        out: &gpu.upload_raw(&sentinel, &[sentinel.len()]).unwrap(),
        rows,
        pos0,
        window,
        ring_rows: ring,
        n_extent: EXT,
    };
    let ctx = format!("rows {rows} pos0 {pos0} window {window}");
    gpu.inkling2_attn_prefill_fa2(&a).unwrap();
    let raw_out = gpu.download_raw_bytes(a.out).unwrap();
    let to_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let got_all = to_f32(&raw_out);
    let got = &got_all[..rows * H * D];
    assert!(
        got_all[rows * H * D..]
            .iter()
            .all(|x| x.to_bits() == SENTINEL),
        "{ctx}: store past the block's output rows (canary stomped)"
    );
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{ctx}: non-finite or unwritten output element"
    );
    // The launch never writes the K/V operands.
    for h in 0..KVH {
        assert_eq!(
            gpu.download_raw_bytes(&kc[h]).unwrap(),
            kc_bytes[h],
            "{ctx}: K cache plane {h} modified"
        );
        assert_eq!(
            gpu.download_raw_bytes(&vc[h]).unwrap(),
            vc_bytes[h],
            "{ctx}: V cache plane {h} modified"
        );
    }
    assert_eq!(
        gpu.download_raw_bytes(a.k_stage).unwrap(),
        ksb,
        "{ctx}: K stage modified"
    );
    assert_eq!(
        gpu.download_raw_bytes(a.v_stage).unwrap(),
        vsb,
        "{ctx}: V stage modified"
    );
    gpu.inkling2_attn_prefill_fa2(&a).unwrap();
    let again = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    assert!(
        got.iter()
            .zip(&again[..rows * H * D])
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "{ctx}: not bitwise run to run"
    );

    let rows_s: Vec<usize> = if all_rows {
        (0..rows).collect()
    } else {
        let mut v: Vec<usize> = [
            0, 1, 15, 16, 31, 32, 63, 64, 65, 127, 255, 300, 447, 511, 1023, 1500,
        ]
        .into_iter()
        .filter(|&i| i < rows)
        .collect();
        v.push(rows - 1);
        v.dedup();
        v
    };
    let mut worst = 0.0f64;
    for &i in &rows_s {
        let want = reference(&o, pos0, window, i);
        for (k, w) in want.iter().enumerate() {
            worst = worst.max((got[i * H * D + k] as f64 - w).abs());
        }
    }
    eprintln!(
        "{ctx}: max |fa2 - f64| {worst:.2e} over {} rows (bar {BAR:.0e})",
        rows_s.len()
    );
    assert!(worst <= BAR, "{ctx}: {worst:.2e} > {BAR:.0e}");
    for t in kc.into_iter().chain(vc) {
        gpu.free_tensor(t).unwrap();
    }
    worst
}

/// Inkling Q8_0 record bytes and the F16 values the FA2 kernel consumes.
fn q8(v: &[f32]) -> (Vec<u8>, Vec<f32>) {
    assert!(v.len() % 32 == 0);
    let mut bytes = Vec::with_capacity(v.len() / 32 * 34);
    let mut decoded = Vec::with_capacity(v.len());
    for group in v.chunks_exact(32) {
        let amax = group.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let scale_bits = half::f16::from_f32(scale).to_bits();
        bytes.extend_from_slice(&scale_bits.to_le_bytes());
        let scale_f = half::f16::from_bits(scale_bits).to_f32();
        for &x in group {
            let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            decoded.push(half::f16::from_f32(scale_f * q as f32).to_f32());
        }
    }
    (bytes, decoded)
}

fn upload_q8(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let mut t = gpu.upload_raw(bytes, &[bytes.len()]).unwrap();
    t.dtype = DType::Q8_0;
    t
}

fn case_q8(
    gpu: &mut Gpu,
    rows: usize,
    pos0: usize,
    window: usize,
    all_rows: bool,
    poison: bool,
) -> f64 {
    let ring = if window > 0 { window } else { 2112 };
    let last = pos0 + rows - 1;
    let mut r = Lcg(0x517c_c1b7 ^ (rows * 131 + pos0 * 7 + window) as u64);
    let mut o = Ops {
        q: r.vec(rows * H * D, 2.0),
        rel: r.vec(rows * H * NREL, 1.0),
        sinks: r.vec(rows * H, 1.0),
        table: r.vec(NREL * EXT, 0.5),
        kf: vec![],
        vf: vec![],
    };
    let (mut kc, mut vc, mut ksb, mut vsb) = (vec![], vec![], vec![], vec![]);
    let (mut kc_bytes, mut vc_bytes) = (vec![], vec![]);
    for _ in 0..KVH {
        let (kb, kr) = q8(&r.vec((last + 1) * D, 1.0));
        let (vb, vr) = q8(&r.vec((last + 1) * D, 1.0));
        let mut kcb = vec![0xffu8; ring * 136];
        let mut vcb = vec![0xffu8; ring * 136];
        if !poison {
            kcb.fill(0);
            vcb.fill(0);
        }
        let lo = if window > 0 {
            pos0.saturating_sub(window)
        } else {
            0
        };
        for j in lo..pos0 {
            let s = (j % ring) * 136;
            kcb[s..s + 136].copy_from_slice(&kb[j * 136..(j + 1) * 136]);
            vcb[s..s + 136].copy_from_slice(&vb[j * 136..(j + 1) * 136]);
        }
        kc.push(upload_q8(gpu, &kcb));
        vc.push(upload_q8(gpu, &vcb));
        kc_bytes.push(kcb);
        vc_bytes.push(vcb);
        ksb.extend_from_slice(&kb[pos0 * 136..]);
        vsb.extend_from_slice(&vb[pos0 * 136..]);
        o.kf.push(kr);
        o.vf.push(vr);
    }
    let sentinel = vec![f32::from_bits(SENTINEL); (rows + 1) * H * D];
    let a = Inkling2PrefillAttn {
        q: &gpu.upload_f32(&o.q, &[rows, H, D]).unwrap(),
        rel: &gpu.upload_f32(&o.rel, &[rows, H, NREL]).unwrap(),
        sinks: &gpu.upload_f32(&o.sinks, &[rows, H]).unwrap(),
        table: &gpu.upload_f32(&o.table, &[NREL, EXT]).unwrap(),
        k_cache: &kc,
        v_cache: &vc,
        k_stage: &upload_q8(gpu, &ksb),
        v_stage: &upload_q8(gpu, &vsb),
        out: &gpu.upload_f32(&sentinel, &[sentinel.len()]).unwrap(),
        rows,
        pos0,
        window,
        ring_rows: ring,
        n_extent: EXT,
    };
    let ctx = format!("q8 rows {rows} pos0 {pos0} window {window}");
    gpu.inkling2_attn_prefill_fa2_q8(&a).unwrap();
    let to_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let got_all = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    let got = &got_all[..rows * H * D];
    assert!(
        got_all[rows * H * D..]
            .iter()
            .all(|x| x.to_bits() == SENTINEL),
        "{ctx}: output canary stomped"
    );
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{ctx}: non-finite output"
    );
    for h in 0..KVH {
        assert_eq!(
            gpu.download_raw_bytes(&kc[h]).unwrap(),
            kc_bytes[h],
            "{ctx}: K cache plane {h} modified"
        );
        assert_eq!(
            gpu.download_raw_bytes(&vc[h]).unwrap(),
            vc_bytes[h],
            "{ctx}: V cache plane {h} modified"
        );
    }
    assert_eq!(
        gpu.download_raw_bytes(a.k_stage).unwrap(),
        ksb,
        "{ctx}: K stage modified"
    );
    assert_eq!(
        gpu.download_raw_bytes(a.v_stage).unwrap(),
        vsb,
        "{ctx}: V stage modified"
    );
    gpu.inkling2_attn_prefill_fa2_q8(&a).unwrap();
    let again = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    assert!(
        got.iter()
            .zip(&again[..rows * H * D])
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "{ctx}: not bitwise run to run"
    );
    let rows_s: Vec<usize> = if all_rows {
        (0..rows).collect()
    } else {
        let mut v: Vec<usize> = [
            0, 1, 15, 16, 31, 32, 63, 64, 65, 127, 255, 300, 447, 511, 1023, 1500,
        ]
        .into_iter()
        .filter(|&i| i < rows)
        .collect();
        v.push(rows - 1);
        v.dedup();
        v
    };
    let mut worst = 0.0f64;
    for &i in &rows_s {
        let want = reference(&o, pos0, window, i);
        for (k, w) in want.iter().enumerate() {
            worst = worst.max((got[i * H * D + k] as f64 - w).abs());
        }
    }
    eprintln!("{ctx}: max |q8 fa2 - f64| {worst:.2e} (bar {BAR:.0e})");
    assert!(worst <= BAR, "{ctx}: {worst:.2e} > {BAR:.0e}");
    for t in kc.into_iter().chain(vc) {
        gpu.free_tensor(t).unwrap();
    }
    worst
}

/// HFQ4-G128 record bytes and the F16-rounded values the FA2 kernel consumes.
fn q4(v: &[f32]) -> (Vec<u8>, Vec<f32>) {
    assert!(!v.is_empty() && v.len() % D == 0);
    let mut bytes = Vec::with_capacity(v.len() / D * 72);
    let mut decoded = Vec::with_capacity(v.len());
    for row in v.chunks_exact(D) {
        let min = row.iter().fold(f32::INFINITY, |m, &x| m.min(x));
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
        let scale = (max - min) / 15.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        bytes.extend_from_slice(&scale.to_le_bytes());
        bytes.extend_from_slice(&min.to_le_bytes());
        let base = bytes.len();
        bytes.resize(base + 64, 0);
        for (i, &x) in row.iter().enumerate() {
            let q = ((x - min) * inv).round_ties_even().clamp(0.0, 15.0);
            bytes[base + i / 2] |= (q as u8) << (4 * (i % 2));
            // Single-rounding FMA to match the device: HIP fuses
            // `scale * q + zero` in both the FA2 fill and the scalar
            // decode path (`__float2half(ksc * q + kzr)`).
            decoded.push(half::f16::from_f32(scale.mul_add(q, min)).to_f32());
        }
    }
    (bytes, decoded)
}

fn upload_q4(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let mut t = gpu.upload_raw(bytes, &[bytes.len()]).unwrap();
    t.dtype = DType::Raw;
    t
}

/// Lloyd-Max centroids of the fwht4/lloyd4 codec (N(0,1/128) after unit-norm
/// + FWHT): the host copy of the device `TURBO_C4` table.
const FWHT4_CENTROIDS: [f32; 16] = [
    -0.241565, -0.182875, -0.143012, -0.111016, -0.083262, -0.057983, -0.034295, -0.011225,
    0.011225, 0.034295, 0.057983, 0.083262, 0.111016, 0.143012, 0.182875, 0.241565,
];

/// Decision boundaries between adjacent `FWHT4_CENTROIDS` (midpoints).
const FWHT4_THRESHOLDS: [f32; 15] = [
    -0.212220, -0.162944, -0.127014, -0.097139, -0.070622, -0.046139, -0.022760, 0.0, 0.022760,
    0.046139, 0.070622, 0.097139, 0.127014, 0.162944, 0.212220,
];

/// Canonical D128 FWHT in f32 (the device `fwht_shfl_forward`/`inverse` op
/// order: local strides then wave strides forward, wave then local inverse).
fn fwht128_f32(x: &mut [f32; 128], signs1: &[f32], signs2: &[f32], inverse: bool) {
    let order: &[usize] = if inverse {
        &[4, 8, 16, 32, 64, 2, 1]
    } else {
        &[1, 2, 4, 8, 16, 32, 64]
    };
    if inverse {
        for i in 0..128 {
            x[i] *= signs2[i];
        }
    } else {
        for i in 0..128 {
            x[i] *= signs1[i];
        }
    }
    for &stride in order {
        let mut base = 0;
        while base < 128 {
            for j in 0..stride {
                let a = x[base + j];
                let b = x[base + j + stride];
                x[base + j] = a + b;
                x[base + j + stride] = a - b;
            }
            base += stride * 2;
        }
    }
    let s = 0.08838834764831845f32;
    if inverse {
        for i in 0..128 {
            x[i] *= s * signs1[i];
        }
    } else {
        for i in 0..128 {
            x[i] *= s * signs2[i];
        }
    }
}

/// fwht4/lloyd4 record bytes and the F16-rounded values the FA2 kernel consumes.
fn fwht4(v: &[f32], signs1: &[f32], signs2: &[f32]) -> (Vec<u8>, Vec<f32>) {
    assert!(!v.is_empty() && v.len() % D == 0);
    let mut bytes = Vec::with_capacity(v.len() / D * 68);
    let mut decoded = Vec::with_capacity(v.len());
    let mut rot = [0.0f32; 128];
    for row in v.chunks_exact(D) {
        let orig_norm = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let inv_norm = if orig_norm > 1e-10 {
            1.0 / orig_norm
        } else {
            0.0
        };
        for i in 0..D {
            rot[i] = row[i] * inv_norm;
        }
        fwht128_f32(&mut rot, signs1, signs2, false);
        let mut codes = [0u8; 128];
        for i in 0..D {
            codes[i] = FWHT4_THRESHOLDS.iter().filter(|&&t| rot[i] > t).count() as u8;
        }
        let recon_norm = codes
            .iter()
            .map(|&c| {
                let x = FWHT4_CENTROIDS[c as usize];
                x * x
            })
            .sum::<f32>()
            .sqrt();
        let cnorm = if recon_norm > 1e-10 {
            orig_norm / recon_norm
        } else {
            orig_norm
        };
        bytes.extend_from_slice(&cnorm.to_le_bytes());
        let base = bytes.len();
        bytes.resize(base + 64, 0);
        for (i, &c) in codes.iter().enumerate() {
            bytes[base + i / 2] |= c << (4 * (i % 2));
            // Single-rounding F16 cast to match the device fill
            // `(_Float16)(cnorm * TURBO_C4[q])`.
            decoded.push(half::f16::from_f32(cnorm * FWHT4_CENTROIDS[c as usize]).to_f32());
        }
    }
    (bytes, decoded)
}

/// f64 reference of block row `i` in rotated space: rotated Q against the
/// F16-rounded fwht4/lloyd4 K/V, normalized in rotated space (the device
/// writes rotated-space O; the host-side inverse rotation is covered by the
/// Q pre-convert / O post-invert roundtrip test and the model oracle).
fn reference_fwht4(
    o: &Ops,
    pos0: usize,
    window: usize,
    i: usize,
    _signs1: &[f32],
    _signs2: &[f32],
) -> Vec<f64> {
    let pos = pos0 + i;
    let lo = if window > 0 {
        (pos + 1).saturating_sub(window)
    } else {
        0
    };
    let mut out = vec![0.0f64; H * D];
    for h in 0..H {
        let kv = h / 3;
        let qh = &o.q[(i * H + h) * D..(i * H + h + 1) * D];
        let rh = &o.rel[(i * H + h) * NREL..(i * H + h + 1) * NREL];
        let sink = o.sinks[i * H + h] as f64;
        let s: Vec<f64> = (lo..=pos)
            .map(|j| {
                let dot: f64 = (0..D)
                    .map(|d| qh[d] as f64 * o.kf[kv][j * D + d] as f64)
                    .sum();
                let dist = pos - j;
                let b: f64 = if dist < EXT {
                    (0..NREL)
                        .map(|r| o.table[r * EXT + dist] as f64 * rh[r] as f64)
                        .sum()
                } else {
                    0.0
                };
                dot / (D as f64).sqrt() + b - sink
            })
            .collect();
        let m = s.iter().copied().fold(0.0f64, f64::max);
        let mut l = (-m).exp();
        let oh = &mut out[h * D..(h + 1) * D];
        for (n, &sj) in s.iter().enumerate() {
            let e = (sj - m).exp();
            l += e;
            for d in 0..D {
                oh[d] += e * o.vf[kv][(lo + n) * D + d] as f64;
            }
        }
        oh.iter_mut().for_each(|x| *x /= l);
    }
    out
}

fn upload_fwht4(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let mut t = gpu.upload_raw(bytes, &[bytes.len()]).unwrap();
    t.dtype = DType::Raw;
    t
}

#[allow(clippy::too_many_arguments)]
fn case_fwht4(
    gpu: &mut Gpu,
    rows: usize,
    pos0: usize,
    window: usize,
    all_rows: bool,
    poison: bool,
) -> f64 {
    let ring = if window > 0 { window } else { 2112 };
    let last = pos0 + rows - 1;
    let signs1 = rdna_compute::gen_fwht_signs(42, 128);
    let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
    let mut r = Lcg(0x517c_c1b7 ^ (rows * 131 + pos0 * 7 + window) as u64);
    // Q is rotated on the host (the device pre-convert is a separate kernel,
    // covered by the blocked-model oracle); the FA2 under test reads rotated
    // Q and writes rotated-space O.
    let mut q = r.vec(rows * H * D, 2.0);
    for row in q.chunks_exact_mut(D) {
        let mut rot = [0.0f32; 128];
        rot.copy_from_slice(row);
        fwht128_f32(&mut rot, &signs1, &signs2, false);
        row.copy_from_slice(&rot);
    }
    let mut o = Ops {
        q,
        rel: r.vec(rows * H * NREL, 1.0),
        sinks: r.vec(rows * H, 1.0),
        table: r.vec(NREL * EXT, 0.5),
        kf: vec![],
        vf: vec![],
    };
    let (mut kc, mut vc, mut ksb, mut vsb) = (vec![], vec![], vec![], vec![]);
    let (mut kc_bytes, mut vc_bytes) = (vec![], vec![]);
    for _ in 0..KVH {
        let (kb, kr) = fwht4(&r.vec((last + 1) * D, 1.0), &signs1, &signs2);
        let (vb, vr) = fwht4(&r.vec((last + 1) * D, 1.0), &signs1, &signs2);
        let mut kcb = vec![0xffu8; ring * 68];
        let mut vcb = vec![0xffu8; ring * 68];
        if !poison {
            kcb.fill(0);
            vcb.fill(0);
        }
        let lo = if window > 0 {
            pos0.saturating_sub(window)
        } else {
            0
        };
        for j in lo..pos0 {
            let s = (j % ring) * 68;
            kcb[s..s + 68].copy_from_slice(&kb[j * 68..(j + 1) * 68]);
            vcb[s..s + 68].copy_from_slice(&vb[j * 68..(j + 1) * 68]);
        }
        kc.push(upload_fwht4(gpu, &kcb));
        vc.push(upload_fwht4(gpu, &vcb));
        kc_bytes.push(kcb);
        vc_bytes.push(vcb);
        ksb.extend_from_slice(&kb[pos0 * 68..]);
        vsb.extend_from_slice(&vb[pos0 * 68..]);
        o.kf.push(kr);
        o.vf.push(vr);
    }
    let sentinel = vec![f32::from_bits(SENTINEL); (rows + 1) * H * D];
    let a = Inkling2PrefillAttn {
        q: &gpu.upload_f32(&o.q, &[rows, H, D]).unwrap(),
        rel: &gpu.upload_f32(&o.rel, &[rows, H, NREL]).unwrap(),
        sinks: &gpu.upload_f32(&o.sinks, &[rows, H]).unwrap(),
        table: &gpu.upload_f32(&o.table, &[NREL, EXT]).unwrap(),
        k_cache: &kc,
        v_cache: &vc,
        k_stage: &upload_fwht4(gpu, &ksb),
        v_stage: &upload_fwht4(gpu, &vsb),
        out: &gpu.upload_f32(&sentinel, &[sentinel.len()]).unwrap(),
        rows,
        pos0,
        window,
        ring_rows: ring,
        n_extent: EXT,
    };
    let ctx = format!("fwht4 rows {rows} pos0 {pos0} window {window}");
    gpu.inkling2_attn_prefill_fa2_fwht4(&a).unwrap();
    let to_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let got_all = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    let got = &got_all[..rows * H * D];
    assert!(
        got_all[rows * H * D..]
            .iter()
            .all(|x| x.to_bits() == SENTINEL),
        "{ctx}: output canary stomped"
    );
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{ctx}: non-finite output"
    );
    for h in 0..KVH {
        assert_eq!(
            gpu.download_raw_bytes(&kc[h]).unwrap(),
            kc_bytes[h],
            "{ctx}: K cache plane {h} modified"
        );
        assert_eq!(
            gpu.download_raw_bytes(&vc[h]).unwrap(),
            vc_bytes[h],
            "{ctx}: V cache plane {h} modified"
        );
    }
    assert_eq!(
        gpu.download_raw_bytes(a.k_stage).unwrap(),
        ksb,
        "{ctx}: K stage modified"
    );
    assert_eq!(
        gpu.download_raw_bytes(a.v_stage).unwrap(),
        vsb,
        "{ctx}: V stage modified"
    );
    gpu.inkling2_attn_prefill_fa2_fwht4(&a).unwrap();
    let again = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    assert!(
        got.iter()
            .zip(&again[..rows * H * D])
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "{ctx}: not bitwise run to run"
    );
    let rows_s: Vec<usize> = if all_rows {
        (0..rows).collect()
    } else {
        let mut v: Vec<usize> = [
            0, 1, 15, 16, 31, 32, 63, 64, 65, 127, 255, 300, 447, 511, 1023, 1500,
        ]
        .into_iter()
        .filter(|&i| i < rows)
        .collect();
        v.push(rows - 1);
        v.dedup();
        v
    };
    let mut worst = 0.0f64;
    for &i in &rows_s {
        let want = reference_fwht4(&o, pos0, window, i, &signs1, &signs2);
        for (k, w) in want.iter().enumerate() {
            worst = worst.max((got[i * H * D + k] as f64 - w).abs());
        }
    }
    eprintln!("{ctx}: max |fwht4 fa2 - f64| {worst:.2e} (bar {FWHT4_BAR:.0e})");
    assert!(worst <= FWHT4_BAR, "{ctx}: {worst:.2e} > {FWHT4_BAR:.0e}");
    for t in kc.into_iter().chain(vc) {
        gpu.free_tensor(t).unwrap();
    }
    worst
}

fn case_q4(
    gpu: &mut Gpu,
    rows: usize,
    pos0: usize,
    window: usize,
    all_rows: bool,
    poison: bool,
) -> f64 {
    let ring = if window > 0 { window } else { 2112 };
    let last = pos0 + rows - 1;
    let mut r = Lcg(0x517c_c1b7 ^ (rows * 131 + pos0 * 7 + window) as u64);
    let mut o = Ops {
        q: r.vec(rows * H * D, 2.0),
        rel: r.vec(rows * H * NREL, 1.0),
        sinks: r.vec(rows * H, 1.0),
        table: r.vec(NREL * EXT, 0.5),
        kf: vec![],
        vf: vec![],
    };
    let (mut kc, mut vc, mut ksb, mut vsb) = (vec![], vec![], vec![], vec![]);
    let (mut kc_bytes, mut vc_bytes) = (vec![], vec![]);
    for _ in 0..KVH {
        let (kb, kr) = q4(&r.vec((last + 1) * D, 1.0));
        let (vb, vr) = q4(&r.vec((last + 1) * D, 1.0));
        let mut kcb = vec![0xffu8; ring * 72];
        let mut vcb = vec![0xffu8; ring * 72];
        if !poison {
            kcb.fill(0);
            vcb.fill(0);
        }
        let lo = if window > 0 {
            pos0.saturating_sub(window)
        } else {
            0
        };
        for j in lo..pos0 {
            let s = (j % ring) * 72;
            kcb[s..s + 72].copy_from_slice(&kb[j * 72..(j + 1) * 72]);
            vcb[s..s + 72].copy_from_slice(&vb[j * 72..(j + 1) * 72]);
        }
        kc.push(upload_q4(gpu, &kcb));
        vc.push(upload_q4(gpu, &vcb));
        kc_bytes.push(kcb);
        vc_bytes.push(vcb);
        ksb.extend_from_slice(&kb[pos0 * 72..]);
        vsb.extend_from_slice(&vb[pos0 * 72..]);
        o.kf.push(kr);
        o.vf.push(vr);
    }
    let sentinel = vec![f32::from_bits(SENTINEL); (rows + 1) * H * D];
    let a = Inkling2PrefillAttn {
        q: &gpu.upload_f32(&o.q, &[rows, H, D]).unwrap(),
        rel: &gpu.upload_f32(&o.rel, &[rows, H, NREL]).unwrap(),
        sinks: &gpu.upload_f32(&o.sinks, &[rows, H]).unwrap(),
        table: &gpu.upload_f32(&o.table, &[NREL, EXT]).unwrap(),
        k_cache: &kc,
        v_cache: &vc,
        k_stage: &upload_q4(gpu, &ksb),
        v_stage: &upload_q4(gpu, &vsb),
        out: &gpu.upload_f32(&sentinel, &[sentinel.len()]).unwrap(),
        rows,
        pos0,
        window,
        ring_rows: ring,
        n_extent: EXT,
    };
    let ctx = format!("q4 rows {rows} pos0 {pos0} window {window}");
    gpu.inkling2_attn_prefill_fa2_q4(&a).unwrap();
    let to_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let got_all = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    let got = &got_all[..rows * H * D];
    assert!(
        got_all[rows * H * D..]
            .iter()
            .all(|x| x.to_bits() == SENTINEL),
        "{ctx}: output canary stomped"
    );
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{ctx}: non-finite output"
    );
    for h in 0..KVH {
        assert_eq!(
            gpu.download_raw_bytes(&kc[h]).unwrap(),
            kc_bytes[h],
            "{ctx}: K cache plane {h} modified"
        );
        assert_eq!(
            gpu.download_raw_bytes(&vc[h]).unwrap(),
            vc_bytes[h],
            "{ctx}: V cache plane {h} modified"
        );
    }
    assert_eq!(
        gpu.download_raw_bytes(a.k_stage).unwrap(),
        ksb,
        "{ctx}: K stage modified"
    );
    assert_eq!(
        gpu.download_raw_bytes(a.v_stage).unwrap(),
        vsb,
        "{ctx}: V stage modified"
    );
    gpu.inkling2_attn_prefill_fa2_q4(&a).unwrap();
    let again = to_f32(&gpu.download_raw_bytes(a.out).unwrap());
    assert!(
        got.iter()
            .zip(&again[..rows * H * D])
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "{ctx}: not bitwise run to run"
    );
    let rows_s: Vec<usize> = if all_rows {
        (0..rows).collect()
    } else {
        let mut v: Vec<usize> = [
            0, 1, 15, 16, 31, 32, 63, 64, 65, 127, 255, 300, 447, 511, 1023, 1500,
        ]
        .into_iter()
        .filter(|&i| i < rows)
        .collect();
        v.push(rows - 1);
        v.dedup();
        v
    };
    let mut worst = 0.0f64;
    for &i in &rows_s {
        let want = reference(&o, pos0, window, i);
        for (k, w) in want.iter().enumerate() {
            worst = worst.max((got[i * H * D + k] as f64 - w).abs());
        }
    }
    eprintln!("{ctx}: max |q4 fa2 - f64| {worst:.2e} (bar {Q4_BAR:.0e})");
    assert!(worst <= Q4_BAR, "{ctx}: {worst:.2e} > {Q4_BAR:.0e}");
    for t in kc.into_iter().chain(vc) {
        gpu.free_tensor(t).unwrap();
    }
    worst
}

fn card(accept: &[&str]) -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if !accept.contains(&gpu.arch.as_str()) {
        eprintln!("skip: {} is not one of {accept:?}", gpu.arch);
        return None;
    }
    Some(gpu)
}

const GFX11: [&str; 2] = ["gfx1100", "gfx1151"];

#[test]
#[ignore = "requires gfx1201"]
fn prefill_fa2_matches_f64_reference_gfx1201() {
    let Some(mut gpu) = card(&["gfx1201"]) else {
        return;
    };
    // (rows, pos0, window): SWA blocks incl. the ring wrap, full causal past the extent,
    // ragged tiles and pos0 off every tile grid.
    for (rows, pos0, window) in [
        (512, 1024, 1024),
        (512, 0, 1024),
        (37, 1000, 1024),
        (300, 1501, 1024),
        (1, 0, 1024),
        (512, 1536, 0),
        (70, 2040, 0),
        (300, 1, 0),
        (1, 777, 0),
    ] {
        case(&mut gpu, rows, pos0, window, false, false);
    }
}

/// Kill gate: one fixture per layout (SWA with the ring wrapped, and a full
/// causal visit past the extent), every row / head / channel checked.
#[test]
#[ignore = "requires gfx1100 or gfx1151"]
fn prefill_fa2_kill_gate_gfx11() {
    let Some(mut gpu) = card(&GFX11) else { return };
    case(&mut gpu, 70, 1001, 1024, true, true);
    case(&mut gpu, 70, 1030, 0, true, true);
}

/// Full edge matrix on gfx11: n = 1, odd rows, 512 / 1024 / 2048 blocks, full
/// and SWA rings, wrap, blocks wider than the ring, keys past the extent.
#[test]
#[ignore = "requires gfx1100 or gfx1151"]
fn prefill_fa2_matches_f64_reference_gfx11() {
    let Some(mut gpu) = card(&GFX11) else { return };
    // (rows, pos0, window)
    let matrix: [(usize, usize, usize); 33] = [
        // SWA (ring = window = 1024)
        (1, 0, 1024),
        (1, 1023, 1024),
        (1, 1024, 1024),
        (1, 5000, 1024),
        (2, 1023, 1024),
        (15, 7, 1024),
        (16, 0, 1024),
        (17, 31, 1024),
        (31, 1000, 1024),
        (33, 1024, 1024),
        (37, 1000, 1024),
        (63, 513, 1024),
        (65, 1900, 1024),
        (70, 2040, 1024),
        (200, 0, 1024),
        (200, 1500, 1024),
        (300, 1501, 1024),
        (512, 0, 1024),
        (512, 1024, 1024),
        (512, 1536, 1024),
        (1024, 0, 1024),
        (1024, 1024, 1024),
        (2048, 0, 1024),
        (2048, 1024, 1024),
        // full causal (ring 2112)
        (1, 0, 0),
        (1, 777, 0),
        (300, 1, 0),
        (70, 2040, 0),
        (512, 0, 0),
        (512, 1536, 0),
        (1024, 0, 0),
        (1024, 1000, 0),
        (2048, 0, 0),
    ];
    let mut worst = 0.0f64;
    for (rows, pos0, window) in matrix {
        worst = worst.max(case(&mut gpu, rows, pos0, window, false, true));
    }
    eprintln!("gfx11 prefill FA2 matrix: worst {worst:.2e} (bar {BAR:.0e})");
}

#[test]
#[ignore = "requires gfx1100 and the HIP toolchain"]
fn prefill_fa2_q8_matches_f64_reference_gfx1100() {
    let Some(mut gpu) = card(&["gfx1100"]) else {
        return;
    };
    let matrix = [
        (1, 0, 1024),
        (1, 1024, 1024),
        (37, 1000, 1024),
        (65, 1900, 1024),
        (512, 1024, 1024),
        (1024, 1024, 1024),
        (1, 777, 0),
        (70, 2040, 0),
        (512, 0, 0),
        (512, 1536, 0),
    ];
    let mut worst = 0.0f64;
    for (rows, pos0, window) in matrix {
        worst = worst.max(case_q8(&mut gpu, rows, pos0, window, false, true));
    }
    eprintln!("gfx1100 Q8 prefill FA2 matrix: worst {worst:.2e} (bar {BAR:.0e})");
}

#[test]
#[ignore = "requires gfx1100 and the HIP toolchain"]
fn prefill_fa2_q4_matches_f64_reference_gfx1100() {
    let Some(mut gpu) = card(&["gfx1100"]) else {
        return;
    };
    let matrix = [
        (1, 0, 1024),
        (1, 1024, 1024),
        (37, 1000, 1024),
        (65, 1900, 1024),
        (512, 1024, 1024),
        (1024, 1024, 1024),
        (2048, 0, 1024),
        (1, 777, 0),
        (70, 2040, 0),
        (512, 0, 0),
        (512, 1536, 0),
        (2048, 0, 0),
    ];
    let mut worst = 0.0f64;
    for (rows, pos0, window) in matrix {
        worst = worst.max(case_q4(&mut gpu, rows, pos0, window, false, true));
    }
    eprintln!("gfx1100 Q4 prefill FA2 matrix: worst {worst:.2e} (bar {Q4_BAR:.0e})");
}

#[test]
#[ignore = "requires gfx1100 and the HIP toolchain"]
fn prefill_fa2_fwht4_matches_f64_reference_gfx1100() {
    let Some(mut gpu) = card(&["gfx1100"]) else {
        return;
    };
    let matrix = [
        (1, 0, 1024),
        (1, 1024, 1024),
        (37, 1000, 1024),
        (65, 1900, 1024),
        (512, 1024, 1024),
        (1024, 1024, 1024),
        (2048, 0, 1024),
        (1, 777, 0),
        (70, 2040, 0),
        (512, 0, 0),
        (512, 1536, 0),
        (2048, 0, 0),
    ];
    let mut worst = 0.0f64;
    for (rows, pos0, window) in matrix {
        worst = worst.max(case_fwht4(&mut gpu, rows, pos0, window, false, true));
    }
    eprintln!("gfx1100 fwht4 prefill FA2 matrix: worst {worst:.2e} (bar {FWHT4_BAR:.0e})");
}

// ---------------------------------------------------------------------------
// timing against the row-exact control
// ---------------------------------------------------------------------------

/// `inkling2_gf_attn_decode_f32` of `hipfire-arch-inkling2/src/gpu_forward.rs`
/// (the scalar decode attention `attn_row_exact` launches per row), verbatim.
const SCALAR_ATTN_SRC: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
extern "C" __global__ void inkling2_gf_attn_decode_f32(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k0, const unsigned short* __restrict__ k1,
    const unsigned short* __restrict__ k2, const unsigned short* __restrict__ k3,
    const unsigned short* __restrict__ k4, const unsigned short* __restrict__ k5,
    const unsigned short* __restrict__ k6, const unsigned short* __restrict__ k7,
    const unsigned short* __restrict__ v0, const unsigned short* __restrict__ v1,
    const unsigned short* __restrict__ v2, const unsigned short* __restrict__ v3,
    const unsigned short* __restrict__ v4, const unsigned short* __restrict__ v5,
    const unsigned short* __restrict__ v6, const unsigned short* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    int n_kv, float inv_sqrt_d)
{
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    const unsigned short* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned short* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned short* kb = ks[h / 3];
    const unsigned short* vb = vs[h / 3];
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qd = qh[d];
    float m = 0.0f, l = 1.0f, o = 0.0f;
    __shared__ float sh[128];
    for (int k = 0; k < n_kv; ++k) {
        int kk = slots[k];
        float kd = __half2float(__ushort_as_half(kb[(size_t)kk * 128 + d]));
        sh[d] = qd * kd;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) sh[d] += sh[d + s];
            __syncthreads();
        }
        float s = sh[0] * inv_sqrt_d + bh[k];
        float m_new = fmaxf(m, s);
        float a = expf(m - m_new);
        float e = expf(s - m_new);
        l = l * a + e;
        float vd = __half2float(__ushort_as_half(vb[(size_t)kk * 128 + d]));
        o = o * a + e * vd;
        m = m_new;
        __syncthreads();
    }
    out[(size_t)h * 128 + d] = o / l;
}
"#;

/// Median of `n` timed runs of `f` (ms), device-synchronized.
fn time_ms(gpu: &mut Gpu, n: usize, mut f: impl FnMut(&mut Gpu)) -> f64 {
    let mut v: Vec<f64> = (0..n)
        .map(|_| {
            gpu.hip.device_synchronize().unwrap();
            let t = std::time::Instant::now();
            f(gpu);
            gpu.hip.device_synchronize().unwrap();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Blocked FA2 prefill vs the row-exact control at real shapes: SWA (ring 1024)
/// and full-causal blocks of 512 and 2048 rows from position 0.
#[test]
#[ignore = "requires gfx1100 or gfx1151 (timing)"]
fn prefill_fa2_beats_row_exact_gfx11() {
    let Some(mut gpu) = card(&GFX11) else { return };
    gpu.ensure_kernel_public(
        "inkling2_attn_prefill_timing_ctrl",
        SCALAR_ATTN_SRC,
        "inkling2_gf_attn_decode_f32",
    )
    .unwrap();
    let mut lines = Vec::new();
    for (rows, window) in [(512usize, 1024usize), (2048, 1024), (512, 0), (2048, 0)] {
        let pos0 = 0usize;
        let ring = if window > 0 { window } else { 2112 };
        let mut r = Lcg(0x71_3317 ^ (rows + window) as u64);
        let q = gpu
            .upload_f32(&r.vec(rows * H * D, 2.0), &[rows, H, D])
            .unwrap();
        let rel = gpu
            .upload_f32(&r.vec(rows * H * NREL, 1.0), &[rows, H, NREL])
            .unwrap();
        let sinks = gpu.upload_f32(&r.vec(rows * H, 1.0), &[rows, H]).unwrap();
        let table = gpu
            .upload_f32(&r.vec(NREL * EXT, 0.5), &[NREL, EXT])
            .unwrap();
        let mut kc = vec![];
        let mut vc = vec![];
        let mut ks = vec![];
        let mut vs = vec![];
        for _ in 0..KVH {
            let (kb, _) = f16(&r.vec(rows.max(ring) * D, 1.0));
            let (vb, _) = f16(&r.vec(rows.max(ring) * D, 1.0));
            kc.push(
                gpu.upload_raw(&kb[..ring * D * 2], &[ring * D * 2])
                    .unwrap(),
            );
            vc.push(
                gpu.upload_raw(&vb[..ring * D * 2], &[ring * D * 2])
                    .unwrap(),
            );
            ks.extend_from_slice(&kb[..rows * D * 2]);
            vs.extend_from_slice(&vb[..rows * D * 2]);
        }
        let out = gpu.alloc_tensor(&[rows, H, D], DType::F32).unwrap();
        let a = Inkling2PrefillAttn {
            q: &q,
            rel: &rel,
            sinks: &sinks,
            table: &table,
            k_cache: &kc,
            v_cache: &vc,
            k_stage: &gpu.upload_raw(&ks, &[ks.len()]).unwrap(),
            v_stage: &gpu.upload_raw(&vs, &[vs.len()]).unwrap(),
            out: &out,
            rows,
            pos0,
            window,
            ring_rows: ring,
            n_extent: EXT,
        };
        gpu.inkling2_attn_prefill_fa2(&a).unwrap();
        let fa2_ms = time_ms(&mut gpu, 7, |g| g.inkling2_attn_prefill_fa2(&a).unwrap());
        // Row-exact control: per row two map uploads, the bias gather, the scalar attention.
        let ctrl_out = gpu.alloc_tensor(&[H * D], DType::F32).unwrap();
        let isd = 1.0f32 / (D as f32).sqrt();
        let ctrl_ms = time_ms(&mut gpu, 1, |g| {
            // Temps die at the end of the block, as the visit arena of attn_row_exact.
            let mut temps = Vec::new();
            for i in 0..rows {
                let pos = pos0 + i;
                let lo = if window > 0 {
                    (pos + 1).saturating_sub(window)
                } else {
                    0
                };
                let n_kv = pos + 1 - lo;
                let slots: Vec<u8> = (lo..=pos)
                    .flat_map(|j| ((j % ring) as i32).to_le_bytes())
                    .collect();
                let dists: Vec<u8> = (lo..=pos)
                    .flat_map(|j| ((pos - j) as i32).to_le_bytes())
                    .collect();
                let d_slots = g.upload_raw(&slots, &[slots.len()]).unwrap();
                let d_dists = g.upload_raw(&dists, &[dists.len()]).unwrap();
                let bias = g.alloc_tensor(&[H, n_kv], DType::F32).unwrap();
                let mut rv = rel.sub_offset(i * H * NREL, H * NREL);
                rv.shape = vec![H, NREL];
                let mut sv = sinks.sub_offset(i * H, H);
                sv.shape = vec![H];
                g.inkling2_rel_bias_gather_f32(
                    &rv, &table, &sv, &d_dists, &bias, NREL, H, EXT, n_kv,
                )
                .unwrap();
                let qv = q.sub_offset(i * H * D, H * D);
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(qv.buf.as_ptr());
                for t in kc.iter().chain(vc.iter()) {
                    b.push_ptr(t.buf.as_ptr());
                }
                b.push_ptr(bias.buf.as_ptr());
                b.push_ptr(d_slots.buf.as_ptr());
                b.push_ptr(ctrl_out.buf.as_ptr());
                b.push_i32(n_kv as i32);
                b.push_f32(isd);
                b.pad_to(16);
                g.launch_kernel_blob(
                    "inkling2_gf_attn_decode_f32",
                    [H as u32, 1, 1],
                    [D as u32, 1, 1],
                    (D * 4) as u32,
                    b.as_mut_slice(),
                )
                .unwrap();
                temps.extend([d_slots, d_dists, bias]);
            }
            g.hip.device_synchronize().unwrap();
            for t in temps {
                g.free_tensor(t).unwrap();
            }
        });
        // The `attn_fa2` arm of attn_row_exact: per row the gather and the split-KV
        // FA2 decode attention (`Fa2Bias::Rows`) instead of the scalar kernel.
        let lse = gpu
            .alloc_tensor(&[INKLING2_ATTN_MAX_SPLITS * H], DType::F32)
            .unwrap();
        let oacc = gpu
            .alloc_tensor(&[INKLING2_ATTN_MAX_SPLITS * H * D], DType::F32)
            .unwrap();
        // Median of three: the first run absorbs the decode kernels' JIT.
        let ctrl_fa2_ms = time_ms(&mut gpu, 3, |g| {
            let mut temps = Vec::new();
            for i in 0..rows {
                let pos = pos0 + i;
                let lo = if window > 0 {
                    (pos + 1).saturating_sub(window)
                } else {
                    0
                };
                let n_kv = pos + 1 - lo;
                let slots: Vec<u8> = (lo..=pos)
                    .flat_map(|j| ((j % ring) as i32).to_le_bytes())
                    .collect();
                let dists: Vec<u8> = (lo..=pos)
                    .flat_map(|j| ((pos - j) as i32).to_le_bytes())
                    .collect();
                let d_slots = g.upload_raw(&slots, &[slots.len()]).unwrap();
                let d_dists = g.upload_raw(&dists, &[dists.len()]).unwrap();
                let bias = g.alloc_tensor(&[H, n_kv], DType::F32).unwrap();
                let mut rv = rel.sub_offset(i * H * NREL, H * NREL);
                rv.shape = vec![H, NREL];
                let mut sv = sinks.sub_offset(i * H, H);
                sv.shape = vec![H];
                g.inkling2_rel_bias_gather_f32(
                    &rv, &table, &sv, &d_dists, &bias, NREL, H, EXT, n_kv,
                )
                .unwrap();
                let qv = q.sub_offset(i * H * D, H * D);
                g.inkling2_attn_decode_fa2(
                    &qv,
                    &kc,
                    &vc,
                    Fa2Bias::Rows(&bias),
                    &d_slots,
                    &lse,
                    &oacc,
                    &ctrl_out,
                    n_kv,
                    inkling2_attn_fa2_splits(n_kv, inkling2_attn_fa2_long_splits(&g.arch_caps)),
                )
                .unwrap();
                temps.extend([d_slots, d_dists, bias]);
            }
            g.hip.device_synchronize().unwrap();
            for t in temps {
                g.free_tensor(t).unwrap();
            }
        });
        lines.push(format!(
            "rows {rows} window {window}: blocked fa2 {fa2_ms:.3} ms; row-exact scalar {ctrl_ms:.1} ms ({:.0}x), row-exact fa2-decode {ctrl_fa2_ms:.1} ms ({:.0}x)",
            ctrl_ms / fa2_ms,
            ctrl_fa2_ms / fa2_ms
        ));
        assert!(
            fa2_ms < ctrl_ms && fa2_ms < ctrl_fa2_ms,
            "rows {rows} window {window}: blocked FA2 {fa2_ms:.3} ms does not beat row-exact (scalar {ctrl_ms:.1} ms, fa2-decode {ctrl_fa2_ms:.1} ms)"
        );
    }
    for l in lines {
        eprintln!("{l}");
    }
}
