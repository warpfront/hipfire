// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (gfx1201, gfx1100, gfx1151) for the Q8_0 K/V reader of the
//! Inkling-2 blocked-prefill FA2 attention (`Gpu::inkling2_attn_prefill_fa2_q8`).
//!
//! Oracle: random Q8 planes (shared Qwen layout `[rows][8][4][34]`: f16 scale +
//! 32 int8; zero blocks, signed-zero scales, saturated +-127) are
//! CPU-dequantized with the exact formula `(f16)(f32(scale) * f32(q))` into the
//! F16 head-major layout (cache head planes and the `[8, rows, 128]` stage) and
//! fed to the trusted F16 launcher; the Q8 launcher reads the bytes. The two
//! outputs must be BITWISE equal. Cases: global prefix (`window 0`) and a
//! wrapped SWA ring (window = ring = 1024) with pre-block history from the
//! cache, `pos0 > 0`, and an odd final query tile (rows not a multiple of 64).
//! Planted faults (head stride 128 instead of 136; a corrupted scale byte in
//! the cache) must make the comparison fail.
//!
//! `#[ignore]`d: needs the named card. Run explicitly (through the GPU fabric):
//!
//!   cargo test -p rdna-compute --release --test inkling2_q8_prefill_hw -- --ignored --nocapture --test-threads=1

use rdna_compute::inkling2_attention_prefill::Inkling2PrefillAttn;
use rdna_compute::{Gpu, GpuTensor};

const H: usize = 24;
const KVH: usize = 8;
const D: usize = 128;
const NREL: usize = 16;
const EXT: usize = 1024;
const ROW: usize = 1088;
const HEAD: usize = 136;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * s).collect()
    }
}

/// One random Q8 row (8 heads x 4 blocks x 34 B).
fn q8_row(r: &mut Lcg) -> Vec<u8> {
    let mut row = vec![0u8; ROW];
    for blk in row.chunks_exact_mut(34) {
        let kind = r.next() % 8;
        let scale: u16 = match kind {
            0 => 0x0000, // zero block
            1 => 0x8000, // signed-zero scale
            _ => half::f16::from_f32(0.002 + (r.unit() * 0.5 + 0.5) * 0.02).to_bits(),
        };
        blk[0..2].copy_from_slice(&scale.to_le_bytes());
        for (i, b) in blk[2..].iter_mut().enumerate() {
            let q: i8 = match kind {
                0 => 0,
                2 => {
                    if (i + r.next() as usize) % 2 == 0 {
                        127
                    } else {
                        -127
                    }
                }
                _ => ((r.next() % 255) as i32 - 127) as i8,
            };
            *b = q as u8;
        }
    }
    row
}

/// F16 bits of head `h` of a Q8 row: `(f16)(f32(scale) * f32(q))`.
fn dequant_head(row: &[u8], h: usize) -> Vec<u16> {
    (0..D)
        .map(|c| {
            let o = h * HEAD + (c / 32) * 34;
            let s = half::f16::from_bits(u16::from_le_bytes([row[o], row[o + 1]])).to_f32();
            let q = row[o + 2 + c % 32] as i8;
            half::f16::from_f32(s * q as f32).to_bits()
        })
        .collect()
}

fn le16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|b| b.to_le_bytes()).collect()
}

/// Row with head `h` moved to byte `h * 128` (the wrong stride), tail zeroed.
fn wrong_stride(row: &[u8]) -> Vec<u8> {
    let mut o = vec![0u8; ROW];
    for h in 0..KVH {
        o[h * 128..h * 128 + HEAD].copy_from_slice(&row[h * HEAD..(h + 1) * HEAD]);
    }
    o
}

struct Fault {
    stride: bool,
    scale: bool,
}

/// Runs both launchers on one case; returns whether the two outputs are
/// bitwise equal. `fault` perturbs the Q8 arm only.
fn run(gpu: &mut Gpu, rows: usize, pos0: usize, window: usize, fault: Option<Fault>) -> bool {
    let ring = if window > 0 { window } else { 2112 };
    let last = pos0 + rows - 1;
    let mut r = Lcg(0x51ed_270b ^ (rows * 131 + pos0 * 7 + window) as u64);
    let q = r.vec(rows * H * D, 2.0);
    let rel = r.vec(rows * H * NREL, 1.0);
    let sinks = r.vec(rows * H, 1.0);
    let table = r.vec(NREL * EXT, 0.5);
    let krow: Vec<Vec<u8>> = (0..=last).map(|_| q8_row(&mut r)).collect();
    let vrow: Vec<Vec<u8>> = (0..=last).map(|_| q8_row(&mut r)).collect();
    let lo = if window > 0 {
        pos0.saturating_sub(window)
    } else {
        0
    };

    // Q8 arm bytes (cache ring plane + stage plane), F16 arm planes.
    let mut kc8 = vec![0u8; ring * ROW];
    let mut vc8 = vec![0u8; ring * ROW];
    for j in lo..pos0 {
        let s = (j % ring) * ROW;
        kc8[s..s + ROW].copy_from_slice(&krow[j]);
        vc8[s..s + ROW].copy_from_slice(&vrow[j]);
    }
    let mut ks8 = Vec::with_capacity(rows * ROW);
    let mut vs8 = Vec::with_capacity(rows * ROW);
    for i in 0..rows {
        ks8.extend_from_slice(&krow[pos0 + i]);
        vs8.extend_from_slice(&vrow[pos0 + i]);
    }
    let mut kc16 = vec![vec![0u8; ring * D * 2]; KVH];
    let mut vc16 = vec![vec![0u8; ring * D * 2]; KVH];
    let mut ks16 = vec![0u8; KVH * rows * D * 2];
    let mut vs16 = vec![0u8; KVH * rows * D * 2];
    for h in 0..KVH {
        for j in lo..pos0 {
            let s = (j % ring) * D * 2;
            kc16[h][s..s + D * 2].copy_from_slice(&le16(&dequant_head(&krow[j], h)));
            vc16[h][s..s + D * 2].copy_from_slice(&le16(&dequant_head(&vrow[j], h)));
        }
        for i in 0..rows {
            let s = (h * rows + i) * D * 2;
            ks16[s..s + D * 2].copy_from_slice(&le16(&dequant_head(&krow[pos0 + i], h)));
            vs16[s..s + D * 2].copy_from_slice(&le16(&dequant_head(&vrow[pos0 + i], h)));
        }
    }
    if let Some(f) = &fault {
        if f.stride {
            for plane in [&mut kc8, &mut vc8, &mut ks8, &mut vs8] {
                for row in plane.chunks_exact_mut(ROW) {
                    let w = wrong_stride(row);
                    row.copy_from_slice(&w);
                }
            }
        }
        if f.scale {
            assert!(pos0 > 0, "scale fault needs a cache key");
            // Key pos0 - 1 is visible to every query row of the block.
            let s = ((pos0 - 1) % ring) * ROW + 3 * HEAD;
            let b = u16::from_le_bytes([kc8[s], kc8[s + 1]]) ^ 0x0400;
            kc8[s..s + 2].copy_from_slice(&b.to_le_bytes());
        }
    }

    let qt = gpu.upload_f32(&q, &[rows, H, D]).unwrap();
    let relt = gpu.upload_f32(&rel, &[rows, H, NREL]).unwrap();
    let sinkt = gpu.upload_f32(&sinks, &[rows, H]).unwrap();
    let tab = gpu.upload_f32(&table, &[NREL, EXT]).unwrap();
    let up = |g: &mut Gpu, b: &[u8]| g.upload_raw(b, &[b.len()]).unwrap();
    let out_zero = vec![0u8; rows * H * D * 4];

    // F16 arm.
    let kcs: Vec<GpuTensor> = kc16.iter().map(|b| up(gpu, b)).collect();
    let vcs: Vec<GpuTensor> = vc16.iter().map(|b| up(gpu, b)).collect();
    let (kst, vst) = (up(gpu, &ks16), up(gpu, &vs16));
    let out16 = up(gpu, &out_zero);
    {
        let a = Inkling2PrefillAttn {
            q: &qt,
            rel: &relt,
            sinks: &sinkt,
            table: &tab,
            k_cache: &kcs,
            v_cache: &vcs,
            k_stage: &kst,
            v_stage: &vst,
            out: &out16,
            rows,
            pos0,
            window,
            ring_rows: ring,
            n_extent: EXT,
        };
        gpu.inkling2_attn_prefill_fa2(&a).unwrap();
    }
    let want = gpu.download_raw_bytes(&out16).unwrap();

    // Q8 arm.
    let kcq = [up(gpu, &kc8)];
    let vcq = [up(gpu, &vc8)];
    let (ksq, vsq) = (up(gpu, &ks8), up(gpu, &vs8));
    let out8 = up(gpu, &out_zero);
    {
        let a = Inkling2PrefillAttn {
            q: &qt,
            rel: &relt,
            sinks: &sinkt,
            table: &tab,
            k_cache: &kcq,
            v_cache: &vcq,
            k_stage: &ksq,
            v_stage: &vsq,
            out: &out8,
            rows,
            pos0,
            window,
            ring_rows: ring,
            n_extent: EXT,
        };
        gpu.inkling2_attn_prefill_fa2_q8(&a).unwrap();
    }
    let got = gpu.download_raw_bytes(&out8).unwrap();
    assert!(
        want.chunks_exact(4)
            .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()),
        "rows {rows} pos0 {pos0} window {window}: F16 oracle not finite"
    );
    let equal = want == got;

    // Fail closed: wrong slice count / undersized planes name the error.
    if fault.is_none() && pos0 > 0 {
        let a = Inkling2PrefillAttn {
            q: &qt,
            rel: &relt,
            sinks: &sinkt,
            table: &tab,
            k_cache: &kcs,
            v_cache: &vcs,
            k_stage: &ksq,
            v_stage: &vsq,
            out: &out8,
            rows,
            pos0,
            window,
            ring_rows: ring,
            n_extent: EXT,
        };
        let e = gpu.inkling2_attn_prefill_fa2_q8(&a).unwrap_err();
        assert!(
            format!("{e:?}").contains("inkling2_attn_prefill_fa2_q8"),
            "8-plane cache must fail closed with a named error: {e:?}"
        );
        let small = up(gpu, &ks8[..rows * ROW - 1]);
        let a = Inkling2PrefillAttn {
            q: &qt,
            rel: &relt,
            sinks: &sinkt,
            table: &tab,
            k_cache: &kcq,
            v_cache: &vcq,
            k_stage: &small,
            v_stage: &vsq,
            out: &out8,
            rows,
            pos0,
            window,
            ring_rows: ring,
            n_extent: EXT,
        };
        let e = gpu.inkling2_attn_prefill_fa2_q8(&a).unwrap_err();
        assert!(
            format!("{e:?}").contains("inkling2_attn_prefill_fa2_q8"),
            "undersized stage must fail closed with a named error: {e:?}"
        );
        gpu.free_tensor(small).unwrap();
    }

    for t in kcs
        .into_iter()
        .chain(vcs)
        .chain(kcq)
        .chain(vcq)
        .chain([kst, vst, ksq, vsq, out16, out8, qt, relt, sinkt, tab])
    {
        gpu.free_tensor(t).unwrap();
    }
    equal
}

fn card() -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if !["gfx1201", "gfx1100", "gfx1151"].contains(&gpu.arch.as_str()) {
        eprintln!("skip: {} is not gfx1201 / gfx1100 / gfx1151", gpu.arch);
        return None;
    }
    Some(gpu)
}

/// (rows, pos0, window): global prefix with history; odd final tile; wrapped
/// SWA ring (pos0 + rows well past 1024, pos0 off the 64 grid).
const CASES: [(usize, usize, usize); 6] = [
    (37, 0, 0),
    (70, 1000, 0),
    (130, 77, 0),
    (300, 1500, 1024),
    (70, 2049, 1024),
    (257, 1030, 1024),
];

#[test]
#[ignore = "requires gfx1201, gfx1100 or gfx1151"]
fn q8_prefill_bitwise_equals_dequantized_f16() {
    let Some(mut gpu) = card() else {
        return;
    };
    for (rows, pos0, window) in CASES {
        assert!(
            run(&mut gpu, rows, pos0, window, None),
            "rows {rows} pos0 {pos0} window {window}: Q8 output differs from F16 on dequantized planes"
        );
        eprintln!("ok: rows {rows} pos0 {pos0} window {window} bitwise equal");
    }
}

#[test]
#[ignore = "requires gfx1201, gfx1100 or gfx1151"]
fn q8_prefill_planted_faults_are_detected() {
    let Some(mut gpu) = card() else {
        return;
    };
    for (rows, pos0, window) in [(70usize, 1000usize, 0usize), (300, 1500, 1024)] {
        assert!(
            !run(
                &mut gpu,
                rows,
                pos0,
                window,
                Some(Fault {
                    stride: true,
                    scale: false
                })
            ),
            "rows {rows} pos0 {pos0} window {window}: head stride 128 went undetected"
        );
        assert!(
            !run(
                &mut gpu,
                rows,
                pos0,
                window,
                Some(Fault {
                    stride: false,
                    scale: true
                })
            ),
            "rows {rows} pos0 {pos0} window {window}: corrupted scale went undetected"
        );
    }
}
