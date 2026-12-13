// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-790: inside `Gpu::short_prefill_scope`, the gfx1151 GQA WMMA prefill
//! attention gives each query row bits that depend only on its own and
//! earlier rows. The gfx11 WMMA sums key pairs, so the default entries read
//! the V of the masked key after a row at an even position. The test changes
//! or drops the rows after a cut and requires equal bits for the rows before
//! it, at even and odd cuts, for both Gemma 4 26B-A4B head shapes, from start
//! position 0 and from a resumed position. The values must stay within 1e-2
//! of the default entries.
//!
//! `#[ignore]`d: needs a gfx1151 GPU. Run explicitly:
//!
//!   cargo test -p rdna-compute --release --test attention_prefill_gqa_row_exact \
//!       -- --ignored --test-threads=1

use rdna_compute::{DType, Gpu};

const ROWS: usize = 256;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Q8_0 blocks with a small positive F16 scale and random codes.
fn q8(rng: &mut Rng, bytes: &mut [u8]) {
    for blk in bytes.chunks_mut(34) {
        let scale = half::f16::from_f32(0.005 + 0.05 * rng.next()).to_bits();
        blk[..2].copy_from_slice(&scale.to_le_bytes());
        for c in &mut blk[2..] {
            *c = ((rng.next() * 254.0) as i32 - 127) as i8 as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attend(
    gpu: &mut Gpu,
    q: &[f32],
    k: &[u8],
    v: &[u8],
    shape: (usize, usize, usize, i32),
    start: usize,
    rows: usize,
) -> Vec<u32> {
    let (nh, nkv, hd, window) = shape;
    let qt = gpu
        .upload_f32(&q[..rows * nh * hd], &[rows * nh * hd])
        .unwrap();
    let kt = gpu.upload_raw(k, &[k.len()]).unwrap();
    let vt = gpu.upload_raw(v, &[v.len()]).unwrap();
    let out = gpu.zeros(&[rows * nh * hd], DType::F32).unwrap();
    let pos: Vec<u8> = (start as i32..(start + rows) as i32)
        .flat_map(i32::to_le_bytes)
        .collect();
    let pt = gpu.upload_raw(&pos, &[rows]).unwrap();
    gpu.attention_q8_0_prefill_gqa_wmma(&qt, &kt, &vt, &out, &pt, nh, nkv, hd, rows, window)
        .unwrap();
    let bits = gpu
        .download_f32(&out)
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    for t in [qt, kt, vt, out, pt] {
        gpu.free_tensor(t).unwrap();
    }
    bits
}

#[test]
#[ignore = "needs a gfx1151 GPU"]
fn short_prefill_attention_rows_do_not_read_later_rows() {
    let mut gpu = Gpu::init().expect("GPU init");
    assert!(
        gpu.arch_caps.is_gfx1151(),
        "gfx1151 only, found {}",
        gpu.arch
    );
    // Gemma 4 26B-A4B: sliding (head_dim 256, 16q:8kv, window 1024), full
    // (head_dim 512, 16q:2kv). Start 37 is a resumed suffix: its positions are
    // not the batch row indices (Loki HIPF-914 M9).
    let shapes = [(16, 8, 256, 1024), (16, 2, 512, 0)];
    for (shape, start) in shapes.into_iter().flat_map(|s| [(s, 0), (s, 37)]) {
        let (nh, nkv, hd, _) = shape;
        let row_bytes = nkv * (hd / 32) * 34;
        let kv_bytes = (start + ROWS) * row_bytes;
        let mut rng = Rng(790 + hd as u64 + start as u64);
        let q: Vec<f32> = (0..ROWS * nh * hd)
            .map(|_| rng.next() * 8.0 - 4.0)
            .collect();
        let (mut k, mut v) = (vec![0u8; kv_bytes], vec![0u8; kv_bytes]);
        q8(&mut rng, &mut k);
        q8(&mut rng, &mut v);
        let case = format!("hd {hd} start {start}");
        let prior = gpu.short_prefill_scope;
        gpu.short_prefill_scope = false;
        let default = attend(&mut gpu, &q, &k, &v, shape, start, ROWS);
        gpu.short_prefill_scope = true;
        let full = attend(&mut gpu, &q, &k, &v, shape, start, ROWS);
        // Same attention values as the default entries; only the rounding of
        // the diagonal key moves (both are within 1e-3 of an f64 reference).
        // Dropping the diagonal key costs several units (Loki HIPF-899 M4).
        // `all` and not a max fold: a NaN difference must fail (HIPF-914 M12).
        assert!(
            full.iter()
                .zip(&default)
                .all(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).abs() < 1e-2),
            "{case}: exact differs from default by 1e-2 or more, or is NaN"
        );
        for cut in [1, 2, 11, 18, 63, 64, 81, 88, 174, 181, 254] {
            let (mut k2, mut v2) = (k.clone(), v.clone());
            q8(&mut rng, &mut k2[(start + cut) * row_bytes..]);
            q8(&mut rng, &mut v2[(start + cut) * row_bytes..]);
            let changed = attend(&mut gpu, &q, &k2, &v2, shape, start, ROWS);
            let dropped = attend(&mut gpu, &q, &k, &v, shape, start, cut);
            let n = cut * nh * hd;
            assert!(
                full[..n] == changed[..n],
                "{case}: rows < {cut} read later K/V"
            );
            assert!(
                full[..n] == dropped[..n],
                "{case}: rows < {cut} depend on the batch"
            );
        }
        gpu.short_prefill_scope = prior;
    }
}
