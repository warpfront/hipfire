// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// GPU validation for the slots bf16 tier's parity route and the fp8 tier's
// fail-closed gate. Companion to `test_kv_slot_desc_ports.rs` (rotated
// tiers); this example covers the two native tiers the slot engine admits:
//
//   1. bf16 scalar slots attend — `attention_bf16_kv_batched_slots` (the
//      kernel the slots Bf16 arm routes through for bit-parity with the
//      sequential `AttnBf16KvBatchedMasked`):
//        a. zero-base parity    — null descriptors vs a zero-base descriptor
//                                 launch must be BIT-identical (the
//                                 port's backwards-compatibility contract).
//        b. non-zero-base       — a 2-slot arena whose slot-0 slabs are
//           understudy            NaN-poisoned while slot 1 holds the real
//                                 data at `legacy_*_base = slab_bytes`; every
//                                 row assigned slot 1. If the kernel ignored
//                                 the base fields the output picks up slot 0's
//                                 poison and diverges hard.
//        c. two-slot mix        — rows alternate between two REAL slots;
//                                 each row's output must equal a plain-cache
//                                 run over that slot's data, bit for bit.
//   2. bf16 slots write parity — `kv_cache_write_bf16_batched` with real
//      descriptors must land bit-identical bytes at the slot base as the
//      plain legacy write, leaving the poisoned slot-0 slab untouched.
//   3. fp8 fail-closed gate    — off gfx1201, both fp8 slots entry points
//      (`kv_cache_write_fp8_e4m3_batched_slots`,
//      `attention_flash_fp8_e4m3_batched_masked_slots`) must return an Err:
//      the kernel TU carries a `#error requires --offload-arch=gfx1201`
//      guard, so the JIT compile refuses before any launch. On gfx1201 the
//      same entry points must refuse any head_dim but 256 (the fp8 writers
//      pin a fixed 32 lanes x 8 dims per head, and the readers decode that
//      pinned geometry), proven there before the launch.
//      The non-slot fp8 entry points (`kv_cache_write_fp8_e4m3`,
//      `attention_flash_fp8_e4m3_tile_batched`,
//      `attention_flash_fp8_e4m3_tile`, the `Fp8E4M3` arm of
//      `kv_cache_write_batched_vmm`, `kv_cache_write_fp8_e4m3_lanes`) share
//      that writer-pinned geometry and must refuse any head_dim but 256 with
//      the named error on ANY arch, proven here before the arch branch
//      (HIPF-1613, S1 follow-up of the HIPF-1833 review).
//   4. fp8 slots parity (exact gfx1201 only, replaces check 3 there) — the
//      same descriptor contract as 1a-1c and 2 for the fp8 tier: zero-base,
//      non-zero-base over a NaN-poisoned slot 0, two-slot mix, and write
//      parity, all BIT-EXACT against the descriptor-less launches.
//   5. flat F16 slot parity (kernel-only; there is no F16 dispatch tier) —
//      compare descriptor-aware batched attention with the one-sequence
//      kernel at HD256/512 for full/windowed context and AR/mixed/multi-row
//      blocks of 1..=64 rows.
//
// Run (GPU required):
//   cargo run --release -p rdna-compute --example test_bf16_slots_parity

use rdna_compute::attention::{VmmKvFormat, VmmKvSide};
use rdna_compute::kv_slots::KvSlotDesc;
use rdna_compute::lane_fa::LaneFaWrite;
use rdna_compute::{Gpu, GpuTensor};

const N_KV_HEADS: usize = 2;
const N_HEADS: usize = 4;
const HEAD_DIM: usize = 256;
const BATCH: usize = 4;
const SLOTS: usize = 2;
const SLAB_TOKENS: usize = 256;
const MAX_CTX: usize = 256;
const POSITIONS: [i32; BATCH] = [31, 63, 127, 200];

/// bf16 token row: 2 bytes/element, no scales.
fn row_bytes() -> usize {
    N_KV_HEADS * HEAD_DIM * 2
}

struct Rng(u32);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1103515245).wrapping_add(12345);
        self.0
    }
    fn f32_unit(&mut self) -> f32 {
        (self.next_u32() % 10_000) as f32 / 10_000.0
    }
}

/// Random FINITE bf16 cache bytes: truncation-converted f32 in [-2, 2) —
/// same bytes both arms read, so parity never depends on the conversion.
fn bf16_slab(rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(SLAB_TOKENS * row_bytes());
    for _ in 0..SLAB_TOKENS * N_KV_HEADS * HEAD_DIM {
        let v = rng.f32_unit() * 4.0 - 2.0;
        out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_ne_bytes());
    }
    out
}

/// NaN-poisoned bf16 slab (0x7FC0 quiet NaN pattern) — any read of it shows
/// up in the attention output, which is what the understudy check relies on.
fn poisoned_slab() -> Vec<u8> {
    vec![0xFCu8, 0x7F].repeat(SLAB_TOKENS * row_bytes() / 2)
}

fn rand_f32_vec(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.f32_unit() * 2.0 - 1.0).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn download_raw(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    let mut buf = vec![0u8; t.buf.size()];
    gpu.hip.memcpy_dtoh(&mut buf, &t.buf).expect("download raw");
    buf
}

fn download_f32(gpu: &Gpu, t: &GpuTensor) -> Vec<f32> {
    download_raw(gpu, t)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

/// Compare raw IEEE bits, including the sign of zero.
fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits())
}

#[cfg(test)]
mod tests {
    use super::same_f32_bits;

    #[test]
    fn bit_parity_rejects_signed_zero_length_and_nonfinite_mismatches() {
        assert!(same_f32_bits(&[0.0, -0.0, 1.0], &[0.0, -0.0, 1.0]));
        assert!(!same_f32_bits(&[0.0], &[-0.0]));
        assert!(!same_f32_bits(&[1.0], &[]));
        assert!(!same_f32_bits(&[f32::NAN], &[f32::NAN]));
        assert!(!same_f32_bits(&[f32::INFINITY], &[f32::INFINITY]));
    }

    #[test]
    fn f16_layouts_cover_ar_mixed_and_multirow_rows() {
        let (ar_pos, ar_slots) = super::f16_row_plan(super::F16Layout::Ar, 256);
        assert_eq!(&ar_pos[..2], &[255, 255]);
        assert_eq!(&ar_slots[..2], &[0, 1]);

        let (mixed_pos, mixed_slots) = super::f16_row_plan(super::F16Layout::Mixed, 256);
        assert_eq!(&mixed_pos[..4], &[255, 224, 255, 225]);
        assert_eq!(&mixed_slots[..4], &[0, 32, 1, 32]);

        let (block_pos, block_slots) = super::f16_row_plan(super::F16Layout::MultiRow, 256);
        assert_eq!(&block_pos[..2], &[192, 193]);
        assert_eq!(&block_slots[..2], &[0, 0]);
    }
}

fn upload_raw(gpu: &Gpu, bytes: &[u8]) -> GpuTensor {
    gpu.upload_raw(bytes, &[bytes.len()]).expect("upload raw")
}

fn upload_f32(gpu: &mut Gpu, vals: &[f32]) -> GpuTensor {
    gpu.upload_f32(vals, &[vals.len()]).expect("upload f32")
}

/// Legacy-mode (page_tokens = 0) descriptors; K and V share the base because
/// bf16, fp8 and f16 strides are equal for K and V within each tier.
fn slab_descs<const N: usize>(gpu: &Gpu, bases: [u64; N]) -> GpuTensor {
    let descs = (0..N).map(|s| KvSlotDesc {
        block_table: 0,
        legacy_k_base: bases[s],
        legacy_v_base: bases[s],
        seq_len: SLAB_TOKENS as i32,
        page_tokens: 0,
    });
    let mut bytes = Vec::with_capacity(N * 32);
    for d in descs {
        bytes.extend_from_slice(&d.block_table.to_ne_bytes());
        bytes.extend_from_slice(&d.legacy_k_base.to_ne_bytes());
        bytes.extend_from_slice(&d.legacy_v_base.to_ne_bytes());
        bytes.extend_from_slice(&d.seq_len.to_ne_bytes());
        bytes.extend_from_slice(&d.page_tokens.to_ne_bytes());
    }
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    upload_raw(gpu, &bytes)
}

fn positions_dev(gpu: &Gpu) -> GpuTensor {
    upload_raw(gpu, &i32_bytes(&POSITIONS))
}

fn row_slot(gpu: &Gpu, slots: [i32; BATCH]) -> GpuTensor {
    upload_raw(gpu, &i32_bytes(&slots))
}

fn out_dev(gpu: &mut Gpu) -> GpuTensor {
    upload_f32(gpu, &vec![0.0f32; BATCH * N_HEADS * HEAD_DIM])
}

/// One `attention_bf16_kv_batched_slots` launch with the full explicit-arg
/// shape the slots engine passes (tree verify out of scope: None, 0, 0).
#[allow(clippy::too_many_arguments)]
fn bf16_attn_slots(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    out: &GpuTensor,
    pos: &GpuTensor,
    descs: Option<&GpuTensor>,
    rows: Option<&GpuTensor>,
) {
    gpu.attention_bf16_kv_batched_slots(
        q,
        k,
        v,
        out,
        pos,
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        SLAB_TOKENS, // max_seq (arena cap)
        MAX_CTX,     // max_ctx_len
        BATCH,
        None, // tree_bias
        0,
        0,
        descs,
        rows,
    )
    .expect("bf16 slots attend");
}

/// fp8 token row: `[Hkv*D E4M3 codes][Hkv f16 scales]`.
fn fp8_row_bytes() -> usize {
    N_KV_HEADS * (HEAD_DIM + 2)
}

/// Poisoned fp8 slab: 0x7F is E4M3FN NaN and 0x7F7F an f16 NaN, so any read
/// of it (codes or scales) shows up in the attention output.
fn fp8_poisoned_slab() -> Vec<u8> {
    vec![0x7Fu8; SLAB_TOKENS * fp8_row_bytes()]
}

/// A real fp8 slab: SLAB_TOKENS random K/V rows written by the legacy
/// (descriptor-less) batched writer — the sequential path's own encoding.
fn fp8_slab(gpu: &mut Gpu, rng: &mut Rng) -> Vec<u8> {
    let src = rand_f32_vec(SLAB_TOKENS * N_KV_HEADS * HEAD_DIM, rng);
    let src = upload_f32(gpu, &src);
    let pos: Vec<i32> = (0..SLAB_TOKENS as i32).collect();
    let pos = upload_raw(gpu, &i32_bytes(&pos));
    let slab = upload_raw(gpu, &vec![0u8; SLAB_TOKENS * fp8_row_bytes()]);
    gpu.kv_cache_write_fp8_e4m3_batched(&slab, &src, &pos, N_KV_HEADS, HEAD_DIM, SLAB_TOKENS)
        .expect("fp8 legacy slab write");
    download_raw(gpu, &slab)
}

/// One `attention_flash_fp8_e4m3_batched_masked_slots` launch (the slots fp8
/// reader) with a partials buffer sized for the current tile count.
#[allow(clippy::too_many_arguments)]
fn fp8_attn_slots(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    out: &GpuTensor,
    pos: &GpuTensor,
    descs: Option<&GpuTensor>,
    rows: Option<&GpuTensor>,
) {
    let max_tiles = MAX_CTX.div_ceil(gpu.attn_tile_size());
    let partials = upload_f32(
        gpu,
        &vec![0.0f32; BATCH * N_HEADS * max_tiles * (2 + HEAD_DIM)],
    );
    gpu.attention_flash_fp8_e4m3_batched_masked_slots(
        q,
        k,
        v,
        out,
        pos,
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        SLAB_TOKENS,
        MAX_CTX,
        BATCH,
        &partials,
        None,
        0,
        0,
        0,
        descs,
        rows,
    )
    .expect("fp8 slots attend");
}

/// Check 4 (exact gfx1201 only): the fp8 slots tier's write and attend honor
/// the slot descriptors bit for bit — the same contract checks 1a-1c and 2
/// prove for bf16. Descriptors use the 32-byte layout with equal K/V bases
/// (the fp8 K and V strides are equal).
fn fp8_slots_parity(gpu: &mut Gpu, q: &GpuTensor, pos: &GpuTensor, rng: &mut Rng) {
    let slab = SLAB_TOKENS * fp8_row_bytes();
    let k_real = fp8_slab(gpu, rng);
    let v_real = fp8_slab(gpu, rng);
    let k_plain = upload_raw(gpu, &k_real);
    let v_plain = upload_raw(gpu, &v_real);
    let rows1 = row_slot(gpu, [1; BATCH]);

    // 4a: null descriptors vs a zero-base descriptor table.
    let out_ref = out_dev(gpu);
    fp8_attn_slots(gpu, q, &k_plain, &v_plain, &out_ref, pos, None, None);
    let descs_zero = slab_descs(gpu, [0; SLOTS]);
    let out_zero = out_dev(gpu);
    fp8_attn_slots(
        gpu,
        q,
        &k_plain,
        &v_plain,
        &out_zero,
        pos,
        Some(&descs_zero),
        Some(&rows1),
    );
    let dr = download_f32(gpu, &out_ref);
    assert!(
        dr.iter().all(|x| x.is_finite()),
        "check 4a: fp8 reference output is not finite"
    );
    assert!(
        dr.iter().any(|x| *x != 0.0),
        "check 4a: fp8 reference output is all zero"
    );
    assert!(
        same_f32_bits(&dr, &download_f32(gpu, &out_zero)),
        "check 4a: fp8 zero-base descriptor launch diverged from the legacy path"
    );
    eprintln!(
        "check 4a fp8 zero-base parity: BIT-EXACT ({} elements)",
        dr.len()
    );

    // 4b: slot-1 base honored over a NaN-poisoned slot-0 slab.
    let k_arena = upload_raw(gpu, &[fp8_poisoned_slab(), k_real.clone()].concat());
    let v_arena = upload_raw(gpu, &[fp8_poisoned_slab(), v_real.clone()].concat());
    let descs_off = slab_descs(gpu, [0, slab as u64]);
    let out_under = out_dev(gpu);
    fp8_attn_slots(
        gpu,
        q,
        &k_arena,
        &v_arena,
        &out_under,
        pos,
        Some(&descs_off),
        Some(&rows1),
    );
    assert!(
        same_f32_bits(&download_f32(gpu, &out_under), &dr),
        "check 4b: fp8 slot-1 base honoring diverged from the plain-cache run"
    );
    eprintln!("check 4b fp8 non-zero-base understudy: BIT-EXACT, poison untouched");

    // 4c: rows alternate between two real slots; each row equals a plain run
    // over its own slot's data.
    let k0 = fp8_slab(gpu, rng);
    let v0 = fp8_slab(gpu, rng);
    let k_mix = upload_raw(gpu, &[k0.clone(), k_real.clone()].concat());
    let v_mix = upload_raw(gpu, &[v0.clone(), v_real.clone()].concat());
    let rows_alt = row_slot(gpu, [0, 1, 0, 1]);
    let out_mix = out_dev(gpu);
    fp8_attn_slots(
        gpu,
        q,
        &k_mix,
        &v_mix,
        &out_mix,
        pos,
        Some(&descs_off),
        Some(&rows_alt),
    );
    let k_slot0 = upload_raw(gpu, &k0);
    let v_slot0 = upload_raw(gpu, &v0);
    let out_ref0 = out_dev(gpu);
    fp8_attn_slots(gpu, q, &k_slot0, &v_slot0, &out_ref0, pos, None, None);
    let (d_mix, d0) = (download_f32(gpu, &out_mix), download_f32(gpu, &out_ref0));
    let stride = N_HEADS * HEAD_DIM;
    for row in 0..BATCH {
        let want = if row % 2 == 0 { &d0 } else { &dr };
        assert!(
            same_f32_bits(
                &d_mix[row * stride..(row + 1) * stride],
                &want[row * stride..(row + 1) * stride]
            ),
            "check 4c: fp8 row {row} (slot {}) diverged from its plain-cache reference",
            row % 2
        );
    }
    eprintln!("check 4c fp8 two-slot mix: BIT-EXACT per row");

    // 4d: the descriptor write lands the legacy write's bytes at slot 1's
    // base and leaves slot 0's poison untouched.
    let src = rand_f32_vec(BATCH * N_KV_HEADS * HEAD_DIM, rng);
    let src = upload_f32(gpu, &src);
    let k_ref = upload_raw(gpu, &vec![0u8; slab]);
    gpu.kv_cache_write_fp8_e4m3_batched(&k_ref, &src, pos, N_KV_HEADS, HEAD_DIM, BATCH)
        .expect("fp8 plain write");
    let k_cand = upload_raw(gpu, &[fp8_poisoned_slab(), vec![0u8; slab]].concat());
    gpu.kv_cache_write_fp8_e4m3_batched_slots(
        &k_cand,
        &src,
        pos,
        N_KV_HEADS,
        HEAD_DIM,
        BATCH,
        Some(&descs_off),
        Some(&rows1),
    )
    .expect("fp8 slots write");
    let (ref_bytes, cand_bytes) = (download_raw(gpu, &k_ref), download_raw(gpu, &k_cand));
    assert!(
        ref_bytes.iter().any(|b| *b != 0),
        "check 4d: fp8 legacy write wrote nothing"
    );
    assert!(
        cand_bytes[slab..] == ref_bytes[..],
        "check 4d: fp8 descriptor write bytes at the slot base differ from the legacy write"
    );
    assert!(
        cand_bytes[..slab] == fp8_poisoned_slab()[..],
        "check 4d: fp8 slot-0 poison slab was written through"
    );
    eprintln!("check 4d fp8 slots write parity: BIT-EXACT, slot 0 untouched");
}

const F16_SLOT_MAX_ROWS: usize = 64;
const F16_SLOT_MAX_CTX: usize = SLAB_TOKENS;
const F16_SLOT_WINDOW: i32 = 64;
const F16_SLOT_HEADS: usize = 16;
const F16_SLOT_TOL: f32 = 1.0e-4;
const F16_VALUES: [u16; 9] = [
    0xB800, 0xB400, 0xB000, 0xAC00, 0x0000, 0x2C00, 0x3000, 0x3400, 0x3800,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F16Layout {
    Ar,
    Mixed,
    MultiRow,
}

fn f16_row_plan(layout: F16Layout, ctx: usize) -> (Vec<i32>, Vec<i32>) {
    let rows = F16_SLOT_MAX_ROWS;
    let positions = (0..rows)
        .map(|row| match layout {
            F16Layout::Ar => ctx - 1,
            F16Layout::Mixed if row % 2 == 0 => ctx - 1,
            F16Layout::Mixed => ctx - rows / 2 + row / 2,
            F16Layout::MultiRow => ctx - rows + row,
        } as i32)
        .collect();
    let row_slots = (0..rows)
        .map(|row| match layout {
            F16Layout::Ar => row,
            F16Layout::Mixed if row % 2 == 0 => row / 2,
            F16Layout::Mixed => rows / 2,
            F16Layout::MultiRow => 0,
        } as i32)
        .collect();
    (positions, row_slots)
}

fn f16_kv_arena(gpu: &Gpu, slot_bytes: usize, rng: &mut Rng) -> GpuTensor {
    let mut bytes = Vec::with_capacity(F16_SLOT_MAX_ROWS * slot_bytes);
    for _ in 0..F16_SLOT_MAX_ROWS * slot_bytes / 2 {
        let value = F16_VALUES[rng.next_u32() as usize % F16_VALUES.len()];
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_raw(gpu, &bytes)
}

/// Compare the F16 slot tile with one-sequence decode kernels.
///
/// This is kernel-only coverage. No F16 dispatch tier is claimed.
fn f16_slots_vs_single(gpu: &mut Gpu) {
    for (head_dim, n_kv_heads) in [(256usize, 8usize), (512, 2)] {
        let q_dim = F16_SLOT_HEADS * head_dim;
        let bytes_per_pos = n_kv_heads * head_dim * 2;
        let slot_bytes = F16_SLOT_MAX_CTX * bytes_per_pos;
        let tile_batched = gpu.attn_tile_size();
        let tile_single = rdna_compute::attention::q8_flash_tile_size(
            &gpu.arch,
            F16_SLOT_HEADS,
            n_kv_heads,
            head_dim,
            F16_SLOT_MAX_CTX,
        );
        let max_tiles_batched = F16_SLOT_MAX_CTX.div_ceil(tile_batched);
        let max_tiles_single = F16_SLOT_MAX_CTX.div_ceil(tile_single);

        let mut rng = Rng(941);
        let q = upload_f32(gpu, &rand_f32_vec(F16_SLOT_MAX_ROWS * q_dim, &mut rng));
        let k = f16_kv_arena(gpu, slot_bytes, &mut rng);
        let v = f16_kv_arena(gpu, slot_bytes, &mut rng);
        let descs =
            slab_descs::<F16_SLOT_MAX_ROWS>(gpu, std::array::from_fn(|s| (s * slot_bytes) as u64));
        let out_slots = gpu
            .zeros(&[F16_SLOT_MAX_ROWS * q_dim], rdna_compute::DType::F32)
            .expect("F16 slots output");
        let out_single = gpu
            .zeros(&[F16_SLOT_MAX_ROWS * q_dim], rdna_compute::DType::F32)
            .expect("F16 single output");
        let partials_slots = gpu
            .zeros(
                &[F16_SLOT_MAX_ROWS * F16_SLOT_HEADS * max_tiles_batched * (2 + head_dim)],
                rdna_compute::DType::F32,
            )
            .expect("F16 slots partials");
        let partials_single = gpu
            .zeros(
                &[F16_SLOT_HEADS * max_tiles_single * (2 + head_dim)],
                rdna_compute::DType::F32,
            )
            .expect("F16 single partials");

        for layout in [F16Layout::Ar, F16Layout::Mixed, F16Layout::MultiRow] {
            let (positions_host, row_slots_host) = f16_row_plan(layout, F16_SLOT_MAX_CTX);
            let positions = upload_raw(gpu, &i32_bytes(&positions_host));
            let row_slots = upload_raw(gpu, &i32_bytes(&row_slots_host));

            for window in [F16_SLOT_WINDOW, 0] {
                let mode = if window == 0 { "full" } else { "window" };
                // Each single-sequence reference is independent of batch size.
                for row in 0..F16_SLOT_MAX_ROWS {
                    let slot = row_slots_host[row] as usize;
                    let position = positions_host[row];
                    let q_row = q.sub_offset(row * q_dim, q_dim);
                    let k_row = k.sub_offset(slot * slot_bytes, slot_bytes);
                    let v_row = v.sub_offset(slot * slot_bytes, slot_bytes);
                    let out_row = out_single.sub_offset(row * q_dim, q_dim);
                    let pos_row = positions.sub_offset(row * 4, 4);
                    gpu.attention_flash_f16_windowed(
                        &q_row,
                        &k_row,
                        &v_row,
                        &out_row,
                        &pos_row.buf,
                        position as usize + 1,
                        F16_SLOT_HEADS,
                        n_kv_heads,
                        head_dim,
                        F16_SLOT_MAX_CTX,
                        &partials_single,
                        window,
                    )
                    .expect("F16 one-sequence attention");
                }
                let want = download_f32(gpu, &out_single);

                for rows in 1..=F16_SLOT_MAX_ROWS {
                    let used = rows * q_dim;
                    // A skipped row must not inherit the previous prefix's output.
                    gpu.hip
                        .memset(&out_slots.buf, 0xff, used * 4)
                        .expect("poison F16 output");
                    gpu.attention_flash_f16_batched_masked_windowed_slots(
                        &q,
                        &k,
                        &v,
                        &out_slots,
                        &positions,
                        F16_SLOT_HEADS,
                        n_kv_heads,
                        head_dim,
                        F16_SLOT_MAX_CTX,
                        F16_SLOT_MAX_CTX,
                        rows,
                        &partials_slots,
                        None,
                        0,
                        0,
                        window,
                        Some(&descs),
                        Some(&row_slots),
                    )
                    .expect("F16 slots attention");

                    let got = download_f32(gpu, &out_slots.sub_offset(0, used));
                    let mut max_abs = 0.0f32;
                    for (i, (&a, &b)) in got.iter().zip(&want[..used]).enumerate() {
                        assert!(
                            a.is_finite() && b.is_finite(),
                            "F16 {mode} {layout:?} hd={head_dim} rows={rows} output {i} is not finite"
                        );
                        max_abs = max_abs.max((a - b).abs());
                    }
                    println!(
                        "F16 slots vs single hd={head_dim} mode={mode} layout={layout:?} rows={rows} max_abs={max_abs:.6e}"
                    );
                    assert!(
                        max_abs <= F16_SLOT_TOL,
                        "F16 {mode} {layout:?} hd={head_dim} rows={rows} max abs {max_abs:.6e} exceeds {F16_SLOT_TOL:.1e}"
                    );
                }
            }
            for tensor in [positions, row_slots] {
                gpu.free_tensor(tensor).expect("free F16 row metadata");
            }
        }

        for tensor in [
            q,
            k,
            v,
            descs,
            out_slots,
            out_single,
            partials_slots,
            partials_single,
        ] {
            gpu.free_tensor(tensor)
                .expect("free F16 slot comparison buffer");
        }
    }
}

fn main() {
    let mut gpu = Gpu::init().expect("gpu init");
    eprintln!("arch: {}", gpu.arch);
    let mut rng = Rng(0x5eed_1234);

    let pos = positions_dev(&gpu);
    let q_data = rand_f32_vec(BATCH * N_HEADS * HEAD_DIM, &mut rng);
    let q = upload_f32(&mut gpu, &q_data);

    // ── Check 1a: zero-base descriptor parity ────────────────────────────
    // Real K/V in a single plain cache; the reference runs the legacy path
    // (null descriptors), the candidate passes a zero-base descriptor table.
    let k_real = bf16_slab(&mut rng);
    let v_real = bf16_slab(&mut rng);
    let k_plain = upload_raw(&gpu, &k_real);
    let v_plain = upload_raw(&gpu, &v_real);
    let out_ref = out_dev(&mut gpu);
    bf16_attn_slots(&mut gpu, &q, &k_plain, &v_plain, &out_ref, &pos, None, None);
    let descs_zero = slab_descs(&gpu, [0; SLOTS]);
    let rows1 = row_slot(&gpu, [1; BATCH]);
    let out_zero = out_dev(&mut gpu);
    bf16_attn_slots(
        &mut gpu,
        &q,
        &k_plain,
        &v_plain,
        &out_zero,
        &pos,
        Some(&descs_zero),
        Some(&rows1),
    );
    let (dr, dz) = (download_f32(&gpu, &out_ref), download_f32(&gpu, &out_zero));
    assert!(
        same_f32_bits(&dr, &dz),
        "check 1a: zero-base descriptor launch diverged from the legacy path"
    );
    eprintln!(
        "check 1a zero-base parity: BIT-EXACT ({} elements)",
        dr.len()
    );

    // ── Check 1b: non-zero-base understudy ───────────────────────────────
    // Arena = [NaN-poisoned slot-0 slabs][real data at slab_bytes]; every
    // row reads slot 1. A base-ignoring kernel swallows poison → mismatch.
    let k_arena_bytes = [poisoned_slab(), k_real.clone()].concat();
    let v_arena_bytes = [poisoned_slab(), v_real.clone()].concat();
    let k_arena = upload_raw(&gpu, &k_arena_bytes);
    let v_arena = upload_raw(&gpu, &v_arena_bytes);
    let descs_off = slab_descs(&gpu, [0, SLAB_TOKENS as u64 * row_bytes() as u64]);
    let out_under = out_dev(&mut gpu);
    bf16_attn_slots(
        &mut gpu,
        &q,
        &k_arena,
        &v_arena,
        &out_under,
        &pos,
        Some(&descs_off),
        Some(&rows1),
    );
    let du = download_f32(&gpu, &out_under);
    assert!(
        same_f32_bits(&du, &dr),
        "check 1b: slot-1 base honoring diverged from the plain-cache run"
    );
    eprintln!("check 1b non-zero-base understudy: BIT-EXACT, poison untouched");

    // ── Check 1c: two-slot mix ───────────────────────────────────────────
    // Slot 0 and slot 1 hold DIFFERENT real data; rows alternate. Each row's
    // output must equal a plain-cache run over ITS slot's data.
    let k0 = bf16_slab(&mut rng);
    let v0 = bf16_slab(&mut rng);
    let k_mix = [k0.clone(), k_real.clone()].concat();
    let v_mix = [v0.clone(), v_real.clone()].concat();
    let k_mix_dev = upload_raw(&gpu, &k_mix);
    let v_mix_dev = upload_raw(&gpu, &v_mix);
    let descs_mix = slab_descs(&gpu, [0, SLAB_TOKENS as u64 * row_bytes() as u64]);
    let rows_alt = row_slot(&gpu, [0, 1, 0, 1]);
    let out_mix = out_dev(&mut gpu);
    bf16_attn_slots(
        &mut gpu,
        &q,
        &k_mix_dev,
        &v_mix_dev,
        &out_mix,
        &pos,
        Some(&descs_mix),
        Some(&rows_alt),
    );
    // Per-row references: plain-cache runs over each slot's data alone.
    let k_slot0 = upload_raw(&gpu, &k0);
    let v_slot0 = upload_raw(&gpu, &v0);
    let out_ref0 = out_dev(&mut gpu);
    bf16_attn_slots(
        &mut gpu, &q, &k_slot0, &v_slot0, &out_ref0, &pos, None, None,
    );
    let out_ref1 = out_dev(&mut gpu);
    bf16_attn_slots(
        &mut gpu, &q, &k_plain, &v_plain, &out_ref1, &pos, None, None,
    );
    let d_mix = download_f32(&gpu, &out_mix);
    let d0 = download_f32(&gpu, &out_ref0);
    let d1 = download_f32(&gpu, &out_ref1);
    let stride = N_HEADS * HEAD_DIM;
    for (row, want0) in [true, false, true, false].iter().enumerate() {
        let want = if *want0 { &d0 } else { &d1 };
        let got = &d_mix[row * stride..(row + 1) * stride];
        let refv = &want[row * stride..(row + 1) * stride];
        assert!(
            same_f32_bits(got, refv),
            "check 1c: row {row} (slot {}) diverged from its plain-cache reference",
            if *want0 { 0 } else { 1 }
        );
    }
    eprintln!("check 1c two-slot mix: BIT-EXACT per row");

    // ── Check 2: bf16 slots WRITE parity ─────────────────────────────────
    // The descriptor write into slot 1's slab must land the same bytes as
    // the plain write into a zeroed slab, leaving slot 0's poison intact.
    let src_data: Vec<f32> = (0..BATCH * N_KV_HEADS * HEAD_DIM)
        .map(|_| rng.f32_unit() * 2.0 - 1.0)
        .collect();
    let src = upload_f32(&mut gpu, &src_data);
    let ref_slab = vec![0u8; SLAB_TOKENS * row_bytes()];
    let k_ref = upload_raw(&gpu, &ref_slab);
    gpu.kv_cache_write_bf16_batched(&k_ref, &src, &pos, N_KV_HEADS, HEAD_DIM, BATCH, None, None)
        .expect("bf16 plain write");
    let cand_arena = [poisoned_slab(), vec![0u8; SLAB_TOKENS * row_bytes()]].concat();
    let k_cand = upload_raw(&gpu, &cand_arena);
    gpu.kv_cache_write_bf16_batched(
        &k_cand,
        &src,
        &pos,
        N_KV_HEADS,
        HEAD_DIM,
        BATCH,
        Some(&descs_off),
        Some(&rows1),
    )
    .expect("bf16 slots write");
    let ref_bytes = download_raw(&gpu, &k_ref);
    let cand_bytes = download_raw(&gpu, &k_cand);
    let slab = SLAB_TOKENS * row_bytes();
    assert!(
        cand_bytes[slab..] == ref_bytes[..],
        "check 2: descriptor write bytes at the slot base differ from the legacy write"
    );
    let cand0 = &cand_bytes[..slab];
    let poison = poisoned_slab();
    assert!(
        cand0 == &poison[..],
        "check 2: slot-0 poison slab was written through"
    );
    eprintln!("check 2 bf16 slots write parity: BIT-EXACT, slot 0 untouched");

    // ── Check 3: fp8 fail-closed off gfx1201 ─────────────────────────────
    // The fp8 kernel TU carries `#error "… requires --offload-arch=gfx1201"`,
    // so off gfx1201 the JIT compile must refuse before any launch. On a
    // gfx1201 host the arch refusal cannot be proven; check 4 runs the fp8
    // slots write/attend parity there instead, and the head_dim gate is
    // proven there: the fp8 writer pins a fixed 32 lanes x 8 dims per head
    // and the reader decodes that pinned geometry, so any head_dim but 256
    // must be refused before the launch.
    //
    // head_dim gate for the non-slot fp8 entry points (arch-independent):
    // the fp8 KV writers (`kv_cache_write_fp8_e4m3`, the `Fp8E4M3` arm of
    // `kv_cache_write_batched_vmm`, `kv_cache_write_fp8_e4m3_lanes`) pin a
    // fixed 32 lanes x 8 dims per head, so no fp8 cache at another head_dim
    // can be written correctly. The tile readers
    // (`attention_flash_fp8_e4m3_tile_batched`, `attention_flash_fp8_e4m3_tile`)
    // are head_dim-general (the single reader loops (head_dim + 127) / 128
    // half-passes, the batched reader reads head_dim / 32 codes per lane),
    // but at another head_dim they would decode codes no pinned-geometry
    // writer wrote. All five must therefore refuse any head_dim but 256
    // with the named error before bind_thread/any launch — on ANY arch, not
    // just the gfx1201 admission host (proof host for HIPF-1613: gfx1151).
    // The buffers are the hd256 ones; the refusal fires before any buffer is
    // read, so the mismatched head_dim argument is what proves the gate.
    for hd in [128usize, 512] {
        let err = gpu
            .kv_cache_write_fp8_e4m3(&q, &q, &pos.buf, N_KV_HEADS, hd)
            .err()
            .expect("check 3: fp8 single write must refuse head_dim != 256");
        assert!(
            err.message.contains("head_dim must be 256"),
            "check 3: fp8 single write refused hd={hd} with the wrong error: {err}"
        );
        eprintln!("check 3 fp8 single write refused hd={hd}: {err}");
        let fp8_out = out_dev(&mut gpu);
        let fp8_partials = out_dev(&mut gpu);
        let err = gpu
            .attention_flash_fp8_e4m3_tile_batched(
                &q,
                &q,
                &q,
                &fp8_out,
                &pos,
                N_HEADS,
                N_KV_HEADS,
                hd,
                SLAB_TOKENS,
                MAX_CTX,
                BATCH,
                &fp8_partials,
                None,
                0,
                0,
                None,
            )
            .err()
            .expect("check 3: fp8 batched attend must refuse head_dim != 256");
        assert!(
            err.message.contains("head_dim must be 256"),
            "check 3: fp8 batched attend refused hd={hd} with the wrong error: {err}"
        );
        eprintln!("check 3 fp8 batched attend refused hd={hd}: {err}");
        let err = gpu
            .attention_flash_fp8_e4m3_tile(
                &q,
                &q,
                &q,
                &fp8_out,
                &pos.buf,
                1,
                N_HEADS,
                N_KV_HEADS,
                hd,
                SLAB_TOKENS,
                &fp8_partials,
                None,
                None,
            )
            .err()
            .expect("check 3: fp8 single attend must refuse head_dim != 256");
        assert!(
            err.message.contains("head_dim must be 256"),
            "check 3: fp8 single attend refused hd={hd} with the wrong error: {err}"
        );
        eprintln!("check 3 fp8 single attend refused hd={hd}: {err}");
        // HIPF-1613 S1: the two remaining pinned-geometry fp8 writers. The
        // VMM call passes the Fp8E4M3 arm (the Q8 arm is head_dim-general
        // and stays ungated); the descriptor tensors are dummies — the
        // refusal fires before any buffer is read.
        let err = gpu
            .kv_cache_write_batched_vmm(
                VmmKvFormat::Fp8E4M3,
                VmmKvSide::K,
                &q,
                &pos,
                N_KV_HEADS,
                hd,
                BATCH,
                &fp8_out,
                &fp8_partials,
            )
            .err()
            .expect("check 3: fp8 VMM write must refuse head_dim != 256");
        assert!(
            err.message.contains("head_dim must be 256"),
            "check 3: fp8 VMM write refused hd={hd} with the wrong error: {err}"
        );
        eprintln!("check 3 fp8 VMM write refused hd={hd}: {err}");
        let lane = LaneFaWrite {
            cache: &q,
            src: &q,
            positions: &pos,
            rows: 1,
        };
        let err = gpu
            .kv_cache_write_fp8_e4m3_lanes(&[lane], N_KV_HEADS, hd)
            .err()
            .expect("check 3: fp8 lanes write must refuse head_dim != 256");
        assert!(
            err.message.contains("head_dim must be 256"),
            "check 3: fp8 lanes write refused hd={hd} with the wrong error: {err}"
        );
        eprintln!("check 3 fp8 lanes write refused hd={hd}: {err}");
        gpu.free_tensor(fp8_out).expect("free fp8 out");
        gpu.free_tensor(fp8_partials).expect("free fp8 partials");
    }
    if gpu.arch == "gfx1201" {
        eprintln!("check 3 fp8 fail-closed: skipped on gfx1201 (admission host)");
        fp8_slots_parity(&mut gpu, &q, &pos, &mut rng);
        // head_dim gate on the admission host. The buffers are the hd256
        // ones; the refusal fires before any buffer is read, so the
        // mismatched head_dim argument is what proves the gate.
        for hd in [128usize, 512] {
            let err = gpu
                .kv_cache_write_fp8_e4m3_batched_slots(
                    &q, &q, &pos, N_KV_HEADS, hd, BATCH, None, None,
                )
                .err()
                .expect("check 3: fp8 slots write must refuse head_dim != 256 on gfx1201");
            eprintln!("check 3 fp8 slots write refused hd={hd}: {err}");
            let fp8_out = out_dev(&mut gpu);
            let fp8_partials = out_dev(&mut gpu);
            let err = gpu
                .attention_flash_fp8_e4m3_batched_masked_slots(
                    &q,
                    &q,
                    &q,
                    &fp8_out,
                    &pos,
                    N_HEADS,
                    N_KV_HEADS,
                    hd,
                    SLAB_TOKENS,
                    MAX_CTX,
                    BATCH,
                    &fp8_partials,
                    None,
                    0,
                    0,
                    0,
                    None,
                    None,
                )
                .err()
                .expect("check 3: fp8 slots attend must refuse head_dim != 256 on gfx1201");
            eprintln!("check 3 fp8 slots attend refused hd={hd}: {err}");
            gpu.free_tensor(fp8_out).expect("free fp8 out");
            gpu.free_tensor(fp8_partials).expect("free fp8 partials");
        }
    } else {
        let fp8_cache = upload_raw(&gpu, &vec![0u8; SLAB_TOKENS * row_bytes()]);
        let err = gpu
            .kv_cache_write_fp8_e4m3_batched_slots(
                &fp8_cache,
                &src,
                &pos,
                N_KV_HEADS,
                HEAD_DIM,
                BATCH,
                Some(&descs_off),
                Some(&rows1),
            )
            .err()
            .expect("check 3: fp8 slots write must fail closed off gfx1201");
        eprintln!("check 3 fp8 slots write refused: {err}");
        let fp8_out = out_dev(&mut gpu);
        let fp8_partials = out_dev(&mut gpu);
        let err = gpu
            .attention_flash_fp8_e4m3_batched_masked_slots(
                &q,
                &fp8_cache,
                &fp8_cache,
                &fp8_out,
                &pos,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                SLAB_TOKENS,
                MAX_CTX,
                BATCH,
                &fp8_partials,
                None,
                0,
                0,
                0,
                Some(&descs_off),
                Some(&rows1),
            )
            .err()
            .expect("check 3: fp8 slots attend must fail closed off gfx1201");
        eprintln!("check 3 fp8 slots attend refused: {err}");
    }

    f16_slots_vs_single(&mut gpu);

    eprintln!("ALL CHECKS PASSED on {}", gpu.arch);
}
