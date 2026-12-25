// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Bitwise oracle for the HIPF-1793 row-exact Q8 slot attention pair
// (`attention_flash_q8_0_tile_rows_exact` + `attention_flash_q8_0_reduce_rows_exact`
// + `kv_cache_write_q8_0_ring_slots`) against the singleton decode route
// (`kv_cache_write_q8_0_ring` / `kv_cache_write_q8_0` +
// `attention_flash_q8_0_windowed`) on matched inputs, at the North-Mini-Code
// shape (n_heads 32, n_kv_heads 4, head_dim 128, GQA group 8).
//
// No tolerance anywhere: every comparison is byte equality.
//
// Arms per case:
//   A singleton: each row writes and attends its own slot slab viewed as a
//      standalone cache of capacity `cap` (the singleton decode contract:
//      ring write at pos % cap for window > 0, direct write for window <= 0;
//      windowed tile + reduce at the row's own position).
//   B rows-exact: one slotted launch set over an arena of slot slabs
//      (`kv_cache_write_q8_0_ring_slots` +
//      `attention_flash_q8_0_rows_exact_slots`).
//   C current shared (informational, pre-wrap cases only): the batched
//      slotted pair (`kv_cache_write_q8_0_batched_slots` +
//      `attention_flash_q8_0_batched_masked_slots`). Reported, not gated:
//      this arm documents the gap HIPF-1793 closes.
//
// Checks per case:
//   1. attention outputs: B row r == A row r, byte for byte.
//   2. committed KV: B arena slab s == A slot cache s, byte for byte.
//   3. causality: re-run B with every physical row outside all rows'
//      causal windows poisoned (0xFF); outputs must be unchanged.
//   4. slot isolation (multi-slot cases): re-run B with one slot's content
//      replaced; rows of the other slots must be unchanged, the replaced
//      slot's rows must change.
//
// Modes:
//   verify           run the whole matrix (default).
//   bench            cost table: median wall time per pass of arms A, B
//                    (and C where expressible), interleaved reps.
//
// Exit 0 = every gated check passed. Exit 1 on any mismatch.
// Run: cargo run --release -p rdna-compute --example q8_slot_rows_exact_oracle -- verify

use rdna_compute::attention::q8_flash_tile_size;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const NH: usize = 32;
const NKV: usize = 4;
const HD: usize = 128;
const STRIDE: usize = 2 + HD;
const KV_DIM: usize = NKV * HD;
const Q_DIM: usize = NH * HD;

/// North-Mini-Code sliding window; also the slot capacity of the sliding
/// cases (a window-sized ring, the singleton sliding contract).
const SWA: i32 = 4096;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

// Round-to-nearest-even f32 -> f16 bits (copied from a3b_gqa8_oracle.rs).
fn half_from_f32(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && (half & 1) == 1) {
            half + 1
        } else {
            half
        };
        return sign | r as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half + 1
    } else {
        half
    };
    sign | r as u16
}

/// One Q8_0 position row of random content: per kv head, per 32-block, an
/// f16 scale in [0.01, 0.08] then 32 random codes.
fn random_q8_rows(rng: &mut Rng, rows: usize, per_pos: usize) -> Vec<u8> {
    let blocks_per_row = per_pos / 34;
    let mut v = vec![0u8; rows * per_pos];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = r * per_pos + b * 34;
            let scale = half_from_f32(0.01 + 0.07 * rng.unit());
            v[off] = (scale & 0xff) as u8;
            v[off + 1] = (scale >> 8) as u8;
            for i in 0..32 {
                v[off + 2 + i] = rng.next() as u8;
            }
        }
    }
    v
}

fn random_f32(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * scale).collect()
}

/// 32-byte paged-format slot descriptor (kv_slot_desc_paged.h), legacy
/// contiguous mode: block_table null, page_tokens 0.
fn desc_bytes(k_base: u64, v_base: u64, seq_len: i32) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[0..8].copy_from_slice(&0u64.to_le_bytes());
    b[8..16].copy_from_slice(&k_base.to_le_bytes());
    b[16..24].copy_from_slice(&v_base.to_le_bytes());
    b[24..28].copy_from_slice(&seq_len.to_le_bytes());
    b[28..32].copy_from_slice(&0i32.to_le_bytes());
    b
}

fn bytes_of(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    let mut v = vec![0u8; t.buf.size()];
    gpu.hip.memcpy_dtoh(&mut v, &t.buf).expect("dtoh");
    v
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or(if a.len() != b.len() {
            Some(a.len().min(b.len()))
        } else {
            None
        })
}

#[derive(Clone, Copy)]
struct Row {
    pos: i32,
    slot: usize,
}

struct Case {
    name: &'static str,
    window: i32,
    cap: usize,
    rows: Vec<Row>,
    n_slots: usize,
    /// Partials buffer capacity in rows; None = one buffer for all rows.
    /// Smaller values exercise the launcher's row chunking (batch_offset).
    partial_rows: Option<usize>,
}

impl Case {
    fn partial_rows(&self) -> usize {
        self.partial_rows.unwrap_or(self.rows.len())
    }
    fn per_pos(&self) -> usize {
        NKV * (HD / 32) * 34
    }
    fn max_pos(&self) -> i32 {
        self.rows.iter().map(|r| r.pos).max().unwrap()
    }
    /// Physical rows of slot `s` that no row of that slot may read.
    fn unread_rows(&self, s: usize) -> Vec<usize> {
        let mut readable = vec![false; self.cap];
        for r in self.rows.iter().filter(|r| r.slot == s) {
            let logical = r.pos as i64 + 1;
            let seq_len = if self.window > 0 {
                logical.min(self.cap as i64)
            } else {
                logical
            };
            let win_lo = if self.window > 0 {
                (seq_len - self.window as i64).max(0)
            } else {
                0
            };
            let mut t = win_lo;
            while t < seq_len {
                let phys = if self.window > 0 {
                    (t % self.cap as i64) as usize
                } else {
                    t as usize
                };
                if phys < self.cap {
                    readable[phys] = true;
                }
                t += 1;
            }
        }
        (0..self.cap).filter(|&i| !readable[i]).collect()
    }
}

fn cases() -> Vec<Case> {
    let r = |pos: i32, slot: usize| Row { pos, slot };
    vec![
        Case {
            name: "full-n2",
            window: 0,
            cap: 8192,
            rows: vec![r(100, 0), r(250, 1)],
            n_slots: 2,
            partial_rows: None,
        },
        Case {
            name: "full-n4",
            window: 0,
            cap: 8192,
            rows: vec![r(100, 0), r(250, 1), r(4000, 2), r(8191, 3)],
            n_slots: 4,
            partial_rows: None,
        },
        Case {
            name: "full-tile-boundary",
            window: 0,
            cap: 8192,
            rows: vec![r(4095, 0), r(4096, 1), r(4097, 2)],
            n_slots: 3,
            partial_rows: None,
        },
        Case {
            name: "full-verify-repeated-slots",
            window: 0,
            cap: 8192,
            rows: vec![r(300, 0), r(301, 0), r(500, 1), r(501, 1)],
            n_slots: 2,
            partial_rows: None,
        },
        Case {
            name: "swa-pre-boundary",
            window: SWA,
            cap: SWA as usize,
            rows: vec![r(100, 0), r(4095, 1)],
            n_slots: 2,
            partial_rows: None,
        },
        Case {
            name: "swa-at-boundary",
            window: SWA,
            cap: SWA as usize,
            rows: vec![r(4095, 0), r(4096, 1), r(4097, 2)],
            n_slots: 3,
            partial_rows: None,
        },
        Case {
            name: "swa-ring-wrap",
            window: SWA,
            cap: SWA as usize,
            rows: vec![r(5000, 0), r(8191, 1), r(8192, 2), r(12325, 3)],
            n_slots: 4,
            partial_rows: None,
        },
        Case {
            name: "swa-verify-repeated-slots",
            window: SWA,
            cap: SWA as usize,
            // Pre-wrap positions: a verify block that wraps past the ring
            // capacity clobbers its own earlier rows in BOTH routes (a
            // pre-existing engine-level hazard, not this PR's); the dispatch
            // contract for HIPF-1283 keeps verify blocks inside one ring span.
            rows: vec![r(2000, 0), r(2001, 0), r(3000, 1), r(3001, 1)],
            n_slots: 2,
            partial_rows: None,
        },
        Case {
            name: "full-n4-chunked",
            window: 0,
            cap: 8192,
            rows: vec![r(100, 0), r(250, 1), r(4000, 2), r(8191, 3)],
            n_slots: 4,
            partial_rows: Some(2),
        },
        Case {
            name: "swa-ring-wrap-chunked",
            window: SWA,
            cap: SWA as usize,
            rows: vec![r(5000, 0), r(8191, 1), r(8192, 2), r(12325, 3)],
            n_slots: 4,
            partial_rows: Some(1),
        },
    ]
}

struct ArmAB {
    out_a: Vec<Vec<u8>>,
    out_b: Vec<u8>,
    kv_a: Vec<Vec<u8>>,
    kv_b: Vec<u8>,
    /// Per-row byte ranges inside out_b / the arenas.
    out_row_bytes: usize,
    slab_bytes: usize,
}

/// Arm A alone: the singleton decode route per row over standalone slot
/// caches (ring write + windowed tile/reduce for window > 0, plain write +
/// windowed tile/reduce at window 0). Returns per-row outputs and the
/// committed per-slot K/V cache bytes.
#[allow(clippy::too_many_arguments)]
fn run_arm_a_only(
    gpu: &mut Gpu,
    c: &Case,
    q_host: &[f32],
    kv_write_host: &[f32],
    slot_content_k: &[Vec<u8>],
    slot_content_v: &[Vec<u8>],
    tile: usize,
    poison_slot: Option<usize>,
    poison_byte: u8,
    poison_unread_only: bool,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let rows = c.rows.len();
    let per_pos = c.per_pos();
    let max_tiles = c.cap.div_ceil(tile);
    let mut out_a: Vec<Vec<u8>> = Vec::new();
    let mut kv_a: Vec<Vec<u8>> = Vec::new();
    let mut kc_a = Vec::new();
    let mut vc_a = Vec::new();
    for s in 0..c.n_slots {
        let mut content_k = slot_content_k[s].clone();
        let mut content_v = slot_content_v[s].clone();
        if let Some(ps) = poison_slot {
            if ps == s {
                if poison_unread_only {
                    for &i in &c.unread_rows(s) {
                        for b in 0..per_pos {
                            content_k[i * per_pos + b] = poison_byte;
                            content_v[i * per_pos + b] = poison_byte;
                        }
                    }
                } else {
                    for b in content_k.iter_mut() {
                        *b = poison_byte;
                    }
                    for b in content_v.iter_mut() {
                        *b = poison_byte;
                    }
                }
            }
        }
        kc_a.push(
            gpu.upload_raw(&content_k, &[content_k.len()])
                .expect("k cache a"),
        );
        vc_a.push(
            gpu.upload_raw(&content_v, &[content_v.len()])
                .expect("v cache a"),
        );
    }
    // Phase 1: writes (all rows first, as the engine's verify block does).
    for (i, r) in c.rows.iter().enumerate() {
        let pos_buf = gpu.hip.malloc(4).expect("pos buf");
        gpu.hip
            .memcpy_htod(&pos_buf, &r.pos.to_ne_bytes())
            .expect("htod pos");
        let k_row = gpu
            .upload_f32(&kv_write_host[i * KV_DIM..(i + 1) * KV_DIM], &[KV_DIM])
            .expect("k row");
        let v_row = gpu
            .upload_f32(
                &kv_write_host[rows * KV_DIM + i * KV_DIM..rows * KV_DIM + (i + 1) * KV_DIM],
                &[KV_DIM],
            )
            .expect("v row");
        if c.window > 0 {
            gpu.kv_cache_write_q8_0_ring(&kc_a[r.slot], &k_row, &pos_buf, NKV, HD, c.cap)
                .expect("ring k write a");
            gpu.kv_cache_write_q8_0_ring(&vc_a[r.slot], &v_row, &pos_buf, NKV, HD, c.cap)
                .expect("ring v write a");
        } else {
            gpu.kv_cache_write_q8_0(&kc_a[r.slot], &k_row, &pos_buf, NKV, HD)
                .expect("k write a");
            gpu.kv_cache_write_q8_0(&vc_a[r.slot], &v_row, &pos_buf, NKV, HD)
                .expect("v write a");
        }
    }
    // Phase 2: attends.
    for (i, r) in c.rows.iter().enumerate() {
        let pos_buf = gpu.hip.malloc(4).expect("pos buf");
        gpu.hip
            .memcpy_htod(&pos_buf, &r.pos.to_ne_bytes())
            .expect("htod pos");
        let q = gpu
            .upload_f32(&q_host[i * Q_DIM..(i + 1) * Q_DIM], &[Q_DIM])
            .expect("q a");
        let out = gpu.alloc_tensor(&[Q_DIM], DType::F32).expect("out a");
        let part = gpu
            .alloc_tensor(&[NH * max_tiles * STRIDE], DType::F32)
            .expect("partials a");
        gpu.attention_flash_q8_0_windowed(
            &q,
            &kc_a[r.slot],
            &vc_a[r.slot],
            &out,
            &pos_buf,
            (r.pos + 1) as usize,
            NH,
            NKV,
            HD,
            c.cap,
            &part,
            c.window,
        )
        .expect("singleton attend a");
        out_a.push(bytes_of(gpu, &out));
    }
    for s in 0..c.n_slots {
        kv_a.push(bytes_of(gpu, &kc_a[s]));
        kv_a.push(bytes_of(gpu, &vc_a[s]));
    }
    (out_a, kv_a)
}

/// Run arms A (singleton per row) and B (rows-exact slotted) on matched
/// inputs. `poison_slot` re-runs both arms with the given slot's content
/// replaced (isolation) or only its unread rows poisoned (causality).
#[allow(clippy::too_many_arguments)]
fn run_arms(
    gpu: &mut Gpu,
    c: &Case,
    q_host: &[f32],
    kv_write_host: &[f32],
    slot_content_k: &[Vec<u8>],
    slot_content_v: &[Vec<u8>],
    tile: usize,
    poison_slot: Option<usize>,
    poison_byte: u8,
    poison_unread_only: bool,
) -> ArmAB {
    let rows = c.rows.len();
    let per_pos = c.per_pos();
    let max_tiles = c.cap.div_ceil(tile);

    // ── Arm A: singleton per row over standalone slot caches ──
    let (out_a, kv_a) = run_arm_a_only(
        gpu,
        c,
        q_host,
        kv_write_host,
        slot_content_k,
        slot_content_v,
        tile,
        poison_slot,
        poison_byte,
        poison_unread_only,
    );

    // ── Arm B: rows-exact slotted over one arena ──
    let slab = c.cap * per_pos;
    let mut arena_k_host = Vec::with_capacity(c.n_slots * slab);
    let mut arena_v_host = Vec::with_capacity(c.n_slots * slab);
    for s in 0..c.n_slots {
        let mut ck = slot_content_k[s].clone();
        let mut cv = slot_content_v[s].clone();
        if let Some(ps) = poison_slot {
            if ps == s {
                if poison_unread_only {
                    for &i in &c.unread_rows(s) {
                        for b in 0..per_pos {
                            ck[i * per_pos + b] = poison_byte;
                            cv[i * per_pos + b] = poison_byte;
                        }
                    }
                } else {
                    for b in ck.iter_mut() {
                        *b = poison_byte;
                    }
                    for b in cv.iter_mut() {
                        *b = poison_byte;
                    }
                }
            }
        }
        arena_k_host.extend_from_slice(&ck);
        arena_v_host.extend_from_slice(&cv);
    }
    let k_arena = gpu
        .upload_raw(&arena_k_host, &[arena_k_host.len()])
        .expect("k arena");
    let v_arena = gpu
        .upload_raw(&arena_v_host, &[arena_v_host.len()])
        .expect("v arena");
    let mut descs_host = Vec::with_capacity(c.n_slots * 32);
    for s in 0..c.n_slots {
        let seq_len = c
            .rows
            .iter()
            .filter(|r| r.slot == s)
            .map(|r| r.pos + 1)
            .max()
            .unwrap_or(0);
        descs_host.extend_from_slice(&desc_bytes((s * slab) as u64, (s * slab) as u64, seq_len));
    }
    let descs = gpu.upload_raw(&descs_host, &[c.n_slots]).expect("descs");
    let row_slot_host: Vec<i32> = c.rows.iter().map(|r| r.slot as i32).collect();
    let row_slot_bytes: Vec<u8> = row_slot_host.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let row_slot = gpu.upload_raw(&row_slot_bytes, &[rows]).expect("row slot");
    let pos_host: Vec<i32> = c.rows.iter().map(|r| r.pos).collect();
    let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let positions = gpu.upload_raw(&pos_bytes, &[rows]).expect("positions");
    let q_all = gpu.upload_f32(q_host, &[rows * Q_DIM]).expect("q all");
    let k_rows = gpu
        .upload_f32(&kv_write_host[..rows * KV_DIM], &[rows * KV_DIM])
        .expect("k rows");
    let v_rows = gpu
        .upload_f32(&kv_write_host[rows * KV_DIM..], &[rows * KV_DIM])
        .expect("v rows");
    let out_all = gpu
        .alloc_tensor(&[rows * Q_DIM], DType::F32)
        .expect("out all");
    let part_all = gpu
        .alloc_tensor(&[c.partial_rows() * NH * max_tiles * STRIDE], DType::F32)
        .expect("partials all");

    // Phase 1: writes.
    gpu.kv_cache_write_q8_0_ring_slots(
        &k_arena, &k_rows, &positions, NKV, HD, rows, &descs, &row_slot, false, c.window, c.cap,
    )
    .expect("ring slots k write b");
    gpu.kv_cache_write_q8_0_ring_slots(
        &v_arena, &v_rows, &positions, NKV, HD, rows, &descs, &row_slot, true, c.window, c.cap,
    )
    .expect("ring slots v write b");
    // Phase 2: attend.
    gpu.attention_flash_q8_0_rows_exact_slots(
        &q_all, &k_arena, &v_arena, &out_all, &positions, NH, NKV, HD, c.cap, rows, &part_all,
        c.window, &descs, &row_slot,
    )
    .expect("rows-exact attend b");

    let out_b = bytes_of(gpu, &out_all);
    let mut kv_b = bytes_of(gpu, &k_arena);
    kv_b.extend_from_slice(&bytes_of(gpu, &v_arena));

    ArmAB {
        out_a,
        out_b,
        kv_a,
        kv_b,
        out_row_bytes: Q_DIM * 4,
        slab_bytes: slab,
    }
}

fn main() {
    let mode = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "verify".to_string());
    let mut gpu = Gpu::init().expect("gpu init");
    let arch = gpu.arch.clone();
    println!("arch={arch} shape=nh{Nh}/nkv{NKV}/hd{HD}", Nh = NH);
    let tile = q8_flash_tile_size(&arch, NH, NKV, HD, SWA as usize);
    let tile_full = q8_flash_tile_size(&arch, NH, NKV, HD, 8192);
    println!("tile swa-cap={tile} full-cap={tile_full}");
    assert_eq!(tile, tile_full, "probe assumes one tile size across cases");

    let mut failures = 0u32;
    for c in cases() {
        let mut rng = Rng(0x1793_0000 + c.name.len() as u64 * 7919 + c.cap as u64);
        let rows = c.rows.len();
        let q_host = random_f32(&mut rng, rows * Q_DIM, 0.5);
        let kv_write_host = random_f32(&mut rng, 2 * rows * KV_DIM, 0.5);
        let per_pos = c.per_pos();
        let slot_content_k: Vec<Vec<u8>> = (0..c.n_slots)
            .map(|_| random_q8_rows(&mut rng, c.cap, per_pos))
            .collect();
        let slot_content_v: Vec<Vec<u8>> = (0..c.n_slots)
            .map(|_| random_q8_rows(&mut rng, c.cap, per_pos))
            .collect();

        // ── Gated check 1+2: outputs and committed KV, B vs A ──
        let clean = run_arms(
            &mut gpu,
            &c,
            &q_host,
            &kv_write_host,
            &slot_content_k,
            &slot_content_v,
            tile,
            None,
            0,
            false,
        );
        let mut case_fail = false;
        for (i, r) in c.rows.iter().enumerate() {
            let b_row = &clean.out_b[i * clean.out_row_bytes..(i + 1) * clean.out_row_bytes];
            match first_diff(&clean.out_a[i], b_row) {
                None => println!(
                    "  ok   {} row {} (pos {}, slot {}): out bitwise equal",
                    c.name, i, r.pos, r.slot
                ),
                Some(off) => {
                    println!(
                        "  FAIL {} row {} (pos {}, slot {}): out differs at byte {}",
                        c.name, i, r.pos, r.slot, off
                    );
                    case_fail = true;
                }
            }
        }
        for s in 0..c.n_slots {
            let a_k = &clean.kv_a[2 * s];
            let a_v = &clean.kv_a[2 * s + 1];
            let b_k = &clean.kv_b[s * clean.slab_bytes..(s + 1) * clean.slab_bytes];
            let v_off = c.n_slots * clean.slab_bytes;
            let b_v = &clean.kv_b[v_off + s * clean.slab_bytes..v_off + (s + 1) * clean.slab_bytes];
            for (side, a, b) in [("K", a_k, b_k), ("V", a_v, b_v)] {
                match first_diff(a, b) {
                    None => println!(
                        "  ok   {} slot {} {}: committed KV bitwise equal",
                        c.name, s, side
                    ),
                    Some(off) => {
                        println!(
                            "  FAIL {} slot {} {}: committed KV differs at byte {}",
                            c.name, s, side, off
                        );
                        case_fail = true;
                    }
                }
            }
        }

        // ── Gated check 3: causality (poison unread rows, re-run B) ──
        let any_unread = (0..c.n_slots).any(|s| !c.unread_rows(s).is_empty());
        if any_unread {
            // Poison every slot's unread rows at once: run one poisoned pass
            // per slot is unnecessary; poison all slots' unread rows in one
            // pass by treating each slot in turn is equivalent, so do the
            // strongest single pass: poison slot 0's unread rows and require
            // all rows unchanged, then rely on per-slot isolation below.
            // Simpler and stronger: poison ALL slots' unread rows in one pass.
            let poisoned = run_arms_poison_all_unread(
                &mut gpu,
                &c,
                &q_host,
                &kv_write_host,
                &slot_content_k,
                &slot_content_v,
                tile,
            );
            let same = first_diff(&clean.out_b, &poisoned.out_b).is_none();
            if same {
                println!(
                    "  ok   {}: causality (poisoned unread rows change nothing)",
                    c.name
                );
            } else {
                println!(
                    "  FAIL {}: causality (output changed under poison at byte {:?})",
                    c.name,
                    first_diff(&clean.out_b, &poisoned.out_b)
                );
                case_fail = true;
            }
        } else {
            println!(
                "  skip {} causality: every physical row is readable (wrapped window == cap)",
                c.name
            );
        }

        // ── Gated check 4: slot isolation (multi-slot cases) ──
        if c.n_slots > 1 {
            let poisoned = run_arms(
                &mut gpu,
                &c,
                &q_host,
                &kv_write_host,
                &slot_content_k,
                &slot_content_v,
                tile,
                Some(1),
                0xA5,
                false,
            );
            let mut iso_ok = true;
            for (i, r) in c.rows.iter().enumerate() {
                let a_row = &clean.out_b[i * clean.out_row_bytes..(i + 1) * clean.out_row_bytes];
                let b_row = &poisoned.out_b[i * clean.out_row_bytes..(i + 1) * clean.out_row_bytes];
                let changed = first_diff(a_row, b_row).is_some();
                if r.slot == 1 {
                    if !changed {
                        println!(
                            "  FAIL {} row {}: slot-1 row did not change under slot-1 poison",
                            c.name, i
                        );
                        iso_ok = false;
                    }
                } else if changed {
                    println!(
                        "  FAIL {} row {}: slot-{} row changed under slot-1 poison",
                        c.name, i, r.slot
                    );
                    iso_ok = false;
                }
            }
            if iso_ok {
                println!(
                    "  ok   {}: slot isolation (slot-1 poison moves only slot-1 rows)",
                    c.name
                );
            } else {
                case_fail = true;
            }
        }

        // ── Informational: current shared route (pre-wrap cases only) ──
        if c.rows.iter().all(|r| r.pos + 1 <= c.cap as i32) {
            let shared_out = run_shared(
                &mut gpu,
                &c,
                &q_host,
                &kv_write_host,
                &slot_content_k,
                &slot_content_v,
                tile,
            );
            let mut diffs = 0;
            for i in 0..rows {
                let a_row = &clean.out_a[i];
                let s_row = &shared_out[i * clean.out_row_bytes..(i + 1) * clean.out_row_bytes];
                if first_diff(a_row, s_row).is_some() {
                    diffs += 1;
                }
            }
            println!(
                "  info {} current shared route: {}/{} rows differ from singleton (documents the gap)",
                c.name, diffs, rows
            );
        }

        if case_fail {
            failures += 1;
        }
        println!("case {} done", c.name);
    }

    if mode == "bench" {
        run_bench(&mut gpu, tile);
    }

    if failures > 0 {
        println!("RESULT: FAIL ({failures} cases with mismatches)");
        std::process::exit(1);
    }
    println!("RESULT: PASS (all gated checks bitwise equal)");
}

/// Arm B re-run with every slot's unread rows poisoned (causality check).
fn run_arms_poison_all_unread(
    gpu: &mut Gpu,
    c: &Case,
    q_host: &[f32],
    kv_write_host: &[f32],
    slot_content_k: &[Vec<u8>],
    slot_content_v: &[Vec<u8>],
    tile: usize,
) -> ArmAB {
    let per_pos = c.per_pos();
    let mut pk = slot_content_k.to_vec();
    let mut pv = slot_content_v.to_vec();
    for s in 0..c.n_slots {
        for &i in &c.unread_rows(s) {
            for b in 0..per_pos {
                pk[s][i * per_pos + b] = 0xFF;
                pv[s][i * per_pos + b] = 0xFF;
            }
        }
    }
    run_arms(
        gpu,
        c,
        q_host,
        kv_write_host,
        &pk,
        &pv,
        tile,
        None,
        0,
        false,
    )
}

/// Arm C: the current shared slotted route (pre-wrap cases only).
fn run_shared(
    gpu: &mut Gpu,
    c: &Case,
    q_host: &[f32],
    kv_write_host: &[f32],
    slot_content_k: &[Vec<u8>],
    slot_content_v: &[Vec<u8>],
    tile: usize,
) -> Vec<u8> {
    let rows = c.rows.len();
    let per_pos = c.per_pos();
    let slab = c.cap * per_pos;
    let max_tiles = c.cap.div_ceil(tile);
    let max_ctx = (c.max_pos() + 1) as usize;
    let mut arena_k_host = Vec::new();
    let mut arena_v_host = Vec::new();
    for s in 0..c.n_slots {
        arena_k_host.extend_from_slice(&slot_content_k[s]);
        arena_v_host.extend_from_slice(&slot_content_v[s]);
    }
    let k_arena = gpu
        .upload_raw(&arena_k_host, &[arena_k_host.len()])
        .expect("shared k arena");
    let v_arena = gpu
        .upload_raw(&arena_v_host, &[arena_v_host.len()])
        .expect("shared v arena");
    let mut descs_host = Vec::new();
    for s in 0..c.n_slots {
        descs_host.extend_from_slice(&desc_bytes(
            (s * slab) as u64,
            (s * slab) as u64,
            max_ctx as i32,
        ));
    }
    let descs = gpu
        .upload_raw(&descs_host, &[c.n_slots])
        .expect("shared descs");
    let row_slot_bytes: Vec<u8> = c
        .rows
        .iter()
        .flat_map(|r| (r.slot as i32).to_ne_bytes())
        .collect();
    let row_slot = gpu
        .upload_raw(&row_slot_bytes, &[rows])
        .expect("shared row slot");
    let pos_bytes: Vec<u8> = c.rows.iter().flat_map(|r| r.pos.to_ne_bytes()).collect();
    let positions = gpu
        .upload_raw(&pos_bytes, &[rows])
        .expect("shared positions");
    let q_all = gpu.upload_f32(q_host, &[rows * Q_DIM]).expect("shared q");
    let k_rows = gpu
        .upload_f32(&kv_write_host[..rows * KV_DIM], &[rows * KV_DIM])
        .expect("shared k rows");
    let v_rows = gpu
        .upload_f32(&kv_write_host[rows * KV_DIM..], &[rows * KV_DIM])
        .expect("shared v rows");
    let out_all = gpu
        .alloc_tensor(&[rows * Q_DIM], DType::F32)
        .expect("shared out");
    let part_all = gpu
        .alloc_tensor(&[c.partial_rows() * NH * max_tiles * STRIDE], DType::F32)
        .expect("shared partials");

    gpu.kv_cache_write_q8_0_batched_slots(
        &k_arena,
        &k_rows,
        &positions,
        NKV,
        HD,
        rows,
        Some(&descs),
        Some(&row_slot),
        false,
    )
    .expect("shared k write");
    gpu.kv_cache_write_q8_0_batched_slots(
        &v_arena,
        &v_rows,
        &positions,
        NKV,
        HD,
        rows,
        Some(&descs),
        Some(&row_slot),
        true,
    )
    .expect("shared v write");
    gpu.attention_flash_q8_0_batched_masked_slots(
        &q_all,
        &k_arena,
        &v_arena,
        &out_all,
        &positions,
        NH,
        NKV,
        HD,
        c.cap,
        max_ctx,
        rows,
        &part_all,
        None,
        0,
        0,
        c.window,
        Some(&descs),
        Some(&row_slot),
    )
    .expect("shared attend");
    bytes_of(gpu, &out_all)
}

/// Cost table: median wall time per full pass (writes + attend) of arm A
/// (singleton serialized per row), arm B (rows-exact) and arm C (current
/// shared, pre-wrap cases), interleaved reps.
fn run_bench(gpu: &mut Gpu, tile: usize) {
    println!("bench: median of 7 interleaved reps per arm, 2 warmup");
    for c in cases().into_iter().filter(|c| c.rows.len() == 4) {
        let mut rng = Rng(0xBEEF + c.cap as u64);
        let rows = c.rows.len();
        let q_host = random_f32(&mut rng, rows * Q_DIM, 0.5);
        let kv_write_host = random_f32(&mut rng, 2 * rows * KV_DIM, 0.5);
        let per_pos = c.per_pos();
        let slot_content_k: Vec<Vec<u8>> = (0..c.n_slots)
            .map(|_| random_q8_rows(&mut rng, c.cap, per_pos))
            .collect();
        let slot_content_v: Vec<Vec<u8>> = (0..c.n_slots)
            .map(|_| random_q8_rows(&mut rng, c.cap, per_pos))
            .collect();
        let pre_wrap = c.rows.iter().all(|r| r.pos + 1 <= c.cap as i32);

        let mut t_a = Vec::new();
        let mut t_b = Vec::new();
        let mut t_c = Vec::new();
        for rep in 0..9 {
            let order: [u8; 3] = if rep % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
            for arm in order {
                let t0 = Instant::now();
                match arm {
                    0 => {
                        let r = run_arm_a_only(
                            gpu,
                            &c,
                            &q_host,
                            &kv_write_host,
                            &slot_content_k,
                            &slot_content_v,
                            tile,
                            None,
                            0,
                            false,
                        );
                        gpu.hip.device_synchronize().expect("sync");
                        if rep >= 2 {
                            t_a.push(t0.elapsed());
                        }
                        std::hint::black_box(r);
                    }
                    1 => {
                        // Arm B alone: reuse run_arms but time only... run_arms
                        // runs both arms; time the pair and subtract is
                        // inaccurate, so time arm B via a dedicated pass.
                        let r = run_arm_b_only(
                            gpu,
                            &c,
                            &q_host,
                            &kv_write_host,
                            &slot_content_k,
                            &slot_content_v,
                            tile,
                        );
                        gpu.hip.device_synchronize().expect("sync");
                        if rep >= 2 {
                            t_b.push(t0.elapsed());
                        }
                        std::hint::black_box(r);
                    }
                    _ => {
                        if pre_wrap {
                            let r = run_shared(
                                gpu,
                                &c,
                                &q_host,
                                &kv_write_host,
                                &slot_content_k,
                                &slot_content_v,
                                tile,
                            );
                            gpu.hip.device_synchronize().expect("sync");
                            if rep >= 2 {
                                t_c.push(t0.elapsed());
                            }
                            std::hint::black_box(r);
                        }
                    }
                }
            }
        }
        let med = |mut v: Vec<std::time::Duration>| {
            v.sort();
            v[v.len() / 2]
        };
        println!(
            "bench {}: singleton-serialized {:?}  rows-exact {:?}  shared {}",
            c.name,
            med(t_a),
            med(t_b),
            if pre_wrap {
                format!("{:?}", med(t_c))
            } else {
                "n/a (wrap not expressible)".to_string()
            }
        );
    }
}

/// Arm B alone (rows-exact slotted pass) for timing.
fn run_arm_b_only(
    gpu: &mut Gpu,
    c: &Case,
    q_host: &[f32],
    kv_write_host: &[f32],
    slot_content_k: &[Vec<u8>],
    slot_content_v: &[Vec<u8>],
    tile: usize,
) -> Vec<u8> {
    let rows = c.rows.len();
    let per_pos = c.per_pos();
    let slab = c.cap * per_pos;
    let max_tiles = c.cap.div_ceil(tile);
    let mut arena_k_host = Vec::new();
    let mut arena_v_host = Vec::new();
    for s in 0..c.n_slots {
        arena_k_host.extend_from_slice(&slot_content_k[s]);
        arena_v_host.extend_from_slice(&slot_content_v[s]);
    }
    let k_arena = gpu
        .upload_raw(&arena_k_host, &[arena_k_host.len()])
        .expect("b k arena");
    let v_arena = gpu
        .upload_raw(&arena_v_host, &[arena_v_host.len()])
        .expect("b v arena");
    let mut descs_host = Vec::new();
    for s in 0..c.n_slots {
        descs_host.extend_from_slice(&desc_bytes(
            (s * slab) as u64,
            (s * slab) as u64,
            c.max_pos() + 1,
        ));
    }
    let descs = gpu.upload_raw(&descs_host, &[c.n_slots]).expect("b descs");
    let row_slot_bytes: Vec<u8> = c
        .rows
        .iter()
        .flat_map(|r| (r.slot as i32).to_ne_bytes())
        .collect();
    let row_slot = gpu
        .upload_raw(&row_slot_bytes, &[rows])
        .expect("b row slot");
    let pos_bytes: Vec<u8> = c.rows.iter().flat_map(|r| r.pos.to_ne_bytes()).collect();
    let positions = gpu.upload_raw(&pos_bytes, &[rows]).expect("b positions");
    let q_all = gpu.upload_f32(q_host, &[rows * Q_DIM]).expect("b q");
    let k_rows = gpu
        .upload_f32(&kv_write_host[..rows * KV_DIM], &[rows * KV_DIM])
        .expect("b k rows");
    let v_rows = gpu
        .upload_f32(&kv_write_host[rows * KV_DIM..], &[rows * KV_DIM])
        .expect("b v rows");
    let out_all = gpu
        .alloc_tensor(&[rows * Q_DIM], DType::F32)
        .expect("b out");
    let part_all = gpu
        .alloc_tensor(&[c.partial_rows() * NH * max_tiles * STRIDE], DType::F32)
        .expect("b partials");
    gpu.kv_cache_write_q8_0_ring_slots(
        &k_arena, &k_rows, &positions, NKV, HD, rows, &descs, &row_slot, false, c.window, c.cap,
    )
    .expect("b k write");
    gpu.kv_cache_write_q8_0_ring_slots(
        &v_arena, &v_rows, &positions, NKV, HD, rows, &descs, &row_slot, true, c.window, c.cap,
    )
    .expect("b v write");
    gpu.attention_flash_q8_0_rows_exact_slots(
        &q_all, &k_arena, &v_arena, &out_all, &positions, NH, NKV, HD, c.cap, rows, &part_all,
        c.window, &descs, &row_slot,
    )
    .expect("b attend");
    bytes_of(gpu, &out_all)
}
