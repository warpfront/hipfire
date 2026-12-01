// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 2, attention partial closure: the OWNED device-position FA2 partial
//! (`Gpu::inkling2_attn_decode_fa2_pos_owned` / `_q8_owned`) against the incumbent
//! (`Gpu::inkling2_attn_decode_fa2_pos` / `_q8`), bitwise, on the operands of the REAL
//! frozen one-row decode step.
//!
//! Per capture position (bucket edges of every cap, SWA ring wrap points) the real
//! step runs under the G0 observer; its 48 partial launches (one per visit: exact
//! kernarg bytes, ring, `n_rel`, `n_extent`, the grid's split cap) are matched to the
//! live device state: each visit's REAL K/V planes (all eight head planes or the one Q8
//! plane, written by the model's own decode and prefill), its REAL rel table, the REAL
//! position. The per-step activations (`q`, the clipped rel row, the sink row) live in a few
//! arena slots that later visits overwrite, so after the step each slot holds its last
//! writer's row: every visit runs on the rows of the slot its own kernarg names (real
//! activations, not always the same visit's); a second query set (each head's query =
//! the visit's own newest K row of its KV group) puts query magnitudes on the real
//! plane statistics. Per visit, both arms run from NaN-poisoned scratch, once with the
//! real split cap and once with the 32-split overlaunch cap, and `lse`, `oacc` (whole,
//! incl. the guard words) and `out` are compared byte for byte.
//!
//! Lab only: product launch routing is untouched; this file is a test.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 INKLING2_KV=f16|q8 \
//!   cargo test --release -p hipfire-arch-inkling2 --test m4b2_attn_partial_real_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact m4b2_attn_partial_real
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_prefill_gpu, Inkling2KvCodec, PrefillLogits,
};
use oracle::{load_kv, reset, tokens};
use rdna_compute::inkling2_attention::{
    Inkling2Fa2DecodePos, INKLING2_Q8_HEAD_BYTES, INKLING2_Q8_ROW_BYTES,
};
use rdna_compute::inkling2_fuse_post::Inkling2DecodeAddr;
use rdna_compute::{Gpu, GpuTensor};

const CASES: &[(&str, usize)] = &[("c2053", 2053), ("c4100", 4100), ("c8200", 8200)];
const H: usize = 24;
const D: usize = 128;
const NREL: usize = 16;
const MAX_SPLITS: usize = 32;
const GUARD: usize = 64;
const LSE_WORDS: usize = MAX_SPLITS * H + GUARD;
const OACC_WORDS: usize = MAX_SPLITS * H * D + GUARD;
const OUT_WORDS: usize = H * D + GUARD;

fn u64_at(k: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(k[off..off + 8].try_into().unwrap())
}

fn i32_at(k: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(k[off..off + 4].try_into().unwrap())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn poison_f32(len: usize, tag: u32) -> Vec<u8> {
    (0..len as u32)
        .flat_map(|i| {
            (0x7fc0_0000u32 | ((i.wrapping_mul(2654435761) ^ tag) & 0x003f_ffff)).to_le_bytes()
        })
        .collect()
}

fn pos_bytes(pos: u32) -> [u8; 16] {
    let mut b = [0xABu8; 16];
    b[..4].copy_from_slice(&pos.to_le_bytes());
    b
}

fn diff_words(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(x, y)| x != y)
        .count() as u64
}

fn dtoh_at(gpu: &Gpu, t: &GpuTensor, off: usize, len: usize) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    let mut v = vec![0u8; len];
    gpu.hip.memcpy_dtoh_at(&mut v, &t.buf, off).expect("dtoh");
    v
}

/// Bytes at device address `ptr` inside `t`.
fn read_in(gpu: &Gpu, t: &GpuTensor, ptr: u64, len: usize) -> Vec<u8> {
    let base = t.buf.as_ptr() as usize as u64;
    assert!(
        ptr >= base && ptr + len as u64 <= base + t.buf.size() as u64,
        "pointer {ptr:#x} not inside the tensor"
    );
    dtoh_at(gpu, t, (ptr - base) as usize, len)
}

fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// The 128 channels of KV head `kv_h`'s row `slot` of a visit's K plane(s).
fn key_row(
    gpu: &Gpu,
    planes: &[GpuTensor],
    codec: Inkling2KvCodec,
    kv_h: usize,
    slot: usize,
) -> Vec<f32> {
    match codec {
        Inkling2KvCodec::Q8 => {
            let row = dtoh_at(
                gpu,
                &planes[0],
                slot * INKLING2_Q8_ROW_BYTES + kv_h * INKLING2_Q8_HEAD_BYTES,
                INKLING2_Q8_HEAD_BYTES,
            );
            row.chunks_exact(34)
                .flat_map(|blk| {
                    let sc = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    blk[2..]
                        .iter()
                        .map(move |&q| sc * (q as i8) as f32)
                        .collect::<Vec<_>>()
                })
                .collect()
        }
        _ => dtoh_at(gpu, &planes[kv_h], slot * D * 2, D * 2)
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
    }
}

#[derive(Default)]
struct Stats {
    positions: usize,
    cells: usize,
    words: u64,
    mismatched: u64,
    untouched_violations: u64,
    first: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_pair(
    gpu: &mut Gpu,
    st: &mut Stats,
    codec: Inkling2KvCodec,
    k: &[GpuTensor],
    v: &[GpuTensor],
    table: &GpuTensor,
    q: &GpuTensor,
    rel: &GpuTensor,
    sink: &GpuTensor,
    pos: &GpuTensor,
    ring: usize,
    cap: usize,
    n_extent: usize,
    live_splits: usize,
    scratch: &[[GpuTensor; 3]; 2],
    ctx: &str,
) {
    let pz = [
        poison_f32(LSE_WORDS, 0x51ed ^ cap as u32),
        poison_f32(OACC_WORDS, 0x51ed ^ cap as u32),
        poison_f32(OUT_WORDS, 0x51ed ^ cap as u32),
    ];
    let mut res: Vec<[Vec<u8>; 3]> = Vec::new();
    for (arm, owned) in [false, true].into_iter().enumerate() {
        for (t, p) in scratch[arm].iter().zip(&pz) {
            gpu.memcpy_htod_auto(&t.buf, p).expect("htod");
        }
        let a = Inkling2Fa2DecodePos {
            q,
            k_cache: k,
            v_cache: v,
            rel,
            table,
            sink,
            lse: &scratch[arm][0],
            oacc: &scratch[arm][1],
            out: &scratch[arm][2],
            addr: Inkling2DecodeAddr {
                pos,
                ring_rows: ring as u32,
            },
            n_rel: NREL,
            n_extent,
            split_cap: cap,
        };
        match (codec, owned) {
            (Inkling2KvCodec::Q8, false) => gpu.inkling2_attn_decode_fa2_pos_q8(&a),
            (Inkling2KvCodec::Q8, true) => gpu.inkling2_attn_decode_fa2_pos_q8_owned(&a),
            (_, false) => gpu.inkling2_attn_decode_fa2_pos(&a),
            (_, true) => gpu.inkling2_attn_decode_fa2_pos_owned(&a),
        }
        .expect("fa2 pos launch");
        res.push([
            dtoh_at(gpu, &scratch[arm][0], 0, LSE_WORDS * 4),
            dtoh_at(gpu, &scratch[arm][1], 0, OACC_WORDS * 4),
            dtoh_at(gpu, &scratch[arm][2], 0, OUT_WORDS * 4),
        ]);
    }
    let mut bad = 0u64;
    for (i, name) in ["lse", "oacc", "out"].into_iter().enumerate() {
        let d = diff_words(&res[0][i], &res[1][i]);
        st.words += (res[0][i].len() / 4) as u64;
        if d != 0 {
            st.first.push(format!("[{ctx}] {name}: {d} words differ"));
        }
        bad += d;
    }
    // The owned arm leaves everything past its live splits (and the guard) as poisoned.
    let live = live_splits.min(cap);
    let past = |buf: &[u8], pat: &[u8], from: usize| diff_words(&buf[from * 4..], &pat[from * 4..]);
    let gv = past(&res[1][0], &pz[0], live * H)
        + past(&res[1][1], &pz[1], live * H * D)
        + past(&res[1][2], &pz[2], H * D);
    if gv != 0 {
        st.first.push(format!(
            "[{ctx}] owned wrote past its live region: {gv} words"
        ));
    }
    st.mismatched += bad;
    st.untouched_violations += gv;
    st.cells += 1;
}

#[allow(clippy::too_many_arguments)]
fn capture(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    st: &mut Stats,
    codec: Inkling2KvCodec,
    case: &str,
    pos: usize,
    tok: u32,
) {
    ensure_decode_arena(gpu, b).expect("arena");
    gpu.replay.begin_g0_observation().expect("g0 observation");
    let mut logits = Vec::new();
    forward_decode_frozen(b, gpu, tok, pos, &mut logits).expect("frozen decode");
    let seen = gpu
        .replay
        .finish_g0_observation()
        .expect("finish observation");
    let sym = match codec {
        Inkling2KvCodec::Q8 => "inkling2_attn_fa2_partial_pos_gfx11_q8",
        _ => "inkling2_attn_fa2_partial_pos_gfx11",
    };
    let parts: Vec<_> = seen.iter().filter(|g| g.kernel == sym).collect();
    assert_eq!(parts.len(), 48, "{sym}: 48 partial launches per token");

    let gs = b.gpu_state.as_ref().unwrap();
    let gw = b.gpu_weights.as_ref().unwrap();
    let arena = gs.decode_arena.as_ref().unwrap();
    let slab = arena.slab();

    // The surviving activations, from the arena slots the kernargs name. The position record is
    // one slot for all 48 visits; q, the rel row and the sink row each have a few slots (the
    // kernargs of different visits name different arena offsets), and every distinct slot keeps
    // its last writer's row. Each visit runs on the rows of the slot ITS kernarg names.
    let pos_ptr = u64_at(&parts[47].kernarg, 160);
    let pos_dev = u32::from_le_bytes(read_in(gpu, slab, pos_ptr, 4).try_into().unwrap());
    assert_eq!(pos_dev as usize, pos, "device position record");
    type Slots = std::collections::BTreeMap<u64, GpuTensor>;
    let (mut q_slots, mut rel_slots, mut sink_slots) = (Slots::new(), Slots::new(), Slots::new());
    for g in &parts {
        assert_eq!(u64_at(&g.kernarg, 160), pos_ptr);
        for (off, words, slots) in [
            (0usize, H * D, &mut q_slots),
            (136, H * NREL, &mut rel_slots),
            (152, H, &mut sink_slots),
        ] {
            let p = u64_at(&g.kernarg, off);
            if !slots.contains_key(&p) {
                let row = f32s(&read_in(gpu, slab, p, words * 4));
                slots.insert(p, gpu.upload_f32(&row, &[row.len()]).unwrap());
            }
        }
    }
    println!(
        "  distinct arena slots over the 48 visits: q {} rel {} sink {}",
        q_slots.len(),
        rel_slots.len(),
        sink_slots.len()
    );
    let pos_t = gpu.upload_raw(&pos_bytes(pos as u32), &[16]).unwrap();
    let z = |gpu: &mut Gpu, n: usize| gpu.upload_f32(&vec![0f32; n], &[n]).unwrap();
    let scratch: [[GpuTensor; 3]; 2] = [
        [z(gpu, LSE_WORDS), z(gpu, OACC_WORDS), z(gpu, OUT_WORDS)],
        [z(gpu, LSE_WORDS), z(gpu, OACC_WORDS), z(gpu, OUT_WORDS)],
    ];

    let before = st.mismatched + st.untouched_violations;
    let long = rdna_compute::inkling2_attention::inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let mut globals = 0usize;
    for (vi, g) in parts.iter().enumerate() {
        let kern = &g.kernarg;
        let ring = i32_at(kern, 184) as usize;
        assert_eq!(ring, gs.visit_rows[vi], "visit {vi} ring");
        let (n_rel, n_extent) = (i32_at(kern, 188) as usize, i32_at(kern, 192) as usize);
        assert_eq!(n_rel, NREL);
        let (k_planes, v_planes) = (&gs.k_cache[vi], &gs.v_cache[vi]);
        // The kernarg's plane roots are this visit's planes (visit order = launch order).
        let want_k0 = k_planes[0].buf.as_ptr() as usize as u64;
        assert_eq!(u64_at(kern, 8), want_k0, "visit {vi}: K plane root");
        if codec != Inkling2KvCodec::Q8 {
            for h in 0..8 {
                assert_eq!(
                    u64_at(kern, 8 + 8 * h),
                    k_planes[h].buf.as_ptr() as usize as u64
                );
                assert_eq!(
                    u64_at(kern, 72 + 8 * h),
                    v_planes[h].buf.as_ptr() as usize as u64
                );
            }
        }
        // The visit's rel table: the layer weight the kernarg points at.
        let table_ptr = u64_at(kern, 144);
        let table = gw
            .layers
            .iter()
            .map(|l| &l.rel_table)
            .find(|t| t.buf.as_ptr() as usize as u64 == table_ptr)
            .unwrap_or_else(|| panic!("visit {vi}: no layer rel table at {table_ptr:#x}"));
        assert!(table.buf.size() >= NREL * n_extent * 4);
        let n = (pos + 1).min(ring);
        let live_splits = rdna_compute::inkling2_attention::inkling2_attn_fa2_splits(n, long);
        let real_cap = g.grid[0] as usize;
        assert!(
            real_cap >= live_splits,
            "visit {vi}: grid cap {real_cap} < live splits {live_splits}"
        );
        if ring > 1024 {
            globals += 1;
        }
        // Query sets: the real last-visit activations, and the visit's own newest K row per head.
        let newest_slot = pos % ring;
        let mut q_key = vec![0f32; H * D];
        for h in 0..H {
            let row = key_row(gpu, k_planes, codec, h / 3, newest_slot);
            for (d, x) in row.iter().enumerate() {
                q_key[h * D + d] = x.clamp(-4.0, 4.0);
            }
        }
        let q_key_t = gpu.upload_f32(&q_key, &[q_key.len()]).unwrap();
        let q_t = &q_slots[&u64_at(kern, 0)];
        for (name, qt) in [("real-q", q_t), ("newest-key-q", &q_key_t)] {
            let mut caps = vec![real_cap];
            if real_cap != MAX_SPLITS {
                caps.push(MAX_SPLITS);
            }
            for cap in caps {
                let ctx =
                    format!("{codec:?} {case} pos {pos} visit {vi} ring {ring} cap {cap} {name}");
                run_pair(
                    gpu,
                    st,
                    codec,
                    k_planes,
                    v_planes,
                    table,
                    qt,
                    &rel_slots[&u64_at(kern, 136)],
                    &sink_slots[&u64_at(kern, 152)],
                    &pos_t,
                    ring,
                    cap,
                    n_extent,
                    live_splits,
                    &scratch,
                    &ctx,
                );
            }
        }
        gpu.free_tensor(q_key_t).unwrap();
    }
    assert_eq!(globals, 8, "8 global visits per token");
    st.positions += 1;
    println!(
        "REAL {codec:?} {case} pos {pos}: 48 visits (8 global), mismatched+untouched words {}",
        st.mismatched + st.untouched_violations - before
    );
    for t in [pos_t]
        .into_iter()
        .chain(q_slots.into_values())
        .chain(rel_slots.into_values())
        .chain(sink_slots.into_values())
    {
        gpu.free_tensor(t).unwrap();
    }
    for arm in scratch {
        for t in arm {
            gpu.free_tensor(t).unwrap();
        }
    }
}

fn run_codec(codec: Inkling2KvCodec, cases: &[String]) -> Stats {
    let mut gpu = Gpu::init().expect("gpu");
    assert_eq!(gpu.arch, "gfx1100", "gfx1100 only");
    let mut st = Stats::default();
    for &(name, max_seq) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_kv(&mut gpu, max_seq, codec);
        let toks = tokens(max_seq + 16);
        reset(&mut b, &mut gpu);
        let mut l = Vec::new();
        forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm");
        reset(&mut b, &mut gpu);
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        let buckets: Vec<_> = b
            .gpu_state
            .as_ref()
            .unwrap()
            .decode_arena
            .as_ref()
            .unwrap()
            .buckets()
            .to_vec();
        // First and last key count of every bucket, plus the SWA ring wrap (1023 / 1024 / 1025),
        // a mid-bucket position, and the first token after a short prefill.
        let mut targets: Vec<usize> = Vec::new();
        for bk in &buckets {
            targets.push(bk.lo as usize - 1);
            targets.push(bk.hi as usize - 1);
        }
        targets.extend([1, 63, 64, 1023, 1024, 1025, 1500]);
        targets.retain(|&p| p < max_seq);
        targets.sort_unstable();
        targets.dedup();
        for pos in targets {
            let seq = b.gpu_state.as_ref().unwrap().seq_pos;
            if pos > seq {
                forward_prefill_gpu(&mut b, &mut gpu, &toks[seq..pos], seq, PrefillLogits::None)
                    .expect("advance prefill");
            }
            assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, pos, "seq_pos");
            capture(&mut b, &mut gpu, &mut st, codec, name, pos, toks[pos]);
        }
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
    st
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 card"]
fn m4b2_attn_partial_real() {
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let cases: Vec<String> = std::env::var("INKLING2_CASES")
        .unwrap_or_else(|_| "c2053,c4100,c8200".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let st = run_codec(codec, &cases);
    println!(
        "REAL-TOTAL {codec:?}: positions {} cells {} words compared {} mismatched {} untouched-violations {}",
        st.positions, st.cells, st.words, st.mismatched, st.untouched_violations
    );
    for f in st.first.iter().take(8) {
        println!("FIRST-FAIL {f}");
    }
    assert_eq!(st.mismatched, 0, "{:?}", st.first);
    assert_eq!(st.untouched_violations, 0, "{:?}", st.first);
}
