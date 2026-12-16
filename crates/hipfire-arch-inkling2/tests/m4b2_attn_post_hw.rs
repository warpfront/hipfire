// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 2 lab oracle: the owned singleton decode attention epilogue
//! (`inkling2_fz_attn_post_decode_f32_own_gfx11`) against the incumbent on the REAL frozen operands of the
//! 48 visits of one decode token, per KV codec and capacity.
//!
//! One token at a time, with the real typed-XTS artifact:
//!
//! 1. the pre-step state is saved (conv histories, K/V slot rows, host tags / caps / cursor) and the real
//!    step runs once under the G0 observer: the full launch list with exact kernarg bytes;
//! 2. four arms replay that exact list by raw blob launch (`Gpu::launch_kernel_blob`), alternating
//!    incumbent (A) and owned (B): A, B, A, B. Before each arm the pre-state is restored, the FA2 scratch and
//!    the whole decode arena slab are poisoned with one fixed pattern, the K/V rows at the write slot of
//!    all 48 visits are poisoned, and the input record is restaged. In arm B every
//!    `inkling2_fz_attn_post_decode_f32` launch (48 per token, the same kernarg bytes, grid, block) is
//!    replaced by the owned symbol;
//! 3. after each arm the whole arena slab (every transient F32 row incl. the clipped Q / Rel, the F32 K/V
//!    rows the Q8 writers consume, the attention output and the logits), the conv history of every visit,
//!    the FA2 scratch and EVERY byte of every K/V plane of every visit are hashed. A/B/A/B must agree arm
//!    for arm (A == A, B == B: the replay is deterministic) and A == B (the owned kernel changes nothing);
//! 4. a plant (the owned launches get two K plane roots swapped on F16, swapped F32 K/V row pointers on Q8)
//!    must be caught by the same compare.
//!
//! F16 and Q8 KV codecs, caps 2053 / 4100 / 8200, positions at the bucket edges, the SWA ring wraps and
//! cap - 1. Product launch routing is untouched; this file is a lab test.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_GRAPH=0 INKLING2_KV=f16|q8 \
//!   INKLING2_CASES=c2053,c4100,c8200 \
//!   cargo test --release -p hipfire-arch-inkling2 --test m4b2_attn_post_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact m4b2_attn_post_real_operands
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_prefill_gpu, stage_decode_input,
    Inkling2KvCodec, PrefillLogits, INKLING2_Q8_ROW_BYTES,
};
use oracle::{load_kv, poison, restore, save_pre, tokens, Pre};
use rdna_compute::inkling2_fuse_post::{
    INKLING2_FUSE_POST_OWN_HIP_SRC, INKLING2_FUSE_POST_OWN_MODULE, INKLING2_FZ_ATTN_POST_DECODE,
    INKLING2_FZ_ATTN_POST_DECODE_OWN,
};
use rdna_compute::replay::G0Launch;
use rdna_compute::{Gpu, GpuTensor};
use sha2::{Digest, Sha256};

const CASES: &[(&str, usize)] = &[("c2053", 2053), ("c4100", 4100), ("c8200", 8200)];
const SALT: u32 = 0x4d32;

/// Kernarg offsets of the incumbent / owned 332 B ABI used by the plants.
const OFF_K_F32: usize = 136;
const OFF_V_F32: usize = 144;
const OFF_K16: usize = 152;

fn hex(d: impl AsRef<[u8]>) -> String {
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn sha(bytes: &[u8]) -> String {
    hex(Sha256::digest(bytes))
}

/// Named digests of everything one replayed step can write.
struct Snap(Vec<(String, String)>);

fn snapshot(b: &Inkling2Bundle, gpu: &Gpu) -> Snap {
    gpu.hip.device_synchronize().expect("sync");
    let gs = b.gpu_state.as_ref().unwrap();
    let mut v: Vec<(String, String)> = Vec::new();
    let mut add = |name: String, t: &GpuTensor| {
        v.push((name, sha(&gpu.download_raw_bytes(t).expect("download"))));
    };
    let arena = gs.decode_arena.as_ref().unwrap();
    add("arena.slab".into(), arena.slab());
    for (n, t) in arena.named_tensors() {
        if n.contains("logit") {
            add(format!("arena.{n}"), t);
        }
    }
    add("fa2.lse".into(), &gs.fa2_lse);
    add("fa2.oacc".into(), &gs.fa2_oacc);
    for vi in 0..gs.conv.len() {
        add(format!("conv.v{vi}"), &gs.conv[vi]);
        for (p, t) in gs.k_cache[vi].iter().enumerate() {
            add(format!("kv.k.v{vi}.p{p}"), t);
        }
        for (p, t) in gs.v_cache[vi].iter().enumerate() {
            add(format!("kv.v.v{vi}.p{p}"), t);
        }
    }
    Snap(v)
}

fn n_diffs(a: &Snap, b: &Snap) -> usize {
    a.0.iter().zip(&b.0).filter(|(x, y)| x != y).count()
}

/// Poison the write-slot row of every K/V plane of every visit.
fn poison_slot_rows(b: &Inkling2Bundle, gpu: &mut Gpu, pos: usize, q8: bool) {
    let gs = b.gpu_state.as_ref().unwrap();
    let rb = if q8 {
        INKLING2_Q8_ROW_BYTES
    } else {
        b.config.head_dim * 2
    };
    for v in 0..gs.k_cache.len() {
        let slot = pos % gs.visit_rows[v];
        for pl in gs.k_cache[v].iter().chain(gs.v_cache[v].iter()) {
            let view = pl.buf.byte_view(slot * rb, rb);
            gpu.memset_stream_ordered(&view, 0xA5, rb)
                .expect("poison slot row");
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Incumbent,
    Owned,
    /// Owned with a deliberately wrong kernarg (a positive control for the compare).
    Plant,
}

#[allow(clippy::too_many_arguments)]
fn run_arm(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    launches: &[G0Launch],
    pre: &Pre,
    tok: u32,
    pos: usize,
    arm: Arm,
    q8: bool,
) -> (Snap, usize) {
    gpu.hip.device_synchronize().expect("sync");
    restore(b, gpu, pre);
    poison(b, gpu, SALT);
    poison_slot_rows(b, gpu, pos, q8);
    {
        let gw = b.gpu_weights.as_ref().unwrap();
        let gs = b.gpu_state.as_mut().unwrap();
        let mut arena = gs.decode_arena.take().expect("arena");
        stage_decode_input(gpu, gw, &mut arena, tok, pos as u32).expect("restage");
        gs.decode_arena = Some(arena);
    }
    gpu.hip.device_synchronize().expect("sync");
    let mut swapped = 0usize;
    for l in launches {
        let mut ka = l.kernarg.clone();
        let name = if arm != Arm::Incumbent && l.kernel == INKLING2_FZ_ATTN_POST_DECODE {
            swapped += 1;
            if arm == Arm::Plant {
                if q8 {
                    // Swapped F32 K/V row pointers: the Q8 writers quantize the wrong rows.
                    let (k, v) = (
                        ka[OFF_K_F32..OFF_K_F32 + 8].to_vec(),
                        ka[OFF_V_F32..OFF_V_F32 + 8].to_vec(),
                    );
                    ka[OFF_K_F32..OFF_K_F32 + 8].copy_from_slice(&v);
                    ka[OFF_V_F32..OFF_V_F32 + 8].copy_from_slice(&k);
                } else {
                    // Swapped K plane roots 0 and 1: head 0 and head 1 rows land in each other's plane.
                    let (p0, p1) = (
                        ka[OFF_K16..OFF_K16 + 8].to_vec(),
                        ka[OFF_K16 + 8..OFF_K16 + 16].to_vec(),
                    );
                    ka[OFF_K16..OFF_K16 + 8].copy_from_slice(&p1);
                    ka[OFF_K16 + 8..OFF_K16 + 16].copy_from_slice(&p0);
                }
            }
            INKLING2_FZ_ATTN_POST_DECODE_OWN
        } else {
            l.kernel.as_str()
        };
        gpu.launch_kernel_blob(name, l.grid, l.block, l.shared_mem, &mut ka)
            .unwrap_or_else(|e| panic!("replay {name}: {e:?}"));
    }
    (snapshot(b, gpu), swapped)
}

/// Positions of one cap: bucket edges, the SWA ring (1024) wraps, cap - 1, the first token.
fn positions(max_seq: usize) -> Vec<usize> {
    let mut v: Vec<usize> = vec![
        0, 1, 127, 128, 191, 192, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192,
        8193,
    ];
    v.extend([max_seq - 2, max_seq - 1]);
    v.retain(|&p| p < max_seq);
    if let Ok(o) = std::env::var("M4B2POST_POSITIONS") {
        v = o
            .split(',')
            .filter_map(|s| s.parse().ok())
            .filter(|&p| p < max_seq)
            .collect();
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn run_codec(codec: Inkling2KvCodec, cases: &[String]) {
    let q8 = codec.is_q8();
    let mut gpu = Gpu::init().expect("gpu");
    assert_eq!(
        gpu.arch, "gfx1100",
        "the owned object is certified for gfx1100"
    );
    let mut positions_run = 0usize;
    let mut posts = 0usize;
    for &(name, max_seq) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_kv(&mut gpu, max_seq, codec);
        let toks = tokens(max_seq + 16);
        // Resolve every module and scratch with one real step, then start over; load the owned kernel.
        oracle::reset(&mut b, &mut gpu);
        let mut l = Vec::new();
        forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm");
        oracle::reset(&mut b, &mut gpu);
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        gpu.ensure_kernel_public(
            INKLING2_FUSE_POST_OWN_MODULE,
            INKLING2_FUSE_POST_OWN_HIP_SRC,
            INKLING2_FZ_ATTN_POST_DECODE_OWN,
        )
        .expect("load the owned kernel");
        for (pi, pos) in positions(max_seq).into_iter().enumerate() {
            let seq = b.gpu_state.as_ref().unwrap().seq_pos;
            if pos > seq {
                forward_prefill_gpu(&mut b, &mut gpu, &toks[seq..pos], seq, PrefillLogits::None)
                    .expect("advance prefill");
            }
            assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, pos, "seq_pos");
            let tok = toks[pos];
            let pre = save_pre(&b, &gpu, pos);
            // The real step, observed.
            gpu.replay.begin_g0_observation().expect("g0 observation");
            let mut logits = Vec::new();
            forward_decode_frozen(&mut b, &mut gpu, tok, pos, &mut logits).expect("frozen decode");
            let launches = gpu
                .replay
                .finish_g0_observation()
                .expect("finish observation");
            let n_post = launches
                .iter()
                .filter(|l| l.kernel == INKLING2_FZ_ATTN_POST_DECODE)
                .count();
            assert_eq!(n_post, 48, "48 attention post launches per token");
            let rings: Vec<usize> = b.gpu_state.as_ref().unwrap().visit_rows.clone();
            let wrapped = rings.iter().filter(|&&r| pos >= r).count();
            let (a1, s0) = run_arm(
                &mut b,
                &mut gpu,
                &launches,
                &pre,
                tok,
                pos,
                Arm::Incumbent,
                q8,
            );
            let (b1, s1) = run_arm(&mut b, &mut gpu, &launches, &pre, tok, pos, Arm::Owned, q8);
            let (a2, _) = run_arm(
                &mut b,
                &mut gpu,
                &launches,
                &pre,
                tok,
                pos,
                Arm::Incumbent,
                q8,
            );
            let (b2, _) = run_arm(&mut b, &mut gpu, &launches, &pre, tok, pos, Arm::Owned, q8);
            assert_eq!((s0, s1), (0, 48));
            // Entries the incumbent replay itself does not reproduce (A1 != A2) cannot decide owned vs
            // incumbent; they are reported and excluded. Expected: none.
            let unstable: Vec<usize> = (0..a1.0.len()).filter(|&i| a1.0[i] != a2.0[i]).collect();
            let on_stable = |x: &Snap, y: &Snap| -> Option<String> {
                (0..x.0.len())
                    .filter(|i| !unstable.contains(i))
                    .find(|&i| x.0[i] != y.0[i])
                    .map(|i| format!("{} {} vs {}", x.0[i].0, &x.0[i].1[..12], &y.0[i].1[..12]))
            };
            if !unstable.is_empty() {
                eprintln!(
                    "m4b2post WARNING {name} pos {pos}: {} entries are not reproduced by the incumbent replay itself: {:?}",
                    unstable.len(),
                    unstable.iter().take(8).map(|&i| a1.0[i].0.clone()).collect::<Vec<_>>()
                );
            }
            assert_eq!(
                on_stable(&b1, &b2),
                None,
                "owned replay not deterministic pos {pos}"
            );
            assert_eq!(
                on_stable(&a1, &b1),
                None,
                "{} {name} pos {pos}: owned != incumbent",
                if q8 { "q8" } else { "f16" }
            );
            // A plant on the first and last position of the cap: the compare must see it.
            let mut planted = String::from("-");
            if pi == 0 || pos == max_seq - 1 {
                let (p, _) = run_arm(&mut b, &mut gpu, &launches, &pre, tok, pos, Arm::Plant, q8);
                let nd = n_diffs(&a1, &p);
                assert!(nd > 0, "{name} pos {pos}: the plant was not caught");
                planted = format!("caught ({nd} entries differ)");
            }
            // Leave the real step's state (the arms restored the pre-state and replayed the same step).
            positions_run += 1;
            posts += 48;
            println!(
                "m4b2post {} {name} pos {pos}: {} launches, 48 post launches swapped, {} entries hashed \
                 ({} unstable), {} of 48 visits past their ring (wrapped), A/B/A/B identical, plant {planted}",
                if q8 { "q8" } else { "f16" },
                launches.len(),
                a1.0.len(),
                unstable.len(),
                wrapped
            );
        }
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
    println!(
        "m4b2post {}: {positions_run} positions, {posts} owned post occurrences, 0 mismatches",
        if q8 { "q8" } else { "f16" }
    );
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 card"]
fn m4b2_attn_post_real_operands() {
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
    run_codec(codec, &cases);
}
