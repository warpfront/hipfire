// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Full decode-state digest oracle of the one-row glue fusions
//! (`gpu_prefill::one_row_glue`): the same prompts and positions are decoded by
//! the stock eager one-row decode (`forward_decode_gpu`) and the frozen decode
//! (`forward_decode_frozen`), and after every step a JSONL line records
//!
//! * the sha256 of the full unpadded-vocab logits,
//! * the sha256 of every visit's WHOLE K and V planes (all rows, both codecs,
//!   as opaque bytes; the planes are poisoned with a fixed pattern before every
//!   segment, so a stray write anywhere in the ring, ahead of or behind the
//!   write slot, changes the digest: the untouched-guard check),
//! * the sha256 of every visit's F32 conv history,
//! * the ring tags, the visit cursors and `seq_pos`,
//! * (frozen arm) the sha256 of every named arena tensor (the pass banks, the
//!   ping-pong rows, the head rows), the arena slab poisoned before the step.
//!
//! Two binaries (the pre-change stock path and the new default) run the same
//! file; `scripts`-free comparison is `diff` of the two JSONL files, and
//! within one file the stock lines must equal the frozen lines (the test
//! checks that itself). Over-capacity refusals are recorded with the digest of
//! the state before and after (they must be equal).
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   INKLING2_STATE_OUT=/path/out.jsonl INKLING2_KV=f16|q8 \
//!   cargo test --release -p hipfire-arch-inkling2 --test glue_state_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact glue_state_digest
//! ```
//! `INKLING2_CASES=c2053,c4100,c8200` selects the capacity cases (default all).

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_decode_gpu, plan_decode_step,
    Inkling2KvCodec,
};
use oracle::{f32_bytes, load_kv, poison, prefill, reset, sha, tokens};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};
use std::io::Write;

/// `(name, max_seq, [(first position, last position)])`; each segment prefills
/// `first` rows and decodes `first..=last`.
const CASES: &[(&str, usize, &[(usize, usize)])] = &[
    ("c2053", 2053, &[(1023, 1025), (2050, 2052)]),
    ("c4100", 4100, &[(1023, 1025), (4098, 4099)]),
    ("c8200", 8200, &[(8191, 8193), (8197, 8199)]),
];

fn hex(d: impl AsRef<[u8]>) -> String {
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn state_digest(b: &Inkling2Bundle, gpu: &Gpu) -> String {
    let gs = b.gpu_state.as_ref().unwrap();
    let mut kv = Vec::new();
    let mut conv = Vec::new();
    let mut tags = Vec::new();
    for v in 0..gs.k_cache.len() {
        let mut h = Sha256::new();
        for pl in gs.k_cache[v].iter().chain(gs.v_cache[v].iter()) {
            h.update(gpu.download_raw_bytes(pl).expect("plane"));
        }
        kv.push(format!("\"{}\"", &hex(h.finalize())[..16]));
        conv.push(format!(
            "\"{}\"",
            &sha(&gpu.download_raw_bytes(&gs.conv[v]).expect("conv"))[..16]
        ));
        let mut th = Sha256::new();
        for t in &gs.visit_pos_tags[v] {
            th.update(t.to_le_bytes());
        }
        tags.push(format!("\"{}\"", &hex(th.finalize())[..16]));
    }
    format!(
        "\"kv\":[{}],\"conv\":[{}],\"tags\":[{}],\"caps\":{:?},\"seq_pos\":{}",
        kv.join(","),
        conv.join(","),
        tags.join(","),
        gs.visit_cap,
        gs.seq_pos
    )
}

fn banks_digest(b: &Inkling2Bundle, gpu: &Gpu) -> String {
    let gs = b.gpu_state.as_ref().unwrap();
    let a = gs.decode_arena.as_ref().expect("arena");
    let parts: Vec<String> = a
        .named_tensors()
        .into_iter()
        .map(|(n, t)| {
            format!(
                "\"{n}\":\"{}\"",
                &sha(&gpu.download_raw_bytes(t).expect("bank"))[..16]
            )
        })
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn poison_planes(b: &Inkling2Bundle, gpu: &Gpu, salt: i32) {
    let gs = b.gpu_state.as_ref().unwrap();
    for v in 0..gs.k_cache.len() {
        for pl in gs.k_cache[v].iter().chain(gs.v_cache[v].iter()) {
            gpu.memset_stream_ordered(&pl.buf, 0xA5 ^ salt, pl.buf.size())
                .expect("poison plane");
        }
    }
}

/// Positive controls (`INKLING2_STATE_PLANT`, frozen arm only; the in-binary stock == frozen
/// check and the cross-binary comparison must both fail): `conv` flips a high exponent bit of a
/// surviving conv history tap; `guard` writes one byte into a K ring row no step of the
/// segment has written (the untouched-guard digest).
fn plant(b: &Inkling2Bundle, gpu: &Gpu, last: usize, max_seq: usize) {
    let Ok(kind) = std::env::var("INKLING2_STATE_PLANT") else {
        return;
    };
    let gs = b.gpu_state.as_ref().unwrap();
    match kind.as_str() {
        "conv" => {
            let mut bytes = gpu.download_raw_bytes(&gs.conv[20]).unwrap();
            bytes[6656 * 4 + 5 * 4 + 3] ^= 0x20;
            gpu.memcpy_htod_auto(&gs.conv[20].buf, &bytes).unwrap();
        }
        "guard" => {
            let Some(v) = (0..gs.k_cache.len()).find(|&v| gs.visit_rows[v] == max_seq) else {
                return;
            };
            if last + 1 >= max_seq {
                return;
            }
            let pl = &gs.k_cache[v][0];
            let row = pl.buf.size() / max_seq;
            let view = pl.buf.byte_view((last + 1) * row, 16);
            gpu.memset_stream_ordered(&view, 0x11, 16).unwrap();
        }
        other => panic!("INKLING2_STATE_PLANT {other}"),
    }
}

fn run_codec(codec: Inkling2KvCodec, out: &mut std::fs::File, cases: &[String]) {
    let mut gpu = Gpu::init().expect("gpu");
    for &(name, max_seq, segs) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_kv(&mut gpu, max_seq, codec);
        let toks = tokens(max_seq + 16);
        let mut lines: Vec<(String, usize, String)> = Vec::new();
        let mut salt = 0u32;
        for arm in ["stock", "frozen"] {
            for &(first, last) in segs {
                reset(&mut b, &mut gpu);
                poison_planes(&b, &gpu, 0);
                prefill(&mut b, &mut gpu, &toks[..first]);
                eprintln!("{name} {arm} segment {first}..={last}");
                if arm == "frozen" {
                    plant(&b, &gpu, last, max_seq);
                }
                for pos in first..=last {
                    let logits = if arm == "stock" {
                        forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).expect("stock")
                    } else {
                        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
                        salt += 1;
                        poison(&mut b, &mut gpu, salt);
                        let mut l = Vec::new();
                        forward_decode_frozen(&mut b, &mut gpu, toks[pos], pos, &mut l)
                            .expect("frozen");
                        l
                    };
                    let banks = if arm == "frozen" {
                        banks_digest(&b, &gpu)
                    } else {
                        "null".into()
                    };
                    let line = format!(
                        "{{\"case\":\"{name}\",\"codec\":\"{codec:?}\",\"arm\":\"{arm}\",\"pos\":{pos},\"logits\":\"{}\",{},\"banks\":{banks}}}",
                        sha(f32_bytes(&logits)),
                        state_digest(&b, &gpu)
                    );
                    writeln!(out, "{line}").unwrap();
                    lines.push((arm.into(), pos, line));
                }
                if last + 1 == max_seq {
                    // Over capacity: refused by the plan and by both decodes, state untouched.
                    let before = state_digest(&b, &gpu);
                    let e1 = plan_decode_step(&b, &gpu, max_seq).expect_err("plan past the cap");
                    let e2 = forward_decode_gpu(&mut b, &mut gpu, toks[max_seq], max_seq)
                        .expect_err("stock past the cap");
                    let mut l = Vec::new();
                    let e3 =
                        forward_decode_frozen(&mut b, &mut gpu, toks[max_seq], max_seq, &mut l)
                            .expect_err("frozen past the cap");
                    let after = state_digest(&b, &gpu);
                    assert_eq!(before, after, "{name} {arm}: a refusal touched the state");
                    writeln!(
                        out,
                        "{{\"case\":\"{name}\",\"codec\":\"{codec:?}\",\"arm\":\"{arm}\",\"refuse\":{max_seq},\"plan\":{e1:?},\"stock\":{e2:?},\"frozen\":{e3:?},\"state_unchanged\":true}}"
                    )
                    .unwrap();
                    eprintln!("  refused {max_seq}: {e1} | {e2} | {e3}");
                }
            }
        }
        // Stock and frozen post-states are the same, bit for bit (logits, planes,
        // conv, tags, cursors); the frozen line only adds the banks.
        let strip = |l: &str| -> String {
            let (head, rest) = l.split_once("\"logits\"").unwrap();
            let rest = rest.split_once(",\"banks\"").unwrap().0;
            let head = head
                .replace("\"arm\":\"stock\",", "")
                .replace("\"arm\":\"frozen\",", "");
            format!("{head}{rest}")
        };
        for (arm, pos, line) in lines.iter().filter(|l| l.0 == "stock") {
            let f = lines
                .iter()
                .find(|l| l.0 == "frozen" && l.1 == *pos)
                .unwrap_or_else(|| panic!("{arm} {pos}: no frozen line"));
            assert_eq!(
                strip(line),
                strip(&f.2),
                "{name} pos {pos}: stock vs frozen post-state"
            );
        }
        eprintln!("glue_state_hw {name} {codec:?}: stock == frozen at every step");
        // Weight slabs are released only by a drain (a 24 GiB card cannot hold a second copy).
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn glue_state_digest() {
    let path = std::env::var("INKLING2_STATE_OUT").expect("INKLING2_STATE_OUT");
    // Old-stock arm of the EXPERT-M1 oracle: the same binary with the product expert selector forced
    // off (test-only hook; the incumbent expert kernel runs everywhere).
    if std::env::var("INKLING2_EXPERT_M1_OFF").as_deref() == Ok("1") {
        rdna_compute::moe_grouped_qt44_iu4::expert_m1::lab_force_off(true);
    }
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
    let mut out = std::fs::File::create(path).expect("out file");
    run_codec(codec, &mut out, &cases);
}
