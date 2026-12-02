// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Full-state digest of the stock EAGER routes the transactional-cursor change touches that
//! `glue_state_hw` (blocked one-row decode) does not reach: the scalar one-row decode
//! (`forward_token_gpu`), row-exact per-row prefill and blocked chunked prefill, across the SWA ring
//! wrap (position 1024). Uses the public API only, so the SAME file builds against the pre-change
//! tree and the new tip; the comparison is `diff` of the two JSONL files.
//!
//! After every call one line records the sha256 of the logits, of every visit's WHOLE K and V planes
//! (poisoned with a fixed pattern before every segment, so a stray write anywhere is a diff), of every
//! conv history, the ring tags, the visit cursors and `seq_pos`.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_GRAPH=0 INKLING2_KV=f16|q8 \
//!   INKLING2_STATE_OUT=/path/out.jsonl \
//!   cargo test --release -p hipfire-arch-inkling2 --test eager_tx_digest_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact eager_tx_digest
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_prefill_gpu_with, forward_token_gpu, Inkling2KvCodec,
    PrefillLogits, PrefillMode,
};
use oracle::{f32_bytes, load_kv, prefill, reset, sha, tokens};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};
use std::io::Write;

const MAX_SEQ: usize = 2053;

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

fn poison_planes(b: &Inkling2Bundle, gpu: &Gpu) {
    let gs = b.gpu_state.as_ref().unwrap();
    for v in 0..gs.k_cache.len() {
        for pl in gs.k_cache[v].iter().chain(gs.v_cache[v].iter()) {
            gpu.memset_stream_ordered(&pl.buf, 0xA5, pl.buf.size())
                .expect("poison plane");
        }
    }
}

fn record(
    out: &mut std::fs::File,
    b: &Inkling2Bundle,
    gpu: &Gpu,
    codec: Inkling2KvCodec,
    seg: &str,
    pos: usize,
    logits: &[f32],
) {
    writeln!(
        out,
        "{{\"codec\":\"{codec:?}\",\"seg\":\"{seg}\",\"pos\":{pos},\"logits\":\"{}\",{}}}",
        sha(f32_bytes(logits)),
        state_digest(b, gpu)
    )
    .unwrap();
    eprintln!("  {seg} pos {pos}");
}

fn start(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], prefix: usize) {
    reset(b, gpu);
    poison_planes(b, gpu);
    prefill(b, gpu, &toks[..prefix]);
}

fn prefill_call(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    toks: &[u32],
    pos0: usize,
    n: usize,
    mode: PrefillMode,
    block: usize,
) -> Vec<f32> {
    let routes = b.gpu_state.as_ref().unwrap().prefill_routes;
    let mut l = Vec::new();
    forward_prefill_gpu_with(
        b,
        gpu,
        &toks[pos0..pos0 + n],
        pos0,
        PrefillLogits::Last(&mut l),
        mode,
        routes,
        block,
        None,
    )
    .expect("prefill call");
    l
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn eager_tx_digest() {
    let path = std::env::var("INKLING2_STATE_OUT").expect("INKLING2_STATE_OUT");
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let mut out = std::fs::File::create(path).expect("out file");
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load_kv(&mut gpu, MAX_SEQ, codec);
    let toks = tokens(MAX_SEQ + 16);
    let scalar_ok = !codec.is_q8() || b.gpu_state.as_ref().unwrap().attn_fa2;

    // A: blocked one-row decode across the ring wrap.
    start(&mut b, &mut gpu, &toks, 1020);
    for pos in 1020..=1027 {
        let l = forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).expect("decode");
        record(&mut out, &b, &gpu, codec, "decode", pos, &l);
    }
    if scalar_ok {
        // B: scalar one-row decode across the ring wrap.
        start(&mut b, &mut gpu, &toks, 1020);
        for pos in 1020..=1027 {
            let l = forward_token_gpu(&mut b, &mut gpu, toks[pos], pos).expect("scalar");
            record(&mut out, &b, &gpu, codec, "scalar", pos, &l);
        }
        // C: row-exact per-row prefill, two calls (blocks of 8, then a block of 16).
        start(&mut b, &mut gpu, &toks, 1016);
        let l = prefill_call(&mut b, &mut gpu, &toks, 1016, 40, PrefillMode::ROW_EXACT, 8);
        record(&mut out, &b, &gpu, codec, "row_exact_40", 1055, &l);
        let l = prefill_call(
            &mut b,
            &mut gpu,
            &toks,
            1056,
            24,
            PrefillMode::ROW_EXACT,
            16,
        );
        record(&mut out, &b, &gpu, codec, "row_exact_24", 1079, &l);
    }
    // D: blocked chunked prefill, then decode.
    start(&mut b, &mut gpu, &toks, 1016);
    let l = prefill_call(&mut b, &mut gpu, &toks, 1016, 64, PrefillMode::BLOCKED, 16);
    record(&mut out, &b, &gpu, codec, "blocked_64", 1079, &l);
    for pos in 1080..=1082 {
        let l = forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).expect("decode");
        record(&mut out, &b, &gpu, codec, "decode_after_blocked", pos, &l);
    }
    eprintln!("eager_tx_digest {codec:?}: done (scalar/row-exact routes {scalar_ok})");
    if let Some(gs) = b.gpu_state.take() {
        gs.free_gpu(&mut gpu);
    }
    if let Some(gw) = b.gpu_weights.take() {
        gw.free_gpu(&mut gpu);
    }
    gpu.drain_pool();
}
