// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Blocked-prefill expert-producer digest oracle (gfx1201, typed-XTS artifact, A8 routes).
//!
//! The same prompts are prefilled and a few eager decode steps follow; after the prefill and after every
//! decode step a JSONL line records
//!
//! * the sha256 of the full unpadded-vocab logits (`to_bits`),
//! * the sha256 of every visit's WHOLE K and V planes (both codecs, opaque bytes, the planes poisoned with a
//!   fixed pattern before the prefill),
//! * the sha256 of every visit's F32 conv history, the ring tags, the visit caps and `seq_pos`,
//! * after the prefill, the sha256 of the whole A8 sidecar scratch (the last visit's down sidecar plus the
//!   remnants of the earlier gate/up and down sidecars: d, s and qs of every routed slot, pads included).
//!
//! The expert producers are byte-exact when two processes of the same binary, one with the producer
//! developer flags at their defaults and one with them off (`HIPFIRE_INK_PF_GU_V2=0 HIPFIRE_INK_PF_DN_V2=0`,
//! or one of the two), write identical files (`diff`). Prompt lengths cover the tile (16 rows per expert
//! group), one-row and short prompts (expert runs of 1, 15, 16, 17 rows follow from lengths 1..17 and the
//! router), the CTA token tile (128), the SWA window (1023/1024/1025) and a one-row tail chunk after a full
//! block.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   INKLING2_PROD_OUT=/path/out.jsonl INKLING2_KV=f16|q8 \
//!   cargo test --release -p hipfire-arch-inkling2 --test prefill_producers_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact prefill_producers_digest
//! ```
//! `INKLING2_PROD_PLANT=sidecar` flips one bit of the sidecar scratch's digest input after the prefill
//! (positive control: the cross-process diff must fail).

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_prefill_gpu, Inkling2KvCodec, PrefillLogits, PrefillRoutes,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{f32_bytes, reset, sha, tokens};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};
use std::io::Write;

/// `(name, log_floor override, log_alpha override, prompt lengths)`.
const CASES: &[(&str, Option<usize>, Option<f32>, &[usize])] = &[(
    "std",
    None,
    None,
    &[
        1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024,
        1025, 1100, 2047, 2048, 2049, 2300,
    ],
)];
const DECODE_STEPS: usize = 3;
const MAX_SEQ: usize = 4096;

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

fn load_floor(
    gpu: &mut Gpu,
    codec: Inkling2KvCodec,
    floor: Option<usize>,
    alpha: Option<f32>,
) -> Inkling2Bundle {
    assert_eq!(
        std::env::var("HIPFIRE_GRAPH").as_deref(),
        Ok("0"),
        "the oracle requires HIPFIRE_GRAPH=0"
    );
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let mut cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    if let Some(f) = floor {
        cfg.log_floor = f;
    }
    if let Some(a) = alpha {
        cfg.log_alpha = a;
    }
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, mut gs) = upload(&weights, &cfg, gpu, MAX_SEQ, codec).expect("upload");
    gs.prefill_routes = match std::env::var("INKLING2_ROUTES") {
        Ok(r) => PrefillRoutes::parse(&r).expect("INKLING2_ROUTES"),
        Err(_) => PrefillRoutes::parse("dense=a8,experts=a8").unwrap(),
    };
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

/// sha256 of the last visit's down sidecar: `[phys / 128][slots]` 136-byte blocks of the last chunk of an
/// `n`-token prompt (block rung 2048, 8 experts per token). `INKLING2_PROD_PLANT=sidecar` flips one byte of
/// the host copy.
fn sidecar_digest(gpu: &Gpu, n: usize) -> String {
    const PHYS_BLOCKS: usize = 1280 / 128;
    const BLOCK_BYTES: usize = 136;
    let last = if n % 2048 == 0 { 2048 } else { n % 2048 };
    let want = PHYS_BLOCKS * last * 8 * BLOCK_BYTES;
    let buf = gpu
        .scratch
        .int8_mmq_x_scratch
        .as_ref()
        .expect("sidecar scratch");
    assert!(gpu.scratch.int8_mmq_x_scratch_bytes.min(buf.size()) >= want);
    let mut host = vec![0u8; want];
    gpu.hip
        .memcpy_dtoh(&mut host, &buf.byte_view(0, want))
        .expect("sidecar download");
    if std::env::var("INKLING2_PROD_PLANT").as_deref() == Ok("sidecar") {
        host[1234] ^= 1;
    }
    sha(&host)[..16].to_string()
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 card"]
fn prefill_producers_digest() {
    let path = std::env::var("INKLING2_PROD_OUT").expect("INKLING2_PROD_OUT");
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let cases: Vec<String> = std::env::var("INKLING2_PROD_CASES")
        .unwrap_or_else(|_| "std".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let mut out = std::fs::File::create(path).expect("out file");
    let mut gpu = Gpu::init().expect("gpu");
    let toks = tokens(MAX_SEQ + 16);
    for &(name, floor, alpha, lens) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_floor(&mut gpu, codec, floor, alpha);
        for &n in lens {
            reset(&mut b, &mut gpu);
            poison_planes(&b, &gpu);
            let mut logits = Vec::new();
            forward_prefill_gpu(
                &mut b,
                &mut gpu,
                &toks[..n],
                0,
                PrefillLogits::Last(&mut logits),
            )
            .expect("prefill");
            let line = format!(
                "{{\"case\":\"{name}\",\"codec\":\"{codec:?}\",\"n\":{n},\"step\":\"prefill\",\"logits\":\"{}\",\"sidecar\":\"{}\",{}}}",
                sha(f32_bytes(&logits)),
                sidecar_digest(&gpu, n),
                state_digest(&b, &gpu)
            );
            writeln!(out, "{line}").unwrap();
            eprintln!("{name} n={n} prefill done");
            for s in 0..DECODE_STEPS {
                let pos = n + s;
                let l = forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).expect("decode");
                let line = format!(
                    "{{\"case\":\"{name}\",\"codec\":\"{codec:?}\",\"n\":{n},\"step\":{s},\"logits\":\"{}\",{}}}",
                    sha(f32_bytes(&l)),
                    state_digest(&b, &gpu)
                );
                writeln!(out, "{line}").unwrap();
            }
        }
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
}
