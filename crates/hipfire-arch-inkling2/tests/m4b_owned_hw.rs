// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3, packet B1 hardware smoke (exact gfx1100, lab): the owned whole-step decode program prepares and
//! admits on both KV codecs, every admitted token is one G4-admitted submit that retires and commits, and its
//! logits are bitwise the retained PM4 (R) replay's. The full gate-2 state oracle, the handover edges and the
//! plants are C1's.
//!
//! ```sh
//! # 1. prime: compile every module (incumbent warm + the owned objects) into the kernel cache
//! INKLING2_MQ4=... HIPFIRE_GRAPH=0 INKLING2_KV=f16 cargo test --features lab --test m4b_owned_hw -- --ignored --exact m4b_b1_prime
//! # 2. corpus: railgun-jit-corpus from-cache --arch gfx1100 --program inkling2-owned-decode-f16-gfx1100 --cache $HIPFIRE_KERNEL_CACHE --out DIR
//! # 3. one cell per process
//! M4B1_CORPUS=DIR M4B1_OUT=OUT INKLING2_CASES=c2053 INKLING2_KV=f16 ... --exact m4b_b1_cell
//! ```
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::recorded_tape_digest;
use hipfire_arch_inkling2::decode_serve::{
    install_owned_policy, owned_stats, serve_stats, set_lab_route_to_r,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::owned_program::set_corpus_dir;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_plain_ar_gpu, forward_prefill_gpu,
    Inkling2Bundle, Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{reset, tokens};
use rdna_compute::Gpu;
use serde_json::json;
use std::io::Write;

const CASES: &[(&str, usize)] = &[("c2053", 2053), ("c4100", 4100), ("c8200", 8200)];

fn codec() -> Inkling2KvCodec {
    match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    }
}

fn gpu() -> Gpu {
    // The ledger's provenance source: recording must be on before the first device allocation.
    hip_bridge::registry::enable_programmatic();
    Gpu::init().expect("gpu")
}

fn free(b: &mut Inkling2Bundle, gpu: &mut Gpu) {
    if let Some(gs) = b.gpu_state.take() {
        gs.free_gpu(gpu);
    }
    if let Some(gw) = b.gpu_weights.take() {
        gw.free_gpu(gpu);
    }
    gpu.drain_pool();
}

/// The oracle's loader without its `HIPFIRE_GRAPH=0` requirement: the serve route (the owned hook's home) is
/// killed by that switch.
fn load_kv(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Inkling2Bundle {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, codec).expect("upload");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Compile everything the owned program needs into the kernel cache (the corpus is built from it).
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 card"]
fn m4b_b1_prime() {
    let mut gpu = gpu();
    let mut b = load_kv(&mut gpu, 2053, codec());
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, tokens(4)[0], 0, &mut l).expect("incumbent warm");
    reset(&mut b, &mut gpu);
    gpu.owned_subst_register()
        .expect("register the owned objects");
    // The lowering's own copy / fill kernels: the corpus builder needs them in the hot cache.
    gpu.railgun_transport_digests()
        .expect("compile the railgun transport kernels");
    free(&mut b, &mut gpu);
}

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 card"]
fn m4b_b1_cell() {
    let out_dir = std::env::var("M4B1_OUT").expect("M4B1_OUT");
    let corpus = std::env::var("M4B1_CORPUS").expect("M4B1_CORPUS");
    let codec = codec();
    let cases: Vec<String> = std::env::var("INKLING2_CASES")
        .unwrap_or_else(|_| "c2053,c4100,c8200".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    // `off`: the incumbent policy (the Redline purity reference); default `on`.
    let policy_on = std::env::var("M4B1_POLICY").as_deref() != Ok("off");
    set_corpus_dir(corpus);
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH unset"
    );
    std::fs::create_dir_all(&out_dir).expect("out dir");
    let mut gpu = gpu();
    assert!(
        hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in(&gpu),
        "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4"
    );
    for &(name, max_seq) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_kv(&mut gpu, max_seq, codec);
        if policy_on {
            install_owned_policy(&mut b, OwnedDecodePolicy::TryQualifiedGfx1100).expect("policy");
        }
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        let toks = tokens(max_seq + 16);
        let mut out = std::fs::File::create(format!(
            "{out_dir}/b1-{}-{name}-{}.jsonl",
            if codec == Inkling2KvCodec::F16 {
                "f16"
            } else {
                "q8"
            },
            if policy_on { "on" } else { "off" }
        ))
        .expect("out file");
        let mut line = |v: serde_json::Value| writeln!(out, "{v}").expect("write");
        let mut logits = Vec::new();

        // The warm token of the load: the first step is R's eager warm (the owned program needs every module
        // resolved before it can collect the body); nothing is measured on it.
        reset(&mut b, &mut gpu);
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[0], 0, &mut logits).expect("warm token");
        reset(&mut b, &mut gpu);
        let base = owned_stats(&b).map(|s| s.counters);

        if policy_on {
            // Every bucket of the load: advance to its first key count, run two tokens.
            let buckets: Vec<_> = b
                .gpu_state
                .as_ref()
                .unwrap()
                .decode_arena
                .as_ref()
                .unwrap()
                .buckets()
                .to_vec();
            for bk in &buckets {
                let first = bk.lo as usize - 1;
                let seq = b.gpu_state.as_ref().unwrap().seq_pos;
                if first > seq {
                    forward_prefill_gpu(
                        &mut b,
                        &mut gpu,
                        &toks[seq..first],
                        seq,
                        PrefillLogits::None,
                    )
                    .expect("advance prefill");
                }
                for i in 0..2 {
                    let p = first + i;
                    if p + 1 > bk.hi as usize {
                        break;
                    }
                    forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut logits)
                        .unwrap_or_else(|e| panic!("owned token at {p}: {e}"));
                }
            }
            let s = owned_stats(&b).expect("owned stats");
            let (c, base) = (s.counters, base.expect("base counters"));
            let d = |a: u64, z: u64| a - z;
            let delta = (
                d(c.owned_steps, base.owned_steps),
                d(c.g4_admitted_steps, base.g4_admitted_steps),
                d(c.submits, base.submits),
                d(c.retired, base.retired),
                d(c.commits, base.commits),
                d(c.fallback_tokens, base.fallback_tokens),
            );
            line(json!({
                "cell": name, "codec": format!("{codec:?}"), "buckets": buckets.len(),
                "delta": {"owned_steps": delta.0, "g4_admitted_steps": delta.1, "submits": delta.2,
                          "retired": delta.3, "commits": delta.4, "fallback_tokens": delta.5,
                          "prepares": d(c.prepares, base.prepares), "sticky_hits": c.sticky_hits,
                          "resident_hits": d(c.resident_hits, base.resident_hits)},
                "first_decline": format!("{:?}", s.first_decline),
                "first_failure": format!("{:?}", s.first_failure),
                "clean": c.is_clean(),
            }));
            assert!(s.first_decline.is_none(), "declined: {:?}", s.first_decline);
            assert!(s.first_failure.is_none(), "failed: {:?}", s.first_failure);
            let want = 2 * buckets.len() as u64;
            assert_eq!(
                delta,
                (want, want, want, want, want, 0),
                "owned_steps == g4_admitted_steps == submits == retired == commits, fallback 0"
            );
            assert_eq!(
                d(c.prepares, base.prepares),
                buckets.len() as u64,
                "prepares == buckets entered"
            );
        }

        // Bitwise smoke: the owned chain against the retained PM4 replay chain over one short prefix.
        let prefix = 200usize;
        let chain = 4usize;
        let run_chain = |b: &mut Inkling2Bundle, gpu: &mut Gpu, to_r: bool| -> Vec<Vec<u32>> {
            reset(b, gpu);
            forward_prefill_gpu(b, gpu, &toks[..prefix], 0, PrefillLogits::None).expect("prefix");
            set_lab_route_to_r(b, to_r).expect("route");
            let mut rows = Vec::new();
            for i in 0..chain {
                let p = prefix + i;
                let mut l = Vec::new();
                forward_plain_ar_gpu(b, gpu, toks[p], p, &mut l)
                    .unwrap_or_else(|e| panic!("smoke token at {p} (R: {to_r}): {e}"));
                rows.push(bits(&l));
            }
            rows
        };
        let replays0 = serve_stats(&b).map_or(0, |s| s.pm4.replays);
        let r_rows = run_chain(&mut b, &mut gpu, true);
        let st = serve_stats(&b).expect("stats");
        let r_replays = st.pm4.replays - replays0;
        let tape = recorded_tape_digest(&gpu);
        line(
            json!({"smoke": "r_chain", "pm4_replays": r_replays, "pm4_nodes": st.pm4.nodes,
                    "command_dwords": st.pm4.command_dwords, "unique_symbols": st.pm4.unique_symbols,
                    "tape_digest": tape, "last_route": format!("{:?}", st.last_route)}),
        );
        assert!(
            r_replays >= (chain as u64 - 1),
            "R replayed {r_replays} of {chain}"
        );
        if policy_on {
            let o_rows = run_chain(&mut b, &mut gpu, false);
            let s = owned_stats(&b).unwrap();
            let mismatches: usize = o_rows
                .iter()
                .zip(&r_rows)
                .map(|(o, r)| o.iter().zip(r).filter(|(a, b)| a != b).count())
                .sum();
            line(
                json!({"smoke": "o_vs_r", "positions": chain, "words": chain * o_rows[0].len(),
                        "mismatched_words": mismatches, "owned_counters": format!("{:?}", s.counters)}),
            );
            assert_eq!(mismatches, 0, "owned vs R logits must be bitwise equal");
            // The R tape recorded before the owned chain is untouched by it.
            assert_eq!(
                tape,
                recorded_tape_digest(&gpu),
                "the R tape digest moved under the owned route"
            );
            assert!(s.first_failure.is_none() && s.first_decline.is_none());
        }
        free(&mut b, &mut gpu);
    }
}
