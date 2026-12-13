// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! AR guard for the served one-row decode (`forward_plain_ar_gpu`, the product
//! default: retained PM4 on gfx1201 / gfx1100, eager on gfx1151) on the
//! typed-XTS artifact. Standalone and API-stable, so the same file runs against
//! two builds of the crate and the printed digests and launch counts are
//! compared across them.
//!
//! For ctx 128 and 2048: blocked prefill of an LCG prompt (the load's own
//! partition, last-row logits), then 64 greedy steps through the wrapper. Prints
//! the SHA-256 of the prefill last row and of every decode step's logits, the
//! route of every step, and the host launches per step (hipLaunchKernel and
//! hipGraphLaunch counters, memory-effect launches) over the steady steps.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq \
//!   cargo test --release -p hipfire-arch-inkling2 --test ar_served_digest_hw -- \
//!   --ignored --nocapture --test-threads=1
//! ```
//! No `HIPFIRE_GRAPH*` / `HIPFIRE_AR_GRAPH*` kill switch may be set. The route
//! each step took is printed: set `HIPFIRE_REPLAY_BACKEND=redline
//! HIPFIRE_REPLAY_TRANSPORT=pm4` for the retained PM4 route (gfx1201 / gfx1100).

use hip_bridge::{launch_counters, memory_effects};
use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::gpu::{upload, Inkling2KvCodec};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_plain_ar_gpu, forward_prefill_gpu, serve_stats, PrefillLogits,
};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};

const STEPS: usize = 64;
const MAX_SEQ: usize = 2304;

fn tokens(n: usize) -> Vec<u32> {
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 199_000) as u32 + 100
        })
        .collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .map_or(0, |(i, _)| i as u32)
}

fn sha(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_bits().to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151; no graph kill switch"]
fn ar_served_digest() {
    for (k, v) in std::env::vars() {
        assert!(
            !(k.starts_with("HIPFIRE_GRAPH") || k.starts_with("HIPFIRE_AR_GRAPH")),
            "{k}={v} is set: the product default is under test"
        );
    }
    let mut gpu = Gpu::init().expect("gpu");
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, &mut gpu, MAX_SEQ, Inkling2KvCodec::F16).expect("upload");
    let mut b = Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    };
    let toks = tokens(2048);
    for ctx in [128usize, 2048] {
        // Two passes: the first warms every route (PM4 warm + record), the
        // second is the measured steady pass. Both must produce one digest.
        let mut digests = Vec::new();
        for pass in 0..2 {
            b.state.seq_pos = 0;
            b.gpu_state
                .as_mut()
                .unwrap()
                .reset_session_state(&mut gpu)
                .expect("reset");
            let mut last = Vec::new();
            forward_prefill_gpu(
                &mut b,
                &mut gpu,
                &toks[..ctx],
                0,
                PrefillLogits::Last(&mut last),
            )
            .expect("prefill");
            let pre = sha(&last);
            let mut tok = argmax(&last);
            let mut h = Sha256::new();
            let mut ids = Vec::new();
            let mut routes: Vec<String> = Vec::new();
            let mut per_step: Vec<[u64; 3]> = Vec::new();
            for i in 0..STEPS {
                let pos = ctx + i;
                let mut l = Vec::new();
                launch_counters::reset();
                let fx0 = memory_effects::snapshot();
                forward_plain_ar_gpu(&mut b, &mut gpu, tok, pos, &mut l).expect("served step");
                let fx = memory_effects::snapshot().since(fx0);
                per_step.push([
                    launch_counters::launch_kernel::count() as u64,
                    launch_counters::graph_launch::count() as u64,
                    fx.launches as u64,
                ]);
                for x in &l {
                    h.update(x.to_bits().to_le_bytes());
                }
                ids.push(tok);
                tok = argmax(&l);
                routes.push(format!(
                    "{:?}",
                    serve_stats(&b).and_then(|s| s.last_route).expect("route")
                ));
            }
            let dec = format!("{:x}", h.finalize());
            let mut census: Vec<(String, usize)> = Vec::new();
            for r in &routes {
                match census.iter_mut().find(|(n, _)| n == r) {
                    Some(e) => e.1 += 1,
                    None => census.push((r.clone(), 1)),
                }
            }
            let steady = &per_step[STEPS / 2..];
            let rng = |j: usize| {
                (
                    steady.iter().map(|s| s[j]).min().unwrap(),
                    steady.iter().map(|s| s[j]).max().unwrap(),
                )
            };
            let (k, g, f) = (rng(0), rng(1), rng(2));
            println!(
                "AR_DIGEST card={} ctx={ctx} pass={pass} prefill_sha={pre} decode_sha={dec} ids_sha={}",
                gpu.arch,
                sha(&ids.iter().map(|&x| x as f32).collect::<Vec<_>>())
            );
            println!(
                "AR_LAUNCHES card={} ctx={ctx} pass={pass} steady steps {}..{STEPS}: hipLaunchKernel/step {}..{} hipGraphLaunch/step {}..{} memfx_launches/step {}..{}; all-step totals {} / {} / {}",
                gpu.arch,
                STEPS / 2,
                k.0,
                k.1,
                g.0,
                g.1,
                f.0,
                f.1,
                per_step.iter().map(|s| s[0]).sum::<u64>(),
                per_step.iter().map(|s| s[1]).sum::<u64>(),
                per_step.iter().map(|s| s[2]).sum::<u64>(),
            );
            println!(
                "AR_ROUTES card={} ctx={ctx} pass={pass} {census:?}",
                gpu.arch
            );
            digests.push((pre, dec));
        }
        println!(
            "AR_PASSES_EQUAL card={} ctx={ctx} {}",
            gpu.arch,
            digests[0] == digests[1]
        );
    }
}
