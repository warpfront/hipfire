// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4a served parity: greedy and explicit-seed sampled token streams through the served one-row wrapper
//! (`forward_plain_ar_gpu`, the product default: eager on gfx1151) with the gfx1151 mix PM family bound
//! (`HIPFIRE_INKLING2_MIX_PM=1`) or not. Run it twice, once per arm, as two fresh processes and diff the
//! printed `SERVED_*` lines: token ids and the SHA-256 of every step's logits must be byte-identical
//! (`ar_served_digest_hw` carries the greedy digests of the same wrapper; this adds seeded sampling).
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_GRAPH=0 [HIPFIRE_INKLING2_MIX_PM=1] \
//!   cargo test --release -p hipfire-arch-inkling2 --test mix_pm_served_hw -- --ignored --nocapture
//! ```

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::gpu::{upload, Inkling2KvCodec};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{forward_plain_ar_gpu, forward_prefill_gpu, PrefillLogits};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::sample_top_k_p_with_state;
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

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact on gfx1151"]
fn served_greedy_and_seeded_streams() {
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
    let bound = gpu.inkling2_mix_pm_bound();
    println!("SERVED_ARM card={} mix_pm_bound={bound}", gpu.arch);
    let toks = tokens(2048);
    // (label, seed): seed 0 = greedy argmax; otherwise temperature 0.8, top-p 0.95, top-k 20 from `seed`.
    for (label, seed) in [("greedy", 0u32), ("seed1", 1), ("seedC0FFEE", 0x00c0_ffee)] {
        for ctx in [128usize, 2048] {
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
            let mut state = seed;
            let pick = |l: &[f32], st: &mut u32| -> u32 {
                if seed == 0 {
                    argmax(l)
                } else {
                    sample_top_k_p_with_state(l, 0.8, 0.95, Some(20), None, st)
                }
            };
            let mut tok = pick(&last, &mut state);
            let (mut h, mut ids) = (Sha256::new(), Vec::new());
            for i in 0..STEPS {
                let mut l = Vec::new();
                forward_plain_ar_gpu(&mut b, &mut gpu, tok, ctx + i, &mut l).expect("served step");
                for x in &l {
                    h.update(x.to_bits().to_le_bytes());
                }
                ids.push(tok);
                tok = pick(&l, &mut state);
            }
            println!(
                "SERVED_STREAM {label} ctx={ctx} logits_sha={:x} ids={ids:?}",
                h.finalize()
            );
        }
    }
}
