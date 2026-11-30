// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! EXPERT-M1 product bind count (exact gfx1100 and gfx1201): the one-row expert twin
//! `moe_grouped_qt44_a8_sym_m1` must be selected for EVERY expert launch of a decode step, 96 per step
//! (48 gate/up + 48 down), with zero silent fallbacks to the incumbent `moe_grouped_qt44_a8_sym_gfx11_*` / `_gfx1201_*`.
//! The selector counts each launch it binds (`expert_m1::bound_counts`); the test decodes at ctx128 and
//! ctx2048 on both eager bodies (`forward_decode_gpu`, the stock body, and `forward_decode_frozen`, the
//! body Redline records) and asserts the per-step delta is exactly `[48, 48]`. Counts only, no timing.
//! Any other architecture skips: the selector is exact gfx1100 / gfx1201.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   cargo test --release -p hipfire-arch-inkling2 --test expert_m1_bind_hw -- \
//!   --ignored --nocapture --test-threads=1
//! ```

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{forward_decode_frozen, forward_decode_gpu};
use rdna_compute::moe_grouped_qt44_iu4::expert_m1;
use rdna_compute::Gpu;

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;
use oracle::{load, prefill, reset, tokens};

/// Gate/up and down expert launches per decode step: 24 layers x 2 visits each.
const PER_STEP: [u64; 2] = [48, 48];

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 or gfx1201 card"]
fn product_selector_binds_every_expert_launch_at_ctx128_and_ctx2048() {
    let mut gpu = Gpu::init().expect("gpu");
    if !(gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1201()) {
        eprintln!(
            "expert_m1_bind_hw: {} is not exact gfx1100 / gfx1201, skipped",
            gpu.arch
        );
        return;
    }
    let max_seq = 2112;
    let mut b = load(&mut gpu, max_seq);
    let cap = b
        .gpu_weights
        .as_ref()
        .and_then(|g| g.xts_route_capability())
        .expect("typed-XTS load");
    assert!(
        cap.n_layers > 0 && cap.expert_symmetric_layers == cap.n_layers,
        "the load must attest experts_symmetric on every layer"
    );
    let toks = tokens(max_seq + 16);
    for (ctx, steps) in [(128usize, 8usize), (2048, 8)] {
        for (name, frozen) in [("stock", false), ("frozen", true)] {
            reset(&mut b, &mut gpu);
            prefill(&mut b, &mut gpu, &toks[..ctx]);
            let run = |b: &mut Inkling2Bundle, gpu: &mut Gpu, pos: usize| {
                if frozen {
                    let mut l = Vec::new();
                    forward_decode_frozen(b, gpu, toks[pos], pos, &mut l).expect("frozen decode");
                } else {
                    forward_decode_gpu(b, gpu, toks[pos], pos).expect("stock decode");
                }
            };
            // The first step loads every module (and the retained-body warm token): not counted.
            run(&mut b, &mut gpu, ctx);
            for i in 1..=steps {
                expert_m1::reset_bound();
                run(&mut b, &mut gpu, ctx + i);
                assert_eq!(
                    expert_m1::bound_counts(),
                    PER_STEP,
                    "{name} body, ctx {ctx}, step {i}: the product selector must bind all 96 expert launches"
                );
            }
            eprintln!("expert_m1_bind_hw: {name} ctx{ctx}: {steps} steps x {PER_STEP:?} bound, 0 fallbacks");
        }
    }
}
