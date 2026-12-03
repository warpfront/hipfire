// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Native qt49 (MQ3G256V2) EXPERT-M1 gate/up product bind and launch census (exact gfx1100, gfx1201 and
//! gfx1151), the qt49 twin of `expert_m1_bind_hw`: on a 3-bit-GU artifact (qt49 routed gate/up, qt44 down) the
//! one-row gate/up twin `moe_grouped_qt49_a8_sym_m1_gu` must be selected for EVERY gate/up launch of a decode
//! step (48 per step: 24 layers x 2 visits), outside an owned-decode scope as well. On gfx1100 / gfx1201 the
//! qt44 one-row down twin `moe_grouped_qt44_a8_sym_m1_down` binds every down launch (48), with no launch of the
//! qt44 gate/up twin, of any grouped `(nt, rf)` incumbent entry, or of any other qt44 / qt49 expert kernel. On
//! gfx1151 the qt44 twin binds only inside an owned scope, so the 48 down launches (and the gate/up launches of
//! any non-qt49 layer) run the grouped `moe_grouped_qt44_a8_sym_gfx11_nt4r1` entry and no qt44 twin is bound.
//! Two proofs per step:
//!
//! * the selectors' counters (`expert_m1_qt49::bound_count`, `expert_m1::bound_counts`) over ctx128 / ctx2048 on
//!   both eager bodies (`forward_decode_gpu`, the stock body, and `forward_decode_frozen`, the body the Redline
//!   tape records);
//! * the launch census of one frozen step recorded by the replay layer's G0 observation (the exact launches the
//!   retained PM4 tape is prepared from): the symbol counts, the total launch count (the arch's frozen-body
//!   census, unchanged by the swap) and the absence of every other expert symbol.
//!
//! The logits SHA-256 of every step is printed (`QT49-DIGEST <body> ctx<N> step<i> <sha>`), and appended to the
//! file named by `INKLING2_QT49_DIGEST_OUT` when set, so a run on the emulation twin of the same artifact (the
//! 3-bit codes stored in qt44; same `d`) can be diffed against it: native and emulation are bitwise equal.
//!
//! `INKLING2_QT49_VISITS` (default 48) is the number of qt49 gate/up visits the artifact is expected to carry
//! (0 for the emulation twin: the counters then expect the qt44 gate/up twin instead).
//!
//! ```sh
//! INKLING2_MQ4=.../GU3.hfq HIPFIRE_GRAPH=0 \
//!   cargo test --release -p hipfire-arch-inkling2 --test expert_m1_qt49_bind_hw -- \
//!   --ignored --nocapture --test-threads=1
//! ```

use std::collections::BTreeMap;
use std::io::Write;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{forward_decode_frozen, forward_decode_gpu, plan_decode_step};
use rdna_compute::moe_grouped_qt44_iu4::expert_m1;
use rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49;
use rdna_compute::{DType, Gpu};

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;
use oracle::{expect_nodes, f32_bytes, load, prefill, reset, sha, tokens};

/// Expert launches per decode step per site: 24 layers x 2 visits each.
const PER_STEP: u64 = 48;

const QT49_GU: &str = "moe_grouped_qt49_a8_sym_m1_gu";
const QT44_GU: &str = "moe_grouped_qt44_a8_sym_m1_gu";
const QT44_DOWN: &str = "moe_grouped_qt44_a8_sym_m1_down";
const QT44_NT4R1: &str = "moe_grouped_qt44_a8_sym_gfx11_nt4r1";

/// Visits of one step whose layer's gate_up experts are qt49.
fn qt49_visits(b: &Inkling2Bundle) -> u64 {
    let gw = b.gpu_weights.as_ref().expect("gpu weights");
    b.config
        .loop_cfg
        .visit_schedule()
        .into_iter()
        .filter(|&il| {
            gw.layers[il]
                .xts
                .as_ref()
                .is_some_and(|x| x.gu_dtype == DType::MQ3G256V2)
        })
        .count() as u64
}

fn digest_line(body: &str, ctx: usize, step: usize, logits: &[f32]) {
    let line = format!(
        "QT49-DIGEST {body} ctx{ctx} step{step} {}",
        sha(f32_bytes(logits))
    );
    eprintln!("{line}");
    if let Some(path) = std::env::var_os("INKLING2_QT49_DIGEST_OUT") {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("digest file");
        writeln!(f, "{line}").expect("digest write");
    }
}

#[test]
#[ignore = "needs the 3-bit-GU artifact (native qt49 gate/up) on a gfx1100, gfx1201 or gfx1151 card"]
fn qt49_gate_up_binds_the_native_one_row_twin_and_down_stays_qt44() {
    let mut gpu = Gpu::init().expect("gpu");
    if !(gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1201() || gpu.arch_caps.is_gfx1151()) {
        eprintln!(
            "expert_m1_qt49_bind_hw: {} is not exact gfx1100 / gfx1201 / gfx1151, skipped",
            gpu.arch
        );
        return;
    }
    // The qt44 one-row twin binds on gfx1100 / gfx1201 only; outside an owned scope gfx1151 runs `nt4r1`.
    let qt44_twin = !gpu.arch_caps.is_gfx1151();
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
    let want49: u64 = std::env::var("INKLING2_QT49_VISITS")
        .ok()
        .map_or(PER_STEP, |v| v.parse().expect("INKLING2_QT49_VISITS"));
    let got49 = qt49_visits(&b);
    assert_eq!(got49, want49, "qt49 gate/up visits of the artifact");
    let toks = tokens(max_seq + 16);
    for (ctx, steps) in [(128usize, 8usize), (2048, 8)] {
        for (name, frozen) in [("stock", false), ("frozen", true)] {
            reset(&mut b, &mut gpu);
            prefill(&mut b, &mut gpu, &toks[..ctx]);
            let run = |b: &mut Inkling2Bundle, gpu: &mut Gpu, pos: usize| -> Vec<f32> {
                if frozen {
                    let mut l = Vec::new();
                    forward_decode_frozen(b, gpu, toks[pos], pos, &mut l).expect("frozen decode");
                    l
                } else {
                    forward_decode_gpu(b, gpu, toks[pos], pos).expect("stock decode")
                }
            };
            // The first step loads every module (and the retained-body warm token): not counted.
            let l0 = run(&mut b, &mut gpu, ctx);
            digest_line(name, ctx, 0, &l0);
            for i in 1..=steps {
                expert_m1::reset_bound();
                expert_m1_qt49::reset_bound();
                let l = run(&mut b, &mut gpu, ctx + i);
                digest_line(name, ctx, i, &l);
                assert_eq!(
                    expert_m1_qt49::bound_count(),
                    want49,
                    "{name} body, ctx {ctx}, step {i}: qt49 gate/up launches must all bind the qt49 one-row twin"
                );
                assert_eq!(
                    expert_m1::bound_counts(),
                    if qt44_twin {
                        [PER_STEP - want49, PER_STEP]
                    } else {
                        [0, 0]
                    },
                    "{name} body, ctx {ctx}, step {i}: qt44 gate/up (non-qt49 layers) and every down bind the qt44 one-row twins (gfx1151: none)"
                );
            }
            eprintln!(
                "expert_m1_qt49_bind_hw: {name} ctx{ctx}: {steps} steps x (qt49 gu {want49}, qt44 gu {}, qt44 down {PER_STEP}) {}",
                PER_STEP - want49,
                if qt44_twin {
                    "bound, 0 fallbacks"
                } else {
                    "(qt44 on nt4r1, qt49 gu bound)"
                }
            );
        }
    }

    // The launch census of one frozen step (the launches the retained PM4 tape is prepared from).
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..186]);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, toks[186], 186, &mut l).expect("warm"); // resolves every module
    let _plan = plan_decode_step(&b, &gpu, 187).expect("plan");
    gpu.replay.begin_g0_observation().expect("g0 observation");
    forward_decode_frozen(&mut b, &mut gpu, toks[187], 187, &mut l).expect("observed step");
    let seen = gpu
        .replay
        .finish_g0_observation()
        .expect("finish observation");
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for rec in &seen {
        *names.entry(rec.kernel.as_str()).or_default() += 1;
    }
    eprintln!(
        "frozen census on {}: {} launches, {} distinct symbols",
        gpu.arch,
        seen.len(),
        names.len()
    );
    for (k, n) in &names {
        eprintln!("QT49-CENSUS {n:5} x {k}");
    }
    assert_eq!(seen.len(), expect_nodes(&gpu), "frozen body launch census");
    assert_eq!(
        names.get(QT49_GU).copied().unwrap_or(0) as u64,
        want49,
        "qt49 gate/up launches per step"
    );
    if qt44_twin {
        assert_eq!(
            names.get(QT44_GU).copied().unwrap_or(0) as u64,
            PER_STEP - want49,
            "qt44 gate/up launches per step"
        );
        assert_eq!(
            names.get(QT44_DOWN),
            Some(&(PER_STEP as usize)),
            "down stays qt44"
        );
    } else {
        assert_eq!(
            names.get(QT44_GU),
            None,
            "no qt44 twin outside an owned scope"
        );
        assert_eq!(
            names.get(QT44_DOWN),
            None,
            "no qt44 twin outside an owned scope"
        );
        assert_eq!(
            names.get(QT44_NT4R1).copied().unwrap_or(0) as u64,
            PER_STEP - want49 + PER_STEP,
            "qt44 gate/up (non-qt49 layers) and down launches per step on the grouped entry"
        );
    }
    let experts: Vec<&&str> = names
        .keys()
        .filter(|k| k.starts_with("moe_grouped_qt4"))
        .collect();
    for k in &experts {
        assert!(
            [QT49_GU, QT44_GU, QT44_DOWN].contains(*k) || (!qt44_twin && **k == QT44_NT4R1),
            "unexpected expert symbol {k}: every qt49 gate/up launch is the one-row M1 twin (qt44 launches the twin, or on gfx1151 nt4r1)"
        );
    }
}
