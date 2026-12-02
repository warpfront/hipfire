// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Halo slice-D hardware gate (exact gfx1151, lab): the owned body of one decode step on the live load.
//!
//! * `halo_owned_scope_binds_every_expert_launch`: collecting the frozen body inside the owned Halo scope
//!   (`owned_program::collect_body`, the plan sink, nothing executes) binds the EXPERT-M1 twin for every
//!   expert launch, 96 per step (48 gate/up + 48 down), with zero fallbacks to the incumbent `nt4r1`
//!   (`expert_m1::bound_counts` delta `[48, 48]`, no `nt4r1` symbol in the collected ops, 48 + 48 M1 symbols).
//!   The collected symbol multiset is the approved Halo census (1,024 F16 / 1,120 Q8 launches), with the one-row
//!   router projection bound to the PM router twin 48 times (`inkling2_router_f16_set_pm_gfx1151`, one launch
//!   per visit) and no `convert_f32_to_f16` / `gemm_mw16_set_wmma` launch. Counts only.
//!   On a 3-bit-GU artifact (native qt49 gate/up) the gate/up launches of the qt49 visits are the certified qt49
//!   twin `moe_grouped_qt49_a8_sym_m1_gu` (`expert_m1_qt49::bound_count`, the loader-keyed census
//!   `owned_program::census_with_gu_qt49`); down stays the qt44 twin and no `nt4r1` entry of either wire remains.
//! * `halo_owned_build_program_on_the_live_load`: `owned_program::build_program` over the same body with the
//!   live loader tables and slab provenance: census, facts, `author_program` and `seal_and_bind` on the
//!   registry-on load. Prints the program size or the refusal verbatim, then asserts it built.
//!
//! One codec per process: `INKLING2_KV=f16|q8`.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts INKLING2_KV=f16 \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test halo_owned_collect_hw -- \
//!   --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use std::collections::BTreeMap;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_step::{plan_decode_step, DecodeStepPlan};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::owned_program::{
    approved_census_on, build_program, census_of_for, census_with_gu_qt49, collect_body,
    gu_qt49_visits,
};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, Inkling2Bundle, Inkling2KvCodec,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{prefill, reset, tokens};
use rdna_compute::moe_grouped_qt44_iu4::expert_m1;
use rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49;
use rdna_compute::owned_subst::OwnedArch;
use rdna_compute::plan_sink::PlannedOp;
use rdna_compute::Gpu;

const NT4R1: &str = "moe_grouped_qt44_a8_sym_gfx11_nt4r1";
const NT4R1_QT49: &str = "moe_grouped_qt49_a8_sym_gfx11_nt4r1";

fn codec() -> Inkling2KvCodec {
    match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    }
}

fn gpu() -> Option<Gpu> {
    // The slab provenance source: recording must be on before the first device allocation.
    hip_bridge::registry::enable_programmatic();
    let gpu = Gpu::init().expect("gpu");
    if gpu.arch != "gfx1151" || !gpu.arch_caps.is_gfx1151() {
        eprintln!("skip: {} is not exact gfx1151", gpu.arch);
        return None;
    }
    Some(gpu)
}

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

/// A load, its modules warm (one frozen eager step resolves every lazy module and scratch, as the plan sink
/// requires), positioned after `ctx` prompt tokens with the decode arena built.
fn positioned(gpu: &mut Gpu, b: &mut Inkling2Bundle, ctx: usize, toks: &[u32]) {
    reset(b, gpu);
    prefill(b, gpu, &toks[..ctx]);
    ensure_decode_arena(gpu, b).expect("arena");
}

#[test]
#[ignore = "needs the typed-XTS artifact on an exact gfx1151 card"]
fn halo_owned_scope_binds_every_expert_launch() {
    let Some(mut gpu) = gpu() else { return };
    let codec = codec();
    let kv_f16 = codec == Inkling2KvCodec::F16;
    let max_seq = 2112;
    let mut b = load_kv(&mut gpu, max_seq, codec);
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
    // Warm token: resolves every module of the frozen body.
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm frozen step");
    let tables = gpu.owned_subst_register().expect("owned registration");
    // A 3-bit-GU artifact (native qt49 gate/up in `q49` of the 48 visits) re-keys the gate/up M1 launches of those
    // visits to the qt49 twin; a qt44 artifact has `q49 == 0` and the census is the approved one, unchanged.
    let q49 = gu_qt49_visits(&b.config, b.gpu_weights.as_ref().unwrap());
    let want = census_with_gu_qt49(approved_census_on(OwnedArch::Gfx1151, kv_f16), q49)
        .expect("loader-keyed census");
    let want_n: usize = want.values().sum();
    for ctx in [128usize, 2048] {
        positioned(&mut gpu, &mut b, ctx, &toks);
        let plan = plan_decode_step(&b, &gpu, ctx).expect("plan");
        assert_eq!(plan.key.recipe.kv_f16, kv_f16);
        let gs = b.gpu_state.as_ref().unwrap();
        let gw = b.gpu_weights.as_ref().unwrap();
        let arena = gs.decode_arena.as_ref().unwrap();
        expert_m1::reset_bound();
        expert_m1_qt49::reset_bound();
        let ops = collect_body(&mut gpu, &b.config, gw, gs, arena, &plan, tables.clone())
            .unwrap_or_else(|e| panic!("collect at ctx {ctx}: {e}"));
        let bound = expert_m1::bound_counts();
        let bound49 = expert_m1_qt49::bound_count();
        let mut census: BTreeMap<&str, usize> = BTreeMap::new();
        for o in &ops {
            if let PlannedOp::Kernel(k) = o {
                *census.entry(k.symbol.as_str()).or_default() += 1;
            }
        }
        let n_gu = census
            .get(expert_m1::SYMBOL_GU)
            .copied()
            .unwrap_or_default();
        let n_down = census
            .get(expert_m1::SYMBOL_DOWN)
            .copied()
            .unwrap_or_default();
        let n_gu49 = census
            .get(expert_m1_qt49::SYMBOL_GU)
            .copied()
            .unwrap_or_default();
        let n_inc = census.get(NT4R1).copied().unwrap_or_default()
            + census.get(NT4R1_QT49).copied().unwrap_or_default();
        println!(
            "HALO-OWNED-BIND codec {} ctx {ctx}: ops {} (approved {want_n}) bound(gu,down)={bound:?} bound qt49 gu {bound49} m1 symbols gu {n_gu} gu49 {n_gu49} down {n_down} nt4r1 fallback {n_inc}",
            if kv_f16 { "f16" } else { "q8" },
            ops.len(),
        );
        assert_eq!(
            bound,
            [48 - q49 as u64, 48],
            "ctx {ctx}: qt44 selector bind count"
        );
        assert_eq!(bound49, q49 as u64, "ctx {ctx}: qt49 selector bind count");
        assert_eq!(
            (n_gu, n_gu49, n_down, n_inc),
            (48 - q49, q49, 48, 0),
            "ctx {ctx}: expert symbols"
        );
        assert_eq!(ops.len(), want_n, "ctx {ctx}: launches per step");
        let router = rdna_compute::owned_pm_objects::ROUTER_GFX1151.symbol;
        let n_router = census.get(router).copied().unwrap_or_default();
        let n_pair = ["convert_f32_to_f16", "gemm_mw16_set_wmma"]
            .iter()
            .map(|s| census.get(s).copied().unwrap_or_default())
            .sum::<usize>();
        assert_eq!((n_router, n_pair), (48, 0), "ctx {ctx}: router bind");
        for o in &ops {
            let PlannedOp::Kernel(k) = o else { continue };
            if k.symbol != router {
                continue;
            }
            // The twin's ABI: W@0 X@8 Y@16 (device pointers), M@24, K@28; grid [M / 16, 1, 1], block 32.
            let m = u32::from_le_bytes(k.kernarg[24..28].try_into().unwrap());
            let kk = u32::from_le_bytes(k.kernarg[28..32].try_into().unwrap());
            assert_eq!(kk, 2304, "ctx {ctx}: router K");
            assert_eq!(m, b.config.n_experts as u32, "ctx {ctx}: router M");
            assert_eq!(k.grid, [m / 16, 1, 1], "ctx {ctx}: router grid");
            assert_eq!(k.block, [32, 1, 1], "ctx {ctx}: router block");
            assert_eq!(k.kernarg.len(), 32, "ctx {ctx}: router kernarg bytes");
        }
        let got = census_of_for(
            OwnedArch::Gfx1151,
            ops.iter().filter_map(|o| match o {
                PlannedOp::Kernel(k) => Some(k.symbol.as_str()),
                _ => None,
            }),
        );
        assert_eq!(got, want, "ctx {ctx}: collected census != approved census");
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact on an exact gfx1151 card"]
fn halo_owned_build_program_on_the_live_load() {
    let Some(mut gpu) = gpu() else { return };
    let codec = codec();
    let max_seq = 2112;
    let mut b = load_kv(&mut gpu, max_seq, codec);
    let toks = tokens(max_seq + 16);
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm frozen step");
    let tables = gpu.owned_subst_register().expect("owned registration");
    for ctx in [128usize, 2048] {
        positioned(&mut gpu, &mut b, ctx, &toks);
        let plan: DecodeStepPlan = plan_decode_step(&b, &gpu, ctx).expect("plan");
        let gs = b.gpu_state.as_ref().unwrap();
        let gw = b.gpu_weights.as_ref().unwrap();
        let arena = gs.decode_arena.as_ref().unwrap();
        match build_program(&mut gpu, &b.config, gw, gs, arena, &plan, &tables) {
            Ok(authored) => {
                println!(
                    "HALO-OWNED-BUILD codec {} ctx {ctx}: built, resources {}",
                    if codec == Inkling2KvCodec::F16 {
                        "f16"
                    } else {
                        "q8"
                    },
                    authored.program.resources.len()
                );
            }
            Err(e) => panic!("HALO-OWNED-BUILD ctx {ctx}: refused: {e}"),
        }
    }
}
