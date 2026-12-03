// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R9700 slice-W7 hardware gate (exact gfx1201, lab): the experts of the owned body of one decode step on the
//! live load. Written for the later R9700 slot; it is not run by the CPU gates.
//!
//! * `r9_owned_scope_binds_every_expert_launch`: collecting the frozen body inside the owned R9 scope
//!   (`owned_program::collect_body`, the plan sink, nothing executes) binds the EXPERT-M1 twin for every
//!   expert launch, 96 per step (48 gate/up + 48 down), with zero fallbacks to the incumbent
//!   `moe_grouped_qt44_a8_sym_gfx1201_*` entries (`expert_m1::bound_counts` delta `[48, 48]`, no incumbent
//!   symbol in the collected ops, 48 + 48 M1 symbols), and the loaded M1 module is the pinned product-default
//!   object (its sha256 equals the `railgun-cert` fixture). The families of the other work items are still
//!   open on the base this file lands on, so the collected symbol multiset is printed against the approved
//!   gfx1201 census and only its expert rows are asserted.
//!   On a 3-bit-GU artifact (native qt49 gate/up) the gate/up launches of the qt49 visits are the certified qt49
//!   twin `moe_grouped_qt49_a8_sym_m1_gu` (`expert_m1_qt49::bound_count`, the loader-keyed census
//!   `owned_program::census_with_gu_qt49`); down stays the qt44 twin and no incumbent entry remains.
//! * `r9_owned_expert_tables_match_the_loader`: `owned_program::expected_tables` over the live load
//!   (per layer the gate/up and down expert tables, `M * (K / 256) * 136` byte owners) equals the live device
//!   words of every expert table, entry for entry, and one swapped entry is refused by `check_table_bytes`.
//! * `r9_owned_build_program_on_the_live_load`: `owned_program::build_program` over the same body with the
//!   live loader tables and slab provenance (census, facts, `author_program` and `seal_and_bind` on the
//!   registry-on load). It passes only once every family of the closed gfx1201 body is bound (W2-W8); until
//!   then it prints the census refusal verbatim and fails by design.
//!
//! One codec per process: `INKLING2_KV=f16|q8`.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts INKLING2_KV=f16 cargo test --release -p hipfire-arch-inkling2 --features lab --test r9_owned_collect_hw -- --ignored --nocapture --test-threads=1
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
    approved_census_route, build_program, census_with_gu_qt49, check_census_against,
    check_table_bytes, collect_body, expected_tables, gu_qt49_load, gu_qt49_visits, DeviceView,
    GpuView, WEIGHT_TABLES,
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

/// Symbol prefix of the incumbent expert entries of gfx1201 (`moe_grouped_qt44_a8_sym_gfx1201_nt2r1` ...).
const INCUMBENT_PREFIX: &str = "moe_grouped_qt44_a8_sym_gfx1201_";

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
    if gpu.arch != "gfx1201" || !gpu.arch_caps.is_gfx1201() {
        eprintln!("skip: {} is not exact gfx1201", gpu.arch);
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
#[ignore = "needs the typed-XTS artifact on an exact gfx1201 card"]
fn r9_owned_scope_binds_every_expert_launch() {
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
    let route = tables.route_row_mode();
    let want = census_with_gu_qt49(
        approved_census_route(OwnedArch::Gfx1201, kv_f16, route),
        q49,
    )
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
        let n_gu49 = census
            .get(expert_m1_qt49::SYMBOL_GU)
            .copied()
            .unwrap_or_default();
        let n_down = census
            .get(expert_m1::SYMBOL_DOWN)
            .copied()
            .unwrap_or_default();
        let n_inc: usize = census
            .iter()
            .filter(|(s, _)| s.starts_with(INCUMBENT_PREFIX))
            .map(|(_, n)| *n)
            .sum();
        println!(
            "R9-OWNED-BIND codec {} ctx {ctx}: ops {} (approved {want_n}) bound(gu,down)={bound:?} bound qt49 gu {bound49} m1 symbols gu {n_gu} gu49 {n_gu49} down {n_down} incumbent fallback {n_inc}",
            if kv_f16 { "f16" } else { "q8" },
            ops.len(),
        );
        // The collected body against the approved census with the mix PM family collapsed to its census key
        // (`census_of_for`): the 169 mix launches are the `inkling2_fz_mix_norm_rot_f32_pm_<shape>_gfx1201`
        // twins, counted per family. (Counting them by raw symbol against the family key printed 0 of 169.)
        let syms: Vec<&str> = census
            .iter()
            .flat_map(|(s, n)| std::iter::repeat(*s).take(*n))
            .collect();
        let mix: usize = syms
            .iter()
            .filter(|s| s.starts_with("inkling2_fz_mix_norm_rot_") && s.contains("_pm_"))
            .count();
        println!("R9-OWNED-MIX ctx {ctx}: {mix} mix PM launches collected");
        check_census_against(OwnedArch::Gfx1201, syms.iter().copied(), kv_f16, &want)
            .unwrap_or_else(|e| panic!("ctx {ctx}: {e}"));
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
        assert_eq!(
            want.get(expert_m1::SYMBOL_GU).copied().unwrap_or(0),
            n_gu,
            "ctx {ctx}: approved qt44 gate/up rows"
        );
        assert_eq!(
            want.get(expert_m1_qt49::SYMBOL_GU).copied().unwrap_or(0),
            n_gu49,
            "ctx {ctx}: approved qt49 gate/up rows"
        );
        assert_eq!(
            want.get(expert_m1::SYMBOL_DOWN).copied(),
            Some(n_down),
            "ctx {ctx}: approved down rows"
        );
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact on an exact gfx1201 card"]
fn r9_owned_expert_tables_match_the_loader() {
    let Some(mut gpu) = gpu() else { return };
    let max_seq = 2112;
    let b = load_kv(&mut gpu, max_seq, codec());
    let gw = b.gpu_weights.as_ref().unwrap();
    let expected =
        expected_tables(&b.config, gw).expect("expected tables from the loader's owners");
    // Per MoE layer: gate/up and down expert tables, gate/up and down AWQ tables.
    assert!(
        !expected.is_empty() && expected.len() % 4 == 0,
        "tables of the load"
    );
    let n_layers = expected.len() / 4;
    let view = GpuView(&gpu);
    let mut experts = 0usize;
    for t in expected.values() {
        let live = view
            .read(t.table, t.bytes.len())
            .unwrap_or_else(|e| panic!("{}: read table: {e}", t.what));
        check_table_bytes(&t.what, &t.bytes, &live)
            .unwrap_or_else(|e| panic!("live table != loader owners: {e}"));
        if t.what.ends_with(" pointers") && !t.what.contains("AWQ") {
            experts += 1;
            // The plant: one entry swapped between two experts is refused.
            let mut bad = live.clone();
            let (a, c) = (bad[16..24].to_vec(), bad[24..32].to_vec());
            bad[16..24].copy_from_slice(&c);
            bad[24..32].copy_from_slice(&a);
            let e = check_table_bytes(&t.what, &t.bytes, &bad).expect_err("swapped entries");
            assert!(e.contains(WEIGHT_TABLES) && e.contains("entry 2"), "{e}");
        }
    }
    assert_eq!(experts, 2 * n_layers, "expert tables of the load");
    println!("R9-OWNED-TABLES: {experts} expert tables over {n_layers} layers match the loader");
}

#[test]
#[ignore = "needs the typed-XTS artifact on an exact gfx1201 card; passes only once W2-W8 closed the body"]
fn r9_owned_build_program_on_the_live_load() {
    let Some(mut gpu) = gpu() else { return };
    let codec = codec();
    let max_seq = 2112;
    let mut b = load_kv(&mut gpu, max_seq, codec);
    let toks = tokens(max_seq + 16);
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm frozen step");
    let tables = gpu.owned_subst_register().expect("owned registration");
    // The first owned attempt of the serve path: with the owned modules loaded and the hot cache warm, build the
    // per-user receipt corpus once (`railgun-jit-corpus from-cache`, the tool beside this executable or on PATH).
    // The load's gate/up wire names the corpus program: a 3-bit-GU artifact builds the `-gu49-` one.
    let gu_qt49 = gu_qt49_load(&b.config, b.gpu_weights.as_ref().unwrap());
    let corpus = hipfire_arch_inkling2::owned_program::ensure_corpus(
        &mut gpu,
        codec == Inkling2KvCodec::F16,
        gu_qt49,
    )
    .unwrap_or_else(|e| panic!("R9-OWNED-BUILD corpus: {e}"));
    println!("R9-OWNED-CORPUS {}", corpus.display());
    for ctx in [128usize, 2048] {
        positioned(&mut gpu, &mut b, ctx, &toks);
        let plan: DecodeStepPlan = plan_decode_step(&b, &gpu, ctx).expect("plan");
        let gs = b.gpu_state.as_ref().unwrap();
        let gw = b.gpu_weights.as_ref().unwrap();
        let arena = gs.decode_arena.as_ref().unwrap();
        match build_program(&mut gpu, &b.config, gw, gs, arena, &plan, &tables) {
            Ok(authored) => {
                assert!(
                    authored.order_token.is_none(),
                    "exact gfx1201 is authored from the real effects (C10)"
                );
                println!(
                    "R9-OWNED-BUILD codec {} ctx {ctx}: built, resources {}",
                    if codec == Inkling2KvCodec::F16 {
                        "f16"
                    } else {
                        "q8"
                    },
                    authored.program.resources.len()
                );
            }
            Err(e) => panic!("R9-OWNED-BUILD ctx {ctx}: refused: {e}"),
        }
    }
}
