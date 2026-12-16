// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Halo (exact gfx1151, lab) identity gate of the one-launch router twin of the owned decode program:
//! the incumbent launch stream (the eager frozen body, the Halo stand-in of R's tape: Halo has no retained PM4
//! tape) and the owned program's IB with the router seam OFF (the closure program: `convert_f32_to_f16` +
//! `gemm_mw16_set_wmma` per visit), ON (the PM router twin, one launch per visit) and REFUSED (a substitution
//! set the card does not admit).
//!
//! * `halo_router_ib_identity`, per codec and per bucket (ctx 128 / 2048):
//!   - the eager launch stream (`Replay::begin_g0_observation`: kernel, grid, block, LDS and the exact kernarg
//!     bytes of every launch of one frozen eager step) holds 48 `convert_f32_to_f16` + 48 `gemm_mw16_set_wmma`
//!     and not one object the Redline recorder refuses (`is_redline_refused_object`), and its digest is
//!     bit-identical before any owned activity (OFF), after the owned program was built and its IB prepared
//!     (ON) and after a refused owned build (REFUSED);
//!   - the owned IB (`AdmittedProgram::halo_prepare_receipt`): ON holds exactly the census nodes
//!     (1024 F16 / 1120 Q8) with 48 router twins and no convert / SET node; OFF holds 48 more dispatches and
//!     its node sequence is ON's with every twin replaced by `convert_f32_to_f16` then `gemm_mw16_set_wmma`;
//!     the normalized IB digest is identical across two independent prepares of the ON program, equal across
//!     two prepares of the OFF program, and differs between ON and OFF; the REFUSED set builds nothing.
//!
//! One codec per process: `INKLING2_KV=f16|q8`; `HIPFIRE_LAB_INKLING2_OWNED_CORPUS` names the receipt corpus.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts INKLING2_KV=f16 \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test halo_router_ib_hw -- \
//!   --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use std::sync::Arc;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::tape_digest;
use hipfire_arch_inkling2::decode_step::plan_decode_step_with;
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::owned_program::{approved_census_with, build_program_with};
use hipfire_arch_inkling2::railgun_decode::{prepare_owned, OwnedBindings, Prepared};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, Inkling2Bundle, Inkling2KvCodec,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{prefill, reset, tokens};
use rdna_compute::owned_pm_objects::ROUTER_GFX1151;
use rdna_compute::owned_subst::{is_redline_refused_object, OwnedSubstSet, OwnedTables, Subst};
use rdna_compute::Gpu;

const CONVERT: &str = "convert_f32_to_f16";
const SET: &str = "gemm_mw16_set_wmma";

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

/// A load positioned after `ctx` prompt tokens with the decode arena built.
fn positioned(gpu: &mut Gpu, b: &mut Inkling2Bundle, ctx: usize, toks: &[u32]) {
    reset(b, gpu);
    prefill(b, gpu, &toks[..ctx]);
    ensure_decode_arena(gpu, b).expect("arena");
}

/// The launch stream of ONE frozen eager step at `ctx` (the incumbent body, no owned scope): its raw tape
/// digest (kernel, grid, block, LDS and kernarg bytes in order) and the symbol sequence.
fn eager_stream(
    gpu: &mut Gpu,
    b: &mut Inkling2Bundle,
    ctx: usize,
    toks: &[u32],
) -> (String, Vec<String>) {
    positioned(gpu, b, ctx, toks);
    gpu.replay.begin_g0_observation().expect("g0 observation");
    let mut l = Vec::new();
    let r = forward_decode_frozen(b, gpu, toks[ctx], ctx, &mut l);
    let launches = gpu.replay.finish_g0_observation().expect("g0 finish");
    r.expect("frozen eager step");
    let digest = tape_digest(launches.iter().map(|l| {
        (
            l.kernel.as_str(),
            l.grid,
            l.block,
            l.shared_mem,
            l.kernarg.as_slice(),
        )
    }));
    (digest, launches.into_iter().map(|l| l.kernel).collect())
}

struct Ib {
    normalized: String,
    raw: String,
    dispatches: usize,
    symbols: Vec<String>,
}

/// Build the owned program of the step at `ctx` for `set` and prepare its IB through the real admission
/// (`prepare_owned`, strict `WaitIdle + System` plan, the Halo window owner); the evidence of the prepare.
fn prepare_ib(
    gpu: &mut Gpu,
    b: &mut Inkling2Bundle,
    tables: &Arc<OwnedTables>,
    ctx: usize,
    toks: &[u32],
    set: OwnedSubstSet,
) -> Result<Ib, String> {
    positioned(gpu, b, ctx, toks);
    let plan = plan_decode_step_with(b, gpu, ctx, false)?;
    let cfg = &b.config;
    let gw = b.gpu_weights.as_ref().ok_or("no gpu weights")?;
    let gs = b.gpu_state.as_mut().ok_or("no gpu state")?;
    let mut arena = gs.decode_arena.take().ok_or("no decode arena")?;
    let built = build_program_with(gpu, cfg, gw, gs, &arena, &plan, tables, set);
    let out = match built {
        Err(e) => Err(e),
        Ok(authored) => {
            let bindings = OwnedBindings {
                weights: gw,
                arena: &mut arena,
                state: &*gs,
                program: &authored.program,
                order_token: authored.order_token.as_ref().map(|t| t.buf.as_ptr() as u64),
            };
            let r = match prepare_owned(gpu, &plan.key, bindings) {
                Prepared::Ready(admitted) => {
                    let r = admitted
                        .halo_prepare_receipt()
                        .ok_or_else(|| "the program is not a Halo program".to_string())
                        .map(|r| Ib {
                            normalized: r.normalized_ib_sha256.clone(),
                            raw: r.ib_sha256.clone(),
                            dispatches: r.dispatches,
                            symbols: r.symbols.clone(),
                        });
                    // The admitted window is retired before the sealed registry and the order token it was
                    // authored with.
                    drop(admitted);
                    r
                }
                Prepared::Declined(d) => Err(format!("declined: {:?} {:?}", d.scope, d.reason)),
                Prepared::Fatal { reason } => Err(format!("fatal: {reason}")),
            };
            drop(authored);
            r
        }
    };
    gs.decode_arena = Some(arena);
    out
}

fn count(symbols: &[String], s: &str) -> usize {
    symbols.iter().filter(|x| x.as_str() == s).count()
}

#[test]
#[ignore = "needs the typed-XTS artifact, the receipt corpus and an exact gfx1151 card"]
fn halo_router_ib_identity() {
    let Some(mut gpu) = gpu() else { return };
    let codec = codec();
    let kv_f16 = codec == Inkling2KvCodec::F16;
    let codec_name = if kv_f16 { "f16" } else { "q8" };
    let max_seq = 2112;
    let mut b = load_kv(&mut gpu, max_seq, codec);
    let toks = tokens(max_seq + 16);
    // Warm token: resolves every module of the frozen body (the plan sink needs them loaded).
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm frozen step");
    let tables = gpu.owned_subst_register().expect("owned registration");
    let arch = rdna_compute::owned_subst::OwnedArch::Gfx1151;
    let on_set = arch.substs();
    assert!(on_set.contains(Subst::Router));
    let off_set = on_set.without(Subst::Router);
    let twin = ROUTER_GFX1151.symbol;
    let want_on: usize = approved_census_with(arch, kv_f16, on_set).values().sum();
    let want_off: usize = approved_census_with(arch, kv_f16, off_set).values().sum();
    assert_eq!(want_off, want_on + 48);

    for ctx in [128usize, 2048] {
        // ---- the incumbent stream, lever OFF (nothing owned has run for this bucket yet)
        let (d_off, s_off) = eager_stream(&mut gpu, &mut b, ctx, &toks);
        assert_eq!(
            count(&s_off, CONVERT),
            48,
            "ctx {ctx}: eager convert launches"
        );
        assert_eq!(count(&s_off, SET), 48, "ctx {ctx}: eager SET launches");
        assert_eq!(
            count(&s_off, twin),
            0,
            "ctx {ctx}: no router twin in the eager stream"
        );
        let refused: Vec<&String> = s_off
            .iter()
            .filter(|s| is_redline_refused_object(s, None))
            .collect();
        assert!(
            refused.is_empty(),
            "ctx {ctx}: owned objects in the eager stream: {refused:?}"
        );

        // ---- lever ON: the owned program with the router twin, its IB prepared twice
        let on1 = prepare_ib(&mut gpu, &mut b, &tables, ctx, &toks, on_set)
            .unwrap_or_else(|e| panic!("ctx {ctx}: ON program: {e}"));
        let on2 = prepare_ib(&mut gpu, &mut b, &tables, ctx, &toks, on_set)
            .unwrap_or_else(|e| panic!("ctx {ctx}: ON program (second prepare): {e}"));
        assert_eq!(on1.dispatches, want_on, "ctx {ctx}: ON dispatches");
        assert_eq!(on1.symbols.len(), want_on, "ctx {ctx}: ON nodes");
        assert_eq!(count(&on1.symbols, twin), 48, "ctx {ctx}: ON router twins");
        assert_eq!(
            count(&on1.symbols, CONVERT) + count(&on1.symbols, SET),
            0,
            "ctx {ctx}"
        );
        assert_eq!(
            on1.symbols, on2.symbols,
            "ctx {ctx}: ON node sequence is stable"
        );
        assert_eq!(
            on1.normalized, on2.normalized,
            "ctx {ctx}: the normalized ON IB is identical across two prepares"
        );
        let (d_on, _) = eager_stream(&mut gpu, &mut b, ctx, &toks);
        assert_eq!(
            d_off, d_on,
            "ctx {ctx}: the owned program moved the incumbent stream"
        );

        // ---- the closure program (router seam off): everything but the router nodes is unchanged
        let off1 = prepare_ib(&mut gpu, &mut b, &tables, ctx, &toks, off_set)
            .unwrap_or_else(|e| panic!("ctx {ctx}: OFF program: {e}"));
        let off2 = prepare_ib(&mut gpu, &mut b, &tables, ctx, &toks, off_set)
            .unwrap_or_else(|e| panic!("ctx {ctx}: OFF program (second prepare): {e}"));
        assert_eq!(off1.dispatches, want_off, "ctx {ctx}: OFF dispatches");
        assert_eq!(
            off1.dispatches,
            on1.dispatches + 48,
            "ctx {ctx}: one launch less per visit"
        );
        assert_eq!(count(&off1.symbols, twin), 0, "ctx {ctx}: OFF has no twin");
        assert_eq!(count(&off1.symbols, CONVERT), 48, "ctx {ctx}: OFF convert");
        assert_eq!(count(&off1.symbols, SET), 48, "ctx {ctx}: OFF SET");
        let expanded: Vec<String> = on1
            .symbols
            .iter()
            .flat_map(|s| {
                if s == twin {
                    vec![CONVERT.to_string(), SET.to_string()]
                } else {
                    vec![s.clone()]
                }
            })
            .collect();
        assert_eq!(
            off1.symbols, expanded,
            "ctx {ctx}: the OFF node sequence is the ON one with each twin as convert + SET"
        );
        assert_eq!(
            off1.normalized, off2.normalized,
            "ctx {ctx}: the normalized OFF IB is identical across two prepares"
        );
        assert_ne!(
            on1.normalized, off1.normalized,
            "ctx {ctx}: ON and OFF are different programs"
        );

        // ---- REFUSED: a substitution set the card does not admit builds nothing and touches nothing
        let refused = prepare_ib(&mut gpu, &mut b, &tables, ctx, &toks, OwnedSubstSet::NONE);
        let e = refused.err().expect("an untagged set is refused on Halo");
        assert!(e.contains("not the gfx1151 owned set"), "ctx {ctx}: {e}");
        let (d_ref, _) = eager_stream(&mut gpu, &mut b, ctx, &toks);
        assert_eq!(
            d_off, d_ref,
            "ctx {ctx}: a refused owned build moved the incumbent stream"
        );
        assert!(!rdna_compute::owned_subst::scope_active());

        // ---- the process lever (HIPFIRE_LAB_INKLING2_HALO_ROUTER_PM) resolves to exactly one of the two programs
        let lever = rdna_compute::owned_subst::halo_router_pm_selected();
        let dflt = prepare_ib(&mut gpu, &mut b, &tables, ctx, &toks, arch.scope_substs())
            .unwrap_or_else(|e| panic!("ctx {ctx}: lever-resolved program: {e}"));
        let want = if lever { &on1 } else { &off1 };
        assert_eq!(
            dflt.symbols, want.symbols,
            "ctx {ctx}: lever {lever}: node sequence"
        );
        assert_eq!(
            dflt.normalized, want.normalized,
            "ctx {ctx}: lever {lever}: normalized IB"
        );
        println!("HALO-ROUTER-LEVER codec {codec_name} ctx {ctx}: router_twin={lever}");

        println!(
            "HALO-ROUTER-IB codec {codec_name} ctx {ctx}: eager_stream {d_off} (off == on == refused), \
             ON dispatches {} ib_norm {} ib_raw {}, OFF dispatches {} ib_norm {} ib_raw {}, \
             twins 48, convert/SET nodes on {} off {}",
            on1.dispatches,
            on1.normalized,
            on1.raw,
            off1.dispatches,
            off1.normalized,
            off1.raw,
            0,
            96,
        );
    }
}
