// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! G12 engine loop (`generation.engine_loop = engine`), model- and
//! hardware-agnostic.
//!
//! [`RequestRun`] is one request's state machine. It never touches a GPU:
//! [`RequestRun::next_work`] names the next forward and the `apply_*` calls
//! fold each forward's result back in (sample with the request's own RNG,
//! count, stop, finish). [`step`] runs one forward of it over two seams:
//! [`Forwards`] (the model on its mesh, [`mesh::MeshForwards`] over any
//! `MeshFamily`) and [`Emit`] (the wire protocol, [`chatml::ChatMlStream`]).
//! [`drive`] steps one request to its end; [`run::run`] owns its admission,
//! the budget, metrics, the terminal and the one attested rollback for every
//! error and abort exit. [`sched::Scheduler`] steps N requests at once
//! (mixed prompt and decode epochs); [`serve::drive`] serves it to the
//! daemon's continuous batch. A speculative request owns its drafter
//! ([`spec::Drafting`]) and decodes in windows ([`Work::Verify`]).
//!
//! Intended differences from the legacy loops: the RNG is per request (not
//! the process-global sampler state), an EOS token is not counted in
//! `tokens`, and a stop on the last budget token finishes `stop`.

pub mod chatml;
mod deepseek4;
pub mod gemma;
pub mod glimmer;
pub mod glimmer_spec;
pub mod inkling;
pub mod lfm2;
pub mod lfm3;
pub mod maple;
pub mod mesh;
pub mod plain;
pub mod run;
pub mod sched;
pub mod serve;
pub mod spec;
pub mod vision;

use hipfire_runtime::sampler::{apply_logit_policy_cpu, SamplerConfig};
use hipfire_runtime::spec::{SpecStep, Speculator};
use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

/// Whether `route` runs on the engine loop for the loaded model: the loop is
/// `engine` ([`hipfire_runtime::config::engine_loop`]) and the route is on the
/// allowlist.
pub fn runs_on_engine(route: crate::ar::GenerationRoute) -> bool {
    hipfire_runtime::config::engine_loop() && ENGINE_ROUTES.contains(&route)
}

/// Whether `route` runs on the engine loop only when explicitly forced
/// (`generation.engine_loop = engine`), not under `auto`. Used by vision
/// routes whose text sibling is `auto`-gated while image requests stay
/// singleton-only (HIPF-1047).
pub fn runs_on_engine_explicit(route: crate::ar::GenerationRoute) -> bool {
    runs_on_engine_explicit_for(hipfire_runtime::config::get().engine_loop, route)
}

fn runs_on_engine_explicit_for(
    configured: Option<bool>,
    route: crate::ar::GenerationRoute,
) -> bool {
    configured == Some(true) && ENGINE_ROUTES.contains(&route)
}

/// Why allowlisted routes keep the legacy loop for the loaded model, or
/// `None` when they run on the engine loop: an explicit `legacy`, or an
/// `auto` that decided legacy for this load ([`hipfire_runtime::config::engine_loop`]).
fn legacy_loop_reason() -> Option<&'static str> {
    let cfg = hipfire_runtime::config::get();
    legacy_loop_reason_for(cfg.engine_loop, cfg.effective_engine_loop())
}

fn legacy_loop_reason_for(configured: Option<bool>, effective: bool) -> Option<&'static str> {
    if effective {
        None
    } else if configured == Some(false) {
        Some("generation.engine_loop is legacy")
    } else {
        Some("generation.engine_loop is auto and this load has no lane gate")
    }
}

const ENGINE_ROUTES: &[crate::ar::GenerationRoute] = &[
    crate::ar::GenerationRoute::QwenAr,
    crate::ar::GenerationRoute::QwenDflash,
    crate::ar::GenerationRoute::Qwen4Ar,
    crate::ar::GenerationRoute::Qwen4Spec,
    crate::ar::GenerationRoute::Gemma4Ar,
    crate::ar::GenerationRoute::RaonAr,
    crate::ar::GenerationRoute::RaonSpec,
    crate::ar::GenerationRoute::InklingAr,
    crate::ar::GenerationRoute::LlamaAr,
    crate::ar::GenerationRoute::LlamaSpec,
    crate::ar::GenerationRoute::Qwen2Ar,
    crate::ar::GenerationRoute::Qwen2Spec,
    crate::ar::GenerationRoute::MiniMaxAr,
    crate::ar::GenerationRoute::MiniMaxSpec,
    crate::ar::GenerationRoute::LfmAr,
    crate::ar::GenerationRoute::LfmSpec,
    crate::ar::GenerationRoute::DotsOcr,
    crate::ar::GenerationRoute::MapleAr,
    crate::ar::GenerationRoute::Deepseek4Ar,
    crate::ar::GenerationRoute::GlimmerAr,
    crate::ar::GenerationRoute::GlimmerSpec,
];

/// How a request left the route it asked for on the engine loop. Each step is
/// listed, in order, as `fallback` on its terminals (`done`, `commit_ready`,
/// the cancel's `done`); a request that took its route lists none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// The request's own settings (e.g. logprobs) keep it off the engine route
    /// its load runs.
    NoAdmission,
    /// The engine declined the request; a legacy loop serves it.
    EngineToLegacy,
    /// A drafter is attached, but the request decodes AR.
    SpecToAr,
    /// The request stays on the resident state while peers decode in lanes.
    LaneToResident,
}

impl Fallback {
    pub fn kind(self) -> &'static str {
        match self {
            Self::NoAdmission => "no_admission",
            Self::EngineToLegacy => "engine_to_legacy",
            Self::SpecToAr => "spec_to_ar",
            Self::LaneToResident => "lane_to_resident",
        }
    }
}

/// The active singleton request `id` fell back (`step`) for `reason`: its
/// terminals carry it (engine loop only).
pub fn fell_back(id: &str, step: Fallback, reason: &str) {
    if !hipfire_runtime::config::engine_loop() {
        return;
    }
    eprintln!("[engine] {id}: {} ({reason})", step.kind());
    hipfire_runtime::semantic::note_fallback(
        id,
        hipfire_engine::terminal::active_attempt_id(),
        step.kind(),
        reason,
    );
}

/// The load ack with `engine`: what this load runs on the engine loop, by
/// the same admission a request meets, for a greedy request without
/// constraints. `ar` and `verify` (`null` without a drafter) each say whether
/// that route runs on the engine and, if not, why; `session_reuse` whether a
/// follow-up turn can restore its prefix; `lanes` (`null` unless the engine
/// scheduler serves lanes) what its lanes hold and run. A request's own
/// constraints can still decline it; its terminal then names the step
/// ([`Fallback`]).
pub fn loaded_ack(
    ack: String,
    m: &mut hipfire_loader::LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> String {
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&ack) else {
        return ack;
    };
    v["engine"] = capabilities(m, gpu);
    v.to_string()
}

/// Whether this load's default route (`ar` without a speculator, `verify` with
/// one) runs on the engine loop on `gpu`. Uses the route allowlist and
/// route-specific load admission, as does [`loaded_ack`].
pub fn load_admits_default_route(
    m: &mut hipfire_loader::LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> Result<(), String> {
    if let Some(reason) = legacy_loop_reason() {
        return Err(reason.to_string());
    }
    let greedy = serde_json::json!({
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
    });
    let spec = m.speculator.is_some();
    let route = crate::batch::batch_generation_route(&greedy, m, m.speculator.as_deref());
    if !runs_on_engine(route) {
        return Err(format!("route {} has no engine loop", route.name()));
    }
    load_admits_for_route(m, gpu, route, spec)
}

fn load_admits_for_route(
    m: &mut hipfire_loader::LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    route: crate::ar::GenerationRoute,
    spec: bool,
) -> Result<(), String> {
    if route == crate::ar::GenerationRoute::Deepseek4Ar {
        if spec {
            return Err("DeepSeek4 verification keeps the legacy loop".into());
        }
        deepseek4_admits(m)
    } else {
        run::load_admits(m, gpu, spec)
    }
}

/// Whether this load can run a single-device DeepSeek4 AR request on the
/// engine loop. DeepSeek4 uses its bundle and prefill scratch, not a
/// `MeshFamily`.
pub(crate) fn deepseek4_admits(m: &hipfire_loader::LoadedModel) -> Result<(), String> {
    if m.ep.is_some() {
        return Err("DeepSeek4 EP keeps the legacy loop".into());
    }
    if m.pp > 1 || m.pp_gpus.is_some() {
        return Err("DeepSeek4 pipeline parallel keeps the legacy loop".into());
    }
    let Some(bundle) = m.deepseek4() else {
        return Err("the model has no single-device DeepSeek4 bundle".into());
    };
    if bundle.pbs.is_none() {
        return Err("DeepSeek4 prefill scratch is missing".into());
    }
    if m.tokenizer.is_none() {
        return Err("the model has no tokenizer".into());
    }
    Ok(())
}

/// Load-time facts read from [`hipfire_loader::LoadedModel`] by
/// [`select_auto_loop`]. Keeping the carrier lookup and route composition in
/// [`auto_loop_for_load`] lets unit tests exercise the exact wiring without
/// GPU state.
#[derive(Clone, Copy, Debug)]
struct AutoLoopLoad<'a> {
    arch_id: u32,
    has_speculator: bool,
    is_gemma4: bool,
    is_maple: bool,
    is_dots_ocr: bool,
    lfm2_text: bool,
    qwen4_profile: Option<&'a hipfire_arch_qwen4::config::Qwen4Profile>,
    /// `Some((engine_auto_supported, deepseek4_admits_ok))` when a
    /// single-device DeepSeek4 bundle is loaded.
    deepseek4: Option<(bool, bool)>,
    /// [`qwen35_auto_text`] of the load.
    qwen35_text: bool,
    /// `Some((bundle drafter, single device))` for a Muse Glimmer load.
    glimmer: Option<(bool, bool)>,
    /// `Some((speculator name, single device))` for a Raon-1-mini load.
    raon: Option<(Option<&'a str>, bool)>,
}

/// Pure carrier- and route-selection wiring for [`select_auto_loop`].
fn auto_loop_for_load(load: Option<AutoLoopLoad<'_>>, gpu_arch: &str) -> bool {
    load.is_some_and(|load| {
        let deepseek4_ar = load.deepseek4.is_some_and(|(supported, admitted)| {
            deepseek4_auto_ar(
                supported,
                load.has_speculator,
                if admitted { Ok(()) } else { Err(String::new()) },
            )
        });
        let qwen2_ar = qwen2_auto_ar(
            hipfire_loader::carrier_for(load.arch_id)
                .is_some_and(|carrier| carrier.engine_loop_auto()),
            load.has_speculator,
        );
        let dots_ocr_text_ar = dots_ocr_auto_ar(load.is_dots_ocr, load.has_speculator);
        let glimmer_ar = load.glimmer.is_some_and(|(drafter, single_device)| {
            glimmer_auto_ar(Some(drafter), load.has_speculator, single_device)
        });
        let raon_routes = load
            .raon
            .is_some_and(|(drafter, single_device)| raon_auto_routes(drafter, single_device));
        auto_runs_engine(
            load.is_gemma4,
            load.is_maple,
            load.qwen4_profile,
            gpu_arch,
            deepseek4_ar,
            qwen2_ar,
            dots_ocr_text_ar,
            load.lfm2_text,
            load.qwen35_text,
            glimmer_ar,
            raon_routes,
        )
    })
}

fn auto_loop_for_model(
    model: Option<&hipfire_loader::LoadedModel>,
    gpu_arch: &str,
    continuous_batch_size: usize,
) -> bool {
    auto_loop_for_load(
        model.map(|m| AutoLoopLoad {
            arch_id: m.arch_id,
            has_speculator: m.speculator.is_some(),
            is_gemma4: m.gemma4().is_some(),
            is_maple: m.maple().is_some(),
            is_dots_ocr: m.dots_ocr().is_some(),
            lfm2_text: m.lfm2moe().is_some_and(|b| {
                lfm2_auto_text(
                    &b.config,
                    &b.weights,
                    b.vision_weights.is_some(),
                    m.pp,
                    m.ep.is_some(),
                )
            }),
            qwen4_profile: m
                .qwen4()
                .filter(|b| {
                    !b.config.profile.is_moe_35b()
                        || qwen4_35b_auto_route(
                            m.pp,
                            b.ep_mesh().is_some(),
                            continuous_batch_size,
                            m.speculator.as_ref().map(|s| s.name()),
                        )
                })
                .map(|b| &b.config.profile),
            deepseek4: m
                .deepseek4()
                .map(|b| (b.engine_auto_supported(), deepseek4_admits(m).is_ok())),
            glimmer: m
                .muse_glimmer()
                .map(|b| (b.drafter.is_some(), m.pp <= 1 && m.ep.is_none())),
            raon: (m.arch_id == hipfire_arch_raon::ARCH_ID).then(|| {
                (
                    m.speculator.as_ref().map(|s| s.name()),
                    m.pp <= 1 && m.ep.is_none(),
                )
            }),
            qwen35_text: qwen35_auto_text(
                m.qwen35().is_some(),
                m.pp <= 1 && m.ep.is_none(),
                m.vision_weights().is_some(),
                m.speculator.as_ref().map(|s| s.name()),
            ),
        }),
        gpu_arch,
    )
}

/// Decide `generation.engine_loop = auto` for `model` (the loaded model, or
/// `None`) on a device of `gpu_arch` by [`auto_runs_engine`].
fn select_auto_loop(
    model: Option<&hipfire_loader::LoadedModel>,
    gpu_arch: &str,
    continuous_batch_size: usize,
) {
    hipfire_runtime::config::set_engine_loop_auto(auto_loop_for_model(
        model,
        gpu_arch,
        continuous_batch_size,
    ));
}

/// Whether `auto` runs a single-device DeepSeek V4 load on the engine: only
/// the gated Flash MQ2R AR route ([`Deepseek4Bundle::engine_auto_supported`]),
/// without a drafter, on a load the engine admits ([`deepseek4_admits`]).
///
/// [`Deepseek4Bundle::engine_auto_supported`]: hipfire_arch_deepseek4::Deepseek4Bundle::engine_auto_supported
fn deepseek4_auto_ar(supported: bool, has_speculator: bool, admits: Result<(), String>) -> bool {
    supported && !has_speculator && admits.is_ok()
}

/// Whether `auto` runs a Qwen2 load on the engine: only the lane-gated AR
/// route without a drafter (HIPF-1047).
fn qwen2_auto_ar(carrier_auto: bool, has_speculator: bool) -> bool {
    carrier_auto && !has_speculator
}

/// Whether `auto` runs a dots-ocr load's text route on the engine: only the
/// lane-gated AR text route without a drafter; image requests still require
/// explicit `generation.engine_loop = engine` ([`runs_on_engine_explicit`]).
fn dots_ocr_auto_ar(is_dots_ocr: bool, has_speculator: bool) -> bool {
    is_dots_ocr && !has_speculator
}

/// Whether `auto` admits an LFM2.5 (arch 11) load to the engine loop: single-GPU
/// text loads without a vision tower (`LFM2-VL` stays on its vision route) whose
/// weights match the receipt-backed formats (`engine_auto_formats_supported`).
fn lfm2_auto_text(
    cfg: &hipfire_arch_lfm2moe::Lfm2MoeConfig,
    weights: &hipfire_arch_lfm2moe::Lfm2MoeWeights,
    has_vision: bool,
    pp: usize,
    has_ep: bool,
) -> bool {
    !has_vision
        && pp == 1
        && !has_ep
        && hipfire_arch_lfm2moe::engine_auto_formats_supported(cfg, weights).is_ok()
}

/// Whether `auto` runs a Qwen3.5 load's text routes (AR, MTP) on the engine:
/// single device, no vision tower, no drafter or the MTP drafter. A DFlash
/// load stays on legacy: its window lanes verify slower than serial windows
/// on gfx1151 (HIPF-1597). Image turns of a VL load stay on legacy until
/// their own gate passes (HIPF-1288).
fn qwen35_auto_text(
    is_qwen35: bool,
    single_device: bool,
    vision: bool,
    drafter: Option<&str>,
) -> bool {
    is_qwen35 && single_device && !vision && drafter.is_none_or(|name| name == "mtp")
}

/// Whether `auto` runs a Muse Glimmer (arch 14) load on the engine: the AR
/// route on one device, without a drafter. `glimmer_drafter` is `None` for
/// another family, else whether the bundle holds the 1.0 DFlash drafter.
/// Each excluded load has its own reason:
/// - the 1.0 DFlash drafter: singleton only by Björn's decision (D37g10,
///   HIPF-2078); its turns keep the legacy loop;
/// - the 1.5 DFlash-2 speculator: its window lanes have not passed the lane
///   gate (HIPF-1364); its speculative turns run the engine spec loop under
///   every `generation.engine_loop` value (HIPF-1623), its AR turns keep legacy;
/// - several devices: no Glimmer lane receipt (the carrier refuses `pp`, `tp`
///   or `ep` > 1).
///
/// Another GPU arch has no Glimmer lane receipt ([`auto_runs_engine`]).
fn glimmer_auto_ar(
    glimmer_drafter: Option<bool>,
    has_speculator: bool,
    single_device: bool,
) -> bool {
    glimmer_drafter == Some(false) && !has_speculator && single_device
}

/// Whether `auto` runs a Raon-1-mini (arch 19) load on the engine: the AR
/// route without a speculator, or the DFlash2 route with its speculator, on
/// one device. Each excluded load has its own reason:
/// - another speculator: only the DFlash2 draft can attach to arch 19
///   (`raon::carrier::dflash_draft` refuses MTP, DSpark and n-gram, and the
///   loader builds only DFlash2), so this name check guards a case that
///   cannot occur. `ar_speculator_declines` declines every drafter on arch 19,
///   DFlash2 included; a speculative load is admitted on the spec path of
///   `load_declines` instead;
/// - several devices (`topology.pp` 2..=8): no Raon PP lane receipt (the
///   engine session cache is whole-model, single-device state).
///
/// Another GPU arch has no Raon lane receipt ([`auto_runs_engine`]); the
/// lane gate ran on gfx1151 (HIPF-973).
fn raon_auto_routes(drafter: Option<&str>, single_device: bool) -> bool {
    single_device && drafter.is_none_or(|name| name == "dflash2")
}

/// Whether `auto` runs a load on the engine loop: Gemma 4 (AR, EAGLE;
/// HIPF-545/HIPF-700/HIPF-911), Qwen4 Flash-Next (AR, native MTP, DFlash2;
/// HIPF-522/HIPF-865), Maple-Preview on gfx1151 (AR; HIPF-1284), and LFM2.5 text
/// on gfx1151 (dense and MoE AR and n-gram; HIPF-1281). The lane gates ran on
/// gfx1151 with Gemma 4 26B-A4B, packed Flash-Next `mq4-xts`, Maple-Preview
/// `mq2lloydu`, and LFM2.5 `1.2b.mq4`, `8b-a1b.mq4`, and `350m.q8`; Björn
/// approved the Gemma 4 and Flash-Next flip by family (HIPF-1016 D1).
/// Maple-Preview and LFM2.5 have no receipt on another arch, so they keep their
/// own loop there. DeepSeek V4 admits only the gated single-device Flash MQ2R AR
/// route on gfx1151 (HIPF-1285; `deepseek4_ar`). Qwen4-35B-A3B joins only
/// on gfx1151 after the single-device route check. Qwen2 AR (carrier opt-in, no
/// speculator) and dots-ocr text AR join in HIPF-1047. Images require explicit `engine`.
/// Qwen3.5 text AR and MTP join on gfx1151 only, where their gates ran; a DFlash
/// load keeps its own loop, its lanes slower than legacy there (HIPF-1597).
/// Muse Glimmer AR joins on gfx1151 only (HIPF-1287, lanes HIPF-1395); a
/// DFlash load does not ([`glimmer_auto_ar`]).
/// Raon-1-mini AR and DFlash2 join on gfx1151 only (HIPF-1293, lanes
/// HIPF-973); another speculator or several devices keep the legacy loop
/// ([`raon_auto_routes`]).
#[allow(clippy::too_many_arguments)]
fn auto_runs_engine(
    gemma4: bool,
    maple: bool,
    qwen4: Option<&hipfire_arch_qwen4::config::Qwen4Profile>,
    gpu_arch: &str,
    deepseek4_ar: bool,
    qwen2_ar: bool,
    dots_ocr_text_ar: bool,
    lfm2_text: bool,
    qwen35_text: bool,
    glimmer_ar: bool,
    raon_routes: bool,
) -> bool {
    let gfx1151 = gpu_arch == "gfx1151";
    gemma4
        || deepseek4_ar
        || qwen2_ar
        || dots_ocr_text_ar
        || ((maple || lfm2_text || qwen35_text || glimmer_ar || raon_routes) && gfx1151)
        || qwen4.is_some_and(|p| p.is_flash_next() || (gfx1151 && p.is_moe_35b()))
}

fn qwen4_35b_auto_route(
    pp: usize,
    ep: bool,
    continuous_batch_size: usize,
    drafter: Option<&str>,
) -> bool {
    // Shared long prefills can stall decoding peers until the engine slices them.
    // Native MTP still needs its own lane qualification (HIPF-1858).
    pp == 1 && !ep && continuous_batch_size == 1 && matches!(drafter, None | Some("dflash2"))
}

/// Decide the newly loaded model's loop ([`select_auto_loop`]), configure
/// `gpu.replay` for it and record whether the load's engine lanes must be
/// declined to the legacy batch driver. A retained
/// default (automatic or explicit) stays armed on the engine loop: a Single
/// Qwen4 decode records and replays it as on the legacy loop, and lanes and
/// verify windows run HIP beside it.
pub fn configure_load_replay_and_lanes(
    m: &mut hipfire_loader::LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    arch: &str,
    drafter_label: &str,
    redline_default: bool,
    continuous_batch_size: usize,
) {
    // A Glimmer drafter lives on its bundle; the engine drives it as a speculator.
    glimmer_spec::attach(m, gpu);
    select_auto_loop(Some(m), &gpu.arch, continuous_batch_size);
    if gpu.replay.configure_model_default(redline_default) && redline_default {
        eprintln!(
            "[redline] enabling fail-closed retained default on {} \
             (model_arch={arch}, drafter={drafter_label}, transport={})",
            gpu.arch,
            gpu.replay.transport_name()
        );
    }
    if hipfire_runtime::config::engine_loop() {
        if let Err(reason) = load_admits_default_route(m, gpu) {
            m.engine_lanes_declined = true;
            if matches!(arch, "qwen4" | "gemma4" | "inkling2" | "qwen35" | "lfm2moe") {
                eprintln!("[engine] engine lanes declined: {reason}; keeping legacy batch driver");
            }
        }
    }
}

fn capabilities(
    m: &mut hipfire_loader::LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> serde_json::Value {
    use crate::ar::GenerationRoute;
    let greedy = serde_json::json!({
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
    });
    let route = |m: &hipfire_loader::LoadedModel, drafter| {
        crate::batch::batch_generation_route(&greedy, m, drafter)
    };
    let decision = |engine: Result<(), String>| match engine {
        Ok(()) => serde_json::json!({ "engine": true }),
        Err(reason) => serde_json::json!({ "engine": false, "reason": reason }),
    };
    let on_engine = |route: GenerationRoute| {
        if let Some(reason) = legacy_loop_reason() {
            Err(reason.to_string())
        } else if runs_on_engine(route) {
            Ok(())
        } else {
            Err(format!("route {} has no engine loop", route.name()))
        }
    };
    let ar_route = route(m, None);
    let ar = on_engine(ar_route).and_then(|()| load_admits_for_route(m, gpu, ar_route, false));
    let mut ar = decision(ar);
    ar["route"] = ar_route.name().into();
    let drafter = m.speculator.as_deref().map(|drafter| {
        let spec_route = route(m, Some(drafter));
        let admits = if spec_route == GenerationRoute::Gemma4Ar {
            // A Gemma 4 request verifies inside its AR route.
            let cap = m.max_seq;
            match crate::dense::gemma4_spec_declines(
                Some(drafter),
                false,
                &hipfire_runtime::sampler::SamplerConfig::greedy(),
                false,
                0,
                1,
                cap,
            ) {
                Some(reason) => Err(reason.to_string()),
                None => Ok(()),
            }
        } else if matches!(
            spec_route,
            GenerationRoute::QwenDflash
                | GenerationRoute::Qwen4Spec
                | GenerationRoute::RaonSpec
                | GenerationRoute::LlamaSpec
                | GenerationRoute::Qwen2Spec
                | GenerationRoute::MiniMaxSpec
                | GenerationRoute::LfmSpec
                | GenerationRoute::DotsOcr
                | GenerationRoute::GlimmerSpec
                // An Inkling-2 request verifies inside its AR route.
                | GenerationRoute::InklingAr
        ) {
            Ok(())
        } else {
            Err(format!(
                "route {} does not verify drafts",
                spec_route.name()
            ))
        };
        (drafter.name().to_string(), spec_route, admits)
    });
    let verify = match drafter {
        None => serde_json::Value::Null,
        Some((name, spec_route, admits)) => {
            let verify = admits
                .and_then(|()| on_engine(spec_route))
                .and_then(|()| run::load_admits(m, gpu, true));
            let mut verify = decision(verify);
            verify["drafter"] = name.into();
            verify["route"] = spec_route.name().into();
            verify
        }
    };
    let session_reuse = m.deepseek4().is_some_and(|bundle| bundle.pbs.is_some())
        || m.state
            .as_deref()
            .is_some_and(|state| state.session_cache_attached());
    let lanes = crate::batch::engine_lanes_route(m)
        .and_then(|_| m.state.as_deref_mut()?.engine_lanes())
        .map_or(serde_json::Value::Null, |lanes| {
            serde_json::json!({
                "capacity": lanes.lane_capacity(),
                "step_rows": lanes.lane_rows(),
                "windows": lanes.windows(),
                "sampled_windows": lanes.sampled_windows(),
                "records": lanes.keeps_records(),
            })
        });
    serde_json::json!({
        "loop": if hipfire_runtime::config::engine_loop() { "engine" } else { "legacy" },
        "ar": ar,
        "verify": verify,
        "session_reuse": session_reuse,
        "lanes": lanes,
    })
}

/// The budget a request may decode, or the `context_length` refusal, decided
/// before `gen_start`: `prompt + max_tokens + 1` trailer row must fit `max_seq`.
pub fn admit_budget(
    prompt_len: usize,
    max_tokens: usize,
    max_seq: usize,
    fit: impl Fn(usize, usize, usize) -> usize,
) -> Result<usize, String> {
    if max_tokens == 0 {
        return Err("max_tokens must be > 0".into());
    }
    let budget = fit(max_tokens, prompt_len + 1, max_seq);
    let required = prompt_len
        .checked_add(budget)
        .and_then(|n| n.checked_add(1));
    // A fit that leaves no decode row is a refusal too.
    if budget == 0 || required.is_none_or(|n| n > max_seq) {
        return Err(format!(
            "request exceeds context window: prompt={prompt_len} + max_tokens={max_tokens} + trailer=1 > max_seq={max_seq}"
        ));
    }
    Ok(budget)
}

/// The next forward of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Work {
    /// Prompt rows still to prefill; the family runs one tile from the start.
    Prefill {
        rows: Range<usize>,
    },
    /// Run `token` (KV write), then it is emitted. `None`: the device argmax
    /// of the last row, known on the host once the forward ran.
    Decode {
        token: Option<u32>,
    },
    /// One speculative window from the target's position on `seed`, the
    /// last committed token (not yet run), committing at most `max_emit`
    /// tokens; with `ar` the drafter's one-token AR step (retired).
    Verify {
        seed: u32,
        max_emit: usize,
        ar: bool,
    },
    /// Run committed `tokens` through target and drafter: forced template
    /// tokens ahead of the seed, or the terminal flush.
    Advance {
        tokens: Vec<u32>,
    },
    Done(Finish),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
}

impl Finish {
    /// The one finish rule: a natural stop (EOS, stop sequence, filter, think
    /// budget) is `stop` even on the last budget token; only an exhausted
    /// budget without one is `length`.
    pub fn of(natural_stop: bool) -> Self {
        if natural_stop {
            Self::Stop
        } else {
            Self::Length
        }
    }

    pub fn reason(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// What a decode forward left for choosing the next token.
pub enum Next {
    /// Device argmax of the row, read back (plain greedy).
    Top1(u32),
    /// The row, for the host sampler.
    Logits(Vec<f32>),
    /// The row stays on the device; the next decode runs its argmax.
    Device,
}

/// How the driver classified the token it just emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Continue,
    /// EOS id or terminator: ends the turn, not counted in `tokens`.
    Eos,
    /// Stop sequence, filter stop or a spent think budget: counted.
    Stop,
}

pub struct RequestRun {
    prompt_len: usize,
    position: usize,
    budget: usize,
    generated: usize,
    first_commit: Option<Instant>,
    /// The next decode's input: `Some(Some(t))` a host token, `Some(None)`
    /// the device argmax of the last row.
    pending: Option<Option<u32>>,
    /// Template tokens forced ahead of sampling (think-budget close).
    forced: VecDeque<u32>,
    finish: Option<Finish>,
    interrupted: bool,
    sampler: SamplerConfig,
    /// G9 and MiniMax draw with xorshift64* and their own nucleus filter, as
    /// in singleton AR; `usize` is the top-k (0: none).
    deepseek4_rng: Option<(hipfire_arch_deepseek4::sampling::Xorshift, usize)>,
    /// Penalties see the generated tokens only, not the prompt (Raon).
    generated_only_penalties: bool,
    rng: u32,
    /// Prompt rows resident when this prefill (re)started: progress counts
    /// from here.
    prompt_base: usize,
    /// A contained prompt fault already reran the prompt (once at most).
    reran: bool,
    /// A speculative request's drafter and windows.
    draft: Option<spec::Drafting>,
}

impl RequestRun {
    /// `reused` prompt rows are already resident; `budget` is from
    /// [`admit_budget`]; `seed` seeds this request's sampler RNG.
    pub fn new(
        prompt_len: usize,
        reused: usize,
        budget: usize,
        sampler: SamplerConfig,
        seed: u32,
    ) -> Self {
        Self {
            prompt_len,
            position: reused,
            budget,
            generated: 0,
            first_commit: None,
            pending: None,
            forced: VecDeque::new(),
            finish: None,
            interrupted: false,
            sampler,
            generated_only_penalties: false,
            // xorshift32 has a fixed point at 0.
            rng: seed.max(1),
            deepseek4_rng: None,
            prompt_base: reused,
            reran: false,
            draft: None,
        }
    }

    /// A speculative request: it decodes in windows of `drafting`'s drafter,
    /// which it owns until [`Self::into_drafting`].
    pub fn with_drafting(mut self, drafting: spec::Drafting) -> Self {
        self.draft = Some(drafting);
        self
    }

    /// MiniMax AR and LFM2 AR sample as their singleton routes: xorshift64* and nucleus.
    fn with_route(mut self, route: crate::ar::GenerationRoute, seed: u32) -> Self {
        if matches!(
            route,
            crate::ar::GenerationRoute::MiniMaxAr | crate::ar::GenerationRoute::LfmAr
        ) {
            self.deepseek4_rng = Some((
                hipfire_arch_deepseek4::sampling::Xorshift::new(seed.into()),
                0,
            ));
        }
        self
    }

    /// Penalize repeats of generated tokens only: the sampler's history
    /// starts after the prompt.
    pub fn with_generated_only_penalties(mut self, on: bool) -> Self {
        self.generated_only_penalties = on;
        self
    }

    pub fn drafting(&self) -> Option<&spec::Drafting> {
        self.draft.as_ref()
    }

    pub fn into_drafting(self) -> Option<spec::Drafting> {
        self.draft
    }

    pub fn next_work(&self) -> Work {
        if let Some(d) = &self.draft {
            return match self.finish {
                Some(finish) if d.owed.is_empty() => Work::Done(finish),
                Some(_) => Work::Advance {
                    tokens: d.owed.clone(),
                },
                // Nothing is committed before the drafter's prompt fill, which
                // runs even when the session restores the whole prompt (it
                // then only picks the first token).
                None if d.owed.is_empty() => Work::Prefill {
                    rows: self.position..self.prompt_len,
                },
                None if d.owed.len() > 1 => Work::Advance {
                    tokens: d.owed[..d.owed.len() - 1].to_vec(),
                },
                None => Work::Verify {
                    seed: d.owed[0],
                    max_emit: self.remaining(),
                    ar: d.retire.is_retired(),
                },
            };
        }
        if let Some(finish) = self.finish {
            Work::Done(finish)
        } else if self.position < self.prompt_len {
            Work::Prefill {
                rows: self.position..self.prompt_len,
            }
        } else {
            Work::Decode {
                token: self.pending.expect("a decoding request has its next token"),
            }
        }
    }

    /// Whether the next token comes from the device argmax: plain greedy, no
    /// penalty or blocked token, and no forced token queued.
    pub fn wants_top1(&self) -> bool {
        self.forced.is_empty() && self.greedy()
    }

    /// Whether every token this request picks is the row's argmax (forced
    /// template tokens aside): no temperature, penalty or blocked token.
    pub fn greedy(&self) -> bool {
        self.sampler.temperature <= 0.0
            && self.sampler.blocked_tokens.is_empty()
            && hipfire_runtime::sampler::PenaltyTable::flags_for(&self.sampler) == 0
    }

    /// Decode rows this request may still run.
    pub fn remaining(&self) -> usize {
        self.budget - self.generated
    }

    /// A prefill tile ended at `end`; the final one hands its logits row,
    /// which picks the first token against `history`.
    pub fn apply_prefill(
        &mut self,
        end: usize,
        logits: Option<Vec<f32>>,
        history: &[u32],
    ) -> Result<(), String> {
        if end <= self.position || end > self.prompt_len {
            return Err(format!(
                "prefill tile ended at {end}, outside {}..={}",
                self.position + 1,
                self.prompt_len
            ));
        }
        self.position = end;
        match (end == self.prompt_len, logits) {
            (true, Some(mut row)) => {
                self.pending = Some(Some(self.sample(&mut row, history)));
                Ok(())
            }
            (false, None) => Ok(()),
            _ => Err("only the final prefill tile carries logits".into()),
        }
    }

    /// The whole prompt ran in a lane that picked the first token `seed`
    /// itself (a window lane's first window seed).
    fn apply_prefill_pick(&mut self, end: usize, seed: u32) -> Result<(), String> {
        if end != self.prompt_len || self.position >= end {
            return Err(format!(
                "a lane's prompt pick at {end}, not after the prompt's {} rows from {}",
                self.prompt_len, self.position
            ));
        }
        self.position = end;
        self.pending = Some(Some(seed));
        Ok(())
    }

    /// The decode of the pending token finished and the driver emitted it as
    /// `verdict`. `close` queues template tokens (think-budget close) that run
    /// before anything is sampled again.
    pub fn apply_decode(&mut self, next: Next, verdict: Verdict, close: &[u32], history: &[u32]) {
        self.pending = None;
        if verdict != Verdict::Eos {
            self.generated += 1;
        }
        if verdict != Verdict::Continue {
            self.finish = Some(Finish::of(true));
            return;
        }
        if self.generated >= self.budget {
            self.finish = Some(Finish::of(false));
            return;
        }
        self.forced.extend(close);
        self.pending = Some(match (self.forced.pop_front(), next) {
            (Some(token), _) => Some(token),
            (None, Next::Top1(token)) => Some(token),
            (None, Next::Logits(mut row)) => Some(self.sample(&mut row, history)),
            (None, Next::Device) => None,
        });
    }

    /// Completion tokens counted so far (EOS excluded).
    pub fn generated(&self) -> usize {
        self.generated
    }

    /// The prompt reruns from `start` (a contained prompt fault): once, and
    /// only while still prefilling.
    pub fn restart_prefill(&mut self, start: usize) -> Result<(), String> {
        if self.reran || self.pending.is_some() || start >= self.prompt_len {
            return Err(format!(
                "prompt rerun from {start} after a rerun, after prefill finished or past the prompt"
            ));
        }
        self.position = start;
        self.prompt_base = start;
        self.reran = true;
        Ok(())
    }

    /// A speculative request committed and emitted `token` as `verdict`;
    /// `close` are template tokens forced next. It is owed to the target
    /// until a forward runs it, except an uncommitted terminal EOS
    /// (`!committed`) which leaves target state aligned with `history`.
    /// Whether the request continues without a forced token.
    fn spec_commit(
        &mut self,
        token: u32,
        verdict: Verdict,
        close: &[u32],
        committed: bool,
    ) -> bool {
        let d = self.draft.as_mut().expect("a speculative request");
        if verdict != Verdict::Eos || committed {
            d.owed.push(token);
            d.emitted.push(token);
        }
        if verdict != Verdict::Eos {
            self.generated += 1;
        }
        if verdict != Verdict::Continue {
            self.finish = Some(Finish::of(true));
            return false;
        }
        if self.generated >= self.budget {
            self.finish = Some(Finish::of(false));
            return false;
        }
        self.forced.extend(close);
        close.is_empty()
    }

    /// A speculative request at a window boundary leaves its drafting for a
    /// lane that runs its windows: its next row is its seed (emitted, or a
    /// held first token, [`Emit::holds_first`]). `None`: not at a window
    /// boundary, nothing changed.
    fn take_window_drafting(&mut self) -> Option<spec::Drafting> {
        let d = self.draft.as_ref()?;
        if self.finish.is_some() || d.owed.len() != 1 || !self.forced.is_empty() {
            return None;
        }
        let d = self.draft.take()?;
        self.pending = Some(Some(d.owed[0]));
        Some(d)
    }

    /// A lane window committed `token` (or a held first token streams) and
    /// the driver emitted it as `verdict`; while the request continues it is
    /// the next row's seed. Whether it continues.
    fn apply_window_token(&mut self, token: u32, verdict: Verdict) -> bool {
        self.pending = None;
        if verdict != Verdict::Eos {
            self.generated += 1;
        }
        if verdict != Verdict::Continue {
            self.finish = Some(Finish::of(true));
            return false;
        }
        if self.generated >= self.budget {
            self.finish = Some(Finish::of(false));
            return false;
        }
        self.pending = Some(Some(token));
        true
    }

    /// The window from `start` committed `step.emit`, of which the request
    /// kept the first `kept`; `trim` is what became of the rest.
    fn apply_window(
        &mut self,
        start: usize,
        step: &SpecStep,
        kept: usize,
        ar: bool,
        trim: Option<spec::Trim>,
    ) {
        let prompt_len = self.prompt_len;
        let d = self.draft.as_mut().expect("a speculative request");
        match trim {
            // The window ran its seed and every kept token but the last.
            None | Some(spec::Trim::Repaired) => {
                self.position = start + kept;
                d.owed.drain(..kept);
            }
            Some(spec::Trim::Reset) => {
                self.position = 0;
                d.owed.clear();
                d.invalidated = true;
            }
            Some(spec::Trim::Realigned) => {
                self.position = prompt_len + d.emitted.len() - 1;
                d.owed.drain(..d.owed.len() - 1);
            }
            // The interrupted realignment attests no reusable prefix.
            Some(spec::Trim::Aborted) => {
                self.interrupted = true;
                self.position = 0;
                d.owed.clear();
                return;
            }
        }
        if ar {
            d.tally.ar_steps += 1;
            return;
        }
        d.tally.windows += 1;
        d.tally.accepted += step.accepted;
        // A window verifies its seed row plus the drafts it proposed.
        if d.retire
            .observe(step.emit.len(), step.proposed + 1, self.position)
        {
            eprintln!(
                "[spec-retire] drafter={} retired to AR at position {} (generated {}, {} windows)",
                d.drafter.name(),
                self.position,
                self.generated,
                d.tally.windows,
            );
        }
    }

    fn sample(&mut self, row: &mut [f32], history: &[u32]) -> u32 {
        if let Some((rng, top_k)) = self.deepseek4_rng.as_mut() {
            return hipfire_arch_deepseek4::sampling::sample_token(
                row,
                self.sampler.temperature,
                *top_k,
                self.sampler.top_p,
                rng,
            );
        }
        let history = if self.generated_only_penalties {
            &history[self.prompt_len.min(history.len())..]
        } else {
            history
        };
        apply_logit_policy_cpu(row, history, &self.sampler);
        hipfire_runtime::llama::sample_top_k_p_with_state(
            row,
            self.sampler.temperature,
            self.sampler.top_p,
            self.sampler.top_k,
            self.sampler.min_p,
            &mut self.rng,
        )
    }
}

/// One `DoneMetrics` for every engine route: wall-clock phases and counts.
pub struct DoneMetrics {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated: usize,
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

impl DoneMetrics {
    /// The done envelope (`loop: engine`) with the route's finish reason.
    pub fn done_value(&self, id: &str, finish_reason: &str) -> serde_json::Value {
        let rate = |n: usize, ms: f64| {
            if ms > 0.0 {
                n as f64 / (ms / 1000.0)
            } else {
                0.0
            }
        };
        let computed = self.prompt_tokens - self.cached_tokens;
        let mut done = crate::ar::qwen_ar_done_value(
            id,
            finish_reason,
            self.generated,
            rate(self.generated, self.total_ms),
            computed,
            self.prefill_ms,
            rate(computed, self.prefill_ms),
            rate(self.generated, self.decode_ms),
            self.decode_ms,
            self.ttft_ms,
            self.cached_tokens,
        );
        done["loop"] = "engine".into();
        done
    }
}

/// A model's forwards for [`drive`]: one prompt epoch at a time, one decode
/// epoch per token. Model- and hardware-agnostic (the mesh implementation is
/// [`mesh::MeshForwards`]); none rolls back on its own.
pub trait Forwards {
    /// Run the next prompt epoch from `rows.start`, ending at `rows.end` at
    /// the latest where the family can cut its prompt there (a family whose
    /// prompt bytes follow its own cuts keeps them); returns its end and, on
    /// the prompt's final one, the logits row.
    fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String>;
    /// Run `token` (`None`: the device argmax of the last row) and return
    /// the token it ran; `top1` asks for the next token's argmax instead of
    /// the row ([`Next::Top1`] or, kept on the device, [`Next::Device`]).
    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String>;
    /// After a failed prompt epoch: `Some(start)` when the model contained
    /// the fault and the prompt reruns from `start` (already begun there).
    fn prefill_rerun(&mut self) -> Result<Option<usize>, String> {
        Ok(None)
    }
    /// Speculative: the prompt from `start` through the request's drafter
    /// (which owns its chunking); its first pick, `None` when aborted.
    fn draft_prefill(
        &mut self,
        _d: &mut dyn Speculator,
        _start: usize,
    ) -> Result<Option<u32>, String> {
        Err(NO_DRAFTER.into())
    }
    /// Speculative: the drafter's prompt fill it left owed behind the first
    /// token, after that token went out.
    fn finish_prefill(&mut self, _d: &mut dyn Speculator) -> Result<(), String> {
        Err(NO_DRAFTER.into())
    }
    /// Speculative: one window ([`Work::Verify`]) from `position`; `emitted`
    /// is the request's decode history.
    fn verify(
        &mut self,
        _d: &mut dyn Speculator,
        _position: usize,
        _seed: u32,
        _emitted: &[u32],
        _max_emit: usize,
        _ar: bool,
    ) -> Result<SpecStep, String> {
        Err(NO_DRAFTER.into())
    }
    /// Speculative: run committed `tokens` from `position` ([`Work::Advance`]);
    /// `false`: a client abort stopped it part way.
    fn advance(
        &mut self,
        _d: &mut dyn Speculator,
        _tokens: &[u32],
        _position: usize,
    ) -> Result<bool, String> {
        Err(NO_DRAFTER.into())
    }
    /// Speculative: the window from `start` on `seed` committed past `kept`:
    /// repair it, else reset the live state (a terminal, `replay` `None`) or
    /// re-prefill the prompt plus `replay` (the decode tokens the target
    /// must hold).
    fn trim(
        &mut self,
        _d: &mut dyn Speculator,
        _start: usize,
        _seed: u32,
        _kept: &[u32],
        _ar: bool,
        _replay: Option<&[u32]>,
    ) -> Result<spec::Trim, String> {
        Err(NO_DRAFTER.into())
    }
    /// First-use cost marker for driver-owned spec-floor price cells.
    fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
        None
    }
}

const NO_DRAFTER: &str = "these forwards run no drafter";

/// A request's wire side for [`drive`]: commits and classifies tokens.
pub trait Emit {
    /// The whole prompt is resident: it joins the committed history.
    fn commit_prompt(&mut self);
    /// Classify `token` and return any template tokens to force next.
    /// Resident AR and AR lanes emit host tokens before their forward. A client can
    /// receive a token and then a forward error. Rollback cannot retract it.
    /// An uncommitted stop leaves `history` unchanged.
    /// Add each committed token to [`Self::history`] before return so the
    /// scheduler knows which rows to run.
    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String>;
    /// Committed conversation the host sampler penalizes over.
    fn history(&self) -> &[u32];
    fn aborted(&self) -> bool;
    /// The most tokens a speculative window may commit so that a forced
    /// intervention (think-budget close) can only fall on its last one.
    fn window_cap(&self) -> Option<usize> {
        None
    }

    /// A speculative request's first token is held, not emitted: it moves
    /// into a window lane at this boundary and its caller streams the token
    /// with the burst it prefilled in ([`sched`]).
    fn holds_first(&self) -> bool {
        false
    }
}

/// How [`drive`] left a request: finished (still uncommitted), or an exit
/// the caller must roll back.
#[derive(Debug, PartialEq, Eq)]
pub enum Exit {
    Finished(Finish),
    Aborted,
    Failed(String),
}

/// The batch-of-one loop: [`step`] until done, polling abort before every
/// forward (each prompt epoch included).
pub fn drive(
    run: &mut RequestRun,
    forwards: &mut impl Forwards,
    emit: &mut (impl Emit + ?Sized),
) -> Exit {
    drive_steps(
        run,
        emit,
        |io| io.aborted(),
        |run, io| step(run, &mut Both(forwards, io)),
    )
}

fn drive_steps<T: ?Sized>(
    run: &mut RequestRun,
    io: &mut T,
    aborted: impl Fn(&T) -> bool,
    mut advance: impl FnMut(&mut RequestRun, &mut T) -> Result<(), String>,
) -> Exit {
    loop {
        if run.interrupted {
            return Exit::Aborted;
        }
        if let Work::Done(finish) = run.next_work() {
            return Exit::Finished(finish);
        }
        if aborted(io) {
            return Exit::Aborted;
        }
        if let Err(error) = advance(run, io) {
            return Exit::Failed(error);
        }
    }
}

/// Resume after a resident prompt fill. The protocol picks each token with
/// its grammar and RNG, emits before the forward and never runs EOS.
pub(crate) fn drive_host_picks(
    prompt_len: usize,
    reused: usize,
    budget: usize,
    first: u32,
    eos: u32,
    aborted: impl Fn() -> bool,
    mut decode: impl FnMut(u32, usize) -> Result<u32, String>,
) -> Exit {
    if budget == 0 {
        return Exit::Finished(Finish::Length);
    }
    let mut run = RequestRun::new(prompt_len, reused, budget, SamplerConfig::greedy(), 1);
    if let Err(error) = run.apply_prefill_pick(prompt_len, first) {
        return Exit::Failed(error);
    }
    drive_steps(
        &mut run,
        &mut decode,
        |_| aborted(),
        |run, decode| {
            let Work::Decode { token: Some(token) } = run.next_work() else {
                return Err("expected a host token after the prompt pick".into());
            };
            if token == eos {
                run.apply_decode(Next::Device, Verdict::Eos, &[], &[]);
            } else {
                let next = decode(token, run.generated())?;
                run.apply_decode(Next::Top1(next), Verdict::Continue, &[], &[]);
            }
            Ok(())
        },
    )
}

/// One forward of a request and its apply: the next prompt epoch (reporting
/// `prefill_progress`; a contained fault reruns the prompt once from the
/// model's re-planned start), one decode, whose token is emitted, or one
/// speculative window or advance ([`spec_step`]). `Err`: the request failed.
pub fn step(run: &mut RequestRun, io: &mut (impl Forwards + Emit + ?Sized)) -> Result<(), String> {
    if run.draft.is_some() {
        return spec_step(run, io);
    }
    match run.next_work() {
        Work::Prefill { rows } => {
            let _phase = hipfire_runtime::prefill_progress::prompt_phase();
            match io.prefill(rows) {
                Ok((end, logits)) => {
                    if logits.is_some() {
                        io.commit_prompt();
                    }
                    run.apply_prefill(end, logits, io.history())?;
                    hipfire_runtime::prefill_progress::report(
                        end - run.prompt_base,
                        run.prompt_len - run.prompt_base,
                    );
                    Ok(())
                }
                Err(error) if !run.reran => match io.prefill_rerun() {
                    Ok(Some(start)) => {
                        eprintln!("[engine] prompt reruns from {start}: {error}");
                        run.restart_prefill(start)
                    }
                    Ok(None) => Err(error),
                    Err(recover) => Err(format!("{error}; rerun failed: {recover}")),
                },
                Err(error) => Err(error),
            }
        }
        Work::Decode { token: Some(token) } => {
            let before = io.history().len();
            let (verdict, close) = io.emit(token)?;
            if verdict == Verdict::Eos && io.history().len() == before {
                run.pending = None;
                run.finish = Some(Finish::Stop);
                return Ok(());
            }
            if verdict != Verdict::Eos {
                run.first_commit.get_or_insert_with(Instant::now);
            }
            // Even the last committed token needs a row before we can park or finish.
            let (_, next) = io.decode(Some(token), run.wants_top1()).inspect_err(|_| {
                run.generated += usize::from(verdict != Verdict::Eos);
            })?;
            run.apply_decode(next, verdict, &close, io.history());
            Ok(())
        }
        Work::Decode { token: None } => {
            let (ran, next) = io.decode(None, run.wants_top1())?;
            let (verdict, close) = io.emit(ran)?;
            run.apply_decode(next, verdict, &close, io.history());
            Ok(())
        }
        Work::Verify { .. } | Work::Advance { .. } => Err("an AR request has no drafter".into()),
        Work::Done(_) => Ok(()),
    }
}

/// [`step`] of a speculative request. The prompt runs through the drafter,
/// whose first pick goes out at once (before the fill it left owed). A
/// window's tokens are emitted in order until one stops or forces template
/// tokens; a window committed past that point is trimmed back
/// ([`Forwards::trim`]). Forced tokens are emitted when forced and run ahead
/// of the next window; the terminal flush runs the tokens still owed.
fn spec_step(run: &mut RequestRun, io: &mut (impl Forwards + Emit + ?Sized)) -> Result<(), String> {
    match run.next_work() {
        Work::Prefill { rows } => {
            let first = {
                let _phase = hipfire_runtime::prefill_progress::prompt_phase();
                let d = run.draft.as_mut().expect("a speculative request");
                io.draft_prefill(&mut *d.drafter, rows.start)?
            };
            // Aborted: the next poll ends the request.
            let Some(first) = first else {
                return Ok(());
            };
            io.commit_prompt();
            run.position = run.prompt_len;
            let d = run.draft.as_mut().expect("a speculative request");
            // Held only where the next work is a window boundary (the park).
            if io.holds_first() && !d.retire.is_retired() {
                d.owed.push(first);
                d.emitted.push(first);
                return io.finish_prefill(&mut *d.drafter);
            }
            let before = io.history().len();
            let (verdict, close) = io.emit(first)?;
            let committed = io.history().len() > before;
            run.spec_commit(first, verdict, &close, committed);
            let d = run.draft.as_mut().expect("a speculative request");
            io.finish_prefill(&mut *d.drafter)?;
            spec_emit_forced(run, io)
        }
        Work::Verify { seed, max_emit, ar } => {
            let max_emit = io.window_cap().map_or(max_emit, |cap| max_emit.min(cap));
            let start = run.position;
            let generated_before = run.generated;
            let now = Instant::now();
            let first_use = io.first_use_marker();
            let d = run.draft.as_mut().expect("a speculative request");
            let (ar, floor_action) = if d.floor_policy.driver() {
                let (retired_at, rearm) = match (d.drafter.floor_control(), first_use) {
                    (hipfire_runtime::spec::FloorControl::Driver(df), Some(marker)) => {
                        d.floor_run.mark(df, now, marker)
                    }
                    _ => (None, false),
                };
                if rearm {
                    d.drafter.rearm_spec_epoch();
                }
                if let Some(at) = retired_at {
                    eprintln!(
                        "[spec-retire] drafter={} retired to AR at position {at} (generated {generated_before}, {} cycles, tau {:.2}, policy {})",
                        d.drafter.name(),
                        d.tally.windows,
                        d.tally.accepted as f64 / d.tally.windows.max(1) as f64,
                        d.floor_run.policy.name(),
                    );
                }
                let width = d.drafter.block_size().saturating_sub(1);
                let action = match d.drafter.floor_control() {
                    hipfire_runtime::spec::FloorControl::Driver(df) => d.floor_run.plan(df, width),
                    _ => hipfire_runtime::spec_economics::Action::Native(width),
                };
                let ar_step = matches!(
                    action,
                    hipfire_runtime::spec_economics::Action::ArSynced
                        | hipfire_runtime::spec_economics::Action::ArHeadFree
                );
                (ar_step, Some(action))
            } else {
                (ar, None)
            };
            let window = io.verify(&mut *d.drafter, start, seed, &d.emitted, max_emit, ar)?;
            if window.emit.is_empty() || window.emit.len() > max_emit {
                return Err(format!(
                    "a window of at most {max_emit} committed {} tokens",
                    window.emit.len()
                ));
            }
            let mut kept = 0;
            let mut aborted = false;
            for &token in &window.emit {
                // A client abort stops the stream before the next token, as
                // the legacy loops check it per token.
                if io.aborted() {
                    aborted = true;
                    break;
                }
                let before = io.history().len();
                let (verdict, close) = io.emit(token)?;
                let committed = io.history().len() > before;
                kept += 1;
                if !run.spec_commit(token, verdict, &close, committed) {
                    break;
                }
            }
            // An abort after the last emitted token of a continuing request
            // also ends it: no template token it forced goes out, no replay.
            let aborted = aborted || (run.finish.is_none() && io.aborted());
            // The window rows the target keeps: the emitted ones; after an
            // abort before any of them, the seed's row, so the target holds
            // exactly the committed history (`keep_fed`).
            let rows = if aborted { kept.max(1) } else { kept };
            // A window that ended on an accepted EOS draft ran `accepted + 1`
            // rows, one past what its kept tokens need. A drafter that leaves
            // that row on the target trims it like a stop inside the window.
            let eos_row = !ar
                && window.accepted + 1 > rows
                && run
                    .draft
                    .as_ref()
                    .is_some_and(|d| d.drafter.commits_accepted_eos_row());
            let trim = if rows < window.emit.len() || eos_row {
                let finishing = run.finish.is_some() || aborted;
                let d = run.draft.as_mut().expect("a speculative request");
                // A continuing request re-prefills every committed token
                // but the next seed; a terminal (a stop or an abort) only
                // trims.
                let replay = (!finishing).then(|| &d.emitted[..d.emitted.len() - 1]);
                Some(io.trim(
                    &mut *d.drafter,
                    start,
                    seed,
                    &window.emit[..rows],
                    ar,
                    replay,
                )?)
            } else {
                None
            };
            run.apply_window(start, &window, rows, ar, trim);
            // An abort ends the request with the cancel at the next poll; a
            // repaired target keeps the emitted prefix for `keep_fed`.
            run.interrupted |= aborted;
            if run.interrupted {
                return Ok(());
            }
            let had_forced = !run.forced.is_empty();
            spec_emit_forced(run, io)?;
            if let Some(action) = floor_action {
                let end = run.position;
                let d = run.draft.as_mut().expect("a speculative request");
                d.floor_run.window_done(
                    action,
                    kept,
                    crate::qwen::spec_floor_rows(ar, window.proposed),
                    start,
                    end,
                    trim.is_none() && !had_forced,
                    &window.emit[..kept],
                );
            }
            Ok(())
        }
        Work::Advance { tokens } => {
            let d = run.draft.as_mut().expect("a speculative request");
            if !io.advance(&mut *d.drafter, &tokens, run.position)? {
                // A part-run advance attests no reusable prefix.
                run.interrupted = true;
                run.position = 0;
                d.owed.clear();
                return Ok(());
            }
            run.position += tokens.len();
            d.owed.drain(..tokens.len());
            Ok(())
        }
        Work::Decode { .. } => Err("a speculative request decodes in windows".into()),
        Work::Done(_) => Ok(()),
    }
}

/// Emit the template tokens the last emission forced (they run ahead of the
/// next window), until the request finishes.
fn spec_emit_forced(run: &mut RequestRun, io: &mut (impl Emit + ?Sized)) -> Result<(), String> {
    while run.finish.is_none() {
        let Some(token) = run.forced.pop_front() else {
            break;
        };
        let before = io.history().len();
        let (verdict, close) = io.emit(token)?;
        let committed = io.history().len() > before;
        run.spec_commit(token, verdict, &close, committed);
    }
    Ok(())
}

/// A request's [`Forwards`] and [`Emit`] as one [`step`] seam.
struct Both<'a, F, E: ?Sized>(&'a mut F, &'a mut E);

impl<F: Forwards, E: ?Sized> Forwards for Both<'_, F, E> {
    fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
        self.0.prefill(rows)
    }

    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
        self.0.decode(token, top1)
    }

    fn prefill_rerun(&mut self) -> Result<Option<usize>, String> {
        self.0.prefill_rerun()
    }

    fn draft_prefill(
        &mut self,
        d: &mut dyn Speculator,
        start: usize,
    ) -> Result<Option<u32>, String> {
        self.0.draft_prefill(d, start)
    }

    fn finish_prefill(&mut self, d: &mut dyn Speculator) -> Result<(), String> {
        self.0.finish_prefill(d)
    }

    fn verify(
        &mut self,
        d: &mut dyn Speculator,
        position: usize,
        seed: u32,
        emitted: &[u32],
        max_emit: usize,
        ar: bool,
    ) -> Result<SpecStep, String> {
        self.0.verify(d, position, seed, emitted, max_emit, ar)
    }

    fn advance(
        &mut self,
        d: &mut dyn Speculator,
        tokens: &[u32],
        position: usize,
    ) -> Result<bool, String> {
        self.0.advance(d, tokens, position)
    }

    fn trim(
        &mut self,
        d: &mut dyn Speculator,
        start: usize,
        seed: u32,
        kept: &[u32],
        ar: bool,
        replay: Option<&[u32]>,
    ) -> Result<spec::Trim, String> {
        self.0.trim(d, start, seed, kept, ar, replay)
    }

    fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
        self.0.first_use_marker()
    }
}

impl<F, E: Emit + ?Sized> Emit for Both<'_, F, E> {
    fn commit_prompt(&mut self) {
        self.1.commit_prompt();
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        self.1.emit(token)
    }

    fn history(&self) -> &[u32] {
        self.1.history()
    }

    fn aborted(&self) -> bool {
        self.1.aborted()
    }

    fn window_cap(&self) -> Option<usize> {
        self.1.window_cap()
    }

    fn holds_first(&self) -> bool {
        self.1.holds_first()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_loop_reason_names_explicit_legacy_or_auto() {
        assert_eq!(
            legacy_loop_reason_for(Some(false), false),
            Some("generation.engine_loop is legacy")
        );
        assert_eq!(
            legacy_loop_reason_for(None, false),
            Some("generation.engine_loop is auto and this load has no lane gate")
        );
        assert_eq!(legacy_loop_reason_for(None, true), None);
        assert_eq!(legacy_loop_reason_for(Some(true), true), None);
    }

    #[test]
    fn qwen4_35b_auto_only_admits_single_device_singleton_ar_and_dflash2() {
        for drafter in [None, Some("dflash2")] {
            assert!(qwen4_35b_auto_route(1, false, 1, drafter));
            for size in [0, 2, 4] {
                assert!(!qwen4_35b_auto_route(1, false, size, drafter));
            }
            assert!(!qwen4_35b_auto_route(2, false, 1, drafter));
            assert!(!qwen4_35b_auto_route(1, true, 1, drafter));
        }
        assert!(!qwen4_35b_auto_route(1, false, 1, Some("dflash")));
        assert!(!qwen4_35b_auto_route(1, false, 1, Some("mtp")));
    }

    #[test]
    fn auto_runs_engine_only_for_gated_routes() {
        use hipfire_arch_qwen4::config::{
            Qwen4EquationSource, Qwen4Profile as P, Qwen4SyntheticProfile,
        };
        for arch in ["gfx1151", "gfx1100", "gfx1201"] {
            for p in [P::FlashNext, P::FlashNextArOnly, P::FlashNextStockMtp] {
                assert!(
                    auto_runs_engine(
                        false,
                        false,
                        Some(&p),
                        arch,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false
                    ),
                    "{p:?} {arch}"
                );
            }
            let synthetic = P::Synthetic(Qwen4SyntheticProfile {
                id: "dev".into(),
                equation_source: Qwen4EquationSource::PinnedUpstream,
            });
            for p in [P::Moe35bA3b, synthetic] {
                assert_eq!(
                    auto_runs_engine(
                        false,
                        false,
                        Some(&p),
                        arch,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false
                    ),
                    matches!(p, P::Moe35bA3b) && arch == "gfx1151",
                    "{p:?} {arch}"
                );
            }
            assert!(
                auto_runs_engine(
                    true, false, None, arch, false, false, false, false, false, false, false
                ),
                "Gemma 4 {arch}"
            );
            assert_eq!(
                auto_runs_engine(
                    false, true, None, arch, false, false, false, false, false, false, false
                ),
                arch == "gfx1151",
                "Maple-Preview {arch}"
            );
            assert_eq!(
                auto_runs_engine(
                    false, false, None, arch, false, false, false, true, false, false, false
                ),
                arch == "gfx1151",
                "LFM2 text {arch}"
            );
            assert!(
                auto_runs_engine(
                    false, false, None, arch, true, false, false, false, false, false, false
                ),
                "DeepSeek V4 Flash AR {arch}"
            );
            assert!(
                auto_runs_engine(
                    false, false, None, arch, false, true, false, false, false, false, false
                ),
                "Qwen2 {arch}"
            );
            assert!(
                auto_runs_engine(
                    false, false, None, arch, false, false, true, false, false, false, false
                ),
                "dots-ocr {arch}"
            );
            assert_eq!(
                auto_runs_engine(
                    false, false, None, arch, false, false, false, false, true, false, false
                ),
                arch == "gfx1151",
                "Qwen3.5 text {arch}"
            );
            assert_eq!(
                auto_runs_engine(
                    false, false, None, arch, false, false, false, false, false, true, false
                ),
                arch == "gfx1151",
                "Muse Glimmer AR {arch}"
            );
            assert_eq!(
                auto_runs_engine(
                    false, false, None, arch, false, false, false, false, false, false, true
                ),
                arch == "gfx1151",
                "Raon-1-mini AR and DFlash2 {arch}"
            );
            assert!(
                !auto_runs_engine(
                    false, false, None, arch, false, false, false, false, false, false, false
                ),
                "LLaMA, Inkling-2-Mini, ungated DeepSeek V4 and every other family"
            );
        }
    }

    /// Only a single-device Glimmer AR load selects the engine under `auto`:
    /// the 1.0 drafter, the 1.5 DFlash-2 speculator and a multi-device load
    /// keep the legacy loop.
    #[test]
    fn glimmer_auto_admits_only_single_device_ar() {
        assert!(glimmer_auto_ar(Some(false), false, true));
        assert!(
            !glimmer_auto_ar(Some(true), false, true),
            "1.0 DFlash drafter"
        );
        assert!(
            !glimmer_auto_ar(Some(false), true, true),
            "1.5 DFlash-2 speculator"
        );
        assert!(!glimmer_auto_ar(Some(false), false, false), "pp or ep load");
        assert!(!glimmer_auto_ar(None, false, true), "not a Glimmer load");
    }

    /// Only a single-device Raon-1-mini load without a speculator or with
    /// the DFlash2 speculator selects the engine under `auto`: another
    /// speculator and a multi-device load keep the legacy loop.
    #[test]
    fn raon_auto_admits_only_single_device_ar_and_dflash2() {
        assert!(raon_auto_routes(None, true));
        assert!(raon_auto_routes(Some("dflash2"), true));
        assert!(
            !raon_auto_routes(Some("dflash"), true),
            "another speculator"
        );
        assert!(!raon_auto_routes(Some("mtp"), true), "another speculator");
        assert!(!raon_auto_routes(None, false), "pp or ep load");
        assert!(!raon_auto_routes(Some("dflash2"), false), "pp or ep load");
    }

    #[test]
    fn qwen2_and_dots_auto_exclude_speculators_and_other_carriers() {
        assert!(qwen2_auto_ar(true, false));
        assert!(
            !qwen2_auto_ar(true, true),
            "Qwen2 with speculator stays legacy"
        );
        assert!(!qwen2_auto_ar(false, false));

        assert!(dots_ocr_auto_ar(true, false));
        assert!(
            !dots_ocr_auto_ar(true, true),
            "dots-ocr with speculator stays legacy"
        );
        assert!(!dots_ocr_auto_ar(false, false));

        // Carrier opt-in only admits plain Qwen2 (arch 7), never LLaMA/Qwen3/Mistral.
        let opted_in: Vec<&str> = hipfire_loader::registry_carriers()
            .filter(|c| c.engine_loop_auto())
            .map(|c| c.name())
            .collect();
        assert_eq!(opted_in, vec!["qwen2"]);
        assert!(hipfire_loader::carrier_for(7).is_some_and(|c| c.engine_loop_auto()));
        for arch_id in (0u32..=64).filter(|&id| id != 7) {
            assert!(
                !hipfire_loader::carrier_for(arch_id).is_some_and(|c| c.engine_loop_auto()),
                "arch_id {arch_id} must not opt into carrier engine_loop_auto"
            );
        }
    }

    #[test]
    fn auto_loop_for_load_wires_carrier_opt_in_and_excludes_mistral_and_dense_qwen3() {
        use hipfire_arch_qwen4::config::Qwen4Profile as P;

        let plain = |arch_id| AutoLoopLoad {
            arch_id,
            has_speculator: false,
            is_gemma4: false,
            is_maple: false,
            is_dots_ocr: false,
            lfm2_text: false,
            qwen4_profile: None,
            deepseek4: None,
            qwen35_text: false,
            glimmer: None,
            raon: None,
        };

        for gpu_arch in ["gfx1151", "gfx1100", "gfx1201", "gfx906"] {
            assert!(!auto_loop_for_load(None, gpu_arch), "no model {gpu_arch}");

            // LLaMA / Mistral (arch 0) and dense Qwen3 (arch 1) share the llama carrier
            // and must stay on legacy under `auto`.
            assert!(
                !auto_loop_for_load(Some(plain(0)), gpu_arch),
                "LLaMA/Mistral (arch 0) must stay legacy on {gpu_arch}"
            );
            assert!(
                !auto_loop_for_load(Some(plain(1)), gpu_arch),
                "dense Qwen3 (arch 1) must stay legacy on {gpu_arch}"
            );

            // Qwen2 (arch 7) opts in via Carrier::engine_loop_auto without a speculator.
            assert!(
                auto_loop_for_load(Some(plain(7)), gpu_arch),
                "Qwen2 AR (arch 7) must select engine on {gpu_arch}"
            );
            assert!(
                !auto_loop_for_load(
                    Some(AutoLoopLoad {
                        has_speculator: true,
                        ..plain(7)
                    }),
                    gpu_arch
                ),
                "Qwen2 with speculator must stay legacy on {gpu_arch}"
            );

            // dots-ocr (arch 8) selects engine only with a dots-ocr bundle and no speculator.
            assert!(
                !auto_loop_for_load(Some(plain(8)), gpu_arch),
                "arch 8 without dots-ocr bundle must stay legacy on {gpu_arch}"
            );
            assert!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        is_dots_ocr: true,
                        ..plain(8)
                    }),
                    gpu_arch
                ),
                "dots-ocr text AR must select engine on {gpu_arch}"
            );
            assert!(
                !auto_loop_for_load(
                    Some(AutoLoopLoad {
                        is_dots_ocr: true,
                        has_speculator: true,
                        ..plain(8)
                    }),
                    gpu_arch
                ),
                "dots-ocr with speculator must stay legacy on {gpu_arch}"
            );

            assert_eq!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        qwen35_text: true,
                        ..plain(5)
                    }),
                    gpu_arch
                ),
                gpu_arch == "gfx1151",
                "Qwen3.5 text {gpu_arch}"
            );
            assert_eq!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        glimmer: Some((false, true)),
                        ..plain(14)
                    }),
                    gpu_arch
                ),
                gpu_arch == "gfx1151",
                "Muse Glimmer AR {gpu_arch}"
            );
            for (load, what) in [
                (
                    AutoLoopLoad {
                        glimmer: Some((false, true)),
                        has_speculator: true,
                        ..plain(14)
                    },
                    "1.5 DFlash-2 speculator",
                ),
                (
                    AutoLoopLoad {
                        glimmer: Some((true, true)),
                        has_speculator: true,
                        ..plain(14)
                    },
                    "1.0 DFlash drafter",
                ),
                (
                    AutoLoopLoad {
                        glimmer: Some((false, false)),
                        ..plain(14)
                    },
                    "multi-device",
                ),
            ] {
                assert!(
                    !auto_loop_for_load(Some(load), gpu_arch),
                    "Muse Glimmer {what} {gpu_arch}"
                );
            }

            assert_eq!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        raon: Some((None, true)),
                        ..plain(19)
                    }),
                    gpu_arch
                ),
                gpu_arch == "gfx1151",
                "Raon-1-mini AR {gpu_arch}"
            );
            assert_eq!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        raon: Some((Some("dflash2"), true)),
                        has_speculator: true,
                        ..plain(19)
                    }),
                    gpu_arch
                ),
                gpu_arch == "gfx1151",
                "Raon-1-mini DFlash2 {gpu_arch}"
            );
            for (load, what) in [
                (
                    AutoLoopLoad {
                        raon: Some((Some("dflash"), true)),
                        has_speculator: true,
                        ..plain(19)
                    },
                    "another speculator",
                ),
                (
                    AutoLoopLoad {
                        raon: Some((None, false)),
                        ..plain(19)
                    },
                    "multi-device",
                ),
            ] {
                assert!(
                    !auto_loop_for_load(Some(load), gpu_arch),
                    "Raon-1-mini {what} {gpu_arch}"
                );
            }

            // Gemma 4, Maple-Preview (gfx1151 only), Qwen4 Flash-Next and gated DeepSeek4 AR.
            assert!(auto_loop_for_load(
                Some(AutoLoopLoad {
                    is_gemma4: true,
                    ..plain(13)
                }),
                gpu_arch
            ));
            assert_eq!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        is_maple: true,
                        ..plain(15)
                    }),
                    gpu_arch
                ),
                gpu_arch == "gfx1151",
                "Maple-Preview {gpu_arch}"
            );
            assert!(auto_loop_for_load(
                Some(AutoLoopLoad {
                    qwen4_profile: Some(&P::FlashNext),
                    ..plain(16)
                }),
                gpu_arch
            ));
            assert_eq!(
                auto_loop_for_load(
                    Some(AutoLoopLoad {
                        qwen4_profile: Some(&P::Moe35bA3b),
                        ..plain(16)
                    }),
                    gpu_arch
                ),
                gpu_arch == "gfx1151"
            );
            assert!(auto_loop_for_load(
                Some(AutoLoopLoad {
                    deepseek4: Some((true, true)),
                    ..plain(9)
                }),
                gpu_arch
            ));
            assert!(!auto_loop_for_load(
                Some(AutoLoopLoad {
                    deepseek4: Some((true, true)),
                    has_speculator: true,
                    ..plain(9)
                }),
                gpu_arch
            ));
            assert!(!auto_loop_for_load(
                Some(AutoLoopLoad {
                    deepseek4: Some((false, true)),
                    ..plain(9)
                }),
                gpu_arch
            ));
            assert!(!auto_loop_for_load(
                Some(AutoLoopLoad {
                    deepseek4: Some((true, false)),
                    ..plain(9)
                }),
                gpu_arch
            ));

            // Every other arch id (known or unknown) without a gated bundle stays legacy.
            for arch_id in (0u32..=64).chain([0xFF]).filter(|&id| id != 7) {
                assert!(
                    !auto_loop_for_load(Some(plain(arch_id)), gpu_arch),
                    "plain arch_id {arch_id} must stay legacy on {gpu_arch}"
                );
            }
        }
    }

    #[test]
    fn select_auto_loop_reads_loaded_model_carrier_and_speculator() {
        struct ResetAutoGuard;
        impl Drop for ResetAutoGuard {
            fn drop(&mut self) {
                hipfire_runtime::config::set_engine_loop_auto(false);
            }
        }
        let _reset = ResetAutoGuard;

        let make_model = |arch_id: u32, with_speculator: bool| {
            let mut model = hipfire_loader::LoadedModel::skeleton(
                arch_id,
                hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
                    r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
                )
                .expect("test tokenizer"),
                4096,
                4096,
                String::new(),
                None,
                None,
            );
            if with_speculator {
                model.speculator = Some(Box::new(spec::NoDrafter));
            }
            model
        };

        let mut auto_cfg = hipfire_runtime::config::get().clone();
        auto_cfg.engine_loop = None;

        // `select_auto_loop` updates the global auto decision from LoadedModel.
        let qwen2_ar = make_model(7, false);
        let qwen2_spec = make_model(7, true);
        let mistral_or_llama = make_model(0, false);
        let dense_qwen3 = make_model(1, false);
        let raon_ar = make_model(19, false);
        let raon_other_spec = make_model(19, true);

        select_auto_loop(Some(&qwen2_ar), "gfx1151", 4);
        assert!(
            auto_cfg.effective_engine_loop(),
            "Qwen2 AR must set engine_loop auto to true"
        );

        select_auto_loop(Some(&qwen2_spec), "gfx1151", 4);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "Qwen2 with speculator must set engine_loop auto to false"
        );

        select_auto_loop(Some(&qwen2_ar), "gfx1151", 1);
        assert!(auto_cfg.effective_engine_loop());
        select_auto_loop(Some(&mistral_or_llama), "gfx1151", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "Mistral/LLaMA (arch 0) must keep legacy under auto"
        );

        select_auto_loop(Some(&qwen2_ar), "gfx1151", 1);
        assert!(auto_cfg.effective_engine_loop());
        select_auto_loop(Some(&dense_qwen3), "gfx1151", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "dense Qwen3 (arch 1) must keep legacy under auto"
        );

        // Raon-1-mini (arch 19): AR on gfx1151 selects the engine; another
        // arch and another speculator keep the legacy loop.
        select_auto_loop(Some(&raon_ar), "gfx1151", 1);
        assert!(
            auto_cfg.effective_engine_loop(),
            "Raon-1-mini AR must set engine_loop auto to true on gfx1151"
        );
        select_auto_loop(Some(&raon_ar), "gfx1100", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "Raon-1-mini AR must keep legacy under auto on gfx1100"
        );
        select_auto_loop(Some(&raon_other_spec), "gfx1151", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "Raon-1-mini with another speculator must keep legacy under auto"
        );

        // HIPF-2259 S1: pin the call-site wiring of the Raon facts. A mutant
        // that maps every speculator name to the trait default (C2) or forces
        // `single_device` (C3) must fail these rows.
        let mut raon_dflash2 = make_model(19, false);
        raon_dflash2.speculator = Some(Box::new(spec::NamedDrafter("dflash2")));
        select_auto_loop(Some(&raon_dflash2), "gfx1151", 1);
        assert!(
            auto_cfg.effective_engine_loop(),
            "Raon-1-mini with the DFlash2 speculator must select the engine under auto on gfx1151"
        );
        select_auto_loop(Some(&raon_dflash2), "gfx1100", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "Raon-1-mini with the DFlash2 speculator keeps legacy under auto on gfx1100"
        );
        let mut raon_pp2 = make_model(19, false);
        raon_pp2.pp = 2;
        select_auto_loop(Some(&raon_pp2), "gfx1151", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "a topology.pp Raon load must keep legacy under auto on gfx1151"
        );

        select_auto_loop(Some(&qwen2_ar), "gfx1151", 1);
        assert!(auto_cfg.effective_engine_loop());
        select_auto_loop(None, "gfx1151", 1);
        assert!(
            !auto_cfg.effective_engine_loop(),
            "None model must clear engine_loop auto to false"
        );
    }

    #[test]
    fn runs_on_engine_explicit_excludes_auto_and_legacy() {
        use crate::ar::GenerationRoute;
        assert!(runs_on_engine_explicit_for(
            Some(true),
            GenerationRoute::DotsOcr
        ));
        assert!(
            !runs_on_engine_explicit_for(None, GenerationRoute::DotsOcr),
            "auto must keep dots-ocr image on legacy"
        );
        assert!(!runs_on_engine_explicit_for(
            Some(false),
            GenerationRoute::DotsOcr
        ));
        assert!(!runs_on_engine_explicit_for(
            Some(true),
            GenerationRoute::CohereAr
        ));
    }

    #[test]
    fn lfm2_auto_text_refuses_vision_pp_ep_and_unsupported_formats() {
        use hipfire_arch_lfm2moe::lfm2moe::{
            AttnWeights, ConvWeights, DenseFfn, Ffn, Lfm2MoeLayerWeights, Lfm2MoeWeights, Mixer,
        };
        use hipfire_arch_lfm2moe::{Lfm2MoeConfig, MixerKind};
        use hipfire_runtime::llama::{EmbeddingFormat, WeightTensor};
        use rdna_compute::{DType, GpuTensor};

        let dummy_tensor = |dtype: DType, elems: usize| GpuTensor {
            buf: unsafe {
                hip_bridge::DeviceBuffer::from_raw(0x1000 as *mut std::ffi::c_void, elems * 4)
            },
            shape: vec![elems],
            dtype,
        };
        let dummy_wt = |dtype: DType, m: usize, k: usize| WeightTensor {
            buf: dummy_tensor(dtype, m * k),
            gpu_dtype: dtype,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        };
        let dummy_weights = |dense_dt: DType| Lfm2MoeWeights {
            embed: dummy_tensor(DType::Q8_0, 1024 * 256),
            embd_format: EmbeddingFormat::Q8_0,
            embedding_norm: dummy_tensor(DType::F32, 256),
            lm_head: dummy_wt(DType::Q8_0, 1024, 256),
            layers: vec![
                Lfm2MoeLayerWeights {
                    operator_norm: dummy_tensor(DType::F32, 256),
                    mixer: Mixer::Conv(ConvWeights {
                        in_proj: dummy_wt(dense_dt, 768, 256),
                        conv_weight: dummy_tensor(DType::F32, 256 * 3),
                        out_proj: dummy_wt(dense_dt, 256, 256),
                        conv_state_idx: 0,
                    }),
                    ffn_norm: dummy_tensor(DType::F32, 256),
                    ffn: Ffn::Dense(DenseFfn {
                        w1: dummy_wt(dense_dt, 512, 256),
                        w3: dummy_wt(dense_dt, 512, 256),
                        w2: dummy_wt(dense_dt, 256, 512),
                    }),
                },
                Lfm2MoeLayerWeights {
                    operator_norm: dummy_tensor(DType::F32, 256),
                    mixer: Mixer::Attention(AttnWeights {
                        wq: dummy_wt(dense_dt, 256, 256),
                        wk: dummy_wt(dense_dt, 128, 256),
                        wv: dummy_wt(dense_dt, 128, 256),
                        wo: dummy_wt(dense_dt, 256, 256),
                        q_norm: dummy_tensor(DType::F32, 64),
                        k_norm: dummy_tensor(DType::F32, 64),
                        kv_idx: 0,
                    }),
                    ffn_norm: dummy_tensor(DType::F32, 256),
                    ffn: Ffn::Dense(DenseFfn {
                        w1: dummy_wt(dense_dt, 512, 256),
                        w3: dummy_wt(dense_dt, 512, 256),
                        w2: dummy_wt(dense_dt, 256, 512),
                    }),
                },
            ],
        };
        let cfg = Lfm2MoeConfig {
            hidden_size: 256,
            vocab_size: 1024,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            intermediate_size: 512,
            moe_intermediate_size: 0,
            num_experts: 0,
            num_experts_per_tok: 0,
            num_dense_layers: 2,
            conv_kernel_size: 3,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 4096,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            use_expert_bias: true,
            tie_word_embeddings: true,
            layer_types: vec![MixerKind::Conv, MixerKind::Attention],
            reap_keep: None,
        };
        let gated_mq4 = dummy_weights(DType::MQ4G256);
        let ungated_hfq4 = dummy_weights(DType::HFQ4G256);
        assert!(
            hipfire_arch_lfm2moe::engine_lane_formats_supported(&cfg, &ungated_hfq4).is_ok(),
            "fixture must pass explicit engine_lane_formats_supported so swapping the auto predicate fails"
        );
        assert!(
            lfm2_auto_text(&cfg, &gated_mq4, false, 1, false),
            "single-device text load with gated formats passes"
        );
        assert!(
            !lfm2_auto_text(&cfg, &gated_mq4, true, 1, false),
            "LFM2-VL with vision_weights must be refused (kills M2)"
        );
        assert!(
            !lfm2_auto_text(&cfg, &gated_mq4, false, 2, false),
            "pp>1 must be refused (kills M3)"
        );
        assert!(
            !lfm2_auto_text(&cfg, &gated_mq4, false, 1, true),
            "EP must be refused (kills M3)"
        );
        assert!(
            !lfm2_auto_text(&cfg, &ungated_hfq4, false, 1, false),
            "ungated HFQ4G256 must be refused by auto even though explicit engine lanes admit it"
        );
    }

    #[test]
    fn spec_commit_uncommitted_eos_leaves_owed_and_emitted_unchanged() {
        let mut run = RequestRun::new(4, 0, 8, greedy(), 0);
        let mut drafting = spec::Drafting::new(
            Box::new(hipfire_runtime::spec_ngram::ChainSpeculator::new(
                hipfire_runtime::spec_ngram::NgramDrafter::new(2, 4),
                4,
                64,
                false,
            )),
            None,
        );
        drafting.owed.push(10);
        drafting.emitted.push(10);
        run.draft = Some(drafting);
        assert!(!run.spec_commit(99, Verdict::Eos, &[], false));
        let d = run.draft.as_ref().expect("drafting kept");
        assert_eq!(d.owed, [10], "uncommitted EOS stays out of owed");
        assert_eq!(d.emitted, [10], "uncommitted EOS stays out of emitted");
        assert_eq!(run.generated, 0);
        assert_eq!(run.finish, Some(Finish::Stop));

        let mut committed_run = RequestRun::new(4, 0, 8, greedy(), 0);
        let mut drafting2 = spec::Drafting::new(
            Box::new(hipfire_runtime::spec_ngram::ChainSpeculator::new(
                hipfire_runtime::spec_ngram::NgramDrafter::new(2, 4),
                4,
                64,
                false,
            )),
            None,
        );
        drafting2.owed.push(10);
        drafting2.emitted.push(10);
        committed_run.draft = Some(drafting2);
        assert!(!committed_run.spec_commit(99, Verdict::Eos, &[], true));
        let d = committed_run.draft.as_ref().expect("drafting kept");
        assert_eq!(d.owed, [10, 99], "committed EOS is recorded in owed");
        assert_eq!(d.emitted, [10, 99], "committed EOS is recorded in emitted");
        assert_eq!(committed_run.generated, 0);
        assert_eq!(committed_run.finish, Some(Finish::Stop));
    }

    #[test]
    fn deepseek4_auto_needs_the_gated_route_no_drafter_and_admission() {
        let ep = || Err("DeepSeek4 EP keeps the legacy loop".to_string());
        assert!(
            deepseek4_auto_ar(true, false, Ok(())),
            "gated Flash MQ2R AR"
        );
        // MQ2RXT, other V4 checkpoints and non-gfx1151 backends are unsupported.
        assert!(
            !deepseek4_auto_ar(false, false, Ok(())),
            "unsupported route"
        );
        assert!(!deepseek4_auto_ar(true, true, Ok(())), "loaded drafter");
        assert!(
            !deepseek4_auto_ar(true, false, ep()),
            "EP, PP or no prefill scratch"
        );
        assert!(!deepseek4_auto_ar(false, true, ep()));
    }

    #[test]
    fn host_picks_run_the_last_budget_token_but_never_eos() {
        for (budget, finish, expected) in [
            (0, Finish::Length, &[][..]),
            (1, Finish::Length, &[7][..]),
            (3, Finish::Stop, &[7, 8][..]),
        ] {
            let mut rows = Vec::new();
            let exit = drive_host_picks(
                5,
                3,
                budget,
                7,
                9,
                || false,
                |token, index| {
                    assert_eq!(index, rows.len());
                    rows.push(token);
                    Ok(token + 1)
                },
            );
            assert_eq!(exit, Exit::Finished(finish));
            assert_eq!(rows, expected);
        }
    }

    fn greedy() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            blocked_tokens: Vec::new(),
            top_k: None,
            min_p: None,
        }
    }

    fn row(winner: usize) -> Vec<f32> {
        let mut row = vec![0.0; 8];
        row[winner] = 1.0;
        row
    }

    /// Prefill `len` rows in tiles of `tile`, final row picks `first`.
    fn prefilled(
        len: usize,
        reused: usize,
        tile: usize,
        budget: usize,
        first: usize,
    ) -> RequestRun {
        let mut run = RequestRun::new(len, reused, budget, greedy(), 7);
        while let Work::Prefill { rows } = run.next_work() {
            let end = (rows.start + tile).min(rows.end);
            let logits = (end == len).then(|| row(first));
            run.apply_prefill(end, logits, &[]).unwrap();
        }
        run
    }

    #[test]
    fn prefill_tiles_from_the_reused_prefix_then_decodes_the_first_pick() {
        let mut run = RequestRun::new(10, 4, 3, greedy(), 7);
        assert_eq!(run.next_work(), Work::Prefill { rows: 4..10 });
        run.apply_prefill(8, None, &[]).unwrap();
        assert_eq!(run.next_work(), Work::Prefill { rows: 8..10 });
        run.apply_prefill(10, Some(row(5)), &[]).unwrap();
        assert_eq!(run.next_work(), Work::Decode { token: Some(5) });
    }

    #[test]
    fn prefill_tiles_that_lose_or_misplace_logits_are_refused() {
        let mut run = RequestRun::new(4, 0, 3, greedy(), 7);
        assert!(
            run.apply_prefill(4, None, &[]).is_err(),
            "final tile without logits"
        );
        assert!(
            run.apply_prefill(2, Some(row(1)), &[]).is_err(),
            "logits on a middle tile"
        );
        assert!(run.apply_prefill(0, None, &[]).is_err(), "empty tile");
        assert!(
            run.apply_prefill(5, Some(row(1)), &[]).is_err(),
            "past the prompt"
        );
    }

    #[test]
    fn budget_exhaustion_finishes_length_after_exactly_budget_tokens() {
        let mut run = prefilled(3, 0, 8, 2, 1);
        run.apply_decode(Next::Top1(2), Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Decode { token: Some(2) });
        run.apply_decode(Next::Top1(3), Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Done(Finish::Length));
        assert_eq!(run.generated(), 2);
    }

    #[test]
    fn a_stop_on_the_last_budget_token_finishes_stop() {
        let mut run = prefilled(3, 0, 8, 1, 1);
        run.apply_decode(Next::Top1(2), Verdict::Stop, &[], &[]);
        assert_eq!(run.next_work(), Work::Done(Finish::Stop));
        assert_eq!(run.generated(), 1);
    }

    #[test]
    fn eos_finishes_stop_and_is_not_counted() {
        let mut run = prefilled(3, 0, 8, 4, 1);
        run.apply_decode(Next::Top1(2), Verdict::Continue, &[], &[]);
        run.apply_decode(Next::Top1(0), Verdict::Eos, &[], &[]);
        assert_eq!(run.next_work(), Work::Done(Finish::Stop));
        assert_eq!(run.generated(), 1);
    }

    #[test]
    fn forced_close_tokens_run_before_sampling_resumes() {
        let mut run = prefilled(3, 0, 8, 10, 1);
        assert!(run.wants_top1());
        run.apply_decode(Next::Top1(4), Verdict::Continue, &[6, 7], &[]);
        assert!(!run.wants_top1(), "a queued forced token needs no argmax");
        assert_eq!(run.next_work(), Work::Decode { token: Some(6) });
        run.apply_decode(Next::Top1(4), Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Decode { token: Some(7) });
        run.apply_decode(Next::Top1(4), Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Decode { token: Some(4) });
    }

    #[test]
    fn a_device_argmax_feeds_the_next_decode_unless_a_forced_token_waits() {
        let mut run = prefilled(3, 0, 8, 10, 1);
        run.apply_decode(Next::Device, Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Decode { token: None });
        run.apply_decode(Next::Device, Verdict::Continue, &[9], &[]);
        assert_eq!(
            run.next_work(),
            Work::Decode { token: Some(9) },
            "a forced close token replaces the device argmax"
        );
    }

    #[test]
    fn deepseek4_draws_follow_the_singleton_stream_across_prefill_and_decode() {
        use hipfire_arch_deepseek4::sampling::{sample_token, Xorshift};
        let sampler = SamplerConfig {
            temperature: 0.8,
            top_p: 0.95,
            ..greedy()
        };
        let mut run = RequestRun::new(1, 0, 32, sampler, 1285);
        run.deepseek4_rng = Some((Xorshift::new(1285), 3));
        let mut reference = Xorshift::new(1285);
        let row = [0.1, 0.4, 0.2, 0.3];
        run.apply_prefill(1, Some(row.to_vec()), &[]).unwrap();
        for _ in 0..16 {
            let token = sample_token(&row, 0.8, 3, 0.95, &mut reference);
            assert_eq!(run.next_work(), Work::Decode { token: Some(token) });
            run.apply_decode(Next::Logits(row.to_vec()), Verdict::Continue, &[], &[]);
        }
    }

    #[test]
    fn minimax_preserves_the_legacy_seed_and_nucleus_stream() {
        use hipfire_arch_deepseek4::sampling::{sample_token, Xorshift};
        for seed in [0, 37] {
            let config = SamplerConfig {
                temperature: 0.8,
                top_p: 0.9,
                top_k: Some(1),
                ..greedy()
            };
            let mut run = RequestRun::new(1, 0, 16, config, seed)
                .with_route(crate::ar::GenerationRoute::MiniMaxAr, seed);
            let mut legacy = Xorshift::new(seed.into());
            for _ in 0..16 {
                let mut row = [0.1, 0.2, 0.3, 0.4];
                let expected = sample_token(&row, 0.8, 0, 0.9, &mut legacy);
                assert_eq!(run.sample(&mut row, &[]), expected);
            }
        }
    }

    #[test]
    fn sampled_requests_reproduce_per_seed_and_never_read_the_global_rng() {
        let sampled = SamplerConfig {
            temperature: 1.0,
            ..greedy()
        };
        let draw = |seed| {
            let mut run = RequestRun::new(1, 0, 64, sampled.clone(), seed);
            let flat = vec![0.0f32; 8];
            run.apply_prefill(1, Some(flat.clone()), &[]).unwrap();
            let mut ids = Vec::new();
            for _ in 0..32 {
                let Work::Decode { token: Some(token) } = run.next_work() else {
                    unreachable!()
                };
                ids.push(token);
                run.apply_decode(Next::Logits(flat.clone()), Verdict::Continue, &[], &[]);
            }
            ids
        };
        let a = draw(11);
        hipfire_runtime::llama::reset_cpu_sampler_rng(99);
        assert_eq!(a, draw(11), "same seed, same stream, global state ignored");
        assert_ne!(a, draw(12));
        assert!(
            a.iter().any(|&t| t != a[0]),
            "a flat row is actually sampled"
        );
    }

    #[test]
    fn host_sampling_applies_penalties_over_the_history() {
        let penalized = SamplerConfig {
            repeat_penalty: 100.0,
            repeat_window: 8,
            ..greedy()
        };
        let mut run = RequestRun::new(1, 0, 4, penalized, 1);
        assert!(!run.wants_top1());
        let mut first = row(3);
        first[2] = 0.9;
        run.apply_prefill(1, Some(first), &[3]).unwrap();
        assert_eq!(run.next_work(), Work::Decode { token: Some(2) });
    }

    /// Raon: the prompt's tokens are not penalized, generated ones are.
    #[test]
    fn generated_only_penalties_skip_the_prompt() {
        let penalized = SamplerConfig {
            repeat_penalty: 100.0,
            repeat_window: 8,
            ..greedy()
        };
        let mut run = RequestRun::new(1, 0, 4, penalized, 1).with_generated_only_penalties(true);
        let mut first = row(3);
        first[2] = 0.9;
        run.apply_prefill(1, Some(first), &[3]).unwrap();
        assert_eq!(run.next_work(), Work::Decode { token: Some(3) });
        let mut next = row(3);
        next[2] = 0.9;
        run.apply_decode(Next::Logits(next), Verdict::Continue, &[], &[3, 3]);
        assert_eq!(run.next_work(), Work::Decode { token: Some(2) });
    }

    #[test]
    fn budget_admission_clamps_and_refuses_before_start() {
        let no_fit = |max: usize, _: usize, _: usize| max;
        assert_eq!(admit_budget(10, 5, 16, no_fit), Ok(5));
        assert!(admit_budget(10, 6, 16, no_fit).is_err(), "10 + 6 + 1 > 16");
        assert!(admit_budget(10, 0, 64, no_fit).is_err());
        let fit = |max: usize, used: usize, cap: usize| max.min(cap - used);
        assert_eq!(admit_budget(10, 100, 16, fit), Ok(5));
        assert!(
            admit_budget(15, 100, 16, fit).is_err(),
            "a fit that leaves no decode row is refused"
        );
    }

    use std::cell::Cell;
    use std::rc::Rc;

    /// Forwards that follow a script: the decode of `t` leaves `t + 1` as the
    /// device argmax. A shared counter places an abort or failure at an exact
    /// forward; `rerun_from` contains every prompt failure at that start.
    struct FakeForwards {
        len: usize,
        tile: usize,
        position: usize,
        count: Rc<Cell<usize>>,
        fail_at: Vec<usize>,
        rerun_from: Option<usize>,
        /// The last token a decode ran (the device argmax source).
        last: u32,
    }

    struct FakeEmit {
        count: Rc<Cell<usize>>,
        abort_at: Option<usize>,
        eos: u32,
        emitted: Vec<u32>,
        history: Vec<u32>,
        prompt_commits: usize,
    }

    fn fakes(len: usize, tile: usize) -> (FakeForwards, FakeEmit) {
        let count = Rc::new(Cell::new(0));
        (
            FakeForwards {
                len,
                tile,
                position: 0,
                count: count.clone(),
                fail_at: Vec::new(),
                rerun_from: None,
                last: 0,
            },
            FakeEmit {
                count,
                abort_at: None,
                eos: 0,
                emitted: Vec::new(),
                history: Vec::new(),
                prompt_commits: 0,
            },
        )
    }

    impl FakeForwards {
        fn forward(&mut self) -> Result<(), String> {
            let n = self.count.get() + 1;
            self.count.set(n);
            if self.fail_at.contains(&n) {
                return Err(format!("forward {n} failed"));
            }
            Ok(())
        }
    }

    impl Forwards for FakeForwards {
        fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
            assert_eq!(rows.start, self.position);
            self.forward()?;
            self.position = (rows.start + self.tile).min(rows.end);
            Ok((self.position, (self.position == self.len).then(|| row(1))))
        }

        /// Greedy on the device: the decode of `t` leaves `t + 1` as the next
        /// row's argmax, which the following `None` decode runs.
        fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
            assert!(top1);
            self.forward()?;
            let ran = token.unwrap_or(self.last + 1);
            self.last = ran;
            Ok((ran, Next::Device))
        }

        fn prefill_rerun(&mut self) -> Result<Option<usize>, String> {
            if let Some(start) = self.rerun_from {
                self.position = start;
            }
            Ok(self.rerun_from)
        }
    }

    impl Emit for FakeEmit {
        fn commit_prompt(&mut self) {
            self.prompt_commits += 1;
        }

        fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
            self.emitted.push(token);
            self.history.push(token);
            let verdict = if token == self.eos {
                Verdict::Eos
            } else {
                Verdict::Continue
            };
            Ok((verdict, Vec::new()))
        }

        fn history(&self) -> &[u32] {
            &self.history
        }

        fn aborted(&self) -> bool {
            self.abort_at.is_some_and(|at| self.count.get() >= at)
        }
    }

    #[test]
    fn drive_runs_every_tile_then_decodes_to_the_budget() {
        let (mut fwd, mut emit) = fakes(10, 4);
        let mut run = RequestRun::new(10, 0, 3, greedy(), 1);
        assert_eq!(
            drive(&mut run, &mut fwd, &mut emit),
            Exit::Finished(Finish::Length)
        );
        assert_eq!(fwd.count.get(), 3 + 3, "three tiles, three decodes");
        assert_eq!(emit.emitted, [1, 2, 3]);
        assert_eq!(emit.prompt_commits, 1, "the prompt joins the history once");
    }

    #[test]
    fn drive_stops_on_eos_without_counting_it() {
        let (mut fwd, mut emit) = fakes(2, 8);
        emit.eos = 3;
        let mut run = RequestRun::new(2, 0, 10, greedy(), 1);
        assert_eq!(
            drive(&mut run, &mut fwd, &mut emit),
            Exit::Finished(Finish::Stop)
        );
        assert_eq!(emit.emitted, [1, 2, 3]);
        assert_eq!(run.generated(), 2);
    }

    #[test]
    fn drive_polls_abort_between_prefill_tiles() {
        let (mut fwd, mut emit) = fakes(10, 4);
        emit.abort_at = Some(1);
        let mut run = RequestRun::new(10, 0, 3, greedy(), 1);
        assert_eq!(drive(&mut run, &mut fwd, &mut emit), Exit::Aborted);
        assert_eq!(fwd.count.get(), 1, "no tile runs after the abort");
        assert!(emit.emitted.is_empty());
    }

    #[test]
    fn drive_polls_abort_between_decode_steps() {
        let (mut fwd, mut emit) = fakes(2, 8);
        emit.abort_at = Some(3);
        let mut run = RequestRun::new(2, 0, 10, greedy(), 1);
        assert_eq!(drive(&mut run, &mut fwd, &mut emit), Exit::Aborted);
        assert_eq!(emit.emitted, [1, 2]);
    }

    #[test]
    fn drive_turns_an_uncontained_failure_into_a_failed_exit_at_once() {
        for fail_at in [2, 4] {
            let (mut fwd, mut emit) = fakes(8, 4);
            fwd.fail_at = vec![fail_at];
            let mut run = RequestRun::new(8, 0, 10, greedy(), 1);
            assert_eq!(
                drive(&mut run, &mut fwd, &mut emit),
                Exit::Failed(format!("forward {fail_at} failed"))
            );
            assert_eq!(fwd.count.get(), fail_at, "nothing runs after the failure");
        }
    }

    #[test]
    fn a_contained_prompt_fault_reruns_the_prompt_once_from_the_replanned_start() {
        let (mut fwd, mut emit) = fakes(12, 4);
        fwd.fail_at = vec![2];
        fwd.rerun_from = Some(0);
        let mut run = RequestRun::new(12, 0, 2, greedy(), 1);
        assert_eq!(
            drive(&mut run, &mut fwd, &mut emit),
            Exit::Finished(Finish::Length)
        );
        // tile 1, failed tile 2, then three tiles from 0, then two decodes.
        assert_eq!(fwd.count.get(), 2 + 3 + 2);
        assert_eq!(emit.emitted, [1, 2]);

        let (mut fwd, mut emit) = fakes(12, 4);
        fwd.fail_at = vec![2, 4];
        fwd.rerun_from = Some(0);
        let mut run = RequestRun::new(12, 0, 2, greedy(), 1);
        assert_eq!(
            drive(&mut run, &mut fwd, &mut emit),
            Exit::Failed("forward 4 failed".into()),
            "a second fault is not rerun"
        );
    }

    #[test]
    fn a_prompt_rerun_after_prefill_is_refused() {
        let mut run = RequestRun::new(4, 0, 2, greedy(), 1);
        run.apply_prefill(4, Some(row(1)), &[]).unwrap();
        assert!(run.restart_prefill(0).is_err());
    }

    #[test]
    fn qwen35_auto_takes_single_device_ar_and_mtp_text_loads_only() {
        assert!(ENGINE_ROUTES.contains(&crate::ar::GenerationRoute::QwenAr));
        assert!(ENGINE_ROUTES.contains(&crate::ar::GenerationRoute::QwenDflash));
        assert!(qwen35_auto_text(true, true, false, None), "AR");
        assert!(qwen35_auto_text(true, true, false, Some("mtp")), "MTP");
        assert!(
            !qwen35_auto_text(true, true, false, Some("dflash")),
            "DFlash"
        );
        assert!(
            !qwen35_auto_text(true, false, false, None),
            "PP or dense TP"
        );
        assert!(!qwen35_auto_text(true, true, true, None), "vision tower");
        assert!(
            !qwen35_auto_text(false, true, false, None),
            "another family"
        );
    }
}
