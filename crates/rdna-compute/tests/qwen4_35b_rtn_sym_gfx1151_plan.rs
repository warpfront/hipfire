// SPDX-License-Identifier: Apache-2.0
// HIPF-2237 / HIPF-2253 S2: CPU-only pins for the walked gfx1151 route plan of
// qwen4-35b-a3b.mq4-xts-rtn-sym. No compiler process, no HIP, no GPU.
//
// The plan preloads the kernel closure of this header on gfx1151 so no
// hipModuleLoad runs mid-decode (the HIPF-2237 stall site). These tests pin
// the plan to the real header fixture so a row drop, a layout edit or a
// max_seq edit cannot survive review:
//   - the header layout digest equals the plan's `#! layout` (mutant M4);
//   - the plan applies at every walked context and both specs, with the
//     pinned entry counts (mutants M3, M5: row drops);
//   - the plan refuses above the walked max_seq and outside the walked axes
//     (mutant M6);
//   - the key rows are planned: the captured stall module
//     (logit_penalty_table_rows) and the long-prompt modules the first walk
//     missed (review blocker B1 of HIPF-2253) and the long-context modules the
//     full route_plan_walk.py axis set found (HIPF-2258).
use rdna_compute::kernel_registry::{
    route_entries_sealed, route_layout_sha256, walked_route_plans, KernelSpecRoute,
    KernelTensorMeta, RegistryError, RouteKernelInput, RouteSeal, WalkedRoutePlan,
};
use rdna_compute::{DType, FeatureFlags};
use std::path::Path;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/jit-a3/header-35b-a3b-rtn-sym.json"
);
/// `#! layout` of route_plans/qwen4-35b-a3b.mq4-xts-rtn-sym.gfx1151.tsv.
const LAYOUT: &str = "231ea3e38cfb39618c2a9741cd37ba94c2fb6983107e3c3818f09b1201effc15";
/// Pinned entry counts of the plan (HIP + embedded rows per spec route).
/// Update these when the plan is re-walked; a row drop must fail here.
const AR_ENTRIES: usize = 53;
const NATIVE_MTP_ENTRIES: usize = 56;
/// Every context the walks ran at (`#! walked_max_seq`). The plan must
/// apply at each of them.
const WALKED_CONTEXTS: &[usize] = &[16384, 1048576];
/// The walked max_seq ceiling (`#! max_seq`). Loads above it are refused.
const WALKED_MAX_SEQ: usize = 1048576;

fn dtype(tag: u64) -> DType {
    match tag {
        1 => DType::F16,
        2 => DType::F32,
        3 => DType::Q8_0,
        6 => DType::HFQ4G256,
        13 => DType::MQ4G256,
        15 => DType::MQ6G256,
        16 => DType::BF16,
        44 => DType::MQ4G256V2,
        47 => DType::MQ6G256V2,
        48 => DType::MQ5G256V2,
        49 => DType::MQ3G256V2,
        50 => DType::MQ2G256V2,
        53 => DType::MQ4G128V2,
        54 => DType::Raw,
        55 => DType::FP8E4M3B128,
        56 => DType::FP8E4M3PT,
        other => panic!("header fixture quant tag {other} has no test mapping"),
    }
}

fn header() -> Vec<(String, DType, Vec<usize>)> {
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(Path::new(FIXTURE)).unwrap()).unwrap();
    assert_eq!(value["arch_id"].as_u64().unwrap(), 16);
    value["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["name"].as_str().unwrap().to_owned(),
                dtype(t["quant_tag"].as_u64().unwrap()),
                t["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect(),
            )
        })
        .collect()
}

fn metas(header: &[(String, DType, Vec<usize>)]) -> Vec<KernelTensorMeta<'_>> {
    header
        .iter()
        .map(|(name, dtype, shape)| KernelTensorMeta {
            name,
            dtype: *dtype,
            shape,
        })
        .collect()
}

fn builtin_flags(arch: &str) -> FeatureFlags {
    let resolved = hipfire_config::resolve(std::iter::empty()).unwrap();
    let config = hipfire_config::ProcessConfig::from_resolved(&resolved).unwrap();
    FeatureFlags::from_process_config(arch, &config)
}

fn plan() -> &'static WalkedRoutePlan {
    let mut plans = walked_route_plans()
        .unwrap()
        .iter()
        .filter(|p| p.model_arch == 16 && p.arch == "gfx1151" && p.layout == LAYOUT);
    let plan = plans
        .next()
        .unwrap_or_else(|| panic!("no walked gfx1151 plan for layout {LAYOUT}"));
    assert!(plans.next().is_none(), "two plans for layout {LAYOUT}");
    plan
}

/// The walked policy axes, as the loader resolves them for this route.
fn walked_axes() -> Vec<(&'static str, String)> {
    vec![
        ("qsa", "q8".into()),
        ("kv_backend", "vmm".into()),
        ("gdn", "f32".into()),
        ("qsa_f16_arena", "off".into()),
        ("qsa_pooled_bf16", "off".into()),
    ]
}

fn input<'a>(
    tensors: &'a [KernelTensorMeta<'a>],
    flags: &'a FeatureFlags,
    axes: &'a [(&'a str, String)],
    max_seq: usize,
    spec: KernelSpecRoute,
) -> RouteKernelInput<'a> {
    let axis = |name: &str| {
        axes.iter()
            .find(|(n, _)| *n == name)
            .map_or("", |(_, v)| v.as_str())
    };
    RouteKernelInput {
        arch: "gfx1151",
        model_arch: 16,
        tensors,
        n_heads: 0,
        n_kv_heads: 0,
        head_dim: 0,
        max_seq,
        prefill_chunk_rows: 0,
        kv_k: axis("qsa"),
        kv_v: axis("qsa"),
        state_quant: axis("gdn"),
        spec,
        host_mapped_experts: false,
        retained_decode: true,
        hipcc_extra_flags: &flags.hipcc_extra_flags,
        flags,
        route_axes: axes,
        hc8_sidecar: false,
    }
}

#[test]
fn header_layout_digest_matches_the_plan() {
    let header = header();
    let tensors = metas(&header);
    assert_eq!(route_layout_sha256(&tensors), LAYOUT);
    assert_eq!(plan().layout, LAYOUT);
}

#[test]
fn plan_applies_at_every_walked_context_and_spec() {
    let header = header();
    let tensors = metas(&header);
    let flags = builtin_flags("gfx1151");
    let axes = walked_axes();
    for &max_seq in WALKED_CONTEXTS {
        for (spec, expected) in [
            (KernelSpecRoute::Ar, AR_ENTRIES),
            (KernelSpecRoute::NativeMtp, NATIVE_MTP_ENTRIES),
        ] {
            let (route_plan, seal) =
                route_entries_sealed(&input(&tensors, &flags, &axes, max_seq, spec))
                    .unwrap_or_else(|e| panic!("{spec:?} max_seq {max_seq} refused: {e:?}"));
            assert_eq!(
                seal,
                RouteSeal::Open("qwen3.8-flash-next"),
                "{spec:?} max_seq {max_seq}"
            );
            assert_eq!(
                route_plan.entries.len(),
                expected,
                "{spec:?} max_seq {max_seq}: entry count changed; re-walk or update the pin"
            );
            // Cross-route symbol ownership: no symbol is planned twice.
            let mut seen = std::collections::BTreeMap::new();
            for entry in &route_plan.entries {
                for symbol in entry.symbols() {
                    assert!(
                        seen.insert(*symbol, entry.module()).is_none(),
                        "{spec:?} max_seq {max_seq}: symbol {symbol} planned twice"
                    );
                }
            }
        }
    }
}

#[test]
fn plan_refuses_above_the_walked_context_and_outside_the_axes() {
    let header = header();
    let tensors = metas(&header);
    let flags = builtin_flags("gfx1151");
    let axes = walked_axes();
    for spec in [KernelSpecRoute::Ar, KernelSpecRoute::NativeMtp] {
        match route_entries_sealed(&input(&tensors, &flags, &axes, WALKED_MAX_SEQ + 1, spec)) {
            Err(RegistryError::UnsupportedRoute(reason)) => {
                assert!(reason.contains("above the walked"), "{reason}")
            }
            other => panic!("{spec:?} above the walked max_seq must refuse: {other:?}"),
        }
    }
    let mut legacy = walked_axes();
    legacy[1].1 = "legacy".into();
    match route_entries_sealed(&input(
        &tensors,
        &flags,
        &legacy,
        WALKED_MAX_SEQ,
        KernelSpecRoute::NativeMtp,
    )) {
        Err(RegistryError::UnsupportedRoute(reason)) => {
            assert!(reason.contains("kv_backend"), "{reason}")
        }
        other => panic!("kv_backend=legacy must refuse: {other:?}"),
    }
}

#[test]
fn key_rows_are_planned() {
    let plan = plan();
    let has = |module: &str, symbol: &str, native_mtp: bool| {
        plan.rows.iter().any(|row| {
            row.module == module
                && row.native_mtp == native_mtp
                && row.symbols.iter().any(|s| *s == symbol)
        })
    };
    // The captured HIPF-2237 stall module, both spec routes.
    assert!(has(
        "logit_penalty_table",
        "logit_penalty_table_rows",
        false
    ));
    assert!(has("logit_penalty_table", "logit_penalty_table_rows", true));
    // The long-prompt modules the first walk missed (HIPF-2253 blocker B1).
    for (module, symbol) in [
        (
            "hyper_read_up_wmma_gfx1151_v2_k256",
            "hyper_read_up_wmma_bf16_gfx1151_v2_k256",
        ),
        (
            "qwen4_hc_down_fused_gfx1151_m256",
            "qwen4_hc_down_fused_m256_gfx1151",
        ),
        ("qsa_decode_splitk_q8_g8", "qsa_decode_splitk_partial_q8_g8"),
        ("qsa_decode_splitk", "qsa_decode_splitk_combine_lds_f32"),
    ] {
        assert!(
            has(module, symbol, true),
            "native_mtp row {module}/{symbol} missing"
        );
    }
    // The long-context QSA filter trio: first bound by the 101k-token prompt of the
    // full axis walk (HIPF-2258), both spec routes.
    for native_mtp in [false, true] {
        for symbol in [
            "qsa_filter_threshold",
            "qsa_filter_compact",
            "qsa_filter_finish",
        ] {
            assert!(
                has("qsa_filter_select", symbol, native_mtp),
                "native_mtp={native_mtp} row qsa_filter_select/{symbol} missing"
            );
        }
    }
    // The 8-row select scorer the MTP verify binds past the filter trio's block limit
    // (945k-token prompt of the deep walk, HIPF-2258).
    assert!(has(
        "tensor_ops",
        "indexed_attention_select_scores_rows8_f32",
        true
    ));
    // The embedded down-combine twins (v1 walked first, v2 added by the re-walk).
    assert!(has(
        "moe_down_combine_grouped_bf16in_pm_gfx1151",
        "moe_down_combine_grouped_bf16in_pm_gfx1151",
        true
    ));
    assert!(has(
        "moe_down_combine_grouped_bf16in_v2_pm_gfx1151",
        "moe_down_combine_grouped_bf16in_v2_pm_gfx1151",
        true
    ));
    // The symbol gaps the review found (get_function-only, but pinned here).
    assert!(has("qwen4_gemv_q8g", "gemv_q8g_rows_g8_o1_r5", true));
    assert!(has("qwen4_gemv_q8g", "gemv_q8g_rows_g8_o2_r4_mtp", true));
}
