// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The Inkling-2-Mini frozen plain-AR decode programs (`inkling2-ar-decode-<arch>`): the hipcc
//! (symbol, module) node sets the product default launches per exact arch, as the census of one
//! frozen eager step recorded them (`decode_step_hw::frozen_launch_inventory_is_the_exact_target_set`
//! under `HIPFIRE_MODULE_LOAD_AUDIT=1`). CPU only.
use std::collections::{BTreeMap, BTreeSet};

use railgun_jitcorpus::{inventory, plan, EmbeddedProgram, EMBEDDED_PROGRAMS};

const MIX: &str = "inkling2_fz_mix_norm_rot_f32";
const MIX_SPLIT: &str = "inkling2_fz_mix_norm_rot_split_f32";

fn program(arch: &str) -> &'static EmbeddedProgram {
    let id = format!("inkling2-ar-decode-{arch}");
    EMBEDDED_PROGRAMS
        .iter()
        .find(|p| p.id == id)
        .unwrap_or_else(|| panic!("{id} is not embedded"))
}

/// `(symbol, module, launches per step)` in first-launch order.
fn nodes(p: &EmbeddedProgram) -> Vec<(String, String, usize)> {
    p.jsonl
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            assert_eq!(v["kind"], "kernel");
            (
                v["symbol"].as_str().unwrap().to_owned(),
                v["module"].as_str().unwrap().to_owned(),
                v["launches"].as_u64().unwrap() as usize,
            )
        })
        .collect()
}

fn symbols(arch: &str) -> BTreeSet<String> {
    nodes(program(arch)).into_iter().map(|n| n.0).collect()
}

#[test]
fn every_inkling_program_parses_and_matches_the_census_launch_count() {
    // 976 body launches on gfx1201, 1264 on gfx1100 (route_row + fused down producer) and 1024 on
    // gfx1151 (those plus the one-row projections and the folded o GEMV).
    for (arch, distinct, launches) in [
        ("gfx1201", 22, 976),
        ("gfx1100", 22, 1264),
        ("gfx1151", 23, 1024),
    ] {
        let p = program(arch);
        assert_eq!(p.arch, arch);
        let n = nodes(p);
        assert_eq!(n.len(), distinct, "{arch} distinct nodes");
        assert_eq!(n.iter().map(|x| x.2).sum::<usize>(), launches, "{arch}");
        // One module per symbol (a node set must name one object per node).
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, arch, p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), distinct);
    }
}

#[test]
fn the_mix_nodes_are_named_by_every_arch_with_their_step_counts() {
    for arch in ["gfx1201", "gfx1100", "gfx1151"] {
        let by: BTreeMap<String, (String, usize)> = nodes(program(arch))
            .into_iter()
            .map(|(s, m, n)| (s, (m, n)))
            .collect();
        assert_eq!(by[MIX], ("inkling2_fuse".into(), 121), "{arch}");
        assert_eq!(by[MIX_SPLIT], ("inkling2_fuse".into(), 48), "{arch}");
    }
}

#[test]
fn the_arch_variants_differ_exactly_where_the_body_selects() {
    let (x, a, h) = (symbols("gfx1201"), symbols("gfx1100"), symbols("gfx1151"));
    let diff = |p: &BTreeSet<String>, q: &BTreeSet<String>| -> Vec<String> {
        p.difference(q).cloned().collect()
    };
    // The two gfx11 bodies differ in the plain GEMV entry and the grouped-expert tile, and
    // gfx1151 alone runs the one-row projections and the folded o GEMV (gfx1100's fused
    // `segs` / `conv_res` are not bitwise the split leaf, so its body keeps the split GEMVs).
    assert_eq!(
        diff(&a, &h),
        [
            "gemv_mq4g256v2",
            "moe_grouped_qt44_a8_sym_m1_down",
            "moe_grouped_qt44_a8_sym_m1_gu"
        ]
    );
    assert_eq!(
        diff(&h, &a),
        [
            "gemv_mq4g256v2_multirow_r2",
            "inkling2_fz_gemv_conv_res",
            "inkling2_fz_gemv_mq4v2_segs",
            "moe_grouped_qt44_a8_sym_gfx11_nt4r1"
        ]
    );
    // Every exact card runs the fused route row: no split top-k / scatter / slot producer.
    for s in [
        "inkling2_fz_route_row_f32",
        "ffn_situ_grouped_rotate_i8_gfx1201",
    ] {
        assert!(x.contains(s) && a.contains(s) && h.contains(s), "{s}");
    }
    for s in [
        "ffn_moe_router_topk_f32",
        "ink_pf_rotate_awq_slots",
        "moe_scatter_fused_k8",
    ] {
        assert!(!x.contains(s) && !a.contains(s) && !h.contains(s), "{s}");
    }
    for s in ["inkling2_fz_gemv_mq4v2_segs", "inkling2_fz_gemv_conv_res"] {
        assert!(x.contains(s) && !a.contains(s) && h.contains(s), "{s}");
    }
}

/// Modules of the node set the registry does not list yet, per arch. `from-cache` / `build` cannot
/// key them until the registry owner adds them; when one is added this test names it so the entry
/// leaves the list.
const REGISTRY_GAP: &[(&str, &[&str])] = &[
    (
        "gfx1201",
        &[
            "copy_rows_strided_f32",
            "inkling2_attention_fa2_pos",
            "inkling2_embed",
            "inkling2_fuse",
            "inkling2_fuse_post",
            "inkling2_fuse_row",
            "inkling2_hilo_gemm",
            "logit_softcap_f32",
            "moe_grouped_qt44_a8_sym_gfx12",
        ],
    ),
    (
        "gfx1100",
        &[
            "ffn_grouped_activation_rotate_i8_gfx1201",
            "inkling2_attention_fa2_pos_gfx11",
            "inkling2_embed",
            "inkling2_fuse",
            "inkling2_fuse_post",
            "inkling2_fuse_row",
            "inkling2_hilo_gemm_gfx11",
            "logit_softcap_f32",
            "moe_grouped_qt44_a8_sym_m1",
        ],
    ),
    (
        "gfx1151",
        &[
            "ffn_grouped_activation_rotate_i8_gfx1201",
            "ffn_moe_combine_policy",
            "inkling2_attention_fa2_pos_gfx11",
            "inkling2_embed",
            "inkling2_fuse",
            "inkling2_fuse_post",
            "inkling2_fuse_row",
            "inkling2_hilo_gemm_gfx11",
            "logit_softcap_f32",
            "moe_grouped_qt44_a8_sym_gfx11",
        ],
    ),
];

#[test]
fn the_registry_gap_of_each_program_is_exactly_the_known_modules() {
    railgun_jitcorpus::install_product_defaults().unwrap();
    let mut wrong = Vec::new();
    for (arch, gap) in REGISTRY_GAP {
        let p = program(arch);
        let mut inv = inventory().unwrap();
        inv.programs.clear();
        inv.railgun_kernels.archs.retain(|a| a == arch);
        inv.add_program_nodes(p.id, arch, p.jsonl).unwrap();
        let err = plan(&inv, arch).err().unwrap_or_default();
        let missing: BTreeSet<String> = err
            .lines()
            .filter_map(|l| {
                let (_, rest) = l.split_once("module ")?;
                rest.strip_suffix(&format!(" is not in the {arch} registry"))
            })
            .map(str::to_owned)
            .collect();
        let want: BTreeSet<String> = gap.iter().map(|s| (*s).to_owned()).collect();
        if missing != want {
            wrong.push(format!(
                "{arch}: unregistered {:?}, listed {:?}",
                missing.difference(&want).collect::<Vec<_>>(),
                want.difference(&missing).collect::<Vec<_>>()
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
