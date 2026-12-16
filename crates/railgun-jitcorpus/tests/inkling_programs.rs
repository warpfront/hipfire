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
        ("gfx1201", 24, 976),
        ("gfx1100", 23, 1264),
        ("gfx1151", 24, 1024),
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
        // The frozen stock body still names the incumbent mix and hi/lo r1 modules, which the owned R9700
        // program replaces (the PM mix twins and the flat hi/lo object).
        &["inkling2_fuse", "inkling2_hilo_gemm"],
    ),
    ("gfx1100", &[]),
    (
        "gfx1151",
        // The frozen stock body still names the incumbent nt4r1 expert module, which the owned
        // Halo program replaces (the M1 module is registered).
        &["moe_grouped_qt44_a8_sym_gfx11"],
    ),
];

/// The modules of `p`'s node set the `arch` registry does not list.
fn unregistered(p: &EmbeddedProgram, arch: &str) -> BTreeSet<String> {
    let mut inv = inventory().unwrap();
    inv.programs.clear();
    inv.railgun_kernels.archs.retain(|a| a == arch);
    inv.add_program_nodes(p.id, arch, p.jsonl).unwrap();
    let err = plan(&inv, arch).err().unwrap_or_default();
    err.lines()
        .filter_map(|l| {
            let (_, rest) = l.split_once("module ")?;
            rest.strip_suffix(&format!(" is not in the {arch} registry"))
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn the_registry_gap_of_each_program_is_exactly_the_known_modules() {
    railgun_jitcorpus::install_product_defaults().unwrap();
    let mut wrong = Vec::new();
    for (arch, gap) in REGISTRY_GAP {
        let missing = unregistered(program(arch), arch);
        let want: BTreeSet<String> = gap.iter().map(|s| (*s).to_owned()).collect();
        if missing != want {
            wrong.push(format!(
                "{arch}: unregistered {:?}, listed {:?}",
                missing.difference(&want).collect::<Vec<_>>(),
                want.difference(&missing).collect::<Vec<_>>()
            ));
        }
    }
    // The owned gfx1100 programs name only registered modules (the owned twins and every
    // incumbent module they keep).
    for id in OWNED_PROGRAMS
        .map(|(id, ..)| id)
        .into_iter()
        .chain(OWNED_FUSED_PROGRAMS.map(|(id, ..)| id))
    {
        let missing = unregistered(owned_program(id), "gfx1100");
        if !missing.is_empty() {
            wrong.push(format!("{id}: unregistered {missing:?}"));
        }
    }
    for id in OWNED_HALO_PROGRAMS.map(|(id, ..)| id) {
        let missing = unregistered(owned_program(id), "gfx1151");
        if !missing.is_empty() {
            wrong.push(format!("{id}: unregistered {missing:?}"));
        }
    }
    for id in OWNED_R9_PROGRAMS
        .map(|(id, ..)| id)
        .into_iter()
        .chain(OWNED_R9_FUSED_PROGRAMS.map(|(id, ..)| id))
    {
        let missing = unregistered(owned_program(id), "gfx1201");
        if !missing.is_empty() {
            wrong.push(format!("{id}: unregistered {missing:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The M4b owned whole-step gfx1100 programs: `(id, distinct hipcc nodes, listed launches per
/// step, launches per token of the whole owned program)`. The listed nodes are the hipcc/JIT
/// ones only; the PeaceMaker twin nodes are pinned objects and are not corpus nodes: the 169 mix
/// launches (121 + 48), the 104 hilo controller/dyntap launches and the 48 router convert + SET
/// twin launches (which replace the incumbent `convert_f32_to_f16` + `gemm_mw16_set_wmma` pairs).
/// F16: 943 listed + 321 = 1264 per token; Q8: 1039 listed (F16 plus the 96 KV-write launches) +
/// 321 = 1360.
const OWNED_PROGRAMS: [(&str, usize, usize, usize); 2] = [
    ("inkling2-owned-decode-f16-gfx1100", 18, 943, 1264),
    ("inkling2-owned-decode-q8-gfx1100", 20, 1039, 1360),
];
const OWNED_PM_LAUNCHES: usize = 169 + 104 + 48;

fn owned_program(id: &str) -> &'static EmbeddedProgram {
    EMBEDDED_PROGRAMS
        .iter()
        .find(|p| p.id == id)
        .unwrap_or_else(|| panic!("{id} is not embedded"))
}

#[test]
fn the_owned_gfx1100_programs_are_the_incumbent_minus_the_substituted_nodes_plus_the_owned_twins() {
    const DROPPED: [&str; 10] = [
        "convert_f32_to_f16",
        "gemm_mw16_set_wmma",
        "inkling2_fz_mix_norm_rot_split_f32",
        "inkling2_fz_mix_norm_rot_f32",
        "inkling2_gemm_hilo_f32_r1_gfx11",
        "inkling2_gemm_hilo_h16_r1_gfx11",
        "inkling2_control_up_blend_hilo_gfx11",
        "inkling2_fz_route_row_f32",
        "inkling2_attn_fa2_partial_pos_gfx11",
        "inkling2_fz_attn_post_decode_f32",
    ];
    // The partial differs per KV codec; asserted below.
    const OWNED: [(&str, &str); 4] = [
        (
            "inkling2_gemm_hilo_f32_r1_own_gfx11",
            "inkling2_hilo_sink_gfx11",
        ),
        (
            "inkling2_fz_attn_post_decode_f32_own_gfx11",
            "inkling2_fuse_post_own_gfx11",
        ),
        (
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fuse_row_route_own_gfx11",
        ),
        (
            "inkling2_fz_route_prod_own_gfx11",
            "inkling2_fuse_row_route_own_gfx11",
        ),
    ];
    let incumbent = nodes(program("gfx1100"));
    for (id, distinct, listed, per_token) in OWNED_PROGRAMS {
        let q8 = id.contains("-q8-");
        let p = owned_program(id);
        assert_eq!(p.arch, "gfx1100", "{id}");
        let n = nodes(p);
        assert_eq!(n.len(), distinct, "{id} distinct nodes");
        assert_eq!(
            n.iter().map(|x| x.2).sum::<usize>(),
            listed,
            "{id} listed launches"
        );
        assert_eq!(
            listed + OWNED_PM_LAUNCHES,
            per_token,
            "{id} per-token launches"
        );
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, "gfx1100", p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), distinct, "{id}");
        let by: BTreeMap<&str, (&str, usize)> = n
            .iter()
            .map(|(s, m, c)| (s.as_str(), (m.as_str(), *c)))
            .collect();
        for s in DROPPED {
            assert!(!by.contains_key(s), "{id}: {s} is substituted");
        }
        for (s, m) in OWNED {
            assert_eq!(by[s], (m, 48), "{id}: {s}");
        }
        let (partial, module) = if q8 {
            (
                "inkling2_attn_fa2_partial_pos_own_gfx11_q8",
                "inkling2_attention_fa2_pos_own_gfx11_q8",
            )
        } else {
            (
                "inkling2_attn_fa2_partial_pos_own_gfx11",
                "inkling2_attention_fa2_pos_own_gfx11",
            )
        };
        assert_eq!(by[partial], (module, 48), "{id}");
        assert_eq!(
            by.contains_key("kv_cache_write_q8_0_ring"),
            q8,
            "{id}: Q8 writers"
        );
        if q8 {
            assert_eq!(
                by["kv_cache_write_q8_0_ring"],
                ("kv_cache_write_q8_0_ring", 80)
            );
            assert_eq!(by["kv_cache_write_q8_0"], ("kv_cache_write_q8_0", 16));
        }
        // Every other node is the incumbent's, unchanged.
        let kept: Vec<_> = n
            .iter()
            .filter(|x| incumbent.contains(x))
            .map(|x| x.0.as_str())
            .collect();
        let expect_kept = incumbent
            .iter()
            .filter(|x| !DROPPED.contains(&x.0.as_str()))
            .count();
        assert_eq!(kept.len(), expect_kept, "{id}: incumbent nodes kept");
    }
}

/// The lab route-row A/B programs: `(id, the owned program it derives from, distinct hipcc nodes,
/// listed launches per step, launches per token)`. Each is its owned list with the route-row pair
/// (`route_topk_own` + `route_prod_own`, 48 each) replaced by the one guarded fused node (48):
/// one distinct node and 48 launches fewer per list, 48 launches fewer per token.
const OWNED_FUSED_PROGRAMS: [(&str, &str, usize, usize, usize); 2] = [
    (
        "inkling2-owned-decode-f16-fused-gfx1100",
        "inkling2-owned-decode-f16-gfx1100",
        17,
        895,
        1216,
    ),
    (
        "inkling2-owned-decode-q8-fused-gfx1100",
        "inkling2-owned-decode-q8-gfx1100",
        19,
        991,
        1312,
    ),
];

#[test]
fn the_fused_owned_programs_are_the_owned_lists_with_the_route_pair_fused() {
    const PAIR: [&str; 2] = [
        "inkling2_fz_route_topk_own_gfx11",
        "inkling2_fz_route_prod_own_gfx11",
    ];
    const FUSED: &str = "inkling2_fz_route_row_f32_own_gfx11";
    for (id, base, distinct, listed, per_token) in OWNED_FUSED_PROGRAMS {
        let p = owned_program(id);
        assert_eq!(p.arch, "gfx1100", "{id}");
        let n = nodes(p);
        assert_eq!(n.len(), distinct, "{id} distinct nodes");
        assert_eq!(
            n.iter().map(|x| x.2).sum::<usize>(),
            listed,
            "{id} listed launches"
        );
        assert_eq!(
            listed + OWNED_PM_LAUNCHES,
            per_token,
            "{id} per-token launches"
        );
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, "gfx1100", p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), distinct, "{id}");
        // The fused node, and nothing of the pair.
        let fused: Vec<_> = n.iter().filter(|x| x.0 == FUSED).collect();
        assert_eq!(
            fused,
            [&(
                FUSED.to_owned(),
                "inkling2_fuse_row_route_fused_own".to_owned(),
                48
            )],
            "{id}"
        );
        assert!(n.iter().all(|x| !PAIR.contains(&x.0.as_str())), "{id}");
        // Every other node, count and the launch order is the owned list's.
        let strip = |v: Vec<(String, String, usize)>, drop: &[&str]| {
            v.into_iter()
                .filter(|x| !drop.contains(&x.0.as_str()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            strip(n.clone(), &[FUSED]),
            strip(nodes(owned_program(base)), &PAIR),
            "{id}: nodes other than the route row are {base}'s"
        );
        // The fused row takes the pair's place in the first-launch order.
        let at = |v: &[(String, String, usize)], s: &str| v.iter().position(|x| x.0 == s);
        let base_nodes = nodes(owned_program(base));
        assert_eq!(at(&n, FUSED), at(&base_nodes, PAIR[0]), "{id}: position");
    }
}

/// The Halo (exact gfx1151) owned whole-step programs: `(id, distinct hipcc nodes, listed
/// launches per step, launches per token of the whole owned program)`. The listed nodes are the
/// hipcc/JIT ones only; the 169 mix launches (121 + 48) and the 48 router twin launches (one per
/// visit, in place of the incumbent `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair) are pinned PM
/// twin objects and not corpus nodes. The closed census of receipts/halod/CENSUS.md with the router
/// pair replaced: F16 807 listed + 169 + 48 = 1024; Q8 903 listed (F16 plus the 96 KV-write
/// launches) + 169 + 48 = 1120.
const OWNED_HALO_PROGRAMS: [(&str, usize, usize, usize); 2] = [
    ("inkling2-owned-decode-f16-gfx1151", 23, 807, 1024),
    ("inkling2-owned-decode-q8-gfx1151", 25, 903, 1120),
];
const OWNED_HALO_PM_LAUNCHES: usize = 169 + 48;

#[test]
fn the_owned_gfx1151_programs_are_the_stock_body_with_every_open_family_closed() {
    // Incumbent nodes of the stock Halo body that are open (Unknown) or merged into a closure
    // object, or are the hipcc mix the pinned twins replace, or the router pair the PM router twin
    // replaces.
    const DROPPED: [&str; 12] = [
        "inkling2_fz_mix_norm_rot_split_f32",
        "inkling2_fz_mix_norm_rot_f32",
        "inkling2_fz_gemv_mq4v2_segs",
        "inkling2_gemm_hilo_f32_r1_gfx11",
        "inkling2_gemm_hilo_h16_r1_gfx11",
        "inkling2_control_up_blend_hilo_gfx11",
        "inkling2_fz_route_row_f32",
        "moe_grouped_qt44_a8_sym_gfx11_nt4r1",
        "inkling2_attn_fa2_partial_pos_gfx11",
        "inkling2_fz_attn_post_decode_f32",
        "convert_f32_to_f16",
        "gemm_mw16_set_wmma",
    ];
    // `(symbol, module, launches)` of each closure object; the partial differs per KV codec.
    const CLOSED: [(&str, &str, usize); 11] = [
        (
            "inkling2_fz_gemv_mq4v2_segs_flat",
            "inkling2_fuse_row_segs_flat_gfx11",
            48,
        ),
        (
            "inkling2_gemm_hilo_f32_r1_flat_gfx11",
            "inkling2_hilo_flat_gfx11",
            8,
        ),
        (
            "inkling2_gemm_hilo_h16_r1_flat_gfx11",
            "inkling2_hilo_flat_gfx11",
            48,
        ),
        (
            "inkling2_control_up_blend_hilo_flat_gfx11",
            "inkling2_hilo_flat_gfx11",
            48,
        ),
        (
            "inkling2_gemm_hilo_f32_r1_own_gfx11",
            "inkling2_hilo_sink_gfx11",
            48,
        ),
        (
            "inkling2_fz_attn_post_decode_f32_own_gfx11",
            "inkling2_fuse_post_own_gfx11",
            48,
        ),
        (
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fuse_row_route_own_gfx11",
            48,
        ),
        (
            "inkling2_fz_route_prod_own_gfx11",
            "inkling2_fuse_row_route_own_gfx11",
            48,
        ),
        (
            "moe_grouped_qt44_a8_sym_m1_gu",
            "moe_grouped_qt44_a8_sym_m1",
            48,
        ),
        (
            "moe_grouped_qt44_a8_sym_m1_down",
            "moe_grouped_qt44_a8_sym_m1",
            48,
        ),
        (
            "ffn_situ_grouped_rotate_i8_gfx1201",
            "ffn_grouped_activation_rotate_i8_gfx1201",
            48,
        ),
    ];
    let incumbent = nodes(program("gfx1151"));
    for (id, distinct, listed, per_token) in OWNED_HALO_PROGRAMS {
        let q8 = id.contains("-q8-");
        let p = owned_program(id);
        assert_eq!(p.arch, "gfx1151", "{id}");
        let n = nodes(p);
        assert_eq!(n.len(), distinct, "{id} distinct nodes");
        assert_eq!(
            n.iter().map(|x| x.2).sum::<usize>(),
            listed,
            "{id} listed launches"
        );
        assert_eq!(
            listed + OWNED_HALO_PM_LAUNCHES,
            per_token,
            "{id} per-token launches"
        );
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, "gfx1151", p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), distinct, "{id}");
        let by: BTreeMap<&str, (&str, usize)> = n
            .iter()
            .map(|(s, m, c)| (s.as_str(), (m.as_str(), *c)))
            .collect();
        for s in DROPPED {
            assert!(!by.contains_key(s), "{id}: {s} is closed");
        }
        for (s, m, c) in CLOSED {
            assert_eq!(by[s], (m, c), "{id}: {s}");
        }
        let (partial, module) = if q8 {
            (
                "inkling2_attn_fa2_partial_pos_own_gfx11_q8",
                "inkling2_attention_fa2_pos_own_gfx11_q8",
            )
        } else {
            (
                "inkling2_attn_fa2_partial_pos_own_gfx11",
                "inkling2_attention_fa2_pos_own_gfx11",
            )
        };
        assert_eq!(by[partial], (module, 48), "{id}");
        assert_eq!(
            by.contains_key("kv_cache_write_q8_0_ring"),
            q8,
            "{id}: Q8 writers"
        );
        if q8 {
            assert_eq!(by["kv_cache_write_q8_0_ring"], ("kv_cache_write_q8_0", 80));
            assert_eq!(by["kv_cache_write_q8_0"], ("kv_cache_write_q8_0", 16));
        }
        // Every other node is the incumbent's, unchanged.
        let kept = n.iter().filter(|x| incumbent.contains(x)).count();
        let expect_kept = incumbent
            .iter()
            .filter(|x| !DROPPED.contains(&x.0.as_str()))
            .count();
        assert_eq!(kept, expect_kept, "{id}: incumbent nodes kept");
    }
}

/// The R9700 (exact gfx1201) owned whole-step programs: `(id, distinct hipcc nodes, listed launches per
/// step, launches per token of the whole owned program)`. The listed nodes are the hipcc/JIT ones only; the
/// 169 mix launches (121 + 48) are pinned PM twin objects and not corpus nodes. The closed census
/// (`CENSUS.md` section 4, the route row as the owned top-k + producer pair): F16 855 listed + 169 = 1,024;
/// Q8 951 listed (F16 plus the 96 KV-write launches) + 169 = 1,120.
const OWNED_R9_PROGRAMS: [(&str, usize, usize, usize); 2] = [
    ("inkling2-owned-decode-f16-gfx1201", 23, 855, 1024),
    ("inkling2-owned-decode-q8-gfx1201", 25, 951, 1120),
];
const OWNED_R9_PM_LAUNCHES: usize = 169;

/// The lab route-row A/B programs of gfx1201: `(id, the owned program it derives from, distinct hipcc nodes,
/// listed launches per step, launches per token)`. Each is its owned list with the route-row pair (48 each)
/// replaced by the guarded fused node (48): F16 976 and Q8 1,072 launches per token.
const OWNED_R9_FUSED_PROGRAMS: [(&str, &str, usize, usize, usize); 2] = [
    (
        "inkling2-owned-decode-f16-fused-gfx1201",
        "inkling2-owned-decode-f16-gfx1201",
        22,
        807,
        976,
    ),
    (
        "inkling2-owned-decode-q8-fused-gfx1201",
        "inkling2-owned-decode-q8-gfx1201",
        24,
        903,
        1072,
    ),
];

#[test]
fn the_owned_gfx1201_programs_are_the_stock_body_with_every_open_family_closed() {
    // Incumbent nodes of the stock gfx1201 body that are open (Unknown) or merged into a closure object, or
    // are the hipcc mix the pinned twins replace.
    const DROPPED: [&str; 9] = [
        "inkling2_fz_mix_norm_rot_split_f32",
        "inkling2_fz_mix_norm_rot_f32",
        "inkling2_fz_gemv_mq4v2_segs",
        "inkling2_gemm_hilo_f32_r1",
        "inkling2_gemm_hilo_h16_r1",
        "inkling2_control_up_blend_hilo",
        "inkling2_fz_route_row_f32",
        "inkling2_attn_fa2_partial_pos_gfx1201",
        "inkling2_fz_attn_post_decode_f32",
    ];
    // `(symbol, module, launches)` of each closure object; the partial differs per KV codec.
    const CLOSED: [(&str, &str, usize); 8] = [
        (
            "inkling2_fz_gemv_mq4v2_segs_flat",
            "inkling2_fuse_row_segs_flat_gfx12",
            48,
        ),
        (
            "inkling2_gemm_hilo_f32_r1_flat_gfx12",
            "inkling2_hilo_gemm_flat_gfx12",
            56,
        ),
        (
            "inkling2_gemm_hilo_h16_r1_flat_gfx12",
            "inkling2_hilo_gemm_flat_gfx12",
            48,
        ),
        (
            "inkling2_control_up_blend_hilo_flat_gfx12",
            "inkling2_hilo_gemm_flat_gfx12",
            48,
        ),
        (
            "inkling2_fz_attn_post_decode_f32_own_gfx11",
            "inkling2_fuse_post_own_gfx11",
            48,
        ),
        (
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fuse_row_route_own_gfx11",
            48,
        ),
        (
            "inkling2_fz_route_prod_own_gfx11",
            "inkling2_fuse_row_route_own_gfx11",
            48,
        ),
        (
            "moe_grouped_qt44_a8_sym_m1_gu",
            "moe_grouped_qt44_a8_sym_m1",
            48,
        ),
    ];
    let incumbent = nodes(program("gfx1201"));
    for (id, distinct, listed, per_token) in OWNED_R9_PROGRAMS {
        let q8 = id.contains("-q8-");
        let p = owned_program(id);
        assert_eq!(p.arch, "gfx1201", "{id}");
        let n = nodes(p);
        assert_eq!(n.len(), distinct, "{id} distinct nodes");
        assert_eq!(
            n.iter().map(|x| x.2).sum::<usize>(),
            listed,
            "{id} listed launches"
        );
        assert_eq!(
            listed + OWNED_R9_PM_LAUNCHES,
            per_token,
            "{id} per-token launches"
        );
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, "gfx1201", p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), distinct, "{id}");
        let by: BTreeMap<&str, (&str, usize)> = n
            .iter()
            .map(|(s, m, c)| (s.as_str(), (m.as_str(), *c)))
            .collect();
        for s in DROPPED {
            assert!(!by.contains_key(s), "{id}: {s} is closed");
        }
        for (s, m, c) in CLOSED {
            assert_eq!(by[s], (m, c), "{id}: {s}");
        }
        let (partial, module) = if q8 {
            (
                "inkling2_attn_fa2_partial_pos_flat_gfx1201_q8",
                "inkling2_attention_fa2_pos_flat_gfx1201_q8",
            )
        } else {
            (
                "inkling2_attn_fa2_partial_pos_flat_gfx1201",
                "inkling2_attention_fa2_pos_flat_gfx1201",
            )
        };
        assert_eq!(by[partial], (module, 48), "{id}");
        assert_eq!(
            by.contains_key("kv_cache_write_q8_0_ring"),
            q8,
            "{id}: Q8 writers"
        );
        if q8 {
            assert_eq!(
                by["kv_cache_write_q8_0_ring"],
                ("kv_cache_write_q8_0_ring", 80)
            );
            assert_eq!(by["kv_cache_write_q8_0"], ("kv_cache_write_q8_0", 16));
        }
        // Every other node is the incumbent's, unchanged.
        let kept = n.iter().filter(|x| incumbent.contains(x)).count();
        let expect_kept = incumbent
            .iter()
            .filter(|x| !DROPPED.contains(&x.0.as_str()))
            .count();
        assert_eq!(kept, expect_kept, "{id}: incumbent nodes kept");
    }
}

#[test]
fn the_fused_owned_gfx1201_programs_are_the_owned_lists_with_the_route_pair_fused() {
    const PAIR: [&str; 2] = [
        "inkling2_fz_route_topk_own_gfx11",
        "inkling2_fz_route_prod_own_gfx11",
    ];
    const FUSED: &str = "inkling2_fz_route_row_f32_own_gfx11";
    for (id, base, distinct, listed, per_token) in OWNED_R9_FUSED_PROGRAMS {
        let p = owned_program(id);
        assert_eq!(p.arch, "gfx1201", "{id}");
        let n = nodes(p);
        assert_eq!(n.len(), distinct, "{id} distinct nodes");
        assert_eq!(
            n.iter().map(|x| x.2).sum::<usize>(),
            listed,
            "{id} listed launches"
        );
        assert_eq!(
            listed + OWNED_R9_PM_LAUNCHES,
            per_token,
            "{id} per-token launches"
        );
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, "gfx1201", p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), distinct, "{id}");
        // The fused node, and nothing of the pair.
        let fused: Vec<_> = n.iter().filter(|x| x.0 == FUSED).collect();
        assert_eq!(
            fused,
            [&(
                FUSED.to_owned(),
                "inkling2_fuse_row_route_fused_own".to_owned(),
                48
            )],
            "{id}"
        );
        assert!(n.iter().all(|x| !PAIR.contains(&x.0.as_str())), "{id}");
        // Every other node, count and the launch order is the owned list's.
        let strip = |v: Vec<(String, String, usize)>, drop: &[&str]| {
            v.into_iter()
                .filter(|x| !drop.contains(&x.0.as_str()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            strip(n.clone(), &[FUSED]),
            strip(nodes(owned_program(base)), &PAIR),
            "{id}: nodes other than the route row are {base}'s"
        );
        // The fused row takes the pair's place in the first-launch order.
        let at = |v: &[(String, String, usize)], s: &str| v.iter().position(|x| x.0 == s);
        let base_nodes = nodes(owned_program(base));
        assert_eq!(at(&n, FUSED), at(&base_nodes, PAIR[0]), "{id}: position");
    }
}

/// The qt49 (3-bit-GU artifact) programs: `(gu49 id, the qt44 program it derives from, arch)`.
const GU49_PROGRAMS: [(&str, &str, &str); 13] = [
    (
        "inkling2-ar-decode-gu49-gfx1201",
        "inkling2-ar-decode-gfx1201",
        "gfx1201",
    ),
    (
        "inkling2-ar-decode-gu49-gfx1100",
        "inkling2-ar-decode-gfx1100",
        "gfx1100",
    ),
    (
        "inkling2-ar-decode-gu49-gfx1151",
        "inkling2-ar-decode-gfx1151",
        "gfx1151",
    ),
    (
        "inkling2-owned-decode-f16-gu49-gfx1100",
        "inkling2-owned-decode-f16-gfx1100",
        "gfx1100",
    ),
    (
        "inkling2-owned-decode-q8-gu49-gfx1100",
        "inkling2-owned-decode-q8-gfx1100",
        "gfx1100",
    ),
    (
        "inkling2-owned-decode-f16-fused-gu49-gfx1100",
        "inkling2-owned-decode-f16-fused-gfx1100",
        "gfx1100",
    ),
    (
        "inkling2-owned-decode-q8-fused-gu49-gfx1100",
        "inkling2-owned-decode-q8-fused-gfx1100",
        "gfx1100",
    ),
    (
        "inkling2-owned-decode-f16-gu49-gfx1151",
        "inkling2-owned-decode-f16-gfx1151",
        "gfx1151",
    ),
    (
        "inkling2-owned-decode-q8-gu49-gfx1151",
        "inkling2-owned-decode-q8-gfx1151",
        "gfx1151",
    ),
    (
        "inkling2-owned-decode-f16-gu49-gfx1201",
        "inkling2-owned-decode-f16-gfx1201",
        "gfx1201",
    ),
    (
        "inkling2-owned-decode-q8-gu49-gfx1201",
        "inkling2-owned-decode-q8-gfx1201",
        "gfx1201",
    ),
    (
        "inkling2-owned-decode-f16-fused-gu49-gfx1201",
        "inkling2-owned-decode-f16-fused-gfx1201",
        "gfx1201",
    ),
    (
        "inkling2-owned-decode-q8-fused-gu49-gfx1201",
        "inkling2-owned-decode-q8-fused-gfx1201",
        "gfx1201",
    ),
];

const QT44_GU: &str = "moe_grouped_qt44_a8_sym_m1_gu";
const QT49_GU: (&str, &str) = (
    "moe_grouped_qt49_a8_sym_m1_gu",
    "moe_grouped_qt49_a8_sym_m1",
);
const NT4R1_QT44: &str = "moe_grouped_qt44_a8_sym_gfx11_nt4r1";

/// Each gu49 program is its qt44 program with exactly the gate/up expert node swapped for the qt49 twin, at the
/// same position and with the same launch count: every other node, count and the launch order is unchanged, so
/// the per-step launch total is the qt44 program's. The stock Halo body splits its grouped qt44 entry (48 of its
/// 96 expert launches stay the down launches) and adds the qt49 one-row twin for gate/up (the qt44 twin binds on
/// gfx1151 only inside the owned scope, the qt49 twin outside it too).
#[test]
fn the_gu49_programs_are_the_qt44_programs_with_the_gate_up_node_swapped() {
    for (id, base_id, arch) in GU49_PROGRAMS {
        let (p, base) = (owned_program(id), owned_program(base_id));
        assert_eq!((p.arch, base.arch), (arch, arch), "{id}");
        let (n, b) = (nodes(p), nodes(base));
        let total = |v: &[(String, String, usize)]| v.iter().map(|x| x.2).sum::<usize>();
        assert_eq!(total(&n), total(&b), "{id}: launches per step");
        let stock_halo = base_id == "inkling2-ar-decode-gfx1151";
        let at = b
            .iter()
            .position(|x| x.0 == if stock_halo { NT4R1_QT44 } else { QT44_GU })
            .unwrap_or_else(|| panic!("{base_id}: no gate/up expert node"));
        let mut want = b.clone();
        if stock_halo {
            assert_eq!(
                want[at].2, 96,
                "{base_id}: gate/up and down share the entry"
            );
            want[at].2 = 48;
            want.insert(at + 1, (QT49_GU.0.to_owned(), QT49_GU.1.to_owned(), 48));
        } else {
            assert_eq!(want[at].2, 48, "{base_id}");
            want[at] = (QT49_GU.0.to_owned(), QT49_GU.1.to_owned(), 48);
        }
        assert_eq!(n, want, "{id}");
        // The node set parses and names one module per symbol.
        let mut inv = inventory().unwrap();
        inv.add_program_nodes(p.id, arch, p.jsonl).unwrap();
        assert_eq!(inv.sequence_sets[0].nodes.len(), want.len(), "{id}");
        // The down node is still the qt44 one-row entry (or the qt44 grouped entry of the stock Halo body).
        if !stock_halo {
            assert!(
                n.iter()
                    .any(|x| x.0 == "moe_grouped_qt44_a8_sym_m1_down" && x.2 == 48),
                "{id}: down stays qt44"
            );
            assert!(
                n.iter().all(|x| x.0 != QT44_GU),
                "{id}: no qt44 gate/up node"
            );
        }
    }
}

/// A qt44 artifact never names a qt49 object: none of the qt44 programs mentions one.
#[test]
fn the_qt44_programs_name_no_qt49_object() {
    for (_, base_id, _) in GU49_PROGRAMS {
        let base = owned_program(base_id);
        assert!(!base.jsonl.contains("qt49"), "{base_id}");
    }
}

/// The modules of each gu49 program the `arch` registry does not list: the qt49 M1 module is registered on
/// every owned arch beside the qt44 one (gfx1100 / gfx1151 body block, gfx1201 owned block), so the gu49 programs
/// keep exactly their qt44 programs' gaps (the incumbent modules the owned programs replace).
#[test]
fn the_registry_gap_of_each_gu49_program_is_its_qt44_programs() {
    railgun_jitcorpus::install_product_defaults().unwrap();
    let mut wrong = Vec::new();
    for (id, base_id, arch) in GU49_PROGRAMS {
        let want = unregistered(owned_program(base_id), arch);
        let got = unregistered(owned_program(id), arch);
        if got != want {
            wrong.push(format!("{id}: unregistered {got:?}, expected {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
