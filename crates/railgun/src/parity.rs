// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! RedlineParity census: the order on boundary strengths and the two digests a parity census is pinned by.
//!
//! The census compares, boundary by boundary, the plan a program is SERVED with (the admitted G4 plan plus any
//! caller obligation, e.g. the Inkling-2 head `System`) against the boundaries shipped Redline's retained PM4
//! tape emits for the same body. This module is the pure part of that: no device, no table, no policy.
//!
//! * [`strength`] / [`not_weaker`]: a boundary is `(wait, acquire)`. The sort key is `3 * acquire + wait`
//!   (acquire dominates); the weaker-than test is the PRODUCT order (`wait >= wait` and `acquire >= acquire`),
//!   so an incomparable pair counts as weaker (fail closed).
//! * [`owned_table_digest`]: what a runtime recomputes from the program and its served plan. Covers the arch,
//!   the node count, per node the symbol and the code object digest, per boundary `(wait, acquire, split,
//!   hazard mask)`. It deliberately excludes grids, blocks, LDS, caps, bases, binding sizes, resource ordinals
//!   and receipt digests: the boundary table is a function of the symbol sequence and its effects, not of the
//!   KV capacity or the decode bucket, so one digest covers every cap and bucket of a (codec, route-row mode).
//! * [`redline_table_digest`]: the lab-only reference side, one word per boundary of the same index domain
//!   (`None` where Redline has no site, e.g. the owned route-row split's internal boundary). It is pinned next
//!   to the owned digest in the census record; a runtime never recomputes it (Redline's decisions need the
//!   recorder and a device).

use sha2::{Digest, Sha256};

use crate::kernel::KernelProgram;
use crate::plan::{Edge, Hazard, Pm4Plan, Rung, Visibility};

const OWNED_DOMAIN: &[u8] = b"railgun-g4-parity-census-v1";
const REDLINE_DOMAIN: &[u8] = b"railgun-g4-parity-redline-v1";

/// What shipped Redline emits before one dispatch: the `CS_PARTIAL_FLUSH` wait and the acquire rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedlineWord {
    pub wait: bool,
    pub acquire: Rung,
}

/// The acquire code used in both digests: none 0, InterNode 1, System 2.
fn rung_code(r: Rung) -> u8 {
    match r {
        Rung::None => 0,
        Rung::InterNode => 1,
        Rung::System => 2,
    }
}

/// The total sort key of a boundary: `3 * acquire + wait`, in 0..=7 with 6 unused (acquire dominates).
pub fn strength(wait: bool, acquire: Rung) -> u8 {
    3 * rung_code(acquire) + wait as u8
}

/// `owned` is at least as strong as `redline` in the product order: it waits wherever Redline waits and
/// acquires at least Redline's rung. A pair that is only comparable by the sort key is NOT enough.
pub fn not_weaker(owned: Visibility, redline: RedlineWord) -> bool {
    (owned.wait_idle || !redline.wait) && owned.acquire >= redline.acquire
}

/// The index of the first served boundary weaker than Redline's word for it (`None` words are boundaries
/// Redline has no site for and are never weaker), or an error when the two disagree on the boundary count.
pub fn first_weaker(
    served: &Pm4Plan,
    redline: &[Option<RedlineWord>],
) -> Result<Option<usize>, String> {
    if served.boundaries.len() != redline.len() {
        return Err(format!(
            "served plan has {} boundaries, the Redline table {}",
            served.boundaries.len(),
            redline.len()
        ));
    }
    Ok(served
        .boundaries
        .iter()
        .zip(redline)
        .enumerate()
        .skip(1)
        .find(|(_, (b, r))| r.is_some_and(|r| !not_weaker(b.visibility, r)))
        .map(|(j, _)| j))
}

/// Bit 0 RAW, 1 WAR, 2 WAW, 3 writer-side WAR: the hazard kinds that ended at a boundary.
fn hazard_mask(edges: &[Edge]) -> u8 {
    edges.iter().fold(0, |m, e| {
        m | match e.hazard {
            Hazard::Raw => 1,
            Hazard::War => 2,
            Hazard::Waw => 4,
            Hazard::WarPreWriter => 8,
        }
    })
}

fn field(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The parity census digest of `program` served as `served` (the plan AFTER every caller obligation).
/// Length-prefixed SHA-256 over: domain, arch, node count, per node `(symbol, artifact sha256)`, per boundary
/// `[wait, acquire code, split, hazard mask]` (boundary 0 is the entry).
///
/// Refuses a plan of another node count.
pub fn owned_table_digest(program: &KernelProgram, served: &Pm4Plan) -> Result<String, String> {
    if served.boundaries.len() != program.nodes.len() {
        return Err("plan and program disagree on the node count".into());
    }
    let nodes: Vec<(&str, &str)> = program
        .nodes
        .iter()
        .map(|n| {
            let artifact = n.kref.as_ref().map_or("", |k| k.artifact_sha256.as_str());
            (n.symbol.as_str(), artifact)
        })
        .collect();
    let bounds: Vec<[u8; 4]> = served
        .boundaries
        .iter()
        .map(|b| {
            [
                b.visibility.wait_idle as u8,
                rung_code(b.visibility.acquire),
                b.split as u8,
                hazard_mask(&b.edges),
            ]
        })
        .collect();
    Ok(owned_digest(&program.arch, &nodes, &bounds))
}

/// The byte layout of [`owned_table_digest`] over plain words (the census tool's reference vectors use it).
fn owned_digest(arch: &str, nodes: &[(&str, &str)], bounds: &[[u8; 4]]) -> String {
    let mut h = Sha256::new();
    field(&mut h, OWNED_DOMAIN);
    field(&mut h, arch.as_bytes());
    field(&mut h, &(nodes.len() as u64).to_le_bytes());
    for (symbol, artifact) in nodes {
        field(&mut h, symbol.as_bytes());
        field(&mut h, artifact.as_bytes());
    }
    for b in bounds {
        field(&mut h, b);
    }
    hex(&h.finalize())
}

/// The Redline reference digest of one census cell: domain, arch, boundary count, per boundary
/// `[wait, acquire code, site]` (`site` 0 and wait/acquire 0 where Redline has no site). Boundary 0 is the
/// entry (`None` or the entry System word, whichever the census recorded; it must be one value per census).
pub fn redline_table_digest(arch: &str, words: &[Option<RedlineWord>]) -> String {
    let mut h = Sha256::new();
    field(&mut h, REDLINE_DOMAIN);
    field(&mut h, arch.as_bytes());
    field(&mut h, &(words.len() as u64).to_le_bytes());
    for w in words {
        let bytes = match w {
            Some(w) => [w.wait as u8, rung_code(w.acquire), 1],
            None => [0, 0, 0],
        };
        field(&mut h, &bytes);
    }
    hex(&h.finalize())
}

// ------------------------------------------------------------------ head obligation

/// The dispatches before which Redline's shipped gfx12 tape emits `WaitIdle + System` by the name of the
/// consumer (`GFX12-WAR-AUDIT` section 3: a writer-name keyed pre-dispatch acquire; the destination page was
/// never VMEM-loaded, so the planner derives only `InterNode` there). Redline's census on the real recapture
/// has exactly one such boundary: node 973 `mq_rotate_x` (F16) and node 1069 (Q8).
pub const HEAD_OBLIGATION_SYMBOLS: [&str; 2] = ["mq_rotate_x", "fused_silu_mul_mq_rotate"];

/// The boundary indices of `program` the head obligation covers (boundary `j` precedes node `j`; node 0's
/// entry acquire is already `System`).
pub fn head_obligation_sites(program: &KernelProgram) -> Vec<usize> {
    program
        .nodes
        .iter()
        .enumerate()
        .filter(|(j, n)| *j > 0 && HEAD_OBLIGATION_SYMBOLS.contains(&n.symbol.as_str()))
        .map(|(j, _)| j)
        .collect()
}

/// Strengthen the boundary before every [`head_obligation_sites`] node of an exact-gfx1201 plan to
/// `WaitIdle + System`: the owned program keeps Redline's name-keyed pre-dispatch System as an explicit
/// obligation of its own (the attached G4 plan derives `WaitIdle + InterNode` there). A stronger boundary is
/// legal for the plan guard (it floors, never equates). Returns the sites.
pub fn apply_head_obligation(program: &KernelProgram, plan: &mut Pm4Plan) -> Vec<usize> {
    let sites = head_obligation_sites(program);
    for &j in &sites {
        let v = &mut plan.boundaries[j].visibility;
        v.wait_idle = true;
        v.acquire = Rung::System;
    }
    sites
}

/// The obligation as a check: `WaitIdle + System` before every head site, else the error names the node.
pub fn check_head_obligation(
    program: &KernelProgram,
    plan: &Pm4Plan,
) -> Result<Vec<usize>, String> {
    let sites = head_obligation_sites(program);
    for &j in &sites {
        let v = plan
            .boundaries
            .get(j)
            .ok_or_else(|| format!("head obligation: the plan has no boundary {j}"))?
            .visibility;
        if !(v.wait_idle && v.acquire == Rung::System) {
            return Err(format!(
                "head obligation: the boundary before {} (node {j}) is {v:?}, not WaitIdle + System \
                 (Redline's name-keyed pre-dispatch acquire)",
                program.nodes[j].symbol
            ));
        }
    }
    Ok(sites)
}

// ------------------------------------------------------------------ census cells and pins

/// The weight codec of an Inkling-2 owned decode program (the census cell's first axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum Codec {
    F16,
    Q8,
}

/// The route-row mode of an owned decode program (the census cell's second axis): the fused row
/// (`inkling2_fz_route_row_f32*`, one launch) or the split row (`route_topk_own` -> `route_prod_own`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum RouteRow {
    Fused,
    Split,
}

/// The (codec, route-row mode) of an Inkling-2 owned decode program, read from its node symbols: Q8 iff a
/// `kv_cache_write_q8_0*` node exists; split iff a `route_topk_own*` node exists, fused iff a
/// `inkling2_fz_route_row_f32*` node exists. `None` for a program that is neither (and for one that is
/// both): no census cell. Only a name; every digest binds the full symbol sequence, so a wrong class can
/// only refuse.
pub fn classify_program(program: &KernelProgram) -> Option<(Codec, RouteRow)> {
    let has = |prefix: &str| program.nodes.iter().any(|n| n.symbol.starts_with(prefix));
    let codec = if has("kv_cache_write_q8_0") {
        Codec::Q8
    } else {
        Codec::F16
    };
    let (split, fused) = (
        has("inkling2_fz_route_topk_own"),
        has("inkling2_fz_route_row_f32"),
    );
    match (split, fused) {
        (true, false) => Some((codec, RouteRow::Split)),
        (false, true) => Some((codec, RouteRow::Fused)),
        _ => None,
    }
}

/// The parity census of one (arch, codec, route-row mode): the pinned served-plan digests and, where a
/// Redline census exists, the shape of the Redline tape the digests were reviewed against.
#[derive(Clone, Copy, Debug)]
pub struct PinnedCensus<'a> {
    pub arch: &'static str,
    pub codec: Codec,
    pub route: RouteRow,
    /// [`owned_table_digest`] values of the SERVED plan (candidate + head obligation) that a runtime may
    /// attach under `RedlineParity`. EMPTY = refuse: no captured owned program, or no per-boundary census.
    pub owned_digests: &'a [&'a str],
    /// The same for a NON-ORIGIN card: the served plan with [`apply_route_split_system`] applied (the route-split
    /// boundaries that carry a writer-side WAR and have no Redline site lowered to `WaitIdle + System`). Equal to
    /// `owned_digests` for a fused program (nothing to lower). EMPTY = refuse off the origin card.
    pub non_origin_digests: &'a [&'a str],
    /// Redline's boundary table for the same body, `None` where no Redline census exists.
    pub redline: Option<RedlineProfile>,
    /// [`redline_table_digest`] of `redline` (pinned beside the owned digest; recomputed by a test).
    pub redline_digest: &'a str,
}

/// Redline's per-boundary words as a sparse encoding over a body of `nodes` launches: every internal
/// boundary is `WaitIdle + InterNode` except the listed ones; boundary 0 is the entry `System` with no wait.
/// `nodes` counts the OWNED program's nodes, so the index domain is the owned one (`no_site` boundaries are
/// the owned route-row split's internal boundary, which Redline never runs).
#[derive(Clone, Copy, Debug)]
pub struct RedlineProfile {
    pub nodes: usize,
    /// `WaitIdle + System` (the name-keyed pre-dispatch acquire).
    pub system: &'static [usize],
    /// No wait and no acquire (Redline's independent pairs).
    pub empty: &'static [usize],
    /// No Redline site.
    pub no_site: &'static [usize],
}

impl RedlineProfile {
    /// The per-boundary words, boundary 0 first.
    pub fn words(&self) -> Vec<Option<RedlineWord>> {
        let mut w: Vec<Option<RedlineWord>> = vec![
            Some(RedlineWord {
                wait: true,
                acquire: Rung::InterNode
            });
            self.nodes
        ];
        w[0] = Some(RedlineWord {
            wait: false,
            acquire: Rung::System,
        });
        for &j in self.system {
            w[j] = Some(RedlineWord {
                wait: true,
                acquire: Rung::System,
            });
        }
        for &j in self.empty {
            w[j] = Some(RedlineWord {
                wait: false,
                acquire: Rung::None,
            });
        }
        for &j in self.no_site {
            w[j] = None;
        }
        w
    }
}

const Q8_FUSED_EMPTY: &[usize] = &[
    7, 26, 44, 62, 80, 99, 123, 142, 160, 178, 196, 215, 233, 252, 270, 288, 306, 325, 353, 379,
    404, 429, 454, 480, 505, 531, 556, 581, 606, 632, 663, 689, 714, 739, 764, 790, 815, 841, 866,
    891, 916, 942, 963, 982, 1000, 1018, 1036, 1055,
];
const Q8_SPLIT_EMPTY: &[usize] = &[
    7, 27, 46, 65, 84, 104, 129, 149, 168, 187, 206, 226, 245, 265, 284, 303, 322, 342, 371, 398,
    424, 450, 476, 503, 529, 556, 582, 608, 634, 661, 693, 720, 746, 772, 798, 825, 851, 878, 904,
    930, 956, 983, 1005, 1025, 1044, 1063, 1082, 1102,
];
const Q8_SPLIT_NO_SITE: &[usize] = &[
    16, 35, 54, 73, 92, 112, 138, 157, 176, 195, 214, 234, 254, 273, 292, 311, 330, 350, 383, 409,
    435, 461, 487, 514, 541, 567, 593, 619, 645, 672, 705, 731, 757, 783, 809, 836, 863, 889, 915,
    941, 967, 994, 1014, 1033, 1052, 1071, 1090, 1110,
];
const F16_SPLIT_NO_SITE: &[usize] = &[
    14, 31, 48, 65, 82, 100, 124, 141, 158, 175, 192, 210, 228, 245, 262, 279, 296, 314, 345, 369,
    393, 417, 441, 466, 491, 515, 539, 563, 587, 612, 643, 667, 691, 715, 739, 764, 789, 813, 837,
    861, 885, 910, 928, 945, 962, 979, 996, 1014,
];

const X1100_F16_SPLIT_NO_SITE: &[usize] = &[
    19, 41, 63, 85, 107, 130, 159, 181, 203, 225, 247, 270, 293, 315, 337, 359, 381, 404, 440, 469,
    498, 527, 556, 586, 616, 645, 674, 703, 732, 762, 798, 827, 856, 885, 914, 944, 974, 1003,
    1032, 1061, 1090, 1120, 1143, 1165, 1187, 1209, 1231, 1254,
];
const X1100_Q8_SPLIT_NO_SITE: &[usize] = &[
    21, 45, 69, 93, 117, 142, 173, 197, 221, 245, 269, 294, 319, 343, 367, 391, 415, 440, 478, 509,
    540, 571, 602, 634, 666, 697, 728, 759, 790, 822, 860, 891, 922, 953, 984, 1016, 1048, 1079,
    1110, 1141, 1172, 1204, 1229, 1253, 1277, 1301, 1325, 1350,
];
const X1100_Q8_SPLIT_EMPTY: &[usize] = &[
    10, 35, 59, 83, 107, 132, 162, 187, 211, 235, 259, 284, 308, 333, 357, 381, 405, 430, 464, 496,
    527, 558, 589, 621, 652, 684, 715, 746, 777, 809, 846, 878, 909, 940, 971, 1003, 1034, 1066,
    1097, 1128, 1159, 1191, 1218, 1243, 1267, 1291, 1315, 1340,
];

/// The pinned parity censuses, every (arch, codec, route-row mode) cell there is.
///
/// * gfx1201 Q8 fused / split: the two `owned_table_digest` values of the real device-prepared owned
///   programs (one value per route mode over all 552 captured rows, four buckets, caps,
///   rounds, processes and builds), with the Redline census of R1 (validated against the real tape).
/// * gfx1201 F16 fused / split: the served owned programs of the R9700 (`xtx_g4_parity_capture`, 2026-12-03:
///   bucket A, cap 2053, one process each) censused against the retained Redline
///   gfx12 tape of the same process with `scripts/railgun/g4-ib-census.py --arch gfx1201`: zero owned boundaries
///   weaker than Redline's, and the Redline profile read from the real tape reproduces the pinned profile digests
///   below (as it does for the Q8 cells, whose owned digests the same capture reproduces). The non-origin split
///   digest is the one with the 47 route-split writer-side boundaries at System; a fused program has nothing to
///   lower.
/// * gfx1100 F16 / Q8 split: the served owned programs of the XTX (`xtx_g4_parity_capture`,
///   2026-12-04: bucket A, cap 2053, one process each, the router convert + SET pair one PM twin node) censused
///   against the retained Redline tape of the same body, dispatch-aligned after the 48 route-split boundaries (no
///   Redline site) are dropped and each router twin node is counted as the two Redline dispatches it replaces (the
///   Redline boundary between them has no owned counterpart), geometry-checked on every other dispatch
///   (`scripts/railgun/g4-ib-census.py`). The Redline profiles are in the owned index domain (1264 / 1360 nodes).
///   Zero owned boundaries are weaker than Redline's; Q8 is stronger at the 48 K/V writer pairs Redline leaves
///   un-fenced. gfx1100 has no relaxed writer-side row, so the non-origin digest equals the origin digest. The fused
///   route-row program is lab-only on gfx1100, has no capture and stays EMPTY: it refuses under `RedlineParity`.
/// * The qt49 gate/up programs (`-gu49-`: the qt44 programs with `moe_grouped_qt44_a8_sym_m1_gu` replaced by
///   `moe_grouped_qt49_a8_sym_m1_gu`) are pinned beside the qt44 ones in the same SPLIT cells, by the same
///   procedure and the same Redline profiles (the real tapes of both arches reproduce the qt44 profile digests, and
///   zero owned boundaries are weaker than Redline's), on gfx1201 (F16 and Q8, origin and non-origin digests) and
///   gfx1100 (F16 and Q8). The gu49 FUSED programs stay unpinned: the fused route-row mode is lab-only and
///   `FusedRouteRowM1Gu` names only the qt44 consumer, so a gu49 fused program refuses under `RedlineParity`.
pub const PINNED_CENSUS: &[PinnedCensus<'static>] = &[
    PinnedCensus {
        arch: "gfx1201",
        codec: Codec::Q8,
        route: RouteRow::Fused,
        owned_digests: &["8b77ea5e69f9134f0ab58511b92d81921b17f27c50021b227209a24e12aad2b1"],
        non_origin_digests: &["8b77ea5e69f9134f0ab58511b92d81921b17f27c50021b227209a24e12aad2b1"],
        redline: Some(RedlineProfile {
            nodes: 1072,
            system: &[1069],
            empty: Q8_FUSED_EMPTY,
            no_site: &[],
        }),
        redline_digest: "1c6e330e9023606458a635064cc08a2bad144139b2ac924c9f73aa5f655c603f",
    },
    PinnedCensus {
        arch: "gfx1201",
        codec: Codec::Q8,
        route: RouteRow::Split,
        owned_digests: &[
            "d36881526ecd71cea836cd565706cf7a8c72006707948c22be38f765642229a4",
            // qt49 gate/up (`-gu49-` program).
            "16a96b2aab845ffc7634302229ba526c6e89679a833fb489a9592a155fdc7526",
        ],
        non_origin_digests: &[
            "89bc3ee3b0bb104c8b25efb33f151a7be3ea3b2590325a3f9e396ea32d5b5414",
            "0f003def8fc79bd96ad12077fff89829ee7589903e17b003ff49b73991bb7813",
        ],
        redline: Some(RedlineProfile {
            nodes: 1120,
            system: &[1117],
            empty: Q8_SPLIT_EMPTY,
            no_site: Q8_SPLIT_NO_SITE,
        }),
        redline_digest: "73d7334d0813ed739cd8ff30677fbb9b4158f0a4b5ee0c61bfbb1e2851b7b927",
    },
    PinnedCensus {
        arch: "gfx1201",
        codec: Codec::F16,
        route: RouteRow::Fused,
        owned_digests: &["0a23d201af5e7cc81e44f9baa2453b99431c0c239f105cbb2c73189eaa3d71cb"],
        non_origin_digests: &["0a23d201af5e7cc81e44f9baa2453b99431c0c239f105cbb2c73189eaa3d71cb"],
        redline: Some(RedlineProfile {
            nodes: 976,
            system: &[973],
            empty: &[],
            no_site: &[],
        }),
        redline_digest: "07dd7cbf2c9f2d342f6a9ea2adb0f5352ae37741476b2ce64bfb32dec852dff1",
    },
    PinnedCensus {
        arch: "gfx1201",
        codec: Codec::F16,
        route: RouteRow::Split,
        owned_digests: &[
            "fd93a950e5604c1ea9c6e8ecd516aebd8593f463c14dda476111b46f3bdadd1b",
            // qt49 gate/up (`-gu49-` program).
            "17280383309bd33df8bd4fb6b31546d6931aee6299c214f2213a92b2dce6d4e1",
        ],
        non_origin_digests: &[
            "da5e90a0600af5513bf1bc3407b20bed78a0f68f6abfc42cd0df07f68662cf7c",
            "bee2e38d021399bff3eab46b3887af738d5f9092427480f5dd6dc1b8764a559a",
        ],
        redline: Some(RedlineProfile {
            nodes: 1024,
            system: &[1021],
            empty: &[],
            no_site: F16_SPLIT_NO_SITE,
        }),
        redline_digest: "85c34dc1e86d18251b62e8fd54d95c71b45949b9eb5817ec773a98ab0da2f46b",
    },
    PinnedCensus {
        arch: "gfx1100",
        codec: Codec::F16,
        route: RouteRow::Fused,
        owned_digests: &[],
        non_origin_digests: &[],
        redline: None,
        redline_digest: "",
    },
    PinnedCensus {
        arch: "gfx1100",
        codec: Codec::F16,
        route: RouteRow::Split,
        owned_digests: &[
            "ddf13274d81221827461d854cb16df15b47b2f31e41f47044bc58f697ba94174",
            // qt49 gate/up (`-gu49-` program).
            "e9463b9a1fe011de4bf162a388b47592cef2b181802aacd517e28b8f77c95fdc",
        ],
        // gfx1100 has no relaxed writer-side row: nothing is lowered off the origin card.
        non_origin_digests: &[
            "ddf13274d81221827461d854cb16df15b47b2f31e41f47044bc58f697ba94174",
            "e9463b9a1fe011de4bf162a388b47592cef2b181802aacd517e28b8f77c95fdc",
        ],
        redline: Some(RedlineProfile {
            nodes: 1264,
            system: &[],
            empty: &[],
            no_site: X1100_F16_SPLIT_NO_SITE,
        }),
        redline_digest: "de205d250b56b3091d07924eb77ce56ff6312e21df770b06562c6f3231e7bc19",
    },
    PinnedCensus {
        arch: "gfx1100",
        codec: Codec::Q8,
        route: RouteRow::Fused,
        owned_digests: &[],
        non_origin_digests: &[],
        redline: None,
        redline_digest: "",
    },
    PinnedCensus {
        arch: "gfx1100",
        codec: Codec::Q8,
        route: RouteRow::Split,
        owned_digests: &[
            "df6446988ad9aee8d6f0c19314db66e3134c8a1c65bdb5bfda7ca1c8b3ff511b",
            // qt49 gate/up (`-gu49-` program).
            "bfa7014cca0a77bb8325983668ea9878086d47013b485b0b749eff5be6434561",
        ],
        // gfx1100 has no relaxed writer-side row: nothing is lowered off the origin card.
        non_origin_digests: &[
            "df6446988ad9aee8d6f0c19314db66e3134c8a1c65bdb5bfda7ca1c8b3ff511b",
            "bfa7014cca0a77bb8325983668ea9878086d47013b485b0b749eff5be6434561",
        ],
        redline: Some(RedlineProfile {
            nodes: 1360,
            system: &[],
            empty: X1100_Q8_SPLIT_EMPTY,
            no_site: X1100_Q8_SPLIT_NO_SITE,
        }),
        redline_digest: "285919e49526849ea8ebdfefd4f6f4765e8ca65e8635e28f345f94c7143b0d99",
    },
];

// ------------------------------------------------------------------ owned-only hazard classes

/// The four boundary classes the owned program exercises that Redline's body does not
/// (48 sites each, 192 over both route modes). Redline fences them with the same
/// `WaitIdle + InterNode` the owned plan does, but the KERNELS on either side differ (twin producer or
/// consumer, or an owned-only boundary), so the "Redline already ships this rung here" argument does not
/// cover them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum OwnedOnlyClass {
    /// `gemm_hilo_f32_r1_flat` -> `attn_post_decode_own`: SMEM read-after-write at a twin consumer.
    TwinConsumerSmemRaw,
    /// `route_topk_own` -> `route_prod_own`: the route-split program's own boundary (no Redline site).
    RouteTopkProd,
    /// `attn_fa2_partial_pos_flat` -> `attn_fa2_merge_pos`: SMEM-only RAW, twin producer.
    PartialMergePos,
    /// `route_row_own` -> `moe_grouped_qt44_a8_sym_m1_gu` (fused route row): SMEM-only RAW, twin producer.
    FusedRouteRowM1Gu,
}

impl OwnedOnlyClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::TwinConsumerSmemRaw => {
                "twin-consumer SMEM RAW (hilo_r1_flat -> attn_post_decode_own)"
            }
            Self::RouteTopkProd => "route-split boundary (route_topk_own -> route_prod_own)",
            Self::PartialMergePos => {
                "SMEM-only RAW (attn_fa2_partial_pos_flat -> attn_fa2_merge_pos)"
            }
            Self::FusedRouteRowM1Gu => {
                "SMEM-only RAW (route_row_own -> moe_grouped_qt44_a8_sym_m1_gu)"
            }
        }
    }
}

/// `(class, producer symbols, consumer symbols)`: the symbol spellings of the real device-prepared Q8
/// programs, plus the Q8-less partial spelling an F16 program would use (**[INFERENCE]**: no F16 owned
/// capture exists; an F16 program is refused by its empty digest list either way).
const OWNED_ONLY_PAIRS: &[(OwnedOnlyClass, &[&str], &[&str])] = &[
    (
        OwnedOnlyClass::TwinConsumerSmemRaw,
        &["inkling2_gemm_hilo_f32_r1_flat_gfx12"],
        &["inkling2_fz_attn_post_decode_f32_own_gfx11"],
    ),
    (
        OwnedOnlyClass::RouteTopkProd,
        &["inkling2_fz_route_topk_own_gfx11"],
        &["inkling2_fz_route_prod_own_gfx11"],
    ),
    (
        OwnedOnlyClass::PartialMergePos,
        &[
            "inkling2_attn_fa2_partial_pos_flat_gfx1201_q8",
            "inkling2_attn_fa2_partial_pos_flat_gfx1201",
        ],
        &["inkling2_attn_fa2_merge_pos_gfx1201"],
    ),
    (
        OwnedOnlyClass::FusedRouteRowM1Gu,
        &["inkling2_fz_route_row_f32_own_gfx11"],
        &["moe_grouped_qt44_a8_sym_m1_gu"],
    ),
];

/// The boundaries of `program` (boundary `j` precedes node `j`) between a node pair of an owned-only class.
pub fn owned_only_sites(program: &KernelProgram) -> Vec<(usize, OwnedOnlyClass)> {
    let mut out = Vec::new();
    for j in 1..program.nodes.len() {
        let (prev, cur) = (
            program.nodes[j - 1].symbol.as_str(),
            program.nodes[j].symbol.as_str(),
        );
        for (class, producers, consumers) in OWNED_ONLY_PAIRS {
            if producers.contains(&prev) && consumers.contains(&cur) {
                out.push((j, *class));
            }
        }
    }
    out
}

/// The route-split boundaries `RedlineParity` lowers to `WaitIdle + System` on a NON-ORIGIN card: every
/// `route_topk_own` -> `route_prod_own` boundary whose plan edges include a writer-side WAR (`WarPreWriter`).
/// They have no Redline site (Redline runs the fused row), so Redline's rung at the same position cannot
/// stand behind the relaxed writer-side row there, which only the origin card's `war_pre_writer` and
/// `pw_motif` probe rows back. 47 of the 48 such boundaries of a gfx1201 split program carry the edge; the
/// 48th carries a RAW alone and keeps `InterNode`.
pub fn route_split_writer_sites(program: &KernelProgram, plan: &Pm4Plan) -> Vec<usize> {
    owned_only_sites(program)
        .into_iter()
        .filter(|(j, class)| {
            *class == OwnedOnlyClass::RouteTopkProd
                && plan
                    .boundaries
                    .get(*j)
                    .is_some_and(|b| b.edges.iter().any(|e| e.hazard == Hazard::WarPreWriter))
        })
        .map(|(j, _)| j)
        .collect()
}

/// Lower the [`route_split_writer_sites`] of `plan` to `WaitIdle + System`. Returns the sites.
pub fn apply_route_split_system(program: &KernelProgram, plan: &mut Pm4Plan) -> Vec<usize> {
    let sites = route_split_writer_sites(program, plan);
    for &j in &sites {
        let v = &mut plan.boundaries[j].visibility;
        v.wait_idle = true;
        v.acquire = Rung::System;
    }
    sites
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::tests::{launch, ptr};
    use crate::kernel::{author, MemClass::*};
    use crate::plan::{plan, CacheTable, RowPolicy};

    /// n_k loads X_k stores X_{k+1}: RAW at every boundary (the g4 chain program).
    fn chain() -> KernelProgram {
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let x = |k: u64| 0x7000_0000 + (k << 24);
        author(
            "gfx1201",
            &(0..6)
                .map(|k| launch(&[(0, x(k)), (8, x(k + 1))], 16, two.clone()))
                .collect::<Vec<_>>(),
        )
    }

    fn served(p: &KernelProgram) -> Pm4Plan {
        plan(
            p,
            &CacheTable::for_arch("gfx1201").unwrap(),
            RowPolicy::TierD,
        )
    }

    fn word(wait: bool, acquire: Rung) -> Option<RedlineWord> {
        Some(RedlineWord { wait, acquire })
    }

    #[test]
    fn the_sort_key_is_acquire_major_and_the_weaker_test_is_the_product_order() {
        use Rung::*;
        let keys: Vec<u8> = [
            (false, None),
            (true, None),
            (false, InterNode),
            (true, InterNode),
            (false, System),
            (true, System),
        ]
        .iter()
        .map(|&(w, a)| strength(w, a))
        .collect();
        assert_eq!(keys, vec![0, 1, 3, 4, 6, 7]);
        let vis = |wait_idle, acquire| Visibility {
            wait_idle,
            acquire,
            pre_writer: false,
        };
        // Equal and stronger pass.
        assert!(not_weaker(
            vis(true, InterNode),
            RedlineWord {
                wait: true,
                acquire: InterNode
            }
        ));
        assert!(not_weaker(
            vis(true, System),
            RedlineWord {
                wait: true,
                acquire: InterNode
            }
        ));
        assert!(not_weaker(
            vis(true, InterNode),
            RedlineWord {
                wait: false,
                acquire: None
            }
        ));
        // Weaker acquire, or no wait where Redline waits, fails.
        assert!(!not_weaker(
            vis(true, InterNode),
            RedlineWord {
                wait: true,
                acquire: System
            }
        ));
        assert!(!not_weaker(
            vis(false, InterNode),
            RedlineWord {
                wait: true,
                acquire: InterNode
            }
        ));
        // Incomparable (a stronger acquire without the wait) is weaker: fail closed.
        assert!(strength(false, System) > strength(true, InterNode));
        assert!(!not_weaker(
            vis(false, System),
            RedlineWord {
                wait: true,
                acquire: InterNode
            }
        ));
    }

    #[test]
    fn a_boundary_below_redline_is_found_by_index() {
        let p = chain();
        let mut pl = served(&p);
        // The product table at TierD: every internal boundary is wait + InterNode (RAW row).
        let mut redline: Vec<Option<RedlineWord>> = vec![None];
        redline.extend((1..p.nodes.len()).map(|_| word(true, Rung::InterNode)));
        assert_eq!(first_weaker(&pl, &redline), Ok(None));
        // Redline keeps System before node 3 (the Inkling-2 head shape): the plan is weaker there.
        redline[3] = word(true, Rung::System);
        assert_eq!(first_weaker(&pl, &redline), Ok(Some(3)));
        // The caller obligation (System at 3) closes it.
        pl.boundaries[3].visibility.acquire = Rung::System;
        assert_eq!(first_weaker(&pl, &redline), Ok(None));
        // A boundary count mismatch is an error, not a pass.
        assert!(first_weaker(&pl, &redline[1..]).is_err());
        // A boundary Redline has no site for is never weaker.
        redline[2] = None;
        pl.boundaries[2].visibility = Visibility::default();
        assert_eq!(first_weaker(&pl, &redline), Ok(None));
    }

    #[test]
    fn the_owned_digest_binds_the_served_table_and_ignores_what_a_cap_changes() {
        let p = chain();
        let pl = served(&p);
        let d = owned_table_digest(&p, &pl).unwrap();
        assert_eq!(d.len(), 64);
        assert_eq!(d, owned_table_digest(&p, &served(&p)).unwrap());
        // One boundary strengthened, weakened, or its split flag moved: another digest.
        let mut up = served(&p);
        up.boundaries[2].visibility.acquire = Rung::System;
        assert_ne!(d, owned_table_digest(&p, &up).unwrap());
        let mut down = served(&p);
        down.boundaries[2].visibility.wait_idle = false;
        assert_ne!(d, owned_table_digest(&p, &down).unwrap());
        let mut split = served(&p);
        split.boundaries[2].split = !split.boundaries[2].split;
        assert_ne!(d, owned_table_digest(&p, &split).unwrap());
        // A hazard kind that ends at a boundary is bound.
        let mut edges = served(&p);
        edges.boundaries[2].edges.clear();
        assert_ne!(d, owned_table_digest(&p, &edges).unwrap());
        // A symbol or a code object digest is bound.
        let mut sym = chain();
        sym.nodes[1].symbol.push('x');
        assert_ne!(d, owned_table_digest(&sym, &pl).unwrap());
        let mut art = chain();
        art.nodes[1].kref.as_mut().unwrap().artifact_sha256 = "11".repeat(32);
        assert_ne!(d, owned_table_digest(&art, &pl).unwrap());
        // Grid, LDS and the binding layout are not bound: the same table at another capacity is one digest.
        let mut cap = chain();
        for n in &mut cap.nodes {
            n.grid = [4096, 1, 1];
            n.dynamic_lds = 1 << 16;
        }
        for b in &mut cap.resources {
            b.bytes *= 8;
        }
        assert_eq!(d, owned_table_digest(&cap, &pl).unwrap());
        // Another arch is another digest; a plan of another node count is refused.
        let mut other = chain();
        other.arch = "gfx1100".into();
        assert_ne!(d, owned_table_digest(&other, &pl).unwrap());
        let short = author(
            "gfx1201",
            &[launch(
                &[(0, 0x7000_0000), (8, 0x7100_0000)],
                16,
                vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])],
            )],
        );
        assert!(owned_table_digest(&short, &pl).is_err());
    }

    #[test]
    fn the_redline_digest_binds_every_word_and_the_missing_sites() {
        let mut words: Vec<Option<RedlineWord>> =
            vec![None, word(true, Rung::InterNode), word(false, Rung::None)];
        let d = redline_table_digest("gfx1201", &words);
        assert_eq!(d, redline_table_digest("gfx1201", &words));
        assert_ne!(d, redline_table_digest("gfx1100", &words));
        words[1] = word(true, Rung::System);
        assert_ne!(d, redline_table_digest("gfx1201", &words));
        words[1] = word(true, Rung::InterNode);
        words[2] = None;
        assert_ne!(d, redline_table_digest("gfx1201", &words));
        words.pop();
        assert_ne!(d, redline_table_digest("gfx1201", &words));
        // The two digests never collide on one domain.
        assert_ne!(OWNED_DOMAIN, REDLINE_DOMAIN);
    }

    /// Known answers computed by `scripts/railgun/g4-parity-census.py` (an independent implementation of the
    /// same byte layout): the census tool and this module must agree on every digest it pins.
    #[test]
    fn the_digests_match_the_census_tool_known_answers() {
        let words = [None, word(true, Rung::InterNode), word(false, Rung::None)];
        assert_eq!(
            redline_table_digest("gfx1201", &words),
            "0893aa356a8856b81945dca0bc2c64a767dce5841dfd30e03f8224bcba6befb2"
        );
        let art = "11".repeat(32);
        assert_eq!(
            owned_digest(
                "gfx1201",
                &[("a", art.as_str()), ("b", "")],
                &[[0, 2, 1, 0], [1, 1, 0, 9]],
            ),
            "5cc903cca1854337a806ec386ee1403e62ef71250da4f57f47d8c7e2cd5adbd3"
        );
    }

    #[test]
    fn the_pinned_redline_profiles_reproduce_the_census_redline_digests_and_counts() {
        let cells: Vec<_> = PINNED_CENSUS
            .iter()
            .filter(|c| c.redline.is_some())
            .collect();
        assert_eq!(cells.len(), 6);
        for c in cells {
            let p = c.redline.unwrap();
            let words = p.words();
            assert_eq!(words.len(), p.nodes);
            assert_eq!(
                redline_table_digest(c.arch, &words),
                c.redline_digest,
                "{:?} {:?}",
                c.codec,
                c.route
            );
            // Boundary 0 is the entry System, one head System per gfx1201 program (none on gfx1100, whose
            // Redline tape has no name-keyed System), internal boundaries otherwise WaitIdle + InterNode
            // except the listed empty / no-site ones.
            assert_eq!(p.system.len(), usize::from(c.arch == "gfx1201"));
            assert_eq!(
                words.iter().filter(|w| w.is_none()).count(),
                p.no_site.len()
            );
            let empty = words
                .iter()
                .filter(|w| matches!(w, Some(w) if !w.wait && w.acquire == Rung::None))
                .count();
            assert_eq!(empty, p.empty.len());
            assert_eq!(
                p.empty.len(),
                if c.codec == Codec::Q8 { 48 } else { 0 },
                "the Q8 body has 48 independent K/V writer pairs"
            );
            assert_eq!(
                p.no_site.len(),
                if c.route == RouteRow::Split { 48 } else { 0 },
                "the route-split program has 48 owned-only boundaries"
            );
        }
    }

    #[test]
    fn the_owned_pins_are_the_known_values_and_the_fused_gfx1100_cells_are_empty() {
        // The qt49 gate/up (`-gu49-`) programs are pinned beside the qt44 ones in the same split cells (owned and
        // non-origin digest slices); their FUSED programs (a lab-only route-row mode) stay unpinned.
        const GU49_F16_SPLIT: &str =
            "17280383309bd33df8bd4fb6b31546d6931aee6299c214f2213a92b2dce6d4e1";
        const GU49_F16_SPLIT_NON_ORIGIN: &str =
            "bee2e38d021399bff3eab46b3887af738d5f9092427480f5dd6dc1b8764a559a";
        const GU49_Q8_SPLIT: &str =
            "16a96b2aab845ffc7634302229ba526c6e89679a833fb489a9592a155fdc7526";
        const GU49_Q8_SPLIT_NON_ORIGIN: &str =
            "0f003def8fc79bd96ad12077fff89829ee7589903e17b003ff49b73991bb7813";
        const GFX1100_F16_SPLIT: &str =
            "ddf13274d81221827461d854cb16df15b47b2f31e41f47044bc58f697ba94174";
        const GFX1100_Q8_SPLIT: &str =
            "df6446988ad9aee8d6f0c19314db66e3134c8a1c65bdb5bfda7ca1c8b3ff511b";
        const GU49_GFX1100_F16_SPLIT: &str =
            "e9463b9a1fe011de4bf162a388b47592cef2b181802aacd517e28b8f77c95fdc";
        const GU49_GFX1100_Q8_SPLIT: &str =
            "bfa7014cca0a77bb8325983668ea9878086d47013b485b0b749eff5be6434561";
        let pinned: Vec<_> = PINNED_CENSUS
            .iter()
            .map(|c| (c.arch, c.codec, c.route, c.owned_digests.len()))
            .collect();
        for (arch, codec, route, n) in pinned {
            // One qt44 digest per pinned cell, plus the qt49 gate/up digest in every pinned split cell.
            let want = match (arch, route) {
                ("gfx1201", RouteRow::Fused) => 1,
                ("gfx1201", RouteRow::Split) => 2,
                ("gfx1100", RouteRow::Split) => 2,
                _ => 0,
            };
            assert_eq!(n, want, "{arch} {codec:?} {route:?}");
        }
        // The non-origin pins: a fused program has nothing to lower (the same digest), the gfx1201 Q8 split
        // and F16 split programs' digests are the ones with their 47 route-split writer-side boundaries at
        // System, gfx1100 has no relaxed writer-side row (its non-origin digest IS its origin digest), and
        // every cell without an owned pin has none.
        for c in PINNED_CENSUS {
            match (c.arch, c.codec, c.route) {
                ("gfx1201", _, RouteRow::Fused) => {
                    assert_eq!(c.non_origin_digests, c.owned_digests)
                }
                ("gfx1201", Codec::F16, RouteRow::Split) => {
                    assert_eq!(
                        c.owned_digests,
                        [
                            "fd93a950e5604c1ea9c6e8ecd516aebd8593f463c14dda476111b46f3bdadd1b",
                            GU49_F16_SPLIT
                        ]
                    );
                    assert_eq!(
                        c.non_origin_digests,
                        [
                            "da5e90a0600af5513bf1bc3407b20bed78a0f68f6abfc42cd0df07f68662cf7c",
                            GU49_F16_SPLIT_NON_ORIGIN
                        ]
                    );
                }
                ("gfx1201", Codec::Q8, RouteRow::Split) => {
                    assert_eq!(
                        c.owned_digests,
                        [
                            "d36881526ecd71cea836cd565706cf7a8c72006707948c22be38f765642229a4",
                            GU49_Q8_SPLIT
                        ]
                    );
                    assert_eq!(
                        c.non_origin_digests,
                        [
                            "89bc3ee3b0bb104c8b25efb33f151a7be3ea3b2590325a3f9e396ea32d5b5414",
                            GU49_Q8_SPLIT_NON_ORIGIN
                        ]
                    );
                    assert_ne!(c.non_origin_digests, c.owned_digests);
                }
                ("gfx1100", codec, RouteRow::Split) => {
                    let want = if codec == Codec::F16 {
                        [GFX1100_F16_SPLIT, GU49_GFX1100_F16_SPLIT]
                    } else {
                        [GFX1100_Q8_SPLIT, GU49_GFX1100_Q8_SPLIT]
                    };
                    assert_eq!(c.owned_digests, want);
                    assert_eq!(c.non_origin_digests, c.owned_digests);
                }
                _ => assert!(
                    c.non_origin_digests.is_empty(),
                    "{:?} {:?}",
                    c.codec,
                    c.route
                ),
            }
        }
        // Each cell appears once.
        let mut seen = std::collections::BTreeSet::new();
        for c in PINNED_CENSUS {
            assert!(seen.insert((c.arch, format!("{:?}{:?}", c.codec, c.route))));
        }
    }

    #[test]
    fn symbols_classify_into_a_codec_and_route_mode_and_the_owned_only_sites_are_found() {
        use crate::kernel::tests::{launch, ptr};
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let x = |k: u64| 0x7000_0000 + (k << 24);
        let prog = |syms: &[&str]| {
            let launches: Vec<_> = syms
                .iter()
                .enumerate()
                .map(|(k, s)| {
                    let k = k as u64;
                    let mut l = launch(&[(0, x(k)), (8, x(k + 1))], 16, two.clone());
                    l.symbol = (*s).into();
                    l
                })
                .collect();
            author("gfx1201", &launches)
        };
        let fused = prog(&[
            "a",
            "inkling2_fz_route_row_f32_own_gfx11",
            "kv_cache_write_q8_0",
        ]);
        assert_eq!(classify_program(&fused), Some((Codec::Q8, RouteRow::Fused)));
        let split = prog(&[
            "a",
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fz_route_prod_own_gfx11",
        ]);
        assert_eq!(
            classify_program(&split),
            Some((Codec::F16, RouteRow::Split))
        );
        assert_eq!(
            owned_only_sites(&split),
            vec![(2, OwnedOnlyClass::RouteTopkProd)]
        );
        assert_eq!(classify_program(&prog(&["a", "b"])), None);
        let both = prog(&["inkling2_fz_route_row_f32", "inkling2_fz_route_topk_own"]);
        assert_eq!(classify_program(&both), None);
        // Head sites by name.
        let head = prog(&["a", "mq_rotate_x", "fused_silu_mul_mq_rotate"]);
        assert_eq!(head_obligation_sites(&head), vec![1, 2]);
    }
}
