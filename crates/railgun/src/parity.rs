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
}
