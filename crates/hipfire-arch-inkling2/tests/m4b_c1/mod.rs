// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3 / packet C1 (gate 2 of `STATUS.md`): the full-state oracle with the owned whole-step program O.
//!
//! O (the lab hook of the serving state, `OwnedDecodePolicy::TryQualifiedGfx1100`, or `StrictGfx1151` on
//! exact gfx1151) is compared bitwise against
//! the stock decode E, the frozen eager body F and the retained Redline PM4 tape R, on the C0 chains
//! (same masks, same comparator, same coverage accounting), A/B/A/B with different dirty-scratch seeds, on
//! F16 and Q8_0 at caps 2053 / 4100 / 8200. R here is the load's own PM4 executor (`DecodeServe`'s dormant
//! tape, selected per call by the lab route selector), so O and R are the two neighbours of one real handover.
//!
//! Per chain (positions: first token after a short prefill, the ring wrap, every bucket edge, cap - 1, a
//! 200-step same-key run, then the refusal at `p = cap`):
//!
//! | trajectory | arm | seed |
//! |---|---|---|
//! | E_a, E_b | stock | 11, 13 |
//! | F | frozen eager (equal-seed twin for the slab and FA2) | 12 |
//! | R_a, R_b | retained PM4 through the serving state | 12, 14 |
//! | O_a, O_b | owned program | 12, 14 |
//! | M_a, M_b | alternating O,R,O,R... / R,O,R,O... (every step is a handover) | 12, 14 |
//!
//! plus, per reachable bucket edge `b`, two dedicated handover chains with both neighbours pre-armed so the
//! edge `b - 1 -> b` is HOT on both sides (O -> R: R's tape for the bucket of `b`; R -> O: O's program for
//! the bucket of `b`). The production cold edge (the load's warm token, O, the first R token after O with no
//! tape = `Recorded`, then `Replay`) is run first, on the fresh load, and reported separately.
//!
//! Allocation red zones (every K/V plane, conv history and FA2 scratch tensor is re-homed in a guarded exact
//! allocation, `guards.rs`) are verified after every trajectory. Plants (`plants.rs`) are mutated lab copies of
//! the program (mechanism (a)) or mutated staged records (mechanism (b)), each paired with a clean control in
//! the same job.
//!
//! ```sh
//! # per codec: prime the kernel cache, build the receipt corpus, then one process per cell
//! HIPFIRE_KERNEL_CACHE=$KC INKLING2_MQ4=... cargo test --features lab --test m4b_handover_hw -- --ignored --exact m4b_c1_prime_f16
//! railgun-jit-corpus from-cache --arch gfx1100 --program inkling2-owned-decode-f16-gfx1100 --cache $KC --out $CORPUS
//! M4BC1_CORPUS=$CORPUS M4BC1_OUT=$OUT HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 \
//!   INKLING2_MQ4=... cargo test --features lab --test m4b_handover_hw -- --ignored --nocapture --exact m4b_c1_cell_f16_2053
//! ```
//! (`HIPFIRE_GRAPH` must be unset: it is the serve route's kill switch.)
//!
//! # Exact gfx1151 (Halo)
//!
//! The same cell runs on exact gfx1151, selected at runtime by the device arch (`is_halo`); every gfx1100
//! behaviour above is unchanged. There is no PM4 tape and no retained replay on Halo, so:
//!
//! * `R` (`ArmId::ServedR`, the `R_a` / `R_b` / ... keys of the receipts) is the SERVING-STATE EAGER ROUTE: the
//!   incumbent (product eager, PM mix loaded), selected per call by the lab route selector. It is a real HIP
//!   token and counts as hot (`replay: true`) for the shared coverage rules. It runs the stock body, which does
//!   not write the frozen arena rows, so the pairs that compare R, M and H trajectories use the state classes
//!   only (no named-row / full-slab / FA2 compare); O vs O and O vs F keep their slab classes.
//! * O is the owned program under `OwnedDecodePolicy::StrictGfx1151` (the strict `UnreceiptedSystem` plan
//!   on the Halo window owner, no G4). The first token of EVERY bucket of a load is a committed frozen eager warm
//!   token (`EagerReason::OwnedWarm`, a controller bypass). `warm_all_buckets` runs every bucket's warm token
//!   before any compared trajectory; the production cold edge is `eager(warm), owned(prepare), owned, eager,
//!   eager, owned, eager`.
//! * `host::census_key` is the coverage / certificate gate: the closed Halo body, the 192 discharged
//!   conditionals, and every node's artifact in the corpus index (`M4BC1_CORPUS/index.json`).
//! * The plants run through the same arch-generic lab host; the plan plants check the strict
//!   `plan_gfx1151_pm_twins` plan against `check_plan_floor`. The G4-attach plants and the sticky-decline cell
//!   are gfx1100-only (the Halo decline cells are the gate-5 negative cells of `m4b_serve_hw`).
//! * `HIPFIRE_REPLAY_BACKEND`, `HIPFIRE_GRAPH` and `HIPFIRE_AR_GRAPH` must be unset; `M4BC1_CORPUS` names the
//!   Halo receipt corpus; `prime` is a no-op.
//!
//! # Exact gfx1201 (R9700, lab)
//!
//! The cell runs on exact gfx1201 under the product default (`HIPFIRE_INKLING2_OWNED_DECODE` not `0`) and the PM4 opt-in
//! (`HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4`); every gfx1100 behaviour above is unchanged:
//!
//! * R is the retained PM4 tape of the load (the gfx1100 arm), O is the owned program under
//!   `OwnedDecodePolicy::TryQualifiedGfx1201` (the G4-attached strict plan; the closed R9700 body of the registered
//!   route-row mode, split or fused `HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED`). R's own warm token is the load's warm
//!   path, as on gfx1100.
//! * `host::census_key_r9` is the coverage / certificate gate: the closed body's approved census, the 192
//!   discharged conditionals, and every node's artifact in the corpus index (`M4BC1_CORPUS/index.json`) or a
//!   pinned PM mix twin.
//! * The owned hook carries the Halo hook's decline discipline: the `p = cap` refusal is one counted plan decline
//!   and fallback token (`Cell::hook_counts_declines`), and the only fallbacks of the cell are those.

mod guards;
mod host;
mod plants;
mod served;
mod sticky;

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in;
use hipfire_arch_inkling2::decode_serve::{
    install_owned_policy, owned_stats, serve_stats, set_lab_route_to_r,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::owned_program::set_corpus_dir;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_decode_gpu, forward_plain_ar_gpu,
    Inkling2KvCodec, OwnedDecodePolicy,
};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;
use serde_json::{json, Value};

use crate::oracle::{poison, prefill, reset, tokens};
use crate::{
    chains, check_vs_pre, compare_checked, evidence, require, required_replay_positions, restore,
    run_traj, seed_kv, sensitivity, snapshot, spec_from, Arm, ArmId, ArmSource, Chain, Classes,
    Cov, FrozenArm, Layout, Plan, Rec, SlabMode, Snap, StepEv, StockArm, WriteSet, BUCKET_EDGES,
    PAIR_EQSEED, PAIR_SEEDS, PAIR_STATE, SEED_E_A, SEED_E_B, SEED_FR_A, SEED_R_B,
};
use guards::GuardSet;
use served::{Book, ServedArm, SharedBook};

// ---------------------------------------------------------------------------
// Pure plan builders (CPU-testable)
// ---------------------------------------------------------------------------

/// `O,R,O,R...` (`o_first`) or `R,O,R,O...`: every step after the first is a handover.
pub fn alt_plan(n: usize, o_first: bool) -> Plan {
    (0..n)
        .map(|i| {
            if (i % 2 == 0) == o_first {
                ArmId::Owned
            } else {
                ArmId::ServedR
            }
        })
        .collect()
}

/// `first` for the first `split` steps, `then` for the rest: one handover edge at `split - 1 -> split`.
pub fn split_plan(n: usize, split: usize, first: ArmId, then: ArmId) -> Plan {
    (0..n)
        .map(|i| if i < split { first } else { then })
        .collect()
}

/// Exact gfx1151 (Halo): the cell runs the Halo variant (no PM4 tape; R is the serving-state eager route).
pub(crate) fn is_halo(gpu: &Gpu) -> bool {
    gpu.arch_caps.is_gfx1151()
}

fn arch_name(gpu: &Gpu) -> &'static str {
    if gpu.arch_caps.is_gfx1151() {
        "gfx1151"
    } else if gpu.arch_caps.is_gfx1201() {
        "gfx1201"
    } else {
        "gfx1100"
    }
}

/// The comparator class of a pair that has an R / M / H trajectory. On gfx1100 R is the frozen body's PM4 tape,
/// which writes the arena rows the slab classes compare; on Halo R is the stock eager route, which does not, so
/// the pair is compared on state only.
pub fn pair_class(halo: bool, gfx1100: Classes) -> Classes {
    if halo {
        PAIR_STATE
    } else {
        gfx1100
    }
}

/// Halo cold edge: the load's first token is the bucket's warm token, the second prepares, then the
/// serving-state eager route (R) runs twice around a hot owned step. `(plan, wanted routes)`.
pub fn halo_cold_plan() -> (Plan, Vec<&'static str>) {
    (
        vec![
            ArmId::Owned,
            ArmId::Owned,
            ArmId::Owned,
            ArmId::ServedR,
            ArmId::ServedR,
            ArmId::Owned,
            ArmId::ServedR,
        ],
        vec![
            "eager(warm)",
            "owned(prepare)",
            "owned",
            "eager",
            "eager",
            "owned",
            "eager",
        ],
    )
}

/// The position whose step is the first token of bucket `[lo, hi]` (key counts `n = pos + 1`): `lo` itself when
/// the bucket has a second count, else the position of its only count.
pub fn halo_warm_pos(lo: usize, hi: usize) -> usize {
    if hi > lo {
        lo
    } else {
        lo - 1
    }
}

/// Dedicated hot-handover chains: for each reachable bucket edge `b`, positions `b-2 ..= b+2` (clipped to
/// the cap), the first two on one side and the rest on the other, so the edge `b - 1 -> b` is the handover.
/// `(chain, b, o_first)`.
pub fn handover_chains(cap: usize) -> Vec<(Chain, usize, bool)> {
    let mut v = Vec::new();
    for &b in BUCKET_EDGES.iter().filter(|&&b| b + 1 < cap) {
        for o_first in [true, false] {
            v.push((
                Chain {
                    s: b - 2,
                    e: (b + 2).min(cap - 1),
                    label: if o_first { "ho-or" } else { "ho-ro" },
                },
                b,
                o_first,
            ));
        }
    }
    v
}

fn hot(ev: &StepEv) -> bool {
    match ev.arm {
        ArmId::Owned => ev.route == "owned",
        ArmId::ServedR => ev.replay,
        _ => true,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edge {
    /// Position of the SUCCESSOR step (`p`: the edge is `p - 1 -> p`).
    pub pos: usize,
    pub from: ArmId,
    pub to: ArmId,
    /// Both neighbours hot: R replayed, O ran a prepared program.
    pub hot: bool,
    pub traj: String,
}

/// Every arm change between consecutive steps of one trajectory.
pub fn edges_of(label: &str, s: usize, evs: &[StepEv]) -> Vec<Edge> {
    let mut v = Vec::new();
    for i in 1..evs.len() {
        let (p, c) = (&evs[i - 1], &evs[i]);
        if p.arm != c.arm {
            v.push(Edge {
                pos: s + i,
                from: p.arm,
                to: c.arm,
                hot: hot(p) && hot(c),
                traj: label.to_string(),
            });
        }
    }
    v
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// The oracle's loader without its `HIPFIRE_GRAPH=0` requirement (that variable is the serve route's kill switch).
fn load_serve_route(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Inkling2Bundle {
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

fn gpu_for_c1() -> Gpu {
    // The ledger's provenance source: recording must be on before the first device allocation.
    hip_bridge::registry::enable_programmatic();
    let gpu = Gpu::init().expect("gpu");
    if is_halo(&gpu) {
        // Exact gfx1151: no PM4 backend exists, so there is no PM4 opt-in to require. The owned hook sits
        // beside the unpinned eager return, which an explicit backend pin or a graph switch would replace.
        assert!(
            std::env::var_os("HIPFIRE_REPLAY_BACKEND").is_none(),
            "the Halo cell needs HIPFIRE_REPLAY_BACKEND unset (an explicit pin keeps its own route)"
        );
        assert!(
            std::env::var("HIPFIRE_GRAPH").is_err() && std::env::var("HIPFIRE_AR_GRAPH").is_err(),
            "the Halo cell needs HIPFIRE_GRAPH and HIPFIRE_AR_GRAPH unset"
        );
        return gpu;
    }
    if gpu.arch_caps.is_gfx1201() {
        // Exact gfx1201 (R9): the owned route is the PM4-eligible branch of the serving step under the product
        // default, so the cell needs the kill switch off (the policy it installs is refused with it).
        assert_eq!(
            hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps),
            OwnedDecodePolicy::TryQualifiedGfx1201,
            "the gfx1201 cell needs HIPFIRE_INKLING2_OWNED_DECODE unset"
        );
    }
    assert!(
        pm4_dev_opt_in(&gpu),
        "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 on gfx1100 or gfx1201"
    );
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH unset"
    );
    gpu
}

fn codec_tag(codec: Inkling2KvCodec) -> &'static str {
    if codec == Inkling2KvCodec::Q8 {
        "q8"
    } else {
        "f16"
    }
}

// ---------------------------------------------------------------------------
// The C1 arm set
// ---------------------------------------------------------------------------

pub struct C1Arms {
    stock: StockArm,
    frozen: FrozenArm,
    r: ServedArm,
    o: ServedArm,
}

impl C1Arms {
    fn new(book: &SharedBook) -> Self {
        Self {
            stock: StockArm,
            frozen: FrozenArm,
            r: ServedArm::new(true, book),
            o: ServedArm::new(false, book),
        }
    }
}

impl ArmSource for C1Arms {
    fn get(&mut self, id: ArmId) -> &mut dyn Arm {
        match id {
            ArmId::Stock => &mut self.stock,
            ArmId::Frozen => &mut self.frozen,
            ArmId::ServedR => &mut self.r,
            ArmId::Owned => &mut self.o,
            ArmId::Redline => {
                panic!("the standalone Redline arm is C0's; C1 runs R through the serving state")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The cell
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Acc {
    cov: Cov,
    compares: u64,
    chains: usize,
    trajs: u64,
    replay_pos: [BTreeSet<usize>; 2],
    owned_pos: [BTreeSet<usize>; 2],
    edges: Vec<Edge>,
    guard_checks: u64,
    guard_bytes: u64,
    flips: usize,
    /// Halo: slab / FA2 scratch-strength pair mismatches. Recorded in the receipt and failed at the END of
    /// the cell (a mismatch there is scratch only, so the state pairs and plants still run and report).
    soft: Vec<String>,
}

struct Cell {
    tag: String,
    cap: usize,
    codec: Inkling2KvCodec,
    halo: bool,
    gpu: Gpu,
    b: Inkling2Bundle,
    lay: Rc<Layout>,
    arms: C1Arms,
    book: SharedBook,
    toks: Vec<u32>,
    guards: GuardSet,
    rec: Rec,
    acc: Acc,
}

impl Cell {
    fn new(codec: Inkling2KvCodec, cap: usize) -> Self {
        let tag = format!("{}_{cap}", codec_tag(codec));
        let rec = Rec::in_dir("M4BC1_OUT", &format!("c1-{tag}.jsonl"));
        let mut gpu = gpu_for_c1();
        let halo = is_halo(&gpu);
        set_corpus_dir(
            std::env::var("M4BC1_CORPUS").expect("M4BC1_CORPUS: the receipt corpus dir"),
        );
        let mut b = load_serve_route(&mut gpu, cap, codec);
        let guards = GuardSet::install(&mut b, &mut gpu);
        let policy = if halo {
            OwnedDecodePolicy::StrictGfx1151
        } else if gpu.arch_caps.is_gfx1201() {
            OwnedDecodePolicy::TryQualifiedGfx1201
        } else {
            OwnedDecodePolicy::TryQualifiedGfx1100
        };
        install_owned_policy(&mut b, policy).expect("policy");
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        let toks = tokens(cap + 16);
        // Prime the shared scratch to its prefill high-water and the stock body's modules; later growth
        // would only re-key the tapes (the route is predicted from the live key).
        reset(&mut b, &mut gpu);
        seed_kv(&b, &gpu, 0xC0DE_FFFF);
        let n0 = (cap - 1).min(2052);
        prefill(&mut b, &mut gpu, &toks[..n0]);
        forward_decode_gpu(&mut b, &mut gpu, toks[n0], n0).expect("prime stock");
        let lay = Rc::new(Layout::freeze(spec_from(&b)));
        eprintln!(
            "cell {tag}: layout digest {}, {} KV planes, {} guarded allocations ({} B of guard each end pair), slab {} B",
            lay.digest,
            lay.spec.kv.len(),
            guards.guards.len(),
            guards::GUARD * 2,
            lay.spec.slab_len
        );
        let book: SharedBook = Rc::new(RefCell::new(Book::new(halo)));
        let arms = C1Arms::new(&book);
        let mut cell = Cell {
            tag,
            cap,
            codec,
            halo,
            gpu,
            b,
            lay,
            arms,
            book,
            toks,
            guards,
            rec,
            acc: Acc::default(),
        };
        cell.acc.cov = Cov::new(cell.lay.spec.n_visits);
        let header = json!({
            "cell": cell.tag, "cap": cap, "codec": format!("{codec:?}"),
            "arch": arch_name(&cell.gpu),
            "layout_digest": cell.lay.digest, "n_kv_planes": cell.lay.spec.kv.len(),
            "guarded_allocations": cell.guards.guards.len(), "guard_bytes_each_end": guards::GUARD,
            "guard_bytes_checked_per_verify": cell.guards.guard_bytes(),
            "plane_bytes_guarded": cell.guards.plane_bytes(),
            "chains": chains(cap).iter().map(|c| json!([c.label, c.s, c.e])).collect::<Vec<_>>(),
            "handover_chains": handover_chains(cap).iter().map(|(c, b, of)| json!([c.label, c.s, c.e, b, of])).collect::<Vec<_>>(),
        });
        cell.rec.line(header);
        cell
    }

    /// Whether the owned hook counts a failed step plan (`plan_declines`, and the token as a fallback): the Halo
    /// hook and the lab exact-gfx1201 hook do; the exact-gfx1100 default plans before its hook.
    fn hook_counts_declines(&self) -> bool {
        self.halo || self.gpu.arch_caps.is_gfx1201()
    }

    fn cov(&mut self) -> &mut Cov {
        &mut self.acc.cov
    }

    /// Red zones: every guard byte against its pattern. A hit is a failure with exact coordinates.
    fn check_guards(&mut self, what: &str) {
        match self.guards.verify(&self.gpu) {
            Ok(bytes) => {
                self.acc.guard_checks += 1;
                self.acc.guard_bytes += bytes;
            }
            Err(hits) => {
                self.rec
                    .line(json!({"fail": what, "guard_hits": format!("{hits:?}")}));
                panic!(
                    "RED ZONE {what}: {} guard(s) disturbed; first: {:?}",
                    hits.len(),
                    &hits[..hits.len().min(4)]
                );
            }
        }
    }

    /// Restore `s0`, run the arming steps (not evidence), restore again. R is armed for the key of position `r`
    /// (real tokens until the tape holds it), O for the key of position `o` (one owned step there).
    fn arm(&mut self, s0: &Snap, s: usize, r: Option<usize>, o: Option<usize>) {
        // Halo has no tape to arm: R (the serving-state eager route) needs nothing.
        let r = if self.halo { None } else { r };
        if r.is_none() && o.is_none() {
            return;
        }
        self.book.borrow_mut().measuring = false;
        for (is_r, q) in [(true, r), (false, o)] {
            let Some(q) = q else { continue };
            restore(&mut self.b, &self.gpu, s0);
            for pos in s..q {
                let mut l = Vec::new();
                self.arms.get(ArmId::Stock).step(
                    &mut self.b,
                    &mut self.gpu,
                    self.toks[pos],
                    pos,
                    &mut l,
                );
            }
            ensure_decode_arena(&mut self.gpu, &mut self.b).expect("arena");
            if self.halo {
                // Up to two O steps: an unwarmed bucket costs one extra (warm) token, a warmed one prepares on
                // the first. The warm token is a bypass: it moves no owned counter and holds no program.
                let mut owned = false;
                for pos in q..q + 2 {
                    let mut l = Vec::new();
                    let ev = self.arms.get(ArmId::Owned).step(
                        &mut self.b,
                        &mut self.gpu,
                        self.toks[pos],
                        pos,
                        &mut l,
                    );
                    if ev.route.starts_with("owned") {
                        owned = true;
                        break;
                    }
                }
                assert!(
                    owned,
                    "could not arm O for the key of position {q} (no owned step within two tokens)"
                );
                continue;
            }
            let key = hipfire_arch_inkling2::plan_decode_step(&self.b, &mut self.gpu, q)
                .expect("plan at the arming position")
                .key;
            let id = if is_r { ArmId::ServedR } else { ArmId::Owned };
            for (n, pos) in (q..q + 2).enumerate() {
                let mut l = Vec::new();
                self.arms
                    .get(id)
                    .step(&mut self.b, &mut self.gpu, self.toks[pos], pos, &mut l);
                let held = self
                    .b
                    .gpu_state
                    .as_ref()
                    .and_then(|gs| gs.decode_serve.as_ref())
                    .and_then(|sv| sv.pm4_active_key().cloned());
                if !is_r || held.as_ref() == Some(&key) {
                    break;
                }
                assert!(
                    n == 0,
                    "could not arm R for the key of position {q} (the key changes within two tokens)"
                );
            }
        }
        self.book.borrow_mut().measuring = true;
        restore(&mut self.b, &self.gpu, s0);
    }

    /// One trajectory: arm, restore, one dirty-scratch write, then the positions with nothing in between.
    #[allow(clippy::too_many_arguments)]
    fn traj(
        &mut self,
        label: &str,
        plan: &Plan,
        seed: u32,
        s0: &Snap,
        range: (usize, usize),
        arm_r: Option<usize>,
        arm_o: Option<usize>,
        arena: bool,
    ) -> (Snap, Vec<StepEv>) {
        let (s, e) = range;
        self.arm(s0, s, arm_r, arm_o);
        restore(&mut self.b, &self.gpu, s0);
        poison(&mut self.b, &mut self.gpu, seed);
        let t = run_traj(
            &mut self.b,
            &mut self.gpu,
            &mut self.arms,
            plan,
            &self.toks,
            (s, e),
        );
        let snap = snapshot(&self.b, &self.gpu, arena, t.logits);
        self.check_guards(&format!("after trajectory {label} {s}..={e}"));
        self.acc.trajs += 1;
        (snap, t.evs)
    }

    fn cmp(&mut self, what: &str, w: &Snap, g: &Snap, cl: &Classes, ws: &WriteSet) -> Value {
        let mut cov = Cov::new(self.lay.spec.n_visits);
        let r = compare_checked(&self.lay, w, g, cl, ws, &mut cov);
        // Halo: a pair whose classes reach the frozen arena slab or the FA2 scratch compares scratch the closed
        // body's substituted objects (route pair, flat hi/lo) may legitimately lay out differently from the
        // frozen eager body's. Such a pair is recorded and failed at the end of the cell, so the state pairs
        // (logits, KV, conv, host, read-only) and the plants of the same cell still run and report. Every
        // other pair, and every gfx1100 pair, is a hard failure on the spot.
        if self.halo && (cl.slab != SlabMode::Off || cl.fa2) {
            let (rep, err) = match &r {
                Ok(rep) => (Some(rep.clone()), None),
                Err(e) => (None, Some(e.clone())),
            };
            let clean = rep.as_ref().is_some_and(|x| x.ok());
            let j = match (&rep, &err) {
                (Some(x), _) => x.json(),
                (_, Some(e)) => json!({"error": e}),
                _ => unreachable!("a result is Ok or Err"),
            };
            self.rec
                .line(json!({"soft_pair": what, "clean": clean, "report": j}));
            if !clean {
                self.acc.soft.push(format!(
                    "slab/FA2-strength pair {what}: {}",
                    err.unwrap_or_else(|| format!(
                        "{} differing values; first: {:?}",
                        rep.as_ref().map_or(0, |x| x.total),
                        rep.as_ref().map(|x| x.json())
                    ))
                ));
            }
            self.cov().merge(&cov);
            self.acc.compares += 1;
            return j;
        }
        let rep = require(&mut self.rec, what, &r);
        self.cov().merge(&cov);
        self.acc.compares += 1;
        rep.json()
    }

    fn pre(&mut self, what: &str, s0: &Snap, snap: &Snap, ws: &WriteSet) -> Value {
        let mut cov = Cov::new(self.lay.spec.n_visits);
        let rep = check_vs_pre(&self.lay, s0, snap, ws, &mut cov);
        let r: Result<crate::Report, String> = Ok(rep);
        let rep = require(&mut self.rec, what, &r);
        self.cov().merge(&cov);
        self.acc.compares += 1;
        rep.json()
    }

    fn evidence_sets(&mut self, k: usize, s: usize, r_evs: &[StepEv], o_evs: &[StepEv]) {
        for (i, ev) in r_evs.iter().enumerate() {
            if ev.replay {
                self.acc.replay_pos[k].insert(s + i);
            }
        }
        for (i, ev) in o_evs.iter().enumerate() {
            if ev.arm == ArmId::Owned && ev.route.starts_with("owned") {
                self.acc.owned_pos[k].insert(s + i);
            }
        }
    }

    fn fresh_prefix(&mut self, idx: u64, s: usize) -> Snap {
        reset(&mut self.b, &mut self.gpu);
        seed_kv(&self.b, &self.gpu, 0xC1C1_0000 + idx);
        prefill(&mut self.b, &mut self.gpu, &self.toks[..s]);
        snapshot(&self.b, &self.gpu, false, Vec::new())
    }

    // -------------------------------------------------------------------
    // The production cold edge on the fresh load (reported separately)
    // -------------------------------------------------------------------

    fn cold_chain(&mut self) {
        let (s, e) = (3usize, 9usize);
        let n = e - s + 1;
        let ws = WriteSet::new(&self.lay.spec.visit_rows, s, e);
        let s0 = self.fresh_prefix(9001, s);
        let (e_snap, _) = self.traj(
            "E_cold",
            &vec![ArmId::Stock; n],
            SEED_E_A,
            &s0,
            (s, e),
            None,
            None,
            false,
        );
        // The load's first serving-state step is R's eager warm token (the owned program can only collect a
        // warmed load); O follows; the first R token after O finds no tape (`Recorded`), then `Replay`;
        // then both hot edges.
        let (plan, want): (Plan, Vec<&str>) = if self.halo {
            // Halo: no tape. Position 3 is the load's first token, so it is the warm token of bucket 0; the
            // owned program prepares on the next token; R is the serving-state eager route.
            halo_cold_plan()
        } else {
            (
                vec![
                    ArmId::ServedR,
                    ArmId::Owned,
                    ArmId::Owned,
                    ArmId::ServedR,
                    ArmId::ServedR,
                    ArmId::Owned,
                    ArmId::ServedR,
                ],
                vec![
                    "eager(warm)",
                    "owned(prepare)",
                    "owned",
                    "eager+record",
                    "pm4-replay",
                    "owned",
                    "pm4-replay",
                ],
            )
        };
        let (snap, evs) = self.traj("cold", &plan, SEED_FR_A, &s0, (s, e), None, None, true);
        let got: Vec<&str> = evs.iter().map(|ev| ev.route).collect();
        assert_eq!(
            got, want,
            "the production cold edge took a different route sequence"
        );
        let r1 = self.cmp(
            "cold: E vs O/R cold sequence",
            &e_snap,
            &snap,
            &PAIR_STATE,
            &ws,
        );
        let r2 = self.pre("cold: sequence vs pre-state", &s0, &snap, &ws);
        let edges = edges_of("cold", s, &evs);
        let note = if self.halo {
            "Halo: O requires a warmed bucket, so the production sequence is O(frozen eager warm token) -> O(prepare) -> O -> R(serving-state eager) -> R -> O -> R"
        } else {
            "O requires a warmed load, so the production sequence is R(Warm) -> O -> (R tape absent) R(Recorded) -> R(Replay) -> O -> R"
        };
        self.rec.line(json!({
            "section": "cold_edge", "chain": [s, e],
            "routes": evidence(&evs, s),
            "note": note,
            "edges": edges.iter().map(|x| json!([x.pos, format!("{:?}->{:?}", x.from, x.to), x.hot])).collect::<Vec<_>>(),
            "compare_e_vs_cold": r1, "pre_state": r2,
            "owned_counters": format!("{:?}", owned_stats(&self.b).map(|s| s.counters)),
            "serve_counts": format!("{:?}", serve_stats(&self.b).map(|s| s.counts)),
        }));
    }

    /// Halo: run the warm token of every bucket (one owned step at its first position, from a fresh prefix) so
    /// that no compared trajectory meets a warm token (the first token of each bucket of a load is the owned
    /// hook's frozen eager warm token, not an owned step). The cold edge already warmed bucket 0.
    fn warm_all_buckets(&mut self) {
        let buckets: Vec<(u32, u32)> = self
            .b
            .gpu_state
            .as_ref()
            .and_then(|gs| gs.decode_arena.as_ref())
            .expect("decode arena")
            .buckets()
            .iter()
            .map(|k| (k.lo, k.hi))
            .collect();
        self.book.borrow_mut().measuring = false;
        for (i, &(lo, hi)) in buckets.iter().enumerate() {
            if lo as usize >= self.cap || self.book.borrow().halo_warm.contains(&(lo, hi)) {
                continue;
            }
            let pos = halo_warm_pos(lo as usize, hi as usize);
            let _ = self.fresh_prefix(9100 + i as u64, pos);
            let mut l = Vec::new();
            let ev = self.arms.get(ArmId::Owned).step(
                &mut self.b,
                &mut self.gpu,
                self.toks[pos],
                pos,
                &mut l,
            );
            assert_eq!(
                ev.route, "eager(warm)",
                "bucket [{lo}, {hi}]: the first token of the bucket must be its warm token"
            );
        }
        self.book.borrow_mut().measuring = true;
        for &(lo, hi) in &buckets {
            assert!(
                lo as usize >= self.cap || self.book.borrow().halo_warm.contains(&(lo, hi)),
                "bucket [{lo}, {hi}] was not warmed"
            );
        }
    }

    // -------------------------------------------------------------------
    // Main chains
    // -------------------------------------------------------------------

    fn run_chain(&mut self, ch: &Chain, idx: usize) -> Option<(Snap, Snap, Snap, WriteSet)> {
        let (s, e) = (ch.s, ch.e);
        let n = e - s + 1;
        eprintln!("chain {idx} {} {s}..={e}", ch.label);
        let ws = WriteSet::new(&self.lay.spec.visit_rows, s, e);
        let s0 = self.fresh_prefix(idx as u64, s);
        let rng = (s, e);
        let stock = vec![ArmId::Stock; n];
        let (e_a, _) = self.traj("E_a", &stock, SEED_E_A, &s0, rng, None, None, false);
        let (f, _) = self.traj(
            "F",
            &vec![ArmId::Frozen; n],
            SEED_FR_A,
            &s0,
            rng,
            None,
            None,
            true,
        );
        let rplan = vec![ArmId::ServedR; n];
        let oplan = vec![ArmId::Owned; n];
        let (r_a, r_a_ev) = self.traj("R_a", &rplan, SEED_FR_A, &s0, rng, Some(s), None, true);
        let (e_b, _) = self.traj("E_b", &stock, SEED_E_B, &s0, rng, None, None, false);
        let (r_b, r_b_ev) = self.traj("R_b", &rplan, SEED_R_B, &s0, rng, Some(s), None, true);
        let (o_a, o_a_ev) = self.traj("O_a", &oplan, SEED_FR_A, &s0, rng, None, Some(s), true);
        let (m_a, m_a_ev) = self.traj(
            "M_a",
            &alt_plan(n, true),
            SEED_FR_A,
            &s0,
            rng,
            Some(s),
            Some(s),
            true,
        );
        let (m_b, m_b_ev) = self.traj(
            "M_b",
            &alt_plan(n, false),
            SEED_R_B,
            &s0,
            rng,
            Some(s),
            Some(s),
            true,
        );
        // O_b last: the device then holds O's final state (the comparator-sensitivity rows flip it).
        let (o_b, o_b_ev) = self.traj("O_b", &oplan, SEED_R_B, &s0, rng, None, Some(s), true);

        self.evidence_sets(0, s, &r_a_ev, &o_a_ev);
        self.evidence_sets(1, s, &r_b_ev, &o_b_ev);
        for (label, evs) in [("M_a", &m_a_ev), ("M_b", &m_b_ev)] {
            let ed = edges_of(label, s, evs);
            self.acc.edges.extend(ed);
        }

        let mut results = serde_json::Map::new();
        let pairs: Vec<(&str, &Snap, &Snap, Classes)> = vec![
            ("E_a vs R_a", &e_a, &r_a, PAIR_STATE),
            ("E_b vs R_b", &e_b, &r_b, PAIR_STATE),
            ("E_a vs E_b", &e_a, &e_b, PAIR_STATE),
            (
                "R_a vs R_b (named arena rows)",
                &r_a,
                &r_b,
                pair_class(self.halo, PAIR_SEEDS),
            ),
            (
                "F vs R_a (equal seed, full slab + FA2)",
                &f,
                &r_a,
                pair_class(self.halo, PAIR_EQSEED),
            ),
            ("E_a vs O_a", &e_a, &o_a, PAIR_STATE),
            ("E_b vs O_b", &e_b, &o_b, PAIR_STATE),
            ("O_a vs O_b (named arena rows)", &o_a, &o_b, PAIR_SEEDS),
            (
                "F vs O_a (equal seed, full slab + FA2)",
                &f,
                &o_a,
                PAIR_EQSEED,
            ),
            (
                "R_b vs O_b (equal seed, full slab + FA2)",
                &r_b,
                &o_b,
                pair_class(self.halo, PAIR_EQSEED),
            ),
            ("E_a vs M_a (alternating O,R)", &e_a, &m_a, PAIR_STATE),
            ("E_b vs M_b (alternating R,O)", &e_b, &m_b, PAIR_STATE),
            (
                "M_a vs M_b (named arena rows)",
                &m_a,
                &m_b,
                pair_class(self.halo, PAIR_SEEDS),
            ),
            (
                "F vs M_a (equal seed, full slab + FA2)",
                &f,
                &m_a,
                pair_class(self.halo, PAIR_EQSEED),
            ),
        ];
        for (name, w, g, cl) in pairs {
            let rep = self.cmp(&format!("chain {idx} {s}..={e}: {name}"), w, g, &cl, &ws);
            results.insert(name.into(), rep);
        }
        for (name, snap) in [
            ("E_a", &e_a),
            ("F", &f),
            ("R_a", &r_a),
            ("E_b", &e_b),
            ("R_b", &r_b),
            ("O_a", &o_a),
            ("O_b", &o_b),
            ("M_a", &m_a),
            ("M_b", &m_b),
        ] {
            let rep = self.pre(
                &format!("chain {idx} {s}..={e}: {name} vs pre-state"),
                &s0,
                snap,
                &ws,
            );
            results.insert(format!("{name} vs pre"), rep);
        }
        self.rec.line(json!({
            "chain": idx, "label": ch.label, "s": s, "e": e, "layout_digest": self.lay.digest,
            "routes": {
                "R_a": evidence(&r_a_ev, s), "R_b": evidence(&r_b_ev, s),
                "O_a": evidence(&o_a_ev, s), "O_b": evidence(&o_b_ev, s),
                "M_a": evidence(&m_a_ev, s), "M_b": evidence(&m_b_ev, s),
            },
            "compares": Value::Object(results),
            "owned_counters": format!("{:?}", owned_stats(&self.b).map(|x| x.counters)),
        }));
        self.acc.chains += 1;
        if ch.label == "capm1" || ch.label == "long200" {
            Some((e_b, o_b, o_a, ws))
        } else {
            None
        }
    }

    // -------------------------------------------------------------------
    // Dedicated hot handover chains
    // -------------------------------------------------------------------

    fn run_handover(&mut self, ch: &Chain, b_edge: usize, o_first: bool, idx: usize) {
        let (s, e) = (ch.s, ch.e);
        let n = e - s + 1;
        eprintln!(
            "handover chain {idx} {} {s}..={e} (edge at {b_edge})",
            ch.label
        );
        let ws = WriteSet::new(&self.lay.spec.visit_rows, s, e);
        let s0 = self.fresh_prefix(idx as u64, s);
        let rng = (s, e);
        let (first, then) = if o_first {
            (ArmId::Owned, ArmId::ServedR)
        } else {
            (ArmId::ServedR, ArmId::Owned)
        };
        // The edge is b - 1 -> b: two steps on the first side, the rest on the other.
        let plan = split_plan(n, b_edge - s, first, then);
        // Arm both sides for what they will run: the first side for the key of `s`, the second for `b`.
        let (arm_r, arm_o) = if o_first {
            (Some(b_edge), Some(s))
        } else {
            (Some(s), Some(b_edge))
        };
        let (e_a, _) = self.traj(
            "E_a",
            &vec![ArmId::Stock; n],
            SEED_E_A,
            &s0,
            rng,
            None,
            None,
            false,
        );
        let (f, _) = self.traj(
            "F",
            &vec![ArmId::Frozen; n],
            SEED_FR_A,
            &s0,
            rng,
            None,
            None,
            true,
        );
        let (e_b, _) = self.traj(
            "E_b",
            &vec![ArmId::Stock; n],
            SEED_E_B,
            &s0,
            rng,
            None,
            None,
            false,
        );
        let (h_a, h_a_ev) = self.traj("H_a", &plan, SEED_FR_A, &s0, rng, arm_r, arm_o, true);
        let (h_b, h_b_ev) = self.traj("H_b", &plan, SEED_R_B, &s0, rng, arm_r, arm_o, true);
        for (label, evs) in [("H_a", &h_a_ev), ("H_b", &h_b_ev)] {
            let ed = edges_of(label, s, evs);
            self.acc.edges.extend(ed);
        }
        let mut results = serde_json::Map::new();
        let pairs: Vec<(&str, &Snap, &Snap, Classes)> = vec![
            ("E_a vs H_a", &e_a, &h_a, PAIR_STATE),
            ("E_b vs H_b", &e_b, &h_b, PAIR_STATE),
            (
                "H_a vs H_b (named arena rows)",
                &h_a,
                &h_b,
                pair_class(self.halo, PAIR_SEEDS),
            ),
            (
                "F vs H_a (equal seed, full slab + FA2)",
                &f,
                &h_a,
                pair_class(self.halo, PAIR_EQSEED),
            ),
        ];
        for (name, w, g, cl) in pairs {
            let rep = self.cmp(
                &format!("handover {idx} {} {s}..={e}: {name}", ch.label),
                w,
                g,
                &cl,
                &ws,
            );
            results.insert(name.into(), rep);
        }
        for (name, snap) in [
            ("E_a", &e_a),
            ("F", &f),
            ("E_b", &e_b),
            ("H_a", &h_a),
            ("H_b", &h_b),
        ] {
            let rep = self.pre(
                &format!("handover {idx} {} {s}..={e}: {name} vs pre-state", ch.label),
                &s0,
                snap,
                &ws,
            );
            results.insert(format!("{name} vs pre"), rep);
        }
        let ed: Vec<Value> = edges_of("H_a", s, &h_a_ev)
            .into_iter()
            .map(|x| json!([x.pos, format!("{:?}->{:?}", x.from, x.to), x.hot]))
            .collect();
        self.rec.line(json!({
            "section": "handover", "label": ch.label, "edge_at": b_edge, "s": s, "e": e,
            "routes": {"H_a": evidence(&h_a_ev, s), "H_b": evidence(&h_b_ev, s)},
            "edges_h_a": ed,
            "compares": Value::Object(results),
        }));
        self.acc.chains += 1;
    }

    // -------------------------------------------------------------------
    // p = cap refusal
    // -------------------------------------------------------------------

    fn refusal_at_cap(&mut self, after: &Snap) {
        let cap = self.cap;
        let ws = WriteSet::new(&self.lay.spec.visit_rows, cap - 1, cap - 1);
        let mut lines = Vec::new();
        for to_r in [false, true] {
            set_lab_route_to_r(&mut self.b, to_r).expect("route");
            let o0 = owned_stats(&self.b).map(|s| s.counters);
            let p0 = serve_stats(&self.b).expect("serve").pm4;
            let fx = memory_effects::snapshot();
            let mut l = Vec::new();
            let err =
                forward_plain_ar_gpu(&mut self.b, &mut self.gpu, self.toks[cap - 1], cap, &mut l)
                    .expect_err("a step at p = cap must refuse");
            let d = memory_effects::snapshot().since(fx);
            assert_eq!(
                (d.launches, d.htod, d.dtoh, d.dtod, d.memset),
                (0, 0, 0, 0, 0),
                "the p = cap refusal (to_r {to_r}) staged or launched something"
            );
            // Exact gfx1151 and the lab exact gfx1201 route: the owned hook counts a failed step plan
            // (`plan_declines`, and the token as a fallback) and sends it to the incumbent, which refuses it; the
            // lab eager selector counts nothing.
            let mut want = o0;
            if self.hook_counts_declines() && !to_r {
                if let Some(w) = want.as_mut() {
                    w.plan_declines += 1;
                    w.fallback_tokens += 1;
                }
            }
            assert_eq!(
                owned_stats(&self.b).map(|s| s.counters),
                want,
                "the p = cap refusal moved the owned counters (to_r {to_r})"
            );
            let p1 = serve_stats(&self.b).expect("serve").pm4;
            assert_eq!(
                (
                    p1.replays,
                    p1.recordings,
                    p1.eager_steps,
                    p1.releases,
                    p1.warm_steps
                ),
                (
                    p0.replays,
                    p0.recordings,
                    p0.eager_steps,
                    p0.releases,
                    p0.warm_steps
                ),
                "the p = cap refusal executed a PM4 step"
            );
            lines.push(json!({"to_r": to_r, "refused": err}));
        }
        let es = forward_decode_gpu(&mut self.b, &mut self.gpu, self.toks[cap - 1], cap)
            .expect_err("stock at p = cap must refuse");
        let now = snapshot(&self.b, &self.gpu, false, Vec::new());
        let cl = Classes {
            logits: false,
            host: true,
            kv_conv: true,
            ro: true,
            slab: SlabMode::Off,
            fa2: false,
        };
        let mut cov = Cov::new(self.lay.spec.n_visits);
        let r = compare_checked(&self.lay, after, &now, &cl, &ws, &mut cov);
        require(
            &mut self.rec,
            "state unchanged after the refusals at p = cap (O and R routes, stock)",
            &r,
        );
        self.check_guards("after the refusals at p = cap");
        self.rec.line(json!({"refusal_at_cap": cap, "serve_routes": lines, "stock": es, "state_unchanged": true}));
    }

    // -------------------------------------------------------------------
    // Red-zone sensitivity (mechanism d for the guards), with controls
    // -------------------------------------------------------------------

    fn guard_sensitivity(&mut self) {
        self.check_guards("guard sensitivity: control before");
        let last = self.guards.guards.len() - 1;
        let picks = [
            (0usize, false, 5usize),
            (self.guards.guards.len() / 2, true, 4093),
            (self.guards.guards.len() / 2 + 1, true, 0),
            (last - 1, false, guards::GUARD - 1),
            (last, true, 17),
        ];
        for (i, tail, off) in picks {
            self.guards.poke(&self.gpu, i, tail, off);
            let hit = self.guards.verify(&self.gpu);
            self.guards.unpoke(&self.gpu, i, tail, off);
            let name = self.guards.guards[i].name.clone();
            let ok = match &hit {
                Err(h) => h.len() == 1 && h[0].name == name && h[0].tail == tail && h[0].off == off,
                Ok(_) => false,
            };
            let back = self.guards.verify(&self.gpu).is_ok();
            self.rec.line(json!({
                "guard_sensitivity": name, "tail": tail, "off": off,
                "localised_exactly": ok, "control_after_revert_clean": back,
            }));
            assert!(
                ok,
                "guard flip at {name} tail={tail} +{off} not localised exactly: {hit:?}"
            );
            assert!(back, "guard control after the revert is not clean");
            self.acc.flips += 1;
        }
    }

    // -------------------------------------------------------------------
    // Whole cell
    // -------------------------------------------------------------------

    fn run(mut self) {
        self.cold_chain();
        if self.halo {
            self.warm_all_buckets();
        }
        let base = owned_stats(&self.b).expect("owned stats").counters;
        let chain_list = chains(self.cap);
        let mut last = None;
        for (i, ch) in chain_list.iter().enumerate() {
            if let Some((e_b, o_b, o_a, ws)) = self.run_chain(ch, i) {
                if ch.label == "capm1" {
                    last = Some(((e_b, o_b, o_a, ws), ch.clone()));
                } else {
                    // The device holds O's final state of this chain (positions below the cap, so rows past
                    // the last position are unused): flip one such row only.
                    let mut cov = Cov::new(self.lay.spec.n_visits);
                    let n = sensitivity(
                        &mut self.b,
                        &mut self.gpu,
                        &self.lay,
                        &ws,
                        &e_b,
                        &o_b,
                        &o_a,
                        ch.e,
                        false,
                        &mut self.rec,
                        &mut cov,
                    );
                    self.cov().merge(&cov);
                    self.acc.flips += n;
                }
            }
        }
        let ((e_b, o_b, o_a, ws), ch) = last.expect("the cap-1 chain ran");
        {
            let mut cov = Cov::new(self.lay.spec.n_visits);
            let n = sensitivity(
                &mut self.b,
                &mut self.gpu,
                &self.lay,
                &ws,
                &e_b,
                &o_b,
                &o_a,
                ch.e,
                true,
                &mut self.rec,
                &mut cov,
            );
            self.cov().merge(&cov);
            self.acc.flips += n;
        }
        self.guard_sensitivity();
        self.refusal_at_cap(&o_b);
        drop((e_b, o_b, o_a));
        for (i, (ch, b_edge, o_first)) in handover_chains(self.cap).iter().enumerate() {
            self.run_handover(ch, *b_edge, *o_first, 100 + i);
        }
        let plants = plants::run_all(&mut self);
        self.finish(base, plants);
    }

    fn finish(
        mut self,
        base: hipfire_arch_inkling2::railgun_decode::OwnedCounters,
        plants: Vec<Value>,
    ) {
        let st = owned_stats(&self.b).expect("owned stats");
        let c = st.counters;
        let sv = serve_stats(&self.b).expect("serving state");
        let mut problems: Vec<String> = self.book.borrow().problems.clone();
        problems.extend(self.acc.soft.iter().cloned());
        let cov = self.cov().clone();
        for k in [
            "logits",
            "kv.k",
            "kv.v",
            "kv.written",
            "kv.untouched",
            "conv",
            "host.cursors",
            "host.caps",
            "host.tags",
            "slab.named",
            "slab.full",
            "fa2",
            "ro",
            "pre.kv_untouched",
            "pre.written_changed",
            "pre.conv_changed",
            "pre.ro",
        ] {
            if cov.get(k) == 0 {
                problems.push(format!("owner class {k}: zero compared values"));
            }
        }
        for v in 0..self.lay.spec.n_visits {
            if cov.kv_visit[v] == 0 || cov.conv_visit[v] == 0 {
                problems.push(format!("visit {v}: zero K/V or conv coverage"));
            }
        }
        if self.acc.guard_checks == 0 || self.acc.guard_bytes == 0 {
            problems.push("red zones: zero guard bytes checked".into());
        }
        // R and O must each have been measured at every required position, in both A/B runs.
        for (k, set) in self.acc.replay_pos.iter().enumerate() {
            for p in required_replay_positions(self.cap) {
                if !set.contains(&p) {
                    problems.push(format!(
                        "required position {p} never measured as a hot R step (PM4 replay; the serving-state eager route on gfx1151) in R run {k}"
                    ));
                }
            }
        }
        for (k, set) in self.acc.owned_pos.iter().enumerate() {
            for p in required_replay_positions(self.cap) {
                if !set.contains(&p) {
                    problems.push(format!(
                        "required position {p} never measured as an owned step in O run {k}"
                    ));
                }
            }
        }
        // Hot edges: both orientations at every reachable bucket edge (b - 1 -> b).
        for &b in BUCKET_EDGES.iter().filter(|&&b| b + 1 < self.cap) {
            for (from, to) in [
                (ArmId::Owned, ArmId::ServedR),
                (ArmId::ServedR, ArmId::Owned),
            ] {
                let ok = self
                    .acc
                    .edges
                    .iter()
                    .any(|x| x.pos == b && x.from == from && x.to == to && x.hot);
                if !ok {
                    problems.push(format!(
                        "no hot {from:?} -> {to:?} handover at {} -> {b}",
                        b - 1
                    ));
                }
            }
        }
        let n_hot_or = self
            .acc
            .edges
            .iter()
            .filter(|x| x.hot && x.from == ArmId::Owned)
            .count();
        let n_hot_ro = self
            .acc
            .edges
            .iter()
            .filter(|x| x.hot && x.from == ArmId::ServedR)
            .count();
        let n_cold = self.acc.edges.iter().filter(|x| !x.hot).count();
        if n_hot_or == 0 || n_hot_ro == 0 {
            problems.push("no hot handover edge measured".into());
        }
        // Counters.
        let d = |a: u64, z: u64| a - z;
        let quint = [
            c.owned_steps,
            c.g4_admitted_steps,
            c.submits,
            c.retired,
            c.commits,
        ];
        if quint.iter().any(|x| *x != quint[0]) || quint[0] == 0 {
            problems.push(format!("owned counters not equal / zero: {c:?}"));
        }
        // Every token of the cell took the owned route or the lab per-call R selector (which counts nothing):
        // the controller's fallback counter must be zero from the first step, the load's warm token included.
        // On Halo and on the lab gfx1201 route the only fallbacks are the plan declines the p = cap refusal counts
        // (one per refused owned step); every other fallback is a failure.
        let allowed_fallback = if self.hook_counts_declines() {
            c.plan_declines
        } else {
            0
        };
        if c.fallback_tokens != allowed_fallback {
            problems.push(format!(
                "fallback tokens {} (after the cold edge {}): want {allowed_fallback}",
                c.fallback_tokens, base.fallback_tokens
            ));
        }
        if c.sticky_hits != 0 {
            problems.push(format!("sticky hits {}", c.sticky_hits));
        }
        let (exp, exp_hits) = {
            let bk = self.book.borrow();
            (bk.prepares_expected, bk.hits_expected)
        };
        if c.prepares != exp {
            problems.push(format!("prepares {} != the independently derived {exp} (O steps whose key is not resident)", c.prepares));
        }
        if c.resident_hits != exp_hits {
            problems.push(format!("resident_hits {} != the independently derived {exp_hits} (O steps whose key is resident and differs from the previous O step's)", c.resident_hits));
        }
        if st.first_decline.is_some()
            || st.first_failure.is_some()
            || st.quarantined
            || st.load_sticky.is_some()
        {
            problems.push(format!("owned route state: {st:?}"));
        }
        {
            let bk = self.book.borrow();
            if bk.count("meas.o.hot") == 0 || bk.count("meas.r.replay") == 0 {
                problems.push("a serving-state arm measured nothing hot".into());
            }
        }
        if self.halo {
            let n = self.book.borrow().halo_warm.len() as u64;
            if st.warm_steps != n {
                problems.push(format!(
                    "warm_steps {} != the {n} bucket warm token(s) the harness ran",
                    st.warm_steps
                ));
            }
        }
        for pl in &plants {
            if pl.get("ok").and_then(Value::as_bool) != Some(true) {
                problems.push(format!("plant not caught with a clean control: {pl}"));
            }
        }
        let warm_steps_json = if self.halo {
            json!(st.warm_steps)
        } else {
            Value::Null
        };
        let bk = self.book.borrow();
        let summary = json!({
            "summary": self.tag, "cap": self.cap, "codec": format!("{:?}", self.codec),
            "arch": arch_name(&self.gpu), "warm_steps": warm_steps_json,
            "chains": self.acc.chains, "trajectories": self.acc.trajs, "compares": self.acc.compares,
            "flips_localised": self.acc.flips,
            "owned_counters": {"owned_steps": c.owned_steps, "g4_admitted_steps": c.g4_admitted_steps,
                "submits": c.submits, "retired": c.retired, "commits": c.commits,
                "fallback_tokens": c.fallback_tokens, "sticky_hits": c.sticky_hits, "prepares": c.prepares, "resident_hits": c.resident_hits,
                "prepares_expected": exp, "resident_hits_expected": exp_hits, "post_cold_fallback_delta": d(c.fallback_tokens, base.fallback_tokens)},
            "serve_counts": format!("{:?}", sv.counts),
            "pm4": {"replays": sv.pm4.replays, "recordings": sv.pm4.recordings, "warm_steps": sv.pm4.warm_steps, "releases": sv.pm4.releases},
            "step_counts": bk.counts.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
            "hot_edges": {"o_to_r": n_hot_or, "r_to_o": n_hot_ro, "cold_edges": n_cold},
            "census": bk.census.clone(),
            "coverage_bytes": cov.by_class.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
            "kv_visit_bytes_min": cov.kv_visit.iter().min(), "conv_visit_bytes_min": cov.conv_visit.iter().min(),
            "red_zones": {"guarded_allocations": self.guards.guards.len(), "guard_bytes_per_check": self.guards.guard_bytes(),
                "checks": self.acc.guard_checks, "guard_bytes_checked": self.acc.guard_bytes},
            "owned_positions": self.acc.owned_pos[0].iter().collect::<Vec<_>>(),
            "replay_positions": self.acc.replay_pos[0].iter().collect::<Vec<_>>(),
            "plants": plants,
            "problems": problems.clone(),
        });
        drop(bk);
        self.rec.line(summary.clone());
        eprintln!("{summary}");
        // Release both executors (the owned program and the dormant tape) before anything they name goes.
        if let Some(gs) = self.b.gpu_state.as_mut() {
            if let Some(mut serve) = gs.decode_serve.take() {
                assert!(serve.release(&mut self.gpu), "release of both executors");
            }
        }
        assert!(problems.is_empty(), "cell {}: {problems:?}", self.tag);
        eprintln!(
            "m4b_c1 {}: O == E == R == F bitwise (full state, red zones intact), hot handovers O->R {n_hot_or} / R->O {n_hot_ro}, {} plants caught with clean controls",
            self.tag,
            plants.len()
        );
    }
}

fn run_cell(codec: Inkling2KvCodec, cap: usize) {
    if std::env::var("M4BC1_SKIP").as_deref() == Ok("1") {
        return;
    }
    Cell::new(codec, cap).run();
}

macro_rules! c1_cells {
    ($($name:ident: $codec:expr, $cap:expr;)*) => {$(
        #[test]
        #[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1151 card (gfx1100: PM4 opt-in; gfx1151: HIPFIRE_REPLAY_BACKEND unset), HIPFIRE_GRAPH unset"]
        fn $name() { run_cell($codec, $cap); }
    )*};
}

c1_cells! {
    m4b_c1_cell_f16_2053: Inkling2KvCodec::F16, 2053;
    m4b_c1_cell_f16_4100: Inkling2KvCodec::F16, 4100;
    m4b_c1_cell_f16_8200: Inkling2KvCodec::F16, 8200;
    m4b_c1_cell_q8_2053: Inkling2KvCodec::Q8, 2053;
    m4b_c1_cell_q8_4100: Inkling2KvCodec::Q8, 4100;
    m4b_c1_cell_q8_8200: Inkling2KvCodec::Q8, 8200;
}

/// Compile every module the owned program needs into the kernel cache (the corpus is built from it).
fn prime(codec: Inkling2KvCodec) {
    let mut gpu = gpu_for_c1();
    if is_halo(&gpu) {
        eprintln!(
            "m4b_c1 prime: nothing to prime on gfx1151 (the receipt corpus is a fixed directory)"
        );
        return;
    }
    let mut b = load_serve_route(&mut gpu, 2053, codec);
    reset(&mut b, &mut gpu);
    let mut l = Vec::new();
    forward_decode_frozen(&mut b, &mut gpu, tokens(4)[0], 0, &mut l).expect("incumbent warm");
    reset(&mut b, &mut gpu);
    gpu.owned_subst_register()
        .expect("register the owned objects");
    gpu.railgun_transport_digests()
        .expect("compile the railgun transport kernels");
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 or gfx1151 card"]
fn m4b_c1_prime_f16() {
    prime(Inkling2KvCodec::F16);
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 or gfx1151 card"]
fn m4b_c1_prime_q8() {
    prime(Inkling2KvCodec::Q8);
}

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1151 card"]
fn m4b_c1_discover_f16() {
    plants::discover(Inkling2KvCodec::F16);
}

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1151 card"]
fn m4b_c1_discover_q8() {
    plants::discover(Inkling2KvCodec::Q8);
}

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1151 card (returns early on gfx1151)"]
fn m4b_c1_sticky_decline_production() {
    sticky::run();
}

#[cfg(test)]
mod cpu {
    use super::*;

    #[test]
    fn alternating_plans_hand_over_at_every_step() {
        let p = alt_plan(5, true);
        assert_eq!(
            p,
            vec![
                ArmId::Owned,
                ArmId::ServedR,
                ArmId::Owned,
                ArmId::ServedR,
                ArmId::Owned
            ]
        );
        let q = alt_plan(4, false);
        assert_eq!(q[0], ArmId::ServedR);
        assert!(q.windows(2).all(|w| w[0] != w[1]));
    }

    #[test]
    fn handover_chains_cover_both_orientations_at_every_reachable_edge() {
        for cap in [2053usize, 4100, 8200] {
            let hc = handover_chains(cap);
            let edges: BTreeSet<usize> = hc.iter().map(|x| x.1).collect();
            let want: BTreeSet<usize> = BUCKET_EDGES
                .iter()
                .copied()
                .filter(|&b| b + 1 < cap)
                .collect();
            assert_eq!(edges, want, "cap {cap}");
            for &b in &want {
                assert!(hc.iter().any(|x| x.1 == b && x.2));
                assert!(hc.iter().any(|x| x.1 == b && !x.2));
            }
            for (ch, b, o_first) in &hc {
                assert!(ch.s + 2 == *b && ch.e <= cap - 1 && ch.e >= *b);
                let n = ch.e - ch.s + 1;
                let (f, t) = if *o_first {
                    (ArmId::Owned, ArmId::ServedR)
                } else {
                    (ArmId::ServedR, ArmId::Owned)
                };
                let plan = split_plan(n, b - ch.s, f, t);
                // The handover is exactly b - 1 -> b.
                assert_eq!(plan[b - 1 - ch.s], f);
                assert_eq!(plan[b - ch.s], t);
            }
        }
    }

    #[test]
    fn edges_classify_hot_and_cold_by_both_neighbours() {
        let ev = |arm, route, replay| StepEv {
            arm,
            route,
            replay,
            launches: 0,
        };
        let evs = vec![
            ev(ArmId::Owned, "owned", false),
            ev(ArmId::ServedR, "pm4-replay", true),
            ev(ArmId::Owned, "owned(prepare)", false),
            ev(ArmId::ServedR, "eager+record", false),
            ev(ArmId::ServedR, "pm4-replay", true),
        ];
        let e = edges_of("t", 10, &evs);
        assert_eq!(e.len(), 3);
        assert_eq!((e[0].pos, e[0].hot), (11, true));
        assert_eq!(
            (e[1].pos, e[1].hot),
            (12, false),
            "O prepared in the step: cold"
        );
        assert_eq!((e[2].pos, e[2].hot), (13, false), "R recorded: cold");
    }

    #[test]
    fn halo_cold_plan_is_warm_prepare_hot_then_eager_r() {
        let (plan, want) = halo_cold_plan();
        assert_eq!(plan.len(), 7);
        assert_eq!(plan.len(), want.len());
        for (arm, route) in plan.iter().zip(&want) {
            match arm {
                ArmId::ServedR => assert_eq!(*route, "eager"),
                ArmId::Owned => assert!(route.starts_with("owned") || *route == "eager(warm)"),
                other => panic!("unexpected arm {other:?}"),
            }
        }
        assert_eq!(
            want[0], "eager(warm)",
            "the load's first token is a warm token"
        );
        assert_eq!(want[1], "owned(prepare)", "the next token prepares");
    }

    #[test]
    fn halo_warm_position_lies_in_its_bucket() {
        // Key counts are `pos + 1`: `lo` has the count `lo + 1`, inside `[lo, hi]` whenever `hi > lo`.
        assert_eq!(halo_warm_pos(1, 128), 1);
        assert_eq!(halo_warm_pos(129, 192), 129);
        assert_eq!(halo_warm_pos(8193, 8200), 8193);
        // A one-count bucket: the position whose count is `lo`.
        assert_eq!(halo_warm_pos(2050, 2050), 2049);
        for (lo, hi) in [(1usize, 128usize), (129, 192), (2049, 2053), (4097, 4100)] {
            let n = halo_warm_pos(lo, hi) + 1;
            assert!((lo..=hi).contains(&n));
        }
    }

    #[test]
    fn pair_class_drops_the_slab_classes_on_halo_only() {
        let x = pair_class(false, PAIR_EQSEED);
        assert!(matches!(x.slab, SlabMode::Full) && x.fa2);
        let h = pair_class(true, PAIR_EQSEED);
        assert!(matches!(h.slab, SlabMode::Off) && !h.fa2);
        assert!(matches!(
            pair_class(false, PAIR_SEEDS).slab,
            SlabMode::Named
        ));
    }
}
