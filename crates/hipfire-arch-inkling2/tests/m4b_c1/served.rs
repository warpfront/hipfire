// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The C1 arms that run through the load's serving state (`forward_plain_ar_gpu`).
//!
//! * `ArmId::Owned` (O): the lab policy is installed, the route is left to the owned hook. A step counts as
//!   O evidence only when the owned counters rose by exactly one on each of `owned_steps`,
//!   `g4_admitted_steps`, `submits`, `retired`, `commits`, `fallback_tokens` and `sticky_hits` did not
//!   move, the first decline/failure records are empty, and `prepares` moved iff the key changed. A hot O
//!   step additionally issues no HIP module launch.
//! * `ArmId::ServedR` (R): the lab per-call selector asks R for the token, so R is the same dormant PM4 tape
//!   the production hook leaves beside O. The R-evidence rule is C0's: the route predicted from the live
//!   tape key is `Replay` and the step shows zero launches, one H2D, one D2H, one observed retained
//!   submission at exactly this position and `replays` up by one. `Warm` and `Recorded` are real HIP tokens,
//!   asserted as such and reported as cold.
//!
//! Exact gfx1151 (Halo, `Book::halo`): there is no PM4 tape and no retained replay, so the two arms are
//! different things there (the arm ids and the `R_*` keys of the receipts are shared with the gfx1100 cell):
//!
//! * R is the SERVING-STATE EAGER ROUTE, the incumbent: the lab per-call selector forces the product eager
//!   return (PM mix loaded), counting nothing. Its evidence rule is that the route is exactly
//!   `ServeRoute::Eager(r)` with `Some(r) == gfx1151_unpinned_eager(gpu)`, the owned counters and the warm
//!   count did not move, and the step is a real HIP token (launches > 0). `replay` reports "ran the requested
//!   route hot".
//! * O: the first token of every bucket (per load) is the owned hook's committed frozen eager warm token
//!   (`EagerReason::OwnedWarm`, a controller bypass: the owned counters do not move, `warm_steps` rises by
//!   one); every later token of a warmed bucket is a controller step with the rules above and the route
//!   `ServeRoute::Owned`. The book tracks the warmed buckets independently, so the warm token is never
//!   mistaken for (or censused as) an owned step.
//!
//! Both arms share one [`Book`].

use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::decode_replay::Pm4Route;
use hipfire_arch_inkling2::decode_serve::{
    owned_stats, serve_stats, set_lab_route_to_r, ServeRoute,
};
use hipfire_arch_inkling2::owned_program::Authored;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_plain_ar_gpu, gfx1151_unpinned_eager, plan_decode_step,
    DecodeStepKey, EagerReason,
};
use rdna_compute::owned_subst::OwnedTables;
use rdna_compute::Gpu;
use serde_json::Value;

use super::host;
use crate::{route_name, Arm, ArmId, StepEv};

/// Shared bookkeeping of the two serving-state arms.
pub struct Book {
    /// Arming steps (restoring the state afterwards) are not evidence.
    pub measuring: bool,
    pub last_o_key: Option<DecodeStepKey>,
    /// Independent derivation of `prepares`: one per O step whose key is not resident (see `resident`).
    pub prepares_expected: u64,
    /// Independent derivation of `resident_hits`: one per O step whose key is resident and differs from the
    /// previous O step's.
    pub hits_expected: u64,
    /// The keys of the programs the production route holds resident in this load: every prepared key, minus the
    /// ones a newer layout epoch or load made stale.
    pub resident: Vec<DecodeStepKey>,
    pub counts: BTreeMap<String, u64>,
    pub problems: Vec<String>,
    pub censused: HashSet<DecodeStepKey>,
    pub census: Vec<Value>,
    pub tables: Option<Arc<OwnedTables>>,
    /// Programs built for the census, kept alive for the whole cell.
    pub graveyard: Vec<Authored>,
    /// Exact gfx1151 (Halo): the cell runs the Halo variant of both arms.
    pub halo: bool,
    /// Halo: the buckets `(lo, hi)` whose frozen eager warm token the O arm has run (one cell is one load,
    /// so `(lo, hi)` is unique), tracked independently of the product's own warm set.
    pub halo_warm: HashSet<(u32, u32)>,
}

impl Book {
    pub fn new(halo: bool) -> Self {
        Self {
            measuring: true,
            last_o_key: None,
            prepares_expected: 0,
            hits_expected: 0,
            resident: Vec::new(),
            counts: BTreeMap::new(),
            problems: Vec::new(),
            censused: HashSet::new(),
            census: Vec::new(),
            tables: None,
            graveyard: Vec::new(),
            halo,
            halo_warm: HashSet::new(),
        }
    }

    pub fn bump(&mut self, k: &str) {
        let pre = if self.measuring { "meas." } else { "arm." };
        *self.counts.entry(format!("{pre}{k}")).or_default() += 1;
    }

    pub fn count(&self, k: &str) -> u64 {
        self.counts.get(k).copied().unwrap_or(0)
    }
}

pub type SharedBook = Rc<RefCell<Book>>;

pub struct ServedArm {
    pub to_r: bool,
    pub book: SharedBook,
}

impl ServedArm {
    pub fn new(to_r: bool, book: &SharedBook) -> Self {
        Self {
            to_r,
            book: Rc::clone(book),
        }
    }

    fn o_step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        set_lab_route_to_r(b, false).expect("route to O");
        ensure_decode_arena(gpu, b).expect("arena");
        let key = plan_decode_step(b, gpu, pos)
            .unwrap_or_else(|e| panic!("pos {pos}: plan: {e}"))
            .key;
        // Exact gfx1151: the first token of a bucket is the owned hook's frozen eager warm token (a controller
        // bypass), not an owned step: it is never censused and never touches `last_o_key`.
        let halo = self.book.borrow().halo;
        let bucket = (key.bucket.lo, key.bucket.hi);
        if halo && !self.book.borrow().halo_warm.contains(&bucket) {
            return self.o_warm_step_halo(b, gpu, tok, pos, logits, bucket);
        }
        if !self.book.borrow().censused.contains(&key) {
            host::census_key(&mut self.book.borrow_mut(), b, gpu, pos, &key);
        }
        // The production route keeps one prepared program per bucket of the load resident (capacity = the load's
        // bucket count, never reached by the keys of one layout epoch): a step whose key is resident prepares
        // nothing, and a switch to it (the previous O step ran another key) counts one resident hit. A newer
        // layout epoch or load makes every older resident program stale and retires it first. Derived here
        // independently of the product's controller.
        let (prepared, counted_hit) = {
            let mut book = self.book.borrow_mut();
            book.resident.retain(|k| {
                k.load_generation == key.load_generation && k.layout_epoch == key.layout_epoch
            });
            let hit = book.resident.contains(&key);
            (!hit, hit && book.last_o_key.as_ref() != Some(&key))
        };
        let o0 = owned_stats(b)
            .expect("the owned policy is installed")
            .counters;
        let fx = memory_effects::snapshot();
        forward_plain_ar_gpu(b, gpu, tok, pos, logits)
            .unwrap_or_else(|e| panic!("pos {pos}: owned step failed: {e}"));
        let d = memory_effects::snapshot().since(fx);
        let st = owned_stats(b).expect("owned stats");
        let c = st.counters;
        let dl = |a: u64, z: u64| a - z;
        assert_eq!(
            [
                dl(c.owned_steps, o0.owned_steps),
                dl(c.g4_admitted_steps, o0.g4_admitted_steps),
                dl(c.submits, o0.submits),
                dl(c.retired, o0.retired),
                dl(c.commits, o0.commits),
            ],
            [1; 5],
            "pos {pos}: owned/g4_admitted/submits/retired/commits must each rise by one ({:?} -> {:?}; first decline {:?}, first failure {:?})",
            o0,
            c,
            st.first_decline,
            st.first_failure
        );
        assert_eq!(
            dl(c.fallback_tokens, o0.fallback_tokens),
            0,
            "pos {pos}: fallback"
        );
        assert_eq!(
            dl(c.sticky_hits, o0.sticky_hits),
            0,
            "pos {pos}: sticky hit"
        );
        assert_eq!(
            dl(c.prepares, o0.prepares),
            prepared as u64,
            "pos {pos}: prepares must rise iff the key is not resident (a switch to a resident program prepares nothing)"
        );
        assert_eq!(
            dl(c.resident_hits, o0.resident_hits),
            counted_hit as u64,
            "pos {pos}: a switch to a resident program counts one resident hit"
        );
        assert!(
            st.first_decline.is_none() && st.first_failure.is_none() && !st.quarantined,
            "pos {pos}: decline {:?} failure {:?} quarantined {}",
            st.first_decline,
            st.first_failure,
            st.quarantined
        );
        b.check_decode_health()
            .unwrap_or_else(|e| panic!("pos {pos}: health after an owned step: {e}"));
        if halo {
            assert_eq!(
                serve_stats(b).expect("serving state").last_route,
                Some(ServeRoute::Owned),
                "pos {pos}: a warmed Halo bucket must take the owned route"
            );
        }
        let mut book = self.book.borrow_mut();
        if !prepared {
            assert_eq!(
                d.launches, 0,
                "pos {pos}: a hot owned step issues no HIP launch"
            );
            if (d.htod, d.dtoh, d.dtod, d.memset) != (1, 1, 0, 0) {
                book.problems.push(format!(
                    "pos {pos}: hot owned step effects (htod, dtoh, dtod, memset) = {:?}, want (1, 1, 0, 0)",
                    (d.htod, d.dtoh, d.dtod, d.memset)
                ));
            }
        } else {
            book.prepares_expected += 1;
            book.resident.push(key.clone());
        }
        if counted_hit {
            book.hits_expected += 1;
        }
        book.last_o_key = Some(key);
        book.bump(if prepared { "o.prepare" } else { "o.hot" });
        StepEv {
            arm: ArmId::Owned,
            route: if prepared { "owned(prepare)" } else { "owned" },
            replay: false,
            launches: d.launches,
        }
    }

    /// Halo: the warm token of a not-yet-warmed bucket, through the owned hook (the lab selector is on O).
    fn o_warm_step_halo(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        bucket: (u32, u32),
    ) -> StepEv {
        let o0 = owned_stats(b).expect("the owned policy is installed");
        let fx = memory_effects::snapshot();
        forward_plain_ar_gpu(b, gpu, tok, pos, logits)
            .unwrap_or_else(|e| panic!("pos {pos}: halo warm token failed: {e}"));
        let d = memory_effects::snapshot().since(fx);
        let st = owned_stats(b).expect("owned stats");
        assert_eq!(
            serve_stats(b).expect("serving state").last_route,
            Some(ServeRoute::Eager(EagerReason::OwnedWarm)),
            "pos {pos}: the first token of bucket {bucket:?} must be the frozen eager warm token"
        );
        assert_eq!(
            st.counters, o0.counters,
            "pos {pos}: the warm token is a controller bypass: owned / fallback / sticky / prepares must not move"
        );
        assert_eq!(
            st.warm_steps,
            o0.warm_steps + 1,
            "pos {pos}: warm_steps must rise by one"
        );
        assert!(
            st.first_decline.is_none() && st.first_failure.is_none() && !st.quarantined,
            "pos {pos}: decline {:?} failure {:?} quarantined {}",
            st.first_decline,
            st.first_failure,
            st.quarantined
        );
        assert!(
            d.launches > 0,
            "pos {pos}: the warm token is a real HIP token"
        );
        b.check_decode_health()
            .unwrap_or_else(|e| panic!("pos {pos}: health after the warm token: {e}"));
        let mut book = self.book.borrow_mut();
        book.halo_warm.insert(bucket);
        book.bump("o.warm");
        StepEv {
            arm: ArmId::Owned,
            route: "eager(warm)",
            replay: false,
            launches: d.launches,
        }
    }

    /// Halo: R is the serving-state eager route (the incumbent: product eager, PM mix on).
    fn r_step_halo(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        set_lab_route_to_r(b, true).expect("route to R");
        ensure_decode_arena(gpu, b).expect("arena");
        let _key = plan_decode_step(b, gpu, pos)
            .unwrap_or_else(|e| panic!("pos {pos}: plan: {e}"))
            .key;
        let want = gfx1151_unpinned_eager(gpu)
            .expect("an unpinned exact-gfx1151 load has the unpinned-eager reason");
        let o0 = owned_stats(b).expect("the owned policy is installed");
        let fx = memory_effects::snapshot();
        forward_plain_ar_gpu(b, gpu, tok, pos, logits)
            .unwrap_or_else(|e| panic!("pos {pos}: R (serving-state eager) step failed: {e}"));
        let d = memory_effects::snapshot().since(fx);
        let s1 = serve_stats(b).expect("serving state");
        assert_eq!(
            s1.last_route,
            Some(ServeRoute::Eager(want)),
            "pos {pos}: the Halo R step must be the product eager return"
        );
        let st = owned_stats(b).expect("owned stats");
        assert_eq!(
            st.counters, o0.counters,
            "pos {pos}: an R step must not move the owned counters (the lab selector is a per-call bypass)"
        );
        assert_eq!(
            st.warm_steps, o0.warm_steps,
            "pos {pos}: an R step must not run a warm token"
        );
        assert!(
            d.launches > 0,
            "pos {pos}: the product eager token is a real HIP token"
        );
        self.book.borrow_mut().bump("r.replay");
        StepEv {
            arm: ArmId::ServedR,
            route: "eager",
            replay: true,
            launches: d.launches,
        }
    }

    fn r_step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        if self.book.borrow().halo {
            return self.r_step_halo(b, gpu, tok, pos, logits);
        }
        set_lab_route_to_r(b, true).expect("route to R");
        ensure_decode_arena(gpu, b).expect("arena");
        let key = plan_decode_step(b, gpu, pos)
            .unwrap_or_else(|e| panic!("pos {pos}: plan: {e}"))
            .key;
        let active = b
            .gpu_state
            .as_ref()
            .and_then(|gs| gs.decode_serve.as_ref())
            .and_then(|s| s.pm4_active_key().cloned());
        let s0 = serve_stats(b).expect("serving state");
        let warmed = s0.pm4.warm_steps > 0;
        let want = if active.as_ref() == Some(&key) {
            Pm4Route::Replay
        } else if warmed {
            Pm4Route::Recorded
        } else {
            Pm4Route::Warm
        };
        let o0 = owned_stats(b).map(|s| s.counters);
        gpu.replay.begin_replay_observation_window();
        let fx = memory_effects::snapshot();
        forward_plain_ar_gpu(b, gpu, tok, pos, logits)
            .unwrap_or_else(|e| panic!("pos {pos}: R step failed: {e}"));
        let d = memory_effects::snapshot().since(fx);
        let s1 = serve_stats(b).expect("serving state");
        let obs = gpu.replay.replay_observation();
        assert_eq!(
            s1.last_route,
            Some(ServeRoute::Pm4(want.clone())),
            "pos {pos}: route {:?} != predicted {}",
            s1.last_route,
            route_name(&want)
        );
        assert_eq!(
            owned_stats(b).map(|s| s.counters),
            o0,
            "pos {pos}: an R step must not move the owned counters (the lab selector is a per-call bypass)"
        );
        match want {
            Pm4Route::Replay => {
                assert_eq!(
                    d.launches, 0,
                    "pos {pos}: a PM4 replay issues no HIP launch"
                );
                assert_eq!(
                    (d.htod, d.dtoh, d.dtod, d.memset),
                    (1, 1, 0, 0),
                    "pos {pos}: pm4 replay effects"
                );
                assert_eq!(
                    (obs.count, obs.first_position, obs.last_position, obs.failed),
                    (1, Some(pos), Some(pos), false),
                    "pos {pos}: retained-replay observation"
                );
                assert_eq!(
                    s1.pm4.replays,
                    s0.pm4.replays + 1,
                    "pos {pos}: replays delta"
                );
            }
            Pm4Route::Recorded => {
                assert!(
                    d.launches > 0,
                    "pos {pos}: a recording token is a real HIP token"
                );
                assert_eq!(obs.count, 0, "pos {pos}: a recording token is not a replay");
                assert_eq!(s1.pm4.recordings, s0.pm4.recordings + 1);
            }
            Pm4Route::Warm => {
                assert!(
                    d.launches > 0,
                    "pos {pos}: the warm token is a real HIP token"
                );
                assert_eq!(obs.count, 0);
                assert_eq!(s1.pm4.warm_steps, s0.pm4.warm_steps + 1);
            }
            Pm4Route::Eager(_) => unreachable!("an eager route was asserted away above"),
        }
        self.book.borrow_mut().bump(match want {
            Pm4Route::Replay => "r.replay",
            Pm4Route::Recorded => "r.recorded",
            _ => "r.warm",
        });
        StepEv {
            arm: ArmId::ServedR,
            route: route_name(&want),
            replay: want == Pm4Route::Replay,
            launches: d.launches,
        }
    }
}

impl Arm for ServedArm {
    fn step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        if self.to_r {
            self.r_step(b, gpu, tok, pos, logits)
        } else {
            self.o_step(b, gpu, tok, pos, logits)
        }
    }
}
