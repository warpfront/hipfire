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
    ensure_decode_arena, forward_plain_ar_gpu, plan_decode_step, DecodeStepKey,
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
    /// Independent derivation of `prepares`: one per O step whose key differs from the previous O step's.
    pub prepares_expected: u64,
    pub counts: BTreeMap<String, u64>,
    pub problems: Vec<String>,
    pub censused: HashSet<DecodeStepKey>,
    pub census: Vec<Value>,
    pub tables: Option<Arc<OwnedTables>>,
    /// Programs built for the census, kept alive for the whole cell.
    pub graveyard: Vec<Authored>,
}

impl Book {
    pub fn new() -> Self {
        Self {
            measuring: true,
            last_o_key: None,
            prepares_expected: 0,
            counts: BTreeMap::new(),
            problems: Vec::new(),
            censused: HashSet::new(),
            census: Vec::new(),
            tables: None,
            graveyard: Vec::new(),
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
        if !self.book.borrow().censused.contains(&key) {
            host::census_key(&mut self.book.borrow_mut(), b, gpu, pos, &key);
        }
        let prepared = self.book.borrow().last_o_key.as_ref() != Some(&key);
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
            "pos {pos}: prepares must rise iff the key changed"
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

    fn r_step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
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
