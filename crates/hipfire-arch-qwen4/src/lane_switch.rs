// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The step-level concurrency switch of multi-card native-MTP lanes, one
//! topology-neutral policy shared by EP ([`crate::ep_mesh_serve`]) and PP.
//!
//! Native MTP windows win at low concurrency (measured EP2: C1-C4) and lose
//! to plain AR rows once many lanes already fill the verify rows. Each step
//! the driver decides from the number of decoding lanes it carries:
//! native while `active <= max_active`, AR from `active >= max_active + 2`,
//! and in between the previous decision stands (hysteresis, so a count
//! hovering around the edge does not flap). An AR window of a spec lane is
//! the protocol's one-token window (`remaining = 1`: `ArSynced`, the head
//! stays aligned), so a lane crossing in either direction loses no state.
//!
//! The same count also sizes the mixed lane store: only the first
//! [`spec_lane_count`] slots carry MTP state (target ring, head); the rest are
//! AR-only lanes, so the reservation (and the resident-expert cost) is that
//! of `max_active` MTP lanes, not of every lane.

/// Default `max_active`: native windows up to 8 lanes in a step (native C8; `8` is the lane store
/// size of the serve route, so every slot carries MTP state). `HIPFIRE_EP_MTP_LANE_MAX_ACTIVE=3`
/// restores the previous switch (3 MTP lanes at K=2 keep 24 resident expert layers at 8 lanes;
/// measured), which forced AR windows from 5 active lanes up.
pub const DEFAULT_MAX_ACTIVE: usize = 8;

/// `HIPFIRE_EP_MTP_LANE_NATIVE_ALL=1` (developer; default off): every lane slot
/// carries MTP state and no step is forced to AR windows by the lane count.
/// The per-lane floor (`mtp_lanes::LaneSpecPolicy`, priced by the store's
/// `LaneCostModel` in AR-row units) then decides per window whether a native
/// window beats an AR row, so the step-level switch above stops overriding it.
/// It reserves MTP state (target ring, head) for every lane, which costs
/// resident experts, and it makes slot 7 a native lane, which the 8-lane
/// sampled oracle currently flags (lane 7, `PARITY.md` 4.9 (j)): not a default
/// until that is explained and the wide verify has landed.
pub const NATIVE_ALL_ENV: &str = "HIPFIRE_EP_MTP_LANE_NATIVE_ALL";

/// The `max_active` [`NATIVE_ALL_ENV`] stands for: above any lane count a store
/// can have, and small enough that `max_active + 2` cannot overflow.
pub const NATIVE_ALL_MAX_ACTIVE: usize = 1 << 16;

/// Lane draft-depth cap when [`NATIVE_ALL_ENV`] is on and `HIPFIRE_EP_MTP_LANE_K`
/// is unset: the per-lane depth chooser (`batched_depth` over each lane's
/// measured per-depth agreement and priced windows) picks the depth up to this,
/// so a code lane (per-position acceptance 1.00/.955/.914) runs deep and a
/// story lane (.67/.57/.62) stops at 2-3 inside the same cap.
pub const NATIVE_ALL_LANE_K: usize = 5;

/// The shipped lane draft-depth cap (`HIPFIRE_EP_MTP_LANE_K` unset, flag off).
/// 5 with the lane cost profile of `mtp_lanes` (gfx1201: per-request fit, even
/// split of one 8-row group over the step's lanes, so deeper K never spills at
/// C2..C4); `HIPFIRE_EP_MTP_LANE_K=2` restores the previous cap.
pub const DEFAULT_LANE_K: usize = 5;

/// [`NATIVE_ALL_ENV`] on.
pub fn native_all() -> bool {
    hipfire_config::developer_bool(NATIVE_ALL_ENV, false)
}

/// `max_active` for a flag state and an explicit `HIPFIRE_EP_MTP_LANE_MAX_ACTIVE`
/// value: [`NATIVE_ALL_MAX_ACTIVE`] when the flag is on (the explicit value is
/// then ignored), else the explicit value or [`DEFAULT_MAX_ACTIVE`], at least 1.
pub fn max_active_for(native_all: bool, explicit: Option<usize>) -> usize {
    if native_all {
        return NATIVE_ALL_MAX_ACTIVE;
    }
    explicit.unwrap_or(DEFAULT_MAX_ACTIVE).max(1)
}

/// The lane draft-depth cap for a flag state: [`NATIVE_ALL_LANE_K`] on,
/// [`DEFAULT_LANE_K`] off.
pub fn default_lane_k_for(native_all: bool) -> usize {
    if native_all {
        NATIVE_ALL_LANE_K
    } else {
        DEFAULT_LANE_K
    }
}

/// [`default_lane_k_for`] under the process environment.
pub fn default_lane_k() -> usize {
    default_lane_k_for(native_all())
}

/// `HIPFIRE_EP_MTP_LANE_MAX_ACTIVE` (developer; the name predates PP), else
/// [`DEFAULT_MAX_ACTIVE`]; unbounded under [`NATIVE_ALL_ENV`]. At least 1.
pub fn max_active() -> usize {
    max_active_for(
        native_all(),
        hipfire_config::developer_var("HIPFIRE_EP_MTP_LANE_MAX_ACTIVE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
    )
}

/// The window mode of a step carrying `active` decoding lanes after a step
/// whose mode was `prev_native`: `true` = native windows, `false` = AR.
pub fn native_mode(active: usize, prev_native: bool, max_active: usize) -> bool {
    if active <= max_active {
        true
    } else if active >= max_active + 2 {
        false
    } else {
        prev_native
    }
}

/// MTP-carrying slots of a store of `max_lanes` lanes: `max_active`, never
/// more than the store has. Slots at or above it are AR-only lanes.
pub fn spec_lane_count(max_lanes: usize, max_active: usize) -> usize {
    max_active.min(max_lanes)
}

/// Native-MTP lanes of Qwen4-35B-A3B on one gfx1201 run draft windows only while at most this
/// many lanes decode in a step; above it every lane takes AR windows. Measured: MTP lanes beat AR
/// lanes at 2 clients (+17% easy, -1.2% mixed, -2.7% hard) and lose from 4 (-8.5..-24%).
pub const MOE35B_GFX1201_NATIVE_MAX: usize = 2;

/// Whether a single-card native-MTP lane step carrying `active` decoding lanes drafts: always,
/// except Qwen4-35B-A3B on gfx1201 above [`MOE35B_GFX1201_NATIVE_MAX`]. Decided afresh each
/// step (no hysteresis), so lanes switch as others join and leave; an AR window is the
/// protocol's one-token window (the head stays aligned), so a lane crossing loses no state and
/// its ids are unchanged.
pub fn single_card_native(
    profile: &crate::config::Qwen4Profile,
    caps: &rdna_compute::arch_caps::ArchCaps,
    active: usize,
) -> bool {
    !(profile.is_moe_35b() && caps.is_gfx1201()) || active <= MOE35B_GFX1201_NATIVE_MAX
}

/// The `(tag, drafts)` window budgets of a step: unchanged on a native step, every lane's
/// drafts zero (an AR window) otherwise.
pub fn window_budgets<T: Copy>(
    rows: &[(T, usize)],
    native: bool,
) -> std::borrow::Cow<'_, [(T, usize)]> {
    if native {
        std::borrow::Cow::Borrowed(rows)
    } else {
        std::borrow::Cow::Owned(rows.iter().map(|&(tag, _)| (tag, 0)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(arch: &str) -> rdna_compute::arch_caps::ArchCaps {
        rdna_compute::arch_caps::ArchCaps::new(
            arch,
            std::sync::Arc::new(rdna_compute::feature_flags::FeatureFlags::for_test(arch)),
        )
    }

    /// Rule (2): the 35B on gfx1201 drafts at 1 and 2 lanes, takes AR windows from 3, and
    /// switches back the step the third lane leaves (2 -> 3 -> 2), with no hysteresis.
    #[test]
    fn the_35b_on_gfx1201_drafts_only_up_to_two_lanes_and_switches_each_step() {
        use crate::config::Qwen4Profile::Moe35bA3b;
        let r9700 = caps("gfx1201");
        let modes: Vec<bool> = [1, 2, 3, 2, 3, 4, 8, 3, 2, 1]
            .into_iter()
            .map(|active| single_card_native(&Moe35bA3b, &r9700, active))
            .collect();
        assert_eq!(
            modes,
            [true, true, false, true, false, false, false, false, true, true]
        );
        let rows = [(7u64, 5usize), (9, 3), (11, 4)];
        assert_eq!(&*window_budgets(&rows, true), &rows);
        assert_eq!(&*window_budgets(&rows, false), &[(7, 0), (9, 0), (11, 0)]);
    }

    /// Halo (gfx1151) and Flash-Next keep native windows at every lane count.
    #[test]
    fn halo_and_flash_next_lanes_always_draft() {
        use crate::config::Qwen4Profile::{FlashNext, Moe35bA3b};
        let (r9700, halo) = (caps("gfx1201"), caps("gfx1151"));
        for active in 1..=8 {
            assert!(single_card_native(&Moe35bA3b, &halo, active));
            assert!(single_card_native(&FlashNext, &r9700, active));
            assert!(single_card_native(&FlashNext, &halo, active));
        }
    }

    #[test]
    fn native_up_to_max_active_ar_from_two_above_and_held_between() {
        assert!(native_mode(1, false, 4));
        assert!(native_mode(4, false, 4));
        assert!(!native_mode(6, true, 4));
        assert!(!native_mode(8, true, 4));
        // 5 lanes: the previous decision stands (no flapping).
        assert!(native_mode(5, true, 4));
        assert!(!native_mode(5, false, 4));
    }

    #[test]
    fn a_count_hovering_at_the_edge_does_not_flap() {
        let mut mode = true;
        let mut flips = 0;
        for active in [4, 5, 4, 5, 5, 4, 5, 4] {
            let next = native_mode(active, mode, 4);
            flips += usize::from(next != mode);
            mode = next;
        }
        assert_eq!(flips, 0);
    }

    #[test]
    fn spec_lanes_are_capped_by_the_store() {
        assert_eq!(spec_lane_count(8, 4), 4);
        assert_eq!(spec_lane_count(2, 4), 2);
    }

    #[test]
    fn native_all_lifts_max_active_and_raises_the_depth_cap() {
        assert_eq!(max_active_for(false, None), DEFAULT_MAX_ACTIVE);
        assert_eq!(max_active_for(false, Some(0)), 1);
        assert_eq!(max_active_for(false, Some(6)), 6);
        // The flag wins over an explicit cap.
        assert_eq!(max_active_for(true, Some(2)), NATIVE_ALL_MAX_ACTIVE);
        assert_eq!(default_lane_k_for(false), DEFAULT_LANE_K);
        assert_eq!(default_lane_k_for(true), NATIVE_ALL_LANE_K);
        assert_eq!(DEFAULT_LANE_K, 5, "the shipped default");
    }

    /// Native C8 is the default: a step of up to 8 lanes runs native windows whatever the previous
    /// mode was, and every slot of an 8-lane store carries MTP state; `HIPFIRE_EP_MTP_LANE_MAX_ACTIVE=3`
    /// restores the previous switch (AR from 5 lanes up).
    #[test]
    fn native_c8_is_the_default_and_the_explicit_value_restores_the_old_switch() {
        assert_eq!(DEFAULT_MAX_ACTIVE, 8);
        let cap = max_active_for(false, None);
        for lanes in 1..=8 {
            assert!(native_mode(lanes, false, cap), "{lanes}");
            assert!(native_mode(lanes, true, cap), "{lanes}");
        }
        assert_eq!(spec_lane_count(8, cap), 8);
        assert!(!native_mode(10, true, cap));
        let previous = max_active_for(false, Some(3));
        assert_eq!(previous, 3);
        assert!(native_mode(3, false, previous));
        assert!(!native_mode(5, false, previous));
        assert!(!native_mode(8, true, previous));
        assert_eq!(spec_lane_count(8, previous), 3);
    }

    #[test]
    fn native_all_runs_native_windows_at_every_lane_count() {
        let cap = max_active_for(true, None);
        for lanes in 1..=64 {
            assert!(native_mode(lanes, false, cap), "{lanes}");
            assert!(native_mode(lanes, true, cap), "{lanes}");
            assert_eq!(
                spec_lane_count(lanes, cap),
                lanes,
                "every slot is an MTP slot"
            );
        }
        // `max_active + 2` cannot overflow
        assert!(native_mode(cap, false, cap));
    }
}
