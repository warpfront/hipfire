// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared lifecycle for Qwen4 AR and verify bodies.

use crate::pipeline::sealed_moe::{
    retained_body_action, specialized_sealed_moe_retained_admission, RetainedBodyAction,
    SpecializedRouteAdmission,
};
use rdna_compute::replay::{ReplayController, ShadowBodyRoute};
pub use rdna_compute::retained_keys::RetainedStorageLayout;
use rdna_compute::retained_keys::{CaptureKind, KeyStats, KeyWindow, RetainedKeys, VerifyRecipe};
use rdna_compute::Gpu;
use std::cell::Cell;

/// Shape and live GDN slot identity for a Qwen4 retained-body forward.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BodyKey {
    pub rows: usize,
    pub live_slot: Option<usize>,
}

/// Per-forward inputs that control retained-body routing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BodyReplay {
    pub position: usize,
    pub eligible: bool,
    pub deferred_ple: bool,
    pub donor_resident: bool,
    pub wait_aql: bool,
    /// The profile is a developer one: an armed controller is refused with a log line.
    pub developer_profile: bool,
    /// Test-only planted fault (T0 oracle): bind the active tape to any GDN half.
    pub planted_wrong_half: bool,
    /// The forward stages host experts through per-layer stage hooks.
    pub staged: bool,
}

/// Whether a forward may record or replay a retained body, before the GDN slot latch.
pub fn body_eligible(replay: &BodyReplay, rows: usize, verify_active: bool) -> bool {
    replay.eligible
        // A replay skips the stage hooks that refill the shared expert buffers for each layer.
        && !replay.staged
        && (rows == 1 || verify_active)
}

/// Owns optional verify-body keys; the canonical row-one AR controller stays in `Gpu::replay`.
pub struct RetainedBodies {
    verify: Option<RetainedKeys>,
    record_serial: u64,
}

/// Route-identity key under which a retained tape latches the GDN recurrent slot.
pub const QWEN4_GDN_SLOT_IDENTITY_KEY: u64 = u64::from_be_bytes(*b"qwen4gdn");

/// Appended to every Qwen4 fallback after a recording forward.
const RECORDED_FORWARD_NOTE: &str = "the forward that recorded the tape ran on the recorded \
     route, so its output (and the state it wrote) may not be byte-identical to plain HIP; \
     later forwards are plain HIP";

impl RetainedBodies {
    pub fn new(verify: Option<RetainedKeys>) -> Self {
        Self {
            verify,
            record_serial: 0,
        }
    }

    pub fn verify_armed(&self) -> bool {
        self.verify.is_some()
    }

    pub fn set_verify_lane_count(&mut self, max_lanes: usize) {
        if let Some(keys) = &mut self.verify {
            keys.set_lane_count(max_lanes);
        }
    }

    /// Whether verify keys are armed for every verify row count in `rows` on this GPU.
    pub fn verify_covers_rows(&self, gpu: &Gpu, rows: std::ops::RangeInclusive<usize>) -> bool {
        self.verify
            .as_ref()
            .is_some_and(|keys| keys.covers_rows(gpu, rows))
    }

    pub fn verify_active(&self) -> bool {
        self.verify.as_ref().is_some_and(RetainedKeys::active)
    }

    /// Changes when a verify window pays to open a recording.
    pub fn record_serial(&self) -> u64 {
        self.record_serial
    }

    /// What the verify key of this shape and capture does with its next forward.
    pub fn verify_key_window(
        &self,
        gpu: &Gpu,
        rows: usize,
        identity: usize,
        capture: &CaptureKind,
        position: usize,
        layout: RetainedStorageLayout,
    ) -> Option<KeyWindow> {
        self.verify
            .as_ref()
            .map(|keys| keys.window(gpu, rows, identity, capture, position, layout))
    }

    /// `(rows, identity, stats)` of every verify key and the keys still pending a recording.
    #[allow(clippy::type_complexity)]
    pub fn verify_key_report(
        &self,
    ) -> Option<(Vec<(usize, usize, KeyStats)>, Vec<(usize, usize)>)> {
        self.verify
            .as_ref()
            .map(|keys| (keys.stats(), keys.pending()))
    }

    /// Install a verify controller for this forward and park the row-one controller.
    pub fn admit_verify(
        &mut self,
        gpu: &mut Gpu,
        key: BodyKey,
        capture: &CaptureKind,
        position: usize,
        layout: RetainedStorageLayout,
    ) -> bool {
        let (Some(verify), Some(live_slot)) = (self.verify.as_mut(), key.live_slot) else {
            return false;
        };
        let admitted = verify.admit(gpu, key.rows, live_slot, capture, position, layout);
        if key.rows >= 2 {
            eprintln!(
                "[qwen4-verify-tape] window rows={} position={position} \
                 capture={} admitted={admitted}",
                key.rows,
                match capture {
                    CaptureKind::WideHidden {
                        recipe: VerifyRecipe::Grouped,
                    } => "wide_hidden",
                    CaptureKind::WideHidden {
                        recipe: VerifyRecipe::DecodeRows,
                    } => "wide_hidden_decode_rows",
                    CaptureKind::WideHidden {
                        recipe: VerifyRecipe::BatchedRows,
                    } => "wide_hidden_batched_rows",
                    CaptureKind::Layers {
                        recipe: VerifyRecipe::Grouped,
                        ..
                    } => "layers",
                    CaptureKind::Layers {
                        recipe: VerifyRecipe::DecodeRows,
                        ..
                    } => "layers_decode_rows",
                    CaptureKind::Layers {
                        recipe: VerifyRecipe::BatchedRows,
                        ..
                    } => "layers_batched_rows",
                }
            );
        }
        admitted
    }

    /// Return an admitted verify key's controller to the key store.
    pub fn release(&mut self, gpu: &mut Gpu) {
        if let Some(verify) = self.verify.as_mut() {
            verify.release(gpu);
        }
    }

    /// Open or route one retained body and return whether the HIP body must be skipped.
    ///
    /// # Safety
    /// The caller must stage every host input read by the retained tape, keep every
    /// captured allocation and pointee live in the same layout, and make `validate`
    /// and `bindings` prove the complete current model binding before replay.
    pub unsafe fn try_replay<'a, E, I>(
        &mut self,
        gpu: &mut Gpu,
        key: BodyKey,
        replay: BodyReplay,
        diagnostic_capture: &mut bool,
        quiescent: &Cell<bool>,
        invalid: impl Fn(String) -> E,
        validate: impl Fn() -> Result<(), E>,
        bindings: impl Fn() -> I,
    ) -> Result<bool, E>
    where
        E: From<hip_bridge::HipError>,
        I: Iterator<Item = (u64, &'a str)>,
    {
        let verify_active = self.verify.as_ref().is_some_and(RetainedKeys::active);
        let gdn_slot = if gpu.replay.is_enabled() {
            key.live_slot.map(|slot| format!("{slot:#x}"))
        } else {
            None
        };
        let eligible = body_eligible(&replay, key.rows, verify_active)
            && gpu
                .replay
                .route_identity(QWEN4_GDN_SLOT_IDENTITY_KEY)
                .is_none_or(|latched| {
                    replay.planted_wrong_half || gdn_slot.as_deref() == Some(latched)
                });
        let recordable = eligible && !replay.developer_profile;
        gpu.replay.set_forward_eligible(recordable);
        let shadow_route = if recordable {
            gpu.replay.shadow_body_route()
        } else {
            None
        };

        if shadow_route.is_none() {
            // A verify key skips the transport refusal of the AR tape. Its gate is
            // offline: the M4 binding proof and the keys-armed eager digest equality.
            let admission = if replay.developer_profile {
                SpecializedRouteAdmission::Refused {
                    reason: "developer profiles never record a retained body",
                }
            } else if verify_active {
                specialized_sealed_moe_retained_admission()
            } else {
                qwen4_retained_admission(
                    &gpu.replay,
                    &gpu.arch_caps,
                    specialized_sealed_moe_retained_admission(),
                )
            };
            match retained_body_action(eligible, gpu.replay.state(), admission) {
                RetainedBodyAction::Ineligible => {}
                RetainedBodyAction::Refuse { reason } => {
                    gpu.replay.poison(reason);
                    eprintln!(
                        "[redline] qwen4: retained body not armed on {} ({} transport): \
                         {reason}; running plain HIP, output is byte-identical to \
                         HIPFIRE_REPLAY_BACKEND=hip",
                        gpu.arch,
                        gpu.replay.transport_name()
                    );
                }
                RetainedBodyAction::Arm { diagnostic } => {
                    if verify_active {
                        validate()?;
                    }
                    *diagnostic_capture = diagnostic;
                    // Materialize the GDN counters before the retained window opens.
                    rdna_compute::tensor_ops::ensure_gdn_pair_counters(gpu)?;
                    gpu.replay
                        .begin_auto_capture_if_armed()
                        .map_err(|reason| invalid(reason.to_owned()))?;
                    if let Some(slot) = gdn_slot.as_deref() {
                        if gpu.replay.is_recording() {
                            if verify_active {
                                self.record_serial = self.record_serial.wrapping_add(1);
                                for (key, identity) in bindings() {
                                    gpu.replay
                                        .note_route_identity(key, identity)
                                        .map_err(&invalid)?;
                                }
                            }
                            gpu.replay
                                .note_route_identity(QWEN4_GDN_SLOT_IDENTITY_KEY, slot)
                                .map_err(&invalid)?;
                        }
                    }
                }
                RetainedBodyAction::Route => {}
            }
        }

        let pm4_route = match shadow_route {
            Some(ShadowBodyRoute::Plan) => gpu.replay.prepared_pm4_plan_ready(),
            Some(_) => false,
            None => {
                gpu.replay.should_route_pm4()
                    && self
                        .verify
                        .as_ref()
                        .filter(|keys| keys.active())
                        .is_none_or(RetainedKeys::replay_allowed)
            }
        };
        let aql_route = match shadow_route {
            Some(ShadowBodyRoute::Plan) => gpu.replay.prepared_aql_plan_ready(),
            Some(_) => false,
            None => gpu.replay.should_route_aql(),
        };
        if replay.deferred_ple && (pm4_route || aql_route || shadow_route.is_some()) {
            return Err(invalid(
                "Qwen4 retained body with deferred PLE staging".to_owned(),
            ));
        }
        if pm4_route || aql_route || shadow_route == Some(ShadowBodyRoute::HipOracle) {
            validate()?;
            // The T0 oracle's planted wrong-half tape skips the identity gate.
            let identities = if replay.planted_wrong_half {
                Ok(())
            } else {
                gpu.replay.validate_route_identities(|identity_key| {
                    if identity_key == QWEN4_GDN_SLOT_IDENTITY_KEY {
                        return gdn_slot.as_deref();
                    }
                    bindings()
                        .find(|(key, _)| *key == identity_key)
                        .map(|(_, identity)| identity)
                })
            };
            if let Err(reason) = identities {
                gpu.replay
                    .poison(format!("Qwen4 retained route binding changed: {reason}"));
                return Err(invalid(format!("Qwen4 retained replay refused: {reason}")));
            }
        }

        debug_assert!(
            !(pm4_route || aql_route || shadow_route == Some(ShadowBodyRoute::HipOracle))
                || replay.donor_resident,
            "a retained replay was submitted while the donor tail is not resident"
        );
        if pm4_route || (replay.wait_aql && aql_route) {
            let staging_sync = match gpu.active_stream.as_ref() {
                Some(stream) => gpu.hip.stream_synchronize(stream),
                None => gpu.hip.stream_synchronize_default(),
            };
            if let Err(error) = staging_sync {
                gpu.replay.poison(format!(
                    "Qwen4 retained staging-stream sync failed: {error}"
                ));
                return Err(invalid(format!(
                    "Qwen4 retained replay refused: staging-stream sync before retained replay failed: {error}"
                )));
            }
        }

        let routed = if pm4_route {
            // SAFETY: upheld by this method's caller contract and the binding checks above.
            quiescent.set(false);
            let replay_fx0 = verify_active.then(hip_bridge::memory_effects::snapshot);
            match unsafe { gpu.replay_pm4_routed_checked(replay.position) } {
                Ok(_) => {
                    quiescent.set(true);
                    if let Some(fx0) = replay_fx0 {
                        let hip_launches =
                            hip_bridge::memory_effects::snapshot().since(fx0).launches;
                        if let Some(verify) = self.verify.as_mut() {
                            verify.note_replay(hip_launches);
                        }
                        eprintln!(
                            "[qwen4-verify-tape] replay rows={} position={} hip_launches={hip_launches}",
                            key.rows, replay.position
                        );
                    }
                    true
                }
                Err(failure) => {
                    return Err(invalid(pm4_failure(
                        gpu,
                        self.verify.as_mut(),
                        quiescent,
                        failure,
                    )));
                }
            }
        } else if shadow_route == Some(ShadowBodyRoute::HipOracle) {
            let launches = gpu.replay.retained_body_launches();
            match gpu.replay_recorded_hip_prefix_at(launches, replay.position) {
                Ok(_) => true,
                Err(reason) => {
                    return Err(invalid(format!(
                        "Qwen4 recorded-HIP oracle failed: {reason}"
                    )));
                }
            }
        } else if aql_route {
            // SAFETY: upheld by this method's caller contract and the binding checks above.
            quiescent.set(false);
            match unsafe { gpu.replay.replay_linear_aql(replay.position) } {
                Ok(_) => {
                    quiescent.set(true);
                    true
                }
                Err(reason) => {
                    gpu.replay
                        .poison(format!("Qwen4 AQL replay failed: {reason}"));
                    return Err(invalid(format!("Qwen4 retained replay failed: {reason}")));
                }
            }
        } else {
            false
        };
        Ok(routed)
    }

    /// Close the retained recording this forward opened, if the automatic lifecycle owns it.
    pub fn finish(&mut self, gpu: &mut Gpu, position: usize, diagnostic_capture: bool) {
        if !gpu.replay.should_auto_finalize_capture() {
            return;
        }
        match self.verify.as_mut().filter(|keys| keys.active()) {
            Some(verify) => verify.finish_capture(gpu, position),
            None => finish_qwen4_capture(gpu, diagnostic_capture),
        }
    }

    /// Poison an open recording after its forward fails.
    pub fn abort(&self, gpu: &mut Gpu) {
        if gpu.replay.is_recording() {
            gpu.replay
                .poison("qwen4 capture failed; later forwards fall back to HIP");
            eprintln!("[redline] qwen4 capture failed; later forwards fall back to HIP");
        }
    }
}

/// Admission of a Qwen4 retained body on this controller and arch.
pub fn qwen4_retained_admission(
    replay: &ReplayController,
    caps: &rdna_compute::arch_caps::ArchCaps,
    admission: SpecializedRouteAdmission,
) -> SpecializedRouteAdmission {
    // The GDN conv carries a position kernarg. Exact gfx1151 PM4 decode equals the
    // recorded-HIP route byte for byte (HIPF-663). gfx1150 and gfx1152, the other
    // RDNA3.5 APUs, are admitted with it without a hardware run (HIPF-270, maintainer
    // decision HIPF-963 D4); every other gfx10/gfx11 part is unvalidated.
    let needs = rdna_compute::replay::RetainedTapeNeeds {
        position_kernargs: true,
        gfx10_11_pm4_unvalidated: !caps.is_rdna35_apu(),
    };
    match (admission, replay.transport_refusal(caps.arch(), needs)) {
        (SpecializedRouteAdmission::Admitted, Some(reason)) => {
            SpecializedRouteAdmission::Refused { reason }
        }
        (admission, _) => admission,
    }
}

/// Close a recorded Qwen4 body: census, then install the prepared plan, or refuse
/// it for a measurement-only capture.
///
/// Prepare failure after a successful HIP warmup poisons the route (sticky
/// fallback) rather than failing the request that already produced output; a
/// window that launched more kernels than it recorded is one such failure.
/// The plan covers the retained body only (`mark_body_end`): the head runs on
/// HIP after every replay.
fn finish_qwen4_capture(gpu: &mut Gpu, diagnostic_capture: bool) {
    let effects = gpu.replay.capture_window_effects();
    let summary = gpu.replay.capture_summary();
    eprintln!(
        "[redline] qwen4 capture census: computed={} recorded={} \
         unique_kernels={} sequence_hash={:016x}",
        effects.launches, summary.launch_count, summary.unique_kernel_count, summary.sequence_hash
    );
    eprintln!(
        "[redline] qwen4 capture census: effects inside window — htod={} dtod={} dtoh={} memset={}",
        effects.htod, effects.dtod, effects.dtoh, effects.memset
    );
    if !effects.replayable() {
        eprintln!(
            "[redline] qwen4 capture census: effect-incomplete — {} device copy(ies), {} readback(s) \
             and {} memset(s) inside the window are state the tape cannot replay; prepare refuses it",
            effects.dtod, effects.dtoh, effects.memset
        );
    }
    if diagnostic_capture {
        let reason =
            "diagnostic specialized-MoE capture only; no plan installed (the model runs on \
                      HIP)";
        gpu.replay.poison(reason);
        eprintln!("[redline] qwen4: {reason}");
        return;
    }
    if let Err(reason) = gpu.hip.device_synchronize() {
        let reason = format!("qwen4 capture sync failed: {reason:?}");
        gpu.replay.poison(reason.clone());
        eprintln!(
            "[redline] qwen4 capture could not be closed or prepared: {reason}; \
             {RECORDED_FORWARD_NOTE}"
        );
        return;
    }
    if let Err(reason) = gpu.replay.finish_capture() {
        gpu.replay.poison(reason.clone());
        eprintln!(
            "[redline] qwen4 capture could not be closed or prepared: {reason}; \
             {RECORDED_FORWARD_NOTE}"
        );
        return;
    }
    let launches = gpu.replay.retained_body_launches();
    let prepared = if gpu.replay.uses_pm4_transport() {
        gpu.replay
            .prepare_pm4_prefix(gpu.device_id as usize, launches)
            .map(|_| ())
    } else {
        gpu.replay
            .prepare_linear_aql_prefix(gpu.device_id as usize, launches)
            .map(|_| ())
    };
    match prepared {
        Ok(()) => eprintln!(
            "[redline] qwen4 retained body prepared: transport={} dispatches={launches}",
            gpu.replay.transport_name()
        ),
        Err(reason) => {
            let reason = format!("Redline prepare after warmup failed: {reason}");
            gpu.replay.poison(reason.clone());
            eprintln!("[redline] falling back to HIP: {reason}; {RECORDED_FORWARD_NOTE}");
        }
    }
}

fn pm4_failure(
    gpu: &mut Gpu,
    verify: Option<&mut RetainedKeys>,
    quiescent: &Cell<bool>,
    failure: rdna_compute::replay::RetainedReplayFailure,
) -> String {
    let reason = failure.error;
    let retired = failure.quiescence == rdna_compute::replay::ReplayQuiescence::Proven;
    quiescent.set(retired);
    if retired {
        gpu.replay
            .poison(format!("Qwen4 PM4 replay failed: {reason}"));
        return format!("Qwen4 retained replay failed: {reason}");
    }
    // Neither a HIP wait nor cache cancellation can retire a PM4 submission.
    let message = format!(
        "Qwen4 retained replay failed: {reason}; PM4 retirement is unknown; process restart required"
    );
    gpu.quarantine_retained_replay_owners(message.clone());
    if let Some(keys) = verify {
        keys.poison_all(&message);
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna_compute::replay::{ReplayQuiescence, RetainedReplayFailure};

    #[test]
    #[ignore = "requires HIP"]
    fn pm4_failure_without_expert_cache() {
        // Quarantine is process-wide. Do not poison unrelated tests or the other arm.
        let Ok(arm) = std::env::var("TEST_PM4_FAILURE_ARM") else {
            for arm in ["ar", "verify"] {
                assert!(std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "pm4_failure_without_expert_cache"])
                    .env("TEST_PM4_FAILURE_ARM", arm)
                    .status()
                    .unwrap()
                    .success());
            }
            return;
        };
        let mut verify = (arm == "verify").then(|| RetainedKeys::new(vec![2], true, 1));
        let mut gpu = Gpu::init().unwrap();
        let retired = Cell::new(false);
        let failure = |quiescence| RetainedReplayFailure {
            error: "test submit failure".into(),
            quiescence,
        };
        pm4_failure(
            &mut gpu,
            verify.as_mut(),
            &retired,
            failure(ReplayQuiescence::Proven),
        );
        assert!(retired.get() && gpu.quarantined().is_none());
        pm4_failure(
            &mut gpu,
            verify.as_mut(),
            &retired,
            failure(ReplayQuiescence::Unknown),
        );
        assert!(!retired.get() && gpu.quarantined().is_some());
        assert!(Gpu::init().is_err());
    }
}
