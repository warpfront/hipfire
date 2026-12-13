// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Retained verify bodies keyed by the verify batch, one manual controller per batch.
//!
//! The first window of a batch records its forward and prepares a single-recording
//! tape (no calibration: the body reads its position from uploaded buffers). Later
//! windows replay it. A failed contract probe or prepare poisons only that batch,
//! which then runs the HIP body. The model owns input upload, rollback and the
//! forward body; [`BatchBodies::clear`] must run before any captured allocation moves.

use rdna_compute::replay::{ReplayController, ReplayState};
use rdna_compute::Gpu;
use std::collections::BTreeMap;

/// Transport of the prepared tapes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchTransport {
    Pm4,
    Aql,
}

/// Names in logs and errors, and the developer launch dumps of a recording.
#[derive(Clone, Copy, Debug)]
pub struct BatchBodyLog {
    /// Error prefix, e.g. `"DSpark verify"`.
    pub what: &'static str,
    /// Log tag stem, e.g. `"ds4-dspark-verify"` (the transport is appended).
    pub tag: &'static str,
    /// Dump prefix, e.g. `"DS4_DSPARK_PM4"` (`_INVENTORY` / `_SEQUENCE` is appended).
    pub dump: &'static str,
    pub inventory: bool,
    pub sequence: bool,
}

/// Prepared verify tapes, keyed by the batch they were recorded at.
#[derive(Default)]
pub struct BatchBodies {
    bodies: BTreeMap<usize, ReplayController>,
}

impl BatchBodies {
    /// Drop every tape (and its queues and kernargs).
    pub fn clear(&mut self) {
        self.bodies.clear();
    }

    /// Either the model or the current request can hold tapes for the same cache.
    /// Call before the first allocation can move, not after growth succeeds.
    pub fn before_cache_growth(
        parked: Option<&mut Self>,
        detached: Option<&mut Self>,
        may_move: bool,
    ) {
        if may_move {
            for tapes in [parked, detached].into_iter().flatten() {
                tapes.clear();
            }
        }
    }

    /// Replay, record or run `body` for one verify window of `batch` rows at `position`.
    ///
    /// `body` runs the forward on preuploaded inputs. It runs at most once.
    ///
    /// # Safety
    /// Every dynamic input the tape reads must be uploaded and complete before the call,
    /// and every allocation a prepared tape names must be live in the recorded layout.
    pub unsafe fn run_window(
        &mut self,
        gpu: &mut Gpu,
        batch: usize,
        position: usize,
        transport: BatchTransport,
        log: &BatchBodyLog,
        body: impl FnOnce(&mut Gpu) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut controller = self
            .bodies
            .remove(&batch)
            .unwrap_or_else(|| match transport {
                BatchTransport::Aql => ReplayController::new_manual_aql(),
                BatchTransport::Pm4 => ReplayController::new_manual_pm4(),
            });
        std::mem::swap(&mut gpu.replay, &mut controller);
        // SAFETY: forwarded from this method's contract.
        let result = unsafe { window(gpu, batch, position, transport, log, body) };
        std::mem::swap(&mut gpu.replay, &mut controller);
        self.bodies.insert(batch, controller);
        result
    }
}

unsafe fn window(
    gpu: &mut Gpu,
    batch: usize,
    position: usize,
    transport: BatchTransport,
    log: &BatchBodyLog,
    body: impl FnOnce(&mut Gpu) -> Result<(), String>,
) -> Result<(), String> {
    let BatchBodyLog {
        what, tag, dump, ..
    } = *log;
    if gpu.replay.should_route_pm4() {
        // The caller uploads every dynamic input with synchronous H2D copies and
        // materializes the proposal before this call, so a host stream sync here
        // adds one GPU pipeline bubble per window and no dependency.
        let first_observed = gpu.replay.replay_observation().count == 0;
        unsafe { gpu.replay.replay_pm4(position) }
            .map_err(|reason| format!("{what} PM4 replay B={batch}: {reason}"))?;
        if first_observed {
            eprintln!(
                "[{tag}-pm4] observed replay B={batch} position={position} identity={:?}",
                gpu.replay.prepared_route_identity()
            );
        }
        return Ok(());
    }
    if gpu.replay.should_route_aql() {
        let first_observed = gpu.replay.replay_observation().count == 0;
        unsafe { gpu.replay.replay_linear_aql(position) }
            .map_err(|reason| format!("{what} AQL replay B={batch}: {reason}"))?;
        if first_observed {
            eprintln!(
                "[{tag}-aql] observed replay B={batch} position={position} identity={:?}",
                gpu.replay.prepared_route_identity()
            );
        }
        return Ok(());
    }

    if matches!(gpu.replay.state(), ReplayState::Fallback | ReplayState::Hip) {
        return body(gpu);
    }

    gpu.replay
        .begin_capture()
        .map_err(|reason| format!("{what} PM4 begin capture B={batch}: {reason}"))?;
    if let Err(error) = body(gpu) {
        gpu.replay
            .poison(format!("{what} PM4 capture body B={batch}: {error}"));
        return Err(error);
    }
    gpu.hip
        .device_synchronize()
        .map_err(|e| format!("{what} PM4 capture sync B={batch}: {e:?}"))?;
    let capture = gpu
        .replay
        .finish_capture()
        .map_err(|reason| format!("{what} PM4 finish capture B={batch}: {reason}"))?;
    let launches = gpu.replay.recorded_launches().len();
    if log.inventory {
        let mut inventory = BTreeMap::<String, usize>::new();
        for launch in gpu.replay.recorded_launches() {
            *inventory.entry(launch.kernel.clone()).or_default() += 1;
        }
        for (kernel, count) in inventory {
            eprintln!("{dump}_INVENTORY B={batch} kernel={kernel} count={count}");
        }
    }
    if log.sequence {
        for (index, launch) in gpu.replay.recorded_launches().iter().enumerate() {
            eprintln!(
                "{dump}_SEQUENCE B={batch} index={index} kernel={}",
                launch.kernel
            );
        }
    }
    let contracts = match gpu.replay.probe_aql_contracts(gpu.device_id as usize) {
        Ok(contracts) => contracts,
        Err(reason) => {
            gpu.replay
                .poison(format!("{what} PM4 AQL contracts B={batch}: {reason}"));
            eprintln!("[{tag}-pm4] rejected B={batch}: contract probe: {reason}");
            return Ok(());
        }
    };
    let (prepared, name) = match transport {
        BatchTransport::Aql => (
            gpu.replay
                .prepare_linear_aql_prefix(gpu.device_id as usize, launches)
                .map(|_| ()),
            "aql",
        ),
        BatchTransport::Pm4 => (
            gpu.replay
                .prepare_pm4_prefix(gpu.device_id as usize, launches)
                .map(|_| ()),
            "pm4",
        ),
    };
    match prepared {
        Ok(()) => eprintln!(
            "[{tag}-{name}] ready B={batch} capture={capture:?} contracts={}/{} identity={:?}",
            contracts.len(),
            capture.unique_kernel_count,
            gpu.replay.prepared_route_identity()
        ),
        Err(reason) => {
            gpu.replay
                .poison(format!("{what} retained prepare B={batch}: {reason}"));
            eprintln!("[{tag}-{name}] rejected B={batch}: prepare: {reason}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_growth_invalidates_each_owner_before_a_later_layer_fails() {
        fn grow(tapes: &mut BatchBodies, parked: bool, may_move: bool) -> Result<(), &'static str> {
            if parked {
                BatchBodies::before_cache_growth(Some(tapes), None, may_move);
            } else {
                BatchBodies::before_cache_growth(None, Some(tapes), may_move);
            }
            Err("later layer allocation failed")
        }

        for parked in [true, false] {
            let mut tapes = BatchBodies::default();
            tapes.bodies.insert(2, ReplayController::new_manual_pm4());
            tapes.bodies.insert(3, ReplayController::new_manual_aql());
            assert!(grow(&mut tapes, parked, false).is_err());
            assert_eq!(tapes.bodies.len(), 2, "VMM growth, parked={parked}");
            assert!(grow(&mut tapes, parked, true).is_err());
            assert!(tapes.bodies.is_empty(), "dense growth, parked={parked}");
        }
    }
}
