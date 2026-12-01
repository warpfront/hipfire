// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Secondary retained-PM4 bodies keyed by `(rows, identity)` (HIPF-297).
//!
//! A model's ordinary-AR tape lives in `Gpu::replay`. A speculative verify body
//! has a different launch sequence per row count, and bakes the one moving
//! pointer it was recorded at (the Qwen4 GDN capture-ring half, `identity`).
//! Each `(rows, identity)` therefore owns its own [`ReplayController`], which
//! the model's retained-body boundary swaps into `gpu.replay` for exactly one
//! admitted forward ([`RetainedKeys::admit`] / [`RetainedKeys::release`]), so
//! the AR controller never sees a verify body.
//!
//! Lifecycle per key: the first admitted forward records and is kept as a
//! calibration sample; the next admitted forward at least `cal_gap` positions
//! later records again, is differenced against it
//! ([`ReplayController::synthesize_position_bindings`]) and is prepared with
//! [`ReplayController::prepare_pm4_prefix_calibrated`]; later forwards replay.
//! At swap-in, a scratch growth drops all prior recordings. A layout change
//! also drops the old keys, whose slot identities no longer describe the ring.
//! A recording that spans either change is discarded. Any synthesized
//! position binding fails the key (HIPF-297 M4).
//! A prepared key that falls back stops every key. A prepare failure stops
//! only its key.

use crate::replay::{RecordedKernargSnapshot, ReplayController, ReplayState};
use crate::Gpu;

/// What an admitted forward of a key does next.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KeyWindow {
    /// No live key admits this shape: the forward runs eager.
    None,
    /// The forward records (calibration or the preparing recording); it runs
    /// on the recording route and pays the record (and maybe prepare) cost.
    Record,
    /// The forward replays a prepared tape.
    Replay,
}

/// Counters of one key, for cost reports and route proofs.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyStats {
    pub records: u32,
    pub rearms: u32,
    /// Host ms of the last close that prepared the key (sync + comparator +
    /// prepare).
    pub prepare_ms: f64,
    pub synthesized_bindings: usize,
    /// Positions the prepared tape was calibrated at.
    pub calibrated_at: Option<(usize, usize)>,
}

struct RetainedKey {
    rows: usize,
    identity: usize,
    controller: ReplayController,
    calibration: Option<(RecordedKernargSnapshot, usize)>,
    prepared: bool,
    poisoned: bool,
    stats: KeyStats,
}

impl RetainedKey {
    fn rearm(&mut self) {
        self.controller.rearm_after_layout_growth();
        self.calibration = None;
        self.prepared = false;
        self.stats.calibrated_at = None;
        self.stats.rearms += 1;
    }

    fn window(&self, position: usize, cal_gap: usize) -> KeyWindow {
        if self.poisoned {
            return KeyWindow::None;
        }
        if self.prepared {
            return KeyWindow::Replay;
        }
        match &self.calibration {
            Some((_, first)) if position < first.saturating_add(cal_gap) => KeyWindow::None,
            _ => KeyWindow::Record,
        }
    }
}

/// Model-owned storage identity, stable for one forward.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RetainedStorageLayout {
    pub state_id: u64,
    pub ring_rows: usize,
    pub output_generation: u64,
    pub output_base: usize,
}

pub struct RetainedKeys {
    rows: Vec<usize>,
    routes_recordable: bool,
    cal_gap: usize,
    /// At most two keys per row count: the compact ring gives each row count
    /// two GDN halves; a third identity is refused.
    keys_per_rows: usize,
    /// Scratch and model storage generations at the last admission.
    generations: Option<(u64, RetainedStorageLayout)>,
    poisoned: bool,
    keys: Vec<RetainedKey>,
    active: Option<usize>,
}

// SAFETY: the controllers hold HSA queue and kernarg pointers, like the
// `Gpu::replay` they swap with; they are used only by the thread that drives
// that `Gpu` and move with the model like the `Gpu` does.
unsafe impl Send for RetainedKeys {}

impl RetainedKeys {
    /// Keys for the verify row counts `rows`. `routes_recordable` admits the
    /// bitwise-identical eager verify routes into the tapes
    /// ([`ReplayController::set_verify_routes_recordable`]).
    pub fn new(rows: Vec<usize>, routes_recordable: bool, cal_gap: usize) -> Self {
        Self {
            keys_per_rows: 2,
            rows,
            routes_recordable,
            cal_gap: cal_gap.max(1),
            generations: None,
            poisoned: false,
            keys: Vec::new(),
            active: None,
        }
    }

    fn find(&self, rows: usize, identity: usize) -> Option<usize> {
        self.keys
            .iter()
            .position(|key| key.rows == rows && key.identity == identity)
    }

    fn admits_shape(&self, gpu: &Gpu, rows: usize) -> bool {
        // PM4 retained verify is validated on exact gfx1151 only (HIPF-297).
        !self.poisoned && gpu.arch_caps.is_gfx1151() && self.rows.contains(&rows)
    }

    fn has_room(&self, rows: usize) -> bool {
        self.keys.iter().filter(|key| key.rows == rows).count() < self.keys_per_rows
    }

    fn observe_parked_generations(&mut self, scratch: u64, layout: RetainedStorageLayout) {
        debug_assert!(self.active.is_none());
        if let Some((old_scratch, old_layout)) = self.generations.replace((scratch, layout)) {
            if old_layout != layout {
                self.keys.clear();
            } else if old_scratch != scratch {
                for key in &mut self.keys {
                    if !key.poisoned && (key.prepared || key.calibration.is_some()) {
                        key.rearm();
                    }
                }
            }
        }
    }

    /// The next forward of this shape, without side effects. A key not yet
    /// created reports `Record` while there is room for it.
    pub fn window(
        &self,
        gpu: &Gpu,
        rows: usize,
        identity: usize,
        position: usize,
        layout: RetainedStorageLayout,
    ) -> KeyWindow {
        if !self.admits_shape(gpu, rows) {
            return KeyWindow::None;
        }
        if self
            .generations
            .is_some_and(|(_, previous)| previous != layout)
        {
            return KeyWindow::Record;
        }
        match self.find(rows, identity) {
            Some(index) if !self.keys[index].poisoned && !self.replay_allowed() => {
                KeyWindow::Record
            }
            Some(index) => self.keys[index].window(position, self.cal_gap),
            None if self.has_room(rows) => KeyWindow::Record,
            None => KeyWindow::None,
        }
    }

    /// Swap the key of this shape into `gpu.replay` when its next forward
    /// records or replays; `false` (and nothing swapped) otherwise.
    pub fn admit(
        &mut self,
        gpu: &mut Gpu,
        rows: usize,
        identity: usize,
        position: usize,
        layout: RetainedStorageLayout,
    ) -> bool {
        debug_assert!(self.active.is_none(), "a retained key is already active");
        if !self.admits_shape(gpu, rows) {
            return false;
        }
        self.observe_parked_generations(crate::scratch::scratch_growth_epoch(), layout);
        let index = match self.find(rows, identity) {
            Some(index) => index,
            None if self.has_room(rows) => {
                let mut controller = ReplayController::new_auto_pm4();
                controller.set_verify_routes_recordable(self.routes_recordable);
                self.keys.push(RetainedKey {
                    rows,
                    identity,
                    controller,
                    calibration: None,
                    prepared: false,
                    poisoned: false,
                    stats: KeyStats::default(),
                });
                eprintln!(
                    "[retained-keys] key rows={rows} identity={identity:#x} keys={}",
                    self.keys.len()
                );
                self.keys.len() - 1
            }
            None => return false,
        };
        let key = &mut self.keys[index];
        if key.window(position, self.cal_gap) == KeyWindow::None {
            return false;
        }
        std::mem::swap(&mut gpu.replay, &mut key.controller);
        self.active = Some(index);
        true
    }

    /// Whether a key's controller is `gpu.replay` now.
    pub fn active(&self) -> bool {
        self.active.is_some()
    }

    /// Model storage is fixed during the forward; scratch may grow during staging.
    pub fn replay_allowed(&self) -> bool {
        self.generations
            .is_some_and(|(scratch, _)| scratch == crate::scratch::scratch_growth_epoch())
    }

    /// Swap the AR controller back after an admitted forward.
    pub fn release(&mut self, gpu: &mut Gpu) {
        let Some(index) = self.active.take() else {
            return;
        };
        let key = &mut self.keys[index];
        std::mem::swap(&mut gpu.replay, &mut key.controller);
        // A prepared key's fallback poisons every key, before anything else
        // can rearm it.
        if key.controller.state() == ReplayState::Fallback && !key.poisoned {
            let reason = key
                .controller
                .fallback_reason()
                .unwrap_or("retained key fell back")
                .to_owned();
            if key.prepared {
                self.poison_all(&reason);
            } else {
                key.poisoned = true;
            }
        }
        if !self.replay_allowed() {
            // Growth inside the forward reached only the verify controller.
            if gpu.replay.prepared_pm4_route_active() {
                gpu.replay.arm_binding_refresh_for_scratch_growth();
            } else if matches!(
                gpu.replay.state(),
                ReplayState::Captured | ReplayState::ShadowValidated
            ) {
                gpu.replay.rearm_after_layout_growth();
            }
        }
    }

    /// Stop every key; later forwards run eager.
    pub fn poison_all(&mut self, reason: &str) {
        self.poisoned = true;
        eprintln!("[retained-keys] poison all keys: {reason}");
        for key in &mut self.keys {
            key.controller.poison(reason.to_owned());
            key.poisoned = true;
        }
    }

    /// Keys that still need a recording before they replay, for a pre-warm
    /// driver: `(rows, identity)`.
    pub fn pending(&self) -> Vec<(usize, usize)> {
        self.keys
            .iter()
            .filter(|key| !key.prepared && !key.poisoned)
            .map(|key| (key.rows, key.identity))
            .collect()
    }

    /// `(rows, identity, stats)` of every key.
    pub fn stats(&self) -> Vec<(usize, usize, KeyStats)> {
        self.keys
            .iter()
            .map(|key| (key.rows, key.identity, key.stats))
            .collect()
    }

    /// Close the recording window of the active key's forward at `position`.
    /// The first recording is kept for the comparator and the key rearms; the
    /// next one is differenced against it and prepared.
    pub fn finish_capture(&mut self, gpu: &mut Gpu, position: usize) {
        let Some(index) = self.active else {
            return;
        };
        let started = std::time::Instant::now();
        let key = &mut self.keys[index];
        let (rows, identity) = (key.rows, key.identity);
        let effects = gpu.replay.capture_window_effects();
        let fail = |gpu: &mut Gpu, reason: String| {
            eprintln!("[retained-keys] rows={rows} identity={identity:#x} fallback: {reason}");
            gpu.replay.poison(reason);
        };
        if let Err(error) = gpu.hip.device_synchronize() {
            return fail(gpu, format!("capture sync failed: {error:?}"));
        }
        let summary = match gpu.replay.finish_capture() {
            Ok(summary) => summary,
            Err(reason) => return fail(gpu, reason.to_owned()),
        };
        if !self
            .generations
            .is_some_and(|(scratch, _)| scratch == crate::scratch::scratch_growth_epoch())
        {
            // A tape that spans a growth can contain old pointers.
            eprintln!(
                "[retained-keys] rows={rows} identity={identity:#x} recording at {position} \
                 discarded: storage changed inside it"
            );
            key.calibration = None;
            gpu.replay.rearm_after_layout_growth();
            return;
        }
        key.stats.records += 1;
        eprintln!(
            "[retained-keys] recorded rows={rows} identity={identity:#x} position={position} \
             computed={} recorded={} body={} unique_kernels={} sequence_hash={:016x} htod={} \
             dtod={} dtoh={} memset={}",
            effects.launches,
            summary.launch_count,
            gpu.replay.retained_body_launches(),
            summary.unique_kernel_count,
            summary.sequence_hash,
            effects.htod,
            effects.dtod,
            effects.dtoh,
            effects.memset
        );
        let Some((earlier, earlier_position)) = key.calibration.take() else {
            key.calibration = Some((gpu.replay.snapshot_recorded_kernargs(), position));
            gpu.replay.rearm_after_layout_growth();
            return;
        };
        let compared =
            gpu.replay
                .synthesize_position_bindings(&earlier, earlier_position, position);
        if let Ok(count) = compared {
            key.stats.synthesized_bindings = count;
        }
        eprintln!(
            "[retained-keys] rows={rows} identity={identity:#x} position comparator \
             {earlier_position}->{position}: {compared:?}"
        );
        if compared != Ok(0) {
            return fail(
                gpu,
                format!("position comparator {earlier_position}->{position}: {compared:?}"),
            );
        }
        let launches = gpu.replay.retained_body_launches();
        match gpu
            .replay
            .prepare_pm4_prefix_calibrated(gpu.device_id as usize, launches)
        {
            Ok(_) => {
                key.prepared = true;
                key.stats.prepare_ms = started.elapsed().as_secs_f64() * 1e3;
                key.stats.calibrated_at = Some((earlier_position, position));
                eprintln!(
                    "[retained-keys] prepared rows={rows} identity={identity:#x} \
                     dispatches={launches} close_ms={:.1}",
                    key.stats.prepare_ms
                );
            }
            Err(reason) => fail(gpu, format!("prepare failed: {reason}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(prepared: bool, calibration_at: Option<usize>) -> RetainedKey {
        RetainedKey {
            rows: 3,
            identity: 1,
            controller: ReplayController::new_auto_pm4(),
            calibration: calibration_at.map(|at| (RecordedKernargSnapshot::default(), at)),
            prepared,
            poisoned: false,
            stats: KeyStats::default(),
        }
    }

    /// The S9 query: a key records until prepared, waits out the calibration
    /// gap between its two recordings, and replays once prepared.
    #[test]
    fn key_window_follows_the_calibration_lifecycle() {
        assert_eq!(key(false, None).window(10, 100), KeyWindow::Record);
        assert_eq!(key(false, Some(10)).window(50, 100), KeyWindow::None);
        assert_eq!(key(false, Some(10)).window(110, 100), KeyWindow::Record);
        assert_eq!(key(true, None).window(0, 100), KeyWindow::Replay);
        let mut poisoned = key(true, None);
        poisoned.poisoned = true;
        assert_eq!(poisoned.window(0, 100), KeyWindow::None);
    }

    #[test]
    fn parked_key_records_after_scratch_growth() {
        let mut keys = RetainedKeys::new(vec![3], true, 100);
        let before = crate::scratch::scratch_growth_epoch();
        let layout = RetainedStorageLayout {
            state_id: 1,
            ring_rows: 8,
            output_generation: 1,
            output_base: 0x1000,
        };
        keys.observe_parked_generations(before, layout);
        keys.keys.push(key(true, None));
        keys.keys.push(key(false, Some(10)));
        assert_eq!(keys.keys[0].window(11, 100), KeyWindow::Replay);
        assert_eq!(keys.keys[1].window(11, 100), KeyWindow::None);

        crate::scratch::note_scratch_growth();
        keys.observe_parked_generations(crate::scratch::scratch_growth_epoch(), layout);
        for key in &keys.keys {
            assert_eq!(key.window(11, 100), KeyWindow::Record);
            assert_eq!(key.stats.rearms, 1);
        }

        for changed in [
            RetainedStorageLayout {
                ring_rows: 16,
                ..layout
            },
            RetainedStorageLayout {
                output_generation: 2,
                ..layout
            },
        ] {
            let scratch = crate::scratch::scratch_growth_epoch();
            keys.observe_parked_generations(scratch, layout);
            keys.keys.push(key(true, None));
            keys.observe_parked_generations(scratch, changed);
            assert!(keys.keys.is_empty());
        }
    }

    #[test]
    fn equal_capacity_replacement_admits_the_new_rings_slots() {
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        let layout = RetainedStorageLayout {
            state_id: 1,
            ring_rows: 8,
            output_generation: 1,
            output_base: 0x1000,
        };
        keys.observe_parked_generations(0, layout);
        for identity in [1, 2] {
            keys.keys.push(RetainedKey {
                identity,
                ..key(true, None)
            });
        }
        assert!(!keys.has_room(3));
        keys.observe_parked_generations(
            0,
            RetainedStorageLayout {
                state_id: 2,
                ..layout
            },
        );
        assert!(keys.has_room(3));
        assert!(keys.find(3, 1).is_none());
        assert!(keys.find(3, 2).is_none());
    }
}
