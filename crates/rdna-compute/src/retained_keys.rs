// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Secondary retained-PM4 bodies keyed by `(rows, identity, capture)` (HIPF-297).
//!
//! A model's ordinary-AR tape lives in `Gpu::replay`. A speculative verify body
//! has a different launch sequence per row count, and bakes the one moving
//! pointer it was recorded at (the Qwen4 GDN capture-ring half, `identity`) and
//! the capture it writes (the MTP wide hidden, or the DFlash2 layer capture and
//! the buffer it writes: [`CaptureKind`]).
//! Each `(rows, identity, capture)` therefore owns its own [`ReplayController`], which
//! the model's retained-body boundary swaps into `gpu.replay` for exactly one
//! admitted forward ([`RetainedKeys::admit`] / [`RetainedKeys::release`]), so
//! the AR controller never sees a verify body.
//!
//! Lifecycle per key: the first admitted forward records and is kept as a
//! calibration sample; the next admitted forward at least `cal_gap` positions
//! later records again, is differenced against it
//! ([`ReplayController::synthesize_position_bindings`]) and is prepared with
//! [`ReplayController::prepare_pm4_prefix_calibrated`]; later forwards replay.
//! A scratch growth (any [`crate::scratch::scratch_growth_epoch`] change)
//! keeps a prepared key only if no allocation its tape names was touched: at
//! prepare the key resolves every pointer-like kernarg word of every recorded
//! launch (typed and untyped) to its allocation; after a growth the key
//! records again if one of those allocations overlaps a scratch range freed
//! since prepare ([`crate::scratch::freed_scratch_since`]) or no longer
//! resolves to the same base and size. The binding refresh is not used: it
//! skips untyped launches. A replay is refused while a growth since admit is
//! unchecked ([`RetainedKeys::replay_allowed`]). A recording that spans a
//! growth is discarded, and a calibration pair that straddles a growth
//! restarts when the comparator rejects it. The discard only keeps the key
//! alive; safety does not depend on it, because the comparator compares every
//! kernarg byte and a moved pointer fails it. A growth inside an admitted
//! forward is also applied to the parked AR controller. A comparator that
//! synthesizes any position binding fails the key: the proof (HIPF-297 M4)
//! covers tapes with zero position-derived kernargs only. A prepared key that
//! later falls back (replay failure, a route identity change) poisons every
//! key. A prepare failure poisons only its key.
//!
//! The owner of the speculative lifecycle reads [`RetainedKeys::window`] before
//! a window to keep record windows out of its cost model, and
//! [`RetainedKeys::pending`] to drive a pre-warm.

use crate::replay::{RecordedKernargSnapshot, ReplayController, ReplayState};
use crate::Gpu;

/// What a verify forward captures besides its logits, as part of a key's
/// identity. The tape bakes the capture launches and the capture buffer
/// addresses, so a key recorded for one variant must never admit another: a
/// replay would skip (or misplace) the other variant's capture writes. A
/// forward without a capture is not admitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CaptureKind {
    /// The MTP wide hidden, copied into the speculative hidden rows.
    WideHidden,
    /// The DFlash2 layer capture: `layers` (zero-based trunk layers) of each
    /// row into the capture rows at `base` (the buffer address the tape
    /// bakes, the running tile's row offset included).
    Layers {
        mixed_read: bool,
        layers: Vec<usize>,
        base: usize,
    },
}

impl CaptureKind {
    /// Whether `self` is a layer capture of the same drafter configuration as
    /// `current` whose buffer has moved: the tape of `self` names freed memory.
    fn superseded_by(&self, current: &CaptureKind) -> bool {
        match (self, current) {
            (
                CaptureKind::Layers {
                    mixed_read,
                    layers,
                    base,
                },
                CaptureKind::Layers {
                    mixed_read: current_mixed,
                    layers: current_layers,
                    base: current_base,
                },
            ) => mixed_read == current_mixed && layers == current_layers && base != current_base,
            _ => false,
        }
    }
}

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
    /// Scratch growths the prepared tape was proven clear of.
    pub growths_survived: u32,
    /// Host ms of the last close that prepared the key (sync + comparator +
    /// prepare).
    pub prepare_ms: f64,
    pub synthesized_bindings: usize,
    /// Positions the prepared tape was calibrated at.
    pub calibrated_at: Option<(usize, usize)>,
    /// Forwards that replayed the prepared tape.
    pub replays: u32,
    /// HIP kernel launches those replays made (the tape's body is a PM4
    /// submission, so a clean replay adds none).
    pub replay_hip_launches: u64,
}

struct RetainedKey {
    rows: usize,
    identity: usize,
    capture: CaptureKind,
    controller: ReplayController,
    /// The first recording, its position and the scratch-growth epoch it was
    /// taken at, until the second recording lands.
    calibration: Option<(RecordedKernargSnapshot, usize, u64)>,
    prepared: bool,
    poisoned: bool,
    /// Scratch-growth epoch at prepare, and the allocations `(base, size)` the
    /// prepared tape's kernargs point into.
    prepared_epoch: u64,
    allocations: Vec<(u64, u64)>,
    stats: KeyStats,
}

impl RetainedKey {
    fn rearm(&mut self) {
        self.controller.rearm_after_layout_growth();
        self.calibration = None;
        self.prepared = false;
        self.allocations.clear();
        self.stats.rearms += 1;
    }

    /// After a scratch growth: record again unless the prepared tape is proven
    /// clear of every range freed since prepare.
    fn check_growth(&mut self, gpu: &Gpu, epoch: u64) {
        if !self.prepared || self.poisoned || epoch == self.prepared_epoch {
            return;
        }
        match tape_hazard(gpu, &self.allocations, self.prepared_epoch) {
            None => {
                self.prepared_epoch = epoch;
                self.stats.growths_survived += 1;
                eprintln!(
                    "[retained-keys] rows={} identity={:#x} kept across growth (epoch {epoch}, \
                     {} allocations clear)",
                    self.rows,
                    self.identity,
                    self.allocations.len()
                );
            }
            Some(reason) => {
                eprintln!(
                    "[retained-keys] rows={} identity={:#x} rearmed after growth: {reason}",
                    self.rows, self.identity
                );
                self.rearm();
            }
        }
    }

    fn window(&self, position: usize, cal_gap: usize) -> KeyWindow {
        if self.poisoned {
            return KeyWindow::None;
        }
        if self.prepared {
            return KeyWindow::Replay;
        }
        match &self.calibration {
            Some((_, first, _)) if position < first + cal_gap => KeyWindow::None,
            _ => KeyWindow::Record,
        }
    }
}

pub struct RetainedKeys {
    rows: Vec<usize>,
    routes_recordable: bool,
    cal_gap: usize,
    /// Keys per row count and capture variant: two (the two GDN ring halves)
    /// for each GDN state that runs verify windows ([`Self::set_states`]); a
    /// further identity is refused.
    keys_per_rows: usize,
    /// Last scratch-growth epoch the parked keys were brought up to date with.
    epoch: u64,
    /// Epoch when the active key was admitted.
    admit_epoch: u64,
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
            epoch: crate::scratch::scratch_growth_epoch(),
            admit_epoch: 0,
            keys: Vec::new(),
            active: None,
        }
    }

    /// Make room for the keys of `states` GDN states (the singleton plus each
    /// staged lane, HIPF-1080): every state verifies on its own ring, and its
    /// two halves are two identities.
    pub fn set_states(&mut self, states: usize) {
        self.keys_per_rows = 2 * states.max(1);
    }

    fn find(&self, rows: usize, identity: usize, capture: &CaptureKind) -> Option<usize> {
        self.keys
            .iter()
            .position(|key| key.rows == rows && key.identity == identity && key.capture == *capture)
    }

    fn admits_shape(&self, gpu: &Gpu, rows: usize) -> bool {
        verify_arch_admitted(gpu.arch_caps.is_gfx1151(), gpu.arch_caps.is_gfx1201())
            && self.rows.contains(&rows)
    }

    /// Whether this GPU admits keys for every verify row count in `rows`:
    /// the knob armed them all on an admitted arch.
    pub fn covers_rows(&self, gpu: &Gpu, rows: std::ops::RangeInclusive<usize>) -> bool {
        verify_arch_admitted(gpu.arch_caps.is_gfx1151(), gpu.arch_caps.is_gfx1201())
            && rows_covered(&self.rows, rows)
    }

    /// Room for another identity of this `(rows, capture)`: the halves of one
    /// capture variant never crowd out another variant's keys.
    fn has_room(&self, rows: usize, capture: &CaptureKind) -> bool {
        self.keys
            .iter()
            .filter(|key| key.rows == rows && key.capture == *capture)
            .count()
            < self.keys_per_rows
    }

    /// The next forward of this shape, without side effects. A key not yet
    /// created reports `Record` while there is room for it.
    pub fn window(
        &self,
        gpu: &Gpu,
        rows: usize,
        identity: usize,
        capture: &CaptureKind,
        position: usize,
    ) -> KeyWindow {
        if !self.admits_shape(gpu, rows) {
            return KeyWindow::None;
        }
        self.lookup_window(rows, identity, capture, position)
    }

    /// [`Self::window`] past the arch and row-count admission.
    fn lookup_window(
        &self,
        rows: usize,
        identity: usize,
        capture: &CaptureKind,
        position: usize,
    ) -> KeyWindow {
        match self.find(rows, identity, capture) {
            Some(index) => self.keys[index].window(position, self.cal_gap),
            None if self.has_room(rows, capture) => KeyWindow::Record,
            None => KeyWindow::None,
        }
    }

    /// Drop the keys whose layer-capture buffer `capture` has moved off.
    fn drop_superseded(&mut self, capture: &CaptureKind) -> usize {
        let before = self.keys.len();
        self.keys.retain(|key| !key.capture.superseded_by(capture));
        before - self.keys.len()
    }

    /// Swap the key of this shape into `gpu.replay` when its next forward
    /// records or replays; `false` (and nothing swapped) otherwise.
    pub fn admit(
        &mut self,
        gpu: &mut Gpu,
        rows: usize,
        identity: usize,
        capture: &CaptureKind,
        position: usize,
    ) -> bool {
        debug_assert!(self.active.is_none(), "a retained key is already active");
        if !self.admits_shape(gpu, rows) {
            return false;
        }
        // A scratch growth while the keys were parked: check every prepared
        // tape against the ranges it freed (module doc).
        let epoch = crate::scratch::scratch_growth_epoch();
        if epoch != self.epoch {
            self.epoch = epoch;
            for key in &mut self.keys {
                key.check_growth(gpu, epoch);
            }
        }
        self.admit_epoch = epoch;
        // A layer-capture buffer the capture has since moved off is freed: its
        // keys bake a dead pointer and can never match again.
        let dropped = self.drop_superseded(capture);
        if dropped != 0 {
            eprintln!("[retained-keys] dropped {dropped} keys of a moved layer-capture buffer");
        }
        let index = match self.find(rows, identity, capture) {
            Some(index) => index,
            None if self.has_room(rows, capture) => {
                let mut controller = ReplayController::new_auto_pm4();
                controller.set_verify_routes_recordable(self.routes_recordable);
                self.keys.push(RetainedKey {
                    rows,
                    identity,
                    capture: capture.clone(),
                    controller,
                    calibration: None,
                    prepared: false,
                    poisoned: false,
                    prepared_epoch: 0,
                    allocations: Vec::new(),
                    stats: KeyStats::default(),
                });
                eprintln!(
                    "[retained-keys] key rows={rows} identity={identity:#x} capture={capture:?} \
                     keys={}",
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

    /// Whether the active key may replay now: no scratch growth since admit
    /// (the growth is checked at release; this forward runs eager).
    pub fn replay_allowed(&self) -> bool {
        crate::scratch::scratch_growth_epoch() == self.admit_epoch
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
        // A scratch growth inside the admitted forward reached only the key's
        // controller: apply it to the parked AR controller too.
        let epoch = crate::scratch::scratch_growth_epoch();
        if epoch != self.admit_epoch {
            if gpu.replay.prepared_pm4_route_active() {
                gpu.replay.arm_binding_refresh_for_scratch_growth();
            } else if matches!(
                gpu.replay.state(),
                ReplayState::Captured | ReplayState::ShadowValidated
            ) {
                gpu.replay.rearm_after_layout_growth();
            }
            self.keys[index].check_growth(gpu, epoch);
        }
    }

    /// Stop every key; later forwards run eager.
    pub fn poison_all(&mut self, reason: &str) {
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

    /// Count one replayed forward of the active key and the HIP kernel
    /// launches it made.
    pub fn note_replay(&mut self, hip_launches: u64) {
        if let Some(index) = self.active {
            let stats = &mut self.keys[index].stats;
            stats.replays += 1;
            stats.replay_hip_launches += hip_launches;
        }
    }

    /// Close the recording window of the active key's forward at `position`.
    /// The first recording is kept for the comparator and the key rearms; the
    /// next one is differenced against it and prepared.
    pub fn finish_capture(&mut self, gpu: &mut Gpu, position: usize) {
        let Some(index) = self.active else {
            return;
        };
        let started = std::time::Instant::now();
        let admit_epoch = self.admit_epoch;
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
        let now = crate::scratch::scratch_growth_epoch();
        if !keeps_recording(admit_epoch, now) {
            // The recorder does not rearm on a growth inside the window: the
            // tape mixes pre- and post-growth pointers. Drop it; keep the
            // earlier sample.
            eprintln!(
                "[retained-keys] rows={rows} identity={identity:#x} recording at {position} \
                 discarded: scratch grew inside it"
            );
            gpu.replay.rearm_after_layout_growth();
            return;
        }
        key.stats.records += 1;
        eprintln!(
            "[retained-keys] recorded rows={rows} identity={identity:#x} position={position} \
             computed={} recorded={} body={} unique_kernels={} sequence_hash={:016x} htod={} \
             dtod={} dtoh={} memset={} untyped={}",
            effects.launches,
            summary.launch_count,
            gpu.replay.retained_body_launches(),
            summary.unique_kernel_count,
            summary.sequence_hash,
            effects.htod,
            effects.dtod,
            effects.dtoh,
            effects.memset,
            gpu.replay.untyped_body_launches()
        );
        let Some((earlier, earlier_position, earlier_epoch)) = key.calibration.take() else {
            key.calibration = Some((gpu.replay.snapshot_recorded_kernargs(), position, now));
            gpu.replay.rearm_after_layout_growth();
            return;
        };
        let compared =
            gpu.replay
                .synthesize_position_bindings(&earlier, earlier_position, position);
        if let Ok(count) = compared {
            key.stats.synthesized_bindings = count;
            if count > 0 {
                // Name the kernels whose scalars track the position: the
                // comparator fails the key on any of them.
                let launches = gpu.replay.recorded_launches();
                let mut by_kernel = std::collections::BTreeMap::<&str, usize>::new();
                for (index, _) in gpu.replay.synthesized_position_bindings() {
                    if let Some(launch) = launches.get(*index) {
                        *by_kernel.entry(launch.kernel.as_str()).or_default() += 1;
                    }
                }
                eprintln!(
                    "[retained-keys] rows={rows} identity={identity:#x} position-derived \
                     kernargs by kernel: {by_kernel:?}"
                );
            }
        }
        eprintln!(
            "[retained-keys] rows={rows} identity={identity:#x} position comparator \
             {earlier_position}->{position}: {compared:?}"
        );
        match comparator_action(&compared, earlier_epoch, now) {
            ComparatorAction::Prepare => {}
            ComparatorAction::Recalibrate => {
                key.calibration = Some((gpu.replay.snapshot_recorded_kernargs(), position, now));
                gpu.replay.rearm_after_layout_growth();
                return;
            }
            ComparatorAction::Fail => {
                return fail(
                    gpu,
                    format!("position comparator {earlier_position}->{position}: {compared:?}"),
                )
            }
        }
        let launches = gpu.replay.retained_body_launches();
        match gpu
            .replay
            .prepare_pm4_prefix_calibrated(gpu.device_id as usize, launches)
        {
            Ok(_) => {
                key.prepared = true;
                key.prepared_epoch = now;
                key.allocations = tape_allocations(gpu, launches);
                key.stats.prepare_ms = started.elapsed().as_secs_f64() * 1e3;
                key.stats.calibrated_at = Some((earlier_position, position));
                eprintln!(
                    "[retained-keys] prepared rows={rows} identity={identity:#x} \
                     dispatches={launches} allocations={} close_ms={:.1}",
                    key.allocations.len(),
                    key.stats.prepare_ms
                );
            }
            Err(reason) => fail(gpu, format!("prepare failed: {reason}")),
        }
    }
}

/// Every allocation `(base, size)` a pointer-like 8-byte kernarg word of the
/// first `launches` recorded launches resolves to (typed and untyped).
fn tape_allocations(gpu: &Gpu, launches: usize) -> Vec<(u64, u64)> {
    let mut allocations = std::collections::BTreeSet::new();
    for launch in gpu.replay.recorded_launches().iter().take(launches) {
        for word in launch.kernarg.chunks_exact(8) {
            let value = u64::from_le_bytes(word.try_into().expect("8-byte chunk"));
            if !crate::replay::is_plausible_device_address(value) {
                continue;
            }
            if let Ok((base, size)) = gpu
                .hip
                .mem_get_address_range(value as usize as *mut std::ffi::c_void)
            {
                allocations.insert((base as usize as u64, size as u64));
            }
        }
    }
    allocations.into_iter().collect()
}

/// Why a prepared tape is not proven clear of the growths since `epoch`.
fn tape_hazard(gpu: &Gpu, allocations: &[(u64, u64)], epoch: u64) -> Option<String> {
    growth_hazard(
        allocations,
        crate::scratch::freed_scratch_since(epoch).as_deref(),
        |base| {
            gpu.hip
                .mem_get_address_range(base as usize as *mut std::ffi::c_void)
                .ok()
                .map(|(b, s)| (b as usize as u64, s as u64))
        },
    )
}

/// The keep/rearm decision: `freed` is the logged frees since prepare
/// (`None`: the log no longer reaches back), `live(base)` the allocation the
/// base resolves to now.
fn growth_hazard(
    allocations: &[(u64, u64)],
    freed: Option<&[(u64, u64)]>,
    live: impl Fn(u64) -> Option<(u64, u64)>,
) -> Option<String> {
    let Some(freed) = freed else {
        return Some("the freed-scratch log no longer reaches the prepare epoch".to_owned());
    };
    if let Some(hit) = overlapping(allocations, freed) {
        return Some(format!("the tape names freed scratch {hit:#x?}"));
    }
    // A growth outside the scratch helpers frees without logging: every
    // allocation must still resolve to the base and size it had at prepare.
    allocations.iter().find_map(|&(base, size)| {
        (live(base) != Some((base, size)))
            .then(|| format!("allocation {base:#x}+{size:#x} changed"))
    })
}

/// The first freed range that overlaps a tape allocation.
fn overlapping(allocations: &[(u64, u64)], freed: &[(u64, u64)]) -> Option<(u64, u64)> {
    freed.iter().copied().find(|&(fb, fs)| {
        allocations
            .iter()
            .any(|&(ab, asz)| fb < ab.saturating_add(asz) && ab < fb.saturating_add(fs))
    })
}

/// A recording is usable only if no scratch growth happened inside it.
fn keeps_recording(admit_epoch: u64, now: u64) -> bool {
    admit_epoch == now
}

#[derive(Debug, Eq, PartialEq)]
enum ComparatorAction {
    Prepare,
    /// A growth between the two recordings may have moved a buffer: the
    /// newer recording becomes the first sample.
    Recalibrate,
    Fail,
}

fn comparator_action(
    compared: &Result<usize, String>,
    earlier_epoch: u64,
    now: u64,
) -> ComparatorAction {
    match compared {
        Ok(0) => ComparatorAction::Prepare,
        // A position-derived kernarg the M4 proof does not cover (it may
        // saturate past the QSA budget, not follow position linearly).
        Ok(_) => ComparatorAction::Fail,
        Err(_) if earlier_epoch != now => ComparatorAction::Recalibrate,
        Err(_) => ComparatorAction::Fail,
    }
}

/// PM4 retained verify is admitted on exact gfx1151 (HIPF-297) and exact
/// gfx1201 (the A8 expert verify route is recordable there).
fn verify_arch_admitted(is_gfx1151: bool, is_gfx1201: bool) -> bool {
    is_gfx1151 || is_gfx1201
}

/// Every row count of `rows` is among the `armed` ones.
fn rows_covered(armed: &[usize], rows: std::ops::RangeInclusive<usize>) -> bool {
    rows.into_iter().all(|r| armed.contains(&r))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact gfx1151 and exact gfx1201 admit keys; no other arch does.
    #[test]
    fn verify_keys_admit_exact_gfx1151_and_gfx1201_only() {
        assert!(verify_arch_admitted(true, false));
        assert!(verify_arch_admitted(false, true));
        assert!(!verify_arch_admitted(false, false));
    }

    /// Coverage needs every row count of the range armed.
    #[test]
    fn rows_covered_needs_every_row_count() {
        let armed = [2, 3, 4, 5, 6, 7, 8];
        assert!(rows_covered(&armed, 2..=8));
        assert!(rows_covered(&armed, 2..=4));
        assert!(!rows_covered(&armed, 2..=9));
        assert!(!rows_covered(&[2, 3, 5], 2..=5));
        assert!(!rows_covered(&[], 2..=2));
    }

    fn key(prepared: bool, calibration_at: Option<usize>) -> RetainedKey {
        RetainedKey {
            rows: 3,
            identity: 1,
            capture: CaptureKind::WideHidden,
            controller: ReplayController::new_auto_pm4(),
            calibration: calibration_at.map(|at| (RecordedKernargSnapshot::default(), at, 0)),
            prepared,
            poisoned: false,
            prepared_epoch: 0,
            allocations: Vec::new(),
            stats: KeyStats::default(),
        }
    }

    fn layers(mixed_read: bool, layers: &[usize], base: usize) -> CaptureKind {
        CaptureKind::Layers {
            mixed_read,
            layers: layers.to_vec(),
            base,
        }
    }

    fn push(keys: &mut RetainedKeys, rows: usize, identity: usize, capture: &CaptureKind) {
        keys.keys.push(RetainedKey {
            rows,
            identity,
            capture: capture.clone(),
            ..key(false, None)
        });
    }

    /// An MTP key (wide hidden) never admits a DFlash2 layer-capture window of
    /// the same rows and GDN slot, and the reverse; every part of the layer
    /// capture (mixed read, layer list, buffer base) is identity.
    #[test]
    fn capture_variant_is_part_of_the_key_identity() {
        let mut keys = RetainedKeys::new(vec![2, 3, 4], true, 1);
        let dflash = layers(true, &[19, 23, 27], 0x1000);
        push(&mut keys, 3, 7, &CaptureKind::WideHidden);
        assert_eq!(keys.find(3, 7, &CaptureKind::WideHidden), Some(0));
        assert_eq!(keys.find(3, 7, &dflash), None, "MTP key admitted DFlash");
        push(&mut keys, 3, 7, &dflash);
        assert_eq!(keys.find(3, 7, &CaptureKind::WideHidden), Some(0));
        assert_eq!(keys.find(3, 7, &dflash), Some(1));
        assert_eq!(keys.find(3, 8, &dflash), None);
        assert_eq!(keys.find(4, 7, &dflash), None);
        assert_eq!(keys.find(3, 7, &layers(false, &[19, 23, 27], 0x1000)), None);
        assert_eq!(keys.find(3, 7, &layers(true, &[19, 23], 0x1000)), None);
        assert_eq!(keys.find(3, 7, &layers(true, &[19, 23, 28], 0x1000)), None);
        assert_eq!(keys.find(3, 7, &layers(true, &[19, 23, 27], 0x2000)), None);
        // A DFlash-only table never admits an MTP window.
        let mut only = RetainedKeys::new(vec![3], true, 1);
        push(&mut only, 3, 7, &dflash);
        assert_eq!(only.find(3, 7, &CaptureKind::WideHidden), None);
    }

    /// NEGATIVE: a prepared key recorded under one capture never replays for a
    /// window of the other capture with identical rows and GDN slot (it
    /// records its own key instead), in both directions; a moved layer-capture
    /// base drops the stale prepared key so it can never replay.
    #[test]
    fn prepared_key_never_replays_under_a_foreign_capture() {
        let dflash = layers(true, &[19, 23, 27], 0x1000);
        let mut mtp_first = RetainedKeys::new(vec![3], true, 1);
        push(&mut mtp_first, 3, 7, &CaptureKind::WideHidden);
        mtp_first.keys[0].prepared = true;
        assert_eq!(
            mtp_first.lookup_window(3, 7, &CaptureKind::WideHidden, 0),
            KeyWindow::Replay
        );
        assert_eq!(mtp_first.lookup_window(3, 7, &dflash, 0), KeyWindow::Record);

        let mut dflash_first = RetainedKeys::new(vec![3], true, 1);
        push(&mut dflash_first, 3, 7, &dflash);
        dflash_first.keys[0].prepared = true;
        assert_eq!(
            dflash_first.lookup_window(3, 7, &dflash, 0),
            KeyWindow::Replay
        );
        assert_eq!(
            dflash_first.lookup_window(3, 7, &CaptureKind::WideHidden, 0),
            KeyWindow::Record
        );

        // Moved base: the old prepared key is dropped; MTP's key survives.
        let moved = layers(true, &[19, 23, 27], 0x9000);
        push(&mut dflash_first, 3, 8, &CaptureKind::WideHidden);
        assert_eq!(dflash_first.drop_superseded(&moved), 1);
        assert_eq!(dflash_first.keys.len(), 1);
        assert_eq!(dflash_first.keys[0].capture, CaptureKind::WideHidden);
        assert_eq!(
            dflash_first.lookup_window(3, 7, &dflash, 0),
            KeyWindow::Record
        );
        assert_eq!(dflash_first.drop_superseded(&CaptureKind::WideHidden), 0);
    }

    /// The two GDN halves of one capture variant fill that variant's room
    /// only: MTP keys never crowd out a DFlash2 key, nor the reverse.
    #[test]
    fn key_room_is_per_capture_variant() {
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        let dflash = layers(true, &[19], 0x1000);
        assert!(keys.has_room(3, &CaptureKind::WideHidden));
        push(&mut keys, 3, 1, &CaptureKind::WideHidden);
        push(&mut keys, 3, 2, &CaptureKind::WideHidden);
        assert!(!keys.has_room(3, &CaptureKind::WideHidden));
        assert!(keys.has_room(3, &dflash));
        push(&mut keys, 3, 1, &dflash);
        push(&mut keys, 3, 2, &dflash);
        assert!(!keys.has_room(3, &dflash));
        assert!(keys.has_room(4, &dflash));
    }

    /// HIPF-1080: each staged lane verifies on its own GDN ring, so the
    /// room grows by two halves for each state; the lanes do not crowd out the
    /// singleton's keys.
    #[test]
    fn key_room_holds_both_halves_of_every_state() {
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        keys.set_states(3);
        for identity in 1..=6 {
            assert!(keys.has_room(3, &CaptureKind::WideHidden), "{identity}");
            push(&mut keys, 3, identity, &CaptureKind::WideHidden);
        }
        assert!(!keys.has_room(3, &CaptureKind::WideHidden));
        assert!(keys.has_room(4, &CaptureKind::WideHidden));
    }

    /// A layer-capture buffer that moved (freed and reallocated) supersedes
    /// the keys of the same drafter configuration at the old base only.
    #[test]
    fn a_moved_layer_capture_supersedes_its_own_stale_keys() {
        let old = layers(true, &[19, 23], 0x1000);
        let moved = layers(true, &[19, 23], 0x9000);
        assert!(old.superseded_by(&moved));
        assert!(!old.superseded_by(&old));
        assert!(!old.superseded_by(&layers(false, &[19, 23], 0x9000)));
        assert!(!old.superseded_by(&layers(true, &[19], 0x9000)));
        assert!(!old.superseded_by(&CaptureKind::WideHidden));
        assert!(!CaptureKind::WideHidden.superseded_by(&moved));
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

    /// S2/S3 (HIPF-667): a recording that spans a growth is dropped; a pair
    /// that straddles a growth restarts only when the comparator rejects it;
    /// any synthesized binding fails the key.
    #[test]
    fn close_decisions_fail_closed() {
        assert!(keeps_recording(4, 4));
        assert!(!keeps_recording(4, 5));
        let err = Err("moved allocation".to_owned());
        assert_eq!(comparator_action(&Ok(0), 3, 5), ComparatorAction::Prepare);
        assert_eq!(comparator_action(&Ok(1), 5, 5), ComparatorAction::Fail);
        assert_eq!(comparator_action(&Ok(2), 3, 5), ComparatorAction::Fail);
        assert_eq!(comparator_action(&err, 3, 5), ComparatorAction::Recalibrate);
        assert_eq!(comparator_action(&err, 5, 5), ComparatorAction::Fail);
    }

    /// S1 (HIPF-677): a freed range touching any tape allocation (edges
    /// included) is a hazard; a disjoint one is not.
    #[test]
    fn freed_range_overlap_is_exact() {
        let tape = [(0x1000, 0x100), (0x3000, 0x100)];
        assert_eq!(overlapping(&tape, &[(0x2000, 0x1000)]), None);
        assert_eq!(overlapping(&tape, &[(0x1100, 0x100)]), None);
        assert_eq!(overlapping(&tape, &[(0x10ff, 0x1)]), Some((0x10ff, 0x1)));
        assert_eq!(
            overlapping(&tape, &[(0x2000, 0x1001)]),
            Some((0x2000, 0x1001))
        );
        assert_eq!(overlapping(&tape, &[]), None);
    }

    /// S1 (HIPF-684): the keep/rearm decision after a growth.
    #[test]
    fn growth_hazard_keeps_only_untouched_tapes() {
        let tape = [(0x1000, 0x100), (0x3000, 0x100)];
        let same = |base: u64| tape.iter().copied().find(|&(b, _)| b == base);
        // Untouched: no overlapping free, every allocation unchanged.
        assert_eq!(growth_hazard(&tape, Some(&[(0x2000, 0x100)]), same), None);
        // A logged free inside a tape allocation rearms.
        assert!(growth_hazard(&tape, Some(&[(0x3080, 0x10)]), same).is_some());
        // A free outside the helpers: the base now resolves to another size,
        // or to nothing.
        let grown = |base: u64| Some((base, if base == 0x3000 { 0x200 } else { 0x100 }));
        assert!(growth_hazard(&tape, Some(&[]), grown).is_some());
        assert!(growth_hazard(&tape, Some(&[]), |_| None).is_some());
        // The log no longer reaches the prepare epoch.
        assert!(growth_hazard(&tape, None, same).is_some());
    }
}
