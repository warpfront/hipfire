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
//! A key belongs to one state allocation (`state_id`, `ring_rows`): the engine
//! loop moves the resident state between request records, so each state keeps
//! its own keys and the keys of a state that leaves stay for its return (HIPF-1126).
//! A new ring on a state drops that state's keys; a new output buffer drops
//! every key. A scratch growth while the keys are parked keeps a
//! prepared key only if no allocation its tape names was touched (HIPF-677):
//! at prepare the key resolves every pointer-like kernarg word of every
//! recorded launch (typed and untyped) to its allocation; after a growth the
//! key records again if one of those allocations overlaps a scratch range
//! freed since prepare ([`crate::scratch::freed_scratch_since`]) or no longer
//! resolves to the same base and size. A key between its two calibration
//! recordings drops its first sample on a growth. A replay is refused while a
//! growth since admit is unchecked ([`RetainedKeys::replay_allowed`]). A
//! recording that spans either change is discarded. Any synthesized position
//! binding fails the key (HIPF-297 M4).
//! A prepared key that falls back stops every key. A poisoned shared queue
//! also stops every key. Other prepare failures stop only their key.

use crate::replay::{RecordedKernargSnapshot, ReplayController, ReplayState};
use crate::Gpu;
use redline_dispatch::aql::SerialPm4Queue;

/// The MoE program a verify window runs, as part of its key's identity. The tape bakes the MoE
/// launches, so a body recorded under one recipe must never replay for a window of another (a
/// grouped greedy body for an exact sampled window, and the reverse), whatever the window
/// captures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerifyRecipe {
    /// The grouped MoE over all window rows: approximate against AR, except where the load's
    /// exact plan is the grouped program itself (gfx1151, whose few-row gate/up stage is the
    /// seed-matched split launch and equals the single-row decode row for row). There greedy and
    /// sampled windows share this one recipe and its one key set.
    Grouped,
    /// One indexed decode MoE call per row: the rows of the window are the AR model's.
    DecodeRows,
    /// The row-exact program with its row-independent stages batched: one all-row rotation, one
    /// all-row gate side and one all-row shared tail around the per-row router, routed gate/up and
    /// routed down of the AR singleton. Bit-equal to `DecodeRows`, with a different launch tape.
    BatchedRows,
}

/// What a verify forward captures besides its logits, as part of a key's
/// identity. The tape bakes the capture launches and the capture buffer
/// addresses, so a key recorded for one variant must never admit another: a
/// replay would skip (or misplace) the other variant's capture writes. A
/// forward without a capture is not admitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CaptureKind {
    /// The MTP wide hidden, copied into the speculative hidden rows, under the MoE recipe of
    /// the program the window runs.
    WideHidden { recipe: VerifyRecipe },
    /// The DFlash2 layer capture: `layers` (zero-based trunk layers) of each
    /// row into the capture rows at `base` (the buffer address the tape
    /// bakes, the running tile's row offset included), under the MoE recipe
    /// of the program the window runs.
    Layers {
        mixed_read: bool,
        layers: Vec<usize>,
        base: usize,
        recipe: VerifyRecipe,
    },
}

impl CaptureKind {
    /// Whether `self` is a layer capture of the same drafter configuration as
    /// `current` whose buffer has moved: the tape of `self` names freed memory,
    /// whatever recipe either was recorded under.
    fn superseded_by(&self, current: &CaptureKind) -> bool {
        match (self, current) {
            (
                CaptureKind::Layers {
                    mixed_read,
                    layers,
                    base,
                    ..
                },
                CaptureKind::Layers {
                    mixed_read: current_mixed,
                    layers: current_layers,
                    base: current_base,
                    ..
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
    /// The state allocation the tape names (see [`state_key`]).
    state: StateKey,
    controller: ReplayController,
    calibration: Option<(RecordedKernargSnapshot, usize)>,
    prepared: bool,
    poisoned: bool,
    /// Scratch-growth epoch at prepare (or at the last growth the tape was
    /// proven clear of), and the allocations `(base, size)` the prepared
    /// tape's kernargs point into.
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
        self.stats.calibrated_at = None;
        self.stats.rearms += 1;
    }

    /// After a scratch growth to `epoch`: keep the prepared tape when
    /// `hazard` (its [`tape_hazard`] since prepare) is `None`, else record again.
    fn check_growth(&mut self, epoch: u64, hazard: Option<String>) {
        match hazard {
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
            // A new request can reuse the state at a lower position.
            Some((_, first)) if position >= *first && position - first < cal_gap => KeyWindow::None,
            _ => KeyWindow::Record,
        }
    }

    fn take_prior_sample(&mut self, position: usize) -> Option<(RecordedKernargSnapshot, usize)> {
        self.calibration
            .take()
            .filter(|(_, first)| *first < position)
    }
}

/// Model-owned storage identity, stable for one forward.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RetainedStorageLayout {
    pub state_id: u64,
    pub ring_rows: usize,
    pub output_generation: u64,
    pub output_base: usize,
    /// The tape bakes the q8 split-K QSA decode attention (the tile's attended length reached
    /// `QWEN4_QSA_SPLITK_Q8_MIN_ATTENDED`) instead of the per-head kernel: a different
    /// program, so a distinct key of the same state and ring half.
    pub qsa_long: bool,
}

/// `(state_id, ring_rows, qsa_long)`: one state allocation, the ring its GDN slots name, and
/// the attention program class.
type StateKey = (u64, usize, bool);

fn state_key(layout: &RetainedStorageLayout) -> StateKey {
    (layout.state_id, layout.ring_rows, layout.qsa_long)
}

/// Every key shares the output buffer: a new one drops every key.
fn same_output(a: &RetainedStorageLayout, b: &RetainedStorageLayout) -> bool {
    (a.output_generation, a.output_base) == (b.output_generation, b.output_base)
}

pub struct RetainedKeys {
    rows: Vec<usize>,
    routes_recordable: bool,
    cal_gap: usize,
    /// Keys per row count and capture variant: two (the two GDN ring halves)
    /// for each GDN state that runs verify windows ([`Self::set_lane_count`]); a
    /// further identity is refused.
    /// ponytail: keys of a freed state stay until the output buffer changes
    /// (states are rarely freed: lane cells keep theirs); evict if that changes.
    keys_per_rows: usize,
    /// Scratch and model storage generations at the last admission.
    generations: Option<(u64, RetainedStorageLayout)>,
    poisoned: bool,
    keys: Vec<RetainedKey>,
    active: Option<usize>,
    /// Keep the queue alive until every attached graph has dropped.
    serial_pm4_queue: SerialPm4Queue,
}

// SAFETY: the controllers and serial queue hold HSA queue and kernarg pointers,
// like the `Gpu::replay` they swap with; they move and run with one model `Gpu`.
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
            serial_pm4_queue: SerialPm4Queue::default(),
        }
    }

    /// Reserve two ring halves for the singleton and for each staged lane.
    pub fn set_lane_count(&mut self, max_lanes: usize) {
        self.keys_per_rows = 2 * (1 + max_lanes);
    }

    // Promotion swaps whole states. The ring address alone can recur after replacement.
    fn find(
        &self,
        rows: usize,
        identity: usize,
        capture: &CaptureKind,
        state: StateKey,
    ) -> Option<usize> {
        let own = self.keys.iter().position(|key| {
            key.rows == rows
                && key.identity == identity
                && key.capture == *capture
                && key.state == state
        })?;
        // Lab control of the verify-key oracle: once both halves of this shape hold a prepared
        // tape, serve each half from the other half's tape (a wrong-half replay). Recording
        // still binds each half to its own slot, so only the replays are planted.
        #[cfg(feature = "lab")]
        if self.keys[own].prepared
            && hipfire_config::developer_bool("HIPFIRE_LAB_PLANT_WRONG_HALF_TAPE", false)
        {
            if let Some(other) = self.keys.iter().position(|key| {
                key.rows == rows
                    && key.identity != identity
                    && key.capture == *capture
                    && key.state == state
                    && key.prepared
            }) {
                return Some(other);
            }
        }
        Some(own)
    }

    fn admits_shape(&self, gpu: &Gpu, rows: usize) -> bool {
        !self.poisoned
            && verify_arch_admitted(gpu.arch_caps.is_gfx1151(), gpu.arch_caps.is_gfx1201())
            && self.rows.contains(&rows)
    }

    /// Whether this GPU admits keys for every verify row count in `rows`:
    /// the knob armed them all on an admitted arch.
    pub fn covers_rows(&self, gpu: &Gpu, rows: std::ops::RangeInclusive<usize>) -> bool {
        verify_arch_admitted(gpu.arch_caps.is_gfx1151(), gpu.arch_caps.is_gfx1201())
            && rows_covered(&self.rows, rows)
    }

    /// Room for another identity of this `(rows, capture, state)`: the halves
    /// of one capture variant never crowd out another variant's keys, and the
    /// keys of one state never crowd out another state's.
    fn has_room(&self, rows: usize, capture: &CaptureKind, state: StateKey) -> bool {
        let mut total = 0;
        let mut halves = 0;
        for key in &self.keys {
            if key.rows != rows || key.capture != *capture {
                continue;
            }
            // Admission drops the previous ring of this state before insertion.
            if key.state.0 == state.0 {
                if key.state != state {
                    continue;
                }
                halves += 1;
            }
            total += 1;
        }
        halves < 2 && total < self.keys_per_rows
    }

    /// Bring the parked keys up to the storage of this admission. `hazard`
    /// is [`tape_hazard`] for a prepared tape's `(allocations, prepared_epoch)`.
    fn observe_parked_generations(
        &mut self,
        scratch: u64,
        layout: RetainedStorageLayout,
        hazard: impl Fn(&[(u64, u64)], u64) -> Option<String>,
    ) {
        debug_assert!(self.active.is_none());
        if let Some((old_scratch, old_layout)) = self.generations.replace((scratch, layout)) {
            if !same_output(&old_layout, &layout) {
                self.keys.clear();
            } else if old_scratch != scratch {
                for key in &mut self.keys {
                    if key.poisoned {
                        continue;
                    }
                    if key.prepared {
                        let reason = hazard(&key.allocations, key.prepared_epoch);
                        key.check_growth(scratch, reason);
                    } else if key.calibration.is_some() {
                        key.rearm();
                    }
                }
            }
        }
        // A state whose ring was reallocated: its old keys name freed slots.
        let (state_id, ring_rows, _) = state_key(&layout);
        self.keys
            .retain(|key| key.state.0 != state_id || key.state.1 == ring_rows);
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
        layout: RetainedStorageLayout,
    ) -> KeyWindow {
        if !self.admits_shape(gpu, rows) {
            return KeyWindow::None;
        }
        if self
            .generations
            .is_some_and(|(_, previous)| !same_output(&previous, &layout))
        {
            return KeyWindow::Record;
        }
        let state = state_key(&layout);
        // A growth since the last admission: a prepared tape replays only if
        // the check at admit will keep it.
        if self
            .find(rows, identity, capture, state)
            .is_some_and(|index| {
                let key = &self.keys[index];
                !key.poisoned
                    && !self.replay_allowed()
                    && !(key.prepared
                        && tape_hazard(gpu, &key.allocations, key.prepared_epoch).is_none())
            })
        {
            return KeyWindow::Record;
        }
        self.lookup_window(rows, identity, capture, state, position)
    }

    /// [`Self::window`] past the arch and row-count admission.
    fn lookup_window(
        &self,
        rows: usize,
        identity: usize,
        capture: &CaptureKind,
        state: StateKey,
        position: usize,
    ) -> KeyWindow {
        match self.find(rows, identity, capture, state) {
            Some(index) => self.keys[index].window(position, self.cal_gap),
            None if self.has_room(rows, capture, state) => KeyWindow::Record,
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
        layout: RetainedStorageLayout,
    ) -> bool {
        debug_assert!(self.active.is_none(), "a retained key is already active");
        if !self.admits_shape(gpu, rows) {
            return false;
        }
        self.observe_parked_generations(
            crate::scratch::scratch_growth_epoch(),
            layout,
            |allocations, epoch| tape_hazard(gpu, allocations, epoch),
        );
        // A layer-capture buffer the capture has since moved off is freed: its
        // keys bake a dead pointer and can never match again.
        let dropped = self.drop_superseded(capture);
        if dropped != 0 {
            eprintln!("[retained-keys] dropped {dropped} keys of a moved layer-capture buffer");
        }
        let state = state_key(&layout);
        let index = match self.find(rows, identity, capture, state) {
            Some(index) => index,
            None if self.has_room(rows, capture, state) => {
                let mut controller = ReplayController::new_auto_pm4();
                controller.set_verify_routes_recordable(self.routes_recordable);
                self.keys.push(RetainedKey {
                    rows,
                    identity,
                    capture: capture.clone(),
                    state,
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
                     state={} keys={}",
                    state.0,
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
        // A poisoned shared queue stops every key. Keep its owner alive with
        // the parked graphs; a key rearm must not create a replacement queue.
        if self.serial_pm4_queue.is_poisoned() {
            self.poison_all("shared gfx1151 verify queue is poisoned");
        } else if key.controller.state() == ReplayState::Fallback && !key.poisoned {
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
        let Some((earlier, earlier_position)) = key.take_prior_sample(position) else {
            key.calibration = Some((gpu.replay.snapshot_recorded_kernargs(), position));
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
        if compared != Ok(0) {
            return fail(
                gpu,
                format!("position comparator {earlier_position}->{position}: {compared:?}"),
            );
        }
        let launches = gpu.replay.retained_body_launches();
        let queue = gpu
            .arch_caps
            .is_gfx1151()
            .then_some(&mut self.serial_pm4_queue);
        match gpu
            .replay
            .prepare_verify_pm4(gpu.device_id as usize, launches, queue)
        {
            Ok(_) => {
                key.prepared = true;
                key.prepared_epoch = crate::scratch::scratch_growth_epoch();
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
    allocation_census(
        gpu.replay
            .recorded_launches()
            .iter()
            .take(launches)
            .map(|launch| launch.kernarg.as_slice()),
        |value| {
            gpu.hip
                .mem_get_address_range(value as usize as *mut std::ffi::c_void)
                .ok()
                .map(|(base, size)| (base as usize as u64, size as u64))
        },
    )
}

/// [`tape_allocations`] over kernarg blocks and an `address -> (base, size)`
/// resolver. A tape's thousand launches name a few hundred allocations over
/// and over, and live allocations are disjoint, so a word that falls inside an
/// allocation already found, or that is already known to resolve to nothing,
/// costs no runtime query.
fn allocation_census<'a>(
    kernargs: impl Iterator<Item = &'a [u8]>,
    mut resolve: impl FnMut(u64) -> Option<(u64, u64)>,
) -> Vec<(u64, u64)> {
    let mut found = std::collections::BTreeMap::<u64, u64>::new();
    let mut unresolved = std::collections::HashSet::<u64>::new();
    for kernarg in kernargs {
        for word in kernarg.chunks_exact(8) {
            let value = u64::from_le_bytes(word.try_into().expect("8-byte chunk"));
            if !crate::replay::is_plausible_device_address(value) {
                continue;
            }
            if let Some((&base, &size)) = found.range(..=value).next_back() {
                if value - base < size {
                    continue;
                }
            }
            if unresolved.contains(&value) {
                continue;
            }
            match resolve(value) {
                Some((base, size)) => {
                    found.insert(base, size);
                }
                None => {
                    unresolved.insert(value);
                }
            }
        }
    }
    found.into_iter().collect()
}

/// Why a prepared tape is not proven clear of the growths since `epoch`.
pub(crate) fn tape_hazard<'a>(
    gpu: &Gpu,
    allocations: impl IntoIterator<Item = &'a (u64, u64)> + Clone,
    epoch: u64,
) -> Option<String> {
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
fn growth_hazard<'a>(
    allocations: impl IntoIterator<Item = &'a (u64, u64)> + Clone,
    freed: Option<&[(u64, u64)]>,
    live: impl Fn(u64) -> Option<(u64, u64)>,
) -> Option<String> {
    let Some(freed) = freed else {
        return Some("the freed-scratch log no longer reaches the prepare epoch".to_owned());
    };
    if let Some(hit) = overlapping(allocations.clone(), freed) {
        return Some(format!("the tape names freed scratch {hit:#x?}"));
    }
    // A growth outside the scratch helpers frees without logging: every
    // allocation must still resolve to the base and size it had at prepare.
    allocations.into_iter().find_map(|&(base, size)| {
        (live(base) != Some((base, size)))
            .then(|| format!("allocation {base:#x}+{size:#x} changed"))
    })
}

/// The first freed range that overlaps a tape allocation.
fn overlapping<'a>(
    allocations: impl IntoIterator<Item = &'a (u64, u64)> + Clone,
    freed: &[(u64, u64)],
) -> Option<(u64, u64)> {
    freed.iter().copied().find(|&(fb, fs)| {
        allocations
            .clone()
            .into_iter()
            .any(|&(ab, asz)| fb < ab.saturating_add(asz) && ab < fb.saturating_add(fs))
    })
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

    /// The state of every test key unless a test names another.
    const S: StateKey = (1, 8, false);

    fn key(prepared: bool, calibration_at: Option<usize>) -> RetainedKey {
        RetainedKey {
            rows: 3,
            identity: 1,
            capture: CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped,
            },
            state: S,
            controller: ReplayController::new_auto_pm4(),
            calibration: calibration_at.map(|at| (RecordedKernargSnapshot::default(), at)),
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
            recipe: VerifyRecipe::Grouped,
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

    /// The MoE recipe is part of the key: a prepared grouped key never replays a window of the
    /// per-row recipe (and the reverse), it records its own key; the halves of one recipe never
    /// crowd out the other; and a moved layer capture never supersedes across recipes.
    #[test]
    fn verify_recipe_is_part_of_the_key_identity() {
        let grouped = CaptureKind::WideHidden {
            recipe: VerifyRecipe::Grouped,
        };
        let rows = CaptureKind::WideHidden {
            recipe: VerifyRecipe::DecodeRows,
        };
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        push(&mut keys, 3, 7, &grouped);
        keys.keys[0].prepared = true;
        assert_eq!(keys.find(3, 7, &rows, S), None, "grouped key admitted rows");
        assert_eq!(keys.lookup_window(3, 7, &grouped, S, 0), KeyWindow::Replay);
        assert_eq!(keys.lookup_window(3, 7, &rows, S, 0), KeyWindow::Record);
        push(&mut keys, 3, 7, &rows);
        keys.keys[1].prepared = true;
        assert_eq!(keys.find(3, 7, &grouped, S), Some(0));
        assert_eq!(keys.find(3, 7, &rows, S), Some(1));
        assert_eq!(keys.lookup_window(3, 7, &rows, S, 0), KeyWindow::Replay);
        assert_eq!(keys.drop_superseded(&rows), 0);
        assert_eq!(keys.drop_superseded(&grouped), 0);
        assert!(!grouped.superseded_by(&rows));
        assert!(!rows.superseded_by(&grouped));
        let mut room = RetainedKeys::new(vec![3], true, 1);
        push(&mut room, 3, 1, &grouped);
        push(&mut room, 3, 2, &grouped);
        assert!(!room.has_room(3, &grouped, S));
        assert!(room.has_room(3, &rows, S));
    }

    /// All three recipes are distinct key identities: no key of one admits a window of another,
    /// each recipe keeps its own key beside the other two at the same rows and slot, and none
    /// supersedes another.
    #[test]
    fn grouped_decode_rows_and_batched_rows_are_three_key_identities() {
        let kinds = [
            VerifyRecipe::Grouped,
            VerifyRecipe::DecodeRows,
            VerifyRecipe::BatchedRows,
        ]
        .map(|recipe| CaptureKind::WideHidden { recipe });
        for (i, a) in kinds.iter().enumerate() {
            for (j, b) in kinds.iter().enumerate() {
                assert_eq!(a == b, i == j, "{a:?} vs {b:?}");
                assert!(!a.superseded_by(b));
            }
        }
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        for (index, kind) in kinds.iter().enumerate() {
            for other in &kinds[index..] {
                if other != kind {
                    assert_eq!(keys.find(3, 7, other, S), None);
                }
            }
            assert_eq!(keys.lookup_window(3, 7, kind, S, 0), KeyWindow::Record);
            push(&mut keys, 3, 7, kind);
            keys.keys[index].prepared = true;
        }
        for (index, kind) in kinds.iter().enumerate() {
            assert_eq!(keys.find(3, 7, kind, S), Some(index), "{kind:?}");
            assert_eq!(keys.lookup_window(3, 7, kind, S, 0), KeyWindow::Replay);
            assert_eq!(keys.drop_superseded(kind), 0);
        }
        let mut room = RetainedKeys::new(vec![3], true, 1);
        push(&mut room, 3, 1, &kinds[0]);
        push(&mut room, 3, 2, &kinds[0]);
        assert!(!room.has_room(3, &kinds[0], S));
        assert!(room.has_room(3, &kinds[1], S));
        assert!(room.has_room(3, &kinds[2], S));
    }

    /// An MTP key (wide hidden) never admits a DFlash2 layer-capture window of
    /// the same rows and GDN slot, and the reverse; every part of the layer
    /// capture (mixed read, layer list, buffer base) is identity.
    #[test]
    fn capture_variant_is_part_of_the_key_identity() {
        let mut keys = RetainedKeys::new(vec![2, 3, 4], true, 1);
        let dflash = layers(true, &[19, 23, 27], 0x1000);
        push(
            &mut keys,
            3,
            7,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped,
            },
        );
        assert_eq!(
            keys.find(
                3,
                7,
                &CaptureKind::WideHidden {
                    recipe: VerifyRecipe::Grouped
                },
                S
            ),
            Some(0)
        );
        assert_eq!(keys.find(3, 7, &dflash, S), None, "MTP key admitted DFlash");
        push(&mut keys, 3, 7, &dflash);
        assert_eq!(
            keys.find(
                3,
                7,
                &CaptureKind::WideHidden {
                    recipe: VerifyRecipe::Grouped
                },
                S
            ),
            Some(0)
        );
        assert_eq!(keys.find(3, 7, &dflash, S), Some(1));
        assert_eq!(keys.find(3, 8, &dflash, S), None);
        assert_eq!(keys.find(4, 7, &dflash, S), None);
        assert_eq!(
            keys.find(3, 7, &layers(false, &[19, 23, 27], 0x1000), S),
            None
        );
        assert_eq!(keys.find(3, 7, &layers(true, &[19, 23], 0x1000), S), None);
        assert_eq!(
            keys.find(3, 7, &layers(true, &[19, 23, 28], 0x1000), S),
            None
        );
        assert_eq!(
            keys.find(3, 7, &layers(true, &[19, 23, 27], 0x2000), S),
            None
        );
        // A DFlash-only table never admits an MTP window.
        let mut only = RetainedKeys::new(vec![3], true, 1);
        push(&mut only, 3, 7, &dflash);
        assert_eq!(
            only.find(
                3,
                7,
                &CaptureKind::WideHidden {
                    recipe: VerifyRecipe::Grouped
                },
                S
            ),
            None
        );
    }

    /// NEGATIVE: a prepared key recorded under one capture never replays for a
    /// window of the other capture with identical rows and GDN slot (it
    /// records its own key instead), in both directions; a moved layer-capture
    /// base drops the stale prepared key so it can never replay.
    #[test]
    fn prepared_key_never_replays_under_a_foreign_capture() {
        let dflash = layers(true, &[19, 23, 27], 0x1000);
        let mut mtp_first = RetainedKeys::new(vec![3], true, 1);
        push(
            &mut mtp_first,
            3,
            7,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped,
            },
        );
        mtp_first.keys[0].prepared = true;
        assert_eq!(
            mtp_first.lookup_window(
                3,
                7,
                &CaptureKind::WideHidden {
                    recipe: VerifyRecipe::Grouped
                },
                S,
                0
            ),
            KeyWindow::Replay
        );
        assert_eq!(
            mtp_first.lookup_window(3, 7, &dflash, S, 0),
            KeyWindow::Record
        );

        let mut dflash_first = RetainedKeys::new(vec![3], true, 1);
        push(&mut dflash_first, 3, 7, &dflash);
        dflash_first.keys[0].prepared = true;
        assert_eq!(
            dflash_first.lookup_window(3, 7, &dflash, S, 0),
            KeyWindow::Replay
        );
        assert_eq!(
            dflash_first.lookup_window(
                3,
                7,
                &CaptureKind::WideHidden {
                    recipe: VerifyRecipe::Grouped
                },
                S,
                0
            ),
            KeyWindow::Record
        );

        // Moved base: the old prepared key is dropped; MTP's key survives.
        let moved = layers(true, &[19, 23, 27], 0x9000);
        push(
            &mut dflash_first,
            3,
            8,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped,
            },
        );
        assert_eq!(dflash_first.drop_superseded(&moved), 1);
        assert_eq!(dflash_first.keys.len(), 1);
        assert_eq!(
            dflash_first.keys[0].capture,
            CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped
            }
        );
        assert_eq!(
            dflash_first.lookup_window(3, 7, &dflash, S, 0),
            KeyWindow::Record
        );
        assert_eq!(
            dflash_first.drop_superseded(&CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped
            }),
            0
        );
    }

    /// The two GDN halves of one capture variant fill that variant's room
    /// only: MTP keys never crowd out a DFlash2 key, nor the reverse.
    #[test]
    fn key_room_is_per_capture_variant() {
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        let dflash = layers(true, &[19], 0x1000);
        assert!(keys.has_room(
            3,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped
            },
            S
        ));
        push(
            &mut keys,
            3,
            1,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped,
            },
        );
        push(
            &mut keys,
            3,
            2,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped,
            },
        );
        assert!(!keys.has_room(
            3,
            &CaptureKind::WideHidden {
                recipe: VerifyRecipe::Grouped
            },
            S
        ));
        assert!(keys.has_room(3, &dflash, S));
        push(&mut keys, 3, 1, &dflash);
        push(&mut keys, 3, 2, &dflash);
        assert!(!keys.has_room(3, &dflash, S));
        assert!(keys.has_room(4, &dflash, S));
    }

    /// HIPF-1080: lane keys must not crowd out the singleton.
    #[test]
    fn key_room_holds_both_halves_of_every_state() {
        for (lanes, capacity) in [(0, 2), (2, 6), (4, 10)] {
            let mut keys = RetainedKeys::new(vec![3], true, 1);
            keys.set_lane_count(lanes);
            for identity in 1..=capacity {
                let state = (1 + (identity as u64 - 1) / 2, S.1, S.2);
                assert!(
                    keys.has_room(
                        3,
                        &CaptureKind::WideHidden {
                            recipe: VerifyRecipe::Grouped
                        },
                        state
                    ),
                    "{identity}"
                );
                keys.keys.push(RetainedKey {
                    identity,
                    state,
                    ..key(false, None)
                });
            }
            let extra = (lanes as u64 + 2, S.1, S.2);
            assert!(
                !keys.has_room(
                    3,
                    &CaptureKind::WideHidden {
                        recipe: VerifyRecipe::Grouped
                    },
                    extra
                ),
                "{lanes}"
            );
            assert!(keys.has_room(
                4,
                &CaptureKind::WideHidden {
                    recipe: VerifyRecipe::Grouped
                },
                extra
            ));
        }
    }

    /// A tape bakes one QSA attention program: the same state, ring and half at the other
    /// `qsa_long` class is a different key, never served by the first, and holds its own halves.
    #[test]
    fn the_qsa_program_class_is_part_of_the_key_identity() {
        let long = (S.0, S.1, true);
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        let wide = CaptureKind::WideHidden {
            recipe: VerifyRecipe::Grouped,
        };
        keys.keys.push(RetainedKey {
            identity: 7,
            ..key(true, None)
        });
        assert_eq!(keys.find(3, 7, &wide, S), Some(0));
        assert_eq!(keys.find(3, 7, &wide, long), None);
        assert!(keys.has_room(3, &wide, long));
        assert_eq!(keys.lookup_window(3, 7, &wide, long, 0), KeyWindow::Record);
        keys.keys.push(RetainedKey {
            identity: 7,
            state: long,
            ..key(true, None)
        });
        assert_eq!(keys.find(3, 7, &wide, long), Some(1));
        assert_eq!(keys.find(3, 7, &wide, S), Some(0));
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
        assert!(!old.superseded_by(&CaptureKind::WideHidden {
            recipe: VerifyRecipe::Grouped
        }));
        assert!(!CaptureKind::WideHidden {
            recipe: VerifyRecipe::Grouped
        }
        .superseded_by(&moved));
    }

    #[test]
    fn rewind_restarts_unfinished_calibration() {
        let mut pending = key(false, Some(4000));
        assert_eq!(pending.window(4000, 1), KeyWindow::None);
        assert_eq!(pending.window(0, 1), KeyWindow::Record);
        assert!(pending.take_prior_sample(0).is_none());
        pending.calibration = Some((RecordedKernargSnapshot::default(), 0));
        assert_eq!(pending.window(1, 1), KeyWindow::Record);
        assert_eq!(pending.take_prior_sample(1).unwrap().1, 0);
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

    /// A parked prepared key survives a scratch growth only when its tape is
    /// clear of the freed ranges (HIPF-677); a key between its calibration
    /// recordings always drops its first sample.
    #[test]
    fn parked_key_records_after_scratch_growth() {
        let mut keys = RetainedKeys::new(vec![3], true, 100);
        let before = crate::scratch::scratch_growth_epoch();
        let layout = RetainedStorageLayout {
            state_id: 1,
            ring_rows: 8,
            output_generation: 1,
            output_base: 0x1000,
            qsa_long: false,
        };
        let clear = |_: &[(u64, u64)], _: u64| None;
        keys.observe_parked_generations(before, layout, clear);
        keys.keys.push(key(true, None));
        keys.keys[0].prepared_epoch = before;
        keys.keys.push(key(false, Some(10)));
        assert_eq!(keys.keys[0].window(11, 100), KeyWindow::Replay);
        assert_eq!(keys.keys[1].window(11, 100), KeyWindow::None);

        // No growth: no key is checked or re-armed.
        keys.observe_parked_generations(before, layout, |_, _| panic!("checked without growth"));
        assert_eq!(keys.keys[1].window(11, 100), KeyWindow::None);
        crate::scratch::note_scratch_growth();
        let grown = crate::scratch::scratch_growth_epoch();
        let seen = std::cell::Cell::new(None);
        keys.observe_parked_generations(grown, layout, |_, epoch| {
            seen.set(Some(epoch));
            None
        });
        // The hazard covers the frees since prepare; a kept tape moves its epoch.
        assert_eq!(seen.get(), Some(before));
        assert_eq!(keys.keys[0].prepared_epoch, grown);
        assert_eq!(keys.keys[0].window(11, 100), KeyWindow::Replay);
        assert_eq!(keys.keys[0].stats.rearms, 0);
        assert_eq!(keys.keys[0].stats.growths_survived, 1);
        assert_eq!(keys.keys[1].window(11, 100), KeyWindow::Record);
        assert_eq!(keys.keys[1].stats.rearms, 1);

        crate::scratch::note_scratch_growth();
        keys.observe_parked_generations(
            crate::scratch::scratch_growth_epoch(),
            layout,
            |allocations, _| overlapping(allocations, &[(0x1000, 0x10)]).map(|_| "hit".into()),
        );
        assert_eq!(
            keys.keys[0].window(11, 100),
            KeyWindow::Replay,
            "no allocations named"
        );
        keys.keys[0].allocations = vec![(0x1000, 0x100)];
        crate::scratch::note_scratch_growth();
        keys.observe_parked_generations(
            crate::scratch::scratch_growth_epoch(),
            layout,
            |allocations, _| overlapping(allocations, &[(0x1080, 0x10)]).map(|_| "hit".into()),
        );
        assert_eq!(keys.keys[0].window(11, 100), KeyWindow::Record);
        assert_eq!(keys.keys[0].stats.rearms, 1);
        assert!(keys.keys[0].allocations.is_empty());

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
            keys.observe_parked_generations(scratch, layout, clear);
            keys.keys.push(key(true, None));
            keys.observe_parked_generations(scratch, changed, clear);
            assert!(keys.keys.is_empty());
        }
    }

    /// HIPF-1126: the engine loop moves the resident state into a request
    /// record and takes another state for the next request. The new state
    /// gets its own room; the old state's prepared keys stay and replay when
    /// it returns; no key of one state matches another state's slot.
    #[test]
    fn each_state_keeps_its_keys_across_a_rotation() {
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        keys.set_lane_count(1);
        let layout = RetainedStorageLayout {
            state_id: 1,
            ring_rows: 8,
            output_generation: 1,
            output_base: 0x1000,
            qsa_long: false,
        };
        let other = RetainedStorageLayout {
            state_id: 2,
            ..layout
        };
        let wide = CaptureKind::WideHidden {
            recipe: VerifyRecipe::Grouped,
        };
        keys.observe_parked_generations(0, layout, |_, _| None);
        for identity in [1, 2] {
            keys.keys.push(RetainedKey {
                identity,
                ..key(true, None)
            });
        }
        assert!(!keys.has_room(3, &wide, S));
        keys.observe_parked_generations(0, other, |_, _| None);
        let s2 = state_key(&other);
        assert!(keys.has_room(3, &wide, s2));
        // Equal slot addresses on another state never match the old tapes.
        assert!(keys.find(3, 1, &wide, s2).is_none());
        assert_eq!(keys.lookup_window(3, 1, &wide, s2, 0), KeyWindow::Record);
        keys.keys.push(RetainedKey {
            identity: 1,
            state: s2,
            ..key(true, None)
        });
        keys.observe_parked_generations(0, layout, |_, _| None);
        assert_eq!(keys.keys.len(), 3);
        assert_eq!(keys.lookup_window(3, 1, &wide, S, 0), KeyWindow::Replay);
        assert_eq!(keys.lookup_window(3, 2, &wide, S, 0), KeyWindow::Replay);
        assert_eq!(keys.lookup_window(3, 1, &wide, s2, 0), KeyWindow::Replay);
        // A new ring on state 2 drops state 2's keys only.
        keys.observe_parked_generations(
            0,
            RetainedStorageLayout {
                ring_rows: 16,
                ..other
            },
            |_, _| None,
        );
        assert_eq!(keys.keys.len(), 2);
        assert!(keys.keys.iter().all(|key| key.state == S));
    }

    #[test]
    fn lane_rotation_keeps_keys_but_never_replays_a_reused_address() {
        let mut keys = RetainedKeys::new(vec![3], true, 1);
        keys.set_lane_count(2);
        let layout = RetainedStorageLayout {
            state_id: 1,
            ring_rows: 8,
            output_generation: 1,
            output_base: 0x1000,
            qsa_long: false,
        };
        let capture = CaptureKind::WideHidden {
            recipe: VerifyRecipe::Grouped,
        };
        keys.observe_parked_generations(0, layout, |_, _| None);
        keys.keys.push(key(true, None));
        keys.observe_parked_generations(
            0,
            RetainedStorageLayout {
                state_id: 2,
                ..layout
            },
            |_, _| None,
        );
        assert_eq!(
            keys.lookup_window(3, 1, &capture, (2, S.1, S.2), 0),
            KeyWindow::Record
        );
        keys.observe_parked_generations(0, layout, |_, _| None);
        assert_eq!(keys.lookup_window(3, 1, &capture, S, 0), KeyWindow::Replay);
        keys.observe_parked_generations(
            0,
            RetainedStorageLayout {
                output_generation: 2,
                ..layout
            },
            |_, _| None,
        );
        assert_eq!(keys.lookup_window(3, 1, &capture, S, 0), KeyWindow::Record);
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

    /// The census asks the runtime once per allocation (and once per word that
    /// resolves to nothing), and finds exactly the allocations a per-word
    /// query finds.
    #[test]
    fn allocation_census_matches_a_per_word_query_with_fewer_queries() {
        const B: u64 = 0x7f00_0000_0000;
        let live = [(B, 0x1000_u64), (B + 0x10_0000, 0x40), (B + 0x20_0000, 0x8)];
        let resolve = |value: u64| {
            live.iter()
                .copied()
                .find(|&(base, size)| value >= base && value - base < size)
        };
        let words = |values: &[u64]| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let a = words(&[B, B + 0x800, 7, B + 0x10_0010, B + 0x30_0000]);
        let b = words(&[B + 0xfff, B + 0x10_0000, B + 0x30_0000, B + 0x20_0004, B]);
        let mut queries = 0;
        let census = allocation_census([a.as_slice(), b.as_slice()].into_iter(), |value| {
            queries += 1;
            resolve(value)
        });
        let expected = [
            B,
            B + 0x800,
            B + 0x10_0010,
            B + 0x30_0000,
            B + 0xfff,
            B + 0x10_0000,
            B + 0x20_0004,
        ]
        .into_iter()
        .filter_map(resolve)
        .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(census, expected.into_iter().collect::<Vec<_>>());
        assert_eq!(census.len(), 3);
        // B, B+0x10_0010, B+0x30_0000 (resolves to nothing; asked once) and B+0x20_0004.
        assert_eq!(queries, 4);
    }
}
