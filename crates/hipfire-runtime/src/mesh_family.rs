// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The family contract of the engine loop (G12) and the one runner that
//! executes it on any [`DeviceMesh`].
//!
//! A family declares, it does not orchestrate: its typed step program
//! ([`MeshFamily::step_graph`] over its manifest), its per-epoch
//! [`MeshStepBindings`], its prompt schedule (session boundaries, coprocessor
//! pair groups) and its session state adapter. [`MeshRunner`] owns everything
//! else: the split plans, epoch identity, provisioning of a one-owner mesh,
//! output buffers on the mesh's output owner, submit/drain, fault recovery and
//! the attested reset. Nothing here names a family or a GPU architecture.

use crate::device_mesh::DeviceMesh;
use crate::mesh_placement::{AdmittedMesh, AdmittedRank, BandPlacement};
use crate::mesh_split::{split_program, SplitPlan};
use crate::multi_gpu::executor::{ForwardEpoch, MeshRoute, MeshStepBindings, MeshTicket, Result};
use crate::multi_gpu::transport::EdgeId;
use crate::multi_gpu::Gpus;
use crate::weight_manifest::{plan_manifest, StateEntry, WeightEntry};
use hipfire_dispatch::pipeline::step_graph::StepGraph;
use rdna_compute::{DType, GpuTensor};
#[cfg(feature = "serve-fault-inject")]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicU64, Ordering};

/// Families with cut-sensitive kernels keep their singleton schedule in exact
/// modes. When the controller is off, preserve their original chunk widths.
pub fn adaptive_prompt_limit(limit: usize) -> usize {
    if limit == usize::MAX {
        return limit;
    }
    adaptive_prompt_limit_for(
        limit,
        hipfire_config::serve_target_itl_ms(),
        hipfire_config::qwen4_lane_row_exact(),
    )
}

fn adaptive_prompt_limit_for(
    limit: usize,
    target_ms: u64,
    exact: hipfire_config::LaneRowExact,
) -> usize {
    if target_ms != 0 && exact == hipfire_config::LaneRowExact::Off {
        limit
    } else {
        usize::MAX
    }
}

/// Whether a lane-transfer operation refused before ownership moved or failed
/// after its owners may have been modified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaneTransferError {
    Refused(String),
    Transferred(String),
}

impl std::fmt::Display for LaneTransferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(message) | Self::Transferred(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for LaneTransferError {}

impl From<String> for LaneTransferError {
    fn from(message: String) -> Self {
        Self::Refused(message)
    }
}

impl From<&str> for LaneTransferError {
    fn from(message: &str) -> Self {
        Self::Refused(message.to_owned())
    }
}

/// One-shot lane-transfer fault used by serve-fault-inject lab checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneTransferFault {
    Park,
    Unpark,
}

#[cfg(feature = "serve-fault-inject")]
static LANE_TRANSFER_FAULTS: AtomicU8 = AtomicU8::new(0);

impl LaneTransferFault {
    #[cfg(feature = "serve-fault-inject")]
    const fn bit(self) -> u8 {
        match self {
            Self::Park => 1,
            Self::Unpark => 2,
        }
    }
}

#[cfg(feature = "serve-fault-inject")]
pub fn arm_lane_transfer_fault(fault: LaneTransferFault) {
    LANE_TRANSFER_FAULTS.fetch_or(fault.bit(), Ordering::SeqCst);
}

/// Consume the requested one-shot fault. Normal builds inline this to `false`.
#[inline]
pub fn take_lane_transfer_fault(fault: LaneTransferFault) -> bool {
    #[cfg(feature = "serve-fault-inject")]
    {
        let bit = fault.bit();
        return LANE_TRANSFER_FAULTS.fetch_and(!bit, Ordering::SeqCst) & bit != 0;
    }
    #[cfg(not(feature = "serve-fault-inject"))]
    {
        let _ = fault;
        false
    }
}

/// The output rows one epoch's head writes on the mesh's output owner: the
/// final row's logits, and optionally its device argmax.
#[derive(Clone, Copy)]
pub struct EpochHead<'a> {
    pub logits: &'a GpuTensor,
    pub top1: Option<&'a GpuTensor>,
}

/// One epoch a family binds: rows at the family's position on `route`, or,
/// with `lanes`, each row in its own lane at its own position.
pub struct EpochInput<'a> {
    pub tokens: &'a [u32],
    pub route: MeshRoute,
    pub route_rows: usize,
    /// Resident head (`None` commits state only). Lane epochs use [`LaneRows::capture`].
    pub head: Option<EpochHead<'a>>,
    /// `Some(row)`: the one Decode token is the device argmax of `row` as
    /// the previous epoch left it (`tokens` holds a placeholder).
    pub device_token: Option<&'a GpuTensor>,
    /// Transport epochs of the band boundaries, in logical band order.
    pub edge_epochs: Vec<u64>,
    /// `Some`: a lane epoch of [`crate::lane_store`] (the resident state is
    /// not touched); `None`: an epoch on the resident state, a prompt chunk,
    /// a decode row or a singleton verify block as `route` says.
    pub lanes: Option<LaneRows<'a>>,
}

/// How a family runs the rows of a lane epoch ([`LaneRows::recipe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochRecipe {
    /// One shared forward over all rows (the weights are read once), with
    /// the family's lane-row kernel choices. Rows may drift from the
    /// singleton's (`serve.batch_exact`).
    LaneRows,
    /// Rows of the row-exact class: dispatch runs the bound singleton
    /// sub-program for each compact row in order, on that row's lane, so every row
    /// is byte-equal to the singleton's row. A family whose layers are not
    /// all batch-exact runs its whole decode program per row; a family can
    /// batch only its byte-identical super-ops.
    ExactLaneRows,
}

/// Lane-major KV arenas in the family's binding order. Each lane owns
/// `lane_capacity` consecutive positions in every arena.
pub struct LaneSlots {
    pub arenas: Vec<crate::llama::KvCache>,
    pub lane_capacity: usize,
}

/// AR picks and logits use the one-row head. Hidden rows select the
/// batched verify head, even when the caller only needs its picks.
#[derive(Clone, Copy)]
pub enum LaneCapture<'a> {
    Head {
        output: EpochHead<'a>,
        /// Pick for each tile row. Masked rows have no output.
        picks: &'a [LanePick],
    },
    Hidden(&'a GpuTensor),
    /// A window verify whose outputs the family keeps in its lane drafters
    /// ([`crate::lane_store::WindowCapture::Own`]).
    Own,
}

/// The rows of a lane epoch ([`EpochInput::lanes`]). The store owns the
/// arenas and the family binds each lane by index. The head writes
/// row `r`'s logits at `r * vocab` of
/// [`EpochHead::logits`] and its argmax at `r` of [`EpochHead::top1`].
#[derive(Clone, Copy)]
pub struct LaneRows<'a> {
    pub recipe: EpochRecipe,
    pub slots: &'a LaneSlots,
    pub capture: LaneCapture<'a>,
    /// The KV position of each row in its lane.
    pub positions: &'a [usize],
    /// `None`: row `r` is lane `r` in a tile padded to the highest lane in
    /// `active_mask` (arena lanes, [`crate::lane_store::LaneBackingPolicy::ArenaCopy`]).
    /// `Some`: the lane of each row.
    pub row_slot: Option<&'a [usize]>,
    /// The live rows of a padded tile: the other rows run the GEMMs on a
    /// placeholder token but neither write nor attend. All rows otherwise.
    pub active_mask: u64,
}

/// Plain resident forward that preserves one tile across peer epochs.
pub trait SlicedPrompt: MeshFamily {
    /// First legal layer cut and reserved stash bytes, or `None` for a whole tile.
    fn slice_layout(&self, rows: usize) -> Option<(usize, usize)>;

    /// Restore the previous slice, run the layer range and save any unfinished tile.
    fn resident_prefill_slice(
        &mut self,
        gpu: &mut rdna_compute::Gpu,
        tokens: &[u32],
        layers: std::ops::Range<usize>,
        stash: &GpuTensor,
        logits: Option<&GpuTensor>,
    ) -> Result<()>;
}

/// What a model family supplies to the engine loop.
pub trait MeshFamily {
    /// A single-owner resident prompt may yield at layer boundaries.
    fn sliced_prompt(&mut self, _gpu: &rdna_compute::Gpu) -> Option<&mut dyn SlicedPrompt> {
        None
    }

    /// Typed step program of one output mode: trunk only, with the LM head,
    /// or with the head and its device argmax.
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph>;
    /// The manifest the program's resources are placed from.
    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]);
    fn n_layers(&self) -> usize;
    fn vocab_size(&self) -> usize;
    /// Numerical-policy identity of this family's epochs.
    fn policy_id(&self) -> u64 {
        1
    }
    /// Whether the family can run its epochs on `gpus` right now; an `Err`
    /// names why (the caller keeps its other loop).
    fn admit(&self, gpus: &Gpus) -> Result<()>;
    /// Committed rows of the live state.
    fn position(&self) -> usize;

    /// Begin `prompt` with `reused` rows restored (session snapshot or live
    /// continuation) or, at 0, a reset state.
    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()>;
    /// Begin a multimodal prompt carrying device-resident visual embeddings,
    /// splice geometry, and content-addressed media identity.
    ///
    /// The default implementation delegates `None` to [`Self::begin_prompt`]
    /// and rejects `Some(media)` after releasing its GPU buffers, so text-only
    /// families need no edits.
    fn begin_multimodal_prompt(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        media: Option<crate::vision::PrefillMedia>,
    ) -> Result<()> {
        match media {
            None => self.begin_prompt(gpus, prompt, reused),
            Some(media) => {
                if let Some(gpu) = gpus.devices.first_mut() {
                    media.free_gpu(gpu);
                }
                Err("this model family does not accept multimodal prefill media".into())
            }
        }
    }
    /// Begin a resident prompt while another request is queued or in a decode lane.
    fn begin_concurrent_prompt(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
    ) -> Result<()> {
        self.begin_prompt(gpus, prompt, reused)
    }
    /// Rows of the next prompt epoch from [`Self::position`]: the family's
    /// schedule unit (session boundary, forward chunk, coprocessor pair group),
    /// at most `limit` rows where cutting the prompt there leaves every row's
    /// bytes unchanged (a family whose prompt bytes depend on its cuts keeps
    /// its schedule).
    fn next_prompt_rows(&mut self, gpus: &mut Gpus, prompt: &[u32], limit: usize) -> Result<usize>;
    /// The prompt epoch ending at `end` is done (drained where
    /// [`Self::prompt_epoch_drains`]): capture a session boundary there, and
    /// at the prompt end seal the prompt state.
    fn prompt_rows_done(&mut self, gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()>;
    /// Whether the prompt epoch ending at `end` drains before
    /// [`Self::prompt_rows_done`]. A family whose unbounded epochs need no
    /// host barrier returns `false` there, so its chunks queue back to back
    /// (the prompt end always drains).
    fn prompt_epoch_drains(&self, _end: usize) -> bool {
        true
    }
    /// After a failed prompt epoch: `Some(start)` when the family contained
    /// the fault (it latched the faulting route off) and the prompt reruns
    /// from `start`, `None` when the failure stands.
    fn take_prompt_rerun(&mut self, _prompt: &[u32]) -> Option<usize> {
        None
    }
    /// Best effort: map state ahead for `new_tokens` decode rows.
    fn reserve_decode(&mut self, _gpus: &mut Gpus, _new_tokens: usize) {}

    /// Whether a decode epoch can take its token from the device argmax of
    /// the previous row ([`EpochInput::device_token`]), so greedy decode
    /// never waits for the host between tokens.
    fn device_token_decode(&self) -> bool {
        false
    }
    /// The token the last submitted device-token decode epoch ran, known on
    /// the host once the epoch was submitted.
    fn decoded_token(&self) -> Result<u32> {
        Err("this family has no device-token decode".into())
    }

    /// Prepare capacity for an epoch of `rows` on `route` at the family's
    /// position; returns its routing rows.
    fn prepare_epoch(&mut self, gpus: &mut Gpus, route: MeshRoute, rows: usize) -> Result<usize>;
    /// Run `run` with this family's bindings of `input`.
    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()>;

    /// The family's multi-request decode epoch, when this load staged one:
    /// decoding requests leave the resident state for lanes of their own, so
    /// the resident state takes the next prompt while they decode.
    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        None
    }

    /// Whether this family runs a prompt chunk and AR decode lanes in one
    /// shared forward (`EpochInput` with `route == MeshRoute::Prefill` and
    /// `lanes.is_some()`).
    fn supports_mixed_prefill_lanes(&self) -> bool {
        false
    }

    /// Whether a prompt chunk of `rows` at `start` (of `prompt_len` total)
    /// admits mixing with AR decode lanes in one forward.
    fn admits_mixed_prompt_chunk(&self, _start: usize, rows: usize, _prompt_len: usize) -> bool {
        rows >= 2
    }

    /// Exact-grid step and natural uncapped chunk width `(grid_step, max_chunk)`
    /// for closed-loop dynamic prompt chunk capping.
    ///
    /// `None` uses individual rows up to the operator limit. The family still
    /// determines safe cuts in `next_prompt_rows`.
    fn dynamic_prompt_chunk_bounds(&self) -> Option<(usize, usize)> {
        None
    }
}

/// How a request picks the next token from its lane row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LanePick {
    Top1,
    GreedyLogits,
    /// A sampled request with a client seed.
    SeededLogits,
    /// A sampled request without a client seed.
    SampledLogits,
}

impl LanePick {
    /// The request's `serve.batch_exact` class.
    pub fn class(self) -> crate::batch_exact::RequestClass {
        use crate::batch_exact::RequestClass;
        match self {
            Self::Top1 | Self::GreedyLogits => RequestClass::Greedy,
            Self::SeededLogits => RequestClass::SeededSampled,
            Self::SampledLogits => RequestClass::UnseededSampled,
        }
    }
}

/// One decode epoch over N requests, each in its own state slot (a lane) at
/// its own position. A prompt runs on the resident state at the singleton's
/// prompt cadence (hybrid state is chunking-sensitive) and the request moves
/// into a lane once it decodes ([`Self::park`]); only cold prompts of a family
/// that prefills them byte-equal to the singleton run in lanes, several in
/// one joint forward ([`Self::prefill_joint`]). Families whose lane rows
/// reproduce the singleton can also keep a finished lane as its conversation's
/// live state ([`LaneRecord`], [`Self::unpark`]).
/// A `Refused` transfer error leaves owners intact; `Transferred` means they
/// may have changed and the caller must quarantine rather than retry.
pub trait MeshLanes {
    /// Requests the lanes hold at once.
    fn lane_capacity(&self) -> usize;
    /// Lanes no request or record holds.
    fn free_lanes(&self) -> usize;
    /// Lanes one [`Self::step_lanes`] runs at most.
    fn lane_rows(&self) -> usize;
    /// Move the resident request into a free lane as `tag`: it ran `prompt`
    /// and then `ran` (its decoded tokens), its next row runs `seed`, and up
    /// to `remaining` decode rows follow. The resident state is reset. A
    /// finished conversation parks with `remaining` 0: its seed never runs.
    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        seed: u32,
        remaining: usize,
    ) -> std::result::Result<(), LaneTransferError>;
    /// The most rows a cold prompt may have to prefill in a lane of its own
    /// ([`Self::prefill_joint`]) on `gpus`; 0: these lanes take no prompt.
    fn joint_prompt_rows(&self, _gpus: &Gpus) -> usize {
        0
    }
    /// Whether a lone cold speculative prompt should prefill straight into a
    /// free lane when peer lanes are already decoding (families whose lane
    /// prefill is batched while resident `spec_advance` is token-by-token).
    fn prefers_lane_prefill(&self) -> bool {
        false
    }
    /// Prefill each cold `(tag, prompt, remaining)` into a free lane of its
    /// own as `tag`, the prompts together in joint forwards, each lane's
    /// state and final logits row byte-equal to the singleton's prefill of
    /// that prompt (a window lane's draft state too); up to `remaining`
    /// decode rows follow. Returns, in order, each prompt's final logits row
    /// ([`DecodeOut::Logits`]: the lane's next row runs the request's first
    /// token, [`Self::step_lanes`] takes any token) or, on lanes that run
    /// windows, the lane's own pick ([`DecodeOut::Top1`]: the seed of its
    /// first [`Self::step_windows`]). The resident state is not touched.
    /// `Refused`: no lane was taken.
    fn prefill_joint(
        &mut self,
        _gpus: &mut Gpus,
        _prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        Err("these lanes take no prompt".into())
    }
    /// Move `tag`'s lane, holding a prefix of `tokens` (a committed
    /// conversation; a window lane may leave its last pick unrun), back into
    /// the resident state as its live state (the session adopts it); the
    /// lane is freed. A window lane's draft state moves back into `drafter`
    /// (the reverse of [`Self::park_window`]). The resident state must hold
    /// no request.
    fn unpark(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        drafter: Option<&mut dyn crate::spec::Speculator>,
    ) -> std::result::Result<(), LaneTransferError>;
    /// Run one epoch of `(tag, token, pick)` lanes. Return each lane's argmax
    /// or logits in input order. On `Err` the step's lanes are poisoned.
    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>>;
    /// Whether these lanes admit mixed prefill + AR decode in one forward.
    fn admits_mixed(&self) -> bool {
        false
    }
    /// Run one resident prompt epoch (at most `limit` rows) together with
    /// `(tag, token, pick)` AR decode lanes in a single shared forward.
    /// Returns `Ok(None)` when the family, load, exactness mode, or chunk
    /// declines mixed execution (leaving resident state and lanes untouched).
    #[allow(clippy::type_complexity)]
    fn step_lanes_with_prompt(
        &mut self,
        _gpus: &mut Gpus,
        _request: &MeshRequest,
        _prompt: &[u32],
        _limit: usize,
        _rows: &[(u64, u32, LanePick)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<DecodeOut>)>> {
        Ok(None)
    }
    /// Free `tag`'s lane (host only; the next park reuses its state).
    fn free_lane(&mut self, tag: u64);
    /// Direct lanes own the prompt from the first row. No resident state can migrate.
    fn direct_lanes(&self) -> bool {
        false
    }
    /// Release all rank-local state before the scheduler reuses the slot.
    fn release_direct(&mut self, _gpus: &mut Gpus, tag: u64) -> Result<()> {
        self.free_lane(tag);
        Ok(())
    }
    /// The position a cancelled request's lane rewinds to (its turn-start
    /// snapshot): kept as the record of that prefix, [`Self::unpark`] restores
    /// it. `None`: the lane cannot rewind and is freed.
    fn rewind_point(&self, _tag: u64) -> Option<usize> {
        None
    }
    /// The mark a [`Self::park`] of the resident request that ran `ran`
    /// would take along (its [`Self::rewind_point`] after the park), without
    /// moving anything. `None`: it would take none.
    fn mark_for(&self, _ran: &[u32]) -> Option<usize> {
        None
    }
    /// Positions where a parked prompt can resume without a rewind.
    /// `None` requires a rewind; the default permits every row.
    fn cancelled_prompt_grid(&self) -> Option<usize> {
        Some(1)
    }
    /// Whether a finished conversation's lane is kept as its record
    /// ([`LaneRecord`]): a family whose decoded rows a cold turn would not
    /// reproduce frees the lane instead.
    fn keeps_records(&self) -> bool {
        true
    }
    /// Whether every retained tape of this family is selected by the state
    /// it names, so a park that moves the resident state keeps `Gpu::replay`
    /// and the drafter reset does not re-arm it (HIPF-1126).
    fn tapes_follow_states(&self) -> bool {
        false
    }
    /// Whether these lanes run speculative windows: a request parks with its
    /// drafter's state ([`Self::park_window`]) and steps in windows
    /// ([`Self::step_windows`]).
    fn windows(&self) -> bool {
        false
    }
    /// Drafter and block size when the mesh owns the window rather than a resident speculator.
    fn native_window(&self) -> Option<(&'static str, usize)> {
        None
    }
    /// Whether an AR request parks into these lanes ([`Self::park`]); by
    /// default only lanes that run no windows take one.
    fn ar_lanes(&self) -> bool {
        !self.windows()
    }
    /// Whether a drained resident request at `position` can move to a
    /// conversation record that keeps its first `keep` tokens (its turn's
    /// mark, or `position`). Refuse before the engine gives up another record
    /// to make room.
    fn can_park_record(
        &self,
        _position: usize,
        _keep: usize,
        drafter: Option<&mut (dyn crate::spec::Speculator + 'static)>,
    ) -> bool {
        self.windows() == drafter.is_some()
    }
    /// Whether a sampled speculative request may park into a window lane
    /// (the lane continues its seeded stream).
    fn sampled_windows(&self) -> bool {
        false
    }
    /// Whether a window lane's drafter serves `config` as the resident one
    /// does: a request it declines stays resident instead of failing at its
    /// park ([`crate::lane_store::LaneDrafter::takes`]).
    fn windows_take(&self, _config: &crate::spec::SpecRequestConfig) -> bool {
        true
    }
    /// [`Self::park`] of a speculative request at a window boundary: it ran
    /// `prompt` and every `emitted` token but the last, its next window's
    /// seed; `drafter` holds its draft state, which moves into the lane (the
    /// caller resets the drafter after).
    fn park_window(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _prompt: &[u32],
        _emitted: &[u32],
        _drafter: &mut dyn crate::spec::Speculator,
        _remaining: usize,
        _request_class: crate::batch_exact::RequestClass,
    ) -> std::result::Result<(), LaneTransferError> {
        Err("these lanes run no speculative windows".into())
    }
    /// One epoch of windows: every `(tag, drafts)` lane verifies at most
    /// `drafts` drafts on its pending seed; returns, in order, each lane's
    /// committed tokens (the last is its next seed). On `Err` the step's
    /// lanes are poisoned (free them).
    fn step_windows(
        &mut self,
        _gpus: &mut Gpus,
        _rows: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        Err("these lanes run no speculative windows".into())
    }
    /// The request of lane `tag` stopped on the `kept`-th committed token of
    /// its last [`Self::step_windows`] window, before the window's last
    /// token. Keep only the rows before the stop token, which becomes the
    /// lane's unrun last pick: the singleton's
    /// `Speculator::repair_terminal_prefix`. Call it right after the window's
    /// step. After a trim, only [`Self::unpark`] or [`Self::free_lane`] may
    /// follow: the lane is no longer at its window's end. By default the lane
    /// keeps the whole window. On `Err` free the lane.
    fn trim_window(&mut self, _gpus: &mut Gpus, _tag: u64, _kept: usize) -> Result<()> {
        Ok(())
    }

    /// Disable window EOS truncation for `tag` only. Called once after its
    /// joint prefill or promotion and before its first lane step when the
    /// request driver enforces `min_tokens`; unsupported families refuse.
    fn ignore_window_eos(&mut self, _tag: u64) -> Result<()> {
        Err("these lanes do not support ignoring window EOS".into())
    }
}

/// One lane's window ([`MeshLanes::step_windows`]).
pub struct LaneWindow {
    pub committed: Vec<u32>,
    /// The lane ran an AR row (a floor-retired lane), not a window. A
    /// window that verifies its seed only is still a window, as on the
    /// singleton.
    pub ar: bool,
    pub accepted: usize,
}

/// A committed conversation `tokens` whose state stays in lane `tag` (a
/// window lane may leave its last pick unrun): its next turn continues it
/// live ([`MeshLanes::unpark`]).
pub struct LaneRecord {
    pub tag: u64,
    pub tokens: Vec<u32>,
    /// Tokens that must match before the lane can resume. Normally the
    /// whole record; a rewindable text-rendered turn needs its prompt.
    pub required: usize,
    /// Only a prompt longer than this continues the record: the prompt of
    /// the committed turn, which a follow-up extends. Without it a twin
    /// conversation with the same prompt would take this record when its
    /// `required` stops before the generation header (MiniMax). 0 for a
    /// prefix record (a cancel), which a retry of its turn continues.
    pub prompt_len: usize,
    /// Content-addressed media identity of the parked conversation. Production
    /// records are always empty; `continued_record_media` checks
    /// `r.media.is_empty() == prompt_media.is_empty()` so a multimodal prompt
    /// never continues a parked lane record.
    pub media: crate::vision::MediaIdentity,
}

/// What a decode epoch leaves for choosing the next token.
pub enum DecodeOut {
    /// Device argmax of the row.
    Top1(u32),
    /// The row, for a host sampler.
    Logits(Vec<f32>),
    /// The row stays on the device: the next decode epoch takes its argmax.
    Device,
}

static NEXT_LOAD_ID: AtomicU64 = AtomicU64::new(1);

const MODE_TRUNK: usize = 0;
const MODE_LOGITS: usize = 1;
const MODE_TOP1: usize = 2;

/// Engine-side execution state of one loaded model on one mesh: split plans
/// and epoch identity. Host only; lives as long as the load.
pub struct MeshRunner {
    mesh: DeviceMesh,
    plans: Option<[SplitPlan; 3]>,
    load_id: u64,
    request_id: u64,
    next_op: u64,
    /// Submitted, not yet drained epochs of the request in flight, oldest first.
    outstanding: Vec<MeshTicket>,
    /// An epoch submission failed after it may have enqueued work that no
    /// ticket covers: nothing counts as drained until a successful reset.
    unsettled: bool,
    /// The refusal for all work on this load, once quarantined. Persistent
    /// for this runner (the load). A failed device synchronization, or a lane
    /// transfer that faulted the device: the device carries the quarantine
    /// too, so every route, load and unload on it refuses until restart. An
    /// unattested lane transfer on a healthy device: unload and load clear it.
    quarantined: Option<String>,
    /// Committed conversations kept in the family's lanes, oldest first.
    pub records: Vec<LaneRecord>,
}

/// One request's output buffers on the mesh's output owner.
pub struct MeshRequest {
    owner: usize,
    logits: GpuTensor,
    top1: GpuTensor,
}

impl MeshRequest {
    /// Output for a resident forward outside the mesh program.
    pub fn logits(&self) -> &GpuTensor {
        &self.logits
    }

    /// Read the final row after the resident forward has drained.
    pub fn read_logits(&self, gpus: &mut Gpus) -> Result<Vec<f32>> {
        gpus.devices[self.owner]
            .download_f32(&self.logits)
            .map_err(|e| e.to_string())
    }
}

impl MeshRunner {
    /// A runner over `mesh` (the topology every request's `Gpus` carries).
    pub fn new(mesh: DeviceMesh) -> Result<Self> {
        let load_id = NEXT_LOAD_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| "engine load ids are exhausted")?;
        Ok(Self {
            mesh,
            plans: None,
            load_id,
            request_id: 0,
            next_op: 1,
            outstanding: Vec::new(),
            unsettled: false,
            quarantined: None,
            records: Vec::new(),
        })
    }

    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// The refusal every request on this load gets, once quarantined.
    pub fn quarantined(&self) -> Option<&str> {
        self.quarantined.as_deref()
    }

    /// Refuse all further work on this load: state moved outside an epoch
    /// (a lane transfer) and was not attested. On a healthy device a new load
    /// clears it; a transfer whose GPU work faulted or quarantined a device
    /// needs a process restart (the daemon exits 75 on its next loop).
    pub fn quarantine(&mut self, gpus: &Gpus, reason: String) {
        let device_dead = gpus.mesh_quarantined()
            || crate::reset_core::gpu_poison().is_some()
            || gpus.devices.iter().any(|gpu| gpu.quarantined().is_some());
        let remedy = if device_dead {
            "process restart required"
        } else {
            "unload/reload required"
        };
        self.quarantined
            .get_or_insert_with(|| format!("engine mesh quarantined; {remedy}: {reason}"));
    }

    /// Record a quarantine `gpus` reports, so it outlives this request's lend.
    fn note_quarantine(&mut self, gpus: &Gpus, error: &str) {
        if gpus.mesh_quarantined() && self.quarantined.is_none() {
            self.quarantined = Some(format!(
                "engine mesh quarantined; process restart required: {error}"
            ));
        }
    }

    /// Start a request on `gpus`: provision a one-owner mesh (a multi-owner
    /// mesh arrives provisioned by its loader), plan the family's program on
    /// first use, allocate the outputs on the output owner.
    pub fn begin(&mut self, family: &dyn MeshFamily, gpus: &mut Gpus) -> Result<MeshRequest> {
        if gpus.mesh.epoch() != self.mesh.epoch() {
            return Err("the request's devices carry a different mesh than the runner".into());
        }
        if let Some(message) = &self.quarantined {
            return Err(message.clone());
        }
        family.admit(gpus)?;
        if gpus.mesh_output_owner().is_none() {
            provision_one_owner(gpus, family.n_layers())?;
        }
        if self.plans.is_none() {
            let placement = BandPlacement::uniform(&self.mesh, family.n_layers())?;
            let (weights, state) = family.manifest();
            let planned = plan_manifest(weights, state, &self.mesh, family.n_layers(), &placement)?;
            let plan = |head, top1| -> Result<SplitPlan> {
                split_program(&family.step_graph(head, top1)?, &planned, &self.mesh)
                    .map_err(|e| e.to_string())
            };
            self.plans = Some([plan(false, false)?, plan(true, false)?, plan(true, true)?]);
        }
        self.request_id = self
            .request_id
            .checked_add(1)
            .ok_or("engine request ids are exhausted")?;
        let owner = gpus
            .mesh_output_owner()
            .ok_or("the mesh has no output owner")?;
        let gpu = &mut gpus.devices[owner];
        gpu.bind_thread().map_err(|e| e.to_string())?;
        let logits = gpu
            .zeros(&[family.vocab_size()], DType::F32)
            .map_err(|e| e.to_string())?;
        let top1 = match gpu.zeros(&[std::mem::size_of::<u32>()], DType::Raw) {
            Ok(top1) => top1,
            Err(error) => {
                let _ = gpu.free_tensor(logits);
                return Err(error.to_string());
            }
        };
        Ok(MeshRequest {
            owner,
            logits,
            top1,
        })
    }

    /// Release a request's outputs once every epoch that writes them drained;
    /// returns the drain verdict. A failed drain leaks them: work in flight
    /// may still write them.
    pub fn end(&mut self, request: MeshRequest, gpus: &mut Gpus) -> Result<()> {
        // ponytail: the two output tensors leak per failed request; reclaim
        // them after the rollback's attested reset if failures become common.
        if let Err(error) = self.settle(gpus) {
            std::mem::forget(request);
            return Err(error);
        }
        let Some(gpu) = gpus.devices.get_mut(request.owner) else {
            std::mem::forget(request);
            return Err("the mesh's devices are gone".into());
        };
        let _ = gpu.free_tensor(request.logits);
        let _ = gpu.free_tensor(request.top1);
        Ok(())
    }

    /// Drain every outstanding epoch with one synchronization of each device.
    /// An empty ticket list is no proof of an idle device after a failed
    /// submission (`unsettled`): that refuses until the reset drains it.
    pub fn settle(&mut self, gpus: &mut Gpus) -> Result<()> {
        if self.unsettled {
            return Err("an epoch failed mid-submission; the device is not drained".into());
        }
        // A quarantined device was never proven idle: the outputs stay leaked.
        if let Some(message) = &self.quarantined {
            return Err(message.clone());
        }
        if self.outstanding.is_empty() {
            return Ok(());
        }
        let result = gpus.drain_mesh_epochs(std::mem::take(&mut self.outstanding));
        if let Err(error) = &result {
            self.note_quarantine(gpus, error);
        } else if let [gpu] = &mut gpus.devices[..] {
            gpu.park_phase_stream_after_drain();
        }
        result
    }

    /// Run the next prompt epoch, of at most `limit` rows where the family's
    /// prompt allows that cut ([`MeshFamily::next_prompt_rows`]); returns its
    /// end and, at the prompt end, the final row's logits.
    pub fn prompt_epoch(
        &mut self,
        request: &MeshRequest,
        family: &mut dyn MeshFamily,
        gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<(usize, Option<Vec<f32>>)> {
        let start = family.position();
        let rows = family.next_prompt_rows(gpus, prompt, limit)?;
        let end = start
            .checked_add(rows)
            .filter(|&end| rows > 0 && end <= prompt.len())
            .ok_or_else(|| format!("prompt epoch of {rows} rows at {start} leaves the prompt"))?;
        let last = end == prompt.len();
        let head = last.then_some(EpochHead {
            logits: &request.logits,
            top1: None,
        });
        self.epoch(
            family,
            gpus,
            &prompt[start..end],
            MeshRoute::Prefill,
            head,
            None,
        )?;
        if last || family.prompt_epoch_drains(end) {
            self.settle(gpus)?;
        }
        family.prompt_rows_done(gpus, prompt, end)?;
        let logits = if last {
            Some(self.read_logits(request, gpus)?)
        } else {
            None
        };
        Ok((end, logits))
    }

    /// One decode epoch of `token`, or with `None` of the device argmax of
    /// the previous row (a device-token family only); returns the token it
    /// ran. With `top1` and `keep` on a device-token family nothing drains:
    /// the next epoch reads this row's argmax on the device
    /// ([`DecodeOut::Device`]). Otherwise the epoch drains and the row's
    /// argmax (`top1`) or the row comes back.
    pub fn decode_epoch(
        &mut self,
        request: &MeshRequest,
        family: &mut dyn MeshFamily,
        gpus: &mut Gpus,
        token: Option<u32>,
        top1: bool,
        keep: bool,
    ) -> Result<(u32, DecodeOut)> {
        let device = token.is_none().then_some(&request.logits);
        if device.is_some() && !family.device_token_decode() {
            return Err("a host-token decode epoch needs its token".into());
        }
        let placeholder = [token.unwrap_or(0)];
        let keep = top1 && keep && family.device_token_decode();
        let head = EpochHead {
            logits: &request.logits,
            top1: (top1 && !keep).then_some(&request.top1),
        };
        self.epoch(
            family,
            gpus,
            &placeholder,
            MeshRoute::Decode,
            Some(head),
            device,
        )?;
        let ran = match token {
            Some(token) => token,
            None => family.decoded_token()?,
        };
        if keep {
            return Ok((ran, DecodeOut::Device));
        }
        self.settle(gpus)?;
        if !top1 {
            return self
                .read_logits(request, gpus)
                .map(|row| (ran, DecodeOut::Logits(row)));
        }
        let bytes = gpus.devices[request.owner]
            .download_raw_bytes(&request.top1)
            .map_err(|e| e.to_string())?;
        let id = bytes
            .get(..4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or("top-1 readback is short")?;
        Ok((ran, DecodeOut::Top1(id)))
    }

    /// Bring a poisoned mesh back after a contained fault: drain every device
    /// and, for a one-owner mesh, provision it again.
    pub fn recover(&mut self, family: &dyn MeshFamily, gpus: &mut Gpus) -> Result<()> {
        self.outstanding.clear();
        if let Err(error) = gpus.drain_mesh_edges() {
            self.note_quarantine(gpus, &error);
            return Err(error);
        }
        self.unsettled = false;
        if gpus.devices.len() != 1 {
            return Err("a multi-owner mesh is recovered by its loader".into());
        }
        gpus.devices[0].park_phase_stream_after_drain();
        provision_one_owner(gpus, family.n_layers())
    }

    /// The attested rollback of a request: drain every device, reset every
    /// owner's state through the family's bindings, synchronize. A poisoned
    /// one-owner mesh is recovered first.
    pub fn reset(&mut self, family: &mut dyn MeshFamily, gpus: &mut Gpus) -> Result<()> {
        if !gpus.mesh_healthy() {
            self.recover(&*family, gpus)?;
        }
        // The reset drains every device and retires every outstanding epoch.
        self.outstanding.clear();
        let epoch = self.lifecycle_epoch(&*family, gpus);
        let input = EpochInput {
            tokens: &[],
            route: MeshRoute::Prefill,
            route_rows: 0,
            head: None,
            device_token: None,
            edge_epochs: edge_epochs(gpus)?,
            lanes: None,
        };
        let result = family.with_bindings(input, &mut |bindings| gpus.reset_mesh(bindings, &epoch));
        match &result {
            Ok(()) => {
                self.unsettled = false;
                if let [gpu] = &mut gpus.devices[..] {
                    gpu.park_phase_stream_after_drain();
                }
            }
            Err(error) => self.note_quarantine(gpus, error),
        }
        for gpu in gpus.devices.iter_mut() {
            gpu.invalidate_graph_state();
            gpu.replay.invalidate_replay_observation_window();
        }
        result
    }

    fn lifecycle_epoch(&self, family: &dyn MeshFamily, gpus: &Gpus) -> ForwardEpoch {
        ForwardEpoch {
            mesh_epoch: gpus.mesh.epoch(),
            load_id: self.load_id,
            request_id: self.request_id,
            op_id: self.next_op,
            route: MeshRoute::Prefill,
            start_position: family.position(),
            actual_rows: 0,
            route_rows: 0,
            policy_id: family.policy_id(),
        }
    }

    /// Submit one epoch; it stays outstanding until [`Self::settle`].
    fn epoch(
        &mut self,
        family: &mut dyn MeshFamily,
        gpus: &mut Gpus,
        tokens: &[u32],
        route: MeshRoute,
        head: Option<EpochHead<'_>>,
        device_token: Option<&GpuTensor>,
    ) -> Result<()> {
        let route_rows = family.prepare_epoch(gpus, route, tokens.len())?;
        let mode = match head {
            None => MODE_TRUNK,
            Some(EpochHead { top1: None, .. }) => MODE_LOGITS,
            Some(_) => MODE_TOP1,
        };
        let op_id = self.next_op;
        self.next_op = op_id
            .checked_add(1)
            .ok_or("mesh operation ids are exhausted")?;
        let epoch = ForwardEpoch {
            mesh_epoch: gpus.mesh.epoch(),
            load_id: self.load_id,
            request_id: self.request_id,
            op_id,
            route,
            start_position: family.position(),
            actual_rows: tokens.len(),
            route_rows,
            policy_id: family.policy_id(),
        };
        let plan = &self.plans.as_ref().ok_or("the request did not begin")?[mode];
        let input = EpochInput {
            tokens,
            route,
            route_rows,
            head,
            device_token,
            edge_epochs: edge_epochs(gpus)?,
            lanes: None,
        };
        // A submission may enqueue work and then fail before its ticket exists.
        self.unsettled = true;
        let outstanding = &mut self.outstanding;
        family.with_bindings(input, &mut |bindings| {
            outstanding.push(gpus.submit_mesh_epoch(plan, &epoch, bindings)?);
            Ok(())
        })?;
        self.unsettled = false;
        Ok(())
    }

    fn read_logits(&mut self, request: &MeshRequest, gpus: &mut Gpus) -> Result<Vec<f32>> {
        self.settle(gpus)?;
        gpus.devices[request.owner]
            .download_f32(&request.logits)
            .map_err(|e| e.to_string())
    }
}

/// Transport epochs of `gpus`' band boundaries in logical band order.
fn edge_epochs(gpus: &Gpus) -> Result<Vec<u64>> {
    (0..gpus.devices.len().saturating_sub(1))
        .map(|src| {
            gpus.mesh_edge_epoch(EdgeId {
                src_device: src,
                dst_device: src + 1,
            })
            .ok_or_else(|| format!("band boundary {src}->{} has no transport lease", src + 1))
        })
        .collect()
}

/// No transport edges need a stream. The selected operation acquires one if required.
fn provision_one_owner(gpus: &mut Gpus, n_layers: usize) -> Result<()> {
    if gpus.devices.len() != 1 || gpus.mesh.n_devices() != 1 {
        return Err("only a one-device mesh is provisioned by the engine".into());
    }
    let gpu = &mut gpus.devices[0];
    gpu.bind_thread().map_err(|e| e.to_string())?;
    let admitted = AdmittedMesh {
        mesh: gpus.mesh.clone(),
        ranks: vec![AdmittedRank {
            logical: 0,
            device_ordinal: gpu.device_id,
            pci_bus_id: None,
            arch: gpu.arch.clone(),
        }],
        edges: Vec::new(),
        family: "engine".into(),
        numerical_policy: "one-owner".into(),
    };
    let placement = BandPlacement::uniform(&gpus.mesh, n_layers)?;
    // No edge or TP group exists; the capacity only has to be valid.
    gpus.provision_mesh_edges(&admitted, &placement, 16)
}

/// [`MeshLanes::mark_for`] of a dense-KV family that keeps only its resident
/// turn's start (`turn_start`, the reused prefix of the turn's prompt): a
/// park of the request that ran `ran` rewinds there. `None` on a cold turn
/// (start 0) or a start not inside `ran`.
pub fn dense_turn_mark(turn_start: usize, ran: &[u32]) -> Option<usize> {
    (turn_start > 0 && turn_start < ran.len()).then_some(turn_start)
}

/// Declarative whole-trunk step graph for a KV-only transformer (`Embed`,
/// `n_layers` x (`Attend` + `ffn`), optional `Project` and `Argmax`). Shared
/// by one-owner families: LLaMA, Qwen2 and dots-ocr (`GatedMlp`), Maple
/// (`Moe`).
#[allow(clippy::too_many_arguments)]
pub fn dense_kv_step_graph(
    label: &str,
    n_layers: usize,
    dim: usize,
    kv_dim: usize,
    vocab_size: usize,
    ffn: hipfire_dispatch::pipeline::step_graph::OpKind,
    head: bool,
    top1: bool,
) -> Result<StepGraph> {
    use hipfire_dispatch::pipeline::step_graph::{
        OpDecl, OpKind, ResourceClass, ResourceDecl, SplitRule, StateClass,
    };
    if n_layers == 0 {
        return Err(format!("{label} step graph: 0 layers"));
    }
    if top1 && !head {
        return Err(format!(
            "{label} step graph: top-1 rows require the LM head"
        ));
    }
    let error = |e| format!("{label} step graph: {e}");
    let mut graph = StepGraph::new();
    let mut resource = |class: ResourceClass, shape: &[usize]| {
        graph
            .add_resource(ResourceDecl {
                class,
                shape: shape.to_vec(),
                alias: None,
            })
            .map_err(error)
    };
    let x = resource(ResourceClass::Activation, &[dim])?;
    let tokens = resource(ResourceClass::Input, &[1])?;
    let logits = resource(ResourceClass::Output, &[vocab_size])?;
    let top1_rows = resource(ResourceClass::Output, &[1])?;
    let mut kv = Vec::with_capacity(n_layers);
    for layer in 0..n_layers {
        kv.push(resource(
            ResourceClass::State {
                class: StateClass::Kv,
                layer,
            },
            &[kv_dim],
        )?);
    }
    let mut ops = Vec::with_capacity(1 + n_layers * 2 + 2);
    let mut op = |kind, layer, reads: Vec<_>, writes: Vec<_>| {
        ops.push(OpDecl {
            kind,
            layer: Some(layer),
            rule: SplitRule::Opaque,
            reads,
            writes,
        })
    };
    op(OpKind::Embed, 0, vec![tokens], vec![x]);
    for (layer, &layer_kv) in kv.iter().enumerate() {
        op(OpKind::Attend, layer, vec![x, layer_kv], vec![x, layer_kv]);
        op(ffn, layer, vec![x], vec![x]);
    }
    if head {
        op(OpKind::Project, n_layers - 1, vec![x], vec![logits]);
        if top1 {
            op(OpKind::Argmax, n_layers - 1, vec![logits], vec![top1_rows]);
        }
    }
    for decl in ops {
        graph.add_op(decl).map_err(error)?;
    }
    Ok(graph)
}

#[cfg(test)]
mod dense_kv_graph_tests {
    use super::{dense_kv_step_graph, dense_turn_mark};
    use hipfire_dispatch::pipeline::step_graph::OpKind::GatedMlp;

    #[test]
    fn dense_turn_mark_is_the_turn_start_inside_ran() {
        let ran = [1, 2, 3, 4, 5];
        assert_eq!(dense_turn_mark(3, &ran), Some(3));
        assert_eq!(dense_turn_mark(0, &ran), None);
        assert_eq!(dense_turn_mark(5, &ran), None);
        assert_eq!(dense_turn_mark(4, &ran[..3]), None);
    }

    #[test]
    fn cut_sensitive_families_keep_their_schedule_without_adaptation() {
        use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
        assert_eq!(super::adaptive_prompt_limit_for(8, 220, Off), 8);
        for (target, mode) in [(0, Off), (220, Greedy), (220, GreedySeeded)] {
            assert_eq!(
                super::adaptive_prompt_limit_for(8, target, mode),
                usize::MAX
            );
        }
    }

    #[test]
    fn dense_kv_step_graph_rejects_zero_layers_and_headless_top1() {
        assert!(dense_kv_step_graph("test", 0, 128, 64, 1000, GatedMlp, true, false).is_err());
        assert!(dense_kv_step_graph("test", 2, 128, 64, 1000, GatedMlp, false, true).is_err());
    }

    #[test]
    fn dense_kv_step_graph_op_counts_match_head_and_top1_flags() {
        let graph =
            |head, top1| dense_kv_step_graph("test", 3, 128, 64, 1000, GatedMlp, head, top1);
        assert_eq!(graph(false, false).unwrap().ops().len(), 1 + 3 * 2);
        assert_eq!(graph(true, false).unwrap().ops().len(), 1 + 3 * 2 + 1);
        assert_eq!(graph(true, true).unwrap().ops().len(), 1 + 3 * 2 + 2);
    }
}
