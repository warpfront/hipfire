// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Batched verify transaction over the Inkling-2-Mini target: a ticket, its
//! per-row exact verify, `publish_prefix`, `abort`, `shrink_last`
//! (`DESIGN.md` §4, slice A5; veto rules 1 and 2). N = 1..=[`MAX_WINDOW_ROWS`].
//!
//! **Arithmetic.** Two row engines, both bit-equal to the shipped one-row C1
//! forward ([`forward_prefill_gpu_taps`] / [`forward_prefill_gpu`] at one row:
//! the eager blocked decode) row by row.
//!
//! * The legacy engine ([`VerifyWindow::set_sites`] `None`, the default) runs
//!   N C1 calls, one after another in causal order: exact by construction, slow
//!   (window ~ N x C1).
//! * The interleaved engine (`Some(`[`WindowSites`]`)`, slice B3,
//!   [`forward_window_rows`]) runs the 48 visits once over all N rows: the
//!   row-batched glue is row-exact, attention is the per-row decode attention
//!   in position order, and each site (dense projections, routed experts, LM
//!   head) is either the per-row C1 call or an exact N-row tile that reads each
//!   weight once. Every site is verified against the C1 rows under the same
//!   oracle (`tests/verify_window_hw.rs`, `INKLING2_WINDOW_SITES`).
//!
//! **State.** The rows write the live cache in place: a full-attention visit
//! appends at slots `P..P+N` (unreachable until the cursors advance), an SWA
//! ring overwrites the slots of positions `P+i-ring`, and every visit's conv
//! history shifts. [`VerifyWindow::prepare`] therefore journals, before the
//! first row, everything a row can destroy: the conv histories of all 48 visits
//! (bank slot 0) and the K/V bytes of every live ring slot a row will overwrite
//! (one hipcc kernel across all visits and planes), plus the old position tags
//! of the slots written (host). The intermediate conv histories are journalled
//! by the ticket's [`PrefixEncoding`], chosen at [`VerifyWindow::enqueue`]:
//! `Snapshots` (snapshot `j` = the state after `j` rows, one per row) or, on the
//! interleaved engine with an 8-row arena (`Raw8`, admitted by
//! [`VerifyWindow::raw8_refusal`]), the four raw conv producer rows of every
//! visit, kept in the bank past slot 0 and rebuilt into history `k` by one
//! hipcc gather at resolution. [`VerifyWindow::enqueue`] then puts the host
//! cursors (`seq_pos`, every `visit_cap`, the tags) back to the entry values:
//! while the ticket is open the committed prefix is `[0, P)` and the logical
//! target of the outstanding verify is `P + N`. The state flag
//! [`Inkling2GpuState::verify_open`] refuses every ordinary forward and reset
//! until the ticket resolves; the dirty device slots are never read.
//!
//! **Resolution.** [`VerifyWindow::publish_prefix`] keeps rows `0..keep`:
//! it restores the conv history of `keep` rows (a snapshot copy, or the `Raw8`
//! gather from the entry history and the raw rows: `keep = 0` is always the
//! entry copy) and the ring slots of the rejected rows (one kernel), then
//! advances the cursors and tags to `P + keep`. The kept
//! rows' K/V are already in place, so publication copies no K/V.
//! [`VerifyWindow::abort`] (before publication) is the same restore at
//! `keep = 0`. The journal outlives publication until [`VerifyWindow::finalize`]
//! or the next [`VerifyWindow::prepare`]: [`VerifyWindow::shrink_last`] takes a
//! published window back to any shorter exact prefix (a terminal trim), any
//! number of times, always from the entry journal. The state stays
//! `verify_open` through that period; call `finalize` before an ordinary
//! forward.
//!
//! Latent scratch (the per-call pass banks, the prefill scratch, the FA2
//! partials, the pool) is row-local and written before read; the oracle poisons
//! all of it between steps.

mod kernels;

use crate::arch_model::Inkling2Bundle;
use crate::decode_replay::pm4_dev_opt_in;
use crate::decode_serve::{
    enable_window_tape, restore_decode_serve, take_decode_serve, DecodeServe,
};
use crate::dspark_body::TAP_ROW;
use crate::gpu::{Inkling2GpuState, INKLING2_Q8_ROW_BYTES};
use crate::gpu_prefill::head_faults;
use crate::gpu_prefill::{
    admit_window8, enqueue_window_body, plan_window8, plant_head_decoys, prefill_supported,
    stage_window8, window_picks_postlude, WindowAdmission, WindowArena8, WindowDense, WindowPlan8,
    WindowPlanError, WindowRefusal, WINDOW_ROWS,
};
use crate::gpu_prefill::{
    forward_prefill_gpu, forward_prefill_gpu_taps, forward_window_rows, raw8_admission,
    raw8_stream_offset_bytes, PrefillLogits, WindowHead, WindowHeadBuf, WindowJournal, WindowSites,
    RAW8_ROWS,
};
use crate::window_replay::{
    PrebodyDecline, WindowExecOutcome, WindowFailure, WindowKey, WindowKind, WindowOwner,
    WindowProof, WindowStats,
};
use kernels::JournalTables;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// Identity of each [`VerifyWindow`] (a lease names its window, never a device
/// address).
static NEXT_WINDOW_UID: AtomicU64 = AtomicU64::new(1);

/// Widest window the transaction (and its journal arena) serves.
pub const MAX_WINDOW_ROWS: usize = 8;

/// What [`VerifyWindow::enqueue`] reads back from each row's head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadOut {
    /// Greedy: one pick per row, `WindowRows::picks`. On the interleaved engine
    /// the picks are one device strided argmax over each row's real
    /// vocabulary (the law of `llama::argmax`) read back as `N * 4` bytes; no
    /// logits leave the device. The legacy engine takes the host argmax of each
    /// row's downloaded logits.
    Picks,
    /// Diagnostic: the unpadded post-softcap logits of every row downloaded to
    /// the host, plus the host argmax of each (the oracle's view of the head).
    AllLogits,
    /// Sampled: no argmax and no download. On the interleaved engine the
    /// logits stay resident and `WindowRows::lease` names them; rows are read
    /// on demand with [`VerifyWindow::read_logit_row`], only while the ticket
    /// is enqueued. The legacy engine (which keeps no resident rows) behaves
    /// as `AllLogits` and returns no lease.
    RowsOnDemand,
    /// No head: state and taps only.
    None,
}

/// The rows of one enqueued window.
#[derive(Debug, Default)]
pub struct WindowRows {
    /// Greedy pick after each row (`Picks`, `AllLogits`).
    pub picks: Vec<u32>,
    /// Unpadded logits of each row (`AllLogits`, and `RowsOnDemand` on the
    /// legacy engine).
    pub logits: Vec<Vec<f32>>,
    /// The resident rows of a `RowsOnDemand` window ([`WindowLease`]).
    pub lease: Option<WindowLease>,
}

/// Names the resident logit rows of one enqueued window: its [`VerifyWindow`],
/// ticket, start position and width. It carries no device address and grants
/// nothing by itself: [`VerifyWindow::read_logit_row`] honours it only while
/// that window's ticket is still enqueued (refused after publish, abort, trim,
/// replacement, reset or free).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowLease {
    window: u64,
    ticket: u64,
    start: usize,
    rows: usize,
}

impl WindowLease {
    /// A lease naming `rows` rows of ticket `ticket` of window `window`
    /// starting at `start`. Only [`VerifyWindow`] can honour one; forged leases
    /// are refused as stale (the forwards that keep their own rows, e.g. test
    /// doubles, make theirs here).
    pub fn new(window: u64, ticket: u64, start: usize, rows: usize) -> Self {
        Self {
            window,
            ticket,
            start,
            rows,
        }
    }

    /// The window's start position `P`.
    pub fn start(&self) -> usize {
        self.start
    }

    /// Rows of the window.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Identity of the issuing window.
    pub fn window(&self) -> u64 {
        self.window
    }

    /// Identity of the ticket.
    pub fn ticket(&self) -> u64 {
        self.ticket
    }
}

/// Handle of the open window: `(position, ids)` plus a generation that stales
/// every older handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    id: u64,
    position: usize,
    ids: Vec<u32>,
}

impl Ticket {
    /// The committed prefix length `P` the window starts at.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The window's input ids `[seed, d0, ..]`; row `i` is forwarded at `P + i`.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Journalled, no row run.
    Prepared,
    /// All rows run, rejected rows not yet resolved.
    Enqueued,
    /// Rows `0..keep` are the committed prefix; the journal is retained.
    Published { keep: usize },
}

/// How a ticket's conv prefix histories are journalled (chosen at
/// [`VerifyWindow::enqueue`], before the first body write, and kept for the
/// ticket's whole life: the two encodings are never mixed in one ticket).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixEncoding {
    /// Journal slot `j` = the history after `j` rows (the legacy engine, and
    /// the interleaved engine with 7 copies + 7 shifts per visit).
    Snapshots,
    /// The four raw conv producer rows of every visit are the journal
    /// (`[visit][stream][8][width]` in the bank past slot 0); `restore_conv(k)`
    /// is one hipcc gather from the entry history and those rows.
    Raw8,
}

/// Which encoding a window may choose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixPolicy {
    /// `Raw8` whenever it is admitted ([`VerifyWindow::raw8_refusal`]) and the
    /// interleaved engine runs a multi-row window; else `Snapshots`.
    Auto,
    /// Always `Snapshots`.
    Snapshots,
}

/// Test-only fault seam: a planted mechanism fault in the journal restore
/// (`WINDOW-TAPE-VERDICT.md` B5). Never set by a product path; the default is
/// no fault and the kernels then take their unfaulted branches.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowFault {
    /// `Raw8` restore to `k + 1` rows.
    RawRestoreKPlus1,
    /// `Raw8` restore to `k - 1` rows.
    RawRestoreKMinus1,
    /// `Raw8` restore from the latest live history instead of the entry
    /// history, from a ticket's second restore on.
    RawBaseLive,
    /// `Raw8` restore with the K and V raw streams swapped.
    RawSwapKV,
    /// `Raw8` restore with the attention-out and MoE raw streams swapped.
    RawSwapAttnMoe,
    /// `Raw8` restore from the raw rows of visit `v + 1`.
    RawNextVisit,
    /// The raw rows are overwritten right after `publish_prefix`.
    RawBankOverwrittenAfterPublish,
    /// The KV undo restore skips this visit.
    KvUndoSkipVisit(usize),
    /// The KV undo restore also puts back the last kept row.
    KvUndoRestoresKeptRow,
}

/// Which row engine ran (or is running) a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowRoute {
    /// The existing eager window (`forward_window_rows`, or the legacy N x C1 engine).
    Eager,
    /// The frozen window body (`gpu_prefill::enqueue_window_body`) on the load's window arena.
    Frozen,
}

/// What [`VerifyWindow::enqueue`] did with the last window: the route it ran on and, when the
/// frozen body was enabled but the window took the eager route, why (a typed clean pre-body
/// decline).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowRouteReport {
    pub route: WindowRoute,
    pub declined: Option<WindowRefusal>,
    /// What the retained window executor did with the window (`None`: the window did not
    /// reach it, either because the tape is off or the window was declined before it).
    pub tape: Option<TapeOutcome>,
}

/// The retained window executor's verdict on a window of the frozen route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TapeOutcome {
    /// The window ran (warm, a recording, or one checked submission).
    Ran(WindowKind),
    /// The executor declined before any effect: the eager window took the ticket.
    Declined(PrebodyDecline),
}

/// Cumulative counters of the windows the opt-in tape did not take, per load.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TapeCounters {
    /// Windows that are not the full eight rows (the narrow copy windows): eager by design.
    pub narrow: u64,
    /// Every other decline before the executor ran the window (admission, the plan, the
    /// executor's own pre-body checks).
    pub declines: u64,
    /// The reason of the last of those.
    pub last_decline: Option<String>,
}

/// Served-route evidence of one load's window tape: the opt-in state, the executor's own
/// counters and the declines of [`TapeCounters`].
#[derive(Clone, Debug)]
pub struct WindowTapeReport {
    /// The tape is armed on this load: full windows run through the retained executor.
    pub on: bool,
    /// The load opted in but the executor is not armed yet: the daemon enables the retained
    /// controller after the load, so the PM4 transport is admitted at the first window.
    pub pending: bool,
    /// Why the opt-in was refused (`on` is `false`).
    pub refused: Option<String>,
    pub counters: TapeCounters,
    pub exec: WindowStats,
}

impl WindowTapeReport {
    /// The proof fields of one turn: `window_tape=on|off|refused(..)` and, when on, the
    /// executor's counters since `before` (the report taken at the turn's start).
    pub fn proof_since(&self, before: Option<&Self>) -> String {
        if let Some(why) = &self.refused {
            return format!("window_tape=refused({why})");
        }
        if !self.on {
            return if self.pending {
                "window_tape=pending".into()
            } else {
                "window_tape=off".into()
            };
        }
        let (e0, c0) = before.map_or_else(
            || (WindowStats::default(), TapeCounters::default()),
            |b| (b.exec.clone(), b.counters.clone()),
        );
        let e1 = &self.exec;
        format!(
            "window_tape=on warm={} record={} hits={} misses={} failures={} tape_declines={} narrow={} declines={} last_decline={:?}",
            e1.warm_windows - e0.warm_windows,
            e1.record_windows - e0.record_windows,
            e1.hits - e0.hits,
            e1.misses - e0.misses,
            e1.failures - e0.failures,
            e1.tape_declines - e0.tape_declines,
            self.counters.narrow - c0.narrow,
            self.counters.declines - c0.declines,
            self.counters.last_decline
        )
    }
}

/// The opt-in frozen window engine of a load (slice 1A): the arena, lent exclusively to the
/// ticket that runs on it (`None` while lent), whether windows are routed to it, and whether
/// its full windows run through the retained window executor ([`VerifyWindow::enable_tape`]).
struct FrozenEngine {
    arena: Option<WindowArena8>,
    active: bool,
    tape: TapeState,
}

/// Where a load's opt-in to the retained window executor stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TapeState {
    /// Not requested: every frozen window (if the 1A route is on at all) runs straight on HIP.
    Off,
    /// Requested at load; the PM4 transport is admitted at the first window.
    Pending,
    /// Armed: full windows run through the executor.
    Armed,
}

/// How a frozen window is driven.
enum FrozenDrive<'a> {
    /// Stage and body straight on HIP (slice 1A).
    Direct,
    /// Through the load's retained window executor.
    Tape(&'a mut DecodeServe),
}

/// How one window ended on the frozen route.
enum FrozenRun {
    /// The window ran; `Some` names what the executor did.
    Ran(Option<WindowKind>),
    /// Declined before anything ran (the eager window takes the ticket).
    Declined(WindowRefusal),
    /// The retained executor declined before any effect (the eager window takes the ticket).
    TapeDeclined(PrebodyDecline),
    /// The executor failed the window after its stage began: never re-forwarded.
    Failed(WindowFailure),
}

/// The retained key of a window: the frozen body's contribution, the arena's load generation
/// and layout fingerprint, and the owner the Gpu presents now.
fn window_key(arena: &WindowArena8, plan: &WindowPlan8, gpu: &Gpu) -> WindowKey {
    let k = plan.key;
    WindowKey {
        load_generation: arena.generation(),
        layout_epoch: arena.layout_fingerprint(),
        owner: WindowOwner::of(gpu),
        schedule: k.schedule,
        capacity: k.capacity,
        recipe: k.recipe,
        n: k.n,
        sites_bits: k.sites_bits,
        bucket: (k.bucket_lo, k.bucket_hi),
        taps: k.taps,
    }
}

struct Open {
    id: u64,
    position: usize,
    rows: usize,
    phase: Phase,
    /// `[visit][row]`: the tag of the slot row `row` writes, as of entry.
    old_tags: Vec<Vec<u32>>,
    /// Conv journal encoding; `Snapshots` until [`VerifyWindow::enqueue`] picks.
    enc: PrefixEncoding,
    /// Conv restores done so far (a repeated shrink must still read the entry
    /// history and the raw rows, never the live history).
    restores: usize,
    /// The head left this window's logits resident for on-demand row reads
    /// ([`HeadOut::RowsOnDemand`]).
    resident: bool,
    /// The row engine that ran this window (set at [`VerifyWindow::enqueue`]).
    route: WindowRoute,
}

/// The stable journal arena and the open ticket of one load's verify window.
pub struct VerifyWindow {
    max_rows: usize,
    n_visit: usize,
    /// Bytes of one ring row of one plane.
    row_bytes: usize,
    /// Bytes of one visit's conv history.
    conv_bytes: usize,
    /// `[max_rows][n_visit][conv_bytes]`: slot 0 = the entry history; the
    /// `Snapshots` encoding keeps history `j` in slot `j`, `Raw8` keeps the raw
    /// rows past slot 0.
    conv_bank: GpuTensor,
    /// `[n_visit][2 * planes][max_rows][row_bytes]`: the K (planes
    /// `0..planes`) and V bytes of the ring slot row `i` overwrites.
    undo: GpuTensor,
    /// The load-owned immutable descriptor table of the journal kernels.
    tables: JournalTables,
    /// `None`: `Raw8` is admitted; `Some(reason)`: refused (B4).
    raw8_refusal: Option<String>,
    policy: PrefixPolicy,
    fault: Option<WindowFault>,
    next_id: u64,
    open: Option<Open>,
    /// `None`: the legacy window (N shipped one-row C1 calls, row after row).
    /// `Some`: the interleaved window ([`forward_window_rows`]) with these
    /// sites on the exact N-row tile and the others per-row C1.
    sites: Option<WindowSites>,
    /// Resident head: `[max_rows, Vpad]` logits and the device picks, written by
    /// the interleaved engine's head (allocated once, no per-window logits).
    head: WindowHeadBuf,
    /// Identity of this window in a [`WindowLease`].
    uid: u64,
    /// The opt-in frozen window engine ([`Self::enable_frozen`]); `None` by default.
    frozen: Option<FrozenEngine>,
    /// The failure the retained executor reported for the window that just ended in an
    /// error, for [`Self::enqueue`] to classify (never both rolled back and re-forwarded).
    tape_failure: Option<WindowFailure>,
    /// Declines of the windows the opt-in tape did not take.
    tape_counters: TapeCounters,
    /// Why the tape opt-in was refused on this load.
    tape_refusal: Option<String>,
    /// The route of the last enqueued window.
    last_route: Option<WindowRouteReport>,
}

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("inkling2 verify window: {what}: {e:?}"))
}

impl VerifyWindow {
    /// The journal arena for windows of up to `max_rows` rows
    /// (`1..=`[`MAX_WINDOW_ROWS`]) on this load.
    pub fn new(bundle: &Inkling2Bundle, gpu: &mut Gpu, max_rows: usize) -> Result<Self, String> {
        let gs = bundle
            .gpu_state
            .as_ref()
            .ok_or("inkling2 verify window: no gpu state")?;
        Self::on_state(&bundle.config, gs, gpu, max_rows)
    }

    /// [`Self::new`] over the state `gs` of a load of `cfg`: the journal
    /// tables name the buffers of `gs` (the resident state or one lane's).
    fn on_state(
        cfg: &crate::config::Inkling2Config,
        gs: &Inkling2GpuState,
        gpu: &mut Gpu,
        max_rows: usize,
    ) -> Result<Self, String> {
        if max_rows == 0 || max_rows > MAX_WINDOW_ROWS {
            return Err(format!(
                "inkling2 verify window: {max_rows} rows outside 1..={MAX_WINDOW_ROWS}"
            ));
        }
        let n_visit = gs.conv.len();
        let (planes, row_bytes) = if gs.kv_codec.is_q8() {
            (1, INKLING2_Q8_ROW_BYTES)
        } else {
            (cfg.n_head_kv, cfg.head_dim * 2)
        };
        // The logical size: a state allocated after the load can take pooled
        // buffers larger than the history they hold.
        let conv_bytes = gs.conv.first().map_or(0, GpuTensor::byte_size);
        if n_visit == 0
            || conv_bytes == 0
            || gs
                .conv
                .iter()
                .any(|c| c.byte_size() != conv_bytes || c.buf.size() < conv_bytes)
        {
            return Err("inkling2 verify window: unexpected conv layout".into());
        }
        if row_bytes % 4 != 0 {
            return Err(format!(
                "inkling2 verify window: ring row of {row_bytes} B is not word sized"
            ));
        }
        let bank_bytes = max_rows * n_visit * conv_bytes;
        let raw8_refusal = raw8_admission(
            max_rows,
            n_visit,
            conv_bytes,
            bank_bytes,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_embd,
        )
        .err();
        kernels::ensure(gpu)?;
        let conv_bank = hip(
            gpu.alloc_tensor(&[bank_bytes], DType::Raw),
            "alloc conv bank",
        )?;
        let undo =
            match gpu.alloc_tensor(&[n_visit * 2 * planes * max_rows * row_bytes], DType::Raw) {
                Ok(t) => t,
                Err(e) => {
                    let _ = gpu.free_tensor(conv_bank);
                    return Err(format!("inkling2 verify window: alloc undo: {e:?}"));
                }
            };
        let head = match WindowHeadBuf::new(gpu, max_rows, cfg.vocab_size, cfg.unpadded_vocab_size)
        {
            Ok(h) => h,
            Err(e) => {
                let _ = gpu.free_tensor(conv_bank);
                let _ = gpu.free_tensor(undo);
                return Err(e);
            }
        };
        let tables = match JournalTables::build(gpu, gs, planes) {
            Ok(t) => t,
            Err(e) => {
                head.free(gpu);
                let _ = gpu.free_tensor(conv_bank);
                let _ = gpu.free_tensor(undo);
                return Err(e);
            }
        };
        Ok(Self {
            max_rows,
            n_visit,
            row_bytes,
            conv_bytes,
            conv_bank,
            undo,
            tables,
            raw8_refusal,
            policy: PrefixPolicy::Auto,
            fault: None,
            next_id: 1,
            open: None,
            sites: None,
            head,
            uid: NEXT_WINDOW_UID.fetch_add(1, Ordering::Relaxed),
            frozen: None,
            tape_failure: None,
            tape_counters: TapeCounters::default(),
            tape_refusal: None,
            last_route: None,
        })
    }

    /// Device bytes the arena holds.
    pub fn bytes(&self) -> u64 {
        (self.conv_bank.buf.size() + self.undo.buf.size() + self.tables.bytes()) as u64
            + self.head.bytes()
            + self
                .frozen
                .as_ref()
                .and_then(|f| f.arena.as_ref())
                .map_or(0, WindowArena8::bytes)
    }

    /// Why the `Raw8` conv journal is not admitted on this arena (B4: built
    /// with `max_rows != 8`, a conv layout or stream widths the layout does not
    /// bake, or a bank the payload does not fit), `None` when it is.
    pub fn raw8_refusal(&self) -> Option<&str> {
        self.raw8_refusal.as_deref()
    }

    /// Which conv journal encoding later windows may choose (default
    /// [`PrefixPolicy::Auto`]). Takes effect at the next [`Self::enqueue`].
    pub fn set_prefix_policy(&mut self, policy: PrefixPolicy) {
        self.policy = policy;
    }

    /// The conv journal policy in force.
    pub fn prefix_policy(&self) -> PrefixPolicy {
        self.policy
    }

    /// The conv journal encoding of the open ticket, once it is enqueued
    /// (`Snapshots` before that); `None` without a ticket.
    pub fn prefix_encoding(&self) -> Option<PrefixEncoding> {
        self.open.as_ref().map(|o| o.enc)
    }

    /// Plant (or clear) a mechanism fault in the journal restore. Test seam:
    /// no product path calls it.
    #[doc(hidden)]
    pub fn set_fault(&mut self, fault: Option<WindowFault>) {
        self.fault = fault;
    }

    /// The encoding the next enqueue of an `n`-row window uses: `Raw8` only on
    /// the interleaved engine (the legacy engine snapshots row by row), when
    /// admitted and not forced off, for a multi-row window (a one-row window has
    /// no intermediate history to journal).
    fn choose_encoding(&self, n: usize) -> PrefixEncoding {
        if self.sites.is_some()
            && self.policy == PrefixPolicy::Auto
            && self.raw8_refusal.is_none()
            && n > 1
        {
            PrefixEncoding::Raw8
        } else {
            PrefixEncoding::Snapshots
        }
    }

    /// Identity of this window in the leases it issues.
    pub fn uid(&self) -> u64 {
        self.uid
    }

    /// Row `row` of an enqueued [`HeadOut::RowsOnDemand`] window's logits
    /// (`unpadded vocab` floats, replacing `host`): one device-to-host copy of
    /// that row only. Valid only while the lease's ticket is the open ticket
    /// and still `Enqueued`: after publish, abort, trim, finalize, a newer
    /// ticket, reset or a forged lease the call is refused and `host` is left
    /// as it was.
    pub fn read_logit_row(
        &self,
        gpu: &Gpu,
        lease: &WindowLease,
        row: usize,
        host: &mut Vec<f32>,
    ) -> Result<(), String> {
        let open = self
            .open
            .as_ref()
            .ok_or("inkling2 verify window: logit row of a window that is no longer open")?;
        if lease.window != self.uid
            || lease.ticket != open.id
            || lease.start != open.position
            || lease.rows != open.rows
        {
            return Err("inkling2 verify window: stale logit-row lease".into());
        }
        if open.phase != Phase::Enqueued && !head_faults::is(head_faults::LEASE_AFTER_PUBLISH) {
            return Err(format!(
                "inkling2 verify window: resident logits are readable only while the ticket is enqueued (now {:?})",
                open.phase
            ));
        }
        if !open.resident {
            return Err("inkling2 verify window: this window kept no resident logits".into());
        }
        if row >= open.rows {
            return Err(format!(
                "inkling2 verify window: logit row {row} of a {}-row window",
                open.rows
            ));
        }
        let row = if head_faults::is(head_faults::ROW_OFF_BY_ONE) {
            (row + 1) % open.rows
        } else {
            row
        };
        self.head_of(open.route).read_row(gpu, row, host)
    }

    /// Select the row engine: `None` runs N shipped one-row C1 calls
    /// (the A5 window); `Some(sites)` runs the visit-interleaved window with
    /// each named site on its exact N-row tile and every other site per-row C1.
    /// Takes effect at the next [`Self::enqueue`].
    pub fn set_sites(&mut self, sites: Option<WindowSites>) {
        self.sites = sites;
    }

    /// The row engine in force.
    pub fn sites(&self) -> Option<WindowSites> {
        self.sites
    }

    /// The resident head of the route that ran a window.
    fn head_of(&self, route: WindowRoute) -> &WindowHeadBuf {
        match (route, self.frozen.as_ref().and_then(|f| f.arena.as_ref())) {
            (WindowRoute::Frozen, Some(a)) => a.head(),
            _ => &self.head,
        }
    }

    /// Opt in to the frozen window body (slice 1A): allocate the load's [`WindowArena8`], bind
    /// the dense tile `dense` and prime the shared scratch at the N-row extents. From then on
    /// an 8-row window of sites `all` with a head, the `Raw8` journal and the exact gfx1201
    /// runs the frozen body; every other window keeps the existing eager route
    /// ([`Self::last_route`] says why). Disabled by default. Refused (typed, nothing
    /// allocated) when a ticket is outstanding, the journal arena was not built with 8 rows or
    /// does not admit `Raw8` (B4), or the load cannot run the frozen body.
    pub fn enable_frozen(
        &mut self,
        bundle: &Inkling2Bundle,
        gpu: &mut Gpu,
        dense: WindowDense,
    ) -> Result<(), WindowRefusal> {
        if self.open.is_some() {
            return Err(WindowRefusal::Capacity("a ticket is outstanding".into()));
        }
        if self.max_rows != WINDOW_ROWS {
            return Err(WindowRefusal::Rows {
                rows: self.max_rows,
            });
        }
        if let Some(why) = &self.raw8_refusal {
            return Err(WindowRefusal::Raw8Refused(why.clone()));
        }
        if !prefill_supported(bundle, gpu) {
            return Err(WindowRefusal::Unsupported(
                "the blocked prefill is not available on this load".into(),
            ));
        }
        let gw = bundle
            .gpu_weights
            .as_ref()
            .ok_or_else(|| WindowRefusal::Geometry("no gpu weights".into()))?;
        let gs = bundle
            .gpu_state
            .as_ref()
            .ok_or_else(|| WindowRefusal::Geometry("no gpu state".into()))?;
        let arena = WindowArena8::new(gpu, &bundle.config, gw, gs, dense, &self.conv_bank)?;
        if let Some(old) = self.frozen.take().and_then(|f| f.arena) {
            old.free(gpu);
        }
        self.frozen = Some(FrozenEngine {
            arena: Some(arena),
            active: true,
            tape: TapeState::Off,
        });
        Ok(())
    }

    /// Free the frozen window arena (the eager route is all that remains). Refused while a
    /// ticket is outstanding or the arena is lent out.
    pub fn disable_frozen(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.open.is_some() {
            return Err("inkling2 verify window: a ticket is outstanding".into());
        }
        match self.frozen.take() {
            Some(FrozenEngine { arena: Some(a), .. }) => {
                a.free(gpu);
                Ok(())
            }
            Some(f) => {
                self.frozen = Some(f);
                Err("inkling2 verify window: the window arena is lent out".into())
            }
            None => Ok(()),
        }
    }

    /// Route windows to the frozen body (`true`, the default after [`Self::enable_frozen`]) or
    /// to the eager window (`false`) without freeing the arena: the same-binary A/B of the
    /// two routes. A no-op without an enabled engine.
    pub fn set_frozen_route(&mut self, on: bool) {
        if let Some(f) = self.frozen.as_mut() {
            f.active = on;
        }
    }

    /// Whether windows are currently routed to the frozen body.
    pub fn frozen_route(&self) -> bool {
        self.frozen.as_ref().is_some_and(|f| f.active)
    }

    /// Opt this load's full eight-row windows in to the retained window tape (the typed key
    /// `speculation.inkling_window_tape`): the frozen body ([`Self::enable_frozen`] with
    /// `dense`) now, the owned stream and the executor ([`enable_window_tape`]) once the
    /// load's retained PM4 controller is configured, at the latest the first window (the
    /// daemon configures it after the load). Refused with a typed reason, nothing left
    /// allocated, off the exact gfx1201 (the recorded recipe is that card's: gfx1100 and
    /// gfx1151 never take it) or when the frozen body does not admit the load; a PM4
    /// transport or executor refusal found later disables the route and is kept for the proof
    /// line ([`Self::tape_report`]): the eager window then serves every window.
    pub fn enable_tape(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        dense: WindowDense,
    ) -> Result<(), String> {
        let admitted = self.try_enable_tape(bundle, gpu, dense);
        if let Err(why) = &admitted {
            self.tape_refusal = Some(why.clone());
        }
        admitted
    }

    fn try_enable_tape(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        dense: WindowDense,
    ) -> Result<(), String> {
        if !gpu.arch_caps.is_gfx1201() {
            return Err(WindowRefusal::Arch(gpu.arch.clone()).to_string());
        }
        self.enable_frozen(bundle, gpu, dense)
            .map_err(|why| format!("the frozen window body is not admitted: {why}"))?;
        if let Some(f) = self.frozen.as_mut() {
            f.tape = TapeState::Pending;
        }
        if pm4_dev_opt_in(gpu) {
            if let Err(why) = self.arm_tape(bundle, gpu) {
                let _ = self.disable_frozen(gpu);
                return Err(why);
            }
        }
        Ok(())
    }

    /// Arm a pending opt-in: the PM4 transport, the owned stream and the executor.
    fn arm_tape(&mut self, bundle: &mut Inkling2Bundle, gpu: &mut Gpu) -> Result<(), String> {
        if !pm4_dev_opt_in(gpu) {
            return Err(format!(
                "the window tape needs the redline PM4 transport on exact gfx1201 (this load runs {}: arch {}, replay request {:?})",
                gpu.replay.transport_name(),
                gpu.arch,
                gpu.replay.request()
            ));
        }
        gpu.ensure_capture_stream()
            .map_err(|e| format!("the owned window stream: {e:?}"))?;
        enable_window_tape(bundle, gpu)?;
        if let Some(f) = self.frozen.as_mut() {
            f.tape = TapeState::Armed;
        }
        Ok(())
    }

    /// Whether full windows run through the retained window executor.
    pub fn tape_on(&self) -> bool {
        self.frozen
            .as_ref()
            .is_some_and(|f| f.active && f.tape == TapeState::Armed)
    }

    /// Whether the opt-in awaits the first window's PM4 admission.
    pub fn tape_pending(&self) -> bool {
        self.frozen
            .as_ref()
            .is_some_and(|f| f.active && f.tape == TapeState::Pending)
    }

    /// Served-route evidence of the tape: `exec` is the load's executor counters
    /// ([`crate::decode_serve::window_stats`]).
    pub fn tape_report(&self, exec: Option<WindowStats>) -> WindowTapeReport {
        WindowTapeReport {
            on: self.tape_on(),
            pending: self.tape_pending(),
            refused: self.tape_refusal.clone(),
            counters: self.tape_counters.clone(),
            exec: exec.unwrap_or_default(),
        }
    }

    fn count_tape_decline(&mut self, narrow: bool, why: String) {
        if !self.tape_on() {
            return;
        }
        if narrow {
            self.tape_counters.narrow += 1;
        } else {
            self.tape_counters.declines += 1;
            self.tape_counters.last_decline = Some(why);
        }
    }

    /// The window arena (`None` unless enabled, or while lent out).
    pub fn frozen_arena(&self) -> Option<&WindowArena8> {
        self.frozen.as_ref().and_then(|f| f.arena.as_ref())
    }

    /// Lend the window arena exclusively to a caller that drives the frozen body itself (the
    /// retained executor, the census): `None` when not enabled or already lent. Return it
    /// with [`Self::return_frozen_arena`] before the next [`Self::enqueue`].
    pub fn lend_frozen_arena(&mut self) -> Option<WindowArena8> {
        self.frozen.as_mut().and_then(|f| f.arena.take())
    }

    /// Give a lent arena back.
    pub fn return_frozen_arena(&mut self, arena: WindowArena8) {
        if let Some(f) = self.frozen.as_mut() {
            f.arena = Some(arena);
        }
    }

    /// The `Raw8` journal view the frozen body's producers write: the conv bank past slot 0.
    pub fn window_journal(&self) -> WindowJournal<'_> {
        WindowJournal {
            bank: &self.conv_bank,
            n_visit: self.n_visit,
            conv_bytes: self.conv_bytes,
            raw8: true,
        }
    }

    /// The conv bank (`[max_rows][n_visit][conv_bytes]`): the base the arena fingerprint binds.
    pub fn journal_bank(&self) -> &GpuTensor {
        &self.conv_bank
    }

    /// The route the last enqueued window took, and why the frozen body declined it.
    pub fn last_route(&self) -> Option<&WindowRouteReport> {
        self.last_route.as_ref()
    }

    /// Free the arena. A ticket still open leaves the state `verify_open`
    /// (refusing forwards), which is the right failure for an unresolved window.
    pub fn free(self, gpu: &mut Gpu) {
        self.head.free(gpu);
        if let Some(a) = self.frozen.and_then(|f| f.arena) {
            a.free(gpu);
        }
        let _ = gpu.free_tensor(self.conv_bank);
        let _ = gpu.free_tensor(self.undo);
        self.tables.free(gpu);
    }

    /// Whether a ticket (in any phase) is outstanding.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Overwrite the whole journal arena with `byte` (verification: a restore
    /// that reads a slot the journal never wrote cannot match).
    pub fn poison(&self, gpu: &Gpu, byte: u8) -> Result<(), String> {
        for t in [&self.conv_bank, &self.undo] {
            hip(
                gpu.memset_stream_ordered(&t.buf, i32::from(byte), t.buf.size()),
                "poison arena",
            )?;
        }
        // The head's resident logits and picks are the live output of an
        // enqueued window, not latent scratch: poison them only here, before
        // the next window writes them.
        self.head.poison(gpu, byte)?;
        if let Some(a) = self.frozen_arena() {
            a.poison_latent(gpu, byte)?;
            a.poison_outputs(gpu, byte)?;
        }
        Ok(())
    }

    /// Overwrite the frozen arena's latent scratch with `byte` (everything but the immutable Q8
    /// stage indices and the live outputs of an enqueued window): the poison between a
    /// window's enqueue and its verdict. A no-op without an arena.
    pub fn poison_latent(&self, gpu: &Gpu, byte: u8) -> Result<(), String> {
        match self.frozen_arena() {
            Some(a) => a.poison_latent(gpu, byte),
            None => Ok(()),
        }
    }

    fn gs(bundle: &mut Inkling2Bundle) -> Result<&mut Inkling2GpuState, String> {
        bundle
            .gpu_state
            .as_mut()
            .ok_or_else(|| "inkling2 verify window: no gpu state".to_string())
    }

    /// Conv histories of all visits -> bank snapshot `j`.
    fn snapshot_conv(&self, gpu: &Gpu, gs: &Inkling2GpuState, j: usize) -> Result<(), String> {
        for v in 0..self.n_visit {
            hip(
                gpu.memcpy_dtod_at_auto(
                    &self.conv_bank.buf,
                    (j * self.n_visit + v) * self.conv_bytes,
                    &gs.conv[v].buf,
                    0,
                    self.conv_bytes,
                ),
                "conv snapshot",
            )?;
        }
        Ok(())
    }

    /// Bank snapshot `j` -> the live conv histories (`j == 0`: the entry
    /// history, in either encoding).
    fn restore_conv(&self, gpu: &Gpu, gs: &Inkling2GpuState, j: usize) -> Result<(), String> {
        for v in 0..self.n_visit {
            hip(
                gpu.memcpy_dtod_at_auto(
                    &gs.conv[v].buf,
                    0,
                    &self.conv_bank.buf,
                    (j * self.n_visit + v) * self.conv_bytes,
                    self.conv_bytes,
                ),
                "conv restore",
            )?;
        }
        Ok(())
    }

    /// The live conv histories after `k` rows of the open ticket, by its
    /// encoding: `k == 0` is the entry restore; `Snapshots` copies bank slot
    /// `k`; `Raw8` is one gather from the entry history and the raw rows
    /// (`0 < k < rows`), never from the live history.
    fn restore_prefix_conv(
        &mut self,
        gpu: &mut Gpu,
        gs: &Inkling2GpuState,
        k: usize,
    ) -> Result<(), String> {
        let open = self
            .open
            .as_ref()
            .ok_or("inkling2 verify window: no open ticket")?;
        let (enc, rows, restores) = (open.enc, open.rows, open.restores);
        if k == 0 || enc == PrefixEncoding::Snapshots {
            self.restore_conv(gpu, gs, k)?;
        } else {
            if k >= rows {
                return Err(format!(
                    "inkling2 verify window: conv restore to {k} of {rows} rows"
                ));
            }
            let (mut kk, mut fault, mut base_live) = (k, 0, false);
            match self.fault {
                Some(WindowFault::RawRestoreKPlus1) => kk = k + 1,
                Some(WindowFault::RawRestoreKMinus1) => kk = k - 1,
                Some(WindowFault::RawBaseLive) => base_live = restores >= 1,
                Some(WindowFault::RawSwapKV) => fault = kernels::fault::SWAP_KV,
                Some(WindowFault::RawSwapAttnMoe) => fault = kernels::fault::SWAP_ATTN_MOE,
                Some(WindowFault::RawNextVisit) => fault = kernels::fault::NEXT_VISIT,
                _ => {}
            }
            self.tables.conv_gather(
                gpu,
                &self.conv_bank,
                self.conv_bytes,
                raw8_stream_offset_bytes(self.n_visit, self.conv_bytes, 0, 0),
                kk,
                fault,
                base_live,
            )?;
        }
        self.open.as_mut().expect("checked above").restores += 1;
        Ok(())
    }

    /// Overwrite the `Raw8` payload (fault seam).
    fn overwrite_raw(&self, gpu: &Gpu) -> Result<(), String> {
        let start = raw8_stream_offset_bytes(self.n_visit, self.conv_bytes, 0, 0);
        let len = self.n_visit * RAW8_ROWS * crate::gpu::INKLING2_CONV_WIDTH * 4;
        hip(
            gpu.memset_stream_ordered(&self.conv_bank.buf.byte_view(start, len), 0xA5, len),
            "overwrite raw bank",
        )
    }

    /// Journal the live K/V bytes rows `0..n` from `p` will overwrite: only a
    /// row with `p + i >= ring` overwrites a live ring slot. One launch over
    /// every visit and plane (none when no ring is reached).
    fn journal_slots(
        &self,
        gpu: &mut Gpu,
        gs: &Inkling2GpuState,
        p: usize,
        n: usize,
    ) -> Result<(), String> {
        if !gs.visit_rows.iter().any(|&ring| p + n > ring) {
            return Ok(());
        }
        self.tables.undo(
            gpu,
            &self.undo,
            self.max_rows,
            self.row_bytes,
            p,
            0,
            n,
            false,
            0,
            0,
        )
    }

    /// Put the journalled slot bytes of rows `from..n` back: one launch over
    /// every visit and plane (none when no ring is reached).
    fn restore_slots(
        &self,
        gpu: &mut Gpu,
        gs: &Inkling2GpuState,
        p: usize,
        from: usize,
        n: usize,
    ) -> Result<(), String> {
        if from >= n || !gs.visit_rows.iter().any(|&ring| p + n > ring) {
            return Ok(());
        }
        let (mut from, mut fault, mut arg) = (from, 0, 0);
        match self.fault {
            Some(WindowFault::KvUndoSkipVisit(v)) => (fault, arg) = (kernels::fault::SKIP_VISIT, v),
            Some(WindowFault::KvUndoRestoresKeptRow) if from > 0 => from -= 1,
            _ => {}
        }
        self.tables.undo(
            gpu,
            &self.undo,
            self.max_rows,
            self.row_bytes,
            p,
            from,
            n,
            true,
            fault,
            arg,
        )
    }

    /// Host cursors of a state whose committed prefix is `[0, p + keep)`: the
    /// kept rows' tags are their true positions, the others hold the entry tags.
    fn set_cursors(gs: &mut Inkling2GpuState, open: &Open, keep: usize) {
        let p = open.position;
        for v in 0..gs.visit_rows.len() {
            let ring = gs.visit_rows[v];
            for i in (0..open.rows).rev() {
                let slot = (p + i) % ring;
                gs.visit_pos_tags[v][slot] = if i < keep {
                    (p + i) as u32
                } else {
                    open.old_tags[v][i]
                };
            }
            gs.visit_cap[v] = p + keep;
        }
        gs.seq_pos = p + keep;
    }

    fn check<'a>(&'a self, t: &Ticket) -> Result<&'a Open, String> {
        match &self.open {
            Some(o) if o.id == t.id && o.position == t.position && o.rows == t.ids.len() => Ok(o),
            Some(_) => Err("inkling2 verify window: stale ticket".into()),
            None => Err("inkling2 verify window: no open ticket".into()),
        }
    }

    /// Open a window: `ids = [seed, d0, ..]` forwarded at `position..` (the
    /// committed prefix length). Validates the entry state and journals what
    /// the rows will destroy; on any error nothing is open and the state is
    /// untouched. A previous *published* ticket is finalized first; an
    /// unresolved one is an error.
    pub fn prepare(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        position: usize,
        ids: &[u32],
    ) -> Result<Ticket, String> {
        // Before the first effect (even the finalize of a published ticket).
        bundle.check_decode_health()?;
        if matches!(
            self.open.as_ref().map(|o| o.phase),
            Some(Phase::Published { .. })
        ) {
            self.finalize(bundle)?;
        }
        let gs = Self::gs(bundle)?;
        self.open_ticket(gpu, gs, position, ids)
    }

    /// [`Self::prepare`] on the state `gs`, after its health check and the
    /// finalize of a published ticket.
    fn open_ticket(
        &mut self,
        gpu: &mut Gpu,
        gs: &mut Inkling2GpuState,
        position: usize,
        ids: &[u32],
    ) -> Result<Ticket, String> {
        if self.open.is_some() {
            return Err("inkling2 verify window: a ticket is outstanding".into());
        }
        let n = ids.len();
        if n == 0 || n > self.max_rows {
            return Err(format!(
                "inkling2 verify window: {n} rows outside 1..={}",
                self.max_rows
            ));
        }
        if gs.verify_open {
            return Err("inkling2 verify window: another window owns this state".into());
        }
        if gs.conv.len() != self.n_visit {
            return Err("inkling2 verify window: arena built for another load".into());
        }
        if position != gs.seq_pos || gs.visit_cap.iter().any(|&c| c != position) {
            return Err(format!(
                "inkling2 verify window: entry at {position} but seq_pos {} caps {:?}",
                gs.seq_pos, gs.visit_cap
            ));
        }
        if position + n > gs.max_seq {
            return Err(format!(
                "inkling2 verify window: rows {position}..{} exceed the {}-row cache",
                position + n,
                gs.max_seq
            ));
        }
        if !self.tables.matches(gs) {
            return Err(
                "inkling2 verify window: the journal table names other buffers than this state"
                    .into(),
            );
        }
        if let Some(v) = gs.visit_rows.iter().position(|&ring| ring < n) {
            return Err(format!(
                "inkling2 verify window: visit {v} ring of {} rows is shorter than the {n}-row window",
                gs.visit_rows[v]
            ));
        }
        self.snapshot_conv(gpu, gs, 0)?;
        self.journal_slots(gpu, gs, position, n)?;
        let old_tags = (0..self.n_visit)
            .map(|v| {
                let ring = gs.visit_rows[v];
                (0..n)
                    .map(|i| gs.visit_pos_tags[v][(position + i) % ring])
                    .collect()
            })
            .collect();
        gs.verify_open = true;
        let id = self.next_id;
        self.next_id += 1;
        self.open = Some(Open {
            id,
            position,
            rows: n,
            phase: Phase::Prepared,
            old_tags,
            enc: PrefixEncoding::Snapshots,
            restores: 0,
            resident: false,
            route: WindowRoute::Eager,
        });
        Ok(Ticket {
            id,
            position,
            ids: ids.to_vec(),
        })
    }

    /// Run the window's rows: row `i` is the C1 forward of `ids[i]` at
    /// `P + i`. `taps`: a caller-owned `[N, 4, 2304]` F32 buffer receiving
    /// every row's DSpark taps (as [`forward_prefill_gpu_taps`]); `None` runs the
    /// untapped forward (bit-equal). Writes only the open window's overlay:
    /// on return the committed cursors are `P` again. An error rolls the whole
    /// window back to entry and closes the ticket (if even that fails the state
    /// stays `verify_open`).
    pub fn enqueue(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        head: HeadOut,
        taps: Option<&GpuTensor>,
    ) -> Result<WindowRows, String> {
        let open = self.check(ticket)?;
        if open.phase != Phase::Prepared {
            return Err("inkling2 verify window: enqueue on a ticket already run".into());
        }
        let (p, n) = (open.position, open.rows);
        if let Some(t) = taps {
            if t.dtype != DType::F32 || t.buf.size() < n * TAP_ROW * 4 {
                return Err(format!(
                    "inkling2 verify window: taps must be F32 with {n} rows x {TAP_ROW}"
                ));
            }
        }
        let enc = self.choose_encoding(n);
        self.open.as_mut().expect("checked above").enc = enc;
        self.last_route = None;
        let mut out = WindowRows::default();
        let run = self.run_rows(bundle, gpu, ticket, head, taps, p, n, &mut out);
        match run {
            Ok(()) => {
                let gs = Self::gs(bundle)?;
                let route = self
                    .last_route
                    .as_ref()
                    .map_or(WindowRoute::Eager, |r| r.route);
                let open = self.open.as_mut().expect("checked above");
                Self::set_cursors(gs, open, 0);
                open.phase = Phase::Enqueued;
                open.route = route;
                if head == HeadOut::RowsOnDemand && self.sites.is_some() {
                    open.resident = true;
                    out.lease = Some(WindowLease {
                        window: self.uid,
                        ticket: open.id,
                        start: open.position,
                        rows: open.rows,
                    });
                }
                Ok(out)
            }
            Err(e) => {
                // A window the retained executor failed after its stage began is its own
                // failure class: never re-forwarded, and rolled back only on proven retirement.
                if let Some(f) = self.tape_failure.take() {
                    return Err(self.tape_failed(bundle, gpu, &f, e));
                }
                let rolled = self.rollback(bundle, gpu, true);
                match rolled {
                    Ok(()) => Err(format!("{e} (window rolled back)")),
                    Err(r) => Err(format!("{e}; rollback failed, state left closed: {r}")),
                }
            }
        }
    }

    /// Resolve a window the retained executor failed (`f`, after its stage began). Retirement
    /// proven: the entry state is restored on HIP and only then `NeedsReset` latched.
    /// Retirement unproven: no GPU call at all (the queue may be live), `Quarantined` latched,
    /// the ticket left open for the caller's teardown. The original failure `e` is preserved.
    fn tape_failed(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        f: &WindowFailure,
        e: String,
    ) -> String {
        match f.proof {
            WindowProof::Proven => {
                let rolled = self.rollback(bundle, gpu, true);
                if let Some(gs) = bundle.gpu_state.as_mut() {
                    f.latch(gs);
                }
                match rolled {
                    Ok(()) => format!("{e} (window rolled back; the decode state needs a reset)"),
                    Err(r) => format!("{e}; rollback failed, state left closed: {r}"),
                }
            }
            WindowProof::Unproven => {
                if let Some(gs) = bundle.gpu_state.as_mut() {
                    f.latch(gs);
                }
                format!("{e} (retirement unproven: no rollback, the decode state is quarantined)")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        head: HeadOut,
        taps: Option<&GpuTensor>,
        p: usize,
        n: usize,
        out: &mut WindowRows,
    ) -> Result<(), String> {
        if let Some(sites) = self.sites {
            return self.run_window(bundle, gpu, ticket, head, taps, p, sites, out);
        }
        // The legacy N x C1 engine never reaches the frozen body.
        self.last_route = Some(WindowRouteReport {
            route: WindowRoute::Eager,
            declined: self
                .frozen
                .as_ref()
                .map(|_| WindowRefusal::Sites { bits: 0 }),
            tape: None,
        });
        for i in 0..n {
            let id = [ticket.ids[i]];
            let view = taps.map(|t| GpuTensor {
                buf: t.buf.byte_view(i * TAP_ROW * 4, TAP_ROW * 4),
                shape: vec![TAP_ROW],
                dtype: DType::F32,
            });
            let mut logits = Vec::new();
            let want = if head == HeadOut::None {
                PrefillLogits::None
            } else {
                PrefillLogits::Last(&mut logits)
            };
            // The window owns the state across its rows: lift the ordinary-
            // forward guard for exactly this call.
            Self::gs(bundle)?.verify_open = false;
            let r = match &view {
                Some(v) => forward_prefill_gpu_taps(bundle, gpu, &id, p + i, want, v),
                None => forward_prefill_gpu(bundle, gpu, &id, p + i, want),
            };
            Self::gs(bundle)?.verify_open = true;
            r?;
            match head {
                HeadOut::None => {}
                HeadOut::Picks => out.picks.push(hipfire_runtime::llama::argmax(&logits)),
                HeadOut::AllLogits | HeadOut::RowsOnDemand => {
                    out.picks.push(hipfire_runtime::llama::argmax(&logits));
                    out.logits.push(logits);
                }
            }
            if i + 1 < n {
                let gs = Self::gs(bundle)?;
                self.snapshot_conv(gpu, gs, i + 1)?;
            }
        }
        Ok(())
    }

    /// The frozen window body (slice 1A) when it is enabled and the window is admitted;
    /// otherwise the reason is recorded and the eager window takes the ticket.
    ///
    /// `Ok(true)`: the window ran on the frozen body and `out` is filled. `Ok(false)`: a clean
    /// pre-body decline (nothing ran, the ticket is valid). `Err`: a failure after the stage
    /// may have run, which the caller rolls back and never re-forwards.
    #[allow(clippy::too_many_arguments)]
    fn try_frozen(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        head: HeadOut,
        taps: Option<&GpuTensor>,
        p: usize,
        sites: WindowSites,
        out: &mut WindowRows,
    ) -> Result<bool, String> {
        if self.tape_pending() {
            if let Err(why) = self.arm_tape(bundle, gpu) {
                // An opt-in the load cannot honour: the eager window serves, the reason is the
                // proof line's.
                self.tape_refusal = Some(why);
                if let Some(f) = self.frozen.as_mut() {
                    f.tape = TapeState::Off;
                    f.active = false;
                }
            }
        }
        let eager = |declined: Option<WindowRefusal>| WindowRouteReport {
            route: WindowRoute::Eager,
            declined,
            tape: None,
        };
        if !self.frozen_route() {
            self.last_route = Some(eager(
                self.frozen.as_ref().map(|_| WindowRefusal::NotEnabled),
            ));
            return Ok(false);
        }
        let gs = bundle
            .gpu_state
            .as_ref()
            .ok_or("inkling2 verify window: no gpu state")?;
        let admitted = admit_window8(&WindowAdmission {
            rows: ticket.ids.len(),
            sites,
            head: head != HeadOut::None,
            gfx1201: gpu.arch_caps.is_gfx1201(),
            fa2: gs.attn_fa2,
            raw8: self.open.as_ref().map(|o| o.enc) == Some(PrefixEncoding::Raw8),
        });
        if let Err(why) = admitted {
            self.count_tape_decline(matches!(why, WindowRefusal::Rows { .. }), why.to_string());
            self.last_route = Some(eager(Some(why)));
            return Ok(false);
        }
        let Some(mut arena) = self.lend_frozen_arena() else {
            self.last_route = Some(eager(Some(WindowRefusal::ArenaBusy)));
            return Ok(false);
        };
        // The retained executor's state leaves the bundle for exactly this window, so the
        // body and the stage may borrow the bundle.
        let tape = self.tape_on();
        let mut serve = if tape {
            take_decode_serve(bundle)
        } else {
            None
        };
        let ran = match (tape, serve.as_mut()) {
            (false, _) => self.run_frozen(
                bundle,
                gpu,
                ticket,
                head,
                taps,
                p,
                &mut arena,
                FrozenDrive::Direct,
                out,
            ),
            (true, Some(serve)) => self.run_frozen(
                bundle,
                gpu,
                ticket,
                head,
                taps,
                p,
                &mut arena,
                FrozenDrive::Tape(serve),
                out,
            ),
            (true, None) => {
                Err("inkling2 verify window: the window tape needs the gpu state".into())
            }
        };
        if let Some(serve) = serve {
            restore_decode_serve(bundle, serve);
        }
        self.return_frozen_arena(arena);
        match ran? {
            FrozenRun::Ran(kind) => {
                self.last_route = Some(WindowRouteReport {
                    route: WindowRoute::Frozen,
                    declined: None,
                    tape: kind.map(TapeOutcome::Ran),
                });
                Ok(true)
            }
            FrozenRun::Declined(why) => {
                self.count_tape_decline(false, why.to_string());
                self.last_route = Some(eager(Some(why)));
                Ok(false)
            }
            FrozenRun::TapeDeclined(why) => {
                self.count_tape_decline(false, format!("{why:?}"));
                self.last_route = Some(WindowRouteReport {
                    route: WindowRoute::Eager,
                    declined: None,
                    tape: Some(TapeOutcome::Declined(why)),
                });
                Ok(false)
            }
            FrozenRun::Failed(f) => {
                let message = format!(
                    "inkling2 verify window: the retained window tape failed ({:?}): {}",
                    f.stage, f.reason
                );
                self.tape_failure = Some(f);
                Err(message)
            }
        }
    }

    /// Plan, stage, run the frozen body and read the requested head out, on a lent arena.
    #[allow(clippy::too_many_arguments)]
    fn run_frozen(
        &self,
        bundle: &Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        head: HeadOut,
        taps: Option<&GpuTensor>,
        p: usize,
        arena: &mut WindowArena8,
        drive: FrozenDrive<'_>,
        out: &mut WindowRows,
    ) -> Result<FrozenRun, String> {
        let cfg = &bundle.config;
        let gw = bundle
            .gpu_weights
            .as_ref()
            .ok_or("inkling2 verify window: no gpu weights")?;
        let gs = bundle
            .gpu_state
            .as_ref()
            .ok_or("inkling2 verify window: no gpu state")?;
        if let Err(why) = arena.check_binding(gw, gs, &self.conv_bank) {
            return Ok(FrozenRun::Declined(why));
        }
        let plan = match plan_window8(arena, gs, p, taps.is_some()) {
            Ok(plan) => plan,
            Err(WindowPlanError::Decline(why)) => return Ok(FrozenRun::Declined(why)),
            Err(WindowPlanError::State(e)) => return Err(e),
        };
        let n = ticket.ids.len();
        let mut kind = None;
        match drive {
            FrozenDrive::Direct => {
                stage_window8(gpu, gw, arena, &plan, &ticket.ids)?;
                enqueue_window_body(gpu, cfg, gw, gs, arena, &plan, &self.window_journal())?;
            }
            FrozenDrive::Tape(serve) => {
                let key = window_key(arena, &plan, gpu);
                let journal = self.window_journal();
                let cell = RefCell::new(&mut *arena);
                let outcome = serve.execute_window8(
                    gpu,
                    &key,
                    p,
                    |g| stage_window8(g, gw, &mut cell.borrow_mut(), &plan, &ticket.ids),
                    |g| enqueue_window_body(g, cfg, gw, gs, &cell.borrow(), &plan, &journal),
                );
                match outcome {
                    WindowExecOutcome::Completed { kind: k } => kind = Some(k),
                    WindowExecOutcome::PrebodyDecline(why) => {
                        return Ok(FrozenRun::TapeDeclined(why))
                    }
                    WindowExecOutcome::Failed(f) => return Ok(FrozenRun::Failed(f)),
                }
            }
        }
        plant_head_decoys(gpu, cfg, arena)?;
        if let Some(t) = taps {
            hip(
                gpu.memcpy_dtod_auto(&t.buf, &arena.taps().buf, n * TAP_ROW * 4),
                "tap export",
            )?;
        }
        match head {
            HeadOut::None => {}
            HeadOut::RowsOnDemand => {}
            HeadOut::Picks => {
                window_picks_postlude(gpu, cfg, arena)?;
                out.picks = arena.head().read_picks(gpu, n)?;
                if head_faults::is(head_faults::PICK_OFF_BY_ONE) {
                    out.picks.rotate_left(1);
                }
            }
            HeadOut::AllLogits => {
                for i in 0..n {
                    let mut row = Vec::new();
                    arena.head().read_row(gpu, i, &mut row)?;
                    out.picks.push(hipfire_runtime::llama::argmax(&row));
                    out.logits.push(row);
                }
            }
        }
        Ok(FrozenRun::Ran(kind))
    }

    /// The interleaved engine: one visit-by-visit pass over all rows.
    #[allow(clippy::too_many_arguments)]
    fn run_window(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        head: HeadOut,
        taps: Option<&GpuTensor>,
        p: usize,
        sites: WindowSites,
        out: &mut WindowRows,
    ) -> Result<(), String> {
        if self.try_frozen(bundle, gpu, ticket, head, taps, p, sites, out)? {
            return Ok(());
        }
        let journal = WindowJournal {
            bank: &self.conv_bank,
            n_visit: self.n_visit,
            conv_bytes: self.conv_bytes,
            raw8: self.open.as_ref().map(|o| o.enc) == Some(PrefixEncoding::Raw8),
        };
        let want = match head {
            HeadOut::None => WindowHead::None,
            HeadOut::Picks => WindowHead::Picks(&self.head),
            HeadOut::AllLogits | HeadOut::RowsOnDemand => WindowHead::Resident(&self.head),
        };
        Self::gs(bundle)?.verify_open = false;
        let r = forward_window_rows(
            bundle,
            gpu,
            &ticket.ids,
            p,
            sites,
            want,
            taps,
            Some(journal),
        );
        Self::gs(bundle)?.verify_open = true;
        r?;
        let n = ticket.ids.len();
        match head {
            HeadOut::None | HeadOut::RowsOnDemand => {}
            HeadOut::Picks => {
                out.picks = self.head.read_picks(gpu, n)?;
                if head_faults::is(head_faults::PICK_OFF_BY_ONE) {
                    out.picks.rotate_left(1);
                }
            }
            HeadOut::AllLogits => {
                for i in 0..n {
                    let mut row = Vec::new();
                    self.head.read_row(gpu, i, &mut row)?;
                    out.picks.push(hipfire_runtime::llama::argmax(&row));
                    out.logits.push(row);
                }
            }
        }
        Ok(())
    }

    /// Restore entry: conv snapshot 0, every journalled slot, entry cursors.
    /// `ran`: rows may have run (false: the ticket was only prepared).
    /// Closes the ticket on success.
    fn rollback(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ran: bool,
    ) -> Result<(), String> {
        let gs = Self::gs(bundle)?;
        self.rollback_state(gpu, gs, ran)
    }

    /// [`Self::rollback`] on the state `gs`.
    fn rollback_state(
        &mut self,
        gpu: &mut Gpu,
        gs: &mut Inkling2GpuState,
        ran: bool,
    ) -> Result<(), String> {
        let open = self
            .open
            .as_ref()
            .ok_or("inkling2 verify window: no open ticket")?;
        let (p, n) = (open.position, open.rows);
        if ran {
            self.restore_conv(gpu, gs, 0)?;
            self.restore_slots(gpu, gs, p, 0, n)?;
            Self::set_cursors(gs, open, 0);
        }
        gs.verify_open = false;
        self.open = None;
        Ok(())
    }

    /// Keep rows `0..keep` (`keep <= N`; the normal verdict keeps the seed and
    /// every accepted draft): restore the rejected rows' destroyed state,
    /// advance the committed prefix to `P + keep`. The journal is retained for
    /// [`Self::shrink_last`] until [`Self::finalize`] or the next
    /// [`Self::prepare`].
    pub fn publish_prefix(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        keep: usize,
    ) -> Result<(), String> {
        let gs = Self::gs(bundle)?;
        self.publish_state(gpu, gs, ticket, keep)
    }

    /// [`Self::publish_prefix`] on the state `gs`.
    fn publish_state(
        &mut self,
        gpu: &mut Gpu,
        gs: &mut Inkling2GpuState,
        ticket: &Ticket,
        keep: usize,
    ) -> Result<(), String> {
        let open = self.check(ticket)?;
        if open.phase != Phase::Enqueued {
            return Err("inkling2 verify window: publish needs an enqueued ticket".into());
        }
        let (p, n) = (open.position, open.rows);
        if keep > n {
            return Err(format!("inkling2 verify window: keep {keep} > {n} rows"));
        }
        if keep < n {
            self.restore_prefix_conv(gpu, gs, keep)?;
            self.restore_slots(gpu, gs, p, keep, n)?;
        }
        let open = self.open.as_mut().expect("checked above");
        Self::set_cursors(gs, open, keep);
        open.phase = Phase::Published { keep };
        if self.fault == Some(WindowFault::RawBankOverwrittenAfterPublish)
            && self.open.as_ref().map(|o| o.enc) == Some(PrefixEncoding::Raw8)
        {
            self.overwrite_raw(gpu)?;
        }
        Ok(())
    }

    /// Drop the window before publication: every row's effect is undone and the
    /// state is the entry state, open for ordinary forwards again. After
    /// publication use [`Self::shrink_last`] with an empty prefix.
    pub fn abort(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
    ) -> Result<(), String> {
        let open = self.check(ticket)?;
        let ran = match open.phase {
            Phase::Prepared => false,
            Phase::Enqueued => true,
            Phase::Published { .. } => {
                return Err("inkling2 verify window: abort after publish (use shrink_last)".into())
            }
        };
        self.rollback(bundle, gpu, ran)
    }

    /// Terminal trim of a published window: the committed prefix becomes
    /// `kept_ids` = the first `kept_ids.len()` ids of the ticket (never longer
    /// than what is published). Restores from the entry journal, so it may be
    /// applied repeatedly with shrinking prefixes.
    pub fn shrink_last(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        kept_ids: &[u32],
    ) -> Result<(), String> {
        let open = self.check(ticket)?;
        let Phase::Published { keep } = open.phase else {
            return Err("inkling2 verify window: shrink needs a published ticket".into());
        };
        let (p, n) = (open.position, open.rows);
        let k2 = kept_ids.len();
        if k2 > keep {
            return Err(format!(
                "inkling2 verify window: shrink to {k2} rows of {keep} published"
            ));
        }
        if kept_ids != &ticket.ids[..k2] {
            return Err("inkling2 verify window: shrink ids differ from the window's".into());
        }
        let gs = Self::gs(bundle)?;
        if gs.seq_pos != p + keep || gs.visit_cap.iter().any(|&c| c != p + keep) {
            return Err(format!(
                "inkling2 verify window: shrink but the state moved (seq_pos {}, want {})",
                gs.seq_pos,
                p + keep
            ));
        }
        if k2 < keep {
            self.restore_prefix_conv(gpu, gs, k2)?;
            self.restore_slots(gpu, gs, p, k2, n)?;
        }
        let open = self.open.as_mut().expect("checked above");
        Self::set_cursors(gs, open, k2);
        open.phase = Phase::Published { keep: k2 };
        Ok(())
    }

    /// Phase of the open ticket: `Some(true)` published (resolvable with
    /// [`Self::finalize`], trimmable with [`Self::shrink_last`]), `Some(false)`
    /// prepared or enqueued (resolve with [`Self::publish_prefix`] or
    /// [`Self::abort`]), `None` no ticket.
    pub fn open_published(&self) -> Option<bool> {
        self.open
            .as_ref()
            .map(|o| matches!(o.phase, Phase::Published { .. }))
    }

    /// Drop the open ticket WITHOUT restoring anything and let the state run
    /// ordinary forwards again. Only for a state about to be reset (a failed
    /// request's guard teardown): the dirty ring slots and conv histories of
    /// an unresolved window are not undone, so the committed prefix is
    /// meaningless until the next `reset_session_state`.
    pub fn force_close(&mut self, bundle: &mut Inkling2Bundle) {
        if let Some(gs) = bundle.gpu_state.as_mut() {
            gs.verify_open = false;
        }
        self.open = None;
    }

    /// Resolve a published ticket: drop the undo journal and let ordinary
    /// forwards run. An unpublished ticket is an error (`abort` it).
    pub fn finalize(&mut self, bundle: &mut Inkling2Bundle) -> Result<(), String> {
        match self.open.as_ref().map(|o| o.phase) {
            Some(Phase::Published { .. }) => {
                Self::gs(bundle)?.verify_open = false;
                self.open = None;
                Ok(())
            }
            Some(_) => Err("inkling2 verify window: finalize on an unpublished ticket".into()),
            None => Ok(()),
        }
    }

    // ── Engine window lanes (`crate::lanes`) ─────────────────────────────────
    //
    // One arena per lane, built on that lane's state. The rows of every lane
    // run in one shared exact forward ([`crate::gpu_prefill::forward_window_lanes`]),
    // so a lane ticket is opened, marked run, and published here, but never
    // enqueued. Each row is bitwise the singleton window's row.

    /// The journal arena of one engine window lane over its state `gs`, with
    /// every site on its exact tile (the copy window's sites).
    pub(crate) fn for_lane(
        cfg: &crate::config::Inkling2Config,
        gs: &Inkling2GpuState,
        gpu: &mut Gpu,
    ) -> Result<Self, String> {
        let mut window = Self::on_state(cfg, gs, gpu, MAX_WINDOW_ROWS)?;
        window.set_sites(Some(crate::spec_target::COPY_WINDOW_SITES));
        Ok(window)
    }

    /// Open the window of rows `ids` at `position` on the lane state `gs`:
    /// journal what the rows destroy and pick the conv encoding. The caller
    /// then runs the rows with [`Self::lane_journal`] and calls
    /// [`Self::lane_ran`], or [`Self::lane_abort`] on a failure.
    pub(crate) fn lane_open(
        &mut self,
        gpu: &mut Gpu,
        gs: &mut Inkling2GpuState,
        position: usize,
        ids: &[u32],
    ) -> Result<Ticket, String> {
        gs.check_decode_health()?;
        let ticket = self.open_ticket(gpu, gs, position, ids)?;
        let enc = self.choose_encoding(ids.len());
        self.open.as_mut().expect("opened above").enc = enc;
        Ok(ticket)
    }

    /// The conv journal the open lane window's rows write.
    pub(crate) fn lane_journal(&self) -> WindowJournal<'_> {
        WindowJournal {
            bank: &self.conv_bank,
            n_visit: self.n_visit,
            conv_bytes: self.conv_bytes,
            raw8: self.open.as_ref().map(|o| o.enc) == Some(PrefixEncoding::Raw8),
        }
    }

    /// The rows ran: the committed prefix of `gs` is the entry prefix again
    /// until [`Self::lane_publish`].
    pub(crate) fn lane_ran(
        &mut self,
        gs: &mut Inkling2GpuState,
        ticket: &Ticket,
    ) -> Result<(), String> {
        let open = self.check(ticket)?;
        if open.phase != Phase::Prepared {
            return Err("inkling2 verify window: a lane ticket ran twice".into());
        }
        let open = self.open.as_mut().expect("checked above");
        Self::set_cursors(gs, open, 0);
        open.phase = Phase::Enqueued;
        Ok(())
    }

    /// Keep rows `0..keep` of the lane window and close it.
    pub(crate) fn lane_publish(
        &mut self,
        gpu: &mut Gpu,
        gs: &mut Inkling2GpuState,
        ticket: &Ticket,
        keep: usize,
    ) -> Result<(), String> {
        self.publish_state(gpu, gs, ticket, keep)?;
        gs.verify_open = false;
        self.open = None;
        Ok(())
    }

    /// Undo every row of the open lane window (the rows may have run in part)
    /// and close it.
    pub(crate) fn lane_abort(
        &mut self,
        gpu: &mut Gpu,
        gs: &mut Inkling2GpuState,
    ) -> Result<(), String> {
        self.rollback_state(gpu, gs, true)
    }

    /// Close an open lane window without a restore: the lane state is
    /// overwritten next (a park) or reset.
    pub(crate) fn lane_close(&mut self, gs: &mut Inkling2GpuState) {
        gs.verify_open = false;
        self.open = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::INKLING2_CONV_WIDTH;

    const CONV: usize = 3 * INKLING2_CONV_WIDTH * 4;
    const WIDTH: [usize; 4] = [1024, 1024, 2304, 2304];

    #[test]
    fn raw8_layout_is_disjoint_and_inside_the_bank() {
        let n_visit = 48;
        let bank = RAW8_ROWS * n_visit * CONV;
        raw8_admission(RAW8_ROWS, n_visit, CONV, bank, 1024, 2304).expect("admitted");
        // Every (visit, stream) block is `[8][width]` floats; the blocks tile
        // the payload past slot 0 exactly once.
        let mut end = n_visit * CONV;
        for v in 0..n_visit {
            for s in 0..4 {
                let off = raw8_stream_offset_bytes(n_visit, CONV, v, s);
                assert_eq!(off, end, "visit {v} stream {s} not contiguous");
                assert_eq!(off % 256, 0);
                end = off + RAW8_ROWS * WIDTH[s] * 4;
            }
        }
        assert_eq!(
            end,
            n_visit * CONV + n_visit * RAW8_ROWS * INKLING2_CONV_WIDTH * 4
        );
        assert!(end <= bank);
    }

    #[test]
    fn raw8_is_refused_off_its_contract() {
        let n_visit = 48;
        let bank8 = RAW8_ROWS * n_visit * CONV;
        // Built for 7 rows: the 7-row bank holds the payload, but B4 refuses.
        let r = raw8_admission(7, n_visit, CONV, 7 * n_visit * CONV, 1024, 2304);
        assert!(r.unwrap_err().contains("exactly 8"));
        // A bank too small for the payload.
        let r = raw8_admission(RAW8_ROWS, n_visit, CONV, bank8 / 8, 1024, 2304);
        assert!(r.unwrap_err().contains("does not fit"));
        // Another conv layout or stream widths.
        assert!(raw8_admission(RAW8_ROWS, n_visit, CONV + 4, bank8, 1024, 2304).is_err());
        assert!(raw8_admission(RAW8_ROWS, n_visit, CONV, bank8, 512, 2304).is_err());
        assert!(raw8_admission(RAW8_ROWS, n_visit, CONV, bank8, 1024, 2048).is_err());
    }

    #[test]
    fn tape_proof_line_reports_off_refused_and_turn_deltas() {
        let off = WindowTapeReport {
            on: false,
            pending: false,
            refused: None,
            counters: TapeCounters::default(),
            exec: WindowStats::default(),
        };
        assert_eq!(off.proof_since(None), "window_tape=off");
        let pending = WindowTapeReport {
            pending: true,
            ..off.clone()
        };
        assert_eq!(pending.proof_since(None), "window_tape=pending");
        let refused = WindowTapeReport {
            refused: Some("arch gfx1100 is not the exact gfx1201".into()),
            ..off.clone()
        };
        assert_eq!(
            refused.proof_since(None),
            "window_tape=refused(arch gfx1100 is not the exact gfx1201)"
        );
        let mut a = off.clone();
        a.on = true;
        a.exec.warm_windows = 1;
        a.exec.record_windows = 2;
        a.exec.hits = 5;
        a.counters.narrow = 3;
        let mut b = a.clone();
        b.exec.hits = 45;
        b.exec.misses = 1;
        b.counters.narrow = 4;
        b.counters.declines = 1;
        b.counters.last_decline = Some("Sticky(\"x\")".into());
        assert_eq!(
            b.proof_since(Some(&a)),
            "window_tape=on warm=0 record=0 hits=40 misses=1 failures=0 tape_declines=0 narrow=1 declines=1 last_decline=Some(\"Sticky(\\\"x\\\")\")"
        );
        assert!(b
            .proof_since(None)
            .starts_with("window_tape=on warm=1 record=2 hits=45 "));
    }
}
