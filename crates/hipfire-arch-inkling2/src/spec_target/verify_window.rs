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
use crate::dspark_body::TAP_ROW;
use crate::gpu::{Inkling2GpuState, INKLING2_Q8_ROW_BYTES};
use crate::gpu_prefill::head_faults;
use crate::gpu_prefill::{
    forward_prefill_gpu, forward_prefill_gpu_taps, forward_window_rows, raw8_admission,
    raw8_stream_offset_bytes, PrefillLogits, WindowHead, WindowHeadBuf, WindowJournal, WindowSites,
    RAW8_ROWS,
};
use kernels::JournalTables;
use rdna_compute::{DType, Gpu, GpuTensor};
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
}

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("inkling2 verify window: {what}: {e:?}"))
}

impl VerifyWindow {
    /// The journal arena for windows of up to `max_rows` rows
    /// (`1..=`[`MAX_WINDOW_ROWS`]) on this load.
    pub fn new(bundle: &Inkling2Bundle, gpu: &mut Gpu, max_rows: usize) -> Result<Self, String> {
        if max_rows == 0 || max_rows > MAX_WINDOW_ROWS {
            return Err(format!(
                "inkling2 verify window: {max_rows} rows outside 1..={MAX_WINDOW_ROWS}"
            ));
        }
        let gs = bundle
            .gpu_state
            .as_ref()
            .ok_or("inkling2 verify window: no gpu state")?;
        let n_visit = gs.conv.len();
        let (planes, row_bytes) = if gs.kv_codec.is_q8() {
            (1, INKLING2_Q8_ROW_BYTES)
        } else {
            (bundle.config.n_head_kv, bundle.config.head_dim * 2)
        };
        let conv_bytes = gs.conv.first().map_or(0, |c| c.buf.size());
        if n_visit == 0 || conv_bytes == 0 || gs.conv.iter().any(|c| c.buf.size() != conv_bytes) {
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
            bundle.config.n_head_kv * bundle.config.head_dim,
            bundle.config.n_embd,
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
        let head = match WindowHeadBuf::new(
            gpu,
            max_rows,
            bundle.config.vocab_size,
            bundle.config.unpadded_vocab_size,
        ) {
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
        })
    }

    /// Device bytes the arena holds.
    pub fn bytes(&self) -> u64 {
        (self.conv_bank.buf.size() + self.undo.buf.size() + self.tables.bytes()) as u64
            + self.head.bytes()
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
        self.head.read_row(gpu, row, host)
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

    /// Free the arena. A ticket still open leaves the state `verify_open`
    /// (refusing forwards), which is the right failure for an unresolved window.
    pub fn free(self, gpu: &mut Gpu) {
        self.head.free(gpu);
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
        Ok(())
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
        let gs = Self::gs(bundle)?;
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
        let mut out = WindowRows::default();
        let run = self.run_rows(bundle, gpu, ticket, head, taps, p, n, &mut out);
        match run {
            Ok(()) => {
                let gs = Self::gs(bundle)?;
                let open = self.open.as_mut().expect("checked above");
                Self::set_cursors(gs, open, 0);
                open.phase = Phase::Enqueued;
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
                let rolled = self.rollback(bundle, gpu, true);
                match rolled {
                    Ok(()) => Err(format!("{e} (window rolled back)")),
                    Err(r) => Err(format!("{e}; rollback failed, state left closed: {r}")),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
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

    /// The interleaved engine: one visit-by-visit pass over all rows.
    #[allow(clippy::too_many_arguments)]
    fn run_window(
        &self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        ticket: &Ticket,
        head: HeadOut,
        taps: Option<&GpuTensor>,
        p: usize,
        sites: WindowSites,
        out: &mut WindowRows,
    ) -> Result<(), String> {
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
        let open = self
            .open
            .as_ref()
            .ok_or("inkling2 verify window: no open ticket")?;
        let (p, n) = (open.position, open.rows);
        let gs = Self::gs(bundle)?;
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
        let open = self.check(ticket)?;
        if open.phase != Phase::Enqueued {
            return Err("inkling2 verify window: publish needs an enqueued ticket".into());
        }
        let (p, n) = (open.position, open.rows);
        if keep > n {
            return Err(format!("inkling2 verify window: keep {keep} > {n} rows"));
        }
        let gs = Self::gs(bundle)?;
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
}
