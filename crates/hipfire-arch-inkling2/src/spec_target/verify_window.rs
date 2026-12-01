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
//! and the K/V bytes of every live ring slot a row will overwrite, plus the
//! old position tags of the slots written (host). [`VerifyWindow::enqueue`]
//! journals the conv history again after each row (snapshot `j` = the state
//! after `j` rows), then puts the host cursors (`seq_pos`, every `visit_cap`,
//! the tags) back to the entry values: while the ticket is open the committed
//! prefix is `[0, P)` and the logical target of the outstanding verify is
//! `P + N`. The state flag [`Inkling2GpuState::verify_open`] refuses every
//! ordinary forward and reset until the ticket resolves; the dirty device
//! slots are never read.
//!
//! **Resolution.** [`VerifyWindow::publish_prefix`] keeps rows `0..keep`:
//! it restores the conv snapshot of `keep` rows and the ring slots of the
//! rejected rows, then advances the cursors and tags to `P + keep`. The kept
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

use crate::arch_model::Inkling2Bundle;
use crate::dspark_body::TAP_ROW;
use crate::gpu::{Inkling2GpuState, INKLING2_Q8_ROW_BYTES};
use crate::gpu_prefill::{
    forward_prefill_gpu, forward_prefill_gpu_taps, forward_window_rows, PrefillLogits, WindowHead,
    WindowJournal, WindowSites,
};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Widest window the transaction (and its journal arena) serves.
pub const MAX_WINDOW_ROWS: usize = 8;

/// What [`VerifyWindow::enqueue`] reads back from each row's head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadOut {
    /// The host argmax of each row's unpadded logits (the rule plain AR applies
    /// at temperature 0).
    Picks,
    /// The unpadded post-softcap logits of every row, plus the picks.
    AllLogits,
    /// No head: state and taps only.
    None,
}

/// The rows of one enqueued window.
#[derive(Debug, Default)]
pub struct WindowRows {
    /// Greedy pick after each row (`Picks`, `AllLogits`).
    pub picks: Vec<u32>,
    /// Unpadded logits of each row (`AllLogits`).
    pub logits: Vec<Vec<f32>>,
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

struct Open {
    id: u64,
    position: usize,
    rows: usize,
    phase: Phase,
    /// `[visit][row]`: the tag of the slot row `row` writes, as of entry.
    old_tags: Vec<Vec<u32>>,
}

/// The stable journal arena and the open ticket of one load's verify window.
pub struct VerifyWindow {
    max_rows: usize,
    n_visit: usize,
    /// K/V planes per side: one per KV head (F16), one shared plane (Q8).
    planes: usize,
    /// Bytes of one ring row of one plane.
    row_bytes: usize,
    /// Bytes of one visit's conv history.
    conv_bytes: usize,
    /// `[max_rows][n_visit][conv_bytes]`: snapshot `j` = conv after `j` rows.
    conv_bank: GpuTensor,
    /// `[n_visit][2 * planes][max_rows][row_bytes]`: the K (planes
    /// `0..planes`) and V bytes of the ring slot row `i` overwrites.
    undo: GpuTensor,
    next_id: u64,
    open: Option<Open>,
    /// `None`: the legacy window (N shipped one-row C1 calls, row after row).
    /// `Some`: the interleaved window ([`forward_window_rows`]) with these
    /// sites on the exact N-row tile and the others per-row C1.
    sites: Option<WindowSites>,
}

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("inkling2 verify window: {what}: {e:?}"))
}

/// `(first row, first slot, count)` runs of consecutive rows `i0..n` whose ring
/// slots `(p + i) % ring` are consecutive.
fn slot_runs(p: usize, i0: usize, n: usize, ring: usize) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = i0;
    while i < n {
        let slot = (p + i) % ring;
        let cnt = (n - i).min(ring - slot);
        runs.push((i, slot, cnt));
        i += cnt;
    }
    runs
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
        let conv_bank = hip(
            gpu.alloc_tensor(&[max_rows * n_visit * conv_bytes], DType::Raw),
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
        Ok(Self {
            max_rows,
            n_visit,
            planes,
            row_bytes,
            conv_bytes,
            conv_bank,
            undo,
            next_id: 1,
            open: None,
            sites: None,
        })
    }

    /// Device bytes the arena holds.
    pub fn bytes(&self) -> u64 {
        (self.conv_bank.buf.size() + self.undo.buf.size()) as u64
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
        let _ = gpu.free_tensor(self.conv_bank);
        let _ = gpu.free_tensor(self.undo);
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
        Ok(())
    }

    fn gs(bundle: &mut Inkling2Bundle) -> Result<&mut Inkling2GpuState, String> {
        bundle
            .gpu_state
            .as_mut()
            .ok_or_else(|| "inkling2 verify window: no gpu state".to_string())
    }

    fn undo_off(&self, visit: usize, plane: usize, row: usize) -> usize {
        ((visit * 2 * self.planes + plane) * self.max_rows + row) * self.row_bytes
    }

    fn plane(gs: &Inkling2GpuState, visit: usize, plane: usize, planes: usize) -> &GpuTensor {
        if plane < planes {
            &gs.k_cache[visit][plane]
        } else {
            &gs.v_cache[visit][plane - planes]
        }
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

    /// Bank snapshot `j` -> the live conv histories.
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

    /// Journal the live K/V bytes rows `0..n` from `p` will overwrite: only a
    /// row with `p + i >= ring` overwrites a live ring slot.
    fn journal_slots(
        &self,
        gpu: &Gpu,
        gs: &Inkling2GpuState,
        p: usize,
        n: usize,
    ) -> Result<(), String> {
        let rb = self.row_bytes;
        for v in 0..self.n_visit {
            let ring = gs.visit_rows[v];
            for (i, slot, cnt) in slot_runs(p, ring.saturating_sub(p), n, ring) {
                for pl in 0..2 * self.planes {
                    hip(
                        gpu.memcpy_dtod_at_auto(
                            &self.undo.buf,
                            self.undo_off(v, pl, i),
                            &Self::plane(gs, v, pl, self.planes).buf,
                            slot * rb,
                            cnt * rb,
                        ),
                        "slot journal",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Put the journalled slot bytes of rows `from..n` back.
    fn restore_slots(
        &self,
        gpu: &Gpu,
        gs: &Inkling2GpuState,
        p: usize,
        from: usize,
        n: usize,
    ) -> Result<(), String> {
        let rb = self.row_bytes;
        for v in 0..self.n_visit {
            let ring = gs.visit_rows[v];
            for (i, slot, cnt) in slot_runs(p, ring.saturating_sub(p).max(from), n, ring) {
                for pl in 0..2 * self.planes {
                    hip(
                        gpu.memcpy_dtod_at_auto(
                            &Self::plane(gs, v, pl, self.planes).buf,
                            slot * rb,
                            &self.undo.buf,
                            self.undo_off(v, pl, i),
                            cnt * rb,
                        ),
                        "slot restore",
                    )?;
                }
            }
        }
        Ok(())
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
        let mut out = WindowRows::default();
        let run = self.run_rows(bundle, gpu, ticket, head, taps, p, n, &mut out);
        match run {
            Ok(()) => {
                let gs = Self::gs(bundle)?;
                let open = self.open.as_mut().expect("checked above");
                Self::set_cursors(gs, open, 0);
                open.phase = Phase::Enqueued;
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
                HeadOut::AllLogits => {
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
        };
        let want = if head == HeadOut::None {
            WindowHead::None
        } else {
            WindowHead::Logits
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
        let rows = r?;
        match head {
            HeadOut::None => {}
            HeadOut::Picks => {
                for logits in &rows {
                    out.picks.push(hipfire_runtime::llama::argmax(logits));
                }
            }
            HeadOut::AllLogits => {
                for logits in rows {
                    out.picks.push(hipfire_runtime::llama::argmax(&logits));
                    out.logits.push(logits);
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
            self.restore_conv(gpu, gs, keep)?;
            self.restore_slots(gpu, gs, p, keep, n)?;
        }
        let open = self.open.as_mut().expect("checked above");
        Self::set_cursors(gs, open, keep);
        open.phase = Phase::Published { keep };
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
            self.restore_conv(gpu, gs, k2)?;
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
    use super::slot_runs;

    #[test]
    fn runs_split_at_the_ring_wrap() {
        // ring 8, window of 8 rows from 5: slots 5,6,7 | 0..5.
        assert_eq!(slot_runs(5, 0, 8, 8), vec![(0, 5, 3), (3, 0, 5)]);
        // Rows before the first overwriting row are skipped.
        assert_eq!(slot_runs(5, 3, 8, 8), vec![(3, 0, 5)]);
        // No overwriting row.
        assert!(slot_runs(0, 8, 4, 8).is_empty());
        // Wide ring: one contiguous run.
        assert_eq!(slot_runs(100, 0, 4, 1024), vec![(0, 100, 4)]);
    }
}
