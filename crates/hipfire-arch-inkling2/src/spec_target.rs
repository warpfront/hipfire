// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Interleaved [`SpecTarget`] for the Inkling-2-Mini DSpark committed binding
//! (`MTP-PLAN.md` §2, slice C; the explicit `--spec mtp` / `--spec dspark`
//! route): exact by construction, not a speed path.
//!
//! The target forward is reached only through [`InklingTapForward`], the tap
//! seam (`inkling/dspark-body/SEAM.md`): one committed row at a time (or one
//! cold-prefill block), returning its greedy pick and writing its DSpark tap
//! row(s). Verify walks the window causally: forward the anchor, and forward
//! draft `i` only while it equals the target's pick after the previous row
//! (stopping after an accepted EOS). A rejected draft is never forwarded, so
//! the target consumes exactly the committed rows and needs no rollback;
//! [`SpecTarget::commit_prefix`] only checks that the driver's accepted prefix
//! is the walk's. The production forward is [`BundleTapForward`] (the loaded
//! bundle's blocked prefill and eager one-row decode with taps), borrowed for a
//! request through [`InklingSlotGuard`].
//!
//! [`verify_window`] is the batched verify transaction (ticket, exact N-row
//! window engine, `publish_prefix`, `abort`, `shrink_last`). The walk above is
//! the default engine of every window. A window whose drafter hints
//! [`SpecTarget::set_batched_verify`] (the n-gram copy lane: candidates copied
//! verbatim, expected to be accepted in long runs) takes the batched window
//! instead when the load attached one ([`attach_copy_window`]): one exact
//! N-row pass over the seed and every candidate, then `publish_prefix` keeps
//! the accepted prefix (the rejected tail is undone from the journal, so the
//! target state is that of never having run it). Every row is bitwise the
//! walk's row, so the two engines emit the same ids.

pub mod verify_window;

use crate::arch_model::Inkling2Bundle;
use crate::decode_serve::forward_plain_ar_gpu_taps;
use crate::dspark_body::{TAP_ROW, TAP_VISITS};
use crate::gpu_prefill::{
    forward_prefill_gpu_taps, prefill_chunk_rows, PrefillLogits, WindowDense, WindowSites,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::spec::{SpecAdvance, SpecScratch, SpecTapSink, SpecTarget, SpecTargetGuard};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::any::Any;
use std::ops::DerefMut;
use verify_window::{HeadOut, Ticket, VerifyWindow, WindowLease, WindowRows, MAX_WINDOW_ROWS};

/// The scalar tap seam on the target forward.
pub trait InklingTapForward {
    /// Forward `token` as the committed row at absolute `position` (the next
    /// row: `position` equals the rows already consumed). Writes the row's
    /// DSpark taps into `taps` (`[4, 2304]` F32: the streams entering visits
    /// 5, 23 and 41, then the final normalized state) and returns the greedy
    /// argmax of the row's logits.
    fn forward_row_taps(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        taps: &GpuTensor,
    ) -> Result<u32, String>;
    /// The downcast hook of the target ([`SpecTarget::as_any_mut`]).
    fn as_any_mut(&mut self) -> &mut dyn Any;
    /// Drop all sequence state (position 0).
    fn reset_state(&mut self, gpu: &mut Gpu) -> Result<(), String>;
    /// Return the target to its state before the last verify window, which
    /// started at `window_start`, then forward `replay` (the window's
    /// committable prefix) from there, discarding its taps. `Ok(false)`: no
    /// restorable window (the default: the scalar seam keeps no snapshot), and
    /// the target is unchanged.
    fn restore_window(
        &mut self,
        _gpu: &mut Gpu,
        _window_start: usize,
        _replay: &[u32],
    ) -> Result<bool, String> {
        Ok(false)
    }
    fn eos_token(&self) -> u32;
    fn ctx_capacity(&self) -> usize;
    /// Rows per forward block of a cold prefill: the partition the untapped
    /// prefill uses, which the tapped one must keep so its logits and state
    /// are bit equal to it. `1` (the default): rows are forwarded one at a
    /// time ([`Self::forward_row_taps`]).
    fn block_rows(&self, _gpu: &Gpu) -> usize {
        1
    }
    /// Forward `tokens` as the committed rows at `position..`, writing row
    /// `i`'s DSpark taps to `taps` row `i` (`[tokens.len(), 4, 2304]` F32),
    /// and return the greedy pick of the LAST row (meaningful only when
    /// `last_pick`; a target that skips the head on other blocks may return
    /// anything otherwise). `tokens.len() <= self.block_rows(gpu)` on a
    /// blocked target. The default forwards the rows one at a time.
    fn forward_block_taps(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        position: usize,
        taps: &GpuTensor,
        _last_pick: bool,
    ) -> Result<u32, String> {
        let mut last = 0;
        for (i, &t) in tokens.iter().enumerate() {
            last = self.forward_row_taps(gpu, t, position + i, &tap_view(taps, i))?;
        }
        Ok(last)
    }
    /// [`Self::forward_row_taps`] returning the row's full logits (replacing
    /// `logits`) instead of its greedy pick: the sampled verify builds its
    /// target distribution from them. A forward that cannot say so refuses.
    fn forward_row_taps_logits(
        &mut self,
        _gpu: &mut Gpu,
        _token: u32,
        _position: usize,
        _taps: &GpuTensor,
        _logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        Err("inkling spec target: this forward exposes no per-row logits".into())
    }
    /// The full logits of the last row of the last [`Self::forward_block_taps`]
    /// call that asked for its pick, once (taken): the sampled route draws the
    /// first token from the prefill's last row. `None` when the forward kept
    /// none (the greedy route never reads them).
    fn take_last_logits(&mut self) -> Option<Vec<f32>> {
        None
    }
    /// Whether this forward owns an exact batched N-row window
    /// ([`Self::forward_window`]). `false` (the default): every verify walks.
    fn window_capable(&self) -> bool {
        false
    }
    /// Open a window for `tokens` at `position` and run all its rows exactly
    /// (each row bitwise the one-row forward's), writing row `i`'s DSpark taps
    /// to `taps` row `i`. The requested output decides what comes back:
    /// greedy (`want_logits == false`): every row's greedy pick in
    /// [`WindowRows::picks`] and nothing else; sampled (`want_logits == true`):
    /// no picks are required and no row is pulled eagerly: the rows are either
    /// resident behind [`WindowRows::lease`] (read one at a time with
    /// [`Self::read_window_logit_row`]) or, for a forward that keeps none,
    /// downloaded in [`WindowRows::logits`]. The committed prefix stays
    /// `[0, position)` until [`Self::publish_window`] or
    /// [`Self::abort_window`]; on an error no window is open and the state is
    /// untouched.
    fn forward_window(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _position: usize,
        _taps: &GpuTensor,
        _want_logits: bool,
    ) -> Result<WindowRows, String> {
        Err("inkling spec target: this forward has no batched window".into())
    }
    /// Row `row`'s unpadded logits of the open window `lease` names (replacing
    /// `host`). Valid only while that window is open and not yet published,
    /// aborted, trimmed or replaced; a stale lease is refused.
    fn read_window_logit_row(
        &mut self,
        _gpu: &mut Gpu,
        _lease: &WindowLease,
        _row: usize,
        _host: &mut Vec<f32>,
    ) -> Result<(), String> {
        Err("inkling spec target: this forward keeps no resident window rows".into())
    }
    /// Keep the first `keep` rows of the open window: the committed prefix
    /// becomes `position + keep`, the rejected rows' state is undone.
    fn publish_window(&mut self, _gpu: &mut Gpu, _keep: usize) -> Result<(), String> {
        Err("inkling spec target: no open window to publish".into())
    }
    /// Drop the open, unpublished window: the state is the entry state.
    fn abort_window(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        Ok(())
    }
}

/// [`SpecTarget`] over an [`InklingTapForward`].
pub struct InklingSpecTarget<F> {
    fwd: F,
    /// Rows consumed so far (the next row's position).
    position: usize,
    eos: u32,
    /// The drafter's hint for the verify in flight
    /// ([`SpecTarget::set_batched_verify`]).
    batched: bool,
}

/// Where the rows of an open sampled window are read from. Scoped to the
/// outstanding verify's ticket: commit and abandon clear it.
#[derive(Debug, Default)]
pub enum LogitSource {
    /// No rows requested (the greedy window, or no window).
    #[default]
    None,
    /// Every row's unpadded logits, already on the host (a forward that keeps
    /// no resident rows).
    HostRows(Vec<Vec<f32>>),
    /// The rows stay on the device; each is read on demand through the lease.
    Resident(WindowLease),
}

/// The outstanding verify: `(window start, rows consumed)`, and for a batched
/// window the rows it ran (not yet published, so `consumed` is the window's
/// width and the target's own position still names the window start).
#[derive(Default)]
pub struct InklingSpecScratch {
    pending: Option<(usize, usize)>,
    /// The pending verify is an open batched window.
    windowed: bool,
    /// The rows of an open sampled window (row `i` served to the lazy
    /// rejection walk as it asks; the greedy window keeps none).
    source: LogitSource,
}

impl SpecScratch for InklingSpecScratch {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn free(self: Box<Self>, _gpu: &mut Gpu) {}

    fn clear(&mut self) {
        self.pending = None;
        self.windowed = false;
        self.source = LogitSource::None;
    }
}

fn scratch(s: &mut dyn SpecScratch) -> Result<&mut InklingSpecScratch, String> {
    s.as_any_mut()
        .downcast_mut::<InklingSpecScratch>()
        .ok_or_else(|| "inkling spec target: foreign verify scratch".to_string())
}

fn tap_view(t: &GpuTensor, row: usize) -> GpuTensor {
    GpuTensor {
        buf: t.buf.byte_view(row * TAP_ROW * 4, TAP_ROW * 4),
        shape: vec![TAP_ROW],
        dtype: DType::F32,
    }
}

/// `rows` consecutive tap rows of `t` starting at `row`.
fn tap_rows_view(t: &GpuTensor, row: usize, rows: usize) -> GpuTensor {
    GpuTensor {
        buf: t.buf.byte_view(row * TAP_ROW * 4, rows * TAP_ROW * 4),
        shape: vec![rows * TAP_ROW],
        dtype: DType::F32,
    }
}

impl<F: InklingTapForward> InklingSpecTarget<F> {
    pub fn new(fwd: F) -> Self {
        let eos = fwd.eos_token();
        Self {
            fwd,
            position: 0,
            eos,
            batched: false,
        }
    }

    /// A target over a forward whose state already holds `position` committed
    /// rows: an engine batch lends the target for one call at a time
    /// ([`ArchModel::with_spec_target`]), so each loan resumes the request.
    pub fn at(fwd: F, position: usize) -> Self {
        Self {
            position,
            ..Self::new(fwd)
        }
    }

    pub fn forward(&mut self) -> &mut F {
        &mut self.fwd
    }

    pub fn into_inner(self) -> F {
        self.fwd
    }

    /// Rows consumed so far.
    pub fn position(&self) -> usize {
        self.position
    }

    fn check_position(&self, position: usize) -> Result<(), String> {
        if position != self.position {
            return Err(format!(
                "inkling spec target: row at {position} but {} rows are consumed",
                self.position
            ));
        }
        Ok(())
    }

    /// The causal walk: forward `block[0]`, then `block[i]` while it equals the
    /// pick after row `i - 1`, stopping after an accepted EOS. Row `i`'s taps go
    /// to `capture` row `i`. Picks past the walk are `u32::MAX` (never read by
    /// the greedy acceptance, which stops at the first mismatch).
    fn walk(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        s: &mut dyn SpecScratch,
        capture: &GpuTensor,
    ) -> Result<Vec<u32>, String> {
        self.check_position(position)?;
        let sc = scratch(s)?;
        if sc.pending.is_some() {
            return Err("inkling spec target: verify while another is uncommitted".into());
        }
        if block.is_empty() || capture.buf.size() < block.len() * TAP_ROW * 4 {
            return Err("inkling spec target: verify capture too small".into());
        }
        let mut picks = vec![u32::MAX; block.len()];
        let mut consumed = 0;
        for i in 0..block.len() {
            let pick =
                self.fwd
                    .forward_row_taps(gpu, block[i], position + i, &tap_view(capture, i))?;
            picks[i] = pick;
            consumed = i + 1;
            self.position = position + consumed;
            let accepted_eos = i > 0 && block[i] == self.eos;
            if accepted_eos || i + 1 == block.len() || block[i + 1] != pick {
                break;
            }
        }
        sc.pending = Some((position, consumed));
        Ok(picks)
    }

    /// Whether the verify of `rows` rows takes the batched window: the drafter
    /// hinted it, the forward owns one, and the block is a real window (a
    /// one-row block is the one-row forward itself).
    fn takes_window(&self, rows: usize) -> bool {
        self.batched && rows >= 2 && self.fwd.window_capable()
    }

    /// Run `block` as one exact batched window at `position`: all rows run, the
    /// committed prefix stays `position` until [`SpecTarget::commit_prefix`]
    /// publishes the accepted prefix. Validates the REQUESTED output only:
    /// greedy (`want_logits == false`) must return one pick per row; sampled
    /// must return a source for exactly this window's rows (a lease naming
    /// `position` and `block.len()` rows, or one host row per block row) and no
    /// picks are needed. The rows stay behind that source for the lazy
    /// rejection walk; none is pulled here.
    fn window(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        s: &mut dyn SpecScratch,
        capture: &GpuTensor,
        want_logits: bool,
    ) -> Result<Vec<u32>, String> {
        self.check_position(position)?;
        let sc = scratch(s)?;
        if sc.pending.is_some() {
            return Err("inkling spec target: verify while another is uncommitted".into());
        }
        let n = block.len();
        if n < 2 || n > MAX_WINDOW_ROWS || capture.buf.size() < n * TAP_ROW * 4 {
            return Err("inkling spec target: window block or capture size out of range".into());
        }
        let mut rows = self
            .fwd
            .forward_window(gpu, block, position, capture, want_logits)?;
        let checked = if want_logits {
            match rows.lease {
                Some(l) if !rows.logits.is_empty() => Err(format!(
                    "the window returned both a lease ({} rows) and {} host rows",
                    l.rows(),
                    rows.logits.len()
                )),
                Some(l) if l.start() != position || l.rows() != n => Err(format!(
                    "the window's lease names {} rows at {}, not {n} rows at {position}",
                    l.rows(),
                    l.start()
                )),
                Some(l) => Ok(LogitSource::Resident(l)),
                None if rows.logits.len() == n => {
                    Ok(LogitSource::HostRows(std::mem::take(&mut rows.logits)))
                }
                None => Err(format!(
                    "the window returned {} logit rows and no lease for {n} rows",
                    rows.logits.len()
                )),
            }
        } else if rows.picks.len() == n {
            Ok(LogitSource::None)
        } else {
            Err(format!(
                "the window returned {} picks for {n} rows",
                rows.picks.len()
            ))
        };
        let source = match checked {
            Ok(source) => source,
            Err(e) => {
                let _ = self.fwd.abort_window(gpu);
                return Err(format!("inkling spec target: {e}"));
            }
        };
        let picks = std::mem::take(&mut rows.picks);
        sc.pending = Some((position, n));
        sc.windowed = true;
        sc.source = source;
        Ok(picks)
    }
}

impl<F: InklingTapForward> SpecTarget for InklingSpecTarget<F> {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self.fwd.as_any_mut()
    }

    fn reset_recurrent(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.fwd.reset_state(gpu)?;
        self.position = 0;
        Ok(())
    }

    fn new_spec_scratch(
        &mut self,
        _gpu: &mut Gpu,
        _block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String> {
        Ok(Box::new(InklingSpecScratch::default()))
    }

    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
        hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance, String> {
        if reset {
            self.reset_recurrent(gpu)?;
        }
        self.check_position(start_pos)?;
        if tokens.is_empty() {
            return Err("inkling spec target: empty advance".into());
        }
        let row = gpu
            .alloc_tensor(&[TAP_ROW], DType::F32)
            .map_err(|e| format!("inkling spec target: alloc tap row: {e:?}"))?;
        let mut out = hidden_out;
        let mut last = 0;
        let mut result = Ok(());
        for (i, &t) in tokens.iter().enumerate() {
            if abort() {
                let _ = gpu.free_tensor(row);
                self.reset_recurrent(gpu)?;
                return Ok(SpecAdvance::Aborted);
            }
            match self.fwd.forward_row_taps(gpu, t, start_pos + i, &row) {
                Ok(p) => last = p,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
            self.position = start_pos + i + 1;
            if let Some(sink) = out.as_deref_mut() {
                match gpu.download_f32(&row) {
                    Ok(v) => sink.extend_from_slice(&v),
                    Err(e) => {
                        result = Err(format!("inkling spec target: tap d2h: {e:?}"));
                        break;
                    }
                }
            }
        }
        let _ = gpu.free_tensor(row);
        result?;
        Ok(SpecAdvance::Ready {
            last_argmax: last,
            last_logits: None,
        })
    }

    fn spec_advance_taps_gpu(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        abort: &dyn Fn() -> bool,
        sink: &mut dyn SpecTapSink,
    ) -> Result<SpecAdvance, String> {
        self.check_position(start_pos)?;
        if tokens.is_empty() {
            return Err("inkling spec target: empty advance".into());
        }
        let cap = sink.rows_capacity();
        if cap == 0 || sink.chunk().buf.size() < cap * TAP_ROW * 4 {
            return Err("inkling spec target: tap chunk smaller than its row capacity".into());
        }
        // A cold prefill keeps the forward's own partition (the blocks the
        // untapped prefill takes); every later advance is single decode rows.
        let block = if start_pos == 0 {
            self.fwd.block_rows(gpu).max(1)
        } else {
            1
        };
        if block > 1 && !cap.is_multiple_of(block) {
            return Err(format!(
                "inkling spec target: a {cap}-row tap chunk is not a multiple of the {block}-row prefill block"
            ));
        }
        let mut last = 0;
        let mut done = 0;
        while done < tokens.len() {
            let n = (tokens.len() - done).min(cap);
            let mut i = 0;
            while i < n {
                if abort() {
                    // Rows already forwarded in this chunk are delivered, then
                    // the state resets: the caller drops both.
                    if i > 0 {
                        sink.on_rows(gpu, start_pos + done, i)?;
                    }
                    self.reset_recurrent(gpu)?;
                    return Ok(SpecAdvance::Aborted);
                }
                let b = (n - i).min(block);
                let pos = start_pos + done + i;
                let view = tap_rows_view(sink.chunk(), i, b);
                last = self.fwd.forward_block_taps(
                    gpu,
                    &tokens[done + i..done + i + b],
                    pos,
                    &view,
                    done + i + b == tokens.len(),
                )?;
                self.position = pos + b;
                i += b;
            }
            sink.on_rows(gpu, start_pos + done, n)?;
            done += n;
        }
        Ok(SpecAdvance::Ready {
            last_argmax: last,
            last_logits: self.fwd.take_last_logits(),
        })
    }

    fn spec_tap_chunk_rows(&self, gpu: &Gpu) -> usize {
        self.fwd.block_rows(gpu)
    }

    fn verify_block(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        s: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        let capture = gpu
            .alloc_tensor(&[block.len().max(1) * TAP_ROW], DType::F32)
            .map_err(|e| format!("inkling spec target: alloc capture: {e:?}"))?;
        let walked = self.walk(gpu, block, position, s, &capture);
        let result = walked.and_then(|picks| {
            if let Some(sink) = hidden_out {
                let consumed = scratch(s)?.pending.map_or(0, |(_, n)| n);
                let v = gpu
                    .download_f32(&capture)
                    .map_err(|e| format!("inkling spec target: tap d2h: {e:?}"))?;
                sink.extend_from_slice(&v[..consumed * TAP_ROW]);
            }
            Ok(picks)
        });
        let _ = gpu.free_tensor(capture);
        result
    }

    fn verify_block_capture_gpu(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        s: &mut dyn SpecScratch,
        hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        if self.takes_window(block.len()) {
            // Every row's taps are written (rows past the verdict are
            // discarded by the publish).
            return Ok((
                self.window(gpu, block, position, s, hidden_gpu, false)?,
                true,
            ));
        }
        // Rows `0..consumed` are written: the anchor plus every accepted draft,
        // the only rows the committed binding reads.
        Ok((self.walk(gpu, block, position, s, hidden_gpu)?, true))
    }

    fn verify_row_logits(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        row: usize,
        s: &mut dyn SpecScratch,
        capture: &GpuTensor,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        if row >= block.len() || capture.buf.size() < (row + 1) * TAP_ROW * 4 {
            return Err("inkling spec target: verify row outside the block or capture".into());
        }
        if row == 0 && scratch(s)?.pending.is_none() && self.takes_window(block.len()) {
            // The sampled verify reads row 0 first: run the whole window once
            // with every row's logits, then serve the rows as it asks.
            self.window(gpu, block, position, s, capture, true)?;
        }
        let sc = scratch(s)?;
        if sc.windowed {
            let Some((start, n)) = sc.pending else {
                return Err("inkling spec target: a window flag without a window".into());
            };
            if start != position || row >= n {
                return Err(format!(
                    "inkling spec target: window row {row} outside the {n}-row window at {start}"
                ));
            }
            return match &sc.source {
                LogitSource::Resident(lease) => {
                    if lease.start() != start || lease.rows() != n {
                        return Err(format!(
                            "inkling spec target: the window's lease names {} rows at {}, not {n} at {start}",
                            lease.rows(),
                            lease.start()
                        ));
                    }
                    let lease = *lease;
                    self.fwd.read_window_logit_row(gpu, &lease, row, logits)
                }
                LogitSource::HostRows(rows) if rows.len() == n => {
                    logits.clear();
                    logits.extend_from_slice(&rows[row]);
                    Ok(())
                }
                LogitSource::HostRows(_) | LogitSource::None => Err(format!(
                    "inkling spec target: the {n}-row window at {start} holds no rows to serve"
                )),
            };
        }
        match (row, sc.pending) {
            (0, None) => {}
            (0, Some(_)) => {
                return Err("inkling spec target: verify while another is uncommitted".into())
            }
            (r, Some((start, consumed))) if start == position && consumed == r => {}
            (r, other) => {
                return Err(format!(
                    "inkling spec target: row {r} out of order (walk state {other:?})"
                ))
            }
        }
        self.check_position(position + row)?;
        self.fwd.forward_row_taps_logits(
            gpu,
            block[row],
            position + row,
            &tap_view(capture, row),
            logits,
        )?;
        self.position = position + row + 1;
        sc.pending = Some((position, row + 1));
        Ok(())
    }

    fn commit_prefix(
        &mut self,
        gpu: &mut Gpu,
        _block: &[u32],
        accept_len: usize,
        position: usize,
        s: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        let sc = scratch(s)?;
        let Some((start, consumed)) = sc.pending.take() else {
            return Err("inkling spec target: commit without a verify".into());
        };
        if sc.windowed {
            sc.windowed = false;
            sc.source = LogitSource::None;
            if start != position || accept_len + 1 > consumed {
                // A window that cannot publish is aborted so the state stays
                // the entry state (the error is the caller's to surface).
                let _ = self.fwd.abort_window(gpu);
                return Err(format!(
                    "inkling spec target: the {consumed}-row window at {start} cannot keep {} at {position}",
                    accept_len + 1
                ));
            }
            self.fwd.publish_window(gpu, accept_len + 1)?;
            self.position = position + accept_len + 1;
            return Ok(());
        }
        if start != position || consumed != accept_len + 1 {
            return Err(format!(
                "inkling spec target: the walk consumed {consumed} rows at {start}, commit keeps {} at {position}",
                accept_len + 1
            ));
        }
        Ok(())
    }

    fn abandon_verify(&mut self, gpu: &mut Gpu, s: &mut dyn SpecScratch) -> Result<(), String> {
        let sc = scratch(s)?;
        if sc.windowed {
            // An open batched window is undone exactly from its journal.
            sc.windowed = false;
            sc.pending = None;
            sc.source = LogitSource::None;
            return self.fwd.abort_window(gpu);
        }
        // The walk's rows are committed target state; without a snapshot of
        // the 48 visit slots (Kaden's seam, SEAM.md) they cannot be undone.
        match scratch(s)?.pending.take() {
            None => Ok(()),
            Some((start, consumed)) => Err(format!(
                "inkling spec target: cannot roll back {consumed} walked rows at {start}"
            )),
        }
    }

    fn repair_committed_prefix(
        &mut self,
        gpu: &mut Gpu,
        s: &mut dyn SpecScratch,
        position: usize,
        replay: &[u32],
    ) -> Result<bool, String> {
        if scratch(s)?.pending.is_some() {
            return Err("inkling spec target: repair while a verify is uncommitted".into());
        }
        if position + replay.len() > self.position {
            return Ok(false);
        }
        if !self.fwd.restore_window(gpu, position, replay)? {
            return Ok(false);
        }
        self.position = position + replay.len();
        Ok(true)
    }

    fn eos_token(&self) -> u32 {
        self.eos
    }

    fn ctx_capacity(&self) -> usize {
        self.fwd.ctx_capacity()
    }

    fn dflash_extract_layers(&self) -> Option<&[usize]> {
        Some(&TAP_VISITS)
    }

    fn set_batched_verify(&mut self, on: bool) {
        self.batched = on;
    }
}

/// The production tap forward over a loaded Inkling bundle: the cold prefill
/// is the load's own blocked prefill ([`forward_prefill_gpu_taps`], the
/// partition [`prefill_chunk_rows`] gives the untapped prefill) and every
/// decode row the served tapped one-row decode ([`forward_plain_ar_gpu_taps`]:
/// the retained PM4 tapped tape where the load runs PM4, the eager blocked
/// one-row decode with taps otherwise),
/// both with the DSpark taps captured. The pick is the host argmax of the row's
/// logits, the rule plain AR applies at temperature 0 (`llama::argmax`).
pub struct BundleTapForward<B = Box<Inkling2Bundle>> {
    /// The bundle: owned (a request that moved it out of the model state) or
    /// borrowed in place ([`ArchModel::with_spec_target`]).
    bundle: B,
    /// The last prefill block's logits (see [`InklingTapForward::take_last_logits`]).
    last_logits: Option<Vec<f32>>,
    /// The load's batched-window arena ([`attach_copy_window`]), moved out of
    /// the state for this request and back by [`Self::into_bundle`].
    window: Option<VerifyWindow>,
    /// The window in flight (`published`: the accepted prefix is committed
    /// and the entry journal is kept for a terminal trim).
    ticket: Option<(Ticket, bool)>,
}

/// The exact-window sites of the copy lane: every site on its N-row tile
/// (each bit-equal to the one-row C1 site, `B3-REPORT`). On gfx1151 the dense
/// and head sites run the hipcc N-column twin (HIPF-2273), bitwise the C1
/// singleton there; before HIPF-2273 they took the per-row C1 call (HIPF-2014,
/// #1567), which read the weights once per row.
pub(crate) const COPY_WINDOW_SITES: WindowSites = WindowSites {
    dense: true,
    experts: true,
    head: true,
};

/// The dense tile the served window tape records: the hipcc tile (no PeaceMaker object in the
/// recording). The PeaceMaker tile can be recorded only by tests.
const SERVED_WINDOW_DENSE: WindowDense = WindowDense::Hipcc;

/// Allocate the load's batched verify window (journal arena for windows of up
/// to [`MAX_WINDOW_ROWS`] rows, every site on its exact tile) into the GPU
/// state, for the explicit route's n-gram copy lane and the learned drafts'
/// blocks. Returns the arena's device bytes. Idempotent.
///
/// With `tape` on (the typed `speculation.inkling_window_tape` load key; `auto`, the default, turns it on for the DFlash 2 route on gfx1201) the load also opts its full eight-row windows in to the retained window tape
/// ([`VerifyWindow::enable_tape`]). The arch and the frozen body are admitted or refused
/// here; the retained PM4 route (which the daemon configures after the load) at the first
/// window. A refusal is a typed reason the turn's proof line reports and leaves the eager
/// window serving every window. With `tape` off nothing below runs: the window is the one
/// it always was.
pub fn attach_copy_window(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tape: bool,
) -> Result<u64, String> {
    if let Some(w) = bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.spec_window.as_ref())
    {
        return Ok(w.bytes());
    }
    let mut window = VerifyWindow::new(bundle, gpu, MAX_WINDOW_ROWS)?;
    window.set_sites(Some(COPY_WINDOW_SITES));
    if tape {
        match window.enable_tape(bundle, gpu, SERVED_WINDOW_DENSE) {
            Ok(()) => eprintln!(
                "[inkling2] window tape: requested (full eight-row verify windows run the retained PM4 window tape once the load's PM4 route is admitted, at the first window)"
            ),
            Err(why) => eprintln!(
                "[inkling2] window tape: refused ({why}); the eager window serves every window"
            ),
        }
    }
    let bytes = window.bytes();
    bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2: the copy window needs the GPU state")?
        .spec_window = Some(window);
    Ok(bytes)
}

/// The window tape's served-route evidence of a load (`None` before a verify window is
/// attached, or while a request holds it): cumulative counters, for a per-turn delta
/// ([`verify_window::WindowTapeReport::proof_since`]).
pub fn window_tape_report(bundle: &Inkling2Bundle) -> Option<verify_window::WindowTapeReport> {
    let window = bundle.gpu_state.as_ref()?.spec_window.as_ref()?;
    Some(window.tape_report(crate::decode_serve::window_stats(bundle)))
}

impl<B: DerefMut<Target = Inkling2Bundle>> BundleTapForward<B> {
    pub fn new(mut bundle: B) -> Self {
        let window = bundle
            .gpu_state
            .as_mut()
            .and_then(|gs| gs.spec_window.take());
        Self {
            bundle,
            last_logits: None,
            window,
            ticket: None,
        }
    }

    /// The bundle back, with the window arena returned to the state and any
    /// ticket resolved: a published window is finalized (the committed prefix
    /// stands); an unresolved one (a failed request, the state is reset by the
    /// caller's rollback) is force-closed so the state accepts a reset.
    pub fn into_bundle(mut self) -> B {
        if let Some(mut w) = self.window.take() {
            if self.ticket.take().is_some() || w.is_open() {
                match w.open_published() {
                    Some(true) => {
                        let _ = w.finalize(&mut self.bundle);
                    }
                    Some(false) => w.force_close(&mut self.bundle),
                    None => {}
                }
            }
            if let Some(gs) = self.bundle.gpu_state.as_mut() {
                gs.spec_window = Some(w);
            }
        }
        self.bundle
    }

    /// Resolve a published window before an ordinary forward or a reset (the
    /// state refuses both while a ticket is open). An unpublished window at
    /// this point is a driver bug.
    fn close_window(&mut self) -> Result<(), String> {
        let Some(w) = self.window.as_mut() else {
            return Ok(());
        };
        match self.ticket.take() {
            None => Ok(()),
            Some((_, true)) => w.finalize(&mut self.bundle),
            Some((ticket, false)) => {
                self.ticket = Some((ticket, false));
                Err("inkling spec target: a forward while a batched window is unresolved".into())
            }
        }
    }
}

/// One tapped committed row: the served decode, or the eager one with engine
/// lanes staged, so a resident row and a lane row are the same C1 (as the AR
/// lanes decode, [`crate::mesh_family`]).
fn tapped_row(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token: u32,
    position: usize,
    logits: &mut Vec<f32>,
    taps: &GpuTensor,
) -> Result<(), String> {
    if bundle
        .gpu_state
        .as_ref()
        .is_some_and(|gs| gs.lanes.is_some())
    {
        *logits = crate::gpu_prefill::forward_decode_gpu_taps(bundle, gpu, token, position, taps)?;
        return Ok(());
    }
    forward_plain_ar_gpu_taps(bundle, gpu, token, position, logits, taps)
}

impl<B: DerefMut<Target = Inkling2Bundle>> InklingTapForward for BundleTapForward<B> {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        &mut *self.bundle
    }

    fn forward_row_taps(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        taps: &GpuTensor,
    ) -> Result<u32, String> {
        self.close_window()?;
        let mut logits = Vec::new();
        tapped_row(&mut self.bundle, gpu, token, position, &mut logits, taps)?;
        Ok(hipfire_runtime::llama::argmax(&logits))
    }

    fn reset_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if matches!(self.ticket, Some((_, false))) {
            self.abort_window(gpu)?;
        }
        self.close_window()?;
        self.bundle.reset_session_state(gpu)
    }

    fn eos_token(&self) -> u32 {
        self.bundle.eos_tok
    }

    fn ctx_capacity(&self) -> usize {
        self.bundle.gpu_state.as_ref().map_or(0, |s| s.max_seq)
    }

    fn block_rows(&self, gpu: &Gpu) -> usize {
        prefill_chunk_rows(&self.bundle, gpu)
    }

    fn forward_block_taps(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        position: usize,
        taps: &GpuTensor,
        last_pick: bool,
    ) -> Result<u32, String> {
        self.close_window()?;
        let mut logits = Vec::new();
        let want = if last_pick {
            PrefillLogits::Last(&mut logits)
        } else {
            PrefillLogits::None
        };
        forward_prefill_gpu_taps(&mut self.bundle, gpu, tokens, position, want, taps)?;
        if last_pick {
            let pick = hipfire_runtime::llama::argmax(&logits);
            self.last_logits = Some(logits);
            Ok(pick)
        } else {
            Ok(0)
        }
    }

    fn forward_row_taps_logits(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        taps: &GpuTensor,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.close_window()?;
        tapped_row(&mut self.bundle, gpu, token, position, logits, taps)
    }

    fn take_last_logits(&mut self) -> Option<Vec<f32>> {
        self.last_logits.take()
    }

    fn window_capable(&self) -> bool {
        self.window.is_some()
    }

    fn forward_window(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        position: usize,
        taps: &GpuTensor,
        want_logits: bool,
    ) -> Result<WindowRows, String> {
        self.close_window()?;
        let w = self
            .window
            .as_mut()
            .ok_or("inkling spec target: no batched window attached")?;
        let ticket = w.prepare(&mut self.bundle, gpu, position, tokens)?;
        // Greedy: the device argmax, 32 B back. Sampled: the rows stay resident
        // and are read one at a time as the rejection walk asks.
        let head = if want_logits {
            HeadOut::RowsOnDemand
        } else {
            HeadOut::Picks
        };
        // An enqueue error rolls the window back and closes the ticket.
        let rows = w.enqueue(&mut self.bundle, gpu, &ticket, head, Some(taps))?;
        self.ticket = Some((ticket, false));
        Ok(rows)
    }

    fn read_window_logit_row(
        &mut self,
        gpu: &mut Gpu,
        lease: &WindowLease,
        row: usize,
        host: &mut Vec<f32>,
    ) -> Result<(), String> {
        let (Some(w), Some((_, false))) = (self.window.as_ref(), self.ticket.as_ref()) else {
            return Err("inkling spec target: no unpublished window to read a row from".into());
        };
        w.read_logit_row(gpu, lease, row, host)
    }

    fn publish_window(&mut self, gpu: &mut Gpu, keep: usize) -> Result<(), String> {
        let (Some(w), Some((ticket, published))) = (self.window.as_mut(), self.ticket.as_mut())
        else {
            return Err("inkling spec target: no open window to publish".into());
        };
        if *published {
            return Err("inkling spec target: the window is already published".into());
        }
        w.publish_prefix(&mut self.bundle, gpu, ticket, keep)?;
        *published = true;
        Ok(())
    }

    fn abort_window(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        let (Some(w), Some((ticket, published))) = (self.window.as_mut(), self.ticket.take())
        else {
            return Ok(());
        };
        if published {
            return Err("inkling spec target: abort after publish (trim instead)".into());
        }
        w.abort(&mut self.bundle, gpu, &ticket)
    }

    /// A terminal trim of the last window: keep `replay` (a prefix of the
    /// window's ids) and drop the rest exactly, from the entry journal. Only a
    /// published batched window is restorable; the walk keeps no snapshot.
    fn restore_window(
        &mut self,
        gpu: &mut Gpu,
        window_start: usize,
        replay: &[u32],
    ) -> Result<bool, String> {
        let (Some(w), Some((ticket, true))) = (self.window.as_mut(), self.ticket.as_ref()) else {
            return Ok(false);
        };
        if ticket.position() != window_start {
            return Ok(false);
        }
        w.shrink_last(&mut self.bundle, gpu, ticket, replay)?;
        self.close_window()?;
        Ok(true)
    }
}

/// RAII borrow of the loaded Inkling bundle as an [`InklingSpecTarget`] for one
/// speculative request. It moves the boxed bundle out of the model state and puts
/// it back on drop, on every exit path (the Qwen3.5 slot guard's contract), so a
/// request that fails or unwinds never leaves the model without its state.
pub struct InklingSlotGuard<'m> {
    state: &'m mut Option<Box<dyn ArchModel>>,
    target: Option<InklingSpecTarget<BundleTapForward>>,
}

impl<'m> InklingSlotGuard<'m> {
    /// Take the bundle out of `state`; an error leaves `state` untouched.
    pub fn take(state: &'m mut Option<Box<dyn ArchModel>>) -> Result<Self, String> {
        let is_bundle = state
            .as_ref()
            .is_some_and(|s| (s.as_ref() as &dyn Any).is::<Inkling2Bundle>());
        if !is_bundle {
            return Err("inkling2: spec target state mismatch".into());
        }
        let boxed = state.take().expect("checked above");
        let Ok(bundle) = (boxed as Box<dyn Any>).downcast::<Inkling2Bundle>() else {
            unreachable!("the state was checked to be an Inkling2Bundle");
        };
        Ok(Self {
            state,
            target: Some(InklingSpecTarget::new(BundleTapForward::new(bundle))),
        })
    }
}

impl SpecTargetGuard for InklingSlotGuard<'_> {
    fn slot(&mut self) -> Result<&mut dyn SpecTarget, String> {
        self.target
            .as_mut()
            .map(|t| t as &mut dyn SpecTarget)
            .ok_or_else(|| "inkling2: the spec target is gone".to_string())
    }
}

impl Drop for InklingSlotGuard<'_> {
    fn drop(&mut self) {
        if let Some(target) = self.target.take() {
            *self.state = Some(target.into_inner().into_bundle() as Box<dyn ArchModel>);
        }
    }
}
