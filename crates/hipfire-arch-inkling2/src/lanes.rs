// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2's engine lanes on the runtime lane store
//! ([`hipfire_runtime::lane_store`], [`LaneStateFamily`]): one extra request
//! state (per-visit KV planes, conv histories, cursors and position tags) for
//! each request that decodes beside others.
//!
//! **AR rows.** A shared epoch of two or more rows on a load with the blocked
//! prefill (`mixed`) runs one [`forward_lane_rows`]: every weight-bound op runs
//! batched over the rows so the weights are read once, while each lane's short
//! conv and decode attention run against its own state. Its rows can drift from
//! the one-row decode. A row-exact epoch (`serve.batch_exact`) and a lone row
//! run the one-row eager decode ([`forward_decode_device_head`]) with the
//! lane's state swapped into the resident state, so a one-row lane step is the
//! resident row of the same state (C1 == CN).
//!
//! **Window rows.** A load with a DFlash 2 or DSpark drafter (and
//! `serve.batch_spec`) stages window lanes: each lane holds a fork of the
//! drafter's context ([`hipfire_runtime::dspark_core::CommittedWindowDrafter`])
//! and a journal arena ([`VerifyWindow::for_lane`]). Every window epoch goes
//! to [`LaneStateFamily::verify_window_lanes`]. With `serve.batch_exact = off`
//! and 2+ lanes, all blocks run as one window forward
//! ([`forward_window_lanes`]): each row is bitwise the row of that lane's
//! singleton window, and since HIPF-2014 (#1567) bitwise the C1 row on gfx1151
//! too — since HIPF-2273 through the hipcc N-column tile (bitwise the C1
//! singleton there), before it through the per-row C1 call — so a block the
//! singleton walks by C1 rows (every DSpark learned block, every one-row
//! block) no longer drifts on that card. Otherwise each lane verifies as its
//! singleton does, exactly.
//! Each lane keeps its accepted prefix from its journal or its walk.
//!
//! A lane is never a conversation record: decode rows are not prefill rows
//! ([`crate::session`]), so a finished lane is freed.

use crate::arch_model::Inkling2Bundle;
use crate::dspark_body::TAP_ROW;
use crate::gpu::{DecodeHealth, Inkling2GpuState};
use crate::gpu_prefill::{
    forward_decode_device_head, forward_decode_gpu_taps, forward_lane_rows, forward_window_lanes,
    prefill_chunk_rows, prefill_supported, WindowHeadBuf, WindowLane,
};
use crate::spec_target::verify_window::{Ticket, VerifyWindow, MAX_WINDOW_ROWS};
use hipfire_config::LaneRowExact;
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::dspark_core::CommittedWindowDrafter;
use hipfire_runtime::lane_store::{
    stage_lanes, LaneAlloc, LaneBackingPolicy, LaneDrafter, LaneStateFamily, LaneStore,
};
use hipfire_runtime::mesh_family::{
    EpochRecipe, LaneCapture, LanePick, LaneRows, LaneSlots, LaneTransferError,
};
use hipfire_runtime::multi_gpu::executor::Result;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::{GreedyAccept, SpecScratch, SpecTarget, Speculator};
use rdna_compute::{DType, Gpu, GpuTensor};

/// One staged lane.
struct Lane {
    /// The lane's request state (only its request fields are used).
    state: Inkling2GpuState,
    /// The lane's exact-window journal (window lanes only).
    journal: Option<VerifyWindow>,
    /// The lane window the shared verify opened and its accept closes.
    ticket: Option<Ticket>,
    /// The verify walked the block by C1 rows: the state holds exactly the
    /// consumed rows, so the accept publishes no journal.
    walked: bool,
}

/// Inkling-2's lane state beside the runtime's [`LaneStore`].
pub struct Inkling2Lanes {
    lanes: Vec<Lane>,
    /// The load runs the blocked prefill over `>= 2` rows, so an epoch of
    /// 2+ shared AR rows runs [`forward_lane_rows`] in one forward.
    mixed: bool,
    /// `serve.batch_exact`: an exact mode verifies each lane as its singleton.
    exact: LaneRowExact,
    /// `[lanes * MAX_WINDOW_ROWS, vocab]` head of the shared window (window
    /// lanes only).
    window_head: Option<WindowHeadBuf>,
    /// The target a window lane's drafter receives: the lane drafters draft
    /// from their own context and never call it.
    draft_target: DraftTarget,
}

impl Inkling2Lanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            if let Some(journal) = lane.journal {
                journal.free(gpu);
            }
            if lane.state.decode_health() == DecodeHealth::Quarantined {
                // Unproven device retirement: never return its buffers to the pool.
                std::mem::forget(lane.state);
            } else {
                lane.state.free_gpu(gpu);
            }
        }
        if let Some(head) = self.window_head {
            head.free(gpu);
        }
    }
}

/// Copy a host logits row into the device tensor `logits`.
pub(crate) fn upload_row(gpu: &mut Gpu, row: &[f32], logits: &GpuTensor) -> Result<()> {
    // SAFETY: an f32 slice viewed as its bytes (no padding, u8 align 1).
    let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row.len() * 4) };
    gpu.memcpy_htod_auto(&logits.buf, bytes)
        .map_err(|e| format!("inkling2 logits upload: {e:?}"))
}

/// Copy the request state of `src` (written rows, conv, host cursors) into
/// `dst`, a state of the same shape.
fn copy_request_state(
    gpu: &mut Gpu,
    dst: &mut Inkling2GpuState,
    src: &Inkling2GpuState,
) -> Result<()> {
    let position = src.seq_pos;
    for v in 0..src.visit_rows.len() {
        let ring = src.visit_rows[v];
        let planes = src.k_cache[v].iter().chain(&src.v_cache[v]);
        let targets = dst.k_cache[v].iter().chain(&dst.v_cache[v]);
        for (d, s) in targets.zip(planes) {
            let bytes = position.min(ring) * (s.byte_size() / ring);
            gpu.memcpy_dtod_at_auto(&d.buf, 0, &s.buf, 0, bytes)
                .map_err(|e| format!("inkling2 lane KV copy: {e:?}"))?;
        }
        gpu.memcpy_dtod_at_auto(
            &dst.conv[v].buf,
            0,
            &src.conv[v].buf,
            0,
            src.conv[v].byte_size(),
        )
        .map_err(|e| format!("inkling2 lane conv copy: {e:?}"))?;
    }
    dst.visit_cap.clone_from(&src.visit_cap);
    dst.visit_pos_tags.clone_from(&src.visit_pos_tags);
    dst.seq_pos = position;
    Ok(())
}

/// Borrow distinct `lanes[indices[k]]` mutably in the order of `indices`.
fn borrow_lanes_mut<'a>(lanes: &'a mut [Lane], indices: &[usize]) -> Result<Vec<&'a mut Lane>> {
    let mut order: Vec<(usize, usize)> = indices
        .iter()
        .enumerate()
        .map(|(pos, &idx)| (idx, pos))
        .collect();
    order.sort_unstable_by_key(|&(idx, _)| idx);
    for w in order.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(format!(
                "inkling2 lane epoch: duplicate lane index {} in one epoch",
                w[0].0
            ));
        }
    }
    let mut slots: Vec<Option<&'a mut Lane>> = (0..indices.len()).map(|_| None).collect();
    let mut next = 0usize;
    for (idx, lane) in lanes.iter_mut().enumerate() {
        if next < order.len() && order[next].0 == idx {
            slots[order[next].1] = Some(lane);
            next += 1;
        }
    }
    if next != order.len() {
        return Err("inkling2 lane epoch: lane index out of range".into());
    }
    Ok(slots.into_iter().map(|s| s.expect("filled")).collect())
}

/// The window lane `drafter` as its concrete type.
fn window_drafter(drafter: &mut dyn LaneDrafter) -> Result<&mut CommittedWindowDrafter> {
    drafter
        .as_any_mut()
        .and_then(|d| d.downcast_mut::<CommittedWindowDrafter>())
        .ok_or_else(|| "inkling2 window lanes run the committed DSpark drafter only".into())
}

/// Split `rows` of a window epoch into `(first row, row count, lane)` blocks:
/// each lane's rows are contiguous and at consecutive positions.
fn lane_blocks(rows: &LaneRows<'_>, n: usize) -> Result<Vec<(usize, usize, usize)>> {
    let slots = rows
        .row_slot
        .ok_or("inkling2 window rows carry no lane slots")?;
    if slots.len() != n || rows.positions.len() != n {
        return Err("inkling2 window rows: one slot and position per row".into());
    }
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new();
    for r in 0..n {
        match blocks.last_mut() {
            Some((start, len, lane))
                if *lane == slots[r] && rows.positions[r] == rows.positions[*start] + *len =>
            {
                *len += 1;
            }
            _ => {
                if blocks.iter().any(|&(_, _, lane)| lane == slots[r]) {
                    return Err(format!("inkling2 window rows: lane {} split", slots[r]));
                }
                blocks.push((r, 1, slots[r]));
            }
        }
    }
    Ok(blocks)
}

impl Inkling2Bundle {
    /// Stage `n` engine lanes on the runtime lane store, each a request state
    /// shaped like the resident one; `sampled` admits sampled AR requests.
    /// With `drafter` (the load's DFlash 2 or DSpark speculator) the lanes run
    /// its windows; a drafter that forks no lane refuses the whole staging.
    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        let windows = drafter.is_some();
        stage_lanes(self, gpu, n, sampled, drafter)?;
        if windows {
            if let Err(error) = self.stage_lane_windows(gpu) {
                if let Some(store) = self.gpu_state.as_mut().and_then(|gs| gs.lane_store.take()) {
                    store.free_gpu(gpu);
                }
                self.free_lane_state(gpu);
                return Err(error);
            }
        }
        Ok(())
    }

    /// The journal arena of every lane and the shared window head.
    fn stage_lane_windows(&mut self, gpu: &mut Gpu) -> Result<()> {
        let n = LaneStateFamily::lane_store(self).map_or(0, LaneStore::capacity);
        let rows = n * MAX_WINDOW_ROWS;
        if !prefill_supported(self, gpu) || prefill_chunk_rows(self, gpu) < rows {
            return Err(format!(
                "inkling2 window lanes need the blocked prefill over {rows} rows on {}",
                gpu.arch
            ));
        }
        let cfg = self.config.clone();
        let staged = self
            .gpu_state
            .as_mut()
            .and_then(|gs| gs.lanes.as_mut())
            .ok_or("inkling2 window lanes: no lane state")?;
        staged.window_head = Some(WindowHeadBuf::new(
            gpu,
            rows,
            cfg.vocab_size,
            cfg.unpadded_vocab_size,
        )?);
        for lane in &mut staged.lanes {
            lane.journal = Some(VerifyWindow::for_lane(&cfg, &lane.state, gpu)?);
        }
        Ok(())
    }

    /// The staged lanes' `sampled` flag; `None` without lanes.
    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        LaneStateFamily::lane_store(self).map(LaneStore::sampled)
    }

    /// The `serve.batch_exact` ack of the staged lanes; `None` without lanes.
    /// A window epoch of 2+ lanes shares one forward only with
    /// `serve.batch_exact` off, and those rows can drift from the singleton
    /// (whose walk is not the window's arithmetic).
    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        let store = LaneStateFamily::lane_store(self)?;
        Some(hipfire_runtime::lane_store::lane_rows_exact(
            store.shared(),
            hipfire_runtime::mesh_family::MeshLanes::windows(self),
            false,
            store.sampled(),
            store.exact(),
            row_budget,
        ))
    }

    fn staged_mut(&mut self) -> Result<&mut Inkling2Lanes> {
        self.gpu_state
            .as_mut()
            .and_then(|gs| gs.lanes.as_mut())
            .ok_or_else(|| "no inkling2 engine lanes staged".into())
    }
}

/// One AR lane epoch on the staged lanes; the resident position is kept. A
/// shared [`EpochRecipe::LaneRows`] epoch of 2+ rows on a `mixed` load runs
/// one [`forward_lane_rows`]; every other row runs the one-row eager decode on
/// its lane.
pub(crate) fn run_lane_epoch(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("inkling2 AR lanes capture the one-row head".into());
    };
    let slots = rows
        .row_slot
        .ok_or("inkling2 lanes address each row by its lane")?;
    let n = tokens.len();
    if picks.len() < n || slots.len() != n || rows.positions.len() != n {
        return Err("inkling2 lane epoch needs one pick, slot and position per row".into());
    }
    let mut staged = bundle
        .gpu_state
        .as_mut()
        .and_then(|gs| gs.lanes.take())
        .ok_or("no inkling2 engine lanes staged")?;
    let result = (|| -> Result<()> {
        for (r, &lane) in slots.iter().enumerate() {
            let at = staged
                .lanes
                .get(lane)
                .ok_or_else(|| format!("inkling2 lane {lane} is not staged"))?
                .state
                .seq_pos;
            if at != rows.positions[r] {
                return Err(format!(
                    "inkling2 lane {lane} sits at {at}, not at its epoch position {}",
                    rows.positions[r]
                ));
            }
        }
        if staged.mixed && n >= 2 && rows.recipe == EpochRecipe::LaneRows {
            let gw = bundle
                .gpu_weights
                .as_ref()
                .ok_or("inkling2 lane decode: no GPU weights")?;
            let gs = bundle
                .gpu_state
                .as_ref()
                .ok_or("inkling2 lane decode: no GPU state")?;
            let scratch = gs
                .prefill_scratch
                .as_ref()
                .ok_or("inkling2 lane decode: no prefill scratch")?;
            let routes = gs.prefill_routes;
            let mut lanes = borrow_lanes_mut(&mut staged.lanes, slots)?;
            let mut states: Vec<&mut Inkling2GpuState> =
                lanes.iter_mut().map(|lane| &mut lane.state).collect();
            return forward_lane_rows(
                &bundle.config,
                gw,
                scratch,
                routes,
                gpu,
                &mut states,
                tokens,
                &picks[..n],
                output,
            );
        }
        let vocab = bundle.config.unpadded_vocab_size;
        for (r, (&token, &lane)) in tokens.iter().zip(slots).enumerate() {
            let state = &mut staged.lanes[lane].state;
            let gs = bundle
                .gpu_state
                .as_mut()
                .ok_or("inkling2 lane: no GPU state")?;
            gs.swap_request_state(state);
            let position = gs.seq_pos;
            let dst = output.logits.try_sub_offset(r * vocab, vocab)?;
            let out = forward_decode_device_head(bundle, gpu, token, position, &dst).and_then(
                |()| match (picks[r], output.top1) {
                    (LanePick::Top1, Some(top1)) => {
                        let slot = GpuTensor {
                            buf: top1.buf.byte_view(r * 4, 4),
                            shape: vec![4],
                            dtype: DType::Raw,
                        };
                        gpu.argmax_f32_batched(&dst, &slot, vocab, 1)
                            .map_err(|e| format!("inkling2 lane argmax: {e:?}"))
                    }
                    (LanePick::Top1, None) => Err("inkling2 lane row has no argmax slot".into()),
                    _ => Ok(()),
                },
            );
            if let Some(gs) = bundle.gpu_state.as_mut() {
                gs.swap_request_state(state);
            }
            out?;
        }
        Ok(())
    })();
    if let Some(gs) = bundle.gpu_state.as_mut() {
        gs.lanes = Some(staged);
    }
    result
}

impl LaneStateFamily for Inkling2Bundle {
    /// Lanes own their state ([`LaneBackingPolicy::DescriptorSwap`]): no
    /// slot-owned arena.
    fn lane_slots(&self, _gpu: &mut Gpu, _n: usize) -> Result<LaneSlots> {
        Ok(LaneSlots {
            arenas: Vec::new(),
            lane_capacity: self.gpu_state.as_ref().map_or(0, |gs| gs.max_seq),
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        _slots: &LaneSlots,
        exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        if n == 0 {
            return Err("inkling2 engine lanes need at least one lane".into());
        }
        let mixed = prefill_supported(self, gpu)
            && (2..=64).contains(&n)
            && prefill_chunk_rows(self, gpu) >= n;
        let cfg = self.config.clone();
        let eos = self.eos_tok;
        let gs = self
            .gpu_state
            .as_mut()
            .ok_or("inkling2 engine lanes need the GPU state")?;
        if gs.lanes.is_some() {
            return Err("inkling2 engine lanes are already staged".into());
        }
        let mut staged = Inkling2Lanes {
            lanes: Vec::with_capacity(n),
            mixed,
            exact,
            window_head: None,
            draft_target: DraftTarget {
                eos,
                ctx: gs.max_seq,
            },
        };
        for _ in 0..n {
            match Inkling2GpuState::new_with_max_seq(gpu, &cfg, gs.max_seq, gs.kv_codec) {
                Ok(mut state) => {
                    state.attn_fa2 = gs.attn_fa2;
                    staged.lanes.push(Lane {
                        state,
                        journal: None,
                        ticket: None,
                        walked: false,
                    });
                }
                Err(e) => {
                    staged.free_gpu(gpu);
                    return Err(format!("inkling2 lane state: {e}"));
                }
            }
        }
        gs.lanes = Some(staged);
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::DescriptorSwap,
            shared: mixed,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(staged) = self.gpu_state.as_mut().and_then(|gs| gs.lanes.take()) {
            staged.free_gpu(gpu);
        }
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.gpu_state.as_ref()?.lane_store.as_ref()
    }

    /// Lanes stage only on a load with its GPU state, which it keeps until
    /// it is freed.
    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self
            .gpu_state
            .as_mut()
            .expect("inkling2 engine lanes live in the GPU state")
            .lane_store
    }

    /// Copy the resident request into lane `lane`; the prompt's snapshots
    /// publish now (as on a client cancel), and the resident state resets.
    /// The resident buffers never move, so a decode graph captured on them
    /// stays valid.
    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
        _prompt: &[u32],
        _ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = crate::mesh_family::device(gpus)?;
        let gs = self
            .gpu_state
            .as_mut()
            .ok_or("inkling2 park: no GPU state")?;
        gs.check_decode_health()
            .map_err(|e| LaneTransferError::Refused(e.into()))?;
        if gs.verify_open {
            return Err(LaneTransferError::Refused(
                "park: the resident state has an open verify window".into(),
            ));
        }
        if gs.seq_pos != rows {
            return Err(LaneTransferError::Refused(format!(
                "park: the resident state sits at {}, not after its {rows} rows",
                gs.seq_pos
            )));
        }
        let mut staged = gs.lanes.take().ok_or("no inkling2 engine lanes staged")?;
        let copied = match staged.lanes.get_mut(lane) {
            None => Err(LaneTransferError::Refused(format!(
                "inkling2 lane {lane} is not staged"
            ))),
            Some(slot) if slot.state.decode_health() == DecodeHealth::Quarantined => Err(
                LaneTransferError::Refused(format!("inkling2 lane {lane} is quarantined")),
            ),
            // A failed copy may have written the lane: it stays free, the
            // resident state is untouched. A window a failed epoch left open
            // closes first; a latched lane resets.
            Some(slot) => {
                if let Some(journal) = slot.journal.as_mut() {
                    journal.lane_close(&mut slot.state);
                }
                slot.ticket = None;
                let ready = if slot.state.check_decode_health().is_err() {
                    slot.state.reset_session_state(gpu)
                } else {
                    Ok(())
                };
                ready
                    .and_then(|()| copy_request_state(gpu, &mut slot.state, gs))
                    .map_err(LaneTransferError::Refused)
            }
        };
        gs.lanes = Some(staged);
        copied?;
        if let Some(session) = gs.session.as_mut() {
            session.publish_captures();
            session.forget_live();
        }
        gs.reset_session_state(gpu)
            .map_err(LaneTransferError::Transferred)?;
        self.state.seq_pos = 0;
        Ok(())
    }

    /// `true` routes every window epoch, a lone lane included, to
    /// [`LaneStateFamily::verify_window_lanes`] (which picks a shared window
    /// or the singleton's verify for each lane). It does not mean every verify
    /// row is exact: [`Inkling2Bundle::engine_lanes_exact`] acks the shared
    /// `off` window as not exact.
    fn exact_window_verify(&self) -> bool {
        true
    }

    /// The lane drafters draft from their own context: the target they get is
    /// a stand-in and never forwards.
    fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
        &mut self
            .gpu_state
            .as_mut()
            .and_then(|gs| gs.lanes.as_mut())
            .expect("a window epoch runs on staged lanes")
            .draft_target
    }

    fn verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<()> {
        Err("inkling2 window lanes verify through their own drafters".into())
    }

    /// Verify each lane's block. With `serve.batch_exact` off and 2+ lanes,
    /// all blocks run as one exact window forward (each row bitwise the row
    /// of that lane's singleton window; a block the singleton walks drifts).
    /// Otherwise each lane takes its singleton's verify: the C1 walk for a
    /// block the singleton walks, a one-lane window for the others.
    fn verify_window_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
        picks: &mut Vec<u32>,
        drafters: &mut [&mut dyn LaneDrafter],
    ) -> Result<()> {
        picks.clear();
        if !matches!(rows.capture, LaneCapture::Own) {
            return Err("inkling2 window lanes capture into their drafters".into());
        }
        let blocks = lane_blocks(rows, tokens.len())?;
        if blocks.len() != drafters.len() {
            return Err(format!(
                "inkling2 window: {} lane blocks for {} drafters",
                blocks.len(),
                drafters.len()
            ));
        }
        let mut typed = Vec::with_capacity(drafters.len());
        for (drafter, &(start, len, lane)) in drafters.iter_mut().zip(&blocks) {
            let d = window_drafter(&mut **drafter)?;
            if d.block() != Some((rows.positions[start], &tokens[start..start + len])) {
                return Err(format!(
                    "inkling2 window lane {lane}: the block is not its draft"
                ));
            }
            typed.push(d);
        }
        let shared = self.staged_mut()?.exact == LaneRowExact::Off && blocks.len() >= 2;
        if shared {
            return window_lanes(self, gpu, tokens, rows.positions, &blocks, &mut typed);
        }
        let eos = self.eos_tok;
        for (i, &(start, len, lane)) in blocks.iter().enumerate() {
            let one = &mut typed[i..=i];
            if !one[0].walks() {
                window_lanes(self, gpu, tokens, rows.positions, &blocks[i..=i], one)?;
                continue;
            }
            let ids = &tokens[start..start + len];
            let capture = one[0].capture();
            // A view: the walk writes the drafter's capture through `self`.
            let capture = GpuTensor {
                buf: capture.buf.byte_view(0, capture.buf.size()),
                shape: capture.shape.clone(),
                dtype: capture.dtype,
            };
            let walked = walk_lane(self, gpu, lane, rows.positions[start], ids, &capture, eos)?;
            one[0].set_picks(walked)?;
            self.staged_mut()?.lanes[lane].walked = true;
        }
        Ok(())
    }

    /// Accept lane `lane`'s verified block with its drafter and keep the
    /// consumed rows (the seed and every accepted draft) from its journal.
    fn accept_window(
        &mut self,
        gpu: &mut Gpu,
        lane: usize,
        drafter: &mut dyn LaneDrafter,
        _block: &[u32],
    ) -> Result<GreedyAccept> {
        let eos = self.eos_tok;
        let d = window_drafter(drafter)?;
        let staged = self.staged_mut()?;
        let slot = staged
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("inkling2 lane {lane} is not staged"))?;
        if std::mem::take(&mut slot.walked) {
            // The walk forwarded exactly the consumed rows.
            return d.accept(gpu, eos);
        }
        let ticket = slot
            .ticket
            .take()
            .ok_or_else(|| format!("inkling2 window lane {lane} has no verified window"))?;
        let journal = slot
            .journal
            .as_mut()
            .ok_or_else(|| format!("inkling2 window lane {lane} has no journal"))?;
        let accepted = d.accept(gpu, eos);
        let keep = accepted.as_ref().map_or(0, |acc| acc.accepted + 1);
        match journal.lane_publish(gpu, &mut slot.state, &ticket, keep) {
            Ok(()) => accepted,
            Err(e) => {
                let _ = journal.lane_abort(gpu, &mut slot.state);
                Err(e)
            }
        }
    }
}

/// Run `blocks` (`(first row, rows, lane)` of `tokens`) as one exact window:
/// open each lane's journal, run the shared forward, give each drafter its
/// rows' picks. On a failure every lane is restored to its entry state.
fn window_lanes(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tokens: &[u32],
    positions: &[usize],
    blocks: &[(usize, usize, usize)],
    typed: &mut [&mut CommittedWindowDrafter],
) -> Result<()> {
    let Inkling2Bundle {
        config,
        gpu_weights,
        gpu_state,
        ..
    } = bundle;
    let gw = gpu_weights
        .as_ref()
        .ok_or("inkling2 window lanes: no GPU weights")?;
    let gs = gpu_state
        .as_mut()
        .ok_or("inkling2 window lanes: no GPU state")?;
    let routes = gs.prefill_routes;
    let scratch = gs
        .prefill_scratch
        .as_ref()
        .ok_or("inkling2 window lanes: no prefill scratch")?;
    let staged = gs.lanes.as_mut().ok_or("no inkling2 engine lanes staged")?;
    let head = staged
        .window_head
        .as_ref()
        .ok_or("inkling2 window lanes: no window head")?;
    let indices: Vec<usize> = blocks.iter().map(|&(_, _, lane)| lane).collect();
    let mut lanes = borrow_lanes_mut(&mut staged.lanes, &indices)?;
    // Open every lane's window; on a refusal close those already open.
    for (i, &(start, len, lane)) in blocks.iter().enumerate() {
        let slot = &mut *lanes[i];
        let journal = slot
            .journal
            .as_mut()
            .ok_or_else(|| format!("inkling2 window lane {lane} has no journal"))?;
        match journal.lane_open(
            gpu,
            &mut slot.state,
            positions[start],
            &tokens[start..start + len],
        ) {
            Ok(ticket) => slot.ticket = Some(ticket),
            Err(e) => {
                for opened in &mut lanes[..i] {
                    let journal = opened.journal.as_mut().expect("opened above");
                    let _ = journal.lane_abort(gpu, &mut opened.state);
                    opened.ticket = None;
                }
                return Err(e);
            }
        }
    }
    let ran = {
        let mut window: Vec<WindowLane<'_>> = lanes
            .iter_mut()
            .zip(blocks)
            .zip(typed.iter())
            .map(|((slot, &(start, len, _)), d)| WindowLane {
                journal: slot.journal.as_ref().expect("opened above").lane_journal(),
                state: &mut slot.state,
                ids: &tokens[start..start + len],
                taps: d.capture(),
            })
            .collect();
        forward_window_lanes(config, gw, scratch, routes, gpu, &mut window, head)
    };
    let rows: usize = blocks.iter().map(|&(_, len, _)| len).sum();
    let marked = ran.and_then(|()| {
        for slot in lanes.iter_mut() {
            let ticket = slot.ticket.as_ref().expect("opened above");
            slot.journal
                .as_mut()
                .expect("opened above")
                .lane_ran(&mut slot.state, ticket)?;
        }
        head.read_picks(gpu, rows)
    });
    let all = match marked {
        Ok(all) => all,
        Err(e) => {
            for (slot, d) in lanes.iter_mut().zip(typed.iter_mut()) {
                if let Some(journal) = slot.journal.as_mut() {
                    let _ = journal.lane_abort(gpu, &mut slot.state);
                }
                slot.ticket = None;
                d.clear_window();
            }
            return Err(e);
        }
    };
    // The window's rows are the blocks' rows in block order.
    let mut row0 = 0;
    for (d, &(_, len, _)) in typed.iter_mut().zip(blocks) {
        d.set_picks(all[row0..row0 + len].to_vec())?;
        row0 += len;
    }
    Ok(())
}

/// The singleton walk of `block` on lane `lane` at `position`: forward the
/// seed, then each draft while it equals the pick after the row before
/// (stopping after an accepted EOS), each row the tapped C1 decode on the
/// lane's state with its taps at its row of `taps`. Rows past the walk pick
/// `u32::MAX` (the greedy acceptance never reads them). The lane state then
/// holds exactly the consumed rows.
fn walk_lane(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    lane: usize,
    position: usize,
    block: &[u32],
    taps: &GpuTensor,
    eos: u32,
) -> Result<Vec<u32>> {
    let mut staged = bundle
        .gpu_state
        .as_mut()
        .and_then(|gs| gs.lanes.take())
        .ok_or("no inkling2 engine lanes staged")?;
    let result = (|| -> Result<Vec<u32>> {
        let state = &mut staged
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("inkling2 lane {lane} is not staged"))?
            .state;
        if state.seq_pos != position {
            return Err(format!(
                "inkling2 window lane {lane} sits at {}, not at its block position {position}",
                state.seq_pos
            ));
        }
        if taps.buf.size() < block.len() * TAP_ROW * 4 {
            return Err("inkling2 window lane: the walk's tap rows are short".into());
        }
        let gs = bundle
            .gpu_state
            .as_mut()
            .ok_or("inkling2 lane: no GPU state")?;
        gs.swap_request_state(state);
        let mut picks = vec![u32::MAX; block.len()];
        let walked = (|| -> Result<()> {
            for (i, &token) in block.iter().enumerate() {
                let row = GpuTensor {
                    buf: taps.buf.byte_view(i * TAP_ROW * 4, TAP_ROW * 4),
                    shape: vec![TAP_ROW],
                    dtype: DType::F32,
                };
                let logits = forward_decode_gpu_taps(bundle, gpu, token, position + i, &row)?;
                let pick = hipfire_runtime::llama::argmax(&logits);
                picks[i] = pick;
                let accepted_eos = i > 0 && token == eos;
                if accepted_eos || block.get(i + 1) != Some(&pick) {
                    break;
                }
            }
            Ok(())
        })();
        if let Some(gs) = bundle.gpu_state.as_mut() {
            gs.swap_request_state(state);
        }
        walked.map(|()| picks)
    })();
    if let Some(gs) = bundle.gpu_state.as_mut() {
        gs.lanes = Some(staged);
    }
    result
}

/// The stand-in target of a window lane's drafter ([`CommittedWindowDrafter`]
/// drafts from its own committed context). Every forward refuses.
struct DraftTarget {
    eos: u32,
    ctx: usize,
}

const DRAFT_ONLY: &str = "inkling2 window lane target: drafters do not forward the target";

impl SpecTarget for DraftTarget {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn reset_recurrent(&mut self, _gpu: &mut Gpu) -> std::result::Result<(), String> {
        Err(DRAFT_ONLY.into())
    }

    fn new_spec_scratch(
        &mut self,
        _gpu: &mut Gpu,
        _block_size: usize,
    ) -> std::result::Result<Box<dyn SpecScratch>, String> {
        Err(DRAFT_ONLY.into())
    }

    fn spec_advance(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _start_pos: usize,
        _reset: bool,
        _abort: &dyn Fn() -> bool,
        _logits_out: Option<&mut Vec<f32>>,
    ) -> std::result::Result<hipfire_runtime::spec::SpecAdvance, String> {
        Err(DRAFT_ONLY.into())
    }

    fn verify_block(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        _position: usize,
        _scratch: &mut dyn SpecScratch,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> std::result::Result<Vec<u32>, String> {
        Err(DRAFT_ONLY.into())
    }

    fn commit_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        _accepted: usize,
        _position: usize,
        _scratch: &mut dyn SpecScratch,
    ) -> std::result::Result<(), String> {
        Err(DRAFT_ONLY.into())
    }

    fn eos_token(&self) -> u32 {
        self.eos
    }

    fn ctx_capacity(&self) -> usize {
        self.ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stub_lanes(n: usize) -> Vec<Lane> {
        (0..n)
            .map(|pos| {
                let mut state = Inkling2GpuState::cpu_stub();
                state.seq_pos = pos * 10 + 1;
                Lane {
                    state,
                    journal: None,
                    ticket: None,
                    walked: false,
                }
            })
            .collect()
    }

    #[test]
    fn borrow_lanes_mut_reorders_and_rejects_duplicates_and_oob() {
        let mut lanes = stub_lanes(4);
        {
            let mut borrowed = borrow_lanes_mut(&mut lanes, &[3, 1, 0]).unwrap();
            let positions: Vec<usize> = borrowed.iter().map(|l| l.state.seq_pos).collect();
            assert_eq!(positions, vec![31, 11, 1]);
            borrowed[0].state.seq_pos += 100;
            borrowed[1].state.seq_pos += 200;
            borrowed[2].state.seq_pos += 300;
        }
        assert_eq!(lanes[3].state.seq_pos, 131);
        assert_eq!(lanes[1].state.seq_pos, 211);
        assert_eq!(lanes[0].state.seq_pos, 301);
        assert_eq!(lanes[2].state.seq_pos, 21);
        let dup = borrow_lanes_mut(&mut lanes, &[2, 0, 2])
            .err()
            .expect("duplicate lane index should fail");
        assert!(dup.contains("duplicate"), "{dup}");
        let oob = borrow_lanes_mut(&mut lanes, &[1, 4])
            .err()
            .expect("out-of-range lane index should fail");
        assert!(oob.contains("out of range"), "{oob}");
    }

    fn rows<'a>(
        slots: &'a [usize],
        positions: &'a [usize],
        lane_slots: &'a LaneSlots,
    ) -> LaneRows<'a> {
        LaneRows {
            recipe: EpochRecipe::LaneRows,
            slots: lane_slots,
            capture: LaneCapture::Own,
            positions,
            row_slot: Some(slots),
            active_mask: u64::MAX,
        }
    }

    #[test]
    fn lane_blocks_split_rows_by_lane_and_refuse_a_split_lane() {
        let lane_slots = LaneSlots {
            arenas: Vec::new(),
            lane_capacity: 64,
        };
        let slots = [2, 2, 2, 0, 3, 3];
        let positions = [40, 41, 42, 7, 9, 10];
        let blocks = lane_blocks(&rows(&slots, &positions, &lane_slots), 6).unwrap();
        assert_eq!(blocks, vec![(0, 3, 2), (3, 1, 0), (4, 2, 3)]);
        // A lane whose rows come back after another lane's is refused.
        let slots = [2, 0, 2];
        let positions = [40, 7, 41];
        assert!(lane_blocks(&rows(&slots, &positions, &lane_slots), 3).is_err());
        // A gap in a lane's positions starts a block the lane already holds.
        let slots = [1, 1];
        let positions = [5, 7];
        assert!(lane_blocks(&rows(&slots, &positions, &lane_slots), 2).is_err());
    }
}

/// The exact window lanes against the singleton window, on a GPU:
/// `INKLING2_MQ4=<typed-XTS .hfq> cargo test -p hipfire-arch-inkling2 --lib
/// lanes::hw -- --ignored --test-threads=1`.
#[cfg(test)]
mod hw {
    use super::*;
    use crate::arch_model::Inkling2State;
    use crate::config::Inkling2Config;
    use crate::dspark_body::TAP_ROW;
    use crate::gpu::{upload, Inkling2KvCodec};
    use crate::gpu_prefill::{forward_decode_gpu_taps, forward_prefill_gpu, PrefillLogits};
    use crate::weights::Inkling2Weights;
    use hipfire_runtime::arch_model::ArchModel;
    use hipfire_runtime::hfq::HfqFile;

    const MAX_SEQ: usize = 1024;

    fn load(gpu: &mut Gpu, codec: Inkling2KvCodec) -> Inkling2Bundle {
        let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
        let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
        let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
        let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
        let (gw, gs) = upload(&weights, &cfg, gpu, MAX_SEQ, codec).expect("upload");
        Inkling2Bundle {
            config: cfg,
            weights,
            state: Inkling2State { seq_pos: 0 },
            eos_tok: 200006,
            gpu_weights: Some(gw),
            gpu_state: Some(gs),
        }
    }

    /// Deterministic ids inside the vocabulary.
    fn ids(seed: u64, n: usize) -> Vec<u32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) % 199_000) as u32 + 100
            })
            .collect()
    }

    /// A request state of the load's shape, prefilled with `prompt`.
    fn prefilled(b: &mut Inkling2Bundle, gpu: &mut Gpu, prompt: &[u32]) -> Inkling2GpuState {
        let gs = b.gpu_state.as_ref().unwrap();
        let mut state =
            Inkling2GpuState::new_with_max_seq(gpu, &b.config, gs.max_seq, gs.kv_codec).unwrap();
        state.attn_fa2 = gs.attn_fa2;
        b.gpu_state.as_mut().unwrap().swap_request_state(&mut state);
        forward_prefill_gpu(b, gpu, prompt, 0, PrefillLogits::None).expect("prefill");
        b.gpu_state.as_mut().unwrap().swap_request_state(&mut state);
        state
    }

    /// The committed request state: conv histories, the K/V rows a later row
    /// can read (`min(seq_pos, ring)` per visit; pooled buffers hold other
    /// bytes past them), cursors and tags.
    fn snapshot(gpu: &mut Gpu, gs: &Inkling2GpuState) -> Vec<Vec<u8>> {
        let mut out =
            vec![format!("{} {:?} {:?}", gs.seq_pos, gs.visit_cap, gs.visit_pos_tags).into_bytes()];
        for v in 0..gs.conv.len() {
            out.push(gpu.download_raw_bytes(&gs.conv[v]).expect("conv download"));
            let ring = gs.visit_rows[v];
            for t in gs.k_cache[v].iter().chain(&gs.v_cache[v]) {
                let mut plane = gpu.download_raw_bytes(t).expect("KV download");
                plane.truncate(gs.seq_pos.min(ring) * (t.byte_size() / ring));
                out.push(plane);
            }
        }
        out
    }

    /// Lanes of different positions and block widths share one window: each
    /// lane's picks, taps and published state are bitwise those of its
    /// singleton window (the verify the singleton route runs for a block of
    /// 2+ rows that windows). Every mismatch is reported. A block the
    /// singleton walks takes the per-lane walk in an exact mode instead.
    #[test]
    #[ignore = "needs a GPU and INKLING2_MQ4"]
    fn window_lanes_are_bitwise_the_singleton_windows() {
        let mut gpu = Gpu::init().expect("gpu init");
        let mut bad = Vec::new();
        for codec in [Inkling2KvCodec::F16, Inkling2KvCodec::Q8] {
            let mut b = load(&mut gpu, codec);
            // (prompt rows, block rows, kept rows): ring wraps on the SWA
            // visits, a full keep, an all-rejected block, a two-row block.
            let shape = [
                (700usize, 8usize, 3usize),
                (101, 5, 5),
                (64, 8, 1),
                (12, 2, 1),
            ];
            let cfg = b.config.clone();
            let mut want = Vec::new();
            let mut tests = Vec::new();
            for (l, &(p, rows, keep)) in shape.iter().enumerate() {
                let prompt = ids(17 + l as u64, p);
                let block = ids(99 + l as u64, rows);
                // The singleton window over the lane's prompt: the verify the
                // singleton route runs for a block of 2+ rows that windows.
                let mut reference = prefilled(&mut b, &mut gpu, &prompt);
                b.gpu_state
                    .as_mut()
                    .unwrap()
                    .swap_request_state(&mut reference);
                let mut w = VerifyWindow::new(&b, &mut gpu, MAX_WINDOW_ROWS).unwrap();
                w.set_sites(Some(crate::spec_target::COPY_WINDOW_SITES));
                let taps = gpu.alloc_tensor(&[rows * TAP_ROW], DType::F32).unwrap();
                let ticket = w.prepare(&mut b, &mut gpu, p, &block).unwrap();
                let picks = w
                    .enqueue(
                        &mut b,
                        &mut gpu,
                        &ticket,
                        crate::spec_target::verify_window::HeadOut::Picks,
                        Some(&taps),
                    )
                    .unwrap()
                    .picks;
                w.publish_prefix(&mut b, &mut gpu, &ticket, keep).unwrap();
                w.finalize(&mut b).unwrap();
                let tap_rows = gpu.download_f32(&taps).unwrap();
                b.gpu_state
                    .as_mut()
                    .unwrap()
                    .swap_request_state(&mut reference);
                want.push((picks, tap_rows, snapshot(&mut gpu, &reference)));
                w.free(&mut gpu);
                let _ = gpu.free_tensor(taps);
                reference.free_gpu(&mut gpu);
                tests.push((prefilled(&mut b, &mut gpu, &prompt), block, keep));
            }
            // The lanes: one shared window over every lane's block.
            let mut journals: Vec<VerifyWindow> = tests
                .iter()
                .map(|(state, ..)| VerifyWindow::for_lane(&cfg, state, &mut gpu).unwrap())
                .collect();
            let taps: Vec<GpuTensor> = tests
                .iter()
                .map(|(_, block, _)| {
                    gpu.alloc_tensor(&[block.len() * TAP_ROW], DType::F32)
                        .unwrap()
                })
                .collect();
            let total: usize = tests.iter().map(|(_, block, _)| block.len()).sum();
            let head = WindowHeadBuf::new(&mut gpu, total, cfg.vocab_size, cfg.unpadded_vocab_size)
                .unwrap();
            let tickets: Vec<Ticket> = tests
                .iter_mut()
                .zip(&mut journals)
                .map(|((state, block, _), w)| {
                    let p = state.seq_pos;
                    w.lane_open(&mut gpu, state, p, block).unwrap()
                })
                .collect();
            {
                let gw = b.gpu_weights.as_ref().unwrap();
                let gs = b.gpu_state.as_ref().unwrap();
                let mut lanes: Vec<WindowLane<'_>> = tests
                    .iter_mut()
                    .zip(&journals)
                    .zip(&taps)
                    .map(|(((state, block, _), w), t)| WindowLane {
                        state,
                        ids: block,
                        journal: w.lane_journal(),
                        taps: t,
                    })
                    .collect();
                forward_window_lanes(
                    &cfg,
                    gw,
                    gs.prefill_scratch.as_ref().unwrap(),
                    gs.prefill_routes,
                    &mut gpu,
                    &mut lanes,
                    &head,
                )
                .unwrap();
            }
            let picks = head.read_picks(&gpu, total).unwrap();
            let mut row0 = 0;
            for (l, (((state, block, keep), w), ticket)) in tests
                .iter_mut()
                .zip(&mut journals)
                .zip(&tickets)
                .enumerate()
            {
                let rows = block.len();
                w.lane_ran(state, ticket).unwrap();
                w.lane_publish(&mut gpu, state, ticket, *keep).unwrap();
                let (want_picks, want_taps, want_state) = &want[l];
                if picks[row0..row0 + rows] != want_picks[..] {
                    bad.push(format!(
                        "{codec:?} lane {l} picks {:?} != singleton {want_picks:?}",
                        &picks[row0..row0 + rows]
                    ));
                }
                let got_taps = gpu.download_f32(&taps[l]).unwrap();
                if let Some(i) = got_taps
                    .iter()
                    .zip(want_taps)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                {
                    let diffs = got_taps
                        .iter()
                        .zip(want_taps)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let max = got_taps
                        .iter()
                        .zip(want_taps)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let e = cfg.n_embd;
                    bad.push(format!(
                        "{codec:?} lane {l} taps: first row {} tap {} ch {} ({} vs singleton {}), {diffs} differ, max |d| {max}",
                        i / TAP_ROW,
                        (i % TAP_ROW) / e,
                        i % e,
                        got_taps[i],
                        want_taps[i]
                    ));
                }
                let got_state = snapshot(&mut gpu, state);
                if let Some(t) = (0..got_state.len()).find(|&t| got_state[t] != want_state[t]) {
                    bad.push(format!(
                        "{codec:?} lane {l} state: first tensor {t} differs"
                    ));
                }
                row0 += rows;
            }
            head.free(&mut gpu);
            for t in taps {
                let _ = gpu.free_tensor(t);
            }
            for w in journals {
                w.free(&mut gpu);
            }
            for (state, ..) in tests {
                state.free_gpu(&mut gpu);
            }
            Box::new(b).free_gpu(&mut gpu);
        }
        for line in &bad {
            eprintln!("MISMATCH {line}");
        }
        assert!(
            bad.is_empty(),
            "{} mismatches against the singleton windows",
            bad.len()
        );
    }

    /// HIPF-2014 acceptance (kept by HIPF-2273): the shared window lanes
    /// against the C1 rows. The reference is the singleton route's walk (each
    /// row the tapped one-row decode `forward_decode_gpu_taps`), ported from
    /// `339ae20cae`. On gfx1151 the window's dense and head sites run the
    /// hipcc N-column tile (HIPF-2273; before it the per-row C1 call), bitwise
    /// the C1 singleton either way, so every lane's picks, taps and published
    /// state must be bitwise the C1 rows.
    #[test]
    #[ignore = "needs a GPU and INKLING2_MQ4"]
    fn window_lanes_are_bitwise_the_c1_rows() {
        let mut gpu = Gpu::init().expect("gpu init");
        let mut bad = Vec::new();
        for codec in [Inkling2KvCodec::F16, Inkling2KvCodec::Q8] {
            let mut b = load(&mut gpu, codec);
            // (prompt rows, block rows, kept rows): ring wraps on the SWA
            // visits, a full keep, an all-rejected block, a seed-only block.
            let shape = [
                (700usize, 8usize, 3usize),
                (101, 5, 5),
                (64, 8, 1),
                (12, 1, 1),
            ];
            let cfg = b.config.clone();
            let mut want = Vec::new();
            let mut tests = Vec::new();
            for (l, &(p, rows, keep)) in shape.iter().enumerate() {
                let prompt = ids(17 + l as u64, p);
                let block = ids(99 + l as u64, rows);
                // The singleton route verifies by C1 rows (the walk; a one-row
                // block never takes the window): each row's pick and taps, and
                // the state after the kept rows.
                let mut reference = prefilled(&mut b, &mut gpu, &prompt);
                b.gpu_state
                    .as_mut()
                    .unwrap()
                    .swap_request_state(&mut reference);
                let taps = gpu.alloc_tensor(&[TAP_ROW], DType::F32).unwrap();
                let (mut picks, mut tap_rows, mut kept, mut c1_logits) =
                    (Vec::new(), Vec::new(), None, Vec::new());
                for (i, &token) in block.iter().enumerate() {
                    let logits = forward_decode_gpu_taps(&mut b, &mut gpu, token, p + i, &taps)
                        .expect("C1 row");
                    picks.push(hipfire_runtime::llama::argmax(&logits));
                    c1_logits.push(logits);
                    tap_rows.extend(gpu.download_f32(&taps).unwrap());
                    if i + 1 == keep {
                        kept = Some(snapshot(&mut gpu, b.gpu_state.as_ref().unwrap()));
                    }
                }
                b.gpu_state
                    .as_mut()
                    .unwrap()
                    .swap_request_state(&mut reference);
                want.push((picks, tap_rows, kept.expect("keep <= rows"), c1_logits));
                let _ = gpu.free_tensor(taps);
                reference.free_gpu(&mut gpu);
                tests.push((prefilled(&mut b, &mut gpu, &prompt), block, keep));
            }
            // The lanes: one shared window over every lane's block.
            let mut journals: Vec<VerifyWindow> = tests
                .iter()
                .map(|(state, ..)| VerifyWindow::for_lane(&cfg, state, &mut gpu).unwrap())
                .collect();
            let taps: Vec<GpuTensor> = tests
                .iter()
                .map(|(_, block, _)| {
                    gpu.alloc_tensor(&[block.len() * TAP_ROW], DType::F32)
                        .unwrap()
                })
                .collect();
            let total: usize = tests.iter().map(|(_, block, _)| block.len()).sum();
            let head = WindowHeadBuf::new(&mut gpu, total, cfg.vocab_size, cfg.unpadded_vocab_size)
                .unwrap();
            let tickets: Vec<Ticket> = tests
                .iter_mut()
                .zip(&mut journals)
                .map(|((state, block, _), w)| {
                    let p = state.seq_pos;
                    w.lane_open(&mut gpu, state, p, block).unwrap()
                })
                .collect();
            {
                let gw = b.gpu_weights.as_ref().unwrap();
                let gs = b.gpu_state.as_ref().unwrap();
                let mut lanes: Vec<WindowLane<'_>> = tests
                    .iter_mut()
                    .zip(&journals)
                    .zip(&taps)
                    .map(|(((state, block, _), w), t)| WindowLane {
                        state,
                        ids: block,
                        journal: w.lane_journal(),
                        taps: t,
                    })
                    .collect();
                forward_window_lanes(
                    &cfg,
                    gw,
                    gs.prefill_scratch.as_ref().unwrap(),
                    gs.prefill_routes,
                    &mut gpu,
                    &mut lanes,
                    &head,
                )
                .unwrap();
            }
            let picks = head.read_picks(&gpu, total).unwrap();
            let mut row0 = 0;
            for (l, (((state, block, keep), w), ticket)) in tests
                .iter_mut()
                .zip(&mut journals)
                .zip(&tickets)
                .enumerate()
            {
                let rows = block.len();
                w.lane_ran(state, ticket).unwrap();
                w.lane_publish(&mut gpu, state, ticket, *keep).unwrap();
                let (want_picks, want_taps, want_state, want_logits) = &want[l];
                if picks[row0..row0 + rows] != want_picks[..] {
                    bad.push(format!(
                        "{codec:?} lane {l} picks {:?} != C1 {want_picks:?}",
                        &picks[row0..row0 + rows]
                    ));
                }
                // The head site: every row's post-softcap logits bitwise C1
                // (a 1 ULP head drift almost never flips a pick).
                let mut row = Vec::new();
                for (i, c1) in want_logits.iter().enumerate() {
                    head.read_row(&gpu, row0 + i, &mut row).unwrap();
                    let n = c1.len().min(row.len());
                    if row.len() != c1.len() || (0..n).any(|j| row[j].to_bits() != c1[j].to_bits())
                    {
                        bad.push(format!(
                            "{codec:?} lane {l} row {i} logits differ from C1 (len {} vs {})",
                            row.len(),
                            c1.len()
                        ));
                    }
                }
                let got_taps = gpu.download_f32(&taps[l]).unwrap();
                if let Some(i) = got_taps
                    .iter()
                    .zip(want_taps)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                {
                    let diffs = got_taps
                        .iter()
                        .zip(want_taps)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let max = got_taps
                        .iter()
                        .zip(want_taps)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let e = cfg.n_embd;
                    bad.push(format!(
                        "{codec:?} lane {l} taps: first row {} tap {} ch {} ({} vs C1 {}), {diffs} differ, max |d| {max}",
                        i / TAP_ROW,
                        (i % TAP_ROW) / e,
                        i % e,
                        got_taps[i],
                        want_taps[i]
                    ));
                }
                let got_state = snapshot(&mut gpu, state);
                if let Some(t) = (0..got_state.len()).find(|&t| got_state[t] != want_state[t]) {
                    bad.push(format!(
                        "{codec:?} lane {l} state: first tensor {t} differs"
                    ));
                }
                row0 += rows;
            }
            head.free(&mut gpu);
            for t in taps {
                let _ = gpu.free_tensor(t);
            }
            for w in journals {
                w.free(&mut gpu);
            }
            for (state, ..) in tests {
                state.free_gpu(&mut gpu);
            }
            Box::new(b).free_gpu(&mut gpu);
        }
        for line in &bad {
            eprintln!("MISMATCH {line}");
        }
        assert!(
            bad.is_empty(),
            "{} mismatches against the C1 rows",
            bad.len()
        );
    }
}
