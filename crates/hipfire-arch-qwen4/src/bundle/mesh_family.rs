// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen4's engine-loop family contract ([`MeshFamily`]): what the engine
//! needs to run a Single load on a one-owner mesh. Declarations and adapters
//! only; the runner (`hipfire_runtime::mesh_family::MeshRunner`) plans,
//! submits, drains, recovers and resets.

use super::*;
use crate::gpu_forward::Qwen4MeshHead;
use crate::mesh_bindings::{Qwen4MeshBindings, Qwen4RankBand};
use crate::program::qwen4_step_graph_with_output;
use hipfire_dispatch::pipeline::step_graph::StepGraph;
use hipfire_runtime::dflash2_spec::Dflash2Speculator;
use hipfire_runtime::mesh_family::{
    DecodeOut, EpochInput, LanePick, LaneTransferError, LaneTransferFault, LaneWindow, MeshFamily,
    MeshLanes,
};
use hipfire_runtime::multi_gpu::executor::{MeshStepBindings, Result};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::slot_batch::{
    BatchStepPlan, RequestEpoch, RequestRows, RequestStepKind, RowRange,
};
use hipfire_runtime::weight_manifest::{StateEntry, WeightEntry};

use hipfire_runtime::batch_exact::RequestClass;
fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn lane_error(mutated: bool, error: impl std::fmt::Display) -> LaneTransferError {
    let message = error.to_string();
    if mutated {
        LaneTransferError::Transferred(message)
    } else {
        LaneTransferError::Refused(message)
    }
}

/// The engine-loop route checked by [`engine_profile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EngineRoute {
    Ar,
    NativeMtp,
    Dflash2,
}

impl EngineRoute {
    const fn label(self) -> &'static str {
        match self {
            Self::Ar => "AR",
            Self::NativeMtp => "native MTP",
            Self::Dflash2 => "DFlash2",
        }
    }
}

/// The profiles the engine loop runs: every Flash-Next profile on every
/// route, and Qwen4-35B-A3B on the AR, native MTP (HIPF-925) and DFlash2
/// (HIPF-926) routes; synthetic profiles never run on the engine. Engine
/// admission only: the legacy PP route also reaches `check_mesh_admission`
/// and keeps every profile.
pub(super) fn engine_profile(config: &Qwen4Config, route: EngineRoute) -> Result<()> {
    let profile = &config.profile;
    if profile.is_flash_next() || profile.is_moe_35b() {
        return Ok(());
    }
    Err(format!(
        "the Qwen4 engine does not run the {} profile on the {} route",
        profile.id(),
        route.label()
    ))
}

/// From this many lanes in one DFlash2 window epoch, the lanes run AR rows
/// (no drafts), on the archs in [`DFLASH_LANE_AR_ARCHS`] only. HIPF-926 on halo
/// gfx1151, `engine_loop_ab --conc` at k = 4: DFlash2 lanes trailed the AR
/// lanes of `legacy batch` on Qwen4-35B-A3B (stateless 98.9 vs 104.9 tok/s,
/// multiturn 90.1 vs 93.6): the wider verify rows cost more than the accepted
/// drafts save. On Flash-Next the k = 4 difference stayed inside the host
/// spread (HIPF-1050). The lane contexts still take every row's features, so
/// the lanes draft again when fewer lanes decode.
const DFLASH_LANE_AR_FROM: usize = 4;

/// The archs with a receipt for [`DFLASH_LANE_AR_FROM`]; other archs keep
/// DFlash2 windows at every lane count until measured (verify rows cost
/// differently there).
const DFLASH_LANE_AR_ARCHS: &[&str] = &["gfx1151"];

/// The most drafts each lane of a `lanes`-lane DFlash2 window epoch drafts
/// on an external-verify store of `external_rows` rows a lane, on `arch`.
fn dflash_lane_max_drafts(external_rows: usize, lanes: usize, arch: &str) -> usize {
    if lanes >= DFLASH_LANE_AR_FROM && DFLASH_LANE_AR_ARCHS.contains(&arch) {
        return 0;
    }
    external_rows.saturating_sub(1)
}

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Qwen4 Single load runs on a one-owner mesh".into()),
    }
}

impl Qwen4Bundle {
    /// The Single load's forward, taken out for a call that also borrows the
    /// bundle, and put back.
    fn with_forward<R>(
        &mut self,
        body: impl FnOnce(&mut Self, &mut Qwen4GpuForward) -> Result<R>,
    ) -> Result<R> {
        let mut forward = self
            .execution
            .take()
            .ok_or("Qwen4 forward resources are not attached")?;
        let result = body(self, &mut forward);
        self.execution = Some(forward);
        result
    }

    /// Move the resident request into lane `tag` ([`Self::prepare_promotion`]
    /// with `generated` ending in its pending seed, then the swap); its
    /// context is mapped for `remaining` decode rows. A `sampling` lane
    /// draws from that sampler's stream.
    fn promote(
        &mut self,
        gpu: &mut Gpu,
        tag: u64,
        prompt: &[u32],
        generated: Vec<u32>,
        remaining: usize,
        parts: Option<crate::mtp_spec::Qwen4PromotionParts<'_>>,
        sampling: Option<crate::lane::LaneSampling>,
        request_class: RequestClass,
    ) -> std::result::Result<(), LaneTransferError> {
        // Lane rows rotate at their KV position: an image turn's decode rows
        // need `position + rope_delta`, so they stay on the resident state.
        if self.image_context.is_some() {
            return Err(LaneTransferError::Refused(
                "park: an image turn stays on the resident state".into(),
            ));
        }
        let epoch = lane_epoch(tag);
        let seed = *generated.last().ok_or("park: no pending seed")?;
        let position = prompt.len() + generated.len() - 1;
        if self.state.position != position {
            return Err(format!(
                "park: the resident state sits at {}, not after its {position} tokens",
                self.state.position
            )
            .into());
        }
        self.prepare_promotion(
            gpu,
            epoch,
            prompt.to_vec(),
            generated,
            seed,
            position,
            parts,
        )
        .map_err(text)?;
        if let Err(error) = self.with_lanes(|store, _| {
            if let Some(sampling) = sampling {
                store.set_promoted_sampling(&epoch, sampling)?;
            }
            store
                .lane_mut(&epoch)
                .ok_or_else(|| format!("promote: unknown lane {epoch:?}"))?
                .host
                .request_class = request_class;
            Ok(())
        }) {
            let _ = self.abort_promotion(&epoch);
            return Err(LaneTransferError::Refused(text(error)));
        }
        // The prompt's boundary snapshots stay published: the reset that
        // follows the swap drops the resident turn.
        self.session_publish_captures();
        // A lane takes its turn's resident snapshot along (an MTP lane's
        // holds its head too): its rows move into the lane, so a cancel can
        // rewind the lane to it. Marks of lanes released elsewhere (poisoned
        // steps) go first.
        let held: Vec<u64> = self.lanes().map_or_else(Vec::new, |store| {
            store.epochs().iter().map(|e| e.request_tag).collect()
        });
        if let Some(session) = self.session.as_mut() {
            session.mark_lane(tag, prompt, &held);
        }
        // A dormant record never verifies in its lane. Keep its open GDN
        // tile so the next resident prefill extends the same stream.
        let keep_stream = remaining == 0 && self.dflash_windows();
        match self.commit_promotion_local_swap(gpu, &epoch, keep_stream) {
            Ok(()) => {}
            Err(PromotionFailure::Refused(error)) => {
                let _ = self.release_lane(&epoch);
                if let Some(session) = self.session.as_mut() {
                    session.drop_lane_mark(tag);
                }
                return Err(LaneTransferError::Refused(format!(
                    "lane promotion: {error}"
                )));
            }
            Err(PromotionFailure::Transferred(error)) => {
                if let Some(session) = self.session.as_mut() {
                    session.drop_lane_mark(tag);
                }
                return Err(LaneTransferError::Transferred(format!(
                    "lane promotion: {error}"
                )));
            }
        }
        if hipfire_runtime::mesh_family::take_lane_transfer_fault(LaneTransferFault::Park) {
            if let Some(session) = self.session.as_mut() {
                session.drop_lane_mark(tag);
            }
            return Err(LaneTransferError::Transferred(
                "injected failure after lane park swap".to_string(),
            ));
        }
        if let Err(error) = self.reset(gpu) {
            if let Some(session) = self.session.as_mut() {
                session.drop_lane_mark(tag);
            }
            return Err(LaneTransferError::Transferred(format!(
                "lane promotion reset: {error}"
            )));
        }
        if remaining > 0 {
            self.lane_executor()
                .map_err(|error| lane_error(true, error))?
                .map_ahead_decode(gpu, &epoch, remaining);
        }
        Ok(())
    }

    /// [`MeshLanes::step_windows`] with emitter-forced advances
    /// ([`crate::lane_exec::Qwen4LaneExecutor::draft_step_forced`]).
    fn windows(
        &mut self,
        gpu: &mut Gpu,
        rows: &[(u64, usize)],
        forced: &[(RequestEpoch, Vec<u32>)],
    ) -> Result<Vec<LaneWindow>> {
        let requests: Vec<RequestEpoch> = rows.iter().map(|&(tag, _)| lane_epoch(tag)).collect();
        let budgets: Vec<(RequestEpoch, usize)> = rows
            .iter()
            .map(|&(tag, drafts)| (lane_epoch(tag), drafts))
            .collect();
        let drafted = self
            .lane_executor()
            .map_err(text)?
            .draft_step_forced(gpu, &budgets, forced)?;
        Ok(self.verify_drafted(gpu, &requests, &drafted, None)?.0)
    }

    /// The lane step of the drafted windows of `requests`: one verify over
    /// every lane commits each lane's greedy accept. With `features`, the
    /// step's DFlash2 feature rows are appended to it (plan row order) and
    /// each request's first plan row is returned with its window.
    fn verify_drafted(
        &mut self,
        gpu: &mut Gpu,
        requests: &[RequestEpoch],
        drafted: &[crate::lane_exec::LaneDraft],
        features: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<LaneWindow>, Vec<usize>)> {
        let store = self.lanes().ok_or("Qwen4 lanes are not staged")?;
        let mut slotted = Vec::with_capacity(requests.len());
        for epoch in requests {
            let slot = store
                .slot_of(epoch)
                .ok_or_else(|| format!("engine lane {} is not admitted", epoch.request_tag))?;
            let window = drafted
                .iter()
                .find(|window| window.epoch == *epoch)
                .ok_or("the draft step omitted a lane")?;
            if matches!(window.route, crate::lane_exec::LaneRoute::Batched { .. })
                && window.drafts.is_empty()
            {
                return Err("a batched lane window drafted no tokens".into());
            }
            slotted.push((slot, *epoch, window.drafts.as_slice()));
        }
        slotted.sort_unstable_by_key(|&(slot, ..)| slot);
        let mut plan = BatchStepPlan::default();
        plan.batch.m_per_slot = vec![0; store.max_lanes()];
        for &(slot, epoch, drafts) in &slotted {
            let lane = store
                .lane(&epoch)
                .ok_or_else(|| format!("engine lane {} disappeared", epoch.request_tag))?;
            let seed = store
                .root_seed(&epoch)
                .or(lane.host.pending_seed)
                .ok_or("a decoding lane has no pending seed")?;
            let begin = plan.batch.tokens.len();
            let len = 1 + drafts.len();
            plan.batch.tokens.push(seed);
            plan.batch.tokens.extend_from_slice(drafts);
            for j in 0..len {
                plan.batch
                    .positions
                    .push(i32::try_from(lane.state.position + j).map_err(text)?);
                plan.batch.row_slot.push(i32::try_from(slot).map_err(text)?);
            }
            plan.batch.m_per_slot[slot] = len;
            plan.requests.push(RequestRows {
                epoch,
                rows: RowRange { begin, len },
                kind: if drafts.is_empty() {
                    RequestStepKind::Ar
                } else {
                    RequestStepKind::Verify {
                        draft_len: drafts.len(),
                    }
                },
            });
            plan.decode_rows += len;
        }
        let stepped = {
            let mut executor = self.lane_executor().map_err(text)?;
            let out = executor
                .provision_step(gpu, &plan)
                .and_then(|()| executor.forward_step(gpu, &plan));
            if out.is_err() {
                executor.abort_step(&plan);
            }
            out?
        };
        // The step's feature rows are read before the commit's rollback.
        if let Some(features) = features {
            if let Err(error) = self.read_dflash_capture(gpu, plan.decode_rows, features) {
                if let Ok(mut executor) = self.lane_executor() {
                    executor.abort_step(&plan);
                }
                return Err(format!("DFlash2 lane features: {error}"));
            }
        }
        let advances = {
            let mut executor = self.lane_executor().map_err(text)?;
            let out = executor.commit_step(gpu, &plan, stepped);
            if out.is_err() {
                executor.abort_step(&plan);
            }
            out?
        };
        requests
            .iter()
            .map(|epoch| {
                let begin = plan
                    .requests
                    .iter()
                    .find(|r| r.epoch == *epoch)
                    .map_or(0, |r| r.rows.begin);
                advances
                    .iter()
                    .find(|advance| advance.epoch == *epoch && !advance.committed_ids.is_empty())
                    .map(|advance| {
                        (
                            LaneWindow {
                                committed: advance.committed_ids.clone(),
                                ar: advance.verified_rows <= 1,
                                accepted: advance.accepted_drafts,
                            },
                            begin,
                        )
                    })
                    .ok_or_else(|| format!("lane {} committed nothing", epoch.request_tag))
            })
            .collect::<Result<Vec<_>>>()
            .map(|windows| windows.into_iter().unzip())
    }

    /// Whether the engine lanes run DFlash2 windows: an external-verify store
    /// ([`Self::stage_lanes_external`]) under an armed DFlash2 drafter.
    pub(crate) fn dflash_windows(&self) -> bool {
        self.dflash.is_some() && self.lanes().is_some_and(|store| store.external_rows() > 1)
    }

    /// Lab: `(row_begin, verified_rows)` of a lane's retained multi-row verify.
    #[cfg(feature = "lab")]
    pub fn lab_retained_window_rows(&self, tag: u64) -> Option<(usize, usize)> {
        self.lanes()?
            .lane(&lane_epoch(tag))?
            .retained
            .as_ref()
            .map(crate::mesh_rank_copy::RetainedWindow::lab_diagnostics)
    }

    /// DFlash2 contexts of lanes released elsewhere (a poisoned step) become
    /// spares.
    fn settle_dflash_lanes(&mut self) {
        let mut i = 0;
        while i < self.dflash_lanes.len() {
            let tag = self.dflash_lanes[i].0;
            if self
                .lanes()
                .and_then(|store| store.lane(&lane_epoch(tag)))
                .is_none()
            {
                let (_, lane) = self.dflash_lanes.swap_remove(i);
                self.dflash_spare.push(lane);
            } else {
                i += 1;
            }
        }
    }

    /// One epoch of DFlash2 windows: every `(tag, drafts)` lane drafts at
    /// most `drafts` on its own context (one draft forward each), then one
    /// lane step verifies every lane's drafts and each lane's context takes
    /// the feature rows of the rows its lane kept.
    fn dflash_step(&mut self, gpu: &mut Gpu, rows: &[(u64, usize)]) -> Result<Vec<LaneWindow>> {
        let max_drafts = dflash_lane_max_drafts(
            self.lanes().map_or(0, |store| store.external_rows()),
            rows.len(),
            &gpu.arch,
        );
        let model_eos = self.config.eos_token_id;
        let eos = self
            .lanes()
            .map_or(model_eos, |store| store.lane_eos(model_eos));
        let mut requests = Vec::with_capacity(rows.len());
        let mut external = Vec::with_capacity(rows.len());
        let mut starts = Vec::with_capacity(rows.len());
        for &(tag, cap) in rows {
            let epoch = lane_epoch(tag);
            let (position, seed) = {
                let store = self.lanes().ok_or("Qwen4 lanes are not staged")?;
                let lane = store
                    .lane(&epoch)
                    .ok_or_else(|| format!("engine lane {tag} is not admitted"))?;
                let seed = store
                    .root_seed(&epoch)
                    .or(lane.host.pending_seed)
                    .ok_or("a decoding lane has no pending seed")?;
                (lane.state.position, seed)
            };
            let at = self
                .dflash_lanes
                .iter()
                .position(|(t, _)| *t == tag)
                .ok_or_else(|| format!("engine lane {tag} has no DFlash2 context"))?;
            let (_, mut lane) = self.dflash_lanes.swap_remove(at);
            let drafts = lane.draft(gpu, self, position, seed, cap.min(max_drafts));
            self.dflash_lanes.push((tag, lane));
            let mut drafts = drafts?;
            // A window ends before a drafted end of turn: the singleton
            // replays a stop inside its window as a forward of the rows
            // before it, which is exactly this window's verify.
            if let Some(stop) = drafts.iter().position(|&t| t == eos) {
                drafts.truncate(stop);
            }
            let mut block = Vec::with_capacity(1 + drafts.len());
            block.push(seed);
            block.extend_from_slice(&drafts);
            requests.push(epoch);
            external.push((epoch, drafts));
            starts.push((position, block));
        }
        let drafted = self
            .lane_executor()
            .map_err(text)?
            .draft_step_external(gpu, &external)?;
        let mut features = Vec::new();
        let (windows, begins) =
            self.verify_drafted(gpu, &requests, &drafted, Some(&mut features))?;
        let width = self.dflash_row_width();
        for ((&(tag, _), (position, block)), begin) in rows.iter().zip(&starts).zip(begins) {
            // The rows the lane kept: its accepted drafts and its seed (an
            // accepted end-of-turn draft keeps no bonus row).
            let kept = self
                .lanes()
                .and_then(|store| store.lane(&lane_epoch(tag)))
                .map(|lane| lane.state.position)
                .and_then(|end| end.checked_sub(*position))
                .filter(|&kept| (1..=block.len()).contains(&kept))
                .ok_or_else(|| format!("engine lane {tag} kept no rows of its window"))?;
            let lane = self
                .dflash_lanes
                .iter_mut()
                .find(|(t, _)| *t == tag)
                .map(|(_, lane)| lane)
                .ok_or_else(|| format!("engine lane {tag} has no DFlash2 context"))?;
            lane.commit(&features[begin * width..], &block[..kept])?;
        }
        Ok(windows)
    }
}

impl hipfire_runtime::mesh_family::SlicedPrompt for Qwen4Bundle {
    fn slice_layout(&self, rows: usize) -> Option<(usize, usize)> {
        if !self.lane_prefill_slice_admits(self.position(), rows) {
            return None;
        }
        Some((
            self.prefill_slice_min_cut(),
            self.lane_prefill_stash_bytes()?,
        ))
    }

    fn resident_prefill_slice(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        layers: std::ops::Range<usize>,
        stash: &GpuTensor,
        logits: Option<&GpuTensor>,
    ) -> Result<()> {
        let last = layers.end == self.config.num_hidden_layers;
        if logits.is_some() && !last {
            return Err("Qwen4 resident prefill logits require the terminal layer slice".into());
        }
        if layers.start > 0 {
            self.lane_prefill_streams(gpu, stash, tokens.len(), true)?;
        }
        self.with_prefill_slice(Some(layers), |bundle| match logits {
            Some(logits) => bundle.forward_chunk_final_incumbent(gpu, tokens, logits, None),
            None => bundle.forward_chunk_silent_incumbent(gpu, tokens),
        })
        .map_err(text)?;
        if !last {
            self.lane_prefill_streams(gpu, stash, tokens.len(), false)?;
        }
        Ok(())
    }
}

impl MeshFamily for Qwen4Bundle {
    fn sliced_prompt(
        &mut self,
        gpu: &Gpu,
    ) -> Option<&mut dyn hipfire_runtime::mesh_family::SlicedPrompt> {
        if crate::lane_slice::serve_slicing_cell(&self.config.profile, &gpu.arch_caps)
            && !self.npu_trunk_planned()
        {
            Some(self)
        } else {
            None
        }
    }

    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        qwen4_step_graph_with_output(&self.config, MeshRoute::Prefill, head, top1)
    }

    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        let manifest = Qwen4Bundle::manifest(self);
        (&manifest.weights, &manifest.state)
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        engine_profile(&self.config, EngineRoute::Ar)?;
        let [gpu] = gpus.devices.as_slice() else {
            return Err("a Qwen4 Single load runs on a one-owner mesh".into());
        };
        if self.slowlink_profile().is_some() {
            return Err("the S1 slow-link prompt route is not a mesh program".into());
        }
        let forward = self
            .execution
            .as_ref()
            .ok_or("Qwen4 forward resources are not attached")?;
        forward.mesh_admission(self, gpu).map_err(text)
    }

    fn position(&self) -> usize {
        self.state.position
    }

    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        self.session_begin(device(gpus)?, prompt, reused, SessionRoute::Ar)
            .map_err(text)
    }

    /// An image prompt is a cold singleton turn ([`Qwen4Bundle::begin_image_prompt`]).
    fn begin_multimodal_prompt(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        media: Option<hipfire_runtime::vision::PrefillMedia>,
    ) -> Result<()> {
        let Some(media) = media else {
            return self.begin_prompt(gpus, prompt, reused);
        };
        let gpu = device(gpus)?;
        if reused != 0 {
            media.free_gpu(gpu);
            return Err(format!(
                "a Qwen4 image prompt is cold, not {reused} rows reused"
            ));
        }
        self.begin_image_prompt(gpu, prompt, media).map_err(text)
    }

    /// Apply the lane limit to ordinary prefill after the NPU and session cuts.
    fn next_prompt_rows(&mut self, gpus: &mut Gpus, prompt: &[u32], limit: usize) -> Result<usize> {
        let gpu = device(gpus)?;
        self.poll_npu_trunk(gpu).map_err(text)?;
        let position = self.state.position;
        let chunk = self
            .spec_chunk_rows()
            .ok_or("Qwen4 forward resources are not attached")?;
        let npu = self.npu_trunk_planned();
        let end = if npu {
            position + self.prefill_schedule_rows(position, prompt.len(), chunk)
        } else {
            self.session_next_boundary()
                .unwrap_or(prompt.len())
                .min(position + chunk)
        };
        let end = if crate::gpu_forward::ordinary_prefill_applies(true, false, false, &gpu.arch) {
            position
                + crate::gpu_forward::budget_prompt_rows(end.saturating_sub(position), chunk, limit)
        } else {
            end
        };
        self.set_ple_lookahead(&prompt[end.min(prompt.len())..]);
        Ok(end.saturating_sub(position))
    }

    fn prompt_rows_done(&mut self, gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()> {
        let gpu = device(gpus)?;
        if self.session_next_boundary() == Some(end) {
            self.session_at_boundary(gpu, &prompt[..end])
                .map_err(text)?;
        }
        if end == prompt.len() {
            // The terminal fence of the ordinary prompt phase, as `prefill_final`.
            self.seal_gdn_streams(gpu).map_err(text)?;
        }
        Ok(())
    }

    /// An NPU fault latched the route off: the prompt reruns GPU-only from
    /// the re-planned session start (`npu_trunk::containment`).
    fn take_prompt_rerun(&mut self, prompt: &[u32]) -> Option<usize> {
        self.take_npu_trunk_fault()
            .then(|| self.rank_session_plan(prompt, SessionRoute::Ar, prompt.len()))
    }

    fn reserve_decode(&mut self, gpus: &mut Gpus, new_tokens: usize) {
        if let Ok(gpu) = device(gpus) {
            let position = self.state.position;
            Qwen4Bundle::map_ahead_for_decode(self, gpu, position, new_tokens, 0);
        }
    }

    /// The Single decode path's device argmax (`forward_token_or_argmax`).
    fn device_token_decode(&self) -> bool {
        true
    }

    /// The token the forward committed as the newest PLE history slot.
    fn decoded_token(&self) -> Result<u32> {
        Ok(self.state.ple_history.previous()[1])
    }

    fn prepare_epoch(&mut self, gpus: &mut Gpus, route: MeshRoute, rows: usize) -> Result<usize> {
        let gpu = device(gpus)?;
        let layout = self.with_forward(|bundle, forward| {
            let layout = forward
                .mesh_layout(bundle, gpu, route, rows)
                .map_err(text)?;
            let end = bundle.state.position + rows;
            forward
                .prepare_mesh_capacity(bundle, gpu, end, layout.route_rows)
                .map_err(text)?;
            Ok(layout)
        })?;
        self.mesh_epoch_layout = Some(layout);
        Ok(layout.route_rows)
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        let layout = self.mesh_epoch_layout.take();
        self.with_forward(|bundle, forward| {
            let mut bindings = Qwen4MeshBindings::new(vec![Qwen4RankBand { bundle, forward }])?;
            bindings.set_tokens(input.tokens);
            bindings.set_edge_epochs(input.edge_epochs);
            if let Some(layout) = layout {
                bindings.set_rank_layout(0, layout)?;
            }
            bindings.set_device_token(input.device_token);
            bindings.set_head(input.head.map(|head| Qwen4MeshHead {
                logits: head.logits,
                top1: head.top1,
                rows: crate::gpu_forward::Qwen4OutputRows::Final,
            }));
            run(&mut bindings)
        })
    }

    /// The staged lanes of a Single load: AR lanes, or MTP lanes that run
    /// speculative windows ([`MeshLanes::step_windows`]).
    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.lanes()?;
        (self.lane_topology() == "single").then_some(self as &mut dyn MeshLanes)
    }
}

/// Lane sampler for a promoted DFlash2 request: greedy requests and dormant
/// conversation records (`remaining == 0`) carry no sampler; unseeded
/// penalty-free sampled requests verify through the exact lane sampler;
/// client-seeded or penalized sampled requests are refused so they stay
/// resident.
fn dflash_promoted_sampling(
    sampled: bool,
    config: &hipfire_runtime::spec::SpecRequestConfig,
    remaining: usize,
    request_class: RequestClass,
    ar_rng_state: u32,
) -> std::result::Result<Option<crate::lane::LaneSampling>, LaneTransferError> {
    if !sampled || remaining == 0 {
        return Ok(None);
    }
    if request_class == RequestClass::SeededSampled {
        return Err(LaneTransferError::Refused(
            "a seeded sampled DFlash2 request stays resident to preserve its RNG stream".into(),
        ));
    }
    if request_class != RequestClass::UnseededSampled {
        return Err(LaneTransferError::Refused(
            "a sampled DFlash2 lane requires an unseeded sampled request class".into(),
        ));
    }
    if config.penalties_active() {
        return Err(LaneTransferError::Refused(
            "a penalized sampled DFlash2 request stays resident".into(),
        ));
    }
    let mut sampling = crate::mtp_spec::naive_promoted_sampling(config, request_class);
    // DFlash2 keeps its per-request AR RNG in `drafter.ar_state` instead of
    // reseeding the global `sampler_rng_snapshot()` read by `naive_promoted_sampling`.
    sampling.seed = ar_rng_state.max(1);
    Ok(Some(sampling))
}

/// The lane of an engine request: its tag, admitted once.
fn lane_epoch(tag: u64) -> RequestEpoch {
    RequestEpoch {
        request_tag: tag,
        owner_generation: 1,
    }
}

/// Qwen4's multi-request decode epoch: the fn-lanes executor's mixed-row step,
/// AR rows on an AR store, native-MTP windows on an MTP store. A request
/// enters through promotion (the resident state, and on an MTP store the
/// drafter's state, swaps into the lane), the legacy promotion path.
impl MeshLanes for Qwen4Bundle {
    fn lane_capacity(&self) -> usize {
        self.lanes().map_or(0, |store| store.max_lanes())
    }

    fn lane_rows(&self) -> usize {
        self.lanes().map_or(0, |store| store.row_budget())
    }

    fn free_lanes(&self) -> usize {
        self.lanes()
            .map_or(0, |store| store.max_lanes() - store.epochs().len())
    }

    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        seed: u32,
        remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        // The lane's committed picks end with its pending seed.
        let mut generated = ran.to_vec();
        generated.push(seed);
        self.promote(
            device(gpus)?,
            tag,
            prompt,
            generated,
            remaining,
            None,
            None,
            RequestClass::Greedy,
        )
    }

    /// A Single gfx1151 Flash-Next AR or native-MTP store admitted on `gpus`: a prompt of at
    /// most [`crate::lane_exec::JOINT_PROMPT_MAX_ROWS`] (and the forward's chunk) rows prefills
    /// whole in one exact wave ([`crate::lane_exec::prefill_joint`]); a longer one gets a lower
    /// mean time to first token alone. Such a prompt never runs an NPU trunk pair (the planner
    /// pairs only two chunks or more), so a loaded trunk does not change its singleton program.
    fn joint_prompt_rows(&self, gpus: &Gpus) -> usize {
        let gfx1151 = matches!(gpus.devices.as_slice(), [gpu] if gpu.arch_caps.is_gfx1151());
        joint_prompt_rows_for(
            gfx1151,
            self.config.profile.is_flash_next(),
            self.admit(gpus).is_ok(),
            self.lane_topology() == "single",
            self.lanes().is_some(),
            self.dflash_windows(),
            self.spec_chunk_rows(),
        )
    }

    /// Each prompt admitted into a free lane, then the prompts in waves of at most
    /// [`Self::joint_prompt_rows`] rows; each lane is mapped ahead for its decode rows. A refused
    /// admission frees the lanes taken so far; a failed wave frees them too and reports a
    /// transfer failure.
    fn prefill_joint(
        &mut self,
        gpus: &mut Gpus,
        prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        let most = self.joint_prompt_rows(gpus);
        if prompts
            .iter()
            .any(|(_, prompt, _)| !(1..=most).contains(&prompt.len()))
        {
            return Err(format!("a joint prompt must have 1..={most} rows").into());
        }
        let rows = self.spec_chunk_rows().unwrap_or(0);
        if self.free_lanes() < prompts.len() {
            return Err("no free lane for every joint prompt".into());
        }
        // An MTP wave captures its rows into the spec hidden buffer for the head fill; staging
        // sizes it to at least the chunk, so this refusal is a guard. It must stay before the
        // first `admit_lane`: a `Refused` after admission would leak the admitted lanes.
        let mtp = self.lanes().is_some_and(|store| store.spec().is_some());
        if mtp && self.spec_hidden_rows() < rows {
            return Err(format!(
                "a joint MTP wave of {rows} rows exceeds the spec hidden buffer's {}",
                self.spec_hidden_rows()
            )
            .into());
        }
        let gpu = device(gpus)?;
        let mut admitted = Vec::with_capacity(prompts.len());
        for &(tag, prompt, _) in prompts {
            let epoch = lane_epoch(tag);
            if let Err(error) = self.admit_lane(gpu, epoch, prompt.to_vec()) {
                for epoch in &admitted {
                    let _ = self.release_lane(epoch);
                }
                return Err(LaneTransferError::Refused(format!(
                    "joint prompt lane: {error}"
                )));
            }
            admitted.push(epoch);
        }
        let mut out = Vec::with_capacity(prompts.len());
        let mut start = 0;
        while start < prompts.len() {
            let mut end = start;
            let mut total = 0;
            while end < prompts.len() && total + prompts[end].1.len() <= rows {
                total += prompts[end].1.len();
                end += 1;
            }
            let wave: Vec<(RequestEpoch, &[u32])> = prompts[start..end]
                .iter()
                .map(|&(tag, prompt, _)| (lane_epoch(tag), prompt))
                .collect();
            match crate::lane_exec::prefill_joint(self, gpu, &wave) {
                Ok(rows) => out.extend(rows),
                Err(error) => {
                    for epoch in &admitted {
                        let _ = self.release_lane(epoch);
                    }
                    return Err(LaneTransferError::Transferred(format!(
                        "joint prefill: {error}"
                    )));
                }
            }
            start = end;
        }
        for &(tag, _, remaining) in prompts {
            if remaining > 0 {
                self.lane_executor()
                    .map_err(|error| lane_error(true, error))?
                    .map_ahead_decode(gpu, &lane_epoch(tag), remaining);
            }
        }
        Ok(out)
    }

    fn windows(&self) -> bool {
        self.lanes().is_some_and(|store| store.spec().is_some()) || self.dflash_windows()
    }

    fn ar_lanes(&self) -> bool {
        self.lanes().is_some_and(|store| store.spec().is_none())
    }

    /// Every Qwen4 tape is selected by the GDN slot and state it names
    /// (`select_retained_tape`, the verify keys).
    fn tapes_follow_states(&self) -> bool {
        true
    }
    fn can_park_record(
        &self,
        position: usize,
        keep: usize,
        drafter: Option<&mut (dyn hipfire_runtime::spec::Speculator + 'static)>,
    ) -> bool {
        if self.state.position != position {
            return false;
        }
        let native_mtp = self.lanes().is_some_and(|store| store.spec().is_some());
        match drafter {
            None => !native_mtp,
            Some(drafter) if self.dflash_windows() => drafter
                .drafter_any_mut()
                .and_then(|any| any.downcast_mut::<Dflash2Speculator>())
                .is_some_and(|drafter| drafter.can_park_lane(position, keep)),
            Some(_) => native_mtp,
        }
    }

    fn park_window(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        emitted: &[u32],
        drafter: &mut dyn hipfire_runtime::spec::Speculator,
        remaining: usize,
        request_class: RequestClass,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        if self.dflash_windows() {
            // The request's draft context moves into the lane; its trunk
            // state promotes like an AR lane's. Unseeded sampled requests
            // verify through the exact lane sampler (`LaneSampling`), while
            // client-seeded sampled requests stay resident so their Leviathan
            // RNG stream is never altered.
            let drafter = drafter
                .drafter_any_mut()
                .and_then(|any| any.downcast_mut::<Dflash2Speculator>())
                .ok_or("a DFlash2 lane takes the DFlash2 drafter")?;
            let sampling = dflash_promoted_sampling(
                drafter.sampled(),
                drafter.request_config(),
                remaining,
                request_class,
                drafter.ar_rng_state(),
            )?;
            self.settle_dflash_lanes();
            let position = (prompt.len() + emitted.len())
                .checked_sub(1)
                .ok_or("park: no pending seed")?;
            let lane = drafter.take_lane(gpu, position, self.dflash_spare.pop())?;
            let promoted = self.promote(
                gpu,
                tag,
                prompt,
                emitted.to_vec(),
                remaining,
                None,
                sampling,
                request_class,
            );
            match &promoted {
                Ok(()) => self.dflash_lanes.push((tag, lane)),
                Err(LaneTransferError::Refused(_)) => {
                    self.dflash_spare.push(drafter.adopt_lane(lane));
                }
                Err(LaneTransferError::Transferred(_)) => self.dflash_lanes.push((tag, lane)),
            }
            return promoted;
        }
        let drafter = drafter
            .drafter_any_mut()
            .and_then(|any| any.downcast_mut::<crate::mtp_spec::Qwen4MtpDrafter>())
            .ok_or("an MTP lane takes a native Qwen4 MTP drafter")?;
        // A lane that owes head rows starts with its head at the target.
        if self.lanes().is_some_and(|store| store.head_lag_rows() > 0) {
            drafter
                .catch_up_head_for_promotion(gpu, self)
                .map_err(|error| lane_error(true, error))?;
        }
        let sampling = drafter.naive_lane_sampling(request_class)?;
        let parts = drafter.promotion_parts()?;
        self.promote(
            gpu,
            tag,
            prompt,
            emitted.to_vec(),
            remaining,
            Some(parts),
            sampling,
            request_class,
        )
    }

    fn sampled_windows(&self) -> bool {
        self.windows() && self.lanes().is_some_and(|store| store.promotes_sampled())
    }

    fn seeded_sampled_windows(&self) -> bool {
        self.sampled_windows() && !self.dflash_windows()
    }

    /// The legacy fn-lanes window ([`crate::lane_exec::Qwen4LaneExecutor`]):
    /// the root routes and drafts every lane, then one verify step over all
    /// of them commits each lane's greedy accept. DFlash2 lanes draft on
    /// their own contexts first ([`Self::dflash_step`]).
    fn step_windows(&mut self, gpus: &mut Gpus, rows: &[(u64, usize)]) -> Result<Vec<LaneWindow>> {
        if self.dflash_windows() {
            return self.dflash_step(device(gpus)?, rows);
        }
        self.windows(device(gpus)?, rows, &[])
    }

    /// A DFlash2 lane keeps the stop token as its unrun pick
    /// ([`crate::mesh_rank_copy::trim_target_only`]); [`Self::unpark`] cuts its
    /// draft context to the kept rows. Native MTP lanes still keep the whole
    /// window: their record then does not continue (HIPF-1109).
    fn trim_window(&mut self, gpus: &mut Gpus, tag: u64, kept: usize) -> Result<()> {
        if !self.dflash_windows() {
            return Ok(());
        }
        let gpu = device(gpus)?;
        let epoch = lane_epoch(tag);
        self.with_lanes(|store, bundle| {
            let lane = store
                .lane_mut(&epoch)
                .ok_or_else(|| format!("engine lane {tag} is not admitted"))?;
            let stop = crate::mesh_rank_copy::trim_target_only(bundle, gpu, lane, kept)?;
            store.force_seed(&epoch, stop)
        })
        .map_err(text)
    }

    fn ignore_window_eos(&mut self, tag: u64) -> Result<()> {
        let dflash = self.dflash_windows();
        let epoch = lane_epoch(tag);
        self.with_lanes(|store, _| {
            if dflash || store.spec().is_none() {
                return Err("ignoring window EOS requires staged native MTP lanes".into());
            }
            let lane = store
                .lane(&epoch)
                .ok_or_else(|| format!("engine lane {tag} is not admitted"))?;
            if lane.host.sampling.is_some() || lane.host.request_class != RequestClass::Greedy {
                return Err("ignoring window EOS requires a greedy lane".into());
            }
            store
                .proto_mut()?
                .root
                .ignore_window_eos(epoch)
                .map_err(text)?;
            store
                .lane_mut(&epoch)
                .ok_or_else(|| format!("engine lane {tag} disappeared"))?
                .host
                .ignore_eos = true;
            Ok(())
        })
        .map_err(text)
    }

    /// The reverse of the promotion's swap: the lane's request states (on an
    /// MTP lane also its head, draft policy and pending hidden, into the
    /// drafter) move into the resident slot, and the session keeps them as
    /// its live state.
    fn unpark(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        mut drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let epoch = lane_epoch(tag);
        let session = self
            .session
            .as_ref()
            .ok_or("no session cache: a lane record cannot continue live")?;
        // A window lane stops with its last pick unrun, which the singleton's
        // terminal flush runs: a forced one-row window runs it here, so the
        // record continues at the same row a resident turn would.
        let (head, owed, at, seed) = {
            let store = self.lanes().ok_or("Qwen4 lanes are not staged")?;
            let lane = store
                .lane(&epoch)
                .ok_or_else(|| format!("lane record {tag} disappeared"))?;
            (
                lane.spec.as_ref().map(|spec| spec.head.position()),
                lane.spec
                    .as_ref()
                    .and_then(|spec| spec.lag.as_ref())
                    .map_or(0, crate::mesh_rank_copy::HeadLagStore::owed),
                lane.state.position,
                store.root_seed(&epoch).or(lane.host.pending_seed),
            )
        };
        let dflash = self.dflash_lanes.iter().any(|(t, _)| *t == tag);
        // A native MTP record needs its drafter even when rewinding; refuse
        // before a forced row, owed flush, or swap can mutate the record.
        let mtp_drafter = if head.is_some() {
            Some(
                drafter
                    .as_deref_mut()
                    .and_then(|d| d.drafter_any_mut())
                    .and_then(|any| any.downcast_mut::<crate::mtp_spec::Qwen4MtpDrafter>())
                    .ok_or("an MTP lane record continues with a native Qwen4 MTP drafter")?,
            )
        } else {
            None
        };

        // A DFlash2 record's unrun pick runs on the resident state after the
        // swap, through the drafter's forced advance: the singleton's terminal
        // flush, row for row (a lane row is not that forward).
        let mut flush = None;
        let mut owners_may_be_mutated = false;
        // A cancelled lane past its tokens rewinds to its mark of them (the
        // mark restores the head too: nothing of the lane's head is kept).
        let rewind = session.lane_rewinds(tag, at, tokens)?;
        if !rewind {
            // A retired lane's head lags by exactly its owed rows; a lane
            // without owed-row storage cannot catch up and is refused before
            // the forced row, which it could not use.
            if head.is_some_and(|head| head + owed != at) {
                return Err(format!(
                    "lane record {tag}: the MTP head is at {head:?} with {owed} owed rows, the trunk at {at}"
                )
                .into());
            }
            // The forced row appends the owed rows first.
            if let Some(seed) = unrun_seed(head.is_some() || dflash, at, seed, tokens) {
                if dflash {
                    flush = Some(seed);
                } else {
                    owners_may_be_mutated = true;
                    self.windows(gpu, &[(tag, 0)], &[(epoch, vec![seed])])
                        .map_err(|error| lane_error(true, error))?;
                }
            }
            // A record that ran no forced row catches its head up here.
            self.with_lanes(|store, bundle| {
                let lane = store
                    .lane_mut(&epoch)
                    .ok_or_else(|| format!("lane record {tag} disappeared"))?;
                if lane.spec.is_some() {
                    owners_may_be_mutated = true;
                    crate::mesh_rank_copy::flush_owed_head_rows(bundle, gpu, lane)?;
                }
                Ok::<(), String>(())
            })
            .map_err(|error| lane_error(owners_may_be_mutated, error))?;
        }
        let lane = self
            .lanes()
            .and_then(|store| store.lane(&epoch))
            .ok_or_else(|| {
                lane_error(
                    owners_may_be_mutated,
                    format!("lane record {tag} disappeared"),
                )
            })?;
        let position = lane.state.position;
        let mtp = match &lane.spec {
            None => false,
            // The mark restores the head with the trunk.
            Some(_) if rewind => true,
            Some(spec) => {
                if spec.head.position() != position {
                    return Err(lane_error(
                        owners_may_be_mutated,
                        format!(
                            "lane record {tag}: the MTP head is at {}, the trunk at {position}",
                            spec.head.position()
                        ),
                    ));
                }
                let drafter = mtp_drafter.ok_or_else(|| {
                    lane_error(owners_may_be_mutated, "the lane's MTP state changed")
                })?;
                owners_may_be_mutated = true;
                drafter
                    .adopt_pending_hidden(gpu, &spec.pending_hidden)
                    .map_err(|error| lane_error(true, error))?;
                true
            }
        };
        // A DFlash2 lane record's draft context goes back to the drafter that
        // continues it (cut to a cancelled lane's rewind); an AR request
        // continues without it.
        if let Some(at) = self.dflash_lanes.iter().position(|(t, _)| *t == tag) {
            let (_, mut context) = self.dflash_lanes.swap_remove(at);
            let speculator = drafter
                .as_deref_mut()
                .and_then(|d| d.drafter_any_mut())
                .and_then(|any| any.downcast_mut::<Dflash2Speculator>());
            match speculator {
                Some(speculator) if context.truncate(position.min(tokens.len())) => {
                    owners_may_be_mutated = true;
                    self.dflash_spare.push(speculator.adopt_lane(context));
                }
                Some(_) => {
                    self.dflash_spare.push(context);
                    return Err(lane_error(
                        owners_may_be_mutated,
                        format!(
                            "lane record {tag}: its DFlash2 context does not hold position {position}"
                        ),
                    ));
                }
                None => self.dflash_spare.push(context),
            }
        }
        // As the promotion: the resident request moves sealed.
        owners_may_be_mutated = true;
        self.seal_gdn_streams(gpu)
            .map_err(|error| lane_error(true, error))?;
        self.with_lanes(|store, bundle| {
            let lane = store
                .lane_mut(&epoch)
                .ok_or_else(|| format!("lane record {tag} disappeared"))?;
            bundle.state.clamp_f16_valid();
            lane.state.clamp_f16_valid();
            bundle.state.swap_requests(&mut lane.state);
            owners_may_be_mutated = true;
            if let (Some(spec), Some(mtp)) = (lane.spec.as_mut(), bundle.mtp.as_mut()) {
                std::mem::swap(&mut mtp.state, &mut spec.head);
                mtp.draft.set_request_state(spec.draft);
            }
            store.release(&epoch)
        })
        .map_err(|error| lane_error(owners_may_be_mutated, error))?;
        if hipfire_runtime::mesh_family::take_lane_transfer_fault(LaneTransferFault::Unpark) {
            return Err(LaneTransferError::Transferred(
                "injected failure after lane unpark swap".to_string(),
            ));
        }
        // The kept state continues: request-local PLE work of an earlier
        // request must not publish into it (`session_begin`'s live rule).
        self.invalidate_ple_epoch()
            .map_err(|error| lane_error(true, error))?;
        let position = match flush {
            Some(seed) => {
                let speculator = drafter
                    .as_deref_mut()
                    .and_then(|d| d.drafter_any_mut())
                    .and_then(|any| any.downcast_mut::<Dflash2Speculator>());
                match speculator {
                    Some(speculator) => {
                        hipfire_runtime::spec::Speculator::on_forced_advance(
                            speculator,
                            gpu,
                            self,
                            &[seed],
                            position,
                            &|| false,
                        )
                        .map_err(|error| lane_error(true, error))?;
                    }
                    None => {
                        let advanced = hipfire_runtime::spec::SpecTarget::spec_advance(
                            self,
                            gpu,
                            &[seed],
                            position,
                            false,
                            &|| false,
                            None,
                        )
                        .map_err(|error| lane_error(true, error))?;
                        if matches!(advanced, hipfire_runtime::spec::SpecAdvance::Aborted) {
                            return Err(LaneTransferError::Transferred(format!(
                                "lane record {tag}: the flush aborted"
                            )));
                        }
                    }
                }
                position + 1
            }
            None => position,
        };
        let route = if mtp {
            SessionRoute::Mtp
        } else {
            SessionRoute::Ar
        };
        let mut session = self
            .session
            .take()
            .ok_or_else(|| lane_error(true, "a lane record without a session"))?;
        let continued = session.continue_lane(gpu, self, tag, tokens, position, route, rewind);
        self.session = Some(session);
        continued.map_err(|error| lane_error(true, error))
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        let mut slotted = self
            .with_lanes(|store, _| {
                if store.spec().is_some() {
                    return Err("MTP lanes step in windows".into());
                }
                // The executor takes a plan's requests in stable slot order.
                let mut slotted = Vec::with_capacity(rows.len());
                for &(tag, token, pick) in rows {
                    let epoch = lane_epoch(tag);
                    let slot = store
                        .slot_of(&epoch)
                        .ok_or_else(|| format!("engine lane {tag} is not admitted"))?;
                    store
                        .lane_mut(&epoch)
                        .ok_or_else(|| format!("engine lane {tag} is not admitted"))?
                        .host
                        .request_class = pick.class();
                    slotted.push((slot, epoch, token));
                }
                Ok(slotted)
            })
            .map_err(text)?;
        let store = self.lanes().ok_or("Qwen4 lanes are not staged")?;
        slotted.sort_unstable_by_key(|&(slot, ..)| slot);
        let mut plan = BatchStepPlan::default();
        plan.batch.m_per_slot = vec![0; store.max_lanes()];
        let mut forced = Vec::new();
        for (begin, &(slot, epoch, token)) in slotted.iter().enumerate() {
            let lane = store
                .lane(&epoch)
                .ok_or_else(|| format!("engine lane {} disappeared", epoch.request_tag))?;
            // A token other than the lane's last pick (a forced template
            // token, or the request's own sampled draw) becomes its pending
            // seed first.
            if store.root_seed(&epoch).or(lane.host.pending_seed) != Some(token) {
                forced.push((epoch, token));
            }
            let position = i32::try_from(lane.state.position).map_err(text)?;
            plan.batch.tokens.push(token);
            plan.batch.positions.push(position);
            plan.batch.row_slot.push(i32::try_from(slot).map_err(text)?);
            plan.batch.m_per_slot[slot] = 1;
            plan.requests.push(RequestRows {
                epoch,
                rows: RowRange { begin, len: 1 },
                kind: RequestStepKind::Ar,
            });
        }
        plan.decode_rows = rows.len();
        for (epoch, token) in forced {
            self.force_lane_seed(&epoch, token).map_err(text)?;
        }
        let stepped = {
            let mut executor = self.lane_executor().map_err(text)?;
            let out = executor
                .provision_step(gpu, &plan)
                .and_then(|()| executor.forward_step(gpu, &plan));
            if out.is_err() {
                executor.abort_step(&plan);
            }
            out?
        };
        // A sampling request's row is read before the commit (the step's
        // logits are valid until the next forward): decode row `r` of the
        // plan is logits row `r`.
        let vocab = self.config.vocab_size;
        let mut rows_out = Vec::with_capacity(rows.len());
        for &(tag, _, pick) in rows {
            if pick == LanePick::Top1 {
                rows_out.push(None);
                continue;
            }
            let row = plan
                .requests
                .iter()
                .position(|request| request.epoch == lane_epoch(tag))
                .ok_or_else(|| format!("lane {tag} is not in its step"))?;
            let read = self
                .lanes()
                .and_then(|store| store.logits())
                .ok_or_else(|| "the lane store has no step logits".to_string())
                .and_then(|all| {
                    let view = all.sub_offset(row * vocab, vocab);
                    let mut bytes = vec![0u8; vocab * 4];
                    gpu.dtoh_stream_ordered(&mut bytes, &view.buf)
                        .map_err(text)?;
                    gpu.take_device_wait_error().map_err(text)?;
                    Ok(bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect::<Vec<f32>>())
                });
            match read {
                Ok(row) => rows_out.push(Some(row)),
                Err(error) => {
                    if let Ok(mut executor) = self.lane_executor() {
                        executor.abort_step(&plan);
                    }
                    return Err(format!("lane {tag} logits: {error}"));
                }
            }
        }
        let advances = {
            let mut executor = self.lane_executor().map_err(text)?;
            let advances = executor.commit_step(gpu, &plan, stepped);
            if advances.is_err() {
                executor.abort_step(&plan);
            }
            advances?
        };
        rows.iter()
            .zip(rows_out)
            .map(|(&(tag, _, _), row)| match row {
                Some(row) => Ok(DecodeOut::Logits(row)),
                None => advances
                    .iter()
                    .find(|advance| advance.epoch == lane_epoch(tag))
                    .and_then(|advance| advance.committed_ids.last().copied())
                    .map(DecodeOut::Top1)
                    .ok_or_else(|| format!("lane {tag} committed no pick")),
            })
            .collect()
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(session) = self.session.as_mut() {
            session.drop_lane_mark(tag);
        }
        if let Err(error) = self.release_lane(&lane_epoch(tag)) {
            eprintln!("[engine] lane {tag} release: {error}");
        }
        if let Some(at) = self.dflash_lanes.iter().position(|(t, _)| *t == tag) {
            let (_, context) = self.dflash_lanes.swap_remove(at);
            self.dflash_spare.push(context);
        }
    }

    /// A DFlash2 lane whose draft context no longer holds the mark (its
    /// feature window moved past it) cannot rewind: `unpark` would refuse it.
    fn rewind_point(&self, tag: u64) -> Option<usize> {
        let at = self.session.as_ref()?.lane_mark(tag)?;
        match self.dflash_lanes.iter().find(|(t, _)| *t == tag) {
            Some((_, context)) => context.holds(at).then_some(at),
            None => Some(at),
        }
    }

    fn mark_for(&self, ran: &[u32]) -> Option<usize> {
        self.session.as_ref()?.mark_len(ran)
    }

    fn cancelled_prompt_grid(&self) -> Option<usize> {
        cancelled_grid(self.state.gdn_stream_plan(), self.dflash_windows())
    }
}

// A dormant DFlash record keeps the open stream. Other lane swaps seal it,
// so the state must already be at a quantization seam or a complete microtile.
fn cancelled_grid(
    plan: Option<&rdna_compute::gdn_stream::GdnPrefillPlan>,
    keep_stream: bool,
) -> Option<usize> {
    let plan = plan?;
    Some(if keep_stream {
        1
    } else {
        plan.commit_rows.max(plan.micro_rows)
    })
}

/// The unrun last pick of a window lane record at `at` (its pending `seed`)
/// that holds `tokens`: `Some` only when exactly that one pick is left. An
/// AR lane, or a lane at or past its tokens, has none.
fn unrun_seed(window: bool, at: usize, seed: Option<u32>, tokens: &[u32]) -> Option<u32> {
    let last = *tokens.get(at)?;
    (window && at + 1 == tokens.len() && seed == Some(last)).then_some(last)
}

/// Pure admission and row ceiling for [`Qwen4Bundle::joint_prompt_rows`]: only
/// a Single gfx1151 Flash-Next AR or native-MTP store whose mesh admission
/// succeeds joins, capped at [`crate::lane_exec::JOINT_PROMPT_MAX_ROWS`] and
/// the joint wave rows.
fn joint_prompt_rows_for(
    gfx1151: bool,
    flash_next: bool,
    admit_ok: bool,
    single_topology: bool,
    staged: bool,
    dflash_windows: bool,
    wave_rows: Option<usize>,
) -> usize {
    if gfx1151 && flash_next && admit_ok && single_topology && staged && !dflash_windows {
        wave_rows
            .unwrap_or(0)
            .min(crate::lane_exec::JOINT_PROMPT_MAX_ROWS)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{
        dflash_lane_max_drafts, dflash_promoted_sampling, engine_profile, joint_prompt_rows_for,
        unrun_seed, EngineRoute,
    };
    use crate::config::{
        compact_test_config, Qwen4Config, Qwen4EquationSource, Qwen4Profile, Qwen4SyntheticProfile,
    };
    use crate::lane_exec::JOINT_PROMPT_MAX_ROWS;
    use hipfire_runtime::batch_exact::RequestClass;
    use hipfire_runtime::mesh_family::LaneTransferError;
    use hipfire_runtime::spec::SpecRequestConfig;

    #[test]
    fn dflash_promoted_sampling_admits_unseeded_neutral_and_refuses_seeded_or_penalized() {
        let greedy = SpecRequestConfig::default();
        assert!(
            dflash_promoted_sampling(false, &greedy, 16, RequestClass::Greedy, 11)
                .expect("greedy")
                .is_none()
        );

        let sampled = SpecRequestConfig {
            temp: 0.7,
            top_p: 0.9,
            top_k: Some(40),
            min_p: 0.05,
            ..SpecRequestConfig::default()
        };
        // Dormant conversation records (`remaining == 0`) carry no lane sampler.
        assert!(
            dflash_promoted_sampling(true, &sampled, 0, RequestClass::Greedy, 11)
                .expect("dormant record")
                .is_none()
        );
        // Unseeded penalty-free sampled requests promote with exact lane sampling
        // seeded from the drafter's `ar_state` (not the global sampler snapshot).
        let lane = dflash_promoted_sampling(true, &sampled, 16, RequestClass::UnseededSampled, 42)
            .expect("unseeded neutral sampled")
            .expect("lane sampler");
        assert!(!lane.seeded);
        assert_eq!(lane.seed, 42);
        assert_eq!(lane.request_class(), RequestClass::UnseededSampled);
        assert!((lane.temperature - 0.7).abs() < 1e-6);
        assert!((lane.top_p - 0.9).abs() < 1e-6);
        assert_eq!(lane.top_k, Some(40));
        assert_eq!(lane.min_p, Some(0.05));

        // Four unseeded clients with distinct drafter AR states receive distinct
        // lane seeds and draw distinct token sequences from identical logits
        // even when the global host sampler RNG is held constant.
        let global_before = hipfire_runtime::llama::sampler_rng_snapshot();
        let logits = vec![0.0f32; 64];
        let mut sequences = std::collections::HashSet::new();
        let mut seeds = std::collections::HashSet::new();
        let draw_cfg = SpecRequestConfig {
            temp: 0.8,
            top_p: 1.0,
            top_k: Some(64),
            min_p: 0.0,
            ..SpecRequestConfig::default()
        };
        for state in [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888] {
            let promoted =
                dflash_promoted_sampling(true, &draw_cfg, 16, RequestClass::UnseededSampled, state)
                    .expect("unseeded")
                    .expect("sampler");
            assert_eq!(promoted.seed, state);
            assert!(seeds.insert(promoted.seed));
            let mut host = crate::lane::LaneHost {
                epoch: hipfire_runtime::slot_batch::RequestEpoch {
                    request_tag: 1,
                    owner_generation: 1,
                },
                slot: 0,
                prompt: vec![1],
                prefilled: 1,
                generated: Vec::new(),
                pending_seed: Some(1),
                status: crate::lane::LaneStatus::Decoding,
                stamp: 0,
                sampling: None,
                request_class: RequestClass::Greedy,
                rng: 0,
                ignore_eos: false,
            };
            host.sample_with(promoted);
            let mut scratch = crate::lane::SampleScratch::default();
            let seq: Vec<u32> = (0..12)
                .map(|_| {
                    let mut pick = [0u32];
                    crate::lane::lane_sample_step(
                        &mut host,
                        None,
                        &mut pick,
                        0,
                        logits.len(),
                        &mut scratch,
                        |buf| {
                            buf.fill(&logits);
                            Ok(())
                        },
                    )
                    .expect("sample");
                    pick[0]
                })
                .collect();
            sequences.insert(seq);
        }
        assert_eq!(
            hipfire_runtime::llama::sampler_rng_snapshot(),
            global_before
        );
        assert_eq!(seeds.len(), 4);
        assert_eq!(sequences.len(), 4);

        // Client-seeded sampled requests are refused so they stay resident.
        assert!(matches!(
            dflash_promoted_sampling(true, &sampled, 16, RequestClass::SeededSampled, 42),
            Err(LaneTransferError::Refused(msg)) if msg.contains("seeded sampled DFlash2")
        ));
        // Mismatched greedy class on a sampled drafter is also refused.
        assert!(matches!(
            dflash_promoted_sampling(true, &sampled, 16, RequestClass::Greedy, 42),
            Err(LaneTransferError::Refused(_))
        ));
        // Penalized sampled requests are refused even when unseeded.
        let penalized = SpecRequestConfig {
            repeat_penalty: 1.1,
            repeat_window: 64,
            ..sampled
        };
        assert!(matches!(
            dflash_promoted_sampling(true, &penalized, 16, RequestClass::UnseededSampled, 42),
            Err(LaneTransferError::Refused(_))
        ));
    }

    #[test]
    fn cancelled_grid_follows_the_stream_seal() {
        use crate::{state::gdn_carry::gdn_stream_plan, GdnStateFormat, GdnStreamKind};

        let grid =
            |kind, format, keep| super::cancelled_grid(Some(&gdn_stream_plan(kind, format)), keep);
        assert_eq!(
            grid(GdnStreamKind::Wy16, GdnStateFormat::F32, false),
            Some(16)
        );
        assert_eq!(
            grid(GdnStreamKind::Scan64, GdnStateFormat::F32, false),
            Some(64)
        );
        for format in [GdnStateFormat::Q8, GdnStateFormat::Q8Ef] {
            assert_eq!(grid(GdnStreamKind::Wy16, format, false), Some(512));
            assert_eq!(grid(GdnStreamKind::Wy16, format, true), Some(1));
        }
        assert_eq!(super::cancelled_grid(None, false), None);
    }

    /// HIPF-869/HIPF-843/HIPF-925/HIPF-926: the engine runs every Flash-Next
    /// profile (with MTP, AR-only, stock-FP8 MTP) and Qwen4-35B-A3B on all
    /// routes (AR, native MTP, DFlash2). A synthetic profile is declined on
    /// every route.
    #[test]
    fn the_engine_runs_flash_next_and_the_35b_on_every_route() {
        let all_routes = [
            EngineRoute::Ar,
            EngineRoute::NativeMtp,
            EngineRoute::Dflash2,
        ];
        let flash = compact_test_config();
        let ar_only = flash.clone().into_ar_only().expect("AR-only");
        let stock_mtp = flash.clone().into_stock_mtp().expect("stock MTP");
        for config in [&flash, &ar_only, &stock_mtp] {
            for route in all_routes {
                assert_eq!(engine_profile(config, route), Ok(()), "{route:?}");
            }
        }
        let moe = Qwen4Config::from_nested_json(include_str!(
            "../../tests/fixtures/qwen4_35b_a3b_config.json"
        ))
        .expect("35B config");
        for route in all_routes {
            assert_eq!(engine_profile(&moe, route), Ok(()), "{route:?}");
        }
        let mut synthetic = flash;
        synthetic.profile = Qwen4Profile::Synthetic(Qwen4SyntheticProfile {
            id: "dev".into(),
            equation_source: Qwen4EquationSource::PinnedUpstream,
        });
        for route in all_routes {
            assert!(engine_profile(&synthetic, route).is_err(), "{route:?}");
        }
    }

    /// HIPF-926: DFlash2 lanes draft up to their external rows below four
    /// lanes and run AR rows (no drafts) from four lanes, on gfx1151 only.
    #[test]
    fn dflash_lanes_draft_below_four_lanes_and_run_ar_from_four() {
        assert_eq!(dflash_lane_max_drafts(8, 1, "gfx1151"), 7);
        assert_eq!(dflash_lane_max_drafts(8, 3, "gfx1151"), 7);
        assert_eq!(dflash_lane_max_drafts(8, 4, "gfx1151"), 0);
        assert_eq!(dflash_lane_max_drafts(8, 8, "gfx1151"), 0);
        assert_eq!(dflash_lane_max_drafts(0, 2, "gfx1151"), 0);
        for arch in ["gfx1201", "gfx1100", "gfx942"] {
            assert_eq!(dflash_lane_max_drafts(8, 4, arch), 7, "{arch}");
            assert_eq!(dflash_lane_max_drafts(8, 8, arch), 7, "{arch}");
        }
    }

    #[test]
    fn only_a_window_lane_one_pick_short_runs_its_seed() {
        let tokens = [1, 2, 3];
        assert_eq!(unrun_seed(true, 2, Some(3), &tokens), Some(3));
        // At or past its tokens (HIPF-591 B1: indexed out of bounds).
        assert_eq!(unrun_seed(true, 3, Some(3), &tokens), None);
        assert_eq!(unrun_seed(true, 4, Some(3), &tokens), None);
        assert_eq!(unrun_seed(false, 3, Some(3), &tokens), None);
        // AR lane, another seed, or more than one pick short.
        assert_eq!(unrun_seed(false, 2, Some(3), &tokens), None);
        assert_eq!(unrun_seed(true, 2, Some(9), &tokens), None);
        assert_eq!(unrun_seed(true, 1, Some(2), &tokens), None);
    }

    #[test]
    fn joint_prompt_rows_enforces_gates_and_ceiling() {
        assert_eq!(
            joint_prompt_rows_for(true, true, true, true, true, false, Some(4096)),
            JOINT_PROMPT_MAX_ROWS
        );
        assert_eq!(
            joint_prompt_rows_for(true, true, true, true, true, false, Some(128)),
            128
        );
        assert_eq!(
            joint_prompt_rows_for(true, true, true, true, true, false, None),
            0
        );
        // Each admission gate must refuse joint prefill when violated.
        assert_eq!(
            joint_prompt_rows_for(false, true, true, true, true, false, Some(4096)),
            0
        );
        assert_eq!(
            joint_prompt_rows_for(true, false, true, true, true, false, Some(4096)),
            0
        );
        assert_eq!(
            joint_prompt_rows_for(true, true, false, true, true, false, Some(4096)),
            0
        );
        assert_eq!(
            joint_prompt_rows_for(true, true, true, false, true, false, Some(4096)),
            0
        );
        assert_eq!(
            joint_prompt_rows_for(true, true, true, true, false, false, Some(4096)),
            0
        );
        assert_eq!(
            joint_prompt_rows_for(true, true, true, true, true, true, Some(4096)),
            0
        );
    }
}
