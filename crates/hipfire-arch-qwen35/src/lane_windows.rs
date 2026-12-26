// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5 own-state DFlash and MTP engine-window drafters.

use crate::carrier::Qwen35Bundle;
use crate::dflash_cb::{dflash_lane_draft, DflashVmmLaneState};
use crate::dflash_spec::{DflashLaneSnapshot, DflashSpeculator};
use crate::mtp_head::Qwen35MtpHead;
use crate::mtp_spec::cb::{mtp_cb_draft, MtpCbVerified};
use crate::mtp_spec::{MtpDraftOutput, MtpSpecResult, MtpSpecState};
use crate::mtp_speculator::{release_qwen35_mtp_head, Qwen35MtpDrafter};
use crate::speculative::DflashCbDraft;
use hipfire_runtime::lane_store::{LaneDrafter, WindowCapture};
use hipfire_runtime::spec::{GreedyAccept, SpecRequestConfig, SpecTarget, Speculator};
use rdna_compute::Gpu;
use std::sync::Arc;

pub(crate) struct DflashWindowDrafter {
    pub(crate) state: Option<DflashVmmLaneState>,
    pub(crate) draft: Option<DflashCbDraft>,
    pub(crate) history: Vec<u32>,
    block_size: usize,
    /// The parked state still holds the singleton scratch the first lane
    /// draft sheds: a refused park restores it whole.
    shed_pending: bool,
}

impl DflashWindowDrafter {
    pub(crate) fn new(block_size: usize) -> Self {
        Self {
            state: None,
            draft: None,
            history: Vec::new(),
            block_size,
            shed_pending: false,
        }
    }
}

/// Whether a request of sampling temperature `temp` and CACTUS delta
/// `cactus` runs greedy windows, the only ones Qwen3.5 DFlash window lanes
/// take.
pub(crate) fn greedy_window(temp: f32, cactus: f32) -> bool {
    temp <= 1e-6 && cactus == 0.0
}

/// A request that may arm the n-gram modifier (`configure_request`) stays
/// resident: the MTP lane drafter has no n-gram pool.
fn mtp_window_takes(config: &SpecRequestConfig) -> bool {
    !config.allow_ngram_modifier
}

impl LaneDrafter for DflashWindowDrafter {
    /// The singleton's greedy test ([`greedy_window`], as
    /// `DflashSpeculator::window_lane_is_greedy`): the decline and the park
    /// refusal cannot disagree.
    fn takes(&self, config: &SpecRequestConfig) -> bool {
        greedy_window(config.temp, config.cactus_delta)
    }

    fn park(
        &mut self,
        gpu: &mut Gpu,
        from: &mut dyn Speculator,
        emitted: &[u32],
        position: usize,
    ) -> Result<(), String> {
        let spec = from
            .drafter_any_mut()
            .and_then(|d| d.downcast_mut::<DflashSpeculator>())
            .ok_or("window lane source is not the Qwen3.5 DFlash speculator")?;
        if !spec.window_lane_is_greedy() {
            return Err("Qwen3.5 DFlash window lanes require a greedy request".into());
        }
        if let Some(state) = self.state.take() {
            state.free_gpu(gpu);
        }
        let snapshot = spec.take_vmm_lane(gpu, position)?;
        let can_fit_window = snapshot
            .position
            .checked_add(2)
            .is_some_and(|end| end <= snapshot.df.ctx_capacity);
        let greedy = greedy_window(snapshot.sample_temp, snapshot.sample_cactus);
        if !greedy || snapshot.df.block_size != self.block_size || !can_fit_window {
            let why = if !greedy {
                "Qwen3.5 DFlash window lanes require a greedy request"
            } else if snapshot.df.block_size != self.block_size {
                "DFlash lane block size changed after lane staging"
            } else {
                "DFlash lane position leaves no window within context capacity"
            };
            spec.restore_vmm_lane(gpu, snapshot)
                .map_err(|error| format!("{why}; restoring singleton: {error}"))?;
            return Err(why.into());
        }
        let mut state = DflashVmmLaneState::from_snapshot(snapshot);
        state.last_window = None;
        state.last_emit.clear();
        state.last_history_len = 0;
        state.picks.clear();
        state.verified = false;
        state.max_emit = 0;
        self.history.clear();
        self.history.extend_from_slice(emitted);
        self.draft = None;
        self.state = Some(state);
        self.shed_pending = true;
        Ok(())
    }

    fn unpark(&mut self, gpu: &mut Gpu, to: &mut dyn Speculator) -> Result<(), String> {
        let spec = to
            .drafter_any_mut()
            .and_then(|d| d.downcast_mut::<DflashSpeculator>())
            .ok_or("window lane destination is not the Qwen3.5 DFlash speculator")?;
        let state = self
            .state
            .take()
            .ok_or("Qwen3.5 DFlash window lane has no parked state")?;
        spec.restore_vmm_lane(gpu, snapshot_from_dflash_state(state))
    }

    fn capture(&self) -> WindowCapture {
        WindowCapture::Own
    }

    fn max_drafts(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        let max_drafts = self.max_drafts();
        if k > max_drafts {
            return Err(format!("DFlash window draft count {k} above {max_drafts}"));
        }
        let bundle = target
            .as_any_mut()
            .downcast_mut::<Qwen35Bundle>()
            .ok_or("DFlash window target is not a Qwen35Bundle")?;
        let state = self
            .state
            .as_mut()
            .ok_or("Qwen3.5 DFlash window lane has no parked state")?;
        if state.position != position {
            return Err(format!(
                "DFlash window position {position} differs from parked position {}",
                state.position
            ));
        }
        // As the singleton (`dflash_block_for_emit`): even a last window that
        // may accept no draft verifies two rows.
        let b = (k + 1).max(2);
        let thlog_mark = state.df.draft_scratch.thlog.mark();
        bundle.engine.ensure_dflash_window_scratch(
            gpu,
            &bundle.weights,
            &bundle.config,
            self.block_size,
        )?;
        let cb = bundle
            .engine
            .dflash_window_scratch
            .as_mut()
            .expect("scratch was initialized above");
        if std::mem::take(&mut self.shed_pending) {
            state.df.shed_vmm_lane_scratch(gpu)?;
        }
        cb.reserve_draft(gpu, &state.df.draft_config)
            .map_err(|e| format!("DFlash window draft scratch: {e}"))?;
        let lent = cb
            .lend_mq(&mut state.df.draft_scratch)
            .map_err(|e| format!("DFlash window draft rotation scratch: {e}"))?;
        let result = dflash_lane_draft(
            gpu,
            &bundle.weights,
            &bundle.config,
            bundle.kv_cache.compact_offset as i32,
            &mut state.df,
            position,
            seed,
            b,
        );
        cb.reclaim_mq(&mut state.df.draft_scratch, lent);
        let verify_tokens = result.map_err(|e| format!("DFlash window draft: {e}"))?;
        if verify_tokens.len() != b || verify_tokens.first() != Some(&seed) {
            return Err("DFlash window draft returned an invalid verify block".into());
        }
        self.draft = Some(DflashCbDraft {
            position,
            seed,
            verify_tokens: verify_tokens.clone(),
            max_accept: k,
            thlog_mark,
        });
        Ok(verify_tokens)
    }

    fn singleton(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        _position: usize,
        _seed: u32,
        _k: usize,
    ) -> Result<hipfire_runtime::mesh_family::LaneWindow, String> {
        Err("Qwen3.5 DFlash windows always use exact shared verify".into())
    }

    fn commit(
        &mut self,
        _gpu: &mut Gpu,
        _committed: &[u32],
        _block_len: usize,
        _hidden: Option<&rdna_compute::GpuTensor>,
    ) -> Result<(), String> {
        Err("Qwen3.5 DFlash windows are accepted by the lane family".into())
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let Self { state, .. } = *self;
        if let Some(state) = state {
            state.free_gpu(gpu);
        }
    }
}

fn snapshot_from_dflash_state(state: DflashVmmLaneState) -> DflashLaneSnapshot {
    let DflashVmmLaneState {
        df,
        position,
        rng_state,
        sample_temp,
        sample_top_p,
        sample_top_k,
        sample_cactus,
        checkpoints,
        policy,
        last_window,
        ..
    } = state;
    DflashLaneSnapshot {
        df,
        position,
        rng_state,
        sample_temp,
        sample_top_p,
        sample_top_k,
        sample_cactus,
        checkpoints,
        policy,
        last_window,
    }
}

pub(crate) struct MtpWindowDrafter {
    pub(crate) state: Option<MtpSpecState>,
    pub(crate) draft: Option<MtpDraftOutput>,
    pub(crate) verified: Option<MtpCbVerified>,
    pub(crate) position: usize,
    pub(crate) history: Vec<u32>,
    head: Arc<Qwen35MtpHead>,
    max_n: usize,
}

// SAFETY: The lane store moves each owner; GPU access stays serialized on its supplied device.
unsafe impl Send for MtpWindowDrafter {}

impl MtpWindowDrafter {
    pub(crate) fn new(head: Arc<Qwen35MtpHead>, max_n: usize) -> Self {
        Self {
            state: None,
            draft: None,
            verified: None,
            position: 0,
            history: Vec::new(),
            head,
            max_n,
        }
    }
}

impl LaneDrafter for MtpWindowDrafter {
    fn takes(&self, config: &SpecRequestConfig) -> bool {
        mtp_window_takes(config)
    }

    fn park(
        &mut self,
        gpu: &mut Gpu,
        from: &mut dyn Speculator,
        emitted: &[u32],
        position: usize,
    ) -> Result<(), String> {
        let spec = from
            .drafter_any_mut()
            .and_then(|d| d.downcast_mut::<Qwen35MtpDrafter>())
            .ok_or("window lane source is not the Qwen3.5 MTP drafter")?;
        if !spec.window_lanes_allowed() {
            return Err("Qwen3.5 MTP window lanes do not support n-gram modifier requests".into());
        }
        let state = spec
            .state
            .as_ref()
            .ok_or("Qwen3.5 MTP singleton has no live state to park")?;
        if !state.sampling.is_greedy() {
            return Err("Qwen3.5 MTP window lanes require a greedy request".into());
        }
        if state.prev_hidden_pos != position.checked_sub(1) {
            return Err(format!(
                "Qwen3.5 MTP state ends at {:?}, not before lane position {position}",
                state.prev_hidden_pos
            ));
        }
        if let Some(state) = self.state.take() {
            state.free_gpu(gpu);
        }
        self.state = spec.state.take();
        self.position = position;
        self.history.clear();
        self.history.extend_from_slice(emitted);
        self.draft = None;
        self.verified = None;
        Ok(())
    }

    fn unpark(&mut self, gpu: &mut Gpu, to: &mut dyn Speculator) -> Result<(), String> {
        let spec = to
            .drafter_any_mut()
            .and_then(|d| d.downcast_mut::<Qwen35MtpDrafter>())
            .ok_or("window lane destination is not the Qwen3.5 MTP drafter")?;
        let state = self
            .state
            .take()
            .ok_or("Qwen3.5 MTP window lane has no parked state")?;
        if let Some(previous) = spec.state.replace(state) {
            previous.free_gpu(gpu);
        }
        Ok(())
    }

    fn capture(&self) -> WindowCapture {
        WindowCapture::Own
    }

    fn max_drafts(&self) -> usize {
        self.max_n
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        let bundle = target
            .as_any_mut()
            .downcast_mut::<Qwen35Bundle>()
            .ok_or("MTP window target is not a Qwen35Bundle")?;
        let state = self
            .state
            .as_mut()
            .ok_or("Qwen3.5 MTP window lane has no parked state")?;
        if self.position != position || state.prev_hidden_pos != position.checked_sub(1) {
            return Err(format!(
                "Qwen3.5 MTP window position {position} differs from lane position {} / hidden {:?}",
                self.position, state.prev_hidden_pos
            ));
        }
        bundle.engine.ensure_mtp_window_scratch(
            gpu,
            &bundle.config,
            self.max_n.saturating_add(1),
        )?;

        let output = mtp_cb_draft(
            gpu,
            &bundle.weights,
            &bundle.config,
            &self.head,
            state,
            position,
            seed,
            &self.history,
            k.min(self.max_n),
        )
        .map_err(|e| format!("Qwen3.5 MTP window draft: {e}"))?;
        let tokens = output.verify_tokens();
        self.draft = Some(output);
        Ok(tokens)
    }

    fn singleton(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        _position: usize,
        _seed: u32,
        _k: usize,
    ) -> Result<hipfire_runtime::mesh_family::LaneWindow, String> {
        Err("Qwen3.5 MTP windows always use exact shared verify".into())
    }

    fn commit(
        &mut self,
        _gpu: &mut Gpu,
        _committed: &[u32],
        _block_len: usize,
        _hidden: Option<&rdna_compute::GpuTensor>,
    ) -> Result<(), String> {
        Err("Qwen3.5 MTP windows are accepted by the lane family".into())
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let Self { state, head, .. } = *self;
        if let Some(state) = state {
            state.free_gpu(gpu);
        }
        release_qwen35_mtp_head(gpu, head);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaneBlock {
    pub lane: usize,
    pub start: usize,
    pub end: usize,
    pub position: usize,
}

pub(crate) fn split_lane_blocks(
    row_slots: &[usize],
    positions: &[usize],
) -> Result<Vec<LaneBlock>, String> {
    if row_slots.len() != positions.len() {
        return Err(format!(
            "window row slots ({}) differ from positions ({})",
            row_slots.len(),
            positions.len()
        ));
    }
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < row_slots.len() {
        let lane = row_slots[start];
        let mut end = start + 1;
        while end < row_slots.len() && row_slots[end] == lane {
            end += 1;
        }
        let position = positions[start];
        for (offset, &actual) in positions[start..end].iter().enumerate() {
            let expected = position
                .checked_add(offset)
                .ok_or("window lane position overflow")?;
            if actual != expected {
                return Err(format!(
                    "lane {lane} window positions are not contiguous at row {}",
                    start + offset
                ));
            }
        }
        blocks.push(LaneBlock {
            lane,
            start,
            end,
            position,
        });
        start = end;
    }
    Ok(blocks)
}

pub(crate) fn mtp_result_to_greedy(result: MtpSpecResult) -> Result<GreedyAccept, String> {
    if result.advance != result.committed.len() {
        return Err(format!(
            "MTP committed {} tokens but DeltaNet repair kept {} rows",
            result.committed.len(),
            result.advance
        ));
    }
    Ok(GreedyAccept {
        committed: result.committed,
        accepted: result.accept_count,
        hit_eos: result.hit_eos,
    })
}

#[cfg(test)]
mod tests {
    use super::{mtp_result_to_greedy, mtp_window_takes, split_lane_blocks, DflashWindowDrafter};
    use hipfire_runtime::lane_store::LaneDrafter;
    use hipfire_runtime::spec::SpecRequestConfig;

    #[test]
    fn dflash_lanes_take_greedy_requests_only() {
        let drafter = DflashWindowDrafter::new(16);
        let greedy = SpecRequestConfig::default();
        for (case, config, takes) in [
            ("greedy", greedy, true),
            (
                "temp 0.7",
                SpecRequestConfig {
                    temp: 0.7,
                    ..greedy
                },
                false,
            ),
            (
                "cactus 0.1",
                SpecRequestConfig {
                    cactus_delta: 0.1,
                    ..greedy
                },
                false,
            ),
        ] {
            assert_eq!(drafter.takes(&config), takes, "{case}");
        }
    }

    #[test]
    fn mtp_lanes_decline_ngram_modifier_requests() {
        let config = SpecRequestConfig::default();
        assert!(mtp_window_takes(&config));
        assert!(!mtp_window_takes(&SpecRequestConfig {
            allow_ngram_modifier: true,
            ..config
        }));
    }

    #[test]
    fn splits_contiguous_row_slot_runs() {
        let blocks = split_lane_blocks(&[3, 3, 7, 7, 7, 3], &[9, 10, 4, 5, 6, 11]).unwrap();
        assert_eq!(
            blocks,
            [
                super::LaneBlock {
                    lane: 3,
                    start: 0,
                    end: 2,
                    position: 9,
                },
                super::LaneBlock {
                    lane: 7,
                    start: 2,
                    end: 5,
                    position: 4,
                },
                super::LaneBlock {
                    lane: 3,
                    start: 5,
                    end: 6,
                    position: 11,
                },
            ]
        );
    }

    #[test]
    fn refuses_noncontiguous_positions() {
        assert!(split_lane_blocks(&[1, 1], &[8, 10]).is_err());
    }

    #[test]
    fn greedy_accept_requires_delta_repair_length_to_match() {
        let result = super::MtpSpecResult {
            committed: vec![4, 5],
            accept_count: 1,
            hit_eos: false,
            advance: 2,
            drafts_generated: 1,
            chain_truncated: false,
            replay_skipped: false,
        };
        let accepted = mtp_result_to_greedy(result).unwrap();
        assert_eq!(accepted.committed, vec![4, 5]);
        assert_eq!(accepted.accepted, 1);

        let result = super::MtpSpecResult {
            committed: vec![4],
            accept_count: 0,
            hit_eos: false,
            advance: 2,
            drafts_generated: 0,
            chain_truncated: false,
            replay_skipped: false,
        };
        assert!(mtp_result_to_greedy(result).is_err());
    }
}
