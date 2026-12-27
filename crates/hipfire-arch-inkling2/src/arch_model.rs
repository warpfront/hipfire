// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `ArchModel` bundle + skeleton state for Inkling-2-Mini (arch_id = 24).
//! Host-side config/weight index plus the GPU bundle (brief 01): VRAM
//! weights, per-visit KV/conv state, and a correct free path.

use crate::config::Inkling2Config;
use crate::gpu::{DecodeHealth, DecodeHealthError, Inkling2GpuState, Inkling2GpuWeights};
use crate::weights::Inkling2Weights;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use rdna_compute::Gpu;

/// Skeleton decode state: cursor only. The per-visit GPU state lives in
/// [`Inkling2GpuState`]; `reset_session_state` already resets both shapes.
#[derive(Default)]
pub struct Inkling2State {
    pub seq_pos: usize,
}

/// Owned bundle: config + host-side weight index + GPU weights/state + eos.
/// The host `weights` index is retained (brief 04/06 own `weights.rs`, which
/// has no drain API yet — see the carrier note); the GPU side owns VRAM only.
pub struct Inkling2Bundle {
    pub config: Inkling2Config,
    pub weights: Inkling2Weights,
    pub state: Inkling2State,
    pub eos_tok: u32,
    pub gpu_weights: Option<Inkling2GpuWeights>,
    pub gpu_state: Option<Inkling2GpuState>,
}

impl Inkling2Bundle {
    /// The decode health of the GPU state ([`DecodeHealth::Usable`] without one).
    pub fn decode_health(&self) -> DecodeHealth {
        self.gpu_state
            .as_ref()
            .map_or(DecodeHealth::Usable, |gs| gs.decode_health())
    }

    /// Refuse unless the decode state may take a step. Called by every decode
    /// entry point before its first effect.
    pub fn check_decode_health(&self) -> Result<(), DecodeHealthError> {
        match self.gpu_state.as_ref() {
            Some(gs) => gs.check_decode_health(),
            None => Ok(()),
        }
    }
}

impl ArchModel for Inkling2Bundle {
    fn dim(&self) -> usize {
        self.config.n_embd
    }

    fn n_layers(&self) -> usize {
        // Visit slots (48 on Mini), not physical layers (24).
        self.config.loop_cfg.n_slot()
    }

    fn vocab_size(&self) -> usize {
        self.config.unpadded_vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "inkling2"
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
    }

    fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        // The host cursor moves only after the GPU state's reset succeeded: a
        // refused reset (Quarantined, a failed fill or join) leaves the host
        // record where the device state is.
        if let Some(gs) = self.gpu_state.as_mut() {
            gs.reset_session_state(gpu)?;
            if let Some(session) = gs.session.as_mut() {
                session.forget_live();
            }
        }
        self.state.seq_pos = 0;
        Ok(())
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Inkling2Bundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        Inkling2Bundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(Inkling2Bundle::stage_engine_lanes(
            self, gpu, n, sampled, drafter,
        ))
    }

    fn session_cache_attached(&self) -> bool {
        self.session().is_some()
    }

    fn session_plan_capped(
        &self,
        prompt: &[u32],
        route: hipfire_runtime::session_cache::SessionRoute,
        cap: usize,
    ) -> usize {
        self.session()
            .map_or(0, |session| session.plan_capped(self, prompt, route, cap))
    }

    fn session_plan_is_live(
        &self,
        prompt: &[u32],
        route: hipfire_runtime::session_cache::SessionRoute,
        reused: usize,
    ) -> bool {
        self.session()
            .is_some_and(|session| session.plan_is_live(self, prompt, route, reused))
    }

    fn session_commit(&mut self) {
        if let Some(session) = self.gpu_state.as_mut().and_then(|gs| gs.session.as_mut()) {
            session.commit();
        }
    }

    fn mesh_family(&mut self) -> Option<&mut dyn hipfire_runtime::mesh_family::MeshFamily> {
        Some(self)
    }

    /// The verifier of the explicit speculative routes (DFlash 2, DSpark, the
    /// copy lane) over this bundle in place: the same target the legacy loop
    /// borrows through [`crate::spec_target::InklingSlotGuard`], resolved the
    /// same way when `f` returns (a published window is finalized, an
    /// unresolved one is closed so a rollback can reset the state).
    fn with_spec_target(
        &mut self,
        f: &mut dyn FnMut(&mut dyn hipfire_runtime::spec::SpecTarget),
    ) -> bool {
        use crate::spec_target::{BundleTapForward, InklingSpecTarget};
        let position = self.gpu_state.as_ref().map_or(0, |gs| gs.seq_pos);
        let mut target = InklingSpecTarget::at(BundleTapForward::new(self), position);
        f(&mut target);
        target.into_inner().into_bundle();
        true
    }

    fn free_gpu(mut self: Box<Self>, gpu: &mut Gpu) {
        // The active decode graph names the weights, KV, conv, arena and
        // scratch below: quiesce and destroy it before any of them is freed.
        if !crate::decode_serve::release_decode_graph(&mut self, gpu) {
            // Unproven retirement: quarantined, every owner is leaked.
            std::mem::forget(self);
            return;
        }
        // The lane drafters borrow the trunk's head weights: free them first.
        if let Some(store) = self.gpu_state.as_mut().and_then(|gs| gs.lane_store.take()) {
            store.free_gpu(gpu);
        }
        if let Some(gw) = self.gpu_weights {
            gw.free_gpu(gpu);
        }
        if let Some(gs) = self.gpu_state {
            gs.free_gpu(gpu);
        }
        // Host-side weight index only — drop is the whole teardown.
        drop(self.weights);
    }
}
