// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The Muse Glimmer load bundle (target, optional DFlash drafter, lanes) and
//! its [`ArchModel`] impl.

use crate as glimmer;
use hipfire_runtime::arch_model::ArchModel;

/// Muse Glimmer 30B dense text (arch_id=14) GPU bundle — eager dense path.
pub struct MuseGlimmerBundle {
    pub config: glimmer::config::GlimmerConfig,
    pub weights: glimmer::glimmer::GlimmerWeights,
    pub state: glimmer::glimmer::GlimmerState,
    pub eos_tok: u32,
    /// Optional DFlash drafter (arch 23, 5-layer diffusion) loaded when
    /// `HIPFIRE_DFLASH_DRAFT` (or `params.draft`) is set. OFF by default
    /// (`dflash_mode=off` forces `ctx.draft_path=None`). When `None`, the
    /// daemon runs AR-only; when `Some`, the target can be driven via the
    /// generic DFlash `Speculator` (see `carriers.rs`).
    pub drafter: Option<GlimmerDrafterBundle>,
    /// Host-side target hidden history for DFlash: per-position concat of
    /// residual hidden at target_layer_ids [1,13,25,37,49] (5*6656=33280 f32/pos)
    /// in that order. Grows by 1 row per committed token; used as
    /// `target_hidden` input to the drafter's encoder.fc. Empty until first
    /// prefill completes. Order matches the concat the drafter's fc expects —
    /// mixing layers silently degrades tau.
    ///
    /// Authoritative only when device hidden capture is disabled. When the
    /// device log is enabled, that log is the source of truth and this vector
    /// is retained solely as an exact host fallback (session rewind must not
    /// mutate it in device mode).
    pub target_hidden_host: Vec<f32>,
    /// Continuous-batch lanes, staged at load under `continuous_batch_size > 1`
    /// (the legacy lane driver, or the engine's lanes with `engine_lanes`).
    pub lanes: Option<glimmer::lanes::GlimmerLanes>,
    /// The engine's book of `lanes` (engine loop with `serve.vmm_batch`).
    pub(crate) engine_lanes: Option<crate::engine::EngineLanes>,
    /// The engine state manifest: one Q8 KV per layer.
    pub(crate) mesh_state: Vec<hipfire_runtime::weight_manifest::StateEntry>,
    /// The committed conversation the live state holds (engine loop): a
    /// prompt that strictly extends it continues the state.
    pub(crate) live_tokens: Vec<u32>,
    /// The live conversation the running engine turn continued: a cancel
    /// rolls the state back to it.
    pub(crate) turn_start: Vec<u32>,
    /// Where the running engine prompt began (its prefill chunk grid).
    pub(crate) prompt_start: usize,
    /// Extract layers configured by an external DFlash-2 speculator (`arch_id` 20).
    pub(crate) dflash_extract_layers: Vec<usize>,
    /// Optional sliding feature window configured by an external DFlash-2 speculator.
    pub(crate) dflash_feature_window: Option<usize>,
    /// DFlash-2 lane contexts and reusable draft scratch.
    pub(crate) dflash_lanes: Vec<(u64, hipfire_runtime::dflash2_spec::Dflash2Lane)>,
    pub(crate) dflash_spare: Vec<hipfire_runtime::dflash2_spec::Dflash2Lane>,
}

impl MuseGlimmerBundle {
    pub fn new(
        config: glimmer::config::GlimmerConfig,
        weights: glimmer::glimmer::GlimmerWeights,
        state: glimmer::glimmer::GlimmerState,
        eos_tok: u32,
        drafter: Option<GlimmerDrafterBundle>,
    ) -> Self {
        let mesh_state = crate::engine::state_manifest(&config);
        Self {
            config,
            weights,
            state,
            eos_tok,
            drafter,
            target_hidden_host: Vec::new(),
            lanes: None,
            engine_lanes: None,
            mesh_state,
            live_tokens: Vec::new(),
            turn_start: Vec::new(),
            prompt_start: 0,
            dflash_extract_layers: Vec::new(),
            dflash_feature_window: None,
            dflash_lanes: Vec::new(),
            dflash_spare: Vec::new(),
        }
    }

    /// f32 elements per captured position (`num_extract * hidden`), or `None`
    /// when no DFlash drafter is loaded.
    #[inline]
    pub fn capture_row_elems(&self) -> Option<usize> {
        self.drafter
            .as_ref()
            .map(|d| d.config.num_extract() * d.config.hidden)
    }

    /// Full session reset: target KV cursor + device log metadata, host capture
    /// vector, and drafter absolute history watermarks.
    pub fn reset_session_state(&mut self) {
        self.state.reset();
        self.live_tokens.clear();
        self.turn_start.clear();
        self.target_hidden_host.clear();
        if let Some(d) = self.drafter.as_mut() {
            d.scratch.reset_history();
        }
    }

    /// A legacy-loop turn takes the state: the engine's live conversation no
    /// longer describes it.
    pub fn leave_engine_session(&mut self) {
        self.live_tokens.clear();
        self.turn_start.clear();
    }

    /// Whether [`Self::rewind_session_to`] can safely land on `target`.
    ///
    /// Rejects `target > state.n_tokens`. Device capture requires an Idle log
    /// that still retains `target` in its ring. Host-backed DFlash requires the
    /// host vector to be an exact whole-row packing of the current
    /// `state.n_tokens` (no gap/partial row) with at least `target` rows. With
    /// no drafter, rewind is target-KV-only and always allowed within range.
    pub fn can_rewind_session_to(&self, target: usize) -> bool {
        if target > self.state.n_tokens {
            return false;
        }
        if self.state.device_hidden_capture_enabled() {
            return self
                .state
                .target_hidden_log()
                .map(|log| log.can_rewind_to(target))
                .unwrap_or(false);
        }
        match self.capture_row_elems() {
            None => true,
            Some(row_elems) => {
                if row_elems == 0 {
                    return false;
                }
                let host_len = self.target_hidden_host.len();
                if host_len % row_elems != 0 {
                    return false;
                }
                let host_rows = host_len / row_elems;
                host_rows >= target && host_rows == self.state.n_tokens
            }
        }
    }

    /// Rewind target KV (+ device log when enabled), host capture (host-backed
    /// DFlash only), and drafter history to `target`.
    ///
    /// All fallible checks run before any mutation. Device mode never touches
    /// `target_hidden_host`. On success: `state.n_tokens == target`, device log
    /// end == target when enabled, host rows == target when host-backed+dflash,
    /// and drafter `kv_abs_end <= target`.
    pub fn rewind_session_to(&mut self, target: usize) -> Result<(), String> {
        if !self.can_rewind_session_to(target) {
            return Err(format!(
                "muse glimmer: cannot rewind session to {target} (n_tokens={}, device_capture={})",
                self.state.n_tokens,
                self.state.device_hidden_capture_enabled()
            ));
        }

        // Compute host truncate length before mutating anything.
        let host_new_len = if self.state.device_hidden_capture_enabled() {
            None
        } else if let Some(row_elems) = self.capture_row_elems() {
            let new_len = target.checked_mul(row_elems).ok_or_else(|| {
                format!(
                    "muse glimmer: host capture truncate overflow target={target} row_elems={row_elems}"
                )
            })?;
            Some(new_len)
        } else {
            None
        };

        glimmer::forward::rollback_to(&mut self.state, target)?;

        if let Some(new_len) = host_new_len {
            self.target_hidden_host.truncate(new_len);
        }
        if let Some(d) = self.drafter.as_mut() {
            d.scratch.rewind_history(target);
        }
        Ok(())
    }

    /// Current target KV cursor (`state.n_tokens`).
    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.state.n_tokens
    }

    /// Whether the device hidden-capture log is installed on the target state.
    #[inline]
    pub fn device_hidden_capture_enabled(&self) -> bool {
        self.state.device_hidden_capture_enabled()
    }

    /// Committed absolute end of the device hidden log, when installed.
    #[inline]
    pub fn device_hidden_log_end(&self) -> Option<usize> {
        self.state
            .target_hidden_log()
            .map(|log| log.committed_abs_end())
    }

    /// Drafter scratch ctx capacity (`None` without a drafter).
    #[inline]
    pub fn drafter_ctx_capacity(&self) -> Option<usize> {
        self.drafter.as_ref().map(|d| d.scratch.ctx_capacity())
    }

    /// Host-backed capture row count when `capture_row_elems` is known and the
    /// host vector is an exact whole-row packing; otherwise `None`.
    #[inline]
    pub fn host_capture_rows(&self) -> Option<usize> {
        let row_elems = self.capture_row_elems()?;
        if row_elems == 0 || self.target_hidden_host.len() % row_elems != 0 {
            return None;
        }
        Some(self.target_hidden_host.len() / row_elems)
    }
}

/// Muse Glimmer DFlash drafter (arch 23) — `muse_glimmer_assistant` 5-layer
/// diffusion draft head (encoder.fc + output_norm_enc, block 16, mask 201818,
/// target_layer_ids [1,13,25,37,49]). No embed/lm_head (uses target's).
/// Stored alongside the arch-14 target when `HIPFIRE_DFLASH_DRAFT` is set.
pub struct GlimmerDrafterBundle {
    pub config: glimmer::drafter::GlimmerDrafterConfig,
    pub weights: glimmer::drafter::GlimmerDrafterWeights,
    /// Scratch sized to `max_seq` (target's ctx capacity). Allocated once at
    /// load time, freed on unload.
    pub scratch: glimmer::drafter::GlimmerDrafterScratch,
}

impl ArchModel for MuseGlimmerBundle {
    fn dim(&self) -> usize {
        self.config.dim
    }
    fn n_layers(&self) -> usize {
        self.config.n_layers
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn arch_key(&self) -> &'static str {
        "muse_glimmer"
    }
    fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
        // Glimmer keeps its KV inside GlimmerState rather than owning a
        // runtime `KvCache` directly, so there is nothing to hand back.
        None
    }
    fn reset_session_state(&mut self, _gpu: &mut rdna_compute::Gpu) -> Result<(), String> {
        // Mirrors daemon reset arms (main.rs:3339 / 3390): `bundle.reset_session_state()`.
        MuseGlimmerBundle::reset_session_state(self);
        Ok(())
    }
    fn session_cache_attached(&self) -> bool {
        true
    }
    fn spec_session_reuse(&self) -> bool {
        self.drafter.is_none()
    }
    fn session_plan_capped(
        &self,
        prompt: &[u32],
        _route: hipfire_runtime::session_cache::SessionRoute,
        cap: usize,
    ) -> usize {
        self.live_prefix_len(prompt, cap)
    }
    fn session_plan_is_live(
        &self,
        _prompt: &[u32],
        _route: hipfire_runtime::session_cache::SessionRoute,
        reused: usize,
    ) -> bool {
        reused > 0
    }
    fn session_commit_live(&mut self, consumed: &[u32]) {
        self.commit_live(consumed);
    }
    fn session_keep_turn_start(&mut self) -> bool {
        self.keep_turn_start()
    }
    fn engine_lanes_sampled(&self) -> Option<bool> {
        MuseGlimmerBundle::engine_lanes_sampled(self)
    }
    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        MuseGlimmerBundle::engine_lanes_exact(self, row_budget)
    }
    fn stage_engine_lanes(
        &mut self,
        gpu: &mut rdna_compute::Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(match drafter {
            Some(d) => {
                let name = d.name();
                if d.drafter_any_mut()
                    .and_then(|any| {
                        any.downcast_mut::<hipfire_runtime::dflash2_spec::Dflash2Speculator>()
                    })
                    .is_some()
                {
                    MuseGlimmerBundle::stage_dflash2_lanes(self, gpu, n)
                } else {
                    Err(format!("a speculator ({name}) is attached"))
                }
            }
            None => MuseGlimmerBundle::stage_engine_lanes(self, gpu, n, sampled),
        })
    }
    fn mesh_family(&mut self) -> Option<&mut dyn hipfire_runtime::mesh_family::MeshFamily> {
        Some(self)
    }
    fn spec_target(&mut self) -> Option<&mut dyn hipfire_runtime::spec::SpecTarget> {
        Some(self)
    }
    fn free_gpu(self: Box<Self>, gpu: &mut rdna_compute::Gpu) {
        // This WAS the `ModelState::MuseGlimmer` arm of `unload_model`, moved
        // verbatim, drafter first. Per PR #566: freeing only one of
        // state/weights leaks ~1.3 GB over five load cycles, so both sides
        // are mandatory.
        let b = *self;
        if let Some(drafter) = b.drafter {
            drafter.scratch.free_gpu(gpu);
            drafter.weights.free_gpu(gpu);
        }
        for (_, lane) in b.dflash_lanes {
            lane.free(gpu);
        }
        for lane in b.dflash_spare {
            lane.free(gpu);
        }
        if let Some(lanes) = b.lanes {
            lanes.free_gpu(gpu);
        }
        b.state.free_gpu(gpu);
        b.weights.free_gpu(gpu);
    }
}
