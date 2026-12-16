// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `ArchModel` implementations for DeepSeek V4 bundles.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::MeshLanes;
use hipfire_runtime::session_cache::SessionRoute;
use rdna_compute::Gpu;

use crate::heterogeneous::DeepseekV4HeterogeneousModel;
use crate::spec_impl::Deepseek4Bundle;

// SAFETY: DeepseekV4HeterogeneousModel owns two `Gpu` handles (dense gfx1100
// + routed gfx1151). `Gpu` itself contains non-Send interior (AqlQueue with
// NonNull) and therefore is !Send by default. The model is accessed only as
// `&mut Self` on the single daemon thread that owns it, and its Drop
// explicitly binds the correct device before freeing. Moving the whole model
// between threads as `Box<dyn ArchModel>` is safe as long as no concurrent
// access occurs, which the `ArchModel: Send` contract guarantees via
// exclusive ownership. This mirrors the safety argument for HipRuntime
// itself (`hip-bridge/src/ffi.rs:328` — Send+Sync because HIP runtime is
// thread-safe for API calls).
unsafe impl Send for DeepseekV4HeterogeneousModel {}

// SAFETY: Deepseek4Bundle owns GpuTensors and DeepseekV4State which contains
// PrefillBatchScratch/ReplayController that is !Send due to NonNull queue
// pointers. As with the heterogeneous model, the bundle is always accessed
// as `&mut Self` on the single owning thread and only moved as
// `Box<dyn ArchModel>` with exclusive ownership, so cross-thread movement is
// safe.
unsafe impl Send for Deepseek4Bundle {}

fn live_prefix_len(
    state: &crate::deepseek4::DeepseekV4State,
    prompt: &[u32],
    route: SessionRoute,
    cap: usize,
) -> usize {
    let cached = &state.live_tokens;
    if route != SessionRoute::Ar
        || cached.len() != usize::try_from(state.n_tokens).unwrap_or(usize::MAX)
        || cached.is_empty()
        || cached.len() >= prompt.len()
        || cached.len() > cap
        || &prompt[..cached.len()] != cached
    {
        0
    } else {
        cached.len()
    }
}
/// ArchModel for the single-GPU DeepSeek V4 bundle.
///
/// Config mapping: `hidden_size` -> dim(), `num_hidden_layers` -> n_layers().
impl ArchModel for Deepseek4Bundle {
    fn dim(&self) -> usize {
        self.config.hidden_size
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "deepseek4"
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
    }

    fn session_plan(&self, prompt: &[u32], route: SessionRoute) -> usize {
        live_prefix_len(&self.state, prompt, route, prompt.len())
    }

    fn session_plan_capped(&self, prompt: &[u32], route: SessionRoute, cap: usize) -> usize {
        live_prefix_len(&self.state, prompt, route, cap)
    }

    fn session_plan_is_live(&self, prompt: &[u32], route: SessionRoute, reused: usize) -> bool {
        reused != 0 && live_prefix_len(&self.state, prompt, route, prompt.len()) == reused
    }

    fn session_commit_live(&mut self, consumed: &[u32]) {
        let Some(n_tokens) = usize::try_from(self.state.n_tokens).ok() else {
            self.state.live_tokens.clear();
            return;
        };
        if n_tokens == 0 || consumed.len() < n_tokens {
            self.state.live_tokens.clear();
        } else {
            self.state.live_tokens.clear();
            self.state
                .live_tokens
                .extend_from_slice(&consumed[..n_tokens]);
        }
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Deepseek4Bundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        Deepseek4Bundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(Deepseek4Bundle::stage_engine_lanes(
            self, gpu, n, sampled, drafter,
        ))
    }

    fn engine_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.lanes.as_ref()?;
        Some(self)
    }

    fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        // Mirrors SpecTarget::reset_recurrent for Deepseek4Bundle:
        //   spec_impl.rs:706-713  self.state.reset(); self.state.zero_decode_caches(gpu);
        // This clears n_tokens + mtp_last_hidden + ar_forward_warmed_up and
        // zero-fills every position-indexed SWA / compressed-KV / indexer
        // cache so the next conversation cannot bleed prior-turn residue.
        // The captured decode graph is invalidated here, with the state it
        // replays, so no caller names this arch to pair the two.
        self.state.reset();
        self.state.zero_decode_caches(gpu);
        gpu.invalidate_graph_state();
        Ok(())
    }

    fn free_gpu(self: Box<Self>, gpu: &mut Gpu) {
        // Mirrors unload_model's former Deepseek4 arm plus the separate pbs free:
        //   state -> weights -> pbs. Config/eos are plain drops. pbs is now owned
        //   by the bundle (moved from LoadedModel) so it must be freed here.
        let Deepseek4Bundle {
            state,
            weights,
            pbs,
            lanes,
            ..
        } = *self;
        if let Some(lanes) = lanes {
            lanes.free_gpu(gpu);
        }
        state.free_gpu(gpu);
        weights.free_gpu(gpu);
        if let Some(pbs) = pbs {
            pbs.free_gpu(gpu);
        }
    }
}
