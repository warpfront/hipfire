// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! The architecture-agnostic view of a loaded NemoChonk bundle.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::MeshFamily;
use rdna_compute::Gpu;

use crate::bundle::NemochonkBundle;

impl ArchModel for NemochonkBundle {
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
        "nemochonk"
    }

    /// NemoChonk owns its recurrent, convolution and DSA state in
    /// `NemochonkState`, not in a runtime `KvCache`.
    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
    }

    fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset(gpu)
    }

    fn eos_ids(&self) -> Vec<u32> {
        self.stop_tokens.clone()
    }

    fn free_gpu(self: Box<Self>, gpu: &mut Gpu) {
        let NemochonkBundle { state, weights, .. } = *self;
        state.free_gpu(gpu);
        weights.free_gpu(gpu);
    }

    fn mesh_family(&mut self) -> Option<&mut dyn MeshFamily> {
        Some(self)
    }
}
