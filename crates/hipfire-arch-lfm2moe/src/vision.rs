// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM2-VL on the shared engine vision seam ([`VisionEncoder`]): the
//! SigLIP2-NaFlex tiled tower of `hipfire_arch_lfm2_vl` behind the trait.
//! Prompt expansion uses the tiled placeholder spec resolved at load; the
//! projected rows reach prefill through `MeshFamily::begin_multimodal_prompt`.

use crate::spec_impl::Lfm2MoeBundle;
use hipfire_arch_lfm2_vl as lfm2vl;
use hipfire_runtime::vision::{
    ImagePayload, VisionEncodeError, VisionEncoder, VisionGeometry, VisionPlaceholderSpec,
};
use rdna_compute::{Gpu, GpuTensor};

impl VisionEncoder for Lfm2MoeBundle {
    fn spec(&self) -> VisionPlaceholderSpec {
        self.vision_spec
            .expect("vision_encoder() declares an encoder only with a placeholder spec")
    }

    fn probe(&self, payload: &ImagePayload) -> Result<VisionGeometry, String> {
        let cfg = self
            .vision_config
            .as_ref()
            .ok_or("model has no vision encoder")?;
        lfm2vl::probe_geometry(payload.height as usize, payload.width as usize, cfg)
    }

    fn encode(
        &self,
        gpu: &mut Gpu,
        payload: &ImagePayload,
        _sole_image: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<GpuTensor>, VisionEncodeError> {
        let (Some(cfg), Some(weights)) = (&self.vision_config, &self.vision_weights) else {
            return Err(VisionEncodeError::Device(
                "model has no vision encoder".into(),
            ));
        };
        let prepared = lfm2vl::load_and_preprocess_from_bytes(&payload.bytes, cfg)
            .map_err(VisionEncodeError::Validation)?;
        let rows = prepared.total_tokens(cfg);
        // The prompt was expanded from the header probe; decoded pixels must agree.
        let probed = self.probe(payload).map_err(VisionEncodeError::Validation)?;
        if rows != probed.n_visual_tokens {
            return Err(VisionEncodeError::Validation(format!(
                "lfm2-vl: decoded image gives {rows} visual tokens, header probe gave {}",
                probed.n_visual_tokens
            )));
        }
        if abort() {
            return Ok(None);
        }
        let host = lfm2vl::vision_forward(gpu, weights, cfg, &prepared)
            .map_err(VisionEncodeError::Device)?;
        gpu.upload_f32(&host, &[rows, cfg.out_hidden_size])
            .map(Some)
            .map_err(|e| VisionEncodeError::Device(format!("lfm2-vl visual row upload: {e:?}")))
    }
}
