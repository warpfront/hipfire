// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM3-VL (vision-language) architecture for hipfire — Phase 2 of the LFM3
//! port (`docs/plans/2026-10-31-lfm3-port.md`).
//!
//! Wraps the LFM3 text decoder (`hipfire-arch-lfm3`, arch_id 26) with the
//! LFM3-VL vision tower + multi-modal projector. The vision tower is a hybrid
//! stack of 14 `Lfm3VlVisionLayer`s — gated depthwise 2D conv layers and
//! bidirectional GQA attention layers with axial 2D RoPE — exactly the HF
//! `Lfm3VlVisionModel` in transformers `modeling_lfm3_vl.py`.
//!
//! Layout mirrors `hipfire-arch-qwen35-vl`:
//!   - `lfm3_vl` — vision tower (config, weights, GPU forward) + projector.
//!   - `arch`    — `Architecture` trait impl for the vision bring-up triple.
//!
//! Vision preprocessing uses the shared runtime resize and merge-grouped patch
//! helpers while retaining LFM3-VL's legacy pixel-normalization arithmetic.
//! The crate exposes the legacy host-returning `vision_forward` API and the
//! device-resident helpers used by the shared `VisionEncoder` implementation.

#[cfg(feature = "deltanet")]
pub mod arch;
#[cfg(feature = "deltanet")]
pub mod lfm3_vl;

#[cfg(feature = "deltanet")]
pub use arch::Lfm3Vl;
#[cfg(feature = "deltanet")]
pub use lfm3_vl::{
    lfm3_vl_max_pixels, load_vision_weights, vision_config_from_hfq, vision_encode_payload,
    vision_forward, vision_placeholder_spec, vision_probe, ProjectorConfig, VisionConfig,
    VisionWeights, LFM3_VL_DEFAULT_MAX_PIXELS, LFM3_VL_MAX_PIXELS, LFM3_VL_MIN_PIXELS,
};
