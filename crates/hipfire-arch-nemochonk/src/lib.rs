// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk Nano: a hybrid GDP linear-attention / sparse-attention
//! architecture with three residual streams and shortcut MoE.
//!
//! Here: typed `params.json` config, a CPU reference forward, the GPU forward
//! chain, the HFQ weights/state loader, and the one-owner engine-loop family
//! with its `ArchModel` adapter. Carrier wiring remains separate from these
//! traits.

pub mod arch;
pub mod arch_model;
pub mod bundle;
pub mod config;
pub mod engine;
pub mod forward;
pub mod oracle;
pub mod state;
pub mod weights;

pub use arch::{config_from_hfq, Nemochonk, ARCH_ID};
pub use bundle::{load_nemochonk_bundle, NemochonkBundle};
pub use engine::{nemochonk_state_manifest, nemochonk_step_graph};
#[cfg(test)]
mod parity_forward;
#[cfg(test)]
mod parity_gdp;
#[cfg(test)]
mod parity_index;
#[cfg(test)]
mod parity_moe;
#[cfg(test)]
mod parity_wide;
#[cfg(test)]
mod small_model;
