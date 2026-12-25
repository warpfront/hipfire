// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk Nano: a hybrid GDP linear-attention / sparse-attention
//! architecture with three residual streams and shortcut MoE.
//!
//! Phase 0 only: typed `params.json` config and a CPU reference forward.
//! Not yet here: no weights loader, no GPU forward, no carrier. Nothing in
//! this crate is wired into the loader or daemon.

pub mod config;
pub mod oracle;

#[cfg(test)]
mod parity_gdp;
#[cfg(test)]
mod parity_moe;
#[cfg(test)]
mod parity_wide;
