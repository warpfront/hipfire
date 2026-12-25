// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! `Architecture` bring-up for NemoChonk Nano (arch id 27).

use hipfire_runtime::arch::Architecture;
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;

use crate::config::NemochonkConfig;
use crate::state::NemochonkState;
use crate::weights::NemochonkWeights;

/// Architecture id for NemoChonk.
pub const ARCH_ID: u32 = 27;

/// Parse the typed config from an HFQ file's metadata.
pub fn config_from_hfq(hfq: &HfqFile) -> Result<NemochonkConfig, String> {
    if hfq.arch_id != ARCH_ID {
        return Err(format!(
            "nemochonk: HFQ arch_id {} is not {ARCH_ID}",
            hfq.arch_id
        ));
    }
    let metadata: serde_json::Value = serde_json::from_str(&hfq.metadata_json)
        .map_err(|e| format!("nemochonk: HFQ metadata is not valid JSON: {e}"))?;
    let architecture = metadata
        .get("architecture")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "nemochonk: HFQ metadata has no architecture string".to_string())?;
    if architecture != "nemochonk" {
        return Err(format!(
            "nemochonk: HFQ metadata architecture {architecture:?} is not \"nemochonk\""
        ));
    }
    let config = metadata
        .get("config")
        .ok_or_else(|| "nemochonk: HFQ metadata has no config object".to_string())?;
    if !config.is_object() {
        return Err("nemochonk: HFQ metadata config is not an object".into());
    }
    NemochonkConfig::from_json(&config.to_string())
        .map_err(|e| format!("nemochonk: config_from_hfq: {e}"))
}

/// Marker type implementing the runtime `Architecture` contract.
pub struct Nemochonk;

impl Architecture for Nemochonk {
    type Weights = NemochonkWeights;
    type State = NemochonkState;
    type Config = NemochonkConfig;

    fn arch_id() -> u32 {
        ARCH_ID
    }

    fn name() -> &'static str {
        "nemochonk"
    }

    fn config_from_hfq(hfq: &HfqFile) -> Result<Self::Config, String> {
        config_from_hfq(hfq)
    }

    fn load_weights(
        hfq: &mut HfqFile,
        cfg: &Self::Config,
        gpu: &mut Gpu,
    ) -> Result<Self::Weights, String> {
        NemochonkWeights::load(hfq, cfg, gpu)
    }

    fn new_state(gpu: &mut Gpu, cfg: &Self::Config) -> Result<Self::State, String> {
        NemochonkState::new(gpu, cfg, cfg.dsa.topk, false)
    }
}
