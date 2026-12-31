// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The bundled `registry/v1.json` must stay parseable by released clients.
//!
//! v0.4.7 and v0.4.8 read the registry published on `master` with
//! `deny_unknown_fields` structs: one new key makes them drop the fetched
//! registry and stay on a stale copy forever. The structs below are copied from
//! the v0.4.8 `hipfire-registry` source (fields only). New per-entry data lives
//! in a compiled-in client pin (`GPU_REQUIREMENT_PINS`, `TRUNK_OVERLAY_PINS`,
//! ...), never in `v1.json`.

use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Sidecar {
    file: String,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size_bytes: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct SamplingDefaults {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RecommendedSettings {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<u64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    repeat_penalty: Option<f64>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct SamplingProfiles {
    #[serde(default)]
    general: Option<RecommendedSettings>,
    #[serde(default)]
    coding: Option<RecommendedSettings>,
    #[serde(default)]
    instruct: Option<RecommendedSettings>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct ModelEntry {
    repo: String,
    file: String,
    size_gb: f64,
    min_vram_gb: f64,
    desc: String,
    #[serde(default)]
    triattn: Option<Sidecar>,
    #[serde(default)]
    mtp: Option<Sidecar>,
    #[serde(default)]
    dspark: Option<Sidecar>,
    #[serde(default)]
    t5: Option<Sidecar>,
    #[serde(default)]
    clip: Option<Sidecar>,
    #[serde(default)]
    qwen3: Option<Sidecar>,
    #[serde(default)]
    vae: Option<Sidecar>,
    #[serde(default)]
    dflash: Option<Sidecar>,
    #[serde(default)]
    xdna: Option<Sidecar>,
    #[serde(default)]
    vision: Option<Sidecar>,
    #[serde(default)]
    ple: BTreeMap<String, Sidecar>,
    #[serde(default)]
    heads: BTreeMap<String, Sidecar>,
    #[serde(default)]
    default_tool_format: Option<String>,
    #[serde(default)]
    default_kv_mode: Option<String>,
    #[serde(default)]
    quant_recipe: Option<String>,
    #[serde(default)]
    sampling: Option<SamplingDefaults>,
    #[serde(default)]
    recommended_settings: Option<RecommendedSettings>,
    #[serde(default)]
    sampling_profiles: Option<SamplingProfiles>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size_bytes: Option<u64>,
    #[serde(default)]
    arch_id: Option<u32>,
    #[serde(default)]
    quant: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RegistryV1 {
    schema_version: u32,
    generated_at: String,
    #[serde(default)]
    _comment: Option<String>,
    models: BTreeMap<String, ModelEntry>,
    aliases: BTreeMap<String, String>,
}

/// Entry keys already in `v1.json` that v0.4.8 rejects. They predate this test:
/// `dflash_min_vram_gb` is on beta but not yet on `master`, so no released
/// client reads it today. The list must only shrink; adding a key here ships a
/// registry that older clients cannot parse once it reaches `master`.
const KNOWN_POST_048_ENTRY_KEYS: &[&str] = &["dflash_min_vram_gb"];

#[test]
fn bundled_registry_parses_with_the_v0_4_8_strict_shape() {
    let raw = include_str!("../../../registry/v1.json");
    let mut value: serde_json::Value = serde_json::from_str(raw).unwrap();
    let mut stripped = std::collections::BTreeSet::new();
    for entry in value["models"].as_object_mut().unwrap().values_mut() {
        let entry = entry.as_object_mut().unwrap();
        for key in KNOWN_POST_048_ENTRY_KEYS {
            if entry.remove(*key).is_some() {
                stripped.insert(*key);
            }
        }
    }
    // A known exception that no entry uses any more must be dropped from the list.
    assert_eq!(
        stripped.len(),
        KNOWN_POST_048_ENTRY_KEYS.len(),
        "remove unused KNOWN_POST_048_ENTRY_KEYS entries"
    );
    let parsed: Result<RegistryV1, _> = serde_json::from_value(value);
    if let Err(error) = parsed {
        panic!("registry/v1.json is not parseable by v0.4.7/v0.4.8 clients: {error}");
    }
}
