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

/// Parses `raw` with the v0.4.8 shape; the error names the pin rule.
fn check_v048_strict(raw: &str) -> Result<(), String> {
    serde_json::from_str::<RegistryV1>(raw)
        .map(drop)
        .map_err(|error| {
            format!(
                "registry/v1.json is not parseable by v0.4.7/v0.4.8 clients: {error}. New \
             per-entry data must be a client-side pin in crates/hipfire-registry/src/lib.rs \
             (GPU_REQUIREMENT_PINS, DFLASH_FLOOR_PINS, TRUNK_OVERLAY_PINS, ...), never a \
             v1.json key"
            )
        })
}

#[test]
fn bundled_registry_parses_with_the_v0_4_8_strict_shape() {
    if let Err(message) = check_v048_strict(include_str!("../../../registry/v1.json")) {
        panic!("{message}");
    }
}

#[test]
fn a_new_entry_key_fails_naming_the_pin_rule() {
    let raw = include_str!("../../../registry/v1.json");
    let mut value: serde_json::Value = serde_json::from_str(raw).unwrap();
    let entry = value["models"]
        .as_object_mut()
        .unwrap()
        .values_mut()
        .next()
        .unwrap();
    entry["future_key"] = 1.into();
    let message = check_v048_strict(&value.to_string()).unwrap_err();
    assert!(message.contains("unknown field `future_key`"), "{message}");
    assert!(message.contains("client-side pin"), "{message}");
}
