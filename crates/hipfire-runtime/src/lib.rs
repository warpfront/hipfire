// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! hipfire-runtime: GGUF model loading and LLaMA inference on RDNA GPUs.
//!
//! This crate is arch-agnostic. Architecture implementations live in
//! sibling crates (`hipfire-arch-qwen35`, `hipfire-arch-qwen35-vl`,
//! future `hipfire-arch-llama`, etc.) and depend on this crate for
//! shared infrastructure: HFQ/GGUF file readers, the LLaMA-style
//! scratch / KV / sampler primitives, tokenizer, prompt framing, eos
//! filter, loop guard, spec-decode primitives
//! (DFlash), demand paging (cpu_router, weight_pager), and the
//! [`arch::Architecture`] trait.

pub mod admission;
pub mod ar_hc_exchange;
pub mod arch;
pub mod arch_mapping;
pub mod arch_model;
pub mod arch_spec;
pub mod batch_exact;
pub mod batch_sampler;
pub mod bf16_loader;
pub mod cache_plan;
#[cfg(feature = "deltanet")]
pub mod chatml;
pub mod checkpoint_pool;
pub mod config;
pub mod coproc;
pub mod copy_lane;
#[cfg(feature = "deltanet")]
pub mod cpu_router;
pub mod device_mesh;
#[cfg(feature = "deltanet")]
pub mod dflash;
/// Target-generic DFlash2 speculator (candidate selector, sparse-q sampled
/// verify) over the `SpecTarget` seam.
#[cfg(feature = "deltanet")]
pub mod dflash2_spec;
/// Adaptive DFlash verify-block controller — family-free policy object shared
/// by arch speculators (`hipfire-arch-qwen35::dflash_spec`); the DSpark
/// analogue is `dspark_block_controller`. Pure math, no GPU types.
pub mod dflash_adaptive_block;
pub mod dflash_generic;
pub mod dflash_online;
/// Shared DFlash window policy (sequence, accept, emit cap, profit-guard
/// floor) over a family's typed draft / verify / commit / AR operations.
pub mod dflash_window;
pub mod dspark_block_controller;
pub mod dspark_core;
/// CPU arithmetic oracles for the E8P-on-IU4 route (decode, SWAR unpack, `2C+s` fold, epoch, writer guard).
pub mod e8p_i4_reference;
pub mod ep;
#[cfg(test)]
mod ep_barrier_faults;
pub mod ep_row_gather;
pub mod ep_tile_exchange;
pub mod eval_common;
/// Generic dynamic routed-expert cache: the arch-independent slot POLICY core (slice S1a, CPU
/// only). Every slot transition goes through railgun's `SlotBank` typestate tokens.
pub mod expert_cache;
pub mod external_rows;
pub mod gguf;
pub mod hfq;
pub mod hfq_parallel;
pub mod imagedec;
pub mod kv_adaptive;
pub mod kv_backend;
pub mod kv_mode;
pub mod lane_draw;
pub mod lane_store;
pub mod llama;
pub mod llama_spec;
pub mod lloyd_lut;
pub mod loader_api;
pub mod loop_guard;
/// G12 engine loop: the model-family contract and the runner that executes it
/// on any device mesh.
pub mod mesh_family;
pub mod mesh_placement;
pub mod mesh_split;
pub mod model_load;
pub mod model_source;
/// MQ4 drop-zero planar routed-expert layout (qt=137/138), the load-time repack of
/// the symmetric MQ4-XTS experts (`HIPFIRE_QWEN4_EXPERT_DROP_ZERO`). CPU-only.
pub mod mq4_planar;
/// MQ3-I4 / MQ2-I4 planar tensor codec (qt=131..=134). CPU-only wire format.
pub mod mq_i4;
/// CPU arithmetic twins for future MQ-I4 expert kernels; no dispatch changes.
pub mod mq_i4_reference;
pub mod multi_gpu;
pub mod offload_calibrate;
pub mod ple_convert;
pub mod ple_hot_pack;
pub mod ple_hot_store;
pub mod ple_prewarm;
pub mod ple_q4;
pub mod ple_sidecar;
pub mod prefix;
pub mod prefix_index;
pub mod rank_pool;
pub mod reset_core;
pub mod rope;
pub mod route_sku;
pub mod safetensors_source;
pub mod sampler;
/// `Scheduler` — decides what goes into each step's `SlotBatch`. Pure CPU
/// logic; no GPU dependencies. Round-robin, chunked prefill mixed with
/// decode. Moved from `hipfire-arch-qwen35` with `slot_batch`.
pub mod scheduler;
pub mod sealed_moe;
pub mod serve;
pub mod serve_contract;
pub mod serve_fairness;
pub mod serve_wait;
pub mod session_cache;
pub mod sidecar;
/// `SlotBatch` — one forward step's ragged work across N slots. Pure CPU
/// data structure; no GPU dependencies. Moved from `hipfire-arch-qwen35`
/// (the multi-slot scheduler/batch substrate is model-agnostic). See module
/// docs for the per-slot-absolute `positions[]` invariant.
pub mod slot_batch;
pub mod spec;
/// EAGLE draft heads as declared programs on runtime draft rounds.
pub mod spec_eagle;
/// Experimental host-history / bounded-device KV primitives; not a serve route.
#[cfg(any(test, feature = "lab"))]
pub mod tiered_kv;

// The default workspace --lib suite also checks the lab receipt consumers.
// The sampled guard tests require Linux process groups and fake sysfs.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn tiered_receipt_tools() {
    let scripts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/tiered_kv");
    let status = std::process::Command::new("python3")
        .current_dir(scripts)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["-m", "unittest", "discover", "-p", "test_*.py"])
        .status()
        .expect("run the tiered KV receipt tests with Python 3");
    assert!(status.success(), "tiered KV receipt tests: {status}");
}

pub mod hc8_sidecar;
pub mod ngram_mod;
pub mod offload;
pub mod spec_economics;
/// Per-install store of the driver floor's load snapshots
/// (`<HIPFIRE_HOME>/cache/spec-floor-prices.json`).
pub mod spec_floor_store;
pub mod spec_lookup;
pub mod spec_ngram;
/// Per-load, in-memory speculation prices (AR token and settled window by
/// context bucket). Pure CPU.
pub mod spec_prices;
/// Per-request spec → AR retirement policy. Pure math, no GPU types.
pub mod spec_retire;
pub mod spec_sampling;
pub mod swap;
pub mod tp_shard;
#[cfg(feature = "deltanet")]
pub mod trunk_overlay;
pub mod verified_cache;
/// Shared multimodal vision contracts, M-RoPE / splice geometry, media identity,
/// placeholder expansion, and `VisionEncoder` seam.
pub mod vision;
/// Shared-weight host protocol v1 (`HIPFIRE_WEIGHT_HOST`): identities, typed
/// manifest, source certificates and the `SCM_RIGHTS` handshake. Linux only.
#[cfg(target_os = "linux")]
pub mod weight_host;
pub mod weight_manifest;
#[cfg(feature = "deltanet")]
pub mod weight_pager;
pub mod weight_store;

pub mod emit_text;
pub mod eos_filter;
pub mod prefill_progress;
pub mod prompt_frame;
pub mod semantic;
pub mod session_table;
pub mod stop_sequence;
pub mod tokenizer;

pub mod calibration;
pub mod tool_call;
pub mod weight_backend;

pub use crate::arch::{maybe_screen_mmq, screen_weight_tensor, MmqScreenable};
pub use crate::serve_contract::{
    ArchPolicy, CacheDomain, CanonicalError, CheckpointId, CommitBoundary, DeviceTopology,
    DrafterDecision, KvLayout, LastTokenHandling, MissReason, PrefixLookup, PrefixLookupResult,
    PublishLease, ReleaseDisposition, ReservationError, ResumeBundle, ResumePlan, ResumePlanError,
    SharingNamespace, StepNeeds, StepReservation, StepTicket, TemplateIdentity, TokenizerIdentity,
};
