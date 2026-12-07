// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2-Mini: a looped 24-physical-layer MoE text architecture.
//!
//! Phase 0 only: loop geometry, fail-closed validation, and CPU oracle
//! operators. Nothing here is wired into the loader or GPU runtime yet.
//! The schedule and validation mirror llama.cpp's `inkling2-loop.cpp` at
//! merge commit `29b52d398b294509746ec0a3f28948a3107c0213`.

pub mod arch;
pub mod arch_model;
pub mod carrier;
pub mod config;
pub mod copy_body;
pub mod decode_replay;
pub mod decode_serve;
pub mod decode_step;
pub mod dflash2_body;
pub mod dspark_body;
pub mod dspark_weights;
pub mod forward;
pub mod gpu;
pub mod gpu_forward;
pub mod gpu_prefill;
pub mod lanes;
pub mod mesh_family;
pub mod oracle;
pub mod owned_load_report;
pub mod owned_program;
pub mod owned_route;
pub mod owned_selfcheck;
pub mod railgun_decode;
pub mod session;
pub mod spec_target;
pub mod weights;
pub mod window_replay;

/// Producer capability: the DSpark draft head (`spec_target::InklingSlotGuard`
/// target, the paired `<stem>-dspark.<ext>` sidecar) has no measured
/// autoregressive floor, and its explicit interleaved route is slower than
/// plain AR (one shipped one-row forward per emitted token plus the draft), so
/// `speculation.mtp = auto` keeps plain AR and opens no file; an explicit
/// `--spec mtp` / `speculation.mtp = on` (or `--spec dspark`) attaches it.
pub const MTP_MEASURED_AR_FLOOR: bool = false;

pub use arch::Inkling2;
pub use arch_model::{Inkling2Bundle, Inkling2State};
pub use carrier::{load_inkling2_bundle, INKLING2_MAX_CONTEXT, INKLING2_NATIVE_CONTEXT};
pub use config::{LoopConfig, ARCH_ID, MTP_SIDECAR_ARCH_ID};
pub use decode_serve::{
    admit_row, enable_window_tape, forward_plain_ar_gpu, forward_plain_ar_gpu_taps,
    gfx1151_unpinned_eager, release_decode_graph, restore_decode_serve, retained_default_qualified,
    retained_facts, retained_tapped_qualified, serve_stats, take_decode_serve, window_stats,
    DecodeBackend, DecodeServe, EagerReason, OwnedDecodePolicy, ServeCounts, ServeRoute,
    ServeStats, PM4_DEFAULT_ON, PM4_TAPPED_DEFAULT_ON,
};
pub use decode_step::{
    copy_decode_taps_out, enqueue_decode_body, enqueue_decode_body_trace, ensure_decode_arena,
    ensure_decode_taps, finish_decode_step, forward_decode_frozen, forward_decode_frozen_taps,
    plan_decode_step, plan_decode_step_with, stage_decode_input, DecodeArena, DecodeBucket,
    DecodeSchedule, DecodeStepKey, DecodeStepPlan,
};
pub use dspark_weights::{
    InklingDsparkConfig, InklingDsparkSource, InklingDsparkTargetIdentity, InklingDsparkWeights,
};
pub use gpu::{
    kv_state_bytes, upload, EmbedPacked, Inkling2Controller, Inkling2Expert, Inkling2GpuLayer,
    Inkling2GpuState, Inkling2GpuWeights, Inkling2KvCodec, VramSummary, DOWN_K_LOGICAL,
    DOWN_K_PADDED, INKLING2_CONV_WIDTH, INKLING2_Q8_ROW_BYTES, SWA_WINDOW_ROWS, VRAM_SLACK_BYTES,
};
pub use gpu_forward::{forward_token_gpu, forward_token_gpu_capture, forward_token_gpu_trace};
pub use gpu_prefill::{
    forward_decode_gpu, forward_decode_gpu_taps, forward_prefill_gpu, forward_prefill_gpu_taps,
    forward_prefill_gpu_with, prefill_chunk_rows, prefill_supported, PrefillBlockPlan,
    PrefillLogits, PrefillMode, PrefillRoutes, PREFILL_BLOCK_RUNGS,
};

/// The verified Mini config.json metadata shape, shared by tests across modules.
#[cfg(test)]
pub(crate) const TEST_METADATA: &str = r#"{"config":{"eos_token_id":200006,"text_config":{
    "num_hidden_layers":24,"hidden_size":2304,"vocab_size":201024,
    "unpadded_vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,
    "head_dim":128,"sliding_window_size":1024,"d_rel":16,"rel_extent":1024,
    "qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
    "log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"sconv_kernel_size":4,
    "n_layers_per_attn_res_block":6,"final_logit_softcapping":30.0,
    "n_routed_experts":128,"num_experts_per_tok":8,"intermediate_size":1152,
    "route_scale":8.0,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"rms_norm_eps":1e-6,
    "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":false}
}}}"#;
