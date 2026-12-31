// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The device-code toolchains the Qwen4 exactness claims (the 35B row-exact verify cells and
//! the lane row-twin proof rows) were measured under, as [`QualifiedToolchain`] data
//! ([`rdna_compute::exactness_toolchain`]).
//!
//! Every claim here ran on HIP 7.16.26385 / AMD clang 24 (ROCm 10.1.0 packages); the gfx1201
//! 35B cells also ran on ROCm 7.2.0 and 7.2.1, and the 35B cells on both architectures and the
//! gfx1151 35B single-device lane rows on HIP 7.17.26434 (see below). An entry adds what the
//! version line does not pin:
//!
//! - **compile environment** (gfx1151, gfx1201, gfx1100): the digest of the compile inputs of a machine
//!   whose hipcc objects are the receipts' (`exactness_identity <arch>`: compiler build, the
//!   driver's job lines, device-library bitcode, every header the HIP/C++ preprocessor opens).
//!   It is the same on both development hosts (the Halo / R9700 host and the 4-card R9700 host)
//!   since the JIT argv puts the selected ROCm root's headers ahead of `/usr/include`; before
//!   that, a host with a distro `libamdhip64-dev` resolved `hip/hip_runtime.h` from it and
//!   built five modules (`tensor_ops`, `qwen4_gemv_q8g`, `gemv_bf16_xf32` and the two wave64
//!   router/scatter kernels) to other bytes under the same version line;
//! - **exactness-critical objects**: the `.text` digests of the gate/up pair. The AR singleton
//!   (`gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt`) takes its float contraction from the
//!   compiler, and the pair is necessary and sufficient for the Halo row-exact verify gate
//!   (G1) to pass under HIP 7.16 and fail under ROCm 7.2.0 (`qwen4/TOOLCHAIN-EXACTNESS.md`,
//!   hybrid runs hA/hC); the gfx1151 digests equal the `.text` digests recorded beside those
//!   receipts. The gfx1201 pair is the decode singleton the exact rows must equal (the no-LDS
//!   M=1024, K=2048 arm) and the batched gate/up the row-exact verify launches (the gfx1201
//!   pair is not separately gated under another compiler: its claim rests on the same
//!   mechanism). The gfx1201 cells also bind the two modules of the verify window's few-row
//!   routed MoE, the rows router (`moe_router_softmax_topk_k8_wave64_bf16rt_rows`) and the
//!   expert-deduplicating gate/up and down (`qwen4_moe_dedup_bf16rt_gfx1201`): each row of
//!   theirs is the decode singletons' bytes only when one compiler builds both, and under
//!   every listed gfx1201 toolchain their per-kernel oracle (`qwen4_moe_rows_oracle`: all 40
//!   layers, 1..=16 rows, shared and repeated experts, controls) and G1/G2 (F32 and Q8 GDN)
//!   ran with them; the sampled law follows from G1's bit identity with the AR rows;
//! - gfx942 (Flash-Next on MI300X) claims have no recorded environment: the build host that
//!   ran those lane receipts is not probed from this repository, so they stay version-line
//!   claims ([`QualifiedInputs::VersionOnly`]) until its digest is read with
//!   `exactness_identity gfx942` there.
//!
//! **ROCm 7.2.0 and 7.2.1** (HIP 7.2.26015 / 7.2.53211, AMD clang 22, the classic packages at
//! `/opt/rocm-7.2.x` behind `/opt/rocm`): the gfx1201 35B cells (F32 and Q8 GDN) passed G1/G2
//! and the sampled law under each, with each release's own compile environment; both build
//! the gfx1201 gate/up pair and the few-row modules to the same `.text` ([`GFX1201_PAIR_72`]).
//! Clang 22 builds the dedup down with a 7-block launch bound (8 under clang 24): at 8 it
//! spilled to scratch, which the PM4 tape refuses, and every verify window ran eager.
//! Not measured on gfx1151.
//!
//! **HIP 7.17** (ROCm 10.2.0 at `/opt/rocm/core`, HIP 7.17.26434, clang build `bdc35841c97f`),
//! each architecture with its own compile environment and gate/up objects:
//!
//! - gfx1151: the 35B cells (F32 and Q8 GDN) passed G1/G2, the sampled law (0/60 each), greedy
//!   MTP identity and the code24 digests ([`GFX1151_PAIR_717`]), and the 35B single-device lane
//!   rows passed the lane oracle ([`GFX1151_HIP717_BOUND`]).
//! - gfx1201: the 35B cells (F32 and Q8 GDN) passed G1/G2, the sampled law and the code24
//!   digests ([`GFX1201_PAIR_717`]). They need the few-row BF16 GEMV module
//!   (`qwen4_gemv_bf16_xf32_otile`) built without SLP vectorization (`compiler.rs` module
//!   flags): without it, 7.17 spilled `_k4_rows_otile_o1_r4`..`r8`, the PM4 tape refused them
//!   and verify windows of 4 to 8 rows ran eager.
//!
//! **Local rocm-merged (HIP 7.2.53211-9999)** (frozen nixpkgs ROCm 7.2.3 wrapper on the Halo
//! host, clang 22 rocm-7.2.3; the `-9999` suffix is the nixpkgs build marker, distinct from
//! the classic ROCm 7.2.1 line [`HIP_7_2_53211`]): the gfx1151 35B cells (F32 and Q8 GDN)
//! passed G1/G2 with controls under both replay backends, the sampled law and the digest
//! binding on the registry-pinned `qwen4-35b-a3b.mq4-xts-rtn-sym` artifact (sha256
//! `cbae21ee…`, verified through `hipfire pull` against the registry pin), each with this
//! toolchain's own compile environment and gate/up pair ([`GFX1151_72N`]). G1's bit-exact
//! logits cover greedy identity; `greedy_mtp_identity_hw` is Flash-Next-only and did not run
//! for this entry. The gate binaries were built from a local staging of this entry. The
//! PR #1563 head `5fef6fc178` was rerun on 2026-12-30 on gfx1151: the guard, the smoke
//! canary, G1/G2 in q8 and fp32 under both replay backends, and the neutral sampled probe of
//! shard 0..1000 with byte-equal ids. The t07, t08minp and penalty configs, shard 1000..2000
//! and the chi-square verdict carry from the staged campaign.

#[cfg(test)]
use rdna_compute::exactness_toolchain::ExactnessToolchain;
use rdna_compute::exactness_toolchain::{
    QualifiedInputs, QualifiedObject, QualifiedToolchain, HIP_7_16_26385, HIP_7_17_26434,
    HIP_7_2_26015, HIP_7_2_53211, HIP_7_2_53211_671D, HIP_7_2_53211_NIXPKGS,
};
use rdna_compute::moe_decode_lanes::{QWEN4_DEDUP_MODULE, QWEN4_ROUTER_BF16RT_ROWS};

/// Compile-input digest of the HIP 7.16 toolchain for gfx1151.
const GFX1151_INPUTS: &[&str] =
    &["b1b384aa47ddf8d92a1c7ee93f80c6ba044214fd5d52101d52e0b85ef3de2f56"];

/// Compile-input digest of the HIP 7.16 toolchain for gfx1201.
const GFX1201_INPUTS: &[&str] =
    &["6375d8240fbb8b375749ffc72e4a19b03427088505773b6bfca58257f816f986"];

/// Compile-input digest of the HIP 7.16 toolchain for gfx1100 (the RX 7900 XTX host of the 35B
/// lane receipt, read with `exactness_identity gfx1100` after the JIT argv took the device
/// compiler's own ROCm root). gfx1100 has no 35B cells, so it binds no objects.
const GFX1100_INPUTS: &[&str] =
    &["53c80aefa0102dfc0d7245cf626d521972b0f6fafd81f3e5919c3a5c3dc402ca"];

/// The gfx1151 gate/up pair: the AR singleton and the seed-matched split of the grouped verify.
const GFX1151_PAIR: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt",
        text_sha256: "5d9c3961a5f71db8930308908a724ad782204404dde653a9caeecb97c9cfa735",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt",
        text_sha256: "0b9e743888ce8720b1311a0f5b902591a67bca0ec875ccadf9b5c3fdbe5483b8",
    },
];

/// The gfx1201 gate/up pair (the no-LDS decode singleton and the batched gate/up of the
/// row-exact verify) and the verify window's few-row router and dedup modules.
const GFX1201_PAIR: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "73c56ee21f9b2a942c4bf6d33312651e15d71aaec2742c569298e7c00ebda8ae",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "dece0ca6cc8fb537baffdecad050aa2b2d00fedfecf7b8fdb8ac302200ea6eb5",
    },
    QualifiedObject {
        module: QWEN4_ROUTER_BF16RT_ROWS,
        text_sha256: "34e6e0917d61a695409f04f4490da83d1a50145fdd47ae7044513988904694ec",
    },
    QualifiedObject {
        module: QWEN4_DEDUP_MODULE,
        text_sha256: "28e944c067881b881a56fb03c95f19b3524b1efe0398d4378fa345e9d60ed04f",
    },
];

/// Compile-input digest of the ROCm 7.2.0 toolchain for gfx1201.
const GFX1201_INPUTS_720: &[&str] =
    &["b4009c6baf31c051d699902a3b31ddd06ac6236bf8c9609b13a83e8972cdddc6"];

/// Compile-input digest of the ROCm 7.2.1 toolchain for gfx1201.
const GFX1201_INPUTS_721: &[&str] =
    &["99951832d9cb6caf3ec52210fb7d34b90a23dc7f4b32752442cae7e74d0085f1"];

/// Compile-input digest of the ROCm 7.2.2 (`671d39a71e`) toolchain for gfx1201,
/// read with `exactness_identity gfx1201` on the R9700 host where the W3+`.hc8`,
/// NL234+`Q8_0`, and NL34+`MQ6` lane-oracle receipts ran.
const GFX1201_INPUTS_722: &[&str] =
    &["8a377d11bae117a25ff42db4ae20ad460018bf6e98fa6041a5d841adb1ac6b17"];

/// The gfx1201 compiled MoE objects of `qwen4-35b-a3b.fast` (hybrid W3/W5/MQ4) as ROCm 7.2.2
/// (`671d39a71e`) builds them (`.text` digests from `exactness_identity gfx1201`): the W3 and
/// W5 decode GEMV and A8 WMMA modules plus the MQ4 decode gate/up and rows router modules.
/// Any later change to any of these compiled kernels shifts its `.text` digest and drops the
/// ROCm 7.2.2 lane proof until re-verified. (`.hc8` runs on compiler-independent PeaceMaker
/// `.hxaco` images and carries no hipcc object digest.)
const GFX1201_W3_OBJECTS_722: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_w3_moe_k8_gfx12",
        text_sha256: "d3193c98bbb210213c19da4fbd855ebb60200131efeb1703dd2a915898d5b9b7",
    },
    QualifiedObject {
        module: "qwen4_moe_ep_a8_w3_gfx12",
        text_sha256: "3af78c83dcd170d7b98708c1f51fc939b9afe026a316b670402a27c27f5d9b68",
    },
    QualifiedObject {
        module: "gemv_w5_moe_k8_gfx12",
        text_sha256: "839ae9f23ff5376d5741e575b68a8868555228dc219a3bb9c487a6ba4ecf05e3",
    },
    QualifiedObject {
        module: "qwen4_moe_ep_a8_w5_gfx12",
        text_sha256: "b363501ebec0a6fd5298f1eb9e26e19b80d5eeb7afd040ae887c53886528ddfc",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "3b71af0690eb3b106e55c3c172d0edd94feecc5bec815c30a7d6a114e6ac3a67",
    },
    QualifiedObject {
        module: QWEN4_ROUTER_BF16RT_ROWS,
        text_sha256: "ab00564bd7b80915109dfa058771fbf7e59c794ab95cdc9b2436c1d60bc1f2e1",
    },
];

/// The gfx1201 35B single-device `fast` (W3 + `.hc8`) lane rows measured under ROCm 7.2.2
/// (`671d39a71e`, compile-environment + compiled W3/W5/MQ4/router `.text` object bound).
pub(crate) const GFX1201_HIP722_W3_BOUND: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_2_53211_671D,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS_722),
    objects: GFX1201_W3_OBJECTS_722,
}];

/// The gfx1201 compiled NL234 + Q8_0 trunk + rows-router objects of `qwen4-35b-a3b.compact-qatA`
/// as ROCm 7.2.2 (`671d39a71e`) builds them (`.text` digests from `exactness_identity gfx1201`).
const GFX1201_NL234_OBJECTS_722: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_nl234_moe_k8_gfx12",
        text_sha256: "ab5f6acb6d6cd47bc4932098005ffebe521b2fda9cb270a045f53ab033555634",
    },
    QualifiedObject {
        module: "qwen4_moe_ep_a8_nl234_gfx12",
        text_sha256: "a67e5fb1b07ea527509a30d52fc370a33b23c0a2596953c30f49ad5a1d22f3d3",
    },
    QualifiedObject {
        module: "gemv_q8_0_x4",
        text_sha256: "c29d5ef25dd2afc52aab5fcc1078925283b3de650d3ba96f8f9c0db179753b09",
    },
    QualifiedObject {
        module: "gemv_q8_0",
        text_sha256: "db146a9704755e166bb2de46766563369f434dafbf1f782a642112492b2b6284",
    },
    QualifiedObject {
        module: QWEN4_ROUTER_BF16RT_ROWS,
        text_sha256: "ab00564bd7b80915109dfa058771fbf7e59c794ab95cdc9b2436c1d60bc1f2e1",
    },
];

/// The gfx1201 35B single-device `NL234 + Q8_0 trunk` lane rows measured under ROCm 7.2.2
/// (`671d39a71e`, compile-environment + compiled NL234/Q8_0/router `.text` object bound).
pub(crate) const GFX1201_HIP722_NL234_BOUND: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_2_53211_671D,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS_722),
    objects: GFX1201_NL234_OBJECTS_722,
}];

/// The gfx1201 compiled NL34 + rows-router objects of `qwen4-35b-a3b.nl34-4125-mq6-qatFH`
/// as ROCm 7.2.2 (`671d39a71e`) builds them (`.text` digests from `exactness_identity gfx1201`).
const GFX1201_NL34_OBJECTS_722: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_nl34_moe_k8_gfx12",
        text_sha256: "246ee17b0ec5a278d336a0d664e60b55ab7a9fdefb1337e358b03b66078808cc",
    },
    QualifiedObject {
        module: "qwen4_moe_ep_a8_nl3_gfx12",
        text_sha256: "d7c0de3539e6948a4ab03798cbcb7267f26a9133f8b2981153675ce7d719f34e",
    },
    QualifiedObject {
        module: "qwen4_moe_ep_a8_nl4_gfx12",
        text_sha256: "e14af1809c22737207f9644abafb488c4c699fe1e2fc34ee3cdf39c46c50f955",
    },
    QualifiedObject {
        module: QWEN4_ROUTER_BF16RT_ROWS,
        text_sha256: "ab00564bd7b80915109dfa058771fbf7e59c794ab95cdc9b2436c1d60bc1f2e1",
    },
];

/// The gfx1201 35B single-device `NL34 + MQ6 trunk` lane rows measured under ROCm 7.2.2
/// (`671d39a71e`, compile-environment + compiled NL34/NL3/NL4/router `.text` object bound).
pub(crate) const GFX1201_HIP722_NL34_BOUND: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_2_53211_671D,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS_722),
    objects: GFX1201_NL34_OBJECTS_722,
}];
/// The gfx1201 objects of [`GFX1201_PAIR`] as ROCm 7.2.0 and 7.2.1 build them (equal `.text`).
const GFX1201_PAIR_72: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "3b71af0690eb3b106e55c3c172d0edd94feecc5bec815c30a7d6a114e6ac3a67",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "d7dfc627c93621063644751712dcd1177b701964581bd1e990e6aa37f5e2ae61",
    },
    QualifiedObject {
        module: QWEN4_ROUTER_BF16RT_ROWS,
        text_sha256: "ab00564bd7b80915109dfa058771fbf7e59c794ab95cdc9b2436c1d60bc1f2e1",
    },
    QualifiedObject {
        module: QWEN4_DEDUP_MODULE,
        text_sha256: "e3fce9b30e0ff7fae97f78bcfb2c2ac5389f65ef850b8ec8fff3ae6e20259187",
    },
];

/// Compile-input digest of the HIP 7.17 toolchain for gfx1201.
const GFX1201_INPUTS_717: &[&str] =
    &["454f5820038d5b9aba1443f32d631f950a58465140a5d968aec388eac084a668"];

/// The gfx1201 objects of [`GFX1201_PAIR`] as HIP 7.17 builds them.
const GFX1201_PAIR_717: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "4242d58db7167c0f9ac9a0017f8510912f8076fbee1898340e42be7ce2a486bc",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "d2402ea3ca94d5115d97d589d88c5f9fda00f8926e2886473e2e3c5be9c8dced",
    },
    QualifiedObject {
        module: QWEN4_ROUTER_BF16RT_ROWS,
        text_sha256: "4573440d9338387f6194ec7e06547f7163a89952f32ce948fc885bdee065e928",
    },
    QualifiedObject {
        module: QWEN4_DEDUP_MODULE,
        text_sha256: "6723e58b10e527e2862bf8d37c9de6faf1a5deade43b961f9debe5f7c9861254",
    },
];

/// Compile-input digest of the HIP 7.17 toolchain for gfx1151.
const GFX1151_INPUTS_717: &[&str] =
    &["ddcd21f9c5a5ecbf5ae169927611842e79c4d5b6d8befb76f868cf4b0ffb0a00"];

/// The gfx1151 gate/up pair as HIP 7.17 builds it.
const GFX1151_PAIR_717: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt",
        text_sha256: "0d9d82e4ccae85c691dfeeadc083b9479dd82e2e4f3d54a09f93f20f83bc437a",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt",
        text_sha256: "255754b12397226cc06f19fbaf236f3b880f2de186988eb1a37559436e22522d",
    },
];

const GFX1151_717: QualifiedToolchain = QualifiedToolchain {
    version: HIP_7_17_26434,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS_717),
    objects: GFX1151_PAIR_717,
};

const GFX1151_716: QualifiedToolchain = QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS),
    objects: GFX1151_PAIR,
};

/// The `hipcc --version` first line of the local rocm-merged toolchain on the Halo host
/// (frozen nixpkgs ROCm 7.2.3 wrapper, clang 22 rocm-7.2.3; the `-9999` suffix is the
/// nixpkgs build marker, so this line is distinct from the classic ROCm 7.2.1 line
/// [`HIP_7_2_53211`]).
const HIP_7_2_53211_9999: &str = "HIP version: 7.2.53211-9999";

/// Compile-input digest of the local rocm-merged toolchain for gfx1151, probed through the
/// real load path (`Gpu::init` under the hold env that pins HIPFIRE_ROCM_PATH/HIPFIRE_HIPCC
/// to rocm-merged and unsets HIPFIRE_HIPCC_EXTRA_FLAGS/HIP_PATH).
const GFX1151_INPUTS_72N: &[&str] =
    &["f81ca0212eb854a03239188edd9d6d643b7ff1a1ba32cf11300addbcb5fdd38c"];

/// The gfx1151 gate/up pair as the local rocm-merged toolchain (HIP 7.2.53211-9999) builds
/// it, read off the load's own objects through the real load path.
const GFX1151_PAIR_72N: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt",
        text_sha256: "12b6ded311dc7dcda155ca4cd7a9336a794ed46ec4d65cc9985477b8b0e2cd63",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt",
        text_sha256: "498f563ca281f501a1337a50e741867306500ac4c7f6add775ff0df7570a54ab",
    },
];

const GFX1151_72N: QualifiedToolchain = QualifiedToolchain {
    version: HIP_7_2_53211_9999,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS_72N),
    objects: GFX1151_PAIR_72N,
};

/// The 35B single-device Moe lane row of the HIP 7.16 L1 receipt (object-bound).
pub(crate) const GFX1151_HIP716_BOUND: &[QualifiedToolchain] = &[GFX1151_716];

/// The 35B single-device lane rows of the HIP 7.17 receipt, one per shared stage
/// (object-bound). The stages' 7.16 rows evidence Flash-Next and the 35B together; the 7.17
/// oracle ran the 35B alone, so these rows are the 35B's own.
pub(crate) const GFX1151_HIP717_BOUND: &[QualifiedToolchain] = &[GFX1151_717];

/// Compile-input digest of halo's nixpkgs HIP 7.2.53211-9999 toolchain for gfx1151
/// (`exactness_identity gfx1151` on halo, 2026-12-26, HIPF-1902).
const GFX1151_INPUTS_NIXPKGS: &[&str] =
    &["f81ca0212eb854a03239188edd9d6d643b7ff1a1ba32cf11300addbcb5fdd38c"];

/// The gfx1151 gate/up pair as halo's nixpkgs HIP 7.2.53211-9999 compiler builds it
/// (`.text` digests from `exactness_identity gfx1151`, HIPF-1902). Both digests differ from
/// the HIP 7.16 and the HIP 7.17 pairs.
const GFX1151_PAIR_NIXPKGS: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt",
        text_sha256: "12b6ded311dc7dcda155ca4cd7a9336a794ed46ec4d65cc9985477b8b0e2cd63",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt",
        text_sha256: "498f563ca281f501a1337a50e741867306500ac4c7f6add775ff0df7570a54ab",
    },
];

const GFX1151_NIXPKGS: QualifiedToolchain = QualifiedToolchain {
    version: HIP_7_2_53211_NIXPKGS,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS_NIXPKGS),
    objects: GFX1151_PAIR_NIXPKGS,
};

/// The 35B single-device lane rows of the halo nixpkgs receipt (object-bound, HIPF-1902).
/// The receipt ran the AR lane oracle on both GDN states; the native-MTP window runs could
/// not run on halo (the row-exact verify cell is not qualified for this toolchain), so
/// multi-row stores keep every stage per lane while the cell is refused.
pub(crate) const GFX1151_NIXPKGS_BOUND: &[QualifiedToolchain] = &[GFX1151_NIXPKGS];

const GFX1151_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS),
    objects: &[],
}];

/// The gfx1151 35B cells: HIP 7.16, HIP 7.17 and the local rocm-merged build
/// (HIP 7.2.53211-9999), each with its own pair.
const GFX1151_WITH_OBJECTS: &[QualifiedToolchain] = &[GFX1151_716, GFX1151_717, GFX1151_72N];

const GFX1201_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS),
    objects: &[],
}];

/// The gfx1100 35B lane rows: HIP 7.16 with the receipt host's compile environment.
const GFX1100_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1100_INPUTS),
    objects: &[],
}];

/// The gfx1201 35B cells: HIP 7.16, ROCm 7.2.0, ROCm 7.2.1 and HIP 7.17, each with its own
/// environment.
const GFX1201_WITH_OBJECTS: &[QualifiedToolchain] = &[
    QualifiedToolchain {
        version: HIP_7_16_26385,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS),
        objects: GFX1201_PAIR,
    },
    QualifiedToolchain {
        version: HIP_7_2_26015,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS_720),
        objects: GFX1201_PAIR_72,
    },
    QualifiedToolchain {
        version: HIP_7_2_53211,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS_721),
        objects: GFX1201_PAIR_72,
    },
    QualifiedToolchain {
        version: HIP_7_17_26434,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS_717),
        objects: GFX1201_PAIR_717,
    },
];

/// No recorded environment (gfx942, and the table tests' unlisted architectures).
const VERSION_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::VersionOnly,
    objects: &[],
}];

/// The toolchains the receipts of `arch` were measured under. `bind_objects` adds the
/// exactness-critical objects ([`GFX1151_PAIR`], [`GFX1201_PAIR`]; [`GFX1151_PAIR_717`]
/// under HIP 7.17 on gfx1151, [`GFX1201_PAIR_72`] under ROCm 7.2.x and [`GFX1201_PAIR_717`]
/// under HIP 7.17 on gfx1201: the gate/up pair, plus on gfx1201 the verify window's few-row
/// modules) for the claims that run them (the 35B cells); an architecture without a recorded
/// environment has none to bind.
pub(crate) const fn release_toolchains(
    arch: &str,
    bind_objects: bool,
) -> &'static [QualifiedToolchain] {
    if arch_is(arch, "gfx1151") {
        if bind_objects {
            GFX1151_WITH_OBJECTS
        } else {
            GFX1151_ENV_ONLY
        }
    } else if arch_is(arch, "gfx1201") {
        if bind_objects {
            GFX1201_WITH_OBJECTS
        } else {
            GFX1201_ENV_ONLY
        }
    } else if arch_is(arch, "gfx1100") {
        GFX1100_ENV_ONLY
    } else {
        VERSION_ONLY
    }
}

/// `a == b` for a const context (`str` equality is not const yet).
const fn arch_is(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// An identity equal to the receipts' on `arch` (objects included): a load on a qualified
/// machine, for the table tests.
#[cfg(test)]
pub(crate) fn release_identity(arch: &str) -> ExactnessToolchain {
    ExactnessToolchain::matching(&release_toolchains(arch, true)[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every recorded digest is a SHA-256 hex string, and each bound module is distinct.
    #[test]
    fn recorded_digests_are_wellformed() {
        let hex =
            |digest: &str| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit());
        let inputs = [
            GFX1151_INPUTS,
            GFX1201_INPUTS,
            GFX1151_INPUTS_717,
            GFX1201_INPUTS_720,
            GFX1201_INPUTS_721,
            GFX1201_INPUTS_722,
            GFX1201_INPUTS_717,
            GFX1100_INPUTS,
            // GFX1151_INPUTS_72N (HIPF-1879) and GFX1151_INPUTS_NIXPKGS (HIPF-1902)
            // bind the same halo nixpkgs identity (HIP 7.2.53211-9999, digest f81ca021…);
            // listed once so the distinctness assertion below holds.
            GFX1151_INPUTS_72N,
        ];
        for listed in inputs {
            assert!(!listed.is_empty() && listed.iter().all(|digest| hex(digest)));
        }
        for (i, a) in inputs.iter().enumerate() {
            assert!(inputs[i + 1..].iter().all(|b| a != b));
        }
        for (objects, base, len) in [
            (GFX1151_PAIR, GFX1151_PAIR, 2),
            (GFX1201_PAIR, GFX1201_PAIR, 4),
            (GFX1151_PAIR_717, GFX1151_PAIR, 2),
            (GFX1201_PAIR_72, GFX1201_PAIR, 4),
            (GFX1201_PAIR_717, GFX1201_PAIR, 4),
            // GFX1151_PAIR_72N and GFX1151_PAIR_NIXPKGS are the same gate/up pair
            // (see the inputs note above); listed once.
            (GFX1151_PAIR_72N, GFX1151_PAIR, 2),
        ] {
            assert_eq!(objects.len(), len);
            for (i, a) in objects.iter().enumerate() {
                assert!(objects[i + 1..].iter().all(|b| a.module != b.module));
            }
            assert!(objects.iter().all(|object| hex(object.text_sha256)));
            // Each toolchain binds the same modules as the 7.16 receipt of its arch.
            assert!(objects.iter().zip(base).all(|(a, b)| a.module == b.module));
        }
        for (objects, len) in [
            (GFX1201_W3_OBJECTS_722, 6),
            (GFX1201_NL234_OBJECTS_722, 5),
            (GFX1201_NL34_OBJECTS_722, 4),
        ] {
            assert_eq!(objects.len(), len);
            for (i, a) in objects.iter().enumerate() {
                assert!(objects[i + 1..].iter().all(|b| a.module != b.module));
            }
            assert!(objects.iter().all(|object| hex(object.text_sha256)));
        }
    }

    /// The gfx1201 cells take the verify window's few-row router and dedup modules only as each
    /// listed toolchain builds them: a load whose object of either differs (or was not built)
    /// is refused the cell, and so never runs the few-row path, while the gate/up pair alone
    /// matches; the 7.16 objects do not stand in for another toolchain's. gfx1151 binds none.
    #[test]
    fn few_row_modules_are_bound_per_gfx1201_toolchain() {
        for entry in release_toolchains("gfx1201", true) {
            let identity = ExactnessToolchain::matching(entry);
            assert_eq!(
                identity.admitted_by(release_toolchains("gfx1201", true)),
                Ok(())
            );
            for module in [QWEN4_ROUTER_BF16RT_ROWS, QWEN4_DEDUP_MODULE] {
                let bound = entry.objects.iter().find(|o| o.module == module);
                let bound = bound.unwrap_or_else(|| panic!("{} binds {module}", entry.version));
                let moved = identity.clone().with_object(module, Ok("0".repeat(64)));
                let refusal = moved
                    .admitted_by(release_toolchains("gfx1201", true))
                    .expect_err("a moved few-row object must refuse the cell");
                assert!(refusal.reason().contains(module), "{refusal}");
                let unbuilt = identity
                    .clone()
                    .with_object(module, Err("hipcc failed".to_owned()));
                assert!(unbuilt
                    .admitted_by(release_toolchains("gfx1201", true))
                    .is_err());
                if entry.version != HIP_7_16_26385 {
                    let digest_716 = GFX1201_PAIR.iter().find(|o| o.module == module).unwrap();
                    assert_ne!(bound.text_sha256, digest_716.text_sha256);
                    let with_716 = identity
                        .clone()
                        .with_object(module, Ok(digest_716.text_sha256.to_owned()));
                    assert!(with_716
                        .admitted_by(release_toolchains("gfx1201", true))
                        .is_err());
                }
            }
        }
        for entry in release_toolchains("gfx1151", true) {
            assert!(entry
                .objects
                .iter()
                .all(|o| o.module != QWEN4_ROUTER_BF16RT_ROWS && o.module != QWEN4_DEDUP_MODULE));
        }
    }

    /// ROCm 7.2.0, ROCm 7.2.1 and HIP 7.17 are admitted by the gfx1201 cells only, each with
    /// its own compile environment; none by a lane row or on gfx1151.
    #[test]
    fn gfx1201_extra_toolchains_are_admitted_by_the_cells_only() {
        for entry in &release_toolchains("gfx1201", true)[1..] {
            let identity = ExactnessToolchain::matching(entry);
            assert_eq!(
                identity.admitted_by(release_toolchains("gfx1201", true)),
                Ok(())
            );
            assert!(identity
                .admitted_by(release_toolchains("gfx1201", false))
                .is_err());
            for bind in [false, true] {
                assert!(identity
                    .admitted_by(release_toolchains("gfx1151", bind))
                    .is_err());
            }
        }
        let [_, rocm720, rocm721, hip717] = release_toolchains("gfx1201", true) else {
            panic!("gfx1201 cells list HIP 7.16, ROCm 7.2.0, ROCm 7.2.1 and HIP 7.17");
        };
        // The 7.2.1 environment does not stand in for the 7.2.0 one behind its version line.
        let crossed = ExactnessToolchain::matching(rocm720)
            .with_compile_inputs(Ok(GFX1201_INPUTS_721[0].to_owned()));
        assert!(crossed
            .admitted_by(release_toolchains("gfx1201", true))
            .is_err());
        assert_eq!(rocm721.version, HIP_7_2_53211);
        // HIP 7.17 needs its own gate/up objects; the 7.16 pair under its version line is refused.
        let with_716_pair =
            GFX1201_PAIR
                .iter()
                .fold(ExactnessToolchain::matching(hip717), |identity, object| {
                    identity.with_object(object.module, Ok(object.text_sha256.to_owned()))
                });
        assert!(with_716_pair
            .admitted_by(release_toolchains("gfx1201", true))
            .is_err());
    }

    /// The recorded identities admit themselves and nothing else: no entry is a wildcard except
    /// the version-only claims, which exist only for architectures with no probed environment.
    #[test]
    fn release_identity_is_admitted_by_its_own_arch_only() {
        for arch in ["gfx1151", "gfx1201", "gfx1100"] {
            for bind in [false, true] {
                assert_eq!(
                    release_identity(arch).admitted_by(release_toolchains(arch, bind)),
                    Ok(())
                );
            }
        }
        assert!(release_identity("gfx1151")
            .admitted_by(release_toolchains("gfx1201", false))
            .is_err());
        assert!(release_identity("gfx1201")
            .admitted_by(release_toolchains("gfx1151", false))
            .is_err());
        for other in ["gfx1151", "gfx1201"] {
            assert!(release_identity("gfx1100")
                .admitted_by(release_toolchains(other, false))
                .is_err());
        }
        // Another gfx1100 build host (another ROCm, a Windows build) under the same version
        // line is refused: its lanes run every stage per lane.
        let other_host = release_identity("gfx1100").with_compile_inputs(Ok("0".repeat(64)));
        assert!(other_host
            .admitted_by(release_toolchains("gfx1100", false))
            .is_err());
        assert!(matches!(
            release_toolchains("gfx942", true)[0].inputs,
            QualifiedInputs::VersionOnly
        ));
    }

    /// Halo's nixpkgs HIP 7.2.53211-9999 is admitted by its own bound (the HIPF-1902
    /// lane rows) and, since HIPF-1879, by the object-bound gfx1151 cell toolchains
    /// through their `GFX1151_72N` entry, which binds this same identity (the row-exact
    /// verify cell): not by the 7.16 or 7.17 bounds, not by the env-only rows, not on
    /// gfx1201; its own gate/up objects are required, and the classic ROCm 7.2.1 line
    /// ([`HIP_7_2_53211`]) is a different identity that admits nothing here.
    #[test]
    fn nixpkgs_7_2_53211_is_admitted_only_by_its_own_bound() {
        let nix = ExactnessToolchain::matching(&GFX1151_NIXPKGS);
        assert_eq!(nix.admitted_by(GFX1151_NIXPKGS_BOUND), Ok(()));
        assert!(nix.admitted_by(GFX1151_HIP717_BOUND).is_err());
        assert!(nix.admitted_by(GFX1151_HIP716_BOUND).is_err());
        assert!(nix
            .admitted_by(release_toolchains("gfx1151", false))
            .is_err());
        // HIPF-1879's GFX1151_72N cell entry binds this same identity, so the
        // object-bound gfx1151 cells admit it (rebase resolution of the
        // HIPF-1902/HIPF-1879 semantic conflict; the env-only rows, the 7.16/7.17
        // bounds and the gfx1201 refusals below still hold).
        assert_eq!(nix.admitted_by(release_toolchains("gfx1151", true)), Ok(()));
        for bind in [false, true] {
            assert!(nix
                .admitted_by(release_toolchains("gfx1201", bind))
                .is_err());
        }
        // The classic ROCm 7.2.1 line is not this compiler, even under the same version
        // number: with the nixpkgs environment and objects it is refused on the version
        // line alone.
        let mut classic = ExactnessToolchain::local_compiler(HIP_7_2_53211, true)
            .with_compile_inputs(Ok(GFX1151_INPUTS_NIXPKGS[0].to_owned()));
        for object in GFX1151_PAIR_NIXPKGS {
            classic = classic.with_object(object.module, Ok(object.text_sha256.to_owned()));
        }
        assert!(classic.admitted_by(GFX1151_NIXPKGS_BOUND).is_err());
        // Another compile environment under the nixpkgs line, with the receipts' objects,
        // shares nothing.
        let other_env =
            ExactnessToolchain::matching(&GFX1151_NIXPKGS).with_compile_inputs(Ok("0".repeat(64)));
        assert!(other_env.admitted_by(GFX1151_NIXPKGS_BOUND).is_err());
        // A moved gate/up object under the nixpkgs line shares nothing.
        let object = GFX1151_PAIR_NIXPKGS[0];
        let moved = nix.with_object(object.module, Ok("0".repeat(64)));
        assert!(moved.admitted_by(GFX1151_NIXPKGS_BOUND).is_err());
        // The 7.16 and 7.17 identities are not admitted by the nixpkgs bound either.
        assert!(release_identity("gfx1151")
            .admitted_by(GFX1151_NIXPKGS_BOUND)
            .is_err());
        let hip717 = ExactnessToolchain::matching(&GFX1151_717);
        assert!(hip717.admitted_by(GFX1151_NIXPKGS_BOUND).is_err());
    }

    /// HIP 7.17 on gfx1151 is admitted by the gfx1151 cells (object-bound) and the 35B-only
    /// 7.17 lane rows, never by the env-only rows, the 7.16 lane rows or gfx1201; its own
    /// objects are required, the 7.16 pair is not one of them.
    #[test]
    fn hip717_is_admitted_only_where_its_gates_ran() {
        let hip717 = ExactnessToolchain::matching(&GFX1151_717);
        assert_eq!(hip717.admitted_by(GFX1151_HIP717_BOUND), Ok(()));
        assert_eq!(
            hip717.admitted_by(release_toolchains("gfx1151", true)),
            Ok(())
        );
        assert!(hip717.admitted_by(GFX1151_HIP716_BOUND).is_err());
        assert!(hip717
            .admitted_by(release_toolchains("gfx1151", false))
            .is_err());
        for bind in [false, true] {
            assert!(hip717
                .admitted_by(release_toolchains("gfx1201", bind))
                .is_err());
        }
        assert!(release_identity("gfx1151")
            .admitted_by(GFX1151_HIP717_BOUND)
            .is_err());
        let with_716_pair = GFX1151_PAIR
            .iter()
            .fold(hip717.clone(), |identity, object| {
                identity.with_object(object.module, Ok(object.text_sha256.to_owned()))
            });
        assert!(with_716_pair.admitted_by(GFX1151_HIP717_BOUND).is_err());
        assert!(with_716_pair
            .admitted_by(release_toolchains("gfx1151", true))
            .is_err());
    }

    /// The local rocm-merged toolchain (HIP 7.2.53211-9999) on gfx1151 is admitted by the
    /// gfx1151 cells (object-bound) only: never by the env-only rows, the 7.16/7.17 lane
    /// bounds or gfx1201; its own gate/up objects are required, the 7.16 and 7.17 pairs are
    /// not, and the classic ROCm 7.2.1 line behind the same version digits is a different
    /// toolchain.
    #[test]
    fn local72n_is_admitted_only_where_its_gates_ran() {
        let local = ExactnessToolchain::matching(&GFX1151_72N);
        assert_eq!(local.admitted_by(GFX1151_WITH_OBJECTS), Ok(()));
        assert_eq!(
            local.admitted_by(release_toolchains("gfx1151", true)),
            Ok(())
        );
        assert!(local
            .admitted_by(release_toolchains("gfx1151", false))
            .is_err());
        assert!(local.admitted_by(GFX1151_HIP716_BOUND).is_err());
        assert!(local.admitted_by(GFX1151_HIP717_BOUND).is_err());
        for bind in [false, true] {
            assert!(local
                .admitted_by(release_toolchains("gfx1201", bind))
                .is_err());
        }
        // The classic ROCm 7.2.1 toolchain shares the version digits but not the line.
        let classic_721 = ExactnessToolchain::matching(&release_toolchains("gfx1201", true)[2]);
        assert!(classic_721.admitted_by(GFX1151_WITH_OBJECTS).is_err());
        // Our own objects are required: the 7.16 pair and the 7.17 pair under our version
        // line and environment are refused.
        for pair in [GFX1151_PAIR, GFX1151_PAIR_717] {
            let with_other_pair = pair.iter().fold(local.clone(), |identity, object| {
                identity.with_object(object.module, Ok(object.text_sha256.to_owned()))
            });
            assert!(with_other_pair.admitted_by(GFX1151_WITH_OBJECTS).is_err());
        }
        // And our entry does not admit the 7.16/7.17 identities (version line differs).
        assert!(release_identity("gfx1151")
            .admitted_by(&[GFX1151_72N])
            .is_err());
        assert!(ExactnessToolchain::matching(&GFX1151_717)
            .admitted_by(&[GFX1151_72N])
            .is_err());
    }

    /// Each component of the local entry is required on its own: the classic ROCm 7.2.1 line
    /// with this toolchain's environment and objects, another compile environment under this
    /// line, and a load with either one of the two objects moved are all refused.
    #[test]
    fn local72n_binds_its_line_its_environment_and_each_object() {
        let classic_line = ExactnessToolchain::matching(&QualifiedToolchain {
            version: HIP_7_2_53211,
            ..GFX1151_72N
        });
        assert!(classic_line.admitted_by(GFX1151_WITH_OBJECTS).is_err());
        for env in [
            "0".repeat(64),
            GFX1151_INPUTS_717[0].to_owned(),
            GFX1151_INPUTS[0].to_owned(),
        ] {
            let other_env = ExactnessToolchain::matching(&GFX1151_72N).with_compile_inputs(Ok(env));
            assert!(other_env.admitted_by(GFX1151_WITH_OBJECTS).is_err());
        }
        for object in GFX1151_PAIR_72N {
            let moved = ExactnessToolchain::matching(&GFX1151_72N)
                .with_object(object.module, Ok("0".repeat(64)));
            assert!(
                moved.admitted_by(GFX1151_WITH_OBJECTS).is_err(),
                "{}",
                object.module
            );
        }
    }
}
