// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt

//! Source-aware admission (device-mesh G2).
//!
//! Classifies a retained source once and decides one effective topology BEFORE
//! any destructive side effect (prior-model teardown, VMM init, remap, GPU
//! allocation, carrier entry, collective creation). The load route consumes the
//! [`SourceAdmission`]'s already-open [`ModelSource`] — never re-opening or
//! re-classifying the path. A refusal here leaves whatever model is currently
//! loaded untouched: no teardown, no allocation, no carrier entry, no cache
//! mutation.

use crate::Carrier;
pub use hipfire_arch_qwen4::admission::{
    qwen4_pp_auto_fit, qwen4_pp_chunk_ladder, qwen4_pp_edge_max_bytes, qwen4_pp_negotiate_chunk,
    qwen4_pp_rank_lines, Qwen4PpAutoFit, Qwen4PpBudgetInputs, Qwen4PpRankFit,
    QWEN4_PP_FIRST_BAND_MIN_LAYERS, QWEN4_PP_RESERVE_BYTES,
};
use hipfire_arch_qwen4::config::{Qwen4Config, ARCH_ID as QWEN4_ARCH_ID};
use hipfire_arch_qwen4::{InputModality, Qwen4Capabilities};
use hipfire_runtime::device_mesh::{DeviceMesh, DimKind};
use hipfire_runtime::kv_backend::KvBackend;
use hipfire_runtime::kv_mode::{KvMode, VMode};
pub use hipfire_runtime::loader_api::BatchLoadRequest;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::mesh_placement::{
    pp_rank_order, resolve_edge_transports, AdmittedMesh, AdmittedRank, BandPlacement,
    EdgeTransportPolicy,
};
fn qwen4_vision_tensor_name(name: &str) -> bool {
    [
        "model.visual.",
        "model.vision_tower.",
        "model.vision_projection.",
        "model.multi_modal_projector.",
        "vision_tower.",
        "visual.",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

/// Omission requests automatic VMM where the actual owner can allocate it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackendRequest {
    Automatic,
    Explicit(KvBackend),
}

impl KvBackendRequest {
    pub fn from_override(raw: Option<&str>) -> Result<Self, String> {
        raw.filter(|s| !s.is_empty())
            .map(|s| s.parse().map(Self::Explicit).map_err(|e| format!("{e}")))
            .unwrap_or(Ok(Self::Automatic))
    }
}

/// Effective Qwen3.5 V axis: a typed `kv_v` wins, else developer
/// `HIPFIRE_KV_V` (empty / `q8` = neutral). Resolved once in admission so
/// VMM sizing and the carrier load see the same pair. The env fallback only
/// applies to the Qwen3.5 carrier (arch 5/6) on single-rank tensor topology;
/// other owners never honored it.
fn resolve_kv_v(typed: Option<&str>, arch_id: u32, tp: usize) -> Option<String> {
    let env = hipfire_config::developer_var("HIPFIRE_KV_V").ok();
    resolve_kv_v_from(typed, env.as_deref(), arch_id, tp).map(str::to_string)
}

fn resolve_kv_v_from<'a>(
    typed: Option<&'a str>,
    env: Option<&'a str>,
    arch_id: u32,
    tp: usize,
) -> Option<&'a str> {
    if let Some(v) = typed.filter(|s| !s.is_empty()) {
        return Some(v);
    }
    if !matches!(arch_id, 5 | 6) || tp > 1 {
        return None;
    }
    env.filter(|v| !matches!(*v, "" | "q8"))
}

/// Single authoritative operator warning for an admitted legacy trunk.
pub fn legacy_warning(backend: KvBackend, reason: Option<&str>) -> Option<String> {
    if backend != KvBackend::Legacy {
        return None;
    }
    Some(match reason {
        Some(reason) => format!(
            "WARNING HIPFIRE_KV_BACKEND=legacy: automatic VMM selection unavailable ({reason}); using legacy KV storage. Inspect before benchmarking or filing a PR."
        ),
        None => "WARNING HIPFIRE_KV_BACKEND=legacy: explicitly selected legacy KV storage (--kv-backend legacy or memory.kv_backend); inspect before benchmarking or filing a PR.".to_string(),
    })
}

/// Admitted gfx11 Qwen3.5-family VMM KV combinations.
///
/// Q8 retains the existing gfx1100/gfx1151 and multi-rank admission. Modern
/// FWHT K tiers paired with Q8/Lloyd V use the same static row layouts as their
/// legacy-storage owners, but are admitted only on exact gfx1100 TP1: extending
/// this predicate must not accidentally promote TP2 or gfx1151 without separate
/// lifecycle proof. Givens `legacy-asym*` was removed in 0.5.0.
fn qwen35_gfx11_vmm_supported(
    gpu_arch: &str,
    arch_id: u32,
    tp: usize,
    mode_raw: &str,
    k_raw: Option<&str>,
    v_raw: Option<&str>,
) -> bool {
    if !matches!(gpu_arch, "gfx1100" | "gfx1151") || !matches!(arch_id, 5 | 6) {
        return false;
    }
    let requested_k = k_raw
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(mode_raw)
        .trim();
    if matches!(requested_k, "" | "auto" | "q8") {
        return v_raw.is_none_or(|value| matches!(value.trim(), "" | "q8"));
    }
    if gpu_arch != "gfx1100" || tp != 1 {
        return false;
    }
    let Ok(k) = hipfire_runtime::kv_mode::parse_qwen_k_name(requested_k) else {
        return false;
    };
    let requested_v = v_raw
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("q8");
    let Ok(v) = hipfire_runtime::kv_mode::parse_qwen_v_name(requested_v) else {
        return false;
    };
    matches!(k, KvMode::Fwht2 | KvMode::Fwht3 | KvMode::Fwht4)
        && matches!(v, VMode::Q8 | VMode::Lloyd2 | VMode::Lloyd3 | VMode::Lloyd4)
}

/// An FWHT K override of the Q8/default mode has no certified gfx1151 VMM path.
fn qwen35_gfx1151_fwht_k_override(
    gpu_arch: &str,
    arch_id: u32,
    mode_raw: &str,
    k_raw: Option<&str>,
) -> bool {
    gpu_arch == "gfx1151"
        && matches!(arch_id, 5 | 6)
        && matches!(mode_raw.trim(), "" | "auto" | "q8")
        && k_raw.is_some_and(|raw| {
            matches!(
                hipfire_runtime::kv_mode::parse_qwen_k_name(raw),
                Ok(KvMode::Fwht2 | KvMode::Fwht3 | KvMode::Fwht4)
            )
        })
}

/// Why any participating rank's architecture has no tested VMM KV path for the
/// selected KV mode/axes, or `None` when every participating rank is admitted.
///
/// Order-independent: `["gfx906", "gfx1151"]` and `["gfx1151", "gfx906"]`
/// produce the exact same verdict and reason. An empty `rank_archs` slice falls
/// back to `[primary_arch]` so missing rank metadata never admits VMM by
/// vacuous truth.
fn vmm_kv_arch_refusal(
    primary_arch: &str,
    rank_archs: &[&str],
    arch_id: u32,
    tp: usize,
    mode_raw: &str,
    k_raw: Option<&str>,
    v_raw: Option<&str>,
) -> Option<String> {
    let fallback = [primary_arch];
    let ranks = if rank_archs.is_empty() {
        &fallback[..]
    } else {
        rank_archs
    };
    let mut unsupported: Vec<&str> = ranks
        .iter()
        .copied()
        .filter(|&arch| {
            arch != "gfx1201"
                && !qwen35_gfx11_vmm_supported(arch, arch_id, tp, mode_raw, k_raw, v_raw)
        })
        .collect();
    if unsupported.is_empty() {
        return None;
    }
    unsupported.sort_unstable();
    unsupported.dedup();
    if unsupported.len() == 1 {
        Some(format!(
            "{} has no tested VMM KV path for the selected --kv-mode",
            unsupported[0]
        ))
    } else {
        Some(format!(
            "{} have no tested VMM KV path for the selected --kv-mode",
            unsupported.join(", ")
        ))
    }
}

/// Order-independent Qwen4 VMM refusal across every participating rank.
fn qwen4_vmm_ranks_refusal(
    primary_arch: &str,
    rank_archs: &[&str],
    vmm_runtime_available: bool,
) -> Option<String> {
    let fallback = [primary_arch];
    let ranks = if rank_archs.is_empty() {
        &fallback[..]
    } else {
        rank_archs
    };
    let mut unique_sorted: Vec<&str> = ranks.to_vec();
    unique_sorted.sort_unstable();
    unique_sorted.dedup();
    unique_sorted
        .into_iter()
        .find_map(|arch| hipfire_arch_qwen4::qwen4_vmm_refusal(arch, vmm_runtime_available))
}

/// Architectures of every HIP-visible device in logical ordinal order (`0..N-1`).
///
/// Pure property query (`hipGetDeviceCount` + `hipGetDeviceProperties`): creates
/// no device context and allocates nothing. Returns an empty vector if any rank
/// query fails so admission falls back to KFD / primary `gpu_arch`.
pub fn visible_hip_rank_archs(gpu: &rdna_compute::Gpu) -> Vec<String> {
    let Ok(raw_count) = gpu.hip.device_count() else {
        return Vec::new();
    };
    let count = raw_count.max(0) as usize;
    if count == 0 {
        return Vec::new();
    }
    let mut archs = Vec::with_capacity(count);
    for ordinal in 0..count {
        if ordinal as i32 == gpu.device_id {
            archs.push(gpu.arch.clone());
        } else if let Ok(arch) = gpu.hip.get_arch(ordinal as i32) {
            archs.push(arch);
        } else {
            return Vec::new();
        }
    }
    archs
}

#[derive(Clone, Copy)]
pub struct KvBackendHints<'a> {
    pub kv_mode: Option<&'a str>,
    pub kv_k: Option<&'a str>,
    pub kv_v: Option<&'a str>,
    pub qwen_default_q8: bool,
    pub kv_adaptive: Option<&'a str>,
    pub deepseek4_heterogeneous: bool,
    /// Why this device's runtime cannot back the VMM backend (granularity
    /// query or virtual-address reservation failed, see
    /// `Gpu::vmm_runtime_refusal`), or `None` when it can.
    pub vmm_runtime_refusal: Option<&'a str>,
    /// Free device bytes before this load, queried from HIP at admission.
    pub free_vram_bytes: Option<usize>,
    /// The device is a unified-memory GPU (`Gpu::is_uma`; `hipfire fit`: the
    /// device's own fact). The Qwen3.5 projection keeps the token embedding in
    /// VRAM there (`memory.embed_host` applies to discrete GPUs only).
    pub unified_memory: bool,
    /// Architecture strings of the visible/participating ranks in logical rank
    /// order (`0..N-1`). `None` falls back to KFD startup devices when a
    /// multi-device load agrees on rank 0, else `[gpu_arch]`.
    pub rank_archs: Option<&'a [&'a str]>,
}

impl KvBackendHints<'_> {
    pub const fn without_device() -> Self {
        Self {
            kv_mode: None,
            kv_k: None,
            kv_v: None,
            qwen_default_q8: true,
            kv_adaptive: None,
            deepseek4_heterogeneous: false,
            vmm_runtime_refusal: Some("no device was probed"),
            free_vram_bytes: None,
            unified_memory: false,
            rank_archs: None,
        }
    }
}

/// The one effective topology admitted for a load. `tp>1` (expert-parallel) and
/// `pp>1` (pipeline-parallel) are mutually exclusive; both default to 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectiveTopology {
    Single,
    Pipeline(usize),
    Expert(usize),
}

/// Load-time controls for source admission before teardown or GPU allocation.
#[derive(Clone, Copy, Default)]
pub struct SourceAdmissionOptions {
    /// A resident model or slot exists at admission time. For tp=1 the daemon
    /// retires it before construction; for tp>1 (deferred EP) it can stay
    /// resident through construction and is retired after staging.
    pub replacing_resident: bool,
    pub spec: SpecLoadCfg,
    /// True only when `memory.kv_adaptive` is an active policy. The CLI
    /// serializes its ordinary `off` schema default as a nonempty string.
    pub kv_adaptive: bool,
    pub eagle_drafter: bool,
    pub state_quant: bool,
    pub non_single_compute: bool,
    pub expert_count_override: bool,
}

/// Return whether a per-load adaptive-KV value requests the active controller.
/// The CLI schema default is `Some("off")`, which must remain ordinary AR.
/// Empty values are also inactive because daemon normalization drops them.
pub fn qwen4_kv_adaptive_requested(value: Option<&str>) -> bool {
    value.is_some_and(|value| !value.is_empty() && value != "off")
}

/// Preliminary request only. The admitted profile and SKU decide single-device eligibility.
pub(crate) fn qwen4_mtp_requested(spec: SpecLoadCfg, pp: usize, ep: usize) -> bool {
    use hipfire_config::load_summary::{note, Facet};
    if pp > 1 || ep > 1 {
        let on = spec.mtp == Some(true);
        if !on {
            note(
                Facet::SpecOff,
                if spec.mtp == Some(false) {
                    "MTP off: speculation.mtp=off"
                } else {
                    "MTP off: pp/ep topology (explicit --spec mtp arms it)"
                },
            );
        }
        return on;
    }
    spec.mtp != Some(false)
}

/// Use the same open artifact for the SKU and the admitted profile.
pub(crate) fn qwen4_native_mtp(
    spec_mtp: Option<bool>,
    gpu_arch: &str,
    hfq: &hipfire_runtime::hfq::HfqFile,
    profile: &hipfire_arch_qwen4::config::Qwen4Profile,
) -> Result<bool, String> {
    let route = hipfire_runtime::route_sku::resolve(hfq, None)?.map(|route| route.sku);
    qwen4_native_mtp_routed(spec_mtp, gpu_arch, route, profile)
}

fn qwen4_native_mtp_routed(
    spec_mtp: Option<bool>,
    gpu_arch: &str,
    route: Option<hipfire_runtime::route_sku::RouteSku>,
    profile: &hipfire_arch_qwen4::config::Qwen4Profile,
) -> Result<bool, String> {
    use hipfire_config::load_summary::{note, Facet};
    let retained = hipfire_runtime::config::qwen4_mq4r_excludes_mtp(
        gpu_arch,
        route,
        1,
        1,
        1,
        profile.is_flash_next(),
    );
    let floor = hipfire_arch_qwen4::MTP_MEASURED_AR_FLOOR;
    let verdict = qwen4_native_mtp_for_floor(spec_mtp, retained, floor);
    if verdict == Ok(false) {
        note(
            Facet::SpecOff,
            format!(
                "MTP off: {}",
                qwen4_mtp_off_reason(spec_mtp, retained, floor)
            ),
        );
    }
    verdict
}

/// The reason [`qwen4_native_mtp_for_floor`] returned `Ok(false)`, for the
/// load summary. Only the label of the arm that already decided; the policy
/// itself stays in [`qwen4_native_mtp_for_floor`].
fn qwen4_mtp_off_reason(
    spec_mtp: Option<bool>,
    retained: bool,
    measured_ar_floor: bool,
) -> &'static str {
    if spec_mtp == Some(false) {
        "speculation.mtp=off"
    } else if retained {
        "MQ4R-SKU retained replay path"
    } else if !measured_ar_floor {
        "no measured AR floor (speculation.mtp=auto)"
    } else {
        "declined by policy"
    }
}

/// [`qwen4_native_mtp`]'s policy with the retained-Redline fact and the
/// producer's declared measured AR floor passed in, so the table is testable
/// without a GPU. `auto` attaches only when the producer declared the floor
/// ([`hipfire_config::mtp_mode_admits`]) and the load is not the retained
/// default; explicit `on` ignores the floor and refuses the retained default.
pub(crate) fn qwen4_native_mtp_for_floor(
    spec_mtp: Option<bool>,
    retained: bool,
    measured_ar_floor: bool,
) -> Result<bool, String> {
    use hipfire_config::MtpMode;
    match MtpMode::from_tri_state(spec_mtp) {
        MtpMode::Off => Ok(false),
        MtpMode::On if retained => Err(
            "qwen4: native MTP (speculation.mtp = on) cannot be used with the MQ4R pre-recorded \
             launch path (retained Redline) this model would run on. Set speculation.mtp = off, \
             or load the non-MQ4R HFQM build of this model"
                .into(),
        ),
        MtpMode::On => Ok(true),
        auto @ MtpMode::Auto => {
            Ok(!retained && hipfire_config::mtp_mode_admits(auto, measured_ar_floor))
        }
    }
}

/// Native MTP once the profile is known: the head exists only where the
/// profile declares one (`config.mtp`).  `auto` turns off for a head-free
/// profile; an explicit `speculation.mtp = "on"` (`--spec mtp`) is refused
/// rather than guessed, before any allocation.  A profile with the head keeps
/// the policy decision [`qwen4_native_mtp`] made, except that `auto` follows
/// the profile's own declared measured AR floor on the loaded GPU
/// (`Qwen4Profile::mtp_measured_ar_floor`, `measured_ar_floor` here): the
/// producer-wide declaration [`qwen4_native_mtp`] reads covers Flash-Next,
/// while a model measured separately (Qwen4-35B-A3B) arms `auto` only where its
/// own A/B was measured.  An explicit `on` ignores the floor.
pub(crate) fn qwen4_native_mtp_for_head(
    native_mtp: bool,
    spec_mtp: Option<bool>,
    has_mtp_head: bool,
    profile: &str,
    measured_ar_floor: bool,
) -> Result<bool, String> {
    match (has_mtp_head, spec_mtp) {
        (true, None) if native_mtp && !measured_ar_floor => {
            hipfire_config::load_summary::note(
                hipfire_config::load_summary::Facet::SpecOff,
                format!(
                    "MTP off: no measured AR floor for {profile} on this GPU (speculation.mtp=auto)"
                ),
            );
            Ok(false)
        }
        (true, _) => Ok(native_mtp),
        (false, Some(true)) => Err(format!(
            "qwen4: native MTP (--spec mtp) was requested, but profile {profile} has no MTP head; \
             load a profile with an MTP head or leave speculation.mtp unset"
        )),
        (false, _) => Ok(false),
    }
}

/// Whether the base's metadata declares `qwen4_recipe.id == "stock-fp8"`.
pub(crate) fn stock_fp8_base(hfq: &hipfire_runtime::hfq::HfqFile) -> bool {
    serde_json::from_str::<serde_json::Value>(&hfq.metadata_json)
        .ok()
        .and_then(|meta| {
            meta.pointer("/qwen4_recipe/id")
                .and_then(|id| id.as_str().map(|id| id == "stock-fp8"))
        })
        .unwrap_or(false)
}

/// What the §7.1 policy table decided for one load.
#[derive(Debug)]
pub struct StockMtpDecision<T> {
    /// The bound sidecar to attach (`None` = AR).
    pub sidecar: Option<T>,
    /// L1 `REFUSED` line (auto, bind failed).
    pub refused: Option<String>,
}

impl<T> StockMtpDecision<T> {
    fn ar() -> Self {
        Self {
            sidecar: None,
            refused: None,
        }
    }
}

/// The §7.1 table with the filesystem passed in. `off` calls neither closure (never
/// stats, never opens); `auto` stats the sidecar and, only when it exists, binds it
/// (bound = attach, bind failed = L1 REFUSED line and AR); `on` refuses
/// R1 (absent) or R2 (bind failed) before any allocation.
pub(crate) fn stock_mtp_decision<T>(
    mode: hipfire_config::MtpMode,
    path: &std::path::Path,
    exists: impl FnOnce() -> bool,
    bind: impl FnOnce() -> Result<T, String>,
) -> Result<StockMtpDecision<T>, String> {
    use hipfire_config::MtpMode;
    match mode {
        MtpMode::Off => Ok(StockMtpDecision::ar()),
        MtpMode::Auto => {
            if !exists() {
                return Ok(StockMtpDecision::ar());
            }
            Ok(match bind() {
                Ok(bound) => StockMtpDecision {
                    sidecar: Some(bound),
                    ..StockMtpDecision::ar()
                },
                Err(reason) => StockMtpDecision {
                    refused: Some(
                        hipfire_arch_qwen4::stock_mtp_sidecar::stock_mtp_refusal_line(
                            path, &reason,
                        ),
                    ),
                    ..StockMtpDecision::ar()
                },
            })
        }
        MtpMode::On => {
            if !exists() {
                return Err(format!(
                    "qwen4: native MTP (--spec mtp) needs the stock-FP8 MTP head sidecar {}, which does not \
                     exist; build it with `hipfire-quantize --recipe stock-fp8-mtp-sidecar --input <fp8-checkpoint-dir> --base <model>` \
                     (2.70 GB) or leave speculation.mtp unset",
                    path.display()
                ));
            }
            match bind() {
                Ok(bound) => Ok(StockMtpDecision {
                    sidecar: Some(bound),
                    ..StockMtpDecision::ar()
                }),
                Err(reason) => Err(format!(
                    "qwen4: native MTP (--spec mtp) refused: stock-FP8 MTP sidecar {}: {reason}; rebuild it \
                     against this base or leave speculation.mtp unset",
                    path.display()
                )),
            }
        }
    }
}

/// Resolve the stock-FP8 head sidecar beside `hfq`'s own path. A base that is not the
/// stock-FP8 recipe never has one.
pub fn resolve_stock_mtp_sidecar(
    hfq: &hipfire_runtime::hfq::HfqFile,
    spec_mtp: Option<bool>,
) -> Result<StockMtpDecision<hipfire_arch_qwen4::stock_mtp_sidecar::BoundStockMtpSidecar>, String> {
    let mode = hipfire_config::MtpMode::from_tri_state(spec_mtp);
    if mode == hipfire_config::MtpMode::Off || !stock_fp8_base(hfq) {
        return Ok(StockMtpDecision::ar());
    }
    let path = hipfire_arch_qwen4::stock_mtp_sidecar::qwen4_stock_mtp_sidecar_path(hfq.path());
    stock_mtp_decision(
        mode,
        &path,
        || std::fs::metadata(&path).is_ok(),
        || hipfire_arch_qwen4::stock_mtp_sidecar::bind_stock_mtp_sidecar(hfq, &path),
    )
}

/// The sidecar index sha256 admission bound for each model path (`None` = AR), so the
/// carrier can refuse a sidecar that changed in between (R7).
static ADMITTED_STOCK_MTP: std::sync::Mutex<
    Option<std::collections::BTreeMap<std::path::PathBuf, Option<[u8; 32]>>>,
> = std::sync::Mutex::new(None);

pub(crate) fn record_admitted_stock_mtp(model: &std::path::Path, index_sha256: Option<[u8; 32]>) {
    ADMITTED_STOCK_MTP
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get_or_insert_with(Default::default)
        .insert(model.to_path_buf(), index_sha256);
}

/// R7 against the admission record for `model` (no record = no admission ran here).
pub(crate) fn check_admitted_stock_mtp(
    model: &std::path::Path,
    sidecar_path: &std::path::Path,
    bound: Option<[u8; 32]>,
) -> Result<(), String> {
    let admitted = ADMITTED_STOCK_MTP
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .and_then(|map| map.get(model).copied());
    match admitted {
        Some(admitted) => stock_mtp_r7(sidecar_path, admitted, bound),
        None => Ok(()),
    }
}

/// R7: the sidecar the carrier bound differs from the one admission bound.
pub(crate) fn stock_mtp_r7(
    path: &std::path::Path,
    admitted: Option<[u8; 32]>,
    bound: Option<[u8; 32]>,
) -> Result<(), String> {
    if admitted == bound {
        return Ok(());
    }
    let hex = |sha: Option<[u8; 32]>| {
        sha.map_or_else(
            || "none".to_string(),
            |sha| sha.iter().map(|byte| format!("{byte:02x}")).collect(),
        )
    };
    Err(format!(
        "qwen4: stock-FP8 MTP sidecar {} changed between admission and load (index sha256 {} -> {}); reload",
        path.display(),
        hex(admitted),
        hex(bound)
    ))
}

/// The cache-domain identity of an attached head: a session or prefix snapshot taken
/// with one head is never served under another head or under none.
pub(crate) fn stock_mtp_domain_digest(
    index_sha256: &[u8; 32],
) -> hipfire_runtime::serve_contract::Digest {
    hipfire_runtime::serve_contract::sha256_len_prefixed(&[
        b"qwen4-mtp-sidecar",
        index_sha256.as_slice(),
    ])
}

/// Push [`stock_mtp_domain_digest`] into `sidecar_digests` iff the head is attached.
pub(crate) fn push_stock_mtp_domain_digest(
    sidecar_digests: &mut Vec<hipfire_runtime::serve_contract::Digest>,
    index_sha256: Option<&[u8; 32]>,
) {
    if let Some(index_sha256) = index_sha256 {
        sidecar_digests.push(stock_mtp_domain_digest(index_sha256));
    }
}

/// Sidecar PLE rows (`memory.ple_format`) are admitted for Flash-Next and
/// Qwen4-35B-A3B (the 35B's `auto` is its embedded q8 rows; q4 is an explicit
/// opt-in).  The hot-row store (`memory.ple_hot_store_bytes`), the prewarm
/// and the rank table are Flash-Next-only: any other profile reads its
/// embedded rows directly.  An explicit request for any of them where it is
/// not admitted is refused before allocation; `auto` is skipped, with the
/// returned note for the load log.  Flash-Next never reaches either arm.
pub(crate) fn qwen4_developer_ple_policy(
    flash_next: bool,
    moe_35b: bool,
    id: &str,
    format: hipfire_config::memory::PleFormatRequest,
    hot_store: hipfire_config::memory::PleHotStoreBudget,
) -> Result<Option<String>, String> {
    use hipfire_config::memory::{PleFormatRequest, PleHotStoreBudget};
    if flash_next {
        return Ok(None);
    }
    if format != PleFormatRequest::Auto && !moe_35b {
        return Err(format!(
            "qwen4: memory.ple_format = {format:?} requests PLE sidecar rows, which are Flash-Next-only; \
             developer profile {id} reads its embedded PLE rows (unset memory.ple_format)"
        ));
    }
    match hot_store {
        PleHotStoreBudget::Bytes(0) => Ok(None),
        PleHotStoreBudget::Bytes(bytes) => Err(format!(
            "qwen4: memory.ple_hot_store_bytes = {bytes} requests the PLE hot-row store, which is Flash-Next-only; \
             developer profile {id} reads its embedded PLE rows (set it to 0)"
        )),
        PleHotStoreBudget::Auto => Ok(Some(format!(
            "ple hot store and sidecar prewarm: off (developer profile {id} reads its embedded PLE rows)"
        ))),
    }
}

/// Whether an admitted Qwen4 native MTP head stays attached once
/// `host_mapped_experts` routed-expert tensors were placed in pinned host RAM
/// (`HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS`). Device-resident loads (Strix Halo:
/// MTP text = AR on 8/8, 1.41x), exact gfx1201 (R9700, `auto` placement:
/// greedy MTP text = AR on 8/8 prompts, faster on every one) and exact gfx1100
/// (7900 XTX, trunk D2 CPU arm plus the MTP head D2 executor: +17.8% / +18.9% /
/// +19.8% over AR at 32K / 131K / 250K, target ids identical, per-request AR
/// floor still guards) keep the `auto` default on; other arches with host-mapped experts are unmeasured, so
/// `auto` keeps AR there and only an explicit `speculation.mtp = "on"`
/// (`--spec mtp`) attaches the head. `speculation.mtp = "off"` always keeps
/// AR (the admitted head is never attached then).
///
/// Thin twin over the shared [`hipfire_config::mtp_host_spill_policy`]: the
/// qwen4 admitted list is `&["gfx1100", "gfx1201"]` (the arch clause is data, not a
/// second function). Kept so the two policy call sites in `carriers.rs` keep
/// their typed-`SpecLoadCfg` spelling.
pub(crate) fn qwen4_mtp_with_host_mapped_experts(
    spec: SpecLoadCfg,
    gpu_arch: &str,
    host_mapped_experts: usize,
) -> bool {
    let mode = hipfire_config::MtpMode::from_tri_state(spec.mtp);
    hipfire_config::mtp_host_spill_policy(
        mode,
        host_mapped_experts,
        gpu_arch,
        &["gfx1100", "gfx1201"],
    )
    .attach
}

/// Fail-closed list for partial GPU offload, raised where the arch is dispatched.
///
/// An arch that never reaches the placement resolver must still be refused rather
/// than handed a resident load: "arch crates are typed declarations and the loader
/// owns placement" is only enforceable if an arch that cannot honour a placement
/// never quietly receives one. Returns `Err` naming the offending key and the
/// reason; `Ok(())` when no spill was requested or the source can honour it.
///
/// The trigger stays here — an *explicitly configured* spill (either budget key
/// off `Full`) is refused on an unsupported path (`spill_requested`, so the
/// MoE auto-fit default never trips this gate) — but every refusal dimension
/// is `hipfire_config::memory::spill_support`'s, mapped below to the existing
/// sentences. Wording is verbatim; only the derivation is shared.
pub(crate) fn partial_offload_refusal(
    arch_id: u32,
    source: &ModelSource,
    tp: usize,
    pp: usize,
    ep_experts: Option<usize>,
) -> Result<(), String> {
    use hipfire_config::memory::{spill_requested, spill_support, SpillSupport};
    if !spill_requested() {
        return Ok(());
    }
    let keys = "memory.gpu_layer_budget / memory.moe_expert_budget";
    // Facts the predicate owns: the loader's topology counts, the EP expert
    // count, and the model flags from the source — the tower tensor probe and
    // the parsed Qwen3.5 config (paged/REAP). Tower *tensor* presence decides
    // text-vs-VL, never config metadata (`config.is_vl_text` is the
    // nested-name text wrapper, which a plain text checkpoint carries too), so
    // ask the same probe the admission record uses.
    let ModelSource::Hfq(hfq) = source else {
        return match spill_support(arch_id, tp, pp, ep_experts, false, false, false) {
            SpillSupport::Supported => Ok(()),
            SpillSupport::Refused(refusal) => Err(spill_refusal_message(refusal, keys)),
        };
    };
    let is_vl = probe_vision(source, arch_id)?;
    let (paged_experts, reap_keep) = if matches!(arch_id, 5 | 6) {
        let config = hipfire_arch_qwen35::qwen35::config_from_hfq(hfq)
            .map_err(|e| format!("qwen35 config: {e}"))?;
        (config.paged_experts, config.reap_keep.is_some())
    } else if arch_id == 11 {
        // LFM2.5 parses its own REAP keep-map inside `Lfm2MoeConfig::from_hfq`
        // (`apply_reap_plan`). It has no paged-expert route.
        let config = hipfire_arch_lfm2moe::Lfm2MoeConfig::from_hfq(hfq)
            .map_err(|e| format!("lfm2moe config: {e}"))?;
        (false, config.reap_keep.is_some())
    } else {
        (false, false)
    };
    match spill_support(arch_id, tp, pp, ep_experts, paged_experts, reap_keep, is_vl) {
        SpillSupport::Supported => Ok(()),
        SpillSupport::Refused(refusal) => Err(spill_refusal_message(refusal, keys)),
    }
}

/// Early refusal of `HIPFIRE_DS4_EXPERT_SOURCE=mapped` on a topology the pinned-host owner does
/// not support (tp, pp, the mixed-GPU base load): the GPU-free half of the arch loader's
/// admission, raised where the arch is dispatched. A DS4 source with the opt-in unset, and
/// every other arch, passes untouched. `spill_support` is not consulted: dense spill stays
/// refused for DS4 by `partial_offload_refusal`.
pub(crate) fn deepseek4_expert_source_refusal(
    arch_id: u32,
    tp: usize,
    pp: usize,
    heterogeneous: bool,
) -> Result<(), String> {
    use hipfire_arch_deepseek4::expert_source::{
        mapped_source_refusal, ExpertSourceMode, DS4_ARCH_ID,
    };
    if arch_id != DS4_ARCH_ID {
        return Ok(());
    }
    mapped_source_refusal(
        ExpertSourceMode::from_process()?,
        arch_id,
        tp,
        pp,
        heterogeneous,
    )
}

/// The loader gate's sentences for each `SpillRefusal` dimension — verbatim
/// from the hand-written checks this replaced (`{keys}` is the two budget
/// keys; non-arch arms interpolate their own count).
fn spill_refusal_message(refusal: hipfire_config::memory::SpillRefusal, keys: &str) -> String {
    use hipfire_config::memory::SpillRefusal::*;
    match refusal {
        // Only the Qwen3.5 (dense 5 / MoE 6) and LFM2.5 (11) storage seams
        // place a layer or a routed expert in host RAM. Qwen4 has its own
        // expert-residency route and the other arches have none, so either
        // knob is a request this loader cannot honour.
        Arch(arch_id) => format!(
            "load refused: partial GPU offload ({keys}) is implemented for Qwen3.5 dense and MoE \
             and LFM2.5 only; this source is arch id {arch_id}. Unset both keys for this model"
        ),
        Tp(tp) => format!(
            "load refused: partial GPU offload ({keys}) supports the single-GPU topology only; \
             tp={tp} loads every layer on every rank and never places one in host RAM. Unset both \
             keys for this model"
        ),
        Pp(pp) => format!(
            "load refused: partial GPU offload ({keys}) supports the single-GPU topology only; \
             pp={pp} would put the first pipeline stage's spilled weights in host RAM, which is \
             not supported yet. Unset both keys for this model"
        ),
        ExpertParallel(_) => format!(
            "load refused: partial GPU offload ({keys}) cannot be combined with expert parallelism \
             — an expert is pinned to one rank and its weights stay on that rank's device. Unset \
             both keys for this model"
        ),
        VisionTower => format!(
            "load refused: partial GPU offload ({keys}) cannot place the Qwen3.5-VL vision tower, \
             which is loaded by a separate path. Unset both keys for this model"
        ),
        PagedExperts => format!(
            "load refused: partial GPU offload ({keys}) cannot be combined with paged experts — \
             the weight pager manages those buffers itself and would conflict with the \
             placement. Unset both keys for this model"
        ),
        ReapKeepMap => format!(
            "load refused: partial GPU offload ({keys}) cannot be combined with a REAP keep-map — \
             a pruned-expert model has no host-placement path. Unset both keys for this model"
        ),
    }
}

/// The source-only portion of Qwen4 admission. The validated config and
/// inventory are reused by the executable Single carrier without reopening
/// or reclassifying the HFQM path.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4SourceAdmission {
    pub config: Qwen4Config,
    pub effective_mesh: hipfire_arch_qwen4::EffectiveMesh,
    pub modality: InputModality,
    pub native_mtp: bool,
    pub manifest_source_tensors: usize,
    /// The stock-FP8 MTP head sidecar that bound at admission (`None` = AR only).
    pub mtp_sidecar: Option<Qwen4MtpSidecarAdmission>,
}

/// Path and index sha256 of the sidecar admission bound; the carrier rebinds and
/// must see the same index sha256 (R7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MtpSidecarAdmission {
    pub path: std::path::PathBuf,
    pub index_sha256: [u8; 32],
}

/// Refuse unsupported Qwen4 request dimensions before touching source records.
/// In particular, image/video requests cannot make the boundary inspect vision
/// payloads and then silently fall back to text.
pub fn qwen4_request_admission(
    effective_mesh: hipfire_arch_qwen4::EffectiveMesh,
    modality: InputModality,
    native_mtp: bool,
) -> Result<(), String> {
    let capabilities = if native_mtp {
        Qwen4Capabilities::text_mtp()
    } else {
        Qwen4Capabilities::text_ar()
    };
    if !capabilities.supports_modality(modality) {
        return Err(format!(
            "qwen4: {modality:?} input is not supported by this model route; Qwen4 loads accept \
             text only"
        ));
    }
    if native_mtp && !capabilities.native_mtp {
        return Err(
            "qwen4: native MTP is not supported by this model file; set speculation.mtp = off"
                .into(),
        );
    }
    if !effective_mesh.is_qwen4_admitted() {
        return Err(format!(
            "qwen4: this parallelism combination is not supported (topology.pp={}, tp={}, ep={}). \
             Use pp=1 and tp=1 with topology.ep from 1 to 8, or tp=1 and ep=1 with topology.pp \
             from 2 to 8",
            effective_mesh.pp, effective_mesh.tp, effective_mesh.ep
        ));
    }
    Ok(())
}

/// Exact architectures Qwen4 expert parallelism is admitted on: the EP gather
/// and the grouped MoE route are certified on gfx1100 (7900 XTX) and gfx1201
/// (R9700). Every rank must be the SAME one of them (homogeneous).
pub const QWEN4_EP_ARCHS: [&str; 2] = ["gfx1100", "gfx1201"];

/// The refusal for a safetensors directory handed to a Flash-Next (qwen4) load.
pub(crate) const QWEN4_SAFETENSORS_REFUSAL: &str = "qwen4: safetensors is a conversion input, \
     not an executable HFQ artifact; quantize it first: hipfire quantize <dir>";

/// Under the developer-only logical emulation (`HIPFIRE_EMULATE_GPUS`) the
/// ranks also run aliased on gfx1151 (Strix Halo has one GPU): that proves
/// byte parity and lifecycle on one device, never a physical EP admission.
const QWEN4_EP_EMULATED_ARCHS: [&str; 1] = ["gfx1151"];

fn qwen4_ep_arch_admitted(arch: &str, emulated: bool) -> bool {
    QWEN4_EP_ARCHS.contains(&arch) || (emulated && QWEN4_EP_EMULATED_ARCHS.contains(&arch))
}

/// Qwen4 expert parallelism needs `ep` ranks of one exact, homogeneous
/// gfx1100 or gfx1201 arch and one visible device per rank (or, under the
/// developer-only logical emulation `HIPFIRE_EMULATE_GPUS`, at least one
/// physical device that the ranks alias onto).
/// Check the primary device and the participating prefix of the rank hints.
/// At load, [`qwen4_ep_preflight`] checks the actual devices and peer access.
pub(crate) fn qwen4_ep_geometry_refusal(
    ep: usize,
    pp: usize,
    tp: usize,
    gpu_arch: &str,
    rank_archs: &[&str],
    n_devices: Option<usize>,
    emulated: bool,
) -> Option<String> {
    if ep <= 1 {
        return None;
    }
    if pp != 1 || tp != 1 {
        return Some(format!(
            "qwen4: expert parallelism (topology.ep = {ep}) cannot combine with pipeline/tensor parallelism (pp={pp}, tp={tp})"
        ));
    }
    if !qwen4_ep_arch_admitted(gpu_arch, emulated) {
        return Some(format!(
            "qwen4: expert parallelism (topology.ep = {ep}) requires gfx1100 or gfx1201 on every rank \
             (gfx1151 only under HIPFIRE_EMULATE_GPUS); device 0 is {gpu_arch}"
        ));
    }
    for (rank, &arch) in rank_archs.iter().take(ep).enumerate() {
        if arch != gpu_arch {
            return Some(format!(
                "qwen4: expert parallelism (topology.ep = {ep}) requires the same architecture on every rank; device 0 is {gpu_arch}, rank {rank} is {arch}"
            ));
        }
    }
    let needed = if emulated { 1 } else { ep };
    match n_devices {
        Some(n) if n < needed => Some(if emulated {
            format!(
                "qwen4: logical expert parallelism emulation (topology.ep = {ep}) needs at least 1 visible device, {n} visible"
            )
        } else {
            format!(
                "qwen4: expert parallelism (topology.ep = {ep}) needs {ep} visible devices, {n} visible \
                 (hardware.devices / HIPFIRE_DEVICES)"
            )
        }),
        _ => None,
    }
}

/// Rank -> physical HIP device table for `ep` ranks over `physical_count`
/// visible devices. Physical mode: rank `r` runs on device `r` and `ep`
/// devices must be visible. Emulated (`HIPFIRE_EMULATE_GPUS`, developer-only):
/// rank `r` runs on physical device `r % physical_count` (the
/// `multi_gpu` alias rule) and one physical device is enough.
pub fn qwen4_ep_rank_devices(
    ep: usize,
    physical_count: usize,
    emulated: bool,
) -> Result<Vec<i32>, String> {
    let ids: Vec<i32> = (0..ep as i32).collect();
    if emulated {
        if physical_count == 0 {
            return Err(format!(
                "qwen4: logical expert parallelism emulation (topology.ep = {ep}) needs at least 1 visible device, 0 visible"
            ));
        }
        Ok(hipfire_runtime::multi_gpu::alias_ids(
            &ids,
            physical_count as i32,
        ))
    } else if physical_count < ep {
        Err(format!(
            "qwen4: expert parallelism (topology.ep = {ep}) needs {ep} visible devices, {physical_count} visible"
        ))
    } else {
        Ok(ids)
    }
}

/// Pure core of [`qwen4_ep_preflight`]: `devices[r]` is rank `r`'s physical
/// device (see [`qwen4_ep_rank_devices`]), `archs[d]` is physical device `d`'s
/// architecture; `peer(a, b)` is whether device `a` can access device `b`.
/// Every rank's device must be the same exact gfx1100 or gfx1201 arch (or,
/// with `emulated`, gfx1151) as rank 0's, and every directed pair of DISTINCT
/// physical devices must be accessible (ranks aliased onto one device need no
/// peer access).
pub fn qwen4_ep_device_refusal(
    ep: usize,
    devices: &[i32],
    archs: &[String],
    emulated: bool,
    mut peer: impl FnMut(usize, usize) -> Result<bool, String>,
) -> Result<(), String> {
    if devices.len() < ep {
        return Err(format!(
            "qwen4: expert parallelism (topology.ep = {ep}) needs {ep} rank devices, {} mapped",
            devices.len()
        ));
    }
    let mut arch_of = Vec::with_capacity(ep);
    for &device in devices.iter().take(ep) {
        match usize::try_from(device).ok().and_then(|d| archs.get(d)) {
            Some(arch) => arch_of.push(arch),
            None => {
                return Err(format!(
                    "qwen4: expert parallelism (topology.ep = {ep}) needs {ep} visible devices, {} visible",
                    archs.len()
                ));
            }
        }
    }
    let first = arch_of[0];
    for (rank, arch) in arch_of.iter().enumerate() {
        if !qwen4_ep_arch_admitted(arch, emulated) {
            return Err(format!(
                "qwen4: expert parallelism (topology.ep = {ep}) requires gfx1100 or gfx1201 on every rank \
                 (gfx1151 only under HIPFIRE_EMULATE_GPUS); rank {rank} is {arch}"
            ));
        }
        if *arch != first {
            return Err(format!(
                "qwen4: expert parallelism (topology.ep = {ep}) requires the same architecture on every rank; rank 0 is {first}, rank {rank} is {arch}"
            ));
        }
    }
    let mut probed: Vec<(i32, i32)> = Vec::new();
    for from in 0..ep {
        for to in 0..ep {
            let (a, b) = (devices[from], devices[to]);
            if a == b || probed.contains(&(a, b)) {
                continue;
            }
            probed.push((a, b));
            if !peer(a as usize, b as usize)? {
                return Err(format!(
                    "qwen4: expert parallelism (topology.ep = {ep}) needs peer access between every pair of ranks; \
                     device {a} cannot access device {b}"
                ));
            }
        }
    }
    Ok(())
}

/// Load-time EP device check with real devices: the rank devices
/// ([`qwen4_ep_rank_devices`]: devices `0..ep` of this process's HIP view, in
/// the `hardware.devices` order, or the `r % device_count` aliases under
/// `HIPFIRE_EMULATE_GPUS`) must be visible, share one exact gfx1100 or gfx1201
/// arch, and every directed pair of distinct devices must report
/// `hipDeviceCanAccessPeer`. Returns the rank → HIP device id table.
pub fn qwen4_ep_preflight(hip: &hip_bridge::HipRuntime, ep: usize) -> Result<Vec<i32>, String> {
    let count = hip
        .device_count()
        .map_err(|error| format!("qwen4: EP device count: {error}"))?
        .max(0) as usize;
    let emulated = hipfire_runtime::config::get().emulate_gpus.is_some();
    let devices = qwen4_ep_rank_devices(ep, count, emulated)?;
    let archs = (0..count.min(ep))
        .map(|device| {
            hip.get_arch(device as i32)
                .map(|arch| arch.split(':').next().unwrap_or("").to_string())
                .map_err(|error| format!("qwen4: EP device {device} arch: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    qwen4_ep_device_refusal(ep, &devices, &archs, emulated, |from, to| {
        hip.can_access_peer(from as i32, to as i32)
            .map_err(|error| format!("qwen4: EP peer query {from}->{to}: {error}"))
    })?;
    Ok(devices)
}

/// The expert-parallel degree a loaded model of `arch_id` runs with: the
/// generic `topology.ep` resolver (with the carrier's declared kill switch)
/// for a carrier that declares `ep`, `1` for every other. An invalid
/// configured value was refused at admission, so it reads as `1` here.
pub fn effective_ep(arch_id: u32) -> usize {
    match crate::carrier_for(arch_id).and_then(|carrier| carrier.topology_caps().ep) {
        Some(ep) => hipfire_config::topology::ep_with_kill_switch(ep.kill_switch_env).unwrap_or(1),
        None => 1,
    }
}

/// Device memory a Qwen4 load keeps free beyond the growth it can name
/// (context pages, gather workspace, native MTP request buffers): the first
/// long request's other lazy allocations (measured ~1.9 GiB on Strix Halo
/// with 8192-row chunks), kernel-cache warmup and VMM page rounding.
pub const QWEN4_MEMORY_HEADROOM_BYTES: u64 = 2 << 30;

/// Smallest context an automatic Qwen4 load accepts.
const QWEN4_MIN_AUTO_CONTEXT: usize = 4096;

/// What a Qwen4 load admits of the device memory left free after its own
/// allocations ([`qwen4_memory_admission`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4MemoryAdmission {
    /// Free device memory once the load's own allocations are made.
    pub free: u64,
    /// Target and MTP-head QSA context arenas still unmapped through
    /// `max_seq` (VMM storage maps them as forwards reach them), including
    /// the opt-in F16 arena of the QSA layers.
    pub context_growth: u64,
    /// Gathered QSA prefill workspace still uncommitted through `max_seq`.
    pub gather_growth: u64,
    /// Buffers the first native MTP request allocates and keeps.
    pub mtp_request: u64,
    /// The PLE page cache budget the PLE prewarm / in-load fill was asked
    /// to keep resident at serve time (0 when no PLE rows are cached).
    pub ple_budget: u64,
    /// The PLE page cache budget admitted: `ple_budget` shrunk to what the
    /// free memory leaves after the context, the gather workspace, the MTP
    /// request buffers and the headroom. On unified memory the page cache
    /// counts as free memory but is reclaimable, so it yields to the
    /// context; this is 0 when only the context itself fits.
    pub resident_ple: u64,
    pub headroom: u64,
    /// Additional device bytes left for a vision tower and its largest image.
    /// The tower is uploaded after the text rank is admitted, so this includes
    /// its resident weights once, as well as image activation scratch.
    pub vision_reserve: u64,
    /// Largest context whose growth fits with no PLE page cache resident
    /// (at most the assembled capacity).
    pub card_cap: usize,
    /// The admitted context.
    pub max_seq: usize,
}

impl Qwen4MemoryAdmission {
    /// Everything a request through `max_seq` still commits after load.
    pub fn growth(&self) -> u64 {
        self.context_growth
            .saturating_add(self.gather_growth)
            .saturating_add(self.mtp_request)
    }

    /// What must be free after load: [`Self::growth`] plus the admitted
    /// resident PLE and the headroom.
    pub fn required(&self) -> u64 {
        self.growth()
            .saturating_add(self.resident_ple)
            .saturating_add(self.headroom)
            .saturating_add(self.vision_reserve)
    }

    /// Whether the context took part of the requested PLE page cache budget
    /// (`resident_ple` < `ple_budget`).
    pub fn ple_shrunk(&self) -> bool {
        self.resident_ple < self.ple_budget
    }
}

/// Admit what a Qwen4 load commits after load against the `free` device
/// memory its own allocations left, keeping `headroom` free: VMM context
/// pages and the gathered workspace through a context of `t` tokens
/// (`growth(t)` = `(context, gather)`, monotone, assembled for `capacity`
/// tokens) and the native MTP request buffers. `card_cap` is the largest
/// context that fits with no PLE page cache resident. The `resident_ple`
/// bytes of PLE page cache the prewarm / in-load fill ask to keep resident
/// (unified memory counts them as free) are reclaimable, so the context
/// takes precedence: the admitted PLE budget is shrunk to what the free
/// memory leaves after the context. An automatic load (`requested` = `None`)
/// admits `min(capacity, card_cap)`; an explicit `max_seq` must fit whole.
/// The session cache is not charged: its snapshots yield to context growth.
pub fn qwen4_memory_admission(
    capacity: usize,
    requested: Option<usize>,
    free: u64,
    mtp_request: u64,
    resident_ple: u64,
    headroom: u64,
    growth: impl Fn(usize) -> (u64, u64),
) -> Result<Qwen4MemoryAdmission, String> {
    qwen4_memory_admission_with_reserve(
        capacity,
        requested,
        free,
        mtp_request,
        resident_ple,
        headroom,
        0,
        growth,
    )
}

/// The same admission with an explicit per-load vision reserve. A zero
/// reserve follows the text-only arithmetic and diagnostics unchanged.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_memory_admission_with_reserve(
    capacity: usize,
    requested: Option<usize>,
    free: u64,
    mtp_request: u64,
    resident_ple: u64,
    headroom: u64,
    vision_reserve: u64,
    growth: impl Fn(usize) -> (u64, u64),
) -> Result<Qwen4MemoryAdmission, String> {
    let fixed = mtp_request
        .saturating_add(headroom)
        .saturating_add(vision_reserve);
    let fits = |tokens: usize| {
        let (context, gather) = growth(tokens);
        context.saturating_add(gather).saturating_add(fixed) <= free
    };
    let card_cap = if !fits(0) {
        0
    } else {
        // Largest fitting context in [0, capacity].
        let (mut lo, mut hi) = (0usize, capacity);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    };
    let max_seq = requested.unwrap_or(capacity.min(card_cap));
    let (context_growth, gather_growth) = growth(max_seq);
    let left_for_ple = free
        .saturating_sub(context_growth)
        .saturating_sub(gather_growth)
        .saturating_sub(fixed);
    let admission = Qwen4MemoryAdmission {
        free,
        context_growth,
        gather_growth,
        mtp_request,
        ple_budget: resident_ple,
        resident_ple: resident_ple.min(left_for_ple),
        headroom,
        vision_reserve,
        card_cap,
        max_seq,
    };
    let detail = || {
        let vision = if vision_reserve == 0 {
            String::new()
        } else {
            format!(" + {vision_reserve} bytes vision reserve")
        };
        format!(
            "a {max_seq}-token context needs {} bytes free after load even with no resident PLE page cache ({context_growth} bytes QSA context incl. any F16 arena + {gather_growth} bytes QSA gather workspace + {mtp_request} bytes native MTP request buffers = {} bytes growth, + {headroom} bytes headroom{vision}), and {free} bytes is free after load",
            admission.growth().saturating_add(headroom).saturating_add(vision_reserve),
            admission.growth(),
        )
    };
    match requested {
        None if max_seq < QWEN4_MIN_AUTO_CONTEXT.min(capacity) => Err(format!(
            "qwen4: device memory cannot hold an automatic context: {}; with the current free host memory the context fits up to {card_cap} tokens (this limit moves with free host memory); free host memory",
            detail()
        )),
        Some(requested) if requested > card_cap => Err(format!(
            "qwen4: max_seq {requested} does not fit device memory: {}; with the current free host memory the context fits up to {card_cap} tokens (this limit moves with free host memory); lower memory.max_seq to at most {card_cap} or omit it",
            detail()
        )),
        _ => Ok(admission),
    }
}

/// Whether `hfq` carries the Qwen4 PLE n-gram table in either form: the 128
/// shard tensors (monolithic) or the split-base marker.  Anything else is no
/// PLE-bearing base at all and keeps failing in the artifact admission with
/// its own inventory/config diagnostic instead of a PLE-rows one.
fn qwen4_ple_rows_layout_present(hfq: &hipfire_runtime::hfq::HfqFile) -> bool {
    hfq.ple_rows_marker().is_some()
        || hfq
            .tensors()
            .iter()
            .any(|tensor| hipfire_arch_qwen4::weights::is_ple_shard_name(&tensor.name))
}

/// Resolve and attach the Qwen4 PLE rows source (`memory.ple_format`) on an
/// opened HFQ source.  Sidecars are looked up beside `path` exactly as given,
/// then beside its canonical target.  A missing sidecar is an error: the load
/// path never derives (`hipfire ple derive` is the explicit step).  Idempotent;
/// a no-op for non-HFQ sources and for a source that is not a PLE-bearing
/// Qwen4 base.  Returns the choice for the load log (`None` when nothing was
/// resolved).
pub fn resolve_qwen4_ple_rows(
    source: &mut ModelSource,
    path: &str,
    gpu_arch: &str,
) -> Result<Option<hipfire_runtime::ple_sidecar::PleRowsChoice>, String> {
    let ModelSource::Hfq(hfq) = source else {
        return Ok(None);
    };
    resolve_qwen4_ple_rows_hfq(hfq, path, gpu_arch)
}

/// [`resolve_qwen4_ple_rows`] on an opened HFQ file.  A base without the
/// Flash-Next PLE layout (a developer profile's embedded rows, or a profile
/// without PLE) has no sidecar to resolve and yields `None`.
pub fn resolve_qwen4_ple_rows_hfq(
    hfq: &mut hipfire_runtime::hfq::HfqFile,
    path: &str,
    gpu_arch: &str,
) -> Result<Option<hipfire_runtime::ple_sidecar::PleRowsChoice>, String> {
    resolve_qwen4_ple_rows_requested(hfq, path, hipfire_config::memory::ple_format(), gpu_arch)
}

/// [`resolve_qwen4_ple_rows_hfq`] for an explicit `memory.ple_format`
/// request.  The load path's resolve policy lives here: it never derives a
/// missing q4 sidecar, whatever the request (a q4 request alone is not
/// consent to write a ~29 GB file; `hipfire ple derive` is the explicit step).
fn resolve_qwen4_ple_rows_requested(
    hfq: &mut hipfire_runtime::hfq::HfqFile,
    path: &str,
    request: hipfire_config::memory::PleFormatRequest,
    gpu_arch: &str,
) -> Result<Option<hipfire_runtime::ple_sidecar::PleRowsChoice>, String> {
    if !qwen4_ple_rows_layout_present(hfq) {
        return Ok(None);
    }
    // Qwen4-35B-A3B: `auto` is the embedded q8 rows on every arch (the q4
    // sidecar is explicit opt-in); a `.ple-q4` beside the file is not picked.
    let request =
        hipfire_arch_qwen4::artifact::effective_ple_format_request(&hfq.metadata_json, request);
    if qwen4_ple_rows_fp8(hfq) {
        // Stock-FP8 PLE rows are the artifact's own qt=56 shards (their scale
        // is per shard): there is no q4/q8 sidecar to resolve or derive.
        return match request {
            hipfire_config::memory::PleFormatRequest::Auto => Ok(None),
            format => Err(format!(
                "qwen4: memory.ple_format = {format:?} requests PLE sidecar rows, but this \
                 stock-FP8 artifact reads its embedded FP8E4M3PT PLE rows; unset memory.ple_format"
            )),
        };
    }
    hipfire_runtime::ple_sidecar::resolve_and_attach_ple_rows(
        hfq,
        std::path::Path::new(path),
        request,
        gpu_arch,
        hipfire_runtime::ple_sidecar::ResolvePolicy {
            derive_missing_q4: false,
            progress: None,
        },
    )
    .map(Some)
    .map_err(|error| format!("qwen4: PLE rows: {error}"))
}

/// Whether the base's embedded PLE shards are qt=56 FP8E4M3PT rows (the
/// stock-FP8 recipe).
fn qwen4_ple_rows_fp8(hfq: &hipfire_runtime::hfq::HfqFile) -> bool {
    hfq.tensors().iter().any(|tensor| {
        tensor.quant_type == 56 && hipfire_arch_qwen4::weights::is_ple_shard_name(&tensor.name)
    })
}

/// Validate a reserved arch-16 HFQM source without allocating weights.
///
/// The architecture crate owns the complete source/index contract.  Loader
/// admission only adds request/topology policy and retains the receipt's
/// value-only config/count for the carrier handoff.
pub fn admit_qwen4_source(
    source: &ModelSource,
    effective_mesh: hipfire_arch_qwen4::EffectiveMesh,
    modality: InputModality,
    native_mtp: bool,
    spec_mtp: Option<bool>,
    gpu_arch: &str,
) -> Result<Qwen4SourceAdmission, String> {
    qwen4_request_admission(effective_mesh, modality, native_mtp)?;
    let ModelSource::Hfq(hfq) = source else {
        return Err(QWEN4_SAFETENSORS_REFUSAL.into());
    };
    // §7.1: the stock-FP8 head sidecar is resolved before artifact admission and only
    // when the base is the stock-FP8 recipe. `off` never touches the filesystem.
    let decision = resolve_stock_mtp_sidecar(hfq, spec_mtp)?;
    if let Some(refused) = &decision.refused {
        eprintln!("{refused}");
    }
    let mtp_sidecar = decision.sidecar;
    if stock_fp8_base(hfq) {
        record_admitted_stock_mtp(
            hfq.path(),
            mtp_sidecar.as_ref().map(|bound| bound.index_sha256),
        );
    }
    let receipt = hipfire_arch_qwen4::artifact::admit_hfqm_artifact_with(
        hfq,
        Some(gpu_arch),
        mtp_sidecar.as_ref(),
    )
    .map_err(|error| error.to_string())?;
    // An inventory-valid developer profile the executor cannot run (a
    // synthetic MoE, a RoPE base the QSA kernels lack, a build without
    // `qwen4-dev-profiles`) is refused here, not after the weights upload.
    hipfire_arch_qwen4::bundle::admit_executable_profile(&receipt.config)
        .map_err(|error| format!("qwen4: {error}"))?;
    // The profile is known now: the head-free and developer-PLE refusals
    // happen here, before any weight is allocated or any model torn down.
    let native_mtp = if effective_mesh.pp == 1 && effective_mesh.ep == 1 {
        qwen4_native_mtp(spec_mtp, gpu_arch, hfq, &receipt.config.profile)? && native_mtp
    } else {
        native_mtp
    };
    let native_mtp = qwen4_native_mtp_for_head(
        native_mtp,
        spec_mtp,
        receipt.config.mtp.is_some(),
        receipt.config.profile.id(),
        receipt.config.profile.mtp_measured_ar_floor(gpu_arch),
    )?;
    // The recipe's device admission: a stock-FP8 artifact needs FP8 expert
    // kernels (gfx942 only), one device and every routed expert resident.
    let host_mapped_experts = hipfire_arch_qwen4::expert_residency::expert_vram_layers_from_env()
        .map_err(|error| format!("qwen4: {error}"))?
        .is_some();
    // A pipeline band keeps every routed expert resident (packed aggregates
    // or, for an expert-slab artifact, its own layers' slab arenas); no band
    // layer is host-mapped.
    if effective_mesh.pp > 1 && host_mapped_experts {
        return Err(qwen4_pp_unsupported(
            effective_mesh.pp,
            "host-mapped routed experts (HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS)",
        ));
    }
    hipfire_arch_qwen4::admission::admit_recipe_on_device(
        receipt.recipe(),
        gpu_arch,
        effective_mesh,
        native_mtp,
        host_mapped_experts && receipt.recipe().fp8_experts(),
        mtp_sidecar.is_some(),
    )
    .map_err(|error| error.to_string())?;
    qwen4_developer_ple_policy(
        receipt.config.profile.is_flash_next(),
        receipt.config.profile.is_moe_35b(),
        receipt.config.profile.id(),
        hipfire_config::memory::ple_format(),
        hipfire_config::memory::ple_hot_store_bytes(),
    )?;
    Ok(Qwen4SourceAdmission {
        config: receipt.config,
        effective_mesh,
        modality,
        native_mtp,
        manifest_source_tensors: receipt.source_tensor_count,
        mtp_sidecar: mtp_sidecar.as_ref().map(|bound| Qwen4MtpSidecarAdmission {
            path: bound.path.clone(),
            index_sha256: bound.index_sha256,
        }),
    })
}

/// A source admitted before any destructive side effect.
pub struct SourceAdmission {
    /// The already-open source. The single/pp route consumes it (no second
    /// open); the EP route re-opens `path` per rank and drops this handle.
    pub source: ModelSource,
    pub arch_id: u32,
    pub is_dir: bool,
    /// Tower-tensor presence decides text-vs-VL; config metadata alone never
    /// does (remediation contract `179a20d7f`).
    pub has_vision: bool,
    pub topology: EffectiveTopology,
    pub kv_backend: KvBackend,
    /// Single admitted sequence limit consumed by both daemon and loader.
    pub max_seq: usize,
    /// Reason for automatic legacy fallback; absent for explicit selection.
    pub kv_backend_reason: Option<String>,
    /// Effective context and the two default limits (when Qwen owns growing VMM KV).
    pub sequence: Option<SequenceResolution>,
    /// Why an automatic sequence bound retained legacy behavior.
    pub sequence_reason: Option<&'static str>,
    pub kv_backend_request: KvBackendRequest,
    pub qwen_default_q8: bool,
    /// Effective V axis ([`resolve_kv_v`]); the loader hands exactly this to
    /// the carrier.
    pub kv_v: Option<String>,
    /// The resolved carrier (single/pp path). `None` for expert-parallel, which
    /// dispatches on `arch_id` directly rather than through the registry.
    pub carrier: Option<&'static dyn Carrier>,
    /// Validated vision-tower sidecar (`params.vision` / `HIPFIRE_VISION_SIDECAR`).
    /// `Some` only when the sidecar opened, carries the trunk's VL family arch
    /// id (Qwen3.5-VL 5|6, EmbeddingGemma-2 18), and holds that family's tower
    /// probe tensor; the single/pp route threads it into `LoadCtx`, which the
    /// arch crate opens at load. `None` = trunk-only (or explicit opt-out via
    /// empty string).
    pub vision_path: Option<std::path::PathBuf>,
    /// The resolved `vision.mode` ladder value (`auto`/`resident`/`on`/`off`). The
    /// carrier needs it to gate `<stem>.vl` sibling discovery: `vision_path`
    /// alone cannot distinguish "off" (never probe a sibling) from "auto with
    /// no explicit sidecar" (probe allowed). `off` suppresses discovery.
    pub vision_mode: String,
    /// The one admitted mesh: topology, physical identity of every logical
    /// rank (HIP ordinal + PCI id + arch), per-edge transports and
    /// numerical-policy identity. Normalized here exactly once; no later
    /// stage rereads the raw pp/tp/ep request.
    pub mesh: AdmittedMesh,
    /// Pipeline band placement (`Some` only for the pp>1 Qwen3.5 load). Built
    /// from the single `BandPlacement` authority at admission.
    pub pp_bands: Option<BandPlacement>,
    /// Explicit per-stage layer counts, read from `HIPFIRE_PP_LAYERS` once at
    /// admission and normalized through `BandPlacement::from_counts`. `None`
    /// = the historical uniform split (`Gpus::init_uniform`, which keeps its
    /// free-VRAM delta gate); `Some` = `Gpus::init_layers`. Carriers consume
    /// this value and never reread the environment.
    pub pp_layer_counts: Option<Vec<usize>>,
    /// The continuous-batch request of this load (default off). Admission
    /// never sets it; the caller that will stage lanes after the load sets it
    /// on the admitted handle before the load, and the carrier forwards it
    /// through `LoadCtx::batch_request`.
    pub batch_request: BatchLoadRequest,
    /// The typed `topology.ep_ar_wire` of this load (default bf16). Admission never sets it;
    /// the caller sets it on the admitted handle from the load request and the carrier forwards
    /// it through `LoadCtx::ep_ar_wire`.
    pub ep_ar_wire: hipfire_config::topology::EpArWire,
}
/// The physical VMM reservation equals `max_seq`; it must grow to the full
/// card-admitted bound. Explicit overrides may exceed it by operator request.
#[derive(Debug, Clone)]
pub struct SequenceResolution {
    pub max_seq: usize,
    pub bound: &'static str,
    pub model_ctx: usize,
    pub card_cap: usize,
    pub kv_mode: &'static str,
    /// The pre-teardown capacity projection this resolution was admitted
    /// against ([`qwen35_card_projection`]); `None` where no projection runs
    /// (Qwen4 on unified memory measures after load).
    pub projection: Option<Qwen35CardProjection>,
}

/// The pre-teardown context-capacity projection of a single-card Qwen3.5
/// VMM load ([`qwen35_card_projection`]), itemised so `hipfire fit` reports
/// the same numbers admission refuses on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35CardProjection {
    /// Free device bytes before the load (`KvBackendHints::free_vram_bytes`).
    pub free: usize,
    /// Projected resident weights: every tensor of the HFQ file at its
    /// payload size, ROCr-rounded per allocation (device weights are exactly
    /// the file, plus the rounding), less a token embedding the load pins in
    /// host RAM ([`Self::host_pinned`]).
    pub weights: usize,
    /// Token embedding bytes the load places in pinned host RAM instead of
    /// VRAM (`memory.embed_host` on a discrete GPU); 0 when it stays on the card.
    /// Not charged against `free`.
    pub host_pinned: usize,
    /// The DeltaNet recurrent state and stream carry the load allocates after
    /// the weights (the default Q8 + error-feedback state).
    pub state: usize,
    /// The HIP runtime's own footprint (context, code objects, graph pools):
    /// [`hip_bridge::HIP_RUNTIME_RESERVE_BYTES`].
    pub runtime: usize,
    /// The minimum viable prefill scratch reservation.
    pub scratch: usize,
    /// VMM page rounding across the K/V owners.
    pub page_rounding: usize,
    /// Selected K+V bytes per token over the full-attention layers.
    pub bytes_per_token: usize,
    /// Flash-attention partials per token of context capacity: the shared
    /// partials buffer is sized from the load's provisional context, so every
    /// token of it costs this on top of its KV bytes.
    pub partials_per_token: usize,
    /// Largest context the remaining free memory holds.
    pub card_cap: usize,
    /// The checkpoint's trained window (`max_position_embeddings`).
    pub model_ctx: usize,
    pub kv_mode: &'static str,
}

impl Qwen35CardProjection {
    /// Bytes charged before any KV token: everything the load makes resident
    /// or reserves besides the KV rows and their per-token partials.
    pub fn fixed_bytes(&self) -> usize {
        self.weights
            .saturating_add(self.state)
            .saturating_add(self.runtime)
            .saturating_add(self.scratch)
            .saturating_add(self.page_rounding)
    }

    /// Bytes one token of context costs: its KV rows plus its share of the
    /// flash-attention partials.
    pub fn bytes_per_context_token(&self) -> usize {
        self.bytes_per_token.saturating_add(self.partials_per_token)
    }
}

/// The context a Qwen4 admission works from: an omitted `max_seq` on a
/// discrete GPU is the default context (it keeps no automatic sequence);
/// everything else, including an explicit value on any GPU, is unchanged.
fn qwen4_requested_context(unified_memory: bool, max_seq: usize) -> usize {
    if max_seq == 0 && !unified_memory {
        hipfire_arch_qwen4::QWEN4_DEFAULT_CONTEXT
    } else {
        max_seq
    }
}

/// The Qwen4 sequence on a unified-memory APU: an omitted `max_seq` is
/// automatic (the model's context, capped by the measured card capacity at
/// load), an explicit one is honored and re-checked against the free memory
/// after load ([`qwen4_memory_admission`]). A discrete GPU resolves no
/// sequence, so its requested context is never memory-admitted here.
fn qwen4_context_sequence(
    unified_memory: bool,
    max_seq: usize,
    model_ctx: usize,
    kv_mode: &'static str,
) -> Option<SequenceResolution> {
    unified_memory.then(|| SequenceResolution {
        max_seq: if max_seq == 0 { model_ctx } else { max_seq },
        bound: if max_seq == 0 { "pending" } else { "user" },
        model_ctx,
        card_cap: 0,
        kv_mode,
        projection: None,
    })
}

/// Pure text-vs-VL decision. The vision tower tensor decides; configuration
/// metadata alone never does. Every Qwen3.5-family HF config embeds
/// `vision_config` even for text-only quantized artifacts, so a config marker
/// without the tower is the text backbone, not a refusal.
///
/// LFM2 is the one exception that *refuses*: a tower tensor with no parseable
/// `vision_config` metadata is malformed (carriers.rs:1553-1558) and fails
/// closed rather than silently loading as text.
///
/// Contract provenance: remediation commit `179a20d7f` ("classify Qwen3.5/LFM2
/// sources by vision tower tensor, not config markers").
pub fn classify_vision(
    arch_id: u32,
    has_vision_tensor: bool,
    has_vision_config: bool,
) -> Result<bool, String> {
    match arch_id {
        // Qwen3.5 dense (5) / MoE (6): the tower tensor alone decides.
        5 | 6 => Ok(has_vision_tensor),
        // LFM2 (11): tower + config both required; tower-without-config refuses.
        11 => {
            if has_vision_tensor && !has_vision_config {
                return Err(
                    "lfm2moe: artifact carries vision tensors but no vision_config \
                     metadata — requantize with --include-vision"
                        .into(),
                );
            }
            Ok(has_vision_tensor)
        }
        // Qwen4's conditional-generation name does not imply a vision route.
        // A text artifact is capable when no tower records are present; a
        // tower-bearing artifact is refused rather than probed as an image
        // request or silently downgraded to text.
        QWEN4_ARCH_ID => {
            if has_vision_tensor {
                Err(
                    "qwen4: this model file contains vision tensors, but Qwen4 loads text only; \
                     use the text-only build of the model"
                        .into(),
                )
            } else {
                Ok(false)
            }
        }
        _ => Ok(false),
    }
}

/// Read the vision-tower probes out of an already-open source and fold them
/// through [`classify_vision`]. Read-only: probes the HFQ tensor index and (for
/// LFM2) parses `vision_config` metadata; touches no GPU state.
fn probe_vision(src: &ModelSource, arch_id: u32) -> Result<bool, String> {
    let ModelSource::Hfq(hfq) = src else {
        return classify_vision(arch_id, false, false);
    };
    let (has_tensor, has_config) = match arch_id {
        5 | 6 => (
            hfq.tensor_data("model.visual.patch_embed.proj.weight")
                .is_some(),
            // Qwen3.5 does not use the config in the decision; config parse is
            // soft (carriers.rs:527-544). A dummy `false` is never read.
            false,
        ),
        11 => (
            hfq.tensor_data("model.vision_tower.vision_model.embeddings.patch_embedding.weight")
                .is_some(),
            hipfire_arch_lfm2_vl::vision_config_from_hfq(hfq).is_some(),
        ),
        QWEN4_ARCH_ID => (
            hfq.tensors()
                .iter()
                .any(|tensor| qwen4_vision_tensor_name(&tensor.name)),
            false,
        ),
        _ => (false, false),
    };
    classify_vision(arch_id, has_tensor, has_config)
}

/// Tower probe tensor shared by the Qwen3.5-VL trunk and its `.vl` sidecar.
const VISION_PROBE_TENSOR: &str = "model.visual.patch_embed.proj.weight";

/// EmbeddingGemma-2 (arch 18) tower probe: the vision patch embedder. The
/// checkpoint carries the tower under flat `vision_tower.*` names — there is
/// no `model.visual.` alias — so the Qwen probe never resolves there, and the
/// two families must not share one probe.
const EMBED_GEMMA_VISION_PROBE_TENSOR: &str = "vision_tower.patch_embedder.input_proj.weight";

/// The sidecar family owns validation and optional load policy. Keep these
/// together so front-door admission does not redispatch on architecture ids.
struct VisionSidecarFamily {
    archs: &'static [u32],
    expected: &'static str,
    probe: &'static str,
    remedy: &'static str,
    validate: Option<fn(&hipfire_runtime::hfq::HfqFile) -> Result<(), String>>,
    resolve: Option<VisionSidecarResolver>,
}

type VisionSidecarResolver =
    fn(&str, Option<&str>, bool, EffectiveTopology) -> Result<Option<std::path::PathBuf>, String>;

fn validate_qwen4_vision_sidecar(sidecar: &hipfire_runtime::hfq::HfqFile) -> Result<(), String> {
    let config = hipfire_arch_qwen4::vision::config_from_hfq(sidecar)?;
    hipfire_arch_qwen4::vision::validate_hfq(sidecar, &config)
}

fn resolve_qwen4_vision_load(
    mode: &str,
    path: Option<&str>,
    is_dir: bool,
    topology: EffectiveTopology,
) -> Result<Option<std::path::PathBuf>, String> {
    let resolved = resolve_qwen4_vision_mode(mode, path, is_dir)?;
    if resolved.is_some()
        && (topology != EffectiveTopology::Single || hipfire_config::topology::qwen4_ep()? > 1)
    {
        return Err(
            "qwen4: image input currently requires a single-device load (tp=pp=ep=1)".into(),
        );
    }
    Ok(resolved)
}

fn vision_sidecar_family(arch_id: u32) -> Option<VisionSidecarFamily> {
    match arch_id {
        // Qwen3.5 dense and MoE accept either shared tower family stamp.
        5 | 6 => Some(VisionSidecarFamily {
            archs: &[5, 6],
            expected: "5|6",
            probe: VISION_PROBE_TENSOR,
            remedy: "pack the tower with `hipfire-quantize <hf-dir> --include-vision --include-prefix model.visual.`",
            validate: None,
            resolve: None,
        }),
        // Same visual.* names; different projector width and token ids.
        QWEN4_ARCH_ID => Some(VisionSidecarFamily {
            archs: &[QWEN4_ARCH_ID],
            expected: "16",
            probe: VISION_PROBE_TENSOR,
            remedy: "pack the tower with `hipfire-quantize --qwen4-flash-next --vision-only --input hf://Qwen/Qwen3.8-Flash-Next@<40-hex-revision> --output <sidecar.hfq>`",
            validate: Some(validate_qwen4_vision_sidecar),
            resolve: Some(resolve_qwen4_vision_load),
        }),
        18 => Some(VisionSidecarFamily {
            archs: &[18],
            expected: "18",
            probe: EMBED_GEMMA_VISION_PROBE_TENSOR,
            remedy: "requantize with `hipfire-quantize <hf-dir>` (the EmbeddingGemma-2 pack writes the `.vl` tower sidecar beside the trunk)",
            validate: None,
            resolve: None,
        }),
        _ => None,
    }
}

/// Validate the optional vision-tower sidecar and return its resolved path.
/// Fail-closed: an unopenable, wrong-family, or tower-less sidecar refuses
/// with a message naming the remedy. The sidecar opens read-only as a
/// SEPARATE `HfqFile` (never `attach_overlay` — REAP rejects additive tensor
/// names, hfq.rs:391-427). Empty string counts as unset (explicit opt-out,
/// same semantics as `HIPFIRE_DFLASH_DRAFT`).
fn resolve_vision_sidecar(
    vision: Option<&str>,
    arch_id: u32,
    is_dir: bool,
) -> Result<Option<std::path::PathBuf>, String> {
    let path = match vision.filter(|s| !s.is_empty()) {
        Some(p) => p,
        None => return Ok(None),
    };
    if is_dir {
        return Err(format!(
            "vision sidecar '{path}' requires an HFQ trunk: safetensors directory \
             sources cannot carry a sidecar tower"
        ));
    }
    let Some(family) = vision_sidecar_family(arch_id) else {
        return Err(format!(
            "vision sidecar '{path}' requested for arch_id={arch_id}: vision sidecars \
             only serve Qwen3.5-VL (arch_id 5|6), Flash-Next (arch_id 16), and EmbeddingGemma-2 (arch_id 18) trunks"
        ));
    };
    let sidecar = hipfire_runtime::hfq::HfqFile::open(std::path::Path::new(path))
        .map_err(|e| format!("vision sidecar '{path}': open failed: {e}"))?;
    let VisionSidecarFamily {
        archs,
        expected,
        probe,
        remedy,
        validate,
        ..
    } = family;
    if !archs.contains(&sidecar.arch_id) {
        return Err(format!(
            "vision sidecar '{path}' has arch_id={} (expected {expected}): {remedy}",
            sidecar.arch_id
        ));
    }
    if sidecar.tensor_data(probe).is_none() {
        return Err(format!(
            "vision sidecar '{path}' carries no vision tower tensor '{probe}': {remedy}"
        ));
    }
    if let Some(validate) = validate {
        validate(&sidecar)?;
    }
    Ok(Some(std::path::PathBuf::from(path)))
}

/// Match beta's four modes. Auto/resident allow a missing tower, on requires
/// one, and off does not open a path. Flash Next maps every loaded tower to
/// resident storage; the shared streamed route remains available to other arches.
fn resolve_qwen4_vision_mode(
    mode: &str,
    path: Option<&str>,
    is_dir: bool,
) -> Result<Option<std::path::PathBuf>, String> {
    let mode = if mode.is_empty() {
        hipfire_config::vision_mode_default()
    } else {
        mode
    };
    match mode {
        "off" => Ok(None),
        "auto" | "resident" => resolve_vision_sidecar(path, QWEN4_ARCH_ID, is_dir),
        "on" => resolve_vision_sidecar(path, QWEN4_ARCH_ID, is_dir)?.map(Some).ok_or_else(||
            "qwen4: vision_mode=on requires the Flash-Next vision sidecar; provide --vision <qwen3.8-flash-next-vision.hfq>".into()),
        _ => Err(format!("qwen4: invalid vision_mode '{mode}'; expected auto, resident, on or off")),
    }
}

/// Maple head-overlay arch id (`hipfire-quantize --head-only` carriers).
const MAPLE_ARCH_ID: u32 = 15;

/// Validate a `--head` overlay against the already-open base and attach it so
/// the retained source IS the effective base+head: loading consumes it with
/// no second open. Every refusal fires here, before prior-model teardown.
/// Empty string counts as unset (explicit opt-out, same as vision/draft).
/// Refusals, never silent fallbacks: serving the base head when an overlay
/// was requested hands back a model the operator did not ask for.
fn admit_head_overlay(
    head: Option<&str>,
    base: &mut ModelSource,
    arch_id: u32,
    topology: EffectiveTopology,
) -> Result<(), String> {
    let path = match head.filter(|s| !s.is_empty()) {
        Some(p) => p,
        None => return Ok(()),
    };
    if base.is_dir() {
        return Err(format!(
            "--head '{path}' requires an HFQ trunk: safetensors directory \
             sources cannot carry a head overlay"
        ));
    }
    if topology != EffectiveTopology::Single {
        return Err(format!(
            "--head '{path}' requires a single-device load (tp=1, pp=1): \
             expert/pipeline-parallel loads use the head baked into the model file"
        ));
    }
    if arch_id != MAPLE_ARCH_ID {
        return Err(format!(
            "--head '{path}' requested for arch_id={arch_id}: head overlays only \
             serve Maple (arch_id 15) — refusing rather than silently serving \
             the base head"
        ));
    }
    let ModelSource::Hfq(hfq) = &mut *base else {
        return Err(format!("--head '{path}' requires an HFQ trunk"));
    };
    // The overlay slot holds at most one file: a REAP splice already
    // installed there would be silently discarded by the head attach.
    // Conservatively refuse the combination instead of stacking overlays.
    if hfq.has_overlay() {
        return Err(format!(
            "--head '{path}' cannot combine with an active REAP overlay \
             (single overlay slot): disable one of them"
        ));
    }
    let ov = hipfire_runtime::hfq::HfqFile::open_at_offset(std::path::Path::new(path), 0)
        .map_err(|e| format!("head overlay '{path}': open failed: {e}"))?;
    hfq.attach_opened_head(ov, std::path::Path::new(path))?;
    Ok(())
}

/// Resolve the single carrier that claims a source, refusing no-carrier and
/// ambiguous-carrier sources exactly as the load entries do.
fn resolve_carrier(src: &ModelSource) -> Result<&'static dyn Carrier, String> {
    let mut matches = crate::REGISTRY.iter().copied().filter(|c| c.probe(src));
    let carrier = matches
        .next()
        .ok_or_else(|| format!("no carrier for {}", src.describe()))?;
    if let Some(other) = matches.next() {
        return Err(format!(
            "ambiguous carrier dispatch for {}: '{}' and '{}' both claim it",
            src.describe(),
            carrier.name(),
            other.name()
        ));
    }
    Ok(carrier)
}

#[cfg(test)]
thread_local! {
    /// Per-thread stand-in for the process-wide `topology.ep` snapshot, which
    /// cannot be varied between unit tests.
    static TEST_EP_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The requested `topology.ep`: the one generic resolver, with the kill switch
/// the carrier declared (if any). Resolved once per admission, before any
/// other topology verdict, so a malformed value refuses before teardown.
fn requested_ep(kill_switch_env: Option<&str>) -> Result<usize, String> {
    #[cfg(test)]
    if let Some(ep) = TEST_EP_OVERRIDE.with(std::cell::Cell::get) {
        return Ok(ep);
    }
    hipfire_config::topology::ep_with_kill_switch(kill_switch_env)
}

/// Pure DFlash lm-head refusal: `Some(message)` when a draft is attached but the
/// target's lm_head/embed quant type is not admitted for DFlash's batched
/// lm-head verify on `gpu_arch`. MQ V2 (qt 44/47/48/49/50) and MQ3 (qt 17)
/// lm_heads reach `gemm_mq*g256v2_batched_lmhead` / the MQ3 batched lm-head in
/// the DFlash verify; DFlash admits them only on the gfx11/gfx12 WMMA set, where
/// that path is validated. gfx1030 (RDNA2, no WMMA) is outside it (#771): the
/// generic non-WMMA x-batch scalar fallback exists in rdna-compute but has not
/// been validated for DFlash verify, so the load refuses here instead of
/// failing at the first `spec_step` after the prior model was torn down.
fn dflash_lm_head_refusal(lm_qt: Option<u8>, gpu_arch: &str) -> Option<String> {
    if crate::dflash_lm_head_quant_supported(lm_qt, gpu_arch) {
        return None;
    }
    let qt_desc = match lm_qt {
        Some(44) => "quant_type=44, MQ4G256V2".to_string(),
        Some(47) => "quant_type=47, MQ6G256V2".to_string(),
        Some(48) => "quant_type=48, MQ5G256V2".to_string(),
        Some(49) => "quant_type=49, MQ3G256V2".to_string(),
        Some(50) => "quant_type=50, MQ2G256V2".to_string(),
        Some(17) => "quant_type=17, MQ3G256".to_string(),
        Some(qt) => format!("quant_type={qt}"),
        None => "no lm_head/embed_tokens tensor found".to_string(),
    };
    Some(format!(
        "DFlash draft requested but batched lm_head admission for this model's output layer \
         ({qt_desc}) is unsupported on {gpu_arch}: DFlash's batched lm_head verify is validated \
         only on gfx11/gfx12 WMMA GPUs for this weight format. Run autoregressive decoding \
         instead: turn DFlash off (speculation.dflash = off, e.g. `hipfire config <model> set \
         dflash_mode off` or `--spec off`; unset developer.dflash_draft / \
         HIPFIRE_DFLASH_DRAFT), or load a build of the model whose output layer is \
         Q8/HFQ4/MQ4G256 (qt 3/6/13). Autoregressive decode of this model is unaffected"
    ))
}

/// Read-only DFlash lm-head quant refusal: a draft is attached but the target's
/// lm_head/embed quant type is not admitted for the batched GEMM verify paths.
/// Mirrors the gemma4-entry pre-allocation check (lib.rs) so the refusal fires
/// at admission instead of after prior-model teardown.
fn df_lash_lm_head_admission(
    hfq: &hipfire_runtime::hfq::HfqFile,
    draft_path: Option<&str>,
    gpu_arch: &str,
) -> Result<(), String> {
    if draft_path.is_none() {
        return Ok(());
    }
    let lm_qt = hfq
        .tensor_data("lm_head.weight")
        .or_else(|| hfq.tensor_data("model.language_model.lm_head.weight"))
        .or_else(|| hfq.tensor_data("model.language_model.embed_tokens.weight"))
        .or_else(|| hfq.tensor_data("model.embed_tokens.weight"))
        .map(|(info, _)| info.quant_type);
    match dflash_lm_head_refusal(lm_qt, gpu_arch) {
        Some(message) => Err(message),
        None => Ok(()),
    }
}

/// FLUX/Klein image-gen arch refusal: the trunk GEMM (`gemm_wmma_lds256`)
/// and `attention_flux_vtk/v2_wmma` use the gfx11
/// `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` intrinsic, which hipcc
/// rejects on gfx12 ("needs target feature wmma-256b-insts,wavefrontsize32").
/// Admits exactly the `has_wmma_w32` set (`arch_caps.rs:143-145`: `is_rdna3`,
/// NOT the `has_wmma_w32_gfx12` gfx12 variant) — pure on the `gpu_arch`
/// string because admission is read-only and never inits a GPU. `None` for
/// non-diffusion archs and for gfx11; `Some(reason)` otherwise, so the load
/// refuses before any allocation with the prior model still loaded.
fn flux_arch_refusal(arch_id: u32, gpu_arch: &str) -> Option<String> {
    if !matches!(arch_id, 40 | 45) {
        return None;
    }
    let gfx11_wmma_w32 = matches!(
        gpu_arch,
        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152"
    );
    (!gfx11_wmma_w32).then(|| {
        format!(
            "image generation (arch 40/45) needs an RDNA3/3.5 GPU (gfx11 wave32 WMMA); \
             detected {gpu_arch}. See docs/IMAGEGEN.md §1."
        )
    })
}

/// Pipeline/tensor-parallel geometry admission (#666 G2). `Gpus::init_uniform`
/// refuses `n_layers < n_devices` deep inside GPU init (`multi_gpu.rs`) —
/// after the daemon has already torn down the resident model for the pp path
/// — and `init_tp`/`init_ep` refuse a zero degree or an unsatisfiable device
/// count the same way. These gates mirror those deep invariants here, before
/// any teardown, so an impossible `pp`/`tp` leaves the prior model serving.
/// The `init_*` checks stay as last-resort invariants; this is an additional
/// earlier gate, not a replacement.
///
/// Reachability: `admit_source` holds the already-open source but no per-arch
/// config parser (the `config_from_hfq` readers live in the feature-gated
/// arch crates, which this unconditional module cannot import). `n_layers` is
/// therefore probed out of the HF `{config}` envelope (`num_hidden_layers`,
/// the HF-convention key every pp-capable source carries, descending into
/// `text_config` exactly as qwen35 `from_config_value` does) rather than
/// parsed per-arch. A source with no layer key fails this gate open (`None`)
/// — the visible-device gate below still guards it, and every carrier that
/// does not declare `pp` is already refused by the front door before this runs.
fn n_layers_from_metadata_json(metadata_json: &str) -> Option<usize> {
    let meta: serde_json::Value = serde_json::from_str(metadata_json).ok()?;
    let config = meta.get("config").unwrap_or(&meta);
    // Composite checkpoints nest the trunk config under `text_config`
    // (mirrors qwen35 `from_config_value`, which descends there first).
    // Probe the nested node, then the outer node, then the flat blob.
    let text_config = config.get("text_config");
    for node in [text_config.unwrap_or(config), config, &meta] {
        for key in ["num_hidden_layers", "n_layers", "num_layers"] {
            if let Some(n) = node.get(key).and_then(|v| v.as_u64()) {
                if n > 0 {
                    return Some(n as usize);
                }
            }
        }
    }
    None
}

/// Layer count declared by an already-open source, via the metadata envelope
/// probe above. Read-only: parses the in-memory JSON the open already
/// returned; touches no GPU state.
pub(crate) fn source_n_layers(source: &ModelSource) -> Option<usize> {
    match source {
        ModelSource::Hfq(hfq) => n_layers_from_metadata_json(&hfq.metadata_json),
        ModelSource::Dir(dir) => n_layers_from_metadata_json(
            hipfire_runtime::model_source::ModelSource::metadata_json(dir),
        ),
    }
}
/// Qwen's trained window comes from the checkpoint's
/// `config.text_config.max_position_embeddings` (or flat `config`), not from
/// a registry tag or the serving default. The same metadata envelope feeds
/// `qwen35::config_from_metadata_json`.
fn trained_context(source: &ModelSource) -> Option<usize> {
    let raw = match source {
        ModelSource::Hfq(hfq) => &hfq.metadata_json,
        ModelSource::Dir(dir) => hipfire_runtime::model_source::ModelSource::metadata_json(dir),
    };
    let meta: serde_json::Value = serde_json::from_str(raw).ok()?;
    let config = meta.get("config").unwrap_or(&meta);
    config
        .get("text_config")
        .unwrap_or(config)
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0)
}

/// Minimum automatic single-card Qwen VMM context. Replacements check it
/// after teardown, when the resident allocations no longer reduce free VRAM.
pub const QWEN35_MIN_AUTO_CONTEXT: usize = 512;

/// VMM page rounding reserved across the K/V owners in the projection.
const QWEN35_VMM_PAGE_ROUNDING_BYTES: usize = 128 << 20;

/// Largest context `t` in `[0, cap]` whose mapped-KV growth plus the
/// per-request prefill `transient` fits in `free` bytes. Measured after the
/// whole Qwen load (weights, KV owners' initial prefix, DeltaNet, scratch,
/// drafts) so every load-time owner is already charged in `free`. `growth(t)`
/// is the physical bytes still to map to hold `t` tokens; it is monotone in
/// `t`, which makes the answer a binary search. Returns 0 when not even the
/// empty context fits; a `growth` error propagates unchanged.
pub fn qwen35_measured_fit(
    free: usize,
    transient: usize,
    cap: usize,
    mut growth: impl FnMut(usize) -> Result<usize, String>,
) -> Result<usize, String> {
    let mut fits =
        |t: usize| -> Result<bool, String> { Ok(growth(t)?.saturating_add(transient) <= free) };
    if !fits(0)? {
        return Ok(0);
    }
    // Invariant: `lo` fits; `hi` is the largest candidate.
    let (mut lo, mut hi) = (0usize, cap);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid)? {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok(lo)
}

#[cfg(test)]
mod qwen35_measured_fit_tests {
    use super::qwen35_measured_fit;

    /// Linear growth with 100 B/token, mapped in whole 1000 B chunks above a
    /// 500 B already-mapped prefix (monotone step function).
    fn stepped(t: usize) -> Result<usize, String> {
        let need = t * 100;
        Ok(if need <= 500 {
            0
        } else {
            (need - 500).div_ceil(1000) * 1000
        })
    }

    #[test]
    fn qwen35_measured_fit_exact_boundary() {
        // free - transient = 3000 -> growth <= 3000 -> need <= 3500 -> t = 35.
        assert_eq!(qwen35_measured_fit(3200, 200, 10_000, stepped), Ok(35));
        // One byte short of the boundary drops a whole chunk (t = 25).
        assert_eq!(qwen35_measured_fit(3199, 200, 10_000, stepped), Ok(25));
        // Linear growth: exact byte boundary, no rounding.
        assert_eq!(
            qwen35_measured_fit(1000, 0, 10_000, |t| Ok(t * 10)),
            Ok(100)
        );
        assert_eq!(qwen35_measured_fit(999, 0, 10_000, |t| Ok(t * 10)), Ok(99));
    }

    #[test]
    fn qwen35_measured_fit_is_bounded_by_cap() {
        assert_eq!(
            qwen35_measured_fit(usize::MAX, 0, 777, |t| Ok(t * 10)),
            Ok(777)
        );
        assert_eq!(qwen35_measured_fit(1 << 40, 0, 0, |t| Ok(t)), Ok(0));
    }

    #[test]
    fn qwen35_measured_fit_nothing_fits_is_zero() {
        // Transient alone exceeds free.
        assert_eq!(qwen35_measured_fit(100, 101, 4096, |_| Ok(0)), Ok(0));
        // Growth of even the empty context exceeds free.
        assert_eq!(qwen35_measured_fit(100, 0, 4096, |_| Ok(101)), Ok(0));
        assert_eq!(qwen35_measured_fit(0, 0, 4096, |t| Ok(t + 1)), Ok(0));
    }

    #[test]
    fn qwen35_measured_fit_propagates_growth_error() {
        let err = qwen35_measured_fit(1 << 30, 0, 4096, |_| Err("boom".to_string()));
        assert_eq!(err, Err("boom".to_string()));
        // An error raised only deep in the search still surfaces.
        let err = qwen35_measured_fit(1 << 30, 0, 4096, |t| {
            if t > 1000 {
                Err("late".to_string())
            } else {
                Ok(0)
            }
        });
        assert_eq!(err, Err("late".to_string()));
    }
}

/// The measured-term projection of the 27B (`vram-ledger/LEDGER.md` is the
/// oracle), on a synthesized header: the 27B's real text config and a few
/// tensors whose rounded device bytes are known by hand.
#[cfg(test)]
mod qwen35_projection_tests {
    use super::*;
    use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};

    const MIB: usize = 1 << 20;

    fn qwen38_27b_metadata() -> String {
        let layers: Vec<&str> = (0..64)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        serde_json::json!({"config": {"text_config": {
            "hidden_size": 5120, "num_hidden_layers": 64, "num_attention_heads": 24,
            "num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 17408,
            "vocab_size": 248320, "rms_norm_eps": 1e-6,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_value_head_dim": 128, "layer_types": layers,
            "max_position_embeddings": 262144,
        }}})
        .to_string()
    }

    /// A header with the 27B's config and three tensors: a 3 MiB embedding
    /// (one 4 MiB allocation), a 47,349,760 B MLP projection (46 MiB) and a
    /// 100 B norm (one 4 KiB slab page).
    fn synthetic_27b(name: &str) -> (std::path::PathBuf, usize) {
        synthetic_27b_with(name, &qwen38_27b_metadata())
    }

    fn synthetic_27b_with(name: &str, metadata: &str) -> (std::path::PathBuf, usize) {
        let tensor = |name: &str, quant_type: u8, bytes: usize| HfqMemTensor {
            name: name.to_owned(),
            quant_type,
            shape: vec![4, 4],
            group_size: 0,
            data: vec![0u8; bytes],
        };
        let path = std::env::temp_dir().join(format!(
            "hipfire-projection-{}-{name}.hfq",
            std::process::id()
        ));
        write_hfqm_package_mem(
            &path,
            5,
            metadata,
            &[
                tensor("model.language_model.embed_tokens.weight", 3, 3 * MIB),
                tensor(
                    "model.language_model.layers.0.mlp.up_proj.weight",
                    44,
                    47_349_760,
                ),
                tensor("model.language_model.norm.weight", 2, 100),
            ],
        )
        .unwrap();
        // Under the qwen35 `64m` slab default: the 3 MiB embedding packs at its
        // own size, the layer's 45.2 MiB projection rides the layer slab (one
        // 2 MiB rounding: 46 MiB), the norm takes one 4 KiB page.
        (path, 49 * MIB + 4096)
    }

    fn hints(free: usize) -> KvBackendHints<'static> {
        KvBackendHints {
            kv_mode: Some("q8"),
            kv_k: None,
            kv_v: None,
            qwen_default_q8: true,
            kv_adaptive: None,
            deepseek4_heterogeneous: false,
            vmm_runtime_refusal: None,
            free_vram_bytes: Some(free),
            unified_memory: false,
            rank_archs: None,
        }
    }

    #[test]
    fn automatic_vmm_defers_tight_fit_only_for_replacements() {
        let (path, _) = synthetic_27b("swap");
        let admit_at = |path: &std::path::Path, replacing_resident, max_seq, free| {
            admit_source_with_options(
                path.to_str().unwrap(),
                1,
                1,
                KvBackendRequest::Explicit(KvBackend::Vmm),
                None,
                "gfx1100",
                None,
                "auto",
                None,
                max_seq,
                KvBackendHints {
                    free_vram_bytes: free,
                    ..hints(0)
                },
                SourceAdmissionOptions {
                    replacing_resident,
                    ..Default::default()
                },
            )
        };
        let admit =
            |replacing_resident, max_seq, free| admit_at(&path, replacing_resident, max_seq, free);
        let tight = Some(2 << 30);
        assert!(matches!(admit(false, 0, tight), Err(e) if e.contains("Qwen VMM load refused")));
        // A swap still refuses a source that the projection cannot size.
        assert!(
            matches!(admit(true, 0, None), Err(e) if e.contains("cannot query free VRAM")),
            "swap skipped the projection's source checks"
        );
        // ... and a checkpoint that it cannot size.
        let mut meta: serde_json::Value = serde_json::from_str(&qwen38_27b_metadata()).unwrap();
        meta["config"]["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("max_position_embeddings");
        let (bare, _) = synthetic_27b_with("swap-bare", &meta.to_string());
        let refused = admit_at(&bare, true, 0, tight);
        let _ = std::fs::remove_file(bare);
        assert!(
            matches!(refused, Err(e) if e.contains("max_position_embeddings")),
            "swap skipped the projection's source checks"
        );
        // An explicit max_seq never takes the automatic minimum, cold or swap,
        // and still runs the projection's source checks.
        for replacing_resident in [false, true] {
            let user = admit(replacing_resident, 4096, tight).unwrap();
            assert_eq!(user.max_seq, 4096);
            let seq = user.sequence.unwrap();
            assert_eq!(seq.bound, "user");
            assert!(
                seq.projection.is_some(),
                "explicit max_seq skipped the projection"
            );
        }
        let swap = admit(true, 0, tight).unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(swap.kv_backend, KvBackend::Vmm);
        let seq = swap.sequence.unwrap();
        assert_eq!(seq.projection.unwrap().card_cap, 0);
        assert_eq!(seq.bound, "pending");
        assert_eq!(swap.max_seq, 262_144);
    }

    #[test]
    fn the_27b_projection_charges_measured_terms_not_a_padded_file() {
        let (path, device_weights) = synthetic_27b("terms");
        let source = ModelSource::from_path(path.to_str().unwrap()).unwrap();
        // The 7900 XTX before any load: 23.98 GiB.
        let free = 25_753_026_560usize;
        let p = qwen35_card_projection(&source, "gfx1100", hints(free)).unwrap();
        let _ = std::fs::remove_file(&path);
        // Weights are the tensors' rounded device bytes, not file + 12.5% + 512 MiB.
        assert_eq!(p.weights, device_weights);
        // Ledger: 391 MiB raw state + carry (one packed allocation), +5 MiB workspace.
        assert_eq!(p.state, 411_582_464);
        assert_eq!(p.runtime, 256 * MIB);
        // Ledger: 34,816 B of q8 KV and 3,096 B of flash partials per token.
        assert_eq!(p.bytes_per_token, 34_816);
        assert_eq!(p.partials_per_token, 3_096);
        assert_eq!(p.bytes_per_context_token(), 37_912);
        // The 27B's minimum prefill scratch on gfx1100 (the daemon's
        // `min_prefill=1456445696`).
        assert_eq!(p.scratch, 1_456_445_696);
        assert_eq!(p.page_rounding, QWEN35_VMM_PAGE_ROUNDING_BYTES);
        assert_eq!(
            p.fixed_bytes(),
            p.weights + p.state + p.runtime + p.scratch + p.page_rounding
        );
        assert_eq!(p.card_cap, (free - p.fixed_bytes()) / 37_912);
        assert_eq!(p.model_ctx, 262_144);
    }

    #[test]
    fn an_untied_embedding_is_charged_to_host_on_a_discrete_gpu_only() {
        let tensor = |name: &str, bytes: usize| HfqMemTensor {
            name: name.to_owned(),
            quant_type: 3,
            shape: vec![4, 4],
            group_size: 0,
            data: vec![0u8; bytes],
        };
        let path = std::env::temp_dir().join(format!(
            "hipfire-projection-{}-embed-host.hfq",
            std::process::id()
        ));
        write_hfqm_package_mem(
            &path,
            5,
            &qwen38_27b_metadata(),
            &[
                tensor("model.language_model.embed_tokens.weight", 3 * MIB),
                tensor("lm_head.weight", 3 * MIB),
            ],
        )
        .unwrap();
        let source = ModelSource::from_path(path.to_str().unwrap()).unwrap();
        let free = 25_753_026_560usize;
        let discrete = qwen35_card_projection(&source, "gfx1100", hints(free)).unwrap();
        let unified = qwen35_card_projection(
            &source,
            "gfx1100",
            KvBackendHints {
                unified_memory: true,
                ..hints(free)
            },
        )
        .unwrap();
        let _ = std::fs::remove_file(&path);
        // `memory.embed_host` defaults on: the discrete card holds only the
        // lm_head (3 MiB at its 4 KiB-aligned slab size), the embedding is
        // pinned host RAM and not charged against free VRAM.
        assert!(hipfire_runtime::config::get().embed_host);
        assert_eq!(discrete.weights, 3 * MIB);
        assert_eq!(discrete.host_pinned, 3 * MIB);
        // Unified memory keeps the table on the device.
        assert_eq!(unified.weights, 6 * MIB);
        assert_eq!(unified.host_pinned, 0);
        assert!(discrete.card_cap > unified.card_cap);
    }

    #[test]
    fn a_real_27b_file_projects_its_measured_weights() {
        // 1,347 tensors of the 14.99 GB `qwen3.8:27b-mq4-xts` file come to
        // 14,567 MiB (payloads 14,279 MiB + 288 MiB of ROCr rounding) against
        // the ledger's 14,337 + 283 MiB measured, where the old
        // `file + file/8 + 512 MiB` was 16.2 GiB. The terms apart from the
        // weights are the synthetic test's; here only the card cap moves.
        let (path, device_weights) = synthetic_27b("file");
        let source = ModelSource::from_path(path.to_str().unwrap()).unwrap();
        let small = qwen35_card_projection(&source, "gfx1100", hints(25_753_026_560)).unwrap();
        let _ = std::fs::remove_file(&path);
        let measured_weights = 14_567 * MIB;
        let old_estimate = 14_987_185_152usize + 14_987_185_152 / 8 + 512 * MIB;
        // The old padded estimate over-counted the rounded device weights by ~2 GiB.
        assert!(old_estimate > measured_weights + 2_000 * MIB);
        // Swapping the measured weights in, the cap is (free - fixed) / stride:
        // (25.75 GB - 17.70 GB) / 37,912 B = 212K tokens on the XTX, before
        // the speculation owners (the DFlash side and checkpoint rings) are
        // netted off. The old projection said 194K at 16.2 GiB of weights and
        // none of the state, partials or runtime.
        let fixed = small.fixed_bytes() - device_weights + measured_weights;
        let cap = (25_753_026_560usize - fixed) / small.bytes_per_context_token();
        assert!((205_000..=220_000).contains(&cap), "{cap}");
    }

    #[test]
    fn a_paired_draft_and_checkpoint_rings_cut_the_context_the_xtx_holds() {
        let (path, _) = synthetic_27b("owners");
        let source = ModelSource::from_path(path.to_str().unwrap()).unwrap();
        let rings = qwen35_checkpoint_rings_charge(&source, true).unwrap();
        let one = qwen35_checkpoint_rings_charge(&source, false).unwrap();
        let _ = std::fs::remove_file(&path);
        // A snapshot is one packed allocation of the 386 MiB of state it
        // mirrors (530 MiB as separate allocations); a paired speculator adds
        // its own ring.
        assert_eq!(one, 404_750_336);
        assert_eq!(rings, 2 * 404_750_336);
        use hipfire_arch_qwen35::footprint::checkpoint_ring_bytes;
        assert_eq!(checkpoint_ring_bytes(100, false), 100);
        assert_eq!(checkpoint_ring_bytes(100, true), 200);
    }

    #[test]
    fn only_a_qwen35_manifest_has_a_footprint() {
        let path = std::env::temp_dir().join(format!(
            "hipfire-projection-{}-arch.hfq",
            std::process::id()
        ));
        write_hfqm_package_mem(
            &path,
            16,
            &qwen38_27b_metadata(),
            &[HfqMemTensor {
                name: "t".into(),
                quant_type: 2,
                shape: vec![1],
                group_size: 0,
                data: vec![0u8; 4],
            }],
        )
        .unwrap();
        let source = ModelSource::from_path(path.to_str().unwrap()).unwrap();
        let error = qwen35_checkpoint_rings_charge(&source, false).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(error.contains("not a Qwen3.5-family"), "{error}");
    }
}

/// The HIP runtime's own device footprint ([`qwen35_card_projection`] charges
/// it on a cold device; an emulated profile commits it at install).
pub use hip_bridge::HIP_RUNTIME_RESERVE_BYTES;

/// The paired DFlash draft and its owners on a Qwen3.5 load, itemised
/// (`hipfire_arch_qwen35::footprint::dflash_side`): the same function the
/// load's post-weight context cap charges, for `hipfire fit`.
pub use hipfire_arch_qwen35::footprint::DflashSide;

/// The Qwen3.5-family (arch 5|6) HFQ behind `source` with its config, for the
/// pure footprint terms below. `Err` names why `source` is not one.
fn qwen35_trunk(
    source: &ModelSource,
) -> Result<
    (
        &hipfire_runtime::hfq::HfqFile,
        hipfire_arch_qwen35::qwen35::Qwen35Config,
    ),
    String,
> {
    let ModelSource::Hfq(hfq) = source else {
        return Err("the Qwen3.5 footprint requires an HFQ weight manifest".into());
    };
    if !matches!(hfq.arch_id, 5 | 6) {
        return Err(format!(
            "arch_id {} is not a Qwen3.5-family manifest",
            hfq.arch_id
        ));
    }
    let config = hipfire_arch_qwen35::qwen35::config_from_metadata_json(&hfq.metadata_json)?;
    Ok((hfq, config))
}

/// [`DflashSide`] of the draft file at `draft` paired to the Qwen3.5 trunk
/// `source`. `draft` is the installed draft or a header replica of it (only
/// its header is read). `dflash_block` is the resolved
/// `speculation.dflash_block`; `max_seq` the requested context (0: the
/// automatic one, sized to the trained window), which only a draft with a
/// full-attention layer depends on.
pub fn qwen35_dflash_side(
    source: &ModelSource,
    draft: &std::path::Path,
    dflash_block: usize,
    max_seq: usize,
) -> Result<DflashSide, String> {
    let (_, config) = qwen35_trunk(source)?;
    let context_rows = match max_seq {
        0 => trained_context(source).unwrap_or(0),
        requested => requested,
    };
    hipfire_arch_qwen35::footprint::dflash_side_for_file(&config, draft, dflash_block, context_rows)
}

/// [`hipfire_arch_qwen35::footprint::checkpoint_ring_bytes`] for the Qwen3.5 trunk `source`, from its
/// config alone (the default Q8 + error-feedback state):
/// `hipfire_arch_qwen35::footprint::dn_snapshot_device_charge`, which prices a
/// snapshot as the one packed allocation the load makes (386 MiB on the 27B;
/// 530 MiB before the state was packed). `hipfire fit` charges it before the load.
pub fn qwen35_checkpoint_rings_charge(
    source: &ModelSource,
    speculator_ring: bool,
) -> Result<u64, String> {
    let (_, config) = qwen35_trunk(source)?;
    let snapshot = usize::try_from(hipfire_arch_qwen35::footprint::dn_snapshot_device_charge(
        &config,
    ))
    .map_err(|_| "DeltaNet snapshot sizing overflow".to_string())?;
    Ok(hipfire_arch_qwen35::footprint::checkpoint_ring_bytes(snapshot, speculator_ring) as u64)
}

/// The MTP head that loads beside the Qwen3.5 trunk at `trunk`, as
/// `(file, base_offset)`, in the loader's order: the bundled `.mq4-mtp`
/// trailer first, then `sidecar` (the CLI-resolved `params["mtp"]`), else
/// `<trunk>.mtp` (`with_extension`), when that file exists.
pub fn qwen35_mtp_head_location(
    trunk: &std::path::Path,
    sidecar: Option<&std::path::Path>,
) -> Option<(std::path::PathBuf, u64)> {
    if let Ok(Some(offset)) = hipfire_arch_qwen35::mtp_head::detect_bundled_mtp_offset(trunk) {
        return Some((trunk.to_path_buf(), offset));
    }
    let sidecar = sidecar.map_or_else(|| trunk.with_extension("mtp"), std::path::Path::to_path_buf);
    sidecar.is_file().then_some((sidecar, 0))
}

/// [`hipfire_arch_qwen35::footprint::MtpSide`]: what the native-MTP head adds
/// to a load of the Qwen3.5 trunk `source` on a `gpu_arch` device, sized for
/// `context_rows` of head KV (the provisional window, as the load sizes it).
/// `hipfire fit` charges it before the load, from the same functions the
/// loader's lazy charge and the head upload use.
pub fn qwen35_mtp_side(
    source: &ModelSource,
    head: &std::path::Path,
    base_offset: u64,
    spec: &SpecLoadCfg,
    context_rows: usize,
    gpu_arch: &str,
) -> Result<hipfire_arch_qwen35::footprint::MtpSide, String> {
    let (hfq, config) = qwen35_trunk(source)?;
    // A load that slices a 65,536-row draft lm_head out of the trunk's own
    // (`hipfire_arch_qwen35::draft_vocab`, on by default on exact gfx1100).
    let draft_vocab_bytes = if hipfire_arch_qwen35::draft_vocab::enabled_for_arch(gpu_arch) {
        let meta = hipfire_runtime::loader_api::header_tensor_meta(hfq);
        [
            "lm_head.weight",
            "model.language_model.lm_head.weight",
            "model.lm_head.weight",
        ]
        .iter()
        .find_map(|name| meta.iter().find(|t| t.name == *name))
        .and_then(|t| t.dtype.row_bytes(config.dim))
        .map_or(0, |row| {
            hip_bridge::device_alloc_charge(65_536 * row) as u64
        })
    } else {
        0
    };
    hipfire_arch_qwen35::footprint::mtp_side_for_file(
        &config,
        head,
        base_offset,
        hipfire_arch_qwen35::mtp_speculator::mtp_requested_k(spec),
        context_rows,
        gpu_arch,
        draft_vocab_bytes,
    )
}

/// Only Qwen's single-card cache has the matching VMM KV-row accounting.
/// The terms are measured, not padded (`vram-ledger/LEDGER.md` §1, the
/// default `qwen3.8:27b` on a 7900 XTX):
///
/// - weights: the file's tensors at their device size
///   ([`hipfire_arch_qwen35::footprint::weights_device_bytes`], 14.2 GiB for
///   the 14.99 GB 27B; the old `file + file/8 + 512 MiB` over-counted by
///   2.25 GiB);
/// - the DeltaNet recurrent state and stream carry the load allocates
///   (393 MiB on the 27B, one packed allocation), derived from the config;
/// - the HIP runtime ([`hip_bridge::HIP_RUNTIME_RESERVE_BYTES`], 256 MiB);
/// - the minimum 512-row PBS plus the widened guard's existing 1 GiB
///   headroom, and 128 MiB for VMM page rounding across K/V owners;
/// - per token of context, its KV rows plus the flash-attention partials the
///   load sizes from the provisional context (3,096 B/token on the 27B).
///
/// The caller nets out what only it knows is paired: the DFlash side
/// ([`qwen35_dflash_side`]) and the checkpoint rings
/// ([`qwen35_checkpoint_rings_charge`]). `free` is the device free memory
/// before the load, cold: a caller whose figure already excludes the HIP
/// runtime (an emulated device, which commits it at install) adds it back.
/// Per-request prefill selects wider scratch from then-current mapped-KV free VRAM.
///
/// The one projection admission refuses on ([`resolve_sequence`]); `hipfire
/// fit` reads the same value. It is a pre-teardown fit check, never the
/// effective bound: the Qwen carrier remeasures free VRAM after the weights
/// upload, immediately before KV reservation.
pub fn qwen35_card_projection(
    source: &ModelSource,
    gpu_arch: &str,
    hints: KvBackendHints<'_>,
) -> Result<Qwen35CardProjection, String> {
    use hipfire_runtime::kv_mode;
    let ModelSource::Hfq(hfq) = source else {
        return Err("automatic Qwen VMM context sizing requires an HFQ weight manifest".into());
    };
    let config = hipfire_arch_qwen35::qwen35::config_from_metadata_json(&hfq.metadata_json)?;
    let model_ctx = trained_context(source)
        .ok_or("Qwen checkpoint has no config.text_config.max_position_embeddings")?;
    let raw_mode = hints
        .kv_mode
        .unwrap_or(hipfire_runtime::config::get().kv_mode.as_str());
    let adaptive = hints.kv_adaptive.is_some_and(|v| !matches!(v, "" | "off"));
    let auto_native = kv_mode::qwen35_native_auto_eligible(
        gpu_arch,
        config.n_heads,
        config.n_kv_heads,
        config.head_dim,
        1,
        adaptive,
    );
    let policy =
        kv_mode::qwen35_policy_for_native(&kv_mode::QWEN35_HFQ_POLICY, raw_mode, auto_native);
    let pair = kv_mode::resolve_kv_pair(
        raw_mode,
        hints.kv_k,
        hints.kv_v,
        &policy,
        gpu_arch,
        hints.qwen_default_q8,
    )
    .map_err(|e| format!("Qwen KV sequence: {e}"))?;
    let bytes_per_token =
        hipfire_arch_qwen35::qwen35::prefill::vmm_kv_token_bytes(&config, pair, adaptive)
            .ok_or("Qwen KV token stride overflow or no full-attention layers")?;
    let free = hints
        .free_vram_bytes
        .ok_or("cannot query free VRAM for automatic VMM context")?;
    let weights = usize::try_from(hipfire_arch_qwen35::footprint::weights_device_bytes(
        hfq,
        hints.unified_memory,
    ))
    .map_err(|_| "Qwen weight size exceeds usize")?;
    let host_pinned = usize::try_from(hipfire_arch_qwen35::footprint::token_embd_host_bytes(
        hfq,
        hints.unified_memory,
    ))
    .map_err(|_| "Qwen embedding size exceeds usize")?;
    let state = usize::try_from(hipfire_arch_qwen35::footprint::dn_state_device_charge(
        &config,
    ))
    .map_err(|_| "Qwen DeltaNet state size exceeds usize")?;
    let runtime = hip_bridge::HIP_RUNTIME_RESERVE_BYTES;
    let partials_per_token =
        hipfire_arch_qwen35::footprint::flash_partials_bytes_per_token(&config);
    let scratch =
        hipfire_arch_qwen35::qwen35::prefill::minimum_prefill_reservation_bytes(&config, gpu_arch)
            .ok_or("Qwen minimum prefill scratch sizing overflow")?;
    let card_cap = free
        .saturating_sub(weights)
        .saturating_sub(state)
        .saturating_sub(runtime)
        .saturating_sub(scratch)
        .saturating_sub(QWEN35_VMM_PAGE_ROUNDING_BYTES)
        / bytes_per_token.saturating_add(partials_per_token);
    Ok(Qwen35CardProjection {
        free,
        weights,
        host_pinned,
        state,
        runtime,
        scratch,
        page_rounding: QWEN35_VMM_PAGE_ROUNDING_BYTES,
        bytes_per_token,
        partials_per_token,
        card_cap,
        model_ctx,
        kv_mode: kv_mode::qwen_k_display_name(pair.k()),
    })
}

/// Automatic context for one legacy-backend Qwen3.5 dense load: the trained
/// window with a `pending` bound and no pre-teardown projection. Measuring
/// against pre-teardown free VRAM misfires on serve model swaps (the
/// resident model is still counted), so admission never refuses here — the
/// Qwen35 carrier clamps to its post-weight card cap at the same site as
/// the VMM bound, charging the per-request owners a legacy cache cannot give
/// back, and refuses below the 512 floor there. Returns `None` outside the
/// admitted set (fixed 4096 survives there).
///
/// Backend-gated, not OS-gated: any load that resolves `KvBackend::Legacy`
/// measures — explicit `--kv-backend legacy` on any OS, or automatic with a
/// VMM refusal (including Windows, where VMM mapping/graph semantics are
/// uncertified and automatic therefore lands here). Start: Qwen3.5 dense;
/// MoE keeps its existing behavior, and Qwen4 keeps its own legacy refusal
/// (both gated out by the caller).
fn qwen35_legacy_sequence(source: &ModelSource) -> Option<SequenceResolution> {
    let ModelSource::Hfq(hfq) = source else {
        return None;
    };
    let config = hipfire_arch_qwen35::qwen35::config_from_metadata_json(&hfq.metadata_json).ok()?;
    if config.num_experts != 0 {
        return None;
    }
    let model_ctx = trained_context(source)?;
    Some(SequenceResolution {
        max_seq: model_ctx,
        bound: "pending",
        model_ctx,
        card_cap: 0,
        kv_mode: "legacy",
        projection: None,
    })
}

fn resolve_sequence(
    source: &ModelSource,
    requested: usize,
    gpu_arch: &str,
    hints: KvBackendHints<'_>,
    replacing_resident: bool,
) -> Result<SequenceResolution, String> {
    let projection = qwen35_card_projection(source, gpu_arch, hints)?;
    // Keep projection validation on swaps, but only the post-load measurement
    // sees the memory that the old model or slot releases.
    if requested == 0 && !replacing_resident && projection.card_cap < QWEN35_MIN_AUTO_CONTEXT {
        return Err("Qwen VMM load refused: the model weights, the minimum prefill scratch and the KV cache do not fit in free VRAM. Free GPU memory, set a smaller memory.max_seq, or use a smaller quantization of this model".into());
    }
    let (max_seq, bound) = if requested != 0 {
        (requested, "user")
    } else {
        (projection.model_ctx, "pending")
    };
    Ok(SequenceResolution {
        max_seq,
        bound,
        model_ctx: projection.model_ctx,
        card_cap: 0,
        kv_mode: projection.kv_mode,
        projection: Some(projection),
    })
}

/// Count a comma-separated device list (`hardware.devices`, visibility envs).
fn count_device_list(value: &str) -> usize {
    value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .count()
}

/// Visible HIP device count for the pp/tp geometry gates. Read-only
/// precedence: `hardware.devices` (the same source
/// `Gpus::resolve_device_ids` consults) first, then the visibility envs the
/// daemon inherits, then a `hipGetDeviceCount` query — which initializes no
/// device, creates no context, and allocates nothing. `None` = unknown (e.g.
/// CPU-only unit tests) and the device-count gate is skipped; the `n_layers`
/// gate still guards `pp`.
fn visible_device_count() -> Option<usize> {
    if let Some(devices) = hipfire_runtime::config::get().devices.as_deref() {
        return Some(count_device_list(devices));
    }
    for var in [
        hipfire_config::devices::HIP_VISIBLE_DEVICES,
        hipfire_config::devices::ROCR_VISIBLE_DEVICES,
    ] {
        if let Ok(value) = std::env::var(var) {
            if !value.trim().is_empty() {
                return Some(count_device_list(&value));
            }
        }
    }
    hip_bridge::HipRuntime::load()
        .and_then(|hip| hip.device_count())
        .map(|n| n.max(0) as usize)
        .ok()
}

/// Pipeline-parallel geometry refusal. `pp == 0` can never satisfy
/// `init_uniform` (`n_devices must be >= 1`); `pp` above the source's layer
/// count can never satisfy its `n_layers < n_devices` invariant (each device
/// must own at least one layer); `pp` above the visible device count can
/// never bind its ranks. `pp == 1` always passes: a single device owns every
/// layer by construction.
fn pp_geometry_refusal(
    pp: usize,
    n_layers: Option<usize>,
    n_devices: Option<usize>,
) -> Option<String> {
    if pp == 0 {
        return Some(
            "load refused: topology.pp=0 is not a valid pipeline-parallel degree; use 1 for a \
             single GPU or the number of GPUs to split across"
                .to_string(),
        );
    }
    if let Some(layers) = n_layers {
        if pp > layers {
            return Some(format!(
                "load refused: pp={pp} exceeds n_layers={layers} for this source — each GPU \
                 needs at least one model layer, so lower topology.pp to at most {layers}"
            ));
        }
    }
    if let Some(devices) = n_devices {
        if pp > devices {
            return Some(format!(
                "load refused: pp={pp} exceeds visible HIP device count={devices} — pipeline \
                 parallelism needs one GPU per stage, so lower topology.pp or make more GPUs \
                 visible (hardware.devices)"
            ));
        }
    }
    None
}

/// Expert/tensor-parallel geometry refusal. Unlike `pp`, `tp` shards
/// within-layer work (`init_tp`/`init_ep` run every layer on every rank), so
/// the layer count does not bound it — only the zero degree
/// (`init_ep: ep_size must be >= 1`, `init_tp: tp_size must be >= 1`) and the
/// visible device count (one device per rank) do. `tp == 1` always passes.
fn tp_geometry_refusal(tp: usize, n_devices: Option<usize>) -> Option<String> {
    if tp == 0 {
        return Some(
            "load refused: tp=0 is not a valid parallel degree; use 1 for a single GPU or the \
             number of GPUs to split across"
                .to_string(),
        );
    }
    if let Some(devices) = n_devices {
        if tp > devices {
            return Some(format!(
                "load refused: tp={tp} exceeds visible HIP device count={devices} — parallel \
                 loads need one GPU per rank, so lower the degree or make more GPUs visible \
                 (hardware.devices)"
            ));
        }
    }
    None
}

/// Numerical-policy identity of every route that has not declared its own.
pub const LEGACY_NUMERICAL_POLICY: &str = "legacy";

/// Normalize raw parallel degrees into the one rectangular [`DeviceMesh`].
/// Size-one axes are dropped (`pp=tp=ep=1` is the empty single-device mesh).
/// Zero degrees and cardinality overflow are refused here instead of being
/// clamped to one by `DeviceMesh::rect`.
pub fn normalize_mesh_shape(pp: usize, tp: usize, ep: usize) -> Result<DeviceMesh, String> {
    if pp == 0 || tp == 0 || ep == 0 {
        return Err(format!(
            "mesh degree is zero (pp={pp}, tp={tp}, ep={ep}); every parallel degree must be >= 1"
        ));
    }
    let axes: Vec<(DimKind, usize)> = [(DimKind::Pp, pp), (DimKind::Tp, tp), (DimKind::Ep, ep)]
        .into_iter()
        .filter(|&(_, size)| size > 1)
        .collect();
    DeviceMesh::rect(&axes).map_err(|e| format!("mesh shape pp={pp}, tp={tp}, ep={ep}: {e}"))
}

/// Physical identity of the visible devices in HIP logical order, from the
/// KFD topology records the visibility resolver already produced. The HIP
/// ordinal is the position (HIP always sees `0..N-1` inside the ROCr-filtered
/// set); the PCI id is what survives remapping.
pub fn visible_ranks(devices: &[hipfire_config::devices::GpuDevice]) -> Vec<AdmittedRank> {
    devices
        .iter()
        .enumerate()
        .map(|(logical, device)| AdmittedRank {
            logical,
            device_ordinal: logical as i32,
            pci_bus_id: Some(device.bdf.to_string()),
            arch: device.arch.clone(),
        })
        .collect()
}

/// The visible devices admission binds ranks to. Uses the KFD identity when
/// it covers `needed` ranks (read-only sysfs; no HIP init, no context, no
/// allocation). Otherwise (no readable topology, e.g. CPU-only unit tests,
/// WSL2/ROCDXG) ranks carry no PCI identity and the daemon's device arch:
/// per-device architectures are verified against real devices at load.
fn visible_device_ranks(gpu_arch: &str, needed: usize) -> Vec<AdmittedRank> {
    if let Some(devices) = hipfire_config::devices::startup_devices() {
        if devices.len() >= needed {
            return visible_ranks(&devices);
        }
    }
    let count = visible_device_count().unwrap_or(needed).max(1);
    (0..count)
        .map(|logical| AdmittedRank {
            logical,
            device_ordinal: logical as i32,
            pci_bus_id: None,
            arch: gpu_arch.to_string(),
        })
        .collect()
}

/// Visible device count preferring caller-supplied `hinted_ranks` when
/// non-empty, else [`visible_device_count`].
fn effective_visible_device_count(hinted_ranks: Option<&[&str]>) -> Option<usize> {
    if let Some(archs) = hinted_ranks.filter(|archs| !archs.is_empty()) {
        return Some(archs.len());
    }
    visible_device_count()
}

/// Visible ranks preferring caller-supplied `hinted_ranks` (keeping KFD PCI
/// identities when the KFD startup device list matches the hinted archs in
/// prefix order), else [`visible_device_ranks`].
fn visible_device_ranks_with_hint(
    gpu_arch: &str,
    needed: usize,
    hinted_ranks: Option<&[&str]>,
) -> Vec<AdmittedRank> {
    if let Some(archs) = hinted_ranks.filter(|archs| !archs.is_empty()) {
        if let Some(devices) = hipfire_config::devices::startup_devices() {
            if devices.len() >= archs.len()
                && devices[..archs.len()]
                    .iter()
                    .zip(archs.iter())
                    .all(|(device, arch)| device.arch == *arch)
            {
                return visible_ranks(&devices[..archs.len()]);
            }
        }
        return archs
            .iter()
            .enumerate()
            .map(|(logical, arch)| AdmittedRank {
                logical,
                device_ordinal: logical as i32,
                pci_bus_id: None,
                arch: (*arch).to_string(),
            })
            .collect();
    }
    visible_device_ranks(gpu_arch, needed)
}

/// Architecture string of every rank participating in a load of `needed`
/// devices (`mesh_shape.n_devices()`), in logical rank order.
///
/// Precedence:
/// 1. Caller-supplied `hinted` (`KvBackendHints::rank_archs`), truncated to
///    the `needed` participating ranks (so an idle extra visible GPU never
///    vetoes a single-device load). An empty slice falls through.
/// 2. For multi-device loads (`needed > 1`) without caller hints, KFD startup
///    devices (`hipfire_config::devices::startup_devices`) when they cover
///    `needed` ranks and rank 0 agrees with `gpu_arch` (so synthetic CPU tests
///    on a multi-GPU host do not inherit unrelated host KFD architectures).
/// 3. Otherwise `[gpu_arch]`.
fn participating_rank_archs(gpu_arch: &str, needed: usize, hinted: Option<&[&str]>) -> Vec<String> {
    let needed = needed.max(1);
    if let Some(archs) = hinted.filter(|archs| !archs.is_empty()) {
        return archs
            .iter()
            .take(needed)
            .map(|arch| (*arch).to_string())
            .collect();
    }
    if needed > 1 {
        if let Some(devices) = hipfire_config::devices::startup_devices() {
            if devices.len() >= needed && devices[0].arch == gpu_arch {
                return devices
                    .into_iter()
                    .take(needed)
                    .map(|device| device.arch)
                    .collect();
            }
        }
    }
    vec![gpu_arch.to_string()]
}

/// How logical ranks bind to the visible devices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RankBinding {
    /// Logical rank `r` runs on visible device `r`: every route that existed
    /// before the admitted mesh (Qwen3.5 PP/EP/TP, Qwen4 EP, Single).
    Visible,
    /// `HIPFIRE_EMULATE_GPUS`: rank `r` aliases onto visible device
    /// `r % visible` (the `multi_gpu::alias_ids` rule); ranks may share a card.
    Emulated,
    /// The admitted generic PP route: the first visible device (the primary,
    /// output-owning card) is the LAST logical stage, so logical stages stay
    /// in increasing layer order. Pure pipeline meshes only.
    OutputCardLast,
}

/// Per-edge transport admission for routes that provision edges.
pub struct EdgeAdmission<'a> {
    pub policy: EdgeTransportPolicy,
    /// Whether a peer read from logical rank `src` to logical rank `dst` was
    /// byte-qualified. Pure: admission never probes peer access.
    pub qualified_peer: &'a dyn Fn(usize, usize) -> bool,
}

/// Directed PP edges `(src, dst)` as logical rank (flat mesh device) ids: every
/// device sends to the device with the same TP/EP coordinates one PP stage on.
fn pp_edges(mesh: &DeviceMesh) -> Result<Vec<(usize, usize)>, String> {
    let Some(axis) = mesh.axes().iter().position(|a| a.kind == DimKind::Pp) else {
        return Ok(Vec::new());
    };
    let stages = mesh.axes()[axis].size;
    let mut edges = Vec::new();
    for dev in 0..mesh.n_devices() {
        let mut coord = mesh.coord_of(dev).map_err(|e| e.to_string())?;
        if coord[axis] + 1 < stages {
            coord[axis] += 1;
            edges.push((dev, mesh.device_of(&coord).map_err(|e| e.to_string())?));
        }
    }
    Ok(edges)
}

/// Refuse an enumeration with a negative or repeated ordinal or a repeated PCI id.
fn validate_distinct_visible(visible: &[AdmittedRank]) -> Result<(), String> {
    let mut ordinals = std::collections::HashSet::new();
    let mut pci_ids = std::collections::HashSet::new();
    for rank in visible {
        if rank.device_ordinal < 0 || !ordinals.insert(rank.device_ordinal) {
            return Err("visible devices contain an invalid or duplicate ordinal".to_string());
        }
        if let Some(pci) = &rank.pci_bus_id {
            if !pci_ids.insert(pci.as_str()) {
                return Err("visible devices contain a duplicate PCI identity".to_string());
            }
        }
    }
    Ok(())
}

/// Bind a normalized mesh shape to physical devices: the single admission
/// value. Pure: no HIP, no peer probing, no allocation of device resources.
/// `edges: None` keeps the route's existing transports (every pre-admitted-mesh
/// route); `Some` records one transport decision per directed PP edge.
pub fn admit_mesh(
    shape: DeviceMesh,
    family: &str,
    numerical_policy: &str,
    visible: &[AdmittedRank],
    binding: RankBinding,
    edges: Option<EdgeAdmission<'_>>,
) -> Result<AdmittedMesh, String> {
    let needed = shape.n_devices();
    validate_distinct_visible(visible)?;
    let too_few = || {
        format!(
            "mesh needs {needed} visible devices, {} visible",
            visible.len()
        )
    };
    let ranks: Vec<AdmittedRank> = match binding {
        RankBinding::Visible => {
            if visible.len() < needed {
                return Err(too_few());
            }
            visible[..needed]
                .iter()
                .enumerate()
                .map(|(logical, rank)| AdmittedRank {
                    logical,
                    ..rank.clone()
                })
                .collect()
        }
        RankBinding::Emulated => {
            if visible.is_empty() {
                return Err(too_few());
            }
            (0..needed)
                .map(|logical| AdmittedRank {
                    logical,
                    ..visible[logical % visible.len()].clone()
                })
                .collect()
        }
        RankBinding::OutputCardLast => {
            if shape.size_of(DimKind::Tp) != 1 || shape.size_of(DimKind::Ep) != 1 {
                return Err(
                    "output-card-last rank order is defined for pure pipeline meshes only"
                        .to_string(),
                );
            }
            if visible.len() < needed {
                return Err(too_few());
            }
            pp_rank_order(&visible[..needed])?
        }
    };
    let edges = match edges {
        None => Vec::new(),
        Some(edge) => {
            resolve_edge_transports(edge.policy, edge.qualified_peer, &pp_edges(&shape)?)?
        }
    };
    Ok(AdmittedMesh {
        mesh: shape,
        ranks,
        edges,
        family: family.to_string(),
        numerical_policy: numerical_policy.to_string(),
    })
}

/// Generic per-stage layer counts (`HIPFIRE_PP_LAYERS`), read once at
/// admission. Empty is unset.
fn pp_layers_request() -> Option<String> {
    hipfire_config::developer_var("HIPFIRE_PP_LAYERS")
        .ok()
        .filter(|s| !s.is_empty())
}

/// Normalized pipeline bands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PpBands {
    pub placement: BandPlacement,
    /// Counts the operator declared; `None` for the uniform default.
    pub explicit_counts: Option<Vec<usize>>,
}

/// Normalize the pipeline split once. `requested` is the raw
/// `HIPFIRE_PP_LAYERS` text (`None` = unset/empty). Counts are in logical
/// stage order and must sum to the trunk layer count. Every legacy load-time
/// verdict keeps its exact text; they now fire before any teardown.
pub fn normalize_pp_bands(
    mesh: &DeviceMesh,
    n_layers: usize,
    requested: Option<&str>,
) -> Result<PpBands, String> {
    let pp = mesh.size_of(DimKind::Pp);
    let Some(spec) = requested else {
        if n_layers < pp {
            return Err(format!(
                "load refused: pp={pp} exceeds n_layers ({n_layers}) — each GPU needs at least one model layer, so lower topology.pp to at most {n_layers}"
            ));
        }
        return Ok(PpBands {
            placement: BandPlacement::uniform(mesh, n_layers)?,
            explicit_counts: None,
        });
    };
    let counts: Result<Vec<usize>, _> =
        spec.split(',').map(|s| s.trim().parse::<usize>()).collect();
    let counts = counts.map_err(|e| format!("HIPFIRE_PP_LAYERS parse: {e}"))?;
    if counts.len() != pp {
        return Err(format!(
            "HIPFIRE_PP_LAYERS has {} entries, expected pp={}",
            counts.len(),
            pp
        ));
    }
    let sum = counts.iter().fold(0usize, |acc, &c| acc.saturating_add(c));
    if sum != n_layers {
        return Err(format!(
            "HIPFIRE_PP_LAYERS sum={sum} != n_layers={n_layers}"
        ));
    }
    if counts.contains(&0) {
        return Err(
            "load refused: every pipeline stage needs at least one layer, but a stage was given zero".to_string(),
        );
    }
    Ok(PpBands {
        placement: BandPlacement::from_counts(mesh, n_layers, &counts)?,
        explicit_counts: Some(counts),
    })
}

/// Developer variable selecting how pipeline edges move bytes:
/// `auto` (default), `peer` or `host`.
pub const MESH_TRANSPORT_ENV: &str = "HIPFIRE_MESH_TRANSPORT";

/// Numerical-policy identity of the admitted Qwen4 PP route: every band edge
/// executes the cut-safe Single schedule (no fusion state across a cut).
pub const QWEN4_PP_NUMERICAL_POLICY: &str = "qwen4-pp-cut-safe-v1";

/// The one refusal sentence of every feature the Qwen4 PP route does not run.
pub(crate) fn qwen4_pp_unsupported(pp: usize, what: &str) -> String {
    format!(
        "qwen4: pipeline parallelism (topology.pp = {pp}) does not support {what}; drop the option or set topology.pp = 1"
    )
}

/// Parse [`MESH_TRANSPORT_ENV`] (`None`/empty = `auto`).
pub fn parse_mesh_transport(raw: Option<&str>) -> Result<EdgeTransportPolicy, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("auto") => Ok(EdgeTransportPolicy::Auto),
        Some("peer") => Ok(EdgeTransportPolicy::Peer),
        Some("host") => Ok(EdgeTransportPolicy::Host),
        Some(other) => Err(format!(
            "{MESH_TRANSPORT_ENV}={other:?} is not one of auto, peer, host"
        )),
    }
}

/// The MTP n-gram modifier does not run on a pipeline mesh. With native MTP
/// on, an explicit request for it (`speculation.mtp_ngram = on`, i.e.
/// `hipfire_config::mtp_ngram_enabled()`) refuses before any allocation;
/// `auto` and `off` are accepted and the load builds the speculator without
/// an n-gram pool (`auto` would arm it on gfx1201, so the PP default is
/// pinned off). Inert without native MTP. `pp <= 1` never refuses.
pub(crate) fn qwen4_pp_mtp_ngram_refusal(
    pp: usize,
    native_mtp: bool,
    explicit_on: bool,
) -> Result<(), String> {
    if pp > 1 && native_mtp && explicit_on {
        return Err(qwen4_pp_unsupported(
            pp,
            "the MTP n-gram modifier (speculation.mtp_ngram = on; leave it auto or off)",
        ));
    }
    Ok(())
}

/// Features the Qwen4 PP route does not run, refused from the load options
/// before any source, device or cache work. `pp <= 1` never refuses.
pub(crate) fn qwen4_pp_option_refusal(
    pp: usize,
    draft_path: Option<&str>,
    options: &SourceAdmissionOptions,
) -> Result<(), String> {
    if pp <= 1 {
        return Ok(());
    }
    let spec = options.spec;
    let unsupported = [
        (draft_path.is_some() || spec.dflash == Some(true), "DFlash"),
        (spec.dspark == Some(true), "DSpark"),
        (spec.ngram_draft == Some(true), "n-gram drafting"),
        (options.kv_adaptive, "adaptive KV"),
        (options.eagle_drafter, "an EAGLE drafter"),
        (
            options.expert_count_override,
            "an experts-per-token override",
        ),
        (options.non_single_compute, "a non-Single compute placement"),
    ];
    match unsupported.iter().find(|(requested, _)| *requested) {
        Some((_, what)) => Err(qwen4_pp_unsupported(pp, what)),
        None => Ok(()),
    }
}

/// Explicit environment/config requests the Qwen4 PP route does not run:
/// host-mapped band layers, the expert hotset, expert staging, turn snapshots
/// (`HIPFIRE_QWEN4_TURN_SNAPSHOTS=1`), the session-cache disk tier and the NPU
/// trunk (`npu` is the already resolved mode for the rank architecture).
/// Unset values are accepted: the PP route never enables any of them. The
/// in-memory session cache is not refused: every band attaches its own
/// (`memory.session_cache_bytes`, opportunistic and uncharged exactly as in
/// Single; only the disk tier and turn snapshots stay refused). `pp <= 1`
/// never refuses.
pub(crate) fn qwen4_pp_env_refusal(
    pp: usize,
    env: &dyn Fn(&str) -> Option<String>,
    npu: hipfire_runtime::coproc::Mode,
    session_cache_disk_bytes: u64,
) -> Result<(), String> {
    use hipfire_runtime::coproc::Mode;
    if pp <= 1 {
        return Ok(());
    }
    let hotset = hipfire_arch_qwen4::expert_hotset::HOTSET_ENV;
    let vram_layers = hipfire_arch_qwen4::expert_residency::EXPERT_VRAM_LAYERS_ENV;
    let stage = hipfire_arch_qwen4::gpu_forward::QWEN4_EXPERT_STAGE_ENV;
    let turns = "HIPFIRE_QWEN4_TURN_SNAPSHOTS";
    let unsupported = [
        (
            env(vram_layers).is_some(),
            format!("host-mapped routed experts ({vram_layers})"),
        ),
        (
            env(hotset).is_some_and(|value| value != "0"),
            format!("the expert hotset ({hotset}; set 0)"),
        ),
        (
            env(stage).as_deref() == Some("1"),
            format!("expert staging ({stage})"),
        ),
        (
            env(turns).as_deref() == Some("1"),
            format!("session snapshots ({turns})"),
        ),
        (
            session_cache_disk_bytes > 0,
            "the session cache disk tier (memory.session_cache_disk_bytes; set 0)".to_string(),
        ),
        (
            matches!(npu, Mode::On | Mode::Emulate),
            format!("the NPU trunk (fusions.npu_trunk = {})", npu.as_str()),
        ),
    ];
    match unsupported.iter().find(|(requested, _)| *requested) {
        Some((_, what)) => Err(qwen4_pp_unsupported(pp, what)),
        None => Ok(()),
    }
}

/// The admitted ranks of a pipeline mesh: known PCI identity on every rank,
/// one homogeneous architecture (`arch_allow`, when a route admits only some
/// architectures: predicate plus the requirement as worded in the refusal),
/// and the output owner (last logical rank = the daemon's device 0) agreeing
/// with the daemon's architecture. `prefix` is the route's refusal prefix.
fn pp_rank_refusal(
    prefix: &str,
    ranks: &[AdmittedRank],
    gpu_arch: &str,
    arch_allow: Option<(&dyn Fn(&str) -> bool, &str)>,
) -> Result<(), String> {
    let Some(first) = ranks.first() else {
        return Err(format!("{prefix} needs at least one rank"));
    };
    for rank in ranks {
        if rank.pci_bus_id.is_none() {
            return Err(format!(
                "{prefix} needs a known PCI identity for every rank; rank {} (device {}) has none (KFD topology unreadable)",
                rank.logical, rank.device_ordinal
            ));
        }
        if let Some((allowed, requirement)) = arch_allow {
            if !allowed(&rank.arch) {
                return Err(format!(
                    "{prefix} requires {requirement} on every rank; rank {} is {}",
                    rank.logical, rank.arch
                ));
            }
        }
        if rank.arch != first.arch {
            return Err(format!(
                "{prefix} requires the same architecture on every rank; rank 0 is {}, rank {} is {}",
                first.arch, rank.logical, rank.arch
            ));
        }
    }
    if first.arch != gpu_arch {
        return Err(format!(
            "{prefix} requires every rank to match the primary device; ranks are {}, device 0 is {gpu_arch}",
            first.arch
        ));
    }
    Ok(())
}

/// What a pipeline route adds to the generic mesh admission: a per-rank
/// architecture allow-list and the worded reason for its first-band pin.
#[derive(Clone, Copy, Default)]
pub(crate) struct PpMeshRules<'a> {
    /// Predicate plus the requirement as worded in the refusal; `None` admits
    /// any homogeneous architecture matching the daemon device.
    arch_allow: Option<(&'a dyn Fn(&str) -> bool, &'a str)>,
    /// Parenthetical appended to a first-band-pin refusal; `None` uses the
    /// generic wording.
    first_band_note: Option<&'a str>,
}

/// The admitted pipeline mesh and bands of any carrier that declares
/// [`crate::PpExecutor::Mesh`]. Pure: no HIP, no peer probing, no
/// allocation. `family` is the carrier name (refusal prefix and admitted
/// family) and `numerical_policy` its cut-safe policy identity. `visible` is
/// the HIP-order device identity; ranks bind `OutputCardLast` (the primary
/// device owns the output band) and must be one homogeneous architecture
/// matching `gpu_arch`. Transport per directed edge comes from `policy` and
/// `qualified_peer` (logical rank ids, pre-side-effect byte-qualification
/// evidence: there is none in production, so `auto` resolves to host-mapped
/// and a forced `peer` refuses). Bands come from `requested_layers`
/// (`HIPFIRE_PP_LAYERS`) or the uniform split, with the first band holding at
/// least `first_band_min_layers` layers.
#[allow(clippy::too_many_arguments)]
pub fn admit_pp_mesh(
    family: &str,
    numerical_policy: &str,
    pp: usize,
    n_layers: usize,
    visible: &[AdmittedRank],
    gpu_arch: &str,
    emulated: bool,
    policy: EdgeTransportPolicy,
    qualified_peer: &dyn Fn(usize, usize) -> bool,
    requested_layers: Option<&str>,
    first_band_min_layers: usize,
) -> Result<(AdmittedMesh, PpBands), String> {
    admit_pp_mesh_with(
        family,
        numerical_policy,
        pp,
        n_layers,
        visible,
        gpu_arch,
        emulated,
        policy,
        qualified_peer,
        requested_layers,
        first_band_min_layers,
        PpMeshRules::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn admit_pp_mesh_with(
    family: &str,
    numerical_policy: &str,
    pp: usize,
    n_layers: usize,
    visible: &[AdmittedRank],
    gpu_arch: &str,
    emulated: bool,
    policy: EdgeTransportPolicy,
    qualified_peer: &dyn Fn(usize, usize) -> bool,
    requested_layers: Option<&str>,
    first_band_min_layers: usize,
    rules: PpMeshRules<'_>,
) -> Result<(AdmittedMesh, PpBands), String> {
    let prefix = format!("{family}: pipeline parallelism (topology.pp = {pp})");
    if pp < 2 {
        return Err(format!("{prefix} needs at least 2 stages"));
    }
    if emulated {
        return Err(format!(
            "{prefix} owns physical devices; HIPFIRE_EMULATE_GPUS aliasing is not admitted"
        ));
    }
    if visible.len() < pp {
        return Err(format!(
            "{prefix} needs {pp} visible devices, {} visible (hardware.devices / HIPFIRE_DEVICES)",
            visible.len()
        ));
    }
    let ordered = pp_rank_order(&visible[..pp]).map_err(|e| format!("{prefix}: {e}"))?;
    pp_rank_refusal(&prefix, &ordered, gpu_arch, rules.arch_allow)?;
    let shape = normalize_mesh_shape(pp, 1, 1).map_err(|e| format!("{prefix}: {e}"))?;
    let mesh = admit_mesh(
        shape,
        family,
        numerical_policy,
        visible,
        RankBinding::OutputCardLast,
        Some(EdgeAdmission {
            policy,
            qualified_peer,
        }),
    )
    .map_err(|e| {
        if policy == EdgeTransportPolicy::Peer {
            format!(
                "{prefix}: peer-to-peer transfers between the pipeline GPUs were requested ({MESH_TRANSPORT_ENV}=peer) but could not be verified: {e}. Use {MESH_TRANSPORT_ENV}=auto or host"
            )
        } else {
            format!("{prefix}: {e}")
        }
    })?;
    let bands = normalize_pp_bands(&mesh.mesh, n_layers, requested_layers)
        .map_err(|e| format!("{prefix}: {e}"))?;
    let placement = bands
        .placement
        .with_first_band_min(first_band_min_layers)
        .map_err(|e| match rules.first_band_note {
            Some(note) => format!("{prefix}: {e} {note}"),
            None => format!(
                "{prefix}: {e} (the first band must hold at least {first_band_min_layers} layers)"
            ),
        })?;
    Ok((
        mesh,
        PpBands {
            placement,
            explicit_counts: bands.explicit_counts,
        },
    ))
}

/// The admitted Qwen4 PP mesh and bands: the generic [`admit_pp_mesh`] with
/// Qwen4's stage range (2..=8, tp = ep = 1), its gfx1100/gfx1201 rank
/// restriction and the PLE layer pinned to the first band
/// (`QWEN4_PP_FIRST_BAND_MIN_LAYERS`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_qwen4_pp_mesh(
    pp: usize,
    tp: usize,
    ep: usize,
    n_layers: usize,
    visible: &[AdmittedRank],
    gpu_arch: &str,
    emulated: bool,
    policy: EdgeTransportPolicy,
    qualified_peer: &dyn Fn(usize, usize) -> bool,
    requested_layers: Option<&str>,
) -> Result<(AdmittedMesh, PpBands), String> {
    let stages = hipfire_arch_qwen4::EffectiveMesh::PP_MIN_DEGREE
        ..=hipfire_arch_qwen4::EffectiveMesh::PP_MAX_DEGREE;
    if !stages.contains(&pp) || tp != 1 || ep != 1 {
        return Err(format!(
            "qwen4: pipeline parallelism (topology.pp = {pp}) is admitted for 2..=8 stages with tp = ep = 1 (tp={tp}, ep={ep})"
        ));
    }
    admit_pp_mesh_with(
        "qwen4",
        QWEN4_PP_NUMERICAL_POLICY,
        pp,
        n_layers,
        visible,
        gpu_arch,
        emulated,
        policy,
        qualified_peer,
        requested_layers,
        QWEN4_PP_FIRST_BAND_MIN_LAYERS,
        PpMeshRules {
            arch_allow: Some((
                &|arch| qwen4_ep_arch_admitted(arch, false),
                "gfx1100 or gfx1201",
            )),
            first_band_note: Some("(the PLE layer lives in the first band)"),
        },
    )
}

/// Read-only source admission: open the source, classify `arch_id` + vision,
/// decide the effective topology, and refuse every unsupported/contradictory
/// combination — without touching GPU state, VMM, or any prior model.
///
/// Refusals mirror the current-master daemon/loader refusals so no
/// currently-served route changes; they simply fire before destructive work.
/// Callers that do not expose the optional load-time controls get the
/// conservative [`SourceAdmissionOptions`] defaults.
pub fn admit_source(
    path: &str,
    tp: usize,
    pp: usize,
    request: KvBackendRequest,
    draft_path: Option<&str>,
    gpu_arch: &str,
    vision: Option<&str>,
    // Resolved `vision.mode` (`off`/`auto`/`on`) — gates `.vl` sibling
    // discovery in the carrier. `off` = never probe a sibling.
    vision_mode: &str,
    head: Option<&str>,
    max_seq: usize,
    hints: KvBackendHints<'_>,
) -> Result<SourceAdmission, String> {
    admit_source_with_options(
        path,
        tp,
        pp,
        request,
        draft_path,
        gpu_arch,
        vision,
        vision_mode,
        head,
        max_seq,
        hints,
        SourceAdmissionOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn admit_source_with_options(
    path: &str,
    tp: usize,
    pp: usize,
    request: KvBackendRequest,
    draft_path: Option<&str>,
    gpu_arch: &str,
    vision: Option<&str>,
    // Resolved `vision.mode` (`off`/`auto`/`on`), as in [`admit_source`].
    vision_mode: &str,
    head: Option<&str>,
    max_seq: usize,
    hints: KvBackendHints<'_>,
    options: SourceAdmissionOptions,
) -> Result<SourceAdmission, String> {
    // #666 G2: zero parallel degrees are never servable (see the geometry
    // gates above) and previously collapsed silently into `Single`, hiding
    // a meaningless request. Refuse before the source is even opened.
    if pp == 0 {
        return Err(pp_geometry_refusal(pp, None, None).expect("pp=0 always refuses"));
    }
    if tp == 0 {
        return Err(tp_geometry_refusal(tp, None).expect("tp=0 always refuses"));
    }
    let mut source = ModelSource::from_path(path)?;
    let arch_id = source
        .arch_id()
        .ok_or_else(|| format!("unrecognized source: {}", source.describe()))?;
    let kv_v = resolve_kv_v(hints.kv_v, arch_id, tp);
    let hints = KvBackendHints {
        kv_v: kv_v.as_deref(),
        ..hints
    };
    let is_dir = source.is_dir();
    // A Qwen3.5/3.6 (arch 5|6) safetensors directory has no loader left: its
    // only one was the removed ParoQuant path. Refuse before any admission work.
    if is_dir && matches!(arch_id, 5 | 6) {
        return Err(format!(
            "{path}: {}",
            hipfire_runtime::hfq::REMOVED_SAFETENSORS_DIR_MSG
        ));
    }

    // Refuse before backend selection or sequence budgeting, even without VMM
    // runtime/platform support; only an explicit legacy request opts out.
    if request != KvBackendRequest::Explicit(KvBackend::Legacy)
        && participating_rank_archs(gpu_arch, tp.max(pp), hints.rank_archs)
            .iter()
            .any(|arch| {
                qwen35_gfx1151_fwht_k_override(
                    arch,
                    arch_id,
                    hints
                        .kv_mode
                        .unwrap_or_else(|| hipfire_runtime::config::get().kv_mode.as_str()),
                    hints.kv_k,
                )
            })
    {
        return Err(
            "Qwen KV admission: no certified gfx1151 VMM FWHT path for the kv_k override; use --kv-backend legacy"
                .into(),
        );
    }

    // FLUX/Klein need gfx11 wave32 WMMA (the trunk GEMM and vtk/v2 use the
    // gfx11 WMMA intrinsic hipcc rejects on gfx12). Refuse here — before the
    // topology branch and any allocation — so the prior model stays loaded.
    if let Some(refusal) = flux_arch_refusal(arch_id, gpu_arch) {
        return Err(refusal);
    }
    // Refuse unsupported wave64 formats before we unload the active model.
    if let ModelSource::Hfq(hfq) = &source {
        if let Some(refusal) = hipfire_arch_qwen35::carrier::wave64_gemv_refusal(
            arch_id,
            gpu_arch,
            hfq.tensor_infos()
                .iter()
                .map(|t| (t.name.as_str(), t.quant_type)),
        ) {
            return Err(refusal);
        }
    }
    // The carrier is resolved once for every topology; its declared axes
    // decide every multi-card request before any other topology verdict
    // (`ep`, then `tp`, then `pp`; one uniform sentence per refused axis). A
    // source no carrier claims declares nothing. `topology.ep` is the one
    // generic resolver, with the carrier's declared kill switch if any.
    let carrier_res = resolve_carrier(&source);
    let carrier_decl: Option<&'static dyn Carrier> = carrier_res.as_ref().ok().copied();
    let caps = carrier_decl.map(|c| c.topology_caps()).unwrap_or_default();
    let ep = requested_ep(caps.ep_kill_switch_env())?;
    let family = carrier_decl.map_or_else(|| format!("arch{arch_id}"), |c| c.name().to_string());
    crate::topology_axes_refusal(&family, &caps, is_dir, pp, tp, ep)?;
    // Weight-host v1 (HIPFIRE_WEIGHT_HOST=1) imports only a dense Qwen3.5 HFQ
    // (arch 5) on one device; anything else would be a private load, which
    // the opt-in forbids. Refused before teardown, so the prior model stays.
    if hipfire_arch_qwen35::carrier::weight_host_socket()?.is_some()
        && (arch_id != 5 || is_dir || tp != 1 || pp != 1)
    {
        return Err(format!(
            "HIPFIRE_WEIGHT_HOST=1 only supports a single-GPU dense Qwen3.5 HFQ model (arch 5, tp=1, pp=1); this load is arch {arch_id}{}, tp={tp}, pp={pp}. Unset HIPFIRE_WEIGHT_HOST or load a supported model",
            if is_dir { " (directory source)" } else { "" }
        ));
    }
    // Qwen4 sequence on a unified-memory APU: an omitted max_seq is automatic
    // (the model's context, capped by the measured card capacity at load);
    // explicit values are honored within the limits below. A discrete GPU
    // keeps the default context for an omitted max_seq and no sequence.
    let unified_memory = hipfire_config::is_unified_memory_arch(gpu_arch);
    let max_seq = if arch_id == QWEN4_ARCH_ID {
        qwen4_requested_context(unified_memory, max_seq)
    } else {
        max_seq
    };
    let mut tp_moe = false;
    let mut qwen4_sequence = None;
    let mut qwen4_pp: Option<(AdmittedMesh, PpBands)> = None;
    let mesh_shape: DeviceMesh;
    let (topology, carrier) = if arch_id == QWEN4_ARCH_ID {
        // Arch 16 is an executable local-path carrier, but only after its
        // complete source-only boundary succeeds. Keep this before vision/head
        // handling so every refusal remains pre-allocation.
        if max_seq > hipfire_arch_qwen4::QWEN4_MAX_CONTEXT {
            return Err(format!(
                "qwen4: max_seq {max_seq} exceeds the admitted context limit {}",
                hipfire_arch_qwen4::QWEN4_MAX_CONTEXT
            ));
        }
        let qwen4_kv =
            hipfire_runtime::kv_mode::resolve_qwen4(hints.kv_mode.unwrap_or(""), gpu_arch)?;
        // `topology.ep` (kill switch included) was resolved once above,
        // before any teardown, and is re-resolved identically by the carrier
        // at load.
        let native_mtp = qwen4_mtp_requested(options.spec, pp, ep);
        let spec_mtp = options.spec.mtp;
        let carrier =
            crate::carrier_for(arch_id).ok_or_else(|| "no carrier for qwen4".to_string())?;
        crate::carriers::qwen4_ep_option_refusal(ep, draft_path, &options)?;
        qwen4_pp_option_refusal(pp, draft_path, &options)?;
        qwen4_pp_mtp_ngram_refusal(pp, native_mtp, hipfire_config::mtp_ngram_enabled())?;
        carrier.admit_options(draft_path, options)?;
        if let Some(refusal) = qwen4_ep_geometry_refusal(
            ep,
            pp,
            tp,
            gpu_arch,
            hints.rank_archs.unwrap_or_default(),
            effective_visible_device_count(hints.rank_archs),
            hipfire_runtime::config::get().emulate_gpus.is_some(),
        ) {
            return Err(refusal);
        }
        if pp > 1 {
            let npu = hipfire_runtime::coproc::Mode::from_config(
                hipfire_arch_qwen4::npu_trunk::SWITCH,
                hipfire_runtime::coproc::Mode::Auto,
            )
            .map_err(|error| format!("qwen4: {error}"))?
            .resolve(hipfire_arch_qwen4::npu_trunk::arch_admits_auto(gpu_arch));
            qwen4_pp_env_refusal(
                pp,
                &|name| match name {
                    hipfire_arch_qwen4::gpu_forward::QWEN4_EXPERT_STAGE_ENV => {
                        rdna_compute::FeatureFlags::process()
                            .qwen4_expert_stage
                            .clone()
                    }
                    _ => hipfire_config::developer_var(name).ok(),
                },
                npu,
                hipfire_config::memory::session_cache_disk_bytes(),
            )?;
        }
        // The PLE rows source is chosen here, before the resident model is
        // torn down: a refusal (missing sidecar, binding mismatch) leaves the
        // loaded model in place; nothing is derived on this path.  The
        // attached sidecar travels with `source` to the carrier.
        resolve_qwen4_ple_rows(&mut source, path, gpu_arch)?;
        // The one mesh normalization: Qwen4's EffectiveMesh is derived from it.
        // A malformed request (zero degree / overflow) keeps its raw degrees so
        // Qwen4's own refusal text is unchanged.
        let shape = normalize_mesh_shape(pp, tp, ep);
        let effective_mesh = match &shape {
            Ok(mesh) => hipfire_arch_qwen4::EffectiveMesh::from_device_mesh(mesh),
            Err(_) => hipfire_arch_qwen4::EffectiveMesh::new(pp, tp, ep),
        };
        let admitted = admit_qwen4_source(
            &source,
            effective_mesh,
            InputModality::Text,
            native_mtp,
            spec_mtp,
            gpu_arch,
        )?;
        // Only an admitted (hence well-formed) mesh reaches here.
        mesh_shape = shape?;
        if pp > 1 {
            let policy = parse_mesh_transport(
                hipfire_config::developer_var(MESH_TRANSPORT_ENV)
                    .ok()
                    .as_deref(),
            )
            .map_err(|error| {
                format!("qwen4: pipeline parallelism (topology.pp = {pp}): {error}")
            })?;
            // No pre-side-effect byte-qualification evidence exists: `auto`
            // resolves to host-mapped edges, a forced `peer` refuses.
            qwen4_pp = Some(admit_qwen4_pp_mesh(
                pp,
                tp,
                ep,
                admitted.config.num_hidden_layers,
                &visible_device_ranks_with_hint(gpu_arch, pp, hints.rank_archs),
                gpu_arch,
                hipfire_runtime::config::get().emulate_gpus.is_some(),
                policy,
                &|_, _| false,
                pp_layers_request().as_deref(),
            )?);
        }
        // Native positions, or the YaRN-extended `factor x original` context.
        let positions = admitted.config.context_limit();
        if max_seq > positions {
            return Err(format!(
                "qwen4: max_seq {max_seq} exceeds the model's trained context of {positions} tokens \
                 (max_position_embeddings, or YaRN factor x original; see attention.yarn_factor). \
                 Lower memory.max_seq to at most {positions}"
            ));
        }
        let model_ctx = positions.min(hipfire_arch_qwen4::QWEN4_MAX_CONTEXT);
        qwen4_sequence = qwen4_context_sequence(
            unified_memory,
            max_seq,
            model_ctx,
            hipfire_runtime::kv_mode::qwen_k_display_name(qwen4_kv.mode),
        );
        let topology = if pp > 1 {
            EffectiveTopology::Pipeline(pp)
        } else {
            EffectiveTopology::Single
        };
        (topology, Some(carrier_res?))
    } else if tp > 1 {
        // Expert/tensor-parallel admission (HFQ-only; the front door already
        // refused every carrier that does not declare `tp` and every
        // directory source). Mirrors `load_model_ep_with_kv_mode`'s carrier
        // dispatch + per-carrier VMM refusal: DeepSeek V4 serves vmm by
        // design; Qwen3.5-MoE and MiniMax refuse it (replicated-KV EP has no
        // VMM path); dense Qwen3.5 runs dense-TP with one VMM arena per rank
        // device.
        let carrier = carrier_res?;
        // #666 G2: refuse an unsatisfiable rank count before any teardown or
        // GPU init (`init_ep` needs one device per rank).
        if let Some(refusal) =
            tp_geometry_refusal(tp, effective_visible_device_count(hints.rank_archs))
        {
            return Err(refusal);
        }
        // The mesh axis (MoE -> Ep, dense -> Tp) and the carrier's own
        // topology gate on it (Qwen3.5 MoE: tp=2|4 where experts divide
        // evenly, the loader's exact predicate and error text, paired with
        // the loader backstop).
        let axis = carrier.tp_mesh_axis(&source, tp)?;
        tp_moe = axis == DimKind::Ep;
        mesh_shape = if tp_moe {
            normalize_mesh_shape(1, 1, tp)?
        } else {
            normalize_mesh_shape(1, tp, 1)?
        };
        (EffectiveTopology::Expert(tp), None)
    } else {
        // Single / pipeline-parallel via the carrier registry.
        let carrier = carrier_res?;
        // Selection follows topology validation; unsupported automatic requests
        // fall back rather than making a non-Qwen source unloadable.
        // #666 G2: refuse an impossible pipeline degree before any teardown
        // (`init_uniform` would fail `n_layers < n_devices` deep in GPU init
        // with the resident model already gone). Runs after the carrier's
        // own topology refusal so currently-refused archs keep their message;
        // only sources that would otherwise proceed to GPU init reach this.
        if let Some(refusal) = pp_geometry_refusal(
            pp,
            source_n_layers(&source),
            effective_visible_device_count(hints.rank_archs),
        ) {
            return Err(refusal);
        }
        let topology = if pp > 1 {
            EffectiveTopology::Pipeline(pp)
        } else {
            EffectiveTopology::Single
        };
        mesh_shape = normalize_mesh_shape(pp, 1, 1)?;
        (topology, Some(carrier))
    };
    // Partial GPU offload: fail closed where the arch is dispatched, before any
    // teardown, so a source that cannot honour a configured spill never receives
    // a resident load.
    // `ep_experts` is `None`: every tp>1 load (the only expert-parallel
    // route) is refused by `spill_support`'s tp dimension first.
    partial_offload_refusal(arch_id, &source, tp, pp, None)?;
    // DeepSeek V4's pinned-host expert source is a separate, explicit opt-in: its topology
    // refusals surface here, before any teardown, and the arch loader re-admits it with the
    // facts only it knows (file map, host RAM) before its first allocation.
    deepseek4_expert_source_refusal(arch_id, tp, pp, hints.deepseek4_heterogeneous)?;
    let heterogeneous_reason = hints.deepseek4_heterogeneous && arch_id == 9;
    // Qwen4 owns its own VMM QSA layout and certification (gfx1151/gfx1201), so
    // its capability replaces the Qwen/KvCache predicates below; its
    // topology is Single by the refusals above.
    let vmm_rank_archs =
        participating_rank_archs(gpu_arch, mesh_shape.n_devices(), hints.rank_archs);
    let vmm_rank_arch_refs: Vec<&str> = vmm_rank_archs.iter().map(String::as_str).collect();
    let unsupported = if arch_id == QWEN4_ARCH_ID {
        qwen4_vmm_ranks_refusal(
            gpu_arch,
            &vmm_rank_arch_refs,
            hints.vmm_runtime_refusal.is_none(),
        )
    } else if heterogeneous_reason {
        Some(
            "this mixed-GPU DeepSeek setup keeps its compressor cache in a layout the VMM backend cannot manage"
                .to_string(),
        )
    } else if let Some(refusal) = hints.vmm_runtime_refusal {
        Some(format!(
            "this GPU runtime does not provide the virtual-memory (VMM) support the backend needs ({refusal})"
        ))
    } else if let Some(reason) = hipfire_config::devices::vmm_kv_platform_refusal() {
        Some(reason)
    } else if let Some(reason) = vmm_kv_arch_refusal(
        gpu_arch,
        &vmm_rank_arch_refs,
        arch_id,
        tp,
        hints
            .kv_mode
            .unwrap_or(hipfire_runtime::config::get().kv_mode.as_str()),
        hints.kv_k,
        hints.kv_v,
    ) {
        Some(reason)
    } else if pp > 1 {
        Some("pipeline parallelism (topology.pp > 1) does not support VMM KV".to_string())
    } else if tp_moe && arch_id == 9 {
        Some("DeepSeek expert parallelism with VMM KV needs VMM support on every GPU, and at least one GPU lacks it".to_string())
    } else if tp_moe {
        Some("multi-GPU MoE/expert-parallel loads keep a full KV copy on every GPU, which VMM KV does not support".to_string())
    } else if carrier.is_some_and(|c| !matches!(c.name(), "qwen35" | "deepseek4" | "muse_glimmer"))
    {
        Some(format!(
            "carrier {} has no VMM KV owner",
            carrier.unwrap().name()
        ))
    } else {
        None
    };
    let (kv_backend, kv_backend_reason) = match (request, unsupported) {
        (KvBackendRequest::Explicit(KvBackend::Legacy), _) => (KvBackend::Legacy, None),
        (KvBackendRequest::Explicit(KvBackend::Vmm), Some(reason)) => {
            return Err(format!("KV backend 'vmm' is not available for this load: {reason}. Use --kv-backend legacy (memory.kv_backend = legacy), or a model and GPU that support VMM KV"));
        }
        (KvBackendRequest::Explicit(KvBackend::Vmm), None)
        | (KvBackendRequest::Automatic, None) => (KvBackend::Vmm, None),
        (KvBackendRequest::Automatic, Some(reason)) => (KvBackend::Legacy, Some(reason)),
    };
    if let Some(carrier) = carrier {
        crate::pp_degree_refusal(carrier.name(), &caps, pp)?;
        carrier.admit_topology(arch_id, is_dir, pp, kv_backend)?;
        if pp > 1 {
            carrier.admit_pp_options(pp, draft_path, options)?;
        }
        // Source-level refusals and any paired sidecar the request names are
        // settled here, before the resident model is torn down (Inkling-2-Mini:
        // `--spec mtp` / `--spec dspark` validate `<stem>-dspark.<ext>` against
        // this trunk; `auto` / `off` open no file). The load re-runs the same
        // checks before its first allocation.
        carrier.admit_source(&source, path, draft_path, options)?;
    }
    // Qwen MoE on a discrete card keeps the prior 32768 CLI/config default:
    // automatic context there is not validated against expert placement. On
    // unified memory its prefill scratch is charged like dense
    // (`PrefillBatchScratch::projected_allocation_bytes`), so it sizes itself.
    let pinned_moe = if !unified_memory
        && matches!(arch_id, 5 | 6)
        && topology == EffectiveTopology::Single
        && kv_backend == KvBackend::Vmm
        && (hints.free_vram_bytes.is_some() || max_seq == 0)
    {
        if let ModelSource::Hfq(hfq) = &source {
            hipfire_arch_qwen35::qwen35::config_from_hfq(hfq)
                .map_err(|e| format!("qwen35 config: {e}"))?
                .num_experts
                != 0
        } else {
            false
        }
    } else {
        false
    };
    let sequence = if matches!(arch_id, 5 | 6)
        && topology == EffectiveTopology::Single
        && kv_backend == KvBackend::Vmm
        && !pinned_moe
        && (hints.free_vram_bytes.is_some() || max_seq == 0)
    {
        Some(resolve_sequence(
            &source,
            max_seq,
            gpu_arch,
            hints,
            options.replacing_resident,
        )?)
    } else if let Some(sequence) = qwen4_sequence {
        // Automatic Qwen4 context grows VMM pages on demand; legacy storage
        // would allocate all of it at load.
        if sequence.bound == "pending" && kv_backend != KvBackend::Vmm {
            return Err(format!(
                "qwen4: automatic max_seq needs the VMM KV backend, which is not in use ({}); set memory.max_seq to a fixed value to use legacy KV storage",
                kv_backend_reason.as_deref().unwrap_or("legacy requested")
            ));
        }
        Some(sequence)
    } else if matches!(arch_id, 5 | 6)
        && topology == EffectiveTopology::Single
        && kv_backend == KvBackend::Legacy
        && max_seq == 0
    {
        // Deferred legacy fit (backend-gated, not OS-gated): automatic with
        // a VMM refusal (explicit `--max-seq` keeps the old fixed path with
        // no sequence). No pre-teardown projection — the carrier clamps
        // post-weight, where the resident model's teardown is already
        // accounted for.
        qwen35_legacy_sequence(&source)
    } else {
        None
    };
    let effective_seq = sequence.as_ref().map_or_else(
        || {
            if max_seq == 0 {
                if pinned_moe {
                    32768
                } else {
                    4096
                }
            } else {
                max_seq
            }
        },
        |resolved| resolved.max_seq,
    );
    let sequence_reason = match (max_seq, pinned_moe) {
        (0, true) => {
            Some("max_seq auto-capacity unsupported for MoE on a discrete GPU; using prior default")
        }
        _ => None,
    };
    let mut has_vision = probe_vision(&source, arch_id)?;
    // Shared tower sidecar (registry `vision` slot / `params.vision` /
    // `HIPFIRE_VISION_SIDECAR`), validated fail-closed; a tower-bearing
    // sidecar promotes a tower-less trunk to VL.
    let vision_path = match vision_sidecar_family(arch_id).and_then(|family| family.resolve) {
        Some(resolve) => resolve(vision_mode, vision, is_dir, topology)?,
        None => resolve_vision_sidecar(vision, arch_id, is_dir)?,
    };
    if vision_path.is_some() {
        has_vision = true;
    }
    // These are the Qwen-family verifier's lm-head and weight-format admissions
    // for a DFlash draft. A carrier that admits its draft itself declares it
    // (`Carrier::owns_dflash_draft_admission`; Inkling-2-Mini's DFlash 2 route
    // verifies through its own exact batched window and binds the draft by its
    // identity manifest), and they do not apply to it.
    let carrier_owns_draft =
        crate::carrier_for(arch_id).is_some_and(|c| c.owns_dflash_draft_admission());
    if let (ModelSource::Hfq(hfq), false) = (&source, carrier_owns_draft) {
        df_lash_lm_head_admission(hfq, draft_path, gpu_arch)?;
        if draft_path.is_some() {
            let mq3_supported = crate::is_dflash_lm_head_wmma_arch(gpu_arch) && arch_id == 5;
            let unsupported = hfq
                .first_tensor_with_quant_type(18)
                .map(|name| ("MQ2 (qt=18)", name))
                .or_else(|| {
                    (!mq3_supported)
                        .then(|| hfq.first_tensor_with_quant_type(17))
                        .flatten()
                        .map(|name| ("MQ3 (qt=17)", name))
                });
            if let Some((quant, tensor)) = unsupported {
                return Err(format!(
                    "DFlash draft requested but model contains {quant} weight `{tensor}` \
                     without a supported batched verifier on {gpu_arch} (arch_id={arch_id}); \
                     reload without a draft or use an MQ4/HFQ4/Q8 target"
                ));
            }
        }
    }
    // Head overlay (`params.head`): validated AND attached to the retained
    // base here, so the admitted source is already effective and loading
    // consumes it with no second open. Any refusal leaves the prior model
    // loaded — the overlay is in-memory only; no GPU state is touched.
    admit_head_overlay(head, &mut source, arch_id, topology)?;
    // Split K/V is a Qwen-family contract, resolved before the daemon can
    // unload the resident model. Non-Qwen owners retain their existing modes.
    let k_axis = hints.kv_k.filter(|s| !s.is_empty());
    let v_axis = hints.kv_v.filter(|s| !s.is_empty());
    if !matches!(arch_id, 1 | 5 | 6) && (k_axis.is_some() || v_axis.is_some()) {
        return Err(format!(
            "--kv-k/--kv-v are Qwen-only (arch_id={arch_id}); use --kv-mode for this model"
        ));
    }
    if matches!(arch_id, 1 | 5 | 6) {
        use hipfire_runtime::kv_mode::{self, KvMode};
        let policy = if arch_id == 1 {
            &kv_mode::DIR_SAFETENSORS_POLICY
        } else if tp > 1 {
            &kv_mode::QWEN35_TP_POLICY
        } else if pp > 1 {
            &kv_mode::QWEN35_PP_POLICY
        } else {
            &kv_mode::QWEN35_HFQ_POLICY
        };
        let mode = hints
            .kv_mode
            .unwrap_or(hipfire_runtime::config::get().kv_mode.as_str())
            .to_ascii_lowercase();
        let qwen_cfg = if matches!(arch_id, 5 | 6) {
            let ModelSource::Hfq(h) = &source else {
                return Err(hipfire_runtime::hfq::REMOVED_SAFETENSORS_DIR_MSG.to_string());
            };
            Some(
                hipfire_arch_qwen35::qwen35::config_from_hfq(h)
                    .map_err(|e| format!("Qwen KV admission config: {e}"))?,
            )
        } else {
            None
        };
        let adaptive = hints.kv_adaptive.is_some_and(|v| !matches!(v, "" | "off"));
        let auto_native = qwen_cfg.as_ref().is_some_and(|cfg| {
            kv_mode::qwen35_native_auto_eligible(
                gpu_arch,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                pp,
                adaptive,
            )
        });
        let policy = kv_mode::qwen35_policy_for_native(policy, &mode, auto_native);
        if adaptive && (k_axis.is_some() || v_axis.is_some()) {
            return Err("adaptive Qwen KV cannot combine with fixed --kv-k/--kv-v; disable kv_adaptive or omit both axes".into());
        }
        let pair = kv_mode::resolve_kv_pair(
            &mode,
            k_axis,
            v_axis,
            &policy,
            gpu_arch,
            hints.qwen_default_q8,
        )
        .map_err(|e| format!("Qwen KV admission: {e}"))?;
        if let Some(cfg) = qwen_cfg.as_ref() {
            use hipfire_dispatch::families::attention::{
                gfx1100_split_verify_min_ctx, Gfx1100SplitVerifyModel,
            };
            let flags = rdna_compute::FeatureFlags::from_active_config(gpu_arch);
            let min_ctx = hipfire_config::developer_var("HIPFIRE_FA_PERTOKEN_MIN_CTX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4_096);
            let split_envelope = gfx1100_split_verify_min_ctx(&Gfx1100SplitVerifyModel {
                arch: gpu_arch,
                verify_attn: flags.verify_attn,
                split_verify: flags.gfx1100_fa2_split_verify,
                num_experts: cfg.num_experts,
                n_heads: cfg.n_heads,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
                resolved_min_ctx: (min_ctx > 0).then_some(min_ctx),
            })
            .is_some();
            // All source/topology owners pass this boundary, including PP,
            // dense TP and directory sources that bypass the HFQ carrier.
            hipfire_arch_qwen35::carrier::validate_gfx1100_split_verify_kv(
                split_envelope,
                !adaptive
                    && matches!(
                        pair,
                        kv_mode::KvPair::Native(KvMode::Q8)
                            | kv_mode::KvPair::Split(KvMode::Q8, kv_mode::VMode::Q8)
                    ),
                kv_backend,
                hints.vmm_runtime_refusal.is_some(),
            )?;
        }
        let k = pair.k();
        if (pp > 1 || tp > 1) && pair.v().is_some_and(|v| v != kv_mode::VMode::Q8) {
            return Err(format!(
                "Qwen {} has no multi-GPU Lloyd-V constructor; use --kv-v q8",
                policy.site
            ));
        }
        if tp > 1 && matches!(k, KvMode::Fp8 | KvMode::Bf16) {
            return Err(
                "Qwen native fp8/bf16 is single-GPU only; use --kv-mode q8 for TP/EP".into(),
            );
        }
        if let Some(cfg) = qwen_cfg.as_ref() {
            if matches!(k, KvMode::Fp8 | KvMode::Bf16) {
                if let Some(why) = kv_mode::qwen35_native_refusal(
                    k,
                    gpu_arch,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    pp,
                    adaptive,
                ) {
                    return Err(why);
                }
            }
        }
    }

    // One admitted mesh. Visible-device identity (HIP ordinal + PCI id + arch)
    // is bound here once; placement and carriers consume it and never reread
    // the raw pp/tp/ep request. Legacy routes keep their rank order and
    // transports (`RankBinding::Visible`/`Emulated`, no edge decisions); a
    // carrier declaring `PpExecutor::Mesh` arrives with its mesh and bands
    // already admitted (Qwen4 in its own branch above, every other carrier
    // through the generic `admit_pp_mesh`).
    let pp_mesh = match (qwen4_pp, topology, carrier) {
        (Some(admitted), _, _) => Some(admitted),
        (None, EffectiveTopology::Pipeline(_), Some(carrier)) => {
            match caps.pp.map(|pp_caps| pp_caps.executor) {
                Some(crate::PpExecutor::Mesh {
                    numerical_policy,
                    first_band_min_layers,
                }) => {
                    let transport = parse_mesh_transport(
                        hipfire_config::developer_var(MESH_TRANSPORT_ENV)
                            .ok()
                            .as_deref(),
                    )
                    .map_err(|error| {
                        format!(
                            "{}: pipeline parallelism (topology.pp = {pp}): {error}",
                            carrier.name()
                        )
                    })?;
                    // No pre-side-effect byte-qualification evidence exists:
                    // `auto` resolves to host-mapped edges, a forced `peer`
                    // refuses.
                    Some(admit_pp_mesh(
                        carrier.name(),
                        numerical_policy,
                        pp,
                        carrier.pp_layer_count(&source)?,
                        &visible_device_ranks_with_hint(gpu_arch, pp, hints.rank_archs),
                        gpu_arch,
                        hipfire_runtime::config::get().emulate_gpus.is_some(),
                        transport,
                        &|_, _| false,
                        pp_layers_request().as_deref(),
                        first_band_min_layers,
                    )?)
                }
                _ => None,
            }
        }
        _ => None,
    };
    let (mesh, pp_bands, pp_layer_counts) = match pp_mesh {
        Some((mesh, bands)) => (mesh, Some(bands.placement), bands.explicit_counts),
        None => {
            let shape = mesh_shape;
            let binding = if hipfire_runtime::config::get().emulate_gpus.is_some() {
                RankBinding::Emulated
            } else {
                RankBinding::Visible
            };
            let visible =
                visible_device_ranks_with_hint(gpu_arch, shape.n_devices(), hints.rank_archs);
            let family = carrier.map_or_else(|| format!("arch{arch_id}"), |c| c.name().to_string());
            let mesh = admit_mesh(
                shape,
                &family,
                LEGACY_NUMERICAL_POLICY,
                &visible,
                binding,
                None,
            )?;
            // Legacy pipeline bands: `HIPFIRE_PP_LAYERS` is read here, once,
            // after every other admission verdict, and normalized through
            // `BandPlacement`.
            let (pp_bands, pp_layer_counts) = match (topology, carrier) {
                (EffectiveTopology::Pipeline(_), Some(carrier)) => {
                    let bands = normalize_pp_bands(
                        &mesh.mesh,
                        carrier.pp_layer_count(&source)?,
                        pp_layers_request().as_deref(),
                    )?;
                    (Some(bands.placement), bands.explicit_counts)
                }
                _ => (None, None),
            };
            (mesh, pp_bands, pp_layer_counts)
        }
    };
    Ok(SourceAdmission {
        source,
        arch_id,
        is_dir,
        has_vision,
        topology,
        kv_backend,
        kv_backend_reason,
        max_seq: effective_seq,
        sequence,
        sequence_reason,
        kv_backend_request: request,
        qwen_default_q8: hints.qwen_default_q8,
        kv_v,
        carrier,
        vision_path,
        vision_mode: vision_mode.to_string(),
        mesh,
        pp_bands,
        pp_layer_counts,
        batch_request: BatchLoadRequest::default(),
        ep_ar_wire: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #771: gfx1030 + qwen3.8 MQ4V2 (qt=44) + DFlash reached
    /// `gemm_mq4g256v2_batched_lmhead` at the first `spec_step`. The gate
    /// refuses at admission with an actionable message; every other arch /
    /// quant / non-DFlash combination is untouched.
    mod dflash_lm_head_refusal_771 {
        use super::*;

        #[test]
        fn gfx1030_mq4v2_refuses_with_actionable_message() {
            let msg = dflash_lm_head_refusal(Some(44), "gfx1030")
                .expect("qt=44 + DFlash on gfx1030 must refuse at admission");
            for needle in [
                "gfx1030",
                "quant_type=44",
                "MQ4G256V2",
                "batched lm_head admission",
                "unsupported",
                "speculation.dflash = off",
                "autoregressive",
            ] {
                assert!(
                    msg.to_lowercase().contains(&needle.to_lowercase()),
                    "refusal must mention {needle:?}: {msg}"
                );
            }
            // A generic non-WMMA x-batch fallback exists; the refusal is an
            // admission/validation boundary, not a missing-kernel claim.
            for banned in ["no batched", "missing", "no v2 source", "no kernel"] {
                assert!(
                    !msg.to_lowercase().contains(banned),
                    "refusal must not claim a missing kernel ({banned:?}): {msg}"
                );
            }
        }

        #[test]
        fn other_non_wmma_arches_refuse_v2_and_mq3_lm_heads() {
            for arch in ["gfx1030", "gfx1010", "gfx942", "gfx906"] {
                for qt in [17u8, 44, 47, 48, 49, 50] {
                    let msg = dflash_lm_head_refusal(Some(qt), arch)
                        .unwrap_or_else(|| panic!("qt={qt} on {arch} must refuse"));
                    assert!(msg.contains(arch), "{msg}");
                    assert!(msg.contains(&format!("quant_type={qt}")), "{msg}");
                }
            }
        }

        #[test]
        fn wmma_arches_keep_mq4v2_dflash() {
            for arch in [
                "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201",
            ] {
                for qt in [44u8, 47, 48, 49, 50, 17] {
                    assert_eq!(
                        dflash_lm_head_refusal(Some(qt), arch),
                        None,
                        "{arch} qt={qt}"
                    );
                }
            }
        }

        #[test]
        fn gfx1030_keeps_dflash_for_supported_lm_head_quants() {
            // Q8_0 (3), HFQ4G256 (6), MQ4G256 (13) lm_heads never reach a V2
            // batched lm_head kernel; they stay admitted on gfx1030.
            for qt in [3u8, 6, 13] {
                assert_eq!(dflash_lm_head_refusal(Some(qt), "gfx1030"), None, "qt={qt}");
            }
        }

        #[test]
        fn refusal_message_for_unknown_and_missing_lm_head() {
            let missing = dflash_lm_head_refusal(None, "gfx1030").expect("missing refuses");
            assert!(
                missing.contains("no lm_head/embed_tokens tensor"),
                "{missing}"
            );
            let other = dflash_lm_head_refusal(Some(45), "gfx1100").expect("qt45 refuses");
            assert!(
                other.contains("quant_type=45") && other.contains("gfx1100"),
                "{other}"
            );
        }
    }

    mod mesh_normalization {
        use super::*;
        use hipfire_runtime::mesh_placement::EdgeTransport;

        fn rank(ordinal: i32, pci: Option<&str>) -> AdmittedRank {
            AdmittedRank {
                logical: ordinal as usize,
                device_ordinal: ordinal,
                pci_bus_id: pci.map(str::to_string),
                arch: "gfx1100".to_string(),
            }
        }

        fn six() -> Vec<AdmittedRank> {
            (0..6)
                .map(|i| rank(i, Some(&format!("0000:{:02x}:00.0", i + 3))))
                .collect()
        }

        fn admit(
            pp: usize,
            tp: usize,
            ep: usize,
            visible: &[AdmittedRank],
            binding: RankBinding,
        ) -> Result<AdmittedMesh, String> {
            admit_mesh(
                normalize_mesh_shape(pp, tp, ep)?,
                "test",
                LEGACY_NUMERICAL_POLICY,
                visible,
                binding,
                None,
            )
        }

        #[test]
        fn single_is_the_identity_mesh() {
            let mesh = admit(1, 1, 1, &six(), RankBinding::Visible).unwrap();
            assert!(mesh.mesh.axes().is_empty());
            assert_eq!(mesh.mesh.n_devices(), 1);
            assert_eq!(mesh.ranks, vec![rank(0, Some("0000:03:00.0"))]);
            assert!(mesh.edges.is_empty());
            assert_eq!(mesh.numerical_policy, LEGACY_NUMERICAL_POLICY);
        }

        #[test]
        fn zero_degree_and_overflow_are_refused_not_clamped() {
            for (pp, tp, ep) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
                let err = normalize_mesh_shape(pp, tp, ep).unwrap_err();
                assert!(err.contains("mesh degree is zero"), "{err}");
            }
            assert!(normalize_mesh_shape(usize::MAX, 2, 1).is_err());
        }

        #[test]
        fn rectangular_shapes_drop_size_one_axes() {
            let mesh = normalize_mesh_shape(2, 3, 1).unwrap();
            assert_eq!(mesh.n_devices(), 6);
            assert_eq!(mesh.size_of(DimKind::Pp), 2);
            assert_eq!(mesh.size_of(DimKind::Tp), 3);
            assert_eq!(mesh.axes().len(), 2);
            let ep = normalize_mesh_shape(1, 1, 4).unwrap();
            assert_eq!(ep.size_of(DimKind::Ep), 4);
            assert_eq!(ep.axes().len(), 1);
        }

        #[test]
        fn visible_binding_keeps_rank_order_and_identity() {
            let mesh = admit(2, 1, 1, &six(), RankBinding::Visible).unwrap();
            let ordinals: Vec<_> = mesh.ranks.iter().map(|r| r.device_ordinal).collect();
            assert_eq!(ordinals, [0, 1]);
            assert_eq!(mesh.ranks[1].pci_bus_id.as_deref(), Some("0000:04:00.0"));
            assert_eq!(mesh.ranks[1].logical, 1);
        }

        #[test]
        fn pp6_output_card_last_rotates_complete_identity_records() {
            let mesh = admit(6, 1, 1, &six(), RankBinding::OutputCardLast).unwrap();
            let ordinals: Vec<_> = mesh.ranks.iter().map(|r| r.device_ordinal).collect();
            assert_eq!(ordinals, [1, 2, 3, 4, 5, 0]);
            let logical: Vec<_> = mesh.ranks.iter().map(|r| r.logical).collect();
            assert_eq!(logical, [0, 1, 2, 3, 4, 5]);
            assert_eq!(mesh.ranks[5].pci_bus_id.as_deref(), Some("0000:03:00.0"));
            assert_eq!(mesh.ranks[0].pci_bus_id.as_deref(), Some("0000:04:00.0"));
            // Only the first `needed` visible devices participate.
            let pp2 = admit(2, 1, 1, &six(), RankBinding::OutputCardLast).unwrap();
            let ordinals: Vec<_> = pp2.ranks.iter().map(|r| r.device_ordinal).collect();
            assert_eq!(ordinals, [1, 0]);
        }

        #[test]
        fn output_card_last_is_pure_pipeline_only() {
            let err = admit(2, 2, 1, &six(), RankBinding::OutputCardLast).unwrap_err();
            assert!(err.contains("pure pipeline"), "{err}");
        }

        #[test]
        fn too_few_duplicate_or_negative_devices_refuse() {
            let two = six()[..2].to_vec();
            assert!(admit(3, 1, 1, &two, RankBinding::Visible)
                .unwrap_err()
                .contains("needs 3 visible devices, 2 visible"));
            let dup_ordinal = vec![rank(0, None), rank(0, None)];
            assert!(admit(2, 1, 1, &dup_ordinal, RankBinding::Visible)
                .unwrap_err()
                .contains("duplicate ordinal"));
            let dup_pci = vec![rank(0, Some("0000:03:00.0")), rank(1, Some("0000:03:00.0"))];
            assert!(admit(2, 1, 1, &dup_pci, RankBinding::Visible)
                .unwrap_err()
                .contains("duplicate PCI"));
            let negative = vec![rank(-1, None), rank(1, None)];
            assert!(admit(2, 1, 1, &negative, RankBinding::Visible).is_err());
            assert!(admit(1, 1, 1, &[], RankBinding::Visible).is_err());
        }

        #[test]
        fn emulation_aliases_ranks_onto_the_visible_devices() {
            let two = six()[..2].to_vec();
            let mesh = admit(1, 1, 4, &two, RankBinding::Emulated).unwrap();
            let ordinals: Vec<_> = mesh.ranks.iter().map(|r| r.device_ordinal).collect();
            assert_eq!(ordinals, [0, 1, 0, 1]);
            let logical: Vec<_> = mesh.ranks.iter().map(|r| r.logical).collect();
            assert_eq!(logical, [0, 1, 2, 3]);
            assert!(admit(1, 1, 2, &[], RankBinding::Emulated).is_err());
        }

        #[test]
        fn edges_follow_pp_adjacency_and_the_policy() {
            let shape = || normalize_mesh_shape(3, 1, 1).unwrap();
            let all_peer = |_: usize, _: usize| true;
            let only_first = |src: usize, dst: usize| (src, dst) == (0, 1);
            let go = |policy, qualified: &dyn Fn(usize, usize) -> bool| {
                admit_mesh(
                    shape(),
                    "test",
                    "p",
                    &six(),
                    RankBinding::Visible,
                    Some(EdgeAdmission {
                        policy,
                        qualified_peer: qualified,
                    }),
                )
            };
            let host = go(EdgeTransportPolicy::Host, &all_peer).unwrap();
            assert_eq!(
                host.edges
                    .iter()
                    .map(|e| (e.src, e.dst))
                    .collect::<Vec<_>>(),
                [(0, 1), (1, 2)]
            );
            assert!(host
                .edges
                .iter()
                .all(|e| e.transport == EdgeTransport::HostMapped));
            let auto = go(EdgeTransportPolicy::Auto, &only_first).unwrap();
            assert_eq!(auto.edges[0].transport, EdgeTransport::Peer);
            assert_eq!(auto.edges[1].transport, EdgeTransport::HostMapped);
            assert!(go(EdgeTransportPolicy::Peer, &only_first).is_err());
            assert!(go(EdgeTransportPolicy::Peer, &all_peer).is_ok());
        }

        #[test]
        fn composed_pp_tp_edges_keep_tp_coordinates() {
            // [pp, tp] row-major: device = pp * 2 + tp.
            let mesh = normalize_mesh_shape(2, 2, 1).unwrap();
            assert_eq!(pp_edges(&mesh).unwrap(), [(0, 2), (1, 3)]);
            assert!(pp_edges(&normalize_mesh_shape(1, 1, 4).unwrap())
                .unwrap()
                .is_empty());
        }

        #[test]
        fn visible_ranks_carry_physical_pci_identity() {
            use hipfire_config::devices::{GpuDevice, PciBdf};
            let devices = [GpuDevice {
                index: 4,
                rocr_index: 2,
                node: 7,
                arch: "gfx1201".to_string(),
                unique_id: None,
                bdf: PciBdf {
                    domain: 0,
                    bus: 0x44,
                    device: 0,
                    function: 0,
                },
            }];
            let ranks = visible_ranks(&devices);
            assert_eq!(ranks.len(), 1);
            assert_eq!(ranks[0].device_ordinal, 0);
            assert_eq!(ranks[0].pci_bus_id.as_deref(), Some("0000:44:00.0"));
            assert_eq!(ranks[0].arch, "gfx1201");
        }

        fn pp_mesh(pp: usize) -> DeviceMesh {
            normalize_mesh_shape(pp, 1, 1).unwrap()
        }

        fn counts(bands: &PpBands) -> Vec<usize> {
            (0..bands.placement.stages())
                .map(|s| bands.placement.band(s).len())
                .collect()
        }

        #[test]
        fn unset_pp_layers_is_the_historical_uniform_split() {
            let bands = normalize_pp_bands(&pp_mesh(3), 10, None).unwrap();
            assert_eq!(bands.explicit_counts, None);
            assert_eq!(counts(&bands), [4, 3, 3]);
            assert_eq!(
                normalize_pp_bands(&pp_mesh(3), 2, None).unwrap_err(),
                "load refused: pp=3 exceeds n_layers (2) — each GPU needs at least one model layer, so lower topology.pp to at most 2"
            );
        }

        #[test]
        fn explicit_pp_layers_normalize_through_the_band_placement() {
            let mesh = pp_mesh(6);
            let bands = normalize_pp_bands(&mesh, 48, Some("9,8,8,8,8,7")).unwrap();
            assert_eq!(bands.explicit_counts, Some(vec![9, 8, 8, 8, 8, 7]));
            assert_eq!(bands.placement.band(0), 0..9);
            assert_eq!(bands.placement.band(5), 41..48);
            assert_eq!(bands.placement.stage_of_layer(9), 1);
            bands.placement.validate_for(&mesh, 48).unwrap();
            // Stale placement: another mesh (new epoch) is refused.
            assert!(bands.placement.validate_for(&pp_mesh(6), 48).is_err());
            let spaced = normalize_pp_bands(&pp_mesh(2), 32, Some("16, 16")).unwrap();
            assert_eq!(counts(&spaced), [16, 16]);
            // The first-band PLE minimum is enforced on the placement value.
            assert!(bands.placement.clone().with_first_band_min(9).is_ok());
            assert!(bands.placement.with_first_band_min(10).is_err());
        }

        #[test]
        fn pp_layers_refusals_keep_their_exact_text() {
            let mesh = pp_mesh(2);
            let err = |spec| normalize_pp_bands(&mesh, 32, Some(spec)).unwrap_err();
            assert!(err("a,b").starts_with("HIPFIRE_PP_LAYERS parse: "));
            assert_eq!(err("32"), "HIPFIRE_PP_LAYERS has 1 entries, expected pp=2");
            assert_eq!(err("16,15"), "HIPFIRE_PP_LAYERS sum=31 != n_layers=32");
            assert_eq!(
                err("0,32"),
                "load refused: every pipeline stage needs at least one layer, but a stage was given zero"
            );
            assert_eq!(
                err("18446744073709551615,2"),
                "HIPFIRE_PP_LAYERS sum=18446744073709551615 != n_layers=32"
            );
        }
    }

    /// The load path never derives a missing q4 sidecar: a `q4` request with
    /// the q4 rows absent from the selected path and its canonical target is
    /// an error naming both locations and both remedies, and nothing is
    /// written next to either.
    #[cfg(unix)]
    #[test]
    fn qwen4_ple_load_path_refuses_instead_of_deriving_a_missing_q4() {
        use hipfire_config::memory::PleFormatRequest;
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqFile, HfqMemTensor};

        let root = std::env::temp_dir().join(format!(
            "hipfire-loader-ple-no-derive-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let store = root.join("store");
        let models = root.join("models");
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&models).unwrap();
        let target = store.join("flash-next.mq4-xts");
        let marker = format!(
            "{{\"{}\":{{\"version\":1}}}}",
            hipfire_runtime::ple_sidecar::PLE_BASE_MARKER_KEY
        );
        let tensor = HfqMemTensor {
            name: "model.language_model.layers.1.ple.ple_embedding.layer_multipliers".into(),
            quant_type: 54,
            shape: vec![3],
            group_size: 0,
            data: (0u8..24).collect(),
        };
        write_hfqm_package_mem(&target, 16, &marker, &[tensor]).unwrap();
        let link = models.join("flash-next.mq4-xts");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let mut hfq = HfqFile::open(&link).unwrap();
        let link_str = link.to_str().unwrap();
        for request in [PleFormatRequest::Q4, PleFormatRequest::Q8] {
            let error = resolve_qwen4_ple_rows_requested(&mut hfq, link_str, request, "gfx1151")
                .unwrap_err();
            let selected = format!("{}.ple-", link.display());
            let canonical = format!("{}.ple-", std::fs::canonicalize(&link).unwrap().display());
            assert!(
                error.contains(&selected) && error.contains(&canonical),
                "{error}"
            );
            assert!(error.contains("hipfire pull"), "{error}");
        }
        let error =
            resolve_qwen4_ple_rows_requested(&mut hfq, link_str, PleFormatRequest::Q4, "gfx1151")
                .unwrap_err();
        assert!(error.contains("hipfire ple derive --format q4"), "{error}");
        assert!(hfq.ple_rows().is_none());
        for dir in [&store, &models] {
            let written: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            assert_eq!(written.len(), 1, "{dir:?}: {written:?}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gfx1100_qwen35_vmm_admits_fwht_split_matrix_only_on_tp1() {
        for mode in ["fwht2", "fwht3", "fwht4"] {
            assert!(qwen35_gfx11_vmm_supported(
                "gfx1100", 5, 1, mode, None, None
            ));
            assert!(qwen35_gfx11_vmm_supported(
                "gfx1100", 6, 1, mode, None, None
            ));
            assert!(!qwen35_gfx11_vmm_supported(
                "gfx1100", 5, 2, mode, None, None
            ));
        }
        for k in ["fwht2", "fwht3", "fwht4"] {
            for v in ["lloyd2", "lloyd3", "lloyd4"] {
                assert!(qwen35_gfx11_vmm_supported(
                    "gfx1100",
                    5,
                    1,
                    k,
                    None,
                    Some(v)
                ));
            }
        }
        for k in ["legacy-asym2", "legacy-asym3", "legacy-asym4"] {
            for v in ["q8", "lloyd3"] {
                assert!(!qwen35_gfx11_vmm_supported(
                    "gfx1100",
                    5,
                    1,
                    k,
                    None,
                    Some(v)
                ));
            }
        }
        assert!(qwen35_gfx11_vmm_supported(
            "gfx1100",
            5,
            1,
            "q8",
            Some("fwht3"),
            Some("q8")
        ));
    }

    #[test]
    fn gfx11_qwen35_vmm_preserves_q8_matrix_and_other_refusals() {
        for arch in ["gfx1100", "gfx1151"] {
            for arch_id in [5, 6] {
                assert!(qwen35_gfx11_vmm_supported(
                    arch, arch_id, 2, "q8", None, None
                ));
            }
        }
        assert!(!qwen35_gfx11_vmm_supported(
            "gfx1100",
            5,
            1,
            "q8",
            None,
            Some("lloyd3")
        ));
        assert!(!qwen35_gfx11_vmm_supported(
            "gfx1151", 5, 1, "fwht3", None, None
        ));
        assert!(!qwen35_gfx11_vmm_supported(
            "gfx1100", 9, 1, "fwht3", None, None
        ));
        assert!(qwen35_gfx11_vmm_supported(
            "gfx1100", 5, 1, "fwht4", None, None
        ));
    }

    #[test]
    fn gfx1151_fwht_k_override_predicate_is_scoped() {
        let refuses = qwen35_gfx1151_fwht_k_override;
        for mode in ["", "auto", "q8", " q8 "] {
            for k in ["fwht2", "fwht3", "fwht4", " fwht3 "] {
                for arch_id in [5, 6] {
                    assert!(refuses("gfx1151", arch_id, mode, Some(k)));
                    for arch in ["gfx1100", "gfx1201", "gfx1030"] {
                        assert!(!refuses(arch, arch_id, mode, Some(k)));
                    }
                }
                assert!(!refuses("gfx1151", 9, mode, Some(k)));
            }
            for k in [
                None,
                Some(""),
                Some(" "),
                Some("q8"),
                // Names removed in 0.5.0 never parse as an FWHT override; the
                // load request is rejected at name parsing instead.
                Some("asym3"),
                Some("turbo3"),
                Some("legacy-asym3"),
                Some("fwht5"),
            ] {
                for arch in ["gfx1100", "gfx1151", "gfx1201"] {
                    assert!(!refuses(arch, 5, mode, k));
                }
            }
        }
        for mode in ["fwht2", "fwht3", "fwht4", "fp8", "bf16"] {
            assert!(!refuses("gfx1151", 5, mode, Some("fwht3")));
        }
    }
    fn admit_source(
        path: &str,
        tp: usize,
        pp: usize,
        raw: Option<&str>,
        draft: Option<&str>,
        arch: &str,
        vision: Option<&str>,
        vision_mode: &str,
        head: Option<&str>,
        max_seq: usize,
    ) -> Result<SourceAdmission, String> {
        super::admit_source(
            path,
            tp,
            pp,
            KvBackendRequest::from_override(raw)?,
            draft,
            arch,
            vision,
            vision_mode,
            head,
            max_seq,
            KvBackendHints::without_device(),
        )
    }

    #[test]
    fn lfm3_qt44_refused_in_admission_on_wave64_only() {
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};

        let path = std::env::temp_dir().join(format!("hipfire-lfm3-{}.hfq", std::process::id()));
        let tensor = |name: &str, quant_type, bytes| HfqMemTensor {
            name: name.into(),
            quant_type,
            shape: vec![1, 256],
            group_size: 0,
            data: vec![0; bytes],
        };
        let tensors = [
            tensor("model.embed_tokens.weight", 1, 512),
            tensor("model.layers.0.conv.in_proj.weight", 44, 136),
        ];
        write_hfqm_package_mem(&path, 26, "{}", &tensors).unwrap();
        let admit = |arch| {
            admit_source(
                path.to_str().unwrap(),
                1,
                1,
                None,
                None,
                arch,
                None,
                "off",
                None,
                1024,
            )
            .map(|_| ())
        };
        let wave64 = admit("gfx906");
        let wave32 = admit("gfx1151");
        std::fs::remove_file(path).unwrap();

        let err = wave64.expect_err("gfx906 must refuse qt44");
        assert!(
            err.contains("LFM3 on gfx906") && err.contains("quant_type 44"),
            "{err}"
        );
        if let Err(err) = wave32 {
            assert!(!err.contains("wave64"), "{err}");
        }
    }

    /// Every Qwen3.5-family HF config embeds `vision_config` even for text-only
    /// quantized artifacts (the 27B/A3B production files all do). The tower
    /// tensor decides; config markers alone classify as the text backbone,
    /// never refuse. This is the contract from remediation `179a20d7f`.
    #[test]
    fn qwen35_config_marker_without_tower_is_text() {
        assert_eq!(classify_vision(5, false, true).unwrap(), false); // dense
        assert_eq!(classify_vision(6, false, true).unwrap(), false); // MoE
    }

    #[test]
    fn qwen35_tower_tensor_decides_vl() {
        assert_eq!(classify_vision(5, true, false).unwrap(), true);
        assert_eq!(classify_vision(6, true, false).unwrap(), true);
    }

    #[test]
    fn lfm2_tower_without_config_refuses() {
        assert!(classify_vision(11, true, false).is_err());
    }

    #[test]
    fn lfm2_config_without_tower_is_text() {
        assert_eq!(classify_vision(11, false, true).unwrap(), false);
    }

    #[test]
    fn non_vision_archs_are_never_vl() {
        for arch in [0u32, 1, 7, 9, 10, 22] {
            assert_eq!(classify_vision(arch, true, true).unwrap(), false);
        }
    }

    #[test]
    fn qwen4_conditional_generation_without_vision_is_text_capable() {
        assert_eq!(classify_vision(QWEN4_ARCH_ID, false, true).unwrap(), false);
        assert!(classify_vision(QWEN4_ARCH_ID, true, false).is_err());
    }

    #[test]
    fn qwen4_native_mtp_is_default_on_and_yields_to_retained_redline() {
        let with = |mtp| SpecLoadCfg {
            mtp,
            ..SpecLoadCfg::default()
        };
        use hipfire_arch_qwen4::config::Qwen4Profile::{FlashNext, Moe35bA3b};
        let sku = Some(hipfire_runtime::route_sku::RouteSku::Mq4r);
        let routed =
            |mtp, gpu_arch: &str, route| qwen4_native_mtp_routed(mtp, gpu_arch, route, &FlashNext);
        assert_eq!(routed(None, "gfx1151", None), Ok(true));
        assert_eq!(routed(Some(false), "gfx1151", None), Ok(false));
        assert_eq!(routed(Some(true), "gfx1151", None), Ok(true));
        let moe = |mtp| qwen4_native_mtp_routed(mtp, "gfx1151", sku, &Moe35bA3b);
        assert_eq!(moe(None), Ok(false));
        assert!(moe(Some(true)).is_err());
        assert_eq!(moe(Some(false)), Ok(false));
        assert_eq!(
            qwen4_native_mtp_routed(None, "gfx1151", None, &Moe35bA3b),
            Ok(true)
        );
        assert_eq!(routed(None, "gfx1201", sku), Ok(false));
        assert!(routed(Some(true), "gfx1201", sku).is_err());
        // gfx1100 never retains Qwen4 (HIPF-254): the head stays on. On
        // gfx1151 the head shares the one-row AR tape, so an MQ4R load keeps
        // MTP like any other load (HIPF-1142): `auto` and `on` attach it.
        assert_eq!(routed(None, "gfx1100", sku), Ok(true));
        assert_eq!(routed(None, "gfx1151", sku), Ok(true));
        assert_eq!(routed(Some(true), "gfx1151", sku), Ok(true));
        assert_eq!(routed(Some(false), "gfx1151", sku), Ok(false));
        // Off the retained-default GPUs the SKU does not claim the load.
        assert_eq!(routed(None, "gfx1030", sku), Ok(true));
        assert_eq!(routed(None, "gfx1201", None), Ok(true));
        // Expert parallelism attaches the head only on an explicit `on`:
        // `auto`/off stay AR.
        for ep in [2, 4] {
            assert!(!qwen4_mtp_requested(with(None), 1, ep));
            assert!(!qwen4_mtp_requested(with(Some(false)), 1, ep));
            assert!(qwen4_mtp_requested(with(Some(true)), 1, ep));
        }
    }

    #[test]
    fn qwen4_request_admission_matrix_covers_ep_pp_tp() {
        use hipfire_arch_qwen4::EffectiveMesh;
        let admit = |pp, tp, ep, mtp| {
            qwen4_request_admission(EffectiveMesh::new(pp, tp, ep), InputModality::Text, mtp)
        };
        for ep in 1..=8 {
            assert_eq!(admit(1, 1, ep, false), Ok(()), "ep {ep}");
        }
        assert_eq!(admit(1, 1, 1, true), Ok(()));
        for ep in [0, 9, 16] {
            assert!(
                admit(1, 1, ep, false)
                    .unwrap_err()
                    .contains("topology.ep from 1 to 8"),
                "ep {ep}"
            );
        }
        for pp in 2..=8 {
            assert_eq!(admit(pp, 1, 1, false), Ok(()), "pp {pp}");
            // Native MTP is admitted on the mesh (the output band owns the head).
            assert_eq!(admit(pp, 1, 1, true), Ok(()), "pp {pp}");
        }
        for (pp, tp, ep) in [(1, 2, 1), (2, 1, 2), (1, 2, 4), (2, 2, 1), (9, 1, 1)] {
            assert!(admit(pp, tp, ep, false).is_err(), "pp {pp} tp {tp} ep {ep}");
        }
        for ep in 2..=8 {
            assert_eq!(admit(1, 1, ep, true), Ok(()), "ep {ep}");
        }
    }

    #[test]
    fn qwen4_ep_geometry_refusal_names_the_missing_requirement() {
        assert_eq!(
            qwen4_ep_geometry_refusal(1, 1, 1, "gfx1030", &[], Some(1), false),
            None
        );
        assert_eq!(
            qwen4_ep_geometry_refusal(4, 1, 1, "gfx1201", &[], Some(4), false),
            None
        );
        assert_eq!(
            qwen4_ep_geometry_refusal(6, 1, 1, "gfx1100", &[], Some(6), false),
            None
        );
        assert_eq!(
            qwen4_ep_geometry_refusal(8, 1, 1, "gfx1100", &[], Some(8), false),
            None
        );
        assert_eq!(
            qwen4_ep_geometry_refusal(2, 1, 1, "gfx1201", &[], None, false),
            None
        );
        let arch = qwen4_ep_geometry_refusal(4, 1, 1, "gfx1151", &[], Some(4), false).unwrap();
        assert!(
            arch.contains("gfx1100 or gfx1201") && arch.contains("expert parallelism"),
            "{arch}"
        );
        let count = qwen4_ep_geometry_refusal(4, 1, 1, "gfx1201", &[], Some(2), false).unwrap();
        assert!(
            count.contains("4 visible devices") && count.contains("2 visible"),
            "{count}"
        );
        assert!(qwen4_ep_geometry_refusal(2, 2, 1, "gfx1201", &[], Some(2), false).is_some());
        assert!(qwen4_ep_geometry_refusal(2, 1, 2, "gfx1201", &[], Some(2), false).is_some());
        // Emulation needs one physical device, not one per rank.
        assert_eq!(
            qwen4_ep_geometry_refusal(6, 1, 1, "gfx1100", &[], Some(1), true),
            None
        );
        assert!(qwen4_ep_geometry_refusal(6, 1, 1, "gfx1100", &[], Some(0), true).is_some());
        assert!(qwen4_ep_geometry_refusal(6, 1, 1, "gfx1030", &[], Some(1), true).is_some());
        // gfx1151 runs logical ranks under emulation only.
        assert_eq!(
            qwen4_ep_geometry_refusal(4, 1, 1, "gfx1151", &[], Some(1), true),
            None
        );
        assert!(qwen4_ep_geometry_refusal(
            4,
            1,
            1,
            "gfx1151",
            &["gfx1151", "gfx906"],
            Some(2),
            true
        )
        .is_some_and(|e| e.contains("rank 1 is gfx906")));
    }

    #[test]
    fn qwen4_ep_rank_devices_maps_physical_and_aliased_ranks() {
        // Physical mode: rank r is device r, and every rank needs its own device.
        assert_eq!(qwen4_ep_rank_devices(4, 4, false), Ok(vec![0, 1, 2, 3]));
        assert_eq!(qwen4_ep_rank_devices(2, 8, false), Ok(vec![0, 1]));
        let short = qwen4_ep_rank_devices(6, 4, false).unwrap_err();
        assert!(
            short.contains("6 visible devices") && short.contains("4 visible"),
            "{short}"
        );
        // Emulation: rank r -> physical device r % count.
        assert_eq!(qwen4_ep_rank_devices(2, 1, true), Ok(vec![0, 0]));
        assert_eq!(qwen4_ep_rank_devices(3, 1, true), Ok(vec![0, 0, 0]));
        assert_eq!(qwen4_ep_rank_devices(6, 1, true), Ok(vec![0; 6]));
        assert_eq!(
            qwen4_ep_rank_devices(6, 4, true),
            Ok(vec![0, 1, 2, 3, 0, 1])
        );
        assert_eq!(
            qwen4_ep_rank_devices(8, 4, true),
            Ok(vec![0, 1, 2, 3, 0, 1, 2, 3])
        );
        assert!(qwen4_ep_rank_devices(6, 0, true).is_err());
    }

    #[test]
    fn qwen4_ep_device_refusal_checks_arch_count_and_every_directed_pair() {
        let homogeneous = |arch: &str, n: usize| vec![arch.to_string(); n];
        let ranks = |n: i32| (0..n).collect::<Vec<i32>>();
        let all = |_: usize, _: usize| Ok(true);
        // Homogeneous gfx1201 and gfx1100 sets are admitted at every degree.
        for arch in ["gfx1201", "gfx1100"] {
            for ep in 2..=8usize {
                assert_eq!(
                    qwen4_ep_device_refusal(
                        ep,
                        &ranks(ep as i32),
                        &homogeneous(arch, ep),
                        false,
                        all
                    ),
                    Ok(()),
                    "{arch} ep {ep}"
                );
            }
        }
        assert_eq!(
            qwen4_ep_device_refusal(2, &ranks(2), &homogeneous("gfx1201", 4), false, all),
            Ok(())
        );
        // Too few devices.
        assert!(
            qwen4_ep_device_refusal(4, &ranks(4), &homogeneous("gfx1201", 3), false, all)
                .unwrap_err()
                .contains("3 visible")
        );
        // A different admitted arch on rank 2 refuses (mixed) and names the ranks.
        let mut mixed = homogeneous("gfx1201", 4);
        mixed[2] = "gfx1100".to_string();
        let error = qwen4_ep_device_refusal(4, &ranks(4), &mixed, false, all).unwrap_err();
        assert!(
            error.contains("same architecture")
                && error.contains("rank 2")
                && error.contains("gfx1100"),
            "{error}"
        );
        // An unadmitted arch refuses even when homogeneous.
        for arch in ["gfx1151", "gfx1030", "gfx942", ""] {
            let error = qwen4_ep_device_refusal(2, &ranks(2), &homogeneous(arch, 2), false, all)
                .unwrap_err();
            assert!(
                error.contains("gfx1100 or gfx1201") && error.contains("rank 0"),
                "{arch}: {error}"
            );
        }
        // An arch beyond the rank count is not part of the mesh.
        assert_eq!(
            qwen4_ep_device_refusal(2, &ranks(2), &mixed, false, all),
            Ok(())
        );
        // Every directed pair is probed; one missing direction refuses.
        let mut probed = Vec::new();
        qwen4_ep_device_refusal(4, &ranks(4), &homogeneous("gfx1201", 4), false, |a, b| {
            probed.push((a, b));
            Ok(true)
        })
        .unwrap();
        assert_eq!(probed.len(), 12);
        let error =
            qwen4_ep_device_refusal(4, &ranks(4), &homogeneous("gfx1201", 4), false, |a, b| {
                Ok(!(a == 3 && b == 1))
            })
            .unwrap_err();
        assert!(error.contains("device 3 cannot access device 1"), "{error}");
        // A failed query is an error, not "no peer".
        assert!(qwen4_ep_device_refusal(
            2,
            &ranks(2),
            &homogeneous("gfx1201", 2),
            false,
            |_, _| Err("hip".to_string())
        )
        .unwrap_err()
        .contains("hip"));
        // Aliased ranks (emulation): same-device pairs are never probed and a
        // single physical device needs no peer access at all.
        let one = homogeneous("gfx1100", 1);
        let mut probes = 0;
        assert_eq!(
            qwen4_ep_device_refusal(6, &[0; 6], &one, true, |_, _| {
                probes += 1;
                Ok(false)
            }),
            Ok(())
        );
        assert_eq!(probes, 0);
        // Four physical devices under six ranks: only distinct physical pairs
        // are probed, once each.
        let mut pairs = Vec::new();
        qwen4_ep_device_refusal(
            6,
            &[0, 1, 2, 3, 0, 1],
            &homogeneous("gfx1100", 4),
            true,
            |a, b| {
                pairs.push((a, b));
                Ok(true)
            },
        )
        .unwrap();
        assert_eq!(pairs.len(), 12);
        // Aliased devices are still arch-checked; gfx1151 is admitted only aliased.
        assert!(
            qwen4_ep_device_refusal(6, &[0; 6], &homogeneous("gfx1030", 1), true, all).is_err()
        );
        assert_eq!(
            qwen4_ep_device_refusal(6, &[0; 6], &homogeneous("gfx1151", 1), true, all),
            Ok(())
        );
    }

    #[test]
    fn effective_ep_is_one_for_other_archs() {
        assert_eq!(effective_ep(5), 1);
        assert_eq!(effective_ep(9), 1);
    }

    #[test]
    fn qwen4_host_mapped_experts_make_native_mtp_opt_in() {
        let with = |mtp| SpecLoadCfg {
            mtp,
            ..SpecLoadCfg::default()
        };
        // Device-resident experts: the admitted head stays on under `auto`.
        assert!(qwen4_mtp_with_host_mapped_experts(with(None), "gfx1100", 0));
        // Host-mapped experts: `auto` keeps AR off gfx1100/gfx1201, an explicit `on`
        // keeps MTP everywhere, and gfx1100/gfx1201 keep the head under `auto`.
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(None),
            "gfx1100",
            21
        ));
        assert!(!qwen4_mtp_with_host_mapped_experts(
            with(None),
            "gfx1151",
            21
        ));
        assert!(!qwen4_mtp_with_host_mapped_experts(
            with(Some(false)),
            "gfx1100",
            21
        ));
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(Some(true)),
            "gfx1100",
            21
        ));
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(None),
            "gfx1201",
            21
        ));
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(Some(true)),
            "gfx1201",
            21
        ));
    }

    #[test]
    fn qwen4_head_free_profile_turns_auto_mtp_off_and_refuses_an_explicit_request() {
        // A profile with the head (and a declared floor) keeps the policy decision.
        assert_eq!(
            qwen4_native_mtp_for_head(true, None, true, "p", true),
            Ok(true)
        );
        assert_eq!(
            qwen4_native_mtp_for_head(false, Some(false), true, "p", true),
            Ok(false)
        );
        assert_eq!(
            qwen4_native_mtp_for_head(true, Some(true), true, "p", true),
            Ok(true)
        );
        // No head: auto and `off` resolve to AR, `--spec mtp` is refused.
        assert_eq!(
            qwen4_native_mtp_for_head(true, None, false, "p", true),
            Ok(false)
        );
        assert_eq!(
            qwen4_native_mtp_for_head(false, Some(false), false, "p", true),
            Ok(false)
        );
        let error =
            qwen4_native_mtp_for_head(true, Some(true), false, "tiny-dense", true).unwrap_err();
        assert!(
            error.contains("--spec mtp")
                && error.contains("tiny-dense")
                && error.contains("no MTP head"),
            "{error}"
        );
    }

    #[test]
    fn qwen4_35b_head_arms_auto_only_where_its_floor_was_measured_and_flash_next_is_unchanged() {
        use hipfire_arch_qwen4::config::{Qwen4Profile, QWEN4_35B_MTP_FLOOR_ARCHS};
        let decide = |profile: &Qwen4Profile, arch: &str, native: bool, spec_mtp: Option<bool>| {
            qwen4_native_mtp_for_head(
                native,
                spec_mtp,
                true,
                profile.id(),
                profile.mtp_measured_ar_floor(arch),
            )
        };
        let gpus = ["gfx1201", "gfx1151", "gfx1100", "gfx942"];
        // Flash-Next: the producer's declaration on every GPU, `auto` arms the head.
        for profile in [
            Qwen4Profile::FlashNext,
            Qwen4Profile::FlashNextArOnly,
            Qwen4Profile::FlashNextStockMtp,
        ] {
            for arch in gpus {
                assert!(profile.mtp_measured_ar_floor(arch), "{arch}");
                assert_eq!(decide(&profile, arch, true, None), Ok(true), "{arch}");
                assert_eq!(decide(&profile, arch, true, Some(true)), Ok(true));
                assert_eq!(decide(&profile, arch, false, Some(false)), Ok(false));
            }
        }
        // Qwen4-35B-A3B: the artifact carries the head, `auto` arms it on the GPUs
        // its floor was measured on and keeps plain AR everywhere else.
        let moe = Qwen4Profile::Moe35bA3b;
        assert_eq!(QWEN4_35B_MTP_FLOOR_ARCHS, ["gfx1201", "gfx1151", "gfx1100"]);
        for arch in gpus {
            let measured = QWEN4_35B_MTP_FLOOR_ARCHS.contains(&arch);
            assert_eq!(moe.mtp_measured_ar_floor(arch), measured, "{arch}");
            assert_eq!(decide(&moe, arch, true, None), Ok(measured), "{arch}");
            // An explicit request ignores the floor; off and an AR-only policy
            // verdict (retained route, EP/PP topology) stay AR.
            assert_eq!(decide(&moe, arch, true, Some(true)), Ok(true), "{arch}");
            assert_eq!(decide(&moe, arch, false, Some(false)), Ok(false), "{arch}");
            assert_eq!(decide(&moe, arch, false, None), Ok(false), "{arch}");
        }
    }

    #[test]
    fn qwen4_developer_profiles_refuse_explicit_sidecar_and_hot_store_requests() {
        use hipfire_config::memory::{PleFormatRequest, PleHotStoreBudget};
        // Flash-Next is never touched by the developer policy.
        for format in [
            PleFormatRequest::Auto,
            PleFormatRequest::Q4,
            PleFormatRequest::Q8,
        ] {
            for hot in [
                PleHotStoreBudget::Auto,
                PleHotStoreBudget::Bytes(0),
                PleHotStoreBudget::Bytes(1 << 30),
            ] {
                assert_eq!(
                    qwen4_developer_ple_policy(true, false, "fn", format, hot),
                    Ok(None)
                );
            }
        }
        // A developer profile: defaults pass, `auto` hot store is skipped with
        // a note, explicit sidecar/hot requests are refused.
        let dev = |format, hot| qwen4_developer_ple_policy(false, false, "tiny-dense", format, hot);
        assert_eq!(
            dev(PleFormatRequest::Auto, PleHotStoreBudget::Bytes(0)),
            Ok(None)
        );
        let note = dev(PleFormatRequest::Auto, PleHotStoreBudget::Auto)
            .unwrap()
            .expect("note");
        assert!(
            note.contains("tiny-dense") && note.contains("off"),
            "{note}"
        );
        for format in [PleFormatRequest::Q4, PleFormatRequest::Q8] {
            let error = dev(format, PleHotStoreBudget::Bytes(0)).unwrap_err();
            assert!(
                error.contains("memory.ple_format") && error.contains("tiny-dense"),
                "{error}"
            );
        }
        let error = dev(PleFormatRequest::Auto, PleHotStoreBudget::Bytes(4096)).unwrap_err();
        assert!(
            error.contains("memory.ple_hot_store_bytes") && error.contains("tiny-dense"),
            "{error}"
        );
    }

    #[test]
    fn qwen4_35b_accepts_explicit_ple_format_but_refuses_a_hot_store() {
        use hipfire_config::memory::{PleFormatRequest, PleHotStoreBudget};
        let moe =
            |format, hot| qwen4_developer_ple_policy(false, true, "qwen4-35b-a3b", format, hot);
        for format in [
            PleFormatRequest::Auto,
            PleFormatRequest::Q4,
            PleFormatRequest::Q8,
        ] {
            assert_eq!(moe(format, PleHotStoreBudget::Bytes(0)), Ok(None));
            let note = moe(format, PleHotStoreBudget::Auto)
                .unwrap()
                .expect("the auto hot store is skipped with a note");
            assert!(note.contains("off"), "{note}");
            let error = moe(format, PleHotStoreBudget::Bytes(4096)).unwrap_err();
            assert!(error.contains("memory.ple_hot_store_bytes"), "{error}");
        }
    }

    /// `auto` on the 35B is the embedded q8 rows on every arch, even where
    /// `auto` resolves q4 for Flash-Next (gfx1151) and a `.ple-q4` sits beside
    /// the file.
    #[cfg(unix)]
    #[test]
    fn qwen4_35b_auto_ple_rows_are_embedded_q8_whatever_sits_beside_the_file() {
        use hipfire_config::memory::PleFormatRequest;
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqFile, HfqMemTensor};
        let metadata =
            include_str!("../../hipfire-arch-qwen4/tests/fixtures/qwen4_35b_a3b_config.json");
        // The shared rule: the 35B's auto is q8; an explicit request is untouched.
        assert_eq!(
            hipfire_arch_qwen4::artifact::effective_ple_format_request(
                metadata,
                PleFormatRequest::Auto
            ),
            PleFormatRequest::Q8
        );
        assert_eq!(
            hipfire_arch_qwen4::artifact::effective_ple_format_request(
                metadata,
                PleFormatRequest::Q4
            ),
            PleFormatRequest::Q4
        );
        let root = std::env::temp_dir().join(format!(
            "hipfire-loader-ple-35b-auto-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("moe.mq4-xts");
        let tensor = HfqMemTensor {
            name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
                .into(),
            quant_type: 54,
            shape: vec![3],
            group_size: 0,
            data: (0u8..24).collect(),
        };
        write_hfqm_package_mem(&model, QWEN4_ARCH_ID, &metadata, &[tensor]).unwrap();
        // A q4 file beside the model that auto must ignore.
        std::fs::write(root.join("moe.mq4-xts.ple-q4"), b"not a sidecar").unwrap();
        let mut hfq = HfqFile::open(&model).unwrap();
        let path = model.to_str().unwrap();
        for arch in ["gfx1151", "gfx1201", "gfx1100"] {
            let choice =
                resolve_qwen4_ple_rows_requested(&mut hfq, path, PleFormatRequest::Auto, arch)
                    .unwrap()
                    .expect("a PLE-bearing base resolves");
            assert_eq!(choice.format.name(), "q8", "{arch}");
            assert!(
                matches!(
                    choice.origin,
                    hipfire_runtime::ple_sidecar::PleRowsOrigin::Embedded
                ),
                "{arch}"
            );
            assert!(hfq.ple_rows().is_none(), "{arch}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    mod qwen4_source_option_admission {
        use super::super::*;
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};

        fn write_probe(name: &str) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "hipfire-qwen4-admit-{}-{}",
                std::process::id(),
                name
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("{name}.hfq"));
            write_hfqm_package_mem(
                &path,
                QWEN4_ARCH_ID,
                "{}",
                &[HfqMemTensor {
                    name: "model.embed_tokens.weight".into(),
                    quant_type: 1,
                    shape: vec![4, 4],
                    group_size: 0,
                    data: vec![0u8; 32],
                }],
            )
            .unwrap();
            path
        }

        fn cleanup(path: &std::path::Path) {
            let _ = std::fs::remove_file(path);
            let _ = std::fs::remove_dir(path.parent().unwrap());
        }

        fn admit(
            path: &std::path::Path,
            spec: SpecLoadCfg,
            kv_adaptive_override: Option<&str>,
        ) -> Result<SourceAdmission, String> {
            admit_source_with_options(
                path.to_str().unwrap(),
                1,
                1,
                KvBackendRequest::Automatic,
                None,
                "gfx1151",
                None,
                "auto",
                None,
                2048,
                KvBackendHints::without_device(),
                SourceAdmissionOptions {
                    spec,
                    kv_adaptive: qwen4_kv_adaptive_requested(kv_adaptive_override),
                    ..Default::default()
                },
            )
        }

        #[test]
        fn resolved_defaults_pass_source_gate_but_active_overrides_refuse() {
            let path = write_probe("options");
            let defaults = SpecLoadCfg {
                dflash: Some(false),
                dspark: Some(false),
                ngram_draft: Some(false),
                mtp: Some(false),
                ..SpecLoadCfg::default()
            };
            let err = admit(&path, defaults, Some("off"))
                .map(|_| ())
                .expect_err("minimal probe must fail later on invalid Qwen4 config");
            assert!(
                !err.contains("qwen4: unsupported option(s)"),
                "resolved schema defaults must pass the source option gate: {err}"
            );
            assert!(
                err.contains("config admission failed"),
                "defaults must reach Qwen4 config validation: {err}"
            );
            let err = admit(&path, defaults, Some("balanced"))
                .map(|_| ())
                .expect_err("active adaptive KV must refuse");
            assert!(
                err.contains("qwen4: unsupported option(s): adaptive KV;"),
                "active adaptive KV must be refused at source admission: {err}"
            );
            for (option, options) in [
                (
                    "EAGLE",
                    SourceAdmissionOptions {
                        spec: defaults,
                        eagle_drafter: true,
                        ..Default::default()
                    },
                ),
                (
                    "expert-count override",
                    SourceAdmissionOptions {
                        spec: defaults,
                        expert_count_override: true,
                        ..Default::default()
                    },
                ),
            ] {
                let err = admit_source_with_options(
                    path.to_str().unwrap(),
                    1,
                    1,
                    KvBackendRequest::Automatic,
                    None,
                    "gfx1151",
                    None,
                    "auto",
                    None,
                    2048,
                    KvBackendHints::without_device(),
                    options,
                )
                .map(|_| ())
                .expect_err(option);
                assert!(
                    err.contains("unsupported"),
                    "{option} must refuse before config: {err}"
                );
            }
            cleanup(&path);
        }
    }
    #[test]
    fn qwen4_request_refuses_image_video_and_non_single_before_source_access() {
        let single = hipfire_arch_qwen4::EffectiveMesh::single();
        assert!(qwen4_request_admission(single, InputModality::Text, true).is_ok());
        assert!(qwen4_request_admission(single, InputModality::Text, false).is_ok());
        assert!(qwen4_request_admission(single, InputModality::Image, true).is_err());
        assert!(qwen4_request_admission(single, InputModality::Video, true).is_err());
        assert!(qwen4_request_admission(
            hipfire_arch_qwen4::EffectiveMesh::new(1, 2, 1),
            InputModality::Text,
            true
        )
        .is_err());
    }

    /// The EP VMM refusal is per-arch, mirroring `load_model_ep_with_kv_mode`:
    /// Qwen3.5 (5|6) and MiniMax (10) refuse `vmm`; DeepSeek V4 (9) serves it.
    /// A blanket gate here would refuse the DS4 EP + vmm load master serves.
    #[test]
    fn backend_request_preserves_explicit_opt_out() {
        assert_eq!(
            KvBackendRequest::from_override(None).unwrap(),
            KvBackendRequest::Automatic
        );
        assert_eq!(
            KvBackendRequest::from_override(Some("legacy")).unwrap(),
            KvBackendRequest::Explicit(KvBackend::Legacy)
        );
        assert_eq!(
            KvBackendRequest::from_override(Some("vmm")).unwrap(),
            KvBackendRequest::Explicit(KvBackend::Vmm)
        );
        let migration = KvBackendRequest::from_override(Some("contiguous")).unwrap_err();
        assert!(migration.contains("legacy"), "{migration}");
        assert!(KvBackendRequest::from_override(Some("invalid")).is_err());
    }

    #[test]
    fn legacy_warning_discloses_provenance() {
        assert!(legacy_warning(KvBackend::Vmm, None).is_none());
        let automatic =
            legacy_warning(KvBackend::Legacy, Some("device gfx942 unsupported")).unwrap();
        assert!(automatic.contains("HIPFIRE_KV_BACKEND=legacy"));
        assert!(
            automatic.contains("automatic VMM selection unavailable (device gfx942 unsupported)")
        );
        let explicit = legacy_warning(KvBackend::Legacy, None).unwrap();
        assert!(explicit.contains("HIPFIRE_KV_BACKEND=legacy"));
        assert!(explicit.contains("explicitly selected"));
        assert!(!explicit.contains("unavailable"));
    }

    /// FLUX/Klein admit exactly the gfx11 wave32 WMMA set: gfx1201 (and any
    /// non-gfx11 arch) refuses with the RDNA3/3.5 remedy before any
    /// allocation; gfx1100/gfx1151 admit; non-diffusion archs are untouched.
    #[test]
    fn flux_arch_refusal_is_gfx11_only() {
        for arch_id in [40u32, 45] {
            let err = flux_arch_refusal(arch_id, "gfx1201")
                .expect("gfx1201 FLUX/Klein must refuse at admission");
            assert!(err.contains("RDNA3/3.5"), "reason names remedy: {err}");
            assert!(err.contains("gfx11 wave32 WMMA"), "reason: {err}");
            assert!(err.contains("gfx1201"), "reason names detected arch: {err}");
            assert!(err.contains("IMAGEGEN.md"), "reason: {err}");
            assert!(flux_arch_refusal(arch_id, "gfx1200").is_some());
            assert_eq!(flux_arch_refusal(arch_id, "gfx1100"), None);
            assert_eq!(flux_arch_refusal(arch_id, "gfx1151"), None);
        }
        // Non-diffusion archs never hit this gate, on any arch string.
        assert_eq!(flux_arch_refusal(5, "gfx1201"), None);
        assert_eq!(flux_arch_refusal(9, "gfx1201"), None);
    }

    #[test]
    fn muse_glimmer_declares_no_topology_and_gets_the_uniform_sentences() {
        use hipfire_runtime::loader_api::{topology_refusal, TopologyAxis};
        let carrier = crate::carrier_for(14).expect("glimmer carrier");
        let caps = carrier.topology_caps();
        assert_eq!(caps, crate::TopologyCaps::default());
        for (pp, tp, ep, axis, degree) in [
            (2, 1, 1, TopologyAxis::Pipeline, 2),
            (1, 2, 1, TopologyAxis::Tp, 2),
            (1, 4, 1, TopologyAxis::Tp, 4),
            (1, 1, 2, TopologyAxis::Expert, 2),
            (1, 1, 4, TopologyAxis::Expert, 4),
        ] {
            assert_eq!(
                crate::topology_axes_refusal(carrier.name(), &caps, false, pp, tp, ep),
                Err(topology_refusal(carrier.name(), axis, degree, false)),
                "pp={pp} tp={tp} ep={ep}"
            );
        }
        assert_eq!(
            crate::topology_axes_refusal(carrier.name(), &caps, false, 1, 1, 1),
            Ok(())
        );
    }

    /// #666 G2 geometry gates: the metadata probe reads the HF `{config}`
    /// envelope every pp-capable source carries, and fails open (`None`) on
    /// sources with no layer key rather than refusing a servable load.
    #[test]
    fn metadata_probe_reads_layer_keys() {
        let enveloped = r#"{"config":{"num_hidden_layers":64}}"#;
        assert_eq!(n_layers_from_metadata_json(enveloped), Some(64));
        // Composite checkpoints nest the trunk under `text_config` (the
        // production qwen3.8 envelope); the nested node wins.
        assert_eq!(
            n_layers_from_metadata_json(
                r#"{"config":{"text_config":{"num_hidden_layers":64},"vision_config":{}}}"#
            ),
            Some(64)
        );
        assert_eq!(
            n_layers_from_metadata_json(r#"{"config":{"n_layers":32}}"#),
            Some(32)
        );
        // Flat (unenveloped) metadata and zero layers fail open, not refused.
        assert_eq!(
            n_layers_from_metadata_json(r#"{"num_hidden_layers":12}"#),
            Some(12)
        );
        assert_eq!(n_layers_from_metadata_json("{}"), None);
        assert_eq!(
            n_layers_from_metadata_json(r#"{"config":{"num_hidden_layers":0}}"#),
            None
        );
        assert_eq!(n_layers_from_metadata_json("not json"), None);
    }

    /// `pp` geometry mirrors `Gpus::init_uniform`'s deep invariants
    /// (`n_devices >= 1`, `n_layers >= n_devices`): pp=99 on a 64-layer
    /// source refuses naming `init_uniform`; pp=1 (the default) and any
    /// servable degree pass; unknown geometry fails open.
    #[test]
    fn pp_geometry_mirrors_init_uniform() {
        let err_zero = pp_geometry_refusal(0, Some(64), Some(4)).expect("pp=0 refuses");
        assert!(err_zero.contains("pp=0"), "reason: {err_zero}");
        assert!(
            err_zero.contains("topology.pp"),
            "names the setting: {err_zero}"
        );
        let err = pp_geometry_refusal(99, Some(64), Some(4)).expect("pp=99 refuses");
        assert!(err.contains("pp=99"), "reason: {err}");
        assert!(err.contains("n_layers=64"), "reason: {err}");
        assert!(err.contains("topology.pp"), "names the setting: {err}");
        let err = pp_geometry_refusal(8, Some(64), Some(4)).expect("pp=8 > 4 devices");
        assert!(err.contains("device count=4"), "reason: {err}");
        // Servable degrees pass untouched.
        assert_eq!(pp_geometry_refusal(1, Some(64), Some(4)), None);
        assert_eq!(pp_geometry_refusal(4, Some(64), Some(4)), None);
        assert_eq!(pp_geometry_refusal(64, Some(64), Some(64)), None);
        // Unknown geometry fails open — the deep check stays last-resort.
        assert_eq!(pp_geometry_refusal(99, None, None), None);
        assert_eq!(pp_geometry_refusal(1, None, None), None);
    }

    /// `tp` geometry mirrors `init_tp`/`init_ep`: no layer bound (every rank
    /// runs every layer), only the zero degree and the device count.
    #[test]
    fn tp_geometry_checks_degree_and_devices_only() {
        let err_zero = tp_geometry_refusal(0, Some(4)).expect("tp=0 refuses");
        assert!(err_zero.contains("tp=0"), "reason: {err_zero}");
        assert!(
            err_zero.contains("single GPU"),
            "names the remedy: {err_zero}"
        );
        let err = tp_geometry_refusal(99, Some(4)).expect("tp=99 refuses");
        assert!(err.contains("tp=99"), "reason: {err}");
        assert!(err.contains("device count=4"), "reason: {err}");
        assert_eq!(tp_geometry_refusal(1, Some(4)), None);
        assert_eq!(tp_geometry_refusal(4, Some(4)), None);
        assert_eq!(tp_geometry_refusal(99, None), None);
    }

    /// Device-list counting follows the comma-separated convention shared by
    /// `hardware.devices` and the visibility envs.
    #[test]
    fn device_list_counting() {
        assert_eq!(count_device_list("0,1,2,3"), 4);
        assert_eq!(count_device_list("0"), 1);
        assert_eq!(count_device_list(" 0, 1 ,,"), 2);
        assert_eq!(count_device_list(""), 0);
    }

    /// Vision-sidecar fixtures: minimal HFQ files via the in-memory writer.
    /// The trunk is a tower-less text pack; the sidecar carries just the
    /// trunk family's probe tensor. Admission is read-only — no GPU needed.
    mod vision_sidecar {
        use super::*;
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};

        /// The probe tensor admission looks for on an `arch_id` sidecar.
        fn probe_for(arch_id: u32) -> &'static str {
            if arch_id == 18 {
                super::super::EMBED_GEMMA_VISION_PROBE_TENSOR
            } else {
                super::super::VISION_PROBE_TENSOR
            }
        }

        fn write_hfq(name: &str, arch_id: u32, with_tower: bool) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "hipfire-vision-admit-{}-{}",
                std::process::id(),
                name
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("{name}.hfq"));
            let mut tensors = vec![HfqMemTensor {
                name: "model.embed_tokens.weight".into(),
                quant_type: 1,
                shape: vec![4, 4],
                group_size: 0,
                data: vec![0u8; 32],
            }];
            if with_tower {
                tensors.push(HfqMemTensor {
                    name: probe_for(arch_id).into(),
                    quant_type: 1,
                    shape: vec![4, 4],
                    group_size: 0,
                    data: vec![0u8; 32],
                });
            }
            let metadata = if arch_id == 5 {
                r#"{"config":{"text_config":{"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":1000,"max_position_embeddings":131072}}}"#
            } else {
                "{}"
            };
            write_hfqm_package_mem(&path, arch_id, metadata, &tensors).unwrap();
            path
        }

        fn cleanup(path: &std::path::Path) {
            let _ = std::fs::remove_file(path);
            let _ = std::fs::remove_dir(path.parent().unwrap());
        }

        /// Tower-less trunk + tower-bearing sidecar admits as VL on qwen35.
        #[test]
        fn sidecar_promotes_tower_less_trunk_to_vl() {
            let trunk = write_hfq("a-trunk", 5, false);
            let sidecar = write_hfq("a-sidecar", 5, true);
            let admitted = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .expect("tower sidecar must admit");
            assert!(admitted.has_vision, "sidecar tower promotes trunk to VL");
            assert_eq!(admitted.vision_path, Some(sidecar.clone()));
            assert!(
                admitted.carrier.is_some_and(|c| c.name() == "qwen35"),
                "trunk still routes to qwen35"
            );
            cleanup(&trunk);
            cleanup(&sidecar);
        }

        /// A sidecar without the tower tensor refuses with the pack remedy.
        #[test]
        fn sidecar_without_tower_refuses() {
            let trunk = write_hfq("b-trunk", 5, false);
            let sidecar = write_hfq("b-sidecar", 5, false);
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .map(|_| ())
            .expect_err("tower-less sidecar must refuse");
            assert!(err.contains("no vision tower tensor"), "remedy: {err}");
            cleanup(&trunk);
            cleanup(&sidecar);
        }

        /// A sidecar stamped with the wrong arch refuses.
        #[test]
        fn sidecar_with_wrong_arch_refuses() {
            let trunk = write_hfq("c-trunk", 5, false);
            let sidecar = write_hfq("c-sidecar", 9, true);
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .map(|_| ())
            .expect_err("wrong-arch sidecar must refuse");
            assert!(err.contains("arch_id=9"), "names the sidecar arch: {err}");
            cleanup(&trunk);
            cleanup(&sidecar);
        }

        /// EmbeddingGemma-2: tower-less arch-18 trunk + its arch-18 `.vl` pack
        /// admits, and the resolved path reaches the carrier through
        /// `LoadCtx` exactly as the Qwen3.5-VL sidecar does.
        #[test]
        fn embed_gemma_sidecar_promotes_tower_less_trunk() {
            let trunk = write_hfq("eg2-trunk", 18, false);
            let sidecar = write_hfq("eg2-sidecar", 18, true);
            let admitted = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .expect("EmbeddingGemma-2 tower sidecar must admit");
            assert!(
                admitted.has_vision,
                "sidecar tower promotes the tower-less arch-18 trunk"
            );
            assert_eq!(admitted.vision_path, Some(sidecar.clone()));
            assert!(
                admitted
                    .carrier
                    .is_some_and(|c| c.name() == "embeddinggemma2"),
                "trunk still routes to embeddinggemma2"
            );
            cleanup(&trunk);
            cleanup(&sidecar);
        }

        /// An arch-18 pack without the EmbeddingGemma-2 tower probe refuses
        /// with the requantize remedy — never silently text-only.
        #[test]
        fn embed_gemma_sidecar_without_tower_refuses() {
            let trunk = write_hfq("eg2-b-trunk", 18, false);
            let sidecar = write_hfq("eg2-b-sidecar", 18, false);
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .map(|_| ())
            .expect_err("tower-less arch-18 sidecar must refuse");
            assert!(err.contains("no vision tower tensor"), "remedy: {err}");
            assert!(
                err.contains(super::super::EMBED_GEMMA_VISION_PROBE_TENSOR),
                "names the EmbeddingGemma-2 probe: {err}"
            );
            cleanup(&trunk);
            cleanup(&sidecar);
        }

        /// The two families do not interchange: an arch-18 trunk refuses a
        /// Qwen3.5-VL sidecar (and vice versa) — the wrong tower's names would
        /// never resolve against the trunk.
        #[test]
        fn sidecar_families_do_not_interchange() {
            let eg2_trunk = write_hfq("eg2-x-trunk", 18, false);
            let qwen_sidecar = write_hfq("eg2-x-qwen-sidecar", 5, true);
            let err = admit_source(
                eg2_trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(qwen_sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .map(|_| ())
            .expect_err("Qwen sidecar on an arch-18 trunk must refuse");
            assert!(err.contains("arch_id=5"), "names the sidecar arch: {err}");
            assert!(err.contains("expected 18"), "names the family: {err}");
            cleanup(&eg2_trunk);
            cleanup(&qwen_sidecar);

            let qwen_trunk = write_hfq("eg2-y-trunk", 5, false);
            let eg2_sidecar = write_hfq("eg2-y-sidecar", 18, true);
            let err = admit_source(
                qwen_trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1100",
                Some(eg2_sidecar.to_str().unwrap()),
                "auto",
                None,
                4096,
            )
            .map(|_| ())
            .expect_err("EmbeddingGemma-2 sidecar on a Qwen trunk must refuse");
            assert!(err.contains("arch_id=18"), "names the sidecar arch: {err}");
            assert!(err.contains("expected 5|6"), "names the family: {err}");
            cleanup(&qwen_trunk);
            cleanup(&eg2_sidecar);
        }

        #[test]
        fn flash_next_modes_preserve_optional_tower_and_require_on() {
            let missing = "/does-not-exist/flash-next-vision.hfq";
            assert!(
                super::super::resolve_qwen4_vision_mode("off", Some(missing), false)
                    .unwrap()
                    .is_none()
            );
            assert!(super::super::resolve_qwen4_vision_mode("auto", None, false)
                .unwrap()
                .is_none());
            assert!(
                super::super::resolve_qwen4_vision_mode("resident", None, false)
                    .unwrap()
                    .is_none()
            );
            assert!(super::super::resolve_qwen4_vision_mode("", None, false)
                .unwrap()
                .is_none());
            assert!(super::super::resolve_qwen4_vision_mode("on", None, false)
                .unwrap_err()
                .contains("requires"));
            assert!(
                super::super::resolve_qwen4_vision_mode("auto", Some(missing), false)
                    .unwrap_err()
                    .contains("open failed")
            );
            assert!(super::super::resolve_qwen4_vision_mode("invalid", None, false).is_err());
        }

        #[test]
        fn flash_next_rejects_27b_and_incomplete_towers() {
            let wrong = write_hfq("flash-next-wrong-family", 5, true);
            let err =
                super::super::resolve_qwen4_vision_mode("on", wrong.to_str(), false).unwrap_err();
            assert!(err.contains("expected 16"), "{err}");
            cleanup(&wrong);
            let incomplete = write_hfq("flash-next-incomplete", 16, true);
            assert!(
                super::super::resolve_qwen4_vision_mode("on", incomplete.to_str(), false).is_err()
            );
            cleanup(&incomplete);
        }

        /// A sidecar requested for any arch outside the two VL families is
        /// refused before the file is even opened.
        #[test]
        fn sidecar_for_a_non_vl_arch_refuses() {
            let missing = std::env::temp_dir().join("hipfire-vision-admit-never-exists.hfq");
            let _ = std::fs::remove_file(&missing);
            let err =
                super::super::resolve_vision_sidecar(Some(missing.to_str().unwrap()), 13, false)
                    .map(|_| ())
                    .expect_err("text-only arch must refuse a sidecar request");
            assert!(
                err.contains("arch_id=13") && err.contains("EmbeddingGemma-2"),
                "names the arch and both VL families: {err}"
            );
        }
        #[test]
        fn automatic_backend_resolves_by_capability_not_source_spelling() {
            let trunk = write_hfq("kv-request", 5, false);
            let path = trunk.to_str().unwrap();
            let hints = KvBackendHints {
                kv_mode: Some("q8"),
                kv_k: None,
                kv_v: None,
                qwen_default_q8: true,
                kv_adaptive: None,
                deepseek4_heterogeneous: false,
                vmm_runtime_refusal: None,
                free_vram_bytes: None,
                unified_memory: false,
                rank_archs: None,
            };
            let admit = |request, arch| {
                super::super::admit_source(
                    path, 1, 1, request, None, arch, None, "auto", None, 4096, hints,
                )
            };
            let auto = admit(KvBackendRequest::Automatic, "gfx1201").unwrap();
            assert_eq!(auto.kv_backend, KvBackend::Vmm);
            assert!(auto.kv_backend_reason.is_none());
            let explicit = admit(KvBackendRequest::Explicit(KvBackend::Legacy), "gfx1201").unwrap();
            assert_eq!(explicit.kv_backend, KvBackend::Legacy);
            assert!(explicit.kv_backend_reason.is_none());
            let unsupported = admit(KvBackendRequest::Automatic, "gfx940").unwrap();
            assert_eq!(unsupported.kv_backend, KvBackend::Legacy);
            assert!(unsupported.kv_backend_reason.unwrap().contains("gfx940"));
            let error = admit(KvBackendRequest::Explicit(KvBackend::Vmm), "gfx940")
                .map(|_| ())
                .unwrap_err();
            assert!(error.contains("gfx940") && error.contains("legacy"));
            cleanup(&trunk);
        }

        /// HIPF-1586: multi-GPU automatic KV backend admission must evaluate
        /// every participating rank's architecture so device order never flips
        /// the selected backend or silently hands VMM KV to an untested arch
        /// placed at rank > 0.
        #[test]
        fn mixed_arch_tp_vmm_selection_checks_every_participating_rank() {
            let trunk = write_hfq("kv-mixed-arch-tp", 5, false);
            let path = trunk.to_str().unwrap();
            let admit =
                |tp: usize, request: KvBackendRequest, ranks: &[&str], kv_k: Option<&str>| {
                    let hints = KvBackendHints {
                        kv_mode: Some("q8"),
                        kv_k,
                        kv_v: None,
                        qwen_default_q8: true,
                        kv_adaptive: None,
                        deepseek4_heterogeneous: false,
                        vmm_runtime_refusal: None,
                        free_vram_bytes: None,
                        unified_memory: false,
                        rank_archs: Some(ranks),
                    };
                    super::super::admit_source(
                        path, tp, 1, request, None, ranks[0], None, "auto", None, 4096, hints,
                    )
                };

            // Both orders of MI50 (gfx906) + Strix Halo (gfx1151) under --tp 2
            // must select legacy with the identical reason naming gfx906.
            let ab = admit(2, KvBackendRequest::Automatic, &["gfx906", "gfx1151"], None)
                .expect("0,1 mixed-arch tp=2 admits with legacy fallback");
            let ba = admit(2, KvBackendRequest::Automatic, &["gfx1151", "gfx906"], None)
                .expect("1,0 mixed-arch tp=2 admits with legacy fallback");
            assert_eq!(ab.kv_backend, KvBackend::Legacy);
            assert_eq!(ba.kv_backend, KvBackend::Legacy);
            assert_eq!(ab.kv_backend_reason, ba.kv_backend_reason);
            assert_eq!(
                ab.kv_backend_reason.as_deref(),
                Some("gfx906 has no tested VMM KV path for the selected --kv-mode")
            );
            assert_eq!(
                ab.mesh
                    .ranks
                    .iter()
                    .map(|r| r.arch.as_str())
                    .collect::<Vec<_>>(),
                vec!["gfx906", "gfx1151"]
            );
            assert_eq!(
                ba.mesh
                    .ranks
                    .iter()
                    .map(|r| r.arch.as_str())
                    .collect::<Vec<_>>(),
                vec!["gfx1151", "gfx906"]
            );

            // Explicit VMM refuses identically in both orders; explicit legacy
            // succeeds identically with no automatic fallback reason.
            for ranks in [&["gfx906", "gfx1151"][..], &["gfx1151", "gfx906"][..]] {
                let err = admit(2, KvBackendRequest::Explicit(KvBackend::Vmm), ranks, None)
                    .map(|_| ())
                    .expect_err("explicit vmm must refuse when any rank lacks tested VMM KV");
                assert!(
                    err.contains("gfx906") && err.contains("--kv-backend legacy"),
                    "{ranks:?}: {err}"
                );
                let legacy = admit(
                    2,
                    KvBackendRequest::Explicit(KvBackend::Legacy),
                    ranks,
                    None,
                )
                .expect("explicit legacy admits");
                assert_eq!(legacy.kv_backend, KvBackend::Legacy);
                assert!(legacy.kv_backend_reason.is_none());
            }

            // Mixed-arch pairs where every participating rank supports VMM keep
            // automatic VMM in both orders.
            for ranks in [
                &["gfx1151", "gfx1201"][..],
                &["gfx1201", "gfx1151"][..],
                &["gfx1100", "gfx1151"][..],
                &["gfx1151", "gfx1100"][..],
            ] {
                let admitted = admit(2, KvBackendRequest::Automatic, ranks, None)
                    .expect("all-supported mixed-arch tp=2 admits");
                assert_eq!(admitted.kv_backend, KvBackend::Vmm, "{ranks:?}");
                assert!(admitted.kv_backend_reason.is_none(), "{ranks:?}");
            }

            // Only participating ranks (`0..tp`) govern VMM admission: an idle
            // unsupported GPU at rank >= tp must not veto VMM.
            let single_with_idle_mi50 =
                admit(1, KvBackendRequest::Automatic, &["gfx1151", "gfx906"], None)
                    .expect("single-GPU gfx1151 with idle rank 1 gfx906 admits");
            assert_eq!(single_with_idle_mi50.kv_backend, KvBackend::Vmm);

            let three_visible = &["gfx1151", "gfx1151", "gfx906"][..];
            let tp2_on_first_two = admit(2, KvBackendRequest::Automatic, three_visible, None)
                .expect("tp=2 on two gfx1151 ranks admits VMM");
            assert_eq!(tp2_on_first_two.kv_backend, KvBackend::Vmm);
            let tp3_includes_mi50 = admit(3, KvBackendRequest::Automatic, three_visible, None)
                .expect("tp=3 including rank 2 gfx906 falls back to legacy");
            assert_eq!(tp3_includes_mi50.kv_backend, KvBackend::Legacy);
            assert_eq!(
                tp3_includes_mi50.kv_backend_reason.as_deref(),
                Some("gfx906 has no tested VMM KV path for the selected --kv-mode")
            );

            // Distinct unsupported archs produce an order-independent sorted
            // reason; duplicate unsupported archs deduplicate to singular.
            let multi_ab = admit(2, KvBackendRequest::Automatic, &["gfx906", "gfx940"], None)
                .expect("two unsupported archs fall back to legacy");
            let multi_ba = admit(2, KvBackendRequest::Automatic, &["gfx940", "gfx906"], None)
                .expect("two unsupported archs reversed fall back to legacy");
            assert_eq!(multi_ab.kv_backend, KvBackend::Legacy);
            assert_eq!(multi_ba.kv_backend, KvBackend::Legacy);
            assert_eq!(multi_ab.kv_backend_reason, multi_ba.kv_backend_reason);
            assert_eq!(
                multi_ab.kv_backend_reason.as_deref(),
                Some("gfx906, gfx940 have no tested VMM KV path for the selected --kv-mode")
            );
            let dup = admit(2, KvBackendRequest::Automatic, &["gfx906", "gfx906"], None)
                .expect("homogeneous unsupported pair falls back to legacy");
            assert_eq!(
                dup.kv_backend_reason.as_deref(),
                Some("gfx906 has no tested VMM KV path for the selected --kv-mode")
            );

            // FWHT K override refuses identically regardless of whether gfx1151
            // is rank 0 or rank 1.
            for ranks in [&["gfx1100", "gfx1151"][..], &["gfx1151", "gfx1100"][..]] {
                let err = admit(2, KvBackendRequest::Automatic, ranks, Some("fwht3"))
                    .map(|_| ())
                    .expect_err("gfx1151 FWHT K override must refuse regardless of rank order");
                assert!(
                    err.contains("no certified gfx1151 VMM FWHT path"),
                    "{ranks:?}: {err}"
                );
            }

            cleanup(&trunk);
        }

        #[test]
        fn vmm_rank_arch_helpers_handle_empty_fallback_and_qwen4_order_invariance() {
            use super::super::{
                effective_visible_device_count, participating_rank_archs, qwen4_vmm_ranks_refusal,
                vmm_kv_arch_refusal,
            };

            // Empty rank slice must fall back to primary_arch, never pass by
            // vacuous truth.
            assert_eq!(
                vmm_kv_arch_refusal("gfx906", &[], 5, 2, "q8", None, None).as_deref(),
                Some("gfx906 has no tested VMM KV path for the selected --kv-mode")
            );
            assert_eq!(
                vmm_kv_arch_refusal("gfx1151", &[], 5, 2, "q8", None, None),
                None
            );

            // Qwen4 multi-rank refusal is identical regardless of rank order
            // and falls back to primary_arch on an empty slice.
            let q4_ab = qwen4_vmm_ranks_refusal("gfx906", &["gfx906", "gfx1151"], true);
            let q4_ba = qwen4_vmm_ranks_refusal("gfx1151", &["gfx1151", "gfx906"], true);
            assert!(q4_ab.is_some());
            assert_eq!(q4_ab, q4_ba);
            assert!(q4_ab.as_deref().unwrap().contains("gfx906"));
            assert_eq!(
                qwen4_vmm_ranks_refusal("gfx1151", &["gfx1151", "gfx1201"], true),
                qwen4_vmm_ranks_refusal("gfx1201", &["gfx1201", "gfx1151"], true)
            );
            assert!(qwen4_vmm_ranks_refusal("gfx906", &[], true)
                .as_deref()
                .is_some_and(|msg| msg.contains("gfx906")));

            // Participating rank slicing truncates to `needed` and preserves order.
            assert_eq!(
                participating_rank_archs("gfx1151", 1, Some(&["gfx1151", "gfx906"])),
                vec!["gfx1151"]
            );
            assert_eq!(
                participating_rank_archs("gfx1151", 2, Some(&["gfx1151", "gfx906", "gfx940"])),
                vec!["gfx1151", "gfx906"]
            );
            assert_eq!(
                effective_visible_device_count(Some(&["gfx906", "gfx1151"])),
                Some(2)
            );
        }

        /// HIPF-1595 (M4): an empty `rank_archs` hint slice must fall through to
        /// primary/KFD fallback rather than returning an empty rank list that
        /// causes `.iter().any(...)` checks (such as the gfx1151 FWHT K override
        /// refusal) to pass vacuously.
        #[test]
        fn empty_rank_archs_hint_falls_back_to_primary_arch_and_keeps_fwht_refusal() {
            use super::super::participating_rank_archs;

            assert_eq!(
                participating_rank_archs("gfx1151", 1, Some(&[])),
                vec!["gfx1151"]
            );
            assert_eq!(
                participating_rank_archs("gfx9999", 2, Some(&[])),
                vec!["gfx9999"]
            );
            let empty_tp2 = participating_rank_archs("gfx1151", 2, Some(&[]));
            assert_eq!(empty_tp2, participating_rank_archs("gfx1151", 2, None));
            assert_eq!(empty_tp2.first().map(String::as_str), Some("gfx1151"));
            if hipfire_config::devices::startup_devices().is_none() {
                assert_eq!(empty_tp2, vec!["gfx1151"]);
            }

            let trunk = write_hfq("kv-empty-rank-archs-fwht", 5, false);
            let path = trunk.to_str().unwrap();
            let hints = KvBackendHints {
                kv_mode: Some("q8"),
                kv_k: Some("fwht3"),
                kv_v: None,
                qwen_default_q8: true,
                kv_adaptive: None,
                deepseek4_heterogeneous: false,
                vmm_runtime_refusal: None,
                free_vram_bytes: None,
                unified_memory: false,
                rank_archs: Some(&[]),
            };
            for tp in [1usize, 2] {
                for request in [
                    KvBackendRequest::Automatic,
                    KvBackendRequest::Explicit(KvBackend::Vmm),
                ] {
                    let err = super::super::admit_source(
                        path, tp, 1, request, None, "gfx1151", None, "auto", None, 4096, hints,
                    )
                    .map(|_| ())
                    .expect_err("empty rank_archs hint must still refuse gfx1151 FWHT K override");
                    assert!(
                        err.contains("no certified gfx1151 VMM FWHT path"),
                        "tp={tp} request={request:?}: {err}"
                    );
                }
            }
            cleanup(&trunk);
        }

        #[test]
        fn qwen4_vmm_ranks_require_runtime_support() {
            use super::super::qwen4_vmm_ranks_refusal;

            let ranks = &["gfx1100", "gfx1201"];
            assert_eq!(qwen4_vmm_ranks_refusal("gfx1100", ranks, true), None);
            assert_eq!(
                qwen4_vmm_ranks_refusal("gfx1100", ranks, false).as_deref(),
                Some("HIP VMM symbols/granularity unavailable")
            );
        }

        /// HIPF-1595 (M11): `qwen4_vmm_ranks_refusal` must sort participating
        /// ranks so two distinct unsupported architectures produce the same
        /// refusal regardless of rank order.
        #[test]
        fn qwen4_vmm_ranks_refusal_is_order_invariant_across_distinct_unsupported_archs() {
            use super::super::qwen4_vmm_ranks_refusal;

            let ab = qwen4_vmm_ranks_refusal("gfx906", &["gfx906", "gfx940"], true);
            let ba = qwen4_vmm_ranks_refusal("gfx940", &["gfx940", "gfx906"], true);
            assert!(ab.is_some());
            assert_eq!(ab, ba);
            assert!(
                ab.as_deref().is_some_and(|msg| msg.contains("gfx906")),
                "expected sorted refusal naming gfx906, got {ab:?}"
            );

            let three_ab =
                qwen4_vmm_ranks_refusal("gfx1151", &["gfx1151", "gfx940", "gfx906"], true);
            let three_ba =
                qwen4_vmm_ranks_refusal("gfx906", &["gfx906", "gfx1151", "gfx940"], true);
            assert_eq!(three_ab, three_ba);
            assert_eq!(three_ab, ab);
        }

        /// Write a sparse production Flash-Next (`QWEN4_ARCH_ID`) HFQM file
        /// with exact manifest headers and canonical PLE i64 records so
        /// `admit_source` passes full artifact admission on CPU without writing
        /// multi-gigabyte weight payloads.
        fn write_sparse_qwen4_flash_next_hfq(name: &str) -> std::path::PathBuf {
            use hipfire_arch_qwen4::{
                PleHashMetadata, Qwen4Config, ARCHITECTURE_NAME, ARCH_ID as QWEN4_ARCH, MODEL_TYPE,
                TEXT_MODEL_TYPE,
            };
            use hipfire_runtime::weight_manifest::ShardPolicy;
            use rdna_compute::DType;
            use std::io::{Seek, SeekFrom, Write};

            let dir = std::env::temp_dir().join(format!(
                "hipfire-qwen4-vmm-admit-{}-{}",
                std::process::id(),
                name
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("{name}.hfq"));

            let layers: Vec<_> = (0..48)
                .map(|idx| {
                    if idx % 4 == 3 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                })
                .collect();
            let canonical = PleHashMetadata::qwen4();
            let mtp = serde_json::json!({
                "hybrid": true,
                "layer_types": ["full_attention"],
                "num_hidden_layers": 1,
                "rope_theta": 10000000.0
            });
            let mut text_config = serde_json::json!({
                "model_type": TEXT_MODEL_TYPE,
                "dtype": "bfloat16",
                "hidden_size": 2560,
                "vocab_size": 248320,
                "num_hidden_layers": 48,
                "max_position_embeddings": 262144,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {"rope_theta": 10000000.0},
                "attention_bias": false,
                "layer_types": layers,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "mamba_ssm_dtype": "float32",
            });
            let extra = serde_json::json!({
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 320,
                "ple_layer_ids": [2],
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2560,
                "split_ngram_parts": 128,
                "heads_per_ngram": 8,
                "ngram_size": 3,
                "ngram_vocab_size_base": 20000000,
                "make_ngram_vocab_size_divisible_by": 128,
                "eos_token_id": 248044,
                "tie_word_embeddings": false,
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": false,
                "output_gate_type": "sigmoid",
                "mtp": mtp,
            });
            text_config
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let metadata_value = serde_json::json!({
                "architectures": [ARCHITECTURE_NAME],
                "model_type": MODEL_TYPE,
                "text_config": text_config,
                "qwen4_ple": {
                    "version": 1,
                    "multipliers": canonical.multipliers(),
                    "head_vocab_sizes": canonical.head_vocab_sizes(),
                    "head_offsets": canonical.head_offsets(),
                    "padded_rows": canonical.padded_rows(),
                }
            });
            let metadata_json = metadata_value.to_string();
            let config = Qwen4Config::from_metadata_json(&metadata_json)
                .expect("canonical Flash-Next config");
            let manifest = hipfire_arch_qwen4::weights::Qwen4Manifest::build(&config)
                .expect("canonical Flash-Next manifest");

            struct SparseEntry {
                name: String,
                quant_type: u8,
                shape: Vec<u32>,
                group_size: u32,
                data_len: u64,
                payload: Option<Vec<u8>>,
            }

            let mut entries = Vec::new();
            for entry in &manifest.weights {
                if matches!(entry.policy, ShardPolicy::Tied { .. }) {
                    continue;
                }
                let (&k, lead) = entry.logical_shape.split_last().expect("non-empty shape");
                let rows: usize = lead.iter().product();
                let (quant_type, group_size, bytes) = match entry.dtype {
                    DType::BF16 => (16u8, 0u32, rows * k * 2),
                    DType::Q8_0 => (3, 32, rows * (k / 32) * 34),
                    DType::MQ4G256V2 => (44, 256, rows * (k / 256) * 136),
                    DType::MQ4G128V2 => (53, 128, rows * (k / 128) * 68),
                    DType::MQ6G256V2 => (47, 256, rows * (k / 256) * 200),
                    DType::FP8E4M3B128 => {
                        let [experts, r] = lead[..] else {
                            panic!("FP8E4M3B128 needs [E, R, K]")
                        };
                        let block = r * k + 2 * r.div_ceil(128) * k.div_ceil(128);
                        (55, 128, experts * block.div_ceil(256) * 256)
                    }
                    DType::FP8E4M3PT => (56, 0, 16 + rows * k),
                    other => panic!("unexpected Flash-Next manifest dtype {other:?}"),
                };
                entries.push(SparseEntry {
                    name: entry.name.clone(),
                    quant_type,
                    shape: entry.logical_shape.iter().map(|&d| d as u32).collect(),
                    group_size,
                    data_len: bytes as u64,
                    payload: None,
                });
            }

            let i64_bytes = |values: &[i64]| -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let offsets_i64: Vec<i64> =
                canonical.head_offsets().iter().map(|&v| v as i64).collect();
            let vocab_i64: Vec<i64> = canonical
                .head_vocab_sizes()
                .iter()
                .map(|&v| v as i64)
                .collect();
            for record in &manifest.metadata {
                let payload = if record.name.ends_with(".layer_multipliers") {
                    i64_bytes(canonical.multipliers())
                } else if record.name.ends_with(".ngram_heads_offsets") {
                    i64_bytes(&offsets_i64)
                } else if record.name.ends_with(".ngram_heads_vocab_sizes") {
                    i64_bytes(&vocab_i64)
                } else {
                    panic!("unexpected Qwen4 metadata tensor {}", record.name);
                };
                entries.push(SparseEntry {
                    name: record.name.clone(),
                    quant_type: 54,
                    shape: record.shape.iter().map(|&d| d as u32).collect(),
                    group_size: 0,
                    data_len: payload.len() as u64,
                    payload: Some(payload),
                });
            }

            let meta = metadata_json.as_bytes();
            let metadata_offset = 32u64;
            let mut index = Vec::new();
            index.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for entry in &entries {
                let nb = entry.name.as_bytes();
                index.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                index.extend_from_slice(nb);
                index.push(entry.quant_type);
                index.push(entry.shape.len() as u8);
                for &d in &entry.shape {
                    index.extend_from_slice(&d.to_le_bytes());
                }
                index.extend_from_slice(&entry.group_size.to_le_bytes());
                index.extend_from_slice(&entry.data_len.to_le_bytes());
            }
            let data_start = metadata_offset + meta.len() as u64 + index.len() as u64;
            let data_offset = (data_start + 4095) & !4095;

            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(b"HFQM").unwrap();
            file.write_all(&1u32.to_le_bytes()).unwrap();
            file.write_all(&QWEN4_ARCH.to_le_bytes()).unwrap();
            file.write_all(&(entries.len() as u32).to_le_bytes())
                .unwrap();
            file.write_all(&metadata_offset.to_le_bytes()).unwrap();
            file.write_all(&data_offset.to_le_bytes()).unwrap();
            file.write_all(meta).unwrap();
            file.write_all(&index).unwrap();

            let mut cursor = data_offset;
            for entry in &entries {
                if let Some(payload) = &entry.payload {
                    file.seek(SeekFrom::Start(cursor)).unwrap();
                    file.write_all(payload).unwrap();
                }
                cursor = cursor.checked_add(entry.data_len).unwrap();
            }
            file.set_len(cursor).unwrap();
            file.flush().unwrap();
            path
        }

        /// EP geometry must reject mixed ranks before the KV backend decision.
        #[test]
        fn qwen4_multi_rank_admit_source_checks_every_participating_rank() {
            struct EpOverrideGuard(Option<usize>);
            impl EpOverrideGuard {
                fn set(ep: usize) -> Self {
                    let prev = super::super::TEST_EP_OVERRIDE.with(|cell| cell.replace(Some(ep)));
                    Self(prev)
                }
            }
            impl Drop for EpOverrideGuard {
                fn drop(&mut self) {
                    let prev = self.0;
                    super::super::TEST_EP_OVERRIDE.with(|cell| cell.set(prev));
                }
            }
            struct CleanupGuard(std::path::PathBuf);
            impl Drop for CleanupGuard {
                fn drop(&mut self) {
                    cleanup(&self.0);
                }
            }

            let fixture = CleanupGuard(write_sparse_qwen4_flash_next_hfq("multi-rank-vmm"));
            let path = fixture.0.to_str().unwrap();

            let admit =
                |ep: usize, request: KvBackendRequest, ranks: &[&str], vmm_runtime_refusal| {
                    let _ep = EpOverrideGuard::set(ep);
                    let hints = KvBackendHints {
                        kv_mode: None,
                        kv_k: None,
                        kv_v: None,
                        qwen_default_q8: false,
                        kv_adaptive: None,
                        deepseek4_heterogeneous: false,
                        vmm_runtime_refusal,
                        free_vram_bytes: None,
                        unified_memory: false,
                        rank_archs: Some(ranks),
                    };
                    super::super::admit_source(
                        path, 1, 1, request, None, ranks[0], None, "off", None, 2048, hints,
                    )
                };

            for ranks in [
                ["gfx1100", "gfx906"],
                ["gfx906", "gfx1100"],
                ["gfx1100", "gfx1201"],
                ["gfx1201", "gfx1100"],
            ] {
                for request in [
                    KvBackendRequest::Automatic,
                    KvBackendRequest::Explicit(KvBackend::Legacy),
                    KvBackendRequest::Explicit(KvBackend::Vmm),
                ] {
                    let err = admit(2, request, &ranks, None).map(|_| ()).unwrap_err();
                    assert!(
                        err.contains("expert parallelism") && err.contains("gfx1100"),
                        "{err}"
                    );
                }
            }

            // Only EP=3 uses the third visible device.
            let three_visible = &["gfx1100", "gfx1100", "gfx906"];
            let ep2 = admit(2, KvBackendRequest::Automatic, three_visible, None).unwrap();
            assert_eq!(ep2.kv_backend, KvBackend::Vmm);
            let err = admit(3, KvBackendRequest::Automatic, three_visible, None)
                .map(|_| ())
                .unwrap_err();
            assert!(err.contains("rank 2 is gfx906"), "{err}");

            // Single-device EP=1 on ["gfx1151", "gfx906"] vs ["gfx906", "gfx1151"]:
            // rank 0 alone participates, so gfx1151 keeps VMM and gfx906 falls
            // back to legacy.
            let single_1151 = admit(1, KvBackendRequest::Automatic, &["gfx1151", "gfx906"], None)
                .expect("single-GPU gfx1151 with idle gfx906 admits VMM");
            assert_eq!(single_1151.kv_backend, KvBackend::Vmm);
            let single_906 = admit(1, KvBackendRequest::Automatic, &["gfx906", "gfx1151"], None)
                .expect("single-GPU gfx906 falls back to legacy");
            assert_eq!(single_906.kv_backend, KvBackend::Legacy);
            assert!(
                single_906
                    .kv_backend_reason
                    .as_deref()
                    .is_some_and(|msg| msg.contains("gfx906")),
                "{:?}",
                single_906.kv_backend_reason
            );

            let refused = Some("hipMemAddressReserve failed");
            let auto = admit(1, KvBackendRequest::Automatic, &["gfx1151"], refused).unwrap();
            assert_eq!(auto.kv_backend, KvBackend::Legacy);
            let reason = "HIP VMM symbols/granularity unavailable";
            assert!(auto.kv_backend_reason.unwrap().contains(reason));
            let err = admit(
                1,
                KvBackendRequest::Explicit(KvBackend::Vmm),
                &["gfx1151"],
                refused,
            )
            .map(|_| ())
            .unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
        /// #1058: a runtime whose `hipMemAddressReserve` fails must resolve the
        /// automatic backend to legacy at admission (before any weight is
        /// uploaded), with the failure in the reason, instead of choosing VMM
        /// and failing the load after the weights. An explicit `vmm` refuses
        /// with the fix named; an explicit `legacy` is untouched.
        #[test]
        fn automatic_backend_falls_back_to_legacy_when_the_runtime_cannot_reserve_va() {
            let trunk = write_hfq("kv-va-refusal", 5, false);
            let path = trunk.to_str().unwrap();
            let refusal = "a probe reservation of virtual address space failed: \
                           HipError(2): hipMemAddressReserve: out of memory";
            let hints = |vmm_runtime_refusal| KvBackendHints {
                kv_mode: Some("q8"),
                kv_k: None,
                kv_v: None,
                qwen_default_q8: true,
                kv_adaptive: None,
                deepseek4_heterogeneous: false,
                vmm_runtime_refusal,
                free_vram_bytes: None,
                unified_memory: false,
                rank_archs: None,
            };
            let admit = |request, arch, refusal| {
                super::super::admit_source(
                    path,
                    1,
                    1,
                    request,
                    None,
                    arch,
                    None,
                    "auto",
                    None,
                    16384,
                    hints(refusal),
                )
            };
            for arch in ["gfx1100", "gfx1201"] {
                let healthy = admit(KvBackendRequest::Automatic, arch, None).unwrap();
                assert_eq!(healthy.kv_backend, KvBackend::Vmm, "{arch}");
                let fallback = admit(KvBackendRequest::Automatic, arch, Some(refusal)).unwrap();
                assert_eq!(fallback.kv_backend, KvBackend::Legacy, "{arch}");
                let reason = fallback.kv_backend_reason.as_deref().unwrap();
                assert!(reason.contains("hipMemAddressReserve"), "{arch}: {reason}");
                let warning =
                    legacy_warning(fallback.kv_backend, fallback.kv_backend_reason.as_deref())
                        .unwrap();
                assert!(
                    warning.contains("hipMemAddressReserve"),
                    "{arch}: {warning}"
                );
                let explicit_vmm = admit(
                    KvBackendRequest::Explicit(KvBackend::Vmm),
                    arch,
                    Some(refusal),
                )
                .map(|_| ())
                .unwrap_err();
                assert!(
                    explicit_vmm.contains("hipMemAddressReserve")
                        && explicit_vmm.contains("--kv-backend legacy"),
                    "{arch}: {explicit_vmm}"
                );
                let explicit_legacy = admit(
                    KvBackendRequest::Explicit(KvBackend::Legacy),
                    arch,
                    Some(refusal),
                )
                .unwrap();
                assert_eq!(explicit_legacy.kv_backend, KvBackend::Legacy, "{arch}");
                assert!(explicit_legacy.kv_backend_reason.is_none(), "{arch}");
            }
            cleanup(&trunk);
        }
        /// P2: the V axis admission sizes VMM KV with is the one the carrier
        /// loads (`SourceAdmission::kv_v` → `LoadCtx::kv_v_override`), for
        /// every `HIPFIRE_KV_V` setting.
        #[test]
        fn kv_v_resolves_once_for_admission_and_carrier() {
            use super::super::resolve_kv_v_from as r;
            for env in [None, Some(""), Some("q8")] {
                assert_eq!(r(None, env, 5, 1), None, "neutral env {env:?}");
                assert_eq!(r(Some("lloyd3"), env, 5, 1), Some("lloyd3"));
            }
            assert_eq!(r(None, Some("lloyd3"), 5, 1), Some("lloyd3"));
            assert_eq!(r(None, Some("lloyd3"), 6, 1), Some("lloyd3"));
            assert_eq!(
                r(Some("q8"), Some("lloyd3"), 5, 1),
                Some("q8"),
                "typed wins"
            );
            assert_eq!(
                r(Some(""), Some("lloyd3"), 5, 1),
                Some("lloyd3"),
                "empty typed = unset"
            );
            assert_eq!(
                r(None, Some("lloyd3"), 1, 1),
                None,
                "non-qwen35 ignores env"
            );
            assert_eq!(r(None, Some("lloyd3"), 5, 2), None, "EP ignores env");

            let trunk = write_hfq("kv-v-once", 5, false);
            let admit = |kv_mode, kv_v| {
                super::super::admit_source(
                    trunk.to_str().unwrap(),
                    1,
                    1,
                    KvBackendRequest::Automatic,
                    None,
                    "gfx1100",
                    None,
                    "auto",
                    None,
                    4096,
                    KvBackendHints {
                        kv_mode: Some(kv_mode),
                        kv_v,
                        ..KvBackendHints::without_device()
                    },
                )
                .map(|a| a.kv_v)
            };
            assert_eq!(
                admit("fwht3", Some("lloyd3")).unwrap().as_deref(),
                Some("lloyd3")
            );
            assert_eq!(admit("q8", Some("q8")).unwrap().as_deref(), Some("q8"));
            // The pair is validated at admission, before the resident model is
            // touched — not first discovered by the carrier.
            let err = admit("q8", Some("lloyd3")).unwrap_err();
            assert!(err.contains("Lloyd V"), "{err}");
            cleanup(&trunk);
        }
        /// gfx1151 FWHT K overrides refuse without silently falling back.
        /// Explicit legacy and mode-only FWHT fallback remain available.
        #[test]
        fn gfx1151_fwht_k_override_refuses_instead_of_legacy_fallback() {
            let trunk = write_hfq("kv-axis-refusal", 5, false);
            let path = trunk.to_str().unwrap();
            let admit = |request, arch, kv_mode, kv_k, vmm_runtime_available: bool| {
                super::super::admit_source(
                    path,
                    1,
                    1,
                    request,
                    None,
                    arch,
                    None,
                    "auto",
                    None,
                    4096,
                    KvBackendHints {
                        kv_mode,
                        kv_k,
                        kv_v: None,
                        qwen_default_q8: true,
                        kv_adaptive: None,
                        deepseek4_heterogeneous: false,
                        vmm_runtime_refusal: (!vmm_runtime_available)
                            .then_some("the test runtime has no VMM"),
                        free_vram_bytes: None,
                        unified_memory: false,
                        rank_archs: None,
                    },
                )
            };
            let auto = KvBackendRequest::Automatic;
            for k in ["fwht2", "fwht3", "fwht4"] {
                for mode in [None, Some("auto"), Some("q8")] {
                    for runtime_available in [true, false] {
                        for request in [auto, KvBackendRequest::Explicit(KvBackend::Vmm)] {
                            let err = admit(request, "gfx1151", mode, Some(k), runtime_available)
                                .map(|_| ())
                                .unwrap_err();
                            assert!(
                                err.contains("no certified gfx1151 VMM FWHT path")
                                    && err.contains("--kv-backend legacy"),
                                "{err}"
                            );
                        }
                        let legacy = admit(
                            KvBackendRequest::Explicit(KvBackend::Legacy),
                            "gfx1151",
                            mode,
                            Some(k),
                            runtime_available,
                        )
                        .unwrap();
                        assert_eq!(legacy.kv_backend, KvBackend::Legacy);
                        assert!(legacy.kv_backend_reason.is_none());
                    }
                }
                let gfx1100 = admit(auto, "gfx1100", Some("q8"), Some(k), true).unwrap();
                assert_eq!(gfx1100.kv_backend, KvBackend::Vmm);
                assert!(gfx1100.kv_backend_reason.is_none());
            }
            let mode_spelling = admit(auto, "gfx1151", Some("fwht3"), None, true).unwrap();
            assert_eq!(mode_spelling.kv_backend, KvBackend::Legacy);
            assert!(mode_spelling
                .kv_backend_reason
                .unwrap()
                .contains("no tested VMM KV path"));
            let default = admit(auto, "gfx1151", Some("q8"), None, true).unwrap();
            assert_eq!(default.kv_backend, KvBackend::Vmm);
            let unavailable = admit(auto, "gfx1151", Some("q8"), None, false).unwrap();
            assert_eq!(unavailable.kv_backend, KvBackend::Legacy);
            assert!(unavailable
                .kv_backend_reason
                .unwrap()
                .contains("does not provide the virtual-memory (VMM) support"));
            let gfx1201 = admit(auto, "gfx1201", Some("q8"), Some("fwht3"), true).unwrap();
            assert_eq!(gfx1201.kv_backend, KvBackend::Vmm);
            assert!(gfx1201.kv_backend_reason.is_none());
            cleanup(&trunk);
        }
        #[test]
        fn moe_pins_legacy_context_on_discrete_and_sizes_itself_on_uma() {
            let path = write_hfq("moe-capacity", 6, false);
            let metadata = r#"{"config":{"text_config":{"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":1000,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":1024,"max_position_embeddings":131072}}}"#;
            let embedding = HfqMemTensor {
                name: "model.embed_tokens.weight".into(),
                quant_type: 1,
                shape: vec![4, 4],
                group_size: 0,
                data: vec![0u8; 32],
            };
            write_hfqm_package_mem(&path, 6, metadata, &[embedding]).unwrap();
            let hints = KvBackendHints {
                kv_mode: Some("q8"),
                kv_k: None,
                kv_v: None,
                qwen_default_q8: true,
                kv_adaptive: None,
                deepseek4_heterogeneous: false,
                vmm_runtime_refusal: None,
                free_vram_bytes: Some(24 << 30),
                unified_memory: false,
                rank_archs: None,
            };
            let omitted = super::super::admit_source(
                path.to_str().unwrap(),
                1,
                1,
                KvBackendRequest::Automatic,
                None,
                "gfx1100",
                None,
                "auto",
                None,
                0,
                hints,
            )
            .expect("MoE omission should not require dense PBS accounting");
            assert_eq!(omitted.max_seq, 32768);
            assert_eq!(omitted.kv_backend, KvBackend::Vmm);
            assert!(omitted.sequence_reason.is_some());
            let explicit = super::super::admit_source(
                path.to_str().unwrap(),
                1,
                1,
                KvBackendRequest::Automatic,
                None,
                "gfx1100",
                None,
                "auto",
                None,
                50000,
                hints,
            )
            .expect("explicit MoE max_seq must remain authoritative");
            assert_eq!(explicit.max_seq, 50000);
            assert!(explicit.sequence_reason.is_none());
            // Unified memory sizes MoE like dense: the trained window, capped
            // by the carrier's post-weight card measurement.
            let uma = super::super::admit_source(
                path.to_str().unwrap(),
                1,
                1,
                KvBackendRequest::Automatic,
                None,
                "gfx1151",
                None,
                "auto",
                None,
                0,
                hints,
            )
            .expect("UMA MoE omission sizes automatically");
            let sequence = uma.sequence.expect("UMA MoE resolves a sequence");
            assert_eq!((sequence.max_seq, sequence.bound), (131072, "pending"));
            assert!(uma.sequence_reason.is_none());
            cleanup(&path);
        }
        /// A Qwen3.5/3.6 safetensors directory (arch 5|6) is refused at admission:
        /// its only loader was the removed ParoQuant one, so no fixed-context
        /// fallback exists any more.
        #[test]
        fn qwen35_safetensors_dir_is_refused_as_removed() {
            let dir = std::env::temp_dir()
                .join(format!("hipfire-qwen35-dir-admit-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("config.json"),
                r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"text_config":{"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":1000,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":1024,"max_position_embeddings":131072}}"#,
            )
            .unwrap();
            let header =
                br#"{"model.embed_tokens.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]}}"#;
            let mut shard = (header.len() as u64).to_le_bytes().to_vec();
            shard.extend_from_slice(header);
            shard.extend_from_slice(&[0u8; 32]);
            std::fs::write(dir.join("model.safetensors"), shard).unwrap();
            let hints = KvBackendHints {
                kv_mode: Some("q8"),
                vmm_runtime_refusal: None,
                free_vram_bytes: Some(96 << 30),
                ..KvBackendHints::without_device()
            };
            let admit = |max_seq| {
                super::super::admit_source(
                    dir.to_str().unwrap(),
                    1,
                    1,
                    KvBackendRequest::Automatic,
                    None,
                    "gfx1151",
                    None,
                    "off",
                    None,
                    max_seq,
                    hints,
                )
            };
            for max_seq in [4096, 0] {
                let err = admit(max_seq)
                    .err()
                    .expect("a Qwen MoE safetensors dir must be refused");
                assert!(
                    err.contains("ParoQuant safetensors directories were removed in 0.5.0"),
                    "{err}"
                );
            }
            let _ = std::fs::remove_dir_all(&dir);
        }

        /// Deferred legacy fit is backend-gated, not OS-gated: automatic
        /// legacy resolves the trained window with a `pending` bound and
        /// never refuses on the pre-teardown figure — the carrier clamps
        /// post-weight, where the resident model's teardown is already
        /// accounted for. Explicit `--kv-backend legacy` on any OS, or
        /// automatic with a VMM refusal (which is every Windows load).
        mod legacy_fit {
            use super::*;

            fn hints(free: Option<usize>) -> KvBackendHints<'static> {
                KvBackendHints {
                    kv_mode: Some("q8"),
                    kv_k: None,
                    kv_v: None,
                    qwen_default_q8: true,
                    kv_adaptive: None,
                    deepseek4_heterogeneous: false,
                    vmm_runtime_refusal: None,
                    free_vram_bytes: free,
                    unified_memory: false,
                    rank_archs: None,
                }
            }

            fn admit_legacy(
                path: &std::path::Path,
                max_seq: usize,
                free: Option<usize>,
            ) -> Result<SourceAdmission, String> {
                crate::admission::admit_source(
                    path.to_str().unwrap(),
                    1,
                    1,
                    KvBackendRequest::Explicit(KvBackend::Legacy),
                    None,
                    "gfx1100",
                    None,
                    "auto",
                    None,
                    max_seq,
                    hints(free),
                )
            }

            #[test]
            fn automatic_defers_with_model_ctx_and_pending_bound() {
                let trunk = write_hfq("legacy-fit-dense", 5, false);
                let admitted =
                    admit_legacy(&trunk, 0, Some(24 << 30)).expect("legacy automatic must admit");
                assert_eq!(admitted.kv_backend, KvBackend::Legacy);
                // 24 GiB free dwarfs the tiny trunk, but admission resolves
                // the trained window regardless of the free figure; the
                // carrier clamps it post-weight.
                assert_eq!(admitted.max_seq, 131072);
                let sequence = admitted.sequence.expect("legacy automatic carries a hint");
                assert_eq!(sequence.bound, "pending");
                assert_eq!(sequence.model_ctx, 131072);
                cleanup(&trunk);
            }

            #[test]
            fn automatic_does_not_refuse_when_tight() {
                let trunk = write_hfq("legacy-fit-tight", 5, false);
                // A free budget the old pre-teardown projection refused (room
                // for far fewer than 512 tokens past every projected owner):
                // admission still resolves the trained window; the carrier
                // refuses post-weight if the card really does not hold it.
                let admitted =
                    admit_legacy(&trunk, 0, Some(256 << 20)).expect("no pre-teardown refusal");
                assert_eq!(admitted.sequence.map(|s| s.bound), Some("pending"));
                assert_eq!(admitted.max_seq, 131072);
                cleanup(&trunk);
            }

            #[test]
            fn automatic_needs_no_free_figure() {
                let trunk = write_hfq("legacy-fit-nofree", 5, false);
                let admitted =
                    admit_legacy(&trunk, 0, None).expect("no measurement must still load");
                assert_eq!(admitted.max_seq, 131072);
                assert!(admitted.sequence.is_some());
                cleanup(&trunk);
            }

            #[test]
            fn explicit_max_seq_unchanged() {
                let trunk = write_hfq("legacy-fit-explicit", 5, false);
                let admitted =
                    admit_legacy(&trunk, 8192, Some(24 << 30)).expect("explicit must admit");
                assert_eq!(admitted.max_seq, 8192);
                assert!(admitted.sequence.is_none());
                cleanup(&trunk);
            }

            #[test]
            fn moe_keeps_fixed_4096() {
                let path = write_hfq("legacy-fit-moe", 6, false);
                let metadata = r#"{"config":{"text_config":{"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":1000,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":1024,"max_position_embeddings":131072}}}"#;
                let embedding = HfqMemTensor {
                    name: "model.embed_tokens.weight".into(),
                    quant_type: 1,
                    shape: vec![4, 4],
                    group_size: 0,
                    data: vec![0u8; 32],
                };
                write_hfqm_package_mem(&path, 6, metadata, &[embedding]).unwrap();
                let admitted =
                    admit_legacy(&path, 0, Some(24 << 30)).expect("MoE legacy automatic must load");
                assert_eq!(admitted.max_seq, 4096);
                assert!(admitted.sequence.is_none());
                cleanup(&path);
            }
        }
    }
    /// The loader gate and the arch resolvers reach the same verdict for the
    /// same facts: the gate's refusal (when a spill was requested) is exactly
    /// the predicate's `Refused` arm, and silence is exactly `Supported`. The
    /// arch side is asserted in the arch crate (`spill_resolver_agrees_with_*`
    /// there calls the same predicate through its own facts — this pins the
    /// gate half of the agreement here, where the snapshot trigger lives).
    mod spill_agreement {
        use super::*;
        use hipfire_config::memory::{spill_support, SpillRefusal, SpillSupport};

        /// The arch resolver's verdict for these facts: one call, not a
        /// condition list — the shape both twins must copy.
        fn arch_verdict(
            arch_id: u32,
            tp: usize,
            pp: usize,
            ep_experts: Option<usize>,
            paged_experts: bool,
            reap_keep: bool,
            is_vl: bool,
        ) -> SpillSupport {
            spill_support(arch_id, tp, pp, ep_experts, paged_experts, reap_keep, is_vl)
        }

        fn verdicts_agree(
            arch_id: u32,
            tp: usize,
            pp: usize,
            ep_experts: Option<usize>,
            paged_experts: bool,
            reap_keep: bool,
            is_vl: bool,
        ) {
            let gate = spill_support(arch_id, tp, pp, ep_experts, paged_experts, reap_keep, is_vl);
            assert_eq!(
                arch_verdict(arch_id, tp, pp, ep_experts, paged_experts, reap_keep, is_vl),
                gate,
                "loader gate and arch resolver disagree"
            );
        }

        #[test]
        fn loader_gate_and_arch_resolver_agree_on_every_dimension() {
            // Supported shape (dense included): both stay silent.
            for arch_id in [5u32, 6] {
                verdicts_agree(arch_id, 1, 1, None, false, false, false);
            }
            // Every refusal dimension: both refuse, same arm.
            verdicts_agree(9, 1, 1, None, false, false, false);
            verdicts_agree(6, 2, 1, None, false, false, false);
            verdicts_agree(6, 1, 2, None, false, false, false);
            verdicts_agree(6, 1, 1, Some(4), false, false, false);
            verdicts_agree(6, 1, 1, None, false, false, true);
            verdicts_agree(6, 1, 1, None, true, false, false);
            verdicts_agree(6, 1, 1, None, false, true, false);
        }

        #[test]
        fn refusal_messages_name_the_key_and_the_reason() {
            // Spot-check the arm the auto-fit unification added: the VL
            // message is verbatim (tower, lowered loader, unset-both-keys).
            let msg = spill_refusal_message(SpillRefusal::VisionTower, "the-keys");
            assert!(msg.contains("the-keys"), "names the key: {msg}");
            assert!(msg.contains("vision tower"), "names the reason: {msg}");
            assert!(msg.contains("Unset both keys"), "names the remedy: {msg}");
            // Every other arm renders non-empty too (verbatim sentences above).
            for refusal in [
                SpillRefusal::Arch(9),
                SpillRefusal::Tp(2),
                SpillRefusal::Pp(2),
                SpillRefusal::ExpertParallel(4),
                SpillRefusal::PagedExperts,
                SpillRefusal::ReapKeepMap,
            ] {
                assert!(
                    !spill_refusal_message(refusal, "the-keys").is_empty(),
                    "{refusal:?} must render"
                );
            }
        }

        #[test]
        fn dense_unset_model_stays_resident_and_silent() {
            // The zero-diff default: a dense model with both keys unset is
            // compatible (`Supported`), and `Full`/`Full` budgets resolve to
            // the all-device placement with no capacity check — the refusal
            // below can never fire on this path.
            use hipfire_config::memory::{effective_offload_budgets, OffloadBudget};
            assert_eq!(
                spill_support(5, 1, 1, None, false, false, false),
                SpillSupport::Supported
            );
            assert_eq!(
                effective_offload_budgets(),
                (OffloadBudget::Full, OffloadBudget::Full)
            );
        }
    }
    mod head_overlay {
        use super::*;
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqFile, HfqMemTensor};

        fn write_tensors(
            name: &str,
            arch_id: u32,
            specs: &[(&str, u8, Vec<u32>, Vec<u8>)],
        ) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "hipfire-head-admit-{}-{}",
                std::process::id(),
                name
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("{name}.hfq"));
            let tensors: Vec<HfqMemTensor> = specs
                .iter()
                .map(|(n, qt, shape, data)| HfqMemTensor {
                    name: (*n).into(),
                    quant_type: *qt,
                    shape: shape.clone(),
                    group_size: 0,
                    data: data.clone(),
                })
                .collect();
            write_hfqm_package_mem(&path, arch_id, "{}", &tensors).unwrap();
            path
        }

        fn maple_trunk(name: &str) -> std::path::PathBuf {
            write_tensors(
                name,
                15,
                &[
                    ("model.embed_tokens.weight", 1, vec![4, 4], vec![0u8; 32]),
                    ("lm_head.weight", 3, vec![2, 4], vec![1u8; 32]),
                ],
            )
        }

        fn maple_head(name: &str, byte: u8) -> std::path::PathBuf {
            write_tensors(
                name,
                15,
                &[("lm_head.weight", 13, vec![2, 4], vec![byte; 32])],
            )
        }

        fn cleanup(paths: &[std::path::PathBuf]) {
            for path in paths {
                let _ = std::fs::remove_file(path);
                let _ = std::fs::remove_dir(path.parent().unwrap());
            }
        }

        fn head_bytes(admitted: &SourceAdmission) -> Vec<u8> {
            let ModelSource::Hfq(hfq) = &admitted.source else {
                panic!("expected HFQ source");
            };
            hfq.tensor_data("lm_head.weight")
                .map(|(_, d)| d.to_vec())
                .expect(" admitted source must serve lm_head.weight")
        }

        /// A valid maple head admits and shadows the base head in the
        /// retained source — loading consumes this, never reopens the file.
        #[test]
        fn head_on_maple_admits_and_shadows_base() {
            let trunk = maple_trunk("d-trunk");
            let head = maple_head("d-head", 7);
            let admitted = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1151",
                None,
                "auto",
                Some(head.to_str().unwrap()),
                4096,
            )
            .expect("valid maple head must admit");
            assert!(
                admitted.carrier.is_some_and(|c| c.name() == "maple"),
                "trunk still routes to maple"
            );
            assert_eq!(
                head_bytes(&admitted),
                vec![7u8; 32],
                "retained source serves the overlay head, not the base"
            );
            cleanup(&[trunk, head]);
        }

        /// Empty head string opts out exactly like vision/draft.
        #[test]
        fn empty_head_string_is_unset() {
            let trunk = maple_trunk("e-trunk");
            let admitted = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1151",
                None,
                "auto",
                Some(""),
                4096,
            )
            .expect("empty head must admit as unset");
            assert_eq!(
                head_bytes(&admitted),
                vec![1u8; 32],
                "unset head serves the baked base head"
            );
            cleanup(&[trunk]);
        }

        /// A head on a non-Maple trunk refuses instead of being ignored.
        #[test]
        fn head_on_non_maple_refuses() {
            let trunk = write_tensors(
                "f-trunk",
                5,
                &[
                    ("model.embed_tokens.weight", 1, vec![4, 4], vec![0u8; 32]),
                    ("lm_head.weight", 3, vec![2, 4], vec![1u8; 32]),
                ],
            );
            let head = maple_head("f-head", 7);
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1151",
                None,
                "auto",
                Some(head.to_str().unwrap()),
                4096,
            )
            .map(|_| ())
            .expect_err("non-maple head must refuse");
            assert!(err.contains("only serve Maple"), "refusal: {err}");
            cleanup(&[trunk, head]);
        }

        /// A head with expert-parallel topology refuses in preflight.
        #[test]
        fn head_on_ep_topology_refuses() {
            let trunk = maple_trunk("g-trunk");
            let mut base = ModelSource::from_path(trunk.to_str().unwrap()).expect("open trunk");
            let err = super::super::admit_head_overlay(
                Some("g-head"),
                &mut base,
                15,
                EffectiveTopology::Expert(2),
            )
            .expect_err("EP head must refuse");
            assert!(err.contains("single-device"), "refusal: {err}");
            cleanup(&[trunk]);
        }

        /// A head cannot stack on an installed REAP overlay (single slot).
        #[test]
        fn head_with_reap_overlay_refuses() {
            let trunk = maple_trunk("h-trunk");
            let plan = std::env::temp_dir()
                .join(format!("hipfire-head-admit-{}-h-plan", std::process::id()));
            std::fs::create_dir_all(&plan).unwrap();
            // Install a REAP overlay through the injected plan (deterministic:
            // no process-config snapshot involved).
            let plan_file = plan.join("overlay.hfq");
            let staged = write_tensors(
                "h-ov",
                15,
                &[("lm_head.weight", 8, vec![2, 4], vec![9u8; 32])],
            );
            std::fs::rename(&staged, &plan_file).unwrap();
            let head = maple_head("h-head", 7);
            let base = HfqFile::open_with_reap_plan(&trunk, Some(&plan)).expect("open trunk");
            assert!(base.has_overlay(), "REAP overlay must install");
            let mut source = ModelSource::Hfq(base);
            let err = super::super::admit_head_overlay(
                Some(head.to_str().unwrap()),
                &mut source,
                15,
                EffectiveTopology::Single,
            )
            .expect_err("REAP+head must refuse");
            assert!(err.contains("REAP"), "refusal: {err}");
            cleanup(&[trunk, head, plan_file, staged]);
            let _ = std::fs::remove_dir(&plan);
        }

        /// A truncated head (valid header/index, short payload) refuses.
        #[test]
        fn truncated_head_refuses() {
            let trunk = maple_trunk("i-trunk");
            let head = maple_head("i-head", 7);
            let len = std::fs::metadata(&head).unwrap().len();
            std::fs::OpenOptions::new()
                .write(true)
                .open(&head)
                .unwrap()
                .set_len(len - 10)
                .unwrap();
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1151",
                None,
                "auto",
                Some(head.to_str().unwrap()),
                4096,
            )
            .map(|_| ())
            .expect_err("truncated head must refuse");
            assert!(err.contains("truncated"), "refusal: {err}");
            cleanup(&[trunk, head]);
        }

        /// A head stamped for another arch refuses.
        #[test]
        fn head_with_wrong_arch_refuses() {
            let trunk = maple_trunk("j-trunk");
            let head = write_tensors(
                "j-head",
                9,
                &[("lm_head.weight", 13, vec![2, 4], vec![7u8; 32])],
            );
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1151",
                None,
                "auto",
                Some(head.to_str().unwrap()),
                4096,
            )
            .map(|_| ())
            .expect_err("wrong-arch head must refuse");
            assert!(err.contains("arch_id"), "refusal: {err}");
            cleanup(&[trunk, head]);
        }

        /// A full model passed as --head refuses (single-tensor guard).
        #[test]
        fn full_model_as_head_refuses() {
            let trunk = maple_trunk("k-trunk");
            let head = write_tensors(
                "k-head",
                15,
                &[
                    ("model.embed_tokens.weight", 1, vec![4, 4], vec![0u8; 32]),
                    ("lm_head.weight", 13, vec![2, 4], vec![7u8; 32]),
                ],
            );
            let err = admit_source(
                trunk.to_str().unwrap(),
                1,
                1,
                None,
                None,
                "gfx1151",
                None,
                "auto",
                Some(head.to_str().unwrap()),
                4096,
            )
            .map(|_| ())
            .expect_err("full model as head must refuse");
            assert!(err.contains("expected only"), "refusal: {err}");
            cleanup(&[trunk, head]);
        }
    }

    mod qwen4_memory {
        use super::super::{
            qwen4_memory_admission, qwen4_memory_admission_with_reserve,
            QWEN4_MEMORY_HEADROOM_BYTES,
        };

        const MIB: u64 = 1 << 20;
        const CAPACITY: usize = 262_144;
        /// Strix Halo receipt: 98,304 MiB carve-out, 78,547 MiB used after a
        /// default Flash-Next load (native MTP, max_seq 262144, VMM).
        const HALO_FREE: u64 = (98_304 - 78_547) * MIB;
        const MTP_REQUEST: u64 = 740 * MIB;

        /// Linear growth: 15,392 MiB of target + MTP QSA arenas and 512 MiB
        /// of gather workspace over the 262,144-token capacity.
        fn growth(tokens: usize) -> (u64, u64) {
            let tokens = tokens.min(CAPACITY) as u64;
            (
                15_392 * MIB * tokens / CAPACITY as u64,
                512 * MIB * tokens / CAPACITY as u64,
            )
        }

        fn fixed() -> u64 {
            MTP_REQUEST + QWEN4_MEMORY_HEADROOM_BYTES
        }

        #[test]
        fn refused_npu_pipeline_uses_single_bank_for_final_admission() {
            let config = hipfire_arch_qwen4::Qwen4Config::from_nested_json(include_str!(
                "../../hipfire-arch-qwen4/tests/fixtures/qwen4_35b_a3b_config.json"
            ))
            .expect("35B config");
            let request = |pipelined| {
                hipfire_arch_qwen4::mtp_spec::native_mtp_request_bytes_for_pipeline(
                    &config, 8_192, 3, None, false, pipelined,
                )
                .expect("native MTP request size")
            };
            let admit = |mtp_request| {
                qwen4_memory_admission_with_reserve(
                    40_960,
                    Some(40_960),
                    2_550_235_136,
                    mtp_request,
                    0,
                    QWEN4_MEMORY_HEADROOM_BYTES,
                    0,
                    |_| (0, 0),
                )
            };

            let one_bank = request(false);
            let two_banks = request(true);
            assert_eq!(one_bank, 268_533_760);
            assert_eq!(two_banks, 536_969_216);
            assert_eq!(admit(one_bank).unwrap().max_seq, 40_960);
            assert!(admit(two_banks)
                .unwrap_err()
                .contains("max_seq 40960 does not fit"));
        }

        #[test]
        fn vision_recheck_keeps_the_attached_mtp_chunk_after_context_reduction() {
            let config = hipfire_arch_qwen4::Qwen4Config::from_nested_json(include_str!(
                "../../hipfire-arch-qwen4/tests/fixtures/qwen4_vision_config.json"
            ))
            .expect("Flash-Next vision config");
            let request = || {
                hipfire_arch_qwen4::mtp_spec::native_mtp_request_bytes_for_pipeline(
                    &config, 8192, 3, None, false, false,
                )
                .unwrap()
            };
            let admit = |capacity, requested, free| {
                qwen4_memory_admission_with_reserve(
                    capacity,
                    requested,
                    free,
                    request(),
                    0,
                    QWEN4_MEMORY_HEADROOM_BYTES,
                    1_261_871_104,
                    |tokens| (tokens as u64 * 32_768, 0),
                )
            };
            let floor = 3_879_239_680;
            let reduced = admit(40_960, None, floor).unwrap().max_seq;
            assert_eq!(reduced, 4096);
            assert_eq!(
                admit(reduced, Some(reduced), floor).unwrap().max_seq,
                reduced
            );
            let below_floor = admit(reduced, Some(reduced), floor - 1).unwrap_err();
            assert!(below_floor.contains("max_seq 4096 does not fit"));
        }

        #[test]
        fn halo_default_admits_the_whole_model_context() {
            let admission = qwen4_memory_admission(
                CAPACITY,
                None,
                HALO_FREE,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap();
            assert_eq!(admission.max_seq, CAPACITY);
            assert_eq!(admission.card_cap, CAPACITY);
            assert_eq!(admission.context_growth, 15_392 * MIB);
            assert_eq!(admission.gather_growth, 512 * MIB);
            assert!(admission.growth() + admission.headroom <= HALO_FREE);
        }

        #[test]
        fn automatic_context_caps_at_the_largest_fit() {
            let free = 12 << 30;
            let admission = qwen4_memory_admission(
                CAPACITY,
                None,
                free,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap();
            let cap = admission.card_cap;
            assert!(cap > 0 && cap < CAPACITY);
            assert_eq!(admission.max_seq, cap);
            let total = |tokens| {
                let (context, gather) = growth(tokens);
                context + gather + fixed()
            };
            assert!(total(cap) <= free);
            assert!(total(cap + 1) > free);
        }

        #[test]
        fn explicit_context_is_honored_when_it_fits() {
            let admission = qwen4_memory_admission(
                CAPACITY,
                Some(CAPACITY),
                HALO_FREE,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap();
            assert_eq!(admission.max_seq, CAPACITY);
            let short = qwen4_memory_admission(
                8192,
                Some(8192),
                HALO_FREE,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap();
            assert_eq!(short.max_seq, 8192);
            assert_eq!(short.card_cap, 8192);
        }

        #[test]
        fn explicit_context_that_cannot_grow_refuses_at_load() {
            let free = 12 << 30;
            let cap = qwen4_memory_admission(
                CAPACITY,
                None,
                free,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap()
            .card_cap;
            let error = qwen4_memory_admission(
                CAPACITY,
                Some(CAPACITY),
                free,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap_err();
            assert!(
                error.contains("max_seq 262144 does not fit device memory"),
                "{error}"
            );
            assert!(error.contains(&format!("at most {cap}")), "{error}");
            assert!(
                error.contains(&format!(
                    "with the current free host memory the context fits up to {cap} tokens"
                )),
                "{error}"
            );
            assert!(
                error.contains("this limit moves with free host memory)"),
                "{error}"
            );
            assert!(!error.contains("PLE prewarm budget"), "{error}");
            assert!(
                error.contains(&format!(
                    "{} bytes QSA context incl. any F16 arena + {} bytes QSA gather workspace + {} bytes native MTP request buffers",
                    15_392 * MIB,
                    512 * MIB,
                    740 * MIB
                )),
                "{error}"
            );
        }

        #[test]
        fn automatic_context_refuses_when_nothing_fits() {
            let error = qwen4_memory_admission(
                CAPACITY,
                None,
                fixed() - 1,
                MTP_REQUEST,
                0,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth,
            )
            .unwrap_err();
            assert!(
                error.contains("cannot hold an automatic context"),
                "{error}"
            );
            assert!(
                error.contains("this limit moves with free host memory)"),
                "{error}"
            );
            assert!(!error.contains("PLE prewarm budget"), "{error}");
        }

        /// Strix Halo serve receipt (Flash-Next, native MTP on, max_seq
        /// 262144): 62,336 bytes of QSA context and 2,048 bytes of gather
        /// workspace per token.
        mod halo_256k {
            use super::{qwen4_memory_admission, QWEN4_MEMORY_HEADROOM_BYTES};

            const CAPACITY: usize = 262_144;
            const FREE: u64 = 34_674_597_888;
            const MTP_REQUEST: u64 = 1_237_893_184;
            /// Requested resident PLE: 14 GiB.
            const PLE: u64 = 15_032_385_536;

            fn growth(tokens: usize) -> (u64, u64) {
                (tokens as u64 * 62_336, tokens as u64 * 2_048)
            }

            fn admit(
                requested: Option<usize>,
                free: u64,
                ple: u64,
            ) -> Result<super::super::super::Qwen4MemoryAdmission, String> {
                qwen4_memory_admission(
                    CAPACITY,
                    requested,
                    free,
                    MTP_REQUEST,
                    ple,
                    QWEN4_MEMORY_HEADROOM_BYTES,
                    growth,
                )
            }

            #[test]
            fn halo_256k_serve_fits_by_shrinking_ple() {
                assert_eq!(growth(CAPACITY), (16_341_008_384, 536_870_912));
                for requested in [Some(CAPACITY), None] {
                    let admission = admit(requested, FREE, PLE).unwrap();
                    assert_eq!(admission.max_seq, 262_144);
                    assert_eq!(admission.card_cap, 262_144);
                    assert_eq!(admission.ple_budget, 15_032_385_536);
                    assert_eq!(admission.resident_ple, 14_411_341_760);
                    assert!(admission.ple_shrunk());
                    // The shrunk PLE takes the card to exactly its free memory.
                    assert_eq!(admission.required(), FREE);
                }
            }

            #[test]
            fn halo_256k_refuses_when_the_context_itself_does_not_fit() {
                let free = 19_000_000_000;
                let error = admit(Some(CAPACITY), free, PLE).unwrap_err();
                assert!(error.contains("max_seq 262144 does not fit"), "{error}");
                // The cap is the largest context that fits with PLE 0.
                let cap = 242_523;
                let total = |tokens: usize| {
                    let (context, gather) = growth(tokens);
                    context + gather + MTP_REQUEST + QWEN4_MEMORY_HEADROOM_BYTES
                };
                assert!(total(cap) <= free);
                assert!(total(cap + 1) > free);
                assert!(error.contains(&format!("at most {cap}")), "{error}");
                assert!(
                    error.contains("needs 20263256128 bytes free after load"),
                    "{error}"
                );
                assert!(!error.contains("PLE prewarm budget"), "{error}");
                // The cap does not depend on the requested PLE budget.
                for ple in [0, PLE, u64::MAX] {
                    assert_eq!(admit(None, free, ple).unwrap().card_cap, cap);
                }
                let auto = admit(None, free, PLE).unwrap();
                assert_eq!(auto.max_seq, cap);
                // The 22,336 bytes the cap leaves free are all the PLE gets.
                assert_eq!(auto.resident_ple, 22_336);
                assert!(auto.ple_shrunk());
            }

            #[test]
            fn halo_256k_keeps_the_full_ple_when_everything_fits() {
                let free = 40u64 << 30;
                let admission = admit(Some(CAPACITY), free, PLE).unwrap();
                assert_eq!(admission.max_seq, 262_144);
                assert_eq!(admission.resident_ple, 15_032_385_536);
                assert_eq!(admission.ple_budget, 15_032_385_536);
                assert!(!admission.ple_shrunk());
                assert_eq!(admission.required(), 20_263_256_128 + PLE);
            }
        }
    }

    /// Strix Halo (gfx1151, 121 GiB shared host/GTT) admission of the
    /// Flash-Next geometry with the opt-in QSA F16 arena, against the
    /// measured free memory and the resident PLE budget. Growth comes from
    /// the real `Qwen4Config` (48 layers, every 4th full attention = 12 QSA
    /// layers, 2 KV heads x head_dim 256, 1 index head x 128, compress 4),
    /// row-exact like `Qwen4State::context_growth_bytes`; the gathered
    /// workspace is the real `qsa_gathered_wmma_scratch_bytes` when the
    /// arena is off (with it on the route does not need the shared workspace).
    mod qwen4_halo_arena {
        use super::super::{
            qwen4_context_sequence, qwen4_memory_admission, qwen4_requested_context,
            QWEN4_MEMORY_HEADROOM_BYTES,
        };
        use hipfire_arch_qwen4::config::{
            Qwen4Config, ARCHITECTURE_NAME, MODEL_TYPE, TEXT_MODEL_TYPE,
        };
        use rdna_compute::tensor_ops::{qsa_gathered_wmma_scratch_bytes, QsaStateLayout};

        const MIB: u64 = 1 << 20;
        const CAPACITY: usize = 262_144;
        /// Free device memory after the load (min of HIP free and
        /// MemAvailable + TTM pool).
        const FREE: u64 = 33_605 * MIB;
        /// Resident PLE budget: `ple_prewarm_budget_for(Auto, 23,038 MiB
        /// MemAvailable)` = 23,038 - 8,192 MiB (below the 15 GiB cap).
        const PLE: u64 = 14_846 * MIB;
        /// Free device memory with the whole PLE budget already taken out:
        /// what a context must fit in when the PLE page cache yields to it
        /// (18,759 MiB, the card the pre-shrink admission refused on).
        const TIGHT_FREE: u64 = FREE - PLE;

        fn config() -> Qwen4Config {
            let layers: Vec<_> = (0..48)
                .map(|idx| {
                    if idx % 4 == 3 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                })
                .collect();
            // Parsed from text: a `json!` literal this size overflows the
            // macro's recursion limit.
            let layers = serde_json::to_string(&layers).unwrap();
            let text = r#"{
                "architectures": ["@ARCH@"],
                "model_type": "@MODEL@",
                "text_config": {
                    "model_type": "@TEXT@",
                    "dtype": "bfloat16",
                    "hidden_size": 2560,
                    "vocab_size": 248320,
                    "num_hidden_layers": 48,
                    "max_position_embeddings": 262144,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "partial_rotary_factor": 0.25,
                    "rope_parameters": {"rope_theta": 10000000.0},
                    "attention_bias": false,
                    "layer_types": @LAYERS@,
                    "full_attention_interval": 4,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 48,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "mamba_ssm_dtype": "float32",
                    "indexer_n_heads": 4,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 128,
                    "indexer_budget": 2048,
                    "indexer_compress_ratio": 4,
                    "num_experts": 512,
                    "num_experts_per_tok": 10,
                    "moe_intermediate_size": 640,
                    "shared_expert_intermediate_size": 640,
                    "norm_topk_prob": true,
                    "hc_count": 4,
                    "hc_lowrank": 320,
                    "ple_layer_ids": [2],
                    "ple_conv_kernel_size": 4,
                    "ple_embed_dim": 2560,
                    "split_ngram_parts": 128,
                    "heads_per_ngram": 8,
                    "ngram_size": 3,
                    "ngram_vocab_size_base": 20000000,
                    "make_ngram_vocab_size_divisible_by": 128,
                    "eos_token_id": 248044,
                    "tie_word_embeddings": false,
                    "mtp_num_hidden_layers": 1,
                    "mtp_use_dedicated_embeddings": false,
                    "output_gate_type": "sigmoid",
                    "mtp": {
                        "hybrid": true,
                        "layer_types": ["full_attention"],
                        "num_hidden_layers": 1,
                        "rope_theta": 10000000.0
                    }
                }
            }"#
            .replace("@ARCH@", ARCHITECTURE_NAME)
            .replace("@MODEL@", MODEL_TYPE)
            .replace("@TEXT@", TEXT_MODEL_TYPE)
            .replace("@LAYERS@", &layers);
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            Qwen4Config::from_value(&value).expect("Flash-Next geometry")
        }

        /// `(context, gather)` growth of the target's QSA layers through
        /// `tokens` (nothing mapped yet, no native MTP head: the receipt's
        /// 20,352 MiB): per layer the rows `tokens` need, from the real
        /// `qsa_context_arena_bytes` (pooled keys by `ceil(t / 4)`, the F16
        /// arena rounded to four tokens), as `Qwen4State::context_growth_bytes`
        /// counts them.
        fn growth(arena: bool) -> impl Fn(usize) -> (u64, u64) {
            growth_with(arena, false)
        }

        /// [`growth`] with the pooled BF16 mirror (`pooled_bf16`) on or off:
        /// the mirror adds `ceil(t / 4)` blocks of 128 BF16 channels per layer.
        fn growth_with(arena: bool, mirror: bool) -> impl Fn(usize) -> (u64, u64) {
            let config = config();
            assert_eq!(config.n_full_layers(), 12);
            let layout = QsaStateLayout {
                f16_arena: arena,
                pooled_bf16: mirror,
                ..QsaStateLayout::F32
            };
            let layers = config.n_full_layers() as u64;
            let kv_heads = config.num_key_value_heads;
            move |tokens| {
                let tokens = tokens.min(CAPACITY);
                let gather = if arena {
                    0
                } else {
                    qsa_gathered_wmma_scratch_bytes(kv_heads, tokens).unwrap() as u64
                };
                let context =
                    layers * config.qsa_context_arena_bytes(tokens, layout).unwrap() as u64;
                (context, gather)
            }
        }

        fn admit(
            requested: Option<usize>,
            arena: bool,
            resident_ple: u64,
        ) -> Result<super::super::Qwen4MemoryAdmission, String> {
            admit_at(FREE, requested, arena, resident_ple)
        }

        fn admit_at(
            free: u64,
            requested: Option<usize>,
            arena: bool,
            resident_ple: u64,
        ) -> Result<super::super::Qwen4MemoryAdmission, String> {
            qwen4_memory_admission(
                CAPACITY,
                requested,
                free,
                0,
                resident_ple,
                QWEN4_MEMORY_HEADROOM_BYTES,
                growth(arena),
            )
        }

        #[test]
        fn config_costs_are_the_expected_halo_figures() {
            let (with_arena, _) = growth(true)(CAPACITY);
            let (plain, gather) = growth(false)(CAPACITY);
            assert_eq!(plain, 14_208 * MIB);
            assert_eq!(gather, 512 * MIB);
            assert_eq!(with_arena, 20_352 * MIB);
            assert_eq!(with_arena - plain, 6_144 * MIB);
            // Row-exact: 12 x (4608 t + 512 ceil(t/4) + 8192 ceil(t/4)).
            let cost = |t: u64| 12 * (4608 * t + 512 * t.div_ceil(4) + 8192 * t.div_ceil(4));
            for t in [215_245u64, 215_246, 215_247, 215_248, CAPACITY as u64] {
                assert_eq!(growth(true)(t as usize).0, cost(t), "{t}");
            }
            assert_eq!(cost(215_245), 17_522_743_296);
            assert_eq!(cost(215_246), 17_522_798_592);
        }

        #[test]
        fn halo_arena_context_fits_by_shrinking_ple() {
            // Without any PLE: 20,352 + 2,048 <= 33,605 MiB.
            let admission = admit(Some(CAPACITY), true, 0).unwrap();
            assert_eq!(admission.max_seq, CAPACITY);
            assert_eq!(admission.card_cap, CAPACITY);
            assert_eq!(admission.required(), (20_352 + 2_048) * MIB);
            assert!(!admission.ple_shrunk());
            // The requested 14,846 MiB PLE budget on top would take it over
            // the card (20,352 + 2,048 + 14,846 = 37,246 MiB > 33,605 MiB by
            // 3,641 MiB); the context takes precedence and the PLE shrinks to
            // the 11,205 MiB the card has left.
            assert_eq!((20_352 + 2_048 + 14_846) * MIB - FREE, 3_641 * MIB);
            let admission = admit(Some(CAPACITY), true, PLE).unwrap();
            assert_eq!(admission.max_seq, CAPACITY);
            assert_eq!(admission.card_cap, CAPACITY);
            assert_eq!(admission.ple_budget, PLE);
            assert_eq!(admission.resident_ple, 11_205 * MIB);
            assert!(admission.ple_shrunk());
            assert_eq!(admission.required(), FREE);
            // Auto resolves to the same whole context and PLE.
            assert_eq!(admit(None, true, PLE).unwrap(), admission);
        }

        #[test]
        fn halo_arena_context_over_the_card_is_refused_with_exact_cap() {
            let error = admit_at(TIGHT_FREE, Some(CAPACITY), true, PLE).unwrap_err();
            assert_eq!(TIGHT_FREE - QWEN4_MEMORY_HEADROOM_BYTES, 17_522_753_536);
            assert!(
                error.contains("max_seq 262144 does not fit device memory"),
                "{error}"
            );
            assert!(error.contains("at most 215245"), "{error}");
            for part in [
                format!("needs {} bytes free after load", (20_352 + 2_048) * MIB),
                format!("{} bytes QSA context incl. any F16 arena", 20_352 * MIB),
                "0 bytes QSA gather workspace".to_string(),
                "0 bytes native MTP request buffers".to_string(),
                format!("= {} bytes growth", 20_352 * MIB),
                format!("{} bytes headroom", QWEN4_MEMORY_HEADROOM_BYTES),
                format!("{TIGHT_FREE} bytes is free after load"),
            ] {
                assert!(error.contains(&part), "{part}: {error}");
            }
            assert!(
                error.contains(
                    "with the current free host memory the context fits up to 215245 tokens"
                ),
                "{error}"
            );
            assert!(
                error.contains("this limit moves with free host memory)"),
                "{error}"
            );
            assert!(!error.contains("PLE prewarm budget"), "{error}");
        }

        #[test]
        fn halo_arena_card_cap_is_the_largest_fit() {
            let admission = admit_at(TIGHT_FREE, None, true, PLE).unwrap();
            assert_eq!(admission.card_cap, 215_245);
            assert_eq!(admission.max_seq, 215_245);
            // The cap leaves 10,240 bytes: all the PLE the context allows.
            assert_eq!(admission.ple_budget, PLE);
            assert_eq!(admission.resident_ple, 10_240);
            assert!(admission.ple_shrunk());
            assert_eq!(admission.required(), TIGHT_FREE);
            let next = growth(true)(215_246).0 + QWEN4_MEMORY_HEADROOM_BYTES;
            assert_eq!(next - TIGHT_FREE, 45_056);
            // The cap does not depend on the requested PLE budget.
            for ple in [0, PLE, u64::MAX] {
                assert_eq!(
                    admit_at(TIGHT_FREE, None, true, ple).unwrap().card_cap,
                    215_245
                );
            }
            // An explicit context at the cap is honored, one past it refuses.
            assert_eq!(
                admit_at(TIGHT_FREE, Some(215_245), true, PLE)
                    .unwrap()
                    .max_seq,
                215_245
            );
            assert!(admit_at(TIGHT_FREE, Some(215_246), true, PLE).is_err());
        }

        /// The default-on pooled BF16 mirror is charged row-exact
        /// (`256 * ceil(t / 4)` bytes per QSA layer) in the growth the
        /// admission sizes the context against.
        #[test]
        fn halo_pooled_bf16_mirror_is_counted_in_the_card_cap() {
            let off = growth_with(true, false);
            let on = growth_with(true, true);
            for t in [1usize, 4, 5, 215_245, 215_246, CAPACITY] {
                let t_u = t as u64;
                assert_eq!(on(t).0 - off(t).0, 12 * 256 * t_u.div_ceil(4), "{t}");
            }
            assert_eq!(on(CAPACITY).0 - off(CAPACITY).0, 192 * MIB);
            let admission = qwen4_memory_admission(
                CAPACITY,
                None,
                TIGHT_FREE,
                0,
                PLE,
                QWEN4_MEMORY_HEADROOM_BYTES,
                &on,
            )
            .unwrap();
            let cap = admission.card_cap;
            assert!(cap < 215_245, "the mirror lowers the cap: {cap}");
            let total = |t: usize| on(t).0 + on(t).1 + QWEN4_MEMORY_HEADROOM_BYTES;
            assert!(total(cap) <= TIGHT_FREE);
            assert!(total(cap + 1) > TIGHT_FREE);
            let error = qwen4_memory_admission(
                CAPACITY,
                Some(CAPACITY),
                TIGHT_FREE,
                0,
                PLE,
                QWEN4_MEMORY_HEADROOM_BYTES,
                &on,
            )
            .unwrap_err();
            assert!(error.contains(&format!("at most {cap}")), "{error}");
            // On the measured card the whole context fits with the mirror
            // counted: the PLE shrinks to 33,605 - 20,544 - 2,048 MiB.
            let whole = qwen4_memory_admission(
                CAPACITY,
                Some(CAPACITY),
                FREE,
                0,
                PLE,
                QWEN4_MEMORY_HEADROOM_BYTES,
                &on,
            )
            .unwrap();
            assert_eq!(whole.context_growth, 20_544 * MIB);
            assert_eq!(whole.resident_ple, 11_013 * MIB);
            assert!(whole.ple_shrunk());
        }

        #[test]
        fn halo_without_the_arena_accepts_the_whole_context() {
            for requested in [None, Some(CAPACITY)] {
                let admission = admit(requested, false, PLE).unwrap();
                assert_eq!(admission.max_seq, CAPACITY);
                assert_eq!(admission.card_cap, CAPACITY);
                assert_eq!(admission.context_growth, 14_208 * MIB);
                assert_eq!(admission.gather_growth, 512 * MIB);
                // 14,208 + 512 + 14,846 + 2,048 = 31,614 MiB <= 33,605 MiB:
                // the whole PLE budget is kept.
                assert_eq!(admission.resident_ple, PLE);
                assert!(!admission.ple_shrunk());
                assert_eq!(admission.required(), 31_614 * MIB);
            }
        }

        #[test]
        fn discrete_arch_resolves_no_sequence_and_keeps_the_explicit_context() {
            const KV: &str = "bf16";
            let model_ctx = 262_144;
            for arch in ["gfx1100", "gfx1201"] {
                let unified = hipfire_config::is_unified_memory_arch(arch);
                assert!(!unified, "{arch}");
                // An omitted max_seq is the default context, an explicit
                // 262144 is kept; neither resolves a memory-admitted sequence.
                assert_eq!(
                    qwen4_requested_context(unified, 0),
                    hipfire_arch_qwen4::QWEN4_DEFAULT_CONTEXT
                );
                assert_eq!(qwen4_requested_context(unified, CAPACITY), CAPACITY);
                assert!(qwen4_context_sequence(unified, 0, model_ctx, KV).is_none());
                assert!(qwen4_context_sequence(unified, CAPACITY, model_ctx, KV).is_none());
            }
            // Halo resolves a sequence: omitted is pending at the model
            // context, explicit is the user's bound (checked after load).
            let halo = hipfire_config::is_unified_memory_arch("gfx1151");
            assert!(halo);
            assert_eq!(qwen4_requested_context(halo, 0), 0);
            let pending = qwen4_context_sequence(halo, 0, model_ctx, KV).unwrap();
            assert_eq!((pending.max_seq, pending.bound), (model_ctx, "pending"));
            let user = qwen4_context_sequence(halo, CAPACITY, model_ctx, KV).unwrap();
            assert_eq!((user.max_seq, user.bound), (CAPACITY, "user"));
            assert_eq!(user.card_cap, 0);
        }

        #[test]
        fn halo_free_is_the_gtt_clamp_of_the_measured_host_memory() {
            use rdna_compute::uma_memory::{device_free_from, DeviceMemory};
            // 121 GiB GTT-backed APU (1 GiB carve-out): hipMemGetInfo still
            // shows 40,000 MiB free, MemAvailable + TTM pool only 33,605 MiB.
            let halo = DeviceMemory {
                device_free: 40_000 * MIB,
                device_total: 121 << 30,
                uma: true,
                carveout_total: Some(1 << 30),
                host_available: Some(FREE),
            };
            assert_eq!(device_free_from(halo), Some(FREE));
            // The host side unreadable: refuse to size blind.
            let blind = DeviceMemory {
                host_available: None,
                ..halo
            };
            assert_eq!(device_free_from(blind), None);
            // A carve-out APU and a discrete card trust hipMemGetInfo.
            let carve = DeviceMemory {
                carveout_total: Some(121 << 30),
                ..halo
            };
            assert_eq!(device_free_from(carve), Some(40_000 * MIB));
            let discrete = DeviceMemory { uma: false, ..halo };
            assert_eq!(device_free_from(discrete), Some(40_000 * MIB));
        }
    }

    /// `hipfire fit`'s head-weight charge against the device bytes a real
    /// load of the published head takes (MTP-AUTO S0 census, free(no head) -
    /// free(head) at an identical authored context): 232,783,872 B on gfx1201;
    /// 411,041,792 B on gfx1100, where the load also slices a 65,536-row draft
    /// lm_head out of the `mq4-xts` trunk's. The head's allocations above
    /// 1 MiB match byte for byte; its seven small tensors (104,448 B, charged
    /// 110,592 B at 4 KiB) come out of ROCr's small-allocation pool, which a
    /// free-VRAM difference does not see, so the charge exceeds the
    /// measurement by exactly them. Needs the published files:
    /// `MTP_SIDE_TEST_TRUNK=<dir>/qwen3.8-27b.mq4-xts` with
    /// `qwen3.8-27b.mtp` beside it; run with `--ignored`.
    #[test]
    #[ignore]
    fn qwen35_mtp_side_head_weights_match_the_measured_loads() {
        let trunk = std::path::PathBuf::from(
            std::env::var("MTP_SIDE_TEST_TRUNK").expect("MTP_SIDE_TEST_TRUNK"),
        );
        let (head, offset) = qwen35_mtp_head_location(&trunk, None).expect("head beside the trunk");
        let source =
            ModelSource::Hfq(hipfire_runtime::hfq::HfqFile::open(&trunk).expect("open trunk"));
        let small_pool: u64 = hipfire_runtime::hfq::HfqFile::open_at_offset(&head, offset)
            .expect("open head")
            .tensor_infos()
            .iter()
            .filter(|t| t.data_size <= 1 << 20)
            .map(|t| hip_bridge::device_alloc_charge(t.data_size) as u64)
            .sum();
        assert_eq!(small_pool, 110_592);
        let spec = SpecLoadCfg::default();
        for (arch, measured) in [("gfx1201", 232_783_872u64), ("gfx1100", 411_041_792)] {
            let side =
                qwen35_mtp_side(&source, &head, offset, &spec, 32_768, arch).expect("head side");
            eprintln!("{arch}: {side:?}");
            assert_eq!(
                side.head_weights + side.draft_vocab,
                measured + small_pool,
                "{arch}"
            );
        }
    }
}

#[cfg(test)]
mod topology_caps_tests {
    use super::*;
    use crate::{EpCaps, PpBenchRoute, PpCaps, PpExecutor, TopologyCaps, TpCaps};
    use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};
    use hipfire_runtime::loader_api::{topology_refusal, TopologyAxis};

    /// Every registered carrier's declaration, by name. A carrier absent from
    /// the table must declare nothing.
    fn expected(name: &str) -> TopologyCaps {
        match name {
            "qwen35" => TopologyCaps {
                pp: Some(PpCaps {
                    dir_sources: false,
                    max_degree: 8,
                    executor: PpExecutor::Legacy,
                    bench: PpBenchRoute::Qwen35Pp,
                }),
                ep: None,
                tp: Some(TpCaps { dir_sources: false }),
            },
            "qwen4" => TopologyCaps {
                pp: Some(PpCaps {
                    dir_sources: false,
                    max_degree: 8,
                    executor: PpExecutor::Mesh {
                        numerical_policy: QWEN4_PP_NUMERICAL_POLICY,
                        first_band_min_layers: QWEN4_PP_FIRST_BAND_MIN_LAYERS,
                    },
                    bench: PpBenchRoute::Qwen4Pp,
                }),
                ep: Some(EpCaps {
                    kill_switch_env: Some("HIPFIRE_QWEN4_EP"),
                }),
                tp: None,
            },
            "raon1_mini" => TopologyCaps {
                pp: Some(PpCaps {
                    dir_sources: false,
                    max_degree: 8,
                    executor: PpExecutor::Mesh {
                        numerical_policy: "raon-pp-cut-exact-v1",
                        first_band_min_layers: 1,
                    },
                    bench: PpBenchRoute::Carrier,
                }),
                ep: None,
                tp: None,
            },
            "deepseek4" | "minimax" => TopologyCaps {
                pp: None,
                ep: None,
                tp: Some(TpCaps { dir_sources: false }),
            },
            _ => TopologyCaps::default(),
        }
    }

    #[test]
    fn every_carriers_caps_are_the_documented_declaration() {
        let mut declaring = Vec::new();
        for carrier in crate::registry_carriers() {
            let caps = carrier.topology_caps();
            assert_eq!(caps, expected(carrier.name()), "{}", carrier.name());
            if caps != TopologyCaps::default() {
                declaring.push(carrier.name());
            }
        }
        declaring.sort_unstable();
        assert_eq!(
            declaring,
            ["deepseek4", "minimax", "qwen35", "qwen4", "raon1_mini"]
        );
    }

    #[test]
    fn a_carrier_without_caps_gets_exactly_the_uniform_sentence_per_axis() {
        for carrier in crate::registry_carriers() {
            let caps = carrier.topology_caps();
            for is_dir in [false, true] {
                for (axis, pp, tp, ep) in [
                    (TopologyAxis::Pipeline, 3, 1, 1),
                    (TopologyAxis::Tp, 1, 3, 1),
                    (TopologyAxis::Expert, 1, 1, 3),
                ] {
                    let verdict =
                        crate::topology_axes_refusal(carrier.name(), &caps, is_dir, pp, tp, ep);
                    if caps.declares(axis) {
                        continue;
                    }
                    assert_eq!(
                        verdict,
                        Err(topology_refusal(carrier.name(), axis, 3, is_dir)),
                        "{} {axis:?} dir={is_dir}",
                        carrier.name()
                    );
                }
            }
        }
    }

    #[test]
    fn qwen4_declares_no_tp_so_tp_gets_the_uniform_tp_sentence() {
        let carrier = crate::carrier_for(16).expect("qwen4 carrier");
        assert_eq!(
            crate::topology_axes_refusal("qwen4", &carrier.topology_caps(), false, 1, 2, 1),
            Err(topology_refusal("qwen4", TopologyAxis::Tp, 2, false))
        );
    }

    /// Raon declares the generic mesh pipeline route from its carrier alone:
    /// the front door passes an HFQ at any degree up to the bound, refuses a
    /// directory with the uniform sentence, and the generic admission yields
    /// the mesh and bands (no per-arch admission code).
    #[test]
    fn raon_pp_is_admitted_through_the_generic_mesh_branch() {
        let carrier = crate::carrier_for(19).expect("raon carrier");
        let caps = carrier.topology_caps();
        assert_eq!(
            crate::topology_axes_refusal("raon1_mini", &caps, false, 2, 1, 1),
            Ok(())
        );
        assert_eq!(
            crate::topology_axes_refusal("raon1_mini", &caps, true, 2, 1, 1),
            Err(topology_refusal(
                "raon1_mini",
                TopologyAxis::Pipeline,
                2,
                true
            ))
        );
        assert_eq!(
            crate::topology_axes_refusal("raon1_mini", &caps, false, 1, 2, 1),
            Err(topology_refusal("raon1_mini", TopologyAxis::Tp, 2, false))
        );
        assert_eq!(crate::pp_degree_refusal("raon1_mini", &caps, 8), Ok(()));
        assert!(crate::pp_degree_refusal("raon1_mini", &caps, 9).is_err());
        let Some(PpCaps {
            executor:
                PpExecutor::Mesh {
                    numerical_policy,
                    first_band_min_layers,
                },
            ..
        }) = caps.pp
        else {
            panic!("raon declares a mesh pipeline route");
        };
        let visible: Vec<AdmittedRank> = (0..2)
            .map(|i| AdmittedRank {
                logical: i,
                device_ordinal: i as i32,
                pci_bus_id: Some(format!("0000:{:02x}:00.0", i + 3)),
                arch: "gfx1201".to_string(),
            })
            .collect();
        let (mesh, bands) = admit_pp_mesh(
            "raon1_mini",
            numerical_policy,
            2,
            25,
            &visible,
            "gfx1201",
            false,
            EdgeTransportPolicy::Auto,
            &|_, _| false,
            None,
            first_band_min_layers,
        )
        .expect("raon pp2 admits");
        assert_eq!(mesh.ranks.len(), 2);
        // OutputCardLast: the primary device owns the last band.
        assert_eq!(mesh.ranks[1].device_ordinal, 0);
        let placement = bands.placement;
        assert_eq!(placement.stages(), 2);
        assert_eq!(placement.band(0).start, 0);
        assert_eq!(placement.band(1).end, 25);
        assert_eq!(placement.band(0).end, placement.band(1).start);
    }

    fn write_hfq(name: &str, arch_id: u32, metadata: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hipfire-tp-axis-{}-{}", std::process::id(), name));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.hfq"));
        let tensors = vec![HfqMemTensor {
            name: "model.embed_tokens.weight".into(),
            quant_type: 1,
            shape: vec![4, 4],
            group_size: 0,
            data: vec![0u8; 32],
        }];
        write_hfqm_package_mem(&path, arch_id, metadata, &tensors).unwrap();
        path
    }

    fn axis(arch_id: u32, name: &str, metadata: &str, tp: usize) -> Result<DimKind, String> {
        let path = write_hfq(name, arch_id, metadata);
        let source = ModelSource::from_path(path.to_str().unwrap()).unwrap();
        let result = crate::carrier_for(arch_id)
            .expect("carrier")
            .tp_mesh_axis(&source, tp);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(path.parent().unwrap());
        result
    }

    fn qwen35_metadata(num_experts: usize) -> String {
        format!(
            r#"{{"config":{{"text_config":{{"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":1000,"intermediate_size":4096,"num_experts":{num_experts},"num_experts_per_tok":2,"moe_intermediate_size":1024,"max_position_embeddings":131072}}}}}}"#
        )
    }

    #[test]
    fn qwen35_tp_axis_is_tp_for_dense_and_ep_for_moe() {
        assert_eq!(axis(5, "dense", &qwen35_metadata(0), 2), Ok(DimKind::Tp));
        assert_eq!(axis(5, "dense4", &qwen35_metadata(0), 4), Ok(DimKind::Tp));
        assert_eq!(axis(6, "moe2", &qwen35_metadata(8), 2), Ok(DimKind::Ep));
        assert_eq!(axis(6, "moe4", &qwen35_metadata(8), 4), Ok(DimKind::Ep));
    }

    #[test]
    fn qwen35_moe_keeps_its_topology_gate_in_tp_mesh_axis() {
        // tp must be 2|4 and divide the expert count; dense is not gated.
        let err = axis(6, "moe3", &qwen35_metadata(8), 3).unwrap_err();
        assert!(err.contains("EP supports tp=2|4"), "{err}");
        let err = axis(6, "moe-odd", &qwen35_metadata(6), 4).unwrap_err();
        assert!(err.contains("does not divide num_experts=6"), "{err}");
        assert_eq!(axis(5, "dense3", &qwen35_metadata(0), 3), Ok(DimKind::Tp));
    }

    #[test]
    fn deepseek4_and_minimax_tp_shard_the_expert_axis() {
        assert_eq!(axis(9, "ds4", "{}", 2), Ok(DimKind::Ep));
        assert_eq!(axis(10, "minimax", "{}", 4), Ok(DimKind::Ep));
    }

    #[test]
    fn a_carrier_without_tp_refuses_tp_mesh_axis_with_the_uniform_sentence() {
        // The default (reached only if a caller skipped the front door).
        let err = axis(19, "raon", "{}", 2).unwrap_err();
        assert_eq!(
            err,
            topology_refusal("raon1_mini", TopologyAxis::Tp, 2, false)
        );
    }
}

#[cfg(test)]
mod non_qwen4_ep_admission_tests {
    use super::*;
    use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};
    use hipfire_runtime::loader_api::{topology_refusal, TopologyAxis};

    /// LFM2-MoE (arch 11) carries a registered carrier that declares no
    /// pp/ep/tp route, so it exercises both non-Qwen4 topology branches.
    const UNDECLARED_ARCH: u32 = 11;

    fn write_fake_hfq(name: &str, arch_id: u32) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hipfire-ep-admit-{}-{}", std::process::id(), name));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.hfq"));
        let tensors = vec![HfqMemTensor {
            name: "model.embed_tokens.weight".into(),
            quant_type: 1,
            shape: vec![4, 4],
            group_size: 0,
            data: vec![0u8; 32],
        }];
        write_hfqm_package_mem(&path, arch_id, "{}", &tensors).unwrap();
        path
    }

    fn cleanup(path: &std::path::Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir(path.parent().unwrap());
    }

    fn admit(path: &std::path::Path, tp: usize, pp: usize) -> Result<SourceAdmission, String> {
        admit_source(
            path.to_str().unwrap(),
            tp,
            pp,
            KvBackendRequest::Automatic,
            None,
            "gfx1201",
            None,
            "auto",
            None,
            4096,
            KvBackendHints::without_device(),
        )
    }

    fn undeclared_family() -> String {
        crate::carrier_for(UNDECLARED_ARCH)
            .expect("lfm2moe carrier is registered")
            .name()
            .to_string()
    }

    #[test]
    fn ep_above_one_is_refused_in_the_single_pp_branch_before_the_pp_verdict() {
        let path = write_fake_hfq("ep-single", UNDECLARED_ARCH);
        TEST_EP_OVERRIDE.with(|cell| cell.set(Some(2)));
        // pp=2 would otherwise get the pipeline sentence: ep wins.
        for pp in [1usize, 2] {
            let err = admit(&path, 1, pp)
                .map(|_| ())
                .expect_err("ep=2 must refuse");
            assert_eq!(
                err,
                topology_refusal(&undeclared_family(), TopologyAxis::Expert, 2, false),
                "pp={pp}"
            );
        }
        TEST_EP_OVERRIDE.with(|cell| cell.set(None));
        cleanup(&path);
    }

    #[test]
    fn ep_above_one_is_refused_in_the_tp_branch_before_the_arch_allow_list() {
        let path = write_fake_hfq("ep-tp", UNDECLARED_ARCH);
        TEST_EP_OVERRIDE.with(|cell| cell.set(Some(4)));
        let err = admit(&path, 2, 1)
            .map(|_| ())
            .expect_err("ep=4 must refuse");
        assert_eq!(
            err,
            topology_refusal(&undeclared_family(), TopologyAxis::Expert, 4, false)
        );
        TEST_EP_OVERRIDE.with(|cell| cell.set(None));
        cleanup(&path);
    }

    #[test]
    fn tp_on_an_arch_without_a_route_gets_the_tp_sentence_with_the_family() {
        let path = write_fake_hfq("tp-undeclared", UNDECLARED_ARCH);
        TEST_EP_OVERRIDE.with(|cell| cell.set(Some(1)));
        let err = admit(&path, 2, 1)
            .map(|_| ())
            .expect_err("tp=2 must refuse");
        assert_eq!(
            err,
            topology_refusal(&undeclared_family(), TopologyAxis::Tp, 2, false)
        );
        assert!(err.starts_with("lfm2moe: "), "{err}");
        TEST_EP_OVERRIDE.with(|cell| cell.set(None));
        cleanup(&path);
    }

    #[test]
    fn ep_of_one_never_yields_the_expert_sentence() {
        let path = write_fake_hfq("pp-undeclared", UNDECLARED_ARCH);
        TEST_EP_OVERRIDE.with(|cell| cell.set(Some(1)));
        // pp=2 is refused by the geometry gate or the carrier, per the visible
        // device count of the host; either way it is not the expert refusal.
        let err = admit(&path, 1, 2)
            .map(|_| ())
            .expect_err("pp=2 must refuse");
        assert!(!err.contains("expert-parallel mode"), "{err}");
        assert!(
            err.contains("pp=2") || err.contains("topology.pp = 2"),
            "{err}"
        );
        TEST_EP_OVERRIDE.with(|cell| cell.set(None));
        cleanup(&path);
    }
}

#[cfg(test)]
mod qwen4_pp_admission_tests {
    use super::*;
    use hipfire_runtime::coproc::Mode;
    use hipfire_runtime::mesh_placement::EdgeTransport;

    fn rank(ordinal: i32, pci: Option<&str>, arch: &str) -> AdmittedRank {
        AdmittedRank {
            logical: ordinal as usize,
            device_ordinal: ordinal,
            pci_bus_id: pci.map(str::to_string),
            arch: arch.to_string(),
        }
    }

    fn visible(n: i32, arch: &str) -> Vec<AdmittedRank> {
        (0..n)
            .map(|i| rank(i, Some(&format!("0000:{:02x}:00.0", i + 3)), arch))
            .collect()
    }

    fn mesh(
        pp: usize,
        visible: &[AdmittedRank],
        policy: EdgeTransportPolicy,
        peer: bool,
        layers: Option<&str>,
    ) -> Result<(AdmittedMesh, PpBands), String> {
        admit_qwen4_pp_mesh(
            pp,
            1,
            1,
            48,
            visible,
            "gfx1100",
            false,
            policy,
            &move |_, _| peer,
            layers,
        )
    }

    #[test]
    fn transport_variable_truth_table() {
        assert_eq!(parse_mesh_transport(None), Ok(EdgeTransportPolicy::Auto));
        assert_eq!(
            parse_mesh_transport(Some("")),
            Ok(EdgeTransportPolicy::Auto)
        );
        assert_eq!(
            parse_mesh_transport(Some("auto")),
            Ok(EdgeTransportPolicy::Auto)
        );
        assert_eq!(
            parse_mesh_transport(Some(" peer ")),
            Ok(EdgeTransportPolicy::Peer)
        );
        assert_eq!(
            parse_mesh_transport(Some("host")),
            Ok(EdgeTransportPolicy::Host)
        );
        for bad in ["Peer", "p2p", "1", "host,peer"] {
            let error = parse_mesh_transport(Some(bad)).unwrap_err();
            assert!(error.contains(MESH_TRANSPORT_ENV), "{bad}: {error}");
        }
    }

    #[test]
    fn accepted_cell_binds_output_card_last_and_pins_the_ple_band() {
        for (pp, arch) in [(2usize, "gfx1100"), (6, "gfx1100"), (8, "gfx1100")] {
            let vis = visible(pp as i32, arch);
            let (mesh, bands) = mesh(pp, &vis, EdgeTransportPolicy::Auto, false, None).unwrap();
            assert_eq!(mesh.family, "qwen4");
            assert_eq!(mesh.numerical_policy, QWEN4_PP_NUMERICAL_POLICY);
            // Logical stage s < S-1 runs on visible device s+1; the last stage
            // (the output band) on visible device 0, PCI identity attached.
            for stage in 0..pp {
                let expected = (stage as i32 + 1) % pp as i32;
                assert_eq!(mesh.ranks[stage].logical, stage);
                assert_eq!(mesh.ranks[stage].device_ordinal, expected);
                assert_eq!(
                    mesh.ranks[stage].pci_bus_id.as_deref(),
                    Some(format!("0000:{:02x}:00.0", expected + 3).as_str())
                );
            }
            assert_eq!(mesh.ranks[pp - 1].device_ordinal, 0);
            assert_eq!(mesh.edges.len(), pp - 1);
            assert!(bands.explicit_counts.is_none());
            let placement = &bands.placement;
            assert_eq!(placement.stages(), pp);
            assert!(placement.band(0).len() >= 2);
            let counts: Vec<usize> = (0..pp).map(|s| placement.band(s).len()).collect();
            assert_eq!(counts.iter().sum::<usize>(), 48);
        }
        // gfx1201 is the other admitted architecture.
        let vis = visible(4, "gfx1201");
        assert!(admit_qwen4_pp_mesh(
            4,
            1,
            1,
            48,
            &vis,
            "gfx1201",
            false,
            EdgeTransportPolicy::Auto,
            &|_, _| false,
            None
        )
        .is_ok());
        // PP6 uniform split is 8 layers per stage (48 / 6).
        let vis = visible(6, "gfx1100");
        let (_, bands) = mesh(6, &vis, EdgeTransportPolicy::Auto, false, None).unwrap();
        assert_eq!(bands.placement.band(0), 0..8);
        // Only visible devices beyond the stage count are ignored.
        let vis = visible(8, "gfx1100");
        let (mesh8, _) = mesh(4, &vis, EdgeTransportPolicy::Auto, false, None).unwrap();
        assert_eq!(mesh8.ranks.len(), 4);
        assert_eq!(mesh8.ranks[3].device_ordinal, 0);
    }

    #[test]
    fn generic_counts_come_from_the_pp_layers_request() {
        let vis = visible(6, "gfx1100");
        let (_, bands) = mesh(
            6,
            &vis,
            EdgeTransportPolicy::Auto,
            false,
            Some("9,8,8,8,8,7"),
        )
        .unwrap();
        assert_eq!(bands.explicit_counts, Some(vec![9, 8, 8, 8, 8, 7]));
        assert_eq!(bands.placement.band(0), 0..9);
        assert_eq!(bands.placement.band(5), 41..48);
        let vis2 = visible(2, "gfx1100");
        let (_, bands) = mesh(2, &vis2, EdgeTransportPolicy::Auto, false, Some("2,46")).unwrap();
        assert_eq!(bands.placement.band(0), 0..2);
        // A first band under 2 layers cuts the PLE layer off the input band.
        for spec in ["1,47", "0,48"] {
            let error = mesh(2, &vis2, EdgeTransportPolicy::Auto, false, Some(spec)).unwrap_err();
            assert!(error.contains("topology.pp = 2"), "{spec}: {error}");
        }
        let error = mesh(2, &vis2, EdgeTransportPolicy::Auto, false, Some("1,47")).unwrap_err();
        assert!(error.contains("at least 2"), "{error}");
        // Count mismatches and wrong sums keep the generic verdicts.
        for spec in ["24", "24,24,0", "20,20", "a,b"] {
            let error = mesh(2, &vis2, EdgeTransportPolicy::Auto, false, Some(spec)).unwrap_err();
            assert!(
                error.contains("topology.pp = 2") && error.contains("HIPFIRE_PP_LAYERS"),
                "{spec}: {error}"
            );
        }
    }

    #[test]
    fn edge_policy_decides_each_directed_edge_with_no_fallback() {
        let vis = visible(4, "gfx1100");
        let transports = |policy, peer| {
            mesh(4, &vis, policy, peer, None)
                .map(|(mesh, _)| mesh.edges.iter().map(|e| e.transport).collect::<Vec<_>>())
        };
        // No byte-qualification evidence: auto is host-mapped.
        assert_eq!(
            transports(EdgeTransportPolicy::Auto, false).unwrap(),
            vec![EdgeTransport::HostMapped; 3]
        );
        assert_eq!(
            transports(EdgeTransportPolicy::Host, true).unwrap(),
            vec![EdgeTransport::HostMapped; 3]
        );
        // With evidence auto and peer pick peer.
        assert_eq!(
            transports(EdgeTransportPolicy::Auto, true).unwrap(),
            vec![EdgeTransport::Peer; 3]
        );
        assert_eq!(
            transports(EdgeTransportPolicy::Peer, true).unwrap(),
            vec![EdgeTransport::Peer; 3]
        );
        // A forced peer without evidence refuses, naming topology.pp and the variable.
        let error = transports(EdgeTransportPolicy::Peer, false).unwrap_err();
        assert!(
            error.contains("topology.pp = 4")
                && error.contains(MESH_TRANSPORT_ENV)
                && error.contains("peer-to-peer transfers between the pipeline GPUs"),
            "{error}"
        );
        // Edge ids are logical stage pairs.
        let (mesh, _) = mesh(4, &vis, EdgeTransportPolicy::Host, false, None).unwrap();
        let pairs: Vec<_> = mesh.edges.iter().map(|e| (e.src, e.dst)).collect();
        assert_eq!(pairs, vec![(0, 1), (1, 2), (2, 3)]);
    }

    #[test]
    fn every_mesh_refusal_names_topology_pp_before_side_effects() {
        let vis = visible(6, "gfx1100");
        let admit = |pp, tp, ep, v: &[AdmittedRank], arch: &str, emulated| {
            admit_qwen4_pp_mesh(
                pp,
                tp,
                ep,
                48,
                v,
                arch,
                emulated,
                EdgeTransportPolicy::Auto,
                &|_, _| false,
                None,
            )
            .map(|_| ())
        };
        assert!(admit(2, 1, 1, &vis, "gfx1100", false).is_ok());
        let mut refusals = vec![
            admit(1, 1, 1, &vis, "gfx1100", false),
            admit(9, 1, 1, &visible(9, "gfx1100"), "gfx1100", false),
            admit(2, 2, 1, &vis, "gfx1100", false),
            admit(2, 1, 2, &vis, "gfx1100", false),
            admit(2, 1, 1, &vis, "gfx1100", true),
            admit(7, 1, 1, &vis, "gfx1100", false),
        ];
        // Unknown PCI identity on any rank.
        let mut unknown = vis.clone();
        unknown[3].pci_bus_id = None;
        refusals.push(admit(6, 1, 1, &unknown, "gfx1100", false));
        // Mixed architectures; unadmitted architecture; daemon mismatch.
        let mut mixed = vis.clone();
        mixed[2].arch = "gfx1201".to_string();
        refusals.push(admit(6, 1, 1, &mixed, "gfx1100", false));
        refusals.push(admit(6, 1, 1, &visible(6, "gfx1151"), "gfx1151", false));
        refusals.push(admit(6, 1, 1, &visible(6, "gfx1030"), "gfx1030", false));
        refusals.push(admit(6, 1, 1, &vis, "gfx1201", false));
        // Duplicate PCI identity / ordinal.
        let mut dup = vis.clone();
        dup[4].pci_bus_id = dup[1].pci_bus_id.clone();
        refusals.push(admit(6, 1, 1, &dup, "gfx1100", false));
        let mut dup_ordinal = vis.clone();
        dup_ordinal[4].device_ordinal = 1;
        refusals.push(admit(6, 1, 1, &dup_ordinal, "gfx1100", false));
        for refusal in refusals {
            let error = refusal.unwrap_err();
            assert!(error.contains("topology.pp"), "{error}");
        }
        let error = admit(2, 1, 1, &vis[..1], "gfx1100", false).unwrap_err();
        assert!(error.contains("needs 2 visible devices"), "{error}");
        let mut unknown = vis.clone();
        unknown[1].pci_bus_id = None;
        let error = admit(2, 1, 1, &unknown, "gfx1100", false).unwrap_err();
        assert!(error.contains("PCI identity"), "{error}");
    }

    fn options_with(f: impl FnOnce(&mut SourceAdmissionOptions)) -> SourceAdmissionOptions {
        let mut options = SourceAdmissionOptions::default();
        f(&mut options);
        options
    }

    #[test]
    fn unsupported_load_options_are_refused_under_pp_only() {
        let cases: Vec<(&str, Option<&str>, SourceAdmissionOptions)> = vec![
            (
                "DFlash",
                Some("draft.hfq"),
                SourceAdmissionOptions::default(),
            ),
            ("DFlash", None, options_with(|o| o.spec.dflash = Some(true))),
            ("DSpark", None, options_with(|o| o.spec.dspark = Some(true))),
            (
                "n-gram drafting",
                None,
                options_with(|o| o.spec.ngram_draft = Some(true)),
            ),
            ("adaptive KV", None, options_with(|o| o.kv_adaptive = true)),
            ("EAGLE", None, options_with(|o| o.eagle_drafter = true)),
            (
                "experts-per-token",
                None,
                options_with(|o| o.expert_count_override = true),
            ),
            (
                "compute placement",
                None,
                options_with(|o| o.non_single_compute = true),
            ),
        ];
        assert_eq!(
            qwen4_pp_option_refusal(2, None, &SourceAdmissionOptions::default()),
            Ok(())
        );
        for (name, draft, options) in cases {
            let error = qwen4_pp_option_refusal(2, draft, &options).unwrap_err();
            assert!(
                error.contains("topology.pp = 2") && error.contains(name),
                "{name}: {error}"
            );
            // Single and EP never see the PP refusal.
            assert_eq!(
                qwen4_pp_option_refusal(1, draft, &options),
                Ok(()),
                "{name}"
            );
        }
        // Explicit `off` values are accepted.
        let off = options_with(|o| {
            o.spec.mtp = Some(false);
            o.spec.dflash = Some(false);
            o.spec.dspark = Some(false);
            o.spec.ngram_draft = Some(false);
        });
        assert_eq!(qwen4_pp_option_refusal(8, None, &off), Ok(()));
    }

    #[test]
    fn qwen4_spill_policy_after_the_floor_gate_is_unchanged_for_flash_next() {
        let with = |mtp| SpecLoadCfg {
            mtp,
            ..SpecLoadCfg::default()
        };
        // Fully resident: the head stays attached unless explicitly off.
        for arch in ["gfx1100", "gfx1151", "gfx1201"] {
            assert!(
                qwen4_mtp_with_host_mapped_experts(with(None), arch, 0),
                "{arch}"
            );
            assert!(
                qwen4_mtp_with_host_mapped_experts(with(Some(true)), arch, 0),
                "{arch}"
            );
            assert!(
                !qwen4_mtp_with_host_mapped_experts(with(Some(false)), arch, 0),
                "{arch}"
            );
        }
        // Host-mapped experts: `auto` keeps the head only on the admitted gfx1100/gfx1201;
        // explicit `on` attaches everywhere; `off` never.
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(None),
            "gfx1201",
            24
        ));
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(None),
            "gfx1100",
            24
        ));
        assert!(!qwen4_mtp_with_host_mapped_experts(
            with(None),
            "gfx1151",
            24
        ));
        assert!(qwen4_mtp_with_host_mapped_experts(
            with(Some(true)),
            "gfx1100",
            24
        ));
        assert!(!qwen4_mtp_with_host_mapped_experts(
            with(Some(false)),
            "gfx1201",
            24
        ));
    }

    #[test]
    fn qwen4_mtp_off_reason_labels_exactly_the_declined_arms() {
        for mtp in [None, Some(true), Some(false)] {
            for retained in [false, true] {
                for floor in [false, true] {
                    if qwen4_native_mtp_for_floor(mtp, retained, floor) == Ok(false) {
                        let reason = qwen4_mtp_off_reason(mtp, retained, floor);
                        assert_ne!(
                            reason, "declined by policy",
                            "unlabelled decline for ({mtp:?}, {retained}, {floor})"
                        );
                    }
                }
            }
        }
        assert_eq!(
            qwen4_mtp_off_reason(None, true, true),
            "MQ4R-SKU retained replay path"
        );
        assert_eq!(
            qwen4_mtp_off_reason(None, false, false),
            "no measured AR floor (speculation.mtp=auto)"
        );
        assert_eq!(
            qwen4_mtp_off_reason(Some(false), false, true),
            "speculation.mtp=off"
        );
    }

    #[test]
    fn qwen4_native_mtp_auto_follows_the_declared_floor_and_explicit_on_ignores_it() {
        // (mtp, retained, floor) -> verdict.
        // The Qwen4 producer's own declaration admits auto on the non-retained load.
        assert!(hipfire_arch_qwen4::MTP_MEASURED_AR_FLOOR);
        assert_eq!(
            qwen4_native_mtp_for_floor(None, false, hipfire_arch_qwen4::MTP_MEASURED_AR_FLOOR),
            Ok(true)
        );
        // A producer without the floor keeps `auto` AR, retained or not.
        for retained in [false, true] {
            assert_eq!(qwen4_native_mtp_for_floor(None, retained, false), Ok(false));
        }
        // The retained default keeps `auto` AR even with the floor.
        assert_eq!(qwen4_native_mtp_for_floor(None, true, true), Ok(false));
        // Explicit `on` ignores the floor declaration; retained still refuses it.
        for floor in [false, true] {
            assert_eq!(
                qwen4_native_mtp_for_floor(Some(true), false, floor),
                Ok(true)
            );
            assert!(qwen4_native_mtp_for_floor(Some(true), true, floor).is_err());
            assert_eq!(
                qwen4_native_mtp_for_floor(Some(false), false, floor),
                Ok(false)
            );
            assert_eq!(
                qwen4_native_mtp_for_floor(Some(false), true, floor),
                Ok(false)
            );
        }
    }

    #[test]
    fn only_the_qwen4_carrier_declares_a_measured_ar_floor() {
        // Capability is declared by the producer, defaulting false: Qwen3.5/3.6
        // and DeepSeek V4 (native MTP without a floor) must auto -> AR, and every
        // other carrier keeps the trait default.
        for carrier in crate::registry_carriers() {
            let expected = carrier.claims_arch_id(hipfire_arch_qwen4::ARCH_ID, false);
            assert_eq!(
                carrier.mtp_measured_ar_floor(),
                expected,
                "{} floor declaration",
                carrier.name()
            );
        }
        assert!(!hipfire_arch_qwen35::MTP_MEASURED_AR_FLOOR);
        assert!(!hipfire_arch_deepseek4::MTP_MEASURED_AR_FLOOR);
        for arch_id in [5u32, 6, 9] {
            let carrier = crate::carrier_for(arch_id).expect("carrier");
            assert!(!carrier.mtp_measured_ar_floor(), "arch {arch_id}");
        }
        assert!(crate::carrier_for(hipfire_arch_qwen4::ARCH_ID)
            .expect("qwen4 carrier")
            .mtp_measured_ar_floor());
    }

    #[test]
    fn native_mtp_under_pp_is_explicit_only_and_ar_otherwise() {
        let with = |mtp| SpecLoadCfg {
            mtp,
            ..SpecLoadCfg::default()
        };
        for pp in [2usize, 6, 8] {
            assert!(!qwen4_mtp_requested(with(None), pp, 1));
            assert!(!qwen4_mtp_requested(with(Some(false)), pp, 1));
            assert!(qwen4_mtp_requested(with(Some(true)), pp, 1));
        }
        assert!(qwen4_mtp_requested(with(None), 1, 1));
        // The request boundary admits MTP on a PP mesh and still refuses the
        // meshes it never admitted.
        for pp in 2..=8usize {
            let mesh = hipfire_arch_qwen4::EffectiveMesh::new(pp, 1, 1);
            assert!(qwen4_request_admission(mesh, InputModality::Text, false).is_ok());
            assert!(qwen4_request_admission(mesh, InputModality::Text, true).is_ok());
        }
        for (pp, tp, ep) in [(2, 2, 1), (2, 1, 2), (9, 1, 1)] {
            let mesh = hipfire_arch_qwen4::EffectiveMesh::new(pp, tp, ep);
            assert!(qwen4_request_admission(mesh, InputModality::Text, false).is_err());
            assert!(qwen4_request_admission(mesh, InputModality::Text, true).is_err());
        }
    }

    #[test]
    fn pp_mtp_ngram_refusal_truth_table() {
        for pp in [1usize, 2, 8] {
            for native_mtp in [false, true] {
                for explicit_on in [false, true] {
                    let result = qwen4_pp_mtp_ngram_refusal(pp, native_mtp, explicit_on);
                    if pp > 1 && native_mtp && explicit_on {
                        // Only an explicit `on` next to native MTP on a mesh refuses.
                        let error = result.unwrap_err();
                        assert!(
                            error.contains(&format!("topology.pp = {pp}"))
                                && error.contains("n-gram"),
                            "pp {pp}: {error}"
                        );
                    } else {
                        // Single, AR (native MTP off) and `auto`/`off` are untouched.
                        assert_eq!(
                            result,
                            Ok(()),
                            "pp {pp} native {native_mtp} explicit {explicit_on}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_other_speculator_stays_refused_next_to_pp_native_mtp() {
        // Native MTP alone is admitted under PP; each other speculation
        // mechanism still refuses, also when native MTP is requested too.
        let mtp = options_with(|o| o.spec.mtp = Some(true));
        assert_eq!(qwen4_pp_option_refusal(2, None, &mtp), Ok(()));
        let refused: Vec<(&str, Option<&str>, SourceAdmissionOptions)> = vec![
            ("DFlash", Some("draft.hfq"), mtp),
            (
                "DFlash",
                None,
                options_with(|o| {
                    o.spec.mtp = Some(true);
                    o.spec.dflash = Some(true);
                }),
            ),
            (
                "DSpark",
                None,
                options_with(|o| {
                    o.spec.mtp = Some(true);
                    o.spec.dspark = Some(true);
                }),
            ),
            (
                "n-gram drafting",
                None,
                options_with(|o| {
                    o.spec.mtp = Some(true);
                    o.spec.ngram_draft = Some(true);
                }),
            ),
        ];
        for (name, draft, options) in refused {
            let error = qwen4_pp_option_refusal(4, draft, &options).unwrap_err();
            assert!(
                error.contains("topology.pp = 4") && error.contains(name),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn environment_requests_the_pp_route_cannot_run_are_refused() {
        let none = |_: &str| -> Option<String> { None };
        let ok = |env: &dyn Fn(&str) -> Option<String>, npu, disk| {
            qwen4_pp_env_refusal(2, env, npu, disk)
        };
        assert_eq!(ok(&none, Mode::Off, 0), Ok(()));
        assert_eq!(ok(&none, Mode::Auto, 0), Ok(()));
        let set = |name: &'static str, value: &'static str| {
            move |query: &str| (query == name).then(|| value.to_string())
        };
        let refused: Vec<(&str, Result<(), String>)> = vec![
            (
                "HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS",
                ok(
                    &set("HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS", "auto"),
                    Mode::Off,
                    0,
                ),
            ),
            (
                "HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS",
                ok(&set("HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS", "0"), Mode::Off, 0),
            ),
            (
                "HIPFIRE_QWEN4_EXPERT_HOTSET",
                ok(&set("HIPFIRE_QWEN4_EXPERT_HOTSET", "/tmp/x"), Mode::Off, 0),
            ),
            (
                hipfire_arch_qwen4::gpu_forward::QWEN4_EXPERT_STAGE_ENV,
                ok(
                    &set(hipfire_arch_qwen4::gpu_forward::QWEN4_EXPERT_STAGE_ENV, "1"),
                    Mode::Off,
                    0,
                ),
            ),
            (
                "HIPFIRE_QWEN4_TURN_SNAPSHOTS",
                ok(&set("HIPFIRE_QWEN4_TURN_SNAPSHOTS", "1"), Mode::Off, 0),
            ),
            ("session_cache_disk_bytes", ok(&none, Mode::Off, 1)),
            ("fusions.npu_trunk = on", ok(&none, Mode::On, 0)),
            ("fusions.npu_trunk = emulate", ok(&none, Mode::Emulate, 0)),
        ];
        for (name, result) in refused {
            let error = result.unwrap_err();
            assert!(
                error.contains("topology.pp = 2") && error.contains(name),
                "{name}: {error}"
            );
        }
        // Explicit off values are accepted (hotset 0, stage 0, snapshots 0).
        for (name, value) in [
            ("HIPFIRE_QWEN4_EXPERT_HOTSET", "0"),
            (hipfire_arch_qwen4::gpu_forward::QWEN4_EXPERT_STAGE_ENV, "0"),
            ("HIPFIRE_QWEN4_TURN_SNAPSHOTS", "0"),
        ] {
            assert_eq!(ok(&set(name, value), Mode::Off, 0), Ok(()), "{name}");
        }
        // Single is never refused.
        assert_eq!(
            qwen4_pp_env_refusal(
                1,
                &set("HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS", "auto"),
                Mode::On,
                9
            ),
            Ok(())
        );
    }

    mod source_order {
        use super::*;
        use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqMemTensor};

        fn probe(name: &str) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "hipfire-qwen4-pp-admit-{}-{}",
                std::process::id(),
                name
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("{name}.hfq"));
            write_hfqm_package_mem(
                &path,
                QWEN4_ARCH_ID,
                "{}",
                &[HfqMemTensor {
                    name: "model.embed_tokens.weight".into(),
                    quant_type: 1,
                    shape: vec![4, 4],
                    group_size: 0,
                    data: vec![0u8; 32],
                }],
            )
            .unwrap();
            path
        }

        fn admit(
            path: &std::path::Path,
            tp: usize,
            pp: usize,
            options: SourceAdmissionOptions,
        ) -> Result<(), String> {
            admit_source_with_options(
                path.to_str().unwrap(),
                tp,
                pp,
                KvBackendRequest::Automatic,
                None,
                "gfx1100",
                None,
                "auto",
                None,
                2048,
                KvBackendHints::without_device(),
                options,
            )
            .map(|_| ())
        }

        #[test]
        fn pp_refusals_fire_before_the_source_is_inspected() {
            let path = probe("order");
            let defaults = SpecLoadCfg {
                dflash: Some(false),
                dspark: Some(false),
                ngram_draft: Some(false),
                mtp: Some(false),
                ..SpecLoadCfg::default()
            };
            // Admitted options reach the (invalid) source's own validation.
            let error = admit(
                &path,
                1,
                2,
                SourceAdmissionOptions {
                    spec: defaults,
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert!(error.contains("config admission failed"), "{error}");
            // An explicit native MTP request is admitted under PP too: it
            // reaches the source's own validation instead of a PP refusal.
            let error = admit(
                &path,
                1,
                2,
                SourceAdmissionOptions {
                    spec: SpecLoadCfg {
                        mtp: Some(true),
                        ..defaults
                    },
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert!(
                error.contains("config admission failed") && !error.contains("topology.pp"),
                "{error}"
            );
            // Every refusal precedes it and names topology.pp.
            for options in [
                SourceAdmissionOptions {
                    spec: SpecLoadCfg {
                        dflash: Some(true),
                        mtp: Some(true),
                        ..defaults
                    },
                    ..Default::default()
                },
                SourceAdmissionOptions {
                    spec: SpecLoadCfg {
                        dspark: Some(true),
                        mtp: Some(true),
                        ..defaults
                    },
                    ..Default::default()
                },
                SourceAdmissionOptions {
                    spec: SpecLoadCfg {
                        ngram_draft: Some(true),
                        ..defaults
                    },
                    ..Default::default()
                },
            ] {
                let error = admit(&path, 1, 2, options).unwrap_err();
                assert!(
                    error.contains("topology.pp = 2") && !error.contains("config admission failed"),
                    "{error}"
                );
            }
            // Qwen4 declares no tp: `--tp N` is refused first by the front
            // door with the uniform tp sentence, before the source.
            let error = admit(
                &path,
                2,
                2,
                SourceAdmissionOptions {
                    spec: defaults,
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert_eq!(
                error,
                hipfire_runtime::loader_api::topology_refusal(
                    "qwen4",
                    hipfire_runtime::loader_api::TopologyAxis::Tp,
                    2,
                    false
                )
            );
            // ep with pp (both declared) is refused at the request boundary
            // by Qwen4's own combination rule, before the source.
            TEST_EP_OVERRIDE.with(|cell| cell.set(Some(2)));
            let error = admit(
                &path,
                1,
                2,
                SourceAdmissionOptions {
                    spec: defaults,
                    ..Default::default()
                },
            )
            .unwrap_err();
            TEST_EP_OVERRIDE.with(|cell| cell.set(None));
            assert!(
                error.contains("topology.ep = 2) cannot combine with pipeline/tensor parallelism")
                    && !error.contains("config admission failed"),
                "{error}"
            );
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_dir(path.parent().unwrap());
        }
    }
}

#[cfg(test)]
mod stock_mtp_policy_tests {
    use super::*;
    use hipfire_config::MtpMode;
    use std::cell::Cell;
    use std::path::Path;

    const P: &str = "/unreadable/model.hfq.mtp";

    /// Run one cell of the §7.1 table; returns the decision and how often each
    /// closure ran (`exists`, `bind`).
    fn cell(
        mode: MtpMode,
        present: bool,
        binds: bool,
    ) -> (Result<StockMtpDecision<u8>, String>, u32, u32) {
        let stats = Cell::new(0u32);
        let opens = Cell::new(0u32);
        let decision = stock_mtp_decision(
            mode,
            Path::new(P),
            || {
                stats.set(stats.get() + 1);
                present
            },
            || {
                opens.set(opens.get() + 1);
                if binds {
                    Ok(7u8)
                } else {
                    Err("tensor x: payload sha256 a differs from the manifest's b".to_string())
                }
            },
        );
        (decision, stats.get(), opens.get())
    }

    #[test]
    fn off_never_stats_or_opens_even_for_an_unreadable_path() {
        for (present, binds) in [(false, false), (true, true), (true, false)] {
            let (decision, stats, opens) = cell(MtpMode::Off, present, binds);
            let decision = decision.unwrap();
            assert!(decision.sidecar.is_none());
            assert!(decision.refused.is_none());
            assert_eq!((stats, opens), (0, 0));
        }
        // The resolver short-circuits `off` before computing the path at all.
        assert_eq!(
            MtpMode::from_tri_state(Some(false)),
            MtpMode::Off,
            "--spec off lowers to the off row"
        );
    }

    #[test]
    fn auto_attaches_a_bound_sidecar_logs_l1_on_bind_failure_and_is_silent_when_absent() {
        // Absent: AR, silent, stat once, never opened.
        let (absent, stats, opens) = cell(MtpMode::Auto, false, false);
        let absent = absent.unwrap();
        assert!(absent.sidecar.is_none() && absent.refused.is_none());
        assert_eq!((stats, opens), (1, 0));
        // Present and binds: attach, no REFUSED line.
        let (bound, _, opens) = cell(MtpMode::Auto, true, true);
        let bound = bound.unwrap();
        assert_eq!(bound.sidecar, Some(7));
        assert!(bound.refused.is_none());
        assert_eq!(opens, 1);
        // Present, bind fails: AR plus the L1 REFUSED line.
        let (failed, _, _) = cell(MtpMode::Auto, true, false);
        let failed = failed.unwrap();
        assert!(failed.sidecar.is_none());
        let line = failed.refused.unwrap();
        assert!(
            line.contains("REFUSED") && line.contains(P) && line.contains("AR only"),
            "{line}"
        );
    }

    #[test]
    fn on_refuses_r1_when_absent_and_r2_when_the_bind_fails_else_attaches() {
        let (absent, _, opens) = cell(MtpMode::On, false, false);
        let r1 = absent.unwrap_err();
        assert!(
            r1.starts_with("qwen4: native MTP (--spec mtp) needs the stock-FP8 MTP head sidecar")
                && r1.contains(P)
                && r1.contains("which does not exist")
                && r1.contains("--recipe stock-fp8-mtp-sidecar"),
            "{r1}"
        );
        assert_eq!(opens, 0);
        let (failed, _, _) = cell(MtpMode::On, true, false);
        let r2 = failed.unwrap_err();
        assert!(
            r2.starts_with("qwen4: native MTP (--spec mtp) refused: stock-FP8 MTP sidecar")
                && r2.contains(P)
                && r2.contains("payload sha256 a differs")
                && r2.ends_with("rebuild it against this base or leave speculation.mtp unset"),
            "{r2}"
        );
        let (bound, _, opens) = cell(MtpMode::On, true, true);
        assert_eq!(bound.unwrap().sidecar, Some(7));
        assert_eq!(opens, 1);
    }

    #[test]
    fn r7_names_both_index_digests() {
        let a = [1u8; 32];
        let b = [2u8; 32];
        assert!(stock_mtp_r7(Path::new(P), Some(a), Some(a)).is_ok());
        assert!(stock_mtp_r7(Path::new(P), None, None).is_ok());
        let error = stock_mtp_r7(Path::new(P), Some(a), Some(b)).unwrap_err();
        assert!(
            error.contains(P)
                && error.contains("changed between admission and load")
                && error.contains(&"01".repeat(32))
                && error.contains(&format!("{} -> {}", "01".repeat(32), "02".repeat(32)))
                && error.ends_with("; reload"),
            "{error}"
        );
        assert!(stock_mtp_r7(Path::new(P), Some(a), None)
            .unwrap_err()
            .contains("-> none"));
    }

    #[test]
    fn cache_domain_digest_is_pushed_iff_the_head_is_attached() {
        let index = [9u8; 32];
        let mut digests = vec![vec![1u8]];
        push_stock_mtp_domain_digest(&mut digests, None);
        assert_eq!(digests, vec![vec![1u8]]);
        push_stock_mtp_domain_digest(&mut digests, Some(&index));
        assert_eq!(digests.len(), 2);
        assert_eq!(
            digests[1],
            hipfire_runtime::serve_contract::sha256_len_prefixed(&[
                b"qwen4-mtp-sidecar".as_slice(),
                index.as_slice()
            ])
        );
        let mut other = Vec::new();
        push_stock_mtp_domain_digest(&mut other, Some(&[8u8; 32]));
        assert_ne!(
            other[0], digests[1],
            "a different head is a different domain"
        );
    }
}
