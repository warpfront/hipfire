// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Machine facts for `hipfire fit`, read from sysfs, `/proc` and the
//! `hipfire calibrate` record. On Linux nothing here initializes HIP or spawns
//! the daemon; native Windows has no KFD topology, sysfs or `/proc`, so there
//! the GPUs come from HIP and host RAM from `GlobalMemoryStatusEx`
//! ([`detect_hip`]).
//!
//! Every figure goes through the function the engine itself uses, fed from
//! files under an injectable root so the tests run against a fake tree:
//!
//! - GPU set and logical order: `hipfire_config::devices` (KFD topology,
//!   `resolve_device_selectors`), in the order the daemon gives
//!   `hardware.devices` ([`select_devices`]).
//! - Free device bytes: `rdna_compute::uma_memory::device_free_from`, the clamp
//!   `Gpu::device_mem_info` applies (crates/rdna-compute/src/dispatch.rs:1750),
//!   fed `hipMemGetInfo`'s two numbers as amdgpu's sysfs counters give them
//!   ([`device_free`]).
//! - Host RAM, TTM pool, GTT cap: the `uma_memory` meminfo helpers and a
//!   root-injectable mirror of `hipfire_runtime::offload::{pinnable_host_ram,
//!   gtt_budget}` ([`read_memory`]); those two read the live system, so they
//!   cannot be pointed at a test tree.
//! - Link: `calibration::lookup_in` + `host_link::link_from_calibration`
//!   exactly as `calibrate.rs` `routes_for` feeds them ([`link_facts`]).

use std::path::{Path, PathBuf};

use hipfire_arch_qwen4::host_link::{link_from_calibration, HostLink, NARROW_LINK_GBPS};
use hipfire_config::calibration::{self, Calibration, DeviceIdentity, HostFacts, Lookup};
use hipfire_config::devices::{
    enumerate_gpus, override_arch, resolve_device_selectors, Claim, GpuDevice, KFD_TOPOLOGY_NODES,
};
use rdna_compute::uma_memory::{self, DeviceMemory};

use super::types::{FitDevice, FitHost, LinkFacts};

/// Process inputs the machine facts depend on, gathered by [`live_inputs`] and
/// injected directly by tests.
// The ROCr/userptr inputs feed the Linux sysfs path only.
#[cfg_attr(windows, allow(dead_code))]
#[derive(Clone, Debug, Default)]
pub(crate) struct HostInputs {
    /// `hardware.devices` (`HIPFIRE_DEVICES`) from the resolved config.
    pub devices_spec: Option<String>,
    pub rocr_visible: Option<String>,
    pub hip_visible: Option<String>,
    /// `HSA_OVERRIDE_GFX_VERSION`: HIP reports this arch for every card.
    pub hsa_override_gfx_version: Option<String>,
    /// `HSA_USERPTR_FOR_PAGED_MEM`, see [`read_memory`].
    pub userptr_for_paged_mem: Option<String>,
    /// The `[calibration]` record of `config.toml`.
    pub calibration: Option<Calibration>,
    /// `config.toml` has a `[calibration]` table that does not parse.
    pub calibration_unreadable: bool,
    /// The config (or env layer) does not resolve, so the CLI could not even
    /// build the daemon's `ProcessConfig`: the full `load refused: ...` note.
    pub config_refusal: Option<String>,
}

/// Machine facts of this host plus report-only lines. A note that starts with `load refused:`
/// means the daemon would refuse the load because `hardware.devices` (or an
/// inherited GPU filter, or the config itself) does not resolve; `devices` is
/// then empty and the note carries the fix. Other notes are unreadable counters.
///
/// Production overrides the sysfs/proc-derived memory facts with the engine's own
/// live readers: `uma_memory::host_total_bytes` always, and
/// `hipfire_runtime::offload::{pinnable_host_ram, gtt_budget}` when
/// `HSA_USERPTR_FOR_PAGED_MEM=0` is already in the environment. Those two read
/// that variable, which the daemon sets to `0` only inside the Qwen4 load
/// process, so while it is unset the GTT-backed answer is the root-injectable
/// mirror in [`read_memory`] (the same formulas, evaluated as that load would).
#[cfg(not(windows))]
pub(crate) fn detect_with_notes(paths: &crate::Paths) -> (FitHost, Vec<String>) {
    let inputs = live_inputs(paths);
    let (mut host, notes) = detect_at(Path::new("/"), &inputs);
    host.ram_total = uma_memory::host_total_bytes();
    let live_ram = hipfire_runtime::offload::pinnable_host_ram(None);
    host.mem_available = live_ram.mem_available;
    if inputs
        .userptr_for_paged_mem
        .as_deref()
        .is_some_and(|value| value.trim() == "0")
    {
        host.ttm_pool = live_ram.ttm_pool;
        let budget = hipfire_runtime::offload::gtt_budget();
        host.gtt_limit = budget.map(|budget| budget.limit_bytes);
        host.gtt_used = budget.map(|budget| budget.used_bytes);
    }
    (host, notes)
}

/// Machine facts of this native Windows host plus report-only lines, with the
/// same `load refused:` note contract as the Linux build (#1145).
#[cfg(windows)]
pub(crate) fn detect_with_notes(paths: &crate::Paths) -> (FitHost, Vec<String>) {
    let inputs = live_inputs(paths);
    detect_hip(
        Path::new("/"),
        &inputs,
        query_hip_devices(),
        hipfire_config::host_memory(),
    )
}

/// One GPU as HIP enumerates it: the identity the daemon checks at start
/// (`observe_hip_devices`, hipfire-daemon main.rs) plus `hipMemGetInfo`.
#[cfg(any(windows, test))]
#[derive(Clone, Debug)]
struct HipDevice {
    /// `hipGetDeviceProperties` `gcnArchName`.
    arch: String,
    /// `hipDeviceGetPCIBusId`; `None` when HIP does not report it.
    pci_bus_id: Option<String>,
    /// `hipMemGetInfo` `(free, total)` with this device current; `None` when
    /// the query fails.
    mem_info: Option<(u64, u64)>,
}

/// Every device the HIP runtime exposes to this process, in HIP order. An
/// inherited `HIP_VISIBLE_DEVICES` is applied by HIP itself, as in the daemon
/// the CLI would spawn.
#[cfg(windows)]
fn query_hip_devices() -> Result<Vec<HipDevice>, String> {
    let hip = hip_bridge::HipRuntime::load().map_err(|error| error.to_string())?;
    let count = hip.device_count().map_err(|error| error.to_string())?;
    (0..count)
        .map(|id| {
            Ok(HipDevice {
                arch: hip.get_arch(id).map_err(|error| error.to_string())?,
                pci_bus_id: hip.device_pci_bus_id(id).ok(),
                mem_info: hip
                    .set_device(id)
                    .and_then(|()| hip.get_vram_info())
                    .ok()
                    .map(|(free, total)| (free as u64, total as u64)),
            })
        })
        .collect()
}

/// `hipMemGetInfo` on native Windows (and DXGI `QueryVideoMemoryInfo`, which
/// `hipfire diag` reports) is scoped to the calling process, so the free figure
/// a fresh `hipfire fit` reads never subtracts another process's VRAM (#1160).
#[cfg(any(windows, test))]
const WINDOWS_FREE_NOTE: &str = "GPU free memory is hipMemGetInfo's, which on native Windows subtracts only this process's own allocations: VRAM held by a running hipfire daemon, the desktop or other applications is not counted, so the plan can promise room the card does not have (check Task Manager's dedicated GPU memory before loading)";

/// Machine facts from the HIP device list (native Windows: no KFD topology,
/// sysfs or `/proc`). Logical order is HIP's, as in the daemon; VRAM total is
/// `hipMemGetInfo`'s and free goes through `uma_memory::device_free_from`, the
/// clamp `Gpu::device_mem_info` applies. Host RAM is `GlobalMemoryStatusEx`
/// (`hipfire_config::host_memory`); there is no GTT cap or TTM pool.
/// `hardware.devices` resolves through KFD, so the daemon refuses it here.
#[cfg(any(windows, test))]
fn detect_hip(
    root: &Path,
    inputs: &HostInputs,
    hip: Result<Vec<HipDevice>, String>,
    memory: Option<hipfire_config::HostMemory>,
) -> (FitHost, Vec<String>) {
    let mut notes = Vec::new();
    let refusal = inputs.config_refusal.clone().or_else(|| {
        non_empty(inputs.devices_spec.as_deref()).map(|_| {
            "load refused: hardware.devices resolves cards through the KFD topology, which native Windows does not have; fix: `hipfire config reset hardware.devices` and select the card with HIP_VISIBLE_DEVICES".to_owned()
        })
    });
    let observed = match refusal {
        Some(refusal) => {
            notes.push(refusal);
            Vec::new()
        }
        None => hip.unwrap_or_else(|error| {
            notes.push(format!("HIP runtime: {}", first_line(&error)));
            Vec::new()
        }),
    };
    let live_host = inputs
        .calibration
        .as_ref()
        .map(|_| calibration::detect_host_at(root));
    let devices: Vec<FitDevice> = observed
        .iter()
        .enumerate()
        .map(|(index, gpu)| {
            let unified_memory = hipfire_config::is_unified_memory_arch(&gpu.arch);
            let vram_total = gpu.mem_info.map(|(_, total)| total);
            let free = gpu.mem_info.and_then(|(free, total)| {
                let carveout_total = gpu
                    .pci_bus_id
                    .as_deref()
                    .and_then(uma_memory::carveout_total_bytes);
                // hipMemGetInfo counts TTM's parked pool pages as used; read
                // the host side and the pool credit from one meminfo read.
                let gtt_backed = unified_memory && uma_memory::gtt_backed(total, carveout_total);
                let (host_available, pool) = if gtt_backed {
                    uma_memory::host_available_and_pool_bytes()
                        .map_or((None, 0), |(available, pool)| (Some(available), pool))
                } else {
                    (None, 0)
                };
                uma_memory::device_free_from(DeviceMemory {
                    device_free: free,
                    device_total: total,
                    uma: unified_memory,
                    carveout_total,
                    host_available,
                    ttm_pool_counted_used: pool,
                })
            });
            match (gpu.mem_info, free) {
                (None, _) => notes.push(format!(
                    "GPU{index}: hipMemGetInfo failed, so free device memory is unknown"
                )),
                (Some(_), None) => notes.push(format!(
                    "GPU{index}: a unified-memory GPU's free memory is capped by host RAM read from /proc/meminfo, which native Windows does not have (the load cannot size it either)"
                )),
                (Some(_), Some(_)) => {}
            }
            let bdf = gpu
                .pci_bus_id
                .as_deref()
                .and_then(calibration::normalize_bdf);
            let link = match (&bdf, unified_memory) {
                (None, false) => LinkFacts {
                    calibrated: false,
                    gbps: None,
                    narrow: None,
                    detail: format!("not calibrated: HIP reports no PCI address; {NOT_CALIBRATED}"),
                },
                _ => link_facts(
                    root,
                    bdf.as_deref().unwrap_or_default(),
                    &gpu.arch,
                    unified_memory,
                    inputs,
                    live_host.as_ref(),
                    vram_total,
                ),
            };
            // HIP numbers the devices an inherited HIP_VISIBLE_DEVICES keeps
            // from 0, so the selector for logical `index` is that list's entry.
            let env_selector = inputs
                .hip_visible
                .as_deref()
                .and_then(|filter| filter.split(',').map(str::trim).nth(index))
                .filter(|token| !token.is_empty())
                .map_or_else(|| index.to_string(), str::to_owned);
            FitDevice {
                index,
                arch: gpu.arch.clone(),
                unified_memory,
                vram_total,
                free,
                free_this_process_only: true,
                link: Some(link),
                capacity: None,
                capacity_shown: None,
                env_selector,
                // hardware.devices is refused here; the report offers only
                // HIP_VISIBLE_DEVICES (capacity::best_gpu_line).
                config_selector: String::new(),
            }
        })
        .collect();
    if devices.iter().any(|device| device.free.is_some()) {
        notes.push(WINDOWS_FREE_NOTE.to_owned());
    }
    (
        FitHost {
            ram_total: memory.map(|memory| memory.total_physical_bytes),
            mem_available: memory.map(|memory| memory.available_physical_bytes),
            ttm_pool: 0,
            gtt_limit: None,
            gtt_used: None,
            devices,
        },
        notes,
    )
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The device selector and calibration record the daemon and engine would see.
/// `hardware.devices` is read as `HIPFIRE_DEVICES` (like `ple::load_target_arch`)
/// from the `ProcessConfig` the CLI hands the daemon (main.rs `run_command`):
/// the one already installed for the requested model
/// (`hipfire_config::active_process_config`, so a per-model `hardware.devices`
/// matches what the daemon gets), else the resolved global config + env layers.
/// A config that does not resolve stops `hipfire run` before the daemon starts,
/// so it is a refusal.
fn live_inputs(paths: &crate::Paths) -> HostInputs {
    let (devices_spec, config_refusal) = match devices_spec_from_config(paths) {
        Ok(spec) => (spec, None),
        Err(error) => {
            // Keep the home directory out of notes that reach the JSON report.
            let error = error.replace(&paths.root.display().to_string(), "<HIPFIRE_HOME>");
            (
                None,
                Some(format!(
                    "load refused: config does not resolve ({}); fix: correct the key it names with `hipfire config set <key> <value>`",
                    first_line(&error)
                )),
            )
        }
    };
    let (calibration, calibration_unreadable) = match calibration::load(&paths.config) {
        Ok(record) => (record, false),
        Err(_) => (None, true),
    };
    HostInputs {
        devices_spec,
        rocr_visible: env_var("ROCR_VISIBLE_DEVICES"),
        hip_visible: env_var("HIP_VISIBLE_DEVICES"),
        hsa_override_gfx_version: env_var("HSA_OVERRIDE_GFX_VERSION"),
        userptr_for_paged_mem: env_var("HSA_USERPTR_FOR_PAGED_MEM"),
        calibration,
        calibration_unreadable,
        config_refusal,
    }
}

/// `HIPFIRE_DEVICES` from the installed process config, resolving the global
/// config only when none is installed. `Err` is the resolution error text.
fn devices_spec_from_config(paths: &crate::Paths) -> Result<Option<String>, String> {
    if let Some(active) = hipfire_config::active_process_config() {
        return Ok(active.legacy_value("HIPFIRE_DEVICES"));
    }
    let (_, resolved) = crate::resolved_global(paths, true).map_err(|error| error.to_string())?;
    hipfire_config::ProcessConfig::from_resolved(&resolved)
        .map(|config| config.legacy_value("HIPFIRE_DEVICES"))
        .map_err(|error| error.to_string())
}

/// [`detect`] against a sysfs/proc tree rooted at `root`.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn detect_at(root: &Path, inputs: &HostInputs) -> (FitHost, Vec<String>) {
    let mut notes = Vec::new();
    let memory = read_memory(root, inputs);
    // `calibration::detect_gpus_at` hides the ROCr ordinal and UUID the device
    // selectors match on, so enumerate the topology directly (it is what
    // `detect_gpus_at` calls).
    let gpus = enumerate_gpus(&rooted(root, KFD_TOPOLOGY_NODES)).unwrap_or_default();
    let arch_override = inputs
        .hsa_override_gfx_version
        .as_deref()
        .and_then(override_arch);
    let live_host = inputs
        .calibration
        .as_ref()
        .map(|_| calibration::detect_host_at(root));
    // A config or selector the daemon refuses leaves no device the load could
    // take: report none, with the refusal first in the notes.
    let selected = match &inputs.config_refusal {
        Some(refusal) => Err(refusal.clone()),
        None => select_devices(gpus, inputs),
    };
    let selected = selected.unwrap_or_else(|refusal| {
        notes.push(refusal);
        Vec::new()
    });
    let devices = selected
        .iter()
        .enumerate()
        .map(|(index, gpu)| {
            let arch = arch_override.clone().unwrap_or_else(|| gpu.arch.clone());
            let device = fit_device(
                root,
                index,
                gpu,
                arch,
                memory.apu_available,
                inputs,
                live_host.as_ref(),
            );
            if device.free.is_none() {
                notes.push(format!(
                    "GPU{index}: free device memory is not readable from sysfs{}",
                    if device.unified_memory {
                        " (or MemAvailable is missing)"
                    } else {
                        ""
                    }
                ));
            }
            device
        })
        .collect();
    (
        FitHost {
            ram_total: memory.ram_total,
            mem_available: memory.mem_available,
            ttm_pool: memory.ttm_pool,
            gtt_limit: memory.gtt_limit,
            gtt_used: memory.gtt_used,
            devices,
        },
        notes,
    )
}

#[cfg_attr(windows, allow(dead_code))]
fn rooted(root: &Path, absolute: &str) -> PathBuf {
    root.join(absolute.trim_start_matches('/'))
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

fn first_line(text: &str) -> &str {
    text.lines().next().unwrap_or_default()
}

/// The GPUs a load uses, in logical order (logical 0 = the card a single-GPU
/// load takes). Mirrors the daemon's resolution:
///
/// - `hardware.devices` (`HIPFIRE_DEVICES`): `resolve_device_selectors` against
///   the KFD topology, result in list order
///   (`devices::synchronized_device_visibility`, devices.rs:808-822), nothing
///   claimed (as `ple::device_arch_in`);
/// - else an inherited `ROCR_VISIBLE_DEVICES`, or `HIP_VISIBLE_DEVICES` alone
///   (which the daemon treats as the physical filter, devices.rs:843-848): ROCr
///   ordinals and UUIDs in list order (`devices::rocr_visible`, devices.rs:968);
/// - else every GPU in ROCr agent order (`Unfiltered`, devices.rs:849), whose
///   first entry is the lowest ordinal (`ple::device_arch_in`).
///
/// A selector that does not resolve makes the daemon refuse to load, so this
/// returns `Err(note)` (prefixed `load refused:`) and the caller reports no
/// devices. Falling back to another GPU set would report a FITS the load never
/// reaches. A host with no GPU at all is not a refusal: there is nothing to
/// select from and the caller's "no GPU" finding says so.
#[cfg_attr(windows, allow(dead_code))]
fn select_devices(gpus: Vec<GpuDevice>, inputs: &HostInputs) -> Result<Vec<GpuDevice>, String> {
    if gpus.is_empty() {
        return Ok(gpus);
    }
    let mut rocr_order = gpus.clone();
    rocr_order.sort_by_key(|gpu| gpu.rocr_index);
    if let Some(spec) = non_empty(inputs.devices_spec.as_deref()) {
        let mut no_claim = |_: &GpuDevice| Ok(Claim::Claimed);
        return resolve_device_selectors(spec, &gpus, &mut no_claim).map_err(|error| {
            format!(
                "load refused: hardware.devices {spec:?} does not resolve ({}); fix: `hipfire config set hardware.devices <index|gfxNNNN|GPU-uuid|PCI address>` naming a GPU `hipfire doctor` lists",
                first_line(&error.to_string())
            )
        });
    }
    let filter = non_empty(inputs.rocr_visible.as_deref())
        .map(|filter| ("ROCR_VISIBLE_DEVICES", filter))
        .or_else(|| {
            non_empty(inputs.hip_visible.as_deref()).map(|filter| ("HIP_VISIBLE_DEVICES", filter))
        });
    match filter {
        Some((name, filter)) => rocr_filtered(&rocr_order, filter).ok_or_else(|| {
            format!(
                "load refused: {name}={filter:?} names no GPU the KFD topology lists; fix: unset {name} or set it to a listed GPU ordinal"
            )
        }),
        None => Ok(rocr_order),
    }
}

/// The devices ROCr exposes under `filter` (ordinals and `GPU-<hex>` UUIDs, in
/// list order); `None` when an entry matches no GPU. Mirrors
/// `hipfire_config::devices::rocr_visible` (private, devices.rs:968-985).
#[cfg_attr(windows, allow(dead_code))]
fn rocr_filtered(devices: &[GpuDevice], filter: &str) -> Option<Vec<GpuDevice>> {
    filter
        .split(',')
        .map(|token| {
            let token = token.trim();
            devices
                .iter()
                .find(|device| match token.parse::<usize>() {
                    Ok(ordinal) => device.rocr_index == ordinal,
                    Err(_) => device
                        .uuid()
                        .is_some_and(|uuid| uuid.eq_ignore_ascii_case(token)),
                })
                .cloned()
        })
        .collect()
}

/// Host memory the admission gates read.
#[cfg_attr(windows, allow(dead_code))]
struct Memory {
    ram_total: Option<u64>,
    mem_available: Option<u64>,
    ttm_pool: u64,
    gtt_limit: Option<u64>,
    gtt_used: Option<u64>,
    /// `MemAvailable - CMA` plus the TTM pool, the host side of the
    /// unified-memory free clamp (`uma_memory::host_available_from`).
    apu_available: Option<u64>,
}

/// `mem_info_gtt_used` summed over every `/sys/class/drm/card<N>` amdgpu
/// device; mirrors `uma_memory::amdgpu_gtt_used_bytes` (uma_memory.rs:173) with
/// an injectable root. `None` when `/sys/class/drm` cannot be listed.
#[cfg_attr(windows, allow(dead_code))]
fn amdgpu_gtt_used_at(root: &Path) -> Option<u64> {
    let mut used_bytes = 0u64;
    for card in std::fs::read_dir(root.join("sys/class/drm"))
        .ok()?
        .flatten()
    {
        let is_card = card
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix("card"))
            .is_some_and(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()));
        if is_card {
            used_bytes += uma_memory::read_sysfs_u64(&card.path().join("device/mem_info_gtt_used"))
                .unwrap_or(0);
        }
    }
    Some(used_bytes)
}

/// Host RAM, TTM pool and GTT cap.
///
/// `ttm_pool` and `gtt_limit`/`gtt_used` mirror
/// `hipfire_runtime::offload::pinnable_host_ram` and
/// `gtt_budget`: both apply only while host-mapped memory is
/// GTT-backed, i.e. `HSA_USERPTR_FOR_PAGED_MEM=0`. hip-bridge sets that to `0`
/// for a process that loads a Qwen4 model unless the operator already set it
/// (hip-bridge ffi.rs:703-714), and the load fit describes is that process, so
/// an unset variable counts as `0`; any other operator value means userptr
/// memory and neither applies. The unified-memory free clamp counts the pool
/// ungated, as `Gpu::device_mem_info` does.
#[cfg_attr(windows, allow(dead_code))]
fn read_memory(root: &Path, inputs: &HostInputs) -> Memory {
    let meminfo = std::fs::read_to_string(root.join("proc/meminfo")).ok();
    let zoneinfo = std::fs::read_to_string(root.join("proc/zoneinfo")).ok();
    let read_pages = |absolute: &str| uma_memory::read_sysfs_u64(&rooted(root, absolute));
    let pool_pages = read_pages(uma_memory::TTM_PAGE_POOL_SIZE);
    let gtt_used = amdgpu_gtt_used_at(root);
    let gtt_backed = inputs
        .userptr_for_paged_mem
        .as_deref()
        .is_none_or(|value| value.trim() == "0");
    // The root-injectable form of `hipfire_runtime::offload::pinnable_host_ram`:
    // the pool counts only while host-mapped memory is GTT-backed and the
    // counters it is derived from are all readable.
    let host_ram = hipfire_runtime::offload::PinnableHostRam::from_parts(
        meminfo.as_deref().unwrap_or(""),
        zoneinfo.as_deref(),
        gtt_used.unwrap_or(0),
        pool_pages.unwrap_or(0),
        gtt_backed && meminfo.is_some() && gtt_used.is_some() && pool_pages.is_some(),
    );
    let (gtt_limit, gtt_used_reported) = if gtt_backed {
        let budget = (|| {
            let limit =
                read_pages(uma_memory::TTM_PAGES_LIMIT)?.checked_mul(uma_memory::TTM_PAGE_BYTES)?;
            Some((limit, gtt_used?))
        })();
        (budget.map(|(limit, _)| limit), budget.map(|(_, used)| used))
    } else {
        (None, None)
    };
    Memory {
        ram_total: meminfo
            .as_deref()
            .and_then(|text| uma_memory::meminfo_field(text, "MemTotal")),
        mem_available: host_ram.mem_available,
        ttm_pool: host_ram.ttm_pool,
        gtt_limit,
        gtt_used: gtt_used_reported,
        apu_available: meminfo.as_deref().and_then(|text| {
            uma_memory::host_available_from(
                text,
                zoneinfo.as_deref(),
                gtt_used.unwrap_or(0),
                pool_pages.unwrap_or(0),
            )
        }),
    }
}

#[cfg_attr(windows, allow(dead_code))]
fn fit_device(
    root: &Path,
    index: usize,
    gpu: &GpuDevice,
    arch: String,
    apu_available: Option<u64>,
    inputs: &HostInputs,
    live_host: Option<&HostFacts>,
) -> FitDevice {
    let bdf = gpu.bdf.to_string();
    let unified_memory = hipfire_config::is_unified_memory_arch(&arch);
    let (vram_total, free) = device_free(
        &root.join("sys/bus/pci/devices").join(&bdf),
        unified_memory,
        apu_available,
    );
    let link = link_facts(root, &bdf, &arch, unified_memory, inputs, live_host, None);
    FitDevice {
        index,
        arch,
        unified_memory,
        vram_total,
        free,
        free_this_process_only: false,
        link: Some(link),
        capacity: None,
        capacity_shown: None,
        env_selector: gpu.rocr_selector(),
        config_selector: gpu.uuid().unwrap_or(bdf),
    }
}

/// `(mem_info_vram_total, free device bytes)` of the PCI device at `sysfs`,
/// as `Gpu::device_mem_info` would report them before the load.
///
/// `hipMemGetInfo` is rebuilt from amdgpu's counters: a discrete GPU, or an APU
/// whose pool is its carve-out, reports `vram_total - vram_used`; an APU whose
/// GTT is larger than the carve-out reports TTM's cap minus live GTT
/// (`gtt_total - gtt_used`; docs/CONFIG.md:824-830). Those two numbers go
/// through `uma_memory::device_free_from`, the clamp `device_mem_info` applies:
/// a GTT-backed APU takes `min(that, MemAvailable - CMA + TTM pool)`. This
/// sysfs figure already counts the parked pool pages as free (`mem_info_gtt_used`
/// drops them when their buffer frees), unlike `hipMemGetInfo`, so it passes no
/// pool credit. HIP's own figure is slightly lower once a process has opened
/// the GPU (its context allocations).
#[cfg_attr(windows, allow(dead_code))]
fn device_free(
    sysfs: &Path,
    unified: bool,
    apu_available: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    let counter = |name: &str| uma_memory::read_sysfs_u64(&sysfs.join(name));
    let vram_total = counter("mem_info_vram_total");
    let gtt_total = counter("mem_info_gtt_total");
    let pool = |total: Option<u64>, used: &str| -> Option<(u64, u64)> {
        let total = total?;
        Some((total, total.saturating_sub(counter(used)?)))
    };
    let vram_pool = || pool(vram_total, "mem_info_vram_used");
    let (device_total, device_free) = match (unified, gtt_total) {
        (true, Some(gtt)) if vram_total.is_none_or(|vram| gtt > vram) => {
            match pool(gtt_total, "mem_info_gtt_used") {
                Some(pair) => pair,
                None => return (vram_total, None),
            }
        }
        _ => match vram_pool() {
            Some(pair) => pair,
            None => return (vram_total, None),
        },
    };
    // amdgpu's `mem_info_gtt_used` already excludes the pages parked in
    // TTM's pool, so this rebuilt hip figure credits them; there is no pool
    // bytes left for `device_free_from` to add back.
    let free = uma_memory::device_free_from(DeviceMemory {
        device_free,
        device_total,
        uma: unified,
        carveout_total: vram_total,
        host_available: uma_memory::gtt_backed(device_total, vram_total)
            .then_some(apu_available)
            .flatten(),
        ttm_pool_counted_used: 0,
    });
    (vram_total, free)
}

const NOT_CALIBRATED: &str = "run `hipfire calibrate` (the engine probes the link at load)";

/// The host link of one GPU as the calibration record describes it. The lookup
/// is `calibration::lookup_in` over the identity `hipfire calibrate` and the
/// engine build (`DeviceIdentity::live_at`: sysfs VRAM total, else
/// `hip_vram_bytes`, and PCIe path); the rate is
/// `host_link::link_from_calibration`, as `calibrate.rs` `routes_for` uses it.
/// Only a fresh record states a link.
fn link_facts(
    root: &Path,
    bdf: &str,
    arch: &str,
    unified: bool,
    inputs: &HostInputs,
    live_host: Option<&HostFacts>,
    hip_vram_bytes: Option<u64>,
) -> LinkFacts {
    let uncalibrated = |detail: String| LinkFacts {
        calibrated: false,
        gbps: None,
        narrow: None,
        detail,
    };
    if unified {
        return uncalibrated("unified memory: no host link".to_owned());
    }
    if inputs.calibration_unreadable {
        return uncalibrated(format!(
            "not calibrated: config.toml has an unreadable [calibration] record; {NOT_CALIBRATED}"
        ));
    }
    let (Some(record), Some(live_host)) = (inputs.calibration.as_ref(), live_host) else {
        return uncalibrated(format!("not calibrated: {NOT_CALIBRATED}"));
    };
    let identity = DeviceIdentity::live_at(root, bdf, arch, hip_vram_bytes);
    let lookup = calibration::lookup_in(Some(record), live_host, &identity);
    match &lookup {
        Lookup::Missing(reason) => {
            uncalibrated(format!("not calibrated ({reason}): {NOT_CALIBRATED}"))
        }
        Lookup::Stale(reason) => {
            uncalibrated(format!("calibration is stale ({reason}): {NOT_CALIBRATED}"))
        }
        Lookup::Fresh { measured_at, .. } => {
            let date = measured_at.split('T').next().unwrap_or(measured_at);
            match link_from_calibration(&lookup) {
                Some(HostLink::Discrete { gbps }) => {
                    let narrow = HostLink::Discrete { gbps }.is_narrow_discrete();
                    LinkFacts {
                        calibrated: true,
                        gbps: Some(gbps),
                        narrow: Some(narrow),
                        detail: if narrow {
                            format!(
                                "PCIe {gbps:.1} GB/s (calibrated {date}; narrow, below {NARROW_LINK_GBPS:.0} GB/s)"
                            )
                        } else {
                            format!("PCIe {gbps:.1} GB/s (calibrated {date})")
                        },
                    }
                }
                Some(HostLink::Unified) => uncalibrated("unified memory: no host link".to_owned()),
                Some(HostLink::Unmeasured) | None => LinkFacts {
                    calibrated: true,
                    gbps: None,
                    narrow: None,
                    detail: format!(
                        "calibrated {date} without a pinned host-to-device rate (the engine probes the link at load)"
                    ),
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_config::calibration::{DeviceCalibration, PROBE_VERSION};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const GIB: u64 = 1 << 30;
    const KIB: u64 = 1 << 10;

    /// A temp directory standing in for `/`.
    struct FakeRoot(PathBuf);

    impl FakeRoot {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "hipfire-fit-host-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, relative: &str, contents: impl AsRef<str>) {
            let path = self.0.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, contents.as_ref()).unwrap();
        }

        /// A KFD GPU node; `bus` is the PCI bus, device and function are 0.
        fn kfd_gpu(&self, node: u32, bus: u32, gfx_target_version: u32) {
            self.write(
                &format!("sys/class/kfd/kfd/topology/nodes/{node}/properties"),
                format!(
                    "simd_count 64\nlocation_id {}\ndomain 0\ngfx_target_version {gfx_target_version}\nunique_id 0\n",
                    bus << 8
                ),
            );
        }

        fn pci(&self, bus: u32, counters: &[(&str, u64)]) {
            for (name, value) in counters {
                self.write(
                    &format!("sys/bus/pci/devices/0000:{bus:02x}:00.0/{name}"),
                    value.to_string(),
                );
            }
        }

        /// `/proc/meminfo` where only `MemFree`, caches and anonymous memory are
        /// tracked, so a large TTM pool estimate is possible.
        fn meminfo(
            &self,
            total_gib: u64,
            available_gib: u64,
            cma_total_gib: u64,
            cma_free_gib: u64,
        ) {
            let kib = |gib: u64| gib * GIB / KIB;
            self.write(
                "proc/meminfo",
                format!(
                    "MemTotal: {} kB\nMemFree: {} kB\nMemAvailable: {} kB\nBuffers: 0 kB\nCached: {} kB\nAnonPages: {} kB\nSlab: {} kB\nKReclaimable: {} kB\nSReclaimable: {} kB\nCmaTotal: {} kB\nCmaFree: {} kB\n",
                    kib(total_gib),
                    kib(8),
                    kib(available_gib),
                    kib(4),
                    kib(4),
                    kib(1),
                    kib(1),
                    kib(1),
                    kib(cma_total_gib),
                    kib(cma_free_gib),
                ),
            );
        }

        fn ttm(&self, pages_limit: u64, page_pool_size: u64) {
            self.write(
                "sys/module/ttm/parameters/pages_limit",
                pages_limit.to_string(),
            );
            self.write(
                "sys/module/ttm/parameters/page_pool_size",
                page_pool_size.to_string(),
            );
        }

        fn drm_gtt_used(&self, card: u32, bytes: u64) {
            self.write(
                &format!("sys/class/drm/card{card}/device/mem_info_gtt_used"),
                bytes.to_string(),
            );
        }
    }

    impl Drop for FakeRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Node 0 is a gfx1151 APU on bus 0xc0, node 1 a gfx1201 card on bus 0x64:
    /// BDF order is [gfx1201, gfx1151], ROCr order [gfx1151, gfx1201].
    fn mixed_root(tag: &str) -> FakeRoot {
        let root = FakeRoot::new(tag);
        root.kfd_gpu(0, 0xc0, 110501);
        root.kfd_gpu(1, 0x64, 120001);
        root.pci(
            0x64,
            &[
                ("mem_info_vram_total", 32 * GIB),
                ("mem_info_vram_used", GIB),
            ],
        );
        root.pci(
            0xc0,
            &[
                ("mem_info_vram_total", GIB),
                ("mem_info_vram_used", GIB / 2),
                ("mem_info_gtt_total", 120 * GIB),
                ("mem_info_gtt_used", 10 * GIB),
            ],
        );
        root.meminfo(128, 60, 2, 1);
        // 120 GiB cap; the pool is capped at 2 GiB (524288 pages).
        root.ttm(120 * GIB / 4096, 524_288);
        root.drm_gtt_used(0, 10 * GIB);
        root
    }

    fn archs(host: &FitHost) -> Vec<&str> {
        host.devices.iter().map(|d| d.arch.as_str()).collect()
    }

    #[test]
    fn default_order_is_rocr_agent_order() {
        let root = mixed_root("order");
        let (host, notes) = detect_at(&root.0, &HostInputs::default());
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(archs(&host), ["gfx1151", "gfx1201"]);
        assert_eq!(host.devices[0].index, 0);
        assert_eq!(host.devices[1].index, 1);
    }

    #[test]
    fn discrete_free_is_vram_total_minus_used() {
        let root = mixed_root("discrete");
        let (host, _) = detect_at(&root.0, &HostInputs::default());
        let card = &host.devices[1];
        assert!(!card.unified_memory);
        assert_eq!(card.vram_total, Some(32 * GIB));
        assert_eq!(card.free, Some(31 * GIB));
        let link = card.link.as_ref().unwrap();
        assert!(!link.calibrated);
        assert!(
            link.detail
                .starts_with("not calibrated: run `hipfire calibrate`"),
            "{}",
            link.detail
        );
    }

    #[test]
    fn gtt_backed_apu_free_is_clamped_by_host_memory() {
        let root = mixed_root("apu");
        let (host, _) = detect_at(&root.0, &HostInputs::default());
        let apu = &host.devices[0];
        assert!(apu.unified_memory);
        assert_eq!(apu.vram_total, Some(GIB));
        // GTT says 110 GiB free; MemAvailable 60 - CMA 2 = 58 GiB plus the
        // 2 GiB TTM pool is 60 GiB.
        assert_eq!(apu.free, Some(60 * GIB));
        assert_eq!(host.mem_available, Some(58 * GIB));
        assert_eq!(host.ram_total, Some(128 * GIB));
        assert_eq!(host.ttm_pool, 2 * GIB);
        assert_eq!(host.gtt_limit, Some(120 * GIB));
        assert_eq!(host.gtt_used, Some(10 * GIB));
        assert_eq!(
            apu.link.as_ref().unwrap().detail,
            "unified memory: no host link"
        );
        assert!(!apu.link.as_ref().unwrap().calibrated);
    }

    #[test]
    fn apu_with_ample_host_memory_keeps_the_gtt_figure() {
        let root = mixed_root("apu-ample");
        root.meminfo(128, 125, 0, 0);
        let (host, _) = detect_at(&root.0, &HostInputs::default());
        // min(110 GiB GTT free, 125 GiB + 2 GiB pool) = 110 GiB.
        assert_eq!(host.devices[0].free, Some(110 * GIB));
    }

    #[test]
    fn carveout_apu_keeps_the_carveout_figure() {
        let root = FakeRoot::new("carveout");
        root.kfd_gpu(0, 0xc0, 110501);
        root.pci(
            0xc0,
            &[
                ("mem_info_vram_total", 32 * GIB),
                ("mem_info_vram_used", 2 * GIB),
                ("mem_info_gtt_total", 16 * GIB),
                ("mem_info_gtt_used", 0),
            ],
        );
        root.meminfo(64, 4, 0, 0);
        let (host, _) = detect_at(&root.0, &HostInputs::default());
        assert_eq!(host.devices[0].free, Some(30 * GIB));
    }

    #[test]
    fn userptr_host_memory_drops_the_gtt_terms_but_not_the_clamp() {
        let root = mixed_root("userptr");
        let inputs = HostInputs {
            userptr_for_paged_mem: Some("1".into()),
            ..HostInputs::default()
        };
        let (host, _) = detect_at(&root.0, &inputs);
        assert_eq!(host.gtt_limit, None);
        assert_eq!(host.gtt_used, None);
        assert_eq!(host.ttm_pool, 0);
        // The unified-memory clamp counts the pool regardless.
        assert_eq!(host.devices[0].free, Some(60 * GIB));
        // An explicit `0` is the GTT-backed default.
        let inputs = HostInputs {
            userptr_for_paged_mem: Some(" 0 ".into()),
            ..HostInputs::default()
        };
        assert_eq!(detect_at(&root.0, &inputs).0.gtt_limit, Some(120 * GIB));
    }

    #[test]
    fn unreadable_apu_host_memory_leaves_free_unknown() {
        let root = mixed_root("blind");
        std::fs::remove_file(root.0.join("proc/meminfo")).unwrap();
        let (host, notes) = detect_at(&root.0, &HostInputs::default());
        assert_eq!(host.ram_total, None);
        assert_eq!(host.mem_available, None);
        assert_eq!(host.devices[0].free, None);
        assert_eq!(host.devices[1].free, Some(31 * GIB));
        assert!(
            notes.iter().any(|note| note.starts_with("GPU0:")),
            "{notes:?}"
        );
    }

    #[test]
    fn device_selection_follows_the_daemon() {
        let root = mixed_root("select");
        let select = |spec: Option<&str>, rocr: Option<&str>, hip: Option<&str>| {
            let inputs = HostInputs {
                devices_spec: spec.map(str::to_owned),
                rocr_visible: rocr.map(str::to_owned),
                hip_visible: hip.map(str::to_owned),
                ..HostInputs::default()
            };
            let (host, notes) = detect_at(&root.0, &inputs);
            (
                host.devices
                    .iter()
                    .map(|d| d.arch.clone())
                    .collect::<Vec<_>>(),
                notes,
            )
        };
        // hardware.devices: BDF indexes, in list order.
        assert_eq!(select(Some("0"), None, None).0, ["gfx1201"]);
        assert_eq!(select(Some("0,1"), None, None).0, ["gfx1201", "gfx1151"]);
        assert_eq!(
            select(Some("gfx1151,gfx1201"), None, None).0,
            ["gfx1151", "gfx1201"]
        );
        // hardware.devices wins over an inherited ROCr filter.
        assert_eq!(select(Some("0"), Some("0"), None).0, ["gfx1201"]);
        // ROCR_VISIBLE_DEVICES names ROCr ordinals, in list order.
        assert_eq!(select(None, Some("1"), None).0, ["gfx1201"]);
        assert_eq!(select(None, Some("1,0"), None).0, ["gfx1201", "gfx1151"]);
        // HIP_VISIBLE_DEVICES alone is the physical filter.
        assert_eq!(select(None, None, Some("1")).0, ["gfx1201"]);
        // Blank values filter nothing.
        assert_eq!(select(Some("  "), Some(""), None).0, ["gfx1151", "gfx1201"]);
    }

    #[test]
    fn unresolvable_selectors_refuse_the_load_with_no_devices() {
        let root = mixed_root("badselect");
        let (host, notes) = detect_at(
            &root.0,
            &HostInputs {
                devices_spec: Some("7".into()),
                ..HostInputs::default()
            },
        );
        assert!(host.devices.is_empty());
        assert_eq!(notes.len(), 1);
        assert!(
            notes[0].starts_with("load refused: hardware.devices \"7\" does not resolve"),
            "{notes:?}"
        );
        assert!(
            notes[0].contains("fix: `hipfire config set hardware.devices"),
            "{notes:?}"
        );
        // Memory facts survive a refusal.
        assert_eq!(host.ram_total, Some(128 * GIB));

        let (host, notes) = detect_at(
            &root.0,
            &HostInputs {
                rocr_visible: Some("5".into()),
                ..HostInputs::default()
            },
        );
        assert!(host.devices.is_empty());
        assert!(
            notes[0].starts_with("load refused: ROCR_VISIBLE_DEVICES=\"5\""),
            "{notes:?}"
        );
        let (host, notes) = detect_at(
            &root.0,
            &HostInputs {
                hip_visible: Some("5".into()),
                ..HostInputs::default()
            },
        );
        assert!(host.devices.is_empty());
        assert!(
            notes[0].starts_with("load refused: HIP_VISIBLE_DEVICES"),
            "{notes:?}"
        );
    }

    #[test]
    fn config_refusal_reports_no_devices() {
        let root = mixed_root("badconfig");
        let refusal = "load refused: config does not resolve (bad key); fix: x";
        let (host, notes) = detect_at(
            &root.0,
            &HostInputs {
                config_refusal: Some(refusal.into()),
                ..HostInputs::default()
            },
        );
        assert!(host.devices.is_empty());
        assert_eq!(notes, [refusal]);
    }

    #[test]
    fn selector_on_a_host_without_gpus_is_not_a_refusal() {
        let root = FakeRoot::new("nogpu-spec");
        let (host, notes) = detect_at(
            &root.0,
            &HostInputs {
                devices_spec: Some("0".into()),
                ..HostInputs::default()
            },
        );
        assert!(host.devices.is_empty());
        assert!(notes.is_empty(), "{notes:?}");
    }

    /// The preflight sees only the cards `HIPFIRE_DEVICES` leaves visible, each
    /// with its own arch and VRAM.
    #[test]
    fn pull_preflight_honours_the_device_selector() {
        let registry = hipfire_registry::RegistryV1::parse(
            r#"{"schema_version":1,"generated_at":"2099-01-01T00:00:00Z","models":{
                "m":{"repo":"x","file":"m.mq4","size_gb":1,"min_vram_gb":32,"desc":"x"}
            },"aliases":{}}"#,
            "test",
        )
        .unwrap();
        let (tag, entry) = registry.model("m").unwrap();
        let need = hipfire_registry::GpuRequirement {
            arch: &["gfx1201"],
            all_experts_in_vram: true,
        };
        let root = mixed_root("preflight-selector");
        let verdict = |spec: Option<&str>| {
            let (host, _) = detect_at(
                &root.0,
                &HostInputs {
                    devices_spec: spec.map(str::to_owned),
                    ..HostInputs::default()
                },
            );
            crate::pull_select::preflight_against(
                &registry,
                tag,
                entry,
                need,
                &crate::fit::gpus_of(&host),
            )
        };
        // The gfx1201 card (32 GiB) is visible: no selector, or selected.
        assert!(verdict(None).is_ok());
        assert!(verdict(Some("0")).is_ok());
        // Hidden by the selector: only the gfx1151 carve-out remains.
        let refused = verdict(Some("1")).unwrap_err();
        assert!(refused.contains("gfx1151"), "{refused}");
        assert!(!refused.contains("gfx1201 ("), "{refused}");
    }
    #[test]
    fn hsa_override_changes_the_reported_arch() {
        let root = mixed_root("override");
        let (host, _) = detect_at(
            &root.0,
            &HostInputs {
                devices_spec: Some("0".into()),
                hsa_override_gfx_version: Some("11.0.0".into()),
                ..HostInputs::default()
            },
        );
        assert_eq!(host.devices[0].arch, "gfx1100");
        assert!(!host.devices[0].unified_memory);
    }

    #[test]
    fn host_without_gpus_has_memory_facts_only() {
        let root = FakeRoot::new("nogpu");
        root.meminfo(64, 40, 0, 0);
        let (host, notes) = detect_at(&root.0, &HostInputs::default());
        assert!(host.devices.is_empty());
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(host.ram_total, Some(64 * GIB));
        assert_eq!(host.mem_available, Some(40 * GIB));
        assert_eq!(host.gtt_limit, None);
        assert_eq!(host.gtt_used, None);
        assert_eq!(host.ttm_pool, 0);
        // Not even /proc: nothing is known, nothing panics.
        let bare = FakeRoot::new("bare");
        let (host, _) = detect_at(&bare.0, &HostInputs::default());
        assert!(host.devices.is_empty());
        assert_eq!(host.ram_total, None);
        assert_eq!(host.mem_available, None);
    }

    /// A record measured on this fake host for the bus-0x64 card.
    fn record(root: &Path, measured_at: &str, pinned: Option<f64>) -> Calibration {
        Calibration {
            probe_version: PROBE_VERSION,
            measured_at: measured_at.to_owned(),
            hipfire_version: "test".to_owned(),
            duration_s: 1.0,
            host: calibration::detect_host_at(root),
            cpu_read: None,
            devices: vec![DeviceCalibration {
                pci_bdf: "0000:64:00.0".to_owned(),
                arch: "gfx1201".to_owned(),
                vram_bytes: 32 * GIB,
                unified: false,
                link: None,
                pinned_h2d_gbps: pinned,
                zero_copy_gbps: None,
                engine: Vec::new(),
            }],
            unmeasured: Vec::new(),
        }
    }

    fn card_link(root: &FakeRoot, calibration: Option<Calibration>, unreadable: bool) -> LinkFacts {
        let inputs = HostInputs {
            devices_spec: Some("0".into()),
            calibration,
            calibration_unreadable: unreadable,
            ..HostInputs::default()
        };
        detect_at(&root.0, &inputs).0.devices[0]
            .link
            .clone()
            .unwrap()
    }

    #[test]
    fn fresh_calibration_states_the_link() {
        let root = mixed_root("link-fresh");
        let wide = card_link(
            &root,
            Some(record(&root.0, "2026-10-17T10:00:00Z", Some(37.1))),
            false,
        );
        assert!(wide.calibrated);
        assert_eq!(wide.gbps, Some(37.1));
        assert_eq!(wide.narrow, Some(false));
        assert_eq!(wide.detail, "PCIe 37.1 GB/s (calibrated 2026-10-17)");

        let narrow = card_link(
            &root,
            Some(record(&root.0, "2026-10-17T10:00:00Z", Some(12.0))),
            false,
        );
        assert!(narrow.calibrated);
        assert_eq!(narrow.narrow, Some(true));
        assert_eq!(
            narrow.detail,
            "PCIe 12.0 GB/s (calibrated 2026-10-17; narrow, below 16 GB/s)"
        );

        let unrated = card_link(
            &root,
            Some(record(&root.0, "2026-10-17T10:00:00Z", None)),
            false,
        );
        assert!(unrated.calibrated);
        assert_eq!(unrated.gbps, None);
        assert_eq!(unrated.narrow, None);
        assert!(unrated
            .detail
            .contains("without a pinned host-to-device rate"));
    }

    #[test]
    fn stale_or_missing_calibration_states_no_link() {
        let root = mixed_root("link-stale");
        let mut stale = record(&root.0, "2026-10-17T10:00:00Z", Some(37.1));
        stale.host.cpu_model = "some other cpu".to_owned();
        let link = card_link(&root, Some(stale), false);
        assert!(!link.calibrated);
        assert_eq!(link.gbps, None);
        assert!(
            link.detail.starts_with("calibration is stale (CPU changed"),
            "{}",
            link.detail
        );
        assert!(link.detail.contains("hipfire calibrate"));

        // A record that never listed this card.
        let mut other = record(&root.0, "2026-10-17T10:00:00Z", Some(37.1));
        other.devices[0].pci_bdf = "0000:99:00.0".to_owned();
        let link = card_link(&root, Some(other), false);
        assert!(!link.calibrated);
        assert!(link
            .detail
            .starts_with("not calibrated (device 0000:64:00.0 was not calibrated)"));

        let link = card_link(&root, None, true);
        assert!(!link.calibrated);
        assert!(link.detail.contains("unreadable [calibration] record"));
    }

    fn hip_gpu(arch: &str, bus: u32, mem_info: Option<(u64, u64)>) -> HipDevice {
        HipDevice {
            arch: arch.to_owned(),
            pci_bus_id: Some(format!("0000:{bus:02x}:00.0")),
            mem_info,
        }
    }

    fn windows_memory() -> hipfire_config::HostMemory {
        hipfire_config::HostMemory {
            total_physical_bytes: 64 * GIB,
            available_physical_bytes: 40 * GIB,
            swap_total_bytes: None,
            commit_limit_bytes: None,
            commit_available_bytes: None,
            source: "test",
        }
    }

    /// #1145: native Windows has no KFD topology or /proc; the GPUs, their
    /// VRAM and host RAM come from HIP and GlobalMemoryStatusEx.
    #[test]
    fn hip_identity_supplies_devices_vram_and_host_ram() {
        let root = FakeRoot::new("hip-devices");
        let (host, notes) = detect_hip(
            &root.0,
            &HostInputs::default(),
            Ok(vec![
                hip_gpu("gfx1100", 0x03, Some((22 * GIB, 24 * GIB))),
                hip_gpu("gfx1201", 0x64, Some((30 * GIB, 32 * GIB))),
            ]),
            Some(windows_memory()),
        );
        // #1160: hipMemGetInfo is per process on Windows; the report says so once.
        assert_eq!(notes, [WINDOWS_FREE_NOTE]);
        assert_eq!(host.ram_total, Some(64 * GIB));
        assert_eq!(host.mem_available, Some(40 * GIB));
        assert_eq!(
            (host.ttm_pool, host.gtt_limit, host.gtt_used),
            (0, None, None)
        );
        assert_eq!(host.devices.len(), 2);
        let first = &host.devices[0];
        assert_eq!((first.index, first.arch.as_str()), (0, "gfx1100"));
        assert_eq!(
            (first.vram_total, first.free),
            (Some(24 * GIB), Some(22 * GIB))
        );
        assert!(!first.unified_memory);
        assert!(first.free_this_process_only && host.devices[1].free_this_process_only);
        assert_eq!(first.env_selector, "0");
        assert!(first.config_selector.is_empty());
        let second = &host.devices[1];
        assert_eq!(
            (second.vram_total, second.free),
            (Some(32 * GIB), Some(30 * GIB))
        );
        assert_eq!(second.env_selector, "1");
        assert!(second
            .link
            .as_ref()
            .unwrap()
            .detail
            .contains("hipfire calibrate"));
    }

    #[test]
    fn hip_identity_selectors_follow_an_inherited_hip_filter() {
        let root = FakeRoot::new("hip-filter");
        let inputs = HostInputs {
            hip_visible: Some("3, 5".into()),
            ..HostInputs::default()
        };
        let gpus = vec![
            hip_gpu("gfx1100", 0x03, Some((GIB, 2 * GIB))),
            hip_gpu("gfx1100", 0x04, Some((GIB, 2 * GIB))),
        ];
        let (host, _) = detect_hip(&root.0, &inputs, Ok(gpus), None);
        let selectors: Vec<_> = host
            .devices
            .iter()
            .map(|d| d.env_selector.as_str())
            .collect();
        assert_eq!(selectors, ["3", "5"]);
        assert_eq!((host.ram_total, host.mem_available), (None, None));
    }

    #[test]
    fn hip_identity_refuses_hardware_devices_and_reports_hip_failures() {
        let root = FakeRoot::new("hip-refusal");
        let inputs = HostInputs {
            devices_spec: Some("0000:03:00.0".into()),
            ..HostInputs::default()
        };
        let gpus = vec![hip_gpu("gfx1100", 0x03, Some((GIB, 2 * GIB)))];
        let (host, notes) = detect_hip(&root.0, &inputs, Ok(gpus), Some(windows_memory()));
        assert!(host.devices.is_empty());
        assert_eq!(notes.len(), 1);
        assert!(notes[0].starts_with("load refused:"), "{notes:?}");
        assert!(notes[0].contains("fix:") && notes[0].contains("HIP_VISIBLE_DEVICES"));
        assert!(!notes[0].contains("doctor"));
        assert_eq!(host.ram_total, Some(64 * GIB));

        let (host, notes) = detect_hip(
            &root.0,
            &HostInputs::default(),
            Err("failed to load amdhip64.dll: not found.\nmore".into()),
            Some(windows_memory()),
        );
        assert!(host.devices.is_empty());
        assert_eq!(
            notes,
            ["HIP runtime: failed to load amdhip64.dll: not found."]
        );

        let (host, notes) = detect_hip(
            &root.0,
            &HostInputs::default(),
            Ok(vec![hip_gpu("gfx1100", 0x03, None)]),
            None,
        );
        assert_eq!(
            (host.devices[0].vram_total, host.devices[0].free),
            (None, None)
        );
        assert_eq!(notes.len(), 1);
        assert!(notes[0].starts_with("GPU0: hipMemGetInfo failed"));
    }

    /// The calibration identity falls back to HIP's VRAM total where sysfs is
    /// absent, as `hipfire calibrate` recorded it.
    #[test]
    fn hip_identity_matches_a_calibration_record_without_sysfs() {
        let root = FakeRoot::new("hip-calibrated");
        let inputs = HostInputs {
            calibration: Some(record(&root.0, "2026-10-17T10:00:00Z", Some(37.1))),
            ..HostInputs::default()
        };
        let gpus = vec![hip_gpu("gfx1201", 0x64, Some((30 * GIB, 32 * GIB)))];
        let (host, _) = detect_hip(&root.0, &inputs, Ok(gpus), None);
        let link = host.devices[0].link.clone().unwrap();
        assert!(link.calibrated, "{}", link.detail);
        assert_eq!(link.gbps, Some(37.1));
    }
}
