//! Free device memory on unified-memory APUs.
//!
//! On a discrete GPU `hipMemGetInfo` reports private VRAM. On an APU it
//! reports the pool the HSA agent allocates from: the BIOS carve-out, or,
//! when GTT is larger than the carve-out (Strix Halo with a 512 MiB
//! carve-out and a 122 GiB TTM `pages_limit`), the GTT pool. Two kernel
//! behaviours exist for the free figure of such a pool:
//!
//! - Kernels with the KFD patch that bounds APU available memory by host
//!   available memory (Nov 2026, backported to 6.18 stable; halo runs
//!   7.4.0-cachyos) report `min(KFD room, MemAvailable)`. KFD room is
//!   `pages_limit` minus live GTT; a freed BO leaves the live figure at
//!   once, so pages parked in TTM's page pool are already inside KFD room.
//!   `MemAvailable` excludes the parked pages.
//! - Kernels before that patch report KFD room alone, which ignores host
//!   RAM pressure (anonymous memory, page cache): it can report 118 GiB
//!   free while `MemAvailable` is 13.5 GiB, and sizing from it reaches the
//!   global OOM killer.
//!
//! [`device_free_from`] is the one rule every free-memory sizing site uses
//! (through `Gpu::device_mem_info`): a discrete GPU, or an APU whose device
//! pool is its carve-out, keeps `hipMemGetInfo`'s figure; a GTT-backed APU
//! takes `min(hipMemGetInfo free + pool credit, device total - live GTT,
//! MemAvailable - CMA + pool estimate)`, where CMA is the larger of
//! `CmaFree` and the CMA pageblocks (`CmaTotal` or `/proc/zoneinfo` `cma`,
//! which includes KHO scratch). The pool credit restores the parked pages
//! that the `MemAvailable` term excludes; on halo that term binds, so the
//! guard there is effectively `MemAvailable - CMA + pool estimate`. The cap
//! (device total minus the live GTT the census read) keeps the credit from
//! counting parked pages twice on hosts where the KFD room term binds, and
//! on pre-patch kernels. The credit fails closed: it is 0 unless the
//! backing is known to be GTT and the GTT census was fully read, and the
//! pool estimate is 0 when the census is unreadable.

use std::path::Path;

/// TTM's page limit, in pages, which caps every GTT allocation on the host.
pub const TTM_PAGES_LIMIT: &str = "/sys/module/ttm/parameters/pages_limit";

/// TTM's page pool cap, in pages. Freed GTT pages past it go back to the
/// kernel at once.
pub const TTM_PAGE_POOL_SIZE: &str = "/sys/module/ttm/parameters/page_pool_size";

/// TTM's page size on x86_64, the only host ROCm supports.
pub const TTM_PAGE_BYTES: u64 = 4096;

/// Host memory outside every `/proc/meminfo` counter that is not TTM's pool:
/// other drivers' pages, DMA buffers, firmware. [`ttm_pool_estimate_from`]
/// never counts this much as pool. Measured on the 5-card gfx1201 host with
/// the pool empty and 46.2 GiB of live GTT: 2.76 GiB.
pub const UNTRACKED_KERNEL_BYTES: u64 = 4 << 30;

/// `/proc/meminfo` fields, in bytes, that together account for every
/// allocated page except driver pages (TTM's pool and live GTT among them).
/// Subset fields (`Shmem`, `Mlocked`, `AnonHugePages`, ...) are left out.
const MEMINFO_TRACKED: &[&str] = &[
    "MemFree",
    "Buffers",
    "Cached",
    "SwapCached",
    "AnonPages",
    "Slab",
    "KernelStack",
    "ShadowCallStack",
    "PageTables",
    "SecPageTables",
    "VmallocUsed",
    "Percpu",
    "Hugetlb",
    "Zswap",
    "Unaccepted",
    "Balloon",
];

/// A `/proc/meminfo` field (`kB`) in bytes.
pub fn meminfo_field(meminfo: &str, key: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix(key)?.strip_prefix(':')?;
        rest.split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    })
}

/// `/proc/zoneinfo` page size. x86_64 is the only host ROCm supports.
const ZONEINFO_PAGE_BYTES: u64 = 4096;

/// Below this, a KHO scratch region is not worth a warning.
pub const KHO_WARN_BYTES: u64 = 1 << 30;

/// Pages of CMA pageblocks summed over every zone of `/proc/zoneinfo` text:
/// the per-zone `cma` line, never `nr_free_cma` (free CMA pages). Includes
/// pageblocks outside any registered CMA area (KHO scratch).
pub fn zoneinfo_cma_pages(zoneinfo: &str) -> u64 {
    zoneinfo
        .lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            (words.next()? == "cma").then_some(())?;
            words.next()?.parse::<u64>().ok()
        })
        .fold(0, u64::saturating_add)
}

/// Bytes of CMA pageblocks: `max(CmaTotal, Σ zoneinfo cma pages)`. Only
/// movable allocations can use them. Without zoneinfo this is `CmaTotal`.
/// A missing `CmaTotal` counts as 0.
pub fn cma_region_bytes(meminfo: &str, zoneinfo: Option<&str>) -> u64 {
    let cma_total = meminfo_field(meminfo, "CmaTotal").unwrap_or(0);
    let zones = zoneinfo
        .map(|text| zoneinfo_cma_pages(text).saturating_mul(ZONEINFO_PAGE_BYTES))
        .unwrap_or(0);
    cma_total.max(zones)
}

/// Bytes of CMA pageblocks outside any registered CMA area (`Σ zoneinfo cma
/// − CmaTotal`), the Kexec HandOver scratch release on kernels with
/// `CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y` (Ubuntu 7.0 generic). `None` when
/// zoneinfo is unreadable or there is none.
pub fn kho_scratch_from(meminfo: &str, zoneinfo: Option<&str>) -> Option<u64> {
    let zones = zoneinfo_cma_pages(zoneinfo?).saturating_mul(ZONEINFO_PAGE_BYTES);
    let scratch = zones.saturating_sub(meminfo_field(meminfo, "CmaTotal").unwrap_or(0));
    (scratch > 0).then_some(scratch)
}

/// Host bytes available to unmovable allocations, including pinned GTT.
///
/// `MemAvailable` includes CMA pageblocks, but only movable allocations can
/// use them: free pages (`CmaFree`) and page cache sitting in them (direct
/// reclaim for unmovable requests skips CMA folios). Subtract
/// `max(CmaFree, cma_region)` ([`cma_region_bytes`]) even when `CmaTotal` is
/// zero (KHO scratch is in no registered area). Missing `CmaFree` counts as
/// zero; missing `MemAvailable` returns `None`.
pub fn meminfo_available_bytes(meminfo: &str, zoneinfo: Option<&str>) -> Option<u64> {
    let cma = meminfo_field(meminfo, "CmaFree")
        .unwrap_or(0)
        .max(cma_region_bytes(meminfo, zoneinfo));
    Some(meminfo_field(meminfo, "MemAvailable")?.saturating_sub(cma))
}

/// Live `/proc/zoneinfo` text; `None` when unreadable.
pub fn read_zoneinfo() -> Option<String> {
    std::fs::read_to_string("/proc/zoneinfo").ok()
}

/// Live [`kho_scratch_from`].
pub fn kho_scratch_bytes() -> Option<u64> {
    kho_scratch_from(
        &std::fs::read_to_string("/proc/meminfo").ok()?,
        read_zoneinfo().as_deref(),
    )
}

/// The warning for KHO scratch of `bytes`, `None` under [`KHO_WARN_BYTES`].
pub fn kho_scratch_warning(bytes: u64) -> Option<String> {
    (bytes >= KHO_WARN_BYTES).then(|| {
        format!(
            "KHO scratch reserves {:.1} GiB unusable by the GPU; boot with kho=off to reclaim it",
            bytes as f64 / (1u64 << 30) as f64
        )
    })
}

/// Live host RAM available to unmovable allocations, without TTM pool credit.
pub fn mem_available_bytes() -> Option<u64> {
    meminfo_available_bytes(
        &std::fs::read_to_string("/proc/meminfo").ok()?,
        read_zoneinfo().as_deref(),
    )
}

/// Total host RAM from `/proc/meminfo`, in bytes.
pub fn host_total_bytes() -> Option<u64> {
    meminfo_field(&std::fs::read_to_string("/proc/meminfo").ok()?, "MemTotal")
}

/// A sysfs integer.
pub fn read_sysfs_u64(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// `mem_info_gtt_used` summed over every amdgpu device, read from the drm
/// directory `drm_dir` (`/sys/class/drm` on the live system; injectable for
/// tests). Host allocations may count against another device than the one
/// the process runs on (on a 5-card gfx1201 host, a card-2 process's
/// host-mapped experts show in card 0's `mem_info_gtt_used`).
///
/// A card without the counter is not an amdgpu device (i915, xe, nouveau,
/// nvidia-drm, evdi): skip it, so one such card beside an amdgpu card does
/// not switch the census off (HIPF-2297 S1). The census fails closed
/// (`None`) when the directory is unreadable, when no amdgpu card is
/// present, or when an existing counter does not read or parse. A partial
/// census understates the live GTT, and the pool estimate would count the
/// missing live GTT as parked pool and over-admit (HIPF-2271 B1). Callers
/// that credit the pool must fail closed on `None`.
pub fn amdgpu_gtt_used_bytes_at(drm_dir: &Path) -> Option<u64> {
    let mut used_bytes = 0u64;
    let mut counters = 0usize;
    for card in std::fs::read_dir(drm_dir).ok()?.flatten() {
        let name = card.file_name();
        let is_card = name
            .to_str()
            .and_then(|name| name.strip_prefix("card"))
            .is_some_and(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()));
        if !is_card {
            continue;
        }
        let counter = card.path().join("device/mem_info_gtt_used");
        let text = match std::fs::read_to_string(&counter) {
            Ok(text) => text,
            // No counter file: not an amdgpu card. Skip it.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            // The counter exists but does not read: fail closed.
            Err(_) => return None,
        };
        let Ok(value) = text.trim().parse::<u64>() else {
            return None;
        };
        counters += 1;
        used_bytes += value;
    }
    (counters > 0).then_some(used_bytes)
}

/// Live [`amdgpu_gtt_used_bytes_at`] over `/sys/class/drm`.
pub fn amdgpu_gtt_used_bytes() -> Option<u64> {
    amdgpu_gtt_used_bytes_at(Path::new("/sys/class/drm"))
}

/// Estimate of the freed GTT pages TTM keeps in its page pool, from
/// `/proc/meminfo` text, the GTT amdgpu devices hold, and TTM's
/// `page_pool_size` in pages.
///
/// The pool is invisible to an unprivileged process: its pages are in no
/// `/proc/meminfo` counter, so `MemAvailable` excludes them, and
/// `mem_info_gtt_used` drops them when their buffer is freed (only root's
/// `/sys/kernel/debug/ttm/page_pool` reads it). It is `MemTotal` minus every
/// tracked counter, minus the live GTT and [`UNTRACKED_KERNEL_BYTES`], capped
/// at `page_pool_size`. `None` when a field is missing.
pub fn ttm_pool_estimate_from(meminfo: &str, gtt_used: u64, pool_size_pages: u64) -> Option<u64> {
    let field = |key: &str| meminfo_field(meminfo, key);
    let total = field("MemTotal")?;
    field("MemFree")?;
    let tracked: u64 = MEMINFO_TRACKED
        .iter()
        .filter_map(|key| field(key))
        .sum::<u64>()
        + field("KReclaimable")?.saturating_sub(field("SReclaimable")?);
    let untracked = total
        .saturating_sub(tracked)
        .saturating_sub(gtt_used)
        .saturating_sub(UNTRACKED_KERNEL_BYTES);
    Some(untracked.min(pool_size_pages.saturating_mul(TTM_PAGE_BYTES)))
}

/// Host RAM held in TTM's page pool (freed GTT pages amdgpu parks there, up
/// to `page_pool_size`) that the next GTT allocation takes first and TTM's
/// shrinker returns under pressure. 0 when sysfs or `/proc/meminfo` is
/// unreadable. Ungated: callers decide whether their allocations are GTT.
pub fn ttm_pool_bytes() -> u64 {
    let estimate = || -> Option<u64> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let pool_size_pages = read_sysfs_u64(TTM_PAGE_POOL_SIZE.as_ref())?;
        ttm_pool_estimate_from(&meminfo, amdgpu_gtt_used_bytes()?, pool_size_pages)
    };
    estimate().unwrap_or(0)
}

/// Host RAM a GTT allocation can still take: `MemAvailable - CMA` (see
/// [`meminfo_available_bytes`]) plus TTM's pool estimate. `None` when
/// `/proc/meminfo` has no `MemAvailable`.
pub fn host_available_from(
    meminfo: &str,
    zoneinfo: Option<&str>,
    gtt_used: u64,
    pool_size_pages: u64,
) -> Option<u64> {
    let available = meminfo_available_bytes(meminfo, zoneinfo)?;
    let pool = ttm_pool_estimate_from(meminfo, gtt_used, pool_size_pages).unwrap_or(0);
    Some(available.saturating_add(pool))
}

/// Host RAM a GTT allocation can still take, and the pool estimate behind
/// it, from one set of inputs: `(host available, pool bytes)`. Pure; the
/// live wrapper is [`host_available_and_pool_bytes`].
///
/// `gtt_used` is the GTT census ([`amdgpu_gtt_used_bytes`]). `None` means
/// the census was not fully read: the pool estimate is 0 then (fail closed
/// — a partial census would count live GTT as parked pool and over-admit),
/// and the host side is `MemAvailable - CMA` alone. `None` when
/// `/proc/meminfo` has no `MemAvailable`.
pub fn host_available_and_pool_from(
    meminfo: &str,
    zoneinfo: Option<&str>,
    gtt_used: Option<u64>,
    pool_size_pages: u64,
) -> Option<(u64, u64)> {
    let available = meminfo_available_bytes(meminfo, zoneinfo)?;
    let pool = match gtt_used {
        Some(used) => ttm_pool_estimate_from(meminfo, used, pool_size_pages).unwrap_or(0),
        None => 0,
    };
    Some((available.saturating_add(pool), pool))
}

/// Live [`host_available_and_pool_from`] plus the GTT census itself:
/// `(host available, pool bytes, census)`. `None` when `MemAvailable` is
/// unreadable; an unreadable TTM pool cap counts as empty, unreadable
/// zoneinfo as no extra CMA region. One read keeps the figures consistent
/// for [`device_free_from`], which credits the pool on both sides of its
/// `min` and caps the hip side at the device total minus the census.
pub fn host_available_and_pool_bytes() -> Option<(u64, u64, Option<u64>)> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let pool_size_pages = read_sysfs_u64(TTM_PAGE_POOL_SIZE.as_ref()).unwrap_or(0);
    let gtt_used = amdgpu_gtt_used_bytes();
    let (available, pool) = host_available_and_pool_from(
        &meminfo,
        read_zoneinfo().as_deref(),
        gtt_used,
        pool_size_pages,
    )?;
    Some((available, pool, gtt_used))
}

/// Live [`host_available_from`]: `None` when `MemAvailable` is unreadable;
/// an unreadable TTM pool or GTT census counts as empty (fail closed),
/// unreadable zoneinfo as no extra CMA region.
pub fn host_available_bytes() -> Option<u64> {
    host_available_and_pool_bytes().map(|(available, _, _)| available)
}

/// The amdgpu carve-out (`mem_info_vram_total`) of the PCI device
/// `pci_bus_id` (`0000:c0:00.0`), `None` when sysfs does not expose it.
pub fn carveout_total_bytes(pci_bus_id: &str) -> Option<u64> {
    let bdf = pci_bus_id.trim().to_ascii_lowercase();
    read_sysfs_u64(
        &Path::new("/sys/bus/pci/devices")
            .join(bdf)
            .join("mem_info_vram_total"),
    )
}

/// What one free-memory query sees: `hipMemGetInfo` and, on a unified-memory
/// device, the host side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// `hipMemGetInfo` free bytes.
    pub device_free: u64,
    /// `hipMemGetInfo` total bytes.
    pub device_total: u64,
    /// `hipDeviceAttributeIntegrated`.
    pub uma: bool,
    /// The carve-out (`mem_info_vram_total`), when sysfs exposes it.
    pub carveout_total: Option<u64>,
    /// `MemAvailable - CMA` plus TTM's pool estimate ([`host_available_and_pool_from`]).
    pub host_available: Option<u64>,
    /// The pool estimate of the same read as `host_available`. On kernels
    /// with the KFD host-available patch the `MemAvailable` term of
    /// `hipMemGetInfo` excludes the parked pages, so [`device_free_from`]
    /// credits this back on the hip side of a GTT-backed APU. On pre-patch
    /// kernels and on hosts where the KFD room term binds, the parked pages
    /// are already inside the hip figure, and the cap in
    /// [`device_free_from`] keeps the credit from counting them twice.
    /// Always 0 from [`DeviceMemory::from_sysfs_query`]: amdgpu's
    /// `mem_info_gtt_used` drops the parked pages when their buffer frees,
    /// so a sysfs rebuild of the hip figure already excludes them.
    pub ttm_pool_counted_used: u64,
    /// The live GTT census of the same read ([`amdgpu_gtt_used_bytes`]).
    /// `None` when the census was not fully read: [`device_free_from`]
    /// then credits no pool and cannot subtract the live GTT from its cap
    /// (fail closed). `None` from [`DeviceMemory::from_sysfs_query`].
    pub gtt_used: Option<u64>,
}

impl DeviceMemory {
    /// The construction every `hipMemGetInfo` query site shares:
    /// `Gpu::device_mem_info`, `Gpu::device_mem_info_for` and the HIP path
    /// of `hipfire fit`. Reads the host side, the pool estimate and the GTT
    /// census from one `/proc/meminfo` read, and only for a unified-memory
    /// device whose pool is larger than its carve-out (the host clamp of
    /// [`gtt_backed`]); anything else gets no host figures.
    pub fn from_hip_query(
        device_free: u64,
        device_total: u64,
        uma: bool,
        carveout_total: Option<u64>,
    ) -> Self {
        let host = (uma && gtt_backed(device_total, carveout_total))
            .then(host_available_and_pool_bytes)
            .flatten();
        Self::from_hip_query_with(device_free, device_total, uma, carveout_total, host)
    }

    /// The pure core of [`DeviceMemory::from_hip_query`], tested once.
    /// `host` is the live read ([`host_available_and_pool_bytes`]):
    /// `(host available, pool estimate, GTT census)`, or `None` when
    /// unreadable or not taken.
    fn from_hip_query_with(
        device_free: u64,
        device_total: u64,
        uma: bool,
        carveout_total: Option<u64>,
        host: Option<(u64, u64, Option<u64>)>,
    ) -> Self {
        let (host_available, pool, gtt_used) = match host {
            Some((available, pool, census)) => (Some(available), pool, census),
            None => (None, 0, None),
        };
        DeviceMemory {
            device_free,
            device_total,
            uma,
            carveout_total,
            host_available,
            ttm_pool_counted_used: pool,
            gtt_used,
        }
    }

    /// The construction of a hip figure rebuilt from amdgpu's sysfs
    /// counters (the sysfs path of `hipfire fit`). The rebuilt figure
    /// (`mem_info_gtt_total - mem_info_gtt_used`) already excludes the
    /// parked pool pages, so the pool credit is 0 and no census is passed:
    /// passing a nonzero credit here would count the parked pages twice
    /// (HIPF-2271 mutant F2). `host_available` is the caller's host read.
    pub fn from_sysfs_query(
        device_free: u64,
        device_total: u64,
        uma: bool,
        carveout_total: Option<u64>,
        host_available: Option<u64>,
    ) -> Self {
        DeviceMemory {
            device_free,
            device_total,
            uma,
            carveout_total,
            host_available,
            ttm_pool_counted_used: 0,
            gtt_used: None,
        }
    }
}

/// Whether a unified-memory device allocates from GTT (system RAM shared
/// with the host) rather than its carve-out: the device pool is larger than
/// the carve-out. An unknown carve-out counts as GTT for the host clamp (the
/// safe answer there: the clamp only ever lowers the figure).
pub fn gtt_backed(device_total: u64, carveout_total: Option<u64>) -> bool {
    carveout_total.is_none_or(|carveout| device_total > carveout)
}

/// Whether the backing is known to be GTT: the carve-out was read and the
/// device pool is larger than it. Unlike [`gtt_backed`], an unknown
/// carve-out is not GTT here. The pool credit of [`device_free_from`]
/// requires this: with an unknown backing the credit could exceed the real
/// free memory of a carve-out-backed APU (HIPF-2271 B1), so the credit
/// fails closed and only the host clamp applies.
pub fn known_gtt_backed(device_total: u64, carveout_total: Option<u64>) -> bool {
    carveout_total.is_some_and(|carveout| device_total > carveout)
}

/// Free bytes a device allocation can take. Discrete GPUs and carve-out
/// APUs: `hipMemGetInfo`'s free figure. GTT-backed APUs:
/// `min(hipMemGetInfo free + pool credit, device total - live GTT,
/// MemAvailable - CMA + pool estimate)`; `None` when the host side is
/// unreadable there (callers refuse rather than size blind).
///
/// The pool credit fails closed (HIPF-2271 B1): it applies only when the
/// backing is known GTT ([`known_gtt_backed`]) and the GTT census was fully
/// read; otherwise the hip side keeps the raw `hipMemGetInfo` figure, as
/// before the credit existed. The cap is the device total minus the live
/// GTT the census read (HIPF-2271 S1): parked pool pages are already absent
/// from the live figure, so an uncapped credit would count them twice on
/// hosts where the KFD room term of `hipMemGetInfo` binds, and on kernels
/// before the KFD host-available patch. Without a census the cap cannot
/// subtract, but the credit is 0 then, so the hip side is the raw figure.
pub fn device_free_from(memory: DeviceMemory) -> Option<u64> {
    if !memory.uma || !gtt_backed(memory.device_total, memory.carveout_total) {
        return Some(memory.device_free);
    }
    let credit = if known_gtt_backed(memory.device_total, memory.carveout_total)
        && memory.gtt_used.is_some()
    {
        memory.ttm_pool_counted_used
    } else {
        0
    };
    let cap = memory.gtt_used.map_or(memory.device_total, |used| {
        memory.device_total.saturating_sub(used)
    });
    let hip_free = memory.device_free.saturating_add(credit).min(cap);
    Some(hip_free.min(memory.host_available?))
}

/// Apply the emu capacity cap (EMU-DESIGN.md §3) to a raw `(free, total)`
/// already clamped by [`device_free_from`]. Pure; `Gpu::device_mem_info` feeds
/// it a ledger snapshot only while an emu profile is installed.
///
/// `used` is this process's managed charge (committed + pending), never
/// `real_total - real_free`.
///
/// - Discrete: `total = device_bytes`,
///   `free = min(raw_free, total - used.device)`.
/// - UMA: `total = G` (the GTT limit),
///   `free = min(raw_free, G - used.gtt, S - used.shared_host)`; a device
///   backing also consumes GTT and shared bytes, so those two dimensions
///   already include device charges.
pub fn emu_capped_mem_info(
    raw_free: u64,
    snapshot: &hipfire_config::emu_budget::BudgetSnapshot,
) -> (u64, u64) {
    let limits = &snapshot.limits;
    let used = |committed: u64, pending: u64| committed.saturating_add(pending);
    let total = if limits.uma {
        limits.gtt_bytes.unwrap_or(limits.device_bytes)
    } else {
        limits.device_bytes
    };
    let mut free = raw_free.min(limits.device_bytes.saturating_sub(used(
        snapshot.committed.device_bytes,
        snapshot.pending.device_bytes,
    )));
    if limits.uma {
        if let Some(gtt) = limits.gtt_bytes {
            free = free.min(gtt.saturating_sub(used(
                snapshot.committed.gtt_bytes,
                snapshot.pending.gtt_bytes,
            )));
        }
        if let Some(shared) = limits.shared_host_bytes {
            free = free.min(shared.saturating_sub(used(
                snapshot.committed.shared_host_bytes,
                snapshot.pending.shared_host_bytes,
            )));
        }
    }
    (free, total)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// hipx (Strix Halo, Ubuntu 7.0 generic, KHO on): `CmaTotal` 0, the KHO
    /// scratch (760 + 8,476 + 4,300 MiB) in the per-zone `cma` lines, and
    /// `CmaFree` down to 0.45 GiB once page cache fills it.
    const HIPX_MEMINFO: &str = "MemAvailable: 70000080 kB\nCmaTotal: 0 kB\nCmaFree: 470684 kB\n";
    const HIPX_ZONEINFO: &str = "\
Node 0, zone      DMA
  pages free     3840
        boost    0
        managed  3840
        cma      0
      nr_free_pages 3840
      nr_free_cma  0
Node 0, zone    DMA32
  pages free     123824
        boost    0
        spanned  1044480
        managed  353871
        cma      194560
      nr_free_pages 123824
      nr_free_cma  61919
Node 0, zone   Normal
  pages free     5000000
        managed  32000000
        cma      3270656
      nr_free_pages 5000000
      nr_free_cma  3000000
Node 0, zone  Movable
        cma      0
      nr_free_cma  0
Node 0, zone   Device
        cma      0
      nr_free_cma  0
";
    const HIPX_KHO_BYTES: u64 = 13_536 << 20;

    #[test]
    fn zoneinfo_cma_sums_the_cma_lines_only() {
        assert_eq!(zoneinfo_cma_pages(HIPX_ZONEINFO), 3_465_216);
        assert_eq!(zoneinfo_cma_pages(HIPX_ZONEINFO) * 4096, HIPX_KHO_BYTES);
        // `nr_free_cma` and malformed lines never count.
        assert_eq!(
            zoneinfo_cma_pages("      nr_free_cma  99\n        cma      x\n"),
            0
        );
        assert_eq!(zoneinfo_cma_pages(""), 0);
    }

    #[test]
    fn hipx_available_excludes_the_whole_kho_scratch() {
        let expected = 70_000_080 * 1024 - HIPX_KHO_BYTES;
        assert_eq!(
            meminfo_available_bytes(HIPX_MEMINFO, Some(HIPX_ZONEINFO)),
            Some(expected)
        );
        assert_eq!(
            host_available_from(HIPX_MEMINFO, Some(HIPX_ZONEINFO), 0, 0),
            Some(expected)
        );
        assert_eq!(
            cma_region_bytes(HIPX_MEMINFO, Some(HIPX_ZONEINFO)),
            HIPX_KHO_BYTES
        );
        assert_eq!(
            kho_scratch_from(HIPX_MEMINFO, Some(HIPX_ZONEINFO)),
            Some(HIPX_KHO_BYTES)
        );
    }

    #[test]
    fn no_cma_host_is_unchanged() {
        let host = "MemAvailable: 4096 kB\n";
        let zoneinfo = "Node 0, zone   Normal\n        cma      0\n      nr_free_cma  0\n";
        assert_eq!(meminfo_available_bytes(host, Some(zoneinfo)), Some(4 << 20));
        assert_eq!(meminfo_available_bytes(host, None), Some(4 << 20));
        assert_eq!(cma_region_bytes(host, Some(zoneinfo)), 0);
        assert_eq!(kho_scratch_from(host, Some(zoneinfo)), None);
        assert_eq!(meminfo_available_bytes("CmaFree: 4096 kB\n", None), None);
    }

    #[test]
    fn real_cma_area_subtracts_the_region_and_is_not_kho() {
        let host = "MemAvailable: 16777216 kB\nCmaTotal: 4194304 kB\nCmaFree: 1048576 kB\n";
        let zoneinfo =
            "Node 0, zone   Normal\n        cma      1048576\n      nr_free_cma  262144\n";
        assert_eq!(
            meminfo_available_bytes(host, Some(zoneinfo)),
            Some(12 * GIB)
        );
        assert_eq!(kho_scratch_from(host, Some(zoneinfo)), None);
        // Without zoneinfo CmaTotal alone is the region.
        assert_eq!(meminfo_available_bytes(host, None), Some(12 * GIB));
    }

    #[test]
    fn cma_free_above_the_region_wins() {
        // No zoneinfo and no CmaTotal: CmaFree is the only figure.
        let host = "MemAvailable: 81450396 kB\nCmaTotal: 0 kB\nCmaFree: 13858816 kB\n";
        assert_eq!(
            meminfo_available_bytes(host, None),
            Some((81_450_396 - 13_858_816) * 1024)
        );
        // CmaFree 5 GiB over a 4 GiB region.
        let host = "MemAvailable: 16777216 kB\nCmaTotal: 4194304 kB\nCmaFree: 5242880 kB\n";
        assert_eq!(meminfo_available_bytes(host, None), Some(11 * GIB));
    }

    #[test]
    fn zoneinfo_unreadable_falls_back_to_cma_total() {
        let host = "MemAvailable: 16777216 kB\nCmaTotal: 2097152 kB\nCmaFree: 1048576 kB\n";
        assert_eq!(meminfo_available_bytes(host, None), Some(14 * GIB));
        assert_eq!(cma_region_bytes(host, None), 2 * GIB);
        assert_eq!(kho_scratch_from(HIPX_MEMINFO, None), None);
    }

    #[test]
    fn meminfo_available_saturates_when_cma_exceeds_available() {
        assert_eq!(
            meminfo_available_bytes("MemAvailable: 1024 kB\nCmaFree: 2048 kB\n", None),
            Some(0)
        );
        let zoneinfo = "Node 0, zone   Normal\n        cma      262144\n";
        assert_eq!(
            meminfo_available_bytes("MemAvailable: 1024 kB\n", Some(zoneinfo)),
            Some(0)
        );
    }

    #[test]
    fn meminfo_available_rejects_byte_count_overflow() {
        assert_eq!(
            meminfo_available_bytes("MemAvailable: 18446744073709551615 kB\n", None),
            None
        );
    }

    #[test]
    fn kho_warning_text_and_threshold() {
        assert_eq!(
            kho_scratch_warning(HIPX_KHO_BYTES).as_deref(),
            Some("KHO scratch reserves 13.2 GiB unusable by the GPU; boot with kho=off to reclaim it")
        );
        assert_eq!(kho_scratch_warning(KHO_WARN_BYTES - 1), None);
        assert!(kho_scratch_warning(KHO_WARN_BYTES).is_some());
    }

    /// `/proc/meminfo` text from `(field, MiB)` pairs.
    fn meminfo(fields: &[(&str, u64)]) -> String {
        fields
            .iter()
            .map(|(key, mib)| format!("{key}:{:>16} kB\n", mib << 10))
            .collect()
    }

    /// The measured 5-card gfx1201 host (MemTotal 128865156 kB, pool cap
    /// 16108144 pages), 5 x 16 MiB of idle GTT, and `pool_mib` of pages outside
    /// every counter on top of `baseline_mib`.
    fn gfx1201_host(pool_mib: u64, baseline_mib: u64) -> String {
        let total = 128_865_156 >> 10;
        let (anon, slab, sreclaim) = (14 << 10, 3 << 10, 2 << 10);
        let cached = total - pool_mib - baseline_mib - 80 - anon - slab - 1024;
        meminfo(&[
            ("MemTotal", total),
            ("MemFree", 1024),
            ("MemAvailable", 45_800),
            ("Cached", cached),
            ("SwapCached", 0),
            ("AnonPages", anon),
            ("Shmem", 2048),
            ("KReclaimable", sreclaim),
            ("Slab", slab),
            ("SReclaimable", sreclaim),
        ])
    }

    /// halo's `/proc/meminfo` shape (MemTotal 131003480 kB, `page_pool_size`
    /// 32000000 pages): `live_gtt_mib` of GTT in use, `pool_mib` parked in
    /// TTM's pool, `anon_mib` of host processes, and `available_mib` of
    /// `MemAvailable`. The fixture puts exactly [`UNTRACKED_KERNEL_BYTES`]
    /// outside every counter beside the pool and the live GTT, so the pool
    /// estimate equals `pool_mib` exactly.
    fn halo_host(available_mib: u64, anon_mib: u64, pool_mib: u64, live_gtt_mib: u64) -> String {
        let total = 131_003_480 >> 10;
        let (slab, sreclaim, free) = (2 << 10, 1 << 10, 1024);
        let cached = total - anon_mib - slab - free - pool_mib - live_gtt_mib - 4096;
        meminfo(&[
            ("MemTotal", total),
            ("MemFree", free),
            ("MemAvailable", available_mib),
            ("Cached", cached),
            ("AnonPages", anon_mib),
            ("KReclaimable", sreclaim),
            ("Slab", slab),
            ("SReclaimable", sreclaim),
        ])
    }

    const HALO_POOL_PAGES: u64 = 32_000_000;
    /// The real `hipMemGetInfo` total on halo: 124398 MiB (the arm logs show
    /// `GPU dev 0: gfx1151 (130.4 GB VRAM, HIP 7.2)`).
    const HALO_DEVICE_TOTAL: u64 = 124_398 << 20;
    /// The real carve-out on halo: `mem_info_vram_total` 536870912 B.
    const HALO_CARVEOUT: u64 = 512 << 20;
    /// The live GTT census at the HIPF-2209 arm-2 start: 30703616 B
    /// measured, modeled as 29 MiB.
    const HALO_CENSUS_AT_ARM2: u64 = 29 << 20;

    /// The fixture-world equivalent of [`DeviceMemory::from_hip_query`]: the
    /// host read of `meminfo` with `live_gtt` as the census, then the pure
    /// core. With a post-patch kernel model, `device_free` equals
    /// `min(KFD room, MemAvailable)` of the fixture.
    fn halo(device_free: u64, meminfo: &str, live_gtt: u64) -> DeviceMemory {
        let host = host_available_and_pool_from(meminfo, None, Some(live_gtt), HALO_POOL_PAGES)
            .map(|(available, pool)| (available, pool, Some(live_gtt)));
        DeviceMemory::from_hip_query_with(
            device_free,
            HALO_DEVICE_TOTAL,
            true,
            Some(HALO_CARVEOUT),
            host,
        )
    }

    #[test]
    fn ttm_pool_estimate_credits_only_untracked_pages_past_the_baseline() {
        const POOL_PAGES: u64 = 16_108_144;
        let gtt = 5 * (16 << 20);
        let mib = |bytes: u64| bytes >> 20;
        // The measured baseline (2.76 GiB, pool empty) is never credited.
        assert_eq!(
            ttm_pool_estimate_from(&gfx1201_host(0, 2826), gtt, POOL_PAGES),
            Some(0)
        );
        // The reported leftover: 15,292,712 pool pages (59,737 MiB).
        let pool = ttm_pool_estimate_from(&gfx1201_host(59_737, 2826), gtt, POOL_PAGES).unwrap();
        assert_eq!(mib(pool), 59_737 + 2826 - (UNTRACKED_KERNEL_BYTES >> 20));
        // Capped at page_pool_size.
        let capped = ttm_pool_estimate_from(&gfx1201_host(59_737, 2826), gtt, 1 << 20).unwrap();
        assert_eq!(capped, (1 << 20) * TTM_PAGE_BYTES);
        // Live GTT (another host-mapped Flash-Next) is not pool.
        let live = ttm_pool_estimate_from(&gfx1201_host(0, 2826), 46 << 30, POOL_PAGES);
        let held = ttm_pool_estimate_from(&gfx1201_host(46 << 10, 2826), 46 << 30, POOL_PAGES);
        assert_eq!((live, held), (Some(0), Some(0)));
    }

    #[test]
    fn discrete_gpu_keeps_the_hip_figure() {
        // A full host (MemAvailable 1 GiB, nothing pooled) changes nothing on
        // a discrete card: its VRAM is private.
        let host = halo_host(1024, 100 << 10, 0, 0);
        let memory = DeviceMemory::from_sysfs_query(
            30 * GIB,
            32 * GIB,
            false,
            Some(32 * GIB),
            host_available_from(&host, None, 0, HALO_POOL_PAGES),
        );
        assert_eq!(device_free_from(memory), Some(30 * GIB));
        // Unreadable host memory does not matter there either.
        let blind = DeviceMemory {
            host_available: None,
            carveout_total: None,
            ..memory
        };
        assert_eq!(device_free_from(blind), Some(30 * GIB));
    }

    #[test]
    fn carveout_apu_keeps_the_hip_figure() {
        // The old 96 GiB carve-out layout: hipMemGetInfo is the carve-out,
        // private memory MemAvailable does not include.
        let host = halo_host(20 << 10, 8 << 10, 0, 0);
        let memory = DeviceMemory::from_sysfs_query(
            90 * GIB,
            96 * GIB,
            true,
            Some(96 * GIB),
            host_available_from(&host, None, 0, HALO_POOL_PAGES),
        );
        assert_eq!(device_free_from(memory), Some(90 * GIB));
    }

    #[test]
    fn gtt_apu_clamps_to_host_memory_under_pressure() {
        // A kernel WITHOUT the KFD host-available patch: hipMemGetInfo
        // reports KFD room alone (118 GiB) while MemAvailable is 13.5 GiB
        // and a 20 GiB host process is resident. The host clamp binds.
        let host = halo_host(13_824, 20 << 10, 0, 0);
        let free = device_free_from(halo(118 * GIB, &host, 0)).unwrap();
        assert_eq!(free, 13_824 << 20);
    }

    #[test]
    fn gtt_apu_counts_freed_gtt_parked_in_the_ttm_pool() {
        // A kernel WITH the KFD patch (halo's): after a Flash-Next process
        // exits, MemAvailable is 28 GiB and ~79 GiB of its GTT is parked in
        // TTM's pool. hipMemGetInfo free is min(KFD room, MemAvailable) =
        // 28 GiB, because the MemAvailable term excludes the parked pages.
        // The credit restores them on the hip side; the host side already
        // counts them. Both sides give 107 GiB.
        let pool_mib = 79 << 10;
        let host = halo_host(28 << 10, 2 << 10, pool_mib, 0);
        let free = device_free_from(halo(28 * GIB, &host, 0)).unwrap();
        assert_eq!(free, (28 << 30) + (pool_mib << 20));
    }

    #[test]
    fn gtt_apu_host_side_binds_when_cma_holds_part_of_the_credit() {
        // Post-patch kernel, KHO scratch in the CMA region: the host side
        // subtracts the CMA region and binds below the credited hip side.
        // Kills the mutant that adds the pool after the min (it would
        // overstate by the whole pool).
        let host = halo_host(35 << 10, 2 << 10, 78 << 10, 0);
        let host_read =
            host_available_and_pool_from(&host, Some(HIPX_ZONEINFO), Some(0), HALO_POOL_PAGES)
                .map(|(available, pool)| (available, pool, Some(0)));
        let memory = DeviceMemory::from_hip_query_with(
            35 * GIB,
            HALO_DEVICE_TOTAL,
            true,
            Some(HALO_CARVEOUT),
            host_read,
        );
        let free = device_free_from(memory).unwrap();
        // Hip side: 35 + 78 = 113 GiB. Host side: 35 - KHO + 78 GiB.
        assert_eq!(free, (35 << 30) + (78 << 30) - HIPX_KHO_BYTES);
    }

    #[test]
    fn gtt_apu_kfd_room_caps_the_pool_credit() {
        // HIPF-2271 S1: a host where the KFD room term binds (default
        // pages_limit of RAM/2), modeled pre-patch: hipMemGetInfo reports
        // KFD room alone. Device total 62 GiB, 40 GiB live GTT, 20 GiB
        // parked, MemAvailable 58 GiB. The raw hip figure (22 GiB) already
        // contains the parked pages; the cap (device total - live GTT =
        // 22 GiB) keeps the credit from counting them twice. Without the
        // cap the guard would report 42 GiB and the load would fail partway
        // through hipMalloc instead of refusing cleanly.
        let host = halo_host(58 << 10, 2 << 10, 20 << 10, 40 << 10);
        let host_read = host_available_and_pool_from(&host, None, Some(40 * GIB), HALO_POOL_PAGES)
            .map(|(available, pool)| (available, pool, Some(40 * GIB)));
        let memory = DeviceMemory::from_hip_query_with(
            22 * GIB,
            62 * GIB,
            true,
            Some(HALO_CARVEOUT),
            host_read,
        );
        assert_eq!(device_free_from(memory), Some(22 * GIB));
    }

    #[test]
    fn gtt_apu_second_load_fits_once_the_first_arm_parks_its_gtt() {
        // HIPF-2209 on halo (gfx1151), post-patch kernel: arm 1's 80+ GB
        // load exits and ~78 GiB of its GTT parks in TTM's pool. Arm 2
        // needs 83848 MiB. Measured at the refusal: hipMemGetInfo 37017 MB
        // free of 124398 MB total (the MemAvailable term excludes the
        // parked pages), MemAvailable ~35 GiB, live GTT 30703616 B. The
        // uncredited min took the hip side and refused.
        let host = halo_host(35 << 10, 2 << 10, 78 << 10, 29);
        let host_read =
            host_available_and_pool_from(&host, None, Some(HALO_CENSUS_AT_ARM2), HALO_POOL_PAGES)
                .map(|(available, pool)| (available, pool, Some(HALO_CENSUS_AT_ARM2)));
        let memory = DeviceMemory::from_hip_query_with(
            35 * GIB,
            HALO_DEVICE_TOTAL,
            true,
            Some(HALO_CARVEOUT),
            host_read,
        );
        let free = device_free_from(memory).unwrap();
        // Hip side: min(35 + 78, 124398 MiB - 29 MiB) = 113 GiB. Host side:
        // 35 + 78 = 113 GiB.
        assert_eq!(free, 113 * GIB);
        // The raw hip figure alone refuses the second arm; the credited
        // guard admits it.
        assert!(memory.device_free < 83_848 << 20);
        assert!(free >= 83_848 << 20);
    }

    #[test]
    fn gtt_apu_live_gtt_is_not_pool() {
        // A resident Flash-Next (79 GiB live GTT) is not free: the pool
        // estimate subtracts the live GTT and the cap subtracts it too.
        // The hip figure here models KFD room alone (pre-patch shape); on a
        // post-patch kernel it would be min(KFD room, MemAvailable) =
        // 25 GiB, and the same bound results.
        let live_mib = 79 << 10;
        let host = halo_host(25 << 10, 2 << 10, 0, live_mib);
        let free = device_free_from(halo(40 * GIB, &host, live_mib << 20)).unwrap();
        assert_eq!(free, 25 * GIB);
    }

    #[test]
    fn gtt_apu_fails_closed_without_a_census_or_known_backing() {
        // HIPF-2271 B1: an unreadable GTT census must not turn live GTT
        // into pool credit, and an unknown backing must get no credit.
        // Both keep the raw hip figure, as before the credit existed.
        let host = halo_host(35 << 10, 2 << 10, 78 << 10, 0);
        // Census unreadable: the host read reports pool 0, and the rule
        // credits nothing.
        let host_read = host_available_and_pool_from(&host, None, None, HALO_POOL_PAGES)
            .map(|(available, pool)| (available, pool, None));
        let no_census = DeviceMemory::from_hip_query_with(
            35 * GIB,
            HALO_DEVICE_TOTAL,
            true,
            Some(HALO_CARVEOUT),
            host_read,
        );
        assert_eq!(device_free_from(no_census), Some(35 * GIB));
        // A forged credit field still credits nothing without a census.
        // The host side here is high (113 GiB), so the assertion checks the
        // hip-side gate itself and not the host clamp (HIPF-2297 N1).
        let forged = DeviceMemory {
            ttm_pool_counted_used: 78 * GIB,
            host_available: Some(113 * GIB),
            ..no_census
        };
        assert_eq!(device_free_from(forged), Some(35 * GIB));
        // Unknown backing (carve-out unreadable): the host clamp applies,
        // the credit does not.
        let host_read = host_available_and_pool_from(&host, None, Some(0), HALO_POOL_PAGES)
            .map(|(available, pool)| (available, pool, Some(0)));
        let unknown =
            DeviceMemory::from_hip_query_with(35 * GIB, HALO_DEVICE_TOTAL, true, None, host_read);
        assert_eq!(device_free_from(unknown), Some(35 * GIB));
    }

    #[test]
    fn gtt_apu_without_host_figures_refuses() {
        // MemAvailable unreadable: no figure rather than the raw hip figure.
        let blind = DeviceMemory {
            host_available: None,
            ..halo(118 * GIB, "", 0)
        };
        assert_eq!(device_free_from(blind), None);
        // An unreadable TTM pool cap counts as empty.
        let host = halo_host(13_824, 20 << 10, 0, 0);
        let no_pool = host_available_and_pool_from(&host, None, Some(0), 0);
        assert_eq!(no_pool, Some((13_824 << 20, 0)));
    }

    #[test]
    fn host_available_and_pool_from_credits_the_pool_only_with_a_census() {
        // HIPF-2271 S3 (mutants H1, H2): with parked pages and a census,
        // the host side includes the pool and the pool figure is positive.
        let host = halo_host(28 << 10, 2 << 10, 79 << 10, 0);
        let (available, pool) =
            host_available_and_pool_from(&host, None, Some(0), HALO_POOL_PAGES).unwrap();
        assert_eq!(pool, 79 * GIB);
        assert_eq!(available, 107 * GIB);
        // Without a census the pool estimate is 0 and the host side is
        // MemAvailable - CMA alone (fail closed, HIPF-2271 B1).
        let (available, pool) =
            host_available_and_pool_from(&host, None, None, HALO_POOL_PAGES).unwrap();
        assert_eq!(pool, 0);
        assert_eq!(available, 28 * GIB);
        // No MemAvailable: no figure.
        assert_eq!(
            host_available_and_pool_from("", None, Some(0), HALO_POOL_PAGES),
            None
        );
    }

    /// A fake drm directory for the census tests, with one `card<N>/device`
    /// directory per card and an optional counter text.
    fn drm_card(root: &std::path::Path, card: u32, counter: Option<&str>) {
        let device = root.join(format!("card{card}/device"));
        std::fs::create_dir_all(&device).unwrap();
        if let Some(text) = counter {
            std::fs::write(device.join("mem_info_gtt_used"), text).unwrap();
        }
    }

    #[test]
    fn gtt_census_skips_counterless_cards_and_fails_closed_on_a_bad_counter() {
        // HIPF-2297 S1: a card without `mem_info_gtt_used` (i915, xe,
        // nouveau, nvidia-drm, evdi) is not an amdgpu device. Skip it
        // instead of failing the whole census.
        let root = std::env::temp_dir().join(format!("uma-census-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        drm_card(&root, 0, Some("1073741824\n")); // 1 GiB, amdgpu
        drm_card(&root, 1, None); // i915-like: no counter
        assert_eq!(amdgpu_gtt_used_bytes_at(&root), Some(1 << 30));
        // Two amdgpu cards sum.
        drm_card(&root, 2, Some("2147483648\n")); // 2 GiB
        assert_eq!(amdgpu_gtt_used_bytes_at(&root), Some(3 << 30));
        // An existing counter that does not parse fails closed (HIPF-2271 B1).
        std::fs::write(root.join("card2/device/mem_info_gtt_used"), "garbage\n").unwrap();
        assert_eq!(amdgpu_gtt_used_bytes_at(&root), None);
        // An existing counter that does not read (a directory here) fails
        // closed too.
        std::fs::remove_file(root.join("card2/device/mem_info_gtt_used")).unwrap();
        std::fs::create_dir(root.join("card2/device/mem_info_gtt_used")).unwrap();
        assert_eq!(amdgpu_gtt_used_bytes_at(&root), None);
        // No amdgpu card: no census, not Some(0).
        let intel_only =
            std::env::temp_dir().join(format!("uma-census-intel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&intel_only);
        std::fs::create_dir_all(&intel_only).unwrap();
        drm_card(&intel_only, 0, None);
        assert_eq!(amdgpu_gtt_used_bytes_at(&intel_only), None);
        // An unreadable directory: no census.
        assert_eq!(amdgpu_gtt_used_bytes_at(&root.join("missing")), None);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&intel_only);
    }

    #[test]
    fn from_hip_query_with_wires_the_host_read_once() {
        // HIPF-2271 S3: the shared construction, tested once (kills the
        // call-site wiring mutants D1, D2, E1, F1).
        let host = halo_host(28 << 10, 2 << 10, 79 << 10, 0);
        let read = host_available_and_pool_from(&host, None, Some(0), HALO_POOL_PAGES)
            .map(|(available, pool)| (available, pool, Some(0)));
        let m = DeviceMemory::from_hip_query_with(
            28 * GIB,
            HALO_DEVICE_TOTAL,
            true,
            Some(HALO_CARVEOUT),
            read,
        );
        assert_eq!(m.host_available, Some(107 * GIB));
        assert_eq!(m.ttm_pool_counted_used, 79 * GIB);
        assert_eq!(m.gtt_used, Some(0));
        // No host read taken (not UMA, or not GTT-backed): no host figures.
        let discrete =
            DeviceMemory::from_hip_query_with(30 * GIB, 32 * GIB, false, Some(32 * GIB), None);
        assert_eq!(
            (
                discrete.host_available,
                discrete.ttm_pool_counted_used,
                discrete.gtt_used
            ),
            (None, 0, None)
        );
        let carveout =
            DeviceMemory::from_hip_query_with(90 * GIB, 96 * GIB, true, Some(96 * GIB), None);
        assert_eq!(
            (
                carveout.host_available,
                carveout.ttm_pool_counted_used,
                carveout.gtt_used
            ),
            (None, 0, None)
        );
        // Unreadable host read: no host side, no credit, no census, and the
        // rule refuses rather than sizing blind.
        let blind = DeviceMemory::from_hip_query_with(
            28 * GIB,
            HALO_DEVICE_TOTAL,
            true,
            Some(HALO_CARVEOUT),
            None,
        );
        assert_eq!(
            (
                blind.host_available,
                blind.ttm_pool_counted_used,
                blind.gtt_used
            ),
            (None, 0, None)
        );
        assert_eq!(device_free_from(blind), None);
    }

    #[test]
    fn from_sysfs_query_never_credits_the_pool() {
        // HIPF-2271 S3 (mutant F2): the sysfs rebuild already excludes the
        // parked pages, so its construction carries no credit and no census.
        let m = DeviceMemory::from_sysfs_query(
            22 * GIB,
            62 * GIB,
            true,
            Some(HALO_CARVEOUT),
            Some(78 * GIB),
        );
        assert_eq!(m.ttm_pool_counted_used, 0);
        assert_eq!(m.gtt_used, None);
        // The rule then takes min(rebuilt figure, host side): no double count.
        assert_eq!(device_free_from(m), Some(22 * GIB));
        let tight =
            DeviceMemory::from_sysfs_query(95 * GIB, 96 * GIB, true, Some(4 * GIB), Some(21 * GIB));
        assert_eq!(device_free_from(tight), Some(21 * GIB));
    }

    #[test]
    fn gtt_apu_never_admits_more_than_the_real_room() {
        // HIPF-2271 N2: the pin that replaces the deleted "never exceeds
        // hipMemGetInfo" assertion. In every scenario the guard admits at
        // most the real room, computed independently as min(device total -
        // live GTT, MemAvailable - CMA + parked pool). The fixtures make the
        // pool estimate exact, so the pin holds with equality allowed; in
        // production an estimate error passes through (documented in
        // docs/CONFIG.md). The KFD-room row kills a mutant that caps at the
        // device total instead of the device total minus the live GTT.
        let rows: [(u64, String, u64, u64); 4] = [
            // (device_free, meminfo, live GTT census, device total)
            (
                28 * GIB,
                halo_host(28 << 10, 2 << 10, 79 << 10, 0),
                0,
                HALO_DEVICE_TOTAL,
            ),
            (
                35 * GIB,
                halo_host(35 << 10, 2 << 10, 78 << 10, 29),
                HALO_CENSUS_AT_ARM2,
                HALO_DEVICE_TOTAL,
            ),
            (
                40 * GIB,
                halo_host(25 << 10, 2 << 10, 0, 79 << 10),
                79 * GIB,
                HALO_DEVICE_TOTAL,
            ),
            // The KFD-room row: device total 62 GiB, 40 GiB live, 20 GiB parked.
            (
                22 * GIB,
                halo_host(58 << 10, 2 << 10, 20 << 10, 40 << 10),
                40 * GIB,
                62 * GIB,
            ),
        ];
        for (device_free, meminfo, census, device_total) in rows {
            let host_read =
                host_available_and_pool_from(&meminfo, None, Some(census), HALO_POOL_PAGES)
                    .map(|(available, pool)| (available, pool, Some(census)));
            let memory = DeviceMemory::from_hip_query_with(
                device_free,
                device_total,
                true,
                Some(HALO_CARVEOUT),
                host_read,
            );
            let free = device_free_from(memory).unwrap();
            let (host_available, _) =
                host_available_and_pool_from(&meminfo, None, Some(census), HALO_POOL_PAGES)
                    .unwrap();
            let real_room = device_total.saturating_sub(census).min(host_available);
            assert!(
                free <= real_room,
                "free {free} exceeds the real room {real_room} (device_free {device_free}, census {census}, total {device_total})"
            );
        }
    }

    mod emu_cap {
        use super::*;
        use hipfire_config::emu_budget::{BudgetLimits, BudgetSnapshot, BudgetUsage};

        fn discrete(cap: u64, committed: u64, pending: u64) -> BudgetSnapshot {
            BudgetSnapshot {
                limits: BudgetLimits {
                    device_bytes: cap,
                    gtt_bytes: None,
                    shared_host_bytes: None,
                    uma: false,
                },
                committed: BudgetUsage {
                    device_bytes: committed,
                    ..Default::default()
                },
                pending: BudgetUsage {
                    device_bytes: pending,
                    ..Default::default()
                },
            }
        }

        fn uma(g: u64, s: u64, committed: BudgetUsage, pending: BudgetUsage) -> BudgetSnapshot {
            BudgetSnapshot {
                limits: BudgetLimits {
                    device_bytes: g,
                    gtt_bytes: Some(g),
                    shared_host_bytes: Some(s),
                    uma: true,
                },
                committed,
                pending,
            }
        }

        #[test]
        fn discrete_total_is_the_profile_capacity() {
            let snap = discrete(16 * GIB, 0, 0);
            assert_eq!(emu_capped_mem_info(32 * GIB, &snap), (16 * GIB, 16 * GIB));
        }

        #[test]
        fn discrete_free_subtracts_committed_and_pending() {
            let snap = discrete(16 * GIB, 5 * GIB, 2 * GIB);
            assert_eq!(emu_capped_mem_info(30 * GIB, &snap), (9 * GIB, 16 * GIB));
        }

        #[test]
        fn discrete_free_is_clamped_by_real_free() {
            // Another process holds the card: real free is below the virtual room.
            let snap = discrete(16 * GIB, GIB, 0);
            assert_eq!(emu_capped_mem_info(3 * GIB, &snap), (3 * GIB, 16 * GIB));
        }

        #[test]
        fn discrete_over_charge_saturates_to_zero() {
            let snap = discrete(16 * GIB, 15 * GIB, 3 * GIB);
            assert_eq!(emu_capped_mem_info(30 * GIB, &snap), (0, 16 * GIB));
        }

        #[test]
        fn uma_total_is_g_and_free_is_min_of_gtt_and_shared_room() {
            let (g, s) = (16 * GIB, 27 * GIB);
            let empty = uma(g, s, BudgetUsage::default(), BudgetUsage::default());
            // Plenty of real memory: the GTT limit G binds.
            assert_eq!(emu_capped_mem_info(100 * GIB, &empty), (g, g));
            // 10 GiB of GTT-pinned host + 4 GiB device: gtt used 14, shared 14.
            let used = BudgetUsage {
                device_bytes: 4 * GIB,
                host_bytes: 10 * GIB,
                gtt_bytes: 14 * GIB,
                shared_host_bytes: 14 * GIB,
            };
            let snap = uma(g, s, used, BudgetUsage::default());
            assert_eq!(emu_capped_mem_info(100 * GIB, &snap), (2 * GIB, g));
        }

        #[test]
        fn uma_shared_host_room_can_bind_before_gtt() {
            // Userptr host-application bytes consume only shared-host room.
            let (g, s) = (16 * GIB, 27 * GIB);
            let used = BudgetUsage {
                device_bytes: 0,
                host_bytes: 25 * GIB,
                gtt_bytes: 0,
                shared_host_bytes: 25 * GIB,
            };
            let snap = uma(g, s, used, BudgetUsage::default());
            assert_eq!(emu_capped_mem_info(100 * GIB, &snap), (2 * GIB, g));
        }

        #[test]
        fn uma_pending_reservations_participate_and_real_free_clamps() {
            let (g, s) = (16 * GIB, 27 * GIB);
            let pending = BudgetUsage {
                device_bytes: 6 * GIB,
                host_bytes: 0,
                gtt_bytes: 6 * GIB,
                shared_host_bytes: 6 * GIB,
            };
            let snap = uma(g, s, BudgetUsage::default(), pending);
            assert_eq!(emu_capped_mem_info(100 * GIB, &snap), (10 * GIB, g));
            // The existing UMA-safe real free (MemAvailable-clamped) still wins.
            assert_eq!(emu_capped_mem_info(3 * GIB, &snap), (3 * GIB, g));
        }
    }
}
