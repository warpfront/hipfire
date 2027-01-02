//! Loud warning when the GPU's VRAM is full and allocations spill into
//! system RAM (GTT; "shared GPU memory" on Windows).
//!
//! A spilled model keeps running, 2-3x slower, with no error anywhere. The
//! monitor samples the amdgpu sysfs counters of the card the daemon drives
//! (resolved by `bench_power::resolve_device`, the same resolution the bench
//! `power_device` report uses) once the model load finishes, then again after
//! every completed request, and warns when GTT grew while VRAM is full.
//!
//! hipfire also puts memory in GTT on purpose: session-cache snapshots,
//! host-mapped experts and embeddings, staging buffers. None of that is a
//! spill, so `SpillMonitor::intended_gtt` is subtracted first. The kernel reports it
//! exactly: `amd-requested-gtt` in a process's DRM fdinfo counts buffers whose
//! owner asked for GTT, while an evicted VRAM buffer stays under
//! `amd-requested-vram`. HIP never turns a failed VRAM allocation into a GTT
//! one (it returns out-of-memory), so nothing that overflowed is subtracted.
//!
//! Linux (amdgpu sysfs) only. Anywhere the counters are unreadable (no
//! amdgpu, no permission, non-Linux) the monitor is simply absent.
//! A Windows signal would need the DXGI budget query matched to
//! the daemon's adapter, which the CLI cannot do without a device resolver
//! of its own, so Windows is a no-op.

use crate::bench_power::PowerDevice;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const MIB: u64 = 1024 * 1024;
/// GTT growth over the post-load baseline that counts as a spill, and the
/// further growth required before the warning repeats.
pub(crate) const GTT_GROWTH_BYTES: u64 = 256 * MIB;
/// VRAM counts as full within this much of its total.
pub(crate) const VRAM_HEADROOM_BYTES: u64 = 512 * MIB;

/// One reading of the card's memory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpillSample {
    pub gtt_used: u64,
    /// The part of `gtt_used` hipfire placed there on purpose.
    pub gtt_intended: u64,
    pub vram_used: u64,
    pub vram_total: u64,
}

/// A warning to print; `growth_bytes` is what the next re-warn is measured
/// from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpillWarning {
    pub growth_bytes: u64,
    pub message: String,
}

/// Growth over `baseline` of the GTT that hipfire did not ask for.
fn gtt_growth(baseline: &SpillSample, sample: &SpillSample) -> u64 {
    let unasked = |s: &SpillSample| s.gtt_used.saturating_sub(s.gtt_intended);
    unasked(sample).saturating_sub(unasked(baseline))
}

fn vram_full(sample: &SpillSample) -> bool {
    sample.vram_total > 0
        && sample.vram_used >= sample.vram_total.saturating_sub(VRAM_HEADROOM_BYTES)
}

/// GTT hipfire did not ask for grew by at least the threshold over `baseline`
/// while VRAM is full.
pub(crate) fn is_spilled(baseline: &SpillSample, sample: &SpillSample) -> bool {
    gtt_growth(baseline, sample) >= GTT_GROWTH_BYTES && vram_full(sample)
}

/// The warning, if `sample` is a spill that has not been reported yet.
/// `last_warned` is the growth (see [`gtt_growth`]) at the previous warning,
/// `0` when none was printed: the warning repeats only once the growth is
/// another [`GTT_GROWTH_BYTES`] past it.
pub(crate) fn decide(
    baseline: &SpillSample,
    sample: &SpillSample,
    last_warned: u64,
) -> Option<SpillWarning> {
    if !is_spilled(baseline, sample) {
        return None;
    }
    let growth = gtt_growth(baseline, sample);
    if last_warned > 0 && growth < last_warned.saturating_add(GTT_GROWTH_BYTES) {
        return None;
    }
    Some(SpillWarning {
        growth_bytes: growth,
        message: format!(
            "WARNING: GPU memory is spilling to system RAM: GTT +{} MiB since load, not counting memory hipfire keeps there on purpose, while VRAM is full ({}/{} MiB). Decode/prefill can be 2-3x slower. Close other programs that use this GPU, lower memory.max_seq, use a smaller KV mode (kv_cache), a smaller tier, or turn speculation off. This warning repeats only after another {} MiB.",
            growth / MIB,
            sample.vram_used / MIB,
            sample.vram_total / MIB,
            GTT_GROWTH_BYTES / MIB,
        ),
    })
}

#[cfg(target_os = "linux")]
fn read_bytes(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Read the counters under `dir` (the card's sysfs device directory);
/// `gtt_intended` is left 0.
#[cfg(target_os = "linux")]
fn read_sample(dir: &Path) -> Option<SpillSample> {
    Some(SpillSample {
        gtt_used: read_bytes(&dir.join("mem_info_gtt_used"))?,
        gtt_intended: 0,
        vram_used: read_bytes(&dir.join("mem_info_vram_used"))?,
        vram_total: read_bytes(&dir.join("mem_info_vram_total"))?,
    })
}

#[cfg(not(target_os = "linux"))]
fn read_sample(_dir: &Path) -> Option<SpillSample> {
    None
}

/// The GTT process `pid` asked for, in bytes, if the kernel charges it to the
/// card at PCI address `pci`; else 0.
///
/// ROCm allocates all host memory of a process on the first GPU (KFD node
/// order, `kfd_order`) the process opened, whichever GPU runs the model, and
/// maps the same buffers into every GPU it uses. So only that first card's
/// `mem_info_gtt_used` carries them, and the largest per-GPU figure is the
/// amount, not the sum.
fn requested_gtt(proc_root: &Path, pid: u32, kfd_order: &[String], pci: &str) -> u64 {
    let Ok(fds) = std::fs::read_dir(proc_root.join(pid.to_string()).join("fdinfo")) else {
        return 0;
    };
    let mut opened = Vec::new();
    let mut requested_kib = 0;
    for fd in fds.flatten() {
        let Ok(text) = std::fs::read_to_string(fd.path()) else {
            continue;
        };
        let field = |name: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
                .map(str::trim)
        };
        let Some(pdev) = field("drm-pdev") else {
            continue;
        };
        opened.push(pdev.to_owned());
        let kib = field("amd-requested-gtt")
            .and_then(|value| value.strip_suffix("KiB")?.trim().parse::<u64>().ok())
            .unwrap_or(0);
        requested_kib = requested_kib.max(kib);
    }
    let charged = kfd_order.iter().find(|gpu| opened.contains(gpu));
    if charged.is_some_and(|gpu| gpu == pci) {
        requested_kib * 1024
    } else {
        0
    }
}

/// Spill detector for one resident model on one card.
#[derive(Debug)]
pub(crate) struct SpillMonitor {
    dir: PathBuf,
    pci: String,
    /// `/proc` outside tests.
    proc_root: PathBuf,
    daemon_pid: u32,
    /// PCI addresses of the host's GPUs in KFD node order.
    kfd_order: Vec<String>,
    baseline: SpillSample,
    last_warned: u64,
}

impl SpillMonitor {
    /// Attach to `device` and take the baseline. `None` when the counters
    /// are not readable, or on a unified-memory APU: there the "VRAM" carve-out
    /// and GTT are the same system DRAM (a 512 MiB carve-out is only a
    /// placeholder), so GTT growth is not a spill to slower memory (#1204).
    pub(crate) fn attach(device: &PowerDevice, daemon_pid: u32) -> Option<Self> {
        if hipfire_config::is_unified_memory_arch(&device.arch) {
            return None;
        }
        let topology = hipfire_config::devices::DeviceRoot::at(Path::new("/")).kfd_topology();
        let mut gpus = hipfire_config::devices::enumerate_gpus(&topology).unwrap_or_default();
        gpus.sort_by_key(|gpu| gpu.rocr_index);
        let mut monitor = Self {
            dir: device.dir.clone(),
            pci: device.pci.clone(),
            proc_root: PathBuf::from("/proc"),
            daemon_pid,
            kfd_order: gpus.iter().map(|gpu| gpu.bdf.to_string()).collect(),
            baseline: read_sample(&device.dir)?,
            last_warned: 0,
        };
        monitor.baseline.gtt_intended = monitor.intended_gtt();
        Some(monitor)
    }

    /// GTT on this card that hipfire placed there on purpose: this monitor's
    /// daemon, plus every other readable hipfire daemon (one serving another
    /// GPU can still charge its host memory to this card). 0 on kernels whose
    /// amdgpu fdinfo has no `amd-requested-gtt`.
    fn intended_gtt(&self) -> u64 {
        let comm = |pid: u32| {
            std::fs::read(self.proc_root.join(pid.to_string()).join("comm")).unwrap_or_default()
        };
        let name = comm(self.daemon_pid);
        let Ok(processes) = std::fs::read_dir(&self.proc_root) else {
            return 0;
        };
        processes
            .flatten()
            .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
            .filter(|&pid| comm(pid) == name)
            .map(|pid| requested_gtt(&self.proc_root, pid, &self.kfd_order, &self.pci))
            .sum()
    }

    /// Sample the card. The process scan runs only when the sysfs counters
    /// alone would read as a spill.
    fn sample(&self) -> Option<SpillSample> {
        let mut sample = read_sample(&self.dir)?;
        if is_spilled(&self.baseline, &sample) {
            sample.gtt_intended = self.intended_gtt();
        }
        Some(sample)
    }

    /// Sample now; the warning text when a (new) spill is detected.
    pub(crate) fn check(&mut self) -> Option<String> {
        let sample = self.sample()?;
        let warning = decide(&self.baseline, &sample, self.last_warned)?;
        self.last_warned = warning.growth_bytes;
        Some(warning.message)
    }

    /// The bench report's per-run `spill` object, from a fresh sample.
    pub(crate) fn report_json(&self) -> Value {
        match self.sample() {
            Some(sample) => json!({
                "baseline_gtt": self.baseline.gtt_used,
                "gtt": sample.gtt_used,
                "vram_used": sample.vram_used,
                "vram_total": sample.vram_total,
                "spilled": is_spilled(&self.baseline, &sample),
            }),
            None => Value::Null,
        }
    }
}

/// Resolve the card behind the daemon's logical device 0 and attach, with the
/// bench's resolution (`hardware.devices`, else `ROCR_VISIBLE_DEVICES`, else
/// the first ROCr agent of the daemon's arch from `diag`). Call right after
/// the daemon's `loaded` ack.
pub(crate) fn attach_for_engine(
    engine: &hipfire_client::Engine,
    devices_spec: Option<&str>,
) -> Option<SpillMonitor> {
    let rocr = std::env::var("ROCR_VISIBLE_DEVICES").ok();
    let filtered = devices_spec.is_some() || rocr.as_deref().is_some_and(|v| !v.trim().is_empty());
    let arch = if filtered {
        None
    } else {
        engine
            .request(&json!({ "type": "diag" }))
            .ok()
            .and_then(|diag| diag.get("arch").and_then(Value::as_str).map(str::to_owned))
    };
    let device = crate::bench_power::resolve_device(
        Path::new("/"),
        devices_spec,
        rocr.as_deref(),
        arch.as_deref(),
    )
    .ok()?;
    SpillMonitor::attach(&device, engine.child_id())
}

/// Print the warning to stderr (once per [`SpillMonitor::check`] hit).
pub(crate) fn emit(message: &str) {
    eprintln!("{message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(gtt_mib: u64, vram_mib: u64, total_mib: u64) -> SpillSample {
        SpillSample {
            gtt_used: gtt_mib * MIB,
            gtt_intended: 0,
            vram_used: vram_mib * MIB,
            vram_total: total_mib * MIB,
        }
    }

    #[test]
    fn no_growth_no_warning() {
        let base = s(300, 16_000, 16_368);
        assert_eq!(decide(&base, &base, 0), None);
        // Below the threshold, even with VRAM full.
        assert_eq!(decide(&base, &s(300 + 255, 16_300, 16_368), 0), None);
    }

    #[test]
    fn growth_without_full_vram_does_not_warn() {
        let base = s(300, 8_000, 16_368);
        assert_eq!(decide(&base, &s(300 + 4096, 12_000, 16_368), 0), None);
        // 513 MiB of headroom is not full.
        assert_eq!(decide(&base, &s(300 + 4096, 16_368 - 513, 16_368), 0), None);
        // Unknown total never counts as full.
        assert_eq!(decide(&base, &s(300 + 4096, 0, 0), 0), None);
    }

    #[test]
    fn growth_with_full_vram_warns() {
        let base = s(300, 15_000, 16_368);
        let warning = decide(&base, &s(300 + 1024, 16_368 - 512, 16_368), 0).unwrap();
        assert_eq!(warning.growth_bytes, 1024 * MIB);
        for part in [
            "GTT +1024 MiB since load",
            "VRAM is full (15856/16368 MiB)",
            "repeats only after another 256 MiB",
        ] {
            assert!(warning.message.contains(part), "{}", warning.message);
        }
        // Exactly the threshold counts.
        assert!(decide(&base, &s(300 + 256, 16_368, 16_368), 0).is_some());
    }

    #[test]
    fn rewarns_only_after_another_256_mib() {
        let base = s(300, 15_000, 16_368);
        let first = decide(&base, &s(300 + 512, 16_368, 16_368), 0).unwrap();
        let last = first.growth_bytes;
        assert_eq!(decide(&base, &s(300 + 512, 16_368, 16_368), last), None);
        assert_eq!(
            decide(&base, &s(300 + 512 + 255, 16_368, 16_368), last),
            None
        );
        let again = decide(&base, &s(300 + 512 + 256, 16_368, 16_368), last).unwrap();
        assert_eq!(again.growth_bytes, 768 * MIB);
        assert!(again.message.contains("GTT +768 MiB"));
    }

    #[test]
    fn gtt_shrinking_below_baseline_is_not_growth() {
        let base = s(2000, 16_368, 16_368);
        assert_eq!(decide(&base, &s(100, 16_368, 16_368), 0), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn monitor_reads_sysfs_and_reports_json() {
        let dir = std::env::temp_dir().join(format!("hipfire-spill-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |gtt: u64, used: u64| {
            std::fs::write(dir.join("mem_info_gtt_used"), format!("{}\n", gtt * MIB)).unwrap();
            std::fs::write(dir.join("mem_info_vram_used"), format!("{}\n", used * MIB)).unwrap();
            std::fs::write(
                dir.join("mem_info_vram_total"),
                format!("{}\n", 16_368 * MIB),
            )
            .unwrap();
        };
        put(100, 15_000);
        let mut monitor = SpillMonitor {
            dir: dir.clone(),
            pci: String::new(),
            proc_root: dir.join("proc"),
            daemon_pid: 1,
            kfd_order: Vec::new(),
            baseline: read_sample(&dir).unwrap(),
            last_warned: 0,
        };
        assert_eq!(monitor.check(), None);
        put(100 + 600, 16_300);
        let message = monitor.check().unwrap();
        assert!(message.starts_with("WARNING: GPU memory is spilling to system RAM: GTT +600 MiB"));
        assert_eq!(monitor.check(), None);
        let report = monitor.report_json();
        assert_eq!(report["spilled"], true);
        assert_eq!(report["baseline_gtt"], 100 * MIB);
        assert_eq!(report["gtt"], 700 * MIB);
        std::fs::remove_file(dir.join("mem_info_gtt_used")).unwrap();
        assert_eq!(monitor.check(), None);
        assert_eq!(monitor.report_json(), Value::Null);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Session snapshots in host memory are not a spill, whether this daemon or
    /// one serving another GPU holds them; VRAM that overflows while they exist
    /// still is. Counters are as measured on a 4x R9700 host: ROCm charges a
    /// process's host memory to the first GPU it opened.
    #[cfg(target_os = "linux")]
    #[test]
    fn host_snapshots_are_not_a_spill_but_overflow_beside_them_is() {
        const FIRST: &str = "0000:03:00.0";
        const SECOND: &str = "0000:c3:00.0";
        let root = std::env::temp_dir().join(format!("hipfire-spill-host-{}", std::process::id()));
        let gtt = |mib: u64| {
            std::fs::write(root.join("mem_info_gtt_used"), format!("{}\n", mib * MIB)).unwrap();
        };
        // One process: GTT mapped on the GPU it runs on, little on the other.
        let process = |pid: u32, comm: &str, runs_on: &str, mib: u64| {
            let fdinfo = root.join(format!("proc/{pid}/fdinfo"));
            std::fs::create_dir_all(&fdinfo).unwrap();
            std::fs::write(root.join(format!("proc/{pid}/comm")), format!("{comm}\n")).unwrap();
            std::fs::write(fdinfo.join("0"), "pos:\t0\nflags:\t02\n").unwrap();
            for (fd, pdev) in [("5", FIRST), ("6", SECOND)] {
                let kib = if pdev == runs_on { mib * 1024 } else { 2 };
                let text = format!(
                    "drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-memory-gtt: \t{kib} KiB\namd-evicted-vram:\t0 KiB\namd-requested-gtt:\t{kib} KiB\n"
                );
                std::fs::write(fdinfo.join(fd), text).unwrap();
            }
        };
        process(10, "daemon", FIRST, 20);
        process(11, "daemon", SECOND, 10);
        gtt(40);
        for (name, mib) in [("vram_used", 32_300), ("vram_total", 32_624)] {
            let text = format!("{}\n", mib * MIB);
            std::fs::write(root.join(format!("mem_info_{name}")), text).unwrap();
        }
        let monitor = |pci: &str, daemon_pid| {
            let mut monitor = SpillMonitor {
                dir: root.clone(),
                pci: pci.to_owned(),
                proc_root: root.join("proc"),
                daemon_pid,
                kfd_order: vec![FIRST.to_owned(), SECOND.to_owned()],
                baseline: read_sample(&root).unwrap(),
                last_warned: 0,
            };
            monitor.baseline.gtt_intended = monitor.intended_gtt();
            monitor
        };
        let mut first = monitor(FIRST, 10);
        let mut second = monitor(SECOND, 11);

        // 10 GiB of this daemon's snapshots, then 3 GiB of the other one's.
        process(10, "daemon", FIRST, 20 + 10_240);
        gtt(40 + 10_240);
        assert_eq!(first.check(), None);
        process(11, "daemon", SECOND, 10 + 3072);
        gtt(40 + 10_240 + 3072);
        assert_eq!(first.check(), None);
        assert_eq!(first.report_json()["spilled"], false);

        // 1 GiB of overflow beside them warns once, and still counts after the
        // snapshots are gone. Another program's own GTT is not hipfire's.
        gtt(40 + 10_240 + 3072 + 1024);
        process(12, "compositor", FIRST, 1024);
        let message = first.check().unwrap();
        assert!(message.contains("GTT +1024 MiB since load"), "{message}");
        assert_eq!(first.check(), None);
        process(10, "daemon", FIRST, 20);
        gtt(40 + 3072 + 1024);
        assert_eq!(first.report_json()["spilled"], true);
        assert_eq!(first.check(), None);
        gtt(40 + 3072 + 1024 + 256);
        assert!(first.check().is_some());

        // On the second GPU's counters no daemon's host memory is charged, so
        // the 3 GiB held by its daemon must not hide an overflow.
        gtt(40 + 1024);
        let message = second.check().unwrap();
        assert!(message.contains("GTT +1024 MiB since load"), "{message}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// #1204: a Strix Halo with a 512 MiB UMA carve-out keeps the whole model in
    /// GTT, so GTT grows past the threshold while the tiny carve-out reads full.
    /// That is not a spill on a unified-memory APU; the same counters on a
    /// discrete card still arm the monitor.
    #[cfg(target_os = "linux")]
    #[test]
    fn unified_memory_apus_never_attach() {
        let dir = std::env::temp_dir().join(format!("hipfire-spill-apu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, mib) in [
            ("mem_info_gtt_used", 17_203),
            ("mem_info_vram_used", 467),
            ("mem_info_vram_total", 512),
        ] {
            std::fs::write(dir.join(name), format!("{}\n", mib * MIB)).unwrap();
        }
        let device = |arch: &str| PowerDevice {
            card: None,
            pci: "0000:c0:00.0".to_owned(),
            arch: arch.to_owned(),
            selected_by: "test".to_owned(),
            dir: dir.clone(),
        };
        let pid = std::process::id();
        assert!(SpillMonitor::attach(&device("gfx1151"), pid).is_none());
        assert!(SpillMonitor::attach(&device("gfx1201"), pid).is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
