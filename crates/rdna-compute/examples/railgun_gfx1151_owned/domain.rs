// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Example-private memory-domain telemetry (I2 verdict change 9).
//!
//! On a Halo the card exposes a small UMA carveout ("VRAM") and a large GTT
//! domain that is host RAM. The fixture is ~250 KB and lands in whichever
//! domain the driver picks; the receipt must say which. Everything here is a
//! passive sysfs / procfs read: carveout size, GTT limits, device-wide used
//! counters, this process's amdgpu DRM fdinfo, and this process's KFD VRAM
//! counters. Attribution of one allocation = before/after deltas of the
//! process-local counters (device-wide counters are confounded by co-tenants
//! and are recorded only as secondary evidence).

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

fn read_u64(path: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Static limits of the device at `bdf` (a PCI address such as `0000:03:00.0`).
pub fn limits(bdf: &str) -> Value {
    let base = format!("/sys/bus/pci/devices/{bdf}");
    let mut m = Map::new();
    for key in [
        "mem_info_vram_total",
        "mem_info_vis_vram_total",
        "mem_info_gtt_total",
    ] {
        m.insert(
            key.into(),
            read_u64(&format!("{base}/{key}")).map_or(Value::Null, Value::from),
        );
    }
    for (key, path) in [
        ("ttm_pages_limit", "/sys/module/ttm/parameters/pages_limit"),
        (
            "ttm_page_pool_size",
            "/sys/module/ttm/parameters/page_pool_size",
        ),
    ] {
        m.insert(key.into(), read_u64(path).map_or(Value::Null, Value::from));
    }
    m.insert(
        "ttm_pages_limit_bytes".into(),
        read_u64("/sys/module/ttm/parameters/pages_limit")
            .map_or(Value::Null, |p| Value::from(p * 4096)),
    );
    m.insert(
        "amdgpu_gttsize_param".into(),
        fs::read_to_string("/sys/module/amdgpu/parameters/gttsize")
            .map_or(Value::String("unreadable".into()), |s| {
                Value::String(s.trim().into())
            }),
    );
    let mut params = Map::new();
    for name in [
        "gartsize",
        "mtype_local",
        "no_system_mem_limit",
        "noretry",
        "cwsr_enable",
        "mcbp",
        "compute_multipipe",
        "queue_preemption_timeout_ms",
    ] {
        params.insert(
            name.into(),
            fs::read_to_string(format!("/sys/module/amdgpu/parameters/{name}"))
                .map_or(Value::String("unreadable".into()), |s| {
                    Value::String(s.trim().into())
                }),
        );
    }
    m.insert("amdgpu_params".into(), Value::Object(params));
    Value::Object(m)
}

/// One passive observation of every counter.
#[derive(Clone, Debug)]
pub struct Snap {
    pub dev_vram_used: Option<u64>,
    pub dev_gtt_used: Option<u64>,
    /// Process DRM fdinfo sums in KiB, key -> KiB (deduplicated by client id).
    pub fd: BTreeMap<String, u64>,
    pub fd_clients: usize,
    /// This process's KFD `vram_<gpu_id>` counters in bytes, file -> bytes.
    pub kfd_vram: BTreeMap<String, u64>,
}

impl Snap {
    pub fn json(&self) -> Value {
        json!({"dev_vram_used":self.dev_vram_used,"dev_gtt_used":self.dev_gtt_used,
            "process_fdinfo_kib":self.fd,"process_fdinfo_clients":self.fd_clients,
            "process_kfd_vram_bytes":self.kfd_vram})
    }
    fn fd_get(&self, keys: &[&str]) -> Option<u64> {
        keys.iter().find_map(|k| self.fd.get(*k).copied())
    }
    fn fd_vram(&self) -> Option<u64> {
        self.fd_get(&["drm-memory-vram", "drm-resident-vram", "drm-total-vram"])
    }
    fn fd_gtt(&self) -> Option<u64> {
        self.fd_get(&["drm-memory-gtt", "drm-resident-gtt", "drm-total-gtt"])
    }
    fn kfd_total(&self) -> u64 {
        self.kfd_vram.values().sum()
    }
}

fn process_fdinfo() -> (BTreeMap<String, u64>, usize) {
    let mut seen = BTreeSet::new();
    let mut sums: BTreeMap<String, u64> = BTreeMap::new();
    let Ok(dir) = fs::read_dir("/proc/self/fdinfo") else {
        return (sums, 0);
    };
    for entry in dir.flatten() {
        let Ok(text) = fs::read_to_string(entry.path()) else {
            continue;
        };
        if !text.lines().any(|l| l.trim() == "drm-driver:\tamdgpu") {
            continue;
        }
        let client = text
            .lines()
            .find_map(|l| l.strip_prefix("drm-client-id:"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_else(|| entry.file_name().to_string_lossy().into_owned());
        let pdev = text
            .lines()
            .find_map(|l| l.strip_prefix("drm-pdev:"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        if !seen.insert((pdev, client)) {
            continue;
        }
        for line in text.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            if !(key.starts_with("drm-memory-")
                || key.starts_with("drm-resident-")
                || key.starts_with("drm-total-")
                || key.starts_with("amd-"))
            {
                continue;
            }
            let mut parts = value.split_whitespace();
            let Some(n) = parts.next().and_then(|n| n.parse::<u64>().ok()) else {
                continue;
            };
            let kib = match parts.next() {
                Some("KiB") | None => n,
                Some("MiB") => n * 1024,
                Some("GiB") => n * 1024 * 1024,
                Some(_) => continue,
            };
            *sums.entry(key.to_owned()).or_default() += kib;
        }
    }
    (sums, seen.len())
}

fn kfd_process_vram() -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let dir = PathBuf::from(format!("/sys/class/kfd/kfd/proc/{}", std::process::id()));
    let Ok(entries) = fs::read_dir(&dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("vram_") {
            if let Some(v) = read_u64(&entry.path().to_string_lossy()) {
                out.insert(name, v);
            }
        }
    }
    out
}

pub fn snap(bdf: &str) -> Snap {
    let base = format!("/sys/bus/pci/devices/{bdf}");
    let (fd, fd_clients) = process_fdinfo();
    Snap {
        dev_vram_used: read_u64(&format!("{base}/mem_info_vram_used")),
        dev_gtt_used: read_u64(&format!("{base}/mem_info_gtt_used")),
        fd,
        fd_clients,
        kfd_vram: kfd_process_vram(),
    }
}

fn delta(a: Option<u64>, b: Option<u64>) -> Option<i64> {
    Some(b? as i64 - a? as i64)
}

/// Domain of one allocation of `size` bytes from process-local deltas first
/// (fdinfo, then KFD VRAM), device-wide counters last. Returns the label and
/// the evidence it rests on.
pub fn classify(before: &Snap, after: &Snap, size: u64) -> (&'static str, Value) {
    let half = (size / 2).max(1) as i64;
    let d_fd_vram = delta(before.fd_vram(), after.fd_vram()).map(|k| k * 1024);
    let d_fd_gtt = delta(before.fd_gtt(), after.fd_gtt()).map(|k| k * 1024);
    let d_kfd = Some(after.kfd_total() as i64 - before.kfd_total() as i64)
        .filter(|_| !after.kfd_vram.is_empty());
    let d_dev_vram = delta(before.dev_vram_used, after.dev_vram_used);
    let d_dev_gtt = delta(before.dev_gtt_used, after.dev_gtt_used);
    let evidence = json!({"size":size,"d_fdinfo_vram_bytes":d_fd_vram,"d_fdinfo_gtt_bytes":d_fd_gtt,
        "d_kfd_vram_bytes":d_kfd,"d_device_vram_used":d_dev_vram,"d_device_gtt_used":d_dev_gtt});
    let verdict = if d_fd_vram.is_some() || d_fd_gtt.is_some() {
        let (v, g) = (d_fd_vram.unwrap_or(0), d_fd_gtt.unwrap_or(0));
        if v >= half && g < half {
            "carveout"
        } else if g >= half && v < half {
            "gtt"
        } else {
            "indeterminate"
        }
    } else if let Some(k) = d_kfd {
        if k >= half {
            "carveout"
        } else {
            "indeterminate"
        }
    } else if let (Some(v), Some(g)) = (d_dev_vram, d_dev_gtt) {
        if v >= half && g < half {
            "carveout (device-wide counters only, co-tenant confounded)"
        } else if g >= half && v < half {
            "gtt (device-wide counters only, co-tenant confounded)"
        } else {
            "indeterminate"
        }
    } else {
        "indeterminate"
    };
    (verdict, evidence)
}

/// Carveout bytes currently free according to the device-wide counters.
pub fn carveout_free(bdf: &str) -> Option<u64> {
    let base = format!("/sys/bus/pci/devices/{bdf}");
    Some(
        read_u64(&format!("{base}/mem_info_vram_total"))?
            .saturating_sub(read_u64(&format!("{base}/mem_info_vram_used"))?),
    )
}

/// Post-process a table built with [`classify`]. HIP serves small hipMalloc
/// requests from BOs that are created in coarser units (observed: one 2 MiB
/// BO opened by the first allocation), so later allocations of the fixture
/// show a zero delta of their own. When the WHOLE fixture created no BO in
/// one domain and created BOs in the other, an allocation with zero deltas is
/// attributed to that domain and labelled as sub-allocated. The whole-fixture
/// totals are returned as the receipt's primary domain evidence.
pub fn finalize(table: &mut [Value], start: &Snap, end: &Snap) -> Value {
    let kib = |a: Option<u64>, b: Option<u64>| delta(a, b).map(|k| k * 1024);
    let fd_vram = kib(start.fd_vram(), end.fd_vram());
    let fd_gtt = kib(start.fd_gtt(), end.fd_gtt());
    let kfd = end.kfd_total() as i64 - start.kfd_total() as i64;
    let dev_vram = delta(start.dev_vram_used, end.dev_vram_used);
    let dev_gtt = delta(start.dev_gtt_used, end.dev_gtt_used);
    let (v, g) = (fd_vram.unwrap_or(0), fd_gtt.unwrap_or(0));
    let whole = if v == 0 && g > 0 {
        Some("gtt")
    } else if g == 0 && v > 0 {
        Some("carveout")
    } else {
        None
    };
    for row in table.iter_mut() {
        let zero = {
            let e = &row["evidence"];
            [
                "d_fdinfo_vram_bytes",
                "d_fdinfo_gtt_bytes",
                "d_kfd_vram_bytes",
            ]
            .iter()
            .all(|k| e[*k].as_i64().unwrap_or(0) == 0)
        };
        if row["domain"] == "indeterminate" && zero {
            if let Some(d) = whole {
                row["domain"] = Value::String(format!(
                    "{d} (sub-allocated: zero own delta; the fixture opened only {d} BOs)"
                ));
            }
        }
    }
    json!({"d_fdinfo_vram_bytes":fd_vram,"d_fdinfo_gtt_bytes":fd_gtt,"d_kfd_vram_bytes":kfd,
        "d_device_vram_used":dev_vram,"d_device_gtt_used":dev_gtt,"whole_fixture_domain":whole,
        "start":start.json(),"end":end.json()})
}
