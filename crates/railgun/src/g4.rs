// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Pinned G4 silicon receipts (design §5 G4) and their verified attach.
//!
//! Admission is a per-target [`G4Policy`] (exact arch, allocation domain and
//! device/stack policy -> compiled-in table bytes, digest, SSHSIG, pinned
//! trust root, invocations, row/rung/control map, expected packet dwords,
//! live-identity fields, trace predicate), selected by the exact program
//! arch. Two instances exist: gfx1100 (below) and gfx1201 (`receipts/g4/
//! gfx1201`, the `hip_malloc` class requalification of an R9700). There is no
//! caller-supplied table, no arch override and no partial attach.
//!
//! The one pinned table is exact gfx1100's: `receipts/g4/gfx1100/
//! cache-table.gfx1100.json`, a requalification written by
//! `examples/g4_probe` on a 7900 XTX
//! on 2026-11-30 under the live stack it
//! records (loaded CP/MEC/MES/RLC/IMU firmware included), signed SSHSIG
//! `railgun-g4` by `railgun-g4`, with its invocation receipts in
//! `receipts/g4/gfx1100/invocations/`. The 2026-11-02 table (sha
//! `a313f28b…`) recorded no loaded firmware, so it cannot be matched to a
//! live stack and is not pinned.
//!
//! [`plan_with_pinned_g4`] admits it only when:
//! * [`authenticate`]: the compiled-in bytes hash to [`G4_GFX1100_SHA256`];
//!   the SSHSIG over exactly those bytes verifies (Ed25519, `railgun-g4`,
//!   SHA-512) under a key whose fingerprint is the pinned trust root; every
//!   `merged_from` invocation is compiled in by sha256, ran under the
//!   table's stack and agrees with its counts; each backing row (RAW ←
//!   `raw_vmem` + `raw_smem`, WAR ← `war`, WAW ← `waw` at
//!   `wait_inter_node`; pre-writer ← `war_pre_writer` at `wait`) ran >= 2^20
//!   trials with 0 stale, and its discriminating control was stale;
//! * the live stack ([`G4HostIdentity`]) equals the probed one field by
//!   field;
//! * a FRESH copy of the unreceipted table attaches exactly 4 rows (a
//!   partial or failed attach is discarded, never published);
//! * every mutable hazard resource is local `hipMalloc` VRAM
//!   ([`G4Backing`], from the caller's allocation ledger);
//! * the plan is a full dependent trace: identical (boundaries, edges, op
//!   stream) to the `TierD` plan, one segment, a RAW edge and
//!   `WaitIdle + InterNode` at every non-entry boundary.
//!
//! Every other case keeps the strict `UnreceiptedSystem` lowering. A receipt
//! never lowers the plan-guard floor; an admitted plan is byte-identical to
//! [`crate::plan::RowPolicy::TierD`] (Redline parity).

use std::collections::{BTreeMap, BTreeSet};

use base64::Engine;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256, Sha512};

use crate::kernel::KernelProgram;
use crate::plan::{plan, CacheTable, G4Table, Hazard, Pm4Plan, RowPolicy, Rung, Visibility};
use crate::Binding;

/// SHA-256 of the pinned gfx1100 G4 table (requalification, 2026-11-30).
pub const G4_GFX1100_SHA256: &str =
    "da2cf3b480fed8cdc280f2719ceb62c7a565b48768a3b8723e48cc0a5a58ba1a";
/// SHA-256 of the pinned gfx1201 G4 table (the `hip_malloc` class).
pub const G4_GFX1201_SHA256: &str =
    "d16ab04eabb61fbafca7072008131a134c89ca5aa3e40fb4405d9713c16a5f6f";
/// Trials a probe row needs at the table rung to back a row.
pub const G4_MIN_TRIALS: u64 = 1 << 20;

const GFX1100_TABLE: &[u8] = include_bytes!("../receipts/g4/gfx1100/cache-table.gfx1100.json");
const GFX1100_SIG: &str = include_str!("../receipts/g4/gfx1100/cache-table.gfx1100.json.sig");
/// The invocation receipts the pinned table's `merged_from` names.
const GFX1100_INVOCATIONS: &[&[u8]] = &[
    include_bytes!("../receipts/g4/gfx1100/invocations/q-raw_vmem.raw_vmem.json"),
    include_bytes!("../receipts/g4/gfx1100/invocations/q-raw_smem-inter.raw_smem.json"),
    include_bytes!("../receipts/g4/gfx1100/invocations/q-raw_smem-vmem.raw_smem.json"),
    include_bytes!("../receipts/g4/gfx1100/invocations/q-war-waw-pw.war.json"),
    include_bytes!("../receipts/g4/gfx1100/invocations/q-war-waw-pw.waw.json"),
    include_bytes!("../receipts/g4/gfx1100/invocations/q-war-waw-pw.war_pre_writer.json"),
];
const ALLOWED_SIGNERS: &str = include_str!("../receipts/g4/gfx1100/allowed_signers");
const NAMESPACE: &str = "railgun-g4";
const PRINCIPAL: &str = "railgun-g4";

const GFX1201_TABLE: &[u8] = include_bytes!("../receipts/g4/gfx1201/cache-table.gfx1201.json");
const GFX1201_SIG: &str = include_str!("../receipts/g4/gfx1201/cache-table.gfx1201.json.sig");
/// The invocation receipts the pinned gfx1201 table's `merged_from` names.
const GFX1201_INVOCATIONS: &[&[u8]] = &[
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-backing.raw_smem.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-backing.raw_vmem.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-backing.war.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-backing.waw.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-motif.pw_motif.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-motif.pw_motif_plant_epoch.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-motif.pw_motif_plant_raw.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-motif.raw_vmem_plant_epoch.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-pw.pre_writer_after_barrier.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-pw.war_pre_writer.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-ref.raw_smem.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-ref.raw_vmem.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-ref.war.json"),
    include_bytes!("../receipts/g4/gfx1201/invocations/hip-ref.waw.json"),
];
const GFX1201_ALLOWED_SIGNERS: &str = include_str!("../receipts/g4/gfx1201/allowed_signers");

/// Loaded firmware compared at attach (`fw_version/<name>_fw_version`).
const FIRMWARE: [&str; 8] = ["me", "mec", "mec2", "pfp", "rlc", "mes", "mes_kiq", "imu"];
/// amdgpu module parameters that set the queue / scheduling mode.
const AMDGPU_PARAMS: [&str; 5] = [
    "mes",
    "sched_policy",
    "hws_max_conc_proc",
    "cwsr_enable",
    "mcbp",
];
/// Process environment that changes ROCr queue creation or the engines used.
const QUEUE_ENV: [&str; 4] = [
    "GPU_MAX_HW_QUEUES",
    "HSA_ENABLE_SDMA",
    "HSA_CU_MASK",
    "HSA_ENABLE_INTERRUPT",
];

/// The identity fields a target's live stack is read and compared on.
#[derive(Clone, Copy)]
struct LiveFields {
    firmware: &'static [&'static str],
    amdgpu_params: &'static [&'static str],
    queue_env: &'static [&'static str],
}

/// The field set both pinned tables record (G4Q1201 records the same set as
/// the gfx1100 requalification). `mec2` is inapplicable only where the
/// kernel exposes no `mec2_fw_version`: it then reads `absent`, which is
/// what the table holds; a present value mismatches and refuses.
const STANDARD_LIVE: LiveFields = LiveFields {
    firmware: &FIRMWARE,
    amdgpu_params: &AMDGPU_PARAMS,
    queue_env: &QUEUE_ENV,
};

/// The allocation domain a target's table was probed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum G4Domain {
    /// `hipMalloc` (default flags) device-local VRAM.
    HipMallocDeviceLocal,
}

impl G4Domain {
    fn admits(self, backing: &G4Backing) -> Result<(), String> {
        match (self, backing) {
            (Self::HipMallocDeviceLocal, G4Backing::HipMallocDeviceLocal) => Ok(()),
            (_, G4Backing::Other(why)) => Err(why.clone()),
        }
    }
}

/// What an admitted plan must look like, boundary by boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TracePredicate {
    /// gfx1100: a RAW edge and `WaitIdle + InterNode` at every internal
    /// boundary (a bare pre-writer `WaitIdle` orders but does not
    /// invalidate).
    RawEdgeEverywhere,
    /// gfx1201: `WaitIdle + InterNode` with a dependency edge at every
    /// internal boundary. The pre-writer row is receipted at InterNode, so
    /// a pre-writer-only boundary is a dependency edge. A boundary the plan
    /// derives as System stays System; a System the unrelaxed plan derives
    /// for any reason but the pre-writer row is never weakened.
    AnyEdgeKeepSystem,
}

/// The rows a table must carry beyond what `attach_receipts` reads.
#[derive(Clone, Copy)]
struct Checks {
    /// (row, admitted rung, discriminating control rung): the rung is clean
    /// for >= 2^20 trials and the control stale.
    backing: &'static [(&'static str, &'static str, &'static str)],
    /// (row, rung) that must be clean for >= 2^20 trials (System
    /// references, the A8 row falsifier's System rung).
    clean: &'static [(&'static str, &'static str)],
    /// (row, rung) planted faults that must be detected (stale).
    stale: &'static [(&'static str, &'static str)],
}

/// The immutable per-target G4 policy. See the module docs.
#[derive(Clone)]
struct G4Policy {
    arch: &'static str,
    domain: G4Domain,
    table: &'static [u8],
    sha256: &'static str,
    signature: &'static str,
    allowed_signers: &'static str,
    /// Fingerprint of the pinned trust-root key.
    root: &'static str,
    invocations: &'static [&'static [u8]],
    checks: Checks,
    /// `rung -> packet dwords` every invocation row at that rung ran; no
    /// other rung may be noted.
    dwords: &'static [(&'static str, &'static [u32])],
    live: LiveFields,
    trace: TracePredicate,
    /// The unreceipted table the receipts attach to, derived from the
    /// caller's `bare`; refuses anything but the arch's product table.
    admission_table: fn(&CacheTable) -> Result<CacheTable, String>,
}

const GFX1100_WAIT: &[u32] = &[0xc000_4600, 0x0000_0407];
const GFX1100_INTER_NODE: &[u32] = &[
    0xc000_4600,
    0x0000_0407,
    0xc006_5800,
    0,
    0xffff_ffff,
    0x00ff_ffff,
    0,
    0,
    0x0000_000a,
    0x0000_0380,
];
const GFX1201_INTER_NODE: &[u32] = &[
    0xc000_4600,
    0x0000_0407,
    0xc006_5800,
    0,
    0xffff_ffff,
    0x00ff_ffff,
    0,
    0,
    0x0000_000a,
    0x0001_0180,
];
const GFX1201_SYSTEM: &[u32] = &[
    0xc000_4600,
    0x0000_0407,
    0xc006_5800,
    0,
    0xffff_ffff,
    0x00ff_ffff,
    0,
    0,
    0x0000_000a,
    0x0000_c3b1,
];

static GFX1100: G4Policy = G4Policy {
    arch: "gfx1100",
    domain: G4Domain::HipMallocDeviceLocal,
    table: GFX1100_TABLE,
    sha256: G4_GFX1100_SHA256,
    signature: GFX1100_SIG,
    allowed_signers: ALLOWED_SIGNERS,
    root: SIGNER_KEY_SHA256_B64,
    invocations: GFX1100_INVOCATIONS,
    checks: Checks {
        backing: &BACKING,
        clean: &[],
        stale: &[],
    },
    dwords: &[
        ("wait", GFX1100_WAIT),
        ("wait_inter_node", GFX1100_INTER_NODE),
    ],
    live: STANDARD_LIVE,
    trace: TracePredicate::RawEdgeEverywhere,
    admission_table: gfx1100_admission_table,
};

static GFX1201: G4Policy = G4Policy {
    arch: "gfx1201",
    domain: G4Domain::HipMallocDeviceLocal,
    table: GFX1201_TABLE,
    sha256: G4_GFX1201_SHA256,
    signature: GFX1201_SIG,
    allowed_signers: GFX1201_ALLOWED_SIGNERS,
    root: SIGNER_KEY_SHA256_B64,
    invocations: GFX1201_INVOCATIONS,
    checks: Checks {
        backing: &BACKING_GFX1201,
        clean: &[
            ("raw_vmem", "wait_system"),
            ("raw_smem", "wait_system"),
            ("war", "wait_system"),
            ("waw", "wait_system"),
            ("pw_motif", "wait_system"),
        ],
        stale: &[
            ("pw_motif_plant_raw", "wait_inter_node"),
            ("pw_motif_plant_epoch", "wait_inter_node"),
            ("raw_vmem_plant_epoch", "wait_inter_node"),
        ],
    },
    dwords: &[
        ("wait_inter_node", GFX1201_INTER_NODE),
        ("wait_system", GFX1201_SYSTEM),
    ],
    live: STANDARD_LIVE,
    trace: TracePredicate::AnyEdgeKeepSystem,
    admission_table: gfx1201_admission_table,
};

/// The policy of the exact arch `arch`, if one is pinned.
fn policy_for(arch: &str) -> Option<&'static G4Policy> {
    [&GFX1100, &GFX1201].into_iter().find(|p| p.arch == arch)
}

fn gfx1100_admission_table(bare: &CacheTable) -> Result<CacheTable, String> {
    if bare.arch != "gfx1100" || bare.rows.iter().any(|r| r.g4_receipt.is_some()) {
        return Err("the base table must be gfx1100's unreceipted table".into());
    }
    Ok(bare.clone())
}

const GFX1201_PRE_WRITER_INTER_NODE: &str = "exact gfx1201, hip_malloc class: the writer-side row at WaitIdle + InterNode (probe rung wait_inter_node), \
     admitted only with the pinned G4 table (war_pre_writer and the A8 pw_motif row falsifier clean at wait_inter_node, none stale); \
     the product row (System) is unchanged";

/// The gfx1201 product table with its writer-side row relaxed from System to
/// InterNode: the table the pinned receipts attach to. Admitted only for the
/// unreceipted product table itself.
fn gfx1201_admission_table(bare: &CacheTable) -> Result<CacheTable, String> {
    let product = CacheTable::for_arch("gfx1201").ok_or("no gfx1201 product table")?;
    let is_product = bare.arch == "gfx1201"
        && bare.rows.len() == product.rows.len()
        && bare.rows.iter().zip(&product.rows).all(|(a, b)| {
            a.hazard == b.hazard && a.visibility == b.visibility && a.g4_receipt.is_none()
        });
    if !is_product {
        return Err("the base table must be gfx1201's unreceipted product table".into());
    }
    let mut table = bare.clone();
    let row = table
        .rows
        .iter_mut()
        .find(|r| r.hazard == Hazard::WarPreWriter)
        .ok_or("gfx1201 table has no writer-side row")?;
    row.visibility = Visibility {
        wait_idle: true,
        acquire: Rung::InterNode,
        pre_writer: true,
    };
    row.evidence = GFX1201_PRE_WRITER_INTER_NODE;
    Ok(table)
}

/// The live execution stack a G4 table was probed under, or a host's live
/// stack: device (KFD unique id, PCI address and ids), kernel, amdgpu build,
/// ROCm, loaded CP/MEC/MES/RLC firmware, queue-mode module parameters and
/// queue environment. Every field is compared at attach.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct G4HostIdentity {
    pub arch: String,
    pub kfd_unique_id: String,
    pub bus: String,
    pub pci_device: String,
    pub pci_revision: String,
    pub pci_subsystem_device: String,
    pub kernel: String,
    pub amdgpu_module_version: String,
    pub rocm_version: String,
    pub firmware: BTreeMap<String, String>,
    pub amdgpu_params: BTreeMap<String, String>,
    pub queue_env: BTreeMap<String, String>,
}

impl G4HostIdentity {
    /// The live stack of the `arch` device at PCI address `bus`
    /// (`dddd:bb:dd.f`), from sysfs, procfs and the process environment.
    pub fn read_live(arch: &str, bus: &str) -> Result<Self, String> {
        let read = |p: &str| {
            std::fs::read_to_string(p)
                .map(|s| s.trim().to_owned())
                .map_err(|e| format!("{p}: {e}"))
        };
        let first = |paths: &[&str]| paths.iter().find_map(|p| read(p).ok());
        let device = format!("/sys/bus/pci/devices/{bus}");
        let driver = match first(&["/sys/module/amdgpu/version"]) {
            Some(v) if !v.is_empty() => v,
            _ => format!("srcversion:{}", read("/sys/module/amdgpu/srcversion")?),
        };
        let rocm = first(&["/opt/rocm/.info/version", "/opt/rocm/core/.info/version"])
            .ok_or("no ROCm version file under /opt/rocm")?;
        let fields = policy_for(arch).map_or(STANDARD_LIVE, |p| p.live);
        let absent = || "absent".to_owned();
        let firmware = fields
            .firmware
            .iter()
            .map(|n| {
                let v = read(&format!("{device}/fw_version/{n}_fw_version"))
                    .unwrap_or_else(|_| absent());
                (n.to_string(), v)
            })
            .collect();
        let amdgpu_params = fields
            .amdgpu_params
            .iter()
            .map(|n| {
                let v = read(&format!("/sys/module/amdgpu/parameters/{n}"))
                    .unwrap_or_else(|_| absent());
                (n.to_string(), v)
            })
            .collect();
        let queue_env = fields
            .queue_env
            .iter()
            .map(|n| {
                (
                    n.to_string(),
                    std::env::var(n).unwrap_or_else(|_| "unset".into()),
                )
            })
            .collect();
        Ok(Self {
            arch: arch.to_owned(),
            kfd_unique_id: format!("GPU-{}", read(&format!("{device}/unique_id"))?),
            bus: bus.to_owned(),
            pci_device: read(&format!("{device}/device"))?,
            pci_revision: read(&format!("{device}/revision"))?,
            pci_subsystem_device: read(&format!("{device}/subsystem_device"))?,
            kernel: read("/proc/sys/kernel/osrelease")?,
            amdgpu_module_version: driver,
            rocm_version: rocm,
            firmware,
            amdgpu_params,
            queue_env,
        })
    }

    /// Fields of `self` that differ from `probed`.
    fn mismatches(&self, probed: &Self) -> Vec<String> {
        let (Ok(Value::Object(live)), Ok(Value::Object(table))) =
            (serde_json::to_value(self), serde_json::to_value(probed))
        else {
            return vec!["identity does not serialize".into()];
        };
        live.iter()
            .filter(|(k, v)| table.get(*k) != Some(*v))
            .map(|(k, v)| {
                format!(
                    "{k}: host {v}, table {}",
                    table.get(k).unwrap_or(&Value::Null)
                )
            })
            .collect()
    }
}

/// The backing class of one program resource, as its live owner reports
/// it. Only ordinary local `hipMalloc` VRAM is in the G4 domain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum G4Backing {
    /// `hipMalloc` (default flags) device-local VRAM on the probed device.
    HipMallocDeviceLocal,
    /// Anything else, or unknown: host/GTT, managed, fine-grained, imported,
    /// VMM, another device. The attach refuses.
    Other(String),
}

/// What a verified attach admitted.
#[derive(Clone, Debug, Serialize)]
pub struct G4Attach {
    pub table_sha256: String,
    pub signer: String,
    pub rows: usize,
    pub host: G4HostIdentity,
    /// Per backing probe row: rung, trials, stale, the invocation receipt
    /// (sha256, start) that ran it, and its discriminating control.
    pub evidence: Vec<String>,
    /// `rung -> normalized packet dwords` the probe ran.
    pub rung_dwords: BTreeMap<String, Vec<u32>>,
    /// Mutable hazard resources bound to `HipMallocDeviceLocal`.
    pub domain_resources: usize,
}

/// A G4 table that passed [`authenticate`].
#[derive(Clone, Debug)]
pub struct Authenticated {
    pub sha256: String,
    pub probed: G4HostIdentity,
    pub table: G4Table,
    pub evidence: Vec<String>,
    pub rung_dwords: BTreeMap<String, Vec<u32>>,
}

/// Backing rows, the rung each must be clean at (>= 2^20 trials, 0 stale)
/// and the discriminating control rung that must be stale.
const BACKING: [(&str, &str, &str); 5] = [
    ("raw_vmem", "wait_inter_node", "wait"),
    ("raw_smem", "wait_inter_node", "wait_vmem"),
    ("war", "wait_inter_node", "none"),
    ("waw", "wait_inter_node", "none"),
    ("war_pre_writer", "wait", "none"),
];

/// gfx1201 (`hip_malloc` class): RAW, WAR, WAW and the writer-side row all
/// at `wait_inter_node`, plus the A8 row falsifier `pw_motif` (the hot
/// retained-line region the name-keyed Redline System guards) clean at it
/// with `none` stale.
const BACKING_GFX1201: [(&str, &str, &str); 6] = [
    ("raw_vmem", "wait_inter_node", "wait"),
    ("raw_smem", "wait_inter_node", "wait_vmem"),
    ("war", "wait_inter_node", "none"),
    ("waw", "wait_inter_node", "none"),
    ("war_pre_writer", "wait_inter_node", "none"),
    ("pw_motif", "wait_inter_node", "none"),
];

/// One probe rung as an invocation ran it.
struct Ran {
    trials: u64,
    stale: u64,
    invocation: String,
    started: String,
    dwords: Vec<u32>,
}

/// Authenticate a G4 table and attribute its evidence per invocation: the
/// digest is `pin`; the SSHSIG over exactly these bytes verifies under the
/// pinned trust root; the verified bytes parse as
/// `railgun.g4.cache_table.v1` with a live-stack identity; every
/// `merged_from` entry is one of `invocations` by sha256, ran under that same
/// stack and agrees with the table's counts; every backing row ran its
/// admitted rung for >= 2^20 trials with 0 stale, and its discriminating
/// control rung was stale.
pub fn authenticate(
    table: &[u8],
    pin: &str,
    armored: &str,
    allowed: &str,
    invocations: &[&[u8]],
) -> Result<Authenticated, String> {
    authenticate_rooted(
        table,
        pin,
        armored,
        allowed,
        invocations,
        SIGNER_KEY_SHA256_B64,
    )
}

fn authenticate_rooted(
    table: &[u8],
    pin: &str,
    armored: &str,
    allowed: &str,
    invocations: &[&[u8]],
    root: &str,
) -> Result<Authenticated, String> {
    let checks = Checks {
        backing: &BACKING,
        clean: &[],
        stale: &[],
    };
    authenticate_core(table, pin, armored, allowed, invocations, root, &checks)
}

/// `rung`'s `dwords` as run by `row` must equal every other row's at it.
fn note_dwords(
    seen: &mut BTreeMap<String, Vec<u32>>,
    row: &str,
    rung: &str,
    dwords: &[u32],
) -> Result<(), String> {
    match seen.get(rung) {
        Some(other) if other != dwords => Err(format!(
            "{row}@{rung}: packet dwords differ from another row's at the same rung"
        )),
        Some(_) => Ok(()),
        None => {
            seen.insert(rung.to_owned(), dwords.to_vec());
            Ok(())
        }
    }
}

fn authenticate_core(
    table: &[u8],
    pin: &str,
    armored: &str,
    allowed: &str,
    invocations: &[&[u8]],
    root: &str,
    checks: &Checks,
) -> Result<Authenticated, String> {
    verify_signed(table, pin, armored, allowed, root)?;
    let doc: Value = serde_json::from_slice(table).map_err(|e| format!("G4 table: {e}"))?;
    if doc["schema"] != "railgun.g4.cache_table.v1" {
        return Err(format!("G4 table schema {}", doc["schema"]));
    }
    let probed: G4HostIdentity = serde_json::from_value(doc["identity"]["stack"].clone())
        .map_err(|e| format!("G4 table has no live-stack identity (loaded firmware): {e}"))?;
    let parsed: G4Table = serde_json::from_value(doc.clone()).map_err(|e| e.to_string())?;
    if parsed.identity.arch != probed.arch {
        return Err("G4 table arch differs from its stack".into());
    }
    let mut by_sha = BTreeMap::new();
    for b in invocations {
        let v: Value = serde_json::from_slice(b).map_err(|e| e.to_string())?;
        by_sha.insert(hex(&Sha256::digest(b)), v);
    }
    let mut ran: BTreeMap<(String, String), Ran> = BTreeMap::new();
    let merged = doc["merged_from"]
        .as_array()
        .ok_or("G4 table has no merged_from")?;
    for m in merged {
        let sha = m["sha256"]
            .as_str()
            .ok_or("merged_from entry without sha256")?;
        let inv = by_sha
            .get(sha)
            .ok_or_else(|| format!("merged_from invocation {sha} is not pinned"))?;
        if inv["schema"] != "railgun.g4.receipt.v1" || inv["row"]["row"] != m["row"] {
            return Err(format!("invocation {sha}: schema or row mismatch"));
        }
        let stack: G4HostIdentity = serde_json::from_value(inv["identity"]["stack"].clone())
            .map_err(|e| format!("invocation {sha} has no live-stack identity: {e}"))?;
        if stack != probed {
            return Err(format!("invocation {sha} ran under another stack"));
        }
        let row = m["row"].as_str().unwrap_or_default();
        let rungs = inv["row"]["rungs"]
            .as_array()
            .ok_or("invocation without rungs")?;
        for r in rungs {
            let rung = r["rung"].as_str().unwrap_or_default();
            let dwords = r["emits_dwords"]
                .as_array()
                .ok_or_else(|| format!("invocation {sha}: {rung} without emits_dwords"))?
                .iter()
                .map(|d| {
                    u32::from_str_radix(d.as_str().unwrap_or("x"), 16).map_err(|e| e.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let entry = Ran {
                trials: r["trials"].as_u64().ok_or("rung without trials")?,
                stale: r["stale_trials"]
                    .as_u64()
                    .ok_or("rung without stale_trials")?,
                invocation: sha.to_owned(),
                started: inv["identity"]["started_at"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                dwords,
            };
            if ran
                .insert((row.to_owned(), rung.to_owned()), entry)
                .is_some()
            {
                return Err(format!("{row}@{rung} ran in two invocations"));
            }
        }
    }
    for row in &parsed.rows {
        for t in &row.trials {
            let got = ran
                .get(&(row.row.clone(), t.rung.clone()))
                .map(|g| (g.trials, g.stale));
            if got != Some((t.trials, t.stale_trials)) {
                return Err(format!(
                    "{}@{}: table counts are not its invocation's",
                    row.row, t.rung
                ));
            }
        }
    }
    let mut evidence = Vec::new();
    let mut rung_dwords = BTreeMap::new();
    for &(row, rung, control) in checks.backing {
        let a = ran
            .get(&(row.to_owned(), rung.to_owned()))
            .ok_or_else(|| format!("{row}@{rung} was not run"))?;
        if a.stale != 0 || a.trials < G4_MIN_TRIALS {
            return Err(format!(
                "{row}@{rung}: {} stale in {} trials",
                a.stale, a.trials
            ));
        }
        let c = ran
            .get(&(row.to_owned(), control.to_owned()))
            .ok_or_else(|| format!("{row}: discriminating control {control} was not run"))?;
        if c.stale == 0 {
            return Err(format!(
                "{row}: control {control} was not stale ({} trials)",
                c.trials
            ));
        }
        evidence.push(format!(
            "{row}@{rung}: {} trials, 0 stale (invocation {}, {}); control {control}: {}/{} stale (invocation {})",
            a.trials, a.invocation, a.started, c.stale, c.trials, c.invocation
        ));
        note_dwords(&mut rung_dwords, row, rung, &a.dwords)?;
    }
    for &(row, rung) in checks.clean {
        let a = ran
            .get(&(row.to_owned(), rung.to_owned()))
            .ok_or_else(|| format!("{row}@{rung} was not run"))?;
        if a.stale != 0 || a.trials < G4_MIN_TRIALS {
            return Err(format!(
                "{row}@{rung}: {} stale in {} trials",
                a.stale, a.trials
            ));
        }
        evidence.push(format!(
            "{row}@{rung}: {} trials, 0 stale (invocation {}, {})",
            a.trials, a.invocation, a.started
        ));
        note_dwords(&mut rung_dwords, row, rung, &a.dwords)?;
    }
    for &(row, rung) in checks.stale {
        let a = ran
            .get(&(row.to_owned(), rung.to_owned()))
            .ok_or_else(|| format!("{row}@{rung} was not run"))?;
        if a.stale == 0 {
            return Err(format!(
                "{row}@{rung}: planted fault was not detected ({} trials)",
                a.trials
            ));
        }
        evidence.push(format!(
            "{row}@{rung}: planted fault detected, {}/{} stale (invocation {}, {})",
            a.stale, a.trials, a.invocation, a.started
        ));
        note_dwords(&mut rung_dwords, row, rung, &a.dwords)?;
    }
    Ok(Authenticated {
        sha256: pin.to_owned(),
        probed,
        table: parsed,
        evidence,
        rung_dwords,
    })
}

/// `policy`'s table, authenticated against its own pins: digest, SSHSIG
/// under the pinned root, invocations, every check, the arch, and the
/// packet dwords the invocations ran.
fn authenticate_with(
    policy: &G4Policy,
    table: &[u8],
    signature: &str,
    allowed: &str,
    invocations: &[&[u8]],
) -> Result<Authenticated, String> {
    let auth = authenticate_core(
        table,
        policy.sha256,
        signature,
        allowed,
        invocations,
        policy.root,
        &policy.checks,
    )?;
    if auth.probed.arch != policy.arch || auth.table.identity.arch != policy.arch {
        return Err(format!("G4 table is not {}'s", policy.arch));
    }
    if auth.rung_dwords.len() != policy.dwords.len() {
        return Err("G4 table ran rungs the policy does not pin".into());
    }
    for (rung, expected) in policy.dwords {
        if auth.rung_dwords.get(*rung).map(Vec::as_slice) != Some(*expected) {
            return Err(format!("G4 table's {rung} packet is not the pinned one"));
        }
    }
    Ok(auth)
}

fn authenticate_policy(policy: &G4Policy) -> Result<Authenticated, String> {
    authenticate_with(
        policy,
        policy.table,
        policy.signature,
        policy.allowed_signers,
        policy.invocations,
    )
}

/// The pinned gfx1100 table, authenticated.
pub fn pinned_gfx1100() -> Result<Authenticated, String> {
    authenticate_policy(&GFX1100)
}

/// The pinned gfx1201 (`hip_malloc` class) table, authenticated.
pub fn pinned_gfx1201() -> Result<Authenticated, String> {
    authenticate_policy(&GFX1201)
}

/// What a verified attach produced.
struct Admitted {
    /// A FRESH table with the receipts attached.
    receipted: CacheTable,
    /// The unreceipted table the receipts attached to: the `TierD`
    /// comparator the admitted plan must equal.
    comparator: CacheTable,
    attach: G4Attach,
}

/// A FRESH copy of `base` with `probe`'s receipts attached: exactly the four
/// rows, or an error (a partial attach is discarded, never published).
fn attach_fresh(
    base: &CacheTable,
    probe: &G4Table,
    source: &str,
) -> Result<(CacheTable, usize), String> {
    let mut fresh = base.clone();
    let rows = fresh.attach_receipts(probe, source, G4_MIN_TRIALS)?;
    if rows != 4 || fresh.rows.len() != 4 {
        return Err(format!(
            "pinned G4 table backs {rows}/{} rows",
            fresh.rows.len()
        ));
    }
    Ok((fresh, rows))
}

/// A FRESH copy of the policy's admission table with the pinned receipts
/// attached, after authentication and the live-stack check. Only a verified
/// `Ok(4)` yields it; a partial or failed attach is discarded.
fn attach_policy(
    policy: &G4Policy,
    bare: &CacheTable,
    host: &G4HostIdentity,
) -> Result<Admitted, String> {
    let comparator = (policy.admission_table)(bare)?;
    let auth = authenticate_policy(policy)?;
    let differ = host.mismatches(&auth.probed);
    if !differ.is_empty() {
        return Err(format!(
            "live stack is not the G4 probe stack: {}",
            differ.join("; ")
        ));
    }
    let source = format!("railgun/receipts/g4/{} sha256={}", policy.arch, auth.sha256);
    let (fresh, rows) = attach_fresh(&comparator, &auth.table, &source)?;
    let attach = G4Attach {
        table_sha256: auth.sha256,
        signer: PRINCIPAL.to_owned(),
        rows,
        host: host.clone(),
        evidence: auth.evidence,
        rung_dwords: auth.rung_dwords,
        domain_resources: 0,
    };
    Ok(Admitted {
        receipted: fresh,
        comparator,
        attach,
    })
}

/// Proof that [`plan_with_pinned_g4`] attached the pinned G4 receipts of one
/// exact arch to a plan of one program. It is the only thing that lets a
/// plan guard floor the plan at the policy's admission table instead of the
/// arch's product table ([`admission_floor_table`]).
///
/// The fields and the constructor are private to this module and the
/// constructor is called only on the verified-attach path of
/// [`plan_with_pinned_g4`], so no code outside it (railgun or otherwise) can
/// mint one. It carries no table: the guard re-derives the admission table
/// from the compiled-in policy, and the witness only names the arch, the
/// policy's pinned table digest and the program it was minted for, so one
/// program's witness never floors another program.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct G4Admission {
    arch: String,
    table_sha256: String,
    program: String,
}

impl G4Admission {
    fn new(policy: &G4Policy, program: &KernelProgram) -> Self {
        Self {
            arch: policy.arch.to_owned(),
            table_sha256: policy.sha256.to_owned(),
            program: program_binding_digest(program),
        }
    }

    /// The exact arch the attach was made for.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// The pinned table digest of the policy the attach was made under.
    pub fn table_sha256(&self) -> &str {
        &self.table_sha256
    }
}

/// sha256 over what a plan's visibility floor is a function of: the
/// program's arch, its resource bindings (base, bytes), every node's symbol
/// and effects (resource id and access classes), and the co-resident group
/// extents. Length-prefixed, so no two programs share an encoding.
fn program_binding_digest(program: &KernelProgram) -> String {
    let mut h = Sha256::new();
    let mut field = |bytes: &[u8]| {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    field(program.arch.as_bytes());
    field(&(program.resources.len() as u64).to_le_bytes());
    for b in &program.resources {
        field(&b.base.to_le_bytes());
        field(&b.bytes.to_le_bytes());
    }
    field(&(program.nodes.len() as u64).to_le_bytes());
    for node in &program.nodes {
        field(node.symbol.as_bytes());
        field(&(node.effects.len() as u64).to_le_bytes());
        for e in &node.effects {
            field(&e.resource.0.to_le_bytes());
            field(&(e.classes.len() as u64).to_le_bytes());
            for c in &e.classes {
                field(format!("{c:?}").as_bytes());
            }
        }
    }
    field(&(program.groups.len() as u64).to_le_bytes());
    for g in &program.groups {
        field(&(g.nodes.start as u64).to_le_bytes());
        field(&(g.nodes.end as u64).to_le_bytes());
    }
    hex(&h.finalize())
}

/// The table a plan guard floors `plan` at when `plan` carries a G4
/// admission: `Ok(None)` for a plan without one (the caller keeps the arch's
/// product floor), otherwise the policy's admission table.
///
/// The table is RE-DERIVED here and never accepted from the caller: the
/// witness must name `program`'s exact arch, that arch's pinned table
/// digest, and the binding digest of `program` itself; the policy's table is
/// re-authenticated (SSHSIG, invocations, packet dwords: host-only, from
/// the compiled-in bytes); and the table is the policy's admission
/// function of the arch's product table. Any mismatch is an error, which a
/// guard turns into a refusal.
pub fn admission_floor_table(
    program: &KernelProgram,
    plan: &Pm4Plan,
) -> Result<Option<CacheTable>, String> {
    let Some(w) = &plan.g4_admission else {
        return Ok(None);
    };
    let policy = policy_for(&program.arch)
        .ok_or_else(|| format!("no pinned G4 policy for {}", program.arch))?;
    if w.arch != program.arch || w.arch != policy.arch {
        return Err(format!(
            "G4 admission is for {}, the program is {}",
            w.arch, program.arch
        ));
    }
    if w.table_sha256 != policy.sha256 {
        return Err("G4 admission names another table than the arch's pinned one".into());
    }
    if w.program != program_binding_digest(program) {
        return Err("G4 admission was minted for another program".into());
    }
    let auth = authenticate_policy(policy)?;
    if auth.sha256 != policy.sha256 {
        return Err("pinned G4 table does not authenticate to its digest".into());
    }
    let product = CacheTable::for_arch(&program.arch)
        .ok_or_else(|| format!("no product table for {}", program.arch))?;
    (policy.admission_table)(&product).map(Some)
}

/// A FRESH copy of `bare` (the unreceipted gfx1100 table) with the pinned
/// receipts attached, after authentication and the live-stack check. Only
/// a verified `Ok(4)` yields it; a partial or failed attach is discarded.
#[cfg(test)]
fn attached_gfx1100(
    bare: &CacheTable,
    host: &G4HostIdentity,
) -> Result<(CacheTable, G4Attach), String> {
    let a = attach_policy(&GFX1100, bare, host)?;
    Ok((a.receipted, a.attach))
}

/// A FRESH copy of the gfx1201 admission table (product table, writer-side
/// row at InterNode) with the pinned receipts attached.
#[cfg(test)]
fn attached_gfx1201(
    bare: &CacheTable,
    host: &G4HostIdentity,
) -> Result<(CacheTable, G4Attach), String> {
    let a = attach_policy(&GFX1201, bare, host)?;
    Ok((a.receipted, a.attach))
}

/// Plan `program` under the unreceipted table `bare` with the pinned G4
/// receipts of its exact arch (an arch without a policy keeps the strict
/// plan). Admitted only when:
/// * the table authenticates and `host` is its probe stack ([`authenticate`]);
/// * every mutable hazard resource (on an edge, or written by a node) is in
///   the policy's allocation domain by `backing`;
/// * the plan is a **full dependent trace** under the policy's
///   [`TracePredicate`]: equal to the `TierD` plan of the policy's admission
///   table boundary by boundary (visibility, edges, op stream), one segment.
///   gfx1100: a RAW edge and `WaitIdle + InterNode` at every non-entry
///   boundary (a bare pre-writer `WaitIdle` orders but does not invalidate,
///   so no boundary may be decided without a RAW edge). gfx1201: a
///   dependency edge and `WaitIdle + InterNode` (the writer-side row is
///   receipted at InterNode), a derived System never weakened.
///
/// Otherwise the [`RowPolicy::UnreceiptedSystem`] plan of `bare` and the
/// reason; the receipted table is never published.
pub fn plan_with_pinned_g4(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
    backing: &dyn Fn(&Binding) -> G4Backing,
) -> (Pm4Plan, Result<G4Attach, String>) {
    plan_with_pinned_g4_profiles(program, bare, host, backing, &compiled_mixed_profiles())
}

fn plan_with_pinned_g4_profiles(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
    backing: &dyn Fn(&Binding) -> G4Backing,
    approved: &[(&str, &str)],
) -> (Pm4Plan, Result<G4Attach, String>) {
    let strict = || plan(program, bare, RowPolicy::UnreceiptedSystem);
    if bare.arch != program.arch {
        return (strict(), Err("table arch is not the program arch".into()));
    }
    let Some(policy) = policy_for(&bare.arch) else {
        return (
            strict(),
            Err(format!("no pinned G4 policy for {}", bare.arch)),
        );
    };
    let Admitted {
        receipted,
        comparator,
        mut attach,
    } = match attach_policy(policy, bare, host) {
        Ok(a) => a,
        Err(e) => return (strict(), Err(e)),
    };
    let tier_d = plan(program, &comparator, RowPolicy::TierD);
    let mut hazard: BTreeSet<usize> = tier_d
        .boundaries
        .iter()
        .flat_map(|b| b.edges.iter().map(|e| e.resource as usize))
        .collect();
    for node in &program.nodes {
        hazard.extend(
            node.effects
                .iter()
                .filter(|e| e.writes())
                .map(|e| e.resource.0 as usize),
        );
    }
    for &r in &hazard {
        let Some(binding) = program.resources.get(r) else {
            return (strict(), Err(format!("resource {r} has no binding")));
        };
        if let Err(why) = policy.domain.admits(&backing(binding)) {
            return (
                strict(),
                Err(format!(
                    "resource {r} ({:#x}+{}) is outside the G4 domain: {why}",
                    binding.base, binding.bytes
                )),
            );
        }
    }
    attach.domain_resources = hazard.len();
    let mut candidate = plan(program, &receipted, RowPolicy::UnreceiptedSystem);
    // The unrelaxed product plan: what the arch requires without the
    // receipts. Equal to the comparator where no row is relaxed.
    let product = match policy.trace {
        TracePredicate::RawEdgeEverywhere => None,
        TracePredicate::AnyEdgeKeepSystem => Some(plan(program, bare, RowPolicy::TierD)),
    };
    let allow_gaps = match policy.trace {
        TracePredicate::RawEdgeEverywhere => false,
        TracePredicate::AnyEdgeKeepSystem => {
            let gaps = empty_boundaries(&candidate);
            if gaps.is_empty() {
                false
            } else {
                // An unapproved or malformed profile leaves the gap to the
                // predicate's old refusal, verbatim (`boundary {j} ... not
                // WaitIdle + InterNode`); the reason is `admit_mixed_profile`.
                admit_mixed_profile(program, &candidate, &gaps, approved).is_ok()
            }
        }
    };
    match full_dependent_trace_with(
        &candidate,
        &tier_d,
        product.as_ref().unwrap_or(&tier_d),
        policy.trace,
        allow_gaps,
    ) {
        Ok(()) => {
            candidate.g4_admission = Some(G4Admission::new(policy, program));
            (candidate, Ok(attach))
        }
        Err(e) => (strict(), Err(format!("G4 attach refused: {e}"))),
    }
}

/// An empty boundary `j` of a mixed trace: no edge, no split, the default
/// visibility (not merely `is_empty()`, which ignores `pre_writer`) in the
/// candidate AND in the unrelaxed product plan, and isolated: boundary
/// `j-1` is the entry or carries a wait and an acquire, and boundary `j+1`
/// (when it exists) carries a wait and an acquire, so a run of gaps never
/// leaves three dispatches mutually unordered.
fn check_empty_boundary(candidate: &Pm4Plan, product: &Pm4Plan, j: usize) -> Result<(), String> {
    let c = &candidate.boundaries[j];
    let p = &product.boundaries[j];
    if c.split || c.visibility != Visibility::default() {
        return Err(format!(
            "boundary {j} has no dependency edge but is not the default visibility"
        ));
    }
    if !p.edges.is_empty() || p.split || p.visibility != Visibility::default() {
        return Err(format!(
            "boundary {j} has no dependency edge but the product plan has a cut there"
        ));
    }
    let fenced = |k: usize| {
        let v = candidate.boundaries[k].visibility;
        v.wait_idle && v.acquire != Rung::None
    };
    if j - 1 != 0 && !fenced(j - 1) {
        return Err(format!(
            "boundary {j} is empty but boundary {} carries no wait and acquire",
            j - 1
        ));
    }
    if j + 1 < candidate.boundaries.len() && !fenced(j + 1) {
        return Err(format!(
            "boundary {j} is empty but boundary {} carries no wait and acquire",
            j + 1
        ));
    }
    Ok(())
}

/// The internal boundaries of `plan` that carry no dependency edge.
fn empty_boundaries(plan: &Pm4Plan) -> Vec<usize> {
    plan.boundaries
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, b)| b.edges.is_empty())
        .map(|(j, _)| j)
        .collect()
}

/// Every pair of `program.resources` bindings is a disjoint, non-empty,
/// non-overflowing half-open range `[base, base + bytes)`. The predicate
/// leans on distinct resource ids meaning distinct memory once a boundary
/// is left empty; `author` interns by `(base, bytes)` only.
fn bindings_pairwise_disjoint(program: &KernelProgram) -> Result<(), String> {
    let mut ranges = Vec::with_capacity(program.resources.len());
    for (i, b) in program.resources.iter().enumerate() {
        if b.bytes == 0 {
            return Err(format!("resource {i} binding is empty"));
        }
        let end = b
            .base
            .checked_add(b.bytes)
            .ok_or_else(|| format!("resource {i} binding overflows the address space"))?;
        ranges.push((b.base, end, i));
    }
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(format!(
                "resource {} and resource {} bindings overlap",
                w[0].2, w[1].2
            ));
        }
    }
    Ok(())
}

const MIXED_PROFILE_DOMAIN: &[u8] = b"railgun-g4-mixed-profile-v1";

/// The mixed trace profile digest of `program` planned as `plan` (the
/// candidate plan): the one function used both to emit a profile and to
/// check it against the approved list. SHA-256, length-prefixed like
/// [`program_binding_digest`]. Covers the arch, the node count, per node the
/// symbol, `kref` artifact / KD / receipt digests, grid, block, dynamic LDS
/// and per pointer argument its offset, resource ordinal and access
/// classes, then the sorted empty-boundary index set, then per boundary its
/// visibility, split and edges. Base addresses, binding sizes and interior
/// offsets are per-load facts for the ledger and are excluded.
///
/// Refuses (no digest) a program with a node lacking a `kref`, any
/// co-resident group, any conditional (`CpSkip` / `KernelGuard`), any
/// atomic or event-acquire access, or a plan of another node count.
pub fn mixed_profile_digest(program: &KernelProgram, plan: &Pm4Plan) -> Result<String, String> {
    use crate::kernel::MemClass;
    if !program.groups.is_empty() {
        return Err("a co-resident group has no mixed profile".into());
    }
    if !program.conditionals.is_empty() {
        return Err("a conditional body has no mixed profile".into());
    }
    if plan.boundaries.len() != program.nodes.len() {
        return Err("plan and program disagree on the node count".into());
    }
    let mut h = Sha256::new();
    let mut field = |bytes: &[u8]| {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    field(MIXED_PROFILE_DOMAIN);
    field(program.arch.as_bytes());
    field(&(program.nodes.len() as u64).to_le_bytes());
    for (i, node) in program.nodes.iter().enumerate() {
        let kref = node
            .kref
            .as_ref()
            .ok_or_else(|| format!("node {i} ({}) has no kernel reference", node.symbol))?;
        if !node.atomic_ops.is_empty() {
            return Err(format!("node {i} ({}) issues an atomic", node.symbol));
        }
        field(node.symbol.as_bytes());
        field(kref.artifact_sha256.as_bytes());
        field(kref.kd_sha256.as_bytes());
        field(kref.receipt_sha256.as_bytes());
        for d in node.grid.iter().chain(&node.block) {
            field(&d.to_le_bytes());
        }
        field(&node.dynamic_lds.to_le_bytes());
        field(&(node.effects.len() as u64).to_le_bytes());
        for e in &node.effects {
            if e.classes.iter().any(|c| {
                matches!(
                    c,
                    MemClass::Atomic
                        | MemClass::AtomicCommutative
                        | MemClass::AtomicRelease
                        | MemClass::LoadAcquire
                )
            }) {
                return Err(format!("node {i} ({}) issues an atomic", node.symbol));
            }
            field(&e.arg_offset.to_le_bytes());
            field(&e.resource.0.to_le_bytes());
            field(&(e.classes.len() as u64).to_le_bytes());
            for c in &e.classes {
                field(format!("{c:?}").as_bytes());
            }
        }
    }
    let gaps = empty_boundaries(plan);
    field(&(gaps.len() as u64).to_le_bytes());
    for g in &gaps {
        field(&(*g as u64).to_le_bytes());
    }
    for b in &plan.boundaries {
        field(&[
            b.visibility.wait_idle as u8,
            b.visibility.pre_writer as u8,
            b.split as u8,
        ]);
        field(format!("{:?}", b.visibility.acquire).as_bytes());
        field(&(b.edges.len() as u64).to_le_bytes());
        for e in &b.edges {
            field(&(e.producer as u64).to_le_bytes());
            field(&(e.consumer as u64).to_le_bytes());
            field(format!("{:?}", e.hazard).as_bytes());
            field(&e.resource.to_le_bytes());
        }
    }
    Ok(hex(&h.finalize()))
}

/// Approved mixed trace profiles: `(profile digest, qualification record
/// sha256)`. Compiled in; no caller-supplied mask, env bypass or
/// configurable policy. Empty: no product profile is admitted yet (an entry
/// follows slice D PASS, the real-object gates and the owner's decision).
const PRODUCT_MIXED_PROFILES: &[(&str, &str)] = &[];

/// Lab-only profiles (fixture, chain and B3 inventory qualification); never
/// present in a product build. Nine Q8 profiles with 4 or 48 isolated
/// KV-writer gaps, each confirmed from device-prepared programs on an exact
/// gfx1201 (four fresh processes, reset and re-prepare, reallocation): the
/// screen fixture at ctx 128 and 2048 for N = 64 and 1072, the route-real arms
/// (fused route row, 1072 nodes; split route row, 1120 nodes) at ctx 128 and
/// 2048 (all eight share the record `LAB_PIN_RECORD`), and the real-kernel D(1)
/// chain (its own record `LAB_CHAIN_RECORD`); then the 24 distinct digests of
/// the B3 inventory of the exact-gfx1201 Q8 owned decode program (split and
/// fused route row over the caps 2053, 4100, 8200, 4096 and 32768), captured
/// the same way from a build with pure receipts and reproduced from a second
/// fresh build (record `LAB_B3_RECORD`). A lab approval, not a hardware verdict
/// on the mixed trace.
#[cfg(feature = "lab")]
const LAB_MIXED_PROFILES: &[(&str, &str)] = &[
    // fixture Q8 ctx128 N64
    (
        "650c51d2f8e45f3f4abb413b6e60d43af44a588c36e8b163772a045033515b7d",
        LAB_PIN_RECORD,
    ),
    // fixture Q8 ctx128 N1072
    (
        "99f01c19cae2a6a74575652c1c6f8c2cfd9b321b20ad780ab416cb5a180faaec",
        LAB_PIN_RECORD,
    ),
    // fixture Q8 ctx2048 N64
    (
        "0c47711090032b4f394e48dcd1beead1b59e4cfcf591b752e6788edd38c4e7df",
        LAB_PIN_RECORD,
    ),
    // fixture Q8 ctx2048 N1072
    (
        "6d7a599944704e7f85e12c8e91f3c46dec100b4d93f105620fd82665db701b9b",
        LAB_PIN_RECORD,
    ),
    // route-real Q8 ctx128 fused route row (1072)
    (
        "4936036bb06e71aedfa3c44350a9d326e3bfffc23e1b517447764d7226bfe1f1",
        LAB_PIN_RECORD,
    ),
    // route-real Q8 ctx128 split route row (1120)
    (
        "39327cbf77db180becbb70d6ab8f4964b3f7f8643930e847e3374ceb2f47a099",
        LAB_PIN_RECORD,
    ),
    // route-real Q8 ctx2048 fused route row (1072)
    (
        "f2dfa42c84f4ed687370300a28e87fa83f61c5808eae13f25ce0b01071c6b63e",
        LAB_PIN_RECORD,
    ),
    // route-real Q8 ctx2048 split route row (1120)
    (
        "bb4b40bf8c7f78a8cc75708b5cfe21215d449c7149e9f72dd2003660227d431c",
        LAB_PIN_RECORD,
    ),
    // D(1) real-kernel chain (1072 nodes, 48 gaps), one digest for its four cells
    (
        "7fe8e541a5d4241a5cb1b1d15fe578b8386828d1b9f5ea9667b170c330fd38f9",
        LAB_CHAIN_RECORD,
    ),
    // B3 split cap 32768 193..2048; split cap 32768 4097..8192; split cap 32768 8193..32768
    (
        "0bc816915b9bbbe246fa93e25fb6273009b6b0c59f69322b0416e44c78112268",
        LAB_B3_RECORD,
    ),
    // B3 split cap 8200 129..192
    (
        "1c7984ff167252ea68832bdb991a7cc4fb58f80c64b394f024a6abc313ea87b3",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 8200 129..192
    (
        "1cd8c2408de84302953d846c50619a298edb155f5503d1029d40096c16fc86d3",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 2053 1..128; fused cap 4100 1..128; fused cap 4096 1..128
    (
        "2555e6547c4985b1248be5367fec40522ed89a4c0c99072907003ca81bfa48d9",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 2053 129..192; fused cap 4100 129..192; fused cap 4096 129..192
    (
        "303eef14522ab060f889f4577e5b9bb96627bb3f2abafb41ff8135bde145651a",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 32768 193..2048; fused cap 32768 4097..8192; fused cap 32768 8193..32768
    (
        "50c328a5c71cac981cf562a84fae3dfc88bd991dc0bb1bb28b619b712d0d78b4",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 8200 1..128
    (
        "5a41c8b36cc12e85ed1c9ba2734241b143c6c0c397e1244db2d0dc9a0c968ddd",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 32768 2049..4096
    (
        "726274a1d4b31c18a8209af08b88ccd201aacba17bc983e44be5e76cfbfe1c34",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 2053 2049..2053; fused cap 4100 2049..4096; fused cap 4096 2049..4096
    (
        "79de88cef0c63ae5ecef7da8d0208c72cd1a39b5177d2dcf6504550b30f82b76",
        LAB_B3_RECORD,
    ),
    // B3 split cap 2053 129..192; split cap 4100 129..192; split cap 4096 129..192
    (
        "7b1c2bd84de96df70eba86b9fac23acbe22d3e29d4726b7e01c0aac09363caa8",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 32768 1..128
    (
        "7bafef24c66699bbc3011b5666fe19e725cf2c2a42efc0def4cbf87666cba75d",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 2053 193..2048; fused cap 4100 193..2048; fused cap 4100 4097..4100; fused cap 4096 193..2048
    (
        "83d44193581b12f9ebec096ce3c61756ccced8f5bbb8d862f4bbd77b77904f76",
        LAB_B3_RECORD,
    ),
    // B3 split cap 8200 193..2048; split cap 8200 4097..8192; split cap 8200 8193..8200
    (
        "8b4473aa1707b3ba4383c54ed143d0e14f65ce693afe28044d1cc4f8e73a5fea",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 32768 129..192
    (
        "950d49f1f5eff1e22440b35b56b6a476a676a5a36b55a40320ad342f0a1b03d1",
        LAB_B3_RECORD,
    ),
    // B3 split cap 32768 129..192
    (
        "a961f95d9fc28fe41c3b996b180e5b56611c9d0d1f1974a3dbad651ca5efdff1",
        LAB_B3_RECORD,
    ),
    // B3 split cap 2053 2049..2053; split cap 4100 2049..4096; split cap 4096 2049..4096
    (
        "c3bca935b5f2e57583ee8fac5d066e98212a28c88b3e69e990fd8ccf6594b239",
        LAB_B3_RECORD,
    ),
    // B3 split cap 2053 193..2048; split cap 4100 193..2048; split cap 4100 4097..4100; split cap 4096 193..2048
    (
        "c54c834a2af3fba895ca7256cb627036e0c817223189db72ffbea3bc97e604c0",
        LAB_B3_RECORD,
    ),
    // B3 split cap 2053 1..128; split cap 4100 1..128; split cap 4096 1..128
    (
        "cb4d70d46120e578e7d00913b464fed485141de3e9befd06eb74cbb5bbf7829c",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 8200 2049..4096
    (
        "d3af5855f5529bc04662f35f213a0682bd8d88d3ac037b3bd508b4147729ba9f",
        LAB_B3_RECORD,
    ),
    // B3 split cap 32768 2049..4096
    (
        "e790794bd1cb64948878b9e6dfa3d78f5900b692c8f8d39e545ddc883e32c83d",
        LAB_B3_RECORD,
    ),
    // B3 fused cap 8200 193..2048; fused cap 8200 4097..8192; fused cap 8200 8193..8200
    (
        "ed41a44ce8cdbe2da19dc109d5441cfb7a642fed44035cab7fb81efdf5118d6c",
        LAB_B3_RECORD,
    ),
    // B3 split cap 8200 2049..4096
    (
        "ed832016cc275409feabda52e89f93d71144816c423149fdd70e59089893f92f",
        LAB_B3_RECORD,
    ),
    // B3 split cap 32768 1..128
    (
        "f87b5a19a635110a95ecdf609b6a7721f55c4b7f8b3be54a0f7f1fc763ca98b2",
        LAB_B3_RECORD,
    ),
    // B3 split cap 8200 1..128
    (
        "fa65ddb9fef411381f850ec17c461c187355b4e28057a9de0ee79ef6ff1a177d",
        LAB_B3_RECORD,
    ),
];

/// sha256 of the lab pin record of the eight Q8 screen and route-real profiles.
#[cfg(feature = "lab")]
const LAB_PIN_RECORD: &str = "3e55f593fd3458e709540db5ec13f16cb9cf299614aa2e128ee63fde0c924c42";

/// sha256 of the pin record of the D(1) real-kernel chain profile.
#[cfg(feature = "lab")]
const LAB_CHAIN_RECORD: &str = "bea8d7d163fcf49acbceb86947d9f58ee16fdec13ce3f1d229937fa6f3cd0cc9";

/// sha256 of the B3 inventory record (`INVENTORY-v2`): the 24 distinct profile
/// digests of the exact-gfx1201 Q8 owned decode program, split and fused route
/// row, over the default-load caps 2053, 4100, 8200, 4096 and 32768.
#[cfg(feature = "lab")]
const LAB_B3_RECORD: &str = "025354d808b82f0cfe097d6dad6d5df8a760e7084b33ca3a353d1f24df3a8c1e";

fn compiled_mixed_profiles() -> Vec<(&'static str, &'static str)> {
    #[allow(unused_mut)]
    let mut all = PRODUCT_MIXED_PROFILES.to_vec();
    #[cfg(feature = "lab")]
    all.extend_from_slice(LAB_MIXED_PROFILES);
    all
}

/// Whether `candidate` (with `gaps` empty boundaries) may be admitted as an
/// approved mixed trace: pairwise-disjoint bindings, a digestible program
/// and a digest on `approved`. The error names the first gap as
/// `boundary {j}` (the decode route parses that token).
fn admit_mixed_profile(
    program: &KernelProgram,
    candidate: &Pm4Plan,
    gaps: &[usize],
    approved: &[(&str, &str)],
) -> Result<(), String> {
    let first = gaps[0];
    bindings_pairwise_disjoint(program).map_err(|e| format!("boundary {first} is empty: {e}"))?;
    let digest = mixed_profile_digest(program, candidate)
        .map_err(|e| format!("boundary {first} is empty: {e}"))?;
    if !approved.iter().any(|(d, _)| *d == digest) {
        return Err(format!(
            "boundary {first} has no dependency edge and mixed profile {digest} is not approved"
        ));
    }
    Ok(())
}

/// `candidate` is the `tier_d` comparator boundary by boundary, one segment,
/// and meets `trace`. `product` is the unrelaxed plan of the arch's product
/// table (the comparator itself where no row is relaxed).
fn full_dependent_trace(
    candidate: &Pm4Plan,
    tier_d: &Pm4Plan,
    product: &Pm4Plan,
    trace: TracePredicate,
) -> Result<(), String> {
    full_dependent_trace_with(candidate, tier_d, product, trace, false)
}

/// [`full_dependent_trace`], optionally admitting the isolated empty
/// boundaries of an approved mixed trace profile (`allow_gaps`, gfx1201
/// only; see [`check_empty_boundary`]). Without `allow_gaps` an empty
/// boundary refuses with "no dependency edge", as before.
fn full_dependent_trace_with(
    candidate: &Pm4Plan,
    tier_d: &Pm4Plan,
    product: &Pm4Plan,
    trace: TracePredicate,
    allow_gaps: bool,
) -> Result<(), String> {
    let n = tier_d.boundaries.len();
    if !candidate.is_single_segment(n) || !tier_d.is_single_segment(n) {
        return Err("not one PM4 segment".into());
    }
    if candidate.boundaries.len() != n || product.boundaries.len() != n {
        return Err("boundary count differs from the TierD plan".into());
    }
    for (j, (c, t)) in candidate
        .boundaries
        .iter()
        .zip(&tier_d.boundaries)
        .enumerate()
    {
        if c.visibility != t.visibility || c.edges != t.edges || c.split != t.split {
            return Err(format!("boundary {j} differs from the TierD plan"));
        }
        if j == 0 {
            continue;
        }
        let v = c.visibility;
        match trace {
            TracePredicate::RawEdgeEverywhere => {
                if !(v.wait_idle && v.acquire == Rung::InterNode) {
                    return Err(format!("boundary {j} is {v:?}, not WaitIdle + InterNode"));
                }
                if !c.edges.iter().any(|e| e.hazard == Hazard::Raw) {
                    return Err(format!("boundary {j} has no RAW edge"));
                }
            }
            TracePredicate::AnyEdgeKeepSystem => {
                let p = &product.boundaries[j];
                let derived_system = p.visibility.acquire == Rung::System
                    && !p.edges.iter().any(|e| e.hazard == Hazard::WarPreWriter);
                if derived_system && v.acquire != Rung::System {
                    return Err(format!("boundary {j} weakens a System the plan derives"));
                }
                if allow_gaps && c.edges.is_empty() {
                    check_empty_boundary(candidate, product, j)?;
                    continue;
                }
                if !(v.wait_idle && matches!(v.acquire, Rung::InterNode | Rung::System)) {
                    return Err(format!("boundary {j} is {v:?}, not WaitIdle + InterNode"));
                }
                if c.edges.is_empty() {
                    return Err(format!("boundary {j} has no dependency edge"));
                }
            }
        }
    }
    if candidate.segment_ops(&candidate.segments[0]) != tier_d.segment_ops(&tier_d.segments[0]) {
        return Err("op stream differs from the TierD plan".into());
    }
    Ok(())
}

/// The base64 SHA-256 of the trust-root key (`ssh-keygen -l`), pinned
/// independently of the compiled `allowed_signers` file.
const SIGNER_KEY_SHA256_B64: &str = "sO7Ea7CF6roq9V0WVEj72/XgAtBCKNOXwCNrEc+c+do";

/// `table` hashes to `pin` and `armored` is a valid SSHSIG over exactly
/// those bytes by the signer key whose fingerprint is `root`, in the
/// `railgun-g4` namespace.
fn verify_signed(
    table: &[u8],
    pin: &str,
    armored: &str,
    allowed: &str,
    root: &str,
) -> Result<(), String> {
    let digest = hex(&Sha256::digest(table));
    if digest != pin {
        return Err(format!("G4 table sha256 {digest} is not the pin {pin}"));
    }
    let signer_key = allowed_key(allowed)?;
    let fingerprint =
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(Sha256::digest(&signer_key));
    if fingerprint != root {
        return Err(format!(
            "allowed_signers key SHA256:{fingerprint} is not the trust root"
        ));
    }
    let sig = sshsig_blob(armored)?;
    let mut r = Reader(&sig);
    if r.take(6)? != b"SSHSIG" || r.u32()? != 1 {
        return Err("not an SSHSIG v1 signature".into());
    }
    let public = r.string()?;
    let namespace = r.string()?;
    let reserved = r.string()?;
    let hash = r.string()?;
    let signature = r.string()?;
    if public != signer_key.as_slice() {
        return Err(format!("G4 table signed by a key other than {PRINCIPAL}'s"));
    }
    if namespace != NAMESPACE.as_bytes() || hash != b"sha512" {
        return Err("G4 signature namespace or hash is not railgun-g4 / sha512".into());
    }
    let mut pk = Reader(public);
    if pk.string()? != b"ssh-ed25519" {
        return Err("G4 signer key is not ssh-ed25519".into());
    }
    let pk = pk.string()?;
    let mut s = Reader(signature);
    if s.string()? != b"ssh-ed25519" {
        return Err("G4 signature is not ssh-ed25519".into());
    }
    let s = s.string()?;
    let mut signed = b"SSHSIG".to_vec();
    for field in [
        NAMESPACE.as_bytes(),
        reserved,
        b"sha512",
        &Sha512::digest(table),
    ] {
        signed.extend_from_slice(&(field.len() as u32).to_be_bytes());
        signed.extend_from_slice(field);
    }
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, pk)
        .verify(&signed, s)
        .map_err(|_| "G4 table signature does not verify".to_owned())
}

/// The key blob `allowed_signers` grants [`PRINCIPAL`] for [`NAMESPACE`].
fn allowed_key(allowed: &str) -> Result<Vec<u8>, String> {
    let want_ns = format!("namespaces=\"{NAMESPACE}\"");
    for line in allowed.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if let [principal, options, "ssh-ed25519", key, ..] = f.as_slice() {
            if *principal == PRINCIPAL && *options == want_ns {
                return base64::engine::general_purpose::STANDARD
                    .decode(key)
                    .map_err(|e| format!("allowed_signers key: {e}"));
            }
        }
    }
    Err(format!(
        "allowed_signers has no {PRINCIPAL} {NAMESPACE} key"
    ))
}

fn sshsig_blob(armored: &str) -> Result<Vec<u8>, String> {
    let body: String = armored
        .lines()
        .filter(|l| !l.starts_with("-----"))
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(body)
        .map_err(|e| format!("SSHSIG armor: {e}"))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err("truncated SSHSIG".into());
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<&'a [u8], String> {
        let n = self.u32()? as usize;
        self.take(n)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{plan, RowPolicy};
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use serde_json::json;

    /// An SSHSIG (`railgun-g4`, sha512) over `data` by `key`, armored.
    fn sign(key: &Ed25519KeyPair, data: &[u8]) -> String {
        let string = |out: &mut Vec<u8>, s: &[u8]| {
            out.extend_from_slice(&(s.len() as u32).to_be_bytes());
            out.extend_from_slice(s);
        };
        let mut public = Vec::new();
        string(&mut public, b"ssh-ed25519");
        string(&mut public, key.public_key().as_ref());
        let mut signed = b"SSHSIG".to_vec();
        for f in [NAMESPACE.as_bytes(), b"", b"sha512", &Sha512::digest(data)] {
            string(&mut signed, f);
        }
        let mut sig = Vec::new();
        string(&mut sig, b"ssh-ed25519");
        string(&mut sig, key.sign(&signed).as_ref());
        let mut blob = b"SSHSIG".to_vec();
        blob.extend_from_slice(&1u32.to_be_bytes());
        for f in [&public[..], NAMESPACE.as_bytes(), b"", b"sha512", &sig] {
            string(&mut blob, f);
        }
        format!(
            "-----BEGIN SSH SIGNATURE-----\n{}\n-----END SSH SIGNATURE-----\n",
            base64::engine::general_purpose::STANDARD.encode(blob)
        )
    }

    struct Fixture {
        key: Ed25519KeyPair,
        allowed: String,
        root: String,
        stack: G4HostIdentity,
    }

    impl Fixture {
        fn new() -> Self {
            let rng = ring::rand::SystemRandom::new();
            let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
            let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
            let mut blob = Vec::new();
            for s in [&b"ssh-ed25519"[..], key.public_key().as_ref()] {
                blob.extend_from_slice(&(s.len() as u32).to_be_bytes());
                blob.extend_from_slice(s);
            }
            let b64 = base64::engine::general_purpose::STANDARD;
            let allowed = format!(
                "{PRINCIPAL} namespaces=\"{NAMESPACE}\" ssh-ed25519 {}\n",
                b64.encode(&blob)
            );
            let root =
                base64::engine::general_purpose::STANDARD_NO_PAD.encode(Sha256::digest(&blob));
            let mut stack = G4HostIdentity {
                arch: "gfx1100".into(),
                kfd_unique_id: "GPU-test".into(),
                ..Default::default()
            };
            stack.firmware.insert("mec".into(), "0x00000a78".into());
            Self {
                key,
                allowed,
                root,
                stack,
            }
        }

        /// One invocation per backing row: its control rung (stale) and its
        /// admitted rung (2^20, 0 stale), then the merged table.
        fn build(&self, edit: impl Fn(&mut Vec<Value>, &mut Value)) -> (Vec<u8>, Vec<Vec<u8>>) {
            let mut invs: Vec<Value> = BACKING
                .iter()
                .map(|(row, rung, control)| {
                    json!({"schema": "railgun.g4.receipt.v1",
                        "identity": {"arch": "gfx1100", "started_at": "t", "stack": self.stack},
                        "row": {"row": row, "rungs": [
                            {"rung": control, "trials": 245760, "stale_trials": 1000, "emits_dwords": []},
                            {"rung": rung, "trials": 1u64 << 20, "stale_trials": 0, "emits_dwords": ["c0004600", "00000407"]},
                        ]}})
                })
                .collect();
            let mut table = json!({});
            edit(&mut invs, &mut table);
            let bytes: Vec<Vec<u8>> = invs
                .iter()
                .map(|v| serde_json::to_vec(v).unwrap())
                .collect();
            let rows: Vec<Value> = invs
                .iter()
                .map(|v| json!({"row": v["row"]["row"], "weakest_safe_rung": null,
                    "trials": v["row"]["rungs"].as_array().unwrap().iter()
                        .map(|r| json!({"rung": r["rung"], "trials": r["trials"], "stale_trials": r["stale_trials"]}))
                        .collect::<Vec<_>>()}))
                .collect();
            let merged: Vec<Value> = invs
                .iter()
                .zip(&bytes)
                .map(|(v, b)| json!({"row": v["row"]["row"], "sha256": hex(&Sha256::digest(b))}))
                .collect();
            let mut doc = json!({"schema": "railgun.g4.cache_table.v1",
                "identity": {"arch": "gfx1100", "stack": self.stack}, "merged_from": merged, "rows": rows});
            if let Some(t) = table.as_object() {
                for (k, v) in t {
                    doc[k] = v.clone();
                }
            }
            (serde_json::to_vec(&doc).unwrap(), bytes)
        }

        fn check(&self, table: &[u8], invs: &[Vec<u8>]) -> Result<Authenticated, String> {
            let sig = sign(&self.key, table);
            let refs: Vec<&[u8]> = invs.iter().map(Vec::as_slice).collect();
            let pin = hex(&Sha256::digest(table));
            authenticate_rooted(table, &pin, &sig, &self.allowed, &refs, &self.root)
        }
    }

    #[test]
    fn a_signed_table_authenticates_with_per_invocation_evidence() {
        let f = Fixture::new();
        let (table, invs) = f.build(|_, _| {});
        let a = f.check(&table, &invs).unwrap();
        assert_eq!(a.evidence.len(), 5);
        assert!(a.evidence[0].contains(&hex(&Sha256::digest(&invs[0]))));
        assert_eq!(a.rung_dwords["wait_inter_node"], vec![0xc000_4600, 0x407]);
        assert_eq!(a.probed, f.stack);
    }

    #[test]
    fn authentication_refuses_every_broken_link() {
        let f = Fixture::new();
        let (table, invs) = f.build(|_, _| {});
        let refs: Vec<&[u8]> = invs.iter().map(Vec::as_slice).collect();
        let sig = sign(&f.key, &table);
        let pin = hex(&Sha256::digest(&table));
        let err = |r: Result<Authenticated, String>| r.unwrap_err();
        // Wrong pin, wrong trust root, the production root, a signature
        // over other bytes.
        assert!(err(authenticate_rooted(
            &table,
            &"0".repeat(64),
            &sig,
            &f.allowed,
            &refs,
            &f.root
        ))
        .contains("pin"));
        assert!(err(authenticate_rooted(
            &table, &pin, &sig, &f.allowed, &refs, "x"
        ))
        .contains("trust root"));
        assert!(err(authenticate(&table, &pin, &sig, &f.allowed, &refs)).contains("trust root"));
        let other = sign(&f.key, b"other bytes");
        assert!(err(authenticate_rooted(
            &table, &pin, &other, &f.allowed, &refs, &f.root
        ))
        .contains("does not verify"));
        // A missing invocation receipt.
        assert!(err(f.check(&table, &invs[1..])).contains("not pinned"));
        // No live-stack identity (the 2026-11-02 table's shape).
        let (t, i) = f.build(|_, t| t["identity"] = json!({"arch": "gfx1100"}));
        assert!(err(f.check(&t, &i)).contains("live-stack"));
        // An invocation under another stack (firmware).
        let (t, i) = f.build(|v, _| v[2]["identity"]["stack"]["firmware"]["mec"] = json!("0x1"));
        assert!(err(f.check(&t, &i)).contains("another stack"));
        // An admitted rung stale, short, or a control that did not fire.
        let (t, i) = f.build(|v, _| v[0]["row"]["rungs"][1]["stale_trials"] = json!(1));
        assert!(err(f.check(&t, &i)).contains("stale in"));
        let (t, i) = f.build(|v, _| v[3]["row"]["rungs"][1]["trials"] = json!(1000));
        assert!(err(f.check(&t, &i)).contains("stale in"));
        let (t, i) = f.build(|v, _| v[1]["row"]["rungs"][0]["stale_trials"] = json!(0));
        assert!(err(f.check(&t, &i)).contains("control"));
        // Table counts that are not the invocation's.
        let (mut t, i) = f.build(|_, _| {});
        let mut doc: Value = serde_json::from_slice(&t).unwrap();
        doc["rows"][0]["trials"][1]["trials"] = json!(1u64 << 21);
        t = serde_json::to_vec(&doc).unwrap();
        assert!(err(f.check(&t, &i)).contains("table counts"));
    }

    #[test]
    fn the_pinned_table_authenticates_and_its_stack_is_compared_in_full() {
        let auth = pinned_gfx1100().unwrap();
        assert_eq!(auth.evidence.len(), 5);
        let host = auth.probed.clone();
        assert!(!host.kfd_unique_id.is_empty());
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (fresh, attach) = attached_gfx1100(&bare, &host).unwrap();
        assert_eq!(attach.rows, 4);
        assert!(fresh.rows.iter().all(|r| r.g4_receipt.is_some()));
        assert!(bare.rows.iter().all(|r| r.g4_receipt.is_none()));
        let edits: [(&str, fn(&mut G4HostIdentity)); 6] = [
            ("kernel", |h| h.kernel.push('x')),
            ("amdgpu_module_version", |h| {
                h.amdgpu_module_version.push('x')
            }),
            ("kfd_unique_id", |h| h.kfd_unique_id.push('x')),
            ("bus", |h| h.bus = "0000:66:00.0".into()),
            ("firmware", |h| {
                h.firmware.insert("mec".into(), "0x1".into());
            }),
            ("queue_env", |h| {
                h.queue_env.insert("GPU_MAX_HW_QUEUES".into(), "1".into());
            }),
        ];
        for (field, edit) in edits {
            let mut other = host.clone();
            edit(&mut other);
            let e = attached_gfx1100(&bare, &other).unwrap_err();
            assert!(e.contains(field), "{field}: {e}");
        }
        // Not the gfx1100 table, or an already receipted one.
        assert!(attached_gfx1100(&CacheTable::for_arch("gfx1201").unwrap(), &host).is_err());
        assert!(attached_gfx1100(&fresh, &host).is_err());
    }

    fn program(launches: &[crate::kernel::LaunchRecord]) -> KernelProgram {
        crate::kernel::author("gfx1100", launches)
    }

    fn vram(_: &Binding) -> G4Backing {
        G4Backing::HipMallocDeviceLocal
    }

    /// n_k loads X_k stores X_{k+1}: RAW at every boundary.
    fn chain() -> KernelProgram {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let x = |k: u64| 0x7000_0000 + (k << 24);
        program(
            &(0..6)
                .map(|k| launch(&[(0, x(k)), (8, x(k + 1))], 16, two.clone()))
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn a_full_dependent_trace_attaches_and_equals_the_tier_d_plan() {
        let p = chain();
        let host = pinned_gfx1100().unwrap().probed;
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        let attach = attach.unwrap();
        // X_1..X_6 are written; X_0 is only read.
        assert_eq!((attach.rows, attach.domain_resources), (4, 6));
        let tier_d = plan(&p, &bare, RowPolicy::TierD);
        let ops = |p: &Pm4Plan| p.segment_ops(&p.segments[0]);
        assert_eq!(ops(&pl), ops(&tier_d));
        assert_eq!(pl.rows_used, tier_d.rows_used);
        // Positive control: the unreceipted strict plan differs.
        let strict = plan(&p, &bare, RowPolicy::UnreceiptedSystem);
        assert_ne!(ops(&strict), ops(&tier_d));
        // Another stack refuses and stays strict.
        let mut other = host.clone();
        other.kernel.push('x');
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &other, &vram);
        assert!(attach.is_err());
        assert_eq!(ops(&pl), ops(&strict));
    }

    #[test]
    fn a_resource_outside_local_vram_refuses_and_stays_strict() {
        let p = chain();
        let host = pinned_gfx1100().unwrap().probed;
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let gtt = |b: &Binding| {
            if b.base == 0x7300_0000 {
                G4Backing::Other("host-visible GTT".into())
            } else {
                G4Backing::HipMallocDeviceLocal
            }
        };
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &host, &gtt);
        assert!(attach.unwrap_err().contains("outside the G4 domain"));
        let strict = plan(&p, &bare, RowPolicy::UnreceiptedSystem);
        assert_eq!(
            pl.segment_ops(&pl.segments[0]),
            strict.segment_ops(&strict.segments[0])
        );
    }

    /// n0 loads A stores B; n1 loads B stores C (RAW); n2 stores A: its
    /// boundary is decided by WAR / the bare pre-writer wait, not RAW.
    #[test]
    fn a_plan_with_a_non_raw_boundary_refuses_and_stays_strict() {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let (a, b, c) = (0x7000_0000, 0x7100_0000, 0x7200_0000);
        let p = program(&[
            launch(&[(0, a), (8, b)], 16, two.clone()),
            launch(&[(0, b), (8, c)], 16, two),
            launch(&[(8, a)], 16, vec![ptr(8, &[VmemStore])]),
        ]);
        let host = pinned_gfx1100().unwrap().probed;
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        assert!(attach.unwrap_err().contains("refused"));
        let strict = plan(&p, &bare, RowPolicy::UnreceiptedSystem);
        assert_eq!(
            pl.segment_ops(&pl.segments[0]),
            strict.segment_ops(&strict.segments[0])
        );
    }

    // ---- per-target policy: the gfx1100 instance (X2) and gfx1201 ----

    fn program_for(arch: &str, launches: &[crate::kernel::LaunchRecord]) -> KernelProgram {
        crate::kernel::author(arch, launches)
    }

    /// n_k loads X_k stores X_{k+1}: RAW at every boundary.
    fn chain_for(arch: &str) -> KernelProgram {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let x = |k: u64| 0x7000_0000 + (k << 24);
        program_for(
            arch,
            &(0..6)
                .map(|k| launch(&[(0, x(k)), (8, x(k + 1))], 16, two.clone()))
                .collect::<Vec<_>>(),
        )
    }

    /// n0 loads A stores B; n1 stores A (WAR + WarPreWriter: n0 loaded A,
    /// no System since); n2 loads A (RAW on n1).
    fn war_pre_writer_for(arch: &str) -> KernelProgram {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let (a, b) = (0x7000_0000, 0x7100_0000);
        program_for(
            arch,
            &[
                launch(&[(0, a), (8, b)], 16, two),
                launch(&[(8, a)], 16, vec![ptr(8, &[VmemStore])]),
                launch(&[(0, a)], 16, vec![ptr(0, &[VmemLoad])]),
            ],
        )
    }

    fn gfx1201_host() -> G4HostIdentity {
        pinned_gfx1201().unwrap().probed
    }

    fn pre_writer_system_rows(p: &Pm4Plan) -> usize {
        p.boundaries
            .iter()
            .filter(|b| {
                b.visibility.acquire == Rung::System
                    && b.edges.iter().any(|e| e.hazard == Hazard::WarPreWriter)
            })
            .count()
    }

    #[test]
    fn the_gfx1100_policy_instance_is_unchanged() {
        // X2: pinned digest, the public `authenticate` and the policy path
        // agree, the attach result and its normalized trace are the same.
        assert_eq!(
            G4_GFX1100_SHA256,
            "da2cf3b480fed8cdc280f2719ceb62c7a565b48768a3b8723e48cc0a5a58ba1a"
        );
        assert_eq!(hex(&Sha256::digest(GFX1100_TABLE)), G4_GFX1100_SHA256);
        let pinned = pinned_gfx1100().unwrap();
        let public = authenticate(
            GFX1100_TABLE,
            G4_GFX1100_SHA256,
            GFX1100_SIG,
            ALLOWED_SIGNERS,
            GFX1100_INVOCATIONS,
        )
        .unwrap();
        assert_eq!(pinned.evidence, public.evidence);
        assert_eq!(pinned.rung_dwords, public.rung_dwords);
        assert_eq!(pinned.evidence.len(), 5);
        assert_eq!(pinned.rung_dwords["wait_inter_node"].last(), Some(&0x380));
        assert_eq!(
            pinned.rung_dwords.keys().collect::<Vec<_>>(),
            ["wait", "wait_inter_node"]
        );

        let p = chain_for("gfx1100");
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &pinned.probed, &vram);
        let attach = attach.unwrap();
        assert_eq!((attach.rows, attach.domain_resources), (4, 6));
        assert_eq!(attach.table_sha256, G4_GFX1100_SHA256);
        assert_eq!(attach.evidence, pinned.evidence);
        let tier_d = plan(&p, &bare, RowPolicy::TierD);
        // Normalized trace: every boundary's visibility, edges and split.
        let norm = |p: &Pm4Plan| {
            p.boundaries
                .iter()
                .map(|b| (b.visibility, b.edges.clone(), b.split))
                .collect::<Vec<_>>()
        };
        assert_eq!(norm(&pl), norm(&tier_d));
        assert_eq!(
            pl.segment_ops(&pl.segments[0]),
            tier_d.segment_ops(&tier_d.segments[0])
        );
        // The receipt strings name the gfx1100 directory and digest.
        let (fresh, _) = attached_gfx1100(&bare, &pinned.probed).unwrap();
        let prefix = format!("railgun/receipts/g4/gfx1100 sha256={G4_GFX1100_SHA256}: ");
        assert!(fresh
            .rows
            .iter()
            .all(|r| r.g4_receipt.as_deref().unwrap().starts_with(&prefix)));
        // The pre-writer policy is unchanged: the bare-wait row still
        // refuses a boundary with no RAW edge.
        let (_, attach) =
            plan_with_pinned_g4(&war_pre_writer_for("gfx1100"), &bare, &pinned.probed, &vram);
        assert!(attach.unwrap_err().contains("no RAW edge"));
        // gfx1100's policy never admits the gfx1201 host.
        assert!(attached_gfx1100(&bare, &gfx1201_host()).is_err());
    }

    #[test]
    fn the_pinned_gfx1201_table_authenticates() {
        let auth = pinned_gfx1201().unwrap();
        assert_eq!(auth.sha256, G4_GFX1201_SHA256);
        assert_eq!(hex(&Sha256::digest(GFX1201_TABLE)), G4_GFX1201_SHA256);
        // 6 backing rows + 5 System references + 3 planted faults.
        assert_eq!(auth.evidence.len(), 14);
        assert_eq!(auth.probed.arch, "gfx1201");
        assert_eq!(
            auth.rung_dwords["wait_inter_node"].last(),
            Some(&0x0001_0180)
        );
        assert_eq!(auth.rung_dwords["wait_system"].last(), Some(&0xc3b1));
        // The pinned root and signer are the gfx1100 ones (same railgun-g4 key).
        assert_eq!(GFX1201.root, GFX1100.root);
        assert_eq!(GFX1201_ALLOWED_SIGNERS, ALLOWED_SIGNERS);
        // Redacted: no local path in any compiled-in evidence.
        for bytes in std::iter::once(GFX1201_TABLE).chain(GFX1201_INVOCATIONS.iter().copied()) {
            let text = std::str::from_utf8(bytes).unwrap();
            assert!(!text.contains("/home/") && !text.contains("/mnt/"));
        }
        // The identity records exactly the policy's live-identity fields.
        let keys = |m: &BTreeMap<String, String>| m.keys().cloned().collect::<Vec<_>>();
        let sorted = |s: &[&str]| {
            let mut v = s.iter().map(|n| n.to_string()).collect::<Vec<_>>();
            v.sort();
            v
        };
        assert_eq!(keys(&auth.probed.firmware), sorted(GFX1201.live.firmware));
        assert_eq!(
            keys(&auth.probed.amdgpu_params),
            sorted(GFX1201.live.amdgpu_params)
        );
        assert_eq!(keys(&auth.probed.queue_env), sorted(GFX1201.live.queue_env));
        assert_eq!(auth.probed.firmware["mec2"], "absent");
        // Attach: a fresh clone, exactly four rows, writer-side row InterNode.
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (fresh, attach) = attached_gfx1201(&bare, &auth.probed).unwrap();
        assert_eq!(attach.rows, 4);
        assert!(fresh.rows.iter().all(|r| r.g4_receipt.is_some()));
        assert!(bare.rows.iter().all(|r| r.g4_receipt.is_none()));
        for h in [Hazard::Raw, Hazard::War, Hazard::Waw, Hazard::WarPreWriter] {
            let v = fresh.row(h).visibility;
            assert_eq!((v.wait_idle, v.acquire), (true, Rung::InterNode), "{h:?}");
        }
        // The product rows are untouched.
        assert_eq!(
            bare.row(Hazard::WarPreWriter).visibility.acquire,
            Rung::System
        );
        assert_eq!(
            CacheTable::for_arch("gfx1201")
                .unwrap()
                .row(Hazard::WarPreWriter)
                .visibility
                .acquire,
            Rung::System
        );
    }

    #[test]
    fn gfx1201_authentication_refuses_tampering_and_the_wrong_arch() {
        let (t, s, a) = (GFX1201_TABLE, GFX1201_SIG, GFX1201_ALLOWED_SIGNERS);
        let invs = GFX1201_INVOCATIONS;
        assert!(authenticate_with(&GFX1201, t, s, a, invs).is_ok());
        // A tampered table byte.
        let mut bad = t.to_vec();
        let mid = bad.len() / 2;
        bad[mid] ^= 1;
        let e = authenticate_with(&GFX1201, &bad, s, a, invs).unwrap_err();
        assert!(e.contains("pin"), "{e}");
        // A tampered signature.
        let mut sig = s.to_owned().into_bytes();
        let at = sig.iter().position(|b| *b == b'\n').unwrap() + 40;
        sig[at] = if sig[at] == b'A' { b'B' } else { b'A' };
        let sig = String::from_utf8(sig).unwrap();
        assert!(authenticate_with(&GFX1201, t, &sig, a, invs).is_err());
        // A different signer key.
        let other = Fixture::new();
        let e = authenticate_with(&GFX1201, t, s, &other.allowed, invs).unwrap_err();
        assert!(e.contains("trust root"), "{e}");
        // A tampered invocation: its sha256 is no longer the merged one.
        for k in 0..invs.len() {
            let mut bytes: Vec<Vec<u8>> = invs.iter().map(|b| b.to_vec()).collect();
            let at = bytes[k].len() / 2;
            bytes[k][at] ^= 1;
            let refs: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
            assert!(
                authenticate_with(&GFX1201, t, s, a, &refs).is_err(),
                "invocation {k}"
            );
        }
        // A missing invocation.
        let e = authenticate_with(&GFX1201, t, s, a, &invs[1..]).unwrap_err();
        assert!(e.contains("not pinned"), "{e}");
        // The wrong arch: gfx1100's policy refuses gfx1201's bytes and vice
        // versa; a policy of another arch refuses the table's arch; no
        // policy exists for another arch.
        let e = authenticate_with(&GFX1100, t, s, a, invs).unwrap_err();
        assert!(e.contains("pin"), "{e}");
        assert!(authenticate_with(
            &GFX1201,
            GFX1100_TABLE,
            GFX1100_SIG,
            ALLOWED_SIGNERS,
            GFX1100_INVOCATIONS
        )
        .is_err());
        let wrong = G4Policy {
            arch: "gfx1100",
            ..GFX1201.clone()
        };
        let e = authenticate_with(&wrong, t, s, a, invs).unwrap_err();
        assert!(e.contains("not gfx1100's"), "{e}");
        assert!(policy_for("gfx1200").is_none() && policy_for("gfx1151").is_none());
        // A packet that is not the pinned one refuses.
        let wrong_dwords = G4Policy {
            dwords: &[
                ("wait_inter_node", GFX1100_INTER_NODE),
                ("wait_system", GFX1201_SYSTEM),
            ],
            ..GFX1201.clone()
        };
        let e = authenticate_with(&wrong_dwords, t, s, a, invs).unwrap_err();
        assert!(e.contains("not the pinned one"), "{e}");
        // The attach refuses another arch's bare table.
        let host = gfx1201_host();
        for arch in ["gfx1100", "gfx1200"] {
            let table = CacheTable::for_arch(arch).unwrap();
            assert!(attached_gfx1201(&table, &host).is_err(), "{arch}");
        }
    }

    #[test]
    fn gfx1201_identity_drift_refuses_field_by_field() {
        let host = gfx1201_host();
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        assert!(attached_gfx1201(&bare, &host).is_ok());
        let mut edits: Vec<(&str, Box<dyn Fn(&mut G4HostIdentity)>)> = vec![
            ("arch", Box::new(|h| h.arch = "gfx1200".into())),
            ("kfd_unique_id", Box::new(|h| h.kfd_unique_id.push('x'))),
            ("bus", Box::new(|h| h.bus = "0000:66:00.0".into())),
            ("pci_device", Box::new(|h| h.pci_device.push('x'))),
            ("pci_revision", Box::new(|h| h.pci_revision.push('x'))),
            (
                "pci_subsystem_device",
                Box::new(|h| h.pci_subsystem_device.push('x')),
            ),
            ("kernel", Box::new(|h| h.kernel.push('x'))),
            (
                "amdgpu_module_version",
                Box::new(|h| h.amdgpu_module_version.push('x')),
            ),
            ("rocm_version", Box::new(|h| h.rocm_version.push('x'))),
        ];
        for name in FIRMWARE {
            edits.push((
                "firmware",
                Box::new(move |h| {
                    h.firmware.insert(name.into(), "0x1".into());
                }),
            ));
        }
        for name in AMDGPU_PARAMS {
            edits.push((
                "amdgpu_params",
                Box::new(move |h| {
                    h.amdgpu_params.insert(name.into(), "7".into());
                }),
            ));
        }
        for name in QUEUE_ENV {
            edits.push((
                "queue_env",
                Box::new(move |h| {
                    h.queue_env.insert(name.into(), "1".into());
                }),
            ));
        }
        // An unknown extra field is a refusal too, not a wildcard.
        edits.push((
            "firmware",
            Box::new(|h| {
                h.firmware.insert("sdma".into(), "0x1".into());
            }),
        ));
        // A missing field refuses.
        edits.push((
            "firmware",
            Box::new(|h| {
                h.firmware.remove("mes");
            }),
        ));
        for (field, edit) in &edits {
            let mut other = host.clone();
            edit(&mut other);
            let e = attached_gfx1201(&bare, &other).unwrap_err();
            assert!(e.contains(field), "{field}: {e}");
            let (pl, attach) = plan_with_pinned_g4(&chain_for("gfx1201"), &bare, &other, &vram);
            assert!(attach.is_err(), "{field}");
            assert_eq!(pre_writer_system_rows(&pl), 0);
            assert_eq!(pl.policy, RowPolicy::UnreceiptedSystem);
        }
        // mec2 is inapplicable only when absent: a present mec2 refuses.
        let mut other = host.clone();
        other.firmware.insert("mec2".into(), "0x0000a".into());
        let e = attached_gfx1201(&bare, &other).unwrap_err();
        assert!(e.contains("firmware"), "{e}");
        // The gfx1100 host never matches the gfx1201 table.
        let xtx = pinned_gfx1100().unwrap().probed;
        assert!(attached_gfx1201(&bare, &xtx).is_err());
    }

    #[test]
    fn a_partial_gfx1201_attach_refuses() {
        let auth = pinned_gfx1201().unwrap();
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let comparator = gfx1201_admission_table(&bare).unwrap();
        let (fresh, rows) = attach_fresh(&comparator, &auth.table, "s").unwrap();
        assert_eq!((rows, fresh.rows.len()), (4, 4));
        // One backing row missing: three rows attach, which refuses.
        for gone in ["raw_vmem", "raw_smem", "war", "waw", "war_pre_writer"] {
            let mut probe = auth.table.clone();
            probe.rows.retain(|r| r.row != gone);
            let e = attach_fresh(&comparator, &probe, "s").unwrap_err();
            assert!(e.contains("backs"), "{gone}: {e}");
        }
        // One backing row short of 2^20 trials at the table rung.
        let mut probe = auth.table.clone();
        for r in probe.rows.iter_mut().filter(|r| r.row == "war_pre_writer") {
            for t in r.trials.iter_mut().filter(|t| t.rung == "wait_inter_node") {
                t.trials = 1000;
            }
        }
        let e = attach_fresh(&comparator, &probe, "s").unwrap_err();
        assert!(e.contains("backs"), "{e}");
        // One stale trial at the table rung fails the whole attach.
        let mut probe = auth.table.clone();
        for r in probe.rows.iter_mut().filter(|r| r.row == "raw_smem") {
            for t in r.trials.iter_mut().filter(|t| t.rung == "wait_inter_node") {
                t.stale_trials = 1;
            }
        }
        let e = attach_fresh(&comparator, &probe, "s").unwrap_err();
        assert!(e.contains("stale"), "{e}");
        // A table for another arch.
        let mut probe = auth.table.clone();
        probe.identity.arch = "gfx1100".into();
        assert!(attach_fresh(&comparator, &probe, "s").is_err());
    }

    #[test]
    fn an_attached_gfx1201_plan_has_no_pre_writer_system_row_and_strict_does() {
        let p = war_pre_writer_for("gfx1201");
        let host = gfx1201_host();
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let strict = plan(&p, &bare, RowPolicy::UnreceiptedSystem);
        assert!(pre_writer_system_rows(&strict) > 0);
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        let attach = attach.unwrap();
        assert_eq!(attach.rows, 4);
        assert_eq!(attach.table_sha256, G4_GFX1201_SHA256);
        assert_eq!(pre_writer_system_rows(&pl), 0);
        // n1's boundary is a pre-writer boundary, now WaitIdle + InterNode.
        let b = &pl.boundaries[1];
        assert!(b.edges.iter().any(|e| e.hazard == Hazard::WarPreWriter));
        assert_eq!(
            (b.visibility.wait_idle, b.visibility.acquire),
            (true, Rung::InterNode)
        );
        for (j, b) in pl.boundaries.iter().enumerate().skip(1) {
            assert_eq!(b.visibility.acquire, Rung::InterNode, "boundary {j}");
            assert!(!b.edges.is_empty());
        }
        // It equals the TierD plan of the admission table, not the product's.
        let admission = gfx1201_admission_table(&bare).unwrap();
        let tier_d = plan(&p, &admission, RowPolicy::TierD);
        let ops = |p: &Pm4Plan| p.segment_ops(&p.segments[0]);
        assert_eq!(ops(&pl), ops(&tier_d));
        assert_ne!(ops(&pl), ops(&strict));
        // The product TierD plan keeps its pre-writer System.
        let product = plan(&p, &bare, RowPolicy::TierD);
        assert!(pre_writer_system_rows(&product) > 0);
        assert!(bare.rows.iter().all(|r| r.g4_receipt.is_none()));
    }

    #[test]
    fn a_full_dependent_gfx1201_trace_attaches_and_other_cases_stay_strict() {
        let p = chain_for("gfx1201");
        let host = gfx1201_host();
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        assert_eq!(attach.unwrap().domain_resources, 6);
        assert_eq!(pre_writer_system_rows(&pl), 0);
        // A resource outside device-local hipMalloc refuses and stays strict.
        let gtt = |b: &Binding| {
            if b.base == 0x7300_0000 {
                G4Backing::Other("host-visible GTT".into())
            } else {
                G4Backing::HipMallocDeviceLocal
            }
        };
        let strict = plan(&p, &bare, RowPolicy::UnreceiptedSystem);
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &host, &gtt);
        assert!(attach.unwrap_err().contains("outside the G4 domain"));
        assert_eq!(
            pl.segment_ops(&pl.segments[0]),
            strict.segment_ops(&strict.segments[0])
        );
        // Unknown arch: strict plan unchanged, no policy.
        let mut other = p.clone();
        other.arch = "gfx1200".into();
        let table = CacheTable::for_arch("gfx1200").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&other, &table, &host, &vram);
        assert!(attach.unwrap_err().contains("no pinned G4 policy"));
        let strict = plan(&other, &table, RowPolicy::UnreceiptedSystem);
        assert_eq!(
            pl.segment_ops(&pl.segments[0]),
            strict.segment_ops(&strict.segments[0])
        );
        // A caller-supplied non-product table is not an admission base.
        let mut forged = bare.clone();
        forged.rows[0].visibility.acquire = Rung::None;
        let (_, attach) = plan_with_pinned_g4(&p, &forged, &host, &vram);
        assert!(attach.unwrap_err().contains("product table"));
        let mut receipted = bare.clone();
        receipted.rows[0].g4_receipt = Some("x".into());
        let (_, attach) = plan_with_pinned_g4(&p, &receipted, &host, &vram);
        assert!(attach.is_err());
        // The arch of the table must be the program's.
        let (_, attach) = plan_with_pinned_g4(&chain_for("gfx1100"), &bare, &host, &vram);
        assert!(attach.unwrap_err().contains("not the program arch"));
    }

    #[test]
    fn the_gfx1201_trace_predicate_never_weakens_a_derived_system() {
        let p = war_pre_writer_for("gfx1201");
        let host = gfx1201_host();
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (cand, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        attach.unwrap();
        let any = TracePredicate::AnyEdgeKeepSystem;
        let product = plan(&p, &bare, RowPolicy::TierD);
        assert!(full_dependent_trace(&cand, &cand, &product, any).is_ok());
        // The product plan derives System at n1 for a RAW edge (not the
        // pre-writer row): an InterNode candidate there weakens it.
        let mut derived = product.clone();
        derived.boundaries[2].visibility.acquire = Rung::System;
        let e = full_dependent_trace(&cand, &cand, &derived, any).unwrap_err();
        assert!(e.contains("weakens a System"), "{e}");
        // Where the candidate keeps that System it is admitted.
        let mut kept = cand.clone();
        kept.boundaries[2].visibility.acquire = Rung::System;
        assert!(full_dependent_trace(&kept, &kept, &derived, any).is_ok());
        // A boundary with no dependency edge, or without a wait, refuses.
        let mut no_edges = cand.clone();
        no_edges.boundaries[2].edges.clear();
        let e = full_dependent_trace(&no_edges, &no_edges, &product, any).unwrap_err();
        assert!(e.contains("no dependency edge"), "{e}");
        let mut weak = cand.clone();
        weak.boundaries[2].visibility.wait_idle = false;
        assert!(full_dependent_trace(&weak, &weak, &product, any).is_err());
        let mut none = cand.clone();
        none.boundaries[2].visibility.acquire = Rung::None;
        assert!(full_dependent_trace(&none, &none, &product, any).is_err());
        // The candidate must equal its comparator.
        let e = full_dependent_trace(&cand, &product, &product, any).unwrap_err();
        assert!(e.contains("differs from the TierD plan"), "{e}");
    }

    #[test]
    fn only_a_verified_attach_carries_an_admission_and_the_floor_is_rederived() {
        let p = war_pre_writer_for("gfx1201");
        let host = gfx1201_host();
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (attached, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        attach.unwrap();
        let w = attached.g4_admission.clone().unwrap();
        assert_eq!((w.arch(), w.table_sha256()), ("gfx1201", G4_GFX1201_SHA256));
        // Every refusal path returns the strict plan with no admission.
        let mut other = host.clone();
        other.kernel.push('x');
        let (strict, attach) = plan_with_pinned_g4(&p, &bare, &other, &vram);
        assert!(attach.is_err() && strict.g4_admission.is_none());
        let gtt = |_: &Binding| G4Backing::Other("host-visible GTT".into());
        let (strict, attach) = plan_with_pinned_g4(&p, &bare, &host, &gtt);
        assert!(attach.is_err() && strict.g4_admission.is_none());
        let (strict, attach) = plan_with_pinned_g4(&chain_for("gfx1100"), &bare, &host, &vram);
        assert!(attach.is_err() && strict.g4_admission.is_none());
        // A plan without an admission has no special floor.
        assert!(admission_floor_table(&p, &strict).unwrap().is_none());
        // The floor is the policy's admission table, derived from the product.
        let floor = admission_floor_table(&p, &attached).unwrap().unwrap();
        let admission = gfx1201_admission_table(&bare).unwrap();
        assert_eq!(floor.arch, "gfx1201");
        for (a, b) in floor.rows.iter().zip(&admission.rows) {
            assert_eq!((a.hazard, a.visibility), (b.hazard, b.visibility));
            assert!(a.g4_receipt.is_none());
        }
        assert_eq!(
            floor.row(Hazard::WarPreWriter).visibility.acquire,
            Rung::InterNode
        );
        // The witness is bound to its program, arch and table.
        let mut moved = p.clone();
        moved.resources[0].base += 0x1000;
        assert!(admission_floor_table(&moved, &attached)
            .unwrap_err()
            .contains("another program"));
        let mut other_effect = p.clone();
        other_effect.nodes[2].effects[0].classes = vec![crate::kernel::MemClass::VmemStore];
        assert!(admission_floor_table(&other_effect, &attached).is_err());
        let mut renamed = p.clone();
        renamed.nodes[0].symbol.push('x');
        assert!(admission_floor_table(&renamed, &attached).is_err());
        let mut arch = attached.clone();
        arch.g4_admission.as_mut().unwrap().arch = "gfx1100".into();
        assert!(admission_floor_table(&p, &arch).is_err());
        let mut sha = attached.clone();
        sha.g4_admission.as_mut().unwrap().table_sha256 = G4_GFX1100_SHA256.into();
        assert!(admission_floor_table(&p, &sha)
            .unwrap_err()
            .contains("another table"));
        let mut gfx1100 = p.clone();
        gfx1100.arch = "gfx1100".into();
        assert!(admission_floor_table(&gfx1100, &attached).is_err());
        let mut unknown = p.clone();
        unknown.arch = "gfx1151".into();
        assert!(admission_floor_table(&unknown, &attached).is_err());
    }

    #[test]
    fn the_gfx1100_admission_floor_is_the_product_table() {
        let p = chain_for("gfx1100");
        let host = pinned_gfx1100().unwrap().probed;
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (attached, attach) = plan_with_pinned_g4(&p, &bare, &host, &vram);
        attach.unwrap();
        assert!(attached.g4_admission.is_some());
        let floor = admission_floor_table(&p, &attached).unwrap().unwrap();
        assert_eq!(floor.arch, "gfx1100");
        assert_eq!(floor.rows.len(), bare.rows.len());
        for (a, b) in floor.rows.iter().zip(&bare.rows) {
            assert_eq!((a.hazard, a.visibility), (b.hazard, b.visibility));
            assert!(a.g4_receipt.is_none());
        }
    }

    // ---- edge-free boundary (mixed trace) ----

    const REC: &str = "test-qualification-record";

    /// `n` independent stores to distinct resources, then one load of all.
    fn gap_program_n(arch: &str, n: usize) -> KernelProgram {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let x = |k: u64| 0x7000_0000 + (k << 24);
        let mut launches: Vec<_> = (0..n as u64)
            .map(|k| launch(&[(8, x(k))], 16, vec![ptr(8, &[VmemStore])]))
            .collect();
        let reads: Vec<(u32, u64)> = (0..n as u64).map(|k| (8 * k as u32, x(k))).collect();
        let args = reads
            .iter()
            .map(|&(o, _)| ptr(o, &[VmemLoad]))
            .collect::<Vec<_>>();
        launches.push(launch(&reads, 8 * n as u32, args));
        program_for(arch, &launches)
    }

    /// write K; write V; read K, V.
    fn gap_program(arch: &str) -> KernelProgram {
        gap_program_n(arch, 2)
    }

    fn admission_plans(p: &KernelProgram) -> (Pm4Plan, Pm4Plan) {
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let admission = gfx1201_admission_table(&bare).unwrap();
        (
            plan(p, &admission, RowPolicy::TierD),
            plan(p, &bare, RowPolicy::TierD),
        )
    }

    fn profile_of(p: &KernelProgram) -> String {
        mixed_profile_digest(p, &admission_plans(p).0).unwrap()
    }

    fn attach_with(
        p: &KernelProgram,
        approved: &[(&str, &str)],
    ) -> (Pm4Plan, Result<G4Attach, String>) {
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        plan_with_pinned_g4_profiles(p, &bare, &gfx1201_host(), &vram, approved)
    }

    fn admit_err(p: &KernelProgram, approved: &[(&str, &str)]) -> String {
        let (tier_d, _) = admission_plans(p);
        admit_mixed_profile(p, &tier_d, &empty_boundaries(&tier_d), approved).unwrap_err()
    }

    #[test]
    fn an_approved_gap_between_two_writers_attaches_and_an_unapproved_one_does_not() {
        let p = gap_program("gfx1201");
        let digest = profile_of(&p);
        let approved = [(digest.as_str(), REC)];
        let (pl, attach) = attach_with(&p, &approved);
        assert_eq!(attach.unwrap().rows, 4);
        assert!(pl.g4_admission.is_some());
        let b = &pl.boundaries;
        assert!(b[1].edges.is_empty() && !b[1].split);
        assert_eq!(b[1].visibility, Visibility::default());
        // Both producers reach the reader as RAW; the fence covers them.
        let mut producers: Vec<_> = b[2]
            .edges
            .iter()
            .filter(|e| e.hazard == Hazard::Raw)
            .map(|e| e.producer)
            .collect();
        producers.sort_unstable();
        assert_eq!(producers, [0, 1]);
        assert_eq!(
            (b[2].visibility.wait_idle, b[2].visibility.acquire),
            (true, Rung::InterNode)
        );
        // It is the TierD plan of the admission table and the floor holds.
        let (tier_d, _) = admission_plans(&p);
        let ops = |p: &Pm4Plan| p.segment_ops(&p.segments[0]);
        assert_eq!(ops(&pl), ops(&tier_d));
        let floor = admission_floor_table(&p, &pl).unwrap().unwrap();
        crate::planguard::check_plan_floor(&p, &pl, &floor).unwrap();
        // Unapproved: strict, no witness, the old verbatim refusal (which
        // keeps the `boundary {j}` token); the reason is the profile.
        let (strict, attach) = attach_with(&p, &[]);
        let e = attach.unwrap_err();
        assert!(
            e.starts_with("G4 attach refused: boundary 1 is Visibility")
                && e.ends_with("not WaitIdle + InterNode"),
            "{e}"
        );
        assert!(strict.g4_admission.is_none());
        assert!(admit_err(&p, &[]).contains("not approved"));
        // The compiled list is empty for product and lab alike at this point.
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (_, attach) = plan_with_pinned_g4(&p, &bare, &gfx1201_host(), &vram);
        assert!(attach.unwrap_err().contains("boundary 1"));
        assert!(PRODUCT_MIXED_PROFILES.is_empty());
    }

    #[test]
    fn the_gap_program_under_gfx1100_and_gfx1200_is_refused() {
        let p = gap_program("gfx1201");
        let digest = profile_of(&p);
        let approved = [(digest.as_str(), REC)];
        let (_, attach) = plan_with_pinned_g4_profiles(
            &gap_program("gfx1100"),
            &CacheTable::for_arch("gfx1100").unwrap(),
            &pinned_gfx1100().unwrap().probed,
            &vram,
            &approved,
        );
        assert!(attach.unwrap_err().contains("refused"));
        let mut other = p.clone();
        other.arch = "gfx1200".into();
        let (pl, attach) = plan_with_pinned_g4_profiles(
            &other,
            &CacheTable::for_arch("gfx1200").unwrap(),
            &gfx1201_host(),
            &vram,
            &approved,
        );
        assert!(attach.unwrap_err().contains("no pinned G4 policy"));
        assert!(pl.g4_admission.is_none());
    }

    #[test]
    fn overlapping_bindings_refuse_at_a_gap_but_a_fenced_program_still_attaches() {
        let p = gap_program("gfx1201");
        let digest = profile_of(&p);
        let approved = [(digest.as_str(), REC)];
        attach_with(&p, &approved).1.unwrap();
        // One byte of overlap between two bindings; the digest excludes sizes.
        let mut overlap = p.clone();
        let gap = overlap.resources[1].base - overlap.resources[0].base;
        overlap.resources[0].bytes = gap + 1;
        assert_eq!(profile_of(&overlap), digest);
        let (strict, attach) = attach_with(&overlap, &approved);
        // The refusal at the public entry is the old verbatim one.
        assert!(attach.unwrap_err().contains("not WaitIdle + InterNode"));
        assert!(strict.g4_admission.is_none());
        let e = admit_err(&overlap, &approved);
        assert!(e.contains("boundary 1") && e.contains("overlap"), "{e}");
        // Zero-length and overflowing bindings refuse too.
        let mut empty = p.clone();
        empty.resources[0].bytes = 0;
        assert!(admit_err(&empty, &approved).contains("empty"));
        assert!(attach_with(&empty, &approved).1.is_err());
        let mut wrap = p.clone();
        wrap.resources[0].base = u64::MAX - 8;
        assert!(admit_err(&wrap, &approved).contains("overflows"));
        assert!(attach_with(&wrap, &approved).1.is_err());
        // The same overlap with every boundary fenced is the old path.
        let mut fenced = chain_for("gfx1201");
        let gap = fenced.resources[1].base - fenced.resources[0].base;
        fenced.resources[0].bytes = gap + 1;
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (_, attach) = plan_with_pinned_g4_profiles(&fenced, &bare, &gfx1201_host(), &vram, &[]);
        attach.unwrap();
    }

    #[test]
    fn three_mutually_independent_dispatches_in_a_row_refuse() {
        let p = gap_program_n("gfx1201", 3);
        let (tier_d, _) = admission_plans(&p);
        assert_eq!(empty_boundaries(&tier_d), [1, 2]);
        let digest = profile_of(&p);
        let (strict, attach) = attach_with(&p, &[(digest.as_str(), REC)]);
        let e = attach.unwrap_err();
        assert!(e.contains("no wait and acquire"), "{e}");
        assert!(strict.g4_admission.is_none());
    }

    #[test]
    fn the_profile_digest_binds_nodes_and_refuses_what_it_cannot_describe() {
        let p = gap_program("gfx1201");
        let digest = profile_of(&p);
        assert_eq!(profile_of(&p.clone()), digest);
        // Per-load facts are not in it: shifted bases, resized bindings.
        let mut moved = p.clone();
        for b in &mut moved.resources {
            b.base += 0x10_0000_0000;
            b.bytes += 0x1000;
        }
        assert_eq!(profile_of(&moved), digest);
        let approved = [(digest.as_str(), REC)];
        // One node's artifact digest changed: another profile, refused.
        let mut art = p.clone();
        art.nodes[1]
            .kref
            .as_mut()
            .unwrap()
            .artifact_sha256
            .push('x');
        assert_ne!(profile_of(&art), digest);
        assert!(attach_with(&art, &approved)
            .1
            .unwrap_err()
            .contains("not WaitIdle + InterNode"));
        assert!(admit_err(&art, &approved).contains("not approved"));
        for edit in [
            |k: &mut crate::kernel::KernelRef| k.kd_sha256.push('x'),
            |k: &mut crate::kernel::KernelRef| k.receipt_sha256.push('x'),
        ] {
            let mut q = p.clone();
            edit(q.nodes[0].kref.as_mut().unwrap());
            assert_ne!(profile_of(&q), digest);
        }
        let mut grid = p.clone();
        grid.nodes[0].grid[0] += 1;
        assert_ne!(profile_of(&grid), digest);
        let mut lds = p.clone();
        lds.nodes[0].dynamic_lds += 16;
        assert_ne!(profile_of(&lds), digest);
        let mut sym = p.clone();
        sym.nodes[0].symbol.push('x');
        assert_ne!(profile_of(&sym), digest);
        // What it refuses rather than digests.
        let (plan0, _) = admission_plans(&p);
        let mut no_kref = p.clone();
        no_kref.nodes[1].kref = None;
        assert!(mixed_profile_digest(&no_kref, &plan0)
            .unwrap_err()
            .contains("kernel reference"));
        let mut atomic = p.clone();
        atomic.nodes[0].effects[0].classes = vec![crate::kernel::MemClass::AtomicCommutative];
        assert!(mixed_profile_digest(&atomic, &plan0)
            .unwrap_err()
            .contains("atomic"));
        let mut atomic_ops = p.clone();
        atomic_ops.nodes[0].atomic_ops = vec![(8, vec!["swap".into()])];
        assert!(mixed_profile_digest(&atomic_ops, &plan0).is_err());
        let mut group = p.clone();
        group.groups.push(crate::coresident::CoResidentGroup {
            nodes: 0..2,
            ordering: crate::coresident::GroupOrdering::none(),
        });
        assert!(mixed_profile_digest(&group, &plan0)
            .unwrap_err()
            .contains("group"));
        for lowering in [
            crate::kernel::CondLowering::KernelGuard,
            crate::kernel::CondLowering::CpSkip,
        ] {
            let mut cond = p.clone();
            cond.conditionals.push(crate::kernel::Conditional {
                flag: crate::ResourceId(0),
                body: 0..1,
                lowering,
            });
            assert!(mixed_profile_digest(&cond, &plan0)
                .unwrap_err()
                .contains("conditional"));
        }
    }

    #[test]
    fn every_malformed_empty_boundary_is_refused_at_its_named_predicate() {
        let p = gap_program("gfx1201");
        let (tier_d, product) = admission_plans(&p);
        let any = TracePredicate::AnyEdgeKeepSystem;
        let run =
            |c: &Pm4Plan, t: &Pm4Plan, pr: &Pm4Plan| full_dependent_trace_with(c, t, pr, any, true);
        run(&tier_d, &tier_d, &product).unwrap();
        // Without the mixed grant the gap is the old refusal.
        assert!(full_dependent_trace(&tier_d, &tier_d, &product, any).is_err());
        let mutate = |f: &dyn Fn(&mut Pm4Plan)| {
            let mut m = tier_d.clone();
            f(&mut m);
            m
        };
        // Empty + wait, acquire only, pre_writer only, internal split.
        let bad: [(&str, Pm4Plan); 4] = [
            (
                "wait",
                mutate(&|m| m.boundaries[1].visibility.wait_idle = true),
            ),
            (
                "acquire",
                mutate(&|m| m.boundaries[1].visibility.acquire = Rung::InterNode),
            ),
            (
                "pre_writer",
                mutate(&|m| m.boundaries[1].visibility.pre_writer = true),
            ),
            ("split", mutate(&|m| m.boundaries[1].split = true)),
        ];
        for (what, m) in &bad {
            let e = run(m, m, &product).unwrap_err();
            assert!(e.contains("boundary 1"), "{what}: {e}");
        }
        // The product plan must see no cut either.
        for f in [
            (&|m: &mut Pm4Plan| m.boundaries[1].visibility.wait_idle = true)
                as &dyn Fn(&mut Pm4Plan),
            &|m| m.boundaries[1].visibility.pre_writer = true,
            &|m| m.boundaries[1].edges = m.boundaries[2].edges.clone(),
        ] {
            let mut pr = product.clone();
            f(&mut pr);
            let e = run(&tier_d, &tier_d, &pr).unwrap_err();
            assert!(e.contains("product plan"), "{e}");
        }
        // Neighbours of the gap must carry a wait and an acquire.
        for f in [
            (&|m: &mut Pm4Plan| m.boundaries[2].visibility.wait_idle = false)
                as &dyn Fn(&mut Pm4Plan),
            &|m| m.boundaries[2].visibility.acquire = Rung::None,
        ] {
            let m = mutate(f);
            let e = run(&m, &m, &product).unwrap_err();
            assert!(e.contains("carries no wait and acquire"), "{e}");
        }
        // A candidate-only erased edge, or a nonempty edge with default
        // visibility, is not the comparator / not WaitIdle + InterNode.
        let erased = mutate(&|m| m.boundaries[2].edges.clear());
        assert!(run(&erased, &tier_d, &product)
            .unwrap_err()
            .contains("differs from the TierD plan"));
        let defaulted = mutate(&|m| m.boundaries[2].visibility = Visibility::default());
        assert!(run(&defaulted, &defaulted, &product).is_err());
        // A forged identical empty (c, t) at a RAW boundary is not evidence:
        // the product plan has the edges and the neighbour is a gap.
        let forged = mutate(&|m| {
            m.boundaries[2].edges.clear();
            m.boundaries[2].visibility = Visibility::default();
        });
        assert!(run(&forged, &forged, &product).is_err());
        // The lowerer floor re-derives the RAW edges the forgery dropped.
        let (attached, attach) = attach_with(&p, &[(profile_of(&p).as_str(), REC)]);
        attach.unwrap();
        let floor = admission_floor_table(&p, &attached).unwrap().unwrap();
        let mut stripped = attached.clone();
        stripped.boundaries[2].edges.clear();
        stripped.boundaries[2].visibility = Visibility::default();
        assert!(crate::planguard::check_plan_floor(&p, &stripped, &floor).is_err());
        // A bare wait (no acquire) at the reader does not publish either.
        let mut bare_wait = attached.clone();
        bare_wait.boundaries[2].visibility.acquire = Rung::None;
        assert!(crate::planguard::check_plan_floor(&p, &bare_wait, &floor).is_err());
    }

    #[test]
    fn the_compiled_profile_list_is_empty_for_product_and_pinned_only_under_lab() {
        assert!(PRODUCT_MIXED_PROFILES.is_empty());
        let all = compiled_mixed_profiles();
        #[cfg(not(feature = "lab"))]
        assert!(all.is_empty());
        #[cfg(feature = "lab")]
        {
            assert_eq!(all.len(), 9 + 24);
            let is_sha = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
            let mut seen = BTreeSet::new();
            for (digest, record) in &all {
                assert!(is_sha(digest) && is_sha(record));
                assert!(seen.insert(*digest), "duplicate profile {digest}");
            }
        }
    }
}
