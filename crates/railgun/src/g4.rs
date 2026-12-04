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
//!
//! The above is `ExactOrigin`: the live stack equals the probed one field by
//! field. When it refuses, [`plan_with_redline_parity`] (`RedlineParity`) is
//! evaluated: exact arch, PCI device and revision of a pinned table, a joined
//! device, VRAM placement observed, no veto memo, Redline's retained PM4 the
//! active fallback, and a pinned parity census ([`crate::parity`]) of the
//! SERVED plan against shipped Redline. Kernel, driver build, ROCm, firmware,
//! serial, bus and subsystem are recorded in the attach and not compared.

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

/// Which authority admitted an attach.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum AttachAuthority {
    /// The exact probed instance: the live stack equals the table's identity field by field.
    ExactOrigin,
    /// Redline parity: the exact arch and PCI device/revision of a pinned table, a joined device, VRAM
    /// placement, and a pinned parity census of the served plan against shipped Redline.
    RedlineParity,
}

impl AttachAuthority {
    /// The name an attach diagnostic reports (`RedlineParity`, never a signer).
    pub fn name(self) -> &'static str {
        match self {
            Self::ExactOrigin => "ExactOrigin",
            Self::RedlineParity => "RedlineParity",
        }
    }
}

/// What a verified attach admitted.
#[derive(Clone, Debug, Serialize)]
pub struct G4Attach {
    pub table_sha256: String,
    pub signer: String,
    pub rows: usize,
    /// The live stack the attach was made on: kernel, amdgpu build, ROCm, firmware, serial (KFD unique id),
    /// bus and subsystem. Compared under `ExactOrigin`; only RECORDED under `RedlineParity`.
    pub host: G4HostIdentity,
    /// Per backing probe row: rung, trials, stale, the invocation receipt
    /// (sha256, start) that ran it, and its discriminating control.
    pub evidence: Vec<String>,
    /// `rung -> normalized packet dwords` the probe ran.
    pub rung_dwords: BTreeMap<String, Vec<u32>>,
    /// Mutable hazard resources bound to `HipMallocDeviceLocal`.
    pub domain_resources: usize,
    /// The authority that admitted this attach.
    pub authority: AttachAuthority,
    /// Set exactly when `authority` is `RedlineParity`.
    pub parity: Option<ParityAttach>,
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
        authority: AttachAuthority::ExactOrigin,
        parity: None,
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
pub fn program_binding_digest(program: &KernelProgram) -> String {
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

// ====================================================================== RedlineParity
//
// The third admission authority (G4-PORTABLE-VERDICT section 4), evaluated only AFTER `ExactOrigin`
// ([`plan_with_pinned_g4`]) refused. It is not a probe result: it admits a served plan whose every boundary
// is at least as strong as what shipped Redline's retained PM4 emits for the same hazard on the same
// silicon class, because the fallback an owned refusal protects already trusts those same packets on the
// same unprobed card. Nothing in it is caller-supplied except host facts it cannot forge a pass with: a
// wrong fact can only refuse.

/// Whether `ExactOrigin`'s writer-side row relaxation (`WarPreWriter` at `WaitIdle + InterNode` where the
/// product table says `System`) may stand against Redline off the origin card.
///
/// `OriginOnly` (the default): every boundary is held to Redline's word, including the writer-side
/// boundaries; where the plan is weaker than Redline there the parity census refuses. `Relaxed` exempts
/// exactly the boundaries the unrelaxed product plan derives `System` for through the writer-side row alone
/// (it is for the A/C/E cross-card result of `war_pre_writer` and `pw_motif`; nothing sets it today).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WriterRowOffOrigin {
    #[default]
    OriginOnly,
    Relaxed,
}

/// What a served plan does at the four owned-only hazard classes ([`crate::parity::OwnedOnlyClass`]): the
/// boundaries where Redline fences with the same rung but runs different kernels.
///
/// The default is `InterNodeByArgument`, which admits only while the binding conditions of the SMEM verdict
/// (section 5) are CHECKED IN CODE, per attach, by
/// [`check_scalar_argument`]: C1 the pinned InterNode word carries bits 7 and 8 (and 9 on gfx1100), never the
/// `0x300` VMEM-only rung, and every owned-only boundary is a `WaitIdle` + acquire boundary with a RAW edge;
/// C2 exact gfx1100 / gfx1201; C3 every resource of the four pairs is among the observed-in-VRAM hazard
/// resources; C4 Redline's retained PM4 is the live fallback; C5 the nodes of the pairs are bound by the
/// census digest (a code-object digest each).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum OwnedOnlyClassPolicy {
    /// Refuse the attach, naming the first such boundary.
    Refuse,
    /// Serve the plan with `WaitIdle + System` at every such boundary (stronger than the census plan; the
    /// census digest is taken over the plan before this strengthening).
    SystemBarrier,
    /// Serve `WaitIdle + InterNode` at those boundaries as the census plan has it, on the argument that the
    /// scalar-cache invalidate of the pinned word covers them (the default), after
    /// [`check_scalar_argument`] holds. Recorded in the attach.
    #[default]
    InterNodeByArgument,
}

/// The typed policy knobs of `RedlineParity`. `Default` is the conservative writer-side setting and the
/// scalar-argument owned-only setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParityPolicy {
    pub writer_row: WriterRowOffOrigin,
    pub owned_only: OwnedOnlyClassPolicy,
}

/// Whether shipped Redline's retained PM4 is the active fallback on this host. Owned decode is a speedup
/// over Redline; where Redline is refused or forced to eager, the speedup protects nothing and is refused too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RedlineFallback {
    Active,
    Refused(String),
}

/// Where a hazard resource was OBSERVED to live (not where its allocation API says it should).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObservedPlacement {
    Vram,
    /// Observed outside VRAM (host/GTT, demoted, another device).
    NotVram(String),
    /// The observation could not be made: refuses, never assumed.
    Unobserved(String),
}

/// One GPU node of the KFD topology (the node a ROCr agent is built from).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KfdGpuNode {
    pub node: u32,
    pub domain: u32,
    /// `bus << 8 | device << 3 | function`.
    pub location_id: u32,
    pub unique_id: u64,
}

/// What the device join reads: the HIP device's PCI address, the PCI device's `unique_id`, and every GPU
/// node of the KFD topology.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceJoinFacts {
    pub hip_bdf: String,
    pub pci_unique_id: Option<u64>,
    pub kfd_nodes: Vec<KfdGpuNode>,
}

fn parse_bdf(bdf: &str) -> Result<(u32, u32), String> {
    // `dddd:bb:dd.f`: (domain, location_id)
    let bad = || format!("PCI address {bdf:?} is not dddd:bb:dd.f");
    let (domain, rest) = bdf.split_once(':').ok_or_else(bad)?;
    let (bus, devfn) = rest.split_once(':').ok_or_else(bad)?;
    let (dev, func) = devfn.split_once('.').ok_or_else(bad)?;
    let hex = |s: &str| u32::from_str_radix(s, 16).map_err(|_| bad());
    let (domain, bus, dev, func) = (hex(domain)?, hex(bus)?, hex(dev)?, hex(func)?);
    if bus > 0xff || dev > 0x1f || func > 0x7 {
        return Err(bad());
    }
    Ok((domain, bus << 8 | dev << 3 | func))
}

/// One KFD topology `properties` file as a GPU node, `None` for a CPU node (no SIMDs).
fn parse_kfd_properties(node: u32, text: &str) -> Option<KfdGpuNode> {
    let get = |key: &str| {
        text.lines().find_map(|l| {
            let (k, v) = l.split_once(char::is_whitespace)?;
            (k == key).then(|| v.trim().parse::<u64>().ok())?
        })
    };
    if get("simd_count")? == 0 {
        return None;
    }
    Some(KfdGpuNode {
        node,
        domain: u32::try_from(get("domain")?).ok()?,
        location_id: u32::try_from(get("location_id")?).ok()?,
        unique_id: get("unique_id")?,
    })
}

impl DeviceJoinFacts {
    /// Read the join facts of the HIP device at PCI address `hip_bdf` (`dddd:bb:dd.f`) from sysfs.
    pub fn read_live(hip_bdf: &str) -> Result<Self, String> {
        let pci_unique_id =
            std::fs::read_to_string(format!("/sys/bus/pci/devices/{hip_bdf}/unique_id"))
                .ok()
                .and_then(|s| u64::from_str_radix(s.trim(), 16).ok());
        let dir = "/sys/class/kfd/kfd/topology/nodes";
        let entries = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?;
        let mut kfd_nodes = Vec::new();
        for e in entries.flatten() {
            let Some(node) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else {
                continue;
            };
            let props = std::fs::read_to_string(e.path().join("properties"))
                .map_err(|e| format!("KFD node {node} properties: {e}"))?;
            kfd_nodes.extend(parse_kfd_properties(node, &props));
        }
        kfd_nodes.sort_by_key(|n| n.node);
        Ok(Self {
            hip_bdf: hip_bdf.to_owned(),
            pci_unique_id,
            kfd_nodes,
        })
    }
}

/// The device join: the HIP device's PCI address resolves to exactly one KFD GPU node, the node ROCr builds
/// its one agent from (ROCr reports the agent's domain and BDF from that node's `domain` / `location_id`;
/// `redline-rocr` exposes the agent's PCI address but not its unique id, so the agent leg is the KFD node
/// ROCr itself enumerates), whose unique id is real (nonzero, not all-ones), unique among the nodes, and
/// equal to both the identity's serial and the PCI device's `unique_id`. A missing agent, two agents at one
/// address, a duplicate or placeholder id, or any disagreement refuses.
pub fn check_device_join(facts: &DeviceJoinFacts, host: &G4HostIdentity) -> Result<(), String> {
    let (domain, location) = parse_bdf(&facts.hip_bdf)?;
    if !host.bus.eq_ignore_ascii_case(&facts.hip_bdf) {
        return Err(format!(
            "identity bus {:?} is not the HIP device's {:?}",
            host.bus, facts.hip_bdf
        ));
    }
    let at: Vec<&KfdGpuNode> = facts
        .kfd_nodes
        .iter()
        .filter(|n| n.domain == domain && n.location_id == location)
        .collect();
    let node = match at.as_slice() {
        [] => return Err(format!("no ROCr agent (KFD GPU node) at {}", facts.hip_bdf)),
        [n] => *n,
        many => {
            return Err(format!(
                "{} ROCr agents (KFD GPU nodes) at {}",
                many.len(),
                facts.hip_bdf
            ))
        }
    };
    if node.unique_id == 0 || node.unique_id == u64::MAX {
        return Err(format!(
            "KFD node {} has the placeholder unique id {:#x}",
            node.node, node.unique_id
        ));
    }
    if facts
        .kfd_nodes
        .iter()
        .filter(|n| n.unique_id == node.unique_id)
        .count()
        != 1
    {
        return Err(format!(
            "unique id {:#x} is on more than one KFD node",
            node.unique_id
        ));
    }
    let serial = host
        .kfd_unique_id
        .strip_prefix("GPU-")
        .and_then(|h| u64::from_str_radix(h, 16).ok())
        .ok_or_else(|| format!("identity serial {:?} is not GPU-<hex>", host.kfd_unique_id))?;
    if serial != node.unique_id {
        return Err(format!(
            "identity serial {serial:#x} is not the KFD node's unique id {:#x}",
            node.unique_id
        ));
    }
    match facts.pci_unique_id {
        Some(u) if u == node.unique_id => Ok(()),
        Some(u) => Err(format!(
            "PCI unique_id {u:#x} is not the KFD node's {:#x}",
            node.unique_id
        )),
        None => Err(format!("{} has no readable PCI unique_id", facts.hip_bdf)),
    }
}

/// `(drm client id, VRAM bytes)` of one `/proc/<pid>/fdinfo/<fd>` text of an amdgpu DRM client at `bdf`.
fn parse_fdinfo_vram(text: &str, bdf: &str) -> Option<(String, u64)> {
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(':').map(str::trim))
    };
    if field("drm-driver")? != "amdgpu" || !field("drm-pdev")?.eq_ignore_ascii_case(bdf) {
        return None;
    }
    let client = field("drm-client-id")?.to_owned();
    let mut it = field("drm-memory-vram")?.split_whitespace();
    let n: u64 = it.next()?.parse().ok()?;
    let unit: u64 = match it.next().unwrap_or("") {
        "" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        _ => return None,
    };
    Some((client, n.checked_mul(unit)?))
}

/// The VRAM bytes this process holds on the amdgpu device at `bdf`, from its DRM clients' fdinfo
/// (`drm-memory-vram`, one count per distinct client id). The observation `RedlineParity`'s placement check
/// uses: the kernel's own residency accounting, cheap (one read per DRM fd) and independent of the HIP
/// allocation API. It is an AGGREGATE: [`placement_from_vram_total`] compares it with the bytes of every live
/// device-local allocation the process holds, so a wholesale demotion refuses; a single demoted allocation
/// smaller than the process's other VRAM use is below its resolution (the per-allocation signal is the
/// allocation-time sysfs `vram_used` / `gtt_used` delta `g4_probe` records).
pub fn process_vram_bytes(bdf: &str) -> Result<u64, String> {
    let dir = "/proc/self/fdinfo";
    let mut clients = BTreeMap::new();
    for e in std::fs::read_dir(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .flatten()
    {
        if let Ok(text) = std::fs::read_to_string(e.path()) {
            if let Some((client, bytes)) = parse_fdinfo_vram(&text, bdf) {
                clients.insert(client, bytes);
            }
        }
    }
    if clients.is_empty() {
        return Err(format!("no amdgpu DRM client at {bdf} in {dir}"));
    }
    Ok(clients.values().sum())
}

/// [`ObservedPlacement`] of every hazard resource from the process's observed VRAM bytes: `Vram` when the
/// process holds at least as many VRAM bytes as all its live device-local allocations (`live_device_bytes`),
/// else `NotVram` (some of them are elsewhere); an unreadable observation is `Unobserved`.
pub fn placement_from_vram_total(
    observed: Result<u64, String>,
    live_device_bytes: u64,
) -> ObservedPlacement {
    match observed {
        Err(e) => ObservedPlacement::Unobserved(e),
        Ok(vram) if vram >= live_device_bytes => ObservedPlacement::Vram,
        Ok(vram) => ObservedPlacement::NotVram(format!(
            "the process holds {vram} VRAM bytes but {live_device_bytes} live device-local bytes"
        )),
    }
}

/// What the caller observes about the host and device for `RedlineParity`.
pub struct ParityEvidence<'a> {
    pub join: &'a DeviceJoinFacts,
    pub redline: RedlineFallback,
    /// The observed placement of one hazard resource ([`process_vram_bytes`] and
    /// [`placement_from_vram_total`] for the live path).
    pub placement: &'a dyn Fn(&Binding) -> ObservedPlacement,
    /// `hipfire_home()`: where the veto memo lives ([`crate::g4_veto`]).
    pub veto_home: &'a std::path::Path,
    pub policy: ParityPolicy,
}

/// What a `RedlineParity` attach recorded beyond [`G4Attach`].
#[derive(Clone, Debug, Serialize)]
pub struct ParityAttach {
    /// `RedlineParity class evidence railgun/receipts/g4/<arch> sha256=<table>`: the attach source.
    pub source: String,
    pub codec: crate::parity::Codec,
    pub route: crate::parity::RouteRow,
    /// The census digest of the served plan (candidate + head obligation) that matched a pin.
    pub census_digest: String,
    /// The pinned Redline reference digest of the census cell, `None` where no Redline census exists.
    pub redline_digest: Option<String>,
    pub head_sites: Vec<usize>,
    pub owned_only_policy: OwnedOnlyClassPolicy,
    /// The owned-only hazard class boundaries of the program and what the policy did to them.
    pub owned_only_sites: Vec<(usize, crate::parity::OwnedOnlyClass)>,
    pub writer_row_relaxed: bool,
    /// The served plan is the origin card's (the host stack equals the pinned table's); off the origin card the
    /// route-split writer-side boundaries are lowered to System.
    pub origin: bool,
    /// The boundaries lowered to `WaitIdle + System` off the origin card ([`crate::parity::apply_route_split_system`]).
    pub route_split_system_sites: Vec<usize>,
}

/// Whether a refusal is a property of the load (every bucket would refuse the same) or of one bucket's plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParityScope {
    Load,
    Bucket,
}

/// A `RedlineParity` refusal and its scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityRefusal {
    pub scope: ParityScope,
    pub reason: String,
}

impl std::fmt::Display for ParityRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RedlineParity refused: {}", self.reason)
    }
}

fn load_refusal(reason: impl Into<String>) -> ParityRefusal {
    ParityRefusal {
        scope: ParityScope::Load,
        reason: reason.into(),
    }
}

fn bucket_refusal(reason: impl Into<String>) -> ParityRefusal {
    ParityRefusal {
        scope: ParityScope::Bucket,
        reason: reason.into(),
    }
}

/// The class gate: exact arch, PCI device and PCI revision equal the pinned table's, none blank.
fn check_parity_class(
    host: &G4HostIdentity,
    probed: &G4HostIdentity,
    arch: &str,
) -> Result<(), String> {
    for (field, h, p) in [
        ("arch", &host.arch, &probed.arch),
        ("pci_device", &host.pci_device, &probed.pci_device),
        ("pci_revision", &host.pci_revision, &probed.pci_revision),
    ] {
        if h.is_empty() || p.is_empty() || h != p {
            return Err(format!("{field}: host {h:?}, pinned {p:?}"));
        }
    }
    if host.arch != arch {
        return Err(format!("arch: host {:?}, program {arch:?}", host.arch));
    }
    Ok(())
}

/// The mutable hazard resources of `program` under `comparator`: every resource on a `TierD` edge or
/// written by a node (the set `ExactOrigin` decides its domain over).
fn hazard_resources(program: &KernelProgram, tier_d: &Pm4Plan) -> BTreeSet<usize> {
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
    hazard
}

fn describe(v: Visibility) -> String {
    format!(
        "{}{:?}",
        if v.wait_idle {
            "WaitIdle + "
        } else {
            "no wait, "
        },
        v.acquire
    )
}

/// The census check of a SERVED plan (candidate + head obligation): the program's (codec, route-row mode)
/// cell exists in `census`; where the cell has a Redline census, no boundary of `served` is weaker than
/// Redline's word for it (the refusal names the boundary and both nodes); the cell has a pinned digest and
/// the served plan's [`crate::parity::owned_table_digest`] is on it. `product` is the unrelaxed product plan
/// (gfx1201), needed only for [`WriterRowOffOrigin::Relaxed`]. Returns the cell and the matched digest.
fn check_served_census<'c, 'a>(
    program: &KernelProgram,
    served: &Pm4Plan,
    product: Option<&Pm4Plan>,
    writer_row: WriterRowOffOrigin,
    origin: bool,
    census: &'c [crate::parity::PinnedCensus<'a>],
) -> Result<
    (
        crate::parity::Codec,
        crate::parity::RouteRow,
        &'c crate::parity::PinnedCensus<'a>,
        String,
    ),
    ParityRefusal,
> {
    use crate::parity::{classify_program, not_weaker, owned_table_digest};
    let (codec, route) = classify_program(program).ok_or_else(|| {
        bucket_refusal("the program is not an Inkling-2 owned decode body of one route-row mode: no parity cell")
    })?;
    let cell = census
        .iter()
        .find(|c| c.arch == program.arch && c.codec == codec && c.route == route)
        .ok_or_else(|| {
            bucket_refusal(format!(
                "no parity census for {} {codec:?} {route:?}",
                program.arch
            ))
        })?;
    let node_name = |j: usize| program.nodes[j].symbol.as_str();
    if let Some(profile) = &cell.redline {
        if profile.nodes != program.nodes.len() || served.boundaries.len() != program.nodes.len() {
            return Err(bucket_refusal(format!(
                "the Redline census of {} {codec:?} {route:?} covers {} nodes, the program has {}",
                program.arch,
                profile.nodes,
                program.nodes.len()
            )));
        }
        let words = profile.words();
        let exempt = |j: usize| {
            writer_row == WriterRowOffOrigin::Relaxed
                && product.is_some_and(|p| {
                    let b = &p.boundaries[j];
                    b.visibility.acquire == Rung::System
                        && b.edges.iter().any(|e| e.hazard == Hazard::WarPreWriter)
                })
        };
        for (j, word) in words.iter().enumerate().skip(1) {
            let Some(w) = word else { continue };
            let owned = served.boundaries[j].visibility;
            if !not_weaker(owned, *w) && !exempt(j) {
                let redline = Visibility {
                    wait_idle: w.wait,
                    acquire: w.acquire,
                    pre_writer: false,
                };
                return Err(bucket_refusal(format!(
                    "boundary {j} ({} -> {}) is {} but shipped Redline emits {}: owned is weaker than Redline here",
                    node_name(j - 1),
                    node_name(j),
                    describe(owned),
                    describe(redline),
                )));
            }
        }
    }
    // The origin card is held to the origin plan's digests; any other card to the non-origin plan's (the
    // route-split writer-side boundaries lowered to System).
    let pinned = if origin {
        cell.owned_digests
    } else {
        cell.non_origin_digests
    };
    if pinned.is_empty() {
        return Err(bucket_refusal(format!(
            "no parity census digest is pinned for {} {codec:?} {route:?}{}",
            program.arch,
            if origin { "" } else { " off the origin card" }
        )));
    }
    let digest = owned_table_digest(program, served).map_err(bucket_refusal)?;
    if !pinned.contains(&digest.as_str()) {
        return Err(bucket_refusal(format!(
            "parity census digest {digest} is not pinned for {} {codec:?} {route:?}{}",
            program.arch,
            if origin { "" } else { " off the origin card" }
        )));
    }
    Ok((codec, route, cell, digest))
}

/// Plan `program` under `RedlineParity`: the authority evaluated after `ExactOrigin` ([`plan_with_pinned_g4`])
/// refused. It admits iff ALL hold, in this order (each refusal names its cause):
///
/// 1. the exact arch, PCI device and PCI revision equal the pinned table's (kernel, srcversion, ROCm,
///    firmware, serial, bus and subsystem are recorded in the attach and NOT compared);
/// 2. the device join passes ([`check_device_join`]);
/// 3. Redline's retained PM4 is the active fallback ([`RedlineFallback`]);
/// 4. no veto memo ([`crate::g4_veto::vetoed`]) covers the device, stack and program;
/// 5. every hazard resource is device-local by the ledger AND observed in VRAM ([`ObservedPlacement`]);
/// 6. the pinned table attaches exactly 4 rows as class evidence;
/// 7. the candidate passes the trace predicate of the arch (a full dependent trace equal to the `TierD`
///    plan; on gfx1201 the isolated empty boundaries of a Redline-independent pair need pairwise-disjoint
///    bindings, the parity census pins them);
/// 8. the SERVED plan (candidate + the head obligation on gfx1201, [`crate::parity::apply_head_obligation`])
///    is not weaker than Redline's word at any boundary of the pinned Redline census, and its census digest
///    ([`crate::parity::owned_table_digest`]) is on the pinned list of its (arch, codec, route-row mode);
/// 9. the owned-only hazard classes are handled per [`OwnedOnlyClassPolicy`] (default `InterNodeByArgument`,
///    gated on [`check_scalar_argument`]).
///
/// Off the origin card (the host stack is not the pinned table's) the route-split boundaries that carry a writer-side
/// WAR and have no Redline site are lowered to `WaitIdle + System` before the census digest is taken
/// ([`crate::parity::apply_route_split_system`]; a separate pinned digest per cell), because the relaxed writer-side
/// row is backed there only by the origin card's probe rows.
///
/// The T4 bitwise self-check (reset, replay, compare logits and state) is BLIND to a failed scalar-cache
/// invalidate: a stale `s_load` decodes the same bytes the producer wrote one trial earlier only when the data
/// repeats, and the check's plan runs the same boundary words under both arms. Condition C1 covers that
/// statically instead: the pinned `wait_inter_node` word must carry the scalar-cache invalidate (GCR bits 7 and
/// 8, and bit 9 on gfx1100) and no owned-only boundary may be anything weaker than a wait plus an acquire.
///
/// Otherwise the strict `UnreceiptedSystem` plan and the refusal.
pub fn plan_with_redline_parity(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
    backing: &dyn Fn(&Binding) -> G4Backing,
    ev: &ParityEvidence<'_>,
) -> (Pm4Plan, Result<G4Attach, ParityRefusal>) {
    plan_with_redline_parity_in(
        program,
        bare,
        host,
        backing,
        ev,
        crate::parity::PINNED_CENSUS,
    )
}

fn plan_with_redline_parity_in(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
    backing: &dyn Fn(&Binding) -> G4Backing,
    ev: &ParityEvidence<'_>,
    census: &[crate::parity::PinnedCensus<'_>],
) -> (Pm4Plan, Result<G4Attach, ParityRefusal>) {
    match redline_parity_core(program, bare, host, backing, ev, census) {
        Ok((served, attach)) => (served, Ok(attach)),
        Err(r) => (plan(program, bare, RowPolicy::UnreceiptedSystem), Err(r)),
    }
}

fn redline_parity_core(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
    backing: &dyn Fn(&Binding) -> G4Backing,
    ev: &ParityEvidence<'_>,
    census: &[crate::parity::PinnedCensus<'_>],
) -> Result<(Pm4Plan, G4Attach), ParityRefusal> {
    use crate::parity::{apply_head_obligation, check_head_obligation, owned_only_sites};
    if bare.arch != program.arch {
        return Err(load_refusal("table arch is not the program arch"));
    }
    let policy = policy_for(&bare.arch)
        .ok_or_else(|| load_refusal(format!("no pinned G4 policy for {}", bare.arch)))?;
    let comparator = (policy.admission_table)(bare).map_err(load_refusal)?;
    let auth = authenticate_policy(policy).map_err(load_refusal)?;
    // 1. class
    check_parity_class(host, &auth.probed, policy.arch)
        .map_err(|e| load_refusal(format!("class {e}")))?;
    // 2. device join
    check_device_join(ev.join, host).map_err(|e| load_refusal(format!("device join: {e}")))?;
    // 3. Redline is the active fallback
    if let RedlineFallback::Refused(why) = &ev.redline {
        return Err(load_refusal(format!(
            "Redline retained PM4 is not the active fallback: {why}"
        )));
    }
    // 4. veto memo
    let program_digest = program_binding_digest(program);
    if let Some(m) = crate::g4_veto::vetoed(
        ev.veto_home,
        &host.kfd_unique_id,
        &crate::g4_veto::stack_hash(host),
        &program_digest,
    ) {
        return Err(load_refusal(format!(
            "a veto memo covers this device and stack ({:?}: {})",
            m.source, m.detail
        )));
    }
    // 5. placement: the ledger's allocation class AND the observed residency, before anything is staged
    let tier_d = plan(program, &comparator, RowPolicy::TierD);
    let hazard = hazard_resources(program, &tier_d);
    for &r in &hazard {
        let binding = program
            .resources
            .get(r)
            .ok_or_else(|| load_refusal(format!("resource {r} has no binding")))?;
        let what = || format!("resource {r} ({:#x}+{})", binding.base, binding.bytes);
        policy
            .domain
            .admits(&backing(binding))
            .map_err(|why| load_refusal(format!("{} is outside the G4 domain: {why}", what())))?;
        match (ev.placement)(binding) {
            ObservedPlacement::Vram => {}
            ObservedPlacement::NotVram(why) => {
                return Err(load_refusal(format!(
                    "{} is observed outside VRAM: {why}",
                    what()
                )))
            }
            ObservedPlacement::Unobserved(why) => {
                return Err(load_refusal(format!(
                    "{} has no VRAM observation: {why}",
                    what()
                )))
            }
        }
    }
    // 6. the pinned table attaches 4/4 as class evidence
    let source = format!(
        "RedlineParity class evidence railgun/receipts/g4/{} sha256={}",
        policy.arch, auth.sha256
    );
    let (receipted, rows) =
        attach_fresh(&comparator, &auth.table, &source).map_err(load_refusal)?;
    // 7. the trace predicate
    let mut candidate = plan(program, &receipted, RowPolicy::UnreceiptedSystem);
    let product = match policy.trace {
        TracePredicate::RawEdgeEverywhere => None,
        TracePredicate::AnyEdgeKeepSystem => Some(plan(program, bare, RowPolicy::TierD)),
    };
    let allow_gaps = match policy.trace {
        TracePredicate::RawEdgeEverywhere => false,
        TracePredicate::AnyEdgeKeepSystem => match empty_boundaries(&candidate).first() {
            None => false,
            Some(first) => {
                bindings_pairwise_disjoint(program)
                    .map_err(|e| bucket_refusal(format!("boundary {first} is empty: {e}")))?;
                true
            }
        },
    };
    full_dependent_trace_with(
        &candidate,
        &tier_d,
        product.as_ref().unwrap_or(&tier_d),
        policy.trace,
        allow_gaps,
    )
    .map_err(|e| bucket_refusal(format!("G4 attach refused: {e}")))?;
    // 8. the served plan against the pinned census
    let head_sites = if program.arch == "gfx1201" {
        apply_head_obligation(program, &mut candidate);
        check_head_obligation(program, &candidate).map_err(bucket_refusal)?
    } else {
        Vec::new()
    };
    // Off the origin card the route-split writer-side boundaries (no Redline site) are served at System; the
    // census digest below names that plan.
    let origin = host.mismatches(&auth.probed).is_empty();
    let route_split_system_sites = if !origin && program.arch == "gfx1201" {
        crate::parity::apply_route_split_system(program, &mut candidate)
    } else {
        Vec::new()
    };
    let (codec, route, cell, digest) = check_served_census(
        program,
        &candidate,
        product.as_ref(),
        ev.policy.writer_row,
        origin,
        census,
    )?;
    let node_name = |j: usize| program.nodes[j].symbol.as_str();
    // 9. the owned-only hazard classes
    let sites = owned_only_sites(program);
    if let Some(&(j, class)) = sites.first() {
        match ev.policy.owned_only {
            OwnedOnlyClassPolicy::Refuse => {
                return Err(bucket_refusal(format!(
                    "boundary {j} ({} -> {}) is the owned-only hazard class {} ({} such boundaries); OwnedOnlyClassPolicy::Refuse",
                    node_name(j - 1),
                    node_name(j),
                    class.name(),
                    sites.len()
                )));
            }
            OwnedOnlyClassPolicy::SystemBarrier => {
                for &(j, _) in &sites {
                    let v = &mut candidate.boundaries[j].visibility;
                    v.wait_idle = true;
                    v.acquire = Rung::System;
                }
            }
            OwnedOnlyClassPolicy::InterNodeByArgument => {
                check_scalar_argument(
                    program,
                    &candidate,
                    &sites,
                    &auth.rung_dwords,
                    &hazard,
                    &ev.redline,
                )
                .map_err(bucket_refusal)?;
            }
        }
    }
    candidate.g4_admission = Some(G4Admission::new(policy, program));
    let attach = G4Attach {
        table_sha256: auth.sha256,
        signer: AttachAuthority::RedlineParity.name().to_owned(),
        rows,
        host: host.clone(),
        evidence: auth.evidence,
        rung_dwords: auth.rung_dwords,
        domain_resources: hazard.len(),
        authority: AttachAuthority::RedlineParity,
        parity: Some(ParityAttach {
            source,
            codec,
            route,
            census_digest: digest,
            redline_digest: cell.redline.map(|_| cell.redline_digest.to_owned()),
            head_sites,
            owned_only_policy: ev.policy.owned_only,
            owned_only_sites: sites,
            writer_row_relaxed: ev.policy.writer_row == WriterRowOffOrigin::Relaxed,
            origin,
            route_split_system_sites,
        }),
    };
    Ok((candidate, attach))
}

/// `wait_inter_node`'s pinned packet (`c0004600 00000407`, then `c0065800 0 ffffffff 00ffffff 0 0 0000000a` and a
/// GCR word) carries the scalar-cache invalidate: the GCR word has bits 7 and 8 on both arches and bit 9 on
/// gfx1100 (C1). The VMEM-only `0x300` word has bit 8 and 9 but not bit 7, and is refused; so is a word that
/// differs from the pinned packet anywhere else.
fn check_inter_node_word(arch: &str, dwords: &[u32]) -> Result<(), String> {
    const PREFIX: [u32; 9] = [
        0xc000_4600,
        0x0000_0407,
        0xc006_5800,
        0,
        0xffff_ffff,
        0x00ff_ffff,
        0,
        0,
        0x0000_000a,
    ];
    let Some((&gcr, head)) = dwords.split_last() else {
        return Err("C1: the pinned InterNode packet is empty".into());
    };
    if head != PREFIX {
        return Err(
            "C1: the pinned InterNode packet is not the reviewed ACQUIRE_MEM packet".into(),
        );
    }
    for (bit, name) in [(7, "GLK_INV (scalar cache)"), (8, "GLV_INV")] {
        if gcr & (1 << bit) == 0 {
            return Err(format!(
                "C1: the pinned InterNode GCR word {gcr:#x} lacks bit {bit} ({name}); it is not the invalidating rung"
            ));
        }
    }
    if arch == "gfx1100" && gcr & (1 << 9) == 0 {
        return Err(format!(
            "C1: the pinned gfx1100 InterNode GCR word {gcr:#x} lacks bit 9 (GL1_INV)"
        ));
    }
    Ok(())
}

/// The binding conditions of the SMEM verdict (section 5) that let the four
/// owned-only classes ride the pinned InterNode word ([`OwnedOnlyClassPolicy::InterNodeByArgument`]); every
/// refusal names its condition:
///
/// * C1 the pinned `wait_inter_node` packet is the reviewed one with GCR bits 7+8 (+9 on gfx1100)
///   ([`check_inter_node_word`]), and every owned-only boundary of `served` is a `WaitIdle` boundary with an
///   acquire and a RAW edge (never the empty or acquire-less boundary a `0x300` rung would stand for);
/// * C2 exact gfx1100 or gfx1201 (a pinned policy exists for the program's arch);
/// * C3 every resource of the pairs (the edges of their boundary and what their two nodes write) is among the
///   hazard resources whose observed VRAM placement the attach already checked;
/// * C4 Redline's retained PM4 is the active fallback;
/// * C5 both nodes of every pair carry a code-object digest, so the census digest binds the reviewed objects.
fn check_scalar_argument(
    program: &KernelProgram,
    served: &Pm4Plan,
    sites: &[(usize, crate::parity::OwnedOnlyClass)],
    rung_dwords: &BTreeMap<String, Vec<u32>>,
    hazard: &BTreeSet<usize>,
    redline: &RedlineFallback,
) -> Result<(), String> {
    // C2
    if !matches!(program.arch.as_str(), "gfx1100" | "gfx1201")
        || policy_for(&program.arch).is_none()
    {
        return Err(format!(
            "C2: {} is not exact gfx1100 or gfx1201",
            program.arch
        ));
    }
    // C4
    if let RedlineFallback::Refused(why) = redline {
        return Err(format!(
            "C4: Redline's retained PM4 is not the live fallback: {why}"
        ));
    }
    // C1: the pinned word
    let word = rung_dwords
        .get("wait_inter_node")
        .ok_or("C1: no pinned wait_inter_node packet")?;
    check_inter_node_word(&program.arch, word)?;
    let name = |j: usize| program.nodes[j].symbol.as_str();
    for &(j, class) in sites {
        let b = served
            .boundaries
            .get(j)
            .ok_or_else(|| format!("C1: the plan has no boundary {j}"))?;
        let v = b.visibility;
        // C1: the boundary
        if !(v.wait_idle && v.acquire != Rung::None) {
            return Err(format!(
                "C1: boundary {j} ({} -> {}), owned-only class {}, is {v:?}, not a WaitIdle + acquire boundary",
                name(j - 1),
                name(j),
                class.name()
            ));
        }
        if !b.edges.iter().any(|e| e.hazard == Hazard::Raw) {
            return Err(format!(
                "C1: boundary {j} ({} -> {}), owned-only class {}, carries no RAW edge",
                name(j - 1),
                name(j),
                class.name()
            ));
        }
        // C3
        let mut pair: BTreeSet<usize> = b.edges.iter().map(|e| e.resource as usize).collect();
        for node in [&program.nodes[j - 1], &program.nodes[j]] {
            pair.extend(
                node.effects
                    .iter()
                    .filter(|e| e.writes())
                    .map(|e| e.resource.0 as usize),
            );
        }
        if let Some(r) = pair.iter().find(|r| !hazard.contains(r)) {
            return Err(format!(
                "C3: resource {r} of boundary {j} ({} -> {}) is not among the observed-in-VRAM hazard resources",
                name(j - 1),
                name(j)
            ));
        }
        // C5
        for k in [j - 1, j] {
            if !program.nodes[k]
                .kref
                .as_ref()
                .is_some_and(|r| !r.artifact_sha256.is_empty())
            {
                return Err(format!(
                    "C5: node {k} ({}) has no code-object digest for the census digest to bind",
                    name(k)
                ));
            }
        }
    }
    Ok(())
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
/// configurable policy. The 16 distinct digests of the B3 inventory of the
/// exact-gfx1201 Q8 owned decode program (record `B3_RECORD`, the digest list
/// `receipts/g4/gfx1201/b3-mixed-profiles.txt`): split and fused route row,
/// over its two cap classes (`AtOrBelowFloor` for caps up to 8192 and
/// `AboveFloor` above it, see `owned_cap_class`), each confirmed from
/// device-prepared programs on an exact gfx1201 with pure receipts and an
/// own-allocation tau table. The F16 program has no isolated writer gap and
/// needs no profile. Nothing else is approved: a digest outside this list
/// refuses the attach.
const PRODUCT_MIXED_PROFILES: &[(&str, &str)] = &[
    // B3 fused AboveFloor bucket 2049..4096
    (
        "1da54c0424cb5ddbd8b5fd56dbef9a90843af570a7ad83f8c539eda5286d53a5",
        B3_RECORD,
    ),
    // B3 fused AtOrBelowFloor bucket 1..128
    (
        "2555e6547c4985b1248be5367fec40522ed89a4c0c99072907003ca81bfa48d9",
        B3_RECORD,
    ),
    // B3 fused AtOrBelowFloor bucket 129..192
    (
        "303eef14522ab060f889f4577e5b9bb96627bb3f2abafb41ff8135bde145651a",
        B3_RECORD,
    ),
    // B3 fused AboveFloor bucket 129..192
    (
        "3577c0ac1b25ca24b0c909fad3bcd8e39a50f59f7aabd769becdd7b14a8ca0e8",
        B3_RECORD,
    ),
    // B3 split AboveFloor bucket 193..2048
    (
        "5a702b234019b059eb0f9ad13acf3aa68c365f2aa1d2e25b3dcaf56936aa89c4",
        B3_RECORD,
    ),
    // B3 fused AtOrBelowFloor bucket 2049..4096
    (
        "79de88cef0c63ae5ecef7da8d0208c72cd1a39b5177d2dcf6504550b30f82b76",
        B3_RECORD,
    ),
    // B3 split AtOrBelowFloor bucket 129..192
    (
        "7b1c2bd84de96df70eba86b9fac23acbe22d3e29d4726b7e01c0aac09363caa8",
        B3_RECORD,
    ),
    // B3 fused AtOrBelowFloor bucket 193..2048
    (
        "83d44193581b12f9ebec096ce3c61756ccced8f5bbb8d862f4bbd77b77904f76",
        B3_RECORD,
    ),
    // B3 split AboveFloor bucket 1..128
    (
        "8c64b09abcf081a41e714898c32da4919eb06ff6d803aab56cf5eb05a83f0b19",
        B3_RECORD,
    ),
    // B3 fused AboveFloor bucket 193..2048
    (
        "93782a187af7367d9689d6c7548d9b270722559ddfb4dc058ef8ef25ead090ec",
        B3_RECORD,
    ),
    // B3 split AboveFloor bucket 129..192
    (
        "99b4c75cf82eaa63d180403f2dea61613506f87a256773aeb4db346bd6779410",
        B3_RECORD,
    ),
    // B3 split AboveFloor bucket 2049..4096
    (
        "acbe2e86f28fc65b29f21df91c136debeeb88252927128e9062f5e51ecc03d74",
        B3_RECORD,
    ),
    // B3 split AtOrBelowFloor bucket 2049..4096
    (
        "c3bca935b5f2e57583ee8fac5d066e98212a28c88b3e69e990fd8ccf6594b239",
        B3_RECORD,
    ),
    // B3 split AtOrBelowFloor bucket 193..2048
    (
        "c54c834a2af3fba895ca7256cb627036e0c817223189db72ffbea3bc97e604c0",
        B3_RECORD,
    ),
    // B3 split AtOrBelowFloor bucket 1..128
    (
        "cb4d70d46120e578e7d00913b464fed485141de3e9befd06eb74cbb5bbf7829c",
        B3_RECORD,
    ),
    // B3 fused AboveFloor bucket 1..128
    (
        "fc9216d76ec6444e0758254f5e18ddc09113fd464c4efd99ed15ff13995a9cfe",
        B3_RECORD,
    ),
];

/// Lab-only profiles (fixture and chain qualification); never present in a
/// product build. Nine Q8 profiles with 4 or 48 isolated KV-writer gaps, each
/// confirmed from device-prepared programs on an exact gfx1201 (four fresh
/// processes, reset and re-prepare, reallocation): the screen fixture at ctx
/// 128 and 2048 for N = 64 and 1072, the route-real arms (fused route row,
/// 1072 nodes; split route row, 1120 nodes) at ctx 128 and 2048 (all eight
/// share the record `LAB_PIN_RECORD`), and the real-kernel D(1) chain (its own
/// record `LAB_CHAIN_RECORD`). A lab approval, not a hardware verdict on the
/// mixed trace.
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
];

/// sha256 of the lab pin record of the eight Q8 screen and route-real profiles.
#[cfg(feature = "lab")]
const LAB_PIN_RECORD: &str = "3e55f593fd3458e709540db5ec13f16cb9cf299614aa2e128ee63fde0c924c42";

/// sha256 of the pin record of the D(1) real-kernel chain profile.
#[cfg(feature = "lab")]
const LAB_CHAIN_RECORD: &str = "bea8d7d163fcf49acbceb86947d9f58ee16fdec13ce3f1d229937fa6f3cd0cc9";

/// sha256 of the B3 inventory record (`INVENTORY-v3`): the 16 distinct profile
/// digests of the exact-gfx1201 Q8 owned decode program, split and fused route
/// row, over its two cap classes (`owned_cap_class`).
const B3_RECORD: &str = "2a628ef6e1b48c70cbccdf240d91ddf0003818bb665d3eb66c54fba2f6278f4e";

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
        let edits: [(&str, fn(&mut G4HostIdentity)); 8] = [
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
            // mec2 and the `mes` param are recorded absent on this arch's driver; a present
            // value differs from the table and refuses.
            ("firmware", |h| {
                h.firmware.insert("mec2".into(), "0x0000a".into());
            }),
            ("amdgpu_params", |h| {
                h.amdgpu_params.insert("mes".into(), "1".into());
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
        // This gap program's profile is not on the compiled list (the 16 B3 pins are the real Q8 programs').
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let (_, attach) = plan_with_pinned_g4(&p, &bare, &gfx1201_host(), &vram);
        assert!(attach.unwrap_err().contains("boundary 1"));
        assert!(!PRODUCT_MIXED_PROFILES
            .iter()
            .any(|(d, _)| *d == profile_of(&p)));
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

    /// The product list is exactly the 16 digests of the B3 inventory record (the digest list shipped beside the
    /// G4 receipts), every entry carrying that record's sha256, and the lab list adds only its nine fixture and
    /// chain profiles on top.
    #[test]
    fn the_product_profile_list_is_the_b3_inventory_and_the_lab_list_adds_only_its_fixtures() {
        let is_sha = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let inventory: BTreeSet<&str> =
            include_str!("../receipts/g4/gfx1201/b3-mixed-profiles.txt")
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.split_whitespace().next().unwrap())
                .collect();
        assert_eq!(inventory.len(), 16);
        assert!(inventory.iter().all(|d| is_sha(d)));
        let product: BTreeSet<&str> = PRODUCT_MIXED_PROFILES.iter().map(|(d, _)| *d).collect();
        assert_eq!(PRODUCT_MIXED_PROFILES.len(), 16, "no duplicate entry");
        assert_eq!(product, inventory);
        assert!(PRODUCT_MIXED_PROFILES.iter().all(|(_, r)| *r == B3_RECORD));
        assert!(is_sha(B3_RECORD));
        let all = compiled_mixed_profiles();
        #[cfg(not(feature = "lab"))]
        assert_eq!(all.len(), 16);
        #[cfg(feature = "lab")]
        assert_eq!(all.len(), 9 + 16);
        let mut seen = BTreeSet::new();
        for (digest, record) in &all {
            assert!(is_sha(digest) && is_sha(record));
            assert!(seen.insert(*digest), "duplicate profile {digest}");
        }
    }

    /// What every pinned digest is built from (the objects and the receipts the certifier derives from them)
    /// reproduces across two builds of one commit: `scripts/railgun/check-digest-repro.sh` builds the receipt
    /// corpus tool twice the way a release does and compares its receipt lines for every arch. Two cold release
    /// builds, so it is not part of the default test run.
    #[test]
    #[ignore = "two cold release builds of the corpus tool; run before pinning or releasing"]
    fn the_receipts_the_product_profiles_cover_reproduce_across_two_builds() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let script = root.join("scripts/railgun/check-digest-repro.sh");
        let status = std::process::Command::new("bash")
            .arg(&script)
            .current_dir(&root)
            .status()
            .expect("run the digest reproducibility check");
        assert!(status.success(), "{script:?}: {status}");
    }

    // ================================================================ RedlineParity

    use crate::parity::{
        apply_head_obligation, owned_table_digest, Codec, OwnedOnlyClass, PinnedCensus,
        RedlineProfile, RouteRow,
    };

    /// A chain program (RAW at every boundary) whose nodes carry `symbols`.
    fn parity_program(arch: &str, symbols: &[&str]) -> KernelProgram {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let x = |k: u64| 0x7000_0000 + (k << 24);
        let launches: Vec<_> = symbols
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let k = k as u64;
                let mut l = launch(&[(0, x(k)), (8, x(k + 1))], 16, two.clone());
                l.symbol = (*s).into();
                l
            })
            .collect();
        program_for(arch, &launches)
    }

    const SYMS: [&str; 6] = [
        "embed",
        "a",
        "mq_rotate_x",
        "inkling2_fz_route_row_f32_own_gfx11",
        "b",
        "c",
    ];

    fn join_for(host: &G4HostIdentity) -> DeviceJoinFacts {
        let (domain, location_id) = parse_bdf(&host.bus).unwrap();
        let uid =
            u64::from_str_radix(host.kfd_unique_id.strip_prefix("GPU-").unwrap(), 16).unwrap();
        DeviceJoinFacts {
            hip_bdf: host.bus.clone(),
            pci_unique_id: Some(uid),
            kfd_nodes: vec![KfdGpuNode {
                node: 1,
                domain,
                location_id,
                unique_id: uid,
            }],
        }
    }

    /// The pinned census of `p` served as the gfx1201 candidate plus the head obligation, with the given
    /// Redline shape (the digest is whatever this program's served plan hashes to).
    fn census_for(p: &KernelProgram, redline: Option<RedlineProfile>) -> TestCensus {
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let comparator = gfx1201_admission_table(&bare).unwrap();
        let auth = pinned_gfx1201().unwrap();
        let (receipted, _) = attach_fresh(&comparator, &auth.table, "t").unwrap();
        let mut served = plan(p, &receipted, RowPolicy::UnreceiptedSystem);
        apply_head_obligation(p, &mut served);
        let mut digest = [0u8; 64];
        digest.copy_from_slice(owned_table_digest(p, &served).unwrap().as_bytes());
        let mut lowered = served.clone();
        crate::parity::apply_route_split_system(p, &mut lowered);
        let mut non_origin_digest = [0u8; 64];
        non_origin_digest.copy_from_slice(owned_table_digest(p, &lowered).unwrap().as_bytes());
        let (codec, route) = crate::parity::classify_program(p).unwrap();
        TestCensus {
            digest,
            non_origin_digest,
            codec,
            route,
            redline,
        }
    }

    /// One gfx1201 census cell pinning one digest, held by value (the digest is inline hex).
    #[derive(Clone, Copy)]
    struct TestCensus {
        digest: [u8; 64],
        non_origin_digest: [u8; 64],
        codec: Codec,
        route: RouteRow,
        redline: Option<RedlineProfile>,
    }

    impl TestCensus {
        fn with_cell<R>(&self, f: impl FnOnce(&[PinnedCensus<'_>]) -> R) -> R {
            let digest = std::str::from_utf8(&self.digest).unwrap();
            let non_origin = std::str::from_utf8(&self.non_origin_digest).unwrap();
            let (digests, non_origin_digests) = ([digest], [non_origin]);
            f(&[PinnedCensus {
                arch: "gfx1201",
                codec: self.codec,
                route: self.route,
                owned_digests: &digests,
                non_origin_digests: &non_origin_digests,
                redline: self.redline,
                redline_digest: "",
            }])
        }
    }

    fn run_in(
        p: &KernelProgram,
        bare: &CacheTable,
        host: &G4HostIdentity,
        backing: &dyn Fn(&Binding) -> G4Backing,
        ev: &ParityEvidence<'_>,
        census: TestCensus,
    ) -> (Pm4Plan, Result<G4Attach, ParityRefusal>) {
        census.with_cell(|c| plan_with_redline_parity_in(p, bare, host, backing, ev, c))
    }

    fn check_census(
        p: &KernelProgram,
        served: &Pm4Plan,
        census: TestCensus,
    ) -> Result<(Codec, RouteRow, String), ParityRefusal> {
        check_census_on(p, served, census, true)
    }

    fn check_census_on(
        p: &KernelProgram,
        served: &Pm4Plan,
        census: TestCensus,
        origin: bool,
    ) -> Result<(Codec, RouteRow, String), ParityRefusal> {
        census.with_cell(|c| {
            check_served_census(p, served, None, WriterRowOffOrigin::OriginOnly, origin, c)
                .map(|(codec, route, _, digest)| (codec, route, digest))
        })
    }

    fn profile(nodes: usize, system: &'static [usize]) -> RedlineProfile {
        RedlineProfile {
            nodes,
            system,
            empty: &[],
            no_site: &[],
        }
    }

    fn veto_home(name: &str) -> std::path::PathBuf {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!(".g4rp-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn vram_seen(_: &Binding) -> ObservedPlacement {
        ObservedPlacement::Vram
    }

    /// Run `RedlineParity` over `p` on `host` with everything else passing, `edit` adjusting the evidence.
    fn parity_with(
        p: &KernelProgram,
        host: &G4HostIdentity,
        census: TestCensus,
        policy: ParityPolicy,
    ) -> (Pm4Plan, Result<G4Attach, ParityRefusal>) {
        let join = join_for(host);
        let home = veto_home("none");
        let ev = ParityEvidence {
            join: &join,
            redline: RedlineFallback::Active,
            placement: &vram_seen,
            veto_home: &home,
            policy,
        };
        let bare = CacheTable::for_arch(&p.arch).unwrap();
        run_in(p, &bare, host, &vram, &ev, census)
    }

    fn origin(p: &KernelProgram, host: &G4HostIdentity) -> Result<G4Attach, String> {
        let bare = CacheTable::for_arch(&p.arch).unwrap();
        plan_with_pinned_g4_profiles(p, &bare, host, &vram, &[]).1
    }

    /// The plan an attach serves, normalized: per boundary its visibility, split flag and edges.
    fn trace(p: &Pm4Plan) -> Vec<String> {
        p.boundaries
            .iter()
            .map(|b| format!("{:?} {} {:?}", b.visibility, b.split, b.edges))
            .collect()
    }

    #[test]
    fn the_parity_policy_defaults_are_the_conservative_writer_row_and_the_checked_scalar_argument()
    {
        let d = ParityPolicy::default();
        assert_eq!(d.writer_row, WriterRowOffOrigin::OriginOnly);
        assert_eq!(d.owned_only, OwnedOnlyClassPolicy::InterNodeByArgument);
    }

    #[test]
    fn one_changed_board_stack_value_refuses_exact_origin_and_parity_attaches_the_same_trace() {
        let p = parity_program("gfx1201", &SYMS);
        let census = census_for(&p, Some(profile(6, &[2])));
        let pinned = gfx1201_host();
        // The origin card: ExactOrigin attaches, and so does parity; the served plan is the origin plan with
        // the head obligation.
        let mut origin_plan = plan_with_pinned_g4_profiles(
            &p,
            &CacheTable::for_arch("gfx1201").unwrap(),
            &pinned,
            &vram,
            &[],
        )
        .0;
        apply_head_obligation(&p, &mut origin_plan);
        let (base, base_attach) = parity_with(&p, &pinned, census, ParityPolicy::default());
        let base_attach = base_attach.unwrap();
        assert_eq!(trace(&base), trace(&origin_plan));
        let edits: [(&str, fn(&mut G4HostIdentity)); 6] = [
            ("kfd_unique_id", |h| {
                h.kfd_unique_id = "GPU-0123456789abcdef".into()
            }),
            ("bus", |h| h.bus = "0000:44:00.0".into()),
            ("pci_subsystem_device", |h| {
                h.pci_subsystem_device = "0x1234".into()
            }),
            ("kernel", |h| h.kernel.push('x')),
            ("amdgpu_module_version", |h| {
                h.amdgpu_module_version.push('x')
            }),
            ("firmware", |h| {
                h.firmware.insert("mec".into(), "0x1".into());
            }),
        ];
        for (field, edit) in edits {
            let mut other = pinned.clone();
            edit(&mut other);
            let e = origin(&p, &other).unwrap_err();
            assert!(e.contains(field), "{field}: {e}");
            let (served, attach) = parity_with(&p, &other, census, ParityPolicy::default());
            let attach = attach.unwrap_or_else(|r| panic!("{field}: {r}"));
            assert_eq!(
                (attach.rows, attach.domain_resources),
                (4, base_attach.domain_resources)
            );
            assert_eq!(attach.authority, AttachAuthority::RedlineParity);
            assert_eq!(attach.signer, "RedlineParity");
            let parity = attach.parity.as_ref().unwrap();
            assert!(parity.source.starts_with("RedlineParity class evidence"));
            assert_eq!(parity.head_sites, vec![2]);
            // Recorded, not compared.
            assert_eq!(attach.host, other, "{field}");
            assert_eq!(
                trace(&served),
                trace(&base),
                "{field}: the normalized trace differs"
            );
            assert!(served.g4_admission.is_some());
            assert_eq!(
                served.boundaries[2].visibility,
                Visibility {
                    wait_idle: true,
                    acquire: Rung::System,
                    pre_writer: false
                }
            );
        }
        assert_eq!(base_attach.authority, AttachAuthority::RedlineParity);
        // The origin attach reports its own authority.
        assert_eq!(
            origin(&p, &pinned).unwrap().authority,
            AttachAuthority::ExactOrigin
        );
    }

    #[test]
    fn a_changed_class_or_domain_or_census_digest_refuses_both_authorities() {
        let p = parity_program("gfx1201", &SYMS);
        let census = census_for(&p, Some(profile(6, &[2])));
        // A non-origin board (so ExactOrigin refuses on its own account for every case below).
        let mut board = gfx1201_host();
        board.kfd_unique_id = "GPU-0123456789abcdef".into();
        assert!(origin(&p, &board).is_err());
        assert!(parity_with(&p, &board, census, ParityPolicy::default())
            .1
            .is_ok());
        let edits: [(&str, fn(&mut G4HostIdentity)); 3] = [
            ("arch", |h| h.arch = "gfx1100".into()),
            ("pci_device", |h| h.pci_device = "0x7550".into()),
            ("pci_revision", |h| h.pci_revision = "0xc1".into()),
        ];
        for (field, edit) in edits {
            let mut other = board.clone();
            edit(&mut other);
            assert!(origin(&p, &other).is_err(), "{field}");
            let r = parity_with(&p, &other, census, ParityPolicy::default())
                .1
                .unwrap_err();
            assert_eq!(r.scope, ParityScope::Load);
            assert!(
                r.reason.starts_with("class ") && r.reason.contains(field),
                "{field}: {r}"
            );
        }
        // The placement domain: a hazard resource the ledger does not call device-local.
        let gtt = |b: &Binding| {
            if b.base == 0x7300_0000 {
                G4Backing::Other("host-visible GTT".into())
            } else {
                G4Backing::HipMallocDeviceLocal
            }
        };
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        assert!(
            plan_with_pinned_g4_profiles(&p, &bare, &gfx1201_host(), &gtt, &[])
                .1
                .is_err()
        );
        let join = join_for(&board);
        let home = veto_home("domain");
        let ev = ParityEvidence {
            join: &join,
            redline: RedlineFallback::Active,
            placement: &vram_seen,
            veto_home: &home,
            policy: ParityPolicy::default(),
        };
        let r = run_in(&p, &bare, &board, &gtt, &ev, census).1.unwrap_err();
        assert!(r.reason.contains("outside the G4 domain"), "{r}");
        // One census digest: the program with one node renamed hashes elsewhere.
        let mut syms = SYMS;
        syms[4] = "b2";
        let other = parity_program("gfx1201", &syms);
        assert!(origin(&other, &board).is_err());
        let r = parity_with(&other, &board, census, ParityPolicy::default())
            .1
            .unwrap_err();
        assert_eq!(r.scope, ParityScope::Bucket);
        assert!(r.reason.contains("is not pinned for gfx1201"), "{r}");
        // On the origin card ExactOrigin has no digest to refuse by; parity still does.
        assert!(origin(&other, &gfx1201_host()).is_ok());
        assert!(
            parity_with(&other, &gfx1201_host(), census, ParityPolicy::default())
                .1
                .is_err()
        );
    }

    #[test]
    fn a_boundary_weakened_below_redline_is_refused_by_name() {
        // The program has no head symbol, Redline's census says System before node 2: the candidate's
        // InterNode there is weaker than Redline.
        let syms = [
            "embed",
            "a",
            "b",
            "inkling2_fz_route_row_f32_own_gfx11",
            "c",
            "d",
        ];
        let p = parity_program("gfx1201", &syms);
        let census = census_for(&p, Some(profile(6, &[2])));
        let r = parity_with(&p, &gfx1201_host(), census, ParityPolicy::default())
            .1
            .unwrap_err();
        assert_eq!(r.scope, ParityScope::Bucket);
        assert!(
            r.reason.contains("boundary 2 (a -> b)")
                && r.reason.contains("weaker than Redline")
                && r.reason.contains("WaitIdle + InterNode")
                && r.reason.contains("WaitIdle + System"),
            "{r}"
        );
        // The same program under a census that has no System there attaches.
        let ok = census_for(&p, Some(profile(6, &[])));
        assert!(
            parity_with(&p, &gfx1201_host(), ok, ParityPolicy::default())
                .1
                .is_ok()
        );
    }

    #[test]
    fn an_internode_served_boundary_before_the_head_is_refused_by_name_after_the_head_obligation() {
        let p = parity_program("gfx1201", &SYMS);
        let census = census_for(&p, Some(profile(6, &[2])));
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let comparator = gfx1201_admission_table(&bare).unwrap();
        let auth = pinned_gfx1201().unwrap();
        let (receipted, _) = attach_fresh(&comparator, &auth.table, "t").unwrap();
        let mut served = plan(&p, &receipted, RowPolicy::UnreceiptedSystem);
        apply_head_obligation(&p, &mut served);
        // Control: the served plan with its head obligation passes the census.
        let (codec, route, digest) = check_census(&p, &served, census).unwrap();
        assert_eq!((codec, route), (Codec::F16, RouteRow::Fused));
        assert_eq!(digest, owned_table_digest(&p, &served).unwrap());
        // Planted: the boundary before mq_rotate_x weakened to InterNode AFTER the head obligation.
        served.boundaries[2].visibility.acquire = Rung::InterNode;
        let r = check_census(&p, &served, census).unwrap_err();
        assert!(
            r.reason.contains("boundary 2 (a -> mq_rotate_x)")
                && r.reason.contains("weaker than Redline"),
            "{r}"
        );
        // And without a Redline census the digest alone still refuses it.
        let digest_only = census_for(&p, None);
        let mut ok = served.clone();
        ok.boundaries[2].visibility.acquire = Rung::System;
        assert!(check_census(&p, &ok, digest_only).is_ok());
        let r = check_census(&p, &served, digest_only).unwrap_err();
        assert!(r.reason.contains("is not pinned for gfx1201"), "{r}");
    }

    #[test]
    fn a_resource_observed_outside_vram_or_unobserved_refuses_before_staging() {
        let p = parity_program("gfx1201", &SYMS);
        let census = census_for(&p, Some(profile(6, &[2])));
        let host = gfx1201_host();
        let join = join_for(&host);
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let home = veto_home("placement");
        for (obs, needle) in [
            (
                ObservedPlacement::NotVram("gtt".into()),
                "is observed outside VRAM",
            ),
            (
                ObservedPlacement::Unobserved("no fdinfo".into()),
                "has no VRAM observation",
            ),
        ] {
            // Only the hazard resource at 0x7300_0000 is observed elsewhere.
            let seen = |b: &Binding| {
                if b.base == 0x7300_0000 {
                    obs.clone()
                } else {
                    ObservedPlacement::Vram
                }
            };
            let ev = ParityEvidence {
                join: &join,
                redline: RedlineFallback::Active,
                placement: &seen,
                veto_home: &home,
                policy: ParityPolicy::default(),
            };
            let (strict, r) = run_in(&p, &bare, &host, &vram, &ev, census);
            let r = r.unwrap_err();
            assert_eq!(r.scope, ParityScope::Load);
            assert!(r.reason.contains(needle), "{r}");
            // The refusal hands back the strict plan, never an admission.
            assert!(strict.g4_admission.is_none());
        }
        // The pure aggregate: VRAM holding less than every live device-local byte is outside VRAM.
        assert_eq!(
            placement_from_vram_total(Ok(10), 10),
            ObservedPlacement::Vram
        );
        assert!(matches!(
            placement_from_vram_total(Ok(9), 10),
            ObservedPlacement::NotVram(_)
        ));
        assert!(matches!(
            placement_from_vram_total(Err("x".into()), 0),
            ObservedPlacement::Unobserved(_)
        ));
    }

    #[test]
    fn a_veto_memo_or_a_refused_redline_fallback_refuses_parity() {
        use crate::g4_veto::{record, stack_hash, Verdict, VetoMemo, VetoSource, ANY_PROGRAM};
        let p = parity_program("gfx1201", &SYMS);
        let census = census_for(&p, Some(profile(6, &[2])));
        let mut host = gfx1201_host();
        host.kfd_unique_id = "GPU-0123456789abcdef".into();
        let join = join_for(&host);
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let home = veto_home("veto");
        let run = |redline: RedlineFallback| {
            let ev = ParityEvidence {
                join: &join,
                redline,
                placement: &vram_seen,
                veto_home: &home,
                policy: ParityPolicy::default(),
            };
            run_in(&p, &bare, &host, &vram, &ev, census).1
        };
        assert!(run(RedlineFallback::Active).is_ok());
        let r = run(RedlineFallback::Refused("forced eager".into())).unwrap_err();
        assert!(
            r.reason.contains("not the active fallback") && r.reason.contains("forced eager"),
            "{r}"
        );
        // A clean note never vetoes; a veto memo does, for the program or for every program.
        let key = (
            host.kfd_unique_id.clone(),
            stack_hash(&host),
            program_binding_digest(&p),
        );
        let memo = |verdict, program: &str| {
            VetoMemo::new(
                &key.0,
                &key.1,
                program,
                verdict,
                VetoSource::Sentinel,
                "planted",
            )
        };
        record(&home, &memo(Verdict::Clean, &key.2)).unwrap();
        assert!(run(RedlineFallback::Active).is_ok());
        record(&home, &memo(Verdict::Veto, ANY_PROGRAM)).unwrap();
        let r = run(RedlineFallback::Active).unwrap_err();
        assert_eq!(r.scope, ParityScope::Load);
        assert!(r.reason.contains("veto memo"), "{r}");
        let _ = std::fs::remove_dir_all(&home);
        let home = veto_home("veto-program");
        record(&home, &memo(Verdict::Veto, &key.2)).unwrap();
        let ev = ParityEvidence {
            join: &join,
            redline: RedlineFallback::Active,
            placement: &vram_seen,
            veto_home: &home,
            policy: ParityPolicy::default(),
        };
        assert!(run_in(&p, &bare, &host, &vram, &ev, census).1.is_err());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn the_device_join_refuses_every_broken_leg() {
        let host = gfx1201_host();
        let good = join_for(&host);
        assert_eq!(check_device_join(&good, &host), Ok(()));
        let refuse = |edit: fn(&mut DeviceJoinFacts), needle: &str| {
            let mut f = good.clone();
            edit(&mut f);
            let e = check_device_join(&f, &host).unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        };
        refuse(|f| f.kfd_nodes.clear(), "no ROCr agent");
        refuse(
            |f| {
                let mut n = f.kfd_nodes[0].clone();
                n.node = 2;
                n.unique_id = 7;
                f.kfd_nodes.push(n);
            },
            "2 ROCr agents",
        );
        refuse(|f| f.kfd_nodes[0].unique_id = 0, "placeholder");
        refuse(|f| f.kfd_nodes[0].unique_id = u64::MAX, "placeholder");
        refuse(
            |f| {
                f.kfd_nodes.push(KfdGpuNode {
                    node: 2,
                    domain: 0,
                    location_id: 0x0400,
                    unique_id: f.kfd_nodes[0].unique_id,
                })
            },
            "more than one KFD node",
        );
        refuse(|f| f.kfd_nodes[0].unique_id ^= 1, "identity serial");
        refuse(|f| f.pci_unique_id = Some(1), "PCI unique_id");
        refuse(|f| f.pci_unique_id = None, "no readable PCI unique_id");
        refuse(|f| f.hip_bdf = "0000:44:00.0".into(), "identity bus");
        refuse(|f| f.hip_bdf = "nonsense".into(), "is not dddd:bb:dd.f");
        // The domain is part of the address.
        refuse(|f| f.kfd_nodes[0].domain = 1, "no ROCr agent");
        // Parsers.
        let props = "cpu_cores_count 0\nsimd_count 96\ndomain 0\nlocation_id 768\nunique_id 11400714819323198485\n";
        assert_eq!(
            parse_kfd_properties(1, props),
            Some(KfdGpuNode {
                node: 1,
                domain: 0,
                location_id: 768,
                unique_id: 11400714819323198485
            })
        );
        assert_eq!(
            parse_kfd_properties(0, "simd_count 0\ndomain 0\nlocation_id 0\nunique_id 0\n"),
            None
        );
        let fdinfo = "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t2048 KiB\ndrm-memory-gtt: 4 KiB\n";
        assert_eq!(
            parse_fdinfo_vram(fdinfo, "0000:03:00.0"),
            Some(("7".into(), 2 << 20))
        );
        assert_eq!(parse_fdinfo_vram(fdinfo, "0000:04:00.0"), None);
        assert_eq!(
            parse_fdinfo_vram(&fdinfo.replace("amdgpu", "i915"), "0000:03:00.0"),
            None
        );
    }

    #[test]
    fn the_owned_only_hazard_classes_follow_their_typed_policy() {
        let syms = [
            "embed",
            "inkling2_gemm_hilo_f32_r1_flat_gfx12",
            "inkling2_fz_attn_post_decode_f32_own_gfx11",
            "mq_rotate_x",
            "inkling2_fz_route_row_f32_own_gfx11",
            "moe_grouped_qt44_a8_sym_m1_gu",
        ];
        let p = parity_program("gfx1201", &syms);
        assert_eq!(
            crate::parity::owned_only_sites(&p),
            vec![
                (2, OwnedOnlyClass::TwinConsumerSmemRaw),
                (5, OwnedOnlyClass::FusedRouteRowM1Gu)
            ]
        );
        let census = census_for(&p, Some(profile(6, &[3])));
        let host = gfx1201_host();
        // Default: the scalar argument, after C1-C5 hold in code.
        let (_, d) = parity_with(&p, &host, census, ParityPolicy::default());
        assert_eq!(
            d.unwrap().parity.unwrap().owned_only_policy,
            OwnedOnlyClassPolicy::InterNodeByArgument
        );
        // Refuse, naming the first site and its class.
        let r = parity_with(
            &p,
            &host,
            census,
            ParityPolicy {
                owned_only: OwnedOnlyClassPolicy::Refuse,
                ..Default::default()
            },
        )
        .1
        .unwrap_err();
        assert!(
            r.reason.contains("boundary 2 (inkling2_gemm_hilo_f32_r1_flat_gfx12 -> inkling2_fz_attn_post_decode_f32_own_gfx11)")
                && r.reason.contains("owned-only hazard class")
                && r.reason.contains("OwnedOnlyClassPolicy::Refuse"),
            "{r}"
        );
        let with = |owned_only| ParityPolicy {
            owned_only,
            ..Default::default()
        };
        let (internode, a) = parity_with(
            &p,
            &host,
            census,
            with(OwnedOnlyClassPolicy::InterNodeByArgument),
        );
        let a = a.unwrap();
        assert_eq!(a.parity.as_ref().unwrap().owned_only_sites.len(), 2);
        assert_eq!(
            a.parity.as_ref().unwrap().owned_only_policy,
            OwnedOnlyClassPolicy::InterNodeByArgument
        );
        assert_eq!(internode.boundaries[2].visibility.acquire, Rung::InterNode);
        let (system, b) = parity_with(&p, &host, census, with(OwnedOnlyClassPolicy::SystemBarrier));
        let b = b.unwrap();
        for j in [2, 5] {
            assert_eq!(
                system.boundaries[j].visibility,
                Visibility {
                    wait_idle: true,
                    acquire: Rung::System,
                    pre_writer: false
                }
            );
        }
        // The census digest names the plan before the policy; every other boundary is unchanged.
        assert_eq!(
            a.parity.as_ref().unwrap().census_digest,
            b.parity.as_ref().unwrap().census_digest
        );
        for j in [0, 1, 3, 4] {
            assert_eq!(
                system.boundaries[j].visibility,
                internode.boundaries[j].visibility
            );
        }
    }

    const OWNED_ONLY_SYMS: [&str; 6] = [
        "embed",
        "inkling2_gemm_hilo_f32_r1_flat_gfx12",
        "inkling2_fz_attn_post_decode_f32_own_gfx11",
        "mq_rotate_x",
        "inkling2_fz_route_row_f32_own_gfx11",
        "moe_grouped_qt44_a8_sym_m1_gu",
    ];

    #[test]
    fn the_scalar_argument_is_checked_in_code_condition_by_condition() {
        let p = parity_program("gfx1201", &OWNED_ONLY_SYMS);
        let sites = crate::parity::owned_only_sites(&p);
        assert_eq!(sites.len(), 2);
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let comparator = gfx1201_admission_table(&bare).unwrap();
        let auth = pinned_gfx1201().unwrap();
        let (receipted, _) = attach_fresh(&comparator, &auth.table, "t").unwrap();
        let mut served = plan(&p, &receipted, RowPolicy::UnreceiptedSystem);
        apply_head_obligation(&p, &mut served);
        let hazard = hazard_resources(&p, &plan(&p, &comparator, RowPolicy::TierD));
        let active = RedlineFallback::Active;
        let check = |prog: &KernelProgram,
                     served: &Pm4Plan,
                     dw: &BTreeMap<String, Vec<u32>>,
                     hz: &BTreeSet<usize>,
                     rl: &RedlineFallback| {
            check_scalar_argument(prog, served, &sites, dw, hz, rl)
        };
        assert_eq!(
            check(&p, &served, &auth.rung_dwords, &hazard, &active),
            Ok(())
        );

        // C1, the pinned word: the VMEM-only 0x300 rung and any word without bit 7 or bit 8 refuse.
        let with_gcr = |gcr: u32| {
            let mut m = auth.rung_dwords.clone();
            *m.get_mut("wait_inter_node").unwrap().last_mut().unwrap() = gcr;
            m
        };
        for (gcr, bit) in [(0x300, "bit 7"), (0x100, "bit 7"), (0x1_0080, "bit 8")] {
            let e = check(&p, &served, &with_gcr(gcr), &hazard, &active).unwrap_err();
            assert!(e.starts_with("C1") && e.contains(bit), "{gcr:#x}: {e}");
        }
        let mut altered = auth.rung_dwords.clone();
        altered.get_mut("wait_inter_node").unwrap()[2] ^= 1;
        assert!(check(&p, &served, &altered, &hazard, &active)
            .unwrap_err()
            .contains("not the reviewed ACQUIRE_MEM packet"));
        let mut missing = auth.rung_dwords.clone();
        missing.remove("wait_inter_node");
        assert!(check(&p, &served, &missing, &hazard, &active)
            .unwrap_err()
            .starts_with("C1"));
        // gfx1100 needs bit 9 as well, and its pinned word has it; the same word on gfx1201 is fine without it.
        let x = pinned_gfx1100().unwrap();
        assert_eq!(
            check_inter_node_word("gfx1100", &x.rung_dwords["wait_inter_node"]),
            Ok(())
        );
        let mut no9 = x.rung_dwords["wait_inter_node"].clone();
        *no9.last_mut().unwrap() = 0x180;
        assert!(check_inter_node_word("gfx1100", &no9)
            .unwrap_err()
            .contains("bit 9"));
        assert_eq!(check_inter_node_word("gfx1201", &no9), Ok(()));
        let mut vmem_only = no9.clone();
        *vmem_only.last_mut().unwrap() = 0x300;
        assert!(check_inter_node_word("gfx1100", &vmem_only)
            .unwrap_err()
            .contains("bit 7"));
        assert!(check_inter_node_word("gfx1201", &vmem_only)
            .unwrap_err()
            .contains("bit 7"));

        // C1, the boundary: a RAW owned-only boundary with no acquire, no wait, or no RAW edge refuses.
        for (edit, needle) in [
            (
                (|s: &mut Pm4Plan| s.boundaries[2].visibility.acquire = Rung::None)
                    as fn(&mut Pm4Plan),
                "not a WaitIdle + acquire boundary",
            ),
            (
                |s| s.boundaries[2].visibility.wait_idle = false,
                "not a WaitIdle + acquire boundary",
            ),
            (|s| s.boundaries[5].edges.clear(), "carries no RAW edge"),
        ] {
            let mut weak = served.clone();
            edit(&mut weak);
            let e = check(&p, &weak, &auth.rung_dwords, &hazard, &active).unwrap_err();
            assert!(e.starts_with("C1") && e.contains(needle), "{e}");
        }
        // A System at the boundary is stronger and passes.
        let mut stronger = served.clone();
        stronger.boundaries[2].visibility.acquire = Rung::System;
        assert!(check(&p, &stronger, &auth.rung_dwords, &hazard, &active).is_ok());

        // C2: exact gfx1100 / gfx1201 only.
        let halo = parity_program("gfx1151", &OWNED_ONLY_SYMS);
        assert!(check(&halo, &served, &auth.rung_dwords, &hazard, &active)
            .unwrap_err()
            .starts_with("C2"));

        // C3: a resource of a pair that is not among the observed hazard resources.
        for &(j, _) in &sites {
            let mut hz = hazard.clone();
            let r = served.boundaries[j].edges[0].resource as usize;
            assert!(hz.remove(&r));
            let e = check(&p, &served, &auth.rung_dwords, &hz, &active).unwrap_err();
            assert!(
                e.starts_with("C3") && e.contains(&format!("resource {r}")),
                "{e}"
            );
        }

        // C4: Redline's retained PM4 is not live.
        let e = check(
            &p,
            &served,
            &auth.rung_dwords,
            &hazard,
            &RedlineFallback::Refused("forced eager".into()),
        )
        .unwrap_err();
        assert!(e.starts_with("C4") && e.contains("forced eager"), "{e}");

        // C5: a node of a pair without a code-object digest.
        let mut unbound = p.clone();
        unbound.nodes[1].kref = None;
        let e = check(&unbound, &served, &auth.rung_dwords, &hazard, &active).unwrap_err();
        assert!(e.starts_with("C5") && e.contains("node 1"), "{e}");
    }

    #[test]
    fn an_owned_only_pair_resource_outside_vram_refuses_under_the_scalar_argument() {
        let p = parity_program("gfx1201", &OWNED_ONLY_SYMS);
        let census = census_for(&p, Some(profile(6, &[3])));
        let host = gfx1201_host();
        let join = join_for(&host);
        let bare = CacheTable::for_arch("gfx1201").unwrap();
        let home = veto_home("pairs");
        // The resource the hilo -> attn_post pair communicates through (written by node 1, read by node 2).
        let pair = 0x7000_0000u64 + (2 << 24);
        let seen = |b: &Binding| {
            if b.base == pair {
                ObservedPlacement::NotVram("gtt".into())
            } else {
                ObservedPlacement::Vram
            }
        };
        let ev = ParityEvidence {
            join: &join,
            redline: RedlineFallback::Active,
            placement: &seen,
            veto_home: &home,
            policy: ParityPolicy::default(),
        };
        let r = run_in(&p, &bare, &host, &vram, &ev, census).1.unwrap_err();
        assert_eq!(r.scope, ParityScope::Load);
        assert!(r.reason.contains("is observed outside VRAM"), "{r}");
    }

    /// n0 loads A0, A1; the route-split visits (topk loads, prod stores): visits 0 and 1 store into a resource
    /// n0 loaded (a writer-side WAR), visit 2 stores a fresh one (a RAW alone).
    fn route_split_program() -> KernelProgram {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let x = |k: u64| 0x7000_0000 + (k << 24);
        let (a0, a1, b, c0, c1, c2, d) = (x(0), x(1), x(2), x(3), x(4), x(5), x(6));
        let one = |from: u64, to: u64| {
            launch(
                &[(0, from), (8, to)],
                16,
                vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])],
            )
        };
        let mut launches = vec![launch(
            &[(0, a0), (8, a1), (16, b)],
            24,
            vec![
                ptr(0, &[VmemLoad]),
                ptr(8, &[VmemLoad]),
                ptr(16, &[VmemStore]),
            ],
        )];
        launches.extend([
            one(b, c0),
            one(c0, a0),
            one(a0, c1),
            one(c1, a1),
            one(a1, c2),
            one(c2, d),
        ]);
        let symbols = [
            "embed",
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fz_route_prod_own_gfx11",
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fz_route_prod_own_gfx11",
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fz_route_prod_own_gfx11",
        ];
        for (l, s) in launches.iter_mut().zip(symbols) {
            l.symbol = s.into();
        }
        program_for("gfx1201", &launches)
    }

    #[test]
    fn off_the_origin_card_the_route_split_writer_side_boundaries_are_served_at_system() {
        let p = route_split_program();
        assert_eq!(
            crate::parity::classify_program(&p),
            Some((Codec::F16, RouteRow::Split))
        );
        let census = census_for(&p, None);
        assert_ne!(census.digest, census.non_origin_digest);
        // The pre-writer flag stays on the boundary (it is what the plan decided it for); the rung is System.
        let system = Visibility {
            wait_idle: true,
            acquire: Rung::System,
            pre_writer: true,
        };
        // The origin card keeps the relaxed row: InterNode at all three route boundaries.
        let (origin_plan, a) = parity_with(&p, &gfx1201_host(), census, ParityPolicy::default());
        let a = a.unwrap();
        let parity = a.parity.as_ref().unwrap();
        assert!(parity.origin && parity.route_split_system_sites.is_empty());
        for j in [2, 4, 6] {
            assert_eq!(
                origin_plan.boundaries[j].visibility.acquire,
                Rung::InterNode,
                "{j}"
            );
        }
        // A non-origin card: exactly the boundaries that carry a writer-side WAR (2 and 4) are System, the
        // RAW-only one (6) is not.
        let mut board = gfx1201_host();
        board.kfd_unique_id = "GPU-0123456789abcdef".into();
        let (served, a) = parity_with(&p, &board, census, ParityPolicy::default());
        let a = a.unwrap();
        let parity = a.parity.as_ref().unwrap();
        assert!(!parity.origin);
        assert_eq!(parity.route_split_system_sites, vec![2, 4]);
        assert_eq!(
            parity.census_digest,
            std::str::from_utf8(&census.non_origin_digest).unwrap()
        );
        for j in [2, 4] {
            assert_eq!(served.boundaries[j].visibility, system, "{j}");
            assert!(served.boundaries[j]
                .edges
                .iter()
                .any(|e| e.hazard == Hazard::WarPreWriter));
        }
        assert_eq!(served.boundaries[6].visibility.acquire, Rung::InterNode);
        let system_boundaries: Vec<usize> = (1..served.boundaries.len())
            .filter(|&j| served.boundaries[j].visibility.acquire == Rung::System)
            .collect();
        assert_eq!(system_boundaries, vec![2, 4]);
        // The origin plan (InterNode there) is refused off the origin card by its digest, and the lowered
        // plan is refused on the origin card.
        let e = check_census_on(&p, &origin_plan, census, false).unwrap_err();
        assert!(
            e.reason.contains("is not pinned") && e.reason.contains("off the origin card"),
            "{e}"
        );
        assert!(check_census_on(&p, &served, census, false).is_ok());
        assert!(check_census_on(&p, &origin_plan, census, true).is_ok());
        assert!(check_census_on(&p, &served, census, true).is_err());
        // One of the two planted back to InterNode after the lowering is refused off the origin card.
        let mut planted = served.clone();
        planted.boundaries[4].visibility.acquire = Rung::InterNode;
        assert!(check_census_on(&p, &planted, census, false).is_err());
    }

    #[test]
    fn an_isolated_independent_pair_attaches_under_the_census_and_a_weaker_than_redline_gap_does_not(
    ) {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        // write K; write V; read K and V (the Q8 adjacent-writer shape).
        let x = |k: u64| 0x7000_0000 + (k << 24);
        let mut launches: Vec<_> = (0..2u64)
            .map(|k| launch(&[(8, x(k))], 16, vec![ptr(8, &[VmemStore])]))
            .collect();
        launches.push(launch(
            &[(0, x(0)), (8, x(1))],
            16,
            vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemLoad])],
        ));
        for (l, s) in launches
            .iter_mut()
            .zip(["inkling2_fz_route_row_f32_own_gfx11", "b", "c"])
        {
            l.symbol = s.into();
        }
        let p = program_for("gfx1201", &launches);
        let host = gfx1201_host();
        // ExactOrigin refuses the gap (this profile is not an approved one); parity admits it where
        // Redline has no wait either.
        assert!(origin(&p, &host).unwrap_err().contains("boundary 1"));
        let independent = RedlineProfile {
            nodes: 3,
            system: &[],
            empty: &[1],
            no_site: &[],
        };
        let census = census_for(&p, Some(independent));
        let (served, a) = parity_with(&p, &host, census, ParityPolicy::default());
        a.unwrap();
        assert!(served.boundaries[1].visibility.is_empty());
        // Where Redline waits, the empty boundary is weaker than Redline's word.
        let census = census_for(&p, Some(profile(3, &[])));
        let r = parity_with(&p, &host, census, ParityPolicy::default())
            .1
            .unwrap_err();
        assert!(
            r.reason
                .contains("boundary 1 (inkling2_fz_route_row_f32_own_gfx11 -> b)")
                && r.reason.contains("weaker than Redline"),
            "{r}"
        );
    }

    #[test]
    fn the_writer_side_row_is_held_to_redline_off_origin_unless_the_typed_flag_relaxes_it() {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        // n0 loads A stores B; n1 stores A (WAR + WarPreWriter); n2 loads A.
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let (a, b) = (0x7000_0000, 0x7100_0000);
        let mut launches = vec![
            launch(&[(0, a), (8, b)], 16, two),
            launch(&[(8, a)], 16, vec![ptr(8, &[VmemStore])]),
            launch(&[(0, a)], 16, vec![ptr(0, &[VmemLoad])]),
        ];
        for (l, s) in launches
            .iter_mut()
            .zip(["inkling2_fz_route_row_f32_own_gfx11", "w", "r"])
        {
            l.symbol = s.into();
        }
        let p = program_for("gfx1201", &launches);
        let host = gfx1201_host();
        // A hypothetical Redline tape that keeps System at the writer-side boundary.
        let census = census_for(&p, Some(profile(3, &[1])));
        let r = parity_with(&p, &host, census, ParityPolicy::default())
            .1
            .unwrap_err();
        assert!(
            r.reason
                .contains("boundary 1 (inkling2_fz_route_row_f32_own_gfx11 -> w)")
                && r.reason.contains("weaker than Redline"),
            "{r}"
        );
        let relaxed = ParityPolicy {
            writer_row: WriterRowOffOrigin::Relaxed,
            ..Default::default()
        };
        let (served, ok) = parity_with(&p, &host, census, relaxed);
        assert!(ok.unwrap().parity.unwrap().writer_row_relaxed);
        assert_eq!(served.boundaries[1].visibility.acquire, Rung::InterNode);
    }

    #[test]
    fn gfx1100_fused_refuses_under_parity_and_the_split_pins_are_what_the_census_says() {
        // The XTX, the lab-only fused program: every other leg passes (the pinned gfx1100 host is its own
        // class), the census (no fused capture) refuses.
        let p = parity_program("gfx1100", &SYMS);
        let host = pinned_gfx1100().unwrap().probed;
        let join = join_for(&host);
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let home = veto_home("gfx1100");
        let ev = ParityEvidence {
            join: &join,
            redline: RedlineFallback::Active,
            placement: &vram_seen,
            veto_home: &home,
            policy: ParityPolicy::default(),
        };
        let r = plan_with_redline_parity(&p, &bare, &host, &vram, &ev)
            .1
            .unwrap_err();
        assert!(
            r.reason
                .contains("no parity census digest is pinned for gfx1100"),
            "{r}"
        );
        // The fused gfx1100 cells (lab-only program) stay EMPTY with no Redline census.
        for c in crate::parity::PINNED_CENSUS
            .iter()
            .filter(|c| c.arch == "gfx1100" && c.route == RouteRow::Fused)
        {
            assert!(c.owned_digests.is_empty() && c.redline.is_none(), "{c:?}");
        }
        // The compiled pins: the gfx1201 values (Q8 and F16, fused and split; the split cells also hold their qt49 gate/up
        // digest) and the two gfx1100 split values.
        let pins: Vec<_> = crate::parity::PINNED_CENSUS
            .iter()
            .filter(|c| !c.owned_digests.is_empty())
            .map(|c| (c.arch, c.codec, c.route, c.owned_digests.to_vec()))
            .collect();
        assert_eq!(
            pins.iter()
                .filter(|p| p.0 == "gfx1201")
                .cloned()
                .collect::<Vec<_>>(),
            vec![
                (
                    "gfx1201",
                    Codec::Q8,
                    RouteRow::Fused,
                    vec!["8b77ea5e69f9134f0ab58511b92d81921b17f27c50021b227209a24e12aad2b1"]
                ),
                (
                    "gfx1201",
                    Codec::Q8,
                    RouteRow::Split,
                    vec![
                        "dae3eb1c8be428705f6fa9714bb3161fe5818c6e3f2c6d29d8465d0dc4852fb8",
                        "3b8a55bf80411abc175c53046c3b053cc5cbd00aab15eef0372f6c1a743e5acc"
                    ]
                ),
                (
                    "gfx1201",
                    Codec::F16,
                    RouteRow::Fused,
                    vec!["0a23d201af5e7cc81e44f9baa2453b99431c0c239f105cbb2c73189eaa3d71cb"]
                ),
                (
                    "gfx1201",
                    Codec::F16,
                    RouteRow::Split,
                    vec![
                        "3c6b174070097222df9b05f09be2e3d3b02771608f36f005d61197cd5e07d0c1",
                        "4eba40893587dda12bad3e1baa7a6a4a781db4288fbed392b9b518d2308c3c07"
                    ]
                ),
            ]
        );
        // gfx1100: the split programs (the served route) are pinned; the lab-only fused program is not.
        let x1100: Vec<_> = crate::parity::PINNED_CENSUS
            .iter()
            .filter(|c| c.arch == "gfx1100")
            .map(|c| (c.codec, c.route, c.owned_digests.len(), c.redline.is_some()))
            .collect();
        assert_eq!(
            x1100,
            vec![
                (Codec::F16, RouteRow::Fused, 0, false),
                (Codec::F16, RouteRow::Split, 2, true),
                (Codec::Q8, RouteRow::Fused, 0, false),
                (Codec::Q8, RouteRow::Split, 2, true),
            ]
        );
    }

    #[test]
    fn exact_origin_is_untouched_by_the_parity_authority() {
        // The v1 pins and tables.
        assert!(G4_GFX1100_SHA256.starts_with("da2cf3b4"));
        assert!(G4_GFX1201_SHA256.starts_with("d16ab04e"));
        assert_eq!(GFX1100.sha256, G4_GFX1100_SHA256);
        assert_eq!(GFX1201.sha256, G4_GFX1201_SHA256);
        // An origin attach reports ExactOrigin and the railgun-g4 signer, with no parity record.
        let a = origin(&chain_for("gfx1201"), &gfx1201_host()).unwrap();
        assert_eq!(
            (a.authority, a.signer.as_str(), a.parity.is_none()),
            (AttachAuthority::ExactOrigin, "railgun-g4", true)
        );
    }
}
