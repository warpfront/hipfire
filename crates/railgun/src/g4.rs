// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Pinned G4 silicon receipts (design §5 G4) and their verified attach.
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
use crate::plan::{plan, CacheTable, G4Table, Hazard, Pm4Plan, RowPolicy, Rung};
use crate::Binding;

/// SHA-256 of the pinned gfx1100 G4 table (requalification, 2026-11-30).
pub const G4_GFX1100_SHA256: &str =
    "da2cf3b480fed8cdc280f2719ceb62c7a565b48768a3b8723e48cc0a5a58ba1a";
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
        let absent = || "absent".to_owned();
        let firmware = FIRMWARE
            .iter()
            .map(|n| {
                let v = read(&format!("{device}/fw_version/{n}_fw_version"))
                    .unwrap_or_else(|_| absent());
                (n.to_string(), v)
            })
            .collect();
        let amdgpu_params = AMDGPU_PARAMS
            .iter()
            .map(|n| {
                let v = read(&format!("/sys/module/amdgpu/parameters/{n}"))
                    .unwrap_or_else(|_| absent());
                (n.to_string(), v)
            })
            .collect();
        let queue_env = QUEUE_ENV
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
    for (row, rung, control) in BACKING {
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
        rung_dwords.insert(rung.to_owned(), a.dwords.clone());
    }
    Ok(Authenticated {
        sha256: pin.to_owned(),
        probed,
        table: parsed,
        evidence,
        rung_dwords,
    })
}

/// The pinned gfx1100 table, authenticated.
pub fn pinned_gfx1100() -> Result<Authenticated, String> {
    authenticate(
        GFX1100_TABLE,
        G4_GFX1100_SHA256,
        GFX1100_SIG,
        ALLOWED_SIGNERS,
        GFX1100_INVOCATIONS,
    )
}

/// A FRESH copy of `bare` (the unreceipted gfx1100 table) with the pinned
/// receipts attached, after authentication and the live-stack check. Only
/// a verified `Ok(4)` yields it; a partial or failed attach is discarded.
fn attached_gfx1100(
    bare: &CacheTable,
    host: &G4HostIdentity,
) -> Result<(CacheTable, G4Attach), String> {
    if bare.arch != "gfx1100" || bare.rows.iter().any(|r| r.g4_receipt.is_some()) {
        return Err("the base table must be gfx1100's unreceipted table".into());
    }
    let auth = pinned_gfx1100()?;
    let differ = host.mismatches(&auth.probed);
    if !differ.is_empty() {
        return Err(format!(
            "live stack is not the G4 probe stack: {}",
            differ.join("; ")
        ));
    }
    let mut fresh = bare.clone();
    let source = format!("railgun/receipts/g4/gfx1100 sha256={}", auth.sha256);
    let rows = fresh.attach_receipts(&auth.table, &source, G4_MIN_TRIALS)?;
    if rows != 4 || fresh.rows.len() != 4 {
        return Err(format!(
            "pinned G4 table backs {rows}/{} rows",
            fresh.rows.len()
        ));
    }
    let attach = G4Attach {
        table_sha256: auth.sha256,
        signer: PRINCIPAL.to_owned(),
        rows,
        host: host.clone(),
        evidence: auth.evidence,
        rung_dwords: auth.rung_dwords,
        domain_resources: 0,
    };
    Ok((fresh, attach))
}

/// Plan `program` under the unreceipted table `bare` with the pinned G4
/// receipts. Admitted only when:
/// * the table authenticates and `host` is its probe stack ([`authenticate`]);
/// * every mutable hazard resource (on an edge, or written by a node) is
///   `HipMallocDeviceLocal` by `backing`;
/// * the plan is a **full dependent trace**: equal to the
///   [`RowPolicy::TierD`] (Redline-equivalent) plan boundary by boundary
///   (visibility, edges, op stream), one segment, a RAW edge and
///   `WaitIdle + InterNode` at every non-entry boundary. A bare pre-writer
///   `WaitIdle` orders but does not invalidate, so no boundary may be
///   decided without a RAW edge.
///
/// Otherwise the [`RowPolicy::UnreceiptedSystem`] plan of `bare` and the
/// reason; the receipted table is never published.
pub fn plan_with_pinned_g4(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
    backing: &dyn Fn(&Binding) -> G4Backing,
) -> (Pm4Plan, Result<G4Attach, String>) {
    let strict = || plan(program, bare, RowPolicy::UnreceiptedSystem);
    if bare.arch != program.arch {
        return (strict(), Err("table arch is not the program arch".into()));
    }
    let (receipted, mut attach) = match attached_gfx1100(bare, host) {
        Ok(a) => a,
        Err(e) => return (strict(), Err(e)),
    };
    let tier_d = plan(program, bare, RowPolicy::TierD);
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
        if let G4Backing::Other(why) = backing(binding) {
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
    let candidate = plan(program, &receipted, RowPolicy::UnreceiptedSystem);
    match full_dependent_trace(&candidate, &tier_d) {
        Ok(()) => (candidate, Ok(attach)),
        Err(e) => (strict(), Err(format!("G4 attach refused: {e}"))),
    }
}

fn full_dependent_trace(candidate: &Pm4Plan, tier_d: &Pm4Plan) -> Result<(), String> {
    let n = tier_d.boundaries.len();
    if !candidate.is_single_segment(n) || !tier_d.is_single_segment(n) {
        return Err("not one PM4 segment".into());
    }
    if candidate.boundaries.len() != n {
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
        if !(v.wait_idle && v.acquire == Rung::InterNode) {
            return Err(format!("boundary {j} is {v:?}, not WaitIdle + InterNode"));
        }
        if !c.edges.iter().any(|e| e.hazard == Hazard::Raw) {
            return Err(format!("boundary {j} has no RAW edge"));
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
}
