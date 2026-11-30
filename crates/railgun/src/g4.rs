// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Pinned G4 silicon receipts (design §5 G4) and their verified attach.
//!
//! The one pinned table is exact gfx1100's: `receipts/g4/gfx1100/
//! cache-table.gfx1100.json`, written by `examples/g4_probe` on a 7900 XTX
//! on 2026-11-02 from probe
//! commit `edf212340b`, 2^20 trials per (row, rung), merged from 17 probe
//! invocations, signed SSHSIG `railgun-g4` by `railgun-g4`. Every row
//! the gfx1100 [`CacheTable`] uses is backed at its own rung (RAW ←
//! `raw_vmem`+`raw_smem`, WAR ← `war`, WAW ← `waw` at `wait_inter_node`;
//! WAR pre-writer ← `war_pre_writer` at `wait`), 0 stale; the next-weaker
//! rung is stale for both RAW rows.
//!
//! [`plan_with_pinned_g4`] attaches it only when, at attach:
//! * the compiled-in bytes hash to [`G4_GFX1100_SHA256`];
//! * the SSHSIG signature verifies (Ed25519 over the `railgun-g4` namespace,
//!   SHA-512 message hash) under the pinned `allowed_signers` key;
//! * the running host's identity equals the table's: arch, KFD unique id,
//!   PCI bus, kernel release, amdgpu module version, ROCm version;
//! * all four rows attach;
//! * the plan is a full dependent trace: identical (boundaries, edges, op
//!   stream) to the `TierD` plan, one segment, a RAW edge and
//!   `WaitIdle + InterNode` at every non-entry boundary. Every other plan
//!   shape stays on the strict `UnreceiptedSystem` lowering.
//!
//! The table carries no CP firmware identity (the probe did not record it).
//! [`G4HostIdentity::firmware`] records the live ME/MEC/PFP/RLC versions with
//! every attach so a receipt names the firmware it ran under; it is not
//! compared. A receipt never lowers the plan-guard floor: it moves a gfx1100
//! row from the strict lowering (`WaitIdle + System`) to the row's own
//! Redline-parity rung (`WaitIdle + InterNode`, or the bare `WaitIdle`
//! pre-writer row), byte-identical to [`crate::plan::RowPolicy::TierD`].

use base64::Engine;
use serde::Serialize;
use sha2::{Digest, Sha256, Sha512};

use crate::kernel::KernelProgram;
use crate::plan::{plan, CacheTable, G4Table, Hazard, Pm4Plan, RowPolicy, Rung};

/// SHA-256 of the pinned gfx1100 G4 table.
pub const G4_GFX1100_SHA256: &str =
    "a313f28bc483b468118f43d3a951f28ef3db8caf8f47b4286ed55249f484ab25";
/// Trials a probe row needs at the table rung to back a row.
pub const G4_MIN_TRIALS: u64 = 1 << 20;

const GFX1100_TABLE: &[u8] = include_bytes!("../receipts/g4/gfx1100/cache-table.gfx1100.json");
const GFX1100_SIG: &str = include_str!("../receipts/g4/gfx1100/cache-table.gfx1100.json.sig");
const ALLOWED_SIGNERS: &str = include_str!("../receipts/g4/gfx1100/allowed_signers");
const NAMESPACE: &str = "railgun-g4";
const PRINCIPAL: &str = "railgun-g4";

/// The identity a G4 table was probed under, or a host's live identity.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct G4HostIdentity {
    pub arch: String,
    pub kfd_unique_id: String,
    pub bus: String,
    pub kernel: String,
    pub amdgpu_module_version: String,
    pub rocm_version: String,
    /// `(name, version)` of the live CP firmware (`fw_version/*_fw_version`);
    /// recorded, not compared (the probe table has none).
    #[serde(default)]
    pub firmware: Vec<(String, String)>,
}

impl G4HostIdentity {
    /// The live identity of the `arch` device at PCI address `bus`
    /// (`dddd:bb:dd.f`), read from sysfs and procfs the way `g4_probe` did.
    pub fn read_live(arch: &str, bus: &str) -> Result<Self, String> {
        let read = |p: &str| {
            std::fs::read_to_string(p)
                .map(|s| s.trim().to_owned())
                .map_err(|e| format!("{p}: {e}"))
        };
        let first = |paths: &[&str]| paths.iter().find_map(|p| read(p).ok());
        let device = format!("/sys/bus/pci/devices/{bus}");
        let unique = read(&format!("{device}/unique_id"))?;
        let driver = match first(&["/sys/module/amdgpu/version"]) {
            Some(v) if !v.is_empty() => v,
            _ => format!("srcversion:{}", read("/sys/module/amdgpu/srcversion")?),
        };
        let rocm = first(&["/opt/rocm/.info/version", "/opt/rocm/core/.info/version"])
            .ok_or("no ROCm version file under /opt/rocm")?;
        let mut firmware = Vec::new();
        for name in ["me", "mec", "mec2", "pfp", "rlc"] {
            if let Ok(v) = read(&format!("{device}/fw_version/{name}_fw_version")) {
                firmware.push((name.to_owned(), v));
            }
        }
        Ok(Self {
            arch: arch.to_owned(),
            kfd_unique_id: format!("GPU-{unique}"),
            bus: bus.to_owned(),
            kernel: read("/proc/sys/kernel/osrelease")?,
            amdgpu_module_version: driver,
            rocm_version: rocm,
            firmware,
        })
    }

    /// Fields of `self` that differ from `probed` (firmware excluded).
    fn mismatches(&self, probed: &Self) -> Vec<String> {
        let fields = [
            ("arch", &self.arch, &probed.arch),
            ("kfd_unique_id", &self.kfd_unique_id, &probed.kfd_unique_id),
            ("bus", &self.bus, &probed.bus),
            ("kernel", &self.kernel, &probed.kernel),
            (
                "amdgpu_module_version",
                &self.amdgpu_module_version,
                &probed.amdgpu_module_version,
            ),
            ("rocm_version", &self.rocm_version, &probed.rocm_version),
        ];
        fields
            .iter()
            .filter(|(_, live, table)| live != table)
            .map(|(name, live, table)| format!("{name}: host {live:?}, table {table:?}"))
            .collect()
    }
}

/// What a verified attach admitted.
#[derive(Clone, Debug, Serialize)]
pub struct G4Attach {
    pub table_sha256: String,
    pub signer: String,
    pub rows: usize,
    pub host: G4HostIdentity,
}

#[derive(serde::Deserialize)]
struct PinnedTable {
    identity: G4HostIdentity,
}

/// The identity block of the pinned gfx1100 table (the host it was probed on).
pub fn pinned_gfx1100_identity() -> G4HostIdentity {
    serde_json::from_slice::<PinnedTable>(GFX1100_TABLE)
        .expect("the pinned gfx1100 G4 table parses")
        .identity
}

impl CacheTable {
    /// Attach the pinned gfx1100 G4 table after verifying its digest, its
    /// signature and that `host` is the identity it was probed under. Every
    /// failure leaves `self` unreceipted (strict lowering) and is an error.
    pub(crate) fn attach_pinned_g4(&mut self, host: &G4HostIdentity) -> Result<G4Attach, String> {
        if self.arch != "gfx1100" {
            return Err(format!("no pinned G4 table for {}", self.arch));
        }
        verify_pinned(GFX1100_TABLE, GFX1100_SIG, ALLOWED_SIGNERS)?;
        let probed = pinned_gfx1100_identity();
        let differ = host.mismatches(&probed);
        if !differ.is_empty() {
            return Err(format!(
                "host is not the G4 probe identity: {}",
                differ.join("; ")
            ));
        }
        let probe: G4Table = serde_json::from_slice(GFX1100_TABLE).map_err(|e| e.to_string())?;
        let mut attached = self.clone();
        let source = format!("railgun/receipts/g4/gfx1100 sha256={G4_GFX1100_SHA256}");
        let rows = attached.attach_receipts(&probe, &source, G4_MIN_TRIALS)?;
        if rows != attached.rows.len() {
            return Err(format!(
                "pinned G4 table backs {rows}/{} rows",
                attached.rows.len()
            ));
        }
        *self = attached;
        Ok(G4Attach {
            table_sha256: G4_GFX1100_SHA256.to_owned(),
            signer: PRINCIPAL.to_owned(),
            rows,
            host: host.clone(),
        })
    }
}

/// Plan `program` under the unreceipted table `bare` with the pinned G4
/// receipts, admitted only for a **full dependent trace**: the receipted
/// strict plan must equal the [`RowPolicy::TierD`] (Redline-equivalent) plan
/// boundary by boundary (visibility and edges, hence the emitted op stream),
/// in one segment, with a RAW edge at every non-entry boundary and every one
/// of them `WaitIdle + InterNode`. A bare pre-writer `WaitIdle` orders but
/// does not invalidate, so a plan with any boundary decided without a RAW
/// edge is outside what the receipt admits. Any refusal (arch, digest,
/// signature, host identity, plan shape) returns the
/// [`RowPolicy::UnreceiptedSystem`] plan and the reason.
pub fn plan_with_pinned_g4(
    program: &KernelProgram,
    bare: &CacheTable,
    host: &G4HostIdentity,
) -> (Pm4Plan, Result<G4Attach, String>) {
    let strict = || plan(program, bare, RowPolicy::UnreceiptedSystem);
    if bare.rows.iter().any(|r| r.g4_receipt.is_some()) || bare.arch != program.arch {
        return (
            strict(),
            Err("the base table must be the program arch's unreceipted table".into()),
        );
    }
    let mut receipted = bare.clone();
    let attach = match receipted.attach_pinned_g4(host) {
        Ok(a) => a,
        Err(e) => return (strict(), Err(e)),
    };
    let candidate = plan(program, &receipted, RowPolicy::UnreceiptedSystem);
    match full_dependent_trace(&candidate, &plan(program, bare, RowPolicy::TierD)) {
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

/// `table` hashes to the pin and `armored` is a valid SSHSIG over it by the
/// `allowed` signer in the `railgun-g4` namespace.
fn verify_pinned(table: &[u8], armored: &str, allowed: &str) -> Result<(), String> {
    let digest = hex(&Sha256::digest(table));
    if digest != G4_GFX1100_SHA256 {
        return Err(format!(
            "G4 table sha256 {digest} is not the pin {G4_GFX1100_SHA256}"
        ));
    }
    let signer_key = allowed_key(allowed)?;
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

    #[test]
    fn the_pinned_table_verifies_and_tampering_refuses() {
        verify_pinned(GFX1100_TABLE, GFX1100_SIG, ALLOWED_SIGNERS).unwrap();
        let mut bad = GFX1100_TABLE.to_vec();
        let at = bad.len() / 2;
        bad[at] ^= 1;
        assert!(verify_pinned(&bad, GFX1100_SIG, ALLOWED_SIGNERS)
            .unwrap_err()
            .contains("is not the pin"));
        // A valid-looking signature by another key refuses.
        let other = ALLOWED_SIGNERS.replacen("AAAAIDFQ", "AAAAIDFR", 1);
        assert!(verify_pinned(GFX1100_TABLE, GFX1100_SIG, &other).is_err());
        // A flipped signature byte refuses.
        let mut blob = sshsig_blob(GFX1100_SIG).unwrap();
        let last = blob.len() - 1;
        blob[last] ^= 1;
        let armored = format!(
            "-----BEGIN SSH SIGNATURE-----\n{}\n-----END SSH SIGNATURE-----\n",
            base64::engine::general_purpose::STANDARD.encode(&blob)
        );
        assert!(verify_pinned(GFX1100_TABLE, &armored, ALLOWED_SIGNERS)
            .unwrap_err()
            .contains("does not verify"));
    }

    #[test]
    fn the_probe_identity_attaches_four_rows_and_any_other_host_refuses() {
        let host = pinned_gfx1100_identity();
        assert!(!host.kfd_unique_id.is_empty());
        let mut table = CacheTable::for_arch("gfx1100").unwrap();
        let attach = table.attach_pinned_g4(&host).unwrap();
        assert_eq!(attach.rows, 4);
        assert!(table.rows.iter().all(|r| r
            .g4_receipt
            .as_deref()
            .is_some_and(|s| s.contains(G4_GFX1100_SHA256))));
        for (field, edit) in [
            (
                "kernel",
                (|h: &mut G4HostIdentity| h.kernel.push('x')) as fn(&mut _),
            ),
            ("amdgpu_module_version", |h| {
                h.amdgpu_module_version.push('x')
            }),
            ("kfd_unique_id", |h| h.kfd_unique_id.push('x')),
            ("bus", |h| h.bus = "0000:66:00.0".into()),
            ("rocm_version", |h| h.rocm_version = "7.2.0".into()),
        ] {
            let mut other = host.clone();
            edit(&mut other);
            let mut t = CacheTable::for_arch("gfx1100").unwrap();
            let e = t.attach_pinned_g4(&other).unwrap_err();
            assert!(e.contains(field), "{field}: {e}");
            assert!(t.rows.iter().all(|r| r.g4_receipt.is_none()), "{field}");
        }
        // Firmware is recorded, never compared.
        let mut fw = host.clone();
        fw.firmware = vec![("mec".into(), "0x000001f0".into())];
        CacheTable::for_arch("gfx1100")
            .unwrap()
            .attach_pinned_g4(&fw)
            .unwrap();
        // No pinned table for another arch.
        assert!(CacheTable::for_arch("gfx1201")
            .unwrap()
            .attach_pinned_g4(&host)
            .is_err());
    }

    fn program(launches: &[crate::kernel::LaunchRecord]) -> KernelProgram {
        crate::kernel::author("gfx1100", launches)
    }

    /// n_k loads X_k stores X_{k+1}: RAW at every boundary.
    #[test]
    fn a_full_dependent_trace_attaches_and_equals_the_tier_d_plan() {
        use crate::kernel::tests::{launch, ptr};
        use crate::kernel::MemClass::*;
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let x = |k: u64| 0x7000_0000 + (k << 24);
        let p = program(
            &(0..6)
                .map(|k| launch(&[(0, x(k)), (8, x(k + 1))], 16, two.clone()))
                .collect::<Vec<_>>(),
        );
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &pinned_gfx1100_identity());
        assert_eq!(attach.unwrap().rows, 4);
        let tier_d = plan(&p, &bare, RowPolicy::TierD);
        let ops = |p: &Pm4Plan| p.segment_ops(&p.segments[0]);
        assert_eq!(ops(&pl), ops(&tier_d));
        assert_eq!(pl.rows_used, tier_d.rows_used);
        // Positive control: the unreceipted strict plan differs.
        assert_ne!(
            ops(&plan(&p, &bare, RowPolicy::UnreceiptedSystem)),
            ops(&tier_d)
        );
        // Another host refuses and stays strict.
        let mut other = pinned_gfx1100_identity();
        other.kernel.push('x');
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &other);
        assert!(attach.is_err());
        assert_eq!(
            ops(&pl),
            ops(&plan(&p, &bare, RowPolicy::UnreceiptedSystem))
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
        let bare = CacheTable::for_arch("gfx1100").unwrap();
        let (pl, attach) = plan_with_pinned_g4(&p, &bare, &pinned_gfx1100_identity());
        let e = attach.unwrap_err();
        assert!(e.contains("refused"), "{e}");
        let strict = plan(&p, &bare, RowPolicy::UnreceiptedSystem);
        assert_eq!(
            pl.segment_ops(&pl.segments[0]),
            strict.segment_ops(&strict.segments[0])
        );
    }
}
