// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The local G4 veto memo: the one record both veto producers write and the
//! owned-decode load path reads (G4-PORTABLE-VERDICT §4, authority 3).
//!
//! Producers: the bitwise self-check on the first owned-eligible load
//! ([`VetoSource::SelfCheck`]) and `hipfire qualify --g4`'s sentinel probe
//! ([`VetoSource::Sentinel`], `railgun::g4_sentinel`). A memo is a record, not
//! an authority: it can only *refuse* owned decode, and a `clean` note never
//! admits anything. Deleting the file re-runs the check.
//!
//! # Format (`railgun.g4.veto.v1`)
//!
//! One JSON file per key under `<home>/g4-veto/`, where `<home>` is
//! `hipfire_config::hipfire_home()` (the caller passes it; this module touches
//! no environment):
//!
//! ```text
//! <home>/g4-veto/<device_uid>.<stack_hash>.<program>.json
//! { "schema": "railgun.g4.veto.v1",
//!   "device_uid": "GPU-…",        // KFD unique id
//!   "stack_hash": "<64 hex>",     // [`stack_hash`] of the live G4HostIdentity
//!   "program": "<64 hex>|*",      // owned program digest; `*` = every program
//!   "verdict": "veto" | "clean",
//!   "source": "self_check" | "sentinel",
//!   "recorded_unix": <u64>,
//!   "detail": "<one line>" }
//! ```
//!
//! The sentinel exercises silicon, not one program, so it writes
//! [`ANY_PROGRAM`]; a self-check writes the real program digest.
//! [`vetoed`] looks up both keys and returns the first `veto`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::g4::G4HostIdentity;

/// Memo schema tag.
pub const SCHEMA: &str = "railgun.g4.veto.v1";
/// Directory under the hipfire home.
pub const DIR: &str = "g4-veto";
/// Program key of a memo that covers every program on the (device, stack).
pub const ANY_PROGRAM: &str = "*";

/// What a memo says. `Clean` is a note: it never admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Veto,
    Clean,
}

/// Which check wrote the memo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VetoSource {
    SelfCheck,
    Sentinel,
}

/// One memo.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VetoMemo {
    pub schema: String,
    pub device_uid: String,
    pub stack_hash: String,
    pub program: String,
    pub verdict: Verdict,
    pub source: VetoSource,
    pub recorded_unix: u64,
    pub detail: String,
}

impl VetoMemo {
    pub fn new(
        device_uid: &str,
        stack_hash: &str,
        program: &str,
        verdict: Verdict,
        source: VetoSource,
        detail: &str,
    ) -> Self {
        Self {
            schema: SCHEMA.into(),
            device_uid: device_uid.into(),
            stack_hash: stack_hash.into(),
            program: program.into(),
            verdict,
            source,
            recorded_unix: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            detail: detail.lines().next().unwrap_or("").into(),
        }
    }
}

/// SHA-256 (hex) of the live stack: every [`G4HostIdentity`] field except the
/// per-board `kfd_unique_id` (it is the memo key's first component) and the
/// slot-dependent `bus`.
pub fn stack_hash(host: &G4HostIdentity) -> String {
    let mut h = host.clone();
    h.kfd_unique_id.clear();
    h.bus.clear();
    // Struct field order and BTreeMap order make this serialization canonical.
    let bytes = serde_json::to_vec(&h).expect("G4HostIdentity serializes");
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn component(s: &str) -> String {
    let c: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else if c == '*' {
                'X'
            } else {
                '_'
            }
        })
        .collect();
    if c.is_empty() {
        "_".into()
    } else {
        c
    }
}

/// The memo file for a key.
pub fn memo_path(home: &Path, uid: &str, stack_hash: &str, program: &str) -> PathBuf {
    home.join(DIR).join(format!(
        "{}.{}.{}.json",
        component(uid),
        component(stack_hash),
        component(program)
    ))
}

/// Write `memo` (atomically: temp file, then rename). A later memo for the
/// same key replaces an earlier one.
pub fn record(home: &Path, memo: &VetoMemo) -> Result<PathBuf, String> {
    let path = memo_path(home, &memo.device_uid, &memo.stack_hash, &memo.program);
    let dir = path.parent().ok_or("memo path has no parent")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let tmp = path.with_extension(format!("json.tmp{}", std::process::id()));
    let body = serde_json::to_vec_pretty(memo).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// The memo for exactly this key, if one exists and parses (an unreadable or
/// foreign file is "no memo": the check re-runs).
pub fn read(home: &Path, uid: &str, stack_hash: &str, program: &str) -> Option<VetoMemo> {
    let bytes = std::fs::read(memo_path(home, uid, stack_hash, program)).ok()?;
    let memo: VetoMemo = serde_json::from_slice(&bytes).ok()?;
    (memo.schema == SCHEMA
        && memo.device_uid == uid
        && memo.stack_hash == stack_hash
        && memo.program == program)
        .then_some(memo)
}

/// The veto that applies to `program` on this (device, stack): the exact-key
/// memo, else the [`ANY_PROGRAM`] memo, whichever says `veto`.
pub fn vetoed(home: &Path, uid: &str, stack_hash: &str, program: &str) -> Option<VetoMemo> {
    [program, ANY_PROGRAM]
        .into_iter()
        .filter_map(|p| read(home, uid, stack_hash, p))
        .find(|m| m.verdict == Verdict::Veto)
}

/// Memos by file name, for listing.
pub fn list(home: &Path) -> BTreeMap<String, VetoMemo> {
    let mut out = BTreeMap::new();
    if let Ok(rd) = std::fs::read_dir(home.join(DIR)) {
        for e in rd.flatten() {
            if let Some(m) = std::fs::read(e.path())
                .ok()
                .and_then(|b| serde_json::from_slice::<VetoMemo>(&b).ok())
            {
                out.insert(e.file_name().to_string_lossy().into_owned(), m);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!(".g4veto-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn stack_hash_ignores_board_and_slot_only() {
        let mut a = G4HostIdentity {
            arch: "gfx1201".into(),
            kfd_unique_id: "GPU-1".into(),
            bus: "0000:13:00.0".into(),
            kernel: "k".into(),
            ..Default::default()
        };
        let base = stack_hash(&a);
        a.kfd_unique_id = "GPU-2".into();
        a.bus = "0000:03:00.0".into();
        assert_eq!(stack_hash(&a), base);
        a.kernel = "k2".into();
        assert_ne!(stack_hash(&a), base);
    }

    #[test]
    fn veto_round_trips_and_any_program_applies_to_every_program() {
        let home = tmp("rt");
        let sentinel = VetoMemo::new(
            "GPU-1",
            "ab",
            ANY_PROGRAM,
            Verdict::Veto,
            VetoSource::Sentinel,
            "x",
        );
        let p = record(&home, &sentinel).unwrap();
        assert!(p.starts_with(home.join(DIR)));
        assert_eq!(
            read(&home, "GPU-1", "ab", ANY_PROGRAM),
            Some(sentinel.clone())
        );
        assert_eq!(
            vetoed(&home, "GPU-1", "ab", "prog").as_ref(),
            Some(&sentinel)
        );
        assert!(vetoed(&home, "GPU-2", "ab", "prog").is_none());
        assert!(vetoed(&home, "GPU-1", "cd", "prog").is_none());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn clean_is_a_note_and_never_vetoes() {
        let home = tmp("clean");
        let m = VetoMemo::new(
            "GPU-1",
            "ab",
            "prog",
            Verdict::Clean,
            VetoSource::SelfCheck,
            "ok",
        );
        record(&home, &m).unwrap();
        assert_eq!(read(&home, "GPU-1", "ab", "prog"), Some(m));
        assert!(vetoed(&home, "GPU-1", "ab", "prog").is_none());
        assert_eq!(list(&home).len(), 1);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn corrupt_memo_means_no_memo() {
        let home = tmp("bad");
        let p = memo_path(&home, "GPU-1", "ab", "prog");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"{not json").unwrap();
        assert!(read(&home, "GPU-1", "ab", "prog").is_none());
        let _ = std::fs::remove_dir_all(&home);
    }
}
