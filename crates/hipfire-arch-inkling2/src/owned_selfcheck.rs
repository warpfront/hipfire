// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The bitwise self-check of the owned decode program: the *veto* authority of G4-PORTABLE-VERDICT section 4.
//!
//! The check never admits anything. Whatever authority attached the G4 plan (the pinned origin table today,
//! `RedlineParity` later) has already admitted the program when [`vet`] runs, after the allocation ledger, the
//! attach and the lowering and before the first owned token of the program. On the first owned-eligible load for
//! a key `(device UID, stack hash, program digest)` it runs [`K_STEPS`] decode steps under the admitted plan and
//! under the strict `UnreceiptedSystem` plan of the same program ([`crate::railgun_decode::lower_strict_twin`]),
//! both from the same restored state, and compares every step's logits and the mutable state at the end:
//!
//! * the K/V rows the steps write, the conv histories, the decode arena slab (every intermediate and bank) and
//!   the FA2 partials, as digests;
//! * the host cursors (`seq_pos`, every `visit_cap`, the position tags of the written slots);
//! * the K/V planes outside the written rows (the guards and everything live): their digest after the admitted
//!   run must equal the one taken before it, so a stray write of a stale address is a difference too.
//!
//! A difference declines the load ([`DeclineReason::SelfCheckVeto`], load-sticky: the whole token route goes to
//! the incumbent), records a `veto` memo and logs once, through the controller's first-decline line. The memo is
//! the shared local record of [`railgun::g4_veto`] (`<hipfire home>/g4-veto/`): it can only refuse; the next load
//! with a veto declines on the memo alone, with no device work; a clean run records a `clean` note the next load
//! skips the check on; deleting the file re-runs the check. `HIPFIRE_INKLING2_OWNED_DECODE=0` bypasses all of it
//! (no identity read, no memo, no device work).
//!
//! # State
//!
//! The steps write the live cache in place, the way a batched verify window does
//! ([`crate::spec_target::verify_window`]): every visit's conv history, and at every step one ring slot of every
//! K/V plane. [`Journal`] saves, before the first step, everything those can destroy: the conv histories, the
//! bytes of the written slots of every plane (full-attention visits append past the cursor, SWA rings overwrite
//! the slots of live positions) and the host cursors and position tags. It is restored before the second run and
//! after the last, so the state the first real token sees is the state the load had. Host memory only: no
//! device allocation, so the check adds no VRAM. The decode arena, the FA2 partials and the shared scratch are
//! written before they are read by every step (the oracles poison them between arms), so they are not saved.
//!
//! The steps run on the bucket's own program, so they stop at the bucket's last position: `K_STEPS` or the
//! positions left in the bucket, whichever is less. A check that ran fewer than [`K_STEPS`] steps can still
//! veto, but records no `clean` memo (the next load checks again).
//!
//! # What it cannot see
//!
//! The check cannot see a failed scalar-cache (K$) invalidate. The strict `UnreceiptedSystem` plan carries the
//! same GCR bit 7 (the scalar-cache invalidate) in its acquires as the admitted plan does, so on a part where
//! that bit does not invalidate, both plans read the same stale scalar data and agree bit for bit: an agreeing
//! check says nothing about K$. That class is covered statically, by the pinned-boundary-bytes condition (the
//! admitted plan's boundary dwords are the pinned ones), and the only on-card falsifier of it is the sentinel's
//! `raw_smem` row (`hipfire qualify --g4`). What the check does find is a difference between the two plans: a
//! relaxed boundary that lacks something the strict one has (its wait, or the part of its acquire the relaxed
//! rung drops) and that the 32 steps happen to expose.

use std::cell::Cell;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use railgun::g4::G4HostIdentity;
use railgun::g4_veto::{self, Verdict, VetoMemo, VetoSource};
use railgun::kernel::KernelProgram;
use railgun::plan::Pm4Plan;
use rdna_compute::{DType, Gpu, GpuTensor};

use crate::config::Inkling2Config;
use crate::decode_step::DecodeArena;
use crate::gpu::{DecodeHealth, Inkling2GpuState, Inkling2GpuWeights, INKLING2_Q8_ROW_BYTES};
use crate::owned_route::{classify, HostPrepared};
use crate::railgun_decode::{
    grant_current, is_halo_program, lower_strict_twin, revalidate, run_admitted, AdmittedProgram,
    DeclineReason, DeclineScope, Declined, FailStep, RunOutcome,
};

/// Decode steps of the check (G4-PORTABLE-VERDICT section 4).
pub const K_STEPS: usize = 32;

type Digest32 = [u8; 32];

// ------------------------------------------------------------------- key

/// The memo key: `(device UID, stack hash, program digest)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckKey {
    /// KFD unique id of the board ([`G4HostIdentity::kfd_unique_id`]).
    pub device_uid: String,
    /// [`g4_veto::stack_hash`] of the live stack.
    pub stack_hash: String,
    /// [`program_digest`] of the program and the plan the check ran on.
    pub program: String,
}

impl CheckKey {
    pub fn new(host: &G4HostIdentity, program: &KernelProgram, plan: &Pm4Plan) -> Self {
        Self {
            device_uid: host.kfd_unique_id.clone(),
            stack_hash: g4_veto::stack_hash(host),
            program: program_digest(program, plan),
        }
    }

    /// The memo file of this key under `home`.
    pub fn memo_path(&self, home: &Path) -> PathBuf {
        g4_veto::memo_path(home, &self.device_uid, &self.stack_hash, &self.program)
    }
}

const PROGRAM_DOMAIN: &[u8] = b"inkling2-owned-selfcheck-program-v1";

fn put(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// SHA-256 (hex) of what the check certifies: the program (arch, node count, per node the symbol, the `kref`
/// artifact / KD / receipt digests, grid, block, dynamic LDS and every effect's argument offset, resource
/// ordinal and access classes) and the plan it is lowered under (policy, and per boundary its wait, acquire,
/// writer-side flag and split). Length-prefixed fields under a domain tag. Base addresses, binding sizes and
/// kernarg values are per-load facts and are excluded (like `railgun::g4::mixed_profile_digest`), so one memo
/// covers every load of the same code under the same plan; a changed plan is a new key, so a `clean` note of an
/// older plan never vouches for a newer one.
pub fn program_digest(program: &KernelProgram, plan: &Pm4Plan) -> String {
    let mut h = Sha256::new();
    put(&mut h, PROGRAM_DOMAIN);
    put(&mut h, program.arch.as_bytes());
    put(&mut h, &(program.nodes.len() as u64).to_le_bytes());
    for node in &program.nodes {
        put(&mut h, node.symbol.as_bytes());
        let (a, k, r) = node.kref.as_ref().map_or(("", "", ""), |k| {
            (
                k.artifact_sha256.as_str(),
                k.kd_sha256.as_str(),
                k.receipt_sha256.as_str(),
            )
        });
        for s in [a, k, r] {
            put(&mut h, s.as_bytes());
        }
        for d in node.grid.iter().chain(&node.block) {
            put(&mut h, &d.to_le_bytes());
        }
        put(&mut h, &node.dynamic_lds.to_le_bytes());
        put(&mut h, &(node.effects.len() as u64).to_le_bytes());
        for e in &node.effects {
            put(&mut h, &e.arg_offset.to_le_bytes());
            put(&mut h, &e.resource.0.to_le_bytes());
            put(&mut h, &(e.classes.len() as u64).to_le_bytes());
            for c in &e.classes {
                put(&mut h, format!("{c:?}").as_bytes());
            }
        }
    }
    put(&mut h, format!("{:?}", plan.policy).as_bytes());
    put(&mut h, &(plan.boundaries.len() as u64).to_le_bytes());
    for b in &plan.boundaries {
        put(
            &mut h,
            &[
                b.visibility.wait_idle as u8,
                b.visibility.pre_writer as u8,
                b.split as u8,
            ],
        );
        put(&mut h, format!("{:?}", b.visibility.acquire).as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// -------------------------------------------------------- decision / memo

/// Why the check could not give a verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckError {
    /// Nothing is outstanding and the state is as it was (identity unreadable, strict twin would not lower, a
    /// refused step, ...): the admitted program is never served unchecked, so the load declines.
    Unavailable(String),
    /// A step failed with work possibly outstanding, or the state could not be put back: the load's health
    /// latches `Quarantined` and no queue of the check is dropped.
    Fatal(String),
}

/// What the device run found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckRun {
    /// Steps each plan ran.
    pub steps: usize,
    /// The first difference between the two plans, `None` when every digest agreed.
    pub mismatch: Option<String>,
}

/// What [`evaluate`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The kill switch is off: nothing was read, recorded or run.
    Bypassed,
    /// A `clean` self-check memo of this key exists: admitted as it is, no device work.
    MemoClean,
    /// A memo vetoes this key (a recorded self-check veto, or the sentinel's for every program): declined, no
    /// device work.
    MemoVeto(VetoMemo),
    /// The run found no difference. `memo` is `None` for a short run (fewer than [`K_STEPS`] steps), else the
    /// result of recording the `clean` note.
    Clean {
        steps: usize,
        memo: Option<Result<PathBuf, String>>,
    },
    /// The run found a difference after `steps` steps per plan; `memo` is the result of recording the `veto`.
    Veto {
        detail: String,
        steps: usize,
        memo: Result<PathBuf, String>,
    },
}

/// The kill switch as the owned route reads it: only `1` / unset leave the route on; `0` and any unrecognised
/// spelling read as killed everywhere but the registry prelude ([`crate::decode_serve::OWNED_ENV`]).
pub fn bypassed(owned_env: Result<bool, String>) -> bool {
    owned_env != Ok(true)
}

/// The decision of the check, over closures so the CPU tests drive every row without a device: with the kill
/// switch off nothing is touched; a veto memo declines before any run; a `clean` self-check memo skips the
/// run; otherwise `run` executes once and its verdict is recorded (a veto always, a clean only for a full
/// [`K_STEPS`] run). A sentinel `clean` note (`program == "*"`) never skips the program's own check.
pub fn evaluate(
    bypass: bool,
    home: impl FnOnce() -> Result<PathBuf, CheckError>,
    key: impl FnOnce() -> Result<CheckKey, CheckError>,
    run: impl FnOnce() -> Result<CheckRun, CheckError>,
) -> Result<Outcome, CheckError> {
    if bypass {
        return Ok(Outcome::Bypassed);
    }
    let home = home()?;
    let key = key()?;
    if let Some(m) = g4_veto::vetoed(&home, &key.device_uid, &key.stack_hash, &key.program) {
        return Ok(Outcome::MemoVeto(m));
    }
    let clean = g4_veto::read(&home, &key.device_uid, &key.stack_hash, &key.program)
        .is_some_and(|m| m.verdict == Verdict::Clean && m.source == VetoSource::SelfCheck);
    if clean {
        return Ok(Outcome::MemoClean);
    }
    let r = run()?;
    let record = |verdict: Verdict, detail: &str| {
        let memo = VetoMemo::new(
            &key.device_uid,
            &key.stack_hash,
            &key.program,
            verdict,
            VetoSource::SelfCheck,
            detail,
        );
        g4_veto::record(&home, &memo)
    };
    Ok(match r.mismatch {
        Some(detail) => {
            let memo = record(Verdict::Veto, &detail);
            Outcome::Veto {
                detail,
                steps: r.steps,
                memo,
            }
        }
        None => {
            let memo = (r.steps >= K_STEPS).then(|| {
                record(
                    Verdict::Clean,
                    &format!(
                        "{} steps, the admitted and the strict plan bitwise equal",
                        r.steps
                    ),
                )
            });
            Outcome::Clean {
                steps: r.steps,
                memo,
            }
        }
    })
}

/// What the load does with the program after the check.
#[derive(Debug)]
pub enum Vet {
    /// Serve the program (the check passed, was skipped by a clean memo, bypassed, or does not apply).
    Admit,
    /// Decline the load; the caller retires the program (its queue is idle).
    Decline(Declined),
    /// Terminal: the caller must leak the program, never drop a queue that may still be executing.
    Fatal(String),
}

/// The veto applied to the outcome of the attach, the one place a program can leave the load: the veto only
/// ever *refuses* a program some authority already attached. A declined or fatal attach is returned as it is
/// and `vet` is never called, so no memo (not even a `clean` one) is read for it and nothing is admitted on
/// its strength; a `Ready` program is handed to `vet`, which may let it through (`Admit`), decline the load
/// (the program comes back as the second value for the caller to retire, its queue being idle) or end it
/// (`Fatal`: the program is leaked, never dropped).
pub fn veto_after_attach<P>(
    attached: HostPrepared<P>,
    vet: impl FnOnce(&mut P) -> Vet,
) -> (HostPrepared<P>, Option<P>) {
    match attached {
        HostPrepared::Ready(mut program) => match vet(&mut program) {
            Vet::Admit => (HostPrepared::Ready(program), None),
            Vet::Decline(d) => (HostPrepared::Declined(d), Some(program)),
            Vet::Fatal(reason) => {
                std::mem::forget(program);
                (HostPrepared::Fatal(reason), None)
            }
        },
        other => (other, None),
    }
}

/// Per-load counters of the check: what the tests and the bench ledger read to prove a load did no device work.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelfCheckStats {
    /// K-step checks executed on the device.
    pub runs: u64,
    /// Decode steps those checks ran (both plans counted): the device work. A load decided by a memo adds 0.
    pub steps: u64,
    /// Programs admitted on a `clean` memo.
    pub memo_clean: u64,
    /// Programs declined on a veto memo.
    pub memo_veto: u64,
    /// Vetoes this load recorded.
    pub vetoes_recorded: u64,
    /// Checks skipped by the kill switch.
    pub bypassed: u64,
    /// Wall ms of the last decision that needed no device run (identity, digest, memo lookup), or of the
    /// pre-run part of the last executed check.
    pub last_decision_ms: Option<f64>,
    /// Wall ms of the last executed check from the decision to the verdict (strict twin lowering, both runs,
    /// digests, memo write).
    pub last_run_ms: Option<f64>,
    /// One line on the last outcome.
    pub last: Option<String>,
    /// One record per decision of this load (a program's check, memo hit, veto or refusal), oldest first, at
    /// most [`EVENT_CAP`]: what `hipfire qualify --owned` reports per bucket program.
    pub events: Vec<CheckEvent>,
}

/// The most decisions [`SelfCheckStats::events`] keeps; later ones are counted but not listed.
pub const EVENT_CAP: usize = 64;

/// What one decision of the check came to.
#[derive(Clone, Debug, PartialEq)]
pub enum CheckVerdict {
    /// A `clean` self-check memo of the program's key existed: no device work.
    MemoClean,
    /// The check ran on the device and found no difference; `memo` is whether the `clean` note was recorded
    /// (a run of fewer than [`K_STEPS`] steps records none, so the next load runs it again).
    Clean { steps: usize, memo: bool },
    /// The check ran on the device and the plans differ (the veto is recorded).
    Veto(String),
    /// A veto memo of the program's key (or the sentinel's) applies: no device work.
    MemoVeto(String),
    /// No verdict: the identity, the strict twin or a step was unavailable and the program is declined.
    Unavailable(String),
    /// A step failed with work possibly outstanding (the load is quarantined).
    Fatal(String),
}

/// One decision of the check on one program.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckEvent {
    /// The `(lo, hi)` position bucket of the program, when the caller named it ([`SelfCheckStats::label_since`]).
    pub bucket: Option<(u32, u32)>,
    /// [`program_digest`] of the program and plan, `None` when it was not computed (no identity).
    pub digest: Option<String>,
    pub verdict: CheckVerdict,
    /// Wall ms of the decision, from the start of the hook to the verdict.
    pub ms: f64,
}

impl SelfCheckStats {
    fn record(&mut self, digest: Option<&str>, verdict: CheckVerdict, ms: f64) {
        if self.events.len() < EVENT_CAP {
            self.events.push(CheckEvent {
                bucket: None,
                digest: digest.map(str::to_owned),
                verdict,
                ms,
            });
        }
    }

    /// Name the bucket of every decision recorded after the first `from` events (the ones one prepare made).
    pub fn label_since(&mut self, from: usize, bucket: (u32, u32)) {
        for e in self.events.iter_mut().skip(from) {
            e.bucket.get_or_insert(bucket);
        }
    }
}

fn decline_unavailable(
    stats: &mut SelfCheckStats,
    digest: Option<&str>,
    ms: f64,
    why: String,
) -> Vet {
    stats.last = Some(format!("unavailable: {why}"));
    stats.record(digest, CheckVerdict::Unavailable(why.clone()), ms);
    Vet::Decline(Declined {
        scope: DeclineScope::LoadSticky,
        reason: DeclineReason::SelfCheckUnavailable(why),
    })
}

/// The hook: run after the attach and the lowering of an admitted owned program and before its first token.
/// Applies to the queue transport (exact gfx1100 / gfx1201) only; the Halo window owner plans strict already and
/// has no G4 plan to veto. The steps run at `at` when it names a position, else at `gs.seq_pos` (the position
/// the first step runs at): with `Some(pos)` the host cursors are put where a state that took `pos` rows from a
/// fresh start has them for the length of the check ([`forge_cursors`]) and put back after it, so a program can
/// be checked ahead of any request at a position inside its bucket (the memo key does not depend on it). The
/// state is exactly as it was on return (the arena, the FA2 partials and the shared scratch aside), whatever
/// the outcome but `Fatal`.
#[allow(clippy::too_many_arguments)]
pub fn vet(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    arena: &mut DecodeArena,
    admitted: &mut AdmittedProgram,
    stats: &mut SelfCheckStats,
    at: Option<usize>,
) -> Vet {
    if !admitted.is_queue() || is_halo_program(admitted.program()) {
        return Vet::Admit;
    }
    // The kill switch first: no home lookup, no identity read, no memo, no device work.
    if bypassed(crate::decode_serve::owned_env_enabled()) {
        stats.bypassed += 1;
        return Vet::Admit;
    }
    let started = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let decided = Cell::new(None::<f64>);
    let setup = hipfire_config::hipfire_home()
        .map_err(|e| CheckError::Unavailable(format!("no hipfire home: {e}")))
        .and_then(|home| {
            let host = gpu
                .railgun_device_pci_address()
                .and_then(|bus| G4HostIdentity::read_live(&gpu.arch, &bus))
                .map_err(|e| CheckError::Unavailable(format!("live device identity: {e}")))?;
            Ok((
                home,
                CheckKey::new(&host, admitted.program(), admitted.plan()),
            ))
        });
    let (home, key) = match setup {
        Ok(hk) => hk,
        Err(CheckError::Unavailable(why)) => {
            let total = ms(started);
            stats.last_decision_ms = Some(total);
            return decline_unavailable(stats, None, total, why);
        }
        Err(CheckError::Fatal(why)) => return Vet::Fatal(why),
    };
    let outcome = evaluate(
        false,
        || Ok(home.clone()),
        || Ok(key.clone()),
        || {
            decided.set(Some(ms(started)));
            kstep_check(gpu, cfg, gw, gs, arena, admitted, at)
        },
    );
    let total = ms(started);
    match outcome {
        Ok(Outcome::Bypassed) => {
            stats.bypassed += 1;
            Vet::Admit
        }
        Ok(Outcome::MemoClean) => {
            stats.memo_clean += 1;
            stats.last_decision_ms = Some(total);
            stats.last = Some("clean memo".into());
            stats.record(Some(&key.program), CheckVerdict::MemoClean, total);
            Vet::Admit
        }
        Ok(Outcome::MemoVeto(m)) => {
            stats.memo_veto += 1;
            stats.last_decision_ms = Some(total);
            let why = format!(
                "the local G4 veto memo applies ({:?}, program {}, recorded {}): {}; delete the memo under \
                 g4-veto/ in the hipfire home to re-run the check",
                m.source, m.program, m.recorded_unix, m.detail
            );
            stats.last = Some(format!("memo veto: {why}"));
            stats.record(
                Some(&key.program),
                CheckVerdict::MemoVeto(why.clone()),
                total,
            );
            Vet::Decline(Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::SelfCheckVeto(why),
            })
        }
        Ok(Outcome::Clean { steps, memo }) => {
            stats.runs += 1;
            stats.steps += 2 * steps as u64;
            stats.last_decision_ms = decided.get();
            stats.last_run_ms = Some(total - decided.get().unwrap_or(0.0));
            let note = match &memo {
                Some(Ok(_)) => "clean memo recorded".to_string(),
                Some(Err(e)) => format!("clean memo not recorded: {e}"),
                None => format!("short run ({steps} of {K_STEPS} steps): no memo"),
            };
            stats.last = Some(format!("clean, {steps} steps x 2 plans, {note}"));
            stats.record(
                Some(&key.program),
                CheckVerdict::Clean {
                    steps,
                    memo: matches!(memo, Some(Ok(_))),
                },
                total,
            );
            eprintln!(
                "[inkling2] owned G4 self-check clean: {steps} steps x 2 plans bitwise equal in {total:.0} ms ({note})"
            );
            Vet::Admit
        }
        Ok(Outcome::Veto {
            detail,
            steps,
            memo,
        }) => {
            stats.runs += 1;
            stats.steps += 2 * steps as u64;
            stats.vetoes_recorded += 1;
            stats.last_decision_ms = decided.get();
            stats.last_run_ms = Some(total - decided.get().unwrap_or(0.0));
            let note = match &memo {
                Ok(p) => format!("veto memo {}", p.display()),
                Err(e) => format!("veto memo NOT recorded: {e}"),
            };
            let why = format!(
                "the admitted plan differs from the strict plan after {steps} steps: {detail} [{note}]"
            );
            stats.last = Some(why.clone());
            stats.record(Some(&key.program), CheckVerdict::Veto(why.clone()), total);
            Vet::Decline(Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::SelfCheckVeto(why),
            })
        }
        Err(CheckError::Unavailable(why)) => {
            stats.last_decision_ms = Some(total);
            decline_unavailable(stats, Some(&key.program), total, why)
        }
        Err(CheckError::Fatal(why)) => {
            stats.last = Some(format!("fatal: {why}"));
            stats.record(Some(&key.program), CheckVerdict::Fatal(why.clone()), total);
            Vet::Fatal(format!("owned G4 self-check: {why}"))
        }
    }
}

// ------------------------------------------------------------- the check

/// The fixed token stream of the check (an LCG over `[100, unpadded_vocab - 100)`): content is irrelevant to the
/// comparison, only that both plans see the same ids.
pub fn check_tokens(n: usize, unpadded_vocab: usize) -> Vec<u32> {
    let span = unpadded_vocab.saturating_sub(200).max(1) as u64;
    let mut s = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % span) as u32 + 100
        })
        .collect()
}

/// `(first slot, count)` runs of the sorted distinct ring slots `(pos + i) % ring`, `i < steps`.
pub fn slot_runs(pos: usize, steps: usize, ring: usize) -> Vec<(usize, usize)> {
    let mut slots: Vec<usize> = (0..steps).map(|i| (pos + i) % ring.max(1)).collect();
    slots.sort_unstable();
    slots.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for s in slots {
        match runs.last_mut() {
            Some((first, cnt)) if *first + *cnt == s => *cnt += 1,
            _ => runs.push((s, 1)),
        }
    }
    runs
}

fn planes_of(gs: &Inkling2GpuState, v: usize) -> impl Iterator<Item = &GpuTensor> + '_ {
    gs.k_cache[v].iter().chain(gs.v_cache[v].iter())
}

fn view(plane: &GpuTensor, off: usize, len: usize) -> GpuTensor {
    GpuTensor {
        buf: plane.buf.byte_view(off, len),
        shape: vec![len],
        dtype: DType::Raw,
    }
}

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

/// Everything the steps can destroy, as of before them (module docs, "State").
struct Journal {
    pos: usize,
    steps: usize,
    row_bytes: usize,
    /// Per visit: the runs of written ring slots.
    runs: Vec<Vec<(usize, usize)>>,
    conv: Vec<Vec<u8>>,
    /// `[visit][plane][run]`: the bytes of the written slots of each K then V plane.
    rows: Vec<Vec<Vec<Vec<u8>>>>,
    /// `[visit][i]`: the position tag of row `i`'s slot.
    tags: Vec<Vec<u32>>,
    caps: Vec<usize>,
    seq_pos: usize,
}

impl Journal {
    fn take(
        gpu: &Gpu,
        gs: &Inkling2GpuState,
        cfg: &Inkling2Config,
        pos: usize,
        steps: usize,
    ) -> Result<Self, String> {
        let row_bytes = if gs.kv_codec.is_q8() {
            INKLING2_Q8_ROW_BYTES
        } else {
            cfg.head_dim * 2
        };
        let n = gs.conv.len();
        let mut j = Self {
            pos,
            steps,
            row_bytes,
            runs: Vec::with_capacity(n),
            conv: Vec::with_capacity(n),
            rows: Vec::with_capacity(n),
            tags: Vec::with_capacity(n),
            caps: gs.visit_cap.clone(),
            seq_pos: gs.seq_pos,
        };
        for v in 0..n {
            let ring = gs.visit_rows[v];
            let runs = slot_runs(pos, steps, ring);
            j.conv
                .push(hip(gpu.download_raw_bytes(&gs.conv[v]), "journal conv")?);
            let mut per_plane = Vec::new();
            for pl in planes_of(gs, v) {
                if pl.byte_size() < ring * row_bytes {
                    return Err(format!(
                        "visit {v}: a K/V plane of {} B holds fewer than {ring} rows of {row_bytes} B",
                        pl.byte_size()
                    ));
                }
                let mut per_run = Vec::with_capacity(runs.len());
                for &(first, cnt) in &runs {
                    let t = view(pl, first * row_bytes, cnt * row_bytes);
                    per_run.push(hip(gpu.download_raw_bytes(&t), "journal rows")?);
                }
                per_plane.push(per_run);
            }
            j.rows.push(per_plane);
            j.tags.push(
                (0..steps)
                    .map(|i| gs.visit_pos_tags[v][(pos + i) % ring])
                    .collect(),
            );
            j.runs.push(runs);
        }
        Ok(j)
    }

    /// Put the device bytes and the host cursors back as of [`Self::take`].
    fn restore(&self, gpu: &Gpu, gs: &mut Inkling2GpuState) -> Result<(), String> {
        for v in 0..self.conv.len() {
            hip(
                gpu.memcpy_htod_auto(&gs.conv[v].buf, &self.conv[v]),
                "restore conv",
            )?;
            for (pi, pl) in planes_of(gs, v).enumerate() {
                for (ri, &(first, cnt)) in self.runs[v].iter().enumerate() {
                    let t = view(pl, first * self.row_bytes, cnt * self.row_bytes);
                    hip(
                        gpu.memcpy_htod_auto(&t.buf, &self.rows[v][pi][ri]),
                        "restore rows",
                    )?;
                }
            }
        }
        for v in 0..self.conv.len() {
            let ring = gs.visit_rows[v];
            for i in (0..self.steps).rev() {
                gs.visit_pos_tags[v][(self.pos + i) % ring] = self.tags[v][i];
            }
        }
        gs.visit_cap = self.caps.clone();
        gs.seq_pos = self.seq_pos;
        Ok(())
    }
}

/// What one plan's run left behind, as digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmDigest {
    /// One digest of the unpadded logits per step.
    pub logits: Vec<Digest32>,
    pub seq_pos: usize,
    pub caps: Vec<usize>,
    /// Per visit: the position tags of the written slots, in step order.
    pub tags: Vec<Vec<u32>>,
    /// Per visit: the written K/V rows of every plane.
    pub written: Vec<Digest32>,
    /// Per visit: the conv history.
    pub conv: Vec<Digest32>,
    /// The whole decode arena slab.
    pub arena: Digest32,
    /// The FA2 partials (`lse`, `oacc`).
    pub fa2: Digest32,
}

fn hex8(d: &Digest32) -> String {
    d.iter().take(4).map(|b| format!("{b:02x}")).collect()
}

/// The first difference between the admitted run `a` and the strict run `b`, `None` when they agree. The order
/// is the order of cause: logits by step, then the host cursors, the written K/V rows, the conv histories, the
/// arena and the FA2 partials.
pub fn first_difference(a: &ArmDigest, b: &ArmDigest) -> Option<String> {
    if a.logits.len() != b.logits.len() {
        return Some(format!(
            "step count {} vs {}",
            a.logits.len(),
            b.logits.len()
        ));
    }
    if let Some(i) = (0..a.logits.len()).find(|&i| a.logits[i] != b.logits[i]) {
        return Some(format!(
            "logits of step {i} differ (admitted {} vs strict {})",
            hex8(&a.logits[i]),
            hex8(&b.logits[i])
        ));
    }
    if a.seq_pos != b.seq_pos {
        return Some(format!("seq_pos {} vs {}", a.seq_pos, b.seq_pos));
    }
    if a.caps != b.caps {
        return Some("visit_cap cursors differ".into());
    }
    if let Some(v) = (0..a.tags.len().min(b.tags.len())).find(|&v| a.tags[v] != b.tags[v]) {
        return Some(format!("visit {v} position tags differ"));
    }
    for (what, x, y) in [
        ("written K/V rows", &a.written, &b.written),
        ("conv history", &a.conv, &b.conv),
    ] {
        if x.len() != y.len() {
            return Some(format!("{what}: {} vs {} visits", x.len(), y.len()));
        }
        if let Some(v) = (0..x.len()).find(|&v| x[v] != y[v]) {
            return Some(format!("visit {v} {what} differ"));
        }
    }
    if a.arena != b.arena {
        return Some("decode arena slab (intermediates / banks) differs".into());
    }
    if a.fa2 != b.fa2 {
        return Some("FA2 partial scratch differs".into());
    }
    None
}

fn f32_digest(v: &[f32]) -> Digest32 {
    let mut h = Sha256::new();
    let mut buf = Vec::with_capacity(4096);
    for c in v.chunks(1024) {
        buf.clear();
        for x in c {
            buf.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        h.update(&buf);
    }
    h.finalize().into()
}

fn bytes_digest(b: &[u8]) -> Digest32 {
    Sha256::digest(b).into()
}

/// Digest of `buf` outside the rows of `runs`.
fn hash_outside(buf: &[u8], runs: &[(usize, usize)], row_bytes: usize) -> Digest32 {
    let mut h = Sha256::new();
    let mut at = 0usize;
    for &(first, cnt) in runs {
        h.update(&buf[at..first * row_bytes]);
        at = (first + cnt) * row_bytes;
    }
    h.update(&buf[at.min(buf.len())..]);
    h.finalize().into()
}

/// Per visit: a digest of every K/V plane outside the written rows (the live rows and the guards).
fn rest_digests(gpu: &Gpu, gs: &Inkling2GpuState, j: &Journal) -> Result<Vec<Digest32>, String> {
    let mut out = Vec::with_capacity(j.runs.len());
    for v in 0..j.runs.len() {
        let planes: Vec<&GpuTensor> = planes_of(gs, v).collect();
        let mut visit = Sha256::new();
        // Four planes at a time: the downloads stay on this thread (device binding), the hashing spreads.
        for group in planes.chunks(4) {
            let bufs = group
                .iter()
                .map(|p| hip(gpu.download_raw_bytes(p), "hash planes"))
                .collect::<Result<Vec<_>, _>>()?;
            let digests: Vec<Digest32> = bufs
                .par_iter()
                .map(|b| hash_outside(b, &j.runs[v], j.row_bytes))
                .collect();
            for d in &digests {
                visit.update(d);
            }
        }
        out.push(visit.finalize().into());
    }
    Ok(out)
}

fn arm_digest(
    gpu: &Gpu,
    gs: &Inkling2GpuState,
    arena: &DecodeArena,
    j: &Journal,
    logits: Vec<Digest32>,
) -> Result<ArmDigest, String> {
    let n = j.runs.len();
    let mut written = Vec::with_capacity(n);
    let mut conv = Vec::with_capacity(n);
    let mut tags = Vec::with_capacity(n);
    for v in 0..n {
        let mut h = Sha256::new();
        for pl in planes_of(gs, v) {
            for &(first, cnt) in &j.runs[v] {
                let t = view(pl, first * j.row_bytes, cnt * j.row_bytes);
                h.update(hip(gpu.download_raw_bytes(&t), "digest rows")?);
            }
        }
        written.push(h.finalize().into());
        conv.push(bytes_digest(&hip(
            gpu.download_raw_bytes(&gs.conv[v]),
            "digest conv",
        )?));
        let ring = gs.visit_rows[v];
        tags.push(
            (0..j.steps)
                .map(|i| gs.visit_pos_tags[v][(j.pos + i) % ring])
                .collect(),
        );
    }
    let mut fa2 = Sha256::new();
    for t in [&gs.fa2_lse, &gs.fa2_oacc] {
        fa2.update(hip(gpu.download_raw_bytes(t), "digest fa2")?);
    }
    Ok(ArmDigest {
        logits,
        seq_pos: gs.seq_pos,
        caps: gs.visit_cap.clone(),
        tags,
        written,
        conv,
        arena: bytes_digest(&hip(gpu.download_raw_bytes(arena.slab()), "digest arena")?),
        fa2: fa2.finalize().into(),
    })
}

struct ArmFailure {
    /// The queue is idle and nothing the step did is unknown: the state can be put back.
    usable: bool,
    reason: String,
}

#[allow(clippy::too_many_arguments)]
fn run_arm(
    gpu: &mut Gpu,
    gs: &mut Inkling2GpuState,
    gw: &Inkling2GpuWeights,
    arena: &mut DecodeArena,
    program: &mut AdmittedProgram,
    pos: usize,
    tokens: &[u32],
    label: &str,
) -> Result<Vec<Digest32>, ArmFailure> {
    let mut logits = Vec::new();
    let mut out = Vec::with_capacity(tokens.len());
    for (i, &token) in tokens.iter().enumerate() {
        match run_admitted(
            gpu,
            gs,
            program,
            arena,
            gw,
            token,
            (pos + i) as u32,
            &mut logits,
        ) {
            RunOutcome::Committed => out.push(f32_digest(&logits)),
            RunOutcome::Failed(rec) => {
                let (_, health) = classify(rec.step, rec.step != FailStep::HipJoin);
                return Err(ArmFailure {
                    usable: health == DecodeHealth::Usable,
                    reason: format!(
                        "{label} plan, step {i} (position {}): {:?}: {}",
                        pos + i,
                        rec.step,
                        rec.reason
                    ),
                });
            }
        }
    }
    Ok(out)
}

/// Lab: faults planted for the real token must not land on the check's own steps.
#[cfg(feature = "lab")]
struct FaultsSuspended;

#[cfg(feature = "lab")]
impl FaultsSuspended {
    fn new() -> Self {
        crate::railgun_decode::lab::suspend_run_faults(true);
        Self
    }
}

#[cfg(feature = "lab")]
impl Drop for FaultsSuspended {
    fn drop(&mut self) {
        crate::railgun_decode::lab::suspend_run_faults(false);
    }
}

/// The host cursors of the decode state, taken before a check that runs from another position than the live
/// one and put back after it. [`Journal`] only owns the cursors the steps themselves move at the live position.
struct Cursors {
    seq_pos: usize,
    caps: Vec<usize>,
    tags: Vec<Vec<u32>>,
}

impl Cursors {
    fn take(gs: &Inkling2GpuState) -> Self {
        Self {
            seq_pos: gs.seq_pos,
            caps: gs.visit_cap.clone(),
            tags: gs.visit_pos_tags.clone(),
        }
    }

    fn restore(self, gs: &mut Inkling2GpuState) {
        gs.seq_pos = self.seq_pos;
        gs.visit_cap = self.caps;
        gs.visit_pos_tags = self.tags;
    }
}

/// Put the host cursors where a decode state that took `pos` rows from a fresh start has them: every visit's
/// cursor, its position tags for the keys a step at `pos` reads, and `seq_pos`. No device byte moves: the K/V
/// rows below `pos` hold whatever the load has written (zeros on a fresh one), which both plans of the check
/// read alike.
fn forge_cursors(gs: &mut Inkling2GpuState, pos: usize) {
    gs.commit_step_rows(0, pos);
}

/// The device half: both plans from the same restored state, at `at` (cursors forged for the length of the
/// check) or at the live position.
fn kstep_check(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    arena: &mut DecodeArena,
    admitted: &mut AdmittedProgram,
    at: Option<usize>,
) -> Result<CheckRun, CheckError> {
    let Some(pos) = at.filter(|&p| p != gs.seq_pos) else {
        return kstep_run(gpu, cfg, gw, gs, arena, admitted);
    };
    let saved = Cursors::take(gs);
    forge_cursors(gs, pos);
    let r = kstep_run(gpu, cfg, gw, gs, arena, admitted);
    // Host memory only: it is put back whatever the outcome (a `Fatal` one latches the load's health anyway).
    saved.restore(gs);
    r
}

/// The check at `gs.seq_pos`: both plans from the same restored state.
fn kstep_run(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    arena: &mut DecodeArena,
    admitted: &mut AdmittedProgram,
) -> Result<CheckRun, CheckError> {
    let unavailable = |why: String| CheckError::Unavailable(why);
    let pos = gs.seq_pos;
    let bucket = admitted.key().bucket;
    let n_full = pos + 1;
    if n_full < bucket.lo as usize || n_full > bucket.hi as usize {
        return Err(unavailable(format!(
            "position {pos} is outside the program's bucket [{}, {}]",
            bucket.lo, bucket.hi
        )));
    }
    let steps = K_STEPS
        .min(bucket.hi as usize - pos)
        .min(gs.max_seq.saturating_sub(pos));
    if steps == 0 {
        return Err(unavailable(format!("no position left at {pos}")));
    }
    #[cfg(feature = "lab")]
    let _faults = FaultsSuspended::new();
    let tokens = check_tokens(steps, cfg.unpadded_vocab_size);
    // Everything before the first step is host reads: a failure here leaves the state untouched.
    let journal = Journal::take(gpu, gs, cfg, pos, steps)
        .map_err(|e| unavailable(format!("state journal: {e}")))?;
    let rest_before =
        rest_digests(gpu, gs, &journal).map_err(|e| unavailable(format!("state digest: {e}")))?;
    let mut twin = lower_strict_twin(gpu, admitted)
        .map_err(|e| unavailable(format!("the strict twin did not lower: {e}")))?;
    // Both programs run under one grant, and a step refuses a stale one: the free counter may have moved since
    // the admission (the lowering above is the likeliest place), so revalidate once if it did. A grant that
    // cannot be revalidated declines the load exactly as the controller would at its first token.
    if !grant_current(admitted) {
        revalidate(gpu, gw, gs, admitted).map_err(|d| {
            unavailable(format!(
                "the grant could not be revalidated: {:?}",
                d.reason
            ))
        })?;
    }
    twin.adopt_grant(admitted);
    // From here a queue may be executing: every early return below that is not an `arm_failed` decline leaves
    // `twin` undropped on purpose (a `ManuallyDrop` is leaked, never run), the quarantine discipline of the
    // controller.
    let mut twin = ManuallyDrop::new(twin);
    let fatal = |what: &str, e: String| CheckError::Fatal(format!("{what}: {e}"));

    // Plan 1: the admitted plan, from the load's real state. A stale read in it returns the previous token's
    // value (the arena is not poisoned: a stale index must stay a valid index), which differs from the correct
    // one; it runs first so the strict run cannot hand it the correct values to read.
    let a_logits = match run_arm(gpu, gs, gw, arena, admitted, pos, &tokens, "admitted") {
        Ok(l) => l,
        Err(f) => return Err(arm_failed(gpu, gs, &journal, twin, f)),
    };
    let a = arm_digest(gpu, gs, arena, &journal, a_logits)
        .map_err(|e| fatal("admitted-plan digest", e))?;
    let rest_after =
        rest_digests(gpu, gs, &journal).map_err(|e| fatal("admitted-plan state digest", e))?;
    journal
        .restore(gpu, gs)
        .map_err(|e| fatal("restore after the admitted plan", e))?;

    // Plan 2: the strict plan, from the same state.
    let b_logits = match run_arm(gpu, gs, gw, arena, &mut twin, pos, &tokens, "strict") {
        Ok(l) => l,
        Err(f) => return Err(arm_failed(gpu, gs, &journal, twin, f)),
    };
    let b = arm_digest(gpu, gs, arena, &journal, b_logits)
        .map_err(|e| fatal("strict-plan digest", e))?;
    journal
        .restore(gpu, gs)
        .map_err(|e| fatal("restore after the strict plan", e))?;
    // Both queues retired (every owned step blocks to retirement): the twin goes back.
    drop(ManuallyDrop::into_inner(twin));

    let mismatch = first_difference(&a, &b).or_else(|| {
        (0..rest_before.len())
            .find(|&v| rest_before[v] != rest_after[v])
            .map(|v| {
                format!(
                    "visit {v}: the admitted plan wrote K/V rows outside the rows it owns (a stray write)"
                )
            })
    });
    Ok(CheckRun { steps, mismatch })
}

/// A step failed: when the queue is idle and nothing is unknown, put the state back and decline; otherwise the
/// failure is fatal and the twin is leaked.
fn arm_failed(
    gpu: &Gpu,
    gs: &mut Inkling2GpuState,
    journal: &Journal,
    twin: ManuallyDrop<AdmittedProgram>,
    f: ArmFailure,
) -> CheckError {
    if !f.usable {
        return CheckError::Fatal(f.reason);
    }
    match journal.restore(gpu, gs) {
        Ok(()) => {
            drop(ManuallyDrop::into_inner(twin));
            CheckError::Unavailable(f.reason)
        }
        Err(e) => CheckError::Fatal(format!("{}; restore: {e}", f.reason)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use railgun::kernel::{Arg, KernelNode, Lowering, MemClass, ReadCache, RegionEffect};
    use railgun::plan::{plan, CacheTable, RowPolicy, Rung};
    use railgun::{Binding, ResourceId};
    use std::cell::Cell;
    use std::rc::Rc;

    fn node(symbol: &str, effects: Vec<(u32, MemClass)>) -> KernelNode {
        KernelNode {
            symbol: symbol.into(),
            kref: None,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            dynamic_lds: 0,
            explicit_bytes: 16,
            segment_bytes: Some(16),
            args: Vec::<(u32, Arg)>::new(),
            hidden: Vec::new(),
            effects: effects
                .into_iter()
                .enumerate()
                .map(|(i, (r, c))| RegionEffect {
                    arg_offset: 8 * i as u32,
                    resource: ResourceId(r),
                    classes: vec![c],
                })
                .collect(),
            atomic_ops: Vec::new(),
            read_cache: ReadCache::NotRead,
            lowering: Lowering::Pm4,
            indexed: None,
            table: None,
            guard: None,
            arena: None,
        }
    }

    fn program(base: u64) -> KernelProgram {
        KernelProgram {
            arch: "gfx1100".into(),
            resources: vec![
                Binding {
                    base,
                    bytes: 0x10_0000,
                },
                Binding {
                    base: base + 0x10_0000,
                    bytes: 0x10_0000,
                },
            ],
            words: Vec::new(),
            nodes: vec![
                node("w", vec![(0, MemClass::VmemStore)]),
                node(
                    "rw",
                    vec![(0, MemClass::VmemLoad), (1, MemClass::VmemStore)],
                ),
            ],
            conditionals: Vec::new(),
            kinds: Default::default(),
            groups: Vec::new(),
        }
    }

    fn tier_d(p: &KernelProgram) -> Pm4Plan {
        plan(
            p,
            &CacheTable::for_arch("gfx1100").unwrap(),
            RowPolicy::TierD,
        )
    }

    fn host(uid: &str, kernel: &str) -> G4HostIdentity {
        G4HostIdentity {
            arch: "gfx1100".into(),
            kfd_unique_id: uid.into(),
            bus: "0000:03:00.0".into(),
            pci_device: "0x744c".into(),
            pci_revision: "0xc8".into(),
            pci_subsystem_device: "0xe471".into(),
            kernel: kernel.into(),
            amdgpu_module_version: "srcversion:AB".into(),
            rocm_version: "10.1.0".into(),
            ..Default::default()
        }
    }

    fn home(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "inkling2-selfcheck-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn run_of(steps: usize, mismatch: Option<&str>) -> CheckRun {
        CheckRun {
            steps,
            mismatch: mismatch.map(str::to_owned),
        }
    }

    /// `evaluate` with a counting run.
    fn eval(h: &Path, key: &CheckKey, bypass: bool, run: CheckRun, ran: &Cell<u32>) -> Outcome {
        evaluate(
            bypass,
            || Ok(h.to_path_buf()),
            || Ok(key.clone()),
            || {
                ran.set(ran.get() + 1);
                Ok(run)
            },
        )
        .unwrap()
    }

    fn key() -> CheckKey {
        let p = program(0x1_0000_0000);
        CheckKey::new(&host("GPU-aa", "7.0.0-43-generic"), &p, &tier_d(&p))
    }

    // ------------------------------------------------------------- keying

    #[test]
    fn the_key_is_uid_stack_and_program_and_names_one_memo_file() {
        let p = program(0x1_0000_0000);
        let plan = tier_d(&p);
        let base = CheckKey::new(&host("GPU-aa", "k1"), &p, &plan);
        assert_eq!(base.device_uid, "GPU-aa");
        assert_eq!(base.stack_hash.len(), 64);
        assert_eq!(base.program.len(), 64);
        let h = Path::new("/h");
        let path = base.memo_path(h);
        assert!(path.starts_with("/h/g4-veto"), "{path:?}");
        // Each component moves the file.
        let other_uid = CheckKey::new(&host("GPU-bb", "k1"), &p, &plan);
        let other_stack = CheckKey::new(&host("GPU-aa", "k2"), &p, &plan);
        let mut q = program(0x1_0000_0000);
        q.nodes[1].symbol = "rw2".into();
        let other_prog = CheckKey::new(&host("GPU-aa", "k1"), &q, &tier_d(&q));
        for k in [&other_uid, &other_stack, &other_prog] {
            assert_ne!(k.memo_path(h), path);
        }
        // The slot (bus) is not part of the stack: a moved board keeps its memo.
        let mut moved = host("GPU-aa", "k1");
        moved.bus = "0000:0a:00.0".into();
        assert_eq!(CheckKey::new(&moved, &p, &plan), base);
    }

    #[test]
    fn the_program_digest_covers_code_and_plan_but_not_addresses() {
        let p = program(0x1_0000_0000);
        let plan = tier_d(&p);
        let d = program_digest(&p, &plan);
        // Another load of the same code: other base addresses, same digest.
        let moved = program(0x7_0000_0000);
        assert_eq!(program_digest(&moved, &tier_d(&moved)), d);
        // Code: symbol, grid, effect class.
        let mut s = program(0x1_0000_0000);
        s.nodes[0].symbol = "w2".into();
        assert_ne!(program_digest(&s, &tier_d(&s)), d);
        let mut g = program(0x1_0000_0000);
        g.nodes[1].grid = [2, 1, 1];
        assert_ne!(program_digest(&g, &tier_d(&g)), d);
        let mut e = program(0x1_0000_0000);
        e.nodes[0].effects[0].classes = vec![MemClass::VmemLoad];
        assert_ne!(program_digest(&e, &tier_d(&e)), d);
        // Plan: one boundary's acquire, and the policy.
        let mut weaker = plan.clone();
        weaker.boundaries[1].visibility.acquire = Rung::None;
        assert_ne!(program_digest(&p, &weaker), d);
        let strict = railgun::plan::plan(
            &p,
            &CacheTable::for_arch("gfx1100").unwrap(),
            RowPolicy::UnreceiptedSystem,
        );
        assert_ne!(program_digest(&p, &strict), d);
    }

    // ----------------------------------------------- persistence / decision

    #[test]
    fn a_clean_run_is_recorded_and_the_next_load_skips_the_check() {
        let h = home("clean");
        let k = key();
        let ran = Cell::new(0);
        let first = eval(&h, &k, false, run_of(K_STEPS, None), &ran);
        let Outcome::Clean { steps, memo } = first else {
            panic!("expected a clean outcome");
        };
        assert_eq!(steps, K_STEPS);
        let path = memo.expect("a full run records").expect("memo written");
        assert_eq!(path, k.memo_path(&h));
        let m = g4_veto::read(&h, &k.device_uid, &k.stack_hash, &k.program).unwrap();
        assert_eq!(
            (m.verdict, m.source),
            (Verdict::Clean, VetoSource::SelfCheck)
        );
        assert_eq!(ran.get(), 1);
        // The next load: decided by the memo alone, the device run is never reached.
        assert_eq!(
            eval(&h, &k, false, run_of(K_STEPS, None), &ran),
            Outcome::MemoClean
        );
        assert_eq!(ran.get(), 1);
        // Deleting the memo re-runs the check.
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(
            eval(&h, &k, false, run_of(K_STEPS, None), &ran),
            Outcome::Clean { .. }
        ));
        assert_eq!(ran.get(), 2);
    }

    #[test]
    fn a_veto_is_recorded_declines_the_next_load_and_deleting_it_reruns() {
        let h = home("veto");
        let k = key();
        let ran = Cell::new(0);
        let first = eval(
            &h,
            &k,
            false,
            run_of(K_STEPS, Some("logits of step 3 differ")),
            &ran,
        );
        let Outcome::Veto { detail, memo, .. } = first else {
            panic!("expected a veto");
        };
        assert_eq!(detail, "logits of step 3 differ");
        let path = memo.expect("veto recorded");
        assert_eq!(path, k.memo_path(&h));
        assert_eq!(ran.get(), 1);
        // The next load declines on the memo with no run.
        let again = eval(&h, &k, false, run_of(K_STEPS, None), &ran);
        let Outcome::MemoVeto(m) = again else {
            panic!("expected the memo to veto");
        };
        assert_eq!(m.source, VetoSource::SelfCheck);
        assert_eq!(m.detail, "logits of step 3 differ");
        assert_eq!(ran.get(), 1, "a vetoed load does no device work");
        // A veto is for its own key: another program on the same card still checks.
        let mut other = k.clone();
        other.program = "f".repeat(64);
        assert!(matches!(
            eval(&h, &other, false, run_of(K_STEPS, None), &ran),
            Outcome::Clean { .. }
        ));
        assert_eq!(ran.get(), 2);
        // Deleting the memo re-runs the check of the vetoed key.
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(
            eval(&h, &k, false, run_of(K_STEPS, None), &ran),
            Outcome::Clean { .. }
        ));
        assert_eq!(ran.get(), 3);
    }

    #[test]
    fn a_short_run_can_veto_but_never_records_a_clean_note() {
        let h = home("short");
        let k = key();
        let ran = Cell::new(0);
        let Outcome::Clean { steps, memo } = eval(&h, &k, false, run_of(5, None), &ran) else {
            panic!("expected clean");
        };
        assert_eq!((steps, memo), (5, None));
        assert!(g4_veto::read(&h, &k.device_uid, &k.stack_hash, &k.program).is_none());
        // The next load checks again.
        assert!(matches!(
            eval(&h, &k, false, run_of(5, Some("seq_pos 9 vs 10")), &ran),
            Outcome::Veto { .. }
        ));
        assert_eq!(ran.get(), 2);
        assert!(g4_veto::vetoed(&h, &k.device_uid, &k.stack_hash, &k.program).is_some());
    }

    #[test]
    fn a_sentinel_veto_declines_every_program_and_a_sentinel_clean_never_skips_the_check() {
        let h = home("sentinel");
        let k = key();
        let ran = Cell::new(0);
        let note = |verdict| {
            VetoMemo::new(
                &k.device_uid,
                &k.stack_hash,
                g4_veto::ANY_PROGRAM,
                verdict,
                VetoSource::Sentinel,
                "sentinel",
            )
        };
        g4_veto::record(&h, &note(Verdict::Clean)).unwrap();
        assert!(matches!(
            eval(&h, &k, false, run_of(K_STEPS, None), &ran),
            Outcome::Clean { .. }
        ));
        assert_eq!(
            ran.get(),
            1,
            "a sentinel clean note is not this program's check"
        );
        let mut other = k.clone();
        other.program = "e".repeat(64);
        g4_veto::record(&h, &note(Verdict::Veto)).unwrap();
        for key in [&k, &other] {
            let Outcome::MemoVeto(m) = eval(&h, key, false, run_of(K_STEPS, None), &ran) else {
                panic!("the sentinel veto covers every program");
            };
            assert_eq!(m.source, VetoSource::Sentinel);
        }
        assert_eq!(ran.get(), 1);
    }

    #[test]
    fn an_unreadable_memo_is_no_memo_and_the_check_reruns() {
        let h = home("corrupt");
        let k = key();
        let path = k.memo_path(&h);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not json").unwrap();
        let ran = Cell::new(0);
        assert!(matches!(
            eval(&h, &k, false, run_of(K_STEPS, None), &ran),
            Outcome::Clean { .. }
        ));
        assert_eq!(ran.get(), 1);
    }

    #[test]
    fn a_failed_run_records_nothing_and_a_memo_write_failure_still_vetoes() {
        let h = home("err");
        let k = key();
        let r = evaluate(
            false,
            || Ok(h.clone()),
            || Ok(k.clone()),
            || Err(CheckError::Unavailable("twin".into())),
        );
        assert_eq!(r, Err(CheckError::Unavailable("twin".into())));
        assert!(g4_veto::list(&h).is_empty());
        // The home is a regular file: the memo cannot be written, the verdict stands.
        let file = h.join("not-a-dir");
        std::fs::write(&file, b"x").unwrap();
        let ran = Cell::new(0);
        let Outcome::Veto { memo, .. } = eval(&file, &k, false, run_of(K_STEPS, Some("x")), &ran)
        else {
            panic!("expected a veto");
        };
        assert!(memo.is_err());
    }

    // ---------------------------------------------------------- kill switch

    #[test]
    fn the_kill_switch_bypasses_everything_even_a_recorded_veto() {
        assert!(!bypassed(Ok(true)));
        assert!(bypassed(Ok(false)));
        assert!(bypassed(
            Err("HIPFIRE_INKLING2_OWNED_DECODE=\"off\"".into())
        ));
        let h = home("kill");
        let k = key();
        let ran = Cell::new(0);
        eval(&h, &k, false, run_of(K_STEPS, Some("x")), &ran);
        assert_eq!(ran.get(), 1);
        let before = g4_veto::list(&h);
        // Bypassed: no home lookup, no identity read, no memo read, no run.
        let out = evaluate(
            true,
            || panic!("the kill switch must not resolve the home"),
            || panic!("the kill switch must not read the device identity"),
            || panic!("the kill switch must not run the check"),
        )
        .unwrap();
        assert_eq!(out, Outcome::Bypassed);
        assert_eq!(g4_veto::list(&h), before);
    }

    // -------------------------------------------- the memo is a note, not an authority

    /// The load's vet of a key through the real memo decision, counting how often it is asked.
    fn memo_vet<'a>(
        h: &'a Path,
        k: &'a CheckKey,
        asked: &'a Cell<u32>,
    ) -> impl FnOnce(&mut Rc<()>) -> Vet + 'a {
        move |_| {
            asked.set(asked.get() + 1);
            match evaluate(
                false,
                || Ok(h.to_path_buf()),
                || Ok(k.clone()),
                || panic!("a memoised key needs no run"),
            )
            .unwrap()
            {
                Outcome::MemoClean => Vet::Admit,
                Outcome::MemoVeto(m) => Vet::Decline(Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::SelfCheckVeto(m.detail),
                }),
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    #[test]
    fn a_clean_memo_never_admits_a_program_no_authority_attached() {
        let h = home("note");
        let k = key();
        let ran = Cell::new(0);
        // A `clean` self-check note of this very key is on disk.
        assert!(matches!(
            eval(&h, &k, false, run_of(K_STEPS, None), &ran),
            Outcome::Clean { .. }
        ));
        assert_eq!(
            g4_veto::read(&h, &k.device_uid, &k.stack_hash, &k.program)
                .unwrap()
                .verdict,
            Verdict::Clean
        );

        // No attach (a G4 refusal, a ledger decline, a corpus decline, a fatal setup error): the veto is never
        // consulted, so the note cannot turn the decline into a program.
        let asked = Cell::new(0);
        let declines = [
            DeclineReason::G4InnerErr("boundary 7 is weaker than the admission table".into()),
            DeclineReason::TableDrift,
            DeclineReason::NotQualifiedDevice,
            DeclineReason::LedgerMissingEntry,
            DeclineReason::RegistryNotEnabled,
            DeclineReason::Other("no receipt corpus".into()),
        ];
        for reason in declines {
            for scope in [DeclineScope::LoadSticky, DeclineScope::BucketSticky] {
                let want = Declined {
                    scope,
                    reason: reason.clone(),
                };
                let (out, retire) = veto_after_attach(
                    HostPrepared::<Rc<()>>::Declined(want.clone()),
                    memo_vet(&h, &k, &asked),
                );
                assert!(retire.is_none());
                assert!(
                    matches!(&out, HostPrepared::Declined(d) if *d == want),
                    "{reason:?} must stay declined"
                );
            }
        }
        let (out, retire) = veto_after_attach(
            HostPrepared::<Rc<()>>::Fatal("setup error".into()),
            memo_vet(&h, &k, &asked),
        );
        assert!(retire.is_none());
        assert!(matches!(&out, HostPrepared::Fatal(r) if r == "setup error"));
        assert_eq!(asked.get(), 0, "no attach, no memo lookup");

        // An attached program passes through the note unchanged: the note is not an authority, it is only
        // not a refusal.
        let program = Rc::new(());
        let (out, retire) = veto_after_attach(
            HostPrepared::Ready(Rc::clone(&program)),
            memo_vet(&h, &k, &asked),
        );
        assert_eq!(asked.get(), 1);
        assert!(retire.is_none());
        assert!(matches!(out, HostPrepared::Ready(_)));
    }

    #[test]
    fn the_veto_refuses_an_attached_program_and_hands_it_back_to_be_retired() {
        let h = home("refuse");
        let k = key();
        let ran = Cell::new(0);
        eval(
            &h,
            &k,
            false,
            run_of(K_STEPS, Some("logits of step 2 differ")),
            &ran,
        );
        let asked = Cell::new(0);
        let program = Rc::new(());
        let (out, retire) = veto_after_attach(
            HostPrepared::Ready(Rc::clone(&program)),
            memo_vet(&h, &k, &asked),
        );
        assert_eq!(asked.get(), 1);
        match out {
            HostPrepared::Declined(Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::SelfCheckVeto(why),
            }) => assert_eq!(why, "logits of step 2 differ"),
            _ => panic!("an attached program under a veto must decline the load"),
        }
        // The program comes back to be retired (its queue is idle), not dropped by the veto.
        assert!(retire.is_some());
        assert_eq!(Rc::strong_count(&program), 2);
        drop(retire);
        assert_eq!(Rc::strong_count(&program), 1);

        // A fatal veto leaks the program: a queue that may still be executing is never dropped.
        let (out, retire) =
            veto_after_attach(HostPrepared::Ready(Rc::clone(&program)), |_: &mut Rc<()>| {
                Vet::Fatal("wedged".into())
            });
        assert!(retire.is_none());
        assert!(matches!(&out, HostPrepared::Fatal(r) if r == "wedged"));
        assert_eq!(Rc::strong_count(&program), 2, "leaked, never dropped");
    }

    // ------------------------------------------------------------- compare

    fn arm() -> ArmDigest {
        ArmDigest {
            logits: vec![[1; 32], [2; 32]],
            seq_pos: 40,
            caps: vec![40; 3],
            tags: vec![vec![8, 9]; 3],
            written: vec![[3; 32]; 3],
            conv: vec![[4; 32]; 3],
            arena: [5; 32],
            fa2: [6; 32],
        }
    }

    #[test]
    fn the_comparison_names_the_first_differing_site() {
        let a = arm();
        assert_eq!(first_difference(&a, &arm()), None);
        let mut b = arm();
        b.logits[1] = [9; 32];
        b.fa2 = [0; 32];
        assert!(first_difference(&a, &b)
            .unwrap()
            .starts_with("logits of step 1"));
        let mut b = arm();
        b.seq_pos = 41;
        assert!(first_difference(&a, &b).unwrap().starts_with("seq_pos"));
        let mut b = arm();
        b.caps[2] = 1;
        assert!(first_difference(&a, &b).unwrap().contains("visit_cap"));
        let mut b = arm();
        b.tags[1][0] = 0;
        assert_eq!(
            first_difference(&a, &b).unwrap(),
            "visit 1 position tags differ"
        );
        let mut b = arm();
        b.written[2] = [0; 32];
        assert_eq!(
            first_difference(&a, &b).unwrap(),
            "visit 2 written K/V rows differ"
        );
        let mut b = arm();
        b.conv[0] = [0; 32];
        assert_eq!(
            first_difference(&a, &b).unwrap(),
            "visit 0 conv history differ"
        );
        let mut b = arm();
        b.arena = [0; 32];
        assert!(first_difference(&a, &b).unwrap().contains("arena"));
        let mut b = arm();
        b.fa2 = [0; 32];
        assert!(first_difference(&a, &b).unwrap().contains("FA2"));
        let mut b = arm();
        b.logits.pop();
        assert!(first_difference(&a, &b).unwrap().starts_with("step count"));
    }

    #[test]
    fn the_stray_write_digest_skips_only_the_written_rows() {
        let rb = 4;
        let mut plane = vec![7u8; 10 * rb];
        let runs = [(2, 3), (7, 1)];
        let d = hash_outside(&plane, &runs, rb);
        // A change inside a written run is invisible to it, anywhere else it moves the digest.
        plane[2 * rb] = 0;
        plane[7 * rb + 3] = 0;
        assert_eq!(hash_outside(&plane, &runs, rb), d);
        for row in [0usize, 1, 5, 6, 8, 9] {
            let mut p = vec![7u8; 10 * rb];
            p[row * rb + 1] = 1;
            assert_ne!(hash_outside(&p, &runs, rb), d, "row {row}");
        }
    }

    #[test]
    fn slot_runs_merge_wrap_and_dedup() {
        // A full-attention visit appends past the cursor: one run.
        assert_eq!(slot_runs(100, 32, 4096), vec![(100, 32)]);
        // An SWA ring wraps: two runs, sorted.
        assert_eq!(slot_runs(1020, 8, 1024), vec![(0, 4), (1020, 4)]);
        // More steps than ring rows: every slot once.
        assert_eq!(slot_runs(5, 40, 16), vec![(0, 16)]);
        assert_eq!(slot_runs(0, 1, 1), vec![(0, 1)]);
    }

    #[test]
    fn the_check_tokens_are_deterministic_and_inside_the_vocabulary() {
        let a = check_tokens(K_STEPS, 200_058);
        assert_eq!(a, check_tokens(K_STEPS, 200_058));
        assert_eq!(a.len(), K_STEPS);
        assert!(a.iter().all(|&t| (100..200_058 - 100).contains(&t)));
        assert!(check_tokens(4, 10).iter().all(|&t| t == 100));
    }

    #[test]
    fn the_logits_digest_is_bit_exact() {
        let a = [1.0f32, f32::NAN, -0.0];
        assert_eq!(f32_digest(&a), f32_digest(&a));
        // -0.0 and 0.0 are different bits, so different logits.
        assert_ne!(f32_digest(&[0.0]), f32_digest(&[-0.0]));
        assert_ne!(f32_digest(&[1.0, 2.0]), f32_digest(&[2.0, 1.0]));
    }

    /// A device-free state with an SWA ring of 8 rows and a full visit of 32.
    fn stub() -> Inkling2GpuState {
        let mut gs = Inkling2GpuState::cpu_stub();
        gs.visit_rows = vec![8, 32];
        gs.visit_pos_tags = vec![vec![0; 8], vec![0; 32]];
        gs.visit_cap = vec![0, 0];
        gs
    }

    #[test]
    fn forged_cursors_are_what_a_prefill_leaves_and_come_back_exactly() {
        use crate::gpu_prefill::check_pre_block_tags;
        let mut gs = stub();
        // A live state mid-request: five rows taken, the ring not yet wrapped.
        gs.commit_step_rows(0, 5);
        let live = (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone());
        let saved = Cursors::take(&gs);
        // Ahead of the live position, past the SWA ring's wrap, and back at the start of a fresh state.
        for pos in [20usize, 31, 0] {
            forge_cursors(&mut gs, pos);
            assert_eq!((gs.seq_pos, gs.visit_cap.clone()), (pos, vec![pos, pos]));
            check_pre_block_tags(&gs, 0, true, pos).expect("the SWA visit's tags");
            check_pre_block_tags(&gs, 1, false, pos).expect("the full visit's tags");
        }
        saved.restore(&mut gs);
        assert_eq!(
            (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone()),
            live,
            "the check leaves the live cursors and tags exactly as they were"
        );
    }

    #[test]
    fn decisions_are_listed_in_order_named_by_bucket_and_capped() {
        let mut s = SelfCheckStats::default();
        s.record(Some("aa"), CheckVerdict::MemoClean, 1.0);
        let before = s.events.len();
        s.record(None, CheckVerdict::Unavailable("no identity".into()), 2.0);
        s.label_since(before, (129, 192));
        assert_eq!(s.events.len(), 2);
        assert_eq!(
            s.events[0].bucket, None,
            "an earlier decision keeps its (absent) label"
        );
        assert_eq!(s.events[1].bucket, Some((129, 192)));
        assert_eq!(s.events[1].digest, None);
        // A label that is already set is never rewritten by a later prepare's labelling.
        s.label_since(0, (1, 128));
        assert_eq!(s.events[0].bucket, Some((1, 128)));
        assert_eq!(s.events[1].bucket, Some((129, 192)));
        for i in 0..2 * EVENT_CAP {
            s.record(Some("bb"), CheckVerdict::MemoClean, i as f64);
        }
        assert_eq!(s.events.len(), EVENT_CAP, "the list is bounded");
        assert_eq!(
            s.events[0].digest.as_deref(),
            Some("aa"),
            "the oldest decisions stay"
        );
    }
}
