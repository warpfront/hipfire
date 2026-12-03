// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 4 hardware proofs (exact gfx1100, exact gfx1151 or exact gfx1201, lab): STATUS gate 7 (fail-closed
//! refusal, Redline purity) and the per-load counters of gate 6. One cell per process (`--exact`), driven by
//! `S4_NEG` / `S4_POLICY`. The card is told apart at runtime (`gpu.arch_caps.is_gfx1151()` / `is_gfx1201()`); every
//! gfx1100 path is unchanged, and exact gfx1201 (the R9700 owned route under the product default
//! `HIPFIRE_INKLING2_OWNED_DECODE` not `0`, with the PM4 opt-in) takes the gfx1100 paths with its own policy.
//!
//! * `m4b_s4_negative` (`S4_NEG=<kind>`): a refusal cell. Every kind routes the WHOLE token to the incumbent
//!   route before any owned stage: the owned counters show no owned step, no submit, no failure, health stays
//!   `Usable`, the logits are bitwise the incumbent's, the decline is sticky per load or per bucket with the
//!   sticky counter. The incumbent is the retained PM4 route R on gfx1100 and the product eager route (PM mix
//!   loaded) on gfx1151.
//!   Kinds (both cards): `arch`, `nonlocal`, `unadmitted_bucket`, `unadmitted_codec`, `prepare_error`,
//!   `no_registry`, `no_registry_slab`, `late_registry`, `no_provenance`. gfx1100 only (G4): `tampered`, `unpinned`,
//!   `drift_kernel`, `drift_rocm`.
//!   gfx1151 has no R warm token: the first token of every bucket is a frozen-eager warm token (a controller
//!   bypass; only `OwnedStats.warm_steps` moves), so the load-sticky kinds count 5 sticky hits and 6 fallbacks.
//! * `m4b_s4_fault` (`S4_FAULT=stage|submit|wait|readback`): after a possible submit the token aborts (lab host
//!   fault seam, mechanism (c)): health per the verdict table, no retry on any backend, nothing staged, and
//!   (NeedsReset) one reset restores bitwise incumbent rows.
//! * `m4b_s4_purity` (`S4_POLICY=off|on`, gfx1100 only): the retained PM4 tape and its IB, normalized (owner +
//!   offset), recorded with the owned route off, on, and after a refusal.
//! * `load_unload_cycles` (`S4_CYCLES`, default 6; gfx1100 only; the arm is the card's default policy: owned on
//!   exact gfx1100 with the corpus, `HIPFIRE_INKLING2_OWNED_DECODE=0` for the kill arm): that many full
//!   load -> three decoded tokens -> drop cycles in ONE process, printing `cycles: <i> free_mib <x>` (hipMemGetInfo
//!   after the drop and the pool drain; `i` is `baseline` before the first load) with the process's device-byte
//!   ledger and its own VRAM beside it.
//! * `halo_tables` (CPU, not ignored): the Halo counter tables of `m4b_s4_negative`, reproduced with the real
//!   `OwnedController` over a mock host.
//!
//! Environment: `INKLING2_MQ4`, `INKLING2_KV`, `INKLING2_CASES` (`c2053|c4100|c8200`), `S4_OUT` (receipt dir),
//! `HIPFIRE_LAB_INKLING2_OWNED_CORPUS` (the receipt corpus). gfx1100: `HIPFIRE_REPLAY_BACKEND=redline
//! HIPFIRE_REPLAY_TRANSPORT=pm4`, `HIPFIRE_GRAPH` unset. gfx1151: no PM4 env; `HIPFIRE_GRAPH`, `HIPFIRE_AR_GRAPH`
//! and `HIPFIRE_REPLAY_BACKEND` unset (an explicit pin keeps its own route). `load_unload_cycles` takes no `S4_OUT`.
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_serve::{
    install_owned_policy, owned_stats, serve_stats, set_lab_route_to_r,
};
use hipfire_arch_inkling2::gpu::{upload, DecodeHealth};
use hipfire_arch_inkling2::railgun_decode::lab::{
    self, AdmitFault, AdmittedSet, RunFault, StackField,
};
use hipfire_arch_inkling2::railgun_decode::{DeclineReason, DeclineScope};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_plain_ar_gpu, forward_prefill_gpu, Inkling2Bundle,
    Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use oracle::{reset, tokens};
use rdna_compute::{Gpu, GpuTensor};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;

// ------------------------------------------------------------------ harness

fn cap() -> usize {
    match std::env::var("INKLING2_CASES").as_deref() {
        Ok("c4100") => 4100,
        Ok("c8200") => 8200,
        Ok("c2053") | Err(_) => 2053,
        Ok(o) => panic!("INKLING2_CASES {o}"),
    }
}

fn codec() -> Inkling2KvCodec {
    match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    }
}

fn gpu(registry_first: bool) -> Gpu {
    if registry_first {
        // The ledger's provenance: recording must be on before the first model allocation.
        hip_bridge::registry::enable_programmatic();
    }
    Gpu::init().expect("gpu")
}

fn load_kv(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Inkling2Bundle {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, codec).expect("upload");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn out_file(name: &str) -> std::fs::File {
    let dir = std::env::var("S4_OUT").expect("S4_OUT");
    std::fs::create_dir_all(&dir).expect("out dir");
    std::fs::File::create(format!("{dir}/{name}.jsonl")).expect("out file")
}

/// `pre_enable_bytes`: allocate that many bytes BEFORE the registry is switched on (an allocation with no
/// provenance); the registry is then enabled before the model's first allocation.
fn setup_ex(
    registry_first: bool,
    policy_on: bool,
    pre_enable_bytes: Option<usize>,
) -> (
    Gpu,
    Inkling2Bundle,
    Vec<u32>,
    Option<hip_bridge::DeviceBuffer>,
) {
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH unset"
    );
    let mut gpu = gpu(registry_first && pre_enable_bytes.is_none());
    let pre = pre_enable_bytes.map(|n| {
        let buf = gpu.hip.malloc(n).expect("pre-enable allocation");
        hip_bridge::registry::enable_programmatic();
        buf
    });
    let halo = gpu.arch_caps.is_gfx1151();
    if halo {
        // Exact gfx1151: no PM4 tape and no R. The owned hook runs only on the unpinned-Halo eager reason.
        for var in ["HIPFIRE_AR_GRAPH", "HIPFIRE_REPLAY_BACKEND"] {
            assert!(
                std::env::var(var).is_err(),
                "the Halo owned route needs {var} unset"
            );
        }
    } else {
        assert!(
            hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in(&gpu),
            "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4"
        );
    }
    let max_seq = cap();
    let mut b = load_kv(&mut gpu, max_seq, codec());
    // The owned route is the gfx1100 default (the lab opt-in on exact gfx1201): the off arm installs the
    // incumbent policy explicitly.
    let policy = if !policy_on {
        OwnedDecodePolicy::Incumbent
    } else if halo {
        OwnedDecodePolicy::TryQualifiedGfx1151
    } else if gpu.arch_caps.is_gfx1201() {
        OwnedDecodePolicy::TryQualifiedGfx1201
    } else {
        OwnedDecodePolicy::TryQualifiedGfx1100
    };
    install_owned_policy(&mut b, policy).expect("policy");
    ensure_decode_arena(&mut gpu, &mut b).expect("arena");
    (gpu, b, tokens(max_seq + 16), pre)
}

fn setup(registry_first: bool, policy_on: bool) -> (Gpu, Inkling2Bundle, Vec<u32>) {
    let (gpu, b, toks, _) = setup_ex(registry_first, policy_on, None);
    (gpu, b, toks)
}

/// The load's warm token (R's eager token on gfx1100; the owned program needs every module resolved), then a
/// reset. On gfx1151 there is no R warm token: the first token of every bucket is the frozen-eager warm token,
/// taken inside the owned schedule, so this only resets.
fn warm(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32]) {
    reset(b, gpu);
    if gpu.arch_caps.is_gfx1151() {
        return;
    }
    let mut l = Vec::new();
    forward_plain_ar_gpu(b, gpu, toks[0], 0, &mut l).expect("warm token");
    reset(b, gpu);
}

/// `(first position, tokens)` of a visit and whether it starts from a reset.
type Visit = (usize, usize, bool);

/// The deciding schedule: three tokens of bucket A, two of bucket B (the next bucket), then a reset and two more
/// of A (a return to a bucket that has already been decided).
fn schedule(b: &Inkling2Bundle) -> Vec<Visit> {
    let bk = b
        .gpu_state
        .as_ref()
        .unwrap()
        .decode_arena
        .as_ref()
        .unwrap()
        .buckets()
        .to_vec();
    assert!(bk.len() >= 3, "need three buckets, have {}", bk.len());
    let a = bk[1].lo as usize - 1;
    let c = bk[2].lo as usize - 1;
    assert!(a + 3 <= bk[1].hi as usize && c + 2 <= bk[2].hi as usize);
    vec![(a, 3, true), (c, 2, false), (a, 2, true)]
}

fn advance(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], first: usize) {
    let seq = b.gpu_state.as_ref().unwrap().seq_pos;
    if first > seq {
        forward_prefill_gpu(b, gpu, &toks[seq..first], seq, PrefillLogits::None)
            .expect("advance prefill");
    }
}

fn run_schedule(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    toks: &[u32],
    sch: &[Visit],
) -> Vec<Vec<u32>> {
    let mut rows = Vec::new();
    for &(first, n, fresh) in sch {
        if fresh {
            reset(b, gpu);
        }
        advance(b, gpu, toks, first);
        for i in 0..n {
            let p = first + i;
            let mut l = Vec::new();
            forward_plain_ar_gpu(b, gpu, toks[p], p, &mut l)
                .unwrap_or_else(|e| panic!("token at {p}: {e}"));
            rows.push(bits(&l));
        }
    }
    rows
}

fn mismatches(a: &[Vec<u32>], r: &[Vec<u32>]) -> usize {
    assert_eq!(a.len(), r.len());
    a.iter()
        .zip(r)
        .map(|(x, y)| {
            assert_eq!(x.len(), y.len());
            x.iter().zip(y).filter(|(p, q)| p != q).count()
        })
        .sum()
}

// ------------------------------------------------------------- negatives

struct Want {
    owned_steps: u64,
    prepares: u64,
    sticky_hits: u64,
    fallback: u64,
    /// gfx1151 only (0 and unchecked on gfx1100): frozen-eager warm tokens.
    warm_steps: u64,
    scope: DeclineScope,
    /// Prefix of the `Debug` of the first decline's reason.
    reason: &'static str,
}

fn want_load_on(halo: bool, prepares: u64, reason: &'static str) -> Want {
    // gfx1100: 7 tokens, the first one decides (prepare or admission check), the other six are sticky hits.
    // gfx1151: the first token of A is the warm bypass, the second decides, the other five are sticky hits.
    let (sticky_hits, fallback, warm_steps) = if halo { (5, 6, 1) } else { (6, 7, 0) };
    Want {
        owned_steps: 0,
        prepares,
        sticky_hits,
        fallback,
        warm_steps,
        scope: DeclineScope::LoadSticky,
        reason,
    }
}

/// Replace a hazard resource of the program (the FA2 LSE plane) with fine-grained device VRAM: a real
/// non-local allocation in the ledger.
fn swap_in_fine_grained_lse(gpu: &mut Gpu, b: &mut Inkling2Bundle) {
    let gs = b.gpu_state.as_mut().unwrap();
    let old = &gs.fa2_lse;
    let buf = gpu
        .hip
        .malloc_peer_finegrained(old.buf.size())
        .expect("fine-grained VRAM (hipExtMallocWithFlags)");
    let new = GpuTensor {
        buf,
        shape: old.shape.clone(),
        dtype: old.dtype,
    };
    let old = std::mem::replace(&mut gs.fa2_lse, new);
    gpu.free_tensor(old).expect("free the replaced plane");
}

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1151 card"]
fn m4b_s4_negative() {
    let kind = std::env::var("S4_NEG").expect("S4_NEG");
    let registry_first = !matches!(
        kind.as_str(),
        "no_registry" | "no_registry_slab" | "late_registry"
    );
    let pre_bytes = (kind == "no_provenance").then_some(256usize << 20);
    let (mut gpu, mut b, toks, pre) = setup_ex(registry_first, true, pre_bytes);
    let halo = gpu.arch_caps.is_gfx1151();
    let want_load = move |prepares: u64, reason: &'static str| want_load_on(halo, prepares, reason);
    let mut out = out_file(&format!("s4-neg-{kind}-{:?}-{}", codec(), cap()));
    let mut line = |v: serde_json::Value| writeln!(out, "{v}").expect("write");
    if kind == "nonlocal" {
        swap_in_fine_grained_lse(&mut gpu, &mut b);
    }
    if let Some(buf) = pre {
        // The program's FA2 LSE plane becomes an allocation made before the registry was enabled: no entry.
        let gs = b.gpu_state.as_mut().unwrap();
        assert!(
            buf.size() >= gs.fa2_lse.buf.size(),
            "the pre-enable buffer is large enough"
        );
        let new = GpuTensor {
            buf,
            shape: gs.fa2_lse.shape.clone(),
            dtype: gs.fa2_lse.dtype,
        };
        let old = std::mem::replace(&mut gs.fa2_lse, new);
        gpu.free_tensor(old).expect("free the replaced plane");
    }
    warm(&mut b, &mut gpu, &toks);
    let sch = schedule(&b);
    // The reference: the same schedule through the incumbent alone (a per-call bypass, nothing latched): R on
    // gfx1100, the product eager route on gfx1151.
    set_lab_route_to_r(&mut b, true).unwrap();
    let ref_rows = run_schedule(&mut b, &mut gpu, &toks, &sch);
    set_lab_route_to_r(&mut b, false).unwrap();
    reset(&mut b, &mut gpu);
    let s0 = owned_stats(&b).expect("owned stats");
    let base = s0.counters;
    if halo {
        assert_eq!(
            (base, s0.warm_steps),
            (Default::default(), 0),
            "the eager reference chain moved no owned counter and no warm step"
        );
    } else {
        assert_eq!(base.owned_steps, 0, "the reference chain ran no owned step");
    }

    let a_bucket = {
        let bk = b
            .gpu_state
            .as_ref()
            .unwrap()
            .decode_arena
            .as_ref()
            .unwrap()
            .buckets()[1]
            .clone();
        (bk.lo, bk.hi)
    };
    let want = match kind.as_str() {
        "tampered" | "unpinned" | "drift_kernel" | "drift_rocm" if halo => {
            panic!("S4_NEG {kind}: G4 only: not applicable on Halo")
        }
        "arch" => {
            // The forced name must differ from the program's arch (gfx1151, gfx1201): gfx1100 on both lab
            // cards, gfx1201 on gfx1100.
            let forced = if halo || gpu.arch_caps.is_gfx1201() {
                "gfx1100"
            } else {
                "gfx1201"
            };
            lab::set_admit_fault(Some(AdmitFault::Arch(forced.into())));
            want_load(1, "NotQualifiedDevice")
        }
        "tampered" => {
            lab::set_admit_fault(Some(AdmitFault::TamperedTable));
            want_load(1, "TableDrift")
        }
        "unpinned" => {
            lab::set_admit_fault(Some(AdmitFault::UnpinnedTable));
            want_load(1, "TableDrift")
        }
        "drift_kernel" => {
            lab::set_admit_fault(Some(AdmitFault::StackDrift(StackField::Kernel)));
            want_load(1, "TableDrift")
        }
        "drift_rocm" => {
            lab::set_admit_fault(Some(AdmitFault::StackDrift(StackField::RocmVersion)));
            want_load(1, "TableDrift")
        }
        "nonlocal" => want_load(1, "LedgerWrongKind(FineGrained)"),
        "no_registry" => want_load(1, "RegistryNotEnabled"),
        // The registry never came on but the weights stay slab-packed (the default): the pointer tables are
        // standalone allocations either way, so the program builds and the load declines at the registry check,
        // exactly as `no_registry` (that cell switches the slabs off; this one proves the slabs change nothing).
        "no_registry_slab" => want_load(1, "RegistryNotEnabled"),
        "no_provenance" => want_load(1, "LedgerMissingEntry"),
        "late_registry" => {
            // The registry comes on only after the load: nothing the load allocated has provenance.
            hip_bridge::registry::enable_programmatic();
            want_load(1, "LedgerMissingEntry")
        }
        "unadmitted_codec" => {
            lab::set_admitted(AdmittedSet {
                codec_f16_only: Some(codec() != Inkling2KvCodec::F16),
                buckets: None,
            });
            want_load(0, "UnadmittedCodec")
        }
        "unadmitted_bucket" => {
            lab::set_admitted(AdmittedSet {
                codec_f16_only: None,
                buckets: Some(vec![a_bucket]),
            });
            if halo {
                // A: warm bypass, then two owned steps (one prepare); B: warm bypass, then a bucket decline
                // without a prepare; after the reset A's two tokens run owned again (program held).
                Want {
                    owned_steps: 4,
                    prepares: 1,
                    sticky_hits: 0,
                    fallback: 1,
                    warm_steps: 2,
                    scope: DeclineScope::BucketSticky,
                    reason: "UnadmittedBucket",
                }
            } else {
                // A runs owned (3 + 2 tokens), B is declined bucket-sticky without a prepare.
                Want {
                    owned_steps: 5,
                    prepares: 1,
                    sticky_hits: 1,
                    fallback: 2,
                    warm_steps: 0,
                    scope: DeclineScope::BucketSticky,
                    reason: "UnadmittedBucket",
                }
            }
        }
        "prepare_error" => {
            lab::set_prepare_error(true);
            if halo {
                // A: warm, prepare + decline, one sticky hit; B: warm, prepare + decline; after the reset A's
                // two tokens are sticky hits.
                Want {
                    owned_steps: 0,
                    prepares: 2,
                    sticky_hits: 3,
                    fallback: 5,
                    warm_steps: 2,
                    scope: DeclineScope::BucketSticky,
                    reason: "Other(\"lab-forced owned prepare error\")",
                }
            } else {
                // A and B each prepare once and decline; every other token is a sticky hit.
                Want {
                    owned_steps: 0,
                    prepares: 2,
                    sticky_hits: 5,
                    fallback: 7,
                    warm_steps: 0,
                    scope: DeclineScope::BucketSticky,
                    reason: "Other(\"lab-forced owned prepare error\")",
                }
            }
        }
        o => panic!("S4_NEG {o}"),
    };

    let fx0 = memory_effects::snapshot();
    let rows = run_schedule(&mut b, &mut gpu, &toks, &sch);
    let fx = memory_effects::snapshot().since(fx0);
    lab::clear();
    let s = owned_stats(&b).expect("owned stats");
    let c = s.counters;
    let mm = mismatches(&rows, &ref_rows);
    let d = |a: u64, z: u64| a - z;
    line(json!({
        "kind": kind, "codec": format!("{:?}", codec()), "cap": cap(), "tokens": rows.len(),
        "delta": {"owned_steps": d(c.owned_steps, base.owned_steps),
                  "g4_admitted_steps": d(c.g4_admitted_steps, base.g4_admitted_steps),
                  "submits": d(c.submits, base.submits), "retired": d(c.retired, base.retired),
                  "commits": d(c.commits, base.commits),
                  "fallback_tokens": d(c.fallback_tokens, base.fallback_tokens),
                  "sticky_hits": d(c.sticky_hits, base.sticky_hits),
                  "prepares": d(c.prepares, base.prepares)},
        "first_decline": format!("{:?}", s.first_decline), "load_sticky": format!("{:?}", s.load_sticky),
        "first_failure": format!("{:?}", s.first_failure), "quarantined": s.quarantined,
        "health": format!("{:?}", b.decode_health()),
        "logits_words": rows.iter().map(Vec::len).sum::<usize>(), "mismatched_words": mm,
        "hip_effects": format!("{fx:?}"),
    }));
    // The whole token went to R: its logits are bitwise R's.
    assert!(rows.iter().map(Vec::len).sum::<usize>() > 0);
    assert_eq!(mm, 0, "{kind}: a refused token must produce R's logits");
    assert_eq!(
        b.decode_health(),
        DecodeHealth::Usable,
        "{kind}: a refusal latches nothing"
    );
    assert!(
        s.first_failure.is_none() && !s.quarantined,
        "{kind}: no failure"
    );
    let (scope, reason, _) = s
        .first_decline
        .clone()
        .unwrap_or_else(|| panic!("{kind}: no decline"));
    assert_eq!(scope, want.scope, "{kind}: decline scope");
    assert!(
        format!("{reason:?}").starts_with(want.reason),
        "{kind}: decline reason {reason:?} (want {})",
        want.reason
    );
    assert_eq!(
        (
            d(c.owned_steps, base.owned_steps),
            d(c.prepares, base.prepares),
            d(c.sticky_hits, base.sticky_hits),
            d(c.fallback_tokens, base.fallback_tokens)
        ),
        (
            want.owned_steps,
            want.prepares,
            want.sticky_hits,
            want.fallback
        ),
        "{kind}: counters (owned, prepares, sticky, fallback)"
    );
    if halo {
        assert_eq!(
            s.warm_steps, want.warm_steps,
            "{kind}: frozen-eager warm tokens"
        );
    }
    // Before stage: every owned step that ran is a full commit, a refused token never counted a submit.
    let owned = d(c.owned_steps, base.owned_steps);
    assert_eq!(
        (
            d(c.g4_admitted_steps, base.g4_admitted_steps),
            d(c.submits, base.submits),
            d(c.retired, base.retired),
            d(c.commits, base.commits)
        ),
        (owned, owned, owned, owned),
        "{kind}: owned_steps == g4_admitted == submits == retired == commits (no refused token staged)"
    );
    match want.scope {
        DeclineScope::LoadSticky => assert!(s.load_sticky.is_some(), "{kind}: load-sticky"),
        _ => assert!(s.load_sticky.is_none(), "{kind}: bucket scope only"),
    }
    let _ = DeclineReason::TableDrift;
    eprintln!("m4b_s4_negative {kind}: PASS");
}

// ------------------------------------------------------- post-submit faults

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1151 card"]
fn m4b_s4_fault() {
    let which = std::env::var("S4_FAULT").expect("S4_FAULT");
    let step = match which.as_str() {
        "stage" => RunFault::Stage,
        "submit" => RunFault::Submit,
        "wait" => RunFault::Wait,
        "readback" => RunFault::Readback,
        o => panic!("S4_FAULT {o}"),
    };
    let (mut gpu, mut b, toks) = setup(true, true);
    let halo = gpu.arch_caps.is_gfx1151();
    // gfx1151: the first token of the chain's bucket is the frozen-eager warm token (not an owned step).
    let lead = usize::from(halo);
    let mut out = out_file(&format!("s4-fault-{which}-{:?}-{}", codec(), cap()));
    let mut line = |v: serde_json::Value| writeln!(out, "{v}").expect("write");
    warm(&mut b, &mut gpu, &toks);
    let sch = schedule(&b);
    let first = sch[0].0;
    let chain = |b: &mut Inkling2Bundle, gpu: &mut Gpu, n: usize| -> Vec<Vec<u32>> {
        reset(b, gpu);
        advance(b, gpu, &toks, first);
        (0..n)
            .map(|i| {
                let mut l = Vec::new();
                forward_plain_ar_gpu(b, gpu, toks[first + i], first + i, &mut l)
                    .unwrap_or_else(|e| panic!("token {i}: {e}"));
                bits(&l)
            })
            .collect()
    };
    set_lab_route_to_r(&mut b, true).unwrap();
    let ref_rows = chain(&mut b, &mut gpu, 4);
    set_lab_route_to_r(&mut b, false).unwrap();
    reset(&mut b, &mut gpu);
    let s0 = owned_stats(&b).unwrap();
    let base = s0.counters;
    if halo {
        assert_eq!(
            (base, s0.warm_steps),
            (Default::default(), 0),
            "the eager reference chain moved no owned counter and no warm step"
        );
    }

    // Two clean owned commits, then the planted fault on the third token.
    reset(&mut b, &mut gpu);
    advance(&mut b, &mut gpu, &toks, first);
    let mut rows = Vec::new();
    for i in 0..2 + lead {
        let mut l = Vec::new();
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[first + i], first + i, &mut l).expect("owned");
        rows.push(bits(&l));
    }
    assert_eq!(
        rows[..],
        ref_rows[..2 + lead],
        "the owned rows before the fault are R's"
    );
    let p = first + 2 + lead;
    if halo {
        assert_eq!(
            owned_stats(&b).unwrap().warm_steps,
            1,
            "one frozen-eager warm token before the owned commits"
        );
    }
    lab::plant_run_fault(step, p as u32);
    let mut l = vec![7.0f32];
    let err = forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut l)
        .expect_err("a faulted token aborts");
    lab::clear();
    assert_eq!(l, vec![7.0f32], "no row exposed to the caller");
    let s = owned_stats(&b).unwrap();
    let c = s.counters;
    let d = |a: u64, z: u64| a - z;
    let health = b.decode_health();
    line(
        json!({"fault": which, "token_error": err, "health": format!("{health:?}"),
        "delta": {"owned_steps": d(c.owned_steps, base.owned_steps),
                  "g4_admitted_steps": d(c.g4_admitted_steps, base.g4_admitted_steps),
                  "submits": d(c.submits, base.submits), "retired": d(c.retired, base.retired),
                  "commits": d(c.commits, base.commits),
                  "fallback_tokens": d(c.fallback_tokens, base.fallback_tokens),
                  "sticky_hits": d(c.sticky_hits, base.sticky_hits)},
        "first_failure": format!("{:?}", s.first_failure), "first_decline": format!("{:?}", s.first_decline),
        "quarantined": s.quarantined}),
    );
    let want_health = if step == RunFault::Wait {
        DecodeHealth::Quarantined
    } else {
        DecodeHealth::NeedsReset
    };
    assert_eq!(
        health, want_health,
        "{which}: health row of the verdict table"
    );
    let (submits, retired) = match step {
        RunFault::Stage | RunFault::Submit => (2, 2),
        RunFault::Wait => (3, 2),
        RunFault::Readback => (3, 3),
    };
    assert_eq!(
        (
            d(c.owned_steps, base.owned_steps),
            d(c.g4_admitted_steps, base.g4_admitted_steps),
            d(c.submits, base.submits),
            d(c.retired, base.retired),
            d(c.commits, base.commits)
        ),
        (3, 3, submits, retired, 2),
        "{which}: counters (owned, g4, submits, retired, commits)"
    );
    assert_eq!(
        (
            d(c.fallback_tokens, base.fallback_tokens),
            d(c.sticky_hits, base.sticky_hits)
        ),
        (0, 0),
        "{which}: after a possible submit nothing is retried on any backend"
    );
    let f = s.first_failure.clone().expect("first failure recorded");
    assert_eq!(f.record.position, p as u32);
    assert!(s.first_decline.is_none());
    // No retry: the very same call again is refused by the health latch with nothing staged or launched.
    let seq = b.gpu_state.as_ref().unwrap().seq_pos;
    assert_eq!(seq, p, "the cursor stayed at the last committed position");
    let fx0 = memory_effects::snapshot();
    let r0 = serve_stats(&b).map(|s| (s.counts.clone(), s.pm4.replays, s.pm4.recordings));
    let again = forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut l).expect_err("no retry");
    let fx = memory_effects::snapshot().since(fx0);
    assert_eq!(
        (fx.launches, fx.htod, fx.dtoh, fx.dtod, fx.memset),
        (0, 0, 0, 0, 0),
        "the refused retry staged / launched nothing: {fx:?}"
    );
    let r1 = serve_stats(&b).map(|s| (s.counts.clone(), s.pm4.replays, s.pm4.recordings));
    assert_eq!(r0, r1, "the retry touched no executor");
    assert_eq!(
        owned_stats(&b).unwrap().counters,
        c,
        "the retry counted nothing"
    );
    assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, p);
    line(json!({"retry_error": again, "retry_hip_effects": format!("{fx:?}")}));
    if step == RunFault::Wait {
        // Quarantined: a reset is refused and the health never clears.
        let gs = b.gpu_state.as_mut().unwrap();
        assert!(
            gs.reset_session_state(&mut gpu).is_err(),
            "Quarantined is not resettable"
        );
        assert_eq!(b.decode_health(), DecodeHealth::Quarantined);
        line(json!({"reset_refused": true}));
    } else {
        // NeedsReset: one reset restores service, and the rows are bitwise R's again.
        let p0 = owned_stats(&b).unwrap().counters.prepares;
        let after = chain(&mut b, &mut gpu, 4);
        assert_eq!(b.decode_health(), DecodeHealth::Usable);
        let mm = mismatches(&after, &ref_rows);
        let c2 = owned_stats(&b).unwrap().counters;
        line(json!({"after_reset": true, "mismatched_words": mm,
            "owned_steps_after": c2.owned_steps - c.owned_steps, "reprepares": c2.prepares - p0}));
        assert_eq!(mm, 0, "{which}: after the reset the owned rows are R's");
        assert_eq!(c2.owned_steps - c.owned_steps, 4);
        if halo {
            assert_eq!(
                owned_stats(&b).unwrap().warm_steps,
                1,
                "the bucket stays warm across the reset"
            );
        }
        assert_eq!(
            c2.prepares - p0,
            1,
            "the executable identity was invalidated: one re-prepare"
        );
        assert_eq!(c2.fallback_tokens, 0);
    }
    eprintln!("m4b_s4_fault {which}: PASS");
}

// ------------------------------------------------------------------- purity

/// Alpha-renames the device addresses of a process: the first allocation seen is 0, the next 1, ... A value is
/// an address iff it lies inside an allocation the HIP runtime tracks. The normalized form of an address is
/// `(allocation ordinal, offset)`: owner + offset.
struct Owners<'g> {
    gpu: &'g Gpu,
    /// base -> (bytes, ordinal)
    known: BTreeMap<u64, (u64, usize)>,
    probes: usize,
}

impl<'g> Owners<'g> {
    fn new(gpu: &'g Gpu) -> Self {
        Self {
            gpu,
            known: BTreeMap::new(),
            probes: 0,
        }
    }

    fn resolve(&mut self, v: u64) -> Option<(usize, u64)> {
        if !(0x1000_0000_0000..0x8000_0000_0000).contains(&v) {
            return None;
        }
        if let Some((&base, &(bytes, id))) = self.known.range(..=v).next_back() {
            if v < base + bytes {
                return Some((id, v - base));
            }
        }
        self.probes += 1;
        let b = self.gpu.railgun_probe_allocation(v).ok()?;
        let id = self.known.len();
        self.known.insert(b.base, (b.bytes, id));
        Some((id, v - b.base))
    }
}

/// The normalized digest of a retained tape's launch list: kernel, grid, block, LDS and the kernarg bytes with
/// every 8-byte word that is a device address replaced by (owner ordinal, offset).
fn tape_norm(gpu: &Gpu) -> (String, usize, usize, usize) {
    let mut owners = Owners::new(gpu);
    let mut h = Sha256::new();
    let mut addrs = 0usize;
    let launches = gpu.replay.recorded_launches();
    let mut symbols = std::collections::BTreeSet::new();
    for l in launches {
        symbols.insert(l.kernel.clone());
        h.update((l.kernel.len() as u64).to_le_bytes());
        h.update(l.kernel.as_bytes());
        for v in l.grid.into_iter().chain(l.block).chain([l.shared_mem]) {
            h.update(v.to_le_bytes());
        }
        h.update((l.kernarg.len() as u64).to_le_bytes());
        let mut i = 0;
        while i < l.kernarg.len() {
            if i % 8 == 0 && i + 8 <= l.kernarg.len() {
                let w = u64::from_le_bytes(l.kernarg[i..i + 8].try_into().unwrap());
                if let Some((id, off)) = owners.resolve(w) {
                    h.update([0xA1]);
                    h.update((id as u64).to_le_bytes());
                    h.update(off.to_le_bytes());
                    addrs += 1;
                    i += 8;
                    continue;
                }
            }
            h.update([l.kernarg[i]]);
            i += 1;
        }
    }
    (
        format!("{:x}", h.finalize()),
        launches.len(),
        symbols.len(),
        addrs,
    )
}

fn raw_tape_digest(gpu: &Gpu) -> String {
    hipfire_arch_inkling2::decode_replay::recorded_tape_digest(gpu)
}

/// The normalized digest of a gfx11 PM4 indirect buffer: the effective compute register file at every
/// `DISPATCH_DIRECT` (independent of which `SET_SH_REG` writes the encoder elided), with the values of the
/// address registers (code address, user-data kernarg pointers, scratch base) erased, and every other packet
/// kept as (opcode, length). Address values are erased, not alpha-renamed: which allocations alias depends
/// on the process's allocator, so renaming does not compare across processes. Address identity is covered
/// in-process by the raw IB digest (`ib_raw`), which must not move across the owned chain.
fn ib_norm(dw: &[u32]) -> (String, usize, usize) {
    const SET_SH_REG: u32 = 0x76;
    const DISPATCH_DIRECT: u32 = 0x15;
    const SH_BASE: u32 = 0x2c00;
    // Code address (PGM_LO/HI), the scratch base (0x2e10..=0x2e12) and the user-data kernarg pointers.
    let is_addr = |r: u32| matches!(r, 0x2e0c | 0x2e0d | 0x2e10..=0x2e12 | 0x2e40..=0x2e4f);
    let mut regs: BTreeMap<u32, u32> = BTreeMap::new();
    let mut h = Sha256::new();
    let (mut dispatches, mut other) = (0usize, 0usize);
    let mut i = 0usize;
    while i < dw.len() {
        let hd = dw[i];
        if hd >> 30 != 3 {
            // type-2 filler / anything else: one dword.
            h.update([0x02]);
            h.update(hd.to_le_bytes());
            i += 1;
            continue;
        }
        let total = (((hd >> 16) & 0x3fff) + 2) as usize;
        let op = (hd >> 8) & 0xff;
        let body = &dw[(i + 1).min(dw.len())..(i + total).min(dw.len())];
        match op {
            SET_SH_REG if !body.is_empty() => {
                let first = SH_BASE + body[0];
                for (k, v) in body[1..].iter().enumerate() {
                    regs.insert(first + k as u32, *v);
                }
            }
            DISPATCH_DIRECT => {
                dispatches += 1;
                h.update([0xD1]);
                for (&r, &v) in &regs {
                    h.update(r.to_le_bytes());
                    if is_addr(r) {
                        h.update([0xAD]);
                    } else {
                        h.update(v.to_le_bytes());
                    }
                }
                for v in body {
                    h.update(v.to_le_bytes());
                }
            }
            _ => {
                other += 1;
                h.update([0x0E]);
                h.update(op.to_le_bytes());
                h.update((total as u32).to_le_bytes());
            }
        }
        i += total;
    }
    (format!("{:x}", h.finalize()), dispatches, other)
}

fn sha_words(w: &[u32]) -> String {
    let mut h = Sha256::new();
    for v in w {
        h.update(v.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

/// A snapshot of the active retained tape: normalized and raw.
fn snap(name: &str, gpu: &Gpu, b: &Inkling2Bundle) -> serde_json::Value {
    let (tn, nodes, symbols, addrs) = tape_norm(gpu);
    let ib = gpu
        .lab_retained_pm4_gfx11_dwords()
        .expect("the retained IB (a gfx11 single-queue tape)");
    let (ibn, dispatches, other) = ib_norm(&ib);
    // The raw IB words, kept beside the receipt so a normalization difference can be localized offline.
    {
        let dir = std::env::var("S4_OUT").expect("S4_OUT");
        let arm = std::env::var("S4_POLICY").unwrap_or_else(|_| "on".into());
        let bytes: Vec<u8> = ib.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(
            format!("{dir}/ib-{name}-{arm}-{:?}-{}.u32", codec(), cap()),
            bytes,
        )
        .expect("ib dump");
    }
    // Redline purity: the retained tape holds no M4b owned object (symbol or pinned digest).
    let owned_in_tape = gpu
        .replay
        .recorded_launches()
        .iter()
        .filter(|l| rdna_compute::owned_subst::is_m4b_owned_object(&l.kernel, None))
        .count();
    assert_eq!(
        owned_in_tape, 0,
        "an owned object entered R's recorded tape"
    );
    let st = serve_stats(b).expect("serve stats");
    json!({"snap": name, "tape_norm": tn, "nodes": nodes, "symbols": symbols, "address_words": addrs,
           "tape_raw": raw_tape_digest(gpu), "ib_norm": ibn, "ib_dispatches": dispatches,
           "ib_other_packets": other, "ib_dwords": ib.len(), "ib_raw": sha_words(&ib),
           "pm4_command_dwords": st.pm4.command_dwords, "pm4_nodes": st.pm4.nodes,
           "pm4_unique_symbols": st.pm4.unique_symbols,
           "pm4_route": format!("{:?}", st.last_route)})
}

#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 card"]
fn m4b_s4_purity() {
    let policy_on = std::env::var("S4_POLICY").as_deref() != Ok("off");
    // Both arms run with the allocation registry on, so both arms share one allocation layout and the
    // (owner, offset) normalization compares the owned route alone. (Registry on vs off is a layout difference,
    // reported separately by the load / RSS deltas of the bench.)
    let (mut gpu, mut b, toks) = setup(true, policy_on);
    assert!(
        !gpu.arch_caps.is_gfx1151(),
        "m4b_s4_purity is gfx1100 only: the retained PM4 tape does not exist on Halo"
    );
    let mut out = out_file(&format!(
        "s4-purity-{}-{:?}-{}",
        if policy_on { "on" } else { "off" },
        codec(),
        cap()
    ));
    let mut line = |v: serde_json::Value| writeln!(out, "{v}").expect("write");
    warm(&mut b, &mut gpu, &toks);
    let sch = schedule(&b);
    let (a, bq) = (sch[0], sch[1]);
    let visit = |b: &mut Inkling2Bundle, gpu: &mut Gpu, v: Visit| {
        reset(b, gpu);
        advance(b, gpu, &toks, v.0);
        for i in 0..v.1 {
            let mut l = Vec::new();
            forward_plain_ar_gpu(b, gpu, toks[v.0 + i], v.0 + i, &mut l)
                .unwrap_or_else(|e| panic!("token {}: {e}", v.0 + i));
        }
    };
    line(
        json!({"arm": if policy_on { "on" } else { "off" }, "codec": format!("{:?}", codec()),
        "cap": cap(), "registry": hip_bridge::registry::enabled()}),
    );
    if !policy_on {
        visit(&mut b, &mut gpu, a);
        line(snap("A_R", &gpu, &b));
        visit(&mut b, &mut gpu, bq);
        line(snap("B_R", &gpu, &b));
        eprintln!("m4b_s4_purity off: recorded");
        return;
    }
    // On: A through R (the reference tape), A through the owned route (the dormant tape must not move),
    // then B refused (a lab-forced prepare error) so R records B.
    set_lab_route_to_r(&mut b, true).unwrap();
    visit(&mut b, &mut gpu, a);
    let before = snap("A_R", &gpu, &b);
    line(before.clone());
    set_lab_route_to_r(&mut b, false).unwrap();
    let c0 = owned_stats(&b).unwrap().counters;
    visit(&mut b, &mut gpu, a);
    let c1 = owned_stats(&b).unwrap().counters;
    assert_eq!(
        (
            c1.owned_steps - c0.owned_steps,
            c1.fallback_tokens - c0.fallback_tokens
        ),
        (3, 0),
        "bucket A ran owned"
    );
    let after_owned = snap("A_after_owned", &gpu, &b);
    line(after_owned.clone());
    lab::set_prepare_error(true);
    visit(&mut b, &mut gpu, bq);
    lab::clear();
    let c2 = owned_stats(&b).unwrap();
    assert!(c2.first_decline.is_some(), "B was refused");
    assert_eq!(
        c2.counters.owned_steps, c1.owned_steps,
        "B ran no owned step"
    );
    let after_decline = snap("B_after_decline", &gpu, &b);
    line(after_decline);
    // In this process the retained tape and its IB are the very same bytes before and after the owned chain.
    for k in [
        "tape_raw",
        "ib_raw",
        "tape_norm",
        "ib_norm",
        "ib_dwords",
        "pm4_command_dwords",
    ] {
        assert_eq!(before[k], after_owned[k], "the owned chain moved R's {k}");
    }
    eprintln!("m4b_s4_purity on: recorded");
}

/// G4 parity capture (exact gfx1100 or gfx1201): the REAL retained Redline PM4 tape of the decode body and the
/// REAL served owned program IB of the same bucket in one process, raw words beside the owned parity digest. Writes
/// `$S4_OUT/xtx-redline-<codec>-<cap>.u32`, `xtx-owned-<codec>-<cap>.u32` (kernarg addresses normalized to
/// owners) and `xtx-parity-<codec>-<cap>.json`. Feed both to `scripts/railgun/g4-ib-census.py`.
#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus and a gfx1100 or gfx1201 card"]
fn xtx_g4_parity_capture() {
    let (mut gpu, mut b, toks) = setup(true, true);
    assert!(
        !gpu.arch_caps.is_gfx1151(),
        "xtx_g4_parity_capture is gfx1100 / gfx1201 only"
    );
    let gfx12 = gpu.arch_caps.is_gfx1201();
    warm(&mut b, &mut gpu, &toks);
    let sch = schedule(&b);
    let a = sch[0];
    let visit = |b: &mut Inkling2Bundle, gpu: &mut Gpu| {
        reset(b, gpu);
        advance(b, gpu, &toks, a.0);
        for i in 0..a.1 {
            let mut l = Vec::new();
            forward_plain_ar_gpu(b, gpu, toks[a.0 + i], a.0 + i, &mut l)
                .unwrap_or_else(|e| panic!("token {}: {e}", a.0 + i));
        }
    };
    let dir = std::env::var("S4_OUT").expect("S4_OUT");
    std::fs::create_dir_all(&dir).expect("out dir");
    let tag = format!("{:?}-{}", codec(), cap());
    let write_words = |name: &str, w: &[u32]| {
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/{name}-{tag}.u32"), bytes).expect("dump");
    };
    set_lab_route_to_r(&mut b, true).unwrap();
    visit(&mut b, &mut gpu);
    let redline = if gfx12 {
        gpu.lab_retained_pm4_gfx12_dwords()
            .expect("the retained Redline IB (a gfx12 single-queue tape)")
    } else {
        gpu.lab_retained_pm4_gfx11_dwords()
            .expect("the retained Redline IB (a gfx11 single-queue tape)")
    };
    write_words("xtx-redline", &redline);
    set_lab_route_to_r(&mut b, false).unwrap();
    let c0 = owned_stats(&b).unwrap().counters;
    visit(&mut b, &mut gpu);
    let c1 = owned_stats(&b).unwrap().counters;
    assert_eq!(
        (
            c1.owned_steps - c0.owned_steps,
            c1.fallback_tokens - c0.fallback_tokens
        ),
        (3, 0),
        "bucket A ran owned"
    );
    let owned = hipfire_arch_inkling2::decode_serve::owned_served_ib(&b)
        .expect("a held exact-gfx1100 / gfx1201 owned program");
    write_words("xtx-owned", &owned.dwords);
    let census = hipfire_arch_inkling2::decode_serve::owned_served_plan(&b).expect("served plan");
    std::fs::write(
        format!("{dir}/xtx-parity-{tag}.json"),
        serde_json::to_vec_pretty(&json!({
            "codec": format!("{:?}", codec()), "cap": cap(), "bucket_visit": [a.0, a.1],
            "parity_digest": owned.parity_digest.clone().map_err(|e| e.to_string()).ok(),
            "parity_digest_error": owned.parity_digest.clone().err(),
            "arch": if gfx12 { "gfx1201" } else { "gfx1100" },
            "non_origin_parity_digest": owned.non_origin_parity_digest.clone().ok().map(|(d, _)| d),
            "non_origin_system_sites": owned.non_origin_parity_digest.clone().ok().map(|(_, s)| s),
            "non_origin_parity_digest_error": owned.non_origin_parity_digest.clone().err(),
            "nodes": owned.symbols.len(), "symbols": owned.symbols,
            "redline_dwords": redline.len(), "owned_dwords": owned.dwords.len(),
            "redline_sha256": sha_words(&redline), "owned_sha256": sha_words(&owned.dwords),
            "served_internal": census.internal, "served_empty": census.empty_positions,
            "served_inter_node": census.inter_node, "served_system": census.system_positions,
            "served_other": census.other, "g4_witness": census.g4_witness,
        }))
        .expect("json"),
    )
    .expect("parity json");
    eprintln!("xtx_g4_parity_capture: recorded {tag}");
}

// --------------------------------------------------- load / unload cycles

/// This process's VRAM on the device at PCI address `bdf`, in KiB: `drm-memory-vram` summed over its distinct DRM
/// clients (`/proc/self/fdinfo`), ledgered or not. The runtime's capacity planner reads it the same way.
fn own_vram_kib(bdf: &str) -> Option<u64> {
    let mut clients: BTreeMap<String, u64> = BTreeMap::new();
    for entry in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let (mut pdev, mut id, mut vram) = (None, None, None);
        for line in text.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            match key {
                "drm-pdev" => pdev = Some(value.to_string()),
                "drm-client-id" => id = Some(value.to_string()),
                "drm-memory-vram" => {
                    vram = value
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                }
                _ => {}
            }
        }
        if let (Some(p), Some(i), Some(v)) = (pdev, id, vram) {
            if p.eq_ignore_ascii_case(bdf) {
                clients.insert(i, v);
            }
        }
    }
    (!clients.is_empty()).then(|| clients.values().sum())
}

/// What a load leaves behind. `S4_CYCLES` (default 6) full cycles of load -> a short decode (one warm token, then
/// three tokens of bucket A) -> drop (`Inkling2Bundle::free_gpu`, then the pool drain, as the daemon unloads) in ONE
/// process, owned arm or kill arm by the process opt-in alone (the owned arm asserts three owned steps, no fallback
/// and one prepare per load; the kill arm asserts it has no owned route).
///
/// Lines (stderr): `cycles: baseline free_mib X ...` before the first load, `cycles-phase: <i> loaded|decoded
/// free_mib ...` inside a cycle, `cycles: <i> free_mib X ledger_kib L own_vram_kib V` after each drop and
/// `cycles: summary ...`. `free_mib` is hipMemGetInfo; `ledger_kib` is the runtime's own allocation ledger (a
/// leaked allocation stays in it); `own_vram_kib` is the process's whole VRAM from the kernel's accounting (the
/// ledger plus code objects, queues and their save areas). Reading: a one-time cost is a step between the baseline
/// and cycle 1 (or cycle 2) and flat after; a per-load leak is a slope; a leaked allocation moves `ledger_kib`.
#[test]
#[ignore = "needs the typed-XTS artifact, a receipt corpus (owned arm) and a gfx1100 card"]
fn load_unload_cycles() {
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH unset"
    );
    let cycles: usize = std::env::var("S4_CYCLES")
        .map(|s| s.parse().expect("S4_CYCLES"))
        .unwrap_or(6);
    assert!(
        cycles >= 2,
        "S4_CYCLES below 2 cannot tell a one-time cost from a per-load one"
    );
    // The loader's prelude, as the daemon runs it: on exact gfx1100 with the kill switch off and a corpus present
    // the allocation registry records from the first allocation. The owned arm is the card's default policy.
    let mut gpu = gpu(false);
    hipfire_arch_inkling2::decode_serve::owned_registry_prelude(&gpu).expect("owned prelude");
    let owned = hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps)
        == OwnedDecodePolicy::TryQualifiedGfx1100;
    if owned {
        assert!(
            hip_bridge::registry::enabled(),
            "the owned arm runs with the allocation registry enabled"
        );
        assert!(
            !matches!(
                hipfire_arch_inkling2::owned_program::corpus_source(&gpu, None, None),
                hipfire_arch_inkling2::owned_program::CorpusSource::Absent(_)
            ),
            "the owned arm needs a receipt corpus that resolves or can be built on first load"
        );
    }
    assert!(
        hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in(&gpu),
        "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4"
    );
    let max_seq = cap();
    let toks = tokens(max_seq + 16);
    let arm = if owned { "owned" } else { "kill" };
    let bdf = gpu.hip.device_pci_bus_id(gpu.device_id).ok();
    let free_mib = |gpu: &Gpu| gpu.device_mem_info().map_or(0, |(f, _)| f >> 20);
    let stat = |gpu: &Gpu| -> String {
        let vram = bdf
            .as_deref()
            .and_then(own_vram_kib)
            .map_or_else(|| "na".to_string(), |k| k.to_string());
        format!(
            "free_mib {} ledger_kib {} own_vram_kib {vram}",
            free_mib(gpu),
            gpu.hip.own_device_bytes() >> 10
        )
    };
    let baseline = free_mib(&gpu);
    eprintln!(
        "cycles: baseline {} (arm {arm}, {:?} KV, max_seq {max_seq}, registry {})",
        stat(&gpu),
        codec(),
        hip_bridge::registry::enabled()
    );
    let mut after_drop: Vec<usize> = Vec::with_capacity(cycles);
    for i in 1..=cycles {
        let mut b = load_kv(&mut gpu, max_seq, codec());
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        eprintln!("cycles-phase: {i} loaded {}", stat(&gpu));
        warm(&mut b, &mut gpu, &toks);
        let sch = schedule(&b);
        let rows = run_schedule(&mut b, &mut gpu, &toks, &sch[..1]);
        assert_eq!(rows.len(), 3, "the short decode is three tokens");
        match owned_stats(&b) {
            Some(s) => {
                assert!(owned, "the kill arm has no owned route");
                let c = s.counters;
                assert_eq!(
                    (c.owned_steps, c.fallback_tokens, c.prepares),
                    (3, 0, 1),
                    "cycle {i}: the owned arm must run the three tokens on the owned route with one prepare ({s:?})"
                );
                assert!(
                    s.first_failure.is_none() && !s.quarantined,
                    "cycle {i}: owned failure ({s:?})"
                );
            }
            None => assert!(!owned, "cycle {i}: the owned arm has owned counters"),
        }
        eprintln!(
            "cycles-phase: {i} decoded {} route {:?}",
            stat(&gpu),
            serve_stats(&b).and_then(|s| s.last_route)
        );
        // Unload as the product does: free the bundle (its decode state and owned program first), then return the
        // pool and the weight slabs to HIP.
        Box::new(b).free_gpu(&mut gpu);
        gpu.drain_pool();
        assert!(
            gpu.railgun_device_quarantine().is_none(),
            "cycle {i}: the device is quarantined after the drop"
        );
        eprintln!("cycles: {i} {}", stat(&gpu));
        after_drop.push(free_mib(&gpu));
    }
    let (first, last) = (after_drop[0], after_drop[cycles - 1]);
    eprintln!(
        "cycles: summary arm {arm} cycles {cycles} baseline_free_mib {baseline} first_free_mib {first} last_free_mib {last} first_to_last_mib {} baseline_to_first_mib {}",
        last as i64 - first as i64,
        first as i64 - baseline as i64
    );
}

// ------------------------------------------------------------ Halo tables

/// The Halo counter tables of `m4b_s4_negative`, reproduced on the CPU with the real `OwnedController` over a
/// mock host. The host's `warmed()` models `OwnedRoute::warmed_for` exactly: a bucket decides once its frozen
/// warm token ran, or a decline of that scope exists; a bypassed token is the warm token (`warm_steps`).
#[cfg(test)]
mod halo_tables {
    use hipfire_arch_inkling2::gpu::DecodeHealth;
    use hipfire_arch_inkling2::owned_route::{
        BucketKey, HostPrepared, OwnedController, OwnedHost, OwnedStep,
    };
    use hipfire_arch_inkling2::railgun_decode::{
        DeclineReason, DeclineScope, Declined, OwnedCounters, RunOutcome,
    };
    use std::collections::BTreeSet;

    /// Fake bucket table (sequence lengths): [0..127], [128..1023], [1024..].
    const BUCKETS: [(u32, u32); 3] = [(0, 127), (128, 1023), (1024, 2053)];

    fn bucket_of(pos: usize) -> usize {
        let len = pos as u32 + 1;
        BUCKETS
            .iter()
            .position(|&(lo, hi)| (lo..=hi).contains(&len))
            .expect("bucket")
    }

    fn bucket_key(i: usize) -> BucketKey {
        BucketKey {
            load_generation: 1,
            kv_f16: true,
            max_seq: 2053,
            lo: BUCKETS[i].0,
            hi: BUCKETS[i].1,
        }
    }

    #[derive(Clone, Copy)]
    enum Mode {
        /// A load-sticky decline at prepare (arch, nonlocal, registry, provenance kinds).
        LoadAtPrepare,
        /// `admitted()` declines the codec (load-sticky) before any prepare.
        CodecUnadmitted,
        /// `admitted()` declines every bucket but A (bucket-sticky) before any prepare.
        BucketUnadmitted,
        /// A bucket-sticky prepare error.
        PrepareError,
    }

    struct Prog;

    struct Host {
        mode: Mode,
        warmed: bool,
    }

    impl OwnedHost for Host {
        type Program = Prog;
        type Key = usize;

        fn warmed(&self) -> bool {
            self.warmed
        }
        fn free_count(&self) -> u64 {
            0
        }
        fn plan(&mut self, _token: u32, pos: usize) -> Result<(usize, BucketKey), String> {
            let i = bucket_of(pos);
            Ok((i, bucket_key(i)))
        }
        fn admitted(&self, key: &usize) -> Result<(), Declined> {
            match self.mode {
                Mode::CodecUnadmitted => Err(Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::UnadmittedCodec,
                }),
                Mode::BucketUnadmitted if *key != 1 => Err(Declined {
                    scope: DeclineScope::BucketSticky,
                    reason: DeclineReason::UnadmittedBucket,
                }),
                _ => Ok(()),
            }
        }
        fn prepare(&mut self, _key: &usize) -> HostPrepared<Prog> {
            match self.mode {
                Mode::LoadAtPrepare => HostPrepared::Declined(Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::NotQualifiedDevice,
                }),
                Mode::PrepareError => HostPrepared::Declined(Declined {
                    scope: DeclineScope::BucketSticky,
                    reason: DeclineReason::Other("lab-forced owned prepare error".into()),
                }),
                _ => HostPrepared::Ready(Prog),
            }
        }
        fn current(&self, _program: &Prog) -> bool {
            true
        }
        fn revalidate(&mut self, _program: &mut Prog) -> Result<(), Declined> {
            Ok(())
        }
        fn run(
            &mut self,
            _p: &mut Prog,
            _token: u32,
            pos: u32,
            logits: &mut Vec<f32>,
        ) -> RunOutcome {
            logits.clear();
            logits.push(pos as f32);
            RunOutcome::Committed
        }
        fn latch(&mut self, health: DecodeHealth, reason: &str) {
            panic!("no failure expected: {health:?} {reason}");
        }
    }

    /// The schedule of `m4b_s4_negative` over the fake bucket table: A x3, B x2, reset (nothing for the
    /// controller: the warm set and the sticky masks survive it), A x2.
    fn run(mode: Mode) -> (OwnedCounters, u64) {
        let mut ctl = OwnedController::<Prog, usize>::default();
        let mut warm = BTreeSet::new();
        let mut warm_steps = 0u64;
        for &(first, n) in &[(127usize, 3usize), (1023, 2), (127, 2)] {
            for i in 0..n {
                let pos = first + i;
                let bk = bucket_key(bucket_of(pos));
                let warmed = warm.contains(&bk)
                    || ctl.load_sticky().is_some()
                    || ctl.bucket_sticky(&bk).is_some();
                let mut host = Host { mode, warmed };
                let mut logits = Vec::new();
                match ctl.step(&mut host, 1, pos, &mut logits) {
                    OwnedStep::Committed => assert!(warmed),
                    OwnedStep::ToR if !warmed => {
                        warm.insert(bk);
                        warm_steps += 1;
                    }
                    OwnedStep::ToR => {}
                    OwnedStep::Failed { message, .. } => panic!("{message}"),
                }
            }
        }
        (ctl.counters(), warm_steps)
    }

    /// (owned, prepares, sticky, fallback, warm_steps); and the owned counters agree (no refused token staged).
    fn table(mode: Mode) -> (u64, u64, u64, u64, u64) {
        let (c, w) = run(mode);
        assert_eq!(
            (c.g4_admitted_steps, c.submits, c.retired, c.commits),
            (c.owned_steps, c.owned_steps, c.owned_steps, c.owned_steps)
        );
        (
            c.owned_steps,
            c.prepares,
            c.sticky_hits,
            c.fallback_tokens,
            w,
        )
    }

    #[test]
    fn load_sticky_kinds() {
        // A warm bypass, the second token decides (one prepare, one fallback), five sticky hits.
        assert_eq!(table(Mode::LoadAtPrepare), (0, 1, 5, 6, 1));
    }

    #[test]
    fn unadmitted_codec() {
        // Declined in `admitted()` before any prepare, but only after the warm bypass.
        assert_eq!(table(Mode::CodecUnadmitted), (0, 0, 5, 6, 1));
    }

    #[test]
    fn unadmitted_bucket() {
        assert_eq!(table(Mode::BucketUnadmitted), (4, 1, 0, 1, 2));
    }

    #[test]
    fn prepare_error() {
        assert_eq!(table(Mode::PrepareError), (0, 2, 3, 5, 2));
    }
}
