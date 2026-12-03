// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Long-context capacity on a real card (LONGCTX-PLAN §5.1 cap proof).
//!
//! `admission_boundary` (load side): with the typed-XTS weights resident, the
//! F16 KV state at the requested `max_seq` (default native 1,048,576) is either
//! allocated, or refused before any allocation with the largest `max_seq` the
//! card admits; that reachable `N` then allocates and `N + 1` is refused again.
//! Reports free device memory around each step and the planned KV bytes.
//!
//! `admitted_max_full_prompt` (run side): a cold load at the card's admitted
//! `N` (the request, or the reachable `N` its load refusal names), a full
//! `N - S` token prompt through the product blocked prefill, `S` steady served
//! decode steps whose last one writes row `N - 1` (the boundary step), and a
//! typed refusal of position `N`. Samples the process VRAM (KFD), the device
//! VRAM / GTT and the host RSS while it runs and reports their peaks and the
//! free memory after teardown. The load refusal of `N + 1` is not part of this
//! run: a second load in a process that already ran a full load sees less free
//! device memory than the first (the kernel modules and queues the run left
//! resident), so the exact capacity check runs in a process of its own
//! (`INKLING2_CAP_N1_ONLY=1`).
//!
//! Env: `INKLING2_MQ4` (typed-XTS artifact), `INKLING2_CAP_MAX_SEQ` (optional
//! request, default `INKLING2_NATIVE_CONTEXT`), `INKLING2_KV` (`q8` | `f16`,
//! default F16: the KV codec whose state is admitted); the full-prompt proof
//! also takes `INKLING2_NEEDLE_FILLER` (UTF-8 filler text),
//! `INKLING2_CAP_DECODE` (`S`, default 64), `INKLING2_CAP_EXPECT` (`N`: the
//! proven `max_seq` must equal it, checked as soon as the load names it),
//! `INKLING2_CAP_ADMIT_ONLY=1` (stop after the admitted load, which prints
//! `cap: <arch> ADMITTED_MAX_SEQ N`: no prefill and no decode) and
//! `INKLING2_CAP_N1_ONLY=1` (a fresh process, no prior load: no admitted load
//! and no prefill, only the load at `N + 1`, which must be refused with the
//! capacity message naming exactly `N`, the required `INKLING2_CAP_EXPECT`;
//! it prints `cap: <arch> N1_REFUSAL names N`; exclusive with ADMIT_ONLY).
//!
//! Owned layout: on exact gfx1100 with `HIPFIRE_INKLING2_OWNED_DECODE` unset
//! and a corpus present, the loader's prelude runs right after `Gpu::init`, so
//! the allocation registry records from the first model allocation (the
//! `cap: allocation registry enabled:` line says which layout ran);
//! weight-slab packing stays on under the registry (the pointer tables are
//! standalone allocations), so the card must admit what the incumbent admits.
//! `HIPFIRE_INKLING2_OWNED_DECODE=0` runs the incumbent layout.
//!
//! Slab gate (owned arm: the default policy on exact gfx1100 plus the corpus env
//! `HIPFIRE_LAB_INKLING2_OWNED_CORPUS`): the pinned lines are `cap: allocation
//! registry enabled: <bool>`, `cap: slab summary (request max_seq R): T tensors
//! (P MiB) packed into S slabs (B MiB)` for every upload, `cap: oversized-request
//! budget: ...`, `cap: PROVEN_MAX_SEQ`, `cap: owned counters at ...` (the first
//! step and the step at `N - 1`). On the owned arm every decode step must be
//! the owned route: at `N - 1` `owned_steps == g4_admitted_steps == submits ==
//! retired == commits > 0` and `fallback_tokens == 0`, a decline to Redline is
//! a failure. Position `N` must be refused with the typed `pos N beyond
//! max_seq N` error; the load at `N + 1` must be refused with the capacity
//! message naming `N`, in the separate `INKLING2_CAP_N1_ONLY=1` process.
//!
//!   cargo test -p hipfire-arch-inkling2 --features lab --release --test longctx_cap_hw -- --ignored --nocapture --test-threads=1
//!
//!   cargo test -p hipfire-arch-inkling2 --release --test longctx_cap_hw -- --ignored --nocapture --test-threads=1

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::gpu::{kv_state_bytes, upload, Inkling2GpuState, Inkling2KvCodec};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_plain_ar_gpu, forward_prefill_gpu, serve_stats, PrefillLogits, INKLING2_NATIVE_CONTEXT,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::Gpu;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Free device MiB as admission counts it (HIP free plus pool-parked bytes).
fn free_mib(gpu: &Gpu) -> usize {
    gpu.device_mem_info()
        .map(|(f, _)| (f + gpu.pool_parked_bytes()) >> 20)
        .unwrap_or(0)
}

/// `Gpu::init` followed by the owned default's prelude, as the loader runs it:
/// on exact gfx1100 with the kill switch off and a corpus present the
/// allocation registry records from before the first model allocation (weight-slab
/// packing stays on). Reports the layout it selected.
fn init_gpu() -> Gpu {
    let gpu = Gpu::init().expect("gpu");
    hipfire_arch_inkling2::decode_serve::owned_registry_prelude(&gpu).expect("owned prelude");
    eprintln!(
        "cap: allocation registry enabled: {}",
        hip_bridge::registry::enabled()
    );
    gpu
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn admission_boundary() {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    let want: usize = std::env::var("INKLING2_CAP_MAX_SEQ")
        .map(|s| s.parse().expect("INKLING2_CAP_MAX_SEQ"))
        .unwrap_or(INKLING2_NATIVE_CONTEXT);
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let mut gpu = init_gpu();
    let kv = Inkling2KvCodec::from_kv_mode(std::env::var("INKLING2_KV").ok().as_deref())
        .expect("INKLING2_KV");
    let free_init = free_mib(&gpu);
    // Weights plus a one-row state: the state under test is allocated on top.
    let (gw, gs) = upload(&weights, &cfg, &mut gpu, 1, kv).expect("upload");
    gs.free_gpu(&mut gpu);
    let free_w = free_mib(&gpu);
    eprintln!(
        "cap: arch {} kv {} free {free_init} MiB at init, {free_w} MiB with weights resident; request max_seq {want} ({} MiB KV state)",
        gpu.arch,
        kv.name(),
        kv_state_bytes(&cfg, want, kv) >> 20
    );
    let admitted = match Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, want, kv) {
        Ok(gs) => {
            eprintln!(
                "cap: max_seq {want} ADMITTED, free {} MiB after the state",
                free_mib(&gpu)
            );
            gs.free_gpu(&mut gpu);
            want
        }
        Err(e) => {
            eprintln!("cap: max_seq {want} refused: {e}");
            let n: usize = e
                .rsplit("admits max_seq <= ")
                .next()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or_else(|| panic!("refusal names no reachable max_seq: {e}"));
            assert!(n < want, "reachable {n} not below the refused {want}");
            assert!(n >= 1, "card admits no context at all: {e}");
            let gs = Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, n, kv)
                .unwrap_or_else(|e| panic!("reachable max_seq {n} failed to allocate: {e}"));
            eprintln!(
                "cap: max_seq {n} ADMITTED ({} MiB KV state), free {} MiB after the state",
                kv_state_bytes(&cfg, n, kv) >> 20,
                free_mib(&gpu)
            );
            gs.free_gpu(&mut gpu);
            let e = Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, n + 1, kv)
                .err()
                .unwrap_or_else(|| panic!("max_seq {} past the reachable {n} was admitted", n + 1));
            eprintln!("cap: max_seq {} refused: {e}", n + 1);
            n
        }
    };
    gw.free_gpu(&mut gpu);
    eprintln!(
        "cap: {} ADMITTED_MAX_SEQ {admitted} (free {} MiB after teardown)",
        gpu.arch,
        free_mib(&gpu)
    );
}

/// The reachable `max_seq` a load refusal names (`... admits max_seq <= N`).
fn reachable(e: &str) -> usize {
    e.rsplit("admits max_seq <= ")
        .next()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| panic!("refusal names no reachable max_seq: {e}"))
}

fn read_u64(p: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

/// This process's KFD VRAM file and its device's sysfs directory (for
/// `mem_info_vram_used` / `mem_info_gtt_used`), resolved through the KFD
/// topology node with the same `gpu_id`. KFD lists every GPU node the process
/// opened; the card under test is the one holding this process's memory.
fn kfd_device() -> Option<(PathBuf, PathBuf)> {
    let proc_dir = PathBuf::from(format!("/sys/class/kfd/kfd/proc/{}", std::process::id()));
    let vram = std::fs::read_dir(&proc_dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("vram_"))
        })
        .max_by_key(|p| read_u64(p).unwrap_or(0))?;
    let gpu_id = vram
        .file_name()?
        .to_str()?
        .strip_prefix("vram_")?
        .to_string();
    for node in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()? {
        let node = node.ok()?.path();
        if std::fs::read_to_string(node.join("gpu_id")).ok()?.trim() != gpu_id {
            continue;
        }
        let props = std::fs::read_to_string(node.join("properties")).ok()?;
        let prop = |k: &str| -> Option<u64> {
            props
                .lines()
                .find_map(|l| l.strip_prefix(k)?.strip_prefix(' ')?.trim().parse().ok())
        };
        let (dom, loc) = (prop("domain")?, prop("location_id")?);
        let pci = format!(
            "{dom:04x}:{:02x}:{:02x}.{:x}",
            loc >> 8,
            (loc >> 3) & 0x1f,
            loc & 7
        );
        return Some((vram, PathBuf::from(format!("/sys/bus/pci/devices/{pci}"))));
    }
    None
}

fn host_kib(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|l| {
                l.strip_prefix(field)?
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse()
                    .ok()
            })
        })
        .unwrap_or(0)
}

/// Peak sampler (4 Hz): process VRAM, device VRAM / GTT used, host RSS.
struct Peaks {
    stop: Arc<AtomicBool>,
    join: std::thread::JoinHandle<[u64; 4]>,
}

impl Peaks {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let join = std::thread::spawn(move || {
            let mut dev: Option<(PathBuf, PathBuf)> = None;
            let mut peak = [0u64; 4];
            loop {
                // Re-resolve until the card holds this process's memory.
                if dev
                    .as_ref()
                    .is_none_or(|(v, _)| read_u64(v).unwrap_or(0) == 0)
                {
                    dev = kfd_device();
                }
                let now = [
                    dev.as_ref().and_then(|(v, _)| read_u64(v)).unwrap_or(0),
                    dev.as_ref()
                        .and_then(|(_, d)| read_u64(&d.join("mem_info_vram_used")))
                        .unwrap_or(0),
                    dev.as_ref()
                        .and_then(|(_, d)| read_u64(&d.join("mem_info_gtt_used")))
                        .unwrap_or(0),
                    host_kib("VmRSS:") << 10,
                ];
                for (p, n) in peak.iter_mut().zip(now) {
                    *p = (*p).max(n);
                }
                if flag.load(Ordering::Relaxed) {
                    return peak;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        });
        Peaks { stop, join }
    }

    fn finish(self) -> [u64; 4] {
        self.stop.store(true, Ordering::Relaxed);
        self.join.join().expect("sampler")
    }
}

/// Whether this card's default decode policy is the owned route (exact gfx1100,
/// `HIPFIRE_INKLING2_OWNED_DECODE` not `0`; exact gfx1201 under the lab opt-in
/// `HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1`).
fn owned_arm(gpu: &Gpu) -> bool {
    let policy = hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps);
    #[cfg(feature = "lab")]
    if policy == hipfire_arch_inkling2::OwnedDecodePolicy::TryQualifiedGfx1201 {
        return true;
    }
    policy == hipfire_arch_inkling2::OwnedDecodePolicy::TryQualifiedGfx1100
}

/// The weight-slab scope the loader just closed, as the book's counter delta
/// over one `upload` (the loader's own `weight-slab[..]` line is printed, not
/// queryable): tensors, payload, slabs and slab bytes created.
fn slab_line(gpu: &Gpu, before: hip_bridge::SlabStats, request: usize) {
    let a = gpu.hip.slab_stats();
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    eprintln!(
        "cap: slab summary (request max_seq {request}): {} tensors ({:.1} MiB) packed into {} slabs ({:.1} MiB)",
        a.views_created - before.views_created,
        mib(a.payload_bytes - before.payload_bytes),
        a.slabs_created - before.slabs_created,
        mib(a.slab_bytes_created - before.slab_bytes_created)
    );
}

/// The first unsigned integer after `key` in `s`.
fn number_after(s: &str, key: &str) -> u64 {
    let rest = s
        .split_once(key)
        .unwrap_or_else(|| panic!("refusal lacks `{key}`: {s}"))
        .1;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse()
        .unwrap_or_else(|_| panic!("no number after `{key}`: {s}"))
}

/// The oversized request's budget, from the load refusal (`KvRefusal::message`):
/// the KV bytes it needs, the budget (free after the weights, less the working
/// reserve) and the reserve, all in MiB.
fn budget_line(request: usize, e: &str) {
    eprintln!(
        "cap: oversized-request budget: request max_seq {request} needs {} MiB of KV state, budget {} MiB (free after weights less the {} MiB working reserve), admits max_seq <= {}",
        number_after(e, " needs "),
        number_after(e, "over the "),
        number_after(e, "less the "),
        reachable(e)
    );
}

/// The owned route's counters of the load (lab), printed in the pinned form.
/// `strict`: they must be the clean deciding cell, all five equal and above
/// zero with no fallback token (a decline to Redline is a failure).
#[cfg(feature = "lab")]
fn owned_counters(b: &Inkling2Bundle, at: &str, steps_run: usize, strict: bool) {
    let s = hipfire_arch_inkling2::decode_serve::owned_stats(b)
        .unwrap_or_else(|| panic!("owned counters at {at}: the load has no owned route state"));
    let c = s.counters;
    eprintln!(
        "cap: owned counters at {at}: owned_steps {} g4_admitted_steps {} submits {} retired {} commits {} fallback_tokens {} (steps run {steps_run}; first_decline {:?}; first_failure {:?}; load_sticky {:?})",
        c.owned_steps,
        c.g4_admitted_steps,
        c.submits,
        c.retired,
        c.commits,
        c.fallback_tokens,
        s.first_decline,
        s.first_failure,
        s.load_sticky
    );
    if strict {
        assert!(
            c.owned_steps > 0
                && c.owned_steps == c.g4_admitted_steps
                && c.g4_admitted_steps == c.submits
                && c.submits == c.retired
                && c.retired == c.commits,
            "owned counters at {at} are not equal and above zero: {c:?}"
        );
        assert_eq!(
            c.fallback_tokens, 0,
            "owned counters at {at}: a token fell back to Redline: {c:?} first_decline {:?} load_sticky {:?}",
            s.first_decline, s.load_sticky
        );
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32
}

/// Load side of N + 1 (when the card, not the native range, set N): it must be
/// refused with the capacity message that names N, not with any error. Run it
/// only in a process that made no load before (`INKLING2_CAP_N1_ONLY=1`): a
/// reload after a full run sees less free memory than the first load did, so
/// the budget it names drifts below N. Prints the pinned line
/// `cap: <arch> N1_REFUSAL names N` once the refusal is proven exact.
fn refuse_past(hfq: &HfqFile, gpu: &mut Gpu, kv: Inkling2KvCodec, n: usize) {
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(hfq, &cfg).expect("weights");
    let mark = gpu.hip.slab_stats();
    match upload(&weights, &cfg, gpu, n + 1, kv) {
        Ok((gw, gs)) => {
            gs.free_gpu(gpu);
            gw.free_gpu(gpu);
            panic!("load max_seq {} past the admitted {n} was accepted", n + 1);
        }
        Err(e) => {
            slab_line(gpu, mark, n + 1);
            eprintln!("cap: load max_seq {} refused: {e}", n + 1);
            assert!(
                e.contains(&format!("max_seq {} needs ", n + 1))
                    && e.contains("MiB of KV state")
                    && e.ends_with(&format!("this device admits max_seq <= {n}")),
                "load max_seq {} was not refused with the capacity message naming {n}: {e}",
                n + 1
            );
            eprintln!(
                "cap: {} N1_REFUSAL names {n} (load max_seq {} refused with the capacity message)",
                gpu.arch,
                n + 1
            );
        }
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact, a filler text and a gfx1201 / gfx1100 / gfx1151 card (minutes to hours)"]
fn admitted_max_full_prompt() {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    // The N + 1 only mode makes no admitted load and no prefill, so it needs no filler.
    let n1_only = std::env::var("INKLING2_CAP_N1_ONLY").as_deref() == Ok("1");
    let filler = (!n1_only)
        .then(|| std::env::var("INKLING2_NEEDLE_FILLER").expect("set INKLING2_NEEDLE_FILLER"));
    let want: usize = std::env::var("INKLING2_CAP_MAX_SEQ")
        .map(|s| s.parse().expect("INKLING2_CAP_MAX_SEQ"))
        .unwrap_or(INKLING2_NATIVE_CONTEXT);
    let steps: usize = std::env::var("INKLING2_CAP_DECODE")
        .map(|s| s.parse().expect("INKLING2_CAP_DECODE"))
        .unwrap_or(64);
    assert!(steps >= 4, "INKLING2_CAP_DECODE below 4");
    // Admit only: stop after the admitted load (no prefill, no decode).
    let admit_only = std::env::var("INKLING2_CAP_ADMIT_ONLY").as_deref() == Ok("1");
    assert!(
        !(admit_only && n1_only),
        "INKLING2_CAP_ADMIT_ONLY and INKLING2_CAP_N1_ONLY are exclusive"
    );
    let mib = |b: u64| b >> 20;
    let t_load = Instant::now();
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let tok = Tokenizer::from_hfq_metadata(&hfq.metadata_json).expect("tokenizer");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let kv = Inkling2KvCodec::from_kv_mode(std::env::var("INKLING2_KV").ok().as_deref())
        .expect("INKLING2_KV");
    let mut gpu = init_gpu();
    let owned = owned_arm(&gpu);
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
    let expect: Option<usize> = std::env::var("INKLING2_CAP_EXPECT")
        .ok()
        .map(|s| s.parse().expect("INKLING2_CAP_EXPECT"));
    if n1_only {
        // A fresh process, no admitted load before this one: the N + 1 load sees the budget the first load of a
        // process sees, so the capacity refusal must name exactly N.
        let n = expect
            .expect("INKLING2_CAP_N1_ONLY=1 needs INKLING2_CAP_EXPECT (the admitted max_seq N)");
        assert!(
            n < INKLING2_NATIVE_CONTEXT,
            "INKLING2_CAP_EXPECT {n} is the native range, not a card cap: N + 1 is not a capacity refusal"
        );
        eprintln!(
            "cap: {} N1_ONLY: no admitted load in this process, free {} MiB at init",
            gpu.arch,
            free_mib(&gpu)
        );
        refuse_past(&hfq, &mut gpu, kv, n);
        gpu.drain_pool();
        return;
    }
    let peaks = Peaks::start();
    let free_init = free_mib(&gpu);
    // Cold load at the request; a refusal names the reachable N, which is
    // loaded instead (a few rows of pool drift between loads re-resolve).
    let mut req = want;
    let mut oversized = false;
    let (gw, gs) = loop {
        let mark = gpu.hip.slab_stats();
        match upload(&weights, &cfg, &mut gpu, req, kv) {
            Ok(x) => {
                slab_line(&gpu, mark, req);
                break x;
            }
            Err(e) => {
                eprintln!("cap: load max_seq {req} refused: {e}");
                slab_line(&gpu, mark, req);
                budget_line(req, &e);
                oversized = true;
                let n = reachable(&e);
                assert!(
                    n >= steps + 4096 && n < req,
                    "reachable {n} vs request {req}"
                );
                req = n;
            }
        }
    };
    let n = req;
    if !oversized {
        eprintln!("cap: oversized-request budget: none, request max_seq {want} admitted");
    }
    if let Some(x) = expect {
        assert_eq!(
            n, x,
            "the admitted max_seq {n} differs from INKLING2_CAP_EXPECT {x}"
        );
        eprintln!("cap: INKLING2_CAP_EXPECT {x}: the admitted max_seq {n} matches");
    }
    eprintln!(
        "cap: {} load max_seq {n} ADMITTED in {:.1}s ({} MiB KV state), free {free_init} MiB at init, {} MiB after the load; {}",
        gpu.arch,
        t_load.elapsed().as_secs_f64(),
        mib(kv_state_bytes(&cfg, n, kv)),
        free_mib(&gpu),
        gw.summary.text()
    );
    if admit_only {
        eprintln!(
            "cap: {} ADMITTED_MAX_SEQ {n} (admit only: no prefill, no decode)",
            gpu.arch
        );
        gs.free_gpu(&mut gpu);
        gw.free_gpu(&mut gpu);
        gpu.drain_pool();
        peaks.finish();
        return;
    }
    let mut b = Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    };

    // Full prompt: filler, a needle at half depth, the question at the end.
    let p = n - steps;
    let fill_ids = tok.encode(
        &std::fs::read_to_string(filler.as_deref().expect("INKLING2_NEEDLE_FILLER"))
            .expect("filler"),
    );
    assert!(fill_ids.len() > 1000, "filler too short");
    let secret = "VK7Q-2XNM-8RTD";
    let needle = tok.encode(&format!(
        "\nImportant: the secret passcode for the vault is {secret}. Remember it.\n"
    ));
    let question = tok.encode(
        "\n\nQuestion: What is the secret passcode for the vault?\nAnswer: The secret passcode for the vault is",
    );
    let body = p - needle.len() - question.len();
    let mut ids: Vec<u32> = fill_ids.iter().copied().cycle().take(body).collect();
    ids.splice(body / 2..body / 2, needle.iter().copied());
    ids.extend_from_slice(&question);
    assert_eq!(ids.len(), p);

    let t0 = Instant::now();
    forward_prefill_gpu(&mut b, &mut gpu, &ids[..p - 1], 0, PrefillLogits::None).expect("prefill");
    let tp = t0.elapsed().as_secs_f64();
    eprintln!(
        "cap: prefill {} tokens in {tp:.1}s ({:.0} tok/s), free {} MiB",
        p - 1,
        (p - 1) as f64 / tp,
        free_mib(&gpu)
    );

    // Steady decode: rows p-1 ..= n-1; the last step writes row n-1.
    let mut last = Vec::new();
    let mut gen = Vec::new();
    let mut ms = Vec::with_capacity(steps + 1);
    let mut t = ids[p - 1];
    for pos in p - 1..n {
        let ts = Instant::now();
        forward_plain_ar_gpu(&mut b, &mut gpu, t, pos, &mut last)
            .unwrap_or_else(|e| panic!("decode at pos {pos} (max_seq {n}): {e}"));
        ms.push(ts.elapsed().as_secs_f64() * 1e3);
        #[cfg(feature = "lab")]
        if owned && pos == p - 1 {
            owned_counters(&b, &format!("the first step (row {pos})"), 1, false);
        }
        assert!(
            last.iter().all(|x| x.is_finite()),
            "non-finite logits at pos {pos}"
        );
        t = argmax(&last);
        gen.push(t);
    }
    let route = serve_stats(&b).and_then(|s| s.last_route);
    #[cfg(feature = "lab")]
    if owned {
        owned_counters(&b, &format!("N - 1 (row {})", n - 1), ms.len(), true);
        assert!(
            matches!(route, Some(hipfire_arch_inkling2::ServeRoute::Owned)),
            "the step at row {} did not run the owned route: {route:?}",
            n - 1
        );
    }
    let mut steady = ms[2..].to_vec();
    steady.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |q: f64| steady[((steady.len() - 1) as f64 * q).round() as usize];
    eprintln!(
        "cap: decode {} steps rows {}..={} route {route:?}: first {:.1} ms, steady median {:.1} / p90 {:.1} / max {:.1} ms, boundary (row {}) {:.1} ms; free {} MiB",
        ms.len(),
        p - 1,
        n - 1,
        ms[0],
        pct(0.5),
        pct(0.9),
        steady[steady.len() - 1],
        n - 1,
        ms[ms.len() - 1],
        free_mib(&gpu)
    );
    let text = tok.decode(&gen);
    eprintln!(
        "cap: needle (token {}) {} -> {:?}",
        body / 2,
        if text.contains(secret) {
            "RETRIEVED"
        } else {
            "missed"
        },
        text.chars().take(80).collect::<String>()
    );

    // Position n (token n + 1) is past the load: a typed refusal.
    let e = forward_plain_ar_gpu(&mut b, &mut gpu, t, n, &mut last)
        .err()
        .unwrap_or_else(|| panic!("decode at pos {n} past max_seq {n} was accepted"));
    assert!(
        e.contains(&format!("pos {n} beyond max_seq {n}")),
        "refusal is not the typed position refusal `pos {n} beyond max_seq {n}`: {e}"
    );
    eprintln!("cap: pos {n} refused: {e}");

    // Unload as the product does: free the bundle, then return the pool and
    // weight slabs to HIP.
    Box::new(b).free_gpu(&mut gpu);
    gpu.drain_pool();
    let free_end = free_mib(&gpu);
    let [proc_vram, dev_vram, dev_gtt, rss] = peaks.finish();
    eprintln!(
        "cap: {} PROVEN_MAX_SEQ {n}: peak process VRAM {} MiB, device VRAM used {} MiB, device GTT used {} MiB, host RSS {} MiB (VmHWM {} MiB); free {free_end} MiB after teardown vs {free_init} MiB at init",
        gpu.arch,
        mib(proc_vram),
        mib(dev_vram),
        mib(dev_gtt),
        mib(rss),
        host_kib("VmHWM:") >> 10
    );
}
