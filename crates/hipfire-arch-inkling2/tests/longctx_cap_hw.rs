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
//! `N` (the request, or the reachable `N` its load refusal names; `N + 1` is
//! then refused at load), a full `N - S` token prompt through the product
//! blocked prefill, `S` steady served decode steps whose last one writes row
//! `N - 1` (the boundary step), and a typed refusal of position `N`. Samples
//! the process VRAM (KFD), the device VRAM / GTT and the host RSS while it
//! runs and reports their peaks and the free memory after teardown.
//!
//! Env: `INKLING2_MQ4` (typed-XTS artifact), `INKLING2_CAP_MAX_SEQ` (optional
//! request, default `INKLING2_NATIVE_CONTEXT`), `INKLING2_KV` (`q8` | `f16`,
//! default F16: the KV codec whose state is admitted); the full-prompt proof
//! also takes `INKLING2_NEEDLE_FILLER` (UTF-8 filler text) and
//! `INKLING2_CAP_DECODE` (`S`, default 64).
//!
//! Lab layout: with the `lab` feature and `HIPFIRE_LAB_INKLING2_OWNED=1` the
//! loader's lab prelude runs before `Gpu::init`, so the allocation registry
//! records from the first allocation and weight-slab packing is off: every
//! weight is its own `hipMalloc` and the card admits less context (the
//! `cap: allocation registry enabled:` line says which layout ran). Without
//! the opt-in the prelude is a no-op and the packed incumbent layout runs.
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

/// `Gpu::init` after the lab owned route's prelude, as the loader runs it: the
/// allocation registry records from before the first allocation, which turns
/// weight-slab packing off for this process. A no-op without the lab feature
/// or without `HIPFIRE_LAB_INKLING2_OWNED=1`. Reports the layout it selected.
fn init_gpu() -> Gpu {
    #[cfg(feature = "lab")]
    hipfire_arch_inkling2::decode_serve::lab_owned_prelude();
    eprintln!(
        "cap: allocation registry enabled: {}",
        hip_bridge::registry::enabled()
    );
    Gpu::init().expect("gpu")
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

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32
}

#[test]
#[ignore = "needs the typed-XTS artifact, a filler text and a gfx1201 / gfx1100 / gfx1151 card (minutes to hours)"]
fn admitted_max_full_prompt() {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    let filler = std::env::var("INKLING2_NEEDLE_FILLER").expect("set INKLING2_NEEDLE_FILLER");
    let want: usize = std::env::var("INKLING2_CAP_MAX_SEQ")
        .map(|s| s.parse().expect("INKLING2_CAP_MAX_SEQ"))
        .unwrap_or(INKLING2_NATIVE_CONTEXT);
    let steps: usize = std::env::var("INKLING2_CAP_DECODE")
        .map(|s| s.parse().expect("INKLING2_CAP_DECODE"))
        .unwrap_or(64);
    assert!(steps >= 4, "INKLING2_CAP_DECODE below 4");
    let mib = |b: u64| b >> 20;
    let t_load = Instant::now();
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let tok = Tokenizer::from_hfq_metadata(&hfq.metadata_json).expect("tokenizer");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let kv = Inkling2KvCodec::from_kv_mode(std::env::var("INKLING2_KV").ok().as_deref())
        .expect("INKLING2_KV");
    let mut gpu = init_gpu();
    let peaks = Peaks::start();
    let free_init = free_mib(&gpu);
    // Cold load at the request; a refusal names the reachable N, which is
    // loaded instead (a few rows of pool drift between loads re-resolve).
    let mut req = want;
    let mut card_capped = false;
    let (gw, gs) = loop {
        match upload(&weights, &cfg, &mut gpu, req, kv) {
            Ok(x) => break x,
            Err(e) => {
                eprintln!("cap: load max_seq {req} refused: {e}");
                let n = reachable(&e);
                assert!(
                    n >= steps + 4096 && n < req,
                    "reachable {n} vs request {req}"
                );
                card_capped = true;
                req = n;
            }
        }
    };
    let n = req;
    eprintln!(
        "cap: {} load max_seq {n} ADMITTED in {:.1}s ({} MiB KV state), free {free_init} MiB at init, {} MiB after the load; {}",
        gpu.arch,
        t_load.elapsed().as_secs_f64(),
        mib(kv_state_bytes(&cfg, n, kv)),
        free_mib(&gpu),
        gw.summary.text()
    );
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
    let fill_ids = tok.encode(&std::fs::read_to_string(&filler).expect("filler"));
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
        assert!(
            last.iter().all(|x| x.is_finite()),
            "non-finite logits at pos {pos}"
        );
        t = argmax(&last);
        gen.push(t);
    }
    let route = serve_stats(&b).and_then(|s| s.last_route);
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
    assert!(e.contains("max_seq"), "refusal does not name max_seq: {e}");
    eprintln!("cap: pos {n} refused: {e}");

    // Unload as the product does: free the bundle, then return the pool and
    // weight slabs to HIP.
    Box::new(b).free_gpu(&mut gpu);
    gpu.drain_pool();
    let free_end = free_mib(&gpu);
    // Load side of N + 1 (when the card, not the native range, set N).
    if card_capped {
        let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
        let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
        match upload(&weights, &cfg, &mut gpu, n + 1, kv) {
            Ok((gw, gs)) => {
                gs.free_gpu(&mut gpu);
                gw.free_gpu(&mut gpu);
                panic!("load max_seq {} past the admitted {n} was accepted", n + 1);
            }
            Err(e) => eprintln!("cap: load max_seq {} refused: {e}", n + 1),
        }
    }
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
