// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Resource coexistence of the resident per-bucket owned programs (exact gfx1100 / gfx1201, PRODUCT build, no lab
//! feature): with every bucket program of a load alive at once, the load's drop gives the device back and no
//! queue error or quarantine appears.
//!
//! One process, `S4_CYCLES` (default 3, at least 2) cycles of: load the model (`max_seq` 8192, so every bucket is
//! at least 32 positions wide), the load-time owned preparation the daemon runs before `loaded`
//! (`prepare_owned_at_load`: the shared prefill scratch pre-grown to the load's prefill block, then one resident
//! program per bucket), a request that prefills 120 tokens and decodes 100 across the 128/129 and 192/193 edges,
//! then the drop the daemon runs at unload (`Inkling2Bundle::free_gpu`, then `Gpu::drain_pool`).
//!
//! Asserted per cycle: the scratch pre-grow ran, `resident == buckets` after the load preparation, the request's
//! prefill does not move the scratch growth epoch, every bucket program is still resident after the request, the
//! request prepares nothing and switches buckets by resident hits, every request token owned, the owned
//! counters clean, no failure, `quarantined == false`, the device not quarantined after the drop. Asserted over the
//! cycles: the runtime's own allocation ledger (`own_device_bytes`) after the last drop is within `LEDGER_SLACK_MIB`
//! of the pre-load baseline, and `hipMemGetInfo` free memory after the last drop is within `FREE_SLACK_MIB` of
//! the first drop's (a per-load leak is a slope; a one-time cost is a step before cycle 1 and flat after).
//! Printed (`RESIDENT-COEXIST ...`): the baseline, every phase's `free_mib` / `ledger_kib` / `own_vram_kib`.
//!
//! ```sh
//! HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 INKLING2_MQ4=... INKLING2_KV=f16|q8 \
//!   cargo test --release -p hipfire-arch-inkling2 --test resident_coexist_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact resident_programs_coexist_and_leave_no_leak
//! ```
//! `HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` must be unset; use an isolated `HIPFIRE_HOME` and kernel cache.

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in;
use hipfire_arch_inkling2::decode_serve::{
    owned_default_policy, owned_registry_prelude, owned_stats, prepare_owned_at_load,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::owned_load_report::{OwnedLoadPrep, ScratchPregrow};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_plain_ar_gpu, forward_prefill_gpu, serve_stats, Inkling2Bundle,
    Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits, ServeRoute,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use oracle::tokens;
use rdna_compute::Gpu;
use std::collections::BTreeMap;

const MAX_SEQ: usize = 8192;
const PROMPT: usize = 120;
const DECODED: usize = 100;
/// The runtime's own device-byte ledger after the last drop vs the pre-load baseline.
const LEDGER_SLACK_MIB: i64 = 64;
/// `hipMemGetInfo` free memory after the last drop vs after the first drop (other tenants of the card move it).
const FREE_SLACK_MIB: i64 = 128;

fn codec() -> Inkling2KvCodec {
    match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    }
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

/// This process's VRAM on the device at PCI address `bdf`, in KiB: `drm-memory-vram` summed over its distinct DRM
/// clients (`/proc/self/fdinfo`), ledgered or not.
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

#[test]
#[ignore = "needs the typed-XTS artifact, the corpus tool and an exact gfx1100 / gfx1201 card"]
fn resident_programs_coexist_and_leave_no_leak() {
    for var in [
        "HIPFIRE_GRAPH",
        "HIPFIRE_AR_GRAPH",
        "HIPFIRE_LAB_INKLING2_OWNED_LEDGER",
        "HIPFIRE_LAB_INKLING2_OWNED_CORPUS",
    ] {
        assert!(std::env::var_os(var).is_none(), "{var} must be unset");
    }
    let cycles: usize = std::env::var("S4_CYCLES")
        .map(|s| s.parse().expect("S4_CYCLES"))
        .unwrap_or(3);
    assert!(
        cycles >= 2,
        "one cycle cannot tell a one-time cost from a leak"
    );
    let codec = codec();
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch_caps.is_gfx1201() || gpu.arch_caps.is_gfx1100(),
        "exact gfx1201 / gfx1100 only"
    );
    assert!(
        pm4_dev_opt_in(&gpu),
        "needs HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 (the retained PM4 serve route)"
    );
    owned_registry_prelude(&gpu).expect("owned prelude");
    let policy = owned_default_policy(&gpu.arch_caps);
    assert!(
        matches!(
            policy,
            OwnedDecodePolicy::TryQualifiedGfx1100 | OwnedDecodePolicy::TryQualifiedGfx1201
        ),
        "the owned default is not selected on this card/env: {policy:?}"
    );
    let bdf = gpu.hip.device_pci_bus_id(gpu.device_id).ok();
    let free_mib = |gpu: &Gpu| gpu.device_mem_info().map_or(0, |(f, _)| (f >> 20) as i64);
    let ledger_kib = |gpu: &Gpu| (gpu.hip.own_device_bytes() >> 10) as i64;
    let stat = |gpu: &Gpu| -> String {
        let vram = bdf
            .as_deref()
            .and_then(own_vram_kib)
            .map_or_else(|| "na".to_string(), |k| k.to_string());
        format!(
            "free_mib {} ledger_kib {} own_vram_kib {vram}",
            free_mib(gpu),
            ledger_kib(gpu)
        )
    };
    let (baseline_free, baseline_ledger) = (free_mib(&gpu), ledger_kib(&gpu));
    println!("RESIDENT-COEXIST baseline {} codec {codec:?}", stat(&gpu));
    let toks = tokens(PROMPT + DECODED);
    let mut after_drop: Vec<(i64, i64)> = Vec::new();
    for i in 1..=cycles {
        let mut b = load_kv(&mut gpu, MAX_SEQ, codec);
        println!("RESIDENT-COEXIST cycle {i} loaded {}", stat(&gpu));
        ensure_decode_arena(&mut gpu, &mut b).expect("decode arena");
        let buckets = hipfire_arch_inkling2::decode_step::plan_decode_step_buckets(&b, &gpu)
            .expect("one plan per bucket")
            .len();
        assert!(
            buckets >= 3,
            "the load must have the edges the tokens cross"
        );
        let prep = prepare_owned_at_load(&mut b, &mut gpu)
            .expect("the session reset after the preparation");
        let OwnedLoadPrep::Ran(report) = &prep else {
            panic!("cycle {i}: the preparation applies to this load: {prep:?}");
        };
        assert!(
            matches!(report.pregrow, ScratchPregrow::Grown { .. }),
            "cycle {i}: the shared scratch is pre-grown at the load: {:?}",
            report.pregrow
        );
        let resident = report.resident;
        assert_eq!(
            resident, buckets,
            "cycle {i}: one resident program per bucket"
        );
        let s = owned_stats(&b).expect("owned stats");
        assert!(
            s.first_decline.is_none() && s.first_failure.is_none() && !s.quarantined,
            "cycle {i}: {s:?}"
        );
        let (prepares0, hits0) = (s.counters.prepares, s.counters.resident_hits);
        println!(
            "RESIDENT-COEXIST cycle {i} preloaded resident {resident} buckets {buckets} prepares {prepares0} \
             pregrow {:?} selfcheck {:?} {}",
            report.pregrow,
            s.selfcheck,
            stat(&gpu)
        );
        let epoch0 = rdna_compute::scratch::scratch_growth_epoch();
        forward_prefill_gpu(&mut b, &mut gpu, &toks[..PROMPT], 0, PrefillLogits::None)
            .expect("prefill");
        let epoch1 = rdna_compute::scratch::scratch_growth_epoch();
        let mut logits = Vec::new();
        let mut routes = Vec::new();
        for k in 0..DECODED {
            forward_plain_ar_gpu(&mut b, &mut gpu, toks[PROMPT + k], PROMPT + k, &mut logits)
                .unwrap_or_else(|e| panic!("cycle {i}: token at {}: {e}", PROMPT + k));
            routes.push(serve_stats(&b).expect("served").last_route.expect("route"));
        }
        assert!(
            routes.iter().all(|r| *r == ServeRoute::Owned),
            "cycle {i}: every request token is owned (the warm token ran at the load): {routes:?}"
        );
        let s = owned_stats(&b).expect("owned stats");
        assert!(
            s.first_decline.is_none() && s.first_failure.is_none() && !s.quarantined,
            "cycle {i}: {s:?}"
        );
        assert!(s.counters.is_clean(), "cycle {i}: {:?}", s.counters);
        println!(
            "RESIDENT-COEXIST cycle {i} served epoch {epoch0}->{epoch1} resident {} counters {:?} {}",
            s.resident,
            s.counters,
            stat(&gpu)
        );
        // The pre-grown scratch: the request's prefill moves no layout epoch, so nothing the load prepared is
        // retired, the request prepares nothing and both bucket edges it crosses are resident switches.
        assert_eq!(
            epoch0, epoch1,
            "cycle {i}: the request's prefill grew the pre-grown shared scratch"
        );
        assert_eq!(
            s.resident, buckets,
            "cycle {i}: every bucket program is still resident"
        );
        assert_eq!(
            s.counters.prepares, prepares0,
            "cycle {i}: the request prepared a program"
        );
        assert!(
            s.counters.resident_hits >= hits0 + 2,
            "cycle {i}: the 128/129 and 192/193 edges are resident switches: {:?}",
            s.counters
        );
        // Unload as the daemon does: free the bundle (its resident programs first), then return the pool.
        Box::new(b).free_gpu(&mut gpu);
        gpu.drain_pool();
        assert!(
            gpu.railgun_device_quarantine().is_none(),
            "cycle {i}: the device is quarantined after the drop"
        );
        println!("RESIDENT-COEXIST cycle {i} dropped {}", stat(&gpu));
        after_drop.push((free_mib(&gpu), ledger_kib(&gpu)));
    }
    let (first, last) = (after_drop[0], after_drop[cycles - 1]);
    println!(
        "RESIDENT-COEXIST summary cycles {cycles} baseline_free_mib {baseline_free} baseline_ledger_kib {baseline_ledger} \
         first_free_mib {} last_free_mib {} first_to_last_free_mib {} first_ledger_kib {} last_ledger_kib {} \
         last_ledger_minus_baseline_kib {}",
        first.0,
        last.0,
        last.0 - first.0,
        first.1,
        last.1,
        last.1 - baseline_ledger
    );
    assert!(
        (last.1 - baseline_ledger).abs() <= LEDGER_SLACK_MIB * 1024,
        "the runtime's allocation ledger did not return to the baseline: {} KiB vs {baseline_ledger} KiB",
        last.1
    );
    assert!(
        (last.0 - first.0).abs() <= FREE_SLACK_MIB,
        "free device memory drifted over the cycles: {} MiB -> {} MiB",
        first.0,
        last.0
    );
}
