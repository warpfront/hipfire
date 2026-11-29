// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Long-context load admission on a real card (LONGCTX-PLAN §5.1 cap proof,
//! load side): with the typed-XTS weights resident, the F16 KV state at the
//! requested `max_seq` (default native 1,048,576) is either allocated, or
//! refused before any allocation with the largest `max_seq` the card admits;
//! that reachable `N` then allocates and `N + 1` is refused again. Reports
//! free device memory around each step and the planned KV bytes.
//!
//! Env: `INKLING2_MQ4` (typed-XTS artifact), `INKLING2_CAP_MAX_SEQ` (optional
//! request, default `INKLING2_NATIVE_CONTEXT`).
//!
//!   cargo test -p hipfire-arch-inkling2 --release --test longctx_cap_hw -- --ignored --nocapture --test-threads=1

use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::gpu::{kv_state_bytes, upload, Inkling2GpuState};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::INKLING2_NATIVE_CONTEXT;
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;

/// Free device MiB as admission counts it (HIP free plus pool-parked bytes).
fn free_mib(gpu: &Gpu) -> usize {
    gpu.device_mem_info()
        .map(|(f, _)| (f + gpu.pool_parked_bytes()) >> 20)
        .unwrap_or(0)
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
    let mut gpu = Gpu::init().expect("gpu");
    let free_init = free_mib(&gpu);
    // Weights plus a one-row state: the state under test is allocated on top.
    let (gw, gs) = upload(&weights, &cfg, &mut gpu, 1).expect("upload");
    gs.free_gpu(&mut gpu);
    let free_w = free_mib(&gpu);
    eprintln!(
        "cap: arch {} free {free_init} MiB at init, {free_w} MiB with weights resident; request max_seq {want} ({} MiB KV state)",
        gpu.arch,
        kv_state_bytes(&cfg, want) >> 20
    );
    let admitted = match Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, want) {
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
            let gs = Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, n)
                .unwrap_or_else(|e| panic!("reachable max_seq {n} failed to allocate: {e}"));
            eprintln!(
                "cap: max_seq {n} ADMITTED ({} MiB KV state), free {} MiB after the state",
                kv_state_bytes(&cfg, n) >> 20,
                free_mib(&gpu)
            );
            gs.free_gpu(&mut gpu);
            let e = Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, n + 1)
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
