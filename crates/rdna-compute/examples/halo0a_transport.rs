// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Lab-only: Halo slice 0a, the exact-gfx1151 falsifier of one owned railgun IB per Inkling-2-Mini decode token
//! against the product eager launch path (`halo-pm/STATUS.md`, "Halo slice 0a", PRE-REGISTERED 2026-12-01;
//! modelled on the gfx1100 harness of M4b slice 0).
//!
//! Arms, on the same ordered certified objects and the same device addresses:
//!
//!   B   the product eager launch path: every node through the launcher functions the decode body ends in
//!       (the typed `kernelParams` funnel; `launch_blob_recorded` for the mix PM twin sites), the 169 PM mix
//!       sites bound, no synchronization between launches
//!   U   strict owned: one IB per token, `UnreceiptedSystem` (`WaitIdle` + System rows), the I2 planner and
//!       lowerer, Legacy register policy, unmodified IB, device-wide HIP join. No receipt.
//!   D   kill-sizing only: the same lowering with unreceipted `WaitIdle` + `InterNode` (GCR 0x380) at the
//!       internal boundaries, both System ends kept. Lab-only, never admitted, never a result.
//!   E   independent raw-blob eager reference (correctness only)
//!
//! Fixture: the ordered launch ledger of one real frozen eager step (post-glueprod, 1,024 launches, PM mix
//! bound). Every site whose symbol is a railgun-cert Proven certified object runs that object with its real
//! launch parameters; every other site runs one identified Proven stand-in (the certified multirow MQ4 GEMV)
//! sized to the incumbent's per-launch kernel time of the site and scaled globally so the B wall matches the
//! served incumbent. The data are synthetic; no kernel of the fixture addresses memory through loaded data.
//!
//! Modes: `cpu OUT` | `gap OUT` | `calibrate OUT` | `oracle OUT` | `aa OUT` | `time OUT`.
//!
//! Environment: HALO0A_DATA (bundle: manifest.json, objects/, receipts/, ledger-frozen-ctxN.jsonl,
//! ledger-meta-ctxN.json, arena-ctxN.bin, standins-ctxN.json), HALO0A_STANDINS_DIR, HALO0A_TRACE_DIR,
//! HALO0A_CTXS (128,2048), HALO0A_SIZES (1,64,full), HALO0A_TOKENS (64), HALO0A_BLOCKS (3), HALO0A_SEED,
//! HALO0A_PROC (1..4, counterbalances the arm order), HALO0A_SERVE_GAP_US, HALO0A_NO_D, HALO0A_HEAD,
//! HALO0A_SERVED_MS_{128,2048}, HALO0A_CAL_SCALES, HALO0A_QUARANTINE_RECORD.

#[path = "halo0a_transport/cpu.rs"]
mod cpu;
#[path = "halo0a_transport/device.rs"]
mod device;
#[path = "halo0a_transport/fixture.rs"]
mod fixture;
#[path = "halo0a_transport/oracle.rs"]
mod oracle;
#[path = "halo0a_transport/timing.rs"]
mod timing;
#[path = "halo0a_transport/util.rs"]
mod util;

use std::time::Instant;

use rdna_compute::Gpu;
use serde_json::{json, Value};

use fixture::*;
use util::*;

fn write_json(path: &str, v: &Value) -> Result<(), String> {
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap())
        .map_err(|e| format!("{path}: {e}"))
}

fn oracle_mode(data: &Data, out: &str) -> Result<(Value, bool), String> {
    let mut gpu = Gpu::init().map_err(|e| format!("gpu init: {e}"))?;
    if gpu.arch != ARCH {
        return Err(format!(
            "device is {}; this example runs only on {ARCH}",
            gpu.arch
        ));
    }
    let (facts, reg) = register(&mut gpu, data)?;
    let launchers = timing::launcher_map(data)?;
    let (neg, neg_ok) = oracle::negatives(&mut gpu, data)?;
    let seed = env_usize("HALO0A_SEED", 1) as u64;
    let mut cells = Vec::new();
    let mut fixtures = Vec::new();
    let mut ok = neg_ok;
    for ctx in timing::parse_ctxs() {
        let si = timing::load_frozen_standins(data, ctx)?;
        let fx = timing::load_ctx(data, &facts, &launchers, ctx, si)?;
        fixtures.push(json!({"ctx": ctx, "fixture": fixture_json(&fx.nodes, &fx.si, &facts)}));
        for n in timing::parse_sizes(fx.nodes.len()) {
            let t0 = Instant::now();
            let nodes = timing::select(&fx.nodes, n)?;
            let lay = build_layout(nodes, &facts, &fx.meta, &fx.si, seed);
            let mut al = device::Allocs::new(&gpu, &lay, &fx.meta, fx.arena.as_deref())?;
            let mut cell = oracle::build_cell(&gpu, n, nodes, &lay, &al, &facts);
            let r = oracle::oracle_cell(
                &mut gpu,
                &lay,
                &mut al,
                &fx.meta,
                fx.arena.as_deref(),
                &mut cell,
                n >= 64,
            )?;
            println!(
                "ctx{ctx} N{n}: pass={} ({:.1}s, {} allocations, {:.1} MiB weights)",
                r["pass"],
                oracle::elapsed_s(t0),
                lay.specs.len(),
                al.weight_bytes(&lay) as f64 / 1048576.0
            );
            ok &= r["pass"] == json!(true);
            cells.push(r);
            drop(cell);
            gpu.hip.device_synchronize().map_err(|x| x.to_string())?;
            al.free(&gpu);
            write_json(
                &format!("{out}.partial"),
                &json!({"mode": "oracle", "partial": true, "cells": cells}),
            )?;
        }
    }
    Ok((
        json!({"schema": "halo0a-v1", "mode": "oracle", "arch": ARCH, "binary_sha256": timing::binary_sha(),
            "head": std::env::var("HALO0A_HEAD").ok(), "fixtures": fixtures, "registration": reg,
            "negative_registration_controls": neg, "cells": cells, "pass": ok}),
        ok,
    ))
}

fn run(mode: &str, out: &str) -> Result<bool, String> {
    let (report, ok) = match mode {
        "gap" => timing::gap_mode(),
        other => {
            let data = Data::open()?;
            match other {
                "cpu" => cpu::cpu_mode(&data)?,
                "calibrate" => timing::calibrate_mode(&data, out)?,
                "oracle" => oracle_mode(&data, out)?,
                "time" => timing::time_mode(&data, false)?,
                "aa" => timing::time_mode(&data, true)?,
                _ => {
                    return Err(format!(
                        "mode {other:?}: cpu | gap | calibrate | oracle | aa | time"
                    ))
                }
            }
        }
    };
    write_json(out, &report)?;
    Ok(ok)
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: halo0a_transport cpu|gap|calibrate|oracle|aa|time OUT.json");
        return std::process::ExitCode::from(2);
    }
    match run(&args[1], &args[2]) {
        Ok(true) => {
            println!("halo0a_transport {}: PASS", args[1]);
            std::process::ExitCode::SUCCESS
        }
        Ok(false) => {
            println!("halo0a_transport {}: FAIL", args[1]);
            std::process::ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("halo0a_transport: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
