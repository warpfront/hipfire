// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Timing modes (`aa`, `time`), the stand-in calibration (`calibrate`) and the serve-gap probe (`gap`).

use std::collections::BTreeMap;
use std::time::Instant;

use hip_bridge::DeviceBuffer;
use rdna_compute::railgun_window::HaloVariant;
use rdna_compute::Gpu;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::device::*;
use crate::fixture::*;
use crate::oracle::{build_cell, Cell};
use crate::util::*;

pub const MALL_BYTES: usize = 32 << 20;
pub const FLUSH_BYTES: usize = 512 << 20;
/// Logits row of the served loop (unpadded vocabulary, F32).
pub const VOCAB: usize = 201_024;

/// The host work `inkling_kld bench-decode` does between a step's logits D2H and the next step: a SHA-256 of
/// the logits row and an argmax over it (the loop at `bench_decode`: `digest.update(f32_bytes(row));
/// next = argmax(row)`). CPU only, measured on the running host.
pub fn gap_probe() -> Value {
    let mut rng = Rng(0x6a9_0001);
    let row: Vec<f32> = (0..VOCAB).map(|_| rng.unit()).collect();
    let bytes: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (mut tot, mut sha_us, mut arg_us) = (Vec::new(), Vec::new(), Vec::new());
    let mut digest = Sha256::new();
    let mut sink = 0usize;
    for it in 0..400 {
        let t0 = Instant::now();
        digest.update(&bytes);
        let t1 = Instant::now();
        let best = row
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map_or(0, |(i, _)| i);
        let t2 = Instant::now();
        sink ^= best;
        if it >= 50 {
            sha_us.push(us(t0, t1));
            arg_us.push(us(t1, t2));
            tot.push(us(t0, t2));
        }
    }
    json!({"what": "bench-decode host work between the logits D2H and the next stage H2D: sha256 update over the logits row + argmax, 201024 f32",
        "median_us": quantile(&tot, 0.5), "p10_us": quantile(&tot, 0.1), "p90_us": quantile(&tot, 0.9),
        "sha256_median_us": quantile(&sha_us, 0.5), "argmax_median_us": quantile(&arg_us, 0.5),
        "sink": sink ^ digest.finalize()[0] as usize})
}

pub fn gap_mode() -> (Value, bool) {
    let mut v = gap_probe();
    v["mode"] = json!("gap");
    v["pass"] = json!(true);
    (v, true)
}

// ───────────────────────────── shared fixture context ─────────────────────────────

pub struct CtxFixture {
    pub meta: Meta,
    pub arena: Option<Vec<u8>>,
    pub nodes: Vec<Node>,
    pub si: StandInCfg,
}

pub fn parse_ctxs() -> Vec<usize> {
    std::env::var("HALO0A_CTXS")
        .ok()
        .map_or(vec![128, 2048], |s| {
            s.split(',').map(|x| x.parse().unwrap()).collect()
        })
}

/// Sizes of the depth axis: `1`, `64`, `full`.
pub fn parse_sizes(full: usize) -> Vec<usize> {
    std::env::var("HALO0A_SIZES")
        .ok()
        .map_or(vec![1, 64, full], |s| {
            s.split(',')
                .map(|x| {
                    if x == "full" {
                        full
                    } else {
                        x.parse().unwrap()
                    }
                })
                .collect()
        })
}

pub fn load_frozen_standins(data: &Data, ctx: usize) -> Result<StandInCfg, String> {
    let dir = std::env::var("HALO0A_STANDINS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| data.dir.clone());
    let path = dir.join(format!("standins-ctx{ctx}.json"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    StandInCfg::from_json(&v, &data.standin_base()?)
}

pub fn launcher_map(data: &Data) -> Result<BTreeMap<String, Launcher>, String> {
    let mut m = BTreeMap::new();
    for o in data.objects()? {
        for s in &o.symbols {
            m.insert(s.clone(), o.launcher);
        }
    }
    Ok(m)
}

pub fn load_ctx(
    data: &Data,
    facts: &FactMap,
    launchers: &BTreeMap<String, Launcher>,
    ctx: usize,
    si: StandInCfg,
) -> Result<CtxFixture, String> {
    let meta = data.meta(ctx)?;
    let ledger = data.ledger(ctx)?;
    let nodes = build_nodes(&ledger, facts, launchers, &meta, &si)?;
    Ok(CtxFixture {
        arena: data.arena_image(ctx),
        meta,
        nodes,
        si,
    })
}

pub fn select(all: &[Node], n: usize) -> Result<&[Node], String> {
    if n == 0 || n > all.len() {
        return Err(format!("unsupported depth {n} of {}", all.len()));
    }
    Ok(&all[..n])
}

// ───────────────────────────── one timed cell ─────────────────────────────

#[allow(clippy::too_many_arguments)]
fn time_cell(
    gpu: &mut Gpu,
    fx: &CtxFixture,
    lay: &Layout,
    al: &mut Allocs,
    cell: &mut Cell<'_>,
    gap_us: f64,
    aa: bool,
    no_d: bool,
    proc_idx: usize,
    flush: Option<&DeviceBuffer>,
) -> Result<Value, String> {
    let tokens = env_usize("HALO0A_TOKENS", 64);
    let blocks = env_usize("HALO0A_BLOCKS", 3);
    al.reset(gpu, lay, &fx.meta, fx.arena.as_deref())?;
    // warm: eager once (first-use paths), programs lowered
    run_b(gpu, &mut cell.fin)?;
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    let (mut u, mut d) = (None, None);
    let (mut census_u, mut census_d) = (Value::Null, Value::Null);
    if !aa {
        let p = prepare(gpu, &cell.records, HaloVariant::Strict)?;
        census_u = census_json(&p);
        u = Some(p);
        if !no_d {
            let p = prepare(gpu, &cell.records, HaloVariant::InterNodeKill)?;
            census_d = census_json(&p);
            d = Some(p);
        }
    }
    al.reset(gpu, lay, &fx.meta, fx.arena.as_deref())?;
    let stage = fx.meta.stage.clone();
    let br = Bracket {
        arena: al.arena(),
        stage_off: fx.meta.stage_off,
        stage: &stage,
        logits_off: fx.meta.logits_off,
        flush,
    };
    let mut logits = vec![0u8; fx.meta.logits_bytes];
    let mut rig = Rig {
        fin: &mut cell.fin,
        u,
        d,
    };
    let mut sink = Series::default();
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 1.0 {
        phase(
            gpu,
            &br,
            &mut logits,
            Arm::B,
            &mut rig,
            10,
            gap_us,
            &mut sink,
        )?;
        if !aa {
            phase(
                gpu,
                &br,
                &mut logits,
                Arm::U,
                &mut rig,
                10,
                gap_us,
                &mut sink,
            )?;
            if !no_d {
                phase(
                    gpu,
                    &br,
                    &mut logits,
                    Arm::D,
                    &mut rig,
                    10,
                    gap_us,
                    &mut sink,
                )?;
            }
        }
    }
    let order: Vec<(Arm, &'static str)> = if aa {
        vec![
            (Arm::B, "B_a"),
            (Arm::B, "B_b"),
            (Arm::B, "B_b"),
            (Arm::B, "B_a"),
        ]
    } else if no_d {
        if proc_idx % 2 == 1 {
            vec![(Arm::B, "B"), (Arm::U, "U"), (Arm::U, "U"), (Arm::B, "B")]
        } else {
            vec![(Arm::U, "U"), (Arm::B, "B"), (Arm::B, "B"), (Arm::U, "U")]
        }
    } else if proc_idx % 2 == 1 {
        vec![
            (Arm::B, "B"),
            (Arm::U, "U"),
            (Arm::D, "D"),
            (Arm::D, "D"),
            (Arm::U, "U"),
            (Arm::B, "B"),
        ]
    } else {
        vec![
            (Arm::D, "D"),
            (Arm::U, "U"),
            (Arm::B, "B"),
            (Arm::B, "B"),
            (Arm::U, "U"),
            (Arm::D, "D"),
        ]
    };
    let mut series: BTreeMap<&'static str, Series> = BTreeMap::new();
    for _ in 0..blocks {
        for (arm, label) in &order {
            let sr = series.entry(label).or_default();
            phase(gpu, &br, &mut logits, *arm, &mut rig, tokens, gap_us, sr)?;
        }
    }
    drop(rig);
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    Ok(
        json!({"n": cell.n, "gap_us": gap_us, "order": order.iter().map(|(_, l)| *l).collect::<Vec<_>>(),
        "tokens_per_phase": tokens, "blocks": blocks, "cold_flush_before_every_token": flush.is_some(),
        "weight_bytes": al.weight_bytes(lay), "census_U": census_u, "census_D": census_d,
        "fixture_nodes": cell.nodes.len(),
        "arms": series.iter().map(|(k, v)| (k.to_string(), series_json(v))).collect::<serde_json::Map<_, _>>()}),
    )
}

pub fn binary_sha() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| sha256_hex(&b))
        .unwrap_or_default()
}

pub fn time_mode(data: &Data, aa: bool) -> Result<(Value, bool), String> {
    let mut gpu = Gpu::init().map_err(|e| format!("gpu init: {e}"))?;
    if gpu.arch != ARCH {
        return Err(format!(
            "device is {}; this example runs only on {ARCH}",
            gpu.arch
        ));
    }
    let (facts, reg) = register(&mut gpu, data)?;
    let launchers = launcher_map(data)?;
    let flush = gpu
        .hip
        .malloc(FLUSH_BYTES)
        .map_err(|x| format!("flush buffer: {x}"))?;
    let probe = gap_probe();
    let serve_gap = if aa {
        probe["median_us"].as_f64().unwrap()
    } else {
        std::env::var("HALO0A_SERVE_GAP_US")
            .map_err(|_| "HALO0A_SERVE_GAP_US unset (written by the A/A phase)")?
            .parse::<f64>()
            .map_err(|e| e.to_string())?
    };
    let gaps = [("served", serve_gap), ("zero", 0.0)];
    let seed = env_usize("HALO0A_SEED", 1) as u64;
    let proc_idx = env_usize("HALO0A_PROC", 1);
    let no_d = std::env::var("HALO0A_NO_D").is_ok();
    let mut cells = Vec::new();
    let mut fixtures = Vec::new();
    for ctx in parse_ctxs() {
        let si = load_frozen_standins(data, ctx)?;
        let fx = load_ctx(data, &facts, &launchers, ctx, si)?;
        fixtures.push(json!({"ctx": ctx, "fixture": fixture_json(&fx.nodes, &fx.si, &facts)}));
        for n in parse_sizes(fx.nodes.len()) {
            let nodes = select(&fx.nodes, n)?;
            let lay = build_layout(nodes, &facts, &fx.meta, &fx.si, seed);
            let mut al = Allocs::new(&gpu, &lay, &fx.meta, fx.arena.as_deref())?;
            let cold = al.weight_bytes(&lay) < 2 * MALL_BYTES;
            let mut cell = build_cell(&gpu, n, nodes, &lay, &al, &facts);
            for (kind, gap) in &gaps {
                let t0 = Instant::now();
                let mut r = time_cell(
                    &mut gpu,
                    &fx,
                    &lay,
                    &mut al,
                    &mut cell,
                    *gap,
                    aa,
                    no_d,
                    proc_idx,
                    cold.then_some(&flush),
                )?;
                r["ctx"] = json!(ctx);
                r["gap_kind"] = json!(kind);
                println!(
                    "ctx{ctx} N{n} gap {kind} {gap:.1} us: B p50 {} ({:.1}s)",
                    r["arms"]
                        .get("B")
                        .or_else(|| r["arms"].get("B_a"))
                        .map_or(Value::Null, |a| a["wall_us"]["p50"].clone()),
                    t0.elapsed().as_secs_f64()
                );
                cells.push(r);
            }
            drop(cell);
            gpu.hip.device_synchronize().map_err(|x| x.to_string())?;
            al.free(&gpu);
        }
    }
    Ok((
        json!({"schema": "halo0a-v1", "mode": if aa { "aa" } else { "time" }, "arch": ARCH, "seed": seed,
            "proc": proc_idx, "no_d": no_d, "serve_gap_us": serve_gap, "serve_gap_probe": probe,
            "serve_gap_probe_us": probe["median_us"],
            "binary_sha256": binary_sha(), "head": std::env::var("HALO0A_HEAD").ok(),
            "fixtures": fixtures, "registration": reg, "cells": cells, "pass": true}),
        true,
    ))
}

// ───────────────────────────── calibration ─────────────────────────────

fn cold_launch_us(
    gpu: &mut Gpu,
    flush: &DeviceBuffer,
    fin: &mut FinalNode,
    reps: usize,
) -> Result<f64, String> {
    let (s, e) = (
        gpu.hip.event_create().map_err(|x| x.to_string())?,
        gpu.hip.event_create().map_err(|x| x.to_string())?,
    );
    let mut v = Vec::new();
    for it in 0..reps + 2 {
        gpu.hip
            .memset(flush, (it & 0xff) as i32, FLUSH_BYTES)
            .map_err(|x| x.to_string())?;
        gpu.hip.device_synchronize().map_err(|x| x.to_string())?;
        gpu.hip.event_record(&s, None).map_err(|x| x.to_string())?;
        run_b(gpu, std::slice::from_mut(fin))?;
        gpu.hip.event_record(&e, None).map_err(|x| x.to_string())?;
        gpu.hip.event_synchronize(&e).map_err(|x| x.to_string())?;
        if it >= 2 {
            v.push(
                gpu.hip
                    .event_elapsed_ms(&s, &e)
                    .map_err(|x| x.to_string())? as f64
                    * 1e3,
            );
        }
    }
    let _ = gpu.hip.event_destroy(s);
    let _ = gpu.hip.event_destroy(e);
    Ok(quantile(&v, 0.5))
}

/// Cost model of the stand-in kernel on this device: cold single-launch time against rows-equivalent.
fn fit_cost(
    gpu: &mut Gpu,
    facts: &FactMap,
    base: &StandInBase,
    flush: &DeviceBuffer,
) -> Result<(f64, f64, Value), String> {
    let f = &facts[&base.symbol];
    let args: Vec<(u32, u32)> = f.facts.args.iter().map(|a| (a.offset, a.size)).collect();
    let mut pts = Vec::new();
    let mut rows = Vec::new();
    for (m, k) in [
        (256usize, 2304usize),
        (1024, 2304),
        (4096, 2304),
        (8192, 2304),
        (8192, 9216),
        (8192, 36864),
    ] {
        let wbytes = m * (k / 256) * 136 + 4096;
        let w = GBuf::new(gpu, wbytes)?;
        w.write(gpu, &tiled_mq4(wbytes))?;
        let x = GBuf::new(gpu, k * 4 + 4096)?;
        x.write(gpu, &gen_fill(Fill::F32, 7, k * 4 + 4096))?;
        let y = GBuf::new(gpu, 8192 * 4 + 4096)?;
        y.write(gpu, &vec![0u8; 8192 * 4 + 4096])?;
        let mut ka = vec![0u8; 32];
        ka[0..8].copy_from_slice(&w.ptr().to_le_bytes());
        ka[8..16].copy_from_slice(&x.ptr().to_le_bytes());
        ka[16..24].copy_from_slice(&y.ptr().to_le_bytes());
        ka[24..28].copy_from_slice(&(m as i32).to_le_bytes());
        ka[28..32].copy_from_slice(&(k as i32).to_le_bytes());
        let mut fin = FinalNode {
            sym: base.symbol.clone(),
            grid: [(m as u32).div_ceil(base.rows_per_block), 1, 1],
            block: base.block,
            lds: 0,
            ka,
            launcher: Launcher::Typed,
            args: args.clone(),
        };
        let t = cold_launch_us(gpu, flush, &mut fin, 15)?;
        let eq = (m * k) as f64 / 2304.0;
        pts.push(json!({"m": m, "k": k, "rows_equivalent": eq, "weight_bytes": wbytes, "cold_launch_us": t}));
        rows.push((eq, t));
        w.free(gpu);
        x.free(gpu);
        y.free(gpu);
    }
    let n = rows.len() as f64;
    let (sx, sy): (f64, f64) = rows.iter().fold((0.0, 0.0), |a, r| (a.0 + r.0, a.1 + r.1));
    let sxx: f64 = rows.iter().map(|r| r.0 * r.0).sum();
    let sxy: f64 = rows.iter().map(|r| r.0 * r.1).sum();
    let c1 = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let c0 = (sy - c1 * sx) / n;
    Ok((c0.max(0.0), c1, json!(pts)))
}

fn tiled_mq4(len: usize) -> Vec<u8> {
    gen_fill(Fill::Mq4, 11, len.min(136 * 7710))
        .into_iter()
        .cycle()
        .take(len)
        .collect()
}

fn measure_b(
    gpu: &mut Gpu,
    fx: &CtxFixture,
    facts: &FactMap,
    serve_gap: f64,
    seed: u64,
) -> Result<(f64, f64, Vec<(String, f64, usize, f64, usize)>), String> {
    let n = fx.nodes.len();
    let lay = build_layout(&fx.nodes, facts, &fx.meta, &fx.si, seed);
    let mut al = Allocs::new(gpu, &lay, &fx.meta, fx.arena.as_deref())?;
    let mut cell = build_cell(gpu, n, &fx.nodes, &lay, &al, facts);
    al.reset(gpu, &lay, &fx.meta, fx.arena.as_deref())?;
    run_b(gpu, &mut cell.fin)?;
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    let stage = fx.meta.stage.clone();
    let br = Bracket {
        arena: al.arena(),
        stage_off: fx.meta.stage_off,
        stage: &stage,
        logits_off: fx.meta.logits_off,
        flush: None,
    };
    let mut logits = vec![0u8; fx.meta.logits_bytes];
    let mut sr = Series::default();
    let mut rig = Rig {
        fin: &mut cell.fin,
        u: None,
        d: None,
    };
    let mut sink = Series::default();
    phase(
        gpu,
        &br,
        &mut logits,
        Arm::B,
        &mut rig,
        32,
        serve_gap,
        &mut sink,
    )?;
    for _ in 0..3 {
        phase(
            gpu,
            &br,
            &mut logits,
            Arm::B,
            &mut rig,
            64,
            serve_gap,
            &mut sr,
        )?;
    }
    let med = quantile(&sr.wall, 0.5) / 1e3;
    let avg = mean(&sr.wall) / 1e3;
    drop(rig);
    // per-family measured stand-in time (cold single launches of the family's first site)
    let mut fams: Vec<(String, f64, usize, f64, usize)> = Vec::new();
    let flush = gpu.hip.malloc(FLUSH_BYTES).map_err(|e| e.to_string())?;
    let mut seen = std::collections::BTreeSet::new();
    for (i, node) in fx.nodes.iter().enumerate() {
        if let Some(f) = &node.family {
            if seen.insert(f.clone()) {
                let launches = fx
                    .nodes
                    .iter()
                    .filter(|x| x.family.as_ref() == Some(f))
                    .count();
                let t = cold_launch_us(gpu, &flush, &mut cell.fin[i], 15)?;
                fams.push((
                    f.clone(),
                    t,
                    fx.si.weight_bytes(node.stand_rows),
                    node.target_us,
                    launches,
                ));
            }
        }
    }
    let _ = gpu.hip.free(flush);
    drop(cell);
    al.free(gpu);
    Ok((med, avg, fams))
}

pub fn calibrate_mode(data: &Data, out: &str) -> Result<(Value, bool), String> {
    let mut gpu = Gpu::init().map_err(|e| format!("gpu init: {e}"))?;
    if gpu.arch != ARCH {
        return Err(format!(
            "device is {}; this example runs only on {ARCH}",
            gpu.arch
        ));
    }
    let (facts, _reg) = register(&mut gpu, data)?;
    let launchers = launcher_map(data)?;
    let base = data.standin_base()?;
    let flush = gpu.hip.malloc(FLUSH_BYTES).map_err(|e| e.to_string())?;
    let (c0, c1, pts) = fit_cost(&mut gpu, &facts, &base, &flush)?;
    let _ = gpu.hip.free(flush);
    println!("stand-in cost: c0 {c0:.3} us, c1 {c1:.5} us/row-equivalent");
    let serve_gap = gap_probe()["median_us"].as_f64().unwrap();
    let trace_dir = std::env::var("HALO0A_TRACE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| data.dir.clone());
    let scales: Vec<f64> = std::env::var("HALO0A_CAL_SCALES")
        .unwrap_or_else(|_| "1.0,1.5".to_owned())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let out_dir = std::path::Path::new(out)
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_default();
    let mut ctxs = Vec::new();
    let mut ok = true;
    for ctx in parse_ctxs() {
        let tpath = trace_dir.join(format!("family_trace-ctx{ctx}.json"));
        let tv: Value = serde_json::from_str(
            &std::fs::read_to_string(&tpath).map_err(|e| format!("{}: {e}", tpath.display()))?,
        )
        .map_err(|e| e.to_string())?;
        let targets = Targets::from_json(&tv)?;
        let served_ms = env_f64(
            &format!("HALO0A_SERVED_MS_{ctx}"),
            if ctx == 128 { 21.4875 } else { 23.892 },
        );
        let mk = |scale: f64| StandInCfg {
            base: StandInBaseCfg {
                symbol: base.symbol.clone(),
                rows_per_block: base.rows_per_block,
                block: base.block,
                k: base.k,
            },
            c0_us: c0,
            c1_us_per_row: c1,
            scale,
            targets: targets.clone(),
        };
        let meta = data.meta(ctx)?;
        let ledger = data.ledger(ctx)?;
        let arena = data.arena_image(ctx);
        let load = |scale: f64| -> Result<CtxFixture, String> {
            let si = mk(scale);
            let nodes = build_nodes(&ledger, &facts, &launchers, &meta, &si)?;
            Ok(CtxFixture {
                meta: meta.clone(),
                arena: arena.clone(),
                nodes,
                si,
            })
        };
        let mut tried = Vec::new();
        for s in &scales {
            let fx = load(*s)?;
            let (med, avg, _) = measure_b(&mut gpu, &fx, &facts, serve_gap, 1)?;
            println!(
                "ctx{ctx} scale {s}: B median {med:.4} ms (mean {avg:.4}; served {served_ms})"
            );
            tried.push((*s, med, avg));
        }
        // secant / regula-falsi probes on scale (at most 6), aiming for the served median +-1%;
        // the frozen scale is the best probe measured (initial scales count as probes).
        let mut probes: Vec<(f64, f64)> = tried.iter().map(|r| (r.0, r.1)).collect();
        let mut best: Option<(f64, f64, f64, Vec<_>)> = None;
        let mut extra = 0;
        loop {
            let (s_try, last) = if best.is_none() {
                // the initial scale points have no family tables; remeasure the closest one
                let c = probes
                    .iter()
                    .min_by(|a, b| (a.1 - served_ms).abs().total_cmp(&(b.1 - served_ms).abs()))
                    .unwrap();
                (c.0, false)
            } else {
                let b = best.as_ref().unwrap();
                if ((b.1 - served_ms) / served_ms).abs() <= 0.01 || extra >= 6 {
                    break;
                }
                let lo = probes
                    .iter()
                    .filter(|p| p.1 < served_ms)
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .copied();
                let hi = probes
                    .iter()
                    .filter(|p| p.1 >= served_ms)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .copied();
                let s_next = match (lo, hi) {
                    (Some(l), Some(h)) if l.0 < h.0 => {
                        let t = ((served_ms - l.1) / (h.1 - l.1)).clamp(0.1, 0.9);
                        l.0 + t * (h.0 - l.0)
                    }
                    _ => {
                        let mut v = probes.clone();
                        v.sort_by(|a, b| {
                            (a.1 - served_ms).abs().total_cmp(&(b.1 - served_ms).abs())
                        });
                        let (p, q) = (v[0], v[1]);
                        if (p.1 - q.1).abs() < 1e-9 || p.0 == q.0 {
                            p.0 * 1.25
                        } else {
                            p.0 + (served_ms - p.1) * (q.0 - p.0) / (q.1 - p.1)
                        }
                    }
                };
                extra += 1;
                (((s_next.clamp(0.05, 8.0)) * 1000.0).round() / 1000.0, true)
            };
            let fx = load(s_try)?;
            let (med, avg, fams) = measure_b(&mut gpu, &fx, &facts, serve_gap, 1)?;
            println!(
                "ctx{ctx} probe scale {s_try:.3}: B median {med:.4} ms (served {served_ms}){}",
                if last {
                    ""
                } else {
                    " [closest initial remeasured]"
                }
            );
            if last {
                probes.push((s_try, med));
                tried.push((s_try, med, avg));
            }
            let better = best
                .as_ref()
                .map_or(true, |b| (med - served_ms).abs() < (b.1 - served_ms).abs());
            if better {
                best = Some((s_try, med, avg, fams));
            }
        }
        let (s_best, med, avg, fams) = best.unwrap();
        let fx = load(s_best)?;
        let within = ((med - served_ms) / served_ms).abs() <= 0.02;
        ok &= within;
        println!("ctx{ctx} frozen scale {:.3}: B median {med:.4} ms vs served {served_ms}: within +-2% {within}", fx.si.scale);
        let frozen_path = out_dir.join(format!("standins-ctx{ctx}.json"));
        std::fs::write(
            &frozen_path,
            serde_json::to_string_pretty(&fx.si.to_json()).unwrap(),
        )
        .map_err(|e| format!("{}: {e}", frozen_path.display()))?;
        ctxs.push(json!({"ctx": ctx, "served_ms": served_ms, "window_ms": [served_ms * 0.98, served_ms * 1.02],
            "tried": tried.iter()
                .map(|(s, m, a)| json!({"scale": s, "B_median_ms": m, "B_mean_ms": a})).collect::<Vec<_>>(),
            "frozen": {"scale": fx.si.scale, "B_median_ms": med, "B_mean_ms": avg, "within_2pct": within},
            "families": fams.iter().map(|(f, meas, bytes, target, launches)| json!({"family": f,
                "launches": launches, "target_us_per_launch": target, "measured_cold_us_per_launch": meas,
                "weight_bytes_per_launch": bytes})).collect::<Vec<_>>(),
            "fixture": fixture_json(&fx.nodes, &fx.si, &facts),
            "standins_file": frozen_path.display().to_string()}));
    }
    Ok((
        json!({"schema": "halo0a-v1", "mode": "calibrate", "arch": ARCH, "serve_gap_us": serve_gap,
            "stand_in_cost": {"c0_us": c0, "c1_us_per_row_equivalent": c1, "points": pts},
            "binary_sha256": binary_sha(), "head": std::env::var("HALO0A_HEAD").ok(),
            "ctx": ctxs, "pass": ok}),
        ok,
    ))
}
