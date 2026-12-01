// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! CPU mode: no GPU. Receipts admitted, fixture built per context, every program authored and planned for both
//! owned variants, the node status table and the D admissibility evidence printed.

use std::collections::BTreeMap;

use railgun::kernel::FactStatus;
use railgun::plan::{plan_gfx1151_kill_sizing, plan_gfx1151_pm_twins};
use railgun::Binding;
use serde_json::{json, Value};

use crate::device::author_program;
use crate::fixture::*;
use crate::oracle::guard_controls;
use crate::timing::*;
use crate::util::*;

pub fn cpu_mode(data: &Data) -> Result<(Value, bool), String> {
    let facts = facts_cpu(data)?;
    let launchers = launcher_map(data)?;
    let seed = env_usize("HALO0A_SEED", 1) as u64;
    let mut ok = true;
    let mut ctxs = Vec::new();
    // D admissibility: every executed symbol must be a railgun-cert Proven object: every memory access is an
    // A1-resolved base plus an offset that is not derived from loaded data, so no stale or garbage word can
    // move an access outside the declared extents (no sealed table, no loaded index, no witness).
    let mut d_blockers: Vec<String> = Vec::new();
    for ctx in parse_ctxs() {
        let si = load_frozen_standins(data, ctx).or_else(|_| {
            // before calibration: a provisional table from the family trace of the ledger directory
            let base = data.standin_base()?;
            let tp = std::env::var("HALO0A_TRACE_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| data.dir.clone())
                .join(format!("family_trace-ctx{ctx}.json"));
            let tv: Value = serde_json::from_str(
                &std::fs::read_to_string(&tp).map_err(|e| format!("{}: {e}", tp.display()))?,
            )
            .map_err(|e| e.to_string())?;
            Ok::<_, String>(StandInCfg {
                base: StandInBaseCfg {
                    symbol: base.symbol,
                    rows_per_block: base.rows_per_block,
                    block: base.block,
                    k: base.k,
                },
                c0_us: 3.0,
                c1_us_per_row: 0.004,
                scale: 1.0,
                targets: Targets::from_json(&tv)?,
            })
        })?;
        let fx = load_ctx(data, &facts, &launchers, ctx, si)?;
        let full = fx.nodes.len();
        let ledger_syms: BTreeMap<String, usize> = census_counts(&fx.nodes);
        let mut cells = Vec::new();
        for n in parse_sizes(full) {
            let nodes = select(&fx.nodes, n)?;
            let lay = build_layout(nodes, &facts, &fx.meta, &fx.si, seed);
            let mut at = 0x7000_0000_0000u64;
            let bases: Bases = lay
                .specs
                .iter()
                .map(|s| {
                    let b = at;
                    at += (s.bytes as u64 + 2 * GUARD as u64).div_ceil(1 << 20) * (1 << 20)
                        + (1 << 20);
                    b + GUARD as u64
                })
                .collect();
            let ranges: Vec<(u64, u64)> = bases
                .iter()
                .zip(&lay.specs)
                .map(|(b, s)| (*b, s.bytes as u64))
                .collect();
            let probe = |a: u64| -> Result<Binding, String> {
                ranges
                    .iter()
                    .find(|(b, l)| a >= *b && a < *b + *l)
                    .map(|(b, l)| Binding {
                        base: *b,
                        bytes: *l,
                    })
                    .ok_or_else(|| format!("{a:#x} is in no fake allocation"))
            };
            let fin = finals(nodes, &lay, &bases, &facts);
            let records = launch_records(&fin, &facts, &probe);
            let program = author_program(&records)?;
            let strict = plan_gfx1151_pm_twins(&program)?;
            let kill = plan_gfx1151_kill_sizing(&program)?;
            let internal = |p: &railgun::plan::Pm4Plan| {
                p.boundaries
                    .iter()
                    .skip(1)
                    .filter(|b| b.visibility.wait_idle)
                    .count()
            };
            let (n_strict, n_kill) = (internal(&strict), internal(&kill));
            let guards = guard_controls(&program)?;
            let mut cell_ok = n_strict == n.saturating_sub(1)
                && n_kill == n_strict
                && guards["pass"] == json!(true);
            let mut why = Vec::new();
            if n_strict != n.saturating_sub(1) {
                why.push(format!(
                    "chain n_strict {n_strict} != N-1 {}",
                    n.saturating_sub(1)
                ));
            }
            let kc = kill.counts();
            let sc = strict.counts();
            // no node may need a witness
            for (i, node) in program.nodes.iter().enumerate() {
                if !node.lowering.is_pm4() {
                    cell_ok = false;
                    why.push(format!("node {i} {} not PM4", node.symbol));
                }
            }
            ok &= cell_ok;
            cells.push(json!({"n": n, "n_strict": n_strict, "n_kill_internal": n_kill,
                "strict_counts": {"waits": sc.waits, "inter_node": sc.inter_node, "system": sc.system,
                    "pre_writer": sc.pre_writer, "elided": sc.elided},
                "kill_counts": {"waits": kc.waits, "inter_node": kc.inter_node, "system": kc.system,
                    "pre_writer": kc.pre_writer, "elided": kc.elided},
                "weight_bytes": lay.specs.iter().filter(|s| !s.mutable).map(|s| s.bytes).sum::<usize>(),
                "allocations": lay.specs.len(), "guard_controls": guards, "pass": cell_ok, "why": why}));
        }
        // per-node evidence of the full-depth fixture
        let mut sym_status: BTreeMap<String, (String, usize, String)> = BTreeMap::new();
        for node in &fx.nodes {
            let e = sym_status.entry(node.sym.clone()).or_insert((
                node.status.clone(),
                0,
                String::new(),
            ));
            e.1 += 1;
            if let Some(f) = facts.get(&node.sym) {
                e.2 = f.kref.artifact_sha256.clone();
                if !matches!(f.facts.status, FactStatus::Proven) {
                    d_blockers.push(format!("{} is {}", node.sym, status_name(f)));
                }
            } else {
                d_blockers.push(format!("{} has no certified facts", node.sym));
            }
        }
        ctxs.push(json!({"ctx": ctx, "ledger_launches": full, "census_by_ledger_symbol": ledger_syms,
            "fixture": fixture_json(&fx.nodes, &fx.si, &facts), "cells": cells,
            "executed_symbols": sym_status.iter().map(|(k, v)| (k.clone(),
                json!({"status": v.0, "nodes": v.1, "object_sha256": v.2}))).collect::<serde_json::Map<_, _>>()}));
    }
    d_blockers.sort();
    d_blockers.dedup();
    let d_admissible = d_blockers.is_empty();
    Ok((
        json!({"schema": "halo0a-v1", "mode": "cpu", "arch": ARCH, "ctx": ctxs,
            "d_admissible": d_admissible, "d_blockers": d_blockers,
            "d_admissibility_rule": "every executed kernel is railgun-cert Proven (data-independent addressing: no loaded index, no sealed table, no witness), so 0x380 cannot turn a stale word into an out-of-bounds access",
            "binary_sha256": binary_sha(), "pass": ok}),
        ok,
    ))
}
