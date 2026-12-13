// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Lab, CPU only: the occurrence census of the real exact-gfx1201 frozen Inkling-2-Mini decode body (the R9700
//! slice-0 screen ledgers) through the owned-program authoring path, with the exact-gfx1201 strict table
//! (`CacheTable::for_arch("gfx1201")`). A port of `halo_owned_census` (gfx1151) to the R9700.
//!
//! Each ledger row becomes the `PlannedKernel` the plan sink would have collected and then runs
//! [`owned_program::launch_records`], [`railgun::kernel::author`] and [`owned_program::author_program`]. Nothing is
//! launched and no device is opened.
//!
//! ```text
//! r9_owned_census census        <data dir> <out.json>   per-family census + the author_program verdict
//! r9_owned_census closed        <data dir> <out.json>   every open family replaced by its closure object, route row
//!                                                       as the fused one-launch object (C = 0 candidate)
//! r9_owned_census closed-split  <data dir> <out.json>   same, route row as the topk + prod pair (+48 launches)
//! r9_owned_census sources       <out dir>               dump the stock hipcc sources the closure objects derive from
//! ```
//!
//! `<data dir>` holds `ledger-frozen-ctx<N>.jsonl`, `ledger-meta-ctx<N>.json` (arena base and bytes), `census.json`
//! (symbol -> module / object sha / extension), `objects/<sha>.<ext>` and `cert/receipts/gfx1201/<sha>.receipt.json`
//! (`railgun-cert coverage` output); the closed modes also read `closure.json`
//! (`[{symbol, module, sha256, image, receipt}]`, absolute paths).
//!
//! A data dir without `tables-ctx<N>.json` (older ledgers, no allocation probes): an address inside the recorded decode
//! arena is that allocation and every other pointer is a page-sized allocation of its own (the R1 convention);
//! sealed-table binding needs the loader's expected tables, so `author_program` stops at `seal_and_bind`.
//!
//! A W9 recapture (`inkling_halo_ledger --registry --tables`, one run per ctx and codec on the live load) adds
//! `tables-ctx<N>.json`: every allocation is a real probe, the loader's own pointer tables are the `expected` map of
//! `author_program`, and a successful authoring is planned (`plan_with_pinned_g4` under the pinned gfx1201 policy, the
//! admission comparator, the product table as is, the strict table) and compared with the replicated Redline tape
//! decisions on the REAL effects (dSystem / dInterNode, the empty boundaries at the body's own K -> V positions), and
//! table-swap plants (two entries of a live table swapped, a table the loader does not own) must be refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hipfire_arch_inkling2::owned_program::{
    author_program, launch_records, DeviceView, ExpectedTable, TableTarget,
};
use railgun::kernel::{self as rk, FactStatus, KernelProgram, LaunchRecord, Lowering, NodeFacts};
use railgun::plan::{plan, CacheTable, RowPolicy, Rung};
use railgun::Binding;
use rdna_compute::plan_sink::{PlannedKernel, PlannedOp};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const ARCH: &str = "gfx1201";

fn hex_u64(v: &Value) -> Result<u64, String> {
    let s = v.as_str().ok_or("expected a hex string")?;
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|e| format!("{s}: {e}"))
}

fn unhex(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn arr3(v: &Value) -> Result<[u32; 3], String> {
    let a = v.as_array().ok_or("expected a 3-array")?;
    let g = |i: usize| a.get(i).and_then(Value::as_u64).map(|x| x as u32);
    Ok([
        g(0).ok_or("grid x")?,
        g(1).ok_or("grid y")?,
        g(2).ok_or("grid z")?,
    ])
}

struct Row {
    symbol: String,
    grid: [u32; 3],
    block: [u32; 3],
    lds: u32,
    kernarg: Vec<u8>,
}

fn read_ledger(path: &Path) -> Result<Vec<Row>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value = serde_json::from_str(l).map_err(|e| e.to_string())?;
            Ok(Row {
                symbol: v["k"].as_str().ok_or("k")?.to_owned(),
                grid: arr3(&v["g"])?,
                block: arr3(&v["b"])?,
                lds: v["lds"].as_u64().unwrap_or(0) as u32,
                kernarg: unhex(v["ka"].as_str().ok_or("ka")?)?,
            })
        })
        .collect()
}

/// Allocation probing without a device. Without `tables-ctx<N>.json` (the older, probe-less ledgers) the recorded
/// decode arena is one allocation and every other pointer is a 4 KiB-page allocation of its own (the R1
/// convention), and there is no table to read. With it (the W9 recapture, `inkling_halo_ledger --tables`) every
/// allocation is a REAL probe taken on the live load (the ledger's resolved kernarg pointers, the loader's table
/// targets, the tables themselves), an address outside all of them is refused, and the live device bytes of every
/// pointer table are served from the capture.
#[derive(Clone)]
struct LedgerView {
    arena: (u64, u64),
    live: bool,
    /// base -> bytes, every probed allocation of the capture.
    allocs: BTreeMap<u64, u64>,
    /// table base -> the live device bytes read at capture.
    tables: BTreeMap<u64, Vec<u8>>,
}

impl DeviceView for LedgerView {
    fn probe(&self, addr: u64) -> Result<Binding, String> {
        let (b, n) = self.arena;
        if addr >= b && addr < b + n {
            return Ok(Binding { base: b, bytes: n });
        }
        if !self.live {
            return Ok(Binding {
                base: addr & !0xfff,
                bytes: 0x1000,
            });
        }
        match self.allocs.range(..=addr).next_back() {
            Some((&base, &bytes)) if addr < base + bytes => Ok(Binding { base, bytes }),
            _ => Err(format!("census: no captured allocation at {addr:#x}")),
        }
    }
    fn read(&self, allocation: Binding, len: usize) -> Result<Vec<u8>, String> {
        let t = self
            .tables
            .get(&allocation.base)
            .ok_or("census: no device to read a pointer table from")?;
        t.get(..len)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| "census: short table read".into())
    }
}

/// The real allocation probes of a recapture: every ledger kernarg pointer the ledger tool resolved (`ptrs`).
fn ledger_allocs(path: &Path) -> Result<BTreeMap<u64, u64>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut m = BTreeMap::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(l).map_err(|e| e.to_string())?;
        for p in v["ptrs"].as_array().into_iter().flatten() {
            m.insert(
                hex_u64(&p["base"])?,
                p["bytes"].as_u64().ok_or("ptrs bytes")?,
            );
        }
    }
    Ok(m)
}

/// The capture's loader tables and target probes (`tables-ctx<N>.json`): the expected tables by base, the
/// allocation probes, and the live table bytes (which the capture verified equal the loader's).
fn load_tables(path: &Path, view: &mut LedgerView) -> Result<BTreeMap<u64, ExpectedTable>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    for p in v["probes"].as_array().ok_or("probes")? {
        let a = p.as_array().ok_or("probe")?;
        let (base, bytes) = (a[1].as_u64().ok_or("base")?, a[2].as_u64().ok_or("bytes")?);
        view.allocs.insert(base, bytes);
    }
    let mut expected = BTreeMap::new();
    for t in v["tables"].as_array().ok_or("tables")? {
        let base = hex_u64(&t["base"])?;
        let bytes = t["bytes"].as_u64().ok_or("table bytes")?;
        view.allocs.insert(base, bytes);
        view.tables
            .insert(base, unhex(t["live"].as_str().ok_or("live")?)?);
        let targets = t["targets"]
            .as_array()
            .ok_or("targets")?
            .iter()
            .map(|x| {
                let a = x.as_array().ok_or("target")?;
                Ok(TableTarget {
                    start: a[0].as_u64().ok_or("start")?,
                    len: a[1].as_u64().ok_or("len")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        expected.insert(
            base,
            ExpectedTable {
                what: t["what"].as_str().ok_or("what")?.to_owned(),
                table: Binding { base, bytes },
                targets,
                bytes: unhex(t["expected"].as_str().ok_or("expected")?)?,
            },
        );
    }
    Ok(expected)
}

fn sha_hex(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

struct Obj {
    module: String,
    image: PathBuf,
    receipt: PathBuf,
}

struct Census {
    /// object sha -> object
    objs: BTreeMap<String, Obj>,
    /// ledger symbol -> object sha (the incumbent frozen body)
    frozen: BTreeMap<String, String>,
    /// closure symbol -> object sha
    closure: BTreeMap<String, String>,
}

impl Census {
    fn open(dir: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(dir.join("census.json")).map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut objs = BTreeMap::new();
        let mut frozen = BTreeMap::new();
        for (sym, n) in v["frozen"].as_object().ok_or("census.json: no frozen")? {
            let sha = n["sha256"].as_str().ok_or("sha256")?.to_owned();
            let ext = n["ext"].as_str().ok_or("ext")?;
            objs.insert(
                sha.clone(),
                Obj {
                    module: n["module"].as_str().ok_or("module")?.to_owned(),
                    image: dir.join(format!("objects/{sha}.{ext}")),
                    receipt: dir.join(format!("cert/receipts/{ARCH}/{sha}.receipt.json")),
                },
            );
            frozen.insert(sym.clone(), sha);
        }
        let mut closure = BTreeMap::new();
        if let Ok(text) = std::fs::read_to_string(dir.join("closure.json")) {
            let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            for c in v.as_array().ok_or("closure.json: not an array")? {
                let sha = c["sha256"].as_str().ok_or("closure sha256")?.to_owned();
                objs.insert(
                    sha.clone(),
                    Obj {
                        module: c["module"].as_str().ok_or("closure module")?.to_owned(),
                        image: PathBuf::from(c["image"].as_str().ok_or("closure image")?),
                        receipt: PathBuf::from(c["receipt"].as_str().ok_or("closure receipt")?),
                    },
                );
                closure.insert(
                    c["symbol"].as_str().ok_or("closure symbol")?.to_owned(),
                    sha,
                );
            }
        }
        Ok(Self {
            objs,
            frozen,
            closure,
        })
    }

    fn sha_of(&self, symbol: &str) -> Result<&String, String> {
        self.closure
            .get(symbol)
            .or_else(|| self.frozen.get(symbol))
            .ok_or_else(|| format!("{symbol}: not in census.json or closure.json"))
    }

    /// The facts of `symbol` of the object `sha`: the same `PinnedReceipt::admit` + `NodeFacts::from_pinned`
    /// the executor runs for a pinned object, from the `railgun-cert` receipt.
    fn facts(&self, sha: &str, symbol: &str) -> Result<Arc<NodeFacts>, String> {
        let o = self
            .objs
            .get(sha)
            .ok_or_else(|| format!("no object {sha}"))?;
        let image = std::fs::read(&o.image).map_err(|e| format!("object {sha}: {e}"))?;
        let receipt = std::fs::read(&o.receipt).map_err(|e| format!("receipt {sha}: {e}"))?;
        let pinned = railgun_corpus::PinnedReceipt::admit(
            &o.module,
            ARCH,
            &image,
            &sha_hex(&image),
            &receipt,
        )?;
        Ok(Arc::new(NodeFacts::from_pinned(&pinned, symbol)?))
    }
}

fn describe(l: &Lowering) -> String {
    match l {
        Lowering::Pm4 => "pm4".into(),
        Lowering::Graph { reason } => format!("graph: {reason}"),
        Lowering::HipDirect { reason } => format!("hip_direct: {reason}"),
        Lowering::Conditional { reason } => format!("conditional: {reason}"),
        Lowering::LabPending { pending } => format!("lab_pending: {pending}"),
    }
}

fn status_of(f: &NodeFacts) -> (String, Vec<String>) {
    match &f.facts.status {
        FactStatus::Proven => ("proven".into(), vec![]),
        FactStatus::Unknown(r) => ("unknown".into(), r.clone()),
        FactStatus::Conditional(c) => (
            "conditional".into(),
            c.tables
                .iter()
                .map(|t| format!("{t:?}"))
                .chain(c.indexed.iter().map(|t| format!("{t:?}")))
                .chain(c.arenas.iter().map(|t| format!("{t:?}")))
                .collect(),
        ),
    }
}

/// The closure of every open family, as a CPU projection: each row keeps its ordinal, grid, block and kernarg bytes
/// where the closure object has the incumbent's kernarg layout (by-value root flattening keeps every byte), and is
/// re-laid-out where it differs (the split route pair, the mix rows). `split` selects the route-row closure: the
/// topk + prod pair (+48 launches) or the fused one-launch guarded object (the wave-read sealed-index rule, same
/// kernarg as the incumbent). A mix row is re-laid-out from its real hipcc call key onto its PM family object
/// ([`mix_pm_row`]).
fn close_rows(rows: &[Row], split: bool) -> Result<Vec<Row>, String> {
    let u64_at = |ka: &[u8], at: usize| -> Result<[u8; 8], String> {
        ka.get(at..at + 8)
            .map(|b| b.try_into().expect("8 bytes"))
            .ok_or_else(|| format!("kernarg shorter than {}", at + 8))
    };
    let i32_at = |ka: &[u8], at: usize| -> Result<i32, String> {
        ka.get(at..at + 4)
            .map(|b| i32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| format!("kernarg shorter than {}", at + 4))
    };
    let mut out = Vec::with_capacity(rows.len() + 48);
    for r in rows {
        let keep = |symbol: &str| Row {
            symbol: symbol.to_owned(),
            grid: r.grid,
            block: r.block,
            lds: r.lds,
            kernarg: r.kernarg.clone(),
        };
        match r.symbol.as_str() {
            "inkling2_attn_fa2_partial_pos_gfx1201" => {
                out.push(keep("inkling2_attn_fa2_partial_pos_flat_gfx1201"))
            }
            "inkling2_attn_fa2_partial_pos_gfx1201_q8" => {
                out.push(keep("inkling2_attn_fa2_partial_pos_flat_gfx1201_q8"))
            }
            "inkling2_fz_attn_post_decode_f32" => {
                out.push(keep("inkling2_fz_attn_post_decode_f32_own_gfx11"))
            }
            "inkling2_fz_gemv_mq4v2_segs" => out.push(keep("inkling2_fz_gemv_mq4v2_segs_flat")),
            "inkling2_control_up_blend_hilo" => {
                out.push(keep("inkling2_control_up_blend_hilo_flat_gfx12"))
            }
            "inkling2_gemm_hilo_f32_r1" => out.push(keep("inkling2_gemm_hilo_f32_r1_flat_gfx12")),
            "inkling2_gemm_hilo_h16_r1" => out.push(keep("inkling2_gemm_hilo_h16_r1_flat_gfx12")),
            "moe_grouped_qt44_a8_sym_gfx1201_nt2r1" => {
                // EXPERT-M1 (product default on exact gfx1201): the same 72-byte kernarg image, grid x * 4 (R1 5.1);
                // K at +52 picks the projection (gate/up 2304, down 1280).
                let symbol = match i32_at(&r.kernarg, 52)? {
                    2304 => "moe_grouped_qt44_a8_sym_m1_gu",
                    1280 => "moe_grouped_qt44_a8_sym_m1_down",
                    k => return Err(format!("expert K={k} is not an M1 shape")),
                };
                out.push(Row {
                    symbol: symbol.into(),
                    grid: [r.grid[0] * 4, r.grid[1], r.grid[2]],
                    block: r.block,
                    lds: r.lds,
                    kernarg: r.kernarg[..72].to_vec(),
                });
            }
            "inkling2_fz_mix_norm_rot_f32" | "inkling2_fz_mix_norm_rot_split_f32" => {
                out.push(mix_pm_row(r)?)
            }
            "inkling2_fz_route_row_f32" if !split => {
                let ka = &r.kernarg;
                let (tk, k) = (i32_at(ka, 116)? as u32, i32_at(ka, 128)? as u32);
                out.push(Row {
                    symbol: "inkling2_fz_route_row_f32_own_gfx11".into(),
                    grid: [(tk * (k / 256)).div_ceil(32), 1, 1],
                    block: [1024, 1, 1],
                    lds: 0,
                    kernarg: ka.clone(),
                });
            }
            "inkling2_fz_route_row_f32" => {
                let ka = &r.kernarg;
                let (ne, tk, k) = (i32_at(ka, 112)?, i32_at(ka, 116)?, i32_at(ka, 128)?);
                let mut topk = Vec::new();
                for at in (0..72).step_by(8) {
                    topk.extend_from_slice(&u64_at(ka, at)?);
                }
                for at in [112usize, 116, 120, 124, 132, 136] {
                    topk.extend_from_slice(&ka[at..at + 4]);
                }
                topk.resize(96, 0);
                let mut prod = Vec::new();
                for at in [16usize, 72, 80, 88, 96, 104] {
                    prod.extend_from_slice(&u64_at(ka, at)?);
                }
                for v in [ne, tk, k] {
                    prod.extend_from_slice(&v.to_le_bytes());
                }
                prod.resize(64, 0);
                out.push(Row {
                    symbol: "inkling2_fz_route_topk_own_gfx11".into(),
                    grid: [1, 1, 1],
                    block: [1024, 1, 1],
                    lds: 0,
                    kernarg: topk,
                });
                out.push(Row {
                    symbol: "inkling2_fz_route_prod_own_gfx11".into(),
                    grid: [(tk * (k / 256)) as u32, 1, 1],
                    block: [32, 1, 1],
                    lds: 0,
                    kernarg: prod,
                });
            }
            _ => out.push(keep(&r.symbol)),
        }
    }
    Ok(out)
}

/// Boundary census of one plan over boundaries `1..N` (the `N - 1` boundaries between launches): empty (no wait, no
/// acquire), `WaitIdle + InterNode`, `WaitIdle + System`, anything else; the positions of the empty and System ones.
fn boundary_census(p: &railgun::plan::Pm4Plan) -> Value {
    let (mut empty, mut inter, mut system, mut other) = (vec![], 0usize, vec![], 0usize);
    let mut edges = 0usize;
    for (j, b) in p.boundaries.iter().enumerate().skip(1) {
        let v = b.visibility;
        edges += b.edges.len();
        if v.is_empty() && !v.pre_writer {
            empty.push(j);
        } else if v.wait_idle && v.acquire == Rung::InterNode {
            inter += 1;
        } else if v.wait_idle && v.acquire == Rung::System {
            system.push(j);
        } else {
            other += 1;
        }
    }
    json!({
        "boundaries": p.boundaries.len().saturating_sub(1),
        "empty": empty.len(),
        "wait_inter_node": inter,
        "system": system.len(),
        "other": other,
        "edges": edges,
        "single_segment": p.is_single_segment(p.boundaries.len()),
        "empty_positions": empty,
        "system_positions": system,
        "head": format!("{:?}", p.boundaries.first().map(|b| b.visibility)),
    })
}

/// `replay.rs` per-boundary decision of the shipped Redline tape (default wait policy `resource`, acquire policy
/// `required-only`), replicated on the REAL effects of the authored program: allocation-wide conflicts with every
/// access since the last wait; the name-keyed pre-dispatch System. Returns (waits, inter-node, system) over
/// boundaries `1..N`.
fn redline_decisions(program: &KernelProgram) -> (usize, usize, usize, Vec<bool>, Vec<u8>) {
    #[derive(Clone, Copy)]
    struct Acc {
        base: u64,
        bytes: u64,
        write: bool,
    }
    let acc: Vec<Vec<Acc>> = program
        .nodes
        .iter()
        .map(|n| {
            let mut m: BTreeMap<u32, Acc> = BTreeMap::new();
            for e in &n.effects {
                let b = program.resources[e.resource.0 as usize];
                let a = m.entry(e.resource.0).or_insert(Acc {
                    base: b.base,
                    bytes: b.bytes,
                    write: false,
                });
                a.write |= e.writes();
            }
            m.into_values().collect()
        })
        .collect();
    let conflicts = |a: &Acc, b: &Acc| {
        a.base < b.base + b.bytes && b.base < a.base + a.bytes && (a.write || b.write)
    };
    let mid = |p: &str, c: &str| {
        let names = [
            "repeat_interleave_qk_f32",
            "rope_partial_halfsplit_f32",
            "rope_partial_halfsplit_f32_headgrid",
            "rope_zero_tail_f32",
        ];
        p.starts_with("gated_delta_net_q8_compact")
            || c.starts_with("gated_delta_net_q8_compact")
            || (p == "fused_silu_mul_mq_rotate" && c.starts_with("gemv_hfq4g256_residual"))
            || p == "mq_rotate_x"
            || names.contains(&p)
            || names.contains(&c)
    };
    let (mut waits, mut inter, mut system) = (0, 0, 0);
    let mut gap = vec![false; program.nodes.len()];
    let mut rung = vec![0u8; program.nodes.len()];
    let mut frontier: Vec<Acc> = acc.first().cloned().unwrap_or_default();
    for j in 1..program.nodes.len() {
        let (p, c) = (&program.nodes[j - 1].symbol, &program.nodes[j].symbol);
        let independent = !frontier
            .iter()
            .any(|l| acc[j].iter().any(|r| conflicts(l, r)));
        let pre = c == "mq_rotate_x" || c == "fused_silu_mul_mq_rotate";
        let wait = pre || !independent;
        let acquire = !independent || mid(p, c);
        if !independent {
            frontier.clear();
        }
        frontier.extend_from_slice(&acc[j]);
        if wait {
            waits += 1;
        }
        if pre {
            system += 1;
            rung[j] = 2;
        } else if acquire {
            inter += 1;
            rung[j] = 1;
        }
        gap[j] = !wait && !acquire;
    }
    (waits, inter, system, gap, rung)
}

/// The planner census of the authored program under the real gfx1201 tables: the attached plan
/// (`plan_with_pinned_g4`, the policy's own host identity), the receipted `TierD` comparator and the strict
/// `UnreceiptedSystem` plan; the Redline replication; the deltas; and, where the program is the Q8 one, the
/// 48 expected K -> V gaps at the body's own positions.
fn plan_report(program: &KernelProgram) -> Result<Value, String> {
    use railgun::plan::{Hazard, Visibility};
    let bare = CacheTable::for_arch(ARCH).ok_or("no gfx1201 cache table")?;
    let auth = railgun::g4::pinned_gfx1201()?;
    let backing = |_: &Binding| railgun::g4::G4Backing::HipMallocDeviceLocal;
    let (attached, attach) =
        railgun::g4::plan_with_pinned_g4(program, &bare, &auth.probed, &backing);
    let source = format!("railgun/receipts/g4/{ARCH} sha256={}", auth.sha256);
    // As-is: the product table with the pinned receipts attached (R1 base (i): the WarPreWriter row at System).
    let mut asis = bare.clone();
    asis.attach_receipts(&auth.table, &source, 1 << 20)?;
    let asis_plan = plan(program, &asis, RowPolicy::TierD);
    // The admission comparator the attach is equal to: the writer-side row at WaitIdle + InterNode.
    let mut cmp = bare.clone();
    for row in &mut cmp.rows {
        if row.hazard == Hazard::WarPreWriter {
            row.visibility = Visibility {
                wait_idle: true,
                acquire: Rung::InterNode,
                pre_writer: true,
            };
        }
    }
    cmp.attach_receipts(&auth.table, &source, 1 << 20)?;
    let tier = plan(program, &cmp, RowPolicy::TierD);
    let strict = plan(program, &bare, RowPolicy::UnreceiptedSystem);
    let (rw, ri, rs, rgap, rrung) = redline_decisions(program);
    // R1 definitions: dSystem = boundaries where the planner demands System and Redline emits none (no System);
    // dInterNode = boundaries where the planner demands InterNode and Redline emits no acquire.
    let deltas = |p: &railgun::plan::Pm4Plan| {
        let (mut ds, mut di, mut weaker) = (0usize, 0usize, vec![]);
        for (j, b) in p.boundaries.iter().enumerate().skip(1) {
            let r = rrung[j];
            match b.visibility.acquire {
                Rung::System if r != 2 => ds += 1,
                Rung::InterNode if r == 0 => di += 1,
                _ => {}
            }
            if (b.visibility.acquire as u8) < r {
                weaker.push(j);
            }
        }
        json!({"system": ds, "inter_node": di, "planner_below_redline_rung_at": weaker})
    };
    // The expected gaps of the Q8 body: the V writer of every K -> V pair of the KV writes, at the position the body
    // itself holds (independent of the planner).
    let syms: Vec<&str> = program.nodes.iter().map(|n| n.symbol.as_str()).collect();
    let writers = ["kv_cache_write_q8_0", "kv_cache_write_q8_0_ring"];
    let expected_gaps: Vec<usize> = (1..syms.len())
        .filter(|&j| writers.contains(&syms[j]) && syms[j - 1] == syms[j])
        .collect();
    let tier_c = boundary_census(&tier);
    let planned_gaps: Vec<usize> =
        serde_json::from_value(tier_c["empty_positions"].clone()).map_err(|e| e.to_string())?;
    let redline_gaps: Vec<usize> = (1..syms.len()).filter(|&j| rgap[j]).collect();
    // The boundary at every System site Redline emits: the planner's visibility and edge hazards there.
    let at_system: Vec<Value> = (1..syms.len())
        .filter(|&j| rrung[j] == 2)
        .map(|j| {
            let b = &tier.boundaries[j];
            json!({"j": j, "symbol": syms[j], "planner": format!("{:?}", b.visibility),
                   "edges": b.edges.iter().map(|e| format!("{:?}", e.hazard)).collect::<Vec<_>>()})
        })
        .collect();
    let same = attach.is_ok()
        && attached.boundaries.len() == tier.boundaries.len()
        && attached
            .boundaries
            .iter()
            .zip(&tier.boundaries)
            .all(|(a, b)| a.visibility == b.visibility && a.split == b.split);
    // The mixed-profile digest of the candidate (= comparator, boundary by boundary) and the disjointness the
    // predicate also requires, so a refused Q8 attach names its cause (an unpinned digest, or overlapping bindings).
    let disjoint = {
        let mut r: Vec<(u64, u64, usize)> = program
            .resources
            .iter()
            .enumerate()
            .map(|(i, b)| (b.base, b.base.saturating_add(b.bytes), i))
            .collect();
        r.sort_unstable();
        let bad: Vec<(usize, usize)> = r
            .windows(2)
            .filter(|w| w[1].0 < w[0].1)
            .map(|w| (w[0].2, w[1].2))
            .collect();
        let empty = program.resources.iter().filter(|b| b.bytes == 0).count();
        json!({"overlapping_pairs": bad.len(), "first_overlaps": bad.iter().take(6).collect::<Vec<_>>(), "empty_bindings": empty})
    };
    let mixed_digest = match railgun::g4::mixed_profile_digest(program, &tier) {
        Ok(d) => json!({"digest": d}),
        Err(e) => json!({"error": e}),
    };
    // The plan the exact-gfx1201 owned host serves: the comparator (= the attached plan where the attach holds)
    // with the head obligation applied by the product function the host's admission uses.
    let served = {
        use hipfire_arch_inkling2::railgun_decode::served_plan_census;
        use railgun::parity::{apply_head_obligation, check_head_obligation};
        let mut p = tier.clone();
        let sites = apply_head_obligation(program, &mut p);
        let c = served_plan_census(&p);
        json!({"head_sites": sites, "check": check_head_obligation(program, &p).map(|_| true),
               "internal": c.internal, "empty": c.empty_positions.len(),
               "inter_node": c.inter_node, "system_positions": c.system_positions, "other": c.other})
    };
    Ok(json!({
        "attach": match &attach { Ok(a) => json!({"ok": true, "rows": a.rows, "domain_resources": a.domain_resources}),
                                  Err(e) => json!({"ok": false, "error": e}) },
        "attached": boundary_census(&attached),
        "comparator": tier_c,
        "attached_equals_comparator": same,
        "bindings": disjoint,
        "mixed_profile": mixed_digest,
        "served_with_head_obligation": served,
        "as_is_product_table": boundary_census(&asis_plan),
        "strict": boundary_census(&strict),
        "redline": {"waits": rw, "inter_node": ri, "system": rs, "gaps": redline_gaps.len(), "gap_positions": redline_gaps},
        "delta_comparator_vs_redline": deltas(&tier),
        "delta_as_is_vs_redline": deltas(&asis_plan),
        "planner_at_redline_system_sites": at_system,
        "expected_gap_positions": expected_gaps,
        "gaps_at_the_bodys_own_positions": planned_gaps == expected_gaps,
        "redline_gaps_equal_planned": planned_gaps == redline_gaps,
    }))
}

/// Table-swap plants: for every table kind of layer 0, two entries of the LIVE table swapped; `author_program`
/// must refuse each. A forgotten (foreign) table - one expected table removed - must refuse too.
fn swap_plants(
    records: &[LaunchRecord],
    table: &CacheTable,
    view: &LedgerView,
    expected: &BTreeMap<u64, ExpectedTable>,
) -> Value {
    let mut out = Vec::new();
    if !view.live {
        return json!("no live tables");
    }
    for (base, et) in expected {
        if !et.what.starts_with("layer 0 ") {
            continue;
        }
        let mut v = view.clone();
        let t = v.tables.get_mut(base).expect("table bytes");
        let (a, b) = (t[0..8].to_vec(), t[8..16].to_vec());
        t[0..8].copy_from_slice(&b);
        t[8..16].copy_from_slice(&a);
        let r = author_program(records, table, &v, expected);
        out.push(json!({"plant": format!("swap entries 0,1 of {}", et.what),
                        "refused": r.is_err(), "error": r.err()}));
        let mut fewer = expected.clone();
        fewer.remove(base);
        let r = author_program(records, table, view, &fewer);
        out.push(
            json!({"plant": format!("table not owned by the loader: {}", et.what),
                        "refused": r.is_err(), "error": r.err()}),
        );
    }
    Value::Array(out)
}

fn census(dir: &Path, out: &Path, closed: Option<bool>) -> Result<(), String> {
    let data = Census::open(dir)?;
    let mut report = serde_json::Map::new();
    for ctx in [128usize, 2048] {
        let mut rows = read_ledger(&dir.join(format!("ledger-frozen-ctx{ctx}.jsonl")))?;
        if let Some(split) = closed {
            rows = close_rows(&rows, split)?;
        }
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("ledger-meta-ctx{ctx}.json")))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let mut view = LedgerView {
            arena: (
                hex_u64(&meta["arena"]["base"])?,
                meta["arena"]["bytes"].as_u64().ok_or("arena bytes")?,
            ),
            live: false,
            allocs: BTreeMap::new(),
            tables: BTreeMap::new(),
        };
        let tables_path = dir.join(format!("tables-ctx{ctx}.json"));
        let expected: BTreeMap<u64, ExpectedTable> = if tables_path.exists() {
            view.live = true;
            view.allocs = ledger_allocs(&dir.join(format!("ledger-frozen-ctx{ctx}.jsonl")))?;
            load_tables(&tables_path, &mut view)?
        } else {
            BTreeMap::new()
        };

        // The collected body: one PlannedKernel per ledger row, in launch order.
        let ops: Vec<PlannedOp> = rows
            .iter()
            .map(|r| {
                let sha = data.sha_of(&r.symbol)?;
                let module = &data.objs[sha].module;
                let digest: [u8; 32] = unhex(sha)?
                    .try_into()
                    .map_err(|_| "object sha is not 32 bytes".to_string())?;
                Ok(PlannedOp::Kernel(PlannedKernel {
                    module: module.clone(),
                    symbol: r.symbol.clone(),
                    code_object_digest: digest,
                    grid: r.grid,
                    block: r.block,
                    dynamic_lds: r.lds,
                    kernarg: r.kernarg.clone(),
                    patches: Vec::new(),
                    label: "",
                }))
            })
            .collect::<Result<_, String>>()?;
        let probe = |addr: u64| view.probe(addr);
        let mut facts =
            |sha: &str, symbol: &str| -> Result<Arc<NodeFacts>, String> { data.facts(sha, symbol) };
        let records = launch_records(&ops, &mut facts, &probe)?;

        // Authoring without the refusal (railgun::kernel::author keeps a non-PM4 node as its lowering).
        let program = rk::author(ARCH, &records);
        let sealed: BTreeSet<usize> = program.sealed_table_nodes().into_iter().collect();

        // The owned program's own gate over the very same records: the first refusal, verbatim.
        let table = CacheTable::for_arch(ARCH).ok_or("no gfx1201 cache table")?;
        let verdict = match author_program(&records, &table, &view, &expected) {
            Ok(a) => {
                let mut v = json!({
                    "ok": true,
                    "nodes": a.program.nodes.len(),
                    "discharged": a.discharged.len(),
                    "table_bases": a.table_bases.len(),
                    "order_token": a.order_token.is_some(),
                });
                v["plan"] = plan_report(&a.program)?;
                v["table_swap_plants"] = swap_plants(&records, &table, &view, &expected);
                v
            }
            Err(e) => json!({"ok": false, "error": e}),
        };

        #[derive(Default)]
        struct Fam {
            n: usize,
            first: usize,
            status: String,
            rules: Vec<String>,
            lowering: BTreeSet<String>,
            tier: BTreeSet<String>,
            explicit: u32,
            segment: u32,
            kernarg: BTreeSet<usize>,
            grids: BTreeSet<[u32; 3]>,
            blocks: BTreeSet<[u32; 3]>,
            lds: BTreeSet<u32>,
            sealed: usize,
            ptr_args: usize,
            diff: String,
            guard_flag: bool,
        }
        let mut fams: BTreeMap<String, Fam> = BTreeMap::new();
        for (i, (rec, node)) in records.iter().zip(&program.nodes).enumerate() {
            let f = fams.entry(rec.symbol.clone()).or_default();
            if f.n == 0 {
                f.first = i;
            }
            f.n += 1;
            if let Ok(nf) = &rec.facts {
                let (st, rules) = status_of(nf);
                f.status = st;
                f.rules = rules;
                f.tier.insert(nf.kref.tier.clone());
                f.explicit = nf.facts.explicit_bytes;
                f.segment = nf.facts.segment_bytes;
                f.ptr_args = nf.facts.pointer_offsets().count();
                f.diff = nf.facts.differential.clone();
                f.guard_flag = nf.facts.guard_flag.is_some();
            }
            f.lowering.insert(describe(&node.lowering));
            f.kernarg.insert(rec.kernarg.len());
            f.grids.insert(rec.grid);
            f.blocks.insert(rec.block);
            f.lds.insert(rec.dynamic_lds);
            if sealed.contains(&i) {
                f.sealed += 1;
            }
        }
        let fam_json: Vec<Value> = fams
            .iter()
            .map(|(sym, f)| {
                json!({
                    "symbol": sym,
                    "occurrences": f.n,
                    "first_ordinal": f.first,
                    "a1_status": f.status,
                    "a1_detail": f.rules,
                    "lowering": f.lowering,
                    "tier": f.tier,
                    "kernarg_explicit": f.explicit,
                    "kernarg_segment": f.segment,
                    "launched_kernarg_bytes": f.kernarg,
                    "pointer_args": f.ptr_args,
                    "grids": f.grids.iter().map(|g| format!("{}x{}x{}", g[0], g[1], g[2])).collect::<Vec<_>>(),
                    "blocks": f.blocks.iter().map(|g| format!("{}x{}x{}", g[0], g[1], g[2])).collect::<Vec<_>>(),
                    "dynamic_lds": f.lds,
                    "sealed_table_nodes": f.sealed,
                    "differential": f.diff,
                    "guard_flag": f.guard_flag,
                })
            })
            .collect();
        let count = |pred: &dyn Fn(&Lowering) -> bool| {
            program.nodes.iter().filter(|n| pred(&n.lowering)).count()
        };
        let pm4 = count(&|l| l.is_pm4());
        let by_status = |name: &str| {
            fams.values()
                .filter(|f| f.status == name)
                .map(|f| f.n)
                .sum::<usize>()
        };
        // Visit structure: the ordered symbol sequence, run-length per visit marker (first row of each
        // `inkling2_fz_conv_res_f32`-free period is not needed; the sequence itself is the receipt).
        let seq: Vec<&str> = records.iter().map(|r| r.symbol.as_str()).collect();
        report.insert(
            format!("ctx{ctx}"),
            json!({
                "launches": records.len(),
                "symbols": fams.len(),
                "node_lowering_pm4": pm4,
                "occurrences_by_a1_status": {
                    "proven": by_status("proven"),
                    "conditional": by_status("conditional"),
                    "unknown": by_status("unknown"),
                },
                "sealed_table_nodes": sealed.len(),
                "author_program": verdict,
                "families": fam_json,
                "sequence_sha256": sha_hex(seq.join("\n").as_bytes()),
                "sequence": seq,
            }),
        );
    }
    std::fs::write(
        out,
        serde_json::to_vec_pretty(&Value::Object(report)).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

fn sources(out: &Path) -> Result<(), String> {
    use rdna_compute::{
        inkling2_attention as at, inkling2_fuse_post as fp, inkling2_fuse_row as fr,
    };
    use rdna_compute::{inkling2_hilo as hl, moe_grouped_qt44_iu4 as mo};
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let all: [(&str, &str); 10] = [
        (
            "attn_partial_pos_gfx1201",
            at::INKLING2_ATTN_FA2_POS_HIP_SRC,
        ),
        (
            "attn_partial_pos_gfx1201_q8",
            at::INKLING2_ATTN_FA2_POS_Q8_HIP_SRC,
        ),
        ("post_own", fp::INKLING2_FUSE_POST_OWN_HIP_SRC),
        ("post_stock", fp::INKLING2_FUSE_POST_HIP_SRC),
        ("route_own", fr::INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC),
        ("fuse_row_stock", fr::INKLING2_FUSE_ROW_HIP_SRC),
        ("hilo_gfx12_stock", hl::INKLING2_HILO_HIP_SRC),
        ("expert_nt2r1_stock", mo::A8_SRC),
        ("expert_m1", mo::expert_m1::SRC),
        ("hilo_sink_own_gfx11", hl::INKLING2_HILO_SINK_GFX11_HIP_SRC),
    ];
    for (name, src) in all {
        std::fs::write(out.join(format!("{name}.hip")), src).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["census", dir, out] => census(Path::new(dir), Path::new(out), None),
        ["closed", dir, out] => census(Path::new(dir), Path::new(out), Some(false)),
        ["closed-split", dir, out] => census(Path::new(dir), Path::new(out), Some(true)),
        ["sources", out] => sources(Path::new(out)),
        _ => Err(
            "usage: r9_owned_census census|closed|closed-split <data dir> <out.json> | sources <out dir>"
                .into(),
        ),
    };
    if let Err(e) = r {
        eprintln!("r9_owned_census: {e}");
        std::process::exit(1);
    }
}

/// hipcc `inkling2_fz_mix_norm_rot` kernarg (1632 B, `inkling2_fuse.rs` push order): 6 state pointers, `n_states`
/// i32 at 48, query pointer at 56, then 4 query rows from 64 of `{raw ptr, raw ld u64, n_targets u64, 3 x target}` (384 B),
/// a target being `{gamma ptr, out ptr, out ld u64, eps f32, 0 i32, n_rots u64, 5 AWQ-sign ptrs, 5 x ptrs}` (120 B),
/// then `signs1`, `signs2`, `rows`, `n`, `1/sqrt(n)`, `mix_eps`.
const MIX_ROW0: usize = 64;
const MIX_ROW: usize = 384;
const MIX_TGT0: usize = 24;
const MIX_TGT: usize = 120;
const MIX_TAIL: usize = MIX_ROW0 + 4 * MIX_ROW;

/// One hipcc mix launch re-laid-out onto its PM family object: the shape code is read from the real call (rows
/// present, raw / gamma / out presence, rotation counts), the object is the exact-gfx1201 PM twin of that shape
/// (`inkling2_fz_mix_norm_rot_f32_pm_<code>_gfx1201`), and the kernarg is the object's explicit-pointer image in the
/// layout of `peacemaker_isa::kernels::inkling2_mix::Shape::layout` (`KA_*`, only present operands occupy bytes), grid
/// `[1, query rows, z]`, 256 threads. A call outside one row / n = 2304 is an error, as at the typed launcher.
fn mix_pm_row(r: &Row) -> Result<Row, String> {
    let ka = &r.kernarg;
    if ka.len() != MIX_TAIL + 32 {
        return Err(format!(
            "mix kernarg is {} B, not {}",
            ka.len(),
            MIX_TAIL + 32
        ));
    }
    let u32_at = |at: usize| u32::from_le_bytes(ka[at..at + 4].try_into().expect("4 bytes"));
    let u64_at = |at: usize| u64::from_le_bytes(ka[at..at + 8].try_into().expect("8 bytes"));
    let (rows, n) = (u32_at(MIX_TAIL + 16), u32_at(MIX_TAIL + 20));
    if r.grid[0] != 1 || rows != 1 || n != 2304 {
        return Err(format!(
            "mix call rows {rows} n {n} grid {:?} is outside the certified domain",
            r.grid
        ));
    }
    let qr = r.grid[1] as usize;
    if qr == 0 || qr > 4 {
        return Err(format!("mix query rows {qr}"));
    }
    let (z, nstates) = (r.grid[2], u32_at(48));
    // Static layout allocator (`Alloc` of the shape module): rows start at 96.
    let mut at = 96usize;
    let mut take = |size: usize, align: usize| {
        at = at.div_ceil(align) * align;
        let o = at;
        at += size;
        o
    };
    let mut img = vec![0u8; 512];
    let mut code = Vec::new();
    for q in 0..qr {
        let row = MIX_ROW0 + q * MIX_ROW;
        let raw = u64_at(row);
        let nt = u64_at(row + 16) as usize;
        if nt > 3 {
            return Err(format!("mix row {q}: {nt} targets"));
        }
        let mut tok = String::new();
        if raw != 0 {
            tok.push('R');
            let o = take(8, 8);
            img[o..o + 8].copy_from_slice(&raw.to_le_bytes());
        }
        // The raw ld slot follows the row's targets in the layout; it is filled after them.
        for t in 0..nt {
            let tg = row + MIX_TGT0 + t * MIX_TGT;
            let (gamma, out, nrot) = (u64_at(tg), u64_at(tg + 8), u64_at(tg + 32) as usize);
            if nrot > 5 {
                return Err(format!("mix row {q} target {t}: {nrot} rotations"));
            }
            tok.push(if gamma != 0 { 'g' } else { 'n' });
            tok.push(if out != 0 { 'o' } else { 'x' });
            tok.push((b'0' + nrot as u8) as char);
            if gamma != 0 {
                let o = take(8, 8);
                img[o..o + 8].copy_from_slice(&gamma.to_le_bytes());
            }
            if out != 0 {
                let o = take(8, 8);
                img[o..o + 8].copy_from_slice(&out.to_le_bytes());
            }
            let awq: Vec<usize> = (0..nrot).map(|_| take(8, 8)).collect();
            let rot: Vec<usize> = (0..nrot).map(|_| take(8, 8)).collect();
            for i in 0..nrot {
                img[awq[i]..awq[i] + 8].copy_from_slice(&u64_at(tg + 40 + 8 * i).to_le_bytes());
                img[rot[i]..rot[i] + 8].copy_from_slice(&u64_at(tg + 80 + 8 * i).to_le_bytes());
            }
            if out != 0 {
                let o = take(4, 4);
                img[o..o + 4].copy_from_slice(&(u64_at(tg + 16) as u32).to_le_bytes());
            }
            let o = take(4, 4);
            img[o..o + 4].copy_from_slice(&ka[tg + 24..tg + 28]);
        }
        if raw != 0 {
            let o = take(4, 4);
            img[o..o + 4].copy_from_slice(&(u64_at(row + 8) as u32).to_le_bytes());
        }
        code.push(if tok.is_empty() { "e".to_owned() } else { tok });
    }
    let segment = at.div_ceil(8) * 8;
    if segment > 512 {
        return Err(format!("mix image {segment} B exceeds the kernarg limit"));
    }
    img[..48].copy_from_slice(&ka[..48]);
    img[48..52].copy_from_slice(&nstates.to_le_bytes());
    img[52..56].copy_from_slice(&z.to_le_bytes());
    img[56..64].copy_from_slice(&ka[56..64]);
    img[64..72].copy_from_slice(&ka[MIX_TAIL..MIX_TAIL + 8]);
    img[72..80].copy_from_slice(&ka[MIX_TAIL + 8..MIX_TAIL + 16]);
    img[80..84].copy_from_slice(&1u32.to_le_bytes());
    img[84..88].copy_from_slice(&2304u32.to_le_bytes());
    img[88..92].copy_from_slice(&(1.0f32 / 2304.0f32.sqrt()).to_bits().to_le_bytes());
    img[92..96].copy_from_slice(&ka[MIX_TAIL + 28..MIX_TAIL + 32]);
    img.truncate(segment);
    Ok(Row {
        symbol: format!("inkling2_fz_mix_norm_rot_f32_pm_{}_gfx1201", code.join("_")),
        grid: [1, qr as u32, z],
        block: [256, 1, 1],
        lds: 0,
        kernarg: img,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put64(ka: &mut [u8], at: usize, v: u64) {
        ka[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// A hipcc `go3` call (one query row, one gamma + out target with 3 rotations) lands on the `go3` twin with the
    /// explicit-pointer image of `Shape::layout` (gamma 96, out 104, AWQ 112.., rot 136.., out ld 160, eps 164).
    #[test]
    fn a_go3_call_is_laid_out_on_the_go3_twin() {
        let mut ka = vec![0u8; MIX_TAIL + 32];
        put64(&mut ka, 0, 0x1000);
        ka[48..52].copy_from_slice(&1u32.to_le_bytes());
        put64(&mut ka, 56, 0x2000);
        let row = MIX_ROW0;
        put64(&mut ka, row + 16, 1);
        let tg = row + MIX_TGT0;
        put64(&mut ka, tg, 0x3000);
        put64(&mut ka, tg + 8, 0x4000);
        put64(&mut ka, tg + 16, 2304);
        ka[tg + 24..tg + 28].copy_from_slice(&1e-6f32.to_le_bytes());
        put64(&mut ka, tg + 32, 3);
        for i in 0..3 {
            put64(&mut ka, tg + 40 + 8 * i, 0x5000 + i as u64);
            put64(&mut ka, tg + 80 + 8 * i, 0x6000 + i as u64);
        }
        put64(&mut ka, MIX_TAIL, 0x7000);
        put64(&mut ka, MIX_TAIL + 8, 0x7100);
        ka[MIX_TAIL + 16..MIX_TAIL + 20].copy_from_slice(&1u32.to_le_bytes());
        ka[MIX_TAIL + 20..MIX_TAIL + 24].copy_from_slice(&2304u32.to_le_bytes());
        ka[MIX_TAIL + 28..MIX_TAIL + 32].copy_from_slice(&1e-5f32.to_le_bytes());
        let r = Row {
            symbol: "inkling2_fz_mix_norm_rot_f32".into(),
            grid: [1, 1, 2],
            block: [256, 1, 1],
            lds: 0,
            kernarg: ka,
        };
        let m = mix_pm_row(&r).unwrap();
        assert_eq!(m.symbol, "inkling2_fz_mix_norm_rot_f32_pm_go3_gfx1201");
        assert_eq!((m.grid, m.block), ([1, 1, 2], [256, 1, 1]));
        let k = &m.kernarg;
        assert_eq!(k.len(), 168);
        let at64 = |o: usize| u64::from_le_bytes(k[o..o + 8].try_into().unwrap());
        assert_eq!(at64(0), 0x1000);
        assert_eq!(u32::from_le_bytes(k[48..52].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(k[52..56].try_into().unwrap()), 2);
        assert_eq!((at64(56), at64(64), at64(72)), (0x2000, 0x7000, 0x7100));
        assert_eq!((at64(96), at64(104)), (0x3000, 0x4000));
        assert_eq!((at64(112), at64(136)), (0x5000, 0x6000));
        assert_eq!(u32::from_le_bytes(k[160..164].try_into().unwrap()), 2304);
        assert_eq!(&k[164..168], &1e-6f32.to_le_bytes());
        assert_eq!(&k[92..96], &1e-5f32.to_le_bytes());
    }

    #[test]
    fn a_two_row_call_is_refused() {
        let mut ka = vec![0u8; MIX_TAIL + 32];
        ka[MIX_TAIL + 16..MIX_TAIL + 20].copy_from_slice(&2u32.to_le_bytes());
        ka[MIX_TAIL + 20..MIX_TAIL + 24].copy_from_slice(&2304u32.to_le_bytes());
        let r = Row {
            symbol: "inkling2_fz_mix_norm_rot_f32".into(),
            grid: [1, 1, 1],
            block: [256, 1, 1],
            lds: 0,
            kernarg: ka,
        };
        assert!(mix_pm_row(&r).is_err());
    }
}
