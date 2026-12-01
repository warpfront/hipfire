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
//! The ledgers carry no allocation probes: an address inside the recorded decode arena is that allocation and every
//! other pointer is a page-sized allocation of its own (the R1 convention). Sealed-table binding needs the loader's
//! expected tables, which a CPU run does not have, so `author_program` is expected to stop at `seal_and_bind`; the
//! per-node lowering census is unaffected.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hipfire_arch_inkling2::owned_program::{
    author_program, launch_records, DeviceView, ExpectedTable,
};
use railgun::kernel::{self as rk, FactStatus, Lowering, NodeFacts};
use railgun::plan::CacheTable;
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

/// Allocation probing without a device: the recorded decode arena is one allocation; every other pointer is a
/// 4 KiB-page allocation of its own (the R1 convention). There is no device to read a pointer table from.
struct LedgerView {
    arena: (u64, u64),
}

impl DeviceView for LedgerView {
    fn probe(&self, addr: u64) -> Result<Binding, String> {
        let (b, n) = self.arena;
        if addr >= b && addr < b + n {
            return Ok(Binding { base: b, bytes: n });
        }
        Ok(Binding {
            base: addr & !0xfff,
            bytes: 0x1000,
        })
    }
    fn read(&self, _allocation: Binding, _len: usize) -> Result<Vec<u8>, String> {
        Err("census: no device to read a pointer table from".into())
    }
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
/// re-laid-out where it differs (the split route pair). `split` selects the route-row closure: the topk + prod pair
/// (+48 launches) or the fused one-launch guarded object (the wave-read sealed-index rule, same kernarg as the
/// incumbent). The mix rows are STATUS-ONLY: the PM mix family is certified Proven per object by the M1 family gate and
/// is not re-laid-out per shape here, so a mix row becomes one row of the one-row PM twin with a zero 488-byte image.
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
                out.push(Row {
                    symbol: "inkling2_fz_mix_norm_rot_pm_gfx1201".into(),
                    grid: r.grid,
                    block: [32, 1, 1],
                    lds: 0,
                    kernarg: vec![0u8; 488],
                })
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
        let view = LedgerView {
            arena: (
                hex_u64(&meta["arena"]["base"])?,
                meta["arena"]["bytes"].as_u64().ok_or("arena bytes")?,
            ),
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
        let expected: BTreeMap<u64, ExpectedTable> = BTreeMap::new();
        let verdict = match author_program(&records, &table, &view, &expected) {
            Ok(a) => json!({"ok": true, "nodes": a.program.nodes.len()}),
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
