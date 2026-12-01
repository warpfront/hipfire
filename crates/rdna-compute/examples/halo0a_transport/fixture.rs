// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The slice-0a fixture: the real frozen Inkling-2-Mini F16 decode body of one token on exact gfx1151 as the
//! product launches it (the ledger of one eager step), with a certified object at every site the owned
//! lowering can take and one identified, certified work-kernel stand-in at every other site.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use railgun::kernel::{ArgRole, FactStatus, LaunchRecord, NodeFacts};
use railgun::Binding;
use rdna_compute::Gpu;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::util::*;

pub const ARCH: &str = "gfx1151";
/// Slack behind the real arena for the stand-ins' input and output slots.
pub const S_OUT_SLOTS: usize = 16;
pub const S_OUT_SLOT_BYTES: usize = 48 << 10;
pub const S_IN_BYTES: usize = 256 << 10;
pub const GUARD: usize = 256;
pub const GUARD_WORD: u32 = 0xC0DE_F00D;
/// Footprint of a pointer argument no rule covers, capped by what remains of the real allocation.
pub const DEFAULT_NEED: usize = 1 << 20;
pub const MAX_ARG_ALLOC: usize = 1 << 30;

// ───────────────────────────── data bundle ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Launcher {
    /// The typed `kernelParams` funnel (`launch_maybe_blob`).
    Typed,
    /// `launch_blob_recorded` (the mix PM twins' launcher in the product).
    Blob,
}

#[derive(Clone, Debug)]
pub struct ObjEntry {
    pub module: String,
    pub file: String,
    pub sha: String,
    pub receipt: String,
    pub symbols: Vec<String>,
    pub launcher: Launcher,
}

/// Module names for `railgun_register_pinned_object`, whose signature takes `&'static str`. At most one
/// name per bundled object is interned per process (a few dozen bytes in a lab binary that exits after its run).
pub fn static_str(s: &str) -> &'static str {
    static NAMES: std::sync::Mutex<BTreeMap<String, &'static str>> =
        std::sync::Mutex::new(BTreeMap::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(v) = names.get(s) {
        return v;
    }
    let interned: &'static str = Box::leak(s.to_owned().into_boxed_str());
    names.insert(s.to_owned(), interned);
    interned
}

pub struct StandInBase {
    pub symbol: String,
    pub rows_per_block: u32,
    pub block: [u32; 3],
    pub k: usize,
}

pub struct Data {
    pub dir: PathBuf,
    pub manifest: Value,
}

#[derive(Clone, Debug)]
pub struct Ptr {
    pub off: u32,
    pub val: u64,
    pub base: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct LRow {
    pub sym: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub lds: u32,
    pub ka: Vec<u8>,
    pub ptrs: Vec<Ptr>,
}

#[derive(Clone, Debug)]
pub struct Meta {
    pub ctx: usize,
    pub arena_base: u64,
    pub arena_bytes: usize,
    pub stage_off: usize,
    pub stage: Vec<u8>,
    pub logits_off: usize,
    pub logits_bytes: usize,
    /// railgun-cert status of every ledger symbol's object (`proven`, `conditional`, `unknown`), for the report.
    pub site_status: BTreeMap<String, String>,
}

impl Data {
    pub fn open() -> Result<Self, String> {
        let dir = PathBuf::from(std::env::var("HALO0A_DATA").map_err(|_| "HALO0A_DATA unset")?);
        let text = std::fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| format!("manifest.json: {e}"))?;
        let manifest = serde_json::from_str(&text).map_err(|e| format!("manifest.json: {e}"))?;
        Ok(Self { dir, manifest })
    }

    pub fn objects(&self) -> Result<Vec<ObjEntry>, String> {
        let arr = self.manifest["objects"]
            .as_array()
            .ok_or("manifest: no objects")?;
        arr.iter()
            .map(|o| {
                let s = |k: &str| {
                    o[k].as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| format!("manifest object without {k}"))
                };
                Ok(ObjEntry {
                    module: s("module")?,
                    file: s("file")?,
                    sha: s("sha256")?,
                    receipt: s("receipt")?,
                    symbols: o["symbols"]
                        .as_array()
                        .ok_or("manifest object without symbols")?
                        .iter()
                        .map(|x| x.as_str().unwrap_or_default().to_owned())
                        .collect(),
                    launcher: match o["launcher"].as_str().unwrap_or("typed") {
                        "blob" => Launcher::Blob,
                        _ => Launcher::Typed,
                    },
                })
            })
            .collect()
    }

    pub fn standin_base(&self) -> Result<StandInBase, String> {
        let s = &self.manifest["standin"];
        let arr3 = |v: &Value| -> [u32; 3] {
            let a = v.as_array().expect("standin.block");
            [
                a[0].as_u64().unwrap() as u32,
                a[1].as_u64().unwrap() as u32,
                a[2].as_u64().unwrap() as u32,
            ]
        };
        Ok(StandInBase {
            symbol: s["symbol"]
                .as_str()
                .ok_or("manifest: standin.symbol")?
                .to_owned(),
            rows_per_block: s["rows_per_block"]
                .as_u64()
                .ok_or("standin.rows_per_block")? as u32,
            block: arr3(&s["block"]),
            k: s["k"].as_u64().unwrap_or(2304) as usize,
        })
    }

    /// `(object bytes, receipt bytes)` of `spec`, the pin checked against the object's own digest.
    pub fn object(&self, spec: &ObjEntry) -> Result<(Vec<u8>, Vec<u8>), String> {
        let image =
            std::fs::read(self.dir.join(&spec.file)).map_err(|e| format!("{}: {e}", spec.file))?;
        if sha256_hex(&image) != spec.sha {
            return Err(format!(
                "{}: digest {} is not the frozen pin {}",
                spec.file,
                sha256_hex(&image),
                spec.sha
            ));
        }
        let receipt = std::fs::read(self.dir.join(&spec.receipt))
            .map_err(|e| format!("receipt {}: {e}", spec.receipt))?;
        Ok((image, receipt))
    }

    pub fn ledger(&self, ctx: usize) -> Result<Vec<LRow>, String> {
        let path = self.dir.join(format!("ledger-frozen-ctx{ctx}.jsonl"));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let arr3 = |v: &Value| -> [u32; 3] {
            let a = v.as_array().unwrap();
            [
                a[0].as_u64().unwrap() as u32,
                a[1].as_u64().unwrap() as u32,
                a[2].as_u64().unwrap() as u32,
            ]
        };
        let mut rows = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let ptrs = v["ptrs"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|p| Ptr {
                            off: p["off"].as_u64().unwrap() as u32,
                            val: parse_addr(p["val"].as_str().unwrap()),
                            base: parse_addr(p["base"].as_str().unwrap()),
                            bytes: p["bytes"].as_u64().unwrap(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            rows.push(LRow {
                sym: v["k"].as_str().ok_or("ledger row without k")?.to_owned(),
                grid: arr3(&v["g"]),
                block: arr3(&v["b"]),
                lds: v["lds"].as_u64().unwrap_or(0) as u32,
                ka: hex_decode(v["ka"].as_str().ok_or("ledger row without ka")?),
                ptrs,
            });
        }
        Ok(rows)
    }

    pub fn meta(&self, ctx: usize) -> Result<Meta, String> {
        let path = self.dir.join(format!("ledger-meta-ctx{ctx}.json"));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let u = |p: &Value, k: &str| -> Result<u64, String> {
            p[k].as_u64()
                .ok_or_else(|| format!("meta ctx{ctx}: missing {k}"))
        };
        Ok(Meta {
            ctx,
            arena_base: parse_addr(v["arena"]["base"].as_str().ok_or("meta: arena.base")?),
            arena_bytes: u(&v["arena"], "bytes")? as usize,
            stage_off: u(&v["stage"], "offset")? as usize,
            stage: hex_decode(v["stage_hex"].as_str().ok_or("meta: stage_hex")?),
            logits_off: u(&v["logits"], "offset")? as usize,
            logits_bytes: u(&v["logits"], "bytes")? as usize,
            site_status: self.manifest["census_status"]
                .as_object()
                .map(|m| {
                    m.iter()
                        .map(|(k, s)| (k.clone(), s.as_str().unwrap_or("").to_owned()))
                        .collect()
                })
                .unwrap_or_default(),
        })
    }

    /// The decode arena's image after the captured frozen step, when the capture kept one.
    pub fn arena_image(&self, ctx: usize) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(format!("arena-ctx{ctx}.bin"))).ok()
    }
}

// ───────────────────────────── certified objects ─────────────────────────────

pub type FactMap = BTreeMap<String, Arc<NodeFacts>>;

/// Admit every receipt on the CPU (no GPU): the same `PinnedReceipt::admit` + `NodeFacts::from_pinned`
/// `Gpu::railgun_register_pinned_object` runs.
pub fn facts_cpu(data: &Data) -> Result<FactMap, String> {
    let mut m = FactMap::new();
    for spec in data.objects()? {
        let (image, receipt) = data.object(&spec)?;
        let pinned =
            railgun_corpus::PinnedReceipt::admit(&spec.module, ARCH, &image, &spec.sha, &receipt)?;
        for s in &spec.symbols {
            m.insert(s.clone(), Arc::new(NodeFacts::from_pinned(&pinned, s)?));
        }
    }
    Ok(m)
}

/// Register every object on the device; the facts are the ones the executor itself proved.
pub fn register(gpu: &mut Gpu, data: &Data) -> Result<(FactMap, Value), String> {
    let mut m = FactMap::new();
    let mut report = Vec::new();
    for spec in data.objects()? {
        let (image, receipt) = data.object(&spec)?;
        let syms: Vec<&str> = spec.symbols.iter().map(String::as_str).collect();
        let facts = gpu.railgun_register_pinned_object(
            static_str(&spec.module),
            Arc::from(image.as_slice()),
            &spec.sha,
            &receipt,
            &syms,
        )?;
        for (s, f) in spec.symbols.iter().zip(facts) {
            report.push(
                json!({"module": spec.module, "symbol": s, "pinned_sha256": spec.sha,
                "bundle_bytes": image.len(), "receipt_file_sha256": f.kref.receipt_sha256,
                "artifact_sha256": f.kref.artifact_sha256, "kd_sha256": f.kref.kd_sha256,
                "tier": f.kref.tier, "obligations": f.kref.obligations}),
            );
            m.insert(s.clone(), f);
        }
    }
    Ok((m, json!(report)))
}

pub fn status_name(f: &NodeFacts) -> String {
    match &f.facts.status {
        FactStatus::Proven => "proven".to_owned(),
        FactStatus::Unknown(r) => format!("unknown({})", r.len()),
        FactStatus::Conditional(_) => "conditional".to_owned(),
    }
}

// ───────────────────────────── stand-in sizing ─────────────────────────────

/// Per-launch kernel durations of the incumbent (rocprof trace rows), the targets the stand-ins are sized to.
#[derive(Clone, Debug, Default)]
pub struct Targets {
    pub rows: Vec<(String, Option<[u32; 3]>, f64)>,
}

impl Targets {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let arr = v["targets"]
            .as_array()
            .or_else(|| v.as_array())
            .ok_or("targets: expected an array or {targets: [...]}")?;
        let mut rows = Vec::new();
        for r in arr {
            let sym = r["symbol"]
                .as_str()
                .ok_or("target without symbol")?
                .to_owned();
            let grid = r["grid"].as_array().map(|a| {
                [
                    a[0].as_u64().unwrap() as u32,
                    a[1].as_u64().unwrap() as u32,
                    a[2].as_u64().unwrap() as u32,
                ]
            });
            let us = r["us"]
                .as_f64()
                .or_else(|| r["median_us"].as_f64())
                .ok_or("target without us")?;
            rows.push((sym, grid, us));
        }
        Ok(Self { rows })
    }

    pub fn lookup(&self, sym: &str, grid: [u32; 3]) -> Option<f64> {
        self.rows
            .iter()
            .find(|(s, g, _)| s == sym && *g == Some(grid))
            .or_else(|| self.rows.iter().find(|(s, g, _)| s == sym && g.is_none()))
            .map(|(_, _, u)| *u)
    }
}

/// The frozen stand-in table: cost model of the stand-in kernel, global scale, per-family targets.
#[derive(Clone, Debug)]
pub struct StandInCfg {
    pub base: StandInBaseCfg,
    pub c0_us: f64,
    pub c1_us_per_row: f64,
    pub scale: f64,
    pub targets: Targets,
}

#[derive(Clone, Debug)]
pub struct StandInBaseCfg {
    pub symbol: String,
    pub rows_per_block: u32,
    pub block: [u32; 3],
    pub k: usize,
}

impl StandInCfg {
    pub fn to_json(&self) -> Value {
        json!({"symbol": self.base.symbol, "rows_per_block": self.base.rows_per_block, "block": self.base.block,
            "k": self.base.k, "c0_us": self.c0_us, "c1_us_per_row": self.c1_us_per_row, "scale": self.scale,
            "targets": self.targets.rows.iter().map(|(s, g, u)| json!({"symbol": s, "grid": g, "us": u})).collect::<Vec<_>>()})
    }

    pub fn from_json(v: &Value, base: &StandInBase) -> Result<Self, String> {
        Ok(Self {
            base: StandInBaseCfg {
                symbol: base.symbol.clone(),
                rows_per_block: base.rows_per_block,
                block: base.block,
                k: base.k,
            },
            c0_us: v["c0_us"].as_f64().ok_or("standins: c0_us")?,
            c1_us_per_row: v["c1_us_per_row"]
                .as_f64()
                .ok_or("standins: c1_us_per_row")?,
            scale: v["scale"].as_f64().ok_or("standins: scale")?,
            targets: Targets::from_json(v)?,
        })
    }

    pub fn rows_for(&self, target_us: f64) -> usize {
        (((target_us - self.c0_us).max(0.5) / self.c1_us_per_row) * self.scale)
            .round()
            .clamp(64.0, 4_194_304.0) as usize
    }

    /// `(M, K)` of a stand-in doing `rows` rows of the nominal K: up to 8192 rows it is exactly that; beyond,
    /// 8192 rows (the output slot holds 12288 f32) and K grown in steps of 256.
    pub fn shape(&self, rows: usize) -> (usize, usize) {
        if rows <= 8192 {
            return (rows, self.base.k);
        }
        let k = ((rows * self.base.k + 8192 * 128) / (8192 * 256)) * 256;
        (8192, k.clamp(256, 65536))
    }

    pub fn weight_bytes(&self, rows: usize) -> usize {
        let (m, k) = self.shape(rows);
        m * (k / 256) * 136 + 4096
    }
}

// ───────────────────────────── nodes ─────────────────────────────

#[derive(Clone, Debug)]
pub enum PtrRef {
    /// Offset inside the decode arena.
    Arena(u64),
    /// A pointer into a non-arena allocation of the real process. It is mirrored as its own private
    /// allocation (keyed by pointer value) of its packed footprint: `gap` is the distance to the next distinct
    /// pointer into the same real allocation (tensors sit back to back), `remain` what the real allocation
    /// holds behind it.
    Orig {
        val: u64,
        remain: u64,
        gap: u64,
    },
    /// The stand-in's private weights (key = node uid).
    StandW(usize),
    SIn,
    SOut(usize),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub uid: usize,
    /// Symbol the product launched at this site.
    pub census: String,
    /// `Some(family)` when a named Proven stand-in executes in place of the product kernel.
    pub family: Option<String>,
    pub stand_rows: usize,
    pub target_us: f64,
    pub sym: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub lds: u32,
    pub ka: Vec<u8>,
    pub refs: Vec<(u32, PtrRef)>,
    pub launcher: Launcher,
    pub status: String,
}

fn arena_ref(m: &Meta, v: u64) -> Option<u64> {
    (v >= m.arena_base && v < m.arena_base + m.arena_bytes as u64).then(|| v - m.arena_base)
}

/// For every non-arena pointer value of the whole ledger: the distance to the next distinct pointer value
/// into the same real allocation (or to the allocation's end).
fn gap_map(ledger: &[LRow], meta: &Meta) -> BTreeMap<u64, u64> {
    let mut per_base: BTreeMap<u64, (u64, BTreeSet<u64>)> = BTreeMap::new();
    for r in ledger {
        for p in &r.ptrs {
            if arena_ref(meta, p.val).is_some() {
                continue;
            }
            per_base
                .entry(p.base)
                .or_insert_with(|| (p.bytes, BTreeSet::new()))
                .1
                .insert(p.val);
        }
    }
    let mut gaps = BTreeMap::new();
    for (base, (bytes, vals)) in per_base {
        let v: Vec<u64> = vals.into_iter().collect();
        for (i, x) in v.iter().enumerate() {
            let end = v.get(i + 1).copied().unwrap_or(base + bytes);
            gaps.insert(*x, end - x);
        }
    }
    gaps
}

fn refs_of(
    row: &LRow,
    f: &NodeFacts,
    meta: &Meta,
    gaps: &BTreeMap<u64, u64>,
) -> Vec<(u32, PtrRef)> {
    let mut refs = Vec::new();
    for off in f.facts.pointer_offsets() {
        let v = rd_u64(&row.ka, off as usize);
        if v == 0 {
            continue;
        }
        if let Some(o) = arena_ref(meta, v) {
            refs.push((off, PtrRef::Arena(o)));
            continue;
        }
        let probe = row.ptrs.iter().find(|p| p.off == off);
        let remain = probe.map_or(DEFAULT_NEED as u64, |p| {
            (p.base + p.bytes).saturating_sub(v)
        });
        let gap = gaps.get(&v).copied().unwrap_or(remain);
        refs.push((
            off,
            PtrRef::Orig {
                val: v,
                remain,
                gap,
            },
        ));
    }
    refs
}

/// Build the fixture's nodes from one ledger: every Proven certified site is real, every other site is one
/// stand-in of the frozen cost table.
pub fn build_nodes(
    ledger: &[LRow],
    facts: &FactMap,
    launchers: &BTreeMap<String, Launcher>,
    meta: &Meta,
    si: &StandInCfg,
) -> Result<Vec<Node>, String> {
    let gemv = facts
        .get(&si.base.symbol)
        .ok_or("no facts for the stand-in symbol")?;
    if !matches!(gemv.facts.status, FactStatus::Proven) {
        return Err("the stand-in kernel is not Proven".into());
    }
    let offs: Vec<u32> = gemv.facts.pointer_offsets().collect();
    if offs != [0, 8, 16] {
        return Err(format!(
            "stand-in pointer offsets {offs:?}, expected [0, 8, 16]"
        ));
    }
    let gaps = gap_map(ledger, meta);
    let mut nodes = Vec::with_capacity(ledger.len());
    for (uid, r) in ledger.iter().enumerate() {
        let real = facts
            .get(&r.sym)
            .filter(|f| matches!(f.facts.status, FactStatus::Proven));
        if let Some(f) = real {
            nodes.push(Node {
                uid,
                census: r.sym.clone(),
                family: None,
                stand_rows: 0,
                target_us: 0.0,
                sym: r.sym.clone(),
                grid: r.grid,
                block: r.block,
                lds: r.lds,
                ka: r.ka.clone(),
                refs: refs_of(r, f, meta, &gaps),
                launcher: launchers.get(&r.sym).copied().unwrap_or(Launcher::Typed),
                status: status_name(f),
            });
            continue;
        }
        let target = si.targets.lookup(&r.sym, r.grid).ok_or_else(|| {
            format!(
                "site {uid} {} grid {:?}: not a certified Proven site and no per-launch target",
                r.sym, r.grid
            )
        })?;
        let rows = si.rows_for(target);
        let (m, k) = si.shape(rows);
        let mut ka = vec![0u8; 32];
        ka[24..28].copy_from_slice(&(m as i32).to_le_bytes());
        ka[28..32].copy_from_slice(&(k as i32).to_le_bytes());
        let family = format!(
            "{}{}",
            r.sym,
            if r.grid == [1, 1, 1] {
                String::new()
            } else {
                format!("@{}x{}x{}", r.grid[0], r.grid[1], r.grid[2])
            }
        );
        nodes.push(Node {
            uid,
            census: r.sym.clone(),
            family: Some(family),
            stand_rows: rows,
            target_us: target,
            sym: si.base.symbol.clone(),
            grid: [(m as u32).div_ceil(si.base.rows_per_block), 1, 1],
            block: si.base.block,
            lds: 0,
            ka,
            refs: vec![
                (0, PtrRef::StandW(uid)),
                (8, PtrRef::SIn),
                (16, PtrRef::SOut(uid % S_OUT_SLOTS)),
            ],
            launcher: Launcher::Typed,
            status: match (facts.get(&r.sym), meta.site_status.get(&r.sym)) {
                (Some(f), _) => format!("stand-in ({})", status_name(f)),
                (None, Some(s)) => format!("stand-in (railgun-cert {s})"),
                (None, None) => "stand-in (no receipt)".to_owned(),
            },
        });
    }
    Ok(nodes)
}

pub fn census_counts(nodes: &[Node]) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for n in nodes {
        *m.entry(n.census.clone()).or_default() += 1;
    }
    m
}

// ───────────────────────────── allocation layout ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fill {
    F32,
    Pos,
    F16,
    Mq4,
    Signs,
}

#[derive(Clone, Debug)]
pub struct ASpec {
    pub label: String,
    pub bytes: usize,
    pub fill: Fill,
    pub mutable: bool,
    pub uses: usize,
    pub seed: u64,
}

pub struct Layout {
    pub specs: Vec<ASpec>,
    pub by_val: BTreeMap<u64, usize>,
    pub standw: BTreeMap<usize, usize>,
    pub arena_real: usize,
}

pub fn s_in_at(arena_real: usize) -> usize {
    arena_real.div_ceil(256) * 256
}

pub fn s_out_at(arena_real: usize) -> usize {
    s_in_at(arena_real) + S_IN_BYTES
}

pub fn arena_total(arena_real: usize) -> usize {
    s_out_at(arena_real) + S_OUT_SLOTS * S_OUT_SLOT_BYTES
}

fn fill_for(sym: &str, off: u32) -> Fill {
    match (sym, off) {
        ("inkling2_embed_qt44_rows", 8 | 16)
        | ("inkling2_fz_gate_rot_f32", 32 | 40)
        | ("mq_rotate_x", 16 | 24) => Fill::Signs,
        ("inkling2_attn_fa2_merge_pos_gfx11", 0 | 8) => Fill::Pos,
        ("inkling2_fz_gate_rot_f32", 16) | ("rmsnorm_f32", 8) => Fill::Pos,
        (s, 0) if s.starts_with("gemv_mq4g256v2") => Fill::Mq4,
        ("gemm_mw16_set_wmma", 0 | 8) | ("convert_f32_to_f16", 8) => Fill::F16,
        _ => Fill::F32,
    }
}

/// Bytes the kernel can touch behind pointer argument `off` of node `n`: a rule from its launch parameters
/// where one is known (clamped to what the real allocation holds), else the packed gap to the next tensor.
fn need_for(n: &Node, off: u32, remain: u64, gap: u64) -> usize {
    let by_rule = match (n.sym.as_str(), off) {
        (s, 0) if s.starts_with("gemv_mq4g256v2") => {
            let (m, k) = (rd_u32(&n.ka, 24) as usize, rd_u32(&n.ka, 28) as usize);
            Some(m * (k / 256) * 136 + 4096)
        }
        ("gemm_mw16_set_wmma", 0) => {
            let (m, k) = (rd_u32(&n.ka, 24) as usize, rd_u32(&n.ka, 28) as usize);
            Some(m * k * 2 + 4096)
        }
        _ => None,
    };
    let b = by_rule.unwrap_or(gap as usize).min(remain as usize);
    b.clamp(256, MAX_ARG_ALLOC)
}

fn is_store_arg(f: &NodeFacts, off: u32) -> bool {
    f.facts.args.iter().any(|a| {
        a.offset == off
            && matches!(&a.role, ArgRole::Pointer { classes, .. } if classes.iter().any(|c| c.writes()))
    })
}

pub fn build_layout(
    nodes: &[Node],
    facts: &FactMap,
    meta: &Meta,
    si: &StandInCfg,
    seed: u64,
) -> Layout {
    let mut specs = vec![ASpec {
        label: "arena".into(),
        bytes: arena_total(meta.arena_bytes),
        fill: Fill::F32,
        mutable: true,
        uses: 0,
        seed: seed ^ 0xA7E4_A000,
    }];
    let mut by_val: BTreeMap<u64, usize> = BTreeMap::new();
    let mut standw = BTreeMap::new();
    for n in nodes {
        let f = &facts[&n.sym];
        for (off, r) in &n.refs {
            match r {
                PtrRef::Arena(_) | PtrRef::SIn | PtrRef::SOut(_) => specs[0].uses += 1,
                PtrRef::Orig { val, remain, gap } => {
                    let id = *by_val.entry(*val).or_insert_with(|| {
                        specs.push(ASpec {
                            label: format!("{}@{:#x}+{off}", n.sym, val),
                            bytes: 0,
                            fill: fill_for(&n.sym, *off),
                            mutable: false,
                            uses: 0,
                            seed: seed ^ val.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                        });
                        specs.len() - 1
                    });
                    let need = need_for(n, *off, *remain, *gap);
                    let s = &mut specs[id];
                    s.bytes = s.bytes.max(need);
                    s.mutable |= is_store_arg(f, *off);
                    s.uses += 1;
                }
                PtrRef::StandW(uid) => {
                    specs.push(ASpec {
                        label: format!("standin_w[{uid}]"),
                        bytes: si.weight_bytes(n.stand_rows),
                        fill: Fill::Mq4,
                        mutable: false,
                        uses: 1,
                        seed: seed ^ (*uid as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93),
                    });
                    standw.insert(*uid, specs.len() - 1);
                }
            }
        }
    }
    Layout {
        specs,
        by_val,
        standw,
        arena_real: meta.arena_bytes,
    }
}

pub type Bases = Vec<u64>;

pub struct FinalNode {
    pub sym: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub lds: u32,
    pub ka: Vec<u8>,
    pub launcher: Launcher,
    /// Explicit kernel arguments `(offset, size)` for the `kernelParams` launch path.
    pub args: Vec<(u32, u32)>,
}

pub fn finals(nodes: &[Node], lay: &Layout, bases: &Bases, facts: &FactMap) -> Vec<FinalNode> {
    nodes
        .iter()
        .map(|n| {
            let mut ka = n.ka.clone();
            for (off, r) in &n.refs {
                let v = match r {
                    PtrRef::Arena(o) => bases[0] + o,
                    PtrRef::SIn => bases[0] + s_in_at(lay.arena_real) as u64,
                    PtrRef::SOut(s) => {
                        bases[0] + (s_out_at(lay.arena_real) + s * S_OUT_SLOT_BYTES) as u64
                    }
                    PtrRef::Orig { val, .. } => bases[lay.by_val[val]],
                    PtrRef::StandW(u) => bases[lay.standw[u]],
                };
                ka[*off as usize..*off as usize + 8].copy_from_slice(&v.to_le_bytes());
            }
            FinalNode {
                sym: n.sym.clone(),
                grid: n.grid,
                block: n.block,
                lds: n.lds,
                ka,
                launcher: n.launcher,
                args: facts[&n.sym]
                    .facts
                    .args
                    .iter()
                    .map(|a| (a.offset, a.size))
                    .collect(),
            }
        })
        .collect()
}

pub fn launch_records(
    nodes: &[FinalNode],
    facts: &FactMap,
    probe: &dyn Fn(u64) -> Result<Binding, String>,
) -> Vec<LaunchRecord> {
    nodes
        .iter()
        .map(|n| {
            let f = &facts[&n.sym];
            let mut allocations = Vec::new();
            for off in f.facts.pointer_offsets() {
                let v = rd_u64(&n.ka, off as usize);
                if v != 0 {
                    allocations.push((off, probe(v)));
                }
            }
            LaunchRecord {
                symbol: n.sym.clone(),
                grid: n.grid,
                block: n.block,
                dynamic_lds: n.lds,
                kernarg: n.ka.clone(),
                declared: Vec::new(),
                facts: Ok(Arc::clone(f)),
                allocations,
            }
        })
        .collect()
}

// ───────────────────────────── data fills ─────────────────────────────

fn f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

pub fn gen_fill(fill: Fill, seed: u64, len: usize) -> Vec<u8> {
    let mut rng = Rng(seed | 1);
    let mut out = Vec::with_capacity(len + 16);
    match fill {
        Fill::F32 => {
            while out.len() < len {
                out.extend((rng.unit() * 0.5).to_le_bytes());
            }
        }
        Fill::Pos => {
            while out.len() < len {
                out.extend((1.0 + rng.unit() * 0.5).to_le_bytes());
            }
        }
        Fill::Signs => {
            while out.len() < len {
                out.extend(if rng.next() & 1 == 1 { -1.0f32 } else { 1.0f32 }.to_le_bytes());
            }
        }
        Fill::F16 => {
            while out.len() < len {
                out.extend(f16_bits(rng.unit() * 0.1).to_le_bytes());
            }
        }
        Fill::Mq4 => {
            // 136 B group: two (scale, zero) F16 pairs, 128 code bytes.
            while out.len() < len {
                for _ in 0..2 {
                    out.extend(f16_bits(0.05 + 0.03 * rng.unit()).to_le_bytes());
                    out.extend(f16_bits(0.3 * rng.unit()).to_le_bytes());
                }
                for _ in 0..32 {
                    out.extend(rng.next().to_le_bytes());
                }
            }
        }
    }
    out.truncate(len);
    out
}

/// Initial image of allocation `id`: the arena starts from the captured step's arena (when kept) with the
/// stage record in place and zeroed stand-in regions; everything else is seeded data.
pub fn initial_image(lay: &Layout, id: usize, meta: &Meta, arena: Option<&[u8]>) -> Vec<u8> {
    let s = &lay.specs[id];
    let mut data = gen_fill(s.fill, s.seed, s.bytes);
    if id == 0 {
        if let Some(a) = arena {
            let n = a.len().min(meta.arena_bytes);
            data[..n].copy_from_slice(&a[..n]);
        }
        data[meta.stage_off..meta.stage_off + meta.stage.len()].copy_from_slice(&meta.stage);
    }
    data
}

pub fn fixture_json(nodes: &[Node], si: &StandInCfg, facts: &FactMap) -> Value {
    let mut h = Sha256::new();
    let mut fam: BTreeMap<String, (usize, usize, f64, usize)> = BTreeMap::new();
    let mut exec: BTreeMap<String, usize> = BTreeMap::new();
    let mut status: BTreeMap<String, usize> = BTreeMap::new();
    for n in nodes {
        h.update(n.census.as_bytes());
        h.update(n.sym.as_bytes());
        h.update(n.uid.to_le_bytes());
        h.update(
            n.grid
                .iter()
                .flat_map(|g| g.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        h.update(&n.ka[24.min(n.ka.len())..]);
        *status.entry(n.status.clone()).or_default() += 1;
        *exec
            .entry(format!(
                "{}{}",
                n.sym,
                n.family
                    .as_ref()
                    .map_or(String::new(), |f| format!(" [stand-in:{f}]"))
            ))
            .or_default() += 1;
        if let Some(f) = &n.family {
            let e = fam.entry(f.clone()).or_default();
            e.0 += 1;
            e.1 = n.stand_rows;
            e.2 = n.target_us;
            e.3 = si.weight_bytes(n.stand_rows);
        }
    }
    let _ = facts;
    json!({"nodes": nodes.len(), "census_symbols": census_counts(nodes), "executed_symbols": exec,
        "status_counts": status,
        "fixture_sha256": h.finalize().iter().map(|x| format!("{x:02x}")).collect::<String>(),
        "stand_in_scale": si.scale, "stand_in_c0_us": si.c0_us, "stand_in_c1_us_per_row": si.c1_us_per_row,
        "stand_in_families": fam.iter().map(|(k, v)| (k.clone(), json!({"launches": v.0, "rows": v.1,
            "target_us_per_launch": v.2, "weight_bytes_per_launch": v.3,
            "weight_bytes_per_token": v.3 * v.0}))).collect::<serde_json::Map<_, _>>(),
        "stand_in_launches": nodes.iter().filter(|n| n.family.is_some()).count(),
        "real_launches": nodes.iter().filter(|n| n.family.is_none()).count()})
}
