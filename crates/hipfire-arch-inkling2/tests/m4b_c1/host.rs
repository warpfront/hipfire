// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! C1 lab host: build, mutate, prepare and run the owned program outside the serving state.
//!
//! The production hook (`DecodeServe::owned_step`, private) runs O for the compared chains. Plants and the
//! sticky-decline test need a different thing: a lab-only COPY of the authored program that is mutated
//! (mechanism (a) of change 6) and then pushed through the real admission (`prepare_owned`: ledger, strict
//! plan, G4 attach, lowering with planguard) and the real transport (`run_admitted`), or a real
//! `OwnedController` over a host that does exactly what the production host does. This module is that
//! host. Nothing here changes product code; every product function it calls is public under `lab`.

use std::collections::BTreeSet;
use std::sync::Arc;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::decode_step::{plan_decode_step_with, DecodeStepKey};
use hipfire_arch_inkling2::gpu::DecodeHealth;
use hipfire_arch_inkling2::owned_program::{
    approved_census, approved_census_on, approved_census_route, build_program, census_of,
    census_of_for, Authored,
};
use hipfire_arch_inkling2::owned_route::{BucketKey, HostPrepared, OwnedHost};
use hipfire_arch_inkling2::railgun_decode::{
    grant_current, prepare_owned, revalidate, run_admitted, AdmittedProgram, DeclineReason,
    DeclineScope, Declined, FailStep, FailureRecord, OwnedBindings, Phase, Prepared, RunOutcome,
};
use railgun::kernel::{Arg, KernelProgram};
use railgun::sealed_table::SealedTableRegistry;
use rdna_compute::owned_subst::{is_halo_owned_object, OwnedArch, OwnedTables, RouteRowMode};
use rdna_compute::{Gpu, GpuTensor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::served::Book;
use crate::{dev_tensors, Owner};

/// The shape facts of one built program that the gate names ("the 8 hilo dyn-tap (M=32, P=2) and the 48
/// sink occurrences are on the compared path").
pub const SINK_SYMBOL: &str = "inkling2_gemm_hilo_f32_r1_own_gfx11";
pub const HILO_DOWN_SYMBOL: &str = "inkling2_hilo_down_pm_gfx1100";
/// The same node family on exact gfx1151: the by-value flattened hilo down + dyn-tap object (the gfx1100 symbol
/// above is the PM twin); the grid triples are the same (8 / 24 / 24).
pub const HALO_HILO_DOWN_SYMBOL: &str = "inkling2_gemm_hilo_f32_r1_flat_gfx11";
/// The same node family on exact gfx1201 (R9): the flat hi/lo r1 object, F32 weights (48 sinks + 8 dynamic taps)
/// and compact-F16 weights (the 48 controller downs, [`R9_HILO_H_SYMBOL`]).
pub const R9_HILO_SYMBOL: &str = "inkling2_gemm_hilo_f32_r1_flat_gfx12";
pub const R9_HILO_H_SYMBOL: &str = "inkling2_gemm_hilo_h16_r1_flat_gfx12";
pub const HALO_HILO_DOWN_H_SYMBOL: &str = "inkling2_gemm_hilo_h16_r1_flat_gfx11";
pub const HILO_DOWN_H_SYMBOL: &str = "inkling2_hilo_down_h_pm_gfx1100";

/// Build (collect, author, seal, witness) the program of the step at `pos` (the cursor must be `pos`).
pub fn build(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tables: &Arc<OwnedTables>,
    pos: usize,
) -> Result<(Authored, DecodeStepKey), String> {
    let plan = plan_decode_step_with(b, gpu, pos, false)?;
    let cfg = &b.config;
    let gw = b.gpu_weights.as_ref().ok_or("lab host: no gpu weights")?;
    // What the production host does before every program build (`ensure_corpus` runs `prepare` over the program's
    // nodes even for an existing corpus): compile and load every module of the program and railgun's transport
    // kernels, so nothing is first compiled or loaded inside the plan-mode collection that follows. The warm
    // token alone does not load them all (the owned body names modules the retained body never launches); a
    // cell that relied on it was refused with "hipModuleLoadData reached in plan mode".
    let gu_qt49 = hipfire_arch_inkling2::owned_program::gu_qt49_load(cfg, gw);
    hipfire_arch_inkling2::owned_program::ensure_corpus(gpu, plan.key.recipe.kv_f16, gu_qt49)?;
    let gs = b.gpu_state.as_mut().ok_or("lab host: no gpu state")?;
    let arena = gs.decode_arena.take().ok_or("lab host: no decode arena")?;
    let r = build_program(gpu, cfg, gw, gs, &arena, &plan, tables);
    gs.decode_arena = Some(arena);
    r.map(|a| (a, plan.key))
}

/// Register the owned objects once per process (what the production host does on its first prepare).
pub fn tables(book: &mut Book, gpu: &mut Gpu) -> Arc<OwnedTables> {
    if book.tables.is_none() {
        book.tables = Some(
            gpu.owned_subst_register()
                .unwrap_or_else(|e| panic!("owned_subst_register: {e}")),
        );
    }
    Arc::clone(book.tables.as_ref().expect("registered above"))
}

/// Build the program of a first-seen key and check what the gate says is on the compared path. The authored
/// program is retained in the book (its sealed tables and order token must outlive nothing else; keeping
/// them also keeps the registry free counter still, so the serving state's grant is not disturbed).
pub fn census_key(
    book: &mut Book,
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    pos: usize,
    key: &DecodeStepKey,
) {
    let t = tables(book, gpu);
    let (authored, k) = build(b, gpu, &t, pos).unwrap_or_else(|e| {
        panic!("census: the owned program of the step at {pos} did not build: {e}")
    });
    assert!(&k == key, "census: the key moved while building");
    match OwnedArch::from_name(&authored.program.arch) {
        Some(OwnedArch::Gfx1151) => {
            census_key_halo(book, authored, pos, key);
            return;
        }
        Some(OwnedArch::Gfx1201) => {
            census_key_r9(book, authored, pos, key, t.route_row_mode());
            return;
        }
        _ => {}
    }
    let kv_f16 = key.recipe.kv_f16;
    let nodes = &authored.program.nodes;
    let symbols: Vec<&str> = nodes.iter().map(|n| n.symbol.as_str()).collect();
    let census = census_of(symbols.iter().copied());
    let approved = approved_census(kv_f16);
    let sinks = nodes.iter().filter(|n| n.symbol == SINK_SYMBOL).count();
    let down_grids = |symbol: &str| -> Vec<[u32; 3]> {
        nodes
            .iter()
            .filter(|n| n.symbol == symbol)
            .map(|n| n.grid)
            .collect()
    };
    // The F32 twin serves the dynamic conv taps, the compact-F16 twin the loop controllers.
    let taps = down_grids(HILO_DOWN_SYMBOL);
    let ctl = down_grids(HILO_DOWN_H_SYMBOL);
    let hilo: Vec<[u32; 3]> = taps.iter().chain(ctl.iter()).copied().collect();
    let dyn_tap = taps.iter().filter(|g| **g == [2, 1, 2]).count();
    let ctl_p3 = ctl.iter().filter(|g| **g == [4, 1, 3]).count();
    let ctl_p1 = ctl.iter().filter(|g| **g == [4, 1, 1]).count();
    let mut ok = census == approved;
    ok &= sinks == 48 && dyn_tap == 8 && ctl_p3 == 24 && ctl_p1 == 24;
    book.census.push(json!({
        "pos": pos, "bucket": [key.bucket.lo, key.bucket.hi],
        "nodes": nodes.len(), "census_equals_approved": census == approved,
        "sink_m24_occurrences": sinks, "hilo_dyn_tap_m32_p2_occurrences": dyn_tap,
        "hilo_controller_p3": ctl_p3, "hilo_controller_p1": ctl_p1,
        "hilo_down_total": hilo.len(),
        "discharged_conditionals": authored.discharged.len(),
        "ok": ok,
    }));
    if !ok {
        book.problems.push(format!(
            "census at {pos}: sinks {sinks} (want 48), dyn-tap {dyn_tap} (want 8), controller {ctl_p3}/{ctl_p1} (want 24/24), census equal {}",
            census == approved
        ));
    }
    book.censused.insert(key.clone());
    book.graveyard.push(authored);
}

/// Hex of the SHA-256 of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

/// The census gate (coverage / certificate) of the exact-gfx1151 program: the CLOSED Halo body (1024 launches
/// F16 / 1120 Q8, the approved census of the closure with the router twin), the 48 sinks / 8 + 24 + 24 hilo down nodes, the 48 router twins (and not one
/// `convert_f32_to_f16` / `gemm_mw16_set_wmma` node), the 192
/// discharged sealed-table conditionals, and every node's exact artifact certified by the receipt corpus:
/// a `kref` on every node whose `artifact_sha256` is listed in the corpus index. Violations are recorded in
/// `book.problems` (never a panic).
fn census_key_halo(book: &mut Book, authored: Authored, pos: usize, key: &DecodeStepKey) {
    let arch = OwnedArch::Gfx1151;
    let kv_f16 = key.recipe.kv_f16;
    let nodes = &authored.program.nodes;
    let symbols: Vec<&str> = nodes.iter().map(|n| n.symbol.as_str()).collect();
    let census = census_of_for(arch, symbols.iter().copied());
    let approved = approved_census_on(arch, kv_f16);
    let sinks = nodes.iter().filter(|n| n.symbol == SINK_SYMBOL).count();
    let down_grids = |symbol: &str| -> Vec<[u32; 3]> {
        nodes
            .iter()
            .filter(|n| n.symbol == symbol)
            .map(|n| n.grid)
            .collect()
    };
    // The F32 flat object serves the dynamic conv taps, the compact-F16 one the loop controllers.
    let taps = down_grids(HALO_HILO_DOWN_SYMBOL);
    let ctl = down_grids(HALO_HILO_DOWN_H_SYMBOL);
    let hilo: Vec<[u32; 3]> = taps.iter().chain(ctl.iter()).copied().collect();
    let dyn_tap = taps.iter().filter(|g| **g == [2, 1, 2]).count();
    let ctl_p3 = ctl.iter().filter(|g| **g == [4, 1, 3]).count();
    let ctl_p1 = ctl.iter().filter(|g| **g == [4, 1, 1]).count();
    let want_nodes = if kv_f16 { 1024 } else { 1120 };
    let router_symbol = rdna_compute::owned_pm_objects::ROUTER_GFX1151.symbol;
    let router_twins = nodes.iter().filter(|n| n.symbol == router_symbol).count();
    let router_pair = nodes
        .iter()
        .filter(|n| n.symbol == "convert_f32_to_f16" || n.symbol == "gemm_mw16_set_wmma")
        .count();
    let discharged = authored.discharged.len();

    // The corpus index (`<corpus dir>/index.json`, `records[].artifact_sha256`).
    let mut index_problem: Option<String> = None;
    let mut index_shas: BTreeSet<String> = BTreeSet::new();
    let mut index_digest: Option<String> = None;
    match std::env::var("M4BC1_CORPUS") {
        Err(_) => index_problem = Some("M4BC1_CORPUS is not set".to_string()),
        Ok(dir) => {
            let path = std::path::Path::new(&dir).join("index.json");
            match std::fs::read(&path) {
                Err(e) => index_problem = Some(format!("corpus index unreadable: {e}")),
                Ok(bytes) => {
                    index_digest = Some(sha256_hex(&bytes));
                    match serde_json::from_slice::<Value>(&bytes) {
                        Err(e) => index_problem = Some(format!("corpus index is not JSON: {e}")),
                        Ok(v) => match v.get("records").and_then(Value::as_array) {
                            None => {
                                index_problem = Some("corpus index has no `records` array".into())
                            }
                            Some(rs) => {
                                for r in rs {
                                    if let Some(s) =
                                        r.get("artifact_sha256").and_then(Value::as_str)
                                    {
                                        index_shas.insert(s.to_string());
                                    }
                                }
                            }
                        },
                    }
                }
            }
        }
    }
    let mut no_kref = 0usize;
    let mut in_index = 0usize;
    let mut pinned_twin = 0usize;
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for n in nodes {
        match &n.kref {
            None => no_kref += 1,
            Some(k) => {
                pairs.insert((n.symbol.clone(), k.artifact_sha256.clone()));
                if index_shas.contains(&k.artifact_sha256) {
                    in_index += 1;
                } else if is_halo_owned_object("", Some(k.artifact_sha256.as_str())) {
                    // The PM mix twins are certified by image digest and pinned in the runtime (no hipcc
                    // object, so no corpus record): their kernel reference digest is the pinned digest.
                    pinned_twin += 1;
                }
            }
        }
    }

    let mut why: Vec<String> = Vec::new();
    if census != approved {
        why.push("census differs from the approved Halo census".into());
    }
    if !(sinks == 48 && dyn_tap == 8 && ctl_p3 == 24 && ctl_p1 == 24) {
        why.push(format!(
            "sinks {sinks} (want 48), dyn-tap {dyn_tap} (want 8), controller {ctl_p3}/{ctl_p1} (want 24/24)"
        ));
    }
    if nodes.len() != want_nodes {
        why.push(format!("nodes {} (want {want_nodes})", nodes.len()));
    }
    if !(router_twins == 48 && router_pair == 0) {
        why.push(format!(
            "router twins {router_twins} (want 48), incumbent router pair nodes {router_pair} (want 0)"
        ));
    }
    if discharged != 192 {
        why.push(format!("discharged conditionals {discharged} (want 192)"));
    }
    if no_kref != 0 {
        why.push(format!("{no_kref} node(s) without a kernel reference"));
    }
    if let Some(e) = &index_problem {
        why.push(e.clone());
    } else if in_index + pinned_twin != nodes.len() - no_kref {
        why.push(format!(
            "{} node artifact(s) neither listed in the corpus index nor a pinned mix twin digest",
            nodes.len() - no_kref - in_index - pinned_twin
        ));
    }
    let ok = why.is_empty();
    book.census.push(json!({
        "arch": "gfx1151", "pos": pos, "bucket": [key.bucket.lo, key.bucket.hi],
        "nodes": nodes.len(), "nodes_expected": want_nodes,
        "census_equals_approved": census == approved,
        "sink_m24_occurrences": sinks, "hilo_dyn_tap_m32_p2_occurrences": dyn_tap,
        "hilo_controller_p3": ctl_p3, "hilo_controller_p1": ctl_p1,
        "router_twin_nodes": router_twins, "router_pair_nodes": router_pair,
        "hilo_down_total": hilo.len(),
        "discharged_conditionals": discharged,
        "nodes_without_kref": no_kref,
        "distinct_symbol_artifact_pairs": pairs.len(),
        "nodes_artifact_in_corpus_index": in_index,
        "nodes_artifact_pinned_mix_twin": pinned_twin,
        "corpus_index_records": index_shas.len(),
        "corpus_index_sha256": index_digest,
        "ok": ok,
    }));
    if !ok {
        book.problems
            .push(format!("halo census at {pos}: {}", why.join("; ")));
    }
    book.censused.insert(key.clone());
    book.graveyard.push(authored);
}

/// The corpus index of `M4BC1_CORPUS` (`<dir>/index.json`): `(problem, artifact_sha256 of every record, sha256 of
/// the index file)`.
fn corpus_index() -> (Option<String>, BTreeSet<String>, Option<String>) {
    let mut shas = BTreeSet::new();
    let dir = match std::env::var("M4BC1_CORPUS") {
        Ok(d) => d,
        Err(_) => return (Some("M4BC1_CORPUS is not set".into()), shas, None),
    };
    let bytes = match std::fs::read(std::path::Path::new(&dir).join("index.json")) {
        Ok(b) => b,
        Err(e) => return (Some(format!("corpus index unreadable: {e}")), shas, None),
    };
    let digest = Some(sha256_hex(&bytes));
    match serde_json::from_slice::<Value>(&bytes) {
        Err(e) => (Some(format!("corpus index is not JSON: {e}")), shas, digest),
        Ok(v) => match v.get("records").and_then(Value::as_array) {
            None => (
                Some("corpus index has no `records` array".into()),
                shas,
                digest,
            ),
            Some(rs) => {
                for r in rs {
                    if let Some(s) = r.get("artifact_sha256").and_then(Value::as_str) {
                        shas.insert(s.to_string());
                    }
                }
                (None, shas, digest)
            }
        },
    }
}

/// The census gate (coverage / certificate) of the exact-gfx1201 program (R9): the CLOSED R9700 body of the
/// registered route-row mode (F16 1,024 / Q8 1,120 nodes split, 976 / 1,072 fused: the approved census of the
/// closure), the 192 discharged sealed-table conditionals (situ 48, route 48, experts M1 gu + down 96), and every
/// node's exact artifact certified by the receipt corpus (a `kref` on every node whose `artifact_sha256` is
/// listed in the corpus index, or a pinned PM mix twin digest). Violations go to `book.problems` (never a panic).
fn census_key_r9(
    book: &mut Book,
    authored: Authored,
    pos: usize,
    key: &DecodeStepKey,
    mode: RouteRowMode,
) {
    let arch = OwnedArch::Gfx1201;
    let kv_f16 = key.recipe.kv_f16;
    let nodes = &authored.program.nodes;
    let symbols: Vec<&str> = nodes.iter().map(|n| n.symbol.as_str()).collect();
    let census = census_of_for(arch, symbols.iter().copied());
    let approved = approved_census_route(arch, kv_f16, mode);
    let want_nodes: usize = approved.values().sum();
    let hilo_f32 = nodes.iter().filter(|n| n.symbol == R9_HILO_SYMBOL).count();
    let hilo_h16 = nodes
        .iter()
        .filter(|n| n.symbol == R9_HILO_H_SYMBOL)
        .count();
    let hilo = hilo_f32 + hilo_h16;
    let discharged = authored.discharged.len();
    let (index_problem, index_shas, index_digest) = corpus_index();
    let mut no_kref = 0usize;
    let mut in_index = 0usize;
    let mut pinned_twin = 0usize;
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for n in nodes {
        match &n.kref {
            None => no_kref += 1,
            Some(k) => {
                pairs.insert((n.symbol.clone(), k.artifact_sha256.clone()));
                if index_shas.contains(&k.artifact_sha256) {
                    in_index += 1;
                } else if arch.is_owned_object("", Some(k.artifact_sha256.as_str())) {
                    pinned_twin += 1;
                }
            }
        }
    }
    let mut why: Vec<String> = Vec::new();
    if census != approved {
        why.push("census differs from the approved R9 census".into());
    }
    if (hilo_f32, hilo_h16) != (56, 48) {
        why.push(format!(
            "flat hi/lo r1 nodes F32 {hilo_f32} / F16 {hilo_h16} (want 56: 48 sink + 8 dynamic tap, 48: controller down)"
        ));
    }
    if nodes.len() != want_nodes {
        why.push(format!("nodes {} (want {want_nodes})", nodes.len()));
    }
    if discharged != 192 {
        why.push(format!("discharged conditionals {discharged} (want 192)"));
    }
    if no_kref != 0 {
        why.push(format!("{no_kref} node(s) without a kernel reference"));
    }
    if let Some(e) = &index_problem {
        why.push(e.clone());
    } else if in_index + pinned_twin != nodes.len() - no_kref {
        why.push(format!(
            "{} node artifact(s) neither listed in the corpus index nor a pinned mix twin digest",
            nodes.len() - no_kref - in_index - pinned_twin
        ));
    }
    let ok = why.is_empty();
    book.census.push(json!({
        "arch": "gfx1201", "pos": pos, "bucket": [key.bucket.lo, key.bucket.hi],
        "route_row": format!("{mode:?}"),
        "nodes": nodes.len(), "nodes_expected": want_nodes,
        "census_equals_approved": census == approved,
        "hilo_flat_r1_nodes": hilo,
        "discharged_conditionals": discharged,
        "nodes_without_kref": no_kref,
        "distinct_symbol_artifact_pairs": pairs.len(),
        "nodes_artifact_in_corpus_index": in_index,
        "nodes_artifact_pinned_mix_twin": pinned_twin,
        "corpus_index_records": index_shas.len(),
        "corpus_index_sha256": index_digest,
        "ok": ok,
    }));
    if !ok {
        book.problems
            .push(format!("r9 census at {pos}: {}", why.join("; ")));
    }
    book.censused.insert(key.clone());
    book.graveyard.push(authored);
}

// ---------------------------------------------------------------------------
// Address probe (owner labels of program resources)
// ---------------------------------------------------------------------------

/// Address ranges of the decode state's allocations, for naming what a program resource or argument is.
pub struct Probe {
    planes: Vec<(u64, u64, Owner)>,
    named: Vec<(u64, u64, String)>,
    slab: (u64, u64),
}

impl Probe {
    pub fn of(b: &Inkling2Bundle) -> Self {
        let planes = dev_tensors(b)
            .into_iter()
            .map(|(o, t)| (t.buf.as_ptr() as u64, t.byte_size() as u64, o))
            .collect();
        let gs = b.gpu_state.as_ref().expect("gpu state");
        let a = gs.decode_arena.as_ref().expect("arena");
        let slab = a.slab();
        let named = a
            .named_tensors()
            .into_iter()
            .map(|(n, t)| (t.buf.as_ptr() as u64, t.buf.size() as u64, n))
            .collect();
        Self {
            planes,
            named,
            slab: (slab.buf.as_ptr() as u64, slab.byte_size() as u64),
        }
    }

    /// `(label, offset inside it)` of an absolute address; `("?", 0)` when no known allocation holds it.
    pub fn label(&self, addr: u64) -> (String, u64) {
        for (base, len, o) in &self.planes {
            if addr >= *base && addr < base + len.max(&1) {
                return (format!("{o:?}"), addr - base);
            }
        }
        for (base, len, n) in &self.named {
            if addr >= *base && addr < base + len.max(&1) {
                return (format!("arena:{n}"), addr - base);
            }
        }
        if addr >= self.slab.0 && addr < self.slab.0 + self.slab.1 {
            return ("arena:slab".into(), addr - self.slab.0);
        }
        ("?".into(), 0)
    }

    /// The plane (owner) of an address and the byte offset in it.
    pub fn plane_of(&self, addr: u64) -> Option<(Owner, u64)> {
        self.planes
            .iter()
            .find(|(base, len, _)| addr >= *base && addr < base + len.max(&1))
            .map(|(base, _, o)| (*o, addr - base))
    }
}

/// One JSON line per node: symbol, grid, every argument (constant / resource+interior with its owner label /
/// word) and every effect. The program-structure dump the plants are designed from.
pub fn dump_program(p: &KernelProgram, probe: &Probe) -> Vec<Value> {
    let res_label = |r: u32| -> (String, u64) {
        let bnd = p.resources[r as usize];
        probe.label(bnd.base)
    };
    let mut out = Vec::new();
    out.push(json!({
        "program": {
            "nodes": p.nodes.len(), "resources": p.resources.len(), "words": p.words.len(),
            "conditionals": p.conditionals.len(), "groups": p.groups.len(),
        }
    }));
    for (i, n) in p.nodes.iter().enumerate() {
        let args: Vec<Value> = n
            .args
            .iter()
            .map(|(off, a)| match a {
                Arg::Const(bytes) => {
                    let h: String = bytes.iter().map(|x| format!("{x:02x}")).collect();
                    json!([off, "c", h])
                }
                Arg::Resource { resource, interior } => {
                    let abs = p.resources[resource.0 as usize].base + interior;
                    let (l, rel) = probe.label(abs);
                    json!([off, "r", resource.0, interior, l, rel])
                }
                Arg::Word(w) => json!([off, "w", w.0]),
            })
            .collect();
        let eff: Vec<Value> = n
            .effects
            .iter()
            .map(|e| {
                let (l, _) = res_label(e.resource.0);
                json!([e.arg_offset, e.resource.0, l, format!("{:?}", e.classes)])
            })
            .collect();
        out.push(json!({
            "i": i, "sym": n.symbol, "grid": n.grid, "block": n.block,
            "explicit": n.explicit_bytes, "args": args, "eff": eff,
        }));
    }
    out
}

// ---------------------------------------------------------------------------
// The lab OwnedHost (production host semantics, with an optional program mutation)
// ---------------------------------------------------------------------------

/// A prepared program with what its witness rests on (the sealed tables, the order token, the registered
/// objects), as the production program holds them.
pub struct LabProgram {
    pub admitted: AdmittedProgram,
    _registry: SealedTableRegistry,
    _order_token: Option<GpuTensor>,
    _tables: Arc<OwnedTables>,
}

/// A program mutation: applied to the lab COPY of the authored program before admission. `Err` = the
/// mutation could not be applied (a harness fault, never a pass).
pub type Mutation<'a> = dyn Fn(&mut KernelProgram) -> Result<(), String> + 'a;

pub struct LabHost<'a> {
    pub bundle: &'a mut Inkling2Bundle,
    pub gpu: &'a mut Gpu,
    pub tables: Arc<OwnedTables>,
    pub warmed: bool,
    /// Applied to every program this host prepares (the sticky test scopes it by bucket).
    pub inject: Option<&'a Mutation<'a>>,
    /// Mechanism (b): the staged record's `(token, pos)` replaces the step's (stale position / embedding).
    pub stage_override: Option<(u32, u32)>,
    pub prepare_declines: Vec<String>,
}

fn pre_stage_failure(why: &str, pos: u32) -> RunOutcome {
    RunOutcome::Failed(FailureRecord {
        phase: Phase::PreStage,
        step: FailStep::Refusal,
        quiescence: None,
        reason: why.into(),
        position: pos,
    })
}

impl LabHost<'_> {
    /// Build, mutate (if `inject`), admit and lower the program of `key`.
    pub fn prepare_at(&mut self, key: &DecodeStepKey, pos: usize) -> HostPrepared<LabProgram> {
        let tables = Arc::clone(&self.tables);
        let (authored, k) = match build(self.bundle, self.gpu, &tables, pos) {
            Ok(x) => x,
            Err(e) => {
                return HostPrepared::Declined(Declined {
                    scope: DeclineScope::BucketSticky,
                    reason: DeclineReason::Other(e),
                })
            }
        };
        assert!(&k == key, "lab host: the key moved while building");
        let mut program = authored.program.clone();
        if let Some(m) = self.inject {
            if let Err(e) = m(&mut program) {
                return HostPrepared::Fatal(format!("lab host: mutation not applied: {e}"));
            }
        }
        let Authored {
            registry,
            order_token,
            ..
        } = authored;
        let gw = self.bundle.gpu_weights.as_ref().expect("gpu weights");
        let gs = self.bundle.gpu_state.as_mut().expect("gpu state");
        let mut arena = gs.decode_arena.take().expect("decode arena");
        let bindings = OwnedBindings {
            weights: gw,
            arena: &mut arena,
            state: &*gs,
            program: &program,
            order_token: order_token.as_ref().map(|t| t.buf.as_ptr() as u64),
        };
        let out = match prepare_owned(self.gpu, key, bindings) {
            Prepared::Ready(admitted) => HostPrepared::Ready(LabProgram {
                admitted,
                _registry: registry,
                _order_token: order_token,
                _tables: tables,
            }),
            Prepared::Declined(d) => {
                self.prepare_declines
                    .push(format!("{:?}: {:?}", d.scope, d.reason));
                HostPrepared::Declined(d)
            }
            Prepared::Fatal { reason } => HostPrepared::Fatal(reason),
        };
        gs.decode_arena = Some(arena);
        out
    }

    /// One token through `run_admitted` with the staged record as the lab asks.
    pub fn run_at(
        &mut self,
        program: &mut LabProgram,
        token: u32,
        pos: u32,
        logits: &mut Vec<f32>,
    ) -> RunOutcome {
        let (t, p) = self.stage_override.unwrap_or((token, pos));
        let Some(gw) = self.bundle.gpu_weights.as_ref() else {
            return pre_stage_failure("lab host: no gpu weights", pos);
        };
        let Some(gs) = self.bundle.gpu_state.as_mut() else {
            return pre_stage_failure("lab host: no gpu state", pos);
        };
        let Some(mut arena) = gs.decode_arena.take() else {
            return pre_stage_failure("lab host: no decode arena", pos);
        };
        let r = run_admitted(
            self.gpu,
            gs,
            &mut program.admitted,
            &mut arena,
            gw,
            t,
            p,
            logits,
        );
        gs.decode_arena = Some(arena);
        r
    }
}

impl OwnedHost for LabHost<'_> {
    type Program = LabProgram;
    type Key = DecodeStepKey;

    // The resident capacity stays the trait default (1): the cells derive `prepares` independently as one per
    // O step whose key differs from the previous O step's, which is the one-active-program route. The staleness
    // rule is the production host's.
    fn stale(&self, held: &DecodeStepKey, new: &DecodeStepKey) -> bool {
        held.load_generation != new.load_generation || held.layout_epoch != new.layout_epoch
    }

    fn warmed(&self) -> bool {
        self.warmed
    }

    fn free_count(&self) -> u64 {
        hip_bridge::registry::free_count()
    }

    fn plan(&mut self, token: u32, pos: usize) -> Result<(DecodeStepKey, BucketKey), String> {
        let plan = plan_decode_step_with(self.bundle, self.gpu, pos, false)?;
        u32::try_from(pos).map_err(|_| "lab host: pos exceeds u32".to_string())?;
        self.bundle
            .gpu_weights
            .as_ref()
            .ok_or("lab host: no gpu weights")?
            .embed_packed
            .check_token(token)?;
        let k = &plan.key;
        let bucket = BucketKey {
            load_generation: k.load_generation,
            kv_f16: k.recipe.kv_f16,
            max_seq: k.capacity.max_seq,
            lo: k.bucket.lo,
            hi: k.bucket.hi,
        };
        Ok((plan.key, bucket))
    }

    fn prepare(&mut self, key: &DecodeStepKey) -> HostPrepared<LabProgram> {
        let pos = self
            .bundle
            .gpu_state
            .as_ref()
            .map(|gs| gs.seq_pos)
            .unwrap_or(0);
        self.prepare_at(key, pos)
    }

    fn current(&self, program: &LabProgram) -> bool {
        grant_current(&program.admitted)
    }

    fn revalidate(&mut self, program: &mut LabProgram) -> Result<(), Declined> {
        let (Some(gw), Some(gs)) = (
            self.bundle.gpu_weights.as_ref(),
            self.bundle.gpu_state.as_ref(),
        ) else {
            return Err(Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::Other("lab host: no gpu weights or state".into()),
            });
        };
        revalidate(self.gpu, gw, gs, &mut program.admitted)
    }

    fn run(
        &mut self,
        program: &mut LabProgram,
        token: u32,
        pos: u32,
        logits: &mut Vec<f32>,
    ) -> RunOutcome {
        self.run_at(program, token, pos, logits)
    }

    fn latch(&mut self, health: DecodeHealth, reason: &str) {
        if let Some(gs) = self.bundle.gpu_state.as_mut() {
            match health {
                DecodeHealth::Usable => {}
                DecodeHealth::NeedsReset => gs.latch_decode_needs_reset(reason),
                DecodeHealth::Quarantined => gs.latch_decode_quarantined(reason),
            }
        }
    }
}
