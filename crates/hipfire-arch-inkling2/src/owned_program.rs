// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3, packet B1: building the witnessed [`KernelProgram`] of the owned gfx1100 decode program `O`
//! (lab only), following the Raon owned-decode precedent (`hipfire-arch-raon/src/railgun_decode.rs`).
//!
//! ```text
//! collect   the REAL frozen body (`enqueue_decode_body`) under `Gpu::with_plan_sink`, with the owned-only
//!           substitution scope of `rdna_compute::owned_subst` (mix -> M1 PM family, hi/lo -> PM twins and the
//!           owned sink, FA2 partial / attention post / route row -> owned variants) entered for that call only
//! records   one `LaunchRecord` per op with the exact-artifact facts (pinned PM objects first, else the JIT
//!           receipt corpus) and the probed pointer allocations; any copy / fill / declared word refuses
//! manifest  the ordered occurrence census must equal the approved one for the codec (symbol counts)
//! author    `railgun::kernel::author`; every node must be PM4 or a Conditional this owner can witness
//! bind      expert M1 gu / down (table @0, bound +68), situ rotate (@24, +80) and route prod (@16, +48; the 48
//!           per-layer AWQ tables) are sealed from the live device and bound with `bind_sealed_table`
//! ```
//!
//! Lowering and the G4 attach are `crate::railgun_decode::prepare_owned`'s: this module returns the witnessed
//! program only. Every refusal is a typed decline for the whole bucket (a program with an unproven node is
//! never partially executed).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hip_bridge::{memory_effects, HipError};
use railgun::kernel::{
    self as rk, Arg, KernelProgram, LaunchRecord, Lowering, NodeFacts, TableBound,
};
use railgun::plan::CacheTable;
use railgun::sealed_table::{
    NullEntries, Pointee, SealedTableRegistry, TableBindInputs, TableContent,
};
use railgun::window::AllocationIdentity;
use railgun::{Binding, ResourceId};
use rdna_compute::owned_subst::{OwnedSubstSet, OwnedTables};
use rdna_compute::plan_sink::{take_declared_words, PlanSink, PlannedOp};
use rdna_compute::railgun_window::WindowCorpus;
use rdna_compute::Gpu;

use crate::config::Inkling2Config;
use crate::decode_step::{enqueue_decode_body, DecodeArena, DecodeStepPlan};
use crate::gpu::{Inkling2GpuState, Inkling2GpuWeights};

static CORPUS_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Lab: the receipt corpus directory the owned program's hipcc nodes resolve their facts from (a
/// `railgun-jit-corpus from-cache --program inkling2-owned-decode-{f16,q8}-gfx1100` build). Without it the
/// directory beside the installed kernel pack is used.
pub fn set_corpus_dir(dir: impl Into<PathBuf>) {
    *CORPUS_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.into());
}

/// Lab: `HIPFIRE_LAB_INKLING2_OWNED_CORPUS` names the corpus directory for a process whose launcher (the daemon,
/// `inkling_kld`) cannot call [`set_corpus_dir`]; read after the explicit setting, before the installed pack's.
fn corpus_dir(gpu: &Gpu) -> Option<PathBuf> {
    CORPUS_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .or_else(|| {
            hipfire_config::developer_var_os("HIPFIRE_LAB_INKLING2_OWNED_CORPUS")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| gpu.railgun_pack_corpus_dir())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ----------------------------------------------------------------- manifest

/// The approved per-token launch census of the owned program, by symbol (the mix family collapsed to the key
/// [`MIX_FAMILY`]): M4B1's ordered occurrence manifest with the S2 substitutions applied. F16 1312, Q8 1408.
pub const MIX_FAMILY: &str = "inkling2_fz_mix_norm_rot_*_pm_*_gfx1100";

pub fn approved_census(kv_f16: bool) -> BTreeMap<String, usize> {
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    let mut put = |s: &str, n: usize| {
        m.insert(s.to_owned(), n);
    };
    put("gemv_mq4g256v2", 289);
    put(MIX_FAMILY, 169);
    put("inkling2_hilo_down_pm_gfx1100", 56);
    put("inkling2_hilo_blend_pm_gfx1100", 48);
    put("inkling2_gemm_hilo_f32_r1_own_gfx11", 48);
    put("inkling2_fz_conv_res_f32", 96);
    put("convert_f32_to_f16", 48);
    put("ffn_moe_combine_f32", 48);
    put("ffn_situ_grouped_rotate_i8_gfx1201", 48);
    put("gemm_mw16_set_wmma", 48);
    put("inkling2_attn_fa2_merge_pos_gfx11", 48);
    put(
        if kv_f16 {
            "inkling2_attn_fa2_partial_pos_own_gfx11"
        } else {
            "inkling2_attn_fa2_partial_pos_own_gfx11_q8"
        },
        48,
    );
    put("inkling2_fz_attn_post_decode_f32_own_gfx11", 48);
    put("inkling2_fz_gate_rot_f32", 48);
    put("inkling2_fz_route_topk_own_gfx11", 48);
    put("inkling2_fz_route_prod_own_gfx11", 48);
    put("moe_grouped_qt44_a8_sym_m1_down", 48);
    put("moe_grouped_qt44_a8_sym_m1_gu", 48);
    put("copy_rows_strided_f32", 26);
    put("inkling2_embed_qt44_rows", 1);
    put("logit_softcap_f32", 1);
    put("mq_rotate_x", 1);
    put("rmsnorm_f32", 1);
    if !kv_f16 {
        put("kv_cache_write_q8_0_ring", 80);
        put("kv_cache_write_q8_0", 16);
    }
    m
}

fn is_mix_family(symbol: &str) -> bool {
    symbol.starts_with("inkling2_fz_mix_norm_rot_")
        && symbol.ends_with("_gfx1100")
        && symbol.contains("_pm_")
}

/// The census of a symbol sequence in [`approved_census`] form.
pub fn census_of<'a>(symbols: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, usize> {
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for s in symbols {
        let key = if is_mix_family(s) { MIX_FAMILY } else { s };
        *m.entry(key.to_owned()).or_default() += 1;
    }
    m
}

/// Refuse unless the collected symbols are exactly the approved census (any unlisted symbol - an
/// un-substituted hipcc occurrence included - or a different count is a refusal).
pub fn check_census<'a>(
    symbols: impl IntoIterator<Item = &'a str>,
    kv_f16: bool,
) -> Result<(), String> {
    let got = census_of(symbols);
    let want = approved_census(kv_f16);
    if got == want {
        return Ok(());
    }
    let mut diffs: Vec<String> = Vec::new();
    for k in want.keys().chain(got.keys()).collect::<BTreeSet<_>>() {
        let (w, g) = (
            want.get(k).copied().unwrap_or(0),
            got.get(k).copied().unwrap_or(0),
        );
        if w != g {
            diffs.push(format!("{k}: approved {w}, collected {g}"));
        }
    }
    Err(format!(
        "occurrence census differs from the approved one ({}): {}",
        if kv_f16 { "F16" } else { "Q8" },
        diffs.join("; ")
    ))
}

// ----------------------------------------------------------------- device view

/// What authoring needs from the device: allocation probing and reading a loader-written table.
pub trait DeviceView {
    fn probe(&self, addr: u64) -> Result<Binding, String>;
    fn read(&self, allocation: Binding, len: usize) -> Result<Vec<u8>, String>;
}

/// [`DeviceView`] over the live device.
pub struct GpuView<'a>(pub &'a Gpu);

impl DeviceView for GpuView<'_> {
    fn probe(&self, addr: u64) -> Result<Binding, String> {
        self.0.railgun_probe_allocation(addr)
    }
    fn read(&self, allocation: Binding, len: usize) -> Result<Vec<u8>, String> {
        self.0.railgun_read_allocation(allocation, len)
    }
}

struct ViewContent<'a>(&'a dyn DeviceView);

impl TableContent for ViewContent<'_> {
    fn read_table(&self, allocation: Binding, entries: usize) -> Result<Vec<u8>, String> {
        self.0.read(allocation, entries * 8)
    }
}

// ----------------------------------------------------------------- collection

/// Collect the real decode body of `plan` with the owned substitution scope entered for this call only.
/// Fails when the plan sink refuses, a launch escaped, any HIP effect (H2D / D2D / D2H / memset) occurred, a
/// declared per-window word exists, or the body holds a copy or fill (every launch is a kernel).
#[allow(clippy::too_many_arguments)]
pub fn collect_body(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
    arena: &DecodeArena,
    plan: &DecodeStepPlan,
    tables: Arc<OwnedTables>,
) -> Result<Vec<PlannedOp>, String> {
    let guard = gpu.owned_subst_enter(OwnedSubstSet::M4B, tables)?;
    let fx0 = memory_effects::snapshot();
    let mut sink = PlanSink::default();
    let r = gpu.with_plan_sink(&mut sink, |g| {
        enqueue_decode_body(g, cfg, weights, state, arena, plan).map_err(|e| HipError::new(0, &e))
    });
    let fx = memory_effects::snapshot().since(fx0);
    // The scope ends here, before anything else can launch.
    drop(guard);
    let declared = take_declared_words();
    r.map_err(|e| match &sink.refusal {
        Some(why) => format!("plan sink refused: {why}"),
        None => format!("collecting the body: {e:?}"),
    })?;
    if fx.launches != 0 || (fx.htod, fx.dtod, fx.dtoh, fx.memset) != (0, 0, 0, 0) {
        return Err(format!(
            "an effect escaped the plan sink during collection: {fx:?}"
        ));
    }
    if !declared.is_empty() {
        return Err("a collected node carries declared per-window words".into());
    }
    if let Some(i) = sink
        .ops
        .iter()
        .position(|o| !matches!(o, PlannedOp::Kernel(_)))
    {
        return Err(format!(
            "op {i} is a copy or fill: the owned program admits kernel launches only"
        ));
    }
    Ok(sink.ops)
}

// ----------------------------------------------------------------- facts + records

/// Where a node's exact-artifact facts come from: the pinned PM objects registered for the scope, else the
/// receipt corpus.
pub struct FactsSource<'a> {
    pub tables: &'a OwnedTables,
    pub corpus: Option<WindowCorpus>,
}

impl<'a> FactsSource<'a> {
    pub fn open(gpu: &Gpu, tables: &'a OwnedTables) -> Result<Self, String> {
        let dir = corpus_dir(gpu).ok_or_else(|| {
            "no receipt corpus: set one with `owned_program::set_corpus_dir` or install the kernel pack".to_string()
        })?;
        let corpus = WindowCorpus::open(gpu, Path::new(&dir))?;
        Ok(Self {
            tables,
            corpus: Some(corpus),
        })
    }

    pub fn facts(&mut self, sha256_hex: &str, symbol: &str) -> Result<Arc<NodeFacts>, String> {
        if let Some(f) = self.tables.pinned_facts(sha256_hex, symbol) {
            return Ok(f);
        }
        match self.corpus.as_mut() {
            Some(c) => c.facts(sha256_hex, symbol),
            None => Err(format!("no receipt corpus for {symbol}")),
        }
    }
}

/// The ordered launch records of the collected kernels: exact-artifact facts and the probed pointer
/// allocations of each. A node whose facts are missing keeps the lookup error ([`author_program`] refuses it).
pub fn launch_records(
    ops: &[PlannedOp],
    facts: &mut dyn FnMut(&str, &str) -> Result<Arc<NodeFacts>, String>,
    probe: &dyn Fn(u64) -> Result<Binding, String>,
) -> Result<Vec<LaunchRecord>, String> {
    let mut out = Vec::with_capacity(ops.len());
    for (i, op) in ops.iter().enumerate() {
        let PlannedOp::Kernel(k) = op else {
            return Err(format!("op {i} is not a kernel launch"));
        };
        let f = facts(&hex(&k.code_object_digest), &k.symbol);
        let mut allocations = Vec::new();
        if let Ok(f) = &f {
            for off in f.facts.pointer_offsets() {
                let at = off as usize;
                if let Some(b) = k.kernarg.get(at..at + 8) {
                    let v = u64::from_le_bytes(b.try_into().expect("8 bytes"));
                    if v != 0 {
                        allocations.push((off, probe(v)));
                    }
                }
            }
        }
        out.push(LaunchRecord {
            symbol: k.symbol.clone(),
            grid: k.grid,
            block: k.block,
            dynamic_lds: k.dynamic_lds,
            kernarg: k.kernarg.clone(),
            declared: Vec::new(),
            facts: f,
            allocations,
        });
    }
    Ok(out)
}

// ----------------------------------------------------------------- authoring

/// An authored, witnessed program (nothing planned or lowered yet).
pub struct Authored {
    pub program: KernelProgram,
    /// The registry holding the sealed tables the witness rests on: it must outlive the program.
    pub registry: SealedTableRegistry,
    /// `(node, case digest)` the sealed-table bind discharged.
    pub discharged: Vec<(usize, String)>,
    /// Bases of the sealed table allocations.
    pub table_bases: Vec<u64>,
    /// The order token allocation (owned for the program's life); `None` until [`build_program`] adds it.
    pub order_token: Option<rdna_compute::GpuTensor>,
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

fn le32(image: &[u8], at: u32) -> Option<u32> {
    let at = at as usize;
    Some(u32::from_le_bytes(image.get(at..at + 4)?.try_into().ok()?))
}

/// Facts check, author, seal + bind, witness. Refuses (never guesses) when a node lacks a tier-D receipt, a
/// node is not PM4 after the witnesses (`HipDirect`, `Graph`, an unproven Unknown), or a sealed table cannot
/// be sealed and bound; every Conditional must be discharged by the bind.
pub fn author_program(
    records: &[LaunchRecord],
    table: &CacheTable,
    dev: &dyn DeviceView,
) -> Result<Authored, String> {
    for (i, l) in records.iter().enumerate() {
        match &l.facts {
            Err(why) => return Err(format!("node {i} {}: no receipt record ({why})", l.symbol)),
            Ok(f) if f.kref.tier != "D" => {
                return Err(format!(
                    "node {i} {}: receipt tier {:?} is not D",
                    l.symbol, f.kref.tier
                ))
            }
            Ok(_) => {}
        }
    }
    let mut program = rk::author(&table.arch, records);
    let sealed: BTreeSet<usize> = program.sealed_table_nodes().into_iter().collect();
    for (i, n) in program.nodes.iter().enumerate() {
        let ok = n.lowering.is_pm4() || (sealed.contains(&i) && n.indexed.is_none());
        if !ok {
            return Err(format!(
                "node {i} {} is not Proven or a witnessable Conditional: {}",
                n.symbol,
                describe(&n.lowering)
            ));
        }
    }
    let words = program.authored_words();
    let mut images = Vec::with_capacity(program.nodes.len());
    let mut grids = Vec::with_capacity(program.nodes.len());
    for (i, n) in program.nodes.iter().enumerate() {
        let seg = n
            .segment_bytes
            .ok_or_else(|| format!("node {i} {}: no kernarg segment", n.symbol))?
            as usize;
        images.push(
            program
                .kernarg_image(i, seg, &words)
                .map_err(|e| format!("node {i} {}: kernarg image: {e}", n.symbol))?,
        );
        grids.push(n.grid);
    }
    let mut registry = SealedTableRegistry::new();
    let mut discharged = Vec::new();
    let mut table_bases = Vec::new();
    if !sealed.is_empty() {
        let (reg, witness, bases) = seal_and_bind(&program, &images, &grids, dev)?;
        if witness.nodes().len() != sealed.len() {
            return Err(format!(
                "the bind discharged {} of {} sealed nodes",
                witness.nodes().len(),
                sealed.len()
            ));
        }
        discharged = witness
            .discharged_cases()
            .iter()
            .map(|(n, c, _)| (*n, (*c).to_owned()))
            .collect();
        registry = reg;
        table_bases = bases;
        program = program.assume_sealed_table_witness();
    }
    for (i, n) in program.nodes.iter().enumerate() {
        if !n.lowering.is_pm4() {
            return Err(format!(
                "node {i} {} is not PM4 after the witnesses: {}",
                n.symbol,
                describe(&n.lowering)
            ));
        }
    }
    Ok(Authored {
        program,
        registry,
        discharged,
        table_bases,
        order_token: None,
    })
}

/// Make the trace fully dependent, the way Redline is (it waits at every boundary): an owned-only order token,
/// one allocation that every node reads and writes, so the planner derives a RAW on every boundary. Strengthening
/// only: it adds waits and never removes one; the G4 attach then sees `WaitIdle + InterNode` at all `N - 1`
/// boundaries, equal to Redline's trace.
pub fn add_order_token(program: &mut KernelProgram, token: Binding) {
    use railgun::kernel::{MemClass, RegionEffect};
    let id = ResourceId(program.resources.len() as u32);
    program.resources.push(token);
    for n in &mut program.nodes {
        n.effects.push(RegionEffect {
            arg_offset: 0,
            resource: id,
            classes: vec![MemClass::VmemLoad, MemClass::VmemStore],
        });
    }
}

/// Seal every pointer table a certified `sealed_table` node reads and run the checked bind over the whole
/// program (the Raon `seal_and_bind` pattern).
///
/// * The table allocation and its entry count come from the program (the largest bound any launch carries); a
///   zero bound is vacuous. A table argument pointing into its allocation with a nonzero bound is refused.
/// * Content is read from the live device; every entry is resolved to its allocation and registered as an
///   immutable pointee. The owner asserts immutability (the entries point into loaded weights, which the load
///   never writes) and the bind proves no node of the program writes any of them.
/// * Null entries are sealed only when every use of the table has a proved null guard.
fn seal_and_bind(
    program: &KernelProgram,
    images: &[Vec<u8>],
    grids: &[[u32; 3]],
    dev: &dyn DeviceView,
) -> Result<
    (
        SealedTableRegistry,
        railgun::sealed_table::SealedTableWitness,
        Vec<u64>,
    ),
    String,
> {
    let mut want: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
    for ni in program.sealed_table_nodes() {
        let node = &program.nodes[ni];
        let case = node
            .table
            .as_ref()
            .ok_or("sealed node without table facts")?;
        for tf in &case.tables {
            let bound = match tf.bound {
                TableBound::Const(c) => c,
                TableBound::Kernarg(at) => le32(&images[ni], at)
                    .ok_or_else(|| format!("node {ni}: bound outside the kernarg image"))?,
            };
            if bound == 0 {
                continue;
            }
            let (res, interior) = node
                .args
                .iter()
                .find_map(|(o, a)| match a {
                    Arg::Resource { resource, interior } if *o == tf.table_arg_offset => {
                        Some((*resource, *interior))
                    }
                    _ => None,
                })
                .ok_or_else(|| {
                    format!(
                        "node {ni}: table argument +{} is not a resource",
                        tf.table_arg_offset
                    )
                })?;
            if interior != 0 {
                return Err(format!(
                    "node {ni}: table argument +{} points {interior} bytes into its allocation",
                    tf.table_arg_offset
                ));
            }
            let e = want.entry(res.0).or_insert((0, true));
            e.0 = e.0.max(bound);
            e.1 &= tf.null_guarded;
        }
    }
    let registry = SealedTableRegistry::new();
    let mut bases = Vec::new();
    for (res, (entries, null_ok)) in want {
        let alloc = *program
            .resources
            .get(res as usize)
            .ok_or_else(|| format!("unknown table resource {res}"))?;
        let bytes = dev.read(alloc, entries as usize * 8)?;
        let mut pointees: BTreeMap<u64, Binding> = BTreeMap::new();
        let mut nulls = 0usize;
        for c in bytes.chunks_exact(8) {
            let v = u64::from_le_bytes(c.try_into().expect("8 bytes"));
            if v == 0 {
                nulls += 1;
                continue;
            }
            let b = dev.probe(v)?;
            pointees.insert(b.base, b);
        }
        if nulls > 0 && !null_ok {
            return Err(format!(
                "table {:#x} holds {nulls} null entries but a node using it has no proved null guard",
                alloc.base
            ));
        }
        let list: Vec<Pointee> = pointees.values().map(|b| Pointee::immutable(*b)).collect();
        let policy = if nulls > 0 {
            NullEntries::Allow
        } else {
            NullEntries::Refuse
        };
        registry
            .seal_with(alloc, entries, &bytes, &list, 1, policy)
            .map_err(|e| format!("seal table {:#x}: {e}", alloc.base))?;
        bases.push(alloc.base);
    }
    let allocations: Vec<AllocationIdentity> = program
        .resources
        .iter()
        .enumerate()
        .map(|(i, b)| AllocationIdentity {
            resource: ResourceId(i as u32),
            base: b.base,
            bytes: b.bytes,
            generation: 1,
        })
        .collect();
    let witness = registry
        .bind_sealed_table(
            &TableBindInputs {
                window: 1,
                shape_generation: 1,
                program,
                steps: &[],
                bindings: &program.resources,
                allocations: &allocations,
                images,
                grids,
            },
            &ViewContent(dev),
        )
        .map_err(|e| format!("bind: {e}"))?;
    Ok((registry, witness, bases))
}

/// Collect, resolve facts, check the census and author the witnessed program of one step plan. The one entry of
/// the program build; every error is a decline of the whole bucket.
#[allow(clippy::too_many_arguments)]
pub fn build_program(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
    arena: &DecodeArena,
    plan: &DecodeStepPlan,
    tables: &Arc<OwnedTables>,
) -> Result<Authored, String> {
    let kv_f16 = plan.key.recipe.kv_f16;
    let ops = collect_body(gpu, cfg, weights, state, arena, plan, Arc::clone(tables))?;
    check_census(
        ops.iter().filter_map(|o| match o {
            PlannedOp::Kernel(k) => Some(k.symbol.as_str()),
            _ => None,
        }),
        kv_f16,
    )?;
    let mut src = FactsSource::open(gpu, tables)?;
    let view = GpuView(gpu);
    let records = launch_records(&ops, &mut |sha, sym| src.facts(sha, sym), &|addr| {
        view.probe(addr)
    })?;
    let table = CacheTable::for_arch("gfx1100").ok_or("no gfx1100 cache table")?;
    let mut authored = author_program(&records, &table, &view)?;
    // Sequence the trace the way Redline does: one real device word every node reads and writes.
    let token = gpu
        .alloc_tensor(&[64], rdna_compute::DType::F32)
        .map_err(|e| format!("order token allocation: {e:?}"))?;
    add_order_token(
        &mut authored.program,
        Binding {
            base: token.buf.as_ptr() as u64,
            bytes: token.buf.size() as u64,
        },
    );
    authored.order_token = Some(token);
    Ok(authored)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(c: &BTreeMap<String, usize>) -> Vec<String> {
        let mut v = Vec::new();
        for (k, n) in c {
            for i in 0..*n {
                v.push(if k == MIX_FAMILY {
                    format!("inkling2_fz_mix_norm_rot_f32_pm_go{}_gfx1100", i % 2)
                } else {
                    k.clone()
                });
            }
        }
        v
    }

    #[test]
    fn the_approved_census_is_the_s2_substituted_manifest() {
        let f16: usize = approved_census(true).values().sum();
        let q8: usize = approved_census(false).values().sum();
        // M4B1 1264 / 1360 launches, +48 for the route-row pair split.
        assert_eq!((f16, q8), (1312, 1408));
        assert!(approved_census(false).contains_key("kv_cache_write_q8_0_ring"));
        assert!(!approved_census(true).contains_key("kv_cache_write_q8_0_ring"));
    }

    #[test]
    fn the_census_check_accepts_the_approved_set_and_refuses_everything_else() {
        let ok = expand(&approved_census(true));
        assert!(check_census(ok.iter().map(String::as_str), true).is_ok());
        // A codec mismatch is a refusal.
        assert!(check_census(ok.iter().map(String::as_str), false).is_err());
        // An un-substituted hipcc occurrence is a refusal.
        let mut bad = ok.clone();
        bad.pop();
        bad.push("inkling2_fz_mix_norm_rot_f32".into());
        let e = check_census(bad.iter().map(String::as_str), true).unwrap_err();
        assert!(e.contains("inkling2_fz_mix_norm_rot_f32"), "{e}");
        // A missing launch is a refusal.
        let mut short = ok;
        short.pop();
        assert!(check_census(short.iter().map(String::as_str), true).is_err());
    }

    fn node(symbol: &str, writes: u32) -> railgun::kernel::KernelNode {
        use railgun::kernel::{Arg, KernelNode, Lowering, MemClass, ReadCache, RegionEffect};
        KernelNode {
            symbol: symbol.into(),
            kref: None,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            dynamic_lds: 0,
            explicit_bytes: 16,
            segment_bytes: Some(16),
            args: Vec::<(u32, Arg)>::new(),
            hidden: Vec::new(),
            effects: vec![RegionEffect {
                arg_offset: 0,
                resource: ResourceId(writes),
                classes: vec![MemClass::VmemStore],
            }],
            atomic_ops: Vec::new(),
            read_cache: ReadCache::NotRead,
            lowering: Lowering::Pm4,
            indexed: None,
            table: None,
            guard: None,
            arena: None,
        }
    }

    /// Nodes on DISJOINT resources derive no hazard (the Q8 attach refusal); with the owned order token every
    /// boundary of the attached-style (TierD comparator) plan is WaitIdle + InterNode, and every boundary of the
    /// strict plan waits idle: all N - 1 boundaries, for an F16-sized and a Q8-sized program.
    #[test]
    fn the_order_token_makes_every_boundary_wait_idle_internode() {
        use railgun::plan::{plan, Rung};
        for n in [1312usize, 1408] {
            let mut p = KernelProgram {
                arch: "gfx1100".into(),
                resources: (0..n as u64)
                    .map(|i| Binding {
                        base: 0x1_0000_0000 + i * 0x1000,
                        bytes: 0x1000,
                    })
                    .collect(),
                words: Vec::new(),
                nodes: (0..n).map(|i| node("k", i as u32)).collect(),
                conditionals: Vec::new(),
                kinds: Default::default(),
                groups: Vec::new(),
            };
            let table = CacheTable::for_arch("gfx1100").unwrap();
            let before = plan(&p, &table, railgun::plan::RowPolicy::TierD);
            let waits_before = before
                .boundaries
                .iter()
                .filter(|b| b.visibility.wait_idle)
                .count();
            assert!(waits_before < n - 1, "disjoint nodes derive no hazard");
            add_order_token(
                &mut p,
                Binding {
                    base: 0x9_0000_0000,
                    bytes: 256,
                },
            );
            for policy in [
                railgun::plan::RowPolicy::TierD,
                railgun::plan::RowPolicy::UnreceiptedSystem,
            ] {
                let after = plan(&p, &table, policy);
                let tail = &after.boundaries[after.boundaries.len() - (n - 1)..];
                assert_eq!(tail.len(), n - 1);
                assert!(tail.iter().all(|b| b.visibility.wait_idle), "{policy:?}");
                if matches!(policy, railgun::plan::RowPolicy::TierD) {
                    assert!(
                        tail.iter().all(|b| b.visibility.acquire == Rung::InterNode),
                        "every boundary is WaitIdle + InterNode"
                    );
                }
            }
        }
    }
}
