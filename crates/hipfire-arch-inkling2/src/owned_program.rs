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
//!           per-layer AWQ tables) are sealed from the loader's owners (the live read must equal them) and
//!           bound with `bind_sealed_table`
//! ```
//!
//! Lowering and the G4 attach are `crate::railgun_decode::prepare_owned`'s: this module returns the witnessed
//! program only. Every refusal is a typed decline for the whole bucket (a program with an unproven node is
//! never partially executed).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hip_bridge::{memory_effects, HipError};
use hipfire_runtime::llama::WeightTensor;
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
use rdna_compute::{Gpu, GpuTensor};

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
/// Product builds read only the explicit setting and the installed pack.
fn corpus_dir(gpu: &Gpu) -> Option<PathBuf> {
    let explicit = CORPUS_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone();
    #[cfg(feature = "lab")]
    let explicit = explicit.or_else(|| {
        hipfire_config::developer_var_os("HIPFIRE_LAB_INKLING2_OWNED_CORPUS")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    explicit.or_else(|| gpu.railgun_pack_corpus_dir())
}

/// Whether a receipt corpus resolves for this process (an `index.json` in the explicitly set, lab-named or
/// installed-pack-adjacent directory). Without one every owned load declines, so the owned default does not
/// turn the allocation registry on.
pub fn corpus_available(gpu: &Gpu) -> bool {
    corpus_dir(gpu).is_some_and(|d| d.join("index.json").is_file())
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
/// be sealed and bound; every Conditional must be discharged by the bind. `expected` is the loader's own
/// content of every pointer table ([`expected_tables`]).
pub fn author_program(
    records: &[LaunchRecord],
    table: &CacheTable,
    dev: &dyn DeviceView,
    expected: &BTreeMap<u64, ExpectedTable>,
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
        let (reg, witness, bases) = seal_and_bind(&program, &images, &grids, dev, expected)?;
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

/// Prefix of every refusal that is the load's condition, not one bucket's (the pointer tables or their targets
/// are not what the loader owns): `decode_serve` turns it into a load-sticky decline.
pub const WEIGHT_TABLES: &str = "weight tables";

/// A loader-owned device interval a pointer-table entry names: an expert tensor, or one row of an AWQ matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableTarget {
    pub start: u64,
    pub len: u64,
}

/// The content of one pointer table rebuilt from the loader's owners (never from the device): entry `e` is
/// the start of owner `e`, little-endian. This is what is sealed; the live read must equal it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedTable {
    pub what: String,
    /// The table's own allocation: a standalone exact-size `hipMalloc`, never a slab view.
    pub table: Binding,
    /// The owner each entry names, in entry order.
    pub targets: Vec<TableTarget>,
    pub bytes: Vec<u8>,
}

/// Bytes of one qt44 weight `[m, k]`: `m * (k / 256) * 136`.
pub fn qt44_bytes(m: u64, k: u64) -> Option<u64> {
    if k == 0 || k % 256 != 0 {
        return None;
    }
    m.checked_mul(k / 256)?.checked_mul(136)
}

fn pointer_bytes(targets: &[TableTarget]) -> Vec<u8> {
    targets.iter().flat_map(|t| t.start.to_le_bytes()).collect()
}

fn table_shape(what: &str, table: Binding, targets: &[TableTarget]) -> Result<(), String> {
    if targets.is_empty() || table.bytes != 8 * targets.len() as u64 {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: the table holds {} bytes for {} entries",
            table.bytes,
            targets.len()
        ));
    }
    Ok(())
}

/// The expected table of a per-expert qt44 table: every owner must be exactly `m * (k / 256) * 136` bytes (so
/// the last vector load of a kernel that reads the whole tensor ends at the owner's end), non-null and 8-byte
/// aligned.
pub fn expert_table(
    what: &str,
    table: Binding,
    owners: &[TableTarget],
    m: u64,
    k: u64,
) -> Result<ExpectedTable, String> {
    let want = qt44_bytes(m, k)
        .ok_or_else(|| format!("{WEIGHT_TABLES}: {what}: [{m}, {k}] is not a qt44 shape"))?;
    table_shape(what, table, owners)?;
    for (e, o) in owners.iter().enumerate() {
        if o.len != want {
            return Err(format!(
                "{WEIGHT_TABLES}: {what}: owner {e} is {} bytes, a qt44 [{m}, {k}] tensor is {want}",
                o.len
            ));
        }
        if o.start == 0 || o.start % 8 != 0 || o.start.checked_add(o.len).is_none() {
            return Err(format!(
                "{WEIGHT_TABLES}: {what}: owner {e} starts at {:#x}",
                o.start
            ));
        }
    }
    Ok(ExpectedTable {
        what: what.into(),
        table,
        targets: owners.to_vec(),
        bytes: pointer_bytes(owners),
    })
}

/// The expected table of an AWQ row table: entry `e` is `matrix.start + e * row_bytes`, and the `n` rows must
/// tile the matrix exactly (`n * row_bytes == matrix.len`).
pub fn awq_table(
    what: &str,
    table: Binding,
    matrix: TableTarget,
    n: u64,
    row_bytes: u64,
) -> Result<ExpectedTable, String> {
    if n == 0 || row_bytes == 0 || n.checked_mul(row_bytes) != Some(matrix.len) {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: {n} rows of {row_bytes} bytes do not tile the {} byte matrix",
            matrix.len
        ));
    }
    if matrix.start == 0 || matrix.start % 8 != 0 || matrix.start.checked_add(matrix.len).is_none()
    {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: the matrix starts at {:#x}",
            matrix.start
        ));
    }
    let rows: Vec<TableTarget> = (0..n)
        .map(|e| TableTarget {
            start: matrix.start + e * row_bytes,
            len: row_bytes,
        })
        .collect();
    table_shape(what, table, &rows)?;
    Ok(ExpectedTable {
        what: what.into(),
        table,
        bytes: pointer_bytes(&rows),
        targets: rows,
    })
}

/// The live table must equal the loader's expected bytes, entry for entry.
pub fn check_table_bytes(what: &str, expected: &[u8], live: &[u8]) -> Result<(), String> {
    if expected.len() != live.len() {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: read {} bytes, expected {}",
            live.len(),
            expected.len()
        ));
    }
    let word = |c: &[u8]| u64::from_le_bytes(c.try_into().expect("8 bytes"));
    if let Some(i) = expected
        .chunks_exact(8)
        .zip(live.chunks_exact(8))
        .position(|(a, b)| a != b)
    {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: entry {i} reads {:#x}, the loader's owner is {:#x}",
            word(&live[8 * i..8 * i + 8]),
            word(&expected[8 * i..8 * i + 8])
        ));
    }
    Ok(())
}

fn weight_target(wt: &WeightTensor, m: u64, k: u64, what: &str) -> Result<TableTarget, String> {
    if wt.m as u64 != m || wt.k as u64 != k {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: the tensor is [{}, {}], not [{m}, {k}]",
            wt.m, wt.k
        ));
    }
    Ok(TableTarget {
        start: wt.buf.buf.as_ptr() as u64,
        len: wt.buf.buf.size() as u64,
    })
}

/// The standalone allocation of a pointer table; a slab view is refused (the program binds a table through its
/// whole probed allocation, never a view at an offset, even offset zero).
fn table_binding(t: &GpuTensor, what: &str) -> Result<Binding, String> {
    if t.buf.is_slab_view() || !t.buf.is_hip_allocation() {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: the pointer table is not an allocation of its own"
        ));
    }
    Ok(Binding {
        base: t.buf.as_ptr() as u64,
        bytes: t.buf.size() as u64,
    })
}

/// One AWQ matrix `[n, k]` F32 and its row size.
fn awq_matrix(t: &GpuTensor, n: u64, k: u64, what: &str) -> Result<(TableTarget, u64), String> {
    let row_bytes = 4 * k;
    if t.shape != [n as usize, k as usize] || t.buf.size() as u64 != n * row_bytes {
        return Err(format!(
            "{WEIGHT_TABLES}: {what}: the matrix is {:?} in {} bytes, not [{n}, {k}] F32",
            t.shape,
            t.buf.size()
        ));
    }
    Ok((
        TableTarget {
            start: t.buf.as_ptr() as u64,
            len: t.buf.size() as u64,
        },
        row_bytes,
    ))
}

/// Every pointer table of the load rebuilt from the loader's owners, by the table's base: per layer the gate/up
/// and down expert tables (`experts[e]` starts, owners exactly `M * (K/256) * 136` bytes) and the two AWQ row
/// tables (`matrix.start + e * row_bytes`, rows tiling the matrix).
pub fn expected_tables(
    cfg: &Inkling2Config,
    weights: &Inkling2GpuWeights,
) -> Result<BTreeMap<u64, ExpectedTable>, String> {
    let (e, inter2, n) = (
        cfg.n_embd as u64,
        2 * cfg.inter as u64,
        cfg.n_experts as u64,
    );
    let (_, phys) = crate::weights::xts_down_dims(cfg);
    let phys = phys as u64;
    let mut out: BTreeMap<u64, ExpectedTable> = BTreeMap::new();
    for (il, layer) in weights.layers.iter().enumerate() {
        let Some(x) = &layer.xts else { continue };
        if layer.experts.len() as u64 != n {
            return Err(format!(
                "{WEIGHT_TABLES}: layer {il}: {} experts, expected {n}",
                layer.experts.len()
            ));
        }
        let mut gu = Vec::with_capacity(layer.experts.len());
        let mut dn = Vec::with_capacity(layer.experts.len());
        for (ex, expert) in layer.experts.iter().enumerate() {
            gu.push(weight_target(
                &expert.gate_up,
                inter2,
                e,
                &format!("layer {il} expert {ex} gate_up"),
            )?);
            dn.push(weight_target(
                &expert.down,
                e,
                phys,
                &format!("layer {il} expert {ex} down"),
            )?);
        }
        let (gu_awq, gu_row) = awq_matrix(&x.gu_awq, n, e, &format!("layer {il} gate_up AWQ"))?;
        let (dn_awq, dn_row) = awq_matrix(&x.down_awq, n, phys, &format!("layer {il} down AWQ"))?;
        let tables = [
            expert_table(
                &format!("layer {il} gate_up pointers"),
                table_binding(&x.gu_ptrs, &format!("layer {il} gate_up pointers"))?,
                &gu,
                inter2,
                e,
            )?,
            expert_table(
                &format!("layer {il} down pointers"),
                table_binding(&x.down_ptrs, &format!("layer {il} down pointers"))?,
                &dn,
                e,
                phys,
            )?,
            awq_table(
                &format!("layer {il} gate_up AWQ pointers"),
                table_binding(&x.gu_awq_ptrs, &format!("layer {il} gate_up AWQ pointers"))?,
                gu_awq,
                n,
                gu_row,
            )?,
            awq_table(
                &format!("layer {il} down AWQ pointers"),
                table_binding(&x.down_awq_ptrs, &format!("layer {il} down AWQ pointers"))?,
                dn_awq,
                n,
                dn_row,
            )?,
        ];
        for t in tables {
            let base = t.table.base;
            if let Some(prev) = out.insert(base, t) {
                return Err(format!(
                    "{WEIGHT_TABLES}: {}: two tables at {base:#x}",
                    prev.what
                ));
            }
        }
    }
    Ok(out)
}

/// Seal one table from the loader's expected bytes after the live read equals them. Every target is probed:
/// its whole extent must lie in the probed allocation, which the seal registers as an immutable pointee.
/// Nothing here reads a pointer from the device and trusts it.
fn seal_expected_table(
    registry: &SealedTableRegistry,
    alloc: Binding,
    entries: u32,
    et: &ExpectedTable,
    dev: &dyn DeviceView,
) -> Result<(), String> {
    if et.table != alloc {
        return Err(format!(
            "{WEIGHT_TABLES}: {}: the program's table is {:#x}+{}, the loader's {:#x}+{}",
            et.what, alloc.base, alloc.bytes, et.table.base, et.table.bytes
        ));
    }
    let need = entries as usize * 8;
    if need == 0 || need > et.bytes.len() {
        return Err(format!(
            "{WEIGHT_TABLES}: {}: a launch reads {entries} entries of a {}-entry table",
            et.what,
            et.targets.len()
        ));
    }
    let expected = &et.bytes[..need];
    let live = dev.read(alloc, need)?;
    check_table_bytes(&et.what, expected, &live)?;
    let mut pointees: BTreeMap<u64, Binding> = BTreeMap::new();
    for (i, t) in et.targets[..entries as usize].iter().enumerate() {
        let b = dev.probe(t.start)?;
        let end = t.start.checked_add(t.len);
        let inside = t.start >= b.base
            && end.is_some_and(|end| end <= b.base.saturating_add(b.bytes))
            && t.len > 0;
        if !inside {
            return Err(format!(
                "{WEIGHT_TABLES}: {}: entry {i} spans {:#x}+{}, outside its allocation {:#x}+{}",
                et.what, t.start, t.len, b.base, b.bytes
            ));
        }
        pointees.insert(b.base, b);
    }
    let list: Vec<Pointee> = pointees.values().map(|b| Pointee::immutable(*b)).collect();
    registry
        .seal_with(alloc, entries, expected, &list, 1, NullEntries::Refuse)
        .map(|_| ())
        .map_err(|e| format!("seal table {:#x}: {e}", alloc.base))
}

/// Seal every pointer table a certified `sealed_table` node reads and run the checked bind over the whole
/// program (the Raon `seal_and_bind` pattern).
///
/// * The table allocation and its entry count come from the program (the largest bound any launch carries); a
///   zero bound is vacuous. A table argument pointing into its allocation with a nonzero bound is refused.
/// * The table must be one the loader owns (`expected`, by base): its sealed content is the bytes rebuilt from
///   the loader's owners, required to equal the bounded live read, entry for entry. Every target is registered
///   as an immutable pointee (the loaded weights, which the load never writes); the bind proves no node of the
///   program writes any of them, a weight-slab parent included (the pointee is the whole slab).
/// * No entry is null: the expected bytes have none.
fn seal_and_bind(
    program: &KernelProgram,
    images: &[Vec<u8>],
    grids: &[[u32; 3]],
    dev: &dyn DeviceView,
    expected: &BTreeMap<u64, ExpectedTable>,
) -> Result<
    (
        SealedTableRegistry,
        railgun::sealed_table::SealedTableWitness,
        Vec<u64>,
    ),
    String,
> {
    let mut want: BTreeMap<u32, u32> = BTreeMap::new();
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
            let entries = want.entry(res.0).or_insert(0);
            *entries = (*entries).max(bound);
        }
    }
    let registry = SealedTableRegistry::new();
    let mut bases = Vec::new();
    for (res, entries) in want {
        let alloc = *program
            .resources
            .get(res as usize)
            .ok_or_else(|| format!("unknown table resource {res}"))?;
        let et = expected.get(&alloc.base).ok_or_else(|| {
            format!(
                "{WEIGHT_TABLES}: table resource {:#x}+{} is not a pointer table the loader owns",
                alloc.base, alloc.bytes
            )
        })?;
        seal_expected_table(&registry, alloc, entries, et, dev)?;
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
    let expected = expected_tables(cfg, weights)?;
    let mut authored = author_program(&records, &table, &view, &expected)?;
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

    // ----------------------------------------------- expected tables (change 4)

    const TABLE: u64 = 0x7400_0000;
    const SLAB: u64 = 0x7500_0000;
    const SLAB_BYTES: u64 = 0x10_0000;
    /// A qt44 `[16, 256]` tensor: `16 * 1 * 136`.
    const TENSOR: u64 = 2176;

    fn table_binding() -> Binding {
        Binding {
            base: TABLE,
            bytes: 32,
        }
    }

    fn owners() -> Vec<TableTarget> {
        (0..4)
            .map(|i| TableTarget {
                start: SLAB + 0x1000 * (i + 1),
                len: TENSOR,
            })
            .collect()
    }

    fn expert(owners: &[TableTarget]) -> Result<ExpectedTable, String> {
        expert_table("layer 0 gate_up pointers", table_binding(), owners, 16, 256)
    }

    struct FakeDev {
        content: Vec<u8>,
        allocs: Vec<Binding>,
    }

    impl DeviceView for FakeDev {
        fn probe(&self, addr: u64) -> Result<Binding, String> {
            self.allocs
                .iter()
                .copied()
                .find(|b| addr >= b.base && addr < b.base + b.bytes)
                .ok_or_else(|| format!("no allocation at {addr:#x}"))
        }
        fn read(&self, allocation: Binding, len: usize) -> Result<Vec<u8>, String> {
            if !self.allocs.contains(&allocation) {
                return Err(format!("{:#x} is not an allocation", allocation.base));
            }
            self.content
                .get(..len)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| "short read".into())
        }
    }

    fn dev(content: &[u8]) -> FakeDev {
        FakeDev {
            content: content.to_vec(),
            allocs: vec![
                table_binding(),
                Binding {
                    base: SLAB,
                    bytes: SLAB_BYTES,
                },
            ],
        }
    }

    fn sealed(entries: u32, d: &FakeDev) -> Result<usize, String> {
        let et = expert(&owners())?;
        let registry = SealedTableRegistry::new();
        seal_expected_table(&registry, table_binding(), entries, &et, d)?;
        Ok(registry.len())
    }

    #[test]
    fn qt44_bytes_are_the_loader_shapes() {
        // The M1 launchers' two shapes (Mini: n_embd 2304, inter 1152 padded to 1280).
        assert_eq!(qt44_bytes(2 * 1152, 2304), Some(2_820_096));
        assert_eq!(qt44_bytes(2304, 1280), Some(1_566_720));
        assert_eq!(qt44_bytes(16, 256), Some(TENSOR));
        assert_eq!(qt44_bytes(16, 255), None);
        assert_eq!(qt44_bytes(16, 0), None);
        assert_eq!(qt44_bytes(u64::MAX, 512), None);
    }

    #[test]
    fn an_expert_table_is_the_owners_starts_and_needs_exact_lengths() {
        let o = owners();
        let et = expert(&o).expect("clean control");
        let want: Vec<u8> = o.iter().flat_map(|t| t.start.to_le_bytes()).collect();
        assert_eq!(et.bytes, want);
        assert_eq!(et.targets, o);
        // An owner one byte over, one byte under, null, or misaligned is refused.
        let edits: [fn(&mut TableTarget); 4] = [
            |t| t.len += 1,
            |t| t.len -= 1,
            |t| t.start = 0,
            |t| t.start += 1,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut bad = o.clone();
            edit(&mut bad[i]);
            let e = expert(&bad).expect_err("off identity");
            assert!(e.starts_with(WEIGHT_TABLES), "{e}");
        }
        // A table that does not hold one entry per owner.
        let e = expert_table(
            "t",
            Binding {
                base: TABLE,
                bytes: 24,
            },
            &o,
            16,
            256,
        )
        .unwrap_err();
        assert!(e.contains("24 bytes for 4 entries"), "{e}");
        // A shape that is not qt44.
        assert!(expert_table("t", table_binding(), &o, 16, 250).is_err());
    }

    #[test]
    fn an_awq_table_tiles_its_matrix() {
        let matrix = TableTarget {
            start: SLAB + 0x2000,
            len: 256,
        };
        let et = awq_table("gu awq", table_binding(), matrix, 4, 64).expect("clean control");
        assert_eq!(
            et.targets.iter().map(|t| t.start).collect::<Vec<_>>(),
            [0x2000, 0x2040, 0x2080, 0x20c0].map(|o| SLAB + o)
        );
        assert!(et.targets.iter().all(|t| t.len == 64));
        // `n_experts * row_bytes != matrix.len`, either way.
        for (len, n, row) in [
            (257u64, 4u64, 64u64),
            (255, 4, 64),
            (256, 4, 65),
            (256, 0, 64),
        ] {
            let bad = TableTarget { len, ..matrix };
            assert!(awq_table("gu awq", table_binding(), bad, n, row).is_err());
        }
    }

    #[test]
    fn a_table_entry_swapped_between_two_legal_experts_is_refused() {
        let et = expert(&owners()).expect("expected");
        // Control: the live read equals the loader's bytes.
        check_table_bytes(&et.what, &et.bytes, &et.bytes).expect("clean control");
        let mut live = et.bytes.clone();
        let (a, b) = (live[8..16].to_vec(), live[16..24].to_vec());
        live[8..16].copy_from_slice(&b);
        live[16..24].copy_from_slice(&a);
        let e = check_table_bytes(&et.what, &et.bytes, &live).expect_err("swapped");
        assert!(e.starts_with(WEIGHT_TABLES) && e.contains("entry 1"), "{e}");
        // Short and long reads are refused too.
        assert!(check_table_bytes(&et.what, &et.bytes, &live[..24]).is_err());
    }

    #[test]
    fn sealing_takes_the_loaders_bytes_after_the_live_read_equals_them() {
        let et = expert(&owners()).expect("expected");
        // Control: sealed, one table.
        let d = dev(&et.bytes);
        assert_eq!(sealed(4, &d), Ok(1));
        // A bound below the table size seals the prefix only.
        assert_eq!(sealed(2, &d), Ok(1));
        // A swapped pair is refused, and nothing is sealed.
        let mut live = et.bytes.clone();
        let (a, b) = (live[0..8].to_vec(), live[24..32].to_vec());
        live[0..8].copy_from_slice(&b);
        live[24..32].copy_from_slice(&a);
        let e = sealed(4, &dev(&live)).expect_err("swapped");
        assert!(e.starts_with(WEIGHT_TABLES), "{e}");
        // A target one tensor over: entry 2 names the next tensor's start instead of its own.
        let mut live = et.bytes.clone();
        live[16..24].copy_from_slice(&(owners()[2].start + TENSOR).to_le_bytes());
        let e = sealed(4, &dev(&live)).expect_err("one tensor over");
        assert!(e.contains("entry 2"), "{e}");
        // The same table with a bound that stops before the bad entry reads only the good prefix.
        assert_eq!(sealed(2, &dev(&live)), Ok(1));
    }

    #[test]
    fn sealing_refuses_a_target_outside_its_allocation_and_a_foreign_table() {
        let et = expert(&owners()).expect("expected");
        // The probed allocation ends inside the last tensor.
        let mut d = dev(&et.bytes);
        d.allocs[1].bytes = 0x4000 + TENSOR - 1;
        let e = sealed(4, &d).expect_err("outside");
        assert!(e.contains("entry 3") && e.contains("outside"), "{e}");
        // Ending exactly at the last tensor's end is legal.
        d.allocs[1].bytes = 0x4000 + TENSOR;
        assert_eq!(sealed(4, &d), Ok(1));
        // The program's table is not the loader's table.
        let registry = SealedTableRegistry::new();
        let other = Binding {
            base: TABLE,
            bytes: 64,
        };
        let e =
            seal_expected_table(&registry, other, 4, &et, &dev(&et.bytes)).expect_err("foreign");
        assert!(e.starts_with(WEIGHT_TABLES), "{e}");
        // A launch that reads more entries than the table holds.
        let e = seal_expected_table(&registry, table_binding(), 5, &et, &dev(&et.bytes))
            .expect_err("past");
        assert!(e.contains("5 entries"), "{e}");
        assert!(registry.is_empty());
    }
}
