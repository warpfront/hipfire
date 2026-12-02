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
//! bind      expert M1 gu / down (table @0, bound +68), situ rotate (@24, +80) and route prod (@16, +48; or, in
//!           the lab fused route closure, the one-launch row @80, +112; the 48 per-layer AWQ tables either way)
//!           are sealed from the loader's owners (the live read must equal them) and bound with
//!           `bind_sealed_table`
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
use railgun_corpus::provision::{self as corpus_provision, ProvisionSpec};
use rdna_compute::owned_subst::{OwnedArch, OwnedSubstSet, OwnedTables, RouteRowMode, Subst};
use rdna_compute::plan_sink::{take_declared_words, PlanSink, PlannedOp};
use rdna_compute::railgun_window::{local_corpus_dir, WindowCorpus};
use rdna_compute::{DType, Gpu, GpuTensor};

use crate::config::Inkling2Config;
use crate::decode_step::{enqueue_decode_body, DecodeArena, DecodeStepPlan};
use crate::gpu::{Inkling2GpuState, Inkling2GpuWeights};

static CORPUS_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The corpus program of the F16-KV owned program of exact gfx1100 (`railgun-jit-corpus from-cache --program`).
pub const PROGRAM_F16: &str = "inkling2-owned-decode-f16-gfx1100";
/// The corpus program of the Q8_0-KV owned program of exact gfx1100.
pub const PROGRAM_Q8: &str = "inkling2-owned-decode-q8-gfx1100";
/// The corpus program of the F16-KV owned program of exact gfx1151 (lab).
pub const PROGRAM_F16_GFX1151: &str = "inkling2-owned-decode-f16-gfx1151";
/// The corpus program of the Q8_0-KV owned program of exact gfx1151 (lab).
pub const PROGRAM_Q8_GFX1151: &str = "inkling2-owned-decode-q8-gfx1151";
/// The corpus program of the F16-KV owned program of exact gfx1201 (lab).
pub const PROGRAM_F16_GFX1201: &str = "inkling2-owned-decode-f16-gfx1201";
/// The corpus program of the Q8_0-KV owned program of exact gfx1201 (lab).
pub const PROGRAM_Q8_GFX1201: &str = "inkling2-owned-decode-q8-gfx1201";

/// The lab route-row A/B corpus programs (`HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED=1`): the owned lists with
/// the route-row pair replaced by the guarded fused node, exact gfx1100 and gfx1201.
pub const PROGRAM_F16_FUSED_GFX1100: &str = "inkling2-owned-decode-f16-fused-gfx1100";
pub const PROGRAM_Q8_FUSED_GFX1100: &str = "inkling2-owned-decode-q8-fused-gfx1100";
pub const PROGRAM_F16_FUSED_GFX1201: &str = "inkling2-owned-decode-f16-fused-gfx1201";
pub const PROGRAM_Q8_FUSED_GFX1201: &str = "inkling2-owned-decode-q8-fused-gfx1201";

/// The corpus programs of a load whose routed gate/up experts are native qt49 (`MQ3G256V2`): the qt44 program with
/// the gate/up M1 node `moe_grouped_qt44_a8_sym_m1_gu` replaced by `moe_grouped_qt49_a8_sym_m1_gu` (module
/// `moe_grouped_qt49_a8_sym_m1`). The qt44 programs above are untouched, so a qt44 artifact never names, loads or
/// builds a qt49 object.
pub const PROGRAM_F16_GU49: &str = "inkling2-owned-decode-f16-gu49-gfx1100";
pub const PROGRAM_Q8_GU49: &str = "inkling2-owned-decode-q8-gu49-gfx1100";
pub const PROGRAM_F16_GU49_GFX1151: &str = "inkling2-owned-decode-f16-gu49-gfx1151";
pub const PROGRAM_Q8_GU49_GFX1151: &str = "inkling2-owned-decode-q8-gu49-gfx1151";
pub const PROGRAM_F16_GU49_GFX1201: &str = "inkling2-owned-decode-f16-gu49-gfx1201";
pub const PROGRAM_Q8_GU49_GFX1201: &str = "inkling2-owned-decode-q8-gu49-gfx1201";
/// The qt49 gate/up route-row A/B programs (the fused node in place of the pair), exact gfx1100 and gfx1201.
pub const PROGRAM_F16_FUSED_GU49_GFX1100: &str = "inkling2-owned-decode-f16-fused-gu49-gfx1100";
pub const PROGRAM_Q8_FUSED_GU49_GFX1100: &str = "inkling2-owned-decode-q8-fused-gu49-gfx1100";
pub const PROGRAM_F16_FUSED_GU49_GFX1201: &str = "inkling2-owned-decode-f16-fused-gu49-gfx1201";
pub const PROGRAM_Q8_FUSED_GU49_GFX1201: &str = "inkling2-owned-decode-q8-fused-gu49-gfx1201";

/// The corpus program of a load's KV codec and gate/up wire (`gu_qt49`: the load's gate_up experts are qt49 in at
/// least one layer, [`gu_qt49_load`]) on `arch`; under the lab fused route-row switch the fused list (its node
/// set names the fused kernel the owned scope launches).
pub fn program_id(arch: OwnedArch, kv_f16: bool, gu_qt49: bool) -> &'static str {
    if rdna_compute::inkling2_fuse_row::route_row_fused_selected() {
        match (arch, kv_f16, gu_qt49) {
            (OwnedArch::Gfx1100, true, false) => return PROGRAM_F16_FUSED_GFX1100,
            (OwnedArch::Gfx1100, false, false) => return PROGRAM_Q8_FUSED_GFX1100,
            (OwnedArch::Gfx1201, true, false) => return PROGRAM_F16_FUSED_GFX1201,
            (OwnedArch::Gfx1201, false, false) => return PROGRAM_Q8_FUSED_GFX1201,
            (OwnedArch::Gfx1100, true, true) => return PROGRAM_F16_FUSED_GU49_GFX1100,
            (OwnedArch::Gfx1100, false, true) => return PROGRAM_Q8_FUSED_GU49_GFX1100,
            (OwnedArch::Gfx1201, true, true) => return PROGRAM_F16_FUSED_GU49_GFX1201,
            (OwnedArch::Gfx1201, false, true) => return PROGRAM_Q8_FUSED_GU49_GFX1201,
            (OwnedArch::Gfx1151, _, _) => {}
        }
    }
    match (arch, kv_f16, gu_qt49) {
        (OwnedArch::Gfx1100, true, false) => PROGRAM_F16,
        (OwnedArch::Gfx1100, false, false) => PROGRAM_Q8,
        (OwnedArch::Gfx1151, true, false) => PROGRAM_F16_GFX1151,
        (OwnedArch::Gfx1151, false, false) => PROGRAM_Q8_GFX1151,
        (OwnedArch::Gfx1201, true, false) => PROGRAM_F16_GFX1201,
        (OwnedArch::Gfx1201, false, false) => PROGRAM_Q8_GFX1201,
        (OwnedArch::Gfx1100, true, true) => PROGRAM_F16_GU49,
        (OwnedArch::Gfx1100, false, true) => PROGRAM_Q8_GU49,
        (OwnedArch::Gfx1151, true, true) => PROGRAM_F16_GU49_GFX1151,
        (OwnedArch::Gfx1151, false, true) => PROGRAM_Q8_GU49_GFX1151,
        (OwnedArch::Gfx1201, true, true) => PROGRAM_F16_GU49_GFX1201,
        (OwnedArch::Gfx1201, false, true) => PROGRAM_Q8_GU49_GFX1201,
    }
}

/// Lab: the receipt corpus directory the owned program's hipcc nodes resolve their facts from (a
/// `railgun-jit-corpus from-cache --program inkling2-owned-decode-{f16,q8}-gfx1100` build). Without it the
/// installed pack's, then the per-user one ([`CorpusCandidates`]) is used.
pub fn set_corpus_dir(dir: impl Into<PathBuf>) {
    *CORPUS_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.into());
}

/// The explicitly named corpus directory (lab only): `HIPFIRE_LAB_INKLING2_OWNED_CORPUS` (for a process whose
/// launcher, the daemon or `inkling_kld`, cannot call [`set_corpus_dir`]), else [`set_corpus_dir`]'s. Product
/// builds have neither: they read the installed pack's corpus and the per-user one.
fn explicit_corpus_dir() -> Option<PathBuf> {
    #[cfg(feature = "lab")]
    if let Some(env) = hipfire_config::developer_var_os("HIPFIRE_LAB_INKLING2_OWNED_CORPUS")
        .filter(|v| !v.is_empty())
    {
        return Some(PathBuf::from(env));
    }
    CORPUS_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The places the owned program's receipt corpus can come from, in Raon's discovery order.
#[derive(Clone, Copy, Debug)]
pub struct CorpusCandidates<'a> {
    /// The lab environment variable, else [`set_corpus_dir`]. When set it is the only candidate: it must
    /// hold a corpus (a named directory without one is never papered over by another source).
    pub explicit: Option<&'a Path>,
    /// The directory beside the installed kernel pack.
    pub pack: Option<&'a Path>,
    /// The per-user directories a first-load build publishes to (one per codec program).
    pub local: &'a [PathBuf],
    /// Whether `railgun-jit-corpus` is locatable: a corpus can be built on first load.
    pub binary: bool,
}

/// What [`resolve_corpus`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorpusSource {
    /// This directory holds a corpus (`index.json`).
    Found(PathBuf),
    /// No directory holds one, but the corpus tool is locatable: the first load builds the per-user one.
    Provisionable,
    /// No corpus and none can be built: every owned load would decline.
    Absent(String),
}

/// The decision behind the owned program's corpus: the explicit directory when named (it must hold a
/// corpus), else the first of the installed pack's and the per-user directories that holds one, else
/// [`CorpusSource::Provisionable`] when the tool is locatable. Pure over `has_index`.
pub fn resolve_corpus(c: &CorpusCandidates<'_>, has_index: &dyn Fn(&Path) -> bool) -> CorpusSource {
    if let Some(d) = c.explicit {
        return if has_index(d) {
            CorpusSource::Found(d.to_path_buf())
        } else {
            CorpusSource::Absent(format!(
                "no receipt corpus: the explicitly named directory {} holds no {}",
                d.display(),
                railgun_corpus::CORPUS_INDEX
            ))
        };
    }
    if let Some(d) = c
        .pack
        .into_iter()
        .chain(c.local.iter().map(PathBuf::as_path))
        .find(|d| has_index(d))
    {
        return CorpusSource::Found(d.to_path_buf());
    }
    if c.binary {
        return CorpusSource::Provisionable;
    }
    CorpusSource::Absent(format!(
        "no receipt corpus: none beside the installed kernel pack or in the per-user cache, and {} was not \
         found beside the executable, in $HIPFIRE_HOME/bin or on PATH",
        corpus_provision::BINARY
    ))
}

fn has_index(dir: &Path) -> bool {
    dir.join(railgun_corpus::CORPUS_INDEX).is_file()
}

fn locate_corpus_tool() -> Option<PathBuf> {
    let home_bin = hipfire_config::hipfire_home().ok().map(|h| h.join("bin"));
    corpus_provision::locate_default_binary(home_bin.as_deref())
}

/// The per-user corpus directory of a codec program of `arch`: `<cache root>/railgun-corpus/<program id>`.
/// Named by program, not arch: a publication replaces its directory wholesale, so the codec programs and the
/// Raon decode program (which owns `<cache root>/railgun-corpus/<arch>`) must not share one.
fn local_dir(hot_dir: &Path, arch: OwnedArch, kv_f16: bool, gu_qt49: bool) -> PathBuf {
    local_corpus_dir(hot_dir, program_id(arch, kv_f16, gu_qt49))
}

/// The per-user corpus directories a load with codec `kv_f16` and gate/up wire `gu_qt49` may resolve its corpus
/// from; `None` on either axis spans both values (the registry prelude knows neither). Order: F16 before Q8, qt44
/// before qt49.
fn local_dirs(
    hot_dir: &Path,
    arch: OwnedArch,
    kv_f16: Option<bool>,
    gu_qt49: Option<bool>,
) -> Vec<PathBuf> {
    let mut v = Vec::new();
    for f16 in [true, false] {
        for gu in [false, true] {
            if kv_f16.is_none_or(|k| k == f16) && gu_qt49.is_none_or(|w| w == gu) {
                v.push(local_dir(hot_dir, arch, f16, gu));
            }
        }
    }
    v
}

/// Where this process's owned program corpus comes from. `kv_f16` is the load's codec and `gu_qt49` its gate/up
/// wire; `None` (the registry prelude, which runs before either is read) looks in every per-user directory of the
/// arch. The corpus tool is looked up here; a caller that also runs it ([`ensure_corpus`]) locates it once and
/// uses [`corpus_source_with`], so what it decided on and what it spawns can never differ.
pub fn corpus_source(gpu: &Gpu, kv_f16: Option<bool>, gu_qt49: Option<bool>) -> CorpusSource {
    corpus_source_with(gpu, kv_f16, gu_qt49, locate_corpus_tool().is_some())
}

/// [`corpus_source`] with the corpus tool's lookup result (`binary`) supplied by the caller.
pub fn corpus_source_with(
    gpu: &Gpu,
    kv_f16: Option<bool>,
    gu_qt49: Option<bool>,
    binary: bool,
) -> CorpusSource {
    let arch = match owned_arch(gpu) {
        Ok(a) => a,
        Err(why) => return CorpusSource::Absent(why),
    };
    let ctx = gpu.railgun_provision_context();
    let local = local_dirs(&ctx.hot_dir, arch, kv_f16, gu_qt49);
    let explicit = explicit_corpus_dir();
    let pack = gpu.railgun_pack_corpus_dir();
    resolve_corpus(
        &CorpusCandidates {
            explicit: explicit.as_deref(),
            pack: pack.as_deref(),
            local: &local,
            binary,
        },
        &has_index,
    )
}

/// The checked node list of corpus program `id` (`railgun-jit-corpus from-cache --program`): the same file
/// the subcommand embeds, so what is compiled before the spawn is what it requires.
fn program_list(id: &str) -> Option<&'static str> {
    macro_rules! list {
        ($f:literal) => {
            include_str!(concat!("../../railgun-jitcorpus/programs/", $f, ".jsonl"))
        };
    }
    Some(match id {
        PROGRAM_F16 => list!("inkling2-owned-decode-f16-gfx1100"),
        PROGRAM_Q8 => list!("inkling2-owned-decode-q8-gfx1100"),
        PROGRAM_F16_GFX1151 => list!("inkling2-owned-decode-f16-gfx1151"),
        PROGRAM_Q8_GFX1151 => list!("inkling2-owned-decode-q8-gfx1151"),
        PROGRAM_F16_GFX1201 => list!("inkling2-owned-decode-f16-gfx1201"),
        PROGRAM_Q8_GFX1201 => list!("inkling2-owned-decode-q8-gfx1201"),
        PROGRAM_F16_FUSED_GFX1100 => list!("inkling2-owned-decode-f16-fused-gfx1100"),
        PROGRAM_Q8_FUSED_GFX1100 => list!("inkling2-owned-decode-q8-fused-gfx1100"),
        PROGRAM_F16_FUSED_GFX1201 => list!("inkling2-owned-decode-f16-fused-gfx1201"),
        PROGRAM_Q8_FUSED_GFX1201 => list!("inkling2-owned-decode-q8-fused-gfx1201"),
        PROGRAM_F16_GU49 => list!("inkling2-owned-decode-f16-gu49-gfx1100"),
        PROGRAM_Q8_GU49 => list!("inkling2-owned-decode-q8-gu49-gfx1100"),
        PROGRAM_F16_GU49_GFX1151 => list!("inkling2-owned-decode-f16-gu49-gfx1151"),
        PROGRAM_Q8_GU49_GFX1151 => list!("inkling2-owned-decode-q8-gu49-gfx1151"),
        PROGRAM_F16_GU49_GFX1201 => list!("inkling2-owned-decode-f16-gu49-gfx1201"),
        PROGRAM_Q8_GU49_GFX1201 => list!("inkling2-owned-decode-q8-gu49-gfx1201"),
        PROGRAM_F16_FUSED_GU49_GFX1100 => list!("inkling2-owned-decode-f16-fused-gu49-gfx1100"),
        PROGRAM_Q8_FUSED_GU49_GFX1100 => list!("inkling2-owned-decode-q8-fused-gu49-gfx1100"),
        PROGRAM_F16_FUSED_GU49_GFX1201 => list!("inkling2-owned-decode-f16-fused-gu49-gfx1201"),
        PROGRAM_Q8_FUSED_GU49_GFX1201 => list!("inkling2-owned-decode-q8-fused-gu49-gfx1201"),
        _ => return None,
    })
}

/// The distinct `(symbol, module)` kernel nodes of corpus program `id`, first-seen order: every module the
/// receipt-corpus build requires a hot cache entry for (fill nodes name no module).
pub fn program_nodes(id: &str) -> Result<Vec<(String, String)>, String> {
    let list = program_list(id).ok_or_else(|| format!("unknown corpus program `{id}`"))?;
    let mut nodes: Vec<(String, String)> = Vec::new();
    for (n, line) in list.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("{id} line {}: {e}", n + 1))?;
        if v.get("kind").and_then(|k| k.as_str()) != Some("kernel") {
            continue;
        }
        let field = |name: &str| {
            v.get(name)
                .and_then(|s| s.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| format!("{id} line {}: kernel node has no {name}", n + 1))
        };
        let node = (field("symbol")?, field("module")?);
        if !nodes.contains(&node) {
            nodes.push(node);
        }
    }
    Ok(nodes)
}

/// Make the corpus of `source` exist and the program's kernels loaded. An absent corpus is its reason (the
/// owned route declines; nothing is compiled). Every other path first runs `prepare` over the program's nodes
/// ([`program_nodes`] of `spec.program`), whether the corpus directory already exists (explicit, beside the
/// installed pack, or a per-user one) or is about to be built: the program is collected in plan mode next,
/// where a first-time compile is refused, and which modules a warm token compiled depends on the routes it
/// took (railgun's copy and fill, and any producer another route replaced, are never in it). A provisionable
/// corpus is then built by `railgun-jit-corpus from-cache` for `spec` (blocking, at most `timeout`; the outcome
/// is recorded per cache fingerprint, so a refusal is not re-run by the next process), which refuses a program
/// with any node whose module has no hot cache entry. A failing `prepare` is the decline reason, naming the
/// module; nothing is spawned or recorded.
pub fn ensure_corpus_with(
    source: CorpusSource,
    spec: &ProvisionSpec,
    binary: Option<&Path>,
    timeout: std::time::Duration,
    prepare: &mut dyn FnMut(&[(String, String)]) -> Result<(), String>,
) -> Result<PathBuf, String> {
    if let CorpusSource::Absent(why) = source {
        return Err(why);
    }
    let nodes = program_nodes(&spec.program).map_err(|e| format!("inkling2 owned: {e}"))?;
    prepare(&nodes).map_err(|e| {
        format!("inkling2 owned: the program's kernels could not be compiled and loaded: {e}")
    })?;
    match source {
        CorpusSource::Found(dir) => Ok(dir),
        CorpusSource::Absent(why) => Err(why),
        CorpusSource::Provisionable => {
            eprintln!(
                "[inkling2-owned] building the local receipt corpus for this install (first load, once): {}",
                spec.out_dir.display()
            );
            match corpus_provision::provision(spec, binary, timeout) {
                Ok(done) => {
                    eprintln!(
                        "[inkling2-owned] local receipt corpus built in {} ms: {}",
                        done.millis,
                        done.out_dir.display()
                    );
                    Ok(done.out_dir)
                }
                Err(why) => Err(format!("no receipt corpus: the local build failed: {why}")),
            }
        }
    }
}

/// Before every owned program build: compile and load every module of the load's corpus program and railgun's
/// transport kernels (whether or not a corpus directory already exists, so nothing is first compiled inside the
/// plan-mode collection that follows), and when no corpus resolves build the per-user one. `Err` is the
/// load-sticky decline reason (a failure, timeout or missing tool): the retained PM4 route serves, never an
/// error.
pub fn ensure_corpus(gpu: &mut Gpu, kv_f16: bool, gu_qt49: bool) -> Result<PathBuf, String> {
    let arch = owned_arch(gpu)?;
    let ctx = gpu.railgun_provision_context();
    let out_dir = local_dir(&ctx.hot_dir, arch, kv_f16, gu_qt49);
    let spec = ProvisionSpec {
        arch: ctx.arch,
        program: program_id(arch, kv_f16, gu_qt49).to_owned(),
        toolchain_id: ctx.toolchain_id,
        hot_dir: ctx.hot_dir,
        pack_dir: ctx.installed_pack_dir,
        out_dir,
    };
    let binary = locate_corpus_tool();
    let source = corpus_source_with(gpu, Some(kv_f16), Some(gu_qt49), binary.is_some());
    ensure_corpus_with(
        source,
        &spec,
        binary.as_deref(),
        corpus_provision::TIMEOUT,
        &mut |nodes| {
            gpu.railgun_corpus_program_modules(nodes)?;
            gpu.railgun_transport_digests().map(|_| ())
        },
    )
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ----------------------------------------------------------------- manifest

/// The approved per-token launch census of the owned program, by symbol (the mix family collapsed to the key
/// [`MIX_FAMILY`]): M4B1's ordered occurrence manifest with the S2 substitutions applied. F16 1264, Q8 1360
/// (the router `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair, 48 each, is the one PM twin node
/// [`ROUTER_TWIN`], 48).
pub const MIX_FAMILY: &str = "inkling2_fz_mix_norm_rot_*_pm_*_gfx1100";

/// The router convert + SET twin's symbol (pinned object `rdna_compute::owned_pm_objects::ROUTER_GFX1100`).
pub const ROUTER_TWIN: &str = "inkling2_router_f16_set_pm_gfx1100";

pub fn approved_census(kv_f16: bool) -> BTreeMap<String, usize> {
    approved_census_for(
        kv_f16,
        rdna_compute::inkling2_fuse_row::route_row_fused_selected(),
    )
}

/// [`approved_census`] with the route-row seam explicit: `route_row_fused` swaps the owned pair
/// (`topk` + `prod`, 48 each) for the one guarded fused node (48): F16 1216, Q8 1312.
pub fn approved_census_for(kv_f16: bool, route_row_fused: bool) -> BTreeMap<String, usize> {
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    let mut put = |s: &str, n: usize| {
        m.insert(s.to_owned(), n);
    };
    put("gemv_mq4g256v2", 289);
    put(MIX_FAMILY, 169);
    // The F32 down twin serves the 8 dynamic conv-tap launches, the compact-F16 twin the 48 controller
    // downs (24 at P=3, 24 at P=1); the blend twin's gain / forget are the compact F16 backing too.
    put("inkling2_hilo_down_pm_gfx1100", 8);
    put("inkling2_hilo_down_h_pm_gfx1100", 48);
    put("inkling2_hilo_blend_pm_gfx1100", 48);
    put("inkling2_gemm_hilo_f32_r1_own_gfx11", 48);
    put("inkling2_fz_conv_res_f32", 96);
    put("ffn_moe_combine_f32", 48);
    put("ffn_situ_grouped_rotate_i8_gfx1201", 48);
    put(ROUTER_TWIN, 48);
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
    if route_row_fused {
        put("inkling2_fz_route_row_f32_own_gfx11", 48);
    } else {
        put("inkling2_fz_route_topk_own_gfx11", 48);
        put("inkling2_fz_route_prod_own_gfx11", 48);
    }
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

/// The mix family key of the exact-gfx1151 census (the 11 Halo PM twins).
pub const MIX_FAMILY_GFX1151: &str = "inkling2_fz_mix_norm_rot_*_pm_*_gfx1151";

/// The mix family key of the exact-gfx1201 census (the 11 R9700 PM twins).
pub const MIX_FAMILY_GFX1201: &str = "inkling2_fz_mix_norm_rot_*_pm_*_gfx1201";

/// The approved per-token census of the CLOSED R9700 body (the r9cov census, `CENSUS.md` section 4): the 319
/// (F16) / 415 (Q8) real Proven launches of the stock body, the 169-launch mix PM family, and every family
/// that is Unknown on the stock body replaced by its closure object (flat FA2 partial, own attention post,
/// flat hi/lo r1 and blend, flat segs), with the experts (M1) and the situ rotate keeping the objects the
/// Redline tape already runs. `fused_route` selects the route-row object: the one-launch guarded fused row
/// (F16 976 launches, Q8 1,072) or the owned top-k + producer pair (F16 1,024, Q8 1,120), which is what the
/// owned scope emits today ([`approved_census_on`]).
pub fn approved_census_gfx1201(kv_f16: bool, fused_route: bool) -> BTreeMap<String, usize> {
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    let mut put = |s: &str, n: usize| {
        m.insert(s.to_owned(), n);
    };
    put(MIX_FAMILY_GFX1201, 169);
    put("copy_rows_strided_f32", 26);
    put("ffn_moe_combine_f32_w2", 48);
    put("gemm_f16_wmma_n16_gfx12", 48);
    put("inkling2_attn_fa2_merge_pos_gfx1201", 48);
    put("inkling2_fz_conv_res_f32", 48);
    put("inkling2_fz_gate_rot_f32", 48);
    put("inkling2_fz_gemv_conv_res", 48);
    put("gemv_mq4g256v2_multirow_r2", 1);
    put("inkling2_embed_qt44_rows", 1);
    put("rmsnorm_f32", 1);
    put("mq_rotate_x", 1);
    put("logit_softcap_f32", 1);
    put(
        if kv_f16 {
            "inkling2_attn_fa2_partial_pos_flat_gfx1201"
        } else {
            "inkling2_attn_fa2_partial_pos_flat_gfx1201_q8"
        },
        48,
    );
    put("inkling2_fz_attn_post_decode_f32_own_gfx11", 48);
    put("inkling2_gemm_hilo_f32_r1_flat_gfx12", 56);
    put("inkling2_gemm_hilo_h16_r1_flat_gfx12", 48);
    put("inkling2_control_up_blend_hilo_flat_gfx12", 48);
    put("inkling2_fz_gemv_mq4v2_segs_flat", 48);
    if fused_route {
        put("inkling2_fz_route_row_f32_own_gfx11", 48);
    } else {
        put("inkling2_fz_route_topk_own_gfx11", 48);
        put("inkling2_fz_route_prod_own_gfx11", 48);
    }
    put("moe_grouped_qt44_a8_sym_m1_gu", 48);
    put("moe_grouped_qt44_a8_sym_m1_down", 48);
    put("ffn_situ_grouped_rotate_i8_gfx1201", 48);
    if !kv_f16 {
        put("kv_cache_write_q8_0_ring", 80);
        put("kv_cache_write_q8_0", 16);
    }
    m
}

/// The approved per-token census of the program `arch` owns. gfx1100: [`approved_census`]. gfx1151: the
/// CLOSED Halo body of the halod census (F16 1,024 launches, Q8 1,120): every family that is Unknown on the
/// stock Halo body replaced by its closure object (partial / post / sink / route pair / experts M1 are the
/// own objects; hi/lo down+blend and segs are the by-value flattened objects), the route row split into
/// topk + prod, and the router projection's `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair replaced by the
/// one-launch PM router twin (48 launches per token instead of 96). A collected body that still holds a stock
/// hipcc symbol of an open family, or the incumbent router pair, fails this check.
pub fn approved_census_on(arch: OwnedArch, kv_f16: bool) -> BTreeMap<String, usize> {
    approved_census_route(arch, kv_f16, RouteRowMode::Split)
}

/// [`approved_census_on`] for the route-row closure `route` (the registered tables' mode,
/// [`OwnedTables::route_row_mode`]): exact gfx1201 under [`RouteRowMode::Fused`] counts the one-launch guarded
/// row instead of the topk + prod pair ([`approved_census_gfx1201`] with `fused_route`); gfx1100's census
/// follows the route-row switch itself ([`approved_census`]) and gfx1151 has no fused closure, so `route` does
/// not change either. The substitution set is the arch's scope set ([`OwnedArch::scope_substs`]).
pub fn approved_census_route(
    arch: OwnedArch,
    kv_f16: bool,
    route: RouteRowMode,
) -> BTreeMap<String, usize> {
    approved_census_route_with(arch, kv_f16, route, arch.scope_substs())
}

/// [`approved_census_on`] for an explicit substitution set of `arch`: on gfx1151 the router seam of `set`
/// decides between the one PM router twin (48) and the incumbent `convert_f32_to_f16` + `gemm_mw16_set_wmma`
/// pair (48 each, the closure body the router twin was integrated into). The lab A/B of that one seam; every
/// other row is the same. gfx1100: `set` is ignored ([`approved_census`]).
pub fn approved_census_with(
    arch: OwnedArch,
    kv_f16: bool,
    set: OwnedSubstSet,
) -> BTreeMap<String, usize> {
    approved_census_route_with(arch, kv_f16, RouteRowMode::Split, set)
}

/// [`approved_census_route`] for an explicit substitution set ([`approved_census_with`]).
pub fn approved_census_route_with(
    arch: OwnedArch,
    kv_f16: bool,
    route: RouteRowMode,
    set: OwnedSubstSet,
) -> BTreeMap<String, usize> {
    match arch {
        OwnedArch::Gfx1100 => return approved_census(kv_f16),
        OwnedArch::Gfx1201 => return approved_census_gfx1201(kv_f16, route == RouteRowMode::Fused),
        OwnedArch::Gfx1151 => {}
    }
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    let mut put = |s: &str, n: usize| {
        m.insert(s.to_owned(), n);
    };
    put(MIX_FAMILY_GFX1151, 169);
    put("inkling2_attn_fa2_merge_pos_gfx11", 48);
    put("ffn_moe_combine_f32", 48);
    put("inkling2_fz_gemv_conv_res", 48);
    put("inkling2_fz_gate_rot_f32", 48);
    put("inkling2_fz_conv_res_f32", 48);
    if set.contains(Subst::Router) {
        put(rdna_compute::owned_pm_objects::ROUTER_GFX1151.symbol, 48);
    } else {
        put("convert_f32_to_f16", 48);
        put("gemm_mw16_set_wmma", 48);
    }
    put("ffn_situ_grouped_rotate_i8_gfx1201", 48);
    put("copy_rows_strided_f32", 26);
    put("inkling2_embed_qt44_rows", 1);
    put("rmsnorm_f32", 1);
    put("mq_rotate_x", 1);
    put("gemv_mq4g256v2_multirow_r2", 1);
    put("logit_softcap_f32", 1);
    put(
        if kv_f16 {
            "inkling2_attn_fa2_partial_pos_own_gfx11"
        } else {
            "inkling2_attn_fa2_partial_pos_own_gfx11_q8"
        },
        48,
    );
    put("inkling2_fz_attn_post_decode_f32_own_gfx11", 48);
    put("inkling2_gemm_hilo_f32_r1_own_gfx11", 48);
    // The F32 flat object serves the 8 dynamic conv-tap launches, the compact-F16 one the 48 controller downs.
    put("inkling2_gemm_hilo_f32_r1_flat_gfx11", 8);
    put("inkling2_gemm_hilo_h16_r1_flat_gfx11", 48);
    put("inkling2_control_up_blend_hilo_flat_gfx11", 48);
    put("inkling2_fz_gemv_mq4v2_segs_flat", 48);
    put("inkling2_fz_route_topk_own_gfx11", 48);
    put("inkling2_fz_route_prod_own_gfx11", 48);
    put("moe_grouped_qt44_a8_sym_m1_gu", 48);
    put("moe_grouped_qt44_a8_sym_m1_down", 48);
    if !kv_f16 {
        put("kv_cache_write_q8_0_ring", 80);
        put("kv_cache_write_q8_0", 16);
    }
    m
}

/// The owned-decode arch of `gpu` (exact gfx1100, gfx1151 or gfx1201); every other card is a decline of the build.
fn owned_arch(gpu: &Gpu) -> Result<OwnedArch, String> {
    OwnedArch::of(&gpu.arch_caps).ok_or_else(|| {
        format!(
            "owned program: exact gfx1100, gfx1151 or gfx1201 only, this device is {}",
            gpu.arch
        )
    })
}

/// The hazard table the program of `arch` is planned under. gfx1100: the pinned G4 table (the attach
/// qualifies it). gfx1151: the strict `UnreceiptedSystem` table (`WaitIdle + System` on every hazard, no
/// G4 receipt; it is deliberately absent from `CacheTable::for_arch`), never attached. gfx1201: the exact
/// product table (`CacheTable::for_arch`, Redline's rows: strict `UnreceiptedSystem` plans over it keep every
/// System); the attach relaxes only its writer-side row, on the authenticated pinned table.
pub fn strict_table(arch: OwnedArch) -> Result<CacheTable, String> {
    match arch {
        OwnedArch::Gfx1100 => {
            CacheTable::for_arch("gfx1100").ok_or_else(|| "no gfx1100 cache table".to_string())
        }
        OwnedArch::Gfx1151 => Ok(railgun::plan::gfx1151_pm_twins_table()),
        OwnedArch::Gfx1201 => {
            CacheTable::for_arch("gfx1201").ok_or_else(|| "no gfx1201 cache table".to_string())
        }
    }
}

fn is_mix_family(arch: OwnedArch, symbol: &str) -> bool {
    symbol.starts_with("inkling2_fz_mix_norm_rot_")
        && symbol.ends_with(match arch {
            OwnedArch::Gfx1100 => "_gfx1100",
            OwnedArch::Gfx1151 => "_gfx1151",
            OwnedArch::Gfx1201 => "_gfx1201",
        })
        && symbol.contains("_pm_")
}

/// The census of a symbol sequence in [`approved_census`] form.
pub fn census_of<'a>(symbols: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, usize> {
    census_of_for(OwnedArch::Gfx1100, symbols)
}

/// The census of a symbol sequence in [`approved_census_on`] form (the mix family of `arch` collapsed to its key).
pub fn census_of_for<'a>(
    arch: OwnedArch,
    symbols: impl IntoIterator<Item = &'a str>,
) -> BTreeMap<String, usize> {
    let key_of = match arch {
        OwnedArch::Gfx1100 => MIX_FAMILY,
        OwnedArch::Gfx1151 => MIX_FAMILY_GFX1151,
        OwnedArch::Gfx1201 => MIX_FAMILY_GFX1201,
    };
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for s in symbols {
        let key = if is_mix_family(arch, s) { key_of } else { s };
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
    check_census_for(OwnedArch::Gfx1100, symbols, kv_f16)
}

/// The gate/up one-row M1 symbol of the qt44 census keys.
pub const GU_M1_QT44: &str = "moe_grouped_qt44_a8_sym_m1_gu";

/// The gate/up one-row M1 symbol the census names for the visits whose gate_up experts are qt49.
pub const fn gu_m1_qt49() -> &'static str {
    rdna_compute::moe_grouped_qt49_a8::expert_m1_qt49::SYMBOL_GU
}

/// Re-key an approved census for a load whose gate_up experts are qt49 in `qt49_visits` of the
/// step's gate_up M1 launches: those launches are [`gu_m1_qt49`], the rest stay [`GU_M1_QT44`]
/// (total unchanged). Every other key, and every census with `qt49_visits == 0`, is untouched.
pub fn census_with_gu_qt49(
    mut census: BTreeMap<String, usize>,
    qt49_visits: usize,
) -> Result<BTreeMap<String, usize>, String> {
    if qt49_visits == 0 {
        return Ok(census);
    }
    let total = census
        .get(GU_M1_QT44)
        .copied()
        .ok_or_else(|| format!("approved census has no {GU_M1_QT44} key"))?;
    if qt49_visits > total {
        return Err(format!(
            "{qt49_visits} qt49 gate_up visits exceed the {total} gate_up M1 launches of a step"
        ));
    }
    if qt49_visits == total {
        census.remove(GU_M1_QT44);
    } else {
        census.insert(GU_M1_QT44.to_owned(), total - qt49_visits);
    }
    census.insert(gu_m1_qt49().to_owned(), qt49_visits);
    Ok(census)
}

/// Visits of one decode step whose physical layer's gate_up experts are qt49.
pub fn gu_qt49_visits(cfg: &Inkling2Config, weights: &Inkling2GpuWeights) -> usize {
    cfg.loop_cfg
        .visit_schedule()
        .into_iter()
        .filter(|&il| {
            weights
                .layers
                .get(il)
                .and_then(|l| l.xts.as_ref())
                .is_some_and(|x| x.gu_dtype == DType::MQ3G256V2)
        })
        .count()
}

/// Whether any layer of the load stores its routed gate_up experts as qt49: the load's corpus program is the
/// `-gu49-` one ([`program_id`]). A qt44 artifact is `false`, so it keeps its program, its census and its corpus.
pub fn gu_qt49_load(cfg: &Inkling2Config, weights: &Inkling2GpuWeights) -> bool {
    gu_qt49_visits(cfg, weights) > 0
}

/// [`check_census`] against the approved census of `arch` ([`approved_census_on`]).
pub fn check_census_for<'a>(
    arch: OwnedArch,
    symbols: impl IntoIterator<Item = &'a str>,
    kv_f16: bool,
) -> Result<(), String> {
    check_census_route(arch, RouteRowMode::Split, symbols, kv_f16)
}

/// [`check_census_for`] against the census of the route-row closure `route` ([`approved_census_route`]); the
/// mode is the registered tables' ([`OwnedTables::route_row_mode`]).
pub fn check_census_route<'a>(
    arch: OwnedArch,
    route: RouteRowMode,
    symbols: impl IntoIterator<Item = &'a str>,
    kv_f16: bool,
) -> Result<(), String> {
    check_census_against(
        arch,
        symbols,
        kv_f16,
        &approved_census_route(arch, kv_f16, route),
    )
}

/// [`check_census_for`] against the approved census of an explicit substitution set ([`approved_census_with`]).
pub fn check_census_with<'a>(
    arch: OwnedArch,
    symbols: impl IntoIterator<Item = &'a str>,
    kv_f16: bool,
    set: OwnedSubstSet,
) -> Result<(), String> {
    check_census_against(
        arch,
        symbols,
        kv_f16,
        &approved_census_with(arch, kv_f16, set),
    )
}

/// [`check_census_for`] against an explicit approved census (the loader-keyed one of
/// [`census_with_gu_qt49`]).
pub fn check_census_against<'a>(
    arch: OwnedArch,
    symbols: impl IntoIterator<Item = &'a str>,
    kv_f16: bool,
    want: &BTreeMap<String, usize>,
) -> Result<(), String> {
    let got = census_of_for(arch, symbols);
    if &got == want {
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
    let set = owned_arch(gpu)?.scope_substs();
    collect_body_with(gpu, cfg, weights, state, arena, plan, tables, set)
}

/// [`collect_body`] with an explicit substitution set (a set the card's arch admits; e.g. the Halo set without
/// the router seam for the lab A/B of the router twin).
#[allow(clippy::too_many_arguments)]
pub fn collect_body_with(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
    arena: &DecodeArena,
    plan: &DecodeStepPlan,
    tables: Arc<OwnedTables>,
    set: OwnedSubstSet,
) -> Result<Vec<PlannedOp>, String> {
    let guard = gpu.owned_subst_enter(set, tables)?;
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
    pub fn open(
        gpu: &Gpu,
        tables: &'a OwnedTables,
        kv_f16: bool,
        gu_qt49: bool,
    ) -> Result<Self, String> {
        let dir =
            match corpus_source(gpu, Some(kv_f16), Some(gu_qt49)) {
                CorpusSource::Found(dir) => dir,
                CorpusSource::Provisionable => return Err(
                    "no receipt corpus: the per-user corpus has not been built for this install"
                        .into(),
                ),
                CorpusSource::Absent(why) => return Err(why),
            };
        let corpus = WindowCorpus::open(gpu, &dir)?;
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
    /// The order token allocation (owned for the program's life); `None` on exact gfx1201 (C10: no token) and
    /// until [`build_program`] adds it elsewhere.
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

/// Whether the program of `arch` carries the synthetic order token ([`add_order_token`]). gfx1100 and gfx1151
/// keep it (their program is byte-identical to before); exact gfx1201 never has one: the program is built from
/// the real effects (`G4-ALLCARDS-VERDICT` R3, `G4-EDGEFREE-VERDICT` C10).
pub fn needs_order_token(arch: OwnedArch) -> bool {
    !matches!(arch, OwnedArch::Gfx1201)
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
    qt_bytes(m, k, 136)
}

/// Bytes of one qt49 (`MQ3G256V2`) weight `[m, k]`: `m * (k / 256) * 104`.
pub fn qt49_bytes(m: u64, k: u64) -> Option<u64> {
    qt_bytes(m, k, rdna_compute::MQ3G256V2_GROUP_BYTES as u64)
}

fn qt_bytes(m: u64, k: u64, group_bytes: u64) -> Option<u64> {
    if k == 0 || k % 256 != 0 {
        return None;
    }
    m.checked_mul(k / 256)?.checked_mul(group_bytes)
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
    expert_table_of(what, table, owners, m, k, DType::MQ4G256V2)
}

/// [`expert_table`] for experts of wire dtype `wire`: qt44 (`MQ4G256V2`, 136 B per 256 K) or qt49
/// (`MQ3G256V2`, 104 B per 256 K).
pub fn expert_table_of(
    what: &str,
    table: Binding,
    owners: &[TableTarget],
    m: u64,
    k: u64,
    wire: DType,
) -> Result<ExpectedTable, String> {
    let (qt, want) = match wire {
        DType::MQ4G256V2 => ("qt44", qt44_bytes(m, k)),
        DType::MQ3G256V2 => ("qt49", qt49_bytes(m, k)),
        other => {
            return Err(format!(
                "{WEIGHT_TABLES}: {what}: no expert table layout for {other:?}"
            ))
        }
    };
    let want =
        want.ok_or_else(|| format!("{WEIGHT_TABLES}: {what}: [{m}, {k}] is not a {qt} shape"))?;
    table_shape(what, table, owners)?;
    for (e, o) in owners.iter().enumerate() {
        if o.len != want {
            return Err(format!(
                "{WEIGHT_TABLES}: {what}: owner {e} is {} bytes, a {qt} [{m}, {k}] tensor is {want}",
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
            expert_table_of(
                &format!("layer {il} gate_up pointers"),
                table_binding(&x.gu_ptrs, &format!("layer {il} gate_up pointers"))?,
                &gu,
                inter2,
                e,
                x.gu_dtype,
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
    let set = owned_arch(gpu)?.scope_substs();
    build_program_with(gpu, cfg, weights, state, arena, plan, tables, set)
}

/// [`build_program`] with an explicit substitution set, its census ([`approved_census_with`]) and nothing else
/// changed: the lab A/B of one seam (the Halo set without the router seam builds the closure's program).
#[allow(clippy::too_many_arguments)]
pub fn build_program_with(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
    arena: &DecodeArena,
    plan: &DecodeStepPlan,
    tables: &Arc<OwnedTables>,
    set: OwnedSubstSet,
) -> Result<Authored, String> {
    let arch = owned_arch(gpu)?;
    let kv_f16 = plan.key.recipe.kv_f16;
    let ops = collect_body_with(
        gpu,
        cfg,
        weights,
        state,
        arena,
        plan,
        Arc::clone(tables),
        set,
    )?;
    // The gate/up M1 launches of a qt49 layer are the qt49 twin: re-key the approved census of the registered
    // route-row closure (and the substitution set) by the loader's per-layer wire dtype (qt44 artifacts:
    // unchanged).
    let gu_visits = gu_qt49_visits(cfg, weights);
    let want = census_with_gu_qt49(
        approved_census_route_with(arch, kv_f16, tables.route_row_mode(), set),
        gu_visits,
    )?;
    check_census_against(
        arch,
        ops.iter().filter_map(|o| match o {
            PlannedOp::Kernel(k) => Some(k.symbol.as_str()),
            _ => None,
        }),
        kv_f16,
        &want,
    )?;
    let mut src = FactsSource::open(gpu, tables, kv_f16, gu_visits > 0)?;
    let view = GpuView(gpu);
    let records = launch_records(&ops, &mut |sha, sym| src.facts(sha, sym), &|addr| {
        view.probe(addr)
    })?;
    let table = strict_table(arch)?;
    let expected = expected_tables(cfg, weights)?;
    let mut authored = author_program(&records, &table, &view, &expected)?;
    if !needs_order_token(arch) {
        // Exact gfx1201 (C10): authored from the real effects, `order_token = None`; the planner derives only
        // the boundaries the real effects need (the tape the R9700 ships is not fully serialized).
        return Ok(authored);
    }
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
        // M4B1 1264 / 1360 launches with the route-row pair split (+48 vs the fused node) and the router
        // convert + SET pair (96) replaced by the one twin node (48): 1312 - 48 = 1264, 1408 - 48 = 1360.
        assert_eq!((f16, q8), (1264, 1360));
        assert_eq!(approved_census(true).get(ROUTER_TWIN), Some(&48));
        assert!(!approved_census(true).contains_key("convert_f32_to_f16"));
        assert!(!approved_census(true).contains_key("gemm_mw16_set_wmma"));
        assert!(approved_census(false).contains_key("kv_cache_write_q8_0_ring"));
        assert!(!approved_census(true).contains_key("kv_cache_write_q8_0_ring"));
    }

    /// The lab route-row A/B census: the route-row pair (2 x 48) becomes the one guarded fused node (48),
    /// -48 per token for both codecs; nothing else moves.
    #[test]
    fn the_fused_route_row_census_swaps_the_pair_for_the_fused_node() {
        let (pair_a, pair_b) = (
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fz_route_prod_own_gfx11",
        );
        let fused = "inkling2_fz_route_row_f32_own_gfx11";
        for (kv_f16, total) in [(true, 1216usize), (false, 1312)] {
            let c = approved_census_for(kv_f16, true);
            assert_eq!(c.values().sum::<usize>(), total);
            assert_eq!(c.get(fused), Some(&48));
            assert!(!c.contains_key(pair_a) && !c.contains_key(pair_b));
            let split = approved_census_for(kv_f16, false);
            assert_eq!(split.values().sum::<usize>(), total + 48);
            assert_eq!(split.get(pair_a), Some(&48));
            assert_eq!(split.get(pair_b), Some(&48));
            let rest = |m: &BTreeMap<String, usize>| {
                m.iter()
                    .filter(|(k, _)| ![fused, pair_a, pair_b].contains(&k.as_str()))
                    .map(|(k, v)| (k.clone(), *v))
                    .collect::<BTreeMap<_, _>>()
            };
            assert_eq!(rest(&c), rest(&split));
            // A collected fused body matches the fused census and not the split one.
            let body = expand(&c);
            assert_eq!(census_of(body.iter().map(String::as_str)), c);
            assert_ne!(census_of(body.iter().map(String::as_str)), split);
        }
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

    /// C10: the synthetic order token belongs to gfx1100 and gfx1151 only; exact gfx1201 is authored from the
    /// real effects.
    #[test]
    fn only_exact_gfx1201_has_no_order_token() {
        assert!(needs_order_token(OwnedArch::Gfx1100));
        assert!(needs_order_token(OwnedArch::Gfx1151));
        assert!(!needs_order_token(OwnedArch::Gfx1201));
    }

    /// Nodes on DISJOINT resources derive no hazard (the Q8 attach refusal); with the owned order token every
    /// boundary of the attached-style (TierD comparator) plan is WaitIdle + InterNode, and every boundary of the
    /// strict plan waits idle: all N - 1 boundaries, for an F16-sized and a Q8-sized program.
    #[test]
    fn the_order_token_makes_every_boundary_wait_idle_internode() {
        use railgun::plan::{plan, Rung};
        for n in [1264usize, 1360] {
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
    fn qt49_expert_tables_need_104_byte_groups_and_name_the_wire() {
        // The 3-bit-GU gate/up shape: 2304 rows x 9 groups x 104 B.
        assert_eq!(qt49_bytes(2 * 1152, 2304), Some(2_156_544));
        assert_eq!(qt49_bytes(16, 256), Some(104 * 16));
        assert_eq!(qt49_bytes(16, 255), None);
        let o: Vec<TableTarget> = (0..4)
            .map(|i| TableTarget {
                start: SLAB + 0x1000 * (i + 1),
                len: 104 * 16,
            })
            .collect();
        let ok = expert_table_of("gu", table_binding(), &o, 16, 256, DType::MQ3G256V2).unwrap();
        assert_eq!(ok.targets, o);
        // a qt44-sized owner is refused under the qt49 wire, and the reverse
        assert!(expert(&o)
            .unwrap_err()
            .contains("a qt44 [16, 256] tensor is 2176"));
        let e = expert_table_of("gu", table_binding(), &owners(), 16, 256, DType::MQ3G256V2)
            .unwrap_err();
        assert!(e.contains("a qt49 [16, 256] tensor is 1664"), "{e}");
        // no other wire has an expert table
        assert!(expert_table_of("gu", table_binding(), &o, 16, 256, DType::MQ6G256V2).is_err());
    }

    #[test]
    fn the_gate_up_m1_census_key_follows_the_loaders_wire() {
        let base = approved_census_on(OwnedArch::Gfx1100, true);
        assert_eq!(base[GU_M1_QT44], 48);
        // qt44 artifact: untouched
        assert_eq!(census_with_gu_qt49(base.clone(), 0).unwrap(), base);
        // every visit qt49: the 48 gate/up launches are the qt49 twin, the 48 down launches stay qt44
        let all = census_with_gu_qt49(base.clone(), 48).unwrap();
        assert!(!all.contains_key(GU_M1_QT44));
        assert_eq!(all[gu_m1_qt49()], 48);
        assert_eq!(gu_m1_qt49(), "moe_grouped_qt49_a8_sym_m1_gu");
        assert_eq!(all["moe_grouped_qt44_a8_sym_m1_down"], 48);
        assert_eq!(all.values().sum::<usize>(), base.values().sum::<usize>());
        // a layer subset splits the key
        let some = census_with_gu_qt49(base.clone(), 30).unwrap();
        assert_eq!((some[GU_M1_QT44], some[gu_m1_qt49()]), (18, 30));
        assert_eq!(some.values().sum::<usize>(), base.values().sum::<usize>());
        // more qt49 visits than gate/up launches is a bug, not a census
        assert!(census_with_gu_qt49(base, 49).is_err());
        // the Halo body re-keys the same way
        let halo = approved_census_on(OwnedArch::Gfx1151, false);
        let halo49 = census_with_gu_qt49(halo.clone(), 48).unwrap();
        assert_eq!(halo49.values().sum::<usize>(), halo.values().sum::<usize>());
        // a collected qt49 body passes only against the re-keyed census
        let a = OwnedArch::Gfx1100;
        let mut syms = expand_for(a, &approved_census_on(a, true));
        for s in &mut syms {
            if s == GU_M1_QT44 {
                *s = gu_m1_qt49().to_owned();
            }
        }
        let want = census_with_gu_qt49(approved_census_on(a, true), 48).unwrap();
        check_census_against(a, syms.iter().map(String::as_str), true, &want).unwrap();
        assert!(check_census_for(a, syms.iter().map(String::as_str), true).is_err());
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

    /// The route-prod AWQ scale-pointer table (`scale_ptrs[e]`, kernarg +16 bound +48 of the split route
    /// pair, 8-byte entries): sealed from the loader's matrix rows only after the live read equals them, and
    /// a swap between two legal rows, a row one over, or a row outside the probed allocation is refused.
    #[test]
    fn an_awq_table_swap_is_refused_and_a_clean_table_seals() {
        let matrix = TableTarget {
            start: SLAB + 0x2000,
            len: 256,
        };
        let et = awq_table("gu awq", table_binding(), matrix, 4, 64).expect("expected");
        let seal = |live: &[u8]| {
            let registry = SealedTableRegistry::new();
            seal_expected_table(&registry, table_binding(), 4, &et, &dev(live))?;
            Ok::<usize, String>(registry.len())
        };
        // Control: the live table equals the loader's rows.
        assert_eq!(seal(&et.bytes), Ok(1));
        // Two legal rows swapped in the live table.
        let mut live = et.bytes.clone();
        let (a, b) = (live[0..8].to_vec(), live[8..16].to_vec());
        live[0..8].copy_from_slice(&b);
        live[8..16].copy_from_slice(&a);
        let e = seal(&live).expect_err("swapped rows");
        assert!(e.starts_with(WEIGHT_TABLES) && e.contains("entry 0"), "{e}");
        // An entry one row over (names the next row's start as its own).
        let mut live = et.bytes.clone();
        live[16..24].copy_from_slice(&(matrix.start + 3 * 64).to_le_bytes());
        let e = seal(&live).expect_err("one row over");
        assert!(e.contains("entry 2"), "{e}");
        // A foreign AWQ matrix (another layer's table) is not this table.
        let mut live = et.bytes.clone();
        live[24..32].copy_from_slice(&(SLAB + 0x8000).to_le_bytes());
        assert!(seal(&live).is_err());
        // A matrix whose last row ends outside its probed allocation is refused when sealing.
        let far = TableTarget {
            start: SLAB + SLAB_BYTES - 224,
            len: 256,
        };
        let et = awq_table("dn awq", table_binding(), far, 4, 64).expect("expected");
        let registry = SealedTableRegistry::new();
        let e = seal_expected_table(&registry, table_binding(), 4, &et, &dev(&et.bytes))
            .expect_err("outside");
        assert!(e.contains("outside"), "{e}");
        assert!(registry.is_empty());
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

    // ------------------------------------------------------------ corpus resolution and first-load build

    fn p(s: &str) -> PathBuf {
        PathBuf::from(s)
    }

    /// `has_index` over a fixed set of directories.
    fn holding<'a>(dirs: &'a [&'a str]) -> impl Fn(&Path) -> bool + 'a {
        move |d| dirs.iter().any(|h| Path::new(h) == d)
    }

    fn resolve(
        explicit: Option<&str>,
        pack: Option<&str>,
        local: &[&str],
        binary: bool,
        holds: &[&str],
    ) -> CorpusSource {
        let explicit = explicit.map(PathBuf::from);
        let pack = pack.map(PathBuf::from);
        let local: Vec<PathBuf> = local.iter().map(|s| p(s)).collect();
        resolve_corpus(
            &CorpusCandidates {
                explicit: explicit.as_deref(),
                pack: pack.as_deref(),
                local: &local,
                binary,
            },
            &holding(holds),
        )
    }

    #[test]
    fn the_corpus_resolves_explicit_then_pack_then_local() {
        let all = ["env", "pack", "local"];
        // The explicit directory wins over every other source.
        assert_eq!(
            resolve(Some("env"), Some("pack"), &["local"], true, &all),
            CorpusSource::Found(p("env"))
        );
        // Without one, the installed pack's corpus wins over the per-user one.
        assert_eq!(
            resolve(None, Some("pack"), &["local"], true, &all),
            CorpusSource::Found(p("pack"))
        );
        // A pack directory with no corpus falls through to the per-user one.
        assert_eq!(
            resolve(None, Some("pack"), &["local"], true, &["local"]),
            CorpusSource::Found(p("local"))
        );
        // No pack at all (a source build) reads the per-user one.
        assert_eq!(
            resolve(None, None, &["local"], false, &["local"]),
            CorpusSource::Found(p("local"))
        );
        // Both codecs' per-user directories are candidates for a load whose codec is not yet known.
        assert_eq!(
            resolve(None, None, &["f16", "q8"], false, &["q8"]),
            CorpusSource::Found(p("q8"))
        );
    }

    #[test]
    fn a_named_directory_without_a_corpus_is_never_papered_over() {
        // Raon's rule: the explicit directory must hold the corpus; the pack's and the per-user one do not
        // stand in for it, and nothing is built.
        let got = resolve(
            Some("env"),
            Some("pack"),
            &["local"],
            true,
            &["pack", "local"],
        );
        match got {
            CorpusSource::Absent(why) => assert!(why.starts_with("no receipt corpus"), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn with_no_corpus_the_tool_decides_between_provisionable_and_absent() {
        assert_eq!(
            resolve(None, Some("pack"), &["local"], true, &[]),
            CorpusSource::Provisionable
        );
        match resolve(None, Some("pack"), &["local"], false, &[]) {
            CorpusSource::Absent(why) => {
                assert!(why.starts_with("no receipt corpus"), "{why}");
                assert!(why.contains(corpus_provision::BINARY), "{why}");
            }
            other => panic!("{other:?}"),
        }
        // A corpus that is present never depends on the tool.
        assert_eq!(
            resolve(None, None, &["local"], false, &["local"]),
            CorpusSource::Found(p("local"))
        );
    }

    #[test]
    fn each_codec_program_has_its_own_local_directory_apart_from_raons() {
        let hot = Path::new("/cache/gfx1100");
        let (f16, q8) = (
            local_dir(hot, OwnedArch::Gfx1100, true, false),
            local_dir(hot, OwnedArch::Gfx1100, false, false),
        );
        assert_eq!(
            f16,
            p("/cache/railgun-corpus/inkling2-owned-decode-f16-gfx1100")
        );
        assert_eq!(
            q8,
            p("/cache/railgun-corpus/inkling2-owned-decode-q8-gfx1100")
        );
        // Raon's decode corpus is `<cache root>/railgun-corpus/<arch>`: a publication replaces its directory
        // wholesale, so no owned program may share it.
        let raon = local_corpus_dir(hot, "gfx1100");
        assert!(f16 != raon && q8 != raon && f16 != q8);
    }

    /// The Halo programs have their own directories and ids: a gfx1151 load never reads, builds or
    /// publishes the gfx1100 corpus.
    #[test]
    fn the_halo_programs_have_their_own_ids_and_local_directories() {
        let hot = Path::new("/cache/gfx1151");
        for kv_f16 in [true, false] {
            let codec = if kv_f16 { "f16" } else { "q8" };
            assert_eq!(
                program_id(OwnedArch::Gfx1151, kv_f16, false),
                format!("inkling2-owned-decode-{codec}-gfx1151")
            );
            assert_eq!(
                local_dir(hot, OwnedArch::Gfx1151, kv_f16, false),
                p(&format!(
                    "/cache/railgun-corpus/inkling2-owned-decode-{codec}-gfx1151"
                ))
            );
            assert_ne!(
                program_id(OwnedArch::Gfx1151, kv_f16, false),
                program_id(OwnedArch::Gfx1100, kv_f16, false)
            );
        }
        assert_eq!(program_id(OwnedArch::Gfx1100, true, false), PROGRAM_F16);
        assert_eq!(program_id(OwnedArch::Gfx1100, false, false), PROGRAM_Q8);
    }

    /// A qt49 gate/up load has its own program and local directory per arch and codec; the qt44 ids are the
    /// ones they always were, and the gu49 ids never alias a qt44 one, a Raon directory or each other.
    #[test]
    fn the_qt49_gate_up_programs_have_their_own_ids_and_local_directories() {
        let mut seen = std::collections::BTreeSet::new();
        for arch in OwnedArch::ALL {
            let hot = PathBuf::from(format!("/cache/{}", arch.name()));
            let raon = local_corpus_dir(&hot, arch.name());
            for kv_f16 in [true, false] {
                let codec = if kv_f16 { "f16" } else { "q8" };
                let (qt44, qt49) = (
                    program_id(arch, kv_f16, false),
                    program_id(arch, kv_f16, true),
                );
                assert_eq!(
                    qt44,
                    format!("inkling2-owned-decode-{codec}-{}", arch.name())
                );
                assert_eq!(
                    qt49,
                    format!("inkling2-owned-decode-{codec}-gu49-{}", arch.name())
                );
                for (id, gu) in [(qt44, false), (qt49, true)] {
                    assert!(seen.insert(id), "{id}");
                    let d = local_dir(&hot, arch, kv_f16, gu);
                    assert_eq!(d, local_corpus_dir(&hot, id));
                    assert_ne!(d, raon);
                }
            }
        }
        assert_eq!(seen.len(), 12);
        assert_eq!(program_id(OwnedArch::Gfx1100, true, true), PROGRAM_F16_GU49);
        assert_eq!(program_id(OwnedArch::Gfx1100, false, true), PROGRAM_Q8_GU49);
        assert_eq!(
            program_id(OwnedArch::Gfx1151, true, true),
            PROGRAM_F16_GU49_GFX1151
        );
        assert_eq!(
            program_id(OwnedArch::Gfx1151, false, true),
            PROGRAM_Q8_GU49_GFX1151
        );
    }

    /// The exact-gfx1201 qt49 programs and the qt49 route-row A/B (fused) programs of gfx1100 and gfx1201 are the
    /// embedded ids `inkling2-owned-decode-{codec}[-fused]-gu49-{arch}` (the `railgun-jitcorpus` list spells the
    /// same ids); none aliases a qt44 or another gu49 program.
    #[test]
    fn the_gfx1201_and_fused_qt49_program_ids_follow_the_embedded_naming() {
        assert_eq!(
            program_id(OwnedArch::Gfx1201, true, true),
            PROGRAM_F16_GU49_GFX1201
        );
        assert_eq!(
            program_id(OwnedArch::Gfx1201, false, true),
            PROGRAM_Q8_GU49_GFX1201
        );
        let mut seen = std::collections::BTreeSet::new();
        for (id, codec, arch) in [
            (PROGRAM_F16_GU49_GFX1201, "f16", "gfx1201"),
            (PROGRAM_Q8_GU49_GFX1201, "q8", "gfx1201"),
            (PROGRAM_F16_FUSED_GU49_GFX1100, "f16", "gfx1100"),
            (PROGRAM_Q8_FUSED_GU49_GFX1100, "q8", "gfx1100"),
            (PROGRAM_F16_FUSED_GU49_GFX1201, "f16", "gfx1201"),
            (PROGRAM_Q8_FUSED_GU49_GFX1201, "q8", "gfx1201"),
        ] {
            let want = if id.contains("-fused-") {
                format!("inkling2-owned-decode-{codec}-fused-gu49-{arch}")
            } else {
                format!("inkling2-owned-decode-{codec}-gu49-{arch}")
            };
            assert_eq!(id, want);
            assert!(seen.insert(id), "{id}");
        }
        assert_eq!(seen.len(), 6);
    }

    /// The resolver looks exactly where the load's program would publish: a known codec and wire name one
    /// directory; an unknown axis spans both of its values. A qt44 load never looks in a qt49 directory.
    #[test]
    fn the_local_directories_follow_the_codec_and_the_gate_up_wire() {
        let hot = Path::new("/cache/gfx1100");
        let d = |f16, gu| local_dir(hot, OwnedArch::Gfx1100, f16, gu);
        let a = OwnedArch::Gfx1100;
        assert_eq!(
            local_dirs(hot, a, Some(true), Some(false)),
            [d(true, false)]
        );
        assert_eq!(
            local_dirs(hot, a, Some(false), Some(true)),
            [d(false, true)]
        );
        assert_eq!(
            local_dirs(hot, a, Some(true), None),
            [d(true, false), d(true, true)]
        );
        assert_eq!(
            local_dirs(hot, a, None, Some(false)),
            [d(true, false), d(false, false)]
        );
        assert_eq!(local_dirs(hot, a, None, None).len(), 4);
        for f16 in [true, false] {
            assert!(!local_dirs(hot, a, Some(f16), Some(false)).contains(&d(f16, true)));
        }
    }

    /// The R9700 programs have their own directories and ids: a gfx1201 load never reads, builds or
    /// publishes the gfx1100 or gfx1151 corpus.
    #[test]
    fn the_gfx1201_programs_have_their_own_ids_and_local_directories() {
        let hot = Path::new("/cache/gfx1201");
        for kv_f16 in [true, false] {
            let codec = if kv_f16 { "f16" } else { "q8" };
            assert_eq!(
                program_id(OwnedArch::Gfx1201, kv_f16, false),
                format!("inkling2-owned-decode-{codec}-gfx1201")
            );
            assert_eq!(
                local_dir(hot, OwnedArch::Gfx1201, kv_f16, false),
                p(&format!(
                    "/cache/railgun-corpus/inkling2-owned-decode-{codec}-gfx1201"
                ))
            );
            // The qt49 gate/up wire has its own program and directory on the R9700 too.
            assert_eq!(
                local_dir(hot, OwnedArch::Gfx1201, kv_f16, true),
                p(&format!(
                    "/cache/railgun-corpus/inkling2-owned-decode-{codec}-gu49-gfx1201"
                ))
            );
            for gu in [false, true] {
                for other in [OwnedArch::Gfx1100, OwnedArch::Gfx1151] {
                    assert_ne!(
                        program_id(OwnedArch::Gfx1201, kv_f16, gu),
                        program_id(other, kv_f16, gu)
                    );
                }
            }
        }
    }

    // The fake-`from-cache` tests spawn shell scripts, so they are unix-only.
    #[cfg(unix)]
    mod provisioning {
        use super::*;
        use railgun_corpus::provision::test_support::{spawn_lock, write_executable};
        use std::time::Duration;

        struct Rig {
            root: PathBuf,
            spec: ProvisionSpec,
        }

        impl Rig {
            fn new(tag: &str) -> Self {
                let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../target/inkling2-owned-corpus-tests")
                    .join(format!("{}-{tag}", std::process::id()));
                let _ = std::fs::remove_dir_all(&root);
                let hot = root.join("cache/gfx1100");
                std::fs::create_dir_all(&hot).expect("hot dir");
                std::fs::write(hot.join("mod_a.hsaco"), b"obj").expect("object");
                let spec = ProvisionSpec {
                    arch: "gfx1100".into(),
                    program: PROGRAM_F16.into(),
                    toolchain_id: "AMD clang version test".into(),
                    out_dir: local_dir(&hot, OwnedArch::Gfx1100, true, false),
                    hot_dir: hot,
                    pack_dir: None,
                };
                Self { root, spec }
            }

            fn script(&self, name: &str, body: &str) -> PathBuf {
                let path = self.root.join(name);
                let text = format!(
                    "#!/bin/sh\necho \"$@\" >> '{calls}'\n\
                     OUT=\"\"\nCACHE=\"\"\nwhile [ $# -gt 0 ]; do [ \"$1\" = --out ] && OUT=\"$2\"; [ \"$1\" = --cache ] && CACHE=\"$2\"; shift; done\n{body}\n",
                    calls = self.root.join("calls").display()
                );
                write_executable(&path, &text);
                path
            }

            fn calls(&self) -> String {
                std::fs::read_to_string(self.root.join("calls")).unwrap_or_default()
            }

            fn ensure(
                &self,
                source: CorpusSource,
                binary: Option<&Path>,
            ) -> Result<PathBuf, String> {
                let _g = spawn_lock();
                ensure_corpus_with(
                    source,
                    &self.spec,
                    binary,
                    Duration::from_secs(20),
                    &mut |_| Ok(()),
                )
            }
        }

        impl Drop for Rig {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.root);
            }
        }

        const PUBLISH: &str = "mkdir -p \"$OUT.tmp\" && echo '{}' > \"$OUT.tmp/index.json\" \
            && rm -rf \"$OUT\" && mv \"$OUT.tmp\" \"$OUT\"\n\
            echo '{\"status\":\"ok\"}'";

        #[test]
        fn a_provisionable_corpus_is_built_for_the_codec_program_and_then_resolves() {
            let rig = Rig::new("build");
            let bin = rig.script("fc-ok", PUBLISH);
            let dir = rig
                .ensure(CorpusSource::Provisionable, Some(&bin))
                .expect("built");
            assert_eq!(dir, rig.spec.out_dir);
            assert!(dir.join("index.json").is_file());
            let args = rig.calls();
            assert!(
                args.contains(
                    "from-cache --arch gfx1100 --program inkling2-owned-decode-f16-gfx1100 --cache"
                ),
                "{args}"
            );
            // The built directory is what the resolver finds next, with the tool no longer needed.
            assert_eq!(
                resolve_corpus(
                    &CorpusCandidates {
                        explicit: None,
                        pack: None,
                        local: std::slice::from_ref(&rig.spec.out_dir),
                        binary: false,
                    },
                    &has_index
                ),
                CorpusSource::Found(rig.spec.out_dir.clone())
            );
        }

        #[test]
        fn a_found_corpus_never_spawns_and_an_absent_one_is_its_reason() {
            let rig = Rig::new("found");
            let bin = rig.script("fc-unused", PUBLISH);
            assert_eq!(
                rig.ensure(CorpusSource::Found(p("dir")), Some(&bin)),
                Ok(p("dir"))
            );
            assert_eq!(
                rig.ensure(
                    CorpusSource::Absent("no receipt corpus: x".into()),
                    Some(&bin)
                ),
                Err("no receipt corpus: x".to_owned())
            );
            assert_eq!(rig.calls(), "", "nothing may be spawned");
        }

        #[test]
        fn a_failed_refused_or_missing_build_is_a_decline_reason_never_a_panic() {
            let rig = Rig::new("fail");
            // A refusal (exit 2 with a reason): the reason is quoted.
            let bin = rig.script(
                "fc-refuse",
                "echo '{\"status\":\"refused\",\"reason\":\"node 7: no object in the cache\"}'\nexit 2",
            );
            let e = rig
                .ensure(CorpusSource::Provisionable, Some(&bin))
                .expect_err("refused");
            assert!(e.starts_with("no receipt corpus"), "{e}");
            assert!(e.contains("node 7: no object in the cache"), "{e}");
            assert!(!rig.spec.out_dir.exists(), "nothing published on a refusal");
            // A missing tool.
            let rig = Rig::new("missing");
            let e = rig
                .ensure(CorpusSource::Provisionable, None)
                .expect_err("no tool");
            assert!(e.contains(corpus_provision::BINARY), "{e}");
        }

        #[test]
        fn a_hung_build_is_killed_at_the_timeout() {
            let rig = Rig::new("hang");
            let bin = rig.script("fc-hang", "sleep 30");
            let e = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Provisionable,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_millis(150),
                    &mut |_| Ok(()),
                )
                .expect_err("timeout")
            };
            assert!(e.contains("was killed"), "{e}");
        }

        /// A `from-cache` that, like the real subcommand, refuses (exit 2, `missing` named, nothing
        /// published) unless railgun's two transport modules are in the hot cache directory it is given.
        const NEEDS_TRANSPORT: &str = "\
            if [ -f \"$CACHE/railgun_copy.hsaco\" ] && [ -f \"$CACHE/railgun_fill.hsaco\" ]; then\n\
              mkdir -p \"$OUT.tmp\" && echo '{}' > \"$OUT.tmp/index.json\" && rm -rf \"$OUT\" && mv \"$OUT.tmp\" \"$OUT\"\n\
              echo '{\"status\":\"ok\"}'\n\
            else\n\
              echo '{\"status\":\"refused\",\"reason\":\"node railgun_copy (module railgun_copy): no hot cache entry\",\"missing\":[{\"module\":\"railgun_copy\"},{\"module\":\"railgun_fill\"}]}'\n\
              exit 2\n\
            fi";

        fn load_transport(hot: &Path) -> Result<(), String> {
            std::fs::write(hot.join("railgun_copy.hsaco"), b"obj").map_err(|e| e.to_string())?;
            std::fs::write(hot.join("railgun_fill.hsaco"), b"obj").map_err(|e| e.to_string())
        }

        /// The clean-install bug: the owned warm token never compiles railgun's copy/fill modules, so the
        /// subcommand refused the program. The transport kernels are now loaded before it is spawned, in the
        /// same process, so the first load builds the corpus.
        #[test]
        fn the_transport_kernels_are_loaded_before_the_subcommand_is_spawned() {
            let rig = Rig::new("transport");
            let bin = rig.script("fc-needs-transport", NEEDS_TRANSPORT);
            let hot = rig.spec.hot_dir.clone();
            let loaded = std::cell::Cell::new(0);
            let dir = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Provisionable,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |_| {
                        loaded.set(loaded.get() + 1);
                        load_transport(&hot)
                    },
                )
            }
            .expect("built on the first load");
            assert_eq!(loaded.get(), 1);
            assert_eq!(dir, rig.spec.out_dir);
            assert!(dir.join("index.json").is_file());
            // The next process (a fresh resolve) finds the built corpus: it still loads the program's kernels
            // (before the plan-mode collection) but never spawns or rebuilds.
            let calls = rig.calls();
            let again = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Found(dir.clone()),
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |_| {
                        loaded.set(loaded.get() + 1);
                        Ok(())
                    },
                )
            };
            assert_eq!(again, Ok(dir));
            assert_eq!(loaded.get(), 2);
            assert_eq!(rig.calls(), calls, "a built corpus is never rebuilt");
        }

        /// The fresh-kernel-cache bug with a corpus already present: the program's kernels were compiled only on
        /// the build path, so with an explicit corpus directory, one beside the installed pack, or a per-user
        /// one, the first compile of a module the warm token skipped fell inside the plan-mode collection and
        /// the owned route declined. `prepare` now runs on every path that can serve, with the program's whole
        /// node list, and spawns nothing when the corpus exists; an absent corpus (no corpus, no tool) declines
        /// without compiling. The path does not depend on the arch or the gate/up wire: checked for the owned
        /// programs of exact gfx1100, gfx1151 (Halo) and gfx1201, qt44 and the qt49 `-gu49-` ones, split and
        /// fused.
        #[test]
        fn the_program_kernels_are_loaded_on_every_corpus_path_before_the_program_build() {
            for (i, (program, arch)) in [
                (PROGRAM_F16, "gfx1100"),
                (PROGRAM_Q8_GU49, "gfx1100"),
                (PROGRAM_Q8_FUSED_GU49_GFX1100, "gfx1100"),
                (PROGRAM_F16_GFX1151, "gfx1151"),
                (PROGRAM_Q8_GFX1151, "gfx1151"),
                (PROGRAM_F16_GU49_GFX1151, "gfx1151"),
                (PROGRAM_Q8_GU49_GFX1151, "gfx1151"),
                (PROGRAM_Q8_GFX1201, "gfx1201"),
                (PROGRAM_F16_GU49_GFX1201, "gfx1201"),
                (PROGRAM_Q8_FUSED_GU49_GFX1201, "gfx1201"),
            ]
            .into_iter()
            .enumerate()
            {
                let mut rig = Rig::new(&format!("every-path-{i}"));
                rig.spec.program = program.into();
                rig.spec.arch = arch.into();
                every_corpus_path_prepares(&rig);
            }
        }

        fn every_corpus_path_prepares(rig: &Rig) {
            let bin = rig.script("fc-ok", PUBLISH);
            let found = |dir: &str| {
                let d = rig.root.join(dir);
                std::fs::create_dir_all(&d).expect("dir");
                std::fs::write(d.join(railgun_corpus::CORPUS_INDEX), b"{}").expect("index");
                d
            };
            let (env, pack, user) = (found("env"), found("pack"), found("user"));
            let none = rig.root.join("none");
            let want = program_nodes(&rig.spec.program).expect("program");
            let cases: [(&str, CorpusCandidates<'_>, Option<PathBuf>); 4] = [
                (
                    "explicit env dir",
                    CorpusCandidates {
                        explicit: Some(&env),
                        pack: None,
                        local: std::slice::from_ref(&none),
                        binary: true,
                    },
                    Some(env.clone()),
                ),
                (
                    "installed pack",
                    CorpusCandidates {
                        explicit: None,
                        pack: Some(&pack),
                        local: std::slice::from_ref(&none),
                        binary: true,
                    },
                    Some(pack.clone()),
                ),
                (
                    "existing per-user",
                    CorpusCandidates {
                        explicit: None,
                        pack: None,
                        local: std::slice::from_ref(&user),
                        binary: true,
                    },
                    Some(user.clone()),
                ),
                (
                    "none yet (built)",
                    CorpusCandidates {
                        explicit: None,
                        pack: None,
                        local: std::slice::from_ref(&none),
                        binary: true,
                    },
                    None,
                ),
            ];
            for (what, c, found_dir) in cases {
                let source = resolve_corpus(&c, &has_index);
                let before = rig.calls();
                let mut seen: Vec<Vec<(String, String)>> = Vec::new();
                let dir = {
                    let _g = spawn_lock();
                    ensure_corpus_with(
                        source,
                        &rig.spec,
                        Some(&bin),
                        Duration::from_secs(20),
                        &mut |nodes| {
                            seen.push(nodes.to_vec());
                            Ok(())
                        },
                    )
                }
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(
                    seen,
                    [want.clone()],
                    "{what}: prepare runs once, over the whole program"
                );
                match found_dir {
                    Some(d) => {
                        assert_eq!(dir, d, "{what}");
                        assert_eq!(
                            rig.calls(),
                            before,
                            "{what}: an existing corpus spawns nothing"
                        );
                    }
                    None => {
                        assert_eq!(dir, rig.spec.out_dir, "{what}");
                        assert_ne!(rig.calls(), before, "{what}: built");
                    }
                }
            }
            // No corpus and no tool: the route declines with the absent reason and compiles nothing.
            let source = resolve_corpus(
                &CorpusCandidates {
                    explicit: None,
                    pack: None,
                    local: std::slice::from_ref(&none),
                    binary: false,
                },
                &has_index,
            );
            let e = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    source,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |_| panic!("an absent corpus declines without compiling"),
                )
            }
            .expect_err("absent");
            assert!(e.starts_with("no receipt corpus"), "{e}");
            // A failing load with a corpus present is the decline reason, never a silent pass.
            let e = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Found(pack.clone()),
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |_| Err("hipcc failed".into()),
                )
            }
            .expect_err("declined");
            assert!(e.contains("hipcc failed"), "{e}");
        }

        /// Without the pre-spawn load the refusal names the missing modules, so it is not recorded (a later
        /// process must retry); with it the same cache then builds.
        #[test]
        fn without_the_pre_spawn_load_the_missing_module_refusal_is_not_persisted() {
            let rig = Rig::new("noload");
            let bin = rig.script("fc-needs-transport", NEEDS_TRANSPORT);
            let e = rig
                .ensure(CorpusSource::Provisionable, Some(&bin))
                .expect_err("refused: nothing loaded the transport modules");
            assert!(e.contains("no hot cache entry"), "{e}");
            assert!(
                !rig.spec.hot_dir.join(corpus_provision::MARKER).exists(),
                "a missing-module refusal must not be recorded"
            );
            let hot = rig.spec.hot_dir.clone();
            let _g = spawn_lock();
            let dir = ensure_corpus_with(
                CorpusSource::Provisionable,
                &rig.spec,
                Some(&bin),
                Duration::from_secs(20),
                &mut |_| load_transport(&hot),
            )
            .expect("builds once the modules are loaded");
            assert!(dir.join("index.json").is_file());
        }

        #[test]
        fn a_failing_transport_load_is_the_decline_reason_and_spawns_nothing() {
            let rig = Rig::new("prepfail");
            let bin = rig.script("fc-unused", PUBLISH);
            let e = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Provisionable,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |_| Err("hipcc failed".into()),
                )
            }
            .expect_err("declined");
            assert!(
                e.starts_with("inkling2 owned: the program's kernels"),
                "{e}"
            );
            assert!(e.contains("hipcc failed"), "{e}");
            assert_eq!(rig.calls(), "", "nothing may be spawned");
            assert!(!rig.spec.hot_dir.join(corpus_provision::MARKER).exists());
        }

        /// The fresh-cache R9700 bug: the warm token takes whatever producer its route selects (the
        /// expert-sorted prefill producers replaced the grouped SiTU rotate producer), so the hot cache held
        /// every module of the Q8 gfx1201 program but `ffn_grouped_activation_rotate_i8_gfx1201`, and the
        /// build refused it. `prepare` is now handed the program's own node list and compiles every module it
        /// names, so the build never depends on what another route warmed.
        #[test]
        fn every_module_of_the_program_is_compiled_before_the_subcommand_without_a_warm_token() {
            const MISSING: &str = "ffn_grouped_activation_rotate_i8_gfx1201";
            let mut rig = Rig::new("program-modules");
            rig.spec.program = PROGRAM_Q8_GFX1201.into();
            let nodes = program_nodes(PROGRAM_Q8_GFX1201).expect("program list");
            let mut modules: Vec<&str> = nodes.iter().map(|(_, m)| m.as_str()).collect();
            modules.sort_unstable();
            modules.dedup();
            assert!(modules.contains(&MISSING), "{modules:?}");
            // Like the real subcommand: refuse (missing named, nothing published) unless every module the
            // program names has a hot cache entry.
            let checks: String = modules
                .iter()
                .map(|m| format!("[ -f \"$CACHE/{m}.hsaco\" ] || {{ echo '{{\"status\":\"refused\",\"reason\":\"module {m}: no hot cache entry\",\"missing\":[{{\"module\":\"{m}\"}}]}}'; exit 2; }}\n"))
                .collect();
            let bin = rig.script("fc-needs-program", &format!("{checks}{PUBLISH}"));
            let hot = rig.spec.hot_dir.clone();
            // What the warm token used to leave behind: every module but the replaced producer.
            for m in modules.iter().filter(|m| **m != MISSING) {
                std::fs::write(hot.join(format!("{m}.hsaco")), b"obj").expect("object");
            }
            let e = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Provisionable,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |_| Ok(()),
                )
            }
            .expect_err("a prepare that compiles nothing leaves the warm token's gap");
            assert!(e.contains(MISSING), "{e}");
            // A fresh cache and no warm token at all: the program's own list is enough.
            std::fs::remove_dir_all(&hot).expect("clear");
            std::fs::create_dir_all(&hot).expect("hot dir");
            let mut seen: Vec<(String, String)> = Vec::new();
            let dir = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Provisionable,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |nodes| {
                        seen = nodes.to_vec();
                        for (_, m) in nodes {
                            std::fs::write(hot.join(format!("{m}.hsaco")), b"obj")
                                .map_err(|e| e.to_string())?;
                        }
                        Ok(())
                    },
                )
            }
            .expect("built from a fresh cache");
            assert_eq!(seen, nodes);
            assert!(dir.join("index.json").is_file());
        }

        /// A module no registry entry serves is the decline reason, named; nothing is spawned.
        #[test]
        fn an_unresolvable_program_module_is_named_in_the_decline_reason() {
            let mut rig = Rig::new("unresolved");
            rig.spec.program = PROGRAM_Q8_GFX1201.into();
            let bin = rig.script("fc-unused", PUBLISH);
            let e = {
                let _g = spawn_lock();
                ensure_corpus_with(
                    CorpusSource::Provisionable,
                    &rig.spec,
                    Some(&bin),
                    Duration::from_secs(20),
                    &mut |nodes| {
                        let renamed: Vec<(String, String)> = nodes
                            .iter()
                            .map(|(s, m)| (s.clone(), format!("{m}_gone")))
                            .collect();
                        rdna_compute::railgun_window::corpus_node_entries("gfx1201", "", &renamed)
                            .map(|_| ())
                    },
                )
            }
            .expect_err("declined");
            assert!(
                e.contains("module inkling2_embed_gone (node inkling2_embed_qt44_rows)"),
                "{e}"
            );
            assert_eq!(rig.calls(), "", "nothing may be spawned");
        }
    }

    /// Every node of every owned corpus program resolves to the registry entry `from-cache` keys it by, on
    /// the program's arch: what `Gpu::railgun_corpus_program_modules` compiles is exactly what the build
    /// requires, with no dependence on a warm token.
    #[test]
    fn every_owned_corpus_program_node_resolves_in_the_corpus_registry() {
        for (id, arch) in [
            (PROGRAM_F16, "gfx1100"),
            (PROGRAM_Q8, "gfx1100"),
            (PROGRAM_F16_GFX1151, "gfx1151"),
            (PROGRAM_Q8_GFX1151, "gfx1151"),
            (PROGRAM_F16_GFX1201, "gfx1201"),
            (PROGRAM_Q8_GFX1201, "gfx1201"),
            (PROGRAM_F16_FUSED_GFX1100, "gfx1100"),
            (PROGRAM_Q8_FUSED_GFX1100, "gfx1100"),
            (PROGRAM_F16_FUSED_GFX1201, "gfx1201"),
            (PROGRAM_Q8_FUSED_GFX1201, "gfx1201"),
            (PROGRAM_F16_GU49, "gfx1100"),
            (PROGRAM_Q8_GU49, "gfx1100"),
            (PROGRAM_F16_GU49_GFX1151, "gfx1151"),
            (PROGRAM_Q8_GU49_GFX1151, "gfx1151"),
            (PROGRAM_F16_GU49_GFX1201, "gfx1201"),
            (PROGRAM_Q8_GU49_GFX1201, "gfx1201"),
            (PROGRAM_F16_FUSED_GU49_GFX1100, "gfx1100"),
            (PROGRAM_Q8_FUSED_GU49_GFX1100, "gfx1100"),
            (PROGRAM_F16_FUSED_GU49_GFX1201, "gfx1201"),
            (PROGRAM_Q8_FUSED_GU49_GFX1201, "gfx1201"),
        ] {
            let nodes = program_nodes(id).expect(id);
            assert!(!nodes.is_empty(), "{id}");
            let entries = rdna_compute::railgun_window::corpus_node_entries(arch, "", &nodes)
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(entries.len(), nodes.len(), "{id}");
        }
        assert!(program_nodes(PROGRAM_Q8_GFX1201)
            .unwrap()
            .iter()
            .any(|(_, m)| m == "ffn_grouped_activation_rotate_i8_gfx1201"));
        assert!(program_nodes("no-such-program").is_err());
    }

    // ------------------------------------------------------------ exact gfx1151 (Halo) target

    fn expand_for(arch: OwnedArch, c: &BTreeMap<String, usize>) -> Vec<String> {
        let tail = arch.name();
        let key = match arch {
            OwnedArch::Gfx1100 => MIX_FAMILY,
            OwnedArch::Gfx1151 => MIX_FAMILY_GFX1151,
            OwnedArch::Gfx1201 => MIX_FAMILY_GFX1201,
        };
        let mut v = Vec::new();
        for (k, n) in c {
            for i in 0..*n {
                v.push(if k == key {
                    format!("inkling2_fz_mix_norm_rot_f32_pm_go{}_{tail}", i % 2)
                } else {
                    k.clone()
                });
            }
        }
        v
    }

    #[test]
    fn the_halo_census_is_the_closed_halod_body() {
        let f16: usize = approved_census_on(OwnedArch::Gfx1151, true).values().sum();
        let q8: usize = approved_census_on(OwnedArch::Gfx1151, false).values().sum();
        // The closed halod body is 1,072 launches (1,024 frozen + 48 route-prod); the router twin replaces the
        // 96 launches of the convert + SET pair by 48. Q8 adds 96 KV writers.
        assert_eq!((f16, q8), (1024, 1120));
        let c = approved_census_on(OwnedArch::Gfx1151, true);
        assert_eq!(
            c.get(rdna_compute::owned_pm_objects::ROUTER_GFX1151.symbol),
            Some(&48)
        );
        assert!(!c.contains_key("convert_f32_to_f16"));
        assert!(!c.contains_key("gemm_mw16_set_wmma"));
        assert!(
            approved_census_on(OwnedArch::Gfx1151, false).contains_key("kv_cache_write_q8_0_ring")
        );
        assert!(
            !approved_census_on(OwnedArch::Gfx1151, true).contains_key("kv_cache_write_q8_0_ring")
        );
        // The XTX census is the same map as before.
        for kv in [true, false] {
            assert_eq!(
                approved_census_on(OwnedArch::Gfx1100, kv),
                approved_census(kv)
            );
        }
    }

    #[test]
    fn the_halo_census_check_accepts_the_closed_set_and_refuses_everything_else() {
        let a = OwnedArch::Gfx1151;
        let ok = expand_for(a, &approved_census_on(a, true));
        assert_eq!(ok.len(), 1024);
        assert!(check_census_for(a, ok.iter().map(String::as_str), true).is_ok());
        // Wrong codec.
        assert!(check_census_for(a, ok.iter().map(String::as_str), false).is_err());
        // The incumbent router pair in place of the twin (one visit) is refused with the exact differences.
        let twin = rdna_compute::owned_pm_objects::ROUTER_GFX1151.symbol;
        let mut pair = ok.clone();
        let at = pair.iter().position(|s| s == twin).unwrap();
        pair[at] = "convert_f32_to_f16".into();
        pair.push("gemm_mw16_set_wmma".into());
        let e = check_census_for(a, pair.iter().map(String::as_str), true).unwrap_err();
        assert!(
            e.contains(&format!("{twin}: approved 48, collected 47")),
            "{e}"
        );
        assert!(
            e.contains("convert_f32_to_f16: approved 0, collected 1"),
            "{e}"
        );
        assert!(
            e.contains("gemm_mw16_set_wmma: approved 0, collected 1"),
            "{e}"
        );
        // An un-substituted hipcc occurrence of an open family (the stock route row) is refused.
        let mut bad = ok.clone();
        bad.pop();
        bad.push("inkling2_fz_route_row_f32".into());
        let e = check_census_for(a, bad.iter().map(String::as_str), true).unwrap_err();
        assert!(
            e.contains("inkling2_fz_route_row_f32: approved 0, collected 1"),
            "{e}"
        );
        // A missing launch.
        let mut short = ok.clone();
        short.pop();
        assert!(check_census_for(a, short.iter().map(String::as_str), true).is_err());
        // The two arches' censuses are not interchangeable (mix family key, closed objects).
        let x = expand_for(
            OwnedArch::Gfx1100,
            &approved_census_on(OwnedArch::Gfx1100, true),
        );
        assert!(check_census_for(a, x.iter().map(String::as_str), true).is_err());
        assert!(check_census_for(OwnedArch::Gfx1100, ok.iter().map(String::as_str), true).is_err());
        // The gfx1100 wrappers still answer for gfx1100.
        assert!(check_census(x.iter().map(String::as_str), true).is_ok());
    }

    #[test]
    fn the_strict_table_is_g4_on_gfx1100_and_unreceipted_system_on_gfx1151() {
        let t = strict_table(OwnedArch::Gfx1100).unwrap();
        assert_eq!(t.arch, "gfx1100");
        let h = strict_table(OwnedArch::Gfx1151).unwrap();
        assert_eq!(h.arch, "gfx1151");
        assert!(h.rows.iter().all(|r| r.g4_receipt.is_none()));
        assert!(
            CacheTable::for_arch("gfx1151").is_none(),
            "no G4 table for Halo"
        );
    }

    /// A launch record of a real pinned gfx1151 object, its A1 status optionally forced `Unknown`.
    fn halo_record(unknown: bool) -> railgun::kernel::LaunchRecord {
        use railgun::kernel::{FactStatus, LaunchRecord};
        let o = &rdna_compute::inkling2_mix_pm::OBJECTS[0];
        let pinned =
            railgun_corpus::PinnedReceipt::admit(o.module, "gfx1151", o.image, o.sha256, o.receipt)
                .expect("pinned receipt");
        let mut f = NodeFacts::from_pinned(&pinned, o.symbol).expect("facts");
        if unknown {
            f.facts.status = FactStatus::Unknown(vec!["base-memory-derived".into()]);
        }
        let seg = f.facts.segment_bytes as usize;
        LaunchRecord {
            symbol: o.symbol.into(),
            grid: [1, 1, 1],
            block: [64, 1, 1],
            dynamic_lds: 0,
            kernarg: vec![0; seg],
            declared: Vec::new(),
            facts: Ok(Arc::new(f)),
            allocations: Vec::new(),
        }
    }

    #[test]
    fn the_gfx1201_census_is_the_closed_r9cov_projection() {
        let sum = |m: &BTreeMap<String, usize>| m.values().sum::<usize>();
        // CENSUS section 4: fused route row 976 / 1,072, split pair 1,024 / 1,120.
        for (kv_f16, fused, split) in [(true, 976usize, 1024usize), (false, 1072, 1120)] {
            assert_eq!(sum(&approved_census_gfx1201(kv_f16, true)), fused);
            assert_eq!(sum(&approved_census_gfx1201(kv_f16, false)), split);
            // The owned scope emits the pair today.
            assert_eq!(
                approved_census_on(OwnedArch::Gfx1201, kv_f16),
                approved_census_gfx1201(kv_f16, false)
            );
        }
        let q8 = approved_census_gfx1201(false, false);
        assert_eq!(q8["kv_cache_write_q8_0_ring"], 80);
        assert_eq!(q8["kv_cache_write_q8_0"], 16);
        assert_eq!(q8["inkling2_attn_fa2_partial_pos_flat_gfx1201_q8"], 48);
        let f16 = approved_census_gfx1201(true, false);
        assert!(!f16.contains_key("kv_cache_write_q8_0_ring"));
        assert_eq!(f16["inkling2_attn_fa2_partial_pos_flat_gfx1201"], 48);
        // Not the other cards' bodies: no gfx1100 / gfx1151 symbol and no hipcc stand-in of an open family.
        for k in f16.keys() {
            assert!(!k.ends_with("_gfx1100") && !k.ends_with("_gfx1151"), "{k}");
        }
        for stock in [
            "inkling2_fz_route_row_f32",
            "inkling2_fz_gemv_mq4v2_segs",
            "inkling2_gemm_hilo_f32_r1",
            "inkling2_gemm_hilo_h16_r1",
            "inkling2_fz_attn_post_decode_f32",
        ] {
            assert!(!f16.contains_key(stock), "{stock}");
        }
        // The mix family collapses under the gfx1201 key and only under it.
        assert!(is_mix_family(
            OwnedArch::Gfx1201,
            "inkling2_fz_mix_norm_rot_q8_pm_go3_gfx1201"
        ));
        assert!(!is_mix_family(
            OwnedArch::Gfx1201,
            "inkling2_fz_mix_norm_rot_f32_pm_go0_gfx1151"
        ));
        let syms = expand_for(OwnedArch::Gfx1201, &f16);
        assert_eq!(syms.len(), 1024);
        assert_eq!(
            census_of_for(OwnedArch::Gfx1201, syms.iter().map(String::as_str)),
            f16
        );
        assert!(
            check_census_for(OwnedArch::Gfx1201, syms.iter().map(String::as_str), true).is_ok()
        );
        assert!(
            check_census_for(OwnedArch::Gfx1201, syms.iter().map(String::as_str), false).is_err()
        );
        // A stock open-family symbol in the body is a refusal.
        let mut stock = syms;
        stock[0] = "inkling2_fz_route_row_f32".into();
        assert!(
            check_census_for(OwnedArch::Gfx1201, stock.iter().map(String::as_str), true).is_err()
        );
    }

    /// The route-row switch moves the exact-gfx1201 census between the pair (default) and the fused row, and
    /// each census refuses the other's body; the other arches are not moved by it.
    #[test]
    fn the_gfx1201_census_follows_the_route_row_mode() {
        let a = OwnedArch::Gfx1201;
        for kv_f16 in [true, false] {
            // The default and the explicit split mode are the pair.
            let split = approved_census_route(a, kv_f16, RouteRowMode::Split);
            assert_eq!(split, approved_census_on(a, kv_f16));
            assert_eq!(split, approved_census_gfx1201(kv_f16, false));
            let fused = approved_census_route(a, kv_f16, RouteRowMode::Fused);
            assert_eq!(fused, approved_census_gfx1201(kv_f16, true));
            assert_eq!(fused["inkling2_fz_route_row_f32_own_gfx11"], 48);
            assert!(!fused.contains_key("inkling2_fz_route_topk_own_gfx11"));
            assert!(!fused.contains_key("inkling2_fz_route_prod_own_gfx11"));
            // The fused closure is exactly the 48 launches the pair needs one more of per layer.
            let sum = |m: &BTreeMap<String, usize>| m.values().sum::<usize>();
            assert_eq!(sum(&split) - sum(&fused), 48);
            for (route, body, other) in [
                (RouteRowMode::Split, &split, &fused),
                (RouteRowMode::Fused, &fused, &split),
            ] {
                let syms = expand_for(a, body);
                let it = || syms.iter().map(String::as_str);
                assert!(
                    check_census_route(a, route, it(), kv_f16).is_ok(),
                    "{route:?}"
                );
                assert!(check_census_route(a, route, it(), !kv_f16).is_err());
                let wrong = expand_for(a, other);
                let e = check_census_route(a, route, wrong.iter().map(String::as_str), kv_f16)
                    .expect_err("the other closure's body");
                assert!(e.contains("inkling2_fz_route_"), "{e}");
            }
            // check_census_for stays the split census.
            let syms = expand_for(a, &split);
            assert!(check_census_for(a, syms.iter().map(String::as_str), kv_f16).is_ok());
            let syms = expand_for(a, &fused);
            assert!(check_census_for(a, syms.iter().map(String::as_str), kv_f16).is_err());
        }
        // No other arch has a fused closure: its census does not move.
        for arch in [OwnedArch::Gfx1100, OwnedArch::Gfx1151] {
            assert_eq!(
                approved_census_route(arch, true, RouteRowMode::Fused),
                approved_census_on(arch, true)
            );
        }
    }

    /// Producers-v2 on (`HIPFIRE_INK_PF_DN_V2`, the default) and off: outside the owned scope (prefill,
    /// retained and eager decode) exact gfx1201 runs the v2 SiTU down twin when the switch is on; inside the
    /// owned scope it is always the certifiable grouped producer, which is what the owned census and every
    /// gfx1201 corpus program name, so the owned program is admitted with the switch on or off.
    #[test]
    fn the_owned_scope_keeps_the_grouped_situ_down_producer_with_producers_v2_on_or_off() {
        const GROUPED: &str = "ffn_situ_grouped_rotate_i8_gfx1201";
        const V2: &str = "ink_pf_situ_down_i8_v2";
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).expect("config");
        let v2 = |gfx1201, switch, owned| {
            crate::gpu_prefill::situ_down_v2_for(gfx1201, switch, owned, &cfg)
        };
        assert!(v2(true, true, false), "switch on, prefill path: v2");
        assert!(!v2(true, false, false), "switch off: grouped");
        assert!(!v2(true, true, true), "switch on, owned scope: grouped");
        assert!(!v2(true, false, true), "switch off, owned scope: grouped");
        assert!(!v2(false, true, false), "not gfx1201: grouped");
        for kv_f16 in [true, false] {
            for fused in [false, true] {
                let census = approved_census_gfx1201(kv_f16, fused);
                assert_eq!(census[GROUPED], 48);
                assert!(!census.contains_key(V2));
            }
        }
        for id in [
            PROGRAM_F16_GFX1201,
            PROGRAM_Q8_GFX1201,
            PROGRAM_F16_FUSED_GFX1201,
            PROGRAM_Q8_FUSED_GFX1201,
        ] {
            let nodes = program_nodes(id).expect(id);
            assert!(nodes.iter().any(|(s, _)| s == GROUPED), "{id}");
            assert!(!nodes.iter().any(|(s, _)| s == V2), "{id}");
        }
    }

    #[test]
    fn the_gfx1201_strict_table_is_the_exact_product_table() {
        let t = strict_table(OwnedArch::Gfx1201).unwrap();
        assert_eq!(t.arch, "gfx1201");
        assert!(t.rows.iter().all(|r| r.g4_receipt.is_none()));
        assert_eq!(
            t.rows.len(),
            CacheTable::for_arch("gfx1201").unwrap().rows.len()
        );
        assert_eq!(strict_table(OwnedArch::Gfx1100).unwrap().arch, "gfx1100");
    }

    #[test]
    fn gfx1151_is_admitted_and_refuses_while_a_family_is_unknown() {
        // The target admits exactly gfx1100, gfx1151 and gfx1201 ...
        assert_eq!(OwnedArch::from_name("gfx1151"), Some(OwnedArch::Gfx1151));
        for other in ["gfx1200", "gfx1150", "gfx942", "gfx1151x"] {
            assert_eq!(OwnedArch::from_name(other), None, "{other}");
        }
        let table = strict_table(OwnedArch::Gfx1151).unwrap();
        let expected = BTreeMap::new();
        let d = dev(&[]);
        // ... and the authoring path refuses an Unknown family with the node, the symbol and the rule.
        let sym = rdna_compute::inkling2_mix_pm::OBJECTS[0].symbol;
        let e = author_program(&[halo_record(true)], &table, &d, &expected)
            .err()
            .expect("an Unknown family is refused");
        assert_eq!(
            e,
            format!(
                "node 0 {sym} is not Proven or a witnessable Conditional: \
                 hip_direct: A1 Unknown (base-memory-derived)"
            )
        );
    }
}
