// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The GPU-facing half of the certified railgun DFlash window (design A
//! §2, §5, §6): everything `railgun::window::PreparedWindow` needs from
//! `rdna-compute` without exposing any Redline type.
//!
//! * [`WindowCorpus`] opens the JIT receipt corpus under the loaded
//!   toolchain pin, answers per-`(object, symbol)` fact lookups and admits a
//!   window manifest against the exact plan.
//! * [`Gpu::railgun_probe_allocation`] resolves a device pointer to its
//!   allocation, [`Gpu::railgun_transport_digests`] names the copy/fill
//!   objects the HIP loader holds, and [`Gpu::lower_railgun_window`] lowers a
//!   directly authored program through railgun's own gfx12 transport
//!   (`replay::railgun_lower`).
//! * [`RailgunWindowQueue`] implements `railgun::window::WindowQueue` over
//!   that lowering: it rewrites only the kernarg images and grids that
//!   changed, publishes the host writes and replays the retained indirect
//!   buffer once per submit, blocking until the queue is idle.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use redline_dispatch::aql::CancelEvidence;

use railgun::kernel::{KernelProgram, NodeFacts};
use railgun::plan::Pm4Plan;
use railgun::window::{
    FailureKind, NodeImage, QueueFailure, Quiescence, ResolvedStep, Teardown, TimedWait,
    WindowQueue,
};
use railgun::{Binding, ResourceId};
use railgun_corpus::window::{ConditionalWitness, NodeRoute, RuntimeNode, WindowManifest};
use railgun_corpus::{sha256_hex, JitCorpus};

pub use crate::railgun_quarantine::DeviceKey;
use crate::railgun_quarantine::{quarantine, quarantine_reason, refuse_if_quarantined};
pub use crate::replay::railgun_lower::LowerTiming;
use crate::replay::railgun_lower::{
    DeviceSelect, LoweringContext, OwnedBoundedWait, OwnedReplayFailure, OwnedWindowLowering,
    SelfCheckFailure,
};
use crate::replay::railgun_shadow::{arch_lowering, lookup_facts, probe};
use crate::replay::ReplayQuiescence;
use crate::Gpu;

/// Prefix of the failure `RailgunWindowQueue::submit` returns (quiescence
/// `Proven`, nothing dispatched) when the pre-submit self-check of the lowered
/// state fails: the owner treats it as a refusal to the HIP route.
pub const LOWERING_SELF_CHECK: &str = "lowering self-check";

/// Refusals shown by [`WindowCorpus::admit_manifest`] before it summarises
/// the rest as a count.
const SHOWN_REFUSALS: usize = 8;

/// The JIT receipt corpus under the loaded toolchain: per-`(object, symbol)`
/// node facts and window-manifest admission, both keyed by the arch and
/// toolchain pin of the [`Gpu`] it was opened for.
pub struct WindowCorpus {
    corpus: JitCorpus,
    arch: String,
    pin: String,
    facts: HashMap<(String, String), Result<Arc<NodeFacts>, String>>,
    /// The manifests of the last witnessed admission, parsed once per path.
    manifests: Option<(PathBuf, Vec<(PathBuf, WindowManifest)>)>,
}

impl WindowCorpus {
    /// Open the corpus at `dir` for `gpu`'s arch. Refused when the corpus was
    /// not built under the toolchain `gpu` compiles with: its pin
    /// (`SHA-256(toolchain_id)`, as the M1 shadow derives it) must equal the
    /// corpus pin.
    pub fn open(gpu: &Gpu, dir: &Path) -> Result<Self, String> {
        let pin = sha256_hex(gpu.compiler.toolchain_id().as_bytes());
        Self::open_pinned(gpu.arch.clone(), pin, dir)
    }

    fn open_pinned(arch: String, pin: String, dir: &Path) -> Result<Self, String> {
        let corpus =
            JitCorpus::open(dir).map_err(|e| format!("railgun JIT corpus rejected: {e}"))?;
        if pin != corpus.toolchain_pin() {
            return Err(format!(
                "toolchain pin {} is not the corpus pin {}",
                &pin[..16],
                &corpus.toolchain_pin()[..16]
            ));
        }
        Ok(Self {
            corpus,
            arch,
            pin,
            facts: HashMap::new(),
            manifests: None,
        })
    }

    /// The arch every lookup is made under.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// SHA-256 of the toolchain id every lookup is made under.
    pub fn toolchain_pin(&self) -> &str {
        &self.pin
    }

    /// The facts of `symbol` in the object whose SHA-256 is
    /// `artifact_sha256_hex`. Hits and refusals are cached per
    /// `(object, symbol)`; the refusal text is the M1 shadow's.
    pub fn facts(
        &mut self,
        artifact_sha256_hex: &str,
        symbol: &str,
    ) -> Result<Arc<NodeFacts>, String> {
        let key = (artifact_sha256_hex.to_owned(), symbol.to_owned());
        if let Some(hit) = self.facts.get(&key) {
            return hit.clone();
        }
        let result = lookup_facts(
            &self.corpus,
            &self.arch,
            &self.pin,
            artifact_sha256_hex,
            symbol,
        );
        self.facts.insert(key, result.clone());
        result
    }

    /// Admit the plan `nodes` (`(symbol, artifact_sha256_hex)` in plan order,
    /// every node a railgun node) against the window manifest at
    /// `manifest_json_path`. Every refusal is reported: the first
    /// [`SHOWN_REFUSALS`] verbatim and the count of the rest.
    pub fn admit_manifest(
        &self,
        manifest_json_path: &Path,
        nodes: &[(String, String)],
    ) -> Result<(), String> {
        let manifests = read_manifests(manifest_json_path)?;
        let manifest = select_manifest(&manifests, nodes)?;
        let plan = runtime_nodes(nodes);
        manifest
            .admit(&self.arch, &self.pin, &plan)
            .map_err(summarise_refusals)
    }

    /// Like [`Self::admit_manifest`], for a plan with `conditional` nodes: each
    /// node's guarded case needs the matching bind witness. `cases` are
    /// `(node index, case digest, witness kind)` exactly as
    /// `IndexedBindWitness::discharged_cases` reports them, i.e. discharged by
    /// this window's runtime bind, never taken from the manifest or receipts.
    /// The manifest(s) are parsed once per path and kept; see
    /// [`read_manifests`] for the directory form and [`select_manifest`] for
    /// how one is chosen per window shape.
    pub fn admit_manifest_witnessed(
        &mut self,
        manifest_json_path: &Path,
        nodes: &[(String, String)],
        cases: &[(usize, &str, &str)],
    ) -> Result<(), String> {
        if self.manifests.as_ref().map(|(p, _)| p.as_path()) != Some(manifest_json_path) {
            let manifests = read_manifests(manifest_json_path)?;
            self.manifests = Some((manifest_json_path.to_owned(), manifests));
        }
        let manifest = select_manifest(&self.manifests.as_ref().expect("just stored").1, nodes)?;
        let plan = runtime_nodes(nodes);
        let witnesses: Vec<ConditionalWitness<'_>> = cases
            .iter()
            .map(|(index, case, kind)| ConditionalWitness {
                index: *index as u32,
                case_sha256: case,
                kind,
            })
            .collect();
        manifest
            .admit_with(&self.arch, &self.pin, &plan, &witnesses)
            .map_err(summarise_refusals)
    }
}

/// Print where every mismatching kernarg buffer sits relative to the bound
/// allocations and to the other kernarg buffers, and which bound image words
/// point into (or just beside) it: the evidence for telling VA aliasing, an
/// out-of-bounds write from a neighbouring allocation and a stale cache line
/// apart.
fn mismatch_report(
    f: &SelfCheckFailure,
    resources: &[(u64, u64)],
    names: &[String],
    kernargs: &[(u64, usize, usize)],
    images: &[&[u8]],
) -> Vec<String> {
    let mut out = Vec::new();
    const NEAR: u64 = 1 << 16;
    let label = |r: usize| match names.get(r).map(String::as_str) {
        Some(n) if !n.is_empty() => format!("r{r}({n})"),
        _ => format!("r{r}"),
    };
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    out.push(format!(
        "[dflash-railgun]   {} of {} kernarg buffers differ; pool VA span {:#x}..{:#x}",
        f.kernarg.len(),
        kernargs.len(),
        kernargs.iter().map(|k| k.0).min().unwrap_or(0),
        kernargs.iter().map(|k| k.0 + k.2 as u64).max().unwrap_or(0)
    ));
    for m in f.kernarg.iter().take(8) {
        let (lo, hi) = (m.address, m.address + m.allocation.max(m.length) as u64);
        let overlapping: Vec<String> = resources
            .iter()
            .enumerate()
            .filter(|(_, (b, n))| *b < hi && lo < b + n)
            .map(|(r, (b, n))| format!("{}[{b:#x}+{n}]", label(r)))
            .collect();
        let below = resources
            .iter()
            .enumerate()
            .filter(|(_, (b, n))| b + n <= lo)
            .max_by_key(|(_, (b, n))| b + n)
            .map(|(r, (b, n))| format!("{} ends {} B below", label(r), lo - (b + n)));
        let above = resources
            .iter()
            .enumerate()
            .filter(|(_, (b, _))| *b >= hi)
            .min_by_key(|(_, (b, _))| *b)
            .map(|(r, (b, _))| format!("{} starts {} B above", label(r), b - hi));
        let neighbours: Vec<usize> = kernargs
            .iter()
            .enumerate()
            .filter(|(i, k)| *i != m.node && k.0 < hi + NEAR && lo < k.0 + k.2 as u64 + NEAR)
            .map(|(i, _)| i)
            .collect();
        let pointing: Vec<String> = images
            .iter()
            .enumerate()
            .flat_map(|(n, img)| {
                img.chunks_exact(8).enumerate().filter_map(move |(w, c)| {
                    let v = u64::from_le_bytes(c.try_into().expect("8 bytes"));
                    (v + NEAR >= lo && v < hi + NEAR).then(|| format!("node {n} +{}={v:#x}", w * 8))
                })
            })
            .take(8)
            .collect();
        out.push(format!(
            "[dflash-railgun]   node {} {}: buffer {:#x}+{} (alloc {}), {} differing bytes; \
             expected {} actual {}; overlaps program resources: {}; nearest: {} / {}; \
             kernarg buffers within 64 KiB: {neighbours:?}; bound image words near it: {pointing:?}",
            m.node,
            m.symbol,
            m.address,
            m.length,
            m.allocation,
            m.differing_bytes,
            hex(&m.expected_head),
            hex(&m.actual_head),
            if overlapping.is_empty() { "none".to_owned() } else { overlapping.join(" ") },
            below.unwrap_or_else(|| "-".into()),
            above.unwrap_or_else(|| "-".into()),
        ));
    }
    out
}

fn read_manifest(path: &Path) -> Result<WindowManifest, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("window manifest {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("window manifest {}: {e}", path.display()))
}

/// The manifest(s) at `path`: one file, or every `*.json` of a directory
/// (sorted by name), each certifying one window node sequence. A window's
/// node sequence depends on its shape family (ring wrap, concat segments,
/// attention block), so one manifest covers one family; a directory of
/// manifests covers several.
fn read_manifests(path: &Path) -> Result<Vec<(PathBuf, WindowManifest)>, String> {
    if !path.is_dir() {
        return Ok(vec![(path.to_owned(), read_manifest(path)?)]);
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|e| format!("window manifest directory {}: {e}", path.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!(
            "window manifest directory {} holds no *.json manifest",
            path.display()
        ));
    }
    files
        .into_iter()
        .map(|f| read_manifest(&f).map(|m| (f, m)))
        .collect()
}

/// The manifest that certifies `nodes` (`(symbol, artifact_sha256_hex)` in
/// plan order). With a single manifest it is that one, so a mismatch is
/// reported node by node by the admission itself. With several, it is the
/// first whose node sequence equals the plan's exactly; none is a refusal that
/// names the plan's sequence so the missing manifest can be generated. Pure
/// host work: nothing is mutated.
fn select_manifest<'m>(
    manifests: &'m [(PathBuf, WindowManifest)],
    nodes: &[(String, String)],
) -> Result<&'m WindowManifest, String> {
    if let [(_, only)] = manifests {
        return Ok(only);
    }
    let same = |m: &WindowManifest| {
        m.nodes.len() == nodes.len()
            && m.nodes
                .iter()
                .zip(nodes)
                .all(|(r, (symbol, sha))| &r.symbol == symbol && &r.artifact_sha256 == sha)
    };
    manifests
        .iter()
        .map(|(_, m)| m)
        .find(|m| same(m))
        .ok_or_else(|| {
            let sequence: String = nodes.iter().map(|(s, a)| format!("{s}\t{a}\n")).collect();
            format!(
                "no window manifest of the {} loaded covers this window's node sequence \
                 ({} nodes, sequence {}); dump it with HIPFIRE_DFLASH_RAILGUN_SEQUENCE_OUT \
                 and generate its manifest",
                manifests.len(),
                nodes.len(),
                &sha256_hex(sequence.as_bytes())[..16]
            )
        })
}

fn runtime_nodes(nodes: &[(String, String)]) -> Vec<RuntimeNode<'_>> {
    nodes
        .iter()
        .map(|(symbol, sha)| RuntimeNode {
            symbol,
            artifact_sha256: sha,
            route: NodeRoute::Railgun,
        })
        .collect()
}

fn summarise_refusals(refusals: Vec<railgun_corpus::window::WindowRefusal>) -> String {
    let shown: Vec<String> = refusals
        .iter()
        .take(SHOWN_REFUSALS)
        .map(ToString::to_string)
        .collect();
    let rest = refusals.len().saturating_sub(SHOWN_REFUSALS);
    let more = if rest == 0 {
        String::new()
    } else {
        format!("; and {rest} more")
    };
    format!(
        "window manifest refused the plan ({} refusals): {}{more}",
        refusals.len(),
        shown.join("; ")
    )
}

/// SHA-256 object digests of railgun's typed copy and fill kernels as the
/// HIP loader holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RailgunTransportDigests {
    pub copy: [u8; 32],
    pub fill: [u8; 32],
}

impl Gpu {
    /// The allocation containing device address `addr` (`hipMemGetAddressRange`).
    pub fn railgun_probe_allocation(&self, addr: u64) -> Result<Binding, String> {
        probe(&self.hip, addr)
    }

    /// Read `len` bytes from the start of the live device allocation `a`
    /// (exactly the allocation `hipMemGetAddressRange` reports for `a.base`:
    /// a binding that is not one is refused, so no arbitrary address is ever
    /// dereferenced). For owners that seal loader-written tables.
    pub fn railgun_read_allocation(&self, a: Binding, len: usize) -> Result<Vec<u8>, String> {
        let live = probe(&self.hip, a.base)?;
        if live != a {
            return Err(format!(
                "allocation {:#x}+{} is not the live allocation {:#x}+{}",
                a.base, a.bytes, live.base, live.bytes
            ));
        }
        if len as u64 > a.bytes {
            return Err(format!(
                "{len} bytes exceed the {}-byte allocation {:#x}",
                a.bytes, a.base
            ));
        }
        // SAFETY: `a` is exactly the live allocation the runtime reports for
        // its base address; the borrowed buffer is only read through and its
        // drop never frees (it is not the owner).
        let buf = unsafe {
            hip_bridge::DeviceBuffer::from_raw(
                a.base as usize as *mut std::ffi::c_void,
                a.bytes as usize,
            )
        };
        let mut host = vec![0u8; len];
        self.hip
            .memcpy_dtoh_at(&mut host, &buf, 0)
            .map_err(|e| format!("device read {:#x}: {e:?}", a.base))?;
        Ok(host)
    }

    /// SHA-256 of the code object `symbol` is loaded from (lowercase hex): the
    /// exact-artifact identity an owner keys its program on.
    pub fn railgun_loaded_digest(&self, symbol: &str) -> Result<String, String> {
        self.loaded_owner(symbol)
            .map(|(_, artifact)| artifact.id().to_hex())
            .map_err(|e| format!("{symbol}: {e}"))
    }

    /// Register an externally emitted code object (a PeaceMaker `.co`/`.hxaco`
    /// that no JIT corpus indexes) for railgun: admit its receipt against the
    /// object's bytes and the pinned SHA-256 (`railgun_corpus::PinnedReceipt`),
    /// load it as module `module` exporting `symbols`, prove each symbol's
    /// loaded owner is exactly those bytes, and return each symbol's facts in
    /// `symbols` order. Afterwards [`Self::railgun_resolve_artifacts`] resolves
    /// nodes authored from those facts like any loaded kernel. Refused inside
    /// plan mode (a plan-mode load would be recorded, not performed).
    pub fn railgun_register_pinned_object(
        &mut self,
        module: &'static str,
        image: Arc<[u8]>,
        pinned_sha256: &str,
        receipt_json: &[u8],
        symbols: &[&str],
    ) -> Result<Vec<Arc<NodeFacts>>, String> {
        refuse_if_quarantined(&self.railgun_device_key())?;
        if self.plan_mode_active() {
            return Err(format!(
                "{module}: a pinned object cannot be registered inside plan mode"
            ));
        }
        let pinned = railgun_corpus::PinnedReceipt::admit(
            module,
            &self.arch,
            &image,
            pinned_sha256,
            receipt_json,
        )?;
        let mut facts = Vec::with_capacity(symbols.len());
        for symbol in symbols {
            // Refuse a symbol the receipt does not certify before loading anything for it.
            let node = NodeFacts::from_pinned(&pinned, symbol)?;
            self.ensure_embedded_kernel(module, Arc::clone(&image), symbol)
                .map_err(|e| format!("{module}: load {symbol}: {e}"))?;
            let loaded = self.railgun_loaded_digest(symbol)?;
            if loaded != pinned_sha256 {
                return Err(format!(
                    "{module}: {symbol} is owned by object {loaded}, not the pinned {pinned_sha256}"
                ));
            }
            facts.push(Arc::new(node));
        }
        Ok(facts)
    }

    /// The railgun receipt corpus directory that ships beside the installed
    /// kernel pack this process loads objects from: `<pack arch dir>/../../
    /// railgun-corpus` (see [`corpus_beside_pack`]). `None` when no pack is
    /// installed (objects are JIT-compiled, so no corpus can name them). The
    /// directory is not checked for existence or contents here.
    pub fn railgun_pack_corpus_dir(&self) -> Option<PathBuf> {
        self.compiler
            .installed_pack_dir()
            .and_then(corpus_beside_pack)
    }

    /// Where this process's kernel objects live, for an owner that builds a
    /// receipt corpus from them (see [`RailgunProvisionContext`]).
    pub fn railgun_provision_context(&self) -> RailgunProvisionContext {
        let hot_dir = self.compiler.hot_cache_dir().to_path_buf();
        RailgunProvisionContext {
            arch: self.arch.clone(),
            toolchain_id: self.compiler.toolchain_id().to_owned(),
            local_corpus_dir: local_corpus_dir(&hot_dir, &self.arch),
            installed_pack_dir: self.compiler.installed_pack_dir().map(Path::to_path_buf),
            hot_dir,
        }
    }

    /// Load railgun's copy and fill kernels (idempotent) and return the
    /// digests of the code objects that own them. Refused inside plan mode:
    /// a plan-mode load would be recorded, not performed.
    pub fn railgun_transport_digests(&mut self) -> Result<RailgunTransportDigests, String> {
        if self.plan_mode_active() {
            return Err("railgun transport kernels cannot be loaded inside plan mode".to_owned());
        }
        self.ensure_kernel_public(
            railgun::copy::MODULE,
            railgun::copy::SOURCE,
            railgun::copy::COPY_SYMBOL,
        )
        .map_err(|e| format!("{}: {e}", railgun::copy::COPY_SYMBOL))?;
        self.ensure_kernel_public(
            railgun::copy::FILL_MODULE,
            railgun::copy::FILL_SOURCE,
            railgun::copy::FILL_SYMBOL,
        )
        .map_err(|e| format!("{}: {e}", railgun::copy::FILL_SYMBOL))?;
        let digest = |symbol: &str| -> Result<[u8; 32], String> {
            self.loaded_owner(symbol)
                .map(|(_, artifact)| artifact.id().0)
                .map_err(|e| format!("{symbol}: {e}"))
        };
        Ok(RailgunTransportDigests {
            copy: digest(railgun::copy::COPY_SYMBOL)?,
            fill: digest(railgun::copy::FILL_SYMBOL)?,
        })
    }

    /// Compile (into the hot cache) and load every module a receipt-corpus program's nodes name, each from
    /// the registry entry `railgun-jit-corpus from-cache` looks it up by ([`corpus_node_entries`] under
    /// this compiler's flags), so the hot cache holds the object under the key the subcommand requires
    /// whatever this process happened to launch before, and nothing of the program is first compiled inside a
    /// later plan-mode collection. `nodes` is the program's distinct `(symbol, module)` list. Idempotent (a
    /// node whose symbol is already loaded is skipped before any registry work); refused inside plan mode.
    pub fn railgun_corpus_program_modules(
        &mut self,
        nodes: &[(String, String)],
    ) -> Result<(), String> {
        if self.plan_mode_active() {
            return Err(
                "receipt-corpus program modules cannot be loaded inside plan mode".to_owned(),
            );
        }
        let missing: Vec<(String, String)> = nodes
            .iter()
            .filter(|(symbol, _)| !self.functions.contains_key(symbol.as_str()))
            .cloned()
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let nodes = missing.as_slice();
        let entries = corpus_node_entries(&self.arch, &self.compiler.extra_flags, nodes)?;
        for ((symbol, module), entry) in nodes.iter().zip(&entries) {
            self.ensure_kernel_public(entry.module, entry.source(), symbol)
                .map_err(|e| format!("module {module} (node {symbol}): {e}"))?;
        }
        Ok(())
    }

    /// The canonical `domain:bus:device.function` PCI address of this `Gpu`'s
    /// HIP device: the identity an owned gfx1100 window matches to its ROCr
    /// agent ([`Self::railgun_lowering_context`]). One `hipDeviceGetPCIBusId`
    /// call and a parse; no HSA runtime is touched, so an owner can check it
    /// at admission.
    pub fn railgun_device_pci_address(&self) -> Result<String, String> {
        self.railgun_device_pci().map(|p| p.to_string())
    }

    fn railgun_device_pci(&self) -> Result<redline_dispatch::aql::PciBusId, String> {
        let bdf = self
            .hip
            .device_pci_bus_id(self.device_id)
            .map_err(|e| format!("device {} PCI address: {e}", self.device_id))?;
        bdf.parse::<redline_dispatch::aql::PciBusId>()
            .map_err(|e| format!("device {} PCI address {bdf:?}: {e}", self.device_id))
    }

    /// The shared lowering context of this device: one HSA runtime and device,
    /// the host and retained kernarg pools and every loaded code object,
    /// created once by the owner and handed to every
    /// [`Self::lower_railgun_window`]. gfx12, or exact gfx1100 (this `Gpu`'s
    /// HIP device is matched to its ROCr agent by PCI bus address; every other
    /// gfx11 part refuses).
    pub fn railgun_lowering_context(&self) -> Result<RailgunLoweringContext, String> {
        let select = if self.arch == "gfx1100" {
            DeviceSelect::Pci(self.railgun_device_pci()?)
        } else {
            DeviceSelect::Ordinal(
                usize::try_from(self.device_id)
                    .map_err(|_| format!("device ordinal {} is negative", self.device_id))?,
            )
        };
        Ok(RailgunLoweringContext {
            inner: LoweringContext::new(select)?,
            device: self.railgun_device_key(),
        })
    }

    /// The owned plan of `program` on exact gfx1100 with the pinned G4 table
    /// attached ([`railgun::g4::plan_with_pinned_g4`]): the table must
    /// authenticate, this device's live stack (read by PCI address) must be
    /// the probe's, `backing` (the caller's allocation ledger) must place
    /// every mutable hazard resource in local `hipMalloc` VRAM, and the plan
    /// must be a full dependent trace equal to the `TierD` plan. Otherwise
    /// the strict `UnreceiptedSystem` plan and the refusal reason. Opt-in:
    /// no product path calls it.
    pub fn railgun_plan_with_pinned_g4(
        &self,
        program: &KernelProgram,
        backing: &dyn Fn(&railgun::Binding) -> railgun::g4::G4Backing,
    ) -> Result<(Pm4Plan, Result<railgun::g4::G4Attach, String>), String> {
        let table = railgun::plan::CacheTable::for_arch(&program.arch)
            .ok_or_else(|| format!("railgun has no cache table for {}", program.arch))?;
        let host = self
            .railgun_device_pci_address()
            .and_then(|bus| railgun::g4::G4HostIdentity::read_live(&self.arch, &bus));
        Ok(match host {
            Ok(host) => railgun::g4::plan_with_pinned_g4(program, &table, &host, backing),
            Err(e) => (
                railgun::plan::plan(program, &table, railgun::plan::RowPolicy::UnreceiptedSystem),
                Err(format!("live G4 host identity: {e}")),
            ),
        })
    }

    /// The gfx11 command dwords railgun emits for `plan` (host only; every
    /// dispatch is a synthetic packet with the node's grid, identical for any
    /// two plans of `program`), so two plans of one program compare by IB
    /// bytes without a device.
    #[cfg(feature = "lab")]
    pub fn railgun_host_gfx11_dwords(
        program: &KernelProgram,
        plan: &Pm4Plan,
    ) -> Result<Vec<u32>, String> {
        crate::replay::railgun_lower::host_gfx11_dwords(program, plan)
    }

    /// Lab: the gfx11 command dwords of the retained Redline PM4 tape this device last prepared (read-only).
    #[cfg(feature = "lab")]
    pub fn lab_retained_pm4_gfx11_dwords(&self) -> Option<Vec<u32>> {
        self.replay
            .lab_retained_pm4_gfx11_dwords()
            .map(<[u32]>::to_vec)
    }

    /// Lab: the gfx12 command dwords of the retained Redline PM4 tape this device last prepared (read-only).
    #[cfg(feature = "lab")]
    pub fn lab_retained_pm4_gfx12_dwords(&self) -> Option<Vec<u32>> {
        self.replay
            .lab_retained_pm4_gfx12_dwords()
            .map(<[u32]>::to_vec)
    }

    /// The quarantine key of this device: `pci:<address>` when the PCI
    /// address resolves, else `hip:<ordinal>`.
    pub fn railgun_device_key(&self) -> DeviceKey {
        match self.railgun_device_pci_address() {
            Ok(address) => DeviceKey::from_pci(&address),
            Err(_) => DeviceKey::from_ordinal(self.device_id),
        }
    }

    /// Why this device is quarantined for railgun, if it is (cleared only by
    /// process restart).
    pub fn railgun_device_quarantine(&self) -> Option<String> {
        quarantine_reason(&self.railgun_device_key())
    }

    /// `(name, base, bytes)` of every live `Gpu` scratch slot (the lazily
    /// grown, replaced-on-growth buffers of `scratch::ScratchState`). A cached
    /// railgun skeleton that binds a pointer into one is stale after that slot
    /// grows (see `scratch::scratch_growth_epoch`); this names them for the
    /// `HIPFIRE_DFLASH_RAILGUN_DEBUG` resource table.
    pub fn railgun_scratch_slots(&self) -> Vec<(String, u64, u64)> {
        let sc = &self.scratch;
        let mut out = Vec::new();
        macro_rules! buf {
            ($($f:ident),* $(,)?) => {$(
                if let Some(b) = &sc.$f {
                    out.push((stringify!($f).to_owned(), b.as_ptr() as usize as u64, b.size() as u64));
                }
            )*};
        }
        macro_rules! tensor {
            ($($f:ident),* $(,)?) => {$(
                if let Some(t) = &sc.$f {
                    out.push((stringify!($f).to_owned(), t.buf.as_ptr() as usize as u64, t.buf.size() as u64));
                }
            )*};
        }
        tensor!(
            mq_signs1,
            mq_signs2,
            mq_signs1_128,
            mq_signs2_128,
            mq_x_rot,
            argmax_host,
            gemv_residual_tmp,
            mq6_fp8_x_rot
        );
        buf!(
            mq_x_rot_fp8,
            mq_x_q8,
            mq_x_scales,
            mq_rmsnorm_wavegrid_scratch,
            gdn_pair_counters,
            mq_rmsnorm_awq_wavegrid_scratch,
            fp16_x_scratch,
            qsa_select_scores,
            gdn_state_f32,
            qsa_gather_f16,
            fp8_x_scratch,
            q8_1_mmq_x_scratch,
            int4_mmq_x_scratch,
            int4_mmq_down_scratch,
            q8_a8_x_scratch,
            mq8_x_scratch,
            int8_mmq_x_scratch,
            int8_mmq_down_x_scratch,
            mq4v2_fp8_x_scratch,
            mq4v2_fp8_half_sums_scratch,
            mq4v2_fp8_row_scales_scratch,
            fp8_verify_x8_scratch,
            fp8_verify_scales_scratch,
            fp8_f2_weights,
            ksplit_det_partials,
            sample_partials,
            fa2_q16_scratch,
            fa2_fp8_q_scratch
        );
        out
    }

    /// What the last failed pre-submit self-check found about the VA ranges of
    /// its mismatching kernarg buffers that only the HIP runtime can answer:
    /// whether `hipMemGetAddressRange` tracks an allocation containing each
    /// one. Consumes the record.
    pub fn railgun_probe_self_check_failure(&self) -> Option<String> {
        let ranges = LAST_SELF_CHECK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;
        let lines: Vec<String> = ranges
            .iter()
            .map(|(node, addr, len)| match probe(&self.hip, *addr) {
                Ok(b) => format!(
                    "node {node}: kernarg {addr:#x}+{len} lies INSIDE HIP-tracked allocation {:#x}+{} (VA aliasing)",
                    b.base, b.bytes
                ),
                Err(e) => format!("node {node}: kernarg {addr:#x}+{len} is not in a HIP-tracked allocation ({e})"),
            })
            .collect();
        Some(lines.join("; "))
    }

    /// Lower `program` (one single-segment, all-PM4 window) through railgun's
    /// own gfx12 transport on this device. Every node's symbol must be loaded
    /// and owned by exactly the code object its `kref` certifies; a node
    /// without a `kref`, or whose loaded object digest differs, refuses the
    /// whole lowering. Nothing is submitted.
    pub fn lower_railgun_window(
        &self,
        ctx: &mut RailgunLoweringContext,
        program: &KernelProgram,
        plan: &Pm4Plan,
    ) -> Result<RailgunWindowQueue, String> {
        let artifacts = self.railgun_resolve_artifacts(program)?;
        ctx.lower(&self.arch, program, plan, &artifacts)
    }

    /// The loaded code object behind every node of `program`, each proven to
    /// be exactly the object the node's `kref` certifies (a node without a
    /// `kref`, or whose loaded digest differs, refuses). Host-side and
    /// quick; the result is what [`RailgunLoweringContext::lower`] needs and
    /// is `Send`, so the lowering itself can run on another thread.
    pub fn railgun_resolve_artifacts(
        &self,
        program: &KernelProgram,
    ) -> Result<RailgunArtifacts, String> {
        if program.arch != self.arch {
            return Err(format!(
                "program arch {} is not the device arch {}",
                program.arch, self.arch
            ));
        }
        let mut artifacts = Vec::with_capacity(program.nodes.len());
        for (i, node) in program.nodes.iter().enumerate() {
            let kref = node.kref.as_ref().ok_or_else(|| {
                format!("node {i} {}: no certified kernel reference", node.symbol)
            })?;
            let (_, artifact) = self
                .loaded_owner(&node.symbol)
                .map_err(|e| format!("node {i} {}: {e}", node.symbol))?;
            let loaded = artifact.id().to_hex();
            if loaded != kref.artifact_sha256 {
                return Err(format!(
                    "node {i} {}: loaded object {loaded} is not the certified object {}",
                    node.symbol, kref.artifact_sha256
                ));
            }
            artifacts.push(artifact.clone());
        }
        Ok(RailgunArtifacts {
            arch: self.arch.clone(),
            artifacts,
        })
    }

    /// Prove every co-resident group of `plan` can be resident at once on
    /// this device and record the proof in `plan` (`Pm4Plan::admit_residency`).
    ///
    /// Per member node: the loaded function of its symbol must be owned by
    /// exactly the code object its `kref` certifies (the same proof as
    /// [`Self::railgun_resolve_artifacts`]); its workgroups per compute unit
    /// are HIP's occupancy calculator over that loaded object's emitted
    /// descriptor (VGPR, SGPR, LDS, scratch) at the node's block size and
    /// dynamic LDS, and the compute-unit count is
    /// `hipDeviceAttributeMultiprocessorCount`, the unit that calculator
    /// counts in. An occupancy error or a negative answer refuses; zero is
    /// left to the planner, which refuses it.
    ///
    /// Obligation (not checked here): the group runs on an exclusive device.
    /// A fabric job owns the card while its persistent workgroups are
    /// resident, so nothing else may hold compute units on this device for
    /// the group's lifetime (no HIP kernel, no second queue, no other
    /// process): the proof is a statement about an otherwise idle device.
    pub fn railgun_admit_residency(
        &self,
        program: &KernelProgram,
        plan: &mut Pm4Plan,
    ) -> Result<(), String> {
        if program.arch != self.arch {
            return Err(format!(
                "program arch {} is not the device arch {}",
                program.arch, self.arch
            ));
        }
        if plan.groups.is_empty() {
            return Ok(());
        }
        self.bind_thread()
            .map_err(|e| format!("bind device {}: {e}", self.device_id))?;
        let units = self
            .hip
            .get_device_attribute(
                crate::profiler::HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                self.device_id,
            )
            .map_err(|e| format!("multiprocessor count of device {}: {e}", self.device_id))?;
        let compute_units = u32::try_from(units)
            .ok()
            .filter(|&u| u > 0)
            .ok_or_else(|| format!("device {} reports {units} multiprocessors", self.device_id))?;
        let ranges: Vec<std::ops::Range<usize>> =
            plan.groups.iter().map(|g| g.nodes.clone()).collect();
        for (g, range) in ranges.into_iter().enumerate() {
            let members = program.nodes.get(range.clone()).ok_or_else(|| {
                format!(
                    "co-resident group {g} {range:?} is past the program's {} nodes",
                    program.nodes.len()
                )
            })?;
            let mut blocks = Vec::with_capacity(members.len());
            for (k, node) in members.iter().enumerate() {
                let i = range.start + k;
                let kref = node.kref.as_ref().ok_or_else(|| {
                    format!("node {i} {}: no certified kernel reference", node.symbol)
                })?;
                let (_, artifact) = self
                    .loaded_owner(&node.symbol)
                    .map_err(|e| format!("node {i} {}: {e}", node.symbol))?;
                let loaded = artifact.id().to_hex();
                if loaded != kref.artifact_sha256 {
                    return Err(format!(
                        "node {i} {}: loaded object {loaded} is not the certified object {}",
                        node.symbol, kref.artifact_sha256
                    ));
                }
                let func = self
                    .functions
                    .get(&node.symbol)
                    .ok_or_else(|| format!("node {i} {}: function is not loaded", node.symbol))?;
                let threads = node.block[0]
                    .checked_mul(node.block[1])
                    .and_then(|t| t.checked_mul(node.block[2]))
                    .filter(|&t| t > 0)
                    .ok_or_else(|| {
                        format!(
                            "node {i} {}: block {:?} is not a thread count",
                            node.symbol, node.block
                        )
                    })?;
                let fits = self
                    .hip
                    .occupancy_max_active_blocks(func, threads, node.dynamic_lds as usize)
                    .map_err(|e| format!("node {i} {}: occupancy: {e}", node.symbol))?;
                blocks.push(u32::try_from(fits).map_err(|_| {
                    format!(
                        "node {i} {}: occupancy calculator answered {fits}",
                        node.symbol
                    )
                })?);
            }
            plan.admit_residency(program, g, compute_units, &blocks)?;
        }
        Ok(())
    }

    /// Write the pointer fields, declared null fields and declared `u32`
    /// scalars of binding-record arena `arena` of `program`
    /// (`KernelProgram::binding_record_image` over the authored bindings:
    /// each pointer field is `base(resource) + interior`, each null field 8
    /// zero bytes, each scalar its declared value) into the arena's device
    /// allocation, then read every field back and compare (a null field must
    /// read back as zero). The arena's
    /// binding must be exactly the live allocation HIP reports for its base.
    /// Fields are written at their arena offsets, adjacent ones in one copy;
    /// the other bytes of the records are the caller's. Returns the number
    /// of fields (pointers, nulls and scalars) written; any readback
    /// mismatch is an `Err`.
    /// Refused inside plan mode.
    pub fn railgun_write_binding_records(
        &self,
        program: &KernelProgram,
        arena: ResourceId,
    ) -> Result<usize, String> {
        if self.plan_mode_active() {
            return Err("binding records cannot be written inside plan mode".to_owned());
        }
        let image = program.binding_record_image(arena, &program.resources)?;
        let writes = image.writes();
        let binding = *program
            .resources
            .get(arena.0 as usize)
            .ok_or_else(|| format!("no binding for arena {}", arena.0))?;
        let live = probe(&self.hip, binding.base)?;
        if live != binding {
            return Err(format!(
                "arena {} {:#x}+{} is not the live allocation {:#x}+{}",
                arena.0, binding.base, binding.bytes, live.base, live.bytes
            ));
        }
        // SAFETY: `binding` is exactly the live allocation the runtime reports
        // for its base address; the borrowed buffer is only written inside
        // that allocation (every field was bounds-checked by the image) and
        // its drop never frees (it is not the owner).
        let buf = unsafe {
            hip_bridge::DeviceBuffer::from_raw(
                binding.base as usize as *mut std::ffi::c_void,
                binding.bytes as usize,
            )
        };
        self.bind_thread()
            .map_err(|e| format!("bind device {}: {e}", self.device_id))?;
        let mut end = 0u64;
        let mut run: Vec<u8> = Vec::new();
        let mut run_at = 0u64;
        for (at, bytes) in &writes {
            let at = *at;
            if at < end {
                return Err(format!(
                    "arena {}: field at +{at} overlaps the previous field ending at +{end}",
                    arena.0
                ));
            }
            if at != end && !run.is_empty() {
                self.hip
                    .memcpy_htod_offset(&buf, run_at as usize, &run)
                    .map_err(|e| format!("arena {} write +{run_at}: {e}", arena.0))?;
                run.clear();
            }
            if run.is_empty() {
                run_at = at;
            }
            run.extend_from_slice(bytes);
            end = at + bytes.len() as u64;
        }
        if !run.is_empty() {
            self.hip
                .memcpy_htod_offset(&buf, run_at as usize, &run)
                .map_err(|e| format!("arena {} write +{run_at}: {e}", arena.0))?;
        }
        if writes.is_empty() {
            return Ok(0);
        }
        let back = self.railgun_read_allocation(binding, end as usize)?;
        for (at, bytes) in &writes {
            let got = &back[*at as usize..*at as usize + bytes.len()];
            if got != bytes.as_slice() {
                return Err(format!(
                    "arena {} field +{at}: read back {got:02x?}, wrote {bytes:02x?}",
                    arena.0
                ));
            }
        }
        Ok(image.len())
    }
}

/// The shared gfx12 lowering context of one owner (see
/// [`Gpu::railgun_lowering_context`]): created once, lent to every skeleton
/// lowering. Dropping it releases only what no skeleton still holds.
pub struct RailgunLoweringContext {
    inner: LoweringContext,
    device: DeviceKey,
}

impl RailgunLoweringContext {
    /// Distinct code objects loaded so far (each once for the whole context).
    pub fn loaded_objects(&self) -> usize {
        self.inner.loaded_objects()
    }

    /// Lower `program` (one single-segment, all-PM4 window) through railgun's
    /// own gfx12 transport with the code objects `artifacts` resolved on the
    /// owner thread. Needs no `Gpu`, so it may run on a background thread.
    /// Nothing is submitted.
    pub fn lower(
        &mut self,
        arch: &str,
        program: &KernelProgram,
        plan: &Pm4Plan,
        artifacts: &RailgunArtifacts,
    ) -> Result<RailgunWindowQueue, String> {
        refuse_if_quarantined(&self.device)?;
        if artifacts.arch != arch || program.arch != arch {
            return Err(format!(
                "program arch {}, artifacts for {}, device arch {arch}",
                program.arch, artifacts.arch
            ));
        }
        if !plan.groups.is_empty() {
            plan.group_admission()?;
        }
        // The certificate slot of what is being lowered: `Certified`, or (lab
        // builds only) `LabPending`. The plan must be the program's own.
        let admission = program.admission();
        if plan.admission() != admission {
            return Err(format!(
                "plan admission {:?} is not the program's {admission:?} (plan built from another program)",
                plan.admission()
            ));
        }
        let admitted_grids = admitted_group_grids(program, plan)?;
        let (lowering, timing) =
            self.inner
                .lower(program, plan, arch_lowering(arch), &artifacts.artifacts)?;
        Ok(RailgunWindowQueue {
            resources: program
                .resources
                .iter()
                .map(|r| (r.base, r.bytes))
                .collect(),
            resource_names: Vec::new(),
            symbols: program.nodes.iter().map(|n| n.symbol.clone()).collect(),
            self_check: false,
            last: vec![None; program.nodes.len()],
            grids: program.nodes.iter().map(|n| Some(n.grid)).collect(),
            admitted_grids,
            lowering,
            failure: None,
            device: self.device.clone(),
            torn_down: false,
            teardown_report: None,
            poison: None,
            in_flight: false,
            timing,
            admission,
        })
    }
}

/// The loaded code objects of one program's nodes, resolved by
/// [`Gpu::railgun_resolve_artifacts`].
#[derive(Clone)]
pub struct RailgunArtifacts {
    arch: String,
    artifacts: Vec<crate::code_object::RecordedArtifact>,
}

// SAFETY: the context is owned by one window builder and only used through
// `&mut self` on the thread that holds the `Gpu`, exactly like
// `RailgunWindowQueue` (see the justification there): its HSA runtime, pools
// and loaded objects are plain handles with no thread affinity.
unsafe impl Send for RailgunLoweringContext {}

/// Failing kernarg buffers of the last self-check: `(node, VA, length)`.
static LAST_SELF_CHECK: Mutex<Option<Vec<(usize, u64, usize)>>> = Mutex::new(None);

/// `railgun::window::WindowQueue` over railgun's owned gfx12 lowering: one
/// retained indirect buffer, one kernarg buffer per node. Only the kernarg
/// images and grids that differ from what the queue last held are rewritten.
/// `submit` replays the whole tape and blocks until the queue is idle, so a
/// successful submit has already proven quiescence. `submit_nowait` publishes
/// the same replay and returns with it in flight: the kernarg buffers, grids
/// and indirect buffer belong to the GPU until `wait` returns, so a submit
/// (blocking or not) while one is in flight is refused before anything is
/// written, and `wait` is what proves quiescence and reports the outcome.
/// `wait` keeps its 5 s `DEFAULT_WAIT_TIMEOUT` semantics (inactivate on
/// timeout) for non-persistent use.
///
/// Persistent cancel (`supports_persistent_cancel`): `wait_timeout` waits
/// without tearing down, `raise_poison` stores into a host-mapped
/// [`HostPoisonCell`] without touching this queue, and `teardown` inactivates
/// the queue and reports `Proven` only when the completion signal reached zero
/// afterwards; otherwise the device is quarantined
/// (`railgun_quarantine`). A torn-down queue refuses every submit with
/// `FailureKind::TornDown`; a quarantined device refuses with
/// `FailureKind::DeviceQuarantined`.
///
/// Dropping the queue with a replay in flight cannot free a kernarg buffer
/// under a running dispatch: `lowering` is declared first and the indirect
/// buffer graph is its first field, whose drop inactivates the queue before
/// the kernels and kernarg buffers are released. Like every Redline graph
/// the drop never waits on the completion signal, so an unfinished replay
/// (a persistent kernel) is cancelled, not drained.
pub struct RailgunWindowQueue {
    lowering: OwnedWindowLowering,
    /// Per node: its symbol (self-check messages).
    symbols: Vec<String>,
    /// `(base, bytes)` of every program resource (self-check neighbourhood).
    resources: Vec<(u64, u64)>,
    /// Per program resource: the owner tensor or `Gpu` scratch slot it is
    /// (`""` when unknown); set by the builder under the debug arm.
    resource_names: Vec<String>,
    /// Verify the lowered state against the bound images before every replay.
    self_check: bool,
    /// Per node: the kernarg image last written, `None` while unknown (never
    /// written, or a write failed part-way).
    last: Vec<Option<Vec<u8>>>,
    /// Per node: the grid the indirect buffer currently dispatches, `None`
    /// while unknown (a patch failed). Initially the authored grids.
    grids: Vec<Option<[u32; 3]>>,
    /// Per node: the grid a co-resident group's residency proof admitted
    /// (`None` for a node outside every group). A submit whose image grid
    /// differs is refused: the proof holds only for the grids it counted.
    admitted_grids: Vec<Option<[u32; 3]>>,
    /// The outcome of the last submit when it failed; what `wait` reports.
    failure: Option<QueueFailure>,
    /// A `submit_nowait` replay is outstanding: nothing may be written or
    /// submitted until `wait` observes it.
    in_flight: bool,
    /// Device this queue lowered on (quarantine key).
    device: DeviceKey,
    /// Persistent cancel tore the queue down: every submit is refused.
    torn_down: bool,
    /// What `teardown` reported (returned again on repeat calls).
    teardown_report: Option<(Quiescence, String)>,
    /// Host-mapped poison cell for `raise_poison`.
    poison: Option<HostPoisonCell>,
    /// Where lowering this queue spent its time.
    timing: LowerTiming,
    /// What the lowered program's certificate slot is (`Certified`, or lab
    /// `LabPending`); the harness logs `admission().receipt(witness)` with
    /// every result.
    admission: railgun::admission::Admission,
}

// SAFETY: `RailgunWindowQueue` is only ever driven through `&mut self`, so
// one thread uses it at a time; moving it between threads is the only thing
// `WindowQueue: Send` asks for. What blocks the auto impl is raw handles
// (`NonNull` queue/kernarg pointers in `AqlQueue`/`KernargBuffer`) into HSA
// objects this value exclusively owns. Checked in `redline-rocr` and
// `redline-dispatch::aql` (the types `SingleQueuePm4Ib`, `Kernel` and
// `KernargBuffer` are made of): no `thread_local!`, no `ThreadId`/
// `thread::current`, no `Rc`/`RefCell`/`Cell` (the `Rc` in
// `redline-dispatch::hip` belongs to the HIP plan recorder, not these
// types); shared state is `Arc` over `Send + Sync` data (the symbol table's
// keepalive is `Arc<dyn Send + Sync>`) and the queue-fault word the HSA error
// callback writes is an atomic. The HSA runtime API (queue doorbells,
// signals, memory pools) is callable from any thread, so nothing here is
// thread-affine.
unsafe impl Send for RailgunWindowQueue {}

impl RailgunWindowQueue {
    /// The admission of the lowered program: `Certified`, or (lab builds
    /// only) `LabPending` with the pending certificate reasons. A
    /// `LabPending` queue's results are reportable only with
    /// `railgun::admission::Admission::receipt` and an eager byte-identity
    /// `DifferentialWitness`.
    pub fn admission(&self) -> &railgun::admission::Admission {
        &self.admission
    }

    /// Command dwords of the retained indirect buffer.
    pub fn command_dwords(&self) -> u32 {
        self.lowering.command_dwords()
    }

    /// Lab: the retained IB's gfx11 command dwords with each node's kernarg
    /// address replaced by its owner (`0xca00_0000 | node`, `0xca`): two
    /// lowerings of one program in one process compare by these bytes. On a
    /// gfx12 queue these are the gfx12 command dwords as lowered (not
    /// address-normalized: the parity census reads only the boundary packets
    /// and the dispatch geometry).
    #[cfg(feature = "lab")]
    pub fn normalized_command_dwords(&self) -> &[u32] {
        self.lowering.normalized_dwords()
    }

    /// Where lowering this queue spent its time (code objects loaded vs
    /// kernarg allocation / IB emission / graph creation).
    pub fn lowering_timing(&self) -> LowerTiming {
        self.timing
    }

    /// Name the program's resources (index order) for the self-check report.
    pub fn set_resource_names(&mut self, names: Vec<String>) {
        self.resource_names = names;
    }

    /// Arm the pre-submit self-check (`HIPFIRE_DFLASH_RAILGUN_DEBUG`): before
    /// each replay, read every kernarg buffer and every dispatch packet of the
    /// lowering back and compare it with the bound images and grids; a mismatch
    /// refuses the submit (nothing dispatched) after printing the first one.
    pub fn set_self_check(&mut self, on: bool) {
        self.self_check = on;
    }

    /// Number of lowered nodes; `submit` takes exactly this many images.
    pub fn node_count(&self) -> usize {
        self.last.len()
    }

    fn proven(message: String) -> QueueFailure {
        QueueFailure::new(message, Quiescence::Proven)
    }

    /// Why this queue's device is quarantined, if it is.
    pub fn device_quarantine(&self) -> Option<String> {
        quarantine_reason(&self.device)
    }

    /// Register the host-mapped poison cell `raise_poison` writes.
    pub fn set_poison_cell(&mut self, cell: HostPoisonCell) {
        self.poison = Some(cell);
    }

    /// Write the images and grids that changed; every failure here happens
    /// before any dispatch, so the queue is still quiescent.
    fn prepare(&mut self, nodes: &[NodeImage<'_>]) -> Result<(), QueueFailure> {
        let mut wrote = false;
        for (i, image) in nodes.iter().enumerate() {
            if self.last[i].as_deref() != Some(image.kernarg) {
                // A failed write may have landed part of the image.
                let previous = self.last[i].take();
                self.lowering
                    .write_kernarg(i, image.kernarg)
                    .map_err(Self::proven)?;
                let mut kept = previous.unwrap_or_default();
                kept.clear();
                kept.extend_from_slice(image.kernarg);
                self.last[i] = Some(kept);
                wrote = true;
            }
            if self.grids[i] != Some(image.grid) {
                self.grids[i] = None;
                self.lowering
                    .patch_grid(i, image.grid)
                    .map_err(Self::proven)?;
                self.grids[i] = Some(image.grid);
            }
        }
        if wrote {
            self.lowering.publish_host_writes();
        }
        Ok(())
    }

    /// Everything `submit` and `submit_nowait` do before a replay is
    /// published: refuse while a replay is in flight or the queue is
    /// quarantined, check the typed steps and node count, write what changed
    /// and run the self-check. Every failure here happens before any
    /// dispatch.
    fn begin_submit(
        &mut self,
        nodes: &[NodeImage<'_>],
        steps: &[ResolvedStep],
    ) -> Result<(), QueueFailure> {
        // Refused before anything is written or recorded: a quarantined
        // device, then a queue already torn down by persistent cancel.
        if let Some(failure) = quarantine_refusal(&self.device) {
            return Err(failure);
        }
        if self.torn_down {
            return Err(Self::proven(
                "queue torn down by persistent cancel; lower a new window".into(),
            )
            .with_kind(FailureKind::TornDown));
        }
        if self.in_flight {
            // Refused before any write: `prepare` rewrites kernargs, which
            // is only legal while quiescent. Not recorded in `failure`,
            // which is `wait`'s report of the replay still in flight.
            return Err(Self::proven(
                "submit without completion: the previous submit has not completed (wait first)"
                    .into(),
            ));
        }
        if let Some(failure) = &self.failure {
            if failure.quiescence == Quiescence::Unknown {
                return Err(failure.clone());
            }
        }
        self.failure = None;
        if !steps.is_empty() {
            let failure = Self::proven(format!(
                "{} typed steps submitted: copy and fill are program nodes on the railgun route",
                steps.len()
            ));
            self.failure = Some(failure.clone());
            return Err(failure);
        }
        if nodes.len() != self.last.len() {
            let failure = Self::proven(format!(
                "{} node images for {} lowered nodes",
                nodes.len(),
                self.last.len()
            ));
            self.failure = Some(failure.clone());
            return Err(failure);
        }
        if let Err(message) = check_admitted_grids(&self.admitted_grids, nodes) {
            let failure = Self::proven(message);
            self.failure = Some(failure.clone());
            return Err(failure);
        }
        if let Err(failure) = self.prepare(nodes) {
            self.failure = Some(failure.clone());
            return Err(failure);
        }
        if self.self_check {
            let images: Vec<&[u8]> = nodes.iter().map(|n| n.kernarg).collect();
            let grids: Vec<[u32; 3]> = nodes.iter().map(|n| n.grid).collect();
            if let Err(f) = self.lowering.verify_state(&self.symbols, &images, &grids) {
                eprintln!("[dflash-railgun] {LOWERING_SELF_CHECK} FAILED: {}", f.first);
                for line in mismatch_report(
                    &f,
                    &self.resources,
                    &self.resource_names,
                    &self.lowering.kernarg_ranges(),
                    &images,
                ) {
                    eprintln!("{line}");
                }
                *LAST_SELF_CHECK.lock().unwrap_or_else(|e| e.into_inner()) = Some(
                    f.kernarg
                        .iter()
                        .take(8)
                        .map(|m| (m.node, m.address, m.allocation.max(m.length)))
                        .collect(),
                );
                // Nothing was dispatched: the queue is quiescent. Distrust the
                // cached image/grid state so the next submit rewrites it all.
                self.last.iter_mut().for_each(|l| *l = None);
                self.grids.iter_mut().for_each(|g| *g = None);
                let failure = Self::proven(format!("{LOWERING_SELF_CHECK}: {}", f.first));
                self.failure = Some(failure.clone());
                return Err(failure);
            }
            eprintln!(
                "[dflash-railgun] {LOWERING_SELF_CHECK} ok: {} kernarg buffers and {} dispatches match",
                nodes.len(),
                nodes.len()
            );
        }
        Ok(())
    }

    /// Store a replay failure as what `wait` reports, and return it.
    fn record_failure(&mut self, failure: OwnedReplayFailure) -> QueueFailure {
        let failure = QueueFailure::new(
            failure.error,
            match failure.quiescence {
                ReplayQuiescence::Proven => Quiescence::Proven,
                ReplayQuiescence::Unknown => Quiescence::Unknown,
            },
        );
        self.failure = Some(failure.clone());
        failure
    }
}

impl WindowQueue for RailgunWindowQueue {
    fn submit(
        &mut self,
        nodes: &[NodeImage<'_>],
        steps: &[ResolvedStep],
    ) -> Result<(), QueueFailure> {
        self.begin_submit(nodes, steps)?;
        // SAFETY: every pointer in the kernarg images just written was bound
        // by the window binding key (`WindowBindingKey`), which proves each
        // allocation it names is live and unmoved for this generation; the
        // lowering owns its kernargs, kernels and indirect buffer, and the
        // queue is quiescent (`begin_submit` refused while a replay was in
        // flight; the previous replay waited, or none ran).
        let replayed = unsafe { self.lowering.replay_and_wait() };
        replayed.map_err(|failure| self.record_failure(failure))
    }

    fn submit_nowait(
        &mut self,
        nodes: &[NodeImage<'_>],
        steps: &[ResolvedStep],
    ) -> Result<(), QueueFailure> {
        self.begin_submit(nodes, steps)?;
        // SAFETY: as in `submit`; the replay then stays in flight, and
        // nothing writes a kernarg buffer, a grid or the indirect buffer
        // until `wait` observes it (`begin_submit` refuses every submit while
        // `in_flight`), and a drop inactivates the queue before anything the
        // IB reads is freed.
        let published = unsafe { self.lowering.replay_submit() };
        published.map_err(|failure| self.record_failure(failure))?;
        self.in_flight = true;
        Ok(())
    }

    fn wait(&mut self) -> Result<(), QueueFailure> {
        if self.in_flight {
            let waited = self.lowering.wait_replay();
            // Whatever the outcome the replay is no longer outstanding for
            // this queue: success and a proven teardown leave it quiescent,
            // and an unproven teardown is carried by the stored `Unknown`
            // failure (every later submit is refused; the lowering's drop
            // retries the inactivation).
            self.in_flight = false;
            if let Err(failure) = waited {
                self.record_failure(failure);
            }
        }
        // A blocking `submit` has already proven quiescence, so only the
        // stored outcome is left to report.
        match &self.failure {
            Some(failure) => Err(failure.clone()),
            None => Ok(()),
        }
    }

    fn supports_persistent_cancel(&self) -> bool {
        true
    }

    fn wait_timeout(&mut self, timeout: Duration) -> TimedWait {
        if !self.in_flight {
            return TimedWait::Done(self.wait());
        }
        match self.lowering.wait_replay_bounded(timeout) {
            OwnedBoundedWait::Complete => {
                self.in_flight = false;
                TimedWait::Done(self.wait())
            }
            // Nothing was inactivated or changed: still in flight.
            OwnedBoundedWait::Pending => TimedWait::Pending,
            OwnedBoundedWait::Failed(f) => {
                self.in_flight = false;
                let failure = self.record_failure(f);
                // A fault whose own teardown could not be proven leaves
                // waves possibly resident: the same device consequence as an
                // unproven escalation.
                if failure.quiescence == Quiescence::Unknown {
                    quarantine(
                        &self.device,
                        format!(
                            "persistent window queue fault with unproven teardown: {}",
                            failure.message
                        ),
                    );
                }
                TimedWait::Done(Err(failure))
            }
        }
    }

    fn raise_poison(&mut self, address: u64, value: u32) -> Result<(), QueueFailure> {
        let Some(cell) = &self.poison else {
            return Err(Self::proven(
                "poison cell is not host-mapped: there is no queue-independent write path to it"
                    .into(),
            ));
        };
        if cell.device_address() != address || value == 0 {
            return Err(Self::proven(format!(
                "poison cell is not host-mapped at {address:#x} (the host-mapped cell is at {:#x}) or the value is zero: there is no queue-independent write path to it",
                cell.device_address()
            )));
        }
        // Deliberately not through the lowering or its queue: the queue is
        // the thing that is stuck.
        cell.store(value);
        Ok(())
    }

    fn teardown(&mut self, observe: Duration) -> Teardown {
        if self.torn_down {
            let (quiescence, message) = self
                .teardown_report
                .clone()
                .unwrap_or((Quiescence::Unknown, "queue torn down".into()));
            return Teardown {
                quiescence,
                message,
            };
        }
        self.torn_down = true;
        let cancelled = self.lowering.cancel_replay(observe);
        if cancelled.is_ok() {
            self.in_flight = false;
        }
        let (quiescence, message) = teardown_verdict(&self.device, cancelled);
        self.teardown_report = Some((quiescence.clone(), message.clone()));
        // Outputs of a torn-down window are invalid whatever was proven.
        self.failure = Some(
            QueueFailure::new(
                format!("queue torn down by persistent cancel: {message}"),
                quiescence.clone(),
            )
            .with_kind(FailureKind::TornDown),
        );
        Teardown {
            quiescence,
            message,
        }
    }
}

/// Per node, the grid of the residency proof of the co-resident group it
/// belongs to (`None` outside every group). Every group must carry a proof
/// whose grids are the ones `program` authors, so a proof made for another
/// program cannot gate this lowering.
fn admitted_group_grids(
    program: &KernelProgram,
    plan: &Pm4Plan,
) -> Result<Vec<Option<[u32; 3]>>, String> {
    let mut admitted = vec![None; program.nodes.len()];
    for (g, group) in plan.groups.iter().enumerate() {
        let proof = group.residency.as_ref().ok_or_else(|| {
            format!(
                "co-resident group {g} {:?} has no residency proof",
                group.nodes
            )
        })?;
        if group.nodes.end > program.nodes.len() || proof.grids.len() != group.nodes.len() {
            return Err(format!(
                "co-resident group {g} {:?}: residency proof covers {} members of a {}-node program",
                group.nodes,
                proof.grids.len(),
                program.nodes.len()
            ));
        }
        for (k, i) in group.nodes.clone().enumerate() {
            if proof.grids[k] != program.nodes[i].grid {
                return Err(format!(
                    "co-resident group {g} member {i}: residency proof admitted grid {:?}, the program authors {:?}",
                    proof.grids[k], program.nodes[i].grid
                ));
            }
            admitted[i] = Some(proof.grids[k]);
        }
    }
    Ok(admitted)
}

/// Refuse a submit image whose grid differs from the residency-admitted grid
/// of a co-resident group member (`admitted` per node, see
/// [`admitted_group_grids`]).
fn check_admitted_grids(
    admitted: &[Option<[u32; 3]>],
    nodes: &[NodeImage<'_>],
) -> Result<(), String> {
    for (i, (want, image)) in admitted.iter().zip(nodes).enumerate() {
        if let Some(want) = want {
            if image.grid != *want {
                return Err(format!(
                    "grid {:?} of co-resident member {i} is not the residency-admitted {want:?}",
                    image.grid
                ));
            }
        }
    }
    Ok(())
}

/// The corpus directory paired with the installed pack arch directory
/// `<root>/kernels/compiled/<arch>`: its grandparent's `railgun-corpus`, i.e.
/// `<root>/kernels/railgun-corpus` (a `railgun-jit-corpus` build's
/// `v2/<host key>` directory). `None` for a path without two parents.
pub fn corpus_beside_pack(pack_arch_dir: &Path) -> Option<PathBuf> {
    Some(pack_arch_dir.parent()?.parent()?.join("railgun-corpus"))
}

/// The per-user receipt corpus directory a locally built corpus lives in:
/// `<cache root>/railgun-corpus/<arch>`, a sibling of the arch-keyed hot cache
/// directory `<cache root>/<arch>` (always as writable as the cache itself).
pub fn local_corpus_dir(hot_dir: &Path, arch: &str) -> PathBuf {
    hot_dir
        .parent()
        .unwrap_or(hot_dir)
        .join("railgun-corpus")
        .join(arch)
}

/// The registry entry of every node of a receipt-corpus program on `arch` (in `nodes` order): the
/// [`crate::kernel_registry::corpus_entries`] entry named by the node's module and exporting its symbol,
/// the one `railgun-jit-corpus from-cache` computes the module's hot-cache key from. `Err` names the first
/// node no entry serves.
pub fn corpus_node_entries(
    arch: &str,
    extra_flags: &str,
    nodes: &[(String, String)],
) -> Result<Vec<crate::kernel_registry::KernelEntry>, String> {
    let all = crate::kernel_registry::corpus_entries(arch, extra_flags)
        .map_err(|e| format!("receipt-corpus registry of {arch}: {e:?}"))?;
    nodes
        .iter()
        .map(|(symbol, module)| {
            all.iter()
                .find(|e| e.module == module && e.symbols.contains(&symbol.as_str()))
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "module {module} (node {symbol}) has no {arch} receipt-corpus registry entry exporting it"
                    )
                })
        })
        .collect()
}

/// What an owner needs to build a receipt corpus from the objects this process
/// loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RailgunProvisionContext {
    pub arch: String,
    /// First line of `hipcc --version` (the corpus pin is its SHA-256).
    pub toolchain_id: String,
    /// The arch-keyed hot cache directory.
    pub hot_dir: PathBuf,
    /// The installed kernel pack arch directory, when one exists.
    pub installed_pack_dir: Option<PathBuf>,
    /// [`local_corpus_dir`] of `hot_dir`.
    pub local_corpus_dir: PathBuf,
}

/// Quiescence of a persistent-cancel teardown from the lowering's cancel
/// evidence. Only observed retirement is `Proven`; every other arm
/// quarantines `device`.
fn teardown_verdict(
    device: &DeviceKey,
    cancelled: Result<CancelEvidence, String>,
) -> (Quiescence, String) {
    match cancelled {
        Ok(CancelEvidence::RetirementObserved) => (
            Quiescence::Proven,
            "queue inactivated; the end-of-pipe completion signal reached zero after inactivation (retirement observed)".to_string(),
        ),
        Ok(CancelEvidence::InactivatedOnly) => {
            let message = "queue inactivated but no retirement evidence was observed (redline-rocr runtime.rs:1621-1626 documents only that inactivation aborts pending executions and has no wall-clock bound)".to_string();
            quarantine(device, message.clone());
            (Quiescence::Unknown, message)
        }
        Err(e) => {
            let message = format!("queue inactivation failed: {e}");
            quarantine(device, message.clone());
            (Quiescence::Unknown, message)
        }
    }
}

/// The `DeviceQuarantined` refusal of a submit on `key`, or `None` when the
/// device is not quarantined. Nothing is written or recorded by the caller.
fn quarantine_refusal(key: &DeviceKey) -> Option<QueueFailure> {
    refuse_if_quarantined(key).err().map(|message| {
        QueueFailure::new(message, Quiescence::Proven).with_kind(FailureKind::DeviceQuarantined)
    })
}

/// Host-mapped 32-bit poison cell: the one word a persistent-window cancel
/// writes (`WindowQueue::raise_poison`) without going through the stuck
/// queue.
///
/// # Visibility argument
///
/// The cell lives in signal memory (`hipMallocSignalMemory`, the ROCr
/// fine-grained system pool), which is host-coherent. The host store goes
/// straight to that memory through a plain CPU pointer: it uses no queue,
/// stream or copy engine, so it cannot wait behind the stuck queue. The device
/// workers poll with device-scope acquire loads (peacemaker `event_wait`,
/// `Scope::Dev`, `crates/peacemaker-isa/src/global_sync.rs:242`), which bypass
/// the vector cache. Whether a device-scope load observes a host store to this
/// memory is an on-hardware fact that is NOT proven here: the lab smoke
/// `railgun_persistent_cancel_smoke` is the oracle.
///
/// Rejected alternatives: a HIP memcpy on a side stream (a blit/SDMA copy can
/// queue behind a resident kernel or need CUs the persistent kernel holds) and
/// `hipStreamWriteValue32` (stream-ordered, so not independent of device
/// state).
pub struct HostPoisonCell {
    device_address: u64,
    host: *mut u32,
}

// SAFETY: the cell is a pointer to fine-grained signal memory accessed only
// through volatile loads/stores of a naturally aligned u32; no thread-affine
// state. The creator keeps the allocation alive (`from_signal_memory`).
unsafe impl Send for HostPoisonCell {}

impl HostPoisonCell {
    /// The cell of a `hip_bridge::SignalWord`. Signal memory's host pointer
    /// equals its device pointer (hip-bridge `ffi.rs` `signal_word()`). The
    /// word must outlive every queue holding the cell.
    pub fn from_signal_word(word: &hip_bridge::SignalWord) -> Self {
        let ptr = word.device_buffer().as_ptr();
        Self {
            device_address: ptr as usize as u64,
            host: ptr as *mut u32,
        }
    }

    /// The cell at byte `offset` of `buf`.
    ///
    /// # Safety
    /// `buf` MUST come from `HipRuntime::malloc_signal` (host and device
    /// addressable), and the caller keeps the allocation alive for as long as
    /// any queue holds the cell.
    pub unsafe fn from_signal_memory(
        buf: &hip_bridge::DeviceBuffer,
        offset: u64,
    ) -> Result<Self, String> {
        if offset % 4 != 0 {
            return Err(format!("poison cell offset {offset} is not 4-aligned"));
        }
        let end = offset
            .checked_add(4)
            .ok_or_else(|| "poison cell offset overflows".to_string())?;
        if end > buf.size() as u64 {
            return Err(format!(
                "poison cell at offset {offset} does not fit a {}-byte buffer",
                buf.size()
            ));
        }
        let base = buf.as_ptr() as usize as u64;
        Ok(Self {
            device_address: base + offset,
            host: (base + offset) as usize as *mut u32,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_host_pointer(device_address: u64, host: *mut u32) -> Self {
        Self {
            device_address,
            host,
        }
    }

    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    /// Release fence, then a volatile store (mirrors
    /// `hip_bridge::SignalWord::store_release`): host-side order only; device
    /// visibility is the lab smoke's question.
    pub fn store(&self, value: u32) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        // SAFETY: `host` is a live, aligned u32 (constructor contract).
        unsafe { self.host.write_volatile(value) };
    }

    /// Volatile load, then an acquire fence.
    pub fn load(&self) -> u32 {
        // SAFETY: as in `store`.
        let v = unsafe { self.host.read_volatile() };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        v
    }
}

#[cfg(feature = "lab")]
pub use crate::replay::railgun_lower::HaloVariant;
#[cfg(feature = "lab")]
pub use halo_pm_window::{
    HaloPmConsumerError, HaloPmLease, HaloPmOutcome, HaloPmPhase, HaloPmPrepareReceipt,
    HaloPmProducers, HaloPmReceipt, HaloPmRecipe, HaloPmTiming, HaloQuarantineRecord,
    PreparedHaloPmWindow, HALO_PM_QUARANTINE_EXIT,
};

/// Lab-only transaction owner of the exact-gfx1151 PM-twin transport (I2
/// ticket C). Nothing in this module exists without `feature = "lab"`.
///
/// The state machine ([`HaloCore`]) runs behind the private [`HaloIo`] trait
/// (join HIP; publish + checked wait; consumer; quarantine marking); only
/// `#[cfg(test)]` doubles implement it besides the real device implementation,
/// and no runtime fault toggle exists.
///
/// Closed outcome table (I2 verdict 2):
/// * `DeclinedUntouched`: only before arming (nothing joined, published or
///   rung).
/// * `Quarantined`: any HIP sync/event error at handoff or in a consumer, and
///   any error the transport returns once publish was entered, whatever
///   quiescence label it carries. No `wait_replay`/`quiesce`/`cancel_replay`/
///   `replay_complete` is ever called to upgrade a failure.
/// * `FailedRetired`: only a failure after the checked wait returned `Ok` and
///   every HIP consumer sync succeeded.
#[cfg(feature = "lab")]
mod halo_pm_window {
    use super::*;
    use std::mem::ManuallyDrop;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::time::Instant;

    use redline_dispatch::aql::PciBusId;

    /// Process exit code of a quarantined lab run (distinct from any ordinary
    /// failure code).
    pub const HALO_PM_QUARANTINE_EXIT: i32 = 86;
    /// Exit code when the quarantine record itself could not be persisted.
    const HALO_PM_QUARANTINE_EXIT_UNRECORDED: i32 = 87;

    /// Where in one invocation an outcome arose.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum HaloPmPhase {
        /// Owner/device/lease/stream admission before the HIP handoff.
        Admission,
        /// The HIP producer join (declared stream + device synchronize).
        Handoff,
        /// The transport publish call and its checked completion wait.
        Publish,
        /// The HIP consumers after a successful checked wait.
        Consumer,
    }

    /// How the caller's HIP producers reach the current stream.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum HaloPmProducers {
        /// No join evidence: refused before arming.
        Undeclared,
        /// Every producer (fills, H2D staging, previous consumers of reused
        /// storage) is queued on the current (or default) stream.
        OnCurrentStream,
        /// Producers on other streams were `event_record`ed and the current
        /// stream waited on those events before this call.
        EventJoinedToCurrent,
    }

    /// A HIP consumer's failure after the checked wait returned `Ok`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum HaloPmConsumerError {
        /// The consumer refused or the oracle mismatched; every consumer sync
        /// it issued had succeeded. Disposition `FailedRetired`.
        Refused(String),
        /// A HIP sync/event/copy error: consumer quiescence unknown.
        /// Disposition `Quarantined`.
        HipSync(String),
    }

    /// Durable record of the first quarantine reason.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct HaloQuarantineRecord {
        pub device_key: String,
        pub phase: HaloPmPhase,
        pub reason: String,
        /// Completed invocations of this owner before the failing one.
        pub completed_replays: u64,
        pub ib_sha256: String,
    }

    impl HaloQuarantineRecord {
        fn json(&self) -> serde_json::Value {
            serde_json::json!({
                "device_key": self.device_key,
                "phase": format!("{:?}", self.phase),
                "reason": self.reason,
                "completed_replays": self.completed_replays,
                "ib_sha256": self.ib_sha256,
            })
        }

        /// Write the record and fsync both the file and its directory.
        fn persist(&self, path: &Path) -> std::io::Result<()> {
            use std::io::Write;
            let mut file = std::fs::File::create(path)?;
            file.write_all(self.json().to_string().as_bytes())?;
            file.sync_all()?;
            if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::File::open(dir)?.sync_all()?;
            }
            Ok(())
        }
    }

    /// Separately measured wall costs of one completed invocation.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct HaloPmTiming {
        /// The declared-stream join.
        pub stream_join: Duration,
        /// `hipDeviceSynchronize` right before arming (verdict change 1).
        pub device_sync: Duration,
        /// Publish + checked wait.
        pub publish_wait: Duration,
        pub consumer: Duration,
    }

    /// One successful invocation.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct HaloPmReceipt {
        /// 1-based count of completed invocations of this owner.
        pub replay: u64,
        pub timing: HaloPmTiming,
    }

    /// Disposition of one `replay_joined` (closed table above).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum HaloPmOutcome {
        DeclinedUntouched { phase: HaloPmPhase, reason: String },
        Completed(HaloPmReceipt),
        FailedRetired { phase: HaloPmPhase, reason: String },
        Quarantined(HaloQuarantineRecord),
    }

    /// One original-owner lease: the allocation a program resource was
    /// authored against and the caller's owner generation for it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct HaloPmLease {
        pub allocation: Binding,
        pub generation: u64,
    }

    /// The frozen PM-native bound recipe: the authored program (resources are
    /// bound allocations; every node a certified PM4 `kref` node) and one
    /// lease per program resource, in resource order. The witness is rebuilt
    /// from the live allocation ranges and the loaded owners' receipt
    /// digests at prepare; no boolean or effects list is trusted.
    pub struct HaloPmRecipe {
        pub program: KernelProgram,
        pub leases: Vec<HaloPmLease>,
    }

    /// Cold one-time evidence of a prepare.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct HaloPmPrepareReceipt {
        pub device_key: String,
        pub pci: String,
        pub ib_sha256: String,
        pub ib_bytes: usize,
        pub dispatches: usize,
        pub partial_flushes: usize,
        pub system_acquires: usize,
        pub inter_node_acquires: usize,
        pub variant: HaloVariant,
        pub ib_dwords: usize,
        pub normalized_ib_sha256: String,
        /// The full lab-normalized IB dwords (position-by-position diffs).
        pub normalized_ib: Vec<u32>,
        /// Per boundary class: rung name, exact packet dwords, count.
        pub rung_dwords: Vec<(String, Vec<u32>, usize)>,
        pub register_runs: usize,
        /// Independently computed boundary-before-node schedule.
        pub boundaries: Vec<bool>,
        pub symbols: Vec<String>,
        pub artifact_sha256: Vec<String>,
        pub kernarg_device_local: Vec<bool>,
        pub lower_timing: LowerTiming,
    }

    /// Dynamic device facts the pre-arm admission needs, gathered by the real
    /// device implementation and fabricated by the test doubles.
    #[derive(Clone, Debug)]
    pub(super) struct HaloGpuState {
        pub device_id: i32,
        pub key: DeviceKey,
        pub exact_gfx1151: bool,
        pub recording: bool,
        pub capturing: bool,
        pub plan_mode: bool,
        pub bind: Result<(), String>,
        /// Every lease's allocation is still exactly the live HIP allocation.
        pub leases_live: Result<(), String>,
    }

    /// The HIP join's measured costs.
    #[derive(Clone, Copy, Debug, Default)]
    pub(super) struct HaloJoinTiming {
        pub stream_join: Duration,
        pub device_sync: Duration,
    }

    /// The transport seam. Real: HIP + the owned lowering. Tests: doubles.
    pub(super) trait HaloIo<T> {
        /// Declared-stream join then `device_synchronize` on the bound device.
        fn join_hip(&mut self) -> Result<HaloJoinTiming, String>;

        /// Publish the fixed images and wait for the checked completion.
        ///
        /// # Safety
        /// As `OwnedWindowLowering::halo_submit_and_wait`.
        unsafe fn publish_wait(&mut self, owner: &mut T) -> Result<(), String>;

        /// The caller's HIP consumers (each synced by the consumer itself).
        fn consume(&mut self) -> Result<(), HaloPmConsumerError>;

        /// Sticky marking: PCI-keyed quarantine and the `Gpu`'s retained
        /// replay owners. Called exactly once per owner, on its first
        /// quarantine.
        fn mark_quarantine(&mut self, key: &DeviceKey, reason: &str);
    }

    /// An owner that is leaked, never dropped, once its state is unknown.
    struct Retained<T> {
        inner: ManuallyDrop<T>,
        retain: bool,
    }

    impl<T> Drop for Retained<T> {
        fn drop(&mut self) {
            if !self.retain {
                // SAFETY: dropped exactly once, here, and only when no
                // submission can still be using it.
                unsafe { ManuallyDrop::drop(&mut self.inner) };
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum State {
        /// Prepared, nothing in flight; replayable.
        Ready,
        /// Publish was entered and no retirement evidence has returned yet.
        /// A panic through publish leaves exactly this state, so the owner
        /// is retained on drop (the pre-arm guard).
        PossiblySubmitted,
        /// A failure after the checked wait; the owner is retired and
        /// invalidated (never replayable again, safe to release).
        Invalidated,
        Quarantined,
    }

    pub(super) struct HaloCore<T> {
        key: DeviceKey,
        device_id: i32,
        leases: Vec<HaloPmLease>,
        ib_sha256: String,
        state: State,
        owner: Retained<T>,
        replays: u64,
        record: Option<HaloQuarantineRecord>,
    }

    impl<T> HaloCore<T> {
        pub(super) fn new(
            key: DeviceKey,
            device_id: i32,
            leases: Vec<HaloPmLease>,
            ib_sha256: String,
            owner: T,
        ) -> Self {
            Self {
                key,
                device_id,
                leases,
                ib_sha256,
                state: State::Ready,
                owner: Retained {
                    inner: ManuallyDrop::new(owner),
                    retain: false,
                },
                replays: 0,
                record: None,
            }
        }

        fn enter(&mut self, state: State) {
            self.state = state;
            self.owner.retain = matches!(state, State::PossiblySubmitted | State::Quarantined);
        }

        fn declined(phase: HaloPmPhase, reason: impl Into<String>) -> HaloPmOutcome {
            HaloPmOutcome::DeclinedUntouched {
                phase,
                reason: reason.into(),
            }
        }

        fn quarantine<I: HaloIo<T>>(
            &mut self,
            io: &mut I,
            phase: HaloPmPhase,
            reason: String,
        ) -> HaloPmOutcome {
            if self.record.is_none() {
                io.mark_quarantine(&self.key, &reason);
                self.record = Some(HaloQuarantineRecord {
                    device_key: self.key.to_string(),
                    phase,
                    reason,
                    completed_replays: self.replays,
                    ib_sha256: self.ib_sha256.clone(),
                });
            }
            self.enter(State::Quarantined);
            HaloPmOutcome::Quarantined(self.record.clone().expect("record set above"))
        }

        /// Pre-arm admission: nothing here touches the device queue.
        fn admit(
            &self,
            gs: &HaloGpuState,
            generations: &[u64],
            producers: HaloPmProducers,
        ) -> Result<(), String> {
            if gs.bind.is_err() || !gs.exact_gfx1151 {
                return Err(format!(
                    "not the bound exact gfx1151 device: {:?}",
                    gs.bind.as_ref().err()
                ));
            }
            if gs.device_id != self.device_id || gs.key != self.key {
                return Err(format!(
                    "prepared for device {} ({}), called with device {} ({})",
                    self.device_id, self.key, gs.device_id, gs.key
                ));
            }
            if let Some(reason) = quarantine_reason(&gs.key) {
                return Err(format!("device {} is quarantined: {reason}", gs.key));
            }
            if gs.recording || gs.capturing || gs.plan_mode {
                return Err(format!(
                    "foreign execution owner (recording {}, capture {}, plan mode {})",
                    gs.recording, gs.capturing, gs.plan_mode
                ));
            }
            if generations.len() != self.leases.len() {
                return Err(format!(
                    "{} owner generations for {} leases",
                    generations.len(),
                    self.leases.len()
                ));
            }
            if let Some(i) = generations
                .iter()
                .zip(&self.leases)
                .position(|(now, lease)| *now != lease.generation)
            {
                return Err(format!(
                    "owner generation of resource {i} is {}, leased {}",
                    generations[i], self.leases[i].generation
                ));
            }
            gs.leases_live.clone()?;
            if producers == HaloPmProducers::Undeclared {
                return Err("no declared HIP producer join".to_owned());
            }
            Ok(())
        }

        /// One blocking invocation.
        ///
        /// # Safety
        /// As [`PreparedHaloPmWindow::replay_joined`].
        pub(super) unsafe fn replay<I: HaloIo<T>>(
            &mut self,
            io: &mut I,
            gs: &HaloGpuState,
            generations: &[u64],
            producers: HaloPmProducers,
        ) -> HaloPmOutcome {
            match self.state {
                State::Quarantined => {
                    return HaloPmOutcome::Quarantined(
                        self.record.clone().expect("quarantined without a record"),
                    )
                }
                State::PossiblySubmitted => {
                    // A previous call never returned (unwound through publish).
                    return self.quarantine(
                        io,
                        HaloPmPhase::Admission,
                        "a previous invocation is possibly in flight".to_owned(),
                    );
                }
                State::Invalidated => {
                    return Self::declined(
                        HaloPmPhase::Admission,
                        "the prepared owner was invalidated by a retired failure; prepare anew",
                    )
                }
                State::Ready => {}
            }
            if let Err(reason) = self.admit(gs, generations, producers) {
                return Self::declined(HaloPmPhase::Admission, reason);
            }

            // Ready -> Joined: declared stream, then the whole device.
            let joined = match io.join_hip() {
                Ok(timing) => timing,
                Err(error) => {
                    return self.quarantine(
                        io,
                        HaloPmPhase::Handoff,
                        format!("HIP producer handoff failed; no submission: {error}"),
                    )
                }
            };

            // Arm: the owner is retained BEFORE publish is entered, so an
            // unwind through publish leaves it retained (see `State`).
            self.enter(State::PossiblySubmitted);
            let started = Instant::now();
            // SAFETY: forwarded from this method's caller.
            let published = catch_unwind(AssertUnwindSafe(|| unsafe {
                io.publish_wait(&mut self.owner.inner)
            }));
            let publish_wait = started.elapsed();
            match published {
                Ok(Ok(())) => self.enter(State::Ready),
                Ok(Err(error)) => {
                    return self.quarantine(
                        io,
                        HaloPmPhase::Publish,
                        format!("transport error after publish was entered: {error}"),
                    )
                }
                Err(_) => {
                    return self.quarantine(
                        io,
                        HaloPmPhase::Publish,
                        "panic inside publish".to_owned(),
                    )
                }
            }

            let started = Instant::now();
            let consumed = io.consume();
            let consumer = started.elapsed();
            match consumed {
                Ok(()) => {
                    self.replays += 1;
                    HaloPmOutcome::Completed(HaloPmReceipt {
                        replay: self.replays,
                        timing: HaloPmTiming {
                            stream_join: joined.stream_join,
                            device_sync: joined.device_sync,
                            publish_wait,
                            consumer,
                        },
                    })
                }
                Err(HaloPmConsumerError::Refused(reason)) => {
                    self.enter(State::Invalidated);
                    HaloPmOutcome::FailedRetired {
                        phase: HaloPmPhase::Consumer,
                        reason,
                    }
                }
                Err(HaloPmConsumerError::HipSync(reason)) => self.quarantine(
                    io,
                    HaloPmPhase::Consumer,
                    format!("HIP consumer error: {reason}"),
                ),
            }
        }

        /// The pre-arm admission of [`Self::replay`] as a pure check: `Ok` iff a `replay` called now with the
        /// same arguments would pass its own admission. Nothing is joined, published or rung and no state
        /// changes, so a host that stages inputs before the replay can refuse BEFORE staging (the clean
        /// refusal) instead of after it.
        pub(super) fn preflight(
            &self,
            gs: &HaloGpuState,
            generations: &[u64],
            producers: HaloPmProducers,
        ) -> Result<(), String> {
            match self.state {
                State::Ready => self.admit(gs, generations, producers),
                State::Quarantined => Err("the prepared owner is quarantined".to_owned()),
                State::PossiblySubmitted => {
                    Err("a previous invocation is possibly in flight".to_owned())
                }
                State::Invalidated => Err(
                    "the prepared owner was invalidated by a retired failure; prepare anew"
                        .to_owned(),
                ),
            }
        }
    }

    /// The prepared exact-gfx1151 PM-twin window: owns the queue, retained IB,
    /// executables, kernarg pools and immutable images, and leases of every
    /// original allocation the program names.
    ///
    /// Never dropped through unknown state: on `Quarantined` (or an unwound
    /// publish) `Drop` leaks the lowering instead of freeing anything.
    pub struct PreparedHaloPmWindow {
        core: HaloCore<OwnedWindowLowering>,
        receipt: HaloPmPrepareReceipt,
    }

    // SAFETY: as `RailgunWindowQueue`: the window wraps the same `OwnedWindowLowering` (HSA queue and kernarg
    // handles this value exclusively owns, no thread-affine state) and is only ever driven through `&mut self`
    // (`replay_joined`), one thread at a time; the per-device thread binding lives on the `Gpu` argument, not
    // in the window. Moving it between threads is all `Send` asks, which a load holding a prepared window in
    // its serving state needs (`ArchModel: Send`).
    unsafe impl Send for PreparedHaloPmWindow {}

    impl PreparedHaloPmWindow {
        /// One-time evidence recorded at prepare.
        pub fn receipt(&self) -> &HaloPmPrepareReceipt {
            &self.receipt
        }

        /// Completed invocations so far.
        pub fn replays(&self) -> u64 {
            self.core.replays
        }

        /// Pre-stage admission: whether [`Self::replay_joined`] called now with these `generations` and
        /// `producers` would pass its own pre-arm admission (owner state, exact bound gfx1151 device, device
        /// quarantine, no foreign recorder / capture / plan mode, leased generations, a declared producer
        /// join). Pure: nothing is joined, published or rung. The per-lease liveness probe is not repeated
        /// here (the replay's own admission still runs it): a host holds a grant over the same allocations.
        pub fn preflight(
            &self,
            gpu: &Gpu,
            generations: &[u64],
            producers: HaloPmProducers,
        ) -> Result<(), String> {
            let state = gpu.halo_gpu_state(&[]);
            self.core.preflight(&state, generations, producers)
        }

        /// Join HIP, submit the retained IB once, wait for the checked
        /// completion, then run `consumer` (every HIP consumer sync it
        /// issues must succeed for `Ok`). Blocking. `generations[i]` is the
        /// live owner generation of program resource `i`.
        ///
        /// `Ready -> Joined` synchronizes the declared stream and then the
        /// whole bound device, since producer provenance is caller-attested.
        ///
        /// # Safety
        /// The prepare contract still holds: every original allocation the
        /// program names stays live and unmoved, with no incompatible
        /// concurrent host/GPU access, through this object's destruction;
        /// after `Quarantined` it stays retained until process exit.
        pub unsafe fn replay_joined(
            &mut self,
            gpu: &mut Gpu,
            generations: &[u64],
            producers: HaloPmProducers,
            consumer: &mut dyn FnMut(&mut Gpu) -> Result<(), HaloPmConsumerError>,
        ) -> HaloPmOutcome {
            let state = gpu.halo_gpu_state(&self.core.leases);
            let mut io = RealIo { gpu, consumer };
            // SAFETY: forwarded from this method's caller.
            unsafe { self.core.replay(&mut io, &state, generations, producers) }
        }

        /// The quarantined exit: persist and fsync the record, leak this
        /// owner and the caller's whole allocation `bag` (no destructor runs,
        /// no unwinding through owners) and exit the process with
        /// [`HALO_PM_QUARANTINE_EXIT`]. Call it on a `Quarantined` outcome.
        pub fn exit_quarantined(mut self, record_path: &Path, bag: Box<dyn std::any::Any>) -> ! {
            self.core.enter(State::Quarantined);
            let record = self.core.record.clone().unwrap_or(HaloQuarantineRecord {
                device_key: self.core.key.to_string(),
                phase: HaloPmPhase::Admission,
                reason: "exit_quarantined without a recorded outcome".to_owned(),
                completed_replays: self.core.replays,
                ib_sha256: self.core.ib_sha256.clone(),
            });
            let code = match record.persist(record_path) {
                Ok(()) => HALO_PM_QUARANTINE_EXIT,
                Err(error) => {
                    eprintln!("[halo-pm] quarantine record not persisted: {error}");
                    HALO_PM_QUARANTINE_EXIT_UNRECORDED
                }
            };
            std::mem::forget(self);
            std::mem::forget(bag);
            std::process::exit(code)
        }
    }

    struct RealIo<'a, 'c> {
        gpu: &'a mut Gpu,
        consumer: &'c mut dyn FnMut(&mut Gpu) -> Result<(), HaloPmConsumerError>,
    }

    impl HaloIo<OwnedWindowLowering> for RealIo<'_, '_> {
        fn join_hip(&mut self) -> Result<HaloJoinTiming, String> {
            let started = Instant::now();
            match self.gpu.stream_ref() {
                Some(stream) => self.gpu.hip.stream_synchronize(stream),
                None => self.gpu.hip.stream_synchronize_default(),
            }
            .map_err(|e| format!("stream join: {e}"))?;
            let stream_join = started.elapsed();
            let started = Instant::now();
            self.gpu
                .hip
                .device_synchronize()
                .map_err(|e| format!("device synchronize: {e}"))?;
            Ok(HaloJoinTiming {
                stream_join,
                device_sync: started.elapsed(),
            })
        }

        unsafe fn publish_wait(&mut self, owner: &mut OwnedWindowLowering) -> Result<(), String> {
            // SAFETY: forwarded from `replay_joined`'s contract.
            unsafe { owner.halo_submit_and_wait() }
                // The quiescence label is deliberately not consulted.
                .map_err(|failure| format!("{} ({:?})", failure.error, failure.quiescence))
        }

        fn consume(&mut self) -> Result<(), HaloPmConsumerError> {
            (self.consumer)(self.gpu)
        }

        fn mark_quarantine(&mut self, key: &DeviceKey, reason: &str) {
            quarantine(key, reason);
            self.gpu.quarantine_retained_replay_owners(reason);
        }
    }

    impl Gpu {
        fn halo_gpu_state(&self, leases: &[HaloPmLease]) -> HaloGpuState {
            let capturing = self.graphs.capture_mode
                || match self.stream_ref() {
                    // Fail closed on a query error.
                    Some(stream) => self.hip.stream_is_capturing(stream).unwrap_or(true),
                    None => false,
                };
            let leases_live = leases.iter().enumerate().try_for_each(|(i, lease)| {
                match probe(&self.hip, lease.allocation.base) {
                    Ok(live) if live == lease.allocation => Ok(()),
                    Ok(live) => Err(format!(
                        "resource {i}: {:#x}+{} is no longer the live allocation {:#x}+{}",
                        lease.allocation.base, lease.allocation.bytes, live.base, live.bytes
                    )),
                    Err(e) => Err(format!("resource {i}: {e}")),
                }
            });
            HaloGpuState {
                device_id: self.device_id,
                key: self.railgun_device_key(),
                exact_gfx1151: self.arch_caps.is_gfx1151(),
                recording: self.replay.is_recording() || self.replay.is_g0_observing(),
                capturing,
                plan_mode: self.plan_mode_active(),
                bind: self.bind_thread().map_err(|e| e.to_string()),
                leases_live,
            }
        }

        /// Lab only: prove and lower a frozen PM-twin recipe on this exact
        /// gfx1151 device, retaining everything for blocking replays. The
        /// HIP device's full BDF is the only selector (never an ordinal);
        /// the plan, the independent stream check and the unmodified IB are
        /// `lower_halo_pm`'s. No doorbell is rung and no model state changes.
        ///
        /// # Safety
        /// Every allocation named by `recipe.leases` must be an ordinary
        /// same-device HIP device allocation that stays live and unmoved,
        /// with no incompatible concurrent access, until the returned owner
        /// is destroyed; after a `Quarantined` outcome the caller retains
        /// the whole load bag (weights, streams, staging, destinations)
        /// until process exit. Tensor views are not owners.
        pub unsafe fn prepare_halo_pm_window(
            &mut self,
            recipe: HaloPmRecipe,
        ) -> Result<PreparedHaloPmWindow, String> {
            self.prepare_halo_pm_window_variant(recipe, HaloVariant::Strict)
        }

        /// Lab only: [`Self::prepare_halo_pm_window`] with an explicit
        /// [`HaloVariant`]. `InterNodeKill` is the kill-sizing constructor:
        /// never admitted, never reported as a result, kill-sizing only. The
        /// owner is otherwise the same `PreparedHaloPmWindow` (same closed
        /// outcome table, same device-wide HIP join).
        ///
        /// # Safety
        ///
        /// As [`Self::prepare_halo_pm_window`].
        pub unsafe fn prepare_halo_pm_window_variant(
            &mut self,
            recipe: HaloPmRecipe,
            variant: HaloVariant,
        ) -> Result<PreparedHaloPmWindow, String> {
            let state = self.halo_gpu_state(&recipe.leases);
            state.bind.clone()?;
            if !state.exact_gfx1151 {
                return Err(format!("device arch {} is not exact gfx1151", self.arch));
            }
            refuse_if_quarantined(&state.key)?;
            if state.recording || state.capturing || state.plan_mode {
                return Err("foreign recorder/capture/plan mode active".to_owned());
            }
            let program = &recipe.program;
            if recipe.leases.len() != program.resources.len() {
                return Err(format!(
                    "{} leases for {} program resources",
                    recipe.leases.len(),
                    program.resources.len()
                ));
            }
            if let Some(i) = recipe
                .leases
                .iter()
                .zip(&program.resources)
                .position(|(lease, bound)| lease.allocation != *bound)
            {
                return Err(format!(
                    "lease {i} is not the allocation resource {i} binds"
                ));
            }
            state.leases_live.clone()?;
            let pci: PciBusId = self.railgun_device_pci()?;
            let artifacts = self.railgun_resolve_artifacts(program)?;
            let mut ctx = LoweringContext::new_halo_pm(pci)?;
            let (lowering, lower_timing, evidence) =
                ctx.lower_halo_pm(program, &artifacts.artifacts, variant)?;
            let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            let ib_sha256 = hex(&evidence.ib_sha256);
            let receipt = HaloPmPrepareReceipt {
                device_key: state.key.to_string(),
                pci: pci.to_string(),
                ib_sha256: ib_sha256.clone(),
                ib_bytes: evidence.ib_bytes,
                dispatches: evidence.census.dispatches,
                partial_flushes: evidence.census.partial_flushes,
                system_acquires: evidence.census.system_acquires,
                inter_node_acquires: evidence.census.inter_node_acquires,
                variant,
                ib_dwords: evidence.ib_bytes / 4,
                normalized_ib_sha256: hex(&evidence.normalized_ib_sha256),
                normalized_ib: evidence.normalized_ib.clone(),
                rung_dwords: evidence.rung_dwords.clone(),
                register_runs: evidence.census.register_runs,
                boundaries: evidence.boundaries.clone(),
                symbols: program.nodes.iter().map(|n| n.symbol.clone()).collect(),
                artifact_sha256: program
                    .nodes
                    .iter()
                    .map(|n| {
                        n.kref
                            .as_ref()
                            .map(|k| k.artifact_sha256.clone())
                            .unwrap_or_default()
                    })
                    .collect(),
                kernarg_device_local: evidence
                    .dispatches
                    .iter()
                    .map(|d| d.kernarg_device_local)
                    .collect(),
                lower_timing,
            };
            Ok(PreparedHaloPmWindow {
                core: HaloCore::new(
                    state.key,
                    self.device_id,
                    recipe.leases,
                    ib_sha256,
                    lowering,
                ),
                receipt,
            })
        }
    }

    #[cfg(test)]
    pub(super) mod halo_pm_tests {
        use super::*;
        use std::cell::Cell;
        use std::rc::Rc;

        #[derive(Default)]
        struct Counts {
            joins: Cell<u32>,
            submits: Cell<u32>,
            commits: Cell<u32>,
            marks: Cell<u32>,
            drops: Cell<u32>,
        }

        struct Owner(Rc<Counts>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.drops.set(self.0.drops.get() + 1);
            }
        }

        enum Publish {
            Ok,
            Err(&'static str),
            Panic,
        }

        struct Double {
            counts: Rc<Counts>,
            join: Result<(), &'static str>,
            publish: Publish,
            consume: Result<(), HaloPmConsumerError>,
        }

        impl HaloIo<Owner> for Double {
            fn join_hip(&mut self) -> Result<HaloJoinTiming, String> {
                self.counts.joins.set(self.counts.joins.get() + 1);
                self.join
                    .map(|()| HaloJoinTiming::default())
                    .map_err(str::to_owned)
            }
            unsafe fn publish_wait(&mut self, _owner: &mut Owner) -> Result<(), String> {
                self.counts.submits.set(self.counts.submits.get() + 1);
                match self.publish {
                    Publish::Ok => Ok(()),
                    Publish::Err(e) => Err(e.to_owned()),
                    Publish::Panic => panic!("injected publish panic"),
                }
            }
            fn consume(&mut self) -> Result<(), HaloPmConsumerError> {
                if self.consume.is_ok() {
                    self.counts.commits.set(self.counts.commits.get() + 1);
                }
                self.consume.clone()
            }
            fn mark_quarantine(&mut self, key: &DeviceKey, reason: &str) {
                self.counts.marks.set(self.counts.marks.get() + 1);
                quarantine(key, reason);
            }
        }

        fn gs(key: &DeviceKey) -> HaloGpuState {
            HaloGpuState {
                device_id: 0,
                key: key.clone(),
                exact_gfx1151: true,
                recording: false,
                capturing: false,
                plan_mode: false,
                bind: Ok(()),
                leases_live: Ok(()),
            }
        }

        fn lease(generation: u64) -> HaloPmLease {
            HaloPmLease {
                allocation: Binding {
                    base: 0x1000,
                    bytes: 256,
                },
                generation,
            }
        }

        fn core(name: &str, counts: &Rc<Counts>) -> (HaloCore<Owner>, DeviceKey) {
            let key = DeviceKey::from_pci(&format!("test:halo-pm-{name}"));
            crate::railgun_quarantine::clear_for_test(&key);
            (
                HaloCore::new(
                    key.clone(),
                    0,
                    vec![lease(7)],
                    "ib".to_owned(),
                    Owner(Rc::clone(counts)),
                ),
                key,
            )
        }

        fn double(counts: &Rc<Counts>) -> Double {
            Double {
                counts: Rc::clone(counts),
                join: Ok(()),
                publish: Publish::Ok,
                consume: Ok(()),
            }
        }

        fn run(
            core: &mut HaloCore<Owner>,
            io: &mut Double,
            state: &HaloGpuState,
            generations: &[u64],
            producers: HaloPmProducers,
        ) -> HaloPmOutcome {
            // SAFETY: the double touches no device.
            unsafe { core.replay(io, state, generations, producers) }
        }

        const OK: HaloPmProducers = HaloPmProducers::OnCurrentStream;

        fn assert_untouched(c: &Counts) {
            assert_eq!((c.joins.get(), c.submits.get(), c.commits.get()), (0, 0, 0));
        }

        #[test]
        fn halo_pm_completed_repeats_without_release() {
            let c = Rc::new(Counts::default());
            let (mut core, key) = core("ok", &c);
            let mut io = double(&c);
            for n in 1..=3u64 {
                match run(&mut core, &mut io, &gs(&key), &[7], OK) {
                    HaloPmOutcome::Completed(r) => assert_eq!(r.replay, n),
                    other => panic!("{other:?}"),
                }
            }
            assert_eq!((c.joins.get(), c.submits.get(), c.commits.get()), (3, 3, 3));
            assert_eq!(c.drops.get(), 0);
            drop(core);
            assert_eq!(c.drops.get(), 1);
        }

        #[test]
        fn halo_pm_preflight_is_the_replays_admission_without_arming() {
            let c = Rc::new(Counts::default());
            let (mut owner, key) = core("preflight", &c);
            // Ready and admissible: Ok, and nothing was joined, published or committed.
            assert_eq!(owner.preflight(&gs(&key), &[7], OK), Ok(()));
            // The same refusals the replay's own admission takes, as strings, without touching the owner.
            assert!(owner.preflight(&gs(&key), &[8], OK).is_err());
            assert!(owner.preflight(&gs(&key), &[], OK).is_err());
            assert!(owner
                .preflight(&gs(&key), &[7], HaloPmProducers::Undeclared)
                .is_err());
            assert!(owner
                .preflight(
                    &HaloGpuState {
                        plan_mode: true,
                        ..gs(&key)
                    },
                    &[7],
                    OK
                )
                .is_err());
            assert_untouched(&c);
            assert_eq!(c.marks.get(), 0);
            // A quarantined owner never passes it again.
            let mut io = double(&c);
            io.publish = Publish::Err("queue fault (Unknown)");
            quarantined(
                &run(&mut owner, &mut io, &gs(&key), &[7], OK),
                HaloPmPhase::Publish,
            );
            assert!(owner.preflight(&gs(&key), &[7], OK).is_err());
            // An owner invalidated by a retired failure does not pass it either.
            let c2 = Rc::new(Counts::default());
            let (mut core2, key2) = core("preflight-retired", &c2);
            let mut io2 = double(&c2);
            io2.consume = Err(HaloPmConsumerError::Refused("oracle mismatch".to_owned()));
            assert!(matches!(
                run(&mut core2, &mut io2, &gs(&key2), &[7], OK),
                HaloPmOutcome::FailedRetired { .. }
            ));
            assert!(core2.preflight(&gs(&key2), &[7], OK).is_err());
        }

        #[test]
        fn halo_pm_declines_before_arming_leave_nothing_touched() {
            let c = Rc::new(Counts::default());
            let (mut core, key) = core("decline", &c);
            let mut io = double(&c);
            let cases: Vec<(HaloGpuState, Vec<u64>, HaloPmProducers)> = vec![
                (
                    HaloGpuState {
                        device_id: 1,
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (
                    HaloGpuState {
                        key: DeviceKey::from_pci("test:halo-pm-other"),
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (gs(&key), vec![8], OK),
                (gs(&key), vec![], OK),
                (
                    HaloGpuState {
                        recording: true,
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (
                    HaloGpuState {
                        capturing: true,
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (
                    HaloGpuState {
                        plan_mode: true,
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (
                    HaloGpuState {
                        exact_gfx1151: false,
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (
                    HaloGpuState {
                        leases_live: Err("moved".into()),
                        ..gs(&key)
                    },
                    vec![7],
                    OK,
                ),
                (gs(&key), vec![7], HaloPmProducers::Undeclared),
            ];
            for (state, generations, producers) in cases {
                let out = run(&mut core, &mut io, &state, &generations, producers);
                assert!(
                    matches!(
                        out,
                        HaloPmOutcome::DeclinedUntouched {
                            phase: HaloPmPhase::Admission,
                            ..
                        }
                    ),
                    "{out:?}"
                );
            }
            assert_untouched(&c);
            assert_eq!(c.marks.get(), 0);
            assert!(quarantine_reason(&key).is_none());
            // Still replayable afterwards.
            assert!(matches!(
                run(&mut core, &mut io, &gs(&key), &[7], OK),
                HaloPmOutcome::Completed(_)
            ));
        }

        fn quarantined(out: &HaloPmOutcome, phase: HaloPmPhase) {
            match out {
                HaloPmOutcome::Quarantined(r) => assert_eq!(r.phase, phase, "{r:?}"),
                other => panic!("expected Quarantined, got {other:?}"),
            }
        }

        #[test]
        fn halo_pm_publish_failures_all_quarantine_and_retain() {
            for (name, publish) in [
                ("error", Publish::Err("publish error")),
                ("fault", Publish::Err("queue fault (Unknown)")),
                ("timeout", Publish::Err("wait timed out (Unknown)")),
                // Inactivation-only retirement labelled Proven is NOT proof.
                ("inactivated-proven", Publish::Err("inactivated (Proven)")),
                ("panic", Publish::Panic),
            ] {
                let c = Rc::new(Counts::default());
                let (mut core, key) = core(name, &c);
                let mut io = double(&c);
                io.publish = publish;
                let out = run(&mut core, &mut io, &gs(&key), &[7], OK);
                quarantined(&out, HaloPmPhase::Publish);
                assert_eq!((c.submits.get(), c.commits.get(), c.marks.get()), (1, 0, 1));
                assert!(quarantine_reason(&key).is_some());
                // Repeated call: sticky, no second submit, no second mark.
                let again = run(&mut core, &mut io, &gs(&key), &[7], OK);
                assert_eq!(again, out);
                assert_eq!((c.submits.get(), c.marks.get()), (1, 1));
                drop(core);
                assert_eq!(c.drops.get(), 0, "{name}: owner freed while quarantined");
            }
        }

        #[test]
        fn halo_pm_possibly_in_flight_owner_is_retained_and_quarantined() {
            let c = Rc::new(Counts::default());
            let (mut core, key) = core("unwind", &c);
            let mut io = double(&c);
            // The state an unwind through publish would leave behind.
            core.enter(State::PossiblySubmitted);
            let out = run(&mut core, &mut io, &gs(&key), &[7], OK);
            quarantined(&out, HaloPmPhase::Admission);
            assert_untouched(&c);
            drop(core);
            assert_eq!(c.drops.get(), 0);

            // Dropped while still armed (no further call): also retained.
            let (mut armed, _key) = core_named("unwind-drop", &c);
            armed.enter(State::PossiblySubmitted);
            drop(armed);
            assert_eq!(c.drops.get(), 0);
        }

        fn core_named(name: &str, counts: &Rc<Counts>) -> (HaloCore<Owner>, DeviceKey) {
            core(name, counts)
        }

        #[test]
        fn halo_pm_join_error_after_producers_quarantines_without_submit() {
            let c = Rc::new(Counts::default());
            let (mut core, key) = core("join", &c);
            let mut io = double(&c);
            io.join = Err("hipErrorLaunchFailure");
            let out = run(&mut core, &mut io, &gs(&key), &[7], OK);
            quarantined(&out, HaloPmPhase::Handoff);
            assert_eq!((c.joins.get(), c.submits.get(), c.commits.get()), (1, 0, 0));
            drop(core);
            assert_eq!(c.drops.get(), 0);
        }

        #[test]
        fn halo_pm_consumer_refusal_after_ok_wait_is_failed_retired() {
            let c = Rc::new(Counts::default());
            let (mut core, key) = core("consumer", &c);
            let mut io = double(&c);
            io.consume = Err(HaloPmConsumerError::Refused("oracle mismatch".into()));
            let out = run(&mut core, &mut io, &gs(&key), &[7], OK);
            assert!(
                matches!(
                    &out,
                    HaloPmOutcome::FailedRetired {
                        phase: HaloPmPhase::Consumer,
                        ..
                    }
                ),
                "{out:?}"
            );
            assert_eq!((c.submits.get(), c.commits.get(), c.marks.get()), (1, 0, 0));
            assert!(quarantine_reason(&key).is_none());
            // Invalidated: never replays; releasing is allowed (retired).
            let again = run(&mut core, &mut io, &gs(&key), &[7], OK);
            assert!(matches!(again, HaloPmOutcome::DeclinedUntouched { .. }));
            assert_eq!(c.submits.get(), 1);
            drop(core);
            assert_eq!(c.drops.get(), 1);
        }

        #[test]
        fn halo_pm_consumer_hip_error_quarantines() {
            let c = Rc::new(Counts::default());
            let (mut core, key) = core("consumer-hip", &c);
            let mut io = double(&c);
            io.consume = Err(HaloPmConsumerError::HipSync("sync".into()));
            let out = run(&mut core, &mut io, &gs(&key), &[7], OK);
            quarantined(&out, HaloPmPhase::Consumer);
            drop(core);
            assert_eq!(c.drops.get(), 0);
        }

        #[test]
        fn halo_pm_quarantine_denies_reuse_across_same_pci_key() {
            let c = Rc::new(Counts::default());
            let (mut first, key) = core("reuse", &c);
            let mut io = double(&c);
            io.publish = Publish::Err("fault");
            quarantined(
                &run(&mut first, &mut io, &gs(&key), &[7], OK),
                HaloPmPhase::Publish,
            );
            // A second prepared owner on the same PCI key is refused at
            // admission, before anything is joined or submitted.
            let mut second = HaloCore::new(
                key.clone(),
                0,
                vec![lease(7)],
                "ib2".to_owned(),
                Owner(Rc::clone(&c)),
            );
            let mut io2 = double(&c);
            let before = (c.joins.get(), c.submits.get());
            let out = run(&mut second, &mut io2, &gs(&key), &[7], OK);
            assert!(
                matches!(out, HaloPmOutcome::DeclinedUntouched { .. }),
                "{out:?}"
            );
            assert_eq!((c.joins.get(), c.submits.get()), before);
            assert!(refuse_if_quarantined(&key).is_err());
            drop(first);
            drop(second);
            assert_eq!(c.drops.get(), 1, "only the un-quarantined owner is freed");
        }

        #[test]
        fn halo_pm_quarantine_record_persists_and_is_distinct_exit() {
            let record = HaloQuarantineRecord {
                device_key: "pci:test".into(),
                phase: HaloPmPhase::Publish,
                reason: "fault".into(),
                completed_replays: 2,
                ib_sha256: "ab".into(),
            };
            // Inside the worktree (never /tmp); removed straight after.
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("halo-pm-q-{}.json", std::process::id()));
            record.persist(&path).expect("persist");
            let text = std::fs::read_to_string(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert!(text.contains("\"phase\":\"Publish\""), "{text}");
            assert_ne!(HALO_PM_QUARANTINE_EXIT, 0);
            assert_ne!(HALO_PM_QUARANTINE_EXIT, 1);
            assert_ne!(HALO_PM_QUARANTINE_EXIT, HALO_PM_QUARANTINE_EXIT_UNRECORDED);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_poison_cell_round_trip_and_address() {
        let mut word = Box::new(0u32);
        let cell = HostPoisonCell::from_host_pointer(0x1000, &mut *word as *mut u32);
        assert_eq!(cell.device_address(), 0x1000);
        assert_eq!(cell.load(), 0);
        cell.store(0xdead_beef);
        assert_eq!(cell.load(), 0xdead_beef);
        assert_eq!(*word, 0xdead_beef);
    }

    #[test]
    fn quarantine_refusal_reports_kind_and_reason() {
        let key = DeviceKey::from_pci("test:window-refusal");
        assert!(quarantine_refusal(&key).is_none());
        quarantine(&key, "no retirement evidence (test)");
        let failure = quarantine_refusal(&key).expect("quarantined");
        assert_eq!(failure.kind, FailureKind::DeviceQuarantined);
        assert_eq!(failure.quiescence, Quiescence::Proven);
        assert!(failure.message.contains("no retirement evidence (test)"));
        crate::railgun_quarantine::clear_for_test(&key);
        assert!(quarantine_refusal(&key).is_none());
    }

    #[test]
    fn teardown_without_retirement_evidence_quarantines() {
        let key = DeviceKey::from_pci("test:window-teardown-verdict");
        let (quiescence, _) = teardown_verdict(&key, Ok(CancelEvidence::RetirementObserved));
        assert_eq!(quiescence, Quiescence::Proven);
        assert!(quarantine_refusal(&key).is_none());
        // What `cancel_replay_observed` reports after a wait failure whose
        // completion signal never reached zero.
        let (quiescence, _) = teardown_verdict(&key, Ok(CancelEvidence::InactivatedOnly));
        assert_eq!(quiescence, Quiescence::Unknown);
        assert!(quarantine_refusal(&key).is_some());
        crate::railgun_quarantine::clear_for_test(&key);
        let (quiescence, _) = teardown_verdict(&key, Err("inactivate failed".into()));
        assert_eq!(quiescence, Quiescence::Unknown);
        assert!(quarantine_refusal(&key).is_some());
        crate::railgun_quarantine::clear_for_test(&key);
    }
    use crate::replay::railgun_lower::KernargMismatch;
    use railgun_corpus::window::{
        sequence_digest, WindowNodeRecord, WHOLE16_SHAPE, WINDOW_MANIFEST_SCHEMA,
        WINDOW_MANIFEST_VERSION,
    };
    use railgun_corpus::{
        BuildHost, CorpusIndex, ToolchainPin, CORPUS_INDEX, CORPUS_SCHEMA, CORPUS_VERSION,
    };
    use std::path::PathBuf;

    const ARCH: &str = "gfx1201";
    const TOOLCHAIN_ID: &str = "AMD clang version test";

    fn sha(c: char) -> String {
        std::iter::repeat(c).take(64).collect()
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rdna-railgun-window-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn write_corpus(dir: &Path, pin_of: &str) {
        let index = CorpusIndex {
            schema: CORPUS_SCHEMA.to_owned(),
            version: CORPUS_VERSION,
            source_commit: "0".repeat(40),
            build_host: BuildHost {
                key: sha('1'),
                hostname: "test".into(),
                hipcc: "hipcc".into(),
                rocm_env_root: None,
                clang_sha256: sha('2'),
                header_set_sha256: sha('3'),
                build_dir: "/tmp/build".into(),
            },
            toolchain: ToolchainPin {
                pin: sha256_hex(pin_of.as_bytes()),
                id: pin_of.to_owned(),
                version_sha256: sha('4'),
            },
            records: Vec::new(),
            rejected: Vec::new(),
            programs: Vec::new(),
        };
        std::fs::write(
            dir.join(CORPUS_INDEX),
            serde_json::to_vec(&index).expect("index serialises"),
        )
        .expect("write index");
    }

    fn record(index: u32, symbol: &str, artifact: &str) -> WindowNodeRecord {
        WindowNodeRecord {
            index,
            phase: "verify_body".into(),
            class: String::new(),
            symbol: symbol.into(),
            artifact_sha256: artifact.into(),
            device_elf_sha256: sha('d'),
            text_sha256: sha('e'),
            kd_sha256: sha('f'),
            metadata_sha256: sha('a'),
            receipt_sha256: sha('b'),
            a1_status: "proven".into(),
            case_sha256: String::new(),
            required_witnesses: Vec::new(),
            kernarg_size: 16,
            explicit_end: 16,
            hidden_loaded: Vec::new(),
        }
    }

    fn write_manifest(dir: &Path, nodes: Vec<WindowNodeRecord>) -> PathBuf {
        let manifest = WindowManifest {
            schema: WINDOW_MANIFEST_SCHEMA.into(),
            version: WINDOW_MANIFEST_VERSION,
            shape: WHOLE16_SHAPE.into(),
            arch: ARCH.into(),
            toolchain_pin: sha256_hex(TOOLCHAIN_ID.as_bytes()),
            sequence_sha256: sequence_digest(&nodes),
            nodes,
            abi: Vec::new(),
        };
        let path = dir.join("manifest.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&manifest).expect("manifest serialises"),
        )
        .expect("write manifest");
        path
    }

    fn open(dir: &Path) -> WindowCorpus {
        write_corpus(dir, TOOLCHAIN_ID);
        WindowCorpus::open_pinned(ARCH.to_owned(), sha256_hex(TOOLCHAIN_ID.as_bytes()), dir)
            .expect("corpus opens")
    }

    fn plan(entries: &[(&str, &str)]) -> Vec<(String, String)> {
        entries
            .iter()
            .map(|(s, a)| ((*s).to_owned(), (*a).to_owned()))
            .collect()
    }

    #[test]
    fn admit_manifest_accepts_the_exact_plan() {
        let dir = scratch("admit");
        let corpus = open(&dir);
        let path = write_manifest(
            &dir,
            vec![record(0, "alpha", &sha('7')), record(1, "beta", &sha('8'))],
        );
        assert_eq!(corpus.arch(), ARCH);
        corpus
            .admit_manifest(&path, &plan(&[("alpha", &sha('7')), ("beta", &sha('8'))]))
            .expect("exact plan admitted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn admit_manifest_refuses_wrong_digest_and_wrong_order_naming_the_node() {
        let dir = scratch("refuse");
        let corpus = open(&dir);
        let path = write_manifest(
            &dir,
            vec![record(0, "alpha", &sha('7')), record(1, "beta", &sha('8'))],
        );
        let wrong_digest = corpus
            .admit_manifest(&path, &plan(&[("alpha", &sha('7')), ("beta", &sha('9'))]))
            .expect_err("a different object is refused");
        assert!(wrong_digest.contains("node 1 beta"), "{wrong_digest}");
        assert!(wrong_digest.contains("certified object"), "{wrong_digest}");
        let wrong_order = corpus
            .admit_manifest(&path, &plan(&[("beta", &sha('8')), ("alpha", &sha('7'))]))
            .expect_err("a reordered plan is refused");
        assert!(wrong_order.contains("node 0 beta"), "{wrong_order}");
        assert!(
            wrong_order.contains("manifest names alpha"),
            "{wrong_order}"
        );
        let truncated = corpus
            .admit_manifest(&path, &plan(&[("alpha", &sha('7'))]))
            .expect_err("a short plan is refused");
        assert!(truncated.contains("plan has 1 nodes"), "{truncated}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn admit_manifest_summarises_refusals_past_the_shown_limit() {
        let dir = scratch("many");
        let corpus = open(&dir);
        let records: Vec<_> = (0..12)
            .map(|i| record(i, &format!("k{i}"), &sha('7')))
            .collect();
        let path = write_manifest(&dir, records);
        let wrong: Vec<(String, String)> = (0..12).map(|i| (format!("k{i}"), sha('6'))).collect();
        let error = corpus
            .admit_manifest(&path, &wrong)
            .expect_err("every node is the wrong object");
        assert!(error.contains("(12 refusals)"), "{error}");
        assert!(error.contains("and 4 more"), "{error}");
        assert!(error.contains("node 7 k7"), "{error}");
        assert!(!error.contains("node 8 k8"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_named_manifest(dir: &Path, name: &str, nodes: Vec<WindowNodeRecord>) {
        let manifest = WindowManifest {
            schema: WINDOW_MANIFEST_SCHEMA.into(),
            version: WINDOW_MANIFEST_VERSION,
            shape: WHOLE16_SHAPE.into(),
            arch: ARCH.into(),
            toolchain_pin: sha256_hex(TOOLCHAIN_ID.as_bytes()),
            sequence_sha256: sequence_digest(&nodes),
            nodes,
            abi: Vec::new(),
        };
        std::fs::write(
            dir.join(name),
            serde_json::to_vec(&manifest).expect("manifest serialises"),
        )
        .expect("write manifest");
    }

    #[test]
    fn a_manifest_directory_admits_each_shape_by_its_own_sequence() {
        let dir = scratch("dir");
        let mut corpus = open(&dir);
        let manifests = dir.join("manifests");
        std::fs::create_dir_all(&manifests).unwrap();
        // Two shape families: a longer and a shorter node sequence.
        write_named_manifest(
            &manifests,
            "a.manifest.json",
            vec![record(0, "alpha", &sha('7')), record(1, "beta", &sha('8'))],
        );
        write_named_manifest(
            &manifests,
            "b.manifest.json",
            vec![
                record(0, "alpha", &sha('7')),
                record(1, "alpha", &sha('7')),
                record(2, "beta", &sha('8')),
            ],
        );
        let short = plan(&[("alpha", &sha('7')), ("beta", &sha('8'))]);
        let long = plan(&[
            ("alpha", &sha('7')),
            ("alpha", &sha('7')),
            ("beta", &sha('8')),
        ]);
        corpus
            .admit_manifest(&manifests, &short)
            .expect("short family");
        corpus
            .admit_manifest(&manifests, &long)
            .expect("long family");
        corpus
            .admit_manifest_witnessed(&manifests, &short, &[])
            .expect("short, witnessed");
        corpus
            .admit_manifest_witnessed(&manifests, &long, &[])
            .expect("long, witnessed");
        // An unknown sequence is one refusal naming the sequence, not a node dump.
        let unknown = plan(&[("alpha", &sha('7')), ("gamma", &sha('9'))]);
        let e = corpus.admit_manifest(&manifests, &unknown).unwrap_err();
        assert!(
            e.contains("no window manifest of the 2 loaded covers"),
            "{e}"
        );
        assert!(!e.contains("refusals"), "{e}");
        let e = corpus
            .admit_manifest_witnessed(&manifests, &unknown, &[])
            .unwrap_err();
        assert!(e.contains("covers this window's node sequence"), "{e}");
        // The same symbols over a different object are another sequence.
        let swapped = plan(&[("alpha", &sha('6')), ("beta", &sha('8'))]);
        assert!(corpus.admit_manifest(&manifests, &swapped).is_err());
        // An empty directory is refused as such.
        let empty = dir.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(corpus
            .admit_manifest(&empty, &short)
            .unwrap_err()
            .contains("holds no *.json manifest"));
    }

    #[test]
    fn the_mismatch_report_places_the_buffer_among_the_bound_allocations() {
        let kernargs = vec![
            (0x10_0000u64, 280usize, 4096usize),
            (0x10_1000, 280, 4096),
            (0x20_0000, 64, 4096),
        ];
        let f = SelfCheckFailure {
            first: "node 1 k".into(),
            kernarg: vec![KernargMismatch {
                node: 1,
                symbol: "k".into(),
                address: 0x10_1000,
                length: 280,
                allocation: 4096,
                offset: 0,
                expected: 0x7860_0000,
                actual: 0xbe31_c227,
                differing_bytes: 3,
                expected_head: vec![0, 0, 0x60, 0x78],
                actual_head: vec![0x27, 0xc2, 0x31, 0xbe],
            }],
        };
        // r0 ends 0x40 bytes below the buffer, r1 starts 0x100 above its
        // allocation, r2 overlaps it.
        let resources = [
            (0x10_0000u64, 0x1000 - 0x40),
            (0x10_2100, 256),
            (0x10_1800, 0x100),
        ];
        // Node 0's image holds a pointer 8 bytes below the buffer.
        let mut image0 = vec![0u8; 16];
        image0[8..16].copy_from_slice(&(0x10_1000u64 - 8).to_le_bytes());
        let images: Vec<&[u8]> = vec![&image0, &[], &[]];
        let names = vec![
            "".to_owned(),
            "".to_owned(),
            "fp8_verify_x8_scratch".to_owned(),
        ];
        let report = mismatch_report(&f, &resources, &names, &kernargs, &images);
        let all = report.join("\n");
        assert!(report[0].contains("1 of 3 kernarg buffers differ"), "{all}");
        assert!(all.contains("buffer 0x101000+280 (alloc 4096)"), "{all}");
        assert!(all.contains("expected 00006078 actual 27c231be"), "{all}");
        assert!(
            all.contains("overlaps program resources: r2(fp8_verify_x8_scratch)[0x101800+256]"),
            "{all}"
        );
        assert!(all.contains("r0 ends 64 B below"), "{all}");
        assert!(all.contains("r1 starts 256 B above"), "{all}");
        assert!(all.contains("node 0 +8=0x100ff8"), "{all}");
        assert!(all.contains("kernarg buffers within 64 KiB: [0]"), "{all}");
    }

    #[test]
    fn a_single_manifest_still_reports_node_by_node() {
        let dir = scratch("single-detail");
        let corpus = open(&dir);
        let path = write_manifest(
            &dir,
            vec![record(0, "alpha", &sha('7')), record(1, "beta", &sha('8'))],
        );
        let e = corpus
            .admit_manifest(&path, &plan(&[("alpha", &sha('7')), ("gamma", &sha('8'))]))
            .unwrap_err();
        assert!(e.contains("node 1 gamma"), "{e}");
    }

    #[test]
    fn open_refuses_a_corpus_from_another_toolchain() {
        let dir = scratch("pin");
        write_corpus(&dir, "AMD clang version other");
        let error =
            WindowCorpus::open_pinned(ARCH.to_owned(), sha256_hex(TOOLCHAIN_ID.as_bytes()), &dir)
                .err()
                .expect("a foreign toolchain pin is refused");
        assert!(error.contains("is not the corpus pin"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn the_corpus_ships_beside_the_pack_not_inside_an_arch_dir() {
        assert_eq!(
            corpus_beside_pack(Path::new("/opt/hipfire/bin/kernels/compiled/gfx1201")),
            Some(PathBuf::from("/opt/hipfire/bin/kernels/railgun-corpus"))
        );
        assert_eq!(
            corpus_beside_pack(Path::new("kernels/compiled/gfx1201")),
            Some(PathBuf::from("kernels/railgun-corpus"))
        );
        assert_eq!(corpus_beside_pack(Path::new("gfx1201")), None);
    }

    #[test]
    fn the_local_corpus_is_a_per_user_sibling_of_the_hot_cache() {
        assert_eq!(
            local_corpus_dir(Path::new("/home/u/.hipfire/cache/gfx1201"), "gfx1201"),
            PathBuf::from("/home/u/.hipfire/cache/railgun-corpus/gfx1201")
        );
    }

    #[test]
    fn a_group_member_grid_must_be_the_admitted_one() {
        let node = |grid| NodeImage { kernarg: &[], grid };
        let admitted = [None, Some([4, 1, 1]), Some([2, 1, 1])];
        let ok = [node([9, 9, 9]), node([4, 1, 1]), node([2, 1, 1])];
        assert_eq!(check_admitted_grids(&admitted, &ok), Ok(()));
        let bad = [node([1, 1, 1]), node([4, 1, 1]), node([3, 1, 1])];
        let e = check_admitted_grids(&admitted, &bad).unwrap_err();
        assert_eq!(
            e,
            "grid [3, 1, 1] of co-resident member 2 is not the residency-admitted [2, 1, 1]"
        );
        // A program without groups admits nothing and constrains nothing.
        assert_eq!(check_admitted_grids(&[None, None], &bad[..2]), Ok(()));
    }

    /// Packet A (verdict change 2): the owned decode program drives the
    /// window through `submit_nowait` then `wait` as they already are, with
    /// no edit to the queue. This pins the surface it depends on: the queue's
    /// own (non-default) implementations, with the signatures the transport
    /// trait declares.
    #[test]
    fn window_queue_submit_nowait_wait_unchanged() {
        type Submit = fn(
            &mut RailgunWindowQueue,
            &[NodeImage<'_>],
            &[ResolvedStep],
        ) -> Result<(), QueueFailure>;
        let nowait: Submit = <RailgunWindowQueue as WindowQueue>::submit_nowait;
        let blocking: Submit = <RailgunWindowQueue as WindowQueue>::submit;
        let wait: fn(&mut RailgunWindowQueue) -> Result<(), QueueFailure> =
            <RailgunWindowQueue as WindowQueue>::wait;
        // `submit_nowait` is not the trait default (which is `submit`).
        assert_ne!(nowait as usize, blocking as usize);
        let _ = wait;
    }
}
