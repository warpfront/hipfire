// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3, packet A: the allocation ledger, G4 admission and the
//! immutable submit of the whole-step owned decode program `O` (lab only).
//!
//! Types follow `M4B-S3-TYPES.md` (§1, §3–§6). Two deliberate omissions, both
//! by ruling: nothing here names `DecodeHealth` (mapping a [`FailureRecord`]
//! or a [`Declined`] to health is the hook's job, B1), and there is no
//! `classify` (it returns a `DecodeHealth`; B1 owns it with the table).
//!
//! `prepare_owned` admits a program in this order, each step a typed decline
//! with no stage:
//!
//! 1. the registry is recording (`hip_bridge::registry::enabled`);
//! 2. the arch is exact gfx1100 and the process bound exactly one HIP device;
//! 3. the read-only weight provenance (`SLAB-PROVENANCE-VERDICT.md` change 3,
//!    [`admit_weight_parents`]): no mutable hazard resource overlaps a weight
//!    slab, and every weight parent the program reaches (each direct read-only
//!    resource, each standalone pointer table, each pointee parent a table
//!    names) has a registry entry of kind `Malloc` equal to the
//!    `hipMemGetAddressRange` probe, a slab parent additionally being live,
//!    sealed and not retired (`HipRuntime::sealed_weight_parent`);
//! 4. every mutable hazard interval of the program has a registry entry of
//!    kind `Malloc` that equals the `hipMemGetAddressRange` probe; its
//!    `(role, seq)` is the generation (ledger);
//! 5. the G4 attach on a fresh table: published only on `Ok(4)` plus the
//!    ledger above, both result layers inspected;
//! 6. lowering to the owned queue.
//!
//! Exact gfx1151 (Halo) runs steps 1-4 unchanged and then replaces 5-6: there is NO G4 attach (the table is the
//! strict `UnreceiptedSystem` table of [`crate::owned_program::strict_table`], `WaitIdle + System` on every
//! hazard, no receipt), and the program lowers through the I2 Halo window owner (`IbWrap` unmodified, Legacy
//! register policy, device-wide HIP join before the doorbell, closed outcome table). [`run_admitted`] stages,
//! replays the owner (its consumer is the readback + commit) and maps the owner's closed outcome table onto the
//! same [`RunOutcome`] rows the controller already classifies.
//!
//! # Lifetime rule (change 5)
//!
//! A grant is valid while
//!
//! * every recorded weight parent and every ledger interval keeps its
//!   `(base, bytes, kind, role, seq)` and every slab parent stays live and
//!   sealed (the registry free counter is compared once per step; a change
//!   revalidates all of them, [`revalidate_grant`]; a sealed slab never reuses
//!   a hole, so a live sealed parent holds the same bytes);
//! * the load generation in [`DecodeStepKey`] is unchanged (the controller's
//!   `BucketKey` carries it, so another load never reuses a program).
//!
//! The program holds the weight bundle exclusively: the weights are not
//! unloaded, rolled back or reloaded while a program of this load exists (the
//! owned glue releases programs before the weights). No per-view refcounts,
//! no per-token scans.
//!
//! The grant stores the process-wide registry free counter. A step compares
//! that one integer ([`grant_current`]); a mismatch means revalidate before
//! stage ([`revalidate`]), at most once per free-counter value.

use std::collections::{BTreeMap, BTreeSet};

use hip_bridge::registry::{self, AllocationKind, AllocationRole, LiveAllocation};
use hip_bridge::DeviceBuffer;
use hipfire_runtime::llama::WeightTensor;
use railgun::g4::{
    placement_from_vram_total, plan_with_redline_parity, process_vram_bytes, DeviceJoinFacts,
    G4HostIdentity, ParityEvidence, ParityPolicy, ParityRefusal, ParityScope, RedlineFallback,
};
use railgun::g4::{G4Attach, G4Backing};
use railgun::kernel::KernelProgram;
#[cfg(any(feature = "lab", test))]
use railgun::parity::head_obligation_sites;
use railgun::parity::{apply_head_obligation, check_head_obligation};
use railgun::plan::{plan, plan_gfx1151_pm_twins, CacheTable, Pm4Plan, RowPolicy, Rung};
use railgun::window::{NodeImage, Quiescence, WindowQueue};
use railgun::Binding;
use rdna_compute::owned_subst::OwnedArch;
use rdna_compute::railgun_window::RailgunWindowQueue;
use rdna_compute::railgun_window::{
    HaloPmConsumerError, HaloPmLease, HaloPmOutcome, HaloPmPhase, HaloPmProducers, HaloPmRecipe,
    PreparedHaloPmWindow,
};
use rdna_compute::{Gpu, GpuTensor};

use crate::decode_step::{finish_decode_step, stage_decode_input, DecodeArena, DecodeStepKey};
use crate::gpu::{
    Inkling2Controller, Inkling2Expert, Inkling2GpuLayer, Inkling2GpuState, Inkling2GpuWeights,
    Inkling2XtsLayer,
};
use crate::owned_program::strict_table;

/// The decline reason text of a hazard resource no known owner holds.
pub const UNOWNED: &str = "unowned hazard resource";

/// Rows the pinned gfx1100 G4 table must back (`Ok(4)`).
const G4_ROWS: usize = 4;

// ---------------------------------------------------------------- phases

/// Where the original token was when it failed. `PreStage` is returned only
/// by `prepare_owned` / policy; `run_admitted` never reports it (its one
/// defensive refusal of a stale grant is the single exception, see there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Before `stage_decode_input`.
    PreStage,
    /// `stage_decode_input` ran or began; the doorbell was never rung.
    Staged,
    /// A `submit_nowait` returned Ok (the queue was published), or the
    /// failure is one that follows it (`wait`, D2H).
    Published,
}

/// Which transport step failed (selects the row of the ch-1 table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailStep {
    Refusal,
    StageH2d,
    Submit,
    Wait,
    Readback,
    HipJoin,
    Release,
}

// -------------------------------------------------------------- declines

/// How long a decline lasts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclineScope {
    /// Bypass this call only. Nothing latched.
    PerCall,
    /// `(load_generation, recipe/codec, capacity, bucket)` sticky.
    BucketSticky,
    /// Whole load sticky, also across sessions.
    LoadSticky,
    /// Until the next session reset: the host state of this session is inconsistent (a stale visit cursor or
    /// position tag), a condition only a reset repairs. A fresh session re-admits.
    SessionSticky,
}

/// Machine-readable decline reasons; enumerated, never parsed from text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeclineReason {
    NotQualifiedDevice,
    MultipleHipDevices,
    RegistryNotEnabled,
    LedgerMissingEntry,
    LedgerWrongKind(AllocationKind),
    LedgerShortRange,
    LedgerStaleGeneration,
    PartialAttach,
    G4InnerErr(String),
    TraceNotFullyDependent,
    UnadmittedBucket,
    UnadmittedCodec,
    TableDrift,
    /// A mutable hazard resource of the program overlaps a weight slab.
    HazardOnWeightSlab,
    /// A weight parent the program reaches is not a live sealed slab, or a pointer table is a slab view.
    WeightProvenance(String),
    /// The K-step bitwise self-check ([`crate::owned_selfcheck`]) found the admitted plan's logits or mutable
    /// state differ from the strict `UnreceiptedSystem` plan of the same program, or a local veto memo
    /// ([`railgun::g4_veto`]) already says so. The text names the first differing site. Load-sticky.
    SelfCheckVeto(String),
    /// The self-check could not be set up (live device identity unreadable, no hipfire home, the strict twin
    /// would not lower, state not restorable): an admitted program is never served unchecked. Load-sticky.
    SelfCheckUnavailable(String),
    ReprepareDeclined,
    Other(String),
}

/// What `prepare_owned` returns on the non-Ready, non-Fatal outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declined {
    pub scope: DeclineScope,
    pub reason: DeclineReason,
}

impl Declined {
    fn load(reason: DeclineReason) -> Self {
        Self {
            scope: DeclineScope::LoadSticky,
            reason,
        }
    }

    fn bucket(reason: DeclineReason) -> Self {
        Self {
            scope: DeclineScope::BucketSticky,
            reason,
        }
    }
}

/// Rows 4 and 5 of the taxonomy (hard error, terminal). Not routable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonRoutable {
    Hard,
    Terminal,
}

// ---------------------------------------------------------------- ledger

/// Typed owner roles of the ledger (closed set for S3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerRole {
    KCache { visit: u8, head: u8 },
    VCache { visit: u8, head: u8 },
    Conv { visit: u8 },
    Fa2Lse,
    Fa2Oacc,
    ArenaSlab,
    LogitsRow,
    ScratchSlot(u16),
    TableRoot(u16),
    TableTarget { table: u16, entry: u32 },
    WeightsRoot,
}

/// One admitted interval of the owner ledger. Admitted only if the registry
/// entry exists, `kind == AllocationKind::Malloc`, and it equals the
/// `hipMemGetAddressRange` probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerEntry {
    pub owner: OwnerRole,
    /// Logical span inside the parent allocation.
    pub offset: u64,
    pub bytes: u64,
    /// Parent allocation as probed.
    pub parent: Binding,
    pub kind: AllocationKind,
    pub role: AllocationRole,
    /// `(role, seq)` is the generation.
    pub seq: u64,
    pub mutable: bool,
}

/// The stored grant. A step compares `free_count` to the live registry
/// counter: ONE integer. Mismatch => revalidate BEFORE stage, not a decline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantStamp {
    /// `hip_bridge::registry::free_count()` at admission.
    pub free_count: u64,
    /// Ledger generations at admission, one per entry, in ledger order.
    pub generations: Vec<(AllocationRole, u64)>,
    /// The weight parents the program reaches, with the registry identity each was admitted under.
    pub weight_parents: Vec<WeightParent>,
    /// The one HIP device this process bound.
    pub device_ordinal: i32,
    /// Revalidations spent for this `free_count` value (at most 1).
    pub revalidations: u8,
}

// ------------------------------------------------------------ environment

/// Everything admission reads from the process and the device. The real
/// implementation is [`GpuEnv`]; the CPU tests drive the same code through a
/// mock, so each decline is exercised without a device.
pub trait AdmitEnv {
    /// Whether the allocation registry is recording.
    fn registry_enabled(&self) -> bool;
    /// HIP devices the process can bind (`hipGetDeviceCount`).
    fn device_count(&self) -> Result<i32, String>;
    /// The ordinal of the device this `Gpu` is bound to.
    fn device_ordinal(&self) -> i32;
    /// Exact gfx1100 (the only card the pinned G4 table covers).
    fn is_gfx1100(&self) -> bool;
    /// The exact owned-decode arch of the device (gfx1100, gfx1151 or gfx1201), `None` for every other card.
    /// Default: gfx1100 iff [`Self::is_gfx1100`]. gfx1100 and gfx1201 have a pinned G4 table ([`admit`] looks
    /// the table up by the program's arch and attaches it); gfx1151 has none and plans strict, never an attach.
    fn owned_arch(&self) -> Option<OwnedArch> {
        self.is_gfx1100().then_some(OwnedArch::Gfx1100)
    }
    /// `hip_bridge::registry::live_allocations()`.
    fn live(&self) -> Vec<LiveAllocation>;
    /// `hip_bridge::registry::free_count()`.
    fn free_count(&self) -> u64;
    /// `hipMemGetAddressRange`.
    fn probe(&self, addr: u64) -> Result<Binding, String>;
    /// The weight owners of the load (empty when the env has no weights, e.g. a CPU fixture of the ledger).
    fn weight_inventory(&self) -> WeightInventory;
    /// `Gpu::railgun_plan_with_pinned_g4`, both result layers.
    #[allow(clippy::type_complexity)]
    fn plan_g4(
        &self,
        program: &KernelProgram,
        backing: &dyn Fn(&Binding) -> G4Backing,
    ) -> Result<(Pm4Plan, Result<G4Attach, String>), String>;
    /// `railgun::g4::plan_with_redline_parity`, evaluated by [`admit`] only after `ExactOrigin` ([`Self::plan_g4`])
    /// refused. `Err` = this environment cannot evaluate parity (no host to read, no veto home, a lab fault armed):
    /// the `ExactOrigin` refusal stands. The default is unavailable, so a mock env never admits by parity.
    #[allow(clippy::type_complexity)]
    fn plan_g4_parity(
        &self,
        _program: &KernelProgram,
        _backing: &dyn Fn(&Binding) -> G4Backing,
    ) -> Result<(Pm4Plan, Result<G4Attach, ParityRefusal>), String> {
        Err("RedlineParity is not evaluated by this environment".into())
    }
}

/// [`AdmitEnv`] over a live `Gpu` and the load's own weights and state (the owners of every weight view).
pub struct GpuEnv<'a> {
    pub gpu: &'a Gpu,
    pub weights: &'a Inkling2GpuWeights,
    pub state: &'a Inkling2GpuState,
}

impl AdmitEnv for GpuEnv<'_> {
    fn registry_enabled(&self) -> bool {
        registry::enabled()
    }

    fn device_count(&self) -> Result<i32, String> {
        self.gpu
            .hip
            .device_count()
            .map_err(|e| format!("hipGetDeviceCount: {e:?}"))
    }

    fn device_ordinal(&self) -> i32 {
        self.gpu.device_id
    }

    fn is_gfx1100(&self) -> bool {
        #[cfg(feature = "lab")]
        if let Some(lab::AdmitFault::Arch(forced)) = lab::admit_fault() {
            // Lab: a forced wrong arch (gate-7 negative, mechanism (a)): the qualification is asked about
            // the forced name, the program and the device stay as they are.
            return rdna_compute::arch_caps::ArchCaps::new(&forced, self.gpu.flags.clone())
                .is_gfx1100();
        }
        self.gpu.arch_caps.is_gfx1100()
    }

    fn owned_arch(&self) -> Option<OwnedArch> {
        #[cfg(feature = "lab")]
        if let Some(lab::AdmitFault::Arch(forced)) = lab::admit_fault() {
            // Lab forced wrong arch (see `is_gfx1100`): the exact owned arch of the forced name.
            return OwnedArch::from_name(&forced);
        }
        OwnedArch::of(&self.gpu.arch_caps)
    }

    fn live(&self) -> Vec<LiveAllocation> {
        registry::live_allocations()
    }

    fn free_count(&self) -> u64 {
        registry::free_count()
    }

    fn probe(&self, addr: u64) -> Result<Binding, String> {
        self.gpu.railgun_probe_allocation(addr)
    }

    fn weight_inventory(&self) -> WeightInventory {
        weight_inventory(self.gpu, self.weights, self.state)
    }

    fn plan_g4(
        &self,
        program: &KernelProgram,
        backing: &dyn Fn(&Binding) -> G4Backing,
    ) -> Result<(Pm4Plan, Result<G4Attach, String>), String> {
        #[cfg(feature = "lab")]
        if let Some(f) = lab::admit_fault() {
            if let Some(r) = lab::plan_g4_with_fault(self.gpu, program, backing, &f) {
                return r;
            }
        }
        self.gpu.railgun_plan_with_pinned_g4(program, backing)
    }

    fn plan_g4_parity(
        &self,
        program: &KernelProgram,
        backing: &dyn Fn(&Binding) -> G4Backing,
    ) -> Result<(Pm4Plan, Result<G4Attach, ParityRefusal>), String> {
        #[cfg(feature = "lab")]
        if lab::admit_fault().is_some() {
            return Err("a lab admit fault is armed".into());
        }
        let table = CacheTable::for_arch(&program.arch)
            .ok_or_else(|| format!("railgun has no cache table for {}", program.arch))?;
        let bdf = self.gpu.railgun_device_pci_address()?;
        let host = G4HostIdentity::read_live(&self.gpu.arch, &bdf)?;
        let join = DeviceJoinFacts::read_live(&bdf)?;
        let home = hipfire_config::hipfire_home().map_err(|e| format!("hipfire home: {e}"))?;
        // Observed residency: the process's kernel-accounted VRAM on this device against every live
        // device-local allocation it holds (an aggregate; see `railgun::g4::process_vram_bytes`).
        let live_device: u64 = registry::live_allocations()
            .iter()
            .filter(|a| a.kind == AllocationKind::Malloc)
            .map(|a| a.bytes as u64)
            .sum();
        let placement = placement_from_vram_total(process_vram_bytes(&bdf), live_device);
        let observed = |_: &Binding| placement.clone();
        let ev = ParityEvidence {
            join: &join,
            redline: redline_fallback(self.gpu),
            placement: &observed,
            veto_home: &home,
            policy: ParityPolicy::default(),
        };
        Ok(plan_with_redline_parity(
            program, &table, &host, backing, &ev,
        ))
    }
}

/// Whether shipped Redline's retained PM4 is the active fallback on `gpu`: the product default is on and this
/// load runs the retained PM4 route (`pm4_dev_opt_in`: exact gfx1201 / gfx1100, the replay request is the
/// default `Auto`, the transport is PM4). A forced-eager or HIP-graph request, another transport or
/// `PM4_DEFAULT_ON == false` refuses owned decode under `RedlineParity`: an owned program protects nothing
/// when the incumbent it is measured against is not the route.
fn redline_fallback(gpu: &Gpu) -> RedlineFallback {
    if !crate::decode_serve::PM4_DEFAULT_ON {
        return RedlineFallback::Refused("the retained PM4 product default is off".into());
    }
    if crate::decode_replay::pm4_dev_opt_in(gpu) {
        RedlineFallback::Active
    } else {
        RedlineFallback::Refused(format!(
            "replay request {:?} on the {} transport is not the retained PM4 route of {}",
            gpu.replay.request(),
            gpu.replay.transport_name(),
            gpu.arch
        ))
    }
}

/// The attach diagnostic of a `RedlineParity` admission: the authority and its census, and the stack the
/// attach was made on (kernel, amdgpu build, ROCm, firmware, serial, bus, subsystem), recorded and NOT compared.
fn parity_diagnostic(a: &G4Attach) -> String {
    let h = &a.host;
    let p = a.parity.as_ref();
    format!(
        "authority={} source={:?} census={} cell={:?}/{:?} redline={} head_sites={:?} owned_only_policy={:?} owned_only_sites={} \
         writer_row_relaxed={} origin_stack={} route_split_system_sites={} [recorded, not compared: kernel={} amdgpu={} rocm={} firmware={:?} serial={} bus={} subsystem={}]",
        a.authority.name(),
        p.map(|p| p.source.as_str()).unwrap_or(""),
        p.map(|p| p.census_digest.as_str()).unwrap_or(""),
        p.map(|p| p.codec),
        p.map(|p| p.route),
        p.and_then(|p| p.redline_digest.as_deref()).unwrap_or("none"),
        p.map(|p| p.head_sites.clone()).unwrap_or_default(),
        p.map(|p| p.owned_only_policy),
        p.map_or(0, |p| p.owned_only_sites.len()),
        p.is_some_and(|p| p.writer_row_relaxed),
        p.is_some_and(|p| p.origin),
        p.map_or(0, |p| p.route_split_system_sites.len()),
        h.kernel,
        h.amdgpu_module_version,
        h.rocm_version,
        h.firmware,
        h.kfd_unique_id,
        h.bus,
        h.pci_subsystem_device,
    )
}

/// The weight inventory of a load, from its own handles. Each owner's buffer is asked
/// `HipRuntime::sealed_weight_parent`; the destructuring is exhaustive, so a field added to the weights or the
/// layer is a compile error here until it is listed.
pub fn weight_inventory(
    gpu: &Gpu,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
) -> WeightInventory {
    struct Builder<'a> {
        gpu: &'a Gpu,
        inv: WeightInventory,
    }
    impl Builder<'_> {
        fn buf(&mut self, b: &DeviceBuffer) -> usize {
            let parent = self
                .gpu
                .hip
                .sealed_weight_parent(b)
                .map(|p| p.map(|(base, bytes)| (base as u64, bytes as u64)))
                .map_err(|e| e.to_string());
            self.inv.owners.push(WeightOwner {
                start: b.as_ptr() as u64,
                len: b.size() as u64,
                parent,
            });
            self.inv.owners.len() - 1
        }
        fn tensor(&mut self, t: &GpuTensor) -> usize {
            self.buf(&t.buf)
        }
        fn opt(&mut self, t: &Option<GpuTensor>) {
            if let Some(t) = t {
                self.tensor(t);
            }
        }
        fn weight(&mut self, w: &WeightTensor) -> usize {
            let i = self.tensor(&w.buf);
            self.opt(&w.awq_scale);
            i
        }
        fn table(&mut self, root: &GpuTensor, targets: Vec<usize>) {
            let root = self.tensor(root);
            self.inv.tables.push(WeightTable { root, targets });
        }
    }
    let mut b = Builder {
        gpu,
        inv: WeightInventory::default(),
    };
    let Inkling2GpuWeights {
        layers,
        unembed,
        norm,
        embed_norm,
        output_query,
        cross_pass,
        embed_packed: _,
        summary: _,
        xts_routes: _,
        mq4v2_symmetric_prev: _,
        mq4l_experts: _,
    } = weights;
    for layer in layers {
        let Inkling2GpuLayer {
            wq,
            wk,
            wv,
            wr,
            wgate,
            wo,
            sink,
            rel_table,
            q_clip,
            rel_clip,
            attn_norm,
            q_input_norm,
            k_input_norm,
            v_input_norm,
            mlp_norm,
            k_conv,
            v_conv,
            k_proj,
            v_proj,
            attn_post_conv,
            mlp_post_conv,
            controllers,
            attn_query,
            mlp_query,
            router,
            router_bias,
            experts,
            xts,
            qrg_awq_shared: _,
        } = layer;
        for w in [wq, wk, wv, wr, wgate, wo] {
            b.weight(w);
        }
        for t in [sink, rel_table, q_clip, rel_clip] {
            b.tensor(t);
        }
        for t in [attn_norm, q_input_norm, k_input_norm, v_input_norm] {
            b.opt(t);
        }
        for t in [mlp_norm, k_conv, v_conv] {
            b.tensor(t);
        }
        b.opt(k_proj);
        b.opt(v_proj);
        b.tensor(attn_post_conv);
        b.tensor(mlp_post_conv);
        for c in controllers.iter().flatten() {
            let Inkling2Controller { down, gain, forget } = c;
            for t in [down, gain, forget] {
                b.tensor(t);
            }
        }
        b.opt(attn_query);
        b.tensor(mlp_query);
        b.weight(router);
        b.opt(router_bias);
        let mut gu = Vec::with_capacity(experts.len());
        let mut dn = Vec::with_capacity(experts.len());
        for ex in experts {
            let Inkling2Expert { gate_up, down } = ex;
            gu.push(b.weight(gate_up));
            dn.push(b.weight(down));
        }
        if let Some(x) = xts {
            let Inkling2XtsLayer {
                gu_dtype: _,
                gu_awq,
                down_awq,
                gu_ptrs,
                down_ptrs,
                gu_awq_ptrs,
                down_awq_ptrs,
            } = x;
            let gu_awq = b.tensor(gu_awq);
            let down_awq = b.tensor(down_awq);
            b.table(gu_ptrs, gu);
            b.table(down_ptrs, dn);
            b.table(gu_awq_ptrs, vec![gu_awq]);
            b.table(down_awq_ptrs, vec![down_awq]);
        }
    }
    b.weight(unembed);
    for t in [norm, embed_norm, output_query] {
        b.tensor(t);
    }
    for t in cross_pass {
        b.tensor(t);
    }
    // The full-attention tau table is read-only and an allocation of its own (`gpu::upload_tau_table`, never a
    // slab view: the program names a resource by its probed allocation).
    b.opt(&state.tau_table);
    b.inv
}

// -------------------------------------------------------------- admission

/// The mutable hazard resources of `program`: every resource on a TierD edge
/// or written by a node (the set `railgun::g4::plan_with_pinned_g4` decides
/// its domain over).
fn hazard_resources(program: &KernelProgram, table: &CacheTable) -> BTreeSet<usize> {
    let tier_d = plan(program, table, RowPolicy::TierD);
    let mut hazard: BTreeSet<usize> = tier_d
        .boundaries
        .iter()
        .flat_map(|b| b.edges.iter().map(|e| e.resource as usize))
        .collect();
    for node in &program.nodes {
        hazard.extend(
            node.effects
                .iter()
                .filter(|e| e.writes())
                .map(|e| e.resource.0 as usize),
        );
    }
    hazard
}

/// Admit one hazard interval: registry entry exists, is `Malloc`, and equals
/// the probe of the interval's base.
fn admit_interval(
    env: &dyn AdmitEnv,
    live: &BTreeMap<u64, LiveAllocation>,
    resource: usize,
    binding: Binding,
    owners: &[(u64, OwnerRole)],
) -> Result<LedgerEntry, Declined> {
    let probe = env.probe(binding.base).map_err(|e| {
        Declined::load(DeclineReason::Other(format!(
            "resource {resource}: allocation probe: {e}"
        )))
    })?;
    let Some(entry) = live.get(&probe.base) else {
        return Err(Declined::load(DeclineReason::LedgerMissingEntry));
    };
    if entry.kind != AllocationKind::Malloc {
        return Err(Declined::load(DeclineReason::LedgerWrongKind(entry.kind)));
    }
    let end = binding.base.checked_add(binding.bytes);
    let inside = binding.base >= probe.base
        && end.is_some_and(|e| e <= probe.base.saturating_add(probe.bytes));
    if entry.bytes as u64 != probe.bytes || !inside {
        return Err(Declined::load(DeclineReason::LedgerShortRange));
    }
    // The owner is the role whose base lies inside this resource (a view of
    // exactly that tensor), else the role whose allocation is its parent. A
    // resource no known owner holds fails closed, never defaulting.
    let in_binding = |base: u64| {
        base >= binding.base && base < binding.base.saturating_add(binding.bytes.max(1))
    };
    let in_parent = |base: u64| base >= probe.base && base < probe.base.saturating_add(probe.bytes);
    let owner = owners
        .iter()
        .find(|(b, _)| in_binding(*b))
        .or_else(|| owners.iter().find(|(b, _)| in_parent(*b)))
        .map(|&(_, role)| role)
        .ok_or_else(|| Declined::load(DeclineReason::Other(UNOWNED.into())))?;
    Ok(LedgerEntry {
        owner,
        offset: binding.base - probe.base,
        bytes: binding.bytes,
        parent: probe,
        kind: entry.kind,
        role: entry.role,
        seq: entry.seq,
        mutable: true,
    })
}

/// The device/process half of admission (steps 1-2), shared by the first
/// admission and every revalidation.
fn admit_process(env: &dyn AdmitEnv) -> Result<i32, Declined> {
    if !env.registry_enabled() {
        return Err(Declined::load(DeclineReason::RegistryNotEnabled));
    }
    if env.owned_arch().is_none() {
        return Err(Declined::load(DeclineReason::NotQualifiedDevice));
    }
    match env.device_count() {
        Ok(1) => Ok(env.device_ordinal()),
        Ok(0) => Err(Declined::load(DeclineReason::NotQualifiedDevice)),
        Ok(_) => Err(Declined::load(DeclineReason::MultipleHipDevices)),
        Err(e) => Err(Declined::load(DeclineReason::Other(e))),
    }
}

/// The ledger of `program`: one entry per mutable hazard resource, in
/// resource order, owners from `owners` (by parent allocation).
fn admit_ledger(
    env: &dyn AdmitEnv,
    program: &KernelProgram,
    hazard: &BTreeSet<usize>,
    owners: &[(u64, OwnerRole)],
) -> Result<Vec<LedgerEntry>, Declined> {
    let live: BTreeMap<u64, LiveAllocation> =
        env.live().into_iter().map(|a| (a.base as u64, a)).collect();
    let mut ledger = Vec::with_capacity(hazard.len());
    for &r in hazard {
        let Some(&binding) = program.resources.get(r) else {
            return Err(Declined::load(DeclineReason::Other(format!(
                "resource {r} has no binding"
            ))));
        };
        ledger.push(admit_interval(env, &live, r, binding, owners)?);
    }
    Ok(ledger)
}

// ------------------------------------------------- weight provenance

/// One loader-owned device interval of the weight bundle (a tensor, a sidecar, a pointer table, an AWQ matrix),
/// with what the runtime says about the buffer that owns it. `parent` is `HipRuntime::sealed_weight_parent`:
/// `Ok(None)` is not a slab view, `Ok(Some((base, bytes)))` a live, sealed, non-retired slab that contains the
/// whole view, `Err` an open slab, a reused hole or a retired slab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightOwner {
    pub start: u64,
    pub len: u64,
    pub parent: Result<Option<(u64, u64)>, String>,
}

/// One pointer table of the bundle: its own owner and the owners its entries name (indices into
/// [`WeightInventory::owners`]). An AWQ table names the one matrix its rows lie in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightTable {
    pub root: usize,
    pub targets: Vec<usize>,
}

/// Every weight owner of one load, from the loader's own handles (never from addresses).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightInventory {
    pub owners: Vec<WeightOwner>,
    pub tables: Vec<WeightTable>,
}

/// A physical allocation a grant rests on: a weight slab, a standalone table or target, or a read-only
/// resource of the program, with the registry identity it was admitted under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightParent {
    pub base: u64,
    pub bytes: u64,
    pub kind: AllocationKind,
    /// `(role, seq)` is the generation.
    pub role: AllocationRole,
    pub seq: u64,
    /// The parent is a weight slab (reported by `sealed_weight_parent`).
    pub slab: bool,
}

fn weight_refusal(what: String) -> Declined {
    Declined::load(DeclineReason::WeightProvenance(what))
}

/// Read-only provenance of the weights a program reaches (verdict change 3). Additive: it never touches the
/// mutable ledger. Over the load's [`WeightInventory`]:
///
/// * every owner must resolve (an open slab, a reused hole or a retired slab refuses the load) and lie inside
///   its parent;
/// * a hazard resource (a node writes it, or a TierD edge crosses it) that overlaps a weight slab refuses the
///   load: the ledger would admit it (a slab is a `Malloc`), and the program would write weights;
/// * the reached parents are the non-hazard resources of the program (every direct read-only argument, each
///   standalone table), plus, for each table the program uses, the parents of the owners the table names (the
///   pointee parents the seal registers). A table that is itself a slab view refuses the load;
/// * each reached parent has a registry entry, of kind `Malloc`, equal to the `hipMemGetAddressRange` probe.
///
/// Returns the parents in base order, the generations of the grant.
fn admit_weight_parents(
    env: &dyn AdmitEnv,
    program: &KernelProgram,
    hazard: &BTreeSet<usize>,
) -> Result<Vec<WeightParent>, Declined> {
    let inv = env.weight_inventory();
    let mut slabs: BTreeMap<u64, u64> = BTreeMap::new();
    for o in &inv.owners {
        match &o.parent {
            Err(e) => {
                return Err(weight_refusal(format!(
                    "weight {:#x}+{}: {e}",
                    o.start, o.len
                )))
            }
            Ok(Some((base, bytes))) => {
                let inside = o.len > 0
                    && o.start >= *base
                    && o.start
                        .checked_add(o.len)
                        .is_some_and(|end| end <= base.saturating_add(*bytes));
                if !inside {
                    return Err(weight_refusal(format!(
                        "weight {:#x}+{} is not inside its slab {base:#x}+{bytes}",
                        o.start, o.len
                    )));
                }
                if slabs
                    .insert(*base, *bytes)
                    .is_some_and(|prev| prev != *bytes)
                {
                    return Err(weight_refusal(format!(
                        "slab {base:#x} is reported with two sizes"
                    )));
                }
            }
            Ok(None) => {}
        }
    }
    let binding = |r: usize| {
        program.resources.get(r).copied().ok_or_else(|| {
            Declined::load(DeclineReason::Other(format!("resource {r} has no binding")))
        })
    };
    for &r in hazard {
        let b = binding(r)?;
        let hit = slabs.iter().any(|(&sb, &sn)| {
            b.base < sb.saturating_add(sn) && sb < b.base.saturating_add(b.bytes)
        });
        if hit {
            return Err(Declined::load(DeclineReason::HazardOnWeightSlab));
        }
    }
    // The reached parents, by base.
    let mut reached: BTreeMap<u64, u64> = BTreeMap::new();
    let mut add = |base: u64, bytes: u64| -> Result<(), Declined> {
        match reached.insert(base, bytes) {
            Some(prev) if prev != bytes => Err(Declined::load(DeclineReason::LedgerShortRange)),
            _ => Ok(()),
        }
    };
    let mut used_bases: BTreeSet<u64> = BTreeSet::new();
    for r in 0..program.resources.len() {
        if hazard.contains(&r) {
            continue;
        }
        let b = binding(r)?;
        used_bases.insert(b.base);
        add(b.base, b.bytes)?;
    }
    for t in &inv.tables {
        let owner = |i: usize| {
            inv.owners
                .get(i)
                .ok_or_else(|| weight_refusal(format!("weight inventory has no owner {i}")))
        };
        let root = owner(t.root)?;
        if !used_bases.contains(&root.start) {
            continue;
        }
        if matches!(root.parent, Ok(Some(_))) {
            return Err(weight_refusal(format!(
                "pointer table {:#x}+{} is a weight slab view, not an allocation of its own",
                root.start, root.len
            )));
        }
        for &i in &t.targets {
            let target = owner(i)?;
            match target.parent {
                Ok(Some((base, bytes))) => add(base, bytes)?,
                _ => add(target.start, target.len)?,
            }
        }
    }
    let live: BTreeMap<u64, LiveAllocation> =
        env.live().into_iter().map(|a| (a.base as u64, a)).collect();
    let mut parents = Vec::with_capacity(reached.len());
    for (&base, &bytes) in &reached {
        let probe = env.probe(base).map_err(|e| {
            Declined::load(DeclineReason::Other(format!(
                "weight parent {base:#x}: allocation probe: {e}"
            )))
        })?;
        if probe.base != base || probe.bytes != bytes {
            return Err(Declined::load(DeclineReason::LedgerShortRange));
        }
        let Some(entry) = live.get(&base) else {
            return Err(Declined::load(DeclineReason::LedgerMissingEntry));
        };
        if entry.kind != AllocationKind::Malloc {
            return Err(Declined::load(DeclineReason::LedgerWrongKind(entry.kind)));
        }
        if entry.bytes as u64 != bytes {
            return Err(Declined::load(DeclineReason::LedgerShortRange));
        }
        parents.push(WeightParent {
            base,
            bytes,
            kind: entry.kind,
            role: entry.role,
            seq: entry.seq,
            slab: slabs.contains_key(&base),
        });
    }
    Ok(parents)
}

/// The revalidation compare of the recorded weight parents against a fresh pass: the same parents, each with
/// its `(base, bytes, kind, slab)` and then its `(role, seq)` generation.
fn compare_weight_parents(old: &[WeightParent], new: &[WeightParent]) -> Result<(), Declined> {
    if old.len() != new.len() {
        return Err(Declined::load(DeclineReason::LedgerMissingEntry));
    }
    for (o, n) in old.iter().zip(new) {
        if (o.base, o.bytes, o.kind, o.slab) != (n.base, n.bytes, n.kind, n.slab) {
            return Err(Declined::load(DeclineReason::LedgerShortRange));
        }
        if (o.role, o.seq) != (n.role, n.seq) {
            return Err(Declined::load(DeclineReason::LedgerStaleGeneration));
        }
    }
    Ok(())
}

/// An admission with no queue: the plan, the ledger, the grant and the G4 attach shape (`None` on Halo).
#[derive(Debug)]
pub struct Admission {
    pub plan: Pm4Plan,
    pub ledger: Vec<LedgerEntry>,
    pub grant: GrantStamp,
    pub attach: Option<G4AttachShape>,
}

/// What a G4 attach decided about the served plan's shape: the admitting authority, whether the host was the
/// origin card, and the route-split writer-side boundaries `RedlineParity` lowered to `WaitIdle + System` off
/// the origin card (empty on the origin card and under `ExactOrigin`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G4AttachShape {
    pub authority: railgun::g4::AttachAuthority,
    pub origin: bool,
    pub route_split_system_sites: Vec<usize>,
}

impl G4AttachShape {
    fn of(a: &G4Attach) -> Self {
        Self {
            authority: a.authority,
            origin: a.parity.as_ref().is_none_or(|p| p.origin),
            route_split_system_sites: a
                .parity
                .as_ref()
                .map(|p| p.route_split_system_sites.clone())
                .unwrap_or_default(),
        }
    }
}

/// Whether `program` is the exact-gfx1151 (Halo) owned program: its admission has no G4 attach and its lowering
/// is the I2 Halo window owner.
pub(crate) fn is_halo_program(program: &KernelProgram) -> bool {
    OwnedArch::from_name(&program.arch) == Some(OwnedArch::Gfx1151)
}

/// The hazard table `program` is planned under: gfx1151 the strict `UnreceiptedSystem` table (no G4 receipt),
/// every other arch the pinned `for_arch` table. `NotQualifiedDevice` (load-sticky) when there is none.
fn hazard_table(program: &KernelProgram) -> Result<CacheTable, Declined> {
    if is_halo_program(program) {
        return strict_table(OwnedArch::Gfx1151)
            .map_err(|e| Declined::load(DeclineReason::Other(e)));
    }
    CacheTable::for_arch(&program.arch)
        .ok_or_else(|| Declined::load(DeclineReason::NotQualifiedDevice))
}

/// The visibility census of a served plan over its internal boundaries `1..N` (boundary 0 is the entry
/// acquire): the numbers the exact-gfx1201 route is registered by (F16 `0 / 974 / 1` with the System at 973,
/// Q8 `48 / 1022 / 1` with the System at 1069 on the closed program).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedPlanCensus {
    /// Internal boundaries (`N - 1`).
    pub internal: usize,
    /// Boundaries with neither a wait nor an acquire (the approved mixed profile's isolated gaps).
    pub empty_positions: Vec<usize>,
    /// `WaitIdle + InterNode` boundaries.
    pub inter_node: usize,
    /// `WaitIdle + System` boundaries, by position.
    pub system_positions: Vec<usize>,
    /// Any other visibility.
    pub other: usize,
    /// The plan carries the authenticated G4 admission witness.
    pub g4_witness: bool,
    /// The G4 attach the held program was admitted under (authority, origin card, the boundaries lowered to
    /// System off it): filled by the serving host from the admission; `None` for a bare plan.
    pub attach: Option<G4AttachShape>,
}

/// [`ServedPlanCensus`] of `plan`.
pub fn served_plan_census(plan: &Pm4Plan) -> ServedPlanCensus {
    let (mut empty_positions, mut system_positions) = (Vec::new(), Vec::new());
    let (mut inter_node, mut other) = (0usize, 0usize);
    for (j, b) in plan.boundaries.iter().enumerate().skip(1) {
        let v = b.visibility;
        if v.is_empty() && !v.pre_writer {
            empty_positions.push(j);
        } else if v.wait_idle && v.acquire == Rung::InterNode {
            inter_node += 1;
        } else if v.wait_idle && v.acquire == Rung::System {
            system_positions.push(j);
        } else {
            other += 1;
        }
    }
    ServedPlanCensus {
        internal: plan.boundaries.len().saturating_sub(1),
        empty_positions,
        inter_node,
        system_positions,
        other,
        g4_witness: plan.g4_admission.is_some(),
        attach: None,
    }
}

/// Lab: what the exact-gfx1201 profile of one program is (the B3 inventory row): the mixed-profile digest, the
/// shape of the planned candidate (internal boundaries, isolated gaps, `WaitIdle + InterNode` count, protected
/// `System` positions, head-obligation sites), and two digests of the node sequence that say what differs when
/// two digests do (`symbols_sha256`: ordered symbols; `launch_sha256`: ordered grid, block and dynamic LDS).
#[cfg(feature = "lab")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gfx1201Profile {
    pub digest: String,
    pub nodes: usize,
    pub internal: usize,
    pub gaps: Vec<usize>,
    pub inter_node: usize,
    pub system_positions: Vec<usize>,
    pub other: usize,
    pub head_sites: Vec<usize>,
    pub symbols_sha256: String,
    pub launch_sha256: String,
    /// One line per node (symbol, object / KD / receipt digests, launch, every effect with its resource
    /// ordinal and classes) and per boundary (visibility, split, edges): the components the digest covers,
    /// so two digests can be diffed by component.
    pub detail: Vec<String>,
}

/// Lab: the mixed-profile digest of an exact-gfx1201 `program` planned as the attach's candidate: the plan
/// over the policy's admission comparator (the product table with the writer-side row at `WaitIdle +
/// InterNode` and the pinned receipts attached), which equals the candidate boundary by boundary wherever the
/// attach holds. The one function the census, the host's refusal log and the pins agree on.
#[cfg(feature = "lab")]
pub fn gfx1201_profile_digest(program: &KernelProgram) -> Result<String, String> {
    gfx1201_profile(program).map(|p| p.digest)
}

/// Lab: [`Gfx1201Profile`] of `program`, planned exactly as [`gfx1201_profile_digest`] always did.
#[cfg(feature = "lab")]
pub fn gfx1201_profile(program: &KernelProgram) -> Result<Gfx1201Profile, String> {
    use railgun::plan::{Hazard, Visibility};
    use sha2::{Digest, Sha256};
    let bare = CacheTable::for_arch(&program.arch).ok_or("no cache table for the program arch")?;
    let auth = railgun::g4::pinned_gfx1201()?;
    let source = format!(
        "railgun/receipts/g4/{} sha256={}",
        program.arch, auth.sha256
    );
    let mut cmp = bare;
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
    let digest = railgun::g4::mixed_profile_digest(program, &tier)?;
    let census = served_plan_census(&tier);
    let (mut symbols, mut launches) = (Sha256::new(), Sha256::new());
    for n in &program.nodes {
        symbols.update(n.symbol.as_bytes());
        symbols.update([0u8]);
        launches.update(format!("{:?} {:?} {}\n", n.grid, n.block, n.dynamic_lds).as_bytes());
    }
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let mut detail = Vec::with_capacity(program.nodes.len() * 2);
    for (i, n) in program.nodes.iter().enumerate() {
        let (a, k, r) = n.kref.as_ref().map_or(("-", "-", "-"), |k| {
            (
                k.artifact_sha256.as_str(),
                k.kd_sha256.as_str(),
                k.receipt_sha256.as_str(),
            )
        });
        let fx: Vec<String> = n
            .effects
            .iter()
            .map(|e| format!("{}:r{}:{:?}", e.arg_offset, e.resource.0, e.classes))
            .collect();
        detail.push(format!(
            "N {i} {} art={a} kd={k} rcpt={r} grid={:?} blk={:?} lds={} fx=[{}]",
            n.symbol,
            n.grid,
            n.block,
            n.dynamic_lds,
            fx.join(" ")
        ));
    }
    for (i, b) in tier.boundaries.iter().enumerate() {
        let edges: Vec<String> = b
            .edges
            .iter()
            .map(|e| {
                format!(
                    "{}>{}:{:?}:r{}",
                    e.producer, e.consumer, e.hazard, e.resource
                )
            })
            .collect();
        detail.push(format!(
            "B {i} wait={} pre={} split={} acq={:?} edges=[{}]",
            b.visibility.wait_idle,
            b.visibility.pre_writer,
            b.split,
            b.visibility.acquire,
            edges.join(" ")
        ));
    }
    Ok(Gfx1201Profile {
        digest,
        nodes: program.nodes.len(),
        internal: census.internal,
        gaps: census.empty_positions,
        inter_node: census.inter_node,
        system_positions: census.system_positions,
        other: census.other,
        head_sites: head_obligation_sites(program),
        symbols_sha256: hex(symbols.finalize().into()),
        launch_sha256: hex(launches.finalize().into()),
        detail,
    })
}

/// Steps 1-5 of the module doc (exact gfx1151: steps 1-4, then the strict plan with no attach). Pure over
/// `env`; stages nothing.
pub fn admit(
    env: &dyn AdmitEnv,
    program: &KernelProgram,
    owners: &[(u64, OwnerRole)],
) -> Result<Admission, Declined> {
    let device_ordinal = admit_process(env)?;
    // Read the counter before the registry snapshot: a free that lands in
    // between makes the grant stale, never silently current.
    let free_count = env.free_count();
    let halo = is_halo_program(program);
    // The program is admitted on the device of its own exact arch only (the process gate above accepts any
    // owned arch): a gfx1151 program on a gfx1100 device, or the reverse, is not this device's.
    if env.owned_arch() != OwnedArch::from_name(&program.arch) {
        return Err(Declined::load(DeclineReason::NotQualifiedDevice));
    }
    let table = hazard_table(program)?;
    let hazard = hazard_resources(program, &table);
    // Read-only provenance first: a hazard resource inside a weight slab is a `Malloc` the ledger would admit,
    // so it must be refused before the ledger sees it.
    let weight_parents = admit_weight_parents(env, program, &hazard)?;
    let ledger = admit_ledger(env, program, &hazard, owners)?;
    if halo {
        // No G4 attach on Halo (no receipt, qualification deferred): the strict `UnreceiptedSystem` plan over
        // the same table the hazard set was derived from, never a weakened or attached one.
        let plan = plan_gfx1151_pm_twins(program).map_err(|e| {
            Declined::bucket(DeclineReason::Other(format!("gfx1151 strict plan: {e}")))
        })?;
        if plan.policy != RowPolicy::UnreceiptedSystem {
            return Err(Declined::bucket(DeclineReason::Other(
                "gfx1151 plan is not UnreceiptedSystem".into(),
            )));
        }
        let generations = ledger.iter().map(|e| (e.role, e.seq)).collect();
        return Ok(Admission {
            plan,
            ledger,
            grant: GrantStamp {
                free_count,
                generations,
                weight_parents,
                device_ordinal,
                revalidations: 0,
            },
            attach: None,
        });
    }
    let admitted: BTreeSet<(u64, u64)> = ledger
        .iter()
        .map(|e| (e.parent.base + e.offset, e.bytes))
        .collect();
    let backing = |b: &Binding| {
        if admitted.contains(&(b.base, b.bytes)) {
            G4Backing::HipMallocDeviceLocal
        } else {
            G4Backing::Other(format!(
                "{:#x}+{} is not an admitted ledger interval",
                b.base, b.bytes
            ))
        }
    };
    // Both layers: outer Err (no table / no live identity path at all) and
    // the inner Result (the attach itself). A partial attach is discarded.
    let (g4_plan, attach) = env
        .plan_g4(program, &backing)
        .map_err(|_| Declined::load(DeclineReason::NotQualifiedDevice))?;
    let refuse_origin = |e: String| -> Declined {
        // Lab, exact gfx1201: a refused boundary names the program's mixed-profile digest, the key an unpinned
        // Q8 profile is refused by (`railgun::g4` approves a digest, never a shape).
        #[cfg(feature = "lab")]
        let e = if OwnedArch::from_name(&program.arch) == Some(OwnedArch::Gfx1201)
            && e.contains("boundary ")
        {
            match gfx1201_profile_digest(program) {
                Ok(d) => format!("{e} [mixed profile {d}]"),
                Err(why) => format!("{e} [no mixed profile: {why}]"),
            }
        } else {
            e
        };
        // Per-load attach refusals are logged with their reason (STATUS gate 6).
        eprintln!("[inkling2] owned G4 attach refused: {e}");
        // A table that does not authenticate, or a live stack that is not the probe stack, is the load's
        // condition (every bucket would refuse the same way): load-sticky.
        if is_table_or_stack_drift(&e) {
            return Declined::load(DeclineReason::TableDrift);
        }
        // Name the nodes on either side of the refused boundary (boundary `i` precedes node `i`).
        let trace = e
            .split("boundary ")
            .nth(1)
            .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse::<usize>().ok())
            .filter(|&i| i >= 1 && i < program.nodes.len())
            .map(|i| {
                format!(
                    "; nodes {}={} -> {}={}",
                    i - 1,
                    program.nodes[i - 1].symbol,
                    i,
                    program.nodes[i].symbol
                )
            })
            .unwrap_or_default();
        Declined::bucket(DeclineReason::G4InnerErr(format!("{e}{trace}")))
    };
    // `ExactOrigin` decides first. Only when it refuses is `RedlineParity` evaluated (the env reads the
    // class, the device join, Redline's state, the veto memo and the observed placement itself).
    let (g4_plan, attach) = match attach {
        Ok(a) => {
            eprintln!(
                "[inkling2] owned G4 attach: authority={}",
                a.authority.name()
            );
            (g4_plan, a)
        }
        Err(origin) => match env.plan_g4_parity(program, &backing) {
            Ok((parity_plan, Ok(a))) => {
                eprintln!(
                    "[inkling2] owned G4 attach: {}; ExactOrigin refused: {origin}",
                    parity_diagnostic(&a)
                );
                (parity_plan, a)
            }
            Ok((_, Err(r))) => {
                eprintln!("[inkling2] owned G4 attach refused: ExactOrigin: {origin}; {r}");
                return Err(match r.scope {
                    ParityScope::Load => Declined::load(DeclineReason::Other(r.to_string())),
                    ParityScope::Bucket => {
                        Declined::bucket(DeclineReason::G4InnerErr(r.to_string()))
                    }
                });
            }
            // The env does not evaluate parity (no live host, no home, a lab fault armed): the origin refusal stands.
            Err(_) => return Err(refuse_origin(origin)),
        },
    };
    if attach.rows != G4_ROWS || attach.domain_resources != hazard.len() {
        return Err(Declined::bucket(DeclineReason::PartialAttach));
    }
    let mut g4_plan = g4_plan;
    if !g4_plan.is_single_segment(program.nodes.len()) {
        return Err(Declined::bucket(DeclineReason::TraceNotFullyDependent));
    }
    // Exact gfx1201: the served plan carries Redline's name-keyed pre-dispatch System (the head obligation).
    if OwnedArch::from_name(&program.arch) == Some(OwnedArch::Gfx1201) {
        apply_head_obligation(program, &mut g4_plan);
        check_head_obligation(program, &g4_plan)
            .map_err(|e| Declined::bucket(DeclineReason::Other(e)))?;
    }
    let generations = ledger.iter().map(|e| (e.role, e.seq)).collect();
    Ok(Admission {
        plan: g4_plan,
        ledger,
        grant: GrantStamp {
            free_count,
            generations,
            weight_parents,
            device_ordinal,
            revalidations: 0,
        },
        attach: Some(G4AttachShape::of(&attach)),
    })
}

/// Revalidation of a stale grant (the free counter moved): re-run steps 1-4
/// against the stored ledger and weight parents and compare generations.
/// Allowed at most once
/// per free-counter value: `attempted` is the value the last attempt (ok or
/// not) was made for; a second attempt for it is `ReprepareDeclined`.
/// On success the grant is current for the new value. A same-base entry with
/// a different `(role, seq)` is `LedgerStaleGeneration`; a weight slab that
/// is no longer live and sealed is `WeightProvenance`.
pub fn revalidate_grant(
    env: &dyn AdmitEnv,
    program: &KernelProgram,
    ledger: &[LedgerEntry],
    grant: &mut GrantStamp,
    attempted: &mut Option<u64>,
) -> Result<(), Declined> {
    let now = env.free_count();
    if now == grant.free_count {
        return Ok(());
    }
    if *attempted == Some(now) {
        return Err(Declined::bucket(DeclineReason::ReprepareDeclined));
    }
    *attempted = Some(now);
    let device_ordinal = admit_process(env)?;
    if device_ordinal != grant.device_ordinal {
        return Err(Declined::load(DeclineReason::NotQualifiedDevice));
    }
    if env.owned_arch() != OwnedArch::from_name(&program.arch) {
        return Err(Declined::load(DeclineReason::NotQualifiedDevice));
    }
    let table = hazard_table(program)?;
    let hazard = hazard_resources(program, &table);
    // The stored ledger names each interval's owner by its base.
    let owners: Vec<(u64, OwnerRole)> = ledger
        .iter()
        .map(|e| (e.parent.base + e.offset, e.owner))
        .collect();
    let fresh = admit_ledger(env, program, &hazard, &owners)?;
    if fresh.len() != ledger.len() {
        return Err(Declined::load(DeclineReason::LedgerMissingEntry));
    }
    for (new, old) in fresh.iter().zip(ledger) {
        if new.parent != old.parent || new.offset != old.offset || new.bytes != old.bytes {
            return Err(Declined::load(DeclineReason::LedgerShortRange));
        }
        if (new.role, new.seq) != (old.role, old.seq) {
            return Err(Declined::load(DeclineReason::LedgerStaleGeneration));
        }
    }
    let fresh_weights = admit_weight_parents(env, program, &hazard)?;
    compare_weight_parents(&grant.weight_parents, &fresh_weights)?;
    grant.free_count = now;
    grant.revalidations = 1;
    Ok(())
}

// ------------------------------------------------------- prepare / grant

/// Everything `prepare_owned` reads. Borrowed; no ownership transfer.
pub struct OwnedBindings<'a> {
    pub weights: &'a Inkling2GpuWeights,
    pub arena: &'a mut DecodeArena,
    pub state: &'a Inkling2GpuState,
    /// Witnessed S1/S2 output; never a caller-supplied plan.
    pub program: &'a KernelProgram,
    /// Base of the order token allocation the program was sequenced with, if any.
    pub order_token: Option<u64>,
}

/// How an admitted program reaches the device.
enum Transport {
    /// Exact gfx1100: the owned queue, submitted with the fixed per-node kernarg images and grids.
    Queue {
        queue: RailgunWindowQueue,
        images: Vec<Vec<u8>>,
        grids: Vec<[u32; 3]>,
    },
    /// Exact gfx1151: the I2 Halo window owner (the images are fixed inside it). `generations[i]` is the
    /// registry generation of program resource `i`: the leased owner generation, current for as long as the
    /// grant is (every resource is a ledger interval or a reached weight parent, both revalidated).
    Halo {
        window: PreparedHaloPmWindow,
        generations: Vec<u64>,
    },
}

/// A prepared, admitted program for ONE load/codec/bucket.
pub struct AdmittedProgram {
    key: DecodeStepKey,
    plan: Pm4Plan,
    transport: Transport,
    grant: GrantStamp,
    ledger: Vec<LedgerEntry>,
    program: KernelProgram,
    /// The free-counter value a revalidation was last attempted for.
    attempted: Option<u64>,
    /// The G4 attach the plan was admitted under (`None` on Halo, which has no G4 attach).
    attach: Option<G4AttachShape>,
}

impl AdmittedProgram {
    pub fn key(&self) -> &DecodeStepKey {
        &self.key
    }

    pub fn plan(&self) -> &Pm4Plan {
        &self.plan
    }

    /// The G4 attach the plan was admitted under (`None` on Halo).
    pub fn attach(&self) -> Option<&G4AttachShape> {
        self.attach.as_ref()
    }

    pub fn grant(&self) -> &GrantStamp {
        &self.grant
    }

    pub fn ledger(&self) -> &[LedgerEntry] {
        &self.ledger
    }

    /// The program this admission was made for (the real one, whatever plan was lowered).
    pub fn program(&self) -> &KernelProgram {
        &self.program
    }

    /// Whether this program is served through the owned queue (exact gfx1100 / gfx1201), the transport the
    /// self-check compares two plans on. The Halo window owner plans strict already and has no G4 plan.
    pub fn is_queue(&self) -> bool {
        matches!(self.transport, Transport::Queue { .. })
    }

    /// Take `other`'s grant (and its revalidation bookkeeping): the strict twin of the self-check runs under
    /// the grant of the program it is checked against, which the check keeps current.
    pub fn adopt_grant(&mut self, other: &AdmittedProgram) {
        self.grant = other.grant.clone();
        self.attempted = other.attempted;
    }

    /// Lab: the served owned program's node symbols, its parity census digest
    /// (`railgun::parity::owned_table_digest` over the plan the program is SERVED under) and the retained
    /// indirect buffer's gfx11 command dwords with kernarg addresses replaced by owners (exact gfx1100 only;
    /// `None` on the Halo window).
    #[cfg(feature = "lab")]
    pub fn lab_served_ib(&self) -> Option<LabServedIb> {
        match &self.transport {
            Transport::Queue { queue, .. } => Some(LabServedIb {
                symbols: self
                    .program
                    .nodes
                    .iter()
                    .map(|n| n.symbol.clone())
                    .collect(),
                parity_digest: railgun::parity::owned_table_digest(&self.program, &self.plan),
                non_origin_parity_digest: {
                    // What RedlineParity serves off the origin card: the route-split writer-side
                    // boundaries lowered to `WaitIdle + System` (gfx1201 only; nothing is lowered elsewhere).
                    let mut off = self.plan.clone();
                    let sites =
                        if OwnedArch::from_name(&self.program.arch) == Some(OwnedArch::Gfx1201) {
                            railgun::parity::apply_route_split_system(&self.program, &mut off)
                        } else {
                            Vec::new()
                        };
                    railgun::parity::owned_table_digest(&self.program, &off)
                        .map(|digest| (digest, sites))
                },
                dwords: queue.normalized_command_dwords().to_vec(),
            }),
            Transport::Halo { .. } => None,
        }
    }

    /// The Halo window owner's cold prepare evidence of this program (IB digests and dwords, dispatch and
    /// boundary counts, node symbols and artifact digests); `None` for a gfx1100 program. Lab only.
    #[cfg(feature = "lab")]
    pub fn halo_prepare_receipt(
        &self,
    ) -> Option<&rdna_compute::railgun_window::HaloPmPrepareReceipt> {
        match &self.transport {
            Transport::Halo { window, .. } => Some(window.receipt()),
            _ => None,
        }
    }
}

/// Lab: what [`AdmittedProgram::lab_served_ib`] returns.
#[cfg(feature = "lab")]
pub struct LabServedIb {
    pub symbols: Vec<String>,
    pub parity_digest: Result<String, String>,
    /// The digest of the same served plan with the route-split writer-side boundaries lowered to System (the
    /// plan a non-origin card is held to), and those boundaries' indices.
    pub non_origin_parity_digest: Result<(String, Vec<usize>), String>,
    pub dwords: Vec<u32>,
}

/// The strict `UnreceiptedSystem` twin of an admitted queue program: the same program, kernarg images and grids
/// lowered under the plan of [`RowPolicy::UnreceiptedSystem`] over the arch's product table (`WaitIdle +
/// System` at every dependent boundary, no G4 witness). It is what the self-check ([`crate::owned_selfcheck`])
/// compares the admitted plan against: the strongest plan the guard accepts, so a difference in logits or
/// state is the admitted plan's relaxation. Nothing is submitted. `Err` for a non-queue transport.
pub fn lower_strict_twin(
    gpu: &mut Gpu,
    ready: &AdmittedProgram,
) -> Result<AdmittedProgram, String> {
    let Transport::Queue { images, grids, .. } = &ready.transport else {
        return Err("the strict twin exists for the owned queue transport only".into());
    };
    let table = CacheTable::for_arch(&ready.program.arch)
        .ok_or_else(|| format!("no cache table for {}", ready.program.arch))?;
    let strict = plan(&ready.program, &table, RowPolicy::UnreceiptedSystem);
    let mut ctx = gpu.railgun_lowering_context()?;
    let queue = gpu.lower_railgun_window(&mut ctx, &ready.program, &strict)?;
    Ok(AdmittedProgram {
        key: ready.key.clone(),
        plan: strict,
        transport: Transport::Queue {
            queue,
            images: images.clone(),
            grids: grids.clone(),
        },
        grant: ready.grant.clone(),
        ledger: ready.ledger.clone(),
        program: ready.program.clone(),
        attempted: None,
        // The strict twin is planned `UnreceiptedSystem`, not under a G4 attach.
        attach: None,
    })
}

/// Returned by `prepare_owned`.
// Built once per prepare and destructured at once by the caller; boxing the program buys nothing.
#[allow(clippy::large_enum_variant)]
pub enum Prepared {
    Ready(AdmittedProgram),
    /// Authorizes alternative routing for the original token, once.
    Declined(Declined),
    /// Setup error with unknown work outstanding, or damaged state. The hook
    /// (B1) maps it to health; this packet never builds it (nothing is
    /// submitted before `run_admitted`).
    Fatal {
        reason: String,
    },
}

/// The ledger owner of each device allocation the state, arena and weights
/// name, as `(base address, role)`.
fn owners_of(
    gpu: &Gpu,
    weights: &Inkling2GpuWeights,
    arena: &DecodeArena,
    state: &Inkling2GpuState,
) -> Vec<(u64, OwnerRole)> {
    let mut v: Vec<(u64, OwnerRole)> = Vec::new();
    let ptr = |t: &rdna_compute::GpuTensor| t.buf.as_ptr() as u64;
    for (visit, heads) in state.k_cache.iter().enumerate() {
        for (head, t) in heads.iter().enumerate() {
            v.push((
                ptr(t),
                OwnerRole::KCache {
                    visit: visit as u8,
                    head: head as u8,
                },
            ));
        }
    }
    for (visit, heads) in state.v_cache.iter().enumerate() {
        for (head, t) in heads.iter().enumerate() {
            v.push((
                ptr(t),
                OwnerRole::VCache {
                    visit: visit as u8,
                    head: head as u8,
                },
            ));
        }
    }
    for (visit, t) in state.conv.iter().enumerate() {
        v.push((ptr(t), OwnerRole::Conv { visit: visit as u8 }));
    }
    v.push((ptr(&state.fa2_lse), OwnerRole::Fa2Lse));
    v.push((ptr(&state.fa2_oacc), OwnerRole::Fa2Oacc));
    v.push((arena.base_ptr() as u64, OwnerRole::ArenaSlab));
    for (name, t) in arena.named_tensors() {
        if name == "logits" {
            v.push((ptr(t), OwnerRole::LogitsRow));
        }
    }
    for (i, layer) in weights.layers.iter().enumerate() {
        if let Some(x) = &layer.xts {
            for t in [&x.gu_ptrs, &x.down_ptrs, &x.gu_awq_ptrs, &x.down_awq_ptrs] {
                v.push((ptr(t), OwnerRole::TableRoot(i as u16)));
            }
        }
    }
    // The shared `Gpu::scratch` slots are the only off-slab scratch a decode
    // program may write; each is named explicitly by its slot index.
    for (i, (_, base, _)) in gpu.railgun_scratch_slots().into_iter().enumerate() {
        v.push((base, OwnerRole::ScratchSlot(i as u16)));
    }
    v
}

/// Idle `P(p)` -> Prepared. No stage, no model body, no host commit, no
/// cursor, KV, history or output change. Declines keep the prefix untouched.
pub fn prepare_owned(gpu: &mut Gpu, key: &DecodeStepKey, bindings: OwnedBindings<'_>) -> Prepared {
    if key.device.arch != gpu.arch || key.device.device_id != gpu.device_id {
        return Prepared::Declined(Declined::load(DeclineReason::NotQualifiedDevice));
    }
    let program = bindings.program;
    let mut owners = owners_of(gpu, bindings.weights, bindings.arena, bindings.state);
    // The owned-only order token (see `owned_program::add_order_token`) is a one-slot scratch of this route.
    if let Some(base) = bindings.order_token {
        owners.push((base, OwnerRole::ScratchSlot(u16::MAX)));
    }
    let env = GpuEnv {
        gpu,
        weights: bindings.weights,
        state: bindings.state,
    };
    let admission = match admit(&env, program, &owners) {
        Ok(a) => a,
        Err(d) => return Prepared::Declined(d),
    };
    if is_halo_program(program) {
        // The exact-gfx1151 owned program lowers through the I2 Halo window owner (strict plan, no G4 attach).
        return prepare_halo(gpu, key, program, admission);
    }
    let mut images = Vec::with_capacity(program.nodes.len());
    let mut grids = Vec::with_capacity(program.nodes.len());
    let words = program.authored_words();
    for (i, n) in program.nodes.iter().enumerate() {
        let Some(seg) = n.segment_bytes else {
            return Prepared::Declined(Declined::bucket(DeclineReason::Other(format!(
                "node {i} {}: no certified kernarg segment",
                n.symbol
            ))));
        };
        match program.kernarg_image(i, seg as usize, &words) {
            Ok(img) => images.push(img),
            Err(e) => {
                return Prepared::Declined(Declined::bucket(DeclineReason::Other(format!(
                    "node {i} {}: kernarg image: {e}",
                    n.symbol
                ))))
            }
        }
        grids.push(n.grid);
    }
    let mut ctx = match gpu.railgun_lowering_context() {
        Ok(c) => c,
        Err(e) => return Prepared::Declined(Declined::load(DeclineReason::Other(e))),
    };
    // Lab: the self-check's fault plant lowers a plan-weakened twin of the admitted plan in its place (None
    // unless `HIPFIRE_LAB_INKLING2_OWNED_SELFCHECK_PLANT` / the seam asks); the stored program stays the real one.
    #[cfg(feature = "lab")]
    let planted = match lab::planted_lowering(program, &admission.plan) {
        Ok(p) => p,
        Err(e) => {
            return Prepared::Declined(Declined::load(DeclineReason::Other(format!(
                "lab self-check plant: {e}"
            ))))
        }
    };
    #[cfg(feature = "lab")]
    let (lowered_program, lowered_plan) = match &planted {
        Some((p, pl)) => (p, pl),
        None => (program, &admission.plan),
    };
    #[cfg(not(feature = "lab"))]
    let (lowered_program, lowered_plan) = (program, &admission.plan);
    let queue = match gpu.lower_railgun_window(&mut ctx, lowered_program, lowered_plan) {
        Ok(q) => q,
        Err(e) => return Prepared::Declined(Declined::bucket(DeclineReason::Other(e))),
    };
    #[cfg(feature = "lab")]
    let served_plan = planted.map_or(admission.plan, |(_, pl)| pl);
    #[cfg(not(feature = "lab"))]
    let served_plan = admission.plan;
    Prepared::Ready(AdmittedProgram {
        key: key.clone(),
        plan: served_plan,
        transport: Transport::Queue {
            queue,
            images,
            grids,
        },
        grant: admission.grant,
        ledger: admission.ledger,
        program: program.clone(),
        attempted: None,
        attach: admission.attach,
    })
}

/// The Halo half of [`prepare_owned`], after the strict admission: lease every program resource (the whole HIP
/// allocation it binds, with its registry generation) and lower the program through the I2 Halo window owner
/// (`prepare_halo_pm_window`: the owner plans it again under the same strict table, checks the stream against
/// an independent schedule and retains the unmodified IB). No doorbell is rung and nothing is staged: every
/// failure is a typed decline of the whole token.
fn prepare_halo(
    gpu: &mut Gpu,
    key: &DecodeStepKey,
    program: &KernelProgram,
    admission: Admission,
) -> Prepared {
    let live: BTreeMap<u64, LiveAllocation> = registry::live_allocations()
        .into_iter()
        .map(|a| (a.base as u64, a))
        .collect();
    let mut bound_program = program.clone();
    let mut leases = Vec::with_capacity(program.resources.len());
    let mut generations = Vec::with_capacity(program.resources.len());
    for (i, bound) in bound_program.resources.iter_mut().enumerate() {
        let probe = match gpu.railgun_probe_allocation(bound.base) {
            Ok(p) => p,
            Err(e) => {
                return Prepared::Declined(Declined::load(DeclineReason::Other(format!(
                    "resource {i}: allocation probe: {e}"
                ))))
            }
        };
        if probe.base != bound.base || probe.bytes < bound.bytes {
            return Prepared::Declined(Declined::bucket(DeclineReason::Other(format!(
                "resource {i} {:#x}+{} is not inside the whole allocation it names ({:#x}+{})",
                bound.base, bound.bytes, probe.base, probe.bytes
            ))));
        }
        let Some(entry) = live.get(&probe.base) else {
            return Prepared::Declined(Declined::load(DeclineReason::LedgerMissingEntry));
        };
        // The lease is the whole allocation: a resource hand-bound at its buffer's size (the order token)
        // is normalised to it, the base and every interior offset unchanged.
        *bound = probe;
        leases.push(HaloPmLease {
            allocation: probe,
            generation: entry.seq,
        });
        generations.push(entry.seq);
    }
    let recipe = HaloPmRecipe {
        program: bound_program,
        leases,
    };
    // SAFETY: every leased allocation is a same-device HIP allocation of the load (weights, KV state, decode
    // arena, scratch, order token), admitted just above as a ledger interval or a reached weight parent. The
    // glue retires the program (and with it this owner) before any of them is freed, and a quarantined owner
    // is retained, never dropped, so they stay live and unmoved for its life.
    let window = match unsafe { gpu.prepare_halo_pm_window(recipe) } {
        Ok(w) => w,
        Err(e) => {
            return Prepared::Declined(Declined::bucket(DeclineReason::Other(format!(
                "halo window prepare: {e}"
            ))))
        }
    };
    Prepared::Ready(AdmittedProgram {
        key: key.clone(),
        plan: admission.plan,
        transport: Transport::Halo {
            window,
            generations,
        },
        grant: admission.grant,
        ledger: admission.ledger,
        program: program.clone(),
        attempted: None,
        attach: admission.attach,
    })
}

/// Cheap per-step check: ONE integer compare of the grant's free counter
/// against the live registry counter. `true` = go. `false` = call
/// [`revalidate`] BEFORE stage; the mismatch alone never declines the step.
pub fn grant_current(ready: &AdmittedProgram) -> bool {
    ready.grant.free_count == registry::free_count()
}

/// Revalidate a stale grant before stage (at most once per free-counter
/// value, else `ReprepareDeclined`, bucket-sticky). `Ok` leaves the grant
/// current. The program and queue are unchanged: only the ledger, the weight
/// parents and the process facts are re-proved, against the load's own
/// `weights` and `state` (the owners of every weight view).
pub fn revalidate(
    gpu: &Gpu,
    weights: &Inkling2GpuWeights,
    state: &Inkling2GpuState,
    ready: &mut AdmittedProgram,
) -> Result<(), Declined> {
    revalidate_grant(
        &GpuEnv {
            gpu,
            weights,
            state,
        },
        &ready.program,
        &ready.ledger,
        &mut ready.grant,
        &mut ready.attempted,
    )
}

// ------------------------------------------------------------------ run

/// Exactly the ch-9 set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnedCounters {
    pub owned_steps: u64,
    pub g4_admitted_steps: u64,
    pub submits: u64,
    pub retired: u64,
    pub commits: u64,
    pub fallback_tokens: u64,
    pub sticky_hits: u64,
    /// Programs prepared (collected, authored, admitted, lowered, attached, vetted): one per prepare run,
    /// whether a step needed it or the load prepared it ahead.
    pub prepares: u64,
    /// Bucket switches served from the resident programs: the step's program was already prepared, so the
    /// switch did no prepare and retired nothing.
    pub resident_hits: u64,
    /// Tokens the Halo hook sent to the eager step because the step plan failed (counted once per plan
    /// error; the token also counts in `fallback_tokens`, never as an owned step).
    pub plan_declines: u64,
}

impl OwnedCounters {
    /// Clean deciding cell: the first five equal AND `fallback_tokens == 0` AND `plan_declines == 0`.
    pub fn is_clean(&self) -> bool {
        self.owned_steps == self.g4_admitted_steps
            && self.g4_admitted_steps == self.submits
            && self.submits == self.retired
            && self.retired == self.commits
            && self.fallback_tokens == 0
            && self.plan_declines == 0
    }
}

/// The first failure of a token: where it was and which step failed. No
/// health: mapping it through the ch-1 table is the hook's job (B1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailureRecord {
    pub phase: Phase,
    pub step: FailStep,
    /// `Some` only for a `wait` failure: what the queue reported (the proof
    /// is recorded, never consulted: every `wait` error is the same row).
    pub quiescence: Option<Quiescence>,
    pub reason: String,
    /// The position being run when it failed (`p`).
    pub position: u32,
}

/// Result of one admitted token.
pub enum RunOutcome {
    /// stage + submit_nowait + wait + finish_decode_step all succeeded; host
    /// cursors committed exactly once; `private_logits` holds the row.
    Committed,
    /// There is no `Declined` variant.
    Failed(FailureRecord),
}

fn failed(
    phase: Phase,
    step: FailStep,
    quiescence: Option<Quiescence>,
    reason: String,
    position: u32,
) -> RunOutcome {
    RunOutcome::Failed(FailureRecord {
        phase,
        step,
        quiescence,
        reason,
        position,
    })
}

/// A failure that needs the explicit HIP device join (stage and readback):
/// a join error replaces the step with `HipJoin`, keeping the phase.
fn joined(gpu: &Gpu, phase: Phase, step: FailStep, reason: String, p: u32) -> RunOutcome {
    match gpu.hip.device_synchronize() {
        Ok(()) => failed(phase, step, None, reason, p),
        Err(e) => failed(
            phase,
            FailStep::HipJoin,
            None,
            format!("{reason}; HIP join: {e:?}"),
            p,
        ),
    }
}

/// ONE token. Sequence (fixed): `stage_decode_input` ->
/// `WindowQueue::submit_nowait` -> `WindowQueue::wait` ->
/// `finish_decode_step`. Never retried; never followed by another transport
/// on the same `p`. Returns the phase and step of the first failure without
/// interpreting health.
///
/// `arena` is `&mut` (the type sheet says `&`): `stage_decode_input` writes
/// the arena's host record.
///
/// One defensive refusal, before anything is staged: a stale grant
/// (`!grant_current`) is `Failed { PreStage, Refusal }`. The caller is
/// contracted to revalidate first, so this fires only on a caller bug; it
/// exists because a stale grant means the program's pointers may name freed
/// memory the GPU would write.
#[allow(clippy::too_many_arguments)]
pub fn run_admitted(
    gpu: &mut Gpu,
    state: &mut Inkling2GpuState,
    ready: &mut AdmittedProgram,
    arena: &mut DecodeArena,
    weights: &Inkling2GpuWeights,
    token: u32,
    p: u32,
    private_logits: &mut Vec<f32>,
) -> RunOutcome {
    if !grant_current(ready) {
        return failed(
            Phase::PreStage,
            FailStep::Refusal,
            None,
            "grant is stale: registry free counter moved".into(),
            p,
        );
    }
    #[cfg(feature = "lab")]
    let fault = lab::take_run_fault(p);
    let (queue, images, grids) = match &mut ready.transport {
        Transport::Queue {
            queue,
            images,
            grids,
        } => (queue, &*images, &*grids),
        Transport::Halo {
            window,
            generations,
        } => {
            return run_halo(
                gpu,
                state,
                window,
                generations,
                arena,
                weights,
                token,
                p,
                private_logits,
                #[cfg(feature = "lab")]
                fault,
            )
        }
    };
    if let Err(e) = stage_decode_input(gpu, weights, arena, token, p) {
        return joined(gpu, Phase::Staged, FailStep::StageH2d, e, p);
    }
    #[cfg(feature = "lab")]
    if fault == Some(lab::RunFault::Stage) {
        return joined(
            gpu,
            Phase::Staged,
            FailStep::StageH2d,
            "lab host-fault seam: stage".into(),
            p,
        );
    }
    let nodes: Vec<NodeImage<'_>> = images
        .iter()
        .zip(grids)
        .map(|(k, g)| NodeImage {
            kernarg: k,
            grid: *g,
        })
        .collect();
    #[cfg(feature = "lab")]
    if fault == Some(lab::RunFault::Submit) {
        // The doorbell is never rung: nothing is published.
        return failed(
            Phase::Staged,
            FailStep::Submit,
            Some(Quiescence::Unknown),
            "lab host-fault seam: submit".into(),
            p,
        );
    }
    // A submit error is sound evidence this attempt never published.
    if let Err(f) = queue.submit_nowait(&nodes, &[]) {
        return failed(
            Phase::Staged,
            FailStep::Submit,
            Some(f.quiescence),
            f.message,
            p,
        );
    }
    // Any wait error is Published, whatever its Quiescence.
    if let Err(f) = queue.wait() {
        return failed(
            Phase::Published,
            FailStep::Wait,
            Some(f.quiescence),
            f.message,
            p,
        );
    }
    #[cfg(feature = "lab")]
    match fault {
        // The real wait above retired the submission; the seam then reports it as a failed wait whose
        // quiescence was proven by inactivation alone (the kept plant).
        Some(lab::RunFault::Wait) => {
            return failed(
                Phase::Published,
                FailStep::Wait,
                Some(Quiescence::Proven),
                "lab host-fault seam: wait".into(),
                p,
            );
        }
        Some(lab::RunFault::Readback) => {
            return joined(
                gpu,
                Phase::Published,
                FailStep::Readback,
                "lab host-fault seam: readback".into(),
                p,
            );
        }
        _ => {}
    }
    if let Err(e) = finish_decode_step(gpu, state, arena, p as usize, private_logits) {
        return joined(gpu, Phase::Published, FailStep::Readback, e, p);
    }
    RunOutcome::Committed
}

/// The Halo owner's closed outcome table onto the rows of the change-1 table (the controller classifies them
/// with [`crate::owned_route::classify`]). `join` is the explicit device join that follows an untouched decline
/// (the token was already staged on the stream). The owner's quiescence labels are never consulted.
///
/// * `Completed` (stage, device-wide join, checked wait, readback + commit all succeeded): `Committed`.
/// * `DeclinedUntouched` (refused before arming, after the stage): `Staged` / `Submit` (`NeedsReset`), or
///   `HipJoin` (`Quarantined`) when the join fails.
/// * `FailedRetired` (the consumer refused after the checked wait, every sync succeeded): `Published` /
///   `Readback` (`NeedsReset`).
/// * `Quarantined`: by phase, `Handoff` / `Admission` before the publish (`Staged` / `HipJoin`), `Publish`
///   (`Published` / `Wait`) and `Consumer` (`Published` / `HipJoin`), all `Quarantined`.
fn map_halo_outcome(
    outcome: HaloPmOutcome,
    p: u32,
    join: impl FnOnce() -> Result<(), String>,
) -> RunOutcome {
    match outcome {
        HaloPmOutcome::Completed(_) => RunOutcome::Committed,
        HaloPmOutcome::DeclinedUntouched { phase, reason } => {
            let reason = format!("halo window declined at {phase:?}: {reason}");
            match join() {
                Ok(()) => failed(Phase::Staged, FailStep::Submit, None, reason, p),
                Err(e) => failed(
                    Phase::Staged,
                    FailStep::HipJoin,
                    None,
                    format!("{reason}; HIP join: {e}"),
                    p,
                ),
            }
        }
        HaloPmOutcome::FailedRetired { phase, reason } => failed(
            Phase::Published,
            FailStep::Readback,
            None,
            format!("halo window consumer failed at {phase:?} after retirement: {reason}"),
            p,
        ),
        HaloPmOutcome::Quarantined(record) => {
            let (phase, step) = match record.phase {
                HaloPmPhase::Admission | HaloPmPhase::Handoff => (Phase::Staged, FailStep::HipJoin),
                HaloPmPhase::Publish => (Phase::Published, FailStep::Wait),
                HaloPmPhase::Consumer => (Phase::Published, FailStep::HipJoin),
            };
            failed(
                phase,
                step,
                None,
                format!(
                    "halo window quarantined at {:?} (completed replays {}, ib {}): {}",
                    record.phase, record.completed_replays, record.ib_sha256, record.reason
                ),
                p,
            )
        }
    }
}

/// ONE token on the Halo window owner. Sequence (fixed): the owner's pre-arm admission as a pure check (the
/// clean pre-stage refusal) -> `stage_decode_input` -> `replay_joined` (declared-stream join, device-wide HIP
/// join, publish and checked wait, then the consumer: `finish_decode_step`, the one D2H and the one commit) ->
/// the closed outcome mapped by [`map_halo_outcome`]. Never retried. A consumer error is joined (device
/// synchronize) here: a proven join is a retired failure (`FailedRetired`, `NeedsReset`), a failed join is
/// unknown quiescence (`HipSync`, `Quarantined`).
#[allow(clippy::too_many_arguments)]
fn run_halo(
    gpu: &mut Gpu,
    state: &mut Inkling2GpuState,
    window: &mut PreparedHaloPmWindow,
    generations: &[u64],
    arena: &mut DecodeArena,
    weights: &Inkling2GpuWeights,
    token: u32,
    p: u32,
    private_logits: &mut Vec<f32>,
    #[cfg(feature = "lab")] fault: Option<lab::RunFault>,
) -> RunOutcome {
    // The stage H2D is queued on the current stream and joined by the owner's handoff.
    let producers = HaloPmProducers::OnCurrentStream;
    if let Err(reason) = window.preflight(gpu, generations, producers) {
        return failed(
            Phase::PreStage,
            FailStep::Refusal,
            None,
            format!("halo window refused before stage: {reason}"),
            p,
        );
    }
    if let Err(e) = stage_decode_input(gpu, weights, arena, token, p) {
        return joined(gpu, Phase::Staged, FailStep::StageH2d, e, p);
    }
    #[cfg(feature = "lab")]
    if fault == Some(lab::RunFault::Stage) {
        return joined(
            gpu,
            Phase::Staged,
            FailStep::StageH2d,
            "lab host-fault seam: stage".into(),
            p,
        );
    }
    #[cfg(feature = "lab")]
    if fault == Some(lab::RunFault::Submit) {
        // The doorbell is never rung: nothing is published.
        return joined(
            gpu,
            Phase::Staged,
            FailStep::Submit,
            "lab host-fault seam: submit".into(),
            p,
        );
    }
    let mut consumer = |g: &mut Gpu| -> Result<(), HaloPmConsumerError> {
        #[cfg(feature = "lab")]
        match fault {
            // The real wait retired the submission: the seam then reports a failed wait (below).
            Some(lab::RunFault::Wait) => return Ok(()),
            Some(lab::RunFault::Readback) => {
                return Err(match g.hip.device_synchronize() {
                    Ok(()) => HaloPmConsumerError::Refused("lab host-fault seam: readback".into()),
                    Err(e) => HaloPmConsumerError::HipSync(format!(
                        "lab host-fault seam: readback; HIP join: {e:?}"
                    )),
                });
            }
            _ => {}
        }
        finish_decode_step(g, state, arena, p as usize, private_logits).map_err(|e| {
            match g.hip.device_synchronize() {
                Ok(()) => HaloPmConsumerError::Refused(e),
                Err(j) => HaloPmConsumerError::HipSync(format!("{e}; HIP join: {j:?}")),
            }
        })
    };
    // SAFETY: the prepare contract holds: every leased allocation is live and unmoved (the grant is current:
    // `run_admitted` checked it, and the controller revalidated a stale one before this call), nothing else
    // touches them while the owner replays (one queue owns the mutable state), and a quarantined outcome
    // leaves the owner retained by the controller.
    let outcome = unsafe { window.replay_joined(gpu, generations, producers, &mut consumer) };
    #[cfg(feature = "lab")]
    if fault == Some(lab::RunFault::Wait) && matches!(outcome, HaloPmOutcome::Completed(_)) {
        return failed(
            Phase::Published,
            FailStep::Wait,
            Some(Quiescence::Proven),
            "lab host-fault seam: wait".into(),
            p,
        );
    }
    map_halo_outcome(outcome, p, || {
        gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))
    })
}

/// Whether a G4 attach refusal is the table not authenticating or the live stack not being the probe stack
/// (the load-wide drift class), as opposed to a domain or trace refusal of one program.
fn is_table_or_stack_drift(e: &str) -> bool {
    e.starts_with("G4 table")
        || e.starts_with("G4 signature")
        || e.starts_with("allowed_signers")
        || e.starts_with("not an SSHSIG")
        || e.starts_with("invocation ")
        || e.starts_with("pinned G4 table backs")
        || e.starts_with("live G4 host identity")
        || e.contains("live stack is not the G4 probe stack")
        || e.contains("is not pinned")
}

/// Lab-only fault seams of the owned route (default empty, process-wide, set by the hardware tests only): the
/// gate-7 negatives that need a forced condition. Every seam acts on the REAL code path: a forced arch name, a
/// tampered or unpinned table fed to the real `railgun::g4::authenticate`, one forced field of the live stack
/// handed to the real `railgun::g4::plan_with_pinned_g4`, and (mechanism (c)) a host fault at one step of one
/// admitted token. Nothing here can be set without the `lab` feature.
#[cfg(feature = "lab")]
pub mod lab {
    use super::*;
    use railgun::g4::{authenticate, plan_with_pinned_g4, G4HostIdentity, G4_GFX1100_SHA256};
    use std::sync::Mutex;

    const TABLE: &[u8] =
        include_bytes!("../../railgun/receipts/g4/gfx1100/cache-table.gfx1100.json");
    const SIG: &str =
        include_str!("../../railgun/receipts/g4/gfx1100/cache-table.gfx1100.json.sig");
    const SIGNERS: &str = include_str!("../../railgun/receipts/g4/gfx1100/allowed_signers");
    const INVOCATIONS: &[&[u8]] = &[
        include_bytes!("../../railgun/receipts/g4/gfx1100/invocations/q-raw_vmem.raw_vmem.json"),
        include_bytes!(
            "../../railgun/receipts/g4/gfx1100/invocations/q-raw_smem-inter.raw_smem.json"
        ),
        include_bytes!(
            "../../railgun/receipts/g4/gfx1100/invocations/q-raw_smem-vmem.raw_smem.json"
        ),
        include_bytes!("../../railgun/receipts/g4/gfx1100/invocations/q-war-waw-pw.war.json"),
        include_bytes!("../../railgun/receipts/g4/gfx1100/invocations/q-war-waw-pw.waw.json"),
        include_bytes!(
            "../../railgun/receipts/g4/gfx1100/invocations/q-war-waw-pw.war_pre_writer.json"
        ),
    ];

    /// One live-stack field forced before the real comparison.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum StackField {
        Kernel,
        RocmVersion,
        KfdUniqueId,
    }

    /// An admission-time forced condition.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum AdmitFault {
        /// The arch name the qualification is asked about.
        Arch(String),
        /// One byte of the pinned table flipped, then the real `authenticate`.
        TamperedTable,
        /// The intact table against a pin that is not its digest, then the real `authenticate`.
        UnpinnedTable,
        /// One field of the live stack altered, then the real `plan_with_pinned_g4`.
        StackDrift(StackField),
    }

    /// The step of one admitted token a host fault is injected at (mechanism (c)).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RunFault {
        /// After the real stage H2D.
        Stage,
        /// Instead of `submit_nowait`: the doorbell is never rung.
        Submit,
        /// After the real `submit_nowait` and `wait` retired it: reported as a failed wait (quiescence
        /// `Proven` by inactivation alone).
        Wait,
        /// After the real wait, instead of the readback + commit.
        Readback,
    }

    /// The admitted set of the owned route a lab run narrows (production: both KV codecs, every bucket whose
    /// census is approved). `None` fields admit everything.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct AdmittedSet {
        /// `Some(f16)`: only this codec is admitted (`UnadmittedCodec` otherwise).
        pub codec_f16_only: Option<bool>,
        /// `Some(list)`: only these `(lo, hi)` buckets are admitted (`UnadmittedBucket` otherwise).
        pub buckets: Option<Vec<(u32, u32)>>,
    }

    #[derive(Default)]
    struct Seams {
        admit: Option<AdmitFault>,
        run: Option<(RunFault, u32)>,
        admitted: AdmittedSet,
        prepare_error: bool,
        selfcheck_plant: Option<SelfCheckPlant>,
        run_suspended: bool,
    }

    static SEAMS: Mutex<Seams> = Mutex::new(Seams {
        admit: None,
        run: None,
        admitted: AdmittedSet {
            codec_f16_only: None,
            buckets: None,
        },
        prepare_error: false,
        selfcheck_plant: None,
        run_suspended: false,
    });

    fn seams() -> std::sync::MutexGuard<'static, Seams> {
        SEAMS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Narrow the admitted set (gate-7 "unadmitted codec / bucket").
    pub fn set_admitted(a: AdmittedSet) {
        seams().admitted = a;
    }

    pub fn admitted_set() -> AdmittedSet {
        seams().admitted.clone()
    }

    /// Force the owned prepare to fail with an error (gate-7 "owned prepare error"), before any stage.
    pub fn set_prepare_error(on: bool) {
        seams().prepare_error = on;
    }

    pub fn prepare_error() -> bool {
        seams().prepare_error
    }

    /// The environment variable of the self-check fault plant (lab; read through the process snapshot, so set at
    /// launch): `acquire` (or `1`) drops every internal boundary's acquire and keeps its wait, `acquire:<j>`
    /// drops boundary `j`'s only, `all` drops waits and acquires. Unset, `0` and `off` plant nothing; any other
    /// spelling refuses the prepare (a mistyped plant must not silently leave the check unexercised).
    pub const SELFCHECK_PLANT_ENV: &str = "HIPFIRE_LAB_INKLING2_OWNED_SELFCHECK_PLANT";

    /// A relaxation of the admitted plan, planted so the K-step self-check ([`crate::owned_selfcheck`]) has a
    /// real hardware difference to find. The lowering's plan guard refuses a plan weaker than the arch table's
    /// floor, so the planted plan is lowered against a program whose declared effects are empty (the guard then
    /// derives no hazard to floor): only the emitted barriers differ from the admitted IB, never the dispatches,
    /// grids or kernargs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SelfCheckPlant {
        /// No plant (as a seam value it overrides the environment).
        Off,
        /// Every internal boundary's acquire dropped; the waits stay (the cache visibility G4 qualifies).
        DropAcquires,
        /// The acquire of internal boundary `j` only.
        DropAcquireAt(usize),
        /// Every internal boundary's wait and acquire dropped (ordering gone too: the loudest plant).
        DropWaits,
    }

    impl SelfCheckPlant {
        pub fn parse(s: &str) -> Result<Self, String> {
            match s {
                "" | "0" | "off" => Ok(Self::Off),
                "1" | "acquire" => Ok(Self::DropAcquires),
                "all" => Ok(Self::DropWaits),
                other => other
                    .strip_prefix("acquire:")
                    .and_then(|j| j.parse::<usize>().ok())
                    .map(Self::DropAcquireAt)
                    .ok_or_else(|| "expected off, acquire, acquire:<boundary> or all".to_string()),
            }
        }
    }

    /// Force (or with `None` hand back to the environment) the self-check plant of this process.
    pub fn set_selfcheck_plant(p: Option<SelfCheckPlant>) {
        seams().selfcheck_plant = p;
    }

    /// The plant in force: the seam's, else [`SELFCHECK_PLANT_ENV`]'s.
    pub fn selfcheck_plant() -> Result<SelfCheckPlant, String> {
        if let Some(p) = seams().selfcheck_plant {
            return Ok(p);
        }
        let raw = hipfire_config::developer_var(SELFCHECK_PLANT_ENV).ok();
        match raw.as_deref() {
            None => Ok(SelfCheckPlant::Off),
            Some(v) => {
                SelfCheckPlant::parse(v).map_err(|e| format!("{SELFCHECK_PLANT_ENV}={v:?}: {e}"))
            }
        }
    }

    /// The `(program, plan)` pair a lab prepare lowers in place of the admitted ones, `None` with no plant.
    pub fn planted_lowering(
        program: &KernelProgram,
        admitted: &Pm4Plan,
    ) -> Result<Option<(KernelProgram, Pm4Plan)>, String> {
        let mode = selfcheck_plant()?;
        if mode == SelfCheckPlant::Off {
            return Ok(None);
        }
        let (weak_program, weak_plan, changed) = plant_plan(program, admitted, mode)?;
        eprintln!(
            "[inkling2] LAB self-check plant {mode:?}: {changed} internal boundaries weakened in the lowered plan"
        );
        Ok(Some((weak_program, weak_plan)))
    }

    /// `admitted` with `mode` applied (no witness: it no longer is the attached plan), the effect-free copy of
    /// `program` it must be lowered against, and how many boundaries changed. `Err` when the plant would change
    /// nothing (an inert plant would make a clean check look like a pass).
    pub fn plant_plan(
        program: &KernelProgram,
        admitted: &Pm4Plan,
        mode: SelfCheckPlant,
    ) -> Result<(KernelProgram, Pm4Plan, usize), String> {
        let n = admitted.boundaries.len();
        let range = match mode {
            SelfCheckPlant::Off => return Err("no plant requested".into()),
            SelfCheckPlant::DropAcquireAt(j) if j == 0 || j >= n => {
                return Err(format!(
                    "boundary {j} is not an internal boundary of a {n}-node plan"
                ))
            }
            SelfCheckPlant::DropAcquireAt(j) => j..j + 1,
            _ => 1..n,
        };
        let mut weak = program.clone();
        for node in &mut weak.nodes {
            node.effects.clear();
        }
        let mut planted = admitted.clone();
        planted.g4_admission = None;
        let mut changed = 0usize;
        for b in &mut planted.boundaries[range] {
            let before = b.visibility;
            b.visibility.acquire = Rung::None;
            if mode == SelfCheckPlant::DropWaits {
                b.visibility.wait_idle = false;
            }
            if b.visibility != before {
                changed += 1;
            }
        }
        if changed == 0 {
            return Err(format!(
                "the admitted plan has no boundary the {mode:?} plant weakens"
            ));
        }
        Ok((weak, planted, changed))
    }

    /// Force (or clear) the admission-time condition.
    pub fn set_admit_fault(f: Option<AdmitFault>) {
        seams().admit = f;
    }

    pub fn admit_fault() -> Option<AdmitFault> {
        seams().admit.clone()
    }

    /// Plant a one-shot host fault at `step` of the admitted token at position `pos`.
    pub fn plant_run_fault(step: RunFault, pos: u32) {
        seams().run = Some((step, pos));
    }

    /// Hold planted host faults back while the self-check runs its own steps: a fault planted for the real
    /// token at the check's first position must reach that token, not a check step.
    pub(crate) fn suspend_run_faults(on: bool) {
        seams().run_suspended = on;
    }

    /// Consume the planted fault if it is for `pos`.
    pub(super) fn take_run_fault(pos: u32) -> Option<RunFault> {
        let mut s = seams();
        if s.run_suspended {
            return None;
        }
        match s.run {
            Some((f, at)) if at == pos => {
                s.run = None;
                Some(f)
            }
            _ => None,
        }
    }

    pub fn clear() {
        *seams() = Seams::default();
    }

    /// The real `authenticate` over the pinned bytes with the forced tamper / pin applied. `Err` is the real
    /// refusal.
    pub fn authenticate_forced(f: &AdmitFault) -> Result<(), String> {
        let (bytes, pin) = match f {
            AdmitFault::TamperedTable => {
                let mut b = TABLE.to_vec();
                let mid = b.len() / 2;
                b[mid] ^= 1;
                (b, G4_GFX1100_SHA256.to_owned())
            }
            AdmitFault::UnpinnedTable => (TABLE.to_vec(), "0".repeat(64)),
            _ => return Err("not a table fault".into()),
        };
        authenticate(&bytes, &pin, SIG, SIGNERS, INVOCATIONS).map(|_| ())
    }

    /// `Some` when the fault replaces the pinned planning path (`None`: nothing forced for it).
    #[allow(clippy::type_complexity)]
    pub fn plan_g4_with_fault(
        gpu: &Gpu,
        program: &KernelProgram,
        backing: &dyn Fn(&Binding) -> G4Backing,
        f: &AdmitFault,
    ) -> Option<Result<(Pm4Plan, Result<G4Attach, String>), String>> {
        let table = match CacheTable::for_arch(&program.arch) {
            Some(t) => t,
            None => return Some(Err(format!("no cache table for {}", program.arch))),
        };
        match f {
            AdmitFault::Arch(_) => None,
            AdmitFault::TamperedTable | AdmitFault::UnpinnedTable => {
                let strict = plan(program, &table, RowPolicy::UnreceiptedSystem);
                match authenticate_forced(f) {
                    Err(e) => Some(Ok((strict, Err(e)))),
                    Ok(()) => panic!("lab seam: a tampered or unpinned G4 table authenticated"),
                }
            }
            AdmitFault::StackDrift(field) => {
                let host = gpu
                    .railgun_device_pci_address()
                    .and_then(|bus| G4HostIdentity::read_live(&gpu.arch, &bus));
                let mut host = match host {
                    Ok(h) => h,
                    Err(e) => return Some(Err(format!("live G4 host identity: {e}"))),
                };
                match field {
                    StackField::Kernel => host.kernel.push_str("-forced-drift"),
                    StackField::RocmVersion => host.rocm_version.push_str("-forced-drift"),
                    StackField::KfdUniqueId => host.kfd_unique_id.push_str("0"),
                }
                Some(Ok(plan_with_pinned_g4(program, &table, &host, backing)))
            }
        }
    }
}

// ----------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use railgun::kernel::{Arg, KernelNode};
    use railgun::kernel::{Lowering, MemClass, ReadCache, RegionEffect};
    use railgun::ResourceId;
    use std::cell::{Cell, RefCell};

    const BASE: u64 = 0x1_0000_0000;
    const SIZE: u64 = 0x10_0000;

    fn node(symbol: &str, effects: Vec<(u32, MemClass)>) -> KernelNode {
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
            effects: effects
                .into_iter()
                .enumerate()
                .map(|(i, (r, c))| RegionEffect {
                    arg_offset: 8 * i as u32,
                    resource: ResourceId(r),
                    classes: vec![c],
                })
                .collect(),
            atomic_ops: Vec::new(),
            read_cache: ReadCache::NotRead,
            lowering: Lowering::Pm4,
            indexed: None,
            table: None,
            guard: None,
            arena: None,
        }
    }

    /// The slice-0b shape in miniature: node 0 writes r0, node 1 reads r0 and
    /// writes r1 (a RAW edge), so both resources are mutable hazards.
    fn fixture() -> KernelProgram {
        KernelProgram {
            arch: "gfx1100".into(),
            resources: vec![
                Binding {
                    base: BASE,
                    bytes: SIZE,
                },
                Binding {
                    base: BASE + SIZE,
                    bytes: SIZE,
                },
            ],
            words: Vec::new(),
            nodes: vec![
                node("w", vec![(0, MemClass::VmemStore)]),
                node(
                    "rw",
                    vec![(0, MemClass::VmemLoad), (1, MemClass::VmemStore)],
                ),
            ],
            conditionals: Vec::new(),
            kinds: Default::default(),
            groups: Vec::new(),
        }
    }

    struct Mock {
        enabled: bool,
        gfx1100: bool,
        devices: Result<i32, String>,
        live: RefCell<Vec<LiveAllocation>>,
        probes: RefCell<BTreeMap<u64, Binding>>,
        free: Cell<u64>,
        attach: RefCell<Result<(Pm4Plan, Result<G4Attach, String>), String>>,
        planned: Cell<u32>,
        inventory: RefCell<WeightInventory>,
        /// The device is exact gfx1151 (Halo): its owned arch is gfx1151 whatever `gfx1100` says.
        halo: bool,
        /// The device is exact gfx1201 (R9700): its owned arch is gfx1201 whatever `gfx1100` says.
        r9: bool,
    }

    fn alloc(base: u64, bytes: u64, kind: AllocationKind, seq: u64) -> LiveAllocation {
        LiveAllocation {
            base: base as usize,
            bytes: bytes as usize,
            kind,
            role: AllocationRole::State,
            seq,
        }
    }

    fn attach_ok(rows: usize, domain: usize) -> Result<G4Attach, String> {
        Ok(G4Attach {
            table_sha256: String::new(),
            signer: String::new(),
            rows,
            host: Default::default(),
            evidence: Vec::new(),
            rung_dwords: Default::default(),
            domain_resources: domain,
            authority: railgun::g4::AttachAuthority::ExactOrigin,
            parity: None,
        })
    }

    fn strict_plan(p: &KernelProgram) -> Pm4Plan {
        plan(
            p,
            &CacheTable::for_arch("gfx1100").unwrap(),
            RowPolicy::UnreceiptedSystem,
        )
    }

    fn mock() -> Mock {
        let prog = fixture();
        Mock {
            enabled: true,
            gfx1100: true,
            devices: Ok(1),
            live: RefCell::new(vec![
                alloc(BASE, SIZE, AllocationKind::Malloc, 7),
                alloc(BASE + SIZE, SIZE, AllocationKind::Malloc, 8),
            ]),
            probes: RefCell::new(BTreeMap::from([
                (
                    BASE,
                    Binding {
                        base: BASE,
                        bytes: SIZE,
                    },
                ),
                (
                    BASE + SIZE,
                    Binding {
                        base: BASE + SIZE,
                        bytes: SIZE,
                    },
                ),
            ])),
            free: Cell::new(3),
            attach: RefCell::new(Ok((strict_plan(&prog), attach_ok(4, 2)))),
            planned: Cell::new(0),
            inventory: RefCell::new(WeightInventory::default()),
            halo: false,
            r9: false,
        }
    }

    impl AdmitEnv for Mock {
        fn registry_enabled(&self) -> bool {
            self.enabled
        }
        fn device_count(&self) -> Result<i32, String> {
            self.devices.clone()
        }
        fn device_ordinal(&self) -> i32 {
            0
        }
        fn is_gfx1100(&self) -> bool {
            self.gfx1100
        }
        fn owned_arch(&self) -> Option<OwnedArch> {
            if self.halo {
                Some(OwnedArch::Gfx1151)
            } else if self.r9 {
                Some(OwnedArch::Gfx1201)
            } else {
                self.gfx1100.then_some(OwnedArch::Gfx1100)
            }
        }
        fn live(&self) -> Vec<LiveAllocation> {
            self.live.borrow().clone()
        }
        fn free_count(&self) -> u64 {
            self.free.get()
        }
        fn probe(&self, addr: u64) -> Result<Binding, String> {
            self.probes
                .borrow()
                .get(&addr)
                .copied()
                .ok_or_else(|| format!("no allocation at {addr:#x}"))
        }
        fn weight_inventory(&self) -> WeightInventory {
            self.inventory.borrow().clone()
        }
        fn plan_g4(
            &self,
            _program: &KernelProgram,
            backing: &dyn Fn(&Binding) -> G4Backing,
        ) -> Result<(Pm4Plan, Result<G4Attach, String>), String> {
            self.planned.set(self.planned.get() + 1);
            // The real planner asks `backing` of every hazard resource.
            for b in &fixture().resources {
                assert_eq!(backing(b), G4Backing::HipMallocDeviceLocal);
            }
            self.attach.borrow().clone()
        }
    }

    /// Real-shaped owners: a K plane for r0, the decode arena slab holding r1.
    fn owners() -> Vec<(u64, OwnerRole)> {
        vec![
            (BASE, OwnerRole::KCache { visit: 3, head: 1 }),
            (BASE + SIZE, OwnerRole::ArenaSlab),
        ]
    }

    fn declined(m: &Mock) -> Declined {
        admit(m, &fixture(), &owners()).expect_err("must decline")
    }

    #[test]
    fn admit_accepts_the_fixture_and_records_generations() {
        let m = mock();
        let a = admit(&m, &fixture(), &owners()).expect("admitted");
        assert_eq!(a.ledger.len(), 2);
        assert!(a
            .ledger
            .iter()
            .all(|e| e.kind == AllocationKind::Malloc && e.mutable));
        assert_eq!(
            a.grant.generations,
            vec![(AllocationRole::State, 7), (AllocationRole::State, 8)]
        );
        assert_eq!(a.grant.free_count, 3);
        assert_eq!(m.planned.get(), 1);
    }

    #[test]
    fn admit_declines_missing_registry_entry() {
        let m = mock();
        m.live.borrow_mut().remove(1);
        assert_eq!(
            declined(&m),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::LedgerMissingEntry
            }
        );
        assert_eq!(m.planned.get(), 0, "no plan, hence no stage");
        let m = Mock {
            enabled: false,
            ..mock()
        };
        assert_eq!(declined(&m).reason, DeclineReason::RegistryNotEnabled);
    }

    #[test]
    fn admit_declines_wrong_kind() {
        for kind in [
            AllocationKind::Signal,
            AllocationKind::FineGrained,
            AllocationKind::VmmChunk,
        ] {
            let m = mock();
            m.live.borrow_mut()[0].kind = kind;
            assert_eq!(declined(&m).reason, DeclineReason::LedgerWrongKind(kind));
            assert_eq!(m.planned.get(), 0);
        }
    }

    #[test]
    fn admit_declines_short_range() {
        let m = mock();
        // The registry entry is shorter than the allocation the probe reports.
        m.live.borrow_mut()[0].bytes = (SIZE / 2) as usize;
        assert_eq!(declined(&m).reason, DeclineReason::LedgerShortRange);
        // The interval runs past the probed allocation.
        let m = mock();
        m.probes.borrow_mut().insert(
            BASE,
            Binding {
                base: BASE,
                bytes: SIZE / 2,
            },
        );
        m.live.borrow_mut()[0].bytes = (SIZE / 2) as usize;
        assert_eq!(declined(&m).reason, DeclineReason::LedgerShortRange);
        assert_eq!(m.planned.get(), 0);
    }

    #[test]
    fn admit_declines_stale_generation() {
        let m = mock();
        let a = admit(&m, &fixture(), &owners()).expect("admitted");
        // The allocation at the same base was freed and re-made: newer seq.
        m.live.borrow_mut()[0].seq = 99;
        m.free.set(4);
        let (mut grant, mut attempted) = (a.grant.clone(), None);
        let d = revalidate_grant(&m, &fixture(), &a.ledger, &mut grant, &mut attempted)
            .expect_err("stale");
        assert_eq!(d.reason, DeclineReason::LedgerStaleGeneration);
        assert_eq!(grant.free_count, 3, "a declined grant is not renewed");
    }

    #[test]
    fn admit_declines_two_bound_devices() {
        let m = Mock {
            devices: Ok(2),
            ..mock()
        };
        assert_eq!(
            declined(&m),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::MultipleHipDevices
            }
        );
        assert_eq!(m.planned.get(), 0);
        let m = Mock {
            gfx1100: false,
            ..mock()
        };
        assert_eq!(declined(&m).reason, DeclineReason::NotQualifiedDevice);
    }

    #[test]
    fn admit_declines_partial_attach() {
        let prog = fixture();
        for (rows, domain) in [(3, 2), (4, 1)] {
            let m = mock();
            *m.attach.borrow_mut() = Ok((strict_plan(&prog), attach_ok(rows, domain)));
            assert_eq!(declined(&m).reason, DeclineReason::PartialAttach);
        }
    }

    #[test]
    fn admit_declines_g4_inner_err() {
        let prog = fixture();
        let m = mock();
        *m.attach.borrow_mut() = Ok((strict_plan(&prog), Err("live stack differs".into())));
        assert_eq!(
            declined(&m).reason,
            DeclineReason::G4InnerErr("live stack differs".into())
        );
        // Outer Err is the other layer.
        let m = mock();
        *m.attach.borrow_mut() = Err("no cache table".into());
        assert_eq!(declined(&m).reason, DeclineReason::NotQualifiedDevice);
    }

    /// A [`Mock`] whose `ExactOrigin` refused and whose `RedlineParity` evaluation is scripted.
    struct WithParity {
        inner: Mock,
        parity: Result<(Pm4Plan, Result<G4Attach, ParityRefusal>), String>,
    }

    impl AdmitEnv for WithParity {
        fn registry_enabled(&self) -> bool {
            self.inner.registry_enabled()
        }
        fn device_count(&self) -> Result<i32, String> {
            self.inner.device_count()
        }
        fn device_ordinal(&self) -> i32 {
            self.inner.device_ordinal()
        }
        fn is_gfx1100(&self) -> bool {
            self.inner.is_gfx1100()
        }
        fn owned_arch(&self) -> Option<OwnedArch> {
            self.inner.owned_arch()
        }
        fn live(&self) -> Vec<LiveAllocation> {
            self.inner.live()
        }
        fn free_count(&self) -> u64 {
            self.inner.free_count()
        }
        fn probe(&self, addr: u64) -> Result<Binding, String> {
            self.inner.probe(addr)
        }
        fn weight_inventory(&self) -> WeightInventory {
            self.inner.weight_inventory()
        }
        fn plan_g4(
            &self,
            program: &KernelProgram,
            backing: &dyn Fn(&Binding) -> G4Backing,
        ) -> Result<(Pm4Plan, Result<G4Attach, String>), String> {
            self.inner.plan_g4(program, backing)
        }
        fn plan_g4_parity(
            &self,
            _program: &KernelProgram,
            _backing: &dyn Fn(&Binding) -> G4Backing,
        ) -> Result<(Pm4Plan, Result<G4Attach, ParityRefusal>), String> {
            self.parity.clone()
        }
    }

    fn origin_refused_mock() -> Mock {
        let m = mock();
        *m.attach.borrow_mut() = Ok((
            strict_plan(&fixture()),
            Err("live stack is not the G4 probe stack: kernel: host a, table b".into()),
        ));
        m
    }

    #[test]
    fn admit_evaluates_redline_parity_only_after_exact_origin_refuses_and_scopes_its_refusals() {
        let prog = fixture();
        let parity_attach = |rows, domain| {
            let mut a = attach_ok(rows, domain).unwrap();
            a.authority = railgun::g4::AttachAuthority::RedlineParity;
            a
        };
        // ExactOrigin attaches: the parity evaluation is never consulted (it would refuse).
        let env = WithParity {
            inner: mock(),
            parity: Ok((
                strict_plan(&prog),
                Err(ParityRefusal {
                    scope: ParityScope::Load,
                    reason: "must not be asked".into(),
                }),
            )),
        };
        assert!(admit(&env, &prog, &owners()).is_ok());
        // ExactOrigin refused, parity attaches: admitted.
        let env = WithParity {
            inner: origin_refused_mock(),
            parity: Ok((strict_plan(&prog), Ok(parity_attach(4, 2)))),
        };
        assert!(admit(&env, &prog, &owners()).is_ok());
        // A parity attach is held to the same row and resource counts.
        let env = WithParity {
            inner: origin_refused_mock(),
            parity: Ok((strict_plan(&prog), Ok(parity_attach(3, 2)))),
        };
        assert_eq!(
            admit(&env, &prog, &owners()).unwrap_err().reason,
            DeclineReason::PartialAttach
        );
        // A load-scoped parity refusal is load-sticky and names the authority.
        let refusal = |scope| ParityRefusal {
            scope,
            reason: "class pci_device: host \"0x1\", pinned \"0x2\"".into(),
        };
        let env = WithParity {
            inner: origin_refused_mock(),
            parity: Ok((strict_plan(&prog), Err(refusal(ParityScope::Load)))),
        };
        let d = admit(&env, &prog, &owners()).unwrap_err();
        assert_eq!(d.scope, DeclineScope::LoadSticky);
        assert!(
            matches!(&d.reason, DeclineReason::Other(s) if s.starts_with("RedlineParity refused: class pci_device"))
        );
        // A bucket-scoped one is bucket-sticky.
        let env = WithParity {
            inner: origin_refused_mock(),
            parity: Ok((strict_plan(&prog), Err(refusal(ParityScope::Bucket)))),
        };
        let d = admit(&env, &prog, &owners()).unwrap_err();
        assert_eq!(d.scope, DeclineScope::BucketSticky);
        assert!(
            matches!(&d.reason, DeclineReason::G4InnerErr(s) if s.starts_with("RedlineParity refused:"))
        );
        // An env that cannot evaluate parity leaves the ExactOrigin refusal: stack drift, load-sticky.
        let env = WithParity {
            inner: origin_refused_mock(),
            parity: Err("no host".into()),
        };
        assert_eq!(
            admit(&env, &prog, &owners()).unwrap_err().reason,
            DeclineReason::TableDrift
        );
    }

    #[test]
    fn grant_revalidates_on_free_count_change() {
        let m = mock();
        let a = admit(&m, &fixture(), &owners()).expect("admitted");
        let (mut grant, mut attempted) = (a.grant.clone(), None);
        // Unchanged counter: one integer compare, nothing to do.
        revalidate_grant(&m, &fixture(), &a.ledger, &mut grant, &mut attempted).unwrap();
        assert_eq!(attempted, None);
        // A free elsewhere: revalidate, not decline.
        m.free.set(4);
        revalidate_grant(&m, &fixture(), &a.ledger, &mut grant, &mut attempted).unwrap();
        assert_eq!(grant.free_count, 4);
        assert_eq!(grant.revalidations, 1);
        // The next change is a new value: allowed again.
        m.free.set(5);
        revalidate_grant(&m, &fixture(), &a.ledger, &mut grant, &mut attempted).unwrap();
        assert_eq!(grant.free_count, 5);
        // A failed attempt at 6, then a second attempt at the SAME value.
        m.free.set(6);
        m.live.borrow_mut().remove(0);
        let first = revalidate_grant(&m, &fixture(), &a.ledger, &mut grant, &mut attempted)
            .expect_err("entry gone");
        assert_eq!(first.reason, DeclineReason::LedgerMissingEntry);
        let second = revalidate_grant(&m, &fixture(), &a.ledger, &mut grant, &mut attempted)
            .expect_err("second at the same value");
        assert_eq!(
            second,
            Declined {
                scope: DeclineScope::BucketSticky,
                reason: DeclineReason::ReprepareDeclined
            }
        );
    }

    // ---------------------------------------------- weight provenance fixtures
    //
    // r0, r1: mutable hazards (the fixture's K plane and arena). r2: a weight slab read directly. r3: a
    // standalone pointer table whose entries name a tensor in slab 1 and one in slab 2 (a pointee parent the
    // program never names as a resource).

    const SLAB1: u64 = 0x2_0000_0000;
    const SLAB2: u64 = 0x3_0000_0000;
    const SLAB_BYTES: u64 = 0x40_0000;
    const TABLE: u64 = 0x4_0000_0000;
    const TABLE_BYTES: u64 = 1024;

    fn prov_program(writes_slab: bool) -> KernelProgram {
        let mut p = fixture();
        p.resources.push(Binding {
            base: SLAB1,
            bytes: SLAB_BYTES,
        });
        p.resources.push(Binding {
            base: TABLE,
            bytes: TABLE_BYTES,
        });
        let slab_class = if writes_slab {
            MemClass::VmemStore
        } else {
            MemClass::VmemLoad
        };
        p.nodes = vec![
            node(
                "w",
                vec![
                    (0, MemClass::VmemStore),
                    (2, MemClass::VmemLoad),
                    (3, MemClass::VmemLoad),
                ],
            ),
            node(
                "rw",
                vec![
                    (0, MemClass::VmemLoad),
                    (1, MemClass::VmemStore),
                    (2, slab_class),
                ],
            ),
        ];
        p
    }

    fn weights_alloc(base: u64, bytes: u64, seq: u64) -> LiveAllocation {
        LiveAllocation {
            base: base as usize,
            bytes: bytes as usize,
            kind: AllocationKind::Malloc,
            role: AllocationRole::Weights,
            seq,
        }
    }

    fn slab_owner(slab: u64, at: u64, len: u64) -> WeightOwner {
        WeightOwner {
            start: slab + at,
            len,
            parent: Ok(Some((slab, SLAB_BYTES))),
        }
    }

    fn prov_mock() -> Mock {
        let m = mock();
        for (base, bytes, seq) in [
            (SLAB1, SLAB_BYTES, 1),
            (SLAB2, SLAB_BYTES, 2),
            (TABLE, TABLE_BYTES, 3),
        ] {
            m.live.borrow_mut().push(weights_alloc(base, bytes, seq));
            m.probes.borrow_mut().insert(base, Binding { base, bytes });
        }
        *m.inventory.borrow_mut() = WeightInventory {
            owners: vec![
                slab_owner(SLAB1, 0x1000, 0x1000),
                slab_owner(SLAB2, 0x1000, 0x1000),
                WeightOwner {
                    start: TABLE,
                    len: TABLE_BYTES,
                    parent: Ok(None),
                },
            ],
            tables: vec![WeightTable {
                root: 2,
                targets: vec![0, 1],
            }],
        };
        m
    }

    fn prov_admit(m: &Mock) -> Result<Admission, Declined> {
        admit(m, &prov_program(false), &owners())
    }

    fn expect_load(d: Declined, reason: DeclineReason) {
        assert_eq!(
            d,
            Declined {
                scope: DeclineScope::LoadSticky,
                reason
            }
        );
    }

    #[test]
    fn admit_records_every_reached_weight_parent() {
        let m = prov_mock();
        let a = prov_admit(&m).expect("clean control");
        let parent = |base, seq, slab| WeightParent {
            base,
            bytes: if base == TABLE {
                TABLE_BYTES
            } else {
                SLAB_BYTES
            },
            kind: AllocationKind::Malloc,
            role: AllocationRole::Weights,
            seq,
            slab,
        };
        // The direct read-only slab, the pointee parent only the table names, and the standalone table.
        assert_eq!(
            a.grant.weight_parents,
            vec![
                parent(SLAB1, 1, true),
                parent(SLAB2, 2, true),
                parent(TABLE, 3, false)
            ]
        );
        // The same program with an empty inventory (no weight owners) reaches the read-only resources only.
        let m = prov_mock();
        m.inventory.borrow_mut().tables.clear();
        let a = prov_admit(&m).expect("no table");
        assert_eq!(a.grant.weight_parents.len(), 2);
    }

    #[test]
    fn admit_declines_a_hazard_resource_on_a_weight_slab() {
        // Control: the same shape reading the slab is admitted.
        let m = prov_mock();
        prov_admit(&m).expect("clean control");
        let d = admit(&m, &prov_program(true), &owners()).expect_err("a writer on a slab");
        expect_load(d, DeclineReason::HazardOnWeightSlab);
        assert_eq!(m.planned.get(), 1, "only the control planned");
        // A hazard that overlaps the slab by one byte only is refused too.
        let m = prov_mock();
        let mut p = prov_program(false);
        p.resources[1] = Binding {
            base: SLAB1 - 0x100,
            bytes: 0x101,
        };
        expect_load(
            admit(&m, &p, &owners()).expect_err("overlap by one byte"),
            DeclineReason::HazardOnWeightSlab,
        );
    }

    #[test]
    fn admit_declines_a_weight_slab_that_is_not_sealed() {
        for why in ["slab is open", "range is a reused hole", "slab is retired"] {
            let m = prov_mock();
            prov_admit(&m).expect("clean control");
            m.inventory.borrow_mut().owners[1].parent = Err(why.into());
            match prov_admit(&m).expect_err("refused") {
                Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::WeightProvenance(e),
                } => assert!(e.contains(why), "{e}"),
                other => panic!("{other:?}"),
            }
        }
        // A view that is not inside the slab it names.
        let m = prov_mock();
        m.inventory.borrow_mut().owners[0].len = SLAB_BYTES;
        assert!(matches!(
            prov_admit(&m).expect_err("outside"),
            Declined {
                reason: DeclineReason::WeightProvenance(_),
                ..
            }
        ));
    }

    #[test]
    fn admit_declines_a_pointer_table_that_is_a_slab_view() {
        let m = prov_mock();
        prov_admit(&m).expect("clean control");
        m.inventory.borrow_mut().owners[2].parent = Ok(Some((TABLE, TABLE_BYTES)));
        assert!(matches!(
            prov_admit(&m).expect_err("a slab-view table"),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::WeightProvenance(_)
            }
        ));
    }

    #[test]
    fn admit_declines_a_target_parent_missing_from_the_registry() {
        // Slab 2 is reached only through the table. Registry entry absent (the registry was off when the
        // weights were uploaded): load-sticky.
        let m = prov_mock();
        prov_admit(&m).expect("clean control");
        m.live.borrow_mut().retain(|a| a.base as u64 != SLAB2);
        expect_load(
            prov_admit(&m).expect_err("missing"),
            DeclineReason::LedgerMissingEntry,
        );
        assert_eq!(m.planned.get(), 1, "only the control planned");
    }

    #[test]
    fn admit_declines_a_target_parent_of_the_wrong_kind() {
        for kind in [
            AllocationKind::Signal,
            AllocationKind::FineGrained,
            AllocationKind::VmmChunk,
        ] {
            let m = prov_mock();
            prov_admit(&m).expect("clean control");
            m.live
                .borrow_mut()
                .iter_mut()
                .find(|a| a.base as u64 == SLAB2)
                .unwrap()
                .kind = kind;
            expect_load(
                prov_admit(&m).expect_err("wrong kind"),
                DeclineReason::LedgerWrongKind(kind),
            );
        }
        // An entry shorter than the allocation the probe reports.
        let m = prov_mock();
        m.live
            .borrow_mut()
            .iter_mut()
            .find(|a| a.base as u64 == SLAB2)
            .unwrap()
            .bytes = (SLAB_BYTES / 2) as usize;
        expect_load(
            prov_admit(&m).expect_err("short"),
            DeclineReason::LedgerShortRange,
        );
    }

    #[test]
    fn grant_revalidates_after_an_unrelated_free_and_declines_a_freed_target_parent() {
        let m = prov_mock();
        let a = prov_admit(&m).expect("admitted");
        let program = prov_program(false);
        let (mut grant, mut attempted) = (a.grant.clone(), None);
        // An unrelated free: the counter moved, no recorded parent changed. Revalidates and continues.
        m.free.set(4);
        revalidate_grant(&m, &program, &a.ledger, &mut grant, &mut attempted).expect("unrelated");
        assert_eq!(grant.free_count, 4);
        // The target parent that only the table names is freed.
        m.free.set(5);
        m.live.borrow_mut().retain(|e| e.base as u64 != SLAB2);
        expect_load(
            revalidate_grant(&m, &program, &a.ledger, &mut grant, &mut attempted)
                .expect_err("freed target parent"),
            DeclineReason::LedgerMissingEntry,
        );
        assert_eq!(grant.free_count, 4, "a declined grant is not renewed");
        // The same base re-made: a newer generation.
        let m = prov_mock();
        let a = prov_admit(&m).expect("admitted");
        let (mut grant, mut attempted) = (a.grant.clone(), None);
        m.live
            .borrow_mut()
            .iter_mut()
            .find(|e| e.base as u64 == SLAB2)
            .unwrap()
            .seq = 77;
        m.free.set(4);
        expect_load(
            revalidate_grant(&m, &program, &a.ledger, &mut grant, &mut attempted)
                .expect_err("re-made"),
            DeclineReason::LedgerStaleGeneration,
        );
        // A slab that stopped being sealed (retired by a rolled-back load).
        let m = prov_mock();
        let a = prov_admit(&m).expect("admitted");
        let (mut grant, mut attempted) = (a.grant.clone(), None);
        m.inventory.borrow_mut().owners[1].parent = Err("slab is retired".into());
        m.free.set(4);
        assert!(matches!(
            revalidate_grant(&m, &program, &a.ledger, &mut grant, &mut attempted)
                .expect_err("retired"),
            Declined {
                reason: DeclineReason::WeightProvenance(_),
                ..
            }
        ));
    }

    #[test]
    fn counters_clean_cell() {
        let mut c = OwnedCounters {
            owned_steps: 2,
            g4_admitted_steps: 2,
            submits: 2,
            retired: 2,
            commits: 2,
            ..Default::default()
        };
        assert!(c.is_clean());
        c.fallback_tokens = 1;
        assert!(!c.is_clean());
        c.fallback_tokens = 0;
        c.plan_declines = 1;
        assert!(!c.is_clean(), "a plan decline is not a clean owned cell");
    }

    // ---------------------------------------------------- exact gfx1151 (Halo)

    fn halo_fixture() -> KernelProgram {
        KernelProgram {
            arch: "gfx1151".into(),
            ..fixture()
        }
    }

    fn halo_mock() -> Mock {
        Mock {
            halo: true,
            gfx1100: false,
            ..mock()
        }
    }

    fn halo_declined(m: &Mock) -> Declined {
        admit(m, &halo_fixture(), &owners()).expect_err("must decline")
    }

    fn r9_fixture() -> KernelProgram {
        KernelProgram {
            arch: "gfx1201".into(),
            ..fixture()
        }
    }

    fn r9_mock() -> Mock {
        Mock {
            r9: true,
            gfx1100: false,
            ..mock()
        }
    }

    /// gfx1201 rides the attached arm: the program is planned under the exact gfx1201 table (not the strict
    /// Halo table), the hazard resources come from that table and the attach goes through `plan_g4`.
    #[test]
    fn gfx1201_passes_the_process_gate_and_takes_the_g4_attach_arm() {
        let m = r9_mock();
        assert_eq!(admit_process(&m), Ok(0));
        assert!(!is_halo_program(&r9_fixture()));
        let a = admit(&m, &r9_fixture(), &owners()).expect("admitted");
        assert_eq!(m.planned.get(), 1, "the attach arm plans once through G4");
        assert_eq!(a.ledger.len(), 2);
        assert_eq!(
            hazard_table(&r9_fixture()).unwrap().arch,
            "gfx1201",
            "the exact gfx1201 table"
        );
    }

    #[test]
    fn gfx1201_and_the_other_owned_arches_never_cross() {
        // A gfx1100 or gfx1151 program on a gfx1201 device, and a gfx1201 program elsewhere, is not that
        // device's: load-sticky NotQualifiedDevice before any plan.
        let r9 = r9_mock();
        for program in [fixture(), halo_fixture()] {
            let d = admit(&r9, &program, &owners()).expect_err("must decline");
            assert_eq!(
                d,
                Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::NotQualifiedDevice
                }
            );
        }
        for m in [mock(), halo_mock()] {
            let d = admit(&m, &r9_fixture(), &owners()).expect_err("must decline");
            assert_eq!(d.reason, DeclineReason::NotQualifiedDevice);
        }
        assert_eq!(r9.planned.get(), 0);
    }

    /// The exact-gfx1201 fixture whose second node is the head site (`mq_rotate_x`), with an attached plan whose
    /// boundary there is `WaitIdle + InterNode` (what the planner derives on the real effects).
    fn r9_head_mock() -> (Mock, KernelProgram) {
        use railgun::plan::{Rung, Visibility};
        let mut p = r9_fixture();
        p.nodes[1].symbol = "mq_rotate_x".into();
        let mut attached = plan(
            &p,
            &CacheTable::for_arch("gfx1201").unwrap(),
            RowPolicy::TierD,
        );
        attached.boundaries[1].visibility = Visibility {
            wait_idle: true,
            acquire: Rung::InterNode,
            pre_writer: true,
        };
        let m = r9_mock();
        *m.attach.borrow_mut() = Ok((attached, attach_ok(4, 2)));
        (m, p)
    }

    /// The served plan of the exact-gfx1201 route carries Redline's name-keyed pre-dispatch System at the head
    /// site, and only there; the obligation check refuses a downgraded plan; node 0 and a body without a head
    /// symbol are untouched.
    #[test]
    fn gfx1201_serves_the_head_obligation_system_and_nothing_else_changes() {
        use railgun::plan::{Rung, Visibility};
        let (m, p) = r9_head_mock();
        let a = admit(&m, &p, &owners()).expect("admitted");
        let c = served_plan_census(&a.plan);
        assert_eq!(c.system_positions, vec![1], "System at the head site");
        assert_eq!((c.inter_node, c.other, c.internal), (0, 0, 1));
        assert_eq!(head_obligation_sites(&p), vec![1]);
        assert_eq!(check_head_obligation(&p, &a.plan), Ok(vec![1]));
        // A downgraded plan is refused by the check, naming the node.
        let mut down = a.plan.clone();
        down.boundaries[1].visibility = Visibility {
            wait_idle: true,
            acquire: Rung::InterNode,
            pre_writer: true,
        };
        let why = check_head_obligation(&p, &down).expect_err("downgraded head");
        assert!(
            why.contains("mq_rotate_x") && why.contains("node 1"),
            "{why}"
        );
        // A body with no head symbol is served as the attach planned it.
        let m = r9_mock();
        let planned = m.attach.borrow().clone().unwrap().0;
        let a = admit(&m, &r9_fixture(), &owners()).expect("admitted");
        assert!(head_obligation_sites(&r9_fixture()).is_empty());
        assert_eq!(
            format!("{:?}", a.plan.boundaries),
            format!("{:?}", planned.boundaries)
        );
        // The head symbol at node 0 is the entry acquire, not a boundary of the obligation.
        let mut p0 = r9_fixture();
        p0.nodes[0].symbol = "mq_rotate_x".into();
        assert!(head_obligation_sites(&p0).is_empty());
        // gfx1100 never gets the obligation (its plan is the attach's, boundary for boundary).
        let mut g = fixture();
        g.nodes[1].symbol = "mq_rotate_x".into();
        let m = mock();
        let planned = m.attach.borrow().clone().unwrap().0;
        let a = admit(&m, &g, &owners()).expect("admitted");
        assert_eq!(
            format!("{:?}", a.plan.boundaries),
            format!("{:?}", planned.boundaries)
        );
    }

    /// Fail-closed negatives of the exact-gfx1201 admission (each is a typed decline of the whole token, before
    /// any lowering or stage): missing provenance (registry off, a freed ledger interval), and the attach refusal
    /// of a profile that is not pinned (a gap boundary), which names the nodes either side of the boundary and
    /// is bucket-sticky.
    #[test]
    fn gfx1201_negatives_decline_before_lowering() {
        let (mut m, p) = r9_head_mock();
        m.enabled = false;
        expect_load(
            admit(&m, &p, &owners()).expect_err("registry off"),
            DeclineReason::RegistryNotEnabled,
        );
        let (m, p) = r9_head_mock();
        m.live.borrow_mut().clear();
        expect_load(
            admit(&m, &p, &owners()).expect_err("no ledger entry"),
            DeclineReason::LedgerMissingEntry,
        );
        // The unpinned-profile refusal of the real attach (Q8 mixed trace whose digest is not approved).
        let (m, p) = r9_head_mock();
        let refused =
            "G4 attach refused: boundary 1 is Visibility { wait_idle: false, acquire: None, \
                       pre_writer: false }, not WaitIdle + InterNode"
                .to_string();
        let strict = plan(
            &p,
            &CacheTable::for_arch("gfx1201").unwrap(),
            RowPolicy::UnreceiptedSystem,
        );
        *m.attach.borrow_mut() = Ok((strict, Err(refused)));
        let d = admit(&m, &p, &owners()).expect_err("unpinned profile");
        assert_eq!(d.scope, DeclineScope::BucketSticky);
        match d.reason {
            DeclineReason::G4InnerErr(s) => {
                assert!(s.contains("nodes 0=w -> 1=mq_rotate_x"), "{s}");
                assert!(s.contains("not WaitIdle + InterNode"), "{s}");
            }
            other => panic!("{other:?}"),
        }
        // A table or stack drift of the attach is the load's condition.
        let (m, p) = r9_head_mock();
        let strict = plan(
            &p,
            &CacheTable::for_arch("gfx1201").unwrap(),
            RowPolicy::UnreceiptedSystem,
        );
        *m.attach.borrow_mut() = Ok((
            strict,
            Err("G4 table does not authenticate to its digest".into()),
        ));
        let d = admit(&m, &p, &owners()).expect_err("table drift");
        assert_eq!(d.scope, DeclineScope::LoadSticky);
    }

    #[test]
    fn halo_admits_the_strict_unreceipted_plan_and_never_attaches_g4() {
        let m = halo_mock();
        let a = admit(&m, &halo_fixture(), &owners()).expect("admitted");
        assert_eq!(m.planned.get(), 0, "Halo never plans or attaches G4");
        assert_eq!(a.plan.policy, RowPolicy::UnreceiptedSystem);
        // The plan is the strict table's, exactly.
        let table = strict_table(OwnedArch::Gfx1151).expect("strict table");
        let strict = plan(&halo_fixture(), &table, RowPolicy::UnreceiptedSystem);
        assert_eq!(
            format!("{:?}", a.plan.boundaries),
            format!("{:?}", strict.boundaries)
        );
        assert!(a.plan.is_single_segment(2));
        // The same ledger and grant the XTX admission records.
        assert_eq!(a.ledger.len(), 2);
        assert!(a
            .ledger
            .iter()
            .all(|e| e.kind == AllocationKind::Malloc && e.mutable));
        assert_eq!(
            a.grant.generations,
            vec![(AllocationRole::State, 7), (AllocationRole::State, 8)]
        );
        assert_eq!((a.grant.free_count, a.grant.revalidations), (3, 0));
    }

    #[test]
    fn halo_declines_missing_provenance_load_sticky_before_any_plan() {
        // A registry that is not recording, an unregistered allocation and a wrong-kind one are the load's
        // condition: every bucket would refuse alike.
        let m = Mock {
            enabled: false,
            ..halo_mock()
        };
        assert_eq!(
            halo_declined(&m),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::RegistryNotEnabled
            }
        );
        let m = halo_mock();
        m.live.borrow_mut().remove(1);
        assert_eq!(
            halo_declined(&m),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::LedgerMissingEntry
            }
        );
        let m = halo_mock();
        m.live.borrow_mut()[0].kind = AllocationKind::FineGrained;
        assert_eq!(
            halo_declined(&m),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::LedgerWrongKind(AllocationKind::FineGrained)
            }
        );
        let m = Mock {
            devices: Ok(2),
            ..halo_mock()
        };
        assert_eq!(halo_declined(&m).reason, DeclineReason::MultipleHipDevices);
        assert_eq!(m.planned.get(), 0);
    }

    #[test]
    fn halo_program_is_admitted_on_exact_gfx1151_only() {
        // A gfx1100 device (and every other card) is not the Halo program's device.
        for m in [
            mock(),
            Mock {
                gfx1100: false,
                ..mock()
            },
        ] {
            assert_eq!(
                halo_declined(&m),
                Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::NotQualifiedDevice
                }
            );
            assert_eq!(m.planned.get(), 0);
        }
        // And the reverse: the gfx1100 program is not the Halo device's.
        let m = halo_mock();
        assert_eq!(declined(&m).reason, DeclineReason::NotQualifiedDevice);
        assert_eq!(m.planned.get(), 0, "no G4 plan was asked on a Halo device");
    }

    #[test]
    fn halo_strict_plan_refusal_is_a_bucket_decline() {
        let mut p = halo_fixture();
        p.nodes[0].grid = [0, 1, 1];
        let m = halo_mock();
        let d = admit(&m, &p, &owners()).expect_err("zero grid");
        assert_eq!(d.scope, DeclineScope::BucketSticky);
        assert!(
            matches!(&d.reason, DeclineReason::Other(why) if why.starts_with("gfx1151 strict plan")),
            "{d:?}"
        );
        assert_eq!(m.planned.get(), 0);
    }

    #[test]
    fn halo_grant_revalidates_under_the_strict_table_and_refuses_a_stale_generation() {
        let m = halo_mock();
        let a = admit(&m, &halo_fixture(), &owners()).expect("admitted");
        let (mut grant, mut attempted) = (a.grant.clone(), None);
        revalidate_grant(&m, &halo_fixture(), &a.ledger, &mut grant, &mut attempted).unwrap();
        assert_eq!(attempted, None, "an unchanged counter revalidates nothing");
        m.free.set(4);
        revalidate_grant(&m, &halo_fixture(), &a.ledger, &mut grant, &mut attempted).unwrap();
        assert_eq!((grant.free_count, grant.revalidations), (4, 1));
        // The same counter again: at most one revalidation per value.
        assert_eq!(attempted, Some(4));
        // A re-made allocation at the same base is stale, load-sticky.
        m.live.borrow_mut()[0].seq = 99;
        m.free.set(5);
        let d = revalidate_grant(&m, &halo_fixture(), &a.ledger, &mut grant, &mut attempted)
            .expect_err("stale");
        assert_eq!(d.reason, DeclineReason::LedgerStaleGeneration);
        // The device changing arch under the grant is not the program's device.
        let other = Mock {
            halo: false,
            gfx1100: true,
            ..halo_mock()
        };
        other.free.set(6);
        let d = revalidate_grant(
            &other,
            &halo_fixture(),
            &a.ledger,
            &mut grant,
            &mut attempted,
        )
        .expect_err("wrong arch");
        assert_eq!(d.reason, DeclineReason::NotQualifiedDevice);
    }

    /// The exact-gfx1151 Halo window-owner path is product code: `prepare_owned` hands a Halo program to
    /// `prepare_halo` (no device-free seam reaches it, so this asserts it at compile level: the function item
    /// and the `Transport::Halo` arm exist in a build without `lab`) and no build-conditional decline of a
    /// Halo program is left in this file.
    #[test]
    fn the_halo_window_owner_path_is_product_code() {
        let _prepare: fn(&mut Gpu, &DecodeStepKey, &KernelProgram, Admission) -> Prepared =
            prepare_halo;
        let _is_halo: fn(&KernelProgram) -> bool = is_halo_program;
        let _halo_arm = |t: &Transport| matches!(t, Transport::Halo { .. });
        let src = include_str!("railgun_decode.rs");
        let needle = ["needs the ", "lab build"].concat();
        let gate = [
            "cfg(not(feature = \"lab\"))",
            "\n        return Prepared::Declined",
        ]
        .concat();
        assert_eq!(
            src.matches(&needle).count(),
            0,
            "the lab-only Halo decline is gone"
        );
        assert_eq!(
            src.matches(&gate).count(),
            0,
            "no lab-gated Halo decline is left"
        );
    }

    #[test]
    fn halo_owner_outcomes_map_to_the_controllers_rows_and_none_is_retryable() {
        use crate::gpu::DecodeHealth::{NeedsReset, Quarantined};
        use rdna_compute::railgun_window::{HaloPmReceipt, HaloPmTiming, HaloQuarantineRecord};
        let quarantine = |phase| {
            HaloPmOutcome::Quarantined(HaloQuarantineRecord {
                device_key: "k".into(),
                phase,
                reason: "r".into(),
                completed_replays: 3,
                ib_sha256: "ib".into(),
            })
        };
        let row = |o: RunOutcome| match o {
            RunOutcome::Failed(f) => {
                let (_, health) = crate::owned_route::classify(f.step, f.step != FailStep::HipJoin);
                (f.phase, f.step, health)
            }
            RunOutcome::Committed => panic!("not a failure"),
        };
        let ok = || Ok(());
        assert!(matches!(
            map_halo_outcome(
                HaloPmOutcome::Completed(HaloPmReceipt {
                    replay: 1,
                    timing: HaloPmTiming::default()
                }),
                9,
                ok
            ),
            RunOutcome::Committed
        ));
        // Refused before arming, after the stage: reset (never a same-token retry); a failed join is unproven.
        let declined = || HaloPmOutcome::DeclinedUntouched {
            phase: HaloPmPhase::Admission,
            reason: "x".into(),
        };
        assert_eq!(
            row(map_halo_outcome(declined(), 9, ok)),
            (Phase::Staged, FailStep::Submit, NeedsReset)
        );
        assert_eq!(
            row(map_halo_outcome(declined(), 9, || Err("sync".into()))),
            (Phase::Staged, FailStep::HipJoin, Quarantined)
        );
        // A consumer refusal after the checked wait, every sync proven: retired, reset.
        assert_eq!(
            row(map_halo_outcome(
                HaloPmOutcome::FailedRetired {
                    phase: HaloPmPhase::Consumer,
                    reason: "readback".into()
                },
                9,
                ok
            )),
            (Phase::Published, FailStep::Readback, NeedsReset)
        );
        // Everything the owner quarantines is quarantined, by phase.
        for (phase, want) in [
            (HaloPmPhase::Admission, (Phase::Staged, FailStep::HipJoin)),
            (HaloPmPhase::Handoff, (Phase::Staged, FailStep::HipJoin)),
            (HaloPmPhase::Publish, (Phase::Published, FailStep::Wait)),
            (HaloPmPhase::Consumer, (Phase::Published, FailStep::HipJoin)),
        ] {
            assert_eq!(
                row(map_halo_outcome(quarantine(phase), 9, ok)),
                (want.0, want.1, Quarantined),
                "{phase:?}"
            );
        }
        // The record is carried into the reason.
        match map_halo_outcome(quarantine(HaloPmPhase::Publish), 9, ok) {
            RunOutcome::Failed(f) => {
                assert!(f.reason.contains("completed replays 3") && f.reason.contains("ib"));
                assert_eq!((f.position, f.quiescence), (9, None));
            }
            RunOutcome::Committed => panic!("quarantine is a failure"),
        }
    }

    #[test]
    fn every_resource_maps_to_its_expected_owner_role() {
        let m = mock();
        let a = admit(&m, &fixture(), &owners()).expect("admitted");
        assert_eq!(
            a.ledger.iter().map(|e| e.owner).collect::<Vec<_>>(),
            vec![
                OwnerRole::KCache { visit: 3, head: 1 },
                OwnerRole::ArenaSlab
            ]
        );
        // A view inside the slab with its own owner (the logits row) wins
        // over the slab; an explicitly named scratch slot maps by index.
        let mut o = owners();
        o[1] = (BASE + SIZE + 0x100, OwnerRole::LogitsRow);
        let a = admit(&m, &fixture(), &o).expect("admitted");
        assert_eq!(a.ledger[1].owner, OwnerRole::LogitsRow);
        let o = vec![
            (BASE, OwnerRole::Conv { visit: 7 }),
            (BASE + SIZE, OwnerRole::ScratchSlot(2)),
        ];
        let a = admit(&m, &fixture(), &o).expect("admitted");
        assert_eq!(
            a.ledger.iter().map(|e| e.owner).collect::<Vec<_>>(),
            vec![OwnerRole::Conv { visit: 7 }, OwnerRole::ScratchSlot(2)]
        );
    }

    #[test]
    fn admit_declines_unowned_hazard_resource() {
        let m = mock();
        // A foreign pointer: no known owner lies in r1's allocation.
        let o = vec![
            (BASE, OwnerRole::KCache { visit: 3, head: 1 }),
            (0xdead_0000, OwnerRole::ArenaSlab),
        ];
        assert_eq!(
            admit(&m, &fixture(), &o).expect_err("unowned"),
            Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::Other(UNOWNED.into())
            }
        );
        assert_eq!(
            m.planned.get(),
            0,
            "declined before any plan, hence no stage"
        );
        assert!(admit(&m, &fixture(), &[]).is_err());
    }

    #[test]
    fn admit_declines_table_and_stack_drift_load_sticky() {
        let prog = fixture();
        for e in [
            "G4 table sha256 00 is not the pin 11",
            "G4 table signature does not verify",
            "live stack is not the G4 probe stack: kernel: a != b",
            "live G4 host identity: no ROCm version file under /opt/rocm",
            "merged_from invocation 00 is not pinned",
        ] {
            let m = mock();
            *m.attach.borrow_mut() = Ok((strict_plan(&prog), Err(e.into())));
            assert_eq!(
                declined(&m),
                Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::TableDrift
                },
                "{e}"
            );
            assert_eq!(m.planned.get(), 1);
        }
        // A domain or trace refusal of one program stays bucket-sticky.
        for e in [
            "resource 3 (0x1000+16) is outside the G4 domain: host",
            "G4 attach refused: boundary 10 differs from the TierD plan",
        ] {
            let m = mock();
            *m.attach.borrow_mut() = Ok((strict_plan(&prog), Err(e.into())));
            assert_eq!(declined(&m).scope, DeclineScope::BucketSticky, "{e}");
        }
    }

    #[cfg(feature = "lab")]
    #[test]
    fn lab_tampered_and_unpinned_tables_are_refused_by_the_real_authenticate() {
        // Control: the intact table authenticates.
        railgun::g4::pinned_gfx1100().expect("the pinned table authenticates");
        for f in [
            lab::AdmitFault::TamperedTable,
            lab::AdmitFault::UnpinnedTable,
        ] {
            let e = lab::authenticate_forced(&f).expect_err("must refuse");
            assert!(is_table_or_stack_drift(&e), "{f:?}: {e}");
        }
    }

    #[cfg(feature = "lab")]
    #[test]
    fn lab_run_fault_is_one_shot_and_position_exact() {
        lab::clear();
        lab::plant_run_fault(lab::RunFault::Wait, 7);
        assert_eq!(lab::take_run_fault(6), None);
        assert_eq!(lab::take_run_fault(7), Some(lab::RunFault::Wait));
        assert_eq!(lab::take_run_fault(7), None);
        lab::clear();
    }

    #[cfg(feature = "lab")]
    #[test]
    fn lab_selfcheck_plant_spellings() {
        use lab::SelfCheckPlant as P;
        assert_eq!(P::parse(""), Ok(P::Off));
        assert_eq!(P::parse("0"), Ok(P::Off));
        assert_eq!(P::parse("off"), Ok(P::Off));
        assert_eq!(P::parse("1"), Ok(P::DropAcquires));
        assert_eq!(P::parse("acquire"), Ok(P::DropAcquires));
        assert_eq!(P::parse("acquire:12"), Ok(P::DropAcquireAt(12)));
        assert_eq!(P::parse("all"), Ok(P::DropWaits));
        for bad in ["acquire:", "acquire:x", "acquire:-1", "ACQUIRE", "yes", "2"] {
            assert!(P::parse(bad).is_err(), "{bad:?}");
        }
    }

    /// The plant weakens only the barriers: the plan guard refuses the planted plan against the real program
    /// (it is below the arch table's floor) and accepts it against the effect-free copy the lowering is given,
    /// and the dispatch sequence of that copy is the real one.
    #[cfg(feature = "lab")]
    #[test]
    fn lab_selfcheck_plant_weakens_barriers_only_and_needs_the_effect_free_program() {
        use lab::SelfCheckPlant as P;
        use railgun::planguard::{check_plan_floor, PlanGuardError};
        let p = fixture();
        let table = CacheTable::for_arch("gfx1100").unwrap();
        let admitted = plan(&p, &table, RowPolicy::TierD);
        let real = admitted.boundaries[1].visibility;
        assert!(
            real.wait_idle && real.acquire == Rung::InterNode,
            "{real:?}"
        );
        assert!(check_plan_floor(&p, &admitted, &table).is_ok());

        let (weak, planted, changed) = lab::plant_plan(&p, &admitted, P::DropAcquires).unwrap();
        assert_eq!(changed, 1);
        let v = planted.boundaries[1].visibility;
        assert!(
            v.wait_idle && v.acquire == Rung::None,
            "the wait stays: {v:?}"
        );
        assert!(planted.g4_admission.is_none());
        // Boundary 0 (the entry) is untouched.
        assert_eq!(
            planted.boundaries[0].visibility,
            admitted.boundaries[0].visibility
        );
        // The product guard would refuse the planted plan for the real program ...
        assert!(matches!(
            check_plan_floor(&p, &planted, &table),
            Err(PlanGuardError::Weaker { node: 1, .. })
        ));
        // ... and the lowering is handed the effect-free copy, which declares no hazard.
        assert!(check_plan_floor(&weak, &planted, &table).is_ok());
        assert!(weak.nodes.iter().all(|n| n.effects.is_empty()));
        assert_eq!(weak.nodes.len(), p.nodes.len());
        for (a, b) in weak.nodes.iter().zip(&p.nodes) {
            assert_eq!((&a.symbol, a.grid, a.block), (&b.symbol, b.grid, b.block));
        }

        // `all` drops the ordering too; `acquire:1` is the same single boundary as `acquire` here.
        let (_, all, n) = lab::plant_plan(&p, &admitted, P::DropWaits).unwrap();
        assert_eq!(n, 1);
        assert!(!all.boundaries[1].visibility.wait_idle);
        let (_, one, n) = lab::plant_plan(&p, &admitted, P::DropAcquireAt(1)).unwrap();
        assert_eq!(n, 1);
        assert_eq!(one.boundaries[1].visibility, v);

        // An inert or out-of-range plant is an error, never a silently clean check.
        assert!(lab::plant_plan(&p, &admitted, P::Off).is_err());
        assert!(lab::plant_plan(&p, &admitted, P::DropAcquireAt(0)).is_err());
        assert!(lab::plant_plan(&p, &admitted, P::DropAcquireAt(2)).is_err());
        assert!(lab::plant_plan(&p, &planted, P::DropAcquires).is_err());
    }
}
