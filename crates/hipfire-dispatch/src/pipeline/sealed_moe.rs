// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Checked, launch-free boundary for routed MoE execution.
//!
//! This module deliberately does not own a GPU allocation or issue a launch.
//! The model/loader supplies CPU metadata through [`ExpertTable`], binds that
//! metadata once, and then seals the existing family parameter records.  The
//! parameter records remain the sole source of tensor borrows; this layer only
//! proves that they agree with the immutable expert contract before a future
//! executor is allowed to consume them.

use super::moe_program::{self, MoeKernelSelection};
use crate::context::DispatchCtx;
use crate::families::gemv::WeightRef;
use crate::families::moe::{
    ExpertTierIdentity, MoeEpMode, MoeNormalization, MoeParams, MoePointerEntries,
    MoePrefillParams, MoeQ8RouterPolicy, MoeRecipe, MoeResolution, MoeRouteCapability, MoeScores,
    MoeSelectionBias, MutableExpertResidency, ResidencySpan, RoutedExpertWeights,
    MOE_BIASED_SIGMOID_MAX_K,
};
use crate::types::{dtype_rotation_plan, DispatchError, RotationPlan};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

const DEVICE_POINTER_BYTES: usize = 8;

/// Admission of a specialized (route-policy) sealed MoE route to a retained body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecializedRouteAdmission {
    /// The route may be recorded *and* prepared for a retained body.
    Admitted,
    /// A non-default diagnostic capture is requested: the route may be recorded so
    /// the launch census and tape stability can be observed, but no plan may be
    /// installed and no forward may route.
    DiagnosticCapture,
    /// No contract: the retained body is refused and the model runs on HIP.
    Refused { reason: &'static str },
}

/// Admission rule for letting a specialized (route-policy) sealed MoE route enter
/// a retained body.
///
/// Admitted on the evidence in `docs/design/qwen4-program-retained-pm4.md` § G4:
/// the launch census reconciles against an independent count and is stable across
/// positions, the window holds no device copy, memset or readback, and the
/// retained body additionally *proves* at launch time that the expert pointer
/// tables name the live experts (host entries) and that the pointer mapping is the
/// one the tape latched (`ReplayController::note_route_identity`). Refusal remains
/// the answer for any route that cannot supply those proofs — the guard and the
/// engine-side arming hook read this one answer so both cannot drift apart.
///
/// `HIPFIRE_REPLAY_DIAGNOSTIC_SPECIALIZED_MOE_CAPTURE=1` is the one exception, and
/// it is measurement only: it may not install a plan, may not route a forward, and
/// any number it produces is discovery evidence, never route proof — the posture
/// `HIPFIRE_REPLAY_MANUAL_CAPTURE` already has (docs/REDLINE.md §5 stage 5).
/// Evidence and the option analysis live in
/// `docs/design/qwen4-program-retained-pm4.md` § G4 (options B1/C2).
pub fn specialized_sealed_moe_retained_admission() -> SpecializedRouteAdmission {
    if diagnostic_specialized_capture_requested() {
        return SpecializedRouteAdmission::DiagnosticCapture;
    }
    SpecializedRouteAdmission::Admitted
}

/// Non-default diagnostic capture for a specialized route (see
/// [`specialized_sealed_moe_retained_admission`]).
fn diagnostic_specialized_capture_requested() -> bool {
    hipfire_config::process_value("HIPFIRE_REPLAY_DIAGNOSTIC_SPECIALIZED_MOE_CAPTURE")
        .is_some_and(|value| matches!(value.as_str(), "1" | "true" | "yes" | "on"))
}

/// `HIPFIRE_MOE_ROUTER_FUSED_PREFILL` (`developer.moe_router_fused_prefill`, a
/// typed boolean): the explicit value, read once. `true`/`1` runs the fused
/// prefill router on any wave32 arch, `false`/`0` is the kill switch. Unset
/// follows `prefill_route_capabilities` qualification of `arch`. Admission
/// (top-k 8, expert count, wave32) stays `Gpu::moe_router_fused_prefill_admitted`.
fn moe_router_fused_prefill_on(arch: &str) -> bool {
    use rdna_compute::prefill_route_capabilities::{enabled, PrefillRoute};
    static EXPLICIT: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        hipfire_config::developer_typed_bool("HIPFIRE_MOE_ROUTER_FUSED_PREFILL")
    });
    enabled(*EXPLICIT, arch, PrefillRoute::MoeRouterFusedPrefill)
}

/// `HIPFIRE_MOE_ROUTER_TOPK_MULTIROW` (`developer.moe_router_topk_multirow`, a
/// typed boolean): the explicit value, read once. Unset follows the
/// exact-gfx1201 qualification (on there, off elsewhere); `false`/`0` kills it and
/// `true`/`1` selects the wave-per-row fused router wherever the raw capability
/// inventory of `arch` is present.
/// The caller still requires the fused-prefill route itself to be enabled and
/// admitted (an explicit `HIPFIRE_MOE_ROUTER_FUSED_PREFILL=0` therefore keeps the
/// incumbent router whatever this says), plus `Gpu::moe_router_topk_multirow_admitted`
/// for the shape.
fn moe_router_topk_multirow_on(arch: &str) -> bool {
    use rdna_compute::prefill_route_capabilities::{enabled, raw_inventory, PrefillRoute};
    static EXPLICIT: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        hipfire_config::developer_typed_bool("HIPFIRE_MOE_ROUTER_TOPK_MULTIROW")
    });
    enabled(*EXPLICIT, arch, PrefillRoute::MoeRouterTopkMultirow)
        && raw_inventory(arch, PrefillRoute::MoeRouterTopkMultirow)
}

/// Per-row router route for generic BF16-recipe few-row verify windows (256 experts, top-8).
/// Matches the single-row AR decode tie-breaking order across equal BF16-rounded logits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrefillFewRowExactRouter {
    /// `moe_router_softmax_topk_k8_wave64_exact` per row (gfx1151, or gfx1100 in Exact mode).
    Wave64ExactPerRow,
    /// `softmax_f32` + `moe_topk_renorm_k8` per row (non-wave64 arches: gfx1150, gfx1152,
    /// gfx1100 Off, gfx90c, gfx1036).
    SoftmaxTopkPerRow,
}

#[allow(clippy::too_many_arguments)]
fn prefill_few_row_exact_router(
    bf16_round_trip: bool,
    k_top: usize,
    n_exp: usize,
    route_rows: usize,
    few_row_limit: usize,
    is_gfx1151: bool,
    is_gfx1100: bool,
    is_gfx1201: bool,
    w64_mode: rdna_compute::feature_flags::RouterW64Mode,
) -> Option<PrefillFewRowExactRouter> {
    if !bf16_round_trip || k_top != 8 || n_exp != 256 || route_rows > few_row_limit {
        return None;
    }
    if is_gfx1151 || (is_gfx1100 && w64_mode == rdna_compute::feature_flags::RouterW64Mode::Exact) {
        return Some(PrefillFewRowExactRouter::Wave64ExactPerRow);
    }
    if is_gfx1201 || (is_gfx1100 && w64_mode == rdna_compute::feature_flags::RouterW64Mode::Approx)
    {
        return None;
    }
    Some(PrefillFewRowExactRouter::SoftmaxTopkPerRow)
}

/// What a model adapter's eligible-forward boundary must do with the retained
/// body on one forward.
///
/// The policy lives next to the admission rule so the launch guard, the arming
/// boundary and the engine-side policy cannot drift apart: the retained body is the
/// *eligible* forward only (a plain single-token continuation), and a route whose
/// pointer contract is not admitted is refused up front instead of arming a capture
/// the route would refuse on every token.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetainedBodyAction {
    /// Not the eligible forward, or nothing to do: runs on HIP, records nothing and
    /// routes nothing.
    Ineligible,
    /// Eligible, and the route cannot be retained: poison with this reason and run
    /// this forward on HIP.
    Refuse { reason: &'static str },
    /// Open the capture window for this eligible forward. `diagnostic` marks a
    /// measurement-only capture: the tape may be observed, but no plan may be
    /// installed and no later forward may route.
    Arm { diagnostic: bool },
    /// Submit the prepared plan; the HIP body must not run.
    Route,
}

/// Decide the retained-body action for one eligible-forward boundary.
///
/// `admission` is [`specialized_sealed_moe_retained_admission`]'s answer for the
/// route the forward is about to run.
pub fn retained_body_action(
    eligible: bool,
    state: rdna_compute::replay::ReplayState,
    admission: SpecializedRouteAdmission,
) -> RetainedBodyAction {
    use rdna_compute::replay::ReplayState;

    if !eligible {
        return RetainedBodyAction::Ineligible;
    }
    match state {
        // Nothing to do: either the backend is off, or the route already fell back
        // and this forward belongs to HIP.
        ReplayState::Hip | ReplayState::Fallback => RetainedBodyAction::Ineligible,
        ReplayState::Ready => RetainedBodyAction::Route,
        ReplayState::Armed => match admission {
            SpecializedRouteAdmission::Admitted => RetainedBodyAction::Arm { diagnostic: false },
            SpecializedRouteAdmission::DiagnosticCapture => {
                RetainedBodyAction::Arm { diagnostic: true }
            }
            SpecializedRouteAdmission::Refused { reason } => RetainedBodyAction::Refuse { reason },
        },
        // A window is already open (the body records itself), and a captured but
        // unprepared tape routes nothing yet.
        ReplayState::RecordingWarmup | ReplayState::Captured | ReplayState::ShadowValidated => {
            RetainedBodyAction::Ineligible
        }
    }
}

/// Grouped-GEMM rows are emitted in fixed-width tiles. Keep this tied to the
/// dispatch implementation in `pipeline::mod` rather than letting callers
/// choose a second alignment policy.
const GROUPED_BLOCK_M: usize = super::MOE_GROUPED_BLOCK_M;
static NEXT_INVOCATION: AtomicU64 = AtomicU64::new(1);
static NEXT_TABLE_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "serve-fault-inject")]
thread_local! {
    static FAULT_AFTER_EXPERT_MUTATION_ARMED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(feature = "serve-fault-inject")]
pub fn arm_fault_after_expert_mutation(armed: bool) {
    FAULT_AFTER_EXPERT_MUTATION_ARMED.with(|cell| cell.set(armed));
}

#[cfg(feature = "serve-fault-inject")]
pub fn take_fault_after_expert_mutation() -> bool {
    FAULT_AFTER_EXPERT_MUTATION_ARMED.with(|cell| {
        let armed = cell.get();
        cell.set(false);
        armed
    })
}

/// Checked upper bound for padded grouped rows. Every active expert can add
/// at most `block - 1` padding rows; the result is rounded up to a complete
/// tile because grouped kernels index one tile id per block.
pub fn checked_grouped_m_total_bound(
    total_slots: usize,
    n_experts: usize,
    block: usize,
) -> Result<usize, DispatchError> {
    if total_slots == 0 || n_experts == 0 || block == 0 {
        return Err(invalid(
            "grouped row bound requires nonzero slots, experts, and block",
        ));
    }
    let active = total_slots.min(n_experts);
    let padding = active
        .checked_mul(block - 1)
        .ok_or_else(|| invalid("grouped row padding overflows"))?;
    let padded_rows = total_slots
        .checked_add(padding)
        .ok_or_else(|| invalid("grouped row bound overflows"))?;
    let remainder = padded_rows % block;
    if remainder == 0 {
        return Ok(padded_rows);
    }
    padded_rows
        .checked_add(block - remainder)
        .ok_or_else(|| invalid("grouped row alignment overflows"))
}

fn validate_grouped_m_total_max(
    total_slots: usize,
    n_experts: usize,
    m_total_max: usize,
) -> Result<(), DispatchError> {
    let required = checked_grouped_m_total_bound(total_slots, n_experts, GROUPED_BLOCK_M)?;
    if m_total_max % GROUPED_BLOCK_M != 0 {
        return Err(invalid(format!(
            "prefill m_total_max={} is not aligned to grouped block {}",
            m_total_max, GROUPED_BLOCK_M
        )));
    }
    if m_total_max < required {
        return Err(invalid(format!(
            "prefill m_total_max={} is below padded grouped-row bound {required} \
             (slots={total_slots}, active_experts={})",
            m_total_max,
            total_slots.min(n_experts)
        )));
    }
    Ok(())
}

/// Derive the only legal local projection dimensions for a TP shard.
pub fn checked_tp_local_shapes(
    hidden: usize,
    intermediate: usize,
    tp_size: usize,
) -> Result<(usize, usize, usize, usize), DispatchError> {
    if hidden == 0 || intermediate == 0 || tp_size == 0 {
        return Err(invalid("TP dimensions must be nonzero"));
    }
    if intermediate % tp_size != 0 {
        return Err(invalid(
            "intermediate dimension is not divisible by TP size",
        ));
    }
    let local_intermediate = intermediate / tp_size;
    let gate_up_rows = local_intermediate
        .checked_mul(2)
        .ok_or_else(|| invalid("gate/up local dimension overflows"))?;
    Ok((gate_up_rows, hidden, hidden, local_intermediate))
}

/// Complete routed execution grammar selected by the sealed call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeProtocol {
    /// One token, indexed expert gate/up and expanded down.
    IndexedDecode,
    /// Batched tokens, scatter/grouped projections and unscatter.
    GroupedPrefill,
}
/// Route authority for a grouped prefill recipe.
#[derive(Clone, Copy, Debug)]
pub enum PrefillRouteMode<'a> {
    Replicated,
    ProduceRoot {
        slot: &'a std::cell::Cell<Option<MoePrefillRouteProducerProof>>,
    },
    AdoptRoot {
        proof: &'a MoePrefillRouteProducerProof,
    },
}

/// The producer that owns the route buffers used by a sealed call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeRouterInput {
    /// The sealed decode call owns softmax and top-k production.
    SoftmaxTopK,
    /// A softmax/top-k producer already populated the route buffers.
    PrecomputedSoftmaxTopK,
    /// The sealed decode call owns sigmoid and top-eight production.
    SigmoidTopK,
    /// A sigmoid/top-k producer already populated the route buffers.
    PrecomputedSigmoidTopK,
}

/// Where the routed contribution is accumulated before the grammar completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeContribution {
    /// Combine directly into the residual stream.
    Residual,
    /// Combine into a zeroed rank-local partial for one authorized reduction.
    /// Root-routed decode AND compact EP prefill both use this; the shared
    /// expert stays out of the prefill partial (see
    /// [`MoeSharedContribution::PerRankResidual`]).
    ZeroedPartial,
    /// No combine in this call: raw per-slot rows stay expanded in
    /// `down_expanded` for a later model-owned fold. Single deferred-combine
    /// experiment only; never an EP mode.
    ExpandedSlots,
}

/// Where the replicated/shared contribution is accumulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeSharedContribution {
    /// No shared expert participates in the call.
    None,
    /// Shared output stays outside the routed reduction on every rank.
    PerRankResidual,
    /// One designated rank contributes the replicated shared output to a partial.
    RootPartial,
}

/// Whether the routed activation is natural or already transformed into the
/// basis required by the expert source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActivationInput {
    Natural,
    PreRotated,
}

/// Activation identity carried by the sealed signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ActivationIdentity {
    input: ActivationInput,
    rotation: RotationPlan,
}

impl ActivationIdentity {
    /// Create an activation identity.  `rotation` is the source basis, not a
    /// caller-selected kernel variant.
    pub fn new(input: ActivationInput, rotation: RotationPlan) -> Self {
        Self { input, rotation }
    }

    pub fn input(self) -> ActivationInput {
        self.input
    }

    pub fn rotation(self) -> RotationPlan {
        self.rotation
    }
}

/// A read-only alias into another declared source allocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResourceAlias {
    owner: String,
    byte_offset: usize,
    byte_len: usize,
}

impl ResourceAlias {
    pub fn new(
        owner: impl Into<String>,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<Self, DispatchError> {
        let owner = owner.into();
        if owner.is_empty() {
            return Err(invalid("alias owner is empty"));
        }
        if byte_len == 0 {
            return Err(invalid("alias byte length is zero"));
        }
        byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| invalid("alias byte range overflows"))?;
        Ok(Self {
            owner,
            byte_offset,
            byte_len,
        })
    }

    pub fn owner(&self) -> &str {
        &self.owner
    }

    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

/// CPU-only representation metadata for one projection source.
///
/// The fields are private on purpose: a source can enter an execution plan
/// only through the checked constructors below.  `shape` is the logical
/// (rows, columns) shape, while `encoded_bytes` and `row_stride` describe the
/// actual encoded representation rather than an inferred element count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertResource {
    source_name: String,
    source_fingerprint: String,
    shape: Vec<usize>,
    dtype: DType,
    encoded_bytes: usize,
    row_stride: usize,
    alignment: usize,
    basis: RotationPlan,
    sidecars: Vec<String>,
    alias: Option<ResourceAlias>,
}

impl ExpertResource {
    /// Construct a source with its loader-provided identity and representation.
    pub fn new(
        source_name: impl Into<String>,
        source_fingerprint: impl Into<String>,
        shape: Vec<usize>,
        dtype: DType,
        encoded_bytes: usize,
        row_stride: usize,
        alignment: usize,
        basis: RotationPlan,
    ) -> Result<Self, DispatchError> {
        let source_name = source_name.into();
        let source_fingerprint = source_fingerprint.into();
        validate_resource_header(
            &source_name,
            &source_fingerprint,
            &shape,
            dtype,
            encoded_bytes,
            row_stride,
            alignment,
            basis,
        )?;
        Ok(Self {
            source_name,
            source_fingerprint,
            shape,
            dtype,
            encoded_bytes,
            row_stride,
            alignment,
            basis,
            sidecars: Vec::new(),
            alias: None,
        })
    }

    /// Add the declared read-only sidecar identities.
    pub fn with_sidecars(mut self, sidecars: Vec<String>) -> Result<Self, DispatchError> {
        validate_sidecars(&sidecars)?;
        self.sidecars = sidecars;
        Ok(self)
    }

    /// Mark this source as a read-only range alias of another declared source.
    pub fn with_alias(mut self, alias: ResourceAlias) -> Result<Self, DispatchError> {
        self.alias = Some(alias);
        Ok(self)
    }

    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    pub fn source_fingerprint(&self) -> &str {
        &self.source_fingerprint
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn encoded_bytes(&self) -> usize {
        self.encoded_bytes
    }

    pub fn row_stride(&self) -> usize {
        self.row_stride
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn basis(&self) -> RotationPlan {
        self.basis
    }

    pub fn sidecars(&self) -> &[String] {
        &self.sidecars
    }

    pub fn alias(&self) -> Option<&ResourceAlias> {
        self.alias.as_ref()
    }
}

/// The three logical projection records for an expert.  A source may be
/// represented as one fused gate/up record or as separate gate and up records,
/// but never both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertResources {
    gate_up: Option<ExpertResource>,
    gate: Option<ExpertResource>,
    up: Option<ExpertResource>,
    down: ExpertResource,
}

impl ExpertResources {
    /// Construct the common fused gate/up representation.
    pub fn new(gate_up: ExpertResource, down: ExpertResource) -> Result<Self, DispatchError> {
        Self::fused(gate_up, down)
    }

    pub fn fused(gate_up: ExpertResource, down: ExpertResource) -> Result<Self, DispatchError> {
        if gate_up.source_name() == down.source_name() {
            return Err(invalid("gate/up and down sources must be distinct"));
        }
        Ok(Self {
            gate_up: Some(gate_up),
            gate: None,
            up: None,
            down,
        })
    }

    /// Construct separate gate, up, and down projection records.
    pub fn separate(
        gate: ExpertResource,
        up: ExpertResource,
        down: ExpertResource,
    ) -> Result<Self, DispatchError> {
        if gate.source_name() == up.source_name()
            || gate.source_name() == down.source_name()
            || up.source_name() == down.source_name()
        {
            return Err(invalid(
                "separate expert projection sources must be distinct",
            ));
        }
        Ok(Self {
            gate_up: None,
            gate: Some(gate),
            up: Some(up),
            down,
        })
    }

    pub fn is_fused(&self) -> bool {
        self.gate_up.is_some()
    }

    pub fn gate_up(&self) -> Option<&ExpertResource> {
        self.gate_up.as_ref()
    }

    pub fn gate(&self) -> Option<&ExpertResource> {
        self.gate.as_ref()
    }

    pub fn up(&self) -> Option<&ExpertResource> {
        self.up.as_ref()
    }

    pub fn down(&self) -> &ExpertResource {
        &self.down
    }

    fn iter(&self) -> impl Iterator<Item = &ExpertResource> {
        self.gate_up
            .iter()
            .chain(self.gate.iter())
            .chain(self.up.iter())
            .chain(std::iter::once(&self.down))
    }
}

/// One global expert and its compact local rank slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertMetadata {
    global_id: usize,
    owner_rank: usize,
    local_slot: usize,
    resources: ExpertResources,
    absent: bool,
}

impl ExpertMetadata {
    pub fn new(
        global_id: usize,
        owner_rank: usize,
        local_slot: usize,
        resources: ExpertResources,
    ) -> Result<Self, DispatchError> {
        let gate_up_names = resources
            .gate_up()
            .map(|resource| vec![resource.source_name().to_owned()])
            .or_else(|| {
                Some(
                    [
                        resources.gate().map(ExpertResource::source_name),
                        resources.up().map(ExpertResource::source_name),
                    ]
                    .into_iter()
                    .flatten()
                    .map(str::to_owned)
                    .collect(),
                )
            })
            .unwrap_or_default();
        let mut gate_up_basis = None;
        for resource in resources.iter() {
            validate_resource_header(
                resource.source_name(),
                resource.source_fingerprint(),
                resource.shape(),
                resource.dtype(),
                resource.encoded_bytes(),
                resource.row_stride(),
                resource.alignment(),
                resource.basis(),
            )?;
            validate_sidecars(resource.sidecars())?;
            if gate_up_names
                .iter()
                .any(|name| name == resource.source_name())
            {
                if let Some(expected) = gate_up_basis {
                    if expected != resource.basis() {
                        return Err(invalid(format!(
                            "expert {global_id} gate/up projection sources use different rotation bases"
                        )));
                    }
                } else {
                    gate_up_basis = Some(resource.basis());
                }
            }
        }
        Ok(Self {
            global_id,
            owner_rank,
            local_slot,
            resources,
            absent: false,
        })
    }

    pub fn global_id(&self) -> usize {
        self.global_id
    }

    pub fn owner_rank(&self) -> usize {
        self.owner_rank
    }

    pub fn local_slot(&self) -> usize {
        self.local_slot
    }

    pub fn resources(&self) -> &ExpertResources {
        &self.resources
    }

    /// Mark an original-id slot as carrying no resource bytes and never routable.
    pub fn into_absent(mut self) -> Self {
        self.absent = true;
        self
    }

    pub fn is_absent(&self) -> bool {
        self.absent
    }
}

/// Canonical execution string for expert-parallel decode whose root routes
/// on-GPU and every rank folds owned experts into a zeroed partial for one
/// authorized all-reduce. Only an EP plan carrying this execution string
/// together with its EP collective schedule may authorize the sealed
/// root-routed partial owned by a later slice.
pub const ROOT_ROUTED_EP_EXECUTION: &str = "indexed-decode-routed-partial";

/// Dispatch-owned mirror of the runtime parallelism axis. This crate never
/// depends on the runtime planner; the runtime maps its own enum onto this
/// one when adapting a sealed plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContractParallelism {
    Single,
    TensorParallel,
    ExpertParallel,
}

/// Dispatch-owned mirror of the runtime expert assignment policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContractAssignment {
    Stride,
    Contiguous,
}

/// Dispatch-owned mirror of the mesh axis named by a collective row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContractAxis {
    Pp,
    Tp,
    Ep,
}

/// Dispatch-owned mirror of one collective schedule row hint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContractCollectiveHint {
    AllReduce {
        kind: ContractAxis,
    },
    /// Copy-only owner-routed row gather (the Flash-Next EP exchange): each
    /// rank copies its owned rows to every other rank, no arithmetic, then the
    /// slot-order combine runs replicated. Not a reduction.
    OwnerRowGather {
        kind: ContractAxis,
    },
    BandXfer {
        src: usize,
        dst: usize,
    },
}

/// One ordered collective row carried by the execution contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContractCollectiveRow {
    pub name: String,
    pub layer: usize,
    pub hint: ContractCollectiveHint,
}

/// Deterministic execution contract adapted from one sealed runtime plan.
///
/// The contract is pure CPU metadata: group/layer identity, source
/// fingerprint, mesh epoch, the physical rank list, parallelism, assignment,
/// the per-global-expert owner/local-slot map, the execution string, and the
/// ordered collective rows. It contains no pointer, so two ranks (or two
/// processes) holding the same sealed plan render the same fingerprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertExecutionContract {
    group: String,
    layer: Option<usize>,
    source_fingerprint: String,
    mesh_epoch: u64,
    physical_devices: Vec<i32>,
    parallelism: ContractParallelism,
    assignment: ContractAssignment,
    owner_ranks: Vec<usize>,
    local_slots: Vec<usize>,
    execution: String,
    collective_rows: Vec<ContractCollectiveRow>,
    /// Static identity: FNV-1a-64 over [`fingerprint`](Self::fingerprint),
    /// computed once at attach. Seals and the EP driver compare this u64;
    /// nothing re-renders or re-hashes the contract per token.
    contract_id: u64,
}

impl ExpertExecutionContract {
    /// Build a contract over every global expert. `owner_ranks` and
    /// `local_slots` are indexed by global expert id and must agree in
    /// length; the table cross-checks them against its own records on
    /// attach.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        group: impl Into<String>,
        layer: Option<usize>,
        source_fingerprint: impl Into<String>,
        mesh_epoch: u64,
        physical_devices: Vec<i32>,
        parallelism: ContractParallelism,
        assignment: ContractAssignment,
        owner_ranks: Vec<usize>,
        local_slots: Vec<usize>,
        execution: impl Into<String>,
        collective_rows: Vec<ContractCollectiveRow>,
    ) -> Result<Self, DispatchError> {
        if owner_ranks.len() != local_slots.len() {
            return Err(invalid(format!(
                "execution contract owner/slot length mismatch: {} owners vs {} slots",
                owner_ranks.len(),
                local_slots.len()
            )));
        }
        if owner_ranks.is_empty() {
            return Err(invalid("execution contract covers no experts"));
        }
        Ok(Self {
            group: group.into(),
            layer,
            source_fingerprint: source_fingerprint.into(),
            mesh_epoch,
            physical_devices,
            parallelism,
            assignment,
            owner_ranks,
            local_slots,
            execution: execution.into(),
            collective_rows,
            contract_id: 0,
        })
        .map(|mut contract| {
            contract.contract_id = fnv1a_u64(contract.fingerprint().as_bytes());
            contract
        })
    }

    pub fn group(&self) -> &str {
        &self.group
    }

    pub fn layer(&self) -> Option<usize> {
        self.layer
    }

    pub fn source_fingerprint(&self) -> &str {
        &self.source_fingerprint
    }

    pub fn mesh_epoch(&self) -> u64 {
        self.mesh_epoch
    }

    pub fn physical_devices(&self) -> &[i32] {
        &self.physical_devices
    }

    pub fn parallelism(&self) -> ContractParallelism {
        self.parallelism
    }

    pub fn assignment(&self) -> ContractAssignment {
        self.assignment
    }

    pub fn owner_ranks(&self) -> &[usize] {
        &self.owner_ranks
    }

    pub fn local_slots(&self) -> &[usize] {
        &self.local_slots
    }

    pub fn execution(&self) -> &str {
        &self.execution
    }

    /// Static identity computed once at attach (FNV-1a-64 over the
    /// fingerprint). Cheap `u64` equality on the hot path; shared across
    /// every rank adapter bound to the same plan.
    pub fn contract_id(&self) -> u64 {
        self.contract_id
    }

    pub fn collective_rows(&self) -> &[ContractCollectiveRow] {
        &self.collective_rows
    }

    pub fn owner_rank(&self, global_id: usize) -> Option<usize> {
        self.owner_ranks.get(global_id).copied()
    }

    pub fn local_slot(&self, global_id: usize) -> Option<usize> {
        self.local_slots.get(global_id).copied()
    }

    /// Deterministic canonical rendering of the whole contract. Same sealed
    /// plan in, same string out, on every rank and in every process.
    pub fn fingerprint(&self) -> String {
        fn join(values: &[usize]) -> String {
            values
                .iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>()
                .join(",")
        }
        let phys = self
            .physical_devices
            .iter()
            .map(|device| device.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut rows = String::new();
        for row in &self.collective_rows {
            let hint = match row.hint {
                ContractCollectiveHint::AllReduce { kind } => match kind {
                    ContractAxis::Pp => "AR:Pp",
                    ContractAxis::Tp => "AR:Tp",
                    ContractAxis::Ep => "AR:Ep",
                },
                ContractCollectiveHint::OwnerRowGather { kind } => match kind {
                    ContractAxis::Pp => "ORG:Pp",
                    ContractAxis::Tp => "ORG:Tp",
                    ContractAxis::Ep => "ORG:Ep",
                },
                ContractCollectiveHint::BandXfer { src, dst } => {
                    rows.push_str(&format!("{}:{}:BX:{src}>{dst};", row.name, row.layer));
                    continue;
                }
            };
            rows.push_str(&format!("{}:{}:{hint};", row.name, row.layer));
        }
        let mut out = String::from("sealed-ep/v1");
        out.push_str("|group|");
        out.push_str(&self.group);
        out.push_str("|layer|");
        match self.layer {
            Some(layer) => out.push_str(&layer.to_string()),
            None => out.push_str("none"),
        }
        out.push_str("|src|");
        out.push_str(&self.source_fingerprint);
        out.push_str("|epoch|");
        out.push_str(&self.mesh_epoch.to_string());
        out.push_str("|phys|");
        out.push_str(&phys);
        out.push_str("|par|");
        out.push_str(match self.parallelism {
            ContractParallelism::Single => "single",
            ContractParallelism::TensorParallel => "tp",
            ContractParallelism::ExpertParallel => "ep",
        });
        out.push_str("|assign|");
        out.push_str(match self.assignment {
            ContractAssignment::Stride => "stride",
            ContractAssignment::Contiguous => "contiguous",
        });
        out.push_str("|owners|");
        out.push_str(&join(&self.owner_ranks));
        out.push_str("|slots|");
        out.push_str(&join(&self.local_slots));
        out.push_str("|exec|");
        out.push_str(&self.execution);
        out.push_str("|rows|");
        out.push_str(&rows);
        out
    }

    /// Whether this contract authorizes the root-routed EP partial: EP
    /// parallelism, the root-routed indexed-partial execution string, and a
    /// nonempty schedule consisting only of EP all-reduce rows. The sealers
    /// owned by a later slice perform their own preflight on top of
    /// this; this predicate alone does not launch anything.
    pub fn is_root_routed_ep(&self) -> bool {
        self.parallelism == ContractParallelism::ExpertParallel
            && self.execution == ROOT_ROUTED_EP_EXECUTION
            && !self.collective_rows.is_empty()
            && self.collective_rows.iter().all(|row| {
                matches!(
                    row.hint,
                    ContractCollectiveHint::AllReduce {
                        kind: ContractAxis::Ep
                    }
                )
            })
    }

    /// Whether this contract authorizes the owner-routed EP route (the
    /// Flash-Next exchange): EP parallelism and a nonempty schedule of EP
    /// owner row gathers only. Every rank runs the whole MoE call against its
    /// own view of the experts; the gather (or the tile exchange) copies
    /// non-owned rows from their owner, so no reduction is involved.
    pub fn is_owner_routed_ep(&self) -> bool {
        self.parallelism == ContractParallelism::ExpertParallel
            && !self.collective_rows.is_empty()
            && self.collective_rows.iter().all(|row| {
                matches!(
                    row.hint,
                    ContractCollectiveHint::OwnerRowGather {
                        kind: ContractAxis::Ep
                    }
                )
            })
    }
}

/// Immutable, fully validated expert table. It owns CPU metadata only.
///
/// A process-local generation is part of the identity. It prevents an old
/// cache/binding from becoming valid again after an allocator reuses the
/// table vector's address.
#[derive(Debug, PartialEq, Eq)]
pub struct ExpertTable {
    identity: u64,
    experts: Vec<ExpertMetadata>,
    contract: Option<ExpertExecutionContract>,
    /// First record of each distinct projection layout (dtype, basis and shape
    /// of each gate/up/down source), and per record the first record of its
    /// layout: a per-call shape/dtype check of the first records decides every
    /// record (one for a uniform table, two for an MQ4 + cold-codec slab layer).
    layout_reps: Vec<usize>,
    layout_rep_of: Vec<usize>,
}

impl ExpertTable {
    pub fn new(experts: Vec<ExpertMetadata>) -> Result<Self, DispatchError> {
        validate_expert_records(&experts)?;
        let identity = NEXT_TABLE_ID.fetch_add(1, Ordering::Relaxed);
        type Layout<'r> = Option<(DType, RotationPlan, &'r [usize])>;
        fn key(s: Option<&ExpertResource>) -> Layout<'_> {
            s.map(|s| (s.dtype(), s.basis(), s.shape()))
        }
        fn layout(record: &ExpertMetadata) -> [Layout<'_>; 4] {
            let r = record.resources();
            [
                key(r.gate_up()),
                key(r.gate()),
                key(r.up()),
                key(Some(r.down())),
            ]
        }
        let mut layout_reps: Vec<usize> = Vec::new();
        let layout_rep_of = experts
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let key = layout(record);
                match layout_reps
                    .iter()
                    .find(|&&rep| layout(&experts[rep]) == key)
                {
                    Some(&rep) => rep,
                    None => {
                        layout_reps.push(index);
                        index
                    }
                }
            })
            .collect();
        Ok(Self {
            identity,
            experts,
            contract: None,
            layout_reps,
            layout_rep_of,
        })
    }

    /// Attach the deterministic execution contract adapted from the sealed
    /// runtime plan. The contract's per-expert owner/slot map must agree
    /// with the table records exactly; a contract from another plan (or
    /// another group/layer) is rejected here, before any rank binds.
    pub fn with_execution_contract(
        self,
        contract: ExpertExecutionContract,
    ) -> Result<Self, DispatchError> {
        if contract.owner_ranks().len() != self.experts.len()
            || contract.local_slots().len() != self.experts.len()
        {
            return Err(invalid(format!(
                "execution contract covers {} experts, table holds {}",
                contract.owner_ranks().len(),
                self.experts.len()
            )));
        }
        for (index, record) in self.experts.iter().enumerate() {
            if contract.owner_ranks()[index] != record.owner_rank()
                || contract.local_slots()[index] != record.local_slot()
            {
                return Err(invalid(format!(
                    "execution contract owner/slot disagrees with expert {index}"
                )));
            }
        }
        Ok(Self {
            contract: Some(contract),
            ..self
        })
    }

    /// The adapted execution contract, if the runtime sealer attached one.
    /// Tables built without a sealed plan carry no contract.
    pub fn execution_contract(&self) -> Option<&ExpertExecutionContract> {
        self.contract.as_ref()
    }

    pub fn n_experts(&self) -> usize {
        self.experts.len()
    }

    pub fn experts(&self) -> &[ExpertMetadata] {
        &self.experts
    }

    /// Prepare the rank-local lookup once, during model load.  The returned
    /// cache owns all compact metadata needed by call-time binding.
    pub fn prepare_binding(
        &self,
        local_rank: usize,
        rank_count: usize,
        physical_device: i32,
    ) -> Result<ExpertBindingCache, DispatchError> {
        ExpertBindingCache::new(self, local_rank, rank_count, physical_device)
    }
}

/// Identity of one live GPU tensor allocation.
#[derive(Debug, PartialEq, Eq)]
struct LiveTensorIdentity {
    ptr: usize,
    byte_capacity: usize,
    /// Allocation bytes past the tensor's logical shape (see
    /// [`dtype_tag_tail_bytes`]); zero for every other resource.
    tail: usize,
    shape: Box<[usize]>,
    dtype: DType,
}

impl LiveTensorIdentity {
    fn capture(tensor: &GpuTensor, name: &str) -> Result<Self, DispatchError> {
        Self::capture_with_tail(tensor, name, 0)
    }

    fn capture_with_tail(
        tensor: &GpuTensor,
        name: &str,
        tail: usize,
    ) -> Result<Self, DispatchError> {
        let tensor_bytes = tensor_capacity_bytes(tensor)?;
        let byte_capacity = tensor.buf.size();
        if byte_capacity != tensor_bytes + tail {
            return Err(invalid(format!(
                "{name} buffer capacity {byte_capacity} does not equal tensor capacity {tensor_bytes} + tail {tail}"
            )));
        }
        Ok(Self {
            ptr: tensor.buf.as_ptr() as usize,
            byte_capacity,
            tail,
            shape: tensor.shape.clone().into_boxed_slice(),
            dtype: tensor.dtype,
        })
    }

    fn matches(&self, tensor: &GpuTensor, name: &str) -> Result<(), DispatchError> {
        // Capture already proved shape×dtype == byte_capacity. Exact descriptor
        // equality preserves every check without recomputing the product.
        if tensor.buf.as_ptr() as usize == self.ptr
            && tensor.buf.size() == self.byte_capacity
            && tensor.dtype == self.dtype
            && tensor.shape.as_slice() == self.shape.as_ref()
        {
            return Ok(());
        }
        let tensor_bytes = tensor_capacity_bytes(tensor)?;
        let byte_capacity = tensor.buf.size();
        if self.ptr != tensor.buf.as_ptr() as usize {
            return Err(invalid(format!("{name} live buffer identity differs")));
        }
        if self.byte_capacity != byte_capacity || byte_capacity != tensor_bytes + self.tail {
            return Err(invalid(format!(
                "{name} live buffer capacity {byte_capacity} differs from bound {}",
                self.byte_capacity
            )));
        }
        if self.dtype != tensor.dtype
            || self.shape.len() != tensor.shape.len()
            || self
                .shape
                .iter()
                .copied()
                .zip(tensor.shape.iter().copied())
                .any(|(expected, actual)| expected != actual)
        {
            return Err(invalid(format!(
                "{name} live tensor dtype/shape differs from the bound resource"
            )));
        }
        Ok(())
    }
}

/// Identity of one live [`WeightRef`] returned by [`RoutedExpertWeights`].
#[derive(Debug, PartialEq, Eq)]
struct LiveWeightIdentity {
    buffer: LiveTensorIdentity,
    dtype: DType,
    m: usize,
    k: usize,
    row_stride: usize,
}

impl LiveWeightIdentity {
    fn capture(
        weight: &crate::families::gemv::WeightRef<'_>,
        name: &str,
    ) -> Result<Self, DispatchError> {
        Ok(Self {
            buffer: LiveTensorIdentity::capture(weight.buf, name)?,
            dtype: weight.dtype,
            m: weight.m,
            k: weight.k,
            row_stride: weight.row_stride,
        })
    }

    fn matches(
        &self,
        weight: &crate::families::gemv::WeightRef<'_>,
        name: &str,
    ) -> Result<(), DispatchError> {
        self.buffer.matches(weight.buf, name)?;
        if self.dtype != weight.dtype
            || self.m != weight.m
            || self.k != weight.k
            || self.row_stride != weight.row_stride
        {
            return Err(invalid(format!(
                "{name} live dtype/shape/stride differs from the bound resource"
            )));
        }
        Ok(())
    }
}

/// Checked identities for all live resources published by one MoE owner.
///
/// `mapping_fingerprint` retains a deterministic hex digest of the exact
/// global-entry-to-buffer mapping proven at bind time (owned entries plus
/// zero-dummy entries, table identities, and AWQ/tag presence). It travels
/// with the tensor identities so a later slice can prove which mapping a
/// sealed call was authorized under.
#[derive(Debug, PartialEq, Eq)]
struct LiveMoeBinding {
    table_identity: u64,
    table_ptr: usize,
    table_len: usize,
    experts: Box<[(LiveWeightIdentity, LiveWeightIdentity)]>,
    gate_up_ptrs: LiveTensorIdentity,
    down_ptrs: LiveTensorIdentity,
    down_awq_ptrs: Option<LiveTensorIdentity>,
    dtype_tags: Option<LiveTensorIdentity>,
    mapping_fingerprint: String,
    /// [`RoutedExpertWeights::immutable_identity`] of the bound expert set.
    source_identity: Option<u64>,
    /// Fixed canonical/owner/table/pool capability, independent of publication.
    mutable_residency: Option<MutableExpertResidency>,
    /// `experts[i].0/.1.buffer.ptr`, contiguous: the per-call host pointer
    /// entry check compares whole slices.
    gate_up_entries: Box<[usize]>,
    down_entries: Box<[usize]>,
    /// Explicit per-expert tier identity the bound expert set carried
    /// ([`RoutedExpertWeights::tier_identity`]); `None` for every legacy
    /// layer. Its owner keepalive is retained for as long as this binding
    /// lives.
    tier: Option<ExpertTierIdentity>,
}

/// The live gate/up and down buffer pointers of `experts`, in order.
/// For `NL34` / `NL234` mixed-precision experts (recorded on the table's resource dtype),
/// bits `[1:0]` carry the codec tag (`0` = NL3 54 B/128, `1` = NL4 70 B/128, `2` = NL2 38 B/128).
fn live_entry_ptr(w: &LiveWeightIdentity, is_nl34: bool, is_nl234: bool) -> usize {
    let nl3_bytes = w.m.saturating_mul(w.k / 128).saturating_mul(54);
    let tag = if is_nl234 {
        if w.buffer.byte_capacity > nl3_bytes {
            1usize
        } else if w.buffer.byte_capacity < nl3_bytes {
            2usize
        } else {
            0usize
        }
    } else if is_nl34 && w.buffer.byte_capacity > nl3_bytes {
        1usize
    } else {
        0usize
    };
    w.buffer.ptr | tag
}

fn live_entry_ptrs(
    table: &ExpertTable,
    experts: &[(LiveWeightIdentity, LiveWeightIdentity)],
) -> (Box<[usize]>, Box<[usize]>) {
    (
        experts
            .iter()
            .enumerate()
            .map(|(i, (gate_up, _))| {
                let dt = table
                    .experts
                    .get(i)
                    .and_then(|m| m.resources().gate_up())
                    .map(|r| r.dtype());
                live_entry_ptr(
                    gate_up,
                    dt.is_some_and(DType::is_nl34),
                    dt.is_some_and(DType::is_nl234),
                )
            })
            .collect(),
        experts
            .iter()
            .enumerate()
            .map(|(i, (_, down))| {
                let dt = table.experts.get(i).map(|m| m.resources().down().dtype());
                live_entry_ptr(
                    down,
                    dt.is_some_and(DType::is_nl34),
                    dt.is_some_and(DType::is_nl234),
                )
            })
            .collect(),
    )
}

/// One live expert projection pair borrowed for a compact bind: either an
/// owned local expert (in local-slot order) or an owned zero dummy backing
/// non-owned global entries. The struct borrows the caller's tensors; the
/// bind retains identities only, never the tensors themselves.
pub struct CompactLiveWeight<'a> {
    pub gate_up: crate::families::gemv::WeightRef<'a>,
    pub down: crate::families::gemv::WeightRef<'a>,
}

/// `ExpertResource::source_fingerprint` of an expert-slab layer's resident views.
pub const SLAB_RESOURCE_FORMAT: &str = "qwen4-resident-slab-v1";

/// Neutral plain data a layer's retained-route identities derive from (no
/// arch-private types, so loaders outside this crate can build it too).
#[derive(Clone, Debug)]
pub struct RetainedRouteInputs<'a> {
    pub layer: u32,
    /// Stable id of the layer's expert table (`ExpertTable` identity).
    pub table_identity: u64,
    /// The live binding's pointer-level mapping fingerprint.
    pub mapping_fingerprint: &'a str,
    /// `Some` on an expert-slab layer: the codec byte of every expert
    /// (`0` = MQ4, `1` = W3, `3` = E8P-I4, `255` = unknown; W2 is never a slab codec).
    pub codecs: Option<&'a [u8]>,
    /// `(device address, bytes)` of the gate/up and down pointer tables and of
    /// the layer's codec-tag tensor, when it has one.
    pub gate_up_table: (u64, u64),
    pub down_table: (u64, u64),
    pub tag_table: Option<(u64, u64)>,
    /// Generation of the bound expert set (the arena set); `0` when none.
    pub owner_generation: u64,
    /// `Some` on an explicit per-expert tier layer: generation, logical
    /// digest, per-expert placement (so the layer host bit), codecs and the
    /// frozen pointer-table mirrors all move the identity. `None` keeps the
    /// legacy/slab identity byte-identical.
    pub tier: Option<&'a ExpertTierIdentity>,
    /// `Some` when the bound expert set carries the mutable placement
    /// capability: its construction-stable identity (canonical views, owner
    /// generation, table addresses/extents and pool topology; never the
    /// published entries, slot tickets or epoch). It replaces
    /// `mapping_fingerprint` and the tier's frozen placement, host-bit and
    /// pointer-mirror digests, so an authorized remap keeps the identity while a
    /// canonical, generation, table or pool change breaks it. A stable identity
    /// is never launch authority (see `validate_retained_moe_binding`). `None`
    /// keeps every static identity byte-identical.
    pub mutable_stable_identity: Option<&'a str>,
}

/// The exact `(key, identity)` pairs a layer passes to
/// `ReplayController::note_route_identity` (and that the top-level validation
/// before a retained replay compares). A legacy layer yields its one
/// `(table identity, mapping fingerprint)` pair, byte-identical to before; a
/// slab layer's pair also carries the route profile, the per-expert codec
/// digest and the arena generation, and a second pair keyed by the layer binds
/// the tables, codec digest and generation separately.
pub fn retained_route_identities(input: &RetainedRouteInputs<'_>) -> Vec<(u64, String)> {
    let stable = input.mutable_stable_identity.map(|identity| {
        format!(
            "mutable-route/v1|canon={:016x}",
            fnv1a_u64(identity.as_bytes())
        )
    });
    let base = stable.as_deref().unwrap_or(input.mapping_fingerprint);
    let suffix = input.tier.map_or_else(String::new, |tier| {
        if stable.is_some() {
            tier_stable_identity_suffix(tier)
        } else {
            tier_identity_suffix(tier)
        }
    });
    let tags = input.tag_table.map_or_else(
        || "none".to_owned(),
        |(ptr, bytes)| format!("{ptr:x}:{bytes}"),
    );
    let Some(codecs) = input.codecs else {
        if input.tier.is_none() && stable.is_none() {
            return vec![(input.table_identity, input.mapping_fingerprint.to_owned())];
        }
        let kind = if stable.is_some() {
            "mutable-layer/v1"
        } else {
            "tier-layer/v1"
        };
        let layer_key =
            fnv1a_u64(format!("{kind}|{}|{}", input.layer, input.table_identity).as_bytes())
                | (1 << 63);
        return vec![
            (input.table_identity, format!("{base}{suffix}")),
            (
                layer_key,
                format!(
                    "{kind}|layer={}|gu={:x}:{}|dn={:x}:{}|tags={tags}|gen={}{suffix}",
                    input.layer,
                    input.gate_up_table.0,
                    input.gate_up_table.1,
                    input.down_table.0,
                    input.down_table.1,
                    input.owner_generation
                ),
            ),
        ];
    };
    let codec = fnv1a_u64(codecs);
    let layer_key =
        fnv1a_u64(format!("slab-layer/v1|{}|{}", input.layer, input.table_identity).as_bytes())
            | (1 << 63);
    vec![
        (
            input.table_identity,
            format!(
                "{}|slab-v1|codec={codec:016x}|gen={}{suffix}",
                base, input.owner_generation
            ),
        ),
        (
            layer_key,
            format!(
                "slab-layer/v1|layer={}|profile=slab-codec-grouped|codec={codec:016x}|gu={:x}:{}|dn={:x}:{}|tags={tags}|gen={}{suffix}",
                input.layer,
                input.gate_up_table.0,
                input.gate_up_table.1,
                input.down_table.0,
                input.down_table.1,
                input.owner_generation
            ),
        ),
    ]
}

/// Canonical identity suffix of an explicit tier layer: owner generation,
/// logical digest, the layer-wide host bit, and digests of the per-expert
/// placement, codec and frozen pointer-table mirrors.
fn tier_identity_suffix(tier: &ExpertTierIdentity) -> String {
    let digest = logical_digest_hex(tier);
    let entry_hash = |entries: &[usize]| {
        let bytes: Vec<u8> = entries
            .iter()
            .flat_map(|entry| (*entry as u64).to_le_bytes())
            .collect();
        fnv1a_u64(&bytes)
    };
    format!(
        "|tier-v1|gen={}|digest={digest}|host={}|place={:016x}|codec={:016x}|gu={:016x}|dn={:016x}",
        tier.generation(),
        u8::from(tier.any_host()),
        fnv1a_u64(tier.placement()),
        fnv1a_u64(tier.codecs()),
        entry_hash(tier.gate_up_entries()),
        entry_hash(tier.down_entries()),
    )
}

/// The identity suffix of a tier under the mutable capability: owner
/// generation, logical digest and codecs only. Placement, the layer host bit
/// and the frozen pointer-table mirrors describe the current mapping, not the
/// canonical experts, so a remap must not move the identity.
fn tier_stable_identity_suffix(tier: &ExpertTierIdentity) -> String {
    format!(
        "|tier-stable-v1|gen={}|digest={}|codec={:016x}",
        tier.generation(),
        logical_digest_hex(tier),
        fnv1a_u64(tier.codecs()),
    )
}

fn logical_digest_hex(tier: &ExpertTierIdentity) -> String {
    let mut digest = String::with_capacity(64);
    for byte in tier.logical_digest() {
        digest.push_str(&format!("{byte:02x}"));
    }
    digest
}

/// Codec byte of an expert's down dtype: `0` = MQ4, `1` = W3, `3` = E8P-I4,
/// `255` = unknown.
fn expert_codec_byte(down: DType) -> u8 {
    match down.shipped_layout() {
        DType::MQ4G128V2 => 0,
        DType::MQ3I4G128R128 => 1,
        DType::E8PI4G128R128 => 3,
        _ => 255,
    }
}

/// A tier identity must describe exactly this table: one placement and codec
/// per expert, each codec the one the expert's sealed down dtype implies.
fn validate_tier_binding(
    table: &ExpertTable,
    tier: &ExpertTierIdentity,
) -> Result<(), DispatchError> {
    let n_experts = table.n_experts();
    if tier.placement().len() != n_experts {
        return Err(invalid(format!(
            "expert tier identity covers {} experts, expected {n_experts}",
            tier.placement().len()
        )));
    }
    for (index, expert) in table.experts().iter().enumerate() {
        let expected = expert_codec_byte(expert.resources().down().dtype());
        if tier.codecs()[index] != expected {
            return Err(invalid(format!(
                "expert {index} tier codec {} differs from the sealed down dtype codec {expected}",
                tier.codecs()[index]
            )));
        }
    }
    Ok(())
}

/// The live call's tier identity must be the bound one: same owner
/// generation, logical digest, placement, codecs, pointer-table content and
/// the very same owner retention.
fn check_tier_identity(
    expected: &ExpertTierIdentity,
    actual: &ExpertTierIdentity,
) -> Result<(), DispatchError> {
    if expected == actual {
        return Ok(());
    }
    let field = if expected.generation() != actual.generation() {
        "owner generation"
    } else if expected.logical_digest() != actual.logical_digest() {
        "logical digest"
    } else if expected.placement() != actual.placement() {
        "placement"
    } else if expected.codecs() != actual.codecs() {
        "codec table"
    } else if expected.gate_up_entries() != actual.gate_up_entries() {
        "gate/up pointer entries"
    } else if expected.down_entries() != actual.down_entries() {
        "down pointer entries"
    } else {
        "owner retention"
    };
    Err(invalid(format!(
        "live expert tier identity differs from the bound identity: {field} \
         (generation {} bound, {} live)",
        expected.generation(),
        actual.generation()
    )))
}

/// Reject a cache/table generation mismatch before any bind work.
fn check_cache_table(cache: &ExpertBindingCache, table: &ExpertTable) -> Result<(), DispatchError> {
    if cache.table_identity != table.identity
        || cache.table_ptr != table.experts.as_ptr() as usize
        || cache.table_len != table.experts.len()
    {
        return Err(invalid(
            "expert binding cache belongs to a different expert table",
        ));
    }
    Ok(())
}

/// FNV-1a-64 over bytes. The canonical rendering (not this hash) carries
/// determinism; the hash only compacts it for retention and comparison.
fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// FNV-1a hex digest over one canonical rendering. The rendering (not this
/// hash) carries the determinism; the hash only compacts it for retention.
fn fingerprint_hex(canonical: &str) -> String {
    format!("{:016x}", fnv1a_u64(canonical.as_bytes()))
}

/// Device address of the buffer behind a borrowed live weight.
fn weight_buf_ptr(weight: &crate::families::gemv::WeightRef<'_>) -> usize {
    weight.buf.buf.as_ptr() as usize
}

/// Owned, immutable load-time binding proof for one logical rank.
///
/// The cache owns no GPU allocation. Before a model is published, its owner
/// must call [`ExpertBindingCache::bind_live`] with the exact post-upload
/// routed weights and table tensors. Only then can a forward call borrow it
/// through [`BoundMoeExperts::from_cache`].
#[derive(Debug, PartialEq, Eq)]
pub struct ExpertBindingCache {
    table_identity: u64,
    table_ptr: usize,
    table_len: usize,
    local_rank: usize,
    rank_count: usize,
    physical_device: i32,
    global_to_local: Box<[Option<usize>]>,
    local_expert_ids: Box<[usize]>,
    live: Option<LiveMoeBinding>,
}

impl ExpertBindingCache {
    /// The retained-route `(key, identity)` pairs of this live binding for
    /// `layer` ([`retained_route_identities`]), derived from the table's
    /// per-expert dtypes and the live tensor identities. The one derivation
    /// both the per-call note and the top-level replay validation use.
    pub fn retained_route_identities(
        &self,
        table: &ExpertTable,
        layer: u32,
    ) -> Result<Vec<(u64, String)>, DispatchError> {
        check_cache_table(self, table)?;
        let live = self
            .live
            .as_ref()
            .ok_or_else(|| invalid("expert binding cache has no live resource binding"))?;
        let slab = table.experts().first().is_some_and(|expert| {
            expert
                .resources()
                .gate_up()
                .is_some_and(|resource| resource.source_fingerprint() == SLAB_RESOURCE_FORMAT)
        });
        let codecs: Option<Vec<u8>> = slab.then(|| {
            table
                .experts()
                .iter()
                .map(|expert| expert_codec_byte(expert.resources().down().dtype()))
                .collect()
        });
        Ok(retained_route_identities(&RetainedRouteInputs {
            layer,
            table_identity: live.table_identity,
            mapping_fingerprint: &live.mapping_fingerprint,
            codecs: codecs.as_deref(),
            gate_up_table: (
                live.gate_up_ptrs.ptr as u64,
                live.gate_up_ptrs.byte_capacity as u64,
            ),
            down_table: (
                live.down_ptrs.ptr as u64,
                live.down_ptrs.byte_capacity as u64,
            ),
            tag_table: live
                .dtype_tags
                .as_ref()
                .map(|tags| (tags.ptr as u64, tags.byte_capacity as u64)),
            tier: live.tier.as_ref(),
            owner_generation: live.tier.as_ref().map_or(
                live.source_identity.unwrap_or(0),
                ExpertTierIdentity::generation,
            ),
            mutable_stable_identity: live
                .mutable_residency
                .as_ref()
                .map(MutableExpertResidency::stable_fingerprint),
        }))
    }

    /// The mutable placement capability this cache was bound with, if any.
    pub fn mutable_residency(&self) -> Option<&MutableExpertResidency> {
        self.live
            .as_ref()
            .and_then(|live| live.mutable_residency.as_ref())
    }

    /// The explicit tier identity this cache was bound with, if any.
    pub fn tier_identity(&self) -> Option<&ExpertTierIdentity> {
        self.live.as_ref().and_then(|live| live.tier.as_ref())
    }

    /// The tier owner retention bound into this cache. Anything that keeps
    /// the cache's tables or tapes alive (captured graphs, retained bodies)
    /// must hold it until its GPU work is retired.
    pub fn tier_keepalive(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.live
            .as_ref()
            .and_then(|live| live.mutable_residency.as_ref())
            .map(MutableExpertResidency::keepalive)
            .or_else(|| self.tier_identity().map(|tier| tier.keepalive().clone()))
    }

    pub fn new(
        table: &ExpertTable,
        local_rank: usize,
        rank_count: usize,
        physical_device: i32,
    ) -> Result<Self, DispatchError> {
        if rank_count == 0 {
            return Err(invalid("expert rank count is zero"));
        }
        if local_rank >= rank_count {
            return Err(invalid(format!(
                "local expert rank {local_rank} is outside rank count {rank_count}"
            )));
        }
        if physical_device < 0 {
            return Err(invalid(format!(
                "physical device id {physical_device} is invalid"
            )));
        }

        let mut global_to_local = vec![None; table.experts.len()];
        let mut slot_ordered: Vec<(usize, usize)> = Vec::new();
        for record in &table.experts {
            if record.owner_rank() >= rank_count {
                return Err(invalid(format!(
                    "expert {} owner rank {} is outside rank count {rank_count}",
                    record.global_id(),
                    record.owner_rank()
                )));
            }
            if record.owner_rank() == local_rank {
                global_to_local[record.global_id()] = Some(record.local_slot());
                slot_ordered.push((record.local_slot(), record.global_id()));
            }
        }
        // Local experts are ordered by the sealed `local_slot`, never by
        // inferred global id order. The slots must still be compact
        // (`0..owned`), so a plan-mapped local tensor always sits at its
        // slot index.
        slot_ordered.sort();
        for (expected, (slot, global_id)) in slot_ordered.iter().copied().enumerate() {
            if slot != expected {
                return Err(invalid(format!(
                    "local expert slots must be compact and ordered: expert {global_id} has slot {slot}, expected {expected}"
                )));
            }
        }
        let local_expert_ids: Vec<usize> = slot_ordered
            .into_iter()
            .map(|(_, global_id)| global_id)
            .collect();

        Ok(Self {
            table_identity: table.identity,
            table_ptr: table.experts.as_ptr() as usize,
            table_len: table.experts.len(),
            local_rank,
            rank_count,
            physical_device,
            global_to_local: global_to_local.into_boxed_slice(),
            local_expert_ids: local_expert_ids.into_boxed_slice(),
            live: None,
        })
    }
    /// Bind the exact resources published by the model owner after allocation
    /// and pointer-table upload. The descriptor stores identities only; it
    /// does not retain GPU owners or perform a copy/download.
    ///
    /// This operation is intentionally one-shot. A reload must construct a
    /// fresh cache, so an old binding cannot be silently repointed at a new
    /// same-capacity allocation.
    pub fn bind_live(
        &mut self,
        table: &ExpertTable,
        routed_experts: &dyn RoutedExpertWeights,
        gate_up_ptrs: &GpuTensor,
        down_ptrs: &GpuTensor,
        down_awq_ptrs: Option<&GpuTensor>,
        dtype_tags: Option<&GpuTensor>,
    ) -> Result<(), DispatchError> {
        check_cache_table(self, table)?;
        if routed_experts.mutable_residency().is_some() && self.rank_count != 1 {
            return Err(invalid("mutable residency binding requires a single rank"));
        }
        if self.live.is_some() {
            return Err(invalid("expert live resources are already bound"));
        }
        let live = build_live_binding(
            table,
            routed_experts,
            gate_up_ptrs,
            down_ptrs,
            down_awq_ptrs,
            dtype_tags,
        )?;
        self.live = Some(live);
        Ok(())
    }

    /// Bind the compact expert-parallel resources owned by this rank.
    ///
    /// This sits alongside (never replaces) [`ExpertBindingCache::bind_live`],
    /// which binds Single-owner and owner-routed tables. The caller passes the owned local
    /// experts **in local-slot order**, the exact host pointer entries that
    /// were uploaded to each global `[n_experts]` pointer table, descriptors
    /// for the owned zero dummies backing non-owned entries, and the GPU
    /// table tensors themselves.
    ///
    /// The bind verifies, before anything is retained:
    /// * every owned global entry points to its plan-mapped local tensor
    ///   (slot order included: local expert `i` must own the global id at
    ///   local slot `i`);
    /// * every non-owned global entry points to an owned zero dummy whose
    ///   gate/up (respectively down) geometry is layout-compatible with
    ///   that expert's sealed metadata;
    /// * AWQ/tag table presence and capacity match the sealed mixed-dtype
    ///   policy, and the GPU table tensors have exact identity/capacity;
    /// * the executing device equals the cache's sealed physical device.
    ///
    /// Like [`ExpertBindingCache::bind_live`] this is one-shot and stores
    /// identities only. The mapping fingerprint is retained alongside the
    /// tensor identities. Owner-routed EP tables bound through
    /// [`ExpertBindingCache::bind_live`] instead get their residency proof
    /// from the model owner before the bind (Qwen4: every table entry is
    /// checked against its sealed owner and slot in the layer runtime build).
    #[allow(clippy::too_many_arguments)]
    pub fn bind_live_compact(
        &mut self,
        table: &ExpertTable,
        local_experts: &[CompactLiveWeight<'_>],
        gate_up_ptr_entries: &[usize],
        down_ptr_entries: &[usize],
        down_awq_ptr_entries: Option<&[usize]>,
        gate_up_ptrs: &GpuTensor,
        down_ptrs: &GpuTensor,
        down_awq_ptrs: Option<&GpuTensor>,
        dtype_tags: Option<&GpuTensor>,
        zero_dummies: &[CompactLiveWeight<'_>],
        device_id: i32,
    ) -> Result<(), DispatchError> {
        check_cache_table(self, table)?;
        if self.live.is_some() {
            return Err(invalid("expert live resources are already bound"));
        }
        if device_id != self.physical_device {
            return Err(invalid(format!(
                "compact bind executing device {device_id} differs from sealed physical device {}",
                self.physical_device
            )));
        }
        let live = build_compact_live_binding(
            table,
            self.local_rank,
            &self.local_expert_ids,
            local_experts,
            gate_up_ptr_entries,
            down_ptr_entries,
            down_awq_ptr_entries,
            gate_up_ptrs,
            down_ptrs,
            down_awq_ptrs,
            dtype_tags,
            zero_dummies,
        )?;
        self.live = Some(live);
        Ok(())
    }

    /// Whether this cache has passed the post-allocation live-resource bind.
    pub fn is_live_bound(&self) -> bool {
        self.live.is_some()
    }

    /// The retained mapping fingerprint from the live bind, if bound. See
    /// [`ExpertBindingCache::bind_live_compact`].
    pub fn mapping_fingerprint(&self) -> Option<&str> {
        self.live
            .as_ref()
            .map(|live| live.mapping_fingerprint.as_str())
    }

    pub fn local_rank(&self) -> usize {
        self.local_rank
    }

    pub fn rank_count(&self) -> usize {
        self.rank_count
    }

    pub fn physical_device(&self) -> i32 {
        self.physical_device
    }

    pub fn local_expert_ids(&self) -> &[usize] {
        &self.local_expert_ids
    }

    pub fn local_slot(&self, global_id: usize) -> Option<usize> {
        self.global_to_local.get(global_id).copied().flatten()
    }
}

/// Borrowed expert metadata bound to one logical rank.  The binding owns no
/// per-call lookup vectors; those live in the load-time cache.
#[derive(Clone, Copy, Debug)]
pub struct BoundMoeExperts<'a> {
    table: &'a ExpertTable,
    cache: &'a ExpertBindingCache,
}

impl<'a> BoundMoeExperts<'a> {
    /// Construct a zero-allocation borrowed view over a validated table/cache
    /// pair.  Pairing a cache with a different table is rejected even when
    /// both happen to have the same expert count.
    pub fn from_cache(
        table: &'a ExpertTable,
        cache: &'a ExpertBindingCache,
    ) -> Result<Self, DispatchError> {
        if cache.table_identity != table.identity
            || cache.table_ptr != table.experts.as_ptr() as usize
            || cache.table_len != table.experts.len()
        {
            return Err(invalid(
                "expert binding cache belongs to a different expert table",
            ));
        }
        let Some(live) = cache.live.as_ref() else {
            return Err(invalid("expert binding cache has no live resource binding"));
        };
        if live.table_identity != cache.table_identity
            || live.table_ptr != cache.table_ptr
            || live.table_len != cache.table_len
        {
            return Err(invalid(
                "expert live resource binding belongs to a different expert table",
            ));
        }
        Ok(Self { table, cache })
    }

    pub fn n_experts(&self) -> usize {
        self.table.experts.len()
    }

    pub fn local_rank(&self) -> usize {
        self.cache.local_rank
    }

    pub fn rank_count(&self) -> usize {
        self.cache.rank_count
    }

    pub fn physical_device(&self) -> i32 {
        self.cache.physical_device
    }

    pub fn records(&self) -> &[ExpertMetadata] {
        &self.table.experts
    }

    /// `(index, record)` of the first record of each distinct layout: the
    /// records that decide a layout-only check (dtype, basis, shape).
    fn layout_reps(&self) -> impl Iterator<Item = (usize, &ExpertMetadata)> {
        self.table
            .layout_reps
            .iter()
            .map(|&index| (index, &self.table.experts[index]))
    }

    /// The deterministic execution contract adapted from the sealed plan, if
    /// the runtime sealer attached one. Read-only: a later slice preflights
    /// the root-routed EP combine against this without mutating the binding.
    pub fn execution_contract(&self) -> Option<&ExpertExecutionContract> {
        self.table.execution_contract()
    }

    /// Load-bound static identity of the adapted execution contract, if
    /// plan-bound. Cheap `u64` equality shared across every rank adapter
    /// bound to the same plan; no per-token rendering or hashing.
    pub fn contract_id(&self) -> Option<u64> {
        self.table.execution_contract().map(|c| c.contract_id())
    }

    pub fn local_expert_ids(&self) -> &[usize] {
        &self.cache.local_expert_ids
    }

    pub fn local_slot(&self, global_id: usize) -> Option<usize> {
        self.cache.local_slot(global_id)
    }

    pub fn expert(&self, global_id: usize) -> Option<&ExpertMetadata> {
        self.table.experts.get(global_id)
    }
}

/// A route result tied to one invocation of one sealed call.
///
/// The fields are private and the type has no public constructor. The
/// production functions that create one are [`produce_prefill_route`],
/// which executes the family-specific router before returning this proof,
/// and [`adopt_prefill_route`], which mints a non-root receipt from a
/// validated [`MoePrefillRouteProducerProof`] after the ordered device
/// transfer. A receipt therefore cannot be made by wrapping an arbitrary
/// pair of device buffers.
pub(super) struct MoeRouteReceipt<'a> {
    invocation: u64,
    protocol: MoeProtocol,
    router: MoeRouterInput,
    n_experts: usize,
    k_top: usize,
    indices: &'a GpuTensor,
    weights: &'a GpuTensor,
    /// Provenance for adopted EP prefill receipts: the root invocation the
    /// route was produced under. `None` for directly produced receipts.
    /// Informational only — attach validation binds invocation, grammar,
    /// router, dimensions, and buffer identities, never this field.
    adopted_from: Option<u64>,
}

impl MoeRouteReceipt<'_> {
    /// Root invocation this receipt was adopted from, if any.
    pub(super) fn adopted_from(&self) -> Option<u64> {
        self.adopted_from
    }
}

/// A fully checked decode or grouped-prefill call. Its fields are private so
/// no caller can inject an alternate expert table, operation order, or combine
/// policy after validation.
pub struct SealedMoeCall<'a> {
    invocation: u64,
    dispatch_ctx: &'a DispatchCtx,
    experts: BoundMoeExperts<'a>,
    protocol: MoeProtocol,
    router: MoeRouterInput,
    contribution: MoeContribution,
    shared: MoeSharedContribution,
    activation: ActivationIdentity,
    selection: MoeKernelSelection,
    params: SealedParams<'a>,
    route_receipt: Option<MoeRouteReceipt<'a>>,
    /// The remaining row calls and the all-row scratch of a batched-rows layer program
    /// ([`SealedMoeCall::batched_rows`]); `None` for every other call.
    batched: Option<Box<BatchedRows<'a>>>,
}

/// The all-row layer scratch a batched-rows layer program ([`SealedMoeCall::batched_rows`])
/// writes once for every row. Row `r` of each tensor is the region the call of row `r` binds
/// as its own view (offset by `r` rows; row 0 binds the tensor whole), so a stage that runs once
/// for all rows leaves exactly what each row call's later stages read, and a stage that runs
/// after all rows reads what each row call left.
pub struct BatchedRowViews<'a> {
    pub rows: usize,
    /// The provided natural activation, `[rows, hidden]`.
    pub x_norm: &'a GpuTensor,
    /// The F32 FWHT256 basis of `x_norm`, `[rows, hidden]`.
    pub x_rot: &'a GpuTensor,
    /// The router logits, `[rows, n_exp]`.
    pub router_logits: &'a GpuTensor,
    /// The shared-expert selector scalars, `[rows]`.
    pub scalar: &'a GpuTensor,
    /// The shared gate and up projections, `[rows, shared_intermediate]`.
    pub shared_gate: &'a GpuTensor,
    pub shared_up: &'a GpuTensor,
    /// The shared activation, `[rows, shared_intermediate]`.
    pub shared_hidden: &'a GpuTensor,
    /// The shared down projection, `[rows, hidden]`.
    pub shared_out: &'a GpuTensor,
    /// The routed accumulator every row combines into and the shared tail adds to,
    /// `[rows, hidden]`.
    pub x_residual: &'a GpuTensor,
    /// The routed top-k ids (i32) and weights (F32), `[rows, 8]`.
    pub topk_indices: &'a GpuTensor,
    pub topk_weights: &'a GpuTensor,
    /// The routed gate and up rows, `[rows, 8, moe_intermediate]`.
    pub gate_batch: &'a GpuTensor,
    pub up_batch: &'a GpuTensor,
    /// The routed down's expanded slot parts, `[rows, 8, hidden]` F32 scratch (the
    /// expert-deduplicating down's stage A output; the singleton down does not read it).
    pub down_expanded: &'a GpuTensor,
}

pub(super) struct BatchedRows<'a> {
    /// Rows `1..R`; the call that carries this record is row 0.
    pub(super) rest: Vec<SealedMoeCall<'a>>,
    pub(super) wide: BatchedRowViews<'a>,
}

impl<'a> SealedMoeCall<'a> {
    /// The R single-row decode calls of one layer (`rows[r]` is row `r`) as ONE call: one
    /// all-row FWHT256, one all-row gate side (router, selector, shared gate and up), then per
    /// row, in order, the singleton's router top-k, routed gate/up, routed activation, routed
    /// down and combine, then one all-row shared activation, shared down and scaled add. Every
    /// per-row stage is the AR singleton's own export (each row call is sealed as the AR forward
    /// seals its one row); the three batched stages are the row-independent launches the
    /// singleton's one-row twins are bitwise (`gemv_q8g_multi`, `gemv_q8g_rows`, row-wise
    /// `rotate_x_mq_batched` and `bf16_scaled_add_batched`).
    ///
    /// Refused, before any launch exists, unless every row call is such a singleton and the row
    /// views are those of `wide` ([`moe_program::batched_rows::validate`]); there is no fallback
    /// to another program.
    pub fn batched_rows(
        rows: Vec<SealedMoeCall<'a>>,
        wide: BatchedRowViews<'a>,
    ) -> Result<SealedMoeCall<'a>, DispatchError> {
        moe_program::batched_rows::validate(&rows, &wide)?;
        let mut rows = rows.into_iter();
        let mut first = rows
            .next()
            .ok_or_else(|| invalid("batched MoE rows: no row calls"))?;
        first.batched = Some(Box::new(BatchedRows {
            rest: rows.collect(),
            wide,
        }));
        Ok(first)
    }

    pub(super) fn batched(&self) -> Option<&BatchedRows<'a>> {
        self.batched.as_deref()
    }
}

enum SealedParams<'a> {
    Decode(MoeParams<'a>),
    Prefill(MoePrefillParams<'a>),
}

impl SealedMoeCall<'_> {
    pub fn invocation(&self) -> u64 {
        self.invocation
    }
    pub(super) fn dispatch_ctx(&self) -> &DispatchCtx {
        self.dispatch_ctx
    }

    pub(super) fn kernel_selection(&self) -> &MoeKernelSelection {
        &self.selection
    }

    pub fn protocol(&self) -> MoeProtocol {
        self.protocol
    }

    pub fn router_input(&self) -> MoeRouterInput {
        self.router
    }

    pub fn contribution(&self) -> MoeContribution {
        self.contribution
    }

    /// Lab only: the static kernel selection of this call as text (decode
    /// resolution, or the grouped-prefill route with its verify flags), so a
    /// test can name the route a sealed call actually took.
    #[cfg(feature = "test-utils")]
    pub fn lab_route_label(&self) -> String {
        match &self.selection {
            MoeKernelSelection::Decode(d) => format!("decode {d:?}"),
            MoeKernelSelection::Prefill(p) => format!(
                "prefill route={:?} path2={} coalesced_verify={} grouped_fp16={} path2_m_total={} expert_iu4_numerics={:?}",
                p.route,
                p.resolution.use_path2,
                p.coalesced_verify,
                p.force_mq4_grouped_fp16,
                p.path2_m_total,
                self.prefill_params()
                    .and_then(|params| params.expert_iu4.map(|(spec, _)| spec.numerics))
            ),
        }
    }

    pub fn shared_contribution(&self) -> MoeSharedContribution {
        self.shared
    }

    pub fn activation(&self) -> ActivationIdentity {
        self.activation
    }

    pub fn experts(&self) -> &BoundMoeExperts<'_> {
        &self.experts
    }

    /// Fold the gathered per-slot expert outputs into the root partial using
    /// the same slot-order combine kernel as the single-device path.
    pub fn execute_ep_slot_combine(&self, gpu: &mut Gpu) -> Result<(), DispatchError> {
        self.validate_for_gpu(gpu)?;
        if self.experts.rank_count() <= 1
            || self.experts.local_rank() != 0
            || self.contribution != MoeContribution::ZeroedPartial
            || self.shared == MoeSharedContribution::None
        {
            return Err(invalid(
                "EP slot combine requires a compact root call with a zeroed partial",
            ));
        }
        match (&self.params, self.router) {
            (SealedParams::Decode(params), MoeRouterInput::SoftmaxTopK)
                if params.ep_mode == MoeEpMode::RootRoutedPartial
                    && params.routed_out.is_some() => {}
            (SealedParams::Prefill(params), MoeRouterInput::SoftmaxTopK)
                if matches!(params.prelude.route, PrefillRouteMode::ProduceRoot { .. })
                    && params.routed_out.is_some() => {}
            _ => {
                return Err(invalid(
                    "EP slot combine requires the root-produced route and routed_out",
                ));
            }
        }
        moe_program::execute_ep_slot_combine(gpu, self)
    }

    pub fn decode_params(&self) -> Option<&MoeParams<'_>> {
        match &self.params {
            SealedParams::Decode(params) => Some(params),
            SealedParams::Prefill(_) => None,
        }
    }

    pub fn prefill_params(&self) -> Option<&MoePrefillParams<'_>> {
        match &self.params {
            SealedParams::Decode(_) => None,
            SealedParams::Prefill(params) => Some(params),
        }
    }

    /// Export the decode route-producer proof for this validated root call.
    /// Only admits a sealed root SoftmaxTopK [`MoeEpMode::RootRoutedPartial`]
    /// decode call: plan-bound root rank under the root-routed contract
    /// with a concrete contract layer matching `params.layer_idx`. The
    /// arch-side `ep_run_moe_root` hook calls this only after successful
    /// enqueue. The proof carries no tokens, buffers, or hashes — it is
    /// sealer-issued authorization, and its private fields cannot be
    /// fabricated through any public constructor.
    pub fn ep_route_producer_proof(&self) -> Result<MoeRouteProducerProof, DispatchError> {
        let params = self.decode_params().ok_or_else(|| {
            invalid("route producer proof requires a decode call; refusing before launch")
        })?;
        if self.protocol != MoeProtocol::IndexedDecode || self.router != MoeRouterInput::SoftmaxTopK
        {
            return Err(invalid(
                "route producer proof requires a validated root SoftmaxTopK call; refusing before launch",
            ));
        }
        if params.ep_mode != MoeEpMode::RootRoutedPartial {
            return Err(invalid(
                "route producer proof requires RootRoutedPartial mode; refusing before launch",
            ));
        }
        if self.experts.local_rank() != 0 {
            return Err(invalid(
                "route producer proof requires the root rank; refusing before launch",
            ));
        }
        let contract = self.experts.execution_contract().ok_or_else(|| {
            invalid("route producer proof requires a plan-bound execution contract; refusing before launch")
        })?;
        if !contract.is_root_routed_ep() {
            return Err(invalid(format!(
                "route producer proof requires the root-routed execution contract, got '{}'; refusing before launch",
                contract.execution()
            )));
        }
        let contract_layer = contract.layer().ok_or_else(|| {
            invalid(
                "route producer proof requires a concrete contract layer; refusing before launch",
            )
        })?;
        if contract_layer != params.layer_idx as usize {
            return Err(invalid(format!(
                "route producer proof layer {contract_layer} disagrees with params.layer_idx {}; refusing before launch",
                params.layer_idx
            )));
        }
        Ok(MoeRouteProducerProof {
            contract_id: contract.contract_id(),
            layer: contract_layer,
            k: params.k,
            n_exp: params.n_exp,
        })
    }

    pub(super) fn prefill_route_producer_proof_for_receipt(
        &self,
        receipt: &MoeRouteReceipt<'_>,
    ) -> Result<MoePrefillRouteProducerProof, DispatchError> {
        let params = self.prefill_params().ok_or_else(|| {
            invalid("prefill route producer proof requires a prefill call; refusing before launch")
        })?;
        if self.protocol != MoeProtocol::GroupedPrefill {
            return Err(invalid(
                "prefill route producer proof requires a grouped-prefill call; refusing before launch",
            ));
        }
        if self.contribution != MoeContribution::ZeroedPartial {
            return Err(invalid(
                "prefill route producer proof requires the EP routed partial; Single calls cannot produce",
            ));
        }
        if self.experts.local_rank() != 0 {
            return Err(invalid(
                "prefill route producer proof requires the root rank; refusing before launch",
            ));
        }
        let contract = self.experts.execution_contract().ok_or_else(|| {
            invalid("prefill route producer proof requires a plan-bound execution contract; refusing before launch")
        })?;
        self.validate_route_receipt(receipt)?;
        let layer = contract.layer().ok_or_else(|| {
            invalid("prefill route producer proof requires a concrete contract layer; refusing before launch")
        })?;
        Ok(MoePrefillRouteProducerProof {
            contract_id: contract.contract_id(),
            invocation: self.invocation,
            n_tokens: params.batch_size,
            k: params.k_top,
            n_exp: params.n_exp,
            layer,
        })
    }

    pub(super) fn attached_route_stamp(
        &self,
    ) -> Option<(
        u64,
        MoeProtocol,
        MoeRouterInput,
        usize,
        usize,
        usize,
        usize,
        Option<u64>,
    )> {
        self.route_receipt.as_ref().map(|receipt| {
            (
                receipt.invocation,
                receipt.protocol,
                receipt.router,
                receipt.n_experts,
                receipt.k_top,
                std::ptr::addr_of!(*receipt.indices) as usize,
                std::ptr::addr_of!(*receipt.weights) as usize,
                receipt.adopted_from,
            )
        })
    }

    /// Return execution-local metadata for an adopted decode route.  The
    /// route buffers were checked by the EP proof path before publication, so
    /// no producer operation is needed during execution.
    pub(super) fn prebound_route_stamp(
        &self,
    ) -> Option<(
        u64,
        MoeProtocol,
        MoeRouterInput,
        usize,
        usize,
        usize,
        usize,
        Option<u64>,
    )> {
        let router = match self.router {
            MoeRouterInput::PrecomputedSoftmaxTopK | MoeRouterInput::PrecomputedSigmoidTopK => {
                self.router
            }
            _ => return None,
        };
        let SealedParams::Decode(params) = &self.params else {
            return None;
        };
        Some((
            self.invocation,
            self.protocol,
            router,
            params.n_exp,
            params.k,
            std::ptr::addr_of!(*params.topk_indices) as usize,
            std::ptr::addr_of!(*params.topk_weights) as usize,
            None,
        ))
    }
}

impl<'a> SealedMoeCall<'a> {
    fn expected_route_receipt(&self) -> MoeRouteReceipt<'a> {
        let (indices, weights, n_experts, k_top) = match &self.params {
            SealedParams::Decode(params) => (
                params.topk_indices,
                params.topk_weights,
                params.n_exp,
                params.k,
            ),
            SealedParams::Prefill(params) => (
                params.topk_indices,
                params.topk_weights,
                params.n_exp,
                params.k_top,
            ),
        };
        MoeRouteReceipt {
            invocation: self.invocation,
            protocol: self.protocol,
            router: self.router,
            n_experts,
            k_top,
            indices,
            weights,
            adopted_from: None,
        }
    }

    /// Attach the receipt returned by the actual route producer.  A second
    /// producer or a receipt from another invocation is rejected.
    pub(super) fn attach_route_receipt(
        &mut self,
        receipt: MoeRouteReceipt<'a>,
    ) -> Result<(), DispatchError> {
        if self.protocol != MoeProtocol::GroupedPrefill {
            return Err(invalid(
                "route receipts may only be attached to grouped prefill calls",
            ));
        }
        if self.route_receipt.is_some() {
            return Err(invalid("a route receipt is already attached"));
        }
        let expected = self.expected_route_receipt();
        validate_route_receipt_pair(&expected, &receipt)?;
        self.route_receipt = Some(receipt);
        Ok(())
    }

    /// Validate that a producer receipt belongs to this exact invocation and
    /// route-buffer pair.
    pub(super) fn validate_route_receipt(
        &self,
        receipt: &MoeRouteReceipt<'_>,
    ) -> Result<(), DispatchError> {
        let expected = self.expected_route_receipt();
        validate_route_receipt_pair(&expected, receipt)
    }

    /// Check the dynamic device and route proof immediately before execution.
    /// This method contains no allocation and must run before any launch in a
    /// step list.
    pub(crate) fn validate_for_gpu(&self, gpu: &Gpu) -> Result<(), DispatchError> {
        if let Some(batched) = &self.batched {
            for row in &batched.rest {
                row.validate_for_gpu(gpu)?;
            }
        }
        // Single calls run only on rank 0 of 1; root-routed EP calls run
        // on their plan-bound compact rank (root or not). The sealer proved
        // the mode/binding combination; this re-checks the rank shape and
        // the executing device before any launch.
        if self.dispatch_ctx.device_id() != gpu.device_id {
            return Err(invalid(format!(
                "sealed MoE dispatch context device mismatch: context={} executing_gpu={}",
                self.dispatch_ctx.device_id(),
                gpu.device_id
            )));
        }
        if self.dispatch_ctx.arch.arch() != gpu.arch {
            return Err(invalid(format!(
                "sealed MoE dispatch context arch mismatch: context={} executing_gpu={}",
                self.dispatch_ctx.arch.arch(),
                gpu.arch
            )));
        }
        // The eager CPU-cold/GPU-hot split blocks the host between the router
        // and the routed tail, so capture, retained/shadow bodies, PM4/AQL, a
        // canonicalised route width or a grouped (non-F32-slot) down refuse
        // here, before any launch or state mutation of this call.
        match (&self.params, &self.selection) {
            (SealedParams::Decode(params), MoeKernelSelection::Decode(selection))
                if selection.cpu_split =>
            {
                moe_program::validate_split_decode(gpu, params, selection)?;
            }
            (SealedParams::Prefill(params), MoeKernelSelection::Prefill(selection))
                if selection.cpu_split =>
            {
                moe_program::validate_split_prefill_exec(
                    gpu,
                    params,
                    selection,
                    self.dispatch_ctx.cpu_wide_verify(),
                )?;
            }
            _ => {}
        }
        if let MoeKernelSelection::Decode(selection) = &self.selection {
            // The host top-K fallback downloads router output mid-call: neither
            // the multi-step replay capture nor the plain AR hipGraph capture
            // (`capture_mode`) can record it (#1149, hipError 906).
            if !selection.resolution.use_gpu_topk
                && (gpu.graphs.replay.capturing.is_some() || gpu.graphs.capture_mode)
            {
                return Err(DispatchError::UnsupportedVariant {
                    family: "moe",
                    variant: "cpu-topk-fallback-not-capture-safe(set HIPFIRE_GRAPH=0)",
                    arch: "",
                    quant: "",
                });
            }
        }
        match &self.params {
            SealedParams::Decode(params) => match params.ep_mode {
                MoeEpMode::None => require_single_or_owner_routed(&self.experts)?,
                MoeEpMode::RootRoutedPartial => {
                    if self.experts.rank_count() == 0
                        || self.experts.local_rank() >= self.experts.rank_count()
                    {
                        return Err(invalid(format!(
                            "sealed EP MoE execution requires a compact rank (rank={}/{}); refusing before launch",
                            self.experts.local_rank(),
                            self.experts.rank_count()
                        )));
                    }
                    if self.experts.execution_contract().is_none() {
                        return Err(invalid(
                            "sealed EP MoE execution requires a plan-bound execution contract; refusing before launch",
                        ));
                    }
                    // Routed-contrib calls run only on non-root ranks (the
                    // root runs the full routing call that produced the
                    // authoritative IDs). The sealer proved the proof binding;
                    // re-checked here before any launch.
                    if self.router == MoeRouterInput::PrecomputedSoftmaxTopK
                        && self.experts.local_rank() == 0
                    {
                        return Err(invalid(
                            "sealed EP routed-contrib call requires a non-root rank; refusing before launch",
                        ));
                    }
                }
            },
            SealedParams::Prefill(params) => {
                if self.experts.rank_count() == 1 && self.experts.local_rank() == 0 {
                    // Single grouped prefill: unchanged.
                } else if self
                    .experts
                    .execution_contract()
                    .is_some_and(ExpertExecutionContract::is_owner_routed_ep)
                {
                    // Owner-routed EP chunk: the same grouped call on every
                    // rank; non-owned rows come from the exchange (or from
                    // the immutable peer view).
                    require_single_or_owner_routed(&self.experts)?;
                } else if self.experts.execution_contract().is_some() && params.routed_out.is_some()
                {
                    // Compact EP prefill: the routed contribution targets the
                    // zeroed partial while the shared expert stays replicated
                    // in the residual (PerRankResidual). Rank bounds are
                    // re-checked below through the compact binding.
                    if self.experts.rank_count() == 0
                        || self.experts.local_rank() >= self.experts.rank_count()
                    {
                        return Err(invalid(format!(
                            "sealed EP prefill execution requires a compact rank (rank={}/{}); refusing before launch",
                            self.experts.local_rank(),
                            self.experts.rank_count()
                        )));
                    }
                } else {
                    return Err(invalid(format!(
                        "sealed MoE prefill execution requires Single rank or a plan-bound compact EP partial (rank={}/{}); refusing before launch",
                        self.experts.local_rank(),
                        self.experts.rank_count()
                    )));
                }
            }
        }
        if self.experts.physical_device() != gpu.device_id {
            return Err(invalid(format!(
                "sealed MoE physical device mismatch: plan={} executing_gpu={}",
                self.experts.physical_device(),
                gpu.device_id
            )));
        }
        let specialized_route = match &self.params {
            SealedParams::Decode(params) => params.route_policy.is_some(),
            SealedParams::Prefill(params) => params.route_policy.is_some(),
        };
        // Only the *retained body* is refused: recording this forward into a tape,
        // or routing it through a prepared plan. A forward that merely has a
        // replay backend enabled (prefill, an ineligible call, an already-poisoned
        // route) keeps running on HIP, so an unadmitted route cannot make the
        // model unservable. `docs/REDLINE.md` §3 keeps prefill out of the tape and
        // defines the poisoned route as a HIP fallback.
        if specialized_route && gpu.replay.retained_body_active() {
            match specialized_sealed_moe_retained_admission() {
                SpecializedRouteAdmission::Refused { reason } => return Err(invalid(reason)),
                SpecializedRouteAdmission::Admitted
                | SpecializedRouteAdmission::DiagnosticCapture => {}
            }
            // A replay dereferences this route's pointer tables and expert views
            // without re-uploading or re-validating them, so the retained body
            // additionally requires the two proofs capture depends on: the table
            // contents must name the live experts, and the pointer mapping must be
            // the one this tape latched.
            if let SealedParams::Decode(params) = &self.params {
                if params.expert_ptrs_host.is_none() {
                    return Err(invalid(
                        "specialized sealed MoE retained body requires the host expert pointer \
                         entries (expert_ptrs_host) that the pointer tables were uploaded from",
                    ));
                }
            }
        }

        // The specialized QT44/QT53 route's scratch requirement depends on the
        // arm this device and row count select; check it, with the bytes the
        // tensors physically hold, before this invocation's first launch.
        if let (SealedParams::Prefill(params), MoeKernelSelection::Prefill(selection)) =
            (&self.params, &self.selection)
        {
            if selection
                .route
                .is_some_and(MoeRouteCapability::is_fp8_grouped)
                && !gpu.arch_caps.is_gfx942()
            {
                return Err(DispatchError::UnsupportedVariant {
                    family: "moe",
                    variant: "fp8-grouped-gfx942-only",
                    arch: "",
                    quant: "FP8E4M3B128",
                });
            }
            if selection
                .route
                .is_some_and(MoeRouteCapability::is_sealed_grouped)
            {
                super::qt44_qt53_prefill::validate_scratch(
                    gpu,
                    params,
                    selection.uses_grouped_rows(),
                    selection.path2_m_total,
                )?;
            }
        }

        if self.protocol == MoeProtocol::GroupedPrefill
            && self.router == MoeRouterInput::PrecomputedSoftmaxTopK
        {
            let receipt = self
                .route_receipt
                .as_ref()
                .ok_or_else(|| invalid("prefill route producer receipt is missing"))?;
            self.validate_route_receipt(receipt)?;
        }
        Ok(())
    }
}

fn validate_route_receipt_pair(
    expected: &MoeRouteReceipt<'_>,
    receipt: &MoeRouteReceipt<'_>,
) -> Result<(), DispatchError> {
    if receipt.invocation != expected.invocation {
        return Err(invalid("route receipt belongs to another invocation"));
    }
    if receipt.protocol != expected.protocol || receipt.router != expected.router {
        return Err(invalid("route receipt grammar or router mode mismatch"));
    }
    if receipt.n_experts != expected.n_experts || receipt.k_top != expected.k_top {
        return Err(invalid("route receipt dimensions mismatch"));
    }
    if !std::ptr::eq(receipt.indices, expected.indices)
        || !std::ptr::eq(receipt.weights, expected.weights)
    {
        return Err(invalid("route receipt buffers mismatch"));
    }
    Ok(())
}

/// The route stage's offer to run the grouped scatter inside the router launch
/// (route-scatter fusion): the caller has already checked that the scatter stage
/// would launch the plain grouped scatter right after this route. `launched` is set when the
/// fused launch ran; the scatter stage then launches nothing.
pub(super) struct RouteScatterFuse<'a> {
    pub(super) grouped_rows: usize,
    pub(super) launched: &'a std::cell::Cell<bool>,
    /// The owner mask of the wide-verify int8 chain of this call (glue folds X8a / X8b):
    /// the 9..=64-row wide launch writes its masked tile-id copy too and sets `mask_written`.
    pub(super) owner_mask: Option<crate::families::moe::MoeDecodeOwnerMask<'a>>,
    pub(super) mask_written: &'a std::cell::Cell<bool>,
}

/// Row views of the `RowsExact` per-row top-k loop (HIPF-1999 S1).
///
/// The views step by 4 bytes per element whatever the declared dtype.
/// `validate_prefill` sizes the top-k indices in bytes (4 per id), so a
/// `DType::Raw` index tensor (the Qwen4 convention) seals, and
/// [`GpuTensor::sub_offset`], which steps by `dtype.size()`, would overlap
/// the rows of a Raw tensor and write wrong expert ids with no error. The
/// per-row softmax arms next to the loop use the same slice helpers for the
/// same reason.
fn rows_exact_topk_row_views(
    scores: &GpuTensor,
    topk_indices: &GpuTensor,
    topk_weights: &GpuTensor,
    row: usize,
    n_exp: usize,
    k_top: usize,
) -> (GpuTensor, GpuTensor, GpuTensor) {
    (
        super::slice_moe_f32_view(scores, row * n_exp, n_exp),
        super::slice_moe_i32_view(topk_indices, row * k_top, k_top),
        super::slice_moe_f32_view(topk_weights, row * k_top, k_top),
    )
}

/// Run the family-specific prefill router and mint its invocation-bound
/// receipt.  Qwen's softmax producer and Cohere's sigmoid producer both use
/// this boundary; model callers must not launch those operations themselves.
pub(super) fn produce_prefill_route<'a>(
    call: &SealedMoeCall<'a>,
    gpu: &mut Gpu,
    scores: &GpuTensor,
    topk_indices: &GpuTensor,
    normalize: bool,
    fuse_scatter: Option<RouteScatterFuse<'_>>,
) -> Result<MoeRouteReceipt<'a>, DispatchError> {
    if !matches!(
        call.router,
        MoeRouterInput::SoftmaxTopK
            | MoeRouterInput::PrecomputedSoftmaxTopK
            | MoeRouterInput::SigmoidTopK
            | MoeRouterInput::PrecomputedSigmoidTopK
    ) {
        return Err(invalid("unsupported prefill route producer"));
    }
    let params = call
        .prefill_params()
        .ok_or_else(|| invalid("prefill route producer received a decode call"))?;
    let score_elements = params
        .batch_size
        .checked_mul(params.n_exp)
        .ok_or_else(|| invalid("prefill router score capacity overflows"))?;
    require_elements(scores, score_elements, "prefill router scores")?;
    let route = match call.kernel_selection() {
        MoeKernelSelection::Prefill(selection) => selection.route,
        MoeKernelSelection::Decode(_) => {
            return Err(invalid("prefill producer has decode selection"))
        }
    };

    match call.router {
        MoeRouterInput::SoftmaxTopK if params.recipe == MoeRecipe::SoftmaxRoutedNoShared => {
            // Exact per-row softmax (temperature 1) from the logits into the
            // distinct score view (`validate_prefill` refuses an alias), then
            // the k8 renorm top-k over the scores.
            let logits = params.prelude.router_logits;
            gpu.softmax_temp_batched_into_f32(logits, scores, params.n_exp, params.batch_size, 1.0)
                .map_err(|e| DispatchError::Hip(e.to_string()))?;
            gpu.moe_topk_renorm_k8_batched(
                scores,
                params.topk_indices,
                params.topk_weights,
                params.n_exp,
                normalize,
                params.batch_size,
            )
            .map_err(|e| DispatchError::Hip(e.to_string()))?;
        }
        MoeRouterInput::SoftmaxTopK | MoeRouterInput::PrecomputedSoftmaxTopK => {
            if scores.shape.len() != 2
                || scores.shape[0] != params.batch_size
                || scores.shape[1] != params.n_exp
            {
                return Err(invalid(
                    "prefill softmax producer requires a 2-D [batch,n_experts] score view",
                ));
            }
            let grouped = route.is_some_and(MoeRouteCapability::is_sealed_grouped);
            // Fail-closed router faults name the sealed call's layer and the global
            // row (prefill chunk offset + row in this batch).
            let router_layer = params.ep_layer_idx as usize;
            let row_base = gpu.router_row_base();
            let keep_mask = params
                .route_policy
                .map_or(0, |policy| policy.expert_keep_mask);
            // Exact gfx1201 under a BF16 recipe, the wave-per-row fused router
            // (the few-row verify route below): the launch rounds each logit
            // as it loads it and each top-k weight as it stores it
            // (`moe_router_softmax_topk_k8_wave_bf16rt`), so the in-place
            // passes around it are not launched.
            let wave_bf16rt = params.recipe.bf16_round_trip()
                && !grouped
                && keep_mask == 0
                && gpu.arch_caps.is_gfx1201()
                && params.k_top != 10
                && Gpu::moe_router_fused_prefill_admitted(
                    moe_router_fused_prefill_on(&gpu.arch)
                        || (params.batch_size <= 8
                            && gpu.arch_caps.is_wave32()
                            && gpu.slots_decode_scope),
                    params.k_top,
                    params.n_exp,
                    gpu.arch_caps.is_wave32(),
                )
                && Gpu::moe_router_topk_multirow_admitted(
                    moe_router_topk_multirow_on(&gpu.arch)
                        || (params.batch_size <= 8 && gpu.slots_decode_scope),
                    params.k_top,
                    params.n_exp,
                    params.batch_size,
                    gpu.arch_caps.is_wave32(),
                );
            // Exact gfx1151 under a BF16 recipe, the few-row exact wave64 router (the verify
            // route below, alone per row or folded with the scatter): the launch rounds each
            // logit as it loads it and each top-k weight as it stores it
            // (`moe_router_softmax_topk_k8_wave64_exact_bf16rt`), so the in-place passes around
            // it are not launched.
            let few_row_exact = prefill_few_row_exact_router(
                params.recipe.bf16_round_trip(),
                params.k_top,
                params.n_exp,
                gpu.route_rows(params.batch_size),
                gpu.few_row_limit(),
                gpu.arch_caps.is_gfx1151(),
                gpu.arch_caps.is_gfx1100(),
                gpu.arch_caps.is_gfx1201(),
                gpu.flags.gfx1100_router_w64,
            );
            let w64_bf16rt = params.recipe.bf16_round_trip()
                && !grouped
                && keep_mask == 0
                && gpu.arch_caps.is_gfx1151()
                && params.k_top != 10
                && !Gpu::moe_router_fused_prefill_admitted(
                    moe_router_fused_prefill_on(&gpu.arch)
                        || (params.batch_size <= 8
                            && gpu.arch_caps.is_wave32()
                            && gpu.slots_decode_scope),
                    params.k_top,
                    params.n_exp,
                    gpu.arch_caps.is_wave32(),
                )
                && few_row_exact == Some(PrefillFewRowExactRouter::Wave64ExactPerRow);
            // The grouped top-10 router rounds each logit it reads itself.
            if params.recipe.bf16_round_trip() && !grouped && !wave_bf16rt && !w64_bf16rt {
                gpu.bf16_round_trip_f32(scores)
                    .map_err(|e| DispatchError::Hip(e.to_string()))?;
            }
            if keep_mask != 0 {
                // The masked kernel reads unrounded logits whenever the in-place
                // round above was skipped (a grouped route), so the observer
                // copy owes the same round: the exact complement of that skip.
                #[cfg(feature = "moe-oracle")]
                super::router_observer::record(
                    "prefill-top10-masked",
                    super::router_observer::RouterScoresAfterRoute::Logits,
                    params.recipe.bf16_round_trip() && grouped,
                );
                gpu.moe_router_softmax_top10_masked_f32(
                    scores,
                    topk_indices,
                    params.topk_weights,
                    params.batch_size,
                    normalize,
                    keep_mask,
                    params.recipe.bf16_round_trip(),
                    router_layer,
                    row_base,
                )
                .map_err(|e| DispatchError::Hip(e.to_string()))?;
            } else if grouped {
                #[cfg(feature = "moe-oracle")]
                super::router_observer::record(
                    "prefill-top10-grouped",
                    super::router_observer::RouterScoresAfterRoute::Logits,
                    params.recipe.bf16_round_trip(),
                );
                // Glue fold b: 9..=64 rows run the wide router + scatter (+ owner
                // mask) launch, 1..=8 rows the one-workgroup `moe_route_scatter_top10_f32`.
                let wide = fuse_scatter.is_some()
                    && gpu.moe_glue_fold_route_admitted(
                        params.batch_size,
                        params.n_exp,
                        params.k_top,
                    );
                let fused = match fuse_scatter.as_ref() {
                    Some(fuse) if wide => gpu
                        .moe_route_scatter_top10_wide_f32(
                            scores,
                            topk_indices,
                            params.topk_weights,
                            params.batch_size,
                            normalize,
                            params.recipe.bf16_round_trip(),
                            router_layer,
                            row_base,
                            params.expert_token_counts,
                            params.expert_offsets,
                            params.sorted_slot_index,
                            params.expert_tile_ids,
                            params.inverse_perm,
                            params.n_exp,
                            params.k_top,
                            fuse.grouped_rows,
                            crate::families::moe::MOE_GROUPED_BLOCK_M,
                            fuse.owner_mask
                                .as_ref()
                                .map(|mask| rdna_compute::moe::TileMaskFold {
                                    tile_ids_owned: mask.tile_ids_owned,
                                    owner_table: mask.owner_table,
                                    tiles: fuse
                                        .grouped_rows
                                        .div_ceil(rdna_compute::moe::EP_TILE_ROWS),
                                    rank: mask.rank,
                                }),
                        )
                        .map_err(|e| DispatchError::Hip(e.to_string()))?,
                    Some(fuse) => gpu
                        .moe_route_scatter_top10_f32(
                            scores,
                            topk_indices,
                            params.topk_weights,
                            params.batch_size,
                            normalize,
                            params.recipe.bf16_round_trip(),
                            router_layer,
                            row_base,
                            params.expert_token_counts,
                            params.expert_offsets,
                            params.sorted_slot_index,
                            params.expert_tile_ids,
                            params.inverse_perm,
                            params.n_exp,
                            params.k_top,
                            fuse.grouped_rows,
                            crate::families::moe::MOE_GROUPED_BLOCK_M,
                        )
                        .map_err(|e| DispatchError::Hip(e.to_string()))?,
                    None => false,
                };
                if fused {
                    if let Some(fuse) = fuse_scatter.as_ref() {
                        fuse.launched.set(true);
                        if wide && fuse.owner_mask.is_some() {
                            fuse.mask_written.set(true);
                        }
                    }
                } else {
                    // G12 input: exact gfx942 takes the wave-per-token router for the BF16
                    // recipe at lane-wide row counts (bitwise the incumbent's ids/weights).
                    let wide_router = params.recipe.bf16_round_trip()
                        && gpu.try_gfx942().is_some_and(|device| {
                            device.g942_moe_wide_router_admitted(
                                params.batch_size,
                                params.n_exp,
                                params.k_top,
                            )
                        });
                    if wide_router {
                        gpu.try_gfx942()
                            .ok_or_else(|| invalid("the wide router needs exact gfx942"))?
                            .g942_moe_wide_router(
                                scores,
                                topk_indices,
                                params.topk_weights,
                                params.batch_size,
                                normalize,
                                router_layer,
                                row_base,
                            )
                            .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    } else {
                        gpu.moe_router_softmax_top10_f32(
                            scores,
                            topk_indices,
                            params.topk_weights,
                            params.batch_size,
                            normalize,
                            params.recipe.bf16_round_trip(),
                            router_layer,
                            row_base,
                        )
                        .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    }
                }
            } else {
                let result = if params.k_top == 10 {
                    #[cfg(feature = "moe-oracle")]
                    super::router_observer::record(
                        "prefill-guard-softmax-top10",
                        super::router_observer::RouterScoresAfterRoute::Probabilities,
                        false,
                    );
                    // Pre-softmax guard: records any NaN/Inf logit row and poisons it
                    // so the renorm below fails it closed (ids -1, weights 0).
                    gpu.moe_router_logits_guard_top10(
                        scores,
                        params.n_exp,
                        params.batch_size,
                        router_layer,
                        row_base,
                    )
                    .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    gpu.softmax_f32(scores)
                        .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    gpu.moe_topk_renorm_top10_batched(
                        scores,
                        topk_indices,
                        params.topk_weights,
                        params.n_exp,
                        normalize,
                        params.batch_size,
                        router_layer,
                        row_base,
                    )
                } else if Gpu::moe_router_fused_prefill_admitted(
                    // Explicit `1`/`0` wins on any wave32 arch; unset follows
                    // `prefill_route_capabilities` qualification. Decode-width
                    // batches (1..=8) take the fused kernel on wave32 even
                    // where gfx1201 qualification is unset: it is the same
                    // `moe_topk_renorm_k8_batched` symbol in softmax-fuse
                    // mode, byte-identical to softmax + topk, and it drops
                    // the extra launch from the 4-slot PM4 tape.
                    // Multi-slot layer body only (`slots_decode_scope`, exact
                    // gfx1100): a single-slot prefill tail keeps the
                    // qualification the arch already has.
                    moe_router_fused_prefill_on(&gpu.arch)
                        || (params.batch_size <= 8
                            && gpu.arch_caps.is_wave32()
                            && gpu.slots_decode_scope),
                    params.k_top,
                    params.n_exp,
                    gpu.arch_caps.is_wave32(),
                ) {
                    // Not grouped: the logits were rounded in place above
                    // (or the fused BF16 router rounds them as it loads them).
                    #[cfg(feature = "moe-oracle")]
                    super::router_observer::record(
                        "prefill-fused-softmax-topk-k8",
                        super::router_observer::RouterScoresAfterRoute::Logits,
                        wave_bf16rt,
                    );
                    // Wave-per-row launch (unset on at exact gfx1201 by qualification), nested
                    // under the fused route's own flag and admission: top-8, 256 experts,
                    // wave32, non-empty batch. Decode-width also takes it:
                    // one wave32 per live slot is the right geometry.
                    if Gpu::moe_router_topk_multirow_admitted(
                        moe_router_topk_multirow_on(&gpu.arch)
                            || (params.batch_size <= 8 && gpu.slots_decode_scope),
                        params.k_top,
                        params.n_exp,
                        params.batch_size,
                        gpu.arch_caps.is_wave32(),
                    ) {
                        // E256/top-8 router + scatter in one launch when the route stage
                        // offered it and the launcher admits the call; else the router alone.
                        let fused = match fuse_scatter.as_ref() {
                            Some(fuse) => {
                                let launch = if wave_bf16rt {
                                    Gpu::moe_route_scatter_k8_wave_bf16rt
                                } else {
                                    Gpu::moe_route_scatter_k8_wave
                                };
                                launch(
                                    gpu,
                                    scores,
                                    topk_indices,
                                    params.topk_weights,
                                    params.batch_size,
                                    normalize,
                                    params.expert_token_counts,
                                    params.expert_offsets,
                                    params.sorted_slot_index,
                                    params.expert_tile_ids,
                                    params.inverse_perm,
                                    params.n_exp,
                                    params.k_top,
                                    fuse.grouped_rows,
                                    crate::families::moe::MOE_GROUPED_BLOCK_M,
                                )
                            }
                            None => Ok(false),
                        };
                        match fused {
                            Ok(true) => {
                                if let Some(fuse) = fuse_scatter.as_ref() {
                                    fuse.launched.set(true);
                                }
                                Ok(())
                            }
                            Ok(false) if wave_bf16rt => gpu
                                .moe_router_softmax_topk_k8_multirow_prefill_bf16rt(
                                    scores,
                                    topk_indices,
                                    params.topk_weights,
                                    params.n_exp,
                                    normalize,
                                    params.batch_size,
                                ),
                            Ok(false) => gpu.moe_router_softmax_topk_k8_multirow_prefill(
                                scores,
                                topk_indices,
                                params.topk_weights,
                                params.n_exp,
                                normalize,
                                params.batch_size,
                            ),
                            Err(e) => Err(e),
                        }
                    } else {
                        gpu.moe_router_softmax_topk_k8_prefill(
                            scores,
                            topk_indices,
                            params.topk_weights,
                            params.n_exp,
                            normalize,
                            params.batch_size,
                            Gpu::MOE_ROUTER_FUSED_PREFILL_LANES,
                        )
                    }
                } else if let Some(exact_router) = few_row_exact {
                    match exact_router {
                        PrefillFewRowExactRouter::Wave64ExactPerRow => {
                            #[cfg(feature = "moe-oracle")]
                            super::router_observer::record(
                                "prefill-row-exact-wave64",
                                super::router_observer::RouterScoresAfterRoute::Logits,
                                w64_bf16rt,
                            );
                            // Exact gfx1151, 1..=8 rows: every row's router and the grouped
                            // scatter in ONE launch when the route stage offered it and the
                            // launcher admits the call (wave64 `w` runs the very body of the
                            // one-row kernel on row `w`); else one router launch per row.
                            let fused = match fuse_scatter.as_ref() {
                                Some(fuse) => {
                                    let launch = if w64_bf16rt {
                                        Gpu::moe_route_scatter_k8_wave64_exact_bf16rt
                                    } else {
                                        Gpu::moe_route_scatter_k8_wave64_exact
                                    };
                                    launch(
                                        gpu,
                                        scores,
                                        topk_indices,
                                        params.topk_weights,
                                        params.batch_size,
                                        normalize,
                                        params.expert_token_counts,
                                        params.expert_offsets,
                                        params.sorted_slot_index,
                                        params.expert_tile_ids,
                                        params.inverse_perm,
                                        params.n_exp,
                                        params.k_top,
                                        fuse.grouped_rows,
                                        crate::families::moe::MOE_GROUPED_BLOCK_M,
                                    )
                                    .map(|launched| {
                                        if launched {
                                            fuse.launched.set(true);
                                        }
                                        launched
                                    })
                                }
                                None => Ok(false),
                            };
                            let mut r_res = Ok(());
                            match fused {
                                Ok(true) => {}
                                Err(e) => r_res = Err(e),
                                Ok(false) => {
                                    for r in 0..params.batch_size {
                                        let s_row = super::slice_moe_f32_view(
                                            scores,
                                            r * params.n_exp,
                                            params.n_exp,
                                        );
                                        let i_row = super::slice_moe_i32_view(
                                            topk_indices,
                                            r * params.k_top,
                                            params.k_top,
                                        );
                                        let w_row = super::slice_moe_f32_view(
                                            params.topk_weights,
                                            r * params.k_top,
                                            params.k_top,
                                        );
                                        let launched = if w64_bf16rt {
                                            gpu.moe_router_softmax_topk_k8_wave64_exact_bf16rt(
                                                &s_row,
                                                &i_row,
                                                &w_row,
                                                params.n_exp,
                                                normalize,
                                            )
                                        } else {
                                            gpu.moe_router_softmax_topk_k8_wave64_exact(
                                                &s_row,
                                                &i_row,
                                                &w_row,
                                                params.n_exp,
                                                normalize,
                                            )
                                        };
                                        if let Err(e) = launched {
                                            r_res = Err(e);
                                            break;
                                        }
                                    }
                                }
                            }
                            r_res
                        }
                        PrefillFewRowExactRouter::SoftmaxTopkPerRow => {
                            #[cfg(feature = "moe-oracle")]
                            super::router_observer::record(
                                "prefill-row-exact-softmax-topk",
                                super::router_observer::RouterScoresAfterRoute::Probabilities,
                                false,
                            );
                            gpu.softmax_f32(scores)
                                .map_err(|e| DispatchError::Hip(e.to_string()))?;
                            let mut r_res = Ok(());
                            for r in 0..params.batch_size {
                                let s_row = super::slice_moe_f32_view(
                                    scores,
                                    r * params.n_exp,
                                    params.n_exp,
                                );
                                let i_row = super::slice_moe_i32_view(
                                    topk_indices,
                                    r * params.k_top,
                                    params.k_top,
                                );
                                let w_row = super::slice_moe_f32_view(
                                    params.topk_weights,
                                    r * params.k_top,
                                    params.k_top,
                                );
                                if let Err(e) = gpu.moe_topk_renorm_k8(
                                    &s_row,
                                    &i_row,
                                    &w_row,
                                    params.n_exp,
                                    normalize,
                                ) {
                                    r_res = Err(e);
                                    break;
                                }
                            }
                            r_res
                        }
                    }
                } else {
                    #[cfg(feature = "moe-oracle")]
                    super::router_observer::record(
                        "prefill-softmax-topk-k8",
                        super::router_observer::RouterScoresAfterRoute::Probabilities,
                        false,
                    );
                    gpu.softmax_f32(scores)
                        .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    gpu.moe_topk_renorm_k8_batched(
                        scores,
                        topk_indices,
                        params.topk_weights,
                        params.n_exp,
                        normalize,
                        params.batch_size,
                    )
                };
                result.map_err(|e| DispatchError::Hip(e.to_string()))?;
            }
            // The grouped router already stores its weights BF16-rounded, as
            // does the fused BF16 wave router.
            if params.recipe.bf16_round_trip() && !grouped && !wave_bf16rt && !w64_bf16rt {
                gpu.bf16_round_trip_f32(params.topk_weights)
                    .map_err(|e| DispatchError::Hip(e.to_string()))?;
            }
        }
        MoeRouterInput::SigmoidTopK | MoeRouterInput::PrecomputedSigmoidTopK => {
            #[cfg(feature = "deltanet")]
            {
                if let Some(bias) = params.prelude.selection_bias {
                    #[cfg(feature = "moe-oracle")]
                    super::router_observer::record(
                        "prefill-sigmoid-topk-biased",
                        super::router_observer::RouterScoresAfterRoute::Sigmoid,
                        false,
                    );
                    gpu.sigmoid_f32(scores)
                        .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    gpu.deepseek4_moe_topk_bias_aware_batched_f32(
                        scores,
                        bias.bias,
                        topk_indices,
                        params.topk_weights,
                        params.n_exp as i32,
                        params.k_top as i32,
                        bias.route_scale,
                        params.batch_size as i32,
                    )
                    .map_err(|e| DispatchError::Hip(e.to_string()))?;
                } else {
                    #[cfg(feature = "moe-oracle")]
                    super::router_observer::record(
                        "prefill-sigmoid-topk-k8",
                        super::router_observer::RouterScoresAfterRoute::Sigmoid,
                        false,
                    );
                    // The sigmoid is elementwise, so one batched launch is
                    // bitwise the per-row launches of the decode route.
                    gpu.sigmoid_f32(scores)
                        .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    if matches!(
                        params.prelude.q8_router_policy,
                        MoeQ8RouterPolicy::RowsExact
                    ) {
                        // HIPF-1946 B1: the batched top-k reduces all lanes in
                        // one tree and selects different experts than the
                        // singleton kernel on tied scores (a different
                        // membership, not only a different order). The
                        // row-exact route runs the singleton kernel per row,
                        // so the ids and the weights are bitwise the decode
                        // route, ties included. The policy is opt-in and no
                        // family binds it yet; the loop runs at any batch
                        // size so the exact route never takes the batched
                        // tree. HIPF-1999 S1: the row views step by 4 bytes
                        // per element whatever the index dtype (Raw included),
                        // so the rows never overlap.
                        for row in 0..params.batch_size {
                            let (s_row, i_row, w_row) = rows_exact_topk_row_views(
                                scores,
                                topk_indices,
                                params.topk_weights,
                                row,
                                params.n_exp,
                                params.k_top,
                            );
                            gpu.moe_topk_renorm_k8(&s_row, &i_row, &w_row, params.n_exp, normalize)
                                .map_err(|e| DispatchError::Hip(e.to_string()))?;
                        }
                    } else {
                        gpu.moe_topk_renorm_k8_batched(
                            scores,
                            topk_indices,
                            params.topk_weights,
                            params.n_exp,
                            normalize,
                            params.batch_size,
                        )
                        .map_err(|e| DispatchError::Hip(e.to_string()))?;
                    }
                }
            }
            #[cfg(not(feature = "deltanet"))]
            {
                return Err(invalid(
                    "sigmoid prefill routing requires the dispatch deltanet feature",
                ));
            }
        }
    }

    let expected = call.expected_route_receipt();
    Ok(MoeRouteReceipt {
        invocation: expected.invocation,
        protocol: expected.protocol,
        router: expected.router,
        n_experts: expected.n_experts,
        k_top: expected.k_top,
        indices: expected.indices,
        weights: expected.weights,
        adopted_from: None,
    })
}

/// Execute a validated sealed call. The compute boundary lowers it into the
/// typed ordered program in `pipeline::moe_program`; this chokepoint preserves
/// the bound-call checks and prevents callers from bypassing them.
/// Bind the device's per-layer routed expert layouts (`Qwen4ExpertLayout`, independently for
/// `gate_up` and `down`) from the call's own validated expert table so hybrid and asymmetric
/// models dispatch the exact kernel family for each stage, then restore the previous device state
/// on return.
fn with_layer_expert_layout<T>(
    gpu: &mut Gpu,
    call: &SealedMoeCall<'_>,
    f: impl FnOnce(&mut Gpu) -> T,
) -> T {
    let prev = gpu.expert_layout();
    let prev_down = gpu.down_expert_layout();
    if let Some(expert) = call.experts.table.experts.first() {
        if let Some(dtype) = expert.resources().gate_up().map(|r| r.dtype()) {
            gpu.set_expert_layout(rdna_compute::Qwen4ExpertLayout::from_dtype(dtype));
        }
        gpu.set_down_expert_layout(rdna_compute::Qwen4ExpertLayout::from_dtype(
            expert.resources().down().dtype(),
        ));
    }
    let out = f(gpu);
    gpu.set_expert_layout(prev);
    gpu.set_down_expert_layout(prev_down);
    out
}

pub(crate) fn execute_sealed(gpu: &mut Gpu, call: &SealedMoeCall<'_>) -> Result<(), DispatchError> {
    call.validate_for_gpu(gpu)?;
    call.note_retained_route_identity(gpu)?;
    with_layer_expert_layout(gpu, call, |gpu| moe_program::execute(gpu, call))
}

/// [`execute_sealed`] for the S1 layer-major prepare half only: the same bound-call
/// checks, then normalize/input basis/router/shared gate-up and activation/route
/// for the call's own tile, and nothing of the routed tail or the shared down
/// (see [`moe_program::execute_prepare`]).
pub(crate) fn execute_sealed_prepare(
    gpu: &mut Gpu,
    call: &SealedMoeCall<'_>,
) -> Result<(), DispatchError> {
    call.validate_for_gpu(gpu)?;
    call.note_retained_route_identity(gpu)?;
    with_layer_expert_layout(gpu, call, |gpu| moe_program::execute_prepare(gpu, call))
}

/// [`execute_sealed`] for a call that directly follows `Step::Clear(clear)`
/// (`HIPFIRE_QWEN4_MOE_COMBINE_ZINIT`): the zero fill is either taken over by
/// the combine or launched here, first.  With the HC write `hc` (whose gates
/// are ready; `HIPFIRE_QWEN4_HC_FUSE` >= 3) offered to the shared down, returns
/// whether that stage carried the write; see
/// [`moe_program::execute_after_clear`] (`next`: the HC row fold's lookahead).
pub(crate) fn execute_sealed_after_clear(
    gpu: &mut Gpu,
    call: &SealedMoeCall<'_>,
    clear: &super::layer_ops::ClearOp<'_>,
    hc: Option<&super::layer_ops::HyperWriteOp<'_>>,
    next: Option<(
        &super::layer_ops::HyperReadOp<'_>,
        &super::layer_ops::HyperWriteOp<'_>,
    )>,
) -> Result<moe_program::AfterClear, DispatchError> {
    call.validate_for_gpu(gpu)?;
    call.note_retained_route_identity(gpu)?;
    with_layer_expert_layout(gpu, call, |gpu| {
        moe_program::execute_after_clear(gpu, call, clear, hc, next)
    })
}

impl SealedMoeCall<'_> {
    /// Latch this launch's pointer mapping into the retained tape.
    ///
    /// Runs where the launch actually executes rather than in the read-only
    /// preflight, so the identity belongs to the tape exactly when its dispatches
    /// are recorded. A replay dereferences the expert pointer tables and per-expert
    /// views without re-uploading or re-validating them, so a mapping change
    /// between capture and replay has to be an error instead of a silent
    /// dereference of tensors the prepared plan never validated.
    ///
    /// A call that carries the mutable placement capability always latches (the
    /// route policy / tier gate below is for static bindings) and also registers
    /// that capability as a launch authority on the tape: the replay bypasses
    /// verify its generation lease and image epoch before every submission. A
    /// graph capture of such a call is refused, since a graph launch has no
    /// such check. A multi-row (grouped-prefill protocol) call with the capability
    /// is qualified for eager HIP only, so a retained body (recording or a
    /// prepared PM4/AQL route) of it is refused too.
    fn note_retained_route_identity(&self, gpu: &mut Gpu) -> Result<(), DispatchError> {
        if let Some(batched) = &self.batched {
            for row in &batched.rest {
                row.note_retained_route_identity(gpu)?;
            }
        }
        let mutable = self.carried_mutable_residency();
        if mutable.is_some() && gpu.graphs.capture_mode {
            return Err(invalid(
                "mutable residency: a sealed MoE call cannot be captured into a HIP graph; \
                 a graph launch carries no image epoch or generation lease authority",
            ));
        }
        if !gpu.replay.retained_body_active() {
            return Ok(());
        }
        if mutable.is_some() && matches!(self.params, SealedParams::Prefill(_)) {
            return Err(invalid(
                "mutable residency: a multi-row (grouped-prefill protocol) call runs eager HIP \
                 only; a retained or recorded verify body is not qualified",
            ));
        }
        let specialized = match &self.params {
            SealedParams::Decode(params) => params.route_policy.is_some(),
            SealedParams::Prefill(params) => params.route_policy.is_some(),
        };
        let tier_bound = self
            .experts
            .cache
            .live
            .as_ref()
            .is_some_and(|live| live.tier.is_some());
        if !specialized && !tier_bound && mutable.is_none() {
            return Ok(());
        }
        if self.experts.cache.live.is_none() {
            return Err(invalid(
                "specialized sealed MoE retained body requires a live expert binding",
            ));
        }
        let layer = match &self.params {
            SealedParams::Decode(params) => params.layer_idx as u32,
            SealedParams::Prefill(params) => params.ep_layer_idx as u32,
        };
        for (key, identity) in self
            .experts
            .cache
            .retained_route_identities(self.experts.table, layer)?
        {
            gpu.replay
                .note_route_identity(key, &identity)
                .map_err(|reason| invalid(reason))?;
        }
        if let Some(residency) = mutable {
            gpu.replay
                .note_launch_authority(residency, residency.owner_generation())
                .map_err(|reason| invalid(reason))?;
        }
        Ok(())
    }

    /// The mutable placement capability this call carries: its routed-expert
    /// set's, else the one its live binding was made with (the two are checked
    /// equal by `validate_live_binding` before any launch).
    fn carried_mutable_residency(&self) -> Option<&MutableExpertResidency> {
        let from_call = match &self.params {
            SealedParams::Decode(params) => params.routed_experts.mutable_residency(),
            SealedParams::Prefill(params) => params.routed_experts.mutable_residency(),
        };
        from_call.or_else(|| self.experts.cache.mutable_residency())
    }
}

/// Opaque sealer-issued proof that the root produced the authoritative
/// decode route for one token, layer, and sealed plan.
///
/// All fields are private and the type has no public constructor: the only
/// production path is [`SealedMoeCall::ep_route_producer_proof`], which
/// admits only validated root SoftmaxTopK [`MoeEpMode::RootRoutedPartial`]
/// calls. A proof therefore cannot be fabricated by wrapping arbitrary
/// metadata — mismatched role, layer, route width, expert count, or static
/// contract fail in [`seal_ep_routed_contrib`] before any launch. Owned
/// (no GPU borrows) so it can cross the broadcast→seal boundary. `Copy`
/// so the driver can share it across rank adapters without cloning strings
/// or re-hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRouteProducerProof {
    contract_id: u64,
    layer: usize,
    k: usize,
    n_exp: usize,
}

/// Opaque sealer-issued proof that the root produced the authoritative
/// prefill route for one grouped-prefill invocation.
///
/// All fields are private and the type has no public constructor: the only
/// production path is [`SealedMoeCall::prefill_route_producer_proof`],
/// which admits only validated root EP prefill calls with a produced and
/// attached route receipt. [`adopt_prefill_route`] checks the static
/// contract identity, token count, route width, expert count, layer, and
/// non-root role before minting the non-root receipt. Owned (no GPU
/// borrows) so it can cross the ordered device-copy boundary. `Copy` so
/// the driver can share it across rank adapters with no allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoePrefillRouteProducerProof {
    contract_id: u64,
    invocation: u64,
    n_tokens: usize,
    k: usize,
    n_exp: usize,
    layer: usize,
}

/// Adopt the root's prefill route for one non-root EP prefill call. The
/// driver's ordered device-to-device copy has already installed the root's
/// IDs+weights into this call's own top-k buffers; this validates the
/// static contract identity, token count, route width, expert count,
/// concrete layer, grouped-prefill grammar, and non-root compact role —
/// all before any launch — then mints the receipt tied to this call's own
/// invocation and buffer identities (carrying the root invocation as
/// provenance). Launches nothing; the caller attaches the receipt and
/// executes through the existing sealed path. No host bytes are consulted.
pub(super) fn adopt_prefill_route<'a>(
    call: &SealedMoeCall<'a>,
    proof: &MoePrefillRouteProducerProof,
) -> Result<MoeRouteReceipt<'a>, DispatchError> {
    // Match the sealed params directly (not through the borrowing accessor)
    // so the receipt's buffer references keep the params' original tensor
    // lifetime 'a: copying the `&'a GpuTensor` fields out preserves 'a,
    // while the `&self`-tied accessor would pin them to this borrow and
    // block the caller's later mutable attach. The `&call` borrow itself
    // ends here.
    let params: &MoePrefillParams<'a> = match &call.params {
        SealedParams::Prefill(params) => params,
        SealedParams::Decode(_) => {
            return Err(invalid(
                "prefill route adoption requires a prefill call; refusing before launch",
            ));
        }
    };
    if call.protocol != MoeProtocol::GroupedPrefill {
        return Err(invalid(
            "prefill route adoption requires a grouped-prefill call; refusing before launch",
        ));
    }
    if call.contribution != MoeContribution::ZeroedPartial {
        return Err(invalid(
            "prefill route adoption requires the EP routed partial; refusing before launch",
        ));
    }
    require_compact_ep_binding(&call.experts)?;
    if call.experts.local_rank() == 0 {
        return Err(invalid(
            "prefill route adoption runs on non-root ranks; the root produces its own receipt",
        ));
    }
    let contract = call.experts.execution_contract().ok_or_else(|| {
        invalid("prefill route adoption requires a plan-bound execution contract; refusing before launch")
    })?;
    if contract.contract_id() != proof.contract_id {
        return Err(invalid(
            "prefill route proof contract disagrees with the execution contract; refusing before launch",
        ));
    }
    let contract_layer = contract.layer().ok_or_else(|| {
        invalid("prefill route adoption requires a concrete contract layer; refusing before launch")
    })?;
    if proof.layer != contract_layer {
        return Err(invalid(format!(
            "prefill route proof layer {} disagrees with contract layer {contract_layer}; refusing before launch",
            proof.layer
        )));
    }
    if proof.n_tokens != params.batch_size
        || proof.k != params.k_top
        || proof.n_exp != params.n_exp
        || params.n_exp != call.experts.n_experts()
    {
        return Err(invalid(format!(
            "prefill route proof covers [{} tokens x {} x {}], call needs [{} x {} x {}]; refusing before launch",
            proof.n_tokens, proof.k, proof.n_exp, params.batch_size, params.k_top, params.n_exp
        )));
    }
    Ok(MoeRouteReceipt {
        invocation: call.invocation,
        protocol: call.protocol,
        router: call.router,
        n_experts: params.n_exp,
        k_top: params.k_top,
        indices: params.topk_indices,
        weights: params.topk_weights,
        adopted_from: Some(proof.invocation),
    })
}

/// Seal the existing indexed decode parameter record.
pub fn seal_decode<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoeParams<'a>,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    let router = match params.recipe {
        crate::families::moe::MoeRecipe::SoftmaxGatedShared { .. } => MoeRouterInput::SoftmaxTopK,
        crate::families::moe::MoeRecipe::SigmoidRoutedNoShared => MoeRouterInput::SigmoidTopK,
        crate::families::moe::MoeRecipe::SoftmaxRoutedNoShared => MoeRouterInput::SoftmaxTopK,
    };
    seal_decode_with_router(experts, ctx, params, router)
}

/// Internal checked decode adapter used by the root-routed EP constructor.
fn seal_decode_with_router<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoeParams<'a>,
    router: MoeRouterInput,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    let expected = match params.recipe {
        crate::families::moe::MoeRecipe::SoftmaxGatedShared { .. } => MoeRouterInput::SoftmaxTopK,
        crate::families::moe::MoeRecipe::SigmoidRoutedNoShared => MoeRouterInput::SigmoidTopK,
        crate::families::moe::MoeRecipe::SoftmaxRoutedNoShared => MoeRouterInput::SoftmaxTopK,
    };
    if router != expected {
        return Err(invalid(
            "decode router does not match the declared MoE recipe",
        ));
    }
    seal_indexed_decode(experts, ctx, params, router)
}

/// The unbiased sigmoid router selects exactly eight experts; a selection
/// bias routes through the runtime-width bias-aware selector.
pub(super) fn sigmoid_decode_width_ok(params: &MoeParams<'_>) -> bool {
    match params.selection_bias {
        None => params.k == 8,
        Some(_) => (1..=MOE_BIASED_SIGMOID_MAX_K).contains(&params.k),
    }
}

/// A selection bias belongs to the sigmoid recipe, always normalizes over the
/// selection, and covers every expert.
fn validate_selection_bias_fields(
    recipe: MoeRecipe,
    norm_topk_prob: bool,
    n_exp: usize,
    selection_bias: Option<crate::families::moe::MoeSelectionBias<'_>>,
) -> Result<(), DispatchError> {
    let Some(bias) = selection_bias else {
        return Ok(());
    };
    if recipe != MoeRecipe::SigmoidRoutedNoShared {
        return Err(invalid(
            "a selection bias requires the sigmoid routed recipe",
        ));
    }
    if !norm_topk_prob {
        return Err(invalid(
            "the biased sigmoid router always normalizes; norm_topk_prob must be true",
        ));
    }
    if !bias.route_scale.is_finite() {
        return Err(invalid("selection bias route scale is not finite"));
    }
    if bias.bias.dtype != DType::F32 {
        return Err(invalid("selection bias must be F32"));
    }
    require_elements(bias.bias, n_exp, "selection bias")
}

fn validate_selection_bias(params: &MoeParams<'_>) -> Result<(), DispatchError> {
    validate_selection_bias_fields(
        params.recipe,
        params.norm_topk_prob,
        params.n_exp,
        params.selection_bias,
    )
}

fn require_recipe_feature(recipe: MoeRecipe) -> Result<(), DispatchError> {
    #[cfg(not(feature = "deltanet"))]
    if recipe == MoeRecipe::SigmoidRoutedNoShared {
        return Err(DispatchError::UnsupportedVariant {
            family: "moe",
            variant: "sigmoid-recipe-requires-deltanet",
            arch: "",
            quant: "",
        });
    }
    let _ = recipe;
    Ok(())
}

fn resolve_decode_normalization(
    ctx: &DispatchCtx,
    params: &mut MoeParams<'_>,
) -> Result<(), DispatchError> {
    let MoeNormalization::RmsNorm { plain_out, .. } = &params.normalization else {
        return Ok(());
    };
    if !matches!(params.recipe, MoeRecipe::SoftmaxGatedShared { .. }) {
        params.x_norm = plain_out;
        params.x_rot_prerotated = false;
        return Ok(());
    }
    let shared = params
        .shared
        .as_ref()
        .ok_or_else(|| invalid("softmax/shared normalization requires shared weights"))?;
    let prerotated =
        crate::families::moe::softmax_shared_gate_prerotated(ctx, &params.router, &shared.weights);
    params.x_norm = if prerotated {
        params.x_residual
    } else {
        plain_out
    };
    params.x_rot_prerotated = prerotated;
    Ok(())
}

/// Private indexed-decode sealer shared by the public SoftmaxTopK entry and
/// the proof-validated routed-contrib path. Callers that need
/// [`MoeRouterInput::PrecomputedSoftmaxTopK`] must go through
/// [`seal_ep_routed_contrib`] so the route-producer proof cannot be bypassed.
/// Shared launch-free decode admission used by both the real sealer and
/// whole-step preflight.  Keeping this resolver single-sourced prevents the
/// preflight path from drifting from the eventual sealed call.
fn prepare_decode<'a>(
    experts: &BoundMoeExperts<'a>,
    ctx: &DispatchCtx,
    mut params: MoeParams<'a>,
    router: MoeRouterInput,
) -> Result<(MoeParams<'a>, MoeRouterInput), DispatchError> {
    require_context_device(ctx, experts)?;
    require_recipe_feature(params.recipe)?;
    resolve_decode_normalization(ctx, &mut params)?;
    if params.recipe.routed_only() {
        if !sigmoid_decode_width_ok(&params) {
            return Err(invalid(format!(
                "routed-only MoE decode requires k=8 (1..={MOE_BIASED_SIGMOID_MAX_K} with a selection bias), got {}",
                params.k
            )));
        }
        if params.ep_mode != MoeEpMode::None {
            return Err(invalid(
                "routed-only MoE decode does not support expert-parallel execution",
            ));
        }
        if params.defer_routed_combine {
            return Err(invalid(
                "routed-only MoE decode does not support deferred combine",
            ));
        }
    }
    match params.ep_mode {
        // Single (classic or deferred-combine experiment), or an owner-routed
        // EP rank whose row gather completes the non-owned rows.
        MoeEpMode::None => {
            require_single_or_owner_routed(experts)?;
            // A rank's compact view names the zero dummy for every expert it
            // does not own; only the row gather supplies those rows.
            if experts.rank_count() > 1 && params.ep_row_gather.is_none() {
                return Err(invalid(
                    "owner-routed EP decode requires the EP row gather; refusing before launch",
                ));
            }
        }
        // Root-routed EP: plan-bound compact owners under the root-routed
        // execution contract, decode-eligible on this GPU.
        MoeEpMode::RootRoutedPartial => {
            if matches!(
                router,
                MoeRouterInput::PrecomputedSoftmaxTopK | MoeRouterInput::PrecomputedSigmoidTopK
            ) {
                if experts.local_rank() == 0 {
                    return Err(invalid(
                        "routed-contrib decode runs on non-root ranks; the root runs the full routing call",
                    ));
                }
            } else {
                preflight_root_routed_decode(ctx, experts, &params)?;
            }
        }
    }
    if !matches!(
        router,
        MoeRouterInput::SoftmaxTopK
            | MoeRouterInput::SigmoidTopK
            | MoeRouterInput::PrecomputedSoftmaxTopK
            | MoeRouterInput::PrecomputedSigmoidTopK
    ) {
        return Err(invalid("unsupported indexed decode router"));
    }
    Ok((params, router))
}

/// Private indexed-decode sealer shared by the public SoftmaxTopK entry and
/// the proof-validated routed-contrib path. Callers that need
/// [`MoeRouterInput::PrecomputedSoftmaxTopK`] must go through
/// [`seal_ep_routed_contrib`] so the route-producer proof cannot be bypassed.
fn seal_indexed_decode<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoeParams<'a>,
    router: MoeRouterInput,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    let (params, router) = prepare_decode(&experts, ctx, params, router)?;
    let selection = moe_program::select_decode(ctx, &params, router)?;
    validate_decode(ctx, &experts, &params)?;
    let basis = expected_basis(&experts, params.dtypes.routed_gate_up)?;
    let (contribution, shared) = decode_combine(&experts, &params)?;
    Ok(SealedMoeCall {
        invocation: NEXT_INVOCATION.fetch_add(1, Ordering::Relaxed),
        dispatch_ctx: ctx,
        experts,
        protocol: MoeProtocol::IndexedDecode,
        router,
        contribution,
        shared,
        activation: ActivationIdentity::new(
            if params.x_rot_prerotated {
                ActivationInput::PreRotated
            } else {
                ActivationInput::Natural
            },
            basis,
        ),
        selection: MoeKernelSelection::Decode(selection),
        params: SealedParams::Decode(params),
        route_receipt: None,
        batched: None,
    })
}

/// Launch-free indexed-decode preflight.  It deliberately shares the same
/// normalization, grammar, resource validation, and kernel selection resolver
/// as [`seal_indexed_decode`], but does not mint an invocation or allocate a
/// sealed call.
pub fn preflight_decode<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &DispatchCtx,
    params: MoeParams<'a>,
) -> Result<(), DispatchError> {
    let router = match params.recipe {
        MoeRecipe::SoftmaxGatedShared { .. } => MoeRouterInput::SoftmaxTopK,
        MoeRecipe::SigmoidRoutedNoShared => MoeRouterInput::SigmoidTopK,
        MoeRecipe::SoftmaxRoutedNoShared => MoeRouterInput::SoftmaxTopK,
    };
    let (params, router) = prepare_decode(&experts, ctx, params, router)?;
    let _selection = moe_program::select_decode(ctx, &params, router)?;
    validate_decode(ctx, &experts, &params)?;
    let _basis = expected_basis(&experts, params.dtypes.routed_gate_up)?;
    let _grammar = decode_combine(&experts, &params)?;
    Ok(())
}

/// Seal the non-root routed-contrib decode call: indexed experts (plus any
/// required activation rotation) over the root-authoritative route IDs
/// already resident in the rank's top-k buffers. No router runs in this
/// call — per-rank re-routing is exactly the divergence this removes, so a
/// mode/binding combination that would re-route can never seal here. The
/// proof must authorize THIS layer and plan with matching route width and
/// expert count; a mismatched role, layer, contract, k, or n_exp fails
/// before any launch. Public [`seal_decode_with_router`] cannot open this
/// path.
pub fn seal_ep_routed_contrib<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoeParams<'a>,
    proof: &MoeRouteProducerProof,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    if params.ep_mode != MoeEpMode::RootRoutedPartial {
        return Err(invalid(
            "routed-contrib decode requires RootRoutedPartial mode; refusing before launch",
        ));
    }
    require_compact_ep_binding(&experts)?;
    if experts.local_rank() == 0 {
        return Err(invalid(
            "routed-contrib decode runs on non-root ranks; the root runs the full routing call",
        ));
    }
    let contract = experts.execution_contract().ok_or_else(|| {
        invalid("routed-contrib decode requires a plan-bound execution contract; refusing before launch")
    })?;
    if !contract.is_root_routed_ep() {
        return Err(invalid(format!(
            "routed-contrib decode requires the root-routed execution contract, got '{}'; refusing before launch",
            contract.execution()
        )));
    }
    if contract.contract_id() != proof.contract_id {
        return Err(invalid(
            "routed-contrib proof contract disagrees with the execution contract; refusing before launch",
        ));
    }
    let contract_layer = contract.layer().ok_or_else(|| {
        invalid("routed-contrib decode requires a concrete contract layer; refusing before launch")
    })?;
    if proof.layer != contract_layer || proof.layer != params.layer_idx as usize {
        return Err(invalid(format!(
            "routed-contrib proof layer {} disagrees with contract layer {contract_layer} / params.layer_idx {}; refusing before launch",
            proof.layer, params.layer_idx
        )));
    }
    if proof.k != params.k || proof.n_exp != params.n_exp || params.n_exp != experts.n_experts() {
        return Err(invalid(format!(
            "routed-contrib proof covers [{} x {}], call needs [{} x {}]; refusing before launch",
            proof.k, proof.n_exp, params.k, params.n_exp
        )));
    }
    seal_indexed_decode(experts, ctx, params, MoeRouterInput::PrecomputedSoftmaxTopK)
}

/// Seal a grouped-prefill parameter record using the router implied by its
/// declared recipe and prelude route authority.
pub fn seal_prefill<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoePrefillParams<'a>,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    let router = match params.recipe {
        crate::families::moe::MoeRecipe::SoftmaxGatedShared { .. } => match params.prelude.route {
            PrefillRouteMode::AdoptRoot { .. } => MoeRouterInput::PrecomputedSoftmaxTopK,
            _ => MoeRouterInput::SoftmaxTopK,
        },
        crate::families::moe::MoeRecipe::SigmoidRoutedNoShared => MoeRouterInput::SigmoidTopK,
        crate::families::moe::MoeRecipe::SoftmaxRoutedNoShared => MoeRouterInput::SoftmaxTopK,
    };
    seal_prefill_with_router(experts, ctx, params, router)
}

/// Shared launch-free prefill admission used by both the real sealer and
/// whole-step preflight.
fn prepare_prefill<'a>(
    experts: &BoundMoeExperts<'a>,
    ctx: &DispatchCtx,
    params: MoePrefillParams<'a>,
    router: MoeRouterInput,
) -> Result<(MoePrefillParams<'a>, MoeRouterInput), DispatchError> {
    require_context_device(ctx, experts)?;
    require_single_or_owner_routed(experts)?;
    if let Some(tile) = params.ep_tile_exchange {
        let (rank, _, n_experts) = tile.exchange.owners();
        if rank != experts.local_rank() || n_experts != experts.n_experts() {
            return Err(invalid(format!(
                "EP tile exchange of rank {rank} over {n_experts} experts does not match the \
                 binding (rank {}/{} over {} experts); refusing before launch",
                experts.local_rank(),
                experts.rank_count(),
                experts.n_experts()
            )));
        }
    }
    let expected = match params.recipe {
        crate::families::moe::MoeRecipe::SoftmaxGatedShared { .. } => match params.prelude.route {
            PrefillRouteMode::AdoptRoot { .. } => MoeRouterInput::PrecomputedSoftmaxTopK,
            _ => MoeRouterInput::SoftmaxTopK,
        },
        crate::families::moe::MoeRecipe::SigmoidRoutedNoShared => MoeRouterInput::SigmoidTopK,
        crate::families::moe::MoeRecipe::SoftmaxRoutedNoShared => MoeRouterInput::SoftmaxTopK,
    };
    if router != expected {
        return Err(invalid(
            "prefill router does not match the declared MoE recipe",
        ));
    }
    validate_prefill(ctx, experts, &params)?;
    Ok((params, router))
}

/// Internal checked prefill adapter. Public callers select the router from
/// [`MoePrefillParams::recipe`]; this function remains private so an
/// architecture cannot bypass the typed recipe declaration.
fn seal_prefill_with_router<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoePrefillParams<'a>,
    router: MoeRouterInput,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    let (params, router) = prepare_prefill(&experts, ctx, params, router)?;
    let selection = moe_program::select_prefill(ctx, &params)?;
    let basis = expected_basis(&experts, params.dtypes.routed_gate_up)?;
    let contribution = if params.routed_out.is_some() {
        MoeContribution::ZeroedPartial
    } else {
        MoeContribution::Residual
    };
    let mut call = SealedMoeCall {
        invocation: NEXT_INVOCATION.fetch_add(1, Ordering::Relaxed),
        dispatch_ctx: ctx,
        experts,
        protocol: MoeProtocol::GroupedPrefill,
        router,
        contribution,
        shared: if params.recipe.routed_only() {
            MoeSharedContribution::None
        } else {
            MoeSharedContribution::PerRankResidual
        },
        activation: ActivationIdentity::new(ActivationInput::PreRotated, basis),
        selection: MoeKernelSelection::Prefill(selection),
        params: SealedParams::Prefill(params),
        route_receipt: None,
        batched: None,
    };
    if let SealedParams::Prefill(params) = &call.params {
        if let PrefillRouteMode::AdoptRoot { proof } = params.prelude.route {
            let receipt = adopt_prefill_route(&call, proof)?;
            call.attach_route_receipt(receipt)?;
        }
    }
    Ok(call)
}

/// Launch-free grouped-prefill preflight.  It shares the same binding,
/// recipe, resource, and kernel-selection checks as `seal_prefill` without
/// allocating a sealed call or minting an invocation.
pub fn preflight_prefill<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &DispatchCtx,
    params: MoePrefillParams<'a>,
) -> Result<(), DispatchError> {
    let router = match params.recipe {
        crate::families::moe::MoeRecipe::SoftmaxGatedShared { .. } => match params.prelude.route {
            PrefillRouteMode::AdoptRoot { .. } => MoeRouterInput::PrecomputedSoftmaxTopK,
            _ => MoeRouterInput::SoftmaxTopK,
        },
        MoeRecipe::SigmoidRoutedNoShared => MoeRouterInput::SigmoidTopK,
        MoeRecipe::SoftmaxRoutedNoShared => MoeRouterInput::SoftmaxTopK,
    };
    let (params, _router) = prepare_prefill(&experts, ctx, params, router)?;
    let _selection = moe_program::select_prefill(ctx, &params)?;
    let _basis = expected_basis(&experts, params.dtypes.routed_gate_up)?;
    Ok(())
}

/// Seal a compact EP grouped-prefill call. Root-routed EP is a softmax-only
/// protocol; sigmoid/no-shared recipes are rejected before publication.
pub fn seal_prefill_ep<'a>(
    experts: BoundMoeExperts<'a>,
    ctx: &'a DispatchCtx,
    params: MoePrefillParams<'a>,
) -> Result<SealedMoeCall<'a>, DispatchError> {
    if !matches!(params.recipe, MoeRecipe::SoftmaxGatedShared { .. }) {
        return Err(invalid(
            "compact EP prefill supports only SoftmaxGatedShared",
        ));
    }
    require_context_device(ctx, &experts)?;
    require_compact_ep_binding(&experts)?;
    if params.routed_out.is_none() {
        return Err(invalid(
            "compact EP prefill requires the zeroed routed partial (routed_out=Some); refusing before launch",
        ));
    }
    let router = match params.prelude.route {
        PrefillRouteMode::AdoptRoot { .. } => MoeRouterInput::PrecomputedSoftmaxTopK,
        PrefillRouteMode::ProduceRoot { .. } => MoeRouterInput::SoftmaxTopK,
        PrefillRouteMode::Replicated => {
            return Err(invalid(
                "compact EP prefill requires ProduceRoot or AdoptRoot route authority",
            ));
        }
    };
    // Reuse the common binding/selection path without its Single-rank check.
    validate_prefill(ctx, &experts, &params)?;
    let selection = moe_program::select_prefill(ctx, &params)?;
    let basis = expected_basis(&experts, params.dtypes.routed_gate_up)?;
    let mut call = SealedMoeCall {
        invocation: NEXT_INVOCATION.fetch_add(1, Ordering::Relaxed),
        dispatch_ctx: ctx,
        experts,
        protocol: MoeProtocol::GroupedPrefill,
        router,
        contribution: MoeContribution::ZeroedPartial,
        shared: MoeSharedContribution::PerRankResidual,
        activation: ActivationIdentity::new(ActivationInput::PreRotated, basis),
        selection: MoeKernelSelection::Prefill(selection),
        params: SealedParams::Prefill(params),
        route_receipt: None,
        batched: None,
    };
    if let SealedParams::Prefill(params) = &call.params {
        if let PrefillRouteMode::AdoptRoot { proof } = params.prelude.route {
            let receipt = adopt_prefill_route(&call, proof)?;
            call.attach_route_receipt(receipt)?;
        }
    }
    Ok(call)
}
fn require_context_device(
    ctx: &DispatchCtx,
    experts: &BoundMoeExperts<'_>,
) -> Result<(), DispatchError> {
    if ctx.device_id() != experts.physical_device() {
        return Err(invalid(format!(
            "sealed MoE dispatch context device {} disagrees with expert binding device {}",
            ctx.device_id(),
            experts.physical_device()
        )));
    }
    Ok(())
}

/// Admit a Single binding (rank 0 of 1) or an owner-routed EP rank: a binding
/// adapted from a sealed plan whose contract is the owner-routed EP route,
/// whose rank lies inside the plan's mesh and owns at least one expert.
fn require_single_or_owner_routed(experts: &BoundMoeExperts<'_>) -> Result<(), DispatchError> {
    if experts.rank_count() == 1 && experts.local_rank() == 0 {
        return Ok(());
    }
    let Some(contract) = experts.execution_contract() else {
        return Err(invalid(format!(
            "sealed MoE rank {}/{} has no plan-bound execution contract; refusing before launch",
            experts.local_rank(),
            experts.rank_count()
        )));
    };
    if !contract.is_owner_routed_ep() {
        return Err(invalid(format!(
            "sealed MoE rank {}/{} contract '{}' is not the owner-routed EP route; refusing before launch",
            experts.local_rank(),
            experts.rank_count(),
            contract.execution()
        )));
    }
    if experts.local_rank() >= experts.rank_count()
        || contract.physical_devices().len() != experts.rank_count()
    {
        return Err(invalid(format!(
            "owner-routed EP rank {}/{} is outside the sealed {}-rank mesh; refusing before launch",
            experts.local_rank(),
            experts.rank_count(),
            contract.physical_devices().len()
        )));
    }
    if experts.local_expert_ids().is_empty() {
        return Err(invalid(format!(
            "owner-routed EP rank {} owns no expert; refusing before launch",
            experts.local_rank()
        )));
    }
    Ok(())
}
/// Admit a plan-bound compact EP binding (root-routed decode or compact
/// prefill). Grouped-prefill Single (`seal_prefill`/`seal_prefill_with_router`)
/// keeps `require_single_binding` and never calls this.
fn require_compact_ep_binding(experts: &BoundMoeExperts<'_>) -> Result<(), DispatchError> {
    if experts.rank_count() == 0 || experts.local_rank() >= experts.rank_count() {
        return Err(invalid(format!(
            "sealed EP MoE admits compact ranks only (rank={}/{}); refusing before launch",
            experts.local_rank(),
            experts.rank_count()
        )));
    }
    if experts.execution_contract().is_none() {
        return Err(invalid(
            "sealed EP MoE requires a plan-bound execution contract; refusing before launch",
        ));
    }
    Ok(())
}

/// Root-routed decode preflight: the root's per-rank `Step::Moe` may only
/// seal when the bound table authorizes the root-routed partial AND this
/// GPU runs the on-device top-K path. Everything here is checked before
/// any launch:
/// - plan-bound compact owners under the root-routed execution contract,
/// - the root rank (non-roots seal through [`seal_ep_routed_contrib`]),
/// - route width exactly k=8 (the broadcast route width),
/// - the GPU top-K path (the generic CPU-top-K fallback re-routes on host
///   and is rejected, not fallen back to).
/// The partial path folds the weighted combine straight into the zeroed
/// partial, so it needs neither expanded rows nor the down-last gate.
fn preflight_root_routed_decode(
    ctx: &DispatchCtx,
    experts: &BoundMoeExperts<'_>,
    params: &MoeParams<'_>,
) -> Result<(), DispatchError> {
    require_compact_ep_binding(experts)?;
    let contract = experts
        .execution_contract()
        .ok_or_else(|| invalid("root-routed EP decode requires a plan-bound execution contract"))?;
    if !contract.is_root_routed_ep() {
        return Err(invalid(format!(
            "root-routed EP decode requires the root-routed execution contract, got '{}'",
            contract.execution()
        )));
    }
    if experts.local_rank() != 0 {
        return Err(invalid(
            "root-routed EP decode seals the routing call on the root rank; non-roots use seal_ep_routed_contrib",
        ));
    }
    if params.k != 8 {
        return Err(invalid(format!(
            "root-routed EP decode requires route width k=8, got {}",
            params.k
        )));
    }
    let res = MoeResolution::resolve_arch(&params.dtypes, params.k, ctx.arch.has_wmma());
    if !res.use_gpu_topk {
        return Err(invalid(
            "root-routed EP decode requires the GPU top-K path; the CPU-top-K fallback is rejected",
        ));
    }
    Ok(())
}
fn validate_weight_ref(
    weight: &WeightRef<'_>,
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<(), DispatchError> {
    if weight.m != rows || weight.k != cols {
        return Err(invalid(format!(
            "{name} logical shape [{}, {}] does not match [{rows}, {cols}]",
            weight.m, weight.k
        )));
    }
    if matches!(weight.dtype, DType::F32 | DType::F16 | DType::BF16) {
        require_elements(
            weight.buf,
            rows.checked_mul(cols)
                .ok_or_else(|| invalid(format!("{name} shape overflows")))?,
            name,
        )
    } else if weight.buf.buf.size() == 0 {
        Err(invalid(format!("{name} has an empty encoded buffer")))
    } else {
        Ok(())
    }
}

fn validate_normalization(
    normalization: &MoeNormalization<'_>,
    hidden: usize,
    plain_required: usize,
) -> Result<(), DispatchError> {
    if let MoeNormalization::RmsNorm {
        weight,
        plain_out,
        eps,
    } = normalization
    {
        if !eps.is_finite() || *eps <= 0.0 {
            return Err(invalid("RMSNorm epsilon must be finite and positive"));
        }
        require_elements(weight, hidden, "MoE RMSNorm weight")?;
        require_elements(plain_out, plain_required, "MoE RMSNorm output")?;
    }
    Ok(())
}

fn validate_shared_decode(params: &MoeParams<'_>, hidden: usize) -> Result<(), DispatchError> {
    match (params.recipe, params.shared.as_ref(), params.dtypes.shared) {
        (MoeRecipe::SoftmaxGatedShared { .. }, Some(shared), Some(dtypes)) => {
            if shared.intermediate == 0 {
                return Err(invalid("shared decode intermediate dimension is zero"));
            }
            validate_weight_ref(
                &shared.weights.selector,
                1,
                hidden,
                "shared selector weight",
            )?;
            validate_weight_ref(
                &shared.weights.gate,
                shared.intermediate,
                hidden,
                "shared gate weight",
            )?;
            validate_weight_ref(
                &shared.weights.up,
                shared.intermediate,
                hidden,
                "shared up weight",
            )?;
            validate_weight_ref(
                &shared.weights.down,
                hidden,
                shared.intermediate,
                "shared down weight",
            )?;
            if [
                shared.weights.selector.dtype,
                shared.weights.gate.dtype,
                shared.weights.up.dtype,
                shared.weights.down.dtype,
            ] != [dtypes.selector, dtypes.gate, dtypes.up, dtypes.down]
            {
                return Err(invalid(
                    "shared decode weight dtypes disagree with MoeDtypes",
                ));
            }
            require_elements(shared.scalar, 1, "shared decode scalar")?;
            require_elements(shared.gate_out, shared.intermediate, "shared decode gate")?;
            require_elements(shared.up_out, shared.intermediate, "shared decode up")?;
            Ok(())
        }
        (MoeRecipe::SoftmaxGatedShared { .. }, None, _) => {
            Err(invalid("SoftmaxGatedShared decode requires shared weights"))
        }
        (MoeRecipe::SoftmaxGatedShared { .. }, Some(_), None) => Err(invalid(
            "shared decode weights require shared dtype metadata",
        )),
        (MoeRecipe::SigmoidRoutedNoShared | MoeRecipe::SoftmaxRoutedNoShared, None, None) => Ok(()),
        (
            recipe @ (MoeRecipe::SigmoidRoutedNoShared | MoeRecipe::SoftmaxRoutedNoShared),
            Some(_),
            _,
        ) => Err(invalid(format!(
            "{recipe:?} decode cannot bind shared weights"
        ))),
        (
            recipe @ (MoeRecipe::SigmoidRoutedNoShared | MoeRecipe::SoftmaxRoutedNoShared),
            None,
            Some(_),
        ) => Err(invalid(format!(
            "{recipe:?} decode cannot bind shared dtypes"
        ))),
    }
}

fn validate_shared_prefill(
    params: &MoePrefillParams<'_>,
    hidden: usize,
) -> Result<(), DispatchError> {
    match (
        params.recipe,
        params.prelude.shared.as_ref(),
        params.dtypes.shared,
    ) {
        (MoeRecipe::SoftmaxGatedShared { .. }, Some(shared), Some(dtypes)) => {
            if shared.intermediate == 0 {
                return Err(invalid("shared prefill intermediate dimension is zero"));
            }
            validate_weight_ref(
                &shared.weights.selector,
                1,
                hidden,
                "shared prefill selector weight",
            )?;
            validate_weight_ref(
                &shared.weights.gate,
                shared.intermediate,
                hidden,
                "shared prefill gate weight",
            )?;
            validate_weight_ref(
                &shared.weights.up,
                shared.intermediate,
                hidden,
                "shared prefill up weight",
            )?;
            validate_weight_ref(
                &shared.weights.down,
                params.down_m,
                shared.intermediate,
                "shared prefill down weight",
            )?;
            if [
                shared.weights.selector.dtype,
                shared.weights.gate.dtype,
                shared.weights.up.dtype,
                shared.weights.down.dtype,
            ] != [dtypes.selector, dtypes.gate, dtypes.up, dtypes.down]
            {
                return Err(invalid(
                    "shared prefill weight dtypes disagree with MoeDtypes",
                ));
            }
            let rows = params.batch_size;
            let intermediate = rows
                .checked_mul(shared.intermediate)
                .ok_or_else(|| invalid("shared prefill scratch capacity overflows"))?;
            require_elements(shared.scalar, rows, "shared prefill scalar")?;
            require_elements(shared.gate_out, intermediate, "shared prefill gate")?;
            require_elements(shared.up_out, intermediate, "shared prefill up")?;
            require_elements(shared.rotated, intermediate, "shared prefill activation")?;
            Ok(())
        }
        (MoeRecipe::SoftmaxGatedShared { .. }, None, _) => Err(invalid(
            "SoftmaxGatedShared prefill requires shared weights",
        )),
        (MoeRecipe::SoftmaxGatedShared { .. }, Some(_), None) => Err(invalid(
            "shared prefill weights require shared dtype metadata",
        )),
        (MoeRecipe::SigmoidRoutedNoShared | MoeRecipe::SoftmaxRoutedNoShared, None, None) => Ok(()),
        (
            recipe @ (MoeRecipe::SigmoidRoutedNoShared | MoeRecipe::SoftmaxRoutedNoShared),
            Some(_),
            _,
        ) => Err(invalid(format!(
            "{recipe:?} prefill cannot bind shared weights"
        ))),
        (
            recipe @ (MoeRecipe::SigmoidRoutedNoShared | MoeRecipe::SoftmaxRoutedNoShared),
            None,
            Some(_),
        ) => Err(invalid(format!(
            "{recipe:?} prefill cannot bind shared dtypes"
        ))),
    }
}

fn validate_decode(
    ctx: &DispatchCtx,
    experts: &BoundMoeExperts<'_>,
    params: &MoeParams<'_>,
) -> Result<(), DispatchError> {
    if params.routed_experts.mutable_residency().is_some() && ctx.arch.arch() != "gfx1201" {
        return Err(invalid("mutable residency decode requires exact gfx1201"));
    }
    if params.routed_experts.mutable_residency().is_some()
        && (params.cpu_deferred_experts
            || params.routed_experts.cpu_split().is_some()
            || params.ep_mode != MoeEpMode::None)
    {
        return Err(invalid(
            "mutable residency decode refuses CPU splice/split and EP",
        ));
    }
    if params.batch_size != 1 {
        return Err(invalid(format!(
            "indexed decode requires batch_size=1, got {}",
            params.batch_size
        )));
    }
    if params.hidden == 0 || params.mi == 0 {
        return Err(invalid("decode dimensions must be nonzero"));
    }

    if params.n_exp == 0 || params.k == 0 || params.k > params.n_exp {
        return Err(invalid(format!(
            "decode route width k={} is outside 1..={}",
            params.k, params.n_exp
        )));
    }
    if params.defer_routed_combine && params.routed_out.is_some() {
        return Err(invalid("deferred routed combine requires routed_out=None"));
    }
    if params.recipe.routed_only()
        && (!sigmoid_decode_width_ok(params)
            || params.ep_mode != MoeEpMode::None
            || params.defer_routed_combine)
    {
        return Err(invalid(
            "routed-only MoE decode requires k=8 (k<=8 with a selection bias), no EP, and no deferred combine",
        ));
    }
    validate_selection_bias(params)?;
    validate_normalization(&params.normalization, params.hidden, params.hidden)?;
    validate_shared_decode(params, params.hidden)?;
    // Precomputed never lowers the router projection, so the gate is not read.
    if !matches!(
        params.selection_bias,
        Some(MoeSelectionBias {
            scores: MoeScores::Precomputed,
            ..
        })
    ) {
        validate_weight_ref(
            &params.router,
            params.n_exp,
            params.hidden,
            "decode router weight",
        )?;
    }
    let gate_up_rows = params
        .mi
        .checked_mul(2)
        .ok_or_else(|| invalid("decode gate/up dimension overflows"))?;
    validate_expert_shape_and_dtype(
        experts,
        params.n_exp,
        gate_up_rows,
        params.hidden,
        params.hidden,
        params.mi,
        params.dtypes.routed_gate_up,
        params.dtypes.routed_down,
        params.dtypes.routed_has_mixed_experts,
        params.dtypes.per_expert_gate_up.as_deref(),
        params.dtypes.per_expert_down.as_deref(),
    )?;
    validate_live_binding(
        experts,
        Some(params.routed_experts),
        params.expert_gate_up_ptrs,
        params.expert_down_ptrs,
        params.expert_down_awq_ptrs,
        params.expert_dtype_tags,
        params.expert_ptrs_host,
    )?;
    // An explicit tier layer's replay dereferences the uploaded pointer
    // tables: their host mirror is mandatory on every call, not only on a
    // specialized retained body.
    if experts
        .cache
        .live
        .as_ref()
        .is_some_and(|live| live.tier.is_some())
        && params.expert_ptrs_host.is_none()
    {
        return Err(invalid(
            "tier-bound sealed MoE decode requires the host expert pointer entries \
             (expert_ptrs_host) that the tier pointer tables were uploaded from",
        ));
    }
    validate_dtype_tag_table(
        params.expert_dtype_tags,
        params.n_exp,
        params.dtypes.routed_has_mixed_experts,
    )?;
    validate_pointer_table(params.expert_gate_up_ptrs, params.n_exp, "decode gate/up")?;
    validate_pointer_table(params.expert_down_ptrs, params.n_exp, "decode down")?;
    if let Some(table) = params.expert_down_awq_ptrs {
        validate_pointer_table(table, params.n_exp, "decode down AWQ")?;
    }
    require_elements(params.x_norm, params.hidden, "decode x_norm")?;
    require_elements(params.x_residual, params.hidden, "decode residual")?;
    require_elements(params.router_logits, params.n_exp, "decode router logits")?;
    require_bytes(
        params.topk_indices,
        params
            .k
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| invalid("decode top-k index capacity overflows"))?,
        "decode top-k indices",
    )?;
    require_elements(params.topk_weights, params.k, "decode top-k weights")?;
    require_elements(
        params.x_rot_local,
        params.hidden,
        "decode rotated activation",
    )?;
    require_elements(
        params.gate_up_buf,
        2usize
            .checked_mul(params.mi)
            .ok_or_else(|| invalid("decode gate/up scratch overflows"))?,
        "decode gate/up scratch",
    )?;
    require_elements(
        params.ffn_hidden,
        params.mi,
        "decode routed activation scratch",
    )?;
    require_elements(params.ffn_out, params.hidden, "decode output scratch")?;
    let gate_capacity = params
        .k
        .checked_mul(params.mi)
        .ok_or_else(|| invalid("decode gate batch capacity overflows"))?;
    require_elements(params.gate_batch, gate_capacity, "decode gate batch")?;
    require_elements(params.up_batch, gate_capacity, "decode up batch")?;
    require_elements(params.rot_batch, gate_capacity, "decode rotation batch")?;
    require_elements(
        params.down_expanded,
        params
            .k
            .checked_mul(params.hidden)
            .ok_or_else(|| invalid("decode expanded down capacity overflows"))?,
        "decode expanded down",
    )?;
    if let Some(partial) = params.routed_out {
        require_elements(partial, params.hidden, "decode routed partial")?;
    }
    Ok(())
}

/// Admission of a grouped-prefill-protocol call over a mutable-residency expert set: an
/// exact-cache verify or repair window, or a short dirty prompt tile that reads the published
/// residency (PLAN A2; `docs/expert-cache/ROUTE-INVENTORY.md` §7).
///
/// Every kernel the admitted route can launch reads the routed pointer tables through the
/// table address in its kernarg at execute time, at any row count. Everything that reads
/// table contents at plan or bind time, or leaves the device, is refused here, before sealing:
/// * exact gfx1201 and at least 2 rows (one row is the indexed decode seal). No upper bound:
///   the rows only pick among the qualified arms; the tile that would read a stage is
///   refused by the stage-table rule below;
/// * the sealed QT44/QT53 grouped route only: no generic, FP8 or expert-slab lowering and
///   no expert-IU4 or MQ2-Lloyd arm (GU-14/DOWN-13, GU-16/DOWN-15 are not reachable);
/// * no stage tables (TAB-3/TAB-5 are filled from host entries at plan time);
/// * no CPU splice or split (HOST-1..4) and no EP partial, gather or exchange;
/// * no AWQ or dtype-tag tables.
///
/// Kernel selection then reads only the binding's plan-derived host bit (the tier
/// identity's `any_host`), never the current placement, and the call's launch authority
/// is its live reader lease at the current image epoch ([`validate_live_binding`]).
fn validate_mutable_prefill(
    ctx: &DispatchCtx,
    params: &MoePrefillParams<'_>,
) -> Result<(), DispatchError> {
    use crate::families::moe::MoeRouteCapability::{Qt44Qt53Grouped, Qt44Qt53GroupedSymmetric};
    if ctx.arch.arch() != "gfx1201" {
        return Err(invalid("mutable residency prefill requires exact gfx1201"));
    }
    if params.batch_size < 2 {
        return Err(invalid(format!(
            "mutable residency prefill serves windows and prompt tiles of at least 2 rows, got {} rows",
            params.batch_size
        )));
    }
    if !params.route_policy.is_some_and(|policy| {
        matches!(
            policy.capability,
            Qt44Qt53Grouped | Qt44Qt53GroupedSymmetric
        )
    }) || params.expert_iu4.is_some()
        || params.mq2_lloyd.is_some()
    {
        return Err(invalid(
            "mutable residency prefill requires the sealed QT44/QT53 grouped route",
        ));
    }
    if params.expert_stage_ptrs.is_some() {
        return Err(invalid(
            "mutable residency prefill refuses stage tables (filled from host entries at plan time)",
        ));
    }
    if params.cpu_deferred_experts
        || params.routed_experts.cpu_split().is_some()
        || params.routed_out.is_some()
        || params.ep_row_gather.is_some()
        || params.ep_tile_exchange.is_some()
        || params.shared_down_out.is_some()
        || !matches!(params.prelude.route, PrefillRouteMode::Replicated)
    {
        return Err(invalid(
            "mutable residency prefill refuses CPU splice/split and EP",
        ));
    }
    if params.expert_down_awq_ptrs.is_some()
        || params.down_awq_scale.is_some()
        || params.expert_dtype_tags.is_some()
    {
        return Err(invalid(
            "mutable residency prefill refuses AWQ and dtype-tag tables",
        ));
    }
    Ok(())
}

fn validate_prefill(
    ctx: &DispatchCtx,
    experts: &BoundMoeExperts<'_>,
    params: &MoePrefillParams<'_>,
) -> Result<(), DispatchError> {
    let mutable = params.routed_experts.mutable_residency().is_some();
    if mutable {
        validate_mutable_prefill(ctx, params)?;
        // Launch authority before any other work: the window's reader lease at the current
        // image epoch, and the published entries it leased.
        validate_live_binding(
            experts,
            Some(params.routed_experts),
            params.expert_gate_up_ptrs,
            params.expert_down_ptrs,
            params.expert_down_awq_ptrs,
            params.expert_dtype_tags,
            params.expert_ptrs_host,
        )?;
    }
    if params.batch_size == 0 {
        return Err(invalid("grouped prefill batch_size is zero"));
    }
    if params.mi == 0 || params.down_m == 0 || params.down_k == 0 || params.gate_up_k == 0 {
        return Err(invalid("prefill dimensions must be nonzero"));
    }
    require_recipe_feature(params.recipe)?;
    if params.n_exp == 0 || params.k_top == 0 || params.k_top > params.n_exp {
        return Err(invalid(format!(
            "prefill route width k_top={} is outside 1..={}",
            params.k_top, params.n_exp
        )));
    }
    validate_selection_bias_fields(
        params.recipe,
        params.prelude.norm_topk_prob,
        params.n_exp,
        params.prelude.selection_bias,
    )?;
    if params.recipe.routed_only() {
        if let Some(bias) = params.prelude.selection_bias {
            if bias.scores != crate::families::moe::MoeScores::Sigmoid {
                return Err(invalid(
                    "biased prefill sigmoid router requires MoeScores::Sigmoid",
                ));
            }
            if !(1..=MOE_BIASED_SIGMOID_MAX_K).contains(&params.k_top) {
                return Err(invalid(format!(
                    "biased sigmoid MoE prefill requires k_top in 1..={MOE_BIASED_SIGMOID_MAX_K}, got {}",
                    params.k_top
                )));
            }
            if params.n_exp > 256 {
                return Err(invalid(format!(
                    "biased sigmoid MoE prefill requires n_exp <= 256, got {}",
                    params.n_exp
                )));
            }
        } else if params.k_top != 8 {
            return Err(invalid(format!(
                "routed-only MoE prefill requires k_top=8, got {}",
                params.k_top
            )));
        }
        if !matches!(params.prelude.route, PrefillRouteMode::Replicated) {
            return Err(invalid(
                "routed-only MoE prefill requires replicated route authority",
            ));
        }
    }
    let total_slots = params
        .batch_size
        .checked_mul(params.k_top)
        .ok_or_else(|| invalid("prefill route slot count overflows"))?;
    let hidden = params.gate_up_k;
    let batch_hidden = params
        .batch_size
        .checked_mul(hidden)
        .ok_or_else(|| invalid("prefill hidden capacity overflows"))?;
    validate_grouped_m_total_max(total_slots, params.n_exp, params.m_total_max)?;
    validate_normalization(&params.prelude.normalization, hidden, batch_hidden)?;
    validate_shared_prefill(params, hidden)?;
    validate_weight_ref(
        &params.prelude.router,
        params.n_exp,
        hidden,
        "prefill router weight",
    )?;
    let score_shape = [params.batch_size, params.n_exp];
    let score_elements = params
        .batch_size
        .checked_mul(params.n_exp)
        .ok_or_else(|| invalid("prefill router score capacity overflows"))?;
    require_elements(
        params.prelude.router_logits,
        score_elements,
        "prefill router logits",
    )?;
    if params.prelude.router_scores.shape.as_slice() != score_shape {
        return Err(invalid(format!(
            "prefill router scores shape {:?} must be [{}, {}]",
            params.prelude.router_scores.shape, params.batch_size, params.n_exp
        )));
    }
    if params.recipe == MoeRecipe::SoftmaxRoutedNoShared
        && params.prelude.router_scores.buf.as_ptr() == params.prelude.router_logits.buf.as_ptr()
    {
        return Err(invalid(
            "routed-only softmax prefill needs router scores distinct from the logits",
        ));
    }
    require_elements(
        params.prelude.router_scores,
        score_elements,
        "prefill router scores",
    )?;
    match params.prelude.q8_router_policy {
        MoeQ8RouterPolicy::DispatcherEntry => {}
        MoeQ8RouterPolicy::RowsExact => {
            if params.prelude.router.dtype != DType::Q8_0 {
                return Err(DispatchError::UnsupportedVariant {
                    family: "moe",
                    variant: "rows-exact-router-q8-only",
                    arch: "",
                    quant: "",
                });
            }
            if params.recipe != MoeRecipe::SigmoidRoutedNoShared {
                return Err(DispatchError::UnsupportedVariant {
                    family: "moe",
                    variant: "rows-exact-router-sigmoid-only",
                    arch: "",
                    quant: "",
                });
            }
            // HIPF-1946 S2: the sigmoid reads the score view in place. A
            // score buffer distinct from the logits would read stale scores,
            // so the row-exact route requires the alias that the decode
            // route has (North binds the same allocation for both).
            if params.prelude.router_scores.buf.as_ptr()
                != params.prelude.router_logits.buf.as_ptr()
            {
                return Err(DispatchError::UnsupportedVariant {
                    family: "moe",
                    variant: "rows-exact-router-scores-alias",
                    arch: "",
                    quant: "",
                });
            }
        }
        MoeQ8RouterPolicy::FreshFp16Wmma { scratch, .. } => {
            if params.prelude.router.dtype != DType::Q8_0 {
                return Err(invalid(
                    "fresh FP16 router projection is only valid for Q8 router weights",
                ));
            }
            require_elements(
                scratch,
                params
                    .batch_size
                    .checked_mul(params.prelude.router.k)
                    .ok_or_else(|| invalid("fresh router scratch capacity overflows"))?,
                "fresh router FP16 scratch",
            )?;
        }
    }
    validate_expert_shape_and_dtype(
        experts,
        params.n_exp,
        2usize
            .checked_mul(params.mi)
            .ok_or_else(|| invalid("prefill gate/up dimension overflows"))?,
        params.gate_up_k,
        params.down_m,
        params.down_k,
        params.dtypes.routed_gate_up,
        params.dtypes.routed_down,
        params.dtypes.routed_has_mixed_experts,
        params.dtypes.per_expert_gate_up.as_deref(),
        params.dtypes.per_expert_down.as_deref(),
    )?;
    if !mutable {
        // A frozen binding's host entries are not read here (the historical prefill
        // contract); a mutable one was checked under its lease above.
        validate_live_binding(
            experts,
            Some(params.routed_experts),
            params.expert_gate_up_ptrs,
            params.expert_down_ptrs,
            params.expert_down_awq_ptrs,
            params.expert_dtype_tags,
            None,
        )?;
    }
    validate_dtype_tag_table(
        params.expert_dtype_tags,
        params.n_exp,
        params.dtypes.routed_has_mixed_experts,
    )?;
    validate_pointer_table(params.expert_gate_up_ptrs, params.n_exp, "prefill gate/up")?;
    validate_pointer_table(params.expert_down_ptrs, params.n_exp, "prefill down")?;
    if let Some(table) = params.expert_down_awq_ptrs {
        validate_pointer_table(table, params.n_exp, "prefill down AWQ")?;
    }
    require_bytes(
        params.topk_indices,
        total_slots
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| invalid("prefill top-k index capacity overflows"))?,
        "prefill top-k indices",
    )?;
    require_elements(params.topk_weights, total_slots, "prefill top-k weights")?;
    require_elements(
        params.x_batch,
        params
            .batch_size
            .checked_mul(params.down_m)
            .ok_or_else(|| invalid("prefill residual capacity overflows"))?,
        "prefill residual",
    )?;
    require_elements(
        params.x_norm_batch,
        batch_hidden,
        "prefill normalized activation",
    )?;
    require_elements(
        params.x_rot_batch,
        batch_hidden,
        "prefill rotated activation",
    )?;
    // The specialized QT44/QT53 route sizes these six buffers by the kernel
    // arm it takes (BF16 grouped rows, shared-down fallback, fallback caps),
    // which needs the executing GPU: `validate_for_gpu` checks them through
    // `qt44_qt53_prefill::validate_scratch` before the first launch. Generic
    // routes keep the full-width F32 requirement.
    if params.route_policy.is_none() {
        let gate_capacity = total_slots
            .checked_mul(params.mi)
            .ok_or_else(|| invalid("prefill gate scratch capacity overflows"))?;
        require_elements(params.gate_batch, gate_capacity, "prefill gate scratch")?;
        require_elements(params.up_batch, gate_capacity, "prefill up scratch")?;
        require_elements(params.rot_batch, gate_capacity, "prefill rotation scratch")?;
        require_elements(
            params.down_expanded,
            total_slots
                .checked_mul(params.down_m)
                .ok_or_else(|| invalid("prefill expanded down capacity overflows"))?,
            "prefill expanded down",
        )?;
    }
    require_bytes(
        params.expert_token_counts,
        params
            .n_exp
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| invalid("prefill expert count capacity overflows"))?,
        "prefill expert token counts",
    )?;
    require_bytes(
        params.expert_offsets,
        params
            .n_exp
            .checked_add(1)
            .and_then(|count| count.checked_mul(std::mem::size_of::<u32>()))
            .ok_or_else(|| invalid("prefill expert offset capacity overflows"))?,
        "prefill expert offsets",
    )?;
    require_bytes(
        params.sorted_slot_index,
        params
            .m_total_max
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| invalid("prefill sorted slot capacity overflows"))?,
        "prefill sorted slots",
    )?;
    let expert_tile_bytes = (params.m_total_max / GROUPED_BLOCK_M)
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| invalid("prefill expert tile capacity overflows"))?;
    require_bytes(
        params.expert_tile_ids,
        expert_tile_bytes,
        "prefill expert tiles",
    )?;
    require_bytes(
        params.inverse_perm,
        total_slots
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| invalid("prefill inverse permutation capacity overflows"))?,
        "prefill inverse permutation",
    )?;
    if params.route_policy.is_none() {
        require_elements(
            params.y_gate_up_grouped,
            params
                .m_total_max
                .checked_mul(
                    2usize
                        .checked_mul(params.mi)
                        .ok_or_else(|| invalid("prefill grouped gate/up capacity overflows"))?,
                )
                .ok_or_else(|| invalid("prefill grouped gate/up capacity overflows"))?,
            "prefill grouped gate/up",
        )?;
        require_elements(
            params.y_down_grouped,
            params
                .m_total_max
                .checked_mul(params.down_m)
                .ok_or_else(|| invalid("prefill grouped down capacity overflows"))?,
            "prefill grouped down",
        )?;
    }
    if let Some(partial) = params.routed_out {
        require_elements(
            partial,
            params
                .batch_size
                .checked_mul(params.down_m)
                .ok_or_else(|| invalid("prefill routed partial capacity overflows"))?,
            "prefill routed partial",
        )?;
    }
    if let Some(scale) = params.down_awq_scale {
        require_elements(scale, 1, "prefill down AWQ scale")?;
    }
    Ok(())
}

/// Pure sealed-decode grammar resolver: the complete
/// mode × routed-target × shared × defer matrix. GPU-free so targeted
/// grammar tests exercise it without a device; the sealer wraps it with
/// binding, contract, and environment checks.
///
/// `local_rank`/`rank_count` come from the bound experts.
fn resolve_decode_grammar(
    mode: MoeEpMode,
    has_partial: bool,
    skip_shared: bool,
    defer: bool,
    local_rank: usize,
    rank_count: usize,
) -> Result<(MoeContribution, MoeSharedContribution), DispatchError> {
    let is_root = local_rank == 0;
    // The runtime driver passes `skip_shared = (rank != 0)`: the plan rank
    // and the driver rank must agree, or a rank would silently compute (or
    // drop) the replicated shared expert.
    let rank_matches_skip = skip_shared == !is_root;
    match mode {
        MoeEpMode::None => {
            // Single (classic or deferred-combine experiment): everything
            // accumulates into the residual; shared always runs.
            if !has_partial && !skip_shared {
                Ok((MoeContribution::Residual, MoeSharedContribution::None))
            } else {
                Err(invalid(
                    "single decode requires routed_out=None and skip_shared=false",
                ))
            }
        }
        MoeEpMode::RootRoutedPartial => {
            // Root-routed EP: zeroed partials, immediate weighted combine;
            // the root partial includes the shared expert exactly once,
            // non-root partials omit it. The all-reduced sum of partials
            // is the full routed-plus-shared contribution.
            if rank_count == 0 || local_rank >= rank_count {
                return Err(invalid(format!(
                    "root-routed EP rank {local_rank} is outside rank count {rank_count}"
                )));
            }
            if !has_partial || defer || !rank_matches_skip {
                return Err(invalid(
                    "root-routed EP requires routed_out=Some, \
                     defer_routed_combine=false, and skip_shared=(local_rank != 0)",
                ));
            }
            if is_root {
                Ok((
                    MoeContribution::ZeroedPartial,
                    MoeSharedContribution::RootPartial,
                ))
            } else {
                Ok((MoeContribution::ZeroedPartial, MoeSharedContribution::None))
            }
        }
    }
}

fn decode_combine(
    experts: &BoundMoeExperts<'_>,
    params: &MoeParams<'_>,
) -> Result<(MoeContribution, MoeSharedContribution), DispatchError> {
    resolve_decode_grammar(
        params.ep_mode,
        params.routed_out.is_some(),
        params.skip_shared,
        params.defer_routed_combine,
        experts.local_rank(),
        experts.rank_count(),
    )
}

fn validate_expert_shape_and_dtype(
    experts: &BoundMoeExperts<'_>,
    n_experts: usize,
    gate_up_rows: usize,
    gate_up_cols: usize,
    down_rows: usize,
    down_cols: usize,
    representative_gate_up: DType,
    representative_down: DType,
    mixed: bool,
    per_gate_up: Option<&[DType]>,
    per_down: Option<&[DType]>,
) -> Result<(), DispatchError> {
    if experts.n_experts() != n_experts {
        return Err(invalid(format!(
            "expert table has {} records, parameter record declares {n_experts}",
            experts.n_experts()
        )));
    }
    let expected_basis = dtype_rotation_plan(representative_gate_up);
    let expected_down_basis = dtype_rotation_plan(representative_down);
    if mixed {
        if per_gate_up.map_or(true, |values| values.len() != n_experts)
            || per_down.map_or(true, |values| values.len() != n_experts)
        {
            return Err(invalid(
                "mixed expert metadata must contain one gate/up and down dtype per expert",
            ));
        }
    } else if per_gate_up.is_some() || per_down.is_some() {
        return Err(invalid(
            "per-expert dtype tables are present for a non-mixed execution",
        ));
    }
    if gate_up_rows % 2 != 0 {
        return Err(invalid(format!(
            "fused gate/up row count {gate_up_rows} is not divisible by two"
        )));
    }
    let separate_gate_up_rows = gate_up_rows / 2;
    // Records of one layout share dtype, basis and shape: the first record of
    // each layout is checked in full, every other one only declares its
    // layout's dtypes (below).
    for (index, expert) in experts.layout_reps() {
        let resources = expert.resources();
        let expected_gate_up = per_gate_up.map_or(representative_gate_up, |values| values[index]);
        let gate_up_dtype = if let Some(gate_up) = resources.gate_up() {
            if gate_up.dtype().shipped_layout() != expected_gate_up.shipped_layout() {
                return Err(invalid(format!(
                    "expert {index} gate/up source '{}' dtype differs from the declared source metadata",
                    gate_up.source_name()
                )));
            }
            if dtype_rotation_plan(gate_up.dtype()) != expected_basis {
                return Err(invalid(format!(
                    "expert {index} gate/up source '{}' rotation basis differs from the activation basis",
                    gate_up.source_name()
                )));
            }
            validate_logical_shape(
                gate_up.shape(),
                gate_up_rows,
                gate_up_cols,
                "gate/up",
                index,
            )?;
            gate_up.dtype()
        } else {
            let gate = resources
                .gate()
                .ok_or_else(|| invalid("separate expert resources have no gate source"))?;
            let up = resources
                .up()
                .ok_or_else(|| invalid("separate expert resources have no up source"))?;
            if gate.dtype() != up.dtype() || gate.basis() != up.basis() {
                return Err(invalid(format!(
                    "expert {index} separate gate '{}' and up '{}' dtype or basis mismatch",
                    gate.source_name(),
                    up.source_name()
                )));
            }
            for (role, source) in [("gate", gate), ("up", up)] {
                if source.dtype().shipped_layout() != expected_gate_up.shipped_layout() {
                    return Err(invalid(format!(
                        "expert {index} separate {role} source '{}' dtype differs from the declared source metadata",
                        source.source_name()
                    )));
                }
                if dtype_rotation_plan(source.dtype()) != expected_basis {
                    return Err(invalid(format!(
                        "expert {index} separate {role} source '{}' rotation basis differs from the activation basis",
                        source.source_name()
                    )));
                }
                validate_logical_shape(
                    source.shape(),
                    separate_gate_up_rows,
                    gate_up_cols,
                    role,
                    index,
                )?;
            }
            gate.dtype()
        };
        if gate_up_dtype.shipped_layout() != expected_gate_up.shipped_layout() {
            return Err(invalid(format!(
                "expert {index} gate/up dtype differs from the declared source metadata"
            )));
        }
        if dtype_rotation_plan(gate_up_dtype) != expected_basis {
            return Err(invalid(format!(
                "expert {index} gate/up rotation basis differs from the activation basis"
            )));
        }

        let down = resources.down();
        let expected_down = per_down.map_or(representative_down, |values| values[index]);
        if down.dtype().shipped_layout() != expected_down.shipped_layout() {
            return Err(invalid(format!(
                "expert {index} down dtype differs from the declared source metadata"
            )));
        }
        if dtype_rotation_plan(down.dtype()) != expected_down_basis {
            return Err(invalid(format!(
                "expert {index} down rotation basis differs from its declared down dtype"
            )));
        }
        validate_logical_shape(down.shape(), down_rows, down_cols, "down", index)?;
    }
    // A record's dtypes are its layout's, checked above against the first
    // record's declarations: every record must declare the same.
    if let (Some(per_gate_up), Some(per_down)) = (per_gate_up, per_down) {
        for (index, &rep) in experts.table.layout_rep_of.iter().enumerate() {
            if per_gate_up[index] != per_gate_up[rep] {
                return Err(invalid(format!(
                    "expert {index} gate/up dtype differs from the declared source metadata"
                )));
            }
            if per_down[index] != per_down[rep] {
                return Err(invalid(format!(
                    "expert {index} down dtype differs from the declared source metadata"
                )));
            }
        }
    }
    Ok(())
}

fn build_live_binding(
    table: &ExpertTable,
    routed_experts: &dyn RoutedExpertWeights,
    gate_up_ptrs: &GpuTensor,
    down_ptrs: &GpuTensor,
    down_awq_ptrs: Option<&GpuTensor>,
    dtype_tags: Option<&GpuTensor>,
) -> Result<LiveMoeBinding, DispatchError> {
    let n_experts = table.n_experts();
    if routed_experts.len() != n_experts {
        return Err(invalid(format!(
            "live routed expert table has {} records, expected {n_experts}",
            routed_experts.len()
        )));
    }
    validate_pointer_table(gate_up_ptrs, n_experts, "live gate/up")?;
    validate_pointer_table(down_ptrs, n_experts, "live down")?;
    if let Some(table) = down_awq_ptrs {
        validate_pointer_table(table, n_experts, "live down AWQ")?;
    }
    validate_dtype_tag_table(dtype_tags, n_experts, table_has_mixed_dtypes(table)?)?;
    let tier = routed_experts.tier_identity().cloned();
    if let Some(tier) = &tier {
        validate_tier_binding(table, tier)?;
    }

    let gate_up_identity = LiveTensorIdentity::capture(gate_up_ptrs, "live gate/up")?;
    let down_identity = LiveTensorIdentity::capture(down_ptrs, "live down")?;
    let down_awq_identity = down_awq_ptrs
        .map(|table| LiveTensorIdentity::capture(table, "live down AWQ"))
        .transpose()?;
    let dtype_tag_tail = dtype_tag_tail_bytes(table)?;
    let dtype_tag_identity = dtype_tags
        .map(|tags| LiveTensorIdentity::capture_with_tail(tags, "live dtype tags", dtype_tag_tail))
        .transpose()?;

    let mut live_experts = Vec::with_capacity(n_experts);
    for (index, metadata) in table.experts().iter().enumerate() {
        let (gate_up, down) = routed_experts.get(index).ok_or_else(|| {
            invalid(format!(
                "live routed expert table is missing expert {index}"
            ))
        })?;
        if routed_experts.mutable_residency().is_some()
            && (gate_up.awq_scale.is_some() || down.awq_scale.is_some())
        {
            return Err(invalid(
                "mutable residency canonical experts refuse AWQ scales",
            ));
        }
        let gate_up = bind_live_weight(metadata, &gate_up, true, index, "gate/up")?;
        let down = bind_live_weight(metadata, &down, false, index, "down")?;
        live_experts.push((gate_up, down));
    }

    let mutable_residency = routed_experts.mutable_residency().cloned();
    if let Some(residency) = &mutable_residency {
        if routed_experts.immutable_identity().is_none()
            || down_awq_ptrs.is_some()
            || dtype_tags.is_some()
            || live_experts
                .iter()
                .any(|(gu, dn)| gu.dtype != DType::MQ4G256V2 || dn.dtype != DType::MQ4G128V2)
        {
            return Err(invalid(
                "mutable residency requires immutable canonical QT44/QT53 experts without AWQ/tags",
            ));
        }
        let spans = |gate_up: bool| {
            live_experts
                .iter()
                .map(|(gu, dn)| {
                    let tensor = if gate_up { &gu.buffer } else { &dn.buffer };
                    ResidencySpan {
                        address: tensor.ptr,
                        bytes: tensor.byte_capacity,
                    }
                })
                .collect::<Vec<_>>()
        };
        residency
            .validate_binding(
                residency.owner_generation(),
                &spans(true),
                &spans(false),
                ResidencySpan {
                    address: gate_up_identity.ptr,
                    bytes: gate_up_identity.byte_capacity,
                },
                ResidencySpan {
                    address: down_identity.ptr,
                    bytes: down_identity.byte_capacity,
                },
            )
            .map_err(invalid)?;
    }
    let mut canonical = format!("single-live/v1|n|{n_experts}|experts|");
    for (index, (gate_up, down)) in live_experts.iter().enumerate() {
        canonical.push_str(&format!(
            "{index}:{:x}:{}:{:x}:{};",
            gate_up.buffer.ptr,
            gate_up.buffer.byte_capacity,
            down.buffer.ptr,
            down.buffer.byte_capacity
        ));
    }
    canonical.push_str(&format!(
        "|tables|{:x}:{}:{:x}:{}|awq|",
        gate_up_identity.ptr,
        gate_up_identity.byte_capacity,
        down_identity.ptr,
        down_identity.byte_capacity
    ));
    match &down_awq_identity {
        Some(identity) => {
            canonical.push_str(&format!("{:x}:{};", identity.ptr, identity.byte_capacity))
        }
        None => canonical.push_str("none;"),
    }
    canonical.push_str("|tags|");
    match &dtype_tag_identity {
        Some(identity) => {
            canonical.push_str(&format!("{:x}:{};", identity.ptr, identity.byte_capacity))
        }
        None => canonical.push_str("none;"),
    }
    if let Some(tier) = &tier {
        canonical.push_str(&tier_identity_suffix(tier));
    }

    if let Some(residency) = &mutable_residency {
        canonical.push('|');
        canonical.push_str(residency.stable_fingerprint());
    }
    let (gate_up_entries, down_entries) = live_entry_ptrs(table, &live_experts);
    if let Some(tier) = &tier {
        for index in 0..n_experts {
            if tier.gate_up_entries()[index] != gate_up_entries[index]
                || tier.down_entries()[index] != down_entries[index]
            {
                return Err(invalid(format!(
                    "expert {index} tier pointer entries ({:x}, {:x}) do not name its live tensors ({:x}, {:x})",
                    tier.gate_up_entries()[index],
                    tier.down_entries()[index],
                    gate_up_entries[index],
                    down_entries[index]
                )));
            }
        }
    }
    Ok(LiveMoeBinding {
        table_identity: table.identity,
        table_ptr: table.experts.as_ptr() as usize,
        table_len: table.experts.len(),
        experts: live_experts.into_boxed_slice(),
        gate_up_ptrs: gate_up_identity,
        down_ptrs: down_identity,
        down_awq_ptrs: down_awq_identity,
        dtype_tags: dtype_tag_identity,
        mapping_fingerprint: fingerprint_hex(&canonical),
        source_identity: routed_experts.immutable_identity(),
        mutable_residency,
        gate_up_entries,
        down_entries,
        tier,
    })
}

/// Build the compact live binding proven by
/// [`ExpertBindingCache::bind_live_compact`]. `local_slot_order` holds this
/// rank's owned global ids in local-slot order; `local_experts[i]` is the
/// live tensor pair for the global id at slot `i`. Host pointer entries are
/// the exact values uploaded to the global `[n_experts]` tables. Every
/// non-owned entry must name an owned zero dummy whose matching half is
/// layout-compatible with that expert; AWQ host entries and tag tables are
/// presence/capacity checked like the Single path (scale storage itself is
/// not mapped here).
#[allow(clippy::too_many_arguments)]
fn build_compact_live_binding(
    table: &ExpertTable,
    local_rank: usize,
    local_slot_order: &[usize],
    local_experts: &[CompactLiveWeight<'_>],
    gate_up_ptr_entries: &[usize],
    down_ptr_entries: &[usize],
    down_awq_ptr_entries: Option<&[usize]>,
    gate_up_ptrs: &GpuTensor,
    down_ptrs: &GpuTensor,
    down_awq_ptrs: Option<&GpuTensor>,
    dtype_tags: Option<&GpuTensor>,
    zero_dummies: &[CompactLiveWeight<'_>],
) -> Result<LiveMoeBinding, DispatchError> {
    let n_experts = table.n_experts();
    if gate_up_ptr_entries.len() != n_experts {
        return Err(invalid(format!(
            "compact gate/up host entries cover {} experts, expected {n_experts}",
            gate_up_ptr_entries.len()
        )));
    }
    if down_ptr_entries.len() != n_experts {
        return Err(invalid(format!(
            "compact down host entries cover {} experts, expected {n_experts}",
            down_ptr_entries.len()
        )));
    }
    if local_experts.len() != local_slot_order.len() {
        return Err(invalid(format!(
            "compact local experts cover {} slots, rank {local_rank} owns {}",
            local_experts.len(),
            local_slot_order.len()
        )));
    }
    match (down_awq_ptr_entries, down_awq_ptrs) {
        (Some(entries), Some(_)) => {
            if entries.len() != n_experts {
                return Err(invalid(format!(
                    "compact down AWQ host entries cover {} experts, expected {n_experts}",
                    entries.len()
                )));
            }
        }
        (None, None) => {}
        (Some(_), None) => {
            return Err(invalid(
                "compact down AWQ host entries supplied without a down AWQ pointer table",
            ));
        }
        (None, Some(_)) => {
            return Err(invalid(
                "compact down AWQ pointer table supplied without down AWQ host entries",
            ));
        }
    }
    validate_pointer_table(gate_up_ptrs, n_experts, "compact gate/up")?;
    validate_pointer_table(down_ptrs, n_experts, "compact down")?;
    if let Some(tensor) = down_awq_ptrs {
        validate_pointer_table(tensor, n_experts, "compact down AWQ")?;
    }
    validate_dtype_tag_table(dtype_tags, n_experts, table_has_mixed_dtypes(table)?)?;

    let gate_up_identity = LiveTensorIdentity::capture(gate_up_ptrs, "compact gate/up")?;
    let down_identity = LiveTensorIdentity::capture(down_ptrs, "compact down")?;
    let down_awq_identity = down_awq_ptrs
        .map(|tensor| LiveTensorIdentity::capture(tensor, "compact down AWQ"))
        .transpose()?;
    let dtype_tag_identity = dtype_tags
        .map(|tensor| LiveTensorIdentity::capture(tensor, "compact dtype tags"))
        .transpose()?;

    // Owned globals must point at their plan-mapped local tensor: slot `i`
    // of `local_experts` backs the owned global id at slot `i`.
    let mut live_experts: Vec<Option<(LiveWeightIdentity, LiveWeightIdentity)>> =
        (0..n_experts).map(|_| None).collect();
    for (slot, &global_id) in local_slot_order.iter().enumerate() {
        let metadata = table.experts().get(global_id).ok_or_else(|| {
            invalid(format!(
                "compact local slot {slot} names missing expert {global_id}"
            ))
        })?;
        if metadata.owner_rank() != local_rank || metadata.local_slot() != slot {
            return Err(invalid(format!(
                "compact local slot {slot} names expert {global_id} owned by rank {} at slot {}",
                metadata.owner_rank(),
                metadata.local_slot()
            )));
        }
        let local = local_experts
            .get(slot)
            .ok_or_else(|| invalid(format!("compact local experts are missing slot {slot}")))?;
        let gate_ptr = weight_buf_ptr(&local.gate_up);
        let down_ptr = weight_buf_ptr(&local.down);
        if gate_up_ptr_entries[global_id] != gate_ptr {
            return Err(invalid(format!(
                "compact owned expert {global_id} gate/up entry {:x} does not point at its local tensor {:x}",
                gate_up_ptr_entries[global_id], gate_ptr
            )));
        }
        if down_ptr_entries[global_id] != down_ptr {
            return Err(invalid(format!(
                "compact owned expert {global_id} down entry {:x} does not point at its local tensor {:x}",
                down_ptr_entries[global_id], down_ptr
            )));
        }
        let gate_up = bind_live_weight(metadata, &local.gate_up, true, global_id, "gate/up")?;
        let down = bind_live_weight(metadata, &local.down, false, global_id, "down")?;
        live_experts[global_id] = Some((gate_up, down));
    }
    // Non-owned globals must point at an owned zero dummy whose matching
    // half satisfies the expert's sealed geometry. Each table is matched
    // independently: one dummy pair may back the whole table, or several
    // dummies may cover mixed layouts.
    for (global_id, metadata) in table.experts().iter().enumerate() {
        if metadata.owner_rank() == local_rank {
            continue;
        }
        let dummy_gate = zero_dummies.iter().find(|dummy| {
            weight_buf_ptr(&dummy.gate_up) == gate_up_ptr_entries[global_id]
                && live_weight_matches_metadata(
                    metadata,
                    &dummy.gate_up,
                    true,
                    global_id,
                    "gate/up",
                )
        });
        let Some(dummy_gate) = dummy_gate else {
            return Err(invalid(format!(
                "compact non-owned expert {global_id} gate/up entry {:x} names no layout-compatible zero dummy",
                gate_up_ptr_entries[global_id]
            )));
        };
        let dummy_down = zero_dummies.iter().find(|dummy| {
            weight_buf_ptr(&dummy.down) == down_ptr_entries[global_id]
                && live_weight_matches_metadata(metadata, &dummy.down, false, global_id, "down")
        });
        let Some(dummy_down) = dummy_down else {
            return Err(invalid(format!(
                "compact non-owned expert {global_id} down entry {:x} names no layout-compatible zero dummy",
                down_ptr_entries[global_id]
            )));
        };
        let gate_up = bind_live_weight(metadata, &dummy_gate.gate_up, true, global_id, "gate/up")?;
        let down = bind_live_weight(metadata, &dummy_down.down, false, global_id, "down")?;
        live_experts[global_id] = Some((gate_up, down));
    }
    let live_experts: Vec<(LiveWeightIdentity, LiveWeightIdentity)> = live_experts
        .into_iter()
        .enumerate()
        .map(|(global_id, entry)| {
            entry.ok_or_else(|| {
                invalid(format!(
                    "compact bind left expert {global_id} without a live identity"
                ))
            })
        })
        .collect::<Result<_, _>>()?;

    let contract_part = match table.execution_contract() {
        Some(contract) => contract.fingerprint(),
        None => format!("nocontract|n|{n_experts}"),
    };
    let mut canonical =
        format!("compact-live/v1|rank|{local_rank}|contract|{contract_part}|entries|");
    for global_id in 0..n_experts {
        let metadata = &table.experts()[global_id];
        canonical.push_str(&format!(
            "{global_id}:{}:{}:{:x}:{:x};",
            metadata.owner_rank(),
            metadata.local_slot(),
            gate_up_ptr_entries[global_id],
            down_ptr_entries[global_id]
        ));
    }
    canonical.push_str("|dummies|");
    for dummy in zero_dummies {
        canonical.push_str(&format!(
            "{:x}:{:x};",
            weight_buf_ptr(&dummy.gate_up),
            weight_buf_ptr(&dummy.down)
        ));
    }
    canonical.push_str(&format!(
        "|tables|{:x}:{}:{:x}:{}|awq|",
        gate_up_identity.ptr,
        gate_up_identity.byte_capacity,
        down_identity.ptr,
        down_identity.byte_capacity
    ));
    match (&down_awq_identity, down_awq_ptr_entries) {
        (Some(identity), Some(entries)) => canonical.push_str(&format!(
            "{:x}:{}:{};",
            identity.ptr,
            identity.byte_capacity,
            fingerprint_hex(&format!("{entries:x?}"))
        )),
        (None, None) => canonical.push_str("none;"),
        _ => {
            return Err(invalid(
                "compact down AWQ host entries and pointer table disagree",
            ));
        }
    }
    canonical.push_str("|tags|");
    match &dtype_tag_identity {
        Some(identity) => {
            canonical.push_str(&format!("{:x}:{};", identity.ptr, identity.byte_capacity))
        }
        None => canonical.push_str("none;"),
    }

    let (gate_up_entries, down_entries) = live_entry_ptrs(table, &live_experts);
    Ok(LiveMoeBinding {
        table_identity: table.identity,
        table_ptr: table.experts.as_ptr() as usize,
        table_len: table.experts.len(),
        experts: live_experts.into_boxed_slice(),
        gate_up_ptrs: gate_up_identity,
        down_ptrs: down_identity,
        down_awq_ptrs: down_awq_identity,
        dtype_tags: dtype_tag_identity,
        mapping_fingerprint: fingerprint_hex(&canonical),
        source_identity: None,
        mutable_residency: None,
        gate_up_entries,
        down_entries,
        tier: None,
    })
}

fn expected_live_weight_geometry(
    metadata: &ExpertMetadata,
    gate_up: bool,
    index: usize,
    role: &str,
) -> Result<(usize, usize, DType, usize), DispatchError> {
    let resources = metadata.resources();
    if gate_up {
        if let Some(resource) = resources.gate_up() {
            let (rows, cols) = resource_dims(resource, index, role)?;
            Ok((
                rows,
                cols,
                resource.dtype().shipped_layout(),
                resource.encoded_bytes(),
            ))
        } else {
            let gate = resources.gate().ok_or_else(|| {
                invalid(format!("expert {index} separate resources have no gate"))
            })?;
            let up = resources
                .up()
                .ok_or_else(|| invalid(format!("expert {index} separate resources have no up")))?;
            let (gate_rows, gate_cols) = resource_dims(gate, index, "gate")?;
            let (up_rows, up_cols) = resource_dims(up, index, "up")?;
            if gate.dtype() != up.dtype() || gate_cols != up_cols {
                return Err(invalid(format!(
                    "expert {index} separate gate/up dtype or shape mismatch"
                )));
            }
            let rows = gate_rows
                .checked_add(up_rows)
                .ok_or_else(|| invalid(format!("expert {index} fused gate/up rows overflow")))?;
            let bytes = gate
                .encoded_bytes()
                .checked_add(up.encoded_bytes())
                .ok_or_else(|| {
                    invalid(format!("expert {index} separate gate/up bytes overflow"))
                })?;
            Ok((rows, gate_cols, gate.dtype().shipped_layout(), bytes))
        }
    } else {
        let resource = resources.down();
        let (rows, cols) = resource_dims(resource, index, role)?;
        Ok((
            rows,
            cols,
            resource.dtype().shipped_layout(),
            resource.encoded_bytes(),
        ))
    }
}

fn bind_live_weight(
    metadata: &ExpertMetadata,
    weight: &crate::families::gemv::WeightRef<'_>,
    gate_up: bool,
    index: usize,
    role: &str,
) -> Result<LiveWeightIdentity, DispatchError> {
    if metadata.is_absent() {
        if !weight.buf.buf.as_ptr().is_null()
            || weight.buf.buf.size() != 0
            || weight.buf.shape.as_slice() != [0]
        {
            return Err(invalid(format!(
                "absent expert {index} {role} must have a null zero-byte view"
            )));
        }
        return Ok(LiveWeightIdentity {
            buffer: LiveTensorIdentity {
                ptr: 0,
                byte_capacity: 0,
                tail: 0,
                shape: vec![0].into_boxed_slice(),
                dtype: weight.buf.dtype,
            },
            dtype: weight.dtype,
            m: weight.m,
            k: weight.k,
            row_stride: weight.row_stride,
        });
    }
    let (rows, cols, dtype, bytes) = expected_live_weight_geometry(metadata, gate_up, index, role)?;

    if weight.dtype != dtype {
        return Err(invalid(format!(
            "expert {index} live {role} dtype {:?} differs from {:?}",
            weight.dtype, dtype
        )));
    }
    if weight.m != rows || weight.k != cols {
        return Err(invalid(format!(
            "expert {index} live {role} shape [{}, {}] does not match [{rows}, {cols}]",
            weight.m, weight.k
        )));
    }
    let capacity = weight.buf.buf.size();
    if capacity != bytes {
        return Err(invalid(format!(
            "expert {index} live {role} byte capacity {capacity} does not equal {bytes}"
        )));
    }
    LiveWeightIdentity::capture(weight, &format!("expert {index} live {role}"))
}

/// Whether one live weight satisfies expert `index`'s sealed geometry for
/// `role` — same acceptance as [`bind_live_weight`] without capturing an
/// identity or formatting success labels.
fn live_weight_matches_metadata(
    metadata: &ExpertMetadata,
    weight: &crate::families::gemv::WeightRef<'_>,
    gate_up: bool,
    index: usize,
    role: &str,
) -> bool {
    if metadata.is_absent() {
        return weight.buf.buf.as_ptr().is_null() && weight.buf.buf.size() == 0;
    }
    let Ok((rows, cols, dtype, bytes)) =
        expected_live_weight_geometry(metadata, gate_up, index, role)
    else {
        return false;
    };
    if weight.dtype != dtype || weight.m != rows || weight.k != cols {
        return false;
    }
    let capacity = weight.buf.buf.size();
    if capacity != bytes {
        return false;
    }
    match tensor_capacity_bytes(weight.buf) {
        Ok(tensor_bytes) => tensor_bytes == capacity,
        Err(_) => false,
    }
}

/// Whether a `(gate_up, down)` weight pair satisfies expert `index`'s sealed
/// geometry — the same predicate [`bind_live_weight`] enforces when a live
/// binding is built, without capturing an identity. Exposed so a plan-bound
/// EP model can resolve the exact resident view for any global expert (its
/// owned local tensor, or the layout-compatible zero dummy chosen by the
/// same first-match rule the compact bind used) instead of duplicating the
/// geometry rule. A `false` here is never a fallback: callers fail the seal.
pub fn expert_weights_match_metadata(
    metadata: &ExpertMetadata,
    gate_up: &crate::families::gemv::WeightRef<'_>,
    down: &crate::families::gemv::WeightRef<'_>,
    index: usize,
) -> bool {
    live_weight_matches_metadata(metadata, gate_up, true, index, "gate/up")
        && live_weight_matches_metadata(metadata, down, false, index, "down")
}

fn resource_dims(
    resource: &ExpertResource,
    index: usize,
    role: &str,
) -> Result<(usize, usize), DispatchError> {
    if resource.shape().len() != 2 {
        return Err(invalid(format!(
            "expert {index} {role} logical shape {:?} is not two-dimensional",
            resource.shape()
        )));
    }
    Ok((resource.shape()[0], resource.shape()[1]))
}

/// Extra allocation bytes behind the logical u8 tag table of a mixed layer
/// that carries a slab codec: the i32 owner table of the codec-masked tile
/// ids (`slab_route::codec_i32`) rides after the one-byte-per-expert table in
/// the same allocation. Every other tag table has no tail.
fn dtype_tag_tail_bytes(table: &ExpertTable) -> Result<usize, DispatchError> {
    if !table_has_mixed_dtypes(table)? {
        return Ok(0);
    }
    let slab = table.experts().iter().any(|metadata| {
        let resources = metadata.resources();
        resources
            .gate_up()
            .or_else(|| resources.gate())
            .is_some_and(|resource| {
                matches!(
                    resource.dtype(),
                    DType::MQ3I4G128R256 | DType::E8PI4G128R256
                )
            })
    });
    Ok(if slab { 4 * table.n_experts() } else { 0 })
}

fn table_has_mixed_dtypes(table: &ExpertTable) -> Result<bool, DispatchError> {
    let mut representative = None;
    let mut mixed = false;
    for (index, metadata) in table.experts().iter().enumerate() {
        let resources = metadata.resources();
        let gate_up = resources
            .gate_up()
            .or_else(|| resources.gate())
            .ok_or_else(|| invalid(format!("expert {index} has no gate/up resource")))?;
        let down = resources.down();
        if let Some(up) = resources.up() {
            if up.dtype() != gate_up.dtype() {
                return Err(invalid(format!(
                    "expert {index} separate gate/up dtype mismatch"
                )));
            }
        }
        let pair = (gate_up.dtype(), down.dtype());
        if representative.is_some_and(|expected| expected != pair) {
            mixed = true;
        } else {
            representative = Some(pair);
        }
    }
    Ok(mixed)
}

/// Revalidate the complete live expert binding before a retained HIP/PM4/AQL
/// replay, which bypasses the ordinary per-layer decode sealer. This checks
/// immutable canonical/tier/table ownership as well as the sanctioned current
/// mapping. A mutable binding requires its active token guard and exact host
/// mirrors; obtaining retained identity strings alone is not launch authority.
///
/// The caller must also validate the retained route identities and executing
/// device, and retain the token guard through proven GPU retirement.
///
/// Per-binding content validation only. The submission authority itself (live
/// generation lease at the current image epoch) is also verified by
/// `ReplayController::authorize_retained_launch` inside every retained replay
/// entry (AQL, PM4, PM4 profile, recorded-HIP, railgun twin), for every arch,
/// from the authority the recording sealed call registered; an arch does not
/// need to call this function for that guarantee.
pub fn validate_retained_moe_binding(
    experts: &BoundMoeExperts<'_>,
    routed_experts: &dyn RoutedExpertWeights,
    gate_up_ptrs: &GpuTensor,
    down_ptrs: &GpuTensor,
    down_awq_ptrs: Option<&GpuTensor>,
    dtype_tags: Option<&GpuTensor>,
    host_entries: Option<MoePointerEntries<'_>>,
) -> Result<(), DispatchError> {
    validate_live_binding(
        experts,
        Some(routed_experts),
        gate_up_ptrs,
        down_ptrs,
        down_awq_ptrs,
        dtype_tags,
        host_entries,
    )
}

/// Validate the full frozen pointer-table mirrors for a retained verify body.
/// Mutable Prefill remains eager-only and cannot use this proof.
/// Both complete host mirrors are required: retained bodies bypass the sealer,
/// so every live entry must still match the mapping bound before capture.
pub fn validate_retained_frozen_moe_binding(
    experts: &BoundMoeExperts<'_>,
    routed_experts: &dyn RoutedExpertWeights,
    gate_up_ptrs: &GpuTensor,
    down_ptrs: &GpuTensor,
    down_awq_ptrs: Option<&GpuTensor>,
    dtype_tags: Option<&GpuTensor>,
    host_entries: MoePointerEntries<'_>,
) -> Result<(), DispatchError> {
    if routed_experts.mutable_residency().is_some() {
        return Err(invalid(
            "mutable residency cannot use the frozen retained MoE binding proof",
        ));
    }
    validate_retained_moe_binding(
        experts,
        routed_experts,
        gate_up_ptrs,
        down_ptrs,
        down_awq_ptrs,
        dtype_tags,
        Some(host_entries),
    )
}

fn validate_live_binding(
    experts: &BoundMoeExperts<'_>,
    routed_experts: Option<&dyn RoutedExpertWeights>,
    gate_up_ptrs: &GpuTensor,
    down_ptrs: &GpuTensor,
    down_awq_ptrs: Option<&GpuTensor>,
    dtype_tags: Option<&GpuTensor>,
    host_entries: Option<MoePointerEntries<'_>>,
) -> Result<(), DispatchError> {
    let Some(live) = experts.cache.live.as_ref() else {
        return Err(invalid("expert binding cache has no live resource binding"));
    };
    if live.table_identity != experts.table.identity
        || live.table_ptr != experts.table.experts.as_ptr() as usize
        || live.table_len != experts.table.experts.len()
    {
        return Err(invalid(
            "expert live resource binding belongs to a different expert table",
        ));
    }
    let Some(routed_experts) = routed_experts else {
        return Err(invalid(
            "sealed MoE call has no live routed expert resources",
        ));
    };
    if routed_experts.len() != live.experts.len() {
        return Err(invalid(format!(
            "live routed expert table has {} records, expected {}",
            routed_experts.len(),
            live.experts.len()
        )));
    }
    match (&live.tier, routed_experts.tier_identity()) {
        (None, None) => {}
        (Some(expected), Some(actual)) => check_tier_identity(expected, actual)?,
        (Some(_), None) => {
            return Err(invalid(
                "live routed experts carry no tier identity but the binding was made with one",
            ));
        }
        (None, Some(_)) => {
            return Err(invalid(
                "live routed experts carry a tier identity the binding was not made with",
            ));
        }
    }
    match (&live.mutable_residency, routed_experts.mutable_residency()) {
        (None, None) => {}
        (Some(expected), Some(actual)) if expected == actual => {}
        _ => {
            return Err(invalid(
                "mutable residency capability/owner generation changed",
            ))
        }
    }
    // The set this binding was captured from promised immutability: its id
    // stands for every expert identity checked at bind time.
    let bound_source = live.source_identity.is_some()
        && routed_experts.immutable_identity() == live.source_identity;
    if live.mutable_residency.is_some() && !bound_source {
        return Err(invalid(
            "mutable residency canonical source identity changed",
        ));
    }
    if !bound_source {
        for (index, (expected_gate_up, expected_down)) in live.experts.iter().enumerate() {
            let (gate_up, down) = routed_experts.get(index).ok_or_else(|| {
                invalid(format!(
                    "live routed expert table is missing expert {index}"
                ))
            })?;
            expected_gate_up.matches(&gate_up, "live gate/up")?;
            expected_down.matches(&down, "live down")?;
        }
    }
    live.gate_up_ptrs
        .matches(gate_up_ptrs, "gate/up pointer table")?;
    live.down_ptrs.matches(down_ptrs, "down pointer table")?;
    // Table *contents*, not just the table tensor: a replay dereferences these
    // entries without re-uploading them, so each entry must point at the live
    // expert tensor it claims to name. Mirrors the compact path's check.
    if let Some(residency) = &live.mutable_residency {
        // Submission authority, not identity: the live generation lease at the
        // current image epoch (the same check every retained replay entry runs).
        residency
            .authorize_launch(residency.owner_generation())
            .map_err(invalid)?;
        let entries = host_entries.ok_or_else(|| {
            invalid("mutable residency requires the published host pointer entries")
        })?;
        residency
            .validate_current_entries(entries.gate_up, entries.down)
            .map_err(invalid)?;
    } else if let Some(entries) = host_entries {
        if entries.gate_up.len() != live.experts.len() || entries.down.len() != live.experts.len() {
            return Err(invalid(format!(
                "expert pointer entries cover {} gate/up and {} down, expected {}",
                entries.gate_up.len(),
                entries.down.len(),
                live.experts.len()
            )));
        }
        // Contiguous per-binding copies of the live pointers: one slice
        // compare instead of a walk over every expert identity. The walk only
        // runs to name the first mismatch.
        if entries.gate_up != &live.gate_up_entries[..] || entries.down != &live.down_entries[..] {
            for index in 0..live.experts.len() {
                if entries.gate_up[index] != live.gate_up_entries[index] {
                    return Err(invalid(format!(
                        "expert {index} gate/up table entry {:x} does not point at its live tensor {:x}",
                        entries.gate_up[index], live.gate_up_entries[index]
                    )));
                }
                if entries.down[index] != live.down_entries[index] {
                    return Err(invalid(format!(
                        "expert {index} down table entry {:x} does not point at its live tensor {:x}",
                        entries.down[index], live.down_entries[index]
                    )));
                }
            }
        }
    }
    match (&live.down_awq_ptrs, down_awq_ptrs) {
        (Some(expected), Some(actual)) => expected.matches(actual, "down AWQ pointer table")?,
        (None, None) => {}
        (Some(_), None) => {
            return Err(invalid("down AWQ pointer table is missing from the call"));
        }
        (None, Some(_)) => {
            return Err(invalid("unexpected down AWQ pointer table in the call"));
        }
    }
    match (&live.dtype_tags, dtype_tags) {
        (Some(expected), Some(actual)) => expected.matches(actual, "dtype tag table")?,
        (None, None) => {}
        (Some(_), None) => return Err(invalid("dtype tag table is missing from the call")),
        (None, Some(_)) => return Err(invalid("unexpected dtype tag table in the call")),
    }
    Ok(())
}

fn validate_logical_shape(
    shape: &[usize],
    rows: usize,
    cols: usize,
    role: &str,
    expert: usize,
) -> Result<(), DispatchError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid(format!("expert {expert} {role} shape overflows")))?;
    // Exact positive 2D match: skip product walk (common expert weight path).
    if expected != 0 && shape == [rows, cols] {
        return Ok(());
    }
    let actual = checked_product(shape, format_args!("expert {expert} {role} shape"))?;
    if actual != expected || (shape.len() == 2 && shape != [rows, cols]) {
        return Err(invalid(format!(
            "expert {expert} {role} logical shape {:?} does not match [{rows}, {cols}]",
            shape
        )));
    }
    Ok(())
}

fn expected_basis(
    experts: &BoundMoeExperts<'_>,
    representative: DType,
) -> Result<RotationPlan, DispatchError> {
    let basis = dtype_rotation_plan(representative);
    for (index, expert) in experts.layout_reps() {
        let resource = expert
            .resources()
            .gate_up()
            .or_else(|| expert.resources().gate())
            .ok_or_else(|| invalid(format!("expert {index} has no gate/up resource")))?;
        if resource.basis() != basis {
            return Err(invalid(format!(
                "expert {index} activation basis {:?} differs from {:?}",
                resource.basis(),
                basis
            )));
        }
    }
    Ok(basis)
}

fn validate_expert_records(records: &[ExpertMetadata]) -> Result<(), DispatchError> {
    if records.is_empty() {
        return Err(invalid("expert table is empty"));
    }
    let mut sources = HashMap::new();
    let mut source_bytes = HashMap::new();
    let mut aliases = Vec::new();
    let mut owner_slots = HashSet::new();
    let mut fingerprint: Option<&str> = None;
    for (expected_id, record) in records.iter().enumerate() {
        if record.global_id() != expected_id {
            return Err(invalid(format!(
                "expert records must be ordered by global id: expected {expected_id}, got {}",
                record.global_id()
            )));
        }
        if !owner_slots.insert((record.owner_rank(), record.local_slot())) {
            return Err(invalid(format!(
                "duplicate local expert slot ({}, {})",
                record.owner_rank(),
                record.local_slot()
            )));
        }
        for resource in record.resources().iter() {
            match fingerprint {
                None => fingerprint = Some(resource.source_fingerprint()),
                Some(expected) if expected != resource.source_fingerprint() => {
                    return Err(invalid(format!(
                        "expert source '{}' has inconsistent fingerprint",
                        resource.source_name()
                    )));
                }
                Some(_) => {}
            }
            if let Some(previous) = sources.get(resource.source_name()) {
                if resource.alias().is_some() || *previous != resource {
                    return Err(invalid(format!(
                        "expert source '{}' is repeated with different metadata or alias identity",
                        resource.source_name()
                    )));
                }
            } else {
                sources.insert(resource.source_name().to_owned(), resource);
                source_bytes.insert(resource.source_name().to_owned(), resource.encoded_bytes());
            }
            if let Some(alias) = resource.alias() {
                aliases.push((resource, alias));
            }
            validate_sidecars(resource.sidecars())?;
        }
    }
    for &(resource, alias) in &aliases {
        let owner_bytes = source_bytes.get(alias.owner()).ok_or_else(|| {
            invalid(format!(
                "alias '{}' refers to missing owner '{}'",
                resource.source_name(),
                alias.owner()
            ))
        })?;
        let end = alias
            .byte_offset()
            .checked_add(alias.byte_len())
            .ok_or_else(|| invalid("alias byte range overflows"))?;
        if end > *owner_bytes {
            return Err(invalid(format!(
                "alias '{}' range [{}, {}) exceeds owner '{}' bytes {}",
                resource.source_name(),
                alias.byte_offset(),
                end,
                alias.owner(),
                owner_bytes
            )));
        }
        if alias.owner() == resource.source_name() {
            return Err(invalid(format!(
                "alias '{}' refers to itself",
                resource.source_name()
            )));
        }
        if aliases
            .iter()
            .any(|(other, _)| other.source_name() == alias.owner())
        {
            return Err(invalid(format!(
                "alias '{}' refers to another alias; cyclic/indirect aliases are unsupported",
                resource.source_name()
            )));
        }
    }
    Ok(())
}

fn expected_quant_row_stride(dtype: DType, columns: usize) -> Option<usize> {
    let (group_bytes, group_width) = match dtype {
        DType::MQ4G256V2 => (136usize, 256usize),
        DType::MQ4G128V2 => (68usize, 128usize),
        _ => return None,
    };
    columns
        .checked_add(group_width - 1)
        .and_then(|rounded| rounded.checked_div(group_width))
        .and_then(|groups| groups.checked_mul(group_bytes))
}

fn validate_resource_header(
    source_name: &str,
    source_fingerprint: &str,
    shape: &[usize],
    dtype: DType,
    encoded_bytes: usize,
    row_stride: usize,
    alignment: usize,
    basis: RotationPlan,
) -> Result<(), DispatchError> {
    if source_name.is_empty() {
        return Err(invalid("expert source name is empty"));
    }
    if source_fingerprint.is_empty() {
        return Err(invalid(format!(
            "expert source '{source_name}' fingerprint is empty"
        )));
    }
    if shape.is_empty() || shape.iter().any(|dimension| *dimension == 0) {
        return Err(invalid(format!(
            "expert source '{source_name}' has an empty logical shape"
        )));
    }
    if encoded_bytes == 0 || row_stride == 0 {
        return Err(invalid(format!(
            "expert source '{source_name}' has zero encoded bytes or row stride"
        )));
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(invalid(format!(
            "expert source '{source_name}' alignment {alignment} is not a power of two"
        )));
    }
    if dtype_rotation_plan(dtype) != basis {
        return Err(invalid(format!(
            "expert source '{source_name}' basis {:?} does not match dtype {:?} ({:?})",
            basis,
            dtype,
            dtype_rotation_plan(dtype)
        )));
    }
    if let Some(expected) = expected_quant_row_stride(dtype, shape.last().copied().unwrap_or(0)) {
        if row_stride != expected {
            return Err(invalid(format!(
                "expert source '{source_name}' row_stride {row_stride} does not match {:?} geometry {expected}",
                dtype
            )));
        }
    }
    let rows = checked_product(&shape[..shape.len() - 1], "expert source row count")?;
    let min_row_stride = if dtype.is_nl234() {
        (shape.last().copied().unwrap_or(0) / 128) * 38
    } else {
        row_stride
    };
    let minimum = rows
        .checked_mul(min_row_stride)
        .ok_or_else(|| invalid(format!("expert source '{source_name}' row range overflows")))?;
    if encoded_bytes < minimum {
        return Err(invalid(format!(
            "expert source '{source_name}' encoded bytes {encoded_bytes} are below row-stride requirement {minimum}"
        )));
    }
    Ok(())
}

fn validate_sidecars(sidecars: &[String]) -> Result<(), DispatchError> {
    let mut seen = HashSet::new();
    for sidecar in sidecars {
        if sidecar.is_empty() || !seen.insert(sidecar) {
            return Err(invalid(
                "expert sidecar identities must be nonempty and unique",
            ));
        }
    }
    Ok(())
}

fn validate_dtype_tag_table(
    tags: Option<&GpuTensor>,
    n_experts: usize,
    mixed: bool,
) -> Result<(), DispatchError> {
    match (tags, mixed) {
        (Some(tags), true) => {
            if tags.dtype != DType::Raw && tags.dtype != DType::F32 {
                return Err(invalid("expert dtype tags must be byte/raw or f32 slots"));
            }
            let capacity = tensor_capacity_bytes(tags)?;
            if capacity != n_experts {
                return Err(invalid(format!(
                    "expert dtype tag capacity {capacity} does not equal n_experts {n_experts}"
                )));
            }
            Ok(())
        }
        (None, true) => Err(invalid("mixed experts require a dtype tag table")),
        (Some(_), false) => Err(invalid("dtype tag table supplied for uniform experts")),
        (None, false) => Ok(()),
    }
}

fn validate_pointer_table(
    table: &GpuTensor,
    n_experts: usize,
    name: &str,
) -> Result<(), DispatchError> {
    if table.dtype != DType::Raw && table.dtype != DType::F32 {
        return Err(invalid(format!("{name} pointer table must be Raw or F32")));
    }
    let expected = n_experts
        .checked_mul(DEVICE_POINTER_BYTES)
        .ok_or_else(|| invalid(format!("{name} pointer table byte length overflows")))?;
    let capacity = tensor_capacity_bytes(table)?;
    if capacity != expected {
        return Err(invalid(format!(
            "{name} pointer table capacity {capacity} does not equal required {expected}"
        )));
    }
    Ok(())
}

fn require_elements(tensor: &GpuTensor, required: usize, name: &str) -> Result<(), DispatchError> {
    let capacity = checked_product(&tensor.shape, format_args!("{name} shape"))?;
    if capacity < required {
        return Err(invalid(format!(
            "{name} capacity {capacity} is below required {required}"
        )));
    }
    Ok(())
}

fn require_bytes(tensor: &GpuTensor, required: usize, name: &str) -> Result<(), DispatchError> {
    let capacity = tensor_capacity_bytes(tensor)?;
    if capacity < required {
        return Err(invalid(format!(
            "{name} byte capacity {capacity} is below required {required}"
        )));
    }
    Ok(())
}

fn tensor_capacity_bytes(tensor: &GpuTensor) -> Result<usize, DispatchError> {
    let elements = checked_product(&tensor.shape, "tensor capacity")?;
    elements
        .checked_mul(tensor.dtype.size())
        .ok_or_else(|| invalid("tensor byte capacity overflows"))
}

fn checked_product(
    values: &[usize],
    label: impl std::fmt::Display,
) -> Result<usize, DispatchError> {
    let Some((&first, rest)) = values.split_first() else {
        return Err(invalid(format!("{label} is empty")));
    };
    if first == 0 {
        return Err(invalid(format!("{label} contains a zero dimension")));
    }
    // Start at first so positive 1D returns without a redundant 1*x mul.
    rest.iter().try_fold(first, |product, &value| {
        if value == 0 {
            return Err(invalid(format!("{label} contains a zero dimension")));
        }
        product
            .checked_mul(value)
            .ok_or_else(|| invalid(format!("{label} overflows")))
    })
}

fn invalid(message: impl Into<String>) -> DispatchError {
    DispatchError::Hip(format!("sealed_moe: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    struct FakeWeight {
        buf: GpuTensor,
        dtype: DType,
        m: usize,
        k: usize,
        row_stride: usize,
    }

    struct FakeExpert {
        gate_up: FakeWeight,
        down: FakeWeight,
    }

    struct FakeRouted {
        experts: Vec<FakeExpert>,
    }

    impl RoutedExpertWeights for FakeRouted {
        fn len(&self) -> usize {
            self.experts.len()
        }

        fn get(
            &self,
            expert_idx: usize,
        ) -> Option<(
            crate::families::gemv::WeightRef<'_>,
            crate::families::gemv::WeightRef<'_>,
        )> {
            self.experts.get(expert_idx).map(|expert| {
                (
                    crate::families::gemv::WeightRef {
                        buf: &expert.gate_up.buf,
                        dtype: expert.gate_up.dtype,
                        m: expert.gate_up.m,
                        k: expert.gate_up.k,
                        row_stride: expert.gate_up.row_stride,
                        awq_scale: None,
                        lloyd_lut_e4m3: None,
                        lloyd_lut_f16: None,
                        lloyd_lut_c16: None,
                    },
                    crate::families::gemv::WeightRef {
                        buf: &expert.down.buf,
                        dtype: expert.down.dtype,
                        m: expert.down.m,
                        k: expert.down.k,
                        row_stride: expert.down.row_stride,
                        awq_scale: None,
                        lloyd_lut_e4m3: None,
                        lloyd_lut_f16: None,
                        lloyd_lut_c16: None,
                    },
                )
            })
        }
    }

    struct LiveFixture {
        routed: FakeRouted,
        gate_up_ptrs: GpuTensor,
        down_ptrs: GpuTensor,
        down_awq_ptrs: Option<GpuTensor>,
        dtype_tags: Option<GpuTensor>,
    }

    fn live_tensor(ptr: usize, bytes: usize, shape: &[usize], dtype: DType) -> GpuTensor {
        GpuTensor {
            buf: unsafe { hip_bridge::DeviceBuffer::from_raw(ptr as *mut std::ffi::c_void, bytes) },
            shape: shape.to_vec(),
            dtype,
        }
    }

    fn live_fixture(table: &ExpertTable, base: usize) -> LiveFixture {
        let experts = table
            .experts()
            .iter()
            .enumerate()
            .map(|(index, metadata)| {
                let resources = metadata.resources();
                let (gate_rows, gate_cols, gate_dtype, gate_bytes) =
                    if let Some(gate_up) = resources.gate_up() {
                        (
                            gate_up.shape()[0],
                            gate_up.shape()[1],
                            gate_up.dtype(),
                            gate_up.encoded_bytes(),
                        )
                    } else {
                        let gate = resources.gate().unwrap();
                        let up = resources.up().unwrap();
                        (
                            gate.shape()[0] + up.shape()[0],
                            gate.shape()[1],
                            gate.dtype(),
                            gate.encoded_bytes() + up.encoded_bytes(),
                        )
                    };
                let down = resources.down();
                FakeExpert {
                    gate_up: FakeWeight {
                        buf: live_tensor(
                            base + index * 0x1000,
                            gate_bytes,
                            &[gate_bytes],
                            DType::Raw,
                        ),
                        dtype: gate_dtype,
                        m: gate_rows,
                        k: gate_cols,
                        row_stride: 0,
                    },
                    down: FakeWeight {
                        buf: live_tensor(
                            base + 0x800 + index * 0x1000,
                            down.encoded_bytes(),
                            &[down.encoded_bytes()],
                            DType::Raw,
                        ),
                        dtype: down.dtype(),
                        m: down.shape()[0],
                        k: down.shape()[1],
                        row_stride: 0,
                    },
                }
            })
            .collect();
        let n = table.n_experts();
        LiveFixture {
            routed: FakeRouted { experts },
            gate_up_ptrs: live_tensor(
                base + 0x100000,
                n * DEVICE_POINTER_BYTES,
                &[2 * n],
                DType::F32,
            ),
            down_ptrs: live_tensor(
                base + 0x101000,
                n * DEVICE_POINTER_BYTES,
                &[2 * n],
                DType::F32,
            ),
            down_awq_ptrs: None,
            dtype_tags: None,
        }
    }

    fn bind_fixture(table: &ExpertTable, cache: &mut ExpertBindingCache, fixture: &LiveFixture) {
        cache
            .bind_live(
                table,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                fixture.down_awq_ptrs.as_ref(),
                fixture.dtype_tags.as_ref(),
            )
            .unwrap();
    }

    fn resource(name: &str, dtype: DType, shape: &[usize]) -> ExpertResource {
        let rows = shape[..shape.len() - 1].iter().product::<usize>();
        let columns = shape[shape.len() - 1];
        let row_stride = expected_quant_row_stride(dtype, columns).unwrap_or(columns);
        let bytes = rows * row_stride;
        ExpertResource::new(
            name,
            "fixture-fingerprint",
            shape.to_vec(),
            dtype,
            bytes,
            row_stride,
            16,
            dtype_rotation_plan(dtype),
        )
        .unwrap()
    }

    struct MutableRouted<'a> {
        inner: &'a FakeRouted,
        residency: MutableExpertResidency,
        identity: u64,
    }
    impl RoutedExpertWeights for MutableRouted<'_> {
        fn len(&self) -> usize {
            self.inner.len()
        }
        fn get(&self, expert: usize) -> Option<(WeightRef<'_>, WeightRef<'_>)> {
            self.inner.get(expert)
        }
        fn immutable_identity(&self) -> Option<u64> {
            Some(self.identity)
        }
        fn mutable_residency(&self) -> Option<&MutableExpertResidency> {
            Some(&self.residency)
        }
    }

    fn mutable_table() -> ExpertTable {
        ExpertTable::new(
            (0..2)
                .map(|index| {
                    ExpertMetadata::new(
                        index,
                        0,
                        index,
                        ExpertResources::fused(
                            resource(&format!("mgu{index}"), DType::MQ4G256V2, &[8, 256]),
                            resource(&format!("mdn{index}"), DType::MQ4G128V2, &[4, 128]),
                        )
                        .unwrap(),
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap()
    }

    fn mutable_capability(fixture: &LiveFixture, generation: u64) -> MutableExpertResidency {
        use crate::families::moe::{MutableExpertResidencySpec, ResidencySlot};
        let span = |tensor: &GpuTensor| ResidencySpan {
            address: tensor.buf.as_ptr() as usize,
            bytes: tensor.buf.size(),
        };
        let gu: Vec<_> = fixture
            .routed
            .experts
            .iter()
            .map(|e| span(&e.gate_up.buf))
            .collect();
        let dn: Vec<_> = fixture
            .routed
            .experts
            .iter()
            .map(|e| span(&e.down.buf))
            .collect();
        // SAFETY: these CPU-only synthetic descriptors never launch or
        // dereference the addresses; no real allocation can be freed here.
        unsafe {
            MutableExpertResidency::new(MutableExpertResidencySpec {
                owner_generation: generation,
                slots: vec![ResidencySlot {
                    gate_up: ResidencySpan {
                        address: 0x9000_0000,
                        bytes: gu[0].bytes,
                    },
                    down: ResidencySpan {
                        address: 0x9001_0000,
                        bytes: dn[0].bytes,
                    },
                }],
                canonical_gate_up: gu,
                canonical_down: dn,
                gate_up_table: span(&fixture.gate_up_ptrs),
                down_table: span(&fixture.down_ptrs),
                keepalive: std::sync::Arc::new(()),
            })
            .unwrap()
        }
    }

    #[test]
    fn mutable_live_mapping_is_guarded_and_retained_identity_excludes_epoch() {
        use crate::families::moe::{ResidencyLocation, ResidencyPublication, ResidencySlotTicket};
        let table = mutable_table();
        let fixture = live_fixture(&table, 0x5000_0000);
        let residency = mutable_capability(&fixture, 7);
        let routed = MutableRouted {
            inner: &fixture.routed,
            residency: residency.clone(),
            identity: 77,
        };
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        cache
            .bind_live(
                &table,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap();
        let identities = cache.retained_route_identities(&table, 3).unwrap();
        let initial = residency.snapshot().unwrap();
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        assert!(
            validate_retained_moe_binding(
                &bound,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                Some(MoePointerEntries {
                    gate_up: &initial.gate_up,
                    down: &initial.down,
                }),
            )
            .is_err(),
            "unacquired tables cannot launch"
        );
        let ticket = ResidencySlotTicket {
            slot: 0,
            expert: 0,
            generation: 1,
        };
        // SAFETY: metadata-only transaction, no GPU reads or uploads exist.
        let snapshot = unsafe {
            residency.publish_after_gpu_wait(
                ResidencyPublication {
                    expected_epoch: 0,
                    mapping: vec![
                        ResidencyLocation::Slot(ticket),
                        ResidencyLocation::Canonical,
                    ],
                    completed_slots: vec![ticket],
                },
                |_| Ok(()),
            )
        }
        .unwrap();
        assert_eq!(
            cache.retained_route_identities(&table, 3).unwrap(),
            identities
        );
        let guard = residency.begin_token(snapshot.epoch).unwrap();
        let entries = || MoePointerEntries {
            gate_up: &snapshot.gate_up,
            down: &snapshot.down,
        };
        validate_retained_moe_binding(
            &bound,
            &routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(entries()),
        )
        .unwrap();
        assert!(
            validate_retained_moe_binding(
                &bound,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                Some(MoePointerEntries {
                    gate_up: &[0xdead, snapshot.gate_up[1]],
                    down: &snapshot.down,
                }),
            )
            .is_err(),
            "unapproved host pointer must be rejected"
        );
        let swapped = live_tensor(0x9002_0000, 16, &[4], DType::F32);
        assert!(validate_retained_moe_binding(
            &bound,
            &routed,
            &swapped,
            &fixture.down_ptrs,
            None,
            None,
            Some(entries()),
        )
        .is_err());
        let changed = MutableRouted {
            inner: &fixture.routed,
            residency: mutable_capability(&fixture, 8),
            identity: 77,
        };
        assert!(validate_retained_moe_binding(
            &bound,
            &changed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(entries()),
        )
        .is_err());
        let changed_source = MutableRouted {
            inner: &fixture.routed,
            residency: residency.clone(),
            identity: 78,
        };
        assert!(validate_retained_moe_binding(
            &bound,
            &changed_source,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(entries()),
        )
        .is_err());

        // Frozen None capability keeps the original exact-entry check.
        let mut frozen = table.prepare_binding(0, 1, 0).unwrap();
        bind_fixture(&table, &mut frozen, &fixture);
        let frozen_bound = BoundMoeExperts::from_cache(&table, &frozen).unwrap();
        assert!(
            validate_retained_moe_binding(
                &frozen_bound,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                Some(entries()),
            )
            .is_err(),
            "frozen binding cannot adopt a slot"
        );
        // SAFETY: no GPU work was submitted.
        unsafe { guard.retire_after_gpu_wait() }.unwrap();
    }

    #[test]
    fn retained_binding_checks_every_frozen_gate_up_and_down_entry() {
        let table = ExpertTable::new(
            [
                (DType::MQ4G256V2, DType::MQ4G128V2),
                (DType::MQ3I4G128R256, DType::MQ3I4G128R128),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (gate_up, down))| {
                ExpertMetadata::new(
                    index,
                    0,
                    index,
                    ExpertResources::fused(
                        resource(&format!("gate_up_{index}"), gate_up, &[8, 256]),
                        resource(&format!("down_{index}"), down, &[4, 256]),
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect(),
        )
        .unwrap();
        let mut fixture = live_fixture(&table, 0x5A00_0000);
        let n_experts = table.n_experts();
        let tag_bytes = n_experts + dtype_tag_tail_bytes(&table).unwrap();
        fixture.dtype_tags = Some(live_tensor(
            0x5B00_0000,
            tag_bytes,
            &[n_experts],
            DType::Raw,
        ));
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        bind_fixture(&table, &mut cache, &fixture);
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let gate_up = fixture
            .routed
            .experts
            .iter()
            .map(|expert| expert.gate_up.buf.buf.as_ptr() as usize)
            .collect::<Vec<_>>();
        let down = fixture
            .routed
            .experts
            .iter()
            .map(|expert| expert.down.buf.buf.as_ptr() as usize)
            .collect::<Vec<_>>();
        let validate = |gate_up: &[usize], down: &[usize], dtype_tags: Option<&GpuTensor>| {
            validate_retained_frozen_moe_binding(
                &bound,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                dtype_tags,
                MoePointerEntries { gate_up, down },
            )
        };
        validate(&gate_up, &down, fixture.dtype_tags.as_ref()).unwrap();

        let missing_tags = validate(&gate_up, &down, None).unwrap_err();
        assert!(format!("{missing_tags:?}").contains("dtype tag table is missing from the call"));

        let wrong_tags = live_tensor(0x5B00_1000, tag_bytes, &[n_experts], DType::Raw);
        let wrong_tag = validate(&gate_up, &down, Some(&wrong_tags)).unwrap_err();
        assert!(format!("{wrong_tag:?}").contains("dtype tag table live buffer identity differs"));

        let mut changed_gate_up = gate_up.clone();
        *changed_gate_up.last_mut().unwrap() ^= 0x100;
        assert!(validate(&changed_gate_up, &down, fixture.dtype_tags.as_ref()).is_err());

        let mut changed_down = down.clone();
        *changed_down.last_mut().unwrap() ^= 0x100;
        assert!(validate(&gate_up, &changed_down, fixture.dtype_tags.as_ref()).is_err());
    }

    fn bound_mutable_cache(
        table: &ExpertTable,
        fixture: &LiveFixture,
        residency: &MutableExpertResidency,
        identity: u64,
    ) -> ExpertBindingCache {
        let routed = MutableRouted {
            inner: &fixture.routed,
            residency: residency.clone(),
            identity,
        };
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        cache
            .bind_live(
                table,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap();
        cache
    }

    /// A2.3: under the mutable capability the latch identity is canonical
    /// digest + table address/extent + owner generation. A remap keeps it, a
    /// canonical / generation / source / table change breaks it, and a static
    /// binding keeps its one pointer-level fingerprint pair.
    #[test]
    fn mutable_retained_identity_survives_remap_and_follows_canonical_change() {
        use crate::families::moe::{ResidencyLocation, ResidencyPublication, ResidencySlotTicket};
        let table = mutable_table();
        let fixture = live_fixture(&table, 0x5600_0000);
        let residency = mutable_capability(&fixture, 7);
        let cache = bound_mutable_cache(&table, &fixture, &residency, 77);
        let initial = cache.retained_route_identities(&table, 3).unwrap();
        assert_eq!(initial.len(), 2);
        assert!(initial[0].1.starts_with("mutable-route/v1|canon="));
        assert!(initial[1].1.starts_with("mutable-layer/v1|layer=3|"));
        let fingerprint = cache.live.as_ref().unwrap().mapping_fingerprint.clone();
        assert!(initial
            .iter()
            .all(|(_, identity)| !identity.contains(&fingerprint)));
        let gate_up_table = format!(
            "gu={:x}:{}",
            fixture.gate_up_ptrs.buf.as_ptr() as usize,
            fixture.gate_up_ptrs.buf.size()
        );
        assert!(initial[1].1.contains(&gate_up_table), "{}", initial[1].1);
        assert!(initial[1].1.contains("|gen=77"), "{}", initial[1].1);

        // Two authorized remaps (different slot occupants and generations).
        let mut controller = rdna_compute::replay::ReplayController::new(
            rdna_compute::replay::ReplayBackendRequest::Auto,
        );
        for (key, identity) in &initial {
            controller.note_route_identity(*key, identity).unwrap();
        }
        for (epoch, expert, generation) in [(0u64, 0usize, 1u64), (1, 1, 2)] {
            let ticket = ResidencySlotTicket {
                slot: 0,
                expert,
                generation,
            };
            let mut mapping = vec![ResidencyLocation::Canonical; 2];
            mapping[expert] = ResidencyLocation::Slot(ticket);
            // SAFETY: metadata-only transaction, no GPU reads or uploads exist.
            unsafe {
                residency.publish_after_gpu_wait(
                    ResidencyPublication {
                        expected_epoch: epoch,
                        mapping,
                        completed_slots: vec![ticket],
                    },
                    |_| Ok(()),
                )
            }
            .unwrap();
            let remapped = cache.retained_route_identities(&table, 3).unwrap();
            assert_eq!(
                remapped, initial,
                "remap at epoch {epoch} moved the identity"
            );
            controller
                .validate_route_identities(|key| {
                    remapped
                        .iter()
                        .find(|(k, _)| *k == key)
                        .map(|(_, v)| v.as_str())
                })
                .unwrap();
        }

        // Canonical change: owner generation, source identity, or moved canonical
        // views / tables each break it.
        let other_generation = mutable_capability(&fixture, 8);
        let changed = bound_mutable_cache(&table, &fixture, &other_generation, 77);
        assert_ne!(
            changed.retained_route_identities(&table, 3).unwrap(),
            initial,
            "owner generation"
        );
        let changed = bound_mutable_cache(&table, &fixture, &residency, 78);
        assert_ne!(
            changed.retained_route_identities(&table, 3).unwrap(),
            initial,
            "source identity"
        );
        let moved = live_fixture(&table, 0x5700_0000);
        let moved_residency = mutable_capability(&moved, 7);
        let changed = bound_mutable_cache(&table, &moved, &moved_residency, 77);
        let changed = changed.retained_route_identities(&table, 3).unwrap();
        assert_ne!(changed, initial, "canonical views and tables");
        assert!(controller
            .validate_route_identities(|key| {
                changed
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.as_str())
            })
            .is_err());

        // A static binding of the same experts is untouched: one pair, the
        // pointer-level mapping fingerprint.
        let mut frozen = table.prepare_binding(0, 1, 0).unwrap();
        bind_fixture(&table, &mut frozen, &fixture);
        let live = frozen.live.as_ref().unwrap();
        assert_eq!(
            frozen.retained_route_identities(&table, 3).unwrap(),
            vec![(live.table_identity, live.mapping_fingerprint.clone())]
        );
        assert!(frozen.mutable_residency().is_none());
        assert!(cache.mutable_residency().is_some());
    }

    /// Submission authority is independent of the identity strings: with the
    /// identity latched and equal, a launch still needs a live generation lease
    /// at the current epoch, and the controller bypass entries refuse without it.
    #[test]
    fn mutable_launch_authority_is_checked_beyond_identity_and_registered_on_the_tape() {
        let table = mutable_table();
        let fixture = live_fixture(&table, 0x5800_0000);
        let residency = mutable_capability(&fixture, 7);
        let routed = MutableRouted {
            inner: &fixture.routed,
            residency: residency.clone(),
            identity: 77,
        };
        let cache = bound_mutable_cache(&table, &fixture, &residency, 77);
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let snapshot = residency.snapshot().unwrap();
        let validate = || {
            validate_retained_moe_binding(
                &bound,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                Some(MoePointerEntries {
                    gate_up: &snapshot.gate_up,
                    down: &snapshot.down,
                }),
            )
        };
        let error = format!("{:?}", validate().unwrap_err());
        assert!(error.contains("no live generation lease"), "{error}");

        // The tape registers the capability while it records; the bypass
        // entries then follow the lease, whatever the identity says.
        let mut controller = rdna_compute::replay::ReplayController::new(
            rdna_compute::replay::ReplayBackendRequest::Auto,
        );
        let live = cache.mutable_residency().unwrap();
        controller
            .note_launch_authority(live, live.owner_generation())
            .unwrap();
        assert!(controller.authorize_retained_launch().is_err());
        // SAFETY: nothing is prepared, so these cannot submit work.
        assert!(unsafe { controller.replay_linear_aql(0) }
            .unwrap_err()
            .contains("no live generation lease"));
        assert!(unsafe { controller.replay_pm4(0) }
            .unwrap_err()
            .contains("no live generation lease"));

        let guard = residency.begin_token(snapshot.epoch).unwrap();
        validate().unwrap();
        controller.authorize_retained_launch().unwrap();
        // A lease of a different owner generation never authorizes this tape.
        assert!(residency
            .authorize_launch(residency.owner_generation() + 1)
            .is_err());
        // SAFETY: no GPU work was submitted.
        unsafe { guard.retire_after_gpu_wait() }.unwrap();
        assert!(validate().is_err());
        assert!(controller.authorize_retained_launch().is_err());

        // A static binding registers nothing and is never refused.
        let mut frozen = table.prepare_binding(0, 1, 0).unwrap();
        bind_fixture(&table, &mut frozen, &fixture);
        assert!(frozen.mutable_residency().is_none());
        let static_controller = rdna_compute::replay::ReplayController::new(
            rdna_compute::replay::ReplayBackendRequest::Auto,
        );
        assert_eq!(static_controller.launch_authority_count(), 0);
        static_controller.authorize_retained_launch().unwrap();
    }

    #[test]
    fn mutable_residency_admits_only_qualified_decode_windows_and_prompt_tiles() {
        let table = mutable_table();
        let fixture = live_fixture(&table, 0x5100_0000);
        let routed = MutableRouted {
            inner: &fixture.routed,
            residency: mutable_capability(&fixture, 9),
            identity: 79,
        };
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        cache
            .bind_live(
                &table,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap();
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let scratch = decode_scratch(0x5200_0000);
        for (arch, cpu, ep, expected) in [
            ("gfx1100", false, MoeEpMode::None, "exact gfx1201"),
            ("gfx1200", false, MoeEpMode::None, "exact gfx1201"),
            ("gfx1201", true, MoeEpMode::None, "CPU splice/split and EP"),
            (
                "gfx1201",
                false,
                MoeEpMode::RootRoutedPartial,
                "CPU splice/split and EP",
            ),
        ] {
            let ctx = DispatchCtx::for_test(arch);
            let mut params = ep_decode_params(
                &scratch,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                2,
                2,
                ep,
                None,
                false,
            );
            params.cpu_deferred_experts = cpu;
            let error = validate_decode(&ctx, &bound, &params).unwrap_err();
            assert!(format!("{error:?}").contains(expected), "{error:?}");
        }
        // The grouped-prefill protocol (an n-row verify/repair window or a short dirty prompt
        // tile) is admitted only for a sealed QT44/QT53 replicated call of at least 2 rows on
        // gfx1201, and then only under a live reader lease naming the published image.
        use crate::families::moe::{
            MoeRouteCapability, MoeRouteFormats, MoeRouteGeometry, MoeRoutePolicy,
        };
        let policy = |capability| MoeRoutePolicy {
            capability,
            geometry: MoeRouteGeometry {
                experts: 512,
                top_k: 10,
                hidden: 2560,
                routed_intermediate: 640,
                shared_intermediate: 640,
            },
            formats: MoeRouteFormats {
                router: DType::BF16,
                shared_selector: DType::BF16,
                shared_gate: DType::BF16,
                shared_up: DType::BF16,
                shared_down: DType::BF16,
                routed_gate_up: DType::MQ4G256V2,
                routed_down: DType::MQ4G128V2,
            },
            slab_cold_codec: None,
            expert_keep_mask: 0,
        };
        let scratch = prefill_scratch(0x5300_0000);
        let partial = &scratch.x_batch;
        let window = |rows: usize| {
            let mut params = ep_prefill_params(
                &scratch,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
            );
            params.batch_size = rows;
            params.prelude.route = PrefillRouteMode::Replicated;
            params.route_policy = Some(policy(MoeRouteCapability::Qt44Qt53GroupedSymmetric));
            params
        };
        let gfx1201 = DispatchCtx::for_test("gfx1201");
        for rows in [2, 5, 9, 64, 65, 2047] {
            validate_mutable_prefill(&gfx1201, &window(rows)).unwrap();
        }
        let mut plain = window(4);
        plain.route_policy = Some(policy(MoeRouteCapability::Qt44Qt53Grouped));
        validate_mutable_prefill(&gfx1201, &plain).unwrap();
        type Mutate = fn(&mut MoePrefillParams<'_>);
        let refusals: [(&str, usize, Mutate, &str); 7] = [
            ("gfx1100", 4, |_| {}, "exact gfx1201"),
            ("gfx1201", 1, |_| {}, "at least 2 rows"),
            (
                "gfx1201",
                4,
                |p| p.route_policy = None,
                "sealed QT44/QT53 grouped route",
            ),
            (
                "gfx1201",
                4,
                |p| {
                    p.route_policy = p.route_policy.map(|mut policy| {
                        policy.capability = MoeRouteCapability::SlabCodecGrouped;
                        policy
                    })
                },
                "sealed QT44/QT53 grouped route",
            ),
            (
                "gfx1201",
                4,
                |p| {
                    p.route_policy = p.route_policy.map(|mut policy| {
                        policy.capability = MoeRouteCapability::Fp8B128Grouped;
                        policy
                    })
                },
                "sealed QT44/QT53 grouped route",
            ),
            (
                "gfx1201",
                4,
                |p| p.cpu_deferred_experts = true,
                "CPU splice/split and EP",
            ),
            (
                "gfx1201",
                4,
                |p| p.expert_dtype_tags = Some(p.topk_indices),
                "AWQ and dtype-tag",
            ),
        ];
        for (arch, rows, mutate, expected) in refusals {
            let mut params = window(rows);
            mutate(&mut params);
            let ctx = DispatchCtx::for_test(arch);
            let error = validate_prefill(&ctx, &bound, &params).unwrap_err();
            assert!(
                format!("{error:?}").contains(expected),
                "{arch} {rows}: {error:?}"
            );
        }
        let mut ep_partial = window(4);
        ep_partial.routed_out = Some(partial);
        let error = validate_prefill(&gfx1201, &bound, &ep_partial).unwrap_err();
        assert!(
            format!("{error:?}").contains("CPU splice/split and EP"),
            "{error:?}"
        );
        // The fixture's own root-produced (compact EP) route.
        let mut produce_root = ep_prefill_params(
            &scratch,
            &routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
        );
        produce_root.batch_size = 4;
        produce_root.route_policy = Some(policy(MoeRouteCapability::Qt44Qt53Grouped));
        assert!(matches!(
            produce_root.prelude.route,
            PrefillRouteMode::ProduceRoot { .. }
        ));
        let error = validate_prefill(&gfx1201, &bound, &produce_root).unwrap_err();
        assert!(
            format!("{error:?}").contains("CPU splice/split and EP"),
            "{error:?}"
        );

        // Admitted shape: the lease must be live (checked first), and under it the host
        // mirror of the published image is mandatory.
        let snapshot = routed.residency.snapshot().unwrap();
        let mut leased = window(4);
        leased.expert_ptrs_host = Some(MoePointerEntries {
            gate_up: &snapshot.gate_up,
            down: &snapshot.down,
        });
        for params in [&window(4), &leased] {
            let error = validate_prefill(&gfx1201, &bound, params).unwrap_err();
            assert!(
                format!("{error:?}").contains("no live generation lease"),
                "{error:?}"
            );
        }
        let guard = routed.residency.begin_token(snapshot.epoch).unwrap();
        let error = validate_prefill(&gfx1201, &bound, &window(4)).unwrap_err();
        assert!(
            format!("{error:?}").contains("published host pointer entries"),
            "{error:?}"
        );
        // Under the lease the binding and authority pass: whatever the synthetic shapes
        // still refuse is not a residency check.
        if let Err(error) = validate_prefill(&gfx1201, &bound, &leased) {
            assert!(
                !format!("{error:?}").contains("mutable residency"),
                "{error:?}"
            );
        }
        // A host mirror that is not the published image refuses even under the lease.
        let stale = [0x1234usize, 0x5678];
        leased.expert_ptrs_host = Some(MoePointerEntries {
            gate_up: &stale,
            down: &snapshot.down,
        });
        let error = validate_prefill(&gfx1201, &bound, &leased).unwrap_err();
        assert!(
            format!("{error:?}").contains("published mapping"),
            "{error:?}"
        );
        // SAFETY: no GPU work was submitted.
        unsafe { guard.retire_after_gpu_wait() }.unwrap();
    }

    #[test]
    fn bound_construction_rejects_an_unbound_cache() {
        let table = table(2, DType::MQ4G256);
        let cache = table.prepare_binding(0, 1, 0).unwrap();
        let error = BoundMoeExperts::from_cache(&table, &cache).unwrap_err();
        assert!(format!("{error:?}").contains("no live resource binding"));
    }

    #[test]
    fn bound_construction_rejects_a_swapped_same_capacity_table_generation() {
        let table_a = table(2, DType::MQ4G256);
        let table_b = table(2, DType::MQ4G256);
        let mut cache = table_a.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table_a, 0x30_0000);
        bind_fixture(&table_a, &mut cache, &fixture);
        assert!(BoundMoeExperts::from_cache(&table_b, &cache).is_err());
    }

    #[test]
    fn live_validation_rejects_swapped_same_capacity_pointer_table() {
        let table = table(2, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x40_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let swapped_gate_up = live_tensor(
            0x51_0000,
            2 * DEVICE_POINTER_BYTES,
            &[2 * table.n_experts()],
            DType::F32,
        );
        assert!(validate_live_binding(
            &bound,
            Some(&fixture.routed),
            &swapped_gate_up,
            &fixture.down_ptrs,
            None,
            None,
            None,
        )
        .is_err());
    }

    #[test]
    fn live_validation_rejects_swapped_same_capacity_expert_buffer() {
        let table = table(2, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x60_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let replacement = live_fixture(&table, 0x70_0000);
        assert!(validate_live_binding(
            &bound,
            Some(&replacement.routed),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            None,
        )
        .is_err());
    }

    #[test]
    fn live_validation_allows_reuse_of_the_exact_bound_resources() {
        let table = table(2, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x80_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        for _ in 0..2 {
            validate_live_binding(
                &bound,
                Some(&fixture.routed),
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                None,
            )
            .unwrap();
        }
    }

    #[test]
    fn live_validation_accepts_the_bound_table_and_rejects_a_third_table() {
        let table = table(2, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x88_0000);
        let n = table.n_experts();
        cache
            .bind_live(
                &table,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap();
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        // The real tables still validate...
        validate_live_binding(
            &bound,
            Some(&fixture.routed),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            None,
        )
        .unwrap();
        // ...and any other table of identical shape/dtype but a different
        // buffer is still rejected: the binding names exactly one table per
        // projection.
        let third = live_tensor(0xA8_0000, n * DEVICE_POINTER_BYTES, &[2 * n], DType::F32);
        assert!(validate_live_binding(
            &bound,
            Some(&fixture.routed),
            &third,
            &fixture.down_ptrs,
            None,
            None,
            None,
        )
        .is_err());
    }

    use crate::families::moe::{EXPERT_TIER_DEVICE, EXPERT_TIER_HOST};

    struct TierRouted {
        inner: FakeRouted,
        tier: ExpertTierIdentity,
    }

    impl RoutedExpertWeights for TierRouted {
        fn len(&self) -> usize {
            self.inner.len()
        }

        fn get(
            &self,
            expert_idx: usize,
        ) -> Option<(
            crate::families::gemv::WeightRef<'_>,
            crate::families::gemv::WeightRef<'_>,
        )> {
            self.inner.get(expert_idx)
        }

        fn tier_identity(&self) -> Option<&ExpertTierIdentity> {
            Some(&self.tier)
        }
    }

    fn tier_for(
        fixture: &LiveFixture,
        generation: u64,
        placement: &[u8],
        codecs: &[u8],
        keep: &std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> ExpertTierIdentity {
        let gate_up: Vec<usize> = fixture
            .routed
            .experts
            .iter()
            .map(|expert| expert.gate_up.buf.buf.as_ptr() as usize)
            .collect();
        let down: Vec<usize> = fixture
            .routed
            .experts
            .iter()
            .map(|expert| expert.down.buf.buf.as_ptr() as usize)
            .collect();
        ExpertTierIdentity::new(
            generation,
            [3; 32],
            placement,
            codecs,
            &gate_up,
            &down,
            keep.clone(),
        )
        .unwrap()
    }

    #[test]
    fn tier_binding_validates_generation_content_and_keeps_owners_alive() {
        let table = table(2, DType::MQ4G128V2);
        let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        let fixture = live_fixture(&table, 0x90_0000);
        // Expert 0 is device-resident, expert 1 host-mapped.
        let tier = tier_for(
            &fixture,
            5,
            &[EXPERT_TIER_DEVICE, EXPERT_TIER_HOST],
            &[0, 0],
            &keep,
        );
        let entries = (
            tier.gate_up_entries().to_vec(),
            tier.down_entries().to_vec(),
        );
        let routed = TierRouted {
            inner: fixture.routed,
            tier,
        };
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        cache
            .bind_live(
                &table,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(
            &cache.tier_keepalive().unwrap(),
            &keep
        ));
        assert_eq!(routed.host_mapped_projections(), (true, true));
        assert!(crate::families::moe::routed_host_mapped(&routed));
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let host_entries = MoePointerEntries {
            gate_up: &entries.0,
            down: &entries.1,
        };
        validate_live_binding(
            &bound,
            Some(&routed),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(host_entries),
        )
        .unwrap();
        let identities = cache.retained_route_identities(&table, 3).unwrap();
        assert_eq!(identities.len(), 2);
        assert!(identities
            .iter()
            .all(|(_, identity)| identity.contains("|tier-v1|gen=5|")));
        assert!(identities
            .iter()
            .all(|(_, identity)| identity.contains("|host=1|")));

        // A reloaded owner set (new generation) at identical addresses is refused.
        let twin = live_fixture(&table, 0x90_0000);
        let reloaded = TierRouted {
            tier: tier_for(
                &twin,
                6,
                &[EXPERT_TIER_DEVICE, EXPERT_TIER_HOST],
                &[0, 0],
                &keep,
            ),
            inner: twin.routed,
        };
        let error = validate_live_binding(
            &bound,
            Some(&reloaded),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(host_entries),
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("owner generation"));

        // A flipped placement byte is refused.
        let flipped_fixture = live_fixture(&table, 0x90_0000);
        let flipped = TierRouted {
            tier: tier_for(
                &flipped_fixture,
                5,
                &[EXPERT_TIER_HOST, EXPERT_TIER_HOST],
                &[0, 0],
                &keep,
            ),
            inner: flipped_fixture.routed,
        };
        let error = validate_live_binding(
            &bound,
            Some(&flipped),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(host_entries),
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("placement"));

        // A call without any tier identity is refused (no silent legacy fallback).
        let plain = live_fixture(&table, 0x90_0000);
        let error = validate_live_binding(
            &bound,
            Some(&plain.routed),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(host_entries),
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("tier identity"));

        // Host pointer entries that do not name the live tensors are refused.
        let mut bad = entries.0.clone();
        bad[1] += 0x100;
        let error = validate_live_binding(
            &bound,
            Some(&routed),
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
            None,
            Some(MoePointerEntries {
                gate_up: &bad,
                down: &entries.1,
            }),
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("does not point at its live tensor"));
    }

    #[test]
    fn tier_bind_refuses_wrong_codec_and_pointer_entries_off_the_live_tensors() {
        let table = table(2, DType::MQ4G128V2);
        let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        let fixture = live_fixture(&table, 0xA0_0000);
        // W3 codec for an MQ4 expert.
        let wrong_codec = TierRouted {
            tier: tier_for(
                &fixture,
                1,
                &[EXPERT_TIER_DEVICE, EXPERT_TIER_DEVICE],
                &[0, 1],
                &keep,
            ),
            inner: live_fixture(&table, 0xA0_0000).routed,
        };
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let error = cache
            .bind_live(
                &table,
                &wrong_codec,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("tier codec"));

        // Entries minted from a different base than the live tensors.
        let other = live_fixture(&table, 0xB0_0000);
        let misplaced = TierRouted {
            tier: tier_for(
                &other,
                1,
                &[EXPERT_TIER_DEVICE, EXPERT_TIER_DEVICE],
                &[0, 0],
                &keep,
            ),
            inner: live_fixture(&table, 0xA0_0000).routed,
        };
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let error = cache
            .bind_live(
                &table,
                &misplaced,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("tier pointer entries"));
    }

    fn table(n: usize, dtype: DType) -> ExpertTable {
        let records = (0..n)
            .map(|id| {
                ExpertMetadata::new(
                    id,
                    0,
                    id,
                    ExpertResources::fused(
                        resource(&format!("gate_up_{id}"), dtype, &[8, 4]),
                        resource(&format!("down_{id}"), dtype, &[4, 4]),
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect();
        ExpertTable::new(records).unwrap()
    }

    #[test]
    fn mixed_dtypes_allow_an_independent_down_basis_but_gate_up_basis_must_match() {
        let records = vec![
            ExpertMetadata::new(
                0,
                0,
                0,
                ExpertResources::fused(
                    resource("gu0", DType::MQ4G256, &[8, 4]),
                    resource("dn0", DType::MQ4G256, &[4, 4]),
                )
                .unwrap(),
            )
            .unwrap(),
            ExpertMetadata::new(
                1,
                0,
                1,
                ExpertResources::fused(
                    resource("gu1", DType::MQ6G256, &[8, 4]),
                    resource("dn1", DType::MQ6G256, &[4, 4]),
                )
                .unwrap(),
            )
            .unwrap(),
        ];
        let table = ExpertTable::new(records).unwrap();
        assert_eq!(table.n_experts(), 2);

        // Qwen4 deliberately uses FWHT-G256 gate/up and FWHT-G128 down.  The
        // down basis is independent, while gate/up remains one common basis.
        let qwen_table = ExpertTable::new(vec![ExpertMetadata::new(
            0,
            0,
            0,
            ExpertResources::fused(
                resource("qwen_gate_up", DType::MQ4G256V2, &[8, 4]),
                resource("qwen_down", DType::MQ4G128V2, &[4, 4]),
            )
            .unwrap(),
        )
        .unwrap()])
        .unwrap();
        let mut cache = qwen_table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&qwen_table, 0x90_0000);
        bind_fixture(&qwen_table, &mut cache, &fixture);
        let bound = BoundMoeExperts::from_cache(&qwen_table, &cache).unwrap();
        validate_expert_shape_and_dtype(
            &bound,
            1,
            8,
            4,
            4,
            4,
            DType::MQ4G256V2,
            DType::MQ4G128V2,
            false,
            None,
            None,
        )
        .unwrap();

        let bad_gate = resource("bad_gate", DType::F32, &[4, 4]);
        let bad_up = resource("bad_up", DType::MQ4G256, &[4, 4]);
        let bad_down = resource("bad_down", DType::MQ4G256, &[4, 4]);
        assert!(
            ExpertMetadata::new(
                0,
                0,
                0,
                ExpertResources::separate(bad_gate, bad_up, bad_down).unwrap(),
            )
            .is_err(),
            "separate gate/up sources with different bases must be rejected"
        );
    }

    #[test]
    fn qt53_resource_header_requires_exact_stride_extent_and_mixed_tag_capacity() {
        let qt53 = resource("qt53", DType::MQ4G128V2, &[3, 129]);
        assert_eq!(qt53.row_stride(), 136);
        assert_eq!(qt53.encoded_bytes(), 3 * 136);

        assert!(ExpertResource::new(
            "qt53_bad_stride",
            "fixture-fingerprint",
            vec![3, 129],
            DType::MQ4G128V2,
            3 * 136,
            68,
            16,
            dtype_rotation_plan(DType::MQ4G128V2),
        )
        .is_err());
        assert!(ExpertResource::new(
            "qt53_short_extent",
            "fixture-fingerprint",
            vec![3, 129],
            DType::MQ4G128V2,
            3 * 136 - 1,
            136,
            16,
            dtype_rotation_plan(DType::MQ4G128V2),
        )
        .is_err());

        let tags = live_tensor(0xa0_0000, 3, &[3], DType::Raw);
        assert!(validate_dtype_tag_table(Some(&tags), 3, true).is_ok());
        assert!(validate_dtype_tag_table(None, 3, true).is_err());
        assert!(validate_dtype_tag_table(Some(&tags), 3, false).is_err());
        let short_tags = live_tensor(0xa0_1000, 2, &[2], DType::Raw);
        assert!(validate_dtype_tag_table(Some(&short_tags), 3, true).is_err());
    }

    #[test]
    fn slab_mixed_tag_allocation_carries_the_i32_owner_table_behind_the_u8_table() {
        // Regression: the first real-artifact forward refused the 2560 B tag
        // allocation (u8 table + i32 owner table) against its 512 B logical shape.
        let expert = |index: usize, gate: DType, down: DType| {
            ExpertMetadata::new(
                index,
                0,
                index,
                ExpertResources::fused(
                    resource(&format!("gu{index}"), gate, &[8, 256]),
                    resource(&format!("dn{index}"), down, &[4, 256]),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let slab = ExpertTable::new(vec![
            expert(0, DType::MQ4G256V2, DType::MQ4G128V2),
            expert(1, DType::MQ3I4G128R256, DType::MQ3I4G128R128),
        ])
        .unwrap();
        assert_eq!(dtype_tag_tail_bytes(&slab).unwrap(), 4 * 2);
        let e8p_slab = ExpertTable::new(vec![
            expert(0, DType::MQ4G256V2, DType::MQ4G128V2),
            expert(1, DType::E8PI4G128R256, DType::E8PI4G128R128),
        ])
        .unwrap();
        assert_eq!(dtype_tag_tail_bytes(&e8p_slab).unwrap(), 4 * 2);
        // A uniform slab layer (no tag table) and a legacy mixed layer have no tail.
        let uniform = ExpertTable::new(vec![
            expert(0, DType::MQ3I4G128R256, DType::MQ3I4G128R128),
            expert(1, DType::MQ3I4G128R256, DType::MQ3I4G128R128),
        ])
        .unwrap();
        assert_eq!(dtype_tag_tail_bytes(&uniform).unwrap(), 0);
        let legacy = ExpertTable::new(vec![
            expert(0, DType::MQ4G256V2, DType::MQ4G128V2),
            expert(1, DType::MQ6G256, DType::MQ6G256),
        ])
        .unwrap();
        assert_eq!(dtype_tag_tail_bytes(&legacy).unwrap(), 0);

        // Allocation 2 + 8 bytes behind a [2] u8 logical table.
        let tags = live_tensor(0xb0_0000, 2 + 8, &[2], DType::Raw);
        validate_dtype_tag_table(Some(&tags), 2, true).unwrap();
        assert!(LiveTensorIdentity::capture(&tags, "tags").is_err());
        let bound = LiveTensorIdentity::capture_with_tail(&tags, "tags", 8).unwrap();
        bound.matches(&tags, "tags").unwrap();
        assert!(bound
            .matches(&live_tensor(0xb0_0000, 2, &[2], DType::Raw), "tags")
            .is_err());
        assert!(bound
            .matches(&live_tensor(0xb0_1000, 2 + 8, &[2], DType::Raw), "tags")
            .is_err());
        assert!(LiveTensorIdentity::capture_with_tail(&tags, "tags", 4).is_err());
    }

    #[test]
    fn mixed_layout_validation_checks_every_record_not_only_each_layouts_first() {
        const MQ4: (DType, DType) = (DType::MQ4G256V2, DType::MQ4G128V2);
        const W3: (DType, DType) = (DType::MQ3I4G128R256, DType::MQ3I4G128R128);
        let expert = |index: usize, (gate, down): (DType, DType), k: usize| {
            ExpertMetadata::new(
                index,
                0,
                index,
                ExpertResources::fused(
                    resource(&format!("gu{index}"), gate, &[8, k]),
                    resource(&format!("dn{index}"), down, &[4, 256]),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let check = |table: &ExpertTable, pairs: &[(DType, DType)]| {
            let mut cache = table.prepare_binding(0, 1, 0).unwrap();
            let mut fixture = live_fixture(table, 0xc0_0000);
            let n = table.n_experts();
            let tags = n + dtype_tag_tail_bytes(table).unwrap();
            fixture.dtype_tags = Some(live_tensor(0xe0_0000, tags, &[n], DType::Raw));
            bind_fixture(table, &mut cache, &fixture);
            let bound = BoundMoeExperts::from_cache(table, &cache).unwrap();
            let gate_up: Vec<DType> = pairs.iter().map(|pair| pair.0).collect();
            let down: Vec<DType> = pairs.iter().map(|pair| pair.1).collect();
            validate_expert_shape_and_dtype(
                &bound,
                pairs.len(),
                8,
                256,
                4,
                256,
                MQ4.0,
                MQ4.1,
                true,
                Some(&gate_up),
                Some(&down),
            )
            .map_err(|error| format!("{error:?}"))
        };
        let pairs = [MQ4, W3, MQ4, W3];
        let slab = ExpertTable::new(
            (0..4)
                .map(|index| expert(index, pairs[index], 256))
                .collect(),
        )
        .unwrap();
        check(&slab, &pairs).unwrap();
        // A declaration that differs from a later record of its layout.
        let error = check(&slab, &[MQ4, W3, MQ4, MQ4]).unwrap_err();
        assert!(error.contains("expert 3 gate/up dtype differs"), "{error}");
        let error = check(&slab, &[MQ4, W3, (MQ4.0, W3.1), W3]).unwrap_err();
        assert!(error.contains("expert 2 down dtype differs"), "{error}");
        // A record whose shape differs is its own layout and is checked in full.
        let narrow = ExpertTable::new(vec![
            expert(0, MQ4, 256),
            expert(1, W3, 256),
            expert(2, MQ4, 128),
        ])
        .unwrap();
        let error = check(&narrow, &[MQ4, W3, MQ4]).unwrap_err();
        assert!(error.contains("expert 2 gate/up logical shape"), "{error}");
    }

    #[test]
    fn binding_identity_rejects_invalid_rank_and_device_before_launch() {
        let table = table(2, DType::MQ4G256);
        assert!(table.prepare_binding(0, 0, 0).is_err());
        assert!(table.prepare_binding(1, 1, 0).is_err());
        assert!(table.prepare_binding(0, 1, -1).is_err());
    }

    #[test]
    fn decode_shared_policy_is_explicit_and_launch_free() {
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::None, false, false, false, 0, 1).unwrap(),
            (MoeContribution::Residual, MoeSharedContribution::None)
        );
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, false, false, 0, 2,)
                .unwrap(),
            (
                MoeContribution::ZeroedPartial,
                MoeSharedContribution::RootPartial
            )
        );
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, true, false, 1, 2,).unwrap(),
            (MoeContribution::ZeroedPartial, MoeSharedContribution::None)
        );
        assert!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, true, false, 0, 2,).is_err()
        );
        assert!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, false, false, false, 0, 2,)
                .is_err()
        );
    }

    #[test]
    fn shape_and_capacity_checks_are_checked_without_gpu_work() {
        let table = table(2, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x10_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let bound = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        assert_eq!(bound.local_expert_ids(), &[0, 1]);
        let too_small = GpuTensor::null_for_test();
        assert!(require_elements(&too_small, 1, "test").is_err());
    }

    #[test]
    fn aliases_are_range_checked_and_combine_policy_is_explicit() {
        let owner = resource("owner", DType::MQ4G256, &[8, 4]);
        let alias = resource("alias", DType::MQ4G256, &[8, 4])
            .with_alias(ResourceAlias::new("owner", 0, 16).unwrap())
            .unwrap();
        let records = vec![
            ExpertMetadata::new(
                0,
                0,
                0,
                ExpertResources::fused(owner.clone(), resource("down", DType::MQ4G256, &[4, 4]))
                    .unwrap(),
            )
            .unwrap(),
            ExpertMetadata::new(
                1,
                0,
                1,
                ExpertResources::fused(alias, resource("down1", DType::MQ4G256, &[4, 4])).unwrap(),
            )
            .unwrap(),
        ];
        assert!(ExpertTable::new(records).is_ok());
        let out_of_range = resource("alias_bad", DType::MQ4G256, &[8, 4])
            .with_alias(ResourceAlias::new("owner", 31, 4).unwrap())
            .unwrap();
        let bad = ExpertTable::new(vec![
            ExpertMetadata::new(
                0,
                0,
                0,
                ExpertResources::fused(owner, resource("down2", DType::MQ4G256, &[4, 4])).unwrap(),
            )
            .unwrap(),
            ExpertMetadata::new(
                1,
                0,
                1,
                ExpertResources::fused(out_of_range, resource("down3", DType::MQ4G256, &[4, 4]))
                    .unwrap(),
            )
            .unwrap(),
        ]);
        assert!(bad.is_err());
    }

    #[test]
    fn grouped_prefill_capacity_accepts_just_fit_and_rejects_one_row_small() {
        let total_slots = 17;
        let n_experts = 2;
        let bound = checked_grouped_m_total_bound(total_slots, n_experts, GROUPED_BLOCK_M).unwrap();
        assert_eq!(bound, 48);
        assert!(validate_grouped_m_total_max(total_slots, n_experts, bound).is_ok());
        assert!(validate_grouped_m_total_max(total_slots, n_experts, bound - 1).is_err());
        assert!(checked_grouped_m_total_bound(usize::MAX, n_experts, GROUPED_BLOCK_M).is_err());
    }

    #[test]
    fn route_receipt_rejects_another_invocation_and_buffer_pair() {
        let indices = GpuTensor::null_for_test();
        let weights = GpuTensor::null_for_test();
        let other_indices = GpuTensor::null_for_test();
        let expected = MoeRouteReceipt {
            invocation: 17,
            protocol: MoeProtocol::GroupedPrefill,
            router: MoeRouterInput::PrecomputedSoftmaxTopK,
            n_experts: 4,
            k_top: 2,
            indices: &indices,
            weights: &weights,
            adopted_from: None,
        };
        let other_invocation = MoeRouteReceipt {
            invocation: 18,
            protocol: expected.protocol,
            router: expected.router,
            n_experts: expected.n_experts,
            k_top: expected.k_top,
            indices: expected.indices,
            weights: expected.weights,
            adopted_from: None,
        };
        assert!(validate_route_receipt_pair(&expected, &other_invocation).is_err());
        let wrong_buffers = MoeRouteReceipt {
            invocation: expected.invocation,
            indices: &other_indices,
            ..expected
        };
        let error = validate_route_receipt_pair(&expected, &wrong_buffers).unwrap_err();
        assert!(format!("{error:?}").contains("buffers"), "{error:?}");
    }

    fn ep_table(n: usize, rank_count: usize, dtype: DType) -> ExpertTable {
        let mut owned_so_far = vec![0usize; rank_count];
        let records = (0..n)
            .map(|id| {
                let owner = id % rank_count;
                let slot = owned_so_far[owner];
                owned_so_far[owner] += 1;
                ExpertMetadata::new(
                    id,
                    owner,
                    slot,
                    ExpertResources::fused(
                        resource(&format!("gate_up_{id}"), dtype, &[8, 4]),
                        resource(&format!("down_{id}"), dtype, &[4, 4]),
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect();
        ExpertTable::new(records).unwrap()
    }

    fn compact_weight(
        buf: &GpuTensor,
        dtype: DType,
        m: usize,
        k: usize,
    ) -> crate::families::gemv::WeightRef<'_> {
        crate::families::gemv::WeightRef {
            buf,
            dtype,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }

    struct CompactFixture {
        local_gate_up: Vec<GpuTensor>,
        local_down: Vec<GpuTensor>,
        dummy_gate_up: GpuTensor,
        dummy_down: GpuTensor,
        gate_entries: Vec<usize>,
        down_entries: Vec<usize>,
        gate_up_ptrs: GpuTensor,
        down_ptrs: GpuTensor,
    }

    /// Fixture for one rank of a stride EP table: owned globals in slot
    /// order get distinct local tensors, every other global entry names the
    /// shared zero dummy pair.
    fn compact_fixture(
        table: &ExpertTable,
        rank: usize,
        base: usize,
        dtype: DType,
    ) -> CompactFixture {
        let owned: Vec<usize> = table
            .experts()
            .iter()
            .filter(|record| record.owner_rank() == rank)
            .map(|record| record.global_id())
            .collect();
        assert!(!owned.is_empty());
        let local_gate_up = owned
            .iter()
            .enumerate()
            .map(|(slot, _)| live_tensor(base + slot * 0x1000, 32, &[32], DType::Raw))
            .collect::<Vec<_>>();
        let local_down = owned
            .iter()
            .enumerate()
            .map(|(slot, _)| live_tensor(base + 0x800 + slot * 0x1000, 16, &[16], DType::Raw))
            .collect::<Vec<_>>();
        let dummy_gate_up = live_tensor(base + 0x9000, 32, &[32], DType::Raw);
        let dummy_down = live_tensor(base + 0x9800, 16, &[16], DType::Raw);
        let _ = dtype;
        let gate_entries = (0..table.n_experts())
            .map(|global| {
                table
                    .experts()
                    .iter()
                    .find(|record| record.global_id() == global)
                    .and_then(|record| {
                        (record.owner_rank() == rank).then(|| {
                            owned
                                .iter()
                                .position(|&id| id == global)
                                .map(|slot| local_gate_up[slot].buf.as_ptr() as usize)
                        })?
                    })
                    .unwrap_or_else(|| dummy_gate_up.buf.as_ptr() as usize)
            })
            .collect::<Vec<_>>();
        let down_entries = (0..table.n_experts())
            .map(|global| {
                table
                    .experts()
                    .iter()
                    .find(|record| record.global_id() == global)
                    .and_then(|record| {
                        (record.owner_rank() == rank).then(|| {
                            owned
                                .iter()
                                .position(|&id| id == global)
                                .map(|slot| local_down[slot].buf.as_ptr() as usize)
                        })?
                    })
                    .unwrap_or_else(|| dummy_down.buf.as_ptr() as usize)
            })
            .collect::<Vec<_>>();
        let n = table.n_experts();
        CompactFixture {
            local_gate_up,
            local_down,
            dummy_gate_up,
            dummy_down,
            gate_entries,
            down_entries,
            gate_up_ptrs: live_tensor(
                base + 0x100000,
                n * DEVICE_POINTER_BYTES,
                &[2 * n],
                DType::F32,
            ),
            down_ptrs: live_tensor(
                base + 0x101000,
                n * DEVICE_POINTER_BYTES,
                &[2 * n],
                DType::F32,
            ),
        }
    }

    fn compact_locals<'a>(fixture: &'a CompactFixture, dtype: DType) -> Vec<CompactLiveWeight<'a>> {
        fixture
            .local_gate_up
            .iter()
            .zip(fixture.local_down.iter())
            .map(|(gate_up, down)| CompactLiveWeight {
                gate_up: compact_weight(gate_up, dtype, 8, 4),
                down: compact_weight(down, dtype, 4, 4),
            })
            .collect()
    }

    fn compact_dummies<'a>(
        fixture: &'a CompactFixture,
        dtype: DType,
    ) -> Vec<CompactLiveWeight<'a>> {
        vec![CompactLiveWeight {
            gate_up: compact_weight(&fixture.dummy_gate_up, dtype, 8, 4),
            down: compact_weight(&fixture.dummy_down, dtype, 4, 4),
        }]
    }

    fn bind_compact_ok(
        table: &ExpertTable,
        cache: &mut ExpertBindingCache,
        fixture: &CompactFixture,
        dtype: DType,
        device: i32,
    ) {
        let locals = compact_locals(fixture, dtype);
        let dummies = compact_dummies(fixture, dtype);
        cache
            .bind_live_compact(
                table,
                &locals,
                &fixture.gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                device,
            )
            .unwrap();
    }

    #[test]
    fn compact_bind_rank0_and_rank1_succeed_with_slot_ordered_lists() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache0 = table.prepare_binding(0, 2, 3).unwrap();
        let mut cache1 = table.prepare_binding(1, 2, 5).unwrap();
        assert_eq!(cache0.local_expert_ids(), &[0, 2]);
        assert_eq!(cache1.local_expert_ids(), &[1, 3]);
        let fix0 = compact_fixture(&table, 0, 0xA0_0000, dtype);
        let fix1 = compact_fixture(&table, 1, 0xB0_0000, dtype);
        bind_compact_ok(&table, &mut cache0, &fix0, dtype, 3);
        bind_compact_ok(&table, &mut cache1, &fix1, dtype, 5);
        assert!(cache0.is_live_bound() && cache1.is_live_bound());
        // Same uploaded mapping shape on both ranks retains the same
        // fingerprint only when the entries agree; here the local bases
        // differ per rank, so the fingerprints must differ.
        assert_ne!(cache0.mapping_fingerprint(), cache1.mapping_fingerprint());
        assert!(cache0.mapping_fingerprint().is_some());
        BoundMoeExperts::from_cache(&table, &cache0).unwrap();
        BoundMoeExperts::from_cache(&table, &cache1).unwrap();
    }

    #[test]
    fn compact_bind_same_mapping_retains_same_fingerprint() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut first = table.prepare_binding(0, 2, 3).unwrap();
        let mut second = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0xC0_0000, dtype);
        bind_compact_ok(&table, &mut first, &fixture, dtype, 3);
        bind_compact_ok(&table, &mut second, &fixture, dtype, 3);
        assert_eq!(first.mapping_fingerprint(), second.mapping_fingerprint());
    }

    #[test]
    fn compact_bind_rejects_missing_local_expert() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0xD0_0000, dtype);
        let locals = compact_locals(&fixture, dtype);
        let dummies = compact_dummies(&fixture, dtype);
        let error = cache
            .bind_live_compact(
                &table,
                &locals[..1],
                &fixture.gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                3,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("slots"), "{error:?}");
        assert!(!cache.is_live_bound());
    }

    #[test]
    fn compact_bind_rejects_misordered_local_experts() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0xE0_0000, dtype);
        let mut locals = compact_locals(&fixture, dtype);
        locals.swap(0, 1);
        let dummies = compact_dummies(&fixture, dtype);
        let error = cache
            .bind_live_compact(
                &table,
                &locals,
                &fixture.gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                3,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("does not point"), "{error:?}");
        assert!(!cache.is_live_bound());
    }

    #[test]
    fn compact_bind_rejects_owned_pointer_mismatch() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0xF0_0000, dtype);
        let locals = compact_locals(&fixture, dtype);
        let dummies = compact_dummies(&fixture, dtype);
        let mut gate_entries = fixture.gate_entries.clone();
        gate_entries[0] = gate_entries[0].wrapping_add(0x40);
        let error = cache
            .bind_live_compact(
                &table,
                &locals,
                &gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                3,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("owned expert 0"), "{error:?}");
        assert!(!cache.is_live_bound());
    }

    #[test]
    fn compact_bind_rejects_non_owned_non_dummy_pointer() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0x1_0000, dtype);
        let locals = compact_locals(&fixture, dtype);
        let dummies = compact_dummies(&fixture, dtype);
        let mut down_entries = fixture.down_entries.clone();
        down_entries[1] = 0xdead_beef;
        let error = cache
            .bind_live_compact(
                &table,
                &locals,
                &fixture.gate_entries,
                &down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                3,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("zero dummy"), "{error:?}");
        assert!(!cache.is_live_bound());
    }

    #[test]
    fn compact_bind_rejects_wrong_dummy_layout() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0x2_0000, dtype);
        let locals = compact_locals(&fixture, dtype);
        let bad_dummy = CompactLiveWeight {
            gate_up: compact_weight(&fixture.dummy_gate_up, dtype, 7, 4),
            down: compact_weight(&fixture.dummy_down, dtype, 4, 4),
        };
        let error = cache
            .bind_live_compact(
                &table,
                &locals,
                &fixture.gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &[bad_dummy],
                3,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("zero dummy"), "{error:?}");
        assert!(!cache.is_live_bound());
    }

    #[test]
    fn compact_bind_rejects_wrong_device_and_stale_table() {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0x3_0000, dtype);
        let locals = compact_locals(&fixture, dtype);
        let dummies = compact_dummies(&fixture, dtype);
        let error = cache
            .bind_live_compact(
                &table,
                &locals,
                &fixture.gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                9,
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("device"), "{error:?}");
        let other = ep_table(4, 2, dtype);
        let error = cache
            .bind_live_compact(
                &other,
                &locals,
                &fixture.gate_entries,
                &fixture.down_entries,
                None,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
                None,
                &dummies,
                3,
            )
            .unwrap_err();
        assert!(
            format!("{error:?}").contains("different expert table"),
            "{error:?}"
        );
        assert!(!cache.is_live_bound());
    }

    #[test]
    fn local_expert_ids_follow_local_slot_order_not_global_order() {
        let records = vec![
            ExpertMetadata::new(
                0,
                0,
                1,
                ExpertResources::fused(
                    resource("gu0", DType::MQ4G256, &[8, 4]),
                    resource("dn0", DType::MQ4G256, &[4, 4]),
                )
                .unwrap(),
            )
            .unwrap(),
            ExpertMetadata::new(
                1,
                0,
                0,
                ExpertResources::fused(
                    resource("gu1", DType::MQ4G256, &[8, 4]),
                    resource("dn1", DType::MQ4G256, &[4, 4]),
                )
                .unwrap(),
            )
            .unwrap(),
        ];
        let table = ExpertTable::new(records).unwrap();
        let cache = table.prepare_binding(0, 1, 0).unwrap();
        assert_eq!(cache.local_expert_ids(), &[1, 0]);
        assert_eq!(cache.local_slot(0), Some(1));
        assert_eq!(cache.local_slot(1), Some(0));
    }

    #[test]
    fn execution_contract_fingerprint_and_root_routed_predicate() {
        let rows = ["gate", "up", "down"]
            .into_iter()
            .map(|name| ContractCollectiveRow {
                name: name.into(),
                layer: 0,
                hint: ContractCollectiveHint::AllReduce {
                    kind: ContractAxis::Ep,
                },
            })
            .collect::<Vec<_>>();
        let contract = ExpertExecutionContract::new(
            "ffn",
            Some(0),
            "fp-v1",
            7,
            vec![3, 5],
            ContractParallelism::ExpertParallel,
            ContractAssignment::Stride,
            vec![0, 1, 0, 1],
            vec![0, 0, 1, 1],
            ROOT_ROUTED_EP_EXECUTION,
            rows,
        )
        .unwrap();
        let fingerprint = contract.fingerprint();
        assert!(fingerprint.contains("sealed-ep/v1"));
        assert!(fingerprint.contains(ROOT_ROUTED_EP_EXECUTION));
        assert!(fingerprint.contains("owners|0,1,0,1"));
        assert!(contract.is_root_routed_ep());
        // Static identity is deterministic per plan and shared across rank
        // adapters: rebuilding the same plan renders the same id, and both
        // rank bindings read it without re-rendering.
        let rebuilt = ExpertExecutionContract::new(
            "ffn",
            Some(0),
            "fp-v1",
            7,
            vec![3, 5],
            ContractParallelism::ExpertParallel,
            ContractAssignment::Stride,
            vec![0, 1, 0, 1],
            vec![0, 0, 1, 1],
            ROOT_ROUTED_EP_EXECUTION,
            ["gate", "up", "down"]
                .into_iter()
                .map(|name| ContractCollectiveRow {
                    name: name.into(),
                    layer: 0,
                    hint: ContractCollectiveHint::AllReduce {
                        kind: ContractAxis::Ep,
                    },
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(contract.contract_id(), rebuilt.contract_id());
        let table = ep_table(4, 2, DType::MQ4G256);
        let table = table.with_execution_contract(contract.clone()).unwrap();
        assert_eq!(table.execution_contract(), Some(&contract));
        let mut cache = table.prepare_binding(0, 2, 3).unwrap();
        let fixture = compact_fixture(&table, 0, 0x4_0000, DType::MQ4G256);
        bind_compact_ok(&table, &mut cache, &fixture, DType::MQ4G256, 3);
        let viewed = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        assert_eq!(viewed.execution_contract(), Some(&contract));
        assert_eq!(viewed.contract_id(), Some(contract.contract_id()));
        // Mismatched owner/slot maps are rejected at attach time.
        let bad = ExpertExecutionContract::new(
            "ffn",
            Some(0),
            "fp-v1",
            7,
            vec![3, 5],
            ContractParallelism::ExpertParallel,
            ContractAssignment::Stride,
            vec![1, 0, 1, 0],
            vec![0, 0, 1, 1],
            ROOT_ROUTED_EP_EXECUTION,
            Vec::new(),
        )
        .unwrap();
        assert!(!bad.is_root_routed_ep());
        assert!(table.with_execution_contract(bad).is_err());
        // A Single-style contract never authorizes the root-routed partial.
        let single = ExpertExecutionContract::new(
            "ffn",
            Some(0),
            "fp-v1",
            7,
            vec![3],
            ContractParallelism::Single,
            ContractAssignment::Stride,
            vec![0, 0],
            vec![0, 1],
            "indexed-single",
            Vec::new(),
        )
        .unwrap();
        assert!(!single.is_root_routed_ep());
    }

    #[test]
    fn decode_grammar_matrix_single_and_root_routed() {
        use crate::families::moe::MoeEpMode;
        // Single classic: residual, no partial, shared always runs.
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::None, false, false, false, 0, 1).unwrap(),
            (MoeContribution::Residual, MoeSharedContribution::None)
        );
        // Single deferred-combine experiment: same grammar, deferred.
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::None, false, false, true, 0, 1).unwrap(),
            (MoeContribution::Residual, MoeSharedContribution::None)
        );
        // Single malformed: a partial or skip_shared never seals.
        assert!(resolve_decode_grammar(MoeEpMode::None, true, false, false, 0, 1).is_err());
        assert!(resolve_decode_grammar(MoeEpMode::None, false, true, false, 0, 1).is_err());
        // Root-routed root: zeroed partial, shared folded in once.
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, false, false, 0, 2).unwrap(),
            (
                MoeContribution::ZeroedPartial,
                MoeSharedContribution::RootPartial
            )
        );
        // Root-routed non-root: zeroed partial, shared skipped.
        assert_eq!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, true, false, 1, 2).unwrap(),
            (MoeContribution::ZeroedPartial, MoeSharedContribution::None)
        );
        // Root-routed malformed: no partial, a deferred combine, a
        // rank/skip mismatch, or a rank outside the mesh never seals.
        assert!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, false, false, false, 0, 2)
                .is_err()
        );
        assert!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, false, true, 0, 2).is_err()
        );
        assert!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, true, false, 0, 2).is_err()
        );
        assert!(
            resolve_decode_grammar(MoeEpMode::RootRoutedPartial, true, false, false, 2, 2).is_err()
        );
    }

    fn dummy_weight<'a>(buf: &'a GpuTensor) -> crate::families::gemv::WeightRef<'a> {
        crate::families::gemv::WeightRef {
            buf,
            dtype: DType::F32,
            m: 1,
            k: 1,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }
    fn shaped_weight<'a>(
        buf: &'a GpuTensor,
        dtype: DType,
        m: usize,
        k: usize,
    ) -> crate::families::gemv::WeightRef<'a> {
        crate::families::gemv::WeightRef {
            buf,
            dtype,
            m,
            k,
            row_stride: k,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }

    /// Minimal Single decode params for the public-router rejection path.
    /// All fields beyond layer/k are placeholders; the router gate fires
    /// before `validate_decode` is reached.
    fn dummy_decode_params<'a>(
        dummy: &'a GpuTensor,
        routed: &'a dyn RoutedExpertWeights,
        gate_up_ptrs: &'a GpuTensor,
        down_ptrs: &'a GpuTensor,
        layer_idx: u16,
        k: usize,
        n_exp: usize,
        ep_mode: crate::families::moe::MoeEpMode,
    ) -> MoeParams<'a> {
        let wr = dummy_weight(dummy);
        MoeParams {
            dtypes: crate::families::moe::MoeDtypes {
                router: DType::MQ4G256,
                shared: Some(crate::families::moe::MoeSharedDtypes {
                    selector: DType::MQ4G256,
                    gate: DType::MQ4G256,
                    up: DType::MQ4G256,
                    down: DType::MQ4G256,
                }),
                experts_all_gate_up_mq4: true,
                routed_gate_up: DType::MQ4G256,
                routed_down: DType::MQ4G256,
                routed_has_mixed_experts: false,
                per_expert_gate_up: None,
                per_expert_down: None,
            },
            mq2_lloyd: None,
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: false,
                shared_after_combine: false,
            },
            route_policy: None,
            normalization: crate::families::moe::MoeNormalization::Provided,
            batch_size: 1,
            hidden: 4,
            mi: 4,
            k,
            n_exp,
            norm_topk_prob: false,
            selection_bias: None,
            x_rot_prerotated: true,
            defer_routed_combine: false,
            cpu_deferred_experts: false,
            ep_mode,
            layer_idx,
            x_norm: dummy,
            x_residual: dummy,
            routed_out: None,
            skip_shared: false,
            router: wr,
            shared: Some(crate::families::moe::MoeSharedDecode {
                weights: crate::families::moe::MoeSharedWeights {
                    selector: dummy_weight(dummy),
                    gate: dummy_weight(dummy),
                    up: dummy_weight(dummy),
                    down: dummy_weight(dummy),
                },
                intermediate: 4,
                scalar: dummy,
                gate_out: dummy,
                up_out: dummy,
            }),
            expert_gate_up_ptrs: gate_up_ptrs,
            expert_down_ptrs: down_ptrs,
            expert_ptrs_host: None,
            expert_down_awq_ptrs: None,
            expert_dtype_tags: None,
            routed_gate_up_k: 4,
            routed_down_m: 4,
            routed_down_k: 4,
            routed_experts: routed,
            router_logits: dummy,
            x_rot_local: dummy,
            gate_up_buf: dummy,
            ffn_hidden: dummy,
            ffn_out: dummy,
            gate_batch: dummy,
            up_batch: dummy,
            rot_batch: dummy,
            topk_indices: dummy,
            topk_weights: dummy,
            down_expanded: dummy,
            ep_row_gather: None,
        }
    }

    /// Root-routed contract matching [`ep_table`]'s stride owner/slot layout
    /// exactly, so [`ExpertTable::with_execution_contract`] admits it.
    fn root_routed_contract(layer: usize, n: usize, rank_count: usize) -> ExpertExecutionContract {
        let mut owned_so_far = vec![0usize; rank_count];
        let mut owners = Vec::with_capacity(n);
        let mut slots = Vec::with_capacity(n);
        for id in 0..n {
            let owner = id % rank_count;
            owners.push(owner);
            slots.push(owned_so_far[owner]);
            owned_so_far[owner] += 1;
        }
        ExpertExecutionContract::new(
            "ffn-ep",
            Some(layer),
            "fp-root-routed",
            7,
            vec![3, 5],
            ContractParallelism::ExpertParallel,
            ContractAssignment::Stride,
            owners,
            slots,
            ROOT_ROUTED_EP_EXECUTION,
            vec![ContractCollectiveRow {
                name: "moe".into(),
                layer,
                hint: ContractCollectiveHint::AllReduce {
                    kind: ContractAxis::Ep,
                },
            }],
        )
        .unwrap()
    }

    /// An `n`-expert stride table over `ranks` ranks sealed under an owner-routed
    /// (Flash-Next EP) contract over `devices` physical devices.
    fn owner_routed_table(
        n: usize,
        ranks: usize,
        devices: usize,
        hint: ContractCollectiveHint,
    ) -> ExpertTable {
        let table = ep_table(n, ranks, DType::MQ4G256);
        let contract = ExpertExecutionContract::new(
            "qwen4",
            Some(0),
            "fp",
            7,
            (0..devices as i32).collect(),
            ContractParallelism::ExpertParallel,
            ContractAssignment::Stride,
            table.experts().iter().map(|r| r.owner_rank()).collect(),
            table.experts().iter().map(|r| r.local_slot()).collect(),
            "owner-routed",
            vec![ContractCollectiveRow {
                name: "moe".into(),
                layer: 0,
                hint,
            }],
        )
        .unwrap();
        table.with_execution_contract(contract).unwrap()
    }

    /// An owner-routed rank (the Flash-Next EP route) runs the None-mode
    /// sealed call; a rank without that contract, outside the sealed mesh or
    /// owning no expert is refused before launch.
    #[test]
    fn owner_routed_ep_binding_admits_only_owning_ranks_of_its_contract() {
        let admit = |n: usize, ranks: usize, rank: usize, devices: usize, hint| {
            let table = owner_routed_table(n, ranks, devices, hint);
            let mut cache = table.prepare_binding(rank, ranks, 0).unwrap();
            let fixture = live_fixture(&table, 0x50_0000);
            bind_fixture(&table, &mut cache, &fixture);
            require_single_or_owner_routed(&BoundMoeExperts::from_cache(&table, &cache).unwrap())
                .map_err(|error| format!("{error:?}"))
        };
        let gather = ContractCollectiveHint::OwnerRowGather {
            kind: ContractAxis::Ep,
        };
        for rank in 0..4 {
            admit(8, 4, rank, 4, gather).unwrap();
        }
        let reduce = ContractCollectiveHint::AllReduce {
            kind: ContractAxis::Ep,
        };
        let error = admit(8, 2, 1, 2, reduce).unwrap_err();
        assert!(error.contains("not the owner-routed EP route"), "{error}");
        let error = admit(8, 2, 1, 3, gather).unwrap_err();
        assert!(error.contains("outside the sealed"), "{error}");
        // Three experts over four ranks: rank 3 owns nothing.
        admit(3, 4, 2, 4, gather).unwrap();
        let error = admit(3, 4, 3, 4, gather).unwrap_err();
        assert!(error.contains("owns no expert"), "{error}");
    }

    /// A tile exchange that only reports its owner identity (admission tests only).
    struct OwnerOnlyTileExchange<'a> {
        rank: usize,
        ids: &'a GpuTensor,
        n_experts: usize,
    }

    impl crate::families::moe::MoeTileExchange for OwnerOnlyTileExchange<'_> {
        fn owners(&self) -> (usize, &GpuTensor, usize) {
            (self.rank, self.ids, self.n_experts)
        }

        fn before_down(&self, _gpu: &mut Gpu) -> Result<(), String> {
            unreachable!("admission does not run stages")
        }

        fn host_barrier(&self, _what: u8, _epoch: u32) -> Result<(), String> {
            unreachable!("admission does not run stages")
        }

        fn exchange(
            &self,
            _gpu: &mut Gpu,
            _layer_idx: u16,
            _tile_ids: &GpuTensor,
            _y_down_grouped: &GpuTensor,
            _tiles: usize,
        ) -> Result<(), String> {
            unreachable!("admission does not run stages")
        }
    }

    /// Owner-routed admission through the public sealers: decode needs the EP row
    /// gather (each rank's view names the zero dummy for non-owned experts), and a
    /// prefill tile exchange must be this binding's rank over its expert count.
    #[test]
    fn owner_routed_seal_requires_row_gather_and_own_tile_exchange() {
        use crate::families::moe::{MoeEpMode, MoeRowGather, MoeTileExchangeParams};
        let gather_hint = ContractCollectiveHint::OwnerRowGather {
            kind: ContractAxis::Ep,
        };
        let table = owner_routed_table(4, 2, 2, gather_hint);
        let mut cache = table.prepare_binding(1, 2, 0).unwrap();
        let fixture = live_fixture(&table, 0x58_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");

        let decode = decode_scratch(0x59_0000);
        let decode_params = |gather: Option<&'static dyn MoeRowGather>| MoeParams {
            ep_row_gather: gather,
            ..ep_decode_params(
                &decode,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                2,
                4,
                MoeEpMode::None,
                None,
                false,
            )
        };
        let error = seal_decode(experts, &ctx, decode_params(None))
            .err()
            .expect("owner-routed decode without a row gather must refuse");
        assert!(
            format!("{error:?}").contains("requires the EP row gather"),
            "{error:?}"
        );
        static GATHER: NoopGather = NoopGather;
        seal_decode(experts, &ctx, decode_params(Some(&GATHER)))
            .expect("owner-routed decode with a row gather is admitted");

        let prefill = prefill_scratch(0x5A_0000);
        let seal_with_exchange = |rank: usize, n_experts: usize| {
            let exchange = OwnerOnlyTileExchange {
                rank,
                ids: &prefill.partial,
                n_experts,
            };
            let params = MoePrefillParams {
                ep_row_gather: Some(&GATHER),
                ep_tile_exchange: Some(MoeTileExchangeParams {
                    exchange: &exchange,
                    tile_ids_owned: &prefill.partial,
                }),
                ..ep_prefill_params(
                    &prefill,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    None,
                )
            };
            seal_prefill(experts, &ctx, params)
                .map(|_| ())
                .map_err(|error| format!("{error:?}"))
        };
        for (rank, n_experts) in [(0, 4), (1, 3)] {
            let error = seal_with_exchange(rank, n_experts).unwrap_err();
            assert!(error.contains("EP tile exchange of rank"), "{error}");
        }
        seal_with_exchange(1, 4).expect("this rank's own tile exchange is admitted");
    }

    /// `RoutedExpertWeights` mirroring one rank's compact live binding: owned
    /// globals resolve to the fixture's local tensor identities, non-owned
    /// globals to the shared zero dummies — the same pointers the compact
    /// bind proved, so [`validate_live_binding`] admits them.
    fn compact_routed(table: &ExpertTable, fixture: &CompactFixture, dtype: DType) -> FakeRouted {
        let experts = (0..table.n_experts())
            .map(|global| FakeExpert {
                gate_up: FakeWeight {
                    buf: live_tensor(fixture.gate_entries[global], 32, &[32], DType::Raw),
                    dtype,
                    m: 8,
                    k: 4,
                    row_stride: 0,
                },
                down: FakeWeight {
                    buf: live_tensor(fixture.down_entries[global], 16, &[16], DType::Raw),
                    dtype,
                    m: 4,
                    k: 4,
                    row_stride: 0,
                },
            })
            .collect();
        FakeRouted { experts }
    }

    fn f32_elems(base: usize, elems: usize) -> GpuTensor {
        live_tensor(base, elems * 4, &[elems], DType::F32)
    }
    fn f32_matrix(base: usize, rows: usize, cols: usize) -> GpuTensor {
        live_tensor(base, rows * cols * 4, &[rows, cols], DType::F32)
    }

    /// Sized decode scratch for hidden=4/mi=4/smi=4/k=8. Backing pointers are
    /// fake but capacities are exact, so `validate_decode` admits them.
    struct DecodeScratch {
        backing: GpuTensor,
        x_norm: GpuTensor,
        x_residual: GpuTensor,
        partial: GpuTensor,
        router_logits: GpuTensor,
        scalar_buf: GpuTensor,
        x_rot_local: GpuTensor,
        gate_up_buf: GpuTensor,
        gate_buf: GpuTensor,
        up_buf: GpuTensor,
        ffn_hidden: GpuTensor,
        ffn_out: GpuTensor,
        gate_batch: GpuTensor,
        up_batch: GpuTensor,
        rot_batch: GpuTensor,
        topk_indices: GpuTensor,
        topk_weights: GpuTensor,
        down_expanded: GpuTensor,
    }
    fn decode_scratch(base: usize) -> DecodeScratch {
        DecodeScratch {
            backing: f32_elems(base, 64),
            x_norm: f32_elems(base + 0x100, 4),
            x_residual: f32_elems(base + 0x200, 4),
            partial: f32_elems(base + 0x300, 4),
            router_logits: f32_elems(base + 0x400, 8),
            scalar_buf: f32_elems(base + 0x500, 1),
            x_rot_local: f32_elems(base + 0x600, 4),
            gate_up_buf: f32_elems(base + 0x700, 8),
            gate_buf: f32_elems(base + 0x800, 4),
            up_buf: f32_elems(base + 0x900, 4),
            ffn_hidden: f32_elems(base + 0xA00, 4),
            ffn_out: f32_elems(base + 0xB00, 4),
            gate_batch: f32_elems(base + 0xC00, 32),
            up_batch: f32_elems(base + 0xD00, 32),
            rot_batch: f32_elems(base + 0xE00, 32),
            topk_indices: f32_elems(base + 0xF00, 8),
            topk_weights: f32_elems(base + 0x1000, 8),
            down_expanded: f32_elems(base + 0x1100, 32),
        }
    }

    /// Full root-routed decode params over caller-borrowed scratch. The
    /// caller binds `routed`/`gate_up_ptrs`/`down_ptrs` to the same rank's
    /// compact fixtures so live validation admits them.
    #[allow(clippy::too_many_arguments)]
    fn ep_decode_params<'a>(
        s: &'a DecodeScratch,
        routed: &'a dyn RoutedExpertWeights,
        gate_up_ptrs: &'a GpuTensor,
        down_ptrs: &'a GpuTensor,
        layer_idx: u16,
        k: usize,
        n_exp: usize,
        ep_mode: crate::families::moe::MoeEpMode,
        partial: Option<&'a GpuTensor>,
        skip_shared: bool,
    ) -> MoeParams<'a> {
        MoeParams {
            dtypes: crate::families::moe::MoeDtypes {
                router: DType::MQ4G256,
                shared: Some(crate::families::moe::MoeSharedDtypes {
                    selector: DType::MQ4G256,
                    gate: DType::MQ4G256,
                    up: DType::MQ4G256,
                    down: DType::MQ4G256,
                }),
                experts_all_gate_up_mq4: true,
                routed_gate_up: DType::MQ4G256,
                routed_down: DType::MQ4G256,
                routed_has_mixed_experts: false,
                per_expert_gate_up: None,
                per_expert_down: None,
            },
            mq2_lloyd: None,
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: false,
                shared_after_combine: false,
            },
            route_policy: None,
            normalization: crate::families::moe::MoeNormalization::Provided,
            batch_size: 1,
            hidden: 4,
            mi: 4,
            shared: Some(crate::families::moe::MoeSharedDecode {
                weights: crate::families::moe::MoeSharedWeights {
                    selector: shaped_weight(&s.backing, DType::MQ4G256, 1, 4),
                    gate: shaped_weight(&s.backing, DType::MQ4G256, 4, 4),
                    up: shaped_weight(&s.backing, DType::MQ4G256, 4, 4),
                    down: shaped_weight(&s.backing, DType::MQ4G256, 4, 4),
                },
                intermediate: 4,
                scalar: &s.scalar_buf,
                gate_out: &s.gate_buf,
                up_out: &s.up_buf,
            }),
            k,
            n_exp,
            norm_topk_prob: false,
            selection_bias: None,
            x_rot_prerotated: true,
            defer_routed_combine: false,
            cpu_deferred_experts: false,
            ep_mode,
            layer_idx,
            x_norm: &s.x_norm,
            x_residual: &s.x_residual,
            routed_out: partial,
            skip_shared,
            router: shaped_weight(&s.backing, DType::MQ4G256, n_exp, 4),
            expert_gate_up_ptrs: gate_up_ptrs,
            expert_down_ptrs: down_ptrs,
            expert_ptrs_host: None,
            expert_down_awq_ptrs: None,
            expert_dtype_tags: None,
            routed_gate_up_k: 4,
            routed_down_m: 4,
            routed_down_k: 4,
            routed_experts: routed,
            router_logits: &s.router_logits,
            x_rot_local: &s.x_rot_local,
            gate_up_buf: &s.gate_up_buf,
            ffn_hidden: &s.ffn_hidden,
            ffn_out: &s.ffn_out,
            gate_batch: &s.gate_batch,
            up_batch: &s.up_batch,
            rot_batch: &s.rot_batch,
            topk_indices: &s.topk_indices,
            topk_weights: &s.topk_weights,
            down_expanded: &s.down_expanded,
            ep_row_gather: None,
        }
    }

    #[test]
    fn public_decode_rejects_precomputed_routed_contrib_bypass() {
        use crate::families::moe::MoeEpMode;
        let table = table(2, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x90_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1100");
        let dummy = GpuTensor::null_for_test();
        let params = dummy_decode_params(
            &dummy,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            0,
            8,
            2,
            MoeEpMode::None,
        );
        let _err = seal_decode_with_router(
            experts,
            &ctx,
            params,
            MoeRouterInput::PrecomputedSoftmaxTopK,
        )
        .err()
        .expect("public PrecomputedSoftmaxTopK must not seal");
    }

    #[test]
    #[cfg(feature = "deltanet")]
    fn sigmoid_decode_binds_without_shared_resources_and_rejects_ep_or_wrong_k() {
        use crate::families::moe::{MoeEpMode, MoeRecipe};
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x91_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let scratch = decode_scratch(0x92_0000);
        let params = |k, ep_mode| {
            let mut params = ep_decode_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                k,
                8,
                ep_mode,
                None,
                false,
            );
            params.recipe = MoeRecipe::SigmoidRoutedNoShared;
            params.shared = None;
            params.dtypes.shared = None;
            params
        };
        let call = seal_decode(experts, &ctx, params(8, MoeEpMode::None)).unwrap();
        assert_eq!(call.router_input(), MoeRouterInput::SigmoidTopK);
        assert_eq!(call.shared_contribution(), MoeSharedContribution::None);

        let error = seal_decode(experts, &ctx, params(7, MoeEpMode::None))
            .err()
            .expect("sigmoid k != 8 must fail");
        assert!(format!("{error:?}").contains("k=8"), "{error:?}");
        let error = seal_decode(experts, &ctx, params(8, MoeEpMode::RootRoutedPartial))
            .err()
            .expect("sigmoid EP must fail");
        assert!(
            format!("{error:?}").contains("expert-parallel"),
            "{error:?}"
        );
        let wrong_ctx = DispatchCtx::for_test_device("gfx1151", 1);
        let error = seal_decode(experts, &wrong_ctx, params(8, MoeEpMode::None))
            .err()
            .expect("otherwise-valid binding must reject a different dispatch device");
        assert!(format!("{error:?}").contains("context device"), "{error:?}");
    }

    #[test]
    #[cfg(feature = "deltanet")]
    fn biased_sigmoid_decode_admits_narrow_k_only_as_normalized_sigmoid() {
        use crate::families::moe::{MoeEpMode, MoeRecipe, MoeScores, MoeSelectionBias};
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x95_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let scratch = decode_scratch(0x96_0000);
        let bias = f32_elems(0x97_0000, 8);
        let short_bias = f32_elems(0x98_0000, 7);
        let biases = [&bias, &short_bias];
        let params = |k, which: Option<usize>| {
            let mut params = ep_decode_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                k,
                8,
                MoeEpMode::None,
                None,
                false,
            );
            params.recipe = MoeRecipe::SigmoidRoutedNoShared;
            params.shared = None;
            params.dtypes.shared = None;
            params.norm_topk_prob = true;
            params.selection_bias = which.map(|i| MoeSelectionBias {
                bias: biases[i],
                route_scale: 1.0,
                scores: MoeScores::Sigmoid,
            });
            params
        };
        let call = seal_decode(experts, &ctx, params(4, Some(0))).unwrap();
        assert_eq!(call.router_input(), MoeRouterInput::SigmoidTopK);

        // Without the bias the sigmoid route stays top-8 only.
        let error = seal_decode(experts, &ctx, params(4, None))
            .err()
            .expect("unbiased sigmoid k=4 must fail");
        assert!(format!("{error:?}").contains("k=8"), "{error:?}");
        // The bias-aware selector always normalizes.
        let mut unnormalized = params(4, Some(0));
        unnormalized.norm_topk_prob = false;
        let error = seal_decode(experts, &ctx, unnormalized)
            .err()
            .expect("unnormalized biased route must fail");
        assert!(format!("{error:?}").contains("norm_topk_prob"), "{error:?}");
        // The bias must cover every expert.
        let error = seal_decode(experts, &ctx, params(4, Some(1)))
            .err()
            .expect("short bias must fail");
        assert!(format!("{error:?}").contains("selection bias"), "{error:?}");
        // A selection bias belongs to the sigmoid recipe only.
        let mut softmax = ep_decode_params(
            &scratch,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            0,
            8,
            8,
            MoeEpMode::None,
            None,
            false,
        );
        softmax.selection_bias = Some(MoeSelectionBias {
            bias: &bias,
            route_scale: 1.0,
            scores: MoeScores::Sigmoid,
        });
        let error = seal_decode(experts, &ctx, softmax)
            .err()
            .expect("biased softmax route must fail");
        assert!(
            format!("{error:?}").contains("sigmoid routed recipe"),
            "{error:?}"
        );
    }

    #[test]
    #[cfg(feature = "deltanet")]
    fn biased_sigmoid_decode_admits_declared_lloyd_experts_at_any_width() {
        use crate::families::moe::{
            MoeEpMode, MoeMq2Lloyd, MoeRecipe, MoeScores, MoeSelectionBias,
        };
        let table = table(8, DType::MQ2G256Lloyd);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x99_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let scratch = decode_scratch(0x9a_0000);
        let bias = f32_elems(0x9b_0000, 8);
        let params = |k, declared: bool| {
            let mut params = ep_decode_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                k,
                8,
                MoeEpMode::None,
                None,
                false,
            );
            params.recipe = MoeRecipe::SigmoidRoutedNoShared;
            params.shared = None;
            params.dtypes.shared = None;
            params.dtypes.experts_all_gate_up_mq4 = false;
            params.dtypes.routed_gate_up = DType::MQ2G256Lloyd;
            params.dtypes.routed_down = DType::MQ2G256Lloyd;
            params.norm_topk_prob = true;
            params.selection_bias = Some(MoeSelectionBias {
                bias: &bias,
                route_scale: 1.0,
                scores: MoeScores::Sigmoid,
            });
            params.mq2_lloyd = declared.then_some(MoeMq2Lloyd {
                swiglu_limit: 7.0,
                uses_atomic_down: false,
                native: None,
                nonowned_gate_up_dummy: None,
            });
            params
        };
        // A declaration admits any width; undeclared Lloyd experts keep top-8.
        for k in [6, 8] {
            let call = seal_decode(experts, &ctx, params(k, true)).unwrap();
            assert_eq!(call.router_input(), MoeRouterInput::SigmoidTopK);
        }
        let error = seal_decode(experts, &ctx, params(4, false))
            .err()
            .expect("undeclared biased Lloyd k=4 must fail");
        assert!(format!("{error:?}").contains("runtime-width"), "{error:?}");
        let mut mixed = params(6, true);
        mixed.dtypes.routed_down = DType::MQ4G256;
        let error = seal_decode(experts, &ctx, mixed)
            .err()
            .expect("declared Lloyd with a non-Lloyd down must fail");
        assert!(
            format!("{error:?}").contains("mq2-lloyd-declaration"),
            "{error:?}"
        );
    }

    #[test]
    fn routed_softmax_decode_runs_declared_unrotated_lloyd_without_a_gate_side() {
        use crate::families::moe::{MoeEpMode, MoeMq2Lloyd, MoeRecipe};
        let table = table(8, DType::MQ2G256LloydU);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x9c_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let scratch = decode_scratch(0x9d_0000);
        let params = |declared: bool| {
            let mut params = ep_decode_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                8,
                8,
                MoeEpMode::None,
                None,
                false,
            );
            params.recipe = MoeRecipe::SoftmaxRoutedNoShared;
            params.shared = None;
            params.dtypes.shared = None;
            params.dtypes.experts_all_gate_up_mq4 = false;
            params.dtypes.routed_gate_up = DType::MQ2G256LloydU;
            params.dtypes.routed_down = DType::MQ2G256LloydU;
            params.mq2_lloyd = declared.then_some(MoeMq2Lloyd {
                swiglu_limit: 7.0,
                uses_atomic_down: false,
                native: None,
                nonowned_gate_up_dummy: None,
            });
            params
        };
        // The routed-only softmax router owns its projection and top-k; the
        // natural-basis experts take no input rotation, and a declared
        // (deterministic) Lloyd down folds through the expanded combine.
        let call = seal_decode(experts, &ctx, params(true)).unwrap();
        assert_eq!(call.router_input(), MoeRouterInput::SoftmaxTopK);
        assert_eq!(
            moe_program::lowered_stages(&call).unwrap(),
            [
                MoeStage::Normalize,
                MoeStage::RouterProjection,
                MoeStage::Route,
                MoeStage::GateUp,
                MoeStage::Activation,
                MoeStage::Down,
                MoeStage::MutationFence,
                MoeStage::Combine,
            ]
        );
        // Undeclared, the same experts keep the self-combining down.
        let call = seal_decode(experts, &ctx, params(false)).unwrap();
        assert!(!moe_program::lowered_stages(&call)
            .unwrap()
            .contains(&MoeStage::Combine));
        // A routed-only recipe binds no shared expert.
        let mut shared = params(true);
        shared.shared = ep_decode_params(
            &scratch,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            0,
            8,
            8,
            MoeEpMode::None,
            None,
            false,
        )
        .shared;
        assert!(shared.shared.is_some(), "the fixture binds a shared expert");
        let error = seal_decode(experts, &ctx, shared)
            .err()
            .expect("routed-only softmax with shared weights must fail");
        assert!(
            format!("{error:?}").contains("cannot bind shared"),
            "{error:?}"
        );
    }

    /// k_top=8/n_exp=8 grouped-prefill scratch over fake pointers (HIPF-274).
    /// `f16` picks the dtype of `x_rot_batch` and `rot_batch`.
    fn lloyd_prefill_scratch(base: usize, f16: bool) -> PrefillScratch {
        let (n, k, hidden, mi) = (2usize, 8usize, 4usize, 4usize);
        let slots = n * k;
        let m_total_max = checked_grouped_m_total_bound(slots, 8, GROUPED_BLOCK_M).unwrap();
        let basis = |ptr: usize, elems: usize| {
            if f16 {
                live_tensor(ptr, elems * 2, &[elems], DType::F16)
            } else {
                f32_elems(ptr, elems)
            }
        };
        PrefillScratch {
            router_logits: f32_matrix(base + 0x1100, n, 8),
            router_scores: f32_matrix(base + 0x1200, n, 8),
            shared_scalar: f32_elems(base + 0x1300, n),
            shared_gate: f32_elems(base + 0x1400, n * mi),
            shared_up: f32_elems(base + 0x1500, n * mi),
            shared_rotated: f32_elems(base + 0x1600, n * mi),
            route_slot: std::cell::Cell::new(None),
            topk_indices: f32_elems(base, slots),
            topk_weights: f32_elems(base + 0x100, slots),
            x_batch: f32_elems(base + 0x200, n * hidden),
            x_norm_batch: f32_elems(base + 0x300, n * hidden),
            x_rot_batch: basis(base + 0x400, n * hidden),
            gate_batch: f32_elems(base + 0x2000, slots * mi),
            up_batch: f32_elems(base + 0x2000, slots * mi),
            rot_batch: basis(base + 0x3000, slots * mi),
            down_expanded: f32_elems(base + 0x4000, slots * hidden),
            expert_token_counts: f32_elems(base + 0x900, 8),
            expert_offsets: f32_elems(base + 0xA00, 9),
            sorted_slot_index: f32_elems(base + 0x5000, m_total_max),
            expert_tile_ids: f32_elems(base + 0x6000, m_total_max / GROUPED_BLOCK_M * 4),
            inverse_perm: f32_elems(base + 0xD00, slots),
            y_gate_up_grouped: f32_elems(base + 0x10000, m_total_max * 8),
            y_down_grouped: f32_elems(base + 0x20000, m_total_max * 4),
            partial: f32_elems(base + 0x1000, n * hidden),
            m_total_max,
        }
    }

    /// Wide-row variant of `lloyd_prefill_scratch` (f32 basis) with a computed
    /// non-overlapping layout: the fixed offsets of the n=2 scratch overlap
    /// once the row-sized buffers grow past them. Used by the HIPF-1985 A4
    /// mutant case (n=17 standard rows, over the few-row Path 1 bound).
    fn lloyd_prefill_scratch_wide(base: usize, n: usize) -> PrefillScratch {
        let (k, hidden, mi) = (8usize, 4usize, 4usize);
        let slots = n * k;
        let m_total_max = checked_grouped_m_total_bound(slots, 8, GROUPED_BLOCK_M).unwrap();
        let mut off = base;
        let mut next = |elems: usize| {
            let p = off;
            off += elems * 4;
            p
        };
        let router_logits = f32_matrix(next(n * 8), n, 8);
        let router_scores = f32_matrix(next(n * 8), n, 8);
        let shared_scalar = f32_elems(next(n), n);
        let shared_gate = f32_elems(next(n * mi), n * mi);
        let shared_up = f32_elems(next(n * mi), n * mi);
        let shared_rotated = f32_elems(next(n * mi), n * mi);
        let topk_indices = f32_elems(next(slots), slots);
        let topk_weights = f32_elems(next(slots), slots);
        let x_batch = f32_elems(next(n * hidden), n * hidden);
        let x_norm_batch = f32_elems(next(n * hidden), n * hidden);
        let x_rot_batch = f32_elems(next(n * hidden), n * hidden);
        let gate_batch = f32_elems(next(slots * mi), slots * mi);
        let up_batch = f32_elems(next(slots * mi), slots * mi);
        let rot_batch = f32_elems(next(slots * mi), slots * mi);
        let down_expanded = f32_elems(next(slots * hidden), slots * hidden);
        let expert_token_counts = f32_elems(next(8), 8);
        let expert_offsets = f32_elems(next(9), 9);
        let sorted_slot_index = f32_elems(next(m_total_max), m_total_max);
        let expert_tile_ids = f32_elems(
            next(m_total_max / GROUPED_BLOCK_M * 4),
            m_total_max / GROUPED_BLOCK_M * 4,
        );
        let inverse_perm = f32_elems(next(slots), slots);
        let y_gate_up_grouped = f32_elems(next(m_total_max * 2 * mi), m_total_max * 2 * mi);
        let y_down_grouped = f32_elems(next(m_total_max * hidden), m_total_max * hidden);
        let partial = f32_elems(next(n * hidden), n * hidden);
        PrefillScratch {
            router_logits,
            router_scores,
            shared_scalar,
            shared_gate,
            shared_up,
            shared_rotated,
            route_slot: std::cell::Cell::new(None),
            topk_indices,
            topk_weights,
            x_batch,
            x_norm_batch,
            x_rot_batch,
            gate_batch,
            up_batch,
            rot_batch,
            down_expanded,
            expert_token_counts,
            expert_offsets,
            sorted_slot_index,
            expert_tile_ids,
            inverse_perm,
            y_gate_up_grouped,
            y_down_grouped,
            partial,
            m_total_max,
        }
    }

    /// Maple-shaped prefill (SoftmaxRoutedNoShared, F16 router, declared Lloyd).
    fn lloyd_prefill_params<'a>(
        s: &'a PrefillScratch,
        routed: &'a dyn RoutedExpertWeights,
        gate_up_ptrs: &'a GpuTensor,
        down_ptrs: &'a GpuTensor,
        expert: DType,
        lloyd: bool,
    ) -> MoePrefillParams<'a> {
        use crate::families::moe::{MoeDtypes, MoeMq2Lloyd, MoeNormalization, MoePrefillPrelude};
        let base = ep_prefill_params(s, routed, gate_up_ptrs, down_ptrs, None);
        MoePrefillParams {
            dtypes: MoeDtypes {
                router: DType::F16,
                shared: None,
                experts_all_gate_up_mq4: expert == DType::MQ4G256,
                routed_gate_up: expert,
                routed_down: expert,
                routed_has_mixed_experts: false,
                per_expert_gate_up: None,
                per_expert_down: None,
            },
            recipe: MoeRecipe::SoftmaxRoutedNoShared,
            prelude: MoePrefillPrelude {
                normalization: MoeNormalization::Provided,
                router: shaped_weight(&s.y_gate_up_grouped, DType::F16, 8, 4),
                router_logits: &s.router_logits,
                router_scores: &s.router_scores,
                norm_topk_prob: true,
                selection_bias: None,
                route: PrefillRouteMode::Replicated,
                shared: None,
                q8_router_policy: crate::families::moe::MoeQ8RouterPolicy::DispatcherEntry,
            },
            k_top: 8,
            n_exp: 8,
            m_total_max: s.m_total_max,
            mq2_lloyd: lloyd.then_some(MoeMq2Lloyd {
                swiglu_limit: 7.0,
                uses_atomic_down: false,
                native: None,
                nonowned_gate_up_dummy: None,
            }),
            ..base
        }
    }

    /// The declared MQ2-Lloyd prefill admits only the uniform qt51 grouped route
    /// with F16 basis and activation, and lowers the input basis before the
    /// router that reads it.
    #[test]
    fn declared_lloyd_prefill_admits_only_the_f16_grouped_route() {
        let table_u = table(8, DType::MQ2G256LloydU);
        let mut cache_u = table_u.prepare_binding(0, 1, 0).unwrap();
        let fixture_u = live_fixture(&table_u, 0xA1_0000);
        bind_fixture(&table_u, &mut cache_u, &fixture_u);
        let experts_u = BoundMoeExperts::from_cache(&table_u, &cache_u).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let f16 = lloyd_prefill_scratch(0xA2_0000, true);
        let f32s = lloyd_prefill_scratch(0xA4_0000, false);
        let params = |s| {
            lloyd_prefill_params(
                s,
                &fixture_u.routed,
                &fixture_u.gate_up_ptrs,
                &fixture_u.down_ptrs,
                DType::MQ2G256LloydU,
                true,
            )
        };
        let call = seal_prefill(experts_u, &ctx, params(&f16)).expect("the Maple shape seals");
        assert_eq!(call.router_input(), MoeRouterInput::SoftmaxTopK);
        let stages = moe_program::lowered_stages(&call).unwrap();
        let at = |stage: MoeStage| stages.iter().position(|s| *s == stage).unwrap();
        assert!(
            at(MoeStage::InputBasis) < at(MoeStage::RouterProjection),
            "{stages:?}"
        );
        assert!(at(MoeStage::Route) < at(MoeStage::Scatter), "{stages:?}");
        assert!(stages.contains(&MoeStage::Combine), "{stages:?}");

        let refused = |p: MoePrefillParams<'_>, experts, ctx: &DispatchCtx, why: &str| {
            let err = seal_prefill(experts, ctx, p).err();
            assert!(err.is_some(), "{why} must be refused");
        };
        // F32 basis or activation: the grouped entry would take its pointer-keyed cache.
        refused(
            params(&f32s),
            experts_u,
            &ctx,
            "an F32 x_rot_batch/rot_batch",
        );
        let mut x32 = lloyd_prefill_scratch(0xB2_0000, true);
        x32.x_rot_batch = f32_elems(0xB2_0400, 8);
        refused(params(&x32), experts_u, &ctx, "an F32 x_rot_batch");
        let mut r32 = lloyd_prefill_scratch(0xB4_0000, true);
        r32.rot_batch = f32_elems(0xB4_3000, 64);
        refused(params(&r32), experts_u, &ctx, "an F32 rot_batch");
        // No WMMA: no path 2, so nothing lowers the declared route.
        refused(
            params(&f16),
            experts_u,
            &DispatchCtx::for_test("gfx942"),
            "a non-WMMA arch",
        );
        refused(
            MoePrefillParams {
                cpu_deferred_experts: true,
                ..params(&f16)
            },
            experts_u,
            &ctx,
            "CPU-deferred experts",
        );
        // Rotated qt19 experts are not the unrotated grouped route.
        let table_r = table(8, DType::MQ2G256Lloyd);
        let mut cache_r = table_r.prepare_binding(0, 1, 0).unwrap();
        let fixture_r = live_fixture(&table_r, 0xA6_0000);
        bind_fixture(&table_r, &mut cache_r, &fixture_r);
        let experts_r = BoundMoeExperts::from_cache(&table_r, &cache_r).unwrap();
        refused(
            lloyd_prefill_params(
                &f16,
                &fixture_r.routed,
                &fixture_r.gate_up_ptrs,
                &fixture_r.down_ptrs,
                DType::MQ2G256Lloyd,
                true,
            ),
            experts_r,
            &ctx,
            "rotated qt19 experts",
        );
        // A routed-only recipe is k=8 only.
        refused(
            MoePrefillParams {
                k_top: 4,
                ..params(&f16)
            },
            experts_u,
            &ctx,
            "k_top=4",
        );
        // The softmax writes the scores out of place, before anything launches.
        let p = params(&f16);
        refused(
            MoePrefillParams {
                prelude: crate::families::moe::MoePrefillPrelude {
                    router_scores: p.prelude.router_logits,
                    ..p.prelude
                },
                ..p
            },
            experts_u,
            &ctx,
            "router scores aliasing the logits",
        );
    }

    /// The F16 router arm reads `x_rot_batch` as F16, which only the declared
    /// Lloyd input basis produces. Undeclared, the input basis is the experts'
    /// (F32, rotated) basis, so an F16 router must be refused rather than
    /// lowered (HIPF-274 B1).
    #[test]
    fn f16_prefill_router_needs_the_declared_f16_basis() {
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xA8_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let s = lloyd_prefill_scratch(0xA9_0000, false);
        let params = lloyd_prefill_params(
            &s,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            DType::MQ4G256,
            false,
        );
        assert_eq!(params.x_rot_batch.dtype, DType::F32);
        match seal_prefill(experts, &ctx, params) {
            Err(_) => {}
            Ok(call) => panic!(
                "sealed an F16 router over an F32 x_rot_batch; stages {:?}",
                moe_program::lowered_stages(&call)
            ),
        }
    }
    #[cfg(not(feature = "deltanet"))]
    #[test]
    fn sigmoid_decode_refuses_before_publication_without_deltanet() {
        use crate::families::moe::{MoeEpMode, MoeRecipe};
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x93_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let scratch = decode_scratch(0x94_0000);
        let mut params = ep_decode_params(
            &scratch,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            0,
            8,
            8,
            MoeEpMode::None,
            None,
            false,
        );
        params.recipe = MoeRecipe::SigmoidRoutedNoShared;
        params.shared = None;
        params.dtypes.shared = None;
        let error = seal_decode(experts, &ctx, params)
            .err()
            .expect("sigmoid recipe must not seal without deltanet");
        assert!(
            format!("{error:?}").contains("sigmoid-recipe-requires-deltanet"),
            "{error:?}"
        );
    }

    #[cfg(feature = "deltanet")]
    #[test]
    fn biased_sigmoid_prefill_admits_k4_and_refuses_bad_bias() {
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0x95_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let s = lloyd_prefill_scratch(0x96_0000, false);
        let bias_buf = f32_elems(0x97_0000, 8);
        let bias = crate::families::moe::MoeSelectionBias {
            bias: &bias_buf,
            route_scale: 1.0,
            scores: crate::families::moe::MoeScores::Sigmoid,
        };
        let mut base = lloyd_prefill_params(
            &s,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            DType::MQ4G256,
            false,
        );
        base.dtypes.router = DType::Q8_0;
        base.dtypes.experts_all_gate_up_mq4 = true;
        base.recipe = MoeRecipe::SigmoidRoutedNoShared;
        base.k_top = 4;
        base.prelude.router = shaped_weight(&s.y_gate_up_grouped, DType::Q8_0, 8, 4);
        base.prelude.router_scores = base.prelude.router_logits;
        base.prelude.selection_bias = Some(bias);

        let call = seal_prefill(experts, &ctx, base).expect("k_top=4 biased sigmoid prefill seals");
        assert_eq!(call.router_input(), MoeRouterInput::SigmoidTopK);
        match call.kernel_selection() {
            MoeKernelSelection::Prefill(sel) => {
                assert!(
                    !sel.resolution.use_path2,
                    "few-row (<=16) biased sigmoid MQ4 must use Path 1 indexed batched GEMV"
                );
            }
            _ => panic!("expected prefill selection"),
        }

        // Wide standard prefill (>16) keeps Path 2 grouped WMMA; SpeculativeVerify
        // up to 64 rows stays on Path 1 indexed batched GEMV.
        let mut wide = base;
        let wn = 32usize;
        let wslots = wn * 4;
        let wm_total = checked_grouped_m_total_bound(wslots, 8, GROUPED_BLOCK_M).unwrap();
        let xb_wide = f32_elems(0x98_0000, wn * 4);
        let xn_wide = f32_elems(0x98_1000, wn * 4);
        let xr_wide = f32_elems(0x98_2000, wn * 4);
        let rl_wide = f32_matrix(0x99_0000, wn, 8);
        let ti_wide = f32_elems(0x99_1000, wslots);
        let tw_wide = f32_elems(0x99_2000, wslots);
        let gb_wide = f32_elems(0x99_3000, wslots * 4);
        let ub_wide = f32_elems(0x99_4000, wslots * 4);
        let rb_wide = f32_elems(0x99_5000, wslots * 4);
        let de_wide = f32_elems(0x99_6000, wslots * 4);
        let ip_wide = f32_elems(0x99_7000, wslots);
        let ssi_wide = f32_elems(0x99_8000, wm_total);
        let etid_wide = f32_elems(0x99_9000, wm_total / GROUPED_BLOCK_M * 4);
        let ygu_wide = f32_elems(0x9A_0000, wm_total * 8);
        let ydn_wide = f32_elems(0x9B_0000, wm_total * 4);
        wide.batch_size = wn;
        wide.m_total_max = wm_total;
        wide.x_batch = &xb_wide;
        wide.x_norm_batch = &xn_wide;
        wide.x_rot_batch = &xr_wide;
        wide.prelude.router_logits = &rl_wide;
        wide.prelude.router_scores = &rl_wide;
        wide.topk_indices = &ti_wide;
        wide.topk_weights = &tw_wide;
        wide.gate_batch = &gb_wide;
        wide.up_batch = &ub_wide;
        wide.rot_batch = &rb_wide;
        wide.down_expanded = &de_wide;
        wide.inverse_perm = &ip_wide;
        wide.sorted_slot_index = &ssi_wide;
        wide.expert_tile_ids = &etid_wide;
        wide.y_gate_up_grouped = &ygu_wide;
        wide.y_down_grouped = &ydn_wide;
        let wide_call =
            seal_prefill(experts, &ctx, wide).expect("wide biased sigmoid prefill seals");
        match wide_call.kernel_selection() {
            MoeKernelSelection::Prefill(sel) => {
                assert!(
                    sel.resolution.use_path2,
                    "wide (>16) standard biased sigmoid MQ4 prefill must keep Path 2 grouped WMMA"
                );
            }
            _ => panic!("expected prefill selection"),
        }
        let verify_ctx = DispatchCtx::for_test("gfx1151")
            .with_workload(crate::context::DispatchWorkload::SpeculativeVerify);
        let verify_call = seal_prefill(experts, &verify_ctx, wide)
            .expect("biased sigmoid speculative verify seals");
        match verify_call.kernel_selection() {
            MoeKernelSelection::Prefill(sel) => {
                assert!(
                    !sel.resolution.use_path2,
                    "biased sigmoid MQ4 speculative verify (<=64) must stay on Path 1"
                );
            }
            _ => panic!("expected prefill selection"),
        }

        let mut no_norm = base;
        no_norm.prelude.norm_topk_prob = false;
        assert!(
            seal_prefill(experts, &ctx, no_norm).is_err(),
            "norm_topk_prob=false must be refused"
        );

        let mut wrong_recipe = base;
        wrong_recipe.recipe = MoeRecipe::SoftmaxRoutedNoShared;
        wrong_recipe.prelude.router_scores = &s.router_scores;
        assert!(
            seal_prefill(experts, &ctx, wrong_recipe).is_err(),
            "selection_bias on softmax must be refused"
        );

        let mut precomputed = base;
        precomputed.prelude.selection_bias = Some(crate::families::moe::MoeSelectionBias {
            scores: crate::families::moe::MoeScores::Precomputed,
            ..bias
        });
        assert!(
            seal_prefill(experts, &ctx, precomputed).is_err(),
            "biased prefill requires MoeScores::Sigmoid"
        );

        // k_top=0 is refused by the generic route-width check before the biased branch.
        let mut bad_k0 = base;
        bad_k0.k_top = 0;
        assert!(
            seal_prefill(experts, &ctx, bad_k0).is_err(),
            "biased sigmoid prefill k_top=0 must be refused"
        );

        // k_top=9 with n_exp=16 passes generic k_top <= n_exp so the biased 1..=8 cap fires (kills M9).
        let k9_table = self::table(16, DType::MQ4G256);
        let mut k9_cache = k9_table.prepare_binding(0, 1, 0).unwrap();
        let k9_fixture = live_fixture(&k9_table, 0x9B_4000);
        bind_fixture(&k9_table, &mut k9_cache, &k9_fixture);
        let k9_experts = BoundMoeExperts::from_cache(&k9_table, &k9_cache).unwrap();
        let k9_bias_buf = f32_elems(0x9B_6000, 16);
        let k9_rl = f32_matrix(0x9B_7000, base.batch_size, 16);
        let k9_router = shaped_weight(&k9_rl, DType::Q8_0, 16, 4);
        let k9_slots = base.batch_size * (crate::families::moe::MOE_BIASED_SIGMOID_MAX_K + 1);
        let k9_m_total = checked_grouped_m_total_bound(k9_slots, 16, GROUPED_BLOCK_M).unwrap();
        let k9_ti = f32_elems(0x9B_8000, k9_slots);
        let k9_tw = f32_elems(0x9B_8400, k9_slots);
        let k9_gb = f32_elems(0x9B_8800, k9_slots * 4);
        let k9_ub = f32_elems(0x9B_8C00, k9_slots * 4);
        let k9_rb = f32_elems(0x9B_9000, k9_slots * 4);
        let k9_de = f32_elems(0x9B_9400, k9_slots * 4);
        let k9_ip = f32_elems(0x9B_9800, k9_slots);
        let k9_counts = f32_elems(0x9B_9C00, 16);
        let k9_offsets = f32_elems(0x9B_A000, 17);
        let k9_ssi = f32_elems(0x9B_A400, k9_m_total);
        let k9_etid = f32_elems(0x9B_A800, k9_m_total / GROUPED_BLOCK_M * 4);
        let k9_ygu = f32_elems(0x9B_B000, k9_m_total * 8);
        let k9_ydn = f32_elems(0x9B_C000, k9_m_total * 4);
        let mut bad_k9 = base;
        bad_k9.n_exp = 16;
        bad_k9.k_top = crate::families::moe::MOE_BIASED_SIGMOID_MAX_K + 1;
        bad_k9.m_total_max = k9_m_total;
        bad_k9.routed_experts = &k9_fixture.routed;
        bad_k9.expert_gate_up_ptrs = &k9_fixture.gate_up_ptrs;
        bad_k9.expert_down_ptrs = &k9_fixture.down_ptrs;
        bad_k9.prelude.router = k9_router;
        bad_k9.prelude.router_logits = &k9_rl;
        bad_k9.prelude.router_scores = &k9_rl;
        bad_k9.prelude.selection_bias = Some(crate::families::moe::MoeSelectionBias {
            bias: &k9_bias_buf,
            route_scale: 1.0,
            scores: crate::families::moe::MoeScores::Sigmoid,
        });
        bad_k9.topk_indices = &k9_ti;
        bad_k9.topk_weights = &k9_tw;
        bad_k9.gate_batch = &k9_gb;
        bad_k9.up_batch = &k9_ub;
        bad_k9.rot_batch = &k9_rb;
        bad_k9.down_expanded = &k9_de;
        bad_k9.inverse_perm = &k9_ip;
        bad_k9.expert_token_counts = &k9_counts;
        bad_k9.expert_offsets = &k9_offsets;
        bad_k9.sorted_slot_index = &k9_ssi;
        bad_k9.expert_tile_ids = &k9_etid;
        bad_k9.y_gate_up_grouped = &k9_ygu;
        bad_k9.y_down_grouped = &k9_ydn;
        let k9_err = format!(
            "{:?}",
            seal_prefill(k9_experts, &ctx, bad_k9)
                .err()
                .expect("biased sigmoid prefill k_top>8 must be refused")
        );
        assert!(
            k9_err.contains("biased sigmoid MoE prefill requires k_top in 1..="),
            "expected biased k_top cap error, got: {k9_err}"
        );

        let mut no_bias_k4 = base;
        no_bias_k4.prelude.selection_bias = None;
        assert!(
            seal_prefill(experts, &ctx, no_bias_k4).is_err(),
            "unbiased routed-only k_top=4 must remain refused"
        );

        // n_exp > 256 with sized grouped scratch passes validate_grouped_m_total_max so
        // the biased n_exp <= 256 guard fires (kills M10).
        let big_table = self::table(257, DType::MQ4G256);
        let mut big_cache = big_table.prepare_binding(0, 1, 0).unwrap();
        let big_fixture = live_fixture(&big_table, 0x9C_0000);
        bind_fixture(&big_table, &mut big_cache, &big_fixture);
        let big_experts = BoundMoeExperts::from_cache(&big_table, &big_cache).unwrap();
        let big_bias_buf = f32_elems(0x9D_0000, 257);
        let big_rl = f32_matrix(0x9D_2000, base.batch_size, 257);
        let big_router = shaped_weight(&big_rl, DType::Q8_0, 257, 4);
        let big_m_total =
            checked_grouped_m_total_bound(base.batch_size * base.k_top, 257, GROUPED_BLOCK_M)
                .unwrap();
        let big_counts = f32_elems(0x9D_4000, 257);
        let big_offsets = f32_elems(0x9D_5000, 258);
        let big_ssi = f32_elems(0x9D_6000, big_m_total);
        let big_etid = f32_elems(0x9D_A000, big_m_total / GROUPED_BLOCK_M * 4);
        let big_ygu = f32_elems(0x9E_0000, big_m_total * 8);
        let big_ydn = f32_elems(0xA0_0000, big_m_total * 4);
        let mut big_nexp = base;
        big_nexp.n_exp = 257;
        big_nexp.m_total_max = big_m_total;
        big_nexp.routed_experts = &big_fixture.routed;
        big_nexp.expert_gate_up_ptrs = &big_fixture.gate_up_ptrs;
        big_nexp.expert_down_ptrs = &big_fixture.down_ptrs;
        big_nexp.prelude.router = big_router;
        big_nexp.prelude.router_logits = &big_rl;
        big_nexp.prelude.router_scores = &big_rl;
        big_nexp.prelude.selection_bias = Some(crate::families::moe::MoeSelectionBias {
            bias: &big_bias_buf,
            route_scale: 1.0,
            scores: crate::families::moe::MoeScores::Sigmoid,
        });
        big_nexp.expert_token_counts = &big_counts;
        big_nexp.expert_offsets = &big_offsets;
        big_nexp.sorted_slot_index = &big_ssi;
        big_nexp.expert_tile_ids = &big_etid;
        big_nexp.y_gate_up_grouped = &big_ygu;
        big_nexp.y_down_grouped = &big_ydn;
        let big_err = format!(
            "{:?}",
            seal_prefill(big_experts, &ctx, big_nexp)
                .err()
                .expect("biased sigmoid prefill n_exp>256 must be refused")
        );
        assert!(
            big_err.contains("biased sigmoid MoE prefill requires n_exp <= 256"),
            "expected biased n_exp cap error, got: {big_err}"
        );
    }

    // HIPF-1946 killer: the RowsExact policy moves the unbiased few-row
    // sigmoid epoch to Path 1; DispatcherEntry keeps it on Path 2; the
    // RowsExact validation refuses a non-Q8 router, a non-sigmoid recipe and
    // a score buffer distinct from the logits (typed refusals, HIPF-1946 N1
    // and S2).
    #[cfg(feature = "deltanet")]
    #[test]
    fn rows_exact_policy_keeps_unbiased_sigmoid_few_row_on_path1() {
        use crate::families::moe::MoeQ8RouterPolicy;
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xB5_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let s = lloyd_prefill_scratch(0xB6_0000, false);
        let mut base = lloyd_prefill_params(
            &s,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            DType::MQ4G256,
            false,
        );
        base.dtypes.router = DType::Q8_0;
        base.dtypes.experts_all_gate_up_mq4 = true;
        base.recipe = MoeRecipe::SigmoidRoutedNoShared;
        base.prelude.router = shaped_weight(&s.y_gate_up_grouped, DType::Q8_0, 8, 4);
        base.prelude.router_scores = base.prelude.router_logits;
        let use_path2 = |p| match seal_prefill(experts, &ctx, p)
            .expect("unbiased sigmoid prefill seals")
            .kernel_selection()
        {
            MoeKernelSelection::Prefill(sel) => sel.resolution.use_path2,
            _ => panic!("expected prefill selection"),
        };
        assert!(use_path2(base), "unbiased DispatcherEntry keeps Path 2");
        let mut rx = base;
        rx.prelude.q8_router_policy = MoeQ8RouterPolicy::RowsExact;
        assert!(
            !use_path2(rx),
            "RowsExact keeps the few-row epoch on Path 1"
        );

        let mut bad_dtype = rx;
        bad_dtype.dtypes.router = DType::F32;
        bad_dtype.prelude.router = shaped_weight(&s.y_gate_up_grouped, DType::F32, 8, 4);
        let e = format!("{:?}", seal_prefill(experts, &ctx, bad_dtype).err());
        assert!(e.contains("rows-exact-router-q8-only"), "{e}");

        let mut bad_recipe = rx;
        bad_recipe.recipe = MoeRecipe::SoftmaxRoutedNoShared;
        bad_recipe.prelude.router_scores = &s.router_scores;
        let e = format!("{:?}", seal_prefill(experts, &ctx, bad_recipe).err());
        assert!(e.contains("rows-exact-router-sigmoid-only"), "{e}");

        // HIPF-1946 S2: a score buffer distinct from the logits refuses.
        let mut bad_alias = rx;
        bad_alias.prelude.router_scores = &s.router_scores;
        let e = format!("{:?}", seal_prefill(experts, &ctx, bad_alias).err());
        assert!(e.contains("rows-exact-router-scores-alias"), "{e}");
    }

    // HIPF-1985 killer: outside the proven scope (gfx1151 + uniform MQ4G256
    // gate/up and down) RowsExact selects the same expert path as
    // DispatcherEntry; it never forces Path 1.
    #[cfg(feature = "deltanet")]
    #[test]
    fn rows_exact_policy_keeps_dispatcher_path_outside_gfx1151_mq4g256() {
        use crate::families::moe::MoeQ8RouterPolicy;
        let split = |gu: DType, dn: DType| {
            ExpertTable::new(
                (0..8)
                    .map(|id| {
                        ExpertMetadata::new(
                            id,
                            0,
                            id,
                            ExpertResources::fused(
                                resource(&format!("gate_up_{id}"), gu, &[8, 4]),
                                resource(&format!("down_{id}"), dn, &[4, 4]),
                            )
                            .unwrap(),
                        )
                        .unwrap()
                    })
                    .collect(),
            )
            .unwrap()
        };
        let cases = [
            ("gfx1100", DType::MQ4G256, DType::MQ4G256),
            ("gfx1201", DType::MQ4G256, DType::MQ4G256),
            ("gfx1151", DType::MQ4G256V2, DType::MQ4G256),
            ("gfx1151", DType::MQ4G256, DType::MQ4G256V2),
            ("gfx1151", DType::MQ4G256V2, DType::MQ4G256V2),
        ];
        // gfx906 is not listed: DispatcherEntry already takes Path 1 there.
        let mut path2_seen = [false; 5];
        for (i, (arch, gu, dn)) in cases.into_iter().enumerate() {
            let table = split(gu, dn);
            let mut cache = table.prepare_binding(0, 1, 0).unwrap();
            let fixture = live_fixture(&table, 0xC5_0000);
            bind_fixture(&table, &mut cache, &fixture);
            let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
            let ctx = DispatchCtx::for_test(arch);
            let s = lloyd_prefill_scratch(0xC6_0000, false);
            let mut base = lloyd_prefill_params(
                &s,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                gu,
                false,
            );
            base.dtypes.routed_down = dn;
            base.dtypes.router = DType::Q8_0;
            base.recipe = MoeRecipe::SigmoidRoutedNoShared;
            base.prelude.router = shaped_weight(&s.y_gate_up_grouped, DType::Q8_0, 8, 4);
            base.prelude.router_scores = base.prelude.router_logits;
            let use_path2 = |p| match seal_prefill(experts, &ctx, p) {
                Ok(sealed) => match sealed.kernel_selection() {
                    MoeKernelSelection::Prefill(sel) => Some(sel.resolution.use_path2),
                    _ => panic!("expected prefill selection"),
                },
                Err(e) => panic!("{arch} {gu:?}/{dn:?}: {e:?}"),
            };
            let entry = use_path2(base);
            let mut rx = base;
            rx.prelude.q8_router_policy = MoeQ8RouterPolicy::RowsExact;
            assert_eq!(use_path2(rx), entry, "{arch} {gu:?}/{dn:?}");
            path2_seen[i] = entry == Some(true);
        }
        // Each case must have Path 2 under DispatcherEntry, else the
        // equality above cannot see a forced Path 1.
        assert_eq!(path2_seen, [true; 5], "{path2_seen:?}");

        // HIPF-1985 mutant A4 (drop `keep_path1` from the RowsExact arm): at
        // n=17 standard rows the few-row bound is over, so RowsExact must keep
        // the DispatcherEntry path (Path 2), not force Path 1.
        {
            let table = split(DType::MQ4G256, DType::MQ4G256);
            let mut cache = table.prepare_binding(0, 1, 0).unwrap();
            let fixture = live_fixture(&table, 0xC7_0000);
            bind_fixture(&table, &mut cache, &fixture);
            let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
            let ctx = DispatchCtx::for_test("gfx1151");
            let s = lloyd_prefill_scratch_wide(0xC8_0000, 17);
            let mut base = lloyd_prefill_params(
                &s,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                DType::MQ4G256,
                false,
            );
            base.batch_size = 17;
            base.dtypes.router = DType::Q8_0;
            base.recipe = MoeRecipe::SigmoidRoutedNoShared;
            base.prelude.router = shaped_weight(&s.y_gate_up_grouped, DType::Q8_0, 8, 4);
            base.prelude.router_scores = base.prelude.router_logits;
            let use_path2 = |p| match seal_prefill(experts, &ctx, p) {
                Ok(sealed) => match sealed.kernel_selection() {
                    MoeKernelSelection::Prefill(sel) => Some(sel.resolution.use_path2),
                    _ => panic!("expected prefill selection"),
                },
                Err(e) => panic!("n=17 standard: {e:?}"),
            };
            let entry = use_path2(base);
            let mut rx = base;
            rx.prelude.q8_router_policy = MoeQ8RouterPolicy::RowsExact;
            assert_eq!(use_path2(rx), entry, "n=17 standard rows");
            assert_eq!(entry, Some(true), "DispatcherEntry keeps Path 2 at n=17");
        }
    }

    // HIPF-1999 S1: the RowsExact per-row top-k loop takes its row views from
    // `rows_exact_topk_row_views`, which steps by 4 bytes per element whatever
    // the declared dtype. `validate_prefill` sizes the top-k indices in bytes
    // (4 per id), so a `DType::Raw` index tensor (the Qwen4 convention) seals;
    // the old `sub_offset` views stepped by `dtype.size()` = 1 byte on Raw and
    // overlapped the rows, writing wrong expert ids with no error.
    #[cfg(feature = "deltanet")]
    #[test]
    fn rows_exact_topk_row_views_step_by_four_bytes_whatever_the_dtype() {
        use crate::families::moe::MoeQ8RouterPolicy;
        // Killer K6: n_exp != k_top, so a scores stride of k_top is visible.
        let (n_exp, k_top) = (16usize, 8usize);
        for (name, dtype) in [("Raw", DType::Raw), ("F32", DType::F32)] {
            let idx = live_tensor(0xD0_0000, 2 * k_top * 4, &[2 * k_top], dtype);
            let scores = f32_elems(0xD1_0000, 2 * n_exp);
            let weights = f32_elems(0xD2_0000, 2 * k_top);
            let (s_row, i_row, w_row) =
                rows_exact_topk_row_views(&scores, &idx, &weights, 1, n_exp, k_top);
            assert_eq!(
                s_row.buf.as_ptr() as usize - 0xD1_0000,
                n_exp * 4,
                "{name}: scores row 1 must start at byte {}",
                n_exp * 4
            );
            assert_eq!(
                i_row.buf.as_ptr() as usize - 0xD0_0000,
                k_top * 4,
                "{name}: indices row 1 must start at byte {}",
                k_top * 4
            );
            assert_eq!(
                w_row.buf.as_ptr() as usize - 0xD2_0000,
                k_top * 4,
                "{name}: weights row 1 must start at byte {}",
                k_top * 4
            );
        }
        // The hazard the fix removes: `sub_offset` steps by `dtype.size()`,
        // so on a Raw index tensor row 1 lands at byte 8, inside row 0.
        let raw = live_tensor(0xD0_0000, 2 * k_top * 4, &[2 * k_top * 4], DType::Raw);
        assert_eq!(
            raw.sub_offset(k_top, k_top).buf.as_ptr() as usize - 0xD0_0000,
            k_top,
            "sub_offset on Raw steps by one byte per element"
        );

        // The validation is unchanged: a Raw index tensor of the right byte
        // count still seals with RowsExact; the fix is in the row views.
        let table = table(8, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xB5_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1151");
        let s = lloyd_prefill_scratch(0xB6_0000, false);
        let mut rx = lloyd_prefill_params(
            &s,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            DType::MQ4G256,
            false,
        );
        rx.dtypes.router = DType::Q8_0;
        rx.recipe = MoeRecipe::SigmoidRoutedNoShared;
        rx.prelude.router = shaped_weight(&s.y_gate_up_grouped, DType::Q8_0, 8, 4);
        rx.prelude.router_scores = rx.prelude.router_logits;
        rx.prelude.q8_router_policy = MoeQ8RouterPolicy::RowsExact;
        rx.topk_indices = &raw;
        assert!(
            seal_prefill(experts, &ctx, rx).is_ok(),
            "Raw top-k indices seal"
        );
    }
    /// Rank-0/root fixtures for the routed-contrib tests: plan-bound table
    /// of 8 experts over 2 ranks at layer 3 with a bound compact cache,
    /// identity-matched routed weights, and sized decode scratch.
    struct RootFixtures {
        table: ExpertTable,
        cache0: ExpertBindingCache,
        fix0: CompactFixture,
        s0: DecodeScratch,
    }

    /// Rank-1/non-root fixtures sharing the same plan-bound table.
    struct NonRootFixtures {
        cache1: ExpertBindingCache,
        fix1: CompactFixture,
        s1: DecodeScratch,
    }

    fn root_fixtures() -> RootFixtures {
        let dtype = DType::MQ4G256;
        let table = ep_table(8, 2, dtype);
        let table = table
            .with_execution_contract(root_routed_contract(3, 8, 2))
            .unwrap();
        let mut cache0 = table.prepare_binding(0, 2, 3).unwrap();
        let fix0 = compact_fixture(&table, 0, 0xA0_0000, dtype);
        bind_compact_ok(&table, &mut cache0, &fix0, dtype, 3);
        RootFixtures {
            table,
            cache0,
            fix0,
            s0: decode_scratch(0xB0_0000),
        }
    }

    fn nonroot_fixtures(table: &ExpertTable) -> NonRootFixtures {
        let dtype = DType::MQ4G256;
        let mut cache1 = table.prepare_binding(1, 2, 5).unwrap();
        let fix1 = compact_fixture(table, 1, 0xC0_0000, dtype);
        bind_compact_ok(table, &mut cache1, &fix1, dtype, 5);
        NonRootFixtures {
            cache1,
            fix1,
            s1: decode_scratch(0xD0_0000),
        }
    }

    #[test]
    fn routed_contrib_seal_binds_proof_to_nonroot_call() {
        let root_fx = root_fixtures();
        let nonroot_fx = nonroot_fixtures(&root_fx.table);
        let ctx_root = DispatchCtx::for_test_device("gfx1200", 3);
        let ctx_nonroot = DispatchCtx::for_test_device("gfx1200", 5);
        // Root seals the full routing call: zeroed partial, shared once.
        let root = BoundMoeExperts::from_cache(&root_fx.table, &root_fx.cache0).unwrap();
        let routed0 = compact_routed(&root_fx.table, &root_fx.fix0, DType::MQ4G256);
        let root_params = ep_decode_params(
            &root_fx.s0,
            &routed0,
            &root_fx.fix0.gate_up_ptrs,
            &root_fx.fix0.down_ptrs,
            3,
            8,
            8,
            crate::families::moe::MoeEpMode::RootRoutedPartial,
            Some(&root_fx.s0.partial),
            false,
        );
        let root_call = seal_decode(root, &ctx_root, root_params).unwrap();
        assert_eq!(root_call.contribution(), MoeContribution::ZeroedPartial);
        assert_eq!(
            root_call.shared_contribution(),
            MoeSharedContribution::RootPartial
        );
        let proof = root_call.ep_route_producer_proof().unwrap();
        // Non-root seals the routed contrib against the proof: zeroed
        // partial, shared skipped (the root already folded it once).
        let non_root = BoundMoeExperts::from_cache(&root_fx.table, &nonroot_fx.cache1).unwrap();
        let routed1 = compact_routed(&root_fx.table, &nonroot_fx.fix1, DType::MQ4G256);
        let contrib_params = ep_decode_params(
            &nonroot_fx.s1,
            &routed1,
            &nonroot_fx.fix1.gate_up_ptrs,
            &nonroot_fx.fix1.down_ptrs,
            3,
            8,
            8,
            crate::families::moe::MoeEpMode::RootRoutedPartial,
            Some(&nonroot_fx.s1.partial),
            true,
        );
        let contrib =
            seal_ep_routed_contrib(non_root, &ctx_nonroot, contrib_params, &proof).unwrap();
        assert_eq!(contrib.contribution(), MoeContribution::ZeroedPartial);
        assert_eq!(contrib.shared_contribution(), MoeSharedContribution::None);
    }

    #[test]
    fn routed_contrib_rejects_role_layer_contract_and_shape_mismatch() {
        let root_fx = root_fixtures();
        let nonroot_fx = nonroot_fixtures(&root_fx.table);
        let ctx_root = DispatchCtx::for_test_device("gfx1200", 3);
        let ctx_nonroot = DispatchCtx::for_test_device("gfx1200", 5);
        let root = BoundMoeExperts::from_cache(&root_fx.table, &root_fx.cache0).unwrap();
        let routed0 = compact_routed(&root_fx.table, &root_fx.fix0, DType::MQ4G256);
        let s0 = &root_fx.s0;
        let root_call = seal_decode(
            root,
            &ctx_root,
            ep_decode_params(
                s0,
                &routed0,
                &root_fx.fix0.gate_up_ptrs,
                &root_fx.fix0.down_ptrs,
                3,
                8,
                8,
                crate::families::moe::MoeEpMode::RootRoutedPartial,
                Some(&s0.partial),
                false,
            ),
        )
        .unwrap();
        let proof = root_call.ep_route_producer_proof().unwrap();
        let non_root = BoundMoeExperts::from_cache(&root_fx.table, &nonroot_fx.cache1).unwrap();
        let routed1 = compact_routed(&root_fx.table, &nonroot_fx.fix1, DType::MQ4G256);
        let s1 = &nonroot_fx.s1;
        let params = |layer: u16, k: usize, n_exp: usize| {
            ep_decode_params(
                s1,
                &routed1,
                &nonroot_fx.fix1.gate_up_ptrs,
                &nonroot_fx.fix1.down_ptrs,
                layer,
                k,
                n_exp,
                crate::families::moe::MoeEpMode::RootRoutedPartial,
                Some(&s1.partial),
                true,
            )
        };
        // Contrib on the root rank never seals.
        let err = seal_ep_routed_contrib(root, &ctx_root, params(3, 8, 8), &proof)
            .err()
            .expect("root-rank contrib must not seal");
        assert!(format!("{err:?}").contains("non-root"), "{err:?}");
        // params.layer_idx disagreeing with the proof/contract layer.
        let err = seal_ep_routed_contrib(non_root, &ctx_nonroot, params(7, 8, 8), &proof)
            .err()
            .expect("layer mismatch must not seal");
        assert!(format!("{err:?}").contains("layer"), "{err:?}");
        // Route width and expert count bound to the proof.
        let err = seal_ep_routed_contrib(non_root, &ctx_nonroot, params(3, 4, 8), &proof)
            .err()
            .expect("k mismatch must not seal");
        assert!(format!("{err:?}").contains("covers"), "{err:?}");
        let err = seal_ep_routed_contrib(non_root, &ctx_nonroot, params(3, 8, 7), &proof)
            .err()
            .expect("n_exp mismatch must not seal");
        assert!(format!("{err:?}").contains("covers"), "{err:?}");
        // A forged static identity (no public constructor can mint the
        // real one) disagrees with the plan-bound contract.
        let forged = MoeRouteProducerProof {
            contract_id: proof.contract_id.wrapping_add(1),
            layer: 3,
            k: 8,
            n_exp: 8,
        };
        let err = seal_ep_routed_contrib(non_root, &ctx_nonroot, params(3, 8, 8), &forged)
            .err()
            .expect("contract mismatch must not seal");
        assert!(format!("{err:?}").contains("contract"), "{err:?}");
        // Single-mode params can never ride the proof path.
        let single_mode = ep_decode_params(
            s1,
            &routed1,
            &nonroot_fx.fix1.gate_up_ptrs,
            &nonroot_fx.fix1.down_ptrs,
            3,
            8,
            8,
            crate::families::moe::MoeEpMode::None,
            None,
            false,
        );
        let err = seal_ep_routed_contrib(non_root, &ctx_nonroot, single_mode, &proof)
            .err()
            .expect("Single-mode contrib must not seal");
        assert!(format!("{err:?}").contains("RootRoutedPartial"), "{err:?}");
    }

    #[test]
    fn route_producer_proof_rejects_non_root_calls() {
        let root_fx = root_fixtures();
        let ctx_single = DispatchCtx::for_test_device("gfx1200", 0);
        let ctx_root = DispatchCtx::for_test_device("gfx1200", 3);
        let plan_table = table(2, DType::MQ4G256);
        let mut cache = plan_table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&plan_table, 0xE0_0000);
        bind_fixture(&plan_table, &mut cache, &fixture);
        let single = BoundMoeExperts::from_cache(&plan_table, &cache).unwrap();
        let s_single = decode_scratch(0xE1_0000);
        let single_call = seal_decode(
            single,
            &ctx_single,
            ep_decode_params(
                &s_single,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                2,
                2,
                crate::families::moe::MoeEpMode::None,
                None,
                false,
            ),
        )
        .unwrap();
        assert_eq!(single_call.contribution(), MoeContribution::Residual);
        let err = single_call
            .ep_route_producer_proof()
            .err()
            .expect("Single call must not export a proof");
        assert!(format!("{err:?}").contains("RootRoutedPartial"), "{err:?}");
        // A root seal whose layer disagrees with the contract seals (the
        // sealer does not re-resolve layers) but exports no proof.
        let root = BoundMoeExperts::from_cache(&root_fx.table, &root_fx.cache0).unwrap();
        let routed0 = compact_routed(&root_fx.table, &root_fx.fix0, DType::MQ4G256);
        let s0 = &root_fx.s0;
        let call = seal_decode(
            root,
            &ctx_root,
            ep_decode_params(
                s0,
                &routed0,
                &root_fx.fix0.gate_up_ptrs,
                &root_fx.fix0.down_ptrs,
                7,
                8,
                8,
                crate::families::moe::MoeEpMode::RootRoutedPartial,
                Some(&s0.partial),
                false,
            ),
        )
        .unwrap();
        let err = call
            .ep_route_producer_proof()
            .err()
            .expect("layer mismatch must not export");
        assert!(format!("{err:?}").contains("layer"), "{err:?}");
    }
    /// Sized grouped-prefill scratch for batch=2/k_top=2/n_exp=4 with
    /// mi=down_m=down_k=gate_up_k=4. Backing pointers are fake but every
    /// shape product meets `validate_prefill`.
    struct PrefillScratch {
        router_logits: GpuTensor,
        router_scores: GpuTensor,
        shared_scalar: GpuTensor,
        shared_gate: GpuTensor,
        shared_up: GpuTensor,
        shared_rotated: GpuTensor,
        route_slot: std::cell::Cell<Option<MoePrefillRouteProducerProof>>,
        topk_indices: GpuTensor,
        topk_weights: GpuTensor,
        x_batch: GpuTensor,
        x_norm_batch: GpuTensor,
        x_rot_batch: GpuTensor,
        gate_batch: GpuTensor,
        up_batch: GpuTensor,
        rot_batch: GpuTensor,
        down_expanded: GpuTensor,
        expert_token_counts: GpuTensor,
        expert_offsets: GpuTensor,
        sorted_slot_index: GpuTensor,
        expert_tile_ids: GpuTensor,
        inverse_perm: GpuTensor,
        y_gate_up_grouped: GpuTensor,
        y_down_grouped: GpuTensor,
        partial: GpuTensor,
        m_total_max: usize,
    }

    fn prefill_scratch(base: usize) -> PrefillScratch {
        let m_total_max = checked_grouped_m_total_bound(4, 4, GROUPED_BLOCK_M).unwrap();
        PrefillScratch {
            router_logits: f32_matrix(base + 0x1100, 2, 4),
            router_scores: f32_matrix(base + 0x1200, 2, 4),
            shared_scalar: f32_elems(base + 0x1300, 2),
            shared_gate: f32_elems(base + 0x1400, 8),
            shared_up: f32_elems(base + 0x1500, 8),
            shared_rotated: f32_elems(base + 0x1600, 8),
            route_slot: std::cell::Cell::new(None),
            topk_indices: f32_elems(base, 4),
            topk_weights: f32_elems(base + 0x100, 4),
            x_batch: f32_elems(base + 0x200, 8),
            x_norm_batch: f32_elems(base + 0x300, 8),
            x_rot_batch: f32_elems(base + 0x400, 8),
            gate_batch: f32_elems(base + 0x500, 16),
            up_batch: f32_elems(base + 0x600, 16),
            rot_batch: f32_elems(base + 0x700, 16),
            down_expanded: f32_elems(base + 0x800, 16),
            expert_token_counts: f32_elems(base + 0x900, 4),
            expert_offsets: f32_elems(base + 0xA00, 5),
            sorted_slot_index: f32_elems(base + 0xB00, m_total_max),
            expert_tile_ids: f32_elems(base + 0xC00, (m_total_max / GROUPED_BLOCK_M) * 4),
            inverse_perm: f32_elems(base + 0xD00, 4),
            y_gate_up_grouped: f32_elems(base + 0xE00, m_total_max * 8),
            y_down_grouped: f32_elems(base + 0xF00, m_total_max * 4),
            partial: f32_elems(base + 0x1000, 8),
            m_total_max,
        }
    }

    /// Compact EP grouped-prefill params over caller-borrowed scratch. The
    /// routed combine targets the zeroed partial while the shared expert
    /// stays replicated in `x_batch` (PerRankResidual).
    fn ep_prefill_params<'a>(
        s: &'a PrefillScratch,
        routed: &'a dyn RoutedExpertWeights,
        gate_up_ptrs: &'a GpuTensor,
        down_ptrs: &'a GpuTensor,
        partial: Option<&'a GpuTensor>,
    ) -> MoePrefillParams<'a> {
        MoePrefillParams {
            dtypes: crate::families::moe::MoeDtypes {
                router: DType::MQ4G256,
                shared: Some(crate::families::moe::MoeSharedDtypes {
                    selector: DType::MQ4G256,
                    gate: DType::MQ4G256,
                    up: DType::MQ4G256,
                    down: DType::MQ4G256,
                }),
                experts_all_gate_up_mq4: true,
                routed_gate_up: DType::MQ4G256,
                routed_down: DType::MQ4G256,
                routed_has_mixed_experts: false,
                per_expert_gate_up: None,
                per_expert_down: None,
            },
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: false,
                shared_after_combine: false,
            },
            route_policy: None,
            prelude: crate::families::moe::MoePrefillPrelude {
                normalization: crate::families::moe::MoeNormalization::RmsNorm {
                    weight: &s.x_norm_batch,
                    plain_out: &s.x_norm_batch,
                    eps: 1e-5,
                },
                router: shaped_weight(&s.y_gate_up_grouped, DType::Q8_0, 4, 4),
                router_logits: &s.router_logits,
                router_scores: &s.router_scores,
                norm_topk_prob: false,
                selection_bias: None,
                route: PrefillRouteMode::ProduceRoot {
                    slot: &s.route_slot,
                },
                shared: Some(crate::families::moe::MoeSharedPrefill {
                    weights: crate::families::moe::MoeSharedWeights {
                        selector: shaped_weight(&s.y_down_grouped, DType::MQ4G256, 1, 4),
                        gate: shaped_weight(&s.gate_batch, DType::MQ4G256, 4, 4),
                        up: shaped_weight(&s.up_batch, DType::MQ4G256, 4, 4),
                        down: shaped_weight(&s.down_expanded, DType::MQ4G256, 4, 4),
                    },
                    intermediate: 4,
                    scalar: &s.shared_scalar,
                    gate_out: &s.shared_gate,
                    up_out: &s.shared_up,
                    rotated: &s.shared_rotated,
                }),
                q8_router_policy: crate::families::moe::MoeQ8RouterPolicy::DispatcherEntry,
            },
            batch_size: 2,
            mi: 4,
            down_m: 4,
            down_k: 4,
            gate_up_k: 4,
            k_top: 2,
            n_exp: 4,
            m_total_max: s.m_total_max,
            force_mq4_grouped_fp16: false,
            cpu_deferred_experts: false,
            topk_indices: &s.topk_indices,
            topk_weights: &s.topk_weights,
            x_batch: &s.x_batch,
            x_norm_batch: &s.x_norm_batch,
            x_rot_batch: &s.x_rot_batch,
            expert_gate_up_ptrs: gate_up_ptrs,
            expert_down_ptrs: down_ptrs,
            expert_ptrs_host: None,
            expert_stage_ptrs: None,
            routed_experts: routed,
            expert_down_awq_ptrs: None,
            expert_dtype_tags: None,
            gate_batch: &s.gate_batch,
            up_batch: &s.up_batch,
            rot_batch: &s.rot_batch,
            down_expanded: &s.down_expanded,
            expert_token_counts: &s.expert_token_counts,
            expert_offsets: &s.expert_offsets,
            sorted_slot_index: &s.sorted_slot_index,
            expert_tile_ids: &s.expert_tile_ids,
            inverse_perm: &s.inverse_perm,
            y_gate_up_grouped: &s.y_gate_up_grouped,
            y_down_grouped: &s.y_down_grouped,
            down_awq_scale: None,
            routed_out: partial,
            ep_row_gather: None,
            shared_down_out: None,
            ep_layer_idx: 0,
            ep_tile_exchange: None,
            expert_iu4: None,
            mq2_lloyd: None,
        }
    }

    /// A prefill constructor that does not bind the expert IU4 capability (every
    /// non-Qwen35 caller, and the base fixture the struct updates inherit from)
    /// leaves `expert_iu4` absent, so the default-off route does not exist.
    #[test]
    fn base_prefill_params_carry_no_expert_iu4() {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xE6_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let scratch = prefill_scratch(0xE7_0000);
        let params = ep_prefill_params(
            &scratch,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
        );
        assert!(params.expert_iu4.is_none());
    }

    /// The shared expert is validated against its OWN declared width. A trunk shard rank holds
    /// it as a K-slice (half of the fixture's 4 here; 384 / 256 of 640 in the model): the
    /// weights, the declared width and both scratch views must agree, and a declared width left
    /// at the routed expert's (the two coincide at 640 on one card) is refused, decode and
    /// prefill alike. The equal-width cases are the pre-shard behaviour.
    #[test]
    fn shared_validation_pins_the_declared_width_to_the_sliced_weights() {
        use crate::families::moe::{MoeSharedDecode, MoeSharedPrefill, MoeSharedWeights};
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xE8_0000);
        bind_fixture(&table, &mut cache, &fixture);

        let s = prefill_scratch(0xE9_0000);
        let base = ep_prefill_params(
            &s,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            None,
        );
        let prefill = |declared: usize, weights_m: usize| {
            let params = MoePrefillParams {
                prelude: crate::families::moe::MoePrefillPrelude {
                    shared: Some(MoeSharedPrefill {
                        weights: MoeSharedWeights {
                            selector: shaped_weight(&s.y_down_grouped, DType::MQ4G256, 1, 4),
                            gate: shaped_weight(&s.gate_batch, DType::MQ4G256, weights_m, 4),
                            up: shaped_weight(&s.up_batch, DType::MQ4G256, weights_m, 4),
                            down: shaped_weight(&s.down_expanded, DType::MQ4G256, 4, weights_m),
                        },
                        intermediate: declared,
                        scalar: &s.shared_scalar,
                        gate_out: &s.shared_gate,
                        up_out: &s.shared_up,
                        rotated: &s.shared_rotated,
                    }),
                    ..base.prelude
                },
                ..base
            };
            validate_shared_prefill(&params, 4).is_ok()
        };
        assert!(prefill(4, 4), "the one-card width");
        assert!(prefill(2, 2), "a K-slice declared as sliced");
        assert!(!prefill(4, 2), "a slice declared at the routed width");
        assert!(!prefill(2, 4), "whole weights declared as a slice");

        let d = decode_scratch(0xEA_8000);
        let base = ep_decode_params(
            &d,
            &fixture.routed,
            &fixture.gate_up_ptrs,
            &fixture.down_ptrs,
            0,
            8,
            4,
            crate::families::moe::MoeEpMode::None,
            None,
            false,
        );
        let decode = |declared: usize, weights_m: usize| {
            let params = MoeParams {
                shared: Some(MoeSharedDecode {
                    weights: MoeSharedWeights {
                        selector: shaped_weight(&d.backing, DType::MQ4G256, 1, 4),
                        gate: shaped_weight(&d.backing, DType::MQ4G256, weights_m, 4),
                        up: shaped_weight(&d.backing, DType::MQ4G256, weights_m, 4),
                        down: shaped_weight(&d.backing, DType::MQ4G256, 4, weights_m),
                    },
                    intermediate: declared,
                    scalar: &d.scalar_buf,
                    gate_out: &d.gate_buf,
                    up_out: &d.up_buf,
                }),
                ..base
            };
            validate_shared_decode(&params, 4).is_ok()
        };
        assert!(decode(4, 4), "the one-card width");
        assert!(decode(2, 2), "a K-slice declared as sliced");
        assert!(!decode(4, 2), "a slice declared at the routed width");
        assert!(!decode(2, 4), "whole weights declared as a slice");
    }

    fn ep_prefill_table() -> (ExpertTable, ExpertBindingCache, CompactFixture) {
        let dtype = DType::MQ4G256;
        let table = ep_table(4, 2, dtype);
        let table = table
            .with_execution_contract(root_routed_contract(3, 4, 2))
            .unwrap();
        let mut cache = table.prepare_binding(1, 2, 5).unwrap();
        let fixture = compact_fixture(&table, 1, 0xE0_0000, dtype);
        bind_compact_ok(&table, &mut cache, &fixture, dtype, 5);
        (table, cache, fixture)
    }

    #[test]
    fn prefill_ep_seal_admits_compact_partial_only() {
        let (plan_table, cache, fixture) = ep_prefill_table();
        let experts = BoundMoeExperts::from_cache(&plan_table, &cache).unwrap();
        let ctx = DispatchCtx::for_test_device("gfx1200", 5);
        let routed = compact_routed(&plan_table, &fixture, DType::MQ4G256);
        let s = prefill_scratch(0xE0_0000);
        // Compact + zeroed partial seals: routed into the partial, shared
        // replicated outside the reduction.
        let call = seal_prefill_ep(
            experts,
            &ctx,
            ep_prefill_params(
                &s,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                Some(&s.partial),
            ),
        )
        .unwrap();
        assert_eq!(call.contribution(), MoeContribution::ZeroedPartial);
        assert_eq!(
            call.shared_contribution(),
            MoeSharedContribution::PerRankResidual
        );
        // Without the partial there is nothing to reduce: fail before launch.
        let err = seal_prefill_ep(
            experts,
            &ctx,
            ep_prefill_params(&s, &routed, &fixture.gate_up_ptrs, &fixture.down_ptrs, None),
        )
        .err()
        .expect("EP prefill without a partial must not seal");
        assert!(format!("{err:?}").contains("partial"), "{err:?}");
        // A Single binding (no plan contract) is never admitted here.
        let single_table = table(4, DType::MQ4G256);
        let mut single_cache = single_table.prepare_binding(0, 1, 0).unwrap();
        let single_fixture = live_fixture(&single_table, 0xE2_0000);
        bind_fixture(&single_table, &mut single_cache, &single_fixture);
        let single = BoundMoeExperts::from_cache(&single_table, &single_cache).unwrap();
        let single_ctx = DispatchCtx::for_test_device("gfx1200", 0);
        let err = seal_prefill_ep(
            single,
            &single_ctx,
            ep_prefill_params(
                &s,
                &single_fixture.routed,
                &single_fixture.gate_up_ptrs,
                &single_fixture.down_ptrs,
                Some(&s.partial),
            ),
        )
        .err()
        .expect("Single binding must not seal EP prefill");
        assert!(format!("{err:?}").contains("contract"), "{err:?}");
    }

    #[test]
    fn prefill_adopt_binds_nonroot_receipt_with_provenance() {
        let (plan_table, cache, fixture) = ep_prefill_table();
        let experts = BoundMoeExperts::from_cache(&plan_table, &cache).unwrap();
        let ctx = DispatchCtx::for_test_device("gfx1200", 5);
        let routed = compact_routed(&plan_table, &fixture, DType::MQ4G256);
        let s = prefill_scratch(0xE2_0000);
        let mut call = seal_prefill_ep(
            experts,
            &ctx,
            ep_prefill_params(
                &s,
                &routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                Some(&s.partial),
            ),
        )
        .unwrap();
        let contract_id = plan_table.execution_contract().unwrap().contract_id();
        let proof = MoePrefillRouteProducerProof {
            contract_id,
            invocation: 777,
            n_tokens: 2,
            k: 2,
            n_exp: 4,
            layer: 3,
        };
        let receipt = adopt_prefill_route(&call, &proof).unwrap();
        assert_eq!(receipt.adopted_from(), Some(777));
        // The adopted receipt attaches to its own call: same invocation,
        // same buffers, provenance carried alongside.
        call.attach_route_receipt(receipt).unwrap();
        assert!(call.attached_route_stamp().is_some());
        let duplicate = adopt_prefill_route(&call, &proof).unwrap();
        let error = call.attach_route_receipt(duplicate).unwrap_err();
        assert!(
            format!("{error:?}").contains("already attached"),
            "{error:?}"
        );
        // Mismatched static contract, shape, or role never adopts.
        let bad_contract = MoePrefillRouteProducerProof {
            contract_id: contract_id.wrapping_add(1),
            ..proof
        };
        let err = adopt_prefill_route(&call, &bad_contract)
            .err()
            .expect("contract mismatch must not adopt");
        assert!(format!("{err:?}").contains("contract"), "{err:?}");
        let bad_tokens = MoePrefillRouteProducerProof {
            n_tokens: 5,
            ..proof
        };
        let err = adopt_prefill_route(&call, &bad_tokens)
            .err()
            .expect("token-count mismatch must not adopt");
        assert!(format!("{err:?}").contains("tokens"), "{err:?}");
        let bad_layer = MoePrefillRouteProducerProof { layer: 9, ..proof };
        let err = adopt_prefill_route(&call, &bad_layer)
            .err()
            .expect("layer mismatch must not adopt");
        assert!(format!("{err:?}").contains("layer"), "{err:?}");
    }

    #[test]
    fn route_receipt_binds_grammar_dimensions_and_buffers_without_gpu_work() {
        let indices = GpuTensor::null_for_test();
        let weights = GpuTensor::null_for_test();
        let other_indices = GpuTensor::null_for_test();
        let other_weights = GpuTensor::null_for_test();
        let expected = MoeRouteReceipt {
            invocation: 19,
            protocol: MoeProtocol::GroupedPrefill,
            router: MoeRouterInput::PrecomputedSoftmaxTopK,
            n_experts: 4,
            k_top: 2,
            indices: &indices,
            weights: &weights,
            adopted_from: None,
        };
        let wrong_protocol = MoeRouteReceipt {
            invocation: expected.invocation,
            protocol: MoeProtocol::IndexedDecode,
            router: expected.router,
            n_experts: expected.n_experts,
            k_top: expected.k_top,
            indices: expected.indices,
            weights: expected.weights,
            adopted_from: None,
        };
        assert!(validate_route_receipt_pair(&expected, &wrong_protocol).is_err());

        let wrong_router = MoeRouteReceipt {
            invocation: expected.invocation,
            protocol: expected.protocol,
            router: MoeRouterInput::PrecomputedSigmoidTopK,
            n_experts: expected.n_experts,
            k_top: expected.k_top,
            indices: expected.indices,
            weights: expected.weights,
            adopted_from: None,
        };
        assert!(validate_route_receipt_pair(&expected, &wrong_router).is_err());

        let wrong_dimensions = MoeRouteReceipt {
            invocation: expected.invocation,
            protocol: expected.protocol,
            router: expected.router,
            n_experts: expected.n_experts + 1,
            k_top: expected.k_top,
            indices: expected.indices,
            weights: expected.weights,
            adopted_from: None,
        };
        assert!(validate_route_receipt_pair(&expected, &wrong_dimensions).is_err());

        let swapped_buffers = MoeRouteReceipt {
            invocation: expected.invocation,
            protocol: expected.protocol,
            router: expected.router,
            n_experts: expected.n_experts,
            k_top: expected.k_top,
            indices: &other_indices,
            weights: &other_weights,
            adopted_from: None,
        };
        assert!(validate_route_receipt_pair(&expected, &swapped_buffers).is_err());
    }

    // ---- EP row gather lowering (decode and few-row grouped prefill) ----

    use crate::families::moe::{MoeRouteCapability, MoeRowGather};
    use moe_program::{MoeDecodeSelection, MoePrefillSelection, MoeStage};

    struct NoopGather;

    impl MoeRowGather for NoopGather {
        fn gather_rows(
            &self,
            _gpu: &mut Gpu,
            _layer_idx: u16,
            _slots: usize,
            _down_expanded: &GpuTensor,
            _topk_indices: &GpuTensor,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    /// A call assembled by hand around `selection`/`params` (nothing is
    /// validated or launched; only the lowering reads it).
    fn lowering_call<'a>(
        ctx: &'a DispatchCtx,
        experts: BoundMoeExperts<'a>,
        selection: MoeKernelSelection,
        params: SealedParams<'a>,
    ) -> SealedMoeCall<'a> {
        let protocol = match &params {
            SealedParams::Decode(_) => MoeProtocol::IndexedDecode,
            SealedParams::Prefill(_) => MoeProtocol::GroupedPrefill,
        };
        let basis = expected_basis(&experts, DType::MQ4G256).unwrap();
        SealedMoeCall {
            invocation: 0,
            dispatch_ctx: ctx,
            experts,
            protocol,
            router: MoeRouterInput::SoftmaxTopK,
            contribution: MoeContribution::Residual,
            shared: MoeSharedContribution::PerRankResidual,
            activation: ActivationIdentity::new(ActivationInput::PreRotated, basis),
            selection,
            params,
            route_receipt: None,
            batched: None,
        }
    }

    fn decode_selection(
        ctx: &DispatchCtx,
        params: &MoeParams<'_>,
        route: Option<MoeRouteCapability>,
    ) -> MoeKernelSelection {
        let mut resolution = crate::families::moe::MoeResolution::resolve_arch(
            &params.dtypes,
            params.k,
            ctx.arch.has_wmma(),
        );
        if route.is_some() {
            resolution.use_gpu_topk = true;
            resolution.needs_x_rot_local = true;
        }
        MoeKernelSelection::Decode(MoeDecodeSelection {
            resolution,
            router_shared_fuse: false,
            exact_wave64_router: false,
            wave64_router: false,
            router_bf16rt: false,
            down_last_combine: false,
            route,
            ninepath_d4: false,
            ninepath_mq3l: false,
            ninepath_mq4v2: false,
            ninepath_mq4g128v2: false,
            ninepath_mq6v2: false,
            cpu_deferred_experts: false,
            cpu_split: false,
            cpwait: false,
            norm_fold: false,
        })
    }

    fn prefill_selection(
        ctx: &DispatchCtx,
        params: &MoePrefillParams<'_>,
        route: Option<MoeRouteCapability>,
    ) -> MoeKernelSelection {
        MoeKernelSelection::Prefill(MoePrefillSelection {
            resolution: crate::families::moe::MoePrefillResolution::resolve(
                &params.dtypes,
                &ctx.arch,
                &ctx.flags,
            ),
            path2_m_total: 0,
            force_mq4_grouped_fp16: false,
            coalesced_verify: false,
            route,
            cpu_deferred_experts: false,
            cpu_split: false,
            cpwait: false,
        })
    }

    /// Stages the decode call lowers to with `gather` installed (or not) over
    /// the QT44/QT53 grouped selection, or `route` otherwise.
    fn decode_stages(
        gather: Option<&dyn MoeRowGather>,
        route: Option<MoeRouteCapability>,
    ) -> Result<Vec<MoeStage>, DispatchError> {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xE4_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");
        let scratch = decode_scratch(0xE5_0000);
        let params = MoeParams {
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: true,
                shared_after_combine: true,
            },
            ep_row_gather: gather,
            ..ep_decode_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                8,
                4,
                MoeEpMode::None,
                None,
                false,
            )
        };
        let selection = decode_selection(&ctx, &params, route);
        let call = lowering_call(&ctx, experts, selection, SealedParams::Decode(params));
        moe_program::lowered_stages(&call)
    }

    /// Same for the grouped prefill (`routed_out` Some ⇒ a compact EP partial).
    fn prefill_stages(
        gather: Option<&dyn MoeRowGather>,
        route: Option<MoeRouteCapability>,
        partial: bool,
    ) -> Result<Vec<MoeStage>, DispatchError> {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xE6_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");
        let scratch = prefill_scratch(0xE7_0000);
        let params = MoePrefillParams {
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: true,
                shared_after_combine: true,
            },
            ep_row_gather: gather,
            ..ep_prefill_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                partial.then_some(&scratch.partial),
            )
        };
        let selection = prefill_selection(&ctx, &params, route);
        let call = lowering_call(&ctx, experts, selection, SealedParams::Prefill(params));
        moe_program::lowered_stages(&call)
    }

    /// Stages a CPU-deferred grouped call lowers to (decode or prefill) under a
    /// recipe with the given `shared_after_combine`; nothing launches.
    fn deferred_stages(decode: bool, shared_after_combine: bool) -> Vec<MoeStage> {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xEA_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");
        let recipe = MoeRecipe::SoftmaxGatedShared {
            bf16_round_trip: true,
            shared_after_combine,
        };
        let route = Some(MoeRouteCapability::Qt44Qt53Grouped);
        if decode {
            let scratch = decode_scratch(0xEB_0000);
            let params = MoeParams {
                recipe,
                cpu_deferred_experts: true,
                ..ep_decode_params(
                    &scratch,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    0,
                    8,
                    4,
                    MoeEpMode::None,
                    None,
                    false,
                )
            };
            let MoeKernelSelection::Decode(mut selection) = decode_selection(&ctx, &params, route)
            else {
                unreachable!("decode_selection returns a decode selection");
            };
            selection.cpu_deferred_experts = true;
            let call = lowering_call(
                &ctx,
                experts,
                MoeKernelSelection::Decode(selection),
                SealedParams::Decode(params),
            );
            moe_program::lowered_stages(&call).unwrap()
        } else {
            let scratch = prefill_scratch(0xEC_0000);
            let params = MoePrefillParams {
                recipe,
                cpu_deferred_experts: true,
                ..ep_prefill_params(
                    &scratch,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    None,
                )
            };
            let MoeKernelSelection::Prefill(mut selection) =
                prefill_selection(&ctx, &params, route)
            else {
                unreachable!("prefill_selection returns a prefill selection");
            };
            selection.cpu_deferred_experts = true;
            let call = lowering_call(
                &ctx,
                experts,
                MoeKernelSelection::Prefill(selection),
                SealedParams::Prefill(params),
            );
            moe_program::lowered_stages(&call).unwrap()
        }
    }

    #[test]
    fn cpu_deferred_splice_replaces_the_routed_tail_in_recipe_order() {
        for decode in [true, false] {
            for shared_after_combine in [true, false] {
                let stages = deferred_stages(decode, shared_after_combine);
                let at = |stage: MoeStage| stages.iter().position(|s| *s == stage);
                let label = format!("decode={decode} shared_after_combine={shared_after_combine}");
                assert_eq!(
                    stages.iter().filter(|s| **s == MoeStage::CpuSplice).count(),
                    1,
                    "{label}: {stages:?}"
                );
                for omitted in [
                    MoeStage::Scatter,
                    MoeStage::GateUp,
                    MoeStage::Unscatter,
                    MoeStage::Activation,
                    MoeStage::Down,
                    MoeStage::Combine,
                ] {
                    assert!(at(omitted).is_none(), "{label}: {omitted:?} in {stages:?}");
                }
                let splice = at(MoeStage::CpuSplice).unwrap();
                let shared_down = at(MoeStage::SharedDown).expect("shared down stays on the GPU");
                if shared_after_combine {
                    // Routed contribution first, then the shared expert, like
                    // the GPU tail (`Combine` then `SharedDown`).
                    assert!(splice < shared_down, "{label}: {stages:?}");
                } else {
                    assert!(shared_down < splice, "{label}: {stages:?}");
                }
                // The route the splice consumes exists before it runs.
                assert!(at(MoeStage::Route).unwrap() < splice, "{label}: {stages:?}");
            }
        }
    }

    // ---- eager CPU-cold/GPU-hot split lowering and admission (no GPU) ----

    /// Stages a one-row decode call lowers to over the original grouped
    /// QT44/QT53 route, in the split mode when `split` (nothing launches).
    fn split_decode_stages(
        route: Option<MoeRouteCapability>,
        split: bool,
        configure: impl FnOnce(&mut MoeParams<'_>),
        select: impl FnOnce(&mut MoeDecodeSelection),
    ) -> Result<Vec<MoeStage>, DispatchError> {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xF4_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");
        let scratch = decode_scratch(0xF5_0000);
        let mut params = MoeParams {
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: true,
                shared_after_combine: true,
            },
            ..ep_decode_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                0,
                8,
                4,
                MoeEpMode::None,
                None,
                false,
            )
        };
        configure(&mut params);
        let MoeKernelSelection::Decode(mut selection) = decode_selection(&ctx, &params, route)
        else {
            unreachable!("decode_selection returns a decode selection");
        };
        selection.cpu_split = split;
        select(&mut selection);
        let call = lowering_call(
            &ctx,
            experts,
            MoeKernelSelection::Decode(selection),
            SealedParams::Decode(params),
        );
        moe_program::lowered_stages(&call)
    }

    /// Same for a `rows`-row grouped prefill window.
    fn split_prefill_stages(
        rows: usize,
        route: Option<MoeRouteCapability>,
        split: bool,
        configure: impl FnOnce(&mut MoePrefillParams<'_>),
        select: impl FnOnce(&mut MoePrefillSelection),
    ) -> Result<Vec<MoeStage>, DispatchError> {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xF6_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");
        let scratch = prefill_scratch(0xF7_0000);
        let mut params = MoePrefillParams {
            batch_size: rows,
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: true,
                shared_after_combine: true,
            },
            ..ep_prefill_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                None,
            )
        };
        params.prelude.route = PrefillRouteMode::Replicated;
        // The Qwen4 routed-only recipe: the natural activation is provided.
        params.prelude.normalization = crate::families::moe::MoeNormalization::Provided;
        configure(&mut params);
        let MoeKernelSelection::Prefill(mut selection) = prefill_selection(&ctx, &params, route)
        else {
            unreachable!("prefill_selection returns a prefill selection");
        };
        selection.cpu_split = split;
        select(&mut selection);
        let call = lowering_call(
            &ctx,
            experts,
            MoeKernelSelection::Prefill(selection),
            SealedParams::Prefill(params),
        );
        moe_program::lowered_stages(&call)
    }

    fn split_refused(result: Result<Vec<MoeStage>, DispatchError>, label: &str, needle: &str) {
        let error = result.expect_err(label);
        let text = format!("{error:?}");
        assert!(text.contains(needle), "{label}: {text}");
    }

    const SPLIT_ROUTES: [MoeRouteCapability; 3] = [
        MoeRouteCapability::Qt44Qt53Grouped,
        MoeRouteCapability::Qt44Qt53GroupedSymmetric,
        MoeRouteCapability::SlabCodecGrouped,
    ];

    #[test]
    fn split_mode_brackets_the_routed_gpu_tail_in_both_protocols() {
        for route in SPLIT_ROUTES {
            let mut programs = vec![(
                "decode".to_string(),
                split_decode_stages(Some(route), true, |_| {}, |_| {}).unwrap(),
            )];
            for rows in 1..=crate::cpu_split::CPU_SPLIT_MAX_ROWS {
                programs.push((
                    format!("prefill rows={rows}"),
                    split_prefill_stages(rows, Some(route), true, |_| {}, |_| {}).unwrap(),
                ));
            }
            for (label, stages) in programs {
                let label = format!("{route:?} {label}: {stages:?}");
                let at = |stage: MoeStage| stages.iter().position(|s| *s == stage);
                let count = |stage: MoeStage| stages.iter().filter(|s| **s == stage).count();
                for once in [
                    MoeStage::InputBasis,
                    MoeStage::Route,
                    MoeStage::PrepareSplit,
                    MoeStage::GateUp,
                    MoeStage::Activation,
                    MoeStage::Down,
                    MoeStage::JoinSplit,
                    MoeStage::Combine,
                    MoeStage::SharedDown,
                ] {
                    assert_eq!(count(once), 1, "{once:?} in {label}");
                }
                let prepare = at(MoeStage::PrepareSplit).unwrap();
                // Original route and the rotated input exist before the one
                // input-readiness wait; nothing routed on the GPU precedes it.
                assert!(at(MoeStage::InputBasis).unwrap() < prepare, "{label}");
                assert!(at(MoeStage::Route).unwrap() < prepare, "{label}");
                let first_tail = [MoeStage::Scatter, MoeStage::GateUp]
                    .into_iter()
                    .filter_map(at)
                    .min()
                    .unwrap();
                assert!(prepare < first_tail, "{label}");
                // The cold rows are queued after the GPU down and before the
                // canonical combine; the shared down follows it exactly once.
                let join = at(MoeStage::JoinSplit).unwrap();
                assert!(at(MoeStage::Down).unwrap() < join, "{label}");
                assert!(join < at(MoeStage::Combine).unwrap(), "{label}");
                assert!(
                    at(MoeStage::Combine).unwrap() < at(MoeStage::SharedDown).unwrap(),
                    "{label}"
                );
                // Neither the D1 deferral nor the host arm is in the mode.
                for absent in [
                    MoeStage::CpuSplice,
                    MoeStage::HostExperts,
                    MoeStage::RowGather,
                    MoeStage::TileMask,
                    MoeStage::TileExchange,
                ] {
                    assert!(at(absent).is_none(), "{absent:?} in {label}");
                }
            }
        }
    }

    #[test]
    fn cpwait_split_queues_the_combine_before_the_join_in_both_protocols() {
        for route in SPLIT_ROUTES {
            let mut programs = vec![(
                "decode".to_string(),
                split_decode_stages(Some(route), true, |_| {}, |s| s.cpwait = true).unwrap(),
                split_decode_stages(Some(route), true, |_| {}, |_| {}).unwrap(),
            )];
            for rows in 1..=crate::cpu_split::CPU_SPLIT_MAX_ROWS {
                programs.push((
                    format!("prefill rows={rows}"),
                    split_prefill_stages(rows, Some(route), true, |_| {}, |s| s.cpwait = true)
                        .unwrap(),
                    split_prefill_stages(rows, Some(route), true, |_| {}, |_| {}).unwrap(),
                ));
            }
            for (label, cpwait, host) in programs {
                let label = format!("{route:?} {label}: {cpwait:?}");
                let at = |stage: MoeStage| cpwait.iter().position(|s| *s == stage);
                // Only the position of JoinSplit moves: the CPU arithmetic is
                // the last stage, after the combine and the shared down.
                let join = at(MoeStage::JoinSplit).unwrap();
                assert_eq!(join, cpwait.len() - 1, "{label}");
                assert!(
                    at(MoeStage::Down).unwrap() < at(MoeStage::Combine).unwrap(),
                    "{label}"
                );
                assert!(
                    at(MoeStage::Combine).unwrap() < at(MoeStage::SharedDown).unwrap(),
                    "{label}"
                );
                assert!(
                    at(MoeStage::PrepareSplit).unwrap() < at(MoeStage::GateUp).unwrap(),
                    "{label}"
                );
                let mut reordered = host.clone();
                let host_join = reordered
                    .iter()
                    .position(|s| *s == MoeStage::JoinSplit)
                    .unwrap();
                reordered.remove(host_join);
                reordered.push(MoeStage::JoinSplit);
                assert_eq!(reordered, cpwait, "{label}: host order {host:?}");
            }
        }
    }

    #[test]
    fn split_mode_adds_only_the_two_split_stages_to_the_ordinary_program() {
        let without_split = |stages: Vec<MoeStage>| -> Vec<MoeStage> {
            stages
                .into_iter()
                .filter(|s| !matches!(s, MoeStage::PrepareSplit | MoeStage::JoinSplit))
                .collect()
        };
        for route in SPLIT_ROUTES {
            let ordinary = split_decode_stages(Some(route), false, |_| {}, |_| {}).unwrap();
            assert!(!ordinary.contains(&MoeStage::PrepareSplit), "{ordinary:?}");
            assert!(!ordinary.contains(&MoeStage::JoinSplit), "{ordinary:?}");
            let split = split_decode_stages(Some(route), true, |_| {}, |_| {}).unwrap();
            assert_eq!(without_split(split), ordinary, "decode {route:?}");
            for rows in 1..=crate::cpu_split::CPU_SPLIT_MAX_ROWS {
                let ordinary =
                    split_prefill_stages(rows, Some(route), false, |_| {}, |_| {}).unwrap();
                assert!(!ordinary.contains(&MoeStage::PrepareSplit), "{ordinary:?}");
                assert!(!ordinary.contains(&MoeStage::JoinSplit), "{ordinary:?}");
                let split = split_prefill_stages(rows, Some(route), true, |_| {}, |_| {}).unwrap();
                assert_eq!(
                    without_split(split),
                    ordinary,
                    "prefill rows={rows} {route:?}"
                );
            }
        }
    }

    #[test]
    fn split_mode_is_distinct_from_cpu_deferred_experts() {
        let route = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let split = split_prefill_stages(4, route, true, |_| {}, |_| {}).unwrap();
        let deferred = split_prefill_stages(
            4,
            route,
            false,
            |params| params.cpu_deferred_experts = true,
            |selection| selection.cpu_deferred_experts = true,
        )
        .unwrap();
        // The deferral drops the whole GPU tail; the split keeps it.
        assert!(deferred.contains(&MoeStage::CpuSplice) && !deferred.contains(&MoeStage::GateUp));
        assert!(!split.contains(&MoeStage::CpuSplice) && split.contains(&MoeStage::GateUp));
        split_refused(
            split_prefill_stages(
                4,
                route,
                true,
                |_| {},
                |selection| selection.cpu_deferred_experts = true,
            ),
            "split + deferred selection",
            "mutually exclusive",
        );
        split_refused(
            split_prefill_stages(
                4,
                route,
                true,
                |params| params.cpu_deferred_experts = true,
                |_| {},
            ),
            "split + deferred params",
            "mutually exclusive",
        );
        split_refused(
            split_decode_stages(
                route,
                true,
                |params| params.cpu_deferred_experts = true,
                |_| {},
            ),
            "decode split + deferred params",
            "mutually exclusive",
        );
        split_refused(
            split_decode_stages(
                route,
                true,
                |_| {},
                |selection| selection.cpu_deferred_experts = true,
            ),
            "decode split + deferred selection",
            "mutually exclusive",
        );
    }

    #[test]
    fn split_mode_refuses_every_lowering_it_does_not_bracket() {
        let route = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let grouped = "grouped QT44/QT53";
        for (label, route) in [
            ("no route", None),
            ("fp8", Some(MoeRouteCapability::Fp8B128Grouped)),
        ] {
            split_refused(
                split_prefill_stages(2, route, true, |_| {}, |_| {}),
                &format!("prefill {label}"),
                grouped,
            );
            split_refused(
                split_decode_stages(route, true, |_| {}, |_| {}),
                &format!("decode {label}"),
                grouped,
            );
        }
        // The recipe must keep BF16 round trips and the shared expert after the combine.
        for (bf16, after) in [(false, true), (true, false)] {
            let recipe = MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: bf16,
                shared_after_combine: after,
            };
            split_refused(
                split_prefill_stages(2, route, true, |p| p.recipe = recipe, |_| {}),
                "prefill recipe",
                "shared_after_combine",
            );
            split_refused(
                split_decode_stages(route, true, |p| p.recipe = recipe, |_| {}),
                "decode recipe",
                "shared_after_combine",
            );
        }
        // Single-device canonical combine only: no partial, EP gather/exchange or deferred combine.
        split_refused(
            split_prefill_stages(2, route, true, |p| p.routed_out = Some(p.x_batch), |_| {}),
            "prefill partial",
            "single-device",
        );
        split_refused(
            split_prefill_stages(
                2,
                route,
                true,
                |p| p.ep_row_gather = Some(&NoopGather),
                |_| {},
            ),
            "prefill gather",
            "single-device",
        );
        split_refused(
            split_decode_stages(route, true, |p| p.routed_out = Some(p.x_residual), |_| {}),
            "decode partial",
            "single-device",
        );
        split_refused(
            split_decode_stages(route, true, |p| p.ep_row_gather = Some(&NoopGather), |_| {}),
            "decode gather",
            "single-device",
        );
        split_refused(
            split_decode_stages(route, true, |p| p.defer_routed_combine = true, |_| {}),
            "decode deferred combine",
            "single-device",
        );
        split_refused(
            split_decode_stages(
                route,
                true,
                |p| p.ep_mode = MoeEpMode::RootRoutedPartial,
                |_| {},
            ),
            "decode root partial",
            "single-device",
        );
        // Row caps: decode is one row; the default grouped window is one to
        // four rows. A wide window without a lab-wide scope refuses with the
        // qualified-window message (wiring only, not numeric proof).
        split_refused(
            split_decode_stages(route, true, |p| p.batch_size = 2, |_| {}),
            "decode two rows",
            "one row",
        );
        for rows in [0, crate::cpu_split::CPU_SPLIT_MAX_ROWS + 1, 8] {
            split_refused(
                split_prefill_stages(rows, route, true, |_| {}, |_| {}),
                &format!("prefill rows={rows}"),
                "wider windows are ordinary wide prefill",
            );
        }
        // Wiring truth across the full logical 1..64 window: default scope
        // (no lab override) admits 1..=4 and refuses 5..=64 before any write.
        // These are routing/admission assertions only and MUST NOT be counted
        // as numeric proof (G1/G2 family qualification still required).
        for rows in 1..=crate::families::moe::CPU_SPLIT_STORAGE_MAX_ROWS {
            let conflict = moe_program::cpu_split_prefill_conflict_width(rows, 4);
            if rows <= crate::cpu_split::CPU_SPLIT_MAX_ROWS {
                assert!(conflict.is_none(), "rows={rows}: default route must admit");
            } else {
                assert!(
                    conflict.is_some(),
                    "rows={rows}: default route must refuse wide windows"
                );
            }
        }
    }

    /// `HIPFIRE_QWEN4_D2_WINDOW_ROWS=N`: the executor is built for N rows
    /// (capacity N). The seal's qualification and the lowering's structural
    /// width check must agree for every window against that capacity: a window
    /// the seal qualifies (`cpu_wide_window_qualified_with`) must lower, and
    /// lowering must read the allocated capacity (`0` = no executor still
    /// refuses everything above the legacy 4). Regression: lowering once
    /// checked against "no executor" and refused every 5..8-row window on the
    /// first MTP verify step of a card run (wiring only, not numeric proof).
    #[test]
    fn d2_window_n_lowers_exactly_the_windows_the_seal_qualifies() {
        use crate::families::moe::{cpu_wide_window_qualified_with, CpuWideVerifyScope};
        let default = CpuWideVerifyScope::default_scope();
        for window in 4..=8usize {
            for rows in 1..=12usize {
                let qualified =
                    cpu_wide_window_qualified_with(true, rows, rows, default, window, window);
                let lowers = moe_program::cpu_split_prefill_conflict_width(rows, window).is_none();
                assert_eq!(qualified, lowers, "window={window} rows={rows}");
                assert_eq!(qualified, rows <= window, "window={window} rows={rows}");
            }
            // No executor (capacity 0): only the legacy 4 rows lower.
            for rows in 1..=8usize {
                assert_eq!(
                    moe_program::cpu_split_prefill_conflict_width(rows, 0).is_none(),
                    rows <= 4
                );
            }
        }
    }

    #[test]
    fn split_cap_matches_the_narrow_verify_window_and_wide_prefill_is_ordinary() {
        assert_eq!(crate::cpu_split::CPU_SPLIT_MAX_ROWS, 4);
        assert_eq!(
            crate::cpu_split::CPU_SPLIT_MAX_ROWS,
            crate::families::moe::NARROW_VERIFY_MAX_ROWS
        );
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xF8_0000);
        bind_fixture(&table, &mut cache, &fixture);
        // No attachment: no row count takes the mode (the default provider is `None`).
        for rows in [0, 1, 2, 3, 4, 5, 8, 512] {
            assert!(
                crate::families::moe::cpu_split_executor(&fixture.routed, rows).is_none(),
                "rows={rows}"
            );
        }
        // Without a provider a window sealed with the flag off lowers the
        // ordinary wide program at every width above the cap.
        let route = Some(MoeRouteCapability::Qt44Qt53Grouped);
        for rows in [5, 8] {
            let stages = split_prefill_stages(rows, route, false, |_| {}, |_| {}).unwrap();
            assert!(
                !stages.contains(&MoeStage::PrepareSplit) && !stages.contains(&MoeStage::JoinSplit),
                "rows={rows}: {stages:?}"
            );
        }
    }

    #[test]
    fn split_transaction_phases_are_ordered_and_the_reference_keeps_the_original_route() {
        let route = Some(MoeRouteCapability::Qt44Qt53Grouped);
        {
            let table = table(4, DType::MQ4G256);
            let mut cache = table.prepare_binding(0, 1, 0).unwrap();
            let fixture = live_fixture(&table, 0xF9_0000);
            bind_fixture(&table, &mut cache, &fixture);
            let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
            let ctx = DispatchCtx::for_test("gfx1201");
            let scratch = decode_scratch(0xFA_0000);
            let params = MoeParams {
                recipe: MoeRecipe::SoftmaxGatedShared {
                    bf16_round_trip: true,
                    shared_after_combine: true,
                },
                ..ep_decode_params(
                    &scratch,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    0,
                    8,
                    4,
                    MoeEpMode::None,
                    None,
                    false,
                )
            };
            let MoeKernelSelection::Decode(mut selection) = decode_selection(&ctx, &params, route)
            else {
                unreachable!("decode_selection returns a decode selection");
            };
            selection.cpu_split = true;
            let call = lowering_call(
                &ctx,
                experts,
                MoeKernelSelection::Decode(selection),
                SealedParams::Decode(params),
            );
            moe_program::split_phase_probe(&call).unwrap();
        }
        for batch_size in 1..=4usize {
            let table = table(4, DType::MQ4G256);
            let mut cache = table.prepare_binding(0, 1, 0).unwrap();
            let fixture = live_fixture(&table, 0xFB_0000);
            bind_fixture(&table, &mut cache, &fixture);
            let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
            let ctx = DispatchCtx::for_test("gfx1201");
            let scratch = prefill_scratch(0xFC_0000);
            let mut params = MoePrefillParams {
                batch_size,
                recipe: MoeRecipe::SoftmaxGatedShared {
                    bf16_round_trip: true,
                    shared_after_combine: true,
                },
                ..ep_prefill_params(
                    &scratch,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    None,
                )
            };
            params.prelude.route = PrefillRouteMode::Replicated;
            params.prelude.normalization = crate::families::moe::MoeNormalization::Provided;
            let MoeKernelSelection::Prefill(mut selection) =
                prefill_selection(&ctx, &params, route)
            else {
                unreachable!("prefill_selection returns a prefill selection");
            };
            selection.cpu_split = true;
            let call = lowering_call(
                &ctx,
                experts,
                MoeKernelSelection::Prefill(selection),
                SealedParams::Prefill(params),
            );
            moe_program::split_phase_probe(&call)
                .unwrap_or_else(|e| panic!("prefill batch_size={batch_size}: {e}"));
        }
    }

    #[test]
    fn split_run_gate_refuses_capture_retained_shadow_and_pm4() {
        use moe_program::CpuSplitRunGate;
        assert_eq!(CpuSplitRunGate::default().refusal(), None);
        CpuSplitRunGate::default().require_eager().unwrap();
        let cases = [
            (
                CpuSplitRunGate {
                    graph_capture: true,
                    ..Default::default()
                },
                "graph capture",
            ),
            (
                CpuSplitRunGate {
                    verify_capture: true,
                    ..Default::default()
                },
                "graph capture",
            ),
            (
                CpuSplitRunGate {
                    replay_capture: true,
                    ..Default::default()
                },
                "graph capture",
            ),
            (
                CpuSplitRunGate {
                    stream_capture: true,
                    ..Default::default()
                },
                "graph capture",
            ),
            (
                CpuSplitRunGate {
                    recording: true,
                    ..Default::default()
                },
                "replay recording",
            ),
            (
                CpuSplitRunGate {
                    pm4: true,
                    ..Default::default()
                },
                "PM4",
            ),
            (
                CpuSplitRunGate {
                    aql: true,
                    ..Default::default()
                },
                "AQL",
            ),
            (
                CpuSplitRunGate {
                    shadow: true,
                    ..Default::default()
                },
                "shadow",
            ),
        ];
        for (gate, name) in cases {
            let error = gate.require_eager().expect_err(name);
            let text = format!("{error:?}");
            assert!(
                text.contains(name) && text.contains("CPU tier split"),
                "{gate:?}: {text}"
            );
        }
    }

    #[test]
    fn fp8_decode_and_prefill_lower_the_same_grouped_stages_without_path2() {
        for rows in [1, 2, 17, 128, 1536] {
            let table = table(4, DType::MQ4G256);
            let mut cache = table.prepare_binding(0, 1, 0).unwrap();
            let fixture = live_fixture(&table, 0xE8_0000);
            bind_fixture(&table, &mut cache, &fixture);
            let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
            let ctx = DispatchCtx::for_test("gfx942");
            let scratch = prefill_scratch(0xE9_0000);
            // This probe exercises lowering only; route admission and live
            // block geometry are covered by the independent FP8 selector tests.
            let params = MoePrefillParams {
                batch_size: rows,
                recipe: MoeRecipe::SoftmaxGatedShared {
                    bf16_round_trip: true,
                    shared_after_combine: true,
                },
                ..ep_prefill_params(
                    &scratch,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    None,
                )
            };
            let resolution = crate::families::moe::MoePrefillResolution::sealed_fp8();
            assert!(!resolution.use_path2 && !resolution.down_path0);
            let selection = MoeKernelSelection::Prefill(MoePrefillSelection {
                resolution,
                path2_m_total: params.m_total_max,
                force_mq4_grouped_fp16: false,
                coalesced_verify: false,
                route: Some(MoeRouteCapability::Fp8B128Grouped),
                cpu_deferred_experts: false,
                cpu_split: false,
                cpwait: false,
            });
            let call = lowering_call(&ctx, experts, selection, SealedParams::Prefill(params));
            assert_eq!(
                moe_program::lowered_stages(&call).unwrap(),
                [
                    MoeStage::Normalize,
                    MoeStage::InputBasis,
                    MoeStage::RouterProjection,
                    MoeStage::SharedGateUp,
                    MoeStage::SharedActivation,
                    MoeStage::Route,
                    MoeStage::Scatter,
                    MoeStage::GateUp,
                    MoeStage::Unscatter,
                    MoeStage::Activation,
                    MoeStage::Down,
                    MoeStage::MutationFence,
                    MoeStage::Combine,
                    MoeStage::SharedDown,
                ],
                "rows={rows}"
            );
        }
    }

    /// `with` is `without` plus exactly one `RowGather`, right after the
    /// mutation fence and right before the combine.
    fn assert_gather_between_fence_and_combine(with: &[MoeStage], without: &[MoeStage]) {
        assert!(
            !without.contains(&MoeStage::RowGather),
            "no gather installed, no RowGather stage: {without:?}"
        );
        let fence = with
            .iter()
            .position(|stage| *stage == MoeStage::MutationFence)
            .expect("fence");
        assert_eq!(with[fence + 1], MoeStage::RowGather, "{with:?}");
        assert_eq!(with[fence + 2], MoeStage::Combine, "{with:?}");
        let mut stripped = with.to_vec();
        stripped.remove(fence + 1);
        assert_eq!(stripped, without, "only the gather stage differs");
    }

    #[test]
    fn decode_lowering_emits_row_gather_exactly_when_installed() {
        let grouped = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let without = decode_stages(None, grouped).unwrap();
        let with = decode_stages(Some(&NoopGather), grouped).unwrap();
        assert_gather_between_fence_and_combine(&with, &without);
    }

    #[test]
    fn decode_lowering_refuses_a_gather_off_the_grouped_route() {
        let error = decode_stages(Some(&NoopGather), None).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
    }

    #[test]
    fn prefill_lowering_emits_row_gather_exactly_when_installed() {
        let grouped = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let without = prefill_stages(None, grouped, false).unwrap();
        let with = prefill_stages(Some(&NoopGather), grouped, false).unwrap();
        assert_gather_between_fence_and_combine(&with, &without);
        // The symmetric declaration lowers through the same stages.
        let symmetric = Some(MoeRouteCapability::Qt44Qt53GroupedSymmetric);
        let with_symmetric = prefill_stages(Some(&NoopGather), symmetric, false).unwrap();
        assert_eq!(with_symmetric, with);
    }

    #[test]
    fn prefill_lowering_refuses_a_gather_off_the_grouped_route_or_into_a_partial() {
        // Generic grouped prefill without a gather still lowers (unchanged).
        let generic = prefill_stages(None, None, false).unwrap();
        assert!(!generic.contains(&MoeStage::RowGather));
        let error = prefill_stages(Some(&NoopGather), None, false).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
        // A compact EP partial is a different EP contract.
        let grouped = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let error = prefill_stages(Some(&NoopGather), grouped, true).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
    }

    /// A gather that opts the layer into device-assigned ownership.
    struct OwnerGather;

    impl MoeRowGather for OwnerGather {
        fn gather_rows(
            &self,
            _gpu: &mut Gpu,
            _layer_idx: u16,
            _slots: usize,
            _down_expanded: &GpuTensor,
            _topk_indices: &GpuTensor,
        ) -> Result<(), String> {
            Ok(())
        }

        fn assigns_owners(&self, _layer_idx: u16) -> bool {
            true
        }
    }

    /// `with` is `without` plus exactly one `OwnerAssign`, placed right after
    /// the route stage and before every routed-table reader.
    fn assert_owner_assign_after_route(with: &[MoeStage], without: &[MoeStage]) {
        assert!(
            !without.contains(&MoeStage::OwnerAssign),
            "static ownership lowers no OwnerAssign stage: {without:?}"
        );
        assert_eq!(
            with.iter()
                .filter(|stage| **stage == MoeStage::OwnerAssign)
                .count(),
            1,
            "{with:?}"
        );
        let route = with
            .iter()
            .position(|stage| *stage == MoeStage::Route)
            .expect("route");
        assert_eq!(with[route + 1], MoeStage::OwnerAssign, "{with:?}");
        let assign = route + 1;
        for reader in [MoeStage::Scatter, MoeStage::GateUp, MoeStage::Down] {
            if let Some(position) = with.iter().position(|stage| *stage == reader) {
                assert!(
                    assign < position,
                    "{reader:?} reads the live tables: {with:?}"
                );
            }
        }
        let mut stripped = with.to_vec();
        stripped.remove(assign);
        assert_eq!(stripped, without, "only the owner stage differs");
    }

    #[test]
    fn decode_lowering_emits_owner_assign_exactly_when_the_gather_asks() {
        let grouped = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let historical = decode_stages(Some(&NoopGather), grouped).unwrap();
        let without_gather = decode_stages(None, grouped).unwrap();
        assert!(!historical.contains(&MoeStage::OwnerAssign));
        assert!(!without_gather.contains(&MoeStage::OwnerAssign));
        let balanced = decode_stages(Some(&OwnerGather), grouped).unwrap();
        assert_owner_assign_after_route(&balanced, &historical);
    }

    #[test]
    fn prefill_lowering_emits_owner_assign_exactly_when_the_gather_asks() {
        let grouped = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let historical = prefill_stages(Some(&NoopGather), grouped, false).unwrap();
        let without_gather = prefill_stages(None, grouped, false).unwrap();
        assert!(!historical.contains(&MoeStage::OwnerAssign));
        assert!(!without_gather.contains(&MoeStage::OwnerAssign));
        let balanced = prefill_stages(Some(&OwnerGather), grouped, false).unwrap();
        assert_owner_assign_after_route(&balanced, &historical);
        // The symmetric declaration lowers through the same stages.
        let symmetric = Some(MoeRouteCapability::Qt44Qt53GroupedSymmetric);
        let balanced_symmetric = prefill_stages(Some(&OwnerGather), symmetric, false).unwrap();
        assert_eq!(balanced_symmetric, balanced);
    }

    #[test]
    fn owner_gather_off_the_grouped_route_still_refuses() {
        let error = decode_stages(Some(&OwnerGather), None).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
        let error = prefill_stages(Some(&OwnerGather), None, false).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
    }

    /// A balanced-trunk gather: device-assigned ownership plus a fixed reduction partition
    /// `(rank, ranks)` on exactly one layer (the hook decides per call and layer).
    struct PartitionGather {
        layer: u16,
        rank: usize,
        ranks: usize,
    }

    impl MoeRowGather for PartitionGather {
        fn gather_rows(
            &self,
            _gpu: &mut Gpu,
            _layer_idx: u16,
            _slots: usize,
            _down_expanded: &GpuTensor,
            _topk_indices: &GpuTensor,
        ) -> Result<(), String> {
            Ok(())
        }

        fn assigns_owners(&self, layer_idx: u16) -> bool {
            layer_idx == self.layer
        }

        fn reduction_partition(&self, layer_idx: u16) -> Option<(usize, usize)> {
            (layer_idx == self.layer).then_some((self.rank, self.ranks))
        }
    }

    /// The partition only picks the combine leaf: the lowered stage list of a partitioned
    /// balanced call is the balanced call's, on both protocols, symmetric declaration included.
    #[test]
    fn a_reduction_partition_never_changes_the_lowered_stages() {
        let grouped = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let symmetric = Some(MoeRouteCapability::Qt44Qt53GroupedSymmetric);
        // Layer 0 is the layer both fixtures run.
        let partitioned = PartitionGather {
            layer: 0,
            rank: 1,
            ranks: 2,
        };
        let balanced = decode_stages(Some(&OwnerGather), grouped).unwrap();
        assert_eq!(
            decode_stages(Some(&partitioned), grouped).unwrap(),
            balanced
        );
        let balanced = prefill_stages(Some(&OwnerGather), grouped, false).unwrap();
        assert_eq!(
            prefill_stages(Some(&partitioned), grouped, false).unwrap(),
            balanced
        );
        assert_eq!(
            prefill_stages(Some(&partitioned), symmetric, false).unwrap(),
            balanced
        );
        // Off the grouped route a gather (partitioned or not) still refuses at lowering.
        let error = decode_stages(Some(&partitioned), None).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
        let error = prefill_stages(Some(&partitioned), None, false).unwrap_err();
        assert!(format!("{error:?}").contains("row gather"), "{error:?}");
    }

    /// The combine consults the hook with the SAME layer index the row gather receives: the
    /// decode protocol's `layer_idx`, the prefill protocol's `ep_layer_idx`. A layer the hook
    /// does not partition (MTP head, static layer) and a call without a hook read `None`.
    #[test]
    fn the_combine_reads_the_partition_of_the_gather_layer_index() {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xE8_0000);
        bind_fixture(&table, &mut cache, &fixture);
        static HOOK: PartitionGather = PartitionGather {
            layer: 7,
            rank: 1,
            ranks: 2,
        };
        let decode = decode_scratch(0xE9_0000);
        let decode_params = |layer_idx: u16, gather: Option<&'static dyn MoeRowGather>| MoeParams {
            ep_row_gather: gather,
            ..ep_decode_params(
                &decode,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                layer_idx,
                8,
                4,
                MoeEpMode::None,
                None,
                false,
            )
        };
        let hook_ref: &'static dyn MoeRowGather = &HOOK;
        assert_eq!(
            super::super::decode_reduction_partition(&decode_params(7, Some(hook_ref))),
            Some((1, 2))
        );
        assert_eq!(
            super::super::decode_reduction_partition(&decode_params(6, Some(hook_ref))),
            None
        );
        assert_eq!(
            super::super::decode_reduction_partition(&decode_params(7, None)),
            None
        );

        let prefill = prefill_scratch(0xEC_0000);
        let prefill_params =
            |ep_layer_idx: u16, gather: Option<&'static dyn MoeRowGather>| MoePrefillParams {
                ep_row_gather: gather,
                ep_layer_idx,
                ..ep_prefill_params(
                    &prefill,
                    &fixture.routed,
                    &fixture.gate_up_ptrs,
                    &fixture.down_ptrs,
                    None,
                )
            };
        assert_eq!(
            super::super::qt44_qt53_prefill::reduction_partition(&prefill_params(
                7,
                Some(hook_ref)
            )),
            Some((1, 2))
        );
        assert_eq!(
            super::super::qt44_qt53_prefill::reduction_partition(&prefill_params(
                6,
                Some(hook_ref)
            )),
            None
        );
        assert_eq!(
            super::super::qt44_qt53_prefill::reduction_partition(&prefill_params(7, None)),
            None
        );
    }

    /// A tile exchange that never runs (lowering tests only).
    struct NoopTileExchange;

    impl crate::families::moe::MoeTileExchange for NoopTileExchange {
        fn owners(&self) -> (usize, &GpuTensor, usize) {
            unreachable!("lowering does not run stages")
        }

        fn before_down(&self, _gpu: &mut Gpu) -> Result<(), String> {
            unreachable!("lowering does not run stages")
        }

        fn host_barrier(&self, _what: u8, _epoch: u32) -> Result<(), String> {
            unreachable!("lowering does not run stages")
        }

        fn exchange(
            &self,
            _gpu: &mut Gpu,
            _layer_idx: u16,
            _tile_ids: &GpuTensor,
            _y_down_grouped: &GpuTensor,
            _tiles: usize,
        ) -> Result<(), String> {
            unreachable!("lowering does not run stages")
        }
    }

    /// The grouped prefill lowering with an owner-routed tile exchange installed (or not).
    fn tile_prefill_stages(
        exchange: Option<&dyn crate::families::moe::MoeTileExchange>,
        gather: Option<&dyn MoeRowGather>,
        route: Option<MoeRouteCapability>,
        partial: bool,
    ) -> Result<Vec<MoeStage>, DispatchError> {
        let table = table(4, DType::MQ4G256);
        let mut cache = table.prepare_binding(0, 1, 0).unwrap();
        let fixture = live_fixture(&table, 0xE8_0000);
        bind_fixture(&table, &mut cache, &fixture);
        let experts = BoundMoeExperts::from_cache(&table, &cache).unwrap();
        let ctx = DispatchCtx::for_test("gfx1201");
        let scratch = prefill_scratch(0xE9_0000);
        let params = MoePrefillParams {
            recipe: MoeRecipe::SoftmaxGatedShared {
                bf16_round_trip: true,
                shared_after_combine: true,
            },
            ep_row_gather: gather,
            // Lowering never reads the masked ids; any tensor stands in for them.
            ep_tile_exchange: exchange.map(|exchange| {
                crate::families::moe::MoeTileExchangeParams {
                    exchange,
                    tile_ids_owned: &scratch.partial,
                }
            }),
            ..ep_prefill_params(
                &scratch,
                &fixture.routed,
                &fixture.gate_up_ptrs,
                &fixture.down_ptrs,
                partial.then_some(&scratch.partial),
            )
        };
        let selection = prefill_selection(&ctx, &params, route);
        let call = lowering_call(&ctx, experts, selection, SealedParams::Prefill(params));
        moe_program::lowered_stages(&call)
    }

    /// `with` is `without` plus exactly one `TileMask` right after the scatter and one
    /// `TileExchange` between the mutation fence and the combine.
    fn assert_tile_stages(with: &[MoeStage], without: &[MoeStage]) {
        for stage in [MoeStage::TileMask, MoeStage::TileExchange] {
            assert!(
                !without.contains(&stage),
                "no exchange installed, no {stage:?}: {without:?}"
            );
            assert_eq!(with.iter().filter(|s| **s == stage).count(), 1, "{with:?}");
        }
        let scatter = with
            .iter()
            .position(|s| *s == MoeStage::Scatter)
            .expect("scatter");
        assert_eq!(with[scatter + 1], MoeStage::TileMask, "{with:?}");
        assert_eq!(with[scatter + 2], MoeStage::GateUp, "{with:?}");
        let fence = with
            .iter()
            .position(|s| *s == MoeStage::MutationFence)
            .expect("fence");
        assert_eq!(with[fence + 1], MoeStage::TileExchange, "{with:?}");
        assert_eq!(with[fence + 2], MoeStage::Combine, "{with:?}");
        let mut stripped = with.to_vec();
        stripped.retain(|s| !matches!(s, MoeStage::TileMask | MoeStage::TileExchange));
        assert_eq!(stripped, without, "only the two tile stages differ");
    }

    #[test]
    fn prefill_lowering_emits_tile_stages_exactly_when_installed_on_the_symmetric_route() {
        let symmetric = Some(MoeRouteCapability::Qt44Qt53GroupedSymmetric);
        let without = tile_prefill_stages(None, None, symmetric, false).unwrap();
        let with = tile_prefill_stages(Some(&NoopTileExchange), None, symmetric, false).unwrap();
        assert_tile_stages(&with, &without);
        // The unmasked symmetric lowering is the historical one.
        assert_eq!(without, prefill_stages(None, symmetric, false).unwrap());
    }

    /// The gfx1100 route: the layer declares the plain grouped QT44/QT53 route (its F16 WMMA
    /// arms are chosen at stage time), and the exchange lowers the same two stages around the
    /// same program as on the symmetric route.
    #[test]
    fn prefill_lowering_emits_tile_stages_exactly_when_installed_on_the_f16_wmma_route() {
        let wmma = Some(MoeRouteCapability::Qt44Qt53Grouped);
        let without = tile_prefill_stages(None, None, wmma, false).unwrap();
        let with = tile_prefill_stages(Some(&NoopTileExchange), None, wmma, false).unwrap();
        assert_tile_stages(&with, &without);
        // The unmasked lowering is the historical one.
        assert_eq!(without, prefill_stages(None, wmma, false).unwrap());
        // Both declarations lower identically.
        let symmetric = Some(MoeRouteCapability::Qt44Qt53GroupedSymmetric);
        let with_symmetric =
            tile_prefill_stages(Some(&NoopTileExchange), None, symmetric, false).unwrap();
        assert_eq!(with_symmetric, with);
    }

    #[test]
    fn prefill_lowering_refuses_a_tile_exchange_off_the_grouped_qt44_qt53_route() {
        for route in [None, Some(MoeRouteCapability::Fp8B128Grouped)] {
            let error =
                tile_prefill_stages(Some(&NoopTileExchange), None, route, false).unwrap_err();
            assert!(
                format!("{error:?}").contains("tile exchange"),
                "{route:?}: {error:?}"
            );
        }
        for route in [
            MoeRouteCapability::Qt44Qt53Grouped,
            MoeRouteCapability::Qt44Qt53GroupedSymmetric,
        ] {
            // A compact EP partial and the few-row row gather are other EP contracts.
            let error =
                tile_prefill_stages(Some(&NoopTileExchange), None, Some(route), true).unwrap_err();
            assert!(
                format!("{error:?}").contains("tile exchange"),
                "{route:?}: {error:?}"
            );
            let error = tile_prefill_stages(
                Some(&NoopTileExchange),
                Some(&NoopGather),
                Some(route),
                false,
            )
            .unwrap_err();
            assert!(
                format!("{error:?}").contains("tile exchange"),
                "{route:?}: {error:?}"
            );
        }
    }

    /// The trunk shard's partial mask: a mask-only exchange lowers the `TileMask` right after
    /// the scatter and NO `TileExchange` (the all-reduce completes the FFN), on both routes.
    struct MaskOnlyTileExchange;

    impl crate::families::moe::MoeTileExchange for MaskOnlyTileExchange {
        fn owners(&self) -> (usize, &GpuTensor, usize) {
            unreachable!("lowering does not run stages")
        }

        fn mask_only(&self) -> bool {
            true
        }

        fn before_down(&self, _gpu: &mut Gpu) -> Result<(), String> {
            unreachable!("a mask-only exchange never waits on a peer")
        }

        fn host_barrier(&self, _what: u8, _epoch: u32) -> Result<(), String> {
            unreachable!("lowering does not run stages")
        }

        fn exchange(
            &self,
            _gpu: &mut Gpu,
            _layer_idx: u16,
            _tile_ids: &GpuTensor,
            _y_down_grouped: &GpuTensor,
            _tiles: usize,
        ) -> Result<(), String> {
            unreachable!("a mask-only exchange never pulls")
        }
    }

    #[test]
    fn mask_only_exchange_lowers_the_mask_and_no_exchange() {
        for route in [
            MoeRouteCapability::Qt44Qt53Grouped,
            MoeRouteCapability::Qt44Qt53GroupedSymmetric,
        ] {
            let route = Some(route);
            let without = tile_prefill_stages(None, None, route, false).unwrap();
            let masked =
                tile_prefill_stages(Some(&MaskOnlyTileExchange), None, route, false).unwrap();
            assert!(!masked.contains(&MoeStage::TileExchange), "{masked:?}");
            let scatter = masked
                .iter()
                .position(|s| *s == MoeStage::Scatter)
                .expect("scatter");
            assert_eq!(masked[scatter + 1], MoeStage::TileMask, "{masked:?}");
            assert_eq!(masked[scatter + 2], MoeStage::GateUp, "{masked:?}");
            let mut stripped = masked.clone();
            stripped.retain(|s| *s != MoeStage::TileMask);
            assert_eq!(stripped, without, "only the mask stage differs");
        }
    }
}

#[cfg(test)]
mod retained_route_identity_tests {
    use super::*;

    fn input<'a>(codecs: Option<&'a [u8]>, generation: u64) -> RetainedRouteInputs<'a> {
        RetainedRouteInputs {
            layer: 3,
            table_identity: 7,
            mapping_fingerprint: "fp",
            codecs,
            gate_up_table: (0x1000, 8),
            down_table: (0x2000, 8),
            tag_table: codecs.map(|_| (0x3000, 512)),
            owner_generation: generation,
            tier: None,
            mutable_stable_identity: None,
        }
    }

    #[test]
    fn legacy_layers_keep_their_one_pair() {
        assert_eq!(
            retained_route_identities(&input(None, 9)),
            vec![(7, "fp".to_owned())]
        );
    }

    fn tier(
        generation: u64,
        placement: &[u8],
        keep: &std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> ExpertTierIdentity {
        let n = placement.len();
        let gate_up: Vec<usize> = (0..n).map(|i| 0x10_0000 + i * 0x1000).collect();
        let down: Vec<usize> = (0..n).map(|i| 0x20_0000 + i * 0x1000).collect();
        ExpertTierIdentity::new(
            generation,
            [9; 32],
            placement,
            &vec![0u8; n],
            &gate_up,
            &down,
            keep.clone(),
        )
        .unwrap()
    }

    #[test]
    fn tier_identity_rejects_malformed_tables() {
        let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        assert!(ExpertTierIdentity::new(1, [0; 32], &[], &[], &[], &[], keep.clone()).is_err());
        assert!(ExpertTierIdentity::new(
            1,
            [0; 32],
            &[0, 2],
            &[0, 0],
            &[1, 2],
            &[3, 4],
            keep.clone()
        )
        .is_err());
        assert!(
            ExpertTierIdentity::new(1, [0; 32], &[0, 1], &[0], &[1, 2], &[3, 4], keep.clone())
                .is_err()
        );
        assert!(
            ExpertTierIdentity::new(1, [0; 32], &[0, 1], &[0, 0], &[1, 0], &[3, 4], keep).is_err()
        );
    }

    #[test]
    fn tier_host_bit_is_any_host_not_expert_zero() {
        let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        assert!(!tier(1, &[0, 0, 0], &keep).any_host());
        assert!(tier(1, &[0, 0, 1], &keep).any_host());
        assert!(tier(1, &[1, 0, 0], &keep).any_host());
        assert_eq!(tier(1, &[0, 0, 1], &keep).host_projections(), (true, true));
    }

    #[test]
    fn tier_layers_move_identity_with_generation_digest_host_bit_and_content() {
        let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        let base_tier = tier(5, &[0, 0, 0], &keep);
        let mut base = input(None, 5);
        base.tier = Some(&base_tier);
        let reference = retained_route_identities(&base);
        assert_eq!(reference.len(), 2);
        assert_ne!(
            reference,
            retained_route_identities(&input(None, 5)),
            "tier vs legacy"
        );
        assert_ne!(
            reference[1].0, 7,
            "the tier layer key never collides with a table id"
        );
        let check = |changed: ExpertTierIdentity, name: &str| {
            let mut other = input(None, 5);
            other.tier = Some(&changed);
            assert_ne!(reference, retained_route_identities(&other), "{name}");
        };
        check(tier(6, &[0, 0, 0], &keep), "generation");
        check(tier(5, &[0, 0, 1], &keep), "host bit via a non-zero expert");
        check(tier(5, &[1, 0, 0], &keep), "host bit via expert 0");
        let digest = ExpertTierIdentity::new(
            5,
            [8; 32],
            &[0, 0, 0],
            &[0, 0, 0],
            base_tier.gate_up_entries(),
            base_tier.down_entries(),
            keep.clone(),
        )
        .unwrap();
        check(digest, "logical digest");
        let moved = ExpertTierIdentity::new(
            5,
            [9; 32],
            &[0, 0, 0],
            &[0, 0, 0],
            &[0x10_0000, 0x10_1000, 0x10_2000],
            &[0x20_0000, 0x20_1000, 0x30_2000],
            keep.clone(),
        )
        .unwrap();
        check(moved, "down pointer content");
        let same = tier(5, &[0, 0, 0], &keep);
        let mut equal = input(None, 5);
        equal.tier = Some(&same);
        assert_eq!(reference, retained_route_identities(&equal));
    }

    #[test]
    fn mutable_tier_identity_drops_placement_host_bit_and_pointer_mirrors() {
        let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        let base_tier = tier(5, &[0, 0, 0], &keep);
        let stable = "mutable-residency/v1|id=1|owner=5|gu=[..]|slots=[..]";
        let mutable = |tier: &ExpertTierIdentity, stable: &'static str| {
            let mut i = input(None, 5);
            i.tier = Some(tier);
            i.mutable_stable_identity = Some(stable);
            retained_route_identities(&i)
        };
        let statik = |tier: &ExpertTierIdentity| {
            let mut i = input(None, 5);
            i.tier = Some(tier);
            retained_route_identities(&i)
        };
        let reference = mutable(&base_tier, stable);
        assert_eq!(reference.len(), 2);
        assert_ne!(reference[1].0, 7);
        assert_ne!(reference, statik(&base_tier), "mutable vs static identity");

        // The mapping fingerprint is not an input under the capability.
        let mut other = input(None, 5);
        other.tier = Some(&base_tier);
        other.mutable_stable_identity = Some(stable);
        other.mapping_fingerprint = "a-remapped-fingerprint";
        assert_eq!(reference, retained_route_identities(&other));

        // Placement, the layer host bit and the frozen pointer mirrors describe
        // the current mapping: a remap-shaped change keeps the identity, while
        // the static identity moves with every one of them.
        let host = tier(5, &[0, 0, 1], &keep);
        let mirrors = ExpertTierIdentity::new(
            5,
            [9; 32],
            &[0, 0, 0],
            &[0, 0, 0],
            &[0x10_0000, 0x10_1000, 0x10_2000],
            &[0x20_0000, 0x20_1000, 0x30_2000],
            keep.clone(),
        )
        .unwrap();
        for (name, changed) in [("host bit/placement", &host), ("pointer mirrors", &mirrors)] {
            assert_eq!(reference, mutable(changed, stable), "{name}");
            assert_ne!(statik(&base_tier), statik(changed), "{name} (static)");
        }

        // Canonical inputs still break it: tier generation, logical digest,
        // codecs, the stable (canonical/table/pool/owner) identity, the table
        // address/extent and the owner generation.
        let digest = ExpertTierIdentity::new(
            5,
            [8; 32],
            &[0, 0, 0],
            &[0, 0, 0],
            base_tier.gate_up_entries(),
            base_tier.down_entries(),
            keep.clone(),
        )
        .unwrap();
        let codec = ExpertTierIdentity::new(
            5,
            [9; 32],
            &[0, 0, 0],
            &[1, 0, 0],
            base_tier.gate_up_entries(),
            base_tier.down_entries(),
            keep.clone(),
        )
        .unwrap();
        for (name, changed) in [
            ("generation", tier(6, &[0, 0, 0], &keep)),
            ("logical digest", digest),
            ("codecs", codec),
        ] {
            assert_ne!(reference, mutable(&changed, stable), "{name}");
        }
        assert_ne!(
            reference,
            mutable(
                &base_tier,
                "mutable-residency/v1|id=1|owner=5|gu=[moved]|slots=[..]"
            ),
            "canonical/stable identity"
        );
        let mut table_moved = input(None, 5);
        table_moved.tier = Some(&base_tier);
        table_moved.mutable_stable_identity = Some(stable);
        table_moved.gate_up_table.0 += 16;
        assert_ne!(
            reference,
            retained_route_identities(&table_moved),
            "table address"
        );
        table_moved.gate_up_table.0 -= 16;
        table_moved.down_table.1 += 8;
        assert_ne!(
            reference,
            retained_route_identities(&table_moved),
            "table extent"
        );
        table_moved.down_table.1 -= 8;
        table_moved.owner_generation += 1;
        assert_ne!(
            reference,
            retained_route_identities(&table_moved),
            "owner generation"
        );
    }

    #[test]
    fn slab_identity_moves_with_codec_arena_generation_and_layer() {
        let base = retained_route_identities(&input(Some(&[0, 1, 1]), 1));
        assert_eq!(base.len(), 2);
        assert_ne!(base[1].0, 7, "the layer key never collides with a table id");
        assert_ne!(
            base,
            retained_route_identities(&input(Some(&[1, 1, 1]), 1)),
            "codec"
        );
        assert_ne!(
            base,
            retained_route_identities(&input(Some(&[0, 1, 1]), 2)),
            "generation"
        );
        assert_eq!(base, retained_route_identities(&input(Some(&[0, 1, 1]), 1)));
    }

    #[test]
    fn every_input_field_moves_a_slab_identity_and_a_rebuilt_table_is_unbound() {
        let codecs = [0u8, 1, 1];
        let base = input(Some(&codecs), 1);
        let reference = retained_route_identities(&base);
        let vary: [(&str, Box<dyn Fn(&mut RetainedRouteInputs<'_>)>); 7] = [
            ("layer", Box::new(|i| i.layer += 1)),
            ("table", Box::new(|i| i.table_identity += 1)),
            ("fingerprint", Box::new(|i| i.mapping_fingerprint = "other")),
            ("gate_up table", Box::new(|i| i.gate_up_table.0 += 16)),
            ("down table", Box::new(|i| i.down_table.1 += 8)),
            ("tag table", Box::new(|i| i.tag_table = Some((0x3100, 512)))),
            ("generation", Box::new(|i| i.owner_generation += 1)),
        ];
        for (name, change) in vary {
            let mut changed = base.clone();
            change(&mut changed);
            assert_ne!(reference, retained_route_identities(&changed), "{name}");
        }
        // A reload at reused addresses builds a new table (new id): the key
        // sets are disjoint, so a tape latched on the old ones finds none bound.
        let mut reloaded = base.clone();
        reloaded.table_identity += 100;
        let fresh = retained_route_identities(&reloaded);
        assert!(reference
            .iter()
            .all(|(key, _)| fresh.iter().all(|(other, _)| other != key)));
        let mut controller = rdna_compute::replay::ReplayController::new(
            rdna_compute::replay::ReplayBackendRequest::Auto,
        );
        for (key, identity) in &reference {
            controller.note_route_identity(*key, identity).unwrap();
        }
        let bound = |pairs: &'static [(u64, String)]| {
            controller.validate_route_identities(|key| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.as_str())
            })
        };
        let fresh: &'static [(u64, String)] = Box::leak(fresh.into_boxed_slice());
        assert!(bound(fresh).unwrap_err().contains("not bound"));
    }

    #[test]
    fn prefill_few_row_exact_router_selects_by_arch_and_shape() {
        use rdna_compute::feature_flags::RouterW64Mode;

        // gfx1151: wave64 exact per row inside few_row_limit, None outside.
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                4,
                8,
                true,
                false,
                false,
                RouterW64Mode::Exact
            ),
            Some(PrefillFewRowExactRouter::Wave64ExactPerRow)
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                8,
                8,
                true,
                false,
                false,
                RouterW64Mode::Off
            ),
            Some(PrefillFewRowExactRouter::Wave64ExactPerRow)
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                9,
                8,
                true,
                false,
                false,
                RouterW64Mode::Exact
            ),
            None
        );
        // Non-BF16 recipe or wrong expert/top-k geometry returns None.
        assert_eq!(
            prefill_few_row_exact_router(
                false,
                8,
                256,
                4,
                8,
                true,
                false,
                false,
                RouterW64Mode::Exact
            ),
            None
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                10,
                256,
                4,
                8,
                true,
                false,
                false,
                RouterW64Mode::Exact
            ),
            None
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                128,
                4,
                8,
                true,
                false,
                false,
                RouterW64Mode::Exact
            ),
            None
        );
        // gfx1100 follows RouterW64Mode: Exact -> wave64 exact, Approx -> None, Off -> softmax+topk.
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                4,
                8,
                false,
                true,
                false,
                RouterW64Mode::Exact
            ),
            Some(PrefillFewRowExactRouter::Wave64ExactPerRow)
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                4,
                8,
                false,
                true,
                false,
                RouterW64Mode::Approx
            ),
            None
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                4,
                8,
                false,
                true,
                false,
                RouterW64Mode::Off
            ),
            Some(PrefillFewRowExactRouter::SoftmaxTopkPerRow)
        );
        // gfx1201 stays untouched (None); other arches (gfx1150, gfx90c, gfx1036) use softmax+topk.
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                4,
                8,
                false,
                false,
                true,
                RouterW64Mode::Exact
            ),
            None
        );
        assert_eq!(
            prefill_few_row_exact_router(
                true,
                8,
                256,
                4,
                8,
                false,
                false,
                false,
                RouterW64Mode::Exact
            ),
            Some(PrefillFewRowExactRouter::SoftmaxTopkPerRow)
        );
    }
}
