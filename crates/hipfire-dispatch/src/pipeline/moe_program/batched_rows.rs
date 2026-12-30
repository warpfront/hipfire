// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The batched-rows layer program of the Qwen4-35B-A3B row-exact verify window
//! ([`SealedMoeCall::batched_rows`]).
//!
//! A verify window of R rows must give each row the logits the AR singleton gives its one row.
//! The singleton's MoE is not one kernel but a program, and some of its stages are row
//! independent bit for bit: the all-row launch of them is each row's one-row launch, repeated.
//! This program runs those stages once for all rows and every other stage as the singleton:
//!
//! 1. one `rotate_x_mq_batched` (the F32 FWHT256 of every row's natural activation);
//! 2. the gate side of all R rows: one `gemv_q8g_multi` over the R rows (router, selector,
//!    shared gate, shared up) when all four bind `Q8G256`, or one exact `gemv_bf16_xf32_x4_rows_exact`
//!    (router, selector) plus one `gemv_q8g_multi` (shared gate, shared up) when router and
//!    selector stay in exact `BF16` (e.g. under an `.hc8` sidecar);
//! 3. the route (router top-k) of every row: on exact gfx1201, when every row's route is the
//!    plain wave64 BF16 router (`moe_router_softmax_topk_k8_wave64_bf16rt`), one launch of that
//!    router's own body behind a row grid dimension, so row `r`'s top-k bytes are the singleton
//!    launch on row `r`'s views (`rdna_compute::moe_decode_lanes`); otherwise each row's own
//!    route stage, in step 4;
//! 4. for each row `r` in order, the singleton's own lowered stages on the row views: the route
//!    unless step 3 ran it, the paired routed gate/up, the routed activation, the routed down and
//!    the combine; except that on exact gfx1201, when every row's routed down is the BF16
//!    nine-path down + combine (`gemv_mq4g128v2_moe_ninepath_d4_bf16rt`), the rows' downs run
//!    after every row's gate/up as one expert-deduplicating pair
//!    (`Gpu::qwen4_moe_down_dedup_bf16rt_rows`): each distinct expert's weights are read once
//!    for every (row, slot) that selected it, and each row's slot parts, their BF16 round trips
//!    and its ascending-slot fold into its residual row are the singleton's, operation for
//!    operation;
//! 5. one `shared_expert_activation_bf16_f32`, one `gemv_q8g_rows` and one
//!    `bf16_scaled_add_batched` (the shared expert of every row, added after all rows' routed
//!    combine, which is the singleton's own order: shared after combine).
//!
//! The routed gate/up is never the split indexed kernel: it is not the singleton's paired
//! `..._indexed_bf16rt` export, and it is not bit-equal to it (`ROW-EXACT-STAGE-SCREEN.md`).
//!
//! Nothing here chooses an arithmetic: the per-row stages are the lowering of each row's
//! singleton call ([`lower_decode`]), the rows router and the deduplicating down are admitted
//! only where that lowering's stage is the kernel they copy, and [`validate`] refuses, at seal,
//! any call whose lowering or operands are not the ones the batched stages replace.

use super::{lower_decode, MoeKernelSelection, MoeStage, MoeStepState};
use crate::families::moe::{MoeEpMode, MoeNormalization, MoeParams, MoeRecipe};
use crate::pipeline::sealed_moe::{BatchedRowViews, MoeProtocol, MoeRouterInput, SealedMoeCall};
use crate::pipeline::steps::{execute_validated_steps, Step};
use crate::pipeline::{
    gate_up_varies, moe_capture, moe_dump, natural_shared_decode, slice_moe_f32_view,
};
use crate::types::DispatchError;
use rdna_compute::tensor_ops::{bf16_scaled_add_batched, Bf16ScaledAddBatched};
use rdna_compute::{DType, Gpu, GpuTensor};
use smallvec::SmallVec;

/// The most rows one program serves: the few-row route width of the verify window.
pub const MAX_ROWS: usize = rdna_compute::prefill_invariant::FEW_ROW_ROUTE_ROWS;

fn err(message: impl AsRef<str>) -> DispatchError {
    DispatchError::Hip(format!("batched MoE rows: {}", message.as_ref()))
}

fn hip<T>(result: rdna_compute::HipResult<T>) -> Result<T, DispatchError> {
    result.map_err(|e| DispatchError::Hip(e.to_string()))
}

/// Where a stage of the singleton's lowered program runs in the batched-rows program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Per row, before the routed gate/up (normalize, route).
    Route,
    /// Per row, from the routed gate/up to the combine.
    Routed,
    /// Once for all rows, replacing the R copies.
    Batched,
}

/// The singleton's stages in their lowered order: a program is admitted only if its stages are a
/// strictly increasing subsequence of this list that holds every required stage.
const SINGLETON: [(MoeStage, Part, bool); 10] = [
    (MoeStage::Normalize, Part::Route, false),
    (MoeStage::InputBasis, Part::Batched, true),
    (MoeStage::GateSide, Part::Batched, true),
    (MoeStage::Route, Part::Route, true),
    (MoeStage::GateUp, Part::Routed, true),
    (MoeStage::Activation, Part::Routed, false),
    (MoeStage::Down, Part::Routed, true),
    (MoeStage::MutationFence, Part::Routed, false),
    (MoeStage::Combine, Part::Routed, false),
    (MoeStage::SharedDown, Part::Batched, true),
];

/// The part of `stage`, or an error when the stage is not one of the singleton's.
fn part_of(stage: MoeStage) -> Result<Part, DispatchError> {
    SINGLETON
        .iter()
        .find(|(candidate, ..)| *candidate == stage)
        .map(|&(_, part, _)| part)
        .ok_or_else(|| {
            err(format!(
                "stage {stage:?} is not part of the singleton program"
            ))
        })
}

/// Whether `stages` is exactly a singleton program of the supported shape: in lowered order,
/// every required stage present, nothing else.
fn check_stages(stages: impl IntoIterator<Item = MoeStage>) -> Result<(), DispatchError> {
    let mut next = 0;
    let mut seen = [false; SINGLETON.len()];
    for stage in stages {
        part_of(stage)?;
        let index = SINGLETON[next..]
            .iter()
            .position(|(candidate, ..)| *candidate == stage)
            .map(|offset| next + offset)
            .ok_or_else(|| err(format!("stage {stage:?} is out of the singleton's order")))?;
        seen[index] = true;
        next = index + 1;
    }
    for (index, (stage, _, required)) in SINGLETON.iter().enumerate() {
        if *required && !seen[index] {
            return Err(err(format!("the lowered program has no {stage:?} stage")));
        }
    }
    Ok(())
}

/// The decode operands and selection of a row call, or the reason it is not a singleton the
/// three batched stages replace.
fn singleton<'c, 'a>(
    call: &'c SealedMoeCall<'a>,
) -> Result<(&'c MoeParams<'c>, &'c super::MoeDecodeSelection), DispatchError> {
    if call.protocol() != MoeProtocol::IndexedDecode {
        return Err(err("a row call is not the indexed decode protocol"));
    }
    let params = call
        .decode_params()
        .ok_or_else(|| err("a row call carries no decode operands"))?;
    let MoeKernelSelection::Decode(selection) = call.kernel_selection() else {
        return Err(err("a row call carries a prefill selection"));
    };
    if call.batched().is_some() {
        return Err(err("a row call is itself a batched program"));
    }
    let refused = |what: &str| Err(err(format!("a row call is not the AR singleton: {what}")));
    if params.batch_size != 1 {
        return refused("batch size is not one");
    }
    let MoeRecipe::SoftmaxGatedShared { .. } = params.recipe else {
        return refused("recipe is not the gated shared softmax");
    };
    if !params.recipe.bf16_round_trip() || !params.recipe.shared_after_combine() {
        return refused("recipe is not the BF16 shared-after-combine recipe");
    }
    if !matches!(params.normalization, MoeNormalization::Provided) || params.x_rot_prerotated {
        return refused("the activation is not the provided natural one");
    }
    if params.skip_shared
        || params.routed_out.is_some()
        || params.ep_mode != MoeEpMode::None
        || params.defer_routed_combine
        || params.ep_row_gather.is_some()
        || params.mq2_lloyd.is_some()
        || selection.cpu_deferred_experts
        || selection.cpu_split
    {
        return refused("a shared, routed-out, expert-parallel or CPU-expert mode");
    }
    let resolution = selection.resolution;
    if !resolution.use_gpu_topk
        || !resolution.needs_x_rot_local
        || resolution.gate_fusable
        || resolution.gate_fusable_mq4v2
        || selection.norm_fold
        || selection.router_shared_fuse
    {
        return refused("the rotation or gate side is not the Q8G256 natural-activation one");
    }
    // The singleton's gate side owes a BF16 round trip of its logits and shared projections
    // unless the router rounds its own and the shared activation rounds the rest (never under a
    // sealed grouped route, whose routed activation owns the shared activation instead).
    if selection
        .route
        .is_some_and(|route| route.is_sealed_grouped())
        || !selection.router_bf16rt
        || !natural_shared_decode(params)
    {
        return refused("the gate side owes a round trip the batched launch does not run");
    }
    Ok((params, selection))
}

/// Pointer of a tensor, for the row-view identity checks.
fn address(tensor: &GpuTensor) -> usize {
    tensor.buf.as_ptr() as usize
}

/// Refuse unless `view` holds `rows` rows of `stride` F32 words.
fn check_capacity(
    name: &str,
    view: &GpuTensor,
    rows: usize,
    stride: usize,
) -> Result<(), DispatchError> {
    let words = rows
        .checked_mul(stride)
        .ok_or_else(|| err(format!("{name}: extent overflows")))?;
    if view.dtype != DType::F32 || view.numel() < words {
        return Err(err(format!(
            "{name}: the all-row tensor does not hold {rows} rows of {stride} F32 words"
        )));
    }
    Ok(())
}

/// [`check_capacity`], and row `row` of `view` starts where the row call's own tensor `bound`
/// does.
fn check_row_view(
    name: &str,
    view: &GpuTensor,
    rows: usize,
    stride: usize,
    row: usize,
    bound: &GpuTensor,
) -> Result<(), DispatchError> {
    check_capacity(name, view, rows, stride)?;
    let expected = address(view) + row * stride * std::mem::size_of::<f32>();
    if address(bound) != expected {
        return Err(err(format!(
            "{name}: row {row} does not bind its view of the all-row tensor"
        )));
    }
    Ok(())
}

/// The gate-side launch shape [`validate`] admits and [`gate_side`] executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateSideMode {
    /// Router, selector, shared gate and shared up all bind `Q8G256`: one four-part
    /// `gemv_q8g_multi` over all rows.
    Q8gQuad,
    /// Router and selector stay in exact `BF16` (e.g. under an `.hc8` sidecar) while shared gate
    /// and up bind `Q8G256`: one exact `gemv_bf16_xf32_x4_rows_exact` for `[router, selector]`
    /// plus one two-part `gemv_q8g_multi` for `[gate, up]`, matching singleton
    /// `decode_gate_side_stage` bit for bit.
    Bf16RouterQ8gShared,
}

#[allow(clippy::too_many_arguments)]
fn classify_gate_side(
    router_dtype: DType,
    selector_dtype: DType,
    gate_dtype: DType,
    up_dtype: DType,
    any_awq_scale: bool,
    ks: [usize; 4],
    router_m: usize,
    selector_m: usize,
    gate_m: usize,
    up_m: usize,
    hidden: usize,
    smi: usize,
    n_exp: usize,
    routed_gate_up_k: usize,
    count: usize,
) -> Result<GateSideMode, DispatchError> {
    if any_awq_scale
        || ks.iter().any(|&k| k != hidden)
        || gate_m != smi
        || up_m != smi
        || selector_m != 1
        || router_m != n_exp
        || routed_gate_up_k != hidden
        || gate_dtype != DType::Q8G256
        || up_dtype != DType::Q8G256
        || !Gpu::gemv_q8g_multi_admits(gate_m, hidden, count)
        || !Gpu::gemv_q8g_multi_admits(up_m, hidden, count)
    {
        return Err(err(
            "the gate side is neither the Q8G256 four-part shape nor the BF16 router/selector + Q8G256 shared shape",
        ));
    }
    match (router_dtype, selector_dtype) {
        (DType::Q8G256, DType::Q8G256)
            if Gpu::gemv_q8g_multi_admits(router_m, hidden, count)
                && Gpu::gemv_q8g_multi_admits(selector_m, hidden, count) =>
        {
            Ok(GateSideMode::Q8gQuad)
        }
        (DType::BF16, DType::BF16) => Ok(GateSideMode::Bf16RouterQ8gShared),
        _ => Err(err(
            "the gate side is neither the Q8G256 four-part shape nor the BF16 router/selector + Q8G256 shared shape",
        )),
    }
}

/// The seal-time proof that `rows` (row `r` at index `r`) are R singleton calls of one layer
/// whose row views are those of `wide`, and that the three batched stages are the launches the
/// singleton's own stages are bitwise. Every refusal is final: there is no other program to fall
/// back to.
pub(in crate::pipeline) fn validate(
    rows: &[SealedMoeCall<'_>],
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    let count = rows.len();
    if !(2..=MAX_ROWS).contains(&count) || wide.rows != count {
        return Err(err(format!(
            "{count} row calls over {} all-row rows; 2..={MAX_ROWS} rows are served",
            wide.rows
        )));
    }
    let (first, _) = singleton(&rows[0])?;
    let shared0 = first
        .shared
        .as_ref()
        .ok_or_else(|| err("a row call has no shared expert"))?;
    let hidden = first.hidden;
    let smi = shared0.intermediate;
    let [selector, gate, up, down] = [
        &shared0.weights.selector,
        &shared0.weights.gate,
        &shared0.weights.up,
        &shared0.weights.down,
    ];
    // The three batched launches serve exactly the singleton's gate side (all-Q8G256 quad, or
    // BF16 router/selector + Q8G256 shared gate/up under `.hc8`), shared activation and Q8G256
    // shared down + scaled add.
    let multi = [&first.router, selector, gate, up];
    classify_gate_side(
        first.router.dtype,
        selector.dtype,
        gate.dtype,
        up.dtype,
        multi.iter().any(|w| w.awq_scale.is_some()),
        [first.router.k, selector.k, gate.k, up.k],
        first.router.m,
        selector.m,
        gate.m,
        up.m,
        hidden,
        smi,
        first.n_exp,
        first.routed_gate_up_k,
        count,
    )?;
    if down.dtype != DType::Q8G256
        || down.awq_scale.is_some()
        || down.m != hidden
        || down.k != smi
        || !Gpu::gemv_q8g_rows_admits(down.m, down.k, count)
        || !Gpu::gemv_q8g_sadd_admits(down.m, down.k)
    {
        return Err(err("the shared down is not the Q8G256 sadd shape"));
    }
    for (row, call) in rows.iter().enumerate() {
        let (p, _) = singleton(call)?;
        let shared = p
            .shared
            .as_ref()
            .ok_or_else(|| err("a row call has no shared expert"))?;
        // One layer: the same weights and tables behind every row call.
        let same = |a: &GpuTensor, b: &GpuTensor| address(a) == address(b);
        if p.hidden != hidden
            || shared.intermediate != smi
            || p.n_exp != first.n_exp
            || !same(p.router.buf, first.router.buf)
            || !same(shared.weights.selector.buf, selector.buf)
            || !same(shared.weights.gate.buf, gate.buf)
            || !same(shared.weights.up.buf, up.buf)
            || !same(shared.weights.down.buf, down.buf)
            || !same(p.expert_gate_up_ptrs, first.expert_gate_up_ptrs)
            || !same(p.expert_down_ptrs, first.expert_down_ptrs)
        {
            return Err(err(format!("row {row} is not a call of the same layer")));
        }
        // The row views: what the batched stages write is what the row's stages read.
        check_row_view("x_norm", wide.x_norm, count, hidden, row, p.x_norm)?;
        check_row_view(
            "x_residual",
            wide.x_residual,
            count,
            hidden,
            row,
            p.x_residual,
        )?;
        check_row_view("x_rot", wide.x_rot, count, hidden, row, p.x_rot_local)?;
        check_row_view(
            "router_logits",
            wide.router_logits,
            count,
            p.n_exp,
            row,
            p.router_logits,
        )?;
        check_row_view("scalar", wide.scalar, count, 1, row, shared.scalar)?;
        check_row_view(
            "shared_gate",
            wide.shared_gate,
            count,
            smi,
            row,
            shared.gate_out,
        )?;
        check_row_view("shared_up", wide.shared_up, count, smi, row, shared.up_out)?;
        // The shared tail's own scratch holds every row, whatever each row call binds.
        check_capacity("shared_hidden", wide.shared_hidden, count, smi)?;
        check_capacity("shared_out", wide.shared_out, count, hidden)?;
        // The singleton export of every stage: the call's own lowering is the program.
        let state = MoeStepState::new(call);
        let mut stages: SmallVec<[MoeStage; 16]> = SmallVec::new();
        for step in lower_decode(&state)? {
            match step {
                Step::MoeStage(_, stage) => stages.push(stage),
                _ => return Err(err("a lowered decode step is not a MoE stage")),
            }
        }
        check_stages(stages.iter().copied())?;
    }
    Ok(())
}

type Group<'a> = SmallVec<[Step<'a>; 8]>;

/// Execute the program on the call that carries it (row 0) and its rows. The target clear has
/// already run.
pub(super) fn execute(gpu: &mut Gpu, call: &SealedMoeCall<'_>) -> Result<(), DispatchError> {
    let batched = call
        .batched()
        .ok_or_else(|| err("the call carries no rows"))?;
    let wide = &batched.wide;
    let params = call
        .decode_params()
        .ok_or_else(|| err("the call carries no decode operands"))?;
    rotate(gpu, params, wide)?;
    gate_side(gpu, params, wide)?;
    let rows: SmallVec<[&SealedMoeCall<'_>; MAX_ROWS]> =
        std::iter::once(call).chain(batched.rest.iter()).collect();
    let states: SmallVec<[MoeStepState<'_>; MAX_ROWS]> =
        rows.iter().map(|row| row_state(row)).collect();
    let mut programs: SmallVec<[RowProgram<'_>; MAX_ROWS]> = SmallVec::new();
    for state in &states {
        programs.push(row_program(state)?);
    }
    let shared_route = router_rows_admitted(gpu, params, &rows, &states, &programs, wide);
    let shared_gate_up = gate_up_rows_admitted(gpu, params, &rows, &programs, wide);
    let shared_down = down_rows_admitted(gpu, params, &rows, &programs, wide);
    if shared_route {
        router_rows(gpu, params, wide)?;
    }
    let route_row = |gpu: &mut Gpu,
                     row: &SealedMoeCall<'_>,
                     state: &MoeStepState<'_>,
                     program: &RowProgram<'_>|
     -> Result<(), DispatchError> {
        if shared_route {
            // The rows launch above produced this row's route: the stamp the route stage
            // installs after its launch.
            let p = row
                .decode_params()
                .ok_or_else(|| err("a row call carries no decode operands"))?;
            state.install_route_stamp(p.n_exp, p.k, None)
        } else {
            execute_validated_steps(gpu, row.dispatch_ctx(), &program.route)
        }
    };
    if shared_gate_up {
        // Every row's route, then the gate/up of all rows (its first routed stage) in one
        // launch.
        for ((row, state), program) in rows.iter().zip(&states).zip(&programs) {
            route_row(gpu, row, state, program)?;
        }
        gate_up_rows(gpu, params, wide)?;
    }
    for ((row, state), program) in rows.iter().zip(&states).zip(&programs) {
        if !shared_gate_up {
            route_row(gpu, row, state, program)?;
        }
        let start = usize::from(shared_gate_up);
        match (shared_down, program.down_at) {
            (true, Some(down)) => {
                execute_validated_steps(gpu, row.dispatch_ctx(), &program.routed[start..down])?
            }
            _ => {
                execute_validated_steps(gpu, row.dispatch_ctx(), &program.routed[start..])?;
                state.require_epilogue_consumed()?;
            }
        }
    }
    if shared_down {
        down_rows(gpu, params, wide)?;
        for ((row, state), program) in rows.iter().zip(&states).zip(&programs) {
            let down = program
                .down_at
                .ok_or_else(|| err("a shared-down row has no down stage"))?;
            execute_validated_steps(gpu, row.dispatch_ctx(), &program.routed[down + 1..])?;
            state.require_epilogue_consumed()?;
        }
    }
    shared_tail(gpu, params, wide)
}

/// The lowered stages of a row call as the program runs them.
fn row_state<'c, 'a>(call: &'c SealedMoeCall<'a>) -> MoeStepState<'c> {
    let state = MoeStepState::new(call);
    state.front_allowed.set(true);
    state.epilogue_fuse_allowed.set(true);
    state.g942_fold_allowed.set(true);
    state
}

/// One row's singleton stages that are not batched, in two step groups, as the singleton's
/// lowered program splits at the routed gate/up: the route (normalize, router top-k), then the
/// routed gate/up, activation, down and combine.
struct RowProgram<'s> {
    route_stages: SmallVec<[MoeStage; 2]>,
    route: Group<'s>,
    routed_stages: SmallVec<[MoeStage; 8]>,
    routed: Group<'s>,
    /// Index of the down stage in `routed`.
    down_at: Option<usize>,
}

fn row_program<'s>(state: &'s MoeStepState<'_>) -> Result<RowProgram<'s>, DispatchError> {
    let mut program = RowProgram {
        route_stages: SmallVec::new(),
        route: Group::new(),
        routed_stages: SmallVec::new(),
        routed: Group::new(),
        down_at: None,
    };
    for step in lower_decode(state)? {
        let stage = match &step {
            Step::MoeStage(_, stage) => *stage,
            _ => return Err(err("a lowered decode step is not a MoE stage")),
        };
        match part_of(stage)? {
            Part::Route => {
                program.route_stages.push(stage);
                program.route.push(step);
            }
            Part::Routed => {
                if stage == MoeStage::Down {
                    program.down_at = Some(program.routed.len());
                }
                program.routed_stages.push(stage);
                program.routed.push(step);
            }
            Part::Batched => {}
        }
    }
    Ok(program)
}

/// `view` holds `rows` rows of `stride` 4-byte words (any element size: the top-k ids are raw
/// bytes) and its row `row` starts where `bound` does.
fn row_words(view: &GpuTensor, rows: usize, stride: usize, row: usize, bound: &GpuTensor) -> bool {
    view.buf.size() >= rows * stride * 4 && address(bound) == address(view) + row * stride * 4
}

/// Whether every row's route runs as one launch of the rows router ([`router_rows`]): exact
/// gfx1201, and every row's route group is the route stage (after the normalize stage, which
/// launches nothing on the provided activation) and would launch the plain wave64 BF16 router
/// top-k (`decode_route_gpu_stage`'s `wave64_router && router_bf16rt` arm: GPU top-k over the
/// softmax logits, no keep mask, no grouped route, no fused shared activation, no adopted
/// route), on the row's own views of `wide`'s top-k ids and weights, with no router logits
/// dump armed.
fn router_rows_admitted(
    gpu: &Gpu,
    params: &MoeParams<'_>,
    rows: &[&SealedMoeCall<'_>],
    states: &[MoeStepState<'_>],
    programs: &[RowProgram<'_>],
    wide: &BatchedRowViews<'_>,
) -> bool {
    let count = rows.len();
    if !gpu.qwen4_moe_rows_bf16rt_admitted(count) || gpu.flags.dump_hidden.is_some() {
        return false;
    }
    let row_admitted = |row: usize| {
        let call = rows[row];
        let Some(p) = call.decode_params() else {
            return false;
        };
        let MoeKernelSelection::Decode(selection) = call.kernel_selection() else {
            return false;
        };
        call.router_input() == MoeRouterInput::SoftmaxTopK
            && matches!(p.normalization, MoeNormalization::Provided)
            && matches!(
                programs[row].route_stages.as_slice(),
                [MoeStage::Route] | [MoeStage::Normalize, MoeStage::Route]
            )
            && states[row].route_stamp.get().is_none()
            && selection.resolution.use_gpu_topk
            && p.recipe != MoeRecipe::SoftmaxRoutedNoShared
            && p.route_policy
                .map_or(true, |policy| policy.expert_keep_mask == 0)
            && selection.route.is_none()
            && !selection.router_shared_fuse
            && !selection.exact_wave64_router
            && selection.wave64_router
            && selection.router_bf16rt
            && crate::pipeline::reject_fp8_moe_unless_routed(&p.dtypes, selection.route).is_ok()
            && crate::pipeline::check_qt53_decode_fallback(p, selection.route).is_ok()
            && p.k == 8
            && p.n_exp == params.n_exp
            && p.norm_topk_prob == params.norm_topk_prob
            && row_words(wide.topk_indices, count, p.k, row, p.topk_indices)
            && row_words(wide.topk_weights, count, p.k, row, p.topk_weights)
    };
    (0..count).all(row_admitted)
}

/// The router top-k of all rows as one launch of the singleton's router body
/// ([`router_rows_admitted`]): row `r` reads its logits row and writes its top-k rows.
fn router_rows(
    gpu: &mut Gpu,
    params: &MoeParams<'_>,
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    #[cfg(feature = "moe-oracle")]
    crate::pipeline::router_observer::record(
        "decode-fused-wave64",
        crate::pipeline::router_observer::RouterScoresAfterRoute::Logits,
        true,
    );
    hip(gpu.moe_router_softmax_topk_k8_wave64_bf16rt_rows(
        wide.router_logits,
        wide.topk_indices,
        wide.topk_weights,
        params.n_exp,
        params.norm_topk_prob,
        wide.rows,
    ))
}

/// Whether every row's routed gate/up runs as one expert-deduplicating launch
/// ([`gate_up_rows`]): exact gfx1201, every row's first routed stage is the gate/up and it
/// would launch the BF16 paired MQ4G256V2 gate/up at M = 1024, K = 2048
/// (`decode_gate_up_stage`'s uniform `MQ4G256V2` arm of the BF16 recipe, which is the
/// no-LDS `..._k2048_nolds_bf16rt_gfx1201` kernel there: no route capability, no per-expert
/// dtypes) on the row's own views of `wide`'s rotated activation, top-k ids and gate and up
/// rows; and no observer reads a routed intermediate.
fn gate_up_rows_admitted(
    gpu: &Gpu,
    params: &MoeParams<'_>,
    rows: &[&SealedMoeCall<'_>],
    programs: &[RowProgram<'_>],
    wide: &BatchedRowViews<'_>,
) -> bool {
    let count = rows.len();
    if !gpu.qwen4_moe_dedup_bf16rt_admitted(count)
        || moe_dump::enabled()
        || moe_capture::act_capture_enabled()
        || moe_capture::swiglu_tap_installed()
    {
        return false;
    }
    let row_admitted = |row: usize| {
        let call = rows[row];
        let Some(p) = call.decode_params() else {
            return false;
        };
        let MoeKernelSelection::Decode(selection) = call.kernel_selection() else {
            return false;
        };
        let slots = p.k * p.mi;
        programs[row].routed_stages.first() == Some(&MoeStage::GateUp)
            && selection.resolution.needs_x_rot_local
            && !selection.cpu_split
            && selection.route.is_none()
            && p.recipe.bf16_round_trip()
            && p.expert_dtype_tags.is_none()
            && !gate_up_varies(p.dtypes.per_expert_gate_up.as_deref())
            && p.dtypes.routed_gate_up == DType::MQ4G256V2
            && crate::pipeline::reject_fp8_moe(&p.dtypes).is_ok()
            && crate::pipeline::check_qt53_decode_fallback(p, selection.route).is_ok()
            && p.k == 8
            && p.hidden == 2048
            && p.mi == 512
            && p.routed_gate_up_k == 2048
            && p.n_exp == params.n_exp
            && row_words(wide.x_rot, count, p.hidden, row, p.x_rot_local)
            && row_words(wide.topk_indices, count, p.k, row, p.topk_indices)
            && row_words(wide.gate_batch, count, slots, row, p.gate_batch)
            && row_words(wide.up_batch, count, slots, row, p.up_batch)
    };
    (0..count).all(row_admitted)
}

/// The routed gate/up of all rows as one expert-deduplicating launch
/// ([`gate_up_rows_admitted`]): each distinct expert's weights are read once for every
/// (row, slot) that selected it; row `r`'s gate and up rows are bitwise the singleton launch on
/// row `r`.
fn gate_up_rows(
    gpu: &mut Gpu,
    params: &MoeParams<'_>,
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    hip(gpu.qwen4_moe_gate_up_dedup_bf16rt_rows(
        params.expert_gate_up_ptrs,
        wide.topk_indices,
        wide.x_rot,
        wide.gate_batch,
        wide.up_batch,
        wide.rows,
    ))
}

/// Whether every row's routed down runs as the expert-deduplicating rows pair
/// ([`down_rows`]): exact gfx1201, every row's routed stages are the singleton's paired
/// gate/up, the activation (which launches nothing before the fused down), the routed down and
/// the mutation fence, and that down would launch `gemv_mq4g128v2_moe_ninepath_d4_bf16rt`
/// (`decode_down_stage`'s `ninepath_d4 && ninepath_mq4g128v2` arm of the BF16 recipe: down_m
/// 2048, down_k 512, top-8, folding into the row's own residual, no route capability, no
/// routed-out target) on the row's own views of `wide`'s top-k, gate and up rows; the
/// expanded scratch holds every pair's slot parts; and no observer reads a routed
/// intermediate or the fold.
fn down_rows_admitted(
    gpu: &Gpu,
    params: &MoeParams<'_>,
    rows: &[&SealedMoeCall<'_>],
    programs: &[RowProgram<'_>],
    wide: &BatchedRowViews<'_>,
) -> bool {
    let count = rows.len();
    if !gpu.qwen4_moe_dedup_bf16rt_admitted(count)
        || moe_dump::enabled()
        || moe_capture::act_capture_enabled()
        || moe_capture::swiglu_tap_installed()
        || wide.down_expanded.buf.size() < count * 8 * params.hidden * 4
    {
        return false;
    }
    let row_admitted = |row: usize| {
        let call = rows[row];
        let Some(p) = call.decode_params() else {
            return false;
        };
        let MoeKernelSelection::Decode(selection) = call.kernel_selection() else {
            return false;
        };
        let slots = p.k * p.mi;
        programs[row].routed_stages.as_slice()
            == [
                MoeStage::GateUp,
                MoeStage::Activation,
                MoeStage::Down,
                MoeStage::MutationFence,
            ]
            && programs[row].down_at == Some(2)
            && selection.ninepath_d4
            && selection.ninepath_mq4g128v2
            && !selection.cpu_split
            && selection.route.is_none()
            && p.recipe.bf16_round_trip()
            && p.routed_out.is_none()
            && p.ep_mode == MoeEpMode::None
            && crate::pipeline::reject_fp8_moe(&p.dtypes).is_ok()
            && crate::pipeline::check_qt53_decode_fallback(p, selection.route).is_ok()
            && p.k == 8
            && p.hidden == 2048
            && p.mi == 512
            && p.routed_down_m == 2048
            && p.routed_down_k == 512
            && p.n_exp == params.n_exp
            && row_words(wide.topk_indices, count, p.k, row, p.topk_indices)
            && row_words(wide.topk_weights, count, p.k, row, p.topk_weights)
            && row_words(wide.gate_batch, count, slots, row, p.gate_batch)
            && row_words(wide.up_batch, count, slots, row, p.up_batch)
    };
    (0..count).all(row_admitted)
}

/// The routed down + combine of all rows as the expert-deduplicating pair
/// ([`down_rows_admitted`]): stage A writes every (row, slot) pair's BF16 slot part into the
/// expanded scratch with one weight read per distinct expert, stage B folds each row's parts
/// into its residual row; row `r` is bitwise the singleton nine-path launch on row `r`.
fn down_rows(
    gpu: &mut Gpu,
    params: &MoeParams<'_>,
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    hip(gpu.qwen4_moe_down_dedup_bf16rt_rows(
        params.expert_down_ptrs,
        wide.topk_indices,
        wide.topk_weights,
        wide.gate_batch,
        wide.up_batch,
        wide.down_expanded,
        wide.x_residual,
        params.n_exp,
        wide.rows,
    ))
}

/// All rows' F32 signed FWHT256 of the natural activation in one launch: row `r` is bitwise the
/// one-row `rotate_x_mq` of row `r`.
fn rotate(
    gpu: &mut Gpu,
    params: &MoeParams<'_>,
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    hip(gpu.ensure_mq_signs())?;
    // An explicit launch: a pending rotation of the HC read tail for these rows is dropped.
    gpu.scratch.prerotated = None;
    hip(gpu.rotate_x_mq_batched(wide.x_norm, wide.x_rot, params.hidden, wide.rows))
}

/// Router, selector and shared gate/up of all rows: one four-part `Q8G256` launch when all four
/// bind `Q8G256`, or exact `gemv_bf16_xf32_x4_rows_exact` on `[router, selector]` plus two-part
/// `gemv_q8g_multi` on `[gate, up]` when router and selector stay in exact `BF16` (e.g. under an
/// `.hc8` sidecar). Every output row is bitwise the singleton's one-row `decode_gate_side_stage`.
fn gate_side(
    gpu: &mut Gpu,
    params: &MoeParams<'_>,
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    let shared = params
        .shared
        .as_ref()
        .ok_or_else(|| err("a row call has no shared expert"))?;
    let (selector, gate, up) = (
        &shared.weights.selector,
        &shared.weights.gate,
        &shared.weights.up,
    );
    if params.router.dtype == DType::BF16 && selector.dtype == DType::BF16 {
        hip(gpu.gemv_bf16_xf32_x4_rows_exact(
            [
                (params.router.buf, wide.router_logits, params.router.m),
                (selector.buf, wide.scalar, selector.m),
                (params.router.buf, wide.router_logits, 0),
                (params.router.buf, wide.router_logits, 0),
            ],
            wide.x_norm,
            params.router.k,
            wide.rows,
        ))?;
        return hip(gpu.gemv_q8g_multi(
            &[
                (gate.buf, wide.shared_gate, gate.m),
                (up.buf, wide.shared_up, up.m),
            ],
            wide.x_norm,
            gate.k,
            wide.rows,
        ));
    }
    hip(gpu.gemv_q8g_multi(
        &[
            (params.router.buf, wide.router_logits, params.router.m),
            (selector.buf, wide.scalar, selector.m),
            (gate.buf, wide.shared_gate, gate.m),
            (up.buf, wide.shared_up, up.m),
        ],
        wide.x_norm,
        params.router.k,
        wide.rows,
    ))
}

/// The shared expert of all rows after every row's routed combine: the activation (with the
/// selector's sigmoid), the down projection and the BF16 scaled add into the residual rows.
fn shared_tail(
    gpu: &mut Gpu,
    params: &MoeParams<'_>,
    wide: &BatchedRowViews<'_>,
) -> Result<(), DispatchError> {
    let shared = params
        .shared
        .as_ref()
        .ok_or_else(|| err("a row call has no shared expert"))?;
    let rows = wide.rows;
    let live = rows * shared.intermediate;
    let gate = slice_moe_f32_view(wide.shared_gate, 0, live);
    let up = slice_moe_f32_view(wide.shared_up, 0, live);
    let hidden = slice_moe_f32_view(wide.shared_hidden, 0, live);
    let scalar = slice_moe_f32_view(wide.scalar, 0, rows);
    hip(gpu.shared_expert_activation_bf16_f32(&gate, &up, &hidden, &scalar, rows))?;
    let down = &shared.weights.down;
    let out = slice_moe_f32_view(wide.shared_out, 0, rows * params.hidden);
    hip(gpu.gemv_q8g_rows(down.buf, &hidden, &out, down.m, down.k, rows))?;
    hip(bf16_scaled_add_batched(
        gpu,
        &Bf16ScaledAddBatched {
            residual: wide.x_residual,
            value: &out,
            scalar: wide.scalar,
            rows,
            elements: params.hidden,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SINGLETON_PROGRAM: [MoeStage; 10] = [
        MoeStage::Normalize,
        MoeStage::InputBasis,
        MoeStage::GateSide,
        MoeStage::Route,
        MoeStage::GateUp,
        MoeStage::Activation,
        MoeStage::Down,
        MoeStage::MutationFence,
        MoeStage::Combine,
        MoeStage::SharedDown,
    ];

    /// The singleton's lowered program is admitted whole; a self-combining down (no `Combine`)
    /// is the same program without that stage.
    #[test]
    fn the_singleton_program_is_admitted() {
        check_stages(SINGLETON_PROGRAM).unwrap();
        check_stages(
            SINGLETON_PROGRAM
                .into_iter()
                .filter(|s| *s != MoeStage::Combine),
        )
        .unwrap();
        check_stages(
            SINGLETON_PROGRAM
                .into_iter()
                .filter(|s| !matches!(s, MoeStage::Normalize | MoeStage::Activation)),
        )
        .unwrap();
    }

    /// Every required stage is required, and a stage outside the singleton, a repeated stage and
    /// a reordered stage are refused.
    #[test]
    fn anything_but_the_singleton_program_is_refused() {
        for (index, (stage, _, required)) in SINGLETON.iter().enumerate() {
            let without = SINGLETON_PROGRAM
                .into_iter()
                .filter(|candidate| candidate != stage);
            assert_eq!(
                check_stages(without).is_err(),
                *required,
                "{index} {stage:?}"
            );
        }
        for extra in [
            MoeStage::OwnerAssign,
            MoeStage::RowGather,
            MoeStage::PrepareSplit,
            MoeStage::JoinSplit,
            MoeStage::CpuSplice,
            MoeStage::HostExperts,
            MoeStage::SharedActivation,
            MoeStage::SharedGateUp,
            MoeStage::RouterProjection,
            MoeStage::Scatter,
        ] {
            let mut stages = SINGLETON_PROGRAM.to_vec();
            stages.insert(5, extra);
            assert!(check_stages(stages).is_err(), "{extra:?}");
        }
        let mut repeated = SINGLETON_PROGRAM.to_vec();
        repeated.push(MoeStage::SharedDown);
        assert!(check_stages(repeated).is_err());
        let mut swapped = SINGLETON_PROGRAM.to_vec();
        swapped.swap(3, 4);
        assert!(check_stages(swapped).is_err());
    }

    /// The parts: the route and the routed tail run per row; the rotation, gate side and shared
    /// down run once for all rows.
    #[test]
    fn the_batched_parts_are_exactly_the_three_all_row_stages() {
        let batched: Vec<MoeStage> = SINGLETON
            .iter()
            .filter(|(_, part, _)| *part == Part::Batched)
            .map(|(stage, ..)| *stage)
            .collect();
        assert_eq!(
            batched,
            [
                MoeStage::InputBasis,
                MoeStage::GateSide,
                MoeStage::SharedDown
            ]
        );
        assert_eq!(part_of(MoeStage::Route).unwrap(), Part::Route);
        assert_eq!(part_of(MoeStage::Normalize).unwrap(), Part::Route);
        for routed in [
            MoeStage::GateUp,
            MoeStage::Activation,
            MoeStage::Down,
            MoeStage::MutationFence,
            MoeStage::Combine,
        ] {
            assert_eq!(part_of(routed).unwrap(), Part::Routed, "{routed:?}");
        }
        assert!(part_of(MoeStage::Scatter).is_err());
    }

    #[test]
    fn gate_side_admits_q8g_quad_and_bf16_router_selector_with_q8g_shared() {
        let hidden = 2048;
        let smi = 512;
        let n_exp = 256;
        let check = |r: DType, s: DType, g: DType, u: DType, awq: bool| {
            classify_gate_side(
                r,
                s,
                g,
                u,
                awq,
                [hidden; 4],
                n_exp,
                1,
                smi,
                smi,
                hidden,
                smi,
                n_exp,
                hidden,
                8,
            )
        };
        assert_eq!(
            check(
                DType::Q8G256,
                DType::Q8G256,
                DType::Q8G256,
                DType::Q8G256,
                false
            )
            .unwrap(),
            GateSideMode::Q8gQuad
        );
        assert_eq!(
            check(
                DType::BF16,
                DType::BF16,
                DType::Q8G256,
                DType::Q8G256,
                false
            )
            .unwrap(),
            GateSideMode::Bf16RouterQ8gShared
        );
        // Mixed router/selector dtypes, non-Q8G256 shared gate/up, or AWQ scales are refused.
        assert!(check(
            DType::BF16,
            DType::Q8G256,
            DType::Q8G256,
            DType::Q8G256,
            false
        )
        .is_err());
        assert!(check(
            DType::Q8G256,
            DType::BF16,
            DType::Q8G256,
            DType::Q8G256,
            false
        )
        .is_err());
        assert!(check(DType::BF16, DType::BF16, DType::BF16, DType::BF16, false).is_err());
        assert!(check(DType::BF16, DType::BF16, DType::Q8G256, DType::Q8G256, true).is_err());
    }
}
