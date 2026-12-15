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
//! 2. one `gemv_q8g_multi` over the R rows (router, selector, shared gate, shared up);
//! 3. for each row `r` in order, the singleton's own lowered stages on the row views:
//!    the route (router top-k), the paired routed gate/up, the routed activation, the routed down
//!    and the combine;
//! 4. one `shared_expert_activation_bf16_f32`, one `gemv_q8g_rows` and one
//!    `bf16_scaled_add_batched` (the shared expert of every row, added after all rows' routed
//!    combine, which is the singleton's own order: shared after combine).
//!
//! The routed gate/up is never batched: the split indexed kernel is not the singleton's paired
//! `..._indexed_bf16rt` export, and it is not bit-equal to it (`ROW-EXACT-STAGE-SCREEN.md`).
//!
//! Nothing here chooses a kernel: the per-row stages are the lowering of each row's singleton
//! call ([`lower_decode`]), and [`validate`] refuses, at seal, any call whose lowering or
//! operands are not the ones the three batched stages replace.

use super::{lower_decode, MoeKernelSelection, MoeStage, MoeStepState};
use crate::families::moe::{MoeEpMode, MoeNormalization, MoeParams, MoeRecipe};
use crate::pipeline::sealed_moe::{BatchedRowViews, MoeProtocol, SealedMoeCall};
use crate::pipeline::steps::{execute_validated_steps, Step};
use crate::pipeline::{natural_shared_decode, slice_moe_f32_view};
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
    // The three batched launches serve exactly the Q8G256 shapes of the singleton's own: the
    // four-part gate side, the shared activation and the shared down + scaled add.
    let multi = [&first.router, selector, gate, up];
    if multi.iter().any(|w| {
        w.dtype != DType::Q8G256
            || w.awq_scale.is_some()
            || w.k != hidden
            || !Gpu::gemv_q8g_multi_admits(w.m, w.k, count)
    }) || gate.m != smi
        || up.m != smi
        || selector.m != 1
        || first.router.m != first.n_exp
        || first.routed_gate_up_k != hidden
    {
        return Err(err("the gate side is not the Q8G256 four-part shape"));
    }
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
    for row in std::iter::once(call).chain(batched.rest.iter()) {
        run_row(gpu, row)?;
    }
    shared_tail(gpu, params, wide)
}

/// One row's singleton stages that are not batched: the route, then the routed gate/up,
/// activation, down and combine. Two step groups, as the singleton's lowered program splits at
/// the routed gate/up.
fn run_row(gpu: &mut Gpu, call: &SealedMoeCall<'_>) -> Result<(), DispatchError> {
    let state = MoeStepState::new(call);
    state.front_allowed.set(true);
    state.epilogue_fuse_allowed.set(true);
    state.g942_fold_allowed.set(true);
    let (mut route, mut routed) = (Group::new(), Group::new());
    for step in lower_decode(&state)? {
        let stage = match &step {
            Step::MoeStage(_, stage) => *stage,
            _ => return Err(err("a lowered decode step is not a MoE stage")),
        };
        match part_of(stage)? {
            Part::Route => route.push(step),
            Part::Routed => routed.push(step),
            Part::Batched => {}
        }
    }
    execute_validated_steps(gpu, call.dispatch_ctx(), &route)?;
    execute_validated_steps(gpu, call.dispatch_ctx(), &routed)?;
    state.require_epilogue_consumed()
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

/// Router, selector and shared gate/up of all rows as one four-part Q8G256 launch: every output
/// row is bitwise the singleton's one-row launch.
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
}
