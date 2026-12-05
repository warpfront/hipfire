// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2's engine-loop family contract ([`MeshFamily`]) on a one-owner
//! mesh: the declared step program over the 48 visit slots, the prompt
//! schedule of `generate_inkling` and the bindings that run one epoch as the
//! legacy route does. The runner (`hipfire_runtime::mesh_family`) plans,
//! submits, drains and resets.
//!
//! Every prompt epoch runs [`forward_prefill_gpu`] over the legacy route's
//! chunk (the load's prefill block rows, one row without the blocked
//! prefill) and every decode epoch runs [`forward_plain_ar_gpu`], the served
//! one-row decode (owned program, PM4 tape, HIP graph or eager, as the load
//! picks). Both return the unpadded logits row on the host; the bindings put
//! it into the epoch head, so the engine's tokens are the legacy route's.
//! The embed row is decoded on the host, so a decode epoch never takes its
//! token from the device.

use crate::arch_model::Inkling2Bundle;
use crate::config::Inkling2Config;
use crate::decode_serve::forward_plain_ar_gpu;
use crate::gpu_prefill::{forward_prefill_gpu, prefill_chunk_rows, PrefillLogits};
use hipfire_dispatch::pipeline::step_graph::{
    OpDecl, OpId, OpKind, ResourceClass, ResourceDecl, SplitRule, StateClass, StepGraph,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::mesh_family::{EpochHead, EpochInput, MeshFamily};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::Gpu;

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("an Inkling-2 load runs on a one-owner mesh".into()),
    }
}

/// Per visit slot: its KV rows (full or SWA ring) and its short-conv history.
pub(crate) fn inkling2_state_manifest(cfg: &Inkling2Config, kv_quant: &str) -> Vec<StateEntry> {
    (0..cfg.loop_cfg.n_slot())
        .flat_map(|visit| {
            [
                StateEntry::new(
                    StateKind::Kv {
                        quant: kv_quant.into(),
                    },
                    visit,
                ),
                StateEntry::new(StateKind::Conv, visit),
            ]
        })
        .collect()
}

/// The declared trunk of one output mode: the embedding, per visit slot the
/// gated short conv over its conv history, the attention over its KV rows
/// and the routed MoE; the head (final norm, LM head, soft cap) and its
/// argmax on the last visit. Whole-trunk ops (`Opaque`): a one-owner mesh
/// runs them as one forward.
fn inkling2_step_graph(cfg: &Inkling2Config, head: bool, top1: bool) -> Result<StepGraph> {
    let visits = cfg.loop_cfg.n_slot();
    if visits == 0 {
        return Err("Inkling-2 step graph: no visit slots".into());
    }
    if top1 && !head {
        return Err("Inkling-2 step graph: top-1 rows require the LM head".into());
    }
    let error = |e| format!("Inkling-2 step graph: {e}");
    let mut graph = StepGraph::new();
    let mut resource = |class: ResourceClass, shape: &[usize]| {
        graph
            .add_resource(ResourceDecl {
                class,
                shape: shape.to_vec(),
                alias: None,
            })
            .map_err(error)
    };
    let x = resource(ResourceClass::Activation, &[cfg.n_embd])?;
    let tokens = resource(ResourceClass::Input, &[1])?;
    let logits = resource(ResourceClass::Output, &[cfg.unpadded_vocab_size])?;
    let top1_rows = resource(ResourceClass::Output, &[1])?;
    let mut state = |class, layer, width| resource(ResourceClass::State { class, layer }, &[width]);
    let slots = (0..visits)
        .map(|visit| {
            Ok((
                state(StateClass::Conv, visit, crate::gpu::INKLING2_CONV_WIDTH)?,
                state(StateClass::Kv, visit, cfg.n_head_kv * cfg.head_dim)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut ops = Vec::new();
    let mut op = |kind, layer, reads: Vec<_>, writes: Vec<_>| {
        ops.push(OpDecl {
            kind,
            layer: Some(layer),
            rule: SplitRule::Opaque,
            reads,
            writes,
        })
    };
    op(OpKind::Embed, 0, vec![tokens], vec![x]);
    for (visit, &(conv, kv)) in slots.iter().enumerate() {
        op(OpKind::GatedShortConv, visit, vec![x, conv], vec![x, conv]);
        op(OpKind::GatedAttention, visit, vec![x, kv], vec![x, kv]);
        op(OpKind::Moe, visit, vec![x], vec![x]);
    }
    if head {
        op(OpKind::Project, visits - 1, vec![x], vec![logits]);
        if top1 {
            op(OpKind::Argmax, visits - 1, vec![logits], vec![top1_rows]);
        }
    }
    for decl in ops {
        graph.add_op(decl).map_err(error)?;
    }
    Ok(graph)
}

impl Inkling2Bundle {
    fn require_gpu_state(&self) -> Result<&crate::gpu::Inkling2GpuState> {
        self.gpu_state
            .as_ref()
            .ok_or_else(|| "an Inkling-2 load without GPU state has no engine family".into())
    }
}

impl MeshFamily for Inkling2Bundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        inkling2_step_graph(&self.config, head, top1)
    }

    /// The one-owner mesh places no weight (they stay where the load put
    /// them).
    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        let state = self
            .gpu_state
            .as_ref()
            .map_or(&[][..], |gs| &gs.mesh_state[..]);
        (&[], state)
    }

    fn n_layers(&self) -> usize {
        self.config.loop_cfg.n_slot()
    }

    fn vocab_size(&self) -> usize {
        self.config.unpadded_vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        self.require_gpu_state()?;
        if self.gpu_weights.is_none() {
            return Err("an Inkling-2 load without GPU weights has no engine family".into());
        }
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "an Inkling-2 load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.gpu_state.as_ref().map_or(0, |gs| gs.seq_pos)
    }

    /// As `generate_inkling` begins a turn: a cold reset (no session reuse).
    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        if reused != 0 {
            return Err(format!(
                "inkling2 keeps no session state; cannot reuse {reused} of {} prompt tokens",
                prompt.len()
            ));
        }
        let gpu = device(gpus)?;
        self.reset_session_state(gpu)
    }

    /// The legacy chunk: the load's prefill block rows (one row without the
    /// blocked prefill), so the same chunks run the same forwards.
    fn next_prompt_rows(&mut self, gpus: &mut Gpus, prompt: &[u32]) -> Result<usize> {
        let gpu = device(gpus)?;
        let chunk = prefill_chunk_rows(self, gpu).max(1);
        Ok(chunk.min(prompt.len().saturating_sub(self.position())))
    }

    fn prompt_rows_done(&mut self, _gpus: &mut Gpus, _prompt: &[u32], _end: usize) -> Result<()> {
        Ok(())
    }

    /// No session boundary: the chunks between queue back to back.
    fn prompt_epoch_drains(&self, _end: usize) -> bool {
        false
    }

    fn prepare_epoch(&mut self, _gpus: &mut Gpus, _route: MeshRoute, rows: usize) -> Result<usize> {
        Ok(rows)
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.device_token.is_some() {
            return Err("an Inkling-2 decode epoch takes its token from the host".into());
        }
        let mut logits = match self.gpu_state.as_mut() {
            Some(gs) => std::mem::take(&mut gs.engine_logits),
            None => Vec::new(),
        };
        let r = run(&mut Inkling2MeshBindings {
            bundle: self,
            tokens: input.tokens,
            head: input.head,
            logits: &mut logits,
            prepared: None,
            ran: false,
        });
        if let Some(gs) = self.gpu_state.as_mut() {
            gs.engine_logits = logits;
        }
        r
    }
}

const NO_MESH: &str = "the Inkling-2 one-owner mesh keeps no session or checkpoint";

/// One epoch of an Inkling-2 load on its one-owner mesh.
struct Inkling2MeshBindings<'a> {
    bundle: &'a mut Inkling2Bundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    /// The host logits row the legacy forwards return (reused per epoch).
    logits: &'a mut Vec<f32>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl Inkling2MeshBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Inkling-2 mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for Inkling2MeshBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let gs = self.bundle.require_gpu_state()?;
        if rows == 0
            || epoch.route_rows != rows
            || self.tokens.len() != rows
            || epoch.route == MeshRoute::Verify
            || (epoch.route == MeshRoute::Decode && rows != 1)
            || epoch.start_position != gs.seq_pos
            || epoch.start_position + rows > gs.max_seq
        {
            return Err(format!(
                "invalid Inkling-2 mesh epoch: {:?} of {rows} rows at {} (state at {}, capacity {})",
                epoch.route, epoch.start_position, gs.seq_pos, gs.max_seq
            ));
        }
        let vocab = self.bundle.config.unpadded_vocab_size;
        if self.tokens.iter().any(|&token| token as usize >= vocab) {
            return Err("Inkling-2 mesh token is outside the vocabulary".into());
        }
        self.ran = false;
        self.prepared = Some(*epoch);
        Ok(())
    }

    fn run_ops(
        &mut self,
        owner: usize,
        gpu: &mut Gpu,
        epoch: &ForwardEpoch,
        _ops: &[OpId],
    ) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || self.ran {
            return Err("the Inkling-2 trunk runs once, on owner 0".into());
        }
        self.ran = true;
        let position = epoch.start_position;
        match (epoch.route, self.tokens) {
            (MeshRoute::Decode, &[token]) => {
                forward_plain_ar_gpu(self.bundle, gpu, token, position, self.logits)?
            }
            (_, tokens) => {
                let logits = match self.head {
                    Some(_) => PrefillLogits::Last(&mut *self.logits),
                    None => PrefillLogits::None,
                };
                forward_prefill_gpu(self.bundle, gpu, tokens, position, logits)?
            }
        }
        if let Some(head) = self.head {
            let vocab = self.bundle.config.unpadded_vocab_size;
            if self.logits.len() != vocab {
                return Err(format!(
                    "inkling2 mesh head: {} logits, vocabulary {vocab}",
                    self.logits.len()
                ));
            }
            // SAFETY: an f32 slice viewed as its bytes (no padding, u8 align 1).
            let bytes =
                unsafe { std::slice::from_raw_parts(self.logits.as_ptr().cast::<u8>(), vocab * 4) };
            gpu.memcpy_htod_auto(&head.logits.buf, bytes)
                .map_err(|e| format!("inkling2 mesh head logits: {e:?}"))?;
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(head.logits, top1, vocab, 1)
                    .map_err(|e| format!("inkling2 mesh head argmax: {e:?}"))?;
            }
        }
        Ok(())
    }

    fn boundary(
        &self,
        _owner: usize,
        _collective: &PlannedCollective,
        _epoch: &ForwardEpoch,
    ) -> Result<BoundaryIo<'_>> {
        Err("an Inkling-2 one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Inkling-2 mesh marks before its trunk ran".into());
        }
        if self.bundle.require_gpu_state()?.seq_pos != epoch.start_position + epoch.actual_rows {
            return Err("Inkling-2 mesh state did not advance by the epoch's rows".into());
        }
        Ok(())
    }

    fn admits_prefix_repair(&self) -> bool {
        false
    }

    fn repair_prefix_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _epoch: &ForwardEpoch,
        _keep: usize,
        _tokens: &[u32],
    ) -> Result<()> {
        Err(format!("prefix repair: {NO_MESH}"))
    }

    fn capture_session_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _epoch: &ForwardEpoch,
    ) -> Result<MeshCheckpointId> {
        Err(format!("session capture: {NO_MESH}"))
    }

    fn probe_session_rank(
        &mut self,
        _owner: usize,
        _epoch: &ForwardEpoch,
        _piece: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("session restore: {NO_MESH}"))
    }

    fn restore_session_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _epoch: &ForwardEpoch,
        _checkpoint: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("session restore: {NO_MESH}"))
    }

    /// The rollback: drop the turn's rows, as `reset_session_state` does.
    fn reset_rank(&mut self, owner: usize, gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown Inkling-2 mesh rank".into());
        }
        self.prepared = None;
        self.bundle.reset_session_state(gpu)
    }

    fn checkpoint_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _key: &MeshCheckpointKey,
    ) -> Result<MeshCheckpointId> {
        Err(format!("checkpoint: {NO_MESH}"))
    }

    fn restore_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _key: &MeshCheckpointKey,
        _ticket: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("checkpoint restore: {NO_MESH}"))
    }

    fn validate_finalize_rank(
        &mut self,
        _owner: usize,
        _key: &MeshCheckpointKey,
        _ticket: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("checkpoint finalize: {NO_MESH}"))
    }

    fn finalize_rank(
        &mut self,
        _owner: usize,
        _key: &MeshCheckpointKey,
        _ticket: MeshCheckpointId,
    ) {
        // Unreachable: `checkpoint_rank` never issues a ticket.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_graph_declares_every_visit_and_the_head() {
        let cfg = crate::config::Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let visits = cfg.loop_cfg.n_slot();
        let manifest = inkling2_state_manifest(&cfg, "f16");
        assert_eq!(manifest.len(), 2 * visits);
        let trunk = inkling2_step_graph(&cfg, false, false).unwrap();
        let top1 = inkling2_step_graph(&cfg, true, true).unwrap();
        assert_eq!(top1.ops().len(), trunk.ops().len() + 2);
        assert!(inkling2_step_graph(&cfg, false, true).is_err());
    }
}
