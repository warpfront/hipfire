// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Raon-1-mini's engine-loop family contract ([`MeshFamily`]) on a one-owner
//! mesh: the declared step program, the prompt schedule of
//! [`RaonBundle::session_prefill`] and the bindings that run one epoch as the
//! legacy loop does. The runner (`hipfire_runtime::mesh_family`) plans,
//! submits, drains and resets.
//!
//! Resident epochs use the legacy entries. The runtime lane store binds
//! packed decode rows or exact singleton rows on independent states.
//! A pipeline load (partial bands) declares no family.
//!
//! The session cache keeps cold-exact prompt snapshots only: a committed or
//! cancelled turn publishes its snapshots, never decoded rows
//! ([`crate::session`]).

use crate::bundle::RaonBundle;
use crate::config::RaonConfig;
use crate::mesh::{raon_step_graph, RAON_LOGITS_RESOURCE};
use hipfire_dispatch::pipeline::step_graph::{
    OpDecl, OpId, OpKind, ResourceClass, ResourceDecl, SplitRule, StepGraph,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::mesh_family::{EpochHead, EpochInput, LaneRows, MeshFamily, MeshLanes};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::weight_manifest::{StateEntry, WeightEntry};
use rdna_compute::Gpu;

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Raon engine load runs on a one-owner mesh".into()),
    }
}

/// [`raon_step_graph`] with the head's device argmax when `top1`.
fn engine_step_graph(cfg: &RaonConfig, head: bool, top1: bool) -> Result<StepGraph> {
    if top1 && !head {
        return Err("Raon step graph: top-1 rows require the LM head".into());
    }
    let mut graph = raon_step_graph(cfg, head)?;
    if top1 {
        let error = |e| format!("Raon step graph: {e}");
        let rows = graph
            .add_resource(ResourceDecl {
                class: ResourceClass::Output,
                shape: vec![1],
                alias: None,
            })
            .map_err(error)?;
        graph
            .add_op(OpDecl {
                kind: OpKind::Argmax,
                layer: Some(cfg.n_layers - 1),
                rule: SplitRule::Opaque,
                reads: vec![RAON_LOGITS_RESOURCE],
                writes: vec![rows],
            })
            .map_err(error)?;
    }
    Ok(graph)
}

impl MeshFamily for RaonBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        engine_step_graph(&self.config, head, top1)
    }

    /// The one-owner mesh places no weight (they stay where the load put
    /// them).
    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        if !self.weights.band.is_whole() {
            return Err("a Raon pipeline band keeps its legacy loop".into());
        }
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "a Raon load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.n_tokens()
    }

    /// As [`RaonBundle::session_prefill`] begins: restore a grid snapshot or
    /// start cold.
    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        self.session_begin(device(gpus)?, prompt, reused, SessionRoute::Ar)
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        _limit: usize,
    ) -> Result<usize> {
        // Keep the singleton prefill steps and their armed snapshot cuts.
        let pos = self.n_tokens();
        Ok(self.session_piece_end(pos, prompt.len())? - pos)
    }

    fn prompt_rows_done(&mut self, gpus: &mut Gpus, _prompt: &[u32], end: usize) -> Result<()> {
        self.session_reached(device(gpus)?, end)
    }

    fn reserve_decode(&mut self, gpus: &mut Gpus, new_tokens: usize) {
        if let Ok(gpu) = device(gpus) {
            let position = self.n_tokens();
            ArchModel::map_ahead_for_decode(self, gpu, position, new_tokens, 0);
        }
    }

    fn prepare_epoch(&mut self, _gpus: &mut Gpus, _route: MeshRoute, rows: usize) -> Result<usize> {
        Ok(rows)
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.lanes.store.as_ref()?;
        Some(self)
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.device_token.is_some() {
            return Err("a Raon decode epoch takes its token from the host".into());
        }
        run(&mut RaonEngineBindings {
            bundle: self,
            tokens: input.tokens,
            head: input.head,
            lanes: input.lanes,
            prepared: None,
            ran: false,
        })
    }
}

const NO_MESH: &str = "the Raon one-owner mesh keeps its session and rollback on the bundle";

/// One epoch of a Raon load on its one-owner mesh.
struct RaonEngineBindings<'a> {
    bundle: &'a mut RaonBundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl RaonEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Raon mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for RaonEngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let at = self.bundle.n_tokens();
        if rows == 0
            || epoch.route_rows != rows
            || self.tokens.len() != rows
            || if self.lanes.is_some() {
                epoch.route != MeshRoute::Decode
            } else {
                epoch.route == MeshRoute::Verify
                    || (epoch.route == MeshRoute::Decode && rows != 1)
                    || epoch.start_position != at
                    || at + rows > self.bundle.max_seq()
            }
        {
            return Err(format!(
                "invalid Raon mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {})",
                epoch.route,
                epoch.start_position,
                self.bundle.max_seq()
            ));
        }
        if self
            .tokens
            .iter()
            .any(|&token| token as usize >= self.bundle.config.vocab)
        {
            return Err("Raon mesh token is outside the vocabulary".into());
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
            return Err("the Raon trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = &self.lanes {
            return hipfire_runtime::lane_store::packed::decode(
                self.bundle,
                gpu,
                self.tokens,
                rows,
            );
        }
        match (epoch.route, self.tokens) {
            (MeshRoute::Decode, &[token]) => self.bundle.decode_step(gpu, token)?,
            (_, tokens) => self
                .bundle
                .engine_prompt_chunk(gpu, tokens, self.head.is_some())?,
        }
        if let Some(head) = self.head {
            let vocab = self.bundle.config.vocab;
            let logits = self.bundle.logits();
            gpu.memcpy_dtod_auto(&head.logits.buf, &logits.buf, vocab * 4)
                .map_err(|e| format!("raon mesh head logits: {e:?}"))?;
            if let Some(top1) = head.top1 {
                // The legacy greedy pick's kernel: BF16-rounded logits tie
                // often, and argmax kernels break ties differently.
                rdna_compute::tensor_ops::argmax_f32(
                    gpu,
                    &rdna_compute::tensor_ops::ArgmaxF32 {
                        logits: &logits.sub_offset(0, vocab),
                        indices: top1,
                        rows: 1,
                        vocab,
                    },
                )
                .map_err(|e| format!("raon mesh head argmax: {e:?}"))?;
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
        Err("a Raon one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Raon mesh marks before its trunk ran".into());
        }
        if self.bundle.n_tokens() != epoch.start_position + epoch.actual_rows {
            return Err("Raon mesh state did not advance by the epoch's rows".into());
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

    /// The rollback: drop the turn's rows and the live session state, as
    /// `ArchModel::reset_session_state` does.
    fn reset_rank(&mut self, owner: usize, gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown Raon mesh rank".into());
        }
        self.prepared = None;
        self.bundle.reset(gpu)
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
    use super::engine_step_graph;
    use crate::config::RaonConfig;
    use crate::mesh::raon_state_manifest;
    use hipfire_runtime::device_mesh::DeviceMesh;
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::split_program;
    use hipfire_runtime::weight_manifest::plan_manifest;

    /// Every output mode plans on a one-owner mesh (the engine's
    /// `MeshRunner::begin`), with the state manifest alone.
    #[test]
    fn step_program_plans_on_a_one_owner_mesh() {
        let cfg = RaonConfig::from_json(&serde_json::json!({"model_type": "raon1_mini"})).unwrap();
        let mesh = DeviceMesh::single().unwrap();
        let placement = BandPlacement::uniform(&mesh, cfg.n_layers).unwrap();
        let state = raon_state_manifest(&cfg);
        let planned = plan_manifest(&[], &state, &mesh, cfg.n_layers, &placement).unwrap();
        for (head, top1) in [(false, false), (true, false), (true, true)] {
            let graph = engine_step_graph(&cfg, head, top1).unwrap();
            split_program(&graph, &planned, &mesh).unwrap();
        }
    }
}
