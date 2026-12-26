// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! The one-owner engine-loop description of NemoChonk Nano.
//!
//! The graph is a declaration of the forward chain, not a second forward
//! implementation. Each block contributes its mixer at `block.mix` and, when
//! present, its FFN at that same sublayer. GDP blocks carry recurrent and
//! convolution state; DSA blocks carry an F32 KV cache.

use crate::bundle::NemochonkBundle;
use crate::config::{FfnKind, MixerKind, NemochonkConfig};
use crate::forward::{decode_device, prefill_device, prompt_chunk_limit};
use crate::state::PROMPT_CHUNK_ROWS;
use hipfire_dispatch::pipeline::step_graph::{
    OpDecl, OpKind, ResourceClass, ResourceDecl, SplitRule, StateClass, StepGraph,
};
use hipfire_runtime::mesh_family::{EpochHead, EpochInput, MeshFamily};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::Gpu;

fn graph_error(error: hipfire_dispatch::pipeline::step_graph::StepGraphError) -> String {
    format!("nemochonk step graph: {error}")
}

/// The persistent state declarations of one NemoChonk configuration.
pub fn nemochonk_state_manifest(cfg: &NemochonkConfig) -> Vec<StateEntry> {
    let mut state = Vec::with_capacity(cfg.blocks.len() * 2);
    for block in &cfg.blocks {
        match block.mixer {
            MixerKind::Gdp => {
                state.push(StateEntry::new(StateKind::Recurrent, block.mix));
                state.push(StateEntry::new(StateKind::Conv, block.mix));
            }
            MixerKind::Dsa => state.push(StateEntry::new(
                StateKind::Kv {
                    quant: "f32".to_string(),
                },
                block.mix,
            )),
        }
    }
    state
}

/// The whole-trunk step graph for one output mode.
///
/// All operations are opaque to the mesh splitter. The one-owner executor
/// runs the corresponding forward chain directly; the declaration is used to
/// plan and validate the engine's output modes.
pub fn nemochonk_step_graph(
    cfg: &NemochonkConfig,
    head: bool,
    top1: bool,
) -> Result<StepGraph, String> {
    if cfg.n_layers == 0 || cfg.blocks.is_empty() {
        return Err("nemochonk step graph: the model has no blocks".into());
    }
    if top1 && !head {
        return Err("nemochonk step graph: top-1 rows require the LM head".into());
    }
    if let Some(block) = cfg.blocks.iter().find(|block| block.mix >= cfg.n_layers) {
        return Err(format!(
            "nemochonk step graph: block mixer {} is outside {} sublayers",
            block.mix, cfg.n_layers
        ));
    }

    let mut graph = StepGraph::new();
    let mut resource = |class: ResourceClass, shape: &[usize]| {
        graph
            .add_resource(ResourceDecl {
                class,
                shape: shape.to_vec(),
                alias: None,
            })
            .map_err(graph_error)
    };
    let streams = resource(ResourceClass::Activation, &[3, cfg.dim])?;
    let tokens = resource(ResourceClass::Input, &[1])?;
    let logits = resource(ResourceClass::Output, &[cfg.vocab_size])?;
    let top1_rows = if top1 {
        Some(resource(ResourceClass::Output, &[1])?)
    } else {
        None
    };

    let mut layer_state = Vec::with_capacity(cfg.blocks.len());
    for block in &cfg.blocks {
        let state = match block.mixer {
            MixerKind::Gdp => {
                let q_channels = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
                let k_channels = cfg.gdp.num_householder * q_channels;
                let v_channels = cfg.gdp.num_householder * cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
                let recurrent = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
                let history = cfg.gdp.conv_kernel_size.saturating_sub(1).max(1);
                vec![
                    resource(
                        ResourceClass::State {
                            class: StateClass::Recurrent,
                            layer: block.mix,
                        },
                        &[recurrent],
                    )?,
                    resource(
                        ResourceClass::State {
                            class: StateClass::Conv,
                            layer: block.mix,
                        },
                        &[q_channels + k_channels + v_channels, history],
                    )?,
                ]
            }
            MixerKind::Dsa => vec![resource(
                ResourceClass::State {
                    class: StateClass::Kv,
                    layer: block.mix,
                },
                &[cfg.n_kv_heads * cfg.head_dim],
            )?],
        };
        layer_state.push(state);
    }

    let last_mixer = cfg.blocks.last().expect("nonempty blocks").mix;
    let mut ops = Vec::with_capacity(1 + cfg.blocks.len() * 2 + 2);
    let mut op = |kind: OpKind, layer: usize, reads, writes| {
        ops.push(OpDecl {
            kind,
            layer: Some(layer),
            rule: SplitRule::Opaque,
            reads,
            writes,
        });
    };
    op(OpKind::Embed, 0, vec![tokens], vec![streams]);
    for (block, state) in cfg.blocks.iter().zip(&layer_state) {
        let mut reads = vec![streams];
        reads.extend(state);
        let mut writes = vec![streams];
        writes.extend(state);
        op(
            match block.mixer {
                MixerKind::Gdp => OpKind::GatedDeltaNet,
                MixerKind::Dsa => OpKind::Attend,
            },
            block.mix,
            reads,
            writes,
        );
        if let Some(ffn) = block.ffn {
            op(
                match ffn {
                    FfnKind::Dense => OpKind::GatedMlp,
                    FfnKind::Moe => OpKind::Moe,
                },
                block.mix,
                vec![streams],
                vec![streams],
            );
        }
    }
    if head {
        op(OpKind::Project, last_mixer, vec![streams], vec![logits]);
        if top1 {
            op(
                OpKind::Argmax,
                last_mixer,
                vec![logits],
                vec![top1_rows.expect("top-1 resource")],
            );
        }
    }
    for decl in ops {
        graph.add_op(decl).map_err(graph_error)?;
    }
    Ok(graph)
}

/// Validate the cold-prompt part of the schedule without touching a device.
fn check_prompt_start(
    prompt_len: usize,
    max_ctx: usize,
    cfg: &NemochonkConfig,
    has_index: bool,
    reused: usize,
) -> Result<(), String> {
    if reused != 0 {
        return Err("nemochonk prompt: this family keeps no reusable prompt state".into());
    }
    if prompt_len == 0 {
        return Err("nemochonk prompt: an empty prompt is not a prefill".into());
    }
    if prompt_len > max_ctx {
        let cap = if cfg.n_dsa() > 0 && !has_index {
            format!("dsa.topk {}", cfg.dsa.topk)
        } else {
            format!("max_position_embeddings {}", cfg.max_pos)
        };
        return Err(format!(
            "nemochonk prompt: {prompt_len} tokens exceed max_ctx {max_ctx} ({cap})"
        ));
    }
    Ok(())
}

/// Rows in the next prompt chunk, with the family's own cut-sensitive schedule.
pub(crate) fn prompt_rows_at(
    cfg: &NemochonkConfig,
    position: usize,
    prompt_len: usize,
    max_ctx: usize,
    has_index: bool,
) -> Result<usize, String> {
    check_prompt_start(prompt_len, max_ctx, cfg, has_index, 0)?;
    let remaining = prompt_len.checked_sub(position).ok_or_else(|| {
        format!("nemochonk prompt: position {position} is past prompt length {prompt_len}")
    })?;
    Ok(prompt_chunk_limit(cfg, has_index, position)?.min(remaining))
}

/// The pure input to the step binding's `prepare_epoch` method.
#[derive(Clone, Copy)]
struct EpochCheck<'a> {
    route: MeshRoute,
    rows: usize,
    route_rows: usize,
    start: usize,
    tokens: &'a [u32],
    position: usize,
    capacity: usize,
    vocabulary: usize,
    poisoned: bool,
}

/// Validate one already-staged epoch before any operation is submitted.
fn check_epoch(check: EpochCheck<'_>) -> Result<(), String> {
    let rows = check.rows;
    if rows == 0 {
        return Err("nemochonk mesh epoch: zero rows".into());
    }
    if check.route_rows != rows {
        return Err(format!(
            "nemochonk mesh epoch: route rows {} != actual rows {rows}",
            check.route_rows
        ));
    }
    if check.tokens.len() != rows {
        return Err(format!(
            "nemochonk mesh epoch: {} tokens for {rows} rows",
            check.tokens.len()
        ));
    }
    if check.route == MeshRoute::Verify {
        return Err("nemochonk mesh epoch: Verify is not supported".into());
    }
    if check.route == MeshRoute::Decode && rows != 1 {
        return Err(format!(
            "nemochonk mesh epoch: decode has {rows} rows, expected one"
        ));
    }
    if check.start != check.position {
        return Err(format!(
            "nemochonk mesh epoch: start {} != state position {}",
            check.start, check.position
        ));
    }
    if check.position > check.capacity || rows > check.capacity - check.position {
        return Err(format!(
            "nemochonk mesh epoch: position {} + {rows} rows exceeds capacity {}",
            check.position, check.capacity
        ));
    }
    if check
        .tokens
        .iter()
        .any(|&token| token as usize >= check.vocabulary)
    {
        return Err("nemochonk mesh epoch: token outside the vocabulary".into());
    }
    if rows > PROMPT_CHUNK_ROWS {
        return Err(format!(
            "nemochonk mesh epoch: {rows} rows exceed the {PROMPT_CHUNK_ROWS}-row limit"
        ));
    }
    if check.poisoned {
        return Err("nemochonk mesh epoch: state is poisoned until reset".into());
    }
    Ok(())
}

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a NemoChonk engine load runs on a one-owner mesh".into()),
    }
}

impl MeshFamily for NemochonkBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        nemochonk_step_graph(&self.config, head, top1)
    }

    /// Weights remain where the load placed them; the mesh owns only state
    /// placement.
    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "a NemoChonk load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.position
    }

    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        check_prompt_start(
            prompt.len(),
            self.state.max_ctx,
            &self.config,
            self.state.has_index,
            reused,
        )?;
        self.state.reset(device(gpus)?)
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        _limit: usize,
    ) -> Result<usize> {
        // Several-row and single-row chunks use different kernels, so the
        // family keeps its own cuts instead of adapting them to `limit`.
        prompt_rows_at(
            &self.config,
            self.state.position,
            prompt.len(),
            self.state.max_ctx,
            self.state.has_index,
        )
    }

    fn prompt_rows_done(&mut self, _gpus: &mut Gpus, _prompt: &[u32], _end: usize) -> Result<()> {
        Ok(())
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
            return Err("a NemoChonk decode epoch takes its token from the host".into());
        }
        if input.lanes.is_some() {
            return Err("a NemoChonk engine epoch does not stage lanes".into());
        }
        run(&mut NemochonkEngineBindings {
            bundle: self,
            tokens: input.tokens,
            head: input.head,
            prepared: None,
            ran: false,
        })
    }
}

const NO_MESH: &str = "the NemoChonk one-owner mesh keeps its state on the bundle";

/// One epoch of a NemoChonk load on its one-owner mesh.
struct NemochonkEngineBindings<'a> {
    bundle: &'a mut NemochonkBundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl NemochonkEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("NemoChonk mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for NemochonkEngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        check_epoch(EpochCheck {
            route: epoch.route,
            rows: epoch.actual_rows,
            route_rows: epoch.route_rows,
            start: epoch.start_position,
            tokens: self.tokens,
            position: self.bundle.state.position,
            capacity: self.bundle.state.max_ctx,
            vocabulary: self.bundle.config.vocab_size,
            poisoned: self.bundle.state.poisoned,
        })?;
        self.ran = false;
        self.prepared = Some(*epoch);
        Ok(())
    }

    fn run_ops(
        &mut self,
        owner: usize,
        gpu: &mut Gpu,
        epoch: &ForwardEpoch,
        _ops: &[hipfire_dispatch::pipeline::step_graph::OpId],
    ) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || self.ran {
            return Err("the NemoChonk trunk runs once, on owner 0".into());
        }
        self.ran = true;
        let position = epoch.start_position;
        let run_head = self.head.is_some();
        // Token and position buffers are rewritten from the host for every
        // chunk. Prompt epochs drain by default and device-token decode is
        // off, so no decode-stream drain is needed before the next chunk.
        match (epoch.route, self.tokens) {
            (MeshRoute::Decode, &[token]) => decode_device(
                &self.bundle.config,
                &self.bundle.weights,
                &mut self.bundle.state,
                gpu,
                token,
                position,
                run_head,
            )?,
            (_, tokens) => prefill_device(
                &self.bundle.config,
                &self.bundle.weights,
                &mut self.bundle.state,
                gpu,
                tokens,
                position,
                run_head,
            )?,
        }
        if let Some(head) = self.head {
            let vocab = self.bundle.config.vocab_size;
            let logits = &self.bundle.state.logits;
            gpu.memcpy_dtod_auto(&head.logits.buf, &logits.buf, vocab * 4)
                .map_err(|e| format!("nemochonk mesh head logits: {e:?}"))?;
            if let Some(top1) = head.top1 {
                rdna_compute::tensor_ops::argmax_f32(
                    gpu,
                    &rdna_compute::tensor_ops::ArgmaxF32 {
                        logits,
                        indices: top1,
                        rows: 1,
                        vocab,
                    },
                )
                .map_err(|e| format!("nemochonk mesh head argmax: {e:?}"))?;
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
        Err("a NemoChonk one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("NemoChonk mesh marks before its trunk ran".into());
        }
        if self.bundle.state.position != epoch.start_position + epoch.actual_rows {
            return Err("NemoChonk mesh state did not advance by the epoch's rows".into());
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

    fn reset_rank(&mut self, owner: usize, gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown NemoChonk mesh rank".into());
        }
        self.prepared = None;
        self.ran = false;
        self.bundle.state.reset(gpu)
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
    use super::{
        check_epoch, check_prompt_start, nemochonk_state_manifest, nemochonk_step_graph,
        prompt_rows_at, EpochCheck,
    };
    use crate::bundle::NemochonkBundle;
    use crate::config::{NemochonkConfig, NANO_PARAMS_JSON};
    use crate::forward::{decode_step, prefill_device};
    use crate::small_model::SmallModelFile;
    use crate::state::{NemochonkState, PROMPT_CHUNK_ROWS};
    use crate::weights::NemochonkWeights;
    use hipfire_dispatch::pipeline::step_graph::{ResourceClass, StateClass};
    use hipfire_runtime::device_mesh::DeviceMesh;
    use hipfire_runtime::hfq::HfqFile;
    use hipfire_runtime::mesh_family::{
        DecodeOut, EpochInput, MeshFamily, MeshRequest, MeshRunner,
    };
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::split_program;
    use hipfire_runtime::multi_gpu::executor::{ForwardEpoch, MeshRoute};
    use hipfire_runtime::multi_gpu::Gpus;
    use hipfire_runtime::weight_manifest::{plan_manifest, StateKind};
    use rdna_compute::Gpu;

    fn nano_config() -> NemochonkConfig {
        NemochonkConfig::from_json(NANO_PARAMS_JSON).expect("Nano params parse")
    }

    /// Every output mode plans on a one-owner mesh with the state manifest
    /// alone, exactly as `MeshRunner::begin` plans it.
    #[test]
    fn step_program_plans_on_a_one_owner_mesh() {
        let cfg = nano_config();
        let mesh = DeviceMesh::single().unwrap();
        let placement = BandPlacement::uniform(&mesh, cfg.n_layers).unwrap();
        let state = nemochonk_state_manifest(&cfg);
        let planned = plan_manifest(&[], &state, &mesh, cfg.n_layers, &placement).unwrap();
        for (head, top1) in [(false, false), (true, false), (true, true)] {
            let graph = nemochonk_step_graph(&cfg, head, top1).unwrap();
            split_program(&graph, &planned, &mesh).unwrap();
        }
    }

    #[test]
    fn step_graph_counts() {
        let cfg = nano_config();
        assert_eq!(
            nemochonk_step_graph(&cfg, false, false)
                .unwrap()
                .ops()
                .len(),
            73
        );
        assert_eq!(
            nemochonk_step_graph(&cfg, true, false).unwrap().ops().len(),
            74
        );
        assert_eq!(
            nemochonk_step_graph(&cfg, true, true).unwrap().ops().len(),
            75
        );

        // Five mixers and three FFNs; the final two blocks have no FFN.
        let small = NemochonkConfig::from_json(crate::small_model::TINY_CONFIG_JSON)
            .expect("small params parse");
        assert_eq!(small.blocks.len(), 5);
        assert!(small.blocks.iter().any(|block| block.ffn.is_none()));
        assert_eq!(
            nemochonk_step_graph(&small, false, false)
                .unwrap()
                .ops()
                .len(),
            9
        );
        assert_eq!(
            nemochonk_step_graph(&small, true, false)
                .unwrap()
                .ops()
                .len(),
            10
        );
        assert_eq!(
            nemochonk_step_graph(&small, true, true)
                .unwrap()
                .ops()
                .len(),
            11
        );
        assert!(nemochonk_step_graph(&small, false, true).is_err());
    }

    #[test]
    fn manifest_counts() {
        let cfg = nano_config();
        let manifest = nemochonk_state_manifest(&cfg);
        assert_eq!(
            manifest
                .iter()
                .filter(|entry| matches!(&entry.kind, StateKind::Recurrent))
                .count(),
            32
        );
        assert_eq!(
            manifest
                .iter()
                .filter(|entry| matches!(&entry.kind, StateKind::Conv))
                .count(),
            32
        );
        assert_eq!(
            manifest
                .iter()
                .filter(|entry| matches!(&entry.kind, StateKind::Kv { .. }))
                .count(),
            8
        );
        assert!(manifest
            .iter()
            .all(|entry| entry.layer().is_some_and(|layer| layer < cfg.n_layers)));

        let graph = nemochonk_step_graph(&cfg, true, true).unwrap();
        for resource in graph.resources() {
            let ResourceClass::State { class, layer } = &resource.class else {
                continue;
            };
            let found = manifest.iter().any(|entry| {
                if entry.layer() != Some(*layer) {
                    return false;
                }
                matches!(
                    (&entry.kind, class),
                    (StateKind::Recurrent, StateClass::Recurrent)
                        | (StateKind::Conv, StateClass::Conv)
                        | (StateKind::Kv { .. }, StateClass::Kv)
                )
            });
            assert!(
                found,
                "graph state {class:?} at {layer} is not in the manifest"
            );
        }
    }

    #[test]
    fn prompt_schedule() {
        let cfg = nano_config();
        let max_ctx = 2048;
        let mut position = 0;
        let mut chunks = Vec::new();
        while position < 130 {
            let rows = prompt_rows_at(&cfg, position, 130, max_ctx, false).unwrap();
            assert!(rows > 0);
            chunks.push(rows);
            position += rows;
        }
        let mut expected = vec![PROMPT_CHUNK_ROWS; 130 / PROMPT_CHUNK_ROWS];
        if !130usize.is_multiple_of(PROMPT_CHUNK_ROWS) {
            expected.push(130 % PROMPT_CHUNK_ROWS);
        }
        assert_eq!(chunks, expected);

        position = 0;
        let mut last = 0;
        while position < 2048 {
            let rows = prompt_rows_at(&cfg, position, 2048, max_ctx, false).unwrap();
            assert!(rows > 0);
            last = rows;
            position += rows;
        }
        assert_eq!(position, 2048);
        assert_eq!(
            last, PROMPT_CHUNK_ROWS,
            "a full context ends on a full chunk"
        );

        for prompt_len in [0, 2049] {
            let error = check_prompt_start(prompt_len, max_ctx, &cfg, false, 0)
                .expect_err("invalid prompt length");
            if prompt_len == 2049 {
                assert!(error.contains("2049"));
                assert!(error.contains("2048") && error.contains("dsa.topk"));
            }
            assert!(prompt_rows_at(&cfg, 0, prompt_len, max_ctx, false).is_err());
        }
        let error = check_prompt_start(1, max_ctx, &cfg, false, 1)
            .expect_err("reused state is not supported");
        assert!(error.contains("no reusable prompt state"));
    }

    #[test]
    fn prompt_schedule_with_index() {
        let cfg = nano_config();
        let max_ctx = 2200;
        let mut position = 0;
        let mut chunks = Vec::new();
        while position < 2200 {
            let rows = prompt_rows_at(&cfg, position, 2200, max_ctx, true).unwrap();
            assert!(rows > 0);
            if position < cfg.dsa.topk {
                assert!(
                    position + rows <= cfg.dsa.topk,
                    "chunk at {position}+{rows} crosses dsa.topk {}",
                    cfg.dsa.topk
                );
            }
            chunks.push(rows);
            position += rows;
        }
        let mut expected = vec![PROMPT_CHUNK_ROWS; cfg.dsa.topk / PROMPT_CHUNK_ROWS];
        let mut remaining = 2200 - cfg.dsa.topk;
        while remaining > 0 {
            let take = remaining.min(PROMPT_CHUNK_ROWS);
            expected.push(take);
            remaining -= take;
        }
        assert_eq!(chunks, expected);
        assert_eq!(position, 2200);

        let error = check_prompt_start(2201, max_ctx, &cfg, true, 0)
            .expect_err("prompt longer than capacity");
        assert!(error.contains("2201") && error.contains("2200"));
        assert!(error.contains("max_position_embeddings"));
        assert!(prompt_rows_at(&cfg, 0, 2201, max_ctx, true).is_err());

        let error = check_prompt_start(1_048_577, 1_048_576, &cfg, true, 0)
            .expect_err("prompt longer than model capacity");
        assert!(error.contains("1048577") && error.contains("1048576"));
    }

    #[test]
    fn epoch_checks() {
        let tokens = [3, 17, 42];
        let one = [3];
        let outside = [128];
        let many = vec![0u32; PROMPT_CHUNK_ROWS + 1];
        let valid = EpochCheck {
            route: MeshRoute::Prefill,
            rows: 3,
            route_rows: 3,
            start: 0,
            tokens: &tokens,
            position: 0,
            capacity: 2048,
            vocabulary: 128,
            poisoned: false,
        };
        assert!(check_epoch(valid).is_ok(), "valid prefill");
        let decode = EpochCheck {
            route: MeshRoute::Decode,
            rows: 1,
            route_rows: 1,
            tokens: &one,
            ..valid
        };
        assert!(check_epoch(decode).is_ok(), "valid decode");

        let refusals = [
            (
                "zero rows",
                EpochCheck {
                    rows: 0,
                    route_rows: 0,
                    tokens: &[],
                    ..valid
                },
            ),
            (
                "route rows",
                EpochCheck {
                    route_rows: 2,
                    ..valid
                },
            ),
            (
                "token count",
                EpochCheck {
                    tokens: &tokens[..2],
                    ..valid
                },
            ),
            (
                "verify",
                EpochCheck {
                    route: MeshRoute::Verify,
                    ..valid
                },
            ),
            (
                "multi-row decode",
                EpochCheck {
                    route: MeshRoute::Decode,
                    rows: 2,
                    route_rows: 2,
                    tokens: &tokens[..2],
                    ..valid
                },
            ),
            ("wrong start", EpochCheck { start: 1, ..valid }),
            (
                "capacity",
                EpochCheck {
                    start: 2047,
                    position: 2047,
                    ..valid
                },
            ),
            (
                "vocabulary",
                EpochCheck {
                    rows: 1,
                    route_rows: 1,
                    tokens: &outside,
                    ..valid
                },
            ),
            (
                "row limit",
                EpochCheck {
                    rows: PROMPT_CHUNK_ROWS + 1,
                    route_rows: PROMPT_CHUNK_ROWS + 1,
                    tokens: &many,
                    ..valid
                },
            ),
            (
                "poisoned",
                EpochCheck {
                    poisoned: true,
                    ..valid
                },
            ),
        ];
        for (name, check) in refusals {
            assert!(check_epoch(check).is_err(), "{name} must be refused");
        }
    }

    fn load_small_bundle(gpu: &mut Gpu, tag: &str, max_ctx: usize) -> NemochonkBundle {
        let fixture = SmallModelFile::new(tag);
        let mut hfq = HfqFile::open(&fixture.path).expect("open small HFQ for engine GPU");
        let weights = NemochonkWeights::load(&mut hfq, &fixture.config, gpu)
            .expect("load small engine GPU weights");
        let state = NemochonkState::new(gpu, &fixture.config, max_ctx, weights.has_index())
            .expect("allocate small engine GPU state");
        let mesh_state = nemochonk_state_manifest(&fixture.config);
        NemochonkBundle {
            config: fixture.config.clone(),
            weights,
            state,
            eos_tok: 0,
            stop_tokens: Vec::new(),
            mesh_state,
        }
    }

    fn assert_same_bits(label: &str, got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len(), "{label}: logit count");
        for (i, (&got, &expected)) in got.iter().zip(expected).enumerate() {
            assert!(
                got.is_finite() && expected.is_finite(),
                "{label}: non-finite logit {i}"
            );
            assert_eq!(got.to_bits(), expected.to_bits(), "{label}: logit {i}");
        }
    }

    fn run_prompt(
        runner: &mut MeshRunner,
        bundle: &mut NemochonkBundle,
        gpus: &mut Gpus,
        request: &MeshRequest,
        prompt: &[u32],
    ) -> Vec<f32> {
        bundle.begin_prompt(gpus, prompt, 0).expect("begin prompt");
        let mut end = 0;
        let mut final_logits = None;
        while end < prompt.len() {
            let (next, logits) = runner
                .prompt_epoch(request, bundle, gpus, prompt, prompt.len())
                .expect("prompt epoch");
            assert!(next > end && next <= prompt.len(), "prompt must advance");
            end = next;
            if let Some(logits) = logits {
                final_logits = Some(logits);
            }
        }
        final_logits.expect("the prompt end returns its logits")
    }

    struct EnginePass {
        prompt: Vec<f32>,
        logits: Vec<Vec<f32>>,
        top1: Vec<u32>,
    }

    fn run_engine_pass(
        runner: &mut MeshRunner,
        bundle: &mut NemochonkBundle,
        gpus: &mut Gpus,
        prompt: &[u32],
        decode: &[u32],
        top1: bool,
    ) -> EnginePass {
        let request = runner.begin(bundle, gpus).expect("begin engine request");
        let prompt = run_prompt(runner, bundle, gpus, &request, prompt);
        let mut logits = Vec::new();
        let mut picks = Vec::new();
        for &token in decode {
            let (_, out) = runner
                .decode_epoch(&request, bundle, gpus, Some(token), top1, false)
                .expect("decode epoch");
            match out {
                DecodeOut::Logits(row) => logits.push(row),
                DecodeOut::Top1(pick) => picks.push(pick),
                DecodeOut::Device => panic!("host-token epochs must drain"),
            }
        }
        runner.end(request, gpus).expect("end engine request");
        EnginePass {
            prompt,
            logits,
            top1: picks,
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn engine_loop_matches_forward_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let mut bundle = load_small_bundle(&mut gpu, "engine-loop", 128);
        let prompt: Vec<u32> = (0..70).map(|i| ((i * 17 + 3) % 128) as u32).collect();
        let decode = [3, 17, 42, 5, 60];
        let mesh = DeviceMesh::single().expect("one-owner mesh");
        Gpus::lend_single(&mut gpu, &mesh, bundle.config.n_layers, |gpus| {
            // The reference uses the same `prompt_rows_at` prefill cuts and
            // one-row decode calls, with downloads only for the rows being compared.
            let (expected_prompt, expected_decode) = {
                let gpu = &mut gpus.devices[0];
                bundle.state.reset(gpu).expect("reset reference state");
                let mut chunks = Vec::new();
                let mut cut = 0;
                while cut < prompt.len() {
                    let rows = prompt_rows_at(
                        &bundle.config,
                        cut,
                        prompt.len(),
                        128,
                        bundle.state.has_index,
                    )
                    .expect("reference prompt chunk rows");
                    chunks.push(&prompt[cut..cut + rows]);
                    cut += rows;
                }
                let mut base = 0;
                let mut final_logits = None;
                for chunk in chunks {
                    let run_head = base + chunk.len() == prompt.len();
                    prefill_device(
                        &bundle.config,
                        &bundle.weights,
                        &mut bundle.state,
                        gpu,
                        chunk,
                        base,
                        run_head,
                    )
                    .expect("reference prefill chunk");
                    if run_head {
                        final_logits = Some(
                            gpu.download_f32(&bundle.state.logits)
                                .expect("download reference prompt logits"),
                        );
                    }
                    base += chunk.len();
                }
                let mut rows = Vec::new();
                for &token in &decode {
                    let position = bundle.state.position;
                    rows.push(
                        decode_step(
                            &bundle.config,
                            &bundle.weights,
                            &mut bundle.state,
                            gpu,
                            token,
                            position,
                        )
                        .expect("reference decode"),
                    );
                }
                (final_logits.expect("reference prompt logits"), rows)
            };

            // One runner per load: the devices remember its operation ids.
            let mut runner = MeshRunner::new(mesh.clone()).expect("one-owner runner");
            let logits_pass =
                run_engine_pass(&mut runner, &mut bundle, gpus, &prompt, &decode, false);
            let top1_pass = run_engine_pass(&mut runner, &mut bundle, gpus, &prompt, &decode, true);
            assert_same_bits("engine prompt", &logits_pass.prompt, &expected_prompt);
            assert_same_bits("top-1 pass prompt", &top1_pass.prompt, &expected_prompt);
            assert_eq!(logits_pass.logits.len(), decode.len());
            assert_eq!(top1_pass.top1.len(), decode.len());
            for (i, expected) in expected_decode.iter().enumerate() {
                assert_same_bits(
                    &format!("engine decode {i}"),
                    &logits_pass.logits[i],
                    expected,
                );
                let pick = top1_pass.top1[i] as usize;
                assert!(pick < expected.len(), "top-1 id is outside the vocabulary");
                let largest = expected.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(
                    expected[pick].to_bits(),
                    largest.to_bits(),
                    "top-1 row {i} does not select the largest logit"
                );
            }
        });
        bundle.state.free_gpu(&mut gpu);
        bundle.weights.free_gpu(&mut gpu);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn engine_reset_after_error_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let mut bundle = load_small_bundle(&mut gpu, "engine-reset", 128);
        let prompt = [3, 17, 42, 5];
        let mesh = DeviceMesh::single().expect("one-owner mesh");
        Gpus::lend_single(&mut gpu, &mesh, bundle.config.n_layers, |gpus| {
            let mut runner = MeshRunner::new(mesh.clone()).expect("one-owner runner");
            let request = runner.begin(&bundle, gpus).expect("begin engine request");
            let first = run_prompt(&mut runner, &mut bundle, gpus, &request, &prompt);

            // `decode_epoch` derives its start from the family position. Use a
            // hand-made epoch to present the wrong start and exercise the
            // binding refusal without submitting any device work.
            let epoch = ForwardEpoch {
                mesh_epoch: gpus.mesh.epoch(),
                load_id: 0,
                request_id: 0,
                op_id: 0,
                route: MeshRoute::Decode,
                start_position: bundle.state.position + 1,
                actual_rows: 1,
                route_rows: 1,
                policy_id: 1,
            };
            let token = [3];
            let input = EpochInput {
                tokens: &token,
                route: MeshRoute::Decode,
                route_rows: 1,
                head: None,
                device_token: None,
                edge_epochs: Vec::new(),
                lanes: None,
            };
            let refusal =
                bundle.with_bindings(input, &mut |bindings| bindings.prepare_epoch(&epoch));
            let error = refusal.expect_err("a wrong decode position must be refused");
            assert!(error.contains("start") && error.contains("state position"));

            runner
                .reset(&mut bundle, gpus)
                .expect("reset after refusal");
            assert!(!bundle.state.poisoned);
            assert_eq!(bundle.state.position, 0, "reset must rewind the state");
            let second = run_prompt(&mut runner, &mut bundle, gpus, &request, &prompt);
            assert_same_bits("prompt after reset", &second, &first);
            runner.end(request, gpus).expect("end engine request");
        });
        bundle.state.free_gpu(&mut gpu);
        bundle.weights.free_gpu(&mut gpu);
    }
}
