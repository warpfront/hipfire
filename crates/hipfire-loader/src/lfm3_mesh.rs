// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Text-only LFM3's engine-loop family.
mod lanes;
pub(crate) use lanes::supports_engine_lanes;

use crate::Lfm3Bundle;
use hipfire_dispatch::pipeline::step_graph::{
    OpDecl, OpId, OpKind, ResourceClass, ResourceDecl, SplitRule, StateClass, StepGraph,
};
use hipfire_runtime::mesh_family::{EpochHead, EpochInput, LaneRows, MeshFamily, MeshLanes};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::{
    stride_boundaries, RowStream, SessionCache, SessionDriver, SessionRoute, SessionState,
    SnapshotParts, StateLayout, StatePart,
};
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::tensor_ops::{argmax_f32, copy_regions, ArgmaxF32, CopyRegion};
use rdna_compute::{DType, Gpu, GpuTensor};

const SESSION_STRIDE: usize = 256;
const NO_MESH: &str = "the LFM3 one-owner mesh has no band boundary";

fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("an LFM3 engine loop runs on one owner".into()),
    }
}

pub(crate) fn state_manifest(cfg: &crate::lfm3::config::Lfm3Config) -> Vec<StateEntry> {
    cfg.layer_types
        .iter()
        .enumerate()
        .map(|(layer, kind)| {
            let state = if kind.is_attention() {
                StateKind::Kv { quant: "q8".into() }
            } else {
                StateKind::Conv
            };
            StateEntry::new(state, layer)
        })
        .collect()
}

fn step_graph(cfg: &crate::lfm3::config::Lfm3Config, head: bool, top1: bool) -> Result<StepGraph> {
    use crate::lfm3::config::MixerKind;

    if cfg.num_hidden_layers == 0
        || cfg.layer_types.len() != cfg.num_hidden_layers
        || cfg.hidden_size == 0
        || cfg.vocab_size == 0
        || cfg.conv_kernel_size == 0
    {
        return Err("LFM3 step graph: invalid layer or tensor configuration".into());
    }
    if top1 && !head {
        return Err("LFM3 step graph: top-1 rows require the LM head".into());
    }

    let error = |e| format!("LFM3 step graph: {e}");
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
    let hidden = resource(ResourceClass::Activation, &[cfg.hidden_size])?;
    let token = resource(ResourceClass::Input, &[1])?;
    let logits = resource(ResourceClass::Output, &[cfg.vocab_size])?;
    let top1_rows = resource(ResourceClass::Output, &[1])?;
    let conv_width = cfg.hidden_size * cfg.conv_kernel_size.saturating_sub(1);
    let kv_width = cfg.kv_dim();
    let mut ops =
        Vec::with_capacity(1 + cfg.num_hidden_layers * 2 + usize::from(head) + usize::from(top1));
    let mut op = |kind, layer, reads: Vec<_>, writes: Vec<_>| {
        ops.push(OpDecl {
            kind,
            layer: Some(layer),
            rule: SplitRule::Opaque,
            reads,
            writes,
        });
    };

    op(OpKind::Embed, 0, vec![token], vec![hidden]);
    for (layer, kind) in cfg.layer_types.iter().enumerate() {
        match kind {
            MixerKind::Conv => {
                let state = resource(
                    ResourceClass::State {
                        class: StateClass::Conv,
                        layer,
                    },
                    &[conv_width],
                )?;
                op(
                    OpKind::GatedShortConv,
                    layer,
                    vec![hidden, state],
                    vec![hidden, state],
                );
            }
            MixerKind::FullAttention | MixerKind::SlidingAttention => {
                let state = resource(
                    ResourceClass::State {
                        class: StateClass::Kv,
                        layer,
                    },
                    &[kv_width],
                )?;
                op(
                    OpKind::GatedAttention,
                    layer,
                    vec![hidden, state],
                    vec![hidden, state],
                );
            }
        }
        op(OpKind::GatedMlp, layer, vec![hidden], vec![hidden]);
    }
    if head {
        let last = cfg.num_hidden_layers - 1;
        op(OpKind::Project, last, vec![hidden], vec![logits]);
        if top1 {
            op(OpKind::Argmax, last, vec![logits], vec![top1_rows]);
        }
    }
    for decl in ops {
        graph.add_op(decl).map_err(error)?;
    }
    Ok(graph)
}

impl Lfm3Bundle {
    pub(crate) fn is_text_only(&self) -> bool {
        self.vision_config.is_none()
            && self.vision_weights.is_none()
            && self.audio_config.is_none()
            && self.audio_weights.is_none()
            && self.depth_config.is_none()
            && self.depth_weights.is_none()
    }

    pub(crate) fn attach_session_cache(&mut self, cache: SessionCache) {
        self.session = Some(SessionDriver::new(cache));
    }

    pub(crate) fn session(&self) -> Option<&SessionDriver> {
        self.session.as_ref()
    }

    pub(crate) fn with_session<R>(
        &mut self,
        f: impl FnOnce(&mut SessionDriver, &mut Self) -> R,
    ) -> Option<R> {
        let mut session = self.session.take()?;
        let result = f(&mut session, self);
        self.session = Some(session);
        Some(result)
    }
}

pub(crate) fn reset_after_abort(bundle: &mut Lfm3Bundle, gpu: &mut Gpu) -> Result<()> {
    if let Some(readback) = bundle.token_readback.as_mut() {
        readback
            .complete(&gpu.hip)
            .map_err(|e| format!("lfm3: retire device token readback: {e:?}"))?;
    }
    if let Some(session) = bundle.session.as_mut() {
        session.abort(gpu);
    }
    bundle.last_device_token = None;
    bundle.state.reset(gpu)?;
    bundle.state.kv.compact_offset = 0;
    Ok(())
}

impl SessionState for Lfm3Bundle {
    fn snapshot_scope(&self, route: SessionRoute) -> Option<String> {
        (route == SessionRoute::Ar && self.is_text_only() && self.state.kv.quant_q8).then(|| {
            format!(
                "lfm3/q8/conv{}/seq{}",
                self.config.conv_kernel_size, self.state.max_seq
            )
        })
    }

    fn snapshot_boundaries(&self, prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
        let mut boundaries = stride_boundaries(SESSION_STRIDE, prompt, None, after, up_to);
        if up_to == prompt.len() && prompt.len() > after && boundaries.last() != Some(&prompt.len())
        {
            boundaries.push(prompt.len());
        }
        boundaries
    }

    fn snapshot_parts(
        &mut self,
        _route: SessionRoute,
        position: usize,
    ) -> Result<SnapshotParts<'_>> {
        if self.state.n_tokens != position {
            return Err(format!(
                "lfm3 session capture: state at {}, not {position}",
                self.state.n_tokens
            ));
        }
        Ok(SnapshotParts {
            meta: (position as u64).to_le_bytes().to_vec(),
            layout: self.layout(position)?,
        })
    }

    fn restore_parts(
        &mut self,
        _gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<StateLayout<'_>> {
        let position = meta_position(meta)?;
        if position == 0 || position >= self.state.max_seq {
            return Err(format!(
                "lfm3 session restore: position {position} on a state of {} rows",
                self.state.max_seq
            ));
        }
        self.layout(position)
    }

    fn finish_restore(&mut self, _gpu: &mut Gpu, _route: SessionRoute, meta: &[u8]) -> Result<()> {
        self.state.n_tokens = meta_position(meta)?;
        self.state.kv.compact_offset = 0;
        Ok(())
    }

    fn live_position(&self, _route: SessionRoute) -> Option<usize> {
        Some(self.state.n_tokens)
    }

    fn growth_reserve_bytes(&self, _gpu: &Gpu, _through: usize) -> u64 {
        0
    }

    fn reset(&mut self, gpu: &mut Gpu) -> Result<()> {
        self.state.reset(gpu)?;
        self.state.kv.compact_offset = 0;
        Ok(())
    }
}

impl Lfm3Bundle {
    fn layout(&self, position: usize) -> Result<StateLayout<'_>> {
        let cap = self.state.kv.physical_cap;
        if cap == 0 || position > cap {
            return Err(format!(
                "lfm3 session layout: position {position} outside KV capacity {cap}"
            ));
        }
        let mut rows = Vec::with_capacity(self.state.kv.k_gpu.len() + self.state.kv.v_gpu.len());
        for tensor in self.state.kv.k_gpu.iter().chain(&self.state.kv.v_gpu) {
            let row_bytes = tensor.buf.size() / cap;
            rows.push(RowStream {
                buf: &tensor.buf,
                row_bytes,
                rows: position,
            });
        }
        let fixed = self
            .state
            .conv_states
            .iter()
            .map(|tensor| StatePart {
                buf: &tensor.buf,
                offset: 0,
                bytes: tensor.buf.size(),
            })
            .collect();
        Ok(StateLayout { fixed, rows })
    }

    /// Enqueue a byte-exact backup of every conv ring before a device-token
    /// feed (HIPF-2266). A device-token epoch feeds the previous row's argmax
    /// before the host classifies it, so a terminal row runs uncommitted and
    /// leaves the state one row past the wire history; the commit rewind
    /// restores this backup. Takes the bundle's disjoint fields so the
    /// caller can hold the token-readback borrow across the call.
    pub(crate) fn backup_conv_rings(
        gpu: &mut Gpu,
        config: &crate::lfm3::config::Lfm3Config,
        backup: &mut Option<GpuTensor>,
        rings: &[GpuTensor],
    ) -> Result<()> {
        if rings.is_empty() {
            return Ok(());
        }
        let ring_bytes = config.hidden_size * (config.conv_kernel_size - 1) * 4;
        if backup.is_none() {
            let total = ring_bytes * rings.len();
            *backup = Some(
                gpu.alloc_tensor(&[total / 4], DType::F32)
                    .map_err(|e| format!("lfm3: alloc conv ring backup: {e:?}"))?,
            );
        }
        let backup = backup.as_ref().expect("conv ring backup allocated");
        let regions: Vec<CopyRegion<'_>> = rings
            .iter()
            .enumerate()
            .map(|(i, ring)| CopyRegion {
                dst: &backup.buf,
                dst_offset: i * ring_bytes,
                src: &ring.buf,
                src_offset: 0,
                bytes: ring_bytes,
            })
            .collect();
        copy_regions(gpu, &regions).map_err(|e| format!("lfm3: conv ring backup: {e:?}"))
    }
}

/// Whether the commit rewind applies (HIPF-2266): the state sits exactly one
/// row past the committed wire history and a pre-feed ring backup exists.
/// Every other finish path leaves the state aligned with the wire, so this
/// condition is the device-arm terminal row and nothing else.
fn rewind_applies(n_tokens: usize, position: usize, has_backup: bool) -> bool {
    has_backup && n_tokens == position + 1
}

/// Restore every conv ring from a pre-feed backup (HIPF-2266): the inverse
/// of [`Lfm3Bundle::backup_conv_rings`], byte-exact by construction.
fn restore_conv_rings(
    gpu: &mut Gpu,
    config: &crate::lfm3::config::Lfm3Config,
    backup: &GpuTensor,
    rings: &[GpuTensor],
) -> Result<()> {
    if rings.is_empty() {
        return Ok(());
    }
    let ring_bytes = config.hidden_size * (config.conv_kernel_size - 1) * 4;
    let regions: Vec<CopyRegion<'_>> = rings
        .iter()
        .enumerate()
        .map(|(i, ring)| CopyRegion {
            dst: &ring.buf,
            dst_offset: 0,
            src: &backup.buf,
            src_offset: i * ring_bytes,
            bytes: ring_bytes,
        })
        .collect();
    copy_regions(gpu, &regions).map_err(|e| format!("lfm3: conv ring restore: {e:?}"))
}

/// Rewind one uncommitted terminal row (HIPF-2266): restore the conv rings
/// from the pre-feed backup and set the position back to `position`, so the
/// commit accounting (record park, session live record) sees the committed
/// wire history exactly. `Ok(false)` when the state is not exactly one row
/// ahead or no backup was taken; the caller then keeps the status quo.
pub(crate) fn rewind_uncommitted_terminal_row(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    position: usize,
) -> Result<bool> {
    if !rewind_applies(
        bundle.state.n_tokens,
        position,
        bundle.conv_ring_backup.is_some(),
    ) {
        return Ok(false);
    }
    let backup = bundle
        .conv_ring_backup
        .as_ref()
        .expect("rewind applies only with a backup");
    let gpu = device(gpus)?;
    restore_conv_rings(gpu, &bundle.config, backup, &bundle.state.conv_states)?;
    bundle.state.n_tokens = position;
    bundle.last_device_token = None;
    Ok(true)
}

fn meta_position(meta: &[u8]) -> Result<usize> {
    let bytes: [u8; 8] = meta
        .try_into()
        .map_err(|_| "lfm3 session snapshot metadata mismatch".to_string())?;
    usize::try_from(u64::from_le_bytes(bytes))
        .map_err(|_| "lfm3 session snapshot position overflow".to_string())
}

impl MeshFamily for Lfm3Bundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        step_graph(&self.config, head, top1)
    }

    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        if !self.is_text_only() {
            return Err("the LFM3 engine loop supports text-only LFM3 loads".into());
        }
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "an LFM3 engine loop runs on one owner, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.n_tokens
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.lane_state.as_ref()?;
        Some(self)
    }

    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        if prompt.is_empty() || reused >= prompt.len() {
            return Err(format!(
                "lfm3 prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        let gpu = device(gpus)?;
        self.last_device_token = None;
        match self.with_session(|session, bundle| {
            session.begin(gpu, bundle, prompt, SessionRoute::Ar, reused, false)
        }) {
            Some(result) => result.map(drop),
            None if reused == 0 => {
                self.state.reset(gpu)?;
                self.state.kv.compact_offset = 0;
                Ok(())
            }
            None => Err(format!(
                "lfm3 session cache is not attached; cannot reuse {reused} tokens"
            )),
        }
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        let position = self.state.n_tokens;
        if position >= prompt.len() {
            return Ok(0);
        }
        // Exact modes and a compacted KV keep the singleton cadence: a
        // chunked forward is not bitwise-equal to the singleton rows, and
        // its RoPE and KV write use absolute positions.
        if hipfire_config::qwen4_lane_row_exact() != hipfire_config::LaneRowExact::Off
            || self.state.kv.compact_offset != 0
        {
            return Ok(1.min(limit));
        }
        let stop = self
            .session()
            .and_then(SessionDriver::next_boundary)
            .unwrap_or(prompt.len())
            .min(prompt.len());
        Ok(crate::lfm3::prefill::PREFILL_CHUNK
            .min(limit)
            .min(stop.saturating_sub(position)))
    }

    fn prompt_rows_done(&mut self, gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()> {
        if self.session().and_then(SessionDriver::next_boundary) != Some(end) {
            return Ok(());
        }
        let gpu = device(gpus)?;
        self.with_session(|session, bundle| session.at_boundary(gpu, bundle, &prompt[..end]))
            .unwrap_or(Ok(()))
    }

    fn prompt_epoch_drains(&self, end: usize) -> bool {
        self.session().and_then(SessionDriver::next_boundary) == Some(end)
    }

    fn device_token_decode(&self) -> bool {
        true
    }

    fn decoded_token(&self) -> Result<u32> {
        self.last_device_token
            .ok_or_else(|| "LFM3 device-token decode has no completed token readback".into())
    }

    fn prepare_epoch(&mut self, _gpus: &mut Gpus, route: MeshRoute, rows: usize) -> Result<usize> {
        match route {
            MeshRoute::Verify => Err("LFM3 engine epochs do not run verify rows".into()),
            MeshRoute::Decode if rows != 1 => Err("LFM3 decode epochs are singleton rows".into()),
            _ if rows == 0 || rows > crate::lfm3::prefill::PREFILL_CHUNK => Err(format!(
                "LFM3 engine epoch rows {rows} outside 1..={}",
                crate::lfm3::prefill::PREFILL_CHUNK
            )),
            _ => Ok(rows),
        }
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.lanes.is_some()
            && (input.route != MeshRoute::Decode || input.device_token.is_some())
        {
            return Err("LFM3 lane epochs require host-token decode rows".into());
        }
        if input.device_token.is_some() && input.route != MeshRoute::Decode {
            return Err("LFM3 device tokens are only valid on decode epochs".into());
        }
        self.last_device_token = None;
        run(&mut Lfm3MeshBindings {
            bundle: self,
            tokens: input.tokens,
            device_token: input.device_token,
            head: input.head,
            lanes: input.lanes,
            prepared: None,
            ran: false,
        })
    }
}

struct Lfm3MeshBindings<'a> {
    bundle: &'a mut Lfm3Bundle,
    tokens: &'a [u32],
    device_token: Option<&'a GpuTensor>,
    head: Option<EpochHead<'a>>,
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl Lfm3MeshBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("LFM3 mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for Lfm3MeshBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let valid = if let Some(lanes) = self.lanes {
            epoch.route == MeshRoute::Decode
                && epoch.actual_rows == self.tokens.len()
                && epoch.route_rows == self.tokens.len()
                && !self.tokens.is_empty()
                && self.device_token.is_none()
                && lanes.positions.len() == self.tokens.len()
                && lanes
                    .row_slot
                    .is_some_and(|slots| slots.len() == self.tokens.len())
                && lanes.slots.lane_capacity == self.bundle.state.max_seq
                && lanes
                    .positions
                    .iter()
                    .all(|&position| position < lanes.slots.lane_capacity)
                && self.bundle.lane_state.is_some()
        } else {
            let rows = self.tokens.len();
            epoch.actual_rows == rows
                && epoch.route_rows == rows
                && rows >= 1
                && rows <= crate::lfm3::prefill::PREFILL_CHUNK
                && epoch.start_position == self.bundle.state.n_tokens
                && epoch.start_position + rows <= self.bundle.state.max_seq
                && epoch.route != MeshRoute::Verify
                && (epoch.route != MeshRoute::Decode || rows == 1)
                && (self.device_token.is_none() || epoch.route == MeshRoute::Decode)
                && (self.device_token.is_some()
                    || self
                        .tokens
                        .iter()
                        .all(|&t| (t as usize) < self.bundle.config.vocab_size))
        };
        if !valid {
            return Err(format!(
                "invalid LFM3 mesh epoch: {:?} of {} rows at {} (state at {}, capacity {})",
                epoch.route,
                epoch.actual_rows,
                epoch.start_position,
                self.bundle.state.n_tokens,
                self.bundle.state.max_seq
            ));
        }
        self.bundle.last_device_token = None;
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
            return Err("the LFM3 trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = self.lanes {
            let lane_state = self
                .bundle
                .lane_state
                .as_mut()
                .ok_or("LFM3 lane state is not staged")?;
            return crate::lfm3::lanes::run_lane_epoch(
                &self.bundle.config,
                &self.bundle.weights,
                &mut self.bundle.state,
                lane_state,
                gpu,
                self.tokens,
                &rows,
            );
        }

        // A multi-row prompt epoch runs the chunked prefill forward. Exact
        // modes never reach this branch: next_prompt_rows keeps their
        // singleton cadence.
        if epoch.route == MeshRoute::Prefill && self.tokens.len() > 1 {
            let bundle = &mut *self.bundle;
            if bundle.prefill_scratch.is_none() {
                bundle.prefill_scratch = Some(crate::lfm3::prefill::PrefillScratch::new(
                    gpu,
                    &bundle.config,
                    bundle.state.max_seq,
                )?);
            }
            let scratch = bundle
                .prefill_scratch
                .as_ref()
                .expect("prefill scratch initialized");
            crate::lfm3::prefill::prefill_resident_chunk(
                &bundle.config,
                &bundle.weights,
                &mut bundle.state,
                scratch,
                gpu,
                self.tokens,
                epoch.start_position,
                self.head.map(|head| head.logits),
            )?;
            if let Some(head) = self.head {
                if let Some(top1) = head.top1 {
                    argmax_f32(
                        gpu,
                        &ArgmaxF32 {
                            logits: head.logits,
                            indices: top1,
                            rows: 1,
                            vocab: bundle.config.vocab_size,
                        },
                    )
                    .map_err(|e| format!("lfm3 mesh head argmax: {e:?}"))?;
                }
            }
            return Ok(());
        }

        let position = epoch.start_position as u32;
        let mut readback = None;
        if let Some(previous) = self.device_token {
            if let Some(pending) = self.bundle.token_readback.as_mut() {
                pending
                    .complete(&gpu.hip)
                    .map_err(|e| format!("lfm3: retire previous token readback: {e:?}"))?;
            }
            // Back up the conv rings before the feeding forward: the fed
            // argmax can be terminal, and the host classifies it only after
            // the feed ran. The commit rewind restores this backup
            // byte-exact (HIPF-2266).
            if hipfire_config::developer_bool("HIPFIRE_LFM3_TERMINAL_REWIND", true) {
                Lfm3Bundle::backup_conv_rings(
                    gpu,
                    &self.bundle.config,
                    &mut self.bundle.conv_ring_backup,
                    &self.bundle.state.conv_states,
                )?;
            }
            argmax_f32(
                gpu,
                &ArgmaxF32 {
                    logits: previous,
                    indices: &self.bundle.state.device_token,
                    rows: 1,
                    vocab: self.bundle.config.vocab_size,
                },
            )
            .map_err(|e| format!("lfm3: device token argmax: {e:?}"))?;
            if self.bundle.token_readback.is_none() {
                self.bundle.token_readback = Some(
                    rdna_compute::sampling::TokenReadback::create(&gpu.hip)
                        .map_err(|e| format!("lfm3: create token readback: {e:?}"))?,
                );
            }
            let pending = self
                .bundle
                .token_readback
                .as_mut()
                .ok_or("lfm3: token readback was not created")?;
            if let Err(error) = pending.enqueue(
                &gpu.hip,
                &self.bundle.state.device_token.buf,
                gpu.active_stream.as_ref(),
            ) {
                let _ = pending.complete(&gpu.hip);
                return Err(format!("lfm3: enqueue token readback: {error:?}"));
            }
            readback = Some(pending);
        }

        let forward = crate::lfm3::forward::decode_step_device(
            &self.bundle.config,
            &self.bundle.weights,
            &mut self.bundle.state,
            gpu,
            self.device_token.is_none().then_some(self.tokens[0]),
            position,
            self.head.map(|head| head.logits),
        );
        if let Err(error) = forward {
            return Err(retire_readback_after_error(&mut readback, &gpu.hip, error));
        }

        let output = (|| {
            if let Some(head) = self.head {
                if let Some(top1) = head.top1 {
                    argmax_f32(
                        gpu,
                        &ArgmaxF32 {
                            logits: head.logits,
                            indices: top1,
                            rows: 1,
                            vocab: self.bundle.config.vocab_size,
                        },
                    )
                    .map_err(|e| format!("lfm3 mesh head argmax: {e:?}"))?;
                }
            }
            Ok(())
        })();
        if let Err(error) = output {
            return Err(retire_readback_after_error(&mut readback, &gpu.hip, error));
        }
        self.bundle.last_device_token = match readback {
            Some(pending) => Some(
                pending
                    .read_token(&gpu.hip)
                    .map_err(|e| format!("lfm3: read device token: {e:?}"))?,
            ),
            None => None,
        };
        Ok(())
    }

    fn boundary(
        &self,
        _owner: usize,
        _collective: &PlannedCollective,
        _epoch: &ForwardEpoch,
    ) -> Result<BoundaryIo<'_>> {
        Err(format!("{NO_MESH}: no collective boundary"))
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("LFM3 mesh marks before its trunk ran".into());
        }
        if self.bundle.state.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("LFM3 mesh state did not advance by the epoch's rows".into());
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
            return Err("unknown LFM3 mesh rank".into());
        }
        self.prepared = None;
        reset_after_abort(self.bundle, gpu)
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
    }
}

fn retire_readback_after_error(
    readback: &mut Option<&mut rdna_compute::sampling::TokenReadback>,
    hip: &hip_bridge::HipRuntime,
    error: String,
) -> String {
    if let Some(readback) = readback.as_deref_mut() {
        if let Err(drain) = readback.complete(hip) {
            return format!("{error}; LFM3 token readback drain failed: {drain:?}");
        }
    }
    error
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm3::config::{Lfm3Config, MixerKind, RopeParams};

    fn config() -> Lfm3Config {
        Lfm3Config {
            vocab_size: 128,
            hidden_size: 64,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            conv_kernel_size: 3,
            intermediate_size: 128,
            rope_full: RopeParams {
                theta: 1_000_000.0,
                partial_rotary_factor: 0.5,
            },
            rope_sliding: RopeParams {
                theta: 10_000.0,
                partial_rotary_factor: 1.0,
            },
            sliding_window: 256,
            use_sandwich_norm: true,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 512,
            tie_word_embeddings: true,
            layer_types: vec![
                MixerKind::Conv,
                MixerKind::FullAttention,
                MixerKind::SlidingAttention,
            ],
        }
    }

    #[test]
    fn hybrid_manifest_and_graph_cover_conv_and_both_attention_types() {
        let cfg = config();
        let manifest = state_manifest(&cfg);
        assert_eq!(manifest.len(), 3);
        assert_eq!(manifest[0].kind, StateKind::Conv);
        assert_eq!(manifest[1].kind, StateKind::Kv { quant: "q8".into() });
        assert_eq!(manifest[2].kind, StateKind::Kv { quant: "q8".into() });

        let graph = step_graph(&cfg, true, true).expect("hybrid graph");
        assert_eq!(
            graph.ops().iter().map(|op| op.kind).collect::<Vec<_>>(),
            vec![
                OpKind::Embed,
                OpKind::GatedShortConv,
                OpKind::GatedMlp,
                OpKind::GatedAttention,
                OpKind::GatedMlp,
                OpKind::GatedAttention,
                OpKind::GatedMlp,
                OpKind::Project,
                OpKind::Argmax,
            ]
        );
        assert!(step_graph(&cfg, false, true).is_err());
    }

    #[test]
    fn rewind_applies_only_one_row_ahead_with_a_backup() {
        assert!(rewind_applies(781, 780, true));
        assert!(!rewind_applies(780, 780, true), "aligned state");
        assert!(!rewind_applies(782, 780, true), "two rows ahead");
        assert!(!rewind_applies(781, 780, false), "no backup taken");
        assert!(!rewind_applies(0, 0, true), "empty state is aligned");
    }

    /// HIPF-2266 mechanism proof: a conv-ring backup taken before a feed
    /// restores the ring byte-exact after the feed advanced it, so the
    /// commit rewind leaves the state identical to a turn that never ran
    /// the terminal row.
    #[test]
    fn conv_ring_backup_restores_byte_exact_after_a_feed() {
        let Ok(mut gpu) = Gpu::init() else {
            eprintln!("skip: conv ring rewind test requires a GPU");
            return;
        };
        let gpu = &mut gpu;
        let mut cfg = config();
        cfg.layer_types = vec![
            MixerKind::Conv,
            MixerKind::Conv,
            MixerKind::FullAttention,
            MixerKind::SlidingAttention,
        ];
        cfg.num_hidden_layers = 4;
        let hidden = cfg.hidden_size;
        let k = cfg.conv_kernel_size;
        let ring_elems = hidden * (k - 1);
        let rings: Vec<GpuTensor> = (0..cfg.num_conv_layers())
            .map(|_| gpu.alloc_tensor(&[ring_elems], DType::F32).unwrap())
            .collect();
        // A deterministic non-zero pattern per ring.
        let pattern: Vec<f32> = (0..ring_elems)
            .map(|i| (i as f32 * 0.25 + 1.0) * 100.0)
            .collect();
        let pattern_bytes: Vec<u8> = pattern.iter().flat_map(|f| f.to_le_bytes()).collect();
        for ring in &rings {
            gpu.hip.memcpy_htod(&ring.buf, &pattern_bytes).unwrap();
        }
        let before: Vec<Vec<f32>> = rings
            .iter()
            .map(|ring| gpu.download_f32(ring).unwrap())
            .collect();

        // Back up, then feed every ring one token through the same fused
        // kernel the decode uses: the ring left-shifts and appends.
        let mut backup = None;
        Lfm3Bundle::backup_conv_rings(gpu, &cfg, &mut backup, &rings).unwrap();
        let bcx: Vec<f32> = (0..3 * hidden).map(|i| i as f32 * 0.5 - 7.0).collect();
        let bcx_bytes: Vec<u8> = bcx.iter().flat_map(|f| f.to_le_bytes()).collect();
        let bcx_tensor = gpu.alloc_tensor(&[3 * hidden], DType::F32).unwrap();
        gpu.hip.memcpy_htod(&bcx_tensor.buf, &bcx_bytes).unwrap();
        let weight: Vec<f32> = (0..hidden * k).map(|i| (i as f32 + 1.0) * 0.01).collect();
        let weight_bytes: Vec<u8> = weight.iter().flat_map(|f| f.to_le_bytes()).collect();
        let weight_tensor = gpu.alloc_tensor(&[hidden * k], DType::F32).unwrap();
        gpu.hip
            .memcpy_htod(&weight_tensor.buf, &weight_bytes)
            .unwrap();
        let out_y = gpu.alloc_tensor(&[hidden], DType::F32).unwrap();
        for ring in &rings {
            gpu.conv1d_gated_decode_f32(&bcx_tensor, ring, &weight_tensor, &out_y, 1, hidden, k)
                .unwrap();
        }
        let fed: Vec<Vec<f32>> = rings
            .iter()
            .map(|ring| gpu.download_f32(ring).unwrap())
            .collect();
        assert!(
            fed.iter().zip(&before).any(|(a, b)| a != b),
            "the feed must advance the rings"
        );

        // The rewind restore brings every ring back byte-exact.
        restore_conv_rings(gpu, &cfg, backup.as_ref().unwrap(), &rings).unwrap();
        for (ring, expected) in rings.iter().zip(&before) {
            assert_eq!(&gpu.download_f32(ring).unwrap(), expected);
        }
    }
}
