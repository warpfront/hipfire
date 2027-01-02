// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Direct lane carrier for replicated MiniMax expert parallelism.

use hipfire_arch_minimax::ep_lane::{self, EpLaneRows, EpLaneWorkspace};
use hipfire_arch_minimax::MiniMaxConfig;
use hipfire_loader::{EpArch, EpLanePool};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::lane_store::DirectSlots;
use hipfire_runtime::llama::{KvCache, KvCacheExt};
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::{DType, Gpu};

pub(super) struct MiniMaxEpLanes {
    inner: Option<EpArch>,
    config: MiniMaxConfig,
    lane_kv: Vec<KvCache>,
    workspaces: Vec<EpLaneWorkspace>,
    slots: DirectSlots,
    /// Prompt rows one joint prefill forward packs. Independent of the
    /// decode slot count; at least the slot count, at most 64 (the row mask).
    prompt_rows: usize,
    positions: Vec<usize>,
    max_seq: usize,
    poisoned: Option<String>,
}

// SAFETY: stage and attach exclude EpArch::Ds4 and its non-Send replay queues.
// The daemon owns the MiniMax ranks exclusively and binds each before HIP work.
unsafe impl Send for MiniMaxEpLanes {}

impl MiniMaxEpLanes {
    pub(super) fn stage(
        inner: EpArch,
        gpus: &mut Gpus,
        requested: usize,
        max_seq: usize,
        prompt_rows: usize,
    ) -> Result<Self, (EpArch, String)> {
        let config = match &inner {
            EpArch::Minimax {
                config,
                weights,
                state,
                partials,
            } => {
                let ranks = gpus.devices.len();
                if !(1..=64).contains(&requested) {
                    return Err((
                        inner,
                        format!("MiniMax EP direct lane count {requested} outside 1..=64"),
                    ));
                }
                if !(requested..=64).contains(&prompt_rows) {
                    return Err((
                        inner,
                        format!(
                            "MiniMax EP prompt row budget {prompt_rows} outside {requested}..=64"
                        ),
                    ));
                }
                if max_seq == 0 || max_seq > i32::MAX as usize {
                    return Err((
                        inner,
                        format!("MiniMax EP direct lane max_seq {max_seq} is invalid"),
                    ));
                }
                if !(1..=64).contains(&ranks) {
                    return Err((
                        inner,
                        format!("MiniMax EP direct lane rank count {ranks} outside 1..=64"),
                    ));
                }
                if weights.len() != ranks || state.len() != ranks || partials.len() != ranks {
                    let error = format!(
                        "MiniMax EP lane rank mismatch: gpus={ranks}, weights={}, states={}, partials={}",
                        weights.len(), state.len(), partials.len()
                    );
                    return Err((inner, error));
                }
                if state.iter().any(|rank| max_seq > rank.max_seq) {
                    return Err((
                        inner,
                        format!(
                            "MiniMax EP direct lane max_seq {max_seq} exceeds a singleton KV capacity"
                        ),
                    ));
                }
                if weights
                    .iter()
                    .any(|rank| !hipfire_arch_minimax::forward::forward_batch_supported(rank))
                {
                    return Err((
                        inner,
                        "MiniMax EP direct lanes require batched expert kernels on every rank"
                            .into(),
                    ));
                }
                if hipfire_config::qwen4_lane_row_exact() != hipfire_config::LaneRowExact::Off {
                    return Err((
                        inner,
                        "MiniMax EP direct lanes do not support serve.batch_exact".into(),
                    ));
                }
                if gpus.devices.iter().any(|gpu| gpu.active_stream.is_none()) {
                    return Err((
                        inner,
                        "MiniMax EP direct lanes require the loader's rank streams".into(),
                    ));
                }
                config.clone()
            }
            _ => {
                return Err((
                    inner,
                    "MiniMax EP lane pool requires EpArch::Minimax".into(),
                ))
            }
        };

        let mut lane_kv = Vec::with_capacity(gpus.devices.len());
        let mut workspaces = Vec::with_capacity(gpus.devices.len());
        let lane_rows = match requested.checked_mul(max_seq) {
            Some(rows) => rows,
            None => {
                return Err((inner, "MiniMax EP lane KV capacity overflow".into()));
            }
        };
        for rank in 0..gpus.devices.len() {
            if let Err(error) = gpus.devices[rank].bind_thread() {
                let cleanup = free_rank_pool(gpus, lane_kv, workspaces);
                return Err((
                    inner,
                    with_cleanup_error(
                        format!("MiniMax EP lane bind rank {rank}: {error:?}"),
                        cleanup,
                    ),
                ));
            }
            let arena = match KvCache::new_gpu_q8(
                &mut gpus.devices[rank],
                config.num_hidden_layers,
                config.num_key_value_heads,
                config.head_dim,
                lane_rows,
            ) {
                Ok(arena) => arena,
                Err(error) => {
                    let cleanup = free_rank_pool(gpus, lane_kv, workspaces);
                    return Err((
                        inner,
                        with_cleanup_error(
                            format!("MiniMax EP lane KV arena rank {rank}: {error:?}"),
                            cleanup,
                        ),
                    ));
                }
            };
            let workspace = match EpLaneWorkspace::new(
                &mut gpus.devices[rank],
                &config,
                prompt_rows,
                rank == 0,
            ) {
                Ok(workspace) => workspace,
                Err(error) => {
                    arena.free_gpu(&mut gpus.devices[rank]);
                    let cleanup = free_rank_pool(gpus, lane_kv, workspaces);
                    return Err((inner, with_cleanup_error(error, cleanup)));
                }
            };
            lane_kv.push(arena);
            workspaces.push(workspace);
        }

        Ok(Self {
            inner: Some(inner),
            config,
            lane_kv,
            workspaces,
            slots: DirectSlots::new(requested, max_seq),
            prompt_rows,
            positions: vec![0; requested],
            max_seq,
            poisoned: None,
        })
    }

    fn fail(&mut self, context: &str, error: String) -> String {
        let error = format!("{context}: {error}");
        self.poisoned = Some(error.clone());
        error
    }

    fn validate_mesh(&mut self, gpus: &Gpus) -> Result<(), String> {
        if gpus.devices.len() != self.lane_kv.len() || self.workspaces.len() != self.lane_kv.len() {
            let error = format!(
                "MiniMax EP lane rank count changed: devices={}, lane KV={}, workspaces={}",
                gpus.devices.len(),
                self.lane_kv.len(),
                self.workspaces.len()
            );
            self.poisoned = Some(error.clone());
            return Err(error);
        }
        if let Some(error) = &self.poisoned {
            return Err(format!("MiniMax EP lane pool is poisoned: {error}"));
        }
        if self.inner.is_none() {
            return Err("MiniMax EP lane pool is detached".into());
        }
        Ok(())
    }

    fn run_rows(
        &mut self,
        gpus: &mut Gpus,
        tokens: &[u32],
        positions: &[usize],
        row_lanes: &[usize],
    ) -> Result<Vec<u32>, String> {
        let rows = tokens.len();
        if positions.len() != rows || row_lanes.len() != rows {
            return Err("MiniMax EP direct lane row mapping length mismatch".into());
        }
        let Some(EpArch::Minimax { weights, state, .. }) = self.inner.as_ref() else {
            return Err("MiniMax EP lane pool is detached or has the wrong arch".into());
        };
        ep_lane::forward_rows(
            gpus,
            weights,
            &self.config,
            state,
            &mut self.workspaces,
            tokens,
            &EpLaneRows {
                kv_per_rank: &self.lane_kv,
                lane_capacity: self.max_seq,
                lane_count: self.slots.capacity(),
                positions,
                row_lanes,
            },
        )
    }
}

impl EpLanePool for MiniMaxEpLanes {
    fn attach(&mut self, inner: EpArch) {
        assert!(
            self.inner.is_none(),
            "MiniMax EP lane pool already attached"
        );
        assert!(
            matches!(&inner, EpArch::Minimax { .. }),
            "wrong EP arch attached to MiniMax lane pool"
        );
        self.inner = Some(inner);
    }

    fn detach(&mut self) -> EpArch {
        self.inner.take().expect("MiniMax EP lane pool is detached")
    }

    fn free_pool(self: Box<Self>, gpus: &mut Gpus) -> Result<(), String> {
        assert!(
            self.inner.is_none(),
            "MiniMax EP lane pool still owns its EP state"
        );
        if gpus.devices.len() != self.lane_kv.len() || self.lane_kv.len() != self.workspaces.len() {
            return Err(format!(
                "MiniMax EP lane free rank mismatch: devices={}, KV={}, workspaces={}",
                gpus.devices.len(),
                self.lane_kv.len(),
                self.workspaces.len()
            ));
        }
        for (rank, gpu) in gpus.devices.iter_mut().enumerate() {
            gpu.bind_thread()
                .map_err(|e| format!("MiniMax EP lane free bind rank {rank}: {e:?}"))?;
            gpu.hip
                .device_synchronize()
                .map_err(|e| format!("MiniMax EP lane free drain rank {rank}: {e:?}"))?;
        }

        let Self {
            lane_kv,
            workspaces,
            ..
        } = *self;
        let mut first_error = None;
        for (rank, (kv, workspace)) in lane_kv.into_iter().zip(workspaces).enumerate() {
            let gpu = &mut gpus.devices[rank];
            if let Err(error) = gpu.bind_thread() {
                first_error.get_or_insert_with(|| {
                    format!("MiniMax EP lane free bind rank {rank}: {error:?}")
                });
                continue;
            }
            if let Err(error) = workspace.free_gpu(gpu) {
                first_error.get_or_insert(error);
            }
            kv.free_gpu(gpu);
        }
        first_error.map_or(Ok(()), Err)
    }
}

impl ArchModel for MiniMaxEpLanes {
    fn dim(&self) -> usize {
        self.config.hidden_size
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "minimax"
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Some(false)
    }

    fn engine_lanes_exact(&self, _row_budget: usize) -> Option<ExactAck> {
        Some(ExactAck {
            exact: false,
            exact_greedy: false,
        })
    }

    fn engine_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        Some(self)
    }

    fn owns_mesh_lifecycle(&self) -> bool {
        true
    }

    fn free_gpu(self: Box<Self>, _gpu: &mut Gpu) {
        panic!("MiniMax EP lane pool must be freed through free_pool with its Gpus");
    }

    fn free_gpu_mesh(self: Box<Self>, _gpu: &mut Gpu, gpus: &mut Gpus) -> Result<(), String> {
        <Self as EpLanePool>::free_pool(self, gpus)
    }
}

impl MeshLanes for MiniMaxEpLanes {
    fn lane_capacity(&self) -> usize {
        self.slots.capacity()
    }

    fn free_lanes(&self) -> usize {
        self.slots.free_count()
    }

    fn lane_rows(&self) -> usize {
        self.slots.capacity()
    }

    fn joint_prompt_rows(&self, _gpus: &Gpus) -> usize {
        self.max_seq
    }

    fn park(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _prompt: &[u32],
        _ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "MiniMax EP direct lanes cannot park a resident request".into(),
        ))
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "MiniMax EP direct lanes cannot restore a resident request".into(),
        ))
    }

    fn prefill_joint(
        &mut self,
        gpus: &mut Gpus,
        prompts: &[(u64, &[u32], usize)],
    ) -> Result<Vec<DecodeOut>, LaneTransferError> {
        self.validate_mesh(gpus)
            .map_err(LaneTransferError::Refused)?;
        let assigned = self.slots.reserve(prompts)?;
        let prompt_slices: Vec<&[u32]> = prompts.iter().map(|(_, prompt, _)| *prompt).collect();
        let mut offsets = vec![0usize; prompts.len()];
        let mut last_picks = vec![0u32; prompts.len()];
        while let Some(tile) =
            fill_joint_tile(&prompt_slices, &mut offsets, &assigned, self.prompt_rows)
        {
            let picks = match self.run_rows(gpus, &tile.tokens, &tile.positions, &tile.row_lanes) {
                Ok(picks) => picks,
                Err(error) => {
                    let error = self.fail("MiniMax EP direct joint prefill", error);
                    return Err(LaneTransferError::Transferred(error));
                }
            };
            for (row, &owner) in tile.owners.iter().enumerate() {
                if tile.positions[row] + 1 == prompt_slices[owner].len() {
                    last_picks[owner] = picks[row];
                }
            }
        }
        for (i, &lane) in assigned.iter().enumerate() {
            self.positions[lane] = prompts[i].1.len();
        }
        Ok(last_picks.into_iter().map(DecodeOut::Top1).collect())
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>, String> {
        self.validate_mesh(gpus)?;
        let lanes = self.slots.resolve(rows)?;
        let mut tokens = Vec::with_capacity(rows.len());
        let mut positions = Vec::with_capacity(rows.len());
        for (i, &(_, token, _)) in rows.iter().enumerate() {
            let position = self.positions[lanes[i]];
            if position >= self.max_seq {
                return Err(format!(
                    "MiniMax EP direct lane {} reached max_seq {}",
                    lanes[i], self.max_seq
                ));
            }
            tokens.push(token);
            positions.push(position);
        }
        let picks = match self.run_rows(gpus, &tokens, &positions, &lanes) {
            Ok(picks) => picks,
            Err(error) => return Err(self.fail("MiniMax EP direct lane step", error)),
        };
        for lane in lanes {
            self.positions[lane] += 1;
        }
        Ok(picks.into_iter().map(DecodeOut::Top1).collect())
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self.slots.release(tag) {
            self.positions[lane] = 0;
        }
    }

    fn direct_lanes(&self) -> bool {
        true
    }

    fn release_direct(&mut self, gpus: &mut Gpus, tag: u64) -> Result<(), String> {
        let Some(lane) = self.slots.lane(tag) else {
            return Ok(());
        };
        if gpus.devices.len() != self.lane_kv.len() || self.workspaces.len() != self.lane_kv.len() {
            let error =
                format!(
                "MiniMax EP direct release rank mismatch: devices={}, lane KV={}, workspaces={}",
                gpus.devices.len(), self.lane_kv.len(), self.workspaces.len()
            );
            self.poisoned = Some(error.clone());
            return Err(error);
        }
        let row_bytes = self
            .lane_kv
            .first()
            .and_then(|kv| kv.n_kv_heads.checked_mul(kv.head_dim / 32)?.checked_mul(34))
            .ok_or_else(|| self.fail("MiniMax EP direct release", "Q8 row size overflow".into()))?;
        let lane_bytes = self.max_seq.checked_mul(row_bytes).ok_or_else(|| {
            self.fail("MiniMax EP direct release", "Q8 lane size overflow".into())
        })?;
        if !lane_bytes.is_multiple_of(4) {
            return Err(self.fail(
                "MiniMax EP direct release",
                format!("Q8 lane byte count {lane_bytes} is not word aligned"),
            ));
        }
        let lane_words = lane_bytes / 4;
        let offset_words = lane.checked_mul(lane_words).ok_or_else(|| {
            self.fail(
                "MiniMax EP direct release",
                "Q8 lane offset overflow".into(),
            )
        })?;
        for rank in 0..gpus.devices.len() {
            let result = reset_lane(
                &mut gpus.devices[rank],
                &self.lane_kv[rank],
                offset_words,
                lane_words,
                lane_bytes,
                rank,
            );
            if let Err(error) = result {
                return Err(self.fail("MiniMax EP direct release", error));
            }
        }
        self.free_lane(tag);
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        false
    }
}

/// One joint-prefill tile: up to `budget` rows packed round-robin over the
/// prompts that still have tokens. Each row names its lane and its owning
/// prompt. A prompt contributes several rows to one tile only when the
/// budget exceeds the prompt count (repeated lanes at distinct positions).
struct JointTile {
    tokens: Vec<u32>,
    positions: Vec<usize>,
    row_lanes: Vec<usize>,
    owners: Vec<usize>,
}

/// Fill one tile from `prompts` at `offsets` and advance the offsets.
/// Returns `None` when every prompt is done. The packing order is the
/// round-robin the joint forward has always used; only the tile budget is
/// independent of the decode slot count.
fn fill_joint_tile(
    prompts: &[&[u32]],
    offsets: &mut [usize],
    assigned: &[usize],
    budget: usize,
) -> Option<JointTile> {
    debug_assert_eq!(prompts.len(), offsets.len());
    debug_assert_eq!(prompts.len(), assigned.len());
    if !offsets
        .iter()
        .zip(prompts.iter())
        .any(|(&offset, prompt)| offset < prompt.len())
    {
        return None;
    }
    let mut tile = JointTile {
        tokens: Vec::with_capacity(budget),
        positions: Vec::with_capacity(budget),
        row_lanes: Vec::with_capacity(budget),
        owners: Vec::with_capacity(budget),
    };
    while tile.tokens.len() < budget {
        let mut added = false;
        for i in 0..prompts.len() {
            if offsets[i] == prompts[i].len() {
                continue;
            }
            let position = offsets[i];
            tile.tokens.push(prompts[i][position]);
            tile.positions.push(position);
            tile.row_lanes.push(assigned[i]);
            tile.owners.push(i);
            offsets[i] += 1;
            added = true;
            if tile.tokens.len() == budget {
                break;
            }
        }
        if !added {
            break;
        }
    }
    Some(tile)
}

fn reset_lane(
    gpu: &mut Gpu,
    kv: &KvCache,
    offset_words: usize,
    lane_words: usize,
    lane_bytes: usize,
    rank: usize,
) -> Result<(), String> {
    gpu.bind_thread()
        .map_err(|error| format!("bind rank {rank}: {error:?}"))?;
    for tensor in kv.k_gpu.iter().chain(&kv.v_gpu) {
        let view = tensor
            .try_sub_offset(offset_words, lane_words)
            .map_err(|error| format!("rank {rank} lane view: {error}"))?;
        gpu.hip
            .memset(&view.buf, 0, lane_bytes)
            .map_err(|error| format!("rank {rank} lane reset: {error:?}"))?;
    }
    gpu.hip
        .device_synchronize()
        .map_err(|error| format!("rank {rank} reset drain: {error:?}"))
}

fn with_cleanup_error(error: String, cleanup: Result<(), String>) -> String {
    match cleanup {
        Ok(()) => error,
        Err(cleanup) => format!("{error}; lane staging cleanup: {cleanup}"),
    }
}

fn free_rank_pool(
    gpus: &mut Gpus,
    lane_kv: Vec<KvCache>,
    workspaces: Vec<EpLaneWorkspace>,
) -> Result<(), String> {
    let mut first_error = None;
    if lane_kv.len() != workspaces.len() || lane_kv.len() > gpus.devices.len() {
        first_error = Some(format!(
            "MiniMax EP lane rollback rank mismatch: devices={}, KV={}, workspaces={}",
            gpus.devices.len(),
            lane_kv.len(),
            workspaces.len()
        ));
    }
    for (rank, (kv, workspace)) in lane_kv.into_iter().zip(workspaces).enumerate() {
        let gpu = &mut gpus.devices[rank];
        if let Err(error) = gpu.bind_thread() {
            first_error.get_or_insert_with(|| {
                format!("MiniMax EP lane rollback bind rank {rank}: {error:?}")
            });
            continue;
        }
        if let Err(error) = workspace.free_gpu(gpu) {
            first_error.get_or_insert(error);
        }
        kv.free_gpu(gpu);
    }
    first_error.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prompts of the given lengths; token `i * 1000 + p` names prompt `i`,
    /// position `p`. Lane `i` takes prompt `i`.
    fn prompts_of(lengths: &[usize]) -> Vec<Vec<u32>> {
        lengths
            .iter()
            .enumerate()
            .map(|(i, &len)| (0..len).map(|p| (i * 1000 + p) as u32).collect())
            .collect()
    }

    fn collect_tiles(lengths: &[usize], budget: usize) -> Vec<JointTile> {
        let prompts = prompts_of(lengths);
        let slices: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();
        let assigned: Vec<usize> = (0..prompts.len()).collect();
        let mut offsets = vec![0; prompts.len()];
        let mut tiles = Vec::new();
        while let Some(tile) = fill_joint_tile(&slices, &mut offsets, &assigned, budget) {
            tiles.push(tile);
        }
        tiles
    }

    /// Every (lane, position) pair of every prompt appears exactly once,
    /// no tile exceeds the budget, and only the last tile may be short.
    fn assert_coverage(lengths: &[usize], budget: usize, tiles: &[JointTile]) {
        let total: usize = lengths.iter().sum();
        assert_eq!(tiles.iter().map(|t| t.tokens.len()).sum::<usize>(), total);
        for (n, tile) in tiles.iter().enumerate() {
            assert!(tile.tokens.len() <= budget, "tile {n} exceeds the budget");
            assert_eq!(tile.tokens.len(), tile.positions.len());
            assert_eq!(tile.tokens.len(), tile.row_lanes.len());
            assert_eq!(tile.tokens.len(), tile.owners.len());
            if n + 1 < tiles.len() {
                assert_eq!(
                    tile.tokens.len(),
                    budget,
                    "tile {n} is short before the tail"
                );
            }
        }
        let mut seen: Vec<(usize, usize)> = tiles
            .iter()
            .flat_map(|t| t.row_lanes.iter().copied().zip(t.positions.iter().copied()))
            .collect();
        seen.sort_unstable();
        let mut expected: Vec<(usize, usize)> = lengths
            .iter()
            .enumerate()
            .flat_map(|(lane, &len)| (0..len).map(move |p| (lane, p)))
            .collect();
        expected.sort_unstable();
        assert_eq!(seen, expected, "row coverage differs from the prompts");
    }

    /// The final pick of each prompt comes from the tile that holds its
    /// last row, wherever that tile falls.
    fn assert_final_picks(lengths: &[usize], tiles: &[JointTile]) {
        let mut last_picks = vec![0u32; lengths.len()];
        let mut finals = vec![0usize; lengths.len()];
        for tile in tiles {
            for (row, &owner) in tile.owners.iter().enumerate() {
                // The pick of a row is its own token in this harness.
                if tile.positions[row] + 1 == lengths[owner] {
                    last_picks[owner] = tile.tokens[row];
                    finals[owner] += 1;
                }
            }
        }
        for (i, &len) in lengths.iter().enumerate() {
            assert_eq!(finals[i], 1, "prompt {i} has one final row");
            assert_eq!(
                last_picks[i],
                (i * 1000 + len - 1) as u32,
                "prompt {i} pick"
            );
        }
    }

    #[test]
    fn joint_tiles_pack_32_and_64_rows_with_four_slots() {
        for &budget in &[32usize, 64] {
            // Unequal prompts over four slots; one prompt is shorter than
            // the budget, one is longer.
            let lengths = [40, 17, 32, 8];
            let tiles = collect_tiles(&lengths, budget);
            assert_coverage(&lengths, budget, &tiles);
            assert_final_picks(&lengths, &tiles);
            // Round-robin: the first pass of the first tile takes one row
            // per prompt in order.
            assert_eq!(tiles[0].owners[..4], [0, 1, 2, 3]);
            assert_eq!(tiles[0].positions[..4], [0, 0, 0, 0]);
            // Repeated lanes: the budget exceeds the prompt count, so one
            // tile holds several rows of the same lane at distinct positions.
            let repeated = tiles.iter().any(|t| {
                let mut lanes = t.row_lanes.clone();
                lanes.sort_unstable();
                lanes.windows(2).any(|w| w[0] == w[1])
            });
            assert!(repeated, "budget {budget} repeats a lane within a tile");
            for tile in &tiles {
                let mut pairs: Vec<(usize, usize)> = tile
                    .row_lanes
                    .iter()
                    .copied()
                    .zip(tile.positions.iter().copied())
                    .collect();
                pairs.sort_unstable();
                assert!(pairs.windows(2).all(|w| w[0] != w[1]), "unique positions");
            }
        }
    }

    #[test]
    fn joint_tiles_cover_tails_and_a_prompt_longer_than_the_budget() {
        // A single prompt longer than the budget: repeated lane, short tail.
        let tiles = collect_tiles(&[100], 64);
        assert_eq!(
            tiles.iter().map(|t| t.tokens.len()).collect::<Vec<_>>(),
            [64, 36]
        );
        assert_coverage(&[100], 64, &tiles);
        assert_final_picks(&[100], &tiles);
        assert!(tiles.iter().all(|t| t.row_lanes.iter().all(|&l| l == 0)));
        // Unequal prompts whose final rows land in different tiles.
        let lengths = [3, 70, 1, 64];
        let tiles = collect_tiles(&lengths, 32);
        assert_coverage(&lengths, 32, &tiles);
        assert_final_picks(&lengths, &tiles);
        let last_tile = tiles.len() - 1;
        let final_tiles: Vec<usize> = lengths
            .iter()
            .enumerate()
            .map(|(owner, &len)| {
                tiles
                    .iter()
                    .position(|t| {
                        t.owners
                            .iter()
                            .enumerate()
                            .any(|(row, &o)| o == owner && t.positions[row] + 1 == len)
                    })
                    .expect("final row present")
            })
            .collect();
        assert!(final_tiles.iter().any(|&t| t != last_tile) || lengths.len() == 1);
    }

    #[test]
    fn joint_tiles_at_the_slot_budget_keep_the_old_packing() {
        // Four slots packed four rows at a time: the pre-separation behavior.
        let tiles = collect_tiles(&[2, 7], 4);
        assert_eq!(
            tiles.iter().map(|t| t.tokens.len()).collect::<Vec<_>>(),
            [4, 4, 1]
        );
        assert_eq!(tiles[0].owners, [0, 1, 0, 1]);
        assert_eq!(tiles[0].positions, [0, 0, 1, 1]);
        assert_coverage(&[2, 7], 4, &tiles);
        assert_final_picks(&[2, 7], &tiles);
        let tiles = collect_tiles(&[5, 5, 5, 5], 4);
        assert_eq!(tiles.len(), 5);
        assert!(tiles.iter().all(|t| t.tokens.len() == 4));
        assert_coverage(&[5, 5, 5, 5], 4, &tiles);
        assert_final_picks(&[5, 5, 5, 5], &tiles);
    }

    #[test]
    fn joint_completion_barrier_forward_counts() {
        // Forwards (tiles) for k joint prompts of 88 rows each, the median
        // stateless prompt of the HIPF-1997 capture, at each workspace budget.
        let forwards = |budget: usize, k: usize| collect_tiles(&vec![88; k], budget).len();
        for &budget in &[4usize, 32, 64] {
            for k in 1..=4usize {
                let expected = (k * 88).div_ceil(budget);
                assert_eq!(forwards(budget, k), expected, "budget {budget} k {k}");
                println!("budget {budget:2} k {k}: {} forwards", forwards(budget, k));
            }
        }
        // At the slot budget the joint completion barrier makes prefill
        // grow linearly with k; a larger workspace budget breaks that.
        assert_eq!(forwards(4, 4), 4 * forwards(4, 1));
        assert!(forwards(32, 4) < 4 * forwards(32, 1));
        assert!(forwards(64, 4) < 4 * forwards(64, 1));
        assert!(forwards(64, 4) < forwards(4, 4));
    }
}
