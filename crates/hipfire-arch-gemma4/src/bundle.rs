// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Published Gemma 4 owner: config, weights, state and the engine session
//! cache.
//!
//! The KV caches are the whole request state (Gemma 4 is pure attention, and
//! the drafter keeps nothing of its own), so a session snapshot is the
//! append-only KV rows of every cache slot up to its position. Rows are
//! position-indexed and never rewritten below the position, so a snapshot
//! stores only the rows above its parent.
//!
//! The grid path reuses prompt KV up to a prefill chunk boundary. Short AR
//! prompts on gfx1151 can also reuse the prefix through a prior turn marker.
//! The short recipe captures that prefix at the natural prompt end and keeps
//! it separate from grid snapshots. Neither path captures decoded rows.

mod lanes;
mod mesh_family;

use crate::config::Gemma4Config;
use crate::forward;
use crate::gemma4::{Gemma4State, Gemma4Weights};
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::session_cache::{
    stride_boundaries, RowStream, SessionCache, SessionDriver, SessionRoute, SessionState,
    SnapshotParts, StateLayout,
};
use rdna_compute::Gpu;

/// Snapshot boundary stride in prompt tokens (a multiple of the 256-row
/// prefill chunk, so restored prefills keep the cold chunk grid).
pub const SESSION_STRIDE: usize = 1024;

/// Prefill rows per forward on `gpu_arch` where batched prefill is validated
/// (`HIPFIRE_GEMMA4_PREFILL_BATCH` overrides), else per-token decode. gfx1151
/// takes 256-row batches: its grouped MoE, Q8 and attention prefill routes
/// read each weight / KV tile once per batch.
pub fn prefill_rows_for_arch(gpu_arch: &str, requested: Option<usize>) -> usize {
    requested
        .unwrap_or(match gpu_arch {
            "gfx1151" => 256,
            "gfx1100" | "gfx1201" => 64,
            _ => 1,
        })
        .clamp(1, crate::gemma4::GEMMA4_FORWARD_BATCH_MAX)
}

/// Snapshot boundaries of `prompt` in `(after, up_to]`: every
/// [`SESSION_STRIDE`] tokens, plus the prompt length rounded down to the
/// prefill `width`, the last position a cold prefill of a longer prompt
/// reaches with whole chunks. A follow-up turn resumes there.
fn grid_boundaries(width: usize, prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
    let mut boundaries = stride_boundaries(SESSION_STRIDE, prompt, None, after, up_to);
    let grid_end = prompt.len() / width * width;
    if grid_end > after && grid_end <= up_to {
        boundaries.push(grid_end);
        // A width that does not divide the stride can put the grid end
        // below the last stride multiple.
        boundaries.sort_unstable();
        boundaries.dedup();
    }
    boundaries
}

/// Whether a snapshot of a shorter prompt restores cold-exact state for a
/// longer one at prefill `width`. The cache resumes a longer prompt at a
/// shorter prompt's grid end, which falls inside one of the longer prompt's
/// 256-row chunks; the KV bytes equal a cold prefill only when every chunk
/// starts on a 64-row edge. Two gfx1151 kernel facts set the 64 (Loki
/// HIPF-679): dense MQ4V2 projections take IU4 only at n >= 64 rows
/// (`prefill_rows_admit`, F16 WMMA below), and sliding-window prefill
/// attention puts each row group's key-tile origin relative to the chunk
/// start. Change either and `tests/session_cache_hw.rs` fails. Per-token
/// prefill splits anywhere.
pub fn cache_exact_width(width: usize) -> bool {
    width == 1 || width % 64 == 0
}

/// Published Gemma 4 owner (arch_id 13).
pub struct Gemma4Bundle {
    pub config: Gemma4Config,
    pub weights: Gemma4Weights,
    pub state: Gemma4State,
    /// End-of-turn token resolved from the tokenizer at load.
    pub eos_tok: u32,
    /// Rows per prefill forward (1 = per-token decode).
    prefill_rows: usize,
    /// Whether this bundle runs on `gfx1151` (the validated architecture for
    /// mixed prefill + AR decode lanes and dynamic 64-row chunk capping).
    is_gfx1151: bool,
    /// One-shot guard so a sub-grid `max_batch_tokens < 64` warning prints once.
    warned_sub_grid_cap: bool,
    short_ar_prefill_limit: usize,
    /// Prefill snapshot cache shared by every session plus this
    /// conversation's committed live state; `None` = off.
    session: Option<SessionDriver>,
    /// The KV state the engine loop's step program declares.
    mesh_state: Vec<hipfire_runtime::weight_manifest::StateEntry>,
    /// The engine loop's lanes, when the load staged a continuous batch: the
    /// lanes' state, and the runtime's lane table.
    lanes: Option<lanes::Gemma4Lanes>,
    lane_store: Option<hipfire_runtime::lane_store::LaneStore>,
    /// Start position of the current uncapped prompt segment (reused prefix or
    /// last snapshot boundary), so direct-stride capped prefill preserves any
    /// `< 64`-row uncapped tail chunk.
    cap_seg_start: usize,
}

/// Bytes of one position of one Q8_0 cache slot (K or V): 34-byte blocks of
/// 32 elements per head.
fn q8_row_bytes(kv: &KvCache) -> usize {
    kv.n_kv_heads * (kv.head_dim / 32) * 34
}

impl Gemma4Bundle {
    pub fn new(
        config: Gemma4Config,
        weights: Gemma4Weights,
        state: Gemma4State,
        gpu: &Gpu,
    ) -> Self {
        let requested = hipfire_config::developer_var("HIPFIRE_GEMMA4_PREFILL_BATCH")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        let mut prefill_rows = prefill_rows_for_arch(&gpu.arch, requested);
        if prefill_rows > 1 && !forward::supports_batched_prefill(&weights, &state) {
            eprintln!(
                "  gemma4: batched prefill is unavailable for this load; using per-token prefill"
            );
            prefill_rows = 1;
        }
        if !cache_exact_width(prefill_rows) {
            eprintln!(
                "  gemma4: prefill width {prefill_rows} is not 1 or a multiple of 64; session cache off"
            );
        }
        let short_ar_prefill_limit =
            forward::short_ar_prefill_limit(&config, &weights, &state, gpu, prefill_rows);
        Self {
            eos_tok: config.eos_token,
            mesh_state: mesh_family::gemma4_state_manifest(&config),
            config,
            weights,
            state,
            prefill_rows,
            is_gfx1151: prefill_rows_for_arch(&gpu.arch, None) >= 128,
            warned_sub_grid_cap: false,
            short_ar_prefill_limit,
            session: None,
            lanes: None,
            lane_store: None,
            cap_seg_start: 0,
        }
    }

    /// Attach the session cache: prefill then restores and captures
    /// [`SESSION_STRIDE`]-token snapshots through it.
    pub fn attach_session_cache(&mut self, cache: SessionCache) {
        self.session = Some(SessionDriver::new(cache));
    }

    /// The attached session cache, if any.
    pub fn session_cache(&self) -> Option<&SessionCache> {
        self.session.as_ref().map(SessionDriver::cache)
    }

    /// Bytes of one [`SESSION_STRIDE`]-token delta snapshot.
    pub fn session_snapshot_bytes(&self) -> usize {
        let row = |kv: &KvCache| 2 * kv.k_gpu.len() * q8_row_bytes(kv);
        SESSION_STRIDE * (row(&self.state.kv_sliding) + row(&self.state.kv_full))
    }

    /// Run `f` with the driver taken out, so it can drive `self` as its
    /// [`SessionState`]. `None` without a cache.
    fn with_session<R>(&mut self, f: impl FnOnce(&mut SessionDriver, &mut Self) -> R) -> Option<R> {
        let mut session = self.session.take()?;
        let result = f(&mut session, self);
        self.session = Some(session);
        Some(result)
    }

    fn capture_prompt_prefix(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.with_session(|session, bundle| session.capture_deferred_prefill(gpu, bundle))
            .unwrap_or(Ok(()))
    }

    /// Prefill the canonical `prompt` on `route`, skipping the `reused`
    /// tokens `ArchModel::session_plan` returned: resume at the resident
    /// snapshot, restore a cached one, or start cold, then run the rest in
    /// prefill chunks that stop at every snapshot boundary. Returns the last
    /// prompt token's logits.
    pub fn prefill(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        reused: usize,
        route: SessionRoute,
    ) -> Result<Vec<f32>, String> {
        self.prefill_abortable(gpu, prompt, reused, route, &|| false)
            .map(|logits| logits.expect("a never-abort prefill finishes"))
    }

    /// [`Self::prefill`] that polls `abort` before every forward segment (the
    /// snapshot-boundary cadence, so the chunks are the same); `None`: the
    /// client aborted, the state holds a partial prompt.
    pub fn prefill_abortable(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        reused: usize,
        route: SessionRoute,
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if reused >= prompt.len() {
            return Err(format!(
                "gemma4 prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        match self.with_session(|session, bundle| {
            session.begin(gpu, bundle, prompt, route, reused, false)
        }) {
            Some(result) => {
                result?;
            }
            None if reused == 0 => self.state.reset(),
            None => {
                return Err(format!(
                    "gemma4 session cache is not attached; cannot reuse {reused} tokens"
                ))
            }
        }
        let mut pos = reused;
        loop {
            if abort() {
                return Ok(None);
            }
            let boundary = self.session.as_ref().and_then(SessionDriver::next_boundary);
            let stop = boundary.unwrap_or(prompt.len()).min(prompt.len());
            if stop == prompt.len() {
                let logits = if route == SessionRoute::Ar
                    && forward::try_short_ar_prefill_device(
                        &self.config,
                        &self.weights,
                        &mut self.state,
                        gpu,
                        &prompt[pos..],
                        pos,
                        self.prefill_rows,
                    )? {
                    gpu.download_f32(&self.state.logits)
                        .map_err(|e| format!("gemma4 short prefill download logits: {e:?}"))?
                } else {
                    self.forward_rows(gpu, &prompt[pos..], pos)?
                };
                if boundary == Some(stop) {
                    self.with_session(|session, bundle| session.at_boundary(gpu, bundle, prompt))
                        .unwrap_or(Ok(()))?;
                }
                self.capture_prompt_prefix(gpu)?;
                self.cap_seg_start = self.state.n_tokens;
                return Ok(Some(logits));
            }
            self.forward_rows_silent(gpu, &prompt[pos..stop], pos)?;
            self.with_session(|session, bundle| session.at_boundary(gpu, bundle, &prompt[..stop]))
                .unwrap_or(Ok(()))?;
            pos = stop;
        }
    }

    /// `tokens` at `[start, start + len)` in prefill chunks; returns the last
    /// token's logits.
    pub(crate) fn forward_rows(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start: usize,
    ) -> Result<Vec<f32>, String> {
        let width = self.prefill_rows;
        let mut logits = Vec::new();
        let n_chunks = tokens.len().div_ceil(width);
        for (i, chunk) in tokens.chunks(width).enumerate() {
            let pos = start + i * width;
            logits = if let [token] = chunk {
                forward::decode_step(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    *token,
                    pos as u32,
                )?
            } else if i + 1 < n_chunks {
                // Only the last chunk's logits are returned; skip the LM head.
                forward::forward_prefill_batch(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk,
                    pos,
                )?;
                Vec::new()
            } else {
                forward::forward_batch(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk,
                    pos,
                )?
            };
        }
        Ok(logits)
    }

    /// As [`Self::forward_rows`] but without the logits of batched chunks.
    fn forward_rows_silent(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String> {
        if self.prefill_rows == 1 {
            return self.forward_rows(gpu, tokens, start).map(drop);
        }
        forward::forward_prefill_batch(
            &self.config,
            &self.weights,
            &mut self.state,
            gpu,
            tokens,
            start,
        )
    }

    fn layout(&self, rows: usize) -> StateLayout<'_> {
        let mut streams = Vec::new();
        for kv in [&self.state.kv_sliding, &self.state.kv_full] {
            let row_bytes = q8_row_bytes(kv);
            for tensor in kv.k_gpu.iter().chain(&kv.v_gpu) {
                streams.push(RowStream {
                    buf: &tensor.buf,
                    row_bytes,
                    rows,
                });
            }
        }
        StateLayout {
            fixed: Vec::new(),
            rows: streams,
        }
    }
}

fn meta_position(meta: &[u8]) -> Result<usize, String> {
    let bytes: [u8; 8] = meta
        .try_into()
        .map_err(|_| "gemma4 session snapshot shape mismatch".to_string())?;
    Ok(u64::from_le_bytes(bytes) as usize)
}

impl SessionState for Gemma4Bundle {
    /// The grid paths share a scope. The short AR recipe uses a separate
    /// scope because its KV bytes can differ from the grid path.
    fn snapshot_scope(&self, _route: SessionRoute) -> Option<String> {
        (self.state.kv_sliding.quant_q8
            && self.state.kv_full.quant_q8
            && cache_exact_width(self.prefill_rows))
        .then(|| format!("gemma4/rows{}", self.prefill_rows))
    }

    fn snapshot_boundaries(&self, prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
        grid_boundaries(self.prefill_rows, prompt, after, up_to)
    }

    fn deferred_prefill_marker(&self, route: SessionRoute, prompt_len: usize) -> Option<u32> {
        (route == SessionRoute::Ar && prompt_len <= self.short_ar_prefill_limit)
            .then_some(self.eos_tok)
    }

    fn deferred_prefill_parts(
        &mut self,
        route: SessionRoute,
        position: usize,
        end: usize,
    ) -> Result<SnapshotParts<'_>, String> {
        if self.deferred_prefill_marker(route, end).is_none()
            || self.state.n_tokens != end
            || position > end
        {
            return Err(format!(
                "gemma4 session capture: invalid short prompt at {position}/{end}"
            ));
        }
        Ok(SnapshotParts {
            meta: (position as u64).to_le_bytes().to_vec(),
            layout: self.layout(position),
        })
    }

    fn snapshot_parts(
        &mut self,
        _route: SessionRoute,
        position: usize,
    ) -> Result<SnapshotParts<'_>, String> {
        if self.state.n_tokens != position {
            return Err(format!(
                "gemma4 session capture: state at {}, not {position}",
                self.state.n_tokens
            ));
        }
        Ok(SnapshotParts {
            meta: (position as u64).to_le_bytes().to_vec(),
            layout: self.layout(position),
        })
    }

    fn restore_parts(
        &mut self,
        _gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<StateLayout<'_>, String> {
        let position = meta_position(meta)?;
        if position >= self.state.max_seq {
            return Err(format!(
                "gemma4 session restore: position {position} exceeds max_seq {}",
                self.state.max_seq
            ));
        }
        Ok(self.layout(position))
    }

    fn finish_restore(
        &mut self,
        _gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<(), String> {
        self.state.n_tokens = meta_position(meta)?;
        Ok(())
    }

    fn live_position(&self, _route: SessionRoute) -> Option<usize> {
        Some(self.state.n_tokens)
    }

    fn growth_reserve_bytes(&self, _gpu: &Gpu, _through: usize) -> u64 {
        // Both caches are allocated for the admitted context at load.
        0
    }

    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset();
        Ok(())
    }
}

impl hipfire_runtime::arch_model::ArchModel for Gemma4Bundle {
    fn dim(&self) -> usize {
        self.config.dim
    }
    fn n_layers(&self) -> usize {
        self.config.n_layers
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn arch_key(&self) -> &'static str {
        "gemma4"
    }
    /// The config's `<eos>`, then the end-of-turn id resolved at load.
    fn eos_ids(&self) -> Vec<u32> {
        vec![self.config.eos_token, self.eos_tok]
    }
    fn bos_id(&self) -> Option<u32> {
        Some(self.config.bos_token)
    }
    fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lane_store.as_ref().map(|store| store.sampled())
    }
    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        self.lane_store
            .as_ref()
            .map(|store| store.rows_exact(row_budget))
    }
    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(hipfire_runtime::lane_store::stage_lanes(
            self, gpu, n, sampled, drafter,
        ))
    }
    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        // Two caches (sliding + full) and no basis for preferring one.
        None
    }
    fn reset_session_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset();
        if let Some(session) = self.session.as_mut() {
            session.forget_live();
        }
        Ok(())
    }
    fn session_cache_attached(&self) -> bool {
        self.session.is_some()
    }
    fn session_plan_capped(&self, prompt: &[u32], route: SessionRoute, cap: usize) -> usize {
        self.session
            .as_ref()
            .map_or(0, |session| session.plan_capped(self, prompt, route, cap))
    }
    fn session_plan_is_live(&self, prompt: &[u32], route: SessionRoute, reused: usize) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.plan_is_live(self, prompt, route, reused))
    }
    fn session_commit(&mut self) {
        if let Some(session) = self.session.as_mut() {
            session.commit();
        }
    }
    fn free_gpu(self: Box<Self>, gpu: &mut Gpu) {
        let b = *self;
        if let Some(mut session) = b.session {
            session.clear(gpu);
        }
        b.state.free_gpu(gpu);
        drop(b.lanes);
        if let Some(store) = b.lane_store {
            store.free_gpu(gpu);
        }
        b.weights.free_gpu(gpu);
    }
    fn mesh_family(&mut self) -> Option<&mut dyn hipfire_runtime::mesh_family::MeshFamily> {
        Some(self)
    }
    fn spec_target(&mut self) -> Option<&mut dyn hipfire_runtime::spec::SpecTarget> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{cache_exact_width, grid_boundaries, prefill_rows_for_arch, SESSION_STRIDE};

    #[test]
    fn session_cache_only_at_64_row_exact_widths() {
        for width in [1, 64, 128, 192, 256] {
            assert!(cache_exact_width(width), "{width}");
        }
        for width in [8, 32, 48, 96, 100] {
            assert!(!cache_exact_width(width), "{width}");
        }
    }

    #[test]
    fn validated_arches_default_to_batched_prefill() {
        assert_eq!(prefill_rows_for_arch("gfx1100", None), 64);
        assert_eq!(prefill_rows_for_arch("gfx1201", None), 64);
        assert_eq!(prefill_rows_for_arch("gfx1151", None), 256);
    }

    #[test]
    fn unvalidated_arches_keep_the_sequential_default() {
        for arch in ["gfx1200", "gfx942"] {
            assert_eq!(prefill_rows_for_arch(arch, None), 1);
        }
    }

    #[test]
    fn explicit_override_wins_and_is_clamped() {
        assert_eq!(prefill_rows_for_arch("gfx1100", Some(8)), 8);
        assert_eq!(prefill_rows_for_arch("gfx1201", Some(32)), 32);
        assert_eq!(prefill_rows_for_arch("gfx1100", Some(0)), 1);
        assert_eq!(prefill_rows_for_arch("gfx1100", Some(512)), 256);
    }

    #[test]
    fn prompt_end_boundary_is_on_the_prefill_grid() {
        let prompt = vec![7u32; 1136];
        // Stride multiple, then the prompt rounded down to the width.
        assert_eq!(
            grid_boundaries(64, &prompt, 0, 1136),
            vec![SESSION_STRIDE, 1088]
        );
        assert_eq!(grid_boundaries(256, &prompt, 0, 1136), vec![SESSION_STRIDE]);
        // Per-token prefill resumes at the prompt end itself.
        assert_eq!(grid_boundaries(1, &prompt, 1106, 1136), vec![1136]);
        // Nothing at or below `after`, nothing above `up_to`.
        assert_eq!(
            grid_boundaries(64, &prompt, 1088, 1136),
            Vec::<usize>::new()
        );
        assert_eq!(grid_boundaries(64, &prompt, 0, 1087), vec![SESSION_STRIDE]);
        // A width that does not divide the stride stays ascending.
        assert_eq!(
            grid_boundaries(100, &prompt[..1050], 0, 1050),
            vec![1000, SESSION_STRIDE]
        );
    }
}
