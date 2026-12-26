// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Continuous-batch lane decode: `B` independent sequences decode one token
//! each through the same layer program as the singleton (`rows = B`), each
//! lane at its own position over lane-major Q8 KV arenas
//! ([`KvRoute::Lanes`](hipfire_dispatch::pipeline::sandwich::KvRoute)).
//!
//! A lane is seeded by the singleton prefill on the caller's [`GlimmerState`]
//! and a copy of its KV rows ([`GlimmerLanes::import`], [`copy_rows`]), so
//! lane KV is byte-identical to the singleton's at the seam.
//!
//! [`GlimmerLanes`] owns its arenas for the legacy lane driver. The engine
//! loop's arenas belong to the runtime lane store (`crate::engine`); both run
//! [`forward_lane_rows`].

use crate::config::GlimmerConfig;
use crate::forward::{embed_rows, glimmer_lm_head_picks, htod_i32, rows_io, RowsScratch};
use crate::glimmer::{GlimmerState, GlimmerWeights, GLIMMER_MAX_SPEC_BLOCK};
use crate::program::{self, LaneKv};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::pipeline::{execute_steps, RowsRoute};
use hipfire_runtime::llama::KvCache;
use rdna_compute::Gpu;

/// One position of one layer's Q8_0 K (or V): `n_kv * head_dim / 32` blocks
/// of 34 bytes, in F32 words.
fn q8_row_words(cfg: &GlimmerConfig) -> usize {
    cfg.n_kv_heads * (cfg.head_dim / 32) * 34 / 4
}

/// The lane-major sliding and full Q8 KV arenas of `lanes` lanes of
/// `lane_capacity` rows each.
pub(crate) fn alloc_arenas(
    gpu: &mut Gpu,
    cfg: &GlimmerConfig,
    lanes: usize,
    lane_capacity: usize,
) -> Result<(KvCache, KvCache), String> {
    // The batched LM head shares the singleton state's verify buffers.
    if !(1..=GLIMMER_MAX_SPEC_BLOCK).contains(&lanes) {
        return Err(format!(
            "glimmer lanes: {lanes} lanes outside 1..={GLIMMER_MAX_SPEC_BLOCK}"
        ));
    }
    let max_cap = GlimmerLanes::max_lane_capacity(gpu, cfg);
    if lane_capacity == 0 || lane_capacity > max_cap {
        return Err(format!(
            "glimmer lanes: lane capacity {lane_capacity} outside 1..={max_cap}"
        ));
    }
    let rows = lanes * lane_capacity;
    let (n_kv, hd) = (cfg.n_kv_heads, cfg.head_dim);
    let kv_sliding = KvCache::new_gpu_q8(gpu, cfg.n_sliding_layers(), n_kv, hd, rows)
        .map_err(|e| format!("glimmer lanes: sliding kv: {e:?}"))?;
    match KvCache::new_gpu_q8(gpu, cfg.n_full_layers(), n_kv, hd, rows) {
        Ok(kv_full) => Ok((kv_sliding, kv_full)),
        Err(e) => {
            let _ = kv_sliding.free_gpu(gpu);
            Err(format!("glimmer lanes: full kv: {e:?}"))
        }
    }
}

/// Copy positions `0..len` between `state`'s KV and lane `lane` of the
/// `(sliding, full)` arenas: into the lane (`into_lane`) or out of it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_rows(
    gpu: &mut Gpu,
    cfg: &GlimmerConfig,
    state: &GlimmerState,
    (sliding, full): (&KvCache, &KvCache),
    lane_capacity: usize,
    lane: usize,
    len: usize,
    into_lane: bool,
) -> Result<(), String> {
    if len > lane_capacity || len > state.max_seq {
        return Err(format!(
            "glimmer lanes: copy of {len} rows of lane {lane} (capacity {lane_capacity})"
        ));
    }
    let row = q8_row_words(cfg);
    let (lane_off, n) = (lane * lane_capacity * row, len * row);
    for (resident, lanes) in [(&state.kv_sliding, sliding), (&state.kv_full, full)] {
        for (r, l) in resident
            .k_gpu
            .iter()
            .zip(&lanes.k_gpu)
            .chain(resident.v_gpu.iter().zip(&lanes.v_gpu))
        {
            let (r, l) = (r.sub_offset(0, n), l.try_sub_offset(lane_off, n)?);
            let (dst, src) = if into_lane { (&l, &r) } else { (&r, &l) };
            // A kernel copy, so graph capture and replay see it.
            gpu.copy_f32_buffer(dst, src, n)
                .map_err(|e| format!("glimmer lanes: copy: {e:?}"))?;
        }
    }
    Ok(())
}

/// Lane `lane`'s rows of the `(sliding, full)` arenas as KV caches of the
/// resident state's shape (no allocation; never freed on their own):
/// swapped into the state, the singleton decode runs on the lane.
pub(crate) fn lane_views(
    gpu: &mut Gpu,
    cfg: &GlimmerConfig,
    (sliding, full): (&KvCache, &KvCache),
    lane_capacity: usize,
    lane: usize,
) -> Result<(KvCache, KvCache), String> {
    let row = q8_row_words(cfg);
    let (off, n) = (lane * lane_capacity * row, lane_capacity * row);
    let mut view = |arena: &KvCache| -> Result<KvCache, String> {
        let mut v = KvCache::new_gpu_q8(gpu, 0, cfg.n_kv_heads, cfg.head_dim, lane_capacity)
            .map_err(|e| format!("glimmer lanes: view: {e:?}"))?;
        v.k_gpu = arena
            .k_gpu
            .iter()
            .map(|t| t.try_sub_offset(off, n))
            .collect::<Result<_, _>>()?;
        v.v_gpu = arena
            .v_gpu
            .iter()
            .map(|t| t.try_sub_offset(off, n))
            .collect::<Result<_, _>>()?;
        Ok(v)
    };
    Ok((view(sliding)?, view(full)?))
}

/// The trunk of one lane epoch: row `r` takes `tokens[r]` at `positions[r]`
/// of its lane in `lanes`; rows outside `lanes.active_mask` write no KV and
/// their rows are garbage. Returns the `rows`-row view of `scratch` whose
/// `x` holds the normed hidden rows (the LM head input).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_lane_rows(
    gpu: &mut Gpu,
    cfg: &GlimmerConfig,
    weights: &GlimmerWeights,
    state: &GlimmerState,
    scratch: &RowsScratch,
    max_rows: usize,
    lanes: LaneKv<'_>,
    tokens: &[u32],
    positions: &[usize],
) -> Result<RowsScratch, String> {
    let b = tokens.len();
    if b == 0 || b > max_rows || positions.len() != b {
        return Err(format!(
            "glimmer lanes: {b} tokens, {} positions, {max_rows} rows",
            positions.len()
        ));
    }
    let active_mask = lanes.active_mask;
    if b < 64 && active_mask >> b != 0 {
        return Err(format!(
            "glimmer lanes: mask {active_mask:#x} past {b} rows"
        ));
    }
    if let Some((row, &p)) = positions
        .iter()
        .enumerate()
        .find(|&(r, &p)| active_mask >> r & 1 == 1 && p >= lanes.lane_capacity)
    {
        return Err(format!(
            "glimmer lanes: row {row} at {p} past capacity {}",
            lanes.lane_capacity
        ));
    }
    let s = scratch.rows(cfg, b);
    htod_i32(gpu, &s.positions, positions.iter().map(|&p| p as i32))?;
    htod_i32(gpu, &s.token_ids, tokens.iter().map(|&t| t as i32))?;
    embed_rows(gpu, cfg, weights, state, &s, tokens)?;
    let ctx = DispatchCtx::new(gpu);
    // `Prefill` picks the multi-row projection ladder; attention takes
    // the lane route, never the prefill kernels.
    let mut io = rows_io(state, &s, b, RowsRoute::Prefill, 0);
    io.lanes = Some(lanes);
    for (layer, lw) in weights.layers.iter().enumerate() {
        let steps = program::layer_steps(cfg, layer, lw, state, &io);
        execute_steps(gpu, &ctx, &steps).map_err(|e| format!("glimmer lanes L{layer}: {e:?}"))?;
    }
    execute_steps(gpu, &ctx, &[io.final_norm(cfg, weights)])
        .map_err(|e| format!("glimmer lanes final norm: {e:?}"))?;
    Ok(s)
}

/// Lane-major KV and the `max_batch`-row scratch of the legacy lane driver.
pub struct GlimmerLanes {
    pub max_batch: usize,
    pub lane_capacity: usize,
    kv_sliding: KvCache,
    kv_full: KvCache,
    scratch: RowsScratch,
}

impl GlimmerLanes {
    /// Largest lane the per-head lane attention admits on `gpu`: its LDS
    /// grows with the lane (about 16K rows on gfx1151).
    pub fn max_lane_capacity(gpu: &Gpu, cfg: &GlimmerConfig) -> usize {
        gpu.attention_q8_0_kv_independent_max_lane_capacity(cfg.head_dim)
    }

    pub fn new(
        gpu: &mut Gpu,
        cfg: &GlimmerConfig,
        max_batch: usize,
        lane_capacity: usize,
    ) -> Result<Self, String> {
        let (kv_sliding, kv_full) = alloc_arenas(gpu, cfg, max_batch, lane_capacity)?;
        let scratch = match RowsScratch::alloc(gpu, cfg, max_batch) {
            Ok(s) => s,
            Err(e) => {
                let _ = kv_sliding.free_gpu(gpu);
                let _ = kv_full.free_gpu(gpu);
                return Err(e);
            }
        };
        Ok(Self {
            max_batch,
            lane_capacity,
            kv_sliding,
            kv_full,
            scratch,
        })
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        let _ = self.kv_sliding.free_gpu(gpu);
        let _ = self.kv_full.free_gpu(gpu);
        self.scratch.free(gpu);
    }

    /// Copy positions `0..len` of `state`'s KV (a singleton prefill) into
    /// lane `lane`.
    pub fn import(
        &self,
        gpu: &mut Gpu,
        cfg: &GlimmerConfig,
        state: &GlimmerState,
        lane: usize,
        len: usize,
    ) -> Result<(), String> {
        if lane >= self.max_batch {
            return Err(format!(
                "glimmer lanes: lane {lane} of {} lanes",
                self.max_batch
            ));
        }
        copy_rows(
            gpu,
            cfg,
            state,
            (&self.kv_sliding, &self.kv_full),
            self.lane_capacity,
            lane,
            len,
            true,
        )
    }

    /// Decode one token per lane: lane `r` takes `tokens[r]` at
    /// `positions[r]`; lanes outside `active_mask` write no KV and their rows
    /// are garbage. Returns each row's argmax; `logits_out` receives the
    /// `B * vocab` logits.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        gpu: &mut Gpu,
        cfg: &GlimmerConfig,
        weights: &GlimmerWeights,
        state: &GlimmerState,
        tokens: &[u32],
        positions: &[usize],
        active_mask: u64,
        logits_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        let lanes = LaneKv {
            sliding: &self.kv_sliding,
            full: &self.kv_full,
            lane_capacity: self.lane_capacity,
            active_mask,
            row_lanes: None,
        };
        let s = forward_lane_rows(
            gpu,
            cfg,
            weights,
            state,
            &self.scratch,
            self.max_batch,
            lanes,
            tokens,
            positions,
        )?;
        glimmer_lm_head_picks(
            gpu,
            cfg,
            weights,
            &s.x,
            tokens.len(),
            &state.logits,
            &state.logits_batch,
            &state.argmax_batch,
            logits_out,
        )
    }
}
