// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Gemma 4's engine lanes ([`MeshLanes`]): one extra KV set per request that
//! decodes beside others.
//!
//! The lanes' K/V live in one lane-major arena per cache slot: lane `i`
//! owns the `max_seq` rows from row `i * max_seq`. That is the layout
//! `KvRoute::Lanes` attends with `lane_capacity == max_seq` (batch row `r`
//! is lane `r`), so one forward over the lanes' rows reads the weights once
//! and reads and writes every lane in place ([`forward::forward_lane_rows`],
//! the mixed-row epoch). Its rows are not bit-identical to the one-row
//! decode (batched GEMMs and per-row positions in attention). Rows of the
//! row-exact class (`serve.batch_exact`), lone shared rows, sparse pairs,
//! and loads without batched rows use the one-row decode instead: the eager
//! decode the legacy loop's captured graph replays byte-identically, with
//! the lane's caches swapped in for the step. These caches are non-owning
//! views, so the resident buffers and their captured graph stay unchanged.
//!
//! A lane is never a conversation record ([`MeshLanes::keeps_records`]):
//! decoded rows are not reused (`bundle.rs`), so a finished lane is freed.
//!
//! On a load with the EAGLE drafter the lanes run speculative windows
//! ([`MeshLanes::windows`]): each lane holds a fork of the drafter (shared
//! weights, its own conditioning hidden). A window epoch drafts each lane's
//! block on its swapped-in caches, then verifies every lane's block in one
//! forward over the arenas (row `r` belongs to the lane its block came
//! from), and each lane commits its greedy prefix as the singleton does
//! ([`Gemma4Bundle::shared_windows`]). Under `serve.batch_exact` and on loads
//! without batched rows each lane runs the singleton's own `mtp_step`.

use super::mesh_family::device;
use super::{q8_row_bytes, Gemma4Bundle};
use crate::config::Gemma4Config;
use crate::forward;
use crate::gemma4::{Gemma4State, Gemma4Weights};
use crate::mtp::Gemma4Drafter;
use hipfire_config::LaneRowExact;
use hipfire_runtime::batch_exact::{
    class_row_exact, decode_lane_row_exact, ExactAck, LanePhase, RequestClass,
};
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, LaneWindow, MeshLanes};
use hipfire_runtime::multi_gpu::executor::Result;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::{MtpDrafter, Speculator};
use rdna_compute::{DType, Gpu, GpuTensor};

struct Lane {
    /// Views of this lane's region of the arenas; never freed.
    kv_sliding: KvCache,
    kv_full: KvCache,
    n_tokens: usize,
    /// The request holding the lane; `None` = free.
    tag: Option<u64>,
    /// The window lane's drafter fork; `None` on AR lanes.
    drafter: Option<Gemma4Drafter>,
    /// A window lane's pending seed: emitted, not in the KV.
    seed: u32,
}

/// The staged lanes, their K/V arenas and the device argmax slot their rows
/// share.
pub(super) struct Gemma4Lanes {
    /// Lane-major arenas of `lanes.len() * max_seq` rows per slot.
    arena_sliding: KvCache,
    arena_full: KvCache,
    lanes: Vec<Lane>,
    top1: GpuTensor,
    /// Window lanes: the post-norm hidden rows of a shared verify,
    /// `[lanes * (K + 1), dim]`.
    verify_hidden: Option<GpuTensor>,
    /// Sampled requests may take a lane (`serve.batch_sampled`).
    sampled: bool,
    /// The load runs batched rows, so an epoch of 2+ shared rows is one
    /// forward ([`forward::forward_lane_rows`]).
    /// halo 26B-A4B: 2 rows 36.6 ms vs 2 x 20.1 ms one-row (HIPF-545).
    mixed: bool,
    /// `serve.batch_exact`: which rows keep the one-row decode.
    exact: LaneRowExact,
}

impl Gemma4Lanes {
    pub(super) fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            if let Some(drafter) = lane.drafter {
                drafter.free_gpu(gpu);
            }
        }
        let _ = self.arena_sliding.free_gpu(gpu);
        let _ = self.arena_full.free_gpu(gpu);
        let _ = gpu.free_tensor(self.top1);
        if let Some(hidden) = self.verify_hidden {
            let _ = gpu.free_tensor(hidden);
        }
    }
}

/// A lane-major arena for `n` KV sets shaped like `kv` (Q8 caches only).
fn alloc_arena(gpu: &mut Gpu, kv: &KvCache, n: usize) -> Result<KvCache> {
    let rows = n * kv.max_seq;
    KvCache::new_gpu_q8(gpu, kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, rows)
        .map_err(|e| format!("gemma4 lane KV: {e:?}"))
}

/// Lane `lane`'s region of `arena` as a non-owning KV set shaped like `kv`.
fn lane_view(gpu: &mut Gpu, arena: &KvCache, kv: &KvCache, lane: usize) -> Result<KvCache> {
    let lane_bytes = kv.max_seq * q8_row_bytes(kv);
    // The arena tensors count f32 words.
    if !lane_bytes.is_multiple_of(4) {
        return Err(format!(
            "gemma4 lane KV: {lane_bytes} lane bytes are not whole words"
        ));
    }
    let (offset, len) = (lane * lane_bytes / 4, lane_bytes / 4);
    let views = |tensors: &[GpuTensor]| {
        tensors
            .iter()
            .map(|t| t.try_sub_offset(offset, len))
            .collect::<std::result::Result<Vec<_>, String>>()
    };
    // Zero slots allocate nothing; the views replace them.
    let mut view = KvCache::new_gpu_q8(gpu, 0, kv.n_kv_heads, kv.head_dim, kv.max_seq)
        .map_err(|e| format!("gemma4 lane KV view: {e:?}"))?;
    view.k_gpu = views(&arena.k_gpu)?;
    view.v_gpu = views(&arena.v_gpu)?;
    Ok(view)
}

/// Copy the first `rows` positions of every K/V slot of `src` into `dst`.
fn copy_rows(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    let bytes = rows * q8_row_bytes(src);
    for (d, s) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        gpu.memcpy_dtod_at_auto(&d.buf, 0, &s.buf, 0, bytes)
            .map_err(|e| format!("gemma4 lane KV copy: {e:?}"))?;
    }
    Ok(())
}

/// Fewest window lanes whose blocks share one verify forward; fewer run the
/// singleton's window each. halo 26B-A4B, draft 3 (HIPF-700 r4,
/// `bench_lane_rows_gemma4`): one window 7.45 ms drafts + about 38.8 ms
/// 4-row verify; a shared verify of 2 lanes x 4 rows 56.75 ms, of 4 lanes
/// 84.34 ms. 2 lanes: 2 x 46.3 = 92.5 ms singleton vs 71.7 ms shared.
const SHARED_VERIFY_MIN_LANES: usize = 2;

/// Whether a window epoch of `lanes` lanes, `block_rows` verify rows in all,
/// verifies in one forward ([`Gemma4Bundle::shared_windows`]); else each lane
/// runs the singleton's window. The forward takes at most 64 rows.
fn shares_verify(mixed: bool, exact: LaneRowExact, lanes: usize, block_rows: usize) -> bool {
    mixed && exact == LaneRowExact::Off && lanes >= SHARED_VERIFY_MIN_LANES && block_rows <= 64
}

/// [`Gemma4Bundle::engine_lanes_exact`] of staged lanes: whether they keep
/// `class` on the singleton's row in `phase`. A window epoch shares a verify
/// only at `off` ([`shares_verify`]), and window lanes take no AR request.
fn lane_row_exact(
    mixed: bool,
    windows: bool,
    mode: LaneRowExact,
    phase: LanePhase,
    rows: usize,
    class: RequestClass,
) -> bool {
    match phase {
        LanePhase::Verify => !(windows && mixed && mode == LaneRowExact::Off && rows >= 2),
        LanePhase::Decode if windows => true,
        _ => decode_lane_row_exact(mixed, mode, phase, rows, class),
    }
}

impl Gemma4Bundle {
    /// Stage `n` engine lanes, each a KV set shaped like the resident caches
    /// in lane-major arenas; `sampled` admits sampled requests to them. With
    /// the load's EAGLE `drafter` the lanes run its windows. Q8 caches only
    /// (a park copies Q8 rows).
    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        if self.lanes.is_some() {
            return Err("gemma4 engine lanes are already staged".into());
        }
        let drafter = match drafter {
            None => None,
            Some(spec) => Some(
                spec.drafter_any_mut()
                    .and_then(|any| any.downcast_mut::<Gemma4Drafter>())
                    .ok_or("gemma4 window lanes take the Gemma 4 EAGLE drafter")?,
            ),
        };
        let (sliding, full) = (&self.state.kv_sliding, &self.state.kv_full);
        if !(sliding.quant_q8 && full.quant_q8) {
            return Err("gemma4 engine lanes need Q8 KV caches".into());
        }
        let arena_sliding = alloc_arena(gpu, sliding, n)?;
        let arena_full = match alloc_arena(gpu, full, n) {
            Ok(arena) => arena,
            Err(error) => {
                let _ = arena_sliding.free_gpu(gpu);
                return Err(error);
            }
        };
        let top1 = match gpu.zeros(&[std::mem::size_of::<u32>()], DType::Raw) {
            Ok(top1) => top1,
            Err(error) => {
                let _ = arena_sliding.free_gpu(gpu);
                let _ = arena_full.free_gpu(gpu);
                return Err(format!("gemma4 lane argmax slot: {error:?}"));
            }
        };
        // The lane attention sizes its LDS by one lane's rows.
        let head_dim = sliding.head_dim.max(full.head_dim);
        let lds_ok =
            gpu.attention_q8_0_kv_independent_max_lane_capacity(head_dim) >= sliding.max_seq;
        let mixed = self.prefill_rows > 1 && (2..=64).contains(&n) && lds_ok;
        let verify_hidden = match drafter.as_deref() {
            Some(drafter) if mixed => {
                let rows = n * (drafter.k() + 1);
                match gpu.zeros(&[rows * self.config.dim], DType::F32) {
                    Ok(hidden) => Some(hidden),
                    Err(error) => {
                        let _ = arena_sliding.free_gpu(gpu);
                        let _ = arena_full.free_gpu(gpu);
                        let _ = gpu.free_tensor(top1);
                        return Err(format!("gemma4 lane verify hidden: {error:?}"));
                    }
                }
            }
            _ => None,
        };
        let mut staged = Gemma4Lanes {
            arena_sliding,
            arena_full,
            lanes: Vec::with_capacity(n),
            top1,
            verify_hidden,
            sampled,
            mixed,
            exact: hipfire_config::qwen4_lane_row_exact(),
        };
        for i in 0..n {
            let lane = lane_view(gpu, &staged.arena_sliding, sliding, i).and_then(|kv_sliding| {
                let mut lane = Lane {
                    kv_sliding,
                    kv_full: lane_view(gpu, &staged.arena_full, full, i)?,
                    n_tokens: 0,
                    tag: None,
                    drafter: None,
                    seed: 0,
                };
                if let Some(drafter) = drafter.as_deref() {
                    lane.drafter = Some(drafter.fork(gpu)?);
                }
                Ok(lane)
            });
            match lane {
                Ok(lane) => staged.lanes.push(lane),
                Err(error) => {
                    staged.free_gpu(gpu);
                    return Err(error);
                }
            }
        }
        self.lanes = Some(staged);
        Ok(())
    }

    /// Whether [`Self::stage_engine_lanes`] staged lanes on this load.
    pub fn engine_lanes_staged(&self) -> bool {
        self.lanes.is_some()
    }

    /// The staged lanes' `sampled` flag; `None` without lanes.
    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lanes.as_ref().map(|staged| staged.sampled)
    }

    /// The `serve.batch_exact` ack of the staged lanes.
    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.lanes.as_ref().map(|staged| {
            let windows = staged.lanes.iter().all(|lane| lane.drafter.is_some());
            ExactAck::of(staged.sampled, row_budget, |phase, rows, class| {
                lane_row_exact(staged.mixed, windows, staged.exact, phase, rows, class)
            })
        })
    }

    /// Move the resident request, `position` rows in the KV, into a free lane
    /// as `tag`: its first `rows` KV rows are copied, and a window lane's
    /// drafter fork adopts `from`'s window state. The prompt's pool snapshots
    /// publish now (as on a client cancel), and the resident state resets.
    fn park_rows(
        &mut self,
        gpu: &mut Gpu,
        tag: u64,
        position: usize,
        rows: usize,
        seed: u32,
        from: Option<&Gemma4Drafter>,
    ) -> Result<()> {
        if self.state.n_tokens != position {
            return Err(format!(
                "park: the resident state sits at {}, not after its {position} tokens",
                self.state.n_tokens
            ));
        }
        let staged = self.lanes.as_mut().ok_or("no gemma4 engine lanes staged")?;
        let lane = staged
            .lanes
            .iter_mut()
            .find(|lane| lane.tag.is_none())
            .ok_or("no free gemma4 engine lane")?;
        copy_rows(gpu, &lane.kv_sliding, &self.state.kv_sliding, rows)?;
        copy_rows(gpu, &lane.kv_full, &self.state.kv_full, rows)?;
        if let Some(from) = from {
            lane.drafter
                .as_mut()
                .ok_or("these gemma4 lanes run no speculative windows")?
                .adopt_window(gpu, from)?;
        }
        lane.n_tokens = position;
        lane.seed = seed;
        lane.tag = Some(tag);
        if let Some(session) = self.session.as_mut() {
            session.publish_captures();
            session.forget_live();
        }
        self.state.reset();
        Ok(())
    }

    /// [`MeshLanes::step_windows`] with the lanes taken out of the bundle,
    /// which each window borrows as its target.
    fn lane_windows(
        &mut self,
        gpu: &mut Gpu,
        staged: &mut Gemma4Lanes,
        rows: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        // Every fork drafts the load's K; the shared forward takes 64 rows.
        let fork = staged.lanes.first().and_then(|lane| lane.drafter.as_ref());
        let block_rows: usize = rows
            .iter()
            .map(|&(_, drafts)| drafts.min(fork.map_or(0, |d| d.k())) + 1)
            .sum();
        if shares_verify(staged.mixed, staged.exact, rows.len(), block_rows) {
            return self.shared_windows(gpu, staged, rows);
        }
        let resident = self.state.n_tokens;
        let eos = self.eos_tok;
        let mut windows = Vec::with_capacity(rows.len());
        for &(tag, drafts) in rows {
            let lane = staged
                .lanes
                .iter_mut()
                .find(|lane| lane.tag == Some(tag))
                .ok_or_else(|| format!("no gemma4 lane holds request {tag}"))?;
            let drafter = lane
                .drafter
                .as_mut()
                .ok_or("these gemma4 lanes run no speculative windows")?;
            // The singleton's draft count: `MtpSpeculator::step` clamps it
            // to the drafter's K the same way.
            let k = drafts.min(drafter.k());
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = lane.n_tokens;
            let window = drafter.mtp_step(gpu, self, lane.n_tokens, lane.seed, &[], k, eos, None);
            let advanced = self.state.n_tokens;
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = resident;
            let window = window?;
            lane.seed = *window
                .committed
                .last()
                .ok_or("a gemma4 lane window committed no token")?;
            lane.n_tokens = advanced;
            windows.push(LaneWindow {
                committed: window.committed,
                ar: false,
                accepted: window.accepted,
            });
        }
        Ok(windows)
    }

    /// One window epoch whose lanes share one verify forward: each lane
    /// drafts its block `[seed, drafts..]` on its swapped-in caches, one
    /// forward over the arenas verifies every block (its rows map to its
    /// lane), and each lane commits its greedy prefix from its block's rows
    /// as the singleton's window does. A row is not bit-identical to the
    /// singleton's verify (accepted lane-row drift, `serve.batch_exact`).
    fn shared_windows(
        &mut self,
        gpu: &mut Gpu,
        staged: &mut Gemma4Lanes,
        rows: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        let resident = self.state.n_tokens;
        let mut blocks = Vec::with_capacity(rows.len());
        for &(tag, drafts) in rows {
            let index = staged
                .lanes
                .iter()
                .position(|lane| lane.tag == Some(tag))
                .ok_or_else(|| format!("no gemma4 lane holds request {tag}"))?;
            let lane = &mut staged.lanes[index];
            let drafter = lane
                .drafter
                .as_mut()
                .ok_or("these gemma4 lanes run no speculative windows")?;
            let k = drafts.min(drafter.k());
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = lane.n_tokens;
            let block = drafter.draft_block(gpu, self, lane.n_tokens, lane.seed, k);
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = resident;
            blocks.push((index, block?));
        }
        let (mut tokens, mut positions, mut row_lanes) = (Vec::new(), Vec::new(), Vec::new());
        for (index, block) in &blocks {
            let at = staged.lanes[*index].n_tokens;
            tokens.extend_from_slice(block);
            positions.extend(at..at + block.len());
            row_lanes.extend(std::iter::repeat_n(*index, block.len()));
        }
        let n = tokens.len();
        let dim = self.config.dim;
        let hidden = staged
            .verify_hidden
            .as_ref()
            .ok_or("gemma4 window lanes have no shared verify rows")?
            .try_sub_offset(0, n * dim)?;
        let mut picks = Vec::with_capacity(n);
        forward::forward_lane_rows(
            &self.config,
            &self.weights,
            &mut self.state,
            gpu,
            &tokens,
            &forward::LaneRows {
                kv_sliding: &staged.arena_sliding,
                kv_full: &staged.arena_full,
                positions: &positions,
                active_mask: u64::MAX >> (64 - n),
                row_lanes: Some(&row_lanes),
            },
            Some(&hidden),
            Some(&mut picks),
            None,
        )?;
        let eos = self.eos_tok;
        let mut windows = Vec::with_capacity(blocks.len());
        let mut row = 0;
        for (index, block) in blocks {
            let lane = &mut staged.lanes[index];
            let drafter = lane
                .drafter
                .as_mut()
                .ok_or("these gemma4 lanes run no speculative windows")?;
            let rows = row..row + block.len();
            let block_hidden = hidden.sub_offset(row * dim, block.len() * dim);
            let window =
                drafter.commit_greedy(gpu, &block, &picks[rows], &block_hidden, dim, eos)?;
            row += block.len();
            lane.n_tokens += window.committed.len();
            lane.seed = *window
                .committed
                .last()
                .ok_or("a gemma4 lane window committed no token")?;
            windows.push(LaneWindow {
                committed: window.committed,
                ar: false,
                accepted: window.accepted,
            });
        }
        Ok(windows)
    }
}

impl MeshLanes for Gemma4Bundle {
    fn lane_capacity(&self) -> usize {
        self.lanes.as_ref().map_or(0, |staged| staged.lanes.len())
    }

    fn free_lanes(&self) -> usize {
        self.lanes.as_ref().map_or(0, |staged| {
            staged
                .lanes
                .iter()
                .filter(|lane| lane.tag.is_none())
                .count()
        })
    }

    /// One epoch steps every decoding lane.
    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    fn keeps_records(&self) -> bool {
        false
    }

    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        let position = prompt.len() + ran.len();
        self.park_rows(device(gpus)?, tag, position, position, seed, None)
            .map_err(LaneTransferError::Refused)
    }

    fn windows(&self) -> bool {
        self.lanes
            .as_ref()
            .is_some_and(|staged| staged.lanes.iter().all(|lane| lane.drafter.is_some()))
    }

    /// The request's window state moves into the lane's drafter fork; the
    /// pending seed's row moves with the KV when the next round attends it.
    fn park_window(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        emitted: &[u32],
        drafter: &mut dyn Speculator,
        _remaining: usize,
        _request_class: hipfire_runtime::batch_exact::RequestClass,
    ) -> std::result::Result<(), LaneTransferError> {
        let from = drafter
            .drafter_any_mut()
            .and_then(|any| any.downcast_mut::<Gemma4Drafter>())
            .ok_or("a gemma4 window lane takes the Gemma 4 EAGLE drafter")?;
        let seed = *emitted.last().ok_or("a window lane parks with its seed")?;
        let position = prompt.len() + emitted.len() - 1;
        let rows = position + usize::from(from.seed_row_cached());
        self.park_rows(device(gpus)?, tag, position, rows, seed, Some(from))
            .map_err(LaneTransferError::Refused)
    }

    fn step_windows(&mut self, gpus: &mut Gpus, rows: &[(u64, usize)]) -> Result<Vec<LaneWindow>> {
        let gpu = device(gpus)?;
        let mut staged = self.lanes.take().ok_or("no gemma4 engine lanes staged")?;
        let windows = self.lane_windows(gpu, &mut staged, rows);
        self.lanes = Some(staged);
        windows
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(format!(
            "gemma4 lane {tag} is not a conversation record"
        )))
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        let Gemma4Bundle {
            config,
            weights,
            state,
            lanes,
            ..
        } = self;
        let staged = lanes.as_mut().ok_or("no gemma4 engine lanes staged")?;
        let lane_of = rows
            .iter()
            .map(|&(tag, ..)| {
                staged
                    .lanes
                    .iter()
                    .position(|lane| lane.tag == Some(tag))
                    .ok_or_else(|| format!("no gemma4 lane holds request {tag}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mode = staged.exact;
        let shared: Vec<usize> = (0..rows.len())
            .filter(|&i| !class_row_exact(mode, rows[i].2.class()))
            .collect();
        let mut outs: Vec<Option<DecodeOut>> = rows.iter().map(|_| None).collect();
        // A pair in a wider tile costs more than two one-row steps.
        if staged.mixed
            && shared.len() >= 2
            && (shared.len() > 2 || shared.iter().all(|&i| lane_of[i] < 2))
        {
            let lane_rows: Vec<_> = shared
                .iter()
                .map(|&i| (lane_of[i], rows[i].1, rows[i].2 != LanePick::Top1))
                .collect();
            let mixed = step_mixed(config, weights, state, gpu, staged, &lane_rows)?;
            for (&i, out) in shared.iter().zip(mixed) {
                outs[i] = Some(out);
            }
        }
        for (i, &(_, token, pick)) in rows.iter().enumerate() {
            if outs[i].is_none() {
                let out = step_one(
                    config,
                    weights,
                    state,
                    gpu,
                    staged,
                    lane_of[i],
                    token,
                    pick != LanePick::Top1,
                )?;
                outs[i] = Some(out);
            }
        }
        Ok(outs.into_iter().flatten().collect())
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self
            .lanes
            .as_mut()
            .and_then(|staged| staged.lanes.iter_mut().find(|lane| lane.tag == Some(tag)))
        {
            lane.tag = None;
            lane.n_tokens = 0;
        }
    }
}

/// One forward over `rows` (`(lane, token, logits)`, each lane once): row
/// `r` of it is lane `r`, lanes without a row are masked out. Returns the
/// outputs in `rows` order and advances each lane.
fn step_mixed(
    cfg: &Gemma4Config,
    weights: &Gemma4Weights,
    state: &mut Gemma4State,
    gpu: &mut Gpu,
    staged: &mut Gemma4Lanes,
    rows: &[(usize, u32, bool)],
) -> Result<Vec<DecodeOut>> {
    let n = rows.iter().map(|r| r.0).max().map_or(0, |lane| lane + 1);
    let (mut tokens, mut positions, mut mask) = (vec![0u32; n], vec![0usize; n], 0u64);
    for &(lane, token, _) in rows {
        tokens[lane] = token;
        positions[lane] = staged.lanes[lane].n_tokens;
        mask |= 1 << lane;
    }
    let (mut top1, mut logits) = (Vec::new(), Vec::new());
    let want_top1 = rows.iter().any(|r| !r.2);
    let want_logits = rows.iter().any(|r| r.2);
    forward::forward_lane_rows(
        cfg,
        weights,
        state,
        gpu,
        &tokens,
        &forward::LaneRows {
            kv_sliding: &staged.arena_sliding,
            kv_full: &staged.arena_full,
            positions: &positions,
            active_mask: mask,
            row_lanes: None,
        },
        None,
        want_top1.then_some(&mut top1),
        want_logits.then_some(&mut logits),
    )?;
    let vocab = cfg.vocab_size;
    Ok(rows
        .iter()
        .map(|&(lane, _, sampled)| {
            staged.lanes[lane].n_tokens += 1;
            if sampled {
                DecodeOut::Logits(logits[lane * vocab..(lane + 1) * vocab].to_vec())
            } else {
                DecodeOut::Top1(top1[lane])
            }
        })
        .collect())
}

/// Lane `lane` runs `token` as its own one-token forward (whole-step), with
/// its caches swapped into the resident state for the step.
#[allow(clippy::too_many_arguments)]
fn step_one(
    cfg: &Gemma4Config,
    weights: &Gemma4Weights,
    state: &mut Gemma4State,
    gpu: &mut Gpu,
    staged: &mut Gemma4Lanes,
    lane: usize,
    token: u32,
    logits: bool,
) -> Result<DecodeOut> {
    let resident = state.n_tokens;
    let lane = &mut staged.lanes[lane];
    std::mem::swap(&mut state.kv_sliding, &mut lane.kv_sliding);
    std::mem::swap(&mut state.kv_full, &mut lane.kv_full);
    let position = lane.n_tokens as u32;
    let out =
        forward::decode_step_device(cfg, weights, state, gpu, token, position).and_then(|()| {
            if logits {
                return gpu
                    .download_f32(&state.logits)
                    .map(DecodeOut::Logits)
                    .map_err(|e| format!("gemma4 lane logits: {e:?}"));
            }
            gpu.argmax_f32_batched(&state.logits, &staged.top1, cfg.vocab_size, 1)
                .and_then(|()| gpu.download_raw_bytes(&staged.top1))
                .map_err(|e| format!("gemma4 lane argmax: {e:?}"))
                .and_then(|bytes| {
                    bytes
                        .get(..4)
                        .map(|b| DecodeOut::Top1(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                        .ok_or_else(|| "gemma4 lane argmax readback is short".to_string())
                })
        });
    std::mem::swap(&mut state.kv_sliding, &mut lane.kv_sliding);
    std::mem::swap(&mut state.kv_full, &mut lane.kv_full);
    state.n_tokens = resident;
    let out = out?;
    lane.n_tokens += 1;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{lane_row_exact, shares_verify};
    use hipfire_config::LaneRowExact::{self, Greedy, GreedySeeded, Off};
    use hipfire_runtime::batch_exact::ExactAck;

    const MODES: [LaneRowExact; 3] = [Off, Greedy, GreedySeeded];

    fn ack(mixed: bool, windows: bool, sampled: bool, mode: LaneRowExact) -> ExactAck {
        ExactAck::of(sampled, 64, |phase, rows, class| {
            lane_row_exact(mixed, windows, mode, phase, rows, class)
        })
    }

    /// The load ack's `continuous_batch_exact` must be false exactly when
    /// EAGLE window lanes can share a verify (whose rows drift).
    #[test]
    fn window_lanes_report_exact_unless_they_share_a_verify() {
        for mixed in [false, true] {
            for exact in MODES {
                for sampled in [false, true] {
                    let want = !shares_verify(mixed, exact, 2, 8);
                    assert_eq!(
                        ack(mixed, true, sampled, exact),
                        ExactAck {
                            exact: want,
                            exact_greedy: want
                        },
                        "mixed {mixed}, {exact:?}, sampled {sampled}"
                    );
                }
            }
        }
    }

    /// AR lanes (HIPF-545): mixed rows drift unless the mode keeps the class
    /// on the one-row decode. `greedy` with sampled lanes keeps greedy rows
    /// exact, but not the seeded sampled rows (HIPF-940).
    #[test]
    fn ar_lanes_report_exact_only_when_every_row_is_one_row() {
        for (mixed, exact, sampled, want, want_greedy) in [
            (false, Off, true, true, true),
            (true, Off, false, false, false),
            (true, Greedy, false, true, true),
            (true, Greedy, true, false, true),
            (true, GreedySeeded, true, true, true),
        ] {
            assert_eq!(
                ack(mixed, false, sampled, exact),
                ExactAck {
                    exact: want,
                    exact_greedy: want_greedy
                },
                "mixed {mixed}, {exact:?}, sampled {sampled}"
            );
        }
    }

    #[test]
    fn a_shared_verify_needs_two_lanes_and_fits_one_forward() {
        assert!(shares_verify(true, Off, 2, 8));
        assert!(shares_verify(true, Off, 16, 64));
        assert!(
            !shares_verify(true, Off, 1, 4),
            "a lone lane runs the singleton window"
        );
        assert!(!shares_verify(true, Off, 17, 68), "past 64 rows");
        assert!(
            !shares_verify(false, Off, 4, 16),
            "no batched rows on this load"
        );
    }
}
