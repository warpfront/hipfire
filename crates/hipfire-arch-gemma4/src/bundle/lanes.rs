// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Gemma 4's lane state on the runtime lane store
//! ([`hipfire_runtime::lane_store`], [`LaneStateFamily`]): one extra KV set
//! per request that decodes beside others, and the kernels of each lane
//! epoch recipe.
//!
//! The lanes' K/V live in one lane-major arena per cache slot
//! ([`LaneBackingPolicy::ArenaCopy`]): lane `i` owns the `max_seq` rows from
//! row `i * max_seq`. That is the layout `KvRoute::Lanes` attends with
//! `lane_capacity == max_seq`, so one forward over the lanes' rows reads the
//! weights once and reads and writes every lane in place
//! ([`EpochRecipe::LaneRows`], [`forward::forward_lane_rows`]). Its rows are
//! not bit-identical to the one-row decode (batched GEMMs and per-row
//! positions in attention). [`EpochRecipe::ExactLaneRows`] runs each row as
//! the one-row decode: the eager decode the legacy loop's captured graph
//! replays byte-identically, with the lane's caches swapped in for the row.
//! These caches are non-owning views, so the resident buffers and their
//! captured graph stay unchanged.
//!
//! A lane is never a conversation record: decoded rows are not reused
//! (`bundle.rs`), so a finished lane is freed.
//!
//! On a load with the EAGLE drafter the lanes run speculative windows: each
//! lane holds a fork of the drafter (shared weights, its own conditioning
//! hidden). Interim until the runtime drives windows (HIPF-939): a window
//! epoch drafts each lane's block on its swapped-in caches, then verifies
//! every lane's block in one forward over the arenas (row `r` belongs to the
//! lane its block came from), and each lane commits its greedy prefix as the
//! singleton does ([`Gemma4Bundle::shared_windows`]). Under
//! `serve.batch_exact` and on loads without batched rows each lane runs the
//! singleton's own `mtp_step`.

use super::mesh_family::device;
use super::{q8_row_bytes, Gemma4Bundle};
use crate::config::Gemma4Config;
use crate::forward;
use crate::gemma4::{Gemma4State, Gemma4Weights};
use crate::mtp::Gemma4Drafter;
use hipfire_config::LaneRowExact;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::{
    EpochHead, EpochRecipe, LaneCapture, LanePick, LaneRows, LaneSlots, LaneTransferError,
    LaneWindow,
};
use hipfire_runtime::multi_gpu::executor::Result;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::{MtpDrafter, Speculator};
use rdna_compute::{DType, Gpu, GpuTensor};

/// One lane's views of the arenas; never freed.
struct LaneKv {
    kv_sliding: KvCache,
    kv_full: KvCache,
}

/// Views of the store's arenas and each lane's drafter fork.
pub(super) struct Gemma4Lanes {
    lanes: Vec<LaneKv>,
    /// Window lanes: each lane's drafter fork; empty on AR lanes.
    drafters: Vec<Gemma4Drafter>,
    /// Window lanes: the post-norm hidden rows of a shared verify,
    /// `[lanes * (K + 1), dim]`.
    verify_hidden: Option<GpuTensor>,
}

impl Gemma4Lanes {
    pub(super) fn free_gpu(self, gpu: &mut Gpu) {
        for drafter in self.drafters {
            drafter.free_gpu(gpu);
        }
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
fn shares_verify(shared: bool, exact: LaneRowExact, lanes: usize, block_rows: usize) -> bool {
    shared && exact == LaneRowExact::Off && lanes >= SHARED_VERIFY_MIN_LANES && block_rows <= 64
}

/// Bind the lane epoch's forward and capture: one shared
/// forward ([`EpochRecipe::LaneRows`]), or each row as the one-row decode on
/// its lane's caches ([`EpochRecipe::ExactLaneRows`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_lane_epoch(
    cfg: &Gemma4Config,
    weights: &Gemma4Weights,
    state: &mut Gemma4State,
    staged: &mut Gemma4Lanes,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
    picks: Option<&mut Vec<u32>>,
) -> Result<()> {
    match rows.recipe {
        EpochRecipe::LaneRows => {
            let [kv_sliding, kv_full] = rows.slots.arenas.as_slice() else {
                return Err("gemma4 requires sliding and full KV arenas".into());
            };
            if rows.slots.lane_capacity != state.max_seq {
                return Err("gemma4 lane capacity differs from the resident KV".into());
            }
            let (head, hidden) = match rows.capture {
                LaneCapture::Head { output, .. } => (Some(output), None),
                LaneCapture::Hidden(hidden) => (None, Some(hidden)),
            };
            forward::forward_lane_rows(
                cfg,
                weights,
                state,
                gpu,
                tokens,
                &forward::LaneRows {
                    kv_sliding,
                    kv_full,
                    positions: rows.positions,
                    active_mask: rows.active_mask,
                    row_lanes: rows.row_slot,
                    head,
                },
                hidden,
                picks,
                None,
            )
        }
        EpochRecipe::ExactLaneRows => {
            let LaneCapture::Head { output, picks } = rows.capture else {
                return Err("gemma4 exact decode requires a one-row head".into());
            };
            if picks.len() != tokens.len() {
                return Err("gemma4 exact decode needs one pick per row".into());
            }
            hipfire_dispatch::pipeline::singleton::run(
                tokens,
                rows.positions,
                rows.row_slot,
                |row, lane, token, position| {
                    let lane = staged
                        .lanes
                        .get_mut(lane)
                        .ok_or_else(|| format!("gemma4 lane {lane} is not staged"))?;
                    step_one(
                        cfg, weights, state, gpu, lane, token, position, &output, row, picks[row],
                    )
                },
            )
        }
    }
}

/// `token` at `position` of `lane` as its own one-row decode (whole-step),
/// with the lane's caches swapped into the resident state for the step.
/// Only the requested output goes to row `row` of `head`.
#[allow(clippy::too_many_arguments)]
fn step_one(
    cfg: &Gemma4Config,
    weights: &Gemma4Weights,
    state: &mut Gemma4State,
    gpu: &mut Gpu,
    lane: &mut LaneKv,
    token: u32,
    position: usize,
    head: &EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    let resident = state.n_tokens;
    std::mem::swap(&mut state.kv_sliding, &mut lane.kv_sliding);
    std::mem::swap(&mut state.kv_full, &mut lane.kv_full);
    let vocab = cfg.vocab_size;
    let out = forward::decode_step_device(cfg, weights, state, gpu, token, position as u32)
        .and_then(|()| {
            if pick == LanePick::Top1 {
                let top1 = head.top1.ok_or("gemma4 exact row has no argmax buffer")?;
                gpu.argmax_f32_batched(&state.logits, &top1.try_sub_offset(row, 1)?, vocab, 1)
                    .map_err(|e| format!("gemma4 lane argmax: {e:?}"))?;
            } else {
                let logits = head.logits.try_sub_offset(row * vocab, vocab)?;
                gpu.memcpy_dtod_auto(&logits.buf, &state.logits.buf, vocab * 4)
                    .map_err(|e| format!("gemma4 lane logits: {e:?}"))?;
            }
            Ok(())
        });
    std::mem::swap(&mut state.kv_sliding, &mut lane.kv_sliding);
    std::mem::swap(&mut state.kv_full, &mut lane.kv_full);
    state.n_tokens = resident;
    out
}

impl LaneStateFamily for Gemma4Bundle {
    fn lane_slots(&self, gpu: &mut Gpu, n: usize) -> Result<LaneSlots> {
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
        Ok(LaneSlots {
            arenas: vec![arena_sliding, arena_full],
            lane_capacity: sliding.max_seq,
        })
    }

    /// Lanes shaped like the resident caches in lane-major arenas, with a
    /// fork of the load's EAGLE `drafter` each. Q8 caches only (a park
    /// copies Q8 rows).
    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        slots: &LaneSlots,
        _exact: LaneRowExact,
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<LaneAlloc> {
        let drafter = match drafter {
            None => None,
            Some(spec) => Some(
                spec.drafter_any_mut()
                    .and_then(|any| any.downcast_mut::<Gemma4Drafter>())
                    .ok_or("gemma4 window lanes take the Gemma 4 EAGLE drafter")?,
            ),
        };
        let (sliding, full) = (&self.state.kv_sliding, &self.state.kv_full);
        let [arena_sliding, arena_full] = slots.arenas.as_slice() else {
            return Err("gemma4 requires sliding and full KV arenas".into());
        };
        // The lane attention sizes its LDS by one lane's rows.
        let head_dim = sliding.head_dim.max(full.head_dim);
        let lds_ok =
            gpu.attention_q8_0_kv_independent_max_lane_capacity(head_dim) >= sliding.max_seq;
        // halo 26B-A4B: 2 rows 36.6 ms vs 2 x 20.1 ms one-row (HIPF-545).
        let shared = self.prefill_rows > 1 && (2..=64).contains(&n) && lds_ok;
        let verify_hidden = match drafter.as_deref() {
            Some(drafter) if shared => {
                let rows = n * (drafter.k() + 1);
                Some(
                    gpu.zeros(&[rows * self.config.dim], DType::F32)
                        .map_err(|error| format!("gemma4 lane verify hidden: {error:?}"))?,
                )
            }
            _ => None,
        };
        let mut staged = Gemma4Lanes {
            lanes: Vec::with_capacity(n),
            drafters: Vec::new(),
            verify_hidden,
        };
        for i in 0..n {
            let lane = lane_view(gpu, arena_sliding, sliding, i).and_then(|kv_sliding| {
                let lane = LaneKv {
                    kv_sliding,
                    kv_full: lane_view(gpu, arena_full, full, i)?,
                };
                let fork = drafter.as_deref().map(|d| d.fork(gpu)).transpose()?;
                Ok((lane, fork))
            });
            match lane {
                Ok((lane, fork)) => {
                    staged.lanes.push(lane);
                    staged.drafters.extend(fork);
                }
                Err(error) => {
                    staged.free_gpu(gpu);
                    return Err(error);
                }
            }
        }
        self.lanes = Some(staged);
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::ArenaCopy,
            shared,
            windows: drafter.is_some(),
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(staged) = self.lanes.take() {
            staged.free_gpu(gpu);
        }
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.lane_store.as_ref()
    }

    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.lane_store
    }

    /// The first `position` KV rows (and a window lane's cached seed row)
    /// are copied, and a window lane's drafter fork adopts `drafter`'s
    /// window state. The prompt's pool snapshots publish now (as on a client
    /// cancel), and the resident state resets.
    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        position: usize,
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let staged = self.lanes.as_mut().ok_or("no gemma4 engine lanes staged")?;
        let from = match drafter {
            None => None,
            Some(spec) => Some(
                spec.drafter_any_mut()
                    .and_then(|any| any.downcast_mut::<Gemma4Drafter>())
                    .ok_or("a gemma4 window lane takes the Gemma 4 EAGLE drafter")?,
            ),
        };
        let rows = position
            + from
                .as_deref()
                .map_or(0, |d| usize::from(d.seed_row_cached()));
        let kv = &staged.lanes[lane];
        copy_rows(gpu, &kv.kv_sliding, &self.state.kv_sliding, rows)?;
        copy_rows(gpu, &kv.kv_full, &self.state.kv_full, rows)?;
        if let Some(from) = from {
            staged
                .drafters
                .get_mut(lane)
                .ok_or("these gemma4 lanes run no speculative windows")?
                .adopt_window(gpu, from)?;
        }
        if let Some(session) = self.session.as_mut() {
            session.publish_captures();
            session.forget_live();
        }
        self.state.reset();
        Ok(())
    }

    fn step_lane_windows(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        let gpu = device(gpus)?;
        let mut staged = self.lanes.take().ok_or("no gemma4 engine lanes staged")?;
        let mut store = match self.lane_store.take() {
            Some(store) => store,
            None => {
                self.lanes = Some(staged);
                return Err("no gemma4 engine lanes staged".into());
            }
        };
        let windows = self.lane_windows(gpu, &mut staged, &mut store, rows);
        self.lanes = Some(staged);
        self.lane_store = Some(store);
        windows
    }
}

impl Gemma4Bundle {
    /// [`LaneStateFamily::step_lane_windows`] with the lanes taken out of the
    /// bundle, which each window borrows as its target.
    fn lane_windows(
        &mut self,
        gpu: &mut Gpu,
        staged: &mut Gemma4Lanes,
        store: &mut LaneStore,
        rows: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        // Every fork drafts the load's K; the shared forward takes 64 rows.
        let fork_k = staged.drafters.first().map_or(0, |d| d.k());
        let block_rows: usize = rows.iter().map(|&(_, drafts)| drafts.min(fork_k) + 1).sum();
        if shares_verify(store.shared(), store.exact(), rows.len(), block_rows) {
            return self.shared_windows(gpu, staged, store, rows);
        }
        let resident = self.state.n_tokens;
        let eos = self.eos_tok;
        let mut windows = Vec::with_capacity(rows.len());
        for &(tag, drafts) in rows {
            let index = store.lane_of(tag)?;
            let (lane, drafter) = lane_and_fork(staged, index)?;
            // The singleton's draft count: `MtpSpeculator::step` clamps it
            // to the drafter's K the same way.
            let k = drafts.min(drafter.k());
            let at = store.position(index);
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = at;
            let window = drafter.mtp_step(gpu, self, at, store.seed(index), &[], k, eos, None);
            let advanced = self.state.n_tokens;
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = resident;
            let window = window?;
            let seed = *window
                .committed
                .last()
                .ok_or("a gemma4 lane window committed no token")?;
            store.advance(index, advanced - at, seed);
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
        store: &mut LaneStore,
        rows: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        let resident = self.state.n_tokens;
        let mut blocks = Vec::with_capacity(rows.len());
        for &(tag, drafts) in rows {
            let index = store.lane_of(tag)?;
            let (lane, drafter) = lane_and_fork(staged, index)?;
            let k = drafts.min(drafter.k());
            let at = store.position(index);
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = at;
            let block = drafter.draft_block(gpu, self, at, store.seed(index), k);
            std::mem::swap(&mut self.state.kv_sliding, &mut lane.kv_sliding);
            std::mem::swap(&mut self.state.kv_full, &mut lane.kv_full);
            self.state.n_tokens = resident;
            blocks.push((index, block?));
        }
        let (mut tokens, mut positions, mut row_lanes) = (Vec::new(), Vec::new(), Vec::new());
        for (index, block) in &blocks {
            let at = store.position(*index);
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
        run_lane_epoch(
            &self.config,
            &self.weights,
            &mut self.state,
            staged,
            gpu,
            &tokens,
            &LaneRows {
                recipe: EpochRecipe::LaneRows,
                slots: store.slots(),
                capture: LaneCapture::Hidden(&hidden),
                positions: &positions,
                active_mask: u64::MAX >> (64 - n),
                row_slot: Some(&row_lanes),
            },
            Some(&mut picks),
        )?;
        let eos = self.eos_tok;
        let mut windows = Vec::with_capacity(blocks.len());
        let mut row = 0;
        for (index, block) in blocks {
            let drafter = staged
                .drafters
                .get_mut(index)
                .ok_or("these gemma4 lanes run no speculative windows")?;
            let rows = row..row + block.len();
            let block_hidden = hidden.sub_offset(row * dim, block.len() * dim);
            let window =
                drafter.commit_greedy(gpu, &block, &picks[rows], &block_hidden, dim, eos)?;
            row += block.len();
            let seed = *window
                .committed
                .last()
                .ok_or("a gemma4 lane window committed no token")?;
            store.advance(index, window.committed.len(), seed);
            windows.push(LaneWindow {
                committed: window.committed,
                ar: false,
                accepted: window.accepted,
            });
        }
        Ok(windows)
    }
}

/// Lane `index`'s caches and drafter fork.
fn lane_and_fork(
    staged: &mut Gemma4Lanes,
    index: usize,
) -> Result<(&mut LaneKv, &mut Gemma4Drafter)> {
    let drafter = staged
        .drafters
        .get_mut(index)
        .ok_or("these gemma4 lanes run no speculative windows")?;
    Ok((&mut staged.lanes[index], drafter))
}

#[cfg(feature = "lab")]
impl Gemma4Bundle {
    /// Lane `tag`'s committed K/V rows, every slot in order (sliding K, V,
    /// then full K, V), for parity probes (`examples/lane_parity_gemma4.rs`).
    pub fn lab_lane_kv_bytes(&self, gpu: &mut Gpu, tag: u64) -> Result<Vec<u8>> {
        let store = self
            .lane_store
            .as_ref()
            .ok_or("no gemma4 engine lanes staged")?;
        let lane = store.lane_of(tag)?;
        let staged = self.lanes.as_ref().ok_or("no gemma4 engine lanes staged")?;
        let kv = &staged.lanes[lane];
        lab_kv_rows(gpu, &[&kv.kv_sliding, &kv.kv_full], store.position(lane))
    }
}

/// The first `rows` rows of every K/V slot of `caches`, in order.
#[cfg(feature = "lab")]
fn lab_kv_rows(gpu: &mut Gpu, caches: &[&KvCache], rows: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for kv in caches {
        let bytes = rows * q8_row_bytes(kv);
        for t in kv.k_gpu.iter().chain(&kv.v_gpu) {
            let mut slot = gpu
                .download_raw_bytes(&t.try_sub_offset(0, bytes.div_ceil(4))?)
                .map_err(|e| format!("gemma4 lane KV readback: {e:?}"))?;
            slot.truncate(bytes);
            out.extend(slot);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::shares_verify;
    use hipfire_config::LaneRowExact::{self, Greedy, GreedySeeded, Off};
    use hipfire_runtime::batch_exact::ExactAck;
    use hipfire_runtime::lane_store::lane_rows_exact;

    const MODES: [LaneRowExact; 3] = [Off, Greedy, GreedySeeded];

    fn ack(mixed: bool, windows: bool, sampled: bool, mode: LaneRowExact) -> ExactAck {
        lane_rows_exact(mixed, windows, sampled, mode, 64)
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
