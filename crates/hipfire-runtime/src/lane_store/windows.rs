// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use super::{one_owner, ArHead, LaneStateFamily, LaneStore};
use crate::mesh_family::{EpochHead, EpochRecipe, LaneCapture, LanePick, LaneRows, LaneWindow};
use crate::multi_gpu::executor::Result;
use crate::multi_gpu::Gpus;
use crate::spec::{accept_greedy_prefix, SpecTarget, Speculator};
use crate::spec_eagle::{draft_lanes, EagleDrafter, EagleLane};
use hipfire_config::LaneRowExact;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Picks alone take the one-row head. Hidden rows need the batched verify head.
/// `Own`: the family keeps the verify outputs in the drafters' state and
/// accepts each window itself ([`LaneStateFamily::accept_window`]).
pub enum WindowCapture {
    Picks,
    Hidden { dim: usize },
    Own,
}

impl WindowCapture {
    // The store's head has a 64-row mask. A family-owned head has its own bounds.
    fn fits_exact_epoch(&self, rows: usize) -> bool {
        matches!(self, Self::Own) || rows <= 64
    }
}

/// One request's draft state. The target owns KV; the store owns positions.
pub trait LaneDrafter: Send {
    /// Take `from`'s window state: the resident request committed `position`
    /// rows (its prompt and every `emitted` token but the last, its seed).
    fn park(
        &mut self,
        gpu: &mut Gpu,
        from: &mut dyn Speculator,
        emitted: &[u32],
        position: usize,
    ) -> Result<()>;
    /// Whether [`Self::park`] takes a request of `config`; checked before the
    /// request leaves its resident state.
    fn takes(&self, _config: &crate::spec::SpecRequestConfig) -> bool {
        true
    }
    fn unpark(&mut self, gpu: &mut Gpu, to: &mut dyn Speculator) -> Result<()>;
    fn cached_seed(&self) -> bool {
        false
    }
    fn capture(&self) -> WindowCapture;
    fn max_drafts(&self) -> usize;
    /// The concrete drafter, for the family hooks of [`WindowCapture::Own`].
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }
    /// Discard predictions beyond the cursor and install the unrun template token.
    fn replace_seed(&mut self, _position: usize, _token: u32) -> Result<()> {
        Err("this drafter cannot resume a corrected window".into())
    }
    /// Return `[seed, drafts..]` without a target forward.
    fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<Vec<u32>>;
    /// Use the singleton's verify, never a one-lane mapped forward.
    fn singleton(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<LaneWindow>;
    fn commit(
        &mut self,
        gpu: &mut Gpu,
        committed: &[u32],
        block_len: usize,
        hidden: Option<&GpuTensor>,
    ) -> Result<()>;
    fn free(self: Box<Self>, _gpu: &mut Gpu) {}
    /// The EAGLE drafter behind this lane, for one draft round over all
    /// lanes ([`draft_lanes`]).
    fn eagle(&self) -> Option<&EagleDrafter> {
        None
    }
    /// Whether this lane drafter can seed directly from a cold prompt in joint
    /// lane prefill without touching the resident drafter.
    fn supports_joint_prefill(&self) -> bool {
        false
    }
    /// Seed this lane drafter directly from `prompt` and its initial `seed`
    /// token after a joint cold prefill.
    fn seed_prompt(&mut self, _prompt: &[u32], _seed: u32) -> Result<()> {
        Err("drafter does not support joint prefill".into())
    }
}

/// HIPF-700: two four-row windows cost 71.7 ms together vs 92.5 ms apart.
/// The active mask holds at most 64 verify rows.
pub fn shares_verify(shared: bool, exact: LaneRowExact, lanes: usize, block_rows: usize) -> bool {
    shared && exact == LaneRowExact::Off && lanes >= 2 && block_rows <= 64
}

enum Output {
    Hidden { rows: GpuTensor, dim: usize },
    Picks(ArHead),
}

#[derive(Clone)]
pub(super) struct LastWindow {
    start_pos: usize,
    block: Vec<u32>,
    committed: Vec<u32>,
    row0: usize,
    shared: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum TrimAction {
    Shared {
        lane: usize,
        row0: usize,
        block_len: usize,
        kept: usize,
    },
    Singleton {
        lane: usize,
        start_pos: usize,
        kept_block: Vec<u32>,
    },
}

pub(super) struct WindowPool {
    pub(super) drafters: Vec<Box<dyn LaneDrafter>>,
    last_windows: Vec<Option<LastWindow>>,
    output: Option<Output>,
    /// [`LaneStateFamily::exact_window_verify`].
    pub(super) exact: bool,
}

impl WindowPool {
    pub(super) fn clear_last(&mut self, slot: usize) {
        if let Some(entry) = self.last_windows.get_mut(slot) {
            *entry = None;
        }
    }

    pub(super) fn supports_joint_prefill(&self) -> bool {
        !self.drafters.is_empty() && self.drafters.iter().all(|d| d.supports_joint_prefill())
    }

    pub(super) fn new(
        family: &impl LaneStateFamily,
        gpu: &mut Gpu,
        spec: &mut dyn Speculator,
        n: usize,
        shared: bool,
        vocab: usize,
    ) -> Result<Self> {
        let mut pool = Self {
            drafters: Vec::with_capacity(n),
            last_windows: vec![None; n],
            output: None,
            exact: family.exact_window_verify(),
        };
        for _ in 0..n {
            let fork: Result<Box<dyn LaneDrafter>> =
                if let Some(ngram) = crate::spec_ngram::fork_lane(spec) {
                    Ok(Box::new(ngram))
                } else if let Some(fork) = spec.fork_lane(gpu) {
                    fork
                } else {
                    crate::spec_eagle::eagle(spec)
                        .map_err(|_| "window lanes require a forkable drafter".to_string())
                        .and_then(|eagle| eagle.fork(gpu))
                        .map(|fork| Box::new(fork) as Box<dyn LaneDrafter>)
                };
            match fork {
                Ok(fork) => pool.drafters.push(fork),
                Err(error) => {
                    pool.free(gpu);
                    return Err(error);
                }
            }
        }
        if pool.exact || (shared && n >= 2) {
            let first = pool.drafters.first().ok_or("no window lanes")?;
            let count = n
                .saturating_mul(first.max_drafts().saturating_add(1))
                .min(64);
            let output = match first.capture() {
                WindowCapture::Hidden { dim } => gpu
                    .zeros(&[count * dim], DType::F32)
                    .map(|rows| Some(Output::Hidden { rows, dim })),
                WindowCapture::Picks => {
                    gpu.alloc_tensor(&[count * vocab], DType::F32)
                        .and_then(|logits| match gpu.alloc_tensor(&[count], DType::F32) {
                            Ok(top1) => Ok(Some(Output::Picks(ArHead { logits, top1 }))),
                            Err(error) => {
                                let _ = gpu.free_tensor(logits);
                                Err(error)
                            }
                        })
                }
                WindowCapture::Own => Ok(None),
            };
            match output {
                Ok(output) => pool.output = output,
                Err(error) => {
                    pool.free(gpu);
                    return Err(format!("lane verify capture: {error:?}"));
                }
            }
        }
        Ok(pool)
    }

    pub(super) fn free(self, gpu: &mut Gpu) {
        for drafter in self.drafters {
            drafter.free(gpu);
        }
        match self.output {
            Some(Output::Hidden { rows, .. }) => {
                let _ = gpu.free_tensor(rows);
            }
            Some(Output::Picks(head)) => {
                let _ = gpu.free_tensor(head.logits);
                let _ = gpu.free_tensor(head.top1);
            }
            None => {}
        }
    }
}

impl LaneStore {
    pub(super) fn step_windows(
        &mut self,
        family: &mut impl LaneStateFamily,
        gpus: &mut Gpus,
        requests: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        let mut pool = self.windows.take().ok_or("these lanes run no windows")?;
        let result =
            one_owner(gpus).and_then(|gpu| self.window_epoch(family, gpu, &mut pool, requests));
        self.windows = Some(pool);
        result
    }

    fn window_epoch(
        &mut self,
        family: &mut impl LaneStateFamily,
        gpu: &mut Gpu,
        pool: &mut WindowPool,
        requests: &[(u64, usize)],
    ) -> Result<Vec<LaneWindow>> {
        let mut count = 0;
        let mut blocks = Vec::with_capacity(requests.len());
        // Each lane's draft budget: a window commits at most `k + 1` tokens.
        let mut budgets = Vec::with_capacity(requests.len());
        for &(tag, drafts) in requests {
            let lane = self.lane_of(tag)?;
            let k = drafts.min(pool.drafters[lane].max_drafts());
            count += k + 1;
            blocks.push((lane, k));
            budgets.push(k);
        }
        let shared = if pool.exact {
            pool.drafters[0].capture().fits_exact_epoch(count)
        } else {
            shares_verify(self.shared(), self.exact(), blocks.len(), count)
        };
        let resident = family.resident_position();
        let mut windows = Vec::with_capacity(blocks.len());
        let capacity = if shared { count } else { 0 };
        let mut tokens = Vec::with_capacity(capacity);
        let mut positions = Vec::with_capacity(capacity);
        let mut slots = Vec::with_capacity(capacity);
        let mut target_eos = None;
        let mut drafted = None;
        if shared {
            if let Some((blocks, eos)) = self.draft_all(family, gpu, pool, &blocks)? {
                target_eos = Some(eos);
                drafted = Some(blocks.into_iter());
            }
        }
        for (lane, size) in &mut blocks {
            let index = *lane;
            let state = self.lanes[index];
            let block = if let Some(drafted) = drafted.as_mut() {
                drafted.next().ok_or("missing lane draft")?
            } else {
                let drafter = &mut pool.drafters[index];
                if !shared {
                    family.prepare_window_lane(gpu, index)?;
                    let target = family.swap_window_lane(index, state.position);
                    let result = drafter.singleton(gpu, target, state.position, state.seed, *size);
                    family.swap_window_lane(index, resident);
                    let finish = family.finish_window_lane(gpu, index);
                    let window = result?;
                    finish?;
                    self.commit_singleton_window(pool, index, &window)?;
                    windows.push(window);
                    continue;
                }
                let target = family.swap_window_lane(index, state.position);
                if target_eos.is_none() && matches!(drafter.capture(), WindowCapture::Hidden { .. })
                {
                    target_eos = Some(target.eos_token());
                }
                let result = drafter.draft(gpu, target, state.position, state.seed, *size);
                family.swap_window_lane(index, resident);
                result?
            };
            // An own-capture drafter may verify more rows than it may accept
            // (a DFlash window verifies two rows at least).
            let own_block = matches!(pool.drafters[index].capture(), WindowCapture::Own);
            if block.first() != Some(&state.seed) || (!own_block && block.len() > *size + 1) {
                return Err("invalid lane verify block".into());
            }
            *size = block.len();
            tokens.extend(block);
            positions.extend(state.position..state.position + *size);
            slots.extend(std::iter::repeat_n(index, *size));
        }
        if !shared {
            return Ok(windows);
        }
        let n = tokens.len();
        let own = matches!(
            blocks
                .first()
                .map(|&(lane, _)| pool.drafters[lane].capture()),
            Some(WindowCapture::Own)
        );
        let output = if own {
            None
        } else {
            Some(pool.output.as_ref().ok_or("missing lane verify capture")?)
        };
        let hidden;
        let capture = match output {
            None => LaneCapture::Own,
            Some(Output::Hidden { rows, dim, .. }) => {
                hidden = rows.try_sub_offset(0, n * dim)?;
                LaneCapture::Hidden(&hidden)
            }
            Some(Output::Picks(head)) => LaneCapture::Head {
                output: EpochHead {
                    logits: &head.logits,
                    top1: Some(&head.top1),
                },
                picks: &[LanePick::Top1; 64][..n],
            },
        };
        let mut picks = Vec::with_capacity(n);
        {
            // Each lane's drafter in row order (lanes are distinct).
            let mut by_lane: Vec<Option<&mut Box<dyn LaneDrafter>>> =
                pool.drafters.iter_mut().map(Some).collect();
            let mut drafters: Vec<&mut dyn LaneDrafter> = Vec::with_capacity(blocks.len());
            for &(lane, _) in &blocks {
                let drafter = by_lane[lane]
                    .take()
                    .ok_or("a lane appears twice in a window")?;
                drafters.push(&mut **drafter);
            }
            family.verify_window_lanes(
                gpu,
                &tokens,
                &LaneRows {
                    recipe: EpochRecipe::LaneRows,
                    slots: self.slots(),
                    capture,
                    positions: &positions,
                    row_slot: Some(&slots),
                    active_mask: u64::MAX >> 64usize.saturating_sub(n).min(63),
                },
                &mut picks,
                &mut drafters,
            )?;
        }
        if let Some(Output::Picks(head)) = output {
            let bytes = gpu
                .download_raw_bytes(&head.top1.try_sub_offset(0, n)?)
                .map_err(|error| format!("lane verify argmax: {error:?}"))?;
            picks.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes),
            );
        }
        if own {
            let mut start = 0;
            for (&(lane, len), &k) in blocks.iter().zip(&budgets) {
                let end = start + len;
                let accept = family.accept_window(
                    gpu,
                    lane,
                    &mut *pool.drafters[lane],
                    &tokens[start..end],
                )?;
                if accept.committed.is_empty() || accept.committed.len() > k + 1 {
                    return Err(format!(
                        "lane {lane} committed {} tokens on a {k}-draft window",
                        accept.committed.len()
                    ));
                }
                self.commit(lane, &accept.committed)?;
                windows.push(LaneWindow {
                    committed: accept.committed,
                    accepted: accept.accepted,
                    ar: false,
                });
                start = end;
            }
            return Ok(windows);
        }
        let output = output.ok_or("missing lane verify capture")?;
        if picks.len() != n {
            return Err("lane verify needs one pick per row".into());
        }
        let (kept, shared_windows) = self.commit_shared_windows(
            &mut pool.drafters,
            &mut pool.last_windows,
            &blocks,
            &tokens,
            &picks,
            target_eos,
            |drafter, committed, start, len| {
                let hidden = match output {
                    Output::Hidden { rows, dim } => {
                        Some(rows.try_sub_offset(start * dim, len * dim)?)
                    }
                    Output::Picks(_) => None,
                };
                drafter.commit(gpu, committed, len, hidden.as_ref())
            },
        )?;
        windows.extend(shared_windows);
        family.commit_verify_lanes(gpu, &kept)?;
        Ok(windows)
    }

    fn commit_singleton_window(
        &mut self,
        pool: &mut WindowPool,
        index: usize,
        window: &LaneWindow,
    ) -> Result<()> {
        let state = self.lanes[index];
        let mut ran_block = Vec::with_capacity(window.committed.len());
        ran_block.push(state.seed);
        if window.committed.len() > 1 {
            ran_block.extend_from_slice(&window.committed[..window.committed.len() - 1]);
        }
        pool.last_windows[index] = Some(LastWindow {
            start_pos: state.position,
            block: ran_block,
            committed: window.committed.clone(),
            row0: 0,
            shared: false,
        });
        self.commit(index, &window.committed)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn commit_shared_windows(
        &mut self,
        drafters: &mut [Box<dyn LaneDrafter>],
        last_windows: &mut [Option<LastWindow>],
        blocks: &[(usize, usize)],
        tokens: &[u32],
        picks: &[u32],
        target_eos: Option<u32>,
        mut on_commit: impl FnMut(&mut dyn LaneDrafter, &[u32], usize, usize) -> Result<()>,
    ) -> Result<(Vec<(usize, usize, usize, usize)>, Vec<LaneWindow>)> {
        let mut start = 0;
        let mut kept = Vec::with_capacity(blocks.len());
        let mut windows = Vec::with_capacity(blocks.len());
        for &(lane, len) in blocks {
            let end = start + len;
            let start_pos = self.lanes[lane].position;
            let accept =
                self.accept_block(lane, &tokens[start..end], &picks[start..end], target_eos)?;
            let keep = accept.committed.len();
            last_windows[lane] = Some(LastWindow {
                start_pos,
                block: tokens[start..end].to_vec(),
                committed: accept.committed.clone(),
                row0: start,
                shared: true,
            });
            on_commit(&mut *drafters[lane], &accept.committed, start, len)?;
            kept.push((lane, start, len, keep));
            windows.push(LaneWindow {
                committed: accept.committed,
                accepted: accept.accepted,
                ar: false,
            });
            start = end;
        }
        Ok((kept, windows))
    }

    pub(super) fn trim_window(
        &mut self,
        family: &mut impl LaneStateFamily,
        gpus: &mut Gpus,
        tag: u64,
        kept: usize,
    ) -> Result<()> {
        let Some(action) = self.plan_trim_window(tag, kept)? else {
            return Ok(());
        };
        let gpu = one_owner(gpus)?;
        match action {
            TrimAction::Shared {
                lane,
                row0,
                block_len,
                kept,
            } => family.commit_verify_lanes(gpu, &[(lane, row0, block_len, kept)]),
            TrimAction::Singleton {
                lane,
                start_pos,
                kept_block,
            } => family.trim_singleton_window_lane(gpu, lane, start_pos, &kept_block),
        }
    }

    fn plan_trim_window(&mut self, tag: u64, kept: usize) -> Result<Option<TrimAction>> {
        let lane = self.lane_of(tag)?;
        let Some(pool) = self.windows.as_mut() else {
            return Ok(None);
        };
        let Some(last) = pool.last_windows[lane].take() else {
            return Ok(None);
        };
        if kept == 0 || kept >= last.committed.len() {
            return Err(format!(
                "lane {tag} trim_window kept={kept} outside 1..{}",
                last.committed.len()
            ));
        }
        self.lanes[lane].position = last.start_pos + kept;
        self.lanes[lane].seed = last.committed[kept - 1];
        if last.shared {
            Ok(Some(TrimAction::Shared {
                lane,
                row0: last.row0,
                block_len: last.block.len(),
                kept,
            }))
        } else {
            Ok(Some(TrimAction::Singleton {
                lane,
                start_pos: last.start_pos,
                kept_block: last.block[..kept].to_vec(),
            }))
        }
    }

    /// One draft round of every lane's block, when all lanes run EAGLE forks
    /// and the family binds the round over its lanes (K4). Returns the
    /// blocks in `blocks` order and the target's EOS. `None` drafts each
    /// lane in turn on its swapped-in caches.
    fn draft_all(
        &self,
        family: &mut impl LaneStateFamily,
        gpu: &mut Gpu,
        pool: &WindowPool,
        blocks: &[(usize, usize)],
    ) -> Result<Option<(Vec<Vec<u32>>, u32)>> {
        let mut lanes = Vec::with_capacity(blocks.len());
        for &(lane, k) in blocks {
            let Some(drafter) = pool.drafters[lane].eagle() else {
                return Ok(None);
            };
            let state = self.lanes[lane];
            lanes.push(EagleLane {
                drafter,
                lane,
                position: state.position,
                seed: state.seed,
                k,
            });
        }
        let Some(target) = family.window_target() else {
            return Ok(None);
        };
        let eos = target.eos_token();
        Ok(Some((draft_lanes(gpu, target, self.slots(), &lanes)?, eos)))
    }

    fn accept_block(
        &mut self,
        lane: usize,
        block: &[u32],
        picks: &[u32],
        eos: Option<u32>,
    ) -> Result<crate::spec::GreedyAccept> {
        let accept = accept_greedy_prefix(&block[1..], picks, eos);
        self.commit(lane, &accept.committed)?;
        Ok(accept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_store::{Lane, LaneAlloc, LaneBackingPolicy, LaneSlots};

    #[test]
    fn exact_verify_respects_the_store_head_limit_only() {
        assert!(WindowCapture::Picks.fits_exact_epoch(64));
        assert!(!WindowCapture::Picks.fits_exact_epoch(65));
        assert!(!WindowCapture::Hidden { dim: 128 }.fits_exact_epoch(65));
        assert!(WindowCapture::Own.fits_exact_epoch(65));
    }

    #[test]
    fn rejection_and_eos_keep_the_last_emission_pending_on_its_own_lane() {
        let mut store = LaneStore {
            lanes: vec![
                Lane {
                    tag: Some(11),
                    position: 15,
                    seed: 3,
                    mark: 0,
                },
                Lane {
                    tag: Some(22),
                    position: 31,
                    seed: 4,
                    mark: 0,
                },
            ],
            alloc: LaneAlloc {
                policy: LaneBackingPolicy::ArenaCopy,
                shared: true,
            },
            slots: LaneSlots {
                arenas: Vec::new(),
                lane_capacity: 64,
            },
            sampled: false,
            exact: LaneRowExact::Off,
            vocab: Some(16),
            head: None,
            windows: None,
        };
        let rejected = store.accept_block(1, &[4, 5, 6], &[5, 7, 8], None).unwrap();
        let stopped = store
            .accept_block(0, &[3, 9, 6], &[9, 6, 8], Some(9))
            .unwrap();
        assert_eq!((rejected.committed, rejected.accepted), (vec![5, 7], 1));
        assert_eq!((stopped.committed, stopped.accepted), (vec![9], 1));
        assert_eq!((store.position(1), store.lanes[1].seed), (33, 7));
        assert_eq!((store.position(0), store.lanes[0].seed), (16, 9));
    }

    #[test]
    fn trim_window_rewinds_position_seed_and_returns_exact_rollback_action() {
        let mut store = LaneStore {
            lanes: vec![
                Lane {
                    tag: Some(11),
                    position: 14,
                    seed: 103,
                    mark: 0,
                },
                Lane {
                    tag: Some(22),
                    position: 23,
                    seed: 202,
                    mark: 0,
                },
            ],
            alloc: LaneAlloc {
                policy: LaneBackingPolicy::ArenaCopy,
                shared: true,
            },
            slots: LaneSlots {
                arenas: Vec::new(),
                lane_capacity: 64,
            },
            sampled: false,
            exact: LaneRowExact::Off,
            vocab: Some(16),
            head: None,
            windows: Some(WindowPool {
                drafters: Vec::new(),
                last_windows: vec![
                    Some(LastWindow {
                        start_pos: 10,
                        block: vec![99, 100, 101, 102],
                        committed: vec![100, 101, 102, 103],
                        row0: 4,
                        shared: true,
                    }),
                    Some(LastWindow {
                        start_pos: 20,
                        block: vec![199, 200, 201],
                        committed: vec![200, 201, 202],
                        row0: 0,
                        shared: false,
                    }),
                ],
                output: None,
                exact: false,
            }),
        };

        // Out-of-range kept=0 or kept>=committed.len() must fail closed.
        let mut bad = store.lanes.clone();
        assert!(store.plan_trim_window(11, 0).is_err());
        assert_eq!(store.lanes[0].position, bad[0].position);
        // Re-seed last_windows[0] because take() consumed it on the error check.
        store.windows.as_mut().unwrap().last_windows[0] = Some(LastWindow {
            start_pos: 10,
            block: vec![99, 100, 101, 102],
            committed: vec![100, 101, 102, 103],
            row0: 4,
            shared: true,
        });
        assert!(store.plan_trim_window(11, 4).is_err());
        store.windows.as_mut().unwrap().last_windows[0] = Some(LastWindow {
            start_pos: 10,
            block: vec![99, 100, 101, 102],
            committed: vec![100, 101, 102, 103],
            row0: 4,
            shared: true,
        });
        bad[0].position = 12;

        // Shared lane stopped on token 2 of 4: keep 2 rows from row0=4.
        let action = store
            .plan_trim_window(11, 2)
            .expect("shared trim succeeds")
            .expect("shared trim produces rollback action");
        assert_eq!(
            action,
            TrimAction::Shared {
                lane: 0,
                row0: 4,
                block_len: 4,
                kept: 2,
            }
        );
        assert_eq!(store.lanes[0].position, bad[0].position);
        assert_eq!(store.lanes[0].seed, 101);
        assert_eq!(store.plan_trim_window(11, 1).unwrap(), None);

        // Singleton lane stopped on token 1 of 3: keep block[..1] from start_pos=20.
        let single = store
            .plan_trim_window(22, 1)
            .expect("singleton trim succeeds")
            .expect("singleton trim produces replay action");
        assert_eq!(
            single,
            TrimAction::Singleton {
                lane: 1,
                start_pos: 20,
                kept_block: vec![199],
            }
        );
        assert_eq!(store.lanes[1].position, 21);
        assert_eq!(store.lanes[1].seed, 200);
    }

    /// A `LaneDrafter` for `$name` whose window hooks never run; `$extra`
    /// holds its overrides.
    macro_rules! stub_drafter {
        ($name:ident { $($extra:tt)* }) => {
            impl LaneDrafter for $name {
                $($extra)*
                fn park(
                    &mut self,
                    _: &mut Gpu,
                    _: &mut dyn Speculator,
                    _: &[u32],
                    _: usize,
                ) -> Result<()> {
                    unreachable!()
                }
                fn unpark(&mut self, _: &mut Gpu, _: &mut dyn Speculator) -> Result<()> {
                    unreachable!()
                }
                fn capture(&self) -> WindowCapture {
                    WindowCapture::Picks
                }
                fn max_drafts(&self) -> usize {
                    4
                }
                fn draft(
                    &mut self,
                    _: &mut Gpu,
                    _: &mut dyn SpecTarget,
                    _: usize,
                    _: u32,
                    _: usize,
                ) -> Result<Vec<u32>> {
                    unreachable!()
                }
                fn singleton(
                    &mut self,
                    _: &mut Gpu,
                    _: &mut dyn SpecTarget,
                    _: usize,
                    _: u32,
                    _: usize,
                ) -> Result<LaneWindow> {
                    unreachable!()
                }
                fn commit(
                    &mut self,
                    _: &mut Gpu,
                    _: &[u32],
                    _: usize,
                    _: Option<&GpuTensor>,
                ) -> Result<()> {
                    Ok(())
                }
            }
        };
    }

    /// Keeps the default [`LaneDrafter::takes`].
    struct StubDrafter;
    stub_drafter!(StubDrafter {});

    /// Takes a request iff its field is true.
    struct TakesDrafter(bool);
    stub_drafter!(TakesDrafter {
        fn takes(&self, _: &crate::spec::SpecRequestConfig) -> bool {
            self.0
        }
    });

    #[test]
    fn window_epoch_recording_feeds_exact_singleton_and_shared_trims() {
        // 1. Singleton recording: ran_block must start with pre-window seed and pre-window start_pos.
        let mut store = LaneStore {
            lanes: vec![
                Lane {
                    tag: Some(101),
                    position: 10,
                    seed: 50,
                    mark: 0,
                },
                Lane {
                    tag: Some(202),
                    position: 25,
                    seed: 80,
                    mark: 0,
                },
            ],
            alloc: LaneAlloc {
                policy: LaneBackingPolicy::ArenaCopy,
                shared: true,
            },
            slots: LaneSlots {
                arenas: Vec::new(),
                lane_capacity: 64,
            },
            sampled: false,
            exact: LaneRowExact::Off,
            vocab: Some(16),
            head: None,
            windows: None,
        };
        let mut pool = WindowPool {
            drafters: vec![Box::new(StubDrafter), Box::new(StubDrafter)],
            last_windows: vec![None, None],
            output: None,
            exact: false,
        };
        let single_win = LaneWindow {
            committed: vec![51, 52, 53],
            accepted: 2,
            ar: false,
        };
        store
            .commit_singleton_window(&mut pool, 0, &single_win)
            .expect("singleton window commit succeeds");
        assert_eq!(store.lanes[0].position, 13);
        assert_eq!(store.lanes[0].seed, 53);
        store.windows = Some(pool);
        let single_trim = store
            .plan_trim_window(101, 2)
            .expect("singleton trim succeeds")
            .expect("singleton trim returns replay action");
        assert_eq!(
            single_trim,
            TrimAction::Singleton {
                lane: 0,
                start_pos: 10,
                kept_block: vec![50, 51],
            }
        );
        assert_eq!(store.lanes[0].position, 12);
        assert_eq!(store.lanes[0].seed, 52);

        // 2. Shared recording across two lanes: lane 0 at row0=0 (len=3), lane 1 at row0=3 (len=4).
        let mut pool = store.windows.take().unwrap();
        let blocks = [(0usize, 3usize), (1usize, 4usize)];
        // Lane 0 block [52, 60, 61], picks [60, 61, 62] -> commits [60, 61, 62] (all 3).
        // Lane 1 block [80, 81, 82, 83], picks [81, 82, 83, 84] -> commits [81, 82, 83, 84] (all 4).
        let tokens = [52, 60, 61, 80, 81, 82, 83];
        let picks = [60, 61, 62, 81, 82, 83, 84];
        let mut callbacks = Vec::new();
        let (kept, wins) = store
            .commit_shared_windows(
                &mut pool.drafters,
                &mut pool.last_windows,
                &blocks,
                &tokens,
                &picks,
                None,
                |_, c, s, l| {
                    callbacks.push((s, l, c.to_vec()));
                    Ok(())
                },
            )
            .expect("shared window commit succeeds");
        assert_eq!(kept, vec![(0, 0, 3, 3), (1, 3, 4, 4)]);
        assert_eq!(wins.len(), 2);
        assert_eq!(
            callbacks,
            vec![(0, 3, vec![60, 61, 62]), (3, 4, vec![81, 82, 83, 84]),]
        );
        assert_eq!(store.lanes[0].position, 15);
        assert_eq!(store.lanes[1].position, 29);

        store.windows = Some(pool);
        // Trim lane 1 (row0=3, pre-window start_pos=25) to kept=2 -> position=27, seed=82.
        let trim1 = store
            .plan_trim_window(202, 2)
            .expect("shared lane 1 trim succeeds")
            .expect("shared lane 1 trim returns commit action");
        assert_eq!(
            trim1,
            TrimAction::Shared {
                lane: 1,
                row0: 3,
                block_len: 4,
                kept: 2,
            }
        );
        assert_eq!(store.lanes[1].position, 27);
        assert_eq!(store.lanes[1].seed, 82);

        // Trim lane 0 (row0=0, pre-window start_pos=12) to kept=1 -> position=13, seed=60.
        let trim0 = store
            .plan_trim_window(101, 1)
            .expect("shared lane 0 trim succeeds")
            .expect("shared lane 0 trim returns commit action");
        assert_eq!(
            trim0,
            TrimAction::Shared {
                lane: 0,
                row0: 0,
                block_len: 3,
                kept: 1,
            }
        );
        assert_eq!(store.lanes[0].position, 13);
        assert_eq!(store.lanes[0].seed, 60);
    }

    fn window_store(tags: &[Option<u64>], exact: bool) -> LaneStore {
        LaneStore {
            lanes: tags
                .iter()
                .map(|&tag| Lane {
                    tag,
                    position: 0,
                    seed: 0,
                    mark: 0,
                })
                .collect(),
            alloc: LaneAlloc {
                policy: LaneBackingPolicy::DescriptorSwap,
                shared: true,
            },
            slots: LaneSlots {
                arenas: Vec::new(),
                lane_capacity: 64,
            },
            sampled: true,
            exact: LaneRowExact::Off,
            vocab: None,
            head: None,
            windows: Some(WindowPool {
                drafters: Vec::new(),
                last_windows: vec![None; tags.len()],
                output: None,
                exact,
            }),
        }
    }

    #[test]
    fn accepted_eos_keeps_only_the_seed_input_row() {
        let mut store = window_store(&[Some(11)], false);
        store.lanes[0].position = 15;
        store.lanes[0].seed = 3;
        let mut pool = store.windows.take().unwrap();
        pool.drafters.push(Box::new(StubDrafter));
        let (kept, windows) = store
            .commit_shared_windows(
                &mut pool.drafters,
                &mut pool.last_windows,
                &[(0, 3)],
                &[3, 9, 6],
                &[9, 6, 8],
                Some(9),
                |_, committed, _, _| {
                    assert_eq!(committed, [9]);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(windows[0].committed, [9]);
        assert_eq!(windows[0].accepted, 1);
        assert_eq!(kept, [(0, 0, 3, 1)]);
        assert_eq!(store.lanes[0].position, 16);
        assert_eq!(store.lanes[0].seed, 9);
        let last = pool.last_windows[0].as_ref().unwrap();
        assert_eq!(last.block, [3, 9, 6]);
        assert_eq!(last.committed, [9]);
    }

    #[test]
    fn exact_window_pool_acknowledges_store_rows_as_exact() {
        let store = window_store(&[Some(11)], true);
        for rows in [1, 2, 64] {
            let ack = store.rows_exact(rows);
            assert!(ack.exact && ack.exact_greedy, "{rows} rows");
        }
    }

    #[test]
    fn shared_window_pool_keeps_multi_row_verify_inexact() {
        let store = window_store(&[Some(11)], false);
        assert!(store.rows_exact(1).exact);
        for rows in [2, 64] {
            assert!(!store.rows_exact(rows).exact, "{rows} rows");
        }
    }

    mod family {
        use crate::lane_store::{LaneAlloc, LaneEpoch, LaneStateFamily, LaneStore};
        use crate::mesh_family::{DecodeOut, LanePick, LaneRows, LaneTransferError};
        use crate::multi_gpu::{executor::Result, Gpus};
        use crate::spec::SpecTarget;
        use hipfire_config::LaneRowExact;
        use rdna_compute::Gpu;

        /// A staged store over a resident state at `resident`; no hook that
        /// needs a GPU runs.
        pub(super) struct StoreFamily {
            pub(super) store: Option<LaneStore>,
            pub(super) resident: usize,
        }

        impl LaneEpoch for StoreFamily {
            fn resident_position(&self) -> usize {
                self.resident
            }

            fn device_head_vocab(&self) -> Option<usize> {
                None
            }

            fn run_lane_step(
                &mut self,
                _store: &LaneStore,
                _gpus: &mut Gpus,
                _lanes: &[usize],
                _rows: &[(u64, u32, LanePick)],
            ) -> Result<Vec<DecodeOut>> {
                unreachable!("no epoch runs")
            }
        }

        impl LaneStateFamily for StoreFamily {
            fn lane_slots(
                &self,
                _gpu: &mut Gpu,
                _n: usize,
            ) -> Result<crate::mesh_family::LaneSlots> {
                unreachable!("no slots are allocated")
            }

            fn alloc_lane_state(
                &mut self,
                _gpu: &mut Gpu,
                _n: usize,
                _slots: &crate::mesh_family::LaneSlots,
                _exact: LaneRowExact,
            ) -> Result<LaneAlloc> {
                unreachable!("no state is allocated")
            }

            fn free_lane_state(&mut self, _gpu: &mut Gpu) {
                unreachable!("no family state is freed")
            }

            fn lane_store(&self) -> Option<&LaneStore> {
                self.store.as_ref()
            }

            fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
                &mut self.store
            }

            fn transfer_to_lane(
                &mut self,
                _gpus: &mut Gpus,
                _lane: usize,
                _rows: usize,
                _prompt: &[u32],
                _ran: &[u32],
            ) -> std::result::Result<(), LaneTransferError> {
                unreachable!("no state is transferred")
            }

            fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
                unreachable!("no target is swapped")
            }

            fn verify_lanes(
                &mut self,
                _gpu: &mut Gpu,
                _tokens: &[u32],
                _rows: &LaneRows<'_>,
                _picks: &mut Vec<u32>,
            ) -> Result<()> {
                unreachable!("no rows are verified")
            }
        }
    }

    #[test]
    fn free_lane_releases_a_window_tag_without_dropping_its_pool() {
        use crate::mesh_family::MeshLanes;
        let mut family = family::StoreFamily {
            store: Some(window_store(&[Some(11)], true)),
            resident: 0,
        };
        assert!(family.windows());
        family.free_lane(11);
        assert_eq!(family.free_lanes(), 1);
        assert!(family.windows(), "the shared window pool remains staged");
    }

    /// `MeshLanes::windows_take` asks the pool's first fork; a fork without
    /// a `takes` takes every request, and no pool takes none.
    #[test]
    fn windows_take_asks_the_first_fork() {
        use crate::mesh_family::MeshLanes;
        let config = crate::spec::SpecRequestConfig::default();
        let staged = |drafters: Vec<Box<dyn LaneDrafter>>| {
            let mut store = window_store(&[None, None], true);
            store.windows.as_mut().unwrap().drafters = drafters;
            family::StoreFamily {
                store: Some(store),
                resident: 0,
            }
        };
        for takes in [false, true] {
            let forks = staged(vec![
                Box::new(TakesDrafter(takes)),
                Box::new(TakesDrafter(takes)),
            ]);
            assert_eq!(forks.windows_take(&config), takes);
        }
        assert!(staged(vec![Box::new(StubDrafter)]).windows_take(&config));
        assert!(!staged(Vec::new()).windows_take(&config));
        let mut unstaged = staged(vec![Box::new(StubDrafter)]);
        unstaged.store.as_mut().unwrap().windows = None;
        assert!(!unstaged.windows_take(&config));
    }

    /// Gemma 4 EAGLE, MiniMax and n-gram windows keep the default
    /// `window_park_position`: the resident state's own position.
    #[test]
    fn shared_window_park_refuses_a_resident_at_another_position() {
        use crate::lane_store::park_index;
        use crate::mesh_family::LaneTransferError::Refused;
        let family = family::StoreFamily {
            store: Some(window_store(&[Some(11), None], true)),
            resident: 7,
        };
        for (position, window) in [(8, true), (6, true), (8, false)] {
            let parked = park_index(&family, 22, position, window, 0);
            assert!(
                matches!(parked, Err(Refused(_))),
                "position {position}, window {window}"
            );
        }
        for window in [true, false] {
            assert!(matches!(park_index(&family, 22, 7, window, 0), Ok(1)));
        }
    }

    /// A park refuses before the transfer (HIPF-2074), so the owners stay
    /// intact: a lane of 64 rows takes 7 committed rows and 57 more, not 58.
    #[test]
    fn park_refuses_a_request_the_lane_cannot_hold_to_its_end() {
        use crate::lane_store::park_index;
        use crate::mesh_family::LaneTransferError::Refused;
        let family = family::StoreFamily {
            store: Some(window_store(&[Some(11), None], true)),
            resident: 7,
        };
        for window in [false, true] {
            assert!(
                matches!(park_index(&family, 22, 7, window, 57), Ok(1)),
                "exactly full, window {window}"
            );
            let parked = park_index(&family, 22, 7, window, 58);
            assert!(
                matches!(&parked, Err(Refused(m)) if m.contains("lane capacity 64")),
                "one row over, window {window}: {parked:?}"
            );
        }
    }
}
