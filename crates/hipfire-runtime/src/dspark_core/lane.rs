// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Engine window lanes of the committed-context binding ([`DsparkDrafter`]).
//!
//! A lane holds one request's draft context: a fork of the load's body
//! ([`DsparkCommittedBody::fork_lane`], shared weights) and, on a copy route,
//! its copy lane. A park swaps these owners with the resident drafter's, so
//! the request keeps its context and the resident starts its next request on
//! a clean body. The family verifies every lane's `[seed, drafts..]` block in
//! one forward ([`WindowCapture::Own`]): it writes each row's taps into
//! [`CommittedWindowDrafter::capture`], gives the greedy picks to
//! [`CommittedWindowDrafter::set_picks`], and keeps the accepted prefix that
//! [`CommittedWindowDrafter::accept`] returns. Greedy requests only: a sampled
//! request stays on the resident drafter, which owns the rejection sampler.

use super::{DsparkBinding, DsparkCommittedBody, DsparkDrafter};
use crate::copy_lane::CopyLane;
use crate::lane_store::{LaneDrafter, WindowCapture};
use crate::mesh_family::LaneWindow;
use crate::spec::{accept_greedy_prefix, GreedyAccept, SpecRequestConfig, SpecTarget, Speculator};
use rdna_compute::{DType, Gpu, GpuTensor};

/// The block of the window in flight: drafted, then verified by the family.
struct Pending {
    position: usize,
    /// `[seed, drafts..]`.
    block: Vec<u32>,
    copy: bool,
    /// The target's greedy pick after each verified row (`None` until the
    /// family verified the block).
    picks: Option<Vec<u32>>,
}

/// One request's committed draft context: the body and, on a copy route, its
/// copy lane. A window lane and the resident drafter swap it at a park
/// ([`Speculator::swap_committed_lane`]).
pub struct CommittedLane {
    body: Box<dyn DsparkCommittedBody>,
    copy: Option<CopyLane>,
}

/// One request's committed draft context on an engine window lane.
pub struct CommittedWindowDrafter {
    ctx: CommittedLane,
    /// The request's emitted tokens (the next seed last), for copy proposals.
    emitted: Vec<u32>,
    /// `[block_size, block dim]` hidden of the draft tower.
    x_head: GpuTensor,
    /// `[block_size, row_floats]` taps of the verified rows.
    capture: GpuTensor,
    pending: Option<Pending>,
}

// SAFETY: The lane store moves each owner; GPU access stays serialized on its supplied device.
unsafe impl Send for CommittedWindowDrafter {}

impl CommittedWindowDrafter {
    fn new(gpu: &mut Gpu, ctx: CommittedLane) -> Result<Self, String> {
        let rows = ctx.body.block_size();
        let schema = ctx.body.tap_schema().clone();
        let x_head = match gpu.alloc_tensor(&[rows * schema.dim], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                ctx.body.free(gpu);
                return Err(format!("dspark window lane: alloc x_head: {e:?}"));
            }
        };
        let capture = match gpu.alloc_tensor(&[rows * schema.row_floats()], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.free_tensor(x_head);
                ctx.body.free(gpu);
                return Err(format!("dspark window lane: alloc capture: {e:?}"));
            }
        };
        Ok(Self {
            ctx,
            emitted: Vec::new(),
            x_head,
            capture,
            pending: None,
        })
    }

    /// The drafted block `(position, [seed, drafts..])` the family verifies.
    pub fn block(&self) -> Option<(usize, &[u32])> {
        self.pending
            .as_ref()
            .map(|p| (p.position, p.block.as_slice()))
    }

    /// `[block_size, row_floats]` F32: the family writes the taps of verified
    /// row `i` (`[seed, drafts..][i]`) at row `i`.
    pub fn capture(&self) -> &GpuTensor {
        &self.capture
    }

    /// The target's greedy pick after each row of the drafted block.
    pub fn set_picks(&mut self, picks: Vec<u32>) -> Result<(), String> {
        let pending = self
            .pending
            .as_mut()
            .ok_or("dspark window lane: picks without a drafted block")?;
        if picks.len() != pending.block.len() {
            return Err(format!(
                "dspark window lane: {} picks for a {}-row block",
                picks.len(),
                pending.block.len()
            ));
        }
        pending.picks = Some(picks);
        Ok(())
    }

    /// Whether the singleton route walks the drafted block by C1 rows (the
    /// target's window takes 2+ rows of a copy window, or of a learned block
    /// whose body opts in).
    pub fn walks(&self) -> bool {
        self.pending.as_ref().is_none_or(|p| {
            p.block.len() < 2 || !(p.copy || self.ctx.body.verify_learned_in_window())
        })
    }

    /// Forget the window in flight (a failed verify).
    pub fn clear_window(&mut self) {
        self.pending = None;
    }

    /// Accept the verified block: the drafts the target picked (up to an
    /// accepted EOS), then the target's next pick. The context takes the
    /// consumed rows' taps (the seed and every accepted draft), as the
    /// resident window does; the family keeps `accepted + 1` target rows.
    pub fn accept(&mut self, gpu: &mut Gpu, eos: u32) -> Result<GreedyAccept, String> {
        let Pending {
            position,
            block,
            copy,
            picks,
        } = self
            .pending
            .take()
            .ok_or("dspark window lane: accept without a drafted block")?;
        let picks = picks.ok_or("dspark window lane: accept before the verify")?;
        let drafts = &block[1..];
        let acc = accept_greedy_prefix(drafts, &picks, Some(eos));
        self.ctx
            .body
            .ingest_committed(gpu, &self.capture, position, acc.accepted + 1)?;
        if let Some(lane) = self.ctx.copy.as_mut().filter(|_| copy) {
            lane.observe(drafts.len(), acc.accepted);
        }
        self.emitted.extend_from_slice(&acc.committed);
        Ok(acc)
    }
}

/// A request whose windows the lane runs: greedy, no target logit rows kept.
fn greedy_window(config: &SpecRequestConfig) -> bool {
    config.temp <= 0.0 && config.cactus_delta == 0.0 && !config.logprobs
}

impl LaneDrafter for CommittedWindowDrafter {
    fn takes(&self, config: &SpecRequestConfig) -> bool {
        greedy_window(config)
    }

    /// Swap the request's context (body and copy lane) with this lane's.
    fn park(
        &mut self,
        gpu: &mut Gpu,
        from: &mut dyn Speculator,
        emitted: &[u32],
        position: usize,
    ) -> Result<(), String> {
        from.swap_committed_lane(gpu, &mut self.ctx, Some(position))?;
        self.emitted.clear();
        self.emitted.extend_from_slice(emitted);
        self.pending = None;
        Ok(())
    }

    fn unpark(&mut self, gpu: &mut Gpu, to: &mut dyn Speculator) -> Result<(), String> {
        self.pending = None;
        to.swap_committed_lane(gpu, &mut self.ctx, None)
    }

    fn capture(&self) -> WindowCapture {
        WindowCapture::Own
    }

    fn max_drafts(&self) -> usize {
        self.ctx.body.proposal_capacity()
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    /// The resident window's proposal: a copy hit, else the body's block, else
    /// the seed alone (no learned body, `k == 0`, or a block past the body's
    /// position capacity).
    fn draft(
        &mut self,
        gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        self.pending = None;
        let body = &mut self.ctx.body;
        if body.committed_len() != position {
            return Err(format!(
                "dspark window lane: anchor at {position} but the context holds {} rows",
                body.committed_len()
            ));
        }
        let k = if position + body.block_size() > body.position_capacity() {
            0
        } else {
            k.min(body.proposal_capacity())
        };
        let copied = match self.ctx.copy.as_mut() {
            Some(lane) if k > 0 => lane.propose(&self.emitted, k).map(<[u32]>::to_vec),
            _ => None,
        };
        let copy = copied.is_some();
        let drafts = match copied {
            Some(drafts) => drafts,
            None if k == 0 || !body.can_draft() => Vec::new(),
            None => {
                body.draft_block(gpu, seed, position, &self.x_head)?;
                let scored = body.score_block(gpu, &self.x_head, seed, k)?;
                if scored.tokens.len() != k {
                    return Err(format!(
                        "dspark window lane: the body scored {} proposals for k={k}",
                        scored.tokens.len()
                    ));
                }
                scored.tokens
            }
        };
        let block: Vec<u32> = std::iter::once(seed).chain(drafts).collect();
        self.pending = Some(Pending {
            position,
            block: block.clone(),
            copy,
            picks: None,
        });
        Ok(block)
    }

    fn singleton(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        _position: usize,
        _seed: u32,
        _k: usize,
    ) -> Result<LaneWindow, String> {
        Err("dspark window lanes verify through the family's exact shared window".into())
    }

    fn commit(
        &mut self,
        _gpu: &mut Gpu,
        _committed: &[u32],
        _block_len: usize,
        _hidden: Option<&GpuTensor>,
    ) -> Result<(), String> {
        Err("dspark window lanes are accepted by the lane family".into())
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let Self {
            ctx,
            x_head,
            capture,
            ..
        } = *self;
        ctx.body.free(gpu);
        let _ = gpu.free_tensor(x_head);
        let _ = gpu.free_tensor(capture);
    }
}

impl DsparkDrafter {
    /// A window lane of this drafter: a fork of its committed body and of its
    /// copy lane. `None`: the legacy binding or a body that forks no lane.
    pub(super) fn fork_window_lane(
        &mut self,
        gpu: &mut Gpu,
    ) -> Option<Result<Box<dyn LaneDrafter>, String>> {
        let DsparkBinding::Committed(c) = &self.binding else {
            return None;
        };
        let body = c.body.fork_lane(gpu)?;
        let copy = self.copy.as_ref().map(CopyLane::fork);
        Some(body.and_then(|body| {
            CommittedWindowDrafter::new(gpu, CommittedLane { body, copy })
                .map(|lane| Box::new(lane) as Box<dyn LaneDrafter>)
        }))
    }

    /// [`Speculator::swap_committed_lane`]: every check runs before the swap,
    /// so a refusal leaves both owners as they were.
    pub(super) fn swap_committed_lane(
        &mut self,
        gpu: &mut Gpu,
        lane: &mut CommittedLane,
        position: Option<usize>,
    ) -> Result<(), String> {
        let DsparkBinding::Committed(c) = &mut self.binding else {
            return Err("dspark window lanes need the committed binding".into());
        };
        if self.copy.is_some() != lane.copy.is_some() {
            return Err("dspark window lane: the copy lane differs from the resident's".into());
        }
        if let Some(position) = position {
            if self.sampled.is_some() {
                return Err("dspark window lanes take greedy requests only".into());
            }
            if c.body.committed_len() != position {
                return Err(format!(
                    "dspark window lane: the resident context holds {} rows, not {position}",
                    c.body.committed_len()
                ));
            }
            // The resident takes the lane's context for its next request.
            lane.body.reset(gpu)?;
            if let Some(copy) = lane.copy.as_mut() {
                copy.end_request();
            }
        }
        std::mem::swap(&mut lane.body, &mut c.body);
        std::mem::swap(&mut lane.copy, &mut self.copy);
        c.last_window = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::greedy_window;
    use crate::spec::SpecRequestConfig;

    #[test]
    fn lanes_take_greedy_requests_without_logit_rows() {
        let greedy = SpecRequestConfig::default();
        assert!(greedy_window(&greedy));
        for config in [
            SpecRequestConfig {
                temp: 0.7,
                ..greedy
            },
            SpecRequestConfig {
                cactus_delta: 0.1,
                ..greedy
            },
            SpecRequestConfig {
                logprobs: true,
                ..greedy
            },
        ] {
            assert!(!greedy_window(&config));
        }
    }
}

/// Park, refused park and unpark of a committed window lane against the
/// resident drafter, with fake bodies (HIPF-2054). Identity probe: a fake's
/// `position_capacity()` is `1000 + id`.
#[cfg(test)]
mod swap_hw {
    use super::super::{
        new_dspark_committed_drafter, DraftPick, DraftResult, DsparkBinding, DsparkCommittedBody,
        DsparkDrafter, DsparkTapSchema, SampledWindow,
    };
    use super::{CommittedLane, CommittedWindowDrafter};
    use crate::copy_lane::CopyLane;
    use crate::lane_store::LaneDrafter;
    use crate::spec::SpecRequestConfig;
    use rdna_compute::{Gpu, GpuTensor};
    use std::cell::RefCell;
    use std::rc::Rc;

    type Log = Rc<RefCell<Vec<(u32, &'static str)>>>;

    struct Fake {
        id: u32,
        len: usize,
        schema: DsparkTapSchema,
        log: Log,
    }

    fn fake(id: u32, len: usize, log: &Log) -> Box<Fake> {
        Box::new(Fake {
            id,
            len,
            schema: DsparkTapSchema {
                taps: vec![0],
                dim: 1,
            },
            log: log.clone(),
        })
    }

    impl DsparkCommittedBody for Fake {
        fn tap_schema(&self) -> &DsparkTapSchema {
            &self.schema
        }
        fn block_size(&self) -> usize {
            2
        }
        fn proposal_capacity(&self) -> usize {
            1
        }
        fn committed_len(&self) -> usize {
            self.len
        }
        fn position_capacity(&self) -> usize {
            1000 + self.id as usize
        }
        fn ingest_committed(
            &mut self,
            _: &mut Gpu,
            _: &GpuTensor,
            _: usize,
            rows: usize,
        ) -> Result<(), String> {
            self.len += rows;
            Ok(())
        }
        fn truncate_committed(&mut self, _: &mut Gpu, len: usize) -> Result<(), String> {
            self.len = len;
            Ok(())
        }
        fn draft_block(
            &mut self,
            _: &mut Gpu,
            _: u32,
            _: usize,
            _: &GpuTensor,
        ) -> Result<(), String> {
            Ok(())
        }
        fn score_block_with(
            &mut self,
            _: &mut Gpu,
            _: &GpuTensor,
            _: u32,
            k: usize,
            _: Option<&mut DraftPick<'_>>,
        ) -> Result<DraftResult, String> {
            Ok(DraftResult {
                tokens: vec![7; k],
                logits: Vec::new(),
                confidence: Vec::new(),
            })
        }
        fn reset(&mut self, _: &mut Gpu) -> Result<(), String> {
            self.log.borrow_mut().push((self.id, "reset"));
            self.len = 0;
            Ok(())
        }
        fn free(self: Box<Self>, _: &mut Gpu) {
            self.log.borrow_mut().push((self.id, "free"));
        }
        // A stale fork (len 3, against the contract) shows whether a park resets it.
        fn fork_lane(&self, _: &mut Gpu) -> Option<Result<Box<dyn DsparkCommittedBody>, String>> {
            Some(Ok(
                fake(self.id + 1, 3, &self.log) as Box<dyn DsparkCommittedBody>
            ))
        }
    }

    /// `(id, len)` of the resident body.
    fn resident(d: &DsparkDrafter) -> (usize, usize) {
        let DsparkBinding::Committed(c) = &d.binding else {
            panic!("committed binding")
        };
        (c.body.position_capacity() - 1000, c.body.committed_len())
    }

    fn lane_of(ctx: &CommittedLane) -> (usize, usize) {
        (
            ctx.body.position_capacity() - 1000,
            ctx.body.committed_len(),
        )
    }

    fn last_window(d: &DsparkDrafter) -> Option<(usize, u32)> {
        let DsparkBinding::Committed(c) = &d.binding else {
            panic!("committed binding")
        };
        c.last_window
    }

    fn set_last_window(d: &mut DsparkDrafter) {
        if let DsparkBinding::Committed(c) = &mut d.binding {
            c.last_window = Some((5, 9));
        }
    }

    fn width(copy: &Option<CopyLane>) -> Option<usize> {
        copy.as_ref().map(CopyLane::max_candidates)
    }

    /// Run with `halo-gpu-run --class short` (a `Gpu` handle and two tiny
    /// tensors per lane):
    ///   cargo test -p hipfire-runtime --lib dspark_core::lane::swap_hw -- --ignored
    #[test]
    #[ignore = "needs a GPU (Gpu handle only); run with halo-gpu-run --class short"]
    fn park_refusal_and_unpark_keep_both_contexts() {
        let mut gpu = Gpu::init().expect("gpu init");
        let gpu = &mut gpu;
        let log: Log = Rc::default();
        let mut d = new_dspark_committed_drafter(fake(1, 5, &log), 4096)
            .with_copy_lane(CopyLane::new((5, 1, 63), 2).unwrap())
            .unwrap();
        let mut lane = d.fork_window_lane(gpu).expect("forks").expect("fork ok");
        let w = lane
            .as_any_mut()
            .unwrap()
            .downcast_mut::<CommittedWindowDrafter>()
            .unwrap();
        assert_eq!(lane_of(&w.ctx), (2, 3), "fork");
        assert_eq!(width(&w.ctx.copy), Some(1), "the fork forks the copy lane");
        // A lane copy of another width marks whose copy lane is whose.
        w.ctx.copy = Some(CopyLane::new((5, 1, 63), 3).unwrap());
        log.borrow_mut().clear();

        // Refusals: every check runs before any change.
        let refused = |d: &DsparkDrafter, w: &CommittedWindowDrafter, log: &Log, what: &str| {
            assert_eq!(resident(d), (1, 5), "{what}: resident body");
            assert_eq!(lane_of(&w.ctx), (2, 3), "{what}: lane body");
            assert_eq!(width(&d.copy), Some(1), "{what}: resident copy");
            assert_eq!(width(&w.ctx.copy), Some(2), "{what}: lane copy");
            assert!(log.borrow().is_empty(), "{what}: {:?}", log.borrow());
        };
        set_last_window(&mut d);
        assert!(d.swap_committed_lane(gpu, &mut w.ctx, Some(4)).is_err());
        refused(&d, w, &log, "position");
        assert_eq!(last_window(&d), Some((5, 9)), "a refusal keeps last_window");
        d.sampled = Some(SampledWindow::new(&SpecRequestConfig {
            temp: 0.7,
            ..SpecRequestConfig::default()
        }));
        assert!(d.swap_committed_lane(gpu, &mut w.ctx, Some(5)).is_err());
        refused(&d, w, &log, "sampled");
        d.sampled = None;
        let lane_copy = w.ctx.copy.take();
        for position in [Some(5), None] {
            assert!(d.swap_committed_lane(gpu, &mut w.ctx, position).is_err());
            assert_eq!(resident(&d), (1, 5), "copy {position:?}");
            assert_eq!(lane_of(&w.ctx), (2, 3), "copy {position:?}");
        }
        w.ctx.copy = lane_copy;
        log.borrow_mut().clear();

        // A park: the lane takes the request's context, the resident the
        // lane's, reset.
        d.swap_committed_lane(gpu, &mut w.ctx, Some(5))
            .expect("park");
        assert_eq!(resident(&d), (2, 0), "park: resident body");
        assert_eq!(lane_of(&w.ctx), (1, 5), "park: lane body");
        assert_eq!(width(&d.copy), Some(2), "park: resident copy");
        assert_eq!(width(&w.ctx.copy), Some(1), "park: lane copy");
        assert_eq!(
            *log.borrow(),
            vec![(2, "reset")],
            "park resets the lane body only"
        );
        assert_eq!(last_window(&d), None, "park clears last_window");
        log.borrow_mut().clear();

        // The swap back of a refused park: no reset, both contexts return.
        set_last_window(&mut d);
        d.swap_committed_lane(gpu, &mut w.ctx, None)
            .expect("unpark");
        assert_eq!(resident(&d), (1, 5), "unpark: resident body");
        assert_eq!(lane_of(&w.ctx), (2, 0), "unpark: lane body");
        assert_eq!(width(&d.copy), Some(1), "unpark: resident copy");
        assert_eq!(width(&w.ctx.copy), Some(2), "unpark: lane copy");
        assert!(
            log.borrow().is_empty(),
            "unpark resets nothing: {:?}",
            log.borrow()
        );

        // The lane API: a park records the request's tokens, clears the
        // window in flight; a draft anchors on the parked context.
        let mut spec = crate::spec::MtpSpeculator::new(d);
        let w = lane
            .as_any_mut()
            .unwrap()
            .downcast_mut::<CommittedWindowDrafter>()
            .unwrap();
        w.pending = Some(super::Pending {
            position: 0,
            block: vec![1],
            copy: false,
            picks: None,
        });
        lane.park(gpu, &mut spec, &[11, 12, 13], 5)
            .expect("lane park");
        let w = lane
            .as_any_mut()
            .unwrap()
            .downcast_mut::<CommittedWindowDrafter>()
            .unwrap();
        assert_eq!(w.emitted, vec![11, 12, 13], "lane park: emitted");
        assert!(w.pending.is_none(), "lane park: pending");
        assert_eq!(lane_of(&w.ctx), (1, 5), "lane park: lane body");
        lane.unpark(gpu, &mut spec).expect("lane unpark");
        let w = lane
            .as_any_mut()
            .unwrap()
            .downcast_mut::<CommittedWindowDrafter>()
            .unwrap();
        assert_eq!(lane_of(&w.ctx), (2, 0), "lane unpark: lane body");
        log.borrow_mut().clear();
        lane.free(gpu);
        assert_eq!(*log.borrow(), vec![(2, "free")], "lane free");
    }
}
