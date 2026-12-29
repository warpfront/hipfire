// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The n-gram copy lane of the Inkling-2-Mini explicit speculation route
//! (`MTP-PLAN.md` slice B4): the Qwen4 lane's verbatim-copy proposal source
//! ([`MtpCopyContext`], triple `NGRAM_MOD_COPY_TRIPLE` = 5/1/63) bound to the
//! committed DSpark driver ([`crate::dspark_core::DsparkDrafter`]).
//!
//! What the lane adds to a window and what it never touches:
//!
//! * **Proposals only.** A window with a copy hit verifies
//!   `[seed, candidates..]` instead of a DSpark block; the verify, the
//!   acceptance rule, the commit and the terminal repair are the route's own.
//!   Greedy, every accepted candidate equals the target's pick, so the emitted
//!   ids are the AR ids. Sampled, a candidate is a draw from no distribution,
//!   so its proposal law is the point mass δ(candidate) (`q = 1` on it) and
//!   the shared rejection verify keeps the emitted stream law-exact.
//! * **Request-local index.** [`CopyLane::begin_request`] builds a fresh
//!   [`MtpCopyContext`] (key tables sized from the prompt) for the request's
//!   full canonical prompt; nothing a previous request indexed can reach this
//!   one, not even as a never-proposing stale slot.
//! * **History advances only by emitted tokens.** [`CopyLane::propose`] syncs
//!   the emitter-retained stream, never a candidate: a rejected tail leaves
//!   the history and every key table exactly as if it had never been proposed
//!   ([`MtpCopyContext::propose`] never writes, and the next proposal indexes
//!   the emitted tokens only).
//! * **Width.** A copy window is at most [`COPY_LANE_WINDOW_ROWS`] rows (seed +
//!   up to 7 candidates), the widest the exact batched verify window serves.

use crate::ngram_mod::{MtpCopyContext, NgramModConfig};

/// Rows of the widest copy window: the exact batched verify window's limit
/// (`hipfire_arch_inkling2::spec_target::verify_window::MAX_WINDOW_ROWS`).
pub const COPY_LANE_WINDOW_ROWS: usize = 8;

/// Smallest and largest key-table capacity (u32 slots across all key lengths)
/// a request's index is sized to.
const MIN_CAPACITY: usize = 1 << 18;
const MAX_CAPACITY: usize = 1 << 22;
/// Generated-token headroom the index is sized for beyond the prompt.
const GEN_HEADROOM: usize = 8192;

/// Slots a request's tables are sized to: four key lengths, a few slots per
/// indexed token, so a prompt-sized history stays nearly collision free.
fn capacity_for(prompt_len: usize) -> usize {
    (16 * (prompt_len + GEN_HEADROOM))
        .next_power_of_two()
        .clamp(MIN_CAPACITY, MAX_CAPACITY)
}

/// Counters of one request's copy windows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CopyLaneStats {
    /// Windows that verified copy candidates.
    pub windows: usize,
    /// Candidates offered across them.
    pub drafts: usize,
    /// Candidates accepted across them.
    pub accepted: usize,
}

/// The request-local copy proposal source of the explicit route.
pub struct CopyLane {
    config: NgramModConfig,
    /// Widest candidate count a window takes (`rows - 1`).
    max_candidates: usize,
    ctx: Option<MtpCopyContext>,
    stats: CopyLaneStats,
}

impl CopyLane {
    /// A lane for the copy triple `(n_match, n_min, n_max)` taking at most
    /// `max_rows - 1` candidates per window (`2..=`[`COPY_LANE_WINDOW_ROWS`]).
    pub fn new(triple: (usize, usize, usize), max_rows: usize) -> Result<Self, String> {
        Self::with_row_limit(triple, max_rows, COPY_LANE_WINDOW_ROWS)
    }

    /// [`Self::new`] for a route whose verify window is wider than the exact
    /// batched window (the DFlash2 chain verifies up to
    /// [`crate::spec_lookup::LOOKUP_MAX_ROWS`] rows): `2..=LOOKUP_MAX_ROWS`.
    pub fn new_wide(triple: (usize, usize, usize), max_rows: usize) -> Result<Self, String> {
        Self::with_row_limit(triple, max_rows, crate::spec_lookup::LOOKUP_MAX_ROWS)
    }

    fn with_row_limit(
        triple: (usize, usize, usize),
        max_rows: usize,
        row_limit: usize,
    ) -> Result<Self, String> {
        if !(2..=row_limit).contains(&max_rows) {
            return Err(format!(
                "copy lane: {max_rows} window rows outside 2..={row_limit}"
            ));
        }
        let config = NgramModConfig {
            capacity: MIN_CAPACITY,
            n_match: triple.0,
            n_min: triple.1,
            n_max: triple.2,
        };
        // Validate the triple once (the per-request tables use its values).
        MtpCopyContext::new(config).map_err(|e| format!("copy lane: {e}"))?;
        Ok(Self {
            config,
            max_candidates: max_rows - 1,
            ctx: None,
            stats: CopyLaneStats::default(),
        })
    }

    /// The triple the lane proposes with.
    pub fn triple(&self) -> (usize, usize, usize) {
        (self.config.n_match, self.config.n_min, self.config.n_max)
    }

    /// Widest candidate count of a window.
    pub fn max_candidates(&self) -> usize {
        self.max_candidates
    }

    /// A lane of the same triple and width with no request open (an engine
    /// window lane's own copy lane).
    pub fn fork(&self) -> Self {
        Self {
            config: self.config,
            max_candidates: self.max_candidates,
            ctx: None,
            stats: CopyLaneStats::default(),
        }
    }

    /// Request boundary: a fresh index over the request's FULL canonical
    /// `prompt` (the previous request's tables are dropped, not reused), the
    /// counters back to zero.
    pub fn begin_request(&mut self, prompt: &[u32]) {
        let config = NgramModConfig {
            capacity: capacity_for(prompt.len()),
            ..self.config
        };
        // The triple was validated in `new`; only the capacity differs.
        let mut ctx = MtpCopyContext::new(config).expect("validated copy triple");
        ctx.begin_request(prompt);
        self.ctx = Some(ctx);
        self.stats = CopyLaneStats::default();
    }

    /// Drop the request's history and index (a reset, a cancel).
    pub fn end_request(&mut self) {
        self.ctx = None;
    }

    /// Whether a request is open.
    pub fn is_begun(&self) -> bool {
        self.ctx.as_ref().is_some_and(MtpCopyContext::is_begun)
    }

    /// Copy candidates for the window that follows `emitted` (the
    /// emitter-retained stream holding the seed once), at most
    /// `min(caller_max, max_candidates)`. The history is advanced to
    /// `emitted` and nothing else: the returned candidates are not recorded
    /// anywhere.
    pub fn propose(&mut self, emitted: &[u32], caller_max: usize) -> Option<&[u32]> {
        let cap = caller_max.min(self.max_candidates);
        self.ctx.as_mut()?.propose(emitted, cap)
    }

    /// Record a verified copy window: `drafted` candidates, `accepted` of
    /// them taken.
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        self.stats.windows += 1;
        self.stats.drafts += drafted;
        self.stats.accepted += accepted;
    }

    /// The request's counters.
    pub fn stats(&self) -> CopyLaneStats {
        self.stats
    }

    /// The request's canonical history (`prompt ++ emitted`).
    pub fn history(&self) -> &[u32] {
        self.ctx.as_ref().map_or(&[], MtpCopyContext::history)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane() -> CopyLane {
        CopyLane::new((5, 1, 63), COPY_LANE_WINDOW_ROWS).unwrap()
    }

    /// A prompt with a long repeated span: `[a b c ..]` twice.
    fn prompt() -> Vec<u32> {
        let span: Vec<u32> = (100..140).collect();
        let mut p: Vec<u32> = (1000..1010).collect();
        p.extend(&span);
        p.extend(2000..2010);
        p.extend(&span[..8]);
        p
    }

    #[test]
    fn declines_before_a_request_and_after_it_ends() {
        let mut l = lane();
        assert!(!l.is_begun());
        assert!(l.propose(&[1, 2, 3], 7).is_none());
        l.begin_request(&prompt());
        assert!(l.is_begun());
        l.end_request();
        assert!(!l.is_begun());
        assert!(l.propose(&[], 7).is_none());
    }

    #[test]
    fn proposes_the_verbatim_continuation_capped_by_the_window() {
        let mut l = lane();
        let p = prompt();
        l.begin_request(&p);
        // The prompt ends 8 tokens into a repeated span of 40: the copy is the
        // span's next tokens, capped by the caller and the lane.
        let c = l.propose(&[], 7).unwrap().to_vec();
        assert_eq!(c, (108..115).collect::<Vec<u32>>());
        assert_eq!(l.propose(&[], 3).unwrap(), &[108, 109, 110]);
        assert_eq!(l.propose(&[], 63).unwrap().len(), 7, "lane cap is rows - 1");
        let narrow = CopyLane::new((5, 1, 63), 3).unwrap();
        assert_eq!(narrow.max_candidates(), 2);
        assert!(CopyLane::new((5, 1, 63), 1).is_err());
        assert!(CopyLane::new((5, 1, 63), COPY_LANE_WINDOW_ROWS + 1).is_err());
        assert!(CopyLane::new((5, 64, 63), 8).is_err(), "n_min > n_max");
    }

    /// The emitter-retained stream after a window whose copy candidates
    /// `[109..=115]` were rejected at the first one (replaced by 999): the
    /// seed 108, the replacement, then a re-entry into the span.
    fn emitted_after_rejection() -> Vec<u32> {
        let mut e = vec![108, 999];
        e.extend(110..=114);
        e
    }

    #[test]
    fn a_rejected_tail_leaves_no_trace_in_the_history_or_the_index() {
        let p = prompt();
        // Never proposed: the emitter keeps the true stream only.
        let mut clean = lane();
        clean.begin_request(&p);
        let after_clean = clean
            .propose(&emitted_after_rejection(), 7)
            .map(<[u32]>::to_vec);
        let hist_clean = clean.history().to_vec();
        // Re-entering the span at 110..=114 copies 115.. verbatim.
        assert_eq!(after_clean, Some((115..122).collect::<Vec<u32>>()));

        // Proposed and rejected: the window offered candidates the target
        // rejected at the first one; the lane observed the result.
        let mut probed = lane();
        probed.begin_request(&p);
        let seed_only = vec![108u32];
        let offered = probed.propose(&seed_only, 7).unwrap().to_vec();
        assert_eq!(offered, (109..116).collect::<Vec<u32>>());
        probed.observe(offered.len(), 0);
        let after = probed
            .propose(&emitted_after_rejection(), 7)
            .map(<[u32]>::to_vec);
        assert_eq!(after, after_clean);
        assert_eq!(probed.history(), hist_clean.as_slice());
        // Another proposal with nothing new emitted changes nothing either.
        let again = probed
            .propose(&emitted_after_rejection(), 7)
            .map(<[u32]>::to_vec);
        assert_eq!(again, after_clean);
        assert_eq!(probed.history(), hist_clean.as_slice());
    }

    #[test]
    fn planted_fault_candidates_in_the_history_change_the_next_proposal() {
        // The control of the rewind test above: were the rejected candidates
        // synced as history, the next proposal would copy from the leaked run
        // (most recent occurrence of the key) and differ from never having
        // proposed. The same check must fail on this planted fault.
        let p = prompt();
        let mut clean = lane();
        clean.begin_request(&p);
        let honest = clean
            .propose(&emitted_after_rejection(), 7)
            .map(<[u32]>::to_vec);

        let mut faulty = lane();
        faulty.begin_request(&p);
        let seed_only = vec![108u32];
        let offered = faulty.propose(&seed_only, 7).unwrap().to_vec();
        // The leak: the rejected run recorded as emitted, then the true stream.
        let mut leaked: Vec<u32> = vec![108];
        leaked.extend(&offered);
        leaked.extend(&emitted_after_rejection()[1..]);
        let planted = faulty.propose(&leaked, 7).map(<[u32]>::to_vec);
        assert_ne!(planted, honest, "the planted leak must be observable");
        assert_ne!(faulty.history(), clean.history());
    }

    #[test]
    fn the_index_is_request_local() {
        // Request A indexes a span that request B's prompt only shares a key
        // with; B must propose from B's own history alone.
        let span: Vec<u32> = (500..540).collect();
        let mut pa: Vec<u32> = (1..20).collect();
        pa.extend(&span);

        let mut l = lane();
        l.begin_request(&pa);
        // A second request on the same lane: a prompt that ends with the first
        // five tokens of `span` and has no earlier occurrence of that key.
        let pb: Vec<u32> = [7000u32, 7001, 7002].into_iter().chain(500..505).collect();
        l.begin_request(&pb);
        assert_eq!(l.history(), pb.as_slice());
        assert!(
            l.propose(&[], 7).is_none(),
            "request A's span must not leak into request B"
        );
        assert_eq!(l.stats(), CopyLaneStats::default());
    }

    #[test]
    fn counters_follow_observations_and_reset_with_the_request() {
        let mut l = lane();
        l.begin_request(&prompt());
        l.observe(7, 3);
        l.observe(2, 2);
        assert_eq!(
            l.stats(),
            CopyLaneStats {
                windows: 2,
                drafts: 9,
                accepted: 5
            }
        );
        l.begin_request(&prompt());
        assert_eq!(l.stats(), CopyLaneStats::default());
    }

    #[test]
    fn the_wide_lane_serves_the_dflash2_chain_window() {
        use crate::spec_lookup::LOOKUP_MAX_ROWS;
        let mut l = CopyLane::new_wide((5, 1, 63), LOOKUP_MAX_ROWS).unwrap();
        assert_eq!(l.max_candidates(), LOOKUP_MAX_ROWS - 1);
        l.begin_request(&prompt());
        assert_eq!(l.propose(&[], 63).unwrap().len(), LOOKUP_MAX_ROWS - 1);
        assert!(CopyLane::new_wide((5, 1, 63), 1).is_err());
        assert!(CopyLane::new_wide((5, 1, 63), LOOKUP_MAX_ROWS + 1).is_err());
        // The exact-window lane keeps its own limit.
        assert!(CopyLane::new((5, 1, 63), COPY_LANE_WINDOW_ROWS + 1).is_err());
    }

    #[test]
    fn capacity_follows_the_prompt_within_bounds() {
        assert_eq!(capacity_for(0), MIN_CAPACITY);
        assert_eq!(capacity_for(10_000_000), MAX_CAPACITY);
        for n in [0usize, 100, 4096, 65536] {
            assert!(capacity_for(n).is_power_of_two());
        }
    }
}
