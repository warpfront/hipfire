// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Transparent speculative-decode seam.
//!
//! The daemon's decode loop drives a `&mut dyn Speculator` and never learns
//! which drafter/mode (DFlash chain, DeepSeek4 MTP, future
//! n-gram / EAGLE) is in use. Adding a drafter is a bounded-context change:
//! implement [`Speculator`] and register one arm in the loader's
//! `build_speculator` — no daemon edits.
//!
//! This is the arch-generic boundary anticipated by the `hipfire-arch-qwen35`
//! crate docs ("speculative.rs will become arch-generic"): the trait and the
//! unified result live here in the arch-agnostic runtime, while the
//! arch-coupled impls (which need `qwen35::*` / `deepseek4::*` symbols) stay in
//! their arch crates and `impl` this trait under the orphan rule.
//!
//! Status: the trait, the unified [`SpecStep`] result, and the borrowed-target /
//! erased-grammar interfaces are live. The daemon's DFlash decode loop drives a
//! `&mut dyn Speculator` (`hipfire-daemon/src/main.rs::generate_dflash`), with the
//! loader's `DflashSpeculator` as the sole impl. Still future work: a generic
//! `build_speculator` registry (dispatch on arch/draft kind) and additional
//! drafters (n-gram, MTP, EAGLE) — the AR one-token path still runs through
//! `generate()`, not this trait.

use rdna_compute::{Gpu, GpuTensor};
use smallvec::SmallVec;

/// Outcome of one speculative-decode acceptance window, drafter-agnostic.
///
/// # Pending-seed contract (daemon `generate_spec`)
///
/// After `Speculator::step(position, seed)`:
/// - target/drafter state has processed the prior pending seed plus accepted
///   drafts;
/// - `emit` is accepted drafts plus the bonus (seed re-echo already stripped);
/// - `next_seed` is emitted but **unprocessed** (the new pending seed);
/// - `position` (caller-side) advances by `emit.len()` to the next write slot.
///
/// A forced suffix must first commit the current pending seed, then every
/// forced token except the last; the last forced token becomes the new pending
/// seed. Safe terminal completion flushes the final pending seed exactly once.
///
/// The two arch result types lower onto this:
/// - qwen35 `SpecStepResult` → `emit = committed[1..]` (the seed re-echo is
///   dropped), `next_seed = bonus_token`.
/// - deepseek4 MTP → `emit = accepted_tokens`, `next_seed = accepted_tokens.last()`.
///
/// `committed[1..].len()` equals `accepted + 1` for the chain drafters and
/// `accepted_tokens.len()` equals the MTP position advance, so a single
/// `position += emit.len()` is correct for both. `proposed`/`accepted` are τ
/// accounting only; they do NOT drive position math.
#[derive(Debug, Clone)]
pub struct SpecStep {
    /// Tokens to emit this window, in order, with any seed re-echo already
    /// stripped. `position += emit.len()`. Non-empty on `Ok` (forward progress).
    ///
    /// `SmallVec` so a future one-token-per-step drafter (e.g. n-gram) stays
    /// heap-alloc-free; only large spec windows spill to the heap.
    pub emit: SmallVec<[u32; 8]>,
    /// Seed for the next window — the verifier's preferred token at the
    /// divergence point (qwen35 `bonus_token`; MTP `accepted_tokens.last()`).
    pub next_seed: u32,
    /// Drafts offered this window (τ denominator).
    pub proposed: usize,
    /// Drafts accepted this window (τ numerator).
    pub accepted: usize,
}

impl SpecStep {
    /// Build a step from an `emit` iterator, hiding the `SmallVec` backing from
    /// caller crates that don't depend on `smallvec` (the per-arch lowering
    /// adapters, for example `lower_mtp`, live in the loader / arch crates).
    pub fn new(
        emit: impl IntoIterator<Item = u32>,
        next_seed: u32,
        proposed: usize,
        accepted: usize,
    ) -> Self {
        Self {
            emit: emit.into_iter().collect(),
            next_seed,
            proposed,
            accepted,
        }
    }

    /// Cap `emit` to at most `max_emit` tokens **after** construction.
    ///
    /// Prefer shrinking the draft/verify window *before* GPU commit (see
    /// [`Speculator::step`]'s `max_emit`). This helper is the last-resort
    /// parity clamp used when a window still overshoots: it keeps the prefix,
    /// reseeds from the last kept token, and shrinks `accepted` so τ accounting
    /// stays consistent with the truncated emit.
    pub fn cap_emit(mut self, max_emit: usize) -> Self {
        if max_emit == 0 {
            self.emit.clear();
            self.accepted = 0;
            return self;
        }
        if self.emit.len() <= max_emit {
            return self;
        }
        self.emit.truncate(max_emit);
        // emit = accepted drafts + bonus ⇒ accepted drafts kept = len-1 (or 0).
        self.accepted = self.accepted.min(max_emit.saturating_sub(1));
        if let Some(&last) = self.emit.last() {
            self.next_seed = last;
        }
        self
    }
}

/// Tokens that must be re-forwarded after restoring a speculative window's
/// pre-verify snapshot. The final consumed token remains pending and is
/// committed by the caller's ordinary terminal flush.
pub fn terminal_prefix_replay(window_seed: u32, consumed: &[u32]) -> SmallVec<[u32; 8]> {
    let mut replay = SmallVec::with_capacity(consumed.len());
    if !consumed.is_empty() {
        replay.push(window_seed);
        replay.extend_from_slice(&consumed[..consumed.len() - 1]);
    }
    replay
}

/// [`SpecTarget::repair_committed_prefix`] of a pure-attention target, whose
/// verify already wrote the KV rows of every committed window token: the
/// repaired end (`position` + `replay` rows) when `replay` fits in the window
/// the last `commit_prefix` committed (`committed` = its `position +
/// accept_len`, so `accept_len + 1` rows ran). `None`: nothing to repair.
pub fn dense_terminal_repair(
    position: usize,
    replay_len: usize,
    committed: usize,
) -> Option<usize> {
    let end = position + replay_len;
    (replay_len > 0 && end <= committed + 1).then_some(end)
}

/// Outcome of the shared greedy accept-prefix rule ([`accept_greedy_prefix`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreedyAccept {
    /// Accepted drafts in order, followed by the bonus token — UNLESS an
    /// accepted draft was itself the EOS token (then it stops there, no bonus).
    /// This is the committed tail the caller emits (callers that track a seed
    /// prepend it themselves).
    pub committed: Vec<u32>,
    /// Number of drafts accepted (excludes the bonus). `0..=drafts.len()`.
    pub accepted: usize,
    /// Whether decoding hit EOS inside this window (only possible when `eos`
    /// was `Some`): either an accepted draft or the bonus was the EOS token.
    pub hit_eos: bool,
}

/// The one greedy speculative-accept rule, shared by every drafter (DFlash,
/// MTP, deepseek4 non-grammar, n-gram). **Precompute-then-match**: the caller
/// supplies `target_pick[i]` — the verifier's chosen token at slot `i`, computed
/// however that arch needs (plain argmax, grammar-masked argmax, n-gram /
/// repeat-penalty-overridden argmax) — and this does ONLY the arch-invariant
/// part: accept the longest prefix where `target_pick[i] == drafts[i]`, then take
/// the bonus `target_pick[accepted]`.
///
/// `eos = Some(id)` enables EOS-early-stop *inside* the prefix (MTP semantics):
/// if an accepted draft equals `id`, stop there and emit no bonus. `eos = None`
/// (DFlash / n-gram) never early-stops and always appends the bonus.
///
/// Non-greedy rules (DFlash `temp>0` rejection sampling, MTP residual
/// acceptance) and stateful per-position grammar masking (deepseek4 tool-call
/// path, where `target_pick[i+1]` depends on the token accepted at `i`) are NOT
/// expressible here and stay at their call sites.
///
/// Requires `target_pick.len() >= drafts.len() + 1` (one extra slot for the
/// bonus at full acceptance).
pub fn accept_greedy_prefix(drafts: &[u32], target_pick: &[u32], eos: Option<u32>) -> GreedyAccept {
    debug_assert!(
        target_pick.len() >= drafts.len() + 1,
        "accept_greedy_prefix: target_pick (len {}) needs drafts+1 (len {})",
        target_pick.len(),
        drafts.len() + 1,
    );
    let mut committed = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    let mut hit_eos = false;
    for (i, &d) in drafts.iter().enumerate() {
        if target_pick[i] == d {
            committed.push(d);
            accepted += 1;
            if eos == Some(d) {
                hit_eos = true;
                break;
            }
        } else {
            break;
        }
    }
    if !hit_eos {
        let bonus = target_pick[accepted];
        committed.push(bonus);
        if eos == Some(bonus) {
            hit_eos = true;
        }
    }
    GreedyAccept {
        committed,
        accepted,
        hit_eos,
    }
}

/// The verifier (target) model's GPU state, borrowed by [`Speculator::step`]
/// for the duration of one window. A `Speculator` impl recovers its concrete
/// target via `as_any_mut().downcast_mut::<T>()` (e.g. the qwen35 `ModelSlot`).
///
/// The borrowed-not-owned shape lets one decode loop hold the target across all
/// windows (taken from the model bundle once, via the loader's RAII slot guard)
/// while the speculator borrows it per step — no per-step ownership transfer.
pub trait SpecTarget {
    /// Downcast hook: `target.as_any_mut().downcast_mut::<ModelSlot>()`.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    /// Begin a speculative prefill of `prompt` on session `route` that skips
    /// the `reused` tokens the session plan returned (a live continuation, a
    /// snapshot restore, or a cold start at 0), arming the snapshot
    /// boundaries the prefill publishes. The engine calls it for a planned
    /// route whose drafter does not begin the session itself
    /// (`SessionRoute::Ar`). `Ok(false)` (default): the target keeps no
    /// session.
    fn session_begin(
        &mut self,
        _gpu: &mut Gpu,
        _prompt: &[u32],
        _reused: usize,
        _route: crate::session_cache::SessionRoute,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Zero the target's recurrent (DeltaNet) state and reset the KV eviction
    /// offset — used by the daemon's mid-generation abort path in place of its
    /// current inline memset loop. Returns `Err` when any HIP memset/bind fails
    /// so production rollback can attest `rolled_back:false`.
    fn reset_recurrent(&mut self, gpu: &mut Gpu) -> Result<(), String>;

    /// Discard live decode state after a terminal stop inside a speculative
    /// window that [`Speculator::repair_terminal_prefix`] could not repair.
    /// The caller drops its host history and never extends this state; the
    /// next request prefills anew. Default: [`Self::reset_recurrent`]. A
    /// target whose prompt cache is a durable checkpoint that live decode
    /// rows never overwrite may rewind to it instead, so it survives the stop.
    fn reset_after_unrepaired_terminal(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.reset_recurrent(gpu)
    }

    /// Whether this target's architecture reset-core is complete enough for
    /// serve-hardening retry. Default `false` (explicitly ineligible). Retry
    /// candidates override to `true` only when recurrent/EF/KV/cache/graph/
    /// drafter/adaptive residuals are covered (see `reset_core` inventory).
    fn retry_reset_eligible(&self) -> bool {
        false
    }

    /// One-shot advisory for the next session begin (the following
    /// [`Speculator::prefill`]): this request will write state rows at most
    /// up to absolute position `through`, including speculative rows. A target
    /// that parks side state may use it to bound that parking before prefill.
    /// It is not validation and never rejects a request; the limit applies to
    /// the next begin only. Default: no-op.
    fn session_request_write_limit(&mut self, _through: usize) {}

    // ── Arch-generic speculation primitives ─────────────────────────────────
    //
    // These let a *model-free* speculator (n-gram / PLD) drive any arch's target
    // without knowing its internals: the target owns ALL verify mechanics (the
    // batched forward, the per-position lm_head, the recurrent snapshot/rewind,
    // and the arch-specific scratch), while the speculator owns only policy
    // (drafting + acceptance). The arch-specific verify scratch is created by the
    // target via [`new_spec_scratch`](Self::new_spec_scratch) and handed back on
    // every call as an erased `&mut dyn SpecScratch`, so no arch type leaks into
    // the speculator and the speculator owns the scratch's lifetime.

    /// Allocate arch-specific verify scratch sized to `block_size` (the max
    /// speculation window). The speculator owns the returned box for its lifetime
    /// and frees it via [`SpecScratch::free`].
    fn new_spec_scratch(
        &mut self,
        gpu: &mut Gpu,
        block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String>;

    /// A target that owns session restore needs the full prompt, not just
    /// the suffix after the planned hit.
    fn ngram_prefill(
        &mut self,
        gpu: &mut Gpu,
        _prompt: &[u32],
        suffix: &[u32],
        start: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<SpecAdvance, String> {
        self.spec_advance(gpu, suffix, start, reset, abort, None)
    }

    /// Advance the target over `tokens` from absolute `start_pos` (chunked,
    /// abortable), returning the greedy argmax at the LAST position. `reset`
    /// zeroes recurrent + KV state first (cache-miss prefill); `false` continues
    /// from the current state (cache-hit suffix, or the partial-accept replay).
    ///
    /// `hidden_out`: when `Some` and `dflash_extract_layers()` is `Some(layers)`,
    /// the target appends, per processed position, the capture of the residual hidden
    /// at `layers` (`layers.len() × dflash_streams_per_layer() × dim` f32/row) to the provided `Vec`. Ignored
    /// (no-op) when `None` or when `dflash_extract_layers()` returns `None`.
    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
        hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance, String>;

    /// Run the target over `block` at absolute `position`, returning the greedy
    /// argmax at each of the `block.len()` positions (`argmax[i]` is the target's
    /// next-token prediction after consuming `block[0..=i]`). Leaves target state
    /// advanced by `block.len()`.
    ///
    /// CONTRACT: this MUST first snapshot whatever recurrent state
    /// [`commit_prefix`](Self::commit_prefix) needs to rewind (e.g. the DeltaNet
    /// S/conv state AND the Q8 error-feedback residual) INTO `scratch`, *before*
    /// running the forward that advances it. Stateless (pure-attention) arches
    /// snapshot nothing.
    ///
    /// `hidden_out`: when `Some` and `dflash_extract_layers()` is `Some(layers)`,
    /// the target appends, per processed position, the capture of the residual hidden
    /// at `layers` (`layers.len() × dflash_streams_per_layer() × dim` f32/row). Ignored when `None` or when
    /// `dflash_extract_layers()` returns `None`.
    fn verify_block(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String>;

    /// Like [`verify_block`](Self::verify_block) but returns per-position SAMPLED
    /// tokens (sample `s_i ~ p_T(top_k,top_p)` from the target logits) instead of
    /// argmax. For a point-mass n-gram draft this makes the shared
    /// `accept_greedy_prefix(draft, picks)` flow faithful temp-T speculation:
    /// "accept the guess iff it equals the target sample" is exactly
    /// distribution-preserving (the committed token is always the target sample).
    /// Same snapshot CONTRACT as `verify_block`.
    ///
    /// Default: `Err` — a target that has NOT implemented sampled verify must
    /// never silently fall back to greedy (that would decode temp>0 at argmax).
    /// The drafter's `requires_greedy()`/`build_speculator` gate is what keeps a
    /// temp>0 request off this path for such a target; the `Err` is the
    /// belt-and-suspenders guard if one ever slips through.
    #[allow(clippy::too_many_arguments)]
    fn verify_block_sampled(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>, String> {
        let _ = (gpu, block, position, scratch, temp, top_p, top_k, rng_state);
        Err("verify_block_sampled: this target does not support sampled verify".into())
    }

    /// Policy-row hook of the sampled interleaved verify: forward row `row`
    /// of `block` (`block[row]` at `position + row`) and return its FULL
    /// target logits in `logits` (replaced, allocation reused), so the caller
    /// builds the target distribution `p_row` under the request's logit policy
    /// (`apply_logit_policy_cpu`, top-k/top-p/min-p) and runs the rejection
    /// walk. Rows are forwarded lazily and strictly in order from 0, only up
    /// to the row the walk's verdict reads: a rejected draft is never
    /// forwarded, so the target consumes exactly the committed rows. Row `i`'s
    /// feature row goes to `capture` row `i`. The walk is then closed by
    /// [`commit_prefix`](Self::commit_prefix) with `accept_len + 1` rows
    /// forwarded; the same snapshot CONTRACT as `verify_block` applies, but a
    /// target that never forwards a rejected row needs none.
    ///
    /// Default: `Err` — a target without a logits row must never fall back to
    /// an argmax verify at temp>0.
    #[allow(clippy::too_many_arguments)]
    fn verify_row_logits(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        row: usize,
        scratch: &mut dyn SpecScratch,
        capture: &GpuTensor,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        let _ = (gpu, block, position, row, scratch, capture, logits);
        Err("verify_row_logits: this target does not expose per-row verify logits".into())
    }

    /// Fix target state to reflect exactly the committed prefix
    /// `block[..accept_len + 1]` (after [`verify_block`](Self::verify_block)
    /// over-advanced it by `block.len()`). Cases:
    /// - full accept (`accept_len == block.len() - 1`): no-op — verify already
    ///   left state at the right position;
    /// - recurrent + partial: restore the snapshot saved in `scratch` (incl. the
    ///   s_ef residual) and replay `block[..accept_len + 1]` with the SAME batched
    ///   forward `verify_block` used (numerics must match the accepted argmax);
    /// - stateless + partial: no-op — the accepted-prefix KV the verify wrote is
    ///   already correct, and the rejected tail is overwritten by the next verify.
    fn commit_prefix(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        accept_len: usize,
        position: usize,
        scratch: &mut dyn SpecScratch,
    ) -> Result<(), String>;

    /// The target's EOS token id (for the daemon's decode-loop terminator check).
    fn eos_token(&self) -> u32;

    /// The target's usable context capacity (decode-loop overflow guard).
    fn ctx_capacity(&self) -> usize;

    /// Once per request, after the speculator's prefill and before the first
    /// decode window: map the target's context-growing state ahead for a
    /// decode from `position` that may emit `remaining_new_tokens` more
    /// tokens, with windows writing up to `max_draft_rows` rows past the
    /// seed. Best effort (implementations log and swallow failure); default
    /// no-op, as [`crate::arch_model::ArchModel::map_ahead_for_decode`].
    fn map_ahead_for_decode(
        &mut self,
        _gpu: &mut Gpu,
        _position: usize,
        _remaining_new_tokens: usize,
        _max_draft_rows: usize,
    ) {
    }

    /// The target's KV cache, but ONLY for arches that store KV in the shared
    /// [`crate::llama::KvCache`] (qwen35 `ModelSlot`, llama `LlamaBundle`).
    /// Arches with their own KV representation (e.g. qwen2's `Qwen2State`)
    /// return `None` (the default). Keeping it `Option` is what lets a `Qwen2State`-backed target implement `SpecTarget` at all
    /// (it has no `llama::KvCache` to hand back).
    fn kv_cache_mut(&mut self) -> Option<&mut crate::llama::KvCache> {
        None
    }

    // ── DFlash drafter primitives (default no-op) ───────────────────────────
    //
    // These let a hidden-conditioned drafter (DFlash / EAGLE) be built on top of
    // ANY dense-attention target without arch-specific coupling. The default
    // implementations return `None` / `Err` so that `build_speculator`'s DFlash
    // arm declines gracefully on targets that don't expose hidden states (e.g.
    // minimax, cohere2moe). A target that DOES expose them (llama, qwen3) overrides
    // both `dflash_extract_layers` (returning the layer ids) and captures hidden
    // rows into `hidden_out` inside `spec_advance` / `verify_block` (Task 2b).

    /// The layer indices whose residual hidden states the drafter wants captured,
    /// in order. When `Some(layers)`, the target should, on each processed
    /// position, append `layers.len() × dflash_streams_per_layer() × dim` f32 values to the `hidden_out` sink
    /// passed to [`spec_advance`](Self::spec_advance) / [`verify_block`](Self::verify_block).
    ///
    /// `None` (default) means this target cannot feed a hidden-conditioned drafter.
    fn dflash_extract_layers(&self) -> Option<&[usize]> {
        None
    }

    /// Hidden rows the target captures per extract layer per position (default
    /// 1: one `dim`-wide residual row per layer; a target whose residual has
    /// several streams either averages them down to 1 or exposes all of them).
    /// A feature row is `layers.len() × dflash_streams_per_layer() × dim` F32,
    /// layer-major in [`set_dflash_extract_layers`](Self::set_dflash_extract_layers)
    /// order, then stream-major, then hidden. A hidden-conditioned drafter
    /// refuses a target whose value differs from its own
    /// `target_streams_per_layer`.
    fn dflash_streams_per_layer(&self) -> usize {
        1
    }

    /// Apply the target's lm_head to `n` rows of residual hidden states
    /// (shape `[n, dim]`, stored row-major) on `gpu`, returning `n × vocab`
    /// host-side logits (not argmax), so the caller has access to the full
    /// distribution for sampling. Returns `Err` by default.
    fn lm_head_logits(
        &mut self,
        _gpu: &mut Gpu,
        _hidden_rows: &GpuTensor,
        _n: usize,
    ) -> Result<Vec<f32>, String> {
        Err("target does not expose lm_head over hidden".into())
    }

    /// [`lm_head_logits`](Self::lm_head_logits) left on the device: a
    /// non-owning `[n, vocab]` F32 view of the target's logit scratch, valid
    /// until the target's next forward or head call. Returns `Err` by default.
    fn lm_head_logits_device(
        &mut self,
        _gpu: &mut Gpu,
        _hidden_rows: &GpuTensor,
        _n: usize,
    ) -> Result<GpuTensor, String> {
        Err("target does not expose a device lm_head over hidden".into())
    }

    /// A ranked draft head: enqueue the per-row top-`k` of the target's head over `n` hidden
    /// rows into `ids` (`[n, k]` i32 stored in an F32 tensor) and `vals` (`[n, k]` F32), the
    /// result [`lm_head_logits_device`](Self::lm_head_logits_device) followed by the raw top-K
    /// of each row would give, without reading the whole head. `Ok(true)`: enqueued. A row the
    /// ranked head cannot certify carries `-1` in its first id, and the caller then falls back
    /// to the dense logits for the window. `Ok(false)` (the default): this target has no ranked
    /// head, nothing was enqueued, the caller takes the dense logits.
    fn lm_head_topk_ranked_device(
        &mut self,
        _gpu: &mut Gpu,
        _hidden_rows: &GpuTensor,
        _n: usize,
        _k: usize,
        _ids: &GpuTensor,
        _vals: &GpuTensor,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Like [`verify_block`](Self::verify_block), but returns the FULL per-position
    /// target logits (`block.len() × vocab`, row-major) instead of the per-position
    /// argmax. The caller uses the full logits to draw from the target distribution
    /// (e.g. distribution-exact sampling at temp>0).
    ///
    /// Same contract as `verify_block` otherwise: snapshots whatever
    /// [`commit_prefix`](Self::commit_prefix) needs *before* advancing, leaves
    /// target state advanced by `block.len()`, and captures per-extract-layer
    /// residual hidden into `hidden_out` when `Some` and
    /// [`dflash_extract_layers`](Self::dflash_extract_layers) is `Some`.
    ///
    /// Returns `Err` by default.
    fn verify_block_logits(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        _position: usize,
        _scratch: &mut dyn SpecScratch,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>, String> {
        Err("target does not expose verify_block_logits".into())
    }

    /// How this load verifies the speculative windows of a request that is `sampled` (or
    /// greedy) so the request keeps the AR model's output: a drafter calls it per window, before
    /// it sizes the block. Default: the ordinary verify.
    fn verify_rows(&self, sampled: bool) -> VerifyRows {
        let _ = sampled;
        VerifyRows::Ordinary
    }

    /// Latch the row-exact verify of [`VerifyRows::Exact`] (`on`) for every target forward that
    /// follows (the verify, a rollback replay, a terminal repair), returning the prior latch. The
    /// caller restores the prior value on every exit, success or error. Default: no latch.
    fn set_exact_rows(&mut self, on: bool) -> bool {
        let _ = on;
        false
    }

    /// One committed target row: feed `token` at `position` (a drafter's
    /// one-row step, whose row is always kept), capture its feature row into
    /// `hidden_out` as [`verify_block`](Self::verify_block) does, and return
    /// its argmax, or its full logits when `want_logits`. Leaves the target at
    /// `position + 1` with no verify outstanding. Since nothing is rolled back,
    /// a target may skip the snapshot a verify takes; on `Err` the target
    /// state is then undefined and the caller resets it (as it does on any
    /// failed spec step). Default: a one-row verify plus
    /// [`commit_prefix`](Self::commit_prefix).
    fn commit_row(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
        want_logits: bool,
    ) -> Result<RowPick, String> {
        let block = [token];
        let pick = if want_logits {
            RowPick::Logits(self.verify_block_logits(gpu, &block, position, scratch, hidden_out)?)
        } else {
            let picks = self.verify_block(gpu, &block, position, scratch, hidden_out)?;
            RowPick::Argmax(*picks.first().ok_or("verify returned no pick")?)
        };
        self.commit_prefix(gpu, &block, 0, position, scratch)?;
        Ok(pick)
    }

    /// [`commit_row`](Self::commit_row) with `want_logits`, into caller-owned
    /// storage: `logits` is replaced by the row's full logits, reusing its
    /// allocation, and the feature row is appended to `hidden_out`, which a
    /// drafter may point straight at its own feature log. A target that can
    /// enqueue both readbacks and wait once overrides it. Default: the
    /// allocating [`commit_row`](Self::commit_row).
    fn commit_row_logits(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        match self.commit_row(gpu, token, position, scratch, hidden_out, true)? {
            RowPick::Logits(row) => {
                *logits = row;
                Ok(())
            }
            RowPick::Argmax(_) => Err("commit_row returned an argmax for a logits request".into()),
        }
    }

    /// Like [`verify_block`](Self::verify_block), but captures the per-position
    /// extract-layer residual hidden into the caller-owned GPU buffer
    /// `hidden_gpu` (position-major `[n_pos × dflash_extract_layers().len() ×
    /// dflash_streams_per_layer() × dim]` F32) instead of a host `Vec` — keeping the DSpark accepted-prefix-
    /// hidden reuse entirely on-device (no D2H+H2D per window; ~free on UMA, a
    /// real saving on a discrete-VRAM GPU).
    ///
    /// Returns `(per-position argmax, captured)`. `captured` is `true` iff all
    /// `block.len()` positions' hidden were written to `hidden_gpu`; a target
    /// with no extract layers configured returns `false` and leaves
    /// `hidden_gpu` untouched, and the caller re-bootstraps the next window.
    /// `hidden_gpu` must be
    /// `≥ block.len() × dflash_extract_layers().len() × dflash_streams_per_layer() × dim` F32.
    ///
    /// Same snapshot/advance contract as [`verify_block`](Self::verify_block).
    /// Returns `Err` by default (target has no GPU-resident hidden capture).
    #[allow(clippy::too_many_arguments)]
    fn verify_block_capture_gpu(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        _position: usize,
        _scratch: &mut dyn SpecScratch,
        _hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        Err("target does not expose verify_block_capture_gpu".into())
    }

    /// Sampled (temp>0) counterpart of
    /// [`verify_block_capture_gpu`](Self::verify_block_capture_gpu): the target
    /// SAMPLES `t_i ~ p_T(temp, top_p, top_k)` per position (advancing `rng`)
    /// instead of taking argmax, still capturing the per-position hidden into
    /// `hidden_gpu`. Returns `(per-position sampled tokens, captured)`.
    ///
    /// For a point-mass drafter, `accept_greedy_prefix(drafts, picks)` on these
    /// sampled `picks` is exactly distribution-preserving temp-T speculation (the
    /// committed token is always the target sample). Same snapshot contract as
    /// the greedy variant, but `captured == true` only guarantees rows
    /// `0..=r` where `r` is the first position whose sample differs from the
    /// next drafted token (or the last row): a target may stop at that
    /// rejection (llama's per-token fallback does), leaving later rows
    /// unwritten. Rows `0..=r` are the seed plus the accepted drafts, the only
    /// rows a caller may read. Returns `Err` by default.
    #[allow(clippy::too_many_arguments)]
    fn verify_block_sampled_capture_gpu(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        _position: usize,
        _scratch: &mut dyn SpecScratch,
        _temp: f32,
        _top_p: f32,
        _top_k: usize,
        _cactus_delta: f32,
        _rng_state: &mut u64,
        _hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        Err("target does not expose verify_block_sampled_capture_gpu".into())
    }

    /// Look up the target's embedding row for `token_id`, dequantized to F32
    /// (length `dim`). Used by hidden-conditioned drafters to obtain the noise
    /// embedding broadcast across masked block positions. Returns `Err` by default.
    fn embed_row(&mut self, _gpu: &mut Gpu, _token_id: u32) -> Result<Vec<f32>, String> {
        Err("target does not expose embed_row".into())
    }

    /// Look up `token_ids` and write their F32 embedding rows (`[token_ids.len(), dim]`)
    /// directly into device buffer `out`, avoiding any DtoH/HtoD round-trip.
    /// Returns `Ok(true)` if written on-device, or `Ok(false)` to fall back to `embed_row`.
    fn embed_rows_device(
        &mut self,
        _gpu: &mut Gpu,
        _token_ids: &[u32],
        _out: &GpuTensor,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Like [`verify_block`](Self::verify_block), but leaves the newly captured
    /// extract-layer features in the target's own GPU capture buffer
    /// ([`Self::dflash_capture_device`]) instead of downloading them to a host `Vec<f32>`.
    /// Returns `Ok(None)` when unsupported (caller falls back to `verify_block`).
    fn verify_block_keep_capture_device(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        _position: usize,
        _scratch: &mut dyn SpecScratch,
    ) -> Result<Option<Vec<u32>>, String> {
        Ok(None)
    }

    /// Device buffer holding the most recently captured DFlash2 feature rows
    /// (`[rows, feature_width]` F32) written by [`Self::verify_block_keep_capture_device`].
    fn dflash_capture_device(&self) -> Option<&GpuTensor> {
        None
    }

    /// Configure which residual-hidden layer indices the target captures into
    /// the `hidden_out` sink of [`spec_advance`](Self::spec_advance) /
    /// [`verify_block`](Self::verify_block). Called by a hidden-conditioned drafter
    /// at build time so capture indices match its `fc` expectation. Default no-op
    /// for targets that do not expose hidden states (their [`dflash_extract_layers`](Self::dflash_extract_layers)
    /// stays `None`).
    fn set_dflash_extract_layers(&mut self, _layers: Vec<usize>) {}

    /// The drafter reads only the last `rows` rows of the `hidden_out` sink
    /// of [`spec_advance`](Self::spec_advance): the target may drop leading
    /// rows of the sink while it appends, keeping at least `rows` (the drafter
    /// re-derives its base from the end position). Default: keep every row.
    fn set_dflash_feature_window(&mut self, _rows: usize) {}

    /// The measured spec → AR break-even line of a DFlash2 drafter on this
    /// target and device (`draft_quantized`: the draft carries MQ weights),
    /// in AR decode steps per spec cycle ([`crate::spec_retire::BreakEven`]).
    /// `Some` also arms the drafter's AR step, so a request whose drafts do
    /// not pay continues as plain AR. Default `None`: no measured line, the
    /// drafter never retires.
    fn dflash_retire_break_even(
        &self,
        _gpu: &Gpu,
        _draft_quantized: bool,
    ) -> Option<crate::spec_retire::BreakEven> {
        None
    }

    /// Roll back a verify whose window will not reach
    /// [`commit_prefix`](Self::commit_prefix) (the drafter failed after the
    /// verify ran): restore whatever the verify snapshotted into `scratch`.
    /// A no-op when no verify is outstanding. Default: nothing to restore.
    fn abandon_verify(
        &mut self,
        _gpu: &mut Gpu,
        _scratch: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Roll the target back to the start `position` of the window the last
    /// [`commit_prefix`](Self::commit_prefix) committed and re-run `replay`,
    /// a prefix of that window's committed tokens (a terminal stop inside
    /// the window, [`Speculator::repair_terminal_prefix`]). Valid only
    /// before the next verify, advance or reset. `Ok(false)`: no window is
    /// retained or it does not match; the target is unchanged. Default:
    /// nothing retained.
    fn repair_committed_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _scratch: &mut dyn SpecScratch,
        _position: usize,
        _replay: &[u32],
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Capture the target's residual hidden states at `layers` for a freshly-
    /// committed `seed` token at absolute `position`, returning the concatenated
    /// `[layers.len() * hidden]` F32 vector (the DSpark `main_hidden`).
    ///
    /// The generic [`crate::dspark_core::DsparkDrafter`] calls this once per
    /// window (the "bootstrap" forward) to materialise the seed's hidden before
    /// the DSpark draft block runs. The target runs a 1-token forward with capture
    /// armed at `layers`, assembles the concat, and returns it. The generic drafter
    /// then uploads it to GPU for [`crate::dspark_core::DsparkBody::draft_block`].
    ///
    /// Default: returns `Err` (unsupported). Targets that provide a DSpark body
    /// (deepseek4, qwen3) override this in Tasks 5 / 9.
    fn capture_seed_main_hidden(
        &mut self,
        _gpu: &mut Gpu,
        _seed: u32,
        _position: usize,
        _layers: &[usize],
    ) -> Result<Vec<f32>, String> {
        Err("capture_seed_main_hidden: target does not support DSpark capture".to_string())
    }

    /// [`spec_advance`](Self::spec_advance) (never resetting) that streams
    /// every processed row's DSpark feature row to the device instead of a
    /// host `Vec`: the target writes up to `sink.rows_capacity()` consecutive
    /// rows (`dflash_extract_layers().len() × dflash_streams_per_layer() × dim`
    /// F32 each, position-major, as
    /// [`verify_block_capture_gpu`](Self::verify_block_capture_gpu)) into
    /// `sink.chunk()`, then calls `sink.on_rows(gpu, start, rows)` before
    /// reusing the chunk. Rows arrive in order and contiguously from
    /// `start_pos`, covering every token of `tokens` on `Ready`; an abort
    /// delivers no row past the abort point. The committed DSpark binding
    /// ([`crate::dspark_core::DsparkCommittedBody`]) uses it for prefill and
    /// forced advance. Default: unsupported.
    fn spec_advance_taps_gpu(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _start_pos: usize,
        _abort: &dyn Fn() -> bool,
        _sink: &mut dyn SpecTapSink,
    ) -> Result<SpecAdvance, String> {
        Err("spec_advance_taps_gpu: target does not stream DSpark taps".to_string())
    }

    /// Rows the target needs [`SpecTapSink::rows_capacity`] to hold so that
    /// [`spec_advance_taps_gpu`](Self::spec_advance_taps_gpu) can keep its own
    /// forward partition (a blocked prefill whose rows must be forwarded in the
    /// blocks the untapped path uses). The committed DSpark binding sizes its
    /// tap chunk to at least this. Default `0`: no requirement.
    fn spec_tap_chunk_rows(&self, _gpu: &Gpu) -> usize {
        0
    }

    /// Verify-engine hint for the NEXT verify window(s), set by a drafter
    /// whose candidates are expected to be accepted in long runs (a verbatim
    /// copy window): `true` lets a target that owns an exact batched N-row
    /// engine verify the whole block in one pass instead of walking it row by
    /// row; `false` (the state every window starts from) is the target's own
    /// default engine. The hint never changes which rows are verified or what
    /// they compute (the engine must be bitwise the default's), only what the
    /// window costs. Default: ignored (a target with one engine).
    fn set_batched_verify(&mut self, _on: bool) {}
}

/// Device destination of [`SpecTarget::spec_advance_taps_gpu`].
pub trait SpecTapSink {
    /// The chunk the target writes feature rows into, row 0 first.
    fn chunk(&self) -> &GpuTensor;
    /// Rows the chunk holds.
    fn rows_capacity(&self) -> usize;
    /// Consume chunk rows `[0, rows)`, the rows of positions
    /// `[start, start + rows)`.
    fn on_rows(&mut self, gpu: &mut Gpu, start: usize, rows: usize) -> Result<(), String>;
}

/// RAII borrow of the spec-decode target as `&mut dyn SpecTarget`, dispatched
/// per-arch by the loader's `spec_target_guard()`.
///
/// The guard restores any moved-out model state on Drop — the qwen35 arm moves
/// its bundle out of `ModelState`, reopens its `HfqFile`, and rebuilds the bundle
/// on *every* exit path (return / `?` / panic), which is what structurally
/// eliminates the #462 cross-request state-bleed class; a pure-attention arm
/// borrows its bundle in place (no reopen needed). `generate_dflash` only ever
/// sees `Box<dyn SpecTargetGuard>` and never learns which arch it drives — this
/// folds the old hand-written `SpecSlotGuard` enum into a single trait object.
pub trait SpecTargetGuard {
    /// Borrow the target. The qwen35 arm opens its `HfqFile` lazily on first
    /// call (an AR-only caller never pays the mmap); a reopen failure returns
    /// `Err` with the bundle still parked for `Drop` to restore, so `m.state` is
    /// never left `None`.
    fn slot(&mut self) -> Result<&mut dyn SpecTarget, String>;
}

/// In-place spec-target borrow for arches whose bundle *is* a [`SpecTarget`]
/// directly — the pure-attention family (LLaMA / plain Qwen3, Qwen2, DeepSeek V4).
/// Unlike qwen35 there is no `HfqFile` to reopen and nothing to move out of
/// `ModelState`: the `&mut` is held for the guard's life and released on `Drop`
/// like any borrow, with no restore step. Generic over the bundle type so this
/// single impl replaces the per-arch `LlamaSlotGuard` / `Qwen2SlotGuard` /
/// `Deepseek4SlotGuard` (which differed only by bundle type).
pub struct InPlaceGuard<'m, B: SpecTarget> {
    pub bundle: &'m mut B,
}

impl<B: SpecTarget> SpecTargetGuard for InPlaceGuard<'_, B> {
    fn slot(&mut self) -> Result<&mut dyn SpecTarget, String> {
        Ok(&mut *self.bundle as &mut dyn SpecTarget)
    }
}

/// Erased, arch-specific verify scratch owned by a model-free speculator.
///
/// The concrete scratch (qwen35: `VerifyScratch` + `DeltaNetSnapshot` + s_ef
/// backup + hidden ring; llama: lm_head/argmax buffers) is crate-local to each
/// arch and this crate depends on none of them — so it is threaded through the
/// trait erased, mirroring [`SpecGrammar`]. The arch's [`SpecTarget`] impl
/// recovers it via `scratch.as_any_mut().downcast_mut::<T>()`.
pub trait SpecScratch {
    /// Downcast hook for the owning [`SpecTarget`] impl.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    /// Release all GPU buffers the scratch owns. Explicit because `GpuTensor` /
    /// `DeviceBuffer` have no `Drop` in this codebase — a bare `drop` of the box
    /// would orphan device memory. Called from the speculator's `free`.
    fn free(self: Box<Self>, gpu: &mut Gpu);

    /// Forget per-window state that names target state a reset discarded
    /// (an outstanding verify ticket). Default: nothing to forget.
    fn clear(&mut self) {}
}

/// Outcome of [`SpecTarget::commit_row`]: the row's argmax, or its full
/// `vocab` logits.
#[derive(Debug, Clone)]
pub enum RowPick {
    Argmax(u32),
    Logits(Vec<f32>),
}

/// How a target's speculative windows for one request class keep the AR model's output
/// ([`SpecTarget::verify_rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyRows {
    /// The ordinary verify.
    Ordinary,
    /// Row-exact windows, each the AR model's rows: at most `max_rows` rows (the seed
    /// included) per window, every target forward of the window under
    /// [`SpecTarget::set_exact_rows`].
    Exact { max_rows: usize },
    /// No multi-row window of this class keeps the AR model's output on this load: the drafter
    /// steps one row (the AR decode) at a time.
    Refused,
}

/// Outcome of [`SpecTarget::spec_advance`].
#[derive(Debug, Clone)]
pub enum SpecAdvance {
    /// Advanced to the end. `last_argmax` is the greedy token at the final
    /// position (the first decode seed on prefill when sampling is disabled;
    /// ignored on replay). `last_logits`, when `Some`, is the host-side vocab
    /// row already materialized for that position so a sampling-capable
    /// speculator can draw the first token without a second D2H / lm_head pass.
    /// Targets that only expose a GPU argmax leave it `None`.
    Ready {
        last_argmax: u32,
        last_logits: Option<Vec<f32>>,
    },
    /// Client cancelled mid-advance; the target reset its own state.
    Aborted,
}

/// Erased grammar-mask interface for tool-call-constrained spec-decode.
///
/// The concrete per-arch grammar `Matcher` types
/// (`hipfire_arch_qwen35::grammar`, `hipfire_arch_deepseek4::grammar`) are
/// crate-local and distinct, and this crate depends on neither — so grammar is
/// threaded through the trait as an erased `&mut dyn SpecGrammar`, not a shared
/// concrete struct (a shared struct would invert the crate dependency graph; an
/// associated type would break `Box<dyn Speculator>`). Marker for now; the
/// mask-fill / accept method set will be defined when a grammar-consuming
/// drafter (MTP / EAGLE) first needs it. `DflashSpeculator` ignores grammar —
/// qwen35 enforces tool-call grammar post-hoc in the daemon.
///
/// `as_any_mut` lets an in-step grammar consumer (the deepseek4 MTP drafter)
/// downcast the erased handle back to its concrete arch grammar type
/// (`hipfire_arch_deepseek4::mtp_speculator::Deepseek4SpecGrammar`) to reach the
/// `Matcher` + decoded-vocab + mask the fused grammar step needs.
pub trait SpecGrammar {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Outcome of [`Speculator::prefill`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefillOutcome {
    /// Prompt prefilled; `first_token` is the target's next-token draw at the
    /// last prompt position (the seed for the first decode window). At temp≈0
    /// this is the historical argmax; at temp>0 a sampling-capable speculator
    /// MUST draw from the target distribution configured via [`Speculator::configure_request`].
    Ready { first_token: u32 },
    /// Client cancelled mid-prefill. The caller resets conversation state and
    /// emits the aborted/done events; the slot guard restores the target bundle.
    Aborted,
}

impl PrefillOutcome {
    /// The seed of a prefill whose caller never aborts (oracles, tests);
    /// an abort there is an error.
    pub fn into_first_token(self) -> Result<u32, String> {
        match self {
            PrefillOutcome::Ready { first_token } => Ok(first_token),
            PrefillOutcome::Aborted => Err("prefill aborted".into()),
        }
    }
}

/// Live post-reset evidence for serve-fault-inject / parity snapshots.
///
/// Produced only by Speculators that own DFlash-style scratch. Snapshot writers
/// MUST treat missing evidence (`None` from [`Speculator::reset_state_evidence`])
/// as fail-closed dirty — never invent clean from host vestigial checkpoint rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecResetEvidence {
    /// Drafter-local scratch is empty (thlog watermarks zero; host shadow empty).
    pub drafter_reset: bool,
    /// Divergent-render / live checkpoint ring is empty.
    pub checkpoint_empty: bool,
}

/// A speculative-decode drafter+verifier, owned by the loaded model behind a
/// `Box<dyn Speculator>`. The daemon's decode loop holds `&mut dyn Speculator`
/// and is agnostic to whether the impl is a DFlash chain, an MTP head, or a
/// future n-gram / EAGLE drafter — K, budget, and block width are all resolved
/// at build time and stored inside the impl.
pub trait Speculator {
    /// Prefill the prompt: seed the target's hidden state (advancing its KV +
    /// recurrent state) and prime the drafter's cached target-hidden buffer,
    /// returning the target's first token. `prefill_tokens` is the suffix to
    /// seed on a cache hit (from `prefill_start`) or the full prompt on a miss;
    /// `prompt_tokens` is the full rendered prompt (used to size the drafter
    /// cursor). `resume_from`, when set, drops the drafter projection cursor to a
    /// divergent-render checkpoint position.
    #[allow(clippy::too_many_arguments)]
    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt_tokens: &[u32],
        prefill_tokens: &[u32],
        prefill_start: usize,
        cache_hit: bool,
        resume_from: Option<usize>,
        abort: &dyn Fn() -> bool,
    ) -> Result<PrefillOutcome, String>;

    /// Opt the NEXT [`Self::prefill`] into a two-stage transaction: the first
    /// token and all trunk state are final when it returns, while a bounded
    /// tail of drafter-private prompt work may stay owed until
    /// [`Self::finish_prefill`]. One-shot (consumed by that prefill). Callers
    /// that never opt in keep the original contract: `prefill` returns with
    /// nothing owed. Default: no-op.
    fn defer_prefill_tail(&mut self, _on: bool) {}

    /// Settle the work a deferring [`Self::prefill`] left owed. Idempotent;
    /// default `Ok(())` (nothing owed). Call it as soon as the first token's
    /// bytes are on the wire and before any further use of the speculator.
    fn finish_prefill(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Whether this speculator's verify is distribution-correct at temp>0 (so the
    /// daemon may route temp>0 requests through it for the spec speedup). Default
    /// `false` — greedy-only drafters keep temp>0 on the AR sampler, and a
    /// drafter that samples through the chain route signals that with
    /// `requires_greedy() == false` instead. The target-generic DFlash chain
    /// (SpecInfer naive sampling) returns `true` for a temperature-only verify;
    /// DFlash2 selector-chain and sampled MTP also return `true`, and route
    /// selection consults [`Self::supports_chain_nucleus_verify`] to allow
    /// user-explicit top_p/top_k.
    fn supports_temp_verify(&self) -> bool {
        false
    }

    /// Whether chain-mode verify faithfully applies user-explicit top_p/top_k
    /// nucleus sampling (DFlash2 candidate-selector rejection sampling).
    /// Distinct from [`Self::supports_temp_verify`]: a speculator that reports
    /// that flag alone honors temperature only and must refuse non-temperature
    /// controls at the route gate. Default `false`.
    fn supports_chain_nucleus_verify(&self) -> bool {
        false
    }

    /// Whether a sampled verify applies [`SpecRequestConfig::cactus_delta`]
    /// through the shared CACTUS rule ([`crate::spec_sampling::verify_cactus_draft`]
    /// or its dense twin). The engine loop does not speculate a request with
    /// a delta on a drafter that returns `false`. Default `false`.
    fn supports_cactus(&self) -> bool {
        false
    }

    /// Short, human-readable drafter identity for per-request debug output
    /// (e.g. "dspark", "mtp", "dflash", "ngram"). The daemon logs this at
    /// request end so it's unambiguous which drafter actually ran (several
    /// drafters share the same generate function). Default "spec".
    fn name(&self) -> &'static str {
        "spec"
    }

    /// Run one acceptance window starting from `seed` at absolute `position`.
    /// `target` is the borrowed verifier; `emitted` is the prior committed
    /// tokens (repeat-penalty / n-gram context); `grammar` constrains both the
    /// draft and verify logits (`None` = unconstrained). `temp` is the request
    /// sampling temperature — ignored by greedy-only drafters; sampled verifiers
    /// use it for their distribution-preserving accept at temp>0.
    ///
    /// `max_emit` is the remaining client-visible output budget (`max_tokens -
    /// generated`). Implementations MUST NOT verify/commit more tokens than this
    /// budget can absorb: shrink the draft window (and accept walk) so
    /// `emit.len() <= max_emit` before GPU/KV/drafter state advances past that
    /// prefix. Callers pass `usize::MAX` when uncapped (benches).
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
        grammar: Option<&mut dyn SpecGrammar>,
        temp: f32,
        max_emit: usize,
    ) -> Result<SpecStep, String>;

    /// Advance the target over a pending-seed GPU transaction (forced
    /// continuation or terminal flush) while keeping drafter-local per-position
    /// state in sync.
    ///
    /// Daemon callers pass the **commit** slice from `SpecPendingSeedTx`:
    /// - forced suffix: optional current pending seed (omitted when
    ///   non-committable, e.g. DS4 empty-event EOS) then `forced[..n-1]`
    ///   (last forced stays the unprocessed next seed);
    /// - terminal flush: `[pending_seed]` exactly once before host bake.
    ///
    /// The plain [`SpecTarget::spec_advance`] moves KV + recurrent state only and
    /// performs no hidden extraction, so a drafter that caches one row of target
    /// hidden state per position would be left with an UNWRITTEN hole at the
    /// forced positions — uninitialized memory, i.e. NaN, which poisons every
    /// later draft forward and silently collapses acceptance to zero for the rest
    /// of the session (it also survives a prompt-cache HIT).
    ///
    /// Returns `true` when the speculator advanced the target itself (the caller
    /// must then NOT also call `spec_advance` — the recurrent state would advance
    /// twice). Default returns `false`: no drafter-local per-position state, so
    /// the caller's plain advance is correct and this is byte-identical to the
    /// pre-hook behavior.
    fn on_forced_advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start_pos: usize,
        abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        let _ = (gpu, target, tokens, start_pos, abort);
        Ok(false)
    }

    /// Whether [`Self::ar_step`] is implemented. The spec-retire policy
    /// ([`crate::spec_retire`]) only arms for speculators that can continue a
    /// request as plain AR.
    fn supports_ar_step(&self) -> bool {
        false
    }

    /// One target-only token for a request the spec-retire policy retired:
    /// feed `seed` at absolute `position` through the target, keep
    /// drafter-local per-position state in sync (a later request that hits
    /// this prompt cache drafts from those rows), and return the next token:
    /// the target's argmax, or for a sampled request on a speculator with
    /// [`Self::supports_sampled_ar_step`] a draw from the request's sampling
    /// law. No draft runs. `emitted` is the committed generation so far with
    /// the pending `seed` last, as [`Self::step`] receives it: the penalty
    /// history of a speculator that [`Self::supports_penalties`].
    fn ar_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
    ) -> Result<u32, String> {
        let _ = (gpu, target, position, seed, emitted);
        Err(format!("{}: speculator has no AR step", self.name()))
    }

    /// Whether this speculator reproduces AR under non-neutral
    /// repeat/presence/frequency penalties: every verify row (and the AR
    /// step) is penalized against `suffix_W(history || emitted || earlier
    /// drafts)` with AR's own arithmetic, `history` being the prompt unless
    /// [`SpecRequestConfig::penalty_generated_only`]. Route selection admits
    /// a penalized request to a speculator only when this is `true`.
    /// Default `false`: the speculator refuses or ignores penalties.
    fn supports_penalties(&self) -> bool {
        false
    }

    /// Whether [`Self::ar_step`] samples a temperature > 0 request with the
    /// request's own law (so the spec-retire policy may retire a sampled
    /// request). Default: greedy AR steps only.
    fn supports_sampled_ar_step(&self) -> bool {
        false
    }

    /// The drafter's measured spec → AR break-even line for this target
    /// ([`crate::spec_retire::BreakEven`]; `HIPFIRE_SPEC_RETIRE` overrides it).
    /// `None`: the shared [`crate::spec_retire::DEFAULT_BREAK_EVEN`].
    fn retire_break_even(&self) -> Option<crate::spec_retire::BreakEven> {
        None
    }

    /// Whether a request with no `HIPFIRE_SPEC_RETIRE` and no measured line
    /// ([`Self::retire_break_even`] `None`) retires on the shared
    /// [`crate::spec_retire::DEFAULT_BREAK_EVEN`]. `false`: it never retires
    /// (the Inkling-2 routes, DFlash 2 and DSpark, which have no default line).
    fn retires_on_default_line(&self) -> bool {
        true
    }

    /// Whether a window that ends on an accepted EOS draft (no bonus) leaves
    /// that EOS row on the target: the window then ran `accepted + 1` rows, one
    /// more than its emitted tokens need. The engine trims that row away, as
    /// the legacy loop of the route does. Default `false`.
    fn commits_accepted_eos_row(&self) -> bool {
        false
    }

    /// Who decides speculate-vs-AR for this speculator's requests
    /// ([`FloorControl`]). Default [`FloorControl::Unsupported`]: a speculator
    /// with an AR step keeps the count-based [`crate::spec_retire`] policy.
    fn floor_control(&mut self) -> FloorControl<'_> {
        FloorControl::Unsupported
    }

    /// A new speculation epoch of the running request (the driver-owned
    /// floor re-armed at a think-close): reset request-local width state
    /// learned before it. Default no-op.
    fn rearm_spec_epoch(&mut self) {}

    /// Repair a terminal that consumed only a strict prefix of the most recent
    /// speculative window. Implementations with a retained pre-window snapshot
    /// restore it and replay only the state-committable prefix, leaving the last
    /// consumed token pending for the caller's normal terminal flush.
    ///
    /// Returns `true` when the resident target and drafter caches are repaired.
    /// The default is unsupported; callers retain the conservative reset path.
    ///
    /// Call it right after observing the window, before any further `step`,
    /// forced advance, prefill, reset or [`Self::configure_request`] on this
    /// speculator: an implementation that retains pre-window state (Qwen4
    /// native MTP) releases it at the next such call. `false` also means "no
    /// retained window" (see [`SpecRequestConfig::stop_sequences`]), not only
    /// "unsupported".
    fn repair_terminal_prefix(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        window_start: usize,
        window_seed: u32,
        consumed: &[u32],
    ) -> Result<bool, String> {
        let _ = (gpu, target, window_start, window_seed, consumed);
        Ok(false)
    }

    /// Rewind drafter-LOCAL state for a fresh conversation. The target's KV /
    /// recurrent state is the daemon's concern (it owns the bundle); this clears
    /// only the drafter's own scratch + checkpoint ring.
    ///
    /// Returns `Err` when any HIP free/memset that must succeed for a clean
    /// drafter fails so production rollback can attest `rolled_back:false`.
    fn reset(&mut self, gpu: &mut Gpu) -> Result<(), String>;

    /// Return to the drafter state of a fresh load after load-time work ran
    /// windows through this speculator (the driver floor's calibration):
    /// everything [`Self::reset`] clears plus the load-scoped state a later
    /// request would otherwise inherit (learned window-kind prices, ring
    /// cursors). The driver floor's snapshot stays. The target's KV /
    /// recurrent state is the caller's, as for [`Self::reset`]. Default:
    /// [`Self::reset`].
    fn reset_to_load(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.reset(gpu)
    }

    /// Rewind drafter-local GPU state for an intra-request strict-prefix
    /// realignment. Request-local policy and telemetry must survive. Stateless
    /// and non-MTP speculators use the ordinary full reset by default.
    fn reset_for_realign(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.reset(gpu)
    }

    /// Live post-reset evidence for serve-fault-inject snapshots.
    ///
    /// `None` means the live Speculator does not expose DFlash-style evidence
    /// (or it is unavailable) — snapshot writers MUST fail closed
    /// (`drafter_reset`/`checkpoint_empty` = false) rather than inventing
    /// clean from host vestigial rings. DFlash overrides with truthful
    /// thlog + checkpoint-ring probes.
    fn reset_state_evidence(&self) -> Option<SpecResetEvidence> {
        None
    }

    /// Snapshot drafter-local recurrent state at `position` for divergent-render
    /// prompt-cache reuse. Default no-op for stateless drafters (n-gram).
    fn checkpoint(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
    ) -> Result<(), String> {
        let _ = (gpu, target, position);
        Ok(())
    }

    /// Restore drafter-local state to the nearest checkpoint `<= position`,
    /// returning the position actually restored to. Default no-op (returns
    /// `position`) for stateless drafters.
    fn rewind_to(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
    ) -> Result<usize, String> {
        let _ = (gpu, target);
        Ok(position)
    }

    /// The drafter's speculation window (DFlash block size / MTP K). The daemon
    /// uses it for capacity checks and the decode-loop overflow guard.
    fn block_size(&self) -> usize;

    /// Proposal margin for an incoming request, before it owns the drafter.
    fn request_block_size(&self, _cfg: &SpecRequestConfig) -> usize {
        self.block_size()
    }

    /// The target's usable context capacity (for the loop overflow guard).
    fn ctx_capacity(&self) -> usize;

    /// Divergent-render checkpoint positions (ascending), for prompt-cache
    /// resume planning. Default empty for drafters with no checkpoint ring.
    fn checkpoint_positions(&self) -> Vec<usize> {
        Vec::new()
    }

    /// `(position, prefix fingerprint)` of every checkpoint in the ring, in the
    /// same order as [`Self::checkpoint_positions`]. The fingerprint is the
    /// one stored when the checkpoint was taken (`0` = not attested); the
    /// resume planner restores only checkpoints whose fingerprint matches the
    /// conversation prefix they would be restored onto. Default empty: a
    /// drafter with no attested ring never resumes.
    fn checkpoint_prefix_hashes(&self) -> Vec<(usize, u64)> {
        Vec::new()
    }

    /// `(len, prefix fingerprint)` of the whole prompt whose prompt-end payload
    /// (sealed target state, last-row logits and the speculator's post-prefill
    /// seed) is complete and resident, `None` otherwise. The fingerprint is
    /// [`crate::checkpoint_pool::prefix_fingerprint`] of the whole prompt. This
    /// is the only authorisation for a planner to reuse a whole rendered
    /// prompt (`start_pos == prompt.len()`, zero prefill rows); an ordinary
    /// [`Self::checkpoint_positions`] entry never is. Default `None`.
    fn prompt_end_checkpoint(&self) -> Option<(usize, u64)> {
        None
    }

    /// The request's user-turn boundary (`prompt_frame::user_turn_resume_boundary`),
    /// `None` when its prompt is not user-terminated. Set before the prompt
    /// prefill; a speculator with a checkpoint ring snapshots there. Default: ignored.
    fn set_turn_boundary(&mut self, _boundary: Option<usize>) {}

    /// Whether the drafter can continue a target restored or continued live
    /// at `start` of `prompt` (a prompt-cache hit). Default `true`. The
    /// session planner falls back to the deepest reuse point it can resume
    /// ([`crate::session_cache::plan_resumable`]).
    fn can_resume_at(&self, _prompt: &[u32], _start: usize) -> bool {
        true
    }

    /// The target session route this drafter resumes on a session-cache hit
    /// (`Ar` for a target-only draft context, `Mtp` when the target's
    /// session state carries the drafter's head). `None` (default): the
    /// drafter does not resume from the target's session cache.
    fn session_route(&self) -> Option<crate::session_cache::SessionRoute> {
        None
    }

    /// Release all GPU buffers the drafter owns. Called from `unload_model`,
    /// so a drafter that forgets to free is a missing-trait-method compile
    /// error rather than a silent VRAM leak.
    fn free(self: Box<Self>, gpu: &mut Gpu);

    /// [`Self::free`] for a mesh unload: a dense-TP drafter owns per-rank
    /// buffers the daemon's single `Gpu` cannot reach.
    fn free_multi(self: Box<Self>, gpus: &mut crate::multi_gpu::Gpus) {
        if let Some(dev) = gpus.devices.first_mut() {
            let _ = dev.bind_thread();
            self.free(dev);
        }
    }

    /// Whether this drafter requires greedy verification (temperature 0).
    /// A greedy-only drafter (n-gram chain, the MTP-via-`Speculator` wrapper)
    /// returns `true`; a sampling-capable drafter (DFlash with lossless rejection
    /// sampling) returns `false`. The daemon dispatch consults this per request:
    /// a temp>0 request may take the spec path only against a drafter that returns
    /// `false`; against a `true` drafter it falls through to AR rather than being
    /// silently decoded greedy.
    fn requires_greedy(&self) -> bool {
        true
    }

    /// Configure per-request sampling for the next acceptance window(s). Called
    /// by the daemon's spec wrapper once before the step loop, threading the
    /// request's resolved [`SpecRequestConfig`] down to the drafter. Default
    /// no-op: a greedy-only drafter ignores it and keeps decoding at argmax. A
    /// sampling-capable drafter stores the config and applies the IDENTICAL
    /// (top_k, top_p, min_p, …) truncation to draft + target inside `step`
    /// (lossless == AR at the same nucleus). `temp <= 0` ⇒ greedy.
    fn configure_request(&mut self, _cfg: SpecRequestConfig) {}

    /// Per-request MTP+ngram counters for the wire done event. Default empty
    /// (all zeros / false) for non-MTP drafters.
    fn request_stats(&self) -> MtpRequestStats {
        MtpRequestStats::default()
    }
    /// Drafter-specific fields of the request's wire done event (an object
    /// the route folds in). Default `None`.
    fn done_fields(&self) -> Option<serde_json::Value> {
        None
    }
    /// Prove no retained speculative IB is in flight before model free.
    /// Default no-op. Drafters that own a retained-PM4 route override this and
    /// return `Err` when quiescence is unknown — the unload path must then
    /// refuse to free any pointer the route may still name.
    fn quiesce(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        Ok(())
    }

    /// Route-proof JSON for a retained-PM4 verify path, when present.
    /// Default `None` for drafters without a retained route.
    fn verify_pm4_report(&self) -> Option<serde_json::Value> {
        None
    }

    /// The concrete drafter, for an arch-owned hand-off of its live state
    /// (continuous-batching promotion of a running request). Default `None`.
    fn drafter_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }

    /// A drafter for one engine window lane
    /// ([`crate::lane_store::LaneDrafter`]): it takes a parked request's
    /// window state from this speculator. `None`: this drafter forks no lane
    /// drafter of its own (n-gram and EAGLE fork through their own paths).
    fn fork_lane(
        &mut self,
        _gpu: &mut Gpu,
    ) -> Option<Result<Box<dyn crate::lane_store::LaneDrafter>, String>> {
        None
    }

    /// Swap the committed draft context of the resident request with `lane`'s
    /// ([`crate::dspark_core::CommittedWindowDrafter`]). `Some(position)`: a
    /// park; the resident context must hold `position` rows, and the resident
    /// starts its next request on `lane`'s context, reset first. `None`: the
    /// swap back of a refused park. Every check runs before the swap. Default:
    /// this speculator has no committed context.
    fn swap_committed_lane(
        &mut self,
        _gpu: &mut Gpu,
        _lane: &mut crate::dspark_core::CommittedLane,
        _position: Option<usize>,
    ) -> Result<(), String> {
        Err("this speculator has no committed draft context".into())
    }

    /// The raw target logit row (full vocabulary, before penalties and
    /// truncation) that produced token `index` of the most recent emission:
    /// index 0 is the prefill's first token right after [`Self::prefill`],
    /// otherwise `index` indexes the last [`Self::step`]'s `emit`. Rows are
    /// kept only for a request configured with
    /// [`SpecRequestConfig::logprobs`]. Default `None`.
    fn token_logits(&self, _index: usize) -> Option<&[f32]> {
        None
    }
}

/// Prefix of the driver-owned floor's exact call-log lines
/// ([`crate::spec_economics::replay_call_log`]).
pub const DRIVER_FLOOR_CALL_PREFIX: &str = "QWEN35_DFLASH_FLOOR_CALL";

/// Where a load's frozen speculate-vs-AR prices came from (the `done`
/// envelope's `floor.source`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorSnapshotSource {
    /// Measured by the load-time calibration, before the load accepted a
    /// request.
    LoadCalibrated,
    /// Read from the install's snapshot store
    /// ([`crate::spec_floor_store`]): an earlier load with the same key
    /// calibrated it.
    Cache,
}

impl FloorSnapshotSource {
    pub fn name(self) -> &'static str {
        match self {
            Self::LoadCalibrated => "load-calibrated",
            Self::Cache => "cache",
        }
    }
}

/// Who decides, per window, whether a request speculates or runs an AR token.
pub enum FloorControl<'a> {
    /// No measured floor: a speculator with an AR step keeps the count-based
    /// [`crate::spec_retire`] policy.
    Unsupported,
    /// The speculator decides inside its own step (Qwen4 native MTP's floor);
    /// the driver arms no retire policy for it.
    Producer,
    /// The driver decides with this load-lifetime floor and price cache. The
    /// speculator's [`SpecStep::proposed`] is the window's verified rows
    /// (seed included), on the same scale as the `full_rows` its
    /// [`DriverFloor`] was built with.
    Driver(&'a mut DriverFloor),
}

/// The driver-owned floor of one speculator: allocated once at speculator
/// build, lives for the load.
#[derive(Clone, Debug)]
pub struct DriverFloor {
    pub floor: crate::spec_economics::FixedFloor,
    /// Wall-time price cells: the load-time calibration's samples, then every
    /// request's, for reports only (no request decides on them).
    pub prices: crate::spec_prices::LoadPrices,
    /// The load's frozen prices ([`Self::freeze_snapshot`]); `None` runs the
    /// count line.
    snapshot: Option<(crate::spec_prices::PinnedPrices, FloorSnapshotSource)>,
    /// The stored entry the snapshot is tied to (read from it or written
    /// from it): deleted once the live prices drift from the snapshot
    /// ([`Self::retire_stale_snapshot`]).
    persisted: Option<crate::spec_floor_store::PersistedSnapshot>,
    /// Verified-row counts (bit `rows`, 0 = AR token, saturating at 127)
    /// already observed on this load: see [`Self::first_use`].
    warm_rows: u128,
}

impl DriverFloor {
    /// A floor for a load whose full block verifies `full_rows` rows.
    /// `call_log` writes the floor's exact call log
    /// ([`DRIVER_FLOOR_CALL_PREFIX`]) on stderr.
    pub fn new(full_rows: usize, call_log: bool) -> Self {
        let floor = crate::spec_economics::FixedFloor::fixed();
        Self {
            floor: if call_log {
                floor.with_call_log_enabled(DRIVER_FLOOR_CALL_PREFIX, "qwen35-dflash", true)
            } else {
                floor
            },
            prices: crate::spec_prices::LoadPrices::new(full_rows),
            snapshot: None,
            persisted: None,
            warm_rows: 0,
        }
    }

    /// Freeze the load's prices: every request on the load decides on
    /// `prices`, in every context bucket. Once per load; a second call is
    /// refused (returns `false`) and leaves the first snapshot in place.
    pub fn freeze_snapshot(
        &mut self,
        prices: crate::spec_prices::PinnedPrices,
        source: FloorSnapshotSource,
    ) -> bool {
        if self.snapshot.is_some() {
            return false;
        }
        self.snapshot = Some((prices, source));
        true
    }

    /// The load's frozen prices and their source.
    pub fn snapshot(&self) -> Option<(crate::spec_prices::PinnedPrices, FloorSnapshotSource)> {
        self.snapshot
    }

    /// Tie the snapshot to its stored entry.
    pub fn persist_to(&mut self, persisted: crate::spec_floor_store::PersistedSnapshot) {
        self.persisted = Some(persisted);
    }

    /// The stored entry the snapshot is tied to, until it is deleted.
    pub fn persisted(&self) -> Option<&crate::spec_floor_store::PersistedSnapshot> {
        self.persisted.as_ref()
    }

    /// At request end, never per token: when a full base-bucket cell of the
    /// live prices drifts from the snapshot by more than
    /// [`crate::spec_floor_store::SNAPSHOT_STALE_DRIFT`], delete the stored
    /// entry and log it once. The load keeps deciding on its snapshot; the
    /// next load with the key recalibrates. Returns the drift that deleted
    /// it.
    pub fn retire_stale_snapshot(&mut self) -> Option<f64> {
        let (snapshot, _) = self.snapshot?;
        self.persisted.as_ref()?;
        let drift = crate::spec_floor_store::snapshot_drift(&snapshot, &self.prices)?;
        if drift <= crate::spec_floor_store::SNAPSHOT_STALE_DRIFT {
            return None;
        }
        let persisted = self.persisted.take()?;
        let outcome = match persisted.store.remove(&persisted.key) {
            Ok(true) => "deleted".to_owned(),
            Ok(false) => "already gone".to_owned(),
            Err(e) => format!("not deleted: {e}"),
        };
        eprintln!(
            "[spec-floor] stored snapshot is stale: live prices drift {:.1}% from it (limit {:.0}%); entry {outcome} in {}; this load keeps it, the next load recalibrates",
            drift * 100.0,
            crate::spec_floor_store::SNAPSHOT_STALE_DRIFT * 100.0,
            persisted.store.file().display()
        );
        Some(drift)
    }

    /// Empty the price cells (the load-time calibration's samples), keeping
    /// the snapshot and the first-use marks.
    pub fn clear_prices(&mut self) {
        self.prices = crate::spec_prices::LoadPrices::new(self.prices.full_rows());
    }

    /// `true` the first time a window of `rows` verified rows (0: an AR
    /// token) is observed on this load: it carries the width's or route's
    /// first-use cost and is never recorded as a load price.
    pub fn first_use(&mut self, rows: usize) -> bool {
        let bit = 1u128 << rows.min(127);
        let first = self.warm_rows & bit == 0;
        self.warm_rows |= bit;
        first
    }
}

// ─── Multi-token-prediction (MTP) drafter core ──────────────────────────────
//
// Every MTP drafter (qwen35 MTP head, deepseek4 MTP layer) shares one shape: a
// prompt prefill that primes the arch's MTP history + recurrent/KV state and
// returns the first-token seed (argmax when greedy; sampled when configured),
// then a per-window draft+verify+accept step returning the committed tail
// (accepted prefix + bonus, seed excluded). The arches differ only in the fused
// kernels they run — that difference is [`MtpDrafter`], and [`MtpSpeculator`]
// adapts any `MtpDrafter` to the generic [`Speculator`] interface
// (prefill→`PrefillOutcome`, window→`SpecStep`) ONCE, so a new MTP arch
// implements only `MtpDrafter` (+ `SpecTarget`), never a whole `Speculator`.

/// Per-request sampling / draft-control contract for speculative decode.
///
/// Built once by the daemon (or harness) and installed via
/// [`Speculator::configure_request`] before the acceptance-window loop. Generic
/// MTP configures its drafter from this exactly once per request — never
/// re-stashes positional sampling args on every step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecRequestConfig {
    /// Sampling temperature. `temp <= 0` ⇒ greedy (argmax) verify/draft.
    pub temp: f32,
    /// Nucleus (top-p) mass. `1.0` disables nucleus truncation.
    pub top_p: f32,
    /// Request top-k as sent; `None` = absent. The host AR sampler
    /// distinguishes absent (20 candidates) from `Some(0)` (its 64-wide
    /// pool); verifiers that reproduce it take [`Self::ar_candidate_cap`],
    /// the remaining chain verifiers [`Self::top_k_cut`].
    pub top_k: Option<u32>,
    /// Min-p truncation floor. `0.0` disables.
    pub min_p: f32,
    /// CACTUS acceptance-boost δ. `0.0` = lossless rejection sampling.
    pub cactus_delta: f32,
    /// Fixed RNG seed for the request's sampling stream.
    pub rng_seed: u64,
    /// When true, allow n-gram draft modifiers that touch the proposal stream.
    pub allow_ngram_modifier: bool,
    /// Recency-weighted repeat penalty (`llama::apply_repeat_penalty`).
    /// `1.0` = off.
    pub repeat_penalty: f32,
    /// Trailing tokens of the request history the three penalties see.
    /// `0` disables all of them.
    pub repeat_window: usize,
    /// OpenAI presence penalty over the window. `0.0` = off.
    pub presence_penalty: f32,
    /// OpenAI frequency penalty over the window. `0.0` = off.
    pub frequency_penalty: f32,
    /// The request can end inside a speculative window on a stop sequence,
    /// which no draft-side signal predicts. A speculator whose cheapest
    /// windows commit rows one at a time (Qwen4's interleaved MTP routes)
    /// keeps pre-window state only when this is set, so
    /// [`Speculator::repair_terminal_prefix`] can still repair such a stop;
    /// windows that already snapshot for their own rollback retain it
    /// regardless. A caller sets it from `!stop.is_empty()`; the default is
    /// `false`, which keeps those windows snapshot-free.
    pub stop_sequences: bool,
    /// The request asked for logprobs: a speculator that implements
    /// [`Speculator::token_logits`] keeps the target logit row behind each
    /// emitted token. Default `false`, which keeps no rows.
    pub logprobs: bool,
    /// The three penalties see the generated tokens only, not the rendered
    /// prompt (Raon's AR producer: `penalty_generated_only`). Default `false`:
    /// every other producer penalizes `prompt ‖ generated`. Read by the
    /// speculators that own a [`crate::spec_sampling::PenaltyHistory`]; they
    /// seed it with an empty prompt when set.
    pub penalty_generated_only: bool,
}

impl Default for SpecRequestConfig {
    /// Conservative greedy defaults: open nucleus, no top-k/min-p/CACTUS, fixed
    /// Qwen request seed `0x13579BDF`, n-gram modifier off.
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: 0.0,
            cactus_delta: 0.0,
            rng_seed: 0x1357_9BDF,
            allow_ngram_modifier: false,
            repeat_penalty: 1.0,
            repeat_window: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            stop_sequences: false,
            logprobs: false,
            penalty_generated_only: false,
        }
    }
}

impl SpecRequestConfig {
    /// This config with the request's CACTUS delta, normalized once for every
    /// builder (engine and legacy): it acts only on a sampled request
    /// (`temp > 1e-6`) with a finite positive delta; any other delta is `0`.
    pub fn with_cactus_delta(mut self, delta: f32) -> Self {
        self.cactus_delta = if self.temp > 1e-6 && delta > 0.0 && delta.is_finite() {
            delta
        } else {
            0.0
        };
        self
    }

    /// Top-k truncation for verifiers where `0` disables it: absent and
    /// `Some(0)` both disable.
    pub fn top_k_cut(&self) -> usize {
        self.top_k.map_or(0, |k| k as usize)
    }

    /// The AR sampler's candidate cap for this request
    /// ([`crate::llama::ar_candidate_cap`]): absent → 20, `Some(0)` → 64,
    /// `Some(k)` → `min(k, 64)`. Never 0, so a verifier taking it as its
    /// top-k always truncates to AR's pool.
    pub fn ar_candidate_cap(&self) -> usize {
        crate::llama::ar_candidate_cap(self.top_k)
    }

    /// Whether the request's penalties move the target distribution: the
    /// exact predicate `sampler::sample_cpu` (and the GPU sampler) applies.
    /// A penalty-capable verifier reproduces AR only if every verify row
    /// is penalized against `suffix_W(prompt || emitted || earlier drafts)`
    /// — the full rendered prompt included, not the generated ids alone —
    /// unless [`Self::penalty_generated_only`] drops the prompt.
    pub fn penalties_active(&self) -> bool {
        self.repeat_window > 0
            && (self.repeat_penalty != 1.0
                || self.presence_penalty > 0.0
                || self.frequency_penalty > 0.0)
    }

    /// The window a penalty history must keep: `repeat_window` when
    /// [`Self::penalties_active`], else `0` (no history work at all).
    pub fn penalty_window(&self) -> usize {
        if self.penalties_active() {
            self.repeat_window
        } else {
            0
        }
    }
}

/// Map a request's wire seed onto the speculator RNG state. `0` maps to the
/// historical `0x13579BDF` sentinel because xorshift state 0 is stuck; every
/// other seed passes through verbatim so an explicit seed reproduces its draw
/// sequence exactly. Shared by every `Speculator::configure_request` impl that
/// owns an xorshift stream (generic DFlash, DSpark, n-gram).
pub fn request_rng_state(rng_seed: u64) -> u64 {
    if rng_seed == 0 {
        0x1357_9BDF
    } else {
        rng_seed
    }
}

/// Typed MTP and ngram-mod counters surfaced on the wire done event.
///
/// Populated by the Qwen MTP drafter. Ngram-mod counters remain zero unless
/// `HIPFIRE_MTP_NGRAM` composition is armed for the request. Accept-rate is
/// `accepted/drafts` rounded to three decimals when drafts > 0.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MtpRequestStats {
    /// True when n-gram-mod composition was armed for this request.
    pub mtp_ngram: bool,
    /// Windows that used external n-gram candidates (takeover path).
    pub ngram_mod_windows: usize,
    /// Sum of n-gram draft lengths offered across those windows.
    pub ngram_mod_drafts: usize,
    /// Sum of n-gram drafts accepted across those windows.
    pub ngram_mod_accepted: usize,
    /// `ngram_mod_accepted / ngram_mod_drafts` (0 when no drafts), 3-dp.
    pub ngram_mod_accept_rate: f64,
    /// Native MTP windows (every n-gram miss, or plain MTP).
    pub mtp_windows: usize,
    /// Of `mtp_windows`, the target-only tokens the native Qwen4 AR floor
    /// timed before any retirement: the request's calibration token and the
    /// AR probes of a would-be retirement. They draft nothing.
    pub floor_ar_windows: usize,
    /// Target-only (`k=0`) windows after sticky native Qwen4 floor retirement.
    /// Qwen35 MTP does not retire after an n-gram accept because the takeover
    /// fills the head KV.
    pub ar_windows: usize,
    /// Sticky native Qwen4 retirement to target-only decoding for this request.
    /// Qwen35 MTP does not retire because takeovers fill the head KV.
    pub mtp_retired: bool,
}

/// One acceptance window's committed tokens: the accepted draft prefix plus the
/// verifier's bonus, EXCLUDING the seed. Identical in meaning to qwen35's
/// `MtpSpecResult.committed` and deepseek4's `accepted_tokens`.
#[derive(Debug, Clone)]
pub struct MtpWindow {
    /// Tokens committed this window (accepted drafts + bonus, seed excluded).
    /// `committed.len()` is what drives the daemon's `position += emit.len()`.
    pub committed: Vec<u32>,
    /// Drafts accepted, excluding the bonus (τ numerator).
    pub accepted: usize,
    /// Drafts offered this window, ≤ `k` (τ denominator).
    pub drafts_generated: usize,
}

/// Per-arch MTP draft+verify core. The impl owns its draft scratch (qwen35:
/// `MtpSpecState` + head; deepseek4: the relocated `PrefillBatchScratch`) and
/// downcasts `target` (`&mut dyn SpecTarget`) to its concrete model type to run
/// the fused head-draft + trunk-verify kernels. Everything arch-INvariant
/// (prefill outcome, window→step lowering, position/seed advance) lives once in
/// [`MtpSpeculator`].
pub trait MtpDrafter {
    /// Prefill from absolute `start_pos`: advance the target's KV/recurrent
    /// state AND the MTP head's position-aligned cache, returning the first-token
    /// seed (argmax when greedy; drawn from the configured target distribution
    /// when sampling-capable). `prompt_tokens` is the full rendered prompt;
    /// `fill_tokens` is the slice actually advanced this call (warm suffix on
    /// cache hit, full prompt on miss). `cache_hit=false` ⇒ cold start (reset
    /// recurrent + MTP cache first); `true` ⇒ warm suffix extension (preserve
    /// prior state). A client abort polled through `abort` is
    /// `Ok(PrefillOutcome::Aborted)`, never `Err`: errors are real failures.
    fn mtp_prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt_tokens: &[u32],
        fill_tokens: &[u32],
        start_pos: usize,
        cache_hit: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<PrefillOutcome, String>;

    /// One acceptance window: seed at absolute `position`; draft up to `k`,
    /// verify, accept the longest matching prefix + bonus under the installed
    /// [`SpecRequestConfig`]. `emitted` is the prior committed token stream
    /// (repeat-penalty / n-gram context). `k` is the per-call draft budget from
    /// [`MtpSpeculator::step`] (already clamped by remaining `max_emit` and
    /// [`Self::proposal_capacity`]); implementations MUST honor it and MUST NOT
    /// draft or commit more than `k` candidates (emit ≤ k+1 including bonus).
    /// `k == 0` means verify `[seed]` only and emit the single bonus token.
    /// `grammar` is the IN-STEP grammar (deepseek4 masks draft+verify logits
    /// with it; qwen35 ignores it and relies on post-hoc grammar in the
    /// emission layer).
    #[allow(clippy::too_many_arguments)]
    fn mtp_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
        k: usize,
        eos: u32,
        grammar: Option<&mut dyn SpecGrammar>,
    ) -> Result<MtpWindow, String>;

    /// Advance drafter-local MTP state over emitter-forced tokens so the head
    /// KV / prev_hidden / multi-slot context stay aligned with the target.
    /// Returns `true` when the drafter advanced the target itself (caller must
    /// not also `spec_advance`). Default: no drafter-local position state.
    fn mtp_forced_advance(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        _tokens: &[u32],
        _start_pos: usize,
        _abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Repair a terminal that retained only a strict prefix of the most recent
    /// MTP window. Implementations with a valid pre-window snapshot restore it
    /// and replay only the committable prefix.
    fn mtp_repair_terminal_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        _window_start: usize,
        _window_seed: u32,
        _consumed: &[u32],
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Positions of MTP recurrent-state checkpoints available for a divergent
    /// rendered-history resume.
    fn mtp_checkpoint_positions(&self) -> Vec<usize> {
        Vec::new()
    }

    /// `(position, prefix fingerprint)` of the MTP checkpoint ring (see
    /// [`Speculator::checkpoint_prefix_hashes`]). Default empty.
    fn mtp_checkpoint_prefix_hashes(&self) -> Vec<(usize, u64)> {
        Vec::new()
    }

    /// `(len, prefix fingerprint)` of the resident, complete MTP prompt-end
    /// payload (see [`Speculator::prompt_end_checkpoint`]); advertised only
    /// once the owed head fill has settled. Default `None`.
    fn mtp_prompt_end_checkpoint(&self) -> Option<(usize, u64)> {
        None
    }

    /// The request's user-turn boundary (`prompt_frame::user_turn_resume_boundary`),
    /// `None` when its prompt is not user-terminated. A drafter with a checkpoint
    /// ring snapshots its target there during the prompt prefill and keeps that
    /// snapshot through the following tool-result requests. Default: ignored.
    fn mtp_set_turn_boundary(&mut self, _boundary: Option<usize>) {}

    /// Restore the MTP target's recurrent state to an advertised checkpoint
    /// and discard checkpoints from the now-stale future.
    fn mtp_rewind_to(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        position: usize,
    ) -> Result<usize, String> {
        Ok(position)
    }

    /// Reset drafter-local state for a fresh conversation (MTP cache + any
    /// captured graphs). The target's KV/recurrent reset is the daemon's job.
    /// Returns `Err` when any HIP step required for a clean drafter fails.
    fn mtp_reset(&mut self, gpu: &mut Gpu) -> Result<(), String>;

    /// Reset only position-dependent MTP state during an intra-request prefix
    /// realignment. Request-local modifier retirement and counters survive.
    fn mtp_reset_for_realign(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.mtp_reset(gpu)
    }

    /// Opt the NEXT [`Self::mtp_prefill`] into leaving its last outer chunk's
    /// head fill owed (see [`Self::mtp_finish_prefill`]). One-shot: consumed by
    /// that prefill. Default: no debt is ever left.
    fn mtp_defer_prefill_tail(&mut self, _on: bool) {}

    /// Settle fill debt a deferring [`Self::mtp_prefill`] left. Idempotent; a
    /// no-op when there is none. Every drafter entry that reads or writes head
    /// state settles (or, for reset/free, discards) the debt itself, so a caller
    /// that never calls this cannot observe an incomplete head.
    fn mtp_finish_prefill(
        &mut self,
        _gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Release all GPU buffers the drafter owns.
    fn mtp_free(self: Box<Self>, gpu: &mut Gpu);

    /// [`Self::mtp_free`] for a mesh unload.
    fn mtp_free_multi(self: Box<Self>, gpus: &mut crate::multi_gpu::Gpus) {
        if let Some(dev) = gpus.devices.first_mut() {
            let _ = dev.bind_thread();
            self.mtp_free(dev);
        }
    }

    /// Draft window size (K).
    fn k(&self) -> usize;

    /// Maximum proposal length this drafter may offer this request. Defaults to
    /// [`Self::k`]; a sampling-capable drafter may tighten it from the installed
    /// [`SpecRequestConfig`] without changing the structural head width.
    fn proposal_capacity(&self) -> usize {
        self.k()
    }

    /// Proposal margin for admission, independent of the preceding request.
    fn request_proposal_capacity(&self, _cfg: &SpecRequestConfig) -> usize {
        self.proposal_capacity()
    }

    /// Target context capacity (for the loop overflow guard).
    fn ctx_capacity(&self) -> usize;

    /// Whether verification is greedy-only (temp≈0). qwen35 MTP → `true`.
    fn requires_greedy(&self) -> bool;

    /// Short drafter identity surfaced by [`MtpSpeculator::name`] for per-request
    /// debug output. Plain MTP drafters keep the default "mtp"; the DSpark
    /// drafter overrides to "dspark".
    fn name(&self) -> &'static str {
        "mtp"
    }

    /// [`Speculator::session_route`] for an MTP drafter. Default `None`.
    fn session_route(&self) -> Option<crate::session_cache::SessionRoute> {
        None
    }

    /// Install the per-request sampling contract. [`MtpSpeculator`] forwards
    /// [`Speculator::configure_request`] here exactly once per request so a
    /// temp>0-capable drafter (DSpark) can drive a sampled verify. Default
    /// no-op (greedy-only drafters ignore it).
    fn configure_request(&mut self, _cfg: SpecRequestConfig) {}

    /// Whether this drafter's verify is distribution-correct at temp>0 (so the
    /// daemon may route temp>0 requests through it). Default `false`.
    fn supports_temp_verify(&self) -> bool {
        false
    }

    /// [`Speculator::supports_cactus`] for an MTP drafter. Default `false`.
    fn supports_cactus(&self) -> bool {
        false
    }

    /// Per-request MTP+ngram counters. Default empty; Qwen MTP overrides.
    fn request_stats(&self) -> MtpRequestStats {
        MtpRequestStats::default()
    }

    /// [`Speculator::token_logits`] of this drafter. Default `None`.
    fn token_logits(&self, _index: usize) -> Option<&[f32]> {
        None
    }

    /// Whether [`Self::mtp_ar_step`] is implemented: a target-only one-row
    /// step that keeps every drafter-local per-position state in step with
    /// the committed rows. [`Speculator::supports_ar_step`] forwards it, so
    /// the spec-retire policy ([`crate::spec_retire`]) only arms for a drafter
    /// that can carry a retired request as plain AR. Default `false`.
    fn mtp_supports_ar_step(&self) -> bool {
        false
    }

    /// One target-only token for a retired request: `seed` at `position`
    /// through the target's one-row path, no draft, the drafter's committed
    /// state advanced over that one row, returning the next token (the target's
    /// argmax, or a draw from the request's sampling law when
    /// [`Self::mtp_supports_sampled_ar_step`]). `emitted` is the committed
    /// stream with `seed` last, as [`Self::mtp_step`] receives it.
    fn mtp_ar_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
    ) -> Result<u32, String> {
        let _ = (gpu, target, position, seed, emitted);
        Err(format!("{}: drafter has no AR step", self.name()))
    }

    /// Whether [`Self::mtp_ar_step`] draws a temperature > 0 request with the
    /// request's own law (see [`Speculator::supports_sampled_ar_step`]).
    /// Default `false`: greedy AR steps only.
    fn mtp_supports_sampled_ar_step(&self) -> bool {
        false
    }

    /// The drafter's measured spec → AR break-even line
    /// ([`Speculator::retire_break_even`]). Default `None`: the shared
    /// [`crate::spec_retire::DEFAULT_BREAK_EVEN`].
    fn mtp_retire_break_even(&self) -> Option<crate::spec_retire::BreakEven> {
        None
    }

    /// [`Speculator::retires_on_default_line`] of this drafter. Default `true`.
    fn mtp_retires_on_default_line(&self) -> bool {
        true
    }

    /// [`Speculator::commits_accepted_eos_row`] of this drafter. Default `false`.
    fn mtp_commits_accepted_eos_row(&self) -> bool {
        false
    }

    /// [`Speculator::fork_lane`] of this drafter. Default `None`.
    fn mtp_fork_lane(
        &mut self,
        _gpu: &mut Gpu,
    ) -> Option<Result<Box<dyn crate::lane_store::LaneDrafter>, String>> {
        None
    }

    /// [`Speculator::swap_committed_lane`] of this drafter.
    fn mtp_swap_committed_lane(
        &mut self,
        _gpu: &mut Gpu,
        _lane: &mut crate::dspark_core::CommittedLane,
        _position: Option<usize>,
    ) -> Result<(), String> {
        Err("this drafter has no committed draft context".into())
    }
}

/// Generic adapter driving any [`MtpDrafter`] through the [`Speculator`]
/// interface. One impl serves every MTP arch; the arch-specific work is the
/// `MtpDrafter` (+ `SpecTarget`) impl in the arch crate.
pub struct MtpSpeculator<A: MtpDrafter> {
    arch: A,
    /// Full per-request sampling contract installed via
    /// [`Speculator::configure_request`] and forwarded to the drafter exactly
    /// once. Steps consume only this stored config (no per-step reconfigure).
    request: SpecRequestConfig,
}

impl<A: MtpDrafter> MtpSpeculator<A> {
    pub fn new(arch: A) -> Self {
        Self {
            arch,
            request: SpecRequestConfig::default(),
        }
    }
}

/// Lower an [`MtpWindow`] to the generic [`SpecStep`]. `committed` already
/// excludes the seed and includes the bonus, so it maps 1:1 to `emit`; the next
/// window's seed is the last committed token (the daemon's `position +=
/// emit.len()` / `seed = next_seed` contract). An empty `committed` would stall
/// the loop (no position/`generated` advance) — surface it as an error so the
/// loop breaks instead of spinning.
fn lower_mtp_window(w: MtpWindow) -> Result<SpecStep, String> {
    let next_seed = *w
        .committed
        .last()
        .ok_or("MtpSpeculator: drafter committed 0 tokens (would stall the decode loop)")?;
    Ok(SpecStep::new(
        w.committed.iter().copied(),
        next_seed,
        w.drafts_generated,
        w.accepted,
    ))
}

/// Per-call draft count from remaining client budget. `max_emit == 0` is rejected
/// by the caller before this helper runs. emit = accepted drafts + bonus, so we
/// propose at most `max_emit - 1` drafts (`max_emit == 1` → k=0 → verify seed only).
fn mtp_draft_k(arch_k: usize, max_emit: usize) -> usize {
    max_emit.saturating_sub(1).min(arch_k)
}

impl<A: MtpDrafter + 'static> Speculator for MtpSpeculator<A> {
    fn name(&self) -> &'static str {
        self.arch.name()
    }

    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt_tokens: &[u32],
        prefill_tokens: &[u32],
        prefill_start: usize,
        cache_hit: bool,
        _resume_from: Option<usize>,
        abort: &dyn Fn() -> bool,
    ) -> Result<PrefillOutcome, String> {
        // Cache hit ⇒ warm suffix prefill from `prefill_start`; miss ⇒ full
        // prefill from 0 (the drafter resets recurrent + MTP cache on miss).
        // Forward both the full prompt and the actual fill slice so drafters
        // that need prompt-global context (n-gram, repeat stats) stay aligned.
        let (fill_tokens, start_pos): (&[u32], usize) = if cache_hit {
            (prefill_tokens, prefill_start)
        } else {
            (prompt_tokens, 0)
        };
        self.arch.mtp_prefill(
            gpu,
            target,
            prompt_tokens,
            fill_tokens,
            start_pos,
            cache_hit,
            abort,
        )
    }

    fn defer_prefill_tail(&mut self, on: bool) {
        self.arch.mtp_defer_prefill_tail(on);
    }

    fn finish_prefill(&mut self, gpu: &mut Gpu, target: &mut dyn SpecTarget) -> Result<(), String> {
        self.arch.mtp_finish_prefill(gpu, target)
    }

    fn step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
        grammar: Option<&mut dyn SpecGrammar>,
        _temp: f32,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        // Remaining budget caps how many tokens this window may emit
        // (accepted drafts + bonus). Reject 0 before any trunk/head/KV mutation.
        // k drafts ⇒ emit ≤ k+1; clamp k by proposal_capacity and max_emit.
        // max_emit == 1 → k = 0 → verify [seed] only, commit the single bonus.
        // Sampling comes only from the stored SpecRequestConfig (configured once
        // per request) — never re-forwarded here.
        if max_emit == 0 {
            return Err("MtpSpeculator: max_emit=0 (no remaining output budget)".into());
        }
        let k = mtp_draft_k(self.arch.proposal_capacity(), max_emit);
        let eos = target.eos_token();
        let window = self
            .arch
            .mtp_step(gpu, target, position, seed, emitted, k, eos, grammar)?;
        // Pre-commit budget is authoritative; cap_emit is defensive only.
        let step = lower_mtp_window(window)?;
        debug_assert!(
            step.emit.len() <= max_emit,
            "MtpSpeculator: drafter committed past max_emit (emit={}, max_emit={})",
            step.emit.len(),
            max_emit
        );
        Ok(step.cap_emit(max_emit))
    }

    fn on_forced_advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start_pos: usize,
        abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        self.arch
            .mtp_forced_advance(gpu, target, tokens, start_pos, abort)
    }

    fn repair_terminal_prefix(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        window_start: usize,
        window_seed: u32,
        consumed: &[u32],
    ) -> Result<bool, String> {
        self.arch
            .mtp_repair_terminal_prefix(gpu, target, window_start, window_seed, consumed)
    }

    fn reset(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.arch.mtp_reset(gpu)
    }

    fn reset_for_realign(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.arch.mtp_reset_for_realign(gpu)
    }

    fn checkpoint_positions(&self) -> Vec<usize> {
        self.arch.mtp_checkpoint_positions()
    }

    fn checkpoint_prefix_hashes(&self) -> Vec<(usize, u64)> {
        self.arch.mtp_checkpoint_prefix_hashes()
    }

    fn prompt_end_checkpoint(&self) -> Option<(usize, u64)> {
        self.arch.mtp_prompt_end_checkpoint()
    }

    fn set_turn_boundary(&mut self, boundary: Option<usize>) {
        self.arch.mtp_set_turn_boundary(boundary);
    }

    fn session_route(&self) -> Option<crate::session_cache::SessionRoute> {
        self.arch.session_route()
    }

    fn rewind_to(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
    ) -> Result<usize, String> {
        self.arch.mtp_rewind_to(gpu, target, position)
    }

    fn block_size(&self) -> usize {
        // Context admission must track the live proposal ceiling (ngram n_max
        // when armed), not the structural MTP head width alone.
        self.arch.proposal_capacity()
    }

    fn request_block_size(&self, cfg: &SpecRequestConfig) -> usize {
        self.arch.request_proposal_capacity(cfg)
    }
    fn ctx_capacity(&self) -> usize {
        self.arch.ctx_capacity()
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        // Move the drafter out of the box and hand it its own boxed-self free.
        Box::new(self.arch).mtp_free(gpu);
    }

    fn free_multi(self: Box<Self>, gpus: &mut crate::multi_gpu::Gpus) {
        Box::new(self.arch).mtp_free_multi(gpus);
    }

    fn drafter_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(&mut self.arch)
    }

    fn fork_lane(
        &mut self,
        gpu: &mut Gpu,
    ) -> Option<Result<Box<dyn crate::lane_store::LaneDrafter>, String>> {
        self.arch.mtp_fork_lane(gpu)
    }

    fn swap_committed_lane(
        &mut self,
        gpu: &mut Gpu,
        lane: &mut crate::dspark_core::CommittedLane,
        position: Option<usize>,
    ) -> Result<(), String> {
        self.arch.mtp_swap_committed_lane(gpu, lane, position)
    }

    fn requires_greedy(&self) -> bool {
        self.arch.requires_greedy()
    }

    fn supports_temp_verify(&self) -> bool {
        self.arch.supports_temp_verify()
    }

    fn supports_cactus(&self) -> bool {
        self.arch.supports_cactus()
    }

    fn configure_request(&mut self, cfg: SpecRequestConfig) {
        self.request = cfg;
        self.arch.configure_request(cfg);
    }

    fn request_stats(&self) -> MtpRequestStats {
        self.arch.request_stats()
    }

    /// Native MTP decides speculate-vs-AR inside its own step: Qwen4's
    /// measured floor (depth, copy and timing owner), or no AR step at all
    /// (qwen35 MTP); the driver arms no retire policy for it. A drafter with
    /// an AR step ([`MtpDrafter::mtp_supports_ar_step`], the Inkling committed
    /// DSpark route) owns no floor: the driver's count-based
    /// [`crate::spec_retire`] policy retires it through [`Speculator::ar_step`].
    fn floor_control(&mut self) -> FloorControl<'_> {
        if self.arch.mtp_supports_ar_step() {
            FloorControl::Unsupported
        } else {
            FloorControl::Producer
        }
    }

    fn token_logits(&self, index: usize) -> Option<&[f32]> {
        self.arch.token_logits(index)
    }

    fn supports_ar_step(&self) -> bool {
        self.arch.mtp_supports_ar_step()
    }

    fn ar_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
    ) -> Result<u32, String> {
        self.arch.mtp_ar_step(gpu, target, position, seed, emitted)
    }

    fn supports_sampled_ar_step(&self) -> bool {
        self.arch.mtp_supports_sampled_ar_step()
    }

    fn retire_break_even(&self) -> Option<crate::spec_retire::BreakEven> {
        self.arch.mtp_retire_break_even()
    }

    fn retires_on_default_line(&self) -> bool {
        self.arch.mtp_retires_on_default_line()
    }

    fn commits_accepted_eos_row(&self) -> bool {
        self.arch.mtp_commits_accepted_eos_row()
    }
}

// ─── Per-token emission seam (SpecEmit) ─────────────────────────────────────
//
// The daemon's spec-decode loops emit committed tokens twice over: qwen35/llama
// in `generate_dflash` (an `EosFilter` byte stream + post-hoc grammar matcher +
// max-think force-close + user stop-sequence match), and deepseek4 in
// `generate_deepseek4` (a DSML `StreamParser`). `SpecEmit` is the arch-generic
// boundary between "the loop committed token N" and "what the client sees" so a
// future single decode loop can drive any arch's emission without learning its
// quirks. The trait returns SEMANTIC events ([`ClientEvent`]) — the daemon owns
// the JSONL rendering and timing, and the loop-state bookkeeping (KV/recurrent
// resets, position/seed advance, conversation-token bake, eviction) stays in the
// decode loop; only the per-token emit decisions move behind this seam.

/// One client-visible emission produced by a [`SpecEmit`] step. The daemon
/// renders these to its JSONL wire format (`{"type":"token",...}` etc.) and
/// supplies its own timing; this carries only the semantic payload.
#[derive(Debug, Clone)]
pub enum ClientEvent {
    /// Visible answer text (post-filter, post-think-strip). → `{"type":"token"}`.
    Token(String),
    /// Reasoning/think-block text surfaced separately by model emitters.
    /// → `{"type":"reasoning"}`.
    Reasoning(String),
    /// Parsed tool calls for this turn. → `{"type":"tool_calls"}`.
    ToolCalls(Vec<crate::prompt_frame::ToolCall>),
    /// A committed token id at output index `idx`. → `{"type":"committed"}`
    /// (gated by `HIPFIRE_EMIT_TOKEN_IDS=1` at the daemon). The daemon attaches
    /// its own `t_ms` timestamp when rendering.
    Committed { id: u32, idx: usize },
}

/// Why a [`SpecEmit`] decided this token ends generation. The daemon maps this
/// to its `done` envelope's `finish_reason` and to the post-loop cleanup
/// (grammar-violation forces a full KV/recurrent reset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// A natural end-of-turn terminator (EOS / `<|im_end|>` / tokenizer
    /// terminator). `finish_reason` resolves to `stop` (or `tool_calls` when the
    /// turn parsed any).
    Eos,
    /// `max_think_tokens` reached inside an open `<think>` block — the emitter
    /// force-closed the block. `finish_reason` = `stop`.
    ThinkCap,
    /// A user-supplied stop sequence matched the decoded suffix. `finish_reason`
    /// = `stop`.
    StopSequence,
    /// A committed token violated the active tool-call grammar. The daemon
    /// treats this as EOS for the turn AND forces a full KV/recurrent reset so
    /// the next turn starts clean.
    GrammarViolation,
}

/// Outcome of a single [`SpecEmit::begin`] / [`SpecEmit::observe`] step: the
/// client events to render (in order) plus an optional stop signal. A non-`None`
/// `stop` means the decode loop must stop AFTER rendering `events`.
#[derive(Debug, Clone, Default)]
pub struct EmitOutcome {
    /// Events to render this step, in order.
    pub events: Vec<ClientEvent>,
    /// If set, generation stops after this step's events.
    pub stop: Option<StopReason>,
}

impl EmitOutcome {
    /// An empty outcome (filter held all bytes; no stop). The common case when
    /// the `EosFilter` is buffering a partial UTF-8 codepoint or marker prefix.
    pub fn held() -> Self {
        Self::default()
    }
}

/// Terminal flush of a [`SpecEmit`], consumed by value at end of turn. Carries
/// any final events (e.g. a held `tool_calls` event) plus the resolved
/// `finish_reason` and parsed tool-call count for the daemon's `done` envelope.
/// The daemon still owns the length-cap decision (`generated >= max_tokens`
/// without decoded EOT ⇒ `length`), so `finish_reason` here is the emitter's
/// provisional view (`stop` / `tool_calls` / `malformed_protocol` /
/// `open_think`); the caller may override with `length` when the loop hit the
/// token cap without EOT.
///
/// Structured `ClientEvent::ToolCalls` on [`Self::events`] are **held** by
/// `generate_spec` (`hold_tool_calls=true`) until the arch wrapper classifies a
/// tool-safe terminal.
#[derive(Debug, Clone, Default)]
pub struct FinishSummary {
    /// Final events to render (e.g. trailing visible Token + held ToolCalls).
    pub events: Vec<ClientEvent>,
    /// The emitter's finish reason (`stop`, `tool_calls`, `malformed_protocol`,
    /// `truncated_tool_call` — output ended inside a tool call — or
    /// `open_think`); the caller may override with `length` on a pure
    /// token-cap exit, which also wins over `truncated_tool_call` and
    /// `open_think`.
    pub finish_reason: &'static str,
    /// Number of tool calls parsed this turn (for the `done` envelope).
    /// Zero when malformed or when calls must stay suppressed.
    pub tool_calls: usize,
    /// Producer-authorized visible prose accumulated this turn (think-stripped,
    /// marker-free). Used for asst-turn cache fingerprinting; empty when the
    /// emitter does not track a visible channel.
    pub visible_text: String,
    /// Emitter-authoritative decoded end-of-turn verdict (token-id EOT and/or
    /// filter stop_at spanning split byte fragments). Carried into terminal
    /// lowering so wrappers do not recompute solely from the last token id.
    pub decoded_eot: bool,
    /// Unclosed thinking region at finish (`finish_reason == "open_think"`):
    /// a reasoning-only `stop` with no tool calls. Qwen may cache a completed
    /// whole-body turn; truncation and fail-closed exits stay unstored. A
    /// length terminal is classified by the wrapper (the AR route stores a
    /// call-less length body verbatim; see `qwen_ar_finish_route`).
    pub open_think: bool,
}

/// Model-independent context for constructing a turn's [`SpecEmit`].
///
/// Built by `generate_spec` *after* it has acquired the spec target (so `eos`
/// is `slot.eos_token()`), then handed to the arch's carrier, whose
/// `make_spec_emitter` constructs the concrete `Box<dyn SpecEmit>`. Every field
/// is a model-independent request/render output — tool definitions are passed
/// as **raw JSON** (`tools`) because the two arch emitters extract different
/// schema shapes from them, and the only lossless rep both accept is the
/// original JSON. The arch carrier owns the JSON→its-own-`ToolSchema`
/// conversion, so no arch type appears here.
pub struct SpecEmitCtx<'a> {
    /// Tokenizer for decoding committed tokens to text (byte filter, grammar,
    /// think-scan, tool-call extraction).
    pub tokenizer: &'a crate::tokenizer::Tokenizer,
    /// The target's EOS token (`slot.eos_token()`), known only after slot
    /// acquisition — which is why the emitter is built here, not by the caller.
    pub eos: u32,
    /// Secondary terminator (e.g. `<|im_end|>`), if the arch uses one.
    pub im_end: Option<u32>,
    /// Raw tool definitions from the request (OpenAI-shape JSON). `Some` enables
    /// the tool-call *parser* (XML or JSON) even when constrained grammar is off.
    /// `None` ⇒ tool-looking text is ordinary assistant content.
    pub tools: Option<&'a [serde_json::Value]>,
    /// Constrained tool-call grammar. Independent of [`Self::tools`]: Qwen3.5/3.8
    /// XML-native cards keep this false (default `qwen35_grammar_on`) so the
    /// matcher does not force Hermes-JSON, but still parse `<tool_call>` XML.
    pub enable_grammar: bool,
    /// User stop sequences matched against the decoded suffix.
    pub stop: Vec<String>,
    /// vLLM-compatible `min_tokens`: EOS, decoded end-of-turn markers and user
    /// stop sequences are inactive until this many tokens have been committed
    /// (0 ⇒ always active). See [`crate::stop_sequence::MinTokens`].
    pub min_tokens: usize,
    /// `max_think_tokens` budget (0 ⇒ no think force-close).
    pub max_think: usize,
    /// The turn's `max_tokens` cap. Used by arches whose emitter sizes a
    /// think-token reserve against it (cohere2moe's think-budget force-close);
    /// ignored by emitters without a generation-side think guard.
    pub max_tokens: usize,
    /// Whether the prompt opened a `<think>` span via the assistant prefix.
    pub assistant_prefix: crate::prompt_frame::AssistantPrefix,
    /// Requested reasoning-effort level (arch interprets the frame mapping).
    pub think_mode: crate::prompt_frame::ThinkMode,
    /// Pre-decoded vocab for arches whose grammar masks per-token (DeepSeek V4).
    /// The daemon builds/caches this Arc before the call so the neutral ctx
    /// never has to mutate `LoadedModel`.
    pub decoded_vocab: Option<std::sync::Arc<Vec<String>>>,
}

/// Per-token emission policy for a spec-decode turn. The decode loop calls
/// [`begin`](Self::begin) once for the prefill's first token, then
/// [`observe`](Self::observe) for each subsequently-committed token, rendering
/// the returned [`EmitOutcome::events`] and stopping when a step returns a
/// [`StopReason`]. At end of turn it calls [`finish`](Self::finish) for the
/// terminal flush.
///
/// The emitter OWNS the per-turn emission state (byte filter, grammar matcher,
/// think counter, decoded-token history) so the decode loop stays arch-agnostic.
/// It does NOT own loop/cache state (position, seed, KV/recurrent resets,
/// conversation-token bake) — those stay in the loop.
pub trait SpecEmit {
    /// Emit the prefill's first token. Returns the events to render and any
    /// immediate stop (the first token can itself be a terminator).
    fn begin(&mut self, first_token: u32) -> EmitOutcome;

    /// Emit one subsequently-committed token. Returns the events to render and
    /// any stop signal (EOS / grammar / stop-sequence / think-cap).
    fn observe(&mut self, token: u32) -> EmitOutcome;

    /// Terminal flush at end of turn (parse tool calls, resolve finish reason).
    fn finish(self: Box<Self>) -> FinishSummary;

    /// In-step grammar mask interface, when the emitter applies grammar to the
    /// verifier's logits. The qwen35 emitter applies grammar POST-hoc inside
    /// `observe` and returns `None` here; a future in-step grammar consumer
    /// returns its erased matcher.
    fn grammar(&mut self) -> Option<&mut dyn SpecGrammar> {
        None
    }

    /// The full committed-token stream (incl. the first token), for the decode
    /// loop's post-turn bookkeeping (the qwen35 asst-turn cache store). Default
    /// empty for emitters whose wrapper does no token-replay cache.
    fn streamed_tokens(&self) -> &[u32] {
        &[]
    }

    /// Whether a committed token tripped the grammar matcher — the decode loop
    /// forces a full KV/recurrent reset for the next turn when true. Default
    /// `false` for emitters without post-hoc grammar enforcement.
    fn grammar_violated(&self) -> bool {
        false
    }

    /// Emitter-authoritative decoded EOT (token id and/or filter stop marker).
    /// Default false; qwen35 overrides so terminal lowering need not re-decode.
    fn decoded_eot(&self) -> bool {
        false
    }

    /// Hint the emitter of the decode loop's current `generated` count so an
    /// attractor-detect log message can report the same number it did inline.
    /// Default no-op.
    fn set_generated_hint(&mut self, _generated: usize) {}

    /// Generation-intervention hook: tokens the emitter wants the loop to FORCE
    /// into the stream after the just-observed token, suppressing this step's
    /// terminator. The decode loop, when this returns non-empty, advances the
    /// target over each token, re-feeds it through [`observe`](Self::observe),
    /// and continues WITHOUT honoring the current step's `stop` — used by arches
    /// whose bespoke AR loop does generation-side recovery a pure emitter cannot
    /// express (e.g. cohere2moe's empty-turn guard force-injects `<|START_TEXT|>`
    /// when the model ends thinking with no visible output, and its think-budget
    /// force-close injects `<|END_THINKING|><|START_TEXT|>`). The emitter must
    /// drain the queue (return-and-clear) and bound its own re-entry (e.g. a max
    /// suppression count) so forcing terminates. Default empty ⇒ the loop never
    /// enters the force path, so every other emitter is byte-identical no-op.
    fn take_forced(&mut self) -> Vec<u32> {
        Vec::new()
    }

    /// The most tokens the next speculative window may commit so that no
    /// emitter intervention (think-budget force-close or think-cap stop) lands
    /// strictly inside it: any intervention may only fall on the window's last
    /// token, so the loop never has to repair already-committed state.
    /// `None` = no limit (the default).
    fn window_cap(&self) -> Option<usize> {
        None
    }
}

// ─── Model-free drafting sources (arch-agnostic, pure CPU) ──────────────────
//
// Moved here from `hipfire-arch-qwen35::speculative` so the arch-generic
// `NgramSpeculator` can use them without an arch-crate dependency. qwen35's
// `spec_step_dflash` still uses them via a `pub use` re-export in that crate.

/// Rolling bigram n-gram cache. Keyed by the last two committed tokens
/// `(a, b)`; value is a small map from possible next-token to count.
///
/// Populated incrementally from the committed output stream. Used as a
/// "free" second opinion on top of the DFlash draft: if the cache has
/// seen a (a, b) → c transition with high enough count, and the DFlash
/// draft proposed something else at that position, the n-gram's `c`
/// often turns out to match the target's argmax.
///
/// Scales: the cache size is bounded by the number of distinct bigrams
/// in the committed output — typically a few hundred per session, so
/// no eviction policy needed.
pub struct NgramCache {
    /// `(a, b) → { next: count, ... }` with the next-token histogram.
    pub bigram: std::collections::HashMap<(u32, u32), std::collections::HashMap<u32, u32>>,
    /// Minimum count before we trust the prediction. Smaller = more
    /// aggressive (more overrides), larger = more conservative. 3 is a
    /// reasonable default on hot-loop code / repetitive text.
    pub min_count: u32,
}

impl NgramCache {
    pub fn new(min_count: u32) -> Self {
        Self {
            bigram: std::collections::HashMap::new(),
            min_count,
        }
    }

    /// Record the triple `(a, b) → c` in the cache.
    #[inline]
    pub fn observe(&mut self, a: u32, b: u32, c: u32) {
        *self.bigram.entry((a, b)).or_default().entry(c).or_insert(0) += 1;
    }

    /// Predict `c` from last-two `(a, b)` if the max-count next-token
    /// reaches `min_count`. Returns (token, count).
    #[inline]
    pub fn predict(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let map = self.bigram.get(&(a, b))?;
        // Equal counts take the lowest token: HashMap order differs per instance.
        let (&tok, &cnt) = map
            .iter()
            .max_by_key(|&(&t, &c)| (c, std::cmp::Reverse(t)))?;
        if cnt >= self.min_count {
            Some((tok, cnt))
        } else {
            None
        }
    }

    /// Record every consecutive triple in a slice of committed tokens.
    /// Caller supplies the full token stream; this walks it in-place.
    pub fn observe_many(&mut self, tokens: &[u32]) {
        if tokens.len() >= 3 {
            for w in tokens.windows(3) {
                self.observe(w[0], w[1], w[2]);
            }
        }
    }
}

/// Prompt Lookup Decoding (Saxena 2023): training-free deterministic draft
/// built from context suffix self-match. If the last N tokens of context
/// appeared earlier in context, the tokens that followed that earlier
/// occurrence are a high-quality continuation guess.
///
/// Used as the draft source in Goose bypass mode (Jin et al. 2026,
/// arXiv:2604.02047 §4.3): PLD-matched tokens have 2–18× higher acceptance
/// than bigram (TR) tokens (median 6× across 5 models × 5 benchmarks).
/// When PLD confidence is high, the spine — a deep linear chain of
/// PLD-matched tokens — is verified in one target forward pass without
/// tree construction. That's exactly what we need on Qwen3.5 hybrid
/// (24 DeltaNet + 8 FullAttention): linear verify sidesteps the
/// state-forking problem that tree verify imposes on recurrent LA layers.
pub struct PldMatcher {
    /// n-gram suffix lengths to try, longest first. Paper uses {5,4,3}.
    /// Longer matches are more selective; if the longest fails we fall
    /// back to shorter. Order matters: we return the first (longest) hit.
    pub ngram_lens: Vec<usize>,
    /// Hard cap on spine length. Paper uses 8 — sufficient for typical
    /// block sizes and avoids running off the end of a match into drift.
    pub max_extract: usize,
    /// Minimum extracted length to count as a usable spine. Very short
    /// spines aren't worth the PLD path (bigram covers 1-token lookahead
    /// at lower risk); require at least this many continuation tokens.
    pub min_extract: usize,
}

impl Default for PldMatcher {
    fn default() -> Self {
        Self {
            ngram_lens: vec![5, 4, 3],
            max_extract: 8,
            min_extract: 3,
        }
    }
}

/// Result of a successful PLD lookup.
#[derive(Debug, Clone)]
pub struct PldMatch {
    /// The extracted spine (continuation tokens after the matched suffix).
    pub tokens: Vec<u32>,
    /// The suffix length that produced this match (the longest that hit).
    pub n: usize,
    /// Number of tried n-gram lengths that agreed on `tokens[0]`. Paper
    /// §4.3 uses this as part of the bypass-mode confidence signal;
    /// higher consensus = more reliable spine. Ranges 1..=ngram_lens.len().
    pub consensus: usize,
}

impl PldMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Find a spine continuation for `context`. Returns `None` if no tried
    /// n-gram length produces a match of length ≥ `self.min_extract`.
    ///
    /// For each n in `self.ngram_lens`: take the last-n tokens as the
    /// suffix, search for its last occurrence earlier in context, and
    /// extract the `max_extract` tokens that followed it (stopping before
    /// the suffix itself so we don't include tokens that would be about
    /// to be re-predicted). Returns the longest-n match with a usable
    /// spine; consensus counts how many alternate n's produced the same
    /// first continuation token.
    pub fn lookup(&self, context: &[u32]) -> Option<PldMatch> {
        if self.ngram_lens.is_empty() {
            return None;
        }
        // Per-n continuation, collected to compute consensus across lengths.
        let mut firsts: Vec<u32> = Vec::with_capacity(self.ngram_lens.len());
        let mut best: Option<(usize, Vec<u32>)> = None; // (n, spine)
        for &n in &self.ngram_lens {
            if context.len() <= n {
                continue;
            }
            let suffix_start = context.len() - n;
            let suffix = &context[suffix_start..];
            let haystack = &context[..suffix_start];
            if haystack.len() < n {
                continue;
            }
            // Last occurrence (freshest) of `suffix` in `haystack`.
            let mut found: Option<usize> = None;
            for i in (0..=haystack.len() - n).rev() {
                if &haystack[i..i + n] == suffix {
                    found = Some(i);
                    break;
                }
            }
            let start = match found {
                Some(s) => s,
                None => continue,
            };
            let cont_start = start + n;
            let cont_end = (cont_start + self.max_extract).min(suffix_start);
            if cont_end <= cont_start {
                continue;
            }
            let spine: Vec<u32> = context[cont_start..cont_end].to_vec();
            if spine.len() < self.min_extract {
                continue;
            }
            firsts.push(spine[0]);
            if best.is_none() {
                best = Some((n, spine));
            }
        }

        let (n, tokens) = best?;
        let consensus = firsts.iter().filter(|&&t| t == tokens[0]).count();
        Some(PldMatch {
            tokens,
            n,
            consensus,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_ties_pick_the_lowest_token_in_every_cache() {
        for _ in 0..32 {
            let mut cache = NgramCache::new(1);
            cache.observe_many(&[1, 2, 23, 1, 2, 22, 1, 2, 24]);
            assert_eq!(cache.predict(1, 2), Some((22, 1)));
        }
    }

    #[test]
    fn dense_terminal_repair_keeps_only_rows_the_window_ran() {
        // A window at 10 committed accept_len 3: rows 10..=13 ran.
        assert_eq!(dense_terminal_repair(10, 2, 13), Some(12));
        assert_eq!(dense_terminal_repair(10, 4, 13), Some(14));
        assert_eq!(dense_terminal_repair(10, 5, 13), None);
        assert_eq!(dense_terminal_repair(10, 0, 13), None);
        // The state moved on (reset): its committed end sits before the window.
        assert_eq!(dense_terminal_repair(10, 1, 0), None);
    }

    // Locks the load-bearing loop contract: the daemon advances `position` by
    // `emit.len()`, NOT by `accepted`. For a chain window that accepted 2 of 4
    // drafts, emit is `[d0, d1, bonus]` (len 3 = accepted + 1) and the next
    // seed is the bonus = `emit.last()`. The adversarial review certified this
    // equivalence against `speculative.rs:3737-3744`; this test pins it so a
    // future lowering change can't silently break the position math.
    #[test]
    fn emit_len_drives_advance_not_accepted() {
        let step = SpecStep {
            emit: SmallVec::from_slice(&[10, 11, 12]),
            next_seed: 12,
            proposed: 4,
            accepted: 2,
        };
        assert_eq!(step.emit.len(), step.accepted + 1);
        assert_eq!(*step.emit.last().unwrap(), step.next_seed);
    }
    // ── request_rng_state ─────────────────────────────────────────────────

    #[test]
    fn request_rng_state_zero_maps_to_sentinel_otherwise_passthrough() {
        assert_eq!(request_rng_state(0), 0x1357_9BDF);
        // The sentinel itself is idempotent (explicit seed == sentinel works).
        assert_eq!(request_rng_state(0x1357_9BDF), 0x1357_9BDF);
        // Explicit seeds reproduce verbatim — this is what makes HTTP
        // seed=N byte-reproducible through the sampled spec routes.
        assert_eq!(request_rng_state(42), 42);
        assert_eq!(request_rng_state(u64::MAX), u64::MAX);
    }

    #[test]
    fn request_rng_state_distinct_seeds_distinct_states() {
        let states: std::collections::HashSet<u64> = (1u64..=64).map(request_rng_state).collect();
        assert_eq!(
            states.len(),
            64,
            "mapping must be injective on the nonzero domain"
        );
    }

    #[test]
    fn request_rng_state_seeded_stream_advances_and_replays() {
        // Route-level RNG-advance contract: a speculator configured with an
        // explicit seed draws from that exact state and advances it every
        // draw; the same seed replays the same sequence (xorshift32).
        let mut rng_a = request_rng_state(1234) as u32;
        let mut rng_b = request_rng_state(1234) as u32;
        let mut rng_c = request_rng_state(1235) as u32;
        let xs = |s: &mut u32| {
            let mut x = *s;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *s = x;
            x
        };
        let seq_a: Vec<u32> = (0..16).map(|_| xs(&mut rng_a)).collect();
        let seq_b: Vec<u32> = (0..16).map(|_| xs(&mut rng_b)).collect();
        let seq_c: Vec<u32> = (0..16).map(|_| xs(&mut rng_c)).collect();
        assert_eq!(seq_a, seq_b, "same seed ⇒ same draw sequence");
        assert_ne!(seq_a, seq_c, "different seed ⇒ different stream");
    }

    // ── accept_greedy_prefix ────────────────────────────────────────────────

    #[test]
    fn accept_greedy_none_partial() {
        // drafts [11,12,13]; target picks [11,12,99,..] → accept 11,12; diverge
        // at slot 2 (99 != 13); bonus = target_pick[2] = 99.
        let r = accept_greedy_prefix(&[11, 12, 13], &[11, 12, 99, 0], None);
        assert_eq!(r.accepted, 2);
        assert_eq!(r.committed, vec![11, 12, 99]);
        assert!(!r.hit_eos);
    }

    #[test]
    fn accept_greedy_none_full() {
        // all drafts match; bonus = target_pick[3].
        let r = accept_greedy_prefix(&[11, 12, 13], &[11, 12, 13, 77], None);
        assert_eq!(r.accepted, 3);
        assert_eq!(r.committed, vec![11, 12, 13, 77]);
        assert!(!r.hit_eos);
    }

    #[test]
    fn accept_greedy_none_zero() {
        // first draft rejected; accept nothing, bonus = target_pick[0].
        let r = accept_greedy_prefix(&[11, 12], &[42, 0, 0], None);
        assert_eq!(r.accepted, 0);
        assert_eq!(r.committed, vec![42]);
        assert!(!r.hit_eos);
    }

    #[test]
    fn accept_greedy_eos_stop_midprefix() {
        // eos=2; drafts [11,2,13]; accept 11, then 2==eos → stop, NO bonus.
        let r = accept_greedy_prefix(&[11, 2, 13], &[11, 2, 13, 0], Some(2));
        assert_eq!(r.accepted, 2);
        assert_eq!(r.committed, vec![11, 2]);
        assert!(r.hit_eos);
    }

    #[test]
    fn accept_greedy_eos_as_bonus() {
        // eos=2; drafts [11] accepted; bonus = target_pick[1] = 2 == eos.
        let r = accept_greedy_prefix(&[11], &[11, 2], Some(2));
        assert_eq!(r.accepted, 1);
        assert_eq!(r.committed, vec![11, 2]);
        assert!(r.hit_eos);
    }

    // ── lower_mtp_window (MtpWindow → SpecStep) ─────────────────────────────

    #[test]
    fn lower_mtp_window_maps_committed_and_last_seed() {
        // 4 drafts offered, 2 accepted + bonus ⇒ committed = [a, b, bonus].
        let step = lower_mtp_window(MtpWindow {
            committed: vec![10, 11, 12],
            accepted: 2,
            drafts_generated: 4,
        })
        .unwrap();
        assert_eq!(step.emit.as_slice(), &[10, 11, 12]);
        assert_eq!(step.next_seed, 12); // committed.last() == bonus
        assert_eq!(step.proposed, 4);
        assert_eq!(step.accepted, 2);
        // The load-bearing loop contract still holds for the MTP lowering.
        assert_eq!(step.emit.len(), step.accepted + 1);
    }

    #[test]
    fn lower_mtp_window_single_bonus_only() {
        // 0 accepted ⇒ committed = [bonus] (still non-empty).
        let step = lower_mtp_window(MtpWindow {
            committed: vec![99],
            accepted: 0,
            drafts_generated: 4,
        })
        .unwrap();
        assert_eq!(step.emit.as_slice(), &[99]);
        assert_eq!(step.next_seed, 99);
        assert_eq!(step.accepted, 0);
    }

    #[test]
    fn lower_mtp_window_empty_is_error() {
        // An empty window would stall the daemon loop — must be an error.
        assert!(lower_mtp_window(MtpWindow {
            committed: vec![],
            accepted: 0,
            drafts_generated: 4,
        })
        .is_err());
    }

    #[test]
    fn mtp_adapter_exposes_drafter_checkpoint_positions() {
        struct CheckpointDrafter;

        impl MtpDrafter for CheckpointDrafter {
            fn mtp_prefill(
                &mut self,
                _gpu: &mut Gpu,
                _target: &mut dyn SpecTarget,
                _prompt_tokens: &[u32],
                _fill_tokens: &[u32],
                _start_pos: usize,
                _cache_hit: bool,
                _abort: &dyn Fn() -> bool,
            ) -> Result<PrefillOutcome, String> {
                unreachable!()
            }

            fn mtp_step(
                &mut self,
                _gpu: &mut Gpu,
                _target: &mut dyn SpecTarget,
                _position: usize,
                _seed: u32,
                _emitted: &[u32],
                _k: usize,
                _eos: u32,
                _grammar: Option<&mut dyn SpecGrammar>,
            ) -> Result<MtpWindow, String> {
                unreachable!()
            }

            fn mtp_reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
                Ok(())
            }

            fn mtp_free(self: Box<Self>, _gpu: &mut Gpu) {}

            fn k(&self) -> usize {
                4
            }

            fn ctx_capacity(&self) -> usize {
                32_768
            }

            fn requires_greedy(&self) -> bool {
                true
            }

            fn mtp_checkpoint_positions(&self) -> Vec<usize> {
                vec![2_048, 4_096]
            }

            fn mtp_prompt_end_checkpoint(&self) -> Option<(usize, u64)> {
                Some((4_096, 0xE17D))
            }
        }

        let spec = MtpSpeculator::new(CheckpointDrafter);
        assert_eq!(spec.checkpoint_positions(), vec![2_048, 4_096]);
        // A prompt-end descriptor is the drafter's alone to advertise: the
        // adapter forwards it, and a checkpoint position never implies one.
        assert_eq!(spec.prompt_end_checkpoint(), Some((4_096, 0xE17D)));
    }

    #[test]
    fn mtp_adapter_forwards_the_drafters_ar_step_and_retire_line() {
        struct Drafter {
            ar: bool,
            sampled_ar: bool,
            line: Option<crate::spec_retire::BreakEven>,
        }

        impl MtpDrafter for Drafter {
            fn mtp_prefill(
                &mut self,
                _gpu: &mut Gpu,
                _target: &mut dyn SpecTarget,
                _prompt_tokens: &[u32],
                _fill_tokens: &[u32],
                _start_pos: usize,
                _cache_hit: bool,
                _abort: &dyn Fn() -> bool,
            ) -> Result<PrefillOutcome, String> {
                unreachable!()
            }

            fn mtp_step(
                &mut self,
                _gpu: &mut Gpu,
                _target: &mut dyn SpecTarget,
                _position: usize,
                _seed: u32,
                _emitted: &[u32],
                _k: usize,
                _eos: u32,
                _grammar: Option<&mut dyn SpecGrammar>,
            ) -> Result<MtpWindow, String> {
                unreachable!()
            }

            fn mtp_reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
                Ok(())
            }

            fn mtp_free(self: Box<Self>, _gpu: &mut Gpu) {}

            fn k(&self) -> usize {
                4
            }

            fn ctx_capacity(&self) -> usize {
                32_768
            }

            fn requires_greedy(&self) -> bool {
                false
            }

            fn mtp_supports_ar_step(&self) -> bool {
                self.ar
            }

            fn mtp_supports_sampled_ar_step(&self) -> bool {
                self.sampled_ar
            }

            fn mtp_retire_break_even(&self) -> Option<crate::spec_retire::BreakEven> {
                self.line
            }

            // HIPF-1724: the CACTUS capability is forwarded like the AR step.
            fn supports_cactus(&self) -> bool {
                self.sampled_ar
            }
        }

        // A drafter without an AR step keeps the producer-owned floor: the
        // driver arms no retire policy for it.
        let mut plain = MtpSpeculator::new(Drafter {
            ar: false,
            sampled_ar: false,
            line: None,
        });
        assert!(!plain.supports_ar_step());
        assert!(!plain.supports_sampled_ar_step());
        assert!(!plain.supports_cactus());
        assert_eq!(plain.retire_break_even(), None);
        assert!(matches!(plain.floor_control(), FloorControl::Producer));

        // A drafter with one is forwarded as is: the count-based retire
        // policy owns its speculate-vs-AR decision, with the drafter's line.
        let line = crate::spec_retire::BreakEven {
            base: 2.0,
            per_1k_ctx: 0.25,
            per_row: 0.0,
        };
        let mut retiring = MtpSpeculator::new(Drafter {
            ar: true,
            sampled_ar: true,
            line: Some(line),
        });
        assert!(retiring.supports_ar_step());
        assert!(retiring.supports_sampled_ar_step());
        assert!(retiring.supports_cactus());
        assert_eq!(retiring.retire_break_even(), Some(line));
        assert!(matches!(
            retiring.floor_control(),
            FloorControl::Unsupported
        ));
    }

    // ── SpecEmit seam types ─────────────────────────────────────────────────

    #[test]
    fn emit_outcome_held_is_empty_no_stop() {
        let o = EmitOutcome::held();
        assert!(o.events.is_empty());
        assert!(o.stop.is_none());
    }

    #[test]
    fn spectarget_hidden_default_is_unsupported() {
        // A SpecTarget that doesn't override the DFlash hooks reports no extract
        // layers and refuses capture — so build_speculator's DFlash arm declines
        // gracefully on arches without hidden capture (e.g. minimax).
        struct Bare;
        impl SpecTarget for Bare {
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
            fn reset_recurrent(&mut self, _gpu: &mut rdna_compute::Gpu) -> Result<(), String> {
                Ok(())
            }
            fn new_spec_scratch(
                &mut self,
                _gpu: &mut rdna_compute::Gpu,
                _block_size: usize,
            ) -> Result<Box<dyn SpecScratch>, String> {
                unimplemented!()
            }
            fn spec_advance(
                &mut self,
                _gpu: &mut rdna_compute::Gpu,
                _tokens: &[u32],
                _start_pos: usize,
                _reset: bool,
                _abort: &dyn Fn() -> bool,
                _hidden_out: Option<&mut Vec<f32>>,
            ) -> Result<SpecAdvance, String> {
                unimplemented!()
            }
            fn verify_block(
                &mut self,
                _gpu: &mut rdna_compute::Gpu,
                _block: &[u32],
                _position: usize,
                _scratch: &mut dyn SpecScratch,
                _hidden_out: Option<&mut Vec<f32>>,
            ) -> Result<Vec<u32>, String> {
                unimplemented!()
            }
            fn commit_prefix(
                &mut self,
                _gpu: &mut rdna_compute::Gpu,
                _block: &[u32],
                _accept_len: usize,
                _position: usize,
                _scratch: &mut dyn SpecScratch,
            ) -> Result<(), String> {
                unimplemented!()
            }
            fn eos_token(&self) -> u32 {
                0
            }
            fn ctx_capacity(&self) -> usize {
                0
            }
        }
        let b = Bare;
        assert!(b.dflash_extract_layers().is_none());
    }

    #[test]
    fn emit_outcome_carries_events_and_stop() {
        let o = EmitOutcome {
            events: vec![
                ClientEvent::Committed { id: 42, idx: 7 },
                ClientEvent::Token("hi".to_string()),
            ],
            stop: Some(StopReason::Eos),
        };
        assert_eq!(o.events.len(), 2);
        assert_eq!(o.stop, Some(StopReason::Eos));
        // Ordering is load-bearing: committed before token, matching the
        // daemon's emit_committed_event-then-token-write order.
        assert!(matches!(
            o.events[0],
            ClientEvent::Committed { id: 42, idx: 7 }
        ));
        assert!(matches!(&o.events[1], ClientEvent::Token(t) if t == "hi"));
    }
}

#[cfg(test)]
mod prefill_outcome_tests {
    use super::PrefillOutcome;

    #[test]
    fn into_first_token_returns_the_seed() {
        let ready = PrefillOutcome::Ready { first_token: 7 };
        assert_eq!(ready.into_first_token(), Ok(7));
    }

    #[test]
    fn into_first_token_turns_an_abort_into_an_error_for_never_abort_callers() {
        assert!(PrefillOutcome::Aborted.into_first_token().is_err());
    }

    #[test]
    fn an_abort_is_distinct_from_a_ready_prefill() {
        assert_ne!(
            PrefillOutcome::Aborted,
            PrefillOutcome::Ready { first_token: 0 }
        );
        assert_eq!(PrefillOutcome::Aborted, PrefillOutcome::Aborted);
    }
}
