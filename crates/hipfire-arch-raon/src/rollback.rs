// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
//! Recurrence-only rollback of a partially accepted DFlash2 verify window.
//!
//! The verify over a block of `rows` rows advances every RDA layer's recurrent
//! matrix and q/k/v conv history by all `rows`. A partial accept keeps only the
//! first `keep` rows. Instead of restoring the snapshot and running a second
//! full forward over those rows (projections, mHC, MLA, MoE and RDA), only what
//! the discarded rows corrupted is rebuilt:
//!
//! 1. the armed verify recorded, per RDA layer, the inputs of the recurrence
//!    (`q, k, v', log_alpha, beta`, the outputs of `raon_rda_prepare`) and the
//!    raw pre-conv projections (`q_raw, k_raw, v_raw`) of every row into the
//!    [`RdaRing`] (no copy: the forward writes those planes in place of its
//!    scratch ones, see [`crate::forward::RdaRing`]);
//! 2. [`RaonBundle::rollback_rows`] restores the persistent-slab snapshot
//!    (RDA matrices, conv histories, device `seq_len`; the mirror watermark is
//!    clamped by [`crate::state::RaonState::restore`]), then runs one
//!    `Step::Rda(RdaStage::Rollback)` over every RDA layer with this slot as
//!    its one lane (HIPF-942): one launch reruns each layer's recurrence over
//!    the first `keep` recorded rows from the snapshot into the live slab,
//!    with the forward's geometry and strides (no output), and one launch
//!    rebuilds each conv history as the last `K - 1 = 3` rows of
//!    `snapshot_history ++ raw_inputs[..keep]`;
//! 3. the length is set to `position + keep`. The MLA latent rows past it are
//!    dead and rewritten by the next forward; mHC carries no state.
//!
//! # Conv history is the raw pre-conv input
//!
//! `causal_conv_depthwise_silu_rows_f32` (`kernels/src/causal_conv_depthwise_rows.hip:8-10`,
//! `:84-90`) forms `padded = [hist[0..K-2] (oldest -> newest), in[0..N-1]]` and
//! stores `hist_out[j, c] = padded[N + j, c]` for `j < K - 1`, with `hist_out`
//! rows `hist_tap_stride` apart (`rdna-compute/src/gated_delta_vector.rs:270-272`,
//! `:294`; `hipfire_dispatch::pipeline::rda` passes `hist_tap_stride = P`). `padded[i]` is a raw input
//! row (never a post-conv value, `:84-90` read `in[]` not `out[]`), so after
//! `keep` rows the history is `padded[keep .. keep + 3]`, the layout
//! `[conv_hist = 3, channels]` oldest -> newest of [`crate::state::RaonState::conv_q`].
//!
//! # Switch
//!
//! The process default is `recurrence`; the rollback-mode environment variable
//! (see `docs/env-vars.md`, Raon section) set to `replay` selects the previous
//! behavior (restore + full eager replay through the batched forward). It is
//! read once per process through the `[developer]` namespace;
//! [`RaonBundle::set_dflash_rollback_mode`] overrides it per bundle (oracle).
//! On an arch without the RDA lane rollback (every non-wave32 arch, HIPF-942)
//! `recurrence` resolves to `replay` ([`RollbackMode::on_arch`]).

use std::sync::LazyLock;

use rdna_compute::{DType, Gpu, GpuTensor};

use crate::bundle::RaonBundle;
use crate::forward::{forward_rows_verify_tapped, RdaRing};
use crate::spec_impl::RaonSpecState;
use crate::state::{ConvSlabLayout, PersistLayout, RaonStateSnapshot};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::pipeline::rda::{
    rda_lanes_supported, RdaGeometry, RdaRollbackLayer, RdaRollbackOp, RdaSlabLayer, RdaStage,
    RdaTape, RecLane,
};
use hipfire_dispatch::pipeline::Step;

/// Environment variable selecting the partial-accept rollback ([`RollbackMode`]).
pub const ROLLBACK_ENV: &str = "HIPFIRE_RAON_DFLASH_ROLLBACK";

/// How a partial accept repairs the over-advanced recurrent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollbackMode {
    /// Restore the snapshot, rerun only the RDA recurrence over the kept rows
    /// from the verify's recorded inputs, rebuild the conv history (default).
    Recurrence,
    /// Restore the snapshot and replay the kept rows through the full eager
    /// batched forward (the kill switch).
    Replay,
}

impl RollbackMode {
    /// Parse the environment value: unset/empty/`recurrence` or `replay`;
    /// anything else is a named error, never a silent fallback.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("recurrence") => Ok(Self::Recurrence),
            Some("replay") => Ok(Self::Replay),
            Some(other) => Err(format!(
                "{ROLLBACK_ENV}={other:?}: expected `recurrence` or `replay`"
            )),
        }
    }

    /// The process default, read once.
    pub fn process_default() -> Result<Self, String> {
        static MODE: LazyLock<Result<RollbackMode, String>> = LazyLock::new(|| {
            RollbackMode::parse(
                rdna_compute::FeatureFlags::process()
                    .raon_dflash_rollback
                    .as_deref(),
            )
        });
        MODE.clone()
    }

    /// The mode this arch runs: `Recurrence` needs the RDA lane rollback step,
    /// which refuses every non-wave32 arch (HIPF-942), so there it falls back
    /// to `Replay`.
    pub fn on_arch(self, arch_caps: &rdna_compute::arch_caps::ArchCaps) -> Self {
        if self == Self::Recurrence && !rda_lanes_supported(arch_caps) {
            Self::Replay
        } else {
            self
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recurrence => "recurrence",
            Self::Replay => "replay",
        }
    }
}

/// Owner of the per-RDA-layer recurrence-input ring: `layers[ri]` holds
/// `max_rows` rows of every plane ([`RdaRing::layer_elems`]). `ticket` is the
/// `(position, rows)` of the verify whose inputs it holds.
pub(crate) struct RdaRingBuf {
    pub(crate) max_rows: usize,
    pub(crate) layers: Vec<GpuTensor>,
    pub(crate) ticket: Option<(usize, usize)>,
}

impl RdaRingBuf {
    fn alloc(
        gpu: &mut Gpu,
        geom: &RdaGeometry,
        n_rda: usize,
        max_rows: usize,
    ) -> Result<Self, String> {
        let elems = RdaRing::layer_elems(max_rows, geom.proj(), geom.n_heads);
        let mut layers: Vec<GpuTensor> = Vec::with_capacity(n_rda);
        for _ in 0..n_rda {
            match gpu.alloc_tensor(&[elems], DType::F32) {
                Ok(t) => layers.push(t),
                Err(e) => {
                    for t in layers {
                        let _ = gpu.free_tensor(t);
                    }
                    return Err(format!(
                        "raon1_mini: alloc RDA rollback ring ({n_rda} x {elems} F32): {e:?}"
                    ));
                }
            }
        }
        Ok(Self {
            max_rows,
            layers,
            ticket: None,
        })
    }
}

impl RaonSpecState {
    /// The forward-side ring handle (`None` until [`RaonBundle::ensure_rda_ring`]).
    pub(crate) fn ring(&self) -> Option<RdaRing<'_>> {
        self.ring.as_ref().map(|r| RdaRing {
            layers: &r.layers,
            max_rows: r.max_rows,
        })
    }

    /// Graph-key word of the ring: every layer's address and the row capacity
    /// (0 = no ring). Changes only when [`RaonBundle::ensure_rda_ring`] reallocates.
    pub(crate) fn ring_binding(&self) -> u64 {
        let Some(ring) = self.ring() else {
            return 0;
        };
        let mut words = Vec::new();
        ring.binding_words(&mut words);
        words.into_iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| {
            (h ^ w).wrapping_mul(0x0100_0000_01b3)
        }) | 1
    }

    /// The ring now holds the inputs of the verify of `rows` rows at `position`
    /// (an armed eager verify records it; a replayed graph calls this itself).
    pub(crate) fn mark_ring_recorded(&mut self, position: usize, rows: usize) {
        if let Some(r) = self.ring.as_mut() {
            r.ticket = Some((position, rows));
        }
    }

    pub(crate) fn clear_ring_ticket(&mut self) {
        if let Some(r) = self.ring.as_mut() {
            r.ticket = None;
        }
    }

    pub(crate) fn ring_ticket(&self) -> Option<(usize, usize)> {
        self.ring.as_ref().and_then(|r| r.ticket)
    }
}

fn validate_lane_rollbacks(
    kept: &[(usize, usize, usize, usize)],
    spans: &[(usize, usize, usize)],
) -> Result<(), String> {
    for (i, &(lane, row0, block_len, keep)) in kept.iter().enumerate() {
        if keep > block_len || !spans.contains(&(lane, row0, block_len)) {
            return Err(format!("Raon rollback: keep {keep} does not match lane {lane} at {row0} for {block_len} rows"));
        }
        if kept[..i].iter().any(|previous| previous.0 == lane) {
            return Err(format!(
                "raon1_mini rollback: lane {lane} appears more than once"
            ));
        }
    }
    Ok(())
}

fn run_rollback(
    gpu: &mut Gpu,
    geom: RdaGeometry,
    tapes: &[RdaTape],
    layout: ConvSlabLayout,
    persist: &PersistLayout,
    lanes: &[RecLane<'_>],
    rows: usize,
) -> Result<(), String> {
    let layers: Vec<_> = tapes
        .iter()
        .enumerate()
        .map(|(ri, tape)| {
            let conv = layout.conv_off + ri * layout.layer_stride;
            RdaRollbackLayer {
                tape,
                slab: RdaSlabLayer {
                    state: persist.rda_off + ri * persist.rda_stride,
                    hist_q: conv,
                    hist_k: conv + layout.plane_pitch,
                    hist_v: conv + 2 * layout.plane_pitch,
                },
            }
        })
        .collect();
    let program = [Step::Rda(RdaStage::Rollback(RdaRollbackOp {
        geom,
        layers: &layers,
        lanes,
        rows,
    }))];
    let ctx = DispatchCtx::new(gpu);
    crate::forward::run(gpu, &ctx, &program).map_err(|e| format!("raon1_mini rollback: {e}"))
}

fn check_rollback_layout(layout: ConvSlabLayout, geom: RdaGeometry) -> Result<(), String> {
    let hist = geom.conv_kernel - 1;
    let proj = geom.proj();
    if layout.cols != proj || layout.hist != hist {
        return Err(format!(
            "raon1_mini rollback: conv history is [{}, {}] per plane, RDA needs [{hist}, {proj}]",
            layout.hist, layout.cols
        ));
    }
    Ok(())
}

impl RaonBundle {
    /// Restore each shortened packed lane from its pre-window snapshot.
    /// Snapshots and the packed tape stay valid for a later shorter trim.
    pub(crate) fn rollback_lanes(
        &mut self,
        gpu: &mut Gpu,
        kept: &[(usize, usize, usize, usize)],
    ) -> Result<(), String> {
        let rows = self.lanes.verify_rows;
        validate_lane_rollbacks(kept, &self.lanes.spans)?;
        if !kept.iter().any(|&(_, _, block_len, keep)| keep < block_len) {
            return Ok(());
        }

        let geom = *self.work.rda_geom();
        let ring = self
            .spec
            .ring()
            .ok_or("raon1_mini rollback: the packed RDA ring is not allocated")?;
        ring.check(&geom, self.config.n_rda(), rows)?;
        let tapes: Vec<_> = (0..self.config.n_rda())
            .map(|ri| ring.tape(ri, &geom))
            .collect();

        // All slots have the resident layout. The rollback kernels write the
        // entire recurrent state and history from the snapshot, not from dst.
        let layout = self.state.conv_slab_layout()?;
        check_rollback_layout(layout, geom)?;
        let lanes: Vec<_> = kept
            .iter()
            .filter(|&&(_, _, len, keep)| keep > 0 && keep < len)
            .map(|&(lane, row0, _, keep)| RecLane {
                src: self.lanes.snapshots[lane].tensor(),
                dst: self.lanes.states[lane].persist_tensor(),
                row0,
                rows: keep,
            })
            .collect();
        if !lanes.is_empty() {
            run_rollback(
                gpu,
                geom,
                &tapes,
                layout,
                self.state.persist_layout(),
                &lanes,
                rows,
            )?;
        }
        for &(lane, _, len, keep) in kept {
            if keep == len {
                continue;
            }
            let state = &mut self.lanes.states[lane];
            let snapshot = &self.lanes.snapshots[lane];
            if keep == 0 {
                state.restore(gpu, snapshot)?;
            } else {
                let end = snapshot.n_tokens() + keep;
                state.set_n_tokens(gpu, end)?;
                state.clamp_mirror_valid_rows(end);
            }
        }
        Ok(())
    }
}

impl RaonBundle {
    /// Override the partial-accept rollback of this bundle (the process default
    /// comes from [`ROLLBACK_ENV`]). Takes effect for the next verify: the ring
    /// is armed by the verify, so a mode switched between a verify and its
    /// commit is refused by [`Self::rollback_rows`].
    pub fn set_dflash_rollback_mode(&mut self, mode: RollbackMode) {
        self.spec.rollback = Some(mode);
    }

    /// The effective rollback mode: the per-bundle override, else the process
    /// default, resolved for the arch of `gpu` ([`RollbackMode::on_arch`]).
    pub fn dflash_rollback_mode(&self, gpu: &Gpu) -> Result<RollbackMode, String> {
        match self.spec.rollback {
            Some(m) => Ok(m),
            None => RollbackMode::process_default(),
        }
        .map(|m| m.on_arch(&gpu.arch_caps))
    }

    /// Size the recurrence-input ring for verify blocks of up to `rows` rows
    /// (`new_spec_scratch`). Reallocates (moving every address) only when it
    /// must grow.
    pub(crate) fn ensure_rda_ring(&mut self, gpu: &mut Gpu, rows: usize) -> Result<(), String> {
        if self.spec.ring.as_ref().is_some_and(|r| r.max_rows >= rows) {
            return Ok(());
        }
        let geom = *self.work.rda_geom();
        let ring = RdaRingBuf::alloc(gpu, &geom, self.config.n_rda(), rows)?;
        if let Some(old) = self.spec.ring.replace(ring) {
            for t in old.layers {
                let _ = gpu.free_tensor(t);
            }
        }
        Ok(())
    }

    /// One verify forward over `block` at the slot's current position: the
    /// batched forward with no logits, the DFlash2 device capture landing at
    /// `capture_row0` (when given) and the rollback ring armed when the mode is
    /// [`RollbackMode::Recurrence`] (the launch sequence is the unarmed one;
    /// only the RDA pointers move).
    /// Records the ring ticket `(position, block.len())` on success.
    pub(crate) fn forward_verify_chunk(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        capture_row0: Option<usize>,
    ) -> Result<(), String> {
        let arm = self.dflash_rollback_mode(gpu)? == RollbackMode::Recurrence;
        if arm && self.spec.ring.is_none() {
            return Err("raon1_mini verify: the RDA rollback ring is not allocated \
                        (new_spec_scratch not called)"
                .into());
        }
        self.spec.clear_ring_ticket();
        let pos = self.state.n_tokens() as u32;
        // Census observer (oracle only): taken out so the forward can borrow `spec`.
        let mut census = self.spec.census_tap.take();
        let forwarded = {
            let capture = capture_row0.map(|r| self.spec.capture(r)).transpose()?;
            let ring = if arm { self.spec.ring() } else { None };
            forward_rows_verify_tapped(
                &self.config,
                &self.weights,
                &mut self.state,
                &mut self.scratch,
                &mut self.work,
                gpu,
                block,
                pos,
                false,
                capture.as_ref(),
                ring.as_ref(),
                census
                    .as_mut()
                    .map(|t| &mut **t as crate::forward::LayerTap<'_>),
            )
        };
        self.spec.census_tap = census;
        forwarded?;
        if arm {
            self.spec.mark_ring_recorded(position, block.len());
        }
        Ok(())
    }

    /// Roll a verify of `rows` rows at `position` back to its first `keep`
    /// rows (`1..rows`): restore `snapshot`, rerun every RDA layer's recurrence
    /// over the recorded inputs of the kept rows, rebuild the conv histories,
    /// set the length to `position + keep`. See the module documentation.
    pub(crate) fn rollback_rows(
        &mut self,
        gpu: &mut Gpu,
        snapshot: &RaonStateSnapshot,
        position: usize,
        rows: usize,
        keep: usize,
    ) -> Result<(), String> {
        if keep == 0 || keep >= rows {
            return Err(format!(
                "raon1_mini rollback: keep {keep} outside 1..{rows} rows"
            ));
        }
        if self.spec.ring_ticket() != Some((position, rows)) {
            return Err(format!(
                "raon1_mini rollback: the RDA ring holds {:?}, not the verify of {rows} rows at \
                 {position} (was it verified under {} = recurrence?)",
                self.spec.ring_ticket(),
                ROLLBACK_ENV
            ));
        }
        let geom = *self.work.rda_geom();
        let layout = self.state.conv_slab_layout()?;
        check_rollback_layout(layout, geom)?;

        self.state.restore(gpu, snapshot)?;
        let ring = self.spec.ring().expect("ring ticket implies a ring");
        let tapes: Vec<_> = (0..self.config.n_rda())
            .map(|ri| ring.tape(ri, &geom))
            .collect();
        let persist = *self.state.persist_layout();
        // The one slot uses tape row zero; the shared helper also handles packed lane rows.
        let lanes = [RecLane {
            src: snapshot.tensor(),
            dst: self.state.persist_tensor(),
            row0: 0,
            rows: keep,
        }];
        run_rollback(gpu, geom, &tapes, layout, &persist, &lanes, rows)?;
        self.state.set_n_tokens(gpu, position + keep)
    }
}

#[cfg(test)]
mod tests {
    use super::{validate_lane_rollbacks, RollbackMode};
    use rdna_compute::arch_caps::ArchCaps;
    use rdna_compute::feature_flags::FeatureFlags;
    use std::sync::Arc;

    #[test]
    fn recurrence_falls_back_to_replay_off_wave32() {
        let caps = |arch: &str| ArchCaps::new(arch, Arc::new(FeatureFlags::for_test(arch)));
        for arch in [
            "gfx1010", "gfx1030", "gfx1036", "gfx1100", "gfx1151", "gfx1201",
        ] {
            let c = caps(arch);
            assert_eq!(
                RollbackMode::Recurrence.on_arch(&c),
                RollbackMode::Recurrence,
                "{arch}"
            );
            assert_eq!(
                RollbackMode::Replay.on_arch(&c),
                RollbackMode::Replay,
                "{arch}"
            );
        }
        for arch in ["gfx906", "gfx908", "gfx90a", "gfx90c", "gfx942", "gfx9999"] {
            let c = caps(arch);
            assert_eq!(
                RollbackMode::Recurrence.on_arch(&c),
                RollbackMode::Replay,
                "{arch}"
            );
            assert_eq!(
                RollbackMode::Replay.on_arch(&c),
                RollbackMode::Replay,
                "{arch}"
            );
        }
    }

    #[test]
    fn packed_lane_rollbacks_validate_ranges_and_reject_duplicate_lanes() {
        let kept = [(0, 2, 3, 1), (1, 5, 2, 2)];
        let spans = [(0, 2, 3), (1, 5, 2)];
        assert!(validate_lane_rollbacks(&kept, &spans).is_ok());
        assert!(validate_lane_rollbacks(&[(1, 5, 2, 1)], &spans).is_ok());
        assert!(validate_lane_rollbacks(&[(0, 5, 2, 1)], &spans).is_err());
        assert!(validate_lane_rollbacks(&[(0, 2, 3, 4)], &spans).is_err());
        assert!(validate_lane_rollbacks(&[kept[0], kept[0]], &spans).is_err());
        // A kept row whose (lane, row0, block_len) matches no span is refused
        // even when the lane and the length each appear in some span
        // (HIPF-2071 S2).
        assert!(validate_lane_rollbacks(&[(1, 0, 2, 1)], &[(0, 0, 3), (1, 3, 2)]).is_err());
    }
}
