// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2's prompt snapshots for the engine loop ([`SessionState`]).
//!
//! A snapshot at position `p` holds, per visit slot, the KV rows `[0, p)` of
//! a full-attention visit (append-only row streams), the whole written part
//! of an SWA ring (`min(p, ring)` rows, copied as one fixed part, because the
//! ring overwrites its slots once it wraps) and the conv history. The host
//! metadata is `p` alone: every position tag is a function of `p` (slot `s`
//! holds the last position below `p` that maps to it), so a restore past a
//! ring wrap brings back exactly the ring the cold prefill left at `p`.
//!
//! The blocked prefill is split-invariant only at 64-row edges (HIPF-574
//! split probe: a split at 64, 512, 1024 or 2048 leaves the bytes of a cold
//! prefill in every visit; a split at 1, 17, 100, 777, 1023 or 2049 does
//! not). So the boundaries are the [`SESSION_STRIDE`] multiples and the
//! prompt length rounded down to [`SESSION_GRID`]: every prefill chunk then
//! starts on a 64-row edge, and a restored prefix is cold-exact. Decode rows
//! are not prefill rows, so a turn never continues the live state: a
//! follow-up restores a snapshot of its prefix and prefills the rest.

use crate::arch_model::Inkling2Bundle;
use crate::gpu::DecodeHealth;
use hipfire_runtime::session_cache::{
    stride_boundaries, RowStream, SessionDriver, SessionRoute, SessionState, SnapshotParts,
    StateLayout, StatePart,
};
use rdna_compute::Gpu;

/// Rows between two stride snapshots of a long prompt (matches the widest
/// prefill block rung so long prompts are not split smaller than legacy).
pub const SESSION_STRIDE: usize = 2048;
/// The edge a resumed prefill chunk must start on to be cold-exact.
pub const SESSION_GRID: usize = 64;

/// Ascending boundaries in `(after, up_to]`: the stride multiples and the
/// prompt length rounded down to the grid.
fn boundaries(prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
    let mut out = stride_boundaries(SESSION_STRIDE, prompt, None, after, up_to);
    let grid_end = prompt.len() / SESSION_GRID * SESSION_GRID;
    if grid_end > after && grid_end <= up_to {
        out.push(grid_end);
        out.sort_unstable();
        out.dedup();
    }
    out
}

/// The tag of ring slot `slot` after `p` rows were written in order: the
/// last position below `p` that maps to it, 0 for a slot never written.
fn slot_tag(slot: usize, p: usize, ring: usize) -> u32 {
    if slot >= p {
        0
    } else {
        (slot + (p - 1 - slot) / ring * ring) as u32
    }
}

/// Validate decode health before copying snapshot bytes onto `gs`: `Ok(false)`
/// = already usable, `Ok(true)` = must run `reset_session_state(gpu)` first,
/// `Err` = quarantined (unproven device retirement; refuse without touching it).
fn check_restore_health(gs: &crate::gpu::Inkling2GpuState) -> Result<bool, String> {
    match gs.decode_health() {
        DecodeHealth::Usable => Ok(false),
        DecodeHealth::NeedsReset => Ok(true),
        DecodeHealth::Quarantined => Err(gs.check_decode_health().unwrap_err().into()),
    }
}

fn meta_position(meta: &[u8]) -> Result<usize, String> {
    let bytes: [u8; 8] = meta
        .try_into()
        .map_err(|_| "inkling2 session snapshot shape mismatch".to_string())?;
    Ok(u64::from_le_bytes(bytes) as usize)
}

impl Inkling2Bundle {
    /// Run `f` with the session driver taken out, so it can drive `self` as
    /// its [`SessionState`]. `None` without a cache.
    pub(crate) fn with_session<R>(
        &mut self,
        f: impl FnOnce(&mut SessionDriver, &mut Self) -> R,
    ) -> Option<R> {
        let mut session = self.gpu_state.as_mut()?.session.take()?;
        let result = f(&mut session, self);
        if let Some(gs) = self.gpu_state.as_mut() {
            gs.session = Some(session);
        }
        Some(result)
    }

    pub(crate) fn session(&self) -> Option<&SessionDriver> {
        self.gpu_state.as_ref()?.session.as_ref()
    }

    /// Attach the engine loop's snapshot cache.
    pub fn attach_session_cache(&mut self, cache: hipfire_runtime::session_cache::SessionCache) {
        if let Some(gs) = self.gpu_state.as_mut() {
            gs.session = Some(SessionDriver::new(cache));
        }
    }

    /// Device bytes of one snapshot at [`SESSION_STRIDE`] rows.
    pub fn session_snapshot_bytes(&self) -> usize {
        let Some(gs) = self.gpu_state.as_ref() else {
            return 0;
        };
        let p = SESSION_STRIDE.min(gs.max_seq);
        (0..gs.visit_rows.len())
            .map(|v| {
                let kv: usize = gs.k_cache[v]
                    .iter()
                    .chain(&gs.v_cache[v])
                    .map(|t| t.byte_size() / gs.visit_rows[v] * p.min(gs.visit_rows[v]))
                    .sum();
                kv + gs.conv[v].byte_size()
            })
            .sum()
    }

    /// The live state's layout at `position`: per visit its full-attention
    /// KV rows or its written SWA ring, then its conv history.
    fn layout(&self, position: usize) -> Result<StateLayout<'_>, String> {
        let gs = self
            .gpu_state
            .as_ref()
            .ok_or("inkling2 session: no GPU state")?;
        let mut fixed = Vec::new();
        let mut rows = Vec::new();
        for v in 0..gs.visit_rows.len() {
            let ring = gs.visit_rows[v];
            for t in gs.k_cache[v].iter().chain(&gs.v_cache[v]) {
                let row_bytes = t.byte_size() / ring;
                if ring >= gs.max_seq {
                    rows.push(RowStream {
                        buf: &t.buf,
                        row_bytes,
                        rows: position,
                    });
                } else {
                    fixed.push(StatePart {
                        buf: &t.buf,
                        offset: 0,
                        bytes: position.min(ring) * row_bytes,
                    });
                }
            }
            fixed.push(StatePart {
                buf: &gs.conv[v].buf,
                offset: 0,
                bytes: gs.conv[v].byte_size(),
            });
        }
        Ok(StateLayout { fixed, rows })
    }
}

impl SessionState for Inkling2Bundle {
    /// AR only, on the blocked prefill (its split rule is the one measured).
    /// The KV codec, the context (it sizes the SWA rings) and the block rows
    /// are part of the scope.
    fn snapshot_scope(&self, route: SessionRoute) -> Option<String> {
        let gs = self.gpu_state.as_ref()?;
        let rows = gs.prefill_scratch.as_ref()?.rows();
        (route == SessionRoute::Ar).then(|| {
            format!(
                "inkling2/{}/seq{}/rows{rows}",
                gs.kv_codec.name(),
                gs.max_seq
            )
        })
    }

    fn snapshot_boundaries(&self, prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
        boundaries(prompt, after, up_to)
    }

    fn snapshot_parts(
        &mut self,
        _route: SessionRoute,
        position: usize,
    ) -> Result<SnapshotParts<'_>, String> {
        let gs = self
            .gpu_state
            .as_ref()
            .ok_or("inkling2 session: no GPU state")?;
        gs.check_decode_health().map_err(String::from)?;
        let at = gs.seq_pos;
        if at != position {
            return Err(format!(
                "inkling2 session capture: state at {at}, not {position}"
            ));
        }
        Ok(SnapshotParts {
            meta: (position as u64).to_le_bytes().to_vec(),
            layout: self.layout(position)?,
        })
    }

    fn restore_parts(
        &mut self,
        gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<StateLayout<'_>, String> {
        let position = meta_position(meta)?;
        let gs = self
            .gpu_state
            .as_mut()
            .ok_or("inkling2 session: no GPU state")?;
        if position == 0 || position >= gs.max_seq || gs.verify_open {
            return Err(format!(
                "inkling2 session restore: position {position} on a state of {} rows",
                gs.max_seq
            ));
        }
        if check_restore_health(gs)? {
            // Clear a NeedsReset latch by joining and zeroing conv before the
            // snapshot bytes land on the state; a failed join quarantines.
            gs.reset_session_state(gpu)?;
        }
        self.layout(position)
    }

    /// The host cursors of a cold prefill of `position` rows.
    fn finish_restore(
        &mut self,
        _gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<(), String> {
        let position = meta_position(meta)?;
        let gs = self
            .gpu_state
            .as_mut()
            .ok_or("inkling2 session: no GPU state")?;
        gs.check_decode_health().map_err(String::from)?;
        for v in 0..gs.visit_rows.len() {
            let ring = gs.visit_rows[v];
            for (slot, tag) in gs.visit_pos_tags[v].iter_mut().enumerate() {
                *tag = slot_tag(slot, position, ring);
            }
            gs.visit_cap[v] = position;
        }
        gs.seq_pos = position;
        self.state.seq_pos = position;
        Ok(())
    }

    fn live_position(&self, route: SessionRoute) -> Option<usize> {
        let gs = self.gpu_state.as_ref()?;
        (route == SessionRoute::Ar && !gs.verify_open && gs.check_decode_health().is_ok())
            .then_some(gs.seq_pos)
    }

    /// The KV and conv state are allocated for the admitted context at load.
    fn growth_reserve_bytes(&self, _gpu: &Gpu, _through: usize) -> u64 {
        0
    }

    fn reset(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if let Some(gs) = self.gpu_state.as_mut() {
            gs.reset_session_state(gpu)?;
        }
        self.state.seq_pos = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tags `commit_step_rows` leaves after writing positions `0..p` in
    /// order, for a ring and a full visit, equal [`slot_tag`].
    #[test]
    fn slot_tags_match_sequential_writes() {
        for ring in [8usize, 64] {
            for p in 0..3 * ring + 5 {
                let mut tags = vec![0u32; ring];
                for pos in 0..p {
                    tags[pos % ring] = pos as u32;
                }
                let derived: Vec<u32> = (0..ring).map(|s| slot_tag(s, p, ring)).collect();
                assert_eq!(derived, tags, "ring {ring} p {p}");
            }
        }
    }

    #[test]
    fn boundaries_are_stride_multiples_and_the_grid_end() {
        let prompt = vec![0u32; 2600];
        assert_eq!(boundaries(&prompt, 0, 2600), vec![2048, 2560]);
        assert_eq!(boundaries(&prompt, 2048, 2600), vec![2560]);
        assert_eq!(boundaries(&prompt[..100], 0, 100), vec![64]);
        assert!(boundaries(&prompt[..63], 0, 63).is_empty());
    }

    #[test]
    fn restore_health_gate_handles_usable_needs_reset_and_quarantined() {
        let mut gs = crate::gpu::Inkling2GpuState::cpu_stub();
        assert_eq!(check_restore_health(&gs).unwrap(), false);

        gs.latch_decode_needs_reset("eager step failed");
        assert_eq!(check_restore_health(&gs).unwrap(), true);

        gs.latch_decode_quarantined("join failed");
        let err = check_restore_health(&gs).unwrap_err();
        assert!(err.contains("quarantined"), "{err}");
    }
}
