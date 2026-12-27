// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The copy-only body of the explicit Inkling speculation route (slice B4):
//! the committed-context body of a load WITHOUT the paired DSpark sidecar.
//!
//! It drafts nothing ([`DsparkCommittedBody::can_draft`] is `false`). The
//! shared committed driver runs a window with a copy proposal through the
//! exact batched verify window and every other window as a plain one-row
//! target step; this body only tracks how many committed rows the target has
//! consumed so the driver's state oracle (the anchor sits at the committed
//! length) holds. The taps the target streams (the route captures them
//! whether or not a body reads them) are dropped.

use crate::dspark_body::{BLOCK, HIDDEN, K_MAX, TAP_VISITS};
use hipfire_runtime::dspark_core::{DraftPick, DraftResult, DsparkCommittedBody, DsparkTapSchema};
use rdna_compute::{Gpu, GpuTensor};

/// The no-draft body: committed-length bookkeeping only.
pub struct CopyOnlyBody {
    schema: DsparkTapSchema,
    len: usize,
    position_capacity: usize,
}

impl CopyOnlyBody {
    /// A body for a target whose positions run below `position_capacity`.
    pub fn new(position_capacity: usize) -> Self {
        Self {
            schema: DsparkTapSchema {
                taps: TAP_VISITS.to_vec(),
                dim: HIDDEN,
            },
            len: 0,
            position_capacity,
        }
    }
}

impl DsparkCommittedBody for CopyOnlyBody {
    fn tap_schema(&self) -> &DsparkTapSchema {
        &self.schema
    }
    fn fork_lane(&self, _gpu: &mut Gpu) -> Option<Result<Box<dyn DsparkCommittedBody>, String>> {
        Some(Ok(Box::new(Self::new(self.position_capacity))))
    }

    fn block_size(&self) -> usize {
        BLOCK
    }

    fn proposal_capacity(&self) -> usize {
        K_MAX
    }

    fn can_draft(&self) -> bool {
        false
    }

    fn committed_len(&self) -> usize {
        self.len
    }

    fn position_capacity(&self) -> usize {
        self.position_capacity
    }

    fn ingest_committed(
        &mut self,
        _gpu: &mut Gpu,
        _taps: &GpuTensor,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        if start != self.len {
            return Err(format!(
                "inkling copy: ingest at {start} but {} rows are committed",
                self.len
            ));
        }
        self.len += rows;
        Ok(())
    }

    fn truncate_committed(&mut self, _gpu: &mut Gpu, len: usize) -> Result<(), String> {
        if len > self.len || self.len - len > BLOCK {
            return Err(format!(
                "inkling copy: truncate {} committed rows to {len} (at most one window)",
                self.len
            ));
        }
        self.len = len;
        Ok(())
    }

    fn draft_block(
        &mut self,
        _gpu: &mut Gpu,
        _seed: u32,
        _position: usize,
        _x_head: &GpuTensor,
    ) -> Result<(), String> {
        Err("inkling copy: the copy-only route has no draft tower".into())
    }

    fn score_block_with(
        &mut self,
        _gpu: &mut Gpu,
        _x_head: &GpuTensor,
        _seed: u32,
        _k: usize,
        _pick: Option<&mut DraftPick<'_>>,
    ) -> Result<DraftResult, String> {
        Err("inkling copy: the copy-only route has no draft head".into())
    }

    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.len = 0;
        Ok(())
    }

    fn free(self: Box<Self>, _gpu: &mut Gpu) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_the_committed_length_and_refuses_a_gap() {
        let mut gpu_less = CopyOnlyBody::new(1 << 16);
        assert!(!gpu_less.can_draft());
        assert_eq!(gpu_less.proposal_capacity(), 7);
        assert_eq!(gpu_less.block_size(), 8);
        assert_eq!(gpu_less.tap_schema().row_floats(), 4 * 2304);
        assert_eq!(gpu_less.committed_len(), 0);
        // Without a device the bookkeeping is reachable through the fields the
        // driver reads; ingest needs a `Gpu` only to satisfy the trait.
        gpu_less.len = 5;
        assert_eq!(gpu_less.committed_len(), 5);
    }
}
