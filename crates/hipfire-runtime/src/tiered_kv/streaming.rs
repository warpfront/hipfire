// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Bounded, synchronous streaming prefill for the lab route. Planning never advances state.
//! Complete the chunk, archive and stage before adopting the next frontier.
//! On failure the one-shot owner must stop, not replay DeltaNet.

use super::{invalid, product, FixedKvWindow, PinnedKvArchive};
use hip_bridge::{HipError, HipResult};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingStep {
    pub absolute_start: usize,
    pub absolute_end: usize,
    pub packed_start: usize,
    pub archive_source_rows: Vec<usize>,
    pub carry_source_row: usize,
    pub carry_rows: usize,
    pub next_selected_starts: Vec<usize>,
}

/// Deterministic sink + recent policy used only by the diagnostic owner.
pub fn sink_recent(
    block: usize,
    window_blocks: usize,
    completed_rows: usize,
) -> HipResult<Vec<usize>> {
    if block == 0 || window_blocks < 2 || !completed_rows.is_multiple_of(block) {
        return Err(invalid("tiered prefill: invalid selection geometry"));
    }
    let complete = completed_rows / block;
    if complete <= window_blocks {
        return Ok((0..complete).map(|i| i * block).collect());
    }
    Ok(std::iter::once(0)
        .chain((complete - (window_blocks - 1)..complete).map(|i| i * block))
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub fn plan_step(
    block: usize,
    window_blocks: usize,
    chunk_limit: usize,
    physical_cap: usize,
    logical_cap: usize,
    absolute_start: usize,
    tokens: usize,
) -> HipResult<StreamingStep> {
    if chunk_limit == 0 || tokens == 0 || tokens > chunk_limit || block == 0 {
        return Err(invalid("tiered prefill: empty or oversized chunk"));
    }
    let absolute_end = absolute_start
        .checked_add(tokens)
        .ok_or_else(|| invalid("tiered prefill: logical extent overflow"))?;
    if absolute_end > logical_cap || absolute_end > i32::MAX as usize {
        return Err(invalid("tiered prefill: logical capacity exceeded"));
    }
    let complete_before = absolute_start / block * block;
    let before = sink_recent(block, window_blocks, complete_before)?;
    let selected_rows = product(before.len(), block)?;
    let packed_start = selected_rows
        .checked_add(absolute_start % block)
        .ok_or_else(|| invalid("tiered prefill: packed extent overflow"))?;
    if packed_start
        .checked_add(tokens)
        .is_none_or(|end| end > physical_cap)
    {
        return Err(invalid("tiered prefill: fixed device capacity exceeded"));
    }
    let complete_after = absolute_end / block * block;
    let new_blocks = (complete_after - complete_before) / block;
    let carry_source_row = selected_rows + new_blocks * block;
    Ok(StreamingStep {
        absolute_start,
        absolute_end,
        packed_start,
        archive_source_rows: (0..new_blocks).map(|i| selected_rows + i * block).collect(),
        carry_source_row,
        carry_rows: absolute_end % block,
        next_selected_starts: sink_recent(block, window_blocks, complete_after)?,
    })
}

/// Captured from device source rows before archive or staging. These hashes
/// are independent of the archive's block map and the later carry readback.
pub struct BlockEvidence {
    pub absolute_start: usize,
    pub source_row: usize,
    pub first_fa_k: String,
    pub first_fa_v: String,
}

pub struct ChunkReceipt<T> {
    pub step: StreamingStep,
    pub output: T,
    pub blocks: Vec<BlockEvidence>,
    pub stage_bytes: usize,
    pub verified: usize,
    pub carry_hash: String,
    pub carry_verified: usize,
    pub committed: usize,
    pub host_bytes: usize,
}

/// Borrows one fresh archive and its matching fixed allocation. Forward must
/// write only the requested append into the window's physical KV aliases.
/// A failed stateful step may have advanced recurrent state: discard the
/// request, never retry that forward or publish the partly installed map.
pub struct StreamingPrefill<'a> {
    archive: &'a mut PinnedKvArchive,
    window: &'a mut FixedKvWindow,
    chunk: usize,
    logical: usize,
    absolute: usize,
    visible: usize,
    poisoned: bool,
}

impl<'a> StreamingPrefill<'a> {
    pub fn new(
        archive: &'a mut PinnedKvArchive,
        window: &'a mut FixedKvWindow,
        chunk: usize,
        logical: usize,
    ) -> HipResult<Self> {
        let c = archive.layout.config;
        if archive.layout != window.layout
            || archive.committed_tokens() != 0
            || c.window_blocks < 2
            || logical == 0
            || chunk == 0
            || chunk
                .checked_add(c.block_tokens - 1)
                .is_none_or(|n| n > c.generation_tokens)
        {
            return Err(invalid(
                "tiered prefill: invalid initial archive/window or chunk reserve",
            ));
        }
        archive.stage(window, &[])?;
        Ok(Self {
            archive,
            window,
            chunk,
            logical,
            absolute: 0,
            visible: 0,
            poisoned: false,
        })
    }

    /// Published absolute and packed frontiers, never a partial step.
    pub fn frontier(&self) -> HipResult<(usize, usize)> {
        if self.poisoned {
            return Err(invalid("tiered prefill: failed request must be discarded"));
        }
        Ok((self.absolute, self.visible))
    }

    pub fn advance<T, E: From<HipError>>(
        &mut self,
        n: usize,
        forward: impl FnOnce(&StreamingStep) -> Result<T, E>,
    ) -> Result<ChunkReceipt<T>, E> {
        let (absolute, visible) = self.frontier()?;
        let layout = self.archive.layout;
        let c = layout.config;
        let step = plan_step(
            c.block_tokens,
            c.window_blocks,
            self.chunk,
            layout.selected_capacity_tokens() + c.generation_tokens,
            self.logical,
            absolute,
            n,
        )?;
        if step.packed_start != visible
            || self.window.hip.current_device()? != self.window.device
            || self.archive.committed_tokens() != absolute / c.block_tokens * c.block_tokens
            || step.absolute_end / c.block_tokens * c.block_tokens > c.max_history_tokens
        {
            return Err(
                invalid("tiered prefill: frontier/archive mismatch or history exhausted").into(),
            );
        }
        self.poisoned = true;
        let result = forward(&step).and_then(|output| self.finish(step, output).map_err(E::from));
        if result.is_err() {
            self.window.map.invalidate();
        }
        result
    }

    fn finish<T>(&mut self, step: StreamingStep, output: T) -> HipResult<ChunkReceipt<T>> {
        let layout = self.archive.layout;
        let c = layout.config;
        let row = c.row_bytes_per_side;
        let window = &mut *self.window;
        window.hip.device_synchronize()?;
        let mut carry_hash = Sha256::new();
        let mut carry = Vec::new();
        let mut blocks = Vec::new();
        {
            let sides: Vec<_> = window.sides.iter().collect();
            for side in &sides {
                let mut saved = vec![0; step.carry_rows * row];
                if !saved.is_empty() {
                    window
                        .hip
                        .memcpy_dtoh_at(&mut saved, side, step.carry_source_row * row)?;
                }
                carry_hash.update(&saved);
                carry.push(saved);
            }
            for &source_row in &step.archive_source_rows {
                let digest = |side: usize| -> HipResult<String> {
                    let mut bytes = vec![0; layout.block_side_bytes];
                    window
                        .hip
                        .memcpy_dtoh_at(&mut bytes, sides[side], source_row * row)?;
                    Ok(format!("{:x}", Sha256::digest(bytes)))
                };
                let first_fa_k = digest(0)?;
                let first_fa_v = digest(1)?;
                let key = self
                    .archive
                    .append_from_device(&window.hip, &sides, source_row)?;
                blocks.push(BlockEvidence {
                    absolute_start: key.start_token,
                    source_row,
                    first_fa_k,
                    first_fa_v,
                });
            }
        }
        let stage_bytes = self.archive.stage(window, &step.next_selected_starts)?;
        let verified = self.archive.verify_window(window)?;
        let selected = step.next_selected_starts.len() * c.block_tokens;
        for (side, saved) in window.sides.iter().zip(&carry) {
            if !saved.is_empty() {
                window.hip.memcpy_htod_offset(side, selected * row, saved)?;
            }
        }
        window.hip.device_synchronize()?;
        let mut carry_verified = 0;
        for (side, saved) in window.sides.iter().zip(&carry) {
            if !saved.is_empty() {
                let mut actual = vec![0; saved.len()];
                window
                    .hip
                    .memcpy_dtoh_at(&mut actual, side, selected * row)?;
                if actual != *saved {
                    return Err(invalid("tiered prefill: partial-block readback mismatch"));
                }
                carry_verified += actual.len();
            }
        }
        let committed = self.archive.committed_tokens();
        if committed != step.absolute_end / c.block_tokens * c.block_tokens
            || window.keys().is_none_or(|keys| {
                keys.iter()
                    .map(|k| k.start_token)
                    .ne(step.next_selected_starts.iter().copied())
            })
        {
            return Err(invalid("tiered prefill: invalid archive/map publication"));
        }
        self.absolute = step.absolute_end;
        self.visible = selected + step.carry_rows;
        self.poisoned = false;
        Ok(ChunkReceipt {
            step,
            output,
            blocks,
            stage_bytes,
            verified,
            carry_hash: format!("{:x}", carry_hash.finalize()),
            carry_verified,
            committed,
            host_bytes: self.archive.host_bytes(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carries_are_forwarded_once_and_published_only_when_complete() {
        let mut logical = 0;
        let mut archived = 0;
        for n in [127, 1, 129, 255, 7, 511, 128, 3] {
            let p = plan_step(128, 2, 512, 895, 4096, logical, n).unwrap();
            assert_eq!(p.absolute_start, logical);
            assert_eq!(
                p.packed_start,
                (archived / 128).min(2) * 128 + logical % 128
            );
            archived += p.archive_source_rows.len() * 128;
            logical += n;
            assert_eq!(archived, logical / 128 * 128);
            assert_eq!(p.carry_rows, logical % 128);
            assert_eq!(p.carry_source_row + p.carry_rows, p.packed_start + n);
            assert!(p
                .next_selected_starts
                .windows(2)
                .all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    fn every_remainder_and_chunk_has_no_hole_or_duplicate_block() {
        for remainder in 0..128 {
            for n in 1..=512 {
                let start = 2048 + remainder;
                let p = plan_step(128, 4, 512, 1151, 4096, start, n).unwrap();
                assert_eq!(p.packed_start, 512 + remainder);
                let count = (remainder + n) / 128;
                assert_eq!(
                    p.archive_source_rows,
                    (0..count).map(|i| 512 + i * 128).collect::<Vec<_>>()
                );
                assert_eq!(p.carry_source_row, 512 + count * 128);
                assert_eq!(p.carry_rows, (remainder + n) % 128);
                assert_eq!(p.next_selected_starts[0], 0);
                assert_eq!(
                    *p.next_selected_starts.last().unwrap(),
                    (p.absolute_end / 128 - 1) * 128
                );
            }
        }
    }

    #[test]
    fn selection_is_identity_before_window_fills() {
        assert_eq!(sink_recent(128, 2, 0).unwrap(), Vec::<usize>::new());
        assert_eq!(sink_recent(128, 2, 128).unwrap(), vec![0]);
        assert_eq!(sink_recent(128, 2, 256).unwrap(), vec![0, 128]);
        assert_eq!(sink_recent(128, 2, 384).unwrap(), vec![0, 256]);
    }

    #[test]
    fn invalid_or_overflowing_plan_refuses_before_state_change() {
        for (block, window, chunk, cap, logical, start, n) in [
            (0, 2, 512, 895, 4096, 0, 1),
            (128, 1, 512, 895, 4096, 0, 1),
            (128, 2, 512, 895, 4096, 0, 0),
            (128, 2, 512, 895, 4096, 0, 513),
            (128, 2, 512, 767, 4096, 639, 512),
            (128, 2, 512, 895, 4096, 4096, 1),
            (128, 2, 512, 895, usize::MAX, usize::MAX, 1),
        ] {
            assert!(plan_step(block, window, chunk, cap, logical, start, n).is_err());
        }
        assert!(sink_recent(128, 2, 1).is_err());
    }

    #[test]
    fn independent_absolute_row_oracle_survives_archive_stage_and_carry() {
        // The expected values are absolute row identities, not re-computed
        // planner offsets. Emulate the actual owner order with a tiny block
        // to cover repeated window saturation and incomplete-block relocation.
        for block in [2, 7, 128] {
            for chunk in [1, 3, 127, 256, 511] {
                let physical = 2 * block + chunk + block - 1;
                let mut device = vec![usize::MAX; physical];
                let mut archive = Vec::new();
                let mut start = 0;
                let end = 7 * block + 2 * chunk + 1;
                let mut dn_rows = Vec::new();
                while start < end {
                    let n = chunk.min(end - start);
                    let p = plan_step(block, 2, chunk, physical, end, start, n).unwrap();
                    for i in 0..n {
                        device[p.packed_start + i] = start + i;
                        dn_rows.push(start + i);
                    }
                    let carry =
                        device[p.carry_source_row..p.carry_source_row + p.carry_rows].to_vec();
                    for &source in &p.archive_source_rows {
                        archive.extend_from_slice(&device[source..source + block]);
                    }
                    assert_eq!(archive, (0..archive.len()).collect::<Vec<_>>());
                    let mut packed = Vec::new();
                    for &selected in &p.next_selected_starts {
                        packed.extend_from_slice(&archive[selected..selected + block]);
                    }
                    device[..packed.len()].copy_from_slice(&packed);
                    device[packed.len()..packed.len() + carry.len()].copy_from_slice(&carry);
                    let complete = p.absolute_end / block * block;
                    assert_eq!(carry, (complete..p.absolute_end).collect::<Vec<_>>());
                    assert_eq!(&device[..packed.len()], packed.as_slice());
                    assert_eq!(
                        &device[packed.len()..packed.len() + carry.len()],
                        carry.as_slice()
                    );
                    start += n;
                }
                assert_eq!(dn_rows, (0..end).collect::<Vec<_>>());
            }
        }
    }
}
