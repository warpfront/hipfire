// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM2 prompt snapshots and live continuation for the engine loop ([`SessionState`]).
//!
//! Each snapshot at position `p` stores:
//! - Per attention layer (`0..num_attn_layers`), the Q8 KV `RowStream`s for
//!   rows `[0, p)` (K and V).
//! - Per short-convolution layer (`0..num_conv_layers`), the full `[hidden, K - 1]`
//!   F32 rolling conv history as a fixed [`StatePart`].
//!
//! Because LFM2's singleton prefill runs one token at a time (`decode_device`),
//! every position `p` is split-invariant, and both `SessionRoute::Ar` and
//! `SessionRoute::Spec` share one scope so AR and n-gram turns reuse each
//! other's snapshots and live state seamlessly.

use crate::spec_impl::Lfm2MoeBundle;
use hipfire_runtime::session_cache::{
    stride_boundaries, RowStream, SessionCache, SessionDriver, SessionRoute, SessionState,
    SnapshotParts, StateLayout, StatePart,
};
use rdna_compute::Gpu;

/// Rows between periodic stride snapshots of a long prompt.
pub const SESSION_STRIDE: usize = 256;

fn meta_position(meta: &[u8]) -> Result<usize, String> {
    let bytes: [u8; 8] = meta
        .try_into()
        .map_err(|_| "lfm2 session snapshot metadata mismatch".to_string())?;
    Ok(u64::from_le_bytes(bytes) as usize)
}

impl Lfm2MoeBundle {
    /// Run `f` with the session driver temporarily taken out so it can drive
    /// `self` as its [`SessionState`]. Returns `None` when no cache is attached.
    pub(crate) fn with_session<R>(
        &mut self,
        f: impl FnOnce(&mut SessionDriver, &mut Self) -> R,
    ) -> Option<R> {
        let mut session = self.engine.session.take()?;
        let result = f(&mut session, self);
        self.engine.session = Some(session);
        Some(result)
    }

    pub(crate) fn session(&self) -> Option<&SessionDriver> {
        self.engine.session.as_ref()
    }

    /// Attach the engine loop's snapshot cache.
    pub fn attach_session_cache(&mut self, cache: SessionCache) {
        self.engine.session = Some(SessionDriver::new(cache));
    }

    /// Set the `<|im_end|>` token id used for message-boundary snapshots.
    pub fn set_turn_end_token(&mut self, token: Option<u32>) {
        self.engine.turn_end_token = token;
    }

    /// Device bytes of one snapshot at [`SESSION_STRIDE`] rows.
    pub fn session_snapshot_bytes(&self) -> usize {
        let p = SESSION_STRIDE.min(self.state.max_seq);
        let cap = self.state.kv.physical_cap.max(1);
        let kv_bytes: usize = self
            .state
            .kv
            .k_gpu
            .iter()
            .chain(&self.state.kv.v_gpu)
            .map(|t| (t.buf.size() / cap) * p)
            .sum();
        let conv_bytes: usize = self.state.conv_states.iter().map(|t| t.buf.size()).sum();
        kv_bytes + conv_bytes
    }

    fn layout(&self, position: usize) -> Result<StateLayout<'_>, String> {
        let cap = self.state.kv.physical_cap;
        if cap == 0 || position > cap {
            return Err(format!(
                "lfm2 session layout: position {position} outside KV capacity {cap}"
            ));
        }
        let mut rows = Vec::with_capacity(self.state.kv.k_gpu.len() * 2);
        for t in self.state.kv.k_gpu.iter().chain(&self.state.kv.v_gpu) {
            let row_bytes = t.buf.size() / cap;
            rows.push(RowStream {
                buf: &t.buf,
                row_bytes,
                rows: position,
            });
        }
        let mut fixed = Vec::with_capacity(self.state.conv_states.len());
        for cs in &self.state.conv_states {
            fixed.push(StatePart {
                buf: &cs.buf,
                offset: 0,
                bytes: cs.buf.size(),
            });
        }
        Ok(StateLayout { fixed, rows })
    }
}

impl SessionState for Lfm2MoeBundle {
    fn snapshot_scope(&self, route: SessionRoute) -> Option<String> {
        if !self.state.kv.quant_q8 {
            return None;
        }
        match route {
            SessionRoute::Ar | SessionRoute::Mtp => {
                Some(format!("lfm2/q8/seq{}", self.state.max_seq))
            }
        }
    }

    fn snapshot_boundaries(&self, prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
        stride_boundaries(
            SESSION_STRIDE,
            prompt,
            self.engine.turn_end_token,
            after,
            up_to,
        )
    }

    fn snapshot_parts(
        &mut self,
        _route: SessionRoute,
        position: usize,
    ) -> Result<SnapshotParts<'_>, String> {
        if self.state.retained_state_poisoned {
            return Err("lfm2 session capture: retained state poisoned".into());
        }
        let at = self.state.n_tokens;
        if at != position {
            return Err(format!(
                "lfm2 session capture: state at {at}, not {position}"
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
        if position == 0 || position >= self.state.max_seq {
            return Err(format!(
                "lfm2 session restore: position {position} on a state of {} rows",
                self.state.max_seq
            ));
        }
        if self.state.retained_state_poisoned {
            self.state.reset(gpu)?;
        }
        self.layout(position)
    }

    fn finish_restore(
        &mut self,
        _gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<(), String> {
        let position = meta_position(meta)?;
        self.state.n_tokens = position;
        self.state.kv.compact_offset = 0;
        Ok(())
    }

    fn live_position(&self, _route: SessionRoute) -> Option<usize> {
        (!self.state.retained_state_poisoned).then_some(self.state.n_tokens)
    }

    fn growth_reserve_bytes(&self, _gpu: &Gpu, _through: usize) -> u64 {
        // LFM2 KV and conv buffers are eagerly allocated at load.
        0
    }

    fn reset(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset(gpu)?;
        self.state.kv.compact_offset = 0;
        Ok(())
    }
}
