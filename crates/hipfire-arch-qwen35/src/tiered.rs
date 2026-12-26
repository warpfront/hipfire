// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Eager text-only lab adapter. The existing attention ops already consume
//! compact_offset for RoPE and physical positions for KV writes and attention.
use crate::{
    qwen35::{self, PrefillBatchScratch},
    Qwen35Bundle,
};
use hip_bridge::{HipError, HipResult};
use hipfire_runtime::llama::{KvCache, VMode};
use rdna_compute::Gpu;

trait TieredCache {
    fn tiered_rows(
        &mut self,
        absolute: usize,
        packed: usize,
        rows: usize,
    ) -> HipResult<PositionScope<'_>>;
}

struct PositionScope<'a>(&'a mut KvCache);
impl Drop for PositionScope<'_> {
    fn drop(&mut self) {
        self.0.compact_offset = 0;
    }
}

impl TieredCache for KvCache {
    fn tiered_rows(
        &mut self,
        absolute: usize,
        packed: usize,
        rows: usize,
    ) -> HipResult<PositionScope<'_>> {
        if self.uses_vmm_backend()
            || !self.quantized
            || !self.quant_q8
            || self.v_mode != VMode::Q8
            || self.quant_int8
            || self.quant_hfq4
            || self.quant_asym4
            || self.quant_asym3
            || self.quant_asym2
            || self.quant_fwht
            || self.quant_bf16
            || self.quant_fp8
            || !self.k_scales.is_empty()
            || !self.v_scales.is_empty()
            || self.compact_offset != 0
        {
            return Err(HipError::new(
                0,
                "tiered lab requires unshifted static legacy Q8/Q8",
            ));
        }
        self.compact_offset = offset(absolute, packed, rows, self.max_seq, self.physical_cap)?;
        Ok(PositionScope(self))
    }
}

fn offset(
    absolute: usize,
    packed: usize,
    rows: usize,
    logical: usize,
    physical: usize,
) -> HipResult<usize> {
    if rows == 0
        || packed > absolute
        || absolute
            .checked_add(rows)
            .is_none_or(|end| end > logical || end > i32::MAX as usize)
        || packed.checked_add(rows).is_none_or(|end| end > physical)
    {
        return Err(HipError::new(
            0,
            "tiered lab: invalid absolute or packed extent",
        ));
    }
    Ok(absolute - packed)
}

impl Qwen35Bundle {
    /// Run one contiguous append on the ordinary execution path. The prior
    /// selected rows are already rotated; only this append needs an offset.
    /// Before a singleton tail following batched prefill, the caller must
    /// call `dn_state.seal_streams(gpu, absolute)` to close the GDN stream.
    pub fn forward_tiered_chunk(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        absolute: usize,
        packed: usize,
        pbs: Option<&PrefillBatchScratch>,
    ) -> HipResult<()> {
        qwen35::vl_prefill::refuse_active("tiered KV position split")?;
        if self.config.num_experts != 0
            || self.vision_config.is_some()
            || self.kv_adaptive.is_some()
            || !self.engine.idle_for_tiered_kv()
            || self.pp_scratch_set.is_some()
            || self.qwen35_decode_batch.is_some()
            || self.vmm_store.is_some()
            || gpu.flags.graph_forward != Some(false)
            || gpu.replay.is_enabled()
            || gpu.replay.is_recording()
            || gpu.graphs.capture_mode
            || tokens.iter().any(|&t| t as usize >= self.config.vocab_size)
        {
            return Err(HipError::new(
                0,
                "tiered lab requires eager single-GPU dense text",
            ));
        }
        let cache = self.kv_cache.tiered_rows(absolute, packed, tokens.len())?;
        if let [token] = tokens {
            return qwen35::forward_scratch(
                gpu,
                &self.weights,
                &self.config,
                *token,
                packed,
                cache.0,
                &mut self.dn_state,
                &self.scratch,
            );
        }
        let pbs = pbs.ok_or_else(|| HipError::new(0, "tiered lab requires batch scratch"))?;
        let n = tokens.len();
        if pbs.lean
            || n > pbs.max_batch
            || n > 512
            || !qwen35::prefill_batch_pbs_eligible(
                &self.weights,
                &self.config,
                &self.dn_state,
                n,
                &gpu.arch,
                false,
            )
            || qwen35::ordinary_prefill_chunk_limit(
                gpu,
                &self.weights,
                &self.config,
                &self.dn_state,
                cache.0,
                Some(pbs),
            )? < n
        {
            return Err(HipError::new(
                0,
                "tiered lab requires one eligible PBS chunk",
            ));
        }
        qwen35::forward_prefill_batch_with_pbs(
            gpu,
            &self.weights,
            &self.config,
            tokens,
            packed,
            cache.0,
            &mut self.dn_state,
            &self.scratch,
            None,
            None,
            None,
            Some(pbs),
            None,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiered_checked_position_domains() {
        assert_eq!(offset(512, 512, 1, 1024, 513).unwrap(), 0);
        assert_eq!(offset(4096, 512, 257, 8192, 769).unwrap(), 3584);
        for (a, p, n) in [
            (513, 512, 258),
            (512, 513, 1),
            (512, 512, 0),
            (8192, 512, 1),
            (usize::MAX, 0, 1),
        ] {
            assert!(offset(a, p, n, 8192, 769).is_err());
        }
        assert!(offset(i32::MAX as usize, 0, 1, usize::MAX, 1).is_err());
    }
}
