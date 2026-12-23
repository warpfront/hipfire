// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5 implementations of the arch-generic speculative-decode seam
//! (`hipfire_runtime::spec`).
//!
//! Provides `impl SpecTarget for ModelSlot` (legacy slot guard) and
//! `impl SpecTarget for Qwen35Bundle` (G12 engine loop), sharing every verify
//! and hidden-capture mechanic through [`DflashTargetParts`], plus
//! [`Qwen35SpecScratch`], the concrete arch-specific verify scratch a
//! model-free speculator owns behind `Box<dyn SpecScratch>`.

use crate::carrier::Qwen35Bundle;
use crate::qwen35;
use crate::speculative::{
    apply_topp_trunc, download_hidden_block, sample_categorical,
    scatter_hidden_block_to_interleaved, verify_dflash_block_parts, xorshift_next_unit,
    DeltaNetSnapshot, DflashTargetParts, HiddenStateRingBuffer, ModelSlot, VerifyScratch,
};
use hipfire_runtime::spec::{SpecAdvance, SpecScratch, SpecTarget};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Single-pass argmax over a logit row.
// NOTE: deliberately NOT `hipfire_runtime::llama::argmax`, and deliberately
// duplicated with the other arch crate that carries this function.
//
// The runtime's copy adds an `is_finite()` guard (its "O2b-2 finite guard")
// because it doubles as the degenerate fallback for `sample_top_p` /
// `sample_full_dist`, where a `+Inf` logit must not beat the real finite max.
//
// This copy is on the speculative-decode path and must agree bit-for-bit with
// the GPU kernel it is checked against — `kernels/src/argmax.hip:13` is a bare
// `if (data[i] > lmax)`, which *does* select `+Inf`. Adding the finite guard
// here would make draft and target disagree on `+Inf` logits and produce
// spurious spec-decode rejections.
//
// Both behaviours are correct for their own caller. Do not unify them.
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .fold((0u32, f32::NEG_INFINITY), |(best, bv), (i, &v)| {
            if v > bv {
                (i as u32, v)
            } else {
                (best, bv)
            }
        })
        .0
}

/// Qwen3.5 target-verify scratch for a model-free speculator. Owns the
/// per-position lm_head/argmax buffers (`VerifyScratch`), the pre-verify
/// recurrent+EF snapshot (`DeltaNetSnapshot`), and a `num_extract = 0` hidden
/// ring (zero buffers — it only satisfies `verify_dflash_block`'s required
/// `&mut` arg; nothing is written or read).
pub struct Qwen35SpecScratch {
    verify_scratch: VerifyScratch,
    hidden_rb: HiddenStateRingBuffer,
    target_snap: DeltaNetSnapshot,
}

impl SpecScratch for Qwen35SpecScratch {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let Qwen35SpecScratch {
            verify_scratch,
            hidden_rb,
            target_snap,
        } = *self;
        verify_scratch.free_gpu(gpu);
        for t in hidden_rb.layer_bufs {
            let _ = gpu.free_tensor(t);
        }
        for t in hidden_rb.staging_bufs {
            let _ = gpu.free_tensor(t);
        }
        target_snap.free_gpu(gpu);
    }
}

fn new_spec_scratch_parts(
    parts: &DflashTargetParts<'_>,
    dspark_extract_layers: &[usize],
    gpu: &mut Gpu,
    block_size: usize,
) -> Result<Box<dyn SpecScratch>, String> {
    let block_size = block_size.max(2);
    let dim = parts.config.dim;
    let vocab = parts.config.vocab_size;
    let hidden_k = dim.next_power_of_two();
    let verify_scratch = VerifyScratch::new(gpu, block_size, dim, vocab, hidden_k)
        .map_err(|e| format!("Qwen35SpecScratch VerifyScratch: {e}"))?;
    let num_extract = dspark_extract_layers.len();
    let mut hidden_rb = HiddenStateRingBuffer::new(
        gpu,
        parts.config.n_layers,
        num_extract,
        dim,
        parts.kv_cache.context_capacity(),
        block_size,
    )
    .map_err(|e| format!("Qwen35SpecScratch HiddenStateRingBuffer: {e}"))?;
    if num_extract > 0 {
        hidden_rb.extract_layers = dspark_extract_layers.to_vec();
    }
    let target_snap = DeltaNetSnapshot::new_for(gpu, parts.dn_state)
        .map_err(|e| format!("Qwen35SpecScratch DeltaNetSnapshot: {e}"))?;
    Ok(Box::new(Qwen35SpecScratch {
        verify_scratch,
        hidden_rb,
        target_snap,
    }))
}

fn spec_advance_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    tokens: &[u32],
    start_pos: usize,
    reset: bool,
    abort: &dyn Fn() -> bool,
) -> Result<SpecAdvance, String> {
    if reset {
        parts
            .reset_state(gpu)
            .map_err(|e| format!("qwen35 spec_advance reset: {e}"))?;
    }
    let chunk_max = qwen35::PREFILL_MAX_BATCH;
    let mut off = 0usize;
    let mut pos = start_pos;
    while off < tokens.len() {
        if abort() {
            let _ = parts.reset_state(gpu);
            return Ok(SpecAdvance::Aborted);
        }
        let end = (off + chunk_max).min(tokens.len());
        qwen35::forward_prefill_batch(
            gpu,
            parts.weights,
            parts.config,
            &tokens[off..end],
            pos,
            parts.kv_cache,
            parts.dn_state,
            parts.scratch,
            None,
            None,
            None,
        )
        .map_err(|e| e.to_string())?;
        pos += end - off;
        off = end;
    }
    parts
        .dn_state
        .seal_streams(gpu, pos)
        .map_err(|e| format!("qwen35 spec_advance seal: {e}"))?;
    let logits = gpu
        .download_f32(&parts.scratch.logits)
        .map_err(|e| e.to_string())?;
    let last_argmax = argmax(&logits);
    Ok(SpecAdvance::Ready {
        last_argmax,
        last_logits: Some(logits),
    })
}

fn verify_block_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    block: &[u32],
    position: usize,
    scratch: &mut dyn SpecScratch,
) -> Result<Vec<u32>, String> {
    let s = scratch
        .as_any_mut()
        .downcast_mut::<Qwen35SpecScratch>()
        .ok_or("verify_block: scratch is not Qwen35SpecScratch")?;
    s.target_snap
        .save_from(parts.dn_state, gpu)
        .map_err(|e| e.to_string())?;
    let out = verify_dflash_block_parts(
        gpu,
        parts,
        block,
        position,
        &mut s.hidden_rb,
        None,
        false,
        &s.verify_scratch,
    )
    .map_err(|e| e.to_string())?;
    Ok(out.argmax_per_pos)
}

#[allow(clippy::too_many_arguments)]
fn verify_block_sampled_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    block: &[u32],
    position: usize,
    scratch: &mut dyn SpecScratch,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> Result<Vec<u32>, String> {
    let s = scratch
        .as_any_mut()
        .downcast_mut::<Qwen35SpecScratch>()
        .ok_or("verify_block_sampled: scratch is not Qwen35SpecScratch")?;
    s.target_snap
        .save_from(parts.dn_state, gpu)
        .map_err(|e| e.to_string())?;
    let _ = verify_dflash_block_parts(
        gpu,
        parts,
        block,
        position,
        &mut s.hidden_rb,
        None,
        false,
        &s.verify_scratch,
    )
    .map_err(|e| e.to_string())?;
    let vocab = parts.config.vocab_size;
    let b = block.len();
    let top_p_eff = if top_p > 0.0 { top_p.min(1.0) } else { 1.0 };
    let logits_batch = s.verify_scratch.logits.sub_offset(0, b * vocab);
    let probs_gpu = gpu
        .alloc_tensor(&[b * vocab], DType::F32)
        .map_err(|e| e.to_string())?;
    let tau_gpu = gpu
        .alloc_tensor(&[b], DType::F32)
        .map_err(|e| e.to_string())?;
    let z_gpu = gpu
        .alloc_tensor(&[b], DType::F32)
        .map_err(|e| e.to_string())?;
    gpu.softmax_temp_topp_batched_into_f32(
        &logits_batch,
        &probs_gpu,
        &tau_gpu,
        &z_gpu,
        vocab,
        b,
        temp,
        top_p_eff,
        top_k,
        0.0,
    )
    .map_err(|e| e.to_string())?;
    let host_probs = gpu.download_f32(&probs_gpu).map_err(|e| e.to_string())?;
    let tau = gpu.download_f32(&tau_gpu).map_err(|e| e.to_string())?;
    let z = gpu.download_f32(&z_gpu).map_err(|e| e.to_string())?;
    let _ = gpu.free_tensor(probs_gpu);
    let _ = gpu.free_tensor(tau_gpu);
    let _ = gpu.free_tensor(z_gpu);
    let mut picks = Vec::with_capacity(b);
    for i in 0..b {
        let mut row = host_probs[i * vocab..(i + 1) * vocab].to_vec();
        apply_topp_trunc(&mut row, tau[i], z[i]);
        let u = xorshift_next_unit(rng_state);
        picks.push(sample_categorical(&row, u));
    }
    Ok(picks)
}

fn commit_prefix_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    block: &[u32],
    accept_len: usize,
    position: usize,
    scratch: &mut dyn SpecScratch,
) -> Result<(), String> {
    let draft_len = block.len() - 1;
    if accept_len >= draft_len {
        return Ok(());
    }
    let s = scratch
        .as_any_mut()
        .downcast_mut::<Qwen35SpecScratch>()
        .ok_or("commit_prefix: scratch is not Qwen35SpecScratch")?;
    s.target_snap
        .restore_to(parts.dn_state, gpu)
        .map_err(|e| e.to_string())?;
    qwen35::forward_prefill_batch(
        gpu,
        parts.weights,
        parts.config,
        &block[..accept_len + 1],
        position,
        parts.kv_cache,
        parts.dn_state,
        parts.scratch,
        None,
        None,
        None,
    )
    .map_err(|e| e.to_string())?;
    parts
        .dn_state
        .seal_streams(gpu, position + accept_len + 1)
        .map_err(|e| format!("commit_prefix seal: {e}"))?;
    Ok(())
}

fn verify_block_capture_gpu_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    block: &[u32],
    position: usize,
    scratch: &mut dyn SpecScratch,
    hidden_gpu: &GpuTensor,
) -> Result<(Vec<u32>, bool), String> {
    let s = scratch
        .as_any_mut()
        .downcast_mut::<Qwen35SpecScratch>()
        .ok_or("verify_block_capture_gpu: scratch is not Qwen35SpecScratch")?;
    s.target_snap
        .save_from(parts.dn_state, gpu)
        .map_err(|e| e.to_string())?;
    let out = verify_dflash_block_parts(
        gpu,
        parts,
        block,
        position,
        &mut s.hidden_rb,
        None,
        false,
        &s.verify_scratch,
    )
    .map_err(|e| e.to_string())?;
    let captured = !s.hidden_rb.extract_layers.is_empty();
    if captured {
        scatter_hidden_block_to_interleaved(
            gpu,
            &s.hidden_rb,
            hidden_gpu,
            0,
            block.len(),
            block.len(),
            usize::MAX,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((out.argmax_per_pos, captured))
}

#[allow(clippy::too_many_arguments)]
fn verify_block_sampled_capture_gpu_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    block: &[u32],
    position: usize,
    scratch: &mut dyn SpecScratch,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
    hidden_gpu: &GpuTensor,
) -> Result<(Vec<u32>, bool), String> {
    let s = scratch
        .as_any_mut()
        .downcast_mut::<Qwen35SpecScratch>()
        .ok_or("verify_block_sampled_capture_gpu: scratch is not Qwen35SpecScratch")?;
    s.target_snap
        .save_from(parts.dn_state, gpu)
        .map_err(|e| e.to_string())?;
    let _ = verify_dflash_block_parts(
        gpu,
        parts,
        block,
        position,
        &mut s.hidden_rb,
        None,
        false,
        &s.verify_scratch,
    )
    .map_err(|e| e.to_string())?;
    let vocab = parts.config.vocab_size;
    let b = block.len();
    let top_p_eff = if top_p > 0.0 { top_p.min(1.0) } else { 1.0 };
    let logits_batch = s.verify_scratch.logits.sub_offset(0, b * vocab);
    let probs_gpu = gpu
        .alloc_tensor(&[b * vocab], DType::F32)
        .map_err(|e| e.to_string())?;
    let tau_gpu = gpu
        .alloc_tensor(&[b], DType::F32)
        .map_err(|e| e.to_string())?;
    let z_gpu = gpu
        .alloc_tensor(&[b], DType::F32)
        .map_err(|e| e.to_string())?;
    gpu.softmax_temp_topp_batched_into_f32(
        &logits_batch,
        &probs_gpu,
        &tau_gpu,
        &z_gpu,
        vocab,
        b,
        temp,
        top_p_eff,
        top_k,
        0.0,
    )
    .map_err(|e| e.to_string())?;
    let host_probs = gpu.download_f32(&probs_gpu).map_err(|e| e.to_string())?;
    let tau = gpu.download_f32(&tau_gpu).map_err(|e| e.to_string())?;
    let z = gpu.download_f32(&z_gpu).map_err(|e| e.to_string())?;
    let _ = gpu.free_tensor(probs_gpu);
    let _ = gpu.free_tensor(tau_gpu);
    let _ = gpu.free_tensor(z_gpu);
    let mut picks = Vec::with_capacity(b);
    for i in 0..b {
        let mut row = host_probs[i * vocab..(i + 1) * vocab].to_vec();
        apply_topp_trunc(&mut row, tau[i], z[i]);
        let u = xorshift_next_unit(rng_state);
        picks.push(sample_categorical(&row, u));
    }
    let captured = !s.hidden_rb.extract_layers.is_empty();
    if captured {
        scatter_hidden_block_to_interleaved(
            gpu,
            &s.hidden_rb,
            hidden_gpu,
            0,
            block.len(),
            block.len(),
            usize::MAX,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((picks, captured))
}

fn capture_seed_main_hidden_parts(
    parts: &mut DflashTargetParts<'_>,
    gpu: &mut Gpu,
    seed: u32,
    position: usize,
    layers: &[usize],
) -> Result<Vec<f32>, String> {
    let dim = parts.config.dim;
    let num_extract = layers.len();
    let mut snap = DeltaNetSnapshot::new_for(gpu, parts.dn_state)
        .map_err(|e| format!("capture_seed_main_hidden snapshot: {e:?}"))?;
    snap.save_from(parts.dn_state, gpu)
        .map_err(|e| format!("capture_seed_main_hidden save recurrent: {e:?}"))?;
    let mut ring = HiddenStateRingBuffer::new(gpu, parts.config.n_layers, num_extract, dim, 1, 1)
        .map_err(|e| format!("capture_seed_main_hidden ring: {e:?}"))?;
    ring.extract_layers = layers.to_vec();
    let host_result = qwen35::forward_prefill_batch(
        gpu,
        parts.weights,
        parts.config,
        &[seed],
        position,
        parts.kv_cache,
        parts.dn_state,
        parts.scratch,
        Some(&mut ring),
        None,
        None,
    )
    .map_err(|e| format!("capture_seed_main_hidden forward: {e:?}"))
    .and_then(|()| {
        download_hidden_block(gpu, &ring, 1)
            .map_err(|e| format!("capture_seed_main_hidden download: {e:?}"))
    });
    let restore_result = snap
        .restore_to(parts.dn_state, gpu)
        .map_err(|e| format!("capture_seed_main_hidden restore recurrent: {e:?}"));
    snap.free_gpu(gpu);
    for t in ring.layer_bufs {
        let _ = gpu.free_tensor(t);
    }
    for t in ring.staging_bufs {
        let _ = gpu.free_tensor(t);
    }
    restore_result?;
    host_result
}

impl SpecTarget for ModelSlot {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn reset_recurrent(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.dn_state
            .reset(gpu)
            .map_err(|e| format!("qwen35 reset_recurrent: {e}"))?;
        self.kv_cache.compact_offset = 0;
        Ok(())
    }

    fn retry_reset_eligible(&self) -> bool {
        true
    }

    fn new_spec_scratch(
        &mut self,
        gpu: &mut Gpu,
        block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String> {
        let layers = self.dspark_extract_layers.clone();
        let parts = DflashTargetParts::from_slot(self);
        new_spec_scratch_parts(&parts, &layers, gpu, block_size)
    }

    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance, String> {
        let mut parts = DflashTargetParts::from_slot(self);
        spec_advance_parts(&mut parts, gpu, tokens, start_pos, reset, abort)
    }

    fn verify_block(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        let mut parts = DflashTargetParts::from_slot(self);
        verify_block_parts(&mut parts, gpu, block, position, scratch)
    }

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
        let mut parts = DflashTargetParts::from_slot(self);
        verify_block_sampled_parts(
            &mut parts, gpu, block, position, scratch, temp, top_p, top_k, rng_state,
        )
    }

    fn commit_prefix(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        accept_len: usize,
        position: usize,
        scratch: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        let mut parts = DflashTargetParts::from_slot(self);
        commit_prefix_parts(&mut parts, gpu, block, accept_len, position, scratch)
    }

    fn eos_token(&self) -> u32 {
        self.config.eos_token
    }

    fn ctx_capacity(&self) -> usize {
        self.kv_cache.context_capacity()
    }

    fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
        Some(&mut self.kv_cache)
    }

    fn dflash_extract_layers(&self) -> Option<&[usize]> {
        if self.dspark_extract_layers.is_empty() {
            None
        } else {
            Some(&self.dspark_extract_layers)
        }
    }

    fn set_dflash_extract_layers(&mut self, layers: Vec<usize>) {
        self.dspark_extract_layers = layers;
    }

    fn verify_block_capture_gpu(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        let mut parts = DflashTargetParts::from_slot(self);
        verify_block_capture_gpu_parts(&mut parts, gpu, block, position, scratch, hidden_gpu)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_block_sampled_capture_gpu(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        temp: f32,
        top_p: f32,
        top_k: usize,
        _cactus_delta: f32,
        rng_state: &mut u64,
        hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        let mut parts = DflashTargetParts::from_slot(self);
        verify_block_sampled_capture_gpu_parts(
            &mut parts, gpu, block, position, scratch, temp, top_p, top_k, rng_state, hidden_gpu,
        )
    }

    fn capture_seed_main_hidden(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        layers: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.dspark_extract_layers = layers.to_vec();
        let mut parts = DflashTargetParts::from_slot(self);
        capture_seed_main_hidden_parts(&mut parts, gpu, seed, position, layers)
    }
}

impl SpecTarget for Qwen35Bundle {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn reset_recurrent(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.dn_state
            .reset(gpu)
            .map_err(|e| format!("qwen35 reset_recurrent: {e}"))?;
        self.kv_cache.compact_offset = 0;
        self.engine.reset_host_live();
        Ok(())
    }

    fn retry_reset_eligible(&self) -> bool {
        true
    }

    fn new_spec_scratch(
        &mut self,
        gpu: &mut Gpu,
        block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String> {
        let layers = self.engine.dspark_extract_layers.clone();
        let parts = DflashTargetParts::from_bundle(self);
        new_spec_scratch_parts(&parts, &layers, gpu, block_size)
    }

    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance, String> {
        let mut parts = DflashTargetParts::from_bundle(self);
        spec_advance_parts(&mut parts, gpu, tokens, start_pos, reset, abort)
    }

    fn verify_block(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        let mut parts = DflashTargetParts::from_bundle(self);
        verify_block_parts(&mut parts, gpu, block, position, scratch)
    }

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
        let mut parts = DflashTargetParts::from_bundle(self);
        verify_block_sampled_parts(
            &mut parts, gpu, block, position, scratch, temp, top_p, top_k, rng_state,
        )
    }

    fn commit_prefix(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        accept_len: usize,
        position: usize,
        scratch: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        let mut parts = DflashTargetParts::from_bundle(self);
        commit_prefix_parts(&mut parts, gpu, block, accept_len, position, scratch)
    }

    fn eos_token(&self) -> u32 {
        self.config.eos_token
    }

    fn ctx_capacity(&self) -> usize {
        self.kv_cache.context_capacity()
    }

    fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
        Some(&mut self.kv_cache)
    }

    fn dflash_extract_layers(&self) -> Option<&[usize]> {
        if self.engine.dspark_extract_layers.is_empty() {
            None
        } else {
            Some(&self.engine.dspark_extract_layers)
        }
    }

    fn set_dflash_extract_layers(&mut self, layers: Vec<usize>) {
        self.engine.dspark_extract_layers = layers;
    }

    fn verify_block_capture_gpu(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        let mut parts = DflashTargetParts::from_bundle(self);
        verify_block_capture_gpu_parts(&mut parts, gpu, block, position, scratch, hidden_gpu)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_block_sampled_capture_gpu(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        temp: f32,
        top_p: f32,
        top_k: usize,
        _cactus_delta: f32,
        rng_state: &mut u64,
        hidden_gpu: &GpuTensor,
    ) -> Result<(Vec<u32>, bool), String> {
        let mut parts = DflashTargetParts::from_bundle(self);
        verify_block_sampled_capture_gpu_parts(
            &mut parts, gpu, block, position, scratch, temp, top_p, top_k, rng_state, hidden_gpu,
        )
    }

    fn capture_seed_main_hidden(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        layers: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.engine.dspark_extract_layers = layers.to_vec();
        let mut parts = DflashTargetParts::from_bundle(self);
        capture_seed_main_hidden_parts(&mut parts, gpu, seed, position, layers)
    }
}
