// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Muse Glimmer's inline DFlash (arch 23 drafter): the typed operations the
//! shared window policy ([`DflashWindow`]) runs, and the pieces the legacy
//! loop (`generate_muse_glimmer`) shares with them: the tap layers and the
//! capture-aware AR step.
//!
//! The drafter stays on the bundle, as the legacy loop keeps it;
//! [`GlimmerDflashOps`] reaches it through the bundle it gets as
//! [`SpecTarget`]: raw-embedding noise, the drafter forward over the captured
//! target hidden rows, the target head over the draft rows, the verify with
//! capture, the commit of the kept capture rows and the rewind.

use crate::bundle::MuseGlimmerBundle;
use hipfire_runtime::dflash_window::{ArPick, DflashWindow, DflashWindowOps, DflashWindowSteps};
use hipfire_runtime::spec::{SpecRequestConfig, SpecTarget};
use rdna_compute::Gpu;

/// Tap layers whose residual stream feeds the DFlash drafter's `encoder.fc`.
///
/// HF's `output_hidden_states` tuple is 1-indexed with entry 0 being the
/// EMBEDDING output, so a config `target_layer_ids = [1,13,25,37,49]` most
/// likely names `hidden_states[i]` — the output of decoder layers
/// `[0,12,24,36,48]`. We capture after `glimmer_layer_decode(l)`, where `l` is a
/// 0-based decoder index, so the two conventions differ by exactly one.
///
/// This is invisible in every check except the acceptance rate: a one-layer
/// shift still produces well-formed hidden states of the right magnitude, so
/// nothing errors and nothing looks wrong — the drafter simply never agrees.
/// `HIPFIRE_GLIMMER_TAP_LAYERS=0,12,24,36,48` selects the other convention so
/// the two can be compared on hardware instead of argued about.
pub fn glimmer_tap_layers(n_layers: usize) -> Vec<usize> {
    match hipfire_config::developer_var("HIPFIRE_GLIMMER_TAP_LAYERS") {
        Ok(v) if !v.trim().is_empty() => v
            .split(',')
            .filter_map(|t| t.trim().parse::<usize>().ok())
            .filter(|l| *l < n_layers)
            .collect(),
        _ => vec![1, 13, 25, 37, 49],
    }
}

/// Capture-aware one-token target step used by AR, profit probes, and
/// `HIPFIRE_GLIMMER_SPEC_FALLBACK=1` recovery. Mutates only target KV/capture/logits
/// and RNG — never Harmony routing, mirrors, or generation counters.
pub fn glimmer_ar_forward_pending(
    bundle: &mut MuseGlimmerBundle,
    gpu: &mut rdna_compute::Gpu,
    token: u32,
    temp: f32,
    top_p: f32,
    top_k: Option<u32>,
    gpu_rng: u32,
) -> Result<(u32, u32), String> {
    let position = bundle.state.n_tokens as u32;
    let has_drafter = bundle.drafter.is_some();
    let device_capture = has_drafter && bundle.device_hidden_capture_enabled();
    if device_capture {
        crate::forward::decode_step_sampled_with_device_capture(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position,
            temp,
            top_p,
            top_k,
            gpu_rng,
        )
    } else if has_drafter {
        let tap = glimmer_tap_layers(bundle.config.n_layers);
        crate::forward::decode_step_sampled_with_capture(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position,
            &tap,
            &mut bundle.target_hidden_host,
            temp,
            top_p,
            top_k,
            gpu_rng,
        )
    } else {
        crate::forward::decode_step_sampled(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position,
            temp,
            top_p,
            top_k,
            gpu_rng,
        )
    }
}

/// The typed operations of Glimmer's DFlash on the shared window policy.
pub struct GlimmerDflashOps {
    /// The sampled AR step's device RNG (the legacy derivation).
    gpu_rng: u32,
}

impl GlimmerDflashOps {
    /// The engine speculator of a load whose drafter writes `block`-row
    /// windows over a target of `ctx_capacity` rows; `guard_on`: the profit
    /// guard runs.
    pub fn speculator(block: usize, ctx_capacity: usize, guard_on: bool) -> DflashWindow<Self> {
        DflashWindow::new(Self { gpu_rng: 1 }, block, ctx_capacity, guard_on)
    }
}

fn bundle(target: &mut dyn SpecTarget) -> Result<&mut MuseGlimmerBundle, String> {
    target
        .as_any_mut()
        .downcast_mut::<MuseGlimmerBundle>()
        .ok_or_else(|| "the Glimmer DFlash drafter needs a Muse Glimmer target".into())
}

/// The legacy draft: `[seed, MASK x (B-1)]` raw embeddings through the
/// drafter over the captured target rows, then the target head over the
/// drafter's rows `1..B`.
fn draft(
    gpu: &mut Gpu,
    b: &mut MuseGlimmerBundle,
    seed: u32,
    cur_pos: usize,
    block: usize,
) -> Result<Vec<u32>, String> {
    let (mask_id, hidden) = {
        let d = b.drafter.as_ref().ok_or("no Glimmer drafter")?;
        (d.config.mask_token_id, d.config.hidden)
    };
    let mut noise = vec![0f32; block * hidden];
    for i in 0..block {
        let t = if i == 0 { seed } else { mask_id };
        let row = crate::forward::embed_raw(&b.config, &b.weights, &mut b.state, gpu, t)?;
        noise[i * hidden..(i + 1) * hidden].copy_from_slice(&row[..hidden]);
    }
    let device = b.device_hidden_capture_enabled();
    let configured = hipfire_config::developer_var("HIPFIRE_GLIMMER_CTX_CAP")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(crate::drafter::GLIMMER_DRAFTER_CTX_CAP_DEFAULT);
    let mut ctx_cap = configured.min(b.drafter_ctx_capacity().unwrap_or(configured));
    let history_end = if device {
        if let Some(log) = b.state.target_hidden_log() {
            ctx_cap = ctx_cap.min(log.capacity_rows());
        }
        b.device_hidden_log_end()
    } else {
        b.host_capture_rows()
    };
    if history_end != Some(cur_pos) {
        return Err(format!(
            "glimmer-spec: target history end {history_end:?} != {cur_pos} (capture hole)"
        ));
    }
    let ctx_len = cur_pos.min(ctx_cap);
    let positions: Vec<i32> = ((cur_pos - ctx_len) as i32..(cur_pos + block) as i32).collect();
    let MuseGlimmerBundle {
        config,
        weights,
        state,
        drafter,
        target_hidden_host,
        ..
    } = b;
    let d = drafter.as_mut().ok_or("no Glimmer drafter")?;
    if device {
        let log = state
            .target_hidden_log()
            .ok_or("glimmer-spec: device hidden log missing")?;
        crate::drafter::glimmer_drafter_forward_device(
            gpu,
            &d.config,
            &d.weights,
            &mut d.scratch,
            &noise,
            log,
            &positions,
            block,
            ctx_len,
        )?;
    } else {
        let row = d.config.num_extract() * d.config.hidden;
        let rows = target_hidden_host.len() / row;
        let suffix = &target_hidden_host[(rows - ctx_len) * row..];
        crate::drafter::glimmer_drafter_forward(
            gpu,
            &d.config,
            &d.weights,
            &mut d.scratch,
            &noise,
            suffix,
            &positions,
            block,
            ctx_len,
        )?;
    }
    let n = (block - 1) * hidden;
    let rows = gpu
        .alloc_tensor(&[n], rdna_compute::DType::F32)
        .map_err(|e| format!("glimmer drafter hidden alloc: {e:?}"))?;
    let picks = gpu
        .hip
        .memcpy_dtod_at(&rows.buf, 0, &d.scratch.x.buf, hidden * 4, n * 4)
        .map_err(|e| format!("glimmer drafter hidden copy: {e:?}"))
        .and_then(|()| {
            crate::forward::glimmer_lm_head_picks(
                gpu,
                config,
                weights,
                &rows,
                block - 1,
                &state.logits,
                &state.logits_batch,
                &state.argmax_batch,
                None,
            )
        });
    gpu.free_tensor(rows).ok();
    picks
}

/// Verify `block` at `cur_pos` with the drafter's capture; the target's
/// per-row picks, and with `logits` its row-major rows.
fn verify(
    gpu: &mut Gpu,
    b: &mut MuseGlimmerBundle,
    block: &[u32],
    cur_pos: usize,
    logits: Option<&mut Vec<f32>>,
) -> Result<Vec<u32>, String> {
    let pos = cur_pos as u32;
    if b.device_hidden_capture_enabled() {
        crate::forward::verify_block_with_device_capture(
            &b.config,
            &b.weights,
            &mut b.state,
            gpu,
            block,
            pos,
            logits,
        )
    } else {
        let taps = glimmer_tap_layers(b.config.n_layers);
        crate::forward::verify_block_with_capture(
            &b.config,
            &b.weights,
            &mut b.state,
            gpu,
            block,
            pos,
            &taps,
            &mut b.target_hidden_host,
            logits,
        )
    }
}

impl DflashWindowSteps for GlimmerDflashOps {
    fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        seed: u32,
        position: usize,
        block: usize,
    ) -> Result<Vec<u32>, String> {
        draft(gpu, bundle(target)?, seed, position, block)
    }

    fn verify(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        block: &[u32],
        position: usize,
        logits: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        verify(gpu, bundle(target)?, block, position, logits)
    }

    /// Host capture keeps its rows through the rewind; the device log
    /// commits the kept rows of its stage.
    fn commit_capture(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        keep: usize,
    ) -> Result<(), String> {
        let b = bundle(target)?;
        if b.device_hidden_capture_enabled() {
            crate::forward::commit_device_verify_capture(&mut b.state, gpu, keep)?;
        }
        Ok(())
    }

    fn rewind(&mut self, target: &mut dyn SpecTarget, position: usize) -> Result<(), String> {
        bundle(target)?.rewind_session_to(position)
    }
}

impl DflashWindowOps for GlimmerDflashOps {
    /// Continue the live state at `start` or start cold, and prefill with
    /// the drafter's capture.
    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start: usize,
        cache_hit: bool,
    ) -> Result<Vec<f32>, String> {
        let b = bundle(target)?;
        b.begin_turn(if cache_hit { start } else { 0 })?;
        let start = start as u32;
        let logits = if b.device_hidden_capture_enabled() {
            crate::forward::prefill_with_device_capture(
                &b.config,
                &b.weights,
                &mut b.state,
                gpu,
                tokens,
                start,
            )
        } else {
            let taps = glimmer_tap_layers(b.config.n_layers);
            crate::forward::prefill_with_capture(
                &b.config,
                &b.weights,
                &mut b.state,
                gpu,
                tokens,
                start,
                &taps,
                &mut b.target_hidden_host,
            )
        };
        logits.map_err(|e| {
            crate::forward::abort_device_capture_stage(&mut b.state);
            format!("muse_glimmer prefill failed: {e}")
        })
    }

    fn cache_rows(&mut self, target: &mut dyn SpecTarget) -> Result<(usize, usize), String> {
        let b = bundle(target)?;
        Ok((b.state.n_tokens, b.state.max_seq))
    }

    fn ar_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        token: u32,
        pick: ArPick,
    ) -> Result<u32, String> {
        let (next, rng) = glimmer_ar_forward_pending(
            bundle(target)?,
            gpu,
            token,
            pick.temp,
            pick.top_p,
            pick.top_k,
            self.gpu_rng,
        )?;
        self.gpu_rng = rng;
        Ok(next)
    }

    fn abort_step(&mut self, target: &mut dyn SpecTarget) {
        if let Ok(b) = bundle(target) {
            crate::forward::abort_device_capture_stage(&mut b.state);
        }
    }

    fn configure_request(&mut self, cfg: &SpecRequestConfig) {
        self.gpu_rng = (first_xorshift(cfg.rng_seed) as u32) | 1;
    }
}

/// The first draw of the legacy loop's host RNG
/// (`deepseek4::sampling::Xorshift::new(seed).next_u64()`), which seeds its
/// device sampler.
fn first_xorshift(seed: u64) -> u64 {
    let mut x = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}
