// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
//! Raon RDA binding (`raon_rda_prepare`) onto generic GatedDeltaOp. Owner: slice R.
//!
//! Composition per RDA layer (PLAN §1.5), N rows in one pass, no per-token
//! launches:
//!
//! ```text
//! (caller, projection API)  q_raw=Wq x  k_raw=Wk x  v_raw=Wv x  z=Wg x
//!                           b=Wb x  delta=Wrda_w x  f=Wf_b(Wf_a x)
//! 3x causal_conv_depthwise_silu_rows_f32   (K=4, no bias, SiLU, BF16 round, history update)
//! raon_rda_prepare_f32                     (q/k norm, log_alpha, beta, vprime)
//! execute_gated_delta                      (GatedDeltaOp, PerKeyChannel, y BF16)
//! gated_rmsnorm_sigmoid_rows_f32           (per-head RMSNorm * sigmoid(z), one BF16 cast)
//! (caller)                  branch_output = Wo gated
//! ```
//!
//! All activations are FP32 planes holding BF16-rounded values (the projection
//! API must deliver BF16-rounded projections). Projections and the output
//! projection stay with the caller (slice A projection API) so this module has
//! no weight-codec dependency.
//!
//! Conv history is stored raw/pre-conv, `[K-1, P]`, oldest -> newest.

use super::layer_ops::{checked_mul, require_tensor};
use crate::ops::delta_net::{execute_gated_delta, DecayAxis, GatedDeltaOp, GatedDeltaStrides};
use crate::types::DispatchError;
use rdna_compute::arch_caps::ArchCaps;
use rdna_compute::gated_delta_vector::{
    rda_conv_prepare_rows_per_wave, CausalConvRowsGeom, GatedRmsnormRowsGeom, RdaConvPrepareLaunch,
    RdaPrepareLaunch, GATED_DELTA_VECTOR_HEAD_DIM,
};
use rdna_compute::gated_delta_vector_chunk::{
    GatedDeltaVectorChunkScratch, GATED_DELTA_VECTOR_CHUNK_MIN_ROWS,
};
use rdna_compute::recurrent_lanes::{
    CausalConvLanes, CausalConvLanesEntry, GatedDeltaVectorLanes, GatedDeltaVectorLanesLayer,
};
use rdna_compute::{DType, Gpu, GpuTensor};

/// One lane of [`RdaLanesOp`] / [`RdaRollbackOp`]: its rows in the planes and
/// the slabs it reads and writes.
pub use rdna_compute::recurrent_lanes::RecLane;

/// Fixed RDA geometry and constants of the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdaGeometry {
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// Per-head output RMSNorm epsilon.
    pub rms_eps: f32,
    /// q/k L2 normalization clamp.
    pub norm_eps: f32,
    /// `log_alpha = lower_bound * sigmoid(u)`.
    pub gate_lower_bound: f32,
    /// Model dtype boundaries: true = BF16 rounding (checkpoint), false = FP32
    /// model dtype (F32-mode oracle).
    pub round_bf16: bool,
}

impl RdaGeometry {
    /// Raon-1-mini-preview: 40 heads x 128, conv K=4, lower bound -5.
    pub fn raon() -> Self {
        Self {
            n_heads: 40,
            head_dim: 128,
            conv_kernel: 4,
            rms_eps: 1e-5,
            norm_eps: 1e-6,
            gate_lower_bound: -5.0,
            round_bf16: true,
        }
    }

    /// Projection width `P = n_heads * head_dim`.
    pub fn proj(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Elements of one slot's recurrent state `[H, V, K]`.
    pub fn state_elems(&self) -> usize {
        self.n_heads * self.head_dim * self.head_dim
    }
}

/// Immutable per-layer weights (F32 device tensors; BF16-origin values widened).
#[derive(Clone, Copy)]
pub struct RdaLayer<'a> {
    /// Depthwise conv weights `[P, K]` for q, k, v.
    pub conv_w_q: &'a GpuTensor,
    pub conv_w_k: &'a GpuTensor,
    pub conv_w_v: &'a GpuTensor,
    /// `[H]` F32.
    pub a_log: &'a GpuTensor,
    /// `[H*K]` F32 (`[H, K]` row-major).
    pub dt_bias: &'a GpuTensor,
    /// Shared per-head RMSNorm gamma `[K]` F32.
    pub o_norm_gamma: &'a GpuTensor,
}

/// Mutable per-slot layer state: FP32 `[H,V,K]` recurrent matrix and the three
/// raw conv histories `[K-1, P]` (oldest -> newest).
#[derive(Clone, Copy)]
pub struct RdaLayerState<'a> {
    pub state: &'a GpuTensor,
    pub hist_q: &'a GpuTensor,
    pub hist_k: &'a GpuTensor,
    pub hist_v: &'a GpuTensor,
    /// Slot index into `state` (multiples of `state_slot_stride`); 0 for a
    /// per-slot view.
    pub slot: usize,
    /// Elements between slots in `state`; `geom.state_elems()` for dense.
    pub state_slot_stride: usize,
}

/// Projected activations, row-major, BF16-rounded FP32 planes.
#[derive(Clone, Copy)]
pub struct RdaProjected<'a> {
    pub q_raw: &'a GpuTensor,
    pub k_raw: &'a GpuTensor,
    pub v_raw: &'a GpuTensor,
    /// Output gate projection `z = Wg x` `[N, P]`.
    pub z: &'a GpuTensor,
    /// `b = Wb x` `[N, H]`.
    pub b: &'a GpuTensor,
    /// `delta = Wrda_w x` `[N, H]`.
    pub delta: &'a GpuTensor,
    /// Decay `f = Wf_b(Wf_a x)` `[N, P]`.
    pub f: &'a GpuTensor,
}

/// Bounded scratch for up to `max_rows` rows.
pub struct RdaScratch {
    pub max_rows: usize,
    pub qconv: GpuTensor,
    pub kconv: GpuTensor,
    pub vconv: GpuTensor,
    pub q: GpuTensor,
    pub k: GpuTensor,
    pub vprime: GpuTensor,
    pub log_alpha: GpuTensor,
    pub beta: GpuTensor,
    /// BF16-rounded recurrence output (`out = cast_model(y)`) `[N, P]`.
    pub y: GpuTensor,
    /// Chunked-RDA workspace, allocated on a device that has the chunked kernel; `None` keeps the
    /// serial recurrence.
    pub chunk: Option<GatedDeltaVectorChunkScratch>,
}

/// Rows per chunked-RDA scratch segment (a longer prefill chunk runs as several segments).
pub const RDA_CHUNK_SCRATCH_ROWS: usize = 512;

fn chunk_scratch_rows(max_rows: usize) -> usize {
    max_rows.min(RDA_CHUNK_SCRATCH_ROWS)
}

impl RdaScratch {
    pub fn new(gpu: &mut Gpu, geom: &RdaGeometry, max_rows: usize) -> Result<Self, String> {
        let p = geom.proj();
        let plane = |gpu: &mut Gpu, cols: usize| {
            gpu.alloc_tensor(&[max_rows, cols], DType::F32)
                .map_err(|e| format!("rda scratch alloc: {e:?}"))
        };
        Ok(Self {
            max_rows,
            qconv: plane(gpu, p)?,
            kconv: plane(gpu, p)?,
            vconv: plane(gpu, p)?,
            q: plane(gpu, p)?,
            k: plane(gpu, p)?,
            vprime: plane(gpu, p)?,
            log_alpha: plane(gpu, p)?,
            beta: plane(gpu, geom.n_heads)?,
            y: plane(gpu, p)?,
            chunk: if gpu.gated_delta_vector_chunked_arch_supported() {
                Some(
                    gpu.alloc_gated_delta_vector_chunk_scratch(
                        chunk_scratch_rows(max_rows),
                        geom.n_heads,
                    )
                    .map_err(|e| format!("rda chunk scratch alloc: {e:?}"))?,
                )
            } else {
                None
            },
        })
    }

    /// Device bytes [`Self::new`] allocates for `max_rows` rows (pool allocations
    /// are exact, minimum 256 B each). `chunked_arch`: the device has the chunked kernel
    /// ([`Gpu::gated_delta_vector_chunked_arch_supported`]), so [`Self::new`] allocates its workspace.
    pub fn required_bytes(geom: &RdaGeometry, max_rows: usize, chunked_arch: bool) -> usize {
        let p = geom.proj();
        // qconv, kconv, vconv, q, k, vprime, log_alpha, y: `[rows, P]`; beta: `[rows, heads]`.
        let mut elems = [max_rows * p; 8].to_vec();
        elems.push(max_rows * geom.n_heads);
        let planes: usize = elems.into_iter().map(|e| (e * 4).max(256)).sum();
        // Charged exactly when `new` allocates it: an arch with the kernel.
        let chunk = if chunked_arch {
            GatedDeltaVectorChunkScratch::required_bytes(chunk_scratch_rows(max_rows), geom.n_heads)
        } else {
            0
        };
        planes + chunk
    }
}

/// Per-layer recurrence-input tape: non-owning `[max_rows, *]` plane views the
/// verify forward writes INSTEAD of the scratch planes, so a partial accept can
/// rerun the recurrence of the kept prefix (the speculative rollback replay). `q`, `k`,
/// `vprime`, `log_alpha` are `raon_rda_prepare`'s outputs (`[rows, P]`) and
/// `beta` its `[rows, H]` output, exactly what [`execute_gated_delta`] consumes;
/// `q_raw`/`k_raw`/`v_raw` are the pre-conv projections (`[rows, P]`) whose last
/// rows rebuild the conv history. Every plane is row-contiguous with a row
/// stride equal to its width.
pub struct RdaTape {
    pub q_raw: GpuTensor,
    pub k_raw: GpuTensor,
    pub v_raw: GpuTensor,
    pub q: GpuTensor,
    pub k: GpuTensor,
    pub vprime: GpuTensor,
    pub log_alpha: GpuTensor,
    pub beta: GpuTensor,
}

/// The recurrence of one RDA layer: [`execute_gated_delta`] over `n` rows of
/// `q, k, vprime, log_alpha, beta` (contiguous planes, row stride = plane
/// width) from and into `st.state`, `output` receiving the BF16-rounded
/// `[n, P]` result.
#[allow(clippy::too_many_arguments)]
fn rda_recurrence(
    gpu: &mut Gpu,
    geom: &RdaGeometry,
    st: &RdaLayerState<'_>,
    q: &GpuTensor,
    k: &GpuTensor,
    vprime: &GpuTensor,
    log_alpha: &GpuTensor,
    beta: &GpuTensor,
    output: &GpuTensor,
    n: usize,
    chunk: Option<&GatedDeltaVectorChunkScratch>,
) -> Result<(), String> {
    let h = geom.n_heads;
    let kd = geom.head_dim;
    let mut strides = GatedDeltaStrides::contiguous(h, 1, kd, kd, DecayAxis::PerKeyChannel);
    strides.state_slot = st.state_slot_stride;
    execute_gated_delta(
        gpu,
        &GatedDeltaOp {
            query: q,
            key: k,
            value: vprime,
            log_decay: log_alpha,
            beta,
            state: st.state,
            output,
            slot_idx: None,
            n_dev: None,
            n_tokens: n,
            n_heads: h,
            qk_group: 1,
            key_dim: kd,
            value_dim: kd,
            decay_axis: DecayAxis::PerKeyChannel,
            round_output_bf16: geom.round_bf16,
            slot: st.slot,
            strides,
            chunk_scratch: chunk,
        },
    )
    .map_err(|e| e.to_string())
}

/// Run one RDA layer over `n` rows. Writes `gated [N, P]` (input of the output
/// projection) and updates recurrent state + conv histories in place.
/// A zero-row call is a no-op (history/state unchanged).
#[allow(clippy::too_many_arguments)]
pub fn rda_forward_rows(
    gpu: &mut Gpu,
    geom: &RdaGeometry,
    layer: &RdaLayer<'_>,
    st: &RdaLayerState<'_>,
    x: &RdaProjected<'_>,
    scratch: &RdaScratch,
    gated: &GpuTensor,
    n: usize,
) -> Result<(), String> {
    rda_forward_rows_taped(gpu, geom, layer, st, x, scratch, gated, n, None)
}

/// [`rda_forward_rows`] with an optional [`RdaTape`]: when present,
/// `raon_rda_prepare` writes `q, k, vprime, log_alpha, beta` into the tape's
/// planes and the recurrence reads them from there (the launch sequence is
/// identical, only the pointers differ). The caller supplies the tape's
/// `q_raw`/`k_raw`/`v_raw` planes as `x.q_raw`/`x.k_raw`/`x.v_raw`.
#[allow(clippy::too_many_arguments)]
pub fn rda_forward_rows_taped(
    gpu: &mut Gpu,
    geom: &RdaGeometry,
    layer: &RdaLayer<'_>,
    st: &RdaLayerState<'_>,
    x: &RdaProjected<'_>,
    scratch: &RdaScratch,
    gated: &GpuTensor,
    n: usize,
    tape: Option<&RdaTape>,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    if n > scratch.max_rows {
        return Err(format!(
            "rda_forward_rows: {n} rows exceed scratch capacity {}",
            scratch.max_rows
        ));
    }
    let p = geom.proj();
    let h = geom.n_heads;
    let kd = geom.head_dim;

    let (q, k, vprime, log_alpha, beta) = match tape {
        Some(t) => (&t.q, &t.k, &t.vprime, &t.log_alpha, &t.beta),
        None => (
            &scratch.q,
            &scratch.k,
            &scratch.vprime,
            &scratch.log_alpha,
            &scratch.beta,
        ),
    };

    // Wave-per-tile conv+prepare (exact gfx1201 / gfx1100) and gated norm (exact gfx1201), bit-identical
    // to the incumbent launches: ordinary prefill rows, no tape.
    let wave_ok = tape.is_none()
        && n >= RDA_WAVE_MIN_ROWS
        && kd == GATED_DELTA_VECTOR_HEAD_DIM
        && geom.conv_kernel == 4
        && p % 4 == 0;
    let wave_prep = wave_ok && gpu.rda_conv_prepare_arch_supported();
    let wave_norm = wave_ok && gpu.rda_wave_kernels_arch_supported();
    // Segmented producer -> core -> norm: each segment's planes are produced right before the chunked core
    // consumes them and the norm right after, so the segment's working set stays in the last-level cache.
    // Bit-identical: segments are whole C64 chunks.
    let seg_rows = match scratch.chunk.as_ref() {
        Some(c) if tape.is_none() => c.segment_rows().min(RDA_SEGMENT_ROWS),
        _ => usize::MAX,
    };

    if n <= seg_rows {
        let io = RowsIo {
            q_raw: x.q_raw,
            k_raw: x.k_raw,
            v_raw: x.v_raw,
            z: x.z,
            b: x.b,
            delta: x.delta,
            f: x.f,
            gated,
            qconv: &scratch.qconv,
            kconv: &scratch.kconv,
            vconv: &scratch.vconv,
            q,
            k,
            vprime,
            log_alpha,
            beta,
            y: &scratch.y,
        };
        return rda_rows(
            gpu,
            geom,
            layer,
            st,
            &io,
            scratch.chunk.as_ref(),
            n,
            wave_prep,
            wave_norm,
        );
    }

    // Segments reuse the first `seg_rows` rows of the scratch planes (bounded by `max_rows >= seg_rows`).
    let mut row0 = 0usize;
    while row0 < n {
        let mut len = (n - row0).min(seg_rows);
        // A trailing range under the chunked core's admission floor would run the serial kernel (different
        // bits): fold it into this segment (the core splits a longer launch at its own capacity).
        if n - row0 - len > 0 && n - row0 - len < GATED_DELTA_VECTOR_CHUNK_MIN_ROWS {
            len = n - row0;
        }
        let rows_p = |t: &GpuTensor| t.sub_offset(row0 * p, len * p);
        let rows_h = |t: &GpuTensor| t.sub_offset(row0 * h, len * h);
        let head_p = |t: &GpuTensor| t.sub_offset(0, len * p);
        let (q_raw, k_raw, v_raw, z, b, delta, f, gated_seg) = (
            rows_p(x.q_raw),
            rows_p(x.k_raw),
            rows_p(x.v_raw),
            rows_p(x.z),
            rows_h(x.b),
            rows_h(x.delta),
            rows_p(x.f),
            rows_p(gated),
        );
        let (qconv, kconv, vconv, q_s, k_s, vp_s, la_s, y_s) = (
            head_p(&scratch.qconv),
            head_p(&scratch.kconv),
            head_p(&scratch.vconv),
            head_p(q),
            head_p(k),
            head_p(vprime),
            head_p(log_alpha),
            head_p(&scratch.y),
        );
        let beta_s = beta.sub_offset(0, len * h);
        let io = RowsIo {
            q_raw: &q_raw,
            k_raw: &k_raw,
            v_raw: &v_raw,
            z: &z,
            b: &b,
            delta: &delta,
            f: &f,
            gated: &gated_seg,
            qconv: &qconv,
            kconv: &kconv,
            vconv: &vconv,
            q: &q_s,
            k: &k_s,
            vprime: &vp_s,
            log_alpha: &la_s,
            beta: &beta_s,
            y: &y_s,
        };
        rda_rows(
            gpu,
            geom,
            layer,
            st,
            &io,
            scratch.chunk.as_ref(),
            len,
            wave_prep,
            wave_norm,
        )?;
        row0 += len;
    }
    Ok(())
}

// selector-receipt: receipts/selectors/rda_wave_min_rows.json
/// Smallest row count the wave-per-tile conv+prepare and gated-norm kernels are used for (ordinary prefill;
/// decode and verify rows keep the incumbent launches).
pub const RDA_WAVE_MIN_ROWS: usize = 64;

/// Rows per segment of the segmented RDA layer (a whole number of C64 chunks, at most the chunked core's own
/// segment). 192-256 rows measured best (R9700, 4096-row layer: 3.60-3.65 ms vs 3.84 ms at 512 and 4.84 ms
/// unsegmented/unfused); at 256 a segment's producer planes, `y` and the core workspace stay cache-resident.
pub const RDA_SEGMENT_ROWS: usize = 256;

/// Tensors of one row range of an RDA layer (all row-contiguous, row stride = plane width).
struct RowsIo<'a> {
    q_raw: &'a GpuTensor,
    k_raw: &'a GpuTensor,
    v_raw: &'a GpuTensor,
    z: &'a GpuTensor,
    b: &'a GpuTensor,
    delta: &'a GpuTensor,
    f: &'a GpuTensor,
    gated: &'a GpuTensor,
    qconv: &'a GpuTensor,
    kconv: &'a GpuTensor,
    vconv: &'a GpuTensor,
    q: &'a GpuTensor,
    k: &'a GpuTensor,
    vprime: &'a GpuTensor,
    log_alpha: &'a GpuTensor,
    beta: &'a GpuTensor,
    y: &'a GpuTensor,
}

/// conv(q,k,v) -> prepare -> recurrence -> gated norm over `n` rows of `io` (the conv histories and the
/// recurrent state advance by exactly these rows, so consecutive ranges chain).
#[allow(clippy::too_many_arguments)]
fn rda_rows(
    gpu: &mut Gpu,
    geom: &RdaGeometry,
    layer: &RdaLayer<'_>,
    st: &RdaLayerState<'_>,
    io: &RowsIo<'_>,
    chunk: Option<&GatedDeltaVectorChunkScratch>,
    n: usize,
    wave_prep: bool,
    wave_norm: bool,
) -> Result<(), String> {
    let p = geom.proj();
    let h = geom.n_heads;
    let kd = geom.head_dim;
    let err = |what: &str, e: String| format!("rda_forward_rows {what}: {e}");
    let q_scale = (kd as f64).powf(-0.5) as f32;

    if wave_prep {
        gpu.raon_rda_conv_prepare_w128_f32(&RdaConvPrepareLaunch {
            q_out: io.q,
            k_out: io.k,
            vprime_out: io.vprime,
            log_alpha_out: io.log_alpha,
            beta_out: io.beta,
            q_raw: io.q_raw,
            k_raw: io.k_raw,
            v_raw: io.v_raw,
            conv_w_q: layer.conv_w_q,
            conv_w_k: layer.conv_w_k,
            conv_w_v: layer.conv_w_v,
            hist_q: st.hist_q,
            hist_k: st.hist_k,
            hist_v: st.hist_v,
            f: io.f,
            b: io.b,
            delta: io.delta,
            a_log: layer.a_log,
            dt_bias: layer.dt_bias,
            n_rows: n,
            n_heads: h,
            head_dim: kd,
            conv_kernel: geom.conv_kernel,
            rows_per_wave: rda_conv_prepare_rows_per_wave(n),
            raw_row_stride: p,
            f_row_stride: p,
            bd_row_stride: h,
            out_row_stride: p,
            beta_row_stride: h,
            hist_tap_stride: p,
            q_scale,
            norm_eps: geom.norm_eps,
            lower_bound: geom.gate_lower_bound,
            round_bf16: geom.round_bf16,
        })
        .map_err(|e| err("conv+prepare", format!("{e:?}")))?;
    } else {
        // Three independent depthwise convs: raw -> SiLU -> BF16, history in place.
        for (input, weight, hist, out, what) in [
            (io.q_raw, layer.conv_w_q, st.hist_q, io.qconv, "conv q"),
            (io.k_raw, layer.conv_w_k, st.hist_k, io.kconv, "conv k"),
            (io.v_raw, layer.conv_w_v, st.hist_v, io.vconv, "conv v"),
        ] {
            let g = CausalConvRowsGeom {
                n_rows: n,
                n_channels: p,
                ksize: geom.conv_kernel,
                in_row_stride: p,
                out_row_stride: p,
                w_ch_stride: geom.conv_kernel,
                w_tap_stride: 1,
                hist_tap_stride: p,
                apply_silu: true,
                round_bf16: geom.round_bf16,
            };
            gpu.causal_conv_depthwise_silu_rows_f32(out, input, weight, hist, hist, &g)
                .map_err(|e| err(what, format!("{e:?}")))?;
        }

        prepare_rows(gpu, geom, layer, io, n)?;
    }

    rda_recurrence(
        gpu,
        geom,
        st,
        io.q,
        io.k,
        io.vprime,
        io.log_alpha,
        io.beta,
        io.y,
        n,
        chunk,
    )
    .map_err(|e| err("recurrence", e))?;
    gate_rows(gpu, geom, layer, io, n, wave_norm)
}

/// `raon_rda_prepare_f32` over `n` rows of `io` (row-local: q/k norm,
/// log_alpha, beta, vprime from the conv planes).
fn prepare_rows(
    gpu: &mut Gpu,
    geom: &RdaGeometry,
    layer: &RdaLayer<'_>,
    io: &RowsIo<'_>,
    n: usize,
) -> Result<(), String> {
    let (p, h, kd) = (geom.proj(), geom.n_heads, geom.head_dim);
    gpu.raon_rda_prepare_f32(&RdaPrepareLaunch {
        q_out: io.q,
        k_out: io.k,
        vprime_out: io.vprime,
        log_alpha_out: io.log_alpha,
        beta_out: io.beta,
        qconv: io.qconv,
        kconv: io.kconv,
        vconv: io.vconv,
        f: io.f,
        b: io.b,
        delta: io.delta,
        a_log: layer.a_log,
        dt_bias: layer.dt_bias,
        n_rows: n,
        n_heads: h,
        head_dim: kd,
        conv_row_stride: p,
        f_row_stride: p,
        bd_row_stride: h,
        out_row_stride: p,
        beta_row_stride: h,
        q_scale: (kd as f64).powf(-0.5) as f32,
        norm_eps: geom.norm_eps,
        lower_bound: geom.gate_lower_bound,
        round_bf16: geom.round_bf16,
    })
    .map_err(|e| format!("rda_forward_rows prepare: {e:?}"))
}

/// The per-head RMSNorm times sigmoid(z) of `n` rows of `io.y` into
/// `io.gated` (row-local).
fn gate_rows(
    gpu: &mut Gpu,
    geom: &RdaGeometry,
    layer: &RdaLayer<'_>,
    io: &RowsIo<'_>,
    n: usize,
    wave_norm: bool,
) -> Result<(), String> {
    let p = geom.proj();
    let norm = GatedRmsnormRowsGeom {
        n_rows: n,
        n_heads: geom.n_heads,
        head_dim: geom.head_dim,
        x_row_stride: p,
        gate_row_stride: p,
        out_row_stride: p,
        eps: geom.rms_eps,
        round_bf16: geom.round_bf16,
    };
    if wave_norm {
        gpu.gated_rmsnorm_sigmoid_rows_w128_f32(io.gated, io.y, io.z, layer.o_norm_gamma, &norm)
    } else {
        gpu.gated_rmsnorm_sigmoid_rows_f32(io.gated, io.y, io.z, layer.o_norm_gamma, &norm)
    }
    .map_err(|e| format!("rda_forward_rows output gate: {e:?}"))
}

/// One RDA layer core over `rows` rows (the projections around it are their
/// own steps). The arch crate declares a layer with this typed struct and never
/// touches a `Gpu`; dispatch checks every extent in `validate_for_gpu` before
/// the first launch. The wave/segment kernels are picked from `rows` inside
/// (prefill chunks of >= [`RDA_WAVE_MIN_ROWS`] rows), all bit-identical to the
/// per-row chain except the gfx1201 chunked core.
pub struct RdaOp<'a> {
    pub geom: RdaGeometry,
    pub layer: RdaLayer<'a>,
    pub state: RdaLayerState<'a>,
    pub x: RdaProjected<'a>,
    pub scratch: &'a RdaScratch,
    pub gated: &'a GpuTensor,
    pub rows: usize,
    /// Armed verify: the prepare outputs land in these planes (rollback source).
    pub tape: Option<&'a RdaTape>,
}

impl RdaOp<'_> {
    /// Launch-free checks for [`execute_rda`]: rows against the scratch
    /// capacity, then the F32 extent of every plane the forward reads or writes.
    pub fn validate_for_gpu(&self, _gpu: &Gpu) -> Result<(), DispatchError> {
        self.validate()
    }

    /// [`Self::validate_for_gpu`] without a device (host tests).
    pub fn validate(&self) -> Result<(), DispatchError> {
        if self.rows == 0 {
            return Ok(());
        }
        validate_rows(
            &self.geom,
            &self.layer,
            &self.x,
            self.scratch,
            self.gated,
            self.rows,
            self.tape,
        )?;
        require_layer_state(&self.geom, &self.state)
    }
}

/// The plane checks of [`RdaOp`] and [`RdaLanesOp`] over `rows >= 1` rows:
/// rows against the scratch capacity, the F32 extent of every plane, and an
/// armed tape's raw planes as the projection targets.
fn validate_rows(
    geom: &RdaGeometry,
    l: &RdaLayer<'_>,
    x: &RdaProjected<'_>,
    s: &RdaScratch,
    gated: &GpuTensor,
    rows: usize,
    tape: Option<&RdaTape>,
) -> Result<(), DispatchError> {
    if rows > s.max_rows {
        return Err(DispatchError::Hip(format!(
            "rda_forward_rows: {rows} rows exceed scratch capacity {}",
            s.max_rows
        )));
    }
    let (p, h) = (geom.proj(), geom.n_heads);
    let rp = checked_mul(rows, p, "rda rows x P")?;
    let rh = checked_mul(rows, h, "rda rows x H")?;
    let sp = checked_mul(s.max_rows, p, "rda scratch rows x P")?;
    let sh = checked_mul(s.max_rows, h, "rda scratch rows x H")?;
    let conv = checked_mul(p, geom.conv_kernel, "rda conv weights")?;
    require_f32_planes(&[
        (x.q_raw, rp, "rda q_raw"),
        (x.k_raw, rp, "rda k_raw"),
        (x.v_raw, rp, "rda v_raw"),
        (x.z, rp, "rda z"),
        (x.f, rp, "rda f"),
        (x.b, rh, "rda b"),
        (x.delta, rh, "rda delta"),
        (gated, rp, "rda gated"),
        (l.conv_w_q, conv, "rda conv_w_q"),
        (l.conv_w_k, conv, "rda conv_w_k"),
        (l.conv_w_v, conv, "rda conv_w_v"),
        (l.a_log, h, "rda a_log"),
        (l.dt_bias, p, "rda dt_bias"),
        (l.o_norm_gamma, geom.head_dim, "rda o_norm_gamma"),
        (&s.qconv, sp, "rda scratch qconv"),
        (&s.kconv, sp, "rda scratch kconv"),
        (&s.vconv, sp, "rda scratch vconv"),
        (&s.q, sp, "rda scratch q"),
        (&s.k, sp, "rda scratch k"),
        (&s.vprime, sp, "rda scratch vprime"),
        (&s.log_alpha, sp, "rda scratch log_alpha"),
        (&s.y, sp, "rda scratch y"),
        (&s.beta, sh, "rda scratch beta"),
    ])?;
    if let Some(t) = tape {
        require_tape(geom, t, rows)?;
        // An armed verify projects straight into the tape: the rollback replays
        // these planes, so projections landing elsewhere would replay stale rows.
        let same = |a: &GpuTensor, b: &GpuTensor| a.buf.as_ptr() == b.buf.as_ptr();
        if !(same(x.q_raw, &t.q_raw) && same(x.k_raw, &t.k_raw) && same(x.v_raw, &t.v_raw)) {
            return Err(DispatchError::Hip(
                "rda: an armed verify must project q/k/v into the tape's raw planes".into(),
            ));
        }
    }
    Ok(())
}

/// Every plane of `t` holds `rows` rows.
fn require_tape(geom: &RdaGeometry, t: &RdaTape, rows: usize) -> Result<(), DispatchError> {
    let rp = checked_mul(rows, geom.proj(), "rda rows x P")?;
    let rh = checked_mul(rows, geom.n_heads, "rda rows x H")?;
    require_f32_planes(&[
        (&t.q_raw, rp, "rda tape q_raw"),
        (&t.k_raw, rp, "rda tape k_raw"),
        (&t.v_raw, rp, "rda tape v_raw"),
        (&t.q, rp, "rda tape q"),
        (&t.k, rp, "rda tape k"),
        (&t.vprime, rp, "rda tape vprime"),
        (&t.log_alpha, rp, "rda tape log_alpha"),
        (&t.beta, rh, "rda tape beta"),
    ])
}

/// Each `(tensor, elements, label)` must be F32 with at least `elements` values.
fn require_f32_planes(planes: &[(&GpuTensor, usize, &'static str)]) -> Result<(), DispatchError> {
    for &(tensor, elements, label) in planes {
        require_tensor(tensor, elements, DType::F32, label)?;
    }
    Ok(())
}

/// The slot's recurrent state and conv histories. The state tensor holds every
/// slot, so its extent includes the slot offset.
fn require_layer_state(geom: &RdaGeometry, st: &RdaLayerState<'_>) -> Result<(), DispatchError> {
    let base = checked_mul(st.slot, st.state_slot_stride, "rda state slot")?;
    let hist = checked_mul(
        geom.conv_kernel.saturating_sub(1),
        geom.proj(),
        "rda conv history",
    )?;
    require_f32_planes(&[
        (
            st.state,
            base.saturating_add(geom.state_elems()),
            "rda state",
        ),
        (st.hist_q, hist, "rda conv history q"),
        (st.hist_k, hist, "rda conv history k"),
        (st.hist_v, hist, "rda conv history v"),
    ])
}

/// Validates the op, then issues the forward launches of [`rda_forward_rows_taped`].
pub fn execute_rda(gpu: &mut Gpu, op: &RdaOp<'_>) -> Result<(), DispatchError> {
    op.validate_for_gpu(gpu)?;
    rda_forward_rows_taped(
        gpu, &op.geom, &op.layer, &op.state, &op.x, op.scratch, op.gated, op.rows, op.tape,
    )
    .map_err(DispatchError::Hip)
}

/// Byte offsets of one RDA layer's state in a lane slab: the F32 `[H, V, K]`
/// recurrent matrix and the three raw `[K - 1, P]` conv histories (oldest ->
/// newest). Every lane slab of a model has the same offsets (Raon:
/// `RaonState::persist_tensor` and its snapshots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdaSlabLayer {
    pub state: usize,
    pub hist_q: usize,
    pub hist_k: usize,
    pub hist_v: usize,
}

impl RdaSlabLayer {
    /// Each lane slab holds this layer's state and histories.
    fn require_in(&self, geom: &RdaGeometry, lanes: &[RecLane<'_>]) -> Result<(), DispatchError> {
        let p = geom.proj();
        let hist = geom.conv_kernel.saturating_sub(1) * p * 4;
        let end = [
            self.state.checked_add(geom.state_elems() * 4),
            self.hist_q.checked_add(hist),
            self.hist_k.checked_add(hist),
            self.hist_v.checked_add(hist),
        ]
        .into_iter()
        .try_fold(0usize, |m, e| e.map(|e| m.max(e)))
        .ok_or_else(|| DispatchError::Hip("rda lanes: slab offset overflow".into()))?;
        for (i, lane) in lanes.iter().enumerate() {
            if lane.src.buf.size() < end || lane.dst.buf.size() < end {
                return Err(DispatchError::Hip(format!(
                    "rda lanes: lane {i} slab ({} / {} B) is smaller than the layer's {end} B",
                    lane.src.buf.size(),
                    lane.dst.buf.size()
                )));
            }
        }
        Ok(())
    }
}

/// The lanes of an RDA lane step: each lane's rows lie in `0..rows`, and no
/// two lanes share a slab (or, when they write rows, a row).
fn require_lanes(
    lanes: &[RecLane<'_>],
    rows: usize,
    writes_rows: bool,
) -> Result<(), DispatchError> {
    rdna_compute::recurrent_lanes::check_lanes("rda lanes", lanes, writes_rows)
        .map_err(|e| DispatchError::Hip(e.to_string()))?;
    match lanes.iter().find(|l| l.row0 + l.rows > rows) {
        Some(l) => Err(DispatchError::Hip(format!(
            "rda lanes: lane rows {}..{} outside the {rows} rows of the planes",
            l.row0,
            l.row0 + l.rows
        ))),
        None => Ok(()),
    }
}

/// The gated delta lanes launch of RDA layers over `lanes` (head_dim 128,
/// per-key-channel decay, contiguous `[rows, P]` / `[rows, H]` planes).
fn rda_gdv_lanes<'a>(
    geom: &RdaGeometry,
    layers: &'a [GatedDeltaVectorLanesLayer<'a>],
    lanes: &'a [RecLane<'a>],
) -> GatedDeltaVectorLanes<'a> {
    let (h, kd) = (geom.n_heads, geom.head_dim);
    let s = GatedDeltaStrides::contiguous(h, 1, kd, kd, DecayAxis::PerKeyChannel);
    GatedDeltaVectorLanes {
        layers,
        lanes,
        n_heads: h,
        qk_group: 1,
        head_dim: kd,
        decay_per_key: true,
        round_out_bf16: geom.round_bf16,
        q_row_stride: s.q_row,
        k_row_stride: s.k_row,
        v_row_stride: s.v_row,
        decay_row_stride: s.decay_row,
        beta_row_stride: s.beta_row,
        out_row_stride: s.out_row,
        state_head_stride: s.state_head,
        state_row_stride: s.state_row,
    }
}

/// The conv lanes launch of RDA q/k/v planes over `lanes` (the forward's
/// geometry: K taps, SiLU, model BF16 rounding, `[rows, P]` planes).
fn rda_conv_lanes<'a>(
    geom: &RdaGeometry,
    entries: &'a [CausalConvLanesEntry<'a>],
    lanes: &'a [RecLane<'a>],
) -> CausalConvLanes<'a> {
    let p = geom.proj();
    CausalConvLanes {
        entries,
        lanes,
        n_channels: p,
        ksize: geom.conv_kernel,
        in_row_stride: p,
        out_row_stride: p,
        w_ch_stride: geom.conv_kernel,
        w_tap_stride: 1,
        hist_tap_stride: p,
        apply_silu: true,
        round_bf16: geom.round_bf16,
    }
}

/// True when the RDA lane steps ([`RdaLanesOp`], [`RdaRollbackOp`]) may
/// launch on this arch. The lane recurrence has no wave64 path: on gfx906
/// (MI50 oracle, HIPF-942, beta `b3ffccddfd`) the lane state is not
/// byte-equal to the one-lane route from step 0 and the cause is open, so
/// every arch that is not wave32 refuses before any launch. Family callers
/// (the Raon DFlash2 rollback) select the one-lane route with this
/// predicate instead of matching the refusal error.
pub fn rda_lanes_supported(arch_caps: &ArchCaps) -> bool {
    arch_caps.is_wave32()
}

/// The typed refusal both lane ops return on an arch without a wave32
/// path. Callers match on `family`/`variant`, never on a message string.
fn rda_lanes_arch_refusal() -> DispatchError {
    DispatchError::UnsupportedVariant {
        family: "rda",
        variant: "lanes_wave32_only",
        arch: "non-wave32",
        quant: "fp32",
    }
}

/// One RDA layer core over the rows of several lanes (one lane epoch): the
/// three convs of every lane in one launch, the row-local prepare over all
/// rows, the recurrence of every lane in one launch, then the row-local gated
/// norm. Lane `i` owns rows `row0 .. row0 + rows` of every plane and updates
/// its slab in place (`src == dst`), or writes `dst` from `src`. Each lane is
/// byte-identical to [`RdaOp`] over its rows on its slab with the per-row
/// chain. Every lane stays on the serial core, even with a tape, so it has
/// fewer than [`RDA_WAVE_MIN_ROWS`] rows.
pub struct RdaLanesOp<'a> {
    pub geom: RdaGeometry,
    pub layer: RdaLayer<'a>,
    pub slab: RdaSlabLayer,
    pub lanes: &'a [RecLane<'a>],
    pub x: RdaProjected<'a>,
    pub scratch: &'a RdaScratch,
    pub gated: &'a GpuTensor,
    /// Rows of the planes; every lane's rows lie in `0..rows`.
    pub rows: usize,
    /// Armed verify: the prepare outputs land in these planes (rollback source).
    pub tape: Option<&'a RdaTape>,
}

impl RdaLanesOp<'_> {
    pub fn validate_for_gpu(&self, gpu: &Gpu) -> Result<(), DispatchError> {
        self.validate_for_arch(&gpu.arch_caps)
    }

    /// [`Self::validate_for_gpu`] with the arch caps only (host tests).
    pub fn validate_for_arch(&self, arch_caps: &ArchCaps) -> Result<(), DispatchError> {
        // The lane recurrence has no wave64 path: on gfx906 the lane state is
        // not byte-equal to the one-lane route from step 0 (HIPF-942 MI50
        // oracle, beta b3ffccddfd; cause open -- the serial kernel shares the
        // same reduction and ISA, and the conv lane kernel is exact on
        // gfx906). Every non-wave32 arch refuses before any launch; the
        // one-lane route stays available on every arch.
        if !rda_lanes_supported(arch_caps) {
            return Err(rda_lanes_arch_refusal());
        }
        self.validate()
    }

    /// [`Self::validate_for_gpu`] without a device (host tests).
    pub fn validate(&self) -> Result<(), DispatchError> {
        require_lanes(self.lanes, self.rows, true)?;
        if let Some(lane) = self
            .lanes
            .iter()
            .find(|lane| lane.rows >= RDA_WAVE_MIN_ROWS)
        {
            return Err(DispatchError::Hip(format!(
                "rda lanes: lane has {} rows; each lane must have fewer than {RDA_WAVE_MIN_ROWS}",
                lane.rows
            )));
        }
        validate_rows(
            &self.geom,
            &self.layer,
            &self.x,
            self.scratch,
            self.gated,
            self.rows,
            self.tape,
        )?;
        self.slab.require_in(&self.geom, self.lanes)
    }
}

/// Validates the op, then issues its four launches.
pub fn execute_rda_lanes(gpu: &mut Gpu, op: &RdaLanesOp<'_>) -> Result<(), DispatchError> {
    op.validate_for_gpu(gpu)?;
    let (geom, s, x, l) = (&op.geom, op.scratch, &op.x, &op.layer);
    let hip =
        |what: &'static str| move |e: String| DispatchError::Hip(format!("rda lanes {what}: {e}"));
    let (q, k, vprime, log_alpha, beta) = match op.tape {
        Some(t) => (&t.q, &t.k, &t.vprime, &t.log_alpha, &t.beta),
        None => (&s.q, &s.k, &s.vprime, &s.log_alpha, &s.beta),
    };
    let conv = |input, out, weight, hist| CausalConvLanesEntry {
        input,
        output: Some((out, weight)),
        hist,
    };
    let entries = [
        conv(x.q_raw, &s.qconv, l.conv_w_q, op.slab.hist_q),
        conv(x.k_raw, &s.kconv, l.conv_w_k, op.slab.hist_k),
        conv(x.v_raw, &s.vconv, l.conv_w_v, op.slab.hist_v),
    ];
    gpu.causal_conv_depthwise_rows_lanes_f32(&rda_conv_lanes(geom, &entries, op.lanes))
        .map_err(|e| hip("conv")(format!("{e:?}")))?;
    let io = RowsIo {
        q_raw: x.q_raw,
        k_raw: x.k_raw,
        v_raw: x.v_raw,
        z: x.z,
        b: x.b,
        delta: x.delta,
        f: x.f,
        gated: op.gated,
        qconv: &s.qconv,
        kconv: &s.kconv,
        vconv: &s.vconv,
        q,
        k,
        vprime,
        log_alpha,
        beta,
        y: &s.y,
    };
    prepare_rows(gpu, geom, l, &io, op.rows).map_err(hip("prepare"))?;
    let layers = [GatedDeltaVectorLanesLayer {
        query: q,
        key: k,
        value: vprime,
        log_decay: log_alpha,
        beta,
        output: Some(&s.y),
        state: op.slab.state,
    }];
    gpu.gated_delta_net_vector_lanes_f32(&rda_gdv_lanes(geom, &layers, op.lanes))
        .map_err(|e| hip("recurrence")(format!("{e:?}")))?;
    gate_rows(gpu, geom, l, &io, op.rows, false).map_err(hip("output gate"))
}

/// One RDA layer of a [`RdaRollbackOp`]: the verify's tape and the layer's
/// slab offsets.
#[derive(Clone, Copy)]
pub struct RdaRollbackLayer<'a> {
    pub tape: &'a RdaTape,
    pub slab: RdaSlabLayer,
}

/// Partial-accept rollback of a verify over every RDA layer and every lane:
/// lane `i` reads its pre-verify slab `src`, reruns the recurrence of its
/// first `rows` (= keep) taped rows from `row0`, and writes the live slab
/// `dst`; each conv history becomes the last `K - 1` rows of
/// `src history ++ kept raw rows`. Two launches (recurrence, histories) for
/// up to 24 layers and 16 lanes. Byte-identical to restoring each lane's
/// slab and rerunning its kept rows one lane and one layer at a time. Only
/// the recurrent state and histories change: the device length and the rest
/// of the slab are the caller's.
pub struct RdaRollbackOp<'a> {
    pub geom: RdaGeometry,
    pub layers: &'a [RdaRollbackLayer<'a>],
    pub lanes: &'a [RecLane<'a>],
    /// Rows the tapes hold; every lane's kept rows lie in `0..rows`.
    pub rows: usize,
}

impl RdaRollbackOp<'_> {
    pub fn validate_for_gpu(&self, gpu: &Gpu) -> Result<(), DispatchError> {
        self.validate_for_arch(&gpu.arch_caps)
    }

    /// [`Self::validate_for_gpu`] with the arch caps only (host tests).
    pub fn validate_for_arch(&self, arch_caps: &ArchCaps) -> Result<(), DispatchError> {
        // Same arch refusal as [`RdaLanesOp::validate_for_arch`]: the rollback
        // launches the same lane recurrence, which has no wave64 path.
        if !rda_lanes_supported(arch_caps) {
            return Err(rda_lanes_arch_refusal());
        }
        self.validate()
    }

    /// [`Self::validate_for_gpu`] without a device (host tests).
    pub fn validate(&self) -> Result<(), DispatchError> {
        if self.layers.is_empty() {
            return Err(DispatchError::Hip("rda rollback: no layers".into()));
        }
        require_lanes(self.lanes, self.rows, false)?;
        for layer in self.layers {
            require_tape(&self.geom, layer.tape, self.rows)?;
            layer.slab.require_in(&self.geom, self.lanes)?;
        }
        Ok(())
    }
}

/// Validates the op, then issues the recurrence and history launches.
pub fn execute_rda_rollback(gpu: &mut Gpu, op: &RdaRollbackOp<'_>) -> Result<(), DispatchError> {
    op.validate_for_gpu(gpu)?;
    let geom = &op.geom;
    let layers: Vec<_> = op
        .layers
        .iter()
        .map(|l| GatedDeltaVectorLanesLayer {
            query: &l.tape.q,
            key: &l.tape.k,
            value: &l.tape.vprime,
            log_decay: &l.tape.log_alpha,
            beta: &l.tape.beta,
            output: None,
            state: l.slab.state,
        })
        .collect();
    gpu.gated_delta_net_vector_lanes_f32(&rda_gdv_lanes(geom, &layers, op.lanes))
        .map_err(|e| DispatchError::Hip(format!("rda rollback recurrence: {e:?}")))?;
    let entries: Vec<_> = op
        .layers
        .iter()
        .flat_map(|l| {
            [
                (&l.tape.q_raw, l.slab.hist_q),
                (&l.tape.k_raw, l.slab.hist_k),
                (&l.tape.v_raw, l.slab.hist_v),
            ]
        })
        .map(|(input, hist)| CausalConvLanesEntry {
            input,
            output: None,
            hist,
        })
        .collect();
    gpu.causal_conv_depthwise_rows_lanes_f32(&rda_conv_lanes(geom, &entries, op.lanes))
        .map_err(|e| DispatchError::Hip(format!("rda rollback conv history: {e:?}")))
}

/// One stage of an RDA layer: the forward core of one sequence or of lanes,
/// or the partial-accept rollback.
pub enum RdaStage<'a> {
    Layer(RdaOp<'a>),
    Lanes(RdaLanesOp<'a>),
    Rollback(RdaRollbackOp<'a>),
}

impl RdaStage<'_> {
    pub fn validate_for_gpu(&self, gpu: &Gpu) -> Result<(), DispatchError> {
        match self {
            RdaStage::Layer(op) => op.validate_for_gpu(gpu),
            RdaStage::Lanes(op) => op.validate_for_gpu(gpu),
            RdaStage::Rollback(op) => op.validate_for_gpu(gpu),
        }
    }
}

/// Execute one [`RdaStage`].
pub fn execute_rda_stage(gpu: &mut Gpu, stage: &RdaStage<'_>) -> Result<(), DispatchError> {
    match stage {
        RdaStage::Layer(op) => execute_rda(gpu, op),
        RdaStage::Lanes(op) => execute_rda_lanes(gpu, op),
        RdaStage::Rollback(op) => execute_rda_rollback(gpu, op),
    }
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    /// An F32 tensor of `elems` values over a never-dereferenced buffer at a
    /// fresh address (the tape check compares addresses).
    fn f32(elems: usize) -> GpuTensor {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
        let addr = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) << 32;
        GpuTensor {
            buf: unsafe {
                hip_bridge::DeviceBuffer::metadata_only(
                    std::ptr::without_provenance_mut(addr),
                    elems * 4,
                )
            },
            shape: vec![elems],
            dtype: DType::F32,
        }
    }
    fn tape_alias(raw: &GpuTensor) -> GpuTensor {
        GpuTensor {
            // The test drops the tape before its metadata-only source.
            buf: unsafe { raw.buf.alias() },
            shape: raw.shape.clone(),
            dtype: raw.dtype,
        }
    }

    struct Planes {
        geom: RdaGeometry,
        wide: GpuTensor,
        state: GpuTensor,
        scratch: RdaScratch,
    }

    /// Every plane sized for `max_rows` rows of a 2-head x 128 layer.
    fn planes(max_rows: usize) -> Planes {
        let geom = RdaGeometry {
            n_heads: 2,
            ..RdaGeometry::raon()
        };
        let p = max_rows * geom.proj().max(geom.conv_kernel * geom.proj());
        Planes {
            geom,
            wide: f32(p),
            state: f32(geom.state_elems()),
            scratch: RdaScratch {
                max_rows,
                qconv: f32(p),
                kconv: f32(p),
                vconv: f32(p),
                q: f32(p),
                k: f32(p),
                vprime: f32(p),
                log_alpha: f32(p),
                beta: f32(p),
                y: f32(p),
                chunk: None,
            },
        }
    }

    fn op<'a>(p: &'a Planes, rows: usize, x_raw: &'a GpuTensor) -> RdaOp<'a> {
        let w = &p.wide;
        RdaOp {
            geom: p.geom,
            layer: RdaLayer {
                conv_w_q: w,
                conv_w_k: w,
                conv_w_v: w,
                a_log: w,
                dt_bias: w,
                o_norm_gamma: w,
            },
            state: RdaLayerState {
                state: &p.state,
                hist_q: w,
                hist_k: w,
                hist_v: w,
                slot: 0,
                state_slot_stride: p.geom.state_elems(),
            },
            x: RdaProjected {
                q_raw: x_raw,
                k_raw: x_raw,
                v_raw: x_raw,
                z: w,
                b: w,
                delta: w,
                f: w,
            },
            scratch: &p.scratch,
            gated: w,
            rows,
            tape: None,
        }
    }

    #[test]
    fn layer_refuses_rows_past_the_scratch() {
        let p = planes(4);
        assert!(op(&p, 4, &p.wide).validate().is_ok());
        assert!(op(&p, 5, &p.wide).validate().is_err());
    }

    /// An armed verify must project into the tape it records, or the rollback
    /// replays rows the forward never wrote.
    #[test]
    fn armed_layer_projects_into_its_tape() {
        let p = planes(4);
        let tape_raw = f32(p.wide.numel());
        let tape = RdaTape {
            q_raw: tape_alias(&tape_raw),
            k_raw: tape_alias(&tape_raw),
            v_raw: tape_alias(&tape_raw),
            q: f32(p.wide.numel()),
            k: f32(p.wide.numel()),
            vprime: f32(p.wide.numel()),
            log_alpha: f32(p.wide.numel()),
            beta: f32(p.wide.numel()),
        };
        let armed = |x_raw| RdaOp {
            tape: Some(&tape),
            ..op(&p, 4, x_raw)
        };
        assert!(armed(&tape_raw).validate().is_ok());
        assert!(armed(&p.wide).validate().is_err());
    }

    /// One layer in a slab: the state at byte 0, then the q, k, v histories.
    fn slab_layer(geom: &RdaGeometry) -> (RdaSlabLayer, usize) {
        let state = geom.state_elems() * 4;
        let hist = (geom.conv_kernel - 1) * geom.proj() * 4;
        let slab = RdaSlabLayer {
            state: 0,
            hist_q: state,
            hist_k: state + hist,
            hist_v: state + 2 * hist,
        };
        (slab, state + 3 * hist)
    }

    /// The lanes run in one grid: two lanes that write one slab or one row
    /// would race.
    #[test]
    fn lanes_refuse_shared_slabs_rows_and_rows_past_the_planes() {
        let p = planes(4);
        let (slab, bytes) = slab_layer(&p.geom);
        let (a, b) = (f32(bytes / 4), f32(bytes / 4));
        let base = op(&p, 4, &p.wide);
        let lane = |s, row0, rows| RecLane {
            src: s,
            dst: s,
            row0,
            rows,
        };
        let check = |lanes: &[RecLane<'_>]| {
            RdaLanesOp {
                geom: p.geom,
                layer: base.layer,
                slab,
                lanes,
                x: base.x,
                scratch: &p.scratch,
                gated: base.gated,
                rows: 4,
                tape: None,
            }
            .validate()
        };
        assert!(check(&[lane(&a, 0, 1), lane(&b, 1, 3)]).is_ok());
        assert!(check(&[lane(&a, 0, 1), lane(&a, 1, 3)]).is_err());
        assert!(check(&[lane(&a, 0, 2), lane(&b, 1, 3)]).is_err());
        assert!(check(&[lane(&a, 0, 1), lane(&b, 2, 3)]).is_err());
    }

    #[test]
    fn lanes_keep_serial_scan_per_lane_with_or_without_tape() {
        let rows = RDA_WAVE_MIN_ROWS + 1;
        let p = planes(rows);
        let tape_raw = f32(p.wide.numel());
        let tape = RdaTape {
            q_raw: tape_alias(&tape_raw),
            k_raw: tape_alias(&tape_raw),
            v_raw: tape_alias(&tape_raw),
            q: f32(p.wide.numel()),
            k: f32(p.wide.numel()),
            vprime: f32(p.wide.numel()),
            log_alpha: f32(p.wide.numel()),
            beta: f32(p.wide.numel()),
        };
        let (slab, bytes) = slab_layer(&p.geom);
        let (a, b) = (f32(bytes / 4), f32(bytes / 4));
        let check = |first_rows, x_raw, tape| {
            let lanes = [
                RecLane {
                    src: &a,
                    dst: &a,
                    row0: 0,
                    rows: first_rows,
                },
                RecLane {
                    src: &b,
                    dst: &b,
                    row0: first_rows,
                    rows: rows - first_rows,
                },
            ];
            let base = op(&p, rows, x_raw);
            RdaLanesOp {
                geom: p.geom,
                layer: base.layer,
                slab,
                lanes: &lanes,
                x: base.x,
                scratch: &p.scratch,
                gated: base.gated,
                rows,
                tape,
            }
            .validate()
        };

        assert!(check(RDA_WAVE_MIN_ROWS - 1, &p.wide, None).is_ok());
        assert!(check(RDA_WAVE_MIN_ROWS, &p.wide, None).is_err());
        assert!(check(RDA_WAVE_MIN_ROWS - 1, &tape_raw, Some(&tape)).is_ok());
        assert!(check(RDA_WAVE_MIN_ROWS, &tape_raw, Some(&tape)).is_err());
    }

    #[test]
    fn rollback_needs_kept_rows_in_the_tape_and_whole_slabs() {
        let p = planes(4);
        let (slab, bytes) = slab_layer(&p.geom);
        let n = bytes / 4;
        // byte_view uses ptr.add, so all offset views need live backing.
        let mut storage = Vec::<f32>::with_capacity(4 * n);
        let pool = unsafe {
            hip_bridge::DeviceBuffer::metadata_only(storage.as_mut_ptr().cast(), 4 * bytes)
        };
        let view = |offset: usize| GpuTensor {
            buf: pool.byte_view(offset * 4, bytes),
            shape: vec![n],
            dtype: DType::F32,
        };
        let snap = view(0);
        let live = view(n);
        let next = view(2 * n);
        let other = view(3 * n);
        let shifted = view(n + 64);
        let small = f32(n - 1);
        let rows4 = || f32(4 * p.geom.proj());
        let tape = RdaTape {
            q_raw: rows4(),
            k_raw: rows4(),
            v_raw: rows4(),
            q: rows4(),
            k: rows4(),
            vprime: rows4(),
            log_alpha: rows4(),
            beta: rows4(),
        };
        let layers = [RdaRollbackLayer { tape: &tape, slab }];
        let lane = |src, dst, row0, rows| RecLane {
            src,
            dst,
            row0,
            rows,
        };
        let check = |lanes: &[RecLane<'_>], rows| {
            RdaRollbackOp {
                geom: p.geom,
                layers: &layers,
                lanes,
                rows,
            }
            .validate()
        };
        let a = lane(&snap, &live, 0, 2);
        let b = lane(&other, &next, 2, 2);
        assert!(check(&[a, b], 4).is_ok());
        assert!(check(&[a, RecLane { src: &snap, ..b }], 4).is_ok());
        assert!(check(&[a, RecLane { dst: &shifted, ..b }], 4).is_err());
        let conflict = RecLane {
            src: &shifted,
            dst: &other,
            ..b
        };
        assert!(check(&[a, conflict], 4).is_err());
        assert!(check(&[conflict, a], 4).is_err());
        assert!(check(&[lane(&live, &shifted, 0, 2)], 4).is_err());
        assert!(check(&[lane(&snap, &live, 0, 0)], 4).is_err());
        assert!(check(&[lane(&snap, &live, 0, 5)], 4).is_err());
        assert!(check(&[a], 5).is_err());
        assert!(check(&[a, RecLane { src: &small, ..b }], 4).is_err());
        assert!(check(&[a, RecLane { dst: &small, ..b }], 4).is_err());
    }

    /// The wave64 refusal is pinned on the arch caps alone: both lane ops
    /// refuse every non-wave32 arch before any launch -- including the wave64
    /// archs `is_wave64_native` misses (gfx90c, gfx900, gfx90a, gfx950) and
    /// unknown archs -- and accept the wave32 archs. The one-lane [`RdaOp`]
    /// carries no arch gate (`RdaOp::validate_for_gpu` ignores the device).
    #[test]
    fn lanes_refuse_every_non_wave32_arch_before_any_launch() {
        let p = planes(4);
        let (slab, bytes) = slab_layer(&p.geom);
        let n = bytes / 4;
        let (a, b) = (f32(n), f32(n));
        let base = op(&p, 4, &p.wide);
        let lanes = [
            RecLane {
                src: &a,
                dst: &a,
                row0: 0,
                rows: 1,
            },
            RecLane {
                src: &b,
                dst: &b,
                row0: 1,
                rows: 3,
            },
        ];
        let lanes_op = RdaLanesOp {
            geom: p.geom,
            layer: base.layer,
            slab,
            lanes: &lanes,
            x: base.x,
            scratch: &p.scratch,
            gated: base.gated,
            rows: 4,
            tape: None,
        };
        let rows4 = || f32(4 * p.geom.proj());
        let tape = RdaTape {
            q_raw: rows4(),
            k_raw: rows4(),
            v_raw: rows4(),
            q: rows4(),
            k: rows4(),
            vprime: rows4(),
            log_alpha: rows4(),
            beta: rows4(),
        };
        let layers = [RdaRollbackLayer { tape: &tape, slab }];
        let (snap, live, other, next) = (f32(n), f32(n), f32(n), f32(n));
        let rlanes = [
            RecLane {
                src: &snap,
                dst: &live,
                row0: 0,
                rows: 2,
            },
            RecLane {
                src: &other,
                dst: &next,
                row0: 2,
                rows: 2,
            },
        ];
        let rollback_op = RdaRollbackOp {
            geom: p.geom,
            layers: &layers,
            lanes: &rlanes,
            rows: 4,
        };
        // Both ops are geometrically valid, so a wave32 arch reaches Ok and
        // only the arch refusal can fail a non-wave32 arch.
        assert!(lanes_op.validate().is_ok());
        assert!(rollback_op.validate().is_ok());
        let caps = |arch: &str| {
            ArchCaps::new(
                arch,
                std::sync::Arc::new(rdna_compute::feature_flags::FeatureFlags::for_test(arch)),
            )
        };
        for arch in [
            "gfx906", "gfx908", "gfx940", "gfx941", "gfx942", "gfx90c", "gfx900", "gfx90a",
            "gfx950", "gfx9999",
        ] {
            let c = caps(arch);
            assert!(!rda_lanes_supported(&c), "{arch}");
            for (name, result) in [
                ("lanes", lanes_op.validate_for_arch(&c)),
                ("rollback", rollback_op.validate_for_arch(&c)),
            ] {
                assert!(
                    matches!(
                        result,
                        Err(DispatchError::UnsupportedVariant {
                            family: "rda",
                            variant: "lanes_wave32_only",
                            ..
                        })
                    ),
                    "{arch} {name}: {result:?}"
                );
            }
        }
        for arch in [
            "gfx1010", "gfx1030", "gfx1036", "gfx1100", "gfx1151", "gfx1201",
        ] {
            let c = caps(arch);
            assert!(rda_lanes_supported(&c), "{arch}");
            assert!(lanes_op.validate_for_arch(&c).is_ok(), "{arch} lanes");
            assert!(rollback_op.validate_for_arch(&c).is_ok(), "{arch} rollback");
        }
    }
}
