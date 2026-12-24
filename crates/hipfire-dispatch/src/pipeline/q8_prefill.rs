// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Prefill activation-precision tiers (gfx1201, gfx1100, gfx1151) and the tiered Q8_0 prefill GEMM.
//!
//! A caller picks a [`PrefillActTier`] per GEMM *site*; every quantized tier is an opt-in that the
//! runtime admission ([`prefill_quant_admitted`]) can refuse, in which case the F16 route runs
//! (never an error). The tier that actually ran is reported back where a call returns one.

use crate::types::DispatchError;
use rdna_compute::{
    q8_0_gfx906_mmq_head_class, q8_mmq_gfx11_admits, Gpu, GpuTensor, Q8A8Activations,
    Q8MmqActivations,
};

/// Activation precision of one prefill GEMM site.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrefillActTier {
    /// F16 activations (the architecture's default F16 WMMA route).
    #[default]
    F16,
    /// Symmetric int4 activations (`wmma_i32_16x16x32_iu4`, `block_i4_128`). qt44 weights only.
    A4,
    /// Int8 activations (`wmma_i32_16x16x16_iu8`; `block_i8_128` for qt44 weights, per-32 int8
    /// blocks for Q8_0 weights).
    A8,
    /// e4m3 activations (`wmma_f32_16x16x16_fp8_fp8_w32_gfx12`).
    Fp8,
}

impl PrefillActTier {
    /// `f16|a4|a8|fp8` (ASCII case-insensitive, surrounding whitespace ignored).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" => Some(Self::F16),
            "a4" => Some(Self::A4),
            "a8" => Some(Self::A8),
            "fp8" => Some(Self::Fp8),
            _ => None,
        }
    }

    /// The name [`Self::parse`] accepts.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::A4 => "a4",
            Self::A8 => "a8",
            Self::Fp8 => "fp8",
        }
    }
}

/// Row floor of every quantized prefill tier: below it the weight stream dominates each route and
/// the F16 route stays.
pub const PREFILL_QUANT_MIN_ROWS: usize = 64;

/// Arch half of the quantized prefill tiers (pure): the grouped symmetric qt44 cores
/// (routed/shared/dense FFN) run W4A8 on gfx1201 and on the gfx11 twin (gfx1100, gfx1151), W4A4 and
/// FP8 on gfx1201 only; the tiered Q8_0 GEMM is W8A8 on gfx1201 and on gfx1100 / gfx1151 (i8-MMQ 64x64
/// kernel), FP8 on gfx1201 only ([`q8_0_weight_admits`]).
pub fn grouped_sym_tier_admits(arch: &str, tier: PrefillActTier) -> bool {
    use rdna_compute::moe_grouped_qt44_iu4 as g;
    match tier {
        PrefillActTier::F16 => true,
        PrefillActTier::A8 => g::a8_supported(arch),
        PrefillActTier::A4 | PrefillActTier::Fp8 => g::a4_fp8_supported(arch),
    }
}

/// Runtime admission shared by every quantized prefill tier: at least
/// [`PREFILL_QUANT_MIN_ROWS`] rows, and neither graph capture nor Redline recording (the
/// quantizers allocate through the MMQ scratch). The arch, shape and weight-format conditions are
/// the call site's ([`grouped_sym_tier_admits`], [`q8_0_prefill_runs`]).
pub fn prefill_quant_admitted(gpu: &Gpu, rows: usize) -> bool {
    quant_admitted(rows, gpu.graphs.capture_mode || gpu.replay.is_recording())
}

fn quant_admitted(route: usize, recording: bool) -> bool {
    route >= PREFILL_QUANT_MIN_ROWS && !recording
}

/// The gfx1151 35B trunk uses the ordinary prefill recipe even for a one-row tail.
/// The ordinary intent overrides any EP row cap. Decode and verify cannot opt in.
pub(super) fn q8_trunk_a8(
    flags: &rdna_compute::FeatureFlags,
    intent: rdna_compute::prefill_invariant::PrefillRouteIntent,
    declared: bool,
    recording: bool,
    m: usize,
    k: usize,
    rows: usize,
) -> bool {
    use rdna_compute::prefill_invariant::{route_rows_of, PrefillRouteIntent};
    let route = route_rows_of(intent.canonical_routing(), 0, rows);
    declared
        && !flags.q8_batched_legacy
        && intent == PrefillRouteIntent::OrdinaryPrefill
        && quant_admitted(route, recording)
        && q8_0_weight_admits(&flags.arch, PrefillActTier::A8, m, k).is_ok()
}

/// Arch half of the tiered Q8_0 GEMM (pure): the weight-shape part of [`q8_0_prefill_runs`] for
/// a Q8_0 weight `[m, k]`. gfx1201 runs W8A8 (and FP8) on any `k % 32 == 0`; gfx1100 and gfx1151
/// run W8A8 on the i8-MMQ 64x64 kernel (`gemm_q8_0_mmq_4w_gfx1151`), which needs `k % 128 == 0`
/// (M and N tails are bounds-checked in the kernel). Every other arch, and the A4 tier, has no Q8_0 route. `Err` is the reason
/// the weight stays on the F16 route.
pub fn q8_0_weight_admits(
    arch: &str,
    tier: PrefillActTier,
    m: usize,
    k: usize,
) -> Result<(), &'static str> {
    match (arch, tier) {
        (_, PrefillActTier::F16) => Ok(()),
        (_, PrefillActTier::A4) => Err("Q8_0 has no A4 route"),
        ("gfx1201", _) => {
            if k > 0 && k % 32 == 0 {
                Ok(())
            } else {
                Err("Q8_0 K is not a multiple of 32")
            }
        }
        ("gfx1100" | "gfx1151", PrefillActTier::A8) => {
            if m > 0 && k > 0 && k % 128 == 0 {
                Ok(())
            } else {
                Err("Q8_0 gfx11 int8 route needs K % 128 == 0")
            }
        }
        ("gfx1100" | "gfx1151", PrefillActTier::Fp8) => Err("FP8 prefill tier is gfx1201-only"),
        _ => Err("Q8_0 has no int8 route on this arch"),
    }
}

/// Whether [`q8_0_prefill_gemm`] with `tier` runs a quantized route for a Q8_0 weight `[m, k]` at
/// this many `rows` (`false`: it would run the F16 batched GEMM).
pub fn q8_0_prefill_runs(gpu: &Gpu, tier: PrefillActTier, m: usize, k: usize, rows: usize) -> bool {
    if !prefill_quant_admitted(gpu, rows) || q8_0_weight_admits(&gpu.arch, tier, m, k).is_err() {
        return false;
    }
    match gpu.arch.as_str() {
        "gfx1201" => match tier {
            PrefillActTier::A8 => gpu.q8_a8_supported(k),
            PrefillActTier::Fp8 => gpu.q8_fp8_supported(k),
            PrefillActTier::F16 | PrefillActTier::A4 => false,
        },
        "gfx1100" | "gfx1151" => tier == PrefillActTier::A8,
        _ => false,
    }
}

/// Whether [`q8_0_prefill_gemm`] at `tier` runs the gfx11 F16 wmma GEMM
/// (`gemm_q8_0_batched_chunked` -> `gemm_q8_0_wmma`) for this `[m, k]` projection over `rows`:
/// the route whose launcher takes an F16-typed X and skips its own F32->F16 convert. Callers
/// that feed several such projections from one F32 plane convert it once
/// (`Gpu::convert_f32_to_f16_into`) and call [`q8_0_prefill_gemm_f16x`] with the F16 plane:
/// the same `convert_f32_to_f16` kernel produced the same F16 words, so the outputs are
/// bit-identical to [`q8_0_prefill_gemm`] on the F32 plane. Never true on gfx1201 (its callers
/// keep their own converts) or for a tier whose quantized route would run.
pub fn q8_0_f16_x_shareable(
    gpu: &Gpu,
    tier: PrefillActTier,
    m: usize,
    k: usize,
    rows: usize,
) -> bool {
    tier == PrefillActTier::F16
        && !q8_0_prefill_runs(gpu, tier, m, k, rows)
        && gpu.q8_0_wmma_shared_f16_x_ok(m, k, rows)
}

/// `y[rows, m] = x[rows, k] @ W_q8[m, k]^T` for a Q8_0 weight `w` (F32 `x`/`y`), at the activation
/// precision `tier`: `A8` -> `gemm_q8_0_a8_batched` (int8 activations per 32-K block), `Fp8` ->
/// `gemm_q8_0_fp8_batched`, each when the device and `k` support it and the runtime admission
/// ([`prefill_quant_admitted`]) holds; anything else (including `F16`, `A4`, decode-sized `rows`,
/// graph capture) runs `gemm_q8_0_batched_chunked`. Returns the tier that ran.
#[allow(clippy::too_many_arguments)]
pub fn q8_0_prefill_gemm(
    gpu: &mut Gpu,
    tier: PrefillActTier,
    w: &GpuTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
) -> Result<PrefillActTier, DispatchError> {
    // HIPF-1727: gfx906 Q8_0 MMQ head arm at prefill widths. Same shape
    // class as the decode/verify gate in `gemm_q8_0_batched_f32_chunked`
    // (`q8_0_gfx906_mmq_head_class`: m >= 32768, k above the wide-GEMV
    // bound, k % 128 == 0), so a Q8_0 lm_head on the MI50 takes the
    // wave64 dp4a MMQ kernel for prompt-processing rows too, where the
    // scalar `gemm_q8_0_batched` fallthrough otherwise re-streams the
    // weight per 64-row chunk. Kept self-contained here (not in
    // `q8_0_weight_admits` / `q8_0_prefill_runs`) so no other tier
    // consumer's admission changes; the runtime admission
    // (`prefill_quant_admitted`: rows >= 64, no capture, no recording)
    // and the 4-byte weight-base alignment the kernel's dword loads need
    // are checked at this arm. Numerics change by design (Q8_1
    // activations + per-32-K fold order; bit-identical to the gfx11 Q8_0
    // MMQ kernels on the same quantized activations) — same drift class
    // as the decode/verify arm.
    if tier == PrefillActTier::A8
        && prefill_quant_admitted(gpu, rows)
        && gpu.arch_caps.is_gfx906()
        && q8_0_gfx906_mmq_head_class(m, k)
        && (w.buf.as_ptr() as usize) % 4 == 0
    {
        hip!(gpu.gemm_q8_0_mmq_gfx906_batched(w, x, y, m, k, rows))?;
        return Ok(tier);
    }
    if q8_0_prefill_runs(gpu, tier, m, k, rows) {
        match tier {
            PrefillActTier::A8
                if gpu.arch == "gfx1100" && gpu.q8_mmq_gfx11_supported(k, w.buf.as_ptr()) =>
            {
                // Tiled i8-MMQ (bit-identical to the 64x64 kernel below).
                hip!(gpu.gemm_q8_0_mmq_gfx11_batched(w, x, y, m, k, rows))?
            }
            PrefillActTier::A8 if gpu.arch != "gfx1201" => {
                hip!(gpu.gemm_q8_0_mmq_4w_gfx1151(w, x, y, m, k, rows))?
            }
            PrefillActTier::A8 => hip!(gpu.gemm_q8_0_a8_batched(w, x, y, m, k, rows))?,
            PrefillActTier::Fp8 => hip!(gpu.gemm_q8_0_fp8_batched(w, x, y, m, k, rows))?,
            PrefillActTier::F16 | PrefillActTier::A4 => unreachable!("not admitted above"),
        }
        return Ok(tier);
    }
    hip!(gpu.gemm_q8_0_batched_chunked(w, x, y, m, k, rows))?;
    Ok(PrefillActTier::F16)
}

/// One activation tensor quantized once for every A8 Q8_0 consumer of a node (RDA q/k/v/g, MLA
/// q_a/kv_a/g). On gfx1201 the int8 plane and block scales live in the `Gpu`'s W8A8 scratch; on
/// gfx1100 the Q8_1 plane lives in the Q8_1 MMQ scratch. Either way the value is valid only until
/// the next quantizer of that scratch runs or the scratch grows: the lifetime is one node, and
/// [`q8_0_prefill_gemm_prepared`] re-quantizes (never reads stale bytes) when a later quantizer
/// overwrote it, or when the consumer's `x`, `k` or `rows` differ.
#[derive(Clone, Copy, Debug)]
pub struct PreparedA8 {
    acts: PreparedActs,
    x: *const std::ffi::c_void,
}

#[derive(Clone, Copy, Debug)]
enum PreparedActs {
    /// gfx1201 `quantize_x_q8_blk32` sidecar.
    Gfx12(Q8A8Activations),
    /// gfx1100 `quantize_q8_1_mmq_ds4` plane (tiled i8-MMQ route).
    Gfx11(Q8MmqActivations),
}

/// Quantize `x[rows, k]` once when an A8 Q8_0 projection `[m, k]` runs a W8A8 route whose
/// quantizer can be shared ([`q8_0_prefill_runs`]): the gfx1201 W8A8 route, or the gfx1100 tiled
/// i8-MMQ route (`gemm_q8_0_mmq_gfx11_batched`; the 64x64 fallback and gfx1151 quantize inside
/// their own call). `None` (nothing launched) otherwise: the consumers then take their ordinary
/// route. Bit-identical to what each [`q8_0_prefill_gemm`] call quantizes itself.
pub fn q8_0_prefill_prepare(
    gpu: &mut Gpu,
    tier: PrefillActTier,
    x: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
) -> Result<Option<PreparedA8>, DispatchError> {
    if tier != PrefillActTier::A8 || !q8_0_prefill_runs(gpu, tier, m, k, rows) {
        return Ok(None);
    }
    let acts = match gpu.arch.as_str() {
        "gfx1201" => PreparedActs::Gfx12(hip!(gpu.q8_a8_quantize_x(x, rows, k))?),
        "gfx1100" if q8_mmq_gfx11_admits(&gpu.arch, k) => {
            PreparedActs::Gfx11(hip!(gpu.q8_mmq_quantize_x(x, rows, k))?)
        }
        _ => return Ok(None),
    };
    Ok(Some(PreparedA8 {
        acts,
        x: x.buf.as_ptr() as *const std::ffi::c_void,
    }))
}

/// What [`q8_0_prefill_gemm_prepared`] ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8PrefillRun {
    /// The activation tier that ran.
    pub tier: PrefillActTier,
    /// `y` already holds BF16-rounded values (the A8 epilogue applied the round); the caller must
    /// not round it again. Only ever `true` when `bf16_out` was requested.
    pub bf16_fused: bool,
}

/// [`q8_0_prefill_gemm`] with two optional reuses on the A8 route: it consumes `prepared` when
/// that still describes this call's `x`, `k` and `rows` (GEMM only, no quantizer launch; else it
/// quantizes `x` itself), and on gfx1201 / gfx1100 with `bf16_out` the GEMM epilogue rounds every output to
/// BF16 (bit-identical to a separate in-place `bf16_round_trip_f32_strided` pass, see
/// `Gpu::gemm_q8_0_a8_gemm_bf16`; the gfx1100 tiled GEMM does the same through its `_bf16` entries,
/// `Gpu::gemm_q8_0_mmq_gfx11_gemm_bf16`; the gfx1100 F16 wmma route through `gemm_q8_0_wmma_bf16`,
/// see [`q8_0_prefill_gemm_f16x`]). Every other case is exactly [`q8_0_prefill_gemm`].
#[allow(clippy::too_many_arguments)]
pub fn q8_0_prefill_gemm_prepared(
    gpu: &mut Gpu,
    tier: PrefillActTier,
    prepared: Option<&PreparedA8>,
    w: &GpuTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
    bf16_out: bool,
) -> Result<Q8PrefillRun, DispatchError> {
    if tier == PrefillActTier::A8
        && gpu.arch == "gfx1201"
        && q8_0_prefill_runs(gpu, tier, m, k, rows)
    {
        let reuse = prepared.and_then(|p| match p.acts {
            PreparedActs::Gfx12(a)
                if a.rows() == rows
                    && a.k() == k
                    && p.x == x.buf.as_ptr() as *const std::ffi::c_void
                    && gpu.q8_a8_acts_current(&a) =>
            {
                Some(a)
            }
            _ => None,
        });
        let acts = match reuse {
            Some(a) => a,
            None => hip!(gpu.q8_a8_quantize_x(x, rows, k))?,
        };
        if bf16_out {
            hip!(gpu.gemm_q8_0_a8_gemm_bf16(w, &acts, y, m))?;
        } else {
            hip!(gpu.gemm_q8_0_a8_gemm(w, &acts, y, m))?;
        }
        return Ok(Q8PrefillRun {
            tier,
            bf16_fused: bf16_out,
        });
    }
    if tier == PrefillActTier::A8
        && gpu.arch == "gfx1100"
        && q8_0_prefill_runs(gpu, tier, m, k, rows)
        && gpu.q8_mmq_gfx11_supported(k, w.buf.as_ptr())
    {
        let reuse = prepared.and_then(|p| match p.acts {
            PreparedActs::Gfx11(a)
                if a.rows() == rows
                    && a.k() == k
                    && p.x == x.buf.as_ptr() as *const std::ffi::c_void
                    && gpu.q8_mmq_acts_current(&a) =>
            {
                Some(a)
            }
            _ => None,
        });
        let acts = match reuse {
            Some(a) => a,
            None => hip!(gpu.q8_mmq_quantize_x(x, rows, k))?,
        };
        if bf16_out {
            hip!(gpu.gemm_q8_0_mmq_gfx11_gemm_bf16(w, &acts, y, m))?;
        } else {
            hip!(gpu.gemm_q8_0_mmq_gfx11_gemm(w, &acts, y, m))?;
        }
        return Ok(Q8PrefillRun {
            tier,
            bf16_fused: bf16_out,
        });
    }
    if bf16_out
        && !q8_0_prefill_runs(gpu, tier, m, k, rows)
        && gpu.q8_0_wmma_bf16_epilogue_ok(m, k, rows)
    {
        // The route `q8_0_prefill_gemm` takes here is `gemm_q8_0_batched_chunked` ->
        // `gemm_q8_0_wmma`: its BF16-epilogue twin is bit-identical to that plus the round pass.
        hip!(gpu.gemm_q8_0_wmma_bf16(w, x, y, m, k, rows))?;
        return Ok(Q8PrefillRun {
            tier: PrefillActTier::F16,
            bf16_fused: true,
        });
    }
    let tier = q8_0_prefill_gemm(gpu, tier, w, x, y, m, k, rows)?;
    Ok(Q8PrefillRun {
        tier,
        bf16_fused: false,
    })
}

/// The GEMM of a [`q8_0_f16_x_shareable`] projection whose F32 plane was already converted to the
/// F16 plane `x16` (`Gpu::convert_f32_to_f16_into`): the F16 wmma GEMM reads `x16` as staged. With
/// `bf16_out` on gfx1100 the epilogue rounds every output to BF16 (`gemm_q8_0_wmma_bf16`) and the
/// result is `true` (the caller must not round again); otherwise `false` and `y` holds the F32
/// accumulators exactly as [`q8_0_prefill_gemm`] leaves them. Bit-identical to
/// [`q8_0_prefill_gemm_prepared`] on the F32 plane either way.
#[allow(clippy::too_many_arguments)]
pub fn q8_0_prefill_gemm_f16x(
    gpu: &mut Gpu,
    w: &GpuTensor,
    x16: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    rows: usize,
    bf16_out: bool,
) -> Result<bool, DispatchError> {
    if bf16_out && gpu.q8_0_wmma_bf16_epilogue_ok(m, k, rows) {
        hip!(gpu.gemm_q8_0_wmma_bf16(w, x16, y, m, k, rows))?;
        return Ok(true);
    }
    hip!(gpu.gemm_q8_0_batched_chunked(w, x16, y, m, k, rows))?;
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_names_round_trip() {
        for t in [
            PrefillActTier::F16,
            PrefillActTier::A4,
            PrefillActTier::A8,
            PrefillActTier::Fp8,
        ] {
            assert_eq!(PrefillActTier::parse(t.name()), Some(t));
        }
        assert_eq!(PrefillActTier::parse(" FP8 "), Some(PrefillActTier::Fp8));
        assert_eq!(PrefillActTier::parse("a5"), None);
        assert_eq!(PrefillActTier::parse(""), None);
        assert_eq!(PrefillActTier::default(), PrefillActTier::F16);
    }

    #[test]
    fn q8_trunk_a8_uses_the_ordinary_recipe_even_below_the_row_floor() {
        use rdna_compute::prefill_invariant::PrefillRouteIntent::*;
        let mut flags = rdna_compute::FeatureFlags::for_test("gfx1151");
        for legacy in [false, true] {
            flags.q8_batched_legacy = legacy;
            for rows in [1, 40, 63, 64, 80] {
                let selects = |intent| q8_trunk_a8(&flags, intent, true, false, 4096, 2048, rows);
                assert_eq!(selects(OrdinaryPrefill), !legacy, "rows={rows}");
                assert!(!selects(Product), "decode rows={rows}");
                assert!(!selects(InvariantProfile));
            }
        }
        flags.q8_batched_legacy = false;
        let selects = |declared, recording| {
            q8_trunk_a8(&flags, OrdinaryPrefill, declared, recording, 4096, 2048, 64)
        };
        assert!(!selects(false, false));
        assert!(!selects(true, true));
    }

    #[test]
    fn q8_0_weight_admission_per_arch() {
        use PrefillActTier::*;
        // gfx1201: any K % 32, A8 and FP8, never A4
        assert!(q8_0_weight_admits("gfx1201", A8, 40, 2560).is_ok());
        assert!(q8_0_weight_admits("gfx1201", Fp8, 5120, 576).is_ok());
        assert_eq!(
            q8_0_weight_admits("gfx1201", A8, 64, 100),
            Err("Q8_0 K is not a multiple of 32")
        );
        assert_eq!(
            q8_0_weight_admits("gfx1201", A4, 64, 128),
            Err("Q8_0 has no A4 route")
        );
        // gfx1100 / gfx1151: A8 on the i8-MMQ 64x64 kernel only (K % 128)
        for arch in ["gfx1100", "gfx1151"] {
            assert!(q8_0_weight_admits(arch, A8, 5120, 2560).is_ok(), "{arch}");
            assert!(q8_0_weight_admits(arch, A8, 576, 2560).is_ok(), "{arch}");
            assert!(q8_0_weight_admits(arch, A8, 40, 2560).is_ok(), "{arch}");
            assert!(q8_0_weight_admits(arch, A8, 2560, 12032).is_ok(), "{arch}");
            for (m, k) in [(7680, 576), (5120, 32), (5120, 100)] {
                assert_eq!(
                    q8_0_weight_admits(arch, A8, m, k),
                    Err("Q8_0 gfx11 int8 route needs K % 128 == 0"),
                    "{arch} {m}x{k}"
                );
            }
            assert_eq!(
                q8_0_weight_admits(arch, Fp8, 5120, 2560),
                Err("FP8 prefill tier is gfx1201-only")
            );
            assert_eq!(
                q8_0_weight_admits(arch, A4, 5120, 2560),
                Err("Q8_0 has no A4 route")
            );
        }
        // other arches: no route; F16 is always fine
        assert!(q8_0_weight_admits("gfx942", A8, 5120, 2560).is_err());
        assert!(q8_0_weight_admits("gfx942", F16, 5120, 2560).is_ok());
    }
}
