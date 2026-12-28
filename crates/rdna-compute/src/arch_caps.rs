// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Per-architecture capability defaults.
//!
//! Three-layer hierarchy:
//!   Atoms (`is_gfx*`)       — individual gfx-architecture codes
//!   Molecules (`is_rdna*`)  — architecture families composed of atoms
//!   Capabilities (`has_*`)  — hardware features composed of molecules/atoms
//!
//! Adding a new arch (e.g. gfx1300) requires:
//!   1. Add `is_gfx1300` atom
//!   2. Add it to any architecture molecules that cover it
//!   3. Capabilities propagate automatically

use crate::feature_flags::FeatureFlags;

/// Three-layer architecture descriptor computed once at `Gpu::init()` time.
pub struct ArchCaps {
    arch: String,

    // ── Atoms: per-gfx-code predicates ──────────────────────────────
    is_gfx906: bool,
    is_gfx908: bool,
    is_gfx1010: bool,
    is_gfx1011: bool,
    is_gfx1012: bool,
    is_gfx1030: bool,
    is_gfx1031: bool,
    is_gfx1032: bool,
    is_gfx1100: bool,
    is_gfx1101: bool,
    is_gfx1102: bool,
    is_gfx1103: bool,
    is_gfx1150: bool,
    is_gfx1151: bool,
    is_gfx1152: bool,
    is_gfx1200: bool,
    is_gfx1201: bool,
    is_gfx940: bool,
    is_gfx941: bool,
    is_gfx942: bool,

    // ── Molecules: architecture families composed from atoms ────────
    is_gcn5: bool,
    is_cdna1: bool,
    is_rdna1: bool,
    is_rdna1p1: bool,
    is_rdna2: bool,
    is_rdna3: bool,
    is_rdna3_dgpu: bool,
    is_rdna3p5: bool,
    is_rdna4: bool,
    is_cdna3: bool,

    // ── Capabilities: hardware features ─────────────────────────────
    has_wmma: bool,
    has_wmma_w32: bool,
    has_wmma_w32_gfx12: bool,
    has_iu4_wmma: bool,
    has_gfx11_plus_simt: bool,
    has_dot2_f32_f16: bool,
    has_mmq: bool,
    is_gcn5_wave64: bool,
    is_wave32: bool,
    is_wave64_native: bool,
    has_hfq3_sdot4: bool,
    has_hfq3_dp4a: bool,
    has_hfq3_mmq: bool,
    has_hfq4_mmq: bool,
    has_cdna3_lds_gemv: bool,

    // ── Env-overridable tuning parameters ─────────────────────────
    gemv_dp4a: bool,
    gemv_prefetch: bool,
    gemv_rows_default: u32,

    // ── Reference to FeatureFlags for env-var overrides ───────────
    flags: std::sync::Arc<FeatureFlags>,
}

// Process-wide GPU arch, recorded at `Gpu::init[_with_device]` so config-time
// policy that runs without a `Gpu` handle in hand (the `kv_slots` memory
// preflight) can still classify the deployment as unified-memory APU vs
// discrete GPU. First init wins: a mixed APU + dGPU process is not a
// supported topology, and re-inits (device swaps in harnesses) must not
// silently change which class the OOM guard applies to.
static PROCESS_GPU_ARCH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Record the arch this process initialized its primary GPU with. First call
/// wins; later calls are no-ops.
pub fn note_process_gpu_arch(arch: &str) {
    let _ = PROCESS_GPU_ARCH.set(arch.to_string());
}

/// The arch recorded at GPU init, if any GPU has been initialized.
pub fn process_gpu_arch() -> Option<&'static str> {
    PROCESS_GPU_ARCH.get().map(|s| s.as_str())
}

/// Qwen4-35B trunk decode copies, shared by placement, allocation and the
/// precompile inventory (which only has an architecture name, not a GPU).
/// This does not admit native MTP head copies on gfx1100.
pub fn qwen4_q8g_trunk_enabled(arch: &str) -> bool {
    matches!(arch, "gfx1151" | "gfx1201")
        || (arch == "gfx1100" && hipfire_config::developer_bool("HIPFIRE_QWEN4_GFX1100_Q8G", true))
}

/// Row-exact Q8 slot attention pair and ring write (HIPF-1793), shared by
/// the runtime admission and the precompile inventory (which only has an
/// architecture name, not a GPU). gfx1151 only; every other arch keeps the
/// singleton Q8 slot route.
pub fn q8_slot_rows_exact_enabled(arch: &str) -> bool {
    arch == "gfx1151"
}

/// Exact-gfx1151 identity for config-time defaults that run before an
/// `ArchCaps` exists: `FeatureFlags` is an input to `ArchCaps::new`, so
/// `feature_flags.rs` cannot ask an instance. The string match lives here,
/// the arch-capability owner, once; callers ask by name.
pub fn is_exact_gfx1151(arch: &str) -> bool {
    arch == "gfx1151"
}

impl ArchCaps {
    pub fn new(arch: &str, flags: std::sync::Arc<FeatureFlags>) -> Self {
        // Atoms
        let is_gfx906 = arch == "gfx906";
        let is_gfx908 = arch == "gfx908";
        let is_gfx1010 = arch == "gfx1010";
        let is_gfx1011 = arch == "gfx1011";
        let is_gfx1012 = arch == "gfx1012";
        let is_gfx1030 = arch == "gfx1030";
        let is_gfx1031 = arch == "gfx1031";
        let is_gfx1032 = arch == "gfx1032";
        let is_gfx1100 = arch == "gfx1100";
        let is_gfx1101 = arch == "gfx1101";
        let is_gfx1102 = arch == "gfx1102";
        let is_gfx1103 = arch == "gfx1103";
        let is_gfx1150 = arch == "gfx1150";
        let is_gfx1151 = arch == "gfx1151";
        let is_gfx1152 = arch == "gfx1152";
        let is_gfx1200 = arch == "gfx1200";
        let is_gfx1201 = arch == "gfx1201";
        let is_gfx940 = arch == "gfx940";
        let is_gfx941 = arch == "gfx941";
        let is_gfx942 = arch == "gfx942";

        // Architecture molecules
        let is_gcn5 = is_gfx906;
        let is_cdna1 = is_gfx908;
        let is_rdna1 = is_gfx1010;
        let is_rdna1p1 = is_gfx1011 || is_gfx1012;
        // gfx1033-1036 (RDNA2 APUs) share gfx1030's LLVM feature set
        // (FeatureISAVersion10_3_0); only gfx1036 is hardware-tested (HIPF-354).
        let is_rdna2 = is_gfx1030
            || is_gfx1031
            || is_gfx1032
            || matches!(arch, "gfx1033" | "gfx1034" | "gfx1035" | "gfx1036");
        let is_rdna3 = is_gfx1100
            || is_gfx1101
            || is_gfx1102
            || is_gfx1103
            || is_gfx1150
            || is_gfx1151
            || is_gfx1152;
        let is_rdna3_dgpu = is_gfx1100 || is_gfx1101 || is_gfx1102;
        let is_rdna3p5 = is_gfx1150 || is_gfx1151 || is_gfx1152;
        let is_rdna4 = is_gfx1200 || is_gfx1201;
        let is_cdna3 = is_gfx940 || is_gfx941 || is_gfx942;

        // Capabilities
        let has_wmma = is_rdna3 || is_rdna4;
        let has_wmma_w32 = is_rdna3;
        let has_wmma_w32_gfx12 = is_rdna4;
        let has_iu4_wmma = has_wmma_w32 || has_wmma_w32_gfx12;
        let has_gfx11_plus_simt = is_rdna3 || is_rdna4;
        let has_dot2_f32_f16 = is_rdna1p1 || is_rdna2 || is_rdna3 || is_rdna4;
        let has_mmq = is_gfx906 || is_rdna3;
        let is_gcn5_wave64 = is_gfx906 || (is_gfx908 && flags.gcn5_wave64_hybrid.unwrap_or(false));
        let is_wave32 = is_rdna1 || is_rdna1p1 || is_rdna2 || is_rdna3 || is_rdna4;
        let is_wave64_native = is_gfx906 || is_gfx908 || is_cdna3;
        let has_hfq3_sdot4 = is_rdna1p1 || is_rdna2;

        // Env-gated capabilities
        let has_hfq3_dp4a = flags.hfq3_dp4a.unwrap_or(false) && has_hfq3_sdot4;
        // Issue #300: production HFQ3/HFQ4 MMQ prefill is default-on for
        // the supported sdot4 gfx10 allowlist; env flags remain escape hatches.
        // ponytail: MMQ stays off by default on the newly admitted gfx1033-1036.
        // HFQ3 qkvza MMQ drops Y_alpha when beta_m+alpha_m <= 128 (HIPF-384);
        // HFQ4 MMQ passed only on one gfx1036 with sclk pinned, and that unit
        // corrupts LDS at auto DPM (HIPF-368). Re-admit once a second part passes at stock clocks.
        let mmq_default = !matches!(arch, "gfx1033" | "gfx1034" | "gfx1035" | "gfx1036");
        let has_hfq3_mmq = flags.hfq3_mmq.unwrap_or(mmq_default) && has_hfq3_sdot4;
        let has_hfq4_mmq = flags.hfq4_mmq_rdna2.unwrap_or(mmq_default) && has_hfq3_sdot4;
        let has_cdna3_lds_gemv = flags.gfx942_lds_gemv.unwrap_or(false);

        // Tuning parameters
        let gemv_dp4a = flags.gemv_dp4a.unwrap_or(is_gfx906);
        let gemv_prefetch = flags.gemv_prefetch.unwrap_or(is_gfx906);
        // gfx1033-1036 keep R=2: R=1 was tuned for gfx1030/1031's RDNA2 GEMV variants,
        // and gfx1036 runs the baseline narrow kernel 1.7-2.0x slower at R=1 (HIPF-370).
        let gemv_rows_default = flags.gemv_rows.unwrap_or_else(|| {
            if is_wave64_native
                || (is_rdna2 && !matches!(arch, "gfx1033" | "gfx1034" | "gfx1035" | "gfx1036"))
                || is_rdna3_dgpu
            {
                1
            } else {
                2
            }
        });

        Self {
            arch: arch.to_string(),
            is_gfx906,
            is_gfx908,
            is_gfx1010,
            is_gfx1011,
            is_gfx1012,
            is_gfx1030,
            is_gfx1031,
            is_gfx1032,
            is_gfx1100,
            is_gfx1101,
            is_gfx1102,
            is_gfx1103,
            is_gfx1150,
            is_gfx1151,
            is_gfx1152,
            is_gfx1200,
            is_gfx1201,
            is_gfx940,
            is_gfx941,
            is_gfx942,
            is_gcn5,
            is_cdna1,
            is_rdna1,
            is_rdna1p1,
            is_rdna2,
            is_rdna3,
            is_rdna3_dgpu,
            is_rdna3p5,
            is_rdna4,
            is_cdna3,
            has_wmma,
            has_wmma_w32,
            has_wmma_w32_gfx12,
            has_iu4_wmma,
            has_gfx11_plus_simt,
            has_dot2_f32_f16,
            has_mmq,
            is_gcn5_wave64,
            is_wave32,
            is_wave64_native,
            has_hfq3_sdot4,
            has_hfq3_dp4a,
            has_hfq3_mmq,
            has_hfq4_mmq,
            has_cdna3_lds_gemv,
            gemv_dp4a,
            gemv_prefetch,
            gemv_rows_default,
            flags,
        }
    }

    pub fn should_use_mmq(&self, batch_size: usize) -> bool {
        if !self.has_mmq {
            return false;
        }
        match self.flags.mmq_override {
            Some(false) => false,
            Some(true) => true,
            None => {
                // gfx906 hits MMQ at very small batches (its dp4a MMQ kernel
                // beats fp16 wave64 from B≥8). RDNA3+ has a higher fixed cost
                // for the WMMA-INT8 dispatch (Q8_1 quantize prelude + MMQ tile
                // setup) but still beats single-warp WMMA from B=128 up —
                // measured +118% prefill on qwen3.6-27b.mq4 / gfx1151 by
                // dropping the cutoff from 256 → 128, with byte-identical
                // greedy decode parity (2026-05-29). RDNA2 keeps 256 for now
                // (untested at lower cutoffs in this session).
                // ANTIBLEED split: the gfx11 MMQ cutoff is TUNING, not a
                // capability — it should track bandwidth/CU count, which differ
                // dGPU (wide GDDR6) vs iGPU (narrow LPDDR5). Split the branch by
                // bandwidth molecule. Both arms keep 128 for now
                // (behavior-preserving: gfx1100 + gfx1151 stay route-identical);
                // the per-arch divergence is tuned later by the re-sweep, not
                // here. is_rdna4 stays at 128 unchanged.
                let arch_min_batch: usize = if self.is_gfx906 {
                    8
                } else if self.is_rdna3_dgpu || self.is_rdna4 {
                    128
                } else if self.is_rdna3p5 || self.is_gfx1103 {
                    // Narrow-BW arm: iGPU (gfx1150/1151/1152) + the gfx1103
                    // Phoenix mobile APU orphan (in neither fine RDNA3 molecule,
                    // but narrow-BW like the iGPUs).
                    128
                } else {
                    256
                };
                let min_batch = self.flags.mmq_min_batch.unwrap_or(arch_min_batch);
                batch_size >= min_batch
            }
        }
    }

    // ── Atoms ─────────────────────────────────────────────────────
    pub fn is_gfx906(&self) -> bool {
        self.is_gfx906
    }
    pub fn is_gfx908(&self) -> bool {
        self.is_gfx908
    }
    pub fn is_gfx1010(&self) -> bool {
        self.is_gfx1010
    }
    pub fn is_gfx1011(&self) -> bool {
        self.is_gfx1011
    }
    pub fn is_gfx1012(&self) -> bool {
        self.is_gfx1012
    }
    pub fn is_gfx1030(&self) -> bool {
        self.is_gfx1030
    }
    pub fn is_gfx1031(&self) -> bool {
        self.is_gfx1031
    }
    pub fn is_gfx1032(&self) -> bool {
        self.is_gfx1032
    }
    pub fn is_gfx1100(&self) -> bool {
        self.is_gfx1100
    }
    pub fn is_gfx1101(&self) -> bool {
        self.is_gfx1101
    }
    pub fn is_gfx1102(&self) -> bool {
        self.is_gfx1102
    }
    pub fn is_gfx1103(&self) -> bool {
        self.is_gfx1103
    }
    pub fn is_gfx1150(&self) -> bool {
        self.is_gfx1150
    }
    pub fn is_gfx1151(&self) -> bool {
        self.is_gfx1151
    }
    pub fn is_gfx1152(&self) -> bool {
        self.is_gfx1152
    }
    pub fn is_gfx1200(&self) -> bool {
        self.is_gfx1200
    }
    pub fn is_gfx1201(&self) -> bool {
        self.is_gfx1201
    }
    pub fn is_gfx940(&self) -> bool {
        self.is_gfx940
    }
    pub fn is_gfx941(&self) -> bool {
        self.is_gfx941
    }
    pub fn is_gfx942(&self) -> bool {
        self.is_gfx942
    }

    // ── Molecules ─────────────────────────────────────────────────
    pub fn is_gcn5(&self) -> bool {
        self.is_gcn5
    }
    pub fn is_cdna1(&self) -> bool {
        self.is_cdna1
    }
    pub fn is_rdna1(&self) -> bool {
        self.is_rdna1
    }
    pub fn is_rdna1p1(&self) -> bool {
        self.is_rdna1p1
    }
    pub fn is_rdna2(&self) -> bool {
        self.is_rdna2
    }
    pub fn is_rdna3(&self) -> bool {
        self.is_rdna3
    }
    pub fn is_rdna3_dgpu(&self) -> bool {
        self.is_rdna3_dgpu
    }
    pub fn is_rdna3p5(&self) -> bool {
        self.is_rdna3p5
    }
    /// Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102) — 96-CU class dGPU at
    /// ~960 GB/s. Distinct from the RDNA3.5 APU for tuning purposes.
    pub fn is_rdna3_discrete(&self) -> bool {
        self.is_rdna3_dgpu
    }
    /// RDNA3.5 APU (gfx1150 / gfx1151 / gfx1152) — unified-memory APU with
    /// far fewer CUs. Shares `has_wmma_w32` with discrete RDNA3 but needs
    /// independent tuning (prefetch, LDS pressure, compile-time head_dim).
    pub fn is_rdna35_apu(&self) -> bool {
        self.is_rdna3p5
    }
    /// MQ4-Lloyd `_mb4` batch-fanout kernel admission. The MQ4-Lloyd mb4
    /// `*_mb4_for_arch` source selectors in `kernels.rs` ship a real kernel
    /// only for gfx1100/1101/1102 (RDNA3 dGPU) and gfx1151 (the Strix-Halo K4
    /// sibling); every other arch panics there. This predicate MUST stay in
    /// lock-step with that select-set so an admitted box never reaches the
    /// panic — gfx1150/1152/1103 are deliberately excluded (no mb4 source).
    /// It is a CAPABILITY gate (does the mb4 kernel exist for this chip), not a
    /// bandwidth/CU tuning knob, so it does NOT split dGPU-vs-iGPU.
    pub fn supports_mq4_lloyd_mb4(&self) -> bool {
        self.is_rdna3 && (self.is_gfx1100 || self.is_gfx1101 || self.is_gfx1102 || self.is_gfx1151)
    }
    /// MQ3-Lloyd / HFQ3 `_mb4` batch-fanout kernel admission. Distinct from
    /// `supports_mq4_lloyd_mb4`: the MQ3-Lloyd mb4 `*_mb4_for_arch` source
    /// selectors DO ship a gfx1150 source (gfx1100/1101/1102/1150/1151), so the
    /// admit-set is wider by exactly gfx1150. Only gfx1152 and the gfx1103 APU
    /// orphan lack an mb4 source. CAPABILITY gate (kernel existence), not a
    /// bandwidth tuning knob — kept as the exclusion form to mirror the select.
    pub fn supports_mq3_lloyd_mb4(&self) -> bool {
        self.is_rdna3 && !self.is_gfx1152 && !self.is_gfx1103
    }
    /// DeepSeek V4 F16 compressor-cache admission. The route is carried by two
    /// kernel sources — `deepseek4_compressor_cache_f16.hip` and
    /// `compressor_commit_staged_f16.hip`. Neither is arch-suffixed: the only
    /// generation-specific construct is the indexer score kernel's WMMA, whose
    /// fragment layout and D row mapping are selected in-source (gfx12 takes
    /// 8-wide fragments with D row `8*k_half + j`, gfx11 takes 16-wide with
    /// `2*j + k_half`).
    ///
    /// This predicate MUST stay in lock-step with those two `#if` arms. gfx11
    /// uses `has_wmma_w32` and the standard wave32 F16 WMMA intrinsic; gfx12
    /// uses `has_wmma_w32_gfx12` and its distinct intrinsic and fragment layout.
    /// CAPABILITY gate (can this chip run the kernels), not a capacity or
    /// bandwidth policy — whether F16 storage is *worth* selecting is decided
    /// by the loader, not here.
    pub fn supports_ds4_f16_compressor_cache(&self) -> bool {
        self.has_wmma_w32 || self.has_wmma_w32_gfx12
    }
    /// Wave32 integer-4 WMMA hardware: gfx11 (RDNA3 / 3.5) `v_wmma_i32_16x16x16_iu4`
    /// (K16) and gfx12 (RDNA4) `v_wmma_i32_16x16x32_iu4` (K32). Hardware only: it says
    /// nothing about which kernels, images or producers exist for a codec; those come from
    /// the kernel inventory and its admission (`crate::gemm::moe_sym_iu4_kernel`).
    pub fn has_iu4_wmma(&self) -> bool {
        self.has_iu4_wmma
    }
    /// DFlash S2 hidden-ring commit/scatter launch fusion: pure F32 copies with
    /// no WMMA, arithmetic, or arch builtins, measured byte-identical on exact
    /// gfx1100 and exact gfx1201 and admitted on exact gfx1151 as a pure
    /// byte-copy. Its only callers are `dflash_hidden_commit5_applicable` and
    /// `dflash_hidden_scatter5_try`; arithmetic fusions use
    /// [`Self::supports_dflash_f16_residual_fusions`], which stays exact
    /// gfx1100/gfx1201. Other arches keep the per-row copy loops.
    pub fn supports_dflash_hidden_scatter_fusion(&self) -> bool {
        self.is_gfx1100 || self.is_gfx1151 || self.is_gfx1201
    }
    /// DFlash S4 exact-F16 residual producers feeding the direct-F16 residual
    /// WMMA consumer (gfx11 tiers on gfx1100, the gfx12 base/ldsstage kernels
    /// on gfx1201). Exact gfx1100 and exact gfx1201 only.
    pub fn supports_dflash_f16_residual_fusions(&self) -> bool {
        self.is_gfx1100 || self.is_gfx1201
    }
    /// Few-row exact Q8_0 4-projection fused GEMV (`gemv_q8_0_fast_x4_r*`)
    /// sharing one unrotated `x` load across up to 4 projections (GDN
    /// `in_proj_{qkv,z,a,b}` and QSA `{q,k,v}_proj`). Exact gfx1100 and
    /// exact gfx1201 only.
    pub fn supports_q8_0_rows_exact_x4(&self) -> bool {
        self.is_gfx1100 || self.is_gfx1201
    }
    /// DFlash exact-F16 projection producer/consumer admission.
    ///
    /// The producer is wave32 portable. The consumers select distinct gfx11
    /// and gfx12 WMMA sources, so keep this on the hardware validated by the
    /// projection parity harness.
    pub fn supports_dflash_f16_projection_fusions(&self) -> bool {
        self.is_gfx1100 || self.is_gfx1201
    }
    /// DFlash GDN pre/tape fusion admission.
    pub fn supports_dflash_gdn_pre_fusions(&self) -> bool {
        self.is_gfx1100 || self.is_gfx1201
    }
    /// DFlash batched FA preparation and paired Q8 K/V-write admission.
    ///
    /// Both kernels use portable wave32 reductions and no generation-specific
    /// WMMA intrinsics. Keep admission limited to architectures covered by the
    /// end-to-end parity harness.
    pub fn supports_dflash_fa_batch_fusions(&self) -> bool {
        self.is_gfx1100 || self.is_gfx1201
    }
    pub fn is_rdna4(&self) -> bool {
        self.is_rdna4
    }
    pub fn is_cdna3(&self) -> bool {
        self.is_cdna3
    }

    // ── Capabilities ──────────────────────────────────────────────
    pub fn has_wmma(&self) -> bool {
        self.has_wmma
    }
    pub fn has_wmma_w32(&self) -> bool {
        self.has_wmma_w32
    }
    pub fn has_wmma_w32_gfx12(&self) -> bool {
        self.has_wmma_w32_gfx12
    }
    /// gfx11-generation wave32 SIMT ISA, shared by gfx12: DPP16 row shifts,
    /// `permlanex16`, and the gfx11+ buffer-resource descriptor (word3
    /// `0x31004000`).  Kernels that need only these (no WMMA) compile from one
    /// source for both generations behind `__GFX11__ || __GFX12__`.
    pub fn has_gfx11_plus_simt(&self) -> bool {
        self.has_gfx11_plus_simt
    }
    /// Qwen4 named QSA score/select/attention routes and the persistent
    /// batched GDN recurrence: every `has_gfx11_plus_simt` arch plus gfx942.
    /// These kernels are wave-agnostic LDS/reduction bodies; gfx942 (wave64,
    /// no gfx11 SIMT ISA, no WMMA) runs them. This is NOT a gfx11 ISA
    /// capability: the exact `mov_dpp8` selector, WMMA/chunked GDN, and every
    /// other `has_gfx11_plus_simt` caller stay RDNA-only. gfx940/gfx941 are
    /// not admitted.
    pub fn has_qwen4_parallel_qsa_gdn(&self) -> bool {
        self.has_gfx11_plus_simt || self.is_gfx942
    }
    /// Qwen4 q8 K/V split-K QSA decode with eight query heads per KV head
    /// (`qsa_decode_splitk_partial_q8_g8`, recordable): exact gfx1151 only (the
    /// F32-FMA body also runs on gfx1100 and passes the hardware oracle there, but gfx1100 is
    /// admitted only once an end-to-end win is measured), behind the typed key
    /// `developer.qwen4_qsa_splitk_q8_g8`.
    pub fn has_qwen4_qsa_splitk_q8_g8(&self) -> bool {
        self.is_gfx1151 && self.flags.qwen4_qsa_splitk_q8_g8
    }
    /// Qwen4 native-MTP GDN verify-row capture (the `row_states` capture
    /// recurrence `gated_delta_step_*_persistent256_capture_*` and the
    /// recurrence-only rollback `gated_delta_rollback_layers_*`): every
    /// `has_gfx11_plus_simt` arch plus exact gfx942. gfx942 runs the F32
    /// state only (its persistent body is pinned to the sequential kernel's
    /// arithmetic; the caller admits the stock-FP8 profile, whose numerical
    /// contract pins the F32 recurrent state). gfx940/gfx941 are not admitted.
    pub fn has_qwen4_gdn_row_capture(&self) -> bool {
        self.has_gfx11_plus_simt || self.is_gfx942
    }
    pub fn has_dot2_f32_f16(&self) -> bool {
        self.has_dot2_f32_f16
    }
    pub fn has_mmq(&self) -> bool {
        self.has_mmq
    }
    pub fn is_gcn5_wave64(&self) -> bool {
        self.is_gcn5_wave64
    }
    pub fn is_wave32(&self) -> bool {
        self.is_wave32
    }
    pub fn is_wave64_native(&self) -> bool {
        self.is_wave64_native
    }
    pub fn has_hfq3_sdot4(&self) -> bool {
        self.has_hfq3_sdot4
    }
    pub fn has_hfq3_dp4a(&self) -> bool {
        self.has_hfq3_dp4a
    }
    pub fn has_hfq3_mmq(&self) -> bool {
        self.has_hfq3_mmq
    }
    pub fn has_hfq4_mmq(&self) -> bool {
        self.has_hfq4_mmq
    }
    pub fn has_cdna3_lds_gemv(&self) -> bool {
        self.has_cdna3_lds_gemv
    }
    pub fn gemv_dp4a_enabled(&self) -> bool {
        self.gemv_dp4a
    }
    pub fn gemv_prefetch_enabled(&self) -> bool {
        self.gemv_prefetch
    }
    pub fn gemv_rows_default(&self) -> u32 {
        self.gemv_rows_default
    }
    pub fn arch(&self) -> &str {
        &self.arch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn default_flags() -> Arc<FeatureFlags> {
        Arc::new(FeatureFlags::for_test("gfx1100"))
    }

    fn make_caps(arch: &str) -> ArchCaps {
        ArchCaps::new(arch, default_flags())
    }

    // ── Atom tests ────────────────────────────────────────────────

    #[test]
    fn gfx_atoms_exclusive() {
        let all_gfxs = [
            "gfx906", "gfx908", "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032",
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
            "gfx1201", "gfx940", "gfx941", "gfx942",
        ];
        for &arch in &all_gfxs {
            let caps = make_caps(arch);
            // Exactly one gfx atom should be true
            let count = [
                caps.is_gfx906(),
                caps.is_gfx908(),
                caps.is_gfx1010(),
                caps.is_gfx1011(),
                caps.is_gfx1012(),
                caps.is_gfx1030(),
                caps.is_gfx1031(),
                caps.is_gfx1032(),
                caps.is_gfx1100(),
                caps.is_gfx1101(),
                caps.is_gfx1102(),
                caps.is_gfx1103(),
                caps.is_gfx1150(),
                caps.is_gfx1151(),
                caps.is_gfx1152(),
                caps.is_gfx1200(),
                caps.is_gfx1201(),
                caps.is_gfx940(),
                caps.is_gfx941(),
                caps.is_gfx942(),
            ]
            .iter()
            .filter(|&&v| v)
            .count();
            assert_eq!(
                count, 1,
                "expected exactly 1 atom true for {arch}, got {count}"
            );
        }
    }

    // ── RDNA3 tests ───────────────────────────────────────────────

    #[test]
    fn rdna3_dgpu_covers_dgpus() {
        let caps = make_caps("gfx1100");
        assert!(caps.is_rdna3());
        assert!(caps.is_rdna3_dgpu());
        assert!(!caps.is_rdna3p5());
    }

    #[test]
    fn gfx1151_is_rdna3_and_rdna3p5() {
        let caps = make_caps("gfx1151");
        assert!(caps.is_rdna3());
        assert!(!caps.is_rdna3_dgpu());
        assert!(caps.is_rdna3p5());
        assert!(caps.is_gfx1151());
        assert!(caps.has_wmma_w32());
        assert!(!caps.has_wmma_w32_gfx12());
        assert!(caps.supports_ds4_f16_compressor_cache());
    }

    #[test]
    fn gfx1150_is_rdna3_and_rdna3p5() {
        let caps = make_caps("gfx1150");
        assert!(caps.is_rdna3());
        assert!(!caps.is_rdna3_dgpu());
        assert!(caps.is_rdna3p5());
        assert!(caps.is_gfx1150());
    }

    #[test]
    fn gfx1152_is_rdna3_and_rdna3p5() {
        let caps = make_caps("gfx1152");
        assert!(caps.is_rdna3());
        assert!(!caps.is_rdna3_dgpu());
        assert!(caps.is_rdna3p5());
    }

    #[test]
    fn gfx1103_is_rdna3() {
        let caps = make_caps("gfx1103");
        assert!(caps.is_rdna3());
        assert!(!caps.is_rdna3_dgpu());
        assert!(!caps.is_rdna3p5());
    }

    // ── RDNA4 / CDNA3 / GCN5 tests ────────────────────────────────

    #[test]
    fn rdna4() {
        let caps = make_caps("gfx1200");
        assert!(caps.is_rdna4());
        assert!(caps.has_wmma_w32_gfx12());
        assert!(caps.has_wmma());
        assert!(!caps.has_wmma_w32());
        assert!(!caps.is_rdna3());
        assert!(caps.supports_ds4_f16_compressor_cache());
    }

    #[test]
    fn dflash_s2_s4_fusions_split_exact_arch_admission() {
        for arch in ["gfx1100", "gfx1201"] {
            let caps = make_caps(arch);
            assert!(caps.supports_dflash_hidden_scatter_fusion(), "{arch}");
            assert!(caps.supports_dflash_f16_residual_fusions(), "{arch}");
        }
        // gfx1151: pure-copy S2 hidden scatter only; f16 residual stays refused.
        let caps = make_caps("gfx1151");
        assert!(caps.supports_dflash_hidden_scatter_fusion());
        assert!(!caps.supports_dflash_f16_residual_fusions());
        for arch in [
            "gfx1030", "gfx1101", "gfx1150", "gfx1152", "gfx1200", "gfx942",
        ] {
            let caps = make_caps(arch);
            assert!(!caps.supports_dflash_hidden_scatter_fusion(), "{arch}");
            assert!(!caps.supports_dflash_f16_residual_fusions(), "{arch}");
        }
    }

    #[test]
    fn dflash_launch_fusions_cover_validated_fleet_only() {
        // S2 hidden scatter has its own split admission (gfx1151 pure copy),
        // pinned by `dflash_s2_s4_fusions_split_exact_arch_admission`.
        let gates: [(&str, fn(&ArchCaps) -> bool); 4] = [
            (
                "f16 projection",
                ArchCaps::supports_dflash_f16_projection_fusions,
            ),
            (
                "f16 residual",
                ArchCaps::supports_dflash_f16_residual_fusions,
            ),
            ("gdn pre", ArchCaps::supports_dflash_gdn_pre_fusions),
            ("fa batch", ArchCaps::supports_dflash_fa_batch_fusions),
        ];

        for (arch, expected) in [
            ("gfx1030", false),
            ("gfx1100", true),
            ("gfx1101", false),
            ("gfx1150", false),
            ("gfx1151", false),
            ("gfx1200", false),
            ("gfx1201", true),
            ("gfx942", false),
        ] {
            let caps = make_caps(arch);
            for (name, gate) in gates {
                assert_eq!(gate(&caps), expected, "{name}: {arch}");
            }
        }
    }

    #[test]
    fn cdna3_942() {
        let caps = make_caps("gfx942");
        assert!(caps.is_cdna3());
        assert!(caps.is_wave64_native());
        assert!(!caps.is_rdna3());
        assert!(!caps.has_wmma());
    }

    #[test]
    fn gcn5() {
        let caps = make_caps("gfx906");
        assert!(caps.is_gcn5());
        assert!(caps.is_gcn5_wave64());
        assert!(caps.is_wave64_native());
        assert!(caps.has_mmq());
        assert!(caps.is_gfx906());
    }

    #[test]
    fn rdna2() {
        let caps = make_caps("gfx1030");
        assert!(caps.is_rdna2());
        assert!(caps.has_dot2_f32_f16());
        assert!(!caps.has_wmma());
    }

    // ── Capability tests ──────────────────────────────────────────

    #[test]
    fn has_mmq_coverage() {
        assert!(make_caps("gfx906").has_mmq());
        assert!(make_caps("gfx1100").has_mmq());
        assert!(make_caps("gfx1150").has_mmq());
        assert!(!make_caps("gfx1030").has_mmq());
        assert!(!make_caps("gfx1200").has_mmq());
    }

    #[test]
    fn dot2_coverage() {
        for arch in &[
            "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201",
            "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx1011",
            "gfx1012",
        ] {
            assert!(
                make_caps(arch).has_dot2_f32_f16(),
                "dot2 missing for {arch}"
            );
        }
        assert!(!make_caps("gfx906").has_dot2_f32_f16());
        assert!(!make_caps("gfx1010").has_dot2_f32_f16());
    }

    #[test]
    fn hfq4_mmq_coverage_stays_on_sdot4_archs() {
        for arch in &["gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032"] {
            assert!(
                make_caps(arch).has_hfq4_mmq(),
                "hfq4 mmq missing for {arch}"
            );
        }
        // gfx1033-1036 default off: validated only with sclk pinned on one unit (HIPF-368).
        for arch in &[
            "gfx906", "gfx1010", "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx1100", "gfx1101",
            "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201",
        ] {
            assert!(
                !make_caps(arch).has_hfq4_mmq(),
                "hfq4 mmq should not compile on {arch}"
            );
        }
    }

    #[test]
    fn hfq3_mmq_on_gfx103x_dgpu_off_on_new_rdna2() {
        for arch in &["gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032"] {
            assert!(
                make_caps(arch).has_hfq3_mmq(),
                "hfq3 mmq missing for {arch}"
            );
        }
        // HIPF-384 on gfx1033-1036; gfx1010/gfx1151 lack sdot4.
        for arch in &[
            "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx1010", "gfx1151",
        ] {
            assert!(
                !make_caps(arch).has_hfq3_mmq(),
                "hfq3 mmq must stay off on {arch}"
            );
        }
    }

    #[test]
    fn wmma_convenience() {
        assert!(make_caps("gfx1100").has_wmma());
        assert!(make_caps("gfx1151").has_wmma());
        assert!(make_caps("gfx1200").has_wmma());
        assert!(!make_caps("gfx1030").has_wmma());
        assert!(!make_caps("gfx906").has_wmma());
    }

    #[test]
    fn is_wave32_detection() {
        assert!(make_caps("gfx1010").is_wave32());
        assert!(make_caps("gfx1030").is_wave32());
        assert!(make_caps("gfx1100").is_wave32());
        assert!(make_caps("gfx1200").is_wave32());
        assert!(!make_caps("gfx906").is_wave32());
        assert!(!make_caps("gfx908").is_wave32());
    }

    #[test]
    fn wave64_native() {
        assert!(make_caps("gfx906").is_wave64_native());
        assert!(make_caps("gfx908").is_wave64_native());
        assert!(make_caps("gfx942").is_wave64_native());
        assert!(!make_caps("gfx1100").is_wave64_native());
    }

    // ── ANTIBLEED divorce: mb4 admission must equal the kernel select-set ──

    #[test]
    fn mq4_lloyd_mb4_admits_only_select_set() {
        // MQ4-Lloyd mb4 source selectors ship gfx1100/1101/1102/1151 ONLY;
        // gfx1150/1152/1103 panic there → must be rejected by the predicate.
        for arch in &["gfx1100", "gfx1101", "gfx1102", "gfx1151"] {
            assert!(
                make_caps(arch).supports_mq4_lloyd_mb4(),
                "mq4-lloyd mb4 must admit {arch}"
            );
        }
        for arch in &[
            "gfx1150", "gfx1152", "gfx1103", "gfx1200", "gfx1201", "gfx906",
        ] {
            assert!(
                !make_caps(arch).supports_mq4_lloyd_mb4(),
                "mq4-lloyd mb4 must NOT admit {arch} (no kernel source → panic)"
            );
        }
    }

    #[test]
    fn mq3_lloyd_mb4_admits_only_select_set() {
        // MQ3-Lloyd mb4 source selectors ship gfx1100/1101/1102/1150/1151
        // (gfx1150 INCLUDED, unlike MQ4); gfx1152/1103 panic there.
        for arch in &["gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151"] {
            assert!(
                make_caps(arch).supports_mq3_lloyd_mb4(),
                "mq3-lloyd mb4 must admit {arch}"
            );
        }
        for arch in &["gfx1152", "gfx1103", "gfx1200", "gfx1201", "gfx906"] {
            assert!(
                !make_caps(arch).supports_mq3_lloyd_mb4(),
                "mq3-lloyd mb4 must NOT admit {arch}"
            );
        }
    }

    #[test]
    fn gfx11_plus_simt_covers_rdna3_and_rdna4_only() {
        for arch in &[
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
            "gfx1201",
        ] {
            assert!(make_caps(arch).has_gfx11_plus_simt(), "{arch}");
        }
        for arch in &["gfx1010", "gfx1030", "gfx906", "gfx908", "gfx942"] {
            assert!(!make_caps(arch).has_gfx11_plus_simt(), "{arch}");
        }
    }

    #[test]
    fn qwen4_parallel_qsa_gdn_adds_gfx942_to_gfx11_plus_simt_only() {
        for arch in &[
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
            "gfx1201", "gfx942",
        ] {
            assert!(make_caps(arch).has_qwen4_parallel_qsa_gdn(), "{arch}");
        }
        for arch in &["gfx1010", "gfx1030", "gfx906", "gfx908", "gfx940", "gfx941"] {
            assert!(!make_caps(arch).has_qwen4_parallel_qsa_gdn(), "{arch}");
        }
        // gfx942 gains only the parallel capability: the gfx11+ SIMT ISA
        // (which the exact `mov_dpp8` selector and every other
        // `has_gfx11_plus_simt` caller need) and WMMA stay RDNA-only.
        let gfx942 = make_caps("gfx942");
        assert!(!gfx942.has_gfx11_plus_simt());
        assert!(!gfx942.has_wmma_w32());
        assert!(!gfx942.has_wmma());
        for arch in &["gfx1151", "gfx1201"] {
            let caps = make_caps(arch);
            assert!(
                caps.has_gfx11_plus_simt() && caps.has_qwen4_parallel_qsa_gdn(),
                "{arch}"
            );
        }
    }

    #[test]
    fn qwen4_gdn_row_capture_is_gfx11_plus_and_exact_gfx942() {
        for arch in &[
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
            "gfx1201", "gfx942",
        ] {
            assert!(make_caps(arch).has_qwen4_gdn_row_capture(), "{arch}");
        }
        for arch in &[
            "gfx1010", "gfx1030", "gfx906", "gfx908", "gfx940", "gfx941", "",
        ] {
            assert!(!make_caps(arch).has_qwen4_gdn_row_capture(), "{arch:?}");
        }
    }

    #[test]
    fn iu4_wmma_is_the_gfx11_and_gfx12_wave32_hardware_capability() {
        for arch in &[
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
            "gfx1201",
        ] {
            let caps = make_caps(arch);
            assert!(caps.has_iu4_wmma(), "{arch}");
            assert_eq!(
                caps.has_iu4_wmma(),
                caps.has_wmma_w32() || caps.has_wmma_w32_gfx12(),
                "{arch}"
            );
        }
        for arch in &[
            "gfx906", "gfx908", "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032",
            "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx940", "gfx941", "gfx942", "",
        ] {
            assert!(!make_caps(arch).has_iu4_wmma(), "{arch:?}");
        }
    }

    #[test]
    fn mmq_cutoff_behavior_preserving_post_split() {
        // The dGPU/iGPU split keeps the gfx11 cutoff at 128 on BOTH arms, and
        // gfx1103 (orphan) stays at 128 too. gfx1100 + gfx1151 stay identical.
        // (rdna4 lacks has_mmq so it short-circuits to false — not tested here.)
        for arch in &["gfx1100", "gfx1151", "gfx1150", "gfx1152", "gfx1103"] {
            let caps = make_caps(arch);
            assert!(
                !caps.should_use_mmq(127),
                "{arch} should not use mmq below 128"
            );
            assert!(caps.should_use_mmq(128), "{arch} should use mmq at 128");
        }
    }

    /// Dropping `arch == "gfxN"` beside `is_gfxN()` (and `arch() == "gfxN"` for
    /// `is_gfxN()`) is behaviour-preserving only while every atom is exactly the
    /// string compare and `arch()` echoes the constructor string.
    #[test]
    fn atom_equals_arch_string_compare_for_every_arch() {
        let all = [
            "gfx906", "gfx908", "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032",
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
            "gfx1201", "gfx940", "gfx941", "gfx942", "gfx1036", "gfx000",
        ];
        for arch in all {
            let c = make_caps(arch);
            assert_eq!(c.arch(), arch);
            assert_eq!(c.is_gfx1100(), arch == "gfx1100", "{arch}");
            assert_eq!(c.is_gfx1151(), arch == "gfx1151", "{arch}");
            assert_eq!(c.is_gfx1201(), arch == "gfx1201", "{arch}");
        }
    }
}
