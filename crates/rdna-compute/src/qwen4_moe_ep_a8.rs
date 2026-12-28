// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! A8 (int8 per-128 activation, symmetric-IU4 weight) variant of the Qwen4 Flash-Next EP owner-routed
//! symmetric MoE prefill chain on exact gfx1201.
//!
//! The A4 chain ([`Gpu::qwen4_moe_rotate256_i4`] -> [`Gpu::gemm_qwen4_moe_gate_up_silu_iu4_sym`] ->
//! [`Gpu::qwen4_moe_rotate128_i4_gp`] -> [`Gpu::gemm_qwen4_moe_down_iu4_sym`]) quantizes both MoE
//! activations to `block_i4_128`; this module is the same chain with `block_i8_128` activations
//! (`d = RN(amax / 127)`, `q = clamp(rint(RN(x / d)), -127, 127)`) and signed-IU8 WMMA. Routing, grouping,
//! tile-id / sorted-slot contracts and the BF16 grouped outputs are those of the A4 launchers, so the
//! owner-routed combine reads the same bytes:
//!
//! * gate producer: [`Gpu::qwen4_moe_rotate256_i8`] = FWHT256 + A8 emit (`mq_rotate_x_i8_gfx12`, the
//!   `mq_rotate_x_i4.hip` body), sidecar `[K/128, rows]` in the shared int8 scratch.
//! * gate/up: [`Gpu::gemm_qwen4_moe_gate_up_silu_a8_sym`], `Y [grouped_rows, M/2]` BF16 bits of
//!   `rt(silu(rt(g)) * rt(u))`, padding slots +0, sentinel tiles untouched.
//! * down producer: [`Gpu::qwen4_moe_rotate128_i8`], grouped BF16 SwiGLU rows -> FWHT128 -> A8, flat-slot
//!   sidecar `[K/128, total_slots]`.
//! * down: [`Gpu::gemm_qwen4_moe_down_a8_sym`], `Y [grouped_rows, M]` BF16 bits of `rt(sum)`.
//!
//! Per output and ascending K128 epoch the GEMMs fold the exact int32 chain `C_h` as
//! `acc = fmaf(RN(f32(sc_h) * d_h), (float)C_h, acc)` from +0. Both weight layouts are served: the shipped
//! qt44 / qt53 groups and the F1 drop-zero planar `MQ4G256V2P` / `MQ4G128V2P` ([`Gpu::mq4_experts_planar`]).
//!
//! Developer env `HIPFIRE_QWEN4_MOE_EP_A8` (default on only for EP prefill forwards below 512 rows, `=0` off, `=1` on everywhere; exact gfx1201 only): when the chain runs,
//! [`Gpu::qwen4_moe_ep_a8_requested`] routes it through these kernels, any row count the chain serves.
//!
//! The same kernels also serve the Flash-Next EP2 decode / verify MoE of 9..=64 source rows on the trunk
//! shard's partial-FFN route (exact gfx1201): [`Gpu::qwen4_moe_gu_a8_applies`] is the launcher half of that
//! route's predicate, the dispatch stage predicate (`ep_a8_wide`, `qt44_qt53_prefill.rs`) the per-call half.
//! That route owner-masks its decode tiles ([`Gpu::qwen4_moe_gu_a8_masked`]).

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use crate::kernels;
use crate::scratch::Int8MmqPrepared;
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

/// Module of the gate/up and down GEMM entries.
pub const EP_A8_GEMM_MODULE: &str = "qwen4_moe_ep_a8_gfx12";
/// Module and entry of the down A8 producer.
pub const EP_A8_ROTATE128_MODULE: &str = "qwen4_moe_rotate128_i8_gfx12";
pub const EP_A8_ROTATE128_SYMBOL: &str = "qwen4_moe_rotate128_i8";
/// Module and entries of the gate/up GEMM with the rotate128 down producer folded into its epilogue
/// (glue fold sub-fold `c`, [`Gpu::gemm_qwen4_moe_gate_up_silu_a8_rot_sym`]).
pub const EP_A8_ROT_MODULE: &str = "qwen4_moe_ep_a8_rot_gfx12";
/// Module of the optimized small-M / verify A8 MoE entries (fused gate/up + rotate128 for both
/// non-planar QT44 and drop-zero planar, plus vectorized b128 down GEMM).
pub const EP_A8_OPT_MODULE: &str = "qwen4_moe_ep_a8_opt_gfx12";
/// Module of the 3.125 bpw symmetric planar W3 (`W3G256` / `W3G128`) A8 MoE WMMA entries.
pub const EP_A8_W3_MODULE: &str = "qwen4_moe_ep_a8_w3_gfx12";
/// Module of the 6.125 bpw symmetric planar W6 (`W6G256` / `W6G128`) A8 MoE WMMA entries.
pub const EP_A8_W6_MODULE: &str = "qwen4_moe_ep_a8_w6_gfx12";
/// Module of the 5.125 bpw symmetric planar W5 (`W5G256` / `W5G128`) A8 MoE WMMA entries.
pub const EP_A8_W5_MODULE: &str = "qwen4_moe_ep_a8_w5_gfx12";
/// Module of the 2.125 bpw symmetric planar W2 (`W2G256` / `W2G128`) A8 MoE WMMA entries.
pub const EP_A8_W2_MODULE: &str = "qwen4_moe_ep_a8_w2_gfx12";
/// Module of the 3.375 bpw non-uniform G=16 planar NL3 (`NL3G256` / `NL3G128`) A8 MoE WMMA entries.
pub const EP_A8_NL3_MODULE: &str = "qwen4_moe_ep_a8_nl3_gfx12";
/// Module of the 4.375 bpw non-uniform G=16 planar NL4 (`NL4G256` / `NL4G128`) A8 MoE WMMA entries.
pub const EP_A8_NL4_MODULE: &str = "qwen4_moe_ep_a8_nl4_gfx12";
/// Module of the 2.375 bpw non-uniform G=16 planar NL2 (`NL234` tag==2) A8 MoE WMMA entries.
pub const EP_A8_NL2_MODULE: &str = "qwen4_moe_ep_a8_nl2_gfx12";

/// Developer kill switch for the optimized fused gate/up + rotate128 + b128 down A8 route
/// (`=0` disables for A/B comparison against the legacy unfused A8 chain; default on).
pub const QWEN4_MOE_OPT_ROT_ENV: &str = "HIPFIRE_QWEN4_MOE_OPT_ROT";

static EP_A8_OPT_ROT_ENABLED: LazyLock<bool> = LazyLock::new(|| {
    hipfire_config::developer_var(QWEN4_MOE_OPT_ROT_ENV)
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
});

/// `block_i8_128` bytes (`float d; int s; signed char qs[128]`).
const BLOCK_I8_128_BYTES: usize = 136;
/// Gate/up rows per CTA: 4 waves x 16 gate rows (the up rows ride along).
const ROWS_PER_CTA: usize = 64;
/// Gate columns per CTA of the rotate-fold entries: one whole 128-wide rotate group (8 waves x 16 rows).
const ROT_COLS_PER_CTA: usize = 128;

/// Developer override of the tile-run width (`1` or `2`; unset or anything else: [`ep_a8_select_nt`]).
pub const QWEN4_MOE_EP_A8_NT_ENV: &str = "HIPFIRE_QWEN4_MOE_EP_A8_NT";

static EP_A8_NT: LazyLock<Option<usize>> = LazyLock::new(|| {
    hipfire_config::developer_var(QWEN4_MOE_EP_A8_NT_ENV)
        .ok()
        .and_then(|v| ep_a8_parse_nt(&v))
});

/// Pure parse of [`QWEN4_MOE_EP_A8_NT_ENV`]: a built width, else `None`.
fn ep_a8_parse_nt(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|nt| EP_A8_GATE_UP_NTS.contains(nt) && EP_A8_DOWN_NTS.contains(nt))
}

/// Tile-run widths built for gate/up (16-slot tiles per CTA).
pub const EP_A8_GATE_UP_NTS: [usize; 2] = [1, 2];
/// Tile-run widths built for down (`nt4` spills the VGPR file and is not built).
pub const EP_A8_DOWN_NTS: [usize; 2] = [1, 2];

/// Symbol of the gate/up entry (`planar`: F1 drop-zero planar experts).
pub fn ep_a8_gate_up_symbol(planar: bool, nt: usize) -> Option<&'static str> {
    Some(match (planar, nt) {
        (false, 1) => "qwen4_moe_ep_a8_gate_up_nt1",
        (false, 2) => "qwen4_moe_ep_a8_gate_up_nt2",
        (true, 1) => "qwen4_moe_ep_a8_gate_up_planar_nt1",
        (true, 2) => "qwen4_moe_ep_a8_gate_up_planar_nt2",
        _ => return None,
    })
}

/// Symbol of the down entry (`planar`: F1 drop-zero planar experts).
pub fn ep_a8_down_symbol(planar: bool, nt: usize) -> Option<&'static str> {
    Some(match (planar, nt) {
        (false, 1) => "qwen4_moe_ep_a8_down_nt1",
        (false, 2) => "qwen4_moe_ep_a8_down_nt2",
        (true, 1) => "qwen4_moe_ep_a8_down_planar_nt1",
        (true, 2) => "qwen4_moe_ep_a8_down_planar_nt2",
        _ => return None,
    })
}

/// Symbol of the gate/up entry with the rotate128 epilogue (planar experts only: the served route).
pub fn ep_a8_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_gate_up_rot_planar_nt1",
        2 => "qwen4_moe_ep_a8_gate_up_rot_planar_nt2",
        _ => return None,
    })
}

/// Symbol of the optimized fused gate/up + rotate128 entry (both non-planar QT44 and planar).
pub fn ep_a8_opt_gate_up_rot_symbol(planar: bool, nt: usize) -> Option<&'static str> {
    Some(match (planar, nt) {
        (false, 1) => "qwen4_moe_ep_a8_opt_gate_up_rot_nt1",
        (false, 2) => "qwen4_moe_ep_a8_opt_gate_up_rot_nt2",
        (true, 1) => "qwen4_moe_ep_a8_opt_gate_up_rot_planar_nt1",
        (true, 2) => "qwen4_moe_ep_a8_opt_gate_up_rot_planar_nt2",
        _ => return None,
    })
}

/// Symbol of the optimized vectorized b128 down entry (both non-planar QT53 and planar).
pub fn ep_a8_opt_down_symbol(planar: bool, nt: usize) -> Option<&'static str> {
    Some(match (planar, nt) {
        (false, 1) => "qwen4_moe_ep_a8_opt_down_nt1",
        (false, 2) => "qwen4_moe_ep_a8_opt_down_nt2",
        (true, 1) => "qwen4_moe_ep_a8_opt_down_planar_nt1",
        (true, 2) => "qwen4_moe_ep_a8_opt_down_planar_nt2",
        _ => return None,
    })
}

/// Symbol of the W3 planar fused gate/up + rotate128 entry.
pub fn ep_a8_w3_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w3_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_w3_gate_up_rot_nt2",
        _ => return None,
    })
}

/// Symbol of the W3 planar unfused gate/up entry.
pub fn ep_a8_w3_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w3_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_w3_gate_up_nt2",
        _ => return None,
    })
}

/// Symbol of the W3 planar down entry.
pub fn ep_a8_w3_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w3_down_nt1",
        2 => "qwen4_moe_ep_a8_w3_down_nt2",
        _ => return None,
    })
}

/// Symbol of the W6 planar fused gate/up + rotate128 entry.
pub fn ep_a8_w6_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w6_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_w6_gate_up_rot_nt2",
        _ => return None,
    })
}

/// Symbol of the W6 planar unfused gate/up entry.
pub fn ep_a8_w6_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w6_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_w6_gate_up_nt2",
        _ => return None,
    })
}

/// Symbol of the W6 planar down entry.
pub fn ep_a8_w6_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w6_down_nt1",
        2 => "qwen4_moe_ep_a8_w6_down_nt2",
        _ => return None,
    })
}

/// Symbol of the W5 planar fused gate/up + rotate128 entry.
pub fn ep_a8_w5_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w5_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_w5_gate_up_rot_nt2",
        _ => return None,
    })
}

/// Symbol of the W5 planar unfused gate/up entry.
pub fn ep_a8_w5_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w5_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_w5_gate_up_nt2",
        _ => return None,
    })
}

/// Symbol of the W5 planar down entry.
pub fn ep_a8_w5_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w5_down_nt1",
        2 => "qwen4_moe_ep_a8_w5_down_nt2",
        _ => return None,
    })
}

/// Symbol of the W2 planar fused gate/up + rotate128 entry.
pub fn ep_a8_w2_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w2_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_w2_gate_up_rot_nt2",
        _ => return None,
    })
}

/// Symbol of the W2 planar unfused gate/up entry.
pub fn ep_a8_w2_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w2_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_w2_gate_up_nt2",
        _ => return None,
    })
}

/// Symbol of the W2 planar down entry.
pub fn ep_a8_w2_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_w2_down_nt1",
        2 => "qwen4_moe_ep_a8_w2_down_nt2",
        _ => return None,
    })
}

/// Symbol of the NL3 planar fused gate/up + rotate128 entry.
pub fn ep_a8_nl3_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl3_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_nl3_gate_up_rot_nt2",
        _ => return None,
    })
}

/// Symbol of the NL3 planar unfused gate/up entry.
pub fn ep_a8_nl3_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl3_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_nl3_gate_up_nt2",
        _ => return None,
    })
}

/// Symbol of the NL3 planar down entry.
pub fn ep_a8_nl3_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl3_down_nt1",
        2 => "qwen4_moe_ep_a8_nl3_down_nt2",
        _ => return None,
    })
}

/// Symbol of the NL4 planar fused gate/up + rotate128 entry.
pub fn ep_a8_nl4_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl4_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_nl4_gate_up_rot_nt2",
        _ => return None,
    })
}

/// Symbol of the NL4 planar unfused gate/up entry.
pub fn ep_a8_nl4_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl4_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_nl4_gate_up_nt2",
        _ => return None,
    })
}

/// Symbols of the NL34 mixed cold (bit-0 == 0, NL3) and hot (bit-0 == 1, NL4) entries.
pub fn ep_a8_nl34_cold_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl34_cold_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_nl34_cold_gate_up_rot_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl34_hot_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl34_hot_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_nl34_hot_gate_up_rot_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl34_cold_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl34_cold_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_nl34_cold_gate_up_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl34_hot_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl34_hot_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_nl34_hot_gate_up_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl34_cold_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl34_cold_down_nt1",
        2 => "qwen4_moe_ep_a8_nl34_cold_down_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl34_hot_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl34_hot_down_nt1",
        2 => "qwen4_moe_ep_a8_nl34_hot_down_nt2",
        _ => return None,
    })
}
/// Symbols of the NL234 cold-NL2 pass (bits [1:0] == 2, 2.375 bpw NL2).
pub fn ep_a8_nl234_nl2_gate_up_rot_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl234_nl2_gate_up_rot_nt1",
        2 => "qwen4_moe_ep_a8_nl234_nl2_gate_up_rot_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl234_nl2_gate_up_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl234_nl2_gate_up_nt1",
        2 => "qwen4_moe_ep_a8_nl234_nl2_gate_up_nt2",
        _ => return None,
    })
}
pub fn ep_a8_nl234_nl2_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl234_nl2_down_nt1",
        2 => "qwen4_moe_ep_a8_nl234_nl2_down_nt2",
        _ => return None,
    })
}

/// Symbol of the NL4 planar down entry.
pub fn ep_a8_nl4_down_symbol(nt: usize) -> Option<&'static str> {
    Some(match nt {
        1 => "qwen4_moe_ep_a8_nl4_down_nt1",
        2 => "qwen4_moe_ep_a8_nl4_down_nt2",
        _ => return None,
    })
}

/// Tile-run width of a launch of `grouped_rows` grouped rows: one 16-slot tile per CTA below two tiles'
/// worth of work, two tiles per CTA (the weight stream is read once per pair) from there.
pub fn ep_a8_select_nt(_down: bool, grouped_rows: usize) -> usize {
    if grouped_rows >= 32 {
        2
    } else {
        1
    }
}

/// `k` the down sidecar is reserved with: the shared int8 scratch reserves whole K256 multiples, the down
/// width (`k % 128 == 0`) rounds up (the sidecar uses `k / 128` of the `k_reserved / 128` epochs).
pub fn ep_a8_down_reserve_k(k: usize) -> usize {
    k.next_multiple_of(256)
}

/// Pure launch-shape admission of the gate/up GEMM: `m` splits into gate and up halves of whole 64-row
/// CTAs, `k % 256 == 0` (qt44 groups of 256), whole 16-slot tiles.
pub fn ep_a8_gate_up_shape_ok(m: usize, k: usize, grouped_rows: usize, x_row_div: usize) -> bool {
    m != 0
        && m % (2 * ROWS_PER_CTA) == 0
        && k != 0
        && k % 256 == 0
        && grouped_rows != 0
        && grouped_rows % 16 == 0
        && x_row_div != 0
}

/// Pure launch-shape admission of the gate/up GEMM with the rotate128 epilogue: [`ep_a8_gate_up_shape_ok`]
/// plus `m / 2` a whole number of 128-wide rotate groups; the fused down producer needs `down_k == m / 2`.
pub fn ep_a8_gate_up_rot_shape_ok(
    m: usize,
    k: usize,
    down_k: usize,
    grouped_rows: usize,
    x_row_div: usize,
) -> bool {
    ep_a8_gate_up_shape_ok(m, k, grouped_rows, x_row_div)
        && m % 2 == 0
        && (m / 2) % ROT_COLS_PER_CTA == 0
        && down_k == m / 2
}

/// Pure launch-shape admission of the down GEMM: `m % 64 == 0`, `k % 128 == 0` (one K128 epoch per
/// qt53 group), whole 16-slot tiles.
pub fn ep_a8_down_shape_ok(m: usize, k: usize, grouped_rows: usize, x_row_div: usize) -> bool {
    m != 0
        && m % ROWS_PER_CTA == 0
        && k != 0
        && k % 128 == 0
        && grouped_rows != 0
        && grouped_rows % 16 == 0
        && x_row_div != 0
}

/// Pure form of [`Gpu::qwen4_moe_ep_a8_requested`].
fn ep_a8_requested(arch: &str, flag: Option<bool>, ep_scope: bool) -> bool {
    arch == "gfx1201" && flag.unwrap_or(ep_scope)
}

/// Pure form of [`Gpu::qwen4_moe_gu_a8_applies`]: exact gfx1201, an eager launch (no graph capture, no
/// replay record), outside the lane row-exact scope, and `rows` source rows in the g32 verify window.
fn gu_a8_applies(arch: &str, rows: usize, eager: bool, row_exact_scope: bool) -> bool {
    gu_a8_enabled(arch) && eager && !row_exact_scope && Gpu::moe_wide_verify_rows(rows)
}

/// The arch half of [`gu_a8_applies`]: exact gfx1201. Also the load-time condition of the int8 scratch
/// reservation ([`Gpu::reserve_qwen4_moe_ep_a8`]) and of the owner-masked tiles.
fn gu_a8_enabled(arch: &str) -> bool {
    arch == "gfx1201"
}

/// `(k, n)` int8-scratch reservations of a chain of up to `max_rows` tokens: the gate sidecar and the down
/// sidecar ([`ep_a8_down_reserve_k`] rounding), `n` saturating at `usize::MAX`.
pub fn ep_a8_reserve_shapes(
    max_rows: usize,
    k_top: usize,
    hidden: usize,
    intermediate: usize,
) -> [(usize, usize); 2] {
    [
        (hidden, max_rows),
        (
            ep_a8_down_reserve_k(intermediate),
            max_rows.saturating_mul(k_top),
        ),
    ]
}

/// `[gate/up, down]` entries a chain of `grouped_rows` grouped rows launches (the developer tile-run width
/// override included), so a log names exactly what runs; `None` for an unbuilt width.
pub fn ep_a8_chain_symbols(planar: bool, grouped_rows: usize) -> Option<[&'static str; 2]> {
    let width = |down| (*EP_A8_NT).unwrap_or_else(|| ep_a8_select_nt(down, grouped_rows));
    Some([
        ep_a8_gate_up_symbol(planar, width(false))?,
        ep_a8_down_symbol(planar, width(true))?,
    ])
}

/// Whether the Qwen4 generic-route A8 routed-expert prefill is on when `kernel.qwen4_moe_ep_a8`
/// (`HIPFIRE_QWEN4_MOE_EP_A8`) is unset. The key is the one switch of every A8 MoE chain: the Flash-Next
/// EP chain reads its own `auto`, the generic route (a QT44/QT53 geometry the sealed Flash-Next kernels do
/// not serve, Qwen4-35B-A3B) reads this default; `false` kills it, `true` forces it on.
pub const QWEN4_GENERIC_MOE_A8_DEFAULT: bool = true;

/// Pure form of [`Gpu::qwen4_generic_moe_a8_requested`]: exact gfx1201, the combine's slot-op object
/// present, the expert IU4 route not explicitly killed (`HIPFIRE_MOE_SYM_IU4=0` / `HIPFIRE_IU4_PREFILL=0`
/// keeps the F32 expert route whatever the A8 key says), and the key (`None`: [`QWEN4_GENERIC_MOE_A8_DEFAULT`]).
fn generic_a8_requested(
    arch: &str,
    flag: Option<bool>,
    iu4_killed: bool,
    slot_ops_available: bool,
) -> bool {
    gu_a8_enabled(arch)
        && slot_ops_available
        && !iu4_killed
        && flag.unwrap_or(QWEN4_GENERIC_MOE_A8_DEFAULT)
}

/// Bytes the shared int8 sidecar must hold for one A8 chain of `rows` tokens: the larger of the gate and the
/// down reservation ([`ep_a8_reserve_shapes`]); `None` on overflow.
pub fn ep_a8_scratch_bytes(
    rows: usize,
    k_top: usize,
    hidden: usize,
    intermediate: usize,
) -> Option<usize> {
    let [(gk, gn), (dk, dn)] = ep_a8_reserve_shapes(rows, k_top, hidden, intermediate);
    let bytes = |k: usize, n: usize| {
        k.div_ceil(128)
            .checked_mul(n)?
            .checked_mul(BLOCK_I8_128_BYTES)
    };
    Some(bytes(gk, gn)?.max(bytes(dk, dn)?))
}

/// Pure form of [`Gpu::qwen4_moe_a8_scratch_ready`]: the sidecar exists and holds `rows` tokens of both
/// producers, so no producer grows it (and invalidates a capture) inside the chain.
pub fn ep_a8_scratch_ready(
    usable_bytes: Option<usize>,
    rows: usize,
    k_top: usize,
    hidden: usize,
    intermediate: usize,
) -> bool {
    match (
        usable_bytes,
        ep_a8_scratch_bytes(rows, k_top, hidden, intermediate),
    ) {
        (Some(have), Some(need)) => have >= need,
        _ => false,
    }
}

impl Gpu {
    /// Whether the generic-route (non-Flash-Next geometry) routed-expert prefill runs the A8 chain
    /// ([`ep_a8_gate_up_shape_ok`] / [`ep_a8_down_shape_ok`] kernels over the shipped qt44/qt53 groups):
    /// [`generic_a8_requested`] over this device's key, IU4 kill and slot-op object. The per-layer verdict
    /// (symmetric headers verified, geometry, no slab / FP8) is the arch crate's binding; the per-call
    /// verdict (Path 2, eager launch, resident experts, scratch) is the dispatch decision's.
    pub fn qwen4_generic_moe_a8_requested(&self) -> bool {
        generic_a8_requested(
            &self.arch,
            self.flags.qwen4_moe_ep_a8,
            self.moe_sym_iu4_disabled(),
            self.moe_slot_ops_available(),
        )
    }

    /// Whether the shared int8 sidecar already covers an A8 chain of `rows` tokens (min of the tracked
    /// reservation and the live buffer, like the A4 sidecars' preflight): the chain never grows scratch.
    pub fn qwen4_moe_a8_scratch_ready(
        &self,
        rows: usize,
        k_top: usize,
        hidden: usize,
        intermediate: usize,
    ) -> bool {
        let usable = self
            .scratch
            .int8_mmq_x_scratch
            .as_ref()
            .map(|buf| buf.size().min(self.scratch.int8_mmq_x_scratch_bytes));
        ep_a8_scratch_ready(usable, rows, k_top, hidden, intermediate)
    }

    /// Whether the dedicated down int8 sidecar (`int8_mmq_down_x_scratch`) is already reserved to
    /// hold `total_slots` flat slots of width `intermediate`, so the fused gate/up + rotate128
    /// epilogue never grows or relocates the buffer (safe during both eager runs and Redline
    /// recording).
    pub fn qwen4_moe_a8_down_scratch_ready(&self, total_slots: usize, intermediate: usize) -> bool {
        if intermediate == 0 || intermediate % 128 != 0 || total_slots == 0 {
            return false;
        }
        let Some(need) = (intermediate / 128)
            .checked_mul(total_slots)
            .and_then(|blocks| blocks.checked_mul(BLOCK_I8_128_BYTES))
        else {
            return false;
        };
        let usable = self
            .scratch
            .int8_mmq_down_x_scratch
            .as_ref()
            .map(|buf| buf.size().min(self.scratch.int8_mmq_down_x_scratch_bytes));
        usable.is_some_and(|have| have >= need)
    }
}

fn err(what: &str) -> HipError {
    HipError::new(0, what)
}

fn first_launch_receipt(stage: usize, line: impl FnOnce() -> String) {
    static SEEN: [AtomicBool; 5] = [
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
    ];
    if !SEEN[stage].swap(true, Ordering::Relaxed) {
        eprintln!("[INFO] qwen4 moe EP A8: first launch {}", line());
    }
}

impl Gpu {
    /// Whether the Flash-Next EP2 decode / verify MoE of `rows` source rows runs the int8 gate/up + down
    /// chain instead of the g32 + PM A8 down chain (exact gfx1201; `rows` in
    /// 9..=[`crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS`], the g32 window; eager only, like
    /// [`Gpu::qwen4_moe_ep_a8_requested`]: the EP row gather and the A8 chain's int8 scratch cannot be
    /// captured or recorded); refused inside the lane row-exact scope ([`Gpu::lane_row_exact_scope`]). The
    /// per-call conditions (grouped path, symmetric experts, geometry, no row gather) are the dispatch stage
    /// predicate's.
    pub fn qwen4_moe_gu_a8_applies(&self, rows: usize) -> bool {
        gu_a8_applies(
            &self.arch,
            rows,
            !self.graphs.capture_mode && !self.replay.is_recording(),
            self.lane_row_exact_scope,
        )
    }

    /// Whether the wide-verify int8 chain owner-masks its decode tiles (both A8 GEMMs skip the experts another
    /// rank owns, the combine reads only owned rows): exact gfx1201, the arch half of
    /// [`Self::qwen4_moe_gu_a8_applies`]. Also the load-time condition of the EP attach's owner table.
    pub fn qwen4_moe_gu_a8_masked(&self) -> bool {
        gu_a8_enabled(&self.arch)
    }

    /// One stderr line, once per process, the first time the wide-verify int8 chain launches:
    /// served logs prove the route ran. Per-stage entries are the `[INFO] qwen4 moe EP A8: first launch`
    /// lines and, under `HIPFIRE_CB_PHASES=1`, the `[moe-entry]` receipts of the A8 GEMMs.
    pub fn qwen4_moe_gu_a8_receipt(&self, rows: usize, grouped_rows: usize, masked: bool) {
        static SEEN: AtomicBool = AtomicBool::new(false);
        if !SEEN.swap(true, Ordering::Relaxed) {
            let tiles = if masked { "owner-masked" } else { "unmasked" };
            eprintln!(
                "[INFO] qwen4 moe GU A8: first wide-verify launch rows={rows} grouped_rows={grouped_rows} \
                 (int8 per-128 gate/up + down, {tiles} tiles, BF16 grouped combine)"
            );
        }
    }
}

impl Gpu {
    /// Whether the EP owner-routed symmetric MoE prefill chain runs its A8 kernels: exact gfx1201,
    /// eager (never while a graph is captured or a replay recorded, where a lazy int8-scratch growth
    /// would invalidate the capture and the A4 chain's pre-reserved scratch is the one in force),
    /// and `HIPFIRE_QWEN4_MOE_EP_A8` / `kernel.qwen4_moe_ep_a8` (`FeatureFlags::qwen4_moe_ep_a8`,
    /// tri-state). Unset (`auto`): on only inside an expert-parallel prefill forward BELOW the
    /// owner-routed floor ([`Gpu::qwen4_ep_a8_scope`]: the sub-512-row prompts on the lowered-floor
    /// tile route, where it is quality-neutral vs the exact route); every >= 512-row forward and
    /// the single-card chain keep A4 (A8 measured +4.4% pp4096 prefill time there with no
    /// measurable KLD gain). Exact `1`: on in every forward the chain serves; exact `0`: the kill
    /// switch (the A4 chain everywhere).
    pub fn qwen4_moe_ep_a8_requested(&self) -> bool {
        ep_a8_requested(
            &self.arch,
            self.flags.qwen4_moe_ep_a8,
            self.qwen4_ep_a8_scope,
        ) && !self.graphs.capture_mode
            && !self.replay.is_recording()
    }

    fn qwen4_moe_ep_a8_require(&self, what: &str) -> HipResult<()> {
        if self.arch != "gfx1201" {
            return Err(err(&format!(
                "{what}: the EP A8 chain is exact-gfx1201 only"
            )));
        }
        Ok(())
    }

    /// Grow the shared int8 scratch for A8 chains of up to `max_rows` tokens (`k_top` routed slots each) before
    /// any graph capture, alongside [`Gpu::reserve_qwen4_moe_sym`]'s A4 scratch: the gate sidecar `[hidden / 128,
    /// max_rows]` and the down sidecar `[intermediate / 128, slots]` (the larger one wins). A no-op unless the
    /// switch is on for this device ([`Gpu::qwen4_moe_ep_a8_requested`]'s flag and arch, capture state aside).
    pub fn reserve_qwen4_moe_ep_a8(
        &mut self,
        max_rows: usize,
        k_top: usize,
        hidden: usize,
        intermediate: usize,
    ) -> HipResult<()> {
        // Load-time (no forward scope yet): the caller is the EP load, so the unset flag counts as on.
        // The wide-verify chain reads the same scratch, so it reserves it even when the prefill switch is off.
        if !ep_a8_requested(&self.arch, self.flags.qwen4_moe_ep_a8, true)
            && !gu_a8_enabled(&self.arch)
        {
            return Ok(());
        }
        // The wide-verify window never exceeds the chunk cap, but a smaller `max_rows` must still
        // cover it when the wide-verify chain is on: no lazy growth inside a decode step.
        let max_rows = if gu_a8_enabled(&self.arch) {
            max_rows.max(crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS)
        } else {
            max_rows
        };
        for (k, n) in ep_a8_reserve_shapes(max_rows, k_top, hidden, intermediate) {
            self.reserve_int8_mmq(k, n)?;
        }
        // X8c: the rotate-fold gate/up launch (glue fold sub-fold `c`, wide-verify rows
        // only) writes its down sidecar to a dedicated buffer: reserve it for the largest wide-verify
        // chain now, so no decode step grows it.
        if gu_a8_enabled(&self.arch) && intermediate % 128 == 0 {
            self.reserve_int8_mmq_down(
                intermediate,
                crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS.saturating_mul(k_top),
            )?;
        }
        // Everything the chain would otherwise compile, load or upload on first use (module
        // builds, the FWHT sign tables) happens here, never inside a Redline recording window.
        self.prewarm_qwen4_moe_ep_a8()
    }

    /// Load every kernel entry of the A8 chain (both producers and the eight GEMM entries, planar
    /// or not) and the FWHT sign tables of both producers, so a first launch inside a recording
    /// window compiles nothing, allocates nothing and records no upload. Exact gfx1201 only.
    pub fn prewarm_qwen4_moe_ep_a8(&mut self) -> HipResult<()> {
        if !self.arch_caps.is_gfx1201() {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_mq_signs()?;
        self.ensure_mq_signs_128()?;
        self.ensure_kernel(
            "mq_rotate_x_i8_gfx12",
            kernels::MQ_ROTATE_X_I8_GFX12_SRC,
            "mq_rotate_x_i8_gfx12",
        )?;
        self.ensure_kernel(
            EP_A8_ROTATE128_MODULE,
            kernels::QWEN4_MOE_ROTATE128_I8_SRC,
            EP_A8_ROTATE128_SYMBOL,
        )?;
        for planar in [false, true] {
            for nt in EP_A8_GATE_UP_NTS {
                let func = ep_a8_gate_up_symbol(planar, nt)
                    .ok_or_else(|| err("prewarm: unbuilt gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_GEMM_MODULE, kernels::QWEN4_MOE_EP_A8_SRC, func)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let func = ep_a8_down_symbol(planar, nt)
                    .ok_or_else(|| err("prewarm: unbuilt down tile-run width"))?;
                self.ensure_kernel(EP_A8_GEMM_MODULE, kernels::QWEN4_MOE_EP_A8_SRC, func)?;
            }
            for nt in EP_A8_GATE_UP_NTS {
                let func = ep_a8_opt_gate_up_rot_symbol(planar, nt)
                    .ok_or_else(|| err("prewarm: unbuilt opt gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_OPT_MODULE, kernels::QWEN4_MOE_EP_A8_OPT_SRC, func)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let func = ep_a8_opt_down_symbol(planar, nt)
                    .ok_or_else(|| err("prewarm: unbuilt opt down tile-run width"))?;
                self.ensure_kernel(EP_A8_OPT_MODULE, kernels::QWEN4_MOE_EP_A8_OPT_SRC, func)?;
            }
        }
        let has_layout = |l| self.expert_layout == l || self.down_expert_layout == l;
        self.prewarm_qwen4_moe_non_mq4_experts(
            has_layout(crate::Qwen4ExpertLayout::W3),
            has_layout(crate::Qwen4ExpertLayout::W5),
            has_layout(crate::Qwen4ExpertLayout::W6),
            has_layout(crate::Qwen4ExpertLayout::W2),
            has_layout(crate::Qwen4ExpertLayout::Nl3),
            has_layout(crate::Qwen4ExpertLayout::Nl4),
        )?;
        self.prewarm_moe_down_combine()
    }

    /// Prewarm non-MQ4 routed-expert A8 WMMA and K8 GEMV modules (`W3`/`W5`/`W6`/`W2`/`NL3`/`NL4`) from
    /// the layer dtypes actually present in the model (including hybrid/asymmetric loads where
    /// uniform device flags are false). Exact gfx1201 only.
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_qwen4_moe_non_mq4_experts(
        &mut self,
        w3: bool,
        w5: bool,
        w6: bool,
        w2: bool,
        nl3: bool,
        nl4: bool,
    ) -> HipResult<()> {
        if !self.arch_caps.is_gfx1201() || (!w3 && !w5 && !w6 && !w2 && !nl3 && !nl4) {
            return Ok(());
        }
        self.bind_thread()?;
        if w3 {
            for nt in EP_A8_GATE_UP_NTS {
                let f_rot = ep_a8_w3_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w3 gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_W3_MODULE, kernels::QWEN4_MOE_EP_A8_W3_SRC, f_rot)?;
                let f_gu = ep_a8_w3_gate_up_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w3 gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_W3_MODULE, kernels::QWEN4_MOE_EP_A8_W3_SRC, f_gu)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let f_dn = ep_a8_w3_down_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w3 down tile-run width"))?;
                self.ensure_kernel(EP_A8_W3_MODULE, kernels::QWEN4_MOE_EP_A8_W3_SRC, f_dn)?;
            }
            for func in [
                "gemv_w3g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_w3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_w3g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_w3g128_moe_ninepath_d4_gfx1201",
                "gemv_w3g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_w3g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_w3_moe_k8_gfx12",
                    kernels::GEMV_W3_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        if w6 {
            for nt in EP_A8_GATE_UP_NTS {
                let f_rot = ep_a8_w6_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w6 gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_W6_MODULE, kernels::QWEN4_MOE_EP_A8_W6_SRC, f_rot)?;
                let f_gu = ep_a8_w6_gate_up_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w6 gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_W6_MODULE, kernels::QWEN4_MOE_EP_A8_W6_SRC, f_gu)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let f_dn = ep_a8_w6_down_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w6 down tile-run width"))?;
                self.ensure_kernel(EP_A8_W6_MODULE, kernels::QWEN4_MOE_EP_A8_W6_SRC, f_dn)?;
            }
            for func in [
                "gemv_w6g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_w6g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_w6g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_w6g128_moe_ninepath_d4_gfx1201",
                "gemv_w6g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_w6g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_w6_moe_k8_gfx12",
                    kernels::GEMV_W6_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        if w5 {
            for nt in EP_A8_GATE_UP_NTS {
                let f_rot = ep_a8_w5_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w5 gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_W5_MODULE, kernels::QWEN4_MOE_EP_A8_W5_SRC, f_rot)?;
                let f_gu = ep_a8_w5_gate_up_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w5 gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_W5_MODULE, kernels::QWEN4_MOE_EP_A8_W5_SRC, f_gu)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let f_dn = ep_a8_w5_down_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w5 down tile-run width"))?;
                self.ensure_kernel(EP_A8_W5_MODULE, kernels::QWEN4_MOE_EP_A8_W5_SRC, f_dn)?;
            }
            for func in [
                "gemv_w5g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_w5g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_w5g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_w5g128_moe_ninepath_d4_gfx1201",
                "gemv_w5g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_w5g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_w5_moe_k8_gfx12",
                    kernels::GEMV_W5_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        if w2 {
            for nt in EP_A8_GATE_UP_NTS {
                let f_rot = ep_a8_w2_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w2 gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_W2_MODULE, kernels::QWEN4_MOE_EP_A8_W2_SRC, f_rot)?;
                let f_gu = ep_a8_w2_gate_up_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w2 gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_W2_MODULE, kernels::QWEN4_MOE_EP_A8_W2_SRC, f_gu)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let f_dn = ep_a8_w2_down_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt w2 down tile-run width"))?;
                self.ensure_kernel(EP_A8_W2_MODULE, kernels::QWEN4_MOE_EP_A8_W2_SRC, f_dn)?;
            }
            for func in [
                "gemv_w2g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_w2g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_w2g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_w2g128_moe_ninepath_d4_gfx1201",
                "gemv_w2g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_w2g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_w2_moe_k8_gfx12",
                    kernels::GEMV_W2_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        if nl3 {
            for nt in EP_A8_GATE_UP_NTS {
                let f_rot = ep_a8_nl3_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt nl3 gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f_rot)?;
                let f_gu = ep_a8_nl3_gate_up_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt nl3 gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f_gu)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let f_dn = ep_a8_nl3_down_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt nl3 down tile-run width"))?;
                self.ensure_kernel(EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f_dn)?;
            }
            for func in [
                "gemv_nl3g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_nl3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_nl3g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_nl3g128_moe_ninepath_d4_gfx1201",
                "gemv_nl3g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_nl3g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_nl3_moe_k8_gfx12",
                    kernels::GEMV_NL3_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        if nl4 {
            for nt in EP_A8_GATE_UP_NTS {
                let f_rot = ep_a8_nl4_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt nl4 gate/up rot tile-run width"))?;
                self.ensure_kernel(EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f_rot)?;
                let f_gu = ep_a8_nl4_gate_up_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt nl4 gate/up tile-run width"))?;
                self.ensure_kernel(EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f_gu)?;
            }
            for nt in EP_A8_DOWN_NTS {
                let f_dn = ep_a8_nl4_down_symbol(nt)
                    .ok_or_else(|| err("prewarm: unbuilt nl4 down tile-run width"))?;
                self.ensure_kernel(EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f_dn)?;
            }
            for func in [
                "gemv_nl4g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_nl4g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_nl4g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_nl4g128_moe_ninepath_d4_gfx1201",
                "gemv_nl4g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_nl4g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_nl4_moe_k8_gfx12",
                    kernels::GEMV_NL4_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        if nl3 && nl4 {
            for nt in EP_A8_GATE_UP_NTS {
                for (m, s, f) in [
                    (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, ep_a8_nl34_cold_gate_up_rot_symbol(nt)),
                    (EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, ep_a8_nl34_hot_gate_up_rot_symbol(nt)),
                    (EP_A8_NL2_MODULE, kernels::QWEN4_MOE_EP_A8_NL2_SRC, ep_a8_nl234_nl2_gate_up_rot_symbol(nt)),
                    (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, ep_a8_nl34_cold_gate_up_symbol(nt)),
                    (EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, ep_a8_nl34_hot_gate_up_symbol(nt)),
                    (EP_A8_NL2_MODULE, kernels::QWEN4_MOE_EP_A8_NL2_SRC, ep_a8_nl234_nl2_gate_up_symbol(nt)),
                ] {
                    let f = f.ok_or_else(|| err("prewarm: unbuilt nl34/nl234 gate/up tile-run width"))?;
                    self.ensure_kernel(m, s, f)?;
                }
            }
            for nt in EP_A8_DOWN_NTS {
                for (m, s, f) in [
                    (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, ep_a8_nl34_cold_down_symbol(nt)),
                    (EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, ep_a8_nl34_hot_down_symbol(nt)),
                    (EP_A8_NL2_MODULE, kernels::QWEN4_MOE_EP_A8_NL2_SRC, ep_a8_nl234_nl2_down_symbol(nt)),
                ] {
                    let f = f.ok_or_else(|| err("prewarm: unbuilt nl34/nl234 down tile-run width"))?;
                    self.ensure_kernel(m, s, f)?;
                }
            }
            for func in [
                "gemv_nl34g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_nl34g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_nl34g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_nl34g128_moe_ninepath_d4_gfx1201",
                "gemv_nl34g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_nl34g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_nl34_moe_k8_gfx12",
                    kernels::GEMV_NL34_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
            for func in [
                "gemv_nl234g256_moe_gate_up_k8_indexed_gfx1201",
                "gemv_nl234g256_moe_gate_up_k8_indexed_bf16rt_gfx1201",
                "gemv_nl234g256_moe_gate_up_k8_indexed_batched_gfx1201",
                "gemv_nl234g128_moe_ninepath_d4_gfx1201",
                "gemv_nl234g128_moe_ninepath_d4_bf16rt_gfx1201",
                "gemv_nl234g128_moe_down_top10_indexed_batched_expanded_gfx1201",
            ] {
                self.ensure_kernel(
                    "gemv_nl234_moe_k8_gfx12",
                    kernels::GEMV_NL234_MOE_K8_GFX12_SRC,
                    func,
                )?;
            }
        }
        Ok(())
    }

    /// Gate/up A8 producer of the EP chain: [`Gpu::qwen4_moe_rotate256_i4`]'s FWHT256 with the
    /// `block_i8_128` emit, epoch-major `[k / 128, rows]` in the shared int8 scratch. F32 input only.
    pub fn qwen4_moe_rotate256_i8(
        &mut self,
        x: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<Int8MmqPrepared> {
        self.qwen4_moe_ep_a8_require("qwen4_moe_rotate256_i8")?;
        if x.dtype != DType::F32 {
            return Err(err("qwen4_moe_rotate256_i8: F32 input only"));
        }
        crate::moe::require_span(x, &[rows, k, 4], "qwen4_moe_rotate256_i8 activations")?;
        let reservation = self.reserve_int8_mmq(k, rows)?;
        self.rotate_x_mq_i8_batched(x, None, reservation, k, rows)
    }

    /// Down A8 producer of the EP chain: grouped BF16 SwiGLU rows `h [grouped_rows, k]` -> FWHT128 -> A8,
    /// the compact flat-slot sidecar `Xq[group * total_slots + sorted[p]]` ([`Gpu::qwen4_moe_rotate128_i4`]
    /// layout with `block_i8_128` records). Rows with `sorted[p] < 0` emit nothing.
    pub fn qwen4_moe_rotate128_i8(
        &mut self,
        h: &GpuTensor,
        sorted: &GpuTensor,
        k: usize,
        grouped_rows: usize,
        total_slots: usize,
    ) -> HipResult<Int8MmqPrepared> {
        self.qwen4_moe_ep_a8_require("qwen4_moe_rotate128_i8")?;
        if k == 0 || k % 128 != 0 || grouped_rows == 0 || total_slots == 0 {
            return Err(err(
                "qwen4_moe_rotate128_i8: need k % 128 == 0 and nonzero rows",
            ));
        }
        crate::moe::require_span(
            h,
            &[grouped_rows, k, 2],
            "qwen4_moe_rotate128_i8 grouped BF16 rows",
        )?;
        crate::moe::require_span(
            sorted,
            &[grouped_rows, 4],
            "qwen4_moe_rotate128_i8 sorted slots",
        )?;
        if grouped_rows.max(total_slots).max(k) > (i32::MAX as usize) / 2 {
            return Err(err("qwen4_moe_rotate128_i8: extent exceeds 32-bit indices"));
        }
        let grid_x = u32::try_from((k / 128) * grouped_rows)
            .map_err(|_| err("qwen4_moe_rotate128_i8: grid exceeds u32"))?;
        self.bind_thread()?;
        self.ensure_mq_signs_128()?;
        self.ensure_kernel(
            EP_A8_ROTATE128_MODULE,
            kernels::QWEN4_MOE_ROTATE128_I8_SRC,
            EP_A8_ROTATE128_SYMBOL,
        )?;
        let reservation = self.reserve_int8_mmq(ep_a8_down_reserve_k(k), total_slots)?;
        #[cfg(feature = "lab")]
        if self.lab_a8_stale_down_sidecar {
            return Ok(Int8MmqPrepared::from_reservation(reservation));
        }
        let hp = h.buf.as_ptr();
        let sp = sorted.buf.as_ptr();
        let xp = reservation.ptr();
        let s1 = self.scratch.mq_signs1_128.as_ref().unwrap().buf.as_ptr();
        let s2 = self.scratch.mq_signs2_128.as_ref().unwrap().buf.as_ptr();
        let (kv, pv, lv) = (k as i32, grouped_rows as i32, total_slots as i32);
        let mut params = [
            &hp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &s1 as *const _ as *mut c_void,
            &s2 as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &pv as *const _ as *mut c_void,
            &lv as *const _ as *mut c_void,
        ];
        let timer = crate::profile::begin_timer(
            &self.hip,
            "fwht",
            EP_A8_ROTATE128_SYMBOL,
            grouped_rows * (k * 2 + 4) + k / 128 * total_slots * BLOCK_I8_128_BYTES,
        );
        let result = self.launch_maybe_blob(
            EP_A8_ROTATE128_SYMBOL,
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(hp);
                b.push_ptr(sp);
                b.push_ptr(xp);
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_i32(kv);
                b.push_i32(pv);
                b.push_i32(lv);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result?;
        Ok(Int8MmqPrepared::from_reservation(reservation))
    }

    /// Grouped A8 gate/up with the SwiGLU epilogue: `y` `[grouped_rows, m/2]` BF16 bits of
    /// `rt(silu(rt(g)) * rt(u))`, padding rows +0, sentinel tiles untouched. `xq` is the
    /// [`Gpu::qwen4_moe_rotate256_i8`] handle of `x_src_rows` tokens; `x_row_div` = top-k. Weights are the
    /// shipped qt44 groups, or the planar `MQ4G256V2P` layout when [`Gpu::mq4_experts_planar`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qwen4_moe_gate_up_silu_a8_sym(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        xq: &Int8MmqPrepared,
        y: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        if !ep_a8_gate_up_shape_ok(m, k, grouped_rows, x_row_div) {
            return Err(err(
                "gemm_qwen4_moe_gate_up_silu_a8_sym: need m % 128 == 0, k % 256 == 0, grouped_rows % 16 == 0",
            ));
        }
        crate::moe::require_span(
            y,
            &[grouped_rows, m / 2, 2],
            "gemm_qwen4_moe_gate_up_silu_a8_sym BF16 grouped rows",
        )?;
        let (generation, live) = self.scratch.int8_mmq_live();
        let xp = xq.checked_ptr(generation, live, k, x_src_rows)?;
        self.qwen4_moe_ep_a8_gemm(
            false,
            ptrs,
            tiles,
            sorted,
            xp,
            y,
            [m, k, x_row_div, grouped_rows, x_src_rows],
        )
    }

    /// Grouped A8 down: `y` `[grouped_rows, m]` BF16 bits of `rt(sum)` per grouped row (no residual, no
    /// combine), padding rows +0, sentinel tiles untouched. `xq` is the [`Gpu::qwen4_moe_rotate128_i8`] handle
    /// of `x_src_rows` flat slots; `x_row_div` = 1. Weights are the shipped qt53 groups, or the planar
    /// `MQ4G128V2P` layout when [`Gpu::mq4_experts_planar`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qwen4_moe_down_a8_sym(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        xq: &Int8MmqPrepared,
        y: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        if !ep_a8_down_shape_ok(m, k, grouped_rows, x_row_div) {
            return Err(err(
                "gemm_qwen4_moe_down_a8_sym: need m % 64 == 0, k % 128 == 0, grouped_rows % 16 == 0",
            ));
        }
        crate::moe::require_span(
            y,
            &[grouped_rows, m, 2],
            "gemm_qwen4_moe_down_a8_sym BF16 grouped rows",
        )?;
        let (generation, live) = self.scratch.int8_mmq_live();
        let xp = xq.checked_ptr(generation, live, ep_a8_down_reserve_k(k), x_src_rows)?;
        self.qwen4_moe_ep_a8_gemm(
            true,
            ptrs,
            tiles,
            sorted,
            xp,
            y,
            [m, k, x_row_div, grouped_rows, x_src_rows],
        )
    }

    /// Whether the wide-verify chain's gate/up launch folds the down producer into its epilogue
    /// ([`Gpu::gemm_qwen4_moe_gate_up_silu_a8_rot_sym`] + [`Gpu::gemm_qwen4_moe_down_a8_rot_sym`]):
    /// glue fold sub-fold `c` (exact gfx1201), planar experts, an eager launch (no
    /// graph capture, no replay record: the dedicated down sidecar may grow lazily like the shared one), and the
    /// gate/up and down shapes both admitted. `m` / `k`: gate/up GEMM (`2 * mi`, `hidden`); `down_m` / `down_k`:
    /// the down GEMM. Evaluated by the gate/up and the down stage with the same arguments, so they always agree.
    pub fn qwen4_moe_gu_rot_fold_applies(
        &self,
        m: usize,
        k: usize,
        down_m: usize,
        down_k: usize,
        grouped_rows: usize,
        x_row_div: usize,
    ) -> bool {
        self.arch == "gfx1201"
            && self.mq4_experts_planar()
            && !self.graphs.capture_mode
            && !self.replay.is_recording()
            && ep_a8_gate_up_rot_shape_ok(m, k, down_k, grouped_rows, x_row_div)
            && ep_a8_down_shape_ok(down_m, down_k, grouped_rows, 1)
    }

    /// Whether the optimized fused gate/up + rotate128 + vectorized b128 down route applies:
    /// exact gfx1201, both non-planar QT44/QT53 and drop-zero planar, not under HIP graph capture,
    /// shapes admitted, and the dedicated down int8 sidecar already pre-reserved for `total_slots`
    /// (so Redline recording and eager runs take the identical route with zero buffer reallocation).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_moe_opt_rot_fold_applies(
        &self,
        m: usize,
        k: usize,
        down_m: usize,
        down_k: usize,
        grouped_rows: usize,
        x_row_div: usize,
        total_slots: usize,
    ) -> bool {
        *EP_A8_OPT_ROT_ENABLED
            && self.arch_caps.is_gfx1201()
            && !self.graphs.capture_mode
            && self.qwen4_moe_a8_down_scratch_ready(total_slots, down_k)
            && ep_a8_gate_up_rot_shape_ok(m, k, down_k, grouped_rows, x_row_div)
            && ep_a8_down_shape_ok(down_m, down_k, grouped_rows, 1)
    }

    /// Optimized fused gate/up + SwiGLU + FWHT128 + A8 down-producer (`qwen4_moe_ep_a8_opt_gfx12`):
    /// serves both non-planar QT44 (`MQ4G256V2`) and drop-zero planar (`MQ4G256V2P`) with vectorized
    /// `global_load_b128` loads, leaving the flat-slot down sidecar pending for
    /// [`Gpu::gemm_qwen4_moe_down_a8_opt_rot_sym`]. Redline-recordable when `int8_mmq_down` is
    /// pre-reserved.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qwen4_moe_gate_up_silu_a8_opt_rot_sym(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        xq: &Int8MmqPrepared,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "gemm_qwen4_moe_gate_up_silu_a8_opt_rot_sym";
        self.qwen4_moe_ep_a8_require(WHAT)?;
        if !ep_a8_gate_up_rot_shape_ok(m, k, m / 2, grouped_rows, x_row_div) {
            return Err(err(&format!(
                "{WHAT}: need m % 256 == 0, k % 256 == 0, grouped_rows % 16 == 0"
            )));
        }
        let total_slots = x_src_rows
            .checked_mul(x_row_div)
            .ok_or_else(|| err(&format!("{WHAT}: slot count overflows")))?;
        if grouped_rows.max(total_slots).max(m).max(k) > (i32::MAX as usize) / 2 {
            return Err(err(&format!("{WHAT}: extent exceeds 32-bit slot indices")));
        }
        self.bind_thread()?;
        crate::moe::require_span(sorted, &[grouped_rows, 4], WHAT)?;
        crate::moe::require_span(tiles, &[grouped_rows / 16, 4], WHAT)?;
        let (generation, live) = self.scratch.int8_mmq_live();
        let xp = xq.checked_ptr(generation, live, k, x_src_rows)?;
        self.ensure_mq_signs_128()?;
        let layout = self.expert_layout;
        let planar = layout == crate::Qwen4ExpertLayout::Mq4Planar;
        let nt = (*EP_A8_NT).unwrap_or_else(|| ep_a8_select_nt(false, grouped_rows));
        let (module, src, func) = match layout {
            crate::Qwen4ExpertLayout::W3 => {
                let f = ep_a8_w3_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W3_MODULE, kernels::QWEN4_MOE_EP_A8_W3_SRC, f)
            }
            crate::Qwen4ExpertLayout::W6 => {
                let f = ep_a8_w6_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W6_MODULE, kernels::QWEN4_MOE_EP_A8_W6_SRC, f)
            }
            crate::Qwen4ExpertLayout::W5 => {
                let f = ep_a8_w5_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W5_MODULE, kernels::QWEN4_MOE_EP_A8_W5_SRC, f)
            }
            crate::Qwen4ExpertLayout::W2 => {
                let f = ep_a8_w2_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W2_MODULE, kernels::QWEN4_MOE_EP_A8_W2_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl3 => {
                let f = ep_a8_nl3_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl4 => {
                let f = ep_a8_nl4_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl34 | crate::Qwen4ExpertLayout::Nl234 => {
                let f = ep_a8_nl34_cold_gate_up_rot_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f)
            }
            crate::Qwen4ExpertLayout::Mq4 | crate::Qwen4ExpertLayout::Mq4Planar => {
                let f = ep_a8_opt_gate_up_rot_symbol(planar, nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_OPT_MODULE, kernels::QWEN4_MOE_EP_A8_OPT_SRC, f)
            }
        };
        let second_pass = if matches!(
            layout,
            crate::Qwen4ExpertLayout::Nl34 | crate::Qwen4ExpertLayout::Nl234
        ) {
            let f2 = ep_a8_nl34_hot_gate_up_rot_symbol(nt)
                .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
            self.ensure_kernel(EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f2)?;
            Some(f2)
        } else {
            None
        };
        let third_pass = if layout == crate::Qwen4ExpertLayout::Nl234 {
            let f3 = ep_a8_nl234_nl2_gate_up_rot_symbol(nt)
                .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
            self.ensure_kernel(EP_A8_NL2_MODULE, kernels::QWEN4_MOE_EP_A8_NL2_SRC, f3)?;
            Some(f3)
        } else {
            None
        };
        self.ensure_kernel(module, src, func)?;
        self.scratch.int8_mmq_down_pending = None;
        let reservation = self.reserve_int8_mmq_down(m / 2, total_slots)?;
        let ep = ptrs.buf.as_ptr();
        let tp = tiles.buf.as_ptr();
        let sp = sorted.buf.as_ptr();
        let dp = reservation.ptr();
        let s1 = self.scratch.mq_signs1_128.as_ref().unwrap().buf.as_ptr();
        let s2 = self.scratch.mq_signs2_128.as_ref().unwrap().buf.as_ptr();
        let (mv, kv, dv, mt, xs, lv) = (
            m as i32,
            k as i32,
            x_row_div as i32,
            grouped_rows as i32,
            x_src_rows as i32,
            total_slots as i32,
        );
        let nev = moe_expert_table_len(ptrs);
        let mut params: Vec<*mut c_void> = vec![
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &dp as *const _ as *mut c_void,
            &s1 as *const _ as *mut c_void,
            &s2 as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &dv as *const _ as *mut c_void,
            &mt as *const _ as *mut c_void,
            &xs as *const _ as *mut c_void,
            &nev as *const _ as *mut c_void,
            &lv as *const _ as *mut c_void,
        ];
        let grid = [
            (m / 2 / ROT_COLS_PER_CTA) as u32,
            (grouped_rows / 16) as u32,
            1,
        ];
        first_launch_receipt(3, || {
            format!(
                "stage=gate_up+rotate128(opt) entry={func} planar={planar} m={m} k={k} grouped_rows={grouped_rows} x_src_rows={x_src_rows}"
            )
        });
        crate::moe_entry_log::moe_entry_receipt("gate_up", func, x_src_rows);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemm",
            func,
            grouped_rows * (k / 2 + m)
                + grouped_rows * k / 128 * BLOCK_I8_128_BYTES
                + (m / 2 / 128) * total_slots * BLOCK_I8_128_BYTES,
        );
        let result = self.launch_maybe_blob(func, grid, [256, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(ep);
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(xp);
            b.push_ptr(dp);
            b.push_ptr(s1);
            b.push_ptr(s2);
            b.push_i32(mv);
            b.push_i32(kv);
            b.push_i32(dv);
            b.push_i32(mt);
            b.push_i32(xs);
            b.push_i32(nev);
            b.push_i32(lv);
            b
        });
        let result = match (result, second_pass) {
            (Ok(()), Some(f2)) => {
                self.launch_maybe_blob(f2, grid, [256, 1, 1], 0, &mut params, || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ep);
                    b.push_ptr(tp);
                    b.push_ptr(sp);
                    b.push_ptr(xp);
                    b.push_ptr(dp);
                    b.push_ptr(s1);
                    b.push_ptr(s2);
                    b.push_i32(mv);
                    b.push_i32(kv);
                    b.push_i32(dv);
                    b.push_i32(mt);
                    b.push_i32(xs);
                    b.push_i32(nev);
                    b.push_i32(lv);
                    b
                })
            }
            (r, _) => r,
        };
        let result = match (result, third_pass) {
            (Ok(()), Some(f3)) => {
                self.launch_maybe_blob(f3, grid, [256, 1, 1], 0, &mut params, || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ep);
                    b.push_ptr(tp);
                    b.push_ptr(sp);
                    b.push_ptr(xp);
                    b.push_ptr(dp);
                    b.push_ptr(s1);
                    b.push_ptr(s2);
                    b.push_i32(mv);
                    b.push_i32(kv);
                    b.push_i32(dv);
                    b.push_i32(mt);
                    b.push_i32(xs);
                    b.push_i32(nev);
                    b.push_i32(lv);
                    b
                })
            }
            (r, _) => r,
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result?;
        self.scratch.int8_mmq_down_pending = Some(Int8MmqPrepared::from_reservation(reservation));
        Ok(())
    }

    /// Vectorized `global_load_b128` down GEMM (`qwen4_moe_ep_a8_opt_gfx12`) consuming the pending
    /// sidecar from [`Gpu::gemm_qwen4_moe_gate_up_silu_a8_opt_rot_sym`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qwen4_moe_down_a8_opt_rot_sym(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        grouped_rows: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "gemm_qwen4_moe_down_a8_opt_rot_sym";
        let Some(pending) = self.scratch.int8_mmq_down_pending.take() else {
            return Err(err(
                "gemm_qwen4_moe_down_a8_opt_rot_sym: no fused gate/up sidecar is pending",
            ));
        };
        self.qwen4_moe_ep_a8_require(WHAT)?;
        if !ep_a8_down_shape_ok(m, k, grouped_rows, 1) {
            return Err(err(&format!(
                "{WHAT}: need m % 64 == 0, k % 128 == 0, grouped_rows % 16 == 0"
            )));
        }
        crate::moe::require_span(y, &[grouped_rows, m, 2], WHAT)?;
        crate::moe::require_span(sorted, &[grouped_rows, 4], WHAT)?;
        crate::moe::require_span(tiles, &[grouped_rows / 16, 4], WHAT)?;
        if grouped_rows.max(x_src_rows).max(m).max(k) > (i32::MAX as usize) / 2 {
            return Err(err(&format!("{WHAT}: extent exceeds 32-bit slot indices")));
        }
        self.bind_thread()?;
        let (generation, live) = self.scratch.int8_mmq_down_live();
        let xp = pending.checked_ptr(generation, live, k, x_src_rows)?;
        let layout = self.down_expert_layout;
        let planar = layout == crate::Qwen4ExpertLayout::Mq4Planar;
        let nt = (*EP_A8_NT).unwrap_or_else(|| ep_a8_select_nt(true, grouped_rows));
        let (module, src, func) = match layout {
            crate::Qwen4ExpertLayout::W3 => {
                let f = ep_a8_w3_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W3_MODULE, kernels::QWEN4_MOE_EP_A8_W3_SRC, f)
            }
            crate::Qwen4ExpertLayout::W6 => {
                let f = ep_a8_w6_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W6_MODULE, kernels::QWEN4_MOE_EP_A8_W6_SRC, f)
            }
            crate::Qwen4ExpertLayout::W5 => {
                let f = ep_a8_w5_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W5_MODULE, kernels::QWEN4_MOE_EP_A8_W5_SRC, f)
            }
            crate::Qwen4ExpertLayout::W2 => {
                let f = ep_a8_w2_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_W2_MODULE, kernels::QWEN4_MOE_EP_A8_W2_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl3 => {
                let f = ep_a8_nl3_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl4 => {
                let f = ep_a8_nl4_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl34 | crate::Qwen4ExpertLayout::Nl234 => {
                let f = ep_a8_nl34_cold_down_symbol(nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f)
            }
            crate::Qwen4ExpertLayout::Mq4 | crate::Qwen4ExpertLayout::Mq4Planar => {
                let f = ep_a8_opt_down_symbol(planar, nt)
                    .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
                (EP_A8_OPT_MODULE, kernels::QWEN4_MOE_EP_A8_OPT_SRC, f)
            }
        };
        let second_pass = if matches!(
            layout,
            crate::Qwen4ExpertLayout::Nl34 | crate::Qwen4ExpertLayout::Nl234
        ) {
            let f2 = ep_a8_nl34_hot_down_symbol(nt)
                .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
            self.ensure_kernel(EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f2)?;
            Some(f2)
        } else {
            None
        };
        let third_pass = if layout == crate::Qwen4ExpertLayout::Nl234 {
            let f3 = ep_a8_nl234_nl2_down_symbol(nt)
                .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
            self.ensure_kernel(EP_A8_NL2_MODULE, kernels::QWEN4_MOE_EP_A8_NL2_SRC, f3)?;
            Some(f3)
        } else {
            None
        };
        self.ensure_kernel(module, src, func)?;
        let ep = ptrs.buf.as_ptr();
        let tp = tiles.buf.as_ptr();
        let sp = sorted.buf.as_ptr();
        let yp = y.buf.as_ptr();
        let (mv, kv, dv, mt, xs) = (
            m as i32,
            k as i32,
            1i32,
            grouped_rows as i32,
            x_src_rows as i32,
        );
        let nev = moe_expert_table_len(ptrs);
        let mut params: Vec<*mut c_void> = vec![
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &dv as *const _ as *mut c_void,
            &mt as *const _ as *mut c_void,
            &xs as *const _ as *mut c_void,
            &nev as *const _ as *mut c_void,
        ];
        let grid = [(m / ROWS_PER_CTA) as u32, (grouped_rows / 16) as u32, 1];
        first_launch_receipt(4, || {
            format!(
                "stage=down(opt) entry={func} planar={planar} m={m} k={k} grouped_rows={grouped_rows} x_src_rows={x_src_rows}"
            )
        });
        crate::moe_entry_log::moe_entry_receipt("down", func, x_src_rows / 8);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemm",
            func,
            grouped_rows * (k / 2 + m) + grouped_rows * k / 128 * BLOCK_I8_128_BYTES,
        );
        let result = self.launch_maybe_blob(func, grid, [128, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(ep);
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(xp);
            b.push_ptr(yp);
            b.push_i32(mv);
            b.push_i32(kv);
            b.push_i32(dv);
            b.push_i32(mt);
            b.push_i32(xs);
            b.push_i32(nev);
            b
        });
        let result = match (result, second_pass) {
            (Ok(()), Some(f2)) => {
                self.launch_maybe_blob(f2, grid, [128, 1, 1], 0, &mut params, || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ep);
                    b.push_ptr(tp);
                    b.push_ptr(sp);
                    b.push_ptr(xp);
                    b.push_ptr(yp);
                    b.push_i32(mv);
                    b.push_i32(kv);
                    b.push_i32(dv);
                    b.push_i32(mt);
                    b.push_i32(xs);
                    b.push_i32(nev);
                    b
                })
            }
            (r, _) => r,
        };
        let result = match (result, third_pass) {
            (Ok(()), Some(f3)) => {
                self.launch_maybe_blob(f3, grid, [128, 1, 1], 0, &mut params, || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ep);
                    b.push_ptr(tp);
                    b.push_ptr(sp);
                    b.push_ptr(xp);
                    b.push_ptr(yp);
                    b.push_i32(mv);
                    b.push_i32(kv);
                    b.push_i32(dv);
                    b.push_i32(mt);
                    b.push_i32(xs);
                    b.push_i32(nev);
                    b
                })
            }
            (r, _) => r,
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// [`Gpu::gemm_qwen4_moe_gate_up_silu_a8_sym`] with the down producer ([`Gpu::qwen4_moe_rotate128_i8`])
    /// folded into the epilogue: ONE launch (`qwen4_moe_ep_a8_gate_up_rot_planar_nt{1,2}`) that writes the
    /// flat-slot down sidecar `[m / 2 / 128, x_src_rows * x_row_div]` of the live slots of the tiles it runs to
    /// the dedicated down scratch and leaves it pending for [`Gpu::gemm_qwen4_moe_down_a8_rot_sym`]. The BF16
    /// grouped SwiGLU rows are NOT written. Planar experts only; `x_row_div` = top-k.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qwen4_moe_gate_up_silu_a8_rot_sym(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        xq: &Int8MmqPrepared,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "gemm_qwen4_moe_gate_up_silu_a8_rot_sym";
        self.qwen4_moe_ep_a8_require(WHAT)?;
        if !self.mq4_experts_planar() {
            return Err(err(&format!("{WHAT}: planar experts only")));
        }
        if !ep_a8_gate_up_rot_shape_ok(m, k, m / 2, grouped_rows, x_row_div) {
            return Err(err(&format!(
                "{WHAT}: need m % 256 == 0, k % 256 == 0, grouped_rows % 16 == 0"
            )));
        }
        let total_slots = x_src_rows
            .checked_mul(x_row_div)
            .ok_or_else(|| err(&format!("{WHAT}: slot count overflows")))?;
        if grouped_rows.max(total_slots).max(m).max(k) > (i32::MAX as usize) / 2 {
            return Err(err(&format!("{WHAT}: extent exceeds 32-bit slot indices")));
        }
        self.bind_thread()?;
        crate::moe::require_span(sorted, &[grouped_rows, 4], WHAT)?;
        crate::moe::require_span(tiles, &[grouped_rows / 16, 4], WHAT)?;
        let (generation, live) = self.scratch.int8_mmq_live();
        let xp = xq.checked_ptr(generation, live, k, x_src_rows)?;
        self.ensure_mq_signs_128()?;
        let nt = (*EP_A8_NT).unwrap_or_else(|| ep_a8_select_nt(false, grouped_rows));
        let func = ep_a8_gate_up_rot_symbol(nt)
            .ok_or_else(|| err(&format!("{WHAT}: unbuilt tile-run width")))?;
        self.ensure_kernel(EP_A8_ROT_MODULE, kernels::QWEN4_MOE_EP_A8_ROT_SRC, func)?;
        // The previous call's pending handle is dead from here on (its sidecar is overwritten).
        self.scratch.int8_mmq_down_pending = None;
        let reservation = self.reserve_int8_mmq_down(m / 2, total_slots)?;
        let ep = ptrs.buf.as_ptr();
        let tp = tiles.buf.as_ptr();
        let sp = sorted.buf.as_ptr();
        let dp = reservation.ptr();
        let s1 = self.scratch.mq_signs1_128.as_ref().unwrap().buf.as_ptr();
        let s2 = self.scratch.mq_signs2_128.as_ref().unwrap().buf.as_ptr();
        let (mv, kv, dv, mt, xs, lv) = (
            m as i32,
            k as i32,
            x_row_div as i32,
            grouped_rows as i32,
            x_src_rows as i32,
            total_slots as i32,
        );
        let nev = moe_expert_table_len(ptrs);
        let mut params: Vec<*mut c_void> = vec![
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &dp as *const _ as *mut c_void,
            &s1 as *const _ as *mut c_void,
            &s2 as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &dv as *const _ as *mut c_void,
            &mt as *const _ as *mut c_void,
            &xs as *const _ as *mut c_void,
            &nev as *const _ as *mut c_void,
            &lv as *const _ as *mut c_void,
        ];
        let grid = [
            (m / 2 / ROT_COLS_PER_CTA) as u32,
            (grouped_rows / 16) as u32,
            1,
        ];
        first_launch_receipt(2, || {
            format!(
                "stage=gate_up+rotate128 entry={func} m={m} k={k} grouped_rows={grouped_rows} x_src_rows={x_src_rows}"
            )
        });
        crate::moe_entry_log::moe_entry_receipt("gate_up", func, x_src_rows);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemm",
            func,
            grouped_rows * (k / 2 + m)
                + grouped_rows * k / 128 * BLOCK_I8_128_BYTES
                + (m / 2 / 128) * total_slots * BLOCK_I8_128_BYTES,
        );
        let result = self.launch_maybe_blob(func, grid, [256, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(ep);
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(xp);
            b.push_ptr(dp);
            b.push_ptr(s1);
            b.push_ptr(s2);
            b.push_i32(mv);
            b.push_i32(kv);
            b.push_i32(dv);
            b.push_i32(mt);
            b.push_i32(xs);
            b.push_i32(nev);
            b.push_i32(lv);
            b
        });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result?;
        self.scratch.int8_mmq_down_pending = Some(Int8MmqPrepared::from_reservation(reservation));
        Ok(())
    }

    /// [`Gpu::gemm_qwen4_moe_down_a8_sym`] over the sidecar the preceding
    /// [`Gpu::gemm_qwen4_moe_gate_up_silu_a8_rot_sym`] launch left pending (taken here: one down per fused
    /// gate/up). Errors, launching nothing, when no handle is pending or it is stale (the dedicated down scratch
    /// was reserved again since) or of another shape: never reads an unproduced sidecar.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qwen4_moe_down_a8_rot_sym(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        grouped_rows: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        let Some(pending) = self.scratch.int8_mmq_down_pending.take() else {
            return Err(err(
                "gemm_qwen4_moe_down_a8_rot_sym: no fused gate/up sidecar is pending (the gate/up stage did \
                 not run the rotate fold, or its sidecar was already consumed)",
            ));
        };
        if !ep_a8_down_shape_ok(m, k, grouped_rows, 1) {
            return Err(err(
                "gemm_qwen4_moe_down_a8_rot_sym: need m % 64 == 0, k % 128 == 0, grouped_rows % 16 == 0",
            ));
        }
        crate::moe::require_span(
            y,
            &[grouped_rows, m, 2],
            "gemm_qwen4_moe_down_a8_rot_sym BF16 grouped rows",
        )?;
        let (generation, live) = self.scratch.int8_mmq_down_live();
        let xp = pending.checked_ptr(generation, live, k, x_src_rows)?;
        self.qwen4_moe_ep_a8_gemm(
            true,
            ptrs,
            tiles,
            sorted,
            xp,
            y,
            [m, k, 1, grouped_rows, x_src_rows],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_ep_a8_gemm(
        &mut self,
        down: bool,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        sorted: &GpuTensor,
        xp: *mut c_void,
        y: &GpuTensor,
        [m, k, x_row_div, grouped_rows, x_src_rows]: [usize; 5],
    ) -> HipResult<()> {
        let what = if down {
            "gemm_qwen4_moe_down_a8_sym"
        } else {
            "gemm_qwen4_moe_gate_up_silu_a8_sym"
        };
        self.qwen4_moe_ep_a8_require(what)?;
        self.bind_thread()?;
        crate::moe::require_span(sorted, &[grouped_rows, 4], what)?;
        crate::moe::require_span(tiles, &[grouped_rows / 16, 4], what)?;
        if grouped_rows.max(x_src_rows).max(m).max(k) > (i32::MAX as usize) / 2 {
            return Err(err(&format!("{what}: extent exceeds 32-bit slot indices")));
        }
        let layout = if down {
            self.down_expert_layout
        } else {
            self.expert_layout
        };
        let planar = layout == crate::Qwen4ExpertLayout::Mq4Planar;
        let nt = (*EP_A8_NT).unwrap_or_else(|| ep_a8_select_nt(down, grouped_rows));
        let (module, src, func) = match layout {
            crate::Qwen4ExpertLayout::W3 => {
                let f = if down {
                    ep_a8_w3_down_symbol(nt)
                } else {
                    ep_a8_w3_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_W3_MODULE, kernels::QWEN4_MOE_EP_A8_W3_SRC, f)
            }
            crate::Qwen4ExpertLayout::W6 => {
                let f = if down {
                    ep_a8_w6_down_symbol(nt)
                } else {
                    ep_a8_w6_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_W6_MODULE, kernels::QWEN4_MOE_EP_A8_W6_SRC, f)
            }
            crate::Qwen4ExpertLayout::W5 => {
                let f = if down {
                    ep_a8_w5_down_symbol(nt)
                } else {
                    ep_a8_w5_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_W5_MODULE, kernels::QWEN4_MOE_EP_A8_W5_SRC, f)
            }
            crate::Qwen4ExpertLayout::W2 => {
                let f = if down {
                    ep_a8_w2_down_symbol(nt)
                } else {
                    ep_a8_w2_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_W2_MODULE, kernels::QWEN4_MOE_EP_A8_W2_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl3 => {
                let f = if down {
                    ep_a8_nl3_down_symbol(nt)
                } else {
                    ep_a8_nl3_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl4 => {
                let f = if down {
                    ep_a8_nl4_down_symbol(nt)
                } else {
                    ep_a8_nl4_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f)
            }
            crate::Qwen4ExpertLayout::Nl34 | crate::Qwen4ExpertLayout::Nl234 => {
                let f = if down {
                    ep_a8_nl34_cold_down_symbol(nt)
                } else {
                    ep_a8_nl34_cold_gate_up_symbol(nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_NL3_MODULE, kernels::QWEN4_MOE_EP_A8_NL3_SRC, f)
            }
            crate::Qwen4ExpertLayout::Mq4 | crate::Qwen4ExpertLayout::Mq4Planar => {
                let f = if down {
                    ep_a8_down_symbol(planar, nt)
                } else {
                    ep_a8_gate_up_symbol(planar, nt)
                }
                .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
                (EP_A8_GEMM_MODULE, kernels::QWEN4_MOE_EP_A8_SRC, f)
            }
        };
        let second_pass = if matches!(
            layout,
            crate::Qwen4ExpertLayout::Nl34 | crate::Qwen4ExpertLayout::Nl234
        ) {
            let f2 = if down {
                ep_a8_nl34_hot_down_symbol(nt)
            } else {
                ep_a8_nl34_hot_gate_up_symbol(nt)
            }
            .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
            self.ensure_kernel(EP_A8_NL4_MODULE, kernels::QWEN4_MOE_EP_A8_NL4_SRC, f2)?;
            Some(f2)
        } else {
            None
        };
        let third_pass = if layout == crate::Qwen4ExpertLayout::Nl234 {
            let f3 = if down {
                ep_a8_nl234_nl2_down_symbol(nt)
            } else {
                ep_a8_nl234_nl2_gate_up_symbol(nt)
            }
            .ok_or_else(|| err(&format!("{what}: unbuilt tile-run width")))?;
            self.ensure_kernel(EP_A8_NL2_MODULE, kernels::QWEN4_MOE_EP_A8_NL2_SRC, f3)?;
            Some(f3)
        } else {
            None
        };
        self.ensure_kernel(module, src, func)?;
        let ep = ptrs.buf.as_ptr();
        let tp = tiles.buf.as_ptr();
        let sp = sorted.buf.as_ptr();
        let yp = y.buf.as_ptr();
        let (mv, kv, dv, mt, xs) = (
            m as i32,
            k as i32,
            x_row_div as i32,
            grouped_rows as i32,
            x_src_rows as i32,
        );
        let nev = moe_expert_table_len(ptrs);
        let mut params: Vec<*mut c_void> = vec![
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &dv as *const _ as *mut c_void,
            &mt as *const _ as *mut c_void,
            &xs as *const _ as *mut c_void,
            &nev as *const _ as *mut c_void,
        ];
        let rows = if down { m } else { m / 2 };
        let grid = [(rows / ROWS_PER_CTA) as u32, (grouped_rows / 16) as u32, 1];
        first_launch_receipt(usize::from(down), || {
            format!(
                "stage={} entry={func} planar={planar} m={m} k={k} grouped_rows={grouped_rows} x_src_rows={x_src_rows}",
                if down { "down" } else { "gate_up" }
            )
        });
        // `HIPFIRE_CB_PHASES=1`: the same `[moe-entry]` receipt the g32 / PM A8 down launchers print,
        // rows = tokens (the down's source rows are flat slots, ten per token).
        crate::moe_entry_log::moe_entry_receipt(
            if down { "down" } else { "gate_up" },
            func,
            if down { x_src_rows / 10 } else { x_src_rows },
        );
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemm",
            func,
            grouped_rows * (k / 2 + m) + grouped_rows * k / 128 * BLOCK_I8_128_BYTES,
        );
        let result = self.launch_maybe_blob(func, grid, [128, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(ep);
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(xp);
            b.push_ptr(yp);
            b.push_i32(mv);
            b.push_i32(kv);
            b.push_i32(dv);
            b.push_i32(mt);
            b.push_i32(xs);
            b.push_i32(nev);
            b
        });
        let result = match (result, second_pass) {
            (Ok(()), Some(f2)) => {
                self.launch_maybe_blob(f2, grid, [128, 1, 1], 0, &mut params, || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ep);
                    b.push_ptr(tp);
                    b.push_ptr(sp);
                    b.push_ptr(xp);
                    b.push_ptr(yp);
                    b.push_i32(mv);
                    b.push_i32(kv);
                    b.push_i32(dv);
                    b.push_i32(mt);
                    b.push_i32(xs);
                    b.push_i32(nev);
                    b
                })
            }
            (r, _) => r,
        };
        let result = match (result, third_pass) {
            (Ok(()), Some(f3)) => {
                self.launch_maybe_blob(f3, grid, [128, 1, 1], 0, &mut params, || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ep);
                    b.push_ptr(tp);
                    b.push_ptr(sp);
                    b.push_ptr(xp);
                    b.push_ptr(yp);
                    b.push_i32(mv);
                    b.push_i32(kv);
                    b.push_i32(dv);
                    b.push_i32(mt);
                    b.push_i32(xs);
                    b.push_i32(nev);
                    b
                })
            }
            (r, _) => r,
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_have_symbols_and_the_selector_picks_built_widths() {
        for planar in [false, true] {
            for nt in EP_A8_GATE_UP_NTS {
                let s = ep_a8_gate_up_symbol(planar, nt).unwrap();
                assert!(kernels::QWEN4_MOE_EP_A8_SRC.contains(s), "{s}");
                assert_eq!(s.contains("planar"), planar);
            }
            for nt in EP_A8_DOWN_NTS {
                let s = ep_a8_down_symbol(planar, nt).unwrap();
                assert!(kernels::QWEN4_MOE_EP_A8_SRC.contains(s), "{s}");
            }
            assert!(ep_a8_gate_up_symbol(planar, 4).is_none());
            assert!(ep_a8_down_symbol(planar, 4).is_none());
        }
        for down in [false, true] {
            for rows in [16, 32, 48, 64, 4096, 20480] {
                let nt = ep_a8_select_nt(down, rows);
                let built = if down {
                    EP_A8_DOWN_NTS
                } else {
                    EP_A8_GATE_UP_NTS
                };
                assert!(built.contains(&nt), "{down} {rows}");
            }
        }
        assert_eq!(ep_a8_select_nt(false, 16), 1);
        assert_eq!(ep_a8_select_nt(false, 32), 2);
    }

    #[test]
    fn producer_source_has_its_entry() {
        assert!(kernels::QWEN4_MOE_ROTATE128_I8_SRC.contains(EP_A8_ROTATE128_SYMBOL));
        assert!(kernels::QWEN4_MOE_ROTATE128_I8_SRC.contains("quantize_block_i8_128_wave"));
    }

    #[test]
    fn down_sidecar_reserve_rounds_to_k256_and_covers_the_epochs() {
        for k in [128usize, 640, 1280, 2560] {
            let kr = ep_a8_down_reserve_k(k);
            assert_eq!(kr % 256, 0);
            assert!(kr >= k && kr - k < 256);
            assert!(kr / 128 >= k / 128);
        }
        assert_eq!(ep_a8_down_reserve_k(640), 768);
    }

    #[test]
    fn shape_admission_matches_the_flash_next_geometry() {
        // Flash-Next EP: gate/up M = 2 * 640, K = 2560; down M = 2560, K = 640.
        assert!(ep_a8_gate_up_shape_ok(1280, 2560, 4096, 10));
        assert!(ep_a8_down_shape_ok(2560, 640, 4096, 1));
        assert!(!ep_a8_gate_up_shape_ok(1088, 2560, 4096, 10)); // M/2 not a whole 64-row CTA
        assert!(!ep_a8_gate_up_shape_ok(1280, 2688, 4096, 10)); // K % 256
        assert!(!ep_a8_gate_up_shape_ok(1280, 2560, 4090, 10)); // grouped_rows % 16
        assert!(!ep_a8_down_shape_ok(2560, 640, 0, 1));
        assert!(!ep_a8_down_shape_ok(2560, 600, 4096, 1));
        assert!(!ep_a8_down_shape_ok(2560, 640, 4096, 0));
    }

    #[test]
    fn nt_override_accepts_only_built_widths() {
        assert_eq!(ep_a8_parse_nt("1"), Some(1));
        assert_eq!(ep_a8_parse_nt(" 2 "), Some(2));
        for bad in ["0", "3", "4", "", "two", "-1"] {
            assert_eq!(ep_a8_parse_nt(bad), None, "{bad:?}");
        }
        assert_eq!(QWEN4_MOE_EP_A8_NT_ENV, "HIPFIRE_QWEN4_MOE_EP_A8_NT");
    }

    #[test]
    fn reserve_shapes_cover_both_sidecars_in_whole_k256_reservations() {
        // Flash-Next EP: hidden 2560, intermediate 640, top-10, 2048-row chain.
        let [(gk, gn), (dk, dn)] = ep_a8_reserve_shapes(2048, 10, 2560, 640);
        assert_eq!((gk, gn), (2560, 2048));
        assert_eq!((dk, dn), (768, 20480));
        for (k, _) in [(gk, gn), (dk, dn)] {
            assert_eq!(k % 256, 0);
        }
        // the down sidecar (5 K128 epochs x 20480 slots) fits its reservation
        assert!(640 / 128 * 20480 * BLOCK_I8_128_BYTES <= dk / 128 * dn * BLOCK_I8_128_BYTES);
        assert_eq!(
            ep_a8_reserve_shapes(usize::MAX, 10, 2560, 640)[1].1,
            usize::MAX
        );
    }

    #[test]
    fn requested_needs_exact_gfx1201_and_the_flag() {
        // Unset follows the EP scope; exact 1 / 0 override it.
        assert!(ep_a8_requested("gfx1201", None, true));
        assert!(!ep_a8_requested("gfx1201", None, false));
        assert!(ep_a8_requested("gfx1201", Some(true), false));
        assert!(!ep_a8_requested("gfx1201", Some(false), true));
        for arch in ["gfx1100", "gfx1151", "gfx1200", "gfx942", ""] {
            assert!(!ep_a8_requested(arch, Some(true), true), "{arch}");
        }
    }

    /// The wide-verify int8 chain runs on exact gfx1201, eager, in the g32
    /// window (9..=WIDE_VERIFY_MAX_ROWS), and never inside the lane row-exact scope.
    #[test]
    fn gu_a8_window_and_arch_gating() {
        let max = crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS;
        assert_eq!(max, 64);
        for rows in 0..=max + 8 {
            let in_window = (9..=max).contains(&rows);
            // The window is exactly the g32 gate/up family's.
            assert_eq!(
                gu_a8_applies("gfx1201", rows, true, false),
                in_window,
                "rows {rows}"
            );
            assert_eq!(
                gu_a8_applies("gfx1201", rows, true, false),
                Gpu::moe32_gu_applies(1, rows, true),
                "g32 window, rows {rows}"
            );
            // Graph capture / replay record: never.
            assert!(
                !gu_a8_applies("gfx1201", rows, false, false),
                "eager, rows {rows}"
            );
            // Inside the lane row-exact scope the chain is refused.
            assert!(
                !gu_a8_applies("gfx1201", rows, true, true),
                "row-exact scope, rows {rows}"
            );
            for arch in ["gfx1100", "gfx1151", "gfx1200", "gfx942", "gfx1030", ""] {
                assert!(
                    !gu_a8_applies(arch, rows, true, false),
                    "{arch} rows {rows}"
                );
            }
        }
        // The row-gather-sized decode and the singleton few-row window keep the incumbent chain.
        for rows in 0..=8 {
            assert!(!gu_a8_applies("gfx1201", rows, true, false), "rows {rows}");
        }
        assert!(gu_a8_enabled("gfx1201"));
        assert!(!gu_a8_enabled("gfx1151"));
        assert!(!gu_a8_enabled(""));
    }

    /// The Qwen4-35B-A3B generic route (256 experts, top-8, hidden 2048, intermediate 512) is inside the
    /// kernels' launch shapes: the host checks are the only extent constraints (no baked K / M / top-k).
    #[test]
    fn shape_admission_admits_the_35b_geometry() {
        // gate/up M = 2 * 512, K = 2048; down M = 2048, K = 512 (four K128 epochs).
        for grouped_rows in [16, 32, 4096, 16384] {
            assert!(
                ep_a8_gate_up_shape_ok(1024, 2048, grouped_rows, 8),
                "{grouped_rows}"
            );
            assert!(
                ep_a8_down_shape_ok(2048, 512, grouped_rows, 1),
                "{grouped_rows}"
            );
        }
        // an intermediate that is not a multiple of 64 splits no whole CTA of gate rows
        assert!(!ep_a8_gate_up_shape_ok(2 * 480, 2048, 4096, 8));
        assert_eq!(ep_a8_down_reserve_k(512), 512);
    }

    /// The generic-route request: exact gfx1201 with the combine's slot ops, never under an IU4 kill, the key
    /// forcing it on (`true`) or off (`false`) over the default.
    #[test]
    fn generic_request_needs_gfx1201_slot_ops_no_iu4_kill_and_the_key() {
        assert_eq!(
            generic_a8_requested("gfx1201", None, false, true),
            QWEN4_GENERIC_MOE_A8_DEFAULT
        );
        assert!(generic_a8_requested("gfx1201", Some(true), false, true));
        assert!(!generic_a8_requested("gfx1201", Some(false), false, true));
        assert!(!generic_a8_requested("gfx1201", Some(true), true, true));
        assert!(!generic_a8_requested("gfx1201", Some(true), false, false));
        for arch in ["gfx1100", "gfx1151", "gfx1200", "gfx942", ""] {
            assert!(
                !generic_a8_requested(arch, Some(true), false, true),
                "{arch}"
            );
        }
    }

    /// The scratch preflight needs both producers' reservations in the one shared sidecar and refuses an
    /// absent, short or overflowing one.
    #[test]
    fn scratch_preflight_covers_the_larger_sidecar_of_both_producers() {
        // 35B, 4096-row chunk: gate 2048 / 128 * 4096 * 136, down 512 / 128 * 32768 * 136.
        let gate = 2048 / 128 * 4096 * BLOCK_I8_128_BYTES;
        let down = 512 / 128 * 32768 * BLOCK_I8_128_BYTES;
        let need = gate.max(down);
        assert_eq!(ep_a8_scratch_bytes(4096, 8, 2048, 512), Some(need));
        assert!(ep_a8_scratch_ready(Some(need), 4096, 8, 2048, 512));
        assert!(!ep_a8_scratch_ready(Some(need - 1), 4096, 8, 2048, 512));
        assert!(!ep_a8_scratch_ready(None, 4096, 8, 2048, 512));
        assert!(ep_a8_scratch_ready(Some(need), 1, 8, 2048, 512));
        assert_eq!(ep_a8_scratch_bytes(usize::MAX, 8, 2048, 512), None);
        assert!(!ep_a8_scratch_ready(
            Some(usize::MAX),
            usize::MAX,
            8,
            2048,
            512
        ));
    }
}
