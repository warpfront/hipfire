// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Builder-emitted (PeaceMaker) gfx1201 / gfx1100 / gfx1151 twin of the Inkling-2 fused AttnRes
//! mix / RMSNorm / AWQ+FWHT256 producer `inkling2_fz_mix_norm_rot_f32` and its one-row split twin
//! `inkling2_fz_mix_norm_rot_split_f32` (`crates/rdna-compute/src/inkling2_fuse.rs`):
//! `inkling2_fz_mix_norm_rot_pm_<arch>` in the module `inkling2_mix_pm_<arch>`.
//!
//! ## Contract
//!
//! The observable operands are the hipcc kernels' (same tensors, same bits) but the kernarg image is the
//! twin's own flat 484-byte explicit layout for ONE query row (`qr == 1`, grid `[rows, 1, z]`, block 256): the six
//! state pointers @0, `n_states` @48, `query` @56, the 384-byte query-row record (`raw`, `raw_ld`, `n_t`, three
//! 120-byte targets, as hipcc's `FzQRow`) @64, `signs1` @448, `signs2` @456, `rows` @464, `n` @468,
//! `inv_sqrt_n` @472, `mix_eps` @476 and `z_blocks` = `gridDim.z` @480 (`kernarg_segment_size` 488).
//! The host launches one grid per query row (`query` and plain-mode `st.p[0]` already point at that row). One
//! PM kernel serves both hipcc symbols: it deals the `(rot, group)` producer tasks over `gridDim.z` blocks
//! of eight waves like the split twin, and every output element is computed by the same instruction
//! sequence whatever `gridDim.z` is, so the result is bitwise that of the non-split kernel at `z == 1`
//! and of the split kernel at any `z`.
//!
//! Domain (outside it the whole workgroup returns before any memory write):
//! `n == 2304` (Inkling-2 `n_embd`, `FZ_THREADS * FZ_ELEMS`), `0 <= b < rows`, `blockIdx.y == 0`. `n_states` is
//! `0` (plain rows: query row `q` normalizes `st.p[q]` row `b`) or `1..=6` (AttnRes mix of the states,
//! oldest first, against `query` row `q`). Row byte offsets (`b * n * 4`, `b * ld * 4`) stay below 2^32.
//! Per query row: optional `raw` (row stride `raw_ld`), up to three targets, each with optional gamma
//! (null: gamma-less norm), optional `out` (stride `out_ld`) and up to five `(awq, rot)` producers. Rot
//! work needs `signs1` / `signs2`. A null optional pointer is absent; `raw` and `out` are written only by
//! workgroups with `blockIdx.z == 0`.
//!
//! ## Arithmetic (transcribed from the hipcc objects of all three arches; they share one DAG)
//!
//! * mix: per state the sum of squares is `x0*x0` then `fma(xj, xj, acc)` ascending j (thread `t` owns
//!   `i = t + 256 j`), reduced by the HIP tree (`sh[t] += sh[t + s2]`, `s2 = 128..1`, `other + own`);
//!   `inv = 1 / sqrtf(ss / 2304 + mix_eps)`; `acc = fma(x*inv, q, acc)` from `+0`, same tree, `w = tot *
//!   inv_sqrt_n`, softmax (`>` max, `expf(w - mx)`, running sum, division), `y = fma(x*inv, w, acc)` over the
//!   states ascending from `+0`. The mix and the target norm are separate reduction trees.
//! * target norm: `ss` = sum of squares of `y` (same tree); gamma: `rsqrtf(ss / 2304 + eps)`,
//!   `z = (y * gamma) * rms`; gamma-less: `1 / sqrtf(ss / 2304 + eps)`, `z = y * inv`.
//! * AWQ+FWHT256 per group of 256: `(x / awq) * signs1`, three in-lane butterflies, five wave butterflies
//!   (`ds_swizzle` xor 1..16, `tid & str ? p - v : v + p`), `(v * 0.0625) * signs2`.
//!
//! `/` is the correctly rounded `v_div_scale` / `v_rcp` / fma / `v_div_fmas` / `v_div_fixup` expansion,
//! `sqrtf` the hipcc scaled `v_sqrt_f32` +-1 ulp fix-up, `rsqrtf` the scaled `v_rsq_f32`, `expf` the OCML
//! `v_exp_f32` + `v_ldexp_f32` pipeline with its two range selects; none is replaced by an approximation.
//!
//! ## Schedule
//!
//! 256 threads, nine elements per lane, every state of the bank in registers (state `s >= n_states` reads
//! state 0 so its loads are unconditional; its sums are computed and ignored). Cross-wave tree levels 128,
//! 64 and 32 go through LDS (one barrier each, every position written once and read once), the in-wave
//! levels 16..1 through `ds_swizzle`; wave 0 lane 0 publishes the total (one LDS broadcast barrier). The
//! softmax runs redundantly and uniformly in every lane. The producer tasks run in a runtime loop per
//! wave.
use super::common::{lit, mem, op, s, smem, sop, sr, v, vr};
use crate::insn::{Instruction, MemoryClass, Sop};
use crate::lds::Transition;
use crate::plan::Access;
use crate::reg::{Kind, Live, RegRef};
use crate::{Arch, Builder, Emitted, KernargLayout, KernelSpec, RegPlan};

type R = Result<(), String>;

/// Threads per workgroup.
pub const BLOCK: u32 = 256;
/// Explicit kernarg bytes (the host blob).
pub const KERNARG_BYTES: u32 = 484;
/// `kernarg_segment_size` (explicit blob + the hidden block, as hipcc).
pub const KERNARG_SEGMENT_BYTES: u32 = 488;
/// The one supported row width.
pub const N_EMBD: u32 = 2304;
/// Static LDS bytes (trees, broadcasts and the normed-row buffer).
pub const STATIC_LDS: u32 = ROWBUF_BASE + 9216;
/// The kernel-spec id (`peacemaker-isa emit --kernel`).
pub const KERNEL_ID: &str = "inkling2_mix_pm";

pub fn symbol(arch: Arch) -> String {
    format!("inkling2_fz_mix_norm_rot_pm_{}", arch.name())
}
pub fn module(arch: Arch) -> String {
    format!("inkling2_mix_pm_{}", arch.name())
}

/// The kernarg layout: flat, one query row (`qr == 1`), 484 explicit bytes (the last is `gridDim.z`, supplied by
/// the launcher). Every pointer is its own `global_buffer` argument (explicit-pointer ABI, so the offline
/// certifier sees each base): the six state pointers, `query`, the query-row record's `raw` and per target
/// `gamma` / `out` / `awq[5]` / `rot[5]`, `signs1`, `signs2`. All kernarg reads are at static offsets.
pub fn kernargs() -> KernargLayout {
    let mut k = KernargLayout::new(KERNARG_SEGMENT_BYTES);
    for i in 0..6u32 {
        k = k.pointer_access(&format!("st{i}"), 8 * i, Access::ReadOnly);
    }
    k = k
        .hidden("n_states", KA_NSTATES, 4, "by_value")
        .pointer_access("query", KA_QUERY, Access::ReadOnly)
        .pointer_access("raw", KA_QS + QR_RAW, Access::WriteOnly)
        .hidden("raw_ld", KA_QS + QR_RAW_LD, 8, "by_value")
        .hidden("n_t", KA_QS + QR_NT, 8, "by_value");
    for t in 0..3u32 {
        let base = KA_QS + QR_TGT + TG_BYTES * t;
        k = k
            .pointer_access(&format!("t{t}_gamma"), base, Access::ReadOnly)
            .pointer_access(&format!("t{t}_out"), base + 8, Access::WriteOnly)
            .hidden(&format!("t{t}_out_ld"), base + 16, 8, "by_value")
            .hidden(&format!("t{t}_eps"), base + 24, 4, "by_value")
            .hidden(&format!("t{t}_pad"), base + 28, 4, "by_value")
            .hidden(&format!("t{t}_n_rot"), base + 32, 8, "by_value");
        for r in 0..5u32 {
            k = k.pointer_access(
                &format!("t{t}_awq{r}"),
                base + TG_AWQ + 8 * r,
                Access::ReadOnly,
            );
        }
        for r in 0..5u32 {
            k = k.pointer_access(
                &format!("t{t}_rot{r}"),
                base + TG_ROT + 8 * r,
                Access::WriteOnly,
            );
        }
    }
    k.pointer_access("signs1", KA_SIGNS1, Access::ReadOnly)
        .pointer_access("signs2", KA_SIGNS2, Access::ReadOnly)
        .hidden("rows", KA_ROWS, 4, "by_value")
        .hidden("n", KA_ROWS + 4, 4, "by_value")
        .hidden("inv_sqrt_n", KA_ROWS + 8, 4, "by_value")
        .hidden("mix_eps", KA_ROWS + 12, 4, "by_value")
        .hidden("z_blocks", KA_BLOCKS_Z, 4, "by_value")
}

// ---- kernarg offsets -------------------------------------------------------
const KA_NSTATES: u32 = 0x30;
const KA_QUERY: u32 = 0x38;
const KA_QS: u32 = 64;
const KA_SIGNS1: u32 = 448;
const KA_SIGNS2: u32 = 456;
const KA_ROWS: u32 = 464;
const KA_BLOCKS_Z: u32 = 480;
// Within a query row: raw @0, raw_ld @8, n_t @16, target k @24 + 120 k.
const QR_RAW: u32 = 0;
const QR_RAW_LD: u32 = 8;
const QR_NT: u32 = 16;
const QR_TGT: u32 = 24;
const TG_BYTES: u32 = 120;
// Within a target: gamma @0, out @8, out_ld @16, eps @24, n_rot @32, awq[5] @40, rot[5] @80.
const TG_AWQ: u32 = 40;
const TG_ROT: u32 = 80;

// ---- LDS --------------------------------------------------------------------
// One tree set per reduction: levels 128 / 64 / 32 hold `nst * L` floats each (the lanes
// [L, 2L) publish, the lanes [0, L) read), then a broadcast area for the totals.
const T1_BASE: u32 = 0; // mix sum of squares, 6 states
const T2_BASE: u32 = 5408; // mix dot products, 6 states
const T3_BASE: u32 = 10816; // target sum of squares, 1 state
const ROWBUF_BASE: u32 = 11728;
const fn l_off(l: u32) -> u32 {
    // 128 -> 0, 64 -> 128 * 6 * 4, 32 -> (128 + 64) * 6 * 4 (in units of nst = 6; scaled below)
    match l {
        128 => 0,
        64 => 128,
        _ => 192,
    }
}

// ---- VGPRs ------------------------------------------------------------------
const V_TID: u8 = 0;
const V_T4: u8 = 1; // tid * 4
const V_L32: u8 = 2; // (tid & 31) * 32
const V_AD128: u8 = 3; // (tid & 127) * 4
const V_AD64: u8 = 4; // (tid & 63) * 4
const V_AD32: u8 = 5; // (tid & 31) * 4
const V_ZERO: u8 = 6;
const V_WAVE: u8 = 7;
const V_N: u8 = 8; // 2304.0f
const V_X0: u8 = 9; // x[s][j] = 9 + 9 s + j  (9..62)
const V_Q0: u8 = 63; // query / z (63..71)
const V_Y0: u8 = 72; // y (72..80)
const V_ACC0: u8 = 81; // acc[s] (81..86)
const V_INV0: u8 = 87; // inv[s] (87..92)
const V_W0: u8 = 93; // w[s] (93..98)
const V_T0: u8 = 99; // scratch (99..113)
const V_G0: u8 = 114; // gamma (114..122)
const V_A0: u8 = 128; // 8 values + 1 spare (128..136)
const V_S1: u8 = 137; // signs1 (137..144)
const V_S2: u8 = 145; // signs2 (145..152)
const V_P0: u8 = 153; // swizzle results (153..160)
const V_END: u8 = 168;

// ---- SGPRs ------------------------------------------------------------------
const KARG: u8 = 0;
const S_ROWS: u8 = 16; // rows, n, inv_sqrt_n, mix_eps (one b128)
const S_N: u8 = 17;
const S_ISQ: u8 = 18;
const S_MEPS: u8 = 19;
const S_NST: u8 = 20;
const S_B: u8 = 21;
const S_Q: u8 = 22;
const S_Z: u8 = 23;
const S_ZN: u8 = 24;
const S_WAVE: u8 = 25;
const S_ROWB: u8 = 26; // b * 9216
const S_QP: u8 = KARG; // the query-row record is read at kernarg + 64 (query row 0: blockIdx.y == 0)
const S_P0: u8 = 32; // six state pointer pairs (32..43)
const S_T0: u8 = 44; // pair scratch
const S_T1: u8 = 46; // pair scratch
const S_QRY: u8 = 48; // pair
const S_RAW: u8 = 50; // pair
const S_RAWLD: u8 = 52;
const S_NT: u8 = 53;
const S_TG: u8 = 56; // gamma(2) out(2) out_ld(2) eps pad (b256)
const S_NROT: u8 = 64; // pair
const S_S1: u8 = 66; // pair
const S_S2: u8 = 68; // pair
const S_TASK: u8 = 70;
const S_TASKS: u8 = 71;
const S_STRIDE: u8 = 72;
const S_R: u8 = 73;
const S_G: u8 = 74;
const S_A: u8 = 75;
const S_OFF: u8 = 77;
const S_AWQ: u8 = 78; // pair
const S_ROT: u8 = 80; // pair
const S_MASK: u8 = 82; // five lane masks 82..86
const S_M0: u8 = 88;
const S_M1: u8 = 89;
const S_K: u8 = 90;
const S_END: u8 = 104;

const NSTATES: u8 = 6;
const J: u8 = 9;

fn xreg(st: u8, j: u8) -> u8 {
    V_X0 + st * J + j
}

// ---- labels -----------------------------------------------------------------
struct Lab(u32);
impl Lab {
    fn next(&mut self, what: &str) -> String {
        self.0 += 1;
        format!(".Lmix_{what}_{}", self.0)
    }
}

// ---- generic instruction helpers ---------------------------------------------
fn operands(text: &str) -> Vec<&str> {
    let Some((_, rest)) = text.split_once(' ') else {
        return vec![];
    };
    let mut out = Vec::new();
    let (mut depth, mut from) = (0i32, 0usize);
    for (i, c) in rest.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(rest[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(rest[from..].trim());
    out
}

fn reg_operand(o: &str) -> Vec<RegRef> {
    let mut o = o.trim();
    o = o.strip_prefix('-').unwrap_or(o);
    if let Some(inner) = o.strip_prefix('|').and_then(|r| r.strip_suffix('|')) {
        o = inner;
    }
    let kind = match o.as_bytes().first() {
        Some(b'v') => Kind::V,
        Some(b's') => Kind::S,
        _ => return vec![],
    };
    let rest = &o[1..];
    let (first, last) =
        if let Some(range) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            let Some((a, z)) = range.split_once(':') else {
                return vec![];
            };
            let (Ok(a), Ok(z)) = (a.parse::<u8>(), z.parse::<u8>()) else {
                return vec![];
            };
            (a, z)
        } else {
            let Ok(n) = rest.parse::<u8>() else {
                return vec![];
            };
            (n, n)
        };
    (first..=last)
        .map(|base| RegRef { kind, base, len: 1 })
        .collect()
}

/// `(defs, uses)`: the first operand is the destination (`v_fmac` also reads it), every other register
/// operand is a use; `vcc_lo` / `null` / `exec_lo` are untracked.
fn derive(text: &str) -> (Vec<RegRef>, Vec<RegRef>) {
    let m = text.split_whitespace().next().unwrap_or("");
    let (mut defs, mut uses) = (Vec::new(), Vec::new());
    for (i, o) in operands(text).iter().enumerate() {
        let regs = reg_operand(o);
        if i == 0 {
            if m.starts_with("v_fmac_") {
                uses.extend(&regs);
            }
            defs.extend(regs);
        } else {
            uses.extend(regs);
        }
    }
    (defs, uses)
}

/// One VALU / SALU instruction whose registers are read off its text.
fn a(b: &mut Builder, text: impl Into<String>) -> R {
    let text = text.into();
    let (defs, uses) = derive(&text);
    op(b, text, &defs, &uses)
}

/// `s_cmp_*` (reads only).
fn cmp(b: &mut Builder, text: String, uses: &[u8]) -> R {
    op(
        b,
        text,
        &[],
        &uses.iter().map(|&n| s(n)).collect::<Vec<_>>(),
    )
}

fn br(b: &mut Builder, text: String) -> R {
    b.control(Instruction::new(text, vec![], vec![]))
}

/// `global_load_b32 v{dst}, v{voff}, s[base:base+1] offset:imm`.
fn gld(b: &mut Builder, dst: u8, voff: u8, base: u8, imm: u32) -> R {
    mem(
        b,
        format!(
            "global_load_b32 v{dst}, v{voff}, s[{base}:{}]{}",
            base + 1,
            off_text(imm)
        ),
        &[v(dst)],
        &[v(voff), sr(base, 2)],
        MemoryClass::VmemLoad,
    )
}

fn gst(b: &mut Builder, data: u8, voff: u8, base: u8, imm: u32) -> R {
    mem(
        b,
        format!(
            "global_store_b32 v{voff}, v{data}, s[{base}:{}]{}",
            base + 1,
            off_text(imm)
        ),
        &[],
        &[v(voff), v(data), sr(base, 2)],
        MemoryClass::VmemStore,
    )
}

fn off_text(imm: u32) -> String {
    if imm == 0 {
        String::new()
    } else {
        format!(" offset:{imm}")
    }
}

/// `dst:dst+1 = src:src+1 + x` (`x` a 32-bit SGPR byte count).
fn padd(b: &mut Builder, dst: u8, src: u8, x: u8) -> R {
    let ar = b.spec.arch;
    sop(
        b,
        format!("{} s{dst}, s{src}, s{x}", super::common::s_add_u32(ar)),
        &[dst],
        &[src, x],
    )?;
    sop(
        b,
        format!(
            "{} s{}, s{}, 0",
            super::common::s_addc_u32(ar),
            dst + 1,
            src + 1
        ),
        &[dst + 1],
        &[src + 1],
    )
}

/// `dst:dst+1 = src:src+1 + imm`.
fn padd_imm(b: &mut Builder, dst: u8, src: u8, imm: u32) -> R {
    let ar = b.spec.arch;
    sop(
        b,
        format!(
            "{} s{dst}, s{src}, {}",
            super::common::s_add_u32(ar),
            lit(imm)
        ),
        &[dst],
        &[src],
    )?;
    sop(
        b,
        format!(
            "{} s{}, s{}, 0",
            super::common::s_addc_u32(ar),
            dst + 1,
            src + 1
        ),
        &[dst + 1],
        &[src + 1],
    )
}

/// The producers' pointer tables of a target in SGPRs (loaded with static kernarg offsets, inside the plan's
/// 8-SGPR blocks): `awq[0..4]` at 32..40 (b256), `rot[0..4]` at 40..48 (b256), `awq[4]` at 48, `rot[4]` at 50. The
/// state pointers, query pointer and `raw` they overlay are dead once the targets start (s52/s53 stay intact).
const TBL_AWQ: u8 = 32;
const TBL_ROT: u8 = 40;
const TBL_AWQ4: u8 = 48;
const TBL_ROT4: u8 = 50;
const fn tbl_awq(r: usize) -> u8 {
    if r < 4 {
        TBL_AWQ + 2 * r as u8
    } else {
        TBL_AWQ4
    }
}
const fn tbl_rot(r: usize) -> u8 {
    if r < 4 {
        TBL_ROT + 2 * r as u8
    } else {
        TBL_ROT4
    }
}
fn ds_st(b: &mut Builder, slot: usize, addr: u8, data: u8, imm: u32) -> R {
    b.ds_store(
        slot,
        Instruction::new(
            format!("ds_store_b32 v{addr}, v{data}{}", off_text(imm)),
            vec![],
            vec![v(addr), v(data)],
        )
        .memory(MemoryClass::DsStore),
    )
}

fn ds_ld(b: &mut Builder, slot: usize, dst: u8, addr: u8, imm: u32) -> R {
    b.ds_load(
        slot,
        Instruction::new(
            format!("ds_load_b32 v{dst}, v{addr}{}", off_text(imm)),
            vec![v(dst)],
            vec![v(addr)],
        )
        .memory(MemoryClass::DsLoad),
    )
}

fn ds_ld128(b: &mut Builder, slot: usize, dst: u8, addr: u8, imm: u32) -> R {
    b.ds_load(
        slot,
        Instruction::new(
            format!(
                "ds_load_b128 v[{dst}:{}], v{addr}{}",
                dst + 3,
                off_text(imm)
            ),
            vec![vr(dst, 4)],
            vec![v(addr)],
        )
        .memory(MemoryClass::DsLoad),
    )
}

/// `v{dst} = ds_swizzle(v{src}, xor mask)`.
fn swz(b: &mut Builder, dst: u8, src: u8, xor: u32) -> R {
    b.ds_crosslane(
        Instruction::new(
            format!("ds_swizzle_b32 v{dst}, v{src} offset:swizzle(SWAP,{xor})"),
            vec![v(dst)],
            vec![v(src)],
        )
        .memory(MemoryClass::DsLoad),
    )
}

fn vmov(b: &mut Builder, dst: u8, imm: &str) -> R {
    a(b, format!("v_mov_b32_e32 v{dst}, {imm}"))
}

// ---- exact math --------------------------------------------------------------
/// IEEE `dst = num / den` (hipcc `__fdiv_rn`), op for op. `num` / `den` are operand texts, `uses` their
/// registers; `t` five scratch VGPRs (`dst` may alias `num` / `den`: it is written last). Uses VCC.
fn fdiv(b: &mut Builder, dst: u8, num: &str, den: &str, uses: &[RegRef], t: [u8; 5]) -> R {
    let [sc, r, q, e, e2] = t;
    let gfx12 = b.spec.arch.gfx12();
    op(
        b,
        format!("v_div_scale_f32 v{sc}, null, {den}, {den}, {num}"),
        &[v(sc)],
        uses,
    )?;
    a(b, format!("v_rcp_f32_e32 v{r}, v{sc}"))?;
    op(
        b,
        format!("v_fma_f32 v{e}, -v{sc}, v{r}, 1.0"),
        &[v(e)],
        &[v(sc), v(r)],
    )?;
    a(b, format!("v_fmac_f32_e32 v{r}, v{e}, v{r}"))?;
    op(
        b,
        format!("v_div_scale_f32 v{e}, vcc_lo, {num}, {den}, {num}"),
        &[v(e)],
        uses,
    )?;
    a(b, format!("v_mul_f32_e32 v{q}, v{e}, v{r}"))?;
    op(
        b,
        format!("v_fma_f32 v{e2}, -v{sc}, v{q}, v{e}"),
        &[v(e2)],
        &[v(sc), v(q), v(e)],
    )?;
    a(b, format!("v_fmac_f32_e32 v{q}, v{e2}, v{r}"))?;
    op(
        b,
        format!("v_fma_f32 v{sc}, -v{sc}, v{q}, v{e}"),
        &[v(sc)],
        &[v(sc), v(q), v(e)],
    )?;
    if gfx12 {
        op(b, "s_wait_alu depctr_va_vcc(0)", &[], &[])?;
    }
    op(
        b,
        format!("v_div_fmas_f32 v{sc}, v{sc}, v{r}, v{q}"),
        &[v(sc)],
        &[v(sc), v(r), v(q)],
    )?;
    let mut fix = vec![v(sc)];
    fix.extend_from_slice(uses);
    op(
        b,
        format!("v_div_fixup_f32 v{dst}, v{sc}, {den}, {num}"),
        &[v(dst)],
        &fix,
    )
}

fn fdiv_vv(b: &mut Builder, dst: u8, num: u8, den: u8, t: [u8; 5]) -> R {
    fdiv(
        b,
        dst,
        &format!("v{num}"),
        &format!("v{den}"),
        &[v(num), v(den)],
        t,
    )
}

/// `dst = 1 / den`.
fn rcp_rn(b: &mut Builder, dst: u8, den: u8, t: [u8; 5]) -> R {
    fdiv(b, dst, "1.0", &format!("v{den}"), &[v(den)], t)
}

/// hipcc `sqrtf(x)` (scale below 2^-96, `v_sqrt_f32`, +-1 ulp residual fix-up, class select).
/// `t` six scratch VGPRs, `m` two lane-mask SGPRs. `dst` may alias `x`.
fn sqrtf_rn(b: &mut Builder, dst: u8, x: u8, t: [u8; 6], m: [u8; 2]) -> R {
    let [t0, t1, t2, t3, t4, t5] = t;
    let [m0, m1] = m;
    a(b, format!("v_mul_f32_e32 v{t0}, 0x4f800000, v{x}"))?;
    a(b, format!("v_cmp_gt_f32_e64 s{m0}, 0xf800000, v{x}"))?;
    a(b, format!("v_cndmask_b32_e64 v{t0}, v{x}, v{t0}, s{m0}"))?;
    a(b, format!("v_sqrt_f32_e32 v{t1}, v{t0}"))?;
    a(b, format!("v_add_nc_u32_e32 v{t2}, -1, v{t1}"))?;
    a(b, format!("v_add_nc_u32_e32 v{t3}, 1, v{t1}"))?;
    a(b, format!("v_fma_f32 v{t4}, -v{t2}, v{t1}, v{t0}"))?;
    a(b, format!("v_fma_f32 v{t5}, -v{t3}, v{t1}, v{t0}"))?;
    a(b, format!("v_cmp_ge_f32_e64 s{m1}, 0, v{t4}"))?;
    a(b, format!("v_cndmask_b32_e64 v{t1}, v{t1}, v{t2}, s{m1}"))?;
    a(b, format!("v_cmp_lt_f32_e64 s{m1}, 0, v{t5}"))?;
    a(b, format!("v_cndmask_b32_e64 v{t1}, v{t1}, v{t3}, s{m1}"))?;
    a(b, format!("v_mul_f32_e32 v{t2}, 0x37800000, v{t1}"))?;
    a(b, format!("v_cndmask_b32_e64 v{t1}, v{t1}, v{t2}, s{m0}"))?;
    a(b, format!("v_cmp_class_f32_e64 s{m1}, v{t0}, 0x260"))?;
    a(b, format!("v_cndmask_b32_e64 v{dst}, v{t1}, v{t0}, s{m1}"))
}

/// hipcc `rsqrtf(x)`. `t` two scratch VGPRs, `m` one lane mask. `dst` may alias `x`.
fn rsqrtf_rn(b: &mut Builder, dst: u8, x: u8, t: [u8; 2], m: u8) -> R {
    let [t0, t1] = t;
    a(b, format!("v_cmp_gt_f32_e64 s{m}, 0x800000, v{x}"))?;
    a(b, format!("v_mul_f32_e32 v{t0}, 0x4b800000, v{x}"))?;
    a(b, format!("v_cndmask_b32_e64 v{t0}, v{x}, v{t0}, s{m}"))?;
    a(b, format!("v_rsq_f32_e32 v{t0}, v{t0}"))?;
    a(b, format!("v_mul_f32_e32 v{t1}, 0x45800000, v{t0}"))?;
    a(b, format!("v_cndmask_b32_e64 v{dst}, v{t0}, v{t1}, s{m}"))
}

/// hipcc `expf(x)` (OCML: `x * log2e` split into hi/lo, `v_exp_f32`, `v_ldexp_f32`, underflow / overflow
/// selects). `t` four scratch VGPRs, `m` one lane mask. `dst` may alias `x`.
fn expf_rn(b: &mut Builder, dst: u8, x: u8, t: [u8; 4], m: u8) -> R {
    let [t0, t1, t2, t3] = t;
    a(b, format!("v_mul_f32_e32 v{t0}, 0x3fb8aa3b, v{x}"))?;
    a(b, format!("v_xor_b32_e32 v{t1}, 0x80000000, v{t0}"))?;
    a(b, format!("v_rndne_f32_e32 v{t2}, v{t0}"))?;
    a(b, format!("v_fmac_f32_e32 v{t1}, 0x3fb8aa3b, v{x}"))?;
    a(b, format!("v_sub_f32_e32 v{t0}, v{t0}, v{t2}"))?;
    a(b, format!("v_fmac_f32_e32 v{t1}, 0x32a5705f, v{x}"))?;
    a(b, format!("v_cvt_i32_f32_e32 v{t2}, v{t2}"))?;
    a(b, format!("v_add_f32_e32 v{t0}, v{t0}, v{t1}"))?;
    a(b, format!("v_exp_f32_e32 v{t0}, v{t0}"))?;
    a(b, format!("v_ldexp_f32 v{t3}, v{t0}, v{t2}"))?;
    a(b, format!("v_cmp_ngt_f32_e64 s{m}, 0xc2ce8ed0, v{x}"))?;
    a(b, format!("v_cndmask_b32_e64 v{t3}, 0, v{t3}, s{m}"))?;
    a(b, format!("v_cmp_nlt_f32_e64 s{m}, 0x42b17218, v{x}"))?;
    a(
        b,
        format!("v_cndmask_b32_e64 v{dst}, 0x7f800000, v{t3}, s{m}"),
    )
}

// ---- global row access -------------------------------------------------------
/// Nine loads (`i = t + 256 j`) from the row at `ptr` into `dst(j)`; `tmp` a scratch pair. A gfx11
/// global offset reaches +-4 KiB, so the row is rebased every four elements.
fn rows_load(b: &mut Builder, ptr: u8, tmp: u8, dst: impl Fn(u8) -> u8) -> R {
    for g in 0..3u8 {
        let base = if g == 0 {
            ptr
        } else {
            padd_imm(b, tmp, ptr, 4096 * u32::from(g))?;
            tmp
        };
        for jj in 0..4u8 {
            let j = 4 * g + jj;
            if j < J {
                gld(b, dst(j), V_T4, base, 1024 * u32::from(jj))?;
            }
        }
    }
    Ok(())
}

fn rows_store(b: &mut Builder, ptr: u8, tmp: u8, src: impl Fn(u8) -> u8) -> R {
    for g in 0..3u8 {
        let base = if g == 0 {
            ptr
        } else {
            padd_imm(b, tmp, ptr, 4096 * u32::from(g))?;
            tmp
        };
        for jj in 0..4u8 {
            let j = 4 * g + jj;
            if j < J {
                gst(b, src(j), V_T4, base, 1024 * u32::from(jj))?;
            }
        }
    }
    Ok(())
}

/// `dst:dst+1 = base:base+1 + ((b * ld) << 2)`: the row of an `[rows, ld]` f32 output.
fn row_ptr(b: &mut Builder, dst: u8, base: u8, ld: u8) -> R {
    sop(
        b,
        format!("s_mul_i32 s{S_A}, s{S_B}, s{ld}"),
        &[S_A],
        &[S_B, ld],
    )?;
    sop(b, format!("s_lshl_b32 s{S_A}, s{S_A}, 2"), &[S_A], &[S_A])?;
    padd(b, dst, base, S_A)
}

// ---- LDS reduction trees -----------------------------------------------------
/// Slots of one tree set (`nst` states).
struct Tree {
    base: u32,
    nst: u8,
    l128: usize,
    l64: usize,
    l32: usize,
    tot: usize,
}
/// Declare the slots of the tree at `base` for `nst` states.
fn declare_tree(b: &mut Builder, name: &str, base: u32, nst: u8) -> Result<Tree, String> {
    let n = u32::from(nst);
    let l128 = b.lds_slot(&format!("{name}_l128"), base, 128 * 4 * n)?;
    let l64 = b.lds_slot(&format!("{name}_l64"), base + 128 * 4 * n, 64 * 4 * n)?;
    let l32 = b.lds_slot(&format!("{name}_l32"), base + 192 * 4 * n, 32 * 4 * n)?;
    let tot = b.lds_slot(
        &format!("{name}_tot"),
        base + 224 * 4 * n,
        16 * ((n * 4 + 15) / 16),
    )?;
    Ok(Tree {
        base,
        nst,
        l128,
        l64,
        l32,
        tot,
    })
}

/// Sum the per-lane `acc[st]` (`V_ACC0 + st`, st < nst) over the 256 threads in the HIP tree order and
/// leave the totals in `V_ACC0 + st` of every lane's... wave 0 lane 0, then broadcast them to `dst[st]` in
/// every lane (`dst(st)`).
fn tree(b: &mut Builder, lab: &mut Lab, t: &Tree, dst: impl Fn(u8) -> u8) -> R {
    let n = u32::from(t.nst);
    for (l, slot, addr) in [
        (128u32, t.l128, V_AD128),
        (64, t.l64, V_AD64),
        (32, t.l32, V_AD32),
    ] {
        let lo = l / 32;
        let hi = 2 * l / 32;
        let base = t.base + l_off(l) * 4 * n;
        // Lanes [l, 2l) publish; their waves are lo..hi.
        let end = lab.next("lvl");
        cmp(b, format!("s_cmp_lt_u32 s{S_WAVE}, {lo}"), &[S_WAVE])?;
        br(b, format!("s_cbranch_scc1 {end}"))?;
        cmp(b, format!("s_cmp_ge_u32 s{S_WAVE}, {hi}"), &[S_WAVE])?;
        br(b, format!("s_cbranch_scc1 {end}"))?;
        for st in 0..t.nst {
            ds_st(b, slot, addr, V_ACC0 + st, base + u32::from(st) * l * 4)?;
        }
        b.label(&end)?;
        b.barrier(&[Transition::Ready(slot)])?;
        for st in 0..t.nst {
            ds_ld(b, slot, V_T0 + st, addr, base + u32::from(st) * l * 4)?;
        }
        for st in 0..t.nst {
            a(
                b,
                format!("v_add_f32_e32 v{0}, v{1}, v{0}", V_ACC0 + st, V_T0 + st),
            )?;
        }
    }
    // In-wave levels 16..1: lane t < s2 adds lane t + s2 = t ^ s2.
    for xor in [16u32, 8, 4, 2, 1] {
        for st in 0..t.nst {
            swz(b, V_T0 + st, V_ACC0 + st, xor)?;
        }
        for st in 0..t.nst {
            a(
                b,
                format!("v_add_f32_e32 v{0}, v{1}, v{0}", V_ACC0 + st, V_T0 + st),
            )?;
        }
    }
    // Wave 0 publishes lane 0's totals; every lane reads them back.
    let end = lab.next("tot");
    cmp(b, format!("s_cmp_lg_u32 s{S_WAVE}, 0"), &[S_WAVE])?;
    br(b, format!("s_cbranch_scc1 {end}"))?;
    let tbase = t.base + 224 * 4 * n;
    for st in 0..t.nst {
        a(b, format!("v_readfirstlane_b32 s{S_K}, v{}", V_ACC0 + st))?;
        a(b, format!("v_mov_b32_e32 v{}, s{S_K}", V_T0 + st))?;
        ds_st(b, t.tot, V_ZERO, V_T0 + st, tbase + u32::from(st) * 4)?;
    }
    b.label(&end)?;
    b.barrier(&[Transition::Ready(t.tot)])?;
    for st in 0..t.nst {
        ds_ld(b, t.tot, dst(st), V_ZERO, tbase + u32::from(st) * 4)?;
    }
    // Retire after the next barrier of the kernel (the slots are never rewritten).
    Ok(())
}

// ---- the kernel --------------------------------------------------------------
fn plan(arch: Arch, ids: [u8; 3]) -> Result<RegPlan, String> {
    let mut p = RegPlan::new(u16::from(V_END), u16::from(S_END))?;
    for base in (0u8..V_END).step_by(8) {
        p.add_range(&format!("v_blk{base}"), Kind::V, base, 8, Live::Whole)?;
    }
    p.add_range("kernarg_ptr", Kind::S, KARG, 2, Live::Whole)?;
    if !arch.gfx12() {
        for (name, n) in ["wg_x_in", "wg_y_in", "wg_z_in"].into_iter().zip(ids) {
            p.add_range(name, Kind::S, n, 1, Live::Whole)?;
        }
    }
    for base in (16u8..S_END).step_by(8) {
        p.add_range(&format!("s_blk{base}"), Kind::S, base, 8, Live::Whole)?;
    }
    Ok(p)
}

pub fn emit(arch: Arch) -> Result<Emitted, String> {
    if !matches!(arch, Arch::Gfx1100 | Arch::Gfx1151 | Arch::Gfx1201) {
        return Err(format!("inkling2_mix: not built for {}", arch.name()));
    }
    let kspec = KernelSpec {
        kernel_id: KERNEL_ID.into(),
        variant: "fz_mix_norm_rot".into(),
        arch,
        symbol: symbol(arch),
        kernargs: kernargs(),
        user_sgpr_count: 2,
        system_sgpr_workgroup_id_y: true,
        workgroup_size: BLOCK as u16,
        group_segment_fixed_size: STATIC_LDS,
        wave32: true,
        cu_mode: false,
    };
    let ids = kspec.workgroup_ids(true)?;
    let sgpr_ids = match (ids.x, ids.y) {
        (crate::arch::WgIdSource::Sgpr(x), crate::arch::WgIdSource::Sgpr(y)) => [x, y, y + 1],
        _ => [0, 0, 0],
    };
    let mut b = Builder::new(kspec, plan(arch, sgpr_ids)?);
    b.enable_workgroup_id_z();
    b.enable_delay_alu();
    let mut lab = Lab(0);
    let t1 = declare_tree(&mut b, "t1", T1_BASE, NSTATES)?;
    let t2 = declare_tree(&mut b, "t2", T2_BASE, NSTATES)?;
    let t3 = declare_tree(&mut b, "t3", T3_BASE, 1)?;
    let rowbuf = b.lds_slot("rowbuf", ROWBUF_BASE, 9216)?;
    kernel(&mut b, arch, sgpr_ids, &mut lab, [&t1, &t2, &t3], rowbuf)?;
    // The builder's linear ledger only follows the preceding instruction across raw branches (the z > 0 skips
    // of the raw / out stores); the CFG verifier checks every use has its wait on every path.
    b.verify_waits()
        .map_err(|e| format!("inkling2_mix {}: wait verification: {e}", arch.name()))?;
    b.finish()
}

/// The single-symbol module `inkling2_mix_pm_<arch>`.
pub fn emit_module(
    arch: Arch,
) -> Result<(Vec<Emitted>, String, super::iu4_gemm::ModuleProof), String> {
    let emitted = vec![emit(arch)?];
    let (text, proof) = super::iu4_gemm::module(&emitted, &module(arch))?;
    Ok((emitted, text, proof))
}

/// The kernel as one assembled code object for `arch`.
pub fn emit_elf(arch: Arch) -> Result<Vec<u8>, String> {
    let e = emit(arch)?;
    crate::native::assemble(&e.s_text, arch)
}

fn kernel(
    b: &mut Builder,
    arch: Arch,
    ids: [u8; 3],
    lab: &mut Lab,
    trees: [&Tree; 3],
    rowbuf: usize,
) -> R {
    let [t1, t2, t3] = trees;
    let exit = lab.next("exit");
    // ---- prologue: scalars, guards, lane constants
    smem(b, S_ROWS, 4, KARG, KA_ROWS)?;
    smem(b, S_NST, 1, KARG, KA_NSTATES)?;
    smem(b, S_ZN, 1, KARG, KA_BLOCKS_Z)?;
    if arch.gfx12() {
        sop(b, format!("s_mov_b32 s{S_B}, ttmp9"), &[S_B], &[])?;
        sop(b, format!("s_and_b32 s{S_Q}, ttmp7, 0xffff"), &[S_Q], &[])?;
        sop(b, format!("s_lshr_b32 s{S_Z}, ttmp7, 16"), &[S_Z], &[])?;
    } else {
        sop(
            b,
            format!("s_mov_b32 s{S_B}, s{}", ids[0]),
            &[S_B],
            &[ids[0]],
        )?;
        sop(
            b,
            format!("s_mov_b32 s{S_Q}, s{}", ids[1]),
            &[S_Q],
            &[ids[1]],
        )?;
        sop(
            b,
            format!("s_mov_b32 s{S_Z}, s{}", ids[2]),
            &[S_Z],
            &[ids[2]],
        )?;
    }
    cmp(b, format!("s_cmp_ge_i32 s{S_B}, s{S_ROWS}"), &[S_B, S_ROWS])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(b, format!("s_cmp_lg_u32 s{S_N}, {}", lit(N_EMBD)), &[S_N])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(b, format!("s_cmp_gt_u32 s{S_Q}, 0"), &[S_Q])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    // b * 9216 row bytes; kernarg + 384 q.
    sop(
        b,
        format!("s_mul_i32 s{S_ROWB}, s{S_B}, {}", lit(9216)),
        &[S_ROWB],
        &[S_B],
    )?;
    a(b, format!("v_lshlrev_b32_e32 v{V_T4}, 2, v{V_TID}"))?;
    a(b, format!("v_and_b32_e32 v{V_L32}, 31, v{V_TID}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_L32}, 5, v{V_L32}"))?;
    a(b, format!("v_and_b32_e32 v{V_AD128}, 0x7f, v{V_TID}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_AD128}, 2, v{V_AD128}"))?;
    a(b, format!("v_and_b32_e32 v{V_AD64}, 63, v{V_TID}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_AD64}, 2, v{V_AD64}"))?;
    a(b, format!("v_and_b32_e32 v{V_AD32}, 31, v{V_TID}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_AD32}, 2, v{V_AD32}"))?;
    vmov(b, V_ZERO, "0")?;
    vmov(b, V_N, "0x45100000")?;
    a(b, format!("v_lshrrev_b32_e32 v{V_WAVE}, 5, v{V_TID}"))?;
    a(b, format!("v_readfirstlane_b32 s{S_WAVE}, v{V_WAVE}"))?;
    for st in 0..NSTATES {
        vmov(b, V_ACC0 + st, "0")?;
    }
    // ---- y: plain rows or the AttnRes mix
    let plain = lab.next("plain");
    let ydone = lab.next("ydone");
    cmp(b, format!("s_cmp_eq_u32 s{S_NST}, 0"), &[S_NST])?;
    br(b, format!("s_cbranch_scc1 {plain}"))?;
    mix(b, lab, [t1, t2])?;
    br(b, format!("s_branch {ydone}"))?;
    b.label(&plain)?;
    // plain: y = row b of st.p[q]
    smem(b, S_P0, 2, KARG, 0)?;
    padd(b, S_P0, S_P0, S_ROWB)?;
    rows_load(b, S_P0, S_T0, |j| V_Y0 + j)?;
    b.wait_all()?;
    b.label(&ydone)?;
    // ---- raw + targets
    smem(b, S_RAW, 2, S_QP, KA_QS + QR_RAW)?;
    smem(b, S_RAWLD, 1, S_QP, KA_QS + QR_RAW_LD)?;
    smem(b, S_NT, 1, S_QP, KA_QS + QR_NT)?;
    // The `noraw` skip below bypasses the z == 0 block's waits: n_t, raw and raw_ld must be in the SGPRs
    // before any path reads them (a z > 0 workgroup otherwise read n_t unloaded and could skip all targets).
    b.wait_all()?;
    // raw (z == 0 only)
    let noraw = lab.next("noraw");
    cmp(b, format!("s_cmp_lg_u32 s{S_Z}, 0"), &[S_Z])?;
    br(b, format!("s_cbranch_scc1 {noraw}"))?;
    cmp(
        b,
        format!("s_cmp_eq_u64 s[{S_RAW}:{}], 0", S_RAW + 1),
        &[S_RAW, S_RAW + 1],
    )?;
    br(b, format!("s_cbranch_scc1 {noraw}"))?;
    row_ptr(b, S_T1, S_RAW, S_RAWLD)?;
    rows_store(b, S_T1, S_T0, |j| V_Y0 + j)?;
    b.wait_all()?;
    b.label(&noraw)?;
    let done = lab.next("done");
    cmp(b, format!("s_cmp_eq_u32 s{S_NT}, 0"), &[S_NT])?;
    br(b, format!("s_cbranch_scc1 {done}"))?;
    // ss of y -> tree3 -> ssn = ss / n
    a(b, format!("v_mul_f32_e32 v{V_ACC0}, v{V_Y0}, v{V_Y0}"))?;
    for j in 1..J {
        a(
            b,
            format!("v_fma_f32 v{0}, v{1}, v{1}, v{0}", V_ACC0, V_Y0 + j),
        )?;
    }
    tree(b, lab, t3, |_| V_T0)?;
    // V_T0 = ss; V_INV0 = ss / n (kept for every target)
    fdiv_vv(
        b,
        V_INV0,
        V_T0,
        V_N,
        [V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4, V_T0 + 5],
    )?;
    // The tree slots are final; retire them with the first target barrier below.
    for k in 0..3u32 {
        target(b, lab, k, rowbuf, [t1, t2, t3])?;
    }
    b.label(&done)?;
    b.wait_all()?;
    b.control(Sop::End.encode(arch)?)?;
    b.label(&exit)?;
    b.control(Sop::End.encode(arch)?)
}

/// The AttnRes mix: `y` (V_Y0..) from the states against the query row. States `>= n_states` read state 0
/// (their sums are ignored).
fn mix(b: &mut Builder, lab: &mut Lab, trees: [&Tree; 2]) -> R {
    let [t1, t2] = trees;
    // pointers: state s (row b), clamped to state 0 beyond n_states
    for st in 0..NSTATES {
        smem(b, S_P0 + 2 * st, 2, KARG, 8 * u32::from(st))?;
    }
    smem(b, S_QRY, 2, KARG, KA_QUERY)?;
    for st in 1..NSTATES {
        cmp(b, format!("s_cmp_le_u32 s{S_NST}, {st}"), &[S_NST])?;
        let p = S_P0 + 2 * st;
        sop(
            b,
            format!(
                "s_cselect_b64 s[{p}:{}], s[{S_P0}:{}], s[{p}:{}]",
                p + 1,
                S_P0 + 1,
                p + 1
            ),
            &[p, p + 1],
            &[S_P0, S_P0 + 1, p, p + 1],
        )?;
    }
    for st in 0..NSTATES {
        let p = S_P0 + 2 * st;
        padd(b, p, p, S_ROWB)?;
    }
    for st in 0..NSTATES {
        rows_load(b, S_P0 + 2 * st, S_T0, |j| xreg(st, j))?;
    }
    rows_load(b, S_QRY, S_T0, |j| V_Q0 + j)?;
    // sum of squares per state
    for st in 0..NSTATES {
        let acc = V_ACC0 + st;
        a(b, format!("v_mul_f32_e32 v{acc}, v{0}, v{0}", xreg(st, 0)))?;
        for j in 1..J {
            a(
                b,
                format!("v_fma_f32 v{acc}, v{0}, v{0}, v{acc}", xreg(st, j)),
            )?;
        }
    }
    tree(b, lab, t1, |st| V_INV0 + st)?;
    // inv[s] = 1 / sqrtf(tot / n + mix_eps)
    let tt = [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4];
    for st in 0..NSTATES {
        let inv = V_INV0 + st;
        fdiv_vv(b, inv, inv, V_N, tt)?;
        a(b, format!("v_add_f32_e32 v{inv}, s{S_MEPS}, v{inv}"))?;
        sqrtf_rn(
            b,
            inv,
            inv,
            [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4, V_T0 + 5],
            [S_M0, S_M1],
        )?;
        rcp_rn(b, inv, inv, tt)?;
    }
    // dot products: acc[s] = fma(x*inv, q, acc) from +0
    for st in 0..NSTATES {
        let acc = V_ACC0 + st;
        vmov(b, acc, "0")?;
        for j in 0..J {
            a(
                b,
                format!("v_mul_f32_e32 v{V_T0}, v{}, v{}", xreg(st, j), V_INV0 + st),
            )?;
            a(
                b,
                format!("v_fma_f32 v{acc}, v{V_T0}, v{}, v{acc}", V_Q0 + j),
            )?;
        }
    }
    tree(b, lab, t2, |st| V_W0 + st)?;
    // w[s] = tot * inv_sqrt_n; softmax over s < n_states
    for st in 0..NSTATES {
        a(b, format!("v_mul_f32_e32 v{0}, s{S_ISQ}, v{0}", V_W0 + st))?;
    }
    let mx = V_T0 + 5;
    a(b, format!("v_mov_b32_e32 v{mx}, v{}", V_W0))?;
    for st in 1..NSTATES {
        let skip = lab.next("mx");
        cmp(b, format!("s_cmp_le_u32 s{S_NST}, {st}"), &[S_NST])?;
        br(b, format!("s_cbranch_scc1 {skip}"))?;
        a(
            b,
            format!("v_cmp_gt_f32_e64 s{S_M0}, v{}, v{mx}", V_W0 + st),
        )?;
        a(
            b,
            format!("v_cndmask_b32_e64 v{mx}, v{mx}, v{}, s{S_M0}", V_W0 + st),
        )?;
        b.label(&skip)?;
    }
    let sum = V_T0 + 6;
    vmov(b, sum, "0")?;
    for st in 0..NSTATES {
        let skip = lab.next("ex");
        if st > 0 {
            cmp(b, format!("s_cmp_le_u32 s{S_NST}, {st}"), &[S_NST])?;
            br(b, format!("s_cbranch_scc1 {skip}"))?;
        }
        let w = V_W0 + st;
        a(b, format!("v_sub_f32_e32 v{w}, v{w}, v{mx}"))?;
        expf_rn(b, w, w, [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3], S_M0)?;
        a(b, format!("v_add_f32_e32 v{sum}, v{sum}, v{w}"))?;
        if st > 0 {
            b.label(&skip)?;
        }
    }
    for st in 0..NSTATES {
        let skip = lab.next("dv");
        if st > 0 {
            cmp(b, format!("s_cmp_le_u32 s{S_NST}, {st}"), &[S_NST])?;
            br(b, format!("s_cbranch_scc1 {skip}"))?;
        }
        let w = V_W0 + st;
        fdiv_vv(b, w, w, sum, [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4])?;
        if st > 0 {
            b.label(&skip)?;
        }
    }
    // y[j] = sum_s fma(x*inv, w, acc) ascending, from +0
    for j in 0..J {
        let y = V_Y0 + j;
        vmov(b, y, "0")?;
        for st in 0..NSTATES {
            let skip = lab.next("yy");
            if st > 0 {
                cmp(b, format!("s_cmp_le_u32 s{S_NST}, {st}"), &[S_NST])?;
                br(b, format!("s_cbranch_scc1 {skip}"))?;
            }
            a(
                b,
                format!("v_mul_f32_e32 v{V_T0}, v{}, v{}", xreg(st, j), V_INV0 + st),
            )?;
            a(b, format!("v_fma_f32 v{y}, v{V_T0}, v{}, v{y}", V_W0 + st))?;
            if st > 0 {
                b.label(&skip)?;
            }
        }
    }
    Ok(())
}

/// Target `k` of the query row: norm, optional `out`, the AWQ/FWHT producers.
fn target(b: &mut Builder, lab: &mut Lab, k: u32, rowbuf: usize, _trees: [&Tree; 3]) -> R {
    let end = lab.next("tgt_end");
    let toff = KA_QS + QR_TGT + TG_BYTES * k;
    b.wait_all()?;
    cmp(b, format!("s_cmp_le_u32 s{S_NT}, {k}"), &[S_NT])?;
    br(b, format!("s_cbranch_scc1 {end}"))?;
    smem(b, S_TG, 8, S_QP, toff)?;
    smem(b, S_NROT, 2, S_QP, toff + 32)?;
    // z = norm of y
    let ng = lab.next("nogamma");
    let zdone = lab.next("zdone");
    let tt = [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4];
    cmp(
        b,
        format!("s_cmp_eq_u64 s[{S_TG}:{}], 0", S_TG + 1),
        &[S_TG, S_TG + 1],
    )?;
    br(b, format!("s_cbranch_scc1 {ng}"))?;
    // gamma: rms = rsqrtf(ssn + eps); z = (y * gamma) * rms
    a(
        b,
        format!("v_add_f32_e32 v{}, s{}, v{V_INV0}", V_T0 + 8, S_TG + 6),
    )?;
    rsqrtf_rn(b, V_T0 + 8, V_T0 + 8, [V_T0 + 9, V_T0 + 10], S_M0)?;
    rows_load(b, S_TG, S_T0, |j| V_G0 + j)?;
    for j in 0..J {
        a(
            b,
            format!("v_mul_f32_e32 v{}, v{}, v{}", V_Q0 + j, V_Y0 + j, V_G0 + j),
        )?;
        a(
            b,
            format!("v_mul_f32_e32 v{0}, v{1}, v{0}", V_Q0 + j, V_T0 + 8),
        )?;
    }
    b.wait_all()?;
    br(b, format!("s_branch {zdone}"))?;
    b.label(&ng)?;
    // gamma-less: inv = 1 / sqrtf(ssn + eps); z = y * inv
    a(
        b,
        format!("v_add_f32_e32 v{}, s{}, v{V_INV0}", V_T0 + 8, S_TG + 6),
    )?;
    sqrtf_rn(
        b,
        V_T0 + 8,
        V_T0 + 8,
        [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4, V_T0 + 5],
        [S_M0, S_M1],
    )?;
    rcp_rn(b, V_T0 + 8, V_T0 + 8, tt)?;
    for j in 0..J {
        a(
            b,
            format!("v_mul_f32_e32 v{}, v{}, v{}", V_Q0 + j, V_Y0 + j, V_T0 + 8),
        )?;
    }
    b.label(&zdone)?;
    // out (z == 0 only)
    let noout = lab.next("noout");
    cmp(b, format!("s_cmp_lg_u32 s{S_Z}, 0"), &[S_Z])?;
    br(b, format!("s_cbranch_scc1 {noout}"))?;
    cmp(
        b,
        format!("s_cmp_eq_u64 s[{}:{}], 0", S_TG + 2, S_TG + 3),
        &[S_TG + 2, S_TG + 3],
    )?;
    br(b, format!("s_cbranch_scc1 {noout}"))?;
    row_ptr(b, S_T1, S_TG + 2, S_TG + 4)?;
    rows_store(b, S_T1, S_T0, |j| V_Q0 + j)?;
    b.wait_all()?;
    b.label(&noout)?;
    // producers
    let norot = lab.next("norot");
    cmp(b, format!("s_cmp_eq_u32 s{S_NROT}, 0"), &[S_NROT])?;
    br(b, format!("s_cbranch_scc1 {norot}"))?;
    producers(b, lab, k, rowbuf)?;
    b.label(&norot)?;
    b.wait_all()?;
    b.label(&end)
}

/// The AWQ + FWHT256 producer tasks of one target (`z` rows in V_Q0..).
fn producers(b: &mut Builder, lab: &mut Lab, k: u32, rowbuf: usize) -> R {
    let toff = KA_QS + QR_TGT + TG_BYTES * k;
    let _ = lab;
    // z -> rowbuf
    for j in 0..J {
        ds_st(b, rowbuf, V_T4, V_Q0 + j, ROWBUF_BASE + 1024 * u32::from(j))?;
    }
    b.barrier(&[Transition::Ready(rowbuf)])?;
    // per-lane constants: signs and lane masks
    smem(b, S_S1, 2, KARG, KA_SIGNS1)?;
    smem(b, S_S2, 2, KARG, KA_SIGNS2)?;
    for (base, ptr) in [(V_S1, S_S1), (V_S2, S_S2)] {
        for k8 in 0..8u8 {
            gld(b, base + k8, V_L32, ptr, 4 * u32::from(k8))?;
        }
    }
    // Lane masks of the wave butterflies: set where `tid & str == 0` (the lanes that keep `+v`).
    for (i, str_) in [1u32, 2, 4, 8, 16].into_iter().enumerate() {
        a(b, format!("v_and_b32_e32 v{}, {str_}, v{V_TID}", V_T0))?;
        a(
            b,
            format!("v_cmp_eq_u32_e64 s{}, 0, v{}", S_MASK + i as u8, V_T0),
        )?;
    }
    // tasks of this wave: task = z + zn * wave + zn * 8 * i, task < n_rot * 9
    sop(
        b,
        format!("s_mul_i32 s{S_TASKS}, s{S_NROT}, 9"),
        &[S_TASKS],
        &[S_NROT],
    )?;
    sop(
        b,
        format!("s_mul_i32 s{S_TASK}, s{S_ZN}, s{S_WAVE}"),
        &[S_TASK],
        &[S_ZN, S_WAVE],
    )?;
    let addu = super::common::s_add_u32(b.spec.arch);
    sop(
        b,
        format!("{addu} s{S_TASK}, s{S_TASK}, s{S_Z}"),
        &[S_TASK],
        &[S_TASK, S_Z],
    )?;
    sop(
        b,
        format!("s_lshl_b32 s{S_STRIDE}, s{S_ZN}, 3"),
        &[S_STRIDE],
        &[S_ZN],
    )?;
    // The producers' pointer tables: static kernarg loads (awq[0..5], rot[0..5] of this target), drained by the
    // waits below on every path.
    smem(b, TBL_AWQ, 8, KARG, toff + TG_AWQ)?;
    smem(b, TBL_AWQ4, 2, KARG, toff + TG_AWQ + 32)?;
    smem(b, TBL_ROT, 8, KARG, toff + TG_ROT)?;
    smem(b, TBL_ROT4, 2, KARG, toff + TG_ROT + 32)?;
    // Waves with no task skip the loop: the signs loads (V_S1/V_S2, reloaded by the next target) must be drained
    // on that path too.
    b.wait_all()?;
    let after = lab.next("tasks_done");
    cmp(
        b,
        format!("s_cmp_ge_u32 s{S_TASK}, s{S_TASKS}"),
        &[S_TASK, S_TASKS],
    )?;
    br(b, format!("s_cbranch_scc1 {after}"))?;
    let head = lab.next("task");
    b.wait_all()?;
    b.loop_(&head, |b| {
        let addu = super::common::s_add_u32(b.spec.arch);
        let subu = if b.spec.arch.gfx12() {
            "s_sub_co_u32"
        } else {
            "s_sub_u32"
        };
        // r = task / 9, g = task - 9 r
        sop(
            b,
            format!("s_mul_hi_u32 s{S_R}, s{S_TASK}, 0x38e38e39"),
            &[S_R],
            &[S_TASK],
        )?;
        sop(b, format!("s_lshr_b32 s{S_R}, s{S_R}, 1"), &[S_R], &[S_R])?;
        sop(b, format!("s_mul_i32 s{S_A}, s{S_R}, 9"), &[S_A], &[S_R])?;
        sop(
            b,
            format!("{subu} s{S_G}, s{S_TASK}, s{S_A}"),
            &[S_G],
            &[S_TASK, S_A],
        )?;
        // awq / rot pointers of producer r: the five table entries of this target are in SGPRs (static kernarg
        // loads before the loop); pick entry r with scalar selects.
        sop(
            b,
            format!(
                "s_mov_b64 s[{S_AWQ}:{}], s[{}:{}]",
                S_AWQ + 1,
                tbl_awq(0),
                tbl_awq(0) + 1
            ),
            &[S_AWQ, S_AWQ + 1],
            &[tbl_awq(0), tbl_awq(0) + 1],
        )?;
        sop(
            b,
            format!(
                "s_mov_b64 s[{S_ROT}:{}], s[{}:{}]",
                S_ROT + 1,
                tbl_rot(0),
                tbl_rot(0) + 1
            ),
            &[S_ROT, S_ROT + 1],
            &[tbl_rot(0), tbl_rot(0) + 1],
        )?;
        for rr in 1..5usize {
            cmp(b, format!("s_cmp_eq_u32 s{S_R}, {rr}"), &[S_R])?;
            for (dst, src) in [(S_AWQ, tbl_awq(rr)), (S_ROT, tbl_rot(rr))] {
                sop(
                    b,
                    format!(
                        "s_cselect_b64 s[{dst}:{}], s[{src}:{}], s[{dst}:{}]",
                        dst + 1,
                        src + 1,
                        dst + 1
                    ),
                    &[dst, dst + 1],
                    &[src, src + 1, dst, dst + 1],
                )?;
            }
        }
        sop(
            b,
            format!("s_lshl_b32 s{S_OFF}, s{S_G}, 10"),
            &[S_OFF],
            &[S_G],
        )?;
        padd(b, S_AWQ, S_AWQ, S_OFF)?;
        padd(b, S_ROT, S_ROT, S_OFF)?;
        padd(b, S_ROT, S_ROT, S_ROWB)?;
        // x = rowbuf[g * 256 + lane * 8 ..]
        a(
            b,
            format!("v_add_nc_u32_e32 v{}, s{S_OFF}, v{V_L32}", V_T0 + 14),
        )?;
        ds_ld128(b, rowbuf, V_A0, V_T0 + 14, ROWBUF_BASE)?;
        ds_ld128(b, rowbuf, V_A0 + 4, V_T0 + 14, ROWBUF_BASE + 16)?;
        // awq values into the swizzle temporaries
        for k8 in 0..8u8 {
            gld(b, V_P0 + k8, V_L32, S_AWQ, 4 * u32::from(k8))?;
        }
        let mut x: [u8; 8] = std::array::from_fn(|i| V_A0 + i as u8);
        let mut spare = V_A0 + 8;
        let ft = [V_T0, V_T0 + 1, V_T0 + 2, V_T0 + 3, V_T0 + 4];
        for i in 0..8usize {
            fdiv_vv(b, x[i], x[i], V_P0 + i as u8, ft)?;
        }
        // First butterfly level with hipcc's fp-contract: for each pair the odd product is rounded
        // (`m = s1 * q1`) and the even one fused: `a = fma(s0, q0, m)`, `b = fma(s0, q0, -m)`.
        for i0 in (0..8usize).step_by(2) {
            let i1 = i0 + 1;
            a(
                b,
                format!("v_mul_f32_e32 v{0}, v{1}, v{0}", x[i1], V_S1 + i1 as u8),
            )?;
            a(
                b,
                format!(
                    "v_fma_f32 v{spare}, v{}, v{}, v{}",
                    V_S1 + i0 as u8,
                    x[i0],
                    x[i1]
                ),
            )?;
            a(
                b,
                format!(
                    "v_fma_f32 v{0}, v{1}, v{2}, -v{0}",
                    x[i1],
                    V_S1 + i0 as u8,
                    x[i0]
                ),
            )?;
            let old = x[i0];
            x[i0] = spare;
            spare = old;
        }
        // two more in-lane butterfly levels
        for stride in [2usize, 4] {
            for base in (0..8usize).step_by(2 * stride) {
                for off in 0..stride {
                    let (i0, i1) = (base + off, base + off + stride);
                    // v0 = v0 + v1; v1 = t - v1 with t the old v0
                    a(b, format!("v_sub_f32_e32 v{spare}, v{}, v{}", x[i0], x[i1]))?;
                    a(b, format!("v_add_f32_e32 v{0}, v{0}, v{1}", x[i0], x[i1]))?;
                    let old = x[i1];
                    x[i1] = spare;
                    spare = old;
                }
            }
        }
        // five wave butterflies: `tid & str ? p - v : v + p`, as hipcc lowers it:
        // `(mask ? v : -v) + p`.
        for (lvl, xor) in [1u32, 2, 4, 8, 16].into_iter().enumerate() {
            let m = S_MASK + lvl as u8;
            for i in 0..8usize {
                swz(b, V_P0 + i as u8, x[i], xor)?;
            }
            for i in 0..8usize {
                let p = V_P0 + i as u8;
                a(
                    b,
                    format!("v_cndmask_b32_e64 v{0}, -v{0}, v{0}, s{m}", x[i]),
                )?;
                a(b, format!("v_add_f32_e32 v{0}, v{0}, v{p}", x[i]))?;
            }
        }
        // (v * 0.0625) * signs2 -> rot
        for i in 0..8usize {
            a(b, format!("v_mul_f32_e32 v{0}, 0x3d800000, v{0}", x[i]))?;
            a(
                b,
                format!("v_mul_f32_e32 v{0}, v{0}, v{1}", x[i], V_S2 + i as u8),
            )?;
            gst(b, x[i], V_L32, S_ROT, 4 * i as u32)?;
        }
        sop(
            b,
            format!("{addu} s{S_TASK}, s{S_TASK}, s{S_STRIDE}"),
            &[S_TASK],
            &[S_TASK, S_STRIDE],
        )?;
        cmp(
            b,
            format!("s_cmp_lt_u32 s{S_TASK}, s{S_TASKS}"),
            &[S_TASK, S_TASKS],
        )?;
        b.wait_all()?;
        br(b, format!("s_cbranch_scc1 {head}"))
    })?;
    b.label(&after)?;
    b.barrier(&[Transition::Retire(rowbuf)])
}

/// Mnemonics whose exact counts the shape contract pins.
const COUNTED: [&str; 14] = [
    "s_load_b32",
    "s_load_b64",
    "s_load_b128",
    "global_load_b32",
    "global_store_b32",
    "ds_store_b32",
    "ds_load_b32",
    "ds_load_b128",
    "ds_swizzle_b32",
    "v_div_fixup_f32",
    "s_barrier_signal",
    "s_barrier",
    "s_endpgm",
    "v_exp_f32",
];

/// Shape contract of the emitted kernel (`peacemaker-isa emit --co --shape`).
pub fn contract(arch: Arch, e: &Emitted) -> serde_json::Value {
    let mut counts = serde_json::Map::new();
    for name in COUNTED {
        let n = e
            .s_text
            .lines()
            .filter(|l| l.trim().split_whitespace().next() == Some(name))
            .count();
        counts.insert(name.into(), n.into());
    }
    serde_json::json!({
        "symbol": symbol(arch), "counts": counts,
        "forbidden": ["scratch_*", "flat_*", "buffer_atomic_*", "global_atomic_*", "ds_add_*", "ds_sub_*", "ds_rsub_*", "ds_inc_*",
                      "ds_dec_*", "ds_min_*", "ds_max_*", "ds_and_*", "ds_or_*", "ds_xor_*", "ds_mskor_*", "ds_cmpst*", "ds_cmpstore*",
                      "ds_wrxchg*", "ds_append", "ds_consume", "ds_gws_*", "ds_bpermute*", "ds_permute*", "s_setpc*", "s_swappc*"],
        "vgpr_max": V_END, "sgpr_max": S_END,
        "require_wave32": true, "require_zero_spills": true, "require_zero_private": true,
        "launch_dynamic_lds_bytes": 0,
        "group_segment_fixed_bytes": STATIC_LDS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_on_every_arch() {
        for arch in [Arch::Gfx1201, Arch::Gfx1100, Arch::Gfx1151] {
            let e = emit(arch).unwrap_or_else(|e| panic!("{}: {e}", arch.name()));
            assert!(e.s_text.contains(&symbol(arch)));
        }
    }
}
