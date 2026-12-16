// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Builder-emitted (PeaceMaker) gfx1100 / gfx1151 twins of the Inkling-2 controller hi/lo chain
//! (`crates/rdna-compute/src/inkling2_hilo.rs`), in single-symbol modules named after the symbol:
//!
//! * `inkling2_hilo_down_pm_<arch>`: the one-row F32-weight projection `inkling2_gemm_hilo_f32_r1_gfx11` (the
//!   dynamic conv taps `[32, 2304]`, which are not controllers and stay F32);
//! * `inkling2_hilo_down_h_pm_<arch>`: the one-row F16-weight projection `inkling2_gemm_hilo_h16_r1_gfx11` (the
//!   controller down `[64, 4608]`; the compact controller backing is F16 on disk and in VRAM);
//! * `inkling2_hilo_blend_pm_<arch>`: the controller tail `inkling2_control_up_blend_hilo_gfx11` (F16 gain /
//!   forget `[2304, 64]` plus the blend epilogue).
//!
//! gfx1201 has no twin: the price table (`receipts/m2hilo/M2HILO.md`) kills it there.
//!
//! ## Contract
//!
//! The observable operands are the hipcc kernels' (same tensors, same bits, F32 activations and outputs; the
//! weights are F32 for `down` and F16 `[M, K]` row-major for `down_h` / `blend`). The kernarg image is the
//! twin's own flat explicit-pointer layout (the hipcc images carry by-value pointer arrays indexed at run time,
//! which `railgun-cert` refuses): pointer set `i` of up to four problems at `32 i + 8 z`, the problem picked by
//! `blockIdx.z` through a scalar select chain.
//!
//! * `down` / `down_h` (kernarg segment 104): `W[z]` @0, `X[z]` @32, `Y[z]` @64, `M` @96, `K` @100. One
//!   activation row (`N == 1`): `Y[z][m] = sum_k W[z][m, k] X[z][k]` in the hi/lo F16 WMMA formulation. Grid
//!   `[M / 16, 1, P]`, block 256 (eight waves, each owns one contiguous eighth of K and the wave-ordered sum).
//!   Domain (outside it the whole workgroup returns before any write): `M % 16 == 0`, `K % 1152 == 0`,
//!   `2304 <= K <= 4608`, `blockIdx.x * 16 < M`, `gridDim.z <= 4`.
//! * `blend` (segment 200): `G[z]` @0, `F[z]` @32, `g[z]` @64, `cur[z]` @96, `msg[z]` @128, `out[z]` @160, `M` @192,
//!   `K` @196. `a = G g`, `f = F g` in the same formulation (`G`, `F` F16 `[M, 64]`), `out = cur - tanh(f) cur +
//!   tanh(a) msg`. Grid `[M / 16, 1, P]`, block 32. Domain: `K == 64`, `M % 16 == 0`, `blockIdx.x * 16 < M`.
//!
//! **Domain gate.** The device kernels return before any write outside the domain (a silent no-op, e.g. the
//! decode step's 48 sink-down launches at M=24). They are certified and unchanged; the fail-closed point is
//! the host: [`down_grid`] / [`blend_grid`] error on out-of-domain shapes and [`classify`] routes sinks to hipcc.
//!
//! ## Arithmetic (transcribed from the hipcc gfx1100 objects; gfx1151 compiles to the same DAG)
//!
//! * split: `hi = f16(v)` (`v_cvt_f16_f32`, RNE), `lo = f16((v - hi) * 2048)` (`v_fma_mix_f32` exact
//!   difference, `v_fma_mixlo/hi_f16` with the `-0.0` addend); operands are the K-ordered sixteen halves of a
//!   16-wide step (dword `j` = elements `2j`, `2j + 1`), in both lane halves. **F16 weights are not split**: a
//!   half `h` widens exactly, so `hl_split(widen(h))` is `hi = h`, `lo = +0` for every finite half (including
//!   `-0` and subnormals); the twins feed the loaded halves directly as `wh` (dword `j` = halves `2j`, `2j + 1`,
//!   exactly the register contents the split's `hi` output has for F32 weights) and an eight-register block of
//!   `+0` as `wl`. All three WMMAs per step are kept, in the F32 twins' order, so the result is bitwise the
//!   F32 formulation's.
//! * per step `cr = xh . wl; hh = xh . wh; cr = xl . wh` as `v_wmma_f32_16x16x16_f16` with x the A and w the B
//!   operand (`A` rows past the first are copies of `x`: output row 0 does not depend on them), accumulators
//!   chained from `+0` in ascending step order; the result is `fma(cr, 2^-11, hh)`.
//! * `down`: wave `w > 0` publishes lane `lm`'s row-0 value through LDS and wave 0 adds them in wave order
//!   (`((p0 + p1) + p2) ...`) before the store. `blend` has one wave and no split-K.
//! * tanh is the OCML expansion of the hipcc object op for op (`|x| >= 0.625`: `1 - 2 / (exp(2|x|) + 1)` through
//!   `v_exp_f32` / `v_rcp_f32` and the two range selects, else the odd polynomial; sign by `v_bfi_b32`), the
//!   blend `fma(-c, tanh(f), c)` then `fma(tanh(a), msg, .)`.
//!
//! ## Schedule (numerically free)
//!
//! `down`: every wave streams its 36 (18) K steps as 64 bytes per lane per step through a nine-deep register
//! ring (a step's four `global_load_b128` are reissued as soon as the step is split), x is split once per
//! element into a per-wave LDS table and every WMMA reads it with `ds_load_b128`. `down_h` streams 32 bytes per
//! lane per step (two `global_load_b128`) through the same nine-deep ring of eight-register slots; a slot is the
//! WMMA B operand itself, so it is refilled after the step's last WMMA. `blend`: the whole 128-byte row of both
//! weights and `cur` / `msg` are in flight at once (eight `global_load_b128` per matrix), `g` is read through the
//! scalar cache.
use super::common::{lit, mem, op, s, smem, sop, sr, v, vr};
use crate::insn::{Instruction, MemoryClass, Sop};
use crate::lds::Transition;
use crate::plan::Access;
use crate::reg::{Kind, Live, RegRef};
use crate::{Arch, Builder, Emitted, KernargLayout, KernelSpec, RegPlan};

type R = Result<(), String>;

/// Problems one launch carries (grid z).
pub const MAX_PROBLEMS: u32 = 4;
/// Threads per workgroup of the `down` twin (eight waves).
pub const DOWN_BLOCK: u32 = 256;
/// Threads per workgroup of the `blend` twin.
pub const BLEND_BLOCK: u32 = 32;
/// Explicit kernarg bytes of `down` / `blend`.
pub const DOWN_KERNARG_BYTES: u32 = 104;
pub const BLEND_KERNARG_BYTES: u32 = 200;
/// Deepest and shallowest supported K of `down` (the eighth of K is 18 .. 36 steps, a multiple of the ring).
pub const DOWN_MIN_K: u32 = 2304;
pub const DOWN_MAX_K: u32 = 4608;
/// `blend`'s only supported depth.
pub const BLEND_K: u32 = 64;
/// Steps the register ring holds (K steps in flight per wave).
const RING: u8 = 9;
/// Per-wave LDS table of the split x (`DOWN_MAX_K / 128` steps x 64 bytes), eight waves, then the reduction rows.
const XS_STRIDE: u32 = 2304;
const XS_BYTES: u32 = 8 * XS_STRIDE;
const RED_BASE: u32 = XS_BYTES;
const RED_BYTES: u32 = 7 * 64;
/// Static LDS bytes of `down`.
pub const DOWN_LDS: u32 = RED_BASE + RED_BYTES;

pub fn symbol_down(arch: Arch) -> String {
    format!("inkling2_hilo_down_pm_{}", arch.name())
}
pub fn symbol_blend(arch: Arch) -> String {
    format!("inkling2_hilo_blend_pm_{}", arch.name())
}
pub fn module_down(arch: Arch) -> String {
    symbol_down(arch)
}
pub fn module_blend(arch: Arch) -> String {
    symbol_blend(arch)
}
pub fn symbol_down_h(arch: Arch) -> String {
    format!("inkling2_hilo_down_h_pm_{}", arch.name())
}
pub fn module_down_h(arch: Arch) -> String {
    symbol_down_h(arch)
}
/// Kernel ids of `peacemaker-isa emit --kernel`.
pub const KERNEL_ID_DOWN: &str = "inkling2_hilo_down_pm";
pub const KERNEL_ID_BLEND: &str = "inkling2_hilo_blend_pm";
pub const KERNEL_ID_DOWN_H: &str = "inkling2_hilo_down_h_pm";

fn check_arch(arch: Arch) -> R {
    if matches!(arch, Arch::Gfx1100 | Arch::Gfx1151) {
        Ok(())
    } else {
        Err(format!(
            "inkling2_hilo: gfx1100 / gfx1151 only (the gfx1201 twin is killed by the price table), not {}",
            arch.name()
        ))
    }
}

/// Four-problem pointer sets: offsets of `w`/`x`/`y` (down) and `g`/`f`/`x`/`cur`/`msg`/`out` (blend).
pub fn kernargs_down() -> KernargLayout {
    let mut k = KernargLayout::new(DOWN_KERNARG_BYTES);
    for (set, name, access) in [
        (0u32, "w", Access::ReadOnly),
        (1, "x", Access::ReadOnly),
        (2, "y", Access::WriteOnly),
    ] {
        for z in 0..MAX_PROBLEMS {
            k = k.pointer_access(&format!("{name}{z}"), 32 * set + 8 * z, access);
        }
    }
    k.hidden("m", 96, 4, "by_value")
        .hidden("k", 100, 4, "by_value")
}
pub fn kernargs_blend() -> KernargLayout {
    let mut k = KernargLayout::new(BLEND_KERNARG_BYTES);
    for (set, name, access) in [
        (0u32, "gain", Access::ReadOnly),
        (1, "forget", Access::ReadOnly),
        (2, "g", Access::ReadOnly),
        (3, "cur", Access::ReadOnly),
        (4, "msg", Access::ReadOnly),
        (5, "out", Access::WriteOnly),
    ] {
        for z in 0..MAX_PROBLEMS {
            k = k.pointer_access(&format!("{name}{z}"), 32 * set + 8 * z, access);
        }
    }
    k.hidden("m", 192, 4, "by_value")
        .hidden("k", 196, 4, "by_value")
}

// ---- generic helpers -----------------------------------------------------------------------------------
struct Lab(u32);
impl Lab {
    fn next(&mut self, what: &str) -> String {
        self.0 += 1;
        format!(".Lhilo_{what}_{}", self.0)
    }
}

fn operands(text: &str) -> Vec<&str> {
    let Some((_, rest)) = text.split_once(' ') else {
        return vec![];
    };
    let mut out = Vec::new();
    let (mut depth, mut from) = (0i32, 0usize);
    for (i, c) in rest.char_indices() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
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

/// `(defs, uses)`: the first operand is the destination (`v_fmac` / `v_fmamk`-style accumulators also read it),
/// every other register operand is a use; `vcc_lo` / `null` / `exec_lo` are untracked.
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
fn off_text(imm: u32) -> String {
    if imm == 0 {
        String::new()
    } else {
        format!(" offset:{imm}")
    }
}

/// `global_load_b{32,64,128} v[dst..], v{voff}, s[base:base+1] offset:imm` (SGPR base, 32-bit byte offset).
fn gld(b: &mut Builder, dwords: u8, dst: u8, voff: u8, base: u8, imm: u32) -> R {
    let w = match dwords {
        1 => 32,
        2 => 64,
        4 => 128,
        _ => return Err("gld width".into()),
    };
    let d = if dwords == 1 {
        format!("v{dst}")
    } else {
        format!("v[{dst}:{}]", dst + dwords - 1)
    };
    mem(
        b,
        format!(
            "global_load_b{w} {d}, v{voff}, s[{base}:{}]{}",
            base + 1,
            off_text(imm)
        ),
        &[vr(dst, dwords)],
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
fn vmov(b: &mut Builder, dst: u8, imm: &str) -> R {
    a(b, format!("v_mov_b32_e32 v{dst}, {imm}"))
}

/// A 32-bit float source operand of a split: a VGPR or an SGPR.
#[derive(Clone, Copy)]
enum Src {
    V(u8),
    S(u8),
}
impl Src {
    fn text(self) -> String {
        match self {
            Src::V(n) => format!("v{n}"),
            Src::S(n) => format!("s{n}"),
        }
    }
    fn reg(self) -> RegRef {
        match self {
            Src::V(n) => v(n),
            Src::S(n) => s(n),
        }
    }
}

/// The hi/lo split of the two F32 values `p`, `q` into the packed dwords `hi` and `lo` (`d0`, `d1` are scratch):
/// `hi = {f16(p), f16(q)}`, `lo = {f16((p - hi.l) * 2048), f16((q - hi.h) * 2048)}`, op for op the hipcc
/// object's: `v_cvt_f16_f32`, the exact difference through `v_fma_mix_f32` (`-h * 1.0 + v`), and the product by
/// 2048 with the `-0.0` addend through `v_fma_mixlo/hi_f16`. `c2048` is an SGPR holding `2048.0f`.
fn split_pair(b: &mut Builder, hi: u8, lo: u8, p: Src, q: Src, d0: u8, d1: u8, c2048: u8) -> R {
    op(
        b,
        format!("v_cvt_f16_f32_e64 v{hi}.l, {}", p.text()),
        &[v(hi)],
        &[p.reg()],
    )?;
    op(
        b,
        format!("v_cvt_f16_f32_e64 v{hi}.h, {}", q.text()),
        &[v(hi)],
        &[q.reg(), v(hi)],
    )?;
    op(
        b,
        format!(
            "v_fma_mix_f32 v{d0}, -v{hi}, 1.0, {} op_sel_hi:[1,1,0]",
            p.text()
        ),
        &[v(d0)],
        &[v(hi), p.reg()],
    )?;
    op(
        b,
        format!(
            "v_fma_mix_f32 v{d1}, -v{hi}, 1.0, {} op_sel:[1,0,0] op_sel_hi:[1,1,0]",
            q.text()
        ),
        &[v(d1)],
        &[v(hi), q.reg()],
    )?;
    op(
        b,
        format!("v_fma_mixlo_f16 v{lo}, v{d0}, s{c2048}, neg(0)"),
        &[v(lo)],
        &[v(d0), s(c2048), v(lo)],
    )?;
    op(
        b,
        format!("v_fma_mixhi_f16 v{lo}, v{d1}, s{c2048}, neg(0)"),
        &[v(lo)],
        &[v(d1), s(c2048), v(lo)],
    )
}

/// The hi/lo split of `n` pairs emitted stage by stage (all `cvt .l`, then all `.h`, ...), so the independent pairs
/// overlap in the VALU pipeline instead of waiting on each pair's six-deep dependency chain. The operation of every
/// element is the same as [`split_pair`]'s; pair `j` writes `hi(j)` / `lo(j)` and uses the scratch `dd + 2 j`,
/// `dd + 2 j + 1`.
fn split_block(
    b: &mut Builder,
    n: u8,
    hi: &dyn Fn(u8) -> u8,
    lo: &dyn Fn(u8) -> u8,
    p: &dyn Fn(u8) -> Src,
    q: &dyn Fn(u8) -> Src,
    dd: u8,
    c2048: u8,
) -> R {
    for j in 0..n {
        op(
            b,
            format!("v_cvt_f16_f32_e64 v{}.l, {}", hi(j), p(j).text()),
            &[v(hi(j))],
            &[p(j).reg()],
        )?;
    }
    for j in 0..n {
        op(
            b,
            format!("v_cvt_f16_f32_e64 v{}.h, {}", hi(j), q(j).text()),
            &[v(hi(j))],
            &[q(j).reg(), v(hi(j))],
        )?;
    }
    for j in 0..n {
        op(
            b,
            format!(
                "v_fma_mix_f32 v{}, -v{}, 1.0, {} op_sel_hi:[1,1,0]",
                dd + 2 * j,
                hi(j),
                p(j).text()
            ),
            &[v(dd + 2 * j)],
            &[v(hi(j)), p(j).reg()],
        )?;
        op(
            b,
            format!(
                "v_fma_mix_f32 v{}, -v{}, 1.0, {} op_sel:[1,0,0] op_sel_hi:[1,1,0]",
                dd + 2 * j + 1,
                hi(j),
                q(j).text()
            ),
            &[v(dd + 2 * j + 1)],
            &[v(hi(j)), q(j).reg()],
        )?;
    }
    for j in 0..n {
        op(
            b,
            format!(
                "v_fma_mixlo_f16 v{}, v{}, s{c2048}, neg(0)",
                lo(j),
                dd + 2 * j
            ),
            &[v(lo(j))],
            &[v(dd + 2 * j), s(c2048), v(lo(j))],
        )?;
    }
    for j in 0..n {
        op(
            b,
            format!(
                "v_fma_mixhi_f16 v{}, v{}, s{c2048}, neg(0)",
                lo(j),
                dd + 2 * j + 1
            ),
            &[v(lo(j))],
            &[v(dd + 2 * j + 1), s(c2048), v(lo(j))],
        )?;
    }
    Ok(())
}

/// `acc[0..8] = wmma(a[0..8], bb[0..8], acc[0..8])` (`a` the x operand, `bb` the weight operand).
fn wmma(b: &mut Builder, acc: u8, a_op: u8, b_op: u8) -> R {
    op(
        b,
        format!(
            "v_wmma_f32_16x16x16_f16 v[{acc}:{}], v[{a_op}:{}], v[{b_op}:{}], v[{acc}:{}]",
            acc + 7,
            a_op + 7,
            b_op + 7,
            acc + 7
        ),
        &[vr(acc, 8)],
        &[vr(a_op, 8), vr(b_op, 8), vr(acc, 8)],
    )
}

/// Selected pointer pair `dst = z == 0 ? set[0] : z == 1 ? set[1] : ...` (the scalar select chain: no run-time
/// kernarg offset), `set` the base of four loaded pairs; `scc` holds `z >= k` for each `k` before the calls.
fn select4(b: &mut Builder, dst: u8, set: u8, s_z: u8) -> R {
    op(
        b,
        format!("s_mov_b64 s[{dst}:{}], s[{set}:{}]", dst + 1, set + 1),
        &[sr(dst, 2)],
        &[sr(set, 2)],
    )?;
    for k in 1..4u8 {
        cmp(b, format!("s_cmp_ge_u32 s{s_z}, {k}"), &[s_z])?;
        let p = set + 2 * k;
        op(
            b,
            format!(
                "s_cselect_b64 s[{dst}:{}], s[{p}:{}], s[{dst}:{}]",
                dst + 1,
                p + 1,
                dst + 1
            ),
            &[sr(dst, 2)],
            &[sr(p, 2), sr(dst, 2)],
        )?;
    }
    Ok(())
}

fn plan(vend: u8, send: u8, ids: [u8; 3]) -> Result<RegPlan, String> {
    let mut p = RegPlan::new(u16::from(vend), u16::from(send))?;
    for base in (0u8..vend).step_by(8) {
        p.add_range(&format!("v_blk{base}"), Kind::V, base, 8, Live::Whole)?;
    }
    p.add_range("kernarg_ptr", Kind::S, 0, 2, Live::Whole)?;
    for (name, n) in ["wg_x_in", "wg_y_in", "wg_z_in"].into_iter().zip(ids) {
        p.add_range(name, Kind::S, n, 1, Live::Whole)?;
    }
    for base in (16u8..send).step_by(8) {
        p.add_range(&format!("s_blk{base}"), Kind::S, base, 8, Live::Whole)?;
    }
    Ok(p)
}

fn spec(
    arch: Arch,
    id: &str,
    variant: &str,
    symbol: String,
    kernargs: KernargLayout,
    wg: u16,
    lds: u32,
) -> KernelSpec {
    KernelSpec {
        kernel_id: id.into(),
        variant: variant.into(),
        arch,
        symbol,
        kernargs,
        user_sgpr_count: 2,
        system_sgpr_workgroup_id_y: true,
        workgroup_size: wg,
        group_segment_fixed_size: lds,
        wave32: true,
        cu_mode: false,
    }
}

fn wg_ids(k: &KernelSpec) -> Result<[u8; 3], String> {
    let ids = k.workgroup_ids(true)?;
    match (ids.x, ids.y) {
        (crate::arch::WgIdSource::Sgpr(x), crate::arch::WgIdSource::Sgpr(y)) => Ok([x, y, y + 1]),
        _ => Err("inkling2_hilo: gfx11 SGPR workgroup ids expected".into()),
    }
}

// ======================================================================================================
// down
// ======================================================================================================
// SGPRs
const KARG: u8 = 0;
const S_WP: u8 = 16; // four W pointer pairs 16..23
const S_XP: u8 = 24; // four X pairs 24..31
const S_YP: u8 = 32; // four Y pairs 32..39
const S_M: u8 = 40;
const S_K: u8 = 41;
const S_Z: u8 = 42;
const S_BX: u8 = 43;
const S_CHUNK: u8 = 44;
const S_CNT: u8 = 45;
const S_W: u8 = 46;
const S_S0B: u8 = 47; // wave K offset in bytes (s0 * 64)
const S_K4: u8 = 48;
const S_ROW0: u8 = 49;
const S_W1: u8 = 50; // selected pairs
const S_X1: u8 = 52;
const S_Y1: u8 = 54;
const S_XB: u8 = 56; // X + wave offset
const S_T0: u8 = 58;
const S_T1: u8 = 59;
const S_PSEL: u8 = 60;
const S_LH: u8 = 61;
const S_2048: u8 = 62;
const S_NPM1: u8 = 63;
const S_RA: u8 = 64; // wave * 64 (LDS reduction row)
const S_S0W: u8 = 65; // F16 weights: wave K offset in bytes (s0 * 32)
const S_END_DOWN: u8 = 72;

// VGPRs
const V_TID: u8 = 0;
const V_LANE: u8 = 1;
const V_LM: u8 = 2;
const V_BOFF: u8 = 3;
const V_XA: u8 = 4;
const V_RA: u8 = 5;
const V_T0: u8 = 8; // scratch 8..15
const V_RING: u8 = 16; // nine steps x 16 = 144 .. 159
const V_HH: u8 = 160;
const V_CR: u8 = 168;
const V_XH: u8 = 176;
const V_XL: u8 = 184;
const V_WH: u8 = 192;
const V_WL: u8 = 200;
const V_D0: u8 = 208;
const V_D1: u8 = 209;
const V_P: u8 = 210;
const V_PT: u8 = 211;
const V_SC0: u8 = 212; // scratch 212..215
const V_DD: u8 = 216; // split_block scratch 216..231
const V_END_DOWN: u8 = 232;

/// Weight element format of a `down` kernel: the F32 twin (`emit_down`) and the compact F16 twin (`emit_down_h`)
/// share one emitter that differs only in the weight operand.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WFmt {
    F32,
    F16,
}
impl WFmt {
    /// log2 of the element size in bytes.
    fn elem_shift(self) -> u32 {
        match self {
            WFmt::F32 => 2,
            WFmt::F16 => 1,
        }
    }
    /// Weight bytes one lane streams per K step (sixteen elements).
    fn step_bytes(self) -> u32 {
        16 << self.elem_shift()
    }
    /// VGPRs of one ring slot (the raw weights of one step).
    fn slot_regs(self) -> u8 {
        (self.step_bytes() / 4) as u8
    }
}

fn ring_reg(slot: u8, wf: WFmt) -> u8 {
    V_RING + wf.slot_regs() * slot
}

pub fn emit_down(arch: Arch) -> Result<Emitted, String> {
    emit_down_fmt(arch, WFmt::F32)
}

/// The F16-weight twin of [`emit_down`] (`inkling2_hilo_down_h_pm_<arch>`).
pub fn emit_down_h(arch: Arch) -> Result<Emitted, String> {
    emit_down_fmt(arch, WFmt::F16)
}

fn emit_down_fmt(arch: Arch, wf: WFmt) -> Result<Emitted, String> {
    check_arch(arch)?;
    let (id, variant, symbol) = match wf {
        WFmt::F32 => (KERNEL_ID_DOWN, "down", symbol_down(arch)),
        WFmt::F16 => (KERNEL_ID_DOWN_H, "down_h", symbol_down_h(arch)),
    };
    let kspec = spec(
        arch,
        id,
        variant,
        symbol,
        kernargs_down(),
        DOWN_BLOCK as u16,
        DOWN_LDS,
    );
    let ids = wg_ids(&kspec)?;
    let mut b = Builder::new(kspec, plan(V_END_DOWN, S_END_DOWN, ids)?);
    b.enable_workgroup_id_z();
    b.enable_delay_alu();
    let xs = b.lds_slot("xs", 0, XS_BYTES)?;
    let red = b.lds_slot("red", RED_BASE, RED_BYTES)?;
    down_kernel(&mut b, ids, xs, red, wf)?;
    b.finish()
}

pub fn emit_module_down(
    arch: Arch,
) -> Result<(Vec<Emitted>, String, super::iu4_gemm::ModuleProof), String> {
    let emitted = vec![emit_down(arch)?];
    let (text, proof) = super::iu4_gemm::module(&emitted, &module_down(arch))?;
    Ok((emitted, text, proof))
}

pub fn emit_module_down_h(
    arch: Arch,
) -> Result<(Vec<Emitted>, String, super::iu4_gemm::ModuleProof), String> {
    let emitted = vec![emit_down_h(arch)?];
    let (text, proof) = super::iu4_gemm::module(&emitted, &module_down_h(arch))?;
    Ok((emitted, text, proof))
}

/// One K step of a wave: x operands from the wave's LDS table, then the three WMMAs and the ring slot refill for
/// step `u + RING` (when `reload`). F32 weights are split out of the ring slot into `wh` / `wl` first and the slot
/// is refilled before the WMMAs; F16 weights are the WMMA B operand in place (`wh` = the slot, `wl` = the
/// resident `+0` block), so the refill follows the last WMMA that reads the slot.
fn down_step(b: &mut Builder, xs: usize, u: u8, reload: bool, wf: WFmt) -> R {
    let base = ring_reg(u, wf);
    let xo = u32::from(u) * 64;
    ds_ld128(b, xs, V_XH, V_XA, xo)?;
    ds_ld128(b, xs, V_XH + 4, V_XA, xo + 16)?;
    ds_ld128(b, xs, V_XL, V_XA, xo + 32)?;
    ds_ld128(b, xs, V_XL + 4, V_XA, xo + 48)?;
    let refill = |b: &mut Builder| -> R {
        if reload {
            for q in 0..(wf.step_bytes() / 16) as u8 {
                gld(
                    b,
                    4,
                    base + 4 * q,
                    V_BOFF,
                    S_W1,
                    (u32::from(u) + u32::from(RING)) * wf.step_bytes() + 16 * u32::from(q),
                )?;
            }
        }
        Ok(())
    };
    match wf {
        WFmt::F32 => {
            split_block(
                b,
                8,
                &|j| V_WH + j,
                &|j| V_WL + j,
                &|j| Src::V(base + 2 * j),
                &|j| Src::V(base + 2 * j + 1),
                V_DD,
                S_2048,
            )?;
            refill(b)?;
            wmma(b, V_CR, V_XH, V_WL)?;
            wmma(b, V_HH, V_XH, V_WH)?;
            wmma(b, V_CR, V_XL, V_WH)
        }
        WFmt::F16 => {
            wmma(b, V_CR, V_XH, V_WL)?;
            wmma(b, V_HH, V_XH, base)?;
            wmma(b, V_CR, V_XL, base)?;
            refill(b)
        }
    }
}

fn down_kernel(b: &mut Builder, ids: [u8; 3], xs: usize, red: usize, wf: WFmt) -> R {
    let arch = b.spec.arch;
    let mut lab = Lab(0);
    let exit = lab.next("exit");
    // ---- scalar prologue
    smem(b, S_WP, 8, KARG, 0)?;
    smem(b, S_XP, 8, KARG, 32)?;
    smem(b, S_YP, 8, KARG, 64)?;
    smem(b, S_M, 2, KARG, 96)?;
    sop(
        b,
        format!("s_mov_b32 s{S_BX}, s{}", ids[0]),
        &[S_BX],
        &[ids[0]],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{S_Z}, s{}", ids[2]),
        &[S_Z],
        &[ids[2]],
    )?;
    // Domain guards (no write happens before them).
    sop(b, format!("s_and_b32 s{S_T0}, s{S_M}, 15"), &[S_T0], &[S_M])?;
    cmp(b, format!("s_cmp_lg_u32 s{S_T0}, 0"), &[S_T0])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(b, format!("s_cmp_gt_u32 s{S_Z}, 3"), &[S_Z])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    sop(
        b,
        format!("s_lshl_b32 s{S_ROW0}, s{S_BX}, 4"),
        &[S_ROW0],
        &[S_BX],
    )?;
    cmp(b, format!("s_cmp_ge_u32 s{S_ROW0}, s{S_M}"), &[S_ROW0, S_M])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(
        b,
        format!("s_cmp_lt_u32 s{S_K}, {}", lit(DOWN_MIN_K)),
        &[S_K],
    )?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(
        b,
        format!("s_cmp_gt_u32 s{S_K}, {}", lit(DOWN_MAX_K)),
        &[S_K],
    )?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    // K % 1152 == 0: chunk = K / 128 must be exact and a multiple of nine.
    sop(
        b,
        format!("s_and_b32 s{S_T0}, s{S_K}, {}", lit(127)),
        &[S_T0],
        &[S_K],
    )?;
    cmp(b, format!("s_cmp_lg_u32 s{S_T0}, 0"), &[S_T0])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    sop(
        b,
        format!("s_lshr_b32 s{S_CHUNK}, s{S_K}, 7"),
        &[S_CHUNK],
        &[S_K],
    )?;
    sop(
        b,
        format!("s_mul_hi_u32 s{S_T0}, s{S_CHUNK}, 0x38e38e39"),
        &[S_T0],
        &[S_CHUNK],
    )?;
    sop(
        b,
        format!("s_lshr_b32 s{S_T0}, s{S_T0}, 1"),
        &[S_T0],
        &[S_T0],
    )?; // chunk / 9
    sop(
        b,
        format!("s_mul_i32 s{S_T1}, s{S_T0}, 9"),
        &[S_T1],
        &[S_T0],
    )?;
    cmp(
        b,
        format!("s_cmp_lg_u32 s{S_T1}, s{S_CHUNK}"),
        &[S_T1, S_CHUNK],
    )?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    // loop trips: iterations (chunk / 9) - 1 (>= 1 because K >= 2304)
    sop(
        b,
        format!("s_sub_u32 s{S_CNT}, s{S_T0}, 1"),
        &[S_CNT],
        &[S_T0],
    )?;
    // selected pointer pairs
    select4(b, S_W1, S_WP, S_Z)?;
    select4(b, S_X1, S_XP, S_Z)?;
    select4(b, S_Y1, S_YP, S_Z)?;
    // ---- lane / wave constants
    a(b, format!("v_and_b32_e32 v{V_LANE}, 31, v{V_TID}"))?;
    a(b, format!("v_and_b32_e32 v{V_LM}, 15, v{V_TID}"))?;
    a(b, format!("v_lshrrev_b32_e32 v{V_T0}, 5, v{V_TID}"))?;
    a(b, format!("v_readfirstlane_b32 s{S_W}, v{V_T0}"))?;
    sop(
        b,
        format!("s_mul_i32 s{S_T0}, s{S_W}, {}", lit(64)),
        &[S_T0],
        &[S_W],
    )?; // reduction row
    sop(b, format!("s_mov_b32 s{S_RA}, s{S_T0}"), &[S_RA], &[S_T0])?;
    sop(
        b,
        format!("s_mul_i32 s{S_T0}, s{S_CHUNK}, {}", lit(64)),
        &[S_T0],
        &[S_CHUNK],
    )?; // chunk bytes
    sop(
        b,
        format!("s_mul_i32 s{S_S0B}, s{S_W}, s{S_T0}"),
        &[S_S0B],
        &[S_W, S_T0],
    )?;
    sop(
        b,
        format!("s_lshl_b32 s{S_K4}, s{S_K}, {}", wf.elem_shift()),
        &[S_K4],
        &[S_K],
    )?; // row bytes
    if wf == WFmt::F16 {
        // the wave's weight byte offset is half its (F32-sized, 64 B / step) X byte offset
        sop(
            b,
            format!("s_lshr_b32 s{S_S0W}, s{S_S0B}, 1"),
            &[S_S0W],
            &[S_S0B],
        )?;
    }
    sop(
        b,
        format!("s_mov_b32 s{S_2048}, 0x45000000"),
        &[S_2048],
        &[],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{S_PSEL}, 0x76543210"),
        &[S_PSEL],
        &[],
    )?;
    sop(b, format!("s_mov_b32 s{S_LH}, 0xffff0000"), &[S_LH], &[])?;
    // weight byte offset: (row0 + lm) * row bytes + wave K offset (in weight bytes)
    let s_woff = if wf == WFmt::F16 { S_S0W } else { S_S0B };
    a(b, format!("v_add_nc_u32_e32 v{V_T0}, s{S_ROW0}, v{V_LM}"))?;
    a(b, format!("v_mul_lo_u32 v{V_BOFF}, v{V_T0}, s{S_K4}"))?;
    a(
        b,
        format!("v_add_nc_u32_e32 v{V_BOFF}, s{s_woff}, v{V_BOFF}"),
    )?;
    // X table base of the wave: X + s0 * 64 bytes (s0 * 64 is the K offset in bytes of the wave's first step * 16 floats
    // * 4 = chunk * w * 64).
    op(
        b,
        format!(
            "{} s{S_XB}, s{S_X1}, s{S_S0B}",
            super::common::s_add_u32(arch)
        ),
        &[s(S_XB)],
        &[s(S_X1), s(S_S0B)],
    )?;
    op(
        b,
        format!(
            "{} s{}, s{}, 0",
            super::common::s_addc_u32(arch),
            S_XB + 1,
            S_X1 + 1
        ),
        &[s(S_XB + 1)],
        &[s(S_X1 + 1)],
    )?;
    sop(
        b,
        format!("s_lshl_b32 s{S_NPM1}, s{S_CHUNK}, 3"),
        &[S_NPM1],
        &[S_CHUNK],
    )?; // pairs
    sop(
        b,
        format!("s_sub_u32 s{S_NPM1}, s{S_NPM1}, 1"),
        &[S_NPM1],
        &[S_NPM1],
    )?;
    sop(
        b,
        format!("s_mul_i32 s{S_T0}, s{S_W}, {}", lit(XS_STRIDE)),
        &[S_T0],
        &[S_W],
    )?;
    a(b, format!("v_mov_b32_e32 v{V_XA}, s{S_T0}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_RA}, 2, v{V_LM}"))?;
    a(b, format!("v_add_nc_u32_e32 v{V_RA}, s{S_RA}, v{V_RA}"))?;
    // accumulators from +0
    for r in 0..8u8 {
        vmov(b, V_HH + r, "0")?;
        vmov(b, V_CR + r, "0")?;
    }
    // The packed-half registers are written one half at a time (`.l` then `.h`, `mixlo` then `mixhi`): define them
    // once so no half is read undefined.
    for r in 0..16u8 {
        vmov(b, V_WH + r, "0")?;
    }
    // ---- x staging loads (9 pair loads per lane), then the first ring of weight loads
    let xin = V_XH; // 18 registers 176..193
    for t in 0..9u8 {
        a(
            b,
            format!(
                "v_add_nc_u32_e32 v{V_SC0}, {}, v{V_LANE}",
                lit(32 * u32::from(t))
            ),
        )?;
        a(b, format!("v_min_u32_e32 v{V_SC0}, s{S_NPM1}, v{V_SC0}"))?;
        a(b, format!("v_lshlrev_b32_e32 v{V_SC0}, 3, v{V_SC0}"))?;
        gld(b, 2, xin + 2 * t, V_SC0, S_XB, 0)?;
    }
    for u in 0..RING {
        for q in 0..(wf.step_bytes() / 16) as u8 {
            gld(
                b,
                4,
                ring_reg(u, wf) + 4 * q,
                V_BOFF,
                S_W1,
                u32::from(u) * wf.step_bytes() + 16 * u32::from(q),
            )?;
        }
    }
    // ---- x split into the wave's LDS table: pair p -> hi dword at (p / 8) * 64 + (p % 8) * 4, lo dword 32 above
    // The ninth pair first (its inputs sit in the registers the block's outputs reuse), then the other eight as one block.
    let stage_store = |b: &mut Builder, t: u8, vh: u8, vl: u8| -> R {
        a(
            b,
            format!(
                "v_add_nc_u32_e32 v{V_SC0}, {}, v{V_LANE}",
                lit(32 * u32::from(t))
            ),
        )?;
        a(b, format!("v_min_u32_e32 v{V_SC0}, s{S_NPM1}, v{V_SC0}"))?;
        a(b, format!("v_lshrrev_b32_e32 v{}, 3, v{V_SC0}", V_SC0 + 1))?;
        a(
            b,
            format!("v_lshlrev_b32_e32 v{}, 6, v{}", V_SC0 + 1, V_SC0 + 1),
        )?;
        a(b, format!("v_and_b32_e32 v{}, 7, v{V_SC0}", V_SC0 + 2))?;
        a(
            b,
            format!("v_lshlrev_b32_e32 v{}, 2, v{}", V_SC0 + 2, V_SC0 + 2),
        )?;
        a(
            b,
            format!(
                "v_add_nc_u32_e32 v{}, v{}, v{}",
                V_SC0 + 1,
                V_SC0 + 1,
                V_SC0 + 2
            ),
        )?;
        a(
            b,
            format!("v_add_nc_u32_e32 v{}, v{}, v{V_XA}", V_SC0 + 1, V_SC0 + 1),
        )?;
        ds_st(b, xs, V_SC0 + 1, vh, 0)?;
        ds_st(b, xs, V_SC0 + 1, vl, 32)
    };
    split_pair(
        b,
        V_XL + 10,
        V_XL + 11,
        Src::V(xin + 16),
        Src::V(xin + 17),
        V_D0,
        V_D1,
        S_2048,
    )?;
    stage_store(b, 8, V_XL + 10, V_XL + 11)?;
    split_block(
        b,
        8,
        &|j| V_WH + j,
        &|j| V_WL + j,
        &|j| Src::V(xin + 2 * j),
        &|j| Src::V(xin + 2 * j + 1),
        V_DD,
        S_2048,
    )?;
    for t in 0..8u8 {
        stage_store(b, t, V_WH + t, V_WL + t)?;
    }
    if wf == WFmt::F16 {
        // the x staging used the wh / wl block as scratch: `wl` must be +0 from here on and is never written again
        for r in 0..8u8 {
            vmov(b, V_WL + r, "0")?;
        }
    }
    b.barrier(&[Transition::Ready(xs)])?;
    // ---- main loop: (chunk / 9 - 1) iterations with refills, then the last iteration without
    let head = lab.next("step");
    b.loop_(&head, |b| {
        for u in 0..RING {
            down_step(b, xs, u, true, wf)?;
        }
        a(
            b,
            format!(
                "v_add_nc_u32_e32 v{V_BOFF}, {}, v{V_BOFF}",
                lit(u32::from(RING) * wf.step_bytes())
            ),
        )?;
        a(
            b,
            format!(
                "v_add_nc_u32_e32 v{V_XA}, {}, v{V_XA}",
                lit(u32::from(RING) * 64)
            ),
        )?;
        sop(
            b,
            format!("s_sub_u32 s{S_CNT}, s{S_CNT}, 1"),
            &[S_CNT],
            &[S_CNT],
        )?;
        cmp(b, format!("s_cmp_lg_u32 s{S_CNT}, 0"), &[S_CNT])?;
        br(b, format!("s_cbranch_scc1 {head}"))
    })?;
    for u in 0..RING {
        down_step(b, xs, u, false, wf)?;
    }
    // ---- epilogue: p = fma(cr0, 2^-11, hh0); both lane halves carry lane lm's row-0 value
    a(b, format!("v_fma_f32 v{V_P}, v{V_CR}, 0x3a000000, v{V_HH}"))?;
    op(
        b,
        format!("v_permlanex16_b32 v{V_PT}, v{V_P}, s{S_PSEL}, 0xfedcba98"),
        &[v(V_PT)],
        &[v(V_P), s(S_PSEL)],
    )?;
    op(
        b,
        format!("v_cndmask_b32_e64 v{V_P}, v{V_P}, v{V_PT}, s{S_LH}"),
        &[v(V_P)],
        &[v(V_P), v(V_PT), s(S_LH)],
    )?;
    // waves > 0 publish; wave 0 sums in wave order and stores
    let nopub = lab.next("nopub");
    let tail = lab.next("tail");
    cmp(b, format!("s_cmp_eq_u32 s{S_W}, 0"), &[S_W])?;
    br(b, format!("s_cbranch_scc1 {nopub}"))?;
    // slot row (w - 1): address = (w - 1) * 64 + lm * 4 + RED_BASE
    ds_st(b, red, V_RA, V_P, RED_BASE - 64)?;
    b.label(&nopub)?;
    b.barrier(&[Transition::Ready(red)])?;
    cmp(b, format!("s_cmp_lg_u32 s{S_W}, 0"), &[S_W])?;
    br(b, format!("s_cbranch_scc1 {tail}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_SC0}, 2, v{V_LM}"))?;
    for w in 1..8u32 {
        ds_ld(b, red, V_SC0 + 1, V_SC0, RED_BASE + (w - 1) * 64)?;
        a(b, format!("v_add_f32_e32 v{V_P}, v{V_P}, v{}", V_SC0 + 1))?;
    }
    a(b, format!("v_add_nc_u32_e32 v{V_SC0}, s{S_ROW0}, v{V_LM}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{V_SC0}, 2, v{V_SC0}"))?;
    gst(b, V_P, V_SC0, S_Y1, 0)?;
    b.label(&tail)?;
    b.wait_all()?;
    b.control(Sop::End.encode(arch)?)?;
    b.label(&exit)?;
    b.control(Sop::End.encode(arch)?)
}

// ======================================================================================================
// blend
// ======================================================================================================
// SGPRs (g occupies 40..103)
const B_T0: u8 = 16; // loaded kernarg scratch 16..23
const B_G: u8 = 24; // selected pairs: gain, forget, g, cur, msg, out
const B_F: u8 = 26;
const B_X: u8 = 28;
const B_CU: u8 = 30;
const B_MS: u8 = 32;
const B_OUT: u8 = 34;
const B_M: u8 = 36;
const B_K: u8 = 37;
const B_Z: u8 = 38;
const B_BX: u8 = 39;
const B_GV: u8 = 40; // g values 40..103
const B_END: u8 = 104;
// constants / scratch SGPRs live in the kernarg scratch area after the pointers are selected
const B_2048: u8 = 17;
const B_PSEL: u8 = 18;
const B_LH: u8 = 19;
const B_C0: u8 = 20;
const B_MASK: u8 = 22; // lane mask pair 22,23
const B_ROW0: u8 = 16;

// VGPRs
const BV_TID: u8 = 0;
const BV_LM: u8 = 1;
const BV_GOFF: u8 = 2;
const BV_COFF: u8 = 3;
const BV_GROW: u8 = 16; // gain row 16..47 (128 B of F16)
const BV_FROW: u8 = 48; // forget row 48..79
const BV_HHG: u8 = 80;
const BV_CRG: u8 = 88;
const BV_HHF: u8 = 96;
const BV_CRF: u8 = 104;
const BV_XH: u8 = 112;
const BV_XL: u8 = 120;
const BV_WL: u8 = 128; // eight +0 registers: the `wl` operand of every step (weights are F16, `wh` is the row itself)
const BV_D0: u8 = 136;
const BV_D1: u8 = 137;
const BV_CUR: u8 = 138;
const BV_MSG: u8 = 139;
const BV_A: u8 = 140;
const BV_F: u8 = 141;
const BV_PT: u8 = 142;
const BV_TA: u8 = 143;
const BV_TF: u8 = 144;
const BV_OUT: u8 = 145;
const BV_X0: u8 = 146; // tanh scratch 146..149
const BV_DD: u8 = 152; // split_block scratch 152..167
const BV_END: u8 = 168;

pub fn emit_blend(arch: Arch) -> Result<Emitted, String> {
    check_arch(arch)?;
    let kspec = spec(
        arch,
        KERNEL_ID_BLEND,
        "blend",
        symbol_blend(arch),
        kernargs_blend(),
        BLEND_BLOCK as u16,
        0,
    );
    let ids = wg_ids(&kspec)?;
    let mut b = Builder::new(kspec, plan(BV_END, B_END, ids)?);
    b.enable_workgroup_id_z();
    b.enable_delay_alu();
    blend_kernel(&mut b, ids)?;
    b.finish()
}

pub fn emit_module_blend(
    arch: Arch,
) -> Result<(Vec<Emitted>, String, super::iu4_gemm::ModuleProof), String> {
    let emitted = vec![emit_blend(arch)?];
    let (text, proof) = super::iu4_gemm::module(&emitted, &module_blend(arch))?;
    Ok((emitted, text, proof))
}

fn blend_kernel(b: &mut Builder, ids: [u8; 3]) -> R {
    let arch = b.spec.arch;
    let mut lab = Lab(0);
    let exit = lab.next("exit");
    // ---- scalar prologue: domain guards, then one pointer set at a time through the scratch octet
    smem(b, B_M, 2, KARG, 192)?;
    sop(
        b,
        format!("s_mov_b32 s{B_BX}, s{}", ids[0]),
        &[B_BX],
        &[ids[0]],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{B_Z}, s{}", ids[2]),
        &[B_Z],
        &[ids[2]],
    )?;
    sop(b, format!("s_and_b32 s{B_T0}, s{B_M}, 15"), &[B_T0], &[B_M])?;
    cmp(b, format!("s_cmp_lg_u32 s{B_T0}, 0"), &[B_T0])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(b, format!("s_cmp_gt_u32 s{B_Z}, 3"), &[B_Z])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    cmp(b, format!("s_cmp_lg_u32 s{B_K}, {}", lit(BLEND_K)), &[B_K])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    sop(
        b,
        format!("s_lshl_b32 s{B_T0}, s{B_BX}, 4"),
        &[B_T0],
        &[B_BX],
    )?;
    cmp(b, format!("s_cmp_ge_u32 s{B_T0}, s{B_M}"), &[B_T0, B_M])?;
    br(b, format!("s_cbranch_scc1 {exit}"))?;
    // row0 (rows) is kept in B_ROW0 = s16 until the pointer sets are done: reload it from bx afterwards.
    for (k, dst) in [B_G, B_F, B_X, B_CU, B_MS, B_OUT].into_iter().enumerate() {
        smem(b, B_T0, 8, KARG, 32 * k as u32)?;
        select4(b, dst, B_T0, B_Z)?;
    }
    // constants and the lane masks
    sop(
        b,
        format!("s_mov_b32 s{B_2048}, 0x45000000"),
        &[B_2048],
        &[],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{B_PSEL}, 0x76543210"),
        &[B_PSEL],
        &[],
    )?;
    sop(b, format!("s_mov_b32 s{B_LH}, 0xffff0000"), &[B_LH], &[])?;
    sop(b, format!("s_mov_b32 s{B_C0}, 0xbbbac73d"), &[B_C0], &[])?;
    sop(
        b,
        format!("s_lshl_b32 s{B_ROW0}, s{B_BX}, 4"),
        &[B_ROW0],
        &[B_BX],
    )?;
    // lane constants: gain / forget row byte offset (row0 + lm) * 128 (F16 rows), cur / msg / out byte offset lm * 4
    // (the pointers are advanced by row0 * 4 below).
    a(b, format!("v_and_b32_e32 v{BV_LM}, 15, v{BV_TID}"))?;
    a(
        b,
        format!("v_add_nc_u32_e32 v{BV_GOFF}, s{B_ROW0}, v{BV_LM}"),
    )?;
    a(b, format!("v_lshlrev_b32_e32 v{BV_GOFF}, 7, v{BV_GOFF}"))?;
    a(b, format!("v_lshlrev_b32_e32 v{BV_COFF}, 2, v{BV_LM}"))?;
    // g (64 floats) through the scalar cache
    for k in 0..8u8 {
        smem(b, B_GV + 8 * k, 8, B_X, 32 * u32::from(k))?;
    }
    // cur / msg / out pointers advanced by row0 * 4
    sop(
        b,
        format!("s_lshl_b32 s{B_T0}, s{B_ROW0}, 2"),
        &[B_T0],
        &[B_ROW0],
    )?;
    for p in [B_CU, B_MS, B_OUT] {
        op(
            b,
            format!("{} s{p}, s{p}, s{B_T0}", super::common::s_add_u32(arch)),
            &[s(p)],
            &[s(p), s(B_T0)],
        )?;
        op(
            b,
            format!(
                "{} s{}, s{}, 0",
                super::common::s_addc_u32(arch),
                p + 1,
                p + 1
            ),
            &[s(p + 1)],
            &[s(p + 1)],
        )?;
    }
    // ---- all loads in flight: gain row, forget row (8 b128 each), cur, msg
    for i in 0..8u8 {
        gld(b, 4, BV_GROW + 4 * i, BV_GOFF, B_G, 16 * u32::from(i))?;
    }
    for i in 0..8u8 {
        gld(b, 4, BV_FROW + 4 * i, BV_GOFF, B_F, 16 * u32::from(i))?;
    }
    gld(b, 1, BV_CUR, BV_COFF, B_CU, 0)?;
    gld(b, 1, BV_MSG, BV_COFF, B_MS, 0)?;
    for r in 0..8u8 {
        vmov(b, BV_HHG + r, "0")?;
        vmov(b, BV_CRG + r, "0")?;
        vmov(b, BV_HHF + r, "0")?;
        vmov(b, BV_CRF + r, "0")?;
    }
    // XH, XL and WL (24 registers, contiguous): the x halves are written one half at a time; WL stays +0.
    for r in 0..24u8 {
        vmov(b, BV_XH + r, "0")?;
    }
    // ---- four K steps
    for step in 0..4u8 {
        split_block(
            b,
            8,
            &|j| BV_XH + j,
            &|j| BV_XL + j,
            &|j| Src::S(B_GV + 16 * step + 2 * j),
            &|j| Src::S(B_GV + 16 * step + 2 * j + 1),
            BV_DD,
            B_2048,
        )?;
        for (row, hh, cr) in [(BV_GROW, BV_HHG, BV_CRG), (BV_FROW, BV_HHF, BV_CRF)] {
            // the F16 weights of the step are the row registers [8 step, 8 step + 8): `wh` in place
            let wh = row + 8 * step;
            wmma(b, cr, BV_XH, BV_WL)?;
            wmma(b, hh, BV_XH, wh)?;
            wmma(b, cr, BV_XL, wh)?;
        }
    }
    // ---- epilogue: a = fma(crG0, 2^-11, hhG0), f = fma(crF0, 2^-11, hhF0), both lane halves carry row 0
    a(
        b,
        format!("v_fma_f32 v{BV_A}, v{BV_CRG}, 0x3a000000, v{BV_HHG}"),
    )?;
    a(
        b,
        format!("v_fma_f32 v{BV_F}, v{BV_CRF}, 0x3a000000, v{BV_HHF}"),
    )?;
    for x in [BV_A, BV_F] {
        op(
            b,
            format!("v_permlanex16_b32 v{BV_PT}, v{x}, s{B_PSEL}, 0xfedcba98"),
            &[v(BV_PT)],
            &[v(x), s(B_PSEL)],
        )?;
        op(
            b,
            format!("v_cndmask_b32_e64 v{x}, v{x}, v{BV_PT}, s{B_LH}"),
            &[v(x)],
            &[v(x), v(BV_PT), s(B_LH)],
        )?;
    }
    crate::libm::tanhf(b, BV_TF, BV_F, BV_X0, B_MASK, B_C0)?;
    crate::libm::tanhf(b, BV_TA, BV_A, BV_X0, B_MASK, B_C0)?;
    // out = fma(ta, msg, fma(-cur, tf, cur))
    a(
        b,
        format!("v_fma_f32 v{BV_OUT}, -v{BV_CUR}, v{BV_TF}, v{BV_CUR}"),
    )?;
    op(
        b,
        format!("v_fmac_f32_e32 v{BV_OUT}, v{BV_TA}, v{BV_MSG}"),
        &[v(BV_OUT)],
        &[v(BV_OUT), v(BV_TA), v(BV_MSG)],
    )?;
    gst(b, BV_OUT, BV_COFF, B_OUT, 0)?;
    b.wait_all()?;
    b.control(Sop::End.encode(arch)?)?;
    b.label(&exit)?;
    b.control(Sop::End.encode(arch)?)
}

// ---- shape contracts ---------------------------------------------------------------------------------
const COUNTED: [&str; 14] = [
    "s_load_b32",
    "s_load_b64",
    "s_load_b256",
    "global_load_b32",
    "global_load_b64",
    "global_load_b128",
    "global_store_b32",
    "ds_store_b32",
    "ds_load_b32",
    "ds_load_b128",
    "v_wmma_f32_16x16x16_f16",
    "s_barrier",
    "s_endpgm",
    "v_exp_f32",
];

fn contract_of(symbol: String, e: &Emitted, vend: u8, send: u8, lds: u32) -> serde_json::Value {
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
        "symbol": symbol, "counts": counts,
        "forbidden": ["scratch_*", "flat_*", "buffer_*", "global_atomic_*", "ds_add_*", "ds_sub_*", "ds_rsub_*", "ds_inc_*",
                      "ds_dec_*", "ds_min_*", "ds_max_*", "ds_and_*", "ds_or_*", "ds_xor_*", "ds_mskor_*", "ds_cmpst*", "ds_cmpstore*",
                      "ds_wrxchg*", "ds_append", "ds_consume", "ds_gws_*", "ds_bpermute*", "ds_permute*", "s_setpc*", "s_swappc*"],
        "vgpr_max": vend, "sgpr_max": send,
        "require_wave32": true, "require_zero_spills": true, "require_zero_private": true,
        "launch_dynamic_lds_bytes": 0,
        "group_segment_fixed_bytes": lds,
    })
}
pub fn contract_down(arch: Arch, e: &Emitted) -> serde_json::Value {
    contract_of(symbol_down(arch), e, V_END_DOWN, S_END_DOWN, DOWN_LDS)
}
pub fn contract_blend(arch: Arch, e: &Emitted) -> serde_json::Value {
    contract_of(symbol_blend(arch), e, BV_END, B_END, 0)
}
pub fn contract_down_h(arch: Arch, e: &Emitted) -> serde_json::Value {
    contract_of(symbol_down_h(arch), e, V_END_DOWN, S_END_DOWN, DOWN_LDS)
}

// ---- Host-side domain gate (the fail-closed point) -------------------------------------------------------
//
// The device kernels (certified, left as is) silently return before any write outside their domain. A
// launch that falls outside it would therefore be a no-op that leaves the output stale, so every host entry
// that builds a twin launch goes through `down_grid` / `blend_grid`, which refuse such shapes.

/// Grid for a `down` twin launch of `P` problems of shape `[m, k]`, or an error outside the kernel domain
/// (`M % 16 == 0`, `M > 0`, `K % 1152 == 0`, `2304 <= K <= 4608`, `1 <= P <= 4`).
pub fn down_grid(m: usize, k: usize, p: usize) -> Result<[u32; 3], String> {
    if m == 0 || m % 16 != 0 {
        return Err(format!(
            "hilo down twin: M={m} outside domain (M % 16 == 0, M > 0)"
        ));
    }
    if k % 1152 != 0 || k < DOWN_MIN_K as usize || k > DOWN_MAX_K as usize {
        return Err(format!(
            "hilo down twin: K={k} outside domain (K % 1152 == 0, {DOWN_MIN_K} <= K <= {DOWN_MAX_K})"
        ));
    }
    if p == 0 || p > MAX_PROBLEMS as usize {
        return Err(format!(
            "hilo down twin: P={p} outside domain (1..={MAX_PROBLEMS})"
        ));
    }
    Ok([(m / 16) as u32, 1, p as u32])
}

/// Grid for a `blend` twin launch (`K == 64`, `M % 16 == 0`, `M > 0`, `1 <= P <= 4`), else an error.
pub fn blend_grid(m: usize, k: usize, p: usize) -> Result<[u32; 3], String> {
    if m == 0 || m % 16 != 0 {
        return Err(format!(
            "hilo blend twin: M={m} outside domain (M % 16 == 0, M > 0)"
        ));
    }
    if k != BLEND_K as usize {
        return Err(format!(
            "hilo blend twin: K={k} outside domain (K == {BLEND_K})"
        ));
    }
    if p == 0 || p > MAX_PROBLEMS as usize {
        return Err(format!(
            "hilo blend twin: P={p} outside domain (1..={MAX_PROBLEMS})"
        ));
    }
    Ok([(m / 16) as u32, 1, p as u32])
}

/// `down` / `down_h` shapes `(M, K)` the hardware oracle covers (all with P = 1..=4; `tests/inkling2_hilo_hw.rs`):
/// the F32 twin for the dynamic conv taps, the F16 twin for the controllers.
pub const ORACLE_DOWN_SHAPES: [(usize, usize); 8] = [
    (64, 4608),
    (64, 2304),
    (16, 2304),
    (16, 4608),
    (48, 3456),
    (128, 4608),
    (32, 2304),
    (80, 3456),
];

/// Which engine runs a decode-step controller launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Pm,
    Hipcc,
    /// The attention sink `[24, 2304]`, P=1: the separately named explicit-pointer hipcc object
    /// `inkling2_gemm_hilo_f32_r1_own_gfx11` (`rdna_compute::inkling2_hilo::INKLING2_HILO_SINK_GFX11_SYMBOL`),
    /// the only hipcc symbol an owned program may bind for a hilo sink.
    HipccSinkOwned,
}

/// The one shape the owned sink object is built for: `(m, k, p)`.
pub const SINK_OWNED_SHAPE: (usize, usize, usize) = (24, 2304, 1);

/// The decode step's controller-side launch kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchKind {
    /// Controller down `[64, 4608]` + blend `[2304, 64]` chain.
    Controller,
    /// Sink projection `[24, 2304]`.
    SinkDown,
    /// Dynamic conv-tap projection `[32, 2304]`.
    DynTapDown,
}

/// One decode-step occurrence: `count` launches per token of `kind` with `p` problems of `[m, k]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Occurrence {
    pub kind: LaunchKind,
    pub m: usize,
    pub k: usize,
    pub p: usize,
    pub count: usize,
}

/// The decode step's controller launches (counts from `hipfire-arch-inkling2/src/gpu_prefill.rs`: the
/// controller chain per visit at P=3 and P=1, 24 each; sink `[24, 2304]` on all 48 visits; dynamic taps
/// `[32, 2304]` P=2 on the 8 full-attention visits).
pub const DECODE_STEP: [Occurrence; 4] = [
    Occurrence {
        kind: LaunchKind::Controller,
        m: 64,
        k: 4608,
        p: 3,
        count: 24,
    },
    Occurrence {
        kind: LaunchKind::Controller,
        m: 64,
        k: 4608,
        p: 1,
        count: 24,
    },
    Occurrence {
        kind: LaunchKind::SinkDown,
        m: 24,
        k: 2304,
        p: 1,
        count: 48,
    },
    Occurrence {
        kind: LaunchKind::DynTapDown,
        m: 32,
        k: 2304,
        p: 2,
        count: 8,
    },
];

/// Engine for an occurrence. Sinks run on the owned hipcc sink object only at exactly
/// [`SINK_OWNED_SHAPE`] (any other sink shape stays plain `Hipcc`, which an owned program must refuse); dynamic taps run on the twin only when in domain AND
/// covered by the oracle; the controller chain only when both its down and blend launches are in domain.
pub fn classify(o: &Occurrence) -> Engine {
    let down_ok = down_grid(o.m, o.k, o.p).is_ok();
    match o.kind {
        LaunchKind::SinkDown => {
            if (o.m, o.k, o.p) == SINK_OWNED_SHAPE {
                Engine::HipccSinkOwned
            } else {
                Engine::Hipcc
            }
        }
        LaunchKind::DynTapDown => {
            if down_ok && ORACLE_DOWN_SHAPES.contains(&(o.m, o.k)) {
                Engine::Pm
            } else {
                Engine::Hipcc
            }
        }
        LaunchKind::Controller => {
            if down_ok && blend_grid(2304, BLEND_K as usize, o.p).is_ok() {
                Engine::Pm
            } else {
                Engine::Hipcc
            }
        }
    }
}

/// The PM `down` kernel id of a decode-step launch kind: the controller down reads the compact F16 backing
/// ([`KERNEL_ID_DOWN_H`]), the dynamic conv taps stay F32 ([`KERNEL_ID_DOWN`]); the sink never runs on a twin.
pub fn down_kernel_id(kind: LaunchKind) -> Option<&'static str> {
    match kind {
        LaunchKind::Controller => Some(KERNEL_ID_DOWN_H),
        LaunchKind::DynTapDown => Some(KERNEL_ID_DOWN),
        LaunchKind::SinkDown => None,
    }
}

/// The PM `down` symbol of a decode-step launch kind on `arch` (see [`down_kernel_id`]).
pub fn down_symbol(kind: LaunchKind, arch: Arch) -> Option<String> {
    match kind {
        LaunchKind::Controller => Some(symbol_down_h(arch)),
        LaunchKind::DynTapDown => Some(symbol_down(arch)),
        LaunchKind::SinkDown => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_on_gfx11() {
        for arch in [Arch::Gfx1100, Arch::Gfx1151] {
            let d = emit_down(arch).unwrap_or_else(|e| panic!("down {}: {e}", arch.name()));
            assert!(d.s_text.contains(&symbol_down(arch)));
            let h = emit_down_h(arch).unwrap_or_else(|e| panic!("down_h {}: {e}", arch.name()));
            assert!(h.s_text.contains(&symbol_down_h(arch)));
            let bl = emit_blend(arch).unwrap_or_else(|e| panic!("blend {}: {e}", arch.name()));
            assert!(bl.s_text.contains(&symbol_blend(arch)));
            emit_module_down(arch).unwrap_or_else(|e| panic!("module down {}: {e}", arch.name()));
            emit_module_down_h(arch)
                .unwrap_or_else(|e| panic!("module down_h {}: {e}", arch.name()));
            emit_module_blend(arch).unwrap_or_else(|e| panic!("module blend {}: {e}", arch.name()));
        }
    }

    fn count(e: &Emitted, name: &str) -> usize {
        e.s_text
            .lines()
            .filter(|l| l.trim().split_whitespace().next() == Some(name))
            .count()
    }

    /// Emission is deterministic (the F32 twin the dynamic taps run on is untouched by the F16 variant), and the F16
    /// twins carry exactly the structural differences of the compact format: half the weight loads, the same three
    /// WMMAs per step, no weight split.
    #[test]
    fn f16_twins_structure() {
        for arch in [Arch::Gfx1100, Arch::Gfx1151] {
            let d = emit_down(arch).unwrap();
            assert_eq!(
                d.s_text,
                emit_down(arch).unwrap().s_text,
                "down deterministic"
            );
            let h = emit_down_h(arch).unwrap();
            assert_eq!(h.s_text, emit_down_h(arch).unwrap().s_text);
            assert_ne!(d.s_text, h.s_text);
            // 9 ring slots, initial fill + the loop body's refills (the last iteration has none).
            assert_eq!(count(&d, "global_load_b128"), 2 * 9 * 4);
            assert_eq!(count(&h, "global_load_b128"), 2 * 9 * 2);
            assert_eq!(count(&d, "v_wmma_f32_16x16x16_f16"), 2 * 9 * 3);
            assert_eq!(count(&h, "v_wmma_f32_16x16x16_f16"), 2 * 9 * 3);
            assert_eq!(count(&d, "ds_load_b128"), 2 * 9 * 4);
            assert_eq!(count(&h, "ds_load_b128"), 2 * 9 * 4);
            let bl = emit_blend(arch).unwrap();
            assert_eq!(bl.s_text, emit_blend(arch).unwrap().s_text);
            assert_eq!(count(&bl, "global_load_b128"), 2 * 8);
            assert_eq!(count(&bl, "v_wmma_f32_16x16x16_f16"), 4 * 2 * 3);
            // The F16 weights are consumed unsplit: the F16 down splits only the x staging (nine pairs), the F32
            // down additionally one block of eight pairs per ring step, and the F32-weight blend's 16 pairs per
            // step are gone (the blend splits only g).
            assert!(count(&h, "v_cvt_f16_f32_e64") < count(&d, "v_cvt_f16_f32_e64"));
            assert_eq!(count(&bl, "v_cvt_f16_f32_e64"), 4 * 16);
        }
    }

    #[test]
    fn down_kernel_selection() {
        let ids: Vec<_> = DECODE_STEP.iter().map(|o| down_kernel_id(o.kind)).collect();
        assert_eq!(
            ids,
            [
                Some(KERNEL_ID_DOWN_H),
                Some(KERNEL_ID_DOWN_H),
                None,
                Some(KERNEL_ID_DOWN)
            ]
        );
        assert_eq!(
            down_symbol(LaunchKind::Controller, Arch::Gfx1100).as_deref(),
            Some("inkling2_hilo_down_h_pm_gfx1100")
        );
        assert_eq!(
            down_symbol(LaunchKind::DynTapDown, Arch::Gfx1100).as_deref(),
            Some("inkling2_hilo_down_pm_gfx1100")
        );
    }

    #[test]
    fn gfx1201_is_killed() {
        assert!(emit_down(Arch::Gfx1201).is_err());
        assert!(emit_blend(Arch::Gfx1201).is_err());
    }

    #[test]
    fn host_gate_refuses_out_of_domain() {
        assert_eq!(down_grid(64, 4608, 3), Ok([4, 1, 3]));
        assert_eq!(down_grid(32, 2304, 2), Ok([2, 1, 2]));
        assert!(down_grid(24, 2304, 1).is_err(), "sink M=24");
        assert!(down_grid(0, 2304, 1).is_err());
        assert!(down_grid(64, 1152, 1).is_err());
        assert!(down_grid(64, 5760, 1).is_err());
        assert!(down_grid(64, 4096, 1).is_err());
        assert!(down_grid(64, 4608, 5).is_err(), "unsupported P");
        assert!(down_grid(64, 4608, 0).is_err());
        assert_eq!(blend_grid(2304, 64, 3), Ok([144, 1, 3]));
        assert!(blend_grid(24, 64, 1).is_err());
        assert!(blend_grid(2304, 32, 1).is_err());
        assert!(blend_grid(2304, 64, 5).is_err(), "unsupported P");
    }

    #[test]
    fn decode_step_classification() {
        let eng: Vec<Engine> = DECODE_STEP.iter().map(classify).collect();
        assert_eq!(
            eng,
            [Engine::Pm, Engine::Pm, Engine::HipccSinkOwned, Engine::Pm]
        );
        // Any other sink shape never maps to the owned sink object.
        for (m, k, p) in [
            (24, 2304, 2),
            (16, 2304, 1),
            (32, 2304, 1),
            (24, 4608, 1),
            (25, 2304, 1),
        ] {
            let o = Occurrence {
                kind: LaunchKind::SinkDown,
                m,
                k,
                p,
                count: 48,
            };
            assert_eq!(classify(&o), Engine::Hipcc, "sink ({m}, {k}) P={p}");
        }
        // A dyn-tap shape that is in domain but not oracle-covered stays on hipcc.
        let uncovered = Occurrence {
            kind: LaunchKind::DynTapDown,
            m: 96,
            k: 2304,
            p: 2,
            count: 8,
        };
        assert!(down_grid(96, 2304, 2).is_ok());
        assert_eq!(classify(&uncovered), Engine::Hipcc);
        // Out-of-domain dyn-tap and P>4 controller fall back.
        let m24 = Occurrence {
            kind: LaunchKind::DynTapDown,
            m: 24,
            k: 2304,
            p: 2,
            count: 8,
        };
        assert_eq!(classify(&m24), Engine::Hipcc);
        let p5 = Occurrence {
            kind: LaunchKind::Controller,
            m: 64,
            k: 4608,
            p: 5,
            count: 1,
        };
        assert_eq!(classify(&p5), Engine::Hipcc);
    }

    /// The table's counts match the decode-step source: sinks on every visit, dynamic taps on full layers.
    #[test]
    fn decode_step_counts_match_gpu_prefill() {
        let src = include_str!("../../../hipfire-arch-inkling2/src/gpu_prefill.rs");
        let dyn_at = src.find("let dyn_kv = if swa {").expect("dyn_kv gate");
        let sink_at = src
            .find("let sinks = ar.f32(gpu, n * nh, \"sinks\")?;")
            .expect("sinks");
        assert!(
            sink_at > dyn_at,
            "sinks are computed after (outside) the swa-gated dyn taps"
        );
        assert!(
            src[dyn_at..sink_at].contains("None\n    } else {"),
            "dyn taps only when !swa"
        );
        assert!(src[dyn_at..sink_at].contains("nkv * cfg.conv_kernel"));
        let by = |k| DECODE_STEP.iter().find(|o| o.kind == k).unwrap();
        assert_eq!(by(LaunchKind::SinkDown).count, 48);
        assert_eq!(by(LaunchKind::DynTapDown).count, 8);
        assert_eq!(by(LaunchKind::SinkDown).m, 24);
        assert_eq!(by(LaunchKind::DynTapDown).m, 32);
    }
}
