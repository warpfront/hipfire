// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Builder-emitted (PeaceMaker) exact gfx1100 / gfx1151 (gfx11 wave32 WMMA) twin of the Inkling-2 router projection at one row:
//! `inkling2_router_f16_set_pm_<arch>` in the module `inkling2_router_pm_<arch>`.
//!
//! It replaces TWO hipcc launches of the incumbent decode chain on gfx11 with ONE: the F32 -> F16
//! activation conversion (`convert_f32_to_f16`, the shared `ensure_fp16_x` scratch conversion) and the F16
//! SET GEMM `gemm_mw16_set_wmma` (`Gpu::inkling2_router_f16_set`), at `n = 1`.
//!
//! ## Contract
//!
//! Own flat 32-byte explicit kernarg image (hipcc's by-value layout is not used): `W` (F16 `[M, 2304]`
//! row-major, 32-byte aligned) @0, `X` (F32 `[2304]`, the normed FFN row) @8, `Y` (F32 `[M]`, the router
//! logits row) @16, `M` (i32) @24, `K` (i32) @28. Grid `[M / 16, 1, 1]`, block 32 (one wave per 16 weight
//! rows), static LDS 4608 bytes. Domain (outside it the workgroup returns before any memory access):
//! `K == 2304` (Inkling-2 `n_embd`), `M > 0`, `M % 16 == 0`, `wg_x * 16 < M`.
//!
//! ## Arithmetic (bitwise the incumbent pair)
//!
//! * activation: `v_cvt_f16_f32` per element, round to nearest even, exactly the hipcc `(_Float16)x`
//!   of `convert_f32_to_f16`. It is staged once into LDS (the row is shared by every lane and every step).
//! * projection: per 16 weight rows, `acc = v_wmma_f32_16x16x16_f16(A_t, B_t, acc)` over `t = 0..143` ascending
//!   from `+0.0` (no split-K, one WMMA chain), `A_t` the row's F16 weights `[16 t, 16 t + 16)` loaded verbatim,
//!   `B_t` the converted activation `[16 t, 16 t + 16)` in every column (the incumbent's `safe_batch = 0` for
//!   `n = 1`: every B column is batch row 0), as `gemm_mw16_set_wmma`.
//! * epilogue: `Y[row] = 0.0f + acc` (the `+0` canonicalizes an `acc` of `-0`), lanes with column 0 only
//!   (`out_col < N == 1`).
//!
//! ## Schedule (free of numerical effect)
//!
//! The 144-step chain is fully unrolled. Sixteen K-steps of A (two `buffer_load_b128` per lane per step, 128
//! VGPRs) stay in flight: step `s` is consumed by its WMMA and the freed registers immediately reload step
//! `s + 16`. The B fragments (two broadcast `ds_load_b128` per step) rotate through a ring of four.
use super::common::{lit, op, s, smem, sop, sr, v, vr, SRD_WORD3};
use crate::insn::{Instruction, MemoryClass, Sop};
use crate::lds::Transition;
use crate::plan::Access;
use crate::reg::{Kind, Live};
use crate::{Arch, Builder, Emitted, KernargLayout, KernelSpec, RegPlan};

type R = Result<(), String>;

/// Threads per workgroup (one wave).
pub const BLOCK: u32 = 32;
/// Explicit kernarg bytes.
pub const KERNARG_BYTES: u32 = 32;
/// The one supported reduction width (Inkling-2 `n_embd`).
pub const K_EMBD: u32 = 2304;
/// Static LDS bytes (the F16 activation row).
pub const STATIC_LDS: u32 = K_EMBD * 2;
/// The kernel-spec id (`peacemaker-isa emit --kernel`).
pub const KERNEL_ID: &str = "inkling2_router_pm";

/// K16 WMMA steps of the chain.
const STEPS: u32 = K_EMBD / 16;
/// A K-steps in flight per lane.
const DEPTH: u32 = 16;
/// B ring depth.
const RING: u32 = 4;
/// F32 x4 chunks of the activation row per lane (`K / 4 / 32`).
const XCH: u32 = K_EMBD / 4 / BLOCK;

pub fn symbol(arch: Arch) -> String {
    format!("inkling2_router_f16_set_pm_{}", arch.name())
}
pub fn module(arch: Arch) -> String {
    format!("inkling2_router_pm_{}", arch.name())
}

/// The kernarg layout (explicit blob only; the hidden block is not used).
pub fn kernargs() -> KernargLayout {
    KernargLayout::new(KERNARG_BYTES)
        .pointer_access("W", 0, Access::ReadOnly)
        .pointer_access("X", 8, Access::ReadOnly)
        .pointer_access("Y", 16, Access::WriteOnly)
        .hidden("M", 24, 4, "by_value")
        .hidden("K", 28, 4, "by_value")
}

fn lbl(name: &str) -> String {
    format!(".Lrtr_{name}")
}

// ----------------------------------------------------------------------- SGPRs
const KARG: u8 = 0;
// Workgroup id X: the arch's declared position (`KernelSpec::workgroup_ids`).
const SRD_W: u8 = 24;
const SRD_X: u8 = 28;
const SRD_Y: u8 = 32;
// s_load_b256 of the 32 explicit bytes: W X Y M K.
const PW: u8 = 40;
const PX: u8 = 42;
const PY: u8 = 44;
const SM: u8 = 46;
const SK: u8 = 47;
const ST0: u8 = 48;
const ST1: u8 = 49;
const SROWB: u8 = 50;
const SOFF1: u8 = 51;
const SOFF2: u8 = 52;
const SOFF3: u8 = 53;
const MASK: u8 = 54; // even pair
const SGPR_BUDGET: u16 = 64;

// ----------------------------------------------------------------------- VGPRs
const TID: u8 = 0;
const VAOFF: u8 = 1;
const VXOFF: u8 = 2;
const VLDST: u8 = 3;
const VZERO: u8 = 4;
const VLH4: u8 = 5;
const VT0: u8 = 6;
const VT1: u8 = 7;
const ACC: u8 = 8;
const RINGB: u8 = 16;
const ABUF: u8 = RINGB + 8 * RING as u8; // 48
const XR: u8 = ABUF + 8 * DEPTH as u8; // 176
const VGPRS: u16 = XR as u16 + 4 * XCH as u16; // 248

fn ring(step: u32) -> u8 {
    RINGB + 8 * (step % RING) as u8
}
fn abuf(step: u32) -> u8 {
    ABUF + 8 * (step % DEPTH) as u8
}

fn plan(wgx: u8) -> Result<RegPlan, String> {
    let mut p = RegPlan::new(VGPRS, SGPR_BUDGET)?;
    let w = || Live::Whole;
    for (name, n) in [
        ("tid", TID),
        ("a_row_offset", VAOFF),
        ("x_offset", VXOFF),
        ("lds_store", VLDST),
        ("lds_zero", VZERO),
        ("lane_half_offset", VLH4),
        ("tmp0", VT0),
        ("tmp1", VT1),
    ] {
        p.v::<1>(name, n, w())?;
    }
    p.v::<8>("acc", ACC, w())?;
    for r in 0..RING as u8 {
        p.v::<8>("b_ring", RINGB + 8 * r, w())?;
    }
    for r in 0..DEPTH as u8 {
        p.v::<8>("a_frag", ABUF + 8 * r, w())?;
    }
    for i in 0..XCH as u8 {
        p.v::<4>("x_stage", XR + 4 * i, w())?;
    }
    p.s::<2>("kernarg_ptr", KARG, w())?;
    p.s::<1>("wg_x", wgx, w())?;
    for srd in [SRD_W, SRD_X, SRD_Y] {
        p.s::<4>("srd", srd, w())?;
    }
    p.s::<8>("kernargs", PW, w())?;
    for n in ST0..=SOFF3 {
        p.s::<1>("scalar", n, w())?;
    }
    p.s::<2>("lane_mask", MASK, w())?;
    Ok(p)
}

fn rs(base: u8, len: u8) -> String {
    if len == 1 {
        format!("v{base}")
    } else {
        format!("v[{base}:{}]", u16::from(base) + u16::from(len) - 1)
    }
}
fn off(imm: u32) -> String {
    if imm == 0 {
        String::new()
    } else {
        format!(" offset:{imm}")
    }
}

/// `buffer_load_b128 dst, v{voff}, s[srd], s{soff} offen offset:imm`
fn bload128(b: &mut Builder, dst: u8, voff: u8, srd: u8, soff: u8, imm: u32) -> R {
    b.push(
        Instruction::new(
            format!(
                "buffer_load_b128 {}, v{voff}, s[{srd}:{}], s{soff} offen{}",
                rs(dst, 4),
                srd + 3,
                off(imm)
            ),
            vec![vr(dst, 4)],
            vec![v(voff), sr(srd, 4), s(soff)],
        )
        .memory(MemoryClass::VmemLoad),
    )
}

/// `buffer_store_b32 data, v{voff}, s[srd], s{soff} offen offset:imm`
fn bstore32(b: &mut Builder, data: u8, voff: u8, srd: u8, soff: u8, imm: u32) -> R {
    b.push(
        Instruction::new(
            format!(
                "buffer_store_b32 v{data}, v{voff}, s[{srd}:{}], s{soff} offen{}",
                srd + 3,
                off(imm)
            ),
            vec![],
            vec![v(data), v(voff), sr(srd, 4), s(soff)],
        )
        .memory(MemoryClass::VmemStore),
    )
}

/// The two 16-byte loads of A step `step` (row bytes `32 step ..`), SGPR base chosen so the immediate fits.
fn a_load(b: &mut Builder, step: u32) -> R {
    let byte = step * 32;
    let (soff, base) = match byte {
        0..=2047 => (SZERO_SGPR, 0),
        2048..=4095 => (SOFF1, 2048),
        _ => (SOFF2, 4096),
    };
    for h in 0..2u32 {
        bload128(
            b,
            abuf(step) + 4 * h as u8,
            VAOFF,
            SRD_W,
            soff,
            byte - base + 16 * h,
        )?;
    }
    Ok(())
}
/// An SGPR holding 0 for the soffset of the first block.
const SZERO_SGPR: u8 = SOFF3;

/// The two broadcast 16-byte LDS reads of B step `step` into its ring register.
fn b_load(b: &mut Builder, slot: usize, step: u32) -> R {
    let dst = ring(step);
    for h in 0..2u8 {
        let d = dst + 4 * h;
        b.ds_load(
            slot,
            Instruction::new(
                format!(
                    "ds_load_b128 {}, v{VZERO}{}",
                    rs(d, 4),
                    off(step * 32 + 16 * u32::from(h))
                ),
                vec![vr(d, 4)],
                vec![v(VZERO)],
            )
            .memory(MemoryClass::DsLoad),
        )?;
    }
    Ok(())
}

fn wmma(b: &mut Builder, a: u8, bb: u8) -> R {
    op(
        b,
        format!(
            "v_wmma_f32_16x16x16_f16 {}, {}, {}, {}",
            rs(ACC, 8),
            rs(a, 8),
            rs(bb, 8),
            rs(ACC, 8)
        ),
        &[vr(ACC, 8)],
        &[vr(a, 8), vr(bb, 8), vr(ACC, 8)],
    )
}

fn kernel(b: &mut Builder, wgx: u8, slot: usize) -> R {
    let end = lbl("end");
    smem(b, PW, 8, KARG, 0)?;
    // Lane constants that need no kernargs.
    op(
        b,
        format!("v_and_b32_e32 v{VT0}, 15, v{TID}"),
        &[v(VT0)],
        &[v(TID)],
    )?; // ml
    op(
        b,
        format!("v_bfe_u32 v{VT1}, v{TID}, 4, 1"),
        &[v(VT1)],
        &[v(TID)],
    )?; // lh
    op(
        b,
        format!("v_lshlrev_b32_e32 v{VLH4}, 2, v{VT1}"),
        &[v(VLH4)],
        &[v(VT1)],
    )?;
    op(
        b,
        format!("v_lshlrev_b32_e32 v{VXOFF}, 4, v{TID}"),
        &[v(VXOFF)],
        &[v(TID)],
    )?; // tid * 16
    op(
        b,
        format!("v_lshlrev_b32_e32 v{VLDST}, 3, v{TID}"),
        &[v(VLDST)],
        &[v(TID)],
    )?; // tid * 8
    op(b, format!("v_mov_b32_e32 v{VZERO}, 0"), &[v(VZERO)], &[])?;
    for n in 0..8u8 {
        op(
            b,
            format!("v_mov_b32_e32 v{}, 0", ACC + n),
            &[v(ACC + n)],
            &[],
        )?;
    }
    // Domain: K == 2304, M > 0, M % 16 == 0, wg_x * 16 < M.
    sop(
        b,
        format!("s_cmp_lg_u32 s{SK}, {}", lit(K_EMBD)),
        &[],
        &[SK],
    )?;
    op(b, format!("s_cbranch_scc1 {end}"), &[], &[])?;
    sop(b, format!("s_cmp_lt_i32 s{SM}, 1"), &[], &[SM])?;
    op(b, format!("s_cbranch_scc1 {end}"), &[], &[])?;
    sop(b, format!("s_and_b32 s{ST0}, s{SM}, 15"), &[ST0], &[SM])?;
    sop(b, format!("s_cmp_lg_u32 s{ST0}, 0"), &[], &[ST0])?;
    op(b, format!("s_cbranch_scc1 {end}"), &[], &[])?;
    sop(b, format!("s_lshl_b32 s{ST0}, s{wgx}, 4"), &[ST0], &[wgx])?; // row_start
    sop(b, format!("s_cmp_ge_i32 s{ST0}, s{SM}"), &[], &[ST0, SM])?;
    op(b, format!("s_cbranch_scc1 {end}"), &[], &[])?;
    // Buffer descriptors: W bounded at M * K * 2, X at K * 4, Y at M * 4.
    sop(
        b,
        format!("s_mul_i32 s{ST1}, s{SM}, {}", lit(K_EMBD * 2)),
        &[ST1],
        &[SM],
    )?;
    sop(b, format!("s_lshl_b32 s{SROWB}, s{SM}, 2"), &[SROWB], &[SM])?;
    for (srd, p, records) in [(SRD_W, PW, ST1), (SRD_Y, PY, SROWB)] {
        sop(b, format!("s_mov_b32 s{srd}, s{p}"), &[srd], &[p])?;
        sop(
            b,
            format!("s_and_b32 s{}, s{}, 0xffff", srd + 1, p + 1),
            &[srd + 1],
            &[p + 1],
        )?;
        sop(
            b,
            format!("s_mov_b32 s{}, s{records}", srd + 2),
            &[srd + 2],
            &[records],
        )?;
        sop(
            b,
            format!("s_mov_b32 s{}, {}", srd + 3, lit(SRD_WORD3)),
            &[srd + 3],
            &[],
        )?;
    }
    sop(b, format!("s_mov_b32 s{SRD_X}, s{PX}"), &[SRD_X], &[PX])?;
    sop(
        b,
        format!("s_and_b32 s{}, s{}, 0xffff", SRD_X + 1, PX + 1),
        &[SRD_X + 1],
        &[PX + 1],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{}, {}", SRD_X + 2, lit(K_EMBD * 4)),
        &[SRD_X + 2],
        &[],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{}, {}", SRD_X + 3, lit(SRD_WORD3)),
        &[SRD_X + 3],
        &[],
    )?;
    // A row byte offset of the lane: (row_start + ml) * K * 2.
    op(
        b,
        format!("v_add_nc_u32_e32 v{VT0}, s{ST0}, v{VT0}"),
        &[v(VT0)],
        &[s(ST0), v(VT0)],
    )?;
    op(
        b,
        format!("v_mul_u32_u24_e32 v{VAOFF}, {}, v{VT0}", lit(K_EMBD * 2)),
        &[v(VAOFF)],
        &[v(VT0)],
    )?;
    sop(
        b,
        format!("s_lshl_b32 s{SROWB}, s{ST0}, 2"),
        &[SROWB],
        &[ST0],
    )?; // Y byte base
    sop(
        b,
        format!("s_mov_b32 s{SOFF1}, {}", lit(2048)),
        &[SOFF1],
        &[],
    )?;
    sop(
        b,
        format!("s_mov_b32 s{SOFF2}, {}", lit(4096)),
        &[SOFF2],
        &[],
    )?;
    sop(b, format!("s_mov_b32 s{SOFF3}, 0"), &[SOFF3], &[])?;
    // Activation row and the first A steps in flight together: the X loads first (their consumers wait only
    // for them), then A steps 0..DEPTH.
    for j in 0..XCH {
        let byte = j * 512;
        let (soff, base) = match byte {
            0..=4095 => (SZERO_SGPR, 0),
            4096..=8191 => (SOFF2, 4096),
            _ => {
                // 8192: one more SGPR value
                (SOFF3, 0)
            }
        };
        if byte >= 8192 {
            sop(b, format!("s_mov_b32 s{ST1}, {}", lit(8192)), &[ST1], &[])?;
            bload128(b, XR + 4 * j as u8, VXOFF, SRD_X, ST1, byte - 8192)?;
        } else {
            bload128(b, XR + 4 * j as u8, VXOFF, SRD_X, soff, byte - base)?;
        }
    }
    for st in 0..DEPTH {
        a_load(b, st)?;
    }
    // Convert (RNE) and stage into LDS: lane `l` owns chunk `l + 32 j` (4 floats -> 8 bytes at 8 chunk).
    for j in 0..XCH {
        let x = XR + 4 * j as u8;
        for k in 0..4u8 {
            op(
                b,
                format!("v_cvt_f16_f32_e64 v{}.l, v{}", x + k, x + k),
                &[v(x + k)],
                &[v(x + k)],
            )?;
        }
        for k in [0u8, 2] {
            op(
                b,
                format!("v_and_b32_e32 v{0}, 0xffff, v{0}", x + k),
                &[v(x + k)],
                &[v(x + k)],
            )?;
        }
        op(
            b,
            format!("v_lshl_or_b32 v{0}, v{1}, 16, v{0}", x, x + 1),
            &[v(x)],
            &[v(x + 1), v(x)],
        )?;
        op(
            b,
            format!("v_lshl_or_b32 v{0}, v{1}, 16, v{2}", x + 1, x + 3, x + 2),
            &[v(x + 1)],
            &[v(x + 3), v(x + 2)],
        )?;
        b.ds_store(
            slot,
            Instruction::new(
                format!("ds_store_b64 v{VLDST}, {}{}", rs(x, 2), off(j * 256)),
                vec![],
                vec![v(VLDST), vr(x, 2)],
            )
            .memory(MemoryClass::DsStore),
        )?;
    }
    b.barrier(&[Transition::Ready(slot)])?;
    for st in 0..RING {
        b_load(b, slot, st)?;
    }
    // The chain.
    for st in 0..STEPS {
        wmma(b, abuf(st), ring(st))?;
        if st + DEPTH < STEPS {
            a_load(b, st + DEPTH)?;
        }
        if st + RING < STEPS {
            b_load(b, slot, st + RING)?;
        }
    }
    // Epilogue: `0.0f + acc`, column-0 lanes only.
    for n in 0..8u8 {
        let a = ACC + n;
        op(b, format!("v_add_f32_e32 v{a}, 0, v{a}"), &[v(a)], &[v(a)])?;
    }
    op(
        b,
        format!("v_and_b32_e32 v{VT0}, 15, v{TID}"),
        &[v(VT0)],
        &[v(TID)],
    )?;
    op(
        b,
        format!("v_cmp_eq_u32_e64 s{MASK}, 0, v{VT0}"),
        &[s(MASK)],
        &[v(VT0)],
    )?;
    op(
        b,
        format!("s_and_b32 exec_lo, s{MASK}, exec_lo"),
        &[],
        &[s(MASK)],
    )?;
    for j in 0..8u8 {
        bstore32(b, ACC + j, VLH4, SRD_Y, SROWB, 8 * u32::from(j))?;
    }
    op(b, "s_mov_b32 exec_lo, -1", &[], &[])?;
    b.wait_all()?;
    b.label(&end)?;
    b.control(Sop::End.encode(b.spec.arch)?)
}

pub fn emit(arch: Arch) -> Result<Emitted, String> {
    if !matches!(arch, Arch::Gfx1100 | Arch::Gfx1151) {
        return Err(format!(
            "inkling2_router: gfx1100 / gfx1151 only (gfx1201 fails the chain bar), not {}",
            arch.name()
        ));
    }
    let kspec = KernelSpec {
        kernel_id: KERNEL_ID.into(),
        variant: "f16_set".into(),
        arch,
        symbol: symbol(arch),
        kernargs: kernargs(),
        user_sgpr_count: 2,
        system_sgpr_workgroup_id_y: false,
        workgroup_size: BLOCK as u16,
        group_segment_fixed_size: STATIC_LDS,
        wave32: true,
        cu_mode: false,
    };
    let ids = kspec.workgroup_ids(false)?;
    let wgx = match ids.x {
        crate::arch::WgIdSource::Sgpr(x) => x,
        _ => return Err("inkling2_router: workgroup id X is not an SGPR".into()),
    };
    if wgx >= SRD_W {
        return Err("inkling2_router: workgroup id SGPR collides with the scalar map".into());
    }
    let mut b = Builder::new(kspec, plan(wgx)?);
    b.enable_delay_alu();
    let slot = b.lds_slot("x_f16", 0, STATIC_LDS)?;
    kernel(&mut b, wgx, slot)?;
    b.verify_waits()
        .map_err(|e| format!("inkling2_router {}: wait verification: {e}", arch.name()))?;
    b.finish()
}

/// The single-symbol module `inkling2_router_pm_<arch>`.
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

const COUNTED: &[&str] = &[
    "v_wmma_f32_16x16x16_f16",
    "buffer_load_b128",
    "buffer_store_b32",
    "ds_load_b128",
    "ds_store_b64",
    "v_cvt_f16_f32_e64",
    "s_barrier",
];

/// Shape contract of the emitted kernel (`peacemaker-isa emit --co --shape`).
pub fn contract(arch: Arch, e: &Emitted) -> serde_json::Value {
    let mut counts = serde_json::Map::new();
    for name in COUNTED {
        let n = e
            .s_text
            .lines()
            .filter(|l| l.split_whitespace().next() == Some(name))
            .count();
        counts.insert((*name).into(), n.into());
    }
    serde_json::json!({
        "symbol": symbol(arch), "counts": counts,
        "forbidden": ["scratch_*", "flat_*", "global_*", "buffer_atomic_*", "global_atomic_*", "ds_add_*", "ds_sub_*",
                      "ds_rsub_*", "ds_inc_*", "ds_dec_*", "ds_min_*", "ds_max_*", "ds_and_*", "ds_or_*", "ds_xor_*",
                      "ds_mskor_*", "ds_cmpst*", "ds_cmpstore*", "ds_wrxchg*", "ds_append", "ds_consume", "ds_gws_*",
                      "ds_bpermute*", "ds_permute*", "s_setpc*", "s_swappc*"],
        "vgpr_max": VGPRS, "sgpr_max": SGPR_BUDGET,
        "require_wave32": true, "require_zero_spills": true, "require_zero_private": true,
        "launch_dynamic_lds_bytes": 0,
        "group_segment_fixed_bytes": STATIC_LDS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARCHES: [Arch; 2] = [Arch::Gfx1100, Arch::Gfx1151];

    #[test]
    fn emits_on_gfx1100_and_gfx1151_only() {
        for arch in ARCHES {
            let e = emit(arch).unwrap_or_else(|e| panic!("{}: {e}", arch.name()));
            assert!(e.s_text.contains(&symbol(arch)));
            let wm = e
                .s_text
                .lines()
                .filter(|l| l.split_whitespace().next() == Some("v_wmma_f32_16x16x16_f16"))
                .count();
            assert_eq!(wm as u32, STEPS);
        }
        for arch in [Arch::Gfx1201, Arch::Gfx1200] {
            assert!(emit(arch).is_err(), "{}", arch.name());
        }
    }

    /// The two gfx11 objects differ only in the arch name (symbol, module, target) and in the
    /// kernel-descriptor user-SGPR count gfx1100 pads to 15 (`FeatureUserSGPRInit16Bug`), which moves the
    /// workgroup-id SGPR (`s15` vs `s2`): that one instruction is the whole instruction-stream delta
    /// (every WMMA, load, wait, delay is identical).
    #[test]
    fn gfx1151_instruction_stream_equals_gfx1100() {
        let body = |arch: Arch| -> Vec<String> {
            let e = emit(arch).unwrap();
            e.s_text
                .lines()
                .map(str::trim)
                .filter(|l| {
                    !l.is_empty()
                        && !l.starts_with('.')
                        && !l.starts_with(';')
                        && !l.starts_with(&format!("{}:", symbol(arch)))
                })
                .map(|l| l.replace(arch.name(), "ARCH"))
                .collect()
        };
        let (a, b) = (body(Arch::Gfx1100), body(Arch::Gfx1151));
        assert_eq!(a.len(), b.len());
        let diff: Vec<_> = a.iter().zip(&b).filter(|(x, y)| x != y).collect();
        assert_eq!(diff.len(), 1, "{diff:?}");
        assert_eq!(diff[0].0, "s_lshl_b32 s48, s15, 4");
        assert_eq!(diff[0].1, "s_lshl_b32 s48, s2, 4");
    }

    #[test]
    fn assembles_and_seals_module() {
        for arch in ARCHES {
            let (_, text, proof) = emit_module(arch).expect("module");
            assert!(!text.is_empty());
            let _ = serde_json::to_vec(&proof).expect("proof json");
            let elf = emit_elf(arch).expect("assemble");
            assert!(elf.starts_with(b"\x7fELF"));
        }
    }

    /// Writes `<dir>/<symbol>.{s,elf,proof.json,contract.json}` per arch (`INK_ROUTER_OUT=<dir>`, never /tmp).
    #[test]
    #[ignore]
    fn emit_artifacts() {
        let dir =
            std::path::PathBuf::from(std::env::var("INK_ROUTER_OUT").expect("INK_ROUTER_OUT"));
        assert!(!dir.starts_with("/tmp"));
        std::fs::create_dir_all(&dir).unwrap();
        for arch in ARCHES {
            let (emitted, text, proof) = emit_module(arch).expect("module");
            let elf = emit_elf(arch).expect("assemble");
            let base = dir.join(symbol(arch));
            std::fs::write(base.with_extension("s"), &emitted[0].s_text).unwrap();
            std::fs::write(base.with_extension("module.s"), text).unwrap();
            std::fs::write(base.with_extension("elf"), &elf).unwrap();
            std::fs::write(
                base.with_extension("proof.json"),
                serde_json::to_vec_pretty(&proof).unwrap(),
            )
            .unwrap();
            std::fs::write(
                base.with_extension("contract.json"),
                serde_json::to_vec_pretty(&contract(arch, &emitted[0])).unwrap(),
            )
            .unwrap();
        }
    }
}
