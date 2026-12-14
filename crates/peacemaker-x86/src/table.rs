// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! One [`Row`] per physical encoding form, in [`FormId`] order.
//!
//! These are original declarations of encoding facts. Source: Intel® 64 and
//! IA-32 Architectures Software Developer's Manual, Vol. 2 (rev. 093), ch. 2
//! (VEX/EVEX field layout, `disp8*N` tuple table 2-34/2-35) and the
//! per-instruction opcode tables named on each row. Each row's bytes are
//! witnessed independently by the committed LLVM-MC receipt
//! (`tests/fixtures/qt53-mc.json`); MC is a byte oracle only, the `cpuid`
//! column here decides feature legality.

use std::sync::LazyLock;

use crate::{
    Access, Base, Choices, Error, Family, Features, Field, FormId, Inst, Map, ModRm, Operand, Pp,
    Prefix, Reg, Result, Row, Slot, Stage, Width,
};

/// Every row, indexed by [`FormId::id`].
pub static ROWS: LazyLock<Vec<Row>> = LazyLock::new(build);

/// The row of `id`.
pub fn row(id: FormId) -> &'static Row {
    &ROWS[usize::from(id.id())]
}

const RVM: [Slot; 4] = [Slot::Reg, Slot::Vvvv, Slot::Rm, Slot::None];
const RM: [Slot; 4] = [Slot::Reg, Slot::Rm, Slot::None, Slot::None];
const MRI: [Slot; 4] = [Slot::Rm, Slot::Reg, Slot::Imm, Slot::None];
const NONE: [Slot; 4] = [Slot::None; 4];

const W_RR: [Access; 4] = [Access::Write, Access::Read, Access::Read, Access::None];
const RW_RR: [Access; 4] = [Access::ReadWrite, Access::Read, Access::Read, Access::None];
const W_R: [Access; 4] = [Access::Write, Access::Read, Access::None, Access::None];
const NO_ACCESS: [Access; 4] = [Access::None; 4];

const F: Features = Features::AVX512F;
const VBMI: Features = Features::AVX512F.union(Features::AVX512VBMI);
const AVX: Features = Features::AVX;
const F16C: Features = Features::AVX.union(Features::F16C);

/// Shape of one row, the arguments of [`Row::new`] after the id.
struct Spec {
    family: Family,
    map: Map,
    opcode: u8,
    pp: Pp,
    w: Field,
    ll: Field,
    modrm: ModRm,
    slots: [Slot; 4],
    access: [Access; 4],
    imm: Width,
    mem_bytes: u8,
    tuple_n: u8,
    broadcast: bool,
    cpuid: Features,
}

#[allow(clippy::too_many_arguments)]
const fn evex(
    map: Map,
    opcode: u8,
    pp: Pp,
    w: u8,
    slots: [Slot; 4],
    access: [Access; 4],
    imm: Width,
    mem_bytes: u8,
    tuple_n: u8,
    broadcast: bool,
    cpuid: Features,
) -> Spec {
    Spec {
        family: Family::Evex,
        map,
        opcode,
        pp,
        w: Field::Fixed(w),
        ll: Field::Fixed(2),
        modrm: ModRm::RegRm,
        slots,
        access,
        imm,
        mem_bytes,
        tuple_n,
        broadcast,
        cpuid,
    }
}

#[allow(clippy::too_many_arguments)]
const fn vex(
    map: Map,
    opcode: u8,
    pp: Pp,
    w: Field,
    ll: Field,
    slots: [Slot; 4],
    access: [Access; 4],
    imm: Width,
    mem_bytes: u8,
    cpuid: Features,
) -> Spec {
    Spec {
        family: Family::Vex,
        map,
        opcode,
        pp,
        w,
        ll,
        modrm: ModRm::RegRm,
        slots,
        access,
        imm,
        mem_bytes,
        tuple_n: 0,
        broadcast: false,
        cpuid,
    }
}

/// The A rows. SDM Vol. 2 references are to the instruction's opcode table.
fn spec(id: FormId) -> Spec {
    use Field::{Fixed, Ignored};
    use Map::{M0f, M0f38, M0f3a};
    use Width::{None as NoImm, B8};
    match id {
        // VMOVDQU64 zmm1{k1}{z}, zmm2/m512: EVEX.512.F3.0F.W1 6F /r, Full Mem (N=64).
        FormId::Vmovdqu64Zm => evex(M0f, 0x6f, Pp::F3, 1, RM, W_R, NoImm, 64, 64, false, F),
        // VPBROADCASTD zmm1{k1}{z}, m32: EVEX.512.66.0F38.W0 58 /r, Tuple1 Scalar (N=4).
        FormId::VpbroadcastdZm => evex(M0f38, 0x58, Pp::P66, 0, RM, W_R, NoImm, 4, 4, false, F),
        // VPMULTISHIFTQB zmm1{k1}{z}, zmm2, zmm3/m512/m64bcst:
        // EVEX.512.66.0F38.W1 83 /r, Full with EVEX.b=1 (N=8).
        FormId::VpmultishiftqbZZmb => {
            evex(M0f38, 0x83, Pp::P66, 1, RVM, W_RR, NoImm, 8, 8, true, VBMI)
        }
        // VPANDD zmm1{k1}{z}, zmm2, zmm3/m512/m32bcst: EVEX.512.66.0F.W0 DB /r.
        FormId::VpanddZZZ => evex(M0f, 0xdb, Pp::P66, 0, RVM, W_RR, NoImm, 0, 0, false, F),
        // VCVTDQ2PS zmm1{k1}{z}, zmm2/m512/m32bcst{er}: EVEX.512.0F.W0 5B /r.
        FormId::Vcvtdq2psZZ => evex(M0f, 0x5b, Pp::None, 0, RM, W_R, NoImm, 0, 0, false, F),
        // VFMADD231PS zmm1{k1}{z}, zmm2, zmm3/m512/m32bcst{er}:
        // EVEX.512.66.0F38.W0 B8 /r, Full (N=64 without broadcast).
        FormId::Vfmadd231psZZm => {
            evex(M0f38, 0xb8, Pp::P66, 0, RVM, RW_RR, NoImm, 64, 64, false, F)
        }
        // VEXTRACTF64X4 ymm1/m256{k1}{z}, zmm2, imm8: EVEX.512.66.0F3A.W1 1B /r ib.
        FormId::Vextractf64x4YZi => evex(M0f3a, 0x1b, Pp::P66, 1, MRI, W_RR, B8, 0, 0, false, F),
        // VPXORD zmm1{k1}{z}, zmm2, zmm3/m512/m32bcst: EVEX.512.66.0F.W0 EF /r.
        FormId::VpxordZZZ => evex(M0f, 0xef, Pp::P66, 0, RVM, W_RR, NoImm, 0, 0, false, F),
        // VADDPS ymm1, ymm2, ymm3/m256: VEX.256.0F.WIG 58 /r.
        FormId::VaddpsYYY => vex(
            M0f,
            0x58,
            Pp::None,
            Ignored,
            Fixed(1),
            RVM,
            W_RR,
            NoImm,
            0,
            AVX,
        ),
        // VEXTRACTF128 xmm1/m128, ymm2, imm8: VEX.256.66.0F3A.W0 19 /r ib.
        FormId::Vextractf128XYi => vex(
            M0f3a,
            0x19,
            Pp::P66,
            Fixed(0),
            Fixed(1),
            MRI,
            W_RR,
            B8,
            0,
            AVX,
        ),
        // VADDPS xmm1, xmm2, xmm3/m128: VEX.128.0F.WIG 58 /r.
        FormId::VaddpsXXX => vex(
            M0f,
            0x58,
            Pp::None,
            Ignored,
            Fixed(0),
            RVM,
            W_RR,
            NoImm,
            0,
            AVX,
        ),
        // VHADDPS xmm1, xmm2, xmm3/m128: VEX.128.F2.0F.WIG 7C /r.
        FormId::VhaddpsXXX => vex(
            M0f,
            0x7c,
            Pp::F2,
            Ignored,
            Fixed(0),
            RVM,
            W_RR,
            NoImm,
            0,
            AVX,
        ),
        // VCVTPH2PS xmm1, xmm2/m64: VEX.128.66.0F38.W0 13 /r (F16C).
        FormId::Vcvtph2psXm => vex(
            M0f38,
            0x13,
            Pp::P66,
            Fixed(0),
            Fixed(0),
            RM,
            W_R,
            NoImm,
            8,
            F16C,
        ),
        // VMOVSHDUP xmm1, xmm2/m128: VEX.128.F3.0F.WIG 16 /r.
        FormId::VmovshdupXX => vex(M0f, 0x16, Pp::F3, Ignored, Fixed(0), RM, W_R, NoImm, 0, AVX),
        // VMULSS xmm1, xmm2, xmm3/m32: VEX.LIG.F3.0F.WIG 59 /r.
        FormId::VmulssXXX => vex(
            M0f,
            0x59,
            Pp::F3,
            Ignored,
            Ignored,
            RVM,
            W_RR,
            NoImm,
            0,
            AVX,
        ),
        FormId::VmulssXXm => vex(
            M0f,
            0x59,
            Pp::F3,
            Ignored,
            Ignored,
            RVM,
            W_RR,
            NoImm,
            4,
            AVX,
        ),
        // VADDSS xmm1, xmm2, xmm3/m32: VEX.LIG.F3.0F.WIG 58 /r.
        FormId::VaddssXXX => vex(
            M0f,
            0x58,
            Pp::F3,
            Ignored,
            Ignored,
            RVM,
            W_RR,
            NoImm,
            0,
            AVX,
        ),
        // VZEROUPPER: VEX.128.0F.WIG 77.
        FormId::Vzeroupper => Spec {
            modrm: ModRm::None,
            ..vex(
                M0f,
                0x77,
                Pp::None,
                Ignored,
                Fixed(0),
                NONE,
                NO_ACCESS,
                NoImm,
                0,
                AVX,
            )
        },
        // RET (near, no immediate): C3.
        FormId::Ret => Spec {
            family: Family::Legacy,
            map: Map::Primary,
            opcode: 0xc3,
            pp: Pp::None,
            w: Ignored,
            ll: Ignored,
            modrm: ModRm::None,
            slots: NONE,
            access: NO_ACCESS,
            imm: NoImm,
            mem_bytes: 0,
            tuple_n: 0,
            broadcast: false,
            cpuid: Features::NONE,
        },
    }
}

fn build() -> Vec<Row> {
    FormId::ALL
        .iter()
        .map(|&id| {
            let s = spec(id);
            Row::new(
                id,
                s.family,
                s.map,
                s.opcode,
                s.pp,
                s.w,
                s.ll,
                s.modrm,
                s.slots,
                s.access,
                s.imm,
                false,
                s.mem_bytes,
                s.tuple_n,
                s.broadcast,
                s.cpuid,
            )
            .unwrap_or_else(|e| panic!("table row {id:?} is invalid: {e}"))
        })
        .collect()
}

/// Feature legality of one form on a machine offering `available`: the row's
/// CPUID requirements, plus OS vector-state eligibility for every VEX/EVEX
/// row. Assembler acceptance plays no part.
pub fn legal(id: FormId, available: Features) -> Result<()> {
    let r = row(id);
    let mut need = r.cpuid();
    if r.family() != Family::Legacy {
        need = need.union(Features::OS_VECTOR_STATE);
    }
    if available.contains(need) {
        Ok(())
    } else {
        Err(Error::new(
            Stage::Table,
            0,
            0,
            format!(
                "{id:?} needs features {:#x}, available {:#x}",
                need.bits(),
                available.bits()
            ),
        ))
    }
}

/// Deterministic canonical encoding choices for newly authored code. Never
/// applied to a lift. VEX2 only where it is legal with the operands in the
/// requested order (map 0F, W clear, no X/B extension); otherwise VEX3. A SIB
/// byte only where required; no displacement for a zero offset from a base
/// other than RBP/R13; a (compressed, for EVEX) `disp8` where it fits,
/// otherwise `disp32`; RIP-relative and base-less forms always `disp32`.
pub fn canonical(id: FormId, args: [Option<Operand>; 4]) -> Result<Inst> {
    let r = row(id);
    let bad = |why: String| Err(Error::new(Stage::Encode, 0, 0, format!("{id:?}: {why}")));
    let mut ext_b = false;
    let mut ext_x = false;
    let mut high = false;
    let mut mem = None;
    for (slot, arg) in r.slots().iter().zip(args) {
        match arg {
            Some(Operand::Reg(reg)) => {
                let n = match reg {
                    Reg::Gpr(i, _) | Reg::X(i) | Reg::Y(i) | Reg::Z(i) | Reg::K(i) => i,
                };
                high |= n >= 8;
                if r.family() == Family::Vex && n >= 16 {
                    return bad(format!("{reg:?} is not VEX-encodable"));
                }
                if matches!(slot, Slot::Rm | Slot::OpcodeReg) && n & 8 != 0 {
                    ext_b = true;
                }
                if r.family() == Family::Legacy
                    && matches!(reg, Reg::Gpr(4..=7, crate::GprWidth::Low8))
                {
                    high = true;
                }
            }
            Some(Operand::Mem(m)) => {
                if let Base::Gpr(b) = m.base() {
                    ext_b |= b >= 8;
                    high |= b >= 8;
                }
                if let Some(i) = m.index() {
                    ext_x |= i >= 8;
                    high |= i >= 8;
                }
                mem = Some(m);
            }
            _ => {}
        }
    }
    let w = r.w() == Field::Fixed(1);
    let prefix = match r.family() {
        Family::Legacy if w || high => Prefix::Rex,
        Family::Legacy => Prefix::Legacy,
        Family::Vex if r.map() == Map::M0f && !w && !ext_b && !ext_x => Prefix::Vex2,
        Family::Vex => Prefix::Vex3,
        Family::Evex => Prefix::Evex,
    };
    let ll = match r.ll() {
        Field::Fixed(v) => v,
        Field::Ignored => 0,
    };
    let (sib, disp) = match mem {
        None => (false, Width::None),
        Some(m) => match m.base() {
            Base::Rip => (false, Width::B32),
            Base::None => (true, Width::B32),
            Base::Gpr(b) => {
                let sib = m.index().is_some() || b & 7 == 4;
                let d = m.disp();
                let short = if r.family() == Family::Evex {
                    let n = i32::from(r.tuple_n());
                    if n == 0 {
                        return bad("EVEX memory operand without a tuple size".into());
                    }
                    d % n == 0 && i8::try_from(d / n).is_ok()
                } else {
                    i8::try_from(d).is_ok()
                };
                let disp = if d == 0 && b & 7 != 5 {
                    Width::None
                } else if short {
                    Width::B8
                } else {
                    Width::B32
                };
                (sib, disp)
            }
        },
    };
    let choices = Choices::new(
        prefix,
        &[],
        w,
        ll,
        sib,
        0,
        disp,
        r.imm(),
        None,
        false,
        r.broadcast() && mem.is_some(),
        0,
    )?;
    Inst::new(r, args, choices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mem;

    fn z(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Z(i)))
    }
    fn y(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Y(i)))
    }
    fn m(base: Base, disp: i32, bytes: u8) -> Option<Operand> {
        Some(Operand::Mem(Mem::new(base, None, 1, disp, bytes).unwrap()))
    }

    #[test]
    fn rows_are_in_form_id_order_and_valid() {
        assert_eq!(ROWS.len(), usize::from(FormId::A_COUNT));
        for id in FormId::ALL {
            let r = row(id);
            assert_eq!(r.id(), id);
            // Slot count matches the operand signature.
            let slots = r.slots().iter().filter(|s| **s != Slot::None).count();
            let ops = id
                .classes()
                .iter()
                .filter(|c| **c != crate::OperandClass::None)
                .count();
            assert_eq!(slots, ops, "{id:?}");
            // Memory-capable signatures carry an access width; EVEX ones a tuple.
            let mem = id.classes().iter().find_map(|c| match c {
                crate::OperandClass::Mem(n) => Some(*n),
                _ => None,
            });
            assert_eq!(mem.unwrap_or(0), r.mem_bytes(), "{id:?}");
            if r.family() == Family::Evex && mem.is_some() {
                assert_ne!(r.tuple_n(), 0, "{id:?}");
            }
        }
    }

    #[test]
    fn only_the_multishift_broadcasts() {
        for id in FormId::ALL {
            assert_eq!(row(id).broadcast(), id == FormId::VpmultishiftqbZZmb);
        }
    }

    #[test]
    fn legality_needs_every_cpuid_bit_and_os_state() {
        let all = Features::from_bits(Features::DEFINED).unwrap();
        for id in FormId::ALL {
            assert!(legal(id, all).is_ok(), "{id:?}");
            let r = row(id);
            let mut need = r.cpuid().bits();
            if r.family() != Family::Legacy {
                need |= Features::OS_VECTOR_STATE.bits();
            }
            for bit in 0..7 {
                if need & (1 << bit) != 0 {
                    let minus = Features::from_bits(Features::DEFINED & !(1 << bit)).unwrap();
                    assert!(legal(id, minus).is_err(), "{id:?} without bit {bit}");
                }
            }
        }
        assert!(legal(FormId::Ret, Features::NONE).is_ok());
        assert!(legal(FormId::VpmultishiftqbZZmb, Features::AVX512F).is_err());
    }

    #[test]
    fn canonical_vex_prefers_vex2_only_without_reordering() {
        let x = |i| Some(Operand::Reg(Reg::Y(i)));
        let i = canonical(FormId::VaddpsYYY, [x(9), x(1), x(2), None]).unwrap();
        assert_eq!(i.choices().prefix(), Prefix::Vex2);
        // Extended rm needs VEX.B: VEX3, operands stay in the requested order.
        let i = canonical(FormId::VaddpsYYY, [x(9), x(1), x(9), None]).unwrap();
        assert_eq!(i.choices().prefix(), Prefix::Vex3);
        assert_eq!(i.args()[2], y(9));
        // Map 0F3A is VEX3-only.
        let i = canonical(
            FormId::Vextractf128XYi,
            [
                Some(Operand::Reg(Reg::X(1))),
                y(2),
                Some(Operand::Imm(1)),
                None,
            ],
        )
        .unwrap();
        assert_eq!(i.choices().prefix(), Prefix::Vex3);
        assert!(canonical(FormId::VaddpsYYY, [x(16), x(1), x(2), None]).is_err());
    }

    #[test]
    fn canonical_displacements_follow_the_tuple() {
        let fma = |d| {
            canonical(
                FormId::Vfmadd231psZZm,
                [z(1), z(8), m(Base::Gpr(6), d, 64), None],
            )
        };
        assert_eq!(fma(0).unwrap().choices().disp(), Width::None);
        assert_eq!(fma(2496).unwrap().choices().disp(), Width::B8);
        assert_eq!(fma(127 * 64).unwrap().choices().disp(), Width::B8);
        assert_eq!(fma(128 * 64).unwrap().choices().disp(), Width::B32);
        assert_eq!(fma(-128 * 64).unwrap().choices().disp(), Width::B8);
        assert_eq!(fma(68).unwrap().choices().disp(), Width::B32);
        let ms = |d| {
            canonical(
                FormId::VpmultishiftqbZZmb,
                [z(8), z(6), m(Base::Gpr(7), d, 8), None],
            )
            .unwrap()
        };
        // 68*g + 4 + 8*j alternates between off-grid disp32 and disp8*8.
        assert_eq!(ms(4).choices().disp(), Width::B32);
        assert_eq!(ms(72).choices().disp(), Width::B8);
        assert!(ms(72).choices().b());
        // RBP/R13 bases need an explicit zero displacement; RSP/R12 a SIB.
        assert_eq!(fma_base(5).choices().disp(), Width::B8);
        assert_eq!(fma_base(13).choices().disp(), Width::B8);
        assert!(fma_base(4).choices().sib() && fma_base(12).choices().sib());
        assert!(!fma_base(3).choices().sib());
        let rip = canonical(FormId::Vmovdqu64Zm, [z(6), m(Base::Rip, 0, 64), None, None]).unwrap();
        assert_eq!(rip.choices().disp(), Width::B32);
        let vex = canonical(
            FormId::VmulssXXm,
            [
                Some(Operand::Reg(Reg::X(1))),
                Some(Operand::Reg(Reg::X(2))),
                m(Base::Gpr(2), 16, 4),
                None,
            ],
        )
        .unwrap();
        assert_eq!(vex.choices().disp(), Width::B8);
    }

    fn fma_base(b: u8) -> Inst {
        canonical(
            FormId::Vfmadd231psZZm,
            [z(1), z(8), m(Base::Gpr(b), 0, 64), None],
        )
        .unwrap()
    }

    #[test]
    fn canonical_rejects_signature_violations() {
        assert!(canonical(FormId::VpanddZZZ, [z(1), z(2), y(3), None]).is_err());
        assert!(canonical(FormId::Vmovdqu64Zm, [z(1), m(Base::Rip, 0, 32), None, None]).is_err());
        assert!(canonical(FormId::Ret, [None; 4]).is_ok());
    }
}
