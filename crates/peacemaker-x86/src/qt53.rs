// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The authored recipe for `pm_qt53_k640_cached_v1`: one AVX-512 SysV leaf
//! (`rdi` = row, `rsi` = x, `rdx` = sums), the §3 lane program of
//! `PM-CPU-DESIGN.md`.
//!
//! Register plan:
//! * `zmm6` holds the multishift control, `zmm7` the 4-bit mask (both loaded
//!   from RIP-relative constants once);
//! * `xmm0` is the running scalar accumulator (+0);
//! * `zmm1..=5` are five independent FMA accumulators, one per group `g`,
//!   rotated every step so no FMA waits on the previous one's latency;
//! * `zmm8..=12` / `xmm8..=11` are decode and reduction temporaries (the
//!   decode temporary of group `g` is `zmm(8+g)`);
//! * no general allocator: the assignment is fixed by the program shape;
//! * only ZMM0–15 are used, so `vzeroupper` leaves no dirty upper state.

use std::collections::HashSet;

use crate::table;
use crate::{Base, Error, Features, FormId, GprWidth, Inst, Mem, Operand, Reg, Result, Stage};

/// Exported symbol of the leaf.
pub const SYMBOL: &str = "pm_qt53_k640_cached_v1";

fn err(reason: impl Into<String>) -> Error {
    Error::new(Stage::Table, 0, 0, reason)
}

/// A read-only data constant referenced by RIP-relative operands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constant {
    name: String,
    align: u64,
    bytes: Vec<u8>,
}

impl Constant {
    pub fn new(name: impl Into<String>, align: u64, bytes: Vec<u8>) -> Result<Constant> {
        if !align.is_power_of_two() {
            return Err(err(format!(
                "constant alignment {align} is not a power of two"
            )));
        }
        if bytes.is_empty() {
            return Err(err("constant has no bytes"));
        }
        Ok(Constant {
            name: name.into(),
            align,
            bytes,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn align(&self) -> u64 {
        self.align
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// An `R_X86_64_PC32` from an instruction's RIP disp32 field to a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecipeFixup {
    inst: usize,
    constant: usize,
}

impl RecipeFixup {
    pub fn new(inst: usize, constant: usize) -> RecipeFixup {
        RecipeFixup { inst, constant }
    }

    pub fn inst(&self) -> usize {
        self.inst
    }

    pub fn constant(&self) -> usize {
        self.constant
    }
}

/// A validated authored function: instructions, constants and fixups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    symbol: String,
    insts: Vec<Inst>,
    constants: Vec<Constant>,
    fixups: Vec<RecipeFixup>,
}

fn is_rip(inst: &Inst) -> Option<Mem> {
    inst.args().iter().find_map(|a| match a {
        Some(Operand::Mem(m)) if m.base() == Base::Rip => Some(*m),
        _ => None,
    })
}

impl Recipe {
    pub fn new(
        symbol: impl Into<String>,
        insts: Vec<Inst>,
        constants: Vec<Constant>,
        fixups: Vec<RecipeFixup>,
    ) -> Result<Recipe> {
        let Some(last) = insts.last() else {
            return Err(err("recipe has no instructions"));
        };
        if last.id() != FormId::Ret {
            return Err(err("recipe does not end in ret"));
        }
        if insts[..insts.len() - 1]
            .iter()
            .any(|i| i.id() == FormId::Ret)
        {
            return Err(err("ret before the last instruction"));
        }
        let mut names = HashSet::new();
        for c in &constants {
            if c.name.is_empty() || !names.insert(c.name.as_str()) {
                return Err(err(format!(
                    "constant name {:?} empty or duplicate",
                    c.name
                )));
            }
        }
        for (i, inst) in insts.iter().enumerate() {
            let n = fixups.iter().filter(|f| f.inst == i).count();
            match is_rip(inst) {
                Some(m) => {
                    if m.disp() != 0 {
                        return Err(err(format!("inst {i}: RIP displacement must be 0")));
                    }
                    if n != 1 {
                        return Err(err(format!(
                            "inst {i}: RIP operand needs exactly one fixup"
                        )));
                    }
                }
                None if n != 0 => {
                    return Err(err(format!("inst {i}: fixup on a non-RIP instruction")));
                }
                None => {}
            }
        }
        for f in &fixups {
            if f.inst >= insts.len() {
                return Err(err(format!("fixup names missing inst {}", f.inst)));
            }
            if f.constant >= constants.len() {
                return Err(err(format!("fixup names missing constant {}", f.constant)));
            }
        }
        Ok(Recipe {
            symbol: symbol.into(),
            insts,
            constants,
            fixups,
        })
    }

    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    pub fn insts(&self) -> &[Inst] {
        &self.insts
    }

    pub fn constants(&self) -> &[Constant] {
        &self.constants
    }

    pub fn fixups(&self) -> &[RecipeFixup] {
        &self.fixups
    }

    /// Union of the CPUID requirements of every instruction.
    pub fn features(&self) -> Features {
        self.insts
            .iter()
            .fold(Features::NONE, |f, i| f.union(table::row(i.id()).cpuid()))
    }
}

fn z(n: u8) -> Result<Option<Operand>> {
    Ok(Some(Operand::Reg(Reg::z(n)?)))
}
fn y(n: u8) -> Result<Option<Operand>> {
    Ok(Some(Operand::Reg(Reg::y(n)?)))
}
fn x(n: u8) -> Result<Option<Operand>> {
    Ok(Some(Operand::Reg(Reg::x(n)?)))
}
fn mem(base: u8, disp: i32, bytes: u8) -> Result<Option<Operand>> {
    Ok(Some(Operand::Mem(Mem::new(
        Base::Gpr(base),
        None,
        1,
        disp,
        bytes,
    )?)))
}
fn rip(bytes: u8) -> Result<Option<Operand>> {
    Ok(Some(Operand::Mem(Mem::new(Base::Rip, None, 1, 0, bytes)?)))
}
fn imm(v: u64) -> Option<Operand> {
    Some(Operand::Imm(v))
}

const RDI: u8 = 7;
const RSI: u8 = 6;
const RDX: u8 = 2;

/// Build the 230-instruction `k640` leaf.
pub fn k640() -> Result<Recipe> {
    // Keep GprWidth referenced: bases are 64-bit by construction.
    let _ = GprWidth::W64;
    let n = None;
    let mut v: Vec<Inst> = Vec::with_capacity(230);
    let mut c = |id: FormId, a: [Option<Operand>; 4]| -> Result<()> {
        v.push(table::canonical(id, a)?);
        Ok(())
    };

    c(FormId::Vmovdqu64Zm, [z(6)?, rip(64)?, n, n])?;
    c(FormId::VpbroadcastdZm, [z(7)?, rip(4)?, n, n])?;
    for r in 0..6 {
        c(FormId::VpxordZZZ, [z(r)?, z(r)?, z(r)?, n])?;
    }
    for j in 0..8i32 {
        for g in 0..5i32 {
            let t = 8 + g as u8;
            let acc = 1 + g as u8;
            c(
                FormId::VpmultishiftqbZZmb,
                [z(t)?, z(6)?, mem(RDI, 68 * g + 4 + 8 * j, 8)?, n],
            )?;
            c(FormId::VpanddZZZ, [z(t)?, z(t)?, z(7)?, n])?;
            c(FormId::Vcvtdq2psZZ, [z(t)?, z(t)?, n, n])?;
            c(
                FormId::Vfmadd231psZZm,
                [z(acc)?, z(t)?, mem(RSI, 512 * g + 64 * j, 64)?, n],
            )?;
        }
    }
    for g in 0..5i32 {
        let a = 1 + g as u8;
        c(FormId::Vextractf64x4YZi, [y(8)?, z(a)?, imm(1), n])?;
        c(FormId::VaddpsYYY, [y(8)?, y(a)?, y(8)?, n])?;
        c(FormId::Vextractf128XYi, [x(9)?, y(8)?, imm(1), n])?;
        c(FormId::VaddpsXXX, [x(8)?, x(8)?, x(9)?, n])?;
        c(FormId::VhaddpsXXX, [x(8)?, x(8)?, x(8)?, n])?;
        c(FormId::VhaddpsXXX, [x(8)?, x(8)?, x(8)?, n])?;
        c(FormId::Vcvtph2psXm, [x(10)?, mem(RDI, 68 * g, 8)?, n, n])?;
        c(FormId::VmovshdupXX, [x(11)?, x(10)?, n, n])?;
        c(FormId::VmulssXXX, [x(10)?, x(10)?, x(8)?, n])?;
        c(FormId::VmulssXXm, [x(11)?, x(11)?, mem(RDX, 4 * g, 4)?, n])?;
        c(FormId::VaddssXXX, [x(10)?, x(10)?, x(11)?, n])?;
        c(FormId::VaddssXXX, [x(0)?, x(0)?, x(10)?, n])?;
    }
    c(FormId::Vzeroupper, [n, n, n, n])?;
    c(FormId::Ret, [n, n, n, n])?;

    let ctrl: Vec<u8> = (0u64..8)
        .flat_map(|q| ((8 * q) | ((8 * q + 4) << 32)).to_le_bytes())
        .collect();
    let constants = vec![
        Constant::new("pm_qt53_ctrl", 64, ctrl)?,
        Constant::new("pm_qt53_mask", 4, vec![0x0f, 0, 0, 0])?,
    ];
    let fixups = vec![RecipeFixup::new(0, 0), RecipeFixup::new(1, 1)];
    Recipe::new(SYMBOL, v, constants, fixups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Width;

    fn mem_of(i: &Inst) -> Mem {
        i.args()
            .iter()
            .find_map(|a| match a {
                Some(Operand::Mem(m)) => Some(*m),
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn count_and_forms() {
        let r = k640().unwrap();
        assert_eq!(r.symbol(), SYMBOL);
        assert_eq!(r.insts().len(), 230);
        let used: HashSet<FormId> = r.insts().iter().map(|i| i.id()).collect();
        for id in FormId::ALL {
            assert!(used.contains(&id), "{id:?} unused");
        }
    }

    #[test]
    fn fma_and_offsets() {
        let r = k640().unwrap();
        let fmas: Vec<&Inst> = r
            .insts()
            .iter()
            .filter(|i| i.id() == FormId::Vfmadd231psZZm)
            .collect();
        assert_eq!(fmas.len(), 40);
        for (k, i) in fmas.iter().enumerate() {
            let (j, g) = (k / 5, k % 5);
            assert_eq!(i.args()[0], Some(Operand::Reg(Reg::Z(1 + g as u8))));
            let m = mem_of(i);
            assert_eq!(m.base(), Base::Gpr(6));
            assert_eq!(m.disp(), (512 * g + 64 * j) as i32);
            assert!(m.disp() <= 2496);
            let want = if m.disp() == 0 {
                Width::None
            } else {
                Width::B8
            };
            assert_eq!(i.choices().disp(), want);
        }
        let ms: Vec<&Inst> = r
            .insts()
            .iter()
            .filter(|i| i.id() == FormId::VpmultishiftqbZZmb)
            .collect();
        assert_eq!(ms.len(), 40);
        for (k, i) in ms.iter().enumerate() {
            let (j, g) = (k / 5, k % 5);
            let m = mem_of(i);
            assert_eq!(m.base(), Base::Gpr(7));
            assert_eq!(m.bytes(), 8);
            assert_eq!(m.disp(), (68 * g + 4 + 8 * j) as i32);
            let want = if g % 2 == 0 { Width::B32 } else { Width::B8 };
            assert_eq!(i.choices().disp(), want, "g={g} j={j}");
        }
    }

    #[test]
    fn headers_and_sums() {
        let r = k640().unwrap();
        let hdr: Vec<Mem> = r
            .insts()
            .iter()
            .filter(|i| i.id() == FormId::Vcvtph2psXm)
            .map(mem_of)
            .collect();
        let sums: Vec<Mem> = r
            .insts()
            .iter()
            .filter(|i| i.id() == FormId::VmulssXXm)
            .map(mem_of)
            .collect();
        for g in 0..5 {
            assert_eq!(
                (hdr[g].base(), hdr[g].disp()),
                (Base::Gpr(7), 68 * g as i32)
            );
            assert_eq!(
                (sums[g].base(), sums[g].disp()),
                (Base::Gpr(2), 4 * g as i32)
            );
        }
        assert_eq!((hdr.len(), sums.len()), (5, 5));
    }

    #[test]
    fn registers_below_16() {
        for i in k640().unwrap().insts() {
            for a in i.args().iter().flatten() {
                if let Operand::Reg(Reg::X(n) | Reg::Y(n) | Reg::Z(n)) = a {
                    assert!(*n < 16);
                }
            }
        }
    }

    #[test]
    fn constants_and_fixups() {
        let r = k640().unwrap();
        let c = r.constants();
        assert_eq!(c[0].name(), "pm_qt53_ctrl");
        assert_eq!(c[0].align(), 64);
        let mut want = Vec::new();
        for q in 0u64..8 {
            want.extend(((8 * q) | ((8 * q + 4) << 32)).to_le_bytes());
        }
        assert_eq!(c[0].bytes(), &want[..]);
        assert_eq!(c[1].name(), "pm_qt53_mask");
        assert_eq!(c[1].align(), 4);
        assert_eq!(c[1].bytes(), &[0x0f, 0, 0, 0]);
        assert_eq!(
            r.fixups(),
            &[RecipeFixup::new(0, 0), RecipeFixup::new(1, 1)]
        );
        assert_eq!(r.insts()[0].id(), FormId::Vmovdqu64Zm);
        assert_eq!(r.insts()[1].id(), FormId::VpbroadcastdZm);
    }

    #[test]
    fn features() {
        let f = k640().unwrap().features();
        let want = Features::AVX
            .union(Features::F16C)
            .union(Features::AVX512F)
            .union(Features::AVX512VBMI);
        assert_eq!(f, want);
    }

    fn ret() -> Inst {
        table::canonical(FormId::Ret, [None; 4]).unwrap()
    }
    fn zup() -> Inst {
        table::canonical(FormId::Vzeroupper, [None; 4]).unwrap()
    }
    fn riploadd(disp: i32) -> Inst {
        let m = Mem::new(Base::Rip, None, 1, disp, 4).unwrap();
        table::canonical(
            FormId::VpbroadcastdZm,
            [z(7).unwrap(), Some(Operand::Mem(m)), None, None],
        )
        .unwrap()
    }
    fn k(name: &str) -> Constant {
        Constant::new(name, 4, vec![0; 4]).unwrap()
    }

    #[test]
    fn rejections() {
        let ok = |i: Vec<Inst>, c: Vec<Constant>, f: Vec<RecipeFixup>| Recipe::new("s", i, c, f);
        assert!(ok(vec![], vec![], vec![]).is_err());
        assert!(ok(vec![zup()], vec![], vec![]).is_err(), "no ret");
        assert!(
            ok(vec![ret(), zup(), ret()], vec![], vec![]).is_err(),
            "ret early"
        );
        assert!(
            ok(vec![riploadd(0), ret()], vec![k("a")], vec![]).is_err(),
            "no fixup"
        );
        assert!(
            ok(
                vec![zup(), ret()],
                vec![k("a")],
                vec![RecipeFixup::new(0, 0)]
            )
            .is_err(),
            "fixup on non-RIP"
        );
        assert!(
            ok(
                vec![riploadd(0), ret()],
                vec![k("a")],
                vec![RecipeFixup::new(0, 1)]
            )
            .is_err(),
            "bad constant"
        );
        assert!(
            ok(
                vec![riploadd(0), ret()],
                vec![k("a"), k("a")],
                vec![RecipeFixup::new(0, 0)]
            )
            .is_err(),
            "dup name"
        );
        assert!(
            ok(
                vec![riploadd(8), ret()],
                vec![k("a")],
                vec![RecipeFixup::new(0, 0)]
            )
            .is_err(),
            "disp"
        );
        assert!(ok(
            vec![riploadd(0), ret()],
            vec![k("a")],
            vec![RecipeFixup::new(0, 0)]
        )
        .is_ok());
        assert!(Constant::new("a", 3, vec![1]).is_err());
        assert!(Constant::new("a", 4, vec![]).is_err());
    }
}
