// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte decoder for the authored (A) forms: one VEX/EVEX instruction or `ret`
//! from the start of a byte slice, following the "Codec agreement" of the wave-2
//! contract. Every encoding choice is preserved in [`Choices`]; nothing is
//! canonicalized, so `encode(decode(b)) == b` for every admitted `b`.

use crate::table::{self, ROWS};
use crate::{
    Base, Choices, Error, Family, Field, Inst, Map, Mem, ModRm, Operand, OperandClass, Pp, Prefix,
    Reg, Result, Row, Slot, Stage, Width,
};

fn err<T>(reason: impl Into<String>) -> Result<T> {
    Err(Error::new(Stage::Decode, 0, 0, reason))
}

/// A cursor bounded to `min(15, len)` bytes.
struct Cur<'a> {
    b: &'a [u8],
    pos: usize,
    whole: usize,
}

impl Cur<'_> {
    fn u8(&mut self) -> Result<u8> {
        match self.b.get(self.pos) {
            Some(&v) => {
                self.pos += 1;
                Ok(v)
            }
            None if self.whole >= 15 => err("instruction exceeds 15 bytes"),
            None => err("truncated instruction"),
        }
    }

    fn le(&mut self, n: u8) -> Result<u64> {
        let mut v = 0u64;
        for i in 0..n {
            v |= u64::from(self.u8()?) << (8 * u32::from(i));
        }
        Ok(v)
    }
}

/// Fields of the VEX/EVEX prefix, extension bits in architectural polarity.
struct Head {
    prefix: Prefix,
    map: Map,
    pp: Pp,
    w: bool,
    ll: u8,
    r: bool,
    x: bool,
    b: bool,
    /// EVEX R'.
    rp: bool,
    /// `~vvvv | V'<<4` (`~vvvv` for VEX).
    vnum: u8,
    mask: u8,
    zero: bool,
    bcst: bool,
}

fn map_of(m: u8) -> Result<Map> {
    match m {
        1 => Ok(Map::M0f),
        2 => Ok(Map::M0f38),
        3 => Ok(Map::M0f3a),
        _ => err(format!("reserved opcode map {m}")),
    }
}

fn pp_of(p: u8) -> Pp {
    match p & 3 {
        0 => Pp::None,
        1 => Pp::P66,
        2 => Pp::F3,
        _ => Pp::F2,
    }
}

fn parse_head(first: u8, c: &mut Cur) -> Result<Head> {
    let inv = |byte: u8, bit: u8| byte >> bit & 1 == 0;
    match first {
        0xc5 => {
            let b1 = c.u8()?;
            Ok(Head {
                prefix: Prefix::Vex2,
                map: Map::M0f,
                pp: pp_of(b1),
                w: false,
                ll: b1 >> 2 & 1,
                r: inv(b1, 7),
                x: false,
                b: false,
                rp: false,
                vnum: !(b1 >> 3) & 15,
                mask: 0,
                zero: false,
                bcst: false,
            })
        }
        0xc4 => {
            let b1 = c.u8()?;
            let b2 = c.u8()?;
            Ok(Head {
                prefix: Prefix::Vex3,
                map: map_of(b1 & 31)?,
                pp: pp_of(b2),
                w: b2 >> 7 & 1 == 1,
                ll: b2 >> 2 & 1,
                r: inv(b1, 7),
                x: inv(b1, 6),
                b: inv(b1, 5),
                rp: false,
                vnum: !(b2 >> 3) & 15,
                mask: 0,
                zero: false,
                bcst: false,
            })
        }
        _ => {
            let p0 = c.u8()?;
            let p1 = c.u8()?;
            let p2 = c.u8()?;
            if p0 & 0x0c != 0 {
                return err("reserved EVEX P0 bits 3:2 set");
            }
            if p1 & 4 == 0 {
                return err("reserved EVEX P1 bit 2 clear");
            }
            Ok(Head {
                prefix: Prefix::Evex,
                map: map_of(p0 & 3)?,
                pp: pp_of(p1),
                w: p1 >> 7 == 1,
                ll: p2 >> 5 & 3,
                r: inv(p0, 7),
                x: inv(p0, 6),
                b: inv(p0, 5),
                rp: inv(p0, 4),
                vnum: (!(p1 >> 3) & 15) | (u8::from(inv(p2, 3)) << 4),
                mask: p2 & 7,
                zero: p2 >> 7 == 1,
                bcst: p2 >> 4 & 1 == 1,
            })
        }
    }
}

fn mkreg(class: OperandClass, n: u8) -> Result<Operand> {
    let r = match class {
        OperandClass::X => Reg::x(n)?,
        OperandClass::Y => Reg::y(n)?,
        OperandClass::Z => Reg::z(n)?,
        OperandClass::Gpr(w) => Reg::gpr(n, w)?,
        _ => return err(format!("register class {class:?} is not decodable")),
    };
    Ok(Operand::Reg(r))
}

/// The class of the row's `Rm` slot, if it has one.
fn rm_class(row: &Row) -> Option<OperandClass> {
    row.slots()
        .iter()
        .position(|s| *s == Slot::Rm)
        .map(|i| row.id().classes()[i])
}

fn is_legacy_prefix(b: u8) -> bool {
    matches!(
        b,
        0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3
    )
}

/// Decode exactly one instruction (an A or R form) from the start of `bytes`;
/// returns the typed instruction and its length in bytes.
pub fn one(bytes: &[u8]) -> Result<(Inst, u8)> {
    let lim = bytes.len().min(15);
    let mut c = Cur {
        b: &bytes[..lim],
        pos: 0,
        whole: bytes.len(),
    };
    let mut legacy: Vec<u8> = Vec::new();
    let mut first = c.u8()?;
    while is_legacy_prefix(first) {
        if legacy.len() == 14 {
            return err("instruction exceeds 15 bytes");
        }
        legacy.push(first);
        first = c.u8()?;
    }
    let mut rex = None;
    if (0x40..=0x4f).contains(&first) {
        rex = Some(first);
        first = c.u8()?;
        if is_legacy_prefix(first) || (0x40..=0x4f).contains(&first) {
            return err("REX prefix is not immediately before the opcode");
        }
    }
    match first {
        0xc4 | 0xc5 | 0x62 => {
            if !legacy.is_empty() {
                return err(format!("legacy prefix {:#04x} before VEX/EVEX", legacy[0]));
            }
            if let Some(r) = rex {
                return err(format!("REX prefix {r:#04x} before VEX/EVEX"));
            }
            vex_evex(first, &mut c)
        }
        0x0f => {
            let op = c.u8()?;
            legacy_form(Map::M0f, op, &legacy, rex, &mut c)
        }
        _ => legacy_form(Map::Primary, first, &legacy, rex, &mut c),
    }
}

/// A legacy-family row: legacy prefix sequence, optional REX, Primary or 0F
/// map, optional ModRM, immediate or relative displacement.
fn legacy_form(
    map: Map,
    opcode: u8,
    legacy: &[u8],
    rex: Option<u8>,
    c: &mut Cur,
) -> Result<(Inst, u8)> {
    let mut cand: Vec<&'static Row> = ROWS
        .iter()
        .filter(|r| r.family() == Family::Legacy && r.map() == map && r.opcode() == opcode)
        .collect();
    if cand.is_empty() {
        return err(format!("unknown opcode {opcode:#04x} in map {map:?}"));
    }
    cand.retain(|r| {
        legacy
            .iter()
            .all(|b| table::admitted_legacy(r.id()).contains(b))
    });
    if cand.is_empty() {
        return err(format!(
            "legacy prefix sequence {legacy:02x?} is not admitted for opcode {opcode:#04x}"
        ));
    }
    cand.retain(|r| rex.is_none() || !r.id().is_authored());
    if cand.is_empty() {
        return err(format!(
            "REX prefix is not admitted for opcode {opcode:#04x}"
        ));
    }
    cand.retain(|r| match r.pp() {
        Pp::None => true,
        Pp::P66 => legacy.contains(&0x66),
        Pp::F3 => legacy.contains(&0xf3),
        Pp::F2 => legacy.contains(&0xf2),
    });
    if cand.is_empty() {
        return err(format!(
            "mandatory prefix for opcode {opcode:#04x} is absent from the legacy sequence"
        ));
    }
    let w = rex.is_some_and(|r| r & 8 != 0);
    cand.retain(|r| match r.w() {
        Field::Fixed(v) => (v == 1) == w,
        Field::Ignored => true,
    });
    if cand.is_empty() {
        return err(format!(
            "no form for opcode {opcode:#04x} with REX.W={}",
            u8::from(w)
        ));
    }
    let has_modrm = cand[0].modrm() != ModRm::None;
    cand.retain(|r| (r.modrm() != ModRm::None) == has_modrm);
    let mut modrm = 0u8;
    if has_modrm {
        modrm = c.u8()?;
        let (md, reg) = (modrm >> 6, modrm >> 3 & 7);
        cand.retain(|r| {
            let digit_ok = match r.modrm() {
                ModRm::Digit(d) => d == reg,
                ModRm::RegRm => true,
                _ => false,
            };
            let direct_ok = match rm_class(r) {
                Some(OperandClass::Mem(_) | OperandClass::Agen) => md != 3,
                Some(_) => md == 3,
                None => false,
            };
            digit_ok && direct_ok
        });
    }
    let row = match cand.as_slice() {
        [r] => *r,
        [] => {
            return err(format!(
                "no form matches opcode {opcode:#04x} with this ModRM"
            ))
        }
        _ => return err(format!("ambiguous forms for opcode {opcode:#04x}")),
    };
    let r = rex.unwrap_or(0);
    let h = Head {
        prefix: if rex.is_some() {
            Prefix::Rex
        } else {
            Prefix::Legacy
        },
        map,
        pp: Pp::None,
        w,
        ll: 0,
        r: r & 4 != 0,
        x: r & 2 != 0,
        b: r & 1 != 0,
        rp: false,
        vnum: 0,
        mask: 0,
        zero: false,
        bcst: false,
    };
    finish(c, row, &h, modrm, legacy)
}

fn vex_evex(first: u8, c: &mut Cur) -> Result<(Inst, u8)> {
    let h = parse_head(first, c)?;
    let evex = h.prefix == Prefix::Evex;
    if evex && (h.mask != 0 || h.zero) {
        return err("EVEX masking (aaa/z) is not admitted by A forms");
    }
    let opcode = c.u8()?;
    let family = if evex { Family::Evex } else { Family::Vex };
    let mut cand: Vec<&'static Row> = ROWS
        .iter()
        .filter(|r| {
            r.family() == family
                && r.map() == h.map
                && r.opcode() == opcode
                && r.pp() == h.pp
                && match r.w() {
                    Field::Fixed(v) => (v == 1) == h.w,
                    Field::Ignored => true,
                }
                && match r.ll() {
                    Field::Fixed(v) => v == h.ll,
                    Field::Ignored => true,
                }
        })
        .collect();
    let Some(first_row) = cand.first() else {
        return err(format!(
            "no A form for {:?} {:?} {:?} opcode {opcode:#04x} W={} L={}",
            family, h.map, h.pp, h.w as u8, h.ll
        ));
    };
    let has_modrm = first_row.modrm() != ModRm::None;
    cand.retain(|r| (r.modrm() != ModRm::None) == has_modrm);

    // ModRM (+ SIB, displacement).
    let mut modrm = 0u8;
    if has_modrm {
        modrm = c.u8()?;
        let (md, reg) = (modrm >> 6, modrm >> 3 & 7);
        cand.retain(|r| {
            let digit_ok = match r.modrm() {
                ModRm::Digit(d) => d == reg,
                ModRm::RegRm => true,
                _ => false,
            };
            let direct_ok = match rm_class(r) {
                Some(OperandClass::Mem(_) | OperandClass::Agen) => md != 3,
                Some(_) => md == 3,
                None => false,
            };
            digit_ok && direct_ok
        });
    }
    let row = match cand.as_slice() {
        [r] => *r,
        [] => {
            return err(format!(
                "no A form matches opcode {opcode:#04x} with this ModRM"
            ))
        }
        _ => return err(format!("ambiguous forms for opcode {opcode:#04x}")),
    };
    finish(c, row, &h, modrm, &[])
}

/// Everything after row selection: SIB/displacement, immediate, operands and
/// the preserved choices. `modrm` is meaningful only for a row with ModRM.
fn finish(
    c: &mut Cur,
    row: &'static Row,
    h: &Head,
    modrm: u8,
    legacy: &[u8],
) -> Result<(Inst, u8)> {
    let evex = h.prefix == Prefix::Evex;
    let has_modrm = row.modrm() != ModRm::None;

    // Vvvv / V' not consumed: reserved unless "unused" value.
    if !row.slots().contains(&Slot::Vvvv) && h.vnum != 0 {
        return err("vvvv/V' must be unused (1111) for a form without a vvvv operand");
    }
    let mut sib = false;
    let mut ss_no_index = 0u8;
    let mut disp_w = Width::None;
    let mut mem_parts: Option<(Base, Option<u8>, u8, i32)> = None;
    let (mut x_used, mut b_used) = (false, false);
    let mut rm_reg = 0u8;
    let mut reg = 0u8;
    if has_modrm {
        let md = modrm >> 6;
        reg = (modrm >> 3 & 7) | u8::from(h.r) << 3 | u8::from(evex && h.rp) << 4;
        let rm = modrm & 7;
        if md == 3 {
            rm_reg = rm | u8::from(h.b) << 3 | u8::from(evex && h.x) << 4;
            b_used = true;
            x_used = evex;
        } else {
            let mut base = Base::None;
            let mut index = None;
            let mut scale = 1u8;
            let mut disp32 = md == 2;
            if rm == 4 {
                sib = true;
                x_used = true;
                let s = c.u8()?;
                let ss = s >> 6;
                let idx = s >> 3 & 7;
                let bs = s & 7;
                if idx == 4 && !h.x {
                    ss_no_index = ss;
                } else {
                    index = Some(idx | u8::from(h.x) << 3);
                    scale = 1 << ss;
                }
                if bs == 5 && md == 0 {
                    disp32 = true;
                } else {
                    base = Base::Gpr(bs | u8::from(h.b) << 3);
                    b_used = true;
                }
            } else if rm == 5 && md == 0 {
                base = Base::Rip;
                disp32 = true;
            } else {
                base = Base::Gpr(rm | u8::from(h.b) << 3);
                b_used = true;
            }
            let disp = if disp32 {
                disp_w = Width::B32;
                c.le(4)? as u32 as i32
            } else if md == 1 {
                disp_w = Width::B8;
                let d = i32::from(c.u8()? as i8);
                d * i32::from(if evex { row.tuple_n() } else { 1 })
            } else {
                0
            };
            mem_parts = Some((base, index, scale, disp));
        }
    }

    // EVEX.b.
    if evex {
        let mem = mem_parts.is_some();
        if h.bcst {
            if !mem {
                return err("EVEX.b on a register operand (SAE/ER) is not admitted");
            }
            if !row.broadcast() {
                return err("EVEX.b on a form without a broadcast memory operand");
            }
        } else if mem && row.broadcast() {
            return err("broadcast form requires EVEX.b=1 for its memory operand");
        }
    }

    let imm = if row.imm() == Width::None {
        0
    } else {
        c.le(row.imm().bytes())?
    };

    // Operands, in slot order.
    let classes = row.id().classes();
    let mut args: [Option<Operand>; 4] = [None; 4];
    for (i, slot) in row.slots().iter().enumerate() {
        args[i] = match slot {
            Slot::None => None,
            Slot::Reg => Some(mkreg(classes[i], reg)?),
            Slot::Vvvv => Some(mkreg(classes[i], h.vnum)?),
            Slot::Rm => match mem_parts {
                None => Some(mkreg(classes[i], rm_reg)?),
                Some((base, index, scale, disp)) => {
                    let n = match classes[i] {
                        OperandClass::Mem(n) => n,
                        OperandClass::Agen => 0,
                        _ => return err("memory operand where the form takes a register"),
                    };
                    Some(Operand::Mem(Mem::new(base, index, scale, disp, n)?))
                }
            },
            Slot::Imm => Some(Operand::Imm(imm)),
            Slot::Rel => Some(Operand::Rel(match row.imm() {
                Width::B8 => i32::from(imm as u8 as i8),
                Width::B32 => imm as u32 as i32,
                w => {
                    return err(format!(
                        "relative displacement width {w:?} is not decodable"
                    ))
                }
            })),
            Slot::OpcodeReg => return err("slot kind is not decodable"),
        };
    }

    let mut ignored = 0u8;
    let reg_used = has_modrm && row.slots().contains(&Slot::Reg);
    ignored |= u8::from(h.r && !reg_used);
    ignored |= u8::from(h.x && !x_used) << 1;
    ignored |= u8::from(h.b && !b_used) << 2;
    ignored |= u8::from(evex && h.rp && !reg_used) << 3;

    let ch = Choices::new(
        h.prefix,
        legacy,
        h.w,
        h.ll,
        sib,
        ss_no_index,
        disp_w,
        row.imm(),
        None,
        false,
        h.bcst,
        ignored,
    )?;
    Ok((Inst::new(row, args, ch)?, c.pos as u8))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn dec(s: &str) -> (Inst, u8) {
        one(&hex(s)).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    fn rej(s: &str, what: &str) {
        let e = one(&hex(s)).expect_err(s);
        assert_eq!(e.stage, Stage::Decode, "{s}");
        assert!(e.reason.contains(what), "{s}: {:?} !~ {what}", e.reason);
    }

    fn z(n: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::z(n).unwrap()))
    }
    fn y(n: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::y(n).unwrap()))
    }
    fn x(n: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::x(n).unwrap()))
    }
    fn m(base: Base, index: Option<u8>, scale: u8, disp: i32, bytes: u8) -> Option<Operand> {
        Some(Operand::Mem(
            Mem::new(base, index, scale, disp, bytes).unwrap(),
        ))
    }
    fn g(b: u8, disp: i32, bytes: u8) -> Option<Operand> {
        m(Base::Gpr(b), None, 1, disp, bytes)
    }
    fn imm(v: u64) -> Option<Operand> {
        Some(Operand::Imm(v))
    }

    const N: Option<Operand> = None;

    fn check(s: &str, id: FormId, args: [Option<Operand>; 4]) -> Inst {
        let (i, n) = dec(s);
        assert_eq!(usize::from(n), s.len() / 2, "{s}");
        assert_eq!(i.id(), id, "{s}");
        assert_eq!(i.args(), &args, "{s}");
        i
    }

    /// Every valid witness: bytes, form, operands.
    fn witnesses() -> Vec<(&'static str, FormId, [Option<Operand>; 4])> {
        use FormId::*;
        vec![
            // M0 listing.
            (
                "62d2f55883a084ffffff",
                VpmultishiftqbZZmb,
                [z(4), z(1), g(8, -0x7c, 8), N],
            ),
            (
                "62f25548b866f2",
                Vfmadd231psZZm,
                [z(4), z(5), g(6, -0x380, 64), N],
            ),
            (
                "c4a162591491",
                VmulssXXm,
                [x(2), x(3), m(Base::Gpr(1), Some(10), 4, 0, 4), N],
            ),
            ("c4c279136880", Vcvtph2psXm, [x(5), g(8, -0x80, 8), N, N]),
            (
                "62f27d48581500000000",
                VpbroadcastdZm,
                [z(2), m(Base::Rip, None, 1, 0, 4), N, N],
            ),
            ("c5f877", Vzeroupper, [N; 4]),
            ("c3", Ret, [N; 4]),
            ("c5e858d3", VaddpsXXX, [x(2), x(2), x(3), N]),
            ("c5e458d2", VaddpsYYY, [y(2), y(3), y(2), N]),
            ("c5fa58c1", VaddssXXX, [x(0), x(0), x(1), N]),
            ("c5eb7cd2", VhaddpsXXX, [x(2), x(2), x(2), N]),
            ("62f17c485bd2", Vcvtdq2psZZ, [z(2), z(2), N, N]),
            ("62517c485bd2", Vcvtdq2psZZ, [z(10), z(10), N, N]),
            ("c4e37d19d301", Vextractf128XYi, [x(3), y(2), imm(1), N]),
            ("62f3fd481bda01", Vextractf64x4YZi, [y(2), z(3), imm(1), N]),
            ("62f25d48b82e", Vfmadd231psZZm, [z(5), z(4), g(6, 0, 64), N]),
            (
                "62f26548b83402",
                Vfmadd231psZZm,
                [z(6), z(3), m(Base::Gpr(2), Some(0), 1, 0, 64), N],
            ),
            (
                "62f25548b8740201",
                Vfmadd231psZZm,
                [z(6), z(5), m(Base::Gpr(2), Some(0), 1, 64, 64), N],
            ),
            // vmovdqu64 (llvm-mc): base kinds, disp8*N edges, disp32.
            ("62f1fe486f08", Vmovdqu64Zm, [z(1), g(0, 0, 64), N, N]),
            (
                "62c1fe486f4c247f",
                Vmovdqu64Zm,
                [z(17), g(12, 8128, 64), N, N],
            ),
            (
                "6261fe486f7d80",
                Vmovdqu64Zm,
                [z(31), g(5, -8192, 64), N, N],
            ),
            ("62d1fe486f5500", Vmovdqu64Zm, [z(2), g(13, 0, 64), N, N]),
            (
                "62b1fe486f54a401",
                Vmovdqu64Zm,
                [z(2), m(Base::Gpr(4), Some(12), 4, 64, 64), N, N],
            ),
            ("62d1fe486f1424", Vmovdqu64Zm, [z(2), g(12, 0, 64), N, N]),
            (
                "62b1fe486f94b864000000",
                Vmovdqu64Zm,
                [z(2), m(Base::Gpr(0), Some(15), 4, 100, 64), N, N],
            ),
            (
                "62f1fe486f9040000000",
                Vmovdqu64Zm,
                [z(2), g(0, 64, 64), N, N],
            ),
            (
                "62f1fe486f14dd00100000",
                Vmovdqu64Zm,
                [z(2), m(Base::None, Some(3), 8, 0x1000, 64), N, N],
            ),
            (
                "62f1fe486f142540000000",
                Vmovdqu64Zm,
                [z(2), m(Base::None, None, 1, 0x40, 64), N, N],
            ),
            (
                "62f1fe486f1500010000",
                Vmovdqu64Zm,
                [z(2), m(Base::Rip, None, 1, 0x100, 64), N, N],
            ),
            // Other EVEX forms with high registers.
            (
                "62027d48587cb77f",
                VpbroadcastdZm,
                [z(31), m(Base::Gpr(15), Some(14), 4, 508, 4), N, N],
            ),
            (
                "624295508331",
                VpmultishiftqbZZmb,
                [z(30), z(29), g(9, 0, 8), N],
            ),
            ("62a17540dbc2", VpanddZZZ, [z(16), z(17), z(18), N]),
            ("62d13d48dbff", VpanddZZZ, [z(7), z(8), z(15), N]),
            ("62010540efff", VpxordZZZ, [z(31), z(31), z(31), N]),
            ("62917c485bcf", Vcvtdq2psZZ, [z(1), z(31), N, N]),
            (
                "62a3fd481bec07",
                Vextractf64x4YZi,
                [y(20), z(21), imm(7), N],
            ),
            // VEX.
            ("c4437d19c7ff", Vextractf128XYi, [x(15), y(8), imm(255), N]),
            ("c4e16c58cb", VaddpsYYY, [y(1), y(2), y(3), N]),
            ("c5ec58cb", VaddpsYYY, [y(1), y(2), y(3), N]),
            ("c4410c58fd", VaddpsYYY, [y(15), y(14), y(13), N]),
            ("c4e16858cb", VaddpsXXX, [x(1), x(2), x(3), N]),
            ("c5e858cb", VaddpsXXX, [x(1), x(2), x(3), N]),
            ("c5b858ca", VaddpsXXX, [x(1), x(8), x(2), N]),
            ("c4e16b7ccb", VhaddpsXXX, [x(1), x(2), x(3), N]),
            ("c4e17a16ca", VmovshdupXX, [x(1), x(2), N, N]),
            ("c4c17a16ca", VmovshdupXX, [x(1), x(10), N, N]),
            ("c4e16a59cb", VmulssXXX, [x(1), x(2), x(3), N]),
            ("c4e16a58cb", VaddssXXX, [x(1), x(2), x(3), N]),
            ("c4c16a58cf", VaddssXXX, [x(1), x(2), x(15), N]),
            ("c4e17877", Vzeroupper, [N; 4]),
            (
                "c4a16a594c9580",
                VmulssXXm,
                [x(1), x(2), m(Base::Gpr(5), Some(10), 4, -128, 4), N],
            ),
            ("c5ea594d7f", VmulssXXm, [x(1), x(2), g(5, 127, 4), N]),
            ("c5ea59cb", VmulssXXX, [x(1), x(2), x(3), N]),
        ]
    }

    #[test]
    fn witnesses_decode() {
        for (s, id, args) in witnesses() {
            check(s, id, args);
        }
    }

    #[test]
    fn every_a_form_is_covered() {
        let mut seen: Vec<FormId> = witnesses().iter().map(|w| w.1).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen, FormId::ALL.to_vec());
    }

    #[test]
    fn every_proper_prefix_is_truncated() {
        for (s, _, _) in witnesses() {
            let b = hex(s);
            for n in 0..b.len() {
                let e = one(&b[..n]).expect_err(s);
                assert_eq!(e.stage, Stage::Decode, "{s}[..{n}]");
                assert!(e.reason.contains("truncated"), "{s}[..{n}]: {}", e.reason);
            }
        }
    }

    #[test]
    fn trailing_bytes_are_left_alone() {
        let (i, n) = dec("c5f87790909090");
        assert_eq!((i.id(), n), (FormId::Vzeroupper, 3));
    }

    #[test]
    fn vex2_and_vex3_keep_their_choices() {
        let (a, na) = dec("c5ec58cb");
        let (b, nb) = dec("c4e16c58cb");
        assert_eq!(a.args(), b.args());
        assert_eq!((na, nb), (4, 5));
        assert_eq!(a.choices().prefix(), Prefix::Vex2);
        assert_eq!(b.choices().prefix(), Prefix::Vex3);
        let (a, _) = dec("c5f877");
        let (b, _) = dec("c4e17877");
        assert_eq!(a.args(), b.args());
        assert_ne!(a.choices(), b.choices());
    }

    #[test]
    fn evex_choices_are_preserved() {
        let (i, _) = dec("62f1fe486f9040000000");
        let c = i.choices();
        assert_eq!(
            (c.prefix(), c.w(), c.ll(), c.disp()),
            (Prefix::Evex, true, 2, Width::B32)
        );
        assert!(!c.sib() && !c.b() && c.mask().is_none() && !c.zero());
        let (i, _) = dec("62f1fe486f142540000000");
        assert!(i.choices().sib());
        assert_eq!(i.choices().disp(), Width::B32);
        let (i, _) = dec("62f1fe486f146540000000");
        assert_eq!(i.choices().sib_scale_if_no_index(), 1);
        assert_eq!(i.args()[1], m(Base::None, None, 1, 0x40, 64));
    }

    #[test]
    fn ignored_w_and_l_are_stored() {
        let (i, _) = dec("c4e1ec58cb");
        assert!(i.choices().w());
        let (i, _) = dec("c5ee59cb");
        assert_eq!(i.id(), FormId::VmulssXXX);
        assert_eq!(i.choices().ll(), 1);
        let (i, _) = dec("c5ea59cb");
        assert_eq!(i.choices().ll(), 0);
    }

    #[test]
    fn ignored_extension_bits_are_stored() {
        // VEX3 reg-direct: X is ignored.
        assert_eq!(dec("c4a16858cb").0.choices().ignored_ext(), 0b010);
        // vzeroupper consumes nothing.
        assert_eq!(dec("c57877").0.choices().ignored_ext(), 0b001);
        assert_eq!(dec("c4017877").0.choices().ignored_ext(), 0b111);
        // EVEX memory without SIB: X ignored.
        assert_eq!(dec("62b1fe486f08").0.choices().ignored_ext(), 0b010);
        // EVEX RIP-relative: B ignored.
        assert_eq!(dec("62d1fe486f1500000000").0.choices().ignored_ext(), 0b100);
        // EVEX SIB without base: B ignored.
        assert_eq!(
            dec("62d1fe486f142540000000").0.choices().ignored_ext(),
            0b100
        );
        // EVEX reg-direct consumes X and B.
        assert_eq!(dec("62917c485bcf").0.choices().ignored_ext(), 0);
        // ordinary encodings store nothing.
        assert_eq!(dec("62f25548b866f2").0.choices().ignored_ext(), 0);
    }

    #[test]
    fn rejects_prefixes_before_vex_evex_ret() {
        for s in [
            "66c5f877", "f2c5f877", "f3c3", "2ec3", "64c5f877", "f0c5f877", "66c3",
        ] {
            rej(s, "legacy prefix");
        }
        rej("67c5f877", "legacy prefix");
        rej("40f27d48581500000000", "REX");
        rej("48c3", "REX");
        rej("4cc5f877", "REX");
        rej("90", "unknown opcode");
        rej("0f77", "unknown opcode");
    }

    #[test]
    fn rejects_reserved_prefix_bits() {
        rej("62fa7d48581500000000", "P0");
        rej("62f67d48581500000000", "P0");
        rej("62f07d48581500000000", "opcode map");
        rej("62f27948581500000000", "P1");
        rej("c4e07a16ca", "opcode map");
        rej("c4e47a16ca", "opcode map");
    }

    #[test]
    fn rejects_masking_zeroing_and_b_misuse() {
        rej("62f27d4a581500000000", "masking");
        rej("62f27dc8581500000000", "masking");
        rej("62f27d4f581500000000", "masking");
        // b on a register operand: SAE/ER.
        rej("62a17550dbc2", "SAE/ER");
        // b on a non-broadcast memory form.
        rej("62f25558b866f2", "broadcast");
        // b clear on the broadcast row.
        rej("62d2f54883a084ffffff", "EVEX.b=1");
    }

    #[test]
    fn rejects_reserved_vvvv_and_vprime() {
        rej("c5ea16ca", "vvvv");
        rej("62f26d48581500000000", "vvvv");
        rej("62f27d40581500000000", "vvvv");
        rej("c5f177", "no A form");
    }

    #[test]
    fn rejects_unmatched_rows() {
        rej("c5f878", "no A form");
        // W/L mismatch on fixed fields.
        rej("c4c2f9136880", "no A form");
        rej("c4c27d136880", "no A form");
        rej("c5fd5bc1", "no A form");
        // Memory where the form is register-only, and vice versa.
        rej("c57a1608", "no A form");
        rej("62f17c485b00", "no A form");
        rej("c4e27913c1", "no A form");
        // EVEX 128-bit length is a different form.
        rej("62f17c085bd2", "no A form");
        // Register-direct form of the memory-only broadcast row.
        rej("62d2f55883c1", "no A form");
    }

    // ---- R rows: the qt53 fixture. ----

    use crate::{FormId, GprWidth};

    const OBJ: &[u8] = include_bytes!("../tests/fixtures/qt53.o");
    const FUNC_OFF: usize = 144;
    const FUNC_LEN: usize = 1037;

    fn receipt() -> Vec<(u64, usize, String, String)> {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/qt53-forms.json")).unwrap();
        v["instructions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| {
                (
                    i["pc"].as_u64().unwrap(),
                    i["len"].as_u64().unwrap() as usize,
                    i["bytes"].as_str().unwrap().to_string(),
                    i["text"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    }

    fn gpr(name: &str) -> Option<Reg> {
        const Q: [&str; 8] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"];
        const D: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
        let hi = |s: &str| s.parse::<u8>().ok().filter(|n| (8..16).contains(n));
        if let Some(i) = Q.iter().position(|n| *n == name) {
            return Some(Reg::Gpr(i as u8, GprWidth::W64));
        }
        if let Some(i) = D.iter().position(|n| *n == name) {
            return Some(Reg::Gpr(i as u8, GprWidth::W32));
        }
        let n = name.strip_prefix('r')?;
        match n.strip_suffix('d') {
            Some(d) => hi(d).map(|i| Reg::Gpr(i, GprWidth::W32)),
            None => hi(n).map(|i| Reg::Gpr(i, GprWidth::W64)),
        }
    }

    fn vreg(name: &str) -> Option<Reg> {
        let (ctor, n): (fn(u8) -> Result<Reg>, &str) = if let Some(n) = name.strip_prefix("xmm") {
            (Reg::x, n)
        } else if let Some(n) = name.strip_prefix("ymm") {
            (Reg::y, n)
        } else {
            (Reg::z, name.strip_prefix("zmm")?)
        };
        ctor(n.parse().ok()?).ok()
    }

    fn number(t: &str) -> i64 {
        let (neg, t) = match t.strip_prefix('-') {
            Some(r) => (true, r),
            None => (false, t),
        };
        let v = match t.strip_prefix("0x") {
            Some(h) => i64::from_str_radix(h, 16).unwrap(),
            None => t.parse().unwrap(),
        };
        if neg {
            -v
        } else {
            v
        }
    }

    /// `[rdx + 0x3c0]`, `qword ptr [rcx + 4*r9]`, `word ptr cs:[rax + rax]`, ...
    fn text_mem(tok: &str) -> Operand {
        let tok = tok.split('{').next().unwrap();
        let (size, rest) = match tok.split_once(" ptr ") {
            Some((s, r)) => (s, r),
            None => ("", tok),
        };
        let bytes = match size {
            "" => 0,
            "word" => 2,
            "dword" => 4,
            "qword" => 8,
            "xmmword" => 16,
            "ymmword" => 32,
            "zmmword" => 64,
            s => panic!("size {s}"),
        };
        let inner = rest
            .split_once('[')
            .and_then(|(_, r)| r.strip_suffix(']'))
            .unwrap();
        let mut base = Base::None;
        let mut index = None;
        let mut scale = 1u8;
        let mut disp = 0i64;
        let mut sign = 1i64;
        for t in inner.split_whitespace() {
            match t {
                "+" => sign = 1,
                "-" => sign = -1,
                "rip" => base = Base::Rip,
                _ if t.contains('*') => {
                    let (s, r) = t.split_once('*').unwrap();
                    scale = s.parse().unwrap();
                    let Some(Reg::Gpr(i, _)) = gpr(r) else {
                        panic!("{t}")
                    };
                    index = Some(i);
                }
                _ => match gpr(t) {
                    Some(Reg::Gpr(i, _)) if base == Base::None => base = Base::Gpr(i),
                    Some(Reg::Gpr(i, _)) => index = Some(i),
                    _ => disp = sign * number(t),
                },
            }
        }
        Operand::Mem(Mem::new(base, index, scale, disp as i32, bytes).unwrap())
    }

    /// The form and operands an R-witness text shows (`None`: an A form).
    fn expected(pc: u64, len: usize, text: &str) -> Option<(FormId, [Option<Operand>; 4])> {
        use FormId::*;
        let text = text.split('#').next().unwrap().trim();
        let (mn, ops) = text.split_once(' ').unwrap_or((text, ""));
        let toks: Vec<&str> = if ops.is_empty() {
            vec![]
        } else {
            ops.split(", ").collect()
        };
        let reg =
            |t: &str| Operand::Reg(gpr(t).or_else(|| vreg(t)).unwrap_or_else(|| panic!("{t}")));
        let rm = |t: &str| {
            if t.contains('[') {
                text_mem(t)
            } else {
                reg(t)
            }
        };
        // Address-only operands carry no access width.
        let agen = |t: &str| match text_mem(t) {
            Operand::Mem(m) => {
                Operand::Mem(Mem::new(m.base(), m.index(), m.scale(), m.disp(), 0).unwrap())
            }
            o => o,
        };
        let imm_of =
            |t: &str, bits: u32| Operand::Imm(number(t) as u64 & (u64::MAX >> (64 - bits)));
        let rel = |t: &str| {
            let target = number(t.split(' ').next().unwrap());
            Operand::Rel((target - (pc as i64 + len as i64)) as i32)
        };
        let args = |v: &[Operand]| {
            let mut a = [None; 4];
            for (i, o) in v.iter().enumerate() {
                a[i] = Some(*o);
            }
            a
        };
        let t = &toks;
        Some(match mn {
            "mov" => (MovRm64R64, args(&[reg(t[0]), reg(t[1])])),
            "shr" => (ShrRm64I8, args(&[reg(t[0]), imm_of(t[1], 8)])),
            "shl" => (ShlRm64I8, args(&[reg(t[0]), imm_of(t[1], 8)])),
            "cmp" if gpr(t[1]).is_some() => (CmpRm64R64, args(&[reg(t[0]), reg(t[1])])),
            "cmp" => (CmpRm64I32, args(&[reg(t[0]), imm_of(t[1], 32)])),
            "add" if (-128..128).contains(&number(t[1])) => {
                (AddRm64I8, args(&[reg(t[0]), imm_of(t[1], 8)]))
            }
            "add" => (AddRm64I32, args(&[reg(t[0]), imm_of(t[1], 32)])),
            "lea" => (LeaR64M, args(&[reg(t[0]), agen(t[1])])),
            "xor" => (XorRm32R32, args(&[reg(t[0]), reg(t[1])])),
            "nop" => (NopRm16, args(&[agen(t[0])])),
            "jb" => (JbRel32, args(&[rel(t[0])])),
            "jae" => (JaeRel32, args(&[rel(t[0])])),
            "jmp" => (JmpRel8, args(&[rel(t[0])])),
            "ret" => (Ret, args(&[])),
            "vxorps" => (VxorpsXXX, args(&[reg(t[0]), reg(t[1]), reg(t[2])])),
            "vmulps" => (VmulpsXXX, args(&[reg(t[0]), reg(t[1]), reg(t[2])])),
            "vmovdqa64" => (Vmovdqa64Zm, args(&[reg(t[0]), rm(t[1])])),
            "vmovsd" => (VmovsdXm, args(&[reg(t[0]), rm(t[1])])),
            "vfmadd132ps" => (Vfmadd132psZZm, args(&[reg(t[0]), reg(t[1]), rm(t[2])])),
            "vinsertps" => (
                VinsertpsXXXi,
                args(&[reg(t[0]), reg(t[1]), reg(t[2]), imm_of(t[3], 8)]),
            ),
            _ => return None,
        })
    }

    #[test]
    fn every_r_witness_decodes_to_the_form_and_operands_its_text_shows() {
        let mut seen = std::collections::BTreeSet::new();
        for (pc, len, bytes, text) in receipt() {
            let Some((id, args)) = expected(pc, len, &text) else {
                continue;
            };
            let (i, n) = dec(&bytes);
            assert_eq!(usize::from(n), len, "{text}");
            assert_eq!(i.id(), id, "{text}");
            assert_eq!(i.args(), &args, "{text}");
            seen.insert(id);
        }
        // Every fixture R row except the synthetic call, plus the A `ret`.
        let want: std::collections::BTreeSet<FormId> = FormId::R
            .into_iter()
            .filter(|i| *i != FormId::CallRel32)
            .chain([FormId::Ret])
            .collect();
        assert_eq!(seen, want);
    }

    #[test]
    fn whole_function_decodes_sequentially_to_the_receipt() {
        let f = &OBJ[FUNC_OFF..FUNC_OFF + FUNC_LEN];
        let r = receipt();
        assert_eq!(r.len(), 166);
        let mut pc = 0usize;
        for (rpc, rlen, rbytes, text) in &r {
            assert_eq!(pc as u64, *rpc, "{text}");
            let (i, n) = one(&f[pc..]).unwrap_or_else(|e| panic!("pc {pc} {text}: {e}"));
            assert_eq!(usize::from(n), *rlen, "{text}");
            let want = hex(rbytes);
            assert_eq!(&f[pc..pc + usize::from(n)], &want[..], "{text}");
            let e = crate::encode::one(&i).unwrap_or_else(|e| panic!("pc {pc} {text}: {e}"));
            assert_eq!(e.as_bytes(), &want[..], "{text}");
            pc += usize::from(n);
        }
        assert_eq!(pc, FUNC_LEN);
    }

    #[test]
    fn every_proper_prefix_of_an_r_witness_is_truncated() {
        for (_, _, bytes, text) in receipt() {
            let b = hex(&bytes);
            for n in 0..b.len() {
                let e = one(&b[..n]).expect_err(&text);
                assert_eq!(e.stage, Stage::Decode, "{text}[..{n}]");
                assert!(
                    e.reason.contains("truncated"),
                    "{text}[..{n}]: {}",
                    e.reason
                );
            }
        }
    }

    #[test]
    fn call_rel32_round_trips() {
        for (s, rel) in [
            ("e810000000", 16),
            ("e8f0ffffff", -16),
            ("e800000000", 0),
            ("e8ffffff7f", i32::MAX),
            ("e800000080", i32::MIN),
        ] {
            let i = check(s, FormId::CallRel32, [Some(Operand::Rel(rel)), N, N, N]);
            assert_eq!(i.choices().prefix(), Prefix::Legacy);
            assert_eq!(crate::encode::one(&i).unwrap().as_bytes(), &hex(s)[..]);
        }
    }

    #[test]
    fn legacy_row_witnesses_beyond_the_fixture() {
        let rax = Some(Operand::Reg(Reg::Gpr(0, GprWidth::W64)));
        // Signed immediates keep their raw bits; negative displacements.
        check("4883c0ff", FormId::AddRm64I8, [rax, imm(0xff), N, N]);
        check("ebfe", FormId::JmpRel8, [Some(Operand::Rel(-2)), N, N, N]);
        // Memory operand of an address-only form: base + disp8, SIB, RIP.
        let lea = |bytes: &str, mem: Option<Operand>| {
            check(
                bytes,
                FormId::LeaR64M,
                [Some(Operand::Reg(Reg::Gpr(8, GprWidth::W64))), mem, N, N],
            )
        };
        lea("4c8d4510", m(Base::Gpr(5), None, 1, 16, 0));
        lea("4c8d0500000000", m(Base::Rip, None, 1, 0, 0));
        lea("4c8d0424", m(Base::Gpr(4), None, 1, 0, 0));
        lea("4e8d04a0", m(Base::Gpr(0), Some(12), 4, 0, 0));
        // REX preserved: bare 40, ignored R/X, W on a W-ignored row.
        let c = |s: &str| *dec(s).0.choices();
        let r = c("4031c9");
        assert_eq!(
            (r.prefix(), r.w(), r.ignored_ext()),
            (Prefix::Rex, false, 0)
        );
        assert_eq!(c("4231c9").ignored_ext(), 0b010);
        assert_eq!(c("4cc1e807").ignored_ext(), 0b001);
        assert_eq!(c("4531c9").ignored_ext(), 0);
        let r = c("4feb00");
        assert_eq!((r.w(), r.ignored_ext()), (true, 0b111));
        assert_eq!(c("eb00").prefix(), Prefix::Legacy);
        // The multi-byte NOP keeps its exact prefix order.
        let (i, n) = dec("66662e0f1f840000000000");
        assert_eq!((i.id(), n), (FormId::NopRm16, 11));
        assert_eq!(i.choices().legacy(), &[0x66, 0x66, 0x2e]);
        let (i, n) = dec("6666666666662e0f1f840000000000");
        assert_eq!((i.id(), n), (FormId::NopRm16, 15));
        assert_eq!(i.choices().legacy().len(), 7);
        assert_eq!(dec("660f1f00").0.args()[0], m(Base::Gpr(0), None, 1, 0, 0));
        assert_eq!(dec("2e660f1f00").0.choices().legacy(), &[0x2e, 0x66]);
    }

    #[test]
    fn rejects_unadmitted_or_misplaced_legacy_prefixes_and_rex() {
        // Prefix not admitted for the row.
        for s in [
            "664889f0",
            "f34889f0",
            "2e4889f0",
            "674889f0",
            "f04889f0",
            "66e800000000",
            "66eb00",
            "f30f1f00",
            "3e660f1f00",
            "64660f1f00",
            "67660f1f00",
            "f0660f1f00",
            "f2660f1f00",
            "66c5f877",
        ] {
            rej(s, "legacy prefix");
        }
        // REX not immediately before the opcode.
        rej("48660f1f00", "REX");
        rej("48662e0f1f00", "REX");
        rej("404889f0", "REX");
        rej("48c5f877", "REX");
        rej("4062f27d48581500000000", "REX");
        rej("48c4e17877", "REX");
        // The mandatory prefix of a pp row.
        rej("0f1f00", "mandatory prefix");
        rej("2e0f1f00", "mandatory prefix");
        // /digit mismatch.
        rej("48c1f807", "ModRM");
        rej("4881c8ff000000", "ModRM");
        rej("4883f001", "ModRM");
        rej("48c1c007", "ModRM");
        rej("660f1f08", "ModRM");
    }

    #[test]
    fn rejects_wrong_w_and_shapes() {
        // Wrong REX.W for a Fixed row.
        rej("89f0", "REX.W");
        rej("4831c9", "REX.W");
        rej("66480f1f00", "REX.W");
        rej("488b00", "unknown opcode");
        // Memory where the row takes a register.
        rej("488900", "ModRM");
        rej("3100", "ModRM");
        // Register-direct form of a memory-only row.
        rej("488dc0", "ModRM");
        rej("660f1fc0", "ModRM");
        // Unknown map-0F opcodes and three-byte maps.
        rej("0f05", "unknown opcode");
        rej("0f3800c0", "unknown opcode");
    }

    #[test]
    fn sixteen_byte_nop_exceeds_fifteen_bytes() {
        rej("666666666666662e0f1f840000000000", "exceeds 15");
        rej("66666666666666666666666666666666", "exceeds 15");
        let e = one(&hex("6666666666662e0f1f84000000")).unwrap_err();
        assert!(e.reason.contains("truncated"), "{}", e.reason);
    }
}
