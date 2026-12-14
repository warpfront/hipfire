// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte decoder for the authored (A) forms: one VEX/EVEX instruction or `ret`
//! from the start of a byte slice, following the "Codec agreement" of the wave-2
//! contract. Every encoding choice is preserved in [`Choices`]; nothing is
//! canonicalized, so `encode(decode(b)) == b` for every admitted `b`.

use crate::table::{self, ROWS};
use crate::{
    Base, Choices, Error, Family, Field, FormId, Inst, Map, Mem, ModRm, Operand, OperandClass, Pp,
    Prefix, Reg, Result, Row, Slot, Stage, Width,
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

/// Decode exactly one A-form instruction from the start of `bytes`; returns the
/// typed instruction and its length in bytes.
pub fn one(bytes: &[u8]) -> Result<(Inst, u8)> {
    let lim = bytes.len().min(15);
    let mut c = Cur {
        b: &bytes[..lim],
        pos: 0,
        whole: bytes.len(),
    };
    let first = c.u8()?;
    match first {
        0xc3 => {
            let row = table::row(FormId::Ret);
            let ch = Choices::new(
                Prefix::Legacy,
                &[],
                false,
                0,
                false,
                0,
                Width::None,
                Width::None,
                None,
                false,
                false,
                0,
            )?;
            Ok((Inst::new(row, [None; 4], ch)?, 1))
        }
        0xc4 | 0xc5 | 0x62 => vex_evex(first, &mut c),
        0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 => {
            err(format!("legacy prefix {first:#04x} before an A form"))
        }
        0x40..=0x4f => err(format!("REX prefix {first:#04x} before an A form")),
        _ => err(format!("unknown opcode {first:#04x}")),
    }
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
                Some(OperandClass::Mem(_)) => md != 3,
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
                    let OperandClass::Mem(n) = classes[i] else {
                        return err("memory operand where the form takes a register");
                    };
                    Some(Operand::Mem(Mem::new(base, index, scale, disp, n)?))
                }
            },
            Slot::Imm => Some(Operand::Imm(imm)),
            Slot::OpcodeReg | Slot::Rel => return err("slot kind is not decodable by A forms"),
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
        &[],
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
}
