// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Typed instruction → bytes (design §4, "Codec agreement").
//!
//! [`one`] re-derives every bit from the typed fields of an [`Inst`] and its row.
//! It never canonicalizes: the chosen prefix kind, displacement width, SIB
//! presence, `W`/`L'L` of ignored fields and ignored extension bits are
//! reproduced exactly, and a choice the architecture does not admit for these
//! operands is rejected with [`Stage::Encode`].

use crate::table;
use crate::{
    Base, Encoded, Error, Family, Field, FormId, Inst, Map, Mem, ModRm, Operand, Pp, Prefix, Reg,
    Result, Row, Slot, Stage, Width,
};

/// `ignored_ext` bit positions (architectural polarity).
const R: u8 = 1;
const X: u8 = 2;
const B: u8 = 4;
const R_HI: u8 = 8;

fn fail<T>(id: FormId, why: impl AsRef<str>) -> Result<T> {
    Err(Error::new(
        Stage::Encode,
        0,
        0,
        format!("{id:?}: {}", why.as_ref()),
    ))
}

fn number(r: Reg) -> u8 {
    match r {
        Reg::Gpr(i, _) | Reg::X(i) | Reg::Y(i) | Reg::Z(i) | Reg::K(i) => i,
    }
}

fn pp_bits(pp: Pp) -> u8 {
    match pp {
        Pp::None => 0,
        Pp::P66 => 1,
        Pp::F3 => 2,
        Pp::F2 => 3,
    }
}

/// The memory-operand bytes of one instruction.
struct MemBytes {
    modrm_mod: u8,
    rm: u8,
    sib: Option<u8>,
    disp: Vec<u8>,
    /// Architectural X/B values and whether the encoding consumes them.
    x: bool,
    x_used: bool,
    b: bool,
    b_used: bool,
}

fn memory(
    row: &Row,
    m: &Mem,
    sib_present: bool,
    scale_no_index: u8,
    disp: Width,
) -> Result<MemBytes> {
    let id = row.id();
    let evex = row.family() == Family::Evex;
    let d = m.disp();
    let ss = |s: u8| match s {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => 3,
    };
    if sib_present {
        // SIB index/ss.
        if m.index().is_some() && scale_no_index != 0 {
            return fail(
                id,
                "sib_scale_if_no_index set although the SIB has an index",
            );
        }
    } else if scale_no_index != 0 {
        return fail(id, "sib_scale_if_no_index set without a SIB byte");
    }
    let sib_byte = |base: u8| {
        let (idx, scale_bits, x) = match m.index() {
            Some(i) => (i & 7, ss(m.scale()), i >> 3 != 0),
            None => (4, scale_no_index, false),
        };
        (scale_bits << 6 | idx << 3 | (base & 7), x)
    };
    match m.base() {
        Base::Rip => {
            if sib_present {
                return fail(id, "RIP-relative cannot carry a SIB byte");
            }
            if disp != Width::B32 {
                return fail(id, "RIP-relative requires disp32");
            }
            Ok(MemBytes {
                modrm_mod: 0,
                rm: 5,
                sib: None,
                disp: d.to_le_bytes().to_vec(),
                x: false,
                x_used: false,
                b: false,
                b_used: false,
            })
        }
        Base::None => {
            if !sib_present {
                return fail(id, "base-less memory operand requires a SIB byte");
            }
            if disp != Width::B32 {
                return fail(id, "base-less memory operand requires disp32");
            }
            let (s, x) = sib_byte(5);
            Ok(MemBytes {
                modrm_mod: 0,
                rm: 4,
                sib: Some(s),
                disp: d.to_le_bytes().to_vec(),
                x,
                x_used: true,
                b: false,
                b_used: false,
            })
        }
        Base::Gpr(base) => {
            let needs_sib = m.index().is_some() || base & 7 == 4;
            if needs_sib && !sib_present {
                return fail(id, "memory operand requires a SIB byte");
            }
            let (modrm_mod, bytes) = match disp {
                Width::None => {
                    if d != 0 {
                        return fail(id, "no displacement but the operand's is non-zero");
                    }
                    if base & 7 == 5 {
                        return fail(id, "RBP/R13 base requires a displacement");
                    }
                    (0, Vec::new())
                }
                Width::B8 => {
                    let n = if evex { i32::from(row.tuple_n()) } else { 1 };
                    if n == 0 {
                        return fail(id, "EVEX memory operand without a tuple size");
                    }
                    if d % n != 0 {
                        return fail(id, format!("disp8 {d} is not a multiple of N={n}"));
                    }
                    match i8::try_from(d / n) {
                        Ok(q) => (1, vec![q as u8]),
                        Err(_) => return fail(id, format!("disp8*{n} cannot reach {d}")),
                    }
                }
                Width::B32 => (2, d.to_le_bytes().to_vec()),
                _ => return fail(id, "illegal displacement width"),
            };
            let (rm, sib, x, x_used) = if sib_present {
                let (s, x) = sib_byte(base);
                (4, Some(s), x, true)
            } else {
                (base & 7, None, false, false)
            };
            Ok(MemBytes {
                modrm_mod,
                rm,
                sib,
                disp: bytes,
                x,
                x_used,
                b: base >> 3 != 0,
                b_used: true,
            })
        }
    }
}

/// Encodes `inst` exactly as its typed fields say.
pub fn one(inst: &Inst) -> Result<Encoded> {
    let id = inst.id();
    let row = table::row(id);
    let c = inst.choices();
    let args = inst.args();
    let family = row.family();
    let evex = family == Family::Evex;

    if family == Family::Legacy && !id.is_authored() {
        let admitted = table::admitted_legacy(id);
        if c.legacy().iter().any(|b| !admitted.contains(b)) {
            return fail(id, "legacy prefix byte not admitted for this row");
        }
        let need = match row.pp() {
            Pp::None => None,
            Pp::P66 => Some(0x66),
            Pp::F3 => Some(0xf3),
            Pp::F2 => Some(0xf2),
        };
        if need.is_some_and(|b| !c.legacy().contains(&b)) {
            return fail(id, "the row's mandatory prefix is missing");
        }
    } else if !c.legacy().is_empty() {
        return fail(id, "legacy prefix bytes are not admitted on A rows");
    }
    match (family, c.prefix()) {
        (Family::Legacy, Prefix::Legacy) => {}
        (Family::Legacy, Prefix::Rex) if !id.is_authored() => {}
        (Family::Legacy, Prefix::Rex) => return fail(id, "REX is not admitted on A rows"),
        (Family::Vex, Prefix::Vex2 | Prefix::Vex3) | (Family::Evex, Prefix::Evex) => {}
        (_, p) => return fail(id, format!("prefix {p:?} does not fit family {family:?}")),
    }
    if c.imm() != row.imm() {
        return fail(id, "immediate width differs from the row's");
    }

    // Slots → operands.
    let has_modrm = match row.modrm() {
        ModRm::RegRm | ModRm::Digit(_) => true,
        ModRm::None => false,
        other => {
            return Err(Error::new(
                Stage::Unsupported,
                0,
                0,
                format!("{id:?}: ModRM form {other:?} is not encodable"),
            ))
        }
    };
    let (mut reg, mut vvvv, mut rm, mut imm) = (None, None, None, None);
    for (slot, arg) in row.slots().iter().zip(args.iter()) {
        match (slot, arg) {
            (Slot::None, _) => {}
            (Slot::Reg, Some(Operand::Reg(r))) => reg = Some(number(*r)),
            (Slot::Vvvv, Some(Operand::Reg(r))) => vvvv = Some(number(*r)),
            (Slot::Rm, Some(op @ (Operand::Reg(_) | Operand::Mem(_)))) => rm = Some(*op),
            (Slot::Imm, Some(Operand::Imm(v))) => imm = Some(*v),
            (Slot::Rel, Some(Operand::Rel(v))) => imm = Some(u64::from(*v as u32)),
            (s, _) => {
                return Err(Error::new(
                    Stage::Unsupported,
                    0,
                    0,
                    format!("{id:?}: slot {s:?} is not an A slot"),
                ))
            }
        }
    }
    let want_reg = row.modrm() == ModRm::RegRm;
    if has_modrm != rm.is_some() || want_reg != reg.is_some() {
        return fail(id, "ModRM presence disagrees with the row's slots");
    }
    let rm_reg = match rm {
        Some(Operand::Reg(r)) => Some(number(r)),
        _ => None,
    };
    if !evex {
        for n in [reg, vvvv, rm_reg].into_iter().flatten() {
            if n > 15 {
                return fail(id, format!("register {n} is not VEX-encodable"));
            }
        }
    }

    // W and L'L.
    match row.w() {
        Field::Fixed(v) if c.w() != (v == 1) => {
            return fail(id, "W differs from the row's fixed W")
        }
        _ => {}
    }
    let ll_max = if evex { 3 } else { 1 };
    match row.ll() {
        Field::Fixed(v) if c.ll() != v => {
            return fail(id, "L'L differs from the row's fixed value")
        }
        Field::Ignored if c.ll() > ll_max && family != Family::Legacy => {
            return fail(id, "L'L out of range")
        }
        _ => {}
    }
    if family == Family::Legacy {
        if c.ll() != 0 || c.mask().is_some() || c.zero() || c.b() {
            return fail(id, "non-default choices on a legacy row");
        }
        if c.prefix() == Prefix::Legacy && c.w() {
            return fail(id, "REX.W requires a REX prefix");
        }
    } else if c.ll() > ll_max {
        return fail(id, "L'L out of range");
    }

    // EVEX-only controls.
    if c.mask().is_some() || c.zero() {
        return fail(id, "A rows admit no masking or zeroing");
    }

    // Operand-derived extension bits (architectural polarity).
    let mut ext = 0u8;
    let mut consumed = 0u8;
    let mut modrm_reg = match row.modrm() {
        ModRm::Digit(d) => d,
        _ => 0,
    };
    let mut vvvv_n = 0u8;
    let mut v_hi = false;
    if let Some(n) = reg {
        modrm_reg = n & 7;
        consumed |= R;
        if n & 8 != 0 {
            ext |= R;
        }
        if evex {
            consumed |= R_HI;
            if n & 16 != 0 {
                ext |= R_HI;
            }
        }
    }
    if let Some(n) = vvvv {
        vvvv_n = n & 15;
        v_hi = n & 16 != 0;
    }
    let mut modrm_mod = 3u8;
    let mut modrm_rm = 0u8;
    let mut sib = None;
    let mut disp_bytes = Vec::new();
    let mut mem_present = false;
    match rm {
        Some(Operand::Reg(_)) => {
            let n = rm_reg.unwrap_or(0);
            modrm_rm = n & 7;
            consumed |= B;
            if n & 8 != 0 {
                ext |= B;
            }
            if evex {
                consumed |= X;
                if n & 16 != 0 {
                    ext |= X;
                }
            }
            if c.sib() || c.disp() != Width::None || c.sib_scale_if_no_index() != 0 {
                return fail(
                    id,
                    "SIB or displacement chosen for a register-direct operand",
                );
            }
        }
        Some(Operand::Mem(m)) => {
            mem_present = true;
            let mb = memory(row, &m, c.sib(), c.sib_scale_if_no_index(), c.disp())?;
            modrm_mod = mb.modrm_mod;
            modrm_rm = mb.rm;
            sib = mb.sib;
            disp_bytes = mb.disp;
            if mb.x_used {
                consumed |= X;
                if mb.x {
                    ext |= X;
                }
            }
            if mb.b_used {
                consumed |= B;
                if mb.b {
                    ext |= B;
                }
            }
        }
        _ => {
            if c.sib() || c.disp() != Width::None || c.sib_scale_if_no_index() != 0 {
                return fail(id, "SIB or displacement chosen without a memory operand");
            }
        }
    }

    // Ignored extension bits: only where the encoding does not consume them.
    let mut allowed = !consumed & (R | X | B);
    if evex && !has_modrm {
        allowed |= R_HI;
    }
    let ign = c.ignored_ext();
    if ign & !allowed != 0 {
        return fail(
            id,
            format!("ignored_ext {ign:#x} sets a consumed, reserved or absent bit (allowed {allowed:#x})"),
        );
    }
    ext |= ign;

    // EVEX b.
    if evex {
        if row.broadcast() && !mem_present {
            return fail(id, "broadcast row without a memory operand");
        }
        if c.b() != (row.broadcast() && mem_present) {
            return fail(
                id,
                if c.b() {
                    "EVEX.b is not admitted here (SAE/ER or non-broadcast)"
                } else {
                    "broadcast row requires EVEX.b"
                },
            );
        }
    }

    let map = match row.map() {
        Map::Primary => 0u8,
        Map::M0f => 1,
        Map::M0f38 => 2,
        Map::M0f3a => 3,
    };
    let inv = |mask: u8| u8::from(ext & mask == 0);
    let mut out: Vec<u8> = Vec::with_capacity(15);
    out.extend_from_slice(c.legacy());
    match c.prefix() {
        Prefix::Vex2 => {
            if row.map() != Map::M0f {
                return fail(id, "VEX2 requires map 0F");
            }
            if c.w() {
                return fail(id, "VEX2 cannot carry W=1");
            }
            if ext & (X | B) != 0 {
                return fail(id, "VEX2 cannot carry X/B extension");
            }
            out.push(0xc5);
            out.push(inv(R) << 7 | (!vvvv_n & 15) << 3 | c.ll() << 2 | pp_bits(row.pp()));
        }
        Prefix::Vex3 => {
            if map == 0 {
                return fail(id, "VEX has no primary map");
            }
            out.push(0xc4);
            out.push(inv(R) << 7 | inv(X) << 6 | inv(B) << 5 | map);
            out.push(u8::from(c.w()) << 7 | (!vvvv_n & 15) << 3 | c.ll() << 2 | pp_bits(row.pp()));
        }
        Prefix::Evex => {
            if map == 0 {
                return fail(id, "EVEX has no primary map");
            }
            out.push(0x62);
            out.push(inv(R) << 7 | inv(X) << 6 | inv(B) << 5 | inv(R_HI) << 4 | map);
            out.push(u8::from(c.w()) << 7 | (!vvvv_n & 15) << 3 | 1 << 2 | pp_bits(row.pp()));
            out.push(c.ll() << 5 | u8::from(c.b()) << 4 | u8::from(!v_hi) << 3);
        }
        Prefix::Legacy => {
            if ext != 0 || c.w() {
                return fail(id, "REX bits are set but the prefix kind is not REX");
            }
        }
        Prefix::Rex => {
            out.push(0x40 | u8::from(c.w()) << 3 | (ext & R) << 2 | (ext & X) | (ext & B) >> 2)
        }
    }
    if row.map() == Map::M0f && family == Family::Legacy {
        out.push(0x0f);
    }
    out.push(row.opcode());
    if has_modrm {
        out.push(modrm_mod << 6 | modrm_reg << 3 | modrm_rm);
        out.extend(sib);
        out.extend(disp_bytes);
    }
    if let Some(v) = imm {
        let n = usize::from(row.imm().bytes());
        out.extend_from_slice(&v.to_le_bytes()[..n]);
    }
    Encoded::new(&out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{table, Choices, GprWidth};

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }
    fn z(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Z(i)))
    }
    fn y(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Y(i)))
    }
    fn x(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::X(i)))
    }
    fn imm(v: u64) -> Option<Operand> {
        Some(Operand::Imm(v))
    }
    fn mem(base: Base, index: Option<u8>, scale: u8, disp: i32, bytes: u8) -> Option<Operand> {
        Some(Operand::Mem(
            Mem::new(base, index, scale, disp, bytes).unwrap(),
        ))
    }
    fn at(base: u8, disp: i32, bytes: u8) -> Option<Operand> {
        mem(Base::Gpr(base), None, 1, disp, bytes)
    }
    const NO: [Option<Operand>; 4] = [None; 4];
    fn a3(a: Option<Operand>, b: Option<Operand>, c: Option<Operand>) -> [Option<Operand>; 4] {
        [a, b, c, None]
    }
    fn a2(a: Option<Operand>, b: Option<Operand>) -> [Option<Operand>; 4] {
        [a, b, None, None]
    }

    /// Choices spelled out: no mask, no legacy bytes.
    #[allow(clippy::too_many_arguments)]
    fn ch(
        id: FormId,
        prefix: Prefix,
        w: bool,
        ll: u8,
        sib: bool,
        scale: u8,
        disp: Width,
        b: bool,
        ign: u8,
    ) -> Choices {
        Choices::new(
            prefix,
            &[],
            w,
            ll,
            sib,
            scale,
            disp,
            table::row(id).imm(),
            None,
            false,
            b,
            ign,
        )
        .unwrap()
    }
    fn inst(id: FormId, args: [Option<Operand>; 4], c: Choices) -> Inst {
        Inst::new(table::row(id), args, c).unwrap()
    }
    fn enc(i: &Inst) -> Vec<u8> {
        one(i).unwrap().as_bytes().to_vec()
    }
    fn rejected(i: &Inst) -> String {
        let e = one(i).expect_err("must be rejected");
        assert_eq!(e.stage, Stage::Encode, "{e}");
        e.reason
    }

    /// Canonical instructions with their llvm-mc (or M0 listing) bytes.
    fn canonical_cases() -> Vec<(FormId, [Option<Operand>; 4], &'static str)> {
        use FormId::*;
        let rip = |d| mem(Base::Rip, None, 1, d, 64);
        vec![
            // vmovdqu64: SIB/RIP/no-base/RBP/R13/RSP/R12, disp8*64 edges.
            (
                Vmovdqu64Zm,
                a2(z(31), mem(Base::Rip, None, 1, 16, 64)),
                "6261fe486f3d10000000",
            ),
            (Vmovdqu64Zm, a2(z(0), at(4, 0, 64)), "62f1fe486f0424"),
            (Vmovdqu64Zm, a2(z(1), at(12, 64, 64)), "62d1fe486f4c2401"),
            (Vmovdqu64Zm, a2(z(2), at(13, 0, 64)), "62d1fe486f5500"),
            (Vmovdqu64Zm, a2(z(3), at(5, 0, 64)), "62f1fe486f5d00"),
            (
                Vmovdqu64Zm,
                a2(z(4), mem(Base::Gpr(0), Some(15), 8, -8192, 64)),
                "62b1fe486f64f880",
            ),
            (Vmovdqu64Zm, a2(z(5), at(0, 8128, 64)), "62f1fe486f687f"),
            (
                Vmovdqu64Zm,
                a2(z(6), at(0, 8192, 64)),
                "62f1fe486fb000200000",
            ),
            (Vmovdqu64Zm, a2(z(7), at(0, 65, 64)), "62f1fe486fb841000000"),
            (
                Vmovdqu64Zm,
                a2(z(8), mem(Base::None, Some(1), 4, 0x1000, 64)),
                "6271fe486f048d00100000",
            ),
            (
                Vmovdqu64Zm,
                a2(z(9), mem(Base::None, None, 1, 0x20, 64)),
                "6271fe486f0c2520000000",
            ),
            (
                Vmovdqu64Zm,
                a2(z(10), mem(Base::Gpr(6), Some(10), 4, 64, 64)),
                "6231fe486f549601",
            ),
            (
                Vmovdqu64Zm,
                a2(z(11), mem(Base::Gpr(12), Some(13), 2, 0, 64)),
                "6211fe486f1c6c",
            ),
            (Vmovdqu64Zm, a2(z(12), at(2, 0, 64)), "6271fe486f22"),
            (
                Vmovdqu64Zm,
                a2(z(14), mem(Base::Gpr(9), Some(12), 4, 128, 64)),
                "6211fe486f74a102",
            ),
            (Vmovdqu64Zm, a2(z(15), at(3, -8192, 64)), "6271fe486f7b80"),
            (
                Vmovdqu64Zm,
                a2(z(31), rip(0x7fff_fff0)),
                "6261fe486f3df0ffff7f",
            ),
            // vpbroadcastd (N=4).
            (
                VpbroadcastdZm,
                a2(z(17), mem(Base::Gpr(2), Some(9), 4, 8, 4)),
                "62a27d48584c8a02",
            ),
            (VpbroadcastdZm, a2(z(16), at(0, 508, 4)), "62e27d4858407f"),
            (VpbroadcastdZm, a2(z(16), at(0, -512, 4)), "62e27d48584080"),
            // vpmultishiftqb (N=8, broadcast).
            (
                VpmultishiftqbZZmb,
                a3(z(4), z(1), at(8, -124, 8)),
                "62d2f55883a084ffffff",
            ),
            (
                VpmultishiftqbZZmb,
                a3(z(20), z(31), at(7, 72, 8)),
                "62e28550836709",
            ),
            (
                VpmultishiftqbZZmb,
                a3(z(4), z(1), at(4, 8, 8)),
                "62f2f55883642401",
            ),
            // vpandd / vpxord / vcvtdq2ps: EVEX register numbers 7/8/15/16/24/30/31.
            (VpanddZZZ, a3(z(1), z(2), z(3)), "62f16d48dbcb"),
            (VpanddZZZ, a3(z(17), z(30), z(31)), "62810d40dbcf"),
            (VpanddZZZ, a3(z(8), z(9), z(15)), "62513548dbc7"),
            (VpanddZZZ, a3(z(16), z(7), z(24)), "62814548dbc0"),
            (VpanddZZZ, a3(z(7), z(16), z(8)), "62d17d40dbf8"),
            (Vcvtdq2psZZ, a2(z(8), z(24)), "62117c485bc0"),
            (Vcvtdq2psZZ, a2(z(0), z(7)), "62f17c485bc7"),
            (VpxordZZZ, a3(z(1), z(2), z(3)), "62f16d48efcb"),
            (VpxordZZZ, a3(z(31), z(16), z(17)), "62217d40eff9"),
            // vfmadd231ps (N=64).
            (
                Vfmadd231psZZm,
                a3(z(4), z(5), at(6, -896, 64)),
                "62f25548b866f2",
            ),
            (
                Vfmadd231psZZm,
                a3(z(31), z(31), at(15, 8128, 64)),
                "62420540b87f7f",
            ),
            (
                Vfmadd231psZZm,
                a3(z(0), z(1), at(15, -8192, 64)),
                "62d27548b84780",
            ),
            // vextractf64x4 / vextractf128.
            (Vextractf64x4YZi, a3(y(9), z(20), imm(1)), "62c3fd481be101"),
            (
                Vextractf64x4YZi,
                a3(y(31), z(0), imm(255)),
                "6293fd481bc7ff",
            ),
            (Vextractf64x4YZi, a3(y(0), z(31), imm(7)), "6263fd481bf807"),
            (Vextractf64x4YZi, a3(y(4), z(7), imm(1)), "62f3fd481bfc01"),
            (Vextractf128XYi, a3(x(8), y(9), imm(1)), "c4437d19c801"),
            (Vextractf128XYi, a3(x(1), y(2), imm(0)), "c4e37d19d100"),
            (Vextractf128XYi, a3(x(15), y(0), imm(255)), "c4c37d19c7ff"),
            (Vextractf128XYi, a3(x(6), y(4), imm(1)), "c4e37d19e601"),
            // vaddps ymm / xmm, vhaddps.
            (VaddpsYYY, a3(y(1), y(2), y(3)), "c5ec58cb"),
            (VaddpsYYY, a3(y(9), y(10), y(3)), "c52c58cb"),
            (VaddpsYYY, a3(y(1), y(2), y(15)), "c4c16c58cf"),
            (VaddpsYYY, a3(y(15), y(15), y(15)), "c4410458ff"),
            (VaddpsYYY, a3(y(7), y(8), y(7)), "c5bc58ff"),
            (VaddpsYYY, a3(y(4), y(7), y(4)), "c5c458e4"),
            (VaddpsXXX, a3(x(1), x(2), x(3)), "c5e858cb"),
            (VaddpsXXX, a3(x(15), x(14), x(7)), "c50858ff"),
            (VhaddpsXXX, a3(x(1), x(2), x(3)), "c5eb7ccb"),
            (VhaddpsXXX, a3(x(9), x(8), x(15)), "c4413b7ccf"),
            // vcvtph2ps, vmovshdup.
            (Vcvtph2psXm, a2(x(1), at(0, 16, 8)), "c4e279134810"),
            (
                Vcvtph2psXm,
                a2(x(9), mem(Base::Gpr(10), Some(11), 8, -4, 8)),
                "c40279134cdafc",
            ),
            (
                Vcvtph2psXm,
                a2(x(9), mem(Base::Rip, None, 1, 0x30, 8)),
                "c46279130d30000000",
            ),
            (VmovshdupXX, a2(x(1), x(2)), "c5fa16ca"),
            (VmovshdupXX, a2(x(9), x(15)), "c4417a16cf"),
            (VmovshdupXX, a2(x(9), x(7)), "c57a16cf"),
            // scalars.
            (VmulssXXX, a3(x(2), x(3), x(4)), "c5e259d4"),
            (
                VmulssXXm,
                a3(x(2), x(3), mem(Base::Gpr(1), Some(10), 4, 0, 4)),
                "c4a162591491",
            ),
            (VmulssXXm, a3(x(10), x(11), at(4, 4, 4)), "c52259542404"),
            (VmulssXXm, a3(x(10), x(11), at(13, 4, 4)), "c44122595504"),
            (VaddssXXX, a3(x(0), x(1), x(2)), "c5f258c2"),
            (VaddssXXX, a3(x(15), x(0), x(15)), "c4417a58ff"),
            (Vzeroupper, NO, "c5f877"),
            (Ret, NO, "c3"),
        ]
    }

    #[test]
    fn canonical_instructions_match_mc_bytes() {
        for (id, args, want) in canonical_cases() {
            let want: String = want.split_whitespace().collect();
            let i = table::canonical(id, args).unwrap();
            assert_eq!(enc(&i), hex(&want), "{id:?} {args:?}");
        }
    }

    #[test]
    fn every_a_form_is_covered() {
        for id in FormId::ALL {
            assert!(canonical_cases().iter().any(|c| c.0 == id), "{id:?}");
        }
    }

    #[test]
    fn m0_witnesses_exist_in_the_listing() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qt53-forms.json"
        );
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let listing: Vec<&str> = v["instructions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["bytes"].as_str().unwrap())
            .collect();
        let witnesses = [
            "62d2f55883a084ffffff",
            "62f25548b866f2",
            "c4a162591491",
            "62f3fd481bfc01",
            "c5c458e4",
            "c4e37d19e601",
            "c5f877",
            "c3",
        ];
        for w in witnesses {
            assert!(listing.contains(&w), "{w} missing from the M0 listing");
            assert!(
                canonical_cases()
                    .iter()
                    .any(|c| hex(c.2) == hex(w) || c.2.split_whitespace().collect::<String>() == w),
                "{w} not exercised"
            );
        }
    }

    #[test]
    fn noncanonical_choices_are_reproduced() {
        use FormId::*;
        // VEX3 where VEX2 is legal.
        let c = ch(
            VaddpsYYY,
            Prefix::Vex3,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c)),
            hex("c4e16c58cb")
        );
        let c = ch(
            VaddpsXXX,
            Prefix::Vex3,
            false,
            0,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(VaddpsXXX, a3(x(1), x(2), x(3)), c)),
            hex("c4e16858cb")
        );
        let c = ch(
            Vzeroupper,
            Prefix::Vex3,
            false,
            0,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert_eq!(enc(&inst(Vzeroupper, NO, c)), hex("c4e17877"));
        // VEX.W of a WIG row, and L of an L-ignored row.
        let c = ch(
            VaddpsYYY,
            Prefix::Vex3,
            true,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c)),
            hex("c4e1ec58cb")
        );
        let c = ch(
            VmulssXXX,
            Prefix::Vex2,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(VmulssXXX, a3(x(2), x(3), x(4)), c)),
            hex("c5e659d4")
        );
        // disp32 where disp8 fits.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::B32,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(Vmovdqu64Zm, a2(z(13), at(0, 64, 64)), c)),
            hex("6271fe486fa840000000")
        );
        // disp32 zero.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::B32,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(Vmovdqu64Zm, a2(z(0), at(0, 0, 64)), c)),
            hex("62f1fe486f8000000000")
        );
        // redundant SIB, with and without a scale in the dead index.
        for (ss, sib) in [(0u8, "22"), (2, "a2")] {
            let c = ch(
                Vmovdqu64Zm,
                Prefix::Evex,
                true,
                2,
                true,
                ss,
                Width::None,
                false,
                0,
            );
            assert_eq!(
                enc(&inst(Vmovdqu64Zm, a2(z(0), at(2, 0, 64)), c)),
                hex(&format!("62f1fe486f04{sib}"))
            );
        }
        // SIB with a real index at scale 8, base RBP with disp8 0.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            true,
            0,
            Width::B8,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(
                Vmovdqu64Zm,
                a2(z(0), mem(Base::Gpr(5), Some(1), 8, 0, 64)),
                c
            )),
            hex("62f1fe486f44cd00")
        );
    }

    #[test]
    fn ignored_extension_bits_are_placed_inverted() {
        use FormId::*;
        // VEX3 register-direct: X is ignored (bit 1).
        let c = ch(
            VaddpsYYY,
            Prefix::Vex3,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            X,
        );
        assert_eq!(
            enc(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c)),
            hex("c4a16c58cb")
        );
        // VEX3 vzeroupper ignores R, X and B.
        let c = ch(
            Vzeroupper,
            Prefix::Vex3,
            false,
            0,
            false,
            0,
            Width::None,
            false,
            R | X | B,
        );
        assert_eq!(enc(&inst(Vzeroupper, NO, c)), hex("c4017877"));
        // EVEX memory without SIB: X is ignored.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::None,
            false,
            X,
        );
        assert_eq!(
            enc(&inst(Vmovdqu64Zm, a2(z(0), at(0, 0, 64)), c)),
            hex("62b1fe486f00")
        );
        // RIP-relative ignores B (and X).
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::B32,
            false,
            B,
        );
        assert_eq!(
            enc(&inst(
                Vmovdqu64Zm,
                a2(z(31), mem(Base::Rip, None, 1, 16, 64)),
                c
            )),
            hex("6241fe486f3d10000000")
        );
        // SIB without a base ignores B.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            true,
            0,
            Width::B32,
            false,
            B,
        );
        assert_eq!(
            enc(&inst(
                Vmovdqu64Zm,
                a2(z(9), mem(Base::None, None, 1, 0x20, 64)),
                c
            )),
            hex("6251fe486f0c2520000000")
        );
    }

    #[test]
    fn rejects_illegal_vex2() {
        use FormId::*;
        let v2 = |id, w| ch(id, Prefix::Vex2, w, 1, false, 0, Width::None, false, 0);
        // rm >= 8 needs VEX.B.
        let c = v2(VaddpsYYY, false);
        assert!(rejected(&inst(VaddpsYYY, a3(y(1), y(2), y(15)), c)).contains("VEX2"));
        // Index >= 8 needs VEX.X; base >= 8 needs VEX.B.
        let c = ch(
            VmulssXXm,
            Prefix::Vex2,
            false,
            0,
            true,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(
            VmulssXXm,
            a3(x(2), x(3), mem(Base::Gpr(1), Some(10), 4, 0, 4)),
            c,
        ));
        let c = ch(
            VmulssXXm,
            Prefix::Vex2,
            false,
            0,
            false,
            0,
            Width::B8,
            false,
            0,
        );
        rejected(&inst(VmulssXXm, a3(x(2), x(3), at(13, 4, 4)), c));
        // W=1.
        let c = ch(
            VaddpsYYY,
            Prefix::Vex2,
            true,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c));
        // Map 0F3A.
        let c = ch(
            Vextractf128XYi,
            Prefix::Vex2,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(Vextractf128XYi, a3(x(1), y(2), imm(0)), c));
        // Ignored X/B cannot be carried by VEX2.
        let c = ch(
            VaddpsYYY,
            Prefix::Vex2,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            X,
        );
        rejected(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c));
    }

    #[test]
    fn rejects_w_and_ll_against_fixed() {
        use FormId::*;
        let c = ch(
            VpanddZZZ,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(VpanddZZZ, a3(z(1), z(2), z(3)), c));
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            false,
            2,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(Vmovdqu64Zm, a2(z(1), at(0, 0, 64)), c));
        for ll in [0, 1, 3] {
            let c = ch(
                VpanddZZZ,
                Prefix::Evex,
                false,
                ll,
                false,
                0,
                Width::None,
                false,
                0,
            );
            rejected(&inst(VpanddZZZ, a3(z(1), z(2), z(3)), c));
        }
        let c = ch(
            VaddpsYYY,
            Prefix::Vex3,
            false,
            0,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c));
        let c = ch(
            Vextractf128XYi,
            Prefix::Vex3,
            true,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(Vextractf128XYi, a3(x(1), y(2), imm(0)), c));
        // An ignored L is still limited to 0..=1 in VEX.
        let c = ch(
            VmulssXXX,
            Prefix::Vex3,
            false,
            2,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(VmulssXXX, a3(x(2), x(3), x(4)), c));
    }

    #[test]
    fn rejects_vex_register_above_15() {
        use FormId::*;
        let c = ch(
            VaddpsYYY,
            Prefix::Vex3,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        for args in [
            a3(y(16), y(2), y(3)),
            a3(y(1), y(16), y(3)),
            a3(y(1), y(2), y(31)),
        ] {
            assert!(rejected(&inst(VaddpsYYY, args, c)).contains("VEX-encodable"));
        }
    }

    #[test]
    fn rejects_illegal_displacements_and_missing_sib() {
        use FormId::*;
        let e = |d: Width, sib: bool, op: Option<Operand>| {
            let c = ch(Vmovdqu64Zm, Prefix::Evex, true, 2, sib, 0, d, false, 0);
            inst(Vmovdqu64Zm, a2(z(0), op), c)
        };
        // Off-grid and out-of-range disp8*N.
        rejected(&e(Width::B8, false, at(0, 65, 64)));
        rejected(&e(Width::B8, false, at(0, 128 * 64, 64)));
        rejected(&e(Width::B8, false, at(0, -129 * 64, 64)));
        // None only for zero, and not with RBP/R13.
        rejected(&e(Width::None, false, at(0, 64, 64)));
        rejected(&e(Width::None, false, at(5, 0, 64)));
        rejected(&e(Width::None, false, at(13, 0, 64)));
        // RIP and no-base need disp32.
        rejected(&e(Width::B8, false, mem(Base::Rip, None, 1, 0, 64)));
        rejected(&e(Width::None, false, mem(Base::Rip, None, 1, 0, 64)));
        rejected(&e(Width::B8, true, mem(Base::None, None, 1, 0, 64)));
        // RIP with a SIB byte.
        rejected(&e(Width::B32, true, mem(Base::Rip, None, 1, 0, 64)));
        // Missing SIB: index, RSP/R12 base, no base.
        rejected(&e(Width::None, false, mem(Base::Gpr(0), Some(1), 1, 0, 64)));
        rejected(&e(Width::None, false, at(4, 0, 64)));
        rejected(&e(Width::None, false, at(12, 0, 64)));
        rejected(&e(Width::B32, false, mem(Base::None, None, 1, 0, 64)));
        // Dead-index scale with a real index, or without a SIB.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            true,
            1,
            Width::None,
            false,
            0,
        );
        rejected(&inst(
            Vmovdqu64Zm,
            a2(z(0), mem(Base::Gpr(0), Some(1), 2, 0, 64)),
            c,
        ));
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            1,
            Width::None,
            false,
            0,
        );
        rejected(&inst(Vmovdqu64Zm, a2(z(0), at(0, 0, 64)), c));
        // VEX disp8 is not scaled.
        let c = ch(
            VmulssXXm,
            Prefix::Vex3,
            false,
            0,
            false,
            0,
            Width::B8,
            false,
            0,
        );
        rejected(&inst(VmulssXXm, a3(x(1), x(2), at(0, 128, 4)), c));
        assert_eq!(
            enc(&inst(
                VmulssXXm,
                a3(x(1), x(2), at(0, -128, 4)),
                ch(
                    VmulssXXm,
                    Prefix::Vex3,
                    false,
                    0,
                    false,
                    0,
                    Width::B8,
                    false,
                    0
                )
            )),
            hex("c4e16a594880")
        );
        // Displacement or SIB with a register-direct operand.
        let c = ch(
            VpanddZZZ,
            Prefix::Evex,
            false,
            2,
            false,
            0,
            Width::B8,
            false,
            0,
        );
        rejected(&inst(VpanddZZZ, a3(z(1), z(2), z(3)), c));
        let c = ch(
            VpanddZZZ,
            Prefix::Evex,
            false,
            2,
            true,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(VpanddZZZ, a3(z(1), z(2), z(3)), c));
    }

    #[test]
    fn rejects_consumed_or_reserved_ignored_ext() {
        use FormId::*;
        let rr = |ign| {
            inst(
                VaddpsYYY,
                a3(y(1), y(2), y(3)),
                ch(
                    VaddpsYYY,
                    Prefix::Vex3,
                    false,
                    1,
                    false,
                    0,
                    Width::None,
                    false,
                    ign,
                ),
            )
        };
        rejected(&rr(R));
        rejected(&rr(B));
        rejected(&rr(R_HI));
        rejected(&rr(16));
        rejected(&rr(32));
        let ev = |ign| {
            inst(
                VpanddZZZ,
                a3(z(1), z(2), z(3)),
                ch(
                    VpanddZZZ,
                    Prefix::Evex,
                    false,
                    2,
                    false,
                    0,
                    Width::None,
                    false,
                    ign,
                ),
            )
        };
        // EVEX register-direct consumes R, X, B, R' and V'.
        for ign in [R, X, B, R_HI, 16] {
            rejected(&ev(ign));
        }
        // A SIB byte consumes X (also with no index) and a base consumes B.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            true,
            0,
            Width::None,
            false,
            X,
        );
        rejected(&inst(Vmovdqu64Zm, a2(z(0), at(2, 0, 64)), c));
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::None,
            false,
            B,
        );
        rejected(&inst(Vmovdqu64Zm, a2(z(0), at(2, 0, 64)), c));
        // Vzeroupper has no vector operands: R'/V' do not exist in VEX.
        let c = ch(
            Vzeroupper,
            Prefix::Vex3,
            false,
            0,
            false,
            0,
            Width::None,
            false,
            R_HI,
        );
        rejected(&inst(Vzeroupper, NO, c));
    }

    #[test]
    fn rejects_masking_zeroing_and_b_misuse() {
        use FormId::*;
        let row = table::row(VpanddZZZ);
        let mk = |mask, zero, b| {
            Choices::new(
                Prefix::Evex,
                &[],
                false,
                2,
                false,
                0,
                Width::None,
                Width::None,
                mask,
                zero,
                b,
                0,
            )
            .unwrap()
        };
        for c in [
            mk(Some(1), false, false),
            mk(Some(7), true, false),
            mk(Some(0), false, false),
        ] {
            rejected(&Inst::new(row, a3(z(1), z(2), z(3)), c).unwrap());
        }
        // register-direct b (SAE/ER).
        rejected(&Inst::new(row, a3(z(1), z(2), z(3)), mk(None, false, true)).unwrap());
        // b on a non-broadcast memory form.
        let c = ch(
            Vmovdqu64Zm,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::None,
            true,
            0,
        );
        rejected(&inst(Vmovdqu64Zm, a2(z(0), at(0, 0, 64)), c));
        // broadcast row needs b.
        let c = ch(
            VpmultishiftqbZZmb,
            Prefix::Evex,
            true,
            2,
            false,
            0,
            Width::None,
            false,
            0,
        );
        rejected(&inst(VpmultishiftqbZZmb, a3(z(0), z(1), at(0, 0, 8)), c));
        // Masking on a broadcast row is rejected as well.
        let c = Choices::new(
            Prefix::Evex,
            &[],
            true,
            2,
            false,
            0,
            Width::None,
            Width::None,
            Some(2),
            true,
            true,
            0,
        )
        .unwrap();
        rejected(&inst_raw(
            VpmultishiftqbZZmb,
            a3(z(0), z(1), at(0, 0, 8)),
            c,
        ));
    }

    fn inst_raw(id: FormId, args: [Option<Operand>; 4], c: Choices) -> Inst {
        inst(id, args, c)
    }

    #[test]
    fn rejects_legacy_bytes_and_rex() {
        use FormId::*;
        let c = Choices::new(
            Prefix::Vex3,
            &[0x66],
            false,
            1,
            false,
            0,
            Width::None,
            Width::None,
            None,
            false,
            false,
            0,
        )
        .unwrap();
        rejected(&inst(VaddpsYYY, a3(y(1), y(2), y(3)), c));
        let c = Choices::new(
            Prefix::Legacy,
            &[0xf3],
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
        )
        .unwrap();
        rejected(&inst(Ret, NO, c));
        let c = Choices::new(
            Prefix::Rex,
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
        )
        .unwrap();
        rejected(&inst(Ret, NO, c));
        // Stray fields on RET.
        for c in [
            ch(
                Ret,
                Prefix::Legacy,
                true,
                0,
                false,
                0,
                Width::None,
                false,
                0,
            ),
            ch(
                Ret,
                Prefix::Legacy,
                false,
                1,
                false,
                0,
                Width::None,
                false,
                0,
            ),
            ch(
                Ret,
                Prefix::Legacy,
                false,
                0,
                true,
                0,
                Width::None,
                false,
                0,
            ),
            ch(
                Ret,
                Prefix::Legacy,
                false,
                0,
                false,
                0,
                Width::None,
                false,
                R,
            ),
        ] {
            rejected(&inst(Ret, NO, c));
        }
    }

    #[test]
    fn immediates_are_checked_by_construction_and_emitted_at_width() {
        use FormId::*;
        let row = table::row(Vextractf128XYi);
        let c = ch(
            Vextractf128XYi,
            Prefix::Vex3,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert!(Inst::new(row, a3(x(1), y(2), imm(256)), c).is_err());
        // A choice carrying the wrong immediate width cannot become an Inst.
        let c = Choices::new(
            Prefix::Vex3,
            &[],
            false,
            1,
            false,
            0,
            Width::None,
            Width::B32,
            None,
            false,
            false,
            0,
        )
        .unwrap();
        assert!(Inst::new(row, a3(x(1), y(2), imm(1)), c).is_err());
        let c = ch(
            Vextractf128XYi,
            Prefix::Vex3,
            false,
            1,
            false,
            0,
            Width::None,
            false,
            0,
        );
        assert_eq!(
            enc(&inst(Vextractf128XYi, a3(x(1), y(2), imm(0xa5)), c)),
            hex("c4e37d19d1a5")
        );
    }

    #[test]
    fn gpr_operands_do_not_reach_a_rows() {
        // Sanity: the A forms take no GPR operand, so the Inst gate keeps them out.
        let row = table::row(FormId::VaddpsYYY);
        let g = Some(Operand::Reg(Reg::Gpr(1, GprWidth::W64)));
        let c = Choices::canonical(Prefix::Vex3);
        assert!(Inst::new(row, a3(g, y(2), y(3)), c).is_err());
    }

    // ---- R rows. ----

    fn q(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Gpr(i, GprWidth::W64)))
    }
    fn d(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Gpr(i, GprWidth::W32)))
    }
    fn rel(v: i32) -> Option<Operand> {
        Some(Operand::Rel(v))
    }

    /// Legacy-family choices: `legacy` bytes, `prefix`, `W`, SIB/disp, ignored bits.
    fn lch(
        id: FormId,
        prefix: Prefix,
        legacy: &[u8],
        w: bool,
        sib: bool,
        disp: Width,
        ign: u8,
    ) -> Choices {
        Choices::new(
            prefix,
            legacy,
            w,
            0,
            sib,
            0,
            disp,
            table::row(id).imm(),
            None,
            false,
            false,
            ign,
        )
        .unwrap()
    }

    fn plain(id: FormId, prefix: Prefix, w: bool) -> Choices {
        lch(id, prefix, &[], w, false, Width::None, 0)
    }

    #[test]
    fn r_rows_encode_their_witness_bytes() {
        use FormId::*;
        let nop_mem = mem(Base::Gpr(0), Some(0), 1, 0, 0);
        let cases: Vec<(Inst, &str)> = vec![
            (
                inst(
                    MovRm64R64,
                    a2(q(0), q(6)),
                    plain(MovRm64R64, Prefix::Rex, true),
                ),
                "4889f0",
            ),
            (
                inst(
                    XorRm32R32,
                    a2(d(9), d(9)),
                    plain(XorRm32R32, Prefix::Rex, false),
                ),
                "4531c9",
            ),
            (
                inst(
                    XorRm32R32,
                    a2(d(1), d(1)),
                    plain(XorRm32R32, Prefix::Legacy, false),
                ),
                "31c9",
            ),
            (
                inst(
                    ShrRm64I8,
                    a2(q(0), imm(7)),
                    plain(ShrRm64I8, Prefix::Rex, true),
                ),
                "48c1e807",
            ),
            (
                inst(
                    ShlRm64I8,
                    a2(q(0), imm(6)),
                    plain(ShlRm64I8, Prefix::Rex, true),
                ),
                "48c1e006",
            ),
            (
                inst(
                    CmpRm64I32,
                    a2(q(6), imm(0x100)),
                    plain(CmpRm64I32, Prefix::Rex, true),
                ),
                "4881fe00010000",
            ),
            (
                inst(
                    AddRm64I32,
                    a2(q(6), imm(0x400)),
                    plain(AddRm64I32, Prefix::Rex, true),
                ),
                "4881c600040000",
            ),
            (
                inst(
                    AddRm64I8,
                    a2(q(0), imm(0xff)),
                    plain(AddRm64I8, Prefix::Rex, true),
                ),
                "4883c0ff",
            ),
            (
                inst(
                    CmpRm64R64,
                    a2(q(1), q(2)),
                    plain(CmpRm64R64, Prefix::Rex, true),
                ),
                "4839d1",
            ),
            (
                inst(
                    JbRel32,
                    a2(rel(0x3e7), None),
                    plain(JbRel32, Prefix::Legacy, false),
                ),
                "0f82e7030000",
            ),
            (
                inst(
                    JaeRel32,
                    a2(rel(0x15e), None),
                    plain(JaeRel32, Prefix::Legacy, false),
                ),
                "0f835e010000",
            ),
            (
                inst(
                    JmpRel8,
                    a2(rel(-22), None),
                    plain(JmpRel8, Prefix::Legacy, false),
                ),
                "ebea",
            ),
            (
                inst(
                    CallRel32,
                    a2(rel(16), None),
                    plain(CallRel32, Prefix::Legacy, false),
                ),
                "e810000000",
            ),
            (
                inst(
                    CallRel32,
                    a2(rel(-16), None),
                    plain(CallRel32, Prefix::Legacy, false),
                ),
                "e8f0ffffff",
            ),
            (
                inst(
                    LeaR64M,
                    a2(q(6), mem(Base::Gpr(2), None, 1, 0x3c0, 0)),
                    lch(LeaR64M, Prefix::Rex, &[], true, false, Width::B32, 0),
                ),
                "488db2c0030000",
            ),
            (
                inst(
                    NopRm16,
                    a2(nop_mem, None),
                    lch(
                        NopRm16,
                        Prefix::Legacy,
                        &[0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2e],
                        false,
                        true,
                        Width::B32,
                        0,
                    ),
                ),
                "6666666666662e0f1f840000000000",
            ),
            (
                inst(
                    NopRm16,
                    a2(at(0, 0, 0), None),
                    lch(
                        NopRm16,
                        Prefix::Legacy,
                        &[0x2e, 0x66],
                        false,
                        false,
                        Width::None,
                        0,
                    ),
                ),
                "2e660f1f00",
            ),
        ];
        for (i, want) in cases {
            assert_eq!(enc(&i), hex(want), "{want}");
        }
    }

    #[test]
    fn rex_choices_are_reproduced_exactly() {
        use FormId::*;
        // Bare 40 and ignored X on a register-direct operand.
        let i = inst(
            XorRm32R32,
            a2(d(1), d(1)),
            plain(XorRm32R32, Prefix::Rex, false),
        );
        assert_eq!(enc(&i), hex("4031c9"));
        let c = lch(XorRm32R32, Prefix::Rex, &[], false, false, Width::None, X);
        assert_eq!(enc(&inst(XorRm32R32, a2(d(1), d(1)), c)), hex("4231c9"));
        // R is ignored for a /digit row.
        let c = lch(ShrRm64I8, Prefix::Rex, &[], true, false, Width::None, R);
        assert_eq!(enc(&inst(ShrRm64I8, a2(q(0), imm(7)), c)), hex("4cc1e807"));
        // W on a W-ignored row, and every ignored bit on a ModRM-less row.
        let c = lch(
            JmpRel8,
            Prefix::Rex,
            &[],
            true,
            false,
            Width::None,
            R | X | B,
        );
        assert_eq!(enc(&inst(JmpRel8, a2(rel(0), None), c)), hex("4feb00"));
        let c = plain(CallRel32, Prefix::Rex, true);
        assert_eq!(
            enc(&inst(CallRel32, a2(rel(0), None), c)),
            hex("48e800000000")
        );
    }

    #[test]
    fn rejects_r_row_choices_the_architecture_does_not_admit() {
        use FormId::*;
        let mv = |c: Choices| inst(MovRm64R64, a2(q(0), q(6)), c);
        // Legacy bytes not admitted for the row (any prefix on mov/call).
        for b in [0x66u8, 0xf3, 0x2e, 0x67, 0xf0] {
            let c = lch(MovRm64R64, Prefix::Rex, &[b], true, false, Width::None, 0);
            rejected(&mv(c));
        }
        let c = lch(
            CallRel32,
            Prefix::Legacy,
            &[0x66],
            false,
            false,
            Width::None,
            0,
        );
        rejected(&inst(CallRel32, a2(rel(0), None), c));
        // The pp row needs its prefix; other bytes are not admitted.
        let sets: [&[u8]; 5] = [&[], &[0x2e], &[0x66, 0x67], &[0x66, 0xf0], &[0x66, 0x3e]];
        for legacy in sets {
            let c = lch(
                NopRm16,
                Prefix::Legacy,
                legacy,
                false,
                false,
                Width::None,
                0,
            );
            rejected(&inst(NopRm16, a2(at(0, 0, 0), None), c));
        }
        // REX.W: required by a Fixed(1) row, forbidden by a Fixed(0) row, and
        // it cannot ride on a non-REX prefix kind.
        rejected(&mv(plain(MovRm64R64, Prefix::Rex, false)));
        rejected(&mv(plain(MovRm64R64, Prefix::Legacy, true)));
        rejected(&mv(plain(MovRm64R64, Prefix::Legacy, false)));
        rejected(&inst(
            XorRm32R32,
            a2(d(1), d(1)),
            plain(XorRm32R32, Prefix::Rex, true),
        ));
        // A register above 7 needs a REX prefix.
        rejected(&inst(
            XorRm32R32,
            a2(d(9), d(9)),
            plain(XorRm32R32, Prefix::Legacy, false),
        ));
        // Ignored bits may not name a consumed field, nor ride without REX.
        let c = lch(XorRm32R32, Prefix::Rex, &[], false, false, Width::None, R);
        rejected(&inst(XorRm32R32, a2(d(1), d(1)), c));
        let c = lch(JmpRel8, Prefix::Legacy, &[], false, false, Width::None, B);
        rejected(&inst(JmpRel8, a2(rel(0), None), c));
        // Stray SIB/displacement on a register-direct or ModRM-less row.
        let c = lch(MovRm64R64, Prefix::Rex, &[], true, false, Width::B8, 0);
        rejected(&mv(c));
        let c = lch(JbRel32, Prefix::Legacy, &[], false, true, Width::None, 0);
        rejected(&inst(JbRel32, a2(rel(0), None), c));
        // Fifteen bytes is the limit.
        let c = lch(
            NopRm16,
            Prefix::Legacy,
            &[0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2e],
            false,
            true,
            Width::B32,
            0,
        );
        let e = one(&inst(
            NopRm16,
            a2(mem(Base::Gpr(0), Some(0), 1, 0, 0), None),
            c,
        ))
        .expect_err("16 bytes");
        assert!(
            e.reason.contains("15") || e.reason.contains("exceed"),
            "{}",
            e.reason
        );
    }

    #[test]
    fn the_fixture_function_re_encodes_identically_instruction_by_instruction() {
        let obj: &[u8] = include_bytes!("../tests/fixtures/qt53.o");
        let f = &obj[144..144 + 1037];
        let mut pc = 0usize;
        let mut count = 0;
        while pc < f.len() {
            let (i, n) = crate::decode::one(&f[pc..]).unwrap_or_else(|e| panic!("pc {pc}: {e}"));
            let got = one(&i).unwrap_or_else(|e| panic!("pc {pc}: {e}"));
            assert_eq!(got.as_bytes(), &f[pc..pc + usize::from(n)], "pc {pc}");
            pc += usize::from(n);
            count += 1;
        }
        assert_eq!((pc, count), (1037, 166));
    }
}
