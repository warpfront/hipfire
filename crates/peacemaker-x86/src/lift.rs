// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Checked lift of a straight-line A-form function out of an ELF64 `ET_REL`
//! object (design §4 "Two different object proofs", R8).
//!
//! [`checked`] decodes every byte of each selected extent, attaches every
//! relocation to the disp32 field of exactly one RIP-relative operand, proves
//! the extent is one straight line ending in its only `ret`, and proves that
//! re-encoding reproduces the input object byte for byte. Branches, calls and
//! anchors belong to the R track.

use sha2::{Digest, Sha256};

use crate::{
    decode, elf, encode, table, Base, Edge, EdgeKind, Error, Fixup, FormId, Function, Inst, Lifted,
    LiftedInst, Operand, RelocKind, Result, Selector, Stage,
};

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn has_rip(inst: &Inst) -> bool {
    inst.args()
        .iter()
        .any(|a| matches!(a, Some(Operand::Mem(m)) if m.base() == Base::Rip))
}

/// Lifts the function named by `sel` and proves the lift against the input.
pub fn checked(file: &[u8], sel: Selector<'_>) -> Result<Lifted> {
    let image = elf::extract(file, sel)?;
    let fixups: &[Fixup] = image.fixups();
    let mut used = vec![false; fixups.len()];
    let mut functions = Vec::with_capacity(image.holes().len());
    let mut edges = Vec::new();
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(image.holes().len());

    for (fi, hole) in image.holes().iter().enumerate() {
        let section = hole.section();
        let bytes = hole.bytes();
        let mut insts: Vec<LiftedInst> = Vec::new();
        let mut re = Vec::with_capacity(bytes.len());
        let mut off = 0usize;
        while off < bytes.len() {
            let pc = hole.start() + off as u64;
            let (inst, len) = decode::one(&bytes[off..])
                .map_err(|e| Error::new(e.stage, section, pc, e.reason))?;
            let len_us = usize::from(len);
            if len_us > bytes.len() - off {
                return Err(Error::new(
                    Stage::Decode,
                    section,
                    pc,
                    "instruction runs past the extent",
                ));
            }
            let next_pc = pc + u64::from(len);
            let orig = &bytes[off..off + len_us];

            // Fixups touching this instruction.
            let mut touching = fixups.iter().enumerate().filter(|(_, f)| {
                f.section() == section
                    && f.offset() < next_pc
                    && f.offset() + u64::from(f.kind().width()) > pc
            });
            let fixup = if has_rip(&inst) {
                let imm = u64::from(table::row(inst.id()).imm().bytes());
                let field = next_pc - imm - 4;
                let Some((x, f)) = touching.next() else {
                    return Err(Error::new(
                        Stage::Elf,
                        section,
                        pc,
                        "RIP-relative operand has no fixup",
                    ));
                };
                if touching.next().is_some() {
                    return Err(Error::new(
                        Stage::Elf,
                        section,
                        pc,
                        "more than one fixup in a RIP-relative instruction",
                    ));
                }
                if f.kind() != RelocKind::Pc32 || f.offset() != field {
                    return Err(Error::new(
                        Stage::Elf,
                        section,
                        pc,
                        format!(
                            "fixup ({:?} at {:#x}) is not the PC32 disp32 field at {field:#x}",
                            f.kind(),
                            f.offset()
                        ),
                    ));
                }
                used[x] = true;
                Some(x)
            } else {
                if let Some((_, f)) = touching.next() {
                    return Err(Error::new(
                        Stage::Elf,
                        section,
                        pc,
                        format!(
                            "fixup at {:#x} inside an instruction without a RIP operand",
                            f.offset()
                        ),
                    ));
                }
                None
            };

            let is_ret = inst.id() == FormId::Ret;
            let enc = encode::one(&inst).map_err(|e| Error::new(e.stage, section, pc, e.reason))?;
            if enc.as_bytes() != orig {
                return Err(Error::new(
                    Stage::Encode,
                    section,
                    pc,
                    format!(
                        "{:?} re-encodes to {:02x?}, input is {:02x?}",
                        inst.id(),
                        enc.as_bytes(),
                        orig
                    ),
                ));
            }
            re.extend_from_slice(enc.as_bytes());
            let last = off + len_us == bytes.len();
            if is_ret && !last {
                return Err(Error::new(
                    Stage::Cfg,
                    section,
                    pc,
                    "ret before the end of the extent",
                ));
            }
            if last && !is_ret {
                return Err(Error::new(
                    Stage::Cfg,
                    section,
                    pc,
                    "extent does not end in ret (falls off the end)",
                ));
            }
            edges.push(if is_ret {
                Edge::new(fi, pc, None, EdgeKind::Return)
            } else {
                Edge::new(fi, pc, Some(next_pc), EdgeKind::Fallthrough)
            });
            insts.push(
                LiftedInst::new(pc, len, inst, fixup)
                    .map_err(|e| Error::new(e.stage, section, pc, e.reason))?,
            );
            off += len_us;
        }
        if insts.is_empty() {
            return Err(Error::new(
                Stage::Cfg,
                section,
                hole.start(),
                "empty extent",
            ));
        }
        functions.push(Function::new(
            hole.symbol(),
            section,
            hole.start(),
            hole.size(),
            insts,
            sha256(bytes),
        )?);
        encoded.push(re);
    }

    if let Some(x) = used.iter().position(|u| !u) {
        let f = &fixups[x];
        return Err(Error::new(
            Stage::Elf,
            f.section(),
            f.offset(),
            "fixup does not belong to any instruction",
        ));
    }

    let reps: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let spliced = image.splice(&reps)?;
    if spliced != file {
        let at = spliced
            .iter()
            .zip(file)
            .position(|(a, b)| a != b)
            .unwrap_or(spliced.len().min(file.len()));
        let hole = image
            .holes()
            .iter()
            .find(|h| (h.file_offset()..h.file_offset() + h.size()).contains(&(at as u64)));
        let (section, pc) = hole.map_or((0, 0), |h| {
            (h.section(), h.start() + (at as u64 - h.file_offset()))
        });
        return Err(Error::new(
            Stage::Encode,
            section,
            pc,
            format!("re-encoded object differs from input at file offset {at:#x}"),
        ));
    }

    Lifted::new(
        functions,
        edges,
        fixups.to_vec(),
        image.data().to_vec(),
        sha256(file),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{verify_leaf, Abi};
    use crate::{Mem, Reg};
    use object::write::{Object, Relocation, Symbol, SymbolSection};
    use object::{
        elf as oelf, Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind,
        SymbolFlags, SymbolKind, SymbolScope,
    };

    const SYM: &str = "pm_qt53_k640_cached_v1";

    fn x(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::X(i)))
    }
    fn rip(bytes: u8) -> Option<Operand> {
        Some(Operand::Mem(
            Mem::new(Base::Rip, None, 1, 0, bytes).unwrap(),
        ))
    }
    fn enc(id: FormId, a: [Option<Operand>; 4]) -> Vec<u8> {
        let i = table::canonical(id, a).unwrap();
        encode::one(&i).unwrap().as_bytes().to_vec()
    }
    fn zmm0_zero() -> Vec<u8> {
        let z = Some(Operand::Reg(Reg::Z(0)));
        enc(FormId::VpxordZZZ, [z, z, z, None])
    }
    fn ret() -> Vec<u8> {
        enc(FormId::Ret, [None; 4])
    }

    /// ELF with `code` as `.text` (symbol size `size` or whole), a 64-byte
    /// `.rodata` constant with a local symbol, and PC32 relocs at `relocs`
    /// (field offset, addend) against that symbol.
    fn object(code: &[u8], size: Option<u64>, relocs: &[(u64, i64)]) -> Vec<u8> {
        let mut o = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text = o.add_section(vec![], b".text.f".to_vec(), SectionKind::Text);
        o.append_section_data(text, code, 16);
        o.add_symbol(Symbol {
            name: SYM.as_bytes().to_vec(),
            value: 0,
            size: size.unwrap_or(code.len() as u64),
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Section(text),
            flags: SymbolFlags::None,
        });
        let ro = o.add_section(vec![], b".rodata.c".to_vec(), SectionKind::ReadOnlyData);
        let data: Vec<u8> = (0..64u8).collect();
        o.append_section_data(ro, &data, 64);
        let c = o.add_symbol(Symbol {
            name: b"CONST".to_vec(),
            value: 0,
            size: 64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro),
            flags: SymbolFlags::None,
        });
        for &(offset, addend) in relocs {
            o.add_relocation(
                text,
                Relocation {
                    offset,
                    symbol: c,
                    addend,
                    flags: RelocationFlags::Elf {
                        r_type: oelf::R_X86_64_PC32,
                    },
                },
            )
            .unwrap();
        }
        o.write().unwrap()
    }

    fn mulss() -> Vec<u8> {
        enc(FormId::VmulssXXm, [x(0), x(0), rip(4), None])
    }

    /// vpxord zmm0; vmulss xmm0,xmm0,[rip+c+8]; vzeroupper; ret.
    fn leaf() -> (Vec<u8>, Vec<u8>) {
        let mut code = zmm0_zero();
        let at = code.len();
        let m = mulss();
        let field = (at + m.len() - 4) as u64;
        code.extend(m);
        code.extend(enc(FormId::Vzeroupper, [None; 4]));
        code.extend(ret());
        (object(&code, None, &[(field, -4 + 8)]), code)
    }

    #[test]
    fn lifts_a_straight_line_leaf() {
        let (file, code) = leaf();
        let l = checked(&file, Selector::Symbol(SYM)).unwrap();
        assert_eq!(l.functions().len(), 1);
        let f = &l.functions()[0];
        assert_eq!(f.symbol(), SYM);
        assert_eq!(f.size(), code.len() as u64);
        let ids: Vec<_> = f.insts().iter().map(|i| i.inst().id()).collect();
        assert_eq!(
            ids,
            [
                FormId::VpxordZZZ,
                FormId::VmulssXXm,
                FormId::Vzeroupper,
                FormId::Ret
            ]
        );
        let mut pc = 0;
        for i in f.insts() {
            assert_eq!(i.pc(), pc);
            pc += u64::from(i.len());
        }
        assert_eq!(pc, code.len() as u64);
        let fx: Vec<_> = f.insts().iter().map(|i| i.fixup()).collect();
        assert_eq!(fx, [None, Some(0), None, None]);
        assert_eq!(l.fixups().len(), 1);
        assert_eq!(l.fixups()[0].kind(), RelocKind::Pc32);
        assert_eq!(l.data().len(), 1);
        assert_eq!(l.data()[0].bytes(), (0..64u8).collect::<Vec<_>>());
        assert_eq!(l.rip_target(0, 1).unwrap(), (0, 8));
        let e: Vec<_> = l
            .edges()
            .iter()
            .map(|e| (e.from(), e.to(), e.kind()))
            .collect();
        let p: Vec<u64> = f.insts().iter().map(|i| i.pc()).collect();
        assert_eq!(
            e,
            [
                (p[0], Some(p[1]), EdgeKind::Fallthrough),
                (p[1], Some(p[2]), EdgeKind::Fallthrough),
                (p[2], Some(p[3]), EdgeKind::Fallthrough),
                (p[3], None, EdgeKind::Return),
            ]
        );
        assert_eq!(f.sha256(), &sha256(&code));
        assert_eq!(l.sha256(), &sha256(&file));
        verify_leaf(&l, Abi::qt53_k640()).unwrap();
    }

    fn fails(file: &[u8], stage: Stage, pc: u64) -> Error {
        let e = checked(file, Selector::Symbol(SYM)).unwrap_err();
        assert_eq!((e.stage, e.pc), (stage, pc), "{e}");
        e
    }

    #[test]
    fn truncated_last_instruction_is_a_decode_error() {
        let mut code = zmm0_zero();
        let at = code.len() as u64;
        code.extend(mulss());
        let e = fails(
            &object(&code, Some(code.len() as u64 - 2), &[]),
            Stage::Decode,
            at,
        );
        assert_eq!(e.section, 1);
    }

    #[test]
    fn undecodable_bytes_are_a_decode_error() {
        let mut code = zmm0_zero();
        let at = code.len() as u64;
        code.extend([0x06, 0xc3]);
        fails(&object(&code, None, &[]), Stage::Decode, at);
    }

    #[test]
    fn missing_ret_falls_off() {
        let code = zmm0_zero();
        fails(&object(&code, None, &[]), Stage::Cfg, 0);
    }

    #[test]
    fn ret_before_the_end_is_rejected() {
        let mut code = ret();
        code.extend(ret());
        fails(&object(&code, None, &[]), Stage::Cfg, 0);
    }

    #[test]
    fn rip_operand_needs_a_fixup() {
        let mut code = mulss();
        code.extend(ret());
        fails(&object(&code, None, &[]), Stage::Elf, 0);
    }

    #[test]
    fn fixup_off_by_one_is_rejected() {
        let mut code = mulss();
        let field = code.len() as u64 - 4;
        code.extend(ret());
        let ok = object(&code, None, &[(field, -4)]);
        checked(&ok, Selector::Symbol(SYM)).unwrap();
        for bad in [field - 1, field + 1] {
            fails(&object(&code, None, &[(bad, -4)]), Stage::Elf, 0);
        }
    }

    #[test]
    fn fixup_on_a_non_rip_instruction_is_rejected() {
        let mut code = zmm0_zero();
        code.extend(ret());
        fails(&object(&code, None, &[(2, -4)]), Stage::Elf, 0);
    }

    #[test]
    fn non_canonical_but_legal_encodings_lift_identically() {
        // vaddss xmm0,xmm1,xmm2 as VEX3 instead of VEX2; vmovdqu64 zmm1,[rsi+0]
        // with a disp32 instead of no displacement.
        let vex3 = [0xc4, 0xe1, 0x72, 0x58, 0xc2];
        let evex = [0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x8e, 0, 0, 0, 0];
        let canon = enc(FormId::VaddssXXX, [x(0), x(1), x(2), None]);
        assert_ne!(canon, vex3);
        let mut code = vex3.to_vec();
        code.extend(evex);
        code.extend(ret());
        let l = checked(&object(&code, None, &[]), Selector::Symbol(SYM)).unwrap();
        let ids: Vec<_> = l.functions()[0]
            .insts()
            .iter()
            .map(|i| (i.pc(), i.len()))
            .collect();
        assert_eq!(ids, [(0, 5), (5, 10), (15, 1)]);
    }

    #[test]
    fn the_rustc_fixture_fails_at_its_first_non_a_instruction() {
        let file = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qt53.o"
        ))
        .unwrap();
        let sym = "_RNvNtCs7pmmUuFTLJr_14pm_cpu_fixture7x86_51224mq4g128v2_row_dot_cached";
        let e = checked(&file, Selector::Symbol(sym)).unwrap_err();
        assert_eq!((e.stage, e.pc), (Stage::Decode, 0), "{e}");
    }
}
