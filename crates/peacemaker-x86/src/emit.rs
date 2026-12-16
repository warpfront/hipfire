// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline object and archive writer for the authored leaf (design §4 "Two
//! different object proofs", A and R8).
//!
//! [`object`] turns a [`qt53::Recipe`] into a deterministic ELF64 x86-64
//! `ET_REL` file with `object::write`: one executable read-only text section
//! holding the encoded instructions, one read-only constant section, local
//! `STT_OBJECT` symbols for the constants, one global hidden `STT_FUNC`, one
//! `R_X86_64_PC32` per RIP-relative operand and an empty non-executable
//! `.note.GNU-stack`. It performs no verification; [`qt53_object`] re-lifts its
//! own output before handing the bytes out. [`qt53_archive`] wraps that object
//! in a GNU `ar` archive written byte by byte: no process is ever spawned.

use object::write::{Object, Relocation, Symbol, SymbolSection};
use object::{
    elf, Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags,
    SymbolKind, SymbolScope,
};

use crate::qt53;
use crate::{effects, encode, lift, table, Error, Result, Selector, Stage};

/// Archive member written by [`qt53_archive`].
const MEMBER: &str = "qt53.o";
/// Name of the constants section.
const RODATA: &str = ".rodata.pm_qt53";
/// Alignment of the code section.
const TEXT_ALIGN: u64 = 16;

fn elf_err(reason: impl Into<String>) -> Error {
    Error::new(Stage::Elf, 0, 0, reason)
}

/// `n` rounded up to a multiple of `align` (a power of two), or `None` on
/// overflow.
fn align_up(n: u64, align: u64) -> Option<u64> {
    n.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// Constants laid out in recipe order, each at its own alignment.
struct Rodata {
    bytes: Vec<u8>,
    offsets: Vec<u64>,
    align: u64,
}

fn layout_constants(recipe: &qt53::Recipe) -> Result<Rodata> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut offsets = Vec::with_capacity(recipe.constants().len());
    let mut align = 1u64;
    for c in recipe.constants() {
        let off = align_up(bytes.len() as u64, c.align())
            .ok_or_else(|| elf_err(format!("constant {:?}: offset overflow", c.name())))?;
        let end = usize::try_from(off)
            .ok()
            .and_then(|o| o.checked_add(c.bytes().len()))
            .ok_or_else(|| elf_err(format!("constant {:?}: size overflow", c.name())))?;
        bytes.resize(end - c.bytes().len(), 0);
        bytes.extend_from_slice(c.bytes());
        offsets.push(off);
        align = align.max(c.align());
    }
    Ok(Rodata {
        bytes,
        offsets,
        align,
    })
}

/// Writes the ELF64 `ET_REL` object for `recipe`. Unchecked: the result is only
/// as good as the recipe; [`qt53_object`] is the verified path.
pub fn object(recipe: &qt53::Recipe) -> Result<Vec<u8>> {
    // Encode every instruction and remember where each starts.
    let mut code: Vec<u8> = Vec::new();
    let mut starts: Vec<(u64, u8)> = Vec::with_capacity(recipe.insts().len());
    for (i, inst) in recipe.insts().iter().enumerate() {
        let enc = encode::one(inst).map_err(|e| {
            Error::new(
                Stage::Encode,
                0,
                code.len() as u64,
                format!("inst {i}: {}", e.reason),
            )
        })?;
        starts.push((code.len() as u64, enc.as_bytes().len() as u8));
        code.extend_from_slice(enc.as_bytes());
    }
    let rodata = layout_constants(recipe)?;

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);

    let text = obj.add_section(
        vec![],
        format!(".text.{}", recipe.symbol()).into_bytes(),
        SectionKind::Text,
    );
    obj.append_section_data(text, &code, TEXT_ALIGN);
    obj.add_symbol(Symbol {
        name: recipe.symbol().as_bytes().to_vec(),
        value: 0,
        size: code.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });

    let mut const_syms = Vec::with_capacity(recipe.constants().len());
    if !recipe.constants().is_empty() {
        let ro = obj.add_section(
            vec![],
            RODATA.as_bytes().to_vec(),
            SectionKind::ReadOnlyData,
        );
        let base = obj.append_section_data(ro, &rodata.bytes, rodata.align);
        for (c, off) in recipe.constants().iter().zip(&rodata.offsets) {
            const_syms.push(obj.add_symbol(Symbol {
                name: c.name().as_bytes().to_vec(),
                value: base + off,
                size: c.bytes().len() as u64,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Section(ro),
                flags: SymbolFlags::None,
            }));
        }
    }

    for (n, f) in recipe.fixups().iter().enumerate() {
        let inst = recipe
            .insts()
            .get(f.inst())
            .ok_or_else(|| elf_err(format!("fixup {n}: instruction {} out of range", f.inst())))?;
        let sym = *const_syms
            .get(f.constant())
            .ok_or_else(|| elf_err(format!("fixup {n}: constant {} out of range", f.constant())))?;
        let (start, len) = starts[f.inst()];
        let imm_bytes = u64::from(table::row(inst.id()).imm().bytes());
        let field = start
            .checked_add(u64::from(len))
            .and_then(|end| end.checked_sub(imm_bytes + 4))
            .filter(|field| *field >= start)
            .ok_or_else(|| elf_err(format!("fixup {n}: no disp32 field in instruction")))?;
        obj.add_relocation(
            text,
            Relocation {
                offset: field,
                symbol: sym,
                addend: -(4 + imm_bytes as i64),
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32,
                },
            },
        )
        .map_err(|e| elf_err(format!("fixup {n}: {e}")))?;
    }

    obj.add_section(vec![], b".note.GNU-stack".to_vec(), SectionKind::Other);

    obj.write()
        .map_err(|e| elf_err(format!("object write failed: {e}")))
}

/// Emits the `k640` leaf and proves it: the object is re-lifted with
/// `lift::checked`, its instructions and constants must equal the recipe
/// exactly, and the lifted stream must satisfy the leaf ABI.
pub fn qt53_object() -> Result<Vec<u8>> {
    let recipe = qt53::k640()?;
    let file = object(&recipe)?;
    let lifted = lift::checked(&file, Selector::Symbol(qt53::SYMBOL))?;

    let [func] = lifted.functions() else {
        return Err(elf_err(format!(
            "re-lift found {} functions, expected 1",
            lifted.functions().len()
        )));
    };
    if func.symbol() != recipe.symbol() || func.start() != 0 {
        return Err(elf_err(format!(
            "re-lift function {:?} at {:#x}, expected {:?} at 0",
            func.symbol(),
            func.start(),
            recipe.symbol()
        )));
    }
    let section = func.section();
    if func.insts().len() != recipe.insts().len() {
        return Err(Error::new(
            Stage::Encode,
            section,
            0,
            format!(
                "re-lift has {} instructions, recipe has {}",
                func.insts().len(),
                recipe.insts().len()
            ),
        ));
    }
    for (i, (got, want)) in func.insts().iter().zip(recipe.insts()).enumerate() {
        if got.inst() != want {
            return Err(Error::new(
                Stage::Encode,
                section,
                got.pc(),
                format!(
                    "instruction {i} differs after re-lift: got {:?}, recipe {:?}",
                    got.inst(),
                    want
                ),
            ));
        }
    }

    let want = layout_constants(&recipe)?;
    if recipe.fixups().is_empty() || recipe.constants().is_empty() {
        if !lifted.data().is_empty() {
            return Err(elf_err(
                "re-lift found constants the recipe does not reference",
            ));
        }
    } else {
        let [data] = lifted.data() else {
            return Err(elf_err(format!(
                "re-lift found {} constant sections, expected 1",
                lifted.data().len()
            )));
        };
        if data.name() != RODATA || data.align() != want.align {
            return Err(elf_err(format!(
                "constant section {:?} align {}, expected {RODATA:?} align {}",
                data.name(),
                data.align(),
                want.align
            )));
        }
        if data.bytes() != want.bytes.as_slice() {
            let at = data
                .bytes()
                .iter()
                .zip(&want.bytes)
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| data.bytes().len().min(want.bytes.len()));
            return Err(Error::new(
                Stage::Elf,
                data.section(),
                at as u64,
                format!("constant bytes differ from the recipe at offset {at}"),
            ));
        }
    }

    effects::verify_leaf(&lifted, effects::Abi::qt53_k640())?;
    Ok(file)
}

/// The checked object wrapped in the R8 GNU `ar` archive.
pub fn qt53_archive() -> Result<Vec<u8>> {
    gnu_ar(&qt53_object()?, qt53::SYMBOL, MEMBER)
}

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const AR_HEADER: usize = 60;

/// One 60-byte GNU `ar` member header: zero timestamp/uid/gid, decimal size.
fn ar_header(name: &str, mode: &str, size: usize) -> Result<[u8; AR_HEADER]> {
    let size = size.to_string();
    if name.len() > 16 || size.len() > 10 {
        return Err(elf_err(format!(
            "ar header: name {name:?} or size {size} does not fit its field"
        )));
    }
    let mut h = [b' '; AR_HEADER];
    let mut put = |at: usize, text: &str| h[at..at + text.len()].copy_from_slice(text.as_bytes());
    put(0, name);
    put(16, "0");
    put(28, "0");
    put(34, "0");
    put(40, mode);
    put(48, &size);
    h[58] = b'`';
    h[59] = b'\n';
    Ok(h)
}

/// GNU `ar` archive holding one `member` (`object`) and a symbol index with the
/// single global `symbol` pointing at that member's header. Layout per R8:
/// magic, `/` index header + payload (BE32 count 1, BE32 member header offset,
/// `symbol\0`), member header (`member/`, mode 100644) + payload; odd payloads
/// are followed by one LF outside the size field.
fn gnu_ar(object: &[u8], symbol: &str, member: &str) -> Result<Vec<u8>> {
    if member.is_empty() || member.contains('/') || member.len() > 15 {
        return Err(elf_err(format!("ar member name {member:?} is not valid")));
    }
    if symbol.is_empty() || symbol.contains('\0') {
        return Err(elf_err(format!("ar symbol name {symbol:?} is not valid")));
    }
    let overflow = || elf_err("ar layout overflow");

    let index_len = 4usize
        .checked_add(4)
        .and_then(|n| n.checked_add(symbol.len()))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(overflow)?;
    let index_pad = index_len % 2;
    let member_offset = AR_MAGIC
        .len()
        .checked_add(AR_HEADER)
        .and_then(|n| n.checked_add(index_len))
        .and_then(|n| n.checked_add(index_pad))
        .ok_or_else(overflow)?;
    let member_offset32 = u32::try_from(member_offset).map_err(|_| overflow())?;
    let object_pad = object.len() % 2;
    let total = member_offset
        .checked_add(AR_HEADER)
        .and_then(|n| n.checked_add(object.len()))
        .and_then(|n| n.checked_add(object_pad))
        .ok_or_else(overflow)?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(AR_MAGIC);
    out.extend_from_slice(&ar_header("/", "0", index_len)?);
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&member_offset32.to_be_bytes());
    out.extend_from_slice(symbol.as_bytes());
    out.push(0);
    out.extend(std::iter::repeat_n(b'\n', index_pad));
    debug_assert_eq!(out.len(), member_offset);
    out.extend_from_slice(&ar_header(&format!("{member}/"), "100644", object.len())?);
    out.extend_from_slice(object);
    out.extend(std::iter::repeat_n(b'\n', object_pad));
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::read::archive::{ArchiveFile, ArchiveKind};
    use object::read::elf::ElfFile64;
    use object::{
        Object as _, ObjectSection, ObjectSymbol, RelocationTarget, SectionFlags, SymbolIndex,
    };

    fn recipe() -> qt53::Recipe {
        qt53::k640().expect("k640")
    }

    fn sh_flags(f: SectionFlags) -> u64 {
        match f {
            SectionFlags::Elf { sh_flags } => sh_flags,
            other => panic!("not ELF flags: {other:?}"),
        }
    }

    fn expected_code(r: &qt53::Recipe) -> Vec<u8> {
        r.insts()
            .iter()
            .flat_map(|i| encode::one(i).expect("encode").as_bytes().to_vec())
            .collect()
    }

    #[test]
    fn object_is_deterministic() {
        let r = recipe();
        let a = object(&r).expect("object");
        let b = object(&r).expect("object");
        assert_eq!(a, b);
        assert_eq!(a, object(&recipe()).expect("object"));
    }

    #[test]
    fn elf_header() {
        let bytes = object(&recipe()).expect("object");
        let file = ElfFile64::<Endianness>::parse(&*bytes).expect("parse");
        assert_eq!(file.architecture(), Architecture::X86_64);
        assert!(file.is_64());
        assert!(file.is_little_endian());
        let e = file.endian();
        let h = file.elf_header();
        assert_eq!(h.e_type.get(e), elf::ET_REL);
        assert_eq!(h.e_machine.get(e), elf::EM_X86_64);
        assert_eq!(h.e_entry.get(e), 0);
        assert_eq!(h.e_phnum.get(e), 0);
    }

    #[test]
    fn code_section() {
        let r = recipe();
        let bytes = object(&r).expect("object");
        let file = object::File::parse(&*bytes).expect("parse");
        let name = format!(".text.{}", qt53::SYMBOL);
        let sec = file.section_by_name(&name).expect("code section");
        let flags = sh_flags(sec.flags());
        assert_eq!(
            flags,
            u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
            "alloc+exec only"
        );
        assert_eq!(sec.align(), 16);
        let code = expected_code(&r);
        assert_eq!(sec.data().expect("data"), &code[..]);
        assert_eq!(sec.size(), code.len() as u64);
    }

    #[test]
    fn constant_section() {
        let r = recipe();
        let bytes = object(&r).expect("object");
        let file = object::File::parse(&*bytes).expect("parse");
        let sec = file.section_by_name(RODATA).expect("rodata");
        assert_eq!(sh_flags(sec.flags()), u64::from(elf::SHF_ALLOC));
        assert_eq!(sec.align(), 64);
        // ctrl (64 bytes @ 0) then mask (4 bytes @ 64).
        let mut want = r.constants()[0].bytes().to_vec();
        want.extend_from_slice(r.constants()[1].bytes());
        assert_eq!(sec.data().expect("data"), &want[..]);
        assert_eq!(layout_constants(&r).expect("layout").bytes, want);
    }

    #[test]
    fn constants_are_padded_to_their_alignment() {
        use qt53::{Constant, Recipe, RecipeFixup};
        let base = recipe();
        let constants = vec![
            Constant::new("pm_qt53_mask", 4, vec![0x0f, 0, 0, 0]).expect("c"),
            Constant::new("pm_qt53_ctrl", 64, base.constants()[0].bytes().to_vec()).expect("c"),
        ];
        let r = Recipe::new(
            qt53::SYMBOL,
            base.insts().to_vec(),
            constants,
            vec![RecipeFixup::new(0, 1), RecipeFixup::new(1, 0)],
        )
        .expect("recipe");
        let lay = layout_constants(&r).expect("layout");
        assert_eq!(lay.offsets, vec![0, 64]);
        assert_eq!(lay.align, 64);
        assert_eq!(lay.bytes.len(), 128);
        assert!(lay.bytes[4..64].iter().all(|b| *b == 0));
        let bytes = object(&r).expect("object");
        let file = object::File::parse(&*bytes).expect("parse");
        let sec = file.section_by_name(RODATA).expect("rodata");
        assert_eq!(sec.data().expect("data"), &lay.bytes[..]);
        let ctrl = file
            .symbols()
            .find(|s| s.name() == Ok("pm_qt53_ctrl"))
            .expect("ctrl");
        assert_eq!(ctrl.address(), 64);
        assert_eq!(ctrl.size(), 64);
    }

    #[test]
    fn symbols() {
        let r = recipe();
        let bytes = object(&r).expect("object");
        let file = object::File::parse(&*bytes).expect("parse");
        let code_len = expected_code(&r).len() as u64;

        let mut funcs = 0;
        let mut objects = Vec::new();
        for s in file.symbols() {
            assert!(!s.is_undefined(), "undefined symbol {:?}", s.name());
            let SymbolFlags::Elf { st_info, st_other } = s.flags() else {
                panic!("not ELF symbol flags");
            };
            let (bind, ty) = (st_info >> 4, st_info & 0xf);
            match ty {
                elf::STT_FUNC => {
                    funcs += 1;
                    assert_eq!(s.name(), Ok(qt53::SYMBOL));
                    assert_eq!(bind, elf::STB_GLOBAL);
                    assert_eq!(st_other & 3, elf::STV_HIDDEN);
                    assert_eq!(s.address(), 0);
                    assert_eq!(s.size(), code_len);
                    let sec = file.section_by_index(s.section_index().expect("section"));
                    assert_eq!(
                        sec.expect("section").name(),
                        Ok(format!(".text.{}", qt53::SYMBOL).as_str())
                    );
                }
                elf::STT_OBJECT => {
                    assert_eq!(bind, elf::STB_LOCAL);
                    objects.push((
                        s.name().expect("name").to_string(),
                        s.address(),
                        s.size(),
                        s.section_index(),
                    ));
                }
                other => panic!("unexpected symbol {:?} type {other}", s.name()),
            }
        }
        assert_eq!(funcs, 1);
        objects.sort_by(|a, b| a.0.cmp(&b.0));
        let ro = file.section_by_name(RODATA).expect("rodata").index();
        assert_eq!(
            objects,
            vec![
                ("pm_qt53_ctrl".to_string(), 0, 64, Some(ro)),
                ("pm_qt53_mask".to_string(), 64, 4, Some(ro)),
            ]
        );
    }

    #[test]
    fn relocations() {
        let r = recipe();
        let bytes = object(&r).expect("object");
        let file = object::File::parse(&*bytes).expect("parse");
        let name = format!(".text.{}", qt53::SYMBOL);
        let text = file.section_by_name(&name).expect("code");

        // Instruction 0 is `vmovdqu64 zmm6, [rip]`, 1 is `vpbroadcastd zmm7, [rip]`,
        // both with no immediate: the disp32 field is the last four bytes.
        let len0 = encode::one(&r.insts()[0]).expect("enc").as_bytes().len() as u64;
        let len1 = encode::one(&r.insts()[1]).expect("enc").as_bytes().len() as u64;
        let relocs: Vec<_> = text.relocations().collect();
        assert_eq!(relocs.len(), 2);
        let want = [
            (len0 - 4, "pm_qt53_ctrl"),
            (len0 + len1 - 4, "pm_qt53_mask"),
        ];
        for ((off, rel), (want_off, want_sym)) in relocs.iter().zip(want) {
            assert_eq!(*off, want_off);
            assert_eq!(
                rel.flags(),
                RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32
                }
            );
            assert_eq!(rel.addend(), -4);
            let RelocationTarget::Symbol(SymbolIndex(i)) = rel.target() else {
                panic!("not a symbol target");
            };
            let sym = file.symbol_by_index(SymbolIndex(i)).expect("symbol");
            assert_eq!(sym.name(), Ok(want_sym));
        }
        // Nothing else is relocated.
        for sec in file.sections() {
            if sec.name() != Ok(name.as_str()) {
                assert_eq!(sec.relocations().count(), 0, "{:?}", sec.name());
            }
        }
    }

    #[test]
    fn note_gnu_stack() {
        let bytes = object(&recipe()).expect("object");
        let file = object::File::parse(&*bytes).expect("parse");
        let sec = file.section_by_name(".note.GNU-stack").expect("note");
        assert_eq!(sec.size(), 0);
        assert_eq!(sh_flags(sec.flags()) & u64::from(elf::SHF_EXECINSTR), 0);
        assert_eq!(sh_flags(sec.flags()), 0);
        // Only one such section, and no other executable section.
        let exec: Vec<_> = file
            .sections()
            .filter(|s| sh_flags(s.flags()) & u64::from(elf::SHF_EXECINSTR) != 0)
            .map(|s| s.index())
            .collect();
        assert_eq!(exec.len(), 1);
        for s in file.sections() {
            assert_eq!(sh_flags(s.flags()) & u64::from(elf::SHF_WRITE), 0);
        }
    }

    // ---- ar ----------------------------------------------------------------

    fn field(h: &[u8], from: usize, to: usize) -> &str {
        std::str::from_utf8(&h[from..to]).expect("ascii")
    }

    fn check_header(h: &[u8], name: &str, mode: &str, size: usize) {
        assert_eq!(h.len(), 60);
        assert_eq!(field(h, 0, 16), format!("{name:<16}"));
        assert_eq!(field(h, 16, 28), format!("{:<12}", "0"));
        assert_eq!(field(h, 28, 34), format!("{:<6}", "0"));
        assert_eq!(field(h, 34, 40), format!("{:<6}", "0"));
        assert_eq!(field(h, 40, 48), format!("{mode:<8}"));
        assert_eq!(field(h, 48, 58), format!("{size:<10}"));
        assert_eq!(&h[58..60], b"`\n");
    }

    #[test]
    fn archive_layout_is_byte_exact() {
        let obj = object(&recipe()).expect("object");
        let ar = gnu_ar(&obj, qt53::SYMBOL, MEMBER).expect("ar");
        assert_eq!(&ar[..8], &[0x21, 0x3c, 0x61, 0x72, 0x63, 0x68, 0x3e, 0x0a]);

        let sym = qt53::SYMBOL;
        let index_len = 4 + 4 + sym.len() + 1;
        let index_pad = index_len % 2;
        let member_off = 8 + 60 + index_len + index_pad;
        check_header(&ar[8..68], "/", "0", index_len);
        let idx = &ar[68..68 + index_len];
        assert_eq!(&idx[0..4], &1u32.to_be_bytes());
        assert_eq!(&idx[4..8], &(member_off as u32).to_be_bytes());
        assert_eq!(&idx[8..8 + sym.len()], sym.as_bytes());
        assert_eq!(idx[8 + sym.len()], 0);
        if index_pad == 1 {
            assert_eq!(ar[68 + index_len], b'\n');
        }

        check_header(
            &ar[member_off..member_off + 60],
            "qt53.o/",
            "100644",
            obj.len(),
        );
        let payload = member_off + 60;
        assert_eq!(&ar[payload..payload + obj.len()], &obj[..]);
        let pad = obj.len() % 2;
        assert_eq!(ar.len(), payload + obj.len() + pad);
        if pad == 1 {
            assert_eq!(ar[ar.len() - 1], b'\n');
        }
        assert_eq!(ar.len() % 2, 0);
    }

    #[test]
    fn archive_index_and_odd_padding_are_exact() {
        // 22-byte symbol: index 4+4+22+1 = 31 (odd) so a pad byte precedes the member.
        assert_eq!(qt53::SYMBOL.len(), 22);
        let ar = gnu_ar(b"abc", qt53::SYMBOL, MEMBER).expect("ar");
        let index_len = 31;
        assert_eq!(ar.len(), 8 + 60 + index_len + 1 + 60 + 3 + 1);
        assert_eq!(ar[68 + index_len], b'\n');
        let member_off = 8 + 60 + index_len + 1;
        assert_eq!(&ar[72..76], &(member_off as u32).to_be_bytes());
        assert_eq!(&ar[member_off + 60..member_off + 63], b"abc");
        assert_eq!(ar[member_off + 63], b'\n');
        // The size field never counts the pad byte.
        check_header(&ar[member_off..member_off + 60], "qt53.o/", "100644", 3);

        // Even payload and even index: no padding at all.
        let ar = gnu_ar(b"abcd", "ab", MEMBER).expect("ar");
        let index_len = 4 + 4 + 2 + 1;
        assert_eq!(index_len % 2, 1);
        let ar2 = gnu_ar(b"abcd", "abc", MEMBER).expect("ar");
        assert_eq!(ar2.len(), 8 + 60 + 12 + 60 + 4);
        assert_eq!(ar.len(), 8 + 60 + 11 + 1 + 60 + 4);
    }

    #[test]
    fn archive_rejects_bad_inputs() {
        assert!(gnu_ar(b"x", "", MEMBER).is_err());
        assert!(gnu_ar(b"x", "s\0", MEMBER).is_err());
        assert!(gnu_ar(b"x", "s", "").is_err());
        assert!(gnu_ar(b"x", "s", "a/b").is_err());
        assert!(gnu_ar(b"x", "s", "0123456789abcdef").is_err());
        assert!(gnu_ar(b"x", "s", "0123456789abcde").is_ok());
        // The size field holds ten decimal digits.
        assert!(ar_header("m/", "100644", 9_999_999_999).is_ok());
        assert!(ar_header("m/", "100644", 10_000_000_000).is_err());
    }

    #[test]
    fn archive_parses_with_object_read() {
        let obj = object(&recipe()).expect("object");
        let ar = gnu_ar(&obj, qt53::SYMBOL, MEMBER).expect("ar");
        let file = ArchiveFile::parse(&*ar).expect("archive");
        assert_eq!(file.kind(), ArchiveKind::Gnu);

        let syms: Vec<_> = file
            .symbols()
            .expect("symbols")
            .expect("index")
            .map(|s| s.expect("symbol"))
            .collect();
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].name(), qt53::SYMBOL.as_bytes());
        let member_off = 8 + 60 + (4 + 4 + qt53::SYMBOL.len() + 1) + 1;
        assert_eq!(syms[0].offset().0, member_off as u64);

        let members: Vec<_> = file.members().map(|m| m.expect("member")).collect();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name(), MEMBER.as_bytes());
        assert_eq!(members[0].data(&*ar).expect("data"), &obj[..]);
        assert_eq!(members[0].file_range().0, (member_off + 60) as u64);
        let via_index = file.member(syms[0].offset()).expect("member by index");
        assert_eq!(via_index.data(&*ar).expect("data"), &obj[..]);
    }

    // ---- checked path ------------------------------------------------------

    #[test]
    fn qt53_object_is_checked_and_deterministic() {
        let a = qt53_object().expect("object");
        let b = qt53_object().expect("object");
        assert_eq!(a, b);
        assert_eq!(a, object(&recipe()).expect("object"));
    }

    #[test]
    fn qt53_archive_is_deterministic_and_wraps_the_object() {
        let a = qt53_archive().expect("archive");
        assert_eq!(a, qt53_archive().expect("archive"));
        let obj = qt53_object().expect("object");
        assert_eq!(a, gnu_ar(&obj, qt53::SYMBOL, MEMBER).expect("ar"));
        let file = ArchiveFile::parse(&*a).expect("archive");
        let members: Vec<_> = file.members().map(|m| m.expect("member")).collect();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].data(&*a).expect("data"), &obj[..]);
    }

    #[test]
    fn mutated_recipe_fails_the_checked_path_only() {
        use crate::{Base, Mem, Operand};
        use qt53::Recipe;
        let base = recipe();
        let mut insts = base.insts().to_vec();
        let at = insts
            .iter()
            .position(|i| i.id() == crate::FormId::Vfmadd231psZZm)
            .expect("fma");
        let mut args = *insts[at].args();
        args[2] = Some(Operand::Mem(
            Mem::new(Base::Gpr(6), None, 1, 2560, 64).expect("mem"),
        ));
        insts[at] = table::canonical(crate::FormId::Vfmadd231psZZm, args).expect("canonical");
        let bad = Recipe::new(
            qt53::SYMBOL,
            insts,
            base.constants().to_vec(),
            base.fixups().to_vec(),
        )
        .expect("recipe");

        // The unchecked writer still emits it...
        let bytes = object(&bad).expect("object");
        assert_ne!(bytes, object(&base).expect("object"));
        // ...but the ABI proof rejects the out-of-bounds load.
        let lifted = lift::checked(&bytes, Selector::Symbol(qt53::SYMBOL)).expect("lift");
        let e = effects::verify_leaf(&lifted, effects::Abi::qt53_k640()).unwrap_err();
        assert_eq!(e.stage, Stage::Abi, "{e}");
    }
}
